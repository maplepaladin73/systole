# prefill-attn64 H32 v5 (8.89): cp.async raw-tile staging over the single-f16 (H16) kernel

CPU-only iteration (port 8011 serving, 25.7 GB of the 5090 in use -> no GPU window).

## The slice (roofline)
- Chunk-64 prefill ~69 ms after 8.87 (weights 29.7 ms + 17 H32 calls x 1,589.7 us = 27.0 ms).
  The full-span attention is the largest single term left (39 %).
- Per H32 call: 170 groups x 2 kv heads x 1,542 cells x 256 B int8 = **134 MB** of cell
  codes + 2 MB scales -> ~75 us at 1.79 TB/s; PV 2.1 GFLOP -> ~5 us at 400 TFLOPS. 1,589.7 us
  measured is ~21x the DRAM floor: the 5,440 blocks re-read the same span 32 times (one block
  per kv head per 4 query positions), and each 32-cell tile is staged **synchronously**:
  `__syncthreads(); ldg 2 uint4 -> h32_pack16 -> shared store; __syncthreads(); compute` -- no
  bytes in flight while the mma body runs, two barriers a tile.

## Reference (credit in PERFORMANCE 8.89 / PROVENANCE)
- basalt `src/kernels/cuda/gqa_prompt_i8.cuh:281-295` (`issue_tile`: 16 B `cp16` into a
  parity stage, `cp.async.commit_group`) and `:344-350` (`wait_group 0; __syncthreads();
  if (kb+1 < kb_end) issue_tile(kb+1)`): the next tile's copy runs during the whole mma
  body. Design-level port (basalt, MIT). FlashInfer fmha cp.async same shape.

## What v5 changes (`attn_h32_kernel.cu`; `gen_attn_h32.py --apply` rebuilds the shim)
- Raw int8 staging tile `rawt` (32 cells x 256 B: K | V) filled by `cp.async.cg` 16 B
  copies: 128 threads x 4 pieces, each 16-byte piece XOR-swizzled by the cell row
  (`chunk ^ (cell & 7)`, the reference prompt-i8 swizzle) so both the copy and the dequant
  piece reads are conflict-free.
- The loader for tile ti+1 is issued right after the barrier that publishes tile ti, so the
  whole next tile is in flight during the mma body; `wait_group 0` + one barrier a tile.
- Block-cooperative dequant reads the raw tile from shared into v4's padded k16/v16t (the
  f16 values are bit-identical to v4's direct staging: CPU index simulation over 32 cells x
  128 dims for K and V, both kv heads, with `h32_pack16`'s exact word/half layout).
- Scales double-buffered (`ksf/vsf` 2 x 256 B) so the next tile's loader cannot overwrite
  the current tile's scales while the mma body reads them.
- Inner mma body unchanged (single-f16 Q/P, 64 HMMA a tile, rescale skip, ex2.approx.ftz).

## Kernel-tightness checklist (v4 -> v5)
| item | v4 (main) | v5 |
|---|---|---|
| occupancy | 128 threads, 164 regs, 17,664 B -> 3 blocks/SM = 12 warps/SM | 128 threads, 168 regs, 26,368 B -> 3 blocks/SM = 12 warps/SM (3 x 26,368 = 79,104 B < 100 KB) |
| bytes in flight | none (sync ldg in staging) | 8,192 B a tile via cp.async, in flight during the mma body |
| 16-byte vector loads | yes (2 uint4 a staged cell-thread) | yes (cp.async 16 B x 4 a thread) |
| async copies | none | 8 LDGSTS.E.BYPASS.128 + commit/wait group + DEPBAR |
| shared bank conflicts | k16 stride 68 u32, v16t stride 34 halves | same padded tiles; raw reads are uint4 into swizzled 16 B pieces; staging writes 16/20 STS as before |
| register spills | 0 B (164 regs) | 16 B stack / 12 B st / 12 B ld at 168 regs (4 LDL/STL ops) |
| warp specialisation | none | none (all 128 threads issue + dequant + compute) |
| tile quantisation | 32 cells a tile | same |
| epilogue fusion | raw partials + combine kernel | same, 2 launches a call |
| host sync points | none | none |

## SASS census (CPU-only; `sass_census.py`, sm_120)
| kernel | regs | stack/spill | total SASS | HMMA span | LDS | LDGSTS | BAR |
|---|---|---|---|---|---|---|---|
| v4 (main 33b41dd) | 164 | 0 B | 1552 | 473 | 117 | 0 | 2 |
| v5 (this) | 168 | 12 B st / 12 B ld | 1656 | 478 | 117 | 8 | 2 |

The extra instructions are the cp.async commit/wait and the shared-raw reads; the HMMA span
is unchanged. At `__launch_bounds__(128, 2)` v5 is 200 regs, 0 spills (2 blocks/SM); the
168-reg/12 B-spill point keeps v4's 3 blocks/SM.

## 8.91 mask carry-over (from 8.90, PR #34)
The v5 kernel was rebased onto 8.87 (main 33b41dd) before the 8.90 live-mask fix existed, so it
had dropped the dead-cell mask the 8.87 v4 kernel also lacked:
* the score stage took `mx0/mx1` over **all 32 staged cells** with no liveness mask; the
  `liv0/liv1` predicate was applied only at P-pack time. In the chunk-64 path every cell is
  written before attention, so a dead (future / out-of-window) cell with a large score wins the
  running max, every live P = exp(s - m_dead) underflows in the f16 P fragment, and the row
  collapses to a/l ~ 0 (`zz_s7w` worst 23.21 before 8.90).
* Fix: `sf[f][..] = lv ? sf[f][..] * k : -1.0e30f` with the same predicate the P stage uses,
  exactly the shipped `kv_attn_partial` rule (mine[pi] = pi < np ? dot*scale : -1.0e30f).
  `gen_attn_h32.py --apply` refreshes the shim literal; kernel and shim literal carry it.
* SASS: 1,656 -> 1,680 total, HMMA span 478 -> 510 (the per-f predicates), 168 regs unchanged,
  16 B stack / 12 B spills unchanged.
* Gate: `zz_s7v2_attn_parity.blood` gains arm (b) `s7v2b` -- future cells carry keys parallel to
  query 0 so a score max over dead cells exceeds the live max by ~30 (CPU simulation: dead 42.9
  vs live max 10.1) -> fails without the mask, passes with it. The original live-cache arm
  could not see the bug (its random KV pattern gives score std ~3.8, dead-live max gap < 5, no
  f16 underflow -> 0.00098 on v4).
* Census: `sass_census_v5_mask.log`.

## CPU gates (all green)
- NVRTC H32 standalone sm_120: 0 errors, 168 regs, 12 B spills.
- 14-part shim TU NVRTC sm_120: 0 errors.
- `gcc -fsyntax-only vendor/cuda/shim.c`: ok.
- `blood check`: ok. `blood build blood_inference.main --release`: ok.
- `gen_attn_h32.py --apply` idempotent; shim literal + launcher smem 26,368 B.

## GPU gates (pending a free window)
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7v2_attn_parity.blood --release --show-output
BLOOD_PACK=<pack> blood test zz_s7v_attn_h32.blood --release --show-output
```
- `zz_s7v2` live-cache parity: layer 0 (windowed) and layer 3 (global) worst |d| vs 8
  shipped calls <= 0.05 (v4 measured 0.000982 / 0.000980; expect the same).
- `zz_s7v` rate arm: median of 3 h32 calls vs 3 x 8 shipped calls, gate h32 <= 8 shipped x
  0.5 (v4: 1,589.7 us vs 6,488.0 us = 4.08x == ratio 0.245). Expect equal or better.
