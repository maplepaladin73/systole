# prefill-attn64 H32 v3 (8.86): SASS census, occupancy, gate written before the GPU window

CPU-only iteration (port 8011 serving, 25.7 GB of the 5090 in use -> no GPU work).

## The slice
- Shipped 8-position full-span prefill attention (`kv_attn_batch_mp`, depth 4): 698 us
  a call at 262136 / 170 groups (8.76c). 17 full-span layers x 1 call = 11.9 ms of the
  43.15 ms chunk; at chunk 64 it would be 8 calls a layer = 94.9 ms.
- 8.85 p64 (64 positions in one call, Q hi/lo in shared + DEPTH-4 cp.async ring,
  49,664 B -> 2 blocks/SM, 128 threads, 128 regs): 5,037 us vs 8 shipped calls
  6,493 us = 1.29x (lead GPU window 07:22). Rate gate 2x FAIL.
- H32 (this arc): 32-cell tiles, K/V int8 codes dequantised block-cooperatively once
  a tile into shared f16 (each thread 2 cells x 16 dims), K scale on the score, V
  scale folded into P, Q hi/lo A-fragments held in 64 registers (no Q shared).
  v2: 16,896 B shared -> 3 blocks/SM = 12 warps/SM, 128 threads, 168 regs.
  v3 (this commit): the same geometry + packed shared rows intended to avoid bank conflicts
  (k16 32 x 68 u32 = 8,704 B; v16t 128 x 34 halves = 8,704 B; +256 B scales = 17,664 B)
  and the inner-loop instruction cuts below.
  **8.88 fix:** v3's first cut set `H32_SK` to 18 (a 16-dim row) instead of the 64 u32 words
  a 128-dim cell row needs, so reads/writes ran up to 64 words off the row into the next cells
  and into v16t (out of bounds; verified by an index simulation: 576/2048 reads correct).
  `H32_SK = 68` (64 + 4 pad) is the conflict-free 8-lane mma B-load stride and is 16 B
  aligned; total 17,664 B still gives 3 blocks/SM (3 x 17,664 = 52,992 B < 100 KB).

## Kernel-tightness checklist (v3)
| item | v2/v3 state |
|---|---|
| occupancy | 128 threads, 168 regs, 17,664 B shared -> 3 blocks/SM = 12 warps/SM (128 x 168 x 3 = 64,512 / 65,536 regs); v1 was 49,664 B, 2 blocks/SM |
| bytes in flight | K/V codes read once a tile by the block: 128 threads x 2 uint4 = 4,096 B a tile, no cp.async ring in this revision (the p64 ring is the next lever if the census still says > 250 instrs/tile) |
| 16-byte vector loads | yes: one `uint4` K + one `uint4` V per staged cell-thread, plus 16-byte `float`-row Q loads at kernel start |
| async copies | none in H32 (the block-cooperative staging uses sync `ld`/`st`; the 8.76 ring is p64's) |
| bank conflicts | 8.88: k16 stride 68 u32 words (272 B -> bank step 4: the 32 mma B-fragment lanes g4*4+t4 hit 0..31 distinct), v16t stride 34 halves (68 B -> 17 words: 0,17,2,19,4,21,6,23 across the 8 mma fragment rows, 2-way); v2's 132h/32h strides were 4-way reads (2-way at 66 words) |
| register spills | 16 B stack / 16 B spill stores + 16 B loads (6 LDL/STL) at 168 regs; v2 was 40 B / 64 B / 56 B (21 ops) |
| warp specialisation | none; all 4 warps compute, all 128 threads stage the tile |
| tile quantisation | 32 cells a tile, 170 groups a lane call |
| epilogue fusion | none (raw partials [position][32][groups][130] + separate combine kernel, same contract as shipped) |
| launch count | 2 a call (attention + combine) |
| host sync points | none added |

## SASS census (CPU-only, NVRTC sm_120 + ptxas; `sass_census.py`)
| kernel | regs | stack/spill | HMMA span | FMUL | FADD | MUFU.EX2 | FSETP.GEU | PLOP3 | LDS |
|---|---|---|---|---|---|---|---|---|---|
| v2 (PR #31 tip 6effb61) | 168 | 40 B / 64 B st / 56 B ld | 788 | 152 | 61 | 18 | 18 | 32 | 128 |
| v3 (this commit; 8.88 stride fix, same census) | 168 | 16 B / 16 B st / 16 B ld | 669 | 116 | 58 | 18 | 0 | 0 | 128 |

v3's HMMA span is 669 instructions vs 788 (-15 %), on top of the 12-vs-8 warps/SM of
v1's 2 blocks/SM geometry. The cuts: the exact-equality rescale skip (combined predicate
`mn0 != m0 || mn1 != m1`; on almost every tile after the first few hundred cells it is
false so the two exps and the 64 dreg multiplies are skipped) and `ex2.approx.ftz`
(removes v2's `__expf` FSETP.GEU clamps and PLOP3 selects).

## Gate (written before the GPU window; `prototype/zz_s7v_attn_h32.blood`)
- parity: 64 distinct queries through `kv_attn_batch_h32` vs 8 calls of the shipped
  `kv_attn_batch_m` at 262136 / 170 groups, folded-output worst |d| <= 0.05;
- rate: median of 3 h32 calls vs 3 x 8 shipped calls, gate `h32 <= 8 shipped * 0.5`
  (<= 2.5 ms a call at the lead's 6,493 us baseline; p64 measured 5,037 us);
- exact command:
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7v_attn_h32.blood --release --show-output
```

## CPU gates this iteration
- NVRTC standalone sm_120 + ptxas (`sass_census.py`): 168 regs, 17,664 B smem, 16 B spills;
- `nvrtc_shim_check.py` full shim TU (15 parts) NVRTC sm_120: 0 errors;
- `gcc -fsyntax-only prototype/vendor/cuda/shim.c`: rc 0;
- `blood check`: ok; `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp): ok;
- `gen_attn_h32.py --apply` twice: byte-identical (idempotent, fixed this iteration);
- glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20,
  pack_engine 1/1, zz_s7b_tokens 4/4.

## Notes
- v2 was committed by the lead and this iteration builds on its branch (PR #31,
  `perf/prefill-attn-h32`) so the two do not collide.
- `zz_s7v` still has the v1 geometry in its header comment on PR #31's tip; the v3
  update fixes that text only.
- Not wired into `forward_prefill` (needs the 64-position loop: `PREFILL_K` 8 -> 64,
  64 `Res`, an 8x `part8` scratch; the next iteration after the gate).
