# prefill-attn64 H64 v6 (P3a): the wider query tile (R=8 positions a block)

CPU-only iteration (port 8011 serving, ~28.7 GB of the 5090 in use -> no GPU window).

## The slice (roofline)
- Chunk-64 prefill ~75.7 ms (9.1b): weights 30.9 ms + 17 global-layer H32 attention calls x
  1,589.7 us = **27.0 ms** (36 %) + elementwise/launch 17.8 ms.
- One H32 call at span 262136 reads **2.147 GB** (16 query tiles x 2 kv heads x 262136 cells x
  256 B) = 16x the 0.134 GB cache; at 1.5897 ms that is **1.35 TB/s = 75 % of the 1.79 TB/s
  floor**.  The kernel is at the floor *for its own read volume*; the volume is the gap
  (PERFORMANCE.md 9.9).
- Lever: a wider **query tile** (R positions a block).  R=8 halves the tiles (16 -> 8) and the
  bytes a call (2.15 -> 1.07 GB): same rate predicts **0.795 ms** a call, 27.0 -> **13.5 ms** a
  chunk-64 (-13.5 ms, -18 % of the chunk).

## Reference (credit in PERFORMANCE.md 9.9 / 9.10 and PROVENANCE.md)
- basalt `src/kernels/cuda/gqa_prompt_f16.cuh:24,33-40` — `PNW = 6, PROWS = 96, PBN = 32`: warp w
  owns 16 rows of one head, `PB = PROWS / G` positions a tile, and each block streams the span
  once per tile (MIT).  `gqa_prompt_i8.cuh:43-56` is the same geometry over the int8 cache.
- Our H32 v5 (`attn_h32_kernel.cu`, 8.87-8.89) serves 4 positions a block (4 warps x 16 heads of
  one kv head, 32 blocks x groups).  H64 keeps every arithmetic and staging detail of v5 and
  only re-maps the query tile.

## What v6 changes (`attn_h64_kernel.cu`, `gen_attn_h32.py --apply` splices it as
`bi_kv_attn_batch_h64` / `kv_attn_batch_h64`; the H32 path is untouched)
- 256 threads (8 warps) = 8 query positions x 16 heads of one kv head; `pb = tile * 8 + warp`,
  grid `(16, groups)` with `kvh = blockIdx.x >> 3`, `tile = blockIdx.x & 7`.
- Loader re-split for 256 threads: `lr = tid >> 3` (cell), `lq = tid & 7` (piece slot 0..7),
  2 pieces a thread (`lq` and `lq + 8`) -> the same 512 pieces to the same XOR-swizzled slots.
- Dequant re-split: `c0 = tid >> 3` (cell 0..31), `dblk = tid & 7` (dim block), `d0 = 16 * dblk`;
  K piece -> `k16[c0][d0/2..+7]`; V dim -> `v16t[d0..d0+15][c0]` (one unsigned short a dim;
  same half-word layout as v5's packed `a | b << 16` u32 store).
- Everything else (Q in registers, single-f16 Q/P, 64 HMMA a tile, rescale skip, ex2.approx.ftz,
  padded k16 [32][68] / v16t [128][34], double-buffered scales, cp.async raw tile in flight
  during the mma body, mask-before-max, epilogue partial layout) is v5 unchanged, renamed.

## Kernel-tightness checklist (H32 v5 -> H64 v6)
| item | H32 v5 | H64 v6 |
|---|---|---|
| occupancy | 128 thr, 168 regs, 26,368 B -> 3 blocks/SM = 12 warps/SM | 256 thr, **196 regs**, 26,112 B -> 1 block/SM = **8 warps/SM** (fuel = 256 x 196 = 50,176 <= 65,536) |
| bytes in flight | 8,192 B a tile (cp.async, in flight during mma body) | same (256 x 2 x 16 B) |
| 16-byte vector loads | yes (cp.async 16 B x 4 a thread) | yes (cp.async 16 B x 2 a thread) |
| async copies | 8 LDGSTS + commit/wait group | same count, 2 a thread |
| shared bank conflicts | k16 stride 68, v16t stride 34 (padded) | same; K STS.32 conflict 4 (v5: 8), V STS.16 conflict 4 (v5: 4) |
| register spills | 16 B stack / 12 B st/ld | **0 B** (196 regs) |
| warp specialisation | none (all threads load + dequant + compute) | none |
| tile quantisation | 32 cells a tile | same |
| epilogue fusion | raw partial + combine kernel (2 launches) | same, combine p64 with 32*nbatch blocks |
| host sync points | none | none |
| query tiles a call | 16 x 2 kvh = 32 blocks x groups | **8 x 2 kvh = 16 blocks x groups** (half the KV reads) |

SASS census (CPU-only, sm_120): `sass_census_v6_h64.log` — 1528 SASS, HMMA span 495, 64 HMMA,
117 LDS, 18 MUFU.EX2, 0 spills (H32 v5: 1680 SASS, span 510, 4 spills).

## Gate (CPU-written, GPU pending: port 8011 serving)
`prototype/zz_s13_h64_attn.blood`: H64 vs 8 shipped calls <= 0.05, H64 vs H32 <= 0.05,
rate H64 <= 0.6x H32 at cap 262144 / npos 262081 / groups 170 / nbatch 64.
Expected on the 5090: H64 ~0.8 ms a call vs H32 ~1.59 ms (ratio ~0.5), parity <= 0.05.

## CPU gates (all green)
`blood check`; `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp);
`python3 gen_attn_h32.py` idempotent; `gcc -fsyntax-only prototype/vendor/cuda/shim.c` ok;
`nvrtc_shim_check.py` sm_120: 0 errors (15 parts); standalone H64 NVRTC + ptxas: 196 regs, 0 spills,
26,112 B smem, 1 barrier; `sass_census.py` log; `probe_h64.py` PASS; `blood lint` 0 findings;
`blood test zz_s13_h64_attn.blood --list` 1 listed; CPU suites glimmer_http 9/9, glimmer_sample
4/4, pack_engine 1/1, zz_s7b_tokens 4/4 (glimmer_math 5/7: the 2 failures are GPU tests, NoDevice).
