# P1a geometry E — `gemm_nvfp4_p64` one weight pass for a 64-token chunk (8.84c)

CPU-only iteration: port 8011 was serving (25.7 GB of the 5090 in use), so no GPU number is claimed
here. The study is `STUDY.md` 2026-12-28 07:55; the gate is
`prototype/zz_s7t_chunk64_gemm.blood` (unchanged arms; header updated).

## Roofline of the slice (lead's 07:22 window measurements, not re-probed)

| slice | measured | floor | gap | industry kernel | what to port |
|---|---|---|---|---|---|
| P64 64 tokens, ffn 19968x6656 (74.76 MB) | 396.5 us = 4.0x the 8-token time | 41.8 us at 1.79 TB/s | **9.5x** | basalt `nvfp4_wide(nt)` (RS=128, MW=2, CS=2) | one weight pass (all 64 tokens a block) + f16 x |
| f32 x read by every row-tile block per token tile | 532 MB a ffn call = 7x the weights | 74.8 MB | 7x | f16 x staged in shared (w4a16 8.82) | `p64_cvt_x` once a call, shared f16 tile |
| chunk-64 weight total, 68 layers + head | 98 ms (4 passes at 755 GB/s) | 10.8 ms | | | ~25 ms (one pass) |

The 8.84 kernel's two defects were the two levers: NT=2 -> 4 token-tile blocks a row tile (4 weight
passes) and f32 x. Geometry E fixes both in the shape basalt's wide instance already uses: 128 weight
rows x CS=2 column halves = 16 warps = 512 threads, one block per row tile holding all <= 64 tokens,
4-stage cp.async ring over CH=128 (8 groups of 16), 16 bytes codes + 8 bytes scales a row a chunk,
activations f16 in a double-buffered 64 x 128 shared tile (2 x 16,384 B) fed by a one-launch
`p64_cvt_x` (raw PTX `cvt.rn.f16.f32`, the w4a16 `w4_f16` rounding), NT=4 n-tiles of 8 per warp.

## What changed (branch `perf/prefill-chunk64`, PR #29)

* `fourlane-s4-forward-evidence/prefill-chunk64/p64_kernel.cu` — geometry E body. The dynamic shared
  block is named `p64_smem` (the headerless shim TU already declares `smem` in two earlier kernels;
  that name collision was the only error in the concatenated-TU NVRTC compile at 8.84/8.85).
  The 512 threads fill all 256 entries of both LUTs (`s_tab` from tid < 256, `c_tab` from >= 256).
* `gen_p64.py` — regenerates the shim literal in place (replaces an existing `BI_P64_SRC`), registers
  `p64_cvt_x`, and emits the geometry E launcher: lazily grown f16 x scratch `g_p64_xh`
  (`cudaMalloc`, the `bi_gemm_nvfp4_tma` `g_xh_ws` pattern), `p64_cvt_x` launch then the gemm
  (512 threads, 71,680 B dynamic smem, one-time `cuFuncSetAttribute` opt-in, grid
  `(ceil(rows/128), 1)`), same FFI `cuda.Gpu.gemm_nvfp4_p64(codes, scales, x, y, rows, cols, ts, tokens)`.
* `prototype/zz_s7t_chunk64_gemm.blood` — header updated to the geometry; parity arm (64 x 6656,
  16 tokens vs 16 per-token `gemm_nvfp4_w4a16` calls, tail 13 tokens), rate arm ffn 8 vs 64 tokens
  <= 1.5x. CPU gates: `blood check`, `blood build blood_inference.main --release`,
  `blood lint` (no findings in the gate), `glimmer_serve4` 20/20, `glimmer_http` 9/9,
  `glimmer_sample` 4/4, `pack_engine` 1/1, `zz_s7b_tokens` 4/4, standalone NVRTC sm_120 rc=0 and the
  full concatenated shim TU NVRTC sm_120 **0 errors** (`nvrtc_check.py`, `nvrtc_shim_check.py`).

## Kernel-tightness checklist

* occupancy: 1 block/SM (71,680 B dynamic smem > the 100 KB/2 cap) x 16 warps/SM (512 threads),
  96 registers, 0 spills, 0 stack (`ptxas sm_120`).
* bytes in flight: code stage 512 x 16 B + scales 128 x 8 B = 9,216 B a stage, ST=4 -> 3 stages
  in flight a block (27.6 KB) + 16 KB x tile; the 8.82 w4a16 kernel held 3 x 9,216 B with 2
  blocks/SM.
* 16-byte vector loads: cp.async.cg 16 B codes, cp.async.ca 8 B scale half-rows (one a row),
  f16 x tile staged as 1024 x 16 B (2 a thread); x is read once per row-tile block as f16.
* async copies: cp.async 4-stage ring with commit_group a stage, `wait_group<ST-1>` steady state,
  `wait_group<0>` tail, double-buffered x parity; the 8.84 kernel had no x ring (f32 direct loads).
* shared-memory bank conflicts: code u16 at `row*64 + g*8 + 2*t4` (8 rows a warp tile are 8 different
  64-byte rows -> one bank per t4 per row, 4-way at most), x B fragments 2 x `LDS.U32` from the
  same lane (g4, t4) convention as 8.82, LUTs 2 x 256 u32.
* warp specialisation: none (all 16 warps compute; blocks are the parallelism unit, same as 8.84).
* tile quantisation: 128 rows = 8 m-tiles of 16, 8 k-groups a chunk, NT=4 n-tiles of 8 a warp x
  2 column halves = 64 tokens; last chunk breaks at `gi >= groups`.
* epilogue fusion: `ts` multiply in the store (as 8.82/8.84), no extra launches besides the cvt.
* launch count: 2 a call (cvt + gemm) vs 1 before; the cvt is 1/8th of the x traffic (x f32 ->
  f16 once) and the gemm's x reads halve per block.
* host sync points: none added (same stream ordering as `bi_gemm_nvfp4_tma`; scratch grows only on
  the first call of a larger shape).
* tail shape: tokens 1..64 (guards on col >= tokens), cols % 16 = 0 (group loop break, cp.async
  src-size 0 zero-fill), rows % 128 = 0 not required (epilogue row guards).

## Expected numbers (GPU window)

* parity: worst |d| <= 0.05, 16/16 argmax, tail 0.0 (same f16 products and group order as w4a16;
  8.84 measured 5.67e-5).
* rate: ffn 19968x6656 64 tokens <= 1.5x the 8-token time; 8-token ~99 us, 64-token target
  ~100-150 us (was 396.5 us) = 500-750 GB/s effective on the weight read.
* chunk pricing: one weight pass at ~755 GB/s = ~25.5 ms for 19.27 GB (was 98 ms four passes).

Command (free window, guard stopped, `BLOOD_PACK` set):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7t_chunk64_gemm.blood --release --show-output
```
