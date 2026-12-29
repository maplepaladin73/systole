# P3a v7 — H48: the wider query tile at H32's occupancy (R=6, 192 threads)

Status: kernel + FFI + CPU gate written; **GPU gate pending** (port 8011 serving, ~28.7 GB used).

## Why
H64 (R=8, 256 threads) halved the KV read volume (2.147 -> 1.074 GB a call) and was numerically
exact, but its 196 regs x 256 thr = 50,176 regs -> **1 block/SM = 8 warps/SM** (H32 v5: 3 blocks/SM x
4 warps = 12). With one block/SM nothing overlaps the two `__syncthreads()`, so it measured
**0.760x H32** (2046 us vs 1554.5 us) — below the 60 %-of-floor line. The gap is occupancy, not
arithmetic (PERFORMANCE.md 9.11).

## What
Same H64/H32 v5 arithmetic, staging, swizzle and shared layout; only the geometry changes:

| | H32 v5 | H64 v6 | **H48 v7** |
|---|---|---|---|
| block | 128 thr (4 warps) | 256 thr (8 warps) | **192 thr (6 warps)** |
| R positions a tile | 4 | 8 | **6** |
| grid | (32, groups) | (16, groups) | **(22, groups)** |
| blocks/SM | 3 (12 warps) | 1 (8 warps) | **2 (12 warps)** |
| regs (ptxas sm_120) | 168 (4 spills) | 196 (0 spills) | **163 (0 spills)** |
| KV read a call | 2.147 GB | 1.074 GB | **1.476 GB (0.688x)** |
| predicted call @1.38 TB/s | 1554.5 us (measured) | 778 us | **1069 us** |

* `__launch_bounds__(192, 2)` — ptxas sm_120: 163 regs, 0 spills; 192 x 163 x 2 = 62,592 <= 65,536
  regs/SM, 2 x 26,112 B shared <= 100 KB -> 2 blocks/SM = 12 warps/SM.
* `kvh = blockIdx.x / 11`, `tile = blockIdx.x - kvh*11`, `pb = tile*6 + warp`; 11 tiles cover
  0..65: warps with `pb >= nbatch` or `pb >= 64` (tile 10, warps 4-5) are `live_row == false` —
  they skip the Q load, the compute and the epilogue but still take part in the two block
  barriers.
* Loader (512 16-B pieces) is `for (int i = tid; i < 512; i += 192)`: cell = i>>4, piece = i&15,
  scales loaded at `piece == 0` (32 cells). Dequant (256 tasks) is
  `for (int it = 0; it < 2; ++it) { i = tid + it*192; if (i >= 256) break; ... }`:
  cell = i>>3, dblk = i&7. Both cover every piece/task exactly once (`probe_h48.py`).

## Files
* `fourlane-s4-forward-evidence/prefill-attn64/attn_h48_kernel.cu` — the kernel.
* `gen_attn_h32.py` — splices `BI_ATTN_H48_SRC` (literal + `bi_src_parts[]`), the launcher
  `bi_kv_attn_batch_h48` (grid 22 x groups, 192 threads), the sys/package/cuda FFI
  (`kv_attn_batch_h48`), idempotent.
* `fourlane-s4-forward-evidence/prefill-attn64/probe_h48.py` — CPU-only probe (log `probe_h48.log`).
* `fourlane-s4-forward-evidence/prefill-attn64/sass_census_v7_h48.log` — ptxas sm_120 census.
* `prototype/zz_s14_h48_attn.blood` — the GPU gate (not yet run).

## Gate (CPU-written, GPU pending)
`prototype/zz_s14_h48_attn.blood`: parity vs 8 shipped 8-position calls <= 0.05, H48 vs H32 <= 0.05,
rate H48 <= 0.8x H32 at cap 262144 / npos 262081 / groups 170 / nbatch 64.
Expected on the 5090: parity ~1e-6 (same staged f16 values as H64), rate ~0.69x H32
(~1069 us vs 1554.5 us) if 2 blocks/SM restores H32's 1.38 TB/s.

## CPU gates (all green)
`blood check`; `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp);
`gen_attn_h32.py` idempotent (md5 stable across two --apply); `gcc -fsyntax-only` shim ok;
`check_kernel_parts.py` 17 parts / 102 lookups / 102 kernels; `nvrtc_shim_check.py` sm_120 0 errors;
standalone H48 NVRTC + ptxas 163 regs, 0 spills, 26,112 B smem; `sass_census.py` log;
`probe_h48.py` PASS; `blood lint` unchanged (372 pre-existing lines, none in new code);
`blood test zz_s14_h48_attn.blood --list` 1; CPU suites glimmer_http 9/9, glimmer_sample 4/4,
pack_engine 1/1, zz_s7b_tokens 4/4.

## Not wired
`kv_attend_dev64` still calls `kv_attn_batch_h32`; H48 is a candidate kernel only. If the GPU gate
is green, wire it and re-run `zz_s7w_chunk64` / `zz_s7x_chunk64_vs_chunk8`.
