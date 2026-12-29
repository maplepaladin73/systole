# 9.6 chunk-64 `res_qk64` launch geometry: 1024 -> 128 threads a block

CPU-only iteration: port 8011 was serving (the 5090 held ~28.7 GB), so no GPU number is
claimed here. The study is `STUDY.md` (2026-12-29 02:40); the gate is
`prototype/zz_s15_resqk64_geom.blood` (GPU pending).

## The finding (CPU probe: `probe_resqk_geom.py`)

The chunk-64 elementwise / launch slice is 17.8 ms of the 75.7 ms chunk-64 (PERFORMANCE 9.1b;
18 launches a layer call, 1064 a chunk at 68 layer calls). Each of the six `*64` elementwise
kernels is the 8-position twin's body with `blockIdx.y` the row. Compare each `*64` launcher's
thread count with its 8-position twin:

| kernel | 8-position twin launch | chunk-64 launch | row width | verdict |
|---|---|---|---|---|
| `res_norm64` | (1, 1, 8) x 1024 | (1, rows) x 1024 | EMBED 6656 | OK |
| `elem_add64` | (32, 1, 8) x 256 | (32, rows) x 256 | EMBED 6656 | OK |
| `elem_silu64` | (64, 1, 8) x 256 | (64, rows) x 256 | FFN 19968 | OK |
| `res_gate64` | (32, 1, 8) x 256 | (32, rows) x 256 | Q_ROWS 4096 | OK |
| `res_copy64` | (32, 1, 8) x 256 | (32, rows) x 256 | KV_ROWS 256 | OK |
| **`res_qk64`** | **(`blocks`, 1, 8) x 128** | **(blocks, rows) x 1024** | **HEAD_DIM 128** | **8x threads** |

`res_qk64` is 34 blocks (32 query heads + 2 KV heads) x 64 rows = 2176 blocks x 1024 threads
= 2.23M threads for 278,528 elements. The in-block loop `i = threadIdx.x; i < dim; i +=
blockDim.x` with `dim` = 128 does nothing for threads 128..1023: 28 of 32 warps per block are
idle. The 2176-block call is 6.40 waves of blocks (1024 threads = 2 blocks/SM) instead of 0.80
(128 threads = 16 blocks/SM). The reduction is numerically correct either way (all 32 `red[]`
entries are written). Both the single-position `res_qk` and the 8-position `res_qk8` launch 128
threads. The reference shape is basalt's `rms_norm_weighted` (one warp per row, 4 warps a block,
shuffle-only reduction, no shared memory or barrier, `src/kernels/cuda/elementwise.cu:92-115`).

## What changed

- `prototype/vendor/cuda/shim.c` `bi_res_qk64`: thread count 1024 -> 128 (one block = one 128-dim
  head row; the kernel's `i += blockDim.x` loop still covers any dim and `red[32]` covers up to 32
  warps).
- `fourlane-s4-forward-evidence/prefill-chunk64/gen_chunk64.py`: the splice terminator is now the
  literal's own `\n    ;\n` line instead of "up to the next `static `", so repeated `--apply` is a
  no-op and the comment above `BI_ATTN_H32_SRC` is no longer eaten.
- `prototype/zz_s15_resqk64_geom.blood`: the GPU gate (parity `res_qk64` vs 64 single-position
  `res_qk` calls over 64 rows, rope on and off, bound 0 = bit-identical; the 128-thread reduction
  is the same 4-warp sum as the single call; a rate arm prints the 64-row call's median time).
- `PERFORMANCE.md` 9.6, `PROVENANCE.md`, `STUDY.md`.

## CPU gates (all green)

- `python3 probe_resqk_geom.py` — DEFECT (1 mismatch) before the change, clean (0) after.
- `blood check` ok.
- `blood build blood_inference.main --release` (`LIBRARY_PATH=/tmp`) ok.
- shim TU NVRTC `sm_120` 0 errors (15 parts); `gcc -fsyntax-only` shim.c rc 0.
- `gen_chunk64.py --apply` idempotent (md5 stable across two runs).
- CPU suites: `glimmer_http` 9/9, `glimmer_sample` 4/4, `pack_engine` 1/1, `zz_s7b_tokens` 4/4.

## GPU gate (pending a free window)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood test zz_s15_resqk64_geom.blood --release --show-output
```

Expected: `s15 rope=true/false: worst q 0, worst k 0 (bound 0)`, PASS, and the rate line prints
the 64-row call's median time.
