# 9.7 chunk-64 elementwise U32 twins: one warp a row, float4, no shared memory, no barrier

CPU-only iteration: port 8011 was serving (the 5090 held ~28.7 GB), so no GPU number is
claimed. The study is `STUDY.md` (03:40 entry); the gate is `prototype/zz_s16_elem_u32.blood`
(GPU pending).

## The finding (CPU probe: `probe_norm_geom.py`)

The chunk-64 elementwise / launch slice is 17.8 ms of the 75.7 ms chunk-64, 10 launches a layer
call (680 a chunk at 68 layer calls), 43.36 MB DRAM a layer call = 2.95 GB a chunk = **1.65 ms
floor** at 1.79 TB/s (9 % of the floor).

| kernel | calls/layer | row width | shipped launch | blocks/layer | thr/block |
|---|---|---|---|---|---|
| `res_norm64` | 4 | 6656 | 64 blocks x 1024 thr (32 warps for one row), 2 `__syncthreads()` | 256 | 1024 |
| `elem_add64` | 2 | 6656 | grid (32, 64) x 256 | 4096 | 256 |
| `elem_silu64` | 1 | 19968 | grid (64, 64) x 256 | 4096 | 256 |
| `res_gate64` | 1 | 4096 | grid (32, 64) x 256 | 2048 | 256 |
| `res_copy64` | 1 | 256 | grid (32, 64) x 256 | 2048 | 256 |
| `res_qk64` | 1 | 128/head | 34 blocks x 64 rows x 128 (9.6) | 2176 | 128 |

2816 block barriers a layer call; all loads scalar 4-byte; ptxas sm_120 `res_norm64` 26 regs,
`res_qk64` 40 regs, 0 spills.

## What changed

- `fourlane-s4-forward-evidence/prefill-chunk64/gen_chunk64.py`: five new kernels spliced into
  `BI_CHUNK64_SRC` — `res_norm_u32`, `elem_add_u32`, `elem_silu_u32`, `res_gate_u32`,
  `res_copy_u32` — one warp a row, 4 rows a block (128 threads), `float4` loads/stores,
  shuffle-only reduction, no shared memory, no barrier, row guard. Same signatures and
  arithmetic as the `*64` twins; the row sum is one 32-lane tree (rel. ~1e-6 difference).
- `prototype/vendor/cuda/shim.c`: launchers `bi_*_u32`, kernel-pointer globals + `cu_fn`
  registration, and `BLOOD_ELEM_U32=1` makes each `*64` launcher early-return into its U32 twin
  (default off = shipped; both arms run in one process for the gate).
- `vendor/cuda/{sys,cuda,package}.blood`: the five FFI entries.
- `prototype/zz_s16_elem_u32.blood`: the GPU gate (parity bounds per kernel + rate arm
  `u32 <= 0.5 x *64`).
- `STUDY.md`, `PERFORMANCE.md` 9.7, `PROVENANCE.md`.

## CPU gates (all green)

- `python3 probe_norm_geom.py` — launcher drift none.
- NVRTC sm_120 0 errors (u32 twins standalone and the full shim TU, 15 parts).
- `ptxas -arch=sm_120 -v`: 0 spills, 0 barriers, 36-46 regs; SASS shows `LDG.E.128`/`STG.E.128`.
- `gcc -fsyntax-only prototype/vendor/cuda/shim.c` rc 0.
- `gen_chunk64.py --apply` idempotent (md5 stable).
- `blood check`; `blood build blood_inference.main --release` (`LIBRARY_PATH=/tmp`);
  `blood test zz_s16_elem_u32.blood --list`; CPU suites `glimmer_http` 9/9,
  `glimmer_sample` 4/4, `pack_engine` 1/1, `zz_s7b_tokens` 4/4.

## GPU gate (pending a free window)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood test zz_s16_elem_u32.blood --release --show-output
```

Expected: every parity arm within bound, `u32 <= 0.5 x *64` for each kernel, and the ratio
lines printing the per-call times. Then a `forward_prefill64` chunk with `BLOOD_ELEM_U32=1` vs
unset (two runs), expecting the 17.8 ms slice down to <= ~9 ms.

**UPDATE 9.7a (first arm measured, RATE RED).** The link refusal was fixed (un-static the five
forward declarations in `shim.c`), the gate links, and its first arm ran: `res_norm` parity
3.58e-7 (bound 2e-6) PASS, rate `*64` 7.975 us vs u32 14.327 us = 0.557x -> **FAIL** (u32 is
1.80x slower; 16 blocks x 4 warps = 0.09 blocks/SM at 64 rows, 32x more elements a thread).
**Do not enable `BLOOD_ELEM_U32`.** See `elem-u32-rate/README.md` and PERFORMANCE 9.7a.
