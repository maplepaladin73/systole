# 9.7b The block-per-row float4 elementwise twins for the chunk-64 slice (CPU-only; GPU gate pending)

Iteration (CPU-only: port 8011 serving, the 5090 held ~29 GB): the next lever from 9.7a's
probe — keep the shipped launch geometry and widen the elementwise memory operations to
float4 (16 B).  The slice is the elementwise/launch part of the 75.7 ms chunk-64 (9.6: 17.8 ms
with the GEMM + attention + weight parts the rest), at the chunk-64 shapes:

| kernel | per layer call | width | shipped launch | BPR twin launch |
|---|---|---|---|---|
| `res_norm64` | x4 | EMBED 6656 | grid (1, rows) x 1024 thr (32 warps, 2 barriers, `red[32]`) | grid (1, rows) x 256 thr (8 warps, ONE barrier, `red[8]`), float4 |
| `elem_add64` | x2 | EMBED 6656 | grid (32, rows) x 256 thr | grid (32, rows) x 256 thr, float4 |
| `elem_silu64` | x1 | FFN 19968 | grid (64, rows) x 256 thr | grid (64, rows) x 256 thr, float4 |
| `res_gate64` | x1 | Q_ROWS 4096 | grid (32, rows) x 256 thr | grid (32, rows) x 256 thr, float4 |
| `res_copy64` | x1 | KV_ROWS 256 | grid (32, rows) x 256 thr | grid (32, rows) x 256 thr, float4 |

Per layer call the slice is 49.3 MB of DRAM traffic (read + write; 3.35 GB a chunk, x 68
layer calls) -> 1.87 ms floor at 1.79 TB/s.  The shipped `res_norm64` measured 7.975 us for
64 x 6656 in the 9.7a arm (3.41 MB, 24 % of its 1.90 us floor, contended seat serving).

## What changed

- `fourlane-s4-forward-evidence/prefill-chunk64/gen_chunk64.py` adds the five BPR kernel
  bodies (regenerated into the `BI_CHUNK64_SRC` literal of `prototype/vendor/cuda/shim.c`,
  idempotent):
  - `res_norm_bpr`: one block a row (the shipped 64-block grid), 256 threads (8 warps),
    float4 loads of src and w and stores of dst, `red[8]` + ONE `__syncthreads`, scalar
    tail for `n % 4`.  Head reduction: per-thread f32 sum, warp shfl tree, then red[0..7]
    folded in warp order (the shipped 32-warp tree's shape, smaller).
  - `elem_add_bpr`, `elem_silu_bpr`, `res_gate_bpr`, `res_copy_bpr`: the SHIPPED grid
    (32/64 blocks a row x 256 threads) -- a block-per-row grid at 64 rows is only 64 blocks
    (0.38 blocks/SM), the geometry that lost in 9.7a -- with float4 accesses and the same
    scalar tail.
- `prototype/vendor/cuda/shim.c`: five new kernel globals, module load (`cu_fn`), `BLOOD_ELEM_BPR`
  switch (read once, default off = shipped), and `bi_*_bpr` launchers.  The `*64` launchers
  route to the twins when the switch is set; the twins are also callable directly through
  `cuda.Gpu.*_bpr` (FFI in `cuda.blood`, `sys.blood`, `package.blood`).
- `prototype/zz_s18_elem_bpr.blood`: GPU gate.  5 parity arms (BPR vs shipped on the same
  inputs: res_norm bound 2e-6, elem_add 0, res_gate 1e-6, elem_silu 1e-6, res_copy 0) + 5
  rate arms (median of 5, `assert bpr <= 0.9 x *64`).  A chunk-time arm (BLOOD_PACK set,
  BLOOD_ELEM_BPR unset vs 1) prices the slice in `forward_prefill64`.

## CPU gates (this iteration)

- `gcc -fsyntax-only prototype/vendor/cuda/shim.c` rc 0
- shim object `nm`: `T bi_res_norm_bpr`, `T bi_elem_add_bpr`, `T bi_elem_silu_bpr`,
  `T bi_res_gate_bpr`, `T bi_res_copy_bpr` (all exported)
- NVRTC sm_120 on the full `bi_src_parts` TU: rc 0, 0 errors (15 parts, 348,655 bytes)
- ptxas sm_120: `res_norm_bpr` 56 regs / 1 barrier / 48 B smem / 0 spills; `elem_add_bpr`
  40 / 0 / 0 / 0; `elem_silu_bpr` 28 / 0 / 0 / 0; `res_gate_bpr` 30 / 0 / 0 / 0;
  `res_copy_bpr` 36 / 0 / 0 / 0.  Shipped counterparts for comparison: 26 / 20 / 17 / 12
  regs (all 0 spills; kernel is width-limited, not register-limited)
- `gen_chunk64.py --apply` idempotent (byte-identical on re-apply)
- `blood check` ok; `blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`)
- gate `--list`: 1 test listed
- CPU suites: glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20,
  pack_engine 1/1, zz_s7b_tokens 4/4

## GPU gate (pending a free window)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood test zz_s18_elem_bpr.blood --release --show-output
```

Expected: 5 parity arms PASS (worst in bound), 5 rate arms PASS (bpr <= 0.9x *64 — the twin
keeps the shipped block geometry and only halves the issued loads/stores), then the
chunk-time arm with BLOOD_PACK set.  If the rate arms pass, wire the switch default on or
drop the shipped path.

## Kernel tightness

Shipped: 4-byte scalar loads, res_norm 1024 thr x 64 blocks = 12.05 warps/SM at 2 barriers,
26 regs; the 3-buffer kernels 2048-4096 blocks x 8 warps = 96-193 warps/SM (the card is
over-subscribed, one element a thread), 12-20 regs.  BPR: same blocks, 16-byte float4 (4x
bytes a load), res_norm 256 thr x 64 blocks = 3.01 warps/SM at ONE barrier, 56 regs (no
spills); 3-buffer kernels 28-40 regs, same grid, 4x fewer instructions a thread.  No smem
beyond `red[8]` + `total`; no bank conflicts (only the fold reads red); no cp.async/TMA
(the data is read once); no epilogue fusion; no launch-count change; no host sync.
