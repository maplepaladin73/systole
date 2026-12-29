# P3b — split-K on the p64 prefill weight kernel

CPU-only iteration (the serving engine held port 8011 and ~28.7 GB of the 5090, so
no GPU run was made).  The probe is `probe_p64_splitk.py` (its output
`probe_p64_splitk.log`); it reads the stored measurements and the tree's own
geometry and does arithmetic.

## The question

The chunk-64 prefill weight pass is 18.51 GB of NVFP4 codes+scales over 68
layer calls: 29.7 ms of the 75.7 ms chunk-64 at 262144 (9.5).  `gemm_nvfp4_p64`
(8.86d, geometry E) measured **119.7 us** on the ffn gate (19968 x 6656,
74.76 MB) at 64 tokens = **624 GB/s**, 2.9x above the 1.79 TB/s floor.

Why the gap?  The block is pinned to **one block per SM**: 512 threads x 100
regs = 51,200 > 65,536/2, and 92,160 B shared > 50 KB.  The grid is therefore
`ceil(rows/128)` blocks against **170 SMs**:

| shape | rows x cols | blocks | wave |
|---|---|---|---|
| attn qgkv | 8704 x 6656 | 68 | 0.40 |
| attn output | 6656 x 4096 | 52 | 0.31 |
| ffn gate | 19968 x 6656 | 156 | 0.92 |
| ffn up | 19968 x 6656 | 156 | 0.92 |
| ffn down | 6656 x 19968 | 52 | 0.31 |

Three of the five projections leave 60-69 % of the card idle.  (Below 60 % of
the bandwidth floor is a geometry/occupancy bug until proven otherwise — this
is that bug.)

## The technique

The same one the decode kernel took at 8.80 (`gemm_nvfp4_w4a16` split-K, which
took the under-filled decode shapes from 447-637 GB/s to ~1 TB/s):

* grid = `tiles * ks`, tile-major (`tile = blockIdx.x % tiles`, `slice =
  blockIdx.x / tiles`) so neighbouring blocks share a row tile's codes in L2;
* slice s owns chunks `[s*cps, min((s+1)*cps, nchunk))`, `cps = ceil(nchunk/ks)`.
  The 5-slot ring, the x double-buffer parity and the ring slot index are all
  over the slice's LOCAL chunk index; the global chunk index still gives the
  byte offsets and the group loop;
* `ks == 1` keeps the shipped epilogue byte-for-byte;
* `ks > 1`: the slice's `P64_NT*4` f32 accumulators go to
  `partial[tile][slice][token][row]`, `__syncthreads()`, `__threadfence()`, a
  shared-int `atomicAdd(tickets + tile, 1)`; the last slice **clears its own
  `d[t][*]` first** (it still holds its own partial, which it just wrote — adding
  onto it would double count the last slice; basalt clears `acc` the same way at
  `window_gemm.cuh:511`), then sums slices `0..ks-1` in order with `__ldcg`,
  writes `acc * ts`, and resets the ticket;
* the launcher owns the persistent partial + ticket workspace, zeroes the
  tickets with one stream `cudaMemsetAsync` (capture-safe), and picks ks to
  minimise `ceil(blocks*ks/170) * ceil(nchunk/ks)` over `{1,2,3,4,5,6,8,10}`
  (`bi_p64_pick_ks`): qgkv -> 5 (2 waves x 11 chunks), attn output -> 3 (1 x 11),
  ffn down -> 3 (1 x 52), ffn gate/up -> 1.  A `BLOOD_P64_KS`-style explicit pick
  is the Blood-level `gemm_nvfp4_p64_ks(..., ks)` (0 = auto), used only by the
  gate; the engine calls `gemm_nvfp4_p64` (ks 0).

## The number (probe)

| | today (ks = 1) | split-K | |
|---|---|---|---|
| 5-shape layer call | 437 us | **240 us** | 1.82x |
| weight pass a chunk-64 | 29.7 ms | **16.3 ms** | -13.4 ms |
| chunk-64 at 262144 | 75.7 ms / 845 tok/s | **61.1 ms / 1047 tok/s** | -19 % |

Cost units (`nchunk` per shape: 52, 32, 52, 52, 156 = 344) -> 189.
Partial traffic the split adds (L2-resident, ~96 MB L2): qgkv ks=5 11.1 MB
(weights 32.6 MB), attn output ks=3 5.1 MB, ffn down ks=3 5.1 MB.

## Built (CPU only; GPU gate pending)

* `fourlane-s4-forward-evidence/prefill-chunk64/p64_kernel.cu`: `gemm_nvfp4_p64`
  gains `int ks, float * partial, int * tickets`; the chunk loop is over the
  slice's local chunks; the `ks == 1` epilogue is unchanged; the split epilogue
  is the ticket protocol above.  ptxas sm_120: **98 regs, 0 spills, 16 B static
  smem** (dynamic smem 92,160 B unchanged, 1 block/SM unchanged).
* `gen_p64.py`: the launcher is refreshed in place; adds `bi_p64_pick_ks`, the
  partial/ticket workspaces, the 12-argument `args[]` launch (all in args[],
  extra = 0 — the 8.80b rule), and `bi_gemm_nvfp4_p64(..., int64_t want)`.
* `cuda.blood` / `sys.blood`: `gemm_nvfp4_p64_ks(..., ks)` + the ks argument on
  `Sys.bi_gemm_nvfp4_p64`; the engine's `gemm_nvfp4_p64` passes 0.
* `prototype/zz_s17_p64_splitk.blood`: parity (ks 3/2/5/8 and the auto pick
  ks = 0 against ks = 1, worst |d| <= 0.05, argmax agree) + rate (the three
  under-filled shapes auto <= 0.75x ks = 1; ffn gate auto <= 1.1x ks = 1).
* fix: the last-slice epilogue clears `d[t][*]` before summing (it still held
  its own partial, which it just wrote — adding onto it double counted that
  slice); `probe_splitk_epilogue.py` models both variants (0.32-0.65 rel err
  for ks 2..10 in the buggy one).

CPU gates: NVRTC sm_120 0 errors (kernel and full shim TU), ptxas 98 regs / 0
spills, gcc `-fsyntax-only` shim rc 0, `gen_p64.py --apply` idempotent, `blood
check`, `blood build blood_inference.main --release` (`LIBRARY_PATH=/tmp`),
`zz_s17_p64_splitk.blood --list`, CPU suites `glimmer_http` 9/9,
`glimmer_sample` 4/4, `pack_engine` 1/1, `zz_s7b_tokens` 4/4, `blood lint` clean
(only pre-existing warnings).

**GPU gate pending** (port 8011 serving, ~28.7 GB used):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood test zz_s17_p64_splitk.blood --release --show-output
```
Expected: all 4 parity arms in bound; the three under-filled shapes auto <=
0.75x ks = 1; ffn gate unchanged (auto = ks = 1).  If green: re-run
`zz_s7t_chunk64_gemm.blood`, `zz_s7w_chunk64.blood`, the full suite, `blood
build blood_inference.main --release`, then promote.

## Credits

* basalt `src/kernels/cuda/window_gemm.cuh:194-217,473-540` (MIT): the
  `(row tile, K slice)` work item, per-slice f32 partials, the per-tile
  `__nv_atomic_fetch_add` device-scope acquire-release ticket, the last slice
  summing partials 0..ks-1 in slice order with `__ldcg`, and the ticket reset;
* llama.cpp `ggml/src/ggml-cuda/conv3d.cu:237-260,343-356` (MIT): the two-phase
  split-K slice bounds;
* our own `gemm_nvfp4_w4a16` split-K (8.80, `bi_w4_pick_ks`) — the same
  technique already shipped for decode on this card.


## Seat promotion (2026-12-29 07:32)

`main-v0.1.0+9.8` = merge `55305ae` (#44 + #46 on top of P2) serves :8011: live prefill 64+1
83.1-86.1 ms (9.6 seat: 100.2-102.3), prefill 200+1 406-411 ms (460.8-463.0), decode unchanged
427.9 ms, same tokens. Log: `seat-9.8-smoke.log`.

## 9.8b: tile-local partial workspace

The split-K partial workspace was sized `tiles*ks*tokens*rows*4` (the kernel indexed
`partial[tile][slice][token][row]` with a full-`rows` stride): 757,596,160 B for qgkv (68 tiles,
ks 5, rows 8704), 265,814,016 B for attn output and ffn down (52 tiles, ks 3), held in one
persistent `g_p64_ws` grown to the max. Only a 128-row slice of each tile's array is ever touched.
`p64_kernel.cu` now indexes `partial[tile][slice][token][row - tile*128]` with a `P64_RS = 128`
stride and the launcher sizes the workspace `tiles*ks*tokens*128*4`: qgkv **11,141,120 B**
(68x smaller), attn output / ffn down 5,111,808 B. Gate `zz_s17` PASS (window 2026-12-29 08:00):
parity unchanged (worst 4.60e-5..5.67e-5, argmax 16/16 0 values out of bound), rates auto 65.103 /
35.968 / 124.747 us (500.6 / 426.4 / 599.3 GB/s) vs ks=1 1.70x / 1.96x / 2.54x.

Seat promotion (2026-12-29 08:02): `main-v0.1.0+9.8b` = `901fe58` serves :8011; live smoke
`seat-9.8b-smoke.log`: prefill 64+1 81.8-82.8 ms, 200+1 403.9 ms, decode 428.1 ms, same tokens;
process memory after smoke 21,762 MiB (9.8: 24,186; fresh 21,668 both).
