# prefill-wrapped-ring — the ring-wrap interleaved arm batched with a pre-batch snapshot (8.72)

CPU-only iteration: port 8011 was serving on the 5090 (~25.7 GB used), so no GPU run was
made. 8.71 priced the interleaved arm (850 launches a chunk at depth, 714 removable; corrected
by the lead's review from 650/546) and left
the design; this iteration builds it and leaves the GPU gate to run.

## What was built

`layer_res8` now takes a third arm for a windowed layer whose 2048-slot ring has wrapped:

```
if kv_batch_ok(...)                 { kv_put_dev8; kv_attend_dev8 }              // 2 launches
else if kv_batch_wrap_ok(...)       { kv_snap_dev8; kv_put_dev8; kv_attend_dev8_wrap } // 3 launches
else                                { 8 x (kv_put_dev; kv_attend_dev) }           // 16 launches
```

- **`kv_snap_b8`** (shim.c): one block per batch offset k, 128 threads; copies the ring slot
  of position `pos0 + k` (512 B cells, 4 f32 scales) into snapshot row k before the batch's
  `kv_put_b8` overwrites it. One launch, 8 x 512 B + 8 x 16 B scratch per lane.
- **`kv_attn_partial_m`** grows two optional arguments (`snap_cells`, `snap_scales`). The staged
  tile is shared by the eight warps, so the resolution is a pure function of the staged position
  `p`: an old position (`p < npos - 1`) whose slot the batch overwrote
  (`k = (slot - (npos - 1)) % cap`, `k < nbatch`) stages its bytes from snapshot row k, and a
  batch position (`p >= npos - 1`) stages its own ring slot. The arithmetic after staging does
  not change; with `snap_cells == 0` the shipped path is untouched. (A first cut resolved by the
  staging thread's warp index, `k > pb`, which is not the reading warp: the gate caught it at
  worst 1.73; position-based staging brings it to 0.0074.)
- **`kv_batch_wrap_ok`** (glimmer_kv.blood): the windowed && `pos0 + n > cap` condition, plus the
  group-count agreement `kv_batch_ok` already checks. `kv_attend_dev8_wrap` is the wrapped form
  of `kv_attend_dev8` (same `kv_attn_batch_m` + combine, snapshot buffers from the lane scratch).

### The two kernel fixes this needed (the batch_m kernel had never seen a wrapped window)

The 8.25 `kv_attn_batch_m` was only ever called through `kv_batch_ok`, which refused wrapped
windowed layers, so its window-bound handling had only ever seen unwrapped spans:

1. **the group's lower bound** was `lo = end_max - cap = (npos + 7) - cap`, which is the *last*
   warp's window start; the first warp of a straddling batch reads from `max(0, npos - cap)`.
   Now `lo = npos - cap` (when `windowed && npos > cap`), which is ≤ every warp's `my_lo`.
2. **the per-warp lower mask**: `my_live` masked the upper end only; a warp whose window starts
   above the tile start (`my_lo = max(0, my_end - cap)`) now also masks `n < my_lo_off`.
   `my_lo` is 0 whenever the batch does not reach the ring, so the unwrapped path is bit-identical.

`probe_snapshot.py` also literally emulates these bounds and the snapshot index formula; both
its checks and the serial interleave agree over 12 chunk starts (straddling, fully wrapped,
and the last unwrapped chunk).

## Launch census (from the tree, CPU-only)

`forward_prefill`'s schedule is **68 layer calls a chunk**, not 52: pass 0 walks `0..CORE_END`
(34 calls: 26 windowed, 8 global), the core walks `CORE_START..CORE_END` again with the mixers
(16 calls: 12 windowed, 4 global), the coda walks `CORE_END..N_LAYER` (18 calls: 13 windowed,
5 global) -> **51 windowed + 17 global**.

| arm | launches a layer call | launches a chunk at depth (17 global + 51 windowed) |
|---|---|---|
| batch (`kv_batch_ok`) | 2 | 34 |
| wrapped (`kv_batch_wrap_ok`, 8.72) | 3 | 51 x 3 = 153 |
| interleaved | 16 | 51 x 16 = 816 |
| **chunk total** | | **850 -> 187, 663 removed** |

If the wrapped arm cost the unwrapped 2 (no snapshot), the chunk would be 136 launches and
remove 714; the snapshot's own launch adds 51, so 663 is the 8.72 figure.

## Price (brackets from stored calibrations; the GPU number is the gate)

Against the 8.70 measured batched chunk at 262144, head_all=true (53.32 ms):

| basis | removed launches | saving | share of 53.32 ms chunk |
|---|---|---|---|
| 8.69 measured calibration (4,760 removed -> 11.76 ms) | 663 | 1.64 ms | 3.1 % |
| 1.603 us / launch (host submission, 8.65) | 663 | 1.06 ms | 2.0 % |
| 267 ns / launch (trace ordinary gap, 8.65) | 663 | 0.18 ms | 0.3 % |

(The fully batched 714-launch bracket is 1.76 ms / 3.3 %, 1.14 ms / 2.1 %, 0.19 ms / 0.4 %.)

The earlier 8.71 section's 650/546 counted 52 layer calls; the lead's review corrected the
schedule to 68 (850/714). The 8.71 section has been updated with the corrected census.

## Ring cap = window + 7 (the lead's alternative design (a)) vs this snapshot design (b)

Design (a) makes the windowed ring 2056 slots (window 2048 + the 7-slot ring hole) so the batch's
eight writes cannot clobber any key the eight positions read: no snapshot launch, no snapshot
buffers, and the wrapped arm costs the same 2 launches as the unwrapped one (saving 51 launches
vs 8.72's 663-removal = 1.08 ms more at the 8.69 calibration). It was evaluated and not chosen:

- the kernels derive the window from `cap` (`lo = npos > cap ? npos - cap : 0`,
  `kv_span_groups(l.groups, min(npos, cap))`, and the `kv_attn_partial`/`_f`/`_m` kernels' mask
  `my_end <= cap`), so a 2056 ring would attend 2056 positions, not 2048, unless every kernel
  gains a separate window constant; and `kv_bytes`, the `kv_layer_at` capacity checks, the
  windowed group table and the existing tests that assume `cap_window == KV_RING` would all
  need the ring size separated from the window size;
- the snapshot design (b) keeps the ring at 2048 and every existing window geometry bit-identical,
  adds one launch a wrapped layer call (the 51 above) and two per-lane scratch buffers (8 x 512
  + 8 x 16 B), with the branch in the staging block once a position, not in the dot inner loop.

## GPU gate (run, green)

`prototype/zz_s7p_wrapbatch.blood` both arms pass:

1. parity on a 32-slot window ring at three chunk starts (28 straddling, 29 wrapping 5, 33 fully
   wrapped): worst |d| **0.0074** wrapped vs interleaved against a 0.05 bound (the 0.05 is
   zz_s7j's attention-output bound; exact 0.0 is not available because the batch's group split
   and tile start are the union's, not each position's -- section 8.6's reason). Caches are
   filled through position 28 so no start reads an unwritten slot.
2. rate: `forward_prefill` batched at 262144 measures **45.09 / 45.11 / 45.32 / 45.35 ms**
   (zz_s7p, zz_s7n, zz_s7p again, zz_s7m) against 53.32 ms at 8.70 -> 8.0 ms, 15.0 per cent.

Full-model parity `zz_s7n_prefill_sync`: worst 0.16403 of logits, 8/8 argmax equal (unchanged
from 8.68/8.70). Regression suite: 17 files green (counts in PERFORMANCE.md 8.72 and
`gpu-gates.txt`), `blood build blood_inference.main --release` ok.

## Survey (technique + credit)

Read for this iteration (design only, no code copied):

- **FlashInfer** (Apache-2.0) `flashinfer/prefill.py` — plan/run split; the per-span group count
  is still the engine's own `kv_span_groups`. No new mechanism.
- **vLLM** (Apache-2.0) `vllm/v1/worker/gpu_model_runner.py` — CUDA-graph capture shapes; the
  prefill-chunk graph is still 8.65's 5.3 % ceiling; not built.
- **SGLang** (Apache-2.0) `python/sglang/srt/model_executor/input_buffers.py` — buffer reuse for
  captured shapes; the snapshot buffers are per-lane scratch in `KvScratch` (same pattern as
  `part8`), not captured.
- **TileLang** (Apache-2.0) `examples/gemm_sm120/sm120_nvfp4_blockscaled_gemm.py` — sm_120 NVFP4
  tiled GEMM; unchanged, prefill GEMM is already on the shipped tiled design.
- **llama.cpp** (MIT) `ggml-cuda.cu` — CUDA-graph capture for the KV step; unchanged.

The snapshot resolution is the engine's own ring-wrap correctness boundary (8.6), not an
external design: the wrap is a snapshot of the 8 overwritten slots plus an index test in staging.

## Evidence files

- `probe_snapshot.py` / `probe_snapshot.log` — serial vs snapshot-resolved reads, and the literal
  kernel-bound emulation, over 12 chunk starts; snapshot size.
- `probe_launch_count.py` / `probe_launch_count.log` — the launch census and three-way price.
- `nvrtc_check.py` — CPU NVRTC compile of the embedded kernel unit (sm_120), names present.
- `gates.log` — CPU-only gate record (transcript of the commands run).
- `gpu-gates.txt` — the GPU gate results (2026-12-27, card free).
