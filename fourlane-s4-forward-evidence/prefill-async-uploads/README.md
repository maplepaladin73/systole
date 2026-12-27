# prefill-async-uploads — the 32 blocking host↔device copies ordered on the stream (8.68)

The 5090 was serving on port 8011 (25.7 GB used) during this iteration, so no GPU run was made:
this is the wiring change 8.67 priced plus a CPU-only probe that confirms it from the tree.
`blood check` and `blood build blood_inference.main --release` pass; the GPU parity/timing gate
(`zz_s7n_prefill_sync.blood`) is written and waits for a GPU window.

## What changed

8.67 priced 32 synchronous copies inside one eight-position `forward_prefill` chunk after 8.64:

| site | before 8.68 | after 8.68 |
|---|---|---|
| token rows (`forward_prefill`) | `cuda.Gpu.upload` ×8 — blocking | `upload_at_async` ×8 (locals outlive the call) |
| rope tables (`layer_res8` / `layer_res4` / `layer_res`) | `cuda.Gpu.upload` ×16 — blocking | `rope_upload` → `upload_at_async` ×2 per position, source in a per-`Res` host keepalive |
| head logits, `head_all=true` | `download_at` ×8 — blocking | `download_at_async` ×8 + one `cuda.Gpu.sync()` |
| head logits, `head_all=false` (serving) | 1 blocking `download_at` | unchanged (last op before return; caller reads `out` at once) |

New shim entry point: `bi_copy_d2h_at_async` (the twin of `bi_copy_h2d_at_async` the repo already
had) → `sys.blood`, `cuda.Gpu.download_at_async`, admitted in `package.blood`'s `ffi.symbols`.

## The price (bracketed from stored measurements, no GPU run)

- serving prompt chunk (`head_all=false`): **24** blocking copies removed (32 → 8: the 8 head-last
  downloads were not on this arm; 8 rows + 16 rope gone, 1 head download left) — **0.48–0.58 ms**,
  0.29–0.35 % of the 166.26 ms batched chunk;
- speculative-verify chunk (`head_all=true`): **31** removed (32 → 1) — **0.62–0.74 ms**,
  0.37–0.45 % of the batched chunk.

Rates as in 8.67: 19.87 µs stored trace short sync→next-kernel stall, 24 µs 8.63 sync round trip
(upper bound, included a GEMV). `rope_upload`'s host fill is `HEAD_DIM/2` = 64 floats ×2 per
position — the 8.67 ~1.4 µs build, unchanged.

## Decode-path side effect

`layer_res4` / `layer_res` rope uploads are now async too: when a lane's position changes (every
decode step for a live lane), those 2 uploads per lane were blocking. The eager step still ends with
blocking logit `download_at`s, which drain the stream, so the next step's rope overwrite is ordered.

## What still needs the card

`zz_s7n_prefill_sync.blood` (next GPU window):

```sh
BLOOD_PACK=<pack> blood test zz_s7n_prefill_sync.blood --release --show-output
```

- parity: 8/8 argmax, worst logit difference < 0.28 (the 8.24/8.25 bound) against eight
  single-position calls;
- time: batched chunk at 262144 (`head_all=true`) printed against the 8.25 166.26 ms, with a
  sanity gate `usb < 166.26 * 1.05` (the expected saving is inside run-to-run noise).

Then the ordinary gates (`zz_s6_prefill_parity`, `zz_s6_prefill_batch`, `zz_s5_262k`, full 39
suite, `blood build --release` with `BLOOD_PACK` and `LIBRARY_PATH=/tmp`).

## Reproduce (CPU only)

```sh
python3 fourlane-s4-forward-evidence/prefill-async-uploads/probe_async_uploads.py
```

## Sources

No new external technique beyond 8.67's survey (vLLM piecewise CUDA-graph capture, SGLang overlap
scheduling / `forward_stream`, FlashInfer plan/run split, llama.cpp CUDA graphs — all credited in
PERFORMANCE.md section 9): the stream-ordered copy discipline is the one 8.67 named.
