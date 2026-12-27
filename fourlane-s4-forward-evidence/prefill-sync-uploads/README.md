# prefill-sync-uploads — the chunk still makes 32 blocking host↔device copies (8.67)

CPU-only probe: the 5090 was serving on port 8011 (25.7 GB used), so no GPU run was made.

## The gap this prices

8.64 moved the prefill loop adapter onto the card and removed the 80 blocking round
trips 8.63 priced. 8.65/8.66 then priced the remaining launches (5,478 a chunk) and the
elementwise fusion. Neither counted the **host-visible path that is still inside** one
eight-position chunk after 8.64:

| what | calls / chunk | source |
|---|---|---|
| `forward_prefill` token-row uploads (`cuda.Gpu.upload`) | 8 | one per position before pass 0 |
| `layer_res8` rope-table uploads (`cuda.Gpu.upload`, `rope_pos` guard) | 16 | cos + sin per position, once a chunk |
| `forward_prefill` head logit downloads (`download_at`, `head_all`) | 8 | one per position |
| **total** | **32** | |

Every one of those goes through the shim's synchronous copy entry points:
`bi_copy_h2d` (`cuda.Gpu.upload`), `bi_copy_h2d_at`, `bi_copy_d2h_at` — each calls
`cudaStreamSynchronize` after the copy, draining the whole stream (the same
drain/refill signature 8.63 measured for the host adapter). The async twin
`bi_copy_h2d_at_async` → `cuda.Gpu.upload_at_async` already exists and is used by
`device_engine.blood`; `forward_prefill` does not use it.

## The number

Bracketed from two stored measurements (no new GPU run):

- the stored pre-8.64 trace's short (<50 µs) sync→next-kernel stalls: **19.87 µs** mean
  (2,309 events);
- 8.63's measured **24 µs** a sync round trip (which included a GEMV, so it is the upper
  bound).

32 blocking copies × 20–24 µs = **0.64 – 0.77 ms**:

- **0.75 – 0.90 %** of the 85.2 ms four-lane chunk;
- **0.38 – 0.46 %** of the 166.3 ms batched chunk.

Cross-check in the stored trace (`/tmp/prefill262k.sqlite`, the same 2.316 s /
96,954-kernel export 8.65/8.66 read):

- 3,804 sync events; 2,309 short stalls averaging 19.87 µs;
- 888 row-size (26 KB) H2D uploads — **0 of them overlap a running kernel**, mean gap
  before 87 µs and after 565 µs: they land at drain points, exactly the signature the
  blocking copy creates;
- the 26 KB copy itself is ~2 µs, so the cost is the stream sync, not the bytes.

`rope_table`'s host build is ~1.4 µs a call × 16 = ~0.022 ms — negligible.

## What the fix is

Not a new kernel: the async upload already exists. A chunk that uploads its eight token
rows and sixteen rope tables on the stream without draining keeps the chunk pipelined
(and removes the sync points the roadmap's prefill-chunk CUDA graph, 8.65, must wait on).
The 8 token-row uploads can go async outright (the caller keeps its host buffer alive);
the 16 rope uploads need either the table kept alive across the async copy or the table
built on the card — the capture prerequisite 8.65 already named.

## What still needs the card

A GPU probe (`zz_s7n_prefill_sync.blood`, next GPU window): time one 262144 batched chunk
with the 32 copy sites synchronous vs async (the `zz_s5_262k` instrument, 166.26 ms
batched today), assert logits bit-identical, and gate on
`replay < eager - 0.5 ms`. Then the ordinary gates (`zz_s6_prefill_parity`,
`zz_s6_prefill_batch`, `zz_s5_262k`, full 39 suite, `blood build --release` with
`BLOOD_PACK` and `LIBRARY_PATH=/tmp`).

## Reproduce

```sh
python3 fourlane-s4-forward-evidence/prefill-sync-uploads/probe_sync_uploads.py
```

(CPU only; reads the tree and `/tmp/prefill262k.sqlite`.)

## Sources surveyed (2026-12-27, licence-checked)

| source | licence | what was taken |
|---|---|---|
| vLLM `vllm/v1/core/sched/scheduler.py` | Apache-2.0 | chunked-prefill token budget (already credited, section 9) |
| SGLang `srt/managers/scheduler.py` + `overlap_utils` | Apache-2.0 | overlap scheduling: launches issued ahead of the result, `forward_stream` |
| FlashInfer `flashinfer/prefill.py` | Apache-2.0 | plan/run split: allocation & compile at plan time, run() only launches |
| llama.cpp `ggml-cuda/ggml-cuda.cu` | MIT | CUDA graph capture of a static kernel DAG |
| TileLang `examples/gemm_sm120/sm120_nvfp4_blockscaled_gemm.py` | Apache-2.0 | sm_120 NVFP4 block-scaled GEMM tile shape |

All are technique-level reading for the prefill focus; no code was copied.
