# P3 wire — wide chunks (512/2048 positions) with chunk-wide attention

The wide-chunk prefill landed as `perf/prefill-wide` (PR #65, v0.0.25). This directory holds the
evidence: the gate log and the CPU-only compile checks. The design note that motivated the kernels
is `prefill-w4a4/README.md` (P3: chunk 512/2048 with the block-scaled FP4 GEMM).

## What changed

* `prototype/vendor/cuda/shim.c`
  * `kv_attn_partial_h32` is generalized from a hard-coded 64 query rows to any `nbatch` up to
    `BI_ROWS_MAX` (2048): the grid becomes `2 * qtiles` x `groups` with `qtiles = ceil(nbatch/4)`,
    the kernel decodes `kvh = blockIdx.x / qtiles`, `tile = blockIdx.x - kvh*qtiles`,
    `end_max = npos + nbatch - 1`, and a last-tile `active = pb < nbatch` guard keeps dead rows
    from reading Q out of range or writing a partial. At `nbatch = 64`, `qtiles = 16` and the
    decode is exactly the old `>>4` / `&15`, so the serving 64-row call is bit-identical
    (regression gates `zz_s7v2_attn_parity`, `zz_s7v_attn_h32`, `zz_s7w_chunk64` all pass unchanged).
  * `bi_kv_attn_batch_h32` launches that grid and sizes the snapshot checks by `nbatch`.
  * Every row-batched (chunk) launcher cap (`rows`/`nbatch`/`npos > 64`) is raised to 2048; the
    `gemm_nvfp4_p64` token cap stays 64 — wide chunks run the a4 GEMM, which is generic in tokens.
* `prototype/vendor/cuda/cuda.blood` — the same caps exist in the Blood wrappers; raised to
  `ROWS_MAX = 2048` there too (the wrappers are where the first wide-call failure surfaced).
* `prototype/glimmer_kv.blood` — `kv_put_dev64`/`kv_snap_dev64` accept up to `CHUNK_WIDE` rows; the
  lane snapshot scratch grows to `CHUNK_WIDE` slots; `kv_attend_dev64` takes `rows` (default 64)
  and, for `rows > 64`, caps the group split at `2048 / rows` (never below 1): a wide batch already
  fills the card through its query tiles, so a deeper split only grows the partial buffer
  (`rows * 32 * groups * 130 * 4` bytes).
* `prototype/glimmer_prefill64.blood` — `CHUNK_WIDE = 2048` (= `WINDOW`, so a windowed ring wraps at
  most once per chunk); `res64_new_sized(rows, logit_rows)` sizes the activation set for any
  width; the wide rope table goes up in one synchronous upload (the fixed 4096-float keepalive
  holds only 64 rows); `layer_res64`/`forward_prefill64` take `rows` up to `CHUNK_WIDE` and coerce
  `a4 = true` for `rows > 64` (the p64 kernel caps at 64 tokens).
* `prototype/glimmer_lanes.blood` — the serving chunk arm takes a wide chunk of up to
  `CHUNK_WIDE` positions when more than 64 remain. The wide activation set is allocated for the
  chunk and released after it, not held by `LoopDev`: the 262K four-lane gate (`zz_s5_262k`) has no
  headroom for a resident 2048-row set (that was the one regression a resident set caused).

## CPU-only checks (no GPU touched)

* The full shim translation unit (all 16 `BI_*_SRC` parts, extracted by a C program that includes
  `shim.c`) NVRTC-compiles for `sm_120a` with rc = 0 (only the pre-existing name-linkage warnings).
* `ptxas -arch=sm_120a -v`: `kv_attn_partial_h32` still uses 168 registers, 0 spill stores/loads,
  1536 B static smem, 64 HMMA in SASS — the generalization adds no register pressure.
* `gcc -fsyntax-only prototype/vendor/cuda/shim.c` rc 0; `blood check` ok;
  `blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`).

## Gate `prototype/zz_s21_prefill_wide.blood` (GPU window, BLOOD_PACK = the parity pack)

Log: `gate-zz_s21.log` in this directory (two official runs, branch `90c0736`).

* Parity, unwrapped (512 wide vs 8 x 64 chunk-64, all 512 logits, `head_all = true`):
  **worst 0.0, argmax 512/512** — the wide chunk is bit-identical to the chunk-64 loop it replaces.
* Parity, wrapped windowed ring (pos0 = 2048 = `KV_RING`, wide 512 vs 8 x 64, last position):
  **worst 0.0, argmax equal** — the wide 512-row snapshot path is exact.
* Rate (2048 wide vs 32 x 64, `head_all = false`, median of 3):
  run 1: wide 863.2 ms = 2372 tok/s, loop 1415.2 ms = 1447 tok/s, **ratio 1.64x**
  run 2: wide 862.8 ms = 2374 tok/s, loop 1417.3 ms = 1445 tok/s, **ratio 1.64x**
  Gate asserts >= 1.5x. Wide-chunk GPU phase split (run k=0): pass0 149.3 ms, entry 2.3 ms,
  core 158.8 ms, coda 88.5 ms, head 0.73 ms.
* Regression suite in the same window, all green: `zz_s7v2_attn_parity` 3/3, `zz_s7v_attn_h32`,
  `zz_s7w_chunk64`, `zz_s20_prefill64_a4`, `zz_s19_w4a4`, `zz_s6_prefill_parity`,
  `zz_s6_prefill_batch` 3/3, `zz_s5_262k` 2/2.

## Reading the number

The isolated GEMM slice projection (zz_s19_w4a4) was ~12,860 tok/s at 2048 tokens — compute only.
End-to-end at a 2048 span the wide chunk measures 2,373 tok/s vs the loop's 1,445 tok/s (1.64x):
at this span attention over 2048 positions is a large share of the chunk and it does not shrink
with width, so the win is the amortised weight pass and the fewer launches, not the attention.
At deeper spans (the seat's 8K/32K operating points) attention dominates both arms and the ratio
narrows; the seat re-measurement is in PERFORMANCE.md 9.5.

Credit: the chunked-prefill shape is vLLM's `enable_chunked_prefill` (Apache-2.0) at a wider
chunk, as credited for P1 in 8.x/9.x; the ring KV write and the wrapped-snapshot attention are this
engine's own.
