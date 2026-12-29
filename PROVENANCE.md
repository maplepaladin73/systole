# Provenance: what systole is built from, and what it is not

`systole` is an independent engine. It is not a fork, a port or a derivative of any other engine's source,
and no file in this repository is a copy of one.

## What we work from

1. **The model's own bytes and its published architecture.** Muse Glimmer 1.5 is Apache-2.0. Its weights,
   its quantisation recipe (NVFP4 planes: E2M1 codes, UE4M3 block scales, an FP32 tensor scale) and its
   architecture are published by Meta, and the architecture is what `MUSE-GLIMMER.md` describes.
   `PACK-FORMAT.md` describes the container we read. Both are facts about a data format, and a program that
   reads a format and runs an architecture is interoperability, not derivation.
2. **The model file itself, as measured.** Where a description leaves room — the byte order of two codes in
   a byte, the tile a block scale sits in, the row padding — we determine it from the bytes with our own
   reader (`tools/pack_ref.py`) and pin it with fixtures. `fixtures/nvfp4` is that evidence.
3. **Observable behaviour of another engine, when we need an oracle.** A server's logits for a fixed prompt
   are a measurement, like a thermometer reading. Capturing them is how `basalt`'s own journal gave the bar
   to beat in `ROADMAP.md`, and it is legitimate to test against them.
4. **Another engine's documentation of the format**, when it describes the container or the architecture
   rather than its own implementation.

## What we do not do

- **No transcription.** We do not copy source, comments, doc-comment prose, identifier names, file layout,
  function decomposition or kernel structure from another engine into this repository.
- **No reliance on their expression.** Where an engine's documentation describes its *implementation*
  (its kernels, its scheduling, its caches) rather than the model, that description is not a spec. We design
  our own and measure it.
- **No shared code, headers or generated artifacts.** `vendor/` holds our own Blood bindings and one C shim
  we wrote; the CUDA kernels in it, including the NVFP4 GEMV, are ours, measured on this card (see
  `ROADMAP.md` for the shapes and the numbers that chose them).

## Where this was nearly blurred, and the correction

`systole`'s first description of the Glummer forward pass was read partly out of another engine's source,
because the pack's metadata does not record the order of operations and an implementation detail like
`q_scale / sqrt(head_dim)` decides whether the model works at all. That reading established *facts about the
architecture* — which are unprotectable and are also described in the model's own documentation — but it is
recorded here plainly rather than hidden, and the rule above now applies to how such facts get written down:

- `MUSE-GLIMMER.md` cites the model's architecture as the authority, and says where an ambiguity was
  resolved by observation.
- Our implementation is written from that document, in Blood, by us.

If a future reading of any other engine's source is needed to settle a fact, it is recorded in this file,
and nothing but the fact is carried across.

## Technique credits (design, not code)

- **P1a geometry E weight kernel (8.84c)** — `gemm_nvfp4_p64`: 128-row block x CS=2 column
  halves, all <= 64 tokens in one block, 4-stage cp.async ring, f16 x staged double-buffered in
  shared. Technique level from basalt `src/kernels/cuda/window_gemm_nvfp4.cu` (MIT, the
  `nvfp4_wide(nt)` RS/CS/CH/ST/NT instance), basalt `window_gemm.cuh` (MIT, per-warp token-column
  base and NT-wide accumulator) and CUTLASS `examples/79_blackwell_geforce_gemm` (BSD-3,
  block-scaled sm_120 tile). The kernel, launcher and `p64_cvt_x` are written here; the one-launch
  f16 x scratch copies the existing `bi_gemm_nvfp4_tma` `g_xh_ws` pattern in this repository.
- **P1b 32-cell prefill attention H32 (8.86b) and its inner-loop tightening (8.86c)** —
  `kv_attn_partial_h32` + `kv_attn_combine_p64` in
  `fourlane-s4-forward-evidence/prefill-attn64/attn_h32_kernel.cu` / `attn_combine_kernel.cu`.
  Technique level: the staged f16 K/V tile, `ldsm` B-fragments, `pack_h2` P fragments and
  `exp2` online softmax from basalt `src/kernels/cuda/gqa_prompt_i8.cuh` (MIT, lines 160-215);
  the exact-equality rescale skip (no_correction path / `softmax_rescale_threshold_log2`) from
  FlashInfer `batch_invariant/mla/kernel/mla_decode/throughput_2cta/resources.py` (Apache-2.0,
  lines 3205-3225) and `helpers/ops.py` (lines 129-145). The block-cooperative K/V dequant,
  the register Q A-fragment layout, the bank padding (68-u32 / 34-half after the 8.88 stride
  fix -- see PERFORMANCE.md 8.88) and the 32-cell tile geometry are ours; no code was copied.
- **P1a weight kernel v3 (8.86d)** — the bank-padded code/x tiles, the hardware e4m3 scale
  conversion with the shipped LUT's NaN value, the prefetched x double buffer and the 5-slot
  ring are tuning of our own kernel; no new external technique. The ablations that located the
  bank conflicts were run with a local NVRTC + ctypes harness (no profiler counters on this host).
- **P1b attention v4 (8.87)** -- single-f16 Q and P (f16 QK/PV products, f32 accumulate)
  is the FlashAttention-2/3, FlashInfer, vLLM and TensorRT-LLM attention precision; the
  edit is ours (removing the Q/P hi/lo split from our own kernel), no external code
  copied. The live-cache parity gate (zz_s7v2) and the k16 row-stride fix are ours.

- **P1c attention v5 cp.async staging (8.89)** — technique level: the raw-int8 tile issued
  with `cp.async` into a stage and the `wait_group 0; __syncthreads(); issue next` loop are
  basalt `src/kernels/cuda/gqa_prompt_i8.cuh` (MIT, `issue_tile` :281-295, loop :344-350,
  credit in PERFORMANCE.md 8.89); the XOR-swizzled 16-byte piece layout is the reference's
  prompt-i8 swizzle. The k16/v16t padded dequant, the double-buffered scales and the
  single-f16 inner body are this repository's own v4 kernel unchanged.
- **P1c attention v5 mask carry-over (8.91)** — no new external technique: the -1e30 dead-cell
  mask is our own shipped `kv_attn_partial` rule (8.72) and the 8.90 fix (PR #34) re-applied to
  the v5 cp.async kernel after its rebase onto 8.87 dropped it; the `s7v2b` dead-cell arm is ours.
- **P1 chunk-64 wire (8.87)** — `forward_prefill64` / `Res64` and the 18 flat-row twin kernels of
  the b8 family (`gen_chunk64.py`, `BI_CHUNK64_SRC`), wired into `batch_step_duty` as
  `CHUNK64 = 64` and `kv_attend_dev64` through the 8.86 H32 kernel. Design only: the shape of a
  fixed-width prefill chunk dispatched as one batched pass of the weights is vLLM's chunked
  prefill (`vllm/v1/core/sched/scheduler.py`, Apache-2.0) and llama.cpp's prompt batch (MIT); the
  `[rows][n]` flat layout, the row-per-block twins and the wire are written here, and the
  arithmetic is this repository's own 8-position path (`layer_res8`) unchanged.
- **Chunk-64 wire fixes (9.0, 9.1, 9.1b)** — the non-live mask in the H32 score stage mirrors the
  shipped `kv_attn_partial` predicate (own kernel); `res_qk64`'s explicit `krows` row stride is a
  correction of our own generator; the debug probes (`zz_dbg64b/c`, cross-row diff matrices) and
  the rate-arm unit fix are ours. No external technique added.
- **9.3 attention-precision probe + gate extensions** — no new external technique: the probe
  emulates our own H32 v3 (split hi/lo Q/P) vs v4/v5 (single-f16) attention arithmetic on the
  pack's real layer-0 data; the `zz_s7w2` tail-row print and the `zz_s7v2` `s7v2c` one-group
  arm are ours (the single-f16 precision itself is credited in the 8.87 v4 entry above).
- **9.4 zz_s7d_fair chunk-64 recalibration** — no external technique added: the long-prompt
  length and the CPU schedule model are ours (model of our own `batch_step_duty`); the duty-cycle
  idea and its credit are §8.16's.
- **9.6 P2 NVFP4 KV for the global layers** — format level: the NVFP4 KV quantisation (one E4M3
  scale per 16 channels at `amax/6`, E2M1 codes with RNE and the `6*2^-9` scale floor) is basalt's
  `src/kernels/cuda/kv_fp4.cuh`, the same reference format as the NVFP4 weights credited in §8.83;
  the host oracle was checked against `__nv_cvt_float_to_fp8(__NV_E4M3)` and CUDA's own rounding.
  The 288-B cell layout (quadrant-major cells + per-head scales, described in
  `fourlane-s4-forward-evidence/kv-fp4/README.md`), the shared-memory LUT decode (`kv4_lut16`,
  `kv4_slut`, `kv4_h2mul` -- every fp4 value is exact in f16), the `kv4_same2` broadcast path, the
  272-B padded M4 k-tile stride, the fp4 flag threading and the window-layers-stay-int8 policy are
  ours; no external code was copied. The attention kernels and the int8 decode path are unchanged
  from main.
- **9.6b H32 deep-context group cap** — no external technique: the sweep (`zz_p2d_groups`), the
  `kv_span_groups_h32` cap and the `KV_H32_DEEP_GROUPS = 64` value are ours; the group-count policy
  itself is the file's own `kv_span_groups` table.
- **9.6c chunk-64 `res_qk64` launch geometry** — no external code copied. The launch-geometry
  argument (one warp per row, 4 warps a block, shuffle-only reduction: "a block-per-row tree
  would spend its time in __syncthreads") is from basalt's `rms_norm_weighted`
  (`src/kernels/cuda/elementwise.cu:92-115`, MIT, credited in PERFORMANCE.md 9.6); the 128-thread
  target shape is our own `res_qk` / `res_qk8` twin launchers, and the fix (1024 -> 128 threads in
  `bi_res_qk64` plus the generator splice terminator) is ours.
- **9.8 p64 split-K** — no external code copied. The technique is the split-K work item
  (row tile, K slice) with per-slice f32 partials, a per-tile device-scope acquire-release
  ticket, the last slice summing in slice order with `__ldcg`, and the ticket reset: basalt
  `src/kernels/cuda/window_gemm.cuh:194-217,473-540` (MIT) and llama.cpp
  `ggml/src/ggml-cuda/conv3d.cu:237-260,343-356` (MIT) for the two-phase slice bounds, both
  credited in PERFORMANCE.md 9.8; the same technique is already this repository's own
  `gemm_nvfp4_w4a16` split-K (8.80, `bi_w4_pick_ks`).  The p64 `ks`/partial/ticket arguments,
  the slice-local ring index, the `ks == 1` unchanged epilogue, the launcher's workspace and
  `bi_p64_pick_ks` are ours; the arithmetic is the shipped p64 kernel's.
