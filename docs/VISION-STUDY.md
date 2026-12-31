# Vision inputs — study

**Status (2026-12-30): study only** — no engine change, no serving change, no GPU
window. This is the first capability step after the loop adapter was retired (a
layer-loop pass on the model brought no quality gain; the seat runs basic Muse
Glimmer 1.5 30B Unbound NVFP4). It supersedes ROADMAP item 8, "the projector in
the pack, plus the encoder".

## 1. Scope

Accept image content parts on the chat route, run the Muse Glimmer vision tower
over the `v.*` tensors the pack already stores, and splice the projector's rows
into the text prompt in place of the placeholder tokens. Video is a later stage.

Non-goals: retraining, changing the text tower, generation-side media output,
decoding containers inside Blood before the image path is proven.

## 2. What is already there (main `9626d0f`)

- `glimmer_chat.blood` renders content parts as the template's placeholders:
  `image`/`input_image`/`image_url` → `<|patch|>`, `video`/`input_video`/
  `video_url` → `<|video|>` (ChatPart 1 and 2). Every other template input is
  rendered too: tools, atem calls, reasoning effort, date, response_format. The
  chat route on :8011 applies it (`glimmer_serve4.blood` → `chat_render4`).
- Special token ids from the pack vocabulary: `<|image_start|>` 200080,
  `<|image_end|>` 200081, `<|vid_start|>` 200082, `<|vid_end|>` 200083,
  `<|vid_frame_separator|>` 200087, `<|image|>` 200090, `<|video|>` 200091,
  `<|patch|>` 200092. `meta.gguf_kv` carries `museglimmer.image_token_id`
  200092 and `museglimmer.video_token_id` 200091.
- `meta.gguf_kv` carries the vision geometry (section 3).
- The pack holds 659 `v.*` tensors, **1.731 GB** of stored weights:
  MXFP8 (type 46) 150 tensors / 1.196 GB, NVFP4 (type 45) 50 / 0.387 GB,
  BF16 409 / 0.147 GB, F32 scales 50.
- Nothing decodes an image, expands a placeholder into tokens, runs the tower,
  or splices rows. That is this work.

## 3. What the reference does (basalt, `src/models/museglimmer/vision/*`,
`serve/models/museglimmer.py`, `session_prompt.cpp`)

### 3.1 Prompt expansion

- A picture: the template's one `<|patch|>` becomes `<|image_start|>`, one
  `<|patch|>` per merged cell of the picture's plan, `<|image_end|>`.
- A video: `<|video|>` becomes `<|vid_start|>`, per two-frame group
  `Time: {t:.1f}s` and one `<|video|>` per merged cell, groups joined by
  `<|vid_frame_separator|>`, then `<|vid_end|>`.
- The engine reads the projector's rows **in place of the placeholder tokens'
  embeddings after the embedding's norm**, at plain sequential positions and
  under the causal mask. Positions advance for every image row; the text tower
  just sees them as ordinary rows.

### 3.2 Image plan and preprocess

- The image is decoded (stb_image), alpha composited over white.
- `smart_resize` to whole **28-pixel cells** (patch 14 × merge 2), at most
  `max_image_tokens` = 4096 cells, aspect ratio as near as whole cells allow,
  small pictures scaled up. Ties settle as Python's set order (the reference
  reproduces that order exactly).
- Resize: antialiased LANCZOS on uint8, width first (torchvision's CPU kernel
  weights for the transformers processor; Pillow's for video).
- Values: `(v - 127.5) / 127.5`.
- A cell is 2 × 2 patches of 14 px; a picture's row count is the number of
  cells. A still is one temporal patch of two identical frames (temporal patch 2).

### 3.3 Tower (pack keys `museglimmer.vision.*`)

| key | value |
|---|---|
| block_count | 50 |
| embedding_length | 1536 |
| feed_forward_length | 8960 |
| attention.head_count | 16 (head dim 96) |
| attention.layer_norm_epsilon | 1e-5 |
| full_attention_pattern | full attention on every 4th layer (index 3, 7, ...), 32×32-patch windows otherwise |
| patch_size / merge_size / temporal_patch_size | 14 / 2 / 2 |
| position_grid | 32 |
| rope.freq_base | 10000 |
| projector_hidden_size | 4096 |
| max_image_tokens | 4096 |
| max_video_frame_tokens | 256 |
| video_fps / video_max_frames / video_compression_ratio | 2.0 / 600 / 4 |

Tensors: `v.patch_embd` BF16 [1176, 1536] (14·14·3·2), `v.position_embd` BF16
[1536, 1024] (32×32 grid), `v.ln_pre`/`v.ln_post` BF16 [1536] + bias;
per block `v.blk.N.ln1`/`ln2` BF16 [1536] + bias, `attn_qkv` MXFP8
[1536, 4608] + BF16 bias [4608] (q, k, v stacked), `attn_out` MXFP8
[1536, 1536] + bias, `ffn_up` NVFP4 [1536, 8960] + F32 scale + bias [8960],
`ffn_down` MXFP8 [8960, 1536] + bias [1536]; `v.adapter_fc1` BF16
[6144, 4096], `v.adapter_fc2` BF16 [4096, 4096], `v.projection` BF16
[4096, 6656] (text width).

- ln_pre → 50 blocks: ln1 → qkv (MXFP8, MXFP8-quantized activations, UE8M0
  per 32 values) → attention (16 heads × 96, full or window, RoPE θ 10000 on
  the 2D grid) → attn_out → residual; ln2 → ffn_up (NVFP4 codes widened to
  BF16 once) + bias → GELU(erf) → ffn_down → residual. All projections carry
  BF16 biases.
- Post: ln_post → pool×pool average (pool = sqrt(video_compression_ratio) =
  2 for video, 1 for stills) → 2×2 shuffle in raster order → fc1 6144→4096
  GELU → fc2 4096→4096 GELU → projection 4096→6656 → RMS norm with the text
  epsilon → one fp32 row of 6656 per cell.
- Splice: rows go in place of the placeholder tokens' embeddings after the
  embedding norm, at plain sequential positions, causal mask as usual.

### 3.4 Video

- Frames sampled at `video_fps` 2.0, at most `min(600, video_max_frames)`
  frames, an even count; each pair of frames is one temporal group; a group's
  time is its first frame's.
- Each frame's plan uses 56-px cells (28 × pool=2), at most
  `max_video_frame_tokens` = 256 cells per frame. After ln_post each pool×pool
  square of a group's patches is averaged to one row; the tower itself is the
  same.
- The reference reads video through FFmpeg (NVDEC or software) — not portable
  to this repo as-is.

## 4. Risks and cost

- **Memory.** 1.731 GB of vision weights on a 32 GB card where the seat holds
  22.3 GB at 262k/4 lanes. The reference streams the tower from pinned host
  memory two layers at a time and lends the prompt path's device buffers to the
  encoder. Ours must either stream the same way or find spare VRAM — that is
  the first question a window has to answer.
- **KV.** One maximum picture is 4096 positions: 4096 rows in each of 52
  layers, about **0.21 GB per lane** at f16 KV (4096 × 52 × 2 × 2 × 128 × 2 B).
  Four concurrent max pictures would need ~0.85 GB extra on top of the paged KV
  budget. The scheduler's context check (prompt + max_tokens ≤ 262144) applies.
- **No kernels yet**: no MXFP8 GEMM, no window attention, no vision RoPE, no
  image decoder in Blood. The existing paths are NVFP4/BF16 text GEMMs, causal
  attention, and 2D-free RoPE.
- **Numerics.** The processor's resize and `smart_resize` are part of parity;
  the exact weights format (MXFP8 activation quantization) is part of parity.
  A CPU oracle comes before any kernel.
- **First kernel in a fresh process** can JIT-fail or run slow: warm up.
- **Prompt cost.** 4096 image rows are 4096 positions of prefill (~0.8 s at
  today's 5k tok/s chunked prefill, before the tower itself).

## 5. Staged plan (slow and steady; gates before any GPU window)

- **S0 — geometry and ids gate (CPU, Blood).** Parse the pack's
  `museglimmer.vision.*` keys and the two token ids; a `zz_s*` gate checks the
  values against a dump. No kernels, no GPU, no server change.
- **S1 — preprocess oracle (CPU).** `smart_resize` plan, resize, normalize,
  patchify for synthetic fixtures; a numpy oracle and the Blood implementation
  must match to tolerance. Decide the image decoder (stb_image vendored via the
  C-vendor pattern, or raw RGB first) in this stage.
- **S2 — CPU encoder oracle.** numpy implementation of the 50 blocks + post for
  a small grid; compare against basalt's `vision_parity.cpp` / `vision_test.cpp`
  goldens where they are self-contained.
- **S3 — CUDA encoder kernels + parity gate.** MXFP8 GEMM/BF16 GELU/RMS,
  window and full attention, RoPE, streamed weights; bring up in a deliberate
  GPU window with the seat's VRAM accounted and warmup; compare rows against S2;
  price one 4096-cell picture (time, VRAM).
- **S4 — splice and prefill.** Expand `<|patch|>` runs in the chat render
  /serve path; override the embedding rows after the embedding norm; gate:
  text-only requests stay identical, an image prompt produces sensible text.
- **S5 — HTTP API.** OpenAI content parts: `image_url` data URI (base64), size
  and count limits, refusal codes; the `BLOOD_VISION` flag off by default;
  OPERATING.md updated.
- **S6 — video.** Only after images work; frame sampling needs a host-side
  FFmpeg or an external pre-decode step.

## 6. Open questions before coding

1. Is streamed staging of the tower required at 262k/4 lanes, or is there
   enough spare VRAM to load it once? Measure idle and busy seat.
2. Which resize parity do we gate: bit-exact `smart_resize` + LANCZOS, or a
   tolerance A/B with a noted delta?
3. Decoder: vendor stb_image or accept decoded RGB on the request layer?
4. Does the `BLOOD_EMBD_GPU` embed path allow a post-norm row override for free,
   or does prefill need a new "rows" input mode?
5. Can we capture golden rows for an in-repo synthetic fixture (no image
   files) from the reference, so the gates do not depend on an external binary?

## 7. First concrete deliverable

S0: the vision geometry reader plus its `zz_s*` gate, then S1 with one synthetic
fixture. No GPU, no serving change.
