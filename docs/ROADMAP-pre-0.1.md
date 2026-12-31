# systole — roadmap

> **Status note (2026-12-30).** This is the original pre-0.1 plan, kept as history. Two items are
> retired: the loop adapter (item 10, C6) — a layer-loop pass brought no quality gain, so the engine
> runs the base Muse Glimmer 1.5 30B Unbound NVFP4 with the loop off — and the fine-tuned pack
> (`Amuse-Glummer-30B-v1-NVFP4.basalt`) it was written against. The open capability from this list
> is vision (item 8, C5): see `docs/VISION-STUDY.md`.

## The aim

**Replace `basalt` with systole, serving our own fine-tuned model, on our own GPU.** Then run the same
engine on the DGX Sparks, adding expert streaming so a model larger than one card's VRAM spans the pair.

Two things follow from "our own model". First, the target is not a GGUF off Hugging Face: it is
`~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt`, 19.3 GB in basalt's own container.
Second, the engine has to be validated against *basalt's* numbers on that model, not against llama.cpp
on a 2B: the 2B seed was the proof that Blood can drive a GPU kernel for kernel; the 30B is the job.

The name is the contraction that ejects blood, one beat per token. Its two phases are **diastole** (the
prompt pass, which fills the cache) and **systole** (decode).

## The bar to beat, measured

From `basalt`'s own journal on 2026-12-25, serving `Amuse-Glimmer-30B-v1-NVFP4` (alias
`muse-glimmer-1.5-unbound-loop`) on this card:

| | |
|---|---|
| Decode | 84-110 tok/s per stream at ~4096 generated tokens |
| Prefill | 2387-2412 tok/s |
| Time to first token | 6.3 s for a 14849-token prompt |
| Speculative decoding | spec 16, acceptance 10% |
| Concurrency | 4 lanes (`--max-running 4`), KV pool full |
| Context | 262144, KV in NVFP4 |
| Extras | vision (dynamic), grammar-constrained output, loop adapter from safetensors with 2 passes |
| Memory | 26.3 GB resident with `--vram-reserve-mib 3000` |

## Where systole is

LFM3-Omni-2B, Q8_0 GGUF, 1.84 GB resident, parity 1.5e-5 against a llama.cpp-pinned CPU oracle. Quiet
card, three runs agreeing within 0.5%:

| | |
|---|---|
| Prompt pass (5 tokens) | 5.11 ms/token, **195 tok/s** |
| Decode, 200 tokens | 6.40 ms/token, **156 tok/s** |
| Budget at short context | matvecs 4.16 ms (142 launches, 29.3 µs each), LM head 0.29 ms, host elementwise 0.47 ms |
| GPU duty cycle | **33%** mean utilisation, 146 W mean of a ~575 W limit, 2542-2917 MHz, no throttle |

So: a working single-stream engine for a 2B in Q8, with no tokenizer, no sampler, no server, and two
structural limits — the card is idle two-thirds of every token (142 launches, 142 blocking downloads),
and attention walks a host-side KV cache so decode degrades from 5.11 ms at 5 positions to 6.40 ms at 200.

## The gap to the aim

Read from the pack itself on 2026-12-25 (`PACK-FORMAT.md` has the details and the validation): the target
is `museglimmer`, **dense**, 52 layers (39 sliding-window over 2048, 13 global), hidden 6656, 32 query
heads against 2 KV heads of 128, gated attention with q/gate/k/v pre-fused as one matrix, SwiGLU MLP of
width 19968, centred BF16 norms (`1 + w`), a per-token MLP `input_scale`, embedding and head padded to
202112 rows, plus a DFlash 2 drafter and a vision tower. Weights are NVFP4 at 4.5 bits: E2M1 codes, one
UE4M3 scale per 16 values, an FP32 tensor scale. There is **no expert routing in this model** — expert
streaming belongs to the model after it.

Nine things stand between the seed and the aim. The first four are about being an engine at all; the rest
are about being *this* engine on *this* model.

1. **A pack reader.** `BASALTMF` v2/v3: a 64 KiB header (magic, version, up to 511 section records with
   part, offset, size and SHA-256), sections 2 MiB aligned. Sections include `meta` (JSON holding the
   source GGUF metadata and default sampling), `tokenizer/<file>` (tokenizer.json, vocab.json,
   merges.txt), tensor blobs at `kTensorAlign` with offsets in `meta.tensors[name]`, a drafter, and a
   vision projector. Documented in `basalt/docs/model-file.md` and `include/basalt/core/model_format.hpp`
   — readable without basalt's code, and the `meta` section means our existing GGUF metadata parser does
   the shape and tokenizer work once the container is open.
2. **NVFP4 weights.** The pack is 4-bit with block scales, not Q8_0. Dequantisation must be fused into
   the GEMV the way Q8_0 already is, in the same kernel shape.
3. **The FP32 companions**: `<stem>.scale` per projection and `<stem>.input_scale` for the MLP, plus
   centred norms (`1 + w`). Cheap, and wrong without them.
4. **Tokeniser, sampler and an HTTP server** — the engine cannot be driven by a human today (the prompt
   is five hardcoded ids).
5. **KV in VRAM, NVFP4 or fp8**, pooled to 262144 context instead of a host `Vec` capped at 512.
6. **Continuous batching, 4 lanes.** Decode is bandwidth-bound, so lanes should nearly scale.
7. **Speculative decoding** with the pack's own drafter (MTP/DSpark), which is where basalt's spec-16
   and 10% acceptance come from.
8. **Vision**: the projector in the pack, plus the encoder.
9. **Grammar-constrained sampling.**
10. **The loop adapter** *(retired 2026-12-30)*: a LoRA-style safetensors adapter applied twice per
    token. Not in the pack; it is a separate file. It ran, and brought no quality gain — the engine
    serves the base Glimmer with the loop off.

## Phase A — finish the seed's plumbing (2B, Q8_0)

Acceptance criteria are the point; each item is done when its test passes.

- **A1 KV cache in VRAM, attention on the device.** *Accept when* decode is flat within 10% from 8 to
  4096 positions and parity holds. Costs 100 MB at 4096.
- **A2 Tokenizer** (BPE from the GGUF). *Accept when* it reproduces the golden prompt's five ids and
  round-trips text.
- **A3 Sampling** (temperature, top-k, top-p, seeded). *Accept when* a fixed seed repeats and the
  distribution matches llama.cpp at temperature 0.8.
- **A4 HTTP server**, OpenAI-compatible and streaming. *Accept when* `curl` streams and first-token
  latency and tok/s are within 5% of the in-engine loop.
- **A5 Batching, 4 lanes.** *Accept when* batch 4 gives at least 1.5x one stream's aggregate.
- **A6 Launch overhead.** Fuse the projections that share an input (`WQ|WK|WV|WGATE` read `xn`;
  `FFN_GATE|FFN_UP` read `h`) into one GEMV each, then one CUDA graph per token. *Accept when* the duty
  cycle is above 70% and short-context decode is above 400 tok/s on the 2B.

## Phase B — open the pack and validate against basalt

- **B1 Pack reader** in Blood: header, section table, `meta` JSON, `tokenizer/*`. *Accept when* it lists
  the sections of `Amuse-Glummer-30B-v1-NVFP4.basalt` and parses its metadata to the same values basalt
  reports. **Done for the container and `gguf`/`meta` offsets**: `vendor/pack/pack.blood` reads the
  header of the real 19,307,681,259-byte pack, checks every section is 2 MiB aligned and inside the file,
  reads windows of the 19 GB section, and refuses a window past its end. `meta` is still JSON that nothing
  parses yet — the repacker reads tensor offsets from `tools/pack_ref.py`'s fixture instead.
- **B2 NVFP4 fused GEMV.** *Accept when* it matches a host dequantise-then-multiply on random blocks
  within 1e-5, the way the Q8_0 kernel does today. **Done, and met with room**: `vendor/pack/nvfp4.blood`
  carries the four-bit arithmetic (both code tables match the Python reference bit for bit; a 16384-value
  window of the real `blk.0.ffn_down.weight` matches within 1.86e-9, one f32 ulp, and 64 probes spread
  over row blocks and scale tiles agree to the same), and `gemv_nvfp4` agrees with it to 7.15e-7 against
  sums of terms of 2.69.
  **The honest number is 1.03 TB/s, and the card can do 1.69.** Three measurements, all on a quiet
  card, all now tests so none can be quoted without the others:

  | what | bytes | time | rate |
  |---|---|---|---|
  | the same kernel, 6656 x 19968, which fits in the 96 MB L2 | 74.8 MB | 71 us | 1.05 TB/s |
  | the same kernel, 16384 x 19968, twice the L2 | 184 MB | 178 us | 1.03 TB/s |
  | `read_bench`: sixteen bytes a thread, no arithmetic at all | 512 MB | 317 us | **1.69 TB/s** |

  The first row is the trap this document fell into once: 74.8 MB of weights sit in cache, so tuning
  against it chose the wrong shape. Eight rows a block won there (67 us) and loses cold (188 us);
  sixteen rows wins cold (179 us) and loses warm (71 us). The cold number is the one a decode step
  lives in.
  So the kernel is at 61% of what this card streams with no arithmetic, and the arithmetic is not what
  costs it: sixteen-byte loads and float4 shared reads were both measured and moved nothing (994 against
  979, then 1.03 TB/s). What is left is the access pattern — 16 warps reading 16 separate 10 KB rows,
  so the DRAM sees thousands of interleaved streams — and that is the open question, not a matter of
  adding instructions.
  At 1.03 TB/s the 18.4 GB a token reads is **17.9 ms, 56 passes a second**. `basalt`'s 84-110 tok/s
  cannot be 18.4 GB a token: at ~2.6 accepted draft tokens a pass it is 0.6-0.8 TB/s of weight traffic,
  which this kernel already beats per pass. What stands between that and a served token is everything
  else in the forward pass, and that is the next thing to build.
- **B3 A reference fixture from basalt itself.** Capture top-k logprobs for a fixed prompt from
  `basalt`'s API while it is up, exactly as llama.cpp's top-20 served the 2B. *Accept when* the fixture
  is committed and systole's logits match it within a stated tolerance. Without this, every later number
  compares systole to systole.
- **B4 A Blood repacker** into our own layout (`PACK-FORMAT.md`): codes and scales as separate
  row-major planes, scales untiled once at repack time, and tensors grouped by kernel call
  (`attn_qgkv`; `ffn_gate_up` fused by us; `attn_output`; `ffn_down`) so a layer costs four launches
  rather than five. *Accept when* the repacked file round-trips: every tensor dequantises identically
  before and after.
- **B5 Metadata-driven shapes** replace the `N_LAYER`/`N_EMBD`/`N_FF` constants. *Accept when* the 2B
  model still passes its golden test with no shape constants left.

## The arithmetic of the finish line: 4 lanes of 262144 positions

The owner's target is Glummer looped, serving four lanes of 262144 positions on this one card. That number decides
the design, so it is worth writing down before the code exists, in bytes:

| what | per position, per layer | 4 lanes x 262144 |
|---|---|---|
| keys and values, fp16 | 1 KiB (2 kv heads x 128 x 2 values x 2 bytes) | 13 global layers: 13.6 GB; 39 window layers: rings of 4096 positions, 0.6 GB |
| the same, int8 (a scale per 64 channels) | 0.66 KiB | 9.0 GB + 0.4 GB |
| the same, nvfp4 (a scale per 16 channels) | 0.35 KiB | 4.8 GB + 0.2 GB |
| text weights, embedding and head | — | 17.1 GB of codes, scales and norms |

So **fp16 keys and values do not fit**: 17.1 + 13.6 + 0.6 = 31.3 GB against a 32.6 GB card, with nothing else
resident and no room for the forward pass's own buffers. int8 brings it to 26.5 GB and nvfp4 to 22.1 GB, which
is why the KV quantization is not an optimisation to add later but a precondition of the target. The window
layers can stay fp16: their rings are bounded by the window, not by the context.

Throughput at the same time: one pass reads 17.1 GB of weights and serves every running lane at once, so at the
measured 1.03 TB/s a pass is 16.6 ms and four lanes get four tokens from it — 60 tokens/s across the batch,
15 a lane, and roughly 39 a lane once speculative decoding accepts 2.6 drafts a pass.

## Lanes: measured, and why the first kernel does not pay

Decode is bound by reading 17.1 GB of weights a token: at the measured 1.06 TB/s that is 16.1 ms, or
62 tokens/s for one lane, and four lanes should return four tokens from the same pass. The four-lane
GEMV written for that is in `glimmer_lanes.blood` and it is *bit for bit* the four single-lane results,
but it costs **4.5 passes**, so batching as it stands is slower than serving one lane.

The measurement, 12288 x 19968 of codes and scales, 138 MB, larger than the card's 96 MB of L2:

| variant | one pass | cost |
|---|---|---|
| one lane, activations staged in shared memory | 130 us, 1.06 TB/s | 1.00 |
| four lanes, activations staged in shared memory | 588 us | 4.56 |
| four lanes, activations read through the cache | 588 us | 4.52 |

Both variants land on the same wall at about 8 TB/s, the shared-memory and L2 rate rather than the DRAM
rate, and the cause is the traffic ratio: a row consumes sixteen values for each of four lanes, 256
bytes, for every nine bytes of codes. One lane consumes 64 bytes for the same nine, which is why one lane
saturates DRAM and four do not.

The fix is fewer activation reads, not a wider tile: a warp holds *one* lane's sixteen values in
registers and applies them to several rows before moving to the next lane. That divides the activation
traffic by the rows a warp keeps, leaves the codes to be served from L1 because the lanes share them,
and needs no more registers than the single-lane kernel. Expected: about one pass, so four lanes at
roughly four times one lane's throughput. Until that kernel lands the engine serves one lane per pass,
and the four-lane path is correctness-only.

## Phase C — serve at parity

- **C1 KV in VRAM at NVFP4/fp8 with a pool to 262144.** Seven times the 4096 budget.
- **C2 Continuous batching to 4 lanes.** *Accept when* aggregate throughput at 4 lanes is at least 3x
  one lane on the 30B.
- **C3 Speculative decoding with the pack's drafter.** *Accept when* acceptance rate and net tok/s are
  within 10% of basalt's on the same prompt.
- **C4 Grammar-constrained sampling**, **C5 vision**, **C6 the loop adapter (retired)**.
- **C7 The number that matters.** The bar is 84-110 tok/s on the 30B; the 2B does 156 today. Beating
  basalt on the 30B is the point of the project, and the way there is the launch overhead: 142 launches
  and 142 blocking downloads per token are what hold the card at 33% duty cycle. Fusing the projections
  that share an input into one launch, then one CUDA graph per token, turns that into one submission and
  applies to the seed and the target alike. That work belongs in Phase A as A6.

## Phase D — the Sparks, and expert streaming

- **D1 Verify sm_121.** Architecture discovery is in the code (`cuDeviceGetAttribute`, `sm_121` on a
  GB10); there is no route to the Spark from this host yet, so this is untested hardware, not untested
  code.
- **D2 MoE routing and expert streaming**, for the model after this one: the target here is dense, so
  nothing in Phase B or C needs a router. Then tier the expert weights across VRAM → system RAM → SSD
  and stream only the routed experts per token, which is the technique Christopher Owen's experiments
  describe (referenced in the DGX Spark forum's DeepSeek-V4.1-Flash thread). **The owner has the reference; do
  not build this from a forum summary.** *Accept when* a model whose experts exceed one card's VRAM
  generates at a rate worth serving.
- **D3 Split one model across both machines** (layer split first, expert split second) and measure the
  pair against basalt on one card.

## Phase E — publish

Flip `maplepaladin73/systole` public, rename this folder from `research/blood-inference-engine`, and
write the README around the measured numbers. Not before A2-A4 hold: an engine whose only input is five
hardcoded ids is a seed, not a release.

## Decisions and state

- **2026-12-25 — name: systole.** Phases are diastole (prefill) and systole (decode). Repo renamed from
  `blood-inference-engine`.
- **2026-12-25 — maintenance window, `basalt` stopped on the owner's word.** 26.3 GB freed, 29.3 GB free,
  ComfyUI's models unloaded. Restart with `~/maintenance/restart-basalt.sh` on the host; the
  transient unit's definition is saved beside it. **`basalt` is down until that script runs**, and B3
  needs it up again to capture the reference fixture.
- **2026-12-25 — measurement protocol.** Numbers are comparable only when taken the same way: check the
  card is quiet (`nvidia-smi`, 0% over 20 s), time device work *before* any CPU-oracle loop (OpenBLAS
  leaves threads spinning and doubles a token's host cost), and report three runs.
