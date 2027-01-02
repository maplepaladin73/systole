# CREDITS — where the ideas come from

Systole is one model, one architecture, one card: almost every technique we use has an author
elsewhere. This registry records where each idea came from, what we took from it, and which
systole PR is the consequence. Add a row (and say so in the PR body) whenever a study or PR
takes a technique from outside. "Considered, not used" is recorded too: a rejected idea with a
source is knowledge; an unattributed one is a rumour.

Policy: papers are cited by first author, title and arXiv id; upstream projects by repo and
the file/flag/PR; local prior art by systole doc + PR + the measured run. Numbers without a
source do not belong in `PERFORMANCE.md` or `DECODE-200.md` (the rule those files already
state). Credit for an idea is the source's; credit for a measurement is the commit/window that
produced it.

## Decode and speculation

| idea | origin | what we took / plan | systole |
|---|---|---|---|
| Speculative decoding (draft-then-verify, lossless) | Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 — arXiv:2211.17192 | the draft/verify split and the acceptance rule | n-gram spec (8.37, 8.58); DFlash chain (PR #94 study, D2) |
| Speculative sampling for LLMs | Chen, Borgeaud, Irving, Lespiau, Sifre, Jumper, *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023 — arXiv:2302.01318 | same idea from the sampling side; lossless seeded acceptance | seeded acceptance (`spec_accept_s`), 8.58 |
| Seeded (lossless) acceptance at temperature | systole 8.58 (our design; position-seeded draw reproduced by the verify rows) | accept prefix where verify rows agree; losslessness gate | `glimmer_draft.blood`, zz_s36 gates |
| Tree verification | Miao et al., *SpecInfer: Accelerating Generative LLM Serving with Tree-based Speculative Inference and Verification*, 2023 — arXiv:2305.09781 | tree-shaped draft candidates verified in one pass | D2 phase 2 (tree verify) |
| Dynamic draft trees | Li et al., *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees*, 2024 — arXiv:2406.16858 | adaptive tree shape per step | D2 phase 2 (tree verify) |
| EAGLE hidden-state drafting | Li, Wei, Zhang, Lu, *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*, ICML 2024 — arXiv:2401.15077 | tap hidden states → small draft head (pattern) | considered; Glimmer has no trained EAGLE head; DFlash fills this role |
| EAGLE-3 training-time-test scaling | Li et al., *EAGLE-3: Scaling up Inference Acceleration of LLMs via Training-Time Test*, 2025 — arXiv:2503.01840 | pattern reference only (needs training) | considered, not used |
| Multiple decoding heads | Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, 2024 — arXiv:2401.10774 | parallel heads (pattern) | considered, not used (no trained heads in the pack) |
| Block-diffusion drafter | *DFlash*, arXiv:2602.06036 (cited in SPEC-DRAFT-STUDY) | 16-token block draft in one shot | D2: `docs/SPEC-DRAFT-STUDY.md`; `glimmer_dflash.blood` |
| DFlash-2 assistant weights | Meta Models, `Muse-Glimmer-1.5-30B-NVFP4-assistant` (HF, Apache-2.0); 125 `dflash.*` tensors inside our pack, 1870.2 MB | the trained drafter itself; shares embedding/head = tokenizer-compatible | D2-1..D2-4 |
| `--spec 16` + drafter semantics / batched propose | basalt reference engine (fork `maplepaladin73/basalt`): `src/models/museglimmer/drafter.*`, `batch_draft.cpp`, `spec/dflash2_block.hpp`; atlas `docs/design/dflash2-batched-propose.md` | acceptance measurement (75% nodes, 5.75 tok/window), taps [1,13,25,37,49], selector design, parity bar | SPEC-DRAFT-STUDY §3-§5; D2 |
| `--draft-p-min` (drop low-probability drafted tokens) | llama.cpp (`ggml-org/llama.cpp`), speculative decoding flags | threshold on draft probabilities (not target logits) | D2-5 / `BLOOD_SPEC_PMIN` (re-attempt after #93's negative) |
| Adaptive window width from draft confidence (basalt sizes windows 1/6/7/16 by joint chance) | basalt reference engine (`maplepaladin73/basalt`), `src/models/museglimmer/drafter.*` and `spec/dflash2_block.hpp`; comparison captured in `BASALT_XRAY.md` | policy-only env-gated fallback from the configured wide `BLOOD_SPEC_W` to the stock eight-row verify when a lane's measured acceptance is poor; default off | this PR (`BLOOD_SPEC_W_ADAPTIVE`) |
| Multi-token prediction (MTP) | Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction*, 2024 — arXiv:2404.19737; DeepSeek-V3 tech report arXiv:2412.19437 | considered as a family; Glimmer ships DFlash, not MTP | considered, not used |
| External-draft / MTP hooks | NVIDIA TensorRT-LLM (`DRAFT_TOKENS_EXTERNAL`) — github.com/NVIDIA/TensorRT-LLM | API shape for swapping the drafter | D2-4 wiring |
| `method: "dflash"` serving config | vLLM `--speculative-config` (github.com/vllm-project/vllm) | confirms in-pack drafter + block 16 serving shape | SPEC-DRAFT-STUDY |

## Serving, memory and batching

| idea | origin | what we took / plan | systole |
|---|---|---|---|
| PagedAttention / paged KV | Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, SOSP 2023 — arXiv:2309.06180; vLLM | block paging of the KV cache | #88, `docs/kv-paging.md` |
| Prefix caching with an LRU pool | vLLM automatic prefix caching (vLLM docs, `design/prefix_caching.md`); RadixAttention | shared-prefix KV reuse (pool of 4) | #85, `BLOOD_PREFIX_POOL` |
| RadixAttention | Zheng et al., *SGLang: Efficient Execution of Structured LLM Programs*, 2023 — arXiv:2312.07104; sgl-project/sglang | radix tree over shared prefixes | #85 took the Lite shape; D4c considers the full tree |
| Chunked prefill | Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024 — arXiv:2403.02310 | prefill in chunks with decode steps | `BLOOD_PREFILL_CHUNK` (#96) |
| Continuous batching | Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022 — usenix.org/conference/osdi22/presentation/yu | many lanes, shared weight pass | 4/8/16-lane serving (#89) |
| 8-lane / 16-lane serving geometry | our own `docs/serve8-design.md`, #89, PR #69/#74 (W4A16 wiring) | lane count vs duty cycle | #89; #69/#74 triage (D1e) |
| CUDA graphs | NVIDIA, CUDA C Programming Guide — "CUDA Graphs" (docs.nvidia.com/cuda/cuda-c-programming-guide/) | capture the step/chunk launch graph | decode-step graph negative (WORKPLAN batch 1); prefill graph negative (#98); revisited only if headings change |
| Structured output (FSMM/GBNF analog) | llama.cpp GBNF grammar (ggml-org/llama.cpp) | grammar-shaped token masking | #90, FSMM |

## Numerics and kernels

| idea | origin | what we took / plan | systole |
|---|---|---|---|
| full-fp32 attention over stored KV | basalt reference (fp32 full-context attention); our s44 root-cause analysis | fp32 prefill attention fixes the f16 stored-KV degradation | #86 (windowed layers), #92 (`BLOOD_ATTN_PREFILL_F32`) |
| FP8 KV cache | NVIDIA TensorRT-LLM (`fp8_kv` / KV cache quantization) — github.com/NVIDIA/TensorRT-LLM; llama.cpp `-ctk q8_0` | e4m3 paged global-layer KV | #95 (`BLOOD_KV_FP8`) |
| FP8 context FMHA | NVIDIA TensorRT-LLM (`--use_fp8_context_fmha`) | fp8 attention path (assessment only) | D2/D3 folded into #95 measurements |
| Low-bit KV quantization (reference) | Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, 2024 — arXiv:2402.02750; Lin et al., *QServe: W4A8KV4*, 2024 — arXiv:2405.04532 | per-channel/low-bit KV study references | considered; revisit only if VRAM at 262k + drafter is tight |
| FlashAttention | Dao, Fu, Ermon, Rudra, Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022 — arXiv:2205.14135 | IO-aware tiling of attention | H32 attention design; `bi_kv_attn_batch_h32` |
| PTX MMA / tcgen05 / wgmma | NVIDIA PTX ISA — docs.nvidia.com/cuda/parallel-thread-execution/ | what sm_120 exposes for wider MMA | D1d study (C1 closed at mma.sync issue ceiling; #97) |
| Profiling method | NVIDIA Nsight Systems (developer.nvidia.com/nsight-systems), Nsight Compute (developer.nvidia.com/nsight-compute) | per-kernel verify-step breakdown | D0 |
| CUDA X-Ray | aktor-lab/cuda-xray (MIT) — github.com/aktor-lab/cuda-xray; Lasse (`@lasse_ai`, Maxrio9) and Niklas Lenz (`@niklaslenz_ai`, Nipale-ai); workflow adapted from Metal X-Ray by Jason Titus | nsys trace ingestion, hierarchical Amdahl ranking (`inspect`/`next`), structural-lever and SM-fill analysis, `ablate` screening | D7, `docs/DECODE-BREAKDOWN.md` section 10 |
| NVFP4 weights / W4A16 GEMV | NVIDIA TensorRT-LLM NVFP4 / FP4 quantization documentation; our `bi_gemv_nvfp4*`, `bi_gemm_nvfp4*` | pack format, tensor-core GEMM | s33 tensor-core GEMM, 8-lane W4A16 (#69/#74) |
| W8A16 shared-memory swizzle (bank-conflict variant) | basalt `src/kernels/cuda/window_gemm.cuh` (`swz` 16-byte XOR swizzle, MIT); our own bank-conflict diagnosis for the w8a16 `scode`/`sxf` strides and the p64 v3 row-padding analysis in `vendor/cuda/shim.c` | XOR code pieces by `(row & 7)`; pad `sxf` token rows 256 -> 264 halves (528 B); launcher flag `BLOOD_W8A16_SWZ`, default off | Plan A, `PERFORMANCE.md` §9.10 (#135) |

## Inputs and robustness

| idea | origin | what we took / plan | systole |
|---|---|---|---|
| Vision tower geometry, preprocess, splice | basalt `src/models/museglimmer/vision/*`; pack keys `museglimmer.vision.*`, `museglimmer.dflash.*` in `meta.gguf_kv`; Meta Glimmer 1.5 model | tower (50 blocks, width 1536, ff 8960, 16 heads, patch 14, merge 2, temporal 2), prompt placeholders `<|patch|>` / `<|video|>`, image/video ids | `docs/VISION-STUDY.md` (#100), D6 |
| Chat/vision template rendering | the pack's chat template (tools, date, reasoning, image/video placeholders) | what the model expects as input | chat renderer, vision splice (S4) |
| Error contract (400/404/413/503, JSON error bodies) | our own serve4 design (`glimmer_serve4.blood` docs) + OpenAI-compatible HTTP conventions | error shapes and limits | D5 audit, `docs/SERVE-ERRORS.md` |

## Local prior art (our own, credited to the runs)
- `docs/WORKPLAN-2026-12-30.md` (#84), `docs/WORKPLAN-R2.md` (#91): batches, rules, measured
  round-1/2 results — the numbers this plan builds on live there and in the window logs.
- `docs/SPEC-DRAFT-STUDY.md` (#94): the DFlash-2 study and its measured anchors.
- `docs/VISION-STUDY.md` (#100): the vision study.
- `docs/PERFORMANCE.md`, `docs/serve8-design.md`, `docs/kv-paging.md`:
  engine measurements and designs.
- `docs/HANDOFF.md`, `docs/ROADMAP-pre-0.1.md`, `docs/OPERATING.md`: the operating record.
