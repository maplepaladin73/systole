# Design study: compute-kernel roadmap for the Gimmer-30B looped engine on RTX 5090 (sm_120)

Research-only study, December 2026, by the "Inference design study" sub-agent session (ground rules:
permissively licensed sources only, technique-level adoption with provenance, no code copying).
Ground truth: decode step 94.4 ms (~80 ms weight GEMV + ~14 ms attention/elementwise, 4 lanes,
262K ctx); prefill chunk 139.7 ms (~59 ms weights + ~61 ms attention + ~20 ms elementwise/launch
gaps). Streaming ceiling 1.69 TB/s. No hardware counters available, so every recommendation below is
paired with a timing-based probe. Credits get recorded in PERFORMANCE.md section 9 as each item
lands; this file is the roadmap the work follows.

## 1. Executive summary

One architectural fact dominates everything: **sm_120 (consumer Blackwell) has no tcgen05/TMEM**
([Blackwell GPU wiki](https://0xsero.github.io/blackwell-gpu-wiki/blackwell/sm100-vs-sm120/),
[lna-lab sm120 notes](https://github.com/lna-lab/blackwell-geforce-nvfp4-gemm/blob/main/docs/sm120-architecture.md)).
The fast paths in FA4, TRT-LLM sm100 kernels, Machete and cuDNN sm100 batch-invariant GEMM do not
exist on this chip. The good news: sm_120 does have `mma.sync` with **block-scaled NVFP4
(m16n8k64, scale_vec::4X)** and all Ampere-class int8/bf16 mma shapes
([nvfp4-train-sm120](https://github.com/Shengboj0324/nvfp4-train-sm120), corroborated by
[llama.cpp Blackwell NVFP4 PRs](https://github.com/ggml-org/llama.cpp/pull/22196) and
[CUTLASS example 72 targeting SM12x](https://github.com/NVIDIA/cutlass/blob/main/examples/72_blackwell_narrow_precision_gemm/72b_blackwell_nvfp4_nvfp4_gemm.cu)).
Both of our instruction-bound kernels have a tensor-core route on this exact silicon.

The five highest-ROI moves:

1. **Tensor-core prefill attention (GQA head-packing into the mma M dimension).** Our diagnosis
   (57 issued instructions per (position, q-head) item, perfectly batch-linear timing) says
   issue-bound, not memory-bound. An `mma.sync` dot replaces ~256 scalar MACs per item with ~0.06
   warp-instructions, leaving ~6-8 scalar ops/item for online softmax and fragment loads -- a ~7x
   issue reduction: 2,949 us -> ~0.3-0.5 ms per global-layer call, approaching the 79 us memory
   floor (134 MB / 1.69 TB/s). Expected: **61 ms -> 3-6 ms** (save ~55 ms/chunk). Confirmed by
   re-running the batch-linearity probe: batch-time slope vs positions should collapse and plateau
   at the bandwidth floor.
2. **Rebuild the weight path as a tensor-core GEMM with in-register dequant** (llama.cpp MMQ /
   Marlin lineage), then optionally native NVFP4 mma. Industry anchor on this exact GPU: llama.cpp
   generates Qwen3.8-27B NVFP4 at 80-84 tok/s ([llamaperf 5090 page](https://llamaperf.com/gpu/rtx-5090)),
   i.e. ~15 GB of weights/token at ~1.2 TB/s = **70% of peak**. Our 230-310 GB/s is ~4x below that.
   Expected: **80 ms -> ~16-20 ms decode weights; 59 ms -> ~16 ms prefill weights**. Confirmed by a
   GEMM microbenchmark vs the trivial stream kernel: target >=60% of 1.69 TB/s at M=4-8.
3. **Batch the serialized attention launches across (layer x lane).** 408 serialized windowed
   attends (~11 ms prefill) and per-layer decode calls become one launch with grid = layers x
   lanes x splits (FlashDecoding split-KV + FlashInfer's layer-batched "plan-and-run" scheduling).
   Expected: **~11 ms -> <1 ms prefill windowed; decode attention ~14 ms -> ~6-9 ms**.
4. **CUDA-graph the fixed 68-iteration loop.** The loop body is a static kernel DAG -- the ideal
   CUDA-graph case, stronger than typical engines because there is no MoE routing variance.
   Launch overhead ~2-4 us/launch; several hundred launches per step explain much of the ~20 ms
   gap budget. Expected: **20 ms -> 8-12 ms prefill; a few ms decode**.
5. **Numerics probe harness first (S).** Two open questions gate items 1-2: int8-Q (s8xs8 IMMA) vs
   bf16-Q (dequant-K) attention dots, and W4A8/W4A4 activation quantization for native fp4 mma.
   Build the parity probe (0.15 logit bound, argmax 16/16, 8/8 vs single-lane path) before
   committing kernel shapes.

Projected steady state: decode 94.4 -> **~28-30 ms (~145 tok/s aggregate, 3.4x)**; prefill chunk
139.7 -> **~30-35 ms (4x)**. Weights stop being 85% of the budget; the engine becomes genuinely
bandwidth-bound, which is the correct end state for one GPU reading 18.4 GB/token.

## 2. What the reference engines actually implement (evidence)

### 2.1 Prefill attention at long context

- **FlashAttention-3** (Hopper, MIT, [arXiv 2407.08608](https://arxiv.org/abs/2407.08608)):
  software pipelining + warp specialization + in-register transposition for WGMMA, 740-840 TFLOPS
  fp16 = 75-85% of peak compute on H100.
- **FlashAttention-4** (March 2026, MIT, [arXiv 2603.05451](https://arxiv.org/html/2603.05451v1),
  [Tri Dao's writeup](https://tridao.me/blog/2026/flash4/)): 1,605 TFLOPS on B200 (71% utilization);
  co-designed around tcgen05 + TMEM; attention forward is now bottlenecked by exp, not matmul.
  **None of its machinery exists on sm_120** -- adopt the lesson (tensor cores make softmax
  bookkeeping the residual scalar cost), not the code.
- **FlashInfer** (Apache-2.0, [arXiv 2501.01005](https://arxiv.org/pdf/2501.01005),
  [docs](https://docs.flashinfer.ai/api/attention.html)): ragged/paged batches as one block-sparse
  matrix; load-balanced "plan-and-run" scheduling across (request, head, KV-split); tensor-core
  GQA kernels that pack the group dimension into MMA rows -- reports 2-3x over scalar GQA decode
  paths ([blog](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html)); active FP8/NVFP4-KV
  attention work on Blackwell ([PR #10002](https://github.com/flashinfer-ai/flashinfer/pull/10002)).
- **vLLM** (Apache-2.0, [attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/)):
  on Blackwell prefill defaults to TRT-LLM ragged / FA4 / FlashInfer, with TRTLLM attention kernels
  restricted to sm_100/sm_103 -- not auto-selected on sm_120. On our chip, the mma.sync template
  style (FlashInfer's non-tcgen05 path, FA3-style without WGMMA) is the reference shape.
- **llama.cpp** (MIT): fused FlashAttention-style kernel with GQA handled by packing heads into
  the row dimension, int8 dots via dp4a/tensor-core paths where quantized; its few-row/small-batch
  handling is the most relevant production code for M=4-8 attention anywhere.

Achievable bandwidth fraction for our shape (32 q x 2 kv x 128d, int8 KV, 8 positions): the kernel
reads 134 MB/layer and is memory-bound once tensor cores are used. Anchors: FlashInfer's bf16 decode
reaches up to ~90% of peak bandwidth in good configurations, while a badly-shaped XQA config ran
at 18% ([flashinfer issue #5998](https://github.com/flashinfer-ai/flashinfer/issues/5998)) -- shape
matters more than anything else. For 8-position batches plan on **60-75% of 1.69 TB/s**, i.e.
~100-120 us per global layer call, ~2-3 ms total. Instruction budget: our 57 scalar instr/item
drops to ~6-10 (online softmax + fragment loads) + 0.06 warp-instr/item of mma; predicted call time
2.7 ms -> 0.3-0.5 ms, floor-limited after that. Larger K-tiles (256 positions) cut the per-item
softmax ops further.

### 2.2 Decode attention

Production engines all use **PagedAttention / FlashDecoding-style split-KV with a combine kernel**
([FlashDecoding writeup](https://www.llms.blog/posts/flashdecoding-how-sequence-partitioning-solved-the-memory-bandwidth-bottleneck-in-llm-generation));
FlashInfer adds plan-based load balancing so 4 lanes x 17 layers fill whole waves. For our windowed
layers the per-call KV is only 1.08 MB (2048 x 528 B), so the win is not split-KV -- it is **launch
batching**: one kernel with grid = (51 layers x 4 lanes) reads 220 MB = 0.15 ms at full BW. Decode
global layers: ~9.4 GB across 4 lanes -> **5.6 ms floor**, ~8 ms at 70% (this does not reconcile
with the stated 7.3 GB KV total; flagged in section 7). GQA decode with tensor cores (run the
prefill-style kernel for decode, M = 32 heads x 4 lanes = 128 rows = 8 m16 tiles) applies directly.
**Nothing better than split-KV + wave-sized launches exists for the serial windowed path** -- the
improvement is in what the launch contains, not the launch pattern.

### 2.3 Weight GEMV/GEMM

- **Marlin** ([arXiv 2408.11743](https://arxiv.org/html/2408.11743v1), via vLLM Apache-2.0):
  fp16 x int4 mixed-input GEMM; near-ideal 4x speedup held up to batch 16-32 because it stays
  memory-bound; dequant in registers with lop3-based bit tricks feeding mma fragments. The
  canonical answer to "dequant GEMV is issue-bound."
- **Machete** ([Red Hat article](https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel)):
  Hopper WGMMA successor -- **not portable to sm_120** (no wgmma).
- **llama.cpp on Blackwell** (MIT): native NVFP4 MMQ kernels dispatching FP4 weights directly to
  block-scaled mma ([PR #22196](https://github.com/ggml-org/llama.cpp/pull/22196)), plus a
  **few-row MMQ for 2-24 token batches** ([PR #31533](https://github.com/ggml-org/llama.cpp/pull/31533),
  [PR #32610](https://github.com/ggml-org/llama.cpp/pull/32610)) using W4A8 (8-bit activations) in
  the small-batch regime; reported 1.7-2.4x over Q4_K_M on RTX 50-series. The closest public
  analogue to our exact problem (small-batch NVFP4 on sm_120).
- **CUTLASS / vLLM nvfp4**: block-scaled NVFP4 GEMM via tcgen05 on sm_100 (~1,100+ TFLOPS at huge
  batch on B200, [HF blog](https://huggingface.co/blog/apsys/blackwell-nvfp4-comparison)); sm_120
  support is newer and patch-driven ([vLLM PR #21309](https://github.com/vllm-project/vllm/pull/21309),
  [lna-lab/blackwell-geforce-nvfp4-gemm](https://github.com/lna-lab/blackwell-geforce-nvfp4-gemm)
  -- Apache-2.0, 175 tok/s on a 35B MoE on a 5090).

Crossover answer: at M=4-8 the right move is a single mma-based GEMM kernel (pad M to 16; the
wasted lanes are free since we're memory-bound) -- do not maintain separate GEMV and GEMM paths.
Expected realistic fraction for batch 4-8 vs NVFP4: **60-70%** (the 80-84 tok/s 27B datapoint
implies ~70% on this GPU today).

### 2.4 Elementwise / launch overhead

Standard practice: **CUDA graphs** with per-shape captured graphs (vLLM/SGLang style,
[production writeup](https://www.llms.blog/posts/cuda-graph-capture-in-production-llm-serving-dynamic-batch-bucketing-static-memory-pooling-and-kernel-launch-elimination));
fusion of norm+residual+quantize chains into producer epilogues (TRT-LLM/vLLM RMSNorm-quant
fusion); and for the extreme case, **megakernels**: Stanford Hazy Research's Supersonic (MIT,
[blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles),
[repo](https://github.com/HazyResearch/Megakernels)) and Mirage Persistent Kernel (Apache-2.0,
[repo](https://github.com/mirage-project/mirage), [paper](https://arxiv.org/html/2512.22219v1))
fuse the whole forward pass into one persistent kernel, reporting 1.2-6.7x latency wins at small
batch. Our fixed 68-iteration DAG makes CUDA graphs the cheap 80% win; a megakernel of the loop
body is the expensive endgame.

### 2.5 Looped models

Looped/recurrent depth is shipping (GLM-5.4, NVIDIA Dory 2.0, Grok 4.8), but there is **no public
kernel-level work specific to looped inference** -- engines treat it as an ordinary long sequence of
layer calls. Two implications: (a) the static kernel sequence is the best CUDA-graph capture case in
any engine (no data-dependent dispatch); (b) since the 18.4 GB weight read happens once per token
regardless of loop count, there is no weight-reuse trick to mine -- L2 persistence cannot help
(96 MB L2 vs 18.4 GB; our own L2-resident GEMV measured only 409 GB/s, so L2 residency is not the
fix for the GEMV anyway; literature gains from cudaAccessPolicyWindow are ~1.1x,
[docs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)).
The loop-specific lever is amortizing per-iteration overhead: graphs now, persistent megakernel later.

## 3. Prioritized roadmap

| # | Technique | Source + license | Changes in our kernel | Expected effect | Numerics risk | Size |
|---|---|---|---|---|---|---|
| 0 | Numerics probe harness | internal | Decides int8-Q vs bf16-K attention dot; W4A8/W4A4 weight path | De-risks 1-3 | is the gate | S |
| 1 | TC prefill attention: GQA-packed mma.sync, online softmax | FlashInfer Apache-2.0; FA3 MIT | Replace scalar dot with mma tiles; pack (8 pos x 16 q-heads/KV-head) into M | 61 -> 3-6 ms prefill attn | Medium (int8-Q) / near-zero (bf16-K) | M |
| 2 | Layer x lane-batched attention launches | FlashDecoding MIT; FlashInfer Apache-2.0 | One launch: grid = layers x lanes x splits, fused combine | Decode attn 14 -> 6-9 ms; windowed 11 -> <1 ms | Low | S |
| 3 | Weight path stage A: in-register dequant + mma.sync GEMM | llama.cpp MMQ MIT; Marlin via vLLM Apache-2.0 | 128-bit packed loads, packed cvt dequant, bf16 mma, scale in epilogue | Decode weights 80 -> 16-20 ms; prefill 59 -> ~16 ms | Low-Medium (fp32->bf16 activations) | M |
| 4 | CUDA graphs over the 68-iteration loop + elementwise fusion | vLLM/SGLang Apache-2.0; TRT-LLM Apache-2.0 | Capture per (phase, chunk, lanes) graphs; fuse norm+residual chains | Prefill overhead 20 -> 8-12 ms | None | S |
| 5 | Weight path stage B: native block-scaled NVFP4 mma m16n8k64 | llama.cpp PRs MIT; CUTLASS ex72 Apache-2.0; [Colfax tutorial](https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/) | Activations quantized online, weights fed raw to mma | Maybe -2-4 ms beyond stage A | High (activation quant) -- probe 0 first | L |
| 6 | Persistent megakernel of the loop body | Supersonic MIT; Mirage Apache-2.0 | Whole iteration as one persistent kernel | Removes remaining gaps; est. 1.2-2x | Low-Medium | L |

## 4. Top-5 detail

### 4.1 Tensor-core prefill attention

Per global layer, per KV head: M = 8 positions x 16 q-heads = 128 rows = 8 m16 tiles; K/V tile =
128 positions x 128 dims, streamed once and reused by 8 M-tiles. Two dot options: (a) **s8 path** --
quantize Q per-head to int8 (per-head fp32 scale folds into the pre-softmax scale), dot in s8 IMMA,
un-scale in epilogue; (b) **bf16 path** -- convert int8 K/V to bf16 in registers (amortized 256x by
GQA+batch) and use bf16 mma. Option (b) is numerically near-free; option (a) is faster but adds
Q-quant error on top of the existing KV-quant error. Keep the current ring/wrap and 512 B-row
layout -- only the inner loop changes. Predicted: ~7 instr/item -> 0.3-0.5 ms/call, then
memory-floor-bound (~2-3 ms for 17 layers at 60-75% BW).

Validation: existing gates (0.15 logit parity, argmax 16/16 and 8/8); new probes: (1) batch-
linearity rerun -- time vs {1,2,4,8} positions must flatten toward the byte-count/time slope of the
trivial stream kernel; (2) A/B s8 vs bf16 dot under the parity gate at 262K; (3) timing vs
bytes/1.69 TB/s as the reported efficiency metric.

### 4.2 Weight GEMM, stage A: fast dequant + mma

One kernel template, M = 16 (pad 4 or 8 rows), N = output dim tiled across the grid, K = hidden dim.
Inner loop: 128-bit global loads of packed NVFP4 (8 elements) + fp8/e4m3 block scales -> packed cvt
to bf16 pairs -> mma m16n8k16 accumulate in f32 -> per-16-element scales applied once per K-slab in
the epilogue (constant across M). Instruction estimate ~1.9 ms of issue vs 10.9 ms memory floor ->
memory-bound, target 60-70% BW -> **~16-18 ms per pass**. Both decode (M=4) and prefill (M=8) use
the same kernel.

Validation: bit-compare dequant values against the existing scalar dequant for a sample tensor;
then 0.15/argmax end-to-end. Probe: bandwidth microbench vs the trivial stream kernel; sweep
K-tiles {64,128,256}; report achieved GB/s.

### 4.3 Stage B: native NVFP4 mma (conditional on probe 0)

Fused online quantizer: quantize the hidden-state slab to nvfp4 blocks immediately after the
preceding norm kernel, then the same GEMM skeleton as 4.2 with zero dequant instructions and k64
mma. Only buys ~2-4 ms beyond stage A. **Build only if probe 0 shows W4A4 or W4A8 passes the
parity gates**; llama.cpp chose W4A8 for few-row batches, which suggests 4-bit activations are the
riskier side. Loop-amplified quantization error over 68 iterations must be measured per-layer.

### 4.4 Layer x lane-batched decode attention + fused windowed path

Global layers: grid = 17 layers x 4 lanes x S splits, S chosen so blocks = 170 x k; each block
runs the 4.1 kernel over its KV slice for its lane (M = 32 q-heads = 2 m16 tiles); combine kernel
merges 17 x 4 x S partials. Windowed layers: grid = 51 x 4 = 204 blocks (~1.2 waves), each walking
its 2048-position ring with wrap-around as two sub-tiles. Expected decode attention: floor 5.6 ms
-> **6-9 ms achieved**.

Validation: sum-of-bytes/1.69 TB/s per launch as the efficiency metric; parity gates (LSE merging
exact up to fp32 rounding); timing must be sublinear in launch count vs today.

### 4.5 CUDA graphs + elementwise fusion

Capture one graph per (phase, chunk-size, lane-count) key -- the kernel DAG is fully static across
the 68 iterations, so a decode graph contains the entire step. Requires moving dynamic scalars into
device-side buffers or a small set of graph variants per chunk size. Fuse the per-iteration
elementwise chain (norm + residual + scale apply) into the GEMM epilogue and the attention
epilogue, cutting kernel count per iteration to ~3. Validation: graph-vs-eager delta at fixed
shapes; no numerics risk.

## 5. Do-not-build list

- **Memory-side attention restructurings** (divide hoisting, unrolling, prefetch, warp-per-slice,
  smem K/V staging): our own measurements show flat or worse -- issue-bound. Do not revisit without
  tensor cores in place first.
- **tcgen05/TMEM/wgmma designs** -- FA4's pipeline, cuDNN sm100 GEMM, TRTLLM sm100 attention,
  Machete: these instructions do not exist on sm_120.
- **L2 persistence (cudaAccessPolicyWindow) for weights**: no reuse window exists; our own
  L2-resident GEMV measured 409 GB/s, so L2 residency is not the limiter.
- **A separate GEMV kernel for decode**: with mma-based GEMM padded to m16, M=4 costs nothing extra.
- **Attention-side W4A4 (nvfp4 Q.K)**: MpFA-style QK4V8 ([arXiv 2609.33135](https://arxiv.org/html/2609.33135v1))
  is a B200/tcgen05 result; 4-bit Q on top of int8 KV through a 68-deep loop is high risk.
- **Atlas and any AGPL source**: forbidden reading per the license policy.
- **Any code porting at all** (all items are technique-level adoptions with provenance recorded).

## 6. Credits / provenance

- GQA head-packing into mma M-tiles; plan-and-run split scheduling: FlashInfer, Apache-2.0,
  https://github.com/flashinfer-ai/flashinfer (paper: https://arxiv.org/pdf/2501.01005)
- Online-softmax single-walk structure: FlashAttention, MIT, https://github.com/Dao-AILab/flash-attention
  (FA3 paper: https://arxiv.org/abs/2407.08608)
- Split-KV + combine (FlashDecoding): FlashAttention repo/blog, MIT
- Fast in-register dequant feeding mma for small-batch weight-only GEMM: Marlin paper
  https://arxiv.org/abs/2408.11743 (adopted via vLLM's Apache-2.0 integration; the standalone
  IST-DASLab repo's license was not verified)
- Few-row NVFP4 tensor-core MMQ (W4A8 small-batch path): llama.cpp, MIT, PRs #22196, #31533, #32610
- Block-scaled NVFP4 mma.sync m16n8k64 on SM12x: CUTLASS example 72b, Apache-2.0,
  https://github.com/NVIDIA/cutlass; tutorial
  https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/;
  sm_120 feasibility corroboration: https://github.com/lna-lab/blackwell-geforce-nvfp4-gemm (Apache-2.0)
- CUDA-graph-per-shape capture, norm+quant fusion: vLLM, Apache-2.0; SGLang, Apache-2.0
- Persistent megakernel pattern: Supersonic/Megakernels, MIT; Mirage Persistent Kernel, Apache-2.0

## 7. Uncertainties

- The 80-84 tok/s -> ~70% bandwidth figure is derived from llamaperf's Qwen3.8-27B NVFP4 numbers,
  not a published GB/s measurement; verify with our own microbench.
- llama.cpp's few-row W4A8 detail comes from secondary sources (PR titles + a guide), not from
  reading the diff; confirm the activation format in the PR before designing stage B.
- The engine's stated 7.3 GB KV total doesn't reconcile with per-layer arithmetic (4 lanes x 17
  layers x 138 MB = 9.4 GB at full 262K); decode-attention savings scale with the real occupied bytes.
- Whether int8-Q attention dots survive the 0.15/argmax gates through 68 loop iterations is
  genuinely unknown -- probe 0 precedes everything; the bf16-K fallback carries near-zero risk.

**Projected outcome:** decode 94.4 -> ~28-30 ms (3.4x), prefill chunk 139.7 -> ~30-35 ms (4x), with
bandwidth floors of 10.9 ms (weights) and ~5.6 ms (global KV) as the hard limits.
