# Blood Inference Engine — Prototype (steps 2a, 2b, 3)

Runs the whole LFM3-Omni-2B model in Blood on CPU: GGUF → dequantize → 24 blocks →
logits → greedy decode (step 2b). Step 2a's pipeline (header inspection, single-tensor
dequant, `sgemm`) still runs first, and step 3 proves Blood can drive the GPU through FFI
with cuBLAS agreeing with OpenBLAS to 1.3e-5.

## What runs

```
GGUF load  →  dequantize every tensor to f32 (Q8_0 blocks, F32 weights)
           →  24 blocks, interleaved:
                attention block   RMSNorm → QKV sgemv → per-head QK RMSNorm → RoPE
                                  → causal GQA attention (4 KV heads for 16 query heads)
                                  → sigmoid head gate → out_proj
                shortconv block   RMSNorm → in_proj → 7-tap causal depthwise conv
                                  → c ⊙ conv → out_proj
             each followed by  post_attn_norm → residual → ffn_norm
                                  → down(silu(gate) ⊙ up) → post_ffn_norm → residual
           →  output_norm  →  token_embd as tied LM head  →  argmax loop
```

Block kinds are fixed by the model: blocks 2, 4, …, 22 are attention blocks (11) and blocks
0, 1, 3, …, 23 are shortconv blocks (13), matching `lfm3.attention.head_count_kv` =
`(0,0,4,0,4,…)`. Blocks 4, 8, 12, 16, 20 also use sliding-window attention with its own
RoPE base.

## Model

`/home/robert/models/lfm3-omni/LFM3-Omni-2B-Q8_0.gguf` — 1,846,240,768 bytes, arch `lfm3`,
24 blocks, embedding 2048, FFN 7680, 16 query / 4 KV heads of width 128, vocab 128000,
RMS eps 1e-5, RoPE base 1e6 (1e4 on sliding-window blocks).

## Verification

Three independent checks, all passing:

1. **22 unit tests** (`blood test`): f16→f32, Q8_0 block/whole-tensor dequant, libm FFI,
   `sgemv` matvec, RMSNorm, softmax, SiLU/sigmoid, argmax, block classification.
2. **GPU/CPU BLAS parity** (step 3, `blood test` + `blood run`): `cublasSgemm_v2` against
   `cblas_sgemm` on the same matrices, three shapes, max |diff| 1.3e-5 at tolerance 1e-4.
   The comparison is written to fail on garbage: it returns `+Inf` for NaN or a length
   mismatch, and that was verified by replacing `bi_sgemm` with a NaN-poisoning stub in a
   scratch copy and watching the test fail.
3. **Cross-check against `llama.cpp`** (`/home/robert/llama.cpp-omni`, the fork that
   implements arch `lfm3`), same GGUF, CPU, greedy:
   - tokenization identical: `"The capital of France is"` → `[597, 5205, 302, 3980, 355]`
   - top-20 next-token **sets identical**, logit gaps agreeing within 0.05–0.2 nats
     (llama.cpp uses an f16 KV cache and Q8_0 activations; this engine keeps exact f32)
   - greedy continuations identical, including the degenerate repeats this base model
     produces: `" is is is is is is is is"`, and `" . . . ."` after an 18-token prompt
4. **Cross-check against an independent numpy implementation** of the same graph
   (`tools/ref_lfm3.py`, written from the `llama.cpp` source rather than from `engine.blood`):
   logits agree to ~1e-4. Run it with
   `python3 tools/ref_lfm3.py /home/robert/models/lfm3-omni/LFM3-Omni-2B-Q8_0.gguf`, optionally
   appending `", "-joined token ids to compare another prompt.

The first cross-check caught a real bug: LFM3 is `LLAMA_ROPE_TYPE_NEOX`, so pair `i`
rotates element `i` against element `i + 64`, not consecutive pairs. With consecutive
pairing the argmax still matched, which is why value-level comparison mattered.

## Results

```
=== Step 2b: LFM3 full forward pass ===
  weights dequantized to f32: 1728801600 values (6915206400 bytes)
  prompt ids (5 tokens): [597, 5205, 302, 3980, 355]
  logits[0..4]: [-6.5128536, -6.0425167, -6.159389, -5.1541834]
  has_nan: false, has_inf: false
  top-20 next tokens (id, token, logit, gap):
    355 "Ġis" 10.552174 gap 0.0
    3980 "ĠFrance" 10.040432 gap 0.51174164
    278 "Ġthe" 9.1130085 gap 1.4391651
    ...
  greedy continuation:ĠisĠisĠisĠisĠisĠisĠisĠisĠis
```

`" is"` rather than `" Paris"` is the model's own prediction — `llama.cpp` agrees — because
this is a base model and the prompt has no chat template. Repeats are genuine.

**Performance (CPU, 32 cores, one thread of OpenBLAS per matvec):** the whole run — 1.85 GB
dequantize plus 13 forward passes — takes **10.8 s wall, 8.6 GB peak RSS**. Decode is
single-token chat-style, not batched; ~0.15 s/token at this stage, dominated by reading
6.9 GB of f32 weights per token. That is the number step 3 (GPU) has to destroy.

## Build & run

```sh
export PATH="/home/robert/.blood/bin:$PATH"
export LIBRARY_PATH="/tmp:$LIBRARY_PATH"   # symlinks to openblas, libcudart and libcublas

BLOOD_TEST_COHORT=0 blood test   # 28 tests, ~11 s; cohorting must be off (see Step 4a notes)
                                  # BLOOD_NO_VERDICT_CACHE=1 forces a real run instead of cached verdicts
blood run --release   # steps 2a, 2b (prefill + decode), 3 and 4a
BLOOD_SKIP_CPU=1 blood run   # skips steps 2b and 3; step 4a still runs its own CPU oracle
blood check
blood lint

# any prompt, as raw token ids (no BPE encoder yet):
BLOOD_PROMPT=355 blood run
BLOOD_PROMPT=597,5205,302,3980,355,4741 blood run
```

## Dependencies

- `gguf` — pure-Blood GGUF header/KV/tensor-table reader (vendored)
- `blas` — pure-Blood BLAS service contract (vendored)
- `blas.cblas` — LP64 CBLAS FFI → OpenBLAS (vendored)
- `libm` — `extern service` over `expf`/`sinf`/`cosf`/`powf` plus a `Math` service layer.
  Blood's `std` has `sqrt`/`abs`/`fma` but no transcendentals.
- `cuda` — `shim.c` (a value-ABI shim over `libcudart`/`libcublas`; device pointers cross as
  `u64` handles and the shim owns a registry of live handles and sizes), an `extern service`
  over it, and a `Gpu` service layer with typed errors. CUDA's headers are not readable from a
  Blood package, so the shim declares the CUDA 12 C ABI itself.

## File layout

```
main.blood          — entry: step 2a checks, then steps 2b, 3 and 4a
engine.blood        — step 2b: tensor loading, kernels, blocks, forward pass, decode, tests
gpu_engine.blood    — step 4a: device matvecs, the same blocks on them, CPU-vs-GPU parity, tests
package.blood       — manifest (deps + `allow_ffi` on cblas and libm, caps incl. .Env)
workspace.blood     — workspace members
vendor/gguf/        — GGUF reader (from /tmp/blood-repo)
vendor/blas/        — BLAS contract (from /tmp/blood-repo)
vendor/blas/cblas/  — CBLAS FFI provider (from /tmp/blood-repo)
vendor/libm/        — libm FFI provider (modelled on blas/cblas)
vendor/cuda/        — CUDA FFI: shim.c, sys.blood, cuda.blood, package.blood
tools/ref_lfm3.py   — independent numpy twin of the graph, for logit comparison
```

## Known limitations

- Weights are fully dequantized to f32 (6.9 GB). Fine for a correctness prototype, wrong for
  a fast engine: step 4 should keep Q8_0/Q4_K blocks and dequantize inside the matmul.
- Single-token decode only; the prompt is also replayed one token per pass, so there is no
  batched prefill.
- Context is 64 tokens (`CTX`); the model supports 262144 via Orion / 128000 here.
- No tokenizer: prompt ids are supplied via `BLOOD_PROMPT`, generated ids are printed from
  the GGUF vocabulary. No EOS/stop handling either, so generation runs its full token count.
- Chat templates are ignored (they exist in the GGUF but nothing reads them).

## Step 3 notes

`blood run` ends with the device probe:

```
=== Step 3: CUDA FFI ===
  device 0 of 1: NVIDIA GeForce RTX 5090
  memory: 3227648000 free / 33670758400 total bytes
  cuBLAS version: 120901
  gemm 128x256 . 256x192: max |gpu - cpu| = 1.335144e-5, nonzero = true
  PASS
  ...
  shutdown status: 0
```

Constraints worth knowing before building on it:

- A Blood package cannot read `/usr/local/cuda/include` (include paths must stay inside the
  package or one fixed system tree, and a package may not hold a symlink), so `shim.c` declares
  the C ABI itself. `nm -D` was used to confirm every symbol first.
- The CUDA libraries are only in `ldconfig`, which the linker does not read, so linking needs
  `/tmp/libcudart.so` and `/tmp/libcublas.so` plus `LIBRARY_PATH=/tmp`, exactly like OpenBLAS.
- One cuBLAS handle, one stream, one device selection, process-wide: `cuda.Sys` is **not**
  `shareable`, so Blood workers cannot call it yet. Step 4 needs a per-task context and a lock.
- Handles are `(generation, slot)` pairs, so a released buffer stays refused even after the
  allocator recycles its address. At most 4096 buffers may be live at once, and the registry is
  scanned linearly per call — a hard ceiling worth replacing before a KV cache is built on it.
- A copy must cover a whole buffer: there is no sub-range copy yet, which is what step 4's
  per-layer KV writes will need.
- `shutdown` refuses (returns `-7`) while any buffer is live rather than orphaning it, and does
  not call `cudaDeviceReset` — a library must not tear down the process-wide device context.
- The device tests (all except `max_abs_diff` and the zero-alloc one) need a real CUDA device and
  fail rather than skip where there is none; tag them before this runs anywhere else.
- `beta` is fixed at 0, there is no `m == 1` decode path, and no custom `.cu` kernels yet.

## Step 4a notes

`gpu_engine.blood` runs the forward pass with every matvec on the device: `gpu_matvec` (upload `w`
and `x`, one `gemm` with `n = 1`, download, release on every path) and
`attention_gpu` / `shortconv_gpu` / `forward_token_gpu`. `run_step_4` runs the CPU engine and the
device path over the same prompt with separate KV and conv caches and compares all 128000 logits,
failing with `ParityError` when they disagree:

```
  weights streamed per token: 6913654784 bytes
  largest single tensor: 1048576000 bytes (peak footprint is this plus two vectors)
  CPU  logits[0..4]: [-6.5128536, -6.0425167, -6.159389, -5.1541834]
  GPU  logits[0..4]: [-6.512854, -6.042515, -6.1593895, -5.1541786]
  max |gpu - cpu| over 128000 logits: 2.360344e-5
  top-1 agree: true (355 "Ġis"), top-5 overlap: 5 of 5
  PASS: the device path reproduces the CPU logits
```

**The three `*_gpu` blocks are copies of the CPU blocks, not independent implementations** — the
review measured 0, 0 and 2 differing lines. So this comparison verifies cuBLAS `sgemm(m,1,k)`
against OpenBLAS `sgemv` and nothing about the graph. Flipping the shortconv gate from `c` to `b`
in both files moved top-1 from `" is"` to `" of"` with every check still green.

That gap is closed by the golden fixture in `engine.blood`: llama.cpp-omni's own top-20 ids, gaps
and nine-token greedy continuation for the reference prompt (`llama-server -ngl 0`, `n_probs 20`,
`temperature 0`). It is the only check here that is not this engine comparing itself, and it fails
on that same shortconv bug.

```
blood run --release     # all steps; ~16 s for the 5-token prompt
BLOOD_SKIP_CPU=1 blood run --release   # step 4a alone (still runs its CPU oracle inside)
```

Nothing stays resident: f32 weights are 6.9 GB against ~2.75 GB free, so each matvec uploads its
tensor and frees it. That is **slower than the CPU** — 0.86 s/token against 0.40 s, i.e. ~8.1 GB/s
effective host→device for a 6.9 GB/token stream (154 tensors per token: 11 attention blocks × 8,
13 shortconv blocks × 5, plus the LM head). Beating the CPU needs resident weights; step 4b below
does that and lands at 5.3 ms a token.

## Step 4b notes

Q8_0 weights stay on the card (1.73 GB) and nothing is re-uploaded per token. The matvec is fused:
`gemv_q8_0` multiplies straight out of the quantised blocks, one warp per row, each lane taking every
32nd block, with `x` in shared memory and a shuffle reduction. Dequantise-then-gemm wrote 4 bytes of
f32 per weight and read them back, which is 20 GB of traffic for a 1.73 GB model; the fused kernel
reads the weights once and writes only the row results.

```
probe: 2048x2048 fused matvec 30744 ns, FFN gate 34994 ns per call
probe: 16711680 bytes in 34994 ns = 477558438589 bytes/s
probe: 142 matvecs in 4158696 ns = 29286 ns each
probe: LM head 287253 ns for 128000 rows
probe: forward_token_q8 5243829 ns (190 tokens/s)
clock: q8 25544909 for 5 tokens (5108981 ns each = 195 tokens/s)
max |q8 - cpu| over 128000 logits: 1.5258789e-5
```

**Decode: 5.1 ms a token, 195 tokens/s** on the prompt pass, and **156 tokens/s sustained** over 200
generated tokens (6.40 ms each), from 18.4 tokens/s before the fusion (+10x) and 7 tokens/s for the CPU
oracle. Parity is unchanged at 1.5e-5 over 128000 logits with top-1 agreeing.

Those are quiet-card numbers. With `basalt` stopped and ComfyUI's models unloaded, the card shows 0%
utilisation over a 20-second idle sample, and three consecutive runs agree to within 0.5% (29.0-29.4 µs
per matvec, 5.11 ms per prompt token, 6.40 ms per generated token). Sampling utilisation *during* a
decode run is what says why the engine is where it is: **33% mean utilisation, 146 W mean against a
~575 W limit, 2542-2917 MHz**. The card is idle two-thirds of every token, so the limit is 142 launches
and 142 blocking downloads per token, not bandwidth. The plan that follows from that is in
`../ROADMAP.md`.

Decode also slows with context — 5.11 ms at five positions, 6.40 ms at 200 — because attention walks the
host's KV cache and is O(position). Moving the cache to VRAM is the first item in the roadmap.

Two shapes were measured and rejected before settling on this one, both reproducibly, three runs each:

- **Four rows per warp** (four independent load streams, the textbook fix for a GEMV's lack of memory
  parallelism): 104 tokens/s, and the LM head went from 313 µs to 950 µs. A warp already reads 1088
  contiguous bytes of weights per instruction; splitting it across four rows that sit 2176 bytes apart
  costs more than the extra parallelism buys. The first version of it held the row pointers in an
  array indexed by a loop variable, which spilled to local memory and ran at 2 tokens/s.
- **Block size**: four, eight, sixteen and thirty-two warps give 33.3, 30.8, 29.3 and 33.5 µs for a
  2048 x 2048 matvec. Sixteen wins on the LM head too (290 µs against 313), because a small matvec is
  latency-bound and more warps a block means more rows in flight per launch.

The remaining inefficiency is visible in the same numbers: the 2048 x 2048 matvec reads 4.46 MB in
30.7 µs, which is 145 GB/s, while the LM head's 278 MB reaches 950 GB/s. Small matvecs are dominated
by launch and shared-memory setup, not by bandwidth.

The host elementwise work is not the problem it was reported to be. Measured at their real rates a
token spends 60 µs allocating, 22 copying residuals, 24 adding, 110 on 96 rmsnorms and 257 on the
gated activation over 184320 `silu` calls: **0.47 ms**, against 4.4 ms of matvecs. The earlier "34.8 ms
of host elementwise work" was what remained after subtracting the matvecs from the wall time, i.e. it
was the matvecs' own traffic and the harness's copy, not elementwise arithmetic.

Two measurement traps, both of which made earlier figures here too slow, are worth remembering:

- The timing loop assigned a `Vec<f32>` of 128000 logits instead of binding it fresh, which copies it
  element by element. `forward_token_q8_into` now writes into a caller-owned buffer, which is also the
  shape a server wants.
- The device loop was timed *after* the CPU oracle. OpenBLAS leaves threads spinning for seconds
  afterwards and this host also serves a 30B model (`basalt`), so the same five calls measured 28.8 ms
  each after the oracle and 5.3 ms before it. The device loop now runs first, and the reordering is
  commented where it happens.

The kernel's target architecture is discovered at run time: `cuDeviceGetAttribute` gives the device's
compute capability, `sm_<major><minor>` is tried first and `compute_<major><minor>` second (the driver
JITs PTX, which is how a newer minor works with an older toolkit). This host reports capability 12.0
and builds for `sm_120`; a DGX Spark's GB10 is 12.1 and would build for `sm_121`. A test asserts the
architecture matches the device, because a hardcoded one compiles fine on whichever machine it named.

## Device kernels without nvcc

`nvcc` cannot compile anything on this host: glibc 2.43 declares `rsqrt` with a `noexcept(true)`
spec, which CUDA 12.9's headers reject, and no flag or host-compiler version fixes it. Kernels are
therefore compiled at run time by **NVRTC** and launched through the **driver API**, both `dlopen`ed
so `ffi.symbols` stays the only symbol list Blood may reach. The kernel runs in cudart's *primary*
context (a private context cannot see `cudaMalloc` buffers) and reproduces the host Q8_0 dequant
**bit for bit**, which is why the device path inherits the CPU engine's numerics instead of needing
a tolerance.

## Next

- **KV cache in VRAM** (2048 x 24 layers x 8 KV heads x 64 dims x 4 bytes is 100 MB at 4096 context),
  so attention stops walking host memory and a context can grow past what is convenient.
- **Elementwise on the device**: rmsnorm, `silu`, RoPE and softmax are host loops of about 0.5 ms a
  token now, which is 10% and falling as the matvecs get faster. Moving them is what lets Blood
  orchestrate while the card computes.
- **The tokenizer, sampling and an HTTP server** are absent: the prompt is five hardcoded ids and the
  logits are compared rather than sampled.
- Then the Orion `gemma4` MoE target, which needs 17 GB and does not fit beside `basalt`.
