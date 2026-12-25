# Blood Inference Engine — Plan

> Continuation handoff for another model: see `HANDOFF.md` (written 2026-12-25).

## Goal
Specialized single-model MoE inference engine in the Blood language.
Hardcoded architecture shapes. SOTA optimizations. Target: >60 tok/s decode on the Spark pair vs Atlas's ~30-35 tok/s ceiling.

## Verified (2026-12-23)

- **Blood 0.0.21 installed** on robert2 (`~/.blood/bin/blood`)
- **Hello world runs** — `blood new hello && blood test && blood run`
- **FFI works end-to-end** — all 6 `blas.cblas.Live` tests pass with `LIBRARY_PATH=/tmp` (symlinked `libopenblas.so.0`)
- **The same FFI mechanism** binds `libcudart`/`libcublas` for GPU (step 3)

## Architecture decisions

| Decision | Rationale |
|---|---|
| Single model, hardcoded shapes | Eliminates generality overhead; every op specialized |
| CPU first, GPU second | Proves concept before CUDA; CPU path needs no new packages |
| Blood for scheduler/KV cache | Zero GC, no allocator in hot path |
| CUDA C++ for attention kernels | FFI-bound; Blood doesn't compile to PTX |
| cuBLAS for matmul | `blas.cblas.Live` pattern, new package for CUDA |

## Roadmap

### Step 1 — Install & verify ✅ (2026-12-23)
- Blood 0.0.21 on robert2
- `blas.cblas.Live` 6/6 FFI tests pass

### Step 2 — CPU-only prototype
- Pick target model (small first, then Hy4-Flash)
- Load GGUF weights via `pkg/gguf`
- Transformer forward pass in Blood (fixed-shape arrays)
- Matmul via `blas.cblas.Live`
- Greedy sampling, token generation
- No scheduler, no batching — single request, decode loop

### Step 3 — CUDA FFI wrapper ✅ (2026-12-25)
- New package: `vendor/cuda` — `shim.c` value-ABI shim + `extern service` + `Gpu` service layer
- `ffi: Ffi { c_sources: ["shim.c"], libs: ["cudart", "cublas"] }`; no CUDA headers are readable
  from a Blood package, so the shim declares the ABI (verified with `nm -D`)
- Bound `cudaMalloc/Free/MemcpyAsync/SetDevice/Stream*/GetDeviceProperties_v2`,
  `cublasCreate/Destroy/SetStream/Sgemm/GetVersion` (all `_v2`)
- Parity tests against `blas.cblas.Live` on same inputs: 1.3e-5 across three shapes, and the
  comparison was shown to fail against a deliberately broken shim
- `cublasGemmEx`/`cublasLtMatmul` and custom `.cu` kernels deliberately deferred to step 4

### Step 4 — GPU inference engine
- Full forward pass on GPU (cuBLAS for linear, CUDA kernels for attention)
- KV cache in GPU memory (fixed-shape, no allocator)
- Scheduler with `fork`/`race` concurrency from Blood
- HTTP server via `pkg/http` (`@derive(http.Api)`)
- OpenAI-compatible completions endpoint

### Step 5 — Benchmark vs Atlas
- Same model, same hardware (Spark pair)
- tok/s decode, time-to-first-token, throughput at concurrency 1/4/8
- Target: >60 tok/s decode at concurrency 1

## Key risks

| Risk | Mitigation |
|---|---|
| Blood pre-alpha, breaking changes | Pin compiler version (`blood toolchain use 0.0.21`) |
| No CUDA FFI wrapper exists | Write it — `blas.cblas` is the blueprint |
| FlashAttention kernels need CUDA C++ | Write `.cu` files, FFI-bind them |
| Blood compiler can't handle the complexity | CPU prototype first proves expressiveness |
| Blood doesn't support needed FFI patterns | Document the gap, file issue on anomalyco/blood |

## Environment

- robert2 (Linux x86-64, Clang 18, glibc 2.27+)
- OpenBLAS: `/usr/lib/x86_64-linux-gnu/libopenblas.so.0` (symlinked to `/tmp/libopenblas.so` for linker)
- Blood 0.0.21 at `/home/robert/.blood/bin/blood`
- Blood repo cloned at `/tmp/blood-repo`
