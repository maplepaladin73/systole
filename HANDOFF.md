# HANDOFF — systole (the Blood inference engine)

**The engine is called `systole`** — the contraction that ejects blood, one beat per token. Its two
phases are diastole (the prompt pass, which fills the cache) and systole (decode). The folder is still
`research/blood-inference-engine` and only gets renamed at publication. The plan lives in
`ROADMAP.md` beside this file; read that first if you want the forward view rather than the history.

Written 2026-12-25 by Emily (main agent) for a cloud model taking over.
Read this top to bottom before touching anything. It is self-contained.

**Update 2026-12-25 (the cloud model that took over):** step 2b is complete — the full
LFM3-Omni-2B forward pass and greedy decode now run in Blood on CPU, verified against
`llama.cpp`. Sections 2, 3 and 7 are updated in place; section 6 gained four traps.

**Update: step 4b is complete — 187 tok/s decode on the RTX 5090.** Q8_0 weights are
resident (1.73 GB) and `gemv_q8_0` fuses dequantisation into the GEMV, so a token reads the
weights once instead of writing 6.9 GB of f32 and reading it back. A token costs 5.3 ms:
4.4 ms of matvecs (142 of them, 30.7 µs each at 457 GB/s) plus 0.31 ms for the LM head and
0.47 ms of host elementwise work. Parity with the CPU oracle is 1.5e-5 over 128000 logits,
top-1 agreeing. The kernel's architecture is discovered at run time (`sm_120` here,
`sm_121` on a Spark's GB10) and a test asserts it matches the device.

Two things that were wrong before this and are worth not re-learning: the "34.8 ms of host
elementwise work" was a residual, not a measurement (it is 0.47 ms), and the timing harness
itself cost more than the engine — it assigned a 128000-element `Vec` per token and timed the
device loop after the CPU oracle, where OpenBLAS's spinning threads and the `basalt` co-tenant
make the same five calls measure five times slower. Detail in `prototype/README.md`,
"Step 4b notes".

---

## 0. Publishing, and the private repo

The engine is a folder inside a 16 GB private workspace repository
(`/home/robert/.openclaw/workspace`, branch `master`, no remote). It also exists as its own
repository, **private**: `https://github.com/maplepaladin73/systole`, branch `main`.
That one holds only `research/blood-inference-engine` (31 files, with the history the workspace repo
has for that folder), produced with `git subtree split -P research/blood-inference-engine`. Nothing
about this project is public: an anonymous request for the repo returns 404.

It stays private until Rob says otherwise. To publish, the only step is flipping visibility:
`gh repo edit maplepaladin73/systole --visibility public`.

**robert2 has no GitHub credentials**, so pushes go out from the Mac, where `gh` is logged in as
`maplepaladin73`. The cycle after committing here:

```sh
# on robert2 — rebuild the split branch and hand it over as a bundle
cd /home/robert/.openclaw/workspace
git subtree split -P research/blood-inference-engine -b engine-split   # reuses the existing branch
git bundle create /tmp/engine.bundle engine-split

# on the Mac — where gh holds the credentials
scp robert2:/tmp/engine.bundle /tmp/engine.bundle
git -C /tmp/engine-push fetch /tmp/engine.bundle engine-split
git -C /tmp/engine-push push origin FETCH_HEAD:main
```

Verify with `gh api repos/maplepaladin73/systole/commits/main --jq .sha`, which should equal the
bundle's head.

**`basalt` is currently stopped** (the 2026-12-25 maintenance window). It was a transient systemd user
unit, `gl-loop-serve.service`, running a 30B NVFP4 model, and it held 26.3 GB of the 32.6 GB card.
Restart it with `/home/robert/maintenance/restart-basalt.sh` on robert2, or re-create the unit with the
`systemd-run` line in the comment at the top of that script; the captured unit file sits beside it. Do
not leave the card in this state without telling Rob.

`/tmp/engine-push` is a clone of the bundle standing in for the Mac copy; it lives in `/tmp`, so
re-create it from the bundle if it is gone. Do not add a remote to the workspace repo itself: its
history is the whole workspace, and pushing it would publish diaries, briefs and unrelated projects.

---

## 1. Mission

Build a **specialized, single-model, single-architecture inference engine in Blood**
(anomalyco/blood — a pre-alpha systems language), tuned for one MoE model with
hardcoded shapes and state-of-the-art methods.

**Aim (revised 2026-12-25): replace `basalt` with systole, serving our own fine-tuned model on our own
GPU, then the same engine across the DGX Sparks with expert streaming.** The bar is `basalt` itself on
`Amuse-Glimmer-30B-v1-NVFP4`: 84-110 tok/s decode, 2387-2412 tok/s prefill, 262144 context, 4 lanes,
spec-16, vision and grammar. The old framing against Atlas' ~30-35 tok/s ceiling was too easy and the
wrong engine to beat. `ROADMAP.md` carries the gap list and the phases; this file carries the history and
the traps.

Owner: Rob (Gateway owner, Ottawa). Budget-conscious: no new paid services
without his OK. No optional extras; he wants measurable results.

---

## 2. Where the project stands

| Step | Status |
|---|---|
| 1. Install Blood, verify FFI (blas.cblas → OpenBLAS) | ✅ done 2026-12-23 |
| 2a. GGUF load + Q8_0 dequant + single sgemm | ✅ done 2026-12-23 (5/5 tests) |
| 2b. Full transformer forward pass + token generation (CPU) | ✅ done 2026-12-25 (12/12 tests, verified vs llama.cpp) |
| 3. CUDA FFI wrapper (libcudart + libcublas) | ✅ done 2026-12-25 (22/22 tests, cublas == cblas across 3 shapes) |
| 4a. LFM3 forward pass with device matvecs | ✅ done 2026-12-25 (25/25 tests, max |gpu − cpu| 2.4e-5 over 128000 logits) |
| 4b. Q8_0-resident weights + fused Q8 GEMV | ✅ done 2026-12-25 (30/30, 187 tok/s, parity 1.5e-5) |
| 4c. GPU inference engine (KV in VRAM, scheduler, HTTP) | ⬜ next — 4b done, decode is 5.3 ms/token |
| 5. Benchmark vs Atlas | ⬜ |

### Verified facts (evidence)

- Blood **0.0.21** installed on robert2 at `/home/robert/.blood/bin/blood`.
- `blood new hello && blood test && blood run` works.
- All 6 `blas.cblas.Live` FFI tests pass when `LIBRARY_PATH=/tmp` (symlink
  `/tmp/libopenblas.so` → `/usr/lib/x86_64-linux-gnu/libopenblas.so.0`).
- GGUF read of `/home/robert/models/lfm3-omni/LFM3-Omni-2B-Q8_0.gguf`:
  - version 3, 287 tensors, 43 KV entries, file_type 7 (Q8_0), 1,846,240,768 bytes
  - architecture `lfm3`, name "LFM3 Omni 2B", embedding_length 2048,
    tokenizer.ggml.tokens count 128000
- Q8_0 dequantization (34-byte block = f16 scale + 32×i8) produces finite,
  non-zero f32 values (first 8: -0.0224, 0.0256, -0.0112, 0.0208, 0.0084,
  -0.0224, 0.0040, -0.0032); has_nan false, has_inf false.
- `blas.Blas.sgemm` via `provide { blas.cblas.Sys, blas.cblas.Live }`:
  C = A·I → max |C−A| = 0.0; C = A·A → finite, non-zero.
- 5/5 tests pass: `f16_to_f32 known values`, `dequant_q8_0_block identity scale`,
  `dequant_q8_0 empty`, `dequant_q8_0 single block`, `dequant_q8_0 roundtrip`.

### Verified facts for step 2b (2026-12-25)

- Whole-model dequant to f32: 1,728,801,600 values = 6,915,206,400 bytes; peak RSS 8.6 GB.
- Full `blood run` (1.85 GB dequant + 13 forward passes) = **10.8 s wall** on 32 CPU cores.
- Logits are finite (`has_nan: false, has_inf: false`) and the top-20 next-token set, its
  order, and the greedy continuation all match `llama.cpp` on the same GGUF.
- Matching means: same tokenization, same top-20 set, logit gaps within 0.05-0.2 nats.
  The residual gap is quantization (llama.cpp runs an f16 KV cache and Q8_0 activations;
  this engine keeps exact f32), not a semantic difference.
- A second, independently written numpy implementation (`prototype/tools/ref_lfm3.py`)
  agrees with the Blood logits to ~1e-4, which is what isolated the RoPE bug below.
- CUDA FFI works end to end (step 3): `libcudart` + `libcublas` bound through `vendor/cuda`,
  RTX 5090 reported, cuBLAS 120901, and `cublasSgemm_v2` agrees with OpenBLAS `sgemm` to
  **1.3e-5** on 128x256·256x192, plus 256x32·32x48 (tall) and a symmetric 64x32·32x64
  `A·Aᵀ` case. `blood run` prints all three.
- The GPU tests are falsifiable, and that was checked by sabotage: with `bi_sgemm` replaced by
  a NaN-poisoning stub in a scratch copy, the parity test fails (`inf > 1e-4`). Before the
  `max_abs_diff` fix it passed — `NaN > worst` is false, so NaN read as zero difference.
  Never trust a float comparison that has not been shown to fail.
- `"The capital of France is"` → the model genuinely predicts `" is"`, then repeats it.
  That is the base model without a chat template, not engine error: `llama.cpp` produces the
  same `" is is is is is is is is"`. Judge future changes by logit values, never by whether
  the text looks sensible.

---

## 3. Files (all under `/home/robert/.openclaw/workspace/research/blood-inference-engine/`)

| Path | What |
|---|---|
| `HANDOFF.md` | this file |
| `plan.md` | original roadmap and decisions |
| `prototype/main.blood` | entry point: step 2a checks, then calls step 2b; 5 step-2a tests |
| `prototype/engine.blood` | step 2b: tensor loading, kernels, both block types, forward pass, decode, 7 tests |
| `prototype/package.blood` | manifest: deps `gguf`, `blas`, `blas.cblas` (allow_ffi), `libm` (allow_ffi), `ffi: Ffi { linux: Link { libs: ["openblas"] } }`, caps incl. `.Env` |
| `prototype/workspace.blood` | workspace members: vendor/gguf, vendor/blas, vendor/blas/cblas, vendor/libm, `.` |
| `prototype/vendor/gguf/` | vendored GGUF reader (copied from blood repo) |
| `prototype/vendor/blas/` | vendored BLAS service contract |
| `prototype/vendor/blas/cblas/` | vendored CBLAS FFI provider (the FFI template for step 3) |
| `prototype/vendor/libm/` | libm FFI provider (`expf`/`sinf`/`cosf`/`powf` + a `Math` service layer); same shape as cblas |
| `prototype/vendor/cuda/` | CUDA FFI: `shim.c` (value-ABI shim over cudart/cuBLAS, no CUDA headers), `sys.blood` (extern service), `cuda.blood` (`Gpu` contract + `Live` with `Buffer` validation) |
| `prototype/gpu.blood` | step 3: device info, GPU-vs-CPU `gemm` parity across three shapes, 8 tests |
| `prototype/tools/ref_lfm3.py` | independent numpy twin of the graph, for logit comparison |
| `prototype/README.md` | build/run + results summary |
| `prototype/src/` | empty (future) |

Knowledge page: "Blood Inference Engine" (type project) — id
`cc9fa054-c39a-4c84-83e5-346a18e307df`.

---

## 4. Environment — robert2 (the host these files live on)

- User `robert`, 32 cores, ~89 GB RAM. **RTX 5090 (32 GB)**, driver 595.91.07.
- **CUDA 12.9 toolkit present**: `/usr/local/cuda` (libcudart.so.12, libcublas.so.12, nvcc at `/home/robert/bin/nvcc`).
- Clang 18.1.8 (`clang-18`; plain `clang` not on PATH — Blood's compiler locates it itself).
- Blood: `/home/robert/.blood/bin/blood` (v0.0.21). Put it on PATH for every shell.
- OpenBLAS runtime exists but the dev symlink does not: `libopenblas.so.0` is in
  `/usr/lib/x86_64-linux-gnu/`. Workaround used:
  ```sh
  ln -sf /usr/lib/x86_64-linux-gnu/libopenblas.so.0 /tmp/libopenblas.so
  export LIBRARY_PATH="/tmp:$LIBRARY_PATH"
  ```
  **No passwordless sudo** — do not try `sudo apt`. This `/tmp` symlink is the
  supported way here (it may need recreating after reboot).
- CUDA needs the same treatment for the same reason (its libs are only in `ldconfig`, which
  the linker does not read). All three symlinks, recreate after any reboot:
  ```sh
  ln -sfn /usr/lib/x86_64-linux-gnu/libopenblas.so.0 /tmp/libopenblas.so
  ln -sfn /usr/local/cuda/lib64/libcudart.so /tmp/libcudart.so
  ln -sfn /usr/local/cuda/lib64/libcublas.so /tmp/libcublas.so
  export LIBRARY_PATH="/tmp:$LIBRARY_PATH"
  ```
- Blood source repo (read-only reference, also has docs + skill):
  **`/tmp/blood-repo`** (clone of https://github.com/anomalyco/blood HEAD, ~994 MB).
  If missing: `git clone --depth 1 https://github.com/anomalyco/blood /tmp/blood-repo`.
  Key docs: `skills/blood/SKILL.md`, `pkg/blas/cblas/README.md`,
  `pkg/gguf/README.md`, `pkg/gpu/README.md`, `docs/`.
  Re-vendoring after a repo update = copy the three package folders into `prototype/vendor/`.

### Models on robert2 (`/home/robert/models/`)

| Model | Size | Notes |
|---|---|---|
| `lfm3-omni/LFM3-Omni-2B-Q8_0.gguf` | 1.85 GB | what step 2a uses. arch `lfm3`, hybrid (shortconv + attention) |
| `Orion-26B-A4B-v1h-Q4_K_M.gguf` | 16.8 GB | **the MoE target**: arch `gemma4`, 30 blocks, embed 2816, 128 experts / 8 used, ffn expert len 704, head_count 16, head_count_kv varies (8 → 2 every 6th), 262144 ctx, 262144 vocab, rope base 1e6, final logit softcap 30.0, sliding_window 1024, key/value len 512 (256 for swa) |

Note: the "single MoE" target described in the original decision is the Orion/gemma4
MoE (128 experts, top-8). LFM3-2B is dense-ish and **hybrid**: blocks 0,1,3 are
shortconv blocks (no attention), blocks 2,4,7,10,... have attention
(`attn_kv` 4). Because of that, LFM3 is a fine pipeline test model but **not** the
simplest "full transformer block" target — see step 2b.

---

## 5. Build / test / run (exact commands)

```sh
export PATH="/home/robert/.blood/bin:$PATH"
export LIBRARY_PATH="/tmp:$LIBRARY_PATH"   # see the three symlinks below
cd /home/robert/.openclaw/workspace/research/blood-inference-engine/prototype

BLOOD_TEST_COHORT=0 blood test   # 25 tests; cohorting MUST be off, see below
blood run        # all steps, prints every check
blood check      # type check
blood lint       # lint (style config in repo)
```

**`BLOOD_TEST_COHORT=0` is required.** With the default cohorting, `blood test`
runs several tests at once as threads in one process, and the CUDA layer is
single-task by design (one cuBLAS handle, one stream, one device). Concurrent
tests then fail at random — `cuda.Error` tag 1/tag 2 from `info()`, `alloc()` and
`gemm()` — while every test passes on its own. Measured: 2 failing runs out of 3
with cohorting on, 3 clean runs out of 3 with `BLOOD_TEST_COHORT=0`. Test
binaries also each hold a CUDA context, and the card has ~3.2 GB free, so a
handful of parallel CUDA tests can also push the co-tenant's free memory to zero.

`blood` is store-backed: edits auto-sync on the default branch; `blood test`
reuses cached results (`BLOOD_NO_VERDICT_CACHE=1` forces a real run). Exit code 2
on zero matched tests. `BLOOD_SKIP_CPU=1 blood run` runs only step 4, which is how
the device pass is timed without ~10 s of CPU steps in the same wall clock.
`BLOOD_PROMPT=597,5205,...` overrides the prompt ids.

Compiler/repo work needs `blood new PKG` or use an existing package.
`blood guide` (list), `blood guide std`, `blood guide ffi`, `blood guide packages`,
`blood guide concurrency`, `blood guide effects`, `blood guide perf` are offline docs.

---

## 6. Blood language essentials (0.0.21)

Pre-alpha: **no backward compatibility before 1.0**; crypto/TLS unaudited.
Read `skills/blood/SKILL.md` in /tmp/blood-repo for the full guide.

Syntax that trips people:

- No `let mut`: `let i: u64 = 0`, then `i += 1`. Mut binding is automatic.
- `let x = ...`; `for i in 0..n`; `match` with arms `.Some(v) => ...`;
  `if x is .Some(v)`, `let .Some(v) = x else { return }`.
- Function effects: `fn f(x: T) -> U needs { Service } fails { Err }`.
- Error handling: `f()?`, `f() ?? default`, `try { ... } catch { E { .. } => v }`.
- Closures: `xs.filter { x => x.ok }`, `A -> B`; closures can't live in locals/fields.
- String interpolation: `"hi ${x}"`, `s.len()`, `s.starts_with(t)`.
- Vectors: `Vec.new<T>()`, `Vec.with_capacity(n)`, `.push(move x)`, `.len()`,
  `.get(i)` fails, `[i]` traps, `.view_of()`, `.view_of_mut()`.
- Option: `.Some(x)`, `.None`; `.is_some()`, `.unwrap_or(x)`, `o??fb`.
- Slices: `data[off + i]`; `[u8]` auto-borrows; `data.len()`.
- Numbers: `32u64`, `0.0f32`, `i.to_f32()`, `i.to_i8()`, `std.f32.from_bits(u32)`.
- Comments `//` / `///` only (no `/* */`), one statement per line.
- `provide { Service } { ... }` = dependency injection; tests use
  `provide { std.sys.MemFs }`.
- No `as` casts (`as` is a keyword, use `.to_u64()` etc.).
- `test "name" { ... }` blocks; property tests take `(seed: u64, mut random: std.Tape)`.

### Traps found while writing step 2b

- **Only a root can `provide` an `extern service`.** `provide { blas.cblas.Sys, ... }` inside a
  library function is rejected; `main` (or a `test`) must provide it and the callee declares
  `needs { blas.Blas, libm.Math }`. Layers may be provided anywhere; raw `extern service`s may not.
- **A capability needs declaring twice**: `needs { std.sys.Env }` on the function, and `.Env` in
  `caps`/`test_caps` in `package.blood`, or the compiler refuses the `provide`.
- **`let mut` is gone** in 0.0.21 (locals are mutable until borrowed): `let i: u64 = 0` then
  `i += 1`. `mut` only appears at call sites (`f(mut x)`, `mut v.view_of_mut()`).
- **`std` has `sqrt`/`abs`/`fma` but no `exp`/`sin`/`cos`/`pow`** — softmax, sigmoid, SiLU and
  RoPE all need them, so `vendor/libm` exists. Copy the `blas/cblas` split: `sys.blood` holds the
  `extern service` with `ffi.symbols` pinned, `libm.blood` holds a service contract plus a `Live`
  layer. Remember `Dep { name: "libm", caps: [], allow_ffi: true }`.
- **A package may not read CUDA's headers.** `include_dirs` must stay inside the package;
  `c_flags` admits `-I` only for the package itself or one fixed system tree (`/usr/include`,
  `/usr/local/include`, `/usr/lib`, `/usr/local/lib`, `/opt/homebrew/*`), and `-isystem` is
  refused outright. `/usr/local/cuda/include` is in neither list, and a package may not hold a
  symlink ("a load reads only a package's own regular files"). So `vendor/cuda/shim.c` declares
  the CUDA 12 C ABI itself — verify symbol names with `nm -D` before relying on them.
- `@ptr` is a parameter *attribute*, not part of the type: `fn f(@ptr x: [f32])`, and an
  out-param needs `@ptr mut` or the compiler reads it as a view and rejects `mut` at the call.
- A `catch` over an enum must name variants (no `E { .. }` for enums); add `_ => ?` to pass the
  rest on, or bind one arm (`e => ...`) to report. `blood lint` rejects a catch-all that drops
  the failure, which is what you want.
- Inner `if` blocks swallow a trailing expression as a return value: end such a function with
  `return value`, and remember a `Layer`/`Live` implementation must repeat the service's
  return type (`fn alloc(...) -> Buffer fails { Error }`).
- Each GGUF tensor has `dims[0]` contiguous, so it is `[rows = product(dims[1..]), cols = dims[0]]`
  in row-major terms, and `sgemv(.NoTrans, rows, cols, ...)` maps `x[cols] -> y[rows]` directly.
  Do not transpose GGUF weights; a wrong transpose still yields plausible-looking logits.

### package.blood / FFI manifest (what our prototype uses)

```blood
Package {
    name: "blood_inference"
    version: "0.1.0"
    entry: "blood_inference.main"
    caps: [.Fs, .Stdio, .Clock]
    test_caps: [.Fs, .Stdio, .Clock]
    deps: [
        Dep { name: "gguf", caps: [] },
        Dep { name: "blas", caps: [] },
        Dep { name: "blas.cblas", caps: [], allow_ffi: true },
    ]
    ffi: Ffi {
        linux: Link { libs: ["openblas"] }
    }
}
```

### FFI (needed for step 3) — from `blood guide ffi`

- `extern service Name { fn op(p: T) -> R = "c_symbol"; }`
- `[T]`/`mut [T]` map to `(ptr, size_t)`; `@ptr [T]` → flat `T *`;
  `@repr(C)` structs map as pointers; `move` → by value;
  `std.ffi.CStr` = NUL-terminated `const char *`; `fails { std.os.Errno }` on negative results.
- `ffi: Ffi { linux: Link { libs: ["cudart", "cublas"], lib_dirs: ["/usr/local/cuda/lib64"], include_dirs: ["/usr/local/cuda/include"], c_sources: [...] } }`
  (fields: common/macos/linux/windows, each Link with c_sources, include_dirs,
  c_flags, libs, lib_dirs, frameworks, ld_flags).
- External deps that use FFI need `Dep { allow_ffi: true }`; root main/tests can
  `provide { <dep service> }` when the edge has allow_ffi.
- `@export` / `@c_fn` for callbacks; `@repr(C)` layouts; `blood build --emit cdylib|staticlib`.
- **Template in-tree:** `prototype/vendor/blas/cblas/sys.blood` (the 12 `cblas_*`
  extern declarations + `package.blood` with `ffi: Ffi { linux: Link { libs: ["openblas"] } }`)
  and `cblas.blood` (the `Live` provider + shared validation). Copy this pattern
  for cuBLAS/cudart.

---

## 7. What to do next

### Step 2b — full forward pass + token generation (CPU) — DONE 2026-12-25

Delivered in `prototype/engine.blood`. `blood run` dequantizes the whole model, replays the
prompt one token at a time, prints the top-20 next-token candidates and generates 8 tokens.
Prompt ids come from `BLOOD_PROMPT` (`"597,5205,302,3980,355"` by default); generated tokens
are printed from `tokenizer.ggml.tokens`.

The block graph, pinned against `llama.cpp`'s `src/models/lfm3.cpp` (causal decode path):

```text
prev = x
x = <attn | shortconv>( RMSNorm(attn_norm, x) )
x = RMSNorm(post_attention_norm, x)          # sandwich norm, BEFORE the residual
x = prev + x
h = RMSNorm(ffn_norm, x)
x = x + RMSNorm(post_ffw_norm, ffn_down( silu(ffn_gate(h)) * ffn_up(h) ))
```

- attention block: QKV `sgemv` → per-head RMSNorm on Q and K over `head_dim` 128 → RoPE
  on Q and K → causal GQA attention (16 query heads over 4 KV heads, mapping `h / 4`,
  scale `1/sqrt(128)`) → multiply each head by `sigmoid(attn_gate · xn)` (one scalar per
  head, broadcast over its 128 dims) → `attn_output`.
- shortconv block: `in_proj` → 6144 split into `b`, `c`, `x` → `b*x` → 7-tap causal
  depthwise conv over the last 6 `b*x` vectors plus the current one → `c ⊙ conv` →
  `out_proj`. Kernel layout is `conv_w[channel * 7 + tap]`.
- final: `output_norm` then `token_embd.weight` as the tied LM head (there is no
  `output.weight` in this GGUF).

Not done, and deliberately so: BPE encoding, chat templates, EOS/stop handling, batched
prefill, quantized (non-f32) weights, and any context beyond `CTX = 64`.

### Step 2c — optional correctness/performance follow-ups

1. Keep weights in Q8_0 and dequantize inside the matvec; that is the honest fix for the
   ~0.15 s/token CPU decode and it is a prerequisite for step 4 anyway.
2. Batched prefill (one `sgemm` per projection instead of one `sgemv` per token).
3. A BPE encoder, so prompts can be text and `blood run` stops needing `BLOOD_PROMPT`.
4. A regression test that pins the top-1 token for a fixed prompt, so future refactors
   cannot silently change numerics. The reference values are in section 2.

### Step 3 — CUDA FFI wrapper — DONE 2026-12-25

Delivered in `vendor/cuda/` + `gpu.blood`. What exists:

- `shim.c`: a value-ABI shim. Device pointers cross as `int64_t` handles, host buffers as flat
  `float*` from Blood slices, so no pointer work happens in Blood (that would need `std.Unsafe`).
  The shim also owns a registry of live handles and their byte sizes, so releasing a stale handle
  or copying a length that does not match the allocation fails instead of silently corrupting.
  It keeps one cuBLAS handle and one stream for the process; downloads synchronise the stream.
- Bound: `cudaGetDeviceCount/SetDevice/GetDevice`, `cudaMemGetInfo`, `cudaMalloc/Free`,
  `cudaMemcpyAsync`, `cudaStreamCreate/Synchronize/Destroy`, `cudaGetDeviceProperties_v2`,
  `cublasCreate/Destroy/GetVersion/SetStream/Sgemm` (all `_v2`), and `cudaGetLastError`.
  Not bound: `cublasGemmEx`/`cublasLtMatmul` (FP8/NVFP4 later), custom `.cu` kernels.
- `cuda.blood`: `Gpu` service with `info`, `set_device`, `alloc`/`release`, `upload`/`download`,
  `gemm`, `sync`, `shutdown`, typed `Error`, and a `Buffer { handle, bytes }` that carries its size.
- `gpu.blood`: `run_step_3` probes three shapes, plus 10 tests: device info, parity, round-trip,
  size-mismatch refusal both directions, double-release refusal, stale-handle refusal after the
  allocator recycles an address, zero-alloc refusal, shutdown refusing while a buffer is live,
  shutdown-then-still-works, and the NaN/length behaviour of `max_abs_diff`.

Parity: `cublasSgemm_v2` vs `cblas_sgemm` max |diff| **1.3e-5** on 128x256·256x192, checked also
on 256x32·32x48 (tall: a wrong leading dimension is accepted rather than refused there) and on a
symmetric 64x32·32x64 `A·Aᵀ` (where a transposed store would otherwise be invisible).

### Step 4 prerequisites (from the step 3 review, before writing the engine)

These are cheap now and expensive later. Step 3 deliberately did **not** solve them:

1. **Thread/task context.** One cuBLAS handle, one stream, one device selection, process-wide.
   `cuda.Sys` is not `shareable`, so Blood workers currently cannot call it at all. Step 4's
   scheduler needs a per-task context (device, handle, stream) and a `Mutex`, or a documented
   single-task rule. Do not mark `Sys` shareable without the lock. **Step 4a made this concrete:**
   with `blood test` cohorting on, parallel CUDA tests fail at random until it is off — that is
   this gap, not a flaky assertion.
2. **Do not call `cudaDeviceReset` in library code** — `shutdown` destroys only this layer's
   handle and stream, on purpose.
3. **Error-code spaces.** Shim refusals are negative (`-1` no cuBLAS, `-2` cuBLAS call, `-3`
   registry full, `-4` unknown handle, `-5` size mismatch, `-6` no stream, `-7` buffers still live);
   CUDA/cuBLAS codes are non-negative. Keep that split if you add calls, and note `shutdown`
   refuses with `-7` while anything is still allocated.
4. **Buffer lifetime.** `Buffer` is `Copy` (there are too many call sites to thread `move`
   through), so liveness rests on the shim registry: `(generation, slot)` handles that stay refused
   after an address is recycled, at most 4096 live buffers, linear scan per call. Keep every
   allocation paired with a release, including on error paths — `gemm_on_both` in `gpu.blood` shows
   the pattern (allocations inside the guarded block, `try_release` so cleanup cannot mask the
   original failure).
5. **No sub-range copies.** `upload`/`download` demand a whole buffer, so per-layer KV writes need
   an offset+count API before the cache can live in VRAM.
6. **`beta` is fixed at 0** and there is no `m == 1` decode path yet; both matter for step 4.

### Step 4a — LFM3 forward pass with device matvecs — DONE 2026-12-25

Rob's gate-1 decision: step 4 starts with the LFM3 GPU port (the CPU engine is the
oracle) and must stay inside the ~3.2 GB of free VRAM without disturbing the 28.5 GB
another workload holds.

**What was built.** `prototype/gpu_engine.blood`: `gpu_matvec` (alloc three device
buffers, upload `w` and `x`, one `gemm` with `n = 1`, download, release on every
path) plus `attention_gpu` / `shortconv_gpu` / `forward_token_gpu`.

**Those three are copies, not independent implementations.** The step 4a review
diffed them against the CPU blocks: 0, 0 and 2 differing lines, the 2 being the block
dispatch calls. So the parity check verifies exactly one proposition — cuBLAS
`sgemm(m, 1, k)` against OpenBLAS `sgemv` — and nothing about the graph, the RoPE, the
GQA loop or the caches. The review proved it by flipping the shortconv gate from `c`
to `b` in both files: top-1 moved from `" is"` to `" of"` and every check stayed green,
because the only reference was the CPU path and it moved with the bug. The earlier
claim that this was "two independent implementations agreeing" was wrong. Elementwise helpers, cache index arithmetic
and shape constants are shared (`engine.blood` widened `priv` → `pub` for the
constants, `read_prompt`, `kv_index`, `conv_index`; `gpu.blood` for `try_release`).
`run_step_4` runs the CPU path and the device path over the same prompt with separate
KV/conv caches and compares all 128000 logits.

**Result — the device path reproduces the CPU oracle:**

```text
CPU  logits[0..4]: [-6.5128536, -6.0425167, -6.159389, -5.1541834]
GPU  logits[0..4]: [-6.512854, -6.042515, -6.1593895, -5.1541786]
max |gpu - cpu| over 128000 logits: 2.360344e-5
top-1 agree: true (355 "Ġis"), top-5 overlap: 5 of 5, no NaN/inf
```

**Weights stream, nothing is resident.** The f32 weights are 6.9 GB and the card has
3.2 GB free, so each matvec uploads its tensor and frees it: 6913654784 bytes cross
the bus per token, peak device footprint one tensor (tok_embd as LM head, 1048576000
bytes) plus two vectors. That works inside the budget and it is **slower than the CPU
path** — measured with `BLOOD_SKIP_CPU=1` at prompt lengths 0/1/5/10, which isolate
the per-token cost because the model load (5.12 s) and the two passes scale
differently:

| path | per token |
|---|---|
| CPU (OpenBLAS, weights in RAM) | ~0.35 s |
| device matvecs (weights streamed) | ~0.90 s |

so ~7.6 GB/s effective host→device, well under this card's PCIe 5.0 x16. The upload
path copies from pageable memory, which is the likely reason; pinning it is a
cheaper experiment than a rewrite. Splitting the two numbers is arithmetic (1.25 s
per token pair, minus the CPU cost from step 2b's recorded run), not directly
instrumented: there is no monotonic clock in the engine yet, and that lands in step 5.

**Lesson worth keeping.** The first version of the leak test was wrong twice. It
called `gpu_matvec` 1500 times and relied on exhausting the shim's 4096 handles, but
one leaked buffer per call is only 1500 handles, so it passed with a release deleted.
Raising it to 4300 calls did catch the leak — and simultaneously made unrelated CUDA
tests fail at random, because a long test keeps several parallel test processes each
holding a CUDA context, which collides with 3.2 GB of free VRAM. The fix was to stop
inferring: the test now calls `gpu_matvec` 64 times and asserts
`cuda.Gpu.shutdown() == 0`, since `shutdown` refuses (`-7`) while any handle is live.
Proved by sabotage: deleting one `try_release` fails that assertion, and a 0.1 %
scale error in `gpu_matvec` fails the parity test.

### Step 4b — Q8_0 resident + NVRTC kernels (in progress 2026-12-25)

Rob's instruction: keep going on the GPU, and ComfyUI may be paused to free VRAM.

**What actually holds the card** (measured, not assumed): total 32 GB, free 2.75 GB.
`basalt --serve` with Amuse-Glumme-30B-NVFP4 holds 26,264 MiB and is **not ours to
touch**; bge-m3 embeddings 1,382 MiB; bge-reranker 1,056 MiB; ComfyUI only 610 MiB. So
pausing ComfyUI buys 610 MB — not worth it, and it is not needed:

| design | device bytes | fits 2.75 GB? |
|---|---|---|
| f32 resident | 6.9 GB | no |
| f16 resident | 3.45 GB | no (the earlier note claiming this fit in "3.58 GB free" was wrong) |
| **Q8_0 resident + 63 MB dequant scratch** | ~1.8 GB | **yes, ~1 GB spare** |

**nvcc is broken on this host.** glibc 2.43 declares `rsqrt`/`rsqrtf` with
`noexcept(true)`; CUDA 12.9's `crt/math_functions.h` disagrees. A three-line
`<<<1,1>>>` file fails, under g++-12, g++-14 and g++-15, with and without
`-allow-unsupported-compiler`, `-Xcompiler -std=gnu++14`, `-D__GLIBC_USE_...=0` or
symbol renaming. There is no clang on the box.

**The working route, proven end to end:** compile the kernel at run time with NVRTC and
launch it through the driver API, both `dlopen`ed so `ffi.symbols` stays the only symbol
list. It runs in cudart's *primary* context (a private `cuCtxCreate` context cannot see
`cudaMalloc` buffers — that is the trap). Two gotchas: NVRTC does not auto-include CUDA
headers (`__half` is undefined and `<cuda_fp16.h>` needs `--include-path`), so the
kernel converts f16 by hand; and `cuLaunchKernel`/`cuModuleGetFunction` arities are easy
to get wrong. The kernel reproduces the host dequant **bit for bit**, so the device path
inherits the CPU engine's numerics rather than a tolerance.

Status: kernel path is in the `cuda` package (`bi_kernel_status`, `bi_copy_h2d_bytes`,
`bi_dequant_q8_0`, plus `Gpu.upload_bytes` / `Gpu.dequant_q8_0` / `Gpu.kernel_status`),
with tests proving bit-exactness and the size guard. Next is the Q8-resident engine: a
loader that keeps raw Q8_0 bytes per tensor, one device buffer per tensor, a forward
pass that dequantizes each tensor into a reused scratch and runs the same cuBLAS gemm.

Still inherited from the step 3 review: a per-task device context (one handle and stream
is process-wide, `cuda.Sys` is not `shareable`) and an offset+count copy for KV in VRAM.
The generator layer itself stays 1.73 GB resident and never moves.

### Step 4 — GPU inference engine (for the MoE target)

- Orion-26B-A4B (`gemma4`) facts already dumped: 30 blocks, 2816 embed, 128 experts/8 used,
  expert FFN 704, head_count 16 with KV 8 (2 on every 6th block), ctx 262144,
  sliding window 1024, softcap 30. Hardcode these.
- KV cache: fixed-shape GPU buffers, per-layer; `head_count_kv` pattern.
- Scheduler: Blood structured concurrency (`fork`/`race`/`scope`, `Channel<T>`) —
  `blood guide concurrency`; HTTP via `pkg/http` (`@derive(http.Api)`), OpenAI-compatible
  `/v1/chat/completions`.
- Weight streaming: current Atlas direction is NVMe expert streaming; only if the
  engine doesn't fit VRAM (Orion-26B-A4B Q4_K_M = 16.8 GB — fits a 32 GB 5090).
- Sampling: temperature/top-k/top-p, greedy for tests.

### Step 5 — Benchmark vs Atlas

Same hardware (Spark pair, or 5090 for the first cut), same model. Compare:
tok/s decode at concurrency 1, time-to-first-token, concurrency 4/8 aggregate.
Atlas baseline on Spark pair: ~30-35 tok/s decode, ~1.0-1.5K prefill.

---

## 8. Risks / open questions

1. **Blood is pre-alpha 0.0.21.** Breaking changes between versions. Pin the
   toolchain (`blood toolchain use 0.0.21`) and re-verify after any update.
2. **No CUDA bindings exist** — step 3 must be written. Scope it as a package,
   not a compiler change. If an FFI pattern (e.g. `c_sources` with nvcc) fails,
   document the failure and report to Rob — don't try to bypass.
3. **Hybrid LFM3** is not the MoE target — don't build the whole engine around
   its shortconv schedule. Treat it as plumbing test.
4. **GPU kernels need CUDA C++** — Blood doesn't compile to PTX. Budget for
   `.cu` files via `c_sources` or a prebuilt `.so`.
5. **Full-model f32 dequant is ~7 GB** for LFM3 and ~2-3× more for Orion —
   fine in RAM, but plan quantized-on-the-fly matmul for speed later.
6. Blood `Vec`/`Map` are not thread-safe by default; share via `Shared<T>` or
   `Channel<T>` (`blood guide concurrency`).
7. `blas.cblas` requires LP64 CBLAS ABI (32-bit int) — don't link ILP64.
8. **A matching argmax proves almost nothing.** The step 2b RoPE bug (consecutive pairs
   instead of NeoX half-split) left the top-1 token and the whole greedy sequence identical
   while the logit gaps were 1.5-2.7x too large. Verify logit *values* against
   `llama.cpp-omni` (section 10), not just what the text says.
9. Quantization gap is expected and known: llama.cpp's f16 KV cache and Q8_0 activations
   put its logit gaps 0.05-0.2 nats away from this engine's exact-f32 values. Do not chase
   that residual below ~0.05 by changing semantics.

---

## 9. Rules of engagement (from Rob's standing rules)

- **Automatic/agent tasks never install new software** — write a proposal, let
  Rob install. (No sudo here anyway.)
- **Ask Rob first** for: email/WhatsApp/Discord/public posts, purchases,
  deleting, account changes, risky actions, edits to SOUL/AGENTS/USER/MEMORY.
- **One model at a time on the Spark pair; manual start only.** Never start
  `atlas-bree`, never restart the pair unprompted. If down, tell Rob.
- Keep the chat family-safe (Emily is family-shared; adult-model work is
  Marinara's).
- Prefer small, checked steps; report what is verified vs. what is assumed.
- British/Canadian spelling in prose is fine; code comments in English.
- Log outcomes: short bullets in `memory/YYYY-MM-DD.md` (workspace root).

---

## 10. References

- Blood site: https://blood-lang.org — repo: https://github.com/anomalyco/blood
- Local clone (may expire): `/tmp/blood-repo` — `skills/blood/SKILL.md` is the agent guide.
- `pkg/gguf/README.md`, `pkg/blas/README.md`, `pkg/blas/cblas/README.md`,
  `pkg/gpu/README.md` in the repo (gpu = graphics/Vulkan only, NOT CUDA).
- Original decision/claims: Knowledge page "Blood Inference Engine"
  (`cc9fa054-c39a-4c84-83e5-346a18e307df`); `plan.md` here.
- **Reference implementation for arch `lfm3`: `/home/robert/llama.cpp-omni`** (a llama.cpp
  fork that implements LFM3, built in `build/bin`, CPU or GPU). These are the files that
  answered every semantic question in step 2b: `src/models/lfm3.cpp` (block graph),
  `src/models/lfm-base.cpp` (shortconv, dense FFN), `src/llama-graph.cpp` (QKV/attn),
  `src/llama-model.cpp` (`llama_model_rope_type` — LFM3 is **NeoX**), `ggml/src/ggml-cpu/ops.cpp`
  (`rotate_pairs`, `ggml_rope_cache_init`, `ggml_compute_forward_ssm_conv_f32`).
  Verification recipe: `llama-server -m <gguf> -ngl 0 --port 8391`, then
  `POST /tokenize` for ids and `POST /completions` with `n_probs: 20, temperature: 0`
  for reference logprobs. Stop it afterwards; the GPU on robert2 is usually busy.
- Independent numpy twin of the graph, kept in-tree: `prototype/tools/ref_lfm3.py`
  (`python3 tools/ref_lfm3.py <gguf> [comma,separated,token,ids]`).
- Atlas (the incumbent): `/home/robert/repos/atlas` (fork
  `maplepaladin73/atlas`, upstream `Atlas-Inf/atlas`), not modified by this project.

## State at the end of the 22-tokens-a-second session

**What works, with evidence.** The forward pass reproduces the numpy reference: argmax 13796 `' Paris'`,
logit 18.475365, logits rms 5.5397, per-layer intermediates agreeing to six decimals, two tests pinning it
(`glimmer_parity.blood`). Keys and values live on the card as int8 cells with a per-head scale and a ring of
exactly the window for the 39 window layers, and the same five tokens through them give argmax 13796, logit
18.485977, rms 5.5848 -- that is the measured quality cost of int8 KV. Four-lane GEMV exists and is bit for
bit four single-lane passes, but costs 4.5 passes of wall time, so **single lane is the serving path**.

**Speed, measured.** Per token: card 18.9 ms, host about 26 ms, so 44 ms a token, 22 tokens a second. The
weights floor at the measured 1.06 TB/s is 12 ms, so the products are 1.5x their floor and the host half is
still 2.3x the card's.

**Fixed this session, in the order tried.** The norms and the SwiGLU product moved to the card: worth
nothing. The RoPE table, 113k transcendentals a token down to 64: 1 ms. The norm weights were being re-read
208 times a token, byte by byte, for 5.5 MB that never changes: **16 ms**. Then the per-head norms written
in place instead of through 1768 temporary vectors: nothing. Two obvious suspects were worth 1 ms between
them; the plumbing was worth 16.

**Next, in the order they should be tried.** (1) The remaining 26 ms of host work, which is now the residual
adds, the attention gate, `kv_write`'s host vectors and the per-token embedding row -- each needs timing
before it needs fixing, since two of the last three guesses were wrong. (2) The loop adapter, from
`/home/robert/loop-glimmer/train/stageB/ckpt_900.safetensors`, shaped after `src/models/museglimmer/loop/`
in basalt: entry and a per-layer mixer on the residual, with `attn_norm` re-run after each pass. Nothing
serves a token over a socket yet; sampling and an OpenAI-compatible server are entirely unbuilt. (3) Speed
past about 50 tokens a second needs either the tensor-core GEMV (dequantise a code tile to bf16 in shared,
mma into f32 accumulators -- activation traffic is 256 B per 9 B of codes with four lanes, which is why the
plain-CUDA version is 4.5 passes) or speculative decoding at 2.6 accepted drafts a pass.

**Environment.** `ssh robert2`, workspace `/home/robert/.openclaw/workspace/research/blood-inference-engine`,
pack `/home/robert/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt`, tests
`BLOOD_TEST_TIMEOUT_MS=900000 BLOOD_GLIMMER_DEVICE=1 BLOOD_TEST_COHORT=0 BLOOD_NO_VERDICT_CACHE=1 blood test
-k <substring> --show-output`. `basalt` is stopped and its restart script is `/home/robert/restart-basalt.sh`
-- do not restart it without asking Rob. The shim now prints NVRTC's own log on a kernel that will not
compile, which is how a stray brace was found in one run rather than an hour.

## The loop adapter, read from the checkpoint rather than guessed

`/home/robert/loop-glimmer/train/stageB/ckpt_900.safetensors` holds 494 tensors, all F32, no metadata.
Read out, they are the loop's topology, so the adapter has a target instead of a guess:

```
workspace_entry          10 tensors
core_steps.0             28  <- 4 projs of self_attn + 3 of mlp, each lora_a/lora_b/pass_delta/rem_delta
core_steps.1             37  <- those 28 and a 9-tensor mixer
core_steps.2,3           28
core_steps.4             28
core_steps.5             37  <- mixer
core_steps.6..8          28
core_steps.9             37  <- mixer
core_steps.10..12        28
core_steps.13            37  <- mixer
core_steps.14,15         28
```

- Every one of the 16 steps adapts all seven projections: `self_attn.{q,k,v,o}_proj` and
  `mlp.{gate,up,down}_proj`. Each carries `lora_a [16, in]`, `lora_b [out, 16]`, `pass_delta [1,16]`,
  `rem_delta [1,16]`. Dims: q out 4096 in 6656, k/v out 256 in 6656, o out 6656 in 4096, gate/up out 19968
  in 6656, down out 6656 in 19968.
- Steps 1, 5, 9, 13 additionally carry a **mixer**, and this is the part that makes the loop a loop:
  `mix_a [32, 6656]`, `mix_b [6656, 32]`, `norm.weight [6656]`, and two 6656-wide gated vectors —
  `gamma`/`gamma_pass`/`gamma_rem` and `delta_kappa`/`dkappa_pass`/`dkappa_rem`. So after every four core
  steps the carried state is normed, mixed through a rank-32 bottleneck, gated, and written back, with a
  separate gated increment (`kappa`) accumulating across the whole loop. Step 15 has no mixer: the loop ends.
- `workspace_entry` is the corresponding entry side: `entry_a`/`entry_b`, `g_mix_base`/`g_mix_pass`/`g_mix_rem`,
  `g_state_base`/`g_state_pass`/`g_state_rem` (each 6656) and `norm_a.weight`/`norm_s.weight` (6656).

So the shape to implement is: entry norm and gate, then four rounds of (four LoRA-adapted steps, one mixer),
with `pass_delta` scaling a step's delta where it is applied and `rem_delta` scaling what it leaves on the
residual. Cross-check names and ordering against basalt's `src/models/museglimmer/loop/` before writing it —
the gating semantics are the part most likely to be misread from tensor names alone.

## The loop, serving, and what is left (state at the end of this session)

**Working, with evidence:**

| what | evidence |
|---|---|
| the looped forward matches an independent oracle | argmax 13796 both, top logit 18.4557 vs 18.4478, rms 5.5061 vs 5.4972, worst element 0.19 of 202112 |
| a neutral adapter reproduces the base model exactly | `worst |d| 0.0`, argmax 13796 both |
| one token at a time equals a batch pass | argmax 26 both, `worst |d| 0.0` |
| the entry moves the anchor as the oracle says | 0.0062044 .. 0.0079172 against 0.006204 .. 0.007917 |
| all seven projections of a core step | worst 4e-9 against Python, through the served loader |
| Glummer answers over HTTP from Blood | `{"tokens":[13796],"ms":612.16,"tok_per_s":9.69}` — token 13796 is `' Paris'` |

**The files that matter now:** `glimmer_loop_run.blood` (the real adapter: entry, 4 mixers, 112 LoRA tables,
loaded from `tools/loop_ckpt`), `glimmer_loop_pass.blood` (`core_layer`, `forward_looped_at`, and the gates),
`glimmer_serve.blood` (the server), `tools/loop_full_ref.py` (the numpy oracle), `vendor/net/` (sockets).

**The schedule, which cost three attempts to get right:** pass 0 runs layers 0..33 only; pass 1 revisits
[18, 34) with the entry before step 0 and a mixer before steps 1, 5, 9, 13, each layer wearing LoRA table i;
then the coda — layers 34..51 — runs **once** on pass 1's stream. Pass 1 and the coda keep their own KV caches
that persist across tokens. Getting any of that wrong yields plausible logits, not an error.

**Not done: throughput.** At 9.69 tok/s the looped engine is ~9x off basalt's 84-110. The per-token cost is
68 layer visits against the base model's 52, plus 112 rank-16 matvec pairs and the entry/mixer, so the loop
itself is not the main problem — the base engine at 17.8 tok/s was already 5x off. Closing this needs the
tensor-core GEMV path (dequantise a code tile to bf16 in shared memory, `mma` into f32 accumulators) or
speculative decoding, as ROADMAP.md says. Nothing here has been optimised for speed yet.

**Also not done:** a tokenizer, so clients must send token ids. `tools/glimmer_tok.py` is a working GPT-2
byte-level BPE for this pack and is what a Blood port should be checked against; the pack carries
`tokenizer/vocab.json`, `merges.txt`, `token_type.json` and a chat template.

**Two process notes worth keeping.** First, a whole-forward logit comparison only ever says "wrong"; the
per-step core dump (`--save-core` in the oracle, the `core_out` sink in Blood) is what localised three
separate defects. Second, `kill` on `blood run` does not release the card — the runner process
(`.blood/store-main/run/...`) must be killed by pid, and a second server then fails with `AllocFailed`.

### Speed: measured, and two experiments that did not help

A looped token costs **106 ms** (`measure where a looped token spends its time`), against the base engine's
44 ms. Of that, the pass-0 and coda products account for 197 ms of card time and 262 ms of host time across the
eleven calls the test makes, so the loop's own deltas are somewhere in the rest. Two things were tried:

* **Prefetching the core and coda norm weights** so a layer does not re-read them: no change (9.52 against
  9.69 tok/s, inside noise). The cost is inside `norm_on_card`, which uploads its weights on every call, not in
  the pack reads.
* **Moving the 112 rank-16 deltas to the host** in f32, on the theory that a cuBLAS launch and a round trip
  cost more than 106k multiply-adds: **worse**, 157 ms against 105. Reverted, with the number recorded in the
  code so it is not retried.

Both are the same lesson the project already learned once: time first, and the plumbing is not where the time
is. The 9.7 → 84 gap is not in the adapter; it needs the tensor-core GEMV path, where a layer's 44 million
multiply-adds stop being a dequantise-then-SGEMM.

## The resident decode path: 9.7 to 34.9 tokens a second, and what is still missing

**Where the time was.** A looped token cost 88.4 ms after pass 0 stopped at the coda. Of that, the products
were 28 ms and the round trips were not the problem: `speed_probe.blood` measures one product's
upload-launch-download at 4 us beyond the copies themselves. The other 60 ms was the host doing four
normed projections, a per-head norm, a rotation, an attention gate, two residual adds and 112 LoRA pairs a
token as bounds-checked loops on one core, with an upload and a download around each.

**What fixed it.** `glimmer_resident.blood` keeps the residual stream in device buffers and drives a layer
as a sequence of launches. Five kernels in `vendor/cuda/shim.c` carry what had no card version:

| kernel | what it replaces |
|---|---|
| `res_norm` | the centred norm with its weight at an element offset; a zero handle is the weightless one |
| `res_qk` | the per-head norm and the rotate-half table for the query and key rows of the fused projection |
| `res_gate` | `attn * sigmoid(gate)`, read straight out of the projection's gate rows |
| `res_copy` | `dst[doff..] = src[soff..]`, because `kv_put` wants k and v adjacent |
| `res_lora` | rank-16 A, the gate on the rank channels, then B: one launch for two matvecs and four round trips |

`Res` also holds every layer's four norm weights (5.5 MB, uploaded once) and the adapter's 112 gates, so
neither is rebuilt per token. The workspace entry and the four cross-pass mixers still run on the host,
which is five round trips a token rather than sixty; moving them is the next thing if they show up.

**The gates, and what each can prove.**

| gate | result |
|---|---|
| `the resident kernels agree with the host arithmetic` | `res_norm` and `res_lora` bit-exact, `res_qk` 1.2e-7, `res_gate` 2.4e-7 (one f32 step, `__expf`) |
| `each resident layer leaves the residual where the host layer left it` | five tokens, every pass-0 layer, worst 4.7e-5 against `forward_at`'s own trace |
| `each resident core step lands where the host core stream does` | worst 1.2e-4 against `forward_looped_at`'s core stream |
| `the resident loop lands where the host loop lands, and costs less` | argmax 13796 both ways, worst logit difference 0.054 |

The logit difference is reassociation: every norm sums 6656 values in a different order on the card, and 68
layers carry it. The host path this compares against disagrees with numpy by 0.19 of 202112 logits. The
per-step gates are the tight ones, and they are what says no step is wired wrong.

**The defect worth remembering.** The per-layer gate caught what the end-to-end comparison could not:
`r.cos` and `r.sin` were allocated and never filled, so every window layer rotated its queries and keys to
zero. At position 0 a layer attends one position, so the softmax is uniform whatever the scores, and the
scores of zero vectors are all zero -- the rotation was wrong and the answer was identical. `layer_res` now
owns the table and refreshes it when the position changes, so a caller cannot forget it. A comparison that
only ever runs one token will not find bugs of this kind.

**The kernel is the wall, and four attempts to move it failed.** `gemv_nvfp4` reads 184 MB at 1.03 TB/s
where `read_bench` streams 512 MB at 1.69 TB/s with no arithmetic at all. Measured on 16384 x 19968, this
shape at 178-180 us, every variant slower: two groups a lane 32 groups apart 201 us; two adjacent groups
with one 16-byte load 256 us; four rows a warp so the activation tile is read once 208 us, and 130 us on the
74 MB tensor; `__launch_bounds__(512, 4)` 185 us. Prefetching the next group's codes changed nothing, so the
loop is not latency bound either. What is left is a different shape -- dequantise a tile into bf16 in shared
memory and let the tensor cores multiply -- which is a rewrite, not a tweak.

**Where a token's 28 ms goes now.** 18 ms of four-bit products (18.5 GB at 1.03 TB/s), 0.9 ms for the head's
757 MB, and the rest is launches: 68 layer visits at 13 launches each, four of them single-block norms.

**The arithmetic for basalt parity.** Basalt's 84-110 tokens a second is 1.4-1.7 TB/s effective, so the gap
is almost entirely the kernel. Closing it needs the traffic cut as well as the bandwidth: the core's sixteen
layers are visited twice and could be read once for both passes, taking 18.5 GB to 14.2 GB. At 1.6 TB/s
with that fusion a token is about 9 ms of products -- so the kernel is the thing to fix, and the fusion is
what makes fixing it enough.

## A token, phase by phase: 24.3 ms, and why basalt's number needs a drafter

`measure where a resident token's time goes` drains the card between phases, so what it reports is the
card's work rather than the host's submission time. After the LoRA pair and the head's softcap stopped
running on one SM:

| phase | ms | per layer | note |
|---|---|---|---|
| pass 0, 34 layers | 10.04 | 0.295 | kernel floor for 272 MB at 1.03 TB/s is 0.264 |
| the workspace entry | 0.30 | | host orchestration around two card products |
| the core, 16 layers | 7.95 | 0.497 | 0.233 of it is the adapter's 14 launches |
| the coda, 18 layers | 5.30 | 0.294 | at the floor |
| the head | 0.71 | | 757 MB of output projection, at the floor |
| **a token** | **24.29** | | 18.0 of it is products |

Served, that is 40.6 tokens a second against 34.9 before the two fixes and 9.69 before the stream moved
onto the card.

**Two things this table settled.** Pass 0 and the coda are within 12% of the kernel's own rate, so there is
nothing left to win in the layer path itself -- it is launches around a product that is at its floor. And
the core cost 2.2x a plain layer purely because `res_lora` read a 425 KB rank-by-k matrix on a single SM,
52 us a projection and 112 of them a token; splitting it into a rank-channel launch and an output-row
launch took the core from 10.55 ms to 7.95 and is bit-exact against the old shape.

**The ceiling, and what it says about the target.** At 1.03 TB/s the 18.5 GB a token reads is 18 ms, so 41
passes a second is where the weight pass is; at the card's measured 1.69 TB/s streaming wall the same
traffic is 11 ms, or 91 passes a second, with no overhead at all. Basalt's 84-110 therefore cannot be a
weight pass over this traffic -- and `ROADMAP.md` already says so: at ~2.6 accepted draft tokens a pass it
is 0.6-0.8 TB/s of weight traffic. The pack carries a DFlash 2 drafter. So the remaining work is not only
the kernel: at acceptance 2.0 the pass this engine already has would serve about 80 tokens a second, and at
2.6 about 105.

**What is left, in the order it should be attacked.** (1) Speculative decoding with the pack's drafter,
which needs a batched product -- k activations against one weight read -- and that is the shape where
tensor cores finally pay, so (2) and (3) fall out of it: (2) the GEMV's 1.03 TB/s becomes a k-column matmul
at whatever the tensor cores reach, and (3) the core's 14 adapter launches a layer become one per phase.
Doing (1) as a faster single-token kernel instead would buy 1.6x at most and still miss the target.

## The batched product, measured: exact, and 1.24x rather than 8x

Speculation is the only route left to basalt's numbers, and it rests on one premise: k activations against
one read of the codes should cost one pass over the weights, not k. `gemv_nvfp4_k` exists now, and
`k activations against one read of the codes` measures it.

**Correctness first, and it is exact.** Four columns in one pass against four separate products: worst 0.0.
So the contract -- `y[r*k + j] = dequant(row r) * x[:, j] * ts`, `x` column-major -- is right, and a batched
verification would change no number.

**The premise, measured on 16384 x 19968:**

| columns | time | a column | |
|---|---|---|---|
| 1 | 246 us | 246 us | the one-column kernel is 179 us |
| 2 | 370 us | 185 us | |
| 4 | 637 us | 159 us | |
| 8 | 1155 us | 144 us | 1.24x better than eight separate |

Not 8x. The reason is arithmetic rather than tuning: a block holds sixteen rows, which is 160 KB of codes,
and the activations it needs are `k * cols * 4` bytes -- 640 KB at k=8. The activations are four times the
weights the block is trying to amortise, so the code read has stopped being the thing being shared.

**What that rules in.** The batched product has to be a tile with far more rows to a block, so one copy of
the shared activation tile is used against all of them: at 64 rows the k=8 tile is level with the codes, at
256 rows a quarter. Sixteen rows a block was right only for k=1, where the activations were a seventh of the
codes -- which is why all four single-column variants of `gemv_nvfp4` lost. That tile is also where the
tensor cores belong, so a proper GEMM tile is one piece of work that fixes both the 1.03 TB/s and the
batching, rather than two.

## What actually limits the GEMV: three of four suspects cleared

The batched product said the activations were the problem, and a previous attempt had said the opposite:
more rows a block cut the activation traffic four-fold and lost 16%. Both cannot be true, so the kernel was
taken apart instead of tuned. `gemv_nvfp4_probe` is the one-column kernel with its activation tile removed
-- same rows, same warps, same group loop, same arithmetic -- so the difference from `gemv_nvfp4` is the
activations and nothing else. Measured on 16384 x 19968, 184 MB, against `read_bench`'s 1.69 TB/s:

| variant | time | rate |
|---|---|---|
| `gemv_nvfp4` as it stands | 179 us | 1.03 TB/s |
| the probe: no activation tile | 142 us | 1.30 TB/s |
| the probe, sixteen bytes a lane | 142 us | load width cleared |
| the probe, E2M1 computed not looked up | 259 us | the table cleared, and arithmetic is much worse |

So the activation tile is 19% of the gap, not all of it: even with no activations the code read reaches
1.30 where a plain stream reaches 1.69. Cleared as suspects: the eight-byte load width, the shared table
(computing the magnitude is nearly twice as slow as looking it up, and exact -- so the table stays), and
the activation tile itself, which is real but second.

What is left, and what the arithmetic points at, is the scale byte. With two groups a lane a warp reads
four sectors of codes and two of scales for every 512 bytes; 1.69 * 4/6 is 1.13, which is close enough to
the probe's 1.30 to be the next thing to attack -- and reading four or eight scale bytes a lane would take
the scale's share down four- or eight-fold.

None of this reaches basalt on its own. Even at the streaming wall, 18.5 GB is 11 ms, which is 91 passes a
second with no overhead at all -- so a single-token kernel cannot land in 84-110, and the target needs
speculation. That is why the batched product matters more than the last 20% of the kernel: it is what
makes a pass carry several tokens.
## Where the throughput actually is, measured (2026-12-25)

`blood test -k "rows to a lane"`, on 16384 x 19968, plus ptxas from `--ptxas-options=-v`
on the module the shim compiles.

### The GEMV is not tile-bound, and not spilling

`gemv_nvfp4` reads 184 MB in 179 us, 1.03 TB/s, against `read_bench`'s 1.69 TB/s for the
same bytes. A lane re-reads sixteen activation floats for every eight bytes of codes, so
that looked like the gap. It is not: giving a lane R rows at one column offset, one
activation group reused R times,

    R=2  181 us (4 warps)   R=4  169 us (4 warps)   R=8  291 us
    R=2  179 us (8 warps)   R=4  173 us (16 warps)  R=8  295 us

each bit-identical to the one-row kernel (worst 0.0, the reduction order within a row is
unchanged). Reusing the tile four times buys 6 us where *removing* it entirely -- the
`_probe` kernel -- bought 37. ptxas reports 40 registers and zero spill bytes for
`gemv_nvfp4`, and 77 registers with no spills at R=8, so the R=8 cliff at 291 us is
occupancy, not spilling.

So the 179 decomposes as: 109 the bytes at the stream rate, ~33 the dequant (a table
lookup and an FMA a weight, ~1 instruction per weight at a quarter of issue), ~37 the
activation tile. The two fixed parts are near their floor.

### And it does not transfer to the engine's shapes

Serving through the four-row mapping costs **25.9 ms a token against 24.2** for the
one-row kernel, at both four and sixteen warps. The engine's projections are thousands of
rows, not sixteen thousand; the 184 MB benchmark is a shape it never asks for. The one-row
kernel stays the default and the variants stay probes.

### No FP4 tensor core on this card, so no dequant shortcut

NVRTC and ptxas on this machine, arch by arch (`sm_120a`, compute cap 12.0):

    mma.sync.aligned.m16n8k16.f32.f16.f16.f32      sm_120a  OK      (control)
    mma.sync ... kind::mxf4nvf4.block_scale        sm_120a  ptxas: Unexpected instruction types
    mma.sync.aligned.m16n8k32.kind::f8f6f4         sm_120a  ptxas: Unexpected instruction types

The control assembles, so the constraint style is right and these are real rejections: the
RTX 5090 exposes no `mma.sync` route to FP4 or FP8 matrix multiply. There is no dequant in
hardware on this part, which is why the scalar kernel's 3 instructions a weight cannot be
traded away.

### Which leaves batching, and the ratio that decides it

Per code byte a lane spends 64 bytes of activation reads at k=1, R=1. With k tokens
verified at once and R rows to a lane that ratio is **8k/R**: batching multiplies the
activation traffic by k and row-reuse divides it by R. The existing `gemv_nvfp4_k` -- 16
rows a block, one row a lane -- therefore needs 8x the activations at k=8 and measures
1155 us against 179, a 1.24x return. It is an untuned probe, not a ceiling: at k=8 with
R=4 the same read of the codes carries twice the activation traffic of k=1, so ~216 us for
eight columns against 179 for one.

That is what makes speculative decoding worth building rather than hopeless, and the
arithmetic of it on this engine:

    a token now                     24.27 ms   41 tok/s
    the code read inside it         17.95 ms   (68 layers x 0.264, 74% of the token)
    a verify pass at k=8, tiled     ~24-28 ms  one code read, shared; the rest scales
    2.5 accepted drafts             9.6-11.2 ms a token    83-104 tok/s

So the order of work is: a **tiled k-column product** (BM rows a block, R=4 rows a lane,
k columns, the codes read once, activations in shared memory), then a drafter on top of
it. Nothing else gets past ~52 tok/s, which is what the single-token path reaches even if
the activation tile were free.

### The engine-side cheap win, still unclaimed

Not in the GEMV: the core's 16 layers cost 0.497 ms each against 0.295 in pass 0 and the
coda, 3.2 ms a token. 14 `res_lora_a`/`res_lora_b` launches a layer, 224 a token, plus
four mixer round trips (download, host blend, upload) that drain the queue. The two
`lora_add` calls per group -- q, k, v from the normed input; gate and up from `m` -- are the
first thing to fuse, 14 launches to 8. `res_lora`, the one-launch version, was measured at
52 us a projection on one SM and is why they were split; a group-wide version is a
multi-block A and B, not that kernel.

### Quality is still unmeasured

Only logit agreement exists: argmax 13796 against the numpy oracle, worst 0.055 against
the host path, 0.19 host against numpy, and the int8 KV cache at 0.01 of a logit. No
perplexity, so "no compromise in output quality" is not yet evidenced by anything that
measures quality.

### The tiled k-column product, measured: batching does not pay (2026-12-25)

`gemv_nvfp4_kt`: four rows a lane, k columns, the activations for all k columns in shared
memory once a block (32 KB whatever k is), the codes read once for all of them. Bit-exact
against k separate passes (worst 2.1e-6, reassociation only). `blood test -k "k columns at
once, tiled"`:

    k=1   319 us   (the tile is all overhead at one column)   k=5  726 us   145 us a column
    k=2   390 us    195 us a column                           k=6  791 us   131
    k=3   507 us    169                                       k=7  978 us   139
    k=4   544 us    136                                       k=8  896 us   112

Against 181 us for one column, eight columns cost 4.95 passes. That is the finding, and it
is the opposite of the one the 8k/R ratio suggested: **the dequant is per column.** Each
column multiplies every weight, so the bytes are the only thing shared, and they are 109 of
the 181. Writing t(k) = 109 + k*(dequant + activations) gives 109 + 8*(33 + 74) = 965
against 896 measured -- the model holds, and it says what has to be true for batching to
pay: the per-column arithmetic has to be near zero, which needs hardware dequant, which this
card does not have (above).

So speculative decoding cannot reach basalt's 84-110 tok/s here. For a verify pass to beat
41 tok/s it would have to accept more than five drafts per pass, out of eight. The
single-token ceiling stands at ~52 tok/s even with the activation tile free, and 41 is what
it runs today.

`CUDA_R_4F_E2M1` is in `library_types.h` and cublasLt 12.9 carries block-scale matmul
attributes, but the only matrix scale mode in `cublasLt.h` is
`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE` -- MX, 32-element e8m0, not this pack's NVFP4 with
16-element ue4m3. A library route would mean requantising the weights to MXFP4 first, and
that is a different engine's decision, not a kernel's.

### The dequant shared across columns, and 64 rows a block (2026-12-25, later)

Two corrections to the kernel above, both measured on the same 16384 x 19968 test:

**(1) The sixteen table lookups were per column.** Each column multiplied every weight, so
each column re-ran the dequant. Dequantising the row once into sixteen registers and letting
every column read those registers took k=8 from 896 to 723 us (4.95 passes to 4.04).

**(2) 64 rows a block, not 32.** The activation tile is re-read from global by every block,
and reuse grows with rows a block. Sixteen warps (eight rows a lane, 64 rows a block) took
k=8 to 637 us -- 3.56 passes. Registers are what stops it going further: holding the
dequantised row costs 16 floats a row, so 128 registers a thread at R=4 in 116 threads' worth
of code, and 64 rows a block is already the whole register file of an SM.

    k=1  289 us        k=4  419 us  104 us a column   k=8  637 us   79 us a column
    k=2  327 us  163   k=6  572 us   95                (one column alone: 179 us)

**What this means for speculative decoding, arithmetically.** A verify pass is worth building
only if a pass costs less than the accepted drafts times the single-token pass, i.e.
637 < alpha * 179, so alpha > 3.6 out of 8 drafts. Basalt accepts ~2.6 out of 16. At alpha
2.6 a k=8 pass costs 245 us a token against 179 -- 1.37x slower, not faster.

So on this card the engine's throughput is what it is: 41 tok/s now, ~52 at the ceiling with
the activation tile free, and no batching or drafting route past it without hardware dequant,
which sm_120 does not expose. Getting there needs either a different numeric format
(MXFP4 via cublasLt, which means requantising the pack) or the Sparks.

### The target, as decided (2026-12-25)

Rob's call, on the evidence above: **accept 41-52 tok/s on the 5090.** Basalt-parity
throughput is dropped as a target for this GPU and moves to the Sparks. What is left to win
here, in order:

1. The core's 3.2 ms a token -- 14 `res_lora_a`/`res_lora_b` launches a layer against 16
   layers, plus four mixer round trips that each drain the queue. Fusing q|k|v and gate|up
   takes 14 launches to 8; the mixers want a kernel so the residual never leaves the card.
2. The activation tile, worth 37 of the 179 us a projection at best.
3. **Perplexity**, which nothing yet measures. The goal's "no compromise in output quality"
   rests on logit agreement alone: argmax 13796 against the numpy oracle, worst 0.055 against
   the host path, int8 KV at 0.01 of a logit. A held-out corpus run twice, looped and with
   the adapter zeroed, is what would make that clause evidence rather than assertion.

### Where the core's 3.2 ms goes, measured (2026-12-25, later still)

Two new measurements, because the 3.2 ms was an inference and it was the wrong size.

`blood test -k "adapter launches cost a token"`, on the core's own shapes (q 6656->4096,
k and v 6656->256, o 4096->6656, gate and up 6656->19968, down 19968->6656), 224 launches a
token:

    all 224 queued, one wait at the end:   4521 us
    the same with a wait after each layer:  937 us
    four mixer round trips:                  60 us

Queued deep it is 4.0 us a launch; with a wait every fourteen it is 0.84. Counter-intuitive
until you see that a deep queue is the driver's problem and a shallow one the GPU's.

In situ, though, the answer is neither: with the adapter off for the whole engine the token
goes **24.27 ms to 22.55 ms**, so the adapter costs **1.73 ms**, and 1.73/224 = 7.6 us of
critical path a launch. That is the 3.2 ms explained -- 1.73 adapter, 0.06 mixers, and the
rest the recorder's sixteen residual reads, which the served path does not do.

So the core is not doing hidden work; it is paying launch latency on 224 tiny dependent
kernels. The fix is to stop launching them one at a time:

- 14 launches a layer becomes 8 by fusing groups that share a shape (q|k|v take the same
  input, gate|up differ only in destination), worth ~0.7 ms.
- Better, and what the dependency actually allows: every B writes into the buffer its next
  consumer reads, so B can be folded *into* that consumer instead of launched -- `res_qk`
  takes q|k|v, `elem_silu` takes gate and up, `res_gate` takes o, the norm after down takes
  that one. B disappears as a launch and its write stops being a hazard on the product before
  it, which is what serialises now. That is 14 down to 4, worth ~1.2 ms, and it is a
  five-kernel change rather than a new kernel.

Ceiling for this line of work: 44 tok/s (the token with the adapter off), against 41 served
and the 52 that only a free activation tile would give.

### Served path re-checked after the kernel work (2026-12-25)

The shim gained the tiled k-column kernel and lost nothing else, so this was worth
re-checking rather than assuming:

    /health        {"ok":true,"engine":"blood","loop":"on","tokenizer":"not applied"}
    completions    {"tokens":[13796,26,13796,373,5711,...],"tok_per_s":40.56146518639357}

16 tokens from `{"tokens":[954,7963,323,11698,373]}` at 40.56 tok/s, the same number as
before the kernel work (40.59), and 13796 is the same first token. `gemv_nvfp4` is the
committed kernel byte for byte: the four-row mapping is a probe, not the default. Card
released to 3303 MiB, 0%.

### Quality at six positions, against the numpy oracle (2026-12-25, later still)

The fixture gate had one position, the last of "The capital of France is". One sample says little:
a port that agrees there can be wrong a token later, where the pass-1 and coda caches have grown,
a window layer sees more than itself, and the KV ring has not wrapped.

`tools/loop_full_ref.py` now computes the head at every position and `--out-all` writes them
(6 x 202112 f32, 491 s for six tokens, 82 minutes of CPU). The tokens are the five-token prompt
plus the model's own next token, so the sixth position is a state the caches reached rather than
one hand-picked:

    position 1: argmax   198 vs   198, worst |d| 0.335,  9.96% of rms
    position 2: argmax   323 vs   323, worst |d| 0.223,  4.57%
    position 3: argmax   290 vs   290, worst |d| 0.289,  6.71%
    position 4: argmax   373 vs   373, worst |d| 0.166,  3.93%
    position 5: argmax 13796 vs 13796, worst |d| 0.190,  3.45%
    position 6: argmax    26 vs    26, worst |d| 0.174,  3.46%

`blood test -k "every position"`. **The argmax agrees at all six**, which is what sampling would
see, and the worst single logit of 202112 is within 10% of that position's rms, typically 3.5%.

The bound is a fraction of rms and not an absolute, because the positions do not share a scale:
position 1 carries the anchor's scale and position 5 a residual rms of 5, so one absolute number
would be lax at the front and impossible at the back. Position 1 at 9.96% is the tight one, and
it is the one to look at if a future change moves the numerics -- it is where the loop has moved
the least and the residual is largest.

What is compared is the whole engine against an implementation that shares no code with it: numpy
reading the same 19 GB of packed weights and the same checkpoint, from `src/model/loop/schedule.cpp`
independently. Reassociation over 68 layers and a 4-bit dequant a term is the whole of the
difference; there is no path by which a mis-wired loop produces argmax agreement at six positions
in a row.

### Grouped adapter launches, and what did not work (2026-12-25, last)

Fourteen launches a layer became eight. The q|k|v adapters share the normalised input and the
rank, and so do gate|up, so each group is one launch for the first half of the pair and one for
the second:

    a token   24.27 ms -> 23.70 ms      41 tok/s -> 42
    the core   7.90 ms -> 7.34 ms       (-0.56)

Transparent: `worst |d| 0.0549798`, the same to every digit, and the six positions against the
oracle unchanged. Grouping launches must not change an answer.

Two things were tried and thrown away, recorded so they are not tried again:

- **A delta buffer per group, with the consumer adding it.** The idea was that B's write into
  the product's buffer makes B wait for the product; give B a buffer of its own and the pair
  overlaps the product instead of following it. Six kernel signatures, five buffers, 24.32 ms
  -- no better than the 24.27 it started from, and bit-identical output. So the 6.6 us is the
  launch and not the hazard. Reverted.
- **Four rows to a lane at the engine's own shapes**, which the 184 MB benchmark likes (169 us
  against 179) and which serves *worse*: 25.9 ms a token against 24.2. The benchmark's sixteen
  thousand rows are a shape the engine never asks for.

Also measured, because it decided the above: dropping slots 4 and 5 removed four launches a
layer and 0.42 ms, which is what says the count is linear at ~6 us a launch.

Where the 23.7 ms now sits: products 18.0 (76%, at 1.03 TB/s and dequant-bound with no tensor
core to move the dequant to), pass 0 10.04, core 7.34, coda 5.30, entry 0.30, head 0.70. The
ceiling on this card is ~50 tok/s and it needs the activation tile free, which the probe shows
is worth 37 of 179 us and which no mapping has collected yet.
