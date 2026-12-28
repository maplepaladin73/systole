# 8.83 P0 wiring: `gemm_nvfp4_w4a16` into the four-lane decode path (CPU-only iteration)

Port 8011 was serving (`ss -ltn` shows the listener; 25.7 GB of the 32.6 GB card used) -> no GPU
run. This directory holds the CPU-only evidence for the wiring change; the GPU gate is written
and requested, not run.

## What changed

* `prototype/glimmer_resident.blood`, `dev_matvec_into4` (the function `layer_res4` and both
  head call sites use for every four-lane projection): now calls
  `cuda.Gpu.gemm_nvfp4_w4a16(y0..y3, codes, scales, x0..x3, rows, cols, ts, 0u64)` instead of
  `gemm_nvfp4_k4t(..., 16, 8)`. Same buffers and outputs. `ks = 0` is the launcher's automatic
  split-K pick (`bi_w4_pick_ks`): 8704x6656 -> 2, 6656x4096 -> 3, 19968x6656 -> 1,
  19968x6656 -> 1, 6656x19968 -> 3, head 202112x6656 -> 2.
* `prototype/vendor/cuda/shim.c` (and its generator
  `fourlane-s4-forward-evidence/decode-w4a16/gen_w4a16.py`):
  * the split-K ticket zeroing is now `cudaMemsetAsync(g_w4_tk, 0, tiles*4, stream())` instead of
    `cudaMemcpyAsync` from a pageable `static int zero_block[1024]` on the capture stream. A
    pageable host source is not legal under stream capture (the 8.56 `zz_graph_step` capture
    records the whole four-lane step through this same call chain); a memset node is, and it has
    no host-source lifetime.
  * `extern int cudaMemsetAsync(void * dev_ptr, int value, bi_size_t count, bi_stream stream);`
    added next to `cudaMemcpyAsync` (symbol confirmed: `nm -D libcudart.so.12 | grep cudaMemsetAsync`
    -> `T cudaMemsetAsync@@libcudart.so.12`).
* `prototype/zz_s8b_w4a16_wire.blood` (new gate): real pack codes/scales parity
  `gemm_nvfp4_k4t` vs `gemm_nvfp4_w4a16` (auto-ks) on layer 0's five projection families and the
  output head (202112x6656, ks = 2), bound 0.05 / >= 3 of 4 argmax; and `dev_matvec_into4`
  against the direct `gemm_nvfp4_w4a16` call (bit-identical).

## CPU-only gates (all green; `cpu_gates.log`)

* `blood check` -> ok
* `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp) -> ok
* `blood lint`: 0 findings in the new gate / the edited function
* CPU test files: glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4,
  glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4
* NVRTC sm_120 compile of the kernel source rc=0 (`nvrtc_check.py`, no device context); the
  kernel source itself is unchanged from 8.82
* `gcc -fsyntax-only -I/usr/local/cuda/include prototype/vendor/cuda/shim.c` rc=0

## Predicted step (not yet measured)

The 8.82 GPU gate measured the kernel on the five layer shapes: 202.8 us vs k4t 277.4 us for
272 MB (1,342 vs 981 GB/s; ffn gate 1,434,489 MB/s, 80.1 % of the card). The four-lane step at
262144 was 42,224.8 us at 8.82 with k4t wired. The step at 8.82 (k4t wired) was 42,224.8 us; the k4t weight read is 18.0 GB at its measured
five-shape rate 981 GB/s = 18.3 ms, and w4a16's measured five-shape rate 1,342 GB/s = 13.4 ms
(12.9 ms at the 1.4 TB/s gate). Delta ~4.9 ms on the weight slice -> **step ~37.3 ms** expected
(33.4 ms at the gate rate).

## GPU gate (window requested)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8b_w4a16_wire.blood --release --show-output   # parity
BLOOD_PACK=<pack> blood test zz_s5_262k.blood --release --show-output          # step (42,224.8 -> ~37 ms)
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output        # rate (kernel unchanged)
BLOOD_PACK=<pack> blood test zz_graph_step.blood --release --show-output       # capture stays legal
BLOOD_PACK=<pack> blood test --all-reaching --release                           # full suite (the two
                                                                               # four-lane loop parity tests
                                                                               # compare wired vs single lane)
blood build blood_inference.main --release
```

Expected: `zz_s8b` worst <= 0.05 / >= 18 of 24 argmax, wiring arm exact; `zz_s5_262k` step
< 42,224.8 us (toward ~37 ms); `zz_graph_step` bit-identical capture/replay; suite green (the
loop parity tests hold their 0.5 logit bound against the single-lane reference).
