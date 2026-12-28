
## 8.78 — the rate fix: cp.async ring + branchless decode (CPU-only iteration)

The 8.77 GPU gate (`zz_s8a_w4a16`, 2026-12-28) ran parity **1.64e-4, 4/4 lanes** but the rate
came in at **163 GB/s cold on the ffn gate (457 us) against k4t's 71 us (1.05 TB/s)** — 9.1 %
of the 1.79 TB/s card, so the plain `ld.global` staging + if-chain decode were the bug, not
the memory system. This iteration (port 8011 serving -> CPU-only) replaces both:

* staging: `cp.async.cg.shared.global` 16 B code pieces (512 pieces / 128 threads = 4 a
  thread, strided `p = tid + 128k`, row p>>3, piece p&7) + `cp.async.ca.shared.global` 8 B
  scale half-rows (one a thread); 4-stage ring; prologue ST = 4 stages with one
  `commit_group` each; wait `wait_group<3>` (wait_group 0 in the tail), `__syncthreads()`,
  compute, `__syncthreads()`, issue chunk c+ST, commit (8.76 ordering). Bounded tails use
  the PTX src-size 0 zero-fill;
* decode: branchless `w4_e2m1x2_f16x2` (PRMT magnitude table) and `w4_e4m3_f16` (f16 bit
  arithmetic + selp for the e=0 subnormal table) — bit-identical to the 8.77 decoders for
  all 256 code bytes and 255 finite scale bytes (verifier: `nvrtc_check.py` + the CPU
  cross-check excerpt in `probe.log`); the `xk[4]` / `yp[4]` local pointer arrays are gone
  (0 stack, 0 spills, 68 regs);
* SASS: 5432 -> 2304 instructions, 390 -> 44 branches, 128 PRMT, 64 HMUL2, 64 F2F, 16 HMMA,
  40 LDGSTS.E.BYPASS.128 (16 B) + 10 LDGSTS.E.64 (8 B); wait lowers to `DEPBAR.LE SB0, 0x3`.

CPU gates (all green): NVRTC sm_120 rc=0; ptxas 68 regs / 36,864 B smem / 0 spills / 0
stack; gcc `-fsyntax-only` of the shim; `blood check`; `blood build blood_inference.main
--release` with `LIBRARY_PATH=/tmp`; `blood lint`; glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4.

GPU gate still pending (same command as 8.77):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```
Expected: parity <= 0.05 (8.77: 1.64e-4), ffn gate >= 1.4 TB/s; then zz_s5_262k, zz_s3_gemv_k4m,
zz_s7h_pipe, zz_s6_prefill_parity, full suite, `blood build --release`.

## 8.79 — the activation path (CPU-only iteration)

The 8.78 GPU gate (`zz_s8a_w4a16`) kept parity at **1.64e-4, 4/4 lanes** and moved the rate
to **409 GB/s** (Blood gate) / **323 GB/s** (standalone) from 163 — still 3.4x below the
1.4 TB/s claim. The lead's ablation of the committed 8.78 kernel on the ffn gate shape
(19968 x 6656, cold 150 MB flush) isolated the rest:

| ablation | time | rate |
|---|---|---|
| staging only (no compute) | 53.25 us | 1.404 TB/s (the cp.async ring meets the claim) |
| full minus the x loads | 57.09 us | 1.31 TB/s |
| full kernel as committed | 231 us | 323 GB/s |
| x loads L1-resident | 75.8 us | 986 GB/s |
| chunk-level x prefetch in registers | 86 us | 869 GB/s |
| x pre-packed f16x2 | 84 us | 890 GB/s |

* cause: the group loop read the lane's four activation floats as 4 scalar `__ldg`
  (4 B, table-wide `LDG.E.CONSTANT`), four instructions before the mma that consumes them.
  x is 106 KB (4 lanes x 6656 f32) and the 150 MB flush makes it cold, so every group paid
  DRAM latency with only 8 warps/SM (2 blocks/SM by 36,864 B static shared).
* 8.79: the whole chunk's x (16 groups x 4 floats a lane = 32 `float2` loads) is loaded at
  the top of the chunk loop, every load issued before the first cvt (one latency), and the
  next chunk is prefetched into a second `float2[16] x 2` buffer while this one computes —
  two chunk bodies per loop turn (ping-pong).  Weights, decode and mma order are untouched
  (same values, same order): the 8.78 parity result carries over.
* ptxas sm_120: **176 regs, 0 spills, 0 stack**, 36,864 B smem -> 2 blocks/SM (8 warps/SM);
  176 regs x 32 x 4 warps = 22,528 of 65,536 registers -> not register-limited.  `launch_bounds(128,3)`
  = 166 regs, `(128,4)` = 128 regs but 308 B spills (rejected).  SASS: 96
  `LDG.E.64.CONSTANT` (32 a chunk x 3 chunk bodies: 2 ping-pong + tail), 48 `HMMA`, staging
  40 + 10 `LDGSTS` unchanged.
* expected on the card, per the ablation: ~86 us ffn gate = **869 GB/s** (~84 us = 890 GB/s if
  the f16x2 conversion is free) vs **323 GB/s** today = 2.7x; gate 1.4 TB/s stays the target
  (shipped k4t = 1.05 TB/s at 71 us).
* CPU gates green this iteration: NVRTC sm_120 rc=0, ptxas 176 regs / 0 spills, decode
  verifier 256/256 + 255/255 exact, `blood check`, `blood build blood_inference.main --release`
  (`LIBRARY_PATH=/tmp`), gcc `-fsyntax-only` shim.c, CPU tests green.  GPU NOT FREE (port 8011
  serving) -> PR open, no merge, no tag.

# 8.77 — P0: tensor-core W4A16 decode weight kernel

The slice: the 18.0 GB of NVFP4 weights a four-lane decode step reads (68 layer calls + the head),
**22.1 ms of the 42.62 ms step at 814 GB/s** through `gemm_nvfp4_tma` / `gemm_nvfp4_k4t`
(`probe_w4a16.py`, `probe.log`, CPU-only from the measured 8.45 rate and the 8.46 cost map).
Floor **10.06 ms** at the 1.79 TB/s card ceiling, 11.25 ms at the 1.6 TB/s basalt sustains.
The gate target is **1.4 TB/s** -> 12.86 ms weight slice -> **33.36 ms step**, 0.78x of 42.62.

Why the wall is load latency, not the multiply: the shipped path reads the codes through a
2-stage TMA ring with an f16 hi/lo split of the activations and a per-byte shared LUT
(`lut16[256]` / `slut[256]`), 1024 threads, 64-row blocks; 2 stages of 8192 B codes + 8704 B
activations = 3.38 MB in flight per launch, which covers 1.89 us at 1.79 TB/s, against a
measured 814 GB/s. The value of the tensor-core route basalt shows is not the MMA FLOPs (9 FLOPs
a weight a lane is nothing) but the *decode*: the weight fragment is decoded in registers and
reused across N token columns, so no shared-memory LUT, no f16 hi/lo activation split, and no
per-byte table traffic.

## What was built

`gemm_nvfp4_w4a16` (`w4a16_kernel.cu`, spliced as `BI_W4A16_SRC` by `gen_w4a16.py`):

- **one block = 64 weight rows, 128 threads** (4 warps, each one 16-row m-tile), one CTA per
  64 rows (`blocks = ceil(rows/64)`);
- **4-stage shared ring** of a CH=256-dim chunk: swizzled codes 64 rows x 128 B = 8192 B
  + scales 16 groups x 64 rows = 1024 B -> 9216 B a stage, **36,864 B** static shared
  (sm_120 48 KB static cap). First cut: plain `ld.global` + `st.shared`, one stage issued
  ahead of the mma of the current chunk; the `cp.async.cg` ring is the next step if the rate
  falls short;
- **in-register E2M1 decode**: code byte -> two f16 values (`w4_byte_f16x2`, the 8-magnitude
  table `{0,.5,1,1.5,2,3,4,6}` + sign bit), the 16-value group's E4M3 scale -> exact f16
  (`w4_sc_f16x2`, the 8.9 exact-byte decoder), broadcast with `mul.f16x2` — `e2m1 * e4m3` is a
  finite f16 (<= 2688), so no scale loop, no LUT in shared;
- **`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`** with the weights as A (16 rows x
  16 K) and the four token lanes as the N=8 tile (4 pad). Thread (g4, t4) holds weight rows
  g4, g4+8 at k-slots 2t4,2t4+1 and 8+2t4,8+2t4+1: the two swizzled code bytes of the group
  at device positions `2*t4` and `2*t4+1` (one `u16` load; the 8.61 swizzle inverse is
  `dev(k) = 2*(k&3)+(k>>2)`);
- activations read as f32 from global per lane and converted `cvt.rn.f16.f32` to the B
  fragment; epilogue multiplies the f32 accumulator by `ts`.

`gen_w4a16.py --apply` splices the kernel literal, the `bi_src_parts` entry, the kernel
pointer registration, `bi_gemm_nvfp4_w4a16`, and the Blood FFI (`cuda.blood` service + Live
impl, `sys.blood`, `package.blood`). The kernel compiles under NVRTC for compute_120
(no errors); ptxas reports **74 registers, 36,864 B smem, 128 threads, 0 spills** — 2 blocks
/SM by smem (8 warps/SM).

## Price (probe_w4a16.py / probe.log), CPU-only

| path | rate | weight slice | step (4-lane @262144) |
|---|---|---|---|
| shipped k4t (measured) | 814 GB/s | 22.1 ms | 42.62 ms |
| gate target | 1.4 TB/s | 12.86 ms | 33.36 ms |
| basalt sustains | 1.6 TB/s | 11.25 ms | 31.76 ms |
| card ceiling | 1.79 TB/s | 10.06 ms | 30.56 ms |

The lever is 9.3 ms (22 % of the step) if the port reaches the gate, 11.9 ms at the ceiling.
17.6 GB of the 18.0 is weights read (68 layer calls x 272,203,776 B + head 756,707,328 B).

## Gate: `prototype/zz_s8a_w4a16.blood`

1. parity on a real-width rectangle (48 x 6656, swizzled codes): `gemm_nvfp4_w4a16` against
   the f16-mma reference `gemm_nvfp4_k4t` and against a CPU `pack.dequant` product; assert
   worst |d| <= 0.05 and >= 3 of 4 lanes agree on the argmax;
2. rate on the five layer shapes a four-lane layer issues (8704x6656, 6656x4096, 19968x6656,
   19968x6656, 6656x19968), cold with a 150,994,944 B flush subtracted; claim ffn gate
   (19968x6656, 74.76 MB) >= 1.4 TB/s.

Exact command (GPU window):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```

After this passes: `zz_s5_262k` (step 42.62 -> <= 34 ms expected), `zz_s3_gemv_k4m`,
`zz_s7h_pipe`, `zz_s6_prefill_parity`, the full suite, `blood build --release`.

## Status this iteration (CPU-only)

Port 8011 is listening and the 5090 holds another process's memory, so no GPU gate was run:
`s8a` has not been exercised on the card. CPU gates green: NVRTC compile (all shim sources),
`blood check`, `blood build blood_inference.main --release`, ptxas resource check.

## Credits

- basalt `src/kernels/cuda/window_gemm.cuh` and `window_gemm_nvfp4.cu` (MIT): the RS=64 /
  CH=256 / ST=4 windowed NVFP4 GEMM with the weight fragment decoded in registers and the
  same weight tile reused over the token columns.
- cutlass `examples/79_blackwell_geforce_gemm/79a_...cu` (BSD-3): the sm_120 block-scaled
  NVFP4 GEMM geometry (Small block 128x128x128, `nv_float4_t`, mma.sync block_scale).
- vLLM `marlin_utils_fp4.py` (Apache-2.0): the NVFP4 group-16 scale layout and permuted
  weight packing (S0E5M3 scale format).
- llama.cpp `mmvq.cu` (MIT): the NVFP4 GEMV reference used for the E2M1 nibble order.

## 8.80 — split-K for the underfilled grids (CPU-only iteration)

The 8.79 GPU gate (`zz_s8a_w4a16`, 2026-12-28, port 8011 free) kept parity 1.64e-4 / 4-4
argmax and moved the rate to **1,158 GB/s on the ffn gate** (19968 x 6656, 64.54 us) — 2.8x
of 8.78, ahead of k4t's 1,114 GB/s there — but the small-row shapes lag: attn q|gate|k|v
8704x6656 **637 GB/s**, attn output 6656x4096 **517 GB/s**, ffn down 6656x19968 **447 GB/s**;
five-shape total 377 us vs k4t 273 us for 272 MB.

Why (probe_splitk.py / probe_splitk.log): grid = ceil(rows/64) blocks against 340 block
slots (170 SMs x 2 blocks/SM by the 36,864 B shared ring) — 0.40 / 0.31 / 0.31 wave on the
three small-row shapes, leaving most of the card idle.

What 8.80 changes (own code; credit: basalt `window_gemm.cuh:194-217,473-540` for K-slice
work items, per-slice f32 partials, the per-tile ticket writer and the slice-order `__ldcg`
sum; llama.cpp `ggml-cuda/conv3d.cu:237-260,343-356` for the two-phase split-K bounds):

* kernel `gemm_nvfp4_w4a16` gains `int ks, float *partial, int *tickets`. grid.x =
  tiles * ks; `tile = blockIdx.x % tiles`, `slice = blockIdx.x / tiles` (tile-major so
  neighbouring blocks share a row tile's codes in L2). Slice s owns chunks
  `[s*cps, min((s+1)*cps, nchunk))` with `cps = ceil(nchunk/ks)`; the 8.79 chunk loop,
  staging and decode are untouched (the local chunk index adds `c_lo` to the global chunk
  for the group/byte offsets). `ks == 1` keeps the shipped 8.79 epilogue byte-for-byte.
* `ks > 1` epilogue: the slice's f32 accumulators go to `partial[slice][lane][row]`
  (four contiguous `rows` runs a slice — coalesced stores), `__syncthreads()`,
  `__threadfence()`, one `atomicAdd(tickets + tile, 1)`; the last slice
  (`old == ks - 1`) `__threadfence()`s, sums partials 0..ks-1 in slice order with
  `__ldcg` (K order, but a different f32 association from the unsplit running accumulator —
  same rounding class as k4t's 1.64e-4), writes `acc * ts` into y0..y3 and resets the
  ticket to 0 for reuse.
* launcher `bi_gemm_nvfp4_w4a16` owns a persistent partial workspace (max 3.2 MB) and
  ticket array (max 312 ints), grows them on demand like k4t's x-split workspace, zeroes
  the tickets with one host->device `cudaMemcpyAsync` on the stream (1.2 KB), passes
  `[ks, partial, tickets]` through the `cuLaunchKernel` extra array, and picks ks to
  minimize `ceil(tiles*ks/340) * (ceil(nchunk/ks) + 1)` over {1,2,3,4,5,6,8,10}:
  8704x6656 -> 2, 6656x4096 -> 3, 6656x19968 -> 3, 19968x6656 -> 1 (a 0.92-wave shape cannot
  improve: the wave-chunks product is unchanged). A host-side `BLOOD_W4A16_KS` override
  (absent/0 = auto) exists only for the gate; the engine never sets it.
* ptxas sm_120: **188 regs** (8.79: 176), 0 spills, 0 stack, 36,868 B smem (one extra
  4-byte `w4_last` shared int) -> still 2 blocks/SM by smem; 188 x 128 x 2 = 48,128 <
  65,536 regs. The kernel body and 6.27 MB in flight are unchanged.

Gate `prototype/zz_s8a_w4a16.blood` gains a **split-K parity arm** (forced ks = 3 on the
48 x 6656 rectangle, worst |d| vs k4t and vs ks = 1 <= 0.05, >= 3/4 argmax lanes) and a
**ks sweep** (1, 2, 3, 4, 8) on the three underfilled shapes; the rate arms now go through
the launcher's auto-ks. Same rate claim: ffn gate >= 1.4 TB/s (8.79: 1,158 GB/s).

Exact command (GPU window, BLOOD_PACK set):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```
Expected: parity arms <= 0.05; the three small-row shapes up from 637 / 517 / 447 GB/s
toward ~1.0-1.15 TB/s (ks 2 / 3 / 3), five-shape total 377 -> ~250 us (~1,090 GB/s, past
k4t's 273 us). After it passes: `zz_s5_262k`, `zz_s3_gemv_k4m`, `zz_s7h_pipe`,
`zz_s6_prefill_parity`, full suite, `blood build --release`.

CPU gates (all green): NVRTC sm_120 rc=0; ptxas 188 regs / 36,868 B smem / 0 spills / 0
stack; decode verifier 256/256 + 255/255; gcc `-fsyntax-only` of the shim; `blood check`;
`blood build blood_inference.main --release` with `LIBRARY_PATH=/tmp`; `blood lint` clean;
glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20,
pack_engine 1/1, zz_s7b_tokens 4/4.  GPU NOT FREE (port 8011 serving) -> PR open, not
merged, no tag.

## 8.81 — the group loop's decoders become 256-entry shared lookups (CPU-only)

8.80's GPU gate (five layer shapes 929.6 / 910.2 / 1145.5 / 1147.1 / 1123.4 GB/s, >= k4t
everywhere, total 248.9 us vs k4t 273.5 us) left the 1.4 TB/s ffn-gate claim failing at
1,145.5 GB/s (82 %). The lead's ablation put the remaining gap on the group-loop
instructions, not the memory ring: staging only 53.25 us = **1.404 TB/s**, full minus x
57.09 us = 1.31 TB/s, shipped kernel 64.54 us = 1,158 GB/s.

Measured SASS of the shipped kernel (ptxas sm_120, `cuobjdump -sass`): the steady-state
group body is **82 instructions** between consecutive `HMMA.16816` — 26 LOP3, 18
IMAD.SHL, 8 PRMT, 6 MOV, 6 IMAD, 4 F2F, 4 HMUL2, 2 LDS.U16, 2 LDS.U8, 2 SHF, 1 IADD3,
1 ISETP. Two pure byte functions dominate: `w4_e4m3_f16` (~13 ALU ops a row, 2 rows a
group) and `w4_byte_f16x2` (PRMT + shift/mask, 4 bytes a group).

8.81 (own code; credit vLLM Marlin `marlin_utils_fp4.py:10-100`, basalt
`nvfp4_grouped_mma.cuh:177-187` for the LUT-style decompress):
* `s_tab[256]` = f16x2 broadcast of `w4_e4m3_f16(b)` and `c_tab[256]` = `w4_byte_f16x2(b)`,
  1 KB each, initialized once per block by the 128 threads (2 entries a thread) + one
  `__syncthreads`; both bit-identical for all 256 bytes (CPU verifier in `nvrtc_check.py`);
* group loop: `s_tab[scb]`, `c_tab[pair & 0xffu]`, `c_tab[pair >> 8]`; mma order,
  activation path, staging ring, split-K epilogue and weight values untouched;
* ptxas sm_120: **192 regs** (8.80: 188), 0 spills, 0 stack, **38,916 B** smem
  (36,864 + 2,048) -> 2 blocks/SM preserved (77,832 B <= sm_120's 100 KB per-SM cap);
* SASS: group body **82 -> 38 instructions** (53.7 % fewer); scale LUT alone gave 64.

`probe_lut.py` / `probe_lut.log` count the SASS (reads the cubin from `nvrtc_check.py`).
Risk: the lookups are random-indexed per lane — shared-memory bank conflicts could give
back part of the instruction saving; the gate's rate arm decides.

CPU gates (all green): NVRTC sm_120 rc=0 (kernel alone + combined shim source); ptxas
192 regs / 38,916 B smem / 0 spills / 0 stack; decode verifier 256/256 + 255/255; gcc
`-fsyntax-only` shim.c; `blood check`; `blood build blood_inference.main --release`
(`LIBRARY_PATH=/tmp`); `blood lint` clean; glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4.
GPU NOT FREE (port 8011 serving) -> PR open, not merged, no tag.

GPU gate (same command as 8.80):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```
Expected: parity <= 0.05 / >= 3 of 4 argmax; ffn gate from 1,145.5 GB/s toward >= 1.4 TB/s.
