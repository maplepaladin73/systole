# GEMV-LDS-BRIEF.md — what bounds `gemv_nvfp4_k4r`, and the next experiments

Produced by a read-only research sub-agent against `prototype/vendor/cuda/shim.c`
(`gemv_nvfp4_k4m`, `k4r`, `k8v`, `k4p`, `k4q`, `k8m`, `e2m1_magnitude`, `ue4m3`, `ue4m3b`, the launchers) and
`PERFORMANCE.md` §8.9 and §8.12, at the point where §8.13 had not yet been written.

Two of its predictions were then **tested and refuted** in §8.14 (E1 in two forms: `k4s` and `k4t`, both slower
than k4r). Read §8.14 before acting on E1, and prefer E2.

## 1. Geometry as it launches

`bi_gemv_k4p_common` at rows_per 32 and 13 warps: `red[32][16][4]` is 8192 B plus a 64 B table, 8256 B of
static shared memory, 416 threads, 416 groups = exactly one row of cols 6656 and 1248 groups = three of them.
No dynamic shared memory. 80 registers, no spills, **64 of them are `a0[16]..a3[16]`** — the activation
vectors. There is no `__launch_bounds__`.

## 2. Inner-loop budget, per warp-row = 288 B (256 B codes + 32 B scales)

Per lane per row: 1 `LDG.64` (k4r; k4m issues two `LDG.32`), 1 `LDG.U8` scale, **16 `LDS.32`** for the e2m1
table, **96 FP32** (8 k-steps x 4 positions x FMUL+FFMA+FADD), 20 SHFL + 20 FADD, about 32 integer, 4
predicated STS, ~5 branch: **about 195 warp-instructions a warp-row**.

Cross-checks: 32 lanes x 64 MAC / 288 B = **7.1 MAC/byte**; 1.5 issue slots per product = 10.7 FP32 per byte.
`tab[0..15]` is 64 B, banks 0–15, one word a bank, so equal indices broadcast: **no bank conflicts.**

## 3. At 599.8 GB/s the pipes are empty

| resource | per warp-row | per SM | capacity | busy |
|---|---|---|---|---|
| issue | 195 | 2.39 G/s | 9.6 G/s | 25% |
| FP32 pipe | 116 | 1.42 G/s | 9.6 G/s | 15% |
| LDS pipe | 16 | 196 M/s | 2.4 G/s | 8% |
| LDS+SHFL (MIO) | 36 | 441 M/s | 2.4 G/s | 18% |
| LSU (LDG+STS) | 6 | 74 M/s | 2.4 G/s | 3% |

Ceilings implied by this mix: FP32 4050 GB/s, LDS 7340, MIO 3260, issue 2440, HBM 1690. **Neither the FMA pipe
nor the LDS gather can bind.** That is why the table-removal idea is rejected below despite being exact.

## 4. What binds: resident warps

`R(W) = R_inf * W / (W + Wh)` with `R_inf` 1873 GB/s and `Wh` 51 fits k8m (8 warps, 254 GB/s) and k4m
(24 warps, 528) and then predicts k4p at 16 warps = 447 (measured 450) and k4r at 24 = 600 (measured 600).
`R_inf` is the card, so **the whole 3x gap is `Wh`** — exposed latency that needs warps, not bytes.

Depth is refuted by measurement, not argument: k4p holds 18 432 B a multiprocessor in flight against k4m's
6912 and lands exactly on its 16-warp point.

k4r's 13.6% is the same 24 warps with a shorter dependent chain (one scoreboard entry, branch-free `ue4m3b`),
`Wh` 61 to 51.

Ceiling: `65536/(80*32)` = 25.6 warps, and register allocation is in units of 8, so 88 registers allocates and
three blocks become two. **80 is a cliff, not a plateau.**

| positions in registers | registers | warps | GB/s |
|---|---|---|---|
| 4 | 64/80 | 24 | 599 |
| 2 | ~48 | 40 | 823 (predicted) |
| 1 | ~32 | 50 | 919 (predicted) |
| 8 | 167 | 8 | 254 (k8m, measured) |

**§8.14 tested the 2-position row and got 568.7, then forced 64 registers and got 547.3.** The prediction is
about the hardware; the source-level move does not reach it, because the compiler hoists the other pass and a
register cap is paid in spills. Treat the table as a statement about warps, not about a refactor to write.

## 5. What is free and what is fixed by bit-exactness

Free: which pass a position is computed in, the load path (LDG / `cp.async` / shared), staging, position
batching.

Fixed: `s += w0*a[p] + w1*a[p+1]` (the FMUL+FFMA+FADD pairing), the five-level butterfly, `s *= sc`, the
chunk-major accumulate and the fold over warps in warp order (so `warps` is not free), dequantise-then-dot
(re-associates), and two dependent FMAs.

## 6. Experiments, ranked

- **E1 — two positions a pass, two passes a row block.** *Built and refuted: `k4s` 568.7, `k4t` 547.3, both
  against k4r's 602.0. See §8.14.*
- **E2 — `cp.async` ring of codes and scales, 3–4 stages, on top of E1.** Depth without registers, which is
  the one way to attack `Wh` that k4p/k4q/k4s/k4t have not already spent. 40 000 B a multiprocessor in flight
  against 6912; predicted 900–1000 GB/s. Shared memory: 3328 B a row plus 416 B of scales, so four stages is
  23 KB a block and 115 KB for five. **This is the next thing to build.**
- **E3 — 8 then 16 positions a weight pass, activation tile in padded shared memory.** Does not raise GB/s; it
  halves the bytes a token. Blocked today by 128 floats = 167 registers (k8m, 254 GB/s) and by a per-block tile
  of 6656 x 8 x 4 = 213 KB. Column tiling changes the partition, so it needs a new reference output.
- **P0 — a strided `read_bench` twin** (8 B a lane, 3328 B stride, 288 B a warp-row, 8/16/24/40 warps). If it
  sits on `R(W)`, E2 is the answer; if it hits 1.4 TB/s at 24 warps, the access pattern is fine and the
  problem is the dependency chain.

## 7. Rejected, with the reason

- **Removing the shared-memory table.** An exact branch-free form does exist: `m = nib & 7`;
  `bits = 0x3F000000 | ((m&3)<<22) | ((m>>2)<<24)`, clear bit 22 for `m == 1`, OR `(nib&8)<<28` for the sign —
  exactly {0, .5, 1, 1.5, 2, 3, 4, 6} and their negatives, ~4–10 integer ops a nibble. But it replaces one LDS
  (8% of a 196-cycle budget) with 4–10 slots that move FP32 from 15% toward 30%: break-even, and no answer for
  a kernel whose LDS ceiling is 7.3 TB/s. Keep it as an enabler for E3.
- **Moving `a0..a3` to shared memory** without changing the partition: a block owns the whole row, so the
  footprint is `cols x 4 x 4` = 106 KB at 6656 and 320 KB at 19968. Not possible; E1/E2 instead. If a tile is
  ever built, pad 16 B a group — a 64 B lane stride on `LDS.128` is an 8-way conflict.
- **Deeper unroll.** `k4p`/`k4q` measured, both land on their warp count.
- **`dp4a`.** Operands are exact fractions times arbitrary f32; quantising them changes every product.
- **HMMA / bf16 / fp16 / tf32 / nvfp4.** The weights are exact in all of them, the activations are not, and the
  16-term dot is a tree. No bit-exact tensor-core path against an f32 mul/fma/add chain.
- **Atlas.** Not read, AGPL.

## 8. Credits

Ideas only; no source copied; `PROVENANCE.md` governs.

- llama.cpp `mul_mat_vec_q`, `vec_dot_q4_K`, `mmvq_prefetch_l2`, `mul_mat_q` — MIT.
- CUTLASS multistage `cp.async`, `PipelineTmaAsync`, nvfp4 — BSD-3.
- FlashInfer fp4 GEMV — BSD-3.
- vLLM Marlin and the fp4 GEMV paths — Apache-2.0.
- The `R(W)` fit, the Little's-law diagnostic, and k4m through k4r are ours.
