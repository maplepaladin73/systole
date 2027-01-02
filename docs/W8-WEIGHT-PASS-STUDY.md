# W8 weight-pass study — why the 8-row verify reads weights at ~half of HBM speed

Scope: docs-only, CPU-only. No GPU runs. Everything below is read off the current
`origin/main` sources (`prototype/vendor/cuda/shim.c`, `prototype/glimmer_resident.blood`,
`prototype/glimmer_prefill64.blood`, `prototype/glimmer_shapes.blood`), the recorded trace in
[`DECODE-BREAKDOWN.md`](DECODE-BREAKDOWN.md) §3/§8/§10, and static `ptxas` checks of the
installed CUDA 12.9 toolchain for `sm_120a`. Numbers marked **model** are derived from the
recorded aggregate, not separately measured per shape.

## 0. TL;DR

- The 8-row verify weight pass (`gemm_nvfp4_tma`, 260 layer launches + 1 head launch) moves
  **14.16 GB** of packed NVFP4 codes+scales (+0.76 GB head) per verify, not 12.2 GB. It runs at
  **~920 GB/s (≈51 % of 1.79 TB/s)** over **~16.2 ms** of the 21.5 ms chunk. The 21.5 ms
  whole-chunk figure is 14.91 GB / 21.5 ms = **694 GB/s (39 %)**; quoting 570 GB/s conflates the
  weight pass with elem/attention/head.
- Main losses, ranked: **(1)** no split-K on the TMA launcher, so the five launches/layer take
  7 waves where the work is 5.69 → **~29 % wave-quantization loss (~3.5–4.7 ms)**; **(2)** the
  TMA kernel's issued arithmetic intensity is 4× the useful value (M=16 with 8 live rows ×
  hi/lo split) → 1.70 TFLOP of MMA issued in 16.2 ms = **105 TFLOP/s ≈ 50 % of the f16 tensor
  peak**, i.e. the kernel is co-issue-bound, not purely memory-bound; **(3)** 1 block/SM,
  2-slot ring, 43,552 B smem, one consumer-gated TMA per chunk (~17 KB in flight/SM vs ~5×
  that in the 4-lane kernel), with half the TMA stream spent re-reading the pre-split x; plus
  260 `x_split8i` pre-launches.
- `sm_120a` (PTX 8.7, ptxas 12.9) **does** have native block-scaled e2m1×e2m1
  `mma.sync...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (the existing
  `gemm_nvfp4_a4` uses it), but **no** unscaled e2m1 `m16n8k64`, **no** `wgmma` (sm_90a only),
  and **no** `tcgen05` (ptxas rejects `tcgen05.alloc` on `sm_120a`). The W4A16 path is
  `mma.sync m16n8k16 f16` with in-register E2M1/E4M3 LUT decode; it cannot use the native FP4
  MMA without also quantizing activations to FP4 (W4A4).
- Top 3 experiments: **(a)** route the 8-position verify through the already-built
  `gemm_nvfp4_w8a16` (8 token columns live, weights-as-A, auto split-K): measured cold
  1,092/1,041/1,256/1,258/1,179 GB/s per shape → **~3.8 ms saved** across the weight pass
  (21.5 → ~17.5 ms chunk, ~4 ms incl. launch/x-split removal); **(b)** add split-K /
  per-layer persistent tile queue to the TMA path: **~2–3 ms** (≤29 % of 16.2 ms); **(c)** a
  16-token-specialised `p64` (NT=2, 64-row block, ≤48 KB smem, 2 blocks/SM): 24 → ~13–15 ms
  weight pass on the W=16 path (chunk 31.4 → ~21 ms), only worth it if W=16 returns.

## 1. Verified geometry and bytes

From [`glimmer_shapes.blood`](../prototype/glimmer_shapes.blood): `N_LAYER=52` (:10),
`EMBED=6656` (:11), `FFN=19968` (:12), 32 q heads / 2 kv heads × 128 (:13-15),
`VOCAB_ROWS=202112` (:17), `QGKV_ROWS=8704` (:44), `Q_ROWS=4096` (:45), `KV_ROWS=256` (:46).
`layer_shape` (:583) and `layer_offset` (:108) give all 52 layers the same five weight
matrices (k = K, n = rows):

| matrix | K | rows | codes+scales B | codes only B | useful FLOP/token (2·rows·K) |
|---|---:|---:|---:|---:|---:|
| `attn_qgkv` (q\|gate\|k\|v) | 6656 | 8704 | 32,587,776 | 28,966,912 | 0.1159 GFLOP |
| `attn_output` | 4096 | 6656 | 15,335,424 | 13,631,488 | 0.0545 GFLOP |
| `ffn_gate` | 6656 | 19968 | 74,760,192 | 66,453,504 | 0.2658 GFLOP |
| `ffn_up` | 6656 | 19968 | 74,760,192 | 66,453,504 | 0.2658 GFLOP |
| `ffn_down` | 19968 | 6656 | 74,760,192 | 66,453,504 | 0.2658 GFLOP |
| **per layer** | | | **272,203,776** | **241,958,912** | **0.9678 GFLOP** |
| **52 layers** | | | **14,154,596,352 (14.15 GB)** | **12.58 GB** | **50.33 GFLOP** |
| head `output` | 6656 | 202112 | 756,707,328 | 672,628,864 | 2.690 GFLOP |

Bytes follow from the pack format (`docs/PACK-FORMAT.md`: 4-bit codes + one UE4M3 scale per
16 values = 9/16 B per weight):

```
bytes(rows, k) = rows*k/2 (codes) + rows*k/16 (scales) = rows*k*9/16
bytes/layer    = 272,203,776 B = 272.20 MB
bytes/verify   = 52 * 272,203,776 + 756,707,328 = 14,911,303,680 B = 14.91 GB
```

**Correction to the brief:** "≈12.2 GB" is not the current geometry. Codes alone are 12.58 GB;
codes+scales are 14.15 GB; with the head 14.91 GB per verify. The 18.0 GB figure in
`PERFORMANCE.md` §8.77/§9 predates the 52-layer Glimmer base (it counted 68 loop-model layer
calls). The 52-layer base is what `deploy/env.production` serves (`BLOOD_LOOP=off`,
`deploy/env.production:27`).

## 2. What actually launches

Every path issues **5 weight GEMMs per layer** for `attn_qgkv`, `attn_output`, `ffn_gate`,
`ffn_up`, `ffn_down`. `BLOOD_LOOP=off` runs all 52 layers once, so **260 layer launches**
plus **1 head launch** = **261 weight launches per weight pass**.

### 2.1 Eight-row verify (`forward_prefill`, W=8) → `gemm_nvfp4_tma`

Call chain: `forward_prefill` ([`glimmer_resident.blood:2922`](../prototype/glimmer_resident.blood))
→ `layer_res8` (:2654, five calls at :2723, :2819, :2836, :2840, :2856) → `dev_matvec_into8`
(:2616) → `cuda.Gpu.gemm_nvfp4_tma` (:2642) → `bi_gemm_nvfp4_tma`
([`shim.c:14766`](../prototype/vendor/cuda/shim.c)), kernel `gemm_nvfp4_tma`
(`BI_TMA_SRC`, :7365). Head: `dev_matvec_into8` at :3217-3242 (the 17th tma call per verify).

Kernel geometry: **64 weight rows/block × 1024 threads** (32 warps: 8 n-tiles × 4 k-halves),
chunk = 256 k (16 scale groups), grid = `(rows+63)/64` ([`shim.c:14881`](../prototype/vendor/cuda/shim.c)),
1 block/SM, 43,552 B static smem, 56 regs (trace). Per chunk a block stages one 64×128 B codes
tile by `cp.async.bulk.tensor.2d` and an 8,704 B interleaved x chunk by a 1-D bulk copy; scales
are raw per-thread LDG; 16.9 KB TMA bytes/chunk, 9.2 KB of them useful weights.

| launch (per layer) | rows × k | grid × block | nchunk | waves (170 slots) | fill | weight B | useful GFLOP (8 tok) |
|---|---|---:|---:|---:|---:|---:|---:|
| `attn_qgkv` | 8704 × 6656 | 136 × 1024 | 26 | 1 | 80 % | 32.59 MB | 0.927 |
| `attn_output` | 6656 × 4096 | 104 × 1024 | 16 | 1 | 61 % | 15.34 MB | 0.436 |
| `ffn_gate` | 19968 × 6656 | 312 × 1024 | 26 | 2 | 92 % | 74.76 MB | 2.126 |
| `ffn_up` | 19968 × 6656 | 312 × 1024 | 26 | 2 | 92 % | 74.76 MB | 2.126 |
| `ffn_down` | 6656 × 19968 | 104 × 1024 | 78 | 1 | 61 % | 74.76 MB | 2.126 |
| head | 202112 × 6656 | 3158 × 1024 | 26 | 19 | 98 % | 756.7 MB | 21.52 |

Waves are per launch and serialized on one stream: **7 waves/layer** (1+1+2+2+1) against
`sum(blocks·nchunk)/170 = 173.7` ideal wave-chunks and `26+16+52+52+78 = 224` actual
wave-chunks → **29 % time lost to wave quantization** (if per-wave-chunk time is constant).
Model times, calibrated so the 52-layer total + head reproduces the trace's 16.23 ms
(1.337 µs per wave-chunk): qgkv 34.8 µs (937 GB/s), attn_output 21.4 µs (717 GB/s),
gate 69.5 µs (1,076 GB/s), up 69.5 µs, down 104.3 µs (717 GB/s), head 660 µs (1,146 GB/s).
The calibration reproduces the standalone 8.45 kernel's 128-block shape within ~10 %
(model 235 µs vs measured 256 µs at 128/170 fill), so treat these as ±10 %.

Per-verify tma total from the trace: 261 calls × 62.2 µs = **16.23 ms** → 14.91 GB /
16.23 ms = **919 GB/s**; layer-only (subtract the ~0.66 ms head) 14.15 GB / 15.57 ms =
**909 GB/s**. Note the standalone benchmark of the same kernel is **814 GB/s**
(`PERFORMANCE.md` §8.45, 256.0 µs on an 8192×44928 8-position shape; §8.31 754 GB/s before
the scale/barrier work). The engine's mix is slightly faster only because the 312-block ffn
shapes have better fill than the benchmark shape.

### 2.2 Eager decode step (4 lanes) → `gemm_nvfp4_w4a16`

Call chain: `forward_looped_res4` ([`glimmer_resident.blood:1654`](../prototype/glimmer_resident.blood))
→ `layer_res4` (:1270, five calls at :1320, :1365, :1380, :1383, :1399) → `dev_matvec_into4`
(:173) → `cuda.Gpu.gemm_nvfp4_w4a16` (:191) → `bi_gemm_nvfp4_w4a16`
([`shim.c:15366`](../prototype/vendor/cuda/shim.c)), kernel `gemm_nvfp4_w4a16`
(`BI_W4A16_SRC`, :7700). Head: `dev_matvec_into4` at :1894/:1991.

Kernel: **64 weight rows/block × 128 threads** (4 warps of 16 weight rows = A; the 4 token
lanes are the N=8 columns, 4 pad), CH=256 k, 4-stage cp.async ring, 42.0 KB smem, ~59 regs.
Grid = `tiles × ks`, `ks` chosen by `bi_w4_pick_ks` ([`shim.c:15341`](../prototype/vendor/cuda/shim.c))
against 340 slots (170 SMs × 2 blocks/SM, smem-limited):

| launch (per layer) | rows × k | tiles | ks | grid × block | chunks/slice | waves (340 slots) | fill | weight B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `attn_qgkv` | 8704 × 6656 | 136 | 2 | 272 × 128 | 13 | 1 | 80 % | 32.59 MB |
| `attn_output` | 6656 × 4096 | 104 | 3 | 312 × 128 | 6 | 1 | 92 % | 15.34 MB |
| `ffn_gate` | 19968 × 6656 | 312 | 1 | 312 × 128 | 26 | 1 | 92 % | 74.76 MB |
| `ffn_up` | 19968 × 6656 | 312 | 1 | 312 × 128 | 26 | 1 | 92 % | 74.76 MB |
| `ffn_down` | 6656 × 19968 | 104 | 3 | 312 × 128 | 26 | 1 | 92 % | 74.76 MB |
| head | 202112 × 6656 | 3158 | 2 | 6316 × 128 | 13 | 19 | 98 % | 756.7 MB |

Per layer 1520 blocks, 5 waves; actual wave-chunks 97 vs 87.5 ideal → only **11 %** wave
loss, because split-K raises the small shapes to 272/312 blocks. This is the structural
difference from the TMA path. Measured rates: standalone **1,434 GB/s** on the ffn gate and
five-shape total **202.8 µs for 272 MB (1.34 TB/s)** (`PERFORMANCE.md` §8.80–8.82); in the
trace the 261 calls per step average 48.4 µs → 12.63 ms/step incl. head → layer weight pass
~12.1 ms = **1.17 TB/s**; whole step 14.91 GB / 17.0 ms = 877 GB/s.

### 2.3 Sixteen-row verify (`forward_prefill64`, W=16) → `gemm_nvfp4_p64`

`glimmer_prefill64.blood`: `dev_matvec_into64` (:336-361) picks `gemm_nvfp4_p64` (:359)
when `rows ≤ 64`; `a4` (W4A4) only when `rows > 64` (:417-420, :742-744). Kernel
`gemm_nvfp4_p64` (`BI_P64_SRC`, :8400; launcher :15038; ks picker :15014): **128 weight
rows/block × 512 threads** (16 warps), 64 tokens per block as 2 halves × 4 N-tiles of 8,
chunk = 128 k, 4-stage ring, **92,160 B dynamic smem**, ~98 regs → **1 block/SM (170 slots)**,
16 warps/SM (33 % occupancy).

| launch (per layer) | rows × k | tiles | ks | grid × block | chunks/slice | waves | weight B |
|---|---|---:|---:|---:|---:|---:|---:|
| `attn_qgkv` | 8704 × 6656 | 68 | 2 | 136 × 512 | 26 | 1 | 32.59 MB |
| `attn_output` | 6656 × 4096 | 52 | 3 | 156 × 512 | 11 | 1 | 15.34 MB |
| `ffn_gate` | 19968 × 6656 | 156 | 1 | 156 × 512 | 52 | 1 | 74.76 MB |
| `ffn_up` | 19968 × 6656 | 156 | 1 | 156 × 512 | 52 | 1 | 74.76 MB |
| `ffn_down` | 6656 × 19968 | 52 | 3 | 156 × 512 | 52 | 1 | 74.76 MB |
| head | 202112 × 6656 | 1579 | 1 | 1579 × 512 | 52 | 10 | 756.7 MB |

Wave-chunks 193 vs 173.7 ideal → 11 % loss (split-K already handles fill). At 16 tokens,
warps `wc=1` (8 of 16) cover tokens 32–63 (all dead) and the live warps use 2 of 4 N-tiles:
**only 25 % of the issued MMA work is useful**. Measured: 24.00 ms for the 260 layer launches
(`DECODE-BREAKDOWN.md` §3) → 14.15 GB / 24.0 ms = **590 GB/s (33 %)**; whole chunk 31.4 ms.
Issued MMA ≈ 4 × 848 GFLOP = **3.39 TFLOP in 24 ms ≈ 141 TFLOP/s (~67 % of the f16 tensor
peak)** → the W=16 path is **MMA-issue-bound**, not HBM-bound. That is the real reason W=16 is
31.4 ms while W=8 is 21.5 ms.

`gemm_nvfp4_a4` (grid 1404×256, 396 calls @231.5 µs in the trace) is the **prefill** wide-chunk
path (W4A4, tokens > 64), not part of either decode weight pass. Its 12.6 % trace share is
prompt prefill in that window.

### 2.4 Trace reconciliation

`DECODE-BREAKDOWN.md` §10 reports 4,437 calls each of `gemm_nvfp4_tma` and
`gemm_nvfp4_w4a16`. That is **not "104 per verify"**: with 5 projections × 52 layers + 1 head
= 261 calls per weight pass, 4,437 = **17 verify chunks × 261** and **17 decode steps × 261**
(48 generated tokens at ~1.9 accepted/verify → ~17 cycles). The trace's 62.2 µs tma average
already includes 17 head calls (~0.66 ms each verify). The two equal counts are the expected
signature of one verify + one step per speculative cycle, with all prompt prefill on the
p64/a4 path.

## 3. Roofline and the bandwidth gap

```
useful FLOPs (m rows)  = 2 * m * rows * k
useful AI              = 2m / (9/16) = 3.556 * m            FLOP/B
TMA issued AI          = 4 * 3.556 * 8 = 113.8  FLOP/B      (2x dead M rows, 2x hi/lo split)
w4a16 issued AI        = 2 * 3.556 * 4 =  28.4  FLOP/B      (M=16 weight rows live, 4 of 8 N cols)
w8a16 issued AI        =     3.556 * 8 =  28.4  FLOP/B      (all 8 N cols live, no hi/lo)
p64 @16 tok issued AI  = 4 * 3.556 * 16 = 227.6 FLOP/B      (2 of 4 N-tiles live in half the warps)
```

With 1.79 TB/s HBM and ~209 TFLOP/s dense f16-with-f32-accumulate tensor peak on the 5090,
the ridge point is ~117 FLOP/B. The TMA kernel's **issued AI (113.8) sits on the ridge**:
at 919 GB/s it must also sustain 105 TFLOP/s of MMA, ~50 % of peak; the standalone cost map
(`PERFORMANCE.md` §8.46) splits 256 µs into 147.5 µs stream+gate+scales, 55.3 µs mma+mul
(21.6 %), 53.2 µs shared loads (20.8 %). So the 8-row kernel is **co-limited by memory and
MMA/issue**, not memory-bound. The copy stream alone runs at 1.40 TB/s (§8.46 floor probe
227.3 µs / 917 GB/s racy, §8.44 270.3 µs / 771 GB/s, §8.45 256 µs / 814 GB/s).

Effective GB/s summary:

| quantity | bytes | time | GB/s | % of 1.79 TB/s |
|---|---:|---:|---:|---:|
| 8-row layer weight pass (trace, 260 tma) | 14.15 GB | ~15.6 ms | ~909 | 51 % |
| 8-row head launch (model) | 0.757 GB | ~0.66 ms | ~1,146 | 64 % |
| 8-row whole verify chunk (14.91 GB / 21.5 ms) | 14.91 GB | 21.5 ms | 694 | 39 % |
| 16-row layer weight pass (260 p64) | 14.15 GB | 24.0 ms | 590 | 33 % |
| 16-row whole verify chunk (14.91 / 31.4) | 14.91 GB | 31.4 ms | 475 | 27 % |
| 4-lane step weight pass (in trace) | 14.15 GB | ~12.1 ms | ~1,170 | 65 % |
| 4-lane step weight pass (standalone 8.82) | 272 MB/layer | 202.8 µs | 1,342 | 75 % |
| 4-lane whole step (14.91 / 17.0) | 14.91 GB | 17.0 ms | 877 | 49 % |
| writeback copy-stream floor of the tma kernel (§8.46) | 207 MB | 147.5 µs | 1,400 | 78 % |

The 570 GB/s in the brief is 12.2 GB / 21.5 ms. With the real 14.91 GB the whole-chunk figure
is 694 GB/s, and the weight pass alone is ~909 GB/s. The interesting gap is therefore **not**
"the kernel reads at 32 % of HBM" but: (i) the TMA kernel is at ~51 % of HBM and ~50 % of
tensor peak simultaneously because of 4× issued-AI inflation and 29 % wave loss; (ii) ~5.3 ms
of the 21.5 ms chunk is non-GEMM (elem 3.3, attn 1.3, kv 0.36, head epilogue/copies).

## 4. Root causes, ranked

| # | cause | evidence | quantified loss | fix |
|---|---|---|---|---|
| 1 | **TMA launcher has no split-K; 7 waves/layer vs 5.69 ideal.** 104-block shapes run one 61 %-full wave; 312-block shapes run two 92 % waves. | `shim.c:14881` (grid `(rows+63)/64`, no ks), picks 136/104/312/104; contrast `bi_w4_pick_ks` (`shim.c:15341`, 340 slots) and `bi_p64_pick_ks` (`:15014`, 170 slots) | 224 vs 173.7 wave-chunks = **+29 % (~3.5–4.7 ms of 16.2 ms)** | split-K on tma (partials + tickets, 170 slots, `ks` to fill waves), or one persistent work-queue launch per layer |
| 2 | **MMA issue inflation 4×:** M=16 has only 8 live token rows; hi/lo f16 split doubles K work; E2M1/E4M3 LUT decode + HMUL2 on the same issue path. | kernel mma asm `shim.c:7520-7524`; 8.46 cost map 55.3 µs mma+mul vs 147.5 µs stream; issued 1.70 TFLOP / 16.23 ms = **105 TFLOP/s ≈ 50 % of peak**; issued AI 113.8 ≈ ridge 117 | caps the kernel at ~1.4 TB/s even with an infinite stream (§8.46 floor 147.5 µs = 1.40 TB/s) | w8a16 geometry (weights as A, 8 live N cols, no hi/lo, issued AI 28.4) → 1.2 TB/s measured; longer term native FP4 m16n8k64 (W4A4) removes decode and cuts mma count ~8× |
| 3 | **Shallow TMA pipeline / low occupancy:** 1024-thread block, 1 block/SM (32 of 48 warps), 43,552 B smem, 2-slot ring, tid 0 issues the next copy only after the consumer gate → ~16.9 KB in flight/SM (~2.9 MB card-wide) and one exposure per chunk. w4a16 has a 4-stage ring × 2 blocks/SM. | `WT_COPIES`/`WT_CWAIT` in `BI_TMA_SRC` (`shim.c:7365-7555`); trace 43,552 B smem, 56 regs; w4a16 41,984 B smem, 2 blocks/SM | part of the 53.2 µs shared-load + stream stalls; standalone kernel is 814 GB/s vs 1.40 TB/s floor | 3-slot ring with dynamic smem opt-in (>48 KB), warp-specialised producer (TMA issuer warp) + consumers, 2 blocks/SM via 512-thread/32-row tiles, or TMA multicast of x |
| 4 | **x re-read and pre-split pass:** each block's chunk TMA moves 8,704 B of x vs 9,216 B of weights (≈2× the useful bytes); a separate `x_split8i` kernel runs before every GEMM with only 26/16/78 blocks (≤46 % of SMs), writing hi/lo f16 into a workspace. | `x_split8i` `shim.c:7337`; launcher `shim.c:14833-14855`; per layer x_split write+read ≈ 257 MB L2 traffic, 260 extra launches/verify | ~0.4–0.8 ms + 260 launch gaps | w8a16 path removes x_split entirely and stages f16 x directly; or pre-split x once per layer (shared by gate/up) and keep x in f16 |
| 5 | **Scales through raw per-thread LDG, 1 B/16 weights; epilogue partial-sum + 261 separate launches.** | `WT_SLOAD4`/`WT_SCALE` macros; 11.1 % of weight bytes are scales | ≤0.9 ms if scales were free; launch tails ~3–5 µs × 260 | keep (scales are only 1/9 of bytes); fold scale loads into TMA box or pre-swizzle; fewer launches (below) |
| 6 | **Elem is 3.3 ms / 366 launches per verify**, not fused with the weight epilogue. | `DECODE-BREAKDOWN.md` §3; `layer_res8` per-position norms/qk/gate/add/silu/copies | up to ~1–1.5 ms realistically removable | fuse silu(gate)*up epilogue into gate/up, fuse norm+residual add; consumes elem budget only |

Note: W=16's 590 GB/s is a different bottleneck — 25 % useful MMA work (dead token tiles) at
1 block/SM — so the W=8 and W=16 fixes are **not the same kernel change**. W=8 is the
production config (`BLOOD_SPEC_W=8`, `DECODE-BREAKDOWN.md` §8).

## 5. What `sm_120a` actually supports (static compile checks)

Toolchain: CUDA 12.9 (V12.9.86), PTX ISA 8.7, `ptxas -arch=sm_120a` (no GPU execution).

| instruction / family | `sm_120a` | check |
|---|---|---|
| `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` | **yes** | ptxas rc=0; already used by `gemm_nvfp4_a4` (`shim.c:10790`, asm ~:11090-11120) |
| same, `scale_vec::2X.m16n8k32` or `scale_vec::1X.m16n8k64` | no (ptxas rejects) | rc≠0 |
| `mma.sync.aligned.m16n8k64...e2m1` **without** `kind::mxf4nvf4.block_scale` | no ("Incorrect instruction type for shape .m16n8k64") | rc≠0 |
| `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | yes | used by tma (`shim.c:7520`), w4a16 (:7884), w8a16 (:8303), p64 (:8721) |
| `wgmma.mma_async` | **no** — sm_90a-only (Hopper). Not present on sm_120a | final wgmma probe failed `ptxas`; PTX ISA restricts it to `sm_90a` |
| `tcgen05.alloc` / `tcgen05.mma` | **no** — ptxas: "Instruction 'tcgen05.alloc' not supported on .target 'sm_120a'" | rc≠0 (sm_100a/sm_103a only) |
| `cp.async.bulk.tensor` / mbarrier | yes | used by tma (`shim.c:7440-7460`) |

Consequences: the only hardware-native FP4 MMA on this part is the **block-scaled
e2m1×e2m1** kind at `m16n8k64` (needs FP4 activations too → W4A4, as the prefill a4 path
does). There is no FP4-weight × f16-activation MMA; the W4A16 decode kernels must keep
decoding weights in registers and feeding `m16n8k16 f16`. The "m=8-specialised GEMV using
m16n8k64 e2m1 with 8-row padding" idea is therefore **not** available *unless* the activations
are also e2m1 (changing numerics); the practical m=8-specialised geometry is the w8a16 one
(weights as A with all 16 M rows live, 8 token columns as N=8 fully live).

## 6. Options ranked by expected gain × risk

| rank | change | why it helps | where | expected saving | risk |
|---|---|---|---|---|---|
| 1 | **Route `dev_matvec_into8` to `gemm_nvfp4_w8a16`** (8 x/y pointers, weights as A, all 8 N columns live, auto split-K, no x_split, no hi/lo) | removes 2× dead N columns, 2× hi/lo, the x pre-split pass, and uses the split-K fill the w4a16 path already has. Measured cold: 1,092 / 1,041 / 1,256 / 1,258 / 1,179 GB/s on the five shapes (`PERFORMANCE.md` §9.9) → ~227 µs/layer = 11.8 ms for 14.15 GB + ~0.63 ms head | `glimmer_resident.blood:2616-2652` (one call), `shim.c:15487+` launcher already exists, FFI `prototype/vendor/cuda/cuda.blood:360` | **~3.8 ms** weight pass (16.2 → ~12.4 ms); ~4.2–4.5 ms incl. 260 fewer launches → chunk 21.5 → **~17.5 ms** (+~4 tok/s at a=1.9) | **low–medium**: single-f16 activation rounding replaces hi/lo (parity 6.87e-5 / 8 of 8 lanes in zz_s18; prefill parity gates must be re-run); no new kernel |
| 2 | **Split-K and/or a persistent per-layer tile queue on the TMA path** (if hi/lo accuracy must stay) | fills the 61 %/80 % waves; ideal wave-chunks 173.7 vs 224 → up to 29 %; split-K only gets part of it (epilogue + partial traffic), a persistent queue across the five projections could approach the 5.69-wave ideal | `bi_gemm_nvfp4_tma` `shim.c:14766` (add ks/partial/tickets like `bi_w4_pick_ks` with 170 slots; or a descriptor-driven kernel taking all 5 shapes) | **~2–3 ms** (up to 4.7 ms theoretical) | medium: more launches/partials; atomic ticket epilogue must be deterministic; parity unchanged arithmetic if ks=1 path is preserved |
| 3 | **16-token-specialised p64** (NT=2 instead of 4, 64-row blocks, 256 threads, ≤48 KB smem → 2 blocks/SM) | removes the 75 % dead-token MMA issue on the W=16 path and doubles occupancy; issued AI would drop from 227.6 to ~57 FLOP/B | `BI_P64_SRC` `shim.c:8400-8863`; `bi_p64_pick_ks` `:15014`; call `glimmer_prefill64.blood:359` | W=16 weight pass 24 → **~13–15 ms**; chunk 31.4 → **~21 ms** | medium–high: only matters if W=16 is revisited; new kernel + parity gates |
| 4 | **Native FP4 W4A4 decode kernel for 8 rows** (reuse `gemm_nvfp4_a4` geometry, `a4_quantize_rows` per projection + a 16-token-tile m16n8k64 variant) | removes the E2M1/E4M3 decode issue entirely and cuts mma count ~8×; issued AI = 28.4 FLOP/B, fully memory-bound → toward 1.4–1.6 TB/s (16.2 → ~9–10 ms) | `BI_A4_SRC` `shim.c:10790-11278`, launcher `:15218`; needs a small-token tile (64-token tile wastes 7/8 at 8 rows) | **~5–6 ms** on the weight pass | **high**: FP4 activation quantization changes logits (new quality gate, W4A4 ≠ W4A16); quantizer launch per projection |
| 5 | **Fuse norm/silu into GEMM epilogues** (gate+up → silu(gate)*up; output → norm+add) | elem is 3.3 ms / 366 launches per verify; 2–3 of the 7 per-layer elem kernels are adjacent to weight outputs | `layer_res8` :2723-2860; tma/w4a16 epilogues | **~1–1.5 ms** (bounded by 3.3 ms) | medium: epilogue changes, more register/smem pressure; parity gates |
| 6 | **3-slot TMA ring / warp-specialised producer / 2 blocks per SM** | raises in-flight bytes and overlaps stream with decode; §8.46 floor is 1.40 TB/s vs current 0.81–0.92 | `BI_TMA_SRC` `shim.c:7365-7555`; needs dynamic smem opt-in (>48 KB) | ~1–2 ms if TMA path is kept | medium: smem/reg pressure, barrier correctness (Lachesis/verify-sync gate) |
| 7 | **TMA multicast of x / keep x in f16 without hi/lo** | x is ~half the TMA stream (8,704 B vs 9,216 B/chunk); multicast only helps if >1 block/SM share x | `BI_TMA_SRC`; `x_split8i` | ≤1 ms | low gain unless the kernel keeps 8-row hi/lo |
| 8 | **Reduce scale traffic** | only 11 % of bytes; scales are already 1 B/16 | pack + kernel | ≤0.9 ms hard ceiling | not worth a kernel change |

Recommendation: do **#1 first** (single call-site change, kernel already gated at
1,092–1,258 GB/s, removes x_split), then **#2** only if hi/lo parity requires staying on TMA,
then **#5** if a second weight-pass win is needed. #3/#4 are separate bets.

## 7. Experiments for the next GPU window

CPU-only pre-work (all green): `blood check`, `blood build`, NVRTC/ptxas at `sm_120a` (0
spills), and the existing CPU gates. Existing microbenches in `prototype/`:

| bench | what it measures | current recorded result |
|---|---|---|
| `zz_s18_w8a16.blood` | `gemm_nvfp4_w8a16` parity + cold rate on the five layer shapes, auto and forced ks=3 | parity 6.87e-5, 8/8 lanes; **1,092 / 1,041 / 1,256 / 1,258 / 1,179 GB/s**; 98 regs, 46,084 B smem (P4 gate PASS) |
| `zz_s8a_w4a16.blood` | `gemm_nvfp4_w4a16` parity + cold 5-shape rate + split-K sweep | ffn gate 1,434 GB/s; 5-shape 202.8 µs / 272 MB; parity 6.87e-5 (8.82) |
| `zz_s17_p64_splitk.blood` | p64 split-K correctness/rate at small token counts | split-K protocol gate (8.86d) |
| `zz_s7t_chunk64_gemm.blood`, `zz_s7x_chunk64_vs_chunk8.blood`, `zz_s20_prefill64_a4.blood` | chunk-64 GEMM shapes and the a4 path | p64 v3 119.7 µs at 64 tokens on the 74.76 MB ffn shape (624 GB/s) (8.86d) |
| `zz_s19_w4a4.blood` | a4 quantizer + `gemm_nvfp4_a4` parity/rate | P3 gate (W4A4 prefill) |
| `zz_s34_spec.blood` | spec counters / gate helper (`spec_gate_allows`, `spec_fold_pays`) | pure-CPU gate in CI |

Proposed order (one window):

1. **Baseline** (15 min): run `zz_s18_w8a16` (all 5 shapes, auto ks) and `zz_s8a_w4a16`
   (auto ks) on the serving host's 5090, cold; record µs and GB/s per shape. Confirm
   1.09–1.26 TB/s and 1.34 TB/s respectively; confirm the p64 16-token rate with
   `zz_s17_p64_splitk` if not already in the log.
2. **A/B #1 — w8a16 for the 8-row verify** behind a toggle (env in `forward_prefill` /
   `dev_matvec_into8`, default off): run s6 prefill parity, s2/s7j/s8 prefix, resident 7/7,
   serve4 20/20, s34 spec. Then W=8 decode of the standard probe (`spec_458`, `spec_natural_1k`,
   `spec_2158`): record `verify chunk` ms, acceptance, tok/s. Predicted: weight-pass
   ~12.4 ms, chunk **~17.5 ms** (from 21.5), single-lane ~80 tok/s (from ~72) at a=1.91.
   **Decision rule:** keep if parity passes (existing bounds) and verify chunk ≤ 19.0 ms
   (≥10 % gain) with acceptance within ±2 % of baseline; if parity fails but timing wins,
   park behind the toggle and try the same geometry with hi/lo in a second step;
   revert if <3 % gain or acceptance drops.
3. **#2 — TMA split-K microbench**: a standalone probe with the tma kernel's shape table and
   `ks` sweep (candidate ks {1,2,3,5,8,10}, 170 slots). Predicted 5-shape total from
   ~16.2 ms to **~12–13.5 ms** (ideal 173.7/224 = −22 %, minus epilogue), per-shape fills
   qgkv ks=5 (680 blocks = 4 waves), attn_output ks=8 (832 = 5 waves, 98 %),
   down ks=8, gate/up ks=1. **Decision rule:** abandon if the best ks saves <10 % on the
   five-shape total (then #1 dominates); adopt if ≥15 % and parity is bit-identical.
4. **#3 — p64 16-token tile** (only if W=16 is still in scope): build an NT=2 variant; measure
   the five shapes at 16 tokens; target 590 → ≥1.1 TB/s, chunk 31.4 → ~21 ms.
   Decision: adopt if the W=16 verify is within 10 % of the new W=8 chunk (W=16 needs
   acceptance gain > V/S ≈ 1.2/1.6 to pay for the extra latency).
5. **#5 — epilogue fusion probe** (norms/silu): only after #1/#2; measure `dot`/`elem`
   phases with `BLOOD_PREFILL_TIMING`; target ≥1 ms. Decision: keep if elem phase drops
   ≥30 % with parity unchanged.
6. **Native FP4 W4A4 (#4)**: only after a quality budget exists; benchmark `zz_s19_w4a4`
   plus a small-token tile, and gate logit parity strictly (W4A4 changes arithmetic).

What *not* to try: `wgmma`/`tcgen05` (not on sm_120a), unscaled `m16n8k64` e2m1 (not in
PTX), and "m=8 padding into m16n8k64 native FP4" (requires FP4 activations). Tensor-core
"m=8 GEMV" means switching the matrix orientation to weights-as-M (w8a16), not a new MMA.

## 8. Open items / unknowns

- Per-shape tma microbench times for the five shapes are **model** (calibrated to the
  16.23 ms trace and the 8.45 128-block datapoint), not measured per shape. The window
  should record them directly.
- `gemm_nvfp4_w8a16` has only been cold-gated on single shapes (`zz_s18`); its rate at the
  full 52-layer + head mix and its parity through `forward_prefill` (8-position hi/lo
  numerics) are untested. This is the main risk of #1.
- The 5-shape `w4a16` standalone total (202.8 µs) and the in-trace 12.1 ms/step imply
  slightly different rates (1.34 vs 1.17 TB/s); the difference may be L2 state, split-K
  epilogue serialization in the graph, or the trace's 261-call set including the head.
  Worth one clean standalone run with the head shape included.
- Whether the CUTLASS-style block-scaled `m16n8k64` W4A4 path could meet the decode quality
  bar is unknown; the prefill a4 gates only cover prefill parity.
- All numbers here are single-lane/sequential and from one 5090; 4-lane aggregate and
  production-load behaviour are out of scope (see `DECODE-BREAKDOWN.md` §8–9 for those
  trade-offs).

## 9. Plan A result: swizzled W8A16 verify kernel (2027-01-01, #135)

The study's top experiment (a), routing the 8-position verify through
`gemm_nvfp4_w8a16`, shipped behind `BLOOD_VERIFY_W8A16` (PRs #115/#117; 1.09-1.26 TB/s
per shape). A follow-up GPU window (2027-01-01) asked why those rates sat at ~70 % of
the card and found the staging layouts in that kernel: the 128 B `scode` row and the
512 B `sxf` token row are both multiples of the 32-bank width, so a warp's eight `g4`
rows hit the same banks on every code piece and every group read.

`BLOOD_W8A16_SWZ=on` (default off) selects `gemm_nvfp4_w8a16_swz`, which XOR-swizzles
each 16-byte code piece by `(row & 7)` and pads the `sxf` row 256 -> 264 halves (528 B,
a four-bank shift). The arithmetic and K order are unchanged. Gate `zz_s18_w8a16`
(window 2027-01-01 20:12, PASS): parity unchanged (6.866455e-5, 8/8; split-K 7.82e-5,
8/8); exact in-process output comparison across the five layer shapes, auto and forced
`ks=1,3`: 10/10 bitwise identical to the default kernel; cold rates rose to
1,421,123 / 1,451,531 / 1,539,559 / 1,538,608 / 1,494,763 MB/s (ffn gate 1.26 -> 1.54
TB/s, 69.66 % -> 86.01 % of the 1.79 TB/s claim); 132 regs / 46,340 B smem, 0 spills.
Served ABBA A/B (off/on/on/off with per-process warmup, 1k/4k natural prompts, greedy):
at matched verify counts the per-verify time fell from 34.40 to 32.21 ms (29 verifies,
1k s0), 33.89 to 31.89 ms (34 verifies, 1k s1), and 51.03 to 49.07 ms (30 verifies, 4k
s1), consistent with the kernel's ~2.3 ms saving per verify at the ffn gate. Details
and the ptxas scheduling note are in `PERFORMANCE.md` §9.10.

Credit: basalt `window_gemm.cuh` `swz` (MIT); our own bank-conflict diagnosis and `sxf`
padding, extending the p64 v3 row-padding analysis.
