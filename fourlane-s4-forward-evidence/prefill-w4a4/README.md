# P3 — W4A4 prefill: chunk-512/2048 block-scaled FP4 GEMM

The prefill path is the roadmap's next big lever (P3 in `PERFORMANCE.md` / the P3 study on
PR #42): move the engine from 64-position chunks to 512/2048-position chunks so the weight
pass is amortised over 8–32× more tokens, and do the GEMM with the Blackwell block-scaled FP4
tensor-core instruction (`mma.kind::mxf4nvf4`, m16n8k64, E2M1×E2M1 with UE4M3 group scales)
instead of the f16-mma W4A16 path (`gemm_nvfp4_p64`).

This directory is the first piece of that: **the per-token activation quantizer and the W4A4
GEMM kernel, with CPU-only verification and a gate** (`prototype/zz_s19_w4a4.blood`). It is
not wired into the engine yet — the wide-chunk loop (attention, KV write, elementwise) is
the next PR after the gate gives numbers.

## Roofline at 9.8b

| quantity | number |
|---|---|
| params per layer (39 windowed + 13 global, 5 GEMMs) | 483.9 M |
| weight bytes per layer (`rows*(cols/2 + cols/16)`) | 272.2 MB |
| weight bytes per 52-layer pass | 14.15 GB |
| current chunk-64 prefill (measured, 9.8b seat) | 75–83 ms / 64 positions ≈ 810 tok/s |
| chunk-64 slices (STATUS) | weights ≈ 30 ms, H32 attention ≈ 20 ms, elementwise/launch ≈ 33 ms |
| weights slice effective bandwidth at chunk 64 | 14.15 GB / 30 ms ≈ 470 GB/s |

At chunk 64 the weight pass alone is a fraction of a pass at the isolated rates (`gemm_nvfp4_p64`
reaches 1.70x/1.96x/2.54x at 16 tokens, 65–125 µs per shape): the loop is dominated by the
small token tile (each weight read serves 64 positions) and by the 68-call launch/sync
schedule. At 2048 tokens one weight pass serves 2048 positions:

| tokens | GEMM FLOPs per 52-layer chunk | at 200 TFLOPS | at 350 TFLOPS | at 600 TFLOPS |
|---|---|---|---|---|
| 64 | 3.2 TFLOP | 16 ms | 9 ms | 5 ms |
| 512 | 25.8 TFLOP | 129 ms (3,970 tok/s) | 74 ms (6,950 tok/s) | 43 ms (11,900 tok/s) |
| 2048 | 103 TFLOP | 515 ms (3,980 tok/s) | 294 ms (6,960 tok/s) | 172 ms (11,900 tok/s) |

The roadmap target for P3 is 3,000–6,000 tok/s for the GEMM slice; that needs ~200–350 TFLOPS
of effective mxf4nvf4 throughput (basalt's fp4_dense reaches ~646 TFLOPS at 4096 tokens on the
same card). Weight bytes at 2048 tokens are 14.15 GB ≈ 9 ms at 1.6 TB/s, so the kernel is
firmly compute-bound and the job is to keep the tensor cores fed (cp.async ring, 8 warps,
4 token fragments × 2 row fragments per warp per k64).

## Files

| file | purpose |
|---|---|
| `a4_kernel.cu` | `a4_quantize_rows`, `gemm_nvfp4_a4`, `a4_ref` (spliced into the shim by the generator) |
| `gen_a4.py` | idempotent splice into `prototype/vendor/cuda/{shim.c,cuda.blood,sys.blood,package.blood}` |
| `nvrtc_check.py` | CPU-only: NVRTC `sm_120a` compile, ptxas registers/spills, SASS histogram, quantizer bound and code-order convention emulation |
| `../../prototype/zz_s19_w4a4.blood` | gate: quantizer bound, parity (8 tokens + 100-token tail), rate arms vs p64 |

## Design

### `a4_quantize_rows(x, codes, scales, gs, cols, tokens)`

One block per token (256 threads). `amax` over the row by `__shfl_xor_sync` warp max then one
shared max; `g = amax / (6*448)` is the per-token scale (`gs[t]`, f32). Per 16-value group:
`sb = cvt.rn.satfinite.e4m3x2.f32(m * inv_g * (1/6))` (the basalt `fp4_dense_quant.cu:29-51`
formula), `sd = e4m3(sb)`, `inv = 1/(sd*g)`; the 16 codes are 8 bytes of
`cvt.rn.satfinite.e2m1x2.f32`, low nibble = even k, high nibble = odd k.

**Byte order.** The pack's device code plane is not plain k order: `codes_swizzle`
(`glimmer_device.blood:62`) swaps bytes inside each 8-byte (16-value) group, so device byte `j`
holds plain pair `q(j) = {0,4,1,5,2,6,3,7}`. The quantizer writes its 8 bytes per group in
that same order (`pidx = (j&1)*4 + (j>>1)`), and the GEMM fragment reads both device planes
linearly: device byte offset `o` is mma k' pair `(2o, 2o+1)` for weights and activations alike,
so the two operands share the same true k at every byte index and the ue4m3 scale is the same
for the group. The output is invariant to the k permutation within a group. (Basalt writes
plain k order into its own code plane and lets TMA descriptors handle layout; using basalt's
plain-order quantizer against this pack's swizzled weights would be wrong — the CPU emulation
shows the plain-order read against swizzled weights differs by 112% on the gate pattern.)

### `gemm_nvfp4_a4(wcodes, wscales, acodes, ascales, gs, y, rows, cols, ts, tokens)`

Grid: `row_tiles × tok_tiles` (128 rows × 64 tokens a block), 256 threads = 8 warps; each warp
computes 16 rows × 64 tokens = 4 m16n8k64 `mn` × 2 `mm`-row fragments = 8 mma per k64, 2 k64
per 128-value chunk, 16 OMMA per chunk. Shared memory 55,296 B: a 4-stage cp.async ring
(3 prefetched) of weight codes `[128][64]` swizzled `j ^ ((r>>1)&3)` (x4 16 B per thread),
weight scales `[128][8]` (8 B), activation codes `[64][64]` and scales `[64][8]`. One
`ldmatrix.x4` per fragment (`A4` 4 + `B` 1 ×2 k64 = 10 LDSM). Epilogue: per token scale
`gs[t]*ts`, row = `first + warp*16 + mn*8 + 2*(lane&3)`, tokens `t0 = tbeg + mm*16 + (lane>>2)`
and `t0+8`; guards for tail rows/tokens. `A4_SC = 8` bytes per scale row, `A4_CH = 128` k per
chunk (k64 = 2).

Shape constraint: `cols % 128 == 0` and (for 8-byte cp.async scale rows) `cols/16` must be a
multiple of 8 (`cols % 128 == 0` covers it); all layer widths are multiples of 128.

### `a4_ref`

Scalar reference, one block per token, 128 threads: decodes both device planes with
`a4_e2m1`/`a4_e4m3`, multiplies per group (`ws*as`), sums pairs in device byte order and
multiplies by `ts*gs[t]`. Independent of the mma path, used for the tail-parity arm.

## CPU-only verification (no GPU touched)

`python3 nvrtc_check.py` (from this directory):

- NVRTC `--gpu-architecture=sm_120a` compile rc=0. Note the `a` suffix: ptxas refuses
  `mma.kind::mxf4nvf4.block_scale` and `cvt.e2m1x2` under plain `sm_120`. The shim's arch
  discovery now tries `sm_120a` / `compute_120a` before the plain targets, because NVRTC under
  `sm_120` still returns PTX (the failure would only come at module load).
- ptxas: `gemm_nvfp4_a4` 118 registers, 0 spills, 1 barrier; `a4_quantize_rows` 38 registers,
  32 B smem; `a4_ref` 29 registers. SASS: 16
  `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`, 10 `LDSM`, 40 `LDGSTS`, 8
  `F2FP.SATFINITE.E2M1.F32.PACK`, 2 e4m3 conversions.
- Quantizer bound: worst |x_dec − x| ≤ 0.18·amax + 1e-6 over 40 random rows (0 violations).
  Proof: the per-group scale is `m/6` rounded to e4m3 (≤ 6.25% high), so the largest
  reconstruction half-step (`1·sd·g` between 4 and 6) is ≤ amax·(1+1/16)/6 ≈ 0.177·amax.
- Code-order convention: 12/12 rows agree between the linear device-plane product and the
  plain-order f32 reference built from the dequantized host weights.

`gcc -fsyntax-only prototype/vendor/cuda/shim.c`, `blood check`, and
`blood build blood_inference.main --release` all pass on the spliced tree (CPU only).

## Gate (`prototype/zz_s19_w4a4.blood`)

1. **Quantizer bound** — GPU quantizer output decoded on the host within `0.18*amax + 1e-6`
   of the input (count of violations must be 0).
2. **Parity** — 48 × 6656, 8 tokens: GEMM and `a4_ref` against a host f32 product of
   `pack.dequant` weights and the decoded activations; worst |d| ≤ 0.05, ≥ 7/8 argmax agree;
   plus a 100-token tail arm (tokens not a multiple of 64) device-to-device against `a4_ref`,
   worst ≤ 0.05, ≥ 95/100 argmax agree.
3. **Rate** — five layer shapes, cold, quantizer and GEMM timed separately against
   `gemm_nvfp4_p64` at 64 tokens (150,994,944 B flush, flush cost subtracted). Projection over
   52 layers and 5 shapes for tokens 64/512/2048. Claims: a4 quantize+GEMM at 64 tokens
   ≥ 1.2× faster than p64 at 64 tokens; projected 2048-token GEMM slice (quantize included)
   ≥ 3,000 tok/s.

Command (GPU window, `win_p2.sh`, BLOOD_PACK set):

```
blood test zz_s19_w4a4.blood --release --show-output
```

## Expected numbers

- parity: worst ≤ 5e-3 (f32 accumulation only; e2m1×e2m1 products and e4m3 scales are exact
  in f32, differences are summation order).
- quantize: ~2–3 µs per 64 tokens, ~15–25 µs per 512, ~60–100 µs per 2048 on the widest
  shape (two reads of x plus the code/scale writes).
- a4 GEMM at 64 tokens: ~2× p64 (a4 reads the same weight bytes once per launch with a
  64-token tile; p64 does likewise with an f16-mma path but more instruction overhead);
  at 512/2048: 150–400 TFLOPS on the ffn shapes, projected chunk slice 4,000–7,000 tok/s.

## After the gate

- Wire `a4_quantize_rows` + `gemm_nvfp4_a4` into a wide-chunk prefill loop
  (`forward_prefill_wide`, tokens = 512/2048): quantize each layer input once, run the five
  GEMM shapes, with chunk-wide attention (H32 batched over query rows) and the ring KV write
  (2048 positions = `WINDOW`, the ring wraps once per chunk by construction).
- Then compare the wide-chunk loop against the chunk-64 seat on `prefill512`/`prefill2048`
  smoke prompts before any promotion.
