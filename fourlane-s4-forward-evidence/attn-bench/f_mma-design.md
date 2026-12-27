# f_mma: tensor-core prefill attention — design decided from the study + toolchain facts

Target: replace the scalar fused walk (2949 us, instruction-issue-bound at 57 inst/item) with
mma.sync s8 tiles per DESIGN-STUDY.md item 1. Predicted 0.25-0.5 ms/call, then memory-bound.

## Toolchain facts (verified on the host this session)

- NVRTC (12.9, loaded via ldconfig -> /usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12)
  compiles `#include <mma.h>` + wmma bf16 code for sm_120 IF given the option
  `-I/usr/local/cuda-12.9/targets/x86_64-linux/include`. NOTE: `--include-paths=` is REJECTED by
  this nvrtc ("unrecognized option"); `-I` works. The engine's shim adds options at
  `nv_compile(prog, 2, opts)` in bi_kernels_init — the port must add the -I with the same
  dlopen-style fallback care the shim uses elsewhere (try, and fall back to no -I).
- wmma `mma_sync(fc, fa, fb)` needs the 4-arg form `mma_sync(fc, fa, fb, fc)` in this header.
- wmma is the easy API but has no int8 path; raw `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
  (inline asm in the kernel source, NO header needed) is the chosen primitive — no -I dependency at
  all if we use raw PTX asm from the start. DECISION: raw asm, no mma.h, so the engine shim needs
  no include-path change.

## Why s8 (int8-Q) over bf16-K, decided from the staging arithmetic

- bf16-K requires converting every staged K/V element to bf16: ~1.5 inst/element x 394K
  elements/block x 2720 blocks = 1.07G conversions/call = ~1.1 ms of pure conversion — as expensive
  as the whole target. s8 needs NO conversion: K/V are already int8; only Q is quantized once
  (128 rows x 128 dims, trivial) and P is quantized per tile (see below).
- s8 mma shape: m16n8k32 s8xs8->s32. Fragment layouts (PTX ISA):
  A (16x32 s8, 4 b32 regs): a0 = row l/4, cols 4*(l%4)..+3; a1 = row l/4+8, same cols;
  a2 = row l/4, cols +16; a3 = row l/4+8, cols +16.
  B (32x8 s8, 2 b32 regs): b0 = rows 4*(l%4)..+3, col l/4; b1 = rows +16, col l/4.
  C/D (16x8 s32, 4 regs): c0 = row l/4, col 2*(l%4); c1 = col+1; c2 = row+8 col 2*(l%4); c3 = +1.
  First version loads fragments manually from smem (index math, no ldmatrix); ldmatrix.x4 later.

## Numerics design (this IS probe 0 for the s8 path)

- Q per query head: q_i = round(q_fp32 / qscale_head), qscale_head = absmax/127 (host or kernel
  epilogue of the q projection). True score = s32_dot x qscale_head x kscale[pos].
- exp on fp32 scores after un-scaling; running max per row (16 rows/warp, row data spread over
  lanes l/4 fixed: row max via 4-lane shfl tree or recompute per lane-pair — decide in build).
- P = exp(s - m) in (0,1]: quantize to int8 with FIXED scale 127 (no per-row max needed since
  P <= 1 by construction). Pq = (int8)(P x 127). P.V in s8 mma: acc_true = s32 x vscale / 127
  (fold /127 into the row's epilogue scale).
- l (denominator) computed in fp32 from the un-quantised P (cheap: 8 adds per lane per tile).
- Error budget: Q int8 (~0.4%) + P int8 (~0.4%) on top of existing KV int8 — same order as the
  KV quantization the gates already tolerate; if the 0.15/argmax gates fail, fallback is bf16
  mma with the 1.1 ms conversion tax (still 2.5x over shipped).

## Kernel structure (block = (b, grp, kvh), 512 threads = 16 warps)

- M-packing: 128 rows = 8 batch positions x 16 q-heads of this kvh; warp w owns rows [16w, 16w+16)
  = one batch position's 16 q-heads (so row = qh_local, and warp's A tile = Q[pos_w] x 128 dims).
- smem: Q tile 16KB (int8, staged+quantised once at start), K/V tile double-buffered int8:
  2 x (32 positions x 256 B) = 16 KB, scales 2 x 32 x 2 floats.
- K-step = 32 positions (m-update once per step): per warp per step:
  - QK^T: 4 k-chunks (128 dims / 32) x 4 n-tiles (32 pos / 8) = 16 mma -> S frags (16x8 s32) x4
  - un-scale (per-element fp32 mul), tile-max, one D rescale per step (D = 16x128 in 16 frags,
    64 s32/lane... D regs: 128 dims / 8 = 16 D-frags x 4 regs = 64 regs/lane)
  - exp, P quant (s8 frags), l update
  - P.V: k = 32 positions / k32 = 1 chunk: A = P (16x32 s8, 4 regs), B = V (32x8), 16 n-tiles
    (128 dims / 8) = 16 mma accumulate into D.
  - Loads: A-Q frags loaded once per k-chunk (4 x 4 regs), B frags per (chunk, n-tile).
- Register budget: D 64 + S 16 + P 8 + A 16 + temps ~20 = ~120 regs -> occupancy 1 (512 threads).
  Acceptable: issue-light pipeline; staging is cooperative and coalesced; if latency shows,
  double-buffer K/V tiles (already in the smem budget) and/or 2-deep staging.
- Staging: 512 threads copy 32 pos x 256 B int8 straight (uint4), plus per-pos scales; ~100
  inst/thread/block — cheap (no conversion, the s8 decision's whole point).
- Tail: group range not a multiple of 32 -> pad the last tile with the first live position and
  mask P to 0 for dead positions (same trick as the shipped kernel's `live`).
- Epilogue: D (s32) x row scale (qscale x vscale x (1/127) x rescale const) -> fp32, divide by l,
  store partial in the existing [b][qh][grp][130] layout with m/l written per row — same partial
  format, so kv_attn_combine is UNCHANGED. Per-row m/l/dims stored by the 32 lanes that hold the
  row's elements (write layout mapping: row r's 128 dims = 16 D-frags; lane (l/4, l%4) holds
  dims 8f+2t, 8f+2t+1 for f = frag index... write carefully in the build).
- Determinism: fixed reduction orders everywhere (no atomics) — required by the repo's rules.

## Bench plan (attn_bench2, kernel name f_mma, gridZ=2 as f_v1)

1. Compile; parity: download partials after f_v1 and f_mma on the same inputs, compare
   (expect ~1e-2 relative on logits-scale values, NOT bitwise — the gates are end-to-end).
2. Time at groups {85,128,170,256,340}; expect ~250-500 us at 170.
3. Batch sweep 1/2/4/8 — must be ~linear in DRAM bytes (8x unique-position... it reads the same
   134 MB; expect nearly FLAT now, vs perfectly linear before — the study's confirming probe).
4. Only then port to shim.c: BI_KV_F_SRC gains the asm block; host/blood plumbing unchanged
   (same bi_kv_attn_batch_f entry, same partial layout); gates: zz_s6_prefill_parity (0.15/8-of-8),
   four lanes 7/7, s2, zz_s7j sweep + its parity arm vs the split kernel.
