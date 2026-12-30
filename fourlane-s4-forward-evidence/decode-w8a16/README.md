# P4a: the eight-lane W4A16 decode weight kernel (`gemm_nvfp4_w8a16`)

The 8-lane twin of `gemm_nvfp4_w4a16` (8.77-8.82, P0). The `mma.sync.m16n8k16`
N=8 column tile always had eight columns; w4a16 filled four of them (token
column `g4`, `g4 < 4`) and padded the other four. This kernel makes all eight
`g4 < 8` live: the token column is `g4`, and the D fragment's column pairs
`2*t4, 2*t4+1` (`t4 = 0..3`) cover tokens 0..7 in the same `d0..d3` registers,
so one weight read, one in-register E2M1/E4M3 decode and one mma order serve
eight decode lanes -- the old eight-lane path runs `gemm_nvfp4_w4a16` twice.

What changes against `w4a16_kernel.cu` (the arithmetic for a given lane is
unchanged):
* eight activation vectors `x0..x7` and eight outputs `y0..y7`;
* each warp stages two tokens' chunks into shared f16 (`sxf[2][8*256]`,
  warp w stages tokens w and w+4: two float4 pairs a chunk, one chunk ahead);
* the group loop reads `sxf[cb][g4 * CH]` with no `g4 < 4` guard;
* the epilogue selects among eight y pointers; the split-K partial is
  `[slice][lane][row]` with `pstride = rows * 8` (`pbytes = ks * rows * 32`).

## CPU gates (green)

* `nvrtc_check.py`: NVRTC sm_120 rc=0; ptxas: 98 registers, 0 spills,
  46,084 B smem (w4a16: 70 regs, 0 spills, 41,988 B; 2 blocks/SM either way).
* `gcc -fsyntax-only vendor/cuda/shim.c` rc=0
* `blood check` ok; `blood build blood_inference.main --release` ok
* `gen_w8a16.py` splices `BI_W8A16_SRC`, the launcher
  `bi_gemm_nvfp4_w8a16(d0..d7, codes, scales, x0..x7, rows, cols, ts, want)`
  (`want` 0 = auto split-K, >= 1 = forced) and the Blood FFI
  `cuda.Gpu.gemm_nvfp4_w8a16`; re-running it is a no-op.

## GPU gate (`zz_s18_w8a16`, window 2026-12-29 08:55, PASS; `gate_20261229.log`)

* parity, 48 x 6656: worst |d| 6.87e-5 (bound 0.05), 8/8 lanes agree;
  forced split-K ks=3: worst 7.82e-5, 8/8 argmax agree.
* rates, cold, per launch (8 lanes, one weight read):
  * attn q|gate|k|v 8704x6656: 29.85 us 1,092 GB/s (k4t x2 61.27 us, w4a16 x2 50.19 us)
  * attn output 6656x4096: 14.74 us 1,041 GB/s (k4t x2 36.16, w4a16 x2 27.35)
  * ffn gate 19968x6656: 59.52 us 1,256 GB/s (k4t x2 129.02, w4a16 x2 94.22)
  * ffn up 19968x6656: 59.43 us 1,258 GB/s (k4t x2 130.57, w4a16 x2 94.05)
  * ffn down 6656x19968: 63.41 us 1,179 GB/s (k4t x2 165.82, w4a16 x2 103.02)
* claim PASS: ffn gate >= 1.2 TB/s (1,256 GB/s); w8a16 <= 0.75 x two w4a16
  launches at the ffn gate (1.58x speedup).
* split-K sweep (ffn down 6656x19968): ks 1 84.7, ks 2 85.6, ks 3 63.1 us
  (best), ks 4 81.8, ks 8 68.2 -- the auto pick chooses ks=3 there; on
  qgkv/attn output the measured best is ks=1 while the 8.80 pick chooses ks=2
  (both within the rate arms above; a w8-specific pick is a follow-up).

## Next (P4)

Wire `gemm_nvfp4_w8a16` into an 8-lane decode path: attention lane batching
(`kv_attend_dev4` x2 or an l8 variant), second KV pair (+5.35 GB at 4 lanes
x 262144 -- the card has ~4.8 GiB headroom with ComfyUI resident, so this
needs window-layer fp4 KV or a smaller ring), `forward_looped_res8` and a
`serve8` slot layout, then parity on the live 16-token decode arm and a seat
promotion (9.9).
