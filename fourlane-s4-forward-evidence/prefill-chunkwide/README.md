# P3 study — the chunk-64 attention's 16x KV re-read

Section 9.9. CPU-only iteration (port 8011 was serving the engine, 28.6 GB of the 5090 in
use), so no GPU run was made; the probe is arithmetic over the stored measurements.

## The question

The chunk-64 roofline (9.5) left weights ~30 ms, H32 attention ~20 ms and elementwise/launch
~33 ms. Which of those does a wider chunk (256/512) remove, and what does it need?

## What was measured (stored numbers, cited in PERFORMANCE.md)

- chunk-64 at cap 256, `head_all=false`: 75.7 ms = 845 tok/s (9.1b).
- H32 v5 attention: 1,589.7 us a call (8.89) x 17 calls = 27.0 ms of that chunk.
- p64 weight kernel: 119.7 us on the ffn gate 19968x6656 (74.76 MB) = 624 GB/s (8.86d).
- weights a chunk: 18.51 GB codes+scales (68 layer calls) + 0.757 GB head = 19.27 GB.

## The finding

One H32 call's grid is `(32, groups)` blocks of 128 threads: 16 query tiles of 4 positions
x 2 kv heads (`attn_h32_kernel.cu`: `kvh = blockIdx.x >> 4; tile = blockIdx.x & 15`). Each
block reads `per = ceil(span/groups)` cells x 256 B, so at span 262136 / groups 170 one call
reads

    32 x 170 x 1542 x 256 B = 2.147 GB = 16 tiles x 2 kvh x span x 256 B

= **16x the 0.134 GB cache** — every 4-position tile re-reads the whole span. At 1,589.7 us
that is **1.35 TB/s = 75 % of the 1.79 TB/s floor**. The kernel is at the floor for its read
volume; the volume is the gap. A chunk-64's attention reads 36.5 GB of KV for 2.4 GB of cache.

## The lever: query tile width R

| R (positions/tile) | tiles | bytes/call | floor | at 1.35 TB/s | vs today |
|---|---|---|---|---|---|
| **4 (today, H32)** | 16 | 2.15 GB | 1.20 ms | 1.59 ms | 1.00x |
| 8 | 8 | 1.07 GB | 0.60 ms | 0.79 ms | 2.00x |
| 16 | 4 | 0.54 GB | 0.30 ms | 0.40 ms | 4.00x |
| 32 | 2 | 0.27 GB | 0.15 ms | 0.20 ms | 8.00x |
| 64 | 1 | 0.13 GB | 0.07 ms | 0.10 ms | 16.0x |

Basalt's prompt attention takes `PROWS = 96` (`gqa_prompt_f16.cuh:24`, 6 warps x 16 rows,
`PB = PROWS/G` positions a tile); its int8 twin (`gqa_prompt_i8.cuh:43-56`) has the same
geometry with 64-cell key tiles and one block barrier publishing a key tile (MIT).

## What a wider chunk costs with today's kernels (R=4)

| chunk C | weights | attention | rest | total | tok/s |
|---|---|---|---|---|---|
| 64 (today) | 30.9 ms | 27.0 ms | 17.8 ms | 75.7 ms | 845 |
| 128 | 30.9 | 54.1 | 35.6 | 120.5 | 1,062 |
| 256 | 30.9 | 108.1 | 71.2 | 210.2 | 1,218 |
| 512 | 30.9 | 216.2 | 142.4 | 389.5 | 1,315 |

A wider chunk *without* a wider query tile is worse, not better: the attention re-read
multiplies by C/64. With R=C and a 1.4 TB/s weight kernel the probe gives chunk 256 = 86.7 ms
/ 2,954 tok/s and chunk 512 = 157.8 ms / 3,244 tok/s.

## The weight half is a W4A16 geometry problem

Our p64 is 128 rows x 64 tokens a block (16 warps = 8 m x 2 column halves, NT=4 n-tiles,
92,160 B shared, 1 block/SM). Basalt's 256-token block (`fp4_dense.cu:37-47`, `kBT=256`,
`kBR=128`, 8 consumer warps = 4 token quarters x 2 row halves + a producer warpgroup,
m16n8k64 block-scaled MMA, Apache-2.0) is the W4A4 path §8.38 measured numerically dead on
this silicon; its `nvfp4_wide(nt)` W4A16 twin (`window_gemm_nvfp4.cu:26-36`) tops out at 32
columns. No 256-token W4A16 kernel exists in the reference to port.

## Decision

1. Attention query tile width first (independent of P2 and W4A4): R=8 halves a chunk's
   attention bytes, R=16 quarters them.
2. The wider W4A16 weight token tile second.
3. The chunk width third.

P2 (KV4, 288/528 = 0.545x cell, PR #41, GPU gate pending) cuts the same bytes 45 % at R=4
(27.0 -> 14.7 ms) and stacks multiplicatively with a wider R.

## Probe

`probe_chunkwide.py` (python3, no GPU); its output is `probe.log`.

Kernel-tightness note for the eventual port: H32 v5 holds 168 regs/thread (`qh[8][4]` = 32
u32 + `dreg[64]` f32 + softmax state), so R>4 is more warps a block (R=8 -> 256 threads,
168 x 256 = 43,008 <= 65,536 -> 1 block/SM, 8 warps/SM against today's 3 x 4 = 12) or a
per-warp position loop re-using the same registers.
