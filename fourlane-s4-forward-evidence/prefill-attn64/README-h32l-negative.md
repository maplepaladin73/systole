# P3c negative: R=8 prefill attention via a per-warp 2-position loop (H32L)

CPU-only iteration (port 8011 serving; the 5090 held the seat).  No GPU run.

## The question

The chunk-64 prefill attention slice is the H32 v5 kernel (`attn_h32_kernel.cu`, 8.89):
1,554.5 us a call x 17 calls = 26.4 ms of the 75.7 ms chunk-64, at **1.38 TB/s = 77 % of the
1.79 TB/s floor** for its own read volume.  The volume is 16x the KV cache
(2.147 GB a call = 16 query tiles x 2 kv heads x 262136 cells x 256 B).  The 9.9 study's
lever is query-tile width R; its kernel-tightness note named two ways to get R>4:

1. more warps a block (H64 does this: 256 thr, 196 regs -> 1 block/SM = 8 warps/SM,
   measured **0.760x H32** in 9.11 despite exact parity), or
2. **a per-warp position loop re-using the same registers**.

H48 (9.12, PR #43) is the first route done right: 192 thr x 163 regs -> 2 blocks/SM =
12 warps/SM (H32's occupancy), R=6 -> 0.6875x the volume, gate `zz_s14_h48_attn.blood`
pending a GPU window.

This iteration tried route 2.

## What was built

`attn_h32l_kernel.cu` — H32's body with the per-position state doubled and a `bi in {0,1}`
loop inside the tile loop: warp w owns positions `tile*8 + w` and `tile*8 + w + 4`,
`qh[2][8][4]`, `dreg[2][64]`, `m0/m1/l0/l1[2]`.  Everything else (staging, swizzle, cp.async,
mask, softmax, partial layout) is the H32 v5 text; `pb = tile*8 + warp + 4*bi` so
`kv_attn_combine_p64` folds it unchanged.

## ptxas measured it (sm_120, `sass_census.py`)

| kernel | threads | launch_bounds | regs | spills | blocks/SM | warps/SM | volume |
|---|---|---|---|---|---|---|---|
| H32 v5 | 128 | (128,3) | 168 | 4 (16 B) | 3 | 12 | 1.000x |
| H48 v7 (PR #43) | 192 | (192,2) | 163 | 0 | 2 | 12 | 0.6875x |
| H64 v6 (PR #43) | 256 | (256,1) | 196 | 0 | 1 | 8 | 0.500x |
| **H32L** | 128 | (128,3) | 168 | **700 B (271 LDL/STL)** | 3 (spilled) | 12 | 0.500x |
| **H32L** | 128 | (128,2) | **255** | 16 B | 2 | 8 | 0.500x |

The 2-position state is `qh[2][8][4]` = 64 u32 + `dreg[2][64]` = 128 f32 = **192 registers
before** addressing, softmax and misc.  So R=8 needs > 170 regs and drops to 2 blocks/SM =
8 warps/SM — the H64 occupancy class, not H32's.

## Priced (`probe_h32l.py`)

Applying H64's measured occupancy penalty (0.5x volume gave 0.760x time -> 1.52x time per
byte at 8 warps/SM) to H32L's 0.5x volume: **0.760x H32** — the same as H64, worse than
H48's 0.6875x at 12 warps/SM.

| | us/call | x17 a chunk | chunk-64 | tok/s |
|---|---|---|---|---|
| H32 v5 | 1554.5 | 26.4 ms | 75.7 ms | 845 |
| **H48 (PR #43)** | **1069** | **18.2 ms** | **67.5 ms** | **949** |
| H32L | 1181 (predicted) | 20.1 ms | 69.4 ms | 922 |
| H64 | 1181 (measured 0.76x) | 20.1 ms | 69.4 ms | 922 |

## Decision

**Negative — do not ship.**  The per-warp 2-position loop cannot hold H32's occupancy:
the second position's 64-float output accumulator + 32-reg Q fragment must stay live
through the tile loop.  H48 (192 thr, 2 blocks/SM = 12 warps/SM, PR #43) is the query-tile
port; H32L is kept as the measured evidence that closes that alternative.

## Files

- `attn_h32l_kernel.cu` — the 2-position loop, `__launch_bounds__(128,3)` (spills).
- `attn_h32l_kernel_b2.cu` — the same body at `__launch_bounds__(128,2)` (255 regs).
- `sass_census_h32l_b3.log` / `sass_census_h32l_b2.log` — ptxas + SASS census.
- `probe_h32l.py` / `probe_h32l.log` — occupancy, bytes, predicted rate arithmetic.
