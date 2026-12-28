#!/usr/bin/env python3
"""CPU-side price of the prefill full-span attention staging-depth port (8.76).

The slice: kv_attn_partial_m, the shipped full-span prefill attention kernel
(kv_attn_batch_m -> bi_kv_attn_launch_m), measured at the served operating point
262136 positions, 8 batch positions, 170 groups (2.00 waves), 826.8 us a call.

What it does today: per 16-position tile the 256 threads stage one uint4 each
(4,096 B of cells + 128 B of scales) with plain global loads, then two
__syncthreads() around the mma/softmax block.  Nothing is in flight while the
block computes, and the block is 1 per SM on sm_120 (69,760 B dynamic shared
out of the 100 KB per-SM cap; 127 regs, 0 spills).

This probe computes:
  * the bytes in flight today (blocks x 4,224 B a stage) and the latency
    Little's law says they cover at the 1.79 TB/s card ceiling;
  * what a DEPTH-stage cp.async ring of the same 4,224 B stages puts in flight
    (fits: 69,760 + (DEPTH-1) * 4,224 <= 102,400);
  * the resulting per-call time at the rates our own kernels already reach
    (m4 decode 696-1005 GB/s, GEMM 814 GB/s, card ceiling 1,790 GB/s), and
    the chunk time at the 8.72 measured 45.3 ms.
"""
import math

CARD_BW = 1.79e12        # bytes/s, RTX 5090 HBM
SMS = 170
KV_BYTES = 262136 * 512  # the full-span 8-position layer's KV read (one kv head a block)
GROUPS = 170
N_CALLS = 17              # full-span layer calls a chunk (8.72 schedule census)
CHUNK_MS = 45.3           # 8.72 measured batched chunk, 262144, head_all
CALL_US = 826.8           # 8.47/8.75 measured, groups 170

# sm_120 budget and the shipped kernel's shared use
SMEM_SM = 102400
Q_SHARED = 69632          # 2 x 16 KB... exactly: 128 rows x 128 dims x 2 halves x 2 B = 65536
Q_SHARED = 65536
SCALES = 128              # ksf[16] + vsf[16]
TILE = 16 * 256           # 16 positions x 256 B (this kv head's K and V)
STAGE = TILE + 2 * 16 * 4
BASE = 65536 + 128        # Q tile + the one current tile's scales
assert BASE + TILE == 69760, BASE + TILE


def tiles(groups=GROUPS):
    span = 262136
    per = (span + groups - 1) // groups
    return math.ceil(per / 16), per


def main():
    t, per = tiles()
    blocks = 2 * GROUPS
    waves = blocks / SMS
    print(f"slice: kv_attn_partial_m at 262136, 8 positions, groups {GROUPS}")
    print(f"  per group {per} positions -> {t} tiles a block; {blocks} blocks = {waves:.2f} waves")
    print(f"  measured {CALL_US} us a call -> {CALL_US / waves / t:.2f} us a tile")
    print(f"  {blocks} blocks x {TILE} B = {blocks * TILE / 1e6:.2f} MB in flight today "
          f"-> covers {blocks * TILE / CARD_BW * 1e6:.2f} us at {CARD_BW/1e12:.2f} TB/s")
    print(f"  KV read a call {blocks * per * 256 / 1e6:.1f} MB -> rate today "
          f"{blocks * per * 256 / (CALL_US * 1e-6) / 1e9:.0f} GB/s")
    print()
    print("depth sweep (cp.async ring; +STAGE a stage, sm_120 100 KB shared cap, still 1 block/SM):")
    print(" depth  smem B  in flight MB  covers us  us/call@814  us/call@696  chunk ms@814  chunk ms@696")
    for d in (1, 2, 4, 8):
        smem = BASE + d * STAGE
        if smem > SMEM_SM:
            print(f" {d:5d} {smem:7d}  OVER 100 KB")
            continue
        inflight = blocks * d * TILE
        covers = inflight / CARD_BW * 1e6
        us814 = KV_BYTES / 814e9 * 1e6
        us696 = KV_BYTES / 696e9 * 1e6
        ch814 = CHUNK_MS - (CALL_US - us814) * N_CALLS / 1000
        ch696 = CHUNK_MS - (CALL_US - us696) * N_CALLS / 1000
        print(f" {d:5d} {smem:7d} {inflight/1e6:12.2f} {covers:9.2f} {us814:12.0f} {us696:12.0f} "
              f"{ch814:11.1f}  {ch696:11.1f}")
    print()
    print("rate -> chunk, 17 calls:")
    for r in (1790, 1005, 814, 696, 500, 350, 162):
        us = KV_BYTES / (r * 1e9) * 1e6
        ch = CHUNK_MS - (CALL_US - us) * N_CALLS / 1000
        print(f"  {r:5d} GB/s -> {us:6.0f} us a call, 17 calls {us*N_CALLS/1000:5.2f} ms, "
              f"chunk {ch:5.1f} ms ({CHUNK_MS - ch:+.1f} ms, {(CHUNK_MS-ch)/CHUNK_MS*100:+.1f} %)")
    print()
    print("what the price assumes:")
    print("  - the ring hides the DRAM latency the tile currently waits out (the 8.48 diagnosis:")
    print("    'the wall is latency at 8 warps per SM')")
    print("  - the arithmetic (mma.sync split f16 hi/lo, online softmax) is unchanged; a 4-stage")
    print("    pipeline's epilogue and prologue costs are ~DEPTH tiles over ~97: < 1 %")
    print("  - the 2nd __syncthreads() per tile is kept (stage reuse must wait for all warps);")
    print("    the 1st becomes the cp.async wait + barrier")


if __name__ == "__main__":
    main()
