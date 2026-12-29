#!/usr/bin/env python3
"""P3c CPU-only probe: can R=8 prefill attention hold H32's occupancy with a per-warp
2-position loop?  (No GPU: reads the ptxas numbers recorded beside it.)

The 9.9 study said R>4 is either more warps a block or "a per-warp position loop re-using
the same registers".  This probe prices both.

Recorded on this tree (sass_census_h32l_*.log, NVRTC sm_120 + ptxas):

  kv_attn_partial_h32   launched 128 thr, __launch_bounds__(128, 3) -> 168 regs, 4 spills
                        -> 3 blocks/SM = 12 warps/SM, 26,368 B smem
  kv_attn_partial_h64   (9.11, PR #43) 256 thr, (256,1) -> 196 regs, 0 spills
                        -> 1 block/SM = 8 warps/SM, measured 0.760x H32
  kv_attn_partial_h48   (9.12, PR #43) 192 thr, (192,2) -> 163 regs, 0 spills
                        -> 2 blocks/SM = 12 warps/SM, 0.6875x H32 volume, gate pending
  kv_attn_partial_h32l  (this) 128 thr, (128,3) -> 168 regs, 700 B spill (271 LDL/STL)
                        (128,2) -> 255 regs, 16 B spill -> 2 blocks/SM = 8 warps/SM
"""
import sys

H32_REGS, H32_BLOCKS, H32_THR, H32_SMEM = 168, 3, 128, 26368
H32L_REGS, H32L_BLOCKS, H32L_THR, H32L_SMEM = 255, 2, 128, 26112
H48_REGS, H48_BLOCKS, H48_THR, H48_SMEM = 163, 2, 192, 26112
H64_REGS, H64_BLOCKS, H64_THR, H64_SMEM = 196, 1, 256, 26112

# 9.11 measured: H64 at 8 warps/SM and half the volume was 0.760x H32 (rate factor
# 0.760 against 0.5x volume -> the occupancy factor is 0.76/0.5 = 1.52).
H64_RATE = 0.760
H32_RATE = 1.0

SPAN = 262136
CELL = 256


def tiles(n_pos, r):
    return (64 + r - 1) // r


def volume(r):
    # 2 kv heads x tiles(r) x span x 256 B
    return 2 * tiles(64, r) * SPAN * CELL


def smem_blocks(regs, thr, smem):
    by_reg = 65536 // (regs * thr)
    by_smem = 100 * 1024 // smem
    return min(by_reg, by_smem)


def main():
    print("== occupancy (sm_120: 65,536 regs, 100 KB smem a SM) ==")
    for name, regs, thr, smem in (
            ("H32 v5", H32_REGS, H32_THR, H32_SMEM),
            ("H48 v7", H48_REGS, H48_THR, H48_SMEM),
            ("H64 v6", H64_REGS, H64_THR, H64_SMEM),
            ("H32L (128,2)", H32L_REGS, H32L_THR, H32L_SMEM)):
        b = smem_blocks(regs, thr, smem)
        print(f"  {name:14s} {thr:3d} thr x {regs:3d} regs x {b} blocks = {(thr//32)*b:3d} warps/SM"
              f"  (regs cap {65536 // (regs*thr)}, smem cap {100*1024 // smem})")

    print("\n== KV bytes a call (2 kv heads, 64 positions, span 262136) ==")
    for r in (4, 6, 8):
        v = volume(r)
        print(f"  R={r}: {tiles(64, r):2d} tiles x 2 kvh = {2*tiles(64, r):2d} blocks, "
              f"{v/1e9:.3f} GB = {v/volume(4):.4f}x H32; "
              f"floor {v/1.79e12*1e6:7.1f} us @ 1.79 TB/s; at 1.38 TB/s {v/1.38e12*1e6:7.1f} us")

    # Predicted rate ratio to H32.  H64 measured the occupancy cost at 8 warps/SM:
    # 0.5x volume gave 0.760x time -> per-warp efficiency factor 0.760 / 0.5 = 1.52x the time.
    # Apply the same 8-warps/SM penalty to H32L (0.5x volume, 8 warps/SM):
    h32l_pred = 0.5 * (H64_RATE / 0.5)
    h48_pred = volume(6) / volume(4)  # 12 warps/SM -> same efficiency as H32
    print("\n== predicted time vs H32 (from the 9.11 H64 measurement) ==")
    print(f"  H32L (R=8, 8 warps/SM, 0.5x volume):  {h32l_pred:.3f}x H32  "
          f"(= 0.5 volume x {H64_RATE/0.5:.2f} occupancy penalty)")
    print(f"  H48  (R=6, 12 warps/SM, 0.6875x):     {h48_pred:.4f}x H32")
    print(f"  H64  (R=8, 8 warps/SM, 0.5x):         {H64_RATE:.3f}x H32 (measured)")

    # chunk-64: 17 calls a chunk
    print("\n== chunk-64 attention (17 calls) ==")
    for name, ratio in (("H32 v5", 1.0), ("H48", h48_pred), ("H32L", h32l_pred), ("H64", H64_RATE)):
        us = 1554.5 * ratio
        print(f"  {name:7s} {us:7.1f} us/call  x17 = {us*17/1000:5.2f} ms  "
              f"(chunk-64 75.7 -> {75.7 - 26.4 + us*17/1000:5.1f} ms, "
              f"{64/( (75.7 - 26.4 + us*17/1000)/1000):6.0f} tok/s)")

    print("\nCONCLUSION: the per-warp 2-position loop does NOT fit the register file.")
    print("  two positions' state is qh[2][8][4]=64 u32 + dreg[2][64]=128 f32 = 192 regs before")
    print("  addressing/softmax/misc; ptxas at (128,2) -> 255 regs -> 2 blocks/SM = 8 warps/SM,")
    print("  the same occupancy class as H64.  168-reg bound spills 700 B (271 LDL/STL).")
    print("  H48 (192 thr, 2 blocks/SM = 12 warps/SM, 0.6875x volume) is the query-tile port.")
    assert h32l_pred > h48_pred, "H32L would beat H48; re-check the occupancy penalty"
    return 0


if __name__ == "__main__":
    sys.exit(main())
