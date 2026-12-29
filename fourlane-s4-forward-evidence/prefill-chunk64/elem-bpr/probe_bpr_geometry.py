#!/usr/bin/env python3
"""CPU probe: the block-per-row float4 elementwise shapes for the chunk-64 elementwise slice.

History (PERFORMANCE 9.7a): the warp-per-row U32 twins (one warp a row, 4 rows a block)
lost their rate arm at the chunk-64 shape because a 64-row layer call gives only 16 blocks
(0.09 blocks/SM on 170 SMs) while the shipped *64 kernels launch 64 blocks (res_norm64,
1024 thr) or 64 x 32 blocks (elem_add64 / res_gate64 / res_copy64, 256 thr, grid.x = 32)
or 64 x 64 blocks (elem_silu64).  The slice is ~17.8 ms of the 75.7 ms chunk-64 per 9.6.

This probe prices, from the stored kernel geometry only (no CUDA, no driver):

  * the shipped geometry: blocks, warps, warps/SM, elements a thread, 4-byte scalar loads;
  * a block-per-row float4 twin: one block a row (grid (1, rows), rows blocks), 256 threads
    a block (8 warps), float4 (16 B) loads and stores, per-warp partial in shared `red[8]`
    with ONE __syncthreads (the sum order is a warp tree + an 8-entry fold, the same shape
    as the shipped res_norm64 but with a smaller tree), 3 elements a thread for a 6656 row;
  * the DRAM floor per call (bytes in + out at 1.79 TB/s).

Rows are the chunk-64 shapes: EMBED 6656 (res_norm x4, elem_add x2), FFN 19968
(elem_silu), Q_ROWS 4096 (res_gate), KV_ROWS 256 (res_copy).
"""
import math

SM = 170
HBM = 1.79e12  # B/s


def geo(name, rows, width, thr, gx, gy, vec, barriers):
    blocks = gx * gy
    warps = blocks * (thr // 32)
    # elements a thread in one pass over the row (vec floats an instruction)
    elems = width / (thr * vec)
    return dict(name=name, blocks=blocks, warps=warps, thr=thr, gx=gx, gy=gy, vec=vec,
                warps_per_sm=warps / SM, elems=elems, barriers=barriers)


def main():
    print("== chunk-64 elementwise: shipped *64 geometry vs a block-per-row float4 twin ==")
    print("(CPU only -- geometry arithmetic from the stored launchers; no GPU run)\n")

    # width, shipped (thr, gx, gy), twin (thr, gx=1, gy=rows)
    shapes = [
        ("res_norm64", 6656, 4, (1024, 1, 64)),
        ("elem_add64", 6656, 2, (256, 32, 64)),
        ("elem_silu64", 19968, 1, (256, 64, 64)),
        ("res_gate64", 4096, 1, (256, 32, 64)),
        ("res_copy64", 256, 1, (256, 32, 64)),
    ]
    rows = 64

    print("%-12s %5s %7s %7s %8s %9s %8s %8s | twin: %5s %6s %8s %8s %8s" % (
        "kernel", "calls", "blocks", "warps", "thr/blk", "warps/SM", "elem/thr", "ld B",
        "blocks", "warps", "thr/blk", "warps/SM", "elem/thr"))
    total_io = 0
    total_twin_io = 0
    for name, width, calls, (thr, gx, gy) in shapes:
        sh = geo(name, rows, width, thr, gx, gy, 1, 2 if name == "res_norm64" else 0)
        tw = geo(name + "_bpr", rows, width, 256, 1, rows, 4, 1 if name == "res_norm64" else 0)
        print("%-12s %5d %7d %7d %8d %9.2f %8.1f %8s | %5d %6d %8d %8.2f %8.1f" % (
            name, calls, sh["blocks"], sh["warps"], sh["thr"], sh["warps_per_sm"],
            sh["elems"], "4" if sh["vec"] == 1 else "16",
            tw["blocks"], tw["warps"], tw["thr"], tw["warps_per_sm"], tw["elems"]))

    print()
    print("DRAM floor per call (read + write; silu/read g,u + write d; gate/copy read x2/write 1):")
    for name, width, calls, (thr, gx, gy) in shapes:
        if name == "elem_silu64":
            nbytes = 3 * rows * width * 4
        elif name == "elem_add64":
            nbytes = 3 * 64 * width * 4
        elif name == "res_norm64":
            nbytes = 3 * 64 * width * 4
        elif name == "res_gate64":
            nbytes = 3 * 64 * width * 4
        else:
            nbytes = 2 * 64 * width * 4
        floor_us = nbytes / HBM * 1e6
        print("  %-12s %8.1f MB  floor %.2f us a call, x %d calls a layer call = %.2f us"
              % (name, nbytes / 1e6, floor_us, calls, floor_us * calls))
        total_io += nbytes * calls
    print("  layer call: %.2f MB of elementwise DRAM traffic, floor %.2f us at 1.79 TB/s"
          % (total_io / 1e6, total_io / HBM * 1e6))
    print("  x 68 layer calls = %.2f GB -> %.2f ms floor" % (
        total_io * 68 / 1e9, total_io * 68 / HBM * 1e3))
    print()
    print("measured (9.7a, contended seat serving): res_norm64 7.975 us for 64 x 6656 (3.41 MB)")
    print("  -> 427 GB/s, 24 % of the 1.90 us floor.  The 4-byte scalar loop issues")
    print("  n/1024 = 6.5 loads a thread; the sum tree's red[32] fold is done by one thread.")
    print()
    print("twin geometry: rows blocks (64 = 0.38 blocks/SM, 3.0 warps/SM at 256 thr) with")
    print("  float4 (16 B) loads: each thread issues 26 float4 for a 6656 row (3 elements a")
    print("  thread after the vector), a warp tree then an 8-entry shared fold, ONE barrier.")
    print("  Blocks = rows, so the block count is the shipped res_norm64's (64) at 1/4 the")
    print("  threads and 4x the load width: 8 warps against 32 warps, 16 B against 4 B per")
    print("  lane.  For the 3-buffer kernels the shipped launch is 32 blocks x rows = 2048")
    print("  blocks (12.05 blocks/SM); a block-per-row twin is 64 blocks (0.38 blocks/SM).")
    print("  The probe's verdict: the norm twin keeps 64 blocks (it is already a block-a-row")
    print("  kernel) and only vectorizes; the 3-buffer kernels must keep their 32-blocks-a-row")
    print("  grid (a block-per-row twin would starve the card at 64 rows) and only vectorize.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
