#!/usr/bin/env python3
"""CPU probe: why the chunk-64 elementwise U32 twins (one warp a row) lost their rate arm.

Measured on the 5090 (incidental execution of zz_s16_elem_u32.blood, first arm only, seat
serving -> contended, one kernel):

    s16 res_norm: worst 3.5762787e-7 (bound 2e-6)          PASS
    s16 res_norm rate: *64 7.975 us, u32 14.327 us         u32 is 1.80x SLOWER (gate <= 0.5x)

This script prices the geometry that explains it, from the stored thread/grid numbers only
(CPU, no CUDA, no driver):

  * shipped res_norm64: grid (1, rows) x 1024 threads = 64 blocks x 32 warps = 2048 warps;
    each thread loads n / 1024 = 6.5 floats (one element pass, a float4 pass is 1.6 a thread).
  * res_norm_u32:       grid ceil(rows/4) x 128 threads = 16 blocks x 4 warps = 64 warps;
    each thread walks n / 32 = 208 floats (52 float4 steps) with a serial dependency on sumsq.

The U32 twin removes the 2 block barriers and the red[32] tree, but at 64 rows it leaves
16 blocks on a 170-SM card (0.09 blocks/SM -> 0.38 warps/SM) and serialises 32x more
elements a thread.  Both are latency, not bandwidth: the slice's DRAM floor is 1.9 us for
the res_norm call (3.4 MB / 1.79 TB/s) against 7.975 us measured for the shipped kernel.

Emits the warp-per-SM and element-per-thread table for each kernel of the slice: the same
one-warp-a-row shape is used by all five twins.
"""
import math

SM = 170
HBM = 1.79e12  # B/s


def geo(name, rows, width, thr, grid_x, grid_y, threads_per_row):
    blocks = grid_x * grid_y
    warps = blocks * (thr // 32)
    elems_per_thr = width / threads_per_row
    bytes_io = 2 * rows * width * 4  # read + write, one buffer
    floor_us = bytes_io / HBM * 1e6
    return dict(name=name, blocks=blocks, warps=warps, thr=thr, grid_x=grid_x,
                grid_y=grid_y, elems=elems_per_thr, threads_per_row=threads_per_row,
                warps_per_sm=warps / SM, floor_us=floor_us)


def main():
    rows, width = 64, 6656
    shipped = geo("res_norm64", rows, width, 1024, 1, rows, 1024)
    u32 = geo("res_norm_u32", rows, width, 128, (rows + 3) // 4, 1, 32)

    print("== chunk-64 elementwise U32 twin geometry vs the shipped *64 kernel ==")
    print("(CPU only; measured times are the incidental zz_s16 res_norm arm on the 5090)\n")
    print("%-14s %7s %7s %8s %10s %10s" % ("kernel", "blocks", "warps", "thr/blk",
                                            "warps/SM", "elem/thr"))
    for g in (shipped, u32):
        print("%-14s %7d %7d %8d %10.2f %10.1f" % (g["name"], g["blocks"], g["warps"],
                                                    g["thr"], g["warps_per_sm"], g["elems"]))
    m64, m32 = 7.975, 14.327
    print()
    print("measured (contended seat serving): shipped %.3f us, u32 %.3f us -> u32 is %.2fx"
          % (m64, m32, m32 / m64))
    print("gate: u32 <= 0.5 x shipped -> %.3f <= %.3f : FAIL" % (m32, 0.5 * m64))
    print("DRAM floor for the call: %.2f us (3.4 MB / 1.79 TB/s); shipped is %.1f%% of the floor"
          % (shipped["floor_us"], shipped["floor_us"] / m64 * 100.0))
    print()
    print("warp ratio shipped/u32: %.0fx; elements/thread u32/shipped: %.0fx"
          % (shipped["warps"] / u32["warps"], u32["elems"] / shipped["elems"]))
    print()
    print("same shape for the rest of the slice (all five twins use 4 rows a block, 128 thr):")
    for name, w, calls, thr, gx, gy in [
            ("elem_add64", 6656, 2, 256, 32, 64),
            ("elem_silu64", 19968, 1, 256, 64, 64),
            ("res_gate64", 4096, 1, 256, 32, 64),
            ("res_copy64", 256, 1, 256, 32, 64)]:
        sh = geo(name, 64, w, thr, gx, gy, thr * gx)
        tw = geo(name + "_u32", 64, w, 128, 16, 1, 32)
        print("  %-12s shipped %6d blocks / %6d warps -> twin %3d blocks / %3d warps (%.0fx fewer)"
              % (name, sh["blocks"], sh["warps"], tw["blocks"], tw["warps"],
                 sh["warps"] / tw["warps"]))
    print()
    print("verdict: the warp-per-row twin is a geometry regression at 64 rows -- the shipped")
    print("  kernels already fill the card (2048 warps for res_norm; 16384 for elem_add) while")
    print("  the twin launches 16 blocks (0.09 blocks/SM).  A one-warp-a-row shape pays off only")
    print("  when there are enough rows to fill 170 SMs (rows >= 4 * 170 = 680).  At 64 rows the")
    print("  lever is fewer threads a row, not fewer blocks -- keep the shipped geometry.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
