#!/usr/bin/env python3
"""CPU-side price of the W4A16 split-K geometry (8.80, P0 rate iteration 4).

The 8.79 GPU gate (`zz_s8a_w4a16`, 2026-12-28, port 8011 free) kept parity 1.64e-4 /
4 of 4 argmax and moved the rate to **1,158 GB/s** on the ffn gate (19968 x 6656,
74.76 MB, 64.54 us) -- 2.8x of 8.78, now ahead of k4t (1,114 GB/s) on the ffn gate
and up shapes -- but the 1.4 TB/s claim still fails (82.7 % of it) and the small-row
shapes lag: attn q|gate|k|v 8704 x 6656 637 GB/s, attn output 6656 x 4096 517 GB/s,
ffn down 6656 x 19968 447 GB/s.  Five-shape total: w4a16 377 us vs k4t 273 us for
272 MB (722 vs 995 GB/s).

Cause (arithmetic, CPU-side): grid = ceil(rows / 64) blocks against 170 SMs x 2
blocks/SM = 340 slots once shared memory (36,864 B, 4-stage ring) holds 2 blocks/SM:

    rows   blocks   waves (340 slots)   rate the gate saw
   8704     136       0.40              637 GB/s
   6656     104       0.31              517 GB/s
  19968     312       0.92             1158 GB/s
   6656     104       0.31              447 GB/s (K long: 19968, 24 chunks)

The block is right (ring, decode, mma all at the target per the lead's ablation) and
each of these grids leaves most of the card idle.  The industry answer: a K-split
work item -- each block owns (row tile, contiguous K slice) and the last slice of a
row tile reduces the partials in K order into the output (basalt window_gemm.cuh
`ks`/`cps` slices, workspace partials, ticket writer, `__ldcg` slice-ordered sums).

This probe prices: blocks a call = tiles x ks, the slice chunks, the partial workspace
bytes, and the wave fill of the best ks for each of the five layer shapes.
"""
CARD_BW = 1.79e12
SM = 170
BLOCKS_PER_SM = 2
SLOTS = SM * BLOCKS_PER_SM
RS = 64
CH = 256
ROW_TILE_BYTES = RS * (CH // 2) + RS * (CH // 16)     # 9216 B a chunk
STAGE = ROW_TILE_BYTES

# shape, rows, cols, measured w4a16 GB/s at 8.79 (lead, five-shape sweep)
SHAPES = [
    ("attn q|gate|k|v", 8704, 6656, 637.0),
    ("attn output    ", 6656, 4096, 517.0),
    ("ffn gate       ", 19968, 6656, 1158.0),
    ("ffn up         ", 19968, 6656, 1158.0),
    ("ffn down       ", 6656, 19968, 447.0),
]


def product_bytes(rows, cols):
    return rows * (cols // 2) + rows * (cols // 16)


def main():
    print("slice: decode weights, 18.0 GB a step = 22.1 ms of the 42.62 ms step at 814 GB/s")
    print("  floor 10.06 ms at 1.79 TB/s; gate 1.4 TB/s = 12.86 ms -> step 33.36 ms")
    print("  8.79 gate (ffn gate 19968x6656): 64.54 us = 1,158 GB/s; k4t 1,114 GB/s")
    print(f"  block slots: {SM} SMs x {BLOCKS_PER_SM} blocks/SM = {SLOTS} (smem {4*STAGE} B)")
    print()
    total_us = 0.0
    for name, rows, cols, rate in SHAPES:
        tiles = (rows + RS - 1) // RS
        nchunk = (cols // 16 + 15) // 16
        b = product_bytes(rows, cols)
        us = b / (rate * 1e9) * 1e6
        total_us += us
        print(f"{name} {rows} x {cols}: {b/1e6:.1f} MB, {tiles} tiles, {nchunk} chunks, "
              f"8.79 {us:.1f} us at {rate:.0f} GB/s, wave {tiles/SLOTS:.2f}")
        for ks in (1, 2, 3, 4, 5, 8, 10):
            if ks > 1 and nchunk < ks * 2:
                continue
            cps = (nchunk + ks - 1) // ks        # chunks a slice (contiguous K)
            blocks = tiles * ks
            ws = ks * rows * 4 * 4              # partials: 4 lanes x rows x ks x f32
            print(f"    ks {ks:2d}: {blocks:4d} blocks ({blocks/SLOTS:.2f} wave), "
                  f"slice {cps:2d} chunks, partial ws {ws/1e6:5.2f} MB")
    print()
    print(f"8.79 five-shape total: {total_us:.0f} us for 272 MB = {272.0e6/(total_us*1e-6)/1e9:.0f} GB/s; "
          f"k4t 273 us = 995 GB/s")
    print()
    print("Design (all CPU-side, no card needed):")
    print("  * kernel: add `int ks` (default 1 = byte-identical to 8.79: the chunk loop and")
    print("    the epilogue are the shipped text, the compute is untouched).")
    print("  * grid.x = tiles * ks; tile = blockIdx.x / ks, slice = blockIdx.x % ks")
    print("    (ks = gridDim.x / tiles; tile-major so the blocks that run together read")
    print("    the same row tile's K slices when the grid is a single wave).")
    print("  * slice s owns chunks [s*cps, min((s+1)*cps, nchunk)), cps = ceil(nchunk/ks).")
    print("  * ks > 1 epilogue writes the slice's d0..d3 (rows x 4 lanes x f32) into a")
    print("    per-slice partial workspace at slice * rows * 4 * 4; then one global")
    print("    ticket per row tile (atomicAdd on a zeroed int per shape) -- the last")
    print("    slice (old == ks-1) sums partials slice 0..ks-1 in K order with __ldcg")
    print("    (basalt window_gemm.cuh:473-540) and writes * ts into the real outputs.")
    print("  * the ticket counter is reset by the last slice to 0 (reusable workspace).")
    print("  * launcher picks ks in {1,2,3,4,5,6,8,10} minimizing")
    print("    waves * (chunks a slice + 1 fixed chunk) -- waves = ceil(tiles*ks/SLOTS),")
    print("    ties keep the smaller ks.  Picks:")
    for name, rows, cols, rate in SHAPES:
        tiles = (rows + RS - 1) // RS
        nchunk = (cols // 16 + 15) // 16
        best, bc = 1, ((tiles + SLOTS - 1) // SLOTS) * (nchunk + 1)
        for ks in (2, 3, 4, 5, 6, 8, 10):
            if ks > nchunk:
                break
            cps = (nchunk + ks - 1) // ks
            waves = (tiles * ks + SLOTS - 1) // SLOTS
            cost = waves * (cps + 1)
            if cost < bc:
                best, bc = ks, cost
        cps = (nchunk + best - 1) // best if best > 1 else nchunk
        print(f"     {name.strip():16s} tiles {tiles:3d} -> ks {best}: {tiles*best} blocks, "
              f"cps {cps} chunks, predicted {bc} chunk-times (ks1 = "
              f"{((tiles + SLOTS - 1) // SLOTS) * (nchunk + 1)})")
    print("  * note: splitting never raises utilization when tiles >= SLOTS/2: the")
    print("    wave-chunks product is unchanged at 0.92 wave (312 tiles = 26 chunk-times,")
    print("    ks 2 = 2 waves x 13 = 26), so the 19968-row ffn shape stays ks 1.")
    print("  * partial workspace: max ks 10 x 19968 rows x 4 x 4 B = 3.2 MB, allocated once")
    print("    in the launcher like the k4t x-split workspace (g_xh_ws pattern), zeroed")
    print("    ticket block once per call (one 8-byte cudaMemsetAsync on the stream).")
    print("  * register/occupancy budget: identical body -> 176 regs, 36,864 B smem,")
    print("    2 blocks/SM; the epilogue adds ~12 regs and one reduction loop, no smem.")
    print("  * price: with the same per-block rate, wave fill 0.31 -> 1.22 raises the small")
    print("    shapes' effective rate; if a 1.2 wave slice keeps 1,158 GB/s the shapes go")
    print("     637 -> ~1,150 (attn q), 517 -> ~1,050 (attn out), 447 -> ~1,000 (ffn down)")
    print("    five-shape total 377 -> ~250 us (~1,090 GB/s), beating k4t's 273 us.")
    print("  * parity: partials are the f32 mma accumulators, summed slice 0..ks-1 in")
    print("    K order -- NOT bit-identical to ks=1 (the unsplit loop keeps one running")
    print("    mma accumulator across the whole K; split = sum of independent partial")
    print("    sums, a different f32 association), but the same rounding class as the")
    print("    k4t reference (|d| 1.64e-4 measured at ks=1).  Gate the ks=3 parity arm")
    print("    against k4t and ks=1 at |d| <= 0.05 and >= 3/4 argmax lanes.")


if __name__ == "__main__":
    main()
