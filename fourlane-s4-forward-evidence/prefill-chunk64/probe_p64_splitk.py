#!/usr/bin/env python3
"""Probe: the p64 weight kernel under-fills the card -- split-K is the lever.

CPU-only (the serving engine holds port 8011 and ~28.7 GB of the 5090, so no GPU
run).  Arithmetic over stored measurements plus the tree's own geometry.

The question.  `gemm_nvfp4_p64` (geometry E, 8.84c/8.86d) is the prefill
weight kernel: 128 rows a block, CS=2 column halves (512 threads, 16 warps),
all tokens (<= 64) in one block so a row tile's codes+scales are read once.
At 64 tokens it measured 119.7 us on the ffn gate (19968 x 6656, 74.76 MB) =
624 GB/s, 2.9x above the 1.79 TB/s floor.  Why?

A block holds one row tile of 128 rows, and the block's resources pin it to
ONE block per SM: 512 threads x 100 regs = 51,200 > 65,536/2, and 92,160 B
shared > 50 KB.  The card therefore runs `ceil(rows/128)` blocks against 170
SMs:

    qgkv   8704 rows ->  68 blocks = 0.40 wave
    out    6656 rows ->  52 blocks = 0.31 wave
    down   6656 rows ->  52 blocks = 0.31 wave
    gate  19968 rows -> 156 blocks = 0.92 wave
    up    19968 rows -> 156 blocks = 0.92 wave

Three of the five projections leave 60-69 % of the card idle.  The decode
kernel hit the same wall at 8.80 and fixed it with split-K (slices of the
K-chunk sequence, per-slice f32 partials, a per-tile ticket, the last slice
summing in slice order) taking the under-filled shapes from 447-637 to
~1 TB/s.

This probe prices the same technique for p64: grid = blocks * ks, slice s
owns chunks [s*cps, min((s+1)*cps, nchunk)) with cps = ceil(nchunk/ks), and ks
is picked to minimise ceil(blocks*ks/170) * cps over {1,2,3,4,5,6,8,10}.

Measured inputs (cited in PERFORMANCE.md):
  * 119.7 us on the ffn gate (19968 x 6656, 74.76 MB) at 64 tokens, 8.86d.
    156 blocks = 1 wave of 52 chunks (groups = 416, nchunk = ceil(416/8) = 52)
    -> one (block, chunk) unit costs 119.7 / 52 = 2.302 us.
  * 68 layer calls a chunk-64 chunk (18 + 16 + 18 + 16), 5 shapes a call.
  * weight pass 29.7 ms of the 75.7 ms chunk-64 (9.5): 68 x 5-shape units.
  * the chunk-64 rate 845 tok/s at 75.7 ms; weights 29.7, attention 27.0,
    elementwise/launch 17.8 (9.5/9.7).
"""
import os

# --- measured operating point (PERFORMANCE.md 8.86d, 9.1b, 9.5) --------------
FFN_US = 119.7          # ffn gate 19968 x 6656 at 64 tokens (8.86d gate)
FFN_ROWS = 19968
FFN_COLS = 6656
FFN_BLOCKS = (FFN_ROWS + 127) // 128        # 156
FFN_NCHUNK = ((FFN_COLS // 16) + 7) // 8    # 52
UNIT_US = FFN_US / (1 * FFN_NCHUNK)         # one (block, chunk) unit, 1 wave

SMS = 170
CHUNK_MS = 75.7         # chunk-64 at 262144 (9.1b)
CHUNK_TOK = 64
CHUNK_RATE = CHUNK_TOK / (CHUNK_MS / 1000.0)   # 845 tok/s
SLICES = [("attn qgkv", 6656, 8704), ("attn output", 4096, 6656),
          ("ffn gate", 6656, 19968), ("ffn up", 6656, 19968),
          ("ffn down", 19968, 6656)]
WEIGHT_SLICE_MS = 29.7
ATTN_MS = 27.0
ELEM_MS = 17.8
LAYER_CALLS = 68
HBM_TB = 1.79


def shape_stats(cols, rows):
    blocks = (rows + 127) // 128
    groups = cols // 16
    nchunk = (groups + 7) // 8
    return blocks, groups, nchunk


def pick_ks(blocks, nchunk):
    """Same rule as the decode launcher (bi_w4_pick_ks): the smallest
    ceil(blocks*ks/170) * ceil(nchunk/ks) over the candidate ks list."""
    best = None
    for ks in (1, 2, 3, 4, 5, 6, 8, 10):
        cps = (nchunk + ks - 1) // ks
        waves = (blocks * ks + SMS - 1) // SMS
        cost = waves * cps
        if best is None or cost < best[0]:
            best = (cost, ks, waves, cps)
    return best


def main():
    print("== p64 weight kernel: grid fill and split-K pricing (CPU only) ==\n")
    print(f"measured: ffn gate 19968x6656 74.76 MB at 64 tokens = {FFN_US} us "
          f"({74.760192 / (FFN_US * 1e-6) / 1e3:.0f} GB/s); "
          f"floor {74.760192 / 1.79e3 * 1000:.1f} us at {HBM_TB} TB/s")
    print(f"one (block, chunk) unit = {UNIT_US:.3f} us (156 blocks, 1 wave, "
          f"{FFN_NCHUNK} chunks)\n")

    print("grid fill today (1 block/SM: 512 thr x 100 regs, 92,160 B smem):")
    print(f"{'shape':11} {'rows':>6} {'cols':>6} {'blocks':>6} {'wave':>6} "
          f"{'nchunk':>6} {'ks':>3} {'wave*ks':>7} {'cps':>4} {'cost':>5} "
          f"{'vs ks=1':>8}")
    old_cost = 0
    new_cost = 0
    for name, cols, rows in SLICES:
        blocks, groups, nchunk = shape_stats(cols, rows)
        wave = blocks / SMS
        old = ((blocks + SMS - 1) // SMS) * nchunk
        cost, ks, waves, cps = pick_ks(blocks, nchunk)
        old_cost += old
        new_cost += cost
        print(f"{name:11} {rows:6} {cols:6} {blocks:6} {wave:6.2f} "
              f"{nchunk:6} {ks:3} {waves:7} {cps:4} {cost:5} {old / cost:7.2f}x")

    f = new_cost / old_cost
    # calibrate the unit from the measured weight slice (29.7 ms / 68 layer
    # calls / old_cost units) rather than from the ffn-gate call alone: the
    # gate is one shape and a block's per-chunk rate differs across shapes.
    unit_meas = WEIGHT_SLICE_MS * 1000.0 / LAYER_CALLS / old_cost
    print(f"\n5-shape cost units: {old_cost} -> {new_cost} ({1 / f:.2f}x)")
    print(f"calibrated unit = {unit_meas:.3f} us "
          f"({WEIGHT_SLICE_MS:.1f} ms / {LAYER_CALLS} calls / {old_cost} units)")
    old_layer = old_cost * unit_meas
    new_layer = new_cost * unit_meas
    print(f"layer call (5 shapes): {old_layer:.0f} us -> {new_layer:.0f} us")
    print(f"weight pass a chunk-64 ({LAYER_CALLS} layer calls): "
          f"{old_layer * LAYER_CALLS / 1000:.1f} ms -> "
          f"{new_layer * LAYER_CALLS / 1000:.1f} ms "
          f"({WEIGHT_SLICE_MS:.1f} ms measured)")

    new_weight = WEIGHT_SLICE_MS * f
    new_chunk = new_weight + ATTN_MS + ELEM_MS
    print(f"\nchunk-64 at 262144: {CHUNK_MS:.1f} ms ({CHUNK_RATE:.0f} tok/s) -> "
          f"{new_chunk:.1f} ms ({CHUNK_TOK / (new_chunk / 1000):.0f} tok/s), "
          f"-{CHUNK_MS - new_chunk:.1f} ms = -{100 * (CHUNK_MS - new_chunk) / CHUNK_MS:.0f} %")

    # partial traffic the split adds (L2-resident? the 5090's L2 ~ 96 MB)
    print("\npartial traffic the split adds (ks x tokens x rows x 4 B a call):")
    for name, cols, rows in SLICES:
        blocks, groups, nchunk = shape_stats(cols, rows)
        cost, ks, waves, cps = pick_ks(blocks, nchunk)
        bytes_part = ks * CHUNK_TOK * rows * 4
        print(f"  {name:11} ks={ks} {bytes_part / 1e6:6.2f} MB "
              f"(weights {rows * (cols // 2 + cols // 16) / 1e6:5.1f} MB)")

    print("\ndecision: split-K the p64 weight kernel (grid = blocks * ks; ks auto "
          "by the bi_w4_pick_ks rule); the decode split-K (8.80) is the same "
          "technique on the same card. Parity bound 0.05 (slice-order f32 sum "
          "vs the running accumulator is the only arithmetic change).")


if __name__ == "__main__":
    main()
