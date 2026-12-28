#!/usr/bin/env python3
"""Price the P1 lever: prefill chunk 8 -> 64 (a wide NVFP4 weight GEMM).

CPU only (port 8011 was serving, ~25.7 GB used on the 5090), so this probe
reads the tree and the stored measurements and does arithmetic; it does not
touch the card.

The question: the 43.15 ms chunk at 262144 (8.76c, depth 4, head_all) is
5.39 ms a position = 185 tok/s. How much of it is the weight stream, and how
much of THAT does a wider chunk remove?

Roofline inputs (measured, cited in PERFORMANCE.md / fourlane-s4-forward-evidence):
  * chunk @262144, 8 positions, head_all: 43.15 ms (8.76c).
  * 68 layer calls: 18.51 GB of NVFP4 weight (5 projections x 68 calls,
    272.2 MB a layer call: qgkv 6656x8704, out 4096x6656, gate/up 6656x19968,
    down 19968x6656) + 0.757 GB head (202112x6656).
  * gemm_nvfp4_tma at the 8-position shape: ~814 GB/s (8.44/8.45); the W4A16
    gate is 1.4 TB/s (8.82, kernel only); the card is 1.79 TB/s (ASC / spec).
  * full-span attn 17 calls: 698.0 us a call at depth 4 (8.76c) = 11.87 ms.
  * wrapped window attn 51 calls: 38.57 us a call (8.73 sweep) = 1.97 ms.
  * launch inventory: 5,478 launches a chunk (8.65); the six elementwise
    families' GPU time 150.37 ms of 2,193 ms kernel time (8.66 trace) *= 6.9 % = 2.96 ms
    of a 43.15 ms chunk.
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# --- measured operating point -------------------------------------------------
CHUNK_MS = 43.15            # 8.76c, depth 4, head_all, 262144
CHUNK_POS = 8
TOK_S = CHUNK_POS / (CHUNK_MS / 1000.0)

HBM_TB = 1.79               # the 5090 (TB/s)
GEMM_GBS = 814.0            # measured gemm_nvfp4_tma at the 8-position shape
W4A16_GBS = 1400.0          # 8.82 kernel gate
FLOPS = 400e12              # dense f16 mma (FLOP/s)

# --- weights ----------------------------------------------------------------
SHAPES = [
    ("attn qgkv",   6656,  8704),
    ("attn output", 6656,  4096),
    ("ffn gate",    6656, 19968),
    ("ffn up",      6656, 19968),
    ("ffn down",   19968,  6656),
]
# layer_shape returns (cols, rows): codes rows*(cols/2) B + scales rows*(cols/16) B
def weight_bytes(cols, rows):
    return rows * (cols // 2) + rows * (cols // 16)

LAYER_CALLS = 68            # pass0 34 + core 16 + coda 18
per_layer = sum(weight_bytes(c, r) for _, c, r in SHAPES)
total_w = per_layer * LAYER_CALLS
head_w = 202112 * (6656 // 2) + 202112 * (6656 // 16)

# --- measured slices of the 43.15 ms chunk -----------------------------------
ATTN_FULL_MS = 17 * 698.0 / 1000.0        # 8.76c depth 4
ATTN_WIN_MS = 51 * 38.57 / 1000.0         # 8.73 sweep
ELEM_MS = 0.069 * CHUNK_MS                # 8.66 trace: six families 6.9 % of kernel time

def main():
    print("== P1 chunk 8 -> 64: roofline and pricing (CPU only) ==\n")
    print(f"chunk at 262144, 8 pos, head_all: {CHUNK_MS:.2f} ms -> "
          f"{CHUNK_MS / CHUNK_POS:.3f} ms/pos -> {TOK_S:.0f} tok/s\n")

    print("weights:")
    print(f"  per layer call (5 projections): {per_layer / 1e6:.1f} MB")
    print(f"  68 layer calls: {total_w / 1e9:.2f} GB  (+ head {head_w / 1e9:.3f} GB)")
    w_floor = (total_w + head_w) / (HBM_TB * 1e12) * 1000
    w_meas = (total_w + head_w) / (GEMM_GBS * 1e9) * 1000
    w_gate = (total_w + head_w) / (W4A16_GBS * 1e9) * 1000
    print(f"  floor at {HBM_TB} TB/s: {w_floor:.2f} ms")
    print(f"  at the measured 8-pos GEMM rate ({GEMM_GBS:.0f} GB/s): {w_meas:.2f} ms")
    print(f"  at the 1.4 TB/s W4A16 gate: {w_gate:.2f} ms\n")

    print("slices of the measured 43.15 ms chunk:")
    w_slice = w_meas
    print(f"  weights (measured GEMM rate)  {w_slice:6.2f} ms  {w_slice / CHUNK_MS * 100:5.1f} %")
    print(f"  full-span attn 17 x 698 us    {ATTN_FULL_MS:6.2f} ms  {ATTN_FULL_MS / CHUNK_MS * 100:5.1f} %")
    print(f"  wrapped window 51 x 38.6 us   {ATTN_WIN_MS:6.2f} ms  {ATTN_WIN_MS / CHUNK_MS * 100:5.1f} %")
    print(f"  six elementwise families      {ELEM_MS:6.2f} ms  {ELEM_MS / CHUNK_MS * 100:5.1f} %")
    rest = CHUNK_MS - w_slice - ATTN_FULL_MS - ATTN_WIN_MS - ELEM_MS
    print(f"  rest (kv put, loop, head, sync) {rest:5.2f} ms  {rest / CHUNK_MS * 100:5.1f} %")
    print()

    print("the chunk-size ceiling (weights are read once per chunk, whatever its width):")
    print("  the weight pass is a fixed ~10.8/23.7/13.8 ms per chunk, so tok/s = c / pass:")
    for c in (8, 16, 32, 64, 128, 256):
        print(f"  chunk {c:3d}: weight pass {w_floor:5.1f} ms floor -> "
              f"{c / (w_floor / 1000):6.0f} tok/s at 1.79 TB/s | "
              f"{c / (w_meas / 1000):6.0f} tok/s at 814 GB/s | "
              f"{c / (w_gate / 1000):6.0f} tok/s at 1.4 TB/s")
    print()

    print("block count (gemm_nvfp4_tma: WG_RPB=64 rows a block, all 8 tokens in the block):")
    tiles = sum((r + 63) // 64 for _, _, r in SHAPES)
    print(f"  chunk  8: {tiles} row-tile blocks a layer call (5 projections), "
          f"{tiles * LAYER_CALLS} blocks a chunk")
    # a 64-token chunk with NT=2 (16 tokens a block) needs 4 token-tile blocks a row tile
    for nt, per in ((2, 16), (4, 32), (8, 64)):
        tt = (64 + per - 1) // per
        print(f"  chunk 64 (NT={nt}, {per} tokens a block): {tiles * tt} blocks a layer call, "
              f"{tiles * tt * LAYER_CALLS} a chunk -- the same weight bytes, {tt}x the blocks")
    print()

    print("L2: one row tile's 64-token chunk of codes =")
    k = 6656
    tile = 64 * (k // 2) + 64 * (k // 16)
    print(f"  64 rows x K=6656: codes 64x3328 B + scales 64x416 B = {tile / 1e3:.0f} KB")
    print(f"  a 64-token chunk's 8 token tiles x that = {tile * 8 / 1e6:.2f} MB "
          f"(L2 is ~96 MB -> the row tile's codes stay resident across its 8 token-tile blocks)")
    print()

    print("registers / shared (from the 8.82 kernel and the 8.84 study):")
    print("  NT=1 (shipped w4a16): 192 regs, 38,916 B smem, 2 blocks/SM, 4-stage ring")
    print("  NT=2 (16 tokens, ST=3): 27,648 + 2x8 KB x = 44 KB -> 2 blocks/SM, ~70-90 regs")
    print("  NT=4 (32 tokens, ST=4): 36,864 + 2x16 KB = 68.8 KB -> 1 block/SM, ~55-70 regs")
    print("  NT=8 (64 tokens, CS=2): two warps split the columns (basalt nvfp4_wide(8))")
    print()

    print("P1 gate targets:")
    # one weight pass per chunk: chunk 64 pays the same weight bytes as chunk 8
    c64_ms = w_meas + ATTN_FULL_MS + ATTN_WIN_MS + ELEM_MS
    print(f"  chunk 64 at the 814 GB/s GEMM rate: one weight pass {w_meas:.1f} ms "
          f"+ attn/elem -> {c64_ms:.1f} ms -> {64 / (c64_ms / 1000):.0f} tok/s")
    print(f"  the P1 bar is >= 600 tok/s (3.2x the 185 now) and the 1.79 TB/s floor "
          f"is {6200:.0f} tok/s")
    print(f"  chunk-64 GEMM time is ~1.0x the chunk-8 weight pass ({w_meas:.1f} ms) for 8x the")
    print(f"  tokens -- the weight read is the chunk's fixed cost; tok/s scales with chunk width\n")

    print("attention at chunk 64 (kv_attn_partial_m: 8 query rows a call, 8 warps = 8 positions):")
    print("  the shipped call serves 8 positions; chunk 64 = 8 such calls -> 17 x 8 = 136 calls,")
    print("  each reading the SAME 262K KV span again unless the block shares a tile over 64 rows")
    print(f"  -> at the shipped 698 us call: 136 x 698 us = {136 * 698 / 1000:.1f} ms (2x the 64-token")
    print(f"  weight pass, so it becomes the new bottleneck) vs {17 * 698 / 1000:.1f} ms at chunk 8.")
    print("  basalt's prompt geometry (gqa_prompt_f16.cuh: PNW=6, PROWS=96 = 6 positions x 16 heads (G=32/2), PBN=32)")
    print("  reads a 32-cell KV tile once per 16 query heads -> for chunk 64 the P1 attention is")
    print("  64/6 = 11 blocks per KV head (22 a call) instead of 1 (2), 11x the blocks but the same")
    print("  KV bytes per block: 11 x 6 positions share nothing, so 64 positions still read the span")
    print("  ~8x (one per 6-position tile...); the tile count is (64/6) x 2 kv heads per call.\n")

    print("an independent free win (lead's 9th-token candidate, priced from the same numbers):")
    # the 9th-token step is a 4-lane forward (step) after every chunk; at 262144 it is ~43 ms
    # at 8 positions it is one chunk-equivalent; measured step @262144 37.78 ms (8.83)
    print(f"  step @262144 (8.83): 37.78 ms. Every prefill iteration runs chunk (43.15 ms) + step: "
          f"~81 ms for 9 tokens = {9 / 0.081:.0f} tok/s -> skipping it when no lane decodes "
          f"gives {8 / 0.04315:.0f} tok/s (1.7-1.9x at 262K)")


if __name__ == "__main__":
    main()
