#!/usr/bin/env python3
"""P3 probe: the prefill attention's KV-read volume, and what a wider query tile buys.

CPU only (port 8011 was serving, the 5090 held > 25 GB), so this probe reads the
tree + stored measurements and does arithmetic; it does not touch the card.

The question.  The chunk-64 roofline (9.5) is weights ~30 ms, H32 attention
~20 ms, elementwise/launch ~33 ms.  But the H32 attention's 27.0 ms is not a
latency story: the kernel's grid is 32 blocks x groups (16 query tiles of 4
positions x 2 kv heads), and **every query tile re-reads the whole span**.
At span 262136 and 256 B a cell, one H32 call reads

    16 tiles x 2 kvh x 262136 cells x 256 B = 2.147 GB,

and at the measured 1,589.7 us/call that is 1.35 TB/s -- 75 % of the card's
1.79 TB/s floor (1.20 ms).  So attention is already at the bandwidth floor for
its *read volume*; the volume itself is the gap (16x the cache, once per
4-position tile).

The lever this prices: a wider query tile per block (R positions served by one
KV sweep instead of 4).  Basalt's prompt kernel takes PROWS = 96
(6 warps x 16 rows, gqa_prompt_f16.cuh:24) instead of 4.
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

HBM_TB = 1.79
# measured
ATTN_CALL_US = 1589.7            # H32 v5, 8.89; span 262136, groups 170
ATTN_CALL_TILES = 16             # 4-position query tiles, 2 kv heads
ATTN_SPAN = 262136
ATTN_CELL_B = 256                # int8 K|V cell; KV4 is 288 B (P2)
ATTN_ROWS_PER_TILE = 4
ATTN_LAYERS = 17
CHUNK64_MS = 75.7                # 9.1b, cap 256, head_all=false
CHUNK64_TOK = 64.0
WEIGHT_GBS = 624.0               # p64 at 64 tokens, 8.86d gate
W4A16_GBS = 1400.0               # 8.82 gate
SHAPES = [("attn qgkv", 6656, 8704), ("attn output", 6656, 4096),
          ("ffn gate", 6656, 19968), ("ffn up", 6656, 19968),
          ("ffn down", 19968, 6656)]
def wbytes(cols, rows):
    return rows * (cols // 2) + rows * (cols // 16)
LAYER_CALLS = 68
W_CHUNK = sum(wbytes(c, r) for _, c, r in SHAPES) * LAYER_CALLS + \
          202112 * (6656 // 2) + 202112 * (6656 // 16)

def main():
    print("== P3 probe: the attention KV-read volume, and a wider query tile ==")
    print("(CPU only; no GPU run)\n")

    w64 = W_CHUNK / (WEIGHT_GBS * 1e9) * 1e3
    a64 = ATTN_LAYERS * ATTN_CALL_US / 1000.0
    rest64 = CHUNK64_MS - w64 - a64
    print(f"chunk-64 operating point (9.1b): {CHUNK64_MS:.1f} ms = {CHUNK64_TOK/(CHUNK64_MS/1e3):.0f} tok/s")
    print(f"  weights  {w64:6.2f} ms   ({W_CHUNK/1e9:.2f} GB at {WEIGHT_GBS:.0f} GB/s; floor {W_CHUNK/1.79e12*1e3:.2f})")
    print(f"  attn     {a64:6.2f} ms   (17 x {ATTN_CALL_US:.1f} us)")
    print(f"  rest     {rest64:6.2f} ms\n")

    # the bytes one H32 call reads
    call_gb = ATTN_CALL_TILES * 2 * ATTN_SPAN * ATTN_CELL_B / 1e9
    rate = call_gb / (ATTN_CALL_US * 1e-6)  # GB/s
    floor_ms = call_gb / HBM_TB          # GB / (TB/s) = ms
    print(f"one H32 call reads {call_gb:.2f} GB "
          f"(16 query tiles x 2 kvh x {ATTN_SPAN} cells x {ATTN_CELL_B} B)")
    print(f"  at {ATTN_CALL_US} us = {rate/1000:.2f} TB/s = {100*rate/1000/HBM_TB:.0f} % of the "
          f"{HBM_TB} TB/s floor ({floor_ms:.2f} ms)")
    print(f"  a chunk-64 attention = 17 x {call_gb:.2f} GB = {17*call_gb:.1f} GB read for "
          f"2.4 GB of cache -> the {ATTN_CALL_TILES}x re-read\n")

    # what a wider query tile (R positions per tile, 16*4/R tiles) does to one call
    print("== per-call attention cost vs query tile width R ==")
    print("  R | tiles | bytes/call GB | floor ms | at same 1.35 TB/s | vs today")
    for r in (4, 8, 12, 16, 24, 32, 64):
        tiles = 64 // r
        gb = tiles * 2 * ATTN_SPAN * ATTN_CELL_B / 1e9
        fl = gb / HBM_TB
        pred = gb / rate * 1e3
        print(f"  {r:2d} | {tiles:5d} | {gb:11.2f} | {fl:8.2f} | {pred:16.2f} | "
              f"{(ATTN_CALL_US/1000.0)/pred:5.2f}x")
    print(f"\n  (today's H32: R = {ATTN_ROWS_PER_TILE}; basalt PROWS = 96 -> ~96 rows a block.)")

    # chunk width: weight pass amortised, attention volume scales with sweep count
    print("\n== chunk C with today's kernels (H32 R=4, p64 at 624 GB/s) ==")
    def model(c, r_rows, w_gbs):
        w = W_CHUNK / (w_gbs * 1e9) * 1e3
        # a query tile of R rows covers R positions of the chunk reading the span
        # once; a chunk needs ceil(c/R) tiles a layer
        tiles = (c + r_rows - 1) // r_rows
        gb = tiles * 2 * ATTN_SPAN * ATTN_CELL_B / 1e9
        a = ATTN_LAYERS * gb / rate * 1e3
        rest = rest64 * (c / 64.0)
        return w, a, rest, w + a + rest
    print("  C | weight  attn     rest   total    tok/s")
    for c in (64, 128, 256, 512):
        w, a, rest, tot = model(c, 4, WEIGHT_GBS)
        print(f"  {c:4d} | {w:6.2f}  {a:6.2f}  {rest:6.2f}  {tot:7.2f}  {c/(tot/1e3):7.0f}")

    print("\n== chunk C with a wide query tile (R = C) and a wide weight kernel (1.4 TB/s) ==")
    print("  C | weight  attn     rest   total    tok/s")
    for c in (64, 128, 256, 512):
        w, a, rest, tot = model(c, c, W4A16_GBS)
        print(f"  {c:4d} | {w:6.2f}  {a:6.2f}  {rest:6.2f}  {tot:7.2f}  {c/(tot/1e3):7.0f}")

    print("\n== the conclusion ==")
    print(f"* attention at chunk-64 is {17*call_gb:.1f} GB of KV reads at {rate/1000:.2f} TB/s = {100*rate/1000/HBM_TB:.0f} % of HBM:")
    print("  it is a bandwidth-floor problem of its own making (16x re-read), not a")
    print("  latency problem; the fix is a wider query tile (R > 4), not a faster kernel.")
    print("* weights at 624 GB/s (30.9 ms) are 2.9x the 10.8 ms floor: a wider chunk")
    print("  only amortises them if the SAME weight pass serves all C tokens (token")
    print("  tile width > 64), which needs a wider W4A16 kernel than p64's 64-token")
    print("  geometry; basalt's 256-token kernel is W4A4 block-scaled (8.38: dead on")
    print("  sm_120 numerics).")
    print("* P2 (KV4, 288/528 = 0.545x cell) cuts attention bytes by 45 % at the same")
    print("  R: 27.0 -> 14.7 ms a chunk-64 (PR #41, GPU gate pending).")
    print("* widening the query tile is the one lever that does not depend on P2 and")
    print("  does not need W4A4: R=16 (4x today) cuts one call's bytes 4x.")

if __name__ == "__main__":
    main()
