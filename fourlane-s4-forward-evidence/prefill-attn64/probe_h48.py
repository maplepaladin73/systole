#!/usr/bin/env python3
"""P3a v7 probe: the H48 (R=6 query positions a block, 192 threads) geometry -- CPU-only.

Port 8011 is serving (the 5090 is the serving seat's), so this probe reads the tree
and the stored measurements (PERFORMANCE.md 9.9 / 9.11) and does arithmetic and an
index simulation; it does not touch the card.

What it checks
  1. read volume: H32 (R=4, 32 blocks x groups) vs H48 (R=6, 22 blocks x groups) at
     span 262136: 2.147 GB -> 1.476 GB a call (0.6875x), 17 calls a chunk-64:
     36.5 -> 25.1 GB.
  2. the kernel's thread mapping: grid (22, groups), 192 threads -> 6 warps = 6
     positions a tile, pb = tile*6 + warp covers 0..65 (11 tiles x 2 kv heads),
     with positions 64,65 dead (guarded by live_row = pb < nbatch && pb < 64);
     the dequant strided loop (i = tid; i < 256; i += 192) covers all 32 cells x 8
     dim blocks once; the loader strided loop (i = tid; i < 512; i += 192) covers
     all 512 16-B pieces once, with scale loads only at piece == 0 (32 cells).
  3. shared / registers: 26,112 B, 163 regs (ptxas sm_120 under __launch_bounds__
     (192, 2)) -> 192 x 163 = 31,296 regs -> 2 blocks/SM = 12 warps/SM.
  4. the predicted call time at H32's measured 1.38 TB/s (9.11) vs H32's 1554.5 us.
"""
import collections
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KERNEL = os.path.join(ROOT, "fourlane-s4-forward-evidence", "prefill-attn64", "attn_h48_kernel.cu")

HBM_TB = 1.79
ATTN_CALL_US = 1554.5      # H32 v5, 9.11 gate (span 262136, groups 170)
ATTN_SPAN = 262136
ATTN_CELL_B = 256
ATTN_LAYERS = 17
H32_TILES = 16             # 4-position query tiles a kv head
H48_TILES = 11             # 6-position query tiles a kv head (ceil(64/6))


def read_volume(tiles):
    return tiles * 2 * ATTN_SPAN * ATTN_CELL_B / 1e9   # GB


def main():
    print("== P3a v7 probe: H48 (R=6 query positions a block, 192 threads) vs H32 v5 (R=4) ==")
    print("(CPU only; no GPU run)\n")

    gb32 = read_volume(H32_TILES)
    gb48 = read_volume(H48_TILES)
    rate = gb32 / (ATTN_CALL_US * 1e-6)       # GB/s (H32 measured)
    print(f"H32 v5: tiles {H32_TILES}, blocks/call {2*H32_TILES} x groups, read {gb32:.3f} GB/call")
    print(f"H48   : tiles {H48_TILES}, blocks/call {2*H48_TILES} x groups, read {gb48:.3f} GB/call")
    print(f"  ratio {gb32/gb48:.4f}x  (a chunk-64: 17 x {gb32:.2f} = {17*gb32:.1f} GB -> "
          f"17 x {gb48:.2f} = {17*gb48:.1f} GB)")
    print(f"  H32 v5 rate {rate/1000:.3f} TB/s = {100*rate/1000/HBM_TB:.0f} % of the {HBM_TB} TB/s floor")
    pred48_us = gb48 / rate * 1e6
    floor48_us = gb48 * 1e9 / (HBM_TB * 1e12) * 1e6
    print(f"  H48 predicted call at the same {rate/1000:.2f} TB/s: {pred48_us:.0f} us "
          f"(the 1.79 TB/s floor is {floor48_us:.0f} us); ratio to H32 {pred48_us/ATTN_CALL_US:.3f}")
    print(f"  chunk-64 attention: 17 x {ATTN_CALL_US:.1f} us = {17*ATTN_CALL_US/1000:.1f} ms -> "
          f"17 x {pred48_us:.0f} us = {17*pred48_us/1000:.1f} ms "
          f"(saves {17*(ATTN_CALL_US-pred48_us)/1000:.1f} ms)\n")

    # ---- kernel mapping checks from the actual source text ----
    src = open(KERNEL).read()
    print("== mapping checks (from attn_h48_kernel.cu) ==")
    def need(pat, text, what):
        ok = pat in text
        print(f"  {'OK ' if ok else 'BAD'}  {what}")
        return ok
    ok = True
    ok &= need("const int kvh = blockIdx.x / 11;", src, "kvh = blockIdx.x / 11 (22 x grid -> 2 kvh x 11 tiles)")
    ok &= need("const int tile = blockIdx.x - kvh * 11;", src, "tile = blockIdx.x - kvh*11 (11 query tiles)")
    ok &= need("const int pb = tile * 6 + warp;", src, "pb = tile*6 + warp (6 warps = 6 positions a tile)")
    ok &= need("const bool live_row = (pb < (int) nbatch) && (pb < 64);", src,
               "live_row = pb < nbatch && pb < 64 (tile 10 warps 4,5 dead)")
    ok &= need("if (live_row) {", src, "Q load and epilogue guarded by live_row")
    ok &= need("if (live_row && my_live > 0) {", src, "compute guarded by live_row")
    ok &= need("__launch_bounds__(192, 2)", src, "launch bounds 192 threads, 2 blocks/SM")
    ok &= need("for (int i = tid; i < 512; i += 192)", src, "loader strided loop over 192 threads")
    ok &= need("const int i = tid + it * 192;", src, "dequant task i = tid + it*192 (2 iters, i<256)")
    ok &= need("if (i >= 256) break;", src, "dequant loop breaks past 256 tasks")
    ok &= need("if (piece == 0)", src, "scale load once a cell")

    # simulate the warp/position mapping
    pos = set()
    for bx in range(22):
        kvh = bx // 11
        tile = bx - kvh * 11
        for w in range(6):
            pos.add((kvh, tile * 6 + w))
    live = [p for _, p in pos if p < 64]
    pos_ok = len(pos) == 132 and len(live) == 128 and max(p for _, p in pos) == 65
    print(f"  {'OK ' if pos_ok else 'BAD'}  grid (22, groups) x 6 warps covers 64 positions x 2 kv heads "
          f"+ 4 dead warps (pairs {len(pos)}, live {len(live)})")
    ok &= pos_ok

    # dequant coverage
    seen2 = collections.Counter()
    for t in range(192):
        for i in range(t, 256, 192):
            seen2[(i >> 3, i & 7)] += 1
    cov_ok = len(seen2) == 256 and all(x == 1 for x in seen2.values())
    print(f"  {'OK ' if cov_ok else 'BAD'}  dequant covers 32 cells x 8 dim blocks, each once")
    ok &= cov_ok

    # loader coverage incl. swizzled destination slots and scale cells
    seen = collections.Counter()
    sc = collections.Counter()
    for t in range(192):
        for i in range(t, 512, 192):
            lr = i >> 4
            piece = i & 15
            kind = piece >> 3
            ch = piece & 7
            seen[(lr, (kind << 3) | (ch ^ (lr & 7)))] += 1
            if piece == 0:
                sc[lr] += 1
    load_ok = (len(seen) == 512 and all(x == 1 for x in seen.values())
               and len(sc) == 32 and all(x == 1 for x in sc.values()))
    print(f"  {'OK ' if load_ok else 'BAD'}  loader moves 512 distinct pieces to the 32 x 16 swizzled slots; "
          f"scales 32 cells once")
    ok &= load_ok

    # shared / registers
    smem = 32 * 68 * 4 + 128 * 34 * 2 + 512 + 8192
    m = re.search(r"#define H48_SMEM (\d+)", src)
    define_ok = bool(m) and int(m.group(1)) == smem
    print(f"  {'OK ' if define_ok else 'BAD'}  H48_SMEM {m.group(1) if m else '?'} == layout {smem} B")
    ok &= define_ok
    print(f"  192 thr x 163 regs = {192*163} <= 65,536/2 -> 2 blocks/SM = 12 warps/SM (H32's occupancy)")
    occ_ok = 192 * 163 * 2 <= 65536 and 2 * smem <= 100 * 1024
    print(f"  {'OK ' if occ_ok else 'BAD'}  H48 occupancy = 2 blocks/SM (regs + 100 KB smem cap)")
    ok &= occ_ok

    print("\n== conclusion ==")
    print(f"* H48 reads {gb48:.2f} GB a call (0.6875x H32's {gb32:.2f} GB) at the same 12 warps/SM:")
    print(f"  predicts {pred48_us:.0f} us vs H32's {ATTN_CALL_US:.0f} us (ratio {pred48_us/ATTN_CALL_US:.2f}),")
    print(f"  17 calls a chunk-64: {17*ATTN_CALL_US/1000:.1f} -> {17*pred48_us/1000:.1f} ms.")
    print("* GPU gate (zz_s14_h48_attn.blood): parity vs 8 shipped calls <= 0.05 and H48 vs H32 <= 0.05,")
    print("  rate H48 <= 0.8x H32. CPU checks above: " + ("PASS." if ok else "FAIL."))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
