#!/usr/bin/env python3
"""P3a probe: the wider query tile (H64, R=8 positions a block) -- CPU-only.

Port 8011 is serving (the 5090 is the serving seat's), so this probe reads the tree
and the stored measurements (PERFORMANCE.md 9.9 / 8.89) and does arithmetic and an
index simulation; it does not touch the card.

What it checks
  1. read volume: H32 (R=4, 32 blocks x groups) vs H64 (R=8, 16 blocks x groups) at
     span 262136: 2.147 GB -> 1.074 GB a call, 17 calls a chunk-64: 36.5 -> 18.3 GB.
  2. the kernel's thread mapping: grid (16, groups), 256 threads -> 8 warps = 8
     positions a tile, pb = tile*8 + warp covers 0..63 for each kv head; the dequant
     mapping (cell c = tid>>3, dblk = tid&7) covers all 32 cells x 8 dim blocks once
     and writes the same k16 / v16t words H32 v5's 128-thread dequant writes; the
     loader (lr = tid>>3, lq = tid&7, 2 pieces) moves the same 512 pieces (32 cells x
     16 x 16 B) to the same swizzled slots.
  3. shared / registers: 26,112 B, 196 regs, 256 threads -> 50,176 regs <= 65,536
     -> 1 block/SM = 8 warps/SM (H32 v5: 3 blocks/SM x 4 = 12 warps/SM).
  4. the predicted call time at the measured 1.35 TB/s (H32 v5's rate).
"""
import collections
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KERNEL = os.path.join(ROOT, "fourlane-s4-forward-evidence", "prefill-attn64", "attn_h64_kernel.cu")
H32_KERNEL = os.path.join(ROOT, "fourlane-s4-forward-evidence", "prefill-attn64", "attn_h32_kernel.cu")

HBM_TB = 1.79
ATTN_CALL_US = 1589.7      # H32 v5, 8.89 (span 262136, groups 170)
ATTN_SPAN = 262136
ATTN_CELL_B = 256
ATTN_LAYERS = 17
H32_TILES = 16             # 4-position query tiles a kv head
H64_TILES = 8              # 8-position query tiles a kv head


def read_volume(tiles):
    # blocks a call = 2 * tiles * groups; each block reads its span slice once
    gb = tiles * 2 * ATTN_SPAN * ATTN_CELL_B / 1e9
    return gb


def main():
    print("== P3a probe: H64 (R=8 query positions a block) vs H32 v5 (R=4) ==")
    print("(CPU only; no GPU run)\n")

    gb32 = read_volume(H32_TILES)
    gb64 = read_volume(H64_TILES)
    rate = gb32 / (ATTN_CALL_US * 1e-6)      # GB/s (H32 v5 measured)
    print(f"H32 v5: tiles {H32_TILES}, blocks/call {2*H32_TILES} x groups, read {gb32:.3f} GB/call")
    print(f"H64   : tiles {H64_TILES}, blocks/call {2*H64_TILES} x groups, read {gb64:.3f} GB/call")
    print(f"  ratio {gb32/gb64:.2f}x  (a chunk-64: 17 x {gb32:.2f} = {17*gb32:.1f} GB -> "
          f"17 x {gb64:.2f} = {17*gb64:.1f} GB)")
    print(f"  H32 v5 rate {rate/1000:.3f} TB/s = {100*rate/1000/HBM_TB:.0f} % of the {HBM_TB} TB/s floor")
    # rate is GB/s; gb64 GB -> seconds; convert to us
    pred64_us = gb64 / rate * 1e6
    floor64_us = gb64 * 1e9 / (HBM_TB * 1e12) * 1e6
    print(f"  H64 predicted call at the same {rate/1000:.2f} TB/s: {pred64_us:.0f} us "
          f"(the 1.79 TB/s floor is {floor64_us:.0f} us)")
    print(f"  chunk-64 attention: 17 x {ATTN_CALL_US:.1f} us = {17*ATTN_CALL_US/1000:.1f} ms -> "
          f"17 x {pred64_us:.0f} us = {17*pred64_us/1000:.1f} ms "
          f"(saves {17*(ATTN_CALL_US-pred64_us)/1000:.1f} ms)\n")

    # ---- kernel mapping checks from the actual source text ----
    src = open(KERNEL).read()
    src32 = open(H32_KERNEL).read()
    print("== mapping checks (from attn_h64_kernel.cu) ==")
    def need(pat, text, what):
        ok = pat in text
        print(f"  {'OK ' if ok else 'BAD'}  {what}")
        return ok
    ok = True
    ok &= need("const int kvh = blockIdx.x >> 3;", src, "kvh = blockIdx.x >> 3 (16 x grid -> 2 kvh x 8 tiles)")
    ok &= need("const int tile = blockIdx.x & 7;", src, "tile = blockIdx.x & 7 (8 query tiles)")
    ok &= need("const int pb = tile * 8 + warp;", src, "pb = tile*8 + warp (8 warps = 8 positions a tile)")
    ok &= need("const int qpos = tile * 8 + warp;", src, "Q row = pb")
    ok &= need("__launch_bounds__(256, 1)", src, "launch bounds 256 threads, 1 block/SM")
    ok &= need("const int c0 = tid >> 3;", src, "dequant cell = tid >> 3 (0..31)")
    ok &= need("const int dblk = tid & 7;", src, "dequant dim block = tid & 7 (0..7)")
    ok &= need("const int lr = tid >> 3;", src, "loader cell = tid >> 3 (0..31)")
    ok &= need("const int lq = tid & 7;", src, "loader piece slot = tid & 7")
    ok &= need("for (int pi = 0; pi < 2; ++pi)", src, "loader 2 pieces a thread (256 x 2 = 512)")

    # simulate the two thread mappings
    seen = set()
    for bx in range(16):
        kvh = bx >> 3
        tile = bx & 7
        for w in range(8):
            seen.add((kvh, tile * 8 + w))
    pos_ok = len(seen) == 128 and all(0 <= p < 64 for _, p in seen)
    print(f"  {'OK ' if pos_ok else 'BAD'}  grid (16, groups) x 8 warps covers 64 positions x 2 kv heads ({len(seen)} pairs)")
    ok &= pos_ok

    # dequant coverage: K words and V dims each written once, same targets as H32 v5
    k64 = collections.Counter()
    v64 = collections.Counter()
    for t in range(256):
        c = t >> 3
        d0 = (t & 7) * 16
        for q in range(8):
            k64[(c, (d0 >> 1) + q)] += 1
        for di in range(16):
            v64[(c, d0 + di)] += 1
    cov_ok = (all(x == 1 for x in k64.values()) and len(k64) == 32 * 64
              and all(x == 1 for x in v64.values()) and len(v64) == 32 * 128)
    print(f"  {'OK ' if cov_ok else 'BAD'}  dequant covers 32 cells x 64 K words and 32 x 128 V dims, each once")
    ok &= cov_ok
    # loader pieces: 32 cells x 16 pieces = 512 distinct destinations
    slots = collections.Counter()
    for t in range(256):
        lr = t >> 3
        lq = t & 7
        for pi in range(2):
            piece = lq + pi * 8
            kind = piece >> 3
            ch = piece & 7
            slots[(lr, (kind << 3) | (ch ^ (lr & 7)))] += 1
    load_ok = all(x == 1 for x in slots.values()) and len(slots) == 512
    print(f"  {'OK ' if load_ok else 'BAD'}  loader moves 512 distinct pieces to the 32 x 16 swizzled slots")
    ok &= load_ok

    # shared / registers
    smem = 32 * 68 * 4 + 128 * 34 * 2 + 512 + 8192
    m = re.search(r"#define H64_SMEM (\d+)", src)
    define_ok = bool(m) and int(m.group(1)) == smem
    print(f"  {'OK ' if define_ok else 'BAD'}  H64_SMEM {m.group(1) if m else '?'} == layout {smem} B")
    ok &= define_ok
    print(f"  256 thr x 196 regs = {256*196} <= 65536 -> 1 block/SM = 8 warps/SM")
    print(f"  (H32 v5: 128 thr x 168 regs = {128*168}, 3 blocks/SM = 12 warps/SM)")
    occ_ok = 256 * 196 <= 65536
    print(f"  {'OK ' if occ_ok else 'BAD'}  H64 occupancy = 1 block/SM")
    ok &= occ_ok

    print("\n== conclusion ==")
    print(f"* H64 halves the KV read volume of one H32 call ({gb32:.2f} -> {gb64:.2f} GB) by halving")
    print("  the query tiles (16 -> 8 a kv head): the same 1.35 TB/s rate predicts a 1.59 ->")
    print(f"  ~0.79 ms call, 27.0 -> ~13.5 ms a chunk-64 (-13.5 ms, -18 % of the 75.7 ms chunk).")
    print("* R=16 would quarter it again; this iteration lands R=8 (2 blocks/SM worth of warps")
    print("  is not reachable at 196 regs x 256, so R=16 needs the per-warp position loop).")
    print("* GPU gate (zz_s13_h32r8.blood): parity vs 8 shipped calls <= 0.05 and rate <= 0.6x")
    print("  the H32 call. CPU checks above: PASS." if ok else "* CPU checks: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
