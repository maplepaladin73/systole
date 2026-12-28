#!/usr/bin/env python3
"""Price the P1b lever: the 64-position i8 prompt attention kernel (kv_attn_p64).

CPU only (port 8011 was serving, ~25.7 GB used on the 5090), so this probe
reads the tree and the stored measurements and does arithmetic; it does not
touch the card.

The question: at chunk 64 a full-span layer has 64 query positions x 2 kv heads
x 16 heads = 2048 query rows of 128 dims.  The shipped engine calls the
8-position batch kernel 8 times a layer (8 positions x 2 kv heads x 170 groups
blocks each), 17 full-span layers = 136 calls = 94.9 ms a chunk at 698 us a
call (8.76c, depth 4).  What does one 64-position call buy, at the same
arithmetic?

Measured inputs (PERFORMANCE.md 8.76c / 8.72):
  * chunk @262144, 8 positions, head_all, depth 4: 43.15 ms (8.76c).
  * full-span attention: 17 calls x 698.0 us = 11.87 ms; 170 groups, 8 warps a
    block, 256 threads, 73,984 B smem -> 1 block/SM (8 warps/SM), 125 regs,
    0 spills; 791 SASS a warp a 16-cell tile, 0.56 us issue floor vs 4.26 us
    measured a tile -> 13 % issue efficiency, LATENCY-bound at 8 warps/SM.
  * the kernel reads the KV span once per (kv head, group) and serves 8
    positions x 16 heads of that kv head from one block; a 64-position call
    serves 64 x 16 rows from the same block if the block is 64 rows wide, so the
    KV bytes are the SAME and only the occupancy / tile-sharing changes.

Geometry of the ported call (rows = positions x heads, heads fastest):
  * a 64-position query tile of one kv head is 64 x 16 = 1024 rows of 128 dims;
    a block of 4 warps = 64 rows = 4 positions x 16 heads (the smem Q is
    64 x 128 x 2 halves x 2 B = 32,768 B); 16 blocks a kv head x 2 kv heads =
    32 blocks a group-slice; x 170 groups = 5,440 blocks a layer call.
  * smem: 32,768 + DEPTH x 4,224 B = 49,664 B at DEPTH 4 -> 2 blocks/SM (100 KB
    cap), 8 warps/SM -> 8 warps/block x 2 = 16 warps/SM.  Twice the shipped
    kernel's warps in flight at the same per-warp latency -> issue throughput
    ~2x if the kernel stays latency-bound (Little's law: in-flight warps x
    per-warp rate).
  * or 8 positions x 16 heads = 128 rows a block as today (16,384 B Q, 2 blocks
    at DEPTH 8? no: 65,536 + 8 x 4,224 = 99,328: still 1 block) -- the win is
    the narrower block, not a wider one.
  * partials: the raw per-(position, head, group) table is 64 x 32 x groups x 130
    f32: 181 MB at 170 groups vs 22.6 MB for 8 positions (8x).  The combine is
    the shipped kv_attn_combine with nbatch=64 if the table is that wide; the
    scratch must be sized for PREFILL_K=64 (the 8-pos part8 is 22.6 MB now).
"""
import math

HBM_TB = 1.79
SMS = 170
SPAN = 262144
CHUNK = 64
FULL_SPAN_LAYERS = 17
DEPTH = 4
CALL_US = 698.0                 # 8.76c: 262136, 8 positions, 170 groups, depth 4
CHUNK_MS = 43.15
STAGE = 16 * 256 + 2 * 16 * 4   # 4,224 B one 16-cell KV tile stage
Q8_BYTES = 128 * 128 * 2 * 2    # shipped: 128 rows (8 pos x 16 heads) hi+lo f16
Q64_BYTES = 64 * 128 * 2 * 2    # ported: 64 rows (4 pos x 16 heads) hi+lo f16
SMEM_CAP = 102400


def main():
    print("== P1b: 64-position i8 prompt attention (kv_attn_p64) pricing ==\n")
    kv_layer = 2 * 2 * 128 * SPAN   # 2 kv heads x 2(K,V) x 128 B x span
    print(f"one full-span layer's KV data: {kv_layer/1e6:.0f} MB "
          f"-> {kv_layer/(HBM_TB*1e12)*1e6:.0f} us at {HBM_TB} TB/s")
    print(f"  (the 8-position call reads the same {kv_layer/1e6:.0f} MB: all 8")
    print(f"   positions share one tile; 8 calls a chunk-64 layer read it 1x a call,")
    print(f"   so the port also removes 7 of 8 KV re-reads of the span!)\n")

    shipped_layer_us = 8 * CALL_US
    print("shipped, chunk 64: 8 calls of the 8-position kernel a layer")
    print(f"  a layer  {shipped_layer_us/1000:.2f} ms; 17 layers "
          f"{shipped_layer_us*FULL_SPAN_LAYERS/1000:.1f} ms a chunk")
    print(f"  KV data read: 8 x {kv_layer/1e6:.0f} MB = {8*kv_layer/1e9:.2f} GB a layer")
    print(f"  (the shipped 8-pos chunk reads it once a call: 17 x {kv_layer/1e6:.0f} MB = "
          f"{17*kv_layer/1e9:.2f} GB)\n")

    # per-SM census from 8.76c
    blocks_ship = 2 * 170
    per_group = math.ceil((262136 / 170) / 16)
    tile_us = CALL_US / (blocks_ship / SMS) / per_group
    print("shipped call census:")
    print(f"  {blocks_ship} blocks = {blocks_ship/SMS:.2f} waves; "
          f"{per_group} tiles a block -> {tile_us:.2f} us a tile")
    print(f"  8.76c: 791 SASS/warp/tile, 8 warps/SM -> 0.56 us issue floor = "
          f"{0.56/tile_us*100:.0f} % issue efficiency (latency-bound)\n")

    print("ported 64-position call geometry (rows = positions x 16 heads, heads fast):")
    rows_kv = CHUNK * 16
    rows_blk = 64
    print(f"  {rows_kv} rows a kv head; {rows_blk}-row block (4 warps) = 4 positions x 16 heads")
    print(f"  {rows_kv//rows_blk} blocks a kv head x 2 = {2*rows_kv//rows_blk} blocks a group-slice")
    print(f"  x 170 groups = {170*2*rows_kv//rows_blk} blocks a layer call "
          f"(= {170*2*rows_kv//rows_blk/SMS:.1f} waves; the shipped call is 340 blocks = 2 waves)")
    for name, qb in (("shipped 128-row", Q8_BYTES), ("ported 64-row", Q64_BYTES)):
        for d in (1, 2, 4, 8):
            sm = qb + d * STAGE
            occ = SMEM_CAP // sm if sm <= SMEM_CAP else 0
            print(f"  {name}: Q {qb:6d} + {d} x {STAGE} = {sm:6d} B -> "
                  f"{occ} block/SM x {qb// (128*4)} warps = {occ*qb//(128*4)} warps/SM")
    print()

    print("the partial table (64 positions x 32 heads x groups x 130 f32):")
    for g in (85, 170, 256):
        p = CHUNK * 32 * g * 130 * 4
        print(f"  groups {g:3d}: {p/1e6:6.1f} MB  (the 8-pos part8 today: {p/8e6:5.1f} MB)")
    print()

    # latency-bound model: per-warp rate fixed, warps/SM x2 -> per-SM throughput x2.
    # also: the port halves the per-position mma work? NO: the 64 rows x 262144
    # cells work is 8x the 8-row work = the 8 calls' total.  Only occupancy and
    # the 8x-lower KV re-read change.
    print("predicted (same instruction count, 2 blocks/SM = 16 warps/SM):")
    lat = shipped_layer_us / 2
    print(f"  a 64-pos layer call: {shipped_layer_us:.0f} -> {lat:.0f} us (issue throughput x2)")
    print(f"  chunk-64 attention: 17 x {shipped_layer_us/1000:.2f} = "
          f"{shipped_layer_us*FULL_SPAN_LAYERS/1000:.1f} ms -> "
          f"{lat*FULL_SPAN_LAYERS/1000:.1f} ms")
    for w_ms in (14.3, 23.7):
        base = shipped_layer_us*FULL_SPAN_LAYERS/1000 + w_ms + 6.0
        half = lat*FULL_SPAN_LAYERS/1000 + w_ms + 6.0
        print(f"  with weights {w_ms:.1f} ms + rest 6 ms: {base:.0f} ms = {CHUNK/(base/1000):.0f} tok/s "
              f"-> {half:.0f} ms = {CHUNK/(half/1000):.0f} tok/s")
    print()
    print("caveats the price depends on:")
    print("  - the 64-row block must reach 2 blocks/SM: Q hi/lo 32,768 + DEPTH 4 x")
    print("    4,224 = 49,664 B <= 51,200 B; 125 regs x 128 threads x 2 blocks = 32,000")
    print("    <= 65,536 (ok); no spills.")
    print("  - the 8.76c census says 13 % issue efficiency is latency, not bytes: 340")
    print("    blocks x 4 stages x 4 KB = 11 MB in flight covers 6 us at 1.79 TB/s vs")
    print("    a 4.26 us tile, so the ring is NOT the wall -- the 8-warp/SM count is.")
    print("    The same conclusion as 8.76c: 'the walk is instruction/softmax bound'.")
    print("  - 8x the partials: 181 MB at 170 groups; sized as PREFILL_K x 32 x gmax x")
    print("    130 x 4 in the lane scratch (memory: 4 lanes x 181 MB = 724 MB -- the")
    print("    5090 has 32 GB, a chunk-64 lane holds 2.28 GB of KV x4... check with")
    print("    the lead: the 4-lane prefill path shares one chunk at a time).")


if __name__ == "__main__":
    main()
