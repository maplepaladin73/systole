#!/usr/bin/env python3
"""CPU-only probe (8.74): a warp-per-slice geometry for the prefill full-span attention.

The prefill full-span call is `kv_attn_partial_m` (shim.c), reachable through
`kv_attend_dev8` / `kv_attend_dev8_wrap`. Its block is one (kv head, group) of 256
threads whose *eight* warps are the *eight batch positions*: warp `pb` owns the 16 head
rows of position `pb` and the 64 KB Q tile (8 positions x 16 heads x 128 dims, split
f16 high/low) is staged into dynamic shared, so the block holds 69,760 B of shared and
runs 1 block/SM at ~123 registers a thread. That is the geometry 8.48 diagnosed as
latency-bound at 8 warps a SM (773-797 us a layer call at 262136 positions, 162-168
GB/s of the 1.69 TB/s ceiling) -- and the geometry the decode path left behind in
8.49, when `m4` (one position a lane, eight warps walk *every-eighth* 16-position tile
with their own online-softmax state and their own shared slice, `__syncwarp` only, Q
residency 8 KB a lane, 2 blocks/SM) measured 534-600 us on the same data.

This probe prices carrying the same construction to the prefill call. Be careful with
the bytes: `kv_attn_partial_m4` is a *four-lane* launch, so its 534 us is for
4 positions x 262144 positions of KV (4 x 134 MB = 537 MB read), while one prefill
call of eight positions reads the union span once (262136 x 512 B = 134 MB, the tile is
shared by the eight warps). The comparable figures are therefore:

  * m (prefill, 8 positions): 797 us for 134 MB  ->  162-168 GB/s  (8.47/8.72 record)
  * m4 (decode, 4 lanes):    534 us for 537 MB  ->  1005 GB/s     (8.49 bench, best point)
  * m4 through the engine:   771 us for 537 MB  ->  694 GB/s      (8.49 clamp sweep)

so the lever is not 534 us literally -- it is m4's *rate*, 694-1005 GB/s, measured on
the same int8 KV and the same split-f16 mma fragments. A prefill call at m4's rate
would be 134 MB / 694-1005 GB/s = 134-193 us, against m's 797 us.

  * The source tree's own numbers: m's shared (69760 B, 1 block/SM) and walk
    (`per = ceil(span/groups)`, tiles of 16 a block); m4's shared (41984 B static,
    2 blocks/SM at 256 threads) and walk (`ceil(per/128)` a warp).
  * The data floor: 134 MB / 1.69 TB/s = 79 us a call.
  * The price against the 8.72 measured chunk: 45.3 ms at 262144, 17 full-span calls
    (17 x 797 us = 13.6 ms = 30 % of the chunk).
  * The fold cost the m4 shape carries: `part8` grows a slot a warp, the fold walks
    8x the group slots; the 8.49 clamp sweep measured the total flat at 770-777 us
    across clamp 21..256, so the fold is not the limiter at these counts.

No GPU is touched: the 5090 was serving on port 8011 at the time (port 8011 listening,
~25.7 GB used), so this is all arithmetic over the source tree and PERFORMANCE.md.
"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SHIM = ROOT / "prototype" / "vendor" / "cuda" / "shim.c"
PERF = ROOT / "PERFORMANCE.md"

shim = SHIM.read_text()

# ---- constants, read out of the kernel bodies --------------------------------------
# m kernel dynamic shared: [0,32768) Q high, [32768,65536) Q low, [65536,69632) int8 tile, scales
M_SMEM = 69760
# m4 kernel static shared: 16*128 u16 qh + 16*128 u16 ql + 8*16*256 ktiles + 8*16 + 8*16 f32
M4_SMEM = (16 * 128 * 2) * 2 + 8 * 16 * 256 + (8 * 16 + 8 * 16) * 4   # 41984 B
assert M4_SMEM == 41984, M4_SMEM

SMS = 170
WAVE = 170          # kv_wave_groups() on this card (stored log: kv wave groups=170 sms=170)
CEIL_GBS = 1690.0   # the measured stream ceiling (shim.c comment: read_bench 1.69 TB/s)
CHUNK_MS = 45.3     # 8.72 measured batched chunk at 262144 (head_all)
GLOBAL_CALLS = 17   # forward_prefill: 17 full-span layer calls
SPAN = 262136       # the served last-batch span (npos0 = 262136)
COLS = 512          # 256 K bytes + 256 V bytes a position (2 kv heads)
CAP_GLOBAL = 262144
GROUP_GLOBAL = (CAP_GLOBAL + WAVE - 1) // WAVE   # 1543 positions = kv_wave_group_global(262144)
ALLOC_GLOBAL = (CAP_GLOBAL + GROUP_GLOBAL - 1) // GROUP_GLOBAL   # 170 groups = g_global
# stored calibrations (fourlane-s4-forward-evidence/attn-bign-m-s7j.log, attn-m4/bench4.log,
# attn-m4/clamp-sweep.log)
M_US = {85: 797.113, 170: 826.849}   # 85/170 groups, 8.47 record
M4_BENCH = {85: 534.1, 170: 553.6, 340: 600.2}   # 4 lanes x 262144, 537 MB read
M4_GBS = 1005.2                                   # bench best point
M4_ENGINE_US = 771.1                             # clamp sweep, engine pair (partial+fold)
M4_ENGINE_GBS = 696.2
WINDOW_US = 38.6   # 8.73 lead sweep: kv_attn_batch_m_wrap, 2048 ring, 32 groups

def m_walk(span, groups):
    per = (span + groups - 1) // groups
    return per, (per + 15) // 16

print("== 1. the shipped m kernel at 262136 positions (2 kv heads, %d groups allocated; group size %d) ==" % (ALLOC_GLOBAL, GROUP_GLOBAL))
print("   dynamic shared %d B -> 1 block/SM at ~123 regs (8.24); 256 threads, warp = one batch position" % M_SMEM)
print("   grid: x = 2 kv heads, y = groups -> 2*groups blocks")
print("%8s %10s %8s %8s %8s %10s" % ("groups", "per", "tiles", "blocks", "waves", "wave(170)"))
for g in (85, 170, 256, ALLOC_GLOBAL):
    per, tiles = m_walk(SPAN, g)
    blocks = 2 * g
    print("%8d %10d %8d %8d %8.2f %10s" % (g, per, tiles, blocks, blocks / SMS,
                                            "served" if g == ALLOC_GLOBAL else "bench"))
print("   stored: groups 85 -> 797.1 us; 170 -> 826.8 us; 128 -> 1054.5; 256 -> 1088.4")
print()

print("== 2. the m4 geometry (8.49, decode) ===========================================")
print("   static shared: %d B (Q 2 x 16x128 u16 = 8 KB, 8 tile slices 32 KB, scales 1 KB)" % M4_SMEM)
print("   -> 2 blocks/SM at 256 threads (%d B x 2 = %d B <= 100 KB sm_120)" % (M4_SMEM, M4_SMEM * 2))
print("   grid: x = 8 (4 lanes x 2 kv heads), y = widest groups; a warp walks every-eighth tile")
print("   -> tiles a warp = ceil(per/16/8) = ceil(per/128)")
print("%8s %10s %12s %8s %10s %10s" % ("groups", "per", "tiles a warp", "blocks", "waves", "blocks/SM"))
for g in (85, 170, 340):
    per = (CAP_GLOBAL + g - 1) // g
    tw = (per + 127) // 128
    blocks = 8 * g
    print("%8d %10d %12d %8d %10.2f %10.2f" % (g, per, tw, blocks, blocks / SMS, blocks / (2 * SMS)))
print("   stored sweep: 85 -> 534.1 us, 170 -> 553.6, 340 -> 600.2 (4 x 262144 positions = 537 MB)")
print("   -> %.0f-%.0f GB/s; through the engine (partial+fold) %.1f us = %.0f GB/s"
      % (537 / 0.5341, 537 / 0.6002, M4_ENGINE_US, M4_ENGINE_GBS))
print()

print("== 3. the warp-per-slice block carried to the prefill call (8 positions) ======")
print("   the m block:     8 warps = the 8 batch positions; 1 warp walks every tile of the group")
print("   the m4 block:    8 warps = 8 slices of the group's span; every-eighth tile a warp")
print("   -> a prefill warp-per-slice call (m8): grid (2 kv heads, groups), 256 threads,")
print("      8 warps walk every-eighth 16-position tile of the union span; Q is 16 head rows")
print("      in shared (8 KB), the eight positions share the tile (the m staging's own layout)")
print("      so the read is 134 MB a call, unchanged.")
print()
print("   the walk per warp at the shipped group counts:")
print("%8s %10s %14s %14s %10s" % ("groups", "per", "tiles (m)", "tiles (m8)", "speedup"))
for g in (85, 170, 256):
    per, tiles = m_walk(SPAN, g)
    tw = (per + 127) // 128
    print("%8d %10d %14d %14d %10.1f x" % (g, per, tiles, tw, tiles / tw))
print()

print("== 4. price against the 8.72 measured chunk: %.1f ms at 262144 =================" % CHUNK_MS)
print("   the served global layer allocates group_global = ceil(262144/170) = %d positions ->" % GROUP_GLOBAL)
print("   g_global = %d groups; kv_span_groups(170, 262136) = 170 (past 12288 the table returns" % ALLOC_GLOBAL)
print("   the allocation).  So the served full-span call runs at 170 groups = 340 blocks = 2.00")
print("   waves, the stored 826.8 us: 17 x 826.8 us = %.1f ms (%.0f %% of the chunk)."
      % (17 * M_US[170] / 1000, 100 * 17 * M_US[170] / 1000 / CHUNK_MS))
print("   the 85-group 797.1 us is the bench's best point (s7j allocates 2048 groups); a")
print("   served-shape reading is the 826.8 us above.")
data_mb = SPAN * COLS / 1e6   # MB (134.2)
data_gb = SPAN * COLS / 1e9   # GB (0.1342)
floor_us = data_mb / CEIL_GBS * 1e3
print("   the data floor: %.1f MB a call / %.0f GB/s = %.0f us; 17 calls = %.1f ms"
      % (data_mb, CEIL_GBS, floor_us, 17 * floor_us / 1000))
print("   the m kernel's measured rate: %.1f MB / 826.8 us = %.0f GB/s; / 797.1 us = %.0f GB/s"
      % (data_mb, data_gb / (M_US[170] / 1e6), data_gb / (M_US[85] / 1e6)))
print("   the m4 kernel's measured rate on the same int8 KV and the same split-f16 mma fragments:")
print("     bench best  %.0f GB/s (534 us for 4 lanes x 262144 = 537 MB)" % M4_GBS)
print("     engine pair %.0f GB/s (771 us for 537 MB, partial+fold)" % M4_ENGINE_GBS)
print("   at the m4 measured rates a 134.2 MB prefill call would cost:")
for label, gbs in (("bench best", M4_GBS), ("engine pair", M4_ENGINE_GBS)):
    us = data_mb / gbs * 1e3
    save = 17 * (M_US[170] - us) / 1000
    print("     %-12s %.0f GB/s -> %.0f us a call, 17 calls = %.1f ms, saving %.1f ms = %.1f %% of the chunk"
          % (label, gbs, us, 17 * us / 1000, save, 100 * save / CHUNK_MS))
print("   the conservative bracket is the engine pair at the served 170-group m: 826.8 -> 193 us")
print("   = %.1f ms saved = %.1f %% of the 45.3 ms chunk." % (17 * (M_US[170] - data_mb / M4_ENGINE_GBS * 1e3) / 1000,
      100 * 17 * (M_US[170] - data_mb / M4_ENGINE_GBS * 1e3) / 1000 / CHUNK_MS))
print()

print("== 5. the fold the m4 shape carries (part8 grows a slot a warp) ===============")
for g in (85, 170, 256):
    base = 32 * g * 130 * 4 / 1e6
    x8 = 32 * g * 8 * 130 * 4 / 1e6
    print("   groups %3d: shipped part8 (per lane) %.1f MB; 8-slice part8 %.1f MB" % (g, base, x8))
print("   Note part8 is already 8x the single-position table (PREFILL_K slots, one a position);")
print("   the m4 shape needs 8 slots a group a position = 64 slots, a further 8x (11-23 MB).")
print("   The 8.49 clamp sweep measured the engine pair (partial+fold) FLAT 770-777 us across")
print("   clamp 21..256, so the fold does not eat the win at these counts; the m call's own")
print("   combine is one launch (32*8 blocks) in the same 826.8 us.")
print()

print("== 6. the wrapped windowed call (8.73 lead sweep, measured) ===================")
print("   kv_attn_batch_m_wrap, 2048 ring, 32 groups: %.1f us a call; 51 calls = %.1f ms (%.1f %% of the chunk)"
      % (WINDOW_US, 51 * WINDOW_US / 1000, 100 * 51 * WINDOW_US / 1000 / CHUNK_MS))
print("   the same warp-per-slice shape at 2055 span, 32 groups -> per 65, tiles a warp 1")
print("   (against the m block's 5); but 64 blocks is 0.376 wave, so occupancy, not the walk,")
print("   is the constraint there. The whole windowed slice is %.1f ms; even a 4x cut is"
      % (51 * WINDOW_US / 1000))
print("   at most %.1f ms (%.1f %% of the chunk) -- a ceiling, not a promise."
      % (51 * WINDOW_US / 1000, 100 * 51 * WINDOW_US / 1000 / CHUNK_MS))
print()

print("== 7. the GPU gate (zz_s7r_warpattn.blood) ===================================")
print("   parity: the m8 slice-fold against the shipped m answer at the s7j fixture span,")
print("     against the 0.05 attention-output bound zz_s7j_bign uses (the m4 precedent:")
print("     bench worst 0.00893, zz_s7k fixture worst 1.2e-07).")
print("   rate: kv_attn_partial_m at 262136 vs the warp-per-slice block (same bytes, 134 MB);")
print("     then through the engine: the batched chunk at 262144 against 45.3 ms (head_all).")
print("   shape to gate: grid (2, groups) 256 threads, 8 warps a block, each warp every-eighth")
print("     tile, Q 8 KB a block, static shared ~42 KB -> 2 blocks/SM.")
