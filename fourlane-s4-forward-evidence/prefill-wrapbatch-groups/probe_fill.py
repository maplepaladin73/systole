#!/usr/bin/env python3
"""CPU-only probe (8.73): the wrapped windowed batch attention's group count, re-priced.

8.72's wrapped arm (51 layer calls a chunk) calls `kv_attend_dev8_wrap`, which takes its group
count from `kv_span_groups(l.groups, min(npos0, cap))`.  `kv_wave_group_window(2048)` = 32
(measured wave 170), so a wrapped windowed layer allocates 32 and `kv_span_groups(32, 2048) =
min(64, 32) = 32`.  The call runs `kv_attn_partial_m` at grid (2 kv_heads, groups) = 64 blocks
of 256 threads with 69760 B dynamic shared -> 1 block/SM -> 0.376 wave of 170 SMs.

Correction of the first cut of this probe: it priced the group raise by scaling the wrapped
call's time with the tiles a block walks, from a "~185 us at 32 groups" figure it inferred by
subtracting 8.72's whole-chunk delta (-8.02 ms) from the 8.47 trace's interleaved attention
cost.  That is wrong twice over:

  * the 8.72 delta is a *changed* call -- snap + put8 + attend8_wrap replacing 8 x (put +
    attend) -- and it is the wrapped attention itself (8.47's trace: interleaved
    `kv_attn_partial` 41.9 us a call, `kv_attn_combine` 10.0 us an 8-position fold) that was
    replaced; the frozen 8.47 interleaved number does not belong to the 8.72 geometry;
  * the kernel's own walk is `per = ceil((span + 7) / groups)` and `begin = lo + grp * per`
    (shim.c, `kv_attn_partial_m`), so groups 85 / 128 are NOT faster by the tile count the
    first cut printed: span = 2048 + 7 = 2055, g = 32 -> per = 65 (5 tiles of 16), g = 85 ->
    per = 25 (2 tiles), g = 128 -> per = 17 (2 tiles).  The block cost is tile-quantized;
    the sweep that actually measured a 2048 window (zz_s7i_groups, 8.21) found the optimum
    at 64 groups (26.1 us) vs 32 (34.1 us), with the fold cost rising past that.

What this script does, from the shipped formulas and the stored calibrations only:

  1. the tree arithmetic: allocation, clamped table count, grid, wave, `per`, tiles a block;
  2. the 8.21 measured 2048-window sweep (32: 34.1 us, 64: 26.1, 128: 31.2, 256: 50.0) and
     the 8.72 chunk delta as the two independent bounds a 2048-window group raise can rest on;
  3. why `kv_attend_dev8_wrap`'s clamped table count is 32 at a wrapped windowed layer (the
     table's 2048 row is 64, clamped by the allocation) and what a raise costs in fold.

No GPU is touched: the 5090 was serving on port 8011 at the time (port 8011 listening, ~25.7
GB used), and this is all arithmetic over the source tree and PERFORMANCE.md.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
KV = ROOT / "prototype" / "glimmer_kv.blood"
SHIM = ROOT / "prototype" / "vendor" / "cuda" / "shim.c"

SMS = 170              # measured: kv wave groups=170 sms=170 occ=2 heads=2
M_SMEM = 69760         # BI_KV_M_SMEM, shim.c
KV_WINDOW = 2048       # KV_RING
N_HEAD_KV = 2          # kernel grid x
NBATCH = 8             # prefill positions a chunk
N_WINDOWED_CALLS = 51  # 8.71/8.72 corrected schedule: 51 windowed + 17 global = 68

# 8.21 zz_s7i_groups: 2048-position window sweep, one lane, kv_attn (the split scalar kernel).
# The m kernel's 262K sweep is 8.47's BIGN_M; there is no m-kernel 2048 sweep in the record.
S7I_WINDOW_US = {32: 34.1, 64: 26.1, 128: 31.2, 256: 50.0}

# 8.47 trace: interleaved windowed kv_attn_partial 41.9 us a call, kv_attn_combine 10.0 us at
# 32 groups; 68.6 us at 256 -> the fold's per-group slope.
TRACE_PARTIAL_US = 41.9
TRACE_COMBINE_32_US = 10.0
TRACE_COMBINE_256_US = 68.6

CHUNK_8_70_MS = 53.32
CHUNK_8_72_MS = 45.30


def span_groups(allocated, span):
    """glimmer_kv.blood kv_span_groups."""
    if span <= 8:
        table = 2
    elif span <= 128:
        table = 16
    elif span < 1024:
        table = 32
    elif span <= 2048:
        table = 64
    elif span <= 4096:
        table = (span + 31) // 32
    elif span <= 12288:
        table = 129
    else:
        table = allocated
    return min(table, allocated)


def wave_group_window(cap_window, wave=SMS):
    """glimmer_kv.blood kv_wave_group_window (fallback path is KV_WINDOW_POSITIONS=32)."""
    return max(32, (cap_window + wave - 1) // wave)


def kernel_per(span, groups):
    """shim.c kv_attn_partial_m: per = (span + groups - 1) / groups; begin = lo + grp*per."""
    return (span + groups - 1) // groups


def main():
    print("kv_attn_partial_m: 69760 B dynamic shared, 256 threads, 1 block/SM (8.24)")
    print(f"wave = {SMS} SMs x 1 block/SM = {SMS} blocks; grid = (2 kv heads, groups)")
    print()

    alloc = wave_group_window(KV_WINDOW)
    span = KV_WINDOW
    g_now = span_groups(alloc, span)
    blocks_now = N_HEAD_KV * g_now
    print(f"windowed allocated groups: kv_wave_group_window(2048) = {alloc}")
    print(f"wrapped span = min(npos0, cap) = {span}; kv_span_groups({alloc}, {span}) = {g_now}")
    print(f"  (the span table's 2048 row is 64, clamped by the {alloc} the layer allocated)")
    print(f"wrapped windowed launch: {blocks_now} blocks of 256 thr = "
          f"{blocks_now / SMS:.3f} wave ({(1 - blocks_now / SMS) * 100:.0f}% of the 170 SMs idle)")
    print()

    # the kernel's own walk, batch of 8 wrapped positions: end_max = npos + 7, span = end_max - lo
    end_max_span = KV_WINDOW + (NBATCH - 1)
    print(f"batch span (end_max - lo) = {KV_WINDOW} + {NBATCH - 1} = {end_max_span}")
    print("kernel walk per group (per = ceil(span / groups), 16-position tiles):")
    for g in (32, 48, 64, 85, 128, 170, 256):
        per = kernel_per(end_max_span, g)
        print(f"  groups={g:4d}  per={per:3d}  tiles={-(-per // 16)}  blocks={2 * g:4d}  "
              f"wave={2 * g / SMS:5.2f}  active groups={KV_WINDOW // per:4d}  "
              f"trailing partial group live={max(0, end_max_span - (g - 1) * per):3d}")
    print()

    print("8.21 zz_s7i_groups 2048-window sweep (split scalar kernel, same grid families):")
    for g, us in S7I_WINDOW_US.items():
        print(f"  groups={g:4d}  {us:7.1f} us  blocks={2 * g:4d}  {2 * g / SMS:5.2f} wave")
    print("  measured optimum for a 2048 window: 64 groups (26.1 us) vs 32 (34.1 us), 1.31x;")
    print("  past 64 the fold and the second wave claw it back (128: 31.2, 256: 50.0)")
    print()

    print("8.47 trace, interleaved arm 8.72 replaced (per position): "
          f"{TRACE_PARTIAL_US} us partial + fold")
    slope = (TRACE_COMBINE_256_US - TRACE_COMBINE_32_US) / (256 - 32)
    print(f"  combine fold: {TRACE_COMBINE_32_US} us at 32 groups, {TRACE_COMBINE_256_US} us at "
          f"256 -> {slope:.3f} us a group")
    print(f"  (the fold walks every group slot; raising the count pays this slope on each call)")
    print()

    delta_ms = CHUNK_8_70_72 = CHUNK_8_70_MS - CHUNK_8_72_MS
    per_call_us = delta_ms * 1000.0 / N_WINDOWED_CALLS
    print(f"8.72 measured chunk: {CHUNK_8_70_MS} -> {CHUNK_8_72_MS} ms = -{delta_ms:.2f} ms over "
          f"{N_WINDOWED_CALLS} wrapped windowed layer calls = {per_call_us:.0f} us a layer call")
    print("  that is the WHOLE 8.72 change (snap + put8 + attend8_wrap vs 8x(put + attend)),")
    print("  not the attention launch alone; the first cut of this probe read it as the launch.")
    print()

    print("Bound on a 2048-window group raise, from the sweep the record actually holds:")
    base = S7I_WINDOW_US[32]
    for g in (64, 128):
        gain_us = base - S7I_WINDOW_US[g]
        fold_add = slope * (g - 32)
        net = gain_us - fold_add
        print(f"  groups={g:3d}: sweep {S7I_WINDOW_US[g]:5.1f} vs {base:5.1f} us -> {gain_us:5.1f} us "
              f"- fold +{fold_add:5.1f} us = {net:5.1f} us/call -> {net * N_WINDOWED_CALLS / 1000:.2f} ms "
              f"of the {CHUNK_8_72_MS} ms chunk ({net * N_WINDOWED_CALLS / 1000 / CHUNK_8_72_MS * 100:.1f}%)")
    print("  The sweep is the split scalar kernel at one position, not the m kernel at eight;")
    print("  it bounds the shape (the 2048-window optimum is 64 groups) but not the m kernel's")
    print("  exact rate.  The gate is the m kernel's own 2048 sweep, zz_s7q_wingroups.blood, run")
    print("  in a free GPU window.")
    print()
    print("Upper bound if the whole wrapped attention call were the delta: "
          f"{per_call_us:.0f} us a call x {N_WINDOWED_CALLS} = {per_call_us * N_WINDOWED_CALLS / 1000:.1f} ms")
    print(f"  (the entire wrapped attention slice is at most {per_call_us * N_WINDOWED_CALLS / 1000:.1f} ms "
          f"of the {CHUNK_8_72_MS} ms chunk, so no group raise can save more than that).")


if __name__ == "__main__":
    main()
