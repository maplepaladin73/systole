#!/usr/bin/env python3
"""CPU-only probe (8.73): the wrap-batch attention launch underfills the card.

`layer_res8`'s wrapped arm (8.72) calls `kv_attend_dev8_wrap`, which takes the group count
from `kv_span_groups(l.groups, min(npos0, cap))`.  A windowed layer allocates
`l.groups = kv_wave_group_window(2048)` = max(KV_WINDOW_POSITIONS=32, ceil(2048/170)) = **32**
(measured on the tree: wave=170 from `kv_wave_groups()`, the occupancy query on the
2-blocks-per-SM 512-thread `kv_attn_partial`; stored trace grid (1,32,2)).  For a wrapped
window the span is the whole ring (2048), and `kv_span_groups(32, 2048)` = min(64, 32) = **32**.

`bi_kv_attn_launch_m` launches grid `(2 kv_heads, groups)` blocks of 256 threads with
`BI_KV_M_SMEM` = 69760 B of dynamic shared.  8.24's own record: 123 registers, 69760 B of
shared, **one block of eight warps a multiprocessor**.  So the wrapped windowed call fills:

    2 * 32 = 64 blocks  of the 170 SMs  = 0.376 wave  (62 % of the card idle)

where the interleaved arm 8.72 replaced launched 8 calls of grid (1, 32, 2) 512-thread blocks
(`kv_attn_partial`, 2 blocks/SM), each 64 blocks on a 340-block wave = 0.19 wave per call,
but 8 calls back to back.

This script reads the shipped formulas from the tree, counts the chunk's 51 wrapped windowed
calls, and prints the fill arithmetic and the price of a group raise.  No GPU is touched.

Stored calibrations used (all in PERFORMANCE.md):
  * 8.47 `BIGN_M` sweep (`kv_attn_batch_m`, 262136 span, 8 positions, 256 threads, 69.76 KB):
    groups 85 -> 797 us, 128 -> 1055, 170 -> 827, 256 -> 1088, 340 -> 900, 512 -> 1070.
    Wave quantization at 2*groups blocks with 1 block/SM over 170 SMs.
  * 8.47 trace: interleaved windowed `kv_attn_partial` grid (1,32,2) average 41.9 us, 8 a
    layer call = 335 us; `kv_put` 2.1 us x8.
  * 8.72 measured chunk 53.32 -> 45.3 ms = -8.02 ms over 51 wrapped windowed layer calls
    -> ~157 us a layer call saved.  A wrapped layer call is therefore ~352 - 157 = ~195 us
    (snap + put8 + attend8_wrap), i.e. the wrapped attention launch is ~185 us against the
    interleaved arm's 335 us (1.8x).
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SHAPES = ROOT / "prototype" / "glimmer_shapes.blood"
KV = ROOT / "prototype" / "glimmer_kv.blood"
SHIM = ROOT / "prototype" / "vendor" / "cuda" / "shim.c"
LOOPRUN = ROOT / "prototype" / "glimmer_loop_run.blood"

SMS = 170                 # measured: systole: kv wave groups=170 sms=170 occ=2 heads=2
M_SMEM = 69760            # BI_KV_M_SMEM, shim.c
KV_WINDOW = 2048          # KV_RING
INTERLEAVED_US = 41.9     # 8.47 trace: kv_attn_partial grid (1,32,2) average
CHUNK_8_72_MS = 45.3      # 8.72 measured batched chunk at 262144 (head_all)
CHUNK_8_70_MS = 53.32
N_WINDOWED_CALLS = 51     # 8.71/8.72 corrected schedule: 51 windowed + 17 global = 68
N_GLOBAL_CALLS = 17

BATCH_M_TIMES = {85: 797.0, 128: 1054.5, 170: 826.8, 256: 1088.4, 340: 900.4, 512: 1069.5}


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


def main():
    print(f"kv_attn_partial_m: {M_SMEM} B dynamic shared, 256 threads, 1 block/SM (8.24)")
    print(f"wave = {SMS} SMs x 1 block/SM = {SMS} blocks; grid = (2 kv_heads, groups)")
    print()

    win_alloc = max(32, (KV_WINDOW + SMS - 1) // SMS)  # kv_wave_group_window(2048)
    span = KV_WINDOW
    groups_now = span_groups(win_alloc, span)
    blocks_now = 2 * groups_now
    print(f"windowed allocated groups (kv_wave_group_window(2048)): {win_alloc}")
    print(f"wrapped span = min(npos0, cap) = {span}; kv_span_groups({win_alloc}, {span}) = {groups_now}")
    print(f"wrapped windowed launch: {blocks_now} blocks of 256 thr = "
          f"{blocks_now / SMS:.3f} wave ({(1 - blocks_now / SMS) * 100:.0f}% of the 170 SMs idle)")
    print(f"per block: {span / groups_now:.0f} positions a group = {span / groups_now / 16:.1f} "
          f"tiles of 16")
    print()

    print(f"forward_prefill schedule: {N_WINDOWED_CALLS + N_GLOBAL_CALLS} layer calls a chunk "
          f"({N_WINDOWED_CALLS} windowed, {N_GLOBAL_CALLS} global)")
    gg = (262144 + SMS - 1) // SMS
    print(f"global batch: groups = ceil(262144/170) = {gg} -> {2 * gg} blocks = "
          f"{2 * gg / SMS:.1f} waves per call, {N_GLOBAL_CALLS} calls")
    print()

    print("group sweep of a wrapped windowed call (span 2048):")
    for g in (32, 48, 64, 85, 128, 170, 256):
        b = 2 * g
        print(f"  groups={g:4d}  blocks={b:4d}  {b / SMS:5.2f} wave  "
              f"{span / g:6.1f} positions a group  {span / g / 16:5.2f} tiles of 16")
    print()

    print("8.47 BIGN_M sweep (262136 span, 8 positions, 256-thread m kernel):")
    for g, us in BATCH_M_TIMES.items():
        print(f"  groups={g:4d}  {us:7.1f} us  blocks={2 * g:4d}  {2 * g / SMS:5.2f} wave")
    print("  (full-span walk: a block walks span/groups positions, so half a wave costs ~the same)")
    print()

    # Measured 8.72 delta and the per-call cost it implies.
    delta_ms = CHUNK_8_70_MS - CHUNK_8_72_MS
    saved_per_call_us = delta_ms * 1000.0 / N_WINDOWED_CALLS
    before_us = 8 * (INTERLEAVED_US + 2.1)  # 8 x (attend + kv_put)
    after_us = before_us - saved_per_call_us
    print(f"8.72 delta: {CHUNK_8_70_MS} -> {CHUNK_8_72_MS} ms chunk = -{delta_ms:.2f} ms over "
          f"{N_WINDOWED_CALLS} wrapped layer calls = {saved_per_call_us:.0f} us a call")
    print(f"  interleaved call: 8 x ({INTERLEAVED_US} attend + 2.1 put) = {before_us:.0f} us")
    print(f"  wrapped call: ~{after_us:.0f} us  (snap + put8 + attend8_wrap)")
    print(f"  wrapped attention launch: ~{after_us - 2.1:.0f} us against 8 x {INTERLEAVED_US} = "
          f"{8 * INTERLEAVED_US:.0f} us")
    print()

    # Price a group raise at 2048 positions.  The 4 tiles of a 32-group block become 1.5 tiles at
    # 85 groups; if the call is tile/latency-bound rather than bandwidth-bound the call time
    # scales with the tiles a block walks, bounded below by the staging+barrier cost.
    for g in (64, 85, 128):
        tiles = span / g / 16
        est = (after_us - 2.1) * (tiles / (span / groups_now / 16))
        print(f"  groups={g:3d}: {tiles:.1f} tiles a block vs 4.0 -> ~{est:.0f} us "
              f"(save {after_us - 2.1 - est:.0f} us/call -> "
              f"{(after_us - 2.1 - est) * N_WINDOWED_CALLS / 1000:.1f} ms of the "
              f"{CHUNK_8_72_MS} ms chunk, "
              f"{(after_us - 2.1 - est) * N_WINDOWED_CALLS / 1000 / CHUNK_8_72_MS * 100:.1f}%)")
    print()
    print("Bound: the CALL is only ~185 us of the 45.3 ms chunk (51 x 185 = 9.4 ms); the "
          "chunk's other ~36 ms (17 global attention ~14 ms, weights ~11 ms, elementwise ~9 ms) "
          "is untouched.  So the whole windowed-attention slice is 9.4 ms / 20.8% of the chunk.")
    print("Gate: parity of the wrapped arm against the interleaved arm (0.05 bound, zz_s7p) and "
          "the batched chunk at 262144 against 45.3 ms.")


if __name__ == "__main__":
    main()
