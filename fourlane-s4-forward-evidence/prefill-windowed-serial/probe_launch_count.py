#!/usr/bin/env python3
"""CPU-only probe: launch census and price of the interleaved windowed prefill arm.

`layer_res8` (prototype/glimmer_resident.blood) issues one `kv_put_b8` + one
`kv_attend_dev8` launch per layer call when `kv_batch_ok` is true (the window
ring has not wrapped, or the layer is global), and the interleaved serial arm
of 8 `kv_put_dev` + 8 `kv_attend_dev` launches otherwise.

A windowed layer's 2048-position ring is past its cap as soon as the lane
position exceeds 2048.  In a 262144-position fill -- the operating point the
roadmap names -- all 39 windowed layers are past the ring for every chunk
past the first 256 chunks.  This script reads the ship predicate from the
tree, counts the launches one eight-position chunk issues in the two arms,
and prices the launch difference against the stored measurements.

No GPU is touched.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SHAPES = ROOT / "prototype" / "glimmer_shapes.blood"
LOOP = ROOT / "prototype" / "glimmer_loop_run.blood"
KV = ROOT / "prototype" / "glimmer_kv.blood"

# Stored calibrations already in the repo (PERFORMANCE.md 8.69/8.70 and 8.65):
BATCHED_CHUNK_MS = 53.32        # 8.70 measured batched chunk at 262144, head_all=true
SUBMIT_US_LAUNCH = 1.603        # 8.65 trace: host submission cost per launch
GAP_NS_LAUNCH = 267             # 8.65 trace: ordinary gap between launches
# 8.69 calibration: 4,760 launches removed -> 11.76 ms (65.22 -> 53.46 ms)
CAL_MS_PER_LAUNCH = 11.76 / 4760.0 * 1.0e3  # ~2.471 us a launch


def window_layers():
    src = SHAPES.read_text()
    m = re.search(r"pub fn is_window\(l: u64\) -> bool \{(.*?)\n\}", src, re.S)
    body = m.group(1)
    wins = {}
    for k, v in re.findall(r"(\d+)u64 => (true|false)", body):
        wins[int(k)] = v == "true"
    return wins


def const(name):
    m = re.search(rf"pub const {name}: u64 = ([^;\n]+)", LOOP.read_text())
    return m.group(1)


def main():
    wins = window_layers()
    n_layer = len(wins)
    n_win = sum(1 for l in range(n_layer) if wins[l])
    n_glob = n_layer - n_win
    print(f"layers: {n_layer} total, {n_win} windowed, {n_glob} global")
    for phase, lo, hi in (("pass 0", 0, 18), ("core", 18, 34), ("coda", 34, 52)):
        n = sum(1 for l in range(lo, hi) if wins[l])
        print(f"  {phase}: {hi - lo} layer calls, {n} windowed, {hi - lo - n} global")

    # Launches of one eight-position chunk in the two arms, per layer call:
    #   batched arm (kv_batch_ok true):  1 kv_put_b8 + 1 kv_attend_dev8 = 2
    #   interleaved arm (kv_batch_ok false): 8 kv_put_dev + 8 kv_attend_dev = 16
    batch = 2
    serial = 16
    batch_launches = n_layer * batch
    serial_all = n_layer * batch  # global layers always batch; windowed at depth split
    # At depth past the ring (pos0 + 8 > 2048), every windowed layer takes the serial arm.
    # pos0 is the chunk's start position; the very first 256 chunks (pos<2048) batch.
    serial_launches = n_glob * batch + n_win * serial
    removed = serial_launches - batch_launches

    print()
    print(f"launches a chunk (pos past the 2048 ring): {serial_launches}")
    print(f"  global {n_glob} x {batch} + windowed {n_win} x {serial} = {serial_launches}")
    print(f"if windowed could batch: {batch_launches} -> removed {removed} launches a chunk")
    print()
    print("price against the 8.70 batched chunk, 262144, head_all=true (53.32 ms):")
    for label, us in (("8.69 calibration", CAL_MS_PER_LAUNCH),
                      ("1.603 us/launch host submission", SUBMIT_US_LAUNCH),
                      ("267 ns/launch ordinary gap", GAP_NS_LAUNCH / 1000.0)):
        ms = removed * us / 1000.0
        print(f"  {label:34s} {ms:6.2f} ms  ({ms / BATCHED_CHUNK_MS * 100:4.1f}% of chunk)")
    print()
    # also count the serial-attention kernel time alone from the stored trace 8.65
    # (pre-8.69 trace, chunk window averages): 24 serial windowed kv_attn_partial
    # launches at ~27.8 us = 0.67 ms/chunk of GPU work, vs batched ~4.17 ms for the
    # full-span call it parallels.  The serial attention work itself is per position,
    # so the batch arm it could become is the same `kv_attn_batch_m` geometry.
    print("attention side (stored pre-8.69 trace, per chunk):")
    print("  serial windowed kv_attn_partial: 24 launches, ~27.8 us each = ~0.67 ms")
    print("  full-span batched kv_attn_partial: 4.17 ms")
    print("  -> the ring-wrap serial arm is the one remaining per-position attention shape")


if __name__ == "__main__":
    main()
