#!/usr/bin/env python3
"""CPU-only probe (8.72): launch census and price of the wrapped-ring batch arm.

`layer_res8` (prototype/glimmer_resident.blood) takes one of three arms per layer call:
  1. batch arm (`kv_batch_ok`):        kv_put_dev8 + kv_attend_dev8
  2. wrapped batch arm (`kv_batch_wrap_ok`, 8.72): kv_snap_dev8 + kv_put_dev8 + kv_attend_dev8_wrap
  3. interleaved arm:                  8 x kv_put_dev + 8 x kv_attend_dev

A windowed layer's 2048-slot ring is wrapped for every chunk past the first 256, so at the 262144
operating point all windowed layer calls of a chunk take arm 2 instead of arm 3.  This script reads
the shipped predicates, the layer schedule of `forward_prefill` (pass 0 walks 0..CORE_END, the
core walks CORE_START..CORE_END again, the coda walks CORE_END..N_LAYER: 68 layer calls a chunk)
and the arms from the tree, counts the launches one chunk issues, and prices the difference
against the stored 8.69/8.65 calibrations.  No GPU is touched.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SHAPES = ROOT / "prototype" / "glimmer_shapes.blood"
RESIDENT = ROOT / "prototype" / "glimmer_resident.blood"
LOOPRUN = ROOT / "prototype" / "glimmer_loop_run.blood"

BATCHED_CHUNK_MS = 53.32        # 8.70 measured batched chunk at 262144, head_all=true
SUBMIT_US_LAUNCH = 1.603        # 8.65 trace: host submission cost per launch
GAP_NS_LAUNCH = 267             # 8.65 trace: ordinary gap between launches
CAL_MS_PER_LAUNCH = 11.76 / 4760.0 * 1.0e3  # 8.69 calibration, ~2.471 us a launch


def window_layers():
    src = SHAPES.read_text()
    m = re.search(r"pub fn is_window\(l: u64\) -> bool \{(.*?)\n\}", src, re.S)
    body = m.group(1)
    wins = {}
    for k, v in re.findall(r"(\d+)u64 => (true|false)", body):
        wins[int(k)] = v == "true"
    return wins


def count_arm_calls(block):
    """Count the kv_*_dev calls in one arm's source block (a launch a call)."""
    return {
        "kv_put_dev": len(re.findall(r"\bkv_put_dev\(", block)),
        "kv_attend_dev": len(re.findall(r"\bkv_attend_dev\(", block)),
        "kv_put_dev8": len(re.findall(r"\bkv_put_dev8\(", block)),
        "kv_attend_dev8": len(re.findall(r"\bkv_attend_dev8\(", block)),
        "kv_attend_dev8_wrap": len(re.findall(r"\bkv_attend_dev8_wrap\(", block)),
        "kv_snap_dev8": len(re.findall(r"\bkv_snap_dev8\(", block)),
    }


def main():
    src = RESIDENT.read_text()
    # extract the three arms of layer_res8 by their markers
    i0 = src.index("if kv_batch_ok(kv, lane, l, pos0, PREFILL_K)? {")
    i1 = src.index("} else if kv_batch_wrap_ok(kv, lane, l, pos0, PREFILL_K)? {", i0)
    i2 = src.index("} else {", i1)
    # the interleaved arm ends at the closing brace of the if-chain (first "\n    }\n" after i2)
    i3 = src.index("\n    }\n", i2)
    arms = {
        "batch (kv_batch_ok)": count_arm_calls(src[i0:i1]),
        "wrapped (kv_batch_wrap_ok, 8.72)": count_arm_calls(src[i1:i2]),
        "interleaved (else)": count_arm_calls(src[i2:i3]),
    }
    for name, calls in arms.items():
        n = sum(calls.values())
        print(f"{name}: {n} launches a layer call  {calls}")

    wins = window_layers()
    n_layer = len(wins)
    print(f"\nlayers: {n_layer} total, {sum(1 for l in range(n_layer) if wins[l])} windowed")

    # The schedule of forward_prefill (glimmer_resident.blood):
    #   pass 0: for l in 0..CORE_END
    #   core:   for i in 0..CORE_LEN, l = CORE_START + i  (called again through kv1)
    #   coda:   for l in CORE_END..N_LAYER
    lr = LOOPRUN.read_text()
    cs = int(re.search(r"pub const CORE_START: u64 = (\d+)u64", lr).group(1))
    ce = int(re.search(r"pub const CORE_END: u64 = (\d+)u64", lr).group(1))
    calls = [(l, "pass0") for l in range(0, ce)] \
        + [(l, "core") for l in range(cs, ce)] \
        + [(l, "coda") for l in range(ce, n_layer)]
    n_calls = len(calls)
    n_win = sum(1 for l, _ in calls if wins[l])
    n_glob = n_calls - n_win
    print(f"forward_prefill schedule: {n_calls} layer calls a chunk "
          f"(pass0 {ce}, core {ce - cs}, coda {n_layer - ce}): "
          f"{n_win} windowed, {n_glob} global")

    batch = sum(arms["batch (kv_batch_ok)"].values())
    wrap = sum(arms["wrapped (kv_batch_wrap_ok, 8.72)"].values())
    inter = sum(arms["interleaved (else)"].values())

    # At depth past the ring (pos0+8 > 2048): every windowed call takes the wrapped arm.
    before = n_glob * batch + n_win * inter
    after = n_glob * batch + n_win * wrap
    removed = before - after
    full_batched = n_calls * batch
    print(f"launches a chunk (pos past the 2048 ring): before {before}, after {after}, "
          f"removed {removed}")
    print(f"  = {n_glob} global x {batch} + {n_win} windowed x ({inter} -> {wrap})")
    wrapp_extra = (n_glob * batch + n_win * wrap) - full_batched
    print(f"  (if the wrapped arm cost the unwrapped {batch}: {full_batched}, "
          f"removed {before - full_batched}; the snapshot adds {wrapp_extra} launches)")
    print("\nprice against the 8.70 batched chunk, 262144, head_all=true (53.32 ms):")
    for label, us in (("8.69 calibration", CAL_MS_PER_LAUNCH),
                      ("1.603 us/launch host submission", SUBMIT_US_LAUNCH),
                      ("267 ns/launch ordinary gap", GAP_NS_LAUNCH / 1000.0)):
        ms = removed * us / 1000.0
        print(f"  {label:34s} {ms:6.2f} ms  ({ms / BATCHED_CHUNK_MS * 100:4.1f}% of chunk)")
        ms2 = (before - full_batched) * us / 1000.0
        print(f"    (fully batched {before - full_batched}: {ms2:6.2f} ms, "
              f"{ms2 / BATCHED_CHUNK_MS * 100:4.1f}%)")


if __name__ == "__main__":
    main()
