#!/usr/bin/env python3
"""Price fusing layer_res8's eight KV writes to one launch (8.70).

CPU only: the 5090 was serving on port 8011 (~25.7 GB used), so no GPU was touched.

8.69 fused the six elementwise families of layer_res8 to eight-position twins. That left the
prefill layer's eight KV writes as eight separate `kv_put_dev` launches a layer call: each one
is a single 128-thread block (`kv_put`), so a chunk pays 8 x 68 = 544 launches of one tiny block.
8.65 also named `kv_put_dev`'s per-call position as one of the three things holding the prefill
chunk CUDA graph shut.

This probe counts the launches per chunk before and after an eight-position `kv_put_b8` (`kv_put`'s
body a block, blockIdx.x the position, exactly `kv_put_l4`'s shape) and prices the saving from the
8.69 measured calibration (4,760 launches removed -> 65.22 -> 53.46 ms, 11.76 ms) and the two
launch-cost brackets the repo already holds (1.603 us host submission, 267 ns trace gap).
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "prototype", "glimmer_resident.blood")

# Measured 8.69: 4,760 launches removed (elementwise 80 -> 10 a layer call, 68 calls),
# chunk 65.22 -> 53.46 ms.
REMOVED_869 = 4760
DELTA_869_MS = 65.22 - 53.46
CHUNK_869_MS = 53.46

# Chunk shape (glimmer_loop_run.blood / glimmer_shapes.blood): pass 0 is the 0..CORE_END (34)
# layer calls, the core is the 16 layers CORE_START..CORE_END each run once, the coda the 18
# CORE_END..N_LAYER calls -- 68 layer calls (PERFORMANCE.md 8.1: "68 layer calls -- 34 in pass
# 0, 16 core layers ... 18 in the coda").
PASS0, CORE, CODA = 34, 16, 18


def main():
    text = open(SRC).read()
    i = text.index("pub fn layer_res8(")
    j = text.index("pub fn forward_prefill(")
    body = text[i:j]
    # The batch (non-interleaved) KV branch is the one 8.70 rewires: it is the first arm of
    # `if kv_batch_ok`. Count kv_put_dev / kv_put_dev8 calls before the else.
    k = body.index("if kv_batch_ok")
    e = body.index("} else {", k)
    arm_batch = body[k:e]
    arm_else = body[e:body.index("// the per-channel gate")]
    n_put_old = len(re.findall(r"kv_put_dev\(", arm_batch))
    n_put8 = len(re.findall(r"kv_put_dev8\(", arm_batch))
    n_put_else = len(re.findall(r"kv_put_dev\(", arm_else))
    print("layer_res8 KV-write calls from the tree:")
    print("  batch branch:  kv_put_dev=%d  kv_put_dev8=%d" % (n_put_old, n_put8))
    print("  interleaved:   kv_put_dev=%d (unchanged: the ring forbids batching there)" % n_put_else)
    print("  tree has kv_put_dev8 in the batch arm:", n_put8 > 0)

    # 8.69 baseline: the batch arm issues 8 kv_put_dev calls a layer call.
    base_puts = 8
    new_puts = 1
    removed_per_layer = base_puts - new_puts
    removed = removed_per_layer * (PASS0 + CORE + CODA)   # every layer call takes the batch arm at the operating point
    print()
    print("per layer call: %d -> %d KV-write launches (removed %d)" % (base_puts, new_puts, removed_per_layer))
    print("per chunk (%d layer calls): %d -> %d, removed %d"
          % (PASS0 + CORE + CODA, base_puts * (PASS0 + CORE + CODA),
             new_puts * (PASS0 + CORE + CODA), removed))
    print()
    rate_us = DELTA_869_MS * 1e3 / REMOVED_869
    print("8.69 calibration: %d launches removed -> %.2f ms = %.3f us / launch"
          % (REMOVED_869, DELTA_869_MS, rate_us))
    for rate, name in ((rate_us, "8.69 measured"),
                       (1.603, "host submission 1.603 us/launch"),
                       (0.267, "trace ordinary gap 267 ns/launch")):
        ms = removed * rate / 1e3
        print("  %-30s %.2f ms  (%.1f%% of the 53.46 ms 8.69 chunk)"
              % (name, ms, 100 * ms / CHUNK_869_MS))
    print()
    print("Beyond the launch count: the eight 128-thread blocks become one launch of eight")
    print("blocks (still tiny against 170 SMs, but one submission instead of eight), and the")
    print("put now has a fixed-grid eight-position form -- one of the three capture")
    print("prerequisites 8.65 named for the prefill chunk CUDA graph.")


if __name__ == "__main__":
    main()
