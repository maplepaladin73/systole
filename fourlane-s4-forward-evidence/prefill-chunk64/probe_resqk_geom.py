#!/usr/bin/env python3
"""Probe: the chunk-64 elementwise launch geometry against the 8-position twins.

CPU-only (port 8011 was serving, the 5090 held ~28.7 GB, so no GPU run).

The question: the chunk-64 layer (layer_res64) issues 18 launches a layer call
(1064 a chunk at 68 layer calls, 8.69's fusion carried to the 64-row twins).
Each `*64` kernel is the `*8` twin's body with blockIdx.y the row.  Does the
64-row launcher keep the 8-position twin's per-block thread count, or does it
change it?

Reads the tree (prototype/vendor/cuda/shim.c) to compare each `*64` launcher's
thread count with its `*8` twin and prices the mismatch: blocks x threads vs
the elements the block actually touches, and the waves of thread-blocks per SMs.

Refs (done in the iteration): basalt's rms_norm_weighted (one warp per row,
4 warps a block, no shared memory / no barrier: `src/kernels/cuda/elementwise.cu:92-115`
-- "a block-per-row tree would spend its time in __syncthreads for 8 warps of
32, and the whole call is 30 rows"); our res_qk single-position launch is 128
threads (the 128-dim head row) and res_qk8 is 128 threads as well.
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")

# (8-position twin, chunk-64 twin, threads the block actually needs, row width)
TWINS = [
    ("res_norm8", "res_norm64", 1024, 6656),
    ("elem_add8", "elem_add64", 256, 6656),
    ("elem_silu8", "elem_silu64", 256, 19968),
    ("res_gate8", "res_gate64", 256, 4096),
    ("res_copy8", "res_copy64", 256, 256),
    ("res_qk8", "res_qk64", 128, 128),
]

# one chunk-64 = 68 layer calls (18 pass0 + 16 core + 18 coda); 1064 launches.
# measured chunk-64 at 262144 = 75.7 ms (zz_s7w, 9.1b), weights 30.9 ms + attn 27.0 ms
# + rest 17.8 ms.  The rest is the elementwise/launch slice this probe looks at.
CHUNK_MS = 75.7
REST_MS = 17.8
LAYER_CALLS = 68
RES_QK_PER_LAYER = 1


def find_launch(src, sym):
    """Return (gx, gy, gz, threads) ints from the first launch of g_kernel<sym>."""
    m = re.search(r"launch\(g_kernel_" + sym + r",([^;]+)\);", src)
    if not m:
        return None
    parts = [p.strip() for p in m.group(1).split(",")]
    # launch(fn, gx, gy, gz, threads, by, bz, smem, stream, args, flags)
    def _i(x):
        x = re.sub(r"\(unsigned\)\s*", "", x).strip()
        return int(x) if x.isdigit() else x
    try:
        gx, gy, gz, thr = _i(parts[0]), _i(parts[1]), _i(parts[2]), _i(parts[3])
        if not isinstance(thr, int):
            return None
    except Exception:
        return None
    return gx, gy, gz, thr


def main():
    src = open(SHIM).read()
    print("== chunk-64 elementwise launch geometry vs the 8-position twins ==")
    print("(CPU only; no GPU run)\n")
    bad = 0
    for sym8, sym64, need, n in TWINS:
        g8 = find_launch(src, sym8)
        g64 = find_launch(src, sym64)
        print(f"{sym64:14s} twin {sym8:10s} 8-pos launch={g8}  64-row launch={g64}  row width={n}")
        if g64 is None:
            print("  ? launcher not found")
            bad += 1
            continue
        thr64 = g64[3]
        thr8 = g8[3]
        if thr64 != need or thr64 != thr8:
            print(f"  ! threads {thr64} where the 8-pos twin launches {thr8} and the row needs {need}: "
                  f"{thr64 // need}x oversubscribed ({thr64 // 32} warps a block, "
                  f"{(thr64 - need) // 32} idle)")
            bad += 1
        else:
            print("  OK")
    print()
    # price the res_qk64 arm: 34 blocks (32 q heads + 2 kv heads) x 64 rows
    g = find_launch(src, "res_qk64")
    if g:
        thr = g[3]
        blocks = 34 * 64
        elems = 64 * (32 + 2) * 128
        # waves of blocks: 170 SMs, blocks/SM = min(2048 // threads, 32) (thread limit)
        blocks_per_sm = min(2048 // thr, 32)
        wave_blocks = 170 * blocks_per_sm
        print(f"res_qk64: {blocks} blocks x {thr} thr = {blocks * thr} threads for {elems} elements")
        print(f"  {blocks_per_sm} blocks/SM -> {blocks / wave_blocks:.2f} waves of blocks "
              f"(170 SM; a 1024-thread launch was 2 blocks/SM -> 6.40 waves)")
        calls = LAYER_CALLS * RES_QK_PER_LAYER
        print(f"  {calls} calls a chunk; the elementwise/launch slice is {REST_MS} ms of {CHUNK_MS} ms")
        print("  res_qk64 is 1 of 18 launches a layer call; the fix removes 8x thread "
              "oversubscription (28 of 32 warps per block were idle)")
    print()
    print("verdict:", "DEFECT" if bad else "clean", f"({bad} mismatched launcher(s))")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
