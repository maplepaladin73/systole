#!/usr/bin/env python3
"""CPU-only probe: the Q-row read range of kv_attn_partial_h32_kv4 at nbatch < 4.

The P2c engine wiring calls the H32-KV4 prefill kernel with nbatch = 1 for the single-
position and 8-row tail paths (`kv_attend_dev`, `kv_attend_dev8`), whose query buffers
are exactly one row [32][128] f32.  The kernel's tile is 4 query warps wide: tile 0 runs
warps 0..3 whenever nbatch >= 1, and only the epilogue was guarded (`pb < nbatch`); the
Q-fragment load at the top of the kernel was unconditional.

This probe models the thread -> Q-row mapping of the kernel source for the nbatch values
the engine can pass and reports the rows read against the nbatch-row allocation.  It
reads the predicate out of the shipped kernel text (both the standalone .cu and the
`live_row` guard in shim.c), so the check goes red if the guard is dropped again.

Usage:  python3 probe_h32_nbatch_oob.py [--check]
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KERNEL = os.path.join(HERE, "kv4_h32_kernel.cu")
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")


def q_rows_read(nbatch, guarded):
    """Rows of Q the 128-thread block (4 warps, tile = blockIdx.x & 15) reads for tile 0.

    Mirrors: `if (tile * 4 >= nbatch) return;` then `qpos = tile * 4 + warp`,
    `row0 = q + qpos * 32 * 128`; with the guard the load is `if (pb < nbatch)`.
    """
    rows = []
    for tile in range(16):
        if tile * 4 >= nbatch:
            continue
        for warp in range(4):
            pb = tile * 4 + warp
            if guarded and pb >= nbatch:
                continue
            rows.append(pb)
    return sorted(set(rows))


def has_guard(text):
    # the load block must be inside `if (live_row) {` and live_row = pb < nbatch
    m = re.search(r"const bool live_row = pb < nbatch;", text)
    if not m:
        return False
    tail = text[m.end():]
    return ("if (live_row) {\n    const int qpos = tile * 4 + warp;" in tail or
            'if (live_row) {\\n    const int qpos = tile * 4 + warp;' in tail)


def c_string_value(text, start):
    out = []
    i = start
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n":
            i += 1
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if i >= n or text[i] != '"':
            break
        i += 1
        while i < n and text[i] != '"':
            if text[i] == "\\" and i + 1 < n:
                esc = text[i + 1]
                out.append({"n": "\n", "t": "\t", "\\": "\\", '"': '"'}.get(esc, esc))
                i += 2
            else:
                out.append(text[i])
                i += 1
        i += 1
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    cu = open(KERNEL).read()
    shim = open(SHIM).read()
    m = re.search(r"static const char \* BI_KV4H32_SRC =\s*", shim)
    embedded = c_string_value(shim, m.end()) if m else ""

    ok = True
    for label, text in (("kv4_h32_kernel.cu", cu), ("shim BI_KV4H32_SRC", embedded)):
        g = has_guard(text)
        print("guard present in %-20s : %s" % (label, g))
        ok = ok and g

    print()
    print("nbatch | rows read unguarded | rows read guarded | allocated rows")
    for nb in (1, 2, 3, 4, 5, 7, 8, 64):
        bad = q_rows_read(nb, False)
        good = q_rows_read(nb, True)
        oob_bad = [r for r in bad if r >= nb]
        oob_good = [r for r in good if r >= nb]
        print("  %3d  | %-19s | %-17s | %d" % (
            nb, "rows %d..%d" % (min(bad), max(bad)) if bad else "-",
            "rows %d..%d" % (min(good), max(good)) if good else "-", nb))
        want_oob = list(range(nb, ((nb - 1) // 4 + 1) * 4)) if nb % 4 else []
        if oob_good or oob_bad != want_oob:
            ok = False
            print("       ^ unexpected: unguarded oob=%s (want %s) guarded oob=%s" % (oob_bad, want_oob, oob_good))

    print()
    print("OOB bytes per nbatch=1 call (unguarded): 3 rows x 32 x 128 x 4 = %d B" % (3 * 32 * 128 * 4))
    print("verdict:", "PASS" if ok else "FAIL")
    return 0 if (ok or not a.check) else 1


if __name__ == "__main__":
    raise SystemExit(main())
