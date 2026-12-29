#!/usr/bin/env python3
"""CPU-only check of the p64 split-K epilogue's slice-sum protocol.

Models the arithmetic the kernel does in the `p64_last` branch:
  * the slice's own f32 accumulator `d` is written to partial[slice] and *also*
    stays live in `d`;
  * the last slice then sums partial[0..ks-1] in slice order.
Two variants: the 8.80 decode protocol (zero acc first, as the decode kernel
does) and the buggy one (add onto the live `d`).  The buggy variant double
counts the last slice's own partial.
"""
import numpy as np


def run(ks, seed=0, n=2000):
    rng = np.random.default_rng(seed)
    parts = rng.standard_normal((ks, n)).astype(np.float32)
    last = ks - 1
    # correct: acc = 0; acc += partial[k] for k in 0..ks-1
    acc_correct = np.zeros(n, dtype=np.float32)
    for k in range(ks):
        acc_correct = np.float32(acc_correct + parts[k])
    # buggy: d already holds partial[last]; then += partial[k] for all k
    acc_bug = parts[last].copy()
    for k in range(ks):
        acc_bug = np.float32(acc_bug + parts[k])
    err = float(np.max(np.abs(acc_bug - acc_correct)))
    rel = err / float(np.max(np.abs(acc_correct)))
    return err, rel


def main():
    print("p64 split-K epilogue protocol: zero-before-sum vs add-onto-live-d")
    print("  ks   worst|d| (buggy)   worst rel   last-slice share of |sum|")
    for ks in (2, 3, 5, 8, 10):
        err, rel = run(ks)
        print(f"  {ks:2d}   {err:14.4f}   {rel:9.3f}")
    print()
    print("a correct last-slice sum starts from 0 (basalt window_gemm.cuh:511);")
    print("the live d holds the last slice's own partial, so adding onto it counts")
    print("that slice twice -- the gate's parity arms (ks 2/3/5/8/auto) catch it.")


if __name__ == "__main__":
    main()
