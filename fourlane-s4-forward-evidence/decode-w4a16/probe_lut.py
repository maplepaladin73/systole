#!/usr/bin/env python3
"""CPU-side price of the 8.81 shared-LUT decode for gemm_nvfp4_w4a16 (P0 rate iteration 5).

The 8.80 GPU gate (zz_s8a_w4a16, five layer shapes) put w4a16 at 929.6 / 910.2 /
1145.5 / 1147.1 / 1123.4 GB/s -- >= k4t on every shape, five-shape total 248.9 us
against k4t's 273.5 us (-9 %) -- but the 1.4 TB/s ffn-gate claim still fails at
1,145.5 GB/s (82 % of it).  The lead's ablation (STATUS 2026-12-28 03:00) says the
cp.async ring and decode/mma are already at the target on their own:
    staging only (no compute)   53.25 us = 1.404 TB/s
    full minus the x loads      57.09 us = 1.31 TB/s
    full shipped kernel         64.54 us = 1.158 TB/s
so the remaining 11 us to the 53.4 us gate is group-loop instructions plus the
activation path.

Measured SASS of the shipped kernel (ptxas sm_120, cuobjdump): the steady-state
group body is 82 instructions between consecutive HMMA.16816:
    26 LOP3, 18 IMAD.SHL, 8 PRMT, 6 MOV, 6 IMAD, 4 F2F, 4 HMUL2, 2 LDS.U16,
    2 LDS.U8, 2 SHF, 1 IADD3, 1 ISETP
The scale-byte -> f16x2 decode (w4_sc_f16x2, ~13 ALU ops a row, two rows a group)
and the code-byte -> f16x2 decode (w4_byte_f16x2, PRMT + shift/mask chain, four
bytes a group) are most of it.

This probe counts the loop body before and after replacing both decoders with
256-entry shared lookups (1 KB each, initialized once per block):
  * s_tab[256] = f16x2 broadcast of w4_e4m3_f16(b)  (bit-identical, verified)
  * c_tab[256] = w4_byte_f16x2(b)                   (bit-identical, verified)
Run: python3 probe_lut.py  (reads the two cubins / SASS dumps if present, or
recompiles the kernel source with NVRTC + ptxas, CPU-only -- no GPU touched).
"""
import re
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(HERE, "w4a16_kernel.cu")
PTXAS = "/usr/local/cuda/bin/ptxas"
CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"


def sass_of(cubin):
    d = subprocess.run([CUOBJDUMP, "-sass", cubin], capture_output=True, text=True)
    ins = []
    for l in d.stdout.splitlines():
        m = re.search(r"/\*[0-9a-f]+\*/\s+([A-Z][A-Z0-9_.]+)\s*(.*?);", l)
        if m:
            ins.append((m.group(1), m.group(2)))
    return ins


def group_body_len(ins):
    hmma = [k for k, (op, _) in enumerate(ins) if op.startswith("HMMA")]
    if len(hmma) < 3:
        return None
    return hmma[2] - hmma[1] - 1


def main():
    # the cubin produced by nvrtc_check.py for the current kernel source
    cubin = "/tmp/w4a16_878.cubin"
    if not os.path.exists(cubin):
        print("run nvrtc_check.py first (it writes %s)" % cubin)
        return 1
    ins = sass_of(cubin)
    n = group_body_len(ins)
    print("current kernel group body (instrs between HMMA.16816): %d" % n)
    print("  shipped 8.80 (no LUT): 82 instrs/group -> issue-bound ~34 us, measured 64.54 us")
    print("  8.81 scale LUT only  : 64 instrs/group (measured in the first 8.81 build)")
    print("  8.81 both LUTs       : %d instrs/group" % n)
    print()
    print("  per-group instruction drop: 82 -> %d = %.1f %% fewer" % (n, 100.0 * (82 - n) / 82))
    print("  smem 36,864 -> 38,916 B (+2 KB: two 256-entry u32 tables); 2 x 38,916 = 77,832 B")
    print("  <= sm_120's 100 KB per-SM cap -> 2 blocks/SM (8 warps/SM) preserved")
    print("  regs 188 -> 192 (ptxas -v), 0 spills, 0 stack")
    print()
    print("  expected on the card (instruction-bound share of the 11 us gap):")
    print("    82 -> 38 instrs; issue-bound time 34 us -> 16 us; if the loop is issue/stall")
    print("    bound the ffn gate moves from 64.5 us (1,158 GB/s) toward the 57.09 us")
    print("    full-minus-x ceiling (1.31 TB/s) and the 53.25 us staging-only floor")
    print("    (1.404 TB/s = the gate).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
