#!/usr/bin/env python3
"""CPU-only NVRTC compile check of the W4A16 decode weight kernel (8.78).

Compiles w4a16_kernel.cu for sm_120 with NVRTC (a compiler call, no GPU
touched), then compiles the produced PTX with ptxas for sm_120 to read back
registers / spills / shared bytes, and dumps the SASS instruction histogram to
confirm the cp.async (LDGSTS) ring is emitted.
"""
import ctypes
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w4a16_kernel.cu")
PTXAS = "/usr/local/cuda/bin/ptxas"
CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"




def cpu_verify_decode():
    """Bit-exactness of the branchless 8.78 decoders against the 8.77 if-chain reference,
    emulated on the CPU: all 256 code bytes and all 255 finite E4M3 scale bytes."""
    import struct

    def old_e2(nib):
        mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][nib & 7]
        v = -mag if nib & 8 else mag
        return struct.unpack('<H', struct.pack('<e', v))[0]

    def new_e2x2(w):
        a, b = 0x3E3C3800, 0x46444240
        sel = ((w & 7) << 4) | (((w >> 4) & 7) << 12)
        hi = 0
        for i in range(4):
            s = (sel >> (4 * i)) & 0xF
            byte = (a >> (8 * s)) & 0xFF if s < 4 else (b >> (8 * (s - 4))) & 0xFF
            hi |= byte << (8 * i)
        return (hi & 0xFF00FF00) | ((w & 8) << 12) | ((w & 0x80) << 24)

    bad = 0
    for byte in range(256):
        want = old_e2(byte & 15) | (old_e2(byte >> 4) << 16)
        if new_e2x2(byte) != want:
            bad += 1
    print("cpu decode check: e2m1x2 byte table 256/256 %s" % ("exact" if bad == 0 else "MISMATCH %d" % bad))
    if bad:
        return 1

    def old_sc(b):
        e = (b >> 3) & 15
        m = b & 7
        mag = m * 0.001953125 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        v = -mag if b & 0x80 else mag
        return struct.unpack('<H', struct.pack('<e', v))[0]

    def new_sc(b):
        u = b
        s = (u & 0x80) << 8
        norm = ((u & 0x7F) << 7) + 0x2000
        tab = [0x00, 0x18, 0x1c, 0x1e, 0x20, 0x21, 0x22, 0x23]
        sub = tab[u & 7] << 8
        bits = norm if (u & 0x78) != 0 else sub
        return (bits | s) & 0xFFFF

    bad = 0
    for b in range(256):
        if b & 0x7F == 0x7F:
            continue
        if old_sc(b) != new_sc(b):
            bad += 1
    print("cpu decode check: e4m3 scale table 255/255 %s" % ("exact" if bad == 0 else "MISMATCH %d" % bad))
    return 0 if bad == 0 else 1


def main():
    src = open(KERNEL).read()
    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                         ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p,
                                         ctypes.c_void_p]
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"w4a16.cu", 0, None, None)
    opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=sm_120", b"--std=c++17")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    log = ""
    if log_size.value > 1:
        buf = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace")
    print("nvrtcCompileProgram(sm_120) rc=%d" % rc)
    if log.strip():
        print("nvrtc log:\n" + log[:4000])
    if rc != 0:
        return 1
    ptx_size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
    ptx = ctypes.create_string_buffer(ptx_size.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    ptxt = ptx.value.decode()
    open("/tmp/w4a16_878.ptx", "w").write(ptxt)
    print("ptx bytes: %d" % ptx_size.value)
    for inst in ["cp.async.cg", "cp.async.ca", "cp.async.commit_group",
                 "cp.async.wait_group", "mma.sync.aligned.m16n8k16",
                 "ld.global.nc", "st.shared"]:
        print("  ptx %-28s %d" % (inst, ptxt.count(inst)))
    r = subprocess.run([PTXAS, "-arch=sm_120", "-v", "/tmp/w4a16_878.ptx", "-o",
                        "/tmp/w4a16_878.cubin"], capture_output=True, text=True)
    print("ptxas rc=%d" % r.returncode)
    print(r.stderr.strip())
    if r.returncode != 0:
        return 1
    d = subprocess.run([CUOBJDUMP, "-sass", "/tmp/w4a16_878.cubin"], capture_output=True, text=True)
    counts = {}
    for line in d.stdout.splitlines():
        m = re.search(r"/\*[0-9a-f]+\*/\s+([A-Z][A-Z0-9_.]+)", line)
        if m:
            op = m.group(1)
            counts[op] = counts.get(op, 0) + 1
    print("sass instruction histogram (top):")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:18]:
        print("  %-18s %d" % (k, v))
    for k in sorted(counts):
        if "LDGSTS" in k or "CPASYNC" in k or "UMMA" in k or "HMMA" in k:
            print("  interesting: %-18s %d" % (k, counts[k]))
    return cpu_verify_decode()


if __name__ == "__main__":
    sys.exit(main())
