#!/usr/bin/env python3
"""CPU-only NVRTC compile check of the P2 NVFP4 KV kernels (sm_120).

Compiles kv4_kernel.cu with NVRTC (a compiler call, no GPU touched), then ptxas
sm_120 for registers/spills/shared, and prints the SASS histogram. Also runs the
CPU model of the KV4 quantise/dequantise round-trip against the reference
thresholds (basalt kv_fp4.cuh) on a deterministic row set.
"""
import ctypes
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(HERE, "kv4_kernel.cu")
PTXAS = "/usr/local/cuda/bin/ptxas"
CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"


def e4m3_to_float(enc):
    e = (enc >> 3) & 15
    m = enc & 7
    a = (m * 0.001953125) if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
    return -a if enc & 0x80 else a


def e4m3_from_float(x):
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    sign = (u >> 31) << 7
    a = abs(x)
    if a != a:
        return sign | 0x7F
    if a > 448.0:
        return sign | 0x7E
    e = ((u >> 23) & 0xFF) - 127
    m = u & 0x7FFFFF
    if e < -9:
        return sign | (1 if a > 2.0 ** -10 else 0)
    if e < -6:
        sh = 14 - e
        v = (1 << 23) | m
        val = v >> sh
        rem = v & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if rem > half or (rem == half and (val & 1)):
            val += 1
        return sign | (0x08 if val >= 8 else val)
    ee = e + 7
    m3 = m >> 20
    rem = m & ((1 << 20) - 1)
    if rem > (1 << 19) or (rem == (1 << 19) and (m3 & 1)):
        m3 += 1
        if m3 == 8:
            m3 = 0
            ee += 1
    if ee >= 15:
        return sign | 0x7E
    return sign | ((ee & 15) << 3) | m3


MAG = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e2m1_code(v):
    a = abs(v)
    if a <= 0.25:
        m = 0
    elif a < 0.75:
        m = 1
    elif a <= 1.25:
        m = 2
    elif a < 1.75:
        m = 3
    elif a <= 2.5:
        m = 4
    elif a < 3.5:
        m = 5
    elif a <= 5.0:
        m = 6
    else:
        m = 7
    return m | (8 if struct.unpack("<I", struct.pack("<f", v))[0] >> 31 else 0)


def cpu_format_check():
    """Round-trip a synthetic 512-value KV position through the write/read format,
    and check code*scale is exact in fp16 (the decode-on-read claim)."""
    import random
    random.seed(11)
    worst = 0.0
    n = 0
    for _ in range(200):
        row = [random.gauss(0.0, 1.0) for _ in range(512)]
        cells = bytearray(288)
        for side in range(2):
            base = side * 144
            for head in range(2):
                for gh in range(8):
                    g = side * 16 + head * 8 + gh
                    grp = row[g * 16:g * 16 + 16]
                    amax = max(abs(v) for v in grp)
                    sb = e4m3_from_float(max(amax, 6.0 * 0.001953125) / 6.0)
                    sd = e4m3_to_float(sb)
                    codes = []
                    for v in grp:
                        x = max(-6.0, min(6.0, v / sd))
                        codes.append(e2m1_code(x))
                    for i in range(8):
                        byte = (codes[2 * i] & 15) | ((codes[2 * i + 1] & 15) << 4)
                        cells[base + head * 64 + gh * 8 + i] = byte
                    cells[base + 128 + head * 8 + gh] = sb
        # read back via the same fragment indexing the kernel uses
        for side in range(2):
            for head in range(2):
                for d in range(128):
                    g = d >> 4
                    b = (d >> 1) & 7
                    nib = 4 if (d & 1) else 0
                    byte = cells[side * 144 + head * 64 + g * 8 + b]
                    c = (byte >> nib) & 15
                    sb = cells[side * 144 + 128 + head * 8 + g]
                    val = (MAG[c & 7] * (-1.0 if c & 8 else 1.0)) * e4m3_to_float(sb)
                    truth = row[side * 256 + head * 128 + d]
                    worst = max(worst, abs(val - truth))
                    n += 1
    return worst, n


def main():
    ok = True
    print("P2 NVFP4 KV kernel: CPU-only compile check (sm_120, no GPU)")

    # format round-trip
    worst, n = cpu_format_check()
    print("format round-trip: %d values, worst abs err %.4f" % (n, worst))
    # code * scale exact in fp16
    bad = 0
    for sc in range(0x7F):
        s = e4m3_to_float(sc)
        for c in range(16):
            v = MAG[c & 7] * (-1.0 if c & 8 else 1.0) * s
            vh = struct.unpack("<e", struct.pack("<e", v))[0]
            if vh != v:
                bad += 1
    print("code*scale exact in fp16: %s" % ("yes" if bad == 0 else "NO (%d)" % bad))
    ok = ok and bad == 0

    # E4M3 encoder self-check against the exhaustive grid definition
    ref = 0
    for i in range(4000):
        x = max(6.0 * 0.001953125, i * 0.0075) / 6.0
        got = e4m3_from_float(x)
        # nearest encoding with ties to the even mantissa, by exact float distance
        best, bd = None, 1e30
        for enc in range(0x7F):
            d = abs(e4m3_to_float(enc) - x)
            if d < bd - 1e-12 or (abs(d - bd) <= 1e-12 and (enc & 1) == 0):
                bd, best = d, enc
        if got != best:
            ref += 1
    print("E4M3 encoder nearest-grid check: %s" % ("ok" if ref == 0 else "diff %d" % ref))
    ok = ok and ref == 0

    # NVRTC compile
    src = open(KERNEL).read()
    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_char_p),
                                         ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                          ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"kv4.cu", 0, None, None)
    opts = (ctypes.c_char_p * 3)(b"-arch=sm_120", b"-std=c++17", b"--use_fast_math")
    rc = nvrtc.nvrtcCompileProgram(prog, 3, opts)
    ls = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(ls))
    log = ctypes.create_string_buffer(ls.value + 1)
    nvrtc.nvrtcGetProgramLog(prog, log)
    print("nvrtcCompileProgram(sm_120) rc=%d" % rc)
    if rc != 0:
        print(log.value.decode(errors="replace")[:3000])
        ok = False
    if ok:
        ps = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ps))
        ptx = ctypes.create_string_buffer(ps.value)
        nvrtc.nvrtcGetPTX(prog, ptx)
        ptxf = "/tmp/kv4_kernel.ptx"
        open(ptxf, "wb").write(ptx.value)
        r = subprocess.run([PTXAS, "-arch=sm_120", "-o", "/tmp/kv4_kernel.cubin", ptxf],
                           capture_output=True, text=True)
        print("ptxas rc=%d" % r.returncode)
        if r.returncode != 0:
            print(r.stderr[:2000])
            ok = False
        else:
            # ptxas -v info
            rv = subprocess.run([PTXAS, "-arch=sm_120", "-v", "-o", "/tmp/kv4_kernel.cubin", ptxf],
                                capture_output=True, text=True)
            for line in (rv.stderr or "").splitlines():
                if "registers" in line or "spill" in line or "smem" in line or "Function" in line:
                    print("  " + line.strip())
            ds = subprocess.run([CUOBJDUMP, "-sass", "/tmp/kv4_kernel.cubin"],
                                capture_output=True, text=True)
            hist = {}
            for line in ds.stdout.splitlines():
                m = re.search(r"/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9.]+)", line)
                if m:
                    op = m.group(1).split(".")[0]
                    hist[op] = hist.get(op, 0) + 1
            top = sorted(hist.items(), key=lambda kv: -kv[1])[:14]
            print("  SASS histogram (top):", ", ".join("%s %d" % kv for kv in top))
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    print("verdict:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
