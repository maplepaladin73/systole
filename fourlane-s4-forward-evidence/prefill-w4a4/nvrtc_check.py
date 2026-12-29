#!/usr/bin/env python3
"""CPU-only checks of the P3 W4A4 prefill kernels.

1. NVRTC compile of a4_kernel.cu for sm_120 (a compiler call, no GPU touched),
   then ptxas for sm_120 to read back registers / spills / shared bytes and
   the SASS histogram (LDGSTS ring, HMMA/MXFP4 mma, LDSM ldmatrix).
2. CPU emulation of the quantization arithmetic (E4M3 RNE satfinite scale +
   E2M1 RNE satfinite codes, the basalt fp4_dense_quant.cu formula) on random
   rows: the reconstruction bound |x_dec - x| <= 0.18*amax + 1e-6.
3. CPU emulation of the code-order convention end to end: a plain-order
   weight plane is pack-swizzled into the device order, the quantizer writes
   its bytes in the same order, and the m16n8k64 fragment reads the device
   bytes linearly (k' = 2*byte): the product equals the plain-order f32
   reference.  This is the check that the byte order/scale alignment of the
   kernel is right without a GPU.
"""
import ctypes
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a4_kernel.cu")
PTXAS = "/usr/local/cuda/bin/ptxas"
CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
Q = [0, 4, 1, 5, 2, 6, 3, 7]  # device byte j <- plain pair Q[j]


def e4m3_value(b):
    s = (b >> 7) & 1
    e = (b >> 3) & 15
    m = b & 7
    if e == 15 and m == 7:
        v = 480.0
    elif e == 0:
        v = m / 512.0
    else:
        v = (1 + m / 8.0) * 2.0 ** (e - 7)
    return -v if s else v


def e4m3_rne_sat(x):
    """Nearest e4m3 (RNE on the 3-bit mantissa, ties to even), satfinite at 448."""
    if x != x:
        return 0x7F
    if x > 448.0:
        x = 448.0
    if x < -448.0:
        x = -448.0
    sign = 0x80 if x < 0 else 0
    a = abs(x)
    best = 0
    bestd = None
    for b in range(0x7F):
        v = e4m3_value(b)
        d = abs(v - a)
        if bestd is None or d < bestd - 1e-15:
            best = b
            bestd = d
        elif abs(d - bestd) <= 1e-15:
            # tie: even mantissa wins
            if (b & 1) == 0:
                best = b
    return sign | best


def e2m1_rne_sat(x):
    if x != x:
        return 0
    if x > 6.0:
        x = 6.0
    if x < -6.0:
        x = -6.0
    sign = 8 if x < 0 else 0
    a = abs(x)
    best = 0
    bestd = None
    for n in range(8):
        d = abs(E2M1[n] - a)
        if bestd is None or d < bestd - 1e-15:
            best = n
            bestd = d
        elif abs(d - bestd) <= 1e-15:
            if (n & 1) == 0:
                best = n
    return sign | best


def quantize_row(vals):
    """A4 quantizer on one f32 row (plain k order).  Returns (device bytes, scale
    bytes, g, x_dec_plain) with the interleaved device byte order."""
    cols = len(vals)
    nb = cols // 16
    amax = max(abs(v) for v in vals)
    g = amax / (6.0 * 448.0) if amax > 0 else 0.0
    inv_g = 1.0 / g if g > 0 else 0.0
    codes = [0] * (cols // 2)
    scales = [0] * nb
    xdec = [0.0] * cols
    for gi in range(nb):
        vs = vals[gi * 16:(gi + 1) * 16]
        m = max(abs(v) for v in vs)
        sb = e4m3_rne_sat(m * inv_g * (1.0 / 6.0))
        sd = e4m3_value(sb)
        sd_g = sd * g
        inv = (1.0 / sd_g) if sd_g > 0 else 0.0
        scales[gi] = sb
        for j in range(8):
            p = Q[j]
            n0 = e2m1_rne_sat(vs[2 * p] * inv)
            n1 = e2m1_rne_sat(vs[2 * p + 1] * inv)
            codes[gi * 8 + j] = n0 | (n1 << 4)
            xdec[gi * 16 + 2 * p] = E2M1[n0 & 7] * (-1 if n0 & 8 else 1) * sd * g
            xdec[gi * 16 + 2 * p + 1] = E2M1[n1 & 7] * (-1 if n1 & 8 else 1) * sd * g
    return codes, scales, g, xdec


def swizzle_host(codes):
    """glimmer.codes_swizzle (device_plane = swizzle(host plain-order plane))."""
    c = list(codes)
    for pz in range(0, len(c) - 7, 8):
        b = c[pz:pz + 8]
        c[pz:pz + 8] = [b[0], b[4], b[1], b[5], b[2], b[6], b[3], b[7]]
    return c


def decode_device_plane(codes, scales, cols):
    """Decode a device plane the way the kernel's fragment reads it: device byte
    offset o = mma k' pair (2o, 2o+1), scales per 8 device bytes."""
    out = [0.0] * cols
    for b in range(cols // 2):
        s = e4m3_value(scales[b // 8])
        byte = codes[b]
        e = E2M1[byte & 7]
        if byte & 8:
            e = -e
        h = E2M1[byte >> 4]
        if byte & 8:
            pass
        if byte >> 4 >= 8:
            h = -h
        out[2 * b] = e * s
        out[2 * b + 1] = h * s
    return out


def cpu_checks():
    import random
    rng = random.Random(1203)
    worst = 0.0
    bad = 0
    for trial in range(40):
        cols = 256
        scale = rng.choice([0.01, 0.3, 1.0, 7.0, 60.0])
        vals = [rng.gauss(0.0, scale) for _ in range(cols)]
        if trial == 0:
            vals[3] = 0.0
        if trial == 1:
            vals = [0.0] * cols
        codes, scales, g, xdec = quantize_row(vals)
        amax = max(abs(v) for v in vals)
        for i in range(cols):
            d = abs(xdec[i] - vals[i])
            if d > worst:
                worst = d
            if d > 0.18 * amax + 1e-6:
                bad += 1
    print("cpu quantize bound: worst %.3g, violations %d/40 rows" % (worst, bad))
    if bad:
        return 1

    # convention end-to-end: plain weight plane -> device swizzle; quantizer
    # device bytes; the linear device-byte read of both gives the plain product
    rows, cols = 3, 128
    host_plain = [rng.randrange(256) for _ in range(rows * (cols // 2))]
    wscales = [rng.randrange(128) for _ in range(rows * (cols // 16))]
    ok = 0
    for t in range(4):
        vals = [rng.gauss(0.0, 2.0) for _ in range(cols)]
        acodes, ascales, g, xdec = quantize_row(vals)
        wdev = swizzle_host(host_plain)
        # true plain product (host plain weight x decoded activation in plain order)
        for r in range(rows):
            acc_true = 0.0
            for k in range(cols):
                pbyte = host_plain[r * (cols // 2) + k // 2]
                nib = (pbyte & 15) if (k % 2 == 0) else (pbyte >> 4)
                wv = E2M1[nib & 7] * (-1 if nib & 8 else 1) * e4m3_value(wscales[r * (cols // 16) + k // 16])
                acc_true += wv * xdec[k]
            # kernel semantics: weight device byte o, activation device byte o
            # (byte o carries the same true k on both sides), scale group o//8
            acc_k = 0.0
            wbase = r * (cols // 2)
            for grp in range(cols // 16):
                wsc = e4m3_value(wscales[r * (cols // 16) + grp])
                asc = e4m3_value(ascales[grp])
                s = wsc * asc
                for j in range(8):
                    wb = wdev[wbase + grp * 8 + j]
                    ab = acodes[grp * 8 + j]
                    w0 = E2M1[wb & 7] * (-1 if wb & 8 else 1)
                    w1 = E2M1[(wb >> 4) & 7] * (-1 if (wb >> 4) & 8 else 1)
                    a0 = E2M1[ab & 7] * (-1 if ab & 8 else 1)
                    a1 = E2M1[(ab >> 4) & 7] * (-1 if (ab >> 4) & 8 else 1)
                    acc_k += s * (w0 * a0 + w1 * a1)
            acc_k *= g
            if abs(acc_k - acc_true) <= 1e-4 * max(1.0, abs(acc_true)):
                ok += 1
    print("cpu code-order convention: %d/%d rows agree" % (ok, 4 * rows))
    if ok != 4 * rows:
        return 1
    return 0


def main():
    src = open(KERNEL).read()
    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                         ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p,
                                         ctypes.c_void_p]
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"a4.cu", 0, None, None)
    opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=sm_120a", b"--std=c++17")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    log = ""
    if log_size.value > 1:
        buf = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace")
    print("nvrtcCompileProgram(sm_120a) rc=%d" % rc)
    if log.strip():
        print("nvrtc log:\n" + log[:4000])
    if rc != 0:
        return 1
    ptx_size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
    ptx = ctypes.create_string_buffer(ptx_size.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    _ptx = os.path.join(os.path.dirname(KERNEL), ".a4.ptx"); _cub = os.path.join(os.path.dirname(KERNEL), ".a4.cubin")
    open(_ptx, "wb").write(ptx.value)
    r = subprocess.run([PTXAS, "-arch=sm_120a", "-v", _ptx, "-o", _cub],
                       capture_output=True, text=True)
    print("ptxas rc=%d" % r.returncode)
    for line in (r.stderr or "").splitlines():
        if "Used" in line or "spill" in line or "Function" in line or "bytes" in line:
            print("  " + line.strip())
    if r.returncode != 0:
        return 1
    d = subprocess.run([CUOBJDUMP, "-sass", _cub], capture_output=True, text=True)
    if d.returncode == 0:
        hist = {}
        for line in d.stdout.splitlines():
            m = re.search(r"\*/\s+(?:@!?P\w+\s+)?([A-Z0-9][A-Z0-9._]*)", line)
            if m:
                op = m.group(1).split(".")[0]
                hist[op] = hist.get(op, 0) + 1
        want = ["LDGSTS", "LDSM", "HMMA", "OMMA", "QMMA", "IMMA", "F2FP", "CVT", "PRMT"]
        print("sass:", ", ".join("%s=%d" % (k, sum(v for op, v in hist.items() if op.startswith(k))) for k in want))
        mx = [op for op in hist if "MX" in op or "FP4" in op or "NVF4" in op or "E2M1" in op or "UE4M3" in op]
        if mx:
            print("fp4 sass ops:", ", ".join("%s=%d" % (op, hist[op]) for op in sorted(mx)))
    for f in (_ptx, _cub):
        try:
            os.remove(f)
        except OSError:
            pass
    return cpu_checks()


if __name__ == "__main__":
    sys.exit(main())
