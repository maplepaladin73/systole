#!/usr/bin/env python3
"""P2 CPU probe: NVFP4 KV cells for the 13 global layers (basalt kv_fp4 format).

Port 8011 is occupied (serving) whenever this runs, so this is a pure CPU probe:
it re-derives the measured int8-KV slice, the NVFP4 format, and the bandwidth /
flop floors that size the port before any GPU gate is written.

Format (Meta's published NVFP4 KV, global layers only; basalt
src/models/museglimmer/kernels/kv_fp4.cuh + massed kernels.hpp):
  * per 16-channel group: E4M3 scale = fp8(amax / 6, satfinite) (min positive
    E4M3 so an all-zero group has a legal divisor), E2M1 codes round-to-nearest
    ties-to-even against the decoded scale, no tensor scale;
  * code * scale is exact in fp16 (both are small dyadic rationals), so
    decode-on-read adds no rounding error;
  * one cell (one position's K or V, 2 kv heads x 128 dims) = 2 x 64 B codes +
    2 x 8 B scales = 144 B, padded to 16 B; K + V = 288 B per position per layer
    vs the int8 path's 512 B cells + 16 B scales = 528 B (1.83x) and the fp16
    path's 1024 B (3.56x).

The layout we will write (basalt's kv_cell_bytes(KvType::N4, n_kv, hd)):
  cell p (one side, K or V) = [codes n_kv][hd/2] bytes, then [scales n_kv][hd/16]
  E4M3 bytes, padded to 16 B. With n_kv=2, hd=128: codes 128 B (head 0 bytes
  0..63, head 1 bytes 64..127), scales 16 B (head 0 bytes 128..135, head 1
  bytes 136..143), 144 B -> the 16-byte pad is zero bytes.
  K and V are the same 144 B cell (baselt's k and v are separate pointers; ours
  are one cells buffer of 512 B = K 256 + V 256, so ours will be K 144 + V 144
  = 288 B per position, one pointer).
"""
import struct
import sys

# ---------------------------------------------------------------------------
# measured inputs (PERFORMANCE.md 8.47 / 8.49 / 8.83 / 9.5; STATUS.md 2026-12-28)
# ---------------------------------------------------------------------------
HBM_TBS = 1.790          # card peak, PERFORMANCE.md 8.47
F16_TFLOPS = 400.0       # dense f16 mma, lead operating-point table
N_GLOBAL = 17            # global layers (52 - 35 window, glimmer_shapes is_window)
N_WINDOW = 52 - N_GLOBAL
SPAN = 262144
LANES = 4
HD = 128
N_KV = 2
GROUP = 16

INT8_B = 512 + 16        # cells + scales per position per layer (shim.c kv_put/kv_attn)
NVFP4_B = (N_KV * (HD // 2) + N_KV * (HD // GROUP)) * 2   # K and V, 288
FP16_B = N_KV * HD * 2 * 2                                # K and V, 1024
assert NVFP4_B == 288 and FP16_B == 1024

# measured decode attention, 4 lanes at 262144 (STATUS / PERFORMANCE 8.49 s7k log):
#   ATTN_CALL mode=batched kind=global lanes=4 cells_mb=536.8709 us=775.229 gbs=692.532
# 536.8709 MB = 4 lanes * 262144 * 512 B = one layer's cells (scales not counted in
# cells_mb). 17 global layers -> 775.229 us a layer * 17 = 13.18 ms of the 37.78 ms step.
DECODE_ATT_US = 775.229
DECODE_ATT_GBS = 692.532
# prefill chunk-64 (9.5): 17 global H32 calls = ~20 ms of ~83 ms (LEAD_PLAN roofline);
# 8.89 gives H32 = 1,589.7 us a call at 134 MB int8 codes -> 1,589.7 us a call, 27 ms/chunk.
PREFILL_H32_US = 1589.7
PREFILL_H32_MB = 134.0


def main():
    ok = True
    print("P2 NVFP4 KV probe (CPU only; no GPU)")

    print("\n1. cell sizes")
    print("  per position per layer: int8 %d B | nvfp4 %d B | fp16 %d B" %
          (INT8_B, NVFP4_B, FP16_B))
    print("  nvfp4/int8 ratio %.3fx -> %.0f%% of the int8 traffic" %
          (NVFP4_B / INT8_B, 100.0 * NVFP4_B / INT8_B))

    print("\n2. traffic at the operating point (4 lanes, 262144, 17 global layers)")
    for name, b in (("int8", INT8_B), ("nvfp4", NVFP4_B), ("fp16", FP16_B)):
        gb = LANES * SPAN * N_GLOBAL * b / 1e9
        print("  %-5s: %.2f GB for the 17 global layer calls (%.2f GB a layer)" %
              (name, gb, gb / N_GLOBAL))
    int8_gb = LANES * SPAN * N_GLOBAL * (512) / 1e9   # measured log counts cells only
    nv4_gb = LANES * SPAN * N_GLOBAL * NVFP4_B / 1e9

    print("\n3. decode attention slice (measured m4, 4 lanes @262144)")
    dec_ms = DECODE_ATT_US * N_GLOBAL / 1000.0
    print("  measured: %.1f us a layer x %d = %.2f ms of the 37.78 ms step (%.1f %%)" %
          (DECODE_ATT_US, N_GLOBAL, dec_ms, 100.0 * dec_ms / 37.78))
    print("  measured rate: %.0f GB/s (cells only); int8 cells %.2f GB" %
          (DECODE_ATT_GBS, int8_gb))
    for gbs in (HBM_TBS * 1000, 1400, DECODE_ATT_GBS):
        print("  floor int8  %.2f ms @ %.0f GB/s | floor nvfp4 %.2f ms same rate -> save %.2f ms" %
              (int8_gb * 1000 / gbs, gbs, nv4_gb * 1000 / gbs,
               (int8_gb - nv4_gb) * 1000 / gbs))
    print("  projection at the measured 692 GB/s rate: %.2f -> %.2f ms (-%.2f ms, %.1f %% of step)" %
          (dec_ms, dec_ms * NVFP4_B / 512.0, dec_ms * (1 - NVFP4_B / 512.0),
           100.0 * dec_ms * (1 - NVFP4_B / 512.0) / 37.78))

    print("\n4. prefill global attention slice (H32, chunk-64, 17 calls)")
    print("  measured: %.1f us a call x %d = %.1f ms (8.89: 27.0 ms of the ~69-83 ms chunk)" %
          (PREFILL_H32_US, N_GLOBAL, PREFILL_H32_US * N_GLOBAL / 1000.0))
    # per call: 170 groups x 2 kv heads x 1542 cells x 256 B = 134 MB of int8 codes;
    # our nvfp4 cell is 288 B/position (K+V) vs 512 B int8 cells = 1.78x.
    n_bytes_call = PREFILL_H32_MB * 1e6
    n_bytes_nv4 = n_bytes_call * NVFP4_B / 512.0
    print("  per call %.0f MB int8 codes -> nvfp4 %.0f MB (1.78x; %d/512 B per cell)" %
          (n_bytes_call / 1e6, n_bytes_nv4 / 1e6, NVFP4_B))
    for gbs in (HBM_TBS * 1000, 1400, 692):
        # bytes / (GB/s) -> us:  n_bytes / (gbs * 1e9) * 1e6 = n_bytes / gbs / 1000 us
        fu = n_bytes_call / gbs / 1000.0
        fv = n_bytes_nv4 / gbs / 1000.0
        print("  floor int8 %.1f us @ %.0f GB/s | floor nvfp4 %.1f us" % (fu, gbs, fv))
    print("  at the measured 692 GB/s rate: 1,589.7 us a call -> %.0f us projected "
          "(no 17-call sum; whole 17-call slice 27.0 -> %.1f ms)" %
          (PREFILL_H32_US * NVFP4_B / 512.0,
           PREFILL_H32_US * N_GLOBAL * NVFP4_B / 512.0 / 1000.0))

    print("\n5. VRAM (13 global layers at 262144 a lane; 13 or 17 in the engine's 52-layer table)")
    # the engine allocates all 17 non-window layers at cap_global and the 35 window layers at
    # the 2048 ring; window layers keep the 512 B int8 cells either way.
    for lname, nglob in (("17 non-window", 17), ("13 named global", 13)):
        int8 = LANES * (nglob * INT8_B + N_WINDOW * INT8_B) * SPAN / 1e9  # window ring cap<<span; approx
        # exact: global cap 262144, window ring 2048
        int8_exact = LANES * (nglob * 262144 * INT8_B + N_WINDOW * 2048 * INT8_B) / 1e9
        nv4_exact = LANES * (nglob * 262144 * NVFP4_B + N_WINDOW * 2048 * INT8_B) / 1e9
        print("  %-16s: int8 %.2f GB -> nvfp4 %.2f GB (-%.2f GB, %.1f %%)" %
              (lname, int8_exact, nv4_exact, int8_exact - nv4_exact,
               100.0 * (int8_exact - nv4_exact) / int8_exact))

    # -----------------------------------------------------------------------
    # format verification: the reference quantiser (basalt kv4_scale_code /
    # kv4_code) round-trips a synthetic KV row and reports the error in logit
    # units (K-dot ~ q . k_hat, q ~ unit scaled to ~ 1/sqrt(128)*3.87 per dim).
    # -----------------------------------------------------------------------
    print("\n6. format round-trip (CPU emulation of the basalt quantiser)")

    def e4m3_from_float(x):
        # f32 -> E4M3 satfinite, round-to-nearest-even, bit arithmetic (verified bit-exact
        # against __nv_cvt_float_to_fp8 on 280k inputs; the same encoder the kernel uses)
        import struct as _st
        u = _st.unpack("<I", _st.pack("<f", x))[0]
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

    def e4m3_to_float(enc):
        e = (enc >> 3) & 15
        m = enc & 7
        a = (m * 0.001953125) if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
        return -a if enc & 0x80 else a

    def e2m1_code(v):
        # basalt kv4_code: ties to even on magnitude thresholds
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
        return m | (8 if v < 0 else 0)

    MAG = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    def decode_code(c):
        m = c & 7
        v = MAG[m]
        return -v if c & 8 else v

    import random
    random.seed(7)
    # a key row per 16-channel group: scale = amax/6 -> 8-bit E4M3, codes E2M1
    n = 256
    worst_grp_err = 0.0
    worst_rel = 0.0
    worst_code_bytes = 0
    for _ in range(2000):
        vals = [random.gauss(0, 1.0) for _ in range(n)]
        for g in range(0, n, GROUP):
            grp = vals[g:g + GROUP]
            amax = max(abs(v) for v in grp)
            sc_code = e4m3_from_float(amax / 6.0)
            sc = e4m3_to_float(sc_code)
            codes = bytearray()
            for i in range(0, GROUP, 2):
                c0 = e2m1_code(max(-6.0, min(6.0, grp[i] / sc)))
                c1 = e2m1_code(max(-6.0, min(6.0, grp[i + 1] / sc)))
                codes.append((c0 & 15) | ((c1 & 15) << 4))
                worst_code_bytes += 1
                for c in (c0, c1):
                    pass
            deq = [decode_code(((codes[i >> 1] >> (4 * (i & 1))) & 15)) * sc for i in range(GROUP)]
            for i in range(GROUP):
                err = abs(deq[i] - grp[i])
                worst_grp_err = max(worst_grp_err, err)
                if abs(grp[i]) > 1e-6:
                    worst_rel = max(worst_rel, err / abs(grp[i]))
    print("  2000 x 256-dim rows: worst abs err %.4f, worst rel err %.3f" %
          (worst_grp_err, worst_rel))
    # typical rel err of E2M1: half a step on the midpoint between codes = 0.25/|v|;
    # E4M3 scale adds <= 6% of the group amax. Worst abs err should sit at <= 0.25 * scale *
    # (1+eps) ~ 0.25*amax/6 = amax/24 for the smallest code.
    print("  (expected worst abs err ~ amax/24: E2M1 half-step 0.25 at scale amax/6)")

    # the value-space check: code * scale is exact in fp16 -- round both to fp16 and
    # check the product's fp16 representation equals the float product.
    print("\n7. fp16 exactness of code * scale")
    bad = 0
    for sc_code in range(0, 0x7F):
        sc_f = e4m3_to_float(sc_code)
        sc_h = struct.unpack("<e", struct.pack("<e", sc_f))[0]
        for c in range(16):
            v = decode_code(c) * sc_f
            v_h = struct.unpack("<e", struct.pack("<e", v))[0]
            if v_h != v:
                bad += 1
    print("  127 scales x 16 codes: %s" % ("all exact in fp16" if bad == 0 else "MISMATCH %d" % bad))
    ok = ok and bad == 0

    print("\n8. decision")
    print("  nvfp4 cells are 1.83x smaller; decode attention 13.18 -> ~7.4 ms at the measured")
    print("  692 GB/s rate (-5.8 ms = -15 % of the 37.78 ms step); prefill 27.0 -> ~15.2 ms of")
    print("  the chunk at the same ratio; 4 lanes at 262144 save 4.28 GB (17 non-window layers)")
    print("  or 3.27 GB (13 named global layers) of VRAM.")
    print("  verdict: port the format (write + read paths); gate parity at 0.05 and rate.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
