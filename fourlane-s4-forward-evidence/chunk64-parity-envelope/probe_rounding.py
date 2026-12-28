#!/usr/bin/env python3
"""Chunk-64 parity envelope arithmetic probe (issue #38) -- CPU only.

The question: `zz_s7w_chunk64` measures worst logit drift 0.857 (of |logit| 15-19),
64/64 argmax equal, and a per-layer residual drift of ~2.75e-2 on layer 0 row 0
(PERFORMANCE.md 9.1b).  Is that what the f16 tensor-core prefill arithmetic
(p64: f16 x + f16 dequantised weight, mma f32 accumulate) predicts against the
f32 decode reference (serial f32 path: f32 x + exact f32 weight product), or is
some stage leaking more precision than the rounding explains?

No GPU: this probe emulates the two arithmetic chains in numpy on real layer-0
weights of the pack, and compares the predicted worst |d| of the GEMM stages with
the measured stage table (zz_dbg64b: qg 7.8e-4, gu/uu 2.8e-2, mlp 0.742,
resid 2.75e-2).

Chains emulated (from the kernel source):
  * p64 (p64_kernel.cu): weight = e2m1 (exact f16) * e4m3 (exact f16) rounded
    by mul.f16x2 to f16; x converted f32 -> f16 once (p64_cvt_x); each mma
    m16n8k16 multiplies f16 A (weight) by f16 B (x) and accumulates in f32 in
    group order (group = 16 values).  Epilogue d * ts (f32).
  * serial f32 path (gemv_nvfp4 / loop_matvec_host): weight = e2m1 * e4m3 * ts
    in f32, x in f32, sum in f32 row order.
The difference is: x's f16 rounding (2.4e-4 relative, half an f16 ulp), plus the
f16 rounding of weight * scale.  Everything else (group order, f32 accumulate)
is shared with the decode path's 8-token tensor-core kernel.

Run:  python3 probe_rounding.py [--quick]
"""
import json
import os
import sys
import argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "prototype", "tools"))
import pack_ref as P  # noqa: E402

PACK = os.path.expanduser(os.environ.get("BLOOD_PACK", "~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt"))


def tables():
    e2m1 = np.array(P.E2M1, dtype=np.float16)
    e4m3 = np.zeros(256, dtype=np.float16)
    e4m3f = np.zeros(256, dtype=np.float32)
    for b in range(256):
        v = P.ue4m3(b)
        e4m3[b] = np.float16(v)
        e4m3f[b] = np.float32(v)
    return e2m1, e4m3, e4m3f


E2M1, E4M3H, E4M3F = tables()


def nibbles(codes, rows, K):
    g = K // 16
    c = codes.reshape(rows, g, 8).astype(np.uint8)
    out = np.empty((rows, g, 16), dtype=np.uint8)
    out[:, :, 0::2] = c & 0x0F
    out[:, :, 1::2] = c >> 4
    return out


def weights_deq(codes, scales, rows, K, ts):
    """Return (w_f16, w_f32): the p64 kernel's weight and the exact f32 weight."""
    nib = nibbles(codes, rows, K)
    g = K // 16
    sc_h = E4M3H[scales.reshape(rows, g)]
    sc_f = E4M3F[scales.reshape(rows, g)]
    w_f16 = (E2M1[nib] * sc_h[:, :, None]).astype(np.float16)       # mul.f16x2
    w_f32 = E2M1[nib].astype(np.float32) * sc_f[:, :, None] * np.float32(ts)
    return w_f16.reshape(rows, K), w_f32.reshape(rows, K)


def gemm_p64(w_f16, x_f32, ts):
    """x f32 -> f16; group-order f32 accumulate of f16*f16 products; epilogue * ts."""
    rows, K = w_f16.shape
    xh = x_f32.astype(np.float16)
    g = K // 16
    wg = w_f16.reshape(rows, g, 16).astype(np.float64)
    xg = xh.astype(np.float64).reshape(g, 16)
    y = np.zeros(rows, dtype=np.float32)
    for gi in range(g):
        # the mma sums 16 f16*f16 exactly into f32, added to the f32 accumulator
        acc = (wg[:, gi, :] @ xg[gi]).astype(np.float32)
        y = (y + acc).astype(np.float32)
    return (y * np.float32(ts)).astype(np.float32)


def gemm_ref(w_f32, x_f32):
    """serial f32 reference: row-order f32 sum of w*x (x is the same f32 values)."""
    K = w_f32.shape[1]
    y = np.zeros(w_f32.shape[0], dtype=np.float32)
    wg = w_f32.reshape(w_f32.shape[0], K // 16, 16)
    xg = x_f32.reshape(K // 16, 16).astype(np.float32)
    for gi in range(K // 16):
        acc = np.zeros(w_f32.shape[0], dtype=np.float32)
        for k in range(16):
            acc = (acc + wg[:, gi, k] * np.float32(xg[gi, k])).astype(np.float32)
        y = (y + acc).astype(np.float32)
    return y


def load_tensor(name):
    hdr = P.read_header(PACK)
    meta = json.loads(P.read_section(PACK, hdr, "meta"))
    codes, tiled, K, rows = P.load_planes(PACK, hdr, meta, name)
    codes = np.frombuffer(codes, dtype=np.uint8).copy()
    scales = np.frombuffer(bytes(P.untile_scales(tiled, rows, K)), dtype=np.uint8).copy()
    ts = P.f32_tensor(PACK, hdr, meta, P.stem(name) + ".scale")
    return codes, scales, K, rows, ts


def run(which, n_x, seed, rows_sub):
    """rows_sub: number of rows of the tensor to take (must be multiple of 1)."""
    codes, scales, K, rows, ts = load_tensor(which)
    # take a contiguous window of rows (scales are row-major after untile)
    if rows_sub < rows:
        # keep it a 128-row multiple so untile is untouched
        assert rows_sub % 128 == 0
        r0 = 0
        codes_w = codes[r0 * (K // 2):(r0 + rows_sub) * (K // 2)]
        scales_w = scales.reshape(rows, K // 16)[r0:r0 + rows_sub].reshape(-1)
        w16, w32 = weights_deq(codes_w, scales_w, rows_sub, K, ts)
    else:
        w16, w32 = weights_deq(codes, scales, rows, K, ts)
    rng = np.random.default_rng(seed)
    xs = rng.standard_normal((n_x, K)).astype(np.float32)
    # layer input is a normalised residual (std ~1), which is what standard_normal gives
    worst = 0.0
    worst_rel = 0.0
    rms_list = []
    for i in range(n_x):
        x = xs[i]
        yp = gemm_p64(w16, x, ts)
        yr = gemm_ref(w32, x)
        d = np.abs(yp - yr)
        most = float(np.max(np.abs(yr)))
        w = float(d.max())
        worst = max(worst, w)
        worst_rel = max(worst_rel, w / max(most, 1e-9))
        rms_list.append(float(np.sqrt(np.mean(yp.astype(np.float64) ** 2))))
    print(f"{which}: K={K} rows={rows_sub if rows_sub < rows else rows} ts={ts:.6g}  "
          f"n_x={n_x}")
    print(f"  worst |d| over x: {worst:.4g}  worst relative {worst_rel:.4g}  "
          f"out rms {np.mean(rms_list):.4g}")
    print(f"  (reference max |y| ~ {most:.3g})")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    names = [
        # layer 0 (windowed): qgkv 6656->8704, out 4096? (k=4096 rows=6656), gate/up, down
        "blk.0.attn_qgkv.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
    ]
    # the pack's tensor names, verify
    hdr = P.read_header(PACK)
    meta = json.loads(P.read_section(PACK, hdr, "meta"))
    avail = [n for n in meta["tensors"] if n.startswith("blk.0.")]
    print("layer-0 tensors:", [n for n in avail if n.endswith(".weight")][:12])
    rows_sub = 2048 if args.quick else 8704
    n_x = 3 if args.quick else 8
    for nm in names:
        if nm not in meta["tensors"]:
            # try a name from avail
            cand = [n for n in avail if nm.split(".")[2] in n and n.endswith(".weight")]
            if cand:
                nm = cand[0]
            else:
                print("missing", nm)
                continue
        run(nm, n_x, 20261228, rows_sub)


if __name__ == "__main__":
    main()
