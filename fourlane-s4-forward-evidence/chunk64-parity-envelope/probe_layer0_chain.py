#!/usr/bin/env python3
"""Chunk-64 parity envelope: emulate layer 0's f16 tensor-core chain vs the f32 reference.

Issue #38 asks whether the measured worst logit drift 0.857 (zz_s7w_chunk64, 64/64 argmax
equal) and the per-layer residual drift 2.75e-2 (zz_dbg64c) are what the f16 tensor-core
prefill arithmetic predicts against the f32 serial reference, or a precision leak.

CPU only (port 8011 occupied).  Models, on the real layer-0 weights of the pack, one token
row (`token_embd` 954, the fixture's prompt token 0) through:
  * p64 (p64_kernel.cu): x f32 -> f16 once; weight e2m1*e4m3 rounded by mul.f16x2 to f16;
    mma m16n8k16 accumulating in f32 over groups in group order; epilogue * ts;
  * the serial f32 path (gemv_nvfp4 / glimmer_ref): weight e2m1 * e4m3 * ts in f32, x f32,
    f32 row-order dot; the rest elementwise in f32.

Stages compared (measured zz_dbg64b row 0: qg 7.8e-4, o 1.5e-2, gu 2.8e-2, mlp 0.742,
resid 2.75e-2): qg, o, gu, uu, mlp, resid.  "worst" is the max |d| of the layer's output
vector; |d|/max is reported against the measured 7.8e-4 (qg) and 0.742 (mlp).
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "prototype", "tools"))
import glimmer_ref as G  # noqa: E402
import pack_ref as P  # noqa: E402

PACK = os.path.expanduser(os.environ.get("BLOOD_PACK", "~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt"))


def e4m3_tables():
    h = np.zeros(256, dtype=np.float16)
    f = np.zeros(256, dtype=np.float32)
    for b in range(256):
        v = P.ue4m3(b)
        h[b] = np.float16(v)
        f[b] = np.float32(v)
    return h, f


E2M1H = np.array(P.E2M1, dtype=np.float16)
E2M1F = np.array(P.E2M1, dtype=np.float32)
E4H, E4F = e4m3_tables()


class Tensor:
    """One NVFP4 tensor plane + its scales, loaded once."""

    def __init__(self, name):
        hdr = P.read_header(PACK)
        meta = json.loads(P.read_section(PACK, hdr, "meta"))
        codes, tiled, K, rows = P.load_planes(PACK, hdr, meta, name)
        scale_bytes = P.untile_scales(tiled, rows, K)
        ts = P.f32_tensor(PACK, hdr, meta, P.stem(name) + ".scale")
        self.K, self.rows, self.ts = K, rows, ts
        g = K // 16
        c = np.frombuffer(codes, dtype=np.uint8).reshape(rows, g, 8)
        nib = np.empty((rows, g, 16), dtype=np.uint8)
        nib[:, :, 0::2] = c & 0x0F
        nib[:, :, 1::2] = c >> 4
        sc = np.frombuffer(bytes(scale_bytes), dtype=np.uint8).reshape(rows, g)
        # p64 weight: e2m1 * e4m3 in f16 (mul.f16x2 rounds the product)
        self.w16 = (E2M1H[nib] * E4H[sc][:, :, None]).astype(np.float16).reshape(rows, K)
        # f32 reference weight: e2m1 * (e4m3 * ts) in f32
        self.w32 = (E2M1F[nib] * (E4F[sc] * np.float32(ts))[:, :, None]).astype(np.float32).reshape(rows, K)

    def matmul_chain(self, x_f32):
        """(f16 chain y_p64, f32 serial y_ref), each shape rows."""
        rows, K = self.rows, self.K
        xh = x_f32.astype(np.float16)
        g = K // 16
        wg = self.w16.reshape(rows, g, 16).astype(np.float64)
        xg = xh.astype(np.float64).reshape(g, 16)
        y64 = np.zeros(rows, dtype=np.float32)
        for gi in range(g):
            acc = (wg[:, gi, :] @ xg[gi]).astype(np.float32)
            y64 = (y64 + acc).astype(np.float32)
        y16 = (y64 * np.float32(self.ts)).astype(np.float32)
        y32 = (self.w32 @ x_f32).astype(np.float32)
        return y16, y32


def rms(v, w, eps):
    inv = np.float32(1.0 / np.sqrt(np.mean(v * v, dtype=np.float32) + np.float32(eps)))
    return (v * inv * w).astype(np.float32)


def silu_mul(g, u):
    return (g / (1.0 + np.exp(-g))) * u


def head_norm_rope(qk, dim, nh, scale, rope, eps, pos, inv_freq):
    """Per-head weightless rms norm (+ rope on window layers) of a [nh*dim] block, in place."""
    n = qk.size // dim
    for h in range(n):
        v = qk[h * dim:(h + 1) * dim]
        inv = np.float32(1.0 / np.sqrt(np.mean(v * v, dtype=np.float32) + np.float32(eps)))
        v = v * inv * np.float32(scale)
        if rope:
            half = dim // 2
            ang = np.float32(pos) * inv_freq
            c = np.cos(ang).astype(np.float32)
            s = np.sin(ang).astype(np.float32)
            lo, hi = v[:half].copy(), v[half:].copy()
            v[:half] = lo * c - hi * s
            v[half:] = hi * c + lo * s
        qk[h * dim:(h + 1) * dim] = v
    return qk


def attn_single(q, k, v, gate, nh, nkv, hd):
    """Attention of one query against its own cell (pos 0, one token), f32."""
    qd = nh * hd
    qh = q.reshape(nh, hd)
    kk = k.reshape(nkv, hd)
    vv = v.reshape(nkv, hd)
    rep = nh // nkv
    out = np.empty((nh, hd), dtype=np.float32)
    for h in range(nh):
        sc = np.float32(kk[h // rep] @ qh[h])
        out[h] = vv[h // rep]
    flat = out.reshape(qd) * (1.0 / (1.0 + np.exp(-gate.astype(np.float32))))
    return flat.astype(np.float32)


def main():
    n = 954
    p = G.Pack(PACK)
    m = G.Glimmer(p)
    x0 = np.ascontiguousarray(p.weight_rows("token_embd.weight", n, n + 1)[0])
    x0 = x0 * np.float32(1.0 / np.sqrt(np.mean(x0 * x0, dtype=np.float32) + np.float32(m.rms_eps)))
    an = p.bf16_vector("blk.0.attn_norm.weight", True)
    a = rms(x0, an, np.float32(1e-5))

    qgT = Tensor("blk.0.attn_qgkv.weight")
    qg16, qg32 = qgT.matmul_chain(a)
    print(f"qg: worst {np.abs(qg16 - qg32).max():.4g} (measured 7.8e-4)  "
          f"|qg|max {np.abs(qg32).max():.3g}")

    # heads: q (32 x 128) scaled + rope, gate, k (2 x 128) normed + rope, v (2 x 128)
    qd, kd = m.n_head * m.hd, m.n_kv * m.hd
    q_scale = np.float32(3.87) / np.sqrt(np.float32(m.hd))
    def split(qg):
        q = qg[:qd].reshape(-1).copy()
        gate = qg[qd:2 * qd].copy()
        k = qg[2 * qd:2 * qd + kd].reshape(-1).copy()
        v = qg[2 * qd + kd:].reshape(-1).copy()
        # q: normed per head, scaled, rope (window layer 0)
        q = head_norm_rope(q, m.hd, m.n_head, q_scale, True, np.float32(1e-5), 0, m.rope_inv_freq)
        k = head_norm_rope(k, m.hd, m.n_kv, np.float32(1.0), True, np.float32(1e-5), 0, m.rope_inv_freq)
        return q, gate, k, v
    q16, gate16, k16, v16 = split(qg16)
    q32, gate32, k32, v32 = split(qg32)
    attn16 = attn_single(q16, k16, v16, gate16, m.n_head, m.n_kv, m.hd)
    attn32 = attn_single(q32, k32, v32, gate32, m.n_head, m.n_kv, m.hd)
    print(f"attn: worst {np.abs(attn16 - attn32).max():.4g} (measured 9.6e-3)")

    # p64: res_gate is f32 on the p64 path too, then attn_output GEMM
    oT = Tensor("blk.0.attn_output.weight")
    o16, o32 = oT.matmul_chain(attn16)
    print(f"o: worst {np.abs(o16 - o32).max():.4g} (measured 1.5e-2)")

    # post attention norm + residual add
    pan = p.bf16_vector("blk.0.post_attention_norm.weight", True)
    post16 = rms(o16, pan, np.float32(1e-8))
    post32 = rms(o32, pan, np.float32(1e-8))
    r16 = (x0 + post16).astype(np.float32)
    r32 = (x0 + post32).astype(np.float32)
    print(f"resid after attn: worst {np.abs(r16 - r32).max():.4g} (measured 3.2e-2 normed resid)")

    fn = p.bf16_vector("blk.0.ffn_norm.weight", True)
    mm16 = rms(r16, fn, np.float32(1e-5))
    mm32 = rms(r32, fn, np.float32(1e-5))
    guT = Tensor("blk.0.ffn_gate.weight")
    uuT = Tensor("blk.0.ffn_up.weight")
    gu16, gu32 = guT.matmul_chain(mm16)
    uu16, uu32 = uuT.matmul_chain(mm16)
    print(f"gu: worst {np.abs(gu16 - gu32).max():.4g} (measured 2.8e-2)  "
          f"uu: worst {np.abs(uu16 - uu32).max():.4g} (measured 2.7e-2)")
    s16 = silu_mul(gu16, uu16)
    s32 = silu_mul(gu32, uu32)
    print(f"s = silu*up: worst {np.abs(s16 - s32).max():.4g} (measured 0.353)  "
          f"|s|max {np.abs(s32).max():.3g}")

    dT = Tensor("blk.0.ffn_down.weight")
    mlp16, mlp32 = dT.matmul_chain(s16)
    print(f"mlp: worst {np.abs(mlp16 - mlp32).max():.4g} (measured 0.742)  "
          f"|mlp|max {np.abs(mlp32).max():.3g}")
    pfn = p.bf16_vector("blk.0.post_ffw_norm.weight", True)
    f16 = (r16 + rms(mlp16, pfn, np.float32(1e-8))).astype(np.float32)
    f32 = (r32 + rms(mlp32, pfn, np.float32(1e-8))).astype(np.float32)
    print(f"resid: worst {np.abs(f16 - f32).max():.4g} (measured 2.75e-2)  "
          f"|resid|max {np.abs(f32).max():.3g}  rms {np.sqrt(np.mean(f32*f32)):.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
