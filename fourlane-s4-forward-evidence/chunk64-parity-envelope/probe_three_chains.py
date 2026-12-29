#!/usr/bin/env python3
"""Chunk-64 parity envelope: three GEMM arithmetic chains against the f32 serial oracle.

CPU only (port 8011 occupied).  issue #38 observed stage diffs (zz_dbg64c layer 0 row 0)
between the chunk-64 path and the serial `layer_res` reference: q 5.2e-4, kv 1.4e-3, attn
9.6e-3, o 1.5e-2, resid 2.75e-2, and 64/64 argmax with worst logit drift 0.857 (zz_s7w).

Three arithmetic chains, all f32 accumulate over groups:
  * S  serial f32 oracle: weight e2m1 * e4m3 * ts in f32, x f32, f32 row-order sum.  This is
        what `layer_res` (gemv_nvfp4, shipped decode path) computes.
  * P  p64 (chunk-64 GEMM, p64_kernel.cu): weight e2m1*e4m3 rounded in f16, x rounded to
        f16 once, mma f16*f16 -> f32; epilogue * ts.
  * T  8-position TMA GEMM (gemm_nvfp4_tma, the chunk-8 reference): weight e2m1*e4m3
        rounded in f16, x split into f16 hi + f16 lo (two mma passes), f32 accumulate.
The probe runs a full layer-0 chain (one token row) through each chain and reports the
pairwise max |d| at every stage, predicting what zz_dbg64c should see.

Run: python3 probe_three_chains.py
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
        self.w16 = (E2M1H[nib] * E4H[sc][:, :, None]).astype(np.float16).reshape(rows, K)
        self.w32 = (E2M1F[nib] * (E4F[sc] * np.float32(ts))[:, :, None]).astype(np.float32).reshape(rows, K)

    def _acc(self, w128_f16, x_f16):
        rows, K = self.rows, self.K
        g = K // 16
        acc = np.zeros(rows, dtype=np.float32)
        for gi in range(g):
            # one mma k-step: 16 products summed exactly in f64 then rounded into f32 acc
            p = (w128_f16[:, gi*16:(gi+1)*16].astype(np.float64) @ x_f16[gi*16:(gi+1)*16].astype(np.float64))
            acc = (acc + p.astype(np.float32)).astype(np.float32)
        return acc

    def chain(self, x_f32):
        rows, K, ts = self.rows, self.K, self.ts
        yS = (self.w32 @ x_f32).astype(np.float32)
        # P: x f16 once
        xh = x_f32.astype(np.float16)
        yP = (self._acc(self.w16, xh) * np.float32(ts)).astype(np.float32)
        # T: x hi + x lo, weight f16 (hi) then lo of the same weight value is zero -> just one pass
        f = xh.astype(np.float32)
        xl = (x_f32 - f).astype(np.float16)
        yT = (self._acc(self.w16, xh) + self._acc(self.w16, xl))
        yT = (yT * np.float32(ts)).astype(np.float32)
        return yS, yP, yT


def rms(v, w, eps):
    inv = np.float32(1.0 / np.sqrt(np.mean(v * v, dtype=np.float32) + np.float32(eps)))
    return (v * inv * w).astype(np.float32)


def silu_mul(g, u):
    return (g / (1.0 + np.exp(-g))) * u


def head_norm_rope(qk, dim, scale, rope, eps, pos, inv_freq):
    n = qk.size // dim
    out = qk.copy()
    for h in range(n):
        v = out[h * dim:(h + 1) * dim]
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
        out[h * dim:(h + 1) * dim] = v
    return out


def attn_single(q, k, v, gate, nh, nkv, hd):
    qd = nh * hd
    qh = q.reshape(nh, hd)
    kk = k.reshape(nkv, hd)
    vv = v.reshape(nkv, hd)
    rep = nh // nkv
    out = np.empty((nh, hd), dtype=np.float32)
    for h in range(nh):
        out[h] = vv[h // rep]  # one token cell: softmax of one score is 1
    return (out.reshape(qd) * (1.0 / (1.0 + np.exp(-gate.astype(np.float32))))).astype(np.float32)


def main():
    n = 954
    p = G.Pack(PACK)
    m = G.Glimmer(p)
    x0 = np.ascontiguousarray(p.weight_rows("token_embd.weight", n, n + 1)[0])
    x0 = x0 * np.float32(1.0 / np.sqrt(np.mean(x0 * x0, dtype=np.float32) + np.float32(m.rms_eps)))
    an = p.bf16_vector("blk.0.attn_norm.weight", True)
    a = rms(x0, an, np.float32(1e-5))
    qd, kd = m.n_head * m.hd, m.n_kv * m.hd
    q_scale = np.float32(3.87) / np.sqrt(np.float32(m.hd))
    pan = p.bf16_vector("blk.0.post_attention_norm.weight", True)
    fn = p.bf16_vector("blk.0.ffn_norm.weight", True)
    pfn = p.bf16_vector("blk.0.post_ffw_norm.weight", True)

    def mm(T, x):
        return T.chain(x)

    def run_chain(which, x):
        """which in {'S','P','T'} -> one layer residual via that chain's GEMM."""
        qgT = Tensor("blk.0.attn_qgkv.weight")
        oT = Tensor("blk.0.attn_output.weight")
        gT = Tensor("blk.0.ffn_gate.weight")
        uT = Tensor("blk.0.ffn_up.weight")
        dT = Tensor("blk.0.ffn_down.weight")
        def pick(y):
            return {"S": y[0], "P": y[1], "T": y[2]}[which]
        qg = pick(mm(qgT, a))
        q = head_norm_rope(qg[:qd].copy(), m.hd, q_scale, True, np.float32(1e-5), 0, m.rope_inv_freq)
        gate = qg[qd:2 * qd].copy()
        k = head_norm_rope(qg[2 * qd:2 * qd + kd].copy(), m.hd, np.float32(1.0), True, np.float32(1e-5), 0, m.rope_inv_freq)
        v = qg[2 * qd + kd:].copy()
        att = attn_single(q, k, v, gate, m.n_head, m.n_kv, m.hd)
        o = pick(mm(oT, att))
        r = (x + rms(o, pan, np.float32(1e-8))).astype(np.float32)
        mmn = rms(r, fn, np.float32(1e-5))
        gu = pick(mm(gT, mmn))
        uu = pick(mm(uT, mmn))
        s = silu_mul(gu, uu)
        mlp = pick(mm(dT, s))
        res = (r + rms(mlp, pfn, np.float32(1e-8))).astype(np.float32)
        return dict(qg=qg, att=att, o=o, r=r, gu=gu, uu=uu, s=s, mlp=mlp, res=res)

    out = {c: run_chain(c, x0) for c in "SPT"}
    print("stage     P-S        T-S        P-T      measured(zz_dbg64b)")
    meas = {"qg": 7.8e-4, "att": 9.6e-3, "o": 1.5e-2, "gu": 2.8e-2, "uu": 2.7e-2,
            "s": 0.353, "mlp": 0.742, "res": 2.75e-2}
    for k in ("qg", "att", "o", "res", "gu", "uu", "s", "mlp"):
        dPS = float(np.abs(out["P"][k] - out["S"][k]).max())
        dTS = float(np.abs(out["T"][k] - out["S"][k]).max())
        dPT = float(np.abs(out["P"][k] - out["T"][k]).max())
        print(f"{k:8s} {dPS:9.4g}  {dTS:9.4g}  {dPT:9.4g}   {meas.get(k, 0):.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
