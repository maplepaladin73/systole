#!/usr/bin/env python3
"""Chunk-64 parity envelope: attention precision, split-f16 (v3) vs single-f16 (v4/v5) vs f32.

CPU only (the serving port is occupied).  The rebased PR #34 tree (`e37ea90`, 8.91 v5 H32
attention = single-f16 Q/P + cp.async staging) gave `zz_s7w_chunk64` worst 7.86 at positions
55-57; the pre-rebase branch (`427ceeb`, v3 attention = split hi/lo Q/P) gave 0.857 with no
outlier.  The 9.2 probes ruled out the p64 GEMM arithmetic, the int8 KV cell and the group
fold order as the cause of the 9.1b stage table.

This probe isolates the one remaining difference between those two trees' attention: the
Q/P precision.  On real layer-0 q/k/v (token 954 + 55 more tokens of the gate's token list),
it builds the int8 KV cells as `kv_put` does (2 x 128-dim block, scale = absmax/127) and
computes the attention output three ways:

  * F  f32 oracle: q f32, k f32 (dequantised cells back to f32), s f32, p f32, out f32.
  * H  split-f16 Q/P (v3 H32): Q split into f16 hi + f16 lo (two score mmas per k-chunk), the
        score rounded f16 only through the hi/lo pair, P split hi/lo
        (`kv_attn_partial_h32` v3: `h32_pack2(a, b, &hi, &lo)` for P).
  * S  single-f16 Q/P (v4/v5 H32): Q one f16, score = f16 dot f16 in f32, P one f16.

Notes on the exact kernel arithmetic (attn_h32_kernel.cu):
  * score s = sum over 128 dims of (f16 q) * (f16 k), accumulated in f32, then * ksf (f32).
  * running max m (f32); P = ex2.approx.ftz(log2e * (s - m)) * vsf (f32); f16 P (single or
    hi/lo); PV accumulated f32; out = a / l.
  * K/V int8 codes are exact in f16 (range -127..127); the dequant is exact.

Run:  python3 probe_attn_precision.py
"""
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "prototype", "tools"))
import glimmer_ref as G  # noqa: E402

PACK = os.path.expanduser(os.environ.get("BLOOD_PACK", "~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt"))


def f16(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def split16(x):
    hi = f16(x)
    lo = f16(np.asarray(x, dtype=np.float32) - hi)
    return hi, lo


def kv_quant(v):
    """The kv_put quantiser on one 128-dim block: (cells as float32, scale)."""
    v = np.asarray(v, dtype=np.float32)
    m = np.max(np.abs(v))
    s = np.float32(m / np.float32(127.0))
    q = (v * np.float32(127.0) / m) if m > 0 else np.zeros_like(v)
    q = np.round(q).astype(np.float32)
    return q, s


def head_norm_rope(qk, dim, scale, rope, eps, pos, inv_freq):
    out = qk.copy()
    for h in range(out.size // dim):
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


def attn_precision(q, k, v, nkv, hd, mode):
    """One query position against nq cells, one head, exact kernel arithmetic.

    q: [nh*hd] f32; k, v: [ncells][nkv*hd] f32 (the dequantised int8 cells, exact).
    mode: 'f32' | 'split' (v3 hi/lo Q/P) | 'single' (v4/v5 single-f16 Q/P).
    Returns [nh*hd] f32.
    """
    nh = q.size // hd
    rep = nh // nkv
    out = np.empty_like(q)
    for h in range(nh):
        kvh = h // rep
        qh = q[h * hd:(h + 1) * hd].astype(np.float32)
        kh = np.stack([k[c][kvh * hd:(kvh + 1) * hd] for c in range(len(k))]).astype(np.float32)
        vh = np.stack([v[c][kvh * hd:(kvh + 1) * hd] for c in range(len(v))]).astype(np.float32)
        if mode == "f32":
            s = kh @ qh
            mx = float(s.max())
            p = np.exp(s - mx).astype(np.float32)
            o = (p[:, None] * vh).sum(0) / np.float32(p.sum())
        else:
            qhi, qlo = split16(qh) if mode == "split" else (f16(qh), None)
            km = kh  # exact f16 already (ints)
            if mode == "split":
                s = (km @ qhi + km @ qlo).astype(np.float32)
            else:
                s = (km @ np.float32(f16(qh))).astype(np.float32)
            mx = float(s.max())
            e = np.exp2(np.float32(1.4426950408889634) * (s - mx)).astype(np.float32)
            if mode == "split":
                phi, plo = split16(e)
                o = ((phi[:, None] + plo[:, None]) * vh).sum(0)
            else:
                o = (np.float32(f16(e))[:, None] * vh).sum(0)
            o = o / np.float32(e.sum())
        out[h * hd:(h + 1) * hd] = o.astype(np.float32)
    return out


def main():
    p = G.Pack(PACK)
    m = G.Glimmer(p)
    base = [954, 7963, 323, 11698, 373, 13796, 6996, 4242, 279, 6212, 411, 1584, 1169, 315,
            7412, 271]
    toks = [base[i % 16] for i in range(58)]
    qd, kd = m.n_head * m.hd, m.n_kv * m.hd
    q_scale = np.float32(3.87) / np.sqrt(np.float32(m.hd))
    an = p.bf16_vector("blk.0.attn_norm.weight", True)

    import probe_three_chains as TC
    T = TC.Tensor("blk.0.attn_qgkv.weight")
    cells_k, cells_v, scales_k, scales_v = [], [], [], []
    qs = []
    for pos, tok in enumerate(toks):
        x0 = np.ascontiguousarray(p.weight_rows("token_embd.weight", tok, tok + 1)[0])
        x0 = x0 * np.float32(1.0 / np.sqrt(np.mean(x0 * x0, dtype=np.float32) + np.float32(m.rms_eps)))
        a = x0 * (an / np.sqrt(np.mean(x0 * x0, dtype=np.float32) + np.float32(1e-5))).astype(np.float32)
        y = T.chain(a)[1]  # p64 chain (the chunk-64 path)
        q = head_norm_rope(y[:qd].copy(), m.hd, q_scale, True, np.float32(1e-5), pos, m.rope_inv_freq)
        k = head_norm_rope(y[2 * qd:2 * qd + kd].copy(), m.hd, np.float32(1.0), True, np.float32(1e-5),
                           pos, m.rope_inv_freq)
        v = y[2 * qd + kd:].copy()
        qs.append(q)
        # kv_put: 4 blocks of 128 dims (K head0, K head1, V head0, V head1)
        kc = np.empty(kd, dtype=np.float32); ks = np.empty(2, dtype=np.float32)
        vc = np.empty(kd, dtype=np.float32); vs = np.empty(2, dtype=np.float32)
        for hh in range(2):
            qq, ss = kv_quant(k[hh * m.hd:(hh + 1) * m.hd])
            kc[hh * m.hd:(hh + 1) * m.hd] = qq; ks[hh] = ss
            qq, ss = kv_quant(v[hh * m.hd:(hh + 1) * m.hd])
            vc[hh * m.hd:(hh + 1) * m.hd] = qq; vs[hh] = ss
        cells_k.append(kc * np.repeat(ks, m.hd) / np.float32(127.0))
        cells_v.append(vc * np.repeat(vs, m.hd) / np.float32(127.0))
        scales_k.append(ks); scales_v.append(vs)

    # the zz_s7w outlier rows: query 55 with cells 0..55 live; also 56, 57 and a mid row 20
    for row in (20, 55, 56, 57):
        nq = row + 1
        kk = cells_k[:nq]; vv = cells_v[:nq]
        oF = attn_precision(qs[row], kk, vv, m.n_kv, m.hd, "f32")
        oH = attn_precision(qs[row], kk, vv, m.n_kv, m.hd, "split")
        oS = attn_precision(qs[row], kk, vv, m.n_kv, m.hd, "single")
        mag = float(np.abs(oF).max())
        print(f"row {row:2d} (cells {nq}): split-f16 vs f32 {np.abs(oH - oF).max():.4g}"
              f"  single-f16 vs f32 {np.abs(oS - oF).max():.4g}"
              f"  single vs split {np.abs(oS - oH).max():.4g}  (|out| {mag:.3g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
