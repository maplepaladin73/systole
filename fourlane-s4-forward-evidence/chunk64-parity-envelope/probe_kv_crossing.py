#!/usr/bin/env python3
"""Does the int8 KV cell quantisation amplify the p64/H32 arithmetic drift to the measured stage table?

CPU only.  issue #38's measured stage diffs (zz_dbg64c, layer 0, row 0):
  q 5.2e-4, kv 1.4e-3, attn 9.6e-3, o 1.5e-2, post 1.9e-2, resid 2.75e-2.
The f16 arithmetic alone predicts (probe_three_chains.py):
  qg 4.8e-4, q 2.8e-4 (after norm), attn 2.8e-4, o 4.1e-4, resid 1.0e-3.
The attention/after-attention gap is 30-50x.

The KV cache is int8: `kv_put` scales a 128-dim block by its absmax / 127 and rounds
(`floor(q + 0.5)` away from zero).  Two runs that differ by dq = 2.8e-4 in q and
dk = 1.4e-3 in k (the measured kv stage diff) write cells that can land on opposite sides
of the half-integer boundary, so the re-read key differs by a whole quantisation step
(1/127 of the block absmax).  This probe measures, on the real layer-0 q/k/v of token 954
(one cell, pos 0, from the f32 chain and the p64 chain of probe_three_chains):

1. the score/attn shift for the two chains through the int8 cell (exact float writes vs
   int8 quantised writes);
2. how many of the 128 (K) + 128 (V) cells cross a rounding boundary when the chain's
   dq/dk is applied.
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


def qcell(v):
    """The kv_put quantiser on one 128-dim block: returns (cells, scale)."""
    m = np.float32(np.max(np.abs(v)))
    s = np.float32(m / np.float32(127.0))
    q = np.where(m > 0, v * np.float32(127.0) / m, np.float32(0.0))
    q = np.floor(q + np.float32(0.5)) if False else np.copysign(np.floor(np.abs(q) + np.float32(0.5)), q)
    q = np.clip(q, -127.0, 127.0)
    return q.astype(np.int8), s


def rms(v, w, eps):
    inv = np.float32(1.0 / np.sqrt(np.mean(v * v, dtype=np.float32) + np.float32(eps)))
    return (v * inv * w).astype(np.float32)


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


def main():
    p = G.Pack(PACK)
    m = G.Glimmer(p)
    n = 954
    x0 = np.ascontiguousarray(p.weight_rows("token_embd.weight", n, n + 1)[0])
    x0 = x0 * np.float32(1.0 / np.sqrt(np.mean(x0 * x0, dtype=np.float32) + np.float32(m.rms_eps)))
    an = p.bf16_vector("blk.0.attn_norm.weight", True)
    a = rms(x0, an, np.float32(1e-5))
    qd, kd = m.n_head * m.hd, m.n_kv * m.hd
    q_scale = np.float32(3.87) / np.sqrt(np.float32(m.hd))

    # exact f32 chain (glimmer_ref weight) and the p64 chain (f16 weight, f16 x)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import probe_three_chains as TC
    T = TC.Tensor("blk.0.attn_qgkv.weight")
    yS, yP, yT = T.chain(a)
    print(f"qg chain diffs: P-S {np.abs(yP-yS).max():.3g}  T-S {np.abs(yT-yS).max():.3g}")

    def split(y):
        q = head_norm_rope(y[:qd].copy(), m.hd, q_scale, True, np.float32(1e-5), 0, m.rope_inv_freq)
        gate = y[qd:2 * qd].copy()
        k = head_norm_rope(y[2 * qd:2 * qd + kd].copy(), m.hd, np.float32(1.0), True, np.float32(1e-5), 0, m.rope_inv_freq)
        v = y[2 * qd + kd:].copy()
        return q, gate, k, v

    qS, gS, kS, vS = split(yS)
    qP, gP, kP, vP = split(yP)
    print(f"q diff {np.abs(qP-qS).max():.3g}  k diff {np.abs(kP-kS).max():.3g}  "
          f"v diff {np.abs(vP-vS).max():.3g}  gate diff {np.abs(gP-gS).max():.3g}")

    # quantise each 2x128 K and V block the kv_put way, compare the two chains' cells
    ncells = 0
    for name, (kA, kB) in (("k", (kS, kP)), ("v", (vS, vP))):
        for h in range(m.n_kv):
            cA, sA = qcell(kA[h * m.hd:(h + 1) * m.hd])
            cB, sB = qcell(kB[h * m.hd:(h + 1) * m.hd])
            cross = int((cA != cB).sum())
            ncells += cross
            print(f"  {name} head {h}: cells crossed {cross}/128  scale diff {abs(float(sB)-float(sA)):.3g}")
    print(f"total cells crossed {ncells}/{4*128}")

    # attention output difference: exact f32 vs the int8-quantised f32 cells (same q),
    # i.e. the part the int8 cell alone introduces at pos 0 (one cell).
    def attn_with_cells(q, k, v, gate):
        out = np.empty((m.n_head, m.hd), dtype=np.float32)
        for h in range(m.n_head):
            out[h] = v[h // (m.n_head // m.n_kv) * m.hd:(h // (m.n_head // m.n_kv) + 1) * m.hd]  # one cell
        flat = out.reshape(qd) * (1.0 / (1.0 + np.exp(-gate.astype(np.float32))))
        return flat

    aExact = attn_with_cells(qS, kS, vS, gS)
    # zz_dbg64c measured attn 9.6e-3 at row 0. The attention reads the int8 cell of pos 0.
    # For the p64 chain both q, k, v differ; recompute the cell values the kernel would read:
    kPq, vPq, sPq = None, None, None
    kq = np.empty_like(kP)
    vq = np.empty_like(vP)
    for h in range(m.n_kv):
        c, s = qcell(kP[h * m.hd:(h + 1) * m.hd])
        kq[h * m.hd:(h + 1) * m.hd] = c.astype(np.float32) * s
        c, s = qcell(vP[h * m.hd:(h + 1) * m.hd])
        vq[h * m.hd:(h + 1) * m.hd] = c.astype(np.float32) * s
    # S chain reading its own int8 cells
    ks = np.empty_like(kS)
    vs = np.empty_like(vS)
    for h in range(m.n_kv):
        c, s = qcell(kS[h * m.hd:(h + 1) * m.hd])
        ks[h * m.hd:(h + 1) * m.hd] = c.astype(np.float32) * s
        c, s = qcell(vS[h * m.hd:(h + 1) * m.hd])
        vs[h * m.hd:(h + 1) * m.hd] = c.astype(np.float32) * s
    att_s = attn_with_cells(qS, ks, vs, gS)
    att_p = attn_with_cells(qP, kq, vq, gP)
    print(f"attn (int8 cell, pos 0): P-S worst {np.abs(att_p-att_s).max():.3g}  "
          f"(measured 9.6e-3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
