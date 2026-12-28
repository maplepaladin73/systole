#!/usr/bin/env python3
"""Group-split fold order: does the chunk-64 attention's shared `groups` explain the measured attn drift?

CPU only.  Finding from the source (glimmer_kv.blood, chunk-64 branch):

  * serial reference `kv_attend_dev(c, lane, l, q, out, npos)` computes
        span = min(npos, cap); groups = kv_span_groups(l.groups, span)
    with npos = pos + 1, so at position 0 it folds over 2 groups (span 1),
    at position 8 over 16 (span 9), at 32 over 64, ...
  * chunk-64 `kv_attend_dev64(..., pos0, ...)` computes ONE groups for the whole
    batch from the batch's last position:
        span0 = min(pos0 + 64, cap); groups = kv_span_groups(l.groups, span0)
    and H32/combine_p64 then splits EVERY query into that many groups.

So position 0 in the chunk-64 path is split into 16 groups (span 64) where the
serial reference splits it into 2 (span 1); position 40 is split into 64 groups
where the serial reference uses 32 (span 41).  The softmax fold is
    out = sum_g p_g * v_g  with p_g = exp(score - running_max)
and the per-group partials are (max_g, l_g, d_g) folded by kv_attn_combine_p64
in group order with f32 arithmetic.  Different splits -> different f32 rounding
-> different attention output.

This probe quantifies that on a synthetic but realistic softmax row: n cells,
scores ~ N(0, 4), values ~ N(0, 1); folds the *same* integer cells in group
splits of 2..64 and reports the worst output difference between the chunk-64
split and the serial split, against the measured attention stage diff 9.6e-3.
It also reports the difference of the two splits at the exact position-0 score
scale.
"""
import numpy as np

rng = np.random.default_rng(20261228)


def fold(scores, vals, ncell, groups):
    """Online-softmax partials per group, folded in group order (f32)."""
    per = (ncell + groups - 1) // groups
    m_run = -1e30
    l_run = 0.0
    d_run = np.zeros(vals.shape[1], dtype=np.float32)
    for g in range(groups):
        b = g * per
        e = min(b + per, ncell)
        if b >= ncell:
            break
        s = scores[b:e]
        mx = s.max()
        e_s = np.exp(s - mx).astype(np.float32)
        lg = e_s.sum(dtype=np.float32)
        dg = (e_s[:, None] * vals[b:e]).sum(axis=0, dtype=np.float32)
        if mx > m_run:
            corr = np.exp(np.float32(m_run - mx)).astype(np.float32)
            d_run = (d_run * corr + dg).astype(np.float32)
            l_run = (l_run * corr + lg).astype(np.float32)
            m_run = mx
        else:
            corr = np.exp(np.float32(mx - m_run)).astype(np.float32)
            d_run = (d_run + dg * corr).astype(np.float32)
            l_run = (l_run + lg * corr).astype(np.float32)
    return d_run / l_run


def main():
    for ncell, g64, g1, tag in (
        (1, 16, 2, "pos 0, span 64 vs span 1"),
        (9, 16, 16, "pos 8, span 64 vs span 9"),
        (41, 64, 32, "pos 40, span 64 vs span 41"),
        (64, 64, 32, "pos 63, span 64 vs span 64? (npos=64)"),
        (256, 64, 64, "pos 255, span 256 both 64"),
    ):
        worst = 0.0
        for _ in range(200):
            sc = rng.standard_normal(ncell).astype(np.float32) * 2.0
            va = rng.standard_normal((ncell, 8)).astype(np.float32)
            a = fold(sc, va, ncell, g64)
            b = fold(sc, va, ncell, g1)
            worst = max(worst, float(np.abs(a - b).max()))
        print(f"{tag:40s} ncell {ncell:4d} groups {g64} vs {g1}: worst {worst:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
