#!/usr/bin/env python3
import os
"""The looped forward pass in numpy, as an oracle for the Blood port.

Two passes over the same weights:

  pass 0  every layer once, as the base model. The residual entering layer 18 is the anchor `A`; the
          residual leaving layer 33 is `M`.
  pass 1  layers 18..33 again, each wearing the LoRA table of its core index, with the workspace entry at
          core step 0 and the cross-pass mixers at core steps 1, 5, 9, 13. A separate KV cache: a pass-1
          layer must not attend to the keys it wrote on pass 0.

The layer arithmetic is the same as `glimmer_ref.py` (itself checked against MUSE-GLIMMER.md); what is new
here is only the loop, and that is what the Blood implementation has to match.
"""
import argparse, json, os, struct, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glimmer_ref

CORE_START, CORE_END = 18, 34           # training/loop_glimmer/config.py defaults
MIXERS = (19, 23, 27, 31)
PASSES = 2
EPS = 1e-6


def load_ckpt(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            a, b = v["data_offsets"]
            f.seek(base + a)
            out[k] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(v["shape"]).astype(np.float32)
        return out


class Loop:
    def __init__(self, t):
        self.t = t
        self.alpha_over_rank = 32.0 / 16.0

    def lora(self, step, proj, x, amp=1.0):
        p = f"core_steps.{step}.layer.{proj}."
        t = self.t
        h = x.astype(np.float64) @ t[p + "lora_a"].T.astype(np.float64)
        gate = 1.0 + amp * (t[p + "pass_delta"].reshape(-1).astype(np.float64)
                            + t[p + "rem_delta"].reshape(-1).astype(np.float64))
        h = h * gate
        return ((h @ t[p + "lora_b"].T.astype(np.float64)) * self.alpha_over_rank).astype(np.float32)

    @staticmethod
    def _rms(v):
        return np.sqrt(np.mean(np.square(v.astype(np.float64))) + EPS)

    def _grms(self, v, w):
        return (v.astype(np.float64) * w.astype(np.float64)) / self._rms(v)

    def entry(self, A, M, amp=1.0):
        t, e = self.t, "workspace_entry."
        ns = self._grms(M, t[e + "norm_s.weight"])
        na = self._grms(A, t[e + "norm_a.weight"])
        rms_a = self._rms(A)
        delta = (np.concatenate([ns, na]) @ t[e + "entry_a"].T.astype(np.float64)) @ t[e + "entry_b"].T.astype(np.float64)
        gs = np.tanh(amp * (t[e + "g_state_base"] + t[e + "g_state_pass"] + t[e + "g_state_rem"]).reshape(-1).astype(np.float64))
        gm = np.tanh(amp * (t[e + "g_mix_base"] + t[e + "g_mix_pass"] + t[e + "g_mix_rem"]).reshape(-1).astype(np.float64))
        s_hat = ns * (rms_a / self._rms(ns))
        d = delta * (rms_a / self._rms(delta))
        return (A.astype(np.float64) + gs * (s_hat - A.astype(np.float64)) + gm * d).astype(np.float32)

    def mixer(self, step, R, M, amp=1.0):
        t, m = self.t, f"core_steps.{step}.mixer."
        u = self._grms(M, t[m + "norm.weight"])
        delta = (u @ t[m + "mix_a"].T.astype(np.float64)) @ t[m + "mix_b"].T.astype(np.float64)
        gam = np.tanh(amp * (t[m + "gamma"] + t[m + "gamma_pass"] + t[m + "gamma_rem"]).reshape(-1).astype(np.float64))
        dk = np.tanh(amp * (t[m + "delta_kappa"] + t[m + "dkappa_pass"] + t[m + "dkappa_rem"]).reshape(-1).astype(np.float64))
        d = delta * (self._rms(R) / self._rms(delta))
        rf = R.astype(np.float64)
        return (rf + dk * rf + gam * d).astype(np.float32)


def layer(model, x, l, pos, kc, vc, lora=None, step=None, amp=1.0, probe=None):
    """One decoder layer, optionally wearing a LoRA table."""
    E, hd, nh, nkv = model.E, model.hd, model.n_head, model.n_kv
    qd, kd = nh * hd, nkv * hd
    b = f"blk.{l}."
    an = model.p.bf16_vector(b + "attn_norm.weight", True)
    a = model.rms(x, an, model.rms_eps)

    wqgkv = model.p.weight(b + "attn_qgkv.weight")
    qg = wqgkv @ a
    del wqgkv
    if probe is not None:
        probe["x_in"] = x.copy()
        probe["a"] = a.copy()
        probe["qg_base"] = qg.copy()
    if lora is not None:
        qg[:qd] += lora.lora(step, "self_attn.q_proj", a, amp)
        qg[2 * qd:2 * qd + kd] += lora.lora(step, "self_attn.k_proj", a, amp)
        qg[2 * qd + kd:] += lora.lora(step, "self_attn.v_proj", a, amp)

    if probe is not None:
        probe["qg_lora"] = qg.copy()
    q = qg[:qd].reshape(nh, hd).copy()
    gate = qg[qd:2 * qd].copy()
    k = qg[2 * qd:2 * qd + kd].reshape(nkv, hd).copy()
    v = qg[2 * qd + kd:].reshape(nkv, hd).copy()
    for h in range(nh):
        inv = np.float32(1.0 / np.sqrt(np.mean(q[h] * q[h], dtype=np.float32) + np.float32(model.rms_eps)))
        q[h] = q[h] * inv * np.float32(model.q_scale)
    for h in range(nkv):
        inv = np.float32(1.0 / np.sqrt(np.mean(k[h] * k[h], dtype=np.float32) + np.float32(model.rms_eps)))
        k[h] = k[h] * inv
    if model.is_window[l]:
        for h in range(nh):
            model.rot(q[h], pos)
        for h in range(nkv):
            model.rot(k[h], pos)

    kc[l].append(k)
    vc[l].append(v)
    lo = max(0, pos - model.window + 1) if model.is_window[l] else 0
    keys = np.stack(kc[l][lo:]).astype(np.float32)
    vals = np.stack(vc[l][lo:]).astype(np.float32)
    rep = nh // nkv
    keys = np.repeat(keys, rep, axis=1)
    vals = np.repeat(vals, rep, axis=1)
    attn = np.empty((nh, hd), dtype=np.float32)
    for h in range(nh):
        sc = keys[:, h, :] @ q[h]
        sc = sc - np.max(sc)
        p = np.exp(sc).astype(np.float32)
        p = p / np.sum(p, dtype=np.float32)
        attn[h] = p @ vals[:, h, :]
    flat = attn.reshape(qd) * (1.0 / (1.0 + np.exp(-gate.astype(np.float32))))
    if probe is not None:
        probe["attn"] = flat.copy()

    wo = model.p.weight(b + "attn_output.weight")
    o = wo @ flat
    del wo
    if lora is not None:
        # o_proj maps 4096 -> 6656, so its delta belongs on the projection's output, computed from its input
        o = o + lora.lora(step, "self_attn.o_proj", flat, amp)
    pan = model.p.bf16_vector(b + "post_attention_norm.weight", True)
    x = x + model.rms(o, pan, model.post_eps)

    fn = model.p.bf16_vector(b + "ffn_norm.weight", True)
    m = model.rms(x, fn, model.rms_eps)
    wg = model.p.weight(b + "ffn_gate.weight")
    g = wg @ m
    del wg
    wu = model.p.weight(b + "ffn_up.weight")
    u = wu @ m
    del wu
    if lora is not None:
        g = g + lora.lora(step, "mlp.gate_proj", m, amp)
        u = u + lora.lora(step, "mlp.up_proj", m, amp)
    s = (g / (1.0 + np.exp(-g))) * u
    wd = model.p.weight(b + "ffn_down.weight")
    mlp = wd @ s
    del wd
    if lora is not None:
        mlp = mlp + lora.lora(step, "mlp.down_proj", s, amp)
    pfn = model.p.bf16_vector(b + "post_ffw_norm.weight", True)
    out = x + model.rms(mlp, pfn, model.post_eps)
    if probe is not None:
        probe["out"] = out.copy()
    return out


def forward_looped(model, lora, tokens, amp=1.0, report=None, keep_residual=None, keep_core=None, keep_probe=None, all_positions=None):
    E = model.E
    n = model.n_layers
    T = len(tokens)
    kc = [[] for _ in range(n)]
    vc = [[] for _ in range(n)]
    kc3 = [[] for _ in range(n)]
    vc3 = [[] for _ in range(n)]
    # pass 1 and the coda accumulate keys across tokens, exactly as pass 0 does: in basalt the extra passes
    # have their own slots in the same cache, so position t of a pass-1 layer attends over positions 0..t.
    kc2 = [[] for _ in range(n)]
    vc2 = [[] for _ in range(n)]
    logits = None
    for t, tok in enumerate(tokens):
        x = np.ascontiguousarray(model.p.weight_rows("token_embd.weight", tok, tok + 1)[0])
        x = x * np.float32(1.0 / np.sqrt(np.mean(x * x, dtype=np.float32) + np.float32(model.rms_eps)))
        anchor = None
        mprev = None
        # pass 0 covers [0, CORE_END): the layers after the core are the coda, visited once after pass 1
        for l in range(CORE_END):
            if l == CORE_START:
                anchor = x.copy()
            x = layer(model, x, l, t, kc, vc)
            if l == CORE_END - 1:
                mprev = x.copy()
        if anchor is None or mprev is None:
            raise SystemExit("the core range does not fit this model")
        if report is not None:
            report.setdefault("anchor_rms", []).append(float(np.sqrt(np.mean(anchor * anchor))))
            report.setdefault("m_rms", []).append(float(np.sqrt(np.mean(mprev * mprev))))

        # pass 1 over the core, with its own cache so it cannot see pass 0's keys
        r = anchor
        for i in range(CORE_END - CORE_START):
            l = CORE_START + i
            if i == 0:
                r = lora.entry(anchor, mprev, amp)
                if report is not None:
                    report.setdefault("entry_move", []).append(
                        float(np.sqrt(np.mean((r - anchor) ** 2)) / np.sqrt(np.mean(anchor ** 2))))
            if l in MIXERS:
                r = lora.mixer(i, r, mprev, amp)
            pr = {} if (keep_probe is not None and t == T - 1 and i == 0) else None
            r = layer(model, r, l, t, kc2, vc2, lora=lora, step=i, amp=amp, probe=pr)
            if pr and keep_probe is not None:
                keep_probe.update(pr)
            if keep_core is not None and t == T - 1:
                keep_core.append(r.copy())
        # the coda: layers after the core, once, in its own cache
        for l in range(CORE_END, n):
            r = layer(model, r, l, t, kc3, vc3)
        x = r

        # The head, at every position and not only the last: one position a prompt is one sample of the
        # looped arithmetic, and a port that agrees there can still be wrong a token later, where the
        # pass-1 and coda caches have grown and a window layer sees more than itself.
        on = model.p.bf16_vector("output_norm.weight", True)
        xn = model.rms(x, on, model.rms_eps)
        _k, n_rows = model.p.shape("output.weight")
        hraw = np.empty(n_rows, dtype=np.float32)
        for r0 in range(0, n_rows, 8192):
            r1 = min(r0 + 8192, n_rows)          # the last chunk is short; the reader refuses an overrun
            hraw[r0:r1] = model.p.weight_rows("output.weight", r0, r1) @ xn
        logits = (np.float32(model.softcap) * np.tanh(
            hraw * np.float32(model.out_mult) / np.float32(model.softcap))).astype(np.float32)
        if all_positions is not None:
            all_positions.append(logits.copy())
        if t == T - 1 and keep_residual is not None:
            keep_residual.append(xn.copy())
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--ckpt", default=os.path.expanduser("~/loop-glimmer/train/stageB/ckpt_900.safetensors"))
    ap.add_argument("--tokens", type=int, nargs="+", default=[954, 7963, 323, 11698, 373])
    ap.add_argument("--amp", type=float, default=1.0)
    ap.add_argument("--out", metavar="FILE", help="write the logits as raw f32")
    ap.add_argument("--save-residual", metavar="FILE", help="write the final normed residual as .npy")
    ap.add_argument("--save-probe", metavar="FILE", help="write layer 18's intermediates as .npz")
    ap.add_argument("--save-core", metavar="FILE", help="write the pass-1 core stream after each step, last token")
    ap.add_argument("--out-all", metavar="FILE", help="write every position's logits as raw f32, tokens by vocab")
    args = ap.parse_args()

    pack = glimmer_ref.Pack(args.pack)
    model = glimmer_ref.Glimmer(pack)
    lora = Loop(load_ckpt(args.ckpt))
    print(f"{model.n_layers} layers, core [{CORE_START},{CORE_END}), mixers at {MIXERS}, amp {args.amp}", file=sys.stderr)

    report = {}
    t0 = time.time()
    keep = []
    core_steps = []
    probe = {} if args.save_probe else None
    allpos = [] if args.out_all else None
    logits = forward_looped(model, lora, args.tokens, amp=args.amp, report=report, keep_residual=keep, keep_core=core_steps, keep_probe=probe, all_positions=allpos)
    xn = keep[0] if keep else None
    print(f"looped forward over {len(args.tokens)} tokens in {time.time() - t0:.1f} s", file=sys.stderr)

    if args.out_all:
        arr = np.stack(allpos).astype(np.float32)
        arr.tofile(args.out_all)
        print(f"wrote {arr.shape[0]} positions x {arr.shape[1]} to {args.out_all}", file=sys.stderr)

    top = np.argsort(-logits)[:5]
    print("top 5:", [(int(i), round(float(logits[i]), 4)) for i in top], file=sys.stderr)
    print(f"argmax {int(np.argmax(logits))} logit {float(logits.max()):.6f}", file=sys.stderr)
    print(f"logits rms {np.sqrt(np.mean(logits ** 2)):.4f}", file=sys.stderr)
    for k, v in report.items():
        print(f"  {k}: " + ", ".join(f"{x:.6f}" for x in v), file=sys.stderr)
    if args.save_probe and probe:
        np.savez(args.save_probe, **probe)
        print(f"wrote probe with {sorted(probe)} to {args.save_probe}", file=sys.stderr)
    if args.save_core and core_steps:
        np.save(args.save_core, np.stack(core_steps).astype(np.float32))
        print(f"wrote {len(core_steps)} core steps to {args.save_core}", file=sys.stderr)
    if args.save_residual:
        np.save(args.save_residual, xn.astype(np.float32))
        print(f"wrote residual {args.save_residual}", file=sys.stderr)
    if args.out:
        logits.astype("<f4").tofile(args.out)
        print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
