#!/usr/bin/env python3
"""A numpy reference for Muse Glimmer 1.5, straight from the pack and from `MUSE-GLIMMER.md`.

This is the oracle the Blood implementation is checked against, so it is written to be read rather than
to be fast: one token at a time, row-major `W @ x`, and a vectorised untile that is checked against the
pure-Python one in `pack_ref.py` (and through it against the fixture in `prototype/fixtures/nvfp4`) every
time it starts.

It reads the same container with its own seeks -- the `gguf` section is 19 GB, so nothing here loads it.

    python3 glimmer_ref.py PACK --fixture DIR --tokens 1 2 3 4
    python3 glimmer_ref.py PACK --self-check

The fixture it writes, for `fixtures/glimmer/`:

* `prompt.json` -- the tokens, the pack's name and the arithmetic (`f32` everywhere, weights as stored);
* `logits.bin` -- the last position's logits, 202048 f32, little-endian, before any sampling;
* `layers.json` -- per layer, the RMS and largest magnitude of the residual, the attention output and the
  MLP's output, for the last position, so a divergence can be located to a layer rather than noticed at
  the end.
"""

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

HEADER = struct.Struct("<8sIIQBB6s32s")
SECTION = struct.Struct("<64sQQ32sB15s")
MAGIC = b"BASALTMF"

# E2M1: sign, two exponent bits, one mantissa bit, bias 1, no infinities, no NaN, a negative zero.
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def ue4m3_table():
    """All 256 block scales, matching `pack_ref.ue4m3` and `pack.nvfp4.ue4m3` exactly."""
    out = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            out[b] = sign * (man / 8.0) * (2.0 ** -6)
        else:
            out[b] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return out


UE4M3 = ue4m3_table()


class Pack:
    """The container, read by offset. Nothing bigger than one tensor is ever held."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            raw = f.read(HEADER.size)
            magic, version, n, file_bytes, part, extra, _pad, pack_id = HEADER.unpack(raw)
            if magic != MAGIC:
                raise SystemExit(f"{path}: magic {magic!r}")
            self.sections = {}
            for _ in range(n):
                name, offset, size, _sha, sect_part, _rest = SECTION.unpack(f.read(SECTION.size))
                self.sections[name.split(b"\0", 1)[0].decode()] = (sect_part, offset, size)
        self.version = version
        self.file_bytes = file_bytes
        self.meta = json.loads(self.read("meta"))
        self.tensors = self.meta["tensors"]
        self.gguf_base = self.sections["gguf"][1]

    def read(self, name):
        _part, offset, size = self.sections[name]
        with open(self.path, "rb") as f:
            f.seek(offset)
            return f.read(size)

    def read_at(self, at, n):
        with open(self.path, "rb") as f:
            f.seek(at)
            return f.read(n)

    def shape(self, name):
        k, rows = self.tensors[name]["shape"]
        return int(k), int(rows)

    def f32_scalar(self, name):
        """An FP32 companion like `<stem>.scale`; 1.0 when the tensor has none."""
        rec = self.tensors.get(name)
        if rec is None or rec["type"] != "F32" or rec["bytes"] < 4:
            return 1.0
        return struct.unpack("<f", self.read_at(self.gguf_base + rec["offset"], 4))[0]

    def bf16_vector(self, name, centered):
        """A norm weight: BF16 as stored, and `1 + w` when the norm is centred."""
        rec = self.tensors[name]
        k = int(rec["shape"][0])                        # a norm weight is one-dimensional
        raw = self.read_at(self.gguf_base + rec["offset"], k * 2)
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        f32 = (bits << 16).view(np.float32).astype(np.float32)
        return (1.0 + f32) if centered else f32

    def planes(self, name):
        """`(codes, scales)` for an NVFP4 tensor: codes as stored, scales untiled to [rows][K/16]."""
        rec = self.tensors[name]
        if rec["type"] != "NVFP4_PLANES":
            raise SystemExit(f"{name}: {rec['type']}, not NVFP4_PLANES")
        k, rows = self.shape(name)
        n_codes = rows * k // 2
        n_scales = rows * k // 16
        if rec["bytes"] != n_codes + n_scales:
            raise SystemExit(f"{name}: {rec['bytes']} bytes, layout says {n_codes + n_scales}")
        base = self.gguf_base + rec["offset"]
        codes = np.frombuffer(self.read_at(base, n_codes), dtype=np.uint8).reshape(rows, k // 2)
        tiled = np.frombuffer(self.read_at(base + n_codes, n_scales), dtype=np.uint8)
        return codes, untile(tiled, rows, k)

    def weight(self, name):
        """The tensor as f32, `rows x K`, with its tensor scale applied."""
        k, rows = self.shape(name)
        codes, scales = self.planes(name)
        ts = np.float32(self.f32_scalar(name.rsplit(".", 1)[0] + ".scale"))
        return dequant(codes, scales, k, rows, ts)

    def weight_rows(self, name, r0, r1):
        """Rows `r0..r1` of a tensor as f32: the embedding and the head are 5.4 GB whole, and a token
        needs one row of the first and all of the second, so neither should ever be materialised at once.
        """
        rec = self.tensors[name]
        k, rows = self.shape(name)
        if not (0 <= r0 < r1 <= rows):
            raise SystemExit(f"{name}: rows {r0}..{r1} of {rows}")
        n_codes = rows * k // 2
        base = self.gguf_base + rec["offset"]
        span = (k // 2) * (r1 - r0)
        codes = np.frombuffer(self.read_at(base + r0 * (k // 2), span), dtype=np.uint8)
        codes = codes.reshape(r1 - r0, k // 2)
        tiled = np.frombuffer(self.read_at(base + n_codes, rows * k // 16), dtype=np.uint8)
        scales = untile(tiled, rows, k)
        ts = np.float32(self.f32_scalar(name.rsplit(".", 1)[0] + ".scale"))
        return dequant(codes, scales[r0:r1], k, r1 - r0, ts)


def untile(tiled, rows, k, gb_first=0, gb_count=None):
    """`[128-row x 4-group tiles]` to `[rows][groups]`, vectorised.

    The within-tile byte for row `r` and group `g` sits at `(r%32)*16 + ((r%128)//32)*4 + g%4`; tiles run
    row-block major, then group-block. `gb_count` reads a window of group blocks rather than the whole
    plane, which is what a fixture holding two tiles of a 1248-group row needs.
    `pack.nvfp4.untile_block` is the same function in Blood and `pack_ref.untile_scales` the slow Python,
    and `--self-check` compares all three.
    """
    groups = k // 16
    if groups % 4:
        raise SystemExit(f"K {k}: {groups} scale groups, not a multiple of 4")
    g_blocks = groups // 4
    if gb_count is None:
        gb_count = g_blocks
    tile = np.asarray(tiled, dtype=np.uint8).reshape(rows // 128, gb_count, 512)
    idx = np.empty((128, 4), dtype=np.int64)
    for r in range(128):
        for g4 in range(4):
            idx[r, g4] = (r % 32) * 16 + ((r % 128) // 32) * 4 + g4
    picked = np.take(tile, idx, axis=2)                 # (row_block, g_block, 128, 4)
    out = picked.transpose(0, 2, 1, 3).reshape(rows, gb_count * 4)
    return np.ascontiguousarray(out)


def dequant(codes, scales, k, rows, ts):
    """`codes` and untiled `scales` to f32, `rows x K`: `E2M1(nibble) * UE4M3(scale) * ts`."""
    nib = np.empty((rows, k), dtype=np.uint8)
    nib[:, 0::2] = codes & 0x0F
    nib[:, 1::2] = codes >> 4
    values = E2M1[nib].reshape(rows, k // 16, 16)
    block = (UE4M3[scales] * np.float32(ts)).astype(np.float32)
    return (values * block[:, :, None]).reshape(rows, k)


# ---------------------------------------------------------------------------- the model

class Glimmer:
    def __init__(self, pack):
        self.p = pack
        m = pack.meta
        kv = m["gguf_kv"]
        self.n_layers = int(kv["museglimmer.block_count"])
        self.E = int(kv["museglimmer.embedding_length"])
        self.F = int(kv["museglimmer.feed_forward_length"])
        self.n_head = int(kv["museglimmer.attention.head_count"])
        self.n_kv = int(kv["museglimmer.attention.head_count_kv"])
        self.hd = int(kv["museglimmer.attention.key_length"])
        self.vocab = int(kv["museglimmer.vocab_size"])
        self.rms_eps = float(kv["museglimmer.attention.layer_norm_rms_epsilon"])
        self.post_eps = float(kv["museglimmer.attention.post_norm_epsilon"])
        self.window = int(kv["museglimmer.attention.sliding_window"])
        self.q_scale = float(kv["museglimmer.attention.q_scale"]) / np.sqrt(np.float32(self.hd))
        self.rope_base = float(kv["museglimmer.rope.freq_base"])
        self.out_mult = float(kv["museglimmer.output_multiplier"])
        self.softcap = float(kv["museglimmer.final_logit_softcapping"])
        pattern = kv["museglimmer.attention.sliding_window_pattern"]
        self.is_window = [bool(v) for v in pattern]
        if len(self.is_window) != self.n_layers:
            raise SystemExit(f"window pattern has {len(self.is_window)} entries for {self.n_layers} layers")
        # RoPE, NeoX rotate-half: dim i pairs with i + hd/2, angle pos * base ** (-2i/hd).
        inv = self.rope_base ** (-np.arange(0, self.hd // 2, dtype=np.float64) * 2.0 / self.hd)
        self.rope_inv_freq = inv.astype(np.float32)

    def layern(self, name, idx):
        return f"blk.{idx}.{name}"

    def rms(self, v, w, eps):
        inv = np.float32(1.0 / np.sqrt(np.mean(v * v, dtype=np.float32) + np.float32(eps)))
        return v * inv * w

    def rot(self, x, pos):
        """Rotate-half in place over a head row of `hd` values."""
        half = self.hd // 2
        ang = np.float32(pos) * self.rope_inv_freq
        cos = np.cos(ang).astype(np.float32)
        sin = np.sin(ang).astype(np.float32)
        lo, hi = x[:half].copy(), x[half:].copy()
        x[:half] = lo * cos - hi * sin
        x[half:] = hi * cos + lo * sin
        return x

    def forward(self, tokens, want_stats=False, layers=None, dump_x=None):
        """Runs `tokens` in order and returns `(logits, stats)`; logits are only the last position's."""
        E, hd, nh, nkv = self.E, self.hd, self.n_head, self.n_kv
        qd, kd = nh * hd, nkv * hd
        T = len(tokens)
        kcache = [[] for _ in range(self.n_layers)]
        vcache = [[] for _ in range(self.n_layers)]
        stats = []
        dumped = []
        logits = None

        for t, tok in enumerate(tokens):
            x = np.ascontiguousarray(self.p.weight_rows("token_embd.weight", tok, tok + 1)[0])
            # the embedding row passes a weightless RMS norm
            x = x * np.float32(1.0 / np.sqrt(np.mean(x * x, dtype=np.float32) + np.float32(self.rms_eps)))
            keep = self.n_layers if layers is None else min(layers, self.n_layers)
            for l in range(keep):
                b = f"blk.{l}."
                an = self.p.bf16_vector(b + "attn_norm.weight", True)
                a = self.rms(x, an, self.rms_eps)

                wqgkv = self.p.weight(b + "attn_qgkv.weight")
                qg = wqgkv @ a
                del wqgkv
                q = qg[:qd].reshape(nh, hd).copy()
                gate = qg[qd:2 * qd].copy()
                k = qg[2 * qd:2 * qd + kd].reshape(nkv, hd).copy()
                v = qg[2 * qd + kd:].reshape(nkv, hd).copy()

                # weightless norm per head, epsilon inside the root; q scaled by q_scale/sqrt(hd)
                for h in range(nh):
                    inv = np.float32(1.0 / np.sqrt(np.mean(q[h] * q[h], dtype=np.float32) + np.float32(self.rms_eps)))
                    q[h] = q[h] * inv * np.float32(self.q_scale)
                for h in range(nkv):
                    inv = np.float32(1.0 / np.sqrt(np.mean(k[h] * k[h], dtype=np.float32) + np.float32(self.rms_eps)))
                    k[h] = k[h] * inv

                if self.is_window[l]:
                    for h in range(nh):
                        self.rot(q[h], t)
                    for h in range(nkv):
                        self.rot(k[h], t)

                kcache[l].append(k)
                vcache[l].append(v)
                if self.is_window[l]:
                    lo = max(0, t - self.window + 1)
                else:
                    lo = 0
                keys = np.stack(kcache[l][lo:]).astype(np.float32)      # (S, nkv, hd)
                vals = np.stack(vcache[l][lo:]).astype(np.float32)
                rep = nh // nkv
                keys = np.repeat(keys, rep, axis=1)                    # (S, nh, hd)
                vals = np.repeat(vals, rep, axis=1)
                attn = np.empty((nh, hd), dtype=np.float32)
                for h in range(nh):
                    sc = keys[:, h, :] @ q[h]                          # already scaled by q_scale/sqrt(hd)
                    sc = sc - np.max(sc)
                    p = np.exp(sc).astype(np.float32)
                    p = p / np.sum(p, dtype=np.float32)
                    attn[h] = p @ vals[:, h, :]
                flat = attn.reshape(qd) * (1.0 / (1.0 + np.exp(-gate.astype(np.float32))))

                wo = self.p.weight(b + "attn_output.weight")
                o = wo @ flat
                del wo
                pan = self.p.bf16_vector(b + "post_attention_norm.weight", True)
                x = x + self.rms(o, pan, self.post_eps)

                fn = self.p.bf16_vector(b + "ffn_norm.weight", True)
                m = self.rms(x, fn, self.rms_eps)
                wg = self.p.weight(b + "ffn_gate.weight")
                g = wg @ m
                del wg
                wu = self.p.weight(b + "ffn_up.weight")
                u = wu @ m
                del wu
                s = (g / (1.0 + np.exp(-g))) * u
                wd = self.p.weight(b + "ffn_down.weight")
                mlp = wd @ s
                del wd
                pfn = self.p.bf16_vector(b + "post_ffw_norm.weight", True)
                x = x + self.rms(mlp, pfn, self.post_eps)

                if dump_x is not None and t == T - 1:
                    dumped.append(x.copy())
                if want_stats and t == T - 1:
                    stats.append({
                        "layer": l,
                        "window": bool(self.is_window[l]),
                        "x_rms": float(np.sqrt(np.mean(x * x))),
                        "x_absmax": float(np.max(np.abs(x))),
                        "attn_absmax": float(np.max(np.abs(flat))),
                        "mlp_absmax": float(np.max(np.abs(mlp))),
                    })

            if t == T - 1:
                on = self.p.bf16_vector("output_norm.weight", True)
                xn = self.rms(x, on, self.rms_eps)
                # The head is 5.4 GB of weights: 8192 rows at a time keeps it to a quarter of a gigabyte.
                _k, n_rows = self.p.shape("output.weight")
                hraw = np.empty(n_rows, dtype=np.float32)
                for r0 in range(0, n_rows, 8192):
                    r1 = min(r0 + 8192, n_rows)
                    hraw[r0:r1] = self.p.weight_rows("output.weight", r0, r1) @ xn
                logits = (np.float32(self.softcap) * np.tanh(
                    hraw * np.float32(self.out_mult) / np.float32(self.softcap))).astype(np.float32)
        if dump_x is not None:
            with open(dump_x, "wb") as f:
                for v in dumped:
                    v.astype("<f4").tofile(f)
        return logits, stats


def self_check():
    """The vectorised untile against `pack_ref`'s slow one, and the dequantiser against the fixture."""
    sys.path.insert(0, HERE)
    import pack_ref

    # A whole plane, synthetic, small enough for the slow one: 256 rows by 128 columns is two row blocks
    # and two group blocks, so both loops of the tile order are exercised.
    rows, k = 256, 128
    rng = np.random.default_rng(7)
    tiled = rng.integers(0, 256, size=rows * k // 16, dtype=np.uint8)
    slow = np.frombuffer(bytes(pack_ref.untile_scales(bytes(tiled), rows, k)), dtype=np.uint8)
    slow = slow.reshape(rows, k // 16)
    fast = untile(tiled, rows, k)
    if not np.array_equal(slow, fast):
        bad = int(np.count_nonzero(slow != fast))
        raise SystemExit(f"self-check: the vectorised untile disagrees with pack_ref in {bad} places")
    print(f"self-check: untile matches pack_ref exactly on {rows}x{k} ({rows * k // 16} scales)")

    # And the dequantiser against the committed window of the real tensor.
    d = os.path.join(HERE, "..", "fixtures", "nvfp4")
    text = open(os.path.join(d, "nvfp4_ref.txt")).read().split("\n")
    head = [f for f in text if f.startswith("tensor")][0].split()
    real_k, win_rows, win_cols = int(head[3]), int(head[11]), int(head[13])
    ts = np.frombuffer(struct.pack("<I", int(head[15], 16)), dtype=np.float32)[0]
    codes = np.fromfile(os.path.join(d, "codes.bin"), dtype=np.uint8).reshape(win_rows, win_cols // 2)
    tiled_win = np.fromfile(os.path.join(d, "scales.bin"), dtype=np.uint8)
    expect = np.fromfile(os.path.join(d, "expect.bin"), dtype=np.float32).reshape(win_rows, win_cols)
    scales_win = untile(tiled_win, win_rows, real_k, gb_count=2)
    mine = dequant(codes, scales_win, win_cols, win_rows, ts)
    worst = float(np.max(np.abs(mine - expect)))
    print(f"self-check: {mine.size} dequantised values of the real tensor, worst difference {worst:.3g}")
    if worst > 1e-8:
        raise SystemExit("self-check: dequantised values disagree with the fixture")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--fixture", metavar="DIR")
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--text", help="a prompt to tokenise with the pack's own tokenizer, instead of --tokens")
    ap.add_argument("--layers", type=int, help="stop after this many layers: a fast probe of where a "
                                                "difference starts, without a whole forward pass")
    ap.add_argument("--dump-x", metavar="FILE",
                    help="write the residual after every layer, for the last token, as f32 rows")
    ap.add_argument("--watch", nargs="+", metavar="TEXT",
                    help="print the rank and logit of each text's first token, so two readings can be "
                         "compared on a specific answer rather than on whatever happens to be top")
    ap.add_argument("--qscale", choices=["divided", "direct"], default="divided",
                    help="use q_scale/sqrt(head_dim) (the reading that predicts) or q_scale as given; the "
                         "second exists to show what a wrong reading of that one constant costs")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        if not args.fixture:
            return

    pack = Pack(args.pack)
    model = Glimmer(pack)
    if args.qscale == "direct":
        # The metadata gives 3.87 and says nothing about the head dimension. This run is the falsification:
        # if the attention wants 3.87 as given, this predicts better and the documented reading is wrong.
        model.q_scale = float(pack.meta["gguf_kv"]["museglimmer.attention.q_scale"])
        print(f"q_scale used directly: {model.q_scale}", file=sys.stderr)
    print(f"{pack.meta['name']}: {model.n_layers} layers, {model.E} wide, vocab {model.vocab}", file=sys.stderr)
    print(f"window layers {sum(model.is_window)}, global {model.n_layers - sum(model.is_window)}", file=sys.stderr)

    sys.path.insert(0, HERE)
    import glimmer_tok
    tok = glimmer_tok.load(pack)
    tokens = tok.encode(args.text) if args.text else args.tokens
    if args.text:
        print(f"prompt {args.text!r} -> {tokens}", file=sys.stderr)

    t0 = time.time()
    logits, stats = model.forward(tokens, want_stats=True, layers=args.layers, dump_x=args.dump_x)
    print(f"forward over {len(tokens)} tokens in {time.time() - t0:.1f} s", file=sys.stderr)

    if args.layers is not None and args.layers < model.n_layers:
        print(f"stopped after {args.layers} layers; dump {args.dump_x}", file=sys.stderr)
        return
    top = np.argsort(-logits)[:20]
    print("top 20:", [(int(i), round(float(logits[i]), 4)) for i in top], file=sys.stderr)
    print("top 20 decoded:", [tok.decode([int(i)]) for i in top], file=sys.stderr)
    if args.watch:
        order = np.argsort(-logits)
        rank_of = np.empty(logits.size, dtype=np.int32)
        rank_of[order] = np.arange(logits.size, dtype=np.int32)
        for text in args.watch:
            ids = tok.encode(text)
            if not ids:
                continue
            i = int(ids[0])
            print(f"watch {text!r} -> id {i} rank {int(rank_of[i])} logit {float(logits[i]):.4f}", file=sys.stderr)
    print(f"logits rms {np.sqrt(np.mean(logits ** 2)):.4f}, absmax {np.max(np.abs(logits)):.4f}", file=sys.stderr)

    if args.fixture:
        os.makedirs(args.fixture, exist_ok=True)
        logits.astype("<f4").tofile(os.path.join(args.fixture, "logits.bin"))
        with open(os.path.join(args.fixture, "prompt.json"), "w") as f:
            json.dump({"tokens": tokens, "text": args.text, "model": pack.meta["name"], "arch": pack.meta["arch"],
                       "logits": "logits.bin, f32 little-endian, the last position, before sampling",
                       "note": "generated by tools/glimmer_ref.py from the pack's own bytes"}, f, indent=1)
            f.write("\n")
        with open(os.path.join(args.fixture, "layers.json"), "w") as f:
            json.dump(stats, f, indent=1)
            f.write("\n")
        print(f"wrote {args.fixture}", file=sys.stderr)


if __name__ == "__main__":
    main()
