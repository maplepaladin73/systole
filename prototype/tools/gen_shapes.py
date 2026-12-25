#!/usr/bin/env python3
"""Emits `prototype/glimmer_shapes.blood` from a pack's metadata.

The engine needs the geometry and the offset of each tensor it reads, and that is all of the pack's 9.7 MB
of JSON it needs. Rather than put a JSON parser in Blood before the forward pass exists, this generates a
Blood module of constants and a flat table, which is a normal build step and keeps the engine's runtime
portable: the generated file is committed, and `--check` says whether it is stale.

    python3 tools/gen_shapes.py PACK --out ../glimmer_shapes.blood
    python3 tools/gen_shapes.py PACK --out ../glimmer_shapes.blood --check

The table is `(family, layer)` flattened: twelve tensors a layer in a fixed order, so the engine indexes
`offset_of(family, layer)`. The FP32 companions are resolved here, at generation time, because a tensor
scale is a value and not a tensor the engine ever needs to read as one.
"""

import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The tensors of a layer, in the order the engine's `Family` indexes them, with the kind it reads them as.
LAYER_TENSORS = [
    ("attn_norm", "norm"),
    ("attn_qgkv", "nvfp4"),
    ("attn_output", "nvfp4"),
    ("post_attention_norm", "norm"),
    ("ffn_norm", "norm"),
    ("ffn_gate", "nvfp4"),
    ("ffn_up", "nvfp4"),
    ("ffn_down", "nvfp4"),
    ("post_ffw_norm", "norm"),
]
GLOBAL_TENSORS = [
    ("token_embd", "nvfp4"),
    ("output", "nvfp4"),
    ("output_norm", "norm"),
]

KIND = {"norm": 1, "nvfp4": 2}


def load_meta(path):
    HEADER = struct.Struct("<8sIIQBB6s32s")
    SECTION = struct.Struct("<64sQQ32sB15s")
    with open(path, "rb") as f:
        magic, version, n, file_bytes, _part, _extra, _pad, _id = HEADER.unpack(f.read(HEADER.size))
        if magic != b"BASALTMF":
            raise SystemExit(f"{path}: magic {magic!r}")
        sections = {}
        for _ in range(n):
            name, offset, size, _sha, _sp, _rest = SECTION.unpack(f.read(SECTION.size))
            sections[name.split(b"\0", 1)[0].decode()] = (offset, size)
    offset, size = sections["meta"]
    with open(path, "rb") as f:
        f.seek(offset)
        meta = json.loads(f.read(size))
    return sections, meta


def f32_at(path, at):
    with open(path, "rb") as f:
        f.seek(at)
        raw = f.read(4)
    if len(raw) != 4:
        raise SystemExit(f"{path}: nothing at {at}")
    return struct.unpack("<f", raw)[0]


def emit(path, sections, meta):
    gguf_base = sections["gguf"][0]
    tensors = meta["tensors"]
    kv = meta["gguf_kv"]
    n_layers = int(kv["museglimmer.block_count"])
    pattern = [bool(v) for v in kv["museglimmer.attention.sliding_window_pattern"]]

    def entry(name, kind):
        rec = tensors[name]
        shape = [int(v) for v in rec["shape"]]
        scale = None
        if kind == "nvfp4":
            stem = name.rsplit(".", 1)[0]
            companion = tensors.get(stem + ".scale")
            if companion is None:
                raise SystemExit(f"{name}: no {stem}.scale companion")
            scale = f32_at(path, gguf_base + companion["offset"])
        return rec, shape, scale

    lines = []
    w = lines.append
    w("/// The model's geometry and where its tensors live. **Generated** by `tools/gen_shapes.py` from the")
    w(f"/// pack's `meta`: do not edit. `{os.path.basename(path)}`")
    w("///")
    w("/// Twelve readings of the pack turned into constants: the geometry, the sliding-window pattern, and")
    w("/// for every tensor the engine reads, its offset inside the `gguf` section, its shape, and the FP32")
    w("/// tensor scale already resolved (an NVFP4 tensor's `weight_scale_2`, multiplied into every value).")
    w("/// The blocks are families and layers, flattened, so a lookup is index arithmetic rather than a search.")
    w("namespace glimmer")
    w("")
    w(f"pub const N_LAYER: u64 = {n_layers}u64")
    w(f"pub const EMBED: u64 = {int(kv['museglimmer.embedding_length'])}u64")
    w(f"pub const FFN: u64 = {int(kv['museglimmer.feed_forward_length'])}u64")
    w(f"pub const N_HEAD: u64 = {int(kv['museglimmer.attention.head_count'])}u64")
    w(f"pub const N_HEAD_KV: u64 = {int(kv['museglimmer.attention.head_count_kv'])}u64")
    w(f"pub const HEAD_DIM: u64 = {int(kv['museglimmer.attention.key_length'])}u64")
    w(f"pub const VOCAB: u64 = {int(kv['museglimmer.vocab_size'])}u64")
    w(f"pub const VOCAB_ROWS: u64 = {int(tensors['output.weight']['shape'][1])}u64")
    w(f"pub const WINDOW: u64 = {int(kv['museglimmer.attention.sliding_window'])}u64")
    w(f"pub const RMS_EPS: f32 = {kv['museglimmer.attention.layer_norm_rms_epsilon']:.9g}f32")
    w(f"pub const POST_EPS: f32 = {kv['museglimmer.attention.post_norm_epsilon']:.9g}f32")
    w(f"pub const LOGIT_CAP: f32 = {kv['museglimmer.final_logit_softcapping']:.9g}f32")
    w(f"pub const OUT_MULT: f32 = {kv['museglimmer.output_multiplier']:.9g}f32")
    w(f"pub const Q_SCALE: f32 = {kv['museglimmer.attention.q_scale']:.9g}f32")
    w(f"pub const ROPE_BASE: f32 = {kv['museglimmer.rope.freq_base']:.9g}f32")
    w("")
    w("/// What a tensor is read as.")
    w("pub const KIND_NONE: u8 = 0u8")
    w("pub const KIND_NORM: u8 = 1u8    // BF16, `1 + w` when the norm is centred")
    w("pub const KIND_NVFP4: u8 = 2u8")
    w("")
    w("/// The families of a layer, as `Family` indexes them.")
    for i, (name, kind) in enumerate(LAYER_TENSORS):
        const = "F_" + name.upper()
        w(f"pub const {const}: u64 = {i}u64")
    w(f"pub const LAYER_FAMILIES: u64 = {len(LAYER_TENSORS)}u64")
    r, shape, _s = entry("blk.0.attn_qgkv.weight", "nvfp4")
    w("")
    w("/// A layer attention tensor's row count: q, the attention gate, k and v stacked by rows.")
    w(f"pub const QGKV_ROWS: u64 = {shape[1]}u64")
    w(f"pub const Q_ROWS: u64 = {int(kv['museglimmer.attention.head_count']) * int(kv['museglimmer.attention.key_length'])}u64")
    w(f"pub const KV_ROWS: u64 = {int(kv['museglimmer.attention.head_count_kv']) * int(kv['museglimmer.attention.key_length'])}u64")
    w("")
    w("/// Whether layer `l` attends a window (true) or every position (false).")
    w("pub fn is_window(l: u64) -> bool {")
    w("    match l {")
    for i, v in enumerate(pattern):
        w(f"        {i}u64 => {'true' if v else 'false'},")
    w("        _ => true,")
    w("    }")
    w("}")
    w("")
    # per-layer entries, flattened as layer * LAYER_FAMILIES + family
    w("/// `blk.<layer>.<family>` inside the `gguf` section.")
    w("pub fn layer_offset(layer: u64, family: u64) -> u64 {")
    w("    match layer * LAYER_FAMILIES + family {")
    flat = []
    for l in range(n_layers):
        for fam_i, (name, kind) in enumerate(LAYER_TENSORS):
            rec, shape, _scale = entry(f"blk.{l}.{name}.weight", kind)
            flat.append((l * len(LAYER_TENSORS) + fam_i, int(rec["offset"]), shape, kind))
    for idx, offset, _shape, _kind in flat:
        w(f"        {idx}u64 => {offset}u64,")
    w("        _ => 0u64,")
    w("    }")
    w("}")
    w("")
    w("/// `[k, rows]` of `blk.<layer>.<family>`; a norm's `rows` is 0.")
    w("pub fn layer_shape(layer: u64, family: u64) -> (u64, u64) {")
    w("    match layer * LAYER_FAMILIES + family {")
    for idx, _offset, shape, kind in flat:
        if kind == "norm":
            w(f"        {idx}u64 => ({int(shape[0])}u64, 0u64),")
        else:
            w(f"        {idx}u64 => ({int(shape[0])}u64, {int(shape[1])}u64),")
    w("        _ => (0u64, 0u64),")
    w("    }")
    w("}")
    w("")
    w("/// What `blk.<layer>.<family>` is read as: one of `KIND_*`.")
    w("pub fn layer_kind(layer: u64, family: u64) -> u8 {")
    w("    match family {")
    for fam_i, (name, kind) in enumerate(LAYER_TENSORS):
        w(f"        {fam_i}u64 => {KIND[kind]}u8,   // {name}")
    w("        _ => KIND_NONE,")
    w("    }")
    w("}")
    w("")
    w("/// The FP32 tensor scale of `blk.<layer>.<family>`, already resolved; 1 for a norm.")
    w("pub fn layer_scale(layer: u64, family: u64) -> f32 {")
    w("    match layer * LAYER_FAMILIES + family {")
    for l in range(n_layers):
        for fam_i, (name, kind) in enumerate(LAYER_TENSORS):
            if kind != "nvfp4":
                continue
            rec, shape, scale = entry(f"blk.{l}.{name}.weight", kind)
            bits = struct.unpack("<I", struct.pack("<f", scale))[0]
            w(f"        {l * len(LAYER_TENSORS) + fam_i}u64 => std.f32.from_bits({bits:#010x}u32),")
    w("        _ => 1.0f32,")
    w("    }")
    w("}")
    w("")
    w("/// The global tensors, as `Global` indexes them.")
    for i, (name, kind) in enumerate(GLOBAL_TENSORS):
        w(f"pub const G_{name.upper()}: u64 = {i}u64")
    w(f"pub const GLOBAL_FAMILIES: u64 = {len(GLOBAL_TENSORS)}u64")
    w("")
    w("pub fn global_offset(family: u64) -> u64 {")
    w("    match family {")
    for fam_i, (name, kind) in enumerate(GLOBAL_TENSORS):
        rec, shape, scale = entry(name + ".weight", kind)
        w(f"        {fam_i}u64 => {int(rec['offset'])}u64,   // {name}")
    w("        _ => 0u64,")
    w("    }")
    w("}")
    w("")
    w("pub fn global_shape(family: u64) -> (u64, u64) {")
    w("    match family {")
    for fam_i, (name, kind) in enumerate(GLOBAL_TENSORS):
        rec, shape, scale = entry(name + ".weight", kind)
        if kind == "norm":
            w(f"        {fam_i}u64 => ({int(shape[0])}u64, 0u64),")
        else:
            w(f"        {fam_i}u64 => ({int(shape[0])}u64, {int(shape[1])}u64),")
    w("        _ => (0u64, 0u64),")
    w("    }")
    w("}")
    w("")
    w("pub fn global_kind(family: u64) -> u8 {")
    w("    match family {")
    for fam_i, (name, kind) in enumerate(GLOBAL_TENSORS):
        w(f"        {fam_i}u64 => {KIND[kind]}u8,   // {name}")
    w("        _ => KIND_NONE,")
    w("    }")
    w("}")
    w("")
    w("pub fn global_scale(family: u64) -> f32 {")
    w("    match family {")
    for fam_i, (name, kind) in enumerate(GLOBAL_TENSORS):
        if kind != "nvfp4":
            continue
        rec, shape, scale = entry(name + ".weight", kind)
        bits = struct.unpack("<I", struct.pack("<f", scale))[0]
        w(f"        {fam_i}u64 => std.f32.from_bits({bits:#010x}u32),")
    w("        _ => 1.0f32,")
    w("    }")
    w("}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    sections, meta = load_meta(args.pack)
    text = emit(args.pack, sections, meta)

    if args.check:
        if not os.path.exists(args.out):
            raise SystemExit(f"{args.out}: missing")
        have = open(args.out).read()
        if have != text:
            raise SystemExit(f"{args.out}: stale, regenerate with tools/gen_shapes.py")
        print(f"{args.out}: up to date ({len(text)} bytes)")
        return

    with open(args.out, "w") as f:
        f.write(text)
    print(f"wrote {args.out}: {len(text)} bytes, {len(text.splitlines())} lines")


if __name__ == "__main__":
    main()
