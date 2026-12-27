#!/usr/bin/env python3
import os
"""Writes the loop checkpoint as raw f32 files plus a manifest, in the shape `golden_open` already reads.

`tools/dump_golden.py` wrote nine vectors for the kernel tests; this writes all 494 checkpoint tensors so the
engine can load the adapter it actually serves with, through the same reader the tests already trust. The
manifest is plain JSON with one array per line, which is what lets Blood scan it without a JSON parser.
"""
import json, os, struct, sys
import numpy as np

SRC = os.path.expanduser("~/loop-glimmer/train/stageB/ckpt_900.safetensors")
OUT = os.path.expanduser("~/.openclaw/workspace/research/blood-inference-engine/prototype/tools/loop_ckpt")

def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            a, b = v["data_offsets"]
            f.seek(base + a)
            out[k] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(v["shape"]).astype("<f4")
        return out

def main():
    t = load(SRC)
    os.makedirs(OUT, exist_ok=True)
    lines = ["{"]
    lines.append('  "count": %d,' % len(t))
    lines.append('  "arrays": [')
    names = sorted(t)
    for i, name in enumerate(names):
        safe = name.replace(".", "_").replace("/", "_")
        fn = safe + ".f32"
        arr = np.ascontiguousarray(t[name])
        arr.tofile(os.path.join(OUT, fn))
        shape = ",".join(str(d) for d in arr.shape) if arr.ndim > 1 else str(arr.shape[0])
        tail = "," if i + 1 < len(names) else ""
        lines.append('    {"name": "%s", "file": "%s", "shape": [%s], "elems": %d}%s'
                     % (name, fn, shape, arr.size, tail))
    lines.append("  ]")
    lines.append("}")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # prove the dump round-trips before anything reads it
    worst = 0.0
    total = 0
    for name in names:
        back = np.fromfile(os.path.join(OUT, name.replace(".", "_").replace("/", "_") + ".f32"), dtype="<f4")
        total += back.size
        worst = max(worst, float(np.max(np.abs(back.reshape(t[name].shape) - t[name]))))
    print(f"wrote {len(names)} tensors, {total} floats to {OUT}, worst reload difference {worst}")

if __name__ == "__main__":
    main()
