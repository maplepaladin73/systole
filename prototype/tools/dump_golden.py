"""Dump the loop adapter's golden vectors as raw little-endian f32 plus a JSON manifest.

Blood cannot read `.npz`. This writes, into `prototype/tools/golden/`:

  <name>.f32        one raw little-endian float32 array per file, row-major
  manifest.json     dtype, and for every array its name, file, shape and strides

It dumps the inputs and outputs `loop_ref.py` produced (`entry_*`, `mixer_*`, `lora_*`, `A`, `M`, `xq`) and,
because the Blood test needs them, the exact checkpoint tensors those vectors were computed from: the
workspace entry's two norms, its gates and its 32-rank pair; core step 1's mixer; and core step 0's q_proj
LoRA. The names are the checkpoint's, so the mapping stays checkable against `loop_ref.py`.

Every file is read back and compared with the array it came from, bit for bit, before the manifest is
written: a dump that does not reload identically is not a dump.
"""
import json
import os
import struct

import numpy as np

ENGINE = os.path.expanduser("~/.openclaw/workspace/research/blood-inference-engine")
NPZ = f"{ENGINE}/prototype/tools/loop_golden.npz"
CK = os.path.expanduser("~/loop-glimmer/train/stageB/ckpt_900.safetensors")
OUT = f"{ENGINE}/prototype/tools/golden"

# The checkpoint tensors the three kernels read, named exactly as the checkpoint names them.
WEIGHTS = [
    "workspace_entry.norm_a.weight",
    "workspace_entry.norm_s.weight",
    "workspace_entry.entry_a",
    "workspace_entry.entry_b",
    "workspace_entry.g_state_base",
    "workspace_entry.g_state_pass",
    "workspace_entry.g_state_rem",
    "workspace_entry.g_mix_base",
    "workspace_entry.g_mix_pass",
    "workspace_entry.g_mix_rem",
    "core_steps.1.mixer.norm.weight",
    "core_steps.1.mixer.mix_a",
    "core_steps.1.mixer.mix_b",
    "core_steps.1.mixer.gamma",
    "core_steps.1.mixer.gamma_pass",
    "core_steps.1.mixer.gamma_rem",
    "core_steps.1.mixer.delta_kappa",
    "core_steps.1.mixer.dkappa_pass",
    "core_steps.1.mixer.dkappa_rem",
    "core_steps.0.layer.self_attn.q_proj.lora_a",
    "core_steps.0.layer.self_attn.q_proj.lora_b",
    "core_steps.0.layer.self_attn.q_proj.pass_delta",
    "core_steps.0.layer.self_attn.q_proj.rem_delta",
]

VECTORS = ["A", "M", "xq", "entry_faith", "mixer_faith", "lora_faith",
           "entry_amp100", "mixer_amp100", "lora_amp100"]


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


def file_stem(name):
    """The manifest names a checkpoint key; a file name may not contain dots and slashes."""
    return name.replace(".", "__")


def strides_of(shape):
    s = []
    acc = 1
    for d in reversed(shape):
        s.append(acc)
        acc *= d
    return list(reversed(s))


def main():
    os.makedirs(OUT, exist_ok=True)
    ck = load_ckpt(CK)
    with np.load(NPZ) as z:
        vectors = {k: np.ascontiguousarray(z[k], dtype=np.float32) for k in VECTORS}
        missing = [k for k in VECTORS if k not in z.files]
        assert not missing, f"npz is missing {missing}"

    arrays = {}
    kinds = {}
    for name, a in vectors.items():
        arrays[name] = a
        kinds[name] = "vector"
    for name in WEIGHTS:
        assert name in ck, f"checkpoint has no {name}"
        # Kept at its checkpoint shape: the bytes are the same row-major order either way, and the manifest
        # then states the shape the kernel indexes, so a transposed read cannot pass unnoticed.
        arrays[name] = np.ascontiguousarray(ck[name], dtype=np.float32)
        kinds[name] = "weight"

    entries = []
    for name, a in arrays.items():
        flat = a.reshape(-1)
        fname = file_stem(name) + ".f32"
        path = os.path.join(OUT, fname)
        with open(path, "wb") as f:
            f.write(flat.astype("<f4").tobytes())
        entries.append({
            "name": name,
            "file": fname,
            "kind": kinds[name],
            "shape": list(a.shape),
            "strides": strides_of(a.shape),
            "elems": int(flat.size),
        })

    manifest = {
        "dtype": "float32-little-endian",
        "byte_order": "little",
        "source_npz": os.path.basename(NPZ),
        "source_ckpt": CK,
        "seed": 20261226,
    }
    # One array per line: valid JSON, and the Blood reader can take an entry apart with byte offsets
    # instead of needing a parser it does not have.
    lines = ["{"]
    for k, v in manifest.items():
        lines.append(f'  "{k}": {json.dumps(v)},')
    lines.append('  "arrays": [')
    for i, e in enumerate(entries):
        tail = "," if i + 1 < len(entries) else ""
        lines.append("    " + json.dumps(e, separators=(", ", ": ")) + tail)
    lines.append("  ]")
    lines.append("}")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # The check that makes this a dump rather than a hope: read every file back and compare.
    reloaded = json.load(open(os.path.join(OUT, "manifest.json")))
    assert reloaded["dtype"] == "float32-little-endian"
    assert len(reloaded["arrays"]) == len(arrays)
    worst = 0.0
    checked = 0
    for e in reloaded["arrays"]:
        raw = open(os.path.join(OUT, e["file"]), "rb").read()
        assert len(raw) == e["elems"] * 4, f"{e['file']}: {len(raw)} bytes for {e['elems']} floats"
        back = np.frombuffer(raw, dtype="<f4").reshape(e["shape"])
        want = arrays[e["name"]]
        assert back.shape == want.shape, f"{e['file']}: {back.shape} != {want.shape}"
        assert back.dtype == np.float32
        diff = np.abs(back.astype(np.float64) - want.astype(np.float64)).max()
        worst = max(worst, float(diff))
        checked += back.size
        print(f"  {e['name']:60s} {str(e['shape']):14s} {back.size:7d} floats  reloaded max|d| {diff}")
    print(f"reloaded {checked} floats from {len(reloaded['arrays'])} files, worst |d| {worst}")
    assert worst == 0.0, f"dump does not reload identically: {worst}"
    print("dump verified bit-identical, wrote", OUT)


if __name__ == "__main__":
    main()
