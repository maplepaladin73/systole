import os
"""Fold the loop checkpoint's gates into something a plain GEMV can consume.

The reader folds at load (src/model/loop/schedule.cpp:108 `fold_lora_b`, :119 `fold_gate`):
    folded_B[o,k] = B[o,k] * (1 + pass_delta[0,k] + rem_delta[0,k]) * (alpha/rank)
    folded_gate[j] = tanh(base[j] + pass_row[0,j] + rem_row[0,j])
so the adapter's arithmetic becomes ordinary matrices. This script does the fold in numpy and checks it
against the unfolded formula that modules.py trains with, on random activations.
"""
import json, struct, sys
import numpy as np

H = 6656
ALPHA, RANK = 32.0, 16
EPS = 1e-6
CK = os.path.expanduser("~/loop-glimmer/train/stageB/ckpt_900.safetensors")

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
            out[k] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(v["shape"])
        return out

t = load(CK)
print("loaded", len(t), "tensors")

def fold_lora_b(b, pd, rd, alpha=ALPHA):
    gate = 1.0 + pd.reshape(-1) + rd.reshape(-1)
    return b * gate[None, :] * (alpha / b.shape[1])

def fold_gate(base, pr, rr):
    return np.tanh(base.reshape(-1) + pr.reshape(-1) + rr.reshape(-1))

# ---- 1. the LoRA fold, checked against the unfolded formula ----
rng = np.random.default_rng(0)
worst = 0.0
for step in (0, 7, 15):
    for proj in ("self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj"):
        p = f"core_steps.{step}.layer.{proj}."
        A, B = t[p + "lora_a"], t[p + "lora_b"]
        pd, rd = t[p + "pass_delta"], t[p + "rem_delta"]
        x = rng.standard_normal(A.shape[1]).astype(np.float32)
        # unfolded: modules.py LoRALinear.delta
        h = x @ A.T
        h = h * (1.0 + pd.reshape(-1) + rd.reshape(-1))
        y_unfolded = (h @ B.T) * (ALPHA / RANK)
        # folded: one matvec pair, no gate
        y_folded = (x @ A.T) @ fold_lora_b(B, pd, rd).T
        worst = max(worst, float(np.max(np.abs(y_unfolded - y_folded))))
print(f"lora fold vs unfolded formula: worst abs diff {worst:.3e} over 9 tables")

# folding the gate into B is only equal to gating in rank space: a single post-scale of y cannot be it
p = "core_steps.0.layer.self_attn.q_proj."
A, B = t[p + "lora_a"], t[p + "lora_b"]
pd, rd = t[p + "pass_delta"], t[p + "rem_delta"]
x = rng.standard_normal(A.shape[1]).astype(np.float32)
g = 1.0 + pd.reshape(-1) + rd.reshape(-1)
rank_space = ((x @ A.T) * g @ B.T) * (ALPHA / RANK)
scalar = ((x @ A.T) @ B.T) * (ALPHA / RANK) * float(g.mean())
print(f"rank-space gate {np.abs(rank_space).mean():.4e} vs one scalar post-scale "
      f"{np.abs(scalar).mean():.4e}, differing by up to {float(np.max(np.abs(rank_space - scalar))):.3e}")

# ---- 2. the gate fold, checked against tanh(base + pass + rem) ----
e = "workspace_entry."
gs = fold_gate(t[e + "g_state_base"], t[e + "g_state_pass"], t[e + "g_state_rem"])
gm = fold_gate(t[e + "g_mix_base"], t[e + "g_mix_pass"], t[e + "g_mix_rem"])
print(f"entry gates: gs in [{gs.min():.4f}, {gs.max():.4f}] mean {gs.mean():.4f}; "
      f"gm in [{gm.min():.4f}, {gm.max():.4f}] mean {gm.mean():.4f}")
for step in (1, 5, 9, 13):
    m = f"core_steps.{step}.mixer."
    g = fold_gate(t[m + "gamma"], t[m + "gamma_pass"], t[m + "gamma_rem"])
    dk = fold_gate(t[m + "delta_kappa"], t[m + "dkappa_pass"], t[m + "dkappa_rem"])
    print(f"mixer {step:2d}: g in [{g.min():.4f}, {g.max():.4f}] mean {g.mean():+.4f}; "
          f"dk in [{dk.min():.4f}, {dk.max():.4f}] mean {dk.mean():+.4f}")

# ---- 3. is the loop live, or trained to near-identity? ----
nz = []
for step in range(16):
    for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        p = f"core_steps.{step}.layer.{proj}.lora_b"
        nz.append(float(np.abs(t[p]).mean()))
print(f"lora_b mean |w| across 112 tables: min {min(nz):.3e} max {max(nz):.3e} mean {sum(nz)/len(nz):.3e}")
