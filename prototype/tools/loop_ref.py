import os
"""Golden vectors for the loop adapter's three kernels, from the real checkpoint.

Emits, for a fixed seeded input, the fp32 output of:
  entry(A, M)  -> R   (workspace_entry)
  mixer(R, M)  -> R'  (core_steps.1.mixer)
  lora(x, q_proj, step 0) -> delta
each both faithful and with every gate scaled 100x. The blood implementation must reproduce these; the
amplified cases are the ones that catch placement errors (see LOOP_SPEC.md).
"""
import json, struct
import numpy as np

H, RANK, ALPHA, EPS = 6656, 16, 32.0, 1e-6
CK = os.path.expanduser("~/loop-glimmer/train/stageB/ckpt_900.safetensors")
OUT = os.path.expanduser("~/.openclaw/workspace/research/blood-inference-engine/prototype/tools/loop_golden.npz")

def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n)); hdr.pop("__metadata__", None)
        base = 8 + n; out = {}
        for k, v in hdr.items():
            a, b = v["data_offsets"]; f.seek(base + a)
            out[k] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(v["shape"]).astype(np.float32)
        return out

t = load(CK)
g = lambda p: t[p].reshape(-1)

def rms_of(x):
    return np.sqrt(np.float64(np.mean(np.square(x, dtype=np.float64))) + EPS)

def grms(x, w):
    return (x.astype(np.float64) * w.astype(np.float64)) / rms_of(x)

def entry(A, M, amp):
    e = "workspace_entry."
    ns = grms(M, g(e + "norm_s.weight"))
    na = grms(A, g(e + "norm_a.weight"))
    rms_a = rms_of(A)
    delta = (np.concatenate([ns, na]) @ t[e + "entry_a"].T.astype(np.float64)) @ t[e + "entry_b"].T.astype(np.float64)
    gs = np.tanh(amp * (g(e + "g_state_base") + g(e + "g_state_pass") + g(e + "g_state_rem")))
    gm = np.tanh(amp * (g(e + "g_mix_base") + g(e + "g_mix_pass") + g(e + "g_mix_rem")))
    s_hat = ns * (rms_a / rms_of(ns))
    d = delta * (rms_a / rms_of(delta))
    return (A.astype(np.float64) + gs * (s_hat - A.astype(np.float64)) + gm * d).astype(np.float32)

def mixer(R, M, amp, step=1):
    m = f"core_steps.{step}.mixer."
    u = grms(M, g(m + "norm.weight"))
    delta = (u @ t[m + "mix_a"].T.astype(np.float64)) @ t[m + "mix_b"].T.astype(np.float64)
    gam = np.tanh(amp * (g(m + "gamma") + g(m + "gamma_pass") + g(m + "gamma_rem")))
    dk = np.tanh(amp * (g(m + "delta_kappa") + g(m + "dkappa_pass") + g(m + "dkappa_rem")))
    d = delta * (rms_of(R) / rms_of(delta))
    rf = R.astype(np.float64)
    return (rf + dk * rf + gam * d).astype(np.float32)

def lora(x, proj="self_attn.q_proj", step=0, amp=1.0):
    p = f"core_steps.{step}.layer.{proj}."
    h = x.astype(np.float64) @ t[p + "lora_a"].T.astype(np.float64)
    h = h * (1.0 + amp * (g(p + "pass_delta") + g(p + "rem_delta")))
    return ((h @ t[p + "lora_b"].T.astype(np.float64)) * (ALPHA / RANK)).astype(np.float32)

rng = np.random.default_rng(20261226)
A = rng.standard_normal(H).astype(np.float32)
M = rng.standard_normal(H).astype(np.float32)
xq = rng.standard_normal(H).astype(np.float32)

res = {}
for amp, tag in ((1.0, "faith"), (100.0, "amp100")):
    R = entry(A, M, amp)
    res["entry_" + tag] = R
    res["mixer_" + tag] = mixer(R, M, amp)
    res["lora_" + tag] = lora(xq, amp=amp)
res["A"], res["M"], res["xq"] = A, M, xq
np.savez_compressed(OUT, **res)

for tag in ("faith", "amp100"):
    e, mx, lo = res["entry_" + tag], res["mixer_" + tag], res["lora_" + tag]
    print(f"{tag:6s} entry |R| mean {np.abs(e).mean():.6f} rms {rms_of(e):.6f}  "
          f"mixer rms {rms_of(mx):.6f}  lora |d| mean {np.abs(lo).mean():.6f} rms {rms_of(lo):.6f}")
# how far the adapter moves the stream, per setting
for amp, tag in ((1.0, "faith"), (100.0, "amp100")):
    d = res["entry_" + tag] - A
    print(f"{tag:6s} entry moved the anchor by rms {rms_of(d):.6f} "
          f"({100.0 * rms_of(d) / rms_of(A):.3f}% of the anchor)")
print("wrote", OUT)
