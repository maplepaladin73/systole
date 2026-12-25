# The loop adapter, exactly

Transcribed from the code that produced the checkpoint, not inferred from tensor names. Every claim below
cites a file under `/home/robert/repos/basalt-wt-sft/`; the mirror that trained it is
`training/loop_glimmer/modules.py`, and the C++ reader it is tested against is `src/model/loop/`.

## Checkpoint configuration

`ckpt_900.safetensors` gives these numbers directly:

| field | value | how it is known |
|---|---|---|
| tensors | 494 | 10 + 4x9 + 16x7x4, matching `adapter_tensor_shapes` exactly |
| `n_slots` S | 1 | `pass_delta` is `[1, 16]`, and `S = max_passes - 1` (export.py) |
| `max_passes` | 2 | the above |
| `num_passes` | 2 | `n_tables = (num_passes - 1) * core_len = 16` |
| `core_len` CL | 16 | the above, with 16 LoRA tables present |
| `mixer_layers` | 4 layers, at core indices 1, 5, 9, 13 | the 9-tensor mixers live at those `core_steps.i` |
| `lora_rank` r | 16 | `lora_a [16, in]` |
| `alpha` | 32.0 | `LoRALinear` default; **scale = alpha/rank = 2.0** |
| `entry_rank`, `mixer_rank` | 32 | `entry_a [32, 6656]`, `mix_a [32, 6656]` |
| hidden H | 6656 | every wide tensor |
| `delta_rms_match` | true | `entry_b`/`mix_b` shaped `[H, rank]`, and the default |

With S = 1, `slot(idx) = max(0, min(idx, min(n_slots-1, max_slot))) = 0`, so every gate uses row 0. The
per-pass and per-rem machinery is present in the shapes and inert at this T.

## The three kernels (modules.py, "exact kernel form")

`EPS = 1e-6`, matching `kEps` in `src/model/loop/kernels.cu`. `rms_of(x) = sqrt(mean(x^2) + eps)`, so the
eps is inside the sqrt. `grms(x, w) = x * w / rms_of(x)`.

### LoRA on one projection

```
h = x @ A^T                      # [rank], fp32
h = h * (1 + pass_delta[0] + rem_delta[0])   # elementwise over the rank channels
d = (h @ B^T) * (alpha / rank)   # alpha/rank = 2.0
y = base(x) + d
```

The gate is applied in the **rank** space before `B`, not on the output. That matters: folding it after `B`
gives a different answer whenever the rank channels are not equal.

At load the reader folds it into B instead, which is equivalent:
`folded_B[o,k] = B[o,k] * (1 + pd[k] + rd[k]) * (alpha/rank)` (`fold_lora_b`, schedule.cpp:108).

### Workspace entry (once per extra pass, at core step 0)

```
ns        = grms(M, norm_s)                    # M is the carried mprev
na, rms_a = grms(A, norm_a)                    # A is the anchor: the input to core step 0
delta     = [ns ; na] @ entry_a^T @ entry_b^T  # concat is 2H wide, rank 32
gs        = tanh(g_state_base + g_state_pass[0] + g_state_rem[0])
gm        = tanh(g_mix_base   + g_mix_pass[0]   + g_mix_rem[0])
s_hat     = ns * (rms_a / rms_of(ns))
d         = delta * (rms_a / rms_of(delta))
R         = A + gs * (s_hat - A) + gm * d
```

`fold_gate(base, pass, rem, n, tanh=true)` in schedule.cpp:119 does the three-way sum and the tanh.
At init every gate is 0, so `gs = gm = 0` and `R == A` exactly — which is why a folded zero-init loop is
bit-identical to the base model, and a useful test.

### Cross-pass mixer (after core steps 1, 5, 9, 13 of an extra pass)

```
u     = grms(M, norm)
delta = u @ mix_a^T @ mix_b^T
g     = tanh(gamma        + gamma_pass[0]  + gamma_rem[0])
dk    = tanh(delta_kappa  + dkappa_pass[0] + dkappa_rem[0])
d     = delta * (rms_of(R) / rms_of(delta))
R'    = R + dk * R + g * d
```

Note `R' = R*(1+dk) + g*d`: `delta_kappa` is a multiplicative rescale of the whole workspace, not a residual
add. Both vectors are 6656 wide, so `dk` is a per-channel rescale.

## The pass schedule (schedule.cpp:80 `schedule()`)

With `passes = 2`:

1. **Pass 0**: the core layers run as plain model layers, base weights only, no LoRA, no adapter. The visit
   at the first core layer sets `save_anchor` (that layer's input is `A`); the visit at the last core layer
   sets `save_mprev` (that layer's state is `M`).
2. **Pass 1**: 16 visits, layer `core_lb + i` for i in 0..15, each with `lora = (p-1)*CL + i = i`. So **core
   step i uses LoRA table i**. The visit at i == 0 carries `entry = true`: it replaces the stream with
   `R = entry(A, M)`. A visit at a mixer layer carries `mixer = lora`, so the four mixers fire at i = 1, 5, 9,
   13 — after the step whose table index they are stored under, on the same workspace.
3. `final` is true for the last pass, so the logits come from pass 1.

`materialize` is set where the workspace has to be written somewhere the next consumer can read it: at
`save_mprev`, and at `i+1 < CL && has_mixer(layer+1)`. That is a hint about where the workspace lives between
steps, not about the arithmetic.

## The two hook points, answered (`src/models/museglimmer/session_forward.cpp`)

The forward settles both questions I had left open, and one of the answers matters for our engine's
prefetching.

**What `M` is.** `R` *after* the core's last visit of every pass but the last — the code comments it in those
words. `save_mprev` fires after `ffn_end`, so `M` is the post-layer residual leaving core step 15 of pass 0,
not the residual entering it. The anchor is the opposite case: `save_anchor` copies `x.x` at the top of the
visit, so `A` is the residual **entering** core step 0.

**How the workspace re-enters.** The entry and the mixer both write **straight into the residual stream**
(`loop_entry_rows(entry, R_anchor, R_mprev, x.x, ...)`), and then, if either fired, the layer's attention norm
is recomputed on the new stream:

```
if (entry || mixer) { entry_into(x.x); mixer_into(x.x); norm_pack(x.x, attn_norm, ...); }
```

So the workspace replaces the residual *before* the layer's attention norm, and the norm must be redone
because its input changed. The mixer fires at the **start** of its own visit, before that layer computes, with
`M` still the pass-0 stream.

The ordering inside one visit is therefore: save anchor (if pass 0, first core layer), then entry and/or
mixer into `x.x`, then re-norm, then the layer with its LoRA deltas, then save `M` (if last core layer, and
not the last pass).

**Why this is a trap for us.** `glimmer_forward.blood` prefetches every layer's norm weights once and norms
the activation on the card. The loop breaks that assumption: at four of the sixteen core steps of pass 1 the
activation changes after the schedule would normally have normed it. Any implementation that norms the stream
once per visit must run the entry and mixer **first** and re-norm afterwards, or it will compute the whole
layer on a stale normalised activation and still produce perfectly plausible logits.

## What is now writable without further reading

- per-projection LoRA, all sixteen tables, all seven projections: the formula is exact and needs no hook
- the entry and mixer arithmetic, on full-width fp32 rows
- their placement: into `x.x` before the attention norm, with a re-norm after

Left: nothing on the arithmetic; only the wiring into our forward, and reading `kernels.cu` for the exact
`loop_entry_rows`/`loop_mixer_rows` epilogue if our results disagree with basalt's.
