# Muse Glimmer 1.5 30B — the forward pass, as its own weights and metadata define it

The authority here is the model: Muse Glimmer 1.5 is Apache-2.0, its weights are what we read, and this
document describes its architecture and the arithmetic its format implies. It is a specification for our own
implementation, not a description of anyone's code — see `PROVENANCE.md` for the rule and for the one place
an ambiguity had to be resolved by observing another engine rather than by reading a description.

Everything here was established from the pack's own `meta` — the geometry, the epsilons, the window
pattern, the query scale, the softcap are all in `gguf_kv` — and, where the metadata is silent about the
order of operations, from the model's behaviour: two details (`q_scale / sqrt(head_dim)` rather than
`q_scale`, and the smaller epsilon on the two post-norms) cannot be inferred from tensor shapes and were
settled by checking what produces a plausible forward pass. They are marked as such below.

Nothing in the pack is requantised, so every product here reads the release's NVFP4 codes, its UE4M3
block scales and its FP32 tensor scale. `systole` reads them with `pack.nvfp4`.

## Geometry

| | |
|---|---|
| layers | 52, dense |
| width | 6656 |
| query heads | 32 × 128 |
| key/value heads | 2 × 128 |
| FFN | 19968, SwiGLU |
| vocab | 202048 (embedding and head padded to 202112 rows) |
| rms eps | 1e-5 |
| post-norm eps | 1e-8 |
| q_scale (learned) | 3.869999885559082 |
| rope base | 500000, NeoX rotate-half |
| sliding window | 2048 |
| global layers | every fourth — 3, 7, 11, …, 51 — **no rotary** |
| logits | `20 * tanh(x * 0.1961161345243454 / 20)` |

The tensors of a layer, and nothing else:

```
blk.N.attn_norm.weight        BF16 [6656]            centered: weight = 1 + w
blk.N.attn_qgkv.weight        NVFP4 [K=6656, 8704]   q | gate | k | v, stacked by rows
blk.N.attn_qgkv.scale         F32  [1]
blk.N.attn_output.weight      NVFP4 [K=4096, 6656]
blk.N.attn_output.scale       F32  [1]
blk.N.post_attention_norm.w   BF16 [6656]            centered
blk.N.ffn_norm.weight         BF16 [6656]            centered
blk.N.ffn_gate.weight         NVFP4 [K=6656, 19968]
blk.N.ffn_up.weight           NVFP4 [K=6656, 19968]
blk.N.ffn_down.weight         NVFP4 [K=19968, 6656]
blk.N.post_ffw_norm.weight    BF16 [6656]            centered
```

plus `token_embd`, `output` and `output_norm` once. Note the `attn_qgkv` row layout, which is the one
thing about this model that is easy to get wrong: **rows 0..4096 are q, 4096..8192 the attention gate,
8192..8448 k, 8448..8704 v**. `qd = 32*128 = 4096`, `kd = vd = 2*128 = 256`.

## The layer

`x` is the residual, FP32, one row per token.

1. `a = rmsnorm_c(x, attn_norm, eps=1e-5)` — centred, i.e. the stored BF16 weight is `w` and the factor is
   `1 + w`.
2. `qg = a @ attn_qgkv^T * scale` — 8704 rows, from the four-bit codes.
3. Split `qg` into `q`, `gate`, `k`, `v`.
4. Per head, weightless RMS norm with the epsilon **inside** the root:
   `inv = 1 / sqrt(sum(x_i^2)/128 + 1e-5)`.
   - `q_head *= inv * (q_scale / sqrt(128))` — so 0.342064…, not 3.87. **Open**: see above. The metadata
     gives 3.87 and says nothing about the head dimension; both readings predict Paris on a five-token
     prompt, so the division is a hypothesis awaiting a test with distractors in it.
   - `k_head *= inv`.
   - `v` is untouched.
5. RoPE, on window layers only: rotate-half, dim `i` paired with `i + 64`, `x_i' = x_i cos - x_{i+64} sin`,
   `x_{i+64}' = x_{i+64} cos + x_i sin`, angle `pos * 500000^(-2i/128)`. Global layers rotate nothing.
6. Attention: `scores = q @ k^T`, softmax, `@ v`. A window layer sees the last 2048 positions including
   its own; a global layer sees every position. Causal either way.
7. `attn *= sigmoid(gate)` — the gate is one value per query channel, 4096 wide, one sigmoid each.
8. `o = attn @ attn_output^T` (4096 → 6656).
9. `x += rmsnorm_c(o, post_attention_norm, eps=1e-8)` — note the different epsilon, and that the norm is
   of the sublayer's output, added to the residual (a sandwich).
10. `m = rmsnorm_c(x, ffn_norm, eps=1e-5)`.
11. `gu = m @ ffn_gate^T`, `uu = m @ ffn_up^T`, `s = silu(gu) * uu` where `silu(t) = t / (1 + exp(-t))`,
    rounded to bf16 by the engine (we keep f32 and note the difference).
12. `mlp = s @ ffn_down^T` (19968 → 6656).
13. `x += rmsnorm_c(mlp, post_ffw_norm, eps=1e-8)`.

## Outside the layers

- `x0 = rmsnorm_weightless(embed[token], eps=1e-5)` — the embedding row is normalised, with no weight.
- The head: `hraw = xn @ output^T`, `logits = cap * tanh(hraw * out_mult / cap)` with `cap = 20`.
  `xn = rmsnorm_c(x_last, output_norm, eps=1e-5)`.
- `systole` serves decode, which basalt runs as **A16**: activations stay 16-bit, the weights stay four-bit.
  The `*.input_scale` tensors belong to the prompt path's W4A4 activation quantisation and are not used by
  decode, so nothing here needs them.

## RMS norm, exactly

```
inv = 1 / sqrt(mean(v^2) + eps)     # eps inside the root
out = v * inv * w                   # w = 1 + w_bf16 for a centred norm, w = 1 for the weightless ones
```

Basalt spells the centred add as `x + y*inv*w` with an FMA and the norm's multiply separately
(`add_norm_kernel`), so a match within 1e-6 relative is the right expectation rather than bit equality.

## The reading predicts

Run over the real weights, this document predicts for `The capital of France is`:

```
top 1  ' Paris'   18.48
top 2  ' London'  15.15
top 3  ' ________' 15.06      (the padded tail of the vocabulary, which is what a 202048-of-202112
top 4  ' $\'      15.00       vocabulary with four-bit weights leaves behind)
logits rms 5.54, absmax 18.48 of a softcap at 20
```

That settles the *structure*: the qgkv row order, the weightless QK norm, the sandwich post-norms with their
smaller epsilon, the sigmoid gate, the `1 + w` centred norms, the embedding row's norm, and the softcap's
association. A wrong row order or a missing norm gives an incoherent distribution; this gives Paris.

**It does not settle the query scale, and the first version of this document claimed it did.** Five tokens
give attention almost nothing to be selective about: `q_scale` used directly as 3.87 instead of
3.87/sqrt(128) = 0.342 also predicts ` Paris`.

What does discriminate is a prompt with distractors in it — `France Paris, Japan Tokyo, Germany`, where the
model has to use the in-context pattern rather than its priors:

| reading | rank of ' Berlin' | the rest of the top 20 |
| --- | --- | --- |
| `q_scale / sqrt(128)` = 0.342064 | 0, 18.4595 | Munich, Frankfurt, Bonn, Hamburg, Cologne, Düsseldorf, München, Stuttgart, Heidelberg, Mannheim, Dresden, Leipzig, Essen, Aachen — **all German cities** |
| `q_scale` = 3.87 | 0, 18.5818 | Frankfurt, Munich, Bonn, Hamburg, `,`, Cologne, `\n`, **Paris**, Potsdam, Stuttgart, **New**, **London**, Heidelberg, **Warsaw**, **Beijing**, Düsseldorf, **Rome** |

Both put Berlin first, so the top token still does not decide it. The difference is what comes after: at 11x
the temperature the model stops using the two examples it was given and falls back on famous capitals, which
is the signature of attention too sharp to track the pattern. That is evidence for the divided reading, not
proof of it — the definitive test is a teacher-forced loss over a longer passage, which becomes cheap the
moment the GPU path runs and is the first thing to do with it.

The divided reading is what this document specifies, and it is also the conventional one: normalise, then
scale by `1/sqrt(head_dim)`, with the learned constant on top.

216.6 ms a token is not a speed claim: it is numpy on one CPU, and it exists to be an oracle.

## What is still open, and how it gets settled

These are ours to settle, by measurement against observed output rather than by reading anyone's code:

- **The sliding window's boundary.** `pos - 2048 + 1` (2048 keys including the current one) is the reading
  that makes a ring of 2048 well formed, and it is **untested until the fixture spans position 2048**: a
  fencepost error there is invisible in a five-token prompt. This is the next fixture to capture.
- **RoPE angle precision.** The angle is `pos * base**(-2i/128)`; we compute it directly in f32. A table-based
  implementation differs in the last bits of the angle and nowhere else, so a comparison should tolerate a
  little more here than elsewhere.
- **The bf16 round after the SwiGLU.** The engine we compare against rounds the gated product to bf16 before
  the down projection. We keep f32; if a later comparison disagrees by more than 1e-5 relative, that rounding
  is the first thing to test, and it is a one-line change either way.
- **Whether `output_multiplier` applies before or inside the softcap.** The metadata gives the number and the
  cap, not the association; `cap * tanh(x * mult / cap)` is the reading that leaves small logits scaled by
  `mult`, and the fixture's logit spread will confirm or refute it immediately.

## The fixture this implementation is checked against

`prototype/tools/glimmer_ref.py` runs this document in numpy over the real weights and writes
`prototype/fixtures/glimmer/{prompt.json,logits.bin,layers.json}`. It is our own reading, executed: no other
engine is involved in producing it, so it tests our implementation against the document rather than against
someone else's code. The `layers.json` per-layer residual, attention and MLP magnitudes exist so a divergence
can be localised to a layer instead of only noticed at the end.

A fixture captured from a *served* engine's logits is a separate, later thing: it is a measurement of
behaviour, useful as an external check once ours agrees with its own reading, and `ROADMAP.md`'s B3 says why it
is worth having and what it needs.
