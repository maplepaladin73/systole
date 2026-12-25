# Muse Glimmer 1.5 30B — the forward pass, as the pack and basalt's source define it

Everything here was read out of `Amuse-Glummer-30B-v1-NVFP4.basalt`'s own `meta` and out of basalt's
source at `/home/robert/repos/basalt/src/models/museglimmer/` — `session_forward.cpp`, `kernels/attn.cu`,
`kernels/glue.cu`, `model.hpp`, `../kernels/cuda/dense_ops_rows.cuh`. It is not a guess and not taken from
a paper: it is what the engine that produces the numbers we have to match actually computes.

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
   - `q_head *= inv * (q_scale / sqrt(128))` — so 0.342064…, not 3.87.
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

## What still has to be decided by measurement

- The sliding window's exact boundary: basalt uses `lo = pos - window + 1`, so position `pos` keeps 2048
  keys counting itself. Confirm against a reference before trusting it.
- RoPE table rounding: basalt multiplies a coarse table (by `pos >> 8`) with a fine one (by `pos & 255`)
  rather than computing `cos(pos * freq)` directly. We compute the angle directly; that differs in the
  last bits of the angle and nowhere else.
- `silu` to bf16 between the SwiGLU and the down projection: we keep f32. If a later comparison disagrees
  by more than 1e-5 relative, this is the first place to look.
