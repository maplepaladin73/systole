# Porting brief: HorizonKV (HKV) → this engine

Source read at `/tmp/hkv`, commit `29b30469a6405ccbc18466fe9efe968bd89a033c` (2026-12-26),
licence **MIT, Copyright (c) 2026 Ash Hart**. Files read: `README.md`, `LICENSE`,
`horizonkv/{attach,gqa_cache,mla}.py`, `palimpsest/mlx_x0/l4_archive.py`,
`palimpsest/operators/{fold,graft,rank_reduce,sharpened}.py`, `palimpsest/compiler/allocate.py`,
`horizonkv/sitehook/sitecustomize.py`, and every JSON in `reports/`.

Nothing here was copied. Ideas may be adopted and credited per MIT; the code is MLX/Metal and does
not run on our stack.

Our targets, as measured, are the yardstick for every verdict below: **110.2 ms** for one decode
step at 262144 × four lanes; **85.7 ms** of that is context-independent (weights, 18.0 GB of NVFP4
at 1.03 TB/s); **~24 ms** is attention, of which **20.7 ms is the 17 global layers** (17 × 1.218 ms
measured, `PERFORMANCE.md` §2) and 1.6 ms the 51 windowed ones; batched prefill
**20.8 ms/position**. Geometry: 32 Q heads, 2 KV heads, head dim 128, int8 K/V cells = 520 B per
position per layer; a per-dim box index would be 516 B per 16 positions = **1/16 of the KV bytes**.

## Verdict table

| # | Mechanism | Verdict | Why, for our shapes and our measured wall | MIT provenance |
|---|---|---|---|---|
| 1 | **DC-Box top-K block skip**, as shipped (`box_top_blocks=48`, half by upper bound, half by midpoint; `[-1..+4]` expansion) | **Not applicable** | Selects blocks by *rank*, never by threshold; no code path compares a bound against a softmax budget. Their own receipt records 92.88 % of blocks pruned while keeping **35.2 % of softmax mass** and output cosine 0.8637 — a renormalised subset softmax, not our attention. We cannot spend accuracy: four lanes of exact full-span attention is the product. | MIT, (c) 2026 Ash Hart — `palimpsest/mlx_x0/l4_archive.py` `_select_candidate_blocks_disk`; `horizonkv/mla.py` `_select_candidate_blocks_disk` |
| 2 | **DC-Box bound as a provable skip** (our variant: drop block *b* when `UB(q,b) < m − τ`) | **Port later — low ceiling, and probably zero yield** | The bound is valid but loose: `UB − max_{t∈b} q·k_t ≈ ½ Σ_i abs(q_i)·(bmax_i − bmin_i)`, i.e. ~51 × the within-block per-dim range at head dim 128. My CPU probe (zero-mean unit-variance keys, D=128, B=16, 4096 blocks) gives gaps of 7 / 21 / 47 / 81 logits for within-block spreads 0.05 / 0.15 / 0.35 / 0.70, and only **55 / 13 / 0 / 0 %** of blocks become skippable at a `m − 30` threshold; identical keys within a block give gap 0 and 72 %. Real post-RoPE keys at 262144 are not near-identical across 16 positions, so the threshold almost never fires. Even if it did, the ceiling is arithmetic: the index scan is 1/16 of the K bytes and 1/8 of the score MACs, so cost ≈ (1/8 + x)·attention — 1.17× / 1.13× / 1.08× on the step for x = 0.10 / 0.25 / 0.50 surviving blocks, against an absolute 1.29× if attention were free. | MIT, (c) 2026 Ash Hart — bound construction in `_write_blocks_disk` (outward `floor`/`ceil` int8 per-dim min-max, one fp16 block scale) |
| 3 | **Midpoint centroid channel** ("Channel B") | **Not applicable** | A ranking heuristic with no guarantee, used because rank is all a loose bound can support. The code claims "+20 pts top-32 recall"; `reports/phase9_groundbreaking_receipt.json` holds one combined DC-Box row and **no UB-only ablation**, so the claim is unevidenced by any receipt. | MIT, (c) 2026 Ash Hart — `l4_archive.py` `_select_candidate_blocks_disk`, channel B |
| 4 | **NVMe cold spill + page-cache bypass** (`F_NOCACHE`, "0.000 MiB host RAM") | **Not applicable** | Memory is not our wall: KV is 9.63 GB of 32.6 GB and the step is time-bound. Also, on our platform the mechanism is absent: `F_NOCACHE` is Darwin-only, and on Linux `fcntl.fcntl(fd, 48, 1)` raises and is swallowed by `except Exception: pass` in `l4_archive.py`, `mla.py` and `qwen4_hkv.py`, so the MLX path silently keeps the page cache. Only `horizonkv/torch_mla.py` calls `posix_fadvise`, and the README itself says that backend is CPU-parity-verified and "not yet wall-clock benchmarked on an NVIDIA GPU". | MIT, (c) 2026 Ash Hart — `palimpsest/mlx_x0/l4_archive.py` `_enable_nocache`; `horizonkv/torch_mla.py` `_fadvise_dontneed` |
| 5 | **Layerwise flash prefill** (`prefill_layerwise_l4`, `prefill_mla_layerwise_l4`) | **Not applicable** | Buys *transient memory* (1/L of a layer buffer), not time. Our prefill is 20.8 ms/position against an 18.34 ms resident-loop floor — 89 % weights — and we already stream layer by layer. Their 8/8 recall at 262144 is delivered by exactly this path, which is the tell: the O(1) streaming path alone scores **0/8** at the same length in `reports/phase8_qwen3_30b_moe_receipt.json`. | MIT, (c) 2026 Ash Hart — `horizonkv/mla.py` `prefill_mla_layerwise_l4`; `palimpsest/mlx_x0/engine.py` |
| 6 | **Persistent cold sessions** (`save_session` / `load_session`: `meta.json` + packed block files) | **Port later — cheap and uncontroversial** | No effect on the measured step, which is why it is not "now". But our KV is already flat int8 per lane, so dump-and-reload is small work and removes a multi-minute 262144 prefill on restart or model swap. Their receipts: 17.0 ms open / 556 ms TTFT at 1M against 31 m 45 s of re-prefill. | MIT, (c) 2026 Ash Hart — `horizonkv/mla.py` `save_mla_session`/`load_mla_session`; `horizonkv/attach.py` `save_session`/`load_session` |
| 7 | **Fused int8 flash-decode** (single-dispatch Metal, online softmax over int8 cells) | **Not applicable** | Metal only (`palimpsest/mlx_x0/flash_decode.py`). We already hold int8 cells and have a split-K attention path with a measured group sweep. | MIT, (c) 2026 Ash Hart — `palimpsest/mlx_x0/flash_decode.py` |
| 8 | **MLA absorbed-space scoring** (`q_nope @ W_UK` absorbed, exact) | **Not applicable** | We are GQA, 32Q/2KV/128, with no `kv_b_proj` to absorb, and our K/V are already int8 cells. Nothing to gain. | MIT, (c) 2026 Ash Hart — `horizonkv/mla.py` `mla_absorbed_attention` |
| 9 | **Attention tomography / per-(layer, KV group) slot allocation** | **Not applicable** | It distributes an *eviction* budget we do not have, by hand-set weights (`ret_weight`, `err_floor`, `err_cap`), with no evaluation of the allocation. Its defaults also do not run: `reports/head_profiles.json` and `reports/fits_localsink.json` are absent from the repo, so `compile_slot_allocation()` raises and `compile_kv_group_allocation()` silently drops the fit term. | MIT, (c) 2026 Ash Hart — `palimpsest/compiler/allocate.py` |
| 10 | **Sharpened read** (per-head `eta` sharpening + learned mass gate `mu_t`) | **Not applicable now; the prerequisite if we ever prune** | This is the trained antidote to exactly the distortion the DC-Box skip creates — subset-softmax leak plus renormalisation. Worth knowing it exists; it also confirms the skip is lossy by construction. Needs teacher-labelled attention and a fit, which we have no pass for. | MIT, (c) 2026 Ash Hart — `palimpsest/operators/sharpened.py` `SharpenedRead` |
| 11 | **Trained depth fold** (shared blocks + per-depth LoRA) | **Not applicable** | We already ship a trained looped trunk; this is the research path to one. The module docstring reports the naive fold failing (transfer 1.59, worse than a zero-predictor) and `reports/` holds no fold receipt at all. | MIT, (c) 2026 Ash Hart — `palimpsest/operators/fold.py` `FoldConfig`/`FoldedLoRA` |
| 12 | **Gated graft** (blueprint §3.6: `y = (1−g)·y_teacher + g·y_new`, `g=0` bitwise teacher) | **Not applicable** | Training-time superposition, batch 1, one `GatedDeltaFitter` per layer. Elegant idea, wrong problem: our depth is already paid for. | MIT, (c) 2026 Ash Hart — `palimpsest/operators/graft.py` `GraftedAttention` |
| 13 | **Per-head rank reduction** | **Not applicable** | A weights change needing calibration and a projection rewrite, with no receipt anywhere in `reports/`. It would touch the weight read, which is our wall — but as a retrain, not a port. | MIT, (c) 2026 Ash Hart — `palimpsest/operators/rank_reduce.py` `HeadRankAnalyzer` |
| 14 | **`hkv wrap` / `sitecustomize` loader hijack** | **Not applicable** | MLX-only. Recorded as a caveat, not a candidate: with `HKV_BOLT_ON=1` it monkey-patches `mlx_lm.load` and `exec`s the first `sitecustomize.py` on `sys.path`. Do not put this on a path of ours. | MIT, (c) 2026 Ash Hart — `horizonkv/sitehook/sitecustomize.py` |

## The exactness question, answered

The construction is **an exact bound on the wrong quantity**. `UB(q,b) = b_scale·(max(q,0)·bmax + min(q,0)·bmin)`
is a valid upper bound on `max_{t∈b} q·k_t` over the *quantised* keys — the right domain, since the
index and the data share the int8 dequant, so the index adds no error of its own. Two caveats even
so: `_select_candidate_blocks_disk` casts `q` to bf16 before bounding, and `bscale` is rounded to
fp16 before `floor`/`ceil` with the result clipped to ±127, so the outward rounding can tighten by
one step on the extreme dimension. The bf16 query cast alone means "zero underestimation" cannot be
a theorem about the fp32 attention.

The skip is **approximate, always**. Dropping block *b* changes the softmax unless every term in
*b* is negligible, so a lossless skip needs a *threshold against the running maximum*,
`UB(q,b) < m − τ` with τ ≥ ln(n/ε). HKV has no such test: `k_ub = top_blocks_per_q // 2`,
`k_mid = top_blocks_per_q − k_ub`, then `argpartition` for the top-k. That is rank, and rank
certifies nothing. Their receipt corroborates the approximation from the other side: 92.88 % of
blocks skipped, 3.4 % of bytes read, **35.2 % of softmax mass captured**, output cosine 0.8637,
top-32 exact recall 86.04 %. "Zero upper-bound violations across 262,144 pairs" is not evidence of
tightness — a bound that is loose by 50 logits never violates, and it was measured on one layer of
one model with 64 queries.

What it assumes about the attention: one softmax over a causal span, with the per-head scale folded
into the query (the GQA path does this; the MLA path bounds the *unscaled* dot, which is safe only
because it ranks and never thresholds — a threshold port must carry the scale on both sides); keys
quantised per token with an fp16 scale; boxes built from the dequantised values by outward rounding.
All of that holds for our attention too. The geometry does not: at head dim 128 the bound sits ~51×
the within-block per-dim range above the true block max, and the softmax only needs to resolve a few
logits. **On our numbers this does not save us time.**

## What the repo cannot help with

Nothing in HKV touches the 85.7 ms that dominates our step. It is the weight read, and HKV assumes a
memory-bound decode where the eviction policy is the lever. Their headline decode speedups
(Qwen3-30B: 11.5 → 58.6 tok/s at 262144) are bought by attending ~2 K tokens instead of 262 K, with
the retrieved cold set refreshed only every 16 decode tokens (`refresh_interval`), and they carry the
accuracy to match: +7.0 % and +6.4 % teacher-relative PPL at 2304 and 8192 tokens in
`reports/phase8_qwen3_30b_moe_receipt.json`. That is a different bargain from the one this engine
has made.

## If anything is ported

- **#6 (session persistence)** — small, reversible, no accuracy cost. The only thing here I would
  schedule.
- **#2 (thresholded bound)** — a CPU spike of a few hours, worth it only to put a number on "too
  loose at D=128". Honest expectation: 0 % skippable, no change to the step.
- **#10 (mass gate)** — keep the note if a pruning path is ever opened: a subset softmax needs a
  learned mass gate, and HKV says so with its own 35.2 %-mass receipt.
