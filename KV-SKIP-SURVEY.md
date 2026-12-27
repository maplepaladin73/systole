# KV-skip survey: what is worth porting, and what it can pay on our step

Surveyed 2026-12-26 against our own measurements, not against the papers' abstracts. Every repository
licence below was read from the repository itself (GitHub API `license.spdx_id`, i.e. its `LICENSE` file,
or the README when there is no file) on that date. Where the licence could not be established, the entry
says so and the candidate is out, whatever its numbers.

## 0. The arithmetic that decides every verdict

Our step at 262144 is 110.24 ms and at 32768 it is 85.67 ms. Both are four lanes; the windowed layers
ring 2048 positions either way and 51 of the 68 layer calls are windowed. So:

| quantity | value | where it comes from |
|---|---|---|
| the whole prize, any KV-skipping method | **24.57 ms of 110.24** (22.3 %) | 110.24 − 85.67 |
| the floor a perfect method reaches | **~85.7 ms** (the 8192 step) | decode is flat 85.66 → 85.67 from 8192 to 32768 |
| full-span attention, one layer of the 17 | **1.445 ms** | 24.57 / 17 |
| marginal cost a position, four lanes | **5.5 ns** | 1.445 ms / 262144 |
| cells one full-span layer reads, four lanes | **537 MB** (512 B a lane-position) | 262144 × 512 B × 4 |
| effective rate that implies | **~371 GB/s** | 537 MB / 1.445 ms |
| all 51 windowed layer calls, together | **~0.6 ms** | 51 × 2048 × 2 KB at the same rate |
| prefill, span-dependent part | **8.25 ms of a 20.79 ms position** | 20.79 − 12.54 |

Three consequences, and they are the spine of this document.

1. **Nothing here is a 2× idea.** The best a KV method can do is remove 24.5 ms of a 110.2 ms step, and
   every published speedup above that is a memory or batch-throughput result on a machine where the KV
   cache was the wall. On ours the wall is the 85.7 ms of weight bytes (§8.9: 253–407 GB/s of a card that
   streams at 1.79 TB/s). A KV method buys ~1.2×, and only once, because we have already taken the ring,
   the split and the span-following group count.
2. **Only the 17 full-span layer calls are in play.** 51 of 68 already read 2048 positions and cost 0.6 ms
   in total. Any method whose lever is "keep a window" is already installed in this engine.
3. **Selection is not free, and our kernel's cost is latency a position, not bytes.** 5.5 ns a position is
   the marginal walk; a contiguous 1/32 of the span is therefore ~1/32 of the time *if* the gather keeps
   streaming efficiency, which a scattered read does not. Discount every linear projection below by a
   third to a half and the table still holds.

## 1. The table

Gain is stated as ms of one 262144 four-lane decode step (of the 24.57 available) or, for prefill-only
work, ms of a 262144 prefill position (of the 8.25 available). "Applies" = does the mechanism need
something we cannot do: training, weight changes, offload hardware, or a calibration set.

| # | mechanism | licence, repository | evidence they publish | applies to us | expected gain | verdict |
|---|---|---|---|---|---|---|
| 1 | **Quest**: per-page (16 token) per-channel min/max box on the keys; a query's upper bound over the box prunes pages before the exact pass | **MIT** — `mit-han-lab/Quest` | measured kernel + end-to-end benchmarks on A100 at 128K (abstract claims up to 2.23× self-attention, 7.03× latency against FlashDecoding at batch 1) and accuracy on long-dependency tasks | **yes** — no training, no calibration, per-head int8 keys already carry the scale a box needs | **14–22 ms** (central ~18) | **build first** |
| 2 | **HorizonKV `DC-Box`**: the same exact bound, *unioned* with a per-block midpoint centroid score, so one cheap score is robust to isolated needles and the other ignores high-variance noise blocks | **MIT** — `ashhart/HKV` | no paper; repository receipts only, self-published JSON. Its own selection receipt: 92.9 % of blocks pruned, top-32 exact recall 86.0 %, output cosine 0.864 | the selection channels yes; the system (NVMe offload, constant VRAM) no — memory is not our wall | **+1–3 ms over 1**, by reaching the same recall at a smaller k | **port the union, not the product** |
| 3 | **SnapKV**: score prompt positions with the attention of a trailing observation window, pool it, keep a budget — decided once, at the end of the prompt | **Apache-2.0** — `FasterDecoding/SnapKV` | measured on 16K inputs: 3.6× decode, 8.2× memory, near-baseline accuracy on 16 datasets | yes mechanically, but the decision is never revisited over a 262144 span | **15–20 ms if the budget is generous**; 0 if recall fails | **second, behind a quality gate** — the amortised selection is attractive, the one-shot decision is the risk |
| 4 | **MInference**: per-head offline choice among A-shape / vertical-slash / block-sparse patterns, then a dynamic approximation during prefill | **MIT** — `microsoft/MInference` | NeurIPS'24 spotlight; order-of-magnitude prefill speedup claimed at 1M on A100, accuracy on RULER/InfiniteBench/needle | prefill only; the pattern search is forward passes on a calibration set, not training — we can do it, it is a new pipeline step | **2–5 ms of a 20.79 ms position** | **later, and only if prefill matters more than decode**; its shared per-head patterns also preserve §8.6's shared read, which per-position top-k would destroy |
| 5 | **DuoAttention**: classify heads as retrieval (full span) or streaming (window) with a trained per-head gate; keep full KV only for retrieval heads | **MIT** — `mit-han-lab/duo-attention` | measured: memory 2.55× (MHA) / 1.67× (GQA), decode 2.18×, with the gate lightly trained | **the gate no** (training on a frozen NVFP4 model is off the table); **the profiling yes** — forward-only attention-mass measurement asks whether any of our 17 full-span layers ever uses the span | **1.445 ms per layer reclassified**, ceiling 24.57 — but it is a model-quality gamble, not a kernel | **measure the profile, build nothing** |
| 6 | **Double Sparsity**: offline-profiled salient channels plus a runtime "label cache" (one representative per block) to pick blocks, then exact attention on those | **MIT** — `andy-yang-1/DoubleSparse` | measured: 1/16 token and 1/16 channel sparsity with "minimal" accuracy impact; 16× KV access reduction claimed | the label cache is the cheapest summary in the literature and is a natural fit; the channel profiling needs a calibration pass | **~0 alone**; as the summary layer of #1 it saves ~0.2 ms of metadata read a step | **take the label-cache idea inside #1, not the method** |
| 7 | **H2O**: keep the 20 % of positions with the largest cumulative attention score, plus the recent window | **declared MIT in the README only; no `LICENSE` file in `FMInference/H2O`** (see §4) | measured throughput vs DeepSpeed/FlexGen on their hardware; the win is a *throughput at batch* win, which is a memory win | mechanism yes; but selection is query-agnostic, so it buys fewer ms than #1 at worse recall | **8–14 ms**, and worse quality per ms than #1 | **superseded by #1** |
| 8 | **RetrievalAttention**: HNSW-style vector search over KV held in CPU memory, exact attention on the 1–3 % retrieved | **MIT** — `microsoft/RetrievalAttention` | measured: near-full accuracy accessing 1–3 % of the data, speedups at 1M with the CPU/GPU split | no — it exists to move KV off the GPU. We would pay 4 lanes × 17 layers = 68 index searches a step, on the host, against a 24.5 ms budget | **negative** | **no gain for us** |
| 9 | **StreamingLLM**: keep a few sink positions plus a sliding window | **MIT** — `mit-han-lab/streaming-llm` | measured 22.2× against sliding-window-with-recomputation; perplexity stable over millions of tokens | already installed — the 2048 ring is credited to it in `PERFORMANCE.md` §9, and our windowed layers are the model's own architecture, not a cache policy | **~0** | **already taken; nothing to port** |
| 10 | **Landmark Attention**: trained landmark tokens give random access into blocks of long context | **Apache-2.0** — `epfml/landmark-attention` | a trained-model result, evaluated as a model, not as a serving speedup | **no** — the landmarks are learned | **0** | **no gain for us** (needs training) |
| 11 | **XAttention**: block-sparse prefill with antidiagonal scoring | **licence undetermined** — `mit-han-lab/x-attention` has no top-level `LICENSE`, no licence field in `setup.py`/`pyproject.toml`, and no statement in the README; the only licence files are in vendored eval trees | ICML'25, measured prefill speedups on A100 | moot | — | **excluded on licence** |
| 12 | **SeerAttention**: a learned block-level gate predicts which blocks a query needs | **MIT** — `microsoft/SeerAttention` | measured, but only after training the gate | **no** — training | 0 | **no gain for us** (needs training) |
| 13 | **ShadowKV / InfiniGen / HorizonKV-as-system**: offload or low-rank shadow the cache to host/NVMe; dynamic KV selection to feed a starved GPU | **Apache-2.0** / **Apache-2.0** / **MIT** — `ByteDance-Seed/ShadowKV`, `snu-comparch/InfiniGen`, `ashhart/HKV` | measured, on machines where GPU KV was the constraint | **no** — we hold 9.63 GB of KV in 32.6 GB with 19.27 GB of weights; we have ~3.7 GB spare and no offload | **negative** (PCIe/NVMe latency inside a 24.5 ms budget) | **no gain for us** |
| 14 | **TidalDecode**: keep the selected position set stable across adjacent layers and steps, re-checking similarity cheaply | **Apache-2.0** — `DerrickYLJ/TidalDecode` | ICLR'25, measured decode speedups with accuracy held | yes, and it is exactly the overhead #1 introduces | **~0.5–1 ms** by itself, in the form of making #1's selection cheaper and more stable | **a component of #1, not a method** |
| 15 | **ClusterKV** | **licence undetermined** — `sjtu-zhao-lab/ClusterKV` reports no licence | semantic-space clustering for recallable compression | moot | — | **excluded on licence** |
| 16 | **Ada-KV / PyramidKV** (per-layer budget allocation) | **could not determine** — the repositories I tried (`zhaoyi-yan/Ada-KV`, `Zefan-Cai/PyramidKV`) do not resolve | budget allocation for eviction | budgets are a memory device; we already have the span table for the group count | **~0** | **no gain for us** |

## 2. What each of the plausible ones would actually do to our step

### Quest (#1): the shape of the win

Mechanism in two sentences. Every page of positions (16 tokens) carries a per-channel min and max of its
keys, so for any query a closed-form upper bound on the largest score inside a page is available without
reading the page; the kernel bounds every page, keeps the top-k pages, and runs the exact pass on those
alone.

Why it costs us almost nothing to try. Our cells are already per-head int8 with a per-head, per-part scale
(`glimmer_kv.blood`: 512 B a lane-position, 2 KV heads × (128 K + 128 V)); a box on int8 channels is 2
bytes a channel, so at 128-position pages the index for one full-span layer is 2048 pages × 128 ch × 2 B
× 2 heads = 1.05 MB a lane, 4.2 MB four lanes — **0.8 % of the 537 MB the layer reads**, about 0.011 ms
of its 1.445 ms. The score of 2048 pages against a 128-channel query is 0.5 M MACs a head a lane: it is
not a term. And our split already accepts an arbitrary position set: a group of the partial launch is a
*list* of positions rather than a contiguous range, the partial max/sum fold in `kv_attn_combine` is
unchanged, and the group count that follows the live span (§3) then follows the selected span for free.

The saving, honestly bounded. At k = 8192 of 262144 we read 1/32 of the cells: 16.8 MB a layer against
537 MB. At 5.5 ns a position that is 0.045 ms of attention, and a scattered read of 64 pages that keeps
half its streaming rate is 0.09–0.13 ms; add the 0.011 ms index pass and a top-k over 2048 scores. So
**1.30–1.36 ms saved of 1.445 per full-span layer, 22–23 ms a step in the good case**, 14–16 ms if the
gather degrades further and the four lanes' index lists stop covering each other's pages. Take **~18 ms
central: 110.24 → ~92 ms, 34.9 → ~41.5 tokens a second, 1.19×**. The absolute ceiling stays 24.57 ms and
the absolute floor stays ~85.7 ms; no amount of work on this axis reaches 1.3×.

Where it cannot help. The 51 windowed calls (0.6 ms total, already a ring), the 85.7 ms of weight reads,
and prefill as currently batched: §8.6 works by putting one group's pages in front of eight consecutive
positions so they share a read, and per-position top-k gives each of the eight a different page list. A
decode-only first build sidesteps that entirely; a prefill version needs a shared pattern (#4).

### The bound is checkable, which is worth more than it sounds

The Quest/HorizonKV bound is a *provable* upper bound on the best score in a page, so a page can be
dropped with a margin rather than a hope: after scoring the selected pages exactly, any skipped page whose
bound falls below the k-th selected score provably contains no position in the top-k. That gives us
something this engine does not otherwise have — a per-layer, per-step number recording how much of the
softmax mass the skip could have touched, which is a quality proxy we can log and regress on, in the style
of §8.5. It does **not** make the attention exact: the dropped pages still do not contribute to the
normalisation, and only 17 of 68 layer calls are affected but the trunk is looped, so an error in a core
layer is re-read by every later core pass.

## 3. HorizonKV's Dual-Channel Exact Box Bound, as the repository defines it

For the agent reading that repo: it is two scoring channels over cold blocks of **B = 16** tokens, stored
as one exact box `[floor(min), ceil(max)]` per channel per block, on post-RoPE int8 keys, with the block
scale `s_b`.

- **Channel A, exact upper bound:** `UB(q,b) = s_b ( max(q,0)·b_max + min(q,0)·b_min ) ≥ max_{i∈b} ⟨q, k̂_i⟩`.
  Split by the sign of the query, so per-channel extremes can only over-estimate. This is Quest's bound
  under another name; the repository's "Zero-Underestimation Theorem" receipt (0 violations in 262,144
  real query-block pairs) checks the arithmetic of a bound that cannot fail, so treat it as a sanity check
  and not as evidence of selection quality.
- **Channel B, box midpoint centroid:** `s_b ⟨q, (b_min + b_max)/2⟩`, computable from the same two bytes a
  channel, so it is free in storage. It exists because Channel A is maximised by blocks containing a single
  extreme channel value — isolated needles — and so over-ranks high-variance noise blocks; the midpoint
  ranks blocks by average alignment and recovers multi-token passages.
- **Selection:** the union of the two channels' candidates, then exact top-K, then an expansion of each hit
  by `[-1..+4]` contiguous spans across block boundaries.

The reported selection quality is the number to carry away: at 92.9 % of blocks pruned, top-32 exact recall
is **86.0 %** and attention-output cosine **0.864**. The mechanism is sound and cheap; "exact" describes the
bound, not the attention. No arXiv paper for HorizonKV exists (arXiv query returns nothing), and the whole
evidence base is JSON receipts in the repository, so it is a design to read, not a result to cite.

## 4. Licences ruled out, and licences I could not establish

Read from each repository on 2026-12-26.

- **MIT, portable:** `mit-han-lab/Quest`, `andy-yang-1/DoubleSparse`, `mit-han-lab/streaming-llm`,
  `microsoft/MInference`, `mit-han-lab/duo-attention`, `microsoft/RetrievalAttention`,
  `microsoft/SeerAttention` (MIT, but needs training), `ashhart/HKV` (MIT), `DerrickYLJ/TidalDecode`.
- **Apache-2.0, portable:** `FasterDecoding/SnapKV`, `ByteDance-Seed/ShadowKV`, `snu-comparch/InfiniGen`,
  `epfml/landmark-attention` (note: lowercase organisation, and I had it as MIT from memory — the file says
  Apache-2.0).
- **Declared but not verifiable at file level:** `FMInference/H2O` — MIT badge in the README, no
  `LICENSE`/`LICENSE.md`/`LICENSE.txt` in the repository (all 404). Usable if we accept the README as the
  grant, but it is the one entry here whose licence is a claim rather than a file, and it is a reason not to
  make H2O the thing we build.
- **Undetermined, therefore excluded:** `mit-han-lab/x-attention` (no top-level licence file, no licence
  field in `setup.py` or `pyproject.toml`, no README statement; the only licence files belong to vendored
  eval trees), `sjtu-zhao-lab/ClusterKV` (no licence reported). `zhaoyi-yan/Ada-KV` and
  `Zefan-Cai/PyramidKV` did not resolve at those names, so I did not read a licence for either.
- **A name collision worth recording:** a search for ClusterKV returns an unrelated `AGPL-3.0` repository
  of the same name. Anything found by name has to be checked by repository, not by paper title — and Atlas
  remains AGPL and unread.

## 5. What we should build first, and why

**Build a query-aware top-k over the keys of the 17 full-span layers only, with HorizonKV's two-channel
selection, and nothing else.** Concretely: a per-page box (min and max a channel, on int8 keys, 128-position
pages) written as a side band in `kv_put`, a selection kernel that bounds pages and tops out at k, and the
existing partial/combine pair taking a page list instead of a contiguous range. Windowed layers, the group
table, the fold and the rest of the forward are untouched.

Why this one and not the others:

- It is where 100 % of the prize is. 24.57 of the 24.57 available ms are in those 17 calls, at 1.445 ms
  each; every other candidate either aims at the windowed calls (0.6 ms), at prefill (a real but different
  8.25 ms), or at memory we do not lack.
- Its cost is inside the noise before it is inside the budget: 0.8 % extra read for the index, ~0.2 ms of
  metadata read a step, and a scoring pass that is 0.5 M MACs a head a lane.
- It needs no training and no calibration set. That is the discriminator against DuoAttention's gate (#5),
  Landmark (#10), SeerAttention (#12), and against Double Sparsity's channel profiling (#6) — the last is
  possible on a frozen model with forward passes, but it is a pipeline we would have to build and keep.
- It fits machinery we already have and already trust: the split accepts a position list, and the span
  table already sizes the launch from the live span, so the selected span sizes it too.
- The bound gives us a *measurable* quality signal (the mass a skip could reach) rather than an assertion,
  which is the only kind of evidence that has survived this project's own audits (§8.5).

Do it in this order, and stop if a gate fails:

1. Profile, do not build (#5's cheap half): measure the attention mass our 17 full-span layers place beyond
   8192 and beyond 32768. If a layer's mass past 32K is negligible, shrinking its cap is a bigger and
   simpler win than any kernel, and it tells us what k the model itself needs.
2. Build selection at k = 16384 first, not 8192. It costs 6 % of the span and removes the gather question:
   the read is then large enough to stay streaming, and the first measurement is a clean "does the
   mechanism hold" rather than "is the gather efficient".
3. Ship behind a flag with a **long-context quality harness we do not yet have**. This is the real gap: the
   parity tests cannot judge this, because a correct skip differs from full attention by construction. A
   needle/recall harness at 262144 on our own model, plus the per-layer mass-margin log, is the evidence
   that would justify a default. Until it exists, a top-k that passes parity is a top-k with no evidence.
4. Prefill second (#4), and only as shared per-head patterns, so §8.6's shared read survives.

**What we should not build:** anything whose lever is memory (ShadowKV, InfiniGen, RetrievalAttention,
HorizonKV's NVMe system, H2O's eviction, Ada-KV/PyramidKV budgets) — we have 3.7 GB spare and a wall made
of milliseconds; anything that needs training or a learned gate (DuoAttention, SeerAttention, Landmark,
NSA-style trained sparsity); anything blocked on licence (XAttention, ClusterKV, Ada-KV, PyramidKV); and
StreamingLLM, because it is already in the engine.

**What would change these verdicts:** if a long-context harness shows our layers use the far span, #1's
14–22 ms stands and nothing else competes. If they do not, the cap shrink in step 1 is larger, simpler and
exact-in-distribution, and #1 drops to a second-order optimisation of a problem that stopped existing.
Either way the weight-read wall in §8.9 stays the one that decides whether a step is 110 ms or 60.
