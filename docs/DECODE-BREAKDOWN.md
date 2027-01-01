# DECODE-BREAKDOWN — where a speculative decode cycle goes (2026-12-31)

D0 of `docs/DECODE-200.md`. One GPU window, single lane, sequential requests, prod flag set
(`deploy/env.production`) plus `BLOOD_PREFILL_TIMING=on BLOOD_HOST_TIMING=1`; main @ `4968a08`
(includes #103, #104). The production seat was stopped for the window and restored after
(`/health` `lanes_free:4`). Probe: `prototype/tools/decode_probe.py` (drives one case at a time
and delimits the server-log lines each request emits).

Read the numbers as ±5%: the timing flags add a sync pair around every timed region (the `sync=`
field in `prefill-timing` is that instrumentation, not model cost), and served tok/s with the
flags matched the live baseline within a few percent (57.2 / 46.9 / 61.0 this window vs
56.1 / 48.3 / 53.5 live on the same prompt class). Single-lane only — no 4-lane interleaving;
re-measure with concurrent spec lanes before trusting the absolute verify cost.

Prompt classes: **periodic** = the bench's "The quick brown fox…" filler; **natural** = a
two-sentence prose paragraph, answer "Reply with exactly: OK". Acceptance is content-dependent:
the "natural" cases here have repetitive answers and sit at 3.0-3.8 accepted/verify, the
n-gram's good case, not general prose (1.1-2.4 on the live baseline).

## 1. One-line answer

A speculative decode cycle is **verify chunk 31-33 ms + plain step 16.8-17.9 ms + host
draft/accept 2-3 ms ≈ 50-53 ms**, emitting 1 + acceptance tokens. The verify chunk is 74%
weight GEMM (24.0 ms), and the plain step after it is a **second weight pass per cycle** (it
also emits the correction token and produces the next draft's logits — folding it is
break-even at low acceptance and a structural enabler for DFlash-2, §4). Host-side logits
work is 2-3 ms — it is not the problem.

## 2. Cases measured

`verifies` / `accepted` / `steps` are the lane's retirement counters (`spec_line`,
`prefill-timing`). `verify chunk` is the median of the per-chunk host lines at `w=16`; `step` is
`step_ns/step_n`. `steps (skipped)` counts the plain decode steps and the `skipped` counter.

| case | prompt tok | gen | verifies | accepted / verify | steps (skipped) | verify chunk | plain step | served tok/s |
|---|---|---|---|---|---|---|---|---|
| eager_1k | 1072 | 64 | — | — | 64 (0) | — | 17.28 ms | 50.7 |
| spec_458 | 568 | 64 | 22 | 1.91 | 22 (1) | 31.36 ms | 16.77 ms | 57.2 |
| spec_2158 | 2079 | 64 | 25 | 1.52 | 33 (3) | 32.37 ms | 17.64 ms | 46.9 |
| spec_16k | 14725 | 32 | 10 | 2.20 | 10 (8) | 32.67 ms | 17.74 ms | 61.0 |
| eager_16k | 14725 | 16 | — | — | 16 (7) | — | 17.86 ms | 52.8 |
| spec_natural_1k | 902 | 64 | 13 | 3.77 | 15 (0) | 31.14 ms | 17.21 ms | 91.4 |
| spec_natural_2158 | 1720 | 32 | 8 | 3.00 | 8 (1) | 32.07 ms | 17.46 ms | 78.3 |

Eager throughput in this window (50.7 @1k, 52.8 @16k) matches the live baseline (50.5 / 48.5):
the instrumentation is not moving the served number much. The verify chunk is nearly
context-independent (31.4 → 32.7 ms from 568 to 14725 tokens; the growth is attention, §3).

## 3. The verify chunk, phase by phase

GPU phase times from the `prefill-timing` line. The 14725-token column is exact
(`spec_16k` minus the `eager_16k` prompt-only run, same prompt, ÷ 10 verifies). The 568 column
subtracts a prompt-only baseline inferred from `eager_1k` (prompt gemm/attn/elem scale with
rows; 1072→568 rows), so it is marked ≈.

| phase | 568 ctx (≈) | 14725 ctx | launches / verify | what it is |
|---|---|---|---|---|
| gemm | 24.2 ms | **24.00 ms** | 260 (5/layer) | the weight pass of the chunk-64 kernel set at rows=16 |
| elem | 3.25 ms | 3.28 ms | 366 (7/layer) | norms, qk/rope, gate, add, silu, copies, mixing |
| attn | 1.34 ms | 2.70 ms | 52 (1/layer) | one batched launch per layer; the 13 global layers grow with ctx |
| head | 2.03 ms | 2.01 ms | 1 launch + 16× (copy, softcap, D2H) | `head_all` over all 16 rows |
| kv | 0.36 ms | 0.42 ms | 52 (1/layer) | ring snapshot + batched put |
| **sum** | **31.2 ms** | **32.4 ms** | — | matches the host chunk line (31.1-32.9 ms) to ~1% |

Contrast the plain step: **17.3-17.9 ms takes the whole step** (its weight pass, attention,
norms and head inside one timed region). So the verify chunk is 1.8× an eager step:

- GEMM: 24.0 ms at 16 rows vs the step's whole 17.3-17.9 ms → **+6.7 ms**.
- separate chunk-path kernels: elem 3.3 + attn 1.3-2.7 + head 2.0 + kv 0.4 → **+7.4 ms**
  (the step does the same per-layer work inside its fused region).

Host side of a verify (per-chunk `host chunk` line): enqueue `stages` **3.7 ms** (gemm 0.79,
elem 0.50, head 2.02 — the head's 16 synchronous row downloads), whole chunk host wall 31.1-32.9
ms; the rest is the GPU work above draining. Between cycles the host spends ~2-3 ms on
`spec_draft`/`spec_accept`/row copies and step scheduling, not 28 ms.

One more data point: an **8-row tail chunk** (the prompt tail in `spec_2158`, `other=63.1 ms/3`)
costs ≈21 ms per chunk — rows 8→16 only adds ≈11 ms on top of a ~17 ms weight-pass floor. Verify
cost is dominated by the per-weight-pass fixed cost, not by row count.

## 4. Cycle arithmetic and the 200 budget

`tok/s ≈ 1000 × (a + 1) / (verify + step + host)`, where `a` = the lane's `acceptance`
(`spec_toks/spec_runs`: tokens the verify chunk itself emits, including the always-accepted
`draft[0]` = argmax of the stored logits) and the `+1` is the correction token the following
plain step emits (argmax of the verify's last row):

| case | modeled cycle | modeled tok/s | served |
|---|---|---|---|
| spec_458 | 31.36 + 16.77 + 2.5 = 50.6 ms | 57.5 | 57.2 |
| spec_16k | 32.67 + 17.74 + 2.2 = 52.6 ms | 60.8 | 61.0 |
| spec_natural_1k | 31.14 + 17.21 + 2.5 = 50.9 ms | 93.8 | 91.4 |

The old "47.6 ms verify-step" anchor is verify 31.3 + step 16.8. It is 2.7-2.8× a plain token
budget at 200 tok/s (5.0 ms/token). With the current loop 200 tok/s needs **≈10 tokens per
cycle** (a ≈ 9 on a W=16 block) — no drafter does that.

### What the plain step buys, and what folding it costs

The step is not dead weight: it (i) emits the correction token and (ii) runs that token through
the target for the logits the next draft starts from. Folding the correction into row 0 of the
next verify ("block = [correction, drafts…]", the standard chain-speculation layout) removes the
second weight pass, but the verify then emits `1 + m'` tokens (the folded correction, accepted by
construction, plus n-gram matches anchored one token earlier) instead of `a + 1 = 2 + m` over
verify+step, where `m = a − 1` is today's n-gram match count. Break-even with `m' ≈ m`:

`(1 + m) / (verify + host) = (2 + m) / (verify + step + host)` → `m ≈ (verify + host)/step − 1
≈ 0.95`.

- Low-match periodic cases (m = 0.5-1.2): folded is neutral (±5%) — m=0.91 → 56 vs 57 tok/s
  @568; m=1.20 → 62 vs 61 @16k.
- High-match outputs (m = 2.8, natural_1k): folded 3.77 tokens / 33.6 ms → 112 vs 91 tok/s
  (+22%) — provided `m'` holds (the n-gram drafter loses one anchor token in the folded
  layout; measure it).
- Weight passes per window halve (2 → 1). The fold is the structural change that lets a model
  drafter (DFlash-2) replace the target step, not a standalone 2× for the n-gram drafter.

### Budget for 200 tok/s

| tokens per window | window ceiling for 200 tok/s |
|---|---|
| 4 | 20.0 ms |
| 5 | 25.0 ms |
| 6 | 30.0 ms |
| 6.8 | 34.0 ms |

- Current structure (tokens/cycle = a+1, window ≈50 ms): need 10 tokens/cycle — out of reach.
- Block structure (tokens/window = 1+m'): 5 tokens / 25 ms needs m' ≈ 4 (DFlash-2-class
  acceptance; today's n-gram m = 0.5-1.2, repetitive-answer 2.8). DFlash-2-class 5.75
  tok/window (basalt, SPEC-DRAFT-STUDY §3) at 25 ms verify → 230 tok/s; at today's 33.4 ms
  verify+host → 172 tok/s.
- So the concrete envelope is **window ≤ 25 ms and ≥ 5 tokens per window**: a drafter at
  acceptance ≈ 4 (D2 DFlash-2) plus a verify that is cheaper than today's eager step (25 vs
  31-33 ms; basalt already does 15.4 ms on this pack). Today: 50-53 ms window, 2.9-3.2 tokens.

### What the numbers say about the DECODE-200 §3 hypotheses

- **Host per-row logits pick/accept** (16 × 202048 floats): 2-3 ms/cycle, not the missing
  28 ms. The D2H is inside the head's 2.0 ms. GPU argmax (D1a) is worth ~2 ms here, not a
  launch-2x lever — keep it for cleanliness/overlap, rank it below the kernel work.
- **Padding W=16 into the 64-row chunk shape**: gemm 24.0 ms vs a whole eager step at
  17.3-17.9 ms is real (+6.7 ms) but is one of several items, not the whole gap. A 16-row tile
  / tuned p64 kernel is a candidate (D1d); the 8-row tail-chunk datum shows the fixed
  weight-pass floor is ~17 ms, so ≤18 ms of GEMM looks reachable in principle.
- **Ring snapshot/restore**: kv is 0.4 ms/verify — not a lever.
- **16-row attention not batched**: it is batched (52 launches = 1/layer/verify); 1.3-2.7 ms.
- **Head not batched**: 2.0 ms is 16 iterations of copy_flat64 + res_softcap + download_at
  (`glimmer_prefill64.blood` head_all path). One 16-row cap kernel + one D2H would cut ~1-1.3 ms.
- **Per-token host gap in eager**: served ≈19.7 ms vs step 17.3 ms → 2.4 ms/token outside the
  step (token build, head download, sampling). Only matters if the plain step stays.

## 5. Ms to kill (ranked)

| # | lever | cost today | candidate | expected | gate |
|---|---|---|---|---|---|
| 1 | plain step after every verify | 16.8-17.9 ms/cycle; emits the correction token and the next draft's logits | fold the correction into row 0 of the next verify (one pass; tokens/window = 1+m'); or DFlash-2 block proposal from the verify's hidden states (draft forward, no target step) | folded n-gram: neutral at m≈0.95, +22% at m=2.8; DFlash-class 5.75/window at 25 ms verify → 230 | measure m' in the folded layout; greedy lossless (g1), zz parity, served A/B |
| 2 | verify GEMM | 24.0 ms vs 17.3-17.9 whole step | 16-row tile / tuned p64 at rows=16 / sm_120 gemm study (D1d) | 4-6 ms | token-identical, verify-time A/B |
| 3 | verify head | 2.0 ms | one 16-row cap + one D2H instead of 16× (copy, cap, download) | 1.0-1.3 ms | parity on logits rows, D2H bytes |
| 4 | verify elem | 3.3 ms | fuse/overlap the 7-per-layer elem launches | 1.5-2.0 ms | token-identical |
| 5 | verify attn @16k | 2.7 ms (1.3 @1k) | global-layer 16-row attention path | ~1 ms (measure) | parity |
| 6 | host per cycle + eager per-token gap | 2-3 ms / 2.4 ms | argmax-on-GPU / step-fuse (`vibe/step-opt`, D1a), cheaper row copies | 1-2 ms | parity |

Items 2-6 at their expected values put the verify chunk at ~24-26 ms and host ~1-2 ms; with
DFlash-2-class acceptance (5.75/window) that is 220-230 tok/s, i.e. the 200 envelope is reached
with margin on the drafter side even if the verify only reaches ~27 ms.

## 6. Next

- **Fold prototype (n-gram, as the DFlash-2 window's shape)**: after a verify, start the next
  block at the correction token instead of running a plain step. Small change, one weight pass
  per window; measure m' (n-gram match rate anchored one token earlier) — neutral at low m, a
  gain at high m for the n-gram, and the prerequisite for D2's block proposal. Greedy gates
  (g1) first, then served A/B. Standard chain speculation: tokens = [correction, draft…]
  (Leviathan arXiv:2211.17192; Chen arXiv:2302.01318).
- **D1d study**: why the 16-row GEMM costs 24.0 ms vs the step's ~17 ms; 8-row→16-row slope
  (21→32.5 ms) says fixed pass cost dominates.
- **D2**: rebase `vibe/r2-draft` (DFlash-2 scaffold, closed as D2 prep) on current main; the
  acceptance lever from 1.5-3.8 to ~5.75 tokens/window.
- ~~Next window: re-run `decode_probe.py` with 4 concurrent spec lanes, plus a W=4/8/16 sweep~~
  — done 2026-12-31 10:56 EST; see §8 (W=8 wins single-lane; 4-lane speculation loses to eager
  until acceptance exceeds ~5).
- Prompt cache: every case printed `prefix pool: captured N tokens`; hit behaviour and the
  spec × pool interaction are D4, not measured here.

## 7. Provenance

Measurements produced in this window on main @ `4968a08`; instrumentation is
`glimmer_timing.blood` (s29 host timing, s34 spec counters) and the per-chunk host line in
`glimmer_prefill64.blood`. Anchors compared: `docs/DECODE-200.md` §3 and
`docs/SPEC-DRAFT-STUDY.md` §3 (basalt 5.75 tok/window, 15.4 ms window). DFlash / DFlash-2 —
arXiv:2602.06036 and the in-pack assistant (see `docs/CREDITS.md`); correction-token folding is
the standard chain-speculation structure (Leviathan et al. 2023; Chen et al. 2023). This doc
claims no new external technique; the numbers are ours (run log kept in the dev notes).

## 8. Follow-up window 2026-12-31 10:56 EST: verify width W=8 vs W=16

Same code (main), prod flags plus the timing flags; two dev-server starts in one window (seat
stopped, restored 10:57:33, health `lanes_free:4`). New probe `spec_sweep.py` (dev scripts,
not in the repo): five sequential cases (prompt 568 / 2079 / 13250 filler, 902 natural), then
4 concurrent eager lanes and 4 concurrent spec lanes at prompt 1073, gen 64 each.

| case | W=8 decode tok/s | W=16 decode tok/s | acceptance W=8 / W=16 |
|---|---|---|---|
| eager_1k | 50.6 | 50.7 | — |
| spec_458 | **72.0** | 57.1 | 1.91 / 1.91 |
| spec_2158 | **57.1** | 46.8 | 1.52 / 1.52 |
| spec_natural_1k | **93.6** | 91.4 | 2.88 / 3.77 |
| spec_16k (prompt 13250) | **57.7** | 47.7 | 1.50 / 1.50 |

Decode tok/s is the server's per-lane figure (`out_len / decode_ns`; prompt prefill excluded).
Client wall including prefill is longer (spec_458 1.06 s at W=8 vs 1.29 s at W=16). One
sample per cell; differences of 21-26% are far outside the observed ±5% instrumentation noise.

**Mechanism.** `vw <= PREFILL_K (8)` routes the verify to the 8-position `forward_prefill`
path (`gemm_nvfp4_tma`, 8-row tile) at **21.5 ms/verify** (spec_458 lane `other=473.3ms/22`);
`vw > 8` routes it to the chunk-64 `gemm_nvfp4_p64` set at **~31.4 ms** (D0 §3). The step is
16.8 ms in both. Acceptance is identical on the periodic prompts because the n-gram accepted
prefix is mostly ≤ 8; on the natural case W=16 accepts 0.9 more tokens per verify but the
31.4 ms verify eats the gain. Net: **W=8 wins 21-26% on periodic prompts and ties/wins on
natural** — a config change on the stock 8-row path, no new code.

**4 concurrent lanes** (each prompt 1073, distinct first token; wall includes 4× prefill):

| config | conc4 eager | conc4 spec |
|---|---|---|
| W=8 | 98.1 tok/s | 85.5 tok/s |
| W=16 | 97.4 tok/s | 77.0 tok/s |

Speculation *loses* in 4-lane aggregate (13-21% below eager). A lane's verify chunk is its own
weight pass (not shared across lanes); the 4-lane step is one pass for all four lanes. With
acceptance `a`, verify cost `V = 21.5 ms` and step `S = 17.4 ms`, aggregate spec beats eager
only when `a > 4·V/S ≈ 4.9`; the n-gram's 1.5-3.8 is below that (single-lane break-even is
`a > V/S ≈ 1.25`, which is why W=8 wins single-lane). The natural repetitive case
(a = 2.9-3.8) is near the multi-lane break-even.

**Consequences.**

1. `deploy/env.production`: `BLOOD_SPEC_K=8 BLOOD_SPEC_W=8` (was 16/16) — single-lane +21-26%
   with the same drafter and no code change; deploy is a deliberate seat restart.
2. Single-lane envelope at W=8: window = verify 21.5 + step 16.8 + host 2.5 ≈ 41 ms at
   a+1 ≈ 2.9 tokens → ~71 tok/s. The verify is now already inside the 25 ms budget; the
   remaining single-lane levers are the fold/DFlash drafter (needs ≥ 5 tokens/window), the
   8-row GEMM (21.5 ms whole verify), head batching, and elem fusion.
3. Multi-lane: with 4 concurrent speculating lanes one needs DFlash-2-class acceptance (≥ 5)
   or a cross-lane batched verify; a scheduler that only lets a lone busy lane speculate
   (`BLOOD_SPEC_ALWAYS` currently turns it on for every `spec:true` request) is candidate D1f
   (measured in §9 below, deployed as `BLOOD_SPEC_GATE=2`).
4. W=4 is not worth a run: `vw ≤ 8` takes the same 8-row `tma` path but offers fewer draft
   slots; W=12/16 cost the p64 kernel (31.4 ms) for at most 8 extra rows.

## 9. Multi-lane speculation gate (D1f) — measured, deployed as BLOOD_SPEC_GATE=2

§8 left a scheduler problem: with `BLOOD_SPEC_ALWAYS=1` every `spec:true` request speculates,
but a verify is a weight pass for one lane while the step is one pass shared by all decoding
lanes. With `n` decoding lanes and acceptance `a` tokens/verify, aggregate speculation beats
eager only when `a > n·V/S`; for W=8, `V = 21.5 ms` (8-row tma verify) and `S = 17.4 ms`
(step): ~1.25 at one lane, ~2.5 at two, ~3.7 at three, ~4.9 at four.

**Change.** `BLOOD_SPEC_GATE=<u64>` (default 0 = off, the shipped schedule): a verify pick is
skipped when the number of lanes in Decode with tokens still wanted exceeds the gate. When
skipped, the ordinary four-lane step runs and emits the same greedy token (the spec lane's
correction token); the lane keeps its `spec` flag and resumes verifying once the decoding count
falls. Pure helper `spec_gate_allows(gate, decoding)` in `glimmer_timing.blood`, asserted by
the CPU gate `zz_s34_spec` (test "s49 the spec gate").

**Window** (2026-12-31 ~11:17 and ~11:20 EST, `feat/spec-gate` atop main `fa618c3`; same
production flags with K=8 W=8 FEED=1 ALWAYS=1 plus timing flags; one dev server start per gate
value, seat restored after each window). Decode tok/s aggregate = completion tokens / wall
(prefill included); periodic prompts are the 1k filler (acceptance 2.0-3.0), natural is the
repetitive 905-token prompt (acceptance 4.4-5.0).

| case | gate 0 (off) | gate 1 | gate 2 | eager |
|---|---|---|---|---|
| single lane, periodic (458) | 72.1-72.0 | 71.9 | 71.8-71.4 | 50.6-50.7 |
| 2 lanes, periodic (1k) | 69.7 / 68.0 | 67.6 | 69.5 / 67.6 | 67.4 / 67.6 |
| 2 lanes, natural (905) | 95.5 / 96.6 | 69.7 | 98.8 / 95.6 | 67.1 / 66.0 |
| 4 lanes, periodic (1k) | 85.8 / 85.6 | 97.9 | 97.5 / 97.3 | 98.7 / 97.6 |

(gate 0/1/2 columns: first value window 11:17, second value window 11:20 where a cell was
re-run; single-lane acceptance 1.91, 22 verifies in all configs.)

**Reading.**
- Single lane: unchanged (72 tok/s; gate 1/2 both allow the lone lane).
- 4 lanes: gate 1 and gate 2 restore eager speed (85.6 -> 97.5, +14%), the verify pick is
  skipped (lane counters verify=0, except a few verifies in the moment before the other lanes
  start decoding, e.g. lane 3 verifies=3 acc 1.0 at gate 2).
- 2 lanes, periodic: pair speculation is neutral (67.6 vs eager 66-67.6) at gate 2; gate 1
  blocks it and lands on eager.
- 2 lanes, natural: pair speculation wins +42% (98.8 vs 66.0 eager; acceptance 4.4-5.0 is
  above the two-lane break-even 2.5); gate 1 kills that win (69.7). This is why the deployed
  value is **2**, not 1: a pair of high-acceptance lanes speculates, 3-4 lanes fall back to
  the shared step.
- Parity: single-lane and 2-lane greedy completions are byte-identical across gate 1/2 and
  gate 0; 4-lane completions differ across window runs at near-ties even with eager-only
  requests (batch composition / lane assignment changes float summation order; seen on the
  live seat too when the four prompts differ). This is independent of the gate and is noted
  as a follow-up (deterministic batch math), not a gate regression.

**Deployed.** `deploy/env.production`: `BLOOD_SPEC_GATE=2` added next to K=8/W=8. Effect on
the live seat: a lone request keeps the 72 tok/s W=8 verify; a busy batch no longer slows down
when requests carry `spec:true` (4-lane periodic 85.6 -> 97.5). Next candidates: gate by the
lane's recent acceptance (a > n·V/S adaptive) rather than lane count alone; DFlash acceptance
(~5.75 tokens/window) would lift 4-lane speculation above the break-even line (a > 4.9).

Logs: window gate_window_20261231_111711.log / gate_window_20261231_112025.log and the
per-config reports (private run logs, not in the repository).

## 10. CUDA X-Ray decode trace (2026-12-31, D7)

**Method.** One deliberate GPU window captured an Nsight Systems CUDA trace of the dev server
(production flags: W=8, spec K=8 GATE=2, prefix pool 4) serving three probe requests: one
`spec:true` single-lane request (prompt 458, 48 tokens), one eager single-lane request (prompt
1024, 32 tokens) and a 4-lane concurrent eager burst (prompt 1024, 16 tokens each). Capture:
`nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=false -o trace -- bash driver.sh`
then `nsys export --type sqlite`. Analysis with CUDA X-Ray 0.6.2 (aktor-lab/cuda-xray, MIT;
Lasse and Niklas Lenz; workflow adapted from Metal X-Ray by Jason Titus):
`cuda-xray inspect trace.sqlite --decode-only --chip rtx_5090 --json`.

**Window.** `decode_only:active_burst_window`, 3.0 s, 38,553 kernels, all eager (0 graph
launches), one stream, 1,114 host sync calls (17.2 ms).

| kernel | calls | avg us | share of kernel time | grid x block | regs | smem |
|---|---|---|---|---|---|---|
| gemm_nvfp4_tma | 4,437 | 62.2 | 38.0% | 312 x 1024 | 56 | 43.5 KB |
| gemm_nvfp4_w4a16 | 4,437 | 48.4 | 29.6% | 312 x 128 | 59 | 42.0 KB |
| gemm_nvfp4_a4 | 396 | 231.5 | 12.6% | 1404 x 256 | 118 | 55.3 KB |
| kv_attn_partial_l4 | 884 | 22.8 | 2.8% | 4x32x2 x 512 | 40 | 32.8 KB |
| res_norm8 | 3,536 | 4.9 | 2.4% | 8 x 1024 | 30 | 144 B |
| res_norm4 | 3,536 | 4.6 | 2.3% | 4 x 1024 | 30 | 144 B |

Top-3 kernel share 80.2% (max 5.04x kernel ceiling); GPU busy 9.0% of the scoped window, 91.0%
idle (14.3% busy inside the active bursts). `res_norm8`/`res_norm4` launch 8/4 CTAs on 170 SMs
(SM_UNDERFILL, 2.4% each); `kv_attn_partial_l4` runs 64 CTAs (37.6% fill).

**Reading.** The tier is TIER 0 (LAUNCH / FUSION / PDL): no kernel dominates the wall because the
gaps do -- 91% idle with 38.5k launches and 1.1k host syncs in a 3 s window. That agrees with the
D0 instrumented split (sections 1-7: verify 21.5 ms and plain step ~17 ms are little but kernels;
the host-side launch/sync path is the gap) and with the W sweep (section 8). CUDA X-Ray's action
card is `STOP_SWEEPING_KNOBS`, `MEGA_FUSION_CANDIDATE` (repeated layer blocks, zero PDL overlap)
and recommends `ablate plan --toggles
gemm_nvfp4_tma,gemm_nvfp4_w4a16,gemm_nvfp4_a4,split_kv_sm_fill,megakernel_pdl_fusion --design pb`.
Its phase classifier is a heuristic that does not know our kernel names: Host-Gap 95.4% (time
outside kernels), MoE-Linear 3.7% (whatever matches `gemm_*`), Other 0.5%, Attention 0.4%;
read it together with the kernel table. `drafter_audit` detected no drafter (our draft and verify
run inside the same kernels, no marker kernel names); `analyze-trace` matched no source because
the kernels are NVRTC source strings in `prototype/vendor/cuda/shim.c`, not `.cu` files.

**Next (D7).**
- D7a PDL overlap: Blackwell `griddepcontrol.launch_dependents` / `wait` between dependent
  gemm -> norm -> gemm launches of a layer (the upstream TIER 0 recommendation); A/B on the same
  trace + probe.
- D7b elementwise/norm fusion into a GEMM epilogue ("megakernel fusion" candidate): res_norm8/4
  plus the elem kernels are ~4.8% of kernel time but 3.5k launches each, and the host gaps are
  the larger cost.
- D7c extract the NVRTC kernel source strings from `shim.c` to `.cu` for `cuda-xray analyze` /
  `check` (registers, spills, SASS) and `dossier`.
- D7d `cuda-xray ablate` multi-toggle screening and `llmprobe` served A/B for later candidates.

Logs: private window logs (not in the repository).

## 11. Two-phase speculation fold (D1g) — `BLOOD_SPEC_FOLD=on`

The stock speculation cycle is verify (8-row chunk, ~21.5 ms) + plain step (~17 ms) + host
(~2.5 ms) and emits `a + 1` tokens (a = accepted draft tokens including `draft[0]`). The fold
skips the step whenever a verify just ran and the next iteration will verify again
(`BLOOD_SPEC_ALWAYS` on, every decoding lane verify-ready, multi-lane gate allows): the
correction token the step would have emitted is `draft[0]` of the next verify (the stored
logits row still holds it), so the cycle becomes verify + host (~24 ms) emitting `a` tokens.
Fold pays when `a > (V + H) / S`, about 1.4, so the gate folds a lane only once its measured
`spec_toks / spec_runs` is at least 2 (`spec_fold_pays`); a lane with no verify yet runs the
stock step first and measures.

Served A/B, prod spec flags (K=8 W=8 ALWAYS=1 FEED=1 GATE=2), same binary, 64-token replies,
timed dev server at the serving seat with a cold prefix pool:

| arm | FOLD=0 | FOLD=on (adaptive) |
| --- | --- | --- |
| single spec, filler 458 (a = 1.48) | 52.3 tok/s wall (60.8 decode) | 52.3 (61.0) — gate declines |
| single spec, natural 1k (a = 5.3 / 4.7) | 95.2 wall (153.4 decode) | 103.1 wall (181.2 decode) |
| single eager | 41.7 wall (50.4 decode) | 41.9 (50.8) |
| 2-lane natural spec, aggregate | 113.8 tok/s | 125.3 tok/s |
| 2-lane natural eager, aggregate | 70.8 | 70.2 |
| 4-lane filler spec, aggregate (gate 2 = no verify at 4 lanes) | 98.1 | 96.1 (noise) |

Parity: single-lane and 2-lane greedy outputs are token-identical to eager and across fold
off/on; 4-lane outputs differ run-to-run even eager-only (known batch near-tie drift, not the
fold). Decode-only figures are the server's own lane line (tokens / lane time net of prefill);
wall includes the cold prompt prefill. The CPU gate in `zz_s34_spec.blood` pins the pure
truth table and the acceptance-gate boundary (`spec_fold_pays(25,37)=false`,
`spec_fold_pays(10,20)=true`).

Deployed: `BLOOD_SPEC_FOLD=on` in `deploy/env.production` (PR #113). The fold is restricted to
greedy lanes (`temperature <= 0`); sampling lanes and 3-4 decoding lanes (BLOOD_SPEC_GATE=2)
keep the stock verify+step layout.

Logs: private window logs (not in the repository).

## 12. DFlash-2 served cycle (2027-01-01, PR #111 branch)

With the GPU drafter wired (`BLOOD_SPEC_DRAFT=1`), the full-window ring (taps cap 2048,
every prompt chunk row committed) and split-K bf16 conv/selector GEMMs, the same served A/B
as section 11 (single stream, natural prose 893/3111/11991 tokens, gen 64 greedy, prod env
on the 4-lane dev server):

| config | a @893/3111/11991 | in-lane tok/s @893/3111/11991 | per-verify cycle @4k |
|---|---|---|---|
| n-gram prod (base) | 4.69 / 4.69 / 4.69 | 195.8 / 176.9 / 178.3 | ~25.2 ms |
| DFlash K=W=8, full window | 7.0 / 7.0 / 7.0 | 198.5 / 188.5 / 187.1 | ~35.8-37.7 ms |
| DFlash K=W=12, full window | 10.5 / 9.0 / 9.0 | 212.8 / 185.6 / 183.1 | ~46.7 ms |
| DFlash K=W=16, full window | 12.6 / 10.5 / 10.5 | 242.7 / 208.9 / 210.2 | ~48 ms |
| DFlash K=W=16 + `dflash_attn` rewrite + wide commit | 12.6 / 10.5 / 12.6 | **275.4 / 261.2 / 310.5** | ~42 ms |

Where the W=16 cycle goes (probe + served logs): verify chunk ~21-27 ms (p64 is weight-bound,
so W=8 -> W=16 adds only a few ms), propose **13.24 ms** measured at a 2048-position ring
window (block 11.75 ms of which `dflash_attn` 5 x 1.12 ms, head 1.16, rest ~0.3), commit of
the verify rows 0.5 ms, host/sync ~2-5 ms. The `dflash_attn` rewrite (4 dims a lane, 4
positions an iteration, incremental ring cell) cuts the window attention from 5.6 ms to
~1 ms, and the wide commit (a4 GEMMs over the prompt window) removes the 64-row piecewise
launch cost, so the last row is the same served A/B re-run on the final code: **275.4 /
261.2 / 310.5 tok/s** in-lane at 893 / 3111 / 11991 prompt tokens (5-6 verifies a request,
acceptance 10.5-12.6).

Ms to kill next, in order: (1) the verify chunk elementwise 3.3 ms and head 2.0 ms (D1b)
for headroom beyond 300 tok/s; (2) fold is doing its job (9 of 10 cycles fold at W=8; 5-6
verifies + 1 plain step at W=16).

Prefill (clean, uninstrumented dev runs, same window): base 3340 / 4277 / 5178 tok/s vs d16
3390 / 4289 / 5269 at ~1k / ~3k / ~12k prompt tokens -- the prompt commit is off the
critical path (suffix commit + wide a4 commit, see `docs/D2-GPU-DRAFT.md` section 8.1).

Every row above was measured on the pre-#120 prompt (template default `reasoning strength:
xhigh`). At the current default (`medium`) the same A/B reads acceptance 4.85-5.73, the
16-row verify stops repaying, and K=W=8 is the seat setting (natural 1k in-lane 175.4 vs
154.3 at K=W=16; filler bench `tok_per_s` 141.1 / 171.1 / 169.8; `docs/D2-GPU-DRAFT.md`
section 8.2).
