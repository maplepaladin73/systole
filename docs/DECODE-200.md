# DECODE-200 — decode target, baseline and plan (2026-12-30)

Owner target, set 2026-12-30: **single-stream decode 200 tok/s** on the live `systole-muse` seat
(RTX 5090, Muse Glimmer 1.5 30B Unbound NVFP4, 4 lanes, :8011), same pack, same hardware, same
quality. 200 is the next milestone, not the ceiling: the reference engine (basalt) does
299.6/392.2 tok/s @1k/4k on this pack (`docs/SPEC-DRAFT-STUDY.md` §3). Alongside the decode
target this program must make the other wanted capabilities real, not just flags: prompt
caching, multi-lane speculative decoding, exception handling and multimodal (vision) input.

Rules of engagement are unchanged from `docs/WORKPLAN-2026-12-30.md` / `docs/WORKPLAN-R2.md`:
env flag default OFF, defaults byte-identical to main; a zz gate arm plus a served A/B per
change; merge only on a verifiable margin; GPU windows are deliberate and scheduled around the
live seat (stop `systole-muse`, ≥19500 MiB free, never kill comfy, restore the seat after);
sub-agents may run `blood check` / `blood build` only, never `blood test` / `blood run`.

## 1. Baseline — measured on the live seat, 2026-12-30 ~21:35-21:40 EST

Seat: `systole-muse.service` on :8011, 4 lanes, ctx 262144, spec K=W=16 ALWAYS/FEED, prefix pool
4 (862 MiB), h32 windowed f32 (`deploy/env.production`), `/health` `last_step_ms` ≈ 18.3.
Tools: `bench_speeds3.py`, `bench_speeds3_spec.py`, `bench_agg.py` against the live server
(non-stream, engine-reported `tok_per_s`; a 3-run streaming cross-check agreed within 1 tok/s).
Prompt tokens are the bench's periodic filler ("The quick brown fox…"): 1072 / 3803 / 14725.

Deployed since (2026-12-31 19:33 EST, main `4eca526`; the seat flags have moved on from the
baseline): spec K=W=8 ALWAYS/FEED GATE=2, `BLOOD_SPEC_FOLD=on`, `BLOOD_VERIFY_W8A16=on`,
`BLOOD_SPEC_DEFAULT=on` (a greedy request without `spec` opts in, explicit `spec:false` keeps it
out), harness-template guidance and `thinking` content parts (#120). Re-measured on that seat:
prefill 3518 / 4388 / 5351 tok/s @1.07k / 3.80k / 14.7k; filler-bench decode 65.0 / 60.1 / 68.4
tok/s; natural-prose single-lane dev window (prod env, fold on) 195.3 @893 / 176.8 @3111 /
178.1 @11991 tok/s at n-gram acceptance 4.69; quick_eval 22/24 at max_tokens 3072 (math
linear_sys; logic zebra is a budget truncation that passes at 6144) — unchanged from the
pre-default-spec run.

| path | ~1k ctx | ~4k ctx | ~16k ctx |
|---|---|---|---|
| prefill tok/s | 3498 | 4385 | 5364 |
| decode tok/s, eager request | 50.5 | 48.6 | 48.5 |
| decode tok/s, `spec: true` (n-gram) | 56.1 @568 | 48.3 @2079 | 53.5 @14725 |
| 4-lane aggregate, conc 4, eager | — | **169.2** (per request 42-44) | — |
| quality quick_eval | 23/24 | | |
| step cost | 18.3 ms card step (health); ~19.8 ms/token served | | |

Read this table carefully: the `spec: true` gain is **content-dependent** (n-gram draws from the
lane's own history) — the periodic bench prompt is nearly the best case; natural prose sits at
take ≈ 1.1-2.4 and 44-64 tok/s. Earlier windows measured 94.2 @458 and 55.8 @2158 on a tuned
prompt; the same flags give 56.1 / 48.3 on this bench prompt. That variance is the n-gram
drafter's, and is the first reason a model-based drafter (DFlash-2) is the lead lever.

Existing opt-ins that matter to this plan (all merged, default OFF, measured in R2):
`BLOOD_ATTN_PREFILL_F32` (#92: restores short-ctx acceptance, -13% prefill @65k),
`BLOOD_KV_FP8` (#95: +67% spec @458 @65k, -25% @2158, -3.9 GB VRAM @262k),
`BLOOD_PREFILL_CHUNK` (#96: 1024 better at 4k/16k, worse at 262k), paged KV (#88),
8/16-lane opt-in (#89: 8-lane agg 224.6, 16 lanes 24/24 @conc16), prefix pool (#85: 2.97x
shared-prefix prefill). Reference: basalt prefill ~12.2k tok/s, decode 257-392 tok/s,
DFlash-2 75% node acceptance, 5.75 tok/window, `--spec 16` (SPEC-DRAFT-STUDY §3).

## 2. Target and gates

Primary: **single-stream decode ≥ 200 tok/s at ~1k ctx** (engine `tok_per_s`, natural prose
prompt, spec on) — 50.5 today, 4.0x. Guardrails that must hold when the target is claimed:

- quality: quick_eval ≥ 23/24; greedy losslessness under speculation (seeded acceptance,
  zz_s36-style parity);
- prefill: ≥ 5000 tok/s @16k (baseline 5364; intermediate milestones may not lose more than 10%);
- 4 lanes reliable (no 503 at conc 4), 4-lane aggregate ≥ 300 tok/s (baseline 169.2),
  262k / 4-lane arm clean, 8/16-lane opt-in not regressed;
- prompt cache: pool-hit speedup still ≈ 3x on a shared prefix (baseline 2.97x);
- VRAM at 262k / 4 lanes ≤ 23.2 GB + the drafter (DFlash-2 +1.87 GB and ~0.17 GB of rings per
  study; 32.6 GB card, comfy ~1.3 GB co-resident).

Secondary targets (same program):
- ≥ 150 tok/s @16k and ≥ 100 tok/s @64k (baseline 48.5 / 48.2);
- spec acceptance (tokens emitted per verify) ≥ 4.0 on general prose @1k and ≥ 3.5 @16k
  (n-gram today: ~1.1-2.4 general; 6.76 on the periodic bench);
- multi-lane speculative decoding: 4 lanes speculating concurrently, aggregate ≥ 2x today's
  169.2, with per-lane draft state and no cross-lane interference;
- prompt caching, exception handling, multimodal: their own gates in D4-D6.

## 3. The arithmetic: why 200 needs both a draft and a cheaper verify

- An eager decode step costs 18.3 ms on the card (~19.8 ms served) = 50.5 tok/s. That step
  reads the ~17-18 GB of weights once (four lanes share the read): at the measured 1.03 TB/s
  that is ~17 ms, at the card's 1.79 TB/s peak ~10 ms. **A one-token-per-step engine therefore
  tops out around 55-100 tok/s even with perfect kernels.** 200 requires more than one output
  token per weight pass — speculation — and it requires the verify pass to stay cheap.
- `tok/s = (tokens emitted per verify) / (verify-step time)`. Measured anchors
  (main 50f9583, prod flags; SPEC-DRAFT-STUDY §3):

| engine / drafter | tokens per verify | verify-step time | tok/s |
|---|---|---|---|
| eager (no spec) | 1 | 19.8 ms served (18.3 card) | 50.5 |
| n-gram, periodic 458 prompt | 6.76 | 47.6 ms | 141-142 |
| n-gram, general prose | 1.1-2.4 | 47.6 ms | 44-64 |
| basalt + DFlash, same pack | 5.75 (75% node acceptance) | **~15.4 ms** | 373 @2158; 299.6/392.2 @1k/4k |
| systole + DFlash-2 (K=W=16, full-window ring), served A/B 2027-01-01, `reasoning strength: xhigh` prompt | **12.6 / 10.5 / 10.5** @~1k/4k/16k | ~48 ms cycle (verify + propose + host) | **242.7 / 208.9 / 210.2** @~1k/4k/16k |
| systole + DFlash-2, final (attn rewrite + wide commit), 2027-01-01, `reasoning strength: xhigh` prompt | **12.6 / 10.5 / 12.6** @~1k/4k/16k | ~42 ms cycle (verify + propose + host) | **275.4 / 261.2 / 310.5** @~1k/4k/16k |
| systole + DFlash-2, K=W=8, current template default (`reasoning strength: medium`), live seat 2027-01-01 | **4.85-5.73** natural; 3.9-5.25 filler bench | ~29-30 ms cycle | **175.4** natural 1k in-lane; **141.1 / 171.1 / 169.8** filler bench (`tok_per_s`) |

- The DFlash rows in the `xhigh` prompt class are not the shipped default: #120 set the
  template default to `reasoning strength: medium` and the same request then accepts 5.7 (12.6
  at `xhigh`, 3.7 at `low`) and serves 154-175 tok/s in-lane at K=W=16/K=W=8; the drafter's
  win over the n-gram seat under the current default is 103.6/54.4/73.5 -> 165.8/122.0/130.8
  in-lane (`docs/D2-GPU-DRAFT.md` section 8.2). Acceptance is a property of the text continued.
- The budget for 200 tok/s is **5.0 ms per output token**: tokens-per-verify 4 → verify ≤ 20 ms;
  5 → ≤ 25 ms; 6 → ≤ 30 ms. Today the verify step is 47.6 ms — 2.4x an eager step, +28 ms
  overhead for the extra rows. The DFlash chain alone, at today's verify cost, projects to
  85-125 tok/s (SPEC-DRAFT-STUDY §4); no drafter alone gets to 200. Conversely basalt's verify
  window is *cheaper than our eager step* (15.4 vs 19.8 ms): **verify-step cost is where our
  engine is furthest behind**, and acceptance is where the drafter closes the rest.
- Where the +28 ms goes is a hypothesis until D0 measures it: host-side per-row logits work
  (16 rows × 202048 floats `pick`/argmax plus the logits download) — the `BLOOD_ARGMAX_GPU` /
  `BLOOD_STEP_FUSE` work parked in the `vibe/step-opt` branch targets exactly this; padding the
  W-row verify into the 64-row chunk shape; ring snapshot/restore per verify; 16-row attention
  and head not batched as one GEMM; a sync per row. D0's breakdown decides which of these die.

## 4. Workstreams

### D0 — measure and instrument (first; no sub-agent GPU)
- **Done 2026-12-31**: `docs/DECODE-BREAKDOWN.md` + `prototype/tools/decode_probe.py`. One
  speculative cycle = verify chunk 31-33 ms + plain step 16.8-17.9 ms + host 2-3 ms; the verify
  chunk is 24.0 ms GEMM (vs 17.3-17.9 ms whole eager step), 3.3 elem, 2.0 head, 1.3-2.7 attn,
  0.4 kv; host per-row logits work is not the missing cost. Ranked levers in §5 there.
- Make the decode bench repeatable and explicit about prompt class (periodic vs natural
  prose), context, spec on/off, tokens-per-verify and tok/s; record both. The existing
  `bench_speeds3.py`, `bench_speeds3_spec.py`, `bench_agg.py` are the starting point.
- Surface acceptance (verifies vs emitted tokens) in the request path — a response field or a
  lane log line — so every future A/B reports take, not only tok/s. `glimmer_lanes.blood`:181
  already counts verify chunks; wire the count out.
- **Verify-step breakdown** at 458/2158/16k, one GPU window: weight pass, attention
  (global/window), head_all, host pick/accept, KV snapshot/restore, sync — nsys optional.
  Deliverable: `docs/DECODE-BREAKDOWN.md` with numbers, plus the list of ms to kill.
- Repeat the baseline table above at the start/end of each window; log it here.

### D1 — verify-step cost (target: ≤ 25 ms @1-4k, ≤ 30 ms @16k)
- **D1a logits/accept on card**: argmax/acceptance on the device, returning 16 indices instead
  of 16 × 202048 logits. Rebase and re-audit the parked `vibe/step-opt` (`BLOOD_ARGMAX_GPU=1`,
  `BLOOD_STEP_FUSE=1`): A2 in s55 failed parity (worst |d| logits 12.0) both flag-off and on —
  find the cause; never merge blind. (The branch predates #92/#95/#96.)
- **D1b batched W-row head/attention**: one GEMM-shaped head over the verify rows; verify the
  attention batch (`bi_kv_attn_batch_h32`) is actually one launch over W rows, not W launches.
- **D1c KV rollback**: restore scales with accepted tokens, not with a full ring copy per
  verify; keep the snapshot/restore losslessness invariant.
- **D1d weight pass**: follow-up of C1 (#97 closed: armed gemm tile configs fail / hit the
  mma.sync issue ceiling). Question for a study, not a PR: what does sm_120 expose for wider
  MMA (mma.sync shapes vs tcgen05/wgmma availability in the PTX ISA), and can a fused
  m=1/GEMV path or wider MMA reduce 17 ms of weight traffic? **Study done**:
  `docs/W8-WEIGHT-PASS-STUDY.md` (PR #114) — the W=8 weight pass moves 14.91 GB in ~16.2 ms
  (~920 GB/s, 51% of peak); TMA has no split-K (~29% wave loss), its MMA issue is 4×
  inflated by the 8-live-row hi/lo split, 1 block/SM; `sm_120a` has block-scaled
  `mxf4nvf4 m16n8k64` (the a4 path) but no unscaled e2m1 m16n8k64, no wgmma, no tcgen05.
- **D1e 8-lane W4A16 PRs #69/#74**: triage — keep if they improve per-lane step or the 8-lane
  aggregate; otherwise close with evidence.
- **D1f multi-lane speculation gate** (done, PR #108): `BLOOD_SPEC_GATE=<u64>` — a verify is
  scheduled only while at most that many lanes are decoding (0 = off, shipped). Measured in
  `docs/DECODE-BREAKDOWN.md` §9: W=8 lone lane unchanged (72 tok/s), 4-lane periodic spec
  85.6 -> 97.5 tok/s (eager 98), 2-lane natural +42% at gate 2 (98.8 vs 66.0 eager). Deployed
  `BLOOD_SPEC_GATE=2`. Follow-up: adaptive gate on recent acceptance (a > n·V/S) instead of
  lane count alone.
- **D1i adaptive verify width** (policy, default off): `BLOOD_SPEC_W_ADAPTIVE=on` applies
  `spec_w_for(adaptive, base_w, spec_runs, spec_toks)` at the three verify arms. With the
  flag off or no acceptance evidence, the configured `BLOOD_SPEC_W` is unchanged; a lane that
  has measured `spec_toks < 2 * spec_runs` falls back to the stock eight-row verify, the same
  conservative threshold as `spec_fold_pays`. This is the policy-only slice of the basalt
  comparison recorded in `docs/CREDITS.md`; it only bounds the verify width (the acceptance path
  remains lossless). GPU A/B and seat deployment are pending a window because the production seat
  is being left serving.
- **D1g two-phase speculation fold** (done, PR #112): `BLOOD_SPEC_FOLD=on` — after a verify,
  when the next iteration can verify a lane again (`BLOOD_SPEC_ALWAYS` on, every decoding lane
  verify-ready, gate allows, and the lane's measured `spec_toks/spec_runs` >= 2), the plain
  step is skipped and the correction token becomes `draft[0]` of the next verify: one target
  weight pass per window instead of two. Measured in `docs/DECODE-BREAKDOWN.md` §11: single
  natural-1k decode 153.4 -> 181.2 tok/s (wall 95.2 -> 103.1), 2-lane natural aggregate
  113.8 -> 125.3, filler-458 (a = 1.48) unchanged (the adaptive gate declines to fold),
  outputs token-identical. Re-enable by default only after DFlash lifts acceptance: the fold
  is the multiplier on D2 (5.75 tok/window at W=16: verify+host ~34 ms -> ~170 tok/s; W=8
  window ~24 ms is the 200 tok/s envelope). Deployed `BLOOD_SPEC_FOLD=on` for greedy lanes
  (PR #113); sampling lanes keep the stock layout.
- Gates: token-identical greedy vs eager; verify-step time; served A/B (spec on/off, 4-lane
  aggregate). D1 alone cannot reach 200 — it is the multiplier on D2.
- **D1h eight-position verify weight pass** (study PR #114; flag in review, PR #115):
  `BLOOD_VERIFY_W8A16=on` routes `dev_matvec_into8` (the five projections of `layer_res8`,
  i.e. the verify chunk and the eight-position prompt tails, plus `forward_prefill`'s head)
  to the already-built eight-lane `gemm_nvfp4_w8a16` kernel (same eight x/y pointers, all
  eight token columns live, own split-K; 1.09–1.26 TB/s per shape measured) instead of the
  TMA hi/lo pass (~920 GB/s). Predicted verify chunk 21.5 → ~17.5 ms; A/B pending (GPU
  window deferred while the seat was busy with live traffic). If it wins: fold-on natural-1k
  decode ≈ 235 tok/s. Next: TMA split-K on the hi/lo path (~2–3 ms, study §6 #2).

### D2 — draft-model speculative decoding (DFlash-2 in the pack; the acceptance lever)
Follow `docs/SPEC-DRAFT-STUDY.md` §5 (merged #94). DFlash-2 is already in the pack: 125
`dflash.*` tensors, 1870.2 MB, same embedding and head as the target (tokenizer-compatible by
construction); basalt serves it as `--spec 16`.
1. **Scaffold + pack table** — `glimmer_shapes.blood` group table for `dflash.*`;
   `BLOOD_SPEC_DRAFT=pack` loads them; CPU gate `zz_r2d0` (offsets/bytes vs pack meta);
   flag-off path byte-identical.
2. **Taps + rings** — hooks after layers [1,13,25,37,49] in the three verify forwards; per-lane
   drafter rings (~42.5 MB/lane, fp16); CPU offset gate + GPU oracle gate on golden vectors
   (amplified harness: a misplaced tap hides under fp32 noise otherwise).
3. **Propose block** — `prototype/glimmer_dflash.blood`: 16-row block-diffusion propose (anchor
   + 15 rows, 5 non-causal layers, conv + selector top-k kernels, head scoring before
   mult/softcap). CPU gate vs numpy goldens; GPU gate vs basalt's drafter on the same prompt
   (acceptance parity within ~0.5%, greedy output identical).
4. **Verify wiring** — swap `spec_draft`/`spec_draft_s` in the three verify arms of
   `glimmer_lanes.blood`; everything downstream unchanged. Gates: g1 lossless greedy vs
   spec-off at 458/2158/16k; g2 `BLOOD_SPEC_PMIN=0` token-identical to the n-gram arm on the
   same draft; g3 served A/B — tokens-per-verify + tok/s @458/2158/16k, 4-lane spec aggregate,
   quick_eval 24/24; 262k W=16 OOM arm re-armed.
5. **Phase 2** — `BLOOD_SPEC_PMIN` on the **drafter's own** token chances (the llama.cpp
   `--draft-p-min` analog; #93 was closed because its threshold read target logits, not draft
   probs); **tree verify** (SpecInfer / EAGLE-2 dynamic draft trees; basalt 5.75 tok/window vs
   a chain's 4-6); **batched propose** B×γ for the 8/16-lane opt-in.

Milestones: M2a DFlash chain at today's verify cost → 85-125 tok/s @1-4k; M2b tree + p-min +
batched propose; M3 D1 + D2 → **≥ 200 tok/s @1-4k**.

Status (2027-01-01, merged #111, seat deployed #123/#124): the GPU drafter is wired end to
end and beats the prod n-gram seat on the served A/B: with the full-window ring (cap-2048
taps), split-K bf16 conv/selector GEMMs, the `dflash_attn` rewrite (4 dims a lane, 4 positions
an iteration) and the wide prompt commit (a4 GEMMs over the 2048-row window, older prompt rows
skipped), DFlash accepts **10.5-12.6 tokens a verify** and serves **275.4 / 261.2 / 310.5
tok/s** at ~1k / 4k / 12k-16k prompt tokens single stream on the *pre-#120* prompt
(`reasoning strength: xhigh`; natural prose, gen 64 greedy, prod env, 4-lane server, in-lane
decode rate; same prompt class base n-gram 193.0 / 176.6 / 178.3; section 8 of
`docs/D2-GPU-DRAFT.md`). At the current template default (`medium`) the same natural probe
accepts 5.7 and the seat measures **175.4 in-lane at 1k** (K=W=8), filler-bench `tok_per_s`
**141.1 / 171.1 / 169.8** against the eager baseline 50.5 / 48.6 / 48.5, and 338.7 in-lane when
the request asks `reasoning_effort: xhigh` (section 8.2). Prefill is back to base parity
(clean: 3390 / 4289 / 5269 vs 3340 / 4277 / 5178 tok/s at ~1k / ~3k / ~12k tokens) after the
prompt-commit launch cost was found (section 8.1) and removed. Gates: g2 token-identical at
K=W=16 (plen 2100/4200), block gates passed, `quick_eval` 23/24 on the seat @conc 4 (only
logic/zebra at the 3072 cap). Open: 200 tok/s at the current default prompt class -- next
levers acceptance (tree / p-min, D2-5) and the verify + propose cycle cost.
Multi-lane: per-lane draft state; spec on all 4 lanes concurrently; gate aggregate ≥ 2x 169.2;
8/16-lane opt-in unchanged; `BLOOD_PREFIX_POOL` unaffected (D4a covers the interaction).

### D3 — long-context numerics and acceptance
- Root cause already established (s44; SPEC-DRAFT-STUDY §3): the long-ctx acceptance collapse is
  stored-KV numerics from f16 prefill attention (span-dependent, starts ~1k ctx, before the
  2048 ring wraps). The fix exists as `BLOOD_ATTN_PREFILL_F32=1` (#92) but costs -13% prefill
  @65k (4856→4213) and is OFF in prod. Study a cheaper variant: f32 only on the KV-write
  attention, or a numerically better f16 store; measure acceptance @2158/16k and prefill cost.
- `BLOOD_KV_FP8=1` (#95, opt-in) and `BLOOD_PREFILL_CHUNK` (#96, opt-in) results stay as
  measured; revisit KV quantization only as a study if VRAM at 262k + drafter is tight
  (KIVI/QServe-style low-bit KV as references).
- With DFlash installed, re-measure acceptance at 16k/65k with fp32 prefill attention on/off;
  target take ≥ 3.5 @16k, ≥ 150 tok/s @16k, prefill ≥ 5k.

### D4 — prompt caching (exists; verify, measure, expose)
- Current: prefix pool LRU (`BLOOD_PREFIX_POOL=4`, 862 MiB, #85 — RadixAttention-lite), paged-KV
  aware (#88); 2.97x shared-prefix prefill measured.
- D4a tests: pool hit/miss, LRU eviction, same-prefix-different-continuation, pool × spec
  (snapshot/restore must not leak a verify's unaccepted KV into a cached entry), 4-lane
  concurrent pool users, pool ≈ eviction while a request is streaming.
- D4b observability (done, PR #109): counters on `PrefixPoolSet` (`lookups`, `hits` at/above
  `PREFIX_MIN`, `reused_tokens`, `captures`, `refused`, `evictions`), rendered by
  `prefix_stats_json` and embedded in `/health` under `"prefix":{...}` (empty when a caller
  passes no stats, so the historical body is byte-identical). CPU gate in `zz_s44_prefix_pool`
  ("D4b prefix pool counters"); live seat smoke in the PR. Bench (`bench_prefix_pool.py`
  exists); document expected hit rate and saved prefill.
- D4c only if measurements justify: radix tree over multiple shared prefixes (SGLang
  RadixAttention reference). Gates: hit ratio unchanged/better, no acceptance or losslessness
  regression, no stale KV reuse across models/params.

### D5 — exception handling and robustness (audit first, then tests and fixes)
- Current: the server answers 400/404/413/503 for parse/size/lane-busy/limits (see
  `glimmer_serve4.blood` ~62-66 and the decision function, lines 760-994). What is not yet
  proven: that every failure path is covered and nothing takes the serve loop down.
- Audit list: malformed/edge JSON (lone surrogates, undefined escapes, empty text, `text` +
  `tokens` together, huge numbers); `max_tokens` / prompt-length limits vs context; oversized
  body; wrong method/route; client disconnect mid-stream and while queued; lane worker error
  or panic — does the server survive, does `/health` say so; GPU errors (OOM, launch failure)
  recovery; sync/timeout policy; close/restart semantics under systemd; one lane failing while
  three remain.
- Deliverable: `docs/SERVE-ERRORS.md` (contract table + findings) and a host harness of bad
  inputs that asserts status code + JSON error body + server alive; injected-fault tests in a
  GPU window where needed. Gates: bad-input suite never panics; error contract stable;
  service healthy after injected faults.

### D6 — multimodal (vision) — from `docs/VISION-STUDY.md` (PR #100)
- Files: `docs/VISION-STUDY.md` on main (merged #100) carries the staged plan: S0 geometry and
  ids gate (CPU, Blood), S1 preprocess oracle (CPU), S2 CPU encoder oracle, S3 CUDA encoder
  kernels + parity gate, S4 prompt splice + prefill, S5 HTTP content parts (`image_url`),
  S6 video.
- Interaction with this plan: image tokens (up to 4096 per image / 256 per frame per the
  study) are prefill-shaped work and must not wreck prefill targets; KV memory and prefix-pool
  keying must include image content; the drafter (D2) must be safe when a lane has image rows
  (draft only across generated text); limits and error paths for image decode join D5.

### D7 — GPU-trace-driven structural levers (cuda-xray)
- Evidence: `docs/DECODE-BREAKDOWN.md` section 10 (CUDA X-Ray 0.6.2 on an Nsight Systems decode
  trace, 2026-12-31): 91% idle in the scoped window, 38,553 eager launches (0 graph launches,
  zero PDL overlap), 1,114 host syncs, top-3 `gemm_nvfp4_*` share 80.2%; tier TIER 0
  (LAUNCH / FUSION / PDL); norm kernels 8/4 CTAs on 170 SMs (SM_UNDERFILL).
- D7a PDL overlap between dependent layer kernels (`griddepcontrol.launch_dependents` / `wait`,
  Blackwell sm_120) — cuda-xray's primary TIER 0 recommendation; flag-off first, trace + probe A/B.
- D7b fuse elementwise/norm into the adjacent GEMM epilogue (norm+silu are 3.5k launches each;
  "megakernel fusion" in the action card).
- D7c extract the NVRTC kernel source strings from `vendor/cuda/shim.c` to `.cu` so
  `cuda-xray analyze` / `check` / `dossier` can read registers/spills/SASS per kernel.
- D7d multi-toggle screening (`cuda-xray ablate plan/run`) and served A/B (`llmprobe`) once two
  endpoints or a candidate build exist.
- Credit: CUDA X-Ray (aktor-lab/cuda-xray, MIT; Lasse and Niklas Lenz; workflow adapted from
  Metal X-Ray by Jason Titus) — row in `docs/CREDITS.md`.

## 5. Sequenced queue (one idea per branch/PR)
1. this document + `docs/CREDITS.md` (provenance policy).
2. **D0** verify-step breakdown (study + one GPU window) → `docs/DECODE-BREAKDOWN.md`;
   acceptance counters wired out; baseline re-measured at window start/end.
3. **D1a** argmax/accept on GPU: rebase `vibe/step-opt`, find the parity failure, gate, served
   effect on verify time and tok/s.
4. **D2-1** DFlash scaffold + pack table (CPU only, zz_r2d0).
5. **D2-2** taps + rings (CPU gate + GPU oracle window).
6. **D2-3** propose block (`glimmer_dflash.blood`) + CPU/GPU parity gates.
7. **D2-4** verify wiring + served A/B; then **D1b/c/d** and **D2-5** (p-min, tree, batched
   propose) toward 200.
8. Parallel: **D4a/b** prompt-cache tests + counters; **D5** error audit; **D3** f32 prefill
   attention cost study; **D6 S0** geometry gate.
9. **D7** GPU-trace structural levers from CUDA X-Ray (`docs/DECODE-BREAKDOWN.md` section 10):
   D7a PDL overlap, D7b norm/elementwise epilogue fusion, D7c NVRTC kernel extraction for SASS
   analysis.

## 6. Sources and credit

Policy (applies to every study and PR): say where every idea came from — paper (authors +
arXiv), upstream repo + file/flag, or an earlier systole doc/PR — and say whether we adopt,
adapt or reject it. Measured numbers name the run/log/commit. `docs/CREDITS.md` is the running
registry; a PR that takes a technique from outside adds/credits a row there and in its body.
Prior art is credited to its authors even where we only borrowed the shape of an idea; local
results are credited to the window/commit that produced them.

Quick map (full table and links in `docs/CREDITS.md`):
- chain speculation, lossless seeded acceptance — Leviathan et al. 2023; Chen et al. 2023;
  our 8.58 seeded-acceptance design.
- tree verification — SpecInfer (Miao et al. 2023); EAGLE-2 dynamic draft trees.
- hidden-state / block drafters — EAGLE, EAGLE-3, Medusa (pattern references; not used as a
  starting point because no trained head exists for Glimmer), **DFlash** (arXiv:2602.06036),
  Meta's in-pack DFlash-2 assistant, basalt's `--spec 16` and drafter sources, vLLM's
  `--speculative-config` `method:"dflash"`.
- draft-token threshold — llama.cpp `--draft-p-min`.
- paged KV / paged attention — vLLM, Kwon et al. 2023; prefix reuse — SGLang RadixAttention
  (Zheng et al. 2023) and vLLM automatic prefix caching; chunked prefill — Sarathi-Serve
  (Agrawal et al. 2024); continuous batching — Orca (Yu et al. 2022).
- fp8 KV, fp8 context FMHA, external-draft hooks — NVIDIA TensorRT-LLM; KV quantization
  references KIVI (Liu et al. 2024), QServe (Lin et al. 2024); llama.cpp `-ctk q8_0`.
- full-fp32 attention numerics for stored KV — basalt reference (fp32 full-context attention);
  our #86/#92 measurements.
- CUDA graphs — NVIDIA CUDA Programming Guide; our negative results (WORKPLAN-1.1, #98).
- PTX mma / tcgen05 — NVIDIA PTX ISA; Nsight Systems / Nsight Compute for D0 profiling.
- attention kernel shapes — FlashAttention (Dao et al. 2022) and our H32 work.
- vision — basalt `src/models/museglimmer/vision/*`, the pack's `museglimmer.vision.*` keys,
  and `docs/VISION-STUDY.md` (#100).
- structured output (FSMM/GBNF analog) — llama.cpp GBNF; PR #90.
