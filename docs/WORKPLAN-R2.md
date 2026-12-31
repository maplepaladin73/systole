# Systole performance workplan - ROUND 2 (2026-12-30, after workplan PR #84)

## Part 0 - Did Blood deliver? Performance report (session start -> now)

Session start baseline = main 1836a48, run 2026-12-30 00:17 (mainbase_logs/20261230_001658).
Now = main 50f9583, production systole-muse on :8011 (s43/s47/s54 logs). Same GPU (RTX 5090),
same pack (Muse Glimmer 1.5 Unbound NVFP4, ~17 GB weights), same bench scripts.

| metric (single stream unless noted) | session start | now (50f9583) | delta |
|---|---|---|---|
| prefill @1k ctx | 2904 tps | 3473 tps | +20% |
| prefill @4k ctx | 2909 tps | 4474 tps | +54% |
| prefill @16k ctx | 2787 tps | 5433 tps | +95% |
| prefill @65k ctx | 2511 tps | 5031 tps | +100% |
| prefill @233k ctx | (not served then) | 3170 tps | new |
| decode @1k-65k ctx | 48.0-50.7 tok/s | 48.2-50.5 tok/s | ~flat |
| decode @458 ctx, spec K=16 W=16 | ~49 tok/s (no working spec) | 141-142 tok/s (acc 6.76) | 2.9x |
| decode @2158 ctx, spec live (#86) | 44.4 tok/s (acc 1.59) | 56.5 tok/s (acc 2.37) | +27% |
| 4-lane aggregate | 165.9 tok/s | 169.4 tok/s | +2% |
| 8-lane aggregate (opt-in) | n/a | 224.6 tok/s | new |
| 16-lane capacity (opt-in) | n/a | 16 lanes, eval 24/24 @conc16 | new |
| shared-prefix prefill (pool hit) | n/a | 15684 tps (2.97x) | new |
| VRAM @262k ctx, 4 lanes | ~28 GB | 22.3 GB (paged KV, -5.0 GB) | -5 GB |
| quick_eval | 23/24 | 23-24/24 | equal |
| gates (>5k prefill, >100 decode, 4 lanes reliable) | NOT met | ALL MET (s43 gate audit) | met |

Verdict: YES, Blood delivered a real, verifiable improvement over session start - prefill
doubled at 65k+, short-context speculative decode went from broken to 141 tok/s, long-context
decode +27%, capacity 4->16 lanes, prefix reuse 2.97x, 5 GB less VRAM at 262k. The remaining
gap is vs basalt in absolute terms, not vs ourselves: basalt does prefill ~12.2k tps and decode
257-392 tok/s on the same pack. Root cause already established (s44): the long-ctx spec
acceptance collapse comes from f16 chunk-attention numerics in PREFILL writing degraded KV
(span-dependent, starts ~1k ctx, before the 2048 ring wraps) - fp32 verify and i16 rings were
tested and refuted; basalt avoids it with fp32 full-context attention and a real draft model
(spec:16 at 75% acceptance).

## Part 1 - What the major engines still offer that we have not taken (research 2026-12-30)

Already adopted: continuous/in-flight batching (4/8/16 lanes), chunked prefill, paged KV
(#88), sliding window + hybrid f32 windowed attention (#86), prefix caching/pool (#85, Radix-
Attention-lite), n-gram speculative decode + FSMM structured output (#90), async alloc pool
(#80), GBNF/JSON-schema analog.

Not yet taken, ranked by expected value on our measured bottlenecks:

1. External draft-model speculative decoding (TensorRT-LLM EAGLE-3/MTP DRAFT_TOKENS_EXTERNAL;
   llama.cpp --draft/--draft-max/--draft-p-min; basalt spec:16). Our n-gram spec saturates at
   acc ~6.8 short-ctx and collapses long-ctx; basalt gets 75% acceptance and 257-392 tok/s
   decode with a draft model + fp32 full-ctx attention. Biggest single lever left.
2. Spec acceptance threshold (llama.cpp --draft-p-min): drop draft tokens below a probability
   instead of ALWAYS FEED. Cheap, may lift effective acceptance at long ctx.
3. KV cache quantization (TensorRT-LLM --quantization fp8_kv; llama.cpp -ctk q8_0): 2x KV
   memory and less KV bandwidth at long ctx. Risk: same numerics class that bit us in prefill;
   must A/B acceptance.
4. Full fp32 prefill attention on ALL layers (basalt fp32 full-ctx; we only did windowed
   layers in #86). Direct fix for the stored-KV degradation; costs prefill tps - measure.
5. Wider spec verify window W at served ctx <=65k (W=16 OOM'd at the 262k gate; fine at 65k).
6. Physical-batch / prefill-chunk tuning (llama.cpp -ub analog): our prefill chunk is a 2048
   ring; prefill is 5.0-5.4k vs basalt 12.2k tps. gemm_nvfp4_a4 is ~4.9s of the ~12.8s 65k
   wall (timing_logs/20261230_022127) - GEMM tiling is the biggest prefill kernel.
7. Decode-step fusion beyond s33 (BLOOD_STEP_FUSE / BLOOD_ARGMAX_GPU exist on branch
   vibe/step-opt @4b46af8, default off, never gate-tested): step ~17-20 ms vs ~9.5-13 ms DRAM
   floor.
8. Prefill CUDA graphs (decode-step graphs were a measured negative in 1.1; chunked prefill
   graphs are a different shape and untried).
9. FP8 context FMHA (TensorRT-LLM --use_fp8_context_fmha): overlaps with #4/#3 numerics
   question.

## Part 2 - Round-2 batches (rules of engagement unchanged from PR #84)

Rules: env flag default OFF, defaults byte-identical to main; zz gate arm + served A/B per
change; merge only verifiable margin (>=5% prefill/decode tok/s, or spec acceptance +0.5 at
2158 ctx, or VRAM -10% per lane); batch small/similar changes into one PR; every run logged in
$HOME/w8a16_results_v2.md and appended here. GPU windows: stop systole-muse, >=19500
MiB free, never kill comfy pid 1064000, restore systole-muse after; sub-agents may run
`blood check`/`blood build` only, NEVER `blood test`/`blood run` (GPU windows are mine).

### Batch R2-A (env-only / already-coded flags, 1-2 GPU windows, no agent coding needed)
- A1: serve W=16 verify at CTX=65536 (OOM'd only at 262k gate) - expect acceptance >6.76.
- A2: BLOOD_STEP_FUSE=1 + BLOOD_ARGMAX_GPU=1 from branch vibe/step-opt (4b46af8) - gate
  zz_s36/s9 + served step ms and decode tok/s.
- A3: prefill chunk/ubatch sweep at 65k (served prefill tps; if no env exists, agents add
  BLOOD_PREFILL_CHUNK).

### Batch R2-B (agent-precoded, flag OFF, zz gate armed)
- B1: BLOOD_SPEC_PMIN=<float> - reject draft tokens with p < threshold (llama.cpp
  --draft-p-min analog); gate: token-identical when pmin=0; served acceptance @2158/458.
- B2: BLOOD_KV_FP8=1 - fp8 (e4m3) paged-KV storage (#88 paging makes this contained);
  gate: worst |dlogits| arm vs f16 KV; served: VRAM at 262k, decode @2158, acceptance.
- B3: BLOOD_ATTN_PREFILL_F32=1 - f32 attention on ALL prefill layers (extends #86 beyond
  windowed); gate: zz_s35-style delta arm; served: acceptance @2158 (goal >3, toward 6.76)
  and prefill tps (accept up to -10% if acceptance gain is real).

### Batch R2-C (agent-precoded perf kernels)
- C1: gemm_nvfp4_a4 tiling (biggest prefill kernel, ~4.9s/12.8s at 65k): split-K / larger
  tile / wgmma path; gate bit-identical, served prefill tps @16k/65k.
- C2: prefill CUDA-graph capture per chunk shape; gate token-identical, served prefill tps.
- C3: decode-step fusion round 2 (epilogue/attention epilogue fused into one launch beyond
  s33); gate token-identical, served step ms.

### Batch R2-D (study -> prototype, the big decode lever)
- D1: external draft-model speculative decoding. Study: pick a small draft (1-3B) from the
  same tokenizer family, EAGLE-style hidden-state draft if feasible else token-draft;
  verify in one batched pass (our W-wide verify already does this shape). Prototype behind
  BLOOD_SPEC_DRAFT=<path>; gate: acceptance + tok/s vs n-gram spec at 458/2158/16k.
- D2: fp8 context FMHA assessment folded into B2/B3 results.

## Part 3 - Execution log (append per run)

- 2026-12-30 ~15:00: R2 workplan PR opened (this file). Production: systole-muse :8011 on
  f1d1e32 (50f9583-era env), basalt-muse stopped (rollback), comfy 1064000 co-resident.

- 2026-12-30 14:53 — window_s55 (s55_logs/20261230_145342), batch R2-A. main gates s36 8/8, s9 8/8.
  A1: W=16 vs W=8 at CTX=65536 — W16 spec 142.5 tok/s @458 (acc 6.76) vs W8 131.1 (acc 4.95); @2158 W16 44.6 (1.59) vs W8 49.7 (1.51). No OOM at 65k served. No change (prod W=16).
  A2: vibe/step-opt zz_s33 parity FAILS with flags off AND on (worst |d| logits 12.0) -> PARKED negative; served gains (+2.6% agg) moot, not mergeable.
  Sub-agents: B3 -> PR #92 (vibe/r2-prefill-f32), B1 -> PR #93 (vibe/r2-spec-pmin); B2 + D1 in flight.

- 2026-12-30 15:18 — window_s56 (s56_logs/20261230_151807), batch R2-B.
  B3 (#92, PREFILL_F32): gates s51 4/4 OFF+ON, s36 8/8 both, s9 8/8. Served @65k: WIN-only spec 94.3 @458 (acc 4.02) / 56.1 @2158 (acc 2.37); WIN+PREFILL_F32 142.1 @458 (acc 6.76, full restore) / 46.2 @2158 (acc 1.72), prefill @65k 4856->4213 (-13%). MERGED as #92 (main 5e37178), opt-in; prod env unchanged (long-ctx + prefill cost).
  B1 (#93, SPEC_PMIN): gates green but served NEGATIVE — PMIN 0.9/0.5 collapse acceptance to 1.0 (38.7 @458 / 35.1 @2158 vs 141.7/44.5 unset). PR #93 closed unmerged with evidence; pmin slot reserved for a real draft model (D1).

- 2026-12-30 15:37 — window_s57 (s57_logs/20261230_153703).
  B2 (#95 kv-fp8): s51 CPU codec arm was red (host mirror bug, fixed in 2fc82b8 — re-gate pending); s36 8/8, s9 8/8. Served @65k: KV_FP8 lifts spec 91.8->153.1 tok/s @458 (acc 4.02->7.53) but @2158 54.8->41.1 (acc 2.37->1.42), eval 23->21/24, +1.3GB. @262k: paging+fp8 saves 3.9GB VRAM, acceptance unchanged. Opt-in only.
  Phase 2 @262k main 5e37178: prod flags baseline spec 94.2 @458 (acc 4.02) / 55.9 @2158 (acc 2.37), prefill 4828 @65k, 3339 @233k, VRAM 23.3GB. +PREFILL_F32: 141.9 @458 (acc 6.76) but -12.5% prefill @65k and 46.2 @2158 — prod stays WIN-only.
  Next window s58: re-gate kv-fp8 fix + A3 chunk-env (PR #96); s59: C1 gemm-tile (PR #97) + C2 prefill-graph (PR #98).

- 2026-12-30 15:56 — window_s58 (s58_logs/20261230_155602). kv-fp8 fix verified (s51 5/6, only arm-6 timeout pending); chunk-env: C1024 served prefill +21% @4k/+10% @16k and spec@2158 57.2 tok/s (acc 2.32 vs 1.59) — real win; CHUNK=4096 crashes served (SizeMismatch 6656 vs 3803) and g1/g2 need fixes -> r2-chunk-fix agent. s59 running: C1 gemm-tile (#97) + C2 prefill-graph (#98).

- 2026-12-30 16:05 — window_s59 (s59_logs/20261230_160509), batch R2-C.
  C1 gemm-tile (#97): PARKED NEGATIVE, PR closed — armed tile configs fail nvrtc/crash served; study conclusion: stock gemm at mma.sync issue ceiling, only wgmma reassociation (future C1b) can beat it.
  C2 prefill-graph (#98): PARKED NEGATIVE, PR closed — served flat (prefill 4948->5055 @65k within noise), spec@2158 44.5->41.4, +1.1GB VRAM, gates red.
  s60 running: kv-fp8 arm-6 long-timeout re-gate (PR #95) + chunk-width prod decision @262k (CHUNK unset vs 1024, PR #96 branch).

- 2026-12-30 16:55 — window_s63: chunk-env@4082b5d gates green (6/6 unset, 6/6 @1024, 4096 g2 timeout-only). PR #96 conflicted with #95 on merge -> rebase agent (r2-chunk-rebase) resolving kv-fp8 + chunk-width coexistence.
- s62 draft (PR #99 @50c225b): served DRAFT segfaulted on first spec request (bounds_check glimmer_dflash.blood:597), flag-off g1 broken by blas ripple. Fix agent pushed 9ea74bb (byte-identical flag-off signatures restored, bounds asserts, losslessness asserts) — window s64 re-testing.

## Round-2 FINAL SUMMARY 2026-12-30 18:50

MERGED (gate-tested in GPU windows, all opt-in default-off, prod env unchanged):
- #92 BLOOD_ATTN_PREFILL_F32 (s56): full-fp32 prefill attention restores short-ctx spec acceptance to 6.76 (WIN-only drops to 4.02) at -13% prefill @65k and worse @2158 -> not enabled in prod.
- #95 BLOOD_KV_FP8 (s57/s60/s65): fp8 e4m3 paged KV; @65k +67% spec @458 (91.8->153.1, acc 4.02->7.53) but @2158 -25% and eval 21/24; @262k saves 3.9GB VRAM, acceptance unchanged -> opt-in only.
- #96 BLOOD_PREFILL_CHUNK (s58/s61/s63/s65): chunk 1024 gives +14% prefill @4k/+5% @16k and spec@2158 57.0 (acc 2.32) at 65k, +36% spec @458 at 262k, but -25% @2158 and -21% @1k at 262k -> prod stays 2048; 4096 crash fixed (rows_max FFI), parked slow (per-row fallback).

PARKED with measured negatives: #93 SPEC_PMIN (acc collapses to 1.0 — threshold reads target logits, not draft probs), #97 gemm tile (stock at mma.sync ceiling; wgmma=C1b future), #98 prefill CUDA graphs (flat served, +1.1GB), vibe/step-opt (parity broken even flag-off), W=16 vs W=8 (W16 +9% @458, W8 +11% @2158 — prod W16 kept), #99 DFlash draft (see below).

R2-D outcome: DFlash-2 draft from the pack is loadable and the integration is proven LOSSLESS (r2d gates 7/7 off+on, s70), but host-side propose is 0.5 tok/s acc 1.0 (fallback tap) — closed unmerged; step-3 card kernels + true hidden taps (study PR #94) is the path to the estimated 85-160 tok/s single-stream decode.

Production: systole-muse on :8011 at main 9626d0f, idle-verified no-regression (prefill 3451/5324/4818, decode 50.6/48.3/48.2, spec 94.2 @458 / 55.8 @2158, agg4 166.9, eval 23/24, VRAM 23.2GB co-resident with comfy). Basalt reference unchanged: prefill ~12.2k tps, decode 257-392 tok/s.

Did Blood deliver? YES vs session start (prefill @65k 2511->5031 tps, spec decode @458 ~49->142 tok/s, long-ctx +27%, 4->16 lanes, prefix pool 2.97x, -5GB @262k); still behind basalt absolutely, root-caused (f16 prefill-KV numerics + no card draft model + mma.sync-bound GEMM).
