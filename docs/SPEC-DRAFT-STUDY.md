# SPEC-DRAFT-STUDY — external draft-model speculative decoding (WORKPLAN-R2 item D1, PR #91)

Read-only study for batch R2-D item D1 of `docs/WORKPLAN-R2.md` (branch `vibe/workplan-r2`, PR #91):
"external draft-model speculative decoding … as a replacement/augment for our n-gram spec — Study: pick a
small draft (1-3B) from the same tokenizer family, EAGLE-style hidden-state draft if feasible else
token-draft; verify in one batched pass (our W-wide verify already does this shape). Prototype behind
`BLOOD_SPEC_DRAFT=<path>`; gate: acceptance + tok/s vs n-gram spec at 458/2158/16k."

Written on branch `vibe/r2-draft-study` from `origin/main` 50f9583. No code was changed and no GPU was
touched for this study (read-only repo + host inspection; `blood check` not needed for a docs-only
change). All file:line references are to `origin/main` unless noted. Measured numbers cite the s43/s47/
s54 log dirs on host and `w8a16_results_v2.md`.

## 0. Executive summary

- **The draft model already exists, in our pack.** `Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt` (the
  production pack, `BLOOD_PACK` in `$HOME/prodwt2/deploy/env.production`) carries Meta's DFlash-2
  assistant as 125 `dflash.*` tensors, **1,870.2 MB**, with full geometry in `meta.gguf_kv`
  (`museglimmer.dflash.*`). All three local Glimmer packs carry the identical drafter. It shares the
  model's embedding and head, so **tokenizer compatibility is by construction**. This is the same
  drafter basalt serves as `--spec 16` when it measured **75% acceptance and 257-392 tok/s decode** on
  this very pack. No download is required for the primary candidate; the raw release
  (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, Apache-2.0, ~1.87 GB) is on HF if a standalone
  copy is ever wanted.
- **A generic 1-3B draft (Qwen/Llama/SmolLM…) is not viable**: the Glimmer 1.5 tokenizer is GPT-2
  byte-level BPE, vocab 202,048, 439,802 merges, GPT-4o pre-tokenizer, control ids 200000+ — and the
  Glimmer family has only the 30B. Any other vocab means an embedding remap, i.e. not lossless, which
  breaks our spec gates. llama.cpp `--draft` needs a same-vocab GGUF (only the full 30B GGUF exists).
  EAGLE-3 would need a trained draft head on target hidden states — which is exactly what the in-pack
  DFlash is (5 tapped layers [1,13,25,37,49] + rank-256 selector), already trained by Meta.
- **Integration is a drafter swap, not a verify rewrite.** Our spec path (`glimmer_draft.blood` +
  the three verify arms in `glimmer_lanes.blood`) already verifies up to W=64 drafted tokens in one
  batched weight pass (`forward_prefill`/`forward_prefill64`, `head_all=true`), with wrapped-ring
  snapshot/restore (`kv_vsnap_lane`/`kv_snap_restore_lane`), `spec_take` soundness, and lossless seeded
  acceptance (`spec_accept_s`). D1 replaces only `spec_draft`/`spec_draft_s` with a DFlash propose that
  emits up to 16 tokens (+ per-token chances). New shim work is small: reuse `bi_gemm_nvfp4_*` /
  `bi_gemv_nvfp4`, `bi_embd_dequant`, `bi_kv_put_b64`, `bi_kv_attn_batch_h32`, `bi_res_norm`/`bi_res_qk64`;
  add a two-tap conv kernel, a selector top-k kernel, and per-lane drafter KV rings (~42.5 MB/lane).
- **Memory fits**: +1.87 GB weights + ~0.17 GB rings (4 lanes) on top of the current ~25.4 GB resident
  (+ comfy ~1.3 GB) ≈ 27.5 GB of 32.6 GB — ~4+ GB headroom, and the ≥19500 MiB free GPU-window rule is
  unaffected while systole is stopped. The 262k/W=16 OOM history (zz_s34) must be re-armed.
- **Expected gain** (from our measured acceptance curve, §3): on general text our n-gram spec is at
  take ≈ 1.1-2.4 and often loses to the eager step; the DFlash chain at basalt's 75% node acceptance
  gives E[take] ≈ 4-6 per 16-token verify → **~85-130 tok/s single-stream at 458-1k ctx (vs 48-58 today
  general, 142 on the periodic bench)**, and at 2158 ctx the gain is **gated on R2-B3 (fp32 prefill
  attention)**: our long-ctx collapse is stored-KV numerics (s44), which no drafter fixes. Full
  basalt-parity (257-392) additionally needs tree verify + batched propose (phase 2).

## 1. The current spec path (what D1 replaces and what it reuses)

Spec decode lives in the lane schedules, not in a separate engine:

- **Drafter** — `prototype/glimmer_draft.blood`: `spec_draft` / `spec_draft_s` build a draft of up to
  `spec_k` tokens: the lane's own stored-logits token first (argmax, or the seeded `pick_n` draw for
  sampling lanes), then n-gram continuations from the lane's history (`spec_next`, match lengths 3/2/1,
  scan window `SPEC_SCAN = 65536`). `spec_accept` / `spec_accept_s` walk the verify rows and keep the
  prefix the rows agree with (argmax, or the position-seeded draw — lossless by construction, 8.58).
- **Env knobs** — `prototype/glimmer_timing.blood`: `BLOOD_SPEC_K` (`spec_k_env`, :420; default 8;
  per-request `"spec_k"` overrides, `glimmer_serve4.blood:979`), `BLOOD_SPEC_W` (`spec_w_env`, :439;
  clamped to [PREFILL_K=8, CHUNK64=64] by `spec_w_parse`, :428), `BLOOD_SPEC_FEED` (`spec_feed_on`, :512),
  `BLOOD_SPEC_ALWAYS` (`spec_always_on`, :519; verify may take the chunk slot every step via
  `chunk_gate`, :533), `BLOOD_FSMM_JSON` (:527). Production sets K=16 W=16 ALWAYS=1 FEED=1
  (`deploy/env.production:37-40`).
- **Verify arms** — `prototype/glimmer_lanes.blood`, one per schedule: `batch_step_duty` (4 lanes,
  :519, spec arm ~:769-935), `batch_step_duty8` (:1157, arm ~:1338-1500), `batch_step_duty16`
  (:1664, arm ~:1797-1950). Each arm: pick a decoding lane that asked for spec → `vw =
  spec_w_clamp(spec_w, kv_cap_lane(...), pos)` (headroom clamp, `glimmer_timing.blood:459`) → `k =
  spec_k_eff(k, vw)` → draft → `spec_tokens(draft, vw, spec_feed)` → **wrapped-verify snapshot**
  `kv_vsnap_lane` (kv0+kv1, `glimmer_kv.blood:1536`) → one batched forward: `forward_prefill`
  (8-pos, `glimmer_resident.blood:2922`) if `vw <= PREFILL_K`, else `forward_prefill64`
  (`glimmer_prefill64.blood:650`, chunk-64 kernel set over `vw` rows, `head_all=true` so every row's
  logits come back) → `spec_accept[_s]` → `spec_take(acc, room, feed)` (`glimmer_timing.blood:496`;
  pad-fed verify keeps only the one sound token, draft-fed keeps min(acc,room)) → restore rejected
  tail `kv_snap_restore_lane` (:1584) → push accepted draft tokens, park the correction row as the
  lane's stored logits, `pos += take`. The step (`forward_looped_res4` :1654 / `forward_looped_res_l8`
  :3613) runs after the chunk in the same iteration unless `BLOOD_SKIP_IDLE_STEP` skips it.
- **Serve lanes** — `prototype/glimmer_serve4.blood`: production is the four-lane server on
  :8011 (`BLOOD_SERVE4_PORT`, `BLOOD_SERVE4_CTX=262144`); serve8/serve16 are opt-in
  (`BLOOD_SERVE8_PORT`/`BLOOD_SERVE16_PORT`, :1271-1296). Requests opt into spec with `"spec": true`
  and may set `"spec_k"`; **a constrained (FSMM) lane never speculates** — "the verify path emits
  drafted tokens without the mask" (:975-977). Routes: `/health`, `/v1/models`, `/v1/completions`,
  `/v1/chat/completions` (:51-53).
- **Shim surface** — `prototype/shim.c` (alloc/copy/sgemm/gemv/kv_put/kv_attn/read_bench + NVRTC
  `bi_launch`) and `prototype/vendor/cuda/shim.c` (143 exports: `bi_res_*`, `bi_elem_*`,
  `bi_kv_put_b8/b64`, `bi_kv_snap_*`, `bi_kv_attn_batch_h32`, `bi_gemm_nvfp4_*`, `bi_gemv_nvfp4*`,
  `bi_embd_dequant`, `bi_a4_quantize`, `bi_loop_*`, …), bound in `vendor/cuda/sys.blood`/`cuda.blood`.
  Pack loading: `vendor/pack/pack.blood` reads the `BASALTMF` container; `glimmer_device.blood
  dev_load_all` (:168) uploads every NVFP4 group of the text model by its group-table offset
  (`glimmer_shapes.blood`: N_LAYER 52, EMBED 6656, FFN 19968, 32 q / 2 kv heads × 128, VOCAB_ROWS
  202112, WINDOW 2048); `dflash.*` tensors are currently **not** mapped anywhere — the engine ignores
  them today.

So D1's insertion point is precisely the `spec_draft`/`spec_draft_s` call in each arm; everything
downstream (tokens → verify batch → accept → take → ring restore → park) is reused unchanged.

## 2. (a) Candidate draft models vs the Glimmer 1.5 tokenizer

**Where the tokenizer lives.** There is no separate tokenizer file: the running config
(`$HOME/prodwt2/deploy/env.production`) names only `BLOOD_PACK=$HOME/basalt/models/
Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt`, and the tokenizer is **inside the pack** as `tokenizer/*`
sections — `tokenizer/vocab.json` (4,442,420 B, 202,048 entries), `tokenizer/merges.txt` (5,431,037 B,
439,802 lines), `tokenizer/tokenizer.json` (703 B: `{"model":"gpt2","vocab_size":202048,
"n_merges":439802, specials bos 200000 / eos 200001 / pad 200018, GPT-4o pre-tokenizer}`),
`token_type.json`, `chat_template.jinja` (`prototype/glimmer_tokens.blood:1-38`; the server loads it once
at startup — `/health` reports `"tokenizer":"loaded"`, `glimmer_serve4.blood:1451-1467`). So the
tokenizer is **GPT-2 byte-level BPE, vocab 202,048, GPT-4o pre-tokenizer, control ids 200000-202047**
(`VOCAB_SIZE=202048`, `MERGE_COUNT=439802`, `glimmer_tokens.blood:42-44`), and any draft must share
exactly these tables to be lossless.

| candidate | tokenizer match | size | available | verdict |
|---|---|---|---|---|
| **A. In-pack DFlash-2 assistant** (`dflash.*` in the prod pack; source release `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, Apache-2.0) | exact (shares the model's embedding + output head; mask token 201818 is a control id) | **1,870.2 MB**, 125 tensors | **local, in all 3 Glimmer packs** (`Muse-Glimmer-1.5-30B-NVFP4`, `-Unbound-NVFP4`, `Amuse-Glummer-30B-v1-NVFP4` — verified by reading each pack's `meta`); raw release downloadable from HF (1.87 GB; 1.2 TB free on host) | **primary — this is basalt's `--spec 16` drafter** |
| B. Generic 1-3B draft (Qwen3.x / Llama / SmolLM / …, incl. llama.cpp `--draft` GGUFs) | **no** — vocabs 128k/151k, different merges; Glimmer family has only the 30B (checked HF) | 2-8 GB | downloadable | rejected: embedding remap ≠ lossless, breaks the spec gates; `--draft` needs a same-vocab GGUF and only the full 30B GGUF exists |
| C. EAGLE-3-style hidden-state draft | would share the tokenizer but needs a **trained** draft head on target hidden states | ~1-2 GB | would have to train | rejected as a starting point — the in-pack DFlash *is* the trained hidden-state draft (taps layers 1/13/25/37/49 via `dflash.fc.0-4`, rank-256 selector) |
| D. TRT-LLM MTP / `DRAFT_TOKENS_EXTERNAL` | n/a (engine pattern, not a model) | — | — | reference pattern only: Glimmer 1.5 ships DFlash, not MTP; TRT-LLM's external-draft API is the same shape we are implementing in blood |
| E. Inkling-2-Mini DFlash2 (`Inkling-2-Mini-Uncensored-NVFP4-MX8-DFlash2.basalt`) | **no** (Inkling tokenizer; mask 200056, block 8) | 622 MB | local | reference implementation only |

**DFlash-2 geometry from the prod pack's `meta.gguf_kv`** (`museglimmer.dflash.*`):
`block_count 5`, `block_size 16`, `mask_token_id 201818`, `target_layers [1,13,25,37,49]`,
`conv_kernel 2`, `conv_group 16`, `selector_rank 256`, `selector_top_k 16`, `sliding_window 2048`,
32 q heads / 8 kv heads, key_length 128, ffn 19968, rope base 500000. Tensor inventory (125):
`dflash.fc.0..4` [6656,6656] NVFP4 (the tap projection, one column-block per tapped layer);
per block 0..4: `attn_q` [6656,4096], `attn_k`/`attn_v` [6656,1024], `attn_output` [4096,6656],
`ffn_gate`/`ffn_up` [6656,19968], `ffn_down` [19968,6656] (all NVFP4 + `.scale`), `attn_conv`/`ffn_conv`
BF16 [6656,1664] + `.base` [6656,2,2], norms BF16; `selector.hidden` BF16 [6656,256],
`selector.pred`/`selector.succ` BF16 [256,202048] (103.4 MB each). Semantics per basalt's
`docs/model-file/museglimmer.md`: five **non-causal** sliding-window layers whose attention and MLP sit
inside two-tap dynamic convolutions; a projection of the outputs of the five tapped model layers; a
low-rank (256) bilinear candidate selector with top-16; **no embedding or head of its own — it reads the
model's**; a draft is one block of 16 rows (the anchor token, then 15 mask tokens 201818), scored by
the model's head *before* the output multiplier and softcap. DFlash = block-diffusion drafting
(arXiv:2602.06036; block 16, 5-layer draft; reported up to 6.1× on Qwen3-8B, >2.5× vs EAGLE-3; vLLM
serves it via `--speculative-config` `method: "dflash"`).

**Reference implementations to mine (technique level, no code copying):** basalt
`src/models/museglimmer/drafter.{hpp,cpp}` + `batch_draft.cpp` + `spec/dflash2_block.hpp` — tap = residual
after layers 1/13/25/37/49, projected by that layer's `fc` block as the layer ends, summed, normed
(`hidden_norm`), then per drafter layer keyed (k_norm, RoPE) and valued into the session's ring at the
row's position; every row a window/chunk reads is committed; a rejected draft's row sits at a position the
next block writes before it attends (`draft_ring_cells = window + batch_rows`); drafts offered as a
best-first tree (`kTreeNodes=32`, selector chances as edge scores). Atlas (`repos/atlas-main-clone`)
adds the concurrency lesson: per-sequence propose is weight-read-bound and stream-lanes make it *worse*
(they re-read weights); only a B×γ-row batched propose pays (`docs/design/dflash2-batched-propose.md`),
with the parity bar = acceptance parity (mean accepted within ~0.5%) + greedy output identical.

## 3. (b) Integration design — where the draft forward slots into the blood engine

**Shape of the change:** a new `prototype/glimmer_dflash.blood` (weights + per-lane drafter state) plus a
draft-source switch in the three verify arms of `glimmer_lanes.blood`, behind
`BLOOD_SPEC_DRAFT=off|ngram|pack` (default **off** — byte-identical to main, per the R2 rules).

1. **Pack side.** Extend the group table (`glimmer_shapes.blood` pattern) with the 125 `dflash.*` groups
   and upload them in `dev_load_all` only when the flag is on (+1.87 GB resident). CPU gate: group
   offsets/sizes asserted against the pack `meta` (pure, like `pack_engine.blood`'s header test).
2. **Taps.** In `forward_looped_res4` / `forward_prefill` / `forward_prefill64`, after layers
   1, 13, 25, 37, 49, run the row block through `dflash.fc.j` (NVFP4 — `bi_gemm_nvfp4_p64/w4a16/…` over the
   batch, same kernels the prefill uses) and accumulate (`bi_elem_add*`); norm with `hidden_norm`
   (`bi_res_norm`). Commit k/v (with `k_norm`, RoPE base 500000 via `bi_res_qk64`-style rotation) into the
   lane's **drafter rings** with `bi_kv_put_b64` — a separate small `KvCache`-like struct, 5 layers ×
   fp16 k/v × `window+batch` cells × 8 kv-heads × 128 = **42.5 MB per lane** (170 MB at 4 lanes, 679 MB at
   16), windowed so it does not scale with ctx. Same "commit every read row" rule as basalt.
3. **Propose** (per decoding lane, inside the verify arm, before `spec_tokens`): embed the anchor + 15 ×
   mask 201818 from the model's `G_TOKEN_EMBD` (`bi_embd_dequant`, no embedding norm — the drafter was
   trained on plain rows), run the 5 non-causal drafter layers over the 16-row block — q/k/v/o and
   ffn via the NVFP4 GEMMs, attention over ring+block via `bi_kv_attn_batch_h32` (windowed, non-causal),
   the two-tap dynamic convolutions (kernel 2, group 16, BF16) via **one new small NVRTC kernel**
   (`bi_launch` path, like the existing `g_kernel_*`). Score rows 1..15 with the model's head `G_OUTPUT`
   (plain rows, before `OUT_MULT`/`LOGIT_CAP`) and the rank-256 bilinear selector
   (`sel_h` [256,6656] then `pred`/`succ` [vocab,256], BF16 — `bi_sgemm_at`) → **top-16 candidates per row
   with chances**; emit a chain of up to W=16 tokens (phase 1) — the existing `spec_tokens(FEED)` /
   `forward_prefill64` / `spec_accept` / `spec_take` / vsnap-restore path then verifies it in **one
   W-wide batch, unchanged**.
4. **KV-cache sharing.** The model's `kv0`/`kv1` are untouched by the drafter; only the verify writes
   model KV (batched put `pos..pos+vw-1`, `kv_vsnap_lane`/`kv_snap_restore_lane` for wrapped rings —
   `glimmer_kv.blood:1536/1584`). Draft (mask) rows live only in the drafter rings and are overwritten
   by the next block before it attends (basalt's `window + batch_rows` ring sizing) — no model-KV
   rollback needed beyond what `spec_take` + snap-restore already do. Selector chances enable the
   R2-B1 p-min analog (`BLOOD_SPEC_PMIN` on chances) and tree verify (basalt's `DraftTree`, 32 nodes)
   as phase 2.
5. **Memory budget on the 5090 (32.6 GB).** Today: pack ~19.3 GB resident + KV pair ~5.4 GB (262144 × 4
   lanes) + ~0.7 GB scratch ≈ 25.4 GB; comfy co-resident ~1.3 GB (824 MiB measured) → ~26.7 GB, ~5.9 GB
   headroom (RUNBOOK). With D1: +1.87 GB drafter weights + 0.17 GB rings (4 lanes) / 0.68 GB (16 lanes) +
   ~0.1 GB propose scratch → **~27.5 GB (4 lanes) / ~28.0 GB (16 lanes) incl. comfy → ≥4 GB headroom**.
   Fits. GPU-window rule unaffected: with systole stopped, free ≈ 32.6 − 1.3 ≈ 31 GB ≥ 19500 MiB.
   Watch item: W=16 verify OOM'd at the 262k gate (zz_s34, cuda tag 3) — keep `spec_w_clamp` and re-arm
   that gate with the drafter on. FSMM lanes keep the "never speculate" rule (`glimmer_serve4.blood:975`).
6. **Lanes.** Propose is per-decoding-lane inside the chunk slot the verify already owns
   (`BLOOD_SPEC_ALWAYS` lets a verify take the slot every step). For serve8/16, phase 2 should batch
   proposes B×γ rows across lanes (atlas's `run_batched_layer_stage` lesson: per-lane proposes re-read
   the 1.87 GB and lose at concurrency; one batched read wins). Propose cost bound on the 5090:
   1.87 GB at ~1.0-1.3 TB/s effective ≈ **1.5-1.9 ms per lane**, plus selector ~0.2-0.4 GB → well under
   the ~20 ms step; a verify+propose iteration stays ~t_step + t_verify.

## 4. (c) Expected acceptance / tok-s gain vs our measured n-gram curve

Model: with `SPEC_ALWAYS+FEED`, each iteration = one W-wide verify chunk + the step, yielding `take`
tokens; `tok/s = take / (t_step + t_verify)`. For a chain draft of K positions with per-position
agreement p, `E[take] = Σ_{i<K} p^i`.

Measured anchors (main 50f9583, prod flags K=16 W=16 ALWAYS FEED):

| ctx | n-gram take | tok/s | t_iter | implied p |
|---|---|---|---|---|
| 458 (periodic bench) | 6.76 (s54: verifies=33 accepted=223) | 141-142 | 47.6 ms | ~0.83 |
| 1158-2158 | 1.5-2.37 (s44: 1.51; s47: 2.37) | 44.4 off / 55.8-64.2 on | 37-42 ms | ~0.35-0.5 |
| general bench workloads | ~1.1 (w8a16_results_v2: 54-62 tok/s) | ~48-58 | — | ~0.1-0.2 |
| eager (spec off) | 1 | 44-50 | ~20-22 ms | — |

basalt, same pack, `--spec 16` (DFlash): decode **299.6/392.2 tok/s @1k/4k**; on the 2158-token
repetitive bench **373 tok/s**, `decode_windows=44`, `window_tokens=253` (~5.75 tok/window),
`draft_n=154 accepted=115` → **75% node acceptance** (w8a16_results_v2.md:202-223); prefill
12,322/12,154 tps. Root cause of our long-ctx collapse (s44, per WORKPLAN-R2 Part 0): f16 chunk-attention
numerics in **prefill** write degraded KV (span-dependent, starts ~1k ctx, before the 2048 ring wraps);
fp32 verify and i16 rings were tested and refuted — basalt avoids it with fp32 full-context attention.

Projections for D1 (chain verify, W=16):

- **458-1k ctx, general text**: n-gram take ~1.1-2 (a loss vs eager at 47 ms/iter); DFlash at p≈0.75 →
  E[take] ≈ 4-6 (correlated block drafts can run higher) → **~85-125 tok/s**, i.e. **~1.8-2.5× the eager
  step** and a large win over n-gram on non-repetitive text. On the periodic 458 bench n-gram already
  gets 6.76 → 142, so D1 there is roughly neutral-to-better (take up to ~12 if drafts are correlated).
- **2158 ctx**: gated on R2-B3 (`BLOOD_ATTN_PREFILL_F32`): without it the verify rows flip argmax
  regardless of drafter quality (our p≈0.35-0.5 is a KV-numerics artifact, not draft quality). With B3,
  p→~0.75 → take 4-6 → **~95-160 tok/s vs 56.5 today**. This is the +0.5-acceptance @2158 merge gate the
  workplan sets.
- **Toward basalt's 257-392**: needs the phase-2 items — tree verify (basalt keeps 5.75 tok/window vs a
  chain's ~4-6), batched B×γ propose at concurrency, and the B3/A2 verify-cost cuts. D1-chain alone is the
  biggest single lever but not the whole gap; the gap is acceptance *and* verify cost.

## 5. (d) Implementation plan with gate arms

Rules of engagement (unchanged from PR #84/#91): env flag default OFF, defaults byte-identical to main;
zz gate arm + served A/B per change; merge only on verifiable margin (≥5% prefill/decode tok/s, or spec
acceptance +0.5 @2158, or VRAM −10%/lane); GPU windows are the user's (stop systole-muse, ≥19500 MiB
free, never kill comfy pid 1064000, restore after); agents may run `blood check`/`blood build` only.

1. **Scaffold + pack table** — `glimmer_shapes.blood` dflash group table; `dev_load_all` uploads
   `dflash.*` only under `BLOOD_SPEC_DRAFT=pack`. Gate `zz_r2d0` (CPU, pure): group offsets/bytes
   asserted against the pack `meta` for the prod pack; flag-off path byte-identical (depth-0 arm).
2. **Taps + drafter rings** — hooks after layers [1,13,25,37,49] in the three forwards; per-lane rings
   (window+16 cells, fp16). Gate `zz_r2d1`: CPU pure offset/shape asserts; GPU arm: tap product vs a
   `pack_ref.py`-style numpy oracle on golden vectors — run the **amplified** harness too (LOOP_SPEC.md's
   trap: a misplaced tap hides under fp32 noise otherwise).
3. **Propose block** — `glimmer_dflash.blood`: 16-row block (anchor + 15×201818), 5 non-causal layers,
   new conv + selector-topk NVRTC kernels, head scoring before mult/softcap. Gate `zz_r2d2`: CPU —
   conv/selector vs numpy golden; GPU — draft tokens+chances vs **basalt's drafter on the same prompt**
   (basalt as oracle; parity bar: acceptance parity within ~0.5% + greedy output identical, per the
   atlas batched-propose gate).
4. **Verify wiring** — draft-source switch in the three arms of `glimmer_lanes.blood`; everything
   downstream unchanged. Gates: `zz_r2d3` g1 token-identical vs spec-off greedy at 458/2158/16k
   (losslessness, zz_s36-style); g2 `BLOOD_SPEC_PMIN=0` token-identical to n-gram arm when fed the same
   draft (pure CPU); g3 served A/B — acceptance + tok/s @458/2158/16k, 4-lane aggregate, quick_eval
   24/24; merge gate ≥5% tok/s or +0.5 acceptance @2158. Served VRAM arm at 262k/4 lanes (W=16 OOM
   history, zz_s34 re-arm) + 16-lane capacity arm.
5. **Phase 2 (separate PRs)** — p-min on selector chances (`BLOOD_SPEC_PMIN`, the llama.cpp
   `--draft-p-min` analog); tree verify (DraftTree ≤32 nodes); batched B×γ propose for serve8/16;
   ordering: land R2-B3 (fp32 prefill attention) with or before D1 so the 2158-ctx gate is meaningful.

## 6. Sources

- `docs/WORKPLAN-R2.md` on `vibe/workplan-r2` (PR #91), Batch R2-D item D1; repo `origin/main` 50f9583:
  `prototype/glimmer_draft.blood`, `glimmer_timing.blood`, `glimmer_lanes.blood`, `glimmer_serve4.blood`,
  `glimmer_kv.blood`, `glimmer_resident.blood`, `glimmer_prefill64.blood`, `glimmer_shapes.blood`,
  `glimmer_device.blood`, `glimmer_tokens.blood`, `prototype/shim.c`, `prototype/vendor/cuda/shim.c`,
  `prototype/vendor/pack/pack.blood`, `docs/PACK-FORMAT.md`, `deploy/env.production`, `deploy/RUNBOOK.md`.
- Host (host): `$HOME/prodwt2/deploy/env.production`; pack `meta` of
  `$HOME/basalt/models/{Muse-Glimmer-1.5-30B-NVFP4, Muse-Glimmer-1.5-30B-Unbound-NVFP4,
  Amuse-Glummer-30B-v1-NVFP4, Inkling-2-Mini-Uncensored-NVFP4-MX8-DFlash2}.basalt` (dflash tensor
  inventory + `museglimmer.dflash.*`); s43/s47/s54/s44 log dirs; `w8a16_results_v2.md` (basalt 299.6/392.2
  tok/s, 373 tok/s @2158 @75%, config `--spec 16`).
- basalt distro/source: `basalt-v0.10.0-linux-x64/docs/model-file/museglimmer.md` (drafter semantics,
  `--spec` default 16 with a drafter); `repos/basalt/src/models/museglimmer/drafter.{hpp,cpp}`,
  `batch_draft.cpp`, `spec/dflash2_block.hpp`; atlas `repos/atlas-main-clone/docs/design/
  dflash2-batched-propose.md` (batched-propose lesson + parity bar).
- Web: HF `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (Apache-2.0; vLLM `--speculative-config`
  `method:"dflash"`, block 16); DFlash paper arXiv:2602.06036; HF `meta-models` Glimmer family = 30B only.
