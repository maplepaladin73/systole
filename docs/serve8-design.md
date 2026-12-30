# serve8 design: eight request lanes through one decode step (one weight read per step for 8 requests)

Branch `vibe/serve8`, pre-code/skeleton behind `BLOOD_SERVE8=1` (default OFF). Read with
`prototype/glimmer_serve4.blood`, `glimmer_lanes.blood`, `glimmer_kv.blood`,
`glimmer_resident.blood`, and the merged kernel gate `zz_s18_w8a16.blood`.

## 1. Why 8 lanes, and why now

The four-lane server (`glimmer_serve4.blood`) serves ~48 tok/s single-stream and ~164 tok/s aggregate
at 4 lanes; a decode step is weight-read bound: every projection of every layer reads the whole
weight matrix once per step (`gemm_nvfp4_w4a16`, 4 lanes in the 4 N-columns of the mma), so 4
requests share one read. The eight-lane W4A16 kernel `gemm_nvfp4_w8a16` (PR #68, merged; gate
`zz_s18_w8a16` PASS: parity 6.87e-5 vs bound 0.05, 8/8 lanes, ~1.26 TB/s, 1.58x two w4a16 launches,
bit-identical to w4 at all engine shapes per `zz_s25`) puts **8 lanes in the 8 N-columns of one
mma tile**, so one weight read serves 8 requests. With only 4 live columns there is no saving —
which is exactly why the 4-lane wiring (PRs #69/#74, drafts) was parked: it buys nothing and its
end-to-end parity failure (a non-deterministic ~9.5 logit divergence, root cause never isolated;
`zz_s25`/`zz_s26` proved the kernel itself bit-identical everywhere) is not worth chasing at 4
lanes. The saving needs all 8 columns live, i.e. an 8-lane serve: **serve8**.

Expected effect (to be measured in the GPU window): the 8-lane step halves weight traffic per
request — per step, one w8a16 launch reads the weight matrix once where two 4-lane steps read it
twice (~11.7 GB per step, see §5) — so the weight-bound portion of the step roughly halves at
8 live lanes; kernel-level the w8a16 launch measured 1.58x the two-launch path. Single-stream
throughput is unchanged (serve8 is an aggregate/8-concurrent-clients play, not a single-stream one).

## 2. KV memory layout for 8 lanes

Layout is unchanged per lane; only the lane count changes. From `glimmer_kv.blood`:

- Global layers (13 of 52: layers 3, 7, ..., 51 — `is_window(l) == false`) hold the full context in
  **NVFP4**: 256 code bytes + 32 E4M3 scale bytes = **288 B/position/layer** (int8 would be 528).
- Windowed layers (39) hold the 2048-position ring in int8: **528 B/position/layer**.
- The serving **pair** is two caches: `kv0` = all 52 layers x N lanes, `kv1` = core layers
  18..34 (CORE_START..CORE_END) x N lanes, because pass 0 and the coda write a layer once and the
  core overwrites the same slot every loop step. New constructor `kv_new_lanes_fp4(lanes, cap)`
  generalizes `kv_new_four_lane_fp4` (which now delegates with 4); `kv_new_eight_lane_fp4(cap)`
  is the 8-lane entry.

Bytes at 262144 context (asserted in gate `zz_s28_serve8.blood` against `kv_range_bytes_kind`):

| quantity | per lane | x4 lanes | x8 lanes |
|---|---|---|---|
| kv0 (52 layers) | 1,023,639,552 B (0.953 GiB) | 3.81 GiB | 7.63 GiB |
| kv1 (core 18..34) | 314,966,016 B (0.293 GiB) | 1.17 GiB | 2.35 GiB |
| **pair total** | 1,338,605,568 B | **4.99 GiB (5.35 GB)** | **9.97 GiB (10.71 GB)** |

At 131072 context the pair is 5.58 GB at 8 lanes; at 65536 it is 3.01 GB. Per-lane scratch
(q/out/part/part8/kv/snap) is ~26.6 MB a lane (~0.2 GiB for 8); the chunk-64 `part64` buffer is
lazily allocated at ~181 MB per cache when a 64-position chunk runs.

### Does a second KV pair fit on the 32.6 GB 5090?

Resident set of an 8-lane serve, at 262144:

| item | bytes |
|---|---|
| weights (codes+scales, uploaded once) | ~17.1 GB |
| KV pair, 8 lanes @ 262144 | 10.71 GB |
| per-lane scratch x8 + part64 (lazy) | ~0.6 GB |
| 8 x Res activation sets (~6.5 MB each, incl. 5.5 MB norms) | ~0.05 GB |
| Dev scratch, adapter (RunW), prefix pool, chunk scratch | ~0.1 GB |
| **total** | **~28.6 GB** |

Against the 32.6 GB card: **fits with the card to itself (~4 GB headroom), but NOT alongside
comfy's ~8.1 GB** (~36.7 GB needed). That matches the PR #69 note that even the 4-lane 262K
gate OOMs with comfy at 8.1 GB (4-lane total ~22.8 GB + 8.1 = 30.9 GB, only ~1.7 GB headroom).
So serve8's context cap is configurable: `BLOOD_SERVE8_CTX` (default 262144; `serve8_ctx()` in
`glimmer_timing.blood`). With ~8 GB co-resident, run 8 lanes at **131072** (~23.3 GB total,
~1.5 GB headroom with comfy) or 65536 (~20.8 GB, ~4 GB headroom). At full 262144, run the
window with comfy off that GPU.

## 3. Scheduler changes (glimmer_lanes.blood)

- `LANES8 = 8`; `Pace.timing` widened to `[PhaseTime; 8]` and `pace_new`/`pace_admit` to 8
  entries (the 4-lane loops index 0..4 of the same arrays — 4-lane behavior unchanged).
- New `batch_step_duty8`: the same chunk policy as `batch_step_duty` (one chunk per iteration,
  least-recently-served pick, same duty gate, same spec-verify arm, same `BLOOD_SKIP_IDLE_STEP` rule),
  over 8 slots, then one step for all 8 lanes. Parked lanes replay their last position
  (idempotent), exactly as the 4-lane step does today.
- `lanes_live(slots)` counts non-Empty slots; `w8_step_dispatch(enabled, live)` is the pure
  dispatch predicate (CPU-tested in zz_s28).

## 4. The step: w8a16 only when all 8 columns are live

`batch_step_duty8`'s step:

- **8 lanes live and `BLOOD_SERVE8=on`** → `forward_looped_res_l8` (glimmer_resident.blood): pass 0,
  entry, core+coda, head exactly as `forward_looped_res4`, but every projection — the five per
  layer plus the 202112-row head — is **one** `gemm_nvfp4_w8a16` launch through
  `dev_matvec_into_l8`, with all eight columns live: 8 real activations in, 8 real lane outputs out.
  Unlike the parked PR #69 wiring there is **no `w8y` idle-column scratch and no x aliasing** —
  columns 4..7 are lanes 4..7.
- **otherwise** → the **EXACT stock 4-lane path over just the live lanes**: one
  `forward_looped_res4` per half (slots 0..3, 4..7) that holds at least one live lane
  (`half_live` / `fallback_calls`, pure and CPU-gated in zz_s28). Lanes 0..3 run on the cache
  itself — byte-identical to main's `forward_looped_res4` at that live count — and lanes 4..7 run
  through `kv_view4(kv, 4, 5, 6, 7)`, a four-lane *view* of the eight-lane cache, so the stock
  call's `kv_put_dev4`/`kv_attend_dev4` (which address the passed cache's lanes 0..3) land on rows
  4..7 with those lanes' own scratch. A half with no live lane is not run at all, so **a single
  live lane costs exactly one shipped w4a16 step** — the 4-lane server's own cost at that live
  count — and the w8a16 kernel is still never dispatched with idle columns.

  The first skeleton's fallback ran both halves unconditionally *and* passed the eight-lane cache
  to both, so the second half's `kv_put_dev4` wrote lanes 0..3 again: parked lanes replayed
  (token 0 at position 0) over live rows, and lanes 4..7's writes clobbered rows 0..3 while their
  attention read rows 0..3. That cross-contamination — not the l8 path — is the root cause of
  the s28 window's concurrency-8 eval failures (20/24, parse-level): any iteration with <8 live
  lanes (ramp-up, retirement drain) corrupted KV rows that attention never re-reads cleanly.
  Gate zz_s29 proves both sides at engine shapes: l8 vs the two fixed 4-lane calls vs the
  single-lane reference, logits lane by lane.

What stays at 4-lane width inside the l8 step (issued twice, over lanes 0..3 and 4..7): `res_norm4`,
`res_qk4`, `res_copy4`, `res_gate4`, `elem_add4`, `elem_silu4`, the LoRA `*_l4` halves,
`loop_entry_l4`, `loop_mixer_l4`, and the KV put/attend through the lane-offset forms
`kv_put_dev4_at` / `kv_attend_dev4_at` (lane0 = 0 and 4 — `kv_put_dev4`/`kv_attend_dev4` delegate
with lane0=0, so the 4-lane path is byte-identical). These launches read no weights, so issuing
them twice costs launch overhead only; all of the weight saving is in the projections.
`BLOOD_SERVE8_ELEM8=on` (default off) instead issues each elementwise site that has an eight-lane
kernel — `res_norm8`, `res_qk8`, `res_copy8`, `res_gate8`, `elem_add8`, `elem_silu8`,
`loop_entry_l8`, `loop_mixer_l8` — once per site (`layer_res_l8`/`forward_looped_res_l8`'s
trailing `elem8` parameter). Those kernels are bit-identical per lane to the four-lane pair
(zz_s7m), so this halves the elementwise launch count with no numerical change; zz_s29 prints
what it saves a step. KV put/attend and LoRA stay at their four-lane forms (no eight-lane-lane
kernel exists). `layer_res_l8` mirrors `layer_res4` line for line. `forward_looped_res_l8` is
**eager only** (no StepMode/graph): the 8-lane step-graph capture/replay (8.56) is a follow-up; the
server runs eager steps today.

## 5. Weight-read bytes per step (printed by the gate)

NVFP4 weight read of a rows x cols tensor = rows*(cols/2 + cols/16) bytes (codes + scales):

- a layer's five projections (qgkv 8704x6656, attn-out 6656x4096, ffn gate/up 19968x6656,
  ffn down 6656x19968): ~212.5 MB; the head 202112x6656: ~672.6 MB;
- **one step reads ~11.7 GB of weights**: 8-lane = one w8a16 per projection (~11.7 GB once);
  two 4-lane steps = ~23.4 GB; single-lane = 8x. Gate zz_s28 prints both numbers.

## 6. HTTP / queueing changes (glimmer_serve4.blood, main.blood) — all behind BLOOD_SERVE8

- Entry: `BLOOD_SERVE8_PORT=<port>` selects `glimmer.serve8(port)` (main.blood), alongside the
  existing `BLOOD_SERVE_PORT` / `BLOOD_SERVE4_PORT`. `serve4`/`serve8` are thin wrappers over one
  `serve_lanes(port, lanes)`; at lanes=4 the path is the shipped one (same functions, same order,
  same replies — `decide4` gained trailing defaulted params `max_lanes = LANES4, ctx = KV_CONTEXT`,
  so all existing tests and the 4-lane server are unchanged).
- Admission: up to 8 lanes; the 503 ("all 8 lanes are busy") and `/health` `lanes_busy`/
  `lanes_free` use `max_lanes`; the prompt+max_tokens context check uses the cap (`ctx`).
- `BLOOD_SERVE8=1` (on/1/true/yes; default OFF) gates the whole path; with it off, `serve8`'s steps
  fall back to the two-4-lane-halves path and the server behaves as a 4-lane-width-8-slot server.
- `BLOOD_SERVE8_CTX=<cap>` sets the KV context cap for the 8-lane pair (see §2).
- Streaming, stops, chat envelopes, prefix pool, duty-cycle rate: unchanged, now over 8 lanes.

## 7. Files changed on this branch

- `prototype/glimmer_timing.blood` — `serve8_on()`, `serve8_ctx()` (BLOOD_SERVE8 / BLOOD_SERVE8_CTX),
  `serve8_elem8_on()` (BLOOD_SERVE8_ELEM8, default off).
- `prototype/glimmer_kv.blood` — `kv_new_lanes_fp4` / `kv_new_eight_lane_fp4`; `kv_put_dev4_at` /
  `kv_attend_dev4_at` lane-offset forms (`kv_put_dev4`/`kv_attend_dev4` delegate with lane0=0);
  `kv_view4` — a four-lane view of a wider cache, which is what lets the *stock* four-lane call
  address rows 4..7.
- `prototype/glimmer_lanes.blood` — `LANES8`, `Pace` arrays at 8, `lanes_live`, `w8_step_dispatch`,
  `half_live` / `fallback_calls` (the fallback plan, pure), `batch_step_duty8` (chunk policy widened,
  step dispatch per §4: l8 iff serve8 on and 8 live, else one stock `forward_looped_res4` per live half
  on its own KV rows).
- `prototype/glimmer_resident.blood` — `dev_matvec_into_l8` (one w8a16, all columns live),
  `layer_res_l8`, `LogitsL8`, `forward_looped_res_l8` (eager, trailing `elem8` parameter for the
  `*_8` elementwise kernels). (Names carry `_l8` = lanes: `dev_matvec_into8`/`layer_res8` are the
  prefill 8-position functions.)
- `prototype/glimmer_serve4.blood` — `decide4`/`admit4` trailing `max_lanes`/`ctx` params;
  `serve_lanes(port, lanes)` with `serve4`/`serve8` wrappers; 8-lane KV pair + cap; step dispatch.
- `prototype/main.blood` — `BLOOD_SERVE8_PORT` entry.
- `prototype/zz_s28_serve8.blood` — dispatch + fallback-plan truth tables (CPU), KV budget (CPU),
  toy w8a16-vs-two-w4a16 step (GPU).
- `prototype/zz_s29_serve8_engine.blood` — engine-shape gate (needs BLOOD_PACK): l8 vs two 4-lane
  steps (views) vs single-lane reference, logits lane by lane over the 202112-row output, plus the
  elem8 parity and the per-phase / per-step timing breakdown (below).
- `docs/serve8-design.md` — this doc.

No vendor/shim.c change: the w8a16 kernel is already merged (PR #68); serve8 reuses the existing
4-lane elementwise kernels at width 4 and adds no new device kernels.

## 8. Gate and GPU-window validation

Gates `prototype/zz_s28_serve8.blood` and `prototype/zz_s29_serve8_engine.blood` (both pass
`blood check`; CPU arms run anywhere):

`zz_s28_serve8.blood`:
1. CPU: `w8_step_dispatch` truth table + `lanes_live`; the fallback plan `half_live` /
   `fallback_calls` (0 live → 0 steps, one live lane → exactly 1 stock w4a16 step, live lanes
   spanning both halves → 2).
2. CPU: KV budget at 262144 asserted against `kv_range_bytes_kind` (per-lane 1,023,639,552 B full +
   314,966,016 B core; pair 8 lanes = 10,708,844,544 B).
3. GPU (run with `BLOOD_SERVE8=1`): toy 8-lane step — one `gemm_nvfp4_w8a16` vs two
   `gemm_nvfp4_w4a16` at 64x512 — worst |d| <= 0.05 per lane, argmax 8/8, and per-step
   weight-read bytes printed for the toy shape and the engine shapes.

`zz_s29_serve8_engine.blood` (GPU, needs `BLOOD_PACK`): real weights, real KV at a small cap
(2048), eight lanes prefilled by the single-lane path into each arm's own pair, then ONE decode
step per arm and the logits compared **lane by lane over the whole 202112-row output**:
4. arm A `forward_looped_res_l8` (elem4) vs arm B the two stock `forward_looped_res4` calls (lanes
   0..3 on the cache, 4..7 through `kv_view4`) — worst |d| <= 0.05, argmax 8/8 (expected ~1e-4);
5. arm A vs arm D (l8 with elem8) — worst |d| <= 0.05, argmax 8/8 (expected ~0);
6. both batched arms vs arm C, the single-lane reference per lane — printed, bounded at the
   batch-noise scale 0.28;
7. timing: S29_STEPS=5 decode steps per kind, printed as ms/step for l8-elem4, l8-elem8 and the
   two-4-lane fallback, plus the recorded per-phase breakdown (pass 0/entry/core/coda/head) of one
   l8 step and of the fallback — the step-time answer: only the projections shrink with w8a16;
   elementwise/KV/launch overhead is paid in full in every arm, and elem8 halves the elementwise
   launch count inside the l8 step.

Exact validation steps in a GPU window (do NOT run while comfy/basalt hold the card unless you
pick a cap that fits, §2):

```sh
cd prototype
export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood check                                    # must print: ok: check
# 1. the serve8 dispatch/fallback gate (CPU arms + toy GPU step):
BLOOD_SERVE8=1 blood test zz_s28_serve8.blood --release --show-output
#    grep: 'SERVE8_TOY worst=... agree=8 ...', 'weight-read bytes per step, engine: ...',
#          and the fallback-plan test passing
# 2. the engine-shape gate (needs the pack):
BLOOD_SERVE8=1 BLOOD_PACK=<pack> blood test zz_s29_serve8_engine.blood --release --show-output
#    grep: 'SERVE8_ENGINE worst_l8_vs_4lane=... agree=8 ...'  (bound 0.05, expect ~1e-4)
#          'SERVE8_STEP ... l8_elem4_ms=... l8_elem8_ms=... fallback_2x4_ms=...'
#          'l8 phases (ms...)' / 'fallback phases (ms...)' / 'lane i: |d| ...'
# 3. build the server binary:
blood build blood_inference.main --release      # must print: ok: built
# 4. server smoke + rate (ctx capped to fit beside a co-resident workload):
#    BLOOD_SERVE8=1 BLOOD_SERVE8_CTX=65536 BLOOD_SERVE8_PORT=8012 BLOOD_PACK=<pack> \
#      ./blood_inference   -> GET /health (lanes_free:8), 9th request gets 503 naming 8 busy;
#      single-stream bench should be back at the 4-lane server's ~48 tok/s (one stock step per
#      iteration at 1 live lane), 8-lane aggregate ~2x the 4-lane aggregate per step.
#    With BLOOD_SERVE8_ELEM8=1 the 8-lane step's elementwise issues once per site (zz_s29's
#    elem8_saving_ms says what that is worth).
```

Env vars: `BLOOD_SERVE8=1` (gate/server flag, default OFF), `BLOOD_SERVE8_PORT` (entry),
`BLOOD_SERVE8_CTX` (KV cap, default 262144; use 65536/131072 when ~8 GB is co-resident),
`BLOOD_SERVE8_ELEM8=on` (eight-lane elementwise kernels inside the l8 step, default OFF),
`BLOOD_PACK` (model pack). Grep the gate output for `SERVE8_TOY`, `SERVE8_ENGINE`, `SERVE8_STEP`,
`weight-read bytes per step`, and the KV line `serving pair 4 lanes ... 8 lanes ...`.

## 9. Open items / risks

- The s28 window's concurrency-8 eval failures (20/24) are root-caused on this branch: the skeleton's
  fallback passed the eight-lane cache to both four-lane halves, so the second half wrote and read
  KV lanes 0..3 — parked replays clobbered live rows at position 0 and lanes 4..7 cross-read rows
  0..3. Fixed by running each half on its own rows (`kv_view4` for 4..7) and skipping halves with no
  live lane; zz_s29 asserts l8 == two 4-lane calls == (within batch noise) the single-lane
  reference at engine shapes. The parked PR #69/#74 ~9.5 divergence is a different wiring (idle
  columns into `w8y` scratch at 4 lanes); this branch never dispatches w8a16 with idle columns.
- 8-lane step-graph capture/replay (8.56) is not wired; serve8 runs eager steps (as serve4 does).
- Step time at 8 live lanes: only the projections shrink with w8a16 (kernel-level ~1.58x for two
  w4a16 launches); the elementwise/KV/launch overhead is paid in full in the l8 step too, so the
  whole step does not scale by 1.58x. `BLOOD_SERVE8_ELEM8=on` halves the elementwise launch count
  inside the l8 step (bit-identical per zz_s7m); zz_s29 prints the per-phase breakdown and the
  measured saving so the flag's worth is a number, not a guess.
- Attention at 8 lanes: two `kv_attend_dev4_at` calls (lanes 0..3, 4..7) — attention reads no
  weights; an eight-lane-lane attend kernel is a possible later win, not needed for the
  weight-read saving.
- With <8 live lanes the fallback costs one weight read per live half (1 call at <=4 live lanes
  in one half, 2 when live lanes span both halves) — serve8 remains a perf mode for 8 concurrent
  requests, and at any lower live count it is now exactly the shipped 4-lane cost, never more.
