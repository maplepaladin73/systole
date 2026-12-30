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
- **otherwise** → the untouched 4-lane path: `forward_looped_res4` run as two halves (lanes
  0..3, then 4..7), i.e. two `gemm_nvfp4_w4a16` reads per step — exactly what 8 requests cost on
  the shipped server today. The w8a16 kernel is therefore never dispatched with idle columns, which
  sidesteps the un-diagnosed PR #69 race entirely at <8 lanes.

What stays at 4-lane width (issued twice, over lanes 0..3 and 4..7): `res_norm4`, `res_qk4`,
`res_copy4`, `res_gate4`, `elem_add4`, `elem_silu4`, the LoRA `*_l4` halves, `loop_entry_l4`,
`loop_mixer_l4`, and the KV put/attend through the new lane-offset forms `kv_put_dev4_at` /
`kv_attend_dev4_at` (lane0 = 0 and 4 — `kv_put_dev4`/`kv_attend_dev4` now delegate with lane0=0,
so the 4-lane path is byte-identical). These launches read no weights, so issuing them twice
costs launch overhead only; all of the saving is in the projections. `layer_res_l8` mirrors
`layer_res4` line for line. `forward_looped_res_l8` is **eager only** (no StepMode/graph): the
8-lane step-graph capture/replay (8.56) is a follow-up; the server runs eager steps today.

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

- `prototype/glimmer_timing.blood` — `serve8_on()`, `serve8_ctx()` (BLOOD_SERVE8 / BLOOD_SERVE8_CTX).
- `prototype/glimmer_kv.blood` — `kv_new_lanes_fp4` / `kv_new_eight_lane_fp4`; `kv_put_dev4_at` /
  `kv_attend_dev4_at` lane-offset forms (`kv_put_dev4`/`kv_attend_dev4` delegate with lane0=0).
- `prototype/glimmer_lanes.blood` — `LANES8`, `Pace` arrays at 8, `lanes_live`,
  `w8_step_dispatch`, `batch_step_duty8` (chunk policy widened, step dispatch per §4).
- `prototype/glimmer_resident.blood` — `dev_matvec_into_l8` (one w8a16, all columns live),
  `layer_res_l8`, `LogitsL8`, `forward_looped_res_l8` (eager). (Names carry `_l8` = lanes:
  `dev_matvec_into8`/`layer_res8` are the prefill 8-position functions.)
- `prototype/glimmer_serve4.blood` — `decide4`/`admit4` trailing `max_lanes`/`ctx` params;
  `serve_lanes(port, lanes)` with `serve4`/`serve8` wrappers; 8-lane KV pair + cap; step dispatch.
- `prototype/main.blood` — `BLOOD_SERVE8_PORT` entry.
- `prototype/zz_s28_serve8.blood` — the gate (below).
- `docs/serve8-design.md` — this doc.

No vendor/shim.c change: the w8a16 kernel is already merged (PR #68); serve8 reuses the existing
4-lane elementwise kernels at width 4 and adds no new device kernels.

## 8. Gate and GPU-window validation

Gate `prototype/zz_s28_serve8.blood` (passes `blood check`; CPU arms run anywhere):

1. CPU: `w8_step_dispatch` truth table + `lanes_live` on 8 slots.
2. CPU: KV budget at 262144 asserted against `kv_range_bytes_kind` (per-lane 1,023,639,552 B full +
   314,966,016 B core; pair 8 lanes = 10,708,844,544 B).
3. GPU (run with `BLOOD_SERVE8=1`): toy 8-lane step — one `gemm_nvfp4_w8a16` vs two
   `gemm_nvfp4_w4a16` at 64x512 — worst |d| <= 0.05 per lane, argmax 8/8, and per-step
   weight-read bytes printed for the toy shape and the engine shapes.

Exact validation steps in a GPU window (do NOT run while comfy/basalt hold the card unless you
pick a cap that fits, §2):

```sh
cd prototype
export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood check                                    # must print: ok: check
# 1. the serve8 gate (CPU arms + toy GPU step):
BLOOD_SERVE8=1 blood test zz_s28_serve8.blood --release --show-output
#    grep: 'SERVE8_TOY worst=... agree=8 ...'  and  'weight-read bytes per step, engine: 8-lane ... = ... B; two 4-lane steps = ... B'
# 2. build the server binary:
blood build blood_inference.main --release      # must print: ok: built
# 3. end-to-end serve8 parity + rate (follow-up gate, needs BLOOD_PACK): 8 lanes x short prompts
#    through serve8 vs the 4-lane server, same prompts -- logits parity per lane and tok/s aggregate.
#    Server smoke: BLOOD_SERVE8=1 BLOOD_SERVE8_CTX=65536 BLOOD_SERVE8_PORT=8012 BLOOD_PACK=<pack> \
#      ./blood_inference   -> then GET /health (lanes_free:8), 9th request gets 503 naming 8 busy.
```

Env vars: `BLOOD_SERVE8=1` (gate/server flag, default OFF), `BLOOD_SERVE8_PORT` (entry),
`BLOOD_SERVE8_CTX` (KV cap, default 262144; use 65536/131072 when ~8 GB is co-resident),
`BLOOD_PACK` (model pack). Grep the gate output for `SERVE8_TOY`, `weight-read bytes per step`,
and the KV line `serving pair 4 lanes ... 8 lanes ...`.

## 9. Open items / risks

- The PR #69/#74 wired-4-lane race (~9.5 logit divergence, non-deterministic) was never root-caused;
  serve8 only dispatches w8a16 with 8 live columns and never mixes kernels inside one step, but the
  first 8-lane end-to-end run should still parity-check `forward_looped_res_l8` against two
  `forward_looped_res4` halves on pack shapes before perf claims (extend zz_s28 or a zz_s29).
- 8-lane step-graph capture/replay (8.56) is not wired; serve8 runs eager steps (as serve4 does).
- With <8 live lanes the fallback costs two weight reads per step — serve8 is a perf mode for
  8 concurrent requests, a correctness fallback otherwise.
- Attention at 8 lanes: two `kv_attend_dev4_at` calls (lanes 0..3, 4..7) — attention reads no
  weights; batching them into one 8-lane launch is a possible later win, not needed for the
  weight-read saving.
