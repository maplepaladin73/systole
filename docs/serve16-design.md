# serve16 design: sixteen request lanes through two eight-lane decode steps (WORKPLAN 4.2)

Branch `vibe/serve16`, behind `BLOOD_SERVE16=1` (default OFF), enabled by the paged KV merged in
PR #88 (`BLOOD_KV_PAGED=1`, -5.0 GB at 262144 for 8 lanes): with paged global layers, a lane's KV
blocks allocate on first touch, so 16 lanes at the full 262144 context fit where the unpaged
21.4 GB pair could not. Read with `prototype/glimmer_serve4.blood` (`serve_lanes` at width 16),
`glimmer_lanes.blood` (`batch_step_duty16`), `glimmer_kv.blood` (`kv_view8`), and the gate
`zz_s48_serve16.blood`. serve8's design is `docs/serve8-design.md`; this is serve8 generalized.

## 1. The step: two duty8 halves, not a duty16 kernel

There is no 16-column mma kernel; the widest is `gemm_nvfp4_w8a16` (8 lanes in the 8 N-columns).
So the 16-lane step **reuses the two-halves approach** serve8's fallback already uses for its
second half: with `BLOOD_SERVE16=on` and all sixteen lanes live, one iteration runs TWO
`forward_looped_res_l8` calls -- slots 0..7 on the cache's own KV lanes 0..7, slots 8..15 through
`kv_view8(kv, 8..15)` so that call's lane-0..7 accesses land on rows 8..15. Each half's every
projection is one `gemm_nvfp4_w8a16` launch, so the step reads the whole weight set **twice** for
sixteen requests (vs four times as four 4-lane quarters, eight times as single-lane steps).

With any lane idle, or the flag off, the fallback generalizes serve8's: a completely live
eight-lane half still takes its ONE l8 step when the flag is on (`w8_half_dispatch`); every other
quarter holding a live lane takes the untouched stock `forward_looped_res4` on its own KV rows
(quarter 0..3 on the cache itself -- byte-identical to the shipped call; quarters 4..7, 8..11,
12..15 through `kv_view4`). Quarters with no live lane run nothing, so a single live lane costs
exactly one shipped w4a16 step. **Flag off is therefore byte-identical to main's per-lane path**
(the `w8a16` kernel is never dispatched with idle columns).

The chunk phase is the serve8 schedule widened: one chunk per iteration at most, over sixteen
slots, to the unfinished prompt with the smallest `due_at`, gated by the same duty cycle; the
chunk writes to KV lane `chunk_at` of the 16-lane pair directly. `Pace` is widened to 16
(`due_at` x16, `timing [PhaseTime; 16]`); the 4- and 8-lane loops index the same cells as before.

## 2. KV memory at 16 lanes

Per lane at 262144 (from `kv_range_bytes_kind`, asserted in the gate): full stream
52 layers = 13 global x 288 B/pos + 39 windowed x 2048 x 528 B = 1,023,639,552 B; core stream
(layers 18..34) = 314,966,016 B; pair/lane = 1,338,605,568 B. Unpaged pair: 5.35 GB (4 lanes),
10.71 GB (8), **21.42 GB (16)** -- 16 lanes unpaged does not fit beside the ~17.1 GB of weights
on a 32.6 GB card. With `BLOOD_KV_PAGED=1` the 13 global layers per lane are block tables
(`KV_PAGE`=256): startup is one block per paged layer per lane (~15 MB x 16) plus the windowed
rings (~675 MB + 208 MB), and each lane grows only the blocks its positions touch -- the -5.0 GB
at 262144 PR #88 measured for 8 lanes is what makes the 16-lane full-context serve fit. Per-lane
scratch is ~26.6 MB a lane (~0.43 GB for 16); the 16 Res sets the server builds are ~0.45 GB.

Resident set of a 16-lane serve at 262144, paged: weights ~17.1 GB + paged KV ~0.9 GB + scratch
~0.9 GB ~= 19 GB -- fits a 32.6 GB card with comfy (~8.2 GB) resident with margin. If 16 lanes do
not fit in some window, `BLOOD_SERVE16_CTX=131072` halves the logical cap (paged cost follows
usage, not the cap), or land 12 lanes the same way (the schedule is generic; only the entry
width changes).

## 3. Wiring (mirrors serve8)

- `glimmer_timing.blood`: `serve16_on()` (BLOOD_SERVE16), `serve16_ctx()` (BLOOD_SERVE16_CTX,
  default KV_CONTEXT=262144), `serve16_elem8_on()` (BLOOD_SERVE16_ELEM8, default off).
- `glimmer_lanes.blood`: `LANES16`, `w16_step_dispatch`, `w8_half_dispatch`, `half8_live`,
  `lanes_live_from`, `fallback_calls16`, `batch_step_duty16` (16 slots, r0..r15, two-halves step).
- `glimmer_kv.blood`: `kv_view8(c, m0..m7)`, `kv_new_sixteen_lane_fp4(cap, i16, paged)`.
- `glimmer_serve4.blood`: `serve16(port)` -> `serve_lanes(port, LANES16)`; cap from
  BLOOD_SERVE16_CTX; lanes 8..15's Res sets allocated only at width 16; the step branch calls
  `batch_step_duty16`. `/health` reports `lanes_free:16` (decide4 takes `lanes`), the 17th
  request gets 503 "all 16 lanes are busy".
- `main.blood`: `BLOOD_SERVE16_PORT` entry -> `glimmer.serve16(port)`.
- Gate: `zz_s48_serve16.blood` -- CPU arms (dispatch/plan truth table, KV budget, Pace width,
  health/503 at 16) plus GPU arms (engine parity: two l8 halves vs four w4 quarters vs
  single-lane refs, 16 lanes, argmax token identical on all 16; step timing; VRAM at 262144
  paged printed).

## 4. Env vars

`BLOOD_SERVE16=1` (flag, default OFF), `BLOOD_SERVE16_PORT` (entry), `BLOOD_SERVE16_CTX` (KV cap,
default 262144), `BLOOD_SERVE16_ELEM8=on` (single `*_8` elementwise launches per half, default
off), plus `BLOOD_KV_PAGED=1` for the 262144 serve, `BLOOD_PACK`.

## 5. GPU window (main session only; never run by a worker)

```sh
cd /home/robert/s16wt/prototype
export PATH=/home/robert/.blood/bin:$PATH LIBRARY_PATH=/tmp:
blood check                                    # ok: check
# gate, flag on, full-context parity + VRAM with paged KV:
BLOOD_SERVE16=1 BLOOD_KV_PAGED=1 BLOOD_PACK=<pack> BLOOD_S48_CTX=262144 \
  blood test zz_s48_serve16.blood --release --show-output
#   grep: SERVE16_PLAN / SERVE16_KV / SERVE16_HEALTH / SERVE16_ENGINE / SERVE16_STEP / SERVE16_VRAM
#   flag-off byte-identical arm: BLOOD_SERVE16 unset -> serve16 falls back to per-quarter w4
#   (asserted by the CPU plan arm; served A/B vs main in the window)
# served metric (server on :8011):
env BLOOD_PACK=<pack> BLOOD_SERVE16=1 BLOOD_SERVE16_PORT=8011 BLOOD_SERVE16_CTX=262144 \
  BLOOD_KV_PAGED=1 BLOOD_GLIMMER_DEVICE=1 $BASEFLAGS nohup blood run blood_inference.main --release &
curl -s -m 3 http://127.0.0.1:8011/health          # lanes_free:16
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # VRAM at 262144 paged + 16 lanes
python3 /home/robert/bench_agg16.py                 # 16 concurrent 64-token requests, agg tok/s
python3 /home/robert/quick_eval.py http://127.0.0.1:8011/v1 glummer quick16.jsonl 24 16 3072 20261225
# compare: serve8 agg 224.6 tok/s, serve4 agg 169.4 tok/s (s43)
```
