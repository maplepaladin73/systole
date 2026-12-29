# zz_s7d_fair re-priced for the chunk-64 wire (CPU schedule model)

`probe_duty_schedule.py` is a shape model of `batch_step_duty` (`glimmer_lanes.blood`) on the
chunk-64 wire: the pick (`MostRemaining`/`LeastRecent` over a lane with >= 8 prompt positions),
the rate gate (`now - last_chunk >= duty` while a lane is decoding), chunk width 64 when >= 64
remain else 8, and the per-step lane advance (`lane_apply`: Prefill `taken+1`, Decode `out+1`).
It is CPU-only and re-runnable: `python3 fourlane-s4-forward-evidence/sched-duty-chunk64/probe_duty_schedule.py`.

## What was wrong

The gate was calibrated for the chunk-8 schedule: a 200-position long prompt is 25 chunks, which
starves the three 12-token co-resident lanes across their decode window. On the chunk-64 wire
(8.87) 200 positions is 3 x 64 + 8 = 4 chunks and finishes in ~9 steps, so the `before` arm
never gets to starve anyone. The 19:19-19:30 window measured:

| arm | steps | chunked | chunks under a decoding lane | min gap | mean gap (cheap steps) |
|---|---|---|---|---|---|
| before (duty 1, MostRemaining) | 24 | 5 | **1** | - | 1.003 |
| rate (duty 4, MostRemaining) | 24 | 4 | **0** | - | 1.008 |
| after (duty 4, LeastRecent) | 26 | 11 | **3** | 4 | 1.618 |

`assert before.decoding_chunks > after.decoding_chunks * 2` -> `1 <= 6` FAIL (line 429); and the
`rate` arm's `min_chunk_gap` would be `0 >= 4` FAIL.

## Model vs measurement (FAIR_LONG = 200)

The model reproduces the measured shape: before 24 steps / 5 chunked / 1 dc, mean 1.00;
after 26 / 11 / 3, min gap 4, mean 1.57 (measured 1.618), and it fails the same assertions.

## Recalibration

`FAIR_LONG = 1536` (24 x 64 positions: the long prompt chunks across the whole 12-token decode
window), `FAIR_CAP = 2048`. Model at 1536:

| arm | steps | chunked | dc | min gap | mean | worst | long prompt step |
|---|---|---|---|---|---|---|---|
| before | 34 | 27 | 12 | 1 | 3.10 | 3.10 | 33 |
| rate | 42 | 26 | 3 | 4 | 1.57 | 3.10 | 41 |
| after | 42 | 29 | 3 | 4 | 1.57 | 3.10 | 41 |

All `zz_s7d_fair` assertions hold: dc 12 > 6, before ming 1, rate/after ming 4 >= 4, gain
3.10 / 1.57 = 1.97x >= 1.5x both for after and rate, worst unchanged (3.10), after prompt
slower (41 > 33). The gate edit is in `prototype/zz_s7d_fair.blood` (same PR #34 branch).

**GPU gate pending** (port 8011 serving, 25.7 GB): in a free window
`BLOOD_PACK=<pack> blood test zz_s7d_fair.blood --release --show-output` (expect the table
above; PASS).
