# prefill-wrapbatch-groups — the wrap-batch attention's group count, re-priced (8.73)

CPU-only iteration: port 8011 was serving on the 5090 (~25.7 GB used), so no GPU run was
made. This is the correction of the first cut of the 8.73 probe, which priced a group raise
for the wrapped windowed batch attention (`kv_attn_partial_m` through `kv_attend_dev8_wrap`)
by reading 8.72's chunk delta as the attention launch's own cost. That reading was wrong,
and the kernel's own walk formula says the prediction it produced cannot hold.

## The tree arithmetic (unchanged and correct from the first cut)

- `layer_res8` wrapped arm (8.72) -> `kv_attend_dev8_wrap` -> `kv_span_groups(l.groups, span)`.
- Windowed layers allocate `l.groups = kv_wave_group_window(2048)` = `max(32, ceil(2048/170))`
  = **32** (wave 170 is the `kv_wave_groups()` occupancy query on the 512-thread
  `kv_attn_partial`; stored trace grid `(1,32,2)`).
- Wrapped span = `min(npos0, cap)` = 2048; `kv_span_groups(32, 2048)` = min(64, 32) = **32**:
  the span table's 2048 row is 64, clamped by the 32 the layer allocated.
- `bi_kv_attn_launch_m`: grid `(2 kv_heads, groups)` = 64 blocks, 256 threads,
  `BI_KV_M_SMEM` = 69760 B dynamic shared -> **1 block/SM** (8.24: 123 registers, 69760 B of
  shared, one block of eight warps a multiprocessor) -> **0.376 wave** of the 170 SMs.

## What the first cut got wrong

It priced the raise by scaling the wrapped call's time with the tiles a block walks, from a
"~185 us at 32 groups" number it inferred by subtracting 8.72's **whole-chunk delta**
(53.32 -> 45.3 ms = -8.02 ms over 51 windowed layer calls = 157 us a layer call) from the
8.47 trace's interleaved attention cost (`8 x 41.9 us`). Two errors:

1. **The delta is a changed call, not the attention launch.** 8.72 replaced
   `8 x (kv_put + kv_attend)` with `kv_snap + kv_put_b8 + kv_attend_dev8_wrap`. The 157 us a
   layer call is the *whole* swap, so the wrapped attention launch is not "~185 us" by that
   arithmetic; the first cut's own probe.log printed `after_us - 2.1 = 193 us` against the
   `~185 us` in its README and then scaled the 193 with the tile count.
2. **The kernel's walk is tile-quantized, and the prediction skips a tile.** `shim.c`,
   `kv_attn_partial_m`: `span = end_max - lo` (a wrapped 8-position batch: `end_max = npos + 7`,
   so `span = 2048 + 7 = 2055`), `per = (span + groups - 1) / groups`, `begin = lo + grp*per`.
   The first cut's table said g=32 -> 4 tiles, g=85 -> 1.5, g=128 -> 1.0 (smooth scaling).
   The actual kernel walk:

| groups | per = ceil(2055/g) | tiles of 16 a block | blocks | wave |
|---|---|---|---|---|
| **32 (shipped)** | 65 | **5** | 64 | 0.38 |
| 48 | 43 | 3 | 96 | 0.56 |
| 64 | 33 | 3 | 128 | 0.75 |
| 85 | 25 | 2 | 170 | 1.00 |
| 128 | 17 | 2 | 256 | 1.51 |
| 170 | 13 | 1 | 340 | 2.00 |
| 256 | 9 | 1 | 512 | 3.01 |

   g=128 is two tiles, not one, and g=85 is two tiles, not 1.5: a smooth "half the tiles"
   saving is not available. (`active groups` = `KV_WINDOW // per`: at g=32 only 31 groups of the
   32 have a live range, the last is 40 positions of the 65 it would cover; at g>=64 every
   group is live.)

## What the record actually says about a 2048-window group raise

The only group sweep that measured a 2048-position window is 8.21 `zz_s7i_groups`
(`fourlane-s4-forward-evidence/group-sweep.log`, split scalar kernel, one lane):

| groups | 8 | 16 | 32 | **64** | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|
| us | 101.6 | 55.7 | 34.0 | **26.1** | 31.4 | 49.9 | 85.6 | 160.0 |

The 2048-window optimum is **64 groups**, 1.31x the 32 it got; past 64 the fold and the second
wave claw it back. And the fold walks every group slot: 8.47's trace has `kv_attn_combine` at
10.0 us at 32 groups and 68.6 us at 256 -> ~0.262 us a group.

| groups | sweep (us) | gain vs 32 | fold added (0.262 us/g) | net a call | chunk (51 calls) | share of 45.3 ms |
|---|---|---|---|---|---|---|
| 64 | 26.1 | 7.9 | +8.4 | **-0.5** | -0.03 ms | ~0 % |
| 128 | 31.4 | 2.6 | +25.1 | **-22.5** | -1.15 ms | -2.5 % |

So the record does **not** support the 4.9-7.4 ms the first cut promised: at the measured
2048-window optimum the fold pays the group gain back to a rounding error, and 128 is a net
loss. Two caveats keep this from being final: the sweep is the split scalar kernel at one
position, not `kv_attn_partial_m` at eight, so the m kernel's own 2048 curve is unmeasured
(the stored 8.47 `BIGN_M` sweep is 262136 span and flat once one wave is filled, so it does not
settle 2048); and the wrapped arm's attention is only a slice of the 157 us a layer call. The
m kernel's 2048 sweep is the gate: `prototype/zz_s7q_wingroups.blood` times
`kv_attn_batch_m_wrap` at a 2048 ring, fully wrapped (`npos0 = 100001`), over groups
32..256 and checks every answer against the 32-group answer within the 0.05 attention parity
bound. It must be run in a free GPU window (the 5090 was serving when this was written).

The change, if the sweep justifies it: allocate a larger `group_window` (one candidate: 64,
the 8.21 2048-window optimum) and have `kv_attend_dev8_wrap` use the subject count for the
wrapped span. `kv_batch_wrap_ok` requires all eight positions' counts to agree, and a wrapped
windowed layer's spans are all `cap`, so one count serves the batch. `part8` is sized for
`gmax = max(group_global, group_window) = 1543`, so up to 128 fits with no allocation change.
Not built (CPU-only iteration; no engine code changed).

## Survey (technique + credit)

- **CUTLASS `examples/77_blackwell_fmha` (Apache-2.0)** — context-phase FMHA tiles Q by 256
  and K by 128 per threadblock with two ping-pong tiles; the lesson applied here is the grid
  fill of an attention launch, matched to the SM count.
- **FlashInfer `flashinfer/prefill.py` (Apache-2.0)** — plan/run split and `num_splits`
  sizing from SM count x CTAs/SM; the wave-derived group-count shape this probe prices.
- **vLLM `vllm/v1/worker/gpu_model_runner.py` (Apache-2.0)** — CUDA-graph capture shapes; not
  changed here.
- **SGLang / llama.cpp / TileLang** — surveyed in 8.65-8.72; no new mechanism for this slice.

## Evidence files

- `probe_fill.py` / `probe.log` — the tree arithmetic, the kernel walk table, the stored sweep
  and the fold, and the corrected price.
- `gates.log` — CPU-only gate transcript (blood check, blood build, CPU test files).
- `sweep_gpu.log` — the GPU run of the gate in a free window on the card: `zz_s7q_wingroups`
  1/1 pass, groups 32 = 38.57 us, 64 = 37.53, 85 = 39.21, 128 = 61.35, 170 = 63.89,
  256 = 89.28, worst abs d vs 32 groups 1.2e-5. The group raise is a negative.
