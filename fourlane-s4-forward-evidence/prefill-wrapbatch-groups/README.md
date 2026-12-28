# prefill-wrapbatch-groups — pricing the wrap-batch attention's card fill (8.73)

CPU-only iteration: port 8011 was serving on the 5090 (~25.7 GB used), so no GPU run was
made. This probe prices one lever left by 8.72: the wrapped windowed batch attention
(`kv_attn_partial_m` through `kv_attend_dev8_wrap`) launches **64 blocks of 256 threads
against 170 SMs = 0.376 wave**, leaving 62 % of the card idle on each of the 51 wrapped
windowed layer calls in a chunk.

## The arithmetic (from the tree, CPU-only)

- `layer_res8` wrapped arm (8.72) → `kv_attend_dev8_wrap` → `kv_span_groups(l.groups, span)`.
- Windowed layers allocate `l.groups = kv_wave_group_window(2048)` = `max(32, ceil(2048/170))`
  = **32** (wave 170 is the `kv_wave_groups()` occupancy query on the 512-thread
  `kv_attn_partial`: `systole: kv wave groups=170 sms=170 occ=2 heads=2` in the stored logs;
  stored trace grid `(1,32,2)`).
- Wrapped span = `min(npos0, cap)` = 2048; `kv_span_groups(32, 2048)` = min(64, 32) = **32**.
- `bi_kv_attn_launch_m`: grid `(2 kv_heads, groups)` = 64 blocks, 256 threads,
  `BI_KV_M_SMEM` = 69760 B dynamic shared → **1 block/SM** (8.24's record: 123 registers,
  69760 B of shared, one block of eight warps a multiprocessor; 100 KB/SM opt-in).
- So the launch is **0.376 wave**, and each block walks `2048/32 = 64` positions = 4 tiles
  of 16.

| groups | blocks | wave | positions a group | tiles a block | call estimate (from 8.72's ~185 us at 32) |
|---|---|---|---|---|---|
| **32 (shipped)** | 64 | 0.38 | 64 | 4.0 | ~185 us |
| 64 | 128 | 0.75 | 32 | 2.0 | ~96 us |
| 85 | 170 | 1.00 | 24 | 1.5 | ~73 us |
| 128 | 256 | 1.51 | 16 | 1.0 | ~48 us |

The estimate scales the call with the tiles a block walks (the 8.47 sweep's calibration is a
262K-span walk so it is flat once one wave is filled; a 2048-position walk is tile-bound).

## What 8.72's delta says

8.70 chunk 53.32 ms → 8.72 chunk 45.3 ms = **-8.02 ms** over 51 wrapped windowed layer calls
= **157 us a call**. The interleaved call was `8 x (41.9 attend + 2.1 kv_put) = 352 us`, so
the wrapped call is ~195 us (snap + put8 + attend8_wrap) and the wrapped attention launch is
~185 us against `8 x 41.9 = 335 us` (1.8x). The windowed-attention slice is therefore
51 × 185 us = **9.4 ms of the 45.3 ms chunk (20.8 %)**; the rest (17 global attention
~14 ms, weights ~11 ms, elementwise ~9 ms) is untouched.

## Price

If the wrapped windowed call is tile/latency-bound (4 tiles a block at 0.38 wave), a raise to
a one-wave group count drops it toward ~73 us:

| groups | saving a call | saving a chunk | share of the 45.3 ms chunk |
|---|---|---|---|
| 64 | 96 us | 4.9 ms | 10.8 % |
| 85 (1 wave) | 120 us | 6.1 ms | 13.5 % |
| 128 | 144 us | 7.4 ms | 16.3 % |

Combiner cost goes the other way: `kv_attn_combine` (one block a head, walks `groups`
partials) measures 10.0 us at 32 groups (stored trace grid 32, avg 10.0 us) and 68.6 us at
256 groups (stored trace grid 256) → ~0.27 us a group, so 85 groups adds ~14 us a call
(-0.7 ms a chunk), roughly 11 % of the gain.

Scratch: `part8` is sized for `gmax = max(group_global, group_window) = 1543`, so a raised
windowed group count (up to 128) fits with no allocation change; the shim's size check
`nbatch*32*groups*130*4` still bounds it.

## The lever, stated as a change

The wrapped arm's group count is not `l.groups` (32) — it is `kv_span_groups(l.groups, span)`,
clamped by the allocation. A windowed cache built for the full context should allocate a
larger `group_window` (e.g. 85 = one wave of the 256-thread batch kernel, or 128) and
`kv_attend_dev8_wrap` should take the wave count for the wrapped span. Because 8.72's
`kv_batch_wrap_ok` requires all eight positions' group counts to agree, and a wrapped
windowed layer's spans are all `cap`, the same count serves the whole batch.

**Not built** (CPU-only iteration). The gate is `zz_s7p_wrapbatch` parity (0.05 bound,
worst |d| 0.0074 at 8.72) plus the batched chunk at 262144 against 45.3 ms; the measured
number is the authority on whether the 0.376-wave call is really tile-bound.

## Survey (technique + credit)

- **CUTLASS `examples/77_blackwell_fmha` (Apache-2.0)** — context-phase FMHA tiles Q by 256
  and K by 128 per threadblock with two ping-pong tiles; the lesson applied here is the
  grid fill of an attention launch, matched to the SM count.
- **FlashInfer `flashinfer/prefill.py` (Apache-2.0)** — plan/run split and `num_splits`
  sizing from SM count × CTAs/SM; the group-count-from-a-wave-count shape this probe prices.
- **vLLM `vllm/v1/worker/gpu_model_runner.py` (Apache-2.0)** — CUDA-graph capture shapes; not
  changed here.
- **SGLang / llama.cpp / TileLang** — surveyed in 8.65-8.72; no new mechanism for this slice.

## Evidence files

- `probe_fill.py` / `probe.log` — the fill census, group sweep and price.
- `gates.log` — CPU-only gate transcript (blood check, blood build, CPU test files).
