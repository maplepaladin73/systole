# prefill-attn-warp-slice — the full-span prefill attention at the m4 geometry (8.74)

CPU-only iteration: port 8011 was serving on the 5090 (~25.7 GB used), so no GPU run was
made. This probe prices carrying 8.49's warp-per-slice m4 geometry to the prefill
full-span attention call (`kv_attn_partial_m`, reachable through `kv_attend_dev8` /
`kv_attend_dev8_wrap`).

## The slice

A prefill chunk at depth runs 17 full-span layer calls of `kv_attn_partial_m` (the 51
windowed calls are a separate 2.0 ms slice, measured at 38.6 us a call by the lead's
sweep, 8.73). The m kernel's block is one (kv head, group) of 256 threads whose **eight
warps are the eight batch positions**: warp `pb` owns the 16 head rows of position `pb`,
the 64 KB Q tile (8 positions x 16 heads x 128 dims, split f16 high/low) is staged into
dynamic shared, and the block runs 1 block/SM at ~123 registers (69,760 B shared).
8.48 diagnosed that shape as latency-bound at 8 warps a SM and proved the suspects
(Q reloads, cvt chains) are not the wall; 8.49 then built the decode twin `m4` on the
same int8 KV and the same split-f16 `mma.sync` fragments: one position a lane, eight
warps walk *every-eighth* 16-position tile with their own online-softmax state and their
own shared slice, `__syncwarp` only, Q residency 8 KB a block, 41,984 B static shared,
**2 blocks/SM**.

## The arithmetic (from the source tree and the stored calibrations)

| | m (shipped, prefill) | m4 (8.49, decode) |
|---|---|---|
| warps a block | 8 = the 8 batch positions | 8 = 8 slices of the group's span |
| shared | 69,760 B dynamic (Q tile 64 KB) | 41,984 B static (Q 8 KB + 8 tiles 32 KB + scales 1 KB) |
| blocks/SM | 1 | 2 |
| grid | (2 kv heads, groups) | (8 = 4 lanes x 2 kv heads, widest groups) |
| walk a warp | every tile of the group | every-eighth tile (`ceil(per/128)`) |
| stored time | 826.8 us at the served 170 groups (797.1 at the bench's 85) | 534.1 / 553.6 / 600.2 us bench (537 MB) |
| measured rate | 162 GB/s (826.8 us for 134 MB) | 1005 GB/s bench, 696 GB/s engine pair (771 us) |

The served global layer's `group_global = ceil(262144/170) = 1543` positions ->
`g_global = 170` groups; `kv_span_groups(170, 262136)` returns the allocation (past
12288), so the served full-span call runs at **170 groups = 340 blocks = 2.00 waves**.
The chunk's 17 calls are 17 x 826.8 us = **14.1 ms = 31 % of the 45.3 ms chunk**.

A prefill warp-per-slice block (grid (2, groups), 256 threads, 8 warps every-eighth
tile, Q 16 head rows in shared, the eight positions sharing each tile) at the m4 measured
rate would cost 134.2 MB / 696-1005 GB/s = **134-193 us a call**:

| basis | us a call | 17 calls | saving | share of 45.3 ms |
|---|---|---|---|---|
| m4 engine pair (696 GB/s) | 193 | 3.3 ms | **10.8 ms** | **23.8 %** |
| m4 bench best (1005 GB/s) | 134 | 2.3 ms | **11.8 ms** | **26.0 %** |
| data floor (1690 GB/s) | 79 | 1.4 ms | 12.7 ms | 28.1 % |

The fold grows: `part8` gains a slot a warp (8x a position: 22.6 MB at 170 groups per
lane), and the combine walks 8x the group slots. 8.49's clamp sweep measured the engine
pair (partial + fold) **flat 770-777 us across clamp 21..256**, so the fold does not
eat the win at these counts.

## What the probe is NOT

It is not a measured m8: no kernel was built (CPU-only iteration, the card was serving).
The 134-193 us is the m4 rate carried to the prefill call's bytes -- equal bytes, the
same KV layout and the same fragments, but the prefill block walks the union span once
for the eight positions (the m staging's own layout), so the rate has to be confirmed by
a GPU probe. The conservative bracket is the engine-pair 23.8 %.

## The GPU gate (`prototype/zz_s7r_warpattn.blood`, to write before the window)

1. **parity**: the warp-per-slice block's slice-fold against the shipped m answer at the
   s7j fixture span (262136, groups 85/170/2048 should be swappable as a bench knob),
   bound 0.05 (8.7j's attention-output bound; the m4 precedent measured 0.00893 bench /
   1.2e-07 on its fixture).
2. **rate**: `kv_attn_partial_m` at 262136 vs the warp-per-slice block, same 134 MB.
3. **through the engine**: the batched chunk at 262144 (head_all) against 45.3 ms.
4. Then the regression suite (`zz_s7p_wrapbatch`, `zz_s7n_prefill_sync`, `zz_s6_prefill_parity`,
   `zz_s6_prefill_batch`, `zz_s5_262k`, `zz_s7j_bign`, `zz_s7k_decode_attn`, full suite) and
   `blood build blood_inference.main --release` with the pack env.

## Evidence files

- `probe_warp_slice.py` / `probe.log` — the tree arithmetic (m and m4 geometry, walks,
  blocks, waves), the served group count, the price table.
- `gates.log` — the CPU-only gate record and the GPU gate to run.

## Reproduce

```sh
python3 fourlane-s4-forward-evidence/prefill-attn-warp-slice/probe_warp_slice.py
```

## Survey (technique level, credited)

The warp-per-slice shape is 8.49's own (this engine's `kv_attn_partial_m4`, whose
occupancy diagnosis followed the design study's section 4.1); the decode-path win it
measured is the precedent this probe carries to prefill. Read for this iteration:
FlashInfer `flashinfer/prefill.py` (Apache-2.0) split-K/prefill planning -- the per-span
group count is still this engine's `kv_span_groups`; vLLM `vllm/v1/attention/backends/flashinfer.py`
(Apache-2.0) -- the context-phase FMHA tiling lesson is the m4 shape already takes;
TileLang (Apache-2.0) `examples/gemm_sm120/sm120_nvfp4_blockscaled_gemm.py` -- the
block-scaled MMA is a GEMM route, not attention; SGLang `model_runner.py`/`cuda_graph_config.py`
-- nothing new for this slice.
