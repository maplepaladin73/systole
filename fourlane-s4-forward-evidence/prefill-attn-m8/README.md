# prefill-attn-m8 — the warp-per-slice prefill attention built (8.75)

8.74 proposed carrying the 8.49 m4 decode geometry to the prefill full-span call and priced it
at 10.8-11.8 ms a chunk. This iteration built the kernel (`kv_attn_partial_m8`, CPU-only
iteration: port 8011 was serving on the 5090, ~25.7 GB used, no GPU run).

## The shape

`kv_attn_partial_m8` is the m4 decode body at the prefill call's batch:

- block = one (batch position, kv head, group), 256 threads;
- its eight warps each walk every-eighth 16-position tile of the group's union span, own
  online-softmax state, own tile slice (the m4 loop);
- Q residency 8 KB (16 head rows), **41,984 B static shared** -> 2 blocks/SM where the m
  batch kernel holds one (its 64 KB Q tile);
- each position's partials land in a `groups*8` table (slot `grp*8 + warp`); the existing
  `kv_attn_combine` with `groups = groups*8`, `nbatch = 8` folds all eight positions.

ptxas (sm_120): **128 registers, 0 spills, 41984 B smem** -- the m4 twin's exact profile
(m: 127 regs, 69760 B dynamic smem, 1 block/SM).

## The corrected price

8.74's probe priced the call at 134 MB read once. That was the m batch kernel's byte count
(8 positions share a staged tile), not the m8 block's: a block is one position, so its eight
position blocks each walk the group's span -- 8 x 134.2 MB a call. The win turns on the L2:
one group's span is 1543 positions x 512 B = 790 KB (0.9 % of the 92 MB L2), and the m8 grid
x = 16 puts the eight position blocks of a group adjacent, so the L2 is asked to serve 7 of 8
reads.

| basis | us a call | 17 calls | vs m (14.1 ms) |
|---|---|---|---|
| 1 DRAM pass at the m4 rate + 7 L2 passes at 4.2 TB/s | 357 | 6.1 ms | **-8.0 ms (17.6 % of 45.3)** |
| 1 DRAM pass at the 1690 ceiling + 7 L2 passes | 303 | 5.2 ms | -8.9 ms (19.7 %) |
| if the L2 misses all seven re-reads | 1068 | 18.2 ms | a regression |

The gate's rate test (262136, groups 85/170/256) is the L2 question; only a measured m8 < m
makes the call-site wiring worth doing.

## The GPU gate (`prototype/zz_s7r_warpattn.blood`, written, NOT run)

1. **parity**: m8 vs `kv_attn_batch_m` at 262136, 8 positions, bound 0.05 (the 8.7j/8.7k
   attention-output bound);
2. **rate**: m8 vs m at 262136, groups 85/170/256;
3. **engine** (add after 2 is green): batched chunk at 262144 against 45.3 ms.

Then the regression suite (`zz_s7p_wrapbatch`, `zz_s7n_prefill_sync`, `zz_s6_prefill_parity`,
`zz_s6_prefill_batch`, `zz_s5_262k`, `zz_s7j_bign`, `zz_s7k_decode_attn`, full suite) and
`blood build blood_inference.main --release` with the pack env.

## Evidence files

- `probe_m8.py` / `probe.log` -- NVRTC sm_120 compile, the kernel presence check, the price.
- `resources.txt` -- ptxas -v lines for m8 / m4 / m.
- `gates.log` -- the CPU-only gate record and the GPU gate to run.

## Survey / credit

The warp-per-slice shape is 8.49's own `kv_attn_partial_m4` (this engine; occupancy diagnosis
after the design study section 4.1); 8.74 carried it to the prefill call. The fold is the
engine's own `kv_attn_combine` at 8x the group count (the m4 convention). No new source was
read this iteration beyond the 8.74 survey (FlashInfer plan/run split, vLLM FlashInfer backend,
TileLang sm_120 GEMM, SGLang model_runner) already credited in the section 9 table.

## Measured on the card (2026-12-27 21:04) -- negative

- parity: exact (worst abs d 0.0 vs `kv_attn_batch_m`, bound 0.05).
- rate at 262136: groups 85: m 784.5 us, m8 1179.5 us (0.665x); 170: 807.4 vs 1414.2 (0.571x);
  256: 1073.5 vs 1641.9 (0.654x).
- The 8x KV re-read is not served by L2 as the corrected price assumed; the m geometry's
  sharing of a staged tile across the eight batch positions beats the extra occupancy.
- The kernel, its launcher/FFI and `zz_s7r_warpattn.blood` were removed from the tree; this
  directory and PERFORMANCE.md 8.75 are the record of the negative.
