# chunk-64 parity envelope probes (issue #38)

CPU-only approximation of the chunk-64 tensor-core arithmetic against the f32 serial
reference. Each script reads the NVFP4 pack `BLOOD_PACK` (default
`~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt`) and prints max |d| per stage.

- `probe_rounding.py` — per-tensor p64 arithmetic (f16 x, f16 weights, f32 accumulate)
  vs serial f32 over a sample of rows.
- `probe_layer0_chain.py` — one full layer-0 chain (token 954) through the p64
  emulation vs serial f32; run with `--quick` to skip the heaviest stage.
- `probe_three_chains.py` — S (f32) / P (p64 f16 x) / T (8-position split-f16 x) full
  layer-0 chain, pairwise max |d| per stage.
- `probe_kv_crossing.py` — whether the int8 KV cell quantiser turns the p64 q/k/v drift
  into a cell-boundary flip and how much that shifts attention.
- `probe_group_split.py` — fold-order effect of splitting the same softmax row across
  2..64 groups (the chunk-64 `groups` is one count for the whole batch).

Findings are recorded in PERFORMANCE.md §9.1b and issue #38.
