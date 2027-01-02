# Plan B/C bench-first: CUDA-graph replay negatives

Temporary diagnostics for the two graph levers in the X-ray plan:

- **C** — graph the 16-row DFlash propose block and head.
- **B** — capture the 8-row verify round so launches and host syncs leave the critical path.

Both probes ran against the production pack and production flag set
(`BLOOD_DFLASH_A4=1`, `BLOOD_DFLASH_ATTN_SPLIT=1`, `BLOOD_VERIFY_W8A16=on`,
`BLOOD_W8A16_SWZ=on`, `BLOOD_GPU_ARGMAX=1`). They are not part of the build. The propose
probe ran alongside the serving seat; the verify probe ran in a GPU window with the seat
stopped and restored.

Files:

| File | Purpose |
| --- | --- |
| `propose_probe.blood` | proposal sub-stage timings and a graph replay of the five block layers (temporary copy of `prototype/zz_d2time.blood`) |
| `propose_20270101.log` | clean output: steady propose 3.233776 ms; block 5 layers 2.325091 ms eager, 2.3026385 ms graph replay |
| `verify_probe.blood` | 52 `layer_res8` calls, eager loop vs one graph replay of the same loop (temporary probe) |
| `verify_20270101.log` | clean output: 14.486015 ms eager vs 14.876236 ms graph replay (0.9738x) |

Reproduce (a `BLOOD_PACK` path to the Muse Glimmer 1.5 30B NVFP4 pack is required):

```
BLOOD_PACK=<pack> BLOOD_DFLASH_A4=1 BLOOD_DFLASH_ATTN_SPLIT=1 \
  blood test propose_probe.blood --release --show-output -k d2time

BLOOD_PACK=<pack> BLOOD_VERIFY_W8A16=on BLOOD_W8A16_SWZ=on BLOOD_GPU_ARGMAX=1 \
  BLOOD_DFLASH_A4=1 BLOOD_DFLASH_ATTN_SPLIT=1 \
  blood test verify_probe.blood --release --show-output -k vg
```

## Propose (C)

Steady propose is already 3.23 ms, not the 6.5 ms baseline the plan used: the A4 block
projections, A4 head and split-K attention from the earlier DFlash work are deployed. The
block five layers cost 2.325 ms eager and 2.303 ms when replayed from one CUDA graph — a
0.022 ms saving. A graph of the block therefore does not move the propose cycle. The
remaining block time is the dependent small-GEMM sequence over roughly 1.5 GB of drafter
weights, not host launch overhead.

For reference, the same probe measured the p64 head at 1.167 ms and the A4 head, already
the deployed route under `BLOOD_DFLASH_A4=1`, at 0.648 ms.

## Verify (B)

The 8-row verify layer loop (52 layers, no head) takes 14.486 ms eager and 14.876 ms from
a CUDA graph — 2.7% slower. The loop has no host syncs and is dominated by the SWZ weight
pass (roughly 9.4 ms from the 9.10 shape rates) plus attention and elementwise work; the
graph adds scheduling cost without removing work. The 1,114 host syncs counted in the
X-ray trace are outside this loop (pacing, logits download, HTTP), so a graph of the loop
does not remove that host time.

## Conclusion

Neither graph lever is wired: C's graph saves 0.02 ms and its propose target was already
met by the A4/split-K route, and B's layer graph is slower. The negative result matches the
repo's earlier CUDA-graph findings (WORKPLAN-1.1, #98, and the `zz_graph_probe` numbers).
Provenance for the technique: CUDA graphs from the NVIDIA CUDA Programming Guide; the
timings, probes and interpretation are our own.
