# prefill-elem8-fusion — fusing layer_res8's six per-position elementwise families (8.66)

CPU-only probe: the 5090 was serving on port 8011 (25.7 GB used), so no GPU run was made.

## The gap this prices

`layer_res4` (the four-lane decode path) had its duplicated elementwise families fused in
8.35/8.36 — one launch per family with `blockIdx.z` the lane, `res_norm4` / `elem_add4` /
`elem_silu4` / `res_gate4` / `res_copy4` / `res_qk4` — for **82.3 → 77.4 ms a step**. 8.35
said it in as many words: *"The 8-lane prefill path (`layer_res8`) keeps its eager calls; it
was not the target."*

`layer_res8` (`glimmer_resident.blood`, post-8.64) still issues the same six families once
per position:

| family | calls / layer call | launch shape (per call) |
|---|---|---|
| `res_norm` | 32 (4 families × 8 positions) | 1 block × 1024 |
| `elem_add` | 16 (2 × 8) | 32 × 256 |
| `elem_silu` | 8 | 64 × 256 |
| `res_qk` | 8 | 34 × 128 |
| `res_gate` | 8 | 32 × 256 |
| `res_copy` | 8 | 32 × 256 |
| **total** | **80 launches a layer call** | |

Fusing each family to one eight-position launch (`blockIdx.z = position`, the shape the
4-position twins already use) takes:

- no-lora arm: **94 → 20 launches/layer** (−74)
- lora arm: **127 → 53 launches/layer** (−74)
- 68 layer calls (18 pass 0 + 16 core + 18 coda): **5,416 → 1,568 launches** (−3,848)
- whole chunk (with `forward_prefill`'s own 37 + head): 5,478 → ~1,630 launches

## What the stored trace says (`/tmp/prefill262k.sqlite`)

The same 2.316 s / 96,954-kernel prefill trace 8.65 read. Six families in it:

| family | launches | total | mean |
|---|---|---|---|
| `res_norm` | 24,042 | 106.44 ms | 4.43 µs |
| `elem_add` | 11,968 | 12.58 ms | 1.05 µs |
| `elem_silu` | 5,984 | 11.27 ms | 1.88 µs |
| `res_qk` | 5,984 | 8.52 ms | 1.42 µs |
| `res_gate` | 5,984 | 6.39 ms | 1.07 µs |
| `res_copy` | 5,984 | 5.16 ms | 0.86 µs |
| **six families** | **59,946** | **150.37 ms** | — |

That is 6.9% of the trace's kernel time. Their GPU work is bytes-touched-bound and the fusion
does not remove it; what the fusion removes is *launches*.

**Steady-state phase A of the trace** (0.1–1.9 s, the dense prefill region): 74,639 kernels
over 1,800 ms, GPU idle **59.31 ms (3.30%)**. Attributed by which kernel precedes a gap:

- after a fused family: 20.14 ms — sub-5 µs ordinary gaps 12.19 ms, sporadic 5–120 µs
  host-adapter spikes 7.95 ms;
- after anything else: 39.17 ms (kv attention, GEMM, kv_put — not this fusion).

The ordinary per-launch gap measured in phase A is **267 ns** (12.19 ms / 45,600
fused-family launches). Fusing to eight positions takes those launches 45,600 → 5,700, so
the ordinary gap removed is **10.67 ms** — **6.4% of the 166.3 ms batched chunk** (12.5% of
the 85.2 ms four-lane chunk). Cross-check against the stored host-submission figure
(1.603 µs/launch, `elementwise-launch-cost.log`): 3,848 launches × 1.603 µs = **6.17 ms
(3.7%)**. The two agree within 6× and bracket the saving from below/above.

**Caveat.** The trace predates 8.64 (the prefill adapter on the card), so its 5–120 µs spikes
are the host adapter's memcpy+sync pairs that 8.64 removed. The sub-5 µs ordinary gap is the
launch-count term, and that is what this fusion prices. The ceiling is the 3.30% idle: the
six families carry 12.19 of its 59.31 ms — a fusion cannot recover the rest.

## What still needs the card

This is a launch-count change with the GPU work unchanged, so the bench-first gate is a GPU
probe: build the six eight-position twins beside the existing `*4` kernels (same body, one
more `blockIdx.z` case, aliases `r0..r7`), a parity arm against the eight single-position
calls, and a chunk-time arm at 262144. Expected win ~3.7–6.4% of the batched chunk
(~6–10.7 ms), plus the wave fill of one 8-block launch replacing eight 1-block ones.

GPU probe spec (`zz_s7m_elem8.blood`, next GPU window):

1. Build `res_norm8` / `elem_add8` / `elem_silu8` / `res_gate8` / `res_copy8` / `res_qk8`
   in `vendor/cuda/shim.c` beside the `*4` kernels + launchers + `cuda.blood` wrappers.
2. Parity: eight distinct inputs through each eight-position kernel vs the eight
   single-position calls — bit-identical (the `*4` kernels' own claim; the ladder is
   `blockIdx.z = lane`).
3. Rate: `forward_prefill` batched at 262144 before/after the fusion (the `zz_s5_262k`
   instrument, 166.26 ms batched today).
4. Then the ordinary gates: `zz_s6_prefill_parity`, `zz_s6_prefill_batch`, `zz_s5_262k`,
   full 39 suite, `blood build blood_inference.main --release` (need `LIBRARY_PATH=/tmp`
   and `BLOOD_PACK`).

## Reproduce

```sh
python3 fourlane-s4-forward-evidence/prefill-elem8-fusion/probe_elem8.py
```

(CPU only; reads the tree and /tmp/prefill262k.sqlite. The trace is the stored export from
the same prefill run the 8.65 probe read.)
