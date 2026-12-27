# prefill-elem8-kernels — the eight-position elementwise twins for layer_res8 (8.69)

CPU-only iteration: port 8011 was serving on the 5090 (~25.7 GB used), so no GPU run was made.
The 8.66 probe priced this change; this branch builds and wires the kernels it named, and
leaves the GPU parity/timing gate in `prototype/zz_s7m_elem8.blood`.

## What 8.66 priced and what was built

`layer_res8` (`prototype/glimmer_resident.blood`) still issued the six elementwise families
once per position — 80 launches a layer call — exactly the duplication 8.35/8.36 removed from
the four-lane decode path (`res_norm4`, `elem_add4`, `elem_silu4`, `res_gate4`, `res_copy4`,
`res_qk4`). This branch adds the eight-position twins beside those:

| kernel | layout | grid |
|---|---|---|
| `res_norm8` | `blockIdx.z` = position | `(1, 1, 8) × 1024` (per position: same block/thread mapping) |
| `elem_add8` | `blockIdx.z` = position | `(32, 1, 8) × 256` |
| `elem_silu8` | `blockIdx.z` = position | `(64, 1, 8) × 256` |
| `res_gate8` | `blockIdx.z` = position | `(32, 1, 8) × 256` |
| `res_copy8` | `blockIdx.z` = position | `(32, 1, 8) × 256` |
| `res_qk8` | `blockIdx.z` = position | `(nq+nk, 1, 8) × 128` |

Every position keeps its single-position kernel's exact `grid.x × blockDim.x` mapping and the
body is the single-position body with `blockIdx.z` selecting the position's pointers, so each
position's arithmetic is its own call's — the claim `*4` carries to eight. The kernels are in
`vendor/cuda/shim.c` beside the `*4` twins, with launchers (`bi_*8`) and Blood wrappers
(`vendor/cuda/cuda.blood`, `sys.blood`, `package.blood`). `layer_res8` now calls the six
eight-position entry points instead of the 80 per-position calls.

Per layer call: **80 → 10 launches** (4 `res_norm8` + 2 `elem_add8` + `elem_silu8` +
`res_qk8` + `res_gate8` + `res_copy8`), i.e. **5,440 → 680 a chunk** (68 layer calls: 18 pass 0
+ 16 core + 18 coda) — 4,760 launches removed a chunk. 8.66 had priced 3,848; the re-audit
against main finds the two `elem_add` clusters and all four `res_norm` clusters.

## Price (from 8.66's own brackets; the GPU number is the gate)

| basis | removed launches | saving | share of the 65.22 ms batched chunk (8.68) |
|---|---|---|---|
| 1.603 µs / launch (host submission) | 4,760 | 7.63 ms | 11.7 % |
| 267 ns / launch (trace ordinary gap) | 4,760 | 1.27 ms | 1.9 % |

The GPU work is unchanged (same bytes, same arithmetic); the fusion removes launches, and its
gate is the chunk time at 262144.  Baseline: the 8-position batched chunk measured 64.88 ms
(8.64) and 65.22 ms (8.68) with head_all=true; the 166.26 ms "8.25" figure elsewhere is the
four-lane chunk and is not this comparison.

## Evidence files

- `gen_kernels.py` — generator for the six CUDA kernel string fragments (kept for review; the
  fragments are spliced into `shim.c`).
- `probe_launch_count.py` / `probe.log` — layer_res8 launch census before (main) and after.
- `gates.log` — the CPU-only gate record and the GPU gate to run.

## Reproduce

```sh
python3 fourlane-s4-forward-evidence/prefill-elem8-kernels/probe_launch_count.py
```
