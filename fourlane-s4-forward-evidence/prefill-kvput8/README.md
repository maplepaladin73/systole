# prefill-kvput8 — the eight prefill KV writes as one launch (8.70)

CPU-only iteration: port 8011 was serving on the 5090 (~25.7 GB used), so no GPU run was made.
The probe prices the change; this branch builds and wires the kernel and leaves the GPU
parity/timing gate in `prototype/zz_s7o_kvput8.blood`.

## What was priced and what was built

After 8.69 (`layer_res8`'s six elementwise families became eight-position twins), the batch
branch of `layer_res8` still issues the eight KV writes as eight `kv_put_dev` launches a layer
call — each one a single 128-thread block (`kv_put`). 8.65 had also named `kv_put_dev`'s
per-call position as one of the three things holding the prefill-chunk CUDA graph shut.

8.70 adds `kv_put_b8`, the eight-position twin of `kv_put` in `kv_put_l4`'s shape:

| | before | after |
|---|---|---|
| kernel | `kv_put` ×8, 1 block × 128 threads each | `kv_put_b8`, 8 blocks × 128 threads, `blockIdx.x` = position |
| positions | `pos0 + j` baked into 8 host calls | `p0..p7` launch arguments (the `kv_put_l4` form) |
| launches a layer call (batch arm) | 8 | 1 |
| launches a chunk (68 layer calls) | 544 | 68 — **476 removed** |

The kernel body is `kv_put`'s own with `blockIdx.x` selecting the position's cells/scales/kv
pointers, so each block's arithmetic and mapping is its call's — the claim `kv_put_l4` carries
from four lanes to eight positions. `kv_put_dev8` (`glimmer_kv.blood`) keeps `kv_put_dev`'s
range checks: a linear layer past capacity fails with the first offending position named, as
the eight calls did. The interleaved arm (a windowed ring that already wrapped) is **unchanged**:
there the write and read must stay interleaved position by position.

New shim symbols: `kv_put_b8` (kernel), `bi_kv_put_b8` (launcher) → `sys.blood`, `cuda.blood`
(`Gpu.kv_put_b8`), `glimmer_kv.blood` (`kv_put_dev8`), `package.blood` `ffi.symbols`.

## Price (brackets from stored measurements; the GPU number is the gate)

| basis | removed launches | saving | share of the 53.46 ms 8.69 batched chunk |
|---|---|---|---|
| 8.69 measured calibration (4,760 removed → 11.76 ms) | 476 | 1.18 ms | 2.2 % |
| 1.603 µs / launch (host submission) | 476 | 0.76 ms | 1.4 % |
| 267 ns / launch (trace ordinary gap) | 476 | 0.13 ms | 0.2 % |

Beyond the launch count: the eight 128-thread blocks become one launch of eight blocks (still
small against 170 SMs, but one submission instead of eight), and the put now has a fixed-grid
eight-position form — one of the three capture prerequisites 8.65 named for the prefill chunk
CUDA graph.

## Evidence files

- `probe_launch_count.py` / `probe.log` — KV-write launch census per layer and per chunk from
  the tree, priced the three ways above.
- `nvrtc_check.py` — CPU-only NVRTC compile of the shim's embedded kernel translation unit for
  `sm_120`; `kv_put_b8` is present and the unit compiles (`rc=0`).
- `gates.log` — CPU-only gate record and the GPU gate to run.

## Reproduce (CPU only)

```sh
python3 fourlane-s4-forward-evidence/prefill-kvput8/probe_launch_count.py
python3 fourlane-s4-forward-evidence/prefill-kvput8/nvrtc_check.py
```
