# prefill-host-work — the prefill chunk still pays the host adapter round trips (8.63)

CPU-only probe (the 5090 was serving on port 8011, so no GPU run was made).

## What was measured

`forward_prefill` (glimmer_resident.blood) works on one lane's eight positions and calls the
loop adapter the way the *old* decode path did (before 8.51): `loop_entry` eight times and
`loop_mixer` thirty-two times (four mixers before core steps 1, 5, 9, 13, each over eight
positions). Both are host functions in `glimmer_loop.blood`:

- `loop_entry`/`loop_mixer` do their two matvecs through `loop_mv`; with `lctx.card = true`
  (what the serving entry point builds, `loop_dev(true)`) each matvec is
  `loop_matvec_card` = `upload_at` + `gemm_at` + `download_at`. The shim's `upload_at`
  (`bi_copy_h2d_at`) and `download_at` (`bi_copy_d2h_at`) each call `cudaStreamSynchronize`.
  So one `loop_entry` is 2 blocking round trips; one `loop_mixer` is 2.
- Everything else in both functions is host arithmetic: `loop_rms`, `loop_grms`,
  `loop_gate` (6656 `tanh` per gate, two gates per function), the `[ns; na]` concat and the
  combine loop.

Per prefill chunk: **16 round trips** (8 entries × 2) + **64 round trips** (32 mixers × 2) = **80
synchronized host↔device round trips**, plus ~1.83 ms of host arithmetic, on a chunk that
measures 85.2 ms (four lanes at 262144, `prefill-262k-phases-current.log`) or 166.3 ms
(batched, same log).

## The CPU numbers (this box, single thread, `gcc -O2`, 3 runs)

| slice | per call | per chunk |
|---|---|---|
| `loop_entry` host part (rms + 2 grms + 2 gates + combine) | 51.0–51.8 us | 8 × = 408–414 us |
| `loop_mixer` host part (grms + 2 gates + combine) | 44.2–44.5 us | 32 × = 1413–1426 us |
| `loop_gate` alone (6656 tanh) | 16.9–17.0 us | — |
| host-only total a chunk | | **1.82–1.84 ms** |
| full-host `loop_entry`+`loop_mixer` (if the matvecs were also host) | | 6.57 ms |

(`bench_host_slices.c` is the host-only slice; `bench_host_work.c` includes the matvecs on
the host, which the engine does not do with `lctx.card = true` — kept as the upper bound and
to price the pure-arithmetic alternative.)

Cross-check with the measured phase timings: batched phase 1 (entry) is 0.797 ms for eight
`loop_entry` calls. Host-only entry arithmetic is 0.41 ms of that, leaving ~0.39 ms for the
16 round trips → ~24 us a round trip (upload 26 KB + GEMV + download 26 KB, two stream
syncs). Consistent.

## What this means

The decode path removed these host round trips in 8.51 (`loop_entry_l4` / `loop_mixer_l4`,
one kernel launch, weights resident). `forward_prefill` was never ported: it still calls the
host functions, so *every prefill chunk* pays 80 blocking round trips and 1.8 ms of host
arithmetic in the middle of a GPU-bound chunk — the exact drain/refill signature 8.50
measured for the old decode step, and the same wall that stops any prefill-chunk CUDA graph
(roadmap item 2; a graph cannot cross a host-computed value).

The projected win: on the 85.2 ms four-lane chunk, 80 sync round trips (~24 us each is
the entry measurement's rate → ~1.9 ms) plus the 1.8 ms host arithmetic is ~3.7 ms ≈ 4.4%;
on the 166.3 ms batched chunk ~2.2%. What is not claimed: a final number, because the GPU
was serving and the card-side kernels (a batch-8 variant, or two `_l4` launches of four
positions each) are not written yet. The shim already has `loop_entry_l4`/`loop_mixer_l4`
for four lanes; the prefill chunk has eight positions of the *same lane*, so it needs either
two four-position launches per adapter (the `_l4` kernels' grid is `blockIdx.x = lane`) or
an `_l8` twin.

## Files

- `bench_host_slices.c` — the host-only slices (the measured number).
- `bench_host_work.c` — the full host arithmetic including matvecs (upper bound / alt plan).
- `probe.log` — three runs of both.

## Reproduce

```sh
cd fourlane-s4-forward-evidence/prefill-host-work
gcc -O2 -o bench_host_slices bench_host_slices.c -lm && ./bench_host_slices
gcc -O2 -o bench_host_work bench_host_work.c -lm && ./bench_host_work
```

## Next (needs the GPU free)

1. Add `loop_entry_b8` / `loop_mixer_b8` (or an 8-block grid on the existing `_l4` kernels)
   in `vendor/cuda/shim.c`, taking eight `r`/`a`/`m` buffers.
2. Wire `forward_prefill` to the card path when `lctx.card`, copying the snapshots with
   `cuda.Gpu.copy` as the decode path does (8.51).
3. Parity: `zz_s7l_loop_dev.blood` extended to eight positions; `zz_s6_prefill_parity`
   8/8, `zz_s6_prefill_batch` 3/3; then the full suite + `blood build`.
4. Measure the chunk before/after on `zz_s5_262k.blood`.
