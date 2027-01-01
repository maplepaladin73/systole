# systole

A single-architecture, single-GPU inference engine for one model: the base
[Muse Glimmer 1.5](docs/MUSE-GLIMMER.md) 30B in its NVFP4 basalt container,
served from an RTX 5090 (sm_120) over loopback HTTP. The engine is written in
[Blood](https://blood-lang.org/) with a narrow CUDA C shim for the kernels;
`PERFORMANCE.md` is the measured record of everything the engine does and why.

The layer-loop adapter (a LoRA-style pass applied twice per token) is
**retired and removed**: it brought no quality gain (2026-12-30), and the
engine serves the base model. Its code and kernels are gone from the tree.

**Four lanes at 262144 positions, 42.62 ms a decode step (93.85 tokens/s
aggregate) at v0.1.** The goal start was 85.58 ms / 46.74 tok/s; the delta is
twelve measured, gated, provenance-recorded increments (PERFORMANCE.md
8.29-8.61).

## What ships at 0.1

- A token-id HTTP server (`glimmer_serve4.blood`): completions, four
  concurrent lanes, per-lane request state and independent scheduling,
  duty-cycle chunked prefill, SSE streaming, penalties, top_k/top_p, and
  opt-in speculative decoding (`"spec": true`). Text prompts answer when the
  tokenizer tables are present, 501 otherwise.
- Speculative decoding: n-gram drafting from the request's own history,
  verified in one batched eight-position weight pass. Greedy lanes measured
  2.56 accepted tokens a verify at 32768 positions (1.26x); sampling lanes
  get the lossless draw-agreement path (PERFORMANCE.md 8.57-8.59).
- The prompt-prefix pool: a shared prompt's KV paid for once, cloned into a
  lane at admission, gated bit-identically (PERFORMANCE.md 8.29).
- The near-peer weight path: TMA-staged tensor-core GEMM over a permuted
  NVFP4 code layout (8.60-8.61), int8 KV with per-head scales, tensor-core
  attention for decode (8.49), a captured-graph path proven bit-identical
  and honestly parked as a measured negative for decode (8.56).
- 39 gates, all passing on this tree, run by the script in the run book.

## Run it

```sh
export PATH=~/.blood/bin:$PATH
export LIBRARY_PATH=/tmp:${LIBRARY_PATH:-}
cd prototype
BLOOD_GLIMMER_DEVICE=1 BLOOD_SERVE4_PORT=8477 blood run blood_inference.main --release
```

The pack loads in about 90 s. Stop with
`pkill -9 -f "store-mai[n]/run"` -- a leftover server holds the card.
Everything else -- endpoints, flags, tuning, the operating points -- is
`docs/OPERATING.md`; the numbers behind it are `PERFORMANCE.md`.

## Layout

- `prototype/` -- the engine: the Blood workspace root, the server, the
  scheduler, the sampler, the spec drafter, and every gate (`zz_*.blood`).
  `prototype/vendor/cuda/shim.c` is the kernels and the driver API.
- `tools/` -- inspection scripts. `prototype/tools/` holds the golden
  checkpoint vectors the parity gates read.
- `fourlane-s4-forward-evidence/` -- the measured record: every probe,
  bench, sweep and log that PERFORMANCE.md cites. Historical by design;
  nothing here is generated, it is kept.
- `docs/` -- the model, the pack format, the operating manual, the retired loop spec,
  manual, the design study and the pre-0.1 handoffs.
- Root -- `README.md` (this file), `ROADMAP.md` (the continuous-development
  plan), `PERFORMANCE.md` (the lab notebook, sections 1-8.61),
  `PROVENANCE.md` (the rule).

## Versioning

Checkpoints get `0.0.1` increments (each merged improvement, tagged
`v0.0.x`); milestones get `0.1` releases (tagged `v0.x.0`). This tree is
**v0.1.0** -- the near-peer series 8.29-8.61, four lanes at 262K serving at
2.01x the goal-start step rate. The next milestone is prefill
(`ROADMAP.md`).

## Provenance and license

The code here is ours; the ideas are borrowed and named. `PROVENANCE.md` is
the rule and `PERFORMANCE.md` section 9 the credits table: everything was
ported at technique level from permissively licensed sources (llama.cpp MIT,
vLLM and SGLang Apache-2.0, Basalt MIT, TRT-LLM Apache-2.0, and papers) or
measured here. AGPL sources (Atlas among them) are excluded by name. The
repository's own license is deliberately not chosen yet -- that decision
belongs to the maintainer.
