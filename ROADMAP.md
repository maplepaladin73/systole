# systole — roadmap

## The aim

**Serve our own fine-tuned model, on our own GPU, from our own engine.**
v0.1 does that for one card: the looped Muse Glimmer 1.5 30B on the RTX 5090,
four lanes at 262K, loopback HTTP. The same engine on the DGX Sparks, with
expert streaming so a model larger than one card's VRAM spans the pair, is
the horizon item; everything between here and there is iterative.

## Where we are: v0.1.0

Shipped and measured (PERFORMANCE.md 8.29-8.61): the four-lane server with
per-lane state and independent scheduling; duty-cycle chunked prefill; the
prompt-prefix pool, bit-identically gated; speculative decoding (n-gram
drafting, greedy measured 2.56 accepted a verify at depth and 1.26x; the
lossless sampling-agreement path for temperature > 0); tensor-core attention
(5.5x a layer); the launch diet (nine host sync points onto the card); CUDA
graph capture proven bit-identical and priced an honest zero for the decode
step; the pack-swizzle (permuted NVFP4 codes, one u16 pair load where two u8
loads were). Decode step at 262144 over four lanes: 85.58 ms at the goal
start, 42.62 ms now, 93.85 tokens a second aggregate. 39 gates, all green.

## How development works here — the lessons, as rules

1. **Bench first, always.** No engine change without a probe that prices the
   candidate on its own harness first. The probes are kept in
   `fourlane-s4-forward-evidence/` and cited. This is how the repo can say
   "no" with a number: PDL was priced at a rounding error (8.41), staging
   depth at zero (8.42), decode graph capture at 0.996x (8.56) — none of
   them were argued, all of them were measured.
2. **Study open ideas, give credit, port the technique.** Read the
   permissively-licensed engines — llama.cpp (MIT), vLLM and SGLang
   (Apache-2.0), Basalt (MIT), TRT-LLM (Apache-2.0) — and the papers behind
   them, take the idea, write it in our own Blood and CUDA, and record the
   credit in PERFORMANCE.md and PROVENANCE.md. Never copy a file. AGPL
   (Atlas) is off the table by name. For a single engine with a single
   architecture and a custom model, the best ideas to steal are the ones
   measured against *this* rig's slices, not the ones fashionable in general.
3. **Gates on every change.** The 39-test suite passes on every merged tree,
   and a new feature lands with its own gate file (the `zz_s*` series). The
   parity gates against the golden checkpoint are the contract: a change that
   cannot prove it computes the same model does not merge.
4. **Measure at the operating point.** The 262K four-lane step is the
   yardstick; the claim goes in PERFORMANCE.md with the number attached.
   Negative results are written down at the same length as wins.
5. **Promote successive candidates.** Branch → probe → parity → engine
   change → gates → PR → merge → tag. One idea a branch, one idea a section
   in the notebook.

## The focus after 0.1: prefill

Decode is 42.62 ms a step and the memory system is the remaining wall; the
honest bottleneck for serving is **prefill**: 8.74 ms a position batched at
262K positions (0.63 h worst case to fill a fresh 262K lane, ~19 min at the
average span). Time-to-first-token is where the next milestone lives, in
evidence order:

1. **TileLang-generated prefill kernels** (Apache-2.0). The decode attention
   took 5.5x from a hand-written tensor-core route (8.49); the fused
   eight-position prefill attention is the analogous slice and the m4 route
   does not transfer directly (span grows per chunk). TileLang exists to
   sweep tensor-core tilings fast; study it as a candidate generator for the
   prefill attention and the prefill GEMM, bench-first as always: a probe
   that beats the fused call at 262K on the s7j instrument goes to parity,
   then to the engine.
2. **CUDA-graph capture of the prefill chunk.** The graph path is proven
   (8.54-8.56: capture and replay bit-identical on this rig) and was a
   measured zero *for the decode step*, which is GPU-bound with the launch
   diet already taken. The prefill chunk has a different shape — a
   host-issued chunk loop around bigger kernels, with the queue-drain
   signature 8.50 measured at nine sync points — so the decode negative does
   not settle it. Probe capture over one eight-position chunk at 262K;
   price it; ship only what the number says.
3. **Chunk pipelining.** vLLM's token-budget scheduler and SGLang's overlap
   scheduling (both Apache-2.0) hide prefill behind decode; our duty cycle
   interleaves them but does not overlap the chunk's attention with the
   step's weight read. A probe for a two-stream chunk/step overlap is the
   study item; the duty cycle N re-measures under it.
4. **The prefix pool does the rest.** For agent traffic against a shared
   system prompt, 8.29 already turns TTFT from O(prompt) to O(unique
   suffix); every prefill gain above multiplies through it.

Parked, research-class, behind the parity-gate question (do not start these
for speed alone): loop-native self-speculation — drafting sampled
continuations from the loop's own intermediate passes, the only drafter that
can pay for temperature > 0 lanes (8.59 measured n-gram drafting a
greedy-lane-only win); 4-bit KV on aged segments (TRT-LLM's mixed-precision
shape, visible degradation risk at 262K); lanes beyond four (paging and
preemption only become real then).

## Versioning and promotion

- **Checkpoints: 0.0.1 increments.** Every merged improvement is a checkpoint
  — branch merged, tag `v0.0.x` on main, one PERFORMANCE.md section with its
  measurement.
- **Milestones: 0.1 releases.** A milestone is a named capability or a
  measured band, tagged `v0.x.0`. v0.1.0 is the near-peer series
  (8.29-8.61): four lanes at 262K serving, 2.01x the goal-start step rate,
  spec decoding, prefix caching, 39 gates. The next milestone, 0.2, is the
  prefill: the target band is a 2x batched prefill rate at 262K, with the
  operating points re-measured at 8K / 32K / 262K once it lands.
- Can systole serve in production now? **Yes, within its measured
  envelope**: loopback, one GPU, four concurrent requests, token ids on the
  wire (text when the tokenizer is loaded), no oversubscription — the
  schedule admits four lanes and the gates hold them. Fresh deep contexts
  pay the prefill price above; shared prefixes do not. Improve prefill on
  main while it serves.

## Credits

The ideas here are borrowed and named; PERFORMANCE.md section 9 is the
credits table and PROVENANCE.md the rule. TileLang is Apache-2.0
(github.com/tile-ll/tile-lang); the engines and papers it joins there are
credited with every technique.
