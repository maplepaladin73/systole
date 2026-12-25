# Provenance: what systole is built from, and what it is not

`systole` is an independent engine. It is not a fork, a port or a derivative of any other engine's source,
and no file in this repository is a copy of one.

## What we work from

1. **The model's own bytes and its published architecture.** Muse Glimmer 1.5 is Apache-2.0. Its weights,
   its quantisation recipe (NVFP4 planes: E2M1 codes, UE4M3 block scales, an FP32 tensor scale) and its
   architecture are published by Meta, and the architecture is what `MUSE-GLIMMER.md` describes.
   `PACK-FORMAT.md` describes the container we read. Both are facts about a data format, and a program that
   reads a format and runs an architecture is interoperability, not derivation.
2. **The model file itself, as measured.** Where a description leaves room — the byte order of two codes in
   a byte, the tile a block scale sits in, the row padding — we determine it from the bytes with our own
   reader (`tools/pack_ref.py`) and pin it with fixtures. `fixtures/nvfp4` is that evidence.
3. **Observable behaviour of another engine, when we need an oracle.** A server's logits for a fixed prompt
   are a measurement, like a thermometer reading. Capturing them is how `basalt`'s own journal gave the bar
   to beat in `ROADMAP.md`, and it is legitimate to test against them.
4. **Another engine's documentation of the format**, when it describes the container or the architecture
   rather than its own implementation.

## What we do not do

- **No transcription.** We do not copy source, comments, doc-comment prose, identifier names, file layout,
  function decomposition or kernel structure from another engine into this repository.
- **No reliance on their expression.** Where an engine's documentation describes its *implementation*
  (its kernels, its scheduling, its caches) rather than the model, that description is not a spec. We design
  our own and measure it.
- **No shared code, headers or generated artifacts.** `vendor/` holds our own Blood bindings and one C shim
  we wrote; the CUDA kernels in it, including the NVFP4 GEMV, are ours, measured on this card (see
  `ROADMAP.md` for the shapes and the numbers that chose them).

## Where this was nearly blurred, and the correction

`systole`'s first description of the Glummer forward pass was read partly out of another engine's source,
because the pack's metadata does not record the order of operations and an implementation detail like
`q_scale / sqrt(head_dim)` decides whether the model works at all. That reading established *facts about the
architecture* — which are unprotectable and are also described in the model's own documentation — but it is
recorded here plainly rather than hidden, and the rule above now applies to how such facts get written down:

- `MUSE-GLIMMER.md` cites the model's architecture as the authority, and says where an ambiguity was
  resolved by observation.
- Our implementation is written from that document, in Blood, by us.

If a future reading of any other engine's source is needed to settle a fact, it is recorded in this file,
and nothing but the fact is carried across.
