# The systole pack

Our own weight file. One file, plain NVFP4, laid out for the kernel that reads it rather than for a
tensor-core tile load. The bytes are Meta's: nothing is requantised, so quality is the release's and
basalt's, and only the order changes.

## What the source is

`Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt` — Meta's `MIXED_PRECISION` export from NVIDIA Model
Optimizer of the quantisation-aware trained weights, with the DFlash 2 drafter and the vision tower
stored in the same file (`v.*`). The earlier fine-tune (`Amuse-Glummer-30B-v1-NVFP4.basalt`) and the
layer-loop adapter are retired: the loop brought no quality gain (2026-12-30), and the engine runs the
base Glimmer. Verified by reading it with `prototype/tools/pack_ref.py`, our own reader:

- Container: 64 KiB header (`BASALTMF`, v2) then 128-byte section entries; 7 sections, 19.31 GB.
  `meta` is 9.7 MB of JSON; `gguf` is 19,275 MB of tensor bytes; `tokenizer/*` carries vocab, merges,
  token types, the chat template.
- 1673 tensors: 352 `NVFP4_PLANES`, 663 `BF16`, 508 `F32`, 150 `MXFP8`.
- `NVFP4_PLANES` is exactly `rows * K / 2` bytes of E2M1 codes (two per byte, low nibble first) plus
  `rows * K / 16` bytes of UE4M3 scales (one per 16 values), with the scales in 128-row x 4-group tiles
  for a TMA load. A value is `E2M1(nibble) * UE4M3(scale) * tensor_scale`, the tensor scale being the
  FP32 `<stem>.scale` tensor. So 4.5 bits per weight: 0.5625 bytes.
- Confirmed on `blk.0.ffn_down.weight` (`[K=19968, rows=6656]`, tensor scale 1.6421e-4): mean -8.4e-07,
  std 0.00613, absmax 0.441, 92.8% nonzero. `blk.0.ffn_gate.input_scale` is 0.0614, the MLP's
  static activation scale, which the model was trained with and which the engine must apply.

## The model it holds

`museglimmer`: 52 layers, 39 sliding-window (window 2048, rotary) and 13 global (every fourth, no
rotary), hidden 6656, 32 query heads and 2 KV heads of 128, gated attention, SwiGLU MLP of width 19968.
**Dense, not MoE** — there is no expert routing in this model, so expert streaming is a problem for the
next model, not this one. Attention projections arrive pre-fused by rows as `attn_qgkv` (q, gate, k, v)
because the four share one tensor scale. Norms are BF16 and centred, so the engine applies `1 + w`.
The embedding and the output head have 202,048 rows, padded with zero rows to 202,112 (a multiple of
128). A DFlash 2 drafter (5 sliding-window layers over 5 tapped layers) is in the pack under `dflash.*`
for speculative decoding, and the vision tower under `v.*`.

## What we change, and why

One thing drives the design: decode reads every weight exactly once per token, so the only costs are
bytes and access pattern. 4.5 bits per weight is already there; the layout is what we can improve.

1. **Untile the scales once, at repack time.** The 128x4 tile exists to feed FP4 tensor cores through
   TMA. Our GEMV is a warp-per-row, bandwidth-bound kernel; tiles would mean index arithmetic and
   scattered 4-byte reads on every token. Untiled, a row's scales are contiguous bytes.
2. **Split each tensor into two planes, row-major: codes then scales (SoA).** A lane reads 16 contiguous
   bytes of codes (32 values) and 2 contiguous bytes of scales, all naturally aligned because `K` is a
   multiple of 32. No interleaving, no per-block padding: 0.5625 bytes per weight holds.
3. **Group by kernel call, not by tensor.** A group is everything one launch reads, so a token issues
   the fewest possible launches:
   - `attn_qgkv` — already one matrix upstream, kept as one.
   - `ffn_gate_up` — `ffn_gate` and `ffn_up` fused by us into one matrix, since both read the same
     activation; 2 x 19968 rows.
   - `attn_output`, `ffn_down` — one each.
   - `token_embd`, `output` — one each.
   That is four launches per layer instead of five, and 208 groups instead of 260 tensors. Each group
   is emitted as one contiguous record, so a group is one upload and one graph node later.
4. **Keep the nibble order.** Two values per byte, low nibble first, as Meta stores them. A permutation
   would cost a repack pass and buy nothing: the kernel already reads whole bytes.

## Layout of our file

```
header      4096 bytes, little-endian, magic "SYSTOLE1"
               u32 version, u32 group_count, u32 layer_count,
               then group_count records of 80 bytes:
                 name[48], rows u32, cols u32, flags u32, codes_offset u64, scales_offset u64
               then per group: tensor_scale f32, input_scale f32 (0.0 when the group has none)
codes       per group, rows * cols / 2 bytes, row major, 256-byte aligned
scales      per group, rows * cols / 16 bytes, row major, 256-byte aligned
config      the pack's `gguf_kv` geometry as JSON: arch, layers, hidden, ffn, heads, kv heads,
               head dim, sliding window, rotary bases, norm epsilon, softcap, vocab size
tokenizer   vocab.json, merges.txt, token_type.json, chat_template.jinja as length-prefixed blobs
```

Flags record whether a group carries an `input_scale` (the MLP's gate and up), whether its rows are a
stack of several source tensors (q/gate/k/v), and the source type so a reader can refuse what it cannot
dequantise instead of misreading it.

Alignment rule: every plane starts at a 256-byte boundary; a row of codes is `cols/2` bytes and a row of
scales is `cols/16`, both multiples of 16 for any `cols` that is a multiple of 32, which is every
projection in this model.

## Order of work

1. `tools/pack_ref.py` — our reference reader, done, validating the layout above against the real pack.
2. A Blood repacker: read the pack's container and tensors, write this format. No Python in the path.
3. A Blood NVFP4 kernel: f32 dequantise for the oracle, then a fused GEMV in the shape of the Q8_0 one,
   with parity tested against `pack_ref.py` on whole tensors and against basalt's own logprobs on a
   fixed prompt.
