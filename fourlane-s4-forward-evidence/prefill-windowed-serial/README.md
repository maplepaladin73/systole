# prefill-windowed-serial — the ring-wrap interleaved arm is the one per-position attention shape left (8.71 probe)

CPU-only iteration: port 8011 was serving on the 5090 (~25.7 GB used), so no GPU run was made.
This is a probe + spec: it reads the shipped predicate from the tree, counts one chunk's
launches in the two arms, prices the difference from the repo's own calibrations, and leaves
the GPU gate file to run.

## What is unbuilt

After 8.69 (six elementwise families fused to eight-position twins) and 8.70 (eight KV writes
fused to one `kv_put_b8`), the remaining per-position shape in a chunk is `layer_res8`'s
interleaved attention arm:

```
if kv_batch_ok(kv, lane, l, pos0, PREFILL_K)? {
    kv_put_dev8(...)              // 1 launch
    kv_attend_dev8(...)           // 1 launch (kv_attn_batch_m over 8 positions)
} else {
    kv_put_dev(kv, ..., pos0 + j) // 8 launches
    kv_attend_dev(kv, ..., q_j)   // 8 launches
}
```

`kv_batch_ok` (glimmer_kv.blood) returns false for a windowed layer when `pos0 + 8 > cap` —
the 2048-position ring has wrapped. Once wrapped, position 0's window is the whole ring, so the
seven positions written after it land in the slots its seven oldest keys occupy; the write and
the read must stay interleaved position by position (8.6 measures this: it is a different
computation, not a rounding). So a windowed layer past the ring runs **16 launches a layer
call** where a global layer runs 2.

In a 262144-position fill — the operating point the roadmap names — the ring is wrapped for
every chunk after the first 256. All 39 windowed layers are serial.

| | batched arm | interleaved arm |
|---|---|---|
| launches a layer call (windowed) | 2 | 16 |
| launches a chunk (52 layer calls) | 104 | **650** |
| launches removable if the arm batched | — | **546** |

## Price (brackets from stored measurements; the GPU number is the gate)

Against the 8.70 measured batched chunk at 262144, head_all=true (53.32 ms):

| basis | removed launches | saving | share of 53.32 ms chunk |
|---|---|---|---|
| 8.69 measured calibration (4,760 removed -> 11.76 ms) | 546 | 1.35 ms | 2.5 % |
| 1.603 us / launch (host submission, 8.65) | 546 | 0.88 ms | 1.6 % |
| 267 ns / launch (trace ordinary gap, 8.65) | 546 | 0.15 ms | 0.3 % |

The attention side is also per position: the stored pre-8.69 trace shows the serial windowed
`kv_attn_partial` arm at 24 launches/chunk x ~27.8 us = **0.67 ms/chunk** of GPU work beside
4.17 ms for the full-span batched call. Bringing the ring-wrap arm to a batched eight-position
attention is the kernel work that attacks it (the batch arm is prefill attention over 8
query rows = the `kv_attn_batch_m` geometry already shipped for the unwrapped case).

## What would have to be built

One eight-position **wrapped-ring** attention kernel: block `j` (position `j`) reads the 8
cells this batch overwrites, snapshots them (a 7-slot ring hole), and resolves its reads
against either the ring or the snapshot — the branch is in the inner loop of every windowed
block, which is the cost 8.6 priced at ~12.6% for the pre-8.25 batch path and declared not
worth it. With the same launch-per-position plus snapshot discipline the kernels that ship now
(`kv_put_b8` / `kv_attn_batch_m`) use, the wrapper can keep block `j`'s arithmetic bit-identical
to a position's serial call: the only change is where the 7 overwritten cells live.

The `kv_put_b8` form (8.70) and the `kv_attend_dev8` batch arm (8.25) are the two building
blocks; a `kv_put_b8` for a wrapped ring is the same kernel with a snapshot argument.

## Survey (technique + credit)

Read for this probe, design only (no code copied):

- **TileLang** (Apache-2.0, `tile-ai/tilelang`) `examples/gemm_sm120/sm120_nvfp4_blockscaled_gemm.py`
  and `tilelang/cuda/op/gemm/gemm_mma_sm120.py` — the sm_120 NVFP4 block-scaled GEMM is a
  *tiled* GEMM (`block_M=128, block_N=128, block_K=256`, `T.mma_gemm_blockscaled`,
  `sf_layout="blockscaled_chunk_kmajor"`). Its relevance here is the tiling lesson it puts on
  record: a block owns a tile of rows and walks K in 256-dim chunks double-buffered, with the
  scale words staged in a packed u32 layout. That is the same shape as the shipped
  `gemm_nvfp4_tma` (8.25/8.44/8.45), so the prefill GEMM is already on a proven
  tiled-blockscaled design (814 GB/s, 8.45) and TileLang's example is not an obvious *new*
  lever for it.
- **vLLM** (Apache-2.0) `vllm/v1/core/sched/scheduler.py` — `token_budget`,
  `max_num_scheduled_tokens`, `long_prefill_token_threshold`: the per-step token budget that
  caps a long prefill. Already adapted as the duty cycle (8.16); no new mechanism.
- **SGLang** (Apache-2.0) `python/sglang/srt/managers/scheduler.py` — `event_loop_overlap`,
  `forward_stream` / `copy_stream`, `InflightStep`: launch the next batch before processing the
  last one's results. Note for this engine: the decode step is *batched across the lanes*
  (`forward_looped_res4`), so there is no independent decode stream to hide a chunk behind
  without a second stream and a redesign of the step's shared buffers — the duty cycle
  interleaves the two; the overlap idea does not transfer as-is while the four lanes share one
  weight read (8.16).
- **FlashInfer** (Apache-2.0) `flashinfer/prefill.py` — plan/run split (`plan` computes the
  split/group geometry, `run` only launches). The engine already picks the group count per span
  from `kv_span_groups`; the plan/run split is why the group count can be a constant launch
  argument (the `_pos` forms, 8.55).
- **llama.cpp** (MIT) `src/llama-context.cpp` — CUDA-graph capture keyed on the batch shape;
  the decode graph is proven bit-identical and priced zero (8.56). The prefill-chunk graph is
  priced in 8.65 (5.3% ceiling) with three prerequisites named; 8.70 retired one of them.

The wrap-snapshot idea is the wrap the engine already treats as a correctness boundary (8.6);
the kernel work, not an external design.

## Evidence files

- `probe_launch_count.py` / `probe.log` — the launch census from the tree's `is_window` and the
  two-arm launch arithmetic, priced three ways against the 8.70 chunk.
- `gates.log` — CPU-only gate record and the GPU gate to run.

## Reproduce (CPU only)

```sh
python3 fourlane-s4-forward-evidence/prefill-windowed-serial/probe_launch_count.py
```
