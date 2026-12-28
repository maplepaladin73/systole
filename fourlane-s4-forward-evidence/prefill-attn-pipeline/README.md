# 8.76 — prefill full-span attention: DEPTH-stage cp.async tile ring

The slice: the 17 full-span layer attention calls of the 45.3 ms eight-position prefill chunk
(`kv_attn_partial_m` through `kv_attend_dev8` / `kv_attend_dev8_wrap`). At the served
operating point (262136 positions, 8 positions, 170 groups) one call measured **826.8 us**
(8.72/8.75), 14.1 ms of the chunk, reading 134.2 MB at **162 GB/s**.

Why the wall is the load, not the math: the block is one (kv head, group) of 256 threads whose
eight warps are the eight batch positions, and it stages **one** 16-position tile per step
with plain `uint4` loads (4,096 B cells + 128 B scales), then two `__syncthreads()` around the
mma/softmax. Nothing is in flight while it computes: 340 blocks x 4,096 B = **1.39 MB**, 0.78 us
at the 1.79 TB/s card ceiling, against a measured **4.26 us a tile**. 8.75's m8 (warp-per-slice)
went 1.5-1.75x slower because it re-read the KV 8x and the 134 MB does not fit L2.

## What was built

`kv_attn_partial_mp2 / mp4 / mp8` — the shipped `kv_attn_partial_m` body verbatim (same
arithmetic, same 8.72 snapshot resolution, same `my_lo` / `my_live` masks, same clamp) with the
staging block replaced by a DEPTH-stage `cp.async` ring:

- one stage = 16 x 256 B cells + ksf[16] + vsf[16] = **4,224 B**;
- dynamic shared = 65,536 B split-f16 Q + DEPTH x 4,224 = **73,984 / 82,560 / 99,328 B**
  (sm_120 100 KB per-SM cap; 1 block/SM, like the shipped kernel);
- prologue: up to DEPTH tiles issued with `cp.async.cg` 16 B (cells) and `cp.async.ca` 4 B
  (scales), one `commit_group` a tile (empty groups when fewer tiles exist);
- walk: `cp.async.wait_group(DEPTH-1)` while `ti + DEPTH < ntiles` (all DEPTH most recent
  groups are real tiles) and `cp.async.wait_group 0` in the tail (8.76b: the wait no longer
  leans on an empty `commit_group` counting as a pending group), + one `__syncthreads()`,
  compute on stage `t % DEPTH` with the shipped body, then after the end-of-tile
  `__syncthreads()` issue tile `t + DEPTH` into the freed stage and commit. Same two
  barriers a tile.

`gen_pipeline_kernel.py` extracts the shipped kernel body from `vendor/cuda/shim.c` and emits
the twin CUDA source as a C string literal (`BI_KV_MP_SRC`, spliced before `BI_KV_M4_SRC`); the
generated twin is byte-reproducible from the shipped body. `--apply` splices it.

The Blood side: one new FFI pair (`kv_attn_batch_mp` in `cuda.blood`, `bi_kv_attn_batch_mp` in
`sys.blood` / `package.blood`, `bi_kv_attn_launch_mp` in `shim.c`), a `depth` parameter on
`kv_attend_dev8` / `kv_attend_dev8_wrap` (default 0 = shipped) and `layer_res8`, and
`BLOOD_ATTN_DEPTH` read once per chunk in `forward_prefill` (2 / 4 / 8; absent = shipped). A
zero-handle snapshot pair (`cuda.Buffer { handle: 0, bytes: 0 }`) means "no snapshot" in
`kv_attn_batch_mp`, mirroring the shim's shipped path.

## Price (probe_pipeline.py / probe.log), CPU-only

| depth | smem B | in flight MB | covers us | us a call @814 GB/s | @696 GB/s | chunk ms @814 / @696 |
|---|---|---|---|---|---|---|
| 1 (shipped) | 69,760 | 1.39 | 0.78 | 828 (measured) | 828 | 45.3 |
| 2 | 73,984 | 2.79 | 1.56 | 165 | 193 | 34.0 / 34.5 |
| 4 | 82,560 | 5.57 | 3.11 | 165 | 193 | 34.0 / 34.5 |
| 8 | 99,328 | 11.14 | 6.22 | 165 | 193 | 34.0 / 34.5 |

Rate -> chunk (17 calls): 1790 GB/s -> 75 us -> 32.5 ms; 814 GB/s -> 165 us -> 34.0 ms;
696 GB/s -> 193 us -> 34.5 ms; 500 GB/s -> 268 us -> 35.8 ms (-21 %); 350 GB/s -> 383 us ->
37.8 ms (-16.6 %). The lever is 9.5-12.8 ms of the chunk.

## Gate: `prototype/zz_s7s_attnpipeline.blood`

1. parity (262136 / 170 groups, 8 positions): depths 2/4/8 vs shipped `kv_attn_batch_m`
   **worst |d| = 0.0** (bit-identical); wrapped-ring snapshot arm (32-slot ring, pos0 30, the
   8.72 snapshot) and a tail arm (non-multiple-of-16 span, `ntiles` < DEPTH);
2. rate at 262136, groups 85 / 170 / 256, median of 5, depth 1 (shipped) vs 2 / 4 / 8;
3. chunk at 262144 (`head_all`) with `BLOOD_ATTN_DEPTH=2/4/8` against 45.3 ms.

## Status (8.76a: measured, then 8.76b: gate + tail-wait fix; GPU rerun pending)

The first GPU run (a free window) measured the ring at 262136 / 170 groups, median of 5:
shipped **810.2 us** a call -> depth 2 **689.9 us (1.174x)**, depth 4 694.8, depth 8 704.8;
groups 85: 784.5 -> 660.5 us (1.188x), groups 256: 1075.0 -> 917.4 us (1.172x). Chunk at
262144 (head_all): **45.32 ms -> 43.25 ms at depth 2** (-4.6 %; depth 4 43.33, depth 8
43.52). Full-span parity: worst |d| 0.0 at all three depths. The wrapped-ring snapshot arm
failed its assert (`worst |d| = 1.524` at depth 2) and the tail arm did not run.

8.76b (CPU-only; port 8011 listening, ~25.7 GB used) fixed what that failure exposed:

1. the gate aliased the batch's eight outputs into one buffer (`sc.out` x 8, `wsc.out` x 8)
   while `kv_attn_combine` launches one block per position and writes the same 32 x 128
   floats from all eight -- a race that is invisible when all eight outputs are equal (the
   full-span arm: same Q, no mask) but decides the answer on the wrapped arm, where the
   eight `my_lo` offsets differ. The gate now allocates eight output buffers per arm; the
   main arm also uses eight different queries so the `part8` fold is checked per batch;
2. the ring's wait is now `wait_group(DEPTH-1)` only while `ti + DEPTH < ntiles`, else
   `wait_group 0`, so a tail with fewer than DEPTH real tiles cannot lean on an empty
   `commit_group` (FlashInfer's `msa_sparse_decode_fp8kv_sm103/c12.cuh` `ISSUE` macro and
   CUTLASS `sm80_mma_multistage.hpp` prologue both commit empty groups positionally, so
   the old wait was probably fine, but the new one is correct either way and costs a few
   microseconds at the end of a long span).

CPU gates after the fix: `gcc -fsyntax-only vendor/cuda/shim.c` rc=0; NVRTC sm_120
(`nvrtc_check.py`) rc=0; `ptxas -v` mp2 125 / mp4 119 / mp8 120 regs, 0 spills (shipped m
127); `gen_pipeline_kernel.py` output == the `BI_KV_MP_SRC` block in `shim.c`; `blood
check` ok; `blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`); `blood
lint` no findings on the gate; CPU tests green (glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4).

Pending on a free GPU window: the wrap/tail parity arms, the rate sweep, and the chunk
with `BLOOD_ATTN_DEPTH=2/4/8`:

```sh
# card free (ss -ltn | grep 8011 empty, nvidia-smi < 20 GB used)
cd prototype
BLOOD_PACK=~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt \
  blood test zz_s7s_attnpipeline.blood --release --show-output
BLOOD_PACK=~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt BLOOD_ATTN_DEPTH=2 \
  blood test zz_s7s_attnpipeline.blood --release --show-output -k 262144
# ... 4 and 8; then the regression suite (zz_s6_prefill_parity, zz_s6_prefill_batch,
# zz_s5_262k, zz_s7p_wrapbatch, zz_s7n_prefill_sync, zz_s7j_bign)
```

CPU gates: `gcc -fsyntax-only vendor/cuda/shim.c` rc=0; NVRTC sm_120 (`nvrtc_check.py`) rc=0
(mp2/mp4/mp8 present); `ptxas -v` 125 / 121 / 120 regs, 0 spills (shipped m: 127);
`blood check` ok; `blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`);
`blood lint` clean on the new gate; CPU tests green (glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4).
