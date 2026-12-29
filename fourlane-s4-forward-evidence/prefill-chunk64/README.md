# P1: prefill chunk 8 -> 64 — the wide-chunk weight kernel (`gemm_nvfp4_p64`)

Section 8.84, CPU-only iteration (port 8011 occupied by the serving engine, 25.7 GB of the
5090 in use). The study is `STUDY.md` 2026-12-28 05:20; the gate is
`prototype/zz_s7t_chunk64_gemm.blood`.

## Roofline of the slice (measured numbers, `probe_chunk64.py`)

8-position chunk at 262144, head_all, depth 4 (§8.76c): **43.15 ms** = 5.39 ms/pos =
**185 tok/s**.

| slice | measured | floor | gap | industry kernel | what to port |
|---|---|---|---|---|---|
| weights, 68 layer calls, 18.51 GB | 23.67 ms (814 GB/s) | 10.76 ms (1.79 TB/s) | 12.9 ms | basalt `nvfp4_wide(nt)` | NT-wide mma tiles (`gemm_nvfp4_p64`) |
| full-span attn 17 x 698 us | 11.87 ms | 1.4 ms | 10.5 ms | basalt `gqa_prompt_f16.cuh` | 96-row query tile (PROWS=96, PBN=32) |
| wrapped window 51 x 38.6 us | 1.97 ms | - | - | - | share the KV tile across query rows |
| six elementwise families (8.66: 6.9 %) | 2.98 ms | - | - | - | already fused to one launch a family |
| rest (kv_put, loop, head 0.757 GB, sync) | 2.67 ms | 0.42 ms | 2.25 ms | - | - |

**The lever.** One weight pass is per CHUNK, not per position. 18.51 GB is read once
whatever the chunk width, so chunk 64 amortises the same 23.7 ms read over 8x the tokens.

| chunk | weight-pass rate 1.79 TB/s | 814 GB/s | 1.4 TB/s |
|---|---|---|---|
| 8 | 743 tok/s | 338 | 581 |
| 16 | 1,487 | 676 | 1,163 |
| 32 | 2,973 | 1,352 | 2,325 |
| **64** | **5,946** | **2,704** | **4,651** |
| 128 | 11,892 | 5,408 | 9,301 |

The P1 bar is **>= 600 tok/s** (3.2x the 185 now); the floor ceiling at chunk 64 is ~6,200.
One row tile's chunk of codes is 64 rows x (3328 B + 416 B) = 240 KB at K=6656, and a
64-token chunk's 8 token tiles x 240 KB = 1.92 MB, so the row tile's codes stay in L2
(~96 MB) across its token-tile blocks.

**The attention catch.** `kv_attn_partial_m` serves 8 query rows a call (8 warps = 8
positions). Chunk 64 = 8 such calls, so the full-span slice becomes 136 x 698 us =
**94.9 ms** — twice the 64-token weight pass — unless the prompt attention also gets a
wider query tile. Basalt's prompt geometry is the model for that half: `PNW=6, PROWS=96`
(6 positions x 16 heads, G = 32/2 = 16), `PBN=32` KV cells, so a 32-cell KV tile is read
once per 16 query heads (64/6 = 11 blocks per KV head a call instead of 1).

## Built this iteration (CPU-only)

`p64_kernel.cu` — `gemm_nvfp4_p64`, the 8.82 `gemm_nvfp4_w4a16` body generalized from 4
live + 4 pad token columns (NT=1) to NT token tiles of 8 (`P64_NT=2` -> 16 tokens a block):

* one decoded weight fragment feeds NT `mma.m16n8k16` f16 f32 tiles into `d[NT][4]`;
* activations staged as f16 in shared, 3-stage cp.async ring (16 B codes, 8 B scale
  half-rows), 128 threads, 64-row blocks, grid (row tiles, token tiles);
* token column = mma n-axis (`g4`), which replaces the decode kernel's `t4<2` 4-live/4-pad
  columns — one mma now serves 8 tokens.

`gen_p64.py` splices the kernel into the shim (`BI_P64_SRC`), the launcher
`bi_gemm_nvfp4_p64`, and the FFI `cuda.Gpu.gemm_nvfp4_p64(codes, scales, x, y, rows, cols,
ts, tokens)` (idempotent; `--apply`).

CPU validation of the kernel source (`NVRTC sm_120 rc=0`):

```
ptxas: 77 regs, 0 spills, 46,080 B static smem, 32 HMMA (NT=2 x 16 groups),
       32 LDGSTS.128 + 8 LDGSTS.64 (cp.async ring present)
```

NOT wired into `forward_prefill`: the 64-position loop and the 96-row attention are the
next iteration. `probe_chunk64.py` / `probe.log` are the pricing evidence.

## GPU gate (written before the window; exact command)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7t_chunk64_gemm.blood --release --show-output
```

* **parity**: `gemm_nvfp4_p64` (16 tokens) against 16 per-token `gemm_nvfp4_w4a16`
  references (that token's x row in lane 0, other lanes zero) on a 64 x 6656 real-width
  rectangle: worst |d| <= 0.05, every token's argmax agrees; tail arm (13 tokens vs 16)
  checks the odd columns stay untouched.
* **rate**: ffn gate shape (19968 x 6656, 74.76 MB) 8 tokens vs 64 tokens: the 64-token
  call must cost <= 1.5x the 8-token call (same weight read, 8x tokens).

CPU gates this iteration: `blood check` ok; `blood build blood_inference.main --release`
ok; `glimmer_serve4` 20/20; glimmer_math 5/7 (the 2 failures are `cuda.Live` GPU tests,
unavailable while 8011 serves — expected CPU-only).

## Credits

Design only, never transcribed. basalt `src/kernels/cuda/window_gemm_nvfp4.cu` (MIT) for
the `nvfp4_wide(nt)` register/tile shape and per-warp token-column base,
`window_gemm.cuh` (MIT) for the wider-tile budget and kHoldB rules,
`gqa_prompt_f16.cuh` (MIT) for `PNW=6/PROWS=96/PBN=32`; CUTLASS
`examples/79_blackwell_geforce_gemm` (BSD-3) for the sm_120 block-scaled geometry; vLLM
Marlin fp4 (Apache-2.0) and llama.cpp `mmvq.cu` (MIT) for the in-register decode lineage.
The 8-token-per-mma-tile layout and the token-column mapping are this engine's own.

## 8.87: the 64-position chunk wired through the loop (CPU-only)

The two P1 kernels (8.84c/8.86d `gemm_nvfp4_p64`, 8.86/8.86c `kv_attn_batch_h32`) were built
but `forward_prefill` was still the 8-position `layer_res8`. This wires the 64-position path:

* **`prototype/glimmer_prefill64.blood`** — `Res64` (flat `[64][n]` f32 buffers, 85 MB) and
  `forward_prefill64`: the same looped schedule as `forward_prefill` (pass 0, entry, sixteen
  core steps with mixers and LoRA adapters, coda, head) with one `layer_res64` per layer over
  all 64 positions, `dev_matvec_into64` through `gemm_nvfp4_p64`, one `kv_attend_dev64` per layer
  through H32 (`nbatch = 64`, `kv_snap_dev64` before a wrapped batch, per-row `kv_put_dev`/
  `kv_attend_dev` fallback for a non-windowed layer whose batch would pass the cache because
  H32's `end_max = pos0 + 63`).
* **`gen_chunk64.py`, `BI_CHUNK64_SRC`** — the 18 flat-row twins of the b8 family:
  `res_norm64`, `elem_add64`, `elem_silu64`, `res_gate64`, `res_copy64`, `res_qk64`,
  `kv_put_b64`, `kv_snap_b64`, `loop_entry_64`, `loop_mixer_64`, `res_lora_{a3,b3,a2,b2,a,b}_64`,
  `copy_flat64`, plus the standalone `kv_attn_combine_p64b`. Every body is the shipped kernel
  with the position slot flattened to `blockIdx.y` (or `.z`) and a row stride.
* **`glimmer_lanes.batch_step_duty`** — a chunk is `CHUNK64 = 64` positions when
  `plen - taken >= CHUNK64` (`forward_prefill64`, last row of logits stored for the next decode
  step); the tail stays on `forward_prefill` + `PREFILL_K` chunks. `Res64` lives in `LoopDev.r64`
  and `kv0`/`kv1` are `mut` through `batch_step_duty`/`batch_step`/`run_slots` (the lazy
  `part64` partials in `KvCache`).

Gate written before the GPU window: `prototype/zz_s7w_chunk64.blood`.

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7w_chunk64.blood --release --show-output
```

* **parity**: worst |d| < 0.28 over all 64 positions of `forward_prefill64` against 64
  single-position `forward_looped_res` runs, 64/64 argmax equal, and 4 decode steps after the
  chunk on both arms agree to < 0.28.
* **rate**: one chunk-64 <= 0.5x 8 x `forward_prefill` (head_all false, median of 3 each).
  Expected with the 8.86d / 8.86c kernels: weights ~29.7 ms + H32 ~47 ms + rest => ~85-90 ms a
  chunk-64 (~720-750 tok/s; P1 bar >= 600 tok/s).

CPU gates this iteration (port 8011 occupied, ~30 GB of the 5090 in use): `blood check`,
`blood build blood_inference.main --release`, gcc `-fsyntax-only`, NVRTC sm_120 of the 15-part
TU 0 errors, glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20,
pack_engine 1/1, zz_s7b_tokens 4/4, glimmer_kv budget 1/1.
