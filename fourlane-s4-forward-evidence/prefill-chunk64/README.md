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
