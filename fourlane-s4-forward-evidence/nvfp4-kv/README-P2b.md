# P2b — NVFP4 KV cells for the **prefill** attention (H32 geometry), CPU-only prep

Port 8011 was occupied by the serving seat during this iteration (the 5090 held ~29 GB), so
this is a CPU-only iteration on top of PR #41: study, probe, kernel, generator splice, gate
file and CPU gates. **GPU gate pending a free window; do not merge before it runs.**

## Slice (measured, from `PERFORMANCE.md` 8.89/9.5 and `STATUS.md` 2026-12-28)

| slice | measured | floor | gap | refs read (path:line) | what they do | what we do | port | decision |
|---|---|---|---|---|---|---|---|---|
| prefill global attention H32, 17 calls a chunk-64 (int8 KV) | 1,589.7 us a call x 17 = **27.0 ms** of the ~76–83 ms chunk (8.89 / 9.5) | 138.4 MB int8 cells a call: 77.3 us @ 1.79 TB/s; **42.2 us** @ 1.79 TB/s for the 288-B KV4 cells | 20.6x above the card floor both ways | basalt `src/models/museglimmer/kernels/kv_fp4.cuh` (the N4 cell layout, 144 B a side), `.../gqa_prompt_i8.cuh` (staged f16 K/V tile, pack_h2, exp2 softmax), our `attn_h32_kernel.cu` (the v5 cp.async raw tile + padded k16/v16t staging) | int8 cells 512 + 16 B; the H32 v5 kernel stages 32 cells x 256 B raw via cp.async and dequantises int8 -> f16 into padded shared k16/v16t, scale applied to the score/P | 288-B KV4 cells (E2M1 codes + E4M3 scale per 16 channels, one cell a side); same H32 v5 block geometry, mma body and partial layout; the raw tile stages 32 positions x 160 B (K codes 64, V codes 64, K scales 16, V scales 16) and the block-cooperative dequant decodes E2M1 x E4M3 to the same padded f16 k16/v16t with the group scale folded in (ksf/vsf = 1.0) | new kernel `kv_attn_partial_h32_kv4` (twin of `kv_attn_partial_h32`); the same `kv_attn_combine_p64` fold; launcher `bi_kv_attn_batch_h32_kv4` + Blood wrapper `kv_attn_batch_h32_kv4`; global layers only | port; probe: 27.0 -> ~14.7 ms a chunk (−12.3 ms, −15 % of the chunk-64) at the measured int8 rate; gate parity <= 0.05 vs a host f32 reference over the dequantised cells, rate wall <= 1.05x the int8 H32 arm |

## Files

- `probe_kv4_h32.py`, `probe_kv4_h32.log` — CPU probe: cell bytes, traffic, floors, projected call/chunk time.
- `kv4_h32_kernel.cu` — `kv_attn_partial_h32_kv4`: the 32-cell prefill attention on 288-B NVFP4 cells.
- `nvrtc_check_kv4_h32.log` — NVRTC sm_120 compile check + ptxas (166 regs, 0 spills) + SASS histogram (64 HMMA, 12 LDGSTS).
- `gen_kv4.py` (extended) — idempotent splice of the literal + launcher + FFI into shim/sys/package/cuda.
- Gate: `prototype/zz_s11_kv4_h32.blood` (its `cells_host` double-fill fixed in the P2c pass).
- Engine wiring: `README-P2c.md`.

## Kernel notes (tightness checklist)

- Same geometry as H32 v5: 128 threads (4 warps) = 4 query positions x 16 heads of one kv head,
  32-cell tiles, grid (32, groups), 3 blocks/SM, 166 regs, 0 spills.
- Shared: k16 8,704 + v16t 8,704 + scales 512 + raw 5,120 = **23,040 B** (imm 4 blocks/SM headroom).
- cp.async 16 B pieces: 32 cells x 10 pieces (4 K code, 4 V code, 2 scale blocks) = 320 copies over
  128 threads x 3 iterations; XOR-swizzled within the 64-B code block (as the int8 kernel).
- Group scale folded into the staged f16 values via `mul.rn.f16x2` (code*scale exact in f16), so
  ksf/vsf are 1.0 and the mma body is H32 v5 unchanged (no rescale regression).
- Warp specialisation / double buffering / epilogue fusion: unchanged from H32 v5.
- `nbatch` (P2c wiring): the kernel honours its `nbatch` argument like the int8 batch_m
  kernel -- `end_max = npos + nbatch - 1`, blocks whose tile starts past `nbatch` return
  before staging, the epilogue guards `pb < nbatch`. `nbatch == 64` is bit-identical to the
  prefill arm; the 8-row tail arm (`kv_attend_dev8`) calls it with `nbatch = 1`.

## GPU request (when 8011 is free)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s11_kv4_h32.blood --release --show-output
```

Expected: `KV4H32_PARITY` worst |d| <= 0.05 (row 0 and row 63) vs the dequantised host f32
reference; `KV4H32_RATE` kv4_us <= 1.05 x int8_us on the same fixture, bytes_ratio ~0.545.
Then (not in this gate): wire global layers to KV4 cells in the prefill cache and re-run
`zz_s7w_chunk64`.

## Credits

- basalt `src/models/museglimmer/kernels/kv_fp4.cuh`, `gqa_prompt_i8.cuh`, `attn_mma.cu` (MIT) —
  the NVFP4 KV cell format, per-16-channel E4M3 scale and staged-f16 decode design.
- the RDNA 4/5090 has no `cvt.e2m1x2`: the E2M1 PRMT table + E4M3 bit-math decoder is the engine's
  own w4a16 decoder (P0), itself crediting basalt `nvfp4_grouped_mma.cuh`, vLLM Marlin and
  llama.cpp `mmvq.cu`.
- our own `attn_h32_kernel.cu` (8.89 v5) is the body this kernel twins.
