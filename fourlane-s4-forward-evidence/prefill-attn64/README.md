# prefill-attn64: the 64-position int8 prompt attention kernel (8.85, P1b)

The shipped full-span prefill attention (`kv_attn_partial_mp4`, the default depth) runs
256-thread blocks over 8 positions x 16 heads of one kv head (`kv_attn_batch_mp` with
`nbatch=8`), 698 us a call at 262136 positions / 170 groups (8.76c).  At chunk 64 that is
8 calls a layer: 17 full-span layers x 8 x 698 us = 94.9 ms of a chunk-64, twice the
64-token weight pass.

`attn_p64_kernel.cu` (spliced into the shim + FFI by `gen_attn_p64.py`) adds:

* `kv_attn_partial_p64` -- one call serves 64 query positions: block = 4 positions x 16
  heads of one kv head (warp w = position `tile*4 + w`, rows 16w..16w+15), 128 threads,
  32,768 B Q hi/lo f16 in shared + the shipped DEPTH-4 cp.async ring of 4,224 B stages =
  49,664 B -> 2 blocks/SM on sm_120's 100 KB cap, 8 warps/SM (same as the 8-warp shipped
  block at 1 block/SM).  Grid (2 kv heads x 16 query tiles, groups) = 32 x groups blocks
  a layer call (5,440 at 170 groups).  Arithmetic is the shipped `kv_attn_mp_body<DEPTH>`'s
  own in its order (split-f16 Q, 8 k-chunks of 16 dims, two n-tiles of 8 cells, cell
  scale multiply, `__expf` online softmax with quad shuffles, split-f16 P.V), raw partial
  layout `[position][head][group][130]` f32, the 8.72 wrapped-ring snapshot resolution,
  and the `my_lo`/`my_live` masks with `end_max = npos + 63`.
* `kv_attn_combine_p64` -- folds `[positions][32][groups][130]` into contiguous
  `[positions][32][128]` (same arithmetic and order as the shipped `kv_attn_combine`).
* `bi_kv_attn_batch_p64` launcher + `cuda.Gpu.kv_attn_batch_p64(cells, scales, q, o, part,
  npos, nbatch, cap, groups, windowed, snap_cells, snap_scales)`; `q`/`o` contiguous
  `[nbatch][32][128]` f32, `nbatch` 1..64.

Not wired into `forward_prefill` yet (the 64-position loop, `PREFILL_K` 8 -> 64, 64 `Res`,
64-position kv_put/snap and an 8x `part8` are the next iteration's work).

## Files

* `probe_attn64.py`, `probe.log` -- CPU-side pricing: the slice, the geometry, the smem /
  occupancy table, the 64-position partial table (181 MB at 170 groups), and the
  1.4 TB/s-weight-gate chunk-64 arithmetic.
* `attn_p64_kernel.cu` -- the kernel source (standalone for NVRTC, spliced into the shim).
* `gen_attn_p64.py` -- idempotent splice of the source literal, kernel registration, the
  launcher and the Blood FFI (`--apply`; dry run without).
* `nvrtc_check.py` -- NVRTC sm_120 compile + ptxas stats of the kernel file alone
  (128 regs, 0 spills, 1 barrier for `kv_attn_partial_p64`; 35 regs for the combine).
* `nvrtc_shim_check.py` -- compiles the full shim translation unit (all `bi_src_parts`,
  including this source) with NVRTC for sm_120: 0 errors.

## Gate (GPU window, `BLOOD_PACK` set)

`prototype/zz_s7u_attn_p64.blood`:
* parity: 64 distinct queries through `kv_attn_batch_p64` against 8 calls of the shipped
  `kv_attn_batch_m` (8 positions each) at 262136 / 170 groups; folded-output worst |d|
  <= 0.05;
* rate: median of 3 p64 calls vs 3 x 8 shipped calls; gate p64 <= 8 shipped x 0.5.

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7u_attn_p64.blood --release --show-output
```

CPU gates run this iteration: `blood check`, `blood build blood_inference.main --release`,
gcc `-fsyntax-only` on the shim, `nvrtc_shim_check.py` (0 errors), glimmer_math 7/7,
glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1,
zz_s7b_tokens 4/4.
