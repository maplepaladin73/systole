# P2 — NVFP4 KV cells for the global layers (CPU-only design and probes)

Port 8011 was occupied by the serving seat during this iteration (the 5090 held ~25.7 GB),
so this is a CPU-only iteration: roofline, format probe, kernel, generator, gate file and
CPU gates. The GPU gates are in `prototype/zz_s10_kv4.blood` and are queued via
`GPU REQUESTED` in `STATUS.md`.

## Slice (measured, from `PERFORMANCE.md` 8.47/8.49/9.5 and `STATUS.md`)

| slice | measured | floor | gap | refs read (path:line) | what they do | what we do | port | decision |
|---|---|---|---|---|---|---|---|---|
| decode attention, 4 lanes @262144, 17 global-layer calls (int8 KV) | 775.2 us a layer x 17 = **13.18 ms** of the 37.78 ms step (m4, 692 GB/s cells-only) | int8 cells 9.13 GB: **5.10 ms** @ 1.79 TB/s, 6.52 ms @ 1.4 TB/s | 2.0–2.6x above the card floor | basalt `src/models/museglimmer/kernels/kv_fp4.cuh:16-50` (`kv4_scale_code` E4M3 amax/6 satfinite, `kv4_code` E2M1 ties-to-even thresholds, `kv4_decode8`), `.../attn.cu:139-152` (quantise per 16-channel group), `.../attn_mma.cu:212-236` (stage_raw 128-B raw row, decode in registers at fragment read), `include/basalt/models/museglimmer/kernels.hpp:63-77` (`kv_cell_bytes` N4 = 144 B, `layer_kv` N4 on global layers only) | nvfp4 cells: E2M1 codes + E4M3 scale per 16 channels, no tensor scale; 144 B a cell (codes 128 B + scales 16 B), K+V 288 B/position vs int8 528 B; decode-on-read in registers feeding the same f16 mma; code*scale exact in f16 | int8 cells 512+16 B, per-head absmax/127 scale, scalar dot/mma through `kv_attn_partial_m4` | new write (`kv_put4_b64`) + read (`kv_attn_partial_m4_kv4`) formats; global layers only, window rings unchanged | port; probe: decode 13.18 → ~7.41 ms at the measured 692 GB/s rate (−5.77 ms, −15 % of the step), prefill 27.0 → ~15.2 ms, VRAM −4.28 GB (17 non-window layers) |
| prefill global attention H32, 17 calls a chunk-64 (int8 KV) | 1,589.7 us a call x 17 = **27.0 ms** of ~69–83 ms chunk (8.89) | 134 MB codes a call: 74.9 us @ 1.79 TB/s, 95.7 us @ 1.4 TB/s | ~16–21x | same refs | same | same (only the global layers reach the full-span H32 arm) | same decision |

## Files

- `probe_nvfp4_kv.py`, `probe.log` — CPU probe: cell sizes, traffic, floors, VRAM, format
  round-trip (E2M1 thresholds, E4M3), fp16 exactness of `code*scale`.
- `nvrtc_check_kv4.py`, `nvrtc_check.log` — CPU-only NVRTC sm_120 compile of `kv4_kernel.cu`
  (ptxas registers/spills/shared, SASS histogram) + format round-trip and E4M3 encoder checks.
- `kv4_kernel.cu` — `kv_put4_b64` (64-position write, 288-B cells) and
  `kv_attn_partial_m4_kv4` (the m4 geometry reading 288-B cells, decode in registers,
  per-16-channel E4M3 scale folded into the K and V fragments, partial layout m4's own).
- `gen_kv4.py` — idempotent splice of the kernel + launchers + FFI (`--apply`).
- Gate: `prototype/zz_s10_kv4.blood`.
- Study: `STUDY.md` (P2 entry, 2026-12-28).
- Engine wiring (P2c): `README-P2c.md`, `gen_kv4_engine.py`, gate `prototype/zz_s12_kv4_engine.blood`.
  The `zz_s10_kv4` host reference's `cells_host` build was fixed (the extra zero-fill
  would have prepended `ncell` zero bytes and made the reference all zeros).

## Format

One position = K 144 B + V 144 B = **288 B** (basalt `kv_cell_bytes(KvType::N4)`: codes
`[n_kv][hd/2]` = 2×64 B, then scales `[n_kv][hd/16]` = 2×8 B, padded to 16 B). Per 16-channel
group: scale = E4M3(amax/6, min 6·2⁻⁹, satfinite), codes E2M1 round-to-nearest ties-to-even
against the decoded scale, no tensor scale. `code * scale` is exact in fp16 (verified over all
127 scales x 16 codes). sm_120 has no `cvt.rn.f16x2.e2m1x2`, so the decode uses the w4a16
PRMT magnitude table + E4M3 bit-math (verified bit-exact on CPU against
`__nv_cvt_float_to_fp8` on 280k inputs).

## CPU gates run (all green)

- `python3 fourlane-s4-forward-evidence/nvfp4-kv/probe_nvfp4_kv.py` — PASS
- `python3 fourlane-s4-forward-evidence/nvfp4-kv/nvrtc_check_kv4.py` — PASS
  (m4_kv4: 127 regs, 0 spills, 28,672 B smem; put4_b64: 22 regs, 2,560 B smem)
- `python3 fourlane-s4-forward-evidence/prefill-chunk64/nvrtc_shim_check.py` — 16 parts,
  NVRTC sm_120 **0 errors**
- `gcc -fsyntax-only prototype/vendor/cuda/shim.c` — exit 0
- `blood check` — ok
- `blood build blood_inference.main --release` — ok
- `python3 gen_kv4.py --apply` — idempotent (second run reports "already spliced")

## GPU request (when 8011 is free)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s10_kv4.blood --release --show-output
```

Expected: parity worst |d| <= 0.05 vs the dequantised f32 reference; `KV4_RATE` shows
`kv4_gbs >= int8_gbs` on the same fixture (and `bytes_ratio` ~0.545). Then (not in this gate):
the step-level `zz_s5_262k`, a parity re-check of the engine's decode tokens, and the full
suite before wiring the engine's global layers to the KV4 path.

## Credits

- basalt `src/models/museglimmer/kernels/kv_fp4.cuh`, `attn_mma.cu`, `attn.cu`,
  `include/basalt/models/museglimmer/kernels.hpp` (MIT) — the NVFP4 KV format, quantiser
  thresholds, cell layout and in-register decode design (technique-level port; the code is
  our own).
- vLLM `vllm/v1/attention/backends/flashinfer.py` (Apache-2.0) — `NVFP4AttentionSpec` page
  format (packed fp4 data + float8_e4m3fn scales per 16), cross-check.
- FlashInfer `flashinfer/prefill.py` (Apache-2.0) — nvfp4 KV dtype and append API, cross-check.
- The PRMT E2M1 magnitude table / E4M3 bit-math decoder is the engine's own w4a16 decoder
  (P0), which itself credits basalt `nvfp4_grouped_mma.cuh`, vLLM Marlin, llama.cpp `mmvq.cu`.
