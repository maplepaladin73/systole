# P2c — wiring the NVFP4 KV cells into the engine (CPU-only prep)

Port 8011 was occupied by the serving seat during this iteration, so this is a CPU-only
iteration on top of PR #41: the engine's `glimmer_kv` dispatch, the constructors the
production paths call, and the gate file `prototype/zz_s12_kv4_engine.blood`. **GPU gate
pending a free window; do not merge before it runs.**

## What the slice is

PR #41 landed the KV4 kernels (`kv_put4_b64`, `kv_attn_partial_m4_kv4`,
`kv_attn_partial_h32_kv4`) and their `cuda` wrappers, but no engine path called them. This
iteration makes the `glimmer_kv` wrappers dispatch on the layer's cell kind and switches the
three production cache constructors (`glimmer_serve4.blood`, `glimmer_serve.blood`,
`glimmer_prefix.blood`) to the fp4 variants; the default constructors stay int8 so the 31
existing gates that read `l.cells`/`l.scales` directly keep the int8 geometry.

| piece | change |
|---|---|
| `KvLayer` | new `fp4: bool` flag; `kv_new_ranged_split_fp4` allocates 288-B cells (no scales buffer) for global layers, int8 rings for window layers |
| byte accounting | `kv_layer_bytes_kind`, `kv_range_bytes_fp4`, `kv_bytes` counts the kind per layer |
| constructors | `kv_new_auto_fp4`, `kv_new_ranged_auto_fp4`, `kv_new_four_lane_fp4`, `kv_new_fp4`; the server / prefix pool / 4-lane pair call the fp4 forms |
| put path | `kv_write`, `kv_put_dev`, `kv_put_dev4`, `kv_put_dev8`, `kv_put_dev64`, `kv_put_dev4_tab` route to `kv_put4_b64` / `kv_put4_l4` / `kv_put4_l4_pos` |
| attend path | `kv_attend_dev`, `kv_attend`, `kv_attend_dev4`, `kv_attend_dev4_tab`, `kv_attend_dev64`, `kv_attend_dev8` route to `kv_attn_batch_h32_kv4` / `kv_attn_m4_kv4` / `kv_attn_m4_kv4_pos` |
| prefix copy | `prefix_copy` copies 288-B cells (72 floats a position) for fp4 layers and skips the scales copy |
| H32 kernel | `kv_attn_partial_h32_kv4` honours its `nbatch` argument (`end_max = npos + nbatch - 1`, tiles past `nbatch` return, epilogue guards `pb < nbatch`) so the 8-row tail arm can call it with `nbatch = 1`; `nbatch == 64` is unchanged |
| engine kernels | `gen_kv4_engine.py` splices `kv_put4_l4`, `kv_put4_l4_pos`, `kv_attn_partial_m4_kv4_pos` + launchers/FFI (`BI_KV4E_SRC`) |

## Decisions

- **fp4 is opt-in at the constructor**, not a default: 31 test files call `kv_new_four_lane`
  / `kv_new_ranged_auto` / `kv_new_auto` / `kv_new_sized` and then read `l.cells`/`l.scales`
  through int8 kernels directly. Only the production sites were switched.
- **fp4 decode attention is always the m4 shape** (`kv_attn_m4_kv4` / `_pos`): there is no
  scalar l4 kernel for 288-B cells, so `kv_attend_dev4`'s int8 wave branch is bypassed for
  fp4 layers. Its partial is the same `part8` layout and size.
- **the 8-row tail arm** (`layer_res8`, short prompts / spec verify) has eight separate q
  buffers, while the KV4 prefill kernel is the H32 contiguous 64-row geometry. `kv_attend_dev8`
  on an fp4 layer therefore runs the H32 kernel once a row with `nbatch = 1` (row j attends
  `npos0 + j` positions). Tails only, not the hot path.
- **window rings stay int8**: fp4 layers never wrap, so `kv_snap_dev64` / `_dev8` untouched.
- the `kv_put4_l4` kernel is the `kv_put4_b64` quantiser body run one block a lane; the
  `_pos` twin of `kv_attn_partial_m4_kv4` is verbatim except the `npos_tab[laneidx]` load.

## Files

- `gen_kv4_engine.py` — idempotent splice of `BI_KV4E_SRC` + launchers + FFI (`--apply` from
  the repo root).
- Gate: `prototype/zz_s12_kv4_engine.blood` — arms: structure, decode parity (4 lanes,
  m4-kv4), table arm bit-identical, chunk-64 parity via `kv_attend_dev64`, 8-row tail via
  `kv_attend_dev8`, single-position via `kv_attend_dev`, and an int8 window ring still taking
  the int8 path.
- `prototype/zz_s10_kv4.blood`, `zz_s11_kv4_h32.blood` — the `cells_host` double-fill fixed
  (the zero prefix would have made the host reference all zeros).
- `prototype/zz_s12_kv4_engine.blood` is listed in the GPU request.

## CPU gates run (all green)

- `gcc -fsyntax-only prototype/vendor/cuda/shim.c` — exit 0
- `python3 fourlane-s4-forward-evidence/prefill-chunk64/nvrtc_shim_check.py` — 18 parts,
  NVRTC sm_120 0 errors
- `blood check` — ok
- `blood build blood_inference.main --release` — ok
- `blood test zz_s12_kv4_engine.blood --list` — 1 listed, 0 refused
- `blood test` on the CPU-only suites: glimmer_math 7/7, glimmer_http 9/9,
  glimmer_sample 4/4, pack_engine 1/1, zz_s7b_tokens 4/4
- `python3 gen_kv4.py --apply` then `gen_kv4_engine.py --apply` — idempotent

## GPU request (when 8011 is free)

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s12_kv4_engine.blood --release --show-output
```

Expected: decode worst |d| <= 0.05 vs the host f32 reference over the dequantised cells;
table arm worst |d| == 0; chunk-64 / row-8 / single-position worst |d| <= 0.05; structure
assertions pass (fp4 flags, byte equality, window rings int8). Then `zz_s10_kv4.blood` and
`zz_s11_kv4_h32.blood`, then `zz_s5_262k`, `zz_s7k_decode_attn`, `zz_s7w_chunk64`,
`zz_s7g_attn`, `glimmer_kv`, the full suite, and the release build.
