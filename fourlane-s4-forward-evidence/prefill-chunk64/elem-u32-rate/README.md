# 9.7a The U32 elementwise twins at the chunk-64 shape: link fix + first measured arm (rate RED)

Iteration (CPU-only prep; port 8011 occupied by the seat, the 5090 held ~29 GB): fix the
`zz_s16_elem_u32.blood` link refusal of PR #45 and record the first arm the gate can now run.

## The link fix

`prototype/zz_s16_elem_u32.blood` was refused at link (`undefined reference to
bi_res_norm_u32`, `bi_elem_add_u32`, `bi_elem_silu_u32`, `bi_res_gate_u32`,
`bi_res_copy_u32`) even though `blood build blood_inference.main --release` was green. Cause: the
five forward declarations at the top of the U32 launcher block in `vendor/cuda/shim.c` were
written `static int32_t bi_*_u32(...)` while the later definitions are `int32_t bi_*_u32(...)`.
GCC accepts the re-declaration (the earlier `static` governs) and compiles the definitions with
internal linkage, so the shim object has only the `g_kernel_*_u32` globals and none of the
launcher symbols: `nm` on the object shows no `T bi_*_u32`. The engine link succeeds because
nothing on the engine path calls them yet (they sit behind `BLOOD_ELEM_U32`).

Fix: drop `static` from the five forward declarations (definitions unchanged). `nm` on the
compiled shim now shows `T bi_res_norm_u32` / `T bi_elem_add_u32` / `T bi_elem_silu_u32` /
`T bi_res_gate_u32` / `T bi_res_copy_u32`; the gate links and executes.

## The first measured arm (res_norm) — rate RED

The gate runs on the 5090. The first arm (64 x 6656 `res_norm`, the layer EMBED norm):

```
s16 res_norm: worst 3.5762787e-7 (bound 2e-6)                    parity PASS
s16 res_norm rate: *64 7.975 us, u32 14.327 us, ratio 0.557 x    rate  FAIL (gate <= 0.5x)
```

(u32 is 1.80x SLOWER than the shipped `res_norm64`.) The gate asserts after the first rate
arm, so the other four twins' rate arms did not run. This measurement was taken in the same
process as the serving seat (port 8011 listening, ~29 GB held by it): the absolute times are
contended, but the 1.8x gap is the shape.

## Why: the geometry at 64 rows (`probe_u32_geometry.py`, CPU-only)

The one-warp-a-row twin removes the 2 block barriers and the 32-entry `red[]` tree, but it also
collapses the launch to 4 rows a block / 128 threads:

| kernel | blocks | warps | warps/SM | elem/thr |
|---|---|---|---|---|
| `res_norm64` (shipped) | 64 | 2048 | 12.05 | 6.5 |
| `res_norm_u32` | 16 | 64 | 0.38 | 208 |

16 blocks on a 170-SM card is 0.09 blocks/SM: 10x below even a full one-wave fill, and each
thread walks 32x more elements with a serial `sumsq` dependency. The shipped kernel already
fills the card (64 blocks x 32 warps) and its 2 barriers are amortised over 6.5 elements a
thread. The rest of the slice is the same or worse (`elem_add64` shipped 2048 blocks / 16,384
warps -> twin 16 blocks / 64 warps = 256x fewer; `elem_silu64` 4096 / 32,768 -> 64 = 512x
fewer; `res_gate64`, `res_copy64` 256x fewer).

The reference shape is right for *many* rows (basalt's `rms_norm_weighted` grid
`ceil(rows/4)`, 4 warps a block); it needs `rows >= 4 * 170 = 680` to fill this card.
A chunk-64 layer call has 64 rows.

DRAM floor of the `res_norm` call: 3.4 MB / 1.79 TB/s = 1.90 us; the shipped kernel is at
23.9 % of it (7.975 us, sync-inclusive), so there *is* room in the slice — but not through this
twin's geometry.

## Decision

- The U32 twins stay behind `BLOOD_ELEM_U32` (default OFF, the shipped path is untouched) and
  **the switch must not be turned on** for the chunk-64 slice: the first arm is a measured
  geometry regression (rate RED at 0.557x of the gate the PR itself set).
- The link fix stays: it is what makes the gate runnable at all.
- Next lever for this slice, from the same probe: keep a block-per-row launch (64 blocks) and
  cut the per-row work instead — `float4` loads inside a 256-thread block-row norm (8-warp
  `red[8]`, one barrier) rather than one warp a row. That is a new design; it needs its own
  probe + gate, and a GPU window to price it.
- The other four twins' parity/rate arms remain to be measured in a free window
  (`zz_s16_elem_u32.blood`, see STATUS.md `GPU REQUESTED`).

## Files

- `probe_u32_geometry.py` / `probe_u32_geometry.log` — the CPU geometry table above.
- `prototype/vendor/cuda/shim.c` — the five declarations (`static` dropped).
- `prototype/zz_s16_elem_u32.blood` — header note on the measured arm.
- `PERFORMANCE.md` 9.7a, `PROVENANCE.md` note.
