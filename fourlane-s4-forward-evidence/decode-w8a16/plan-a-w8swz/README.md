# Plan A: W8A16 verify-kernel shared-memory swizzle (`BLOOD_W8A16_SWZ`)

Follow-up to the P4a kernel in `../` after `BLOOD_VERIFY_W8A16` put the 8-position
verify on `gemm_nvfp4_w8a16` (PRs #115/#117).

## Diagnosis

The kernel stages two arrays in shared memory per K chunk:

* `scode[slot][row * 128 + byte]` -- 128 B rows. A 128 B row is exactly one full pass
  over the 32 banks (4 B each), so the eight `g4` rows of a warp all start at bank 0 and
  each 16 B code piece accesses the same four banks for every row.
* `sxf[cb][token * 256 + k]` (f16) -- 512 B token rows. Again the eight `g4` token rows
  are four 128 B lines apart, so a warp's group read hits the same banks eight times.

The address arithmetic itself is identical with or without the variant, so this is a
layout change only.

## Change

`BLOOD_W8A16_SWZ=on` (default off; `on`/`1`/`true`/`yes`, same parser as the other
flags) selects `gemm_nvfp4_w8a16_swz` in the launcher `bi_gemm_nvfp4_w8a16`:

* `scode` producer stores 16 B piece `q` of row `r` at `q ^ (r & 7)`; the consumer
  reads piece `(g >> 1) ^ g4` (rows `r0` and `r1 = r0 + 8` share `r & 7`).
* `sxf` token rows are padded from 256 to 264 halves: 528 B = 4 banks + 16 B, so the
  eight `g4` rows start at eight distinct bank offsets.

The arithmetic, K order and split-K protocol are unchanged. The default
instantiation (`SWZ=false`) keeps the shipped layout and 46,084 B of shared memory.
The two entry points are exported from the same `BI_W8A16_SRC` source; the file
`w8a16_kernel_swz.cu` in this directory is extracted from the embedded literal for
review, not a second build input.

Provenance: the XOR-swizzle technique is basalt `src/kernels/cuda/window_gemm.cuh`
`swz` (MIT, already credited by the P4a kernel). The bank-conflict diagnosis for this
kernel's `scode`/`sxf` strides and the `sxf` row padding are ours, building on the
p64 v3 row-padding analysis in `vendor/cuda/shim.c`. Registry row: `docs/CREDITS.md`.

## Gates (GPU window 2027-01-01 20:12, both arms PASS)

Command, with the pack in `BLOOD_PACK`:

```sh
blood test zz_s18_w8a16.blood --release --show-output
BLOOD_W8A16_SWZ=on blood test zz_s18_w8a16.blood --release --show-output
```

* parity, 48 x 6656: worst |d| 6.866455e-5 (bound 0.05), 8/8 lanes agree; forced
  split-K `ks=3` 7.8201294e-5, 8/8 argmax lanes agree -- identical in both arms;
* cold five-shape rates (MB/s): default 1,105,682 / 1,109,594 / 1,246,923 / 1,239,106 /
  1,202,948; SWZ 1,421,123 / 1,451,531 / 1,539,559 / 1,538,608 / 1,494,763;
* ffn gate: 1.26 -> 1.54 TB/s (69.66 % -> 86.01 % of the 1.79 TB/s claim), 1.573x ->
  1.940x the two-w4a16-launch path;
* ptxas sm_120: default 98 regs, 46,084 B smem, 0 spills; SWZ 132 regs, 46,340 B smem,
  0 spills;
* exact bitwise comparison of the two variants through the C shim on the five layer
  shapes at auto `ks` and forced `ks=1,3`: 10/10 rows bitwise equal, 0 floats differ,
  both deterministic (`bitwise_report_20270101.json`).

`gate_default_20270101.log` and `gate_swz_20270101.log` are the raw gate outputs above.

## Served A/B (window 2027-01-01 20:56)

Four fresh processes in ABBA order (`off,on,on,off`), each with a warmup request and
then natural 1024/4096-token prompts, greedy, `gen=128`, default DFlash speculative
decoding.  At matched verify counts, per-verify time (decode ms / verifies):

| case | verifies | off ms/verify | on ms/verify | mean decode tok/s off -> on |
|---|---|---|---|---|
| 1024 s0 | 29 | 34.40 (R1) | 32.21 / 32.45 (R2/R3) | 162.1 -> 186.7 |
| 1024 s1 | 34 | 33.89 (R1) | 31.89 (R3) | 139.9 -> 152.2 |
| 4096 s1 | 30 | 50.97 / 51.08 (R1/R4) | 48.84 / 49.31 (R2/R3) | 157.3 -> 170.1 |

The 4096 s0 case is left out of the matched table because verify counts diverged
(off 37-38, on 36-41); its raw mean decode was 1765.5 ms off -> 1714.9 ms on.
Output hashes vary between fresh servers in both arms (pre-existing draft/verify
nondeterminism), so the bitwise kernel comparison above is the parity evidence.
The CPU env-parse arm `s18 plan A (CPU)` also passes.

## Note on the default instantiation

Both instantiations compile into one NVRTC module, so ptxas reschedules the default
kernel slightly: SASS instruction lines 2,112 -> 2,120 (IADD3 +13, IMAD +3,
LOP3.LUT -9, SHF.R.U32.HI -4), resources unchanged (98 regs, 46,084 B smem, 0 spills)
and default cold rates in the shipped range.  A separate module compile would keep
the default SASS byte-identical; not done in this slice.  No arithmetic change.
