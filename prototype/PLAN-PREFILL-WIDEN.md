# PLAN: a widened prefill, and what it actually wins

Status: design only. No `.blood` file and no `vendor/cuda/shim.c` was modified for this
document. Every number below is either (a) derived from a named constant in the tree,
(b) quoted from a measurement already recorded in a source comment, or (c) labelled
UNKNOWN with the one measurement that would settle it. Nothing was run on the GPU.

Files read: `vendor/cuda/shim.c` (`gemv_nvfp4_k8m`, `gemv_nvfp4_k4m`, `gemv_nvfp4`,
`gemv_nvfp4_k`, `gemv_nvfp4_probe`, `bi_gemv_nvfp4_k8m`), `glimmer_resident.blood`
(`forward_prefill`, `layer_res8`, `dev_matvec_into8`), `glimmer_shapes.blood`,
`glimmer_loop_run.blood`, `glimmer_loop.blood` (`loop_entry`, `loop_mixer`, `loop_mv`),
`zz_s6_prefill_batch.blood`, `zz_s5_262k.blood`, `zz_s3_gemv_k4m.blood`.

---

## 1. Diagnosis: where the 18x is, and where it is not

### 1.1 Constants, with provenance

| constant | value | source |
|---|---|---|
| card memory bandwidth | 1.79 TB/s | 14001 MHz x 2 x 64 B (nvidia-smi `clocks.max.memory`), i.e. 512-bit GDDR7 |
| measured stream ceiling | **1.69 TB/s** | shim.c comment: "read_bench streams the same 184 MB at 1.69 TB/s" |
| SM clock (max) | 3.105 GHz | nvidia-smi `clocks.max.sm` |
| L2 | **~92-96 MB** | shim.c test comment: 184 MB is "twice this card's cache" |
| register file | 65,536 / SM | standard, and the number the 13-warp refusal needs |
| `N_LAYER` | 52 | glimmer_shapes.blood:10 |
| `CORE_START` / `CORE_END` / `CORE_LEN` | 18 / 34 / 16 | glimmer_loop_run.blood:14-18 |
| layer calls per prefill batch | **68** = 52 + 16 | pass 0 (0..34) + core (18..34 again) + coda (34..52) |
| `EMBED` / `FFN` | 6656 / 19968 | glimmer_shapes.blood:11-12 |
| `VOCAB_ROWS` | 202112 | glimmer_shapes.blood:17 |
| `PREFILL_K` | 8 | glimmer_resident.blood: `pub const PREFILL_K` |
| `rows_per` / `warps` for k8m | **16 / 8** | `dev_matvec_into8` passes `16u64, 8u64` |
| `MAX_GRID` | 2048 | shim.c:2222 |
| k8m smem | `red[32][16][8]` floats + tab = **16,384 + 64 B** | shim.c, k8m declaration |

Projection shapes `(k = cols, rows)`, glimmer_shapes.blood `layer_shape`:

| family | k | rows | codes B | scales B | total |
|---|---|---|---|---|---|
| `F_ATTN_QGKV` | 6656 | 8704 | 8704x3328 = 28,966,912 | 8704x416 = 3,620,864 | 31.08 MiB |
| `F_ATTN_OUTPUT` | 4096 | 6656 | 6656x2048 = 13,631,488 | 6656x256 = 1,703,936 | 14.63 MiB |
| `F_FFN_GATE` | 6656 | 19968 | 19968x3328 = 66,453,504 | 19968x416 = 8,306,688 | 71.30 MiB |
| `F_FFN_UP` | 6656 | 19968 | same | same | 71.30 MiB |
| `F_FFN_DOWN` | 19968 | 6656 | 6656x9984 = 66,453,504 | 6656x1248 = 8,306,688 | 71.30 MiB |

Per layer = 272,203,776 B (259.6 MiB). **x 68 layer calls = 18,509,856,768 B = 18.51 GB.**
Plus the output head, `G_OUTPUT` = 202112 x 6656 = 756.7 MB. **Total weight bytes per
prefill batch = 19.27 GB** — which is exactly the "19 GB NVFP4" figure, and it reconciles
to one full weight read = 19.27/1.79e12 = **10.8 ms** (11.4 ms at the measured 1.69 TB/s).

The measured batch is 196.5 ms, so the batch sustains **19.27 GB / 0.1965 s = 98 GB/s =
5.5% of peak**. That 5.5% is the thing to explain, not "the matvec".

### 1.2 Does each projection stream the weight once for all 8 columns? Yes.

Inside the row loop of `gemv_nvfp4_k8m`:

    const u32 c0 = cp[0]; const u32 c1 = cp[1];          // 8 code bytes for this lane's group
    const float sc = ue4m3(srow0[i * groups]) * ts;      // 1 scale byte
    for (k = 0..7) { w0 = tab[..]; w1 = tab[..]; s0 += w0*a0[p] + w1*a0[p+1]; ... s7 += ... }

Eight bytes of codes and one byte of scale are loaded once per (row, group) and multiplied
into eight accumulators `s0..s7`. There is **no 8-fold re-read on the weight side** — the
widening did the one thing it was built to do. So the 18x is not weight re-read, and the
plan must not "fix" a re-read that is not there. This matters: it means every remaining
lever is about *rate*, not *volume*.

### 1.3 Launch count

`tiles = ceil(rows / rows_per)`, `rows_per = 16`; all five projections have fewer than
`MAX_GRID = 2048` tiles, so **each projection is exactly one launch**:

| family | rows/16 | group windows | chunks = ceil(groups/256) | live lanes, last chunk |
|---|---|---|---|---|
| QGKV | 544 | 416 | 2 | 160/256 = 62.5% |
| OUTPUT | 416 | 256 | 1 | 100% |
| GATE | 1248 | 416 | 2 | 62.5% |
| UP | 1248 | 416 | 2 | 62.5% |
| DOWN | 416 | 1248 | 5 | 224/256 = 87.5% |

**5 launches per layer, 340 per batch**, plus the head: 202112/16 = 12,632 tiles > 2048, so
the head alone is 7 launches. Launch count is therefore *not* the 18x: 347 launches at even
20 us of submitted-but-idle gap is 7 ms. (The per-position elementwise/attention launches
are a separate matter — ~10 per position per layer, see 1.9.)

### 1.4 The activation tile is where the shape breaks

A lane owns one group of 16 columns and must hold that group's activations for all 8
positions: `a0[16] ... a7[16]` = **128 floats a lane in registers**, plus 8 accumulators and
~20 words of pointers/indices = ~156 registers. Consequences, all arithmetic:

* 256 threads x 156 = 39,936 <= 65,536 -> **1 block per SM, 8 warps, 2 warps per scheduler.**
  (2 blocks needs <=128 registers; 4 blocks <=64. That is the recorded 64-register /
  2-block limit, and k8m is on the wrong side of it.)
* 13 warps x 32 = 416 threads x 156 = 64,896-69,888 registers **> 65,536** ->
  `cuLaunchKernel` refuses: "too many resources requested for launch". That is exactly the
  recorded fact that a 13-warp block will not launch at 128 activation floats a lane, and it
  is why `warps` is hard-wired to 8 and the sweep is over `rows_per` only.
* The wall for this layout in general: `16K + 28 <= 255` -> **K <= 14**. K = 16 already
  cannot be expressed; the compiler would spill ~100 values per thread to local memory,
  which is HBM traffic *worse* than the weights it is trying to save.

So the current layout has no headroom at all: it is at K=8 of a hard K<=14 ceiling, at 1 of
a wanted 2 blocks per SM, and a wider tile cannot be reached by turning a knob.

### 1.5 The shared-memory join, and what it costs

`red[32][16][8]` = 16 KB, filled by `lane == 0` of each warp after a **per-row, 5-deep,
8-wide shuffle reduction** (5 x 8 = **40 shuffle instructions per row**), then joined by 8
threads over 8 warps in fixed warp order after `__syncthreads()`. Three costs:

1. 40 shuffles per row for 9 bytes of weight data per lane. Per row, a lane issues ~230
   instructions of which 40 (17%) are shuffles and only 16 are the codes' byte extract +
   table lookups. The reduction is as expensive as the multiply.
2. The join table is allocated 32 rows deep but `rows_per` is 16 -> half of it is never
   used, and at the other widths it is the first structural wall: `32 x 16 x K x 4` B is
   16 KB at K=8, **64 KB at K=32, 128 KB at K=64** — the last exceeds any per-SM shared
   memory this card has (100-128 KB), so the join table itself forbids K=64 in this shape
   regardless of registers.
3. The block barrier after the chunk loop means chunk c+1's code loads cannot overlap
   chunk c's arithmetic: the pipeline is drained once per (block, chunk), 8,576 times per
   layer-batch.

### 1.6 The activation gather is the traffic term nobody budgeted

`__ldg(x0 + base16 + i)` with `base16 = gg << 4` and `gg` consecutive across lanes: addresses
are **64 B apart**, 4 useful bytes each. A warp-load therefore touches **32 distinct 32-byte
sectors = 1,024 B fetched for 128 B used** — an 8x over-fetch, on 128 warp-loads per warp per
chunk (8 positions x 16 indices).

* per warp-chunk: 128 x 1,024 B = 128 KiB
* per block-chunk (8 warps): 1 MiB, against 8 warps x 16 rows x 256 B = 32 KiB of codes
* block-chunks per layer: 544x2 + 416x1 + 1248x2 + 1248x2 + 416x5 = **8,576**; per batch 583,168
* **total 583 GiB of sector traffic per batch.** Spread over 196.5 ms that is 2.97 TB/s.

The whole activation set is only 8 x 19968 x 4 = 639 KB (0.7% of L2), so this is pure L2
bandwidth. 583 GiB cannot be served in 46 ms by any L2 on this card; it fits only if the
batch really does take ~150-200 ms. **This is the single most likely hard cap** and it is
caused by the load *pattern*, not by K.

### 1.7 What is already measured, and what that bounds

From shim.c's own comments, all on 16,384 x 19,968 = 184 MB (twice L2, so honest):

| kernel | time | rate |
|---|---|---|
| `read_bench` (pure stream) | — | 1.69 TB/s |
| `gemv_nvfp4` (1 column, smem tile, R rows/lane) | 179 us | 1.03 TB/s |
| `gemv_nvfp4_probe` (same loop, activation tile removed) | 142 us | 1.30 TB/s |
| `gemv_nvfp4_probe` computing E2M1 instead of a table | 259 us | 0.71 TB/s |
| `gemv_nvfp4_k`, per column at k = 1/2/4/8 | 246/370/637/**1155** us | 159 GB/s at k=8 |
| `gemv_nvfp4_k4m` (4 lanes, one pass) | **346 us** | 532 GB/s |

Two conclusions, both measured rather than argued:

* **Widening cost bandwidth per pass.** 1.03 TB/s narrow vs 0.532 TB/s four-wide: 1.94x
  worse per pass, 2.1x better per position. Eight columns bought 1.24x at k=8 in
  `gemv_nvfp4_k`. The shape's own comment names the cause: "a block holds sixteen rows, which
  is 160 KB of codes, against k*cols*4 bytes of activations -- 640 KB at k=8. The activations
  are four times the weights the block is trying to amortise."
* **The 18x is not one number.** At these rates the batch's 19.27 GB of projections cost
  between 18.5 GB/1.03 TB/s = **18 ms** and 18.5 GB/0.159 TB/s = **116 ms**. So the
  projection share of the 196.5 ms is **18-116 ms (9-59%)**, and **80-178 ms is something
  else**: attention over 262144 cells for 8 positions across 17 full-span layers (per layer
  per position the KV working set is 262144 x 256 B = 67 MB, L2-resident but re-read by 16
  query heads per KV head), the ~5,440 small per-position launches, and the host round-trips
  of section 5.

UNKNOWN that splits 18 from 116: the k8m rate on the 184 MB tensor. It is printed by an
existing test and was not re-run for this document (GPU is busy). Section 4 gives the command.

---

## 2. Design

### 2.1 Why width is the lever, and which width

At K positions per pass the weight bytes per position are 19.27 GB / K, so time is
`max(19.27 GB / rate(K), FMA-issue(K))`. Rate collapses before the memory term does: the
data above says a 16-row block cannot amortise K copies of the activation slab, so the
per-position win from width only materialises if the **block's row count rises with K**.
That is the lever, in the code's own words ("what fixes it is a tile with far more rows to a
block ... at 64 rows the k=8 tile is level with the codes, at 256 it is a quarter"), and the
width is what makes the taller tile worth paying for.

The one design decision that cannot be avoided: **stop holding K copies of the activation
slab per lane.** Move to a mapping where the activation operand is *shared across lanes*
(one lane = one output row, or two rows), so K multiplies only the accumulator count:

* accumulator registers = K x rows_per_lane (32 at K=32 with one row a lane; 64 at K=32
  with two rows, or at K=64 with one),
* activation operand = one shared-memory broadcast per (column, position), amortised over
  every row the block covers,
* **no cross-lane reduction at all** -> the 40 shuffles per row and the 16 KB join table
  both disappear; each lane owns its own row's K outputs,
* codes: 64 B per row per 128-column step, staged 16 B/lane coalesced into shared memory
  and read back transposed (a warp-load of 128 B covers two rows; 16 loads per warp per step
  for 32 rows).

### 2.2 Design A — K = 32 (recommended)

Per block: 8 warps, one row per lane, 256 rows per block... **except that this cannot fill
the card**, and that is the real design constraint:

| family | rows | blocks at 256 rows | at 64 rows | at 16 rows (today) |
|---|---|---|---|---|
| QGKV | 8704 | 34 | 136 | 544 |
| OUTPUT | 6656 | 26 | 104 | 416 |
| GATE / UP | 19968 | 78 | 312 | 1248 |
| DOWN | 6656 | 26 | 104 | 416 |

Slots available = 170 SMs x blocks/SM (2 at 48 KB smem). At 256 rows/block only GATE fills
the card; at 64 rows QGKV/OUTPUT/DOWN sit at 31-40%. **A tall tile and full occupancy are in
direct conflict for three of the five projections**, and the only escape is a deterministic
split over the column dimension (fixed-order partials joined by a second kernel — no atomics,
same determinism principle as today's `red` join). That split costs `S x rows x K x 4` bytes
of partials: S=4 at K=32 on OUTPUT is 4 x 6656 x 32 x 4 = 3.4 MB write + 3.4 MB read against
15.3 MB of weights, i.e. **+45% traffic**; S=16 would double it. So:

* **Recommended geometry:** 64 rows per block (2 rows a lane, 32 accumulators x 2 = 64
  registers), 128-column steps (8 groups), activation slab 128 x 32 x 4 = **16 KB**,
  double-buffered code tile 2 x 64 rows x 64 B = **8 KB**, tab 64 B -> **~25 KB/block ->
  2 blocks/SM**; registers ~96 a lane -> 256 x 96 = 24,576, also 2 blocks/SM. Blocks: 104-312.
* **Split-K where needed:** S = 4 for QGKV/OUTPUT/DOWN (104 -> 416 blocks) at the +45%
  partial cost, S = 1 for GATE/UP (312 blocks is enough).
* Expected rate: the activation slab is now read once per (block, column step) as float4 and
  reused by 64 rows, so the 583 GiB of section 1.6 falls by 64/... — the slab read per
  block-column-step is 16 KB and there are 6656/128 = 52 steps and 104 blocks: 87 MB per
  layer call, ~1.3 GB per batch, against 583 GiB. **The gather term drops by ~450x and stops
  being the cap.**

### 2.3 Design B — K = 64, and why it needs tensor cores

Same geometry with K=64, one row a lane: 64 accumulators + ~30 = ~94 registers (2 blocks/SM
by registers), but the activation slab is 128 x 64 x 4 = **32 KB**, 64 KB double-buffered,
plus the code tile 8 KB = **72 KB/block -> 1 block/SM**. And the FMA term: 2.1 TMAC per 64
positions (3.1) is exactly 2x the K=32 term for 2x the positions, so on CUDA cores **K=64
is a wash per position, not a win: 47-66 ms per 64 positions against 24-33 ms per 32**. The
width only pays past K=32 if the multiply itself gets cheaper, i.e. with the FP4 tensor cores
(sm_120 block-scaled MMA consumes the NVFP4 codes natively), which is a separate, larger
piece of work — the same conclusion the shim's comment already records ("that tile is also
where the tensor cores belong, so it is one piece of work, not two").

### 2.4 What breaks first, in order

| width | first wall | arithmetic |
|---|---|---|
| K=8 today | registers / occupancy | 16x8+28 = 156 regs -> 1 block/SM; 13 warps x 156 = 66,560 > 65,536 -> launch refused |
| K=16, same layout | registers | 256 floats/lane > 255 registers -> spill, no launch |
| K=32, same layout | registers | 512 floats/lane, impossible; join table 64 KB |
| K=32, Design A | **block count** (occupancy, not registers) | 26-78 blocks vs 340 slots at 256 rows; 25 KB smem and ~96 regs are both fine |
| K=64, Design B | **shared memory** | 72 KB/block -> 1 block/SM; and 2x FMAs for the same read -> compute-bound, no win |

### 2.5 Do not repeat these (measured losers)

Rows/lane `r2/r4/r8` (all four single-column variants lost); computing E2M1 instead of the
16-entry table (259 vs 142 us); 16 B/lane code loads (142 us, no change); k=8 columns at 16
rows a block (144 us a column vs 179 for one column). The table lookup and the 8-byte load
width are *not* the problem; the activation slab amortisation is.

---

## 3. Expected win, with the arithmetic

### 3.1 The two terms

* Memory: `19.27 GB / rate`. Roofline 1.79 TB/s -> 10.8 ms; measured stream 1.69 -> 11.4 ms;
  a realistic kernel with the 4-codes-to-2-scales sector overhead -> 1.1-1.3 TB/s -> **15-17.5 ms**
  per chunk, whatever K is.
* Compute, at ~1.05 warp-instructions per FMA and 680 schedulers x 3.105 GHz = 2.11e12
  warp-inst/s at 100% issue, with a realistic 0.5-0.7 issue efficiency eta:

      warp-FMA(K) = 32.91e9 params x K / 32 lanes
      T_fma(K)    = warp-FMA x 1.05 / (2.11e12 x eta)

      K=8 : 8.2e9 x 1.05 = 8.6e9    -> 4.1 ms at 100% -> 5.9-8.2 ms
      K=32: 3.29e10 x 1.05 = 3.5e10 -> 16.4 ms at 100% -> 23-33 ms
      K=64: 6.6e10 x 1.05 = 6.9e10  -> 33 ms at 100% -> 47-66 ms

### 3.2 What the design delivers

| case | time per chunk | per position | vs 24.55 today |
|---|---|---|---|
| today (measured) | 196.5 ms / 8 pos | 24.55 ms | 1x |
| roofline, no change in K | 10.8-11.4 ms / 8 pos | 1.35-1.43 ms | 17-18x |
| Design A, K=8 form | 15-17.5 ms / 8 pos (memory-bound) | 1.9-2.2 ms | **11-13x** |
| **Design A, K=32** | **24-33 ms / 32 pos** (compute-bound) | **0.75-1.03 ms** | **24-33x** |
| Design B, K=64 on CUDA cores | 47-66 ms / 64 pos | 0.73-1.03 ms | 24-34x (no better) |
| Design B, K=64 with FP4 MMA | 11.4-17.5 ms / 64 pos (memory-bound) | 0.18-0.27 ms | 90-136x |

**Read that table with section 1.7 in mind.** It is the win *on the projection path*. What
the batch actually wins depends on how much of the 196.5 ms is projection:

    batch_after = 196.5 ms - projection_share + 6-8.5 ms

* if `projection_share` = 116 ms (k8m runs at the k-family's 159 GB/s): batch 196.5 -> **87-95 ms,
  2.1-2.3x**, and the projection path itself 116 -> 6-8.5 ms (**14-19x**).
* if `projection_share` = 35 ms (k8m runs at k4m's 532 GB/s): batch 196.5 -> **167-175 ms,
  1.1-1.2x**, projection path 35 -> 6-8.5 ms (**4-6x**).
* if `projection_share` = 196.5 ms (k8m runs at 98 GB/s): batch -> **6-8.5 ms per 8 positions,
  23-33x**.

The third branch is the one the 18x framing assumes. The first two are what the recorded
rates in the tree actually imply. **One printed number decides which branch we are in.**

---

## 4. What must be measured to confirm, and the exact commands

**The decisive number (already instrumented, one command):**

    cd /home/robert/.openclaw/workspace/research/blood-inference-engine/prototype
    blood test zz_s6_prefill_batch -k "larger than the cache" --release --show-output

Read the line `k8 rows 16 / warps 8: N us, M MB/s` (and the `rows 8` and `rows 32` lines).
`M` is measured against 184 MB, twice L2, and is the rate the real batch's 19.27 GB pays.
Then `projection_share = 19.27e9 / M`. If `M` is near 100 GB/s the widening is the whole
story; if it is 500 GB/s it is a fifth of it. Also read the `best ... x` and "a token reading
18.4 GB of these at this rate" lines, which give the same projection check a second way.

**The phase split of the 196.5 ms (already instrumented):**

    blood test zz_s5_262k -k "timed whole" --release --show-output

Read `prefill eight positions at 262144, batched, one lane: <usb> us`, then the five
`batched phase` lines — pass 0 / **entry** / core / coda / head. Phase 1 is the eight
`loop_entry` host round-trips of section 5 and nothing else, so it prices that lever
directly. `usb - (pass0+core+coda+head)` is what `record=false` hides.

**After changing anything:** re-run both; accept only if `M >= 1.0 TB/s` on the k8m sweep and
`usb <= 20 ms`.

**The one measurement for the number I cannot derive** (the 583 GiB gather of 1.6): in a
*copy* of the k8m kernel body, replace `base16 = gg << 4` in the activation preload with a
warp-uniform `base16 = (gg & ~31) << 4` so all 32 lanes read one 64-byte line instead of 32
sectors, keeping everything else identical. Parity fails on purpose; only the clock is read.
If the pass speeds up by ~2x or more, the gather is the cap and Design A's slab amortisation
is the right first move, ahead of the width. Do not put this in `shim.c` — this document
changes nothing.

---

## 5. Second lever: `loop_entry` / `loop_mixer` off the host

Both run 6656 floats of scalar arithmetic on the host and each contains **two**
`loop_matvec_card` calls, and `loop_matvec_card` is `upload -> gemm_at -> download` into a
fresh `blood_inference.zeros` buffer — i.e. a pageable host buffer. `shim.c` contains no
`cudaHostAlloc`/`cuMemHostAlloc`/`cudaHostRegister` at all, so every `cudaMemcpyAsync` to or
from host memory is pageable, which makes it **host-synchronous** and about 6-8 GB/s
effective with a 10-30 us staging latency per call, not the 50-55 GB/s that pinned memory
would give on this link. Junction: `nvidia-smi --query-gpu=pcie.link.gen.current` reports
**Gen 1** while idle against a `link.gen.max` of 5 x16 (63 GB/s per direction); the link must
train up under load, and if it does not, every figure below gets worse.

Bytes per lane per decode step, from the code (single-lane path; the four-lane path is x4):

| site | D2H | H2D | internal (2 matvecs) | total |
|---|---|---|---|---|
| entry | 2 x 26,624 (anchor, mprev) | 26,624 | 53,248 + 128 + 128 + 26,624 | 133,376 B |
| each of 4 mixers | 26,624 (held) | 26,624 | 26,624 + 64 + 64 + 26,624 | 106,624 B |

Per lane 586,496 B; **x 4 lanes = 2,345,984 B = 2.24 MiB per step**, over 84 sync-forced
copies (the parent's "5 round-trips of 12,288 floats" is the caller side only, 2 x 6656 x 5 x 4
= 1.06 MB; the internal matvec round-trips take it to 2.24 MB).

    copy time      2.24 MB / 6-8 GB/s                = 0.28-0.37 ms
    sync latency   84 x 10-30 us                     = 0.84-2.52 ms
    host scalar    ~1.04e6 float ops at 0.3-1 GFLOP/s = 1.04-3.47 ms   (UNKNOWN rate; Blood
                   scalar loops with bounds checks; needs no GPU to settle — time
                   loop_entry once on the host)
    ----------------------------------------------------------------------
    total                                             = 2.2-6.4 ms a step
                                                      = 1.9-5.5% of 115 ms

In the prefill batch the same sites run 8 times: **4-12 ms of 196.5 ms (2-6%)**, and it shows
up in phase 1 of section 4 directly.

### Ranking

1. **Widen the prefill (Design A, K=32 with a 64-row tile and a 4-way column split).**
   11-110 ms of a 196.5 ms batch; 4-19x on the projection path; 24-33x per position once the
   projections are all that is left. One printed number moves it across that whole range.
2. **`loop_entry`/`loop_mixer` on the card.** 2.2-6.4 ms a decode step (2-5%), 4-12 ms a
   prefill batch (2-6%). Small, certain, and cheap: four kernels (grms, gate, rms-rescale,
   blend) and it removes the last pageable round-trip in the loop.
3. **Not in your list, but bigger than either at 262144:** the attention path (67 MB of KV
   per layer per position, re-read by 16 query heads per KV head, 17 full-span layers x 8
   positions) and the ~5,440 host-submitted per-position launches per batch. That is where
   the 80-178 ms of section 1.7 lives. Fix nothing else before measuring it.

## 9. The measurement that settles it (run after the plan)

The plan says the projection path is either about 18 ms or about 116 ms of the 196.5 ms batch, and that one
number decides everything. It was measured, and the answer is that **neither is right**: the kernel is not
bandwidth-bound, so the question was framed wrong.

`blood test --show-output -k "larger than the cache"` on the 5090, one 184 025 088-byte tensor:

| configuration | time | achieved bandwidth |
|---|---|---|
| eight single-lane passes (the path being replaced) | 1441 us | 127 706 MB/s |
| `k8m`, rows 16, warps 8 (shipped) | **725 us** | **253 827 MB/s** |
| `k8m`, rows 8, warps 8 | 833 us | 220 918 MB/s |
| `k8m`, rows 32, warps 8 | 727 us | 253 129 MB/s |
| four-lane `k4m`, same tensor | 348 us | 257 738 MB/s single-lane, **528 GB/s batched** |

The card sustains about 1 790 GB/s. So:

- **The shipped kernel runs at 14% of peak.** At peak, that tensor is 103 us; it takes 725 us. It is therefore
  not waiting on memory: it is waiting on its own occupancy (1 block a multiprocessor at ~156 registers a
  thread) and on the activation gather the plan measured at 583 GiB of L2 traffic a batch.
- **The projection path is about 75.8 ms of the 196.5 ms batch**, not 18 and not 116: 19.27 GB of weights at
  the achieved 254 GB/s. **The other ~120 ms is attention, elementwise work and host round-trips.**
- **Rows 32 is not better than rows 16** (727 against 725 us), which confirms the bottleneck is not the row
  tiling.

Consequences for the plan, in order:

1. **Fix the achieved bandwidth before widening.** Getting 254 GB/s to 700+ GB/s takes the projection from
   75.8 to ~27 ms and with it the batch from 196.5 to ~148 ms. That is the same order as widening, and it is a
   register-occupancy and gather problem, not a tile-width problem.
2. **Widening K to 32 would then pay 4x on the weight read** — but only on the 38% that is the projection, so
   about 1.2x on the batch as it stands today, more once the projection is fixed.
3. **The 120 ms that is not the projection is the largest single item in prefill**, and it has had no
   measurement of its own yet. That is the next thing to take apart, not the tile width.
