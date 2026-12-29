# P2 — NVFP4 KV for the 13 global layers (2026-12-29)

Branch `perf/kv-fp4` on top of `7410326` (main-v0.1.0+9.5). See PERFORMANCE.md 9.6.

## What this changes

13 of the 52 layers hold a full-context KV cache (`!is_window(l)`); the 39 windowed layers keep
their 2048-position int8 ring untouched. In the four-lane server at 262144 context the 13 global
layers are 7.20 GB of int8 caches; NVFP4 cuts them to 3.93 GB and the four-lane cache pair from
9,632,612,352 B to 5,354,422,272 B (4,094,558,208 full + 1,259,864,064 core-only), a saving of
4,278,190,080 B (3.98 GiB) on the card.

### Format (basalt's `kv_fp4.cuh`, the same reference NVFP4 format as the weights, 8.83)

Per 16-channel group: one E4M3 scale byte — `amax/6`, round-to-nearest-even, satfinite, floored
at `6 * 2^-9 = 0.01171875` — and E2M1 codes (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 = codes 0..7,
bit 3 the sign; RNE ties-to-even; thresholds 0.25/0.75/1.25/1.75/2.5/3.5/5.0). Value = code x
scale, exact in f16 (the product has at most 4 significant bits).

### Layout (ours, engine-native; 288 B a position = int8's 528 / 1.83)

- **cells 256 B**: `[K h0 64 | K h1 64 | V h0 64 | V h1 64]` — two E2M1 codes a byte, even
  channel in the low nibble. Same quadrant order as the int8 cells (four 128-ch groups: K h0,
  K h1, V h0, V h1), so the per-position cell offset is `slot*256 + s*64 + gg*8 + b`.
- **scales 32 B**: per kv head `[K 8 | V 8]`, one E4M3 byte a 16-channel group:
  `scales[slot*32 + kvh*16 + 0 + g]` (K), `+8 + g` (V).
- int8 stays `cells[slot*512 + g*128 + t]` (512 B) + `scales[slot*4 + g]` (4 f32 = 16 B).

## How it is wired

- `KvLayer.fp4` (bool), chosen once at construction: `kv_new_ranged_split_kind(...,
  fp4_global)`, `kv_new_ranged_split_fp4`, `kv_new_ranged_auto_fp4`, `kv_new_four_lane_fp4`.
  Window layers never take fp4 (`fp4 = fp4_global && !windowed`); a global layer never wraps, so
  prefix snapshots stay int8-only and `prefix_copy` refuses a format mismatch (`KvError.BadShape`).
- Every KV kernel and `bi_kv_*` launcher takes a trailing `fp4` flag (0 = int8, the default): the
  existing callers gain one `false`; only the serving constructors (`glimmer_serve`,
  `glimmer_serve4`, `prefix_pool_new`) pass true.
- Writers: scalar `kv_put_dev`, 8/64-position `kv_put_b8`/`kv_put_b64`, four-lane
  `kv_put_l4_pos` and the position table `kv_pos_put` write the fp4 cells and scales
  (`kv4_put_cell`, `kv4_scode`).
- Readers: the scalar `kv_attn_partial` and the L4 kernel decode with `kv4_pair`/`kv4_sval`; the
  M, M4 and H32 kernels build two shared tables a block (`kv4_lut16`: a code byte -> its two f16
  codes; `kv4_slut`: an E4M3 byte -> f16 scale) and scale them with HMUL2 (`kv4_h2mul`), with
  `kv4_same2` for the broadcast-scale case. The M4 k-tile row stride is padded 256 -> 272 B (the
  int8 bank-conflict fix); M4 is 128 regs, 0 spills, 45,568 B smem (43,520 before).
- Buffer sizes: cells `cap*256`, scales `cap*32` (int8 `cap*512`, `cap*16`); `res_copy` and
  `prefix_copy` count words (fp4: `take*64` cells + `take*8` scales; int8: `take*128` + `take*4`).
- Side effect: `kv_attn_partial` (the scalar kernel the wave probe times) went 53 -> 40
  registers, so the wave probe prints `occ=3` and `kv_wave_groups()` is 255 instead of 170; the
  wave-derived global group count at 262144 is therefore 255 (window stays 64) and the M4 wrapper
  caps a lane at `KV_M4_GROUPS_MAX = 64` groups. That 255 reached the deep-context 64-row H32
  prefill call and cost 8-19 % there, so `kv_attend_dev64` now caps its deep group count at
  `KV_H32_DEEP_GROUPS = 64` via `kv_span_groups_h32` (PERFORMANCE.md 9.6b); the cache's own
  `allocated` count stays 255 for the scalar decode path.

## Gates (5090 windows, 2026-12-29; full tool output in the `.log` files here)

| gate | result |
| --- | --- |
| `zz_p2_kv_fp4` p2a writers vs the spec, byte for byte | 0 bad words on every write path: write/dev/b8/b64/l4/tab (`zz_p2_kv_fp4.log`) |
| p2b readers vs the scalar fp4 reference | l4 0.0, l4_pos 0.0, m4 4.87e-4, m4_pos 4.87e-4, m8 6.06e-4, h32 0.0242 (gate 0.05: the f16 Q/P rounding tail) |
| p2c bytes + rate, layer 3, four lanes at 262144 | int8 553,648,128 B -> fp4 301,989,888 B (saved 251,658,240); M4 0.569 -> 0.580 ms (+1.9 %); H32 1.529 -> 1.621 ms (+6.0 %) |
| `zz_p2_engine_fp4` p2e constructors + dispatch | layer 3 fp4 global cap 16384: groups 256, cells 256 B, scales 32 B; window int8 512/16; l4 rel worst 0.0; m4 (13000 positions, 256 groups capped to 64) 1.29e-8; position-table m4 1.29e-8 (`zz_p2_engine_fp4.log`) |
| `glimmer_kv.blood` NVFP4 oracle + budget | worst 7.44e-5, 0 of 4096 values outside slack; fp4 full lane 1,023,639,552 B, core-only 314,966,016 B (int8 1,841,528,832 / 566,624,256) (`glimmer_kv.log`) |
| `glimmer_kv.blood` int8 suite (all 14 tests of the file) | int8 float reference worst 3.97e-4, 0 of 8192 outside 1e-3; zeros/ones quantise; ranged alloc/refuse/keep (3); base vs adapted core distinct; core-only answers bit-identical (0.0); zero group / empty / transposed / past-model refused; lane refusal; S1b scratch 3/3 — PASS (`glimmer_kv_suite.log`; the file also runs 76 transitive tests from other modules when invoked unfiltered, so the gates ran with `-k` selectors) |
| 9.5 chunk-64 regressions | `zz_s7w2_chunk64_stage` PASS (layer 0 worst 7.5e-3, layer 3 4.0e-2); `zz_s7o_kvput8` 2/2 PASS; `zz_s7d_fair` PASS (`chunk64_regressions.log`) |
| `zz_s8_prefix.blood` fp4 caches | mechanics: 0 differing words over 32 positions every layer, both streams; model: a reused prefix prefill is bit-identical on fp4 caches, logits worst 0.0, 0 differing words over every layer with rings wrapped (`zz_s8_prefix.log`) |
| int8 regressions (all PASS) | zz_s7v2 9.8e-4/9.8e-4/1.11e-3/1.23e-3; zz_s7s bit-identical at depths 2/4/8; zz_pos_probe l4 0.0 m4 0.0; zz_s7x chunk-64 vs chunk-8 worst 0.527, 64/64 argmax, 0 positions over 1.0; zz_s7k M4 vs serial 1.32e-7, batched global 569.7 us, window 36.4 us, step 11.54 ms (`int8_regressions.log`) |
| `zz_p2d_groups` deep-context H32 group sweep + wrapper gate (9.6b) | p2d_a: 48/64/80/96/112/128/160/170/255 groups, int8 1.760/**1.726**/1.748/1.770/1.776/1.778/1.832/1.819/1.963 ms, fp4 1.840/1.782/**1.778**/1.783/1.808/1.810/1.895/1.934/2.127 ms, parity all <= 6.1e-4; p2d_b: wrapper bit-identical to raw 64 (0.0), 7.0e-4 vs raw 255, wrapper/170 = 0.967 int8 / 0.982 fp4; regressions (s7v2 3/3, p2b 0.0242, p2c unchanged, p2e 1.29e-8, s7o 44.05 ms, prefix 0.0) PASS (`zz_p2d_groups.log`, `wave_cap_regressions.log`) |
| candidate server on 8011, real pack | prints `kv bytes: full 4094558208, core only 1259864064`; GPU 24,679 MiB vs seat 28,665 MiB (-3,986 MiB); prefill 64+1 99.3/98.6 ms vs seat 99.5/99.0; prefill 200+1 457.5 vs 455.4 ms; decode 8+16 428.0 vs 426.4 ms, step 22.36 vs 22.07 ms — parity within ~1 % (`candidate_smoke.log`, `seat_baseline.log`) |
| `zz_p2q_kv_fp4` int8 vs fp4 caches, quality | prefill chunk 1: worst 8.14, mean 0.34, argmax 60/64 (spread 19.2); chunk 2: worst 8.06, mean 0.46, argmax 64/64; 8 teacher-forced decode steps: worst 2.36, argmax 8/8 (`zz_p2q_kv_fp4.log`) |
| seat live smoke after promotion (2026-12-29 07:05, `main-v0.1.0+9.6` = merge `8221924`) | kv bytes 4094558208 + 1259864064; GPU 25,909-25,991 MiB; prefill64+1 100.2-102.3 ms, prefill200+1 463.0 ms, decode 427.2 ms (within ~1.7 % of the int8 seat; first token identical, decode matches 2 tokens then diverges) (`seat_live_smoke.log`) |

## What it buys and what it costs

- **Memory**: the four-lane pair at 262144 is 4.99 GiB where int8 was 8.97 GiB; a full single
  lane 1,841,528,832 -> 1,023,639,552 B. That is P2's point: it is the budget that makes the
  P4 eight-lane decode (8 pairs) fit where 4 int8 pairs fit.
- **Speed**: none yet. At 4 lanes / 262144, one layer's M4 call reads 302.0 MB of fp4 cells+scales
  in 0.580 ms (521 GB/s) where int8 reads 553.6 MB in 0.569 ms (973 GB/s): the call is latency and
  occupancy bound, not bandwidth bound, so halving the bytes does not halve the time (+1.9 %).
  Same-geometry H32 pays +6.0 % for the fp4 decode ALU in the tile; end to end the chunk-64
  prefill and the decode step are within ~1 % of the int8 seat. A bandwidth-bound path (wider
  query tiles re-reading KV fewer times, P3 chunk 512) is where the byte cut turns into time.
- **Quality**: the int8->fp4 logit shift measured in `zz_p2q_kv_fp4` (mean ~0.4 of a ~19-logit
  spread, worst tail 8.1 at rare positions, 124/128 prefill argmaxes and 8/8 decode argmaxes
  unchanged) is the price of the format. The worst shift is the same order as the chunk-64 f16
  attention tail the shipped path already carries (7.86, `zz_s7w_chunk64`). Window layers stay
  int8, so the most recent 2048 positions are exact. A greedy 16-token continuation of the 8-token
  smoke prompt differs from the int8 seat from the third token (temperature 0, same seed): a
  lossy-KV consequence, not a defect. The tight numeric gates are the kernel parity ones above.

## Files

- `zz_p2_kv_fp4.blood` — p2a writer parity, p2b reader parity, p2c bytes + rate.
- `zz_p2_engine_fp4.blood` — p2e: constructors, layout, l4/m4 dispatch through `kv_attend_dev4`.
- `zz_p2q_kv_fp4.blood` — quality probe: int8 caches vs fp4 caches on the real 30B pack.
- `zz_p2_prof.blood` — profiler arm: one int8 then one fp4 m4 call at 262144 (nsys).
- `zz_p2d_groups.blood` — deep-context H32 group sweep (9.6b) and the `kv_attend_dev64` cap gate.
- `glimmer_kv.blood` — NVFP4 oracle and the lane budget tests (extended in place).
- `zz_s8_prefix.blood` — adapted to fp4 caches; mechanics and model tests.
- The 8 older probes adapted to the new `fp4` launcher argument are listed in the commit.
- Kernel source: `prototype/vendor/cuda/shim.c` (the 15 kernel blocks), wrappers
  `prototype/vendor/cuda/{cuda,sys}.blood`; `prefill-attn64/attn_h32_kernel.cu` is a byte-exact
  copy of the `BI_ATTN_H32_SRC` block (the sass census tool reads it).
