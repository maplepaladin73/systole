# KV paging (WORKPLAN 2026-12-30 item 3.1, vllm PagedAttention analog)

Branch `vibe/kv-paging`, flag `BLOOD_KV_PAGED=on` (default OFF; unset leaves every cache, kernel
call and byte identical to main). Gate: `prototype/zz_s46_paging.blood`.

## What changes behind the flag

Today each lane allocates every global layer's KV at the full context cap up front
(4 lanes x 262144 = 5.35 GB, 8 lanes = 10.7 GB -- docs/serve8-design.md §2). With the flag on,
each lane's GLOBAL layers are a **block table of KV_PAGE = 256-position blocks allocated on
first touch**:

- `KvLayer` gains `paged` and `ctx` (the logical cap). For a paged layer `cap` is the *physical*
  capacity (`phys_blocks * KV_PAGE`) -- every shim kernel takes one `cap` and size-checks the
  buffer against it, so the wrappers hand the kernel the physical cap. Unpaged layers keep
  `cap == ctx`, so all existing readers are unchanged.
- The device side stays ONE contiguous buffer per layer, grown in whole blocks (geometrically,
  `res_copy` D2D on the shim stream, `cudaMallocAsync` so the freed pair is reusable without a
  sync). Block `b` lives at byte offset `b * KV_PAGE * row_bytes`, so the position ->
  (block `p / KV_PAGE`, offset `p % KV_PAGE`) translation is the **identity** on that buffer and
  `shim.c` is untouched: for a global layer the kernels address `slot = pos` either way, so put
  and attend are bit-identical to the unpaged layout at the same logical positions, block
  boundaries included (gate arm 3).
- The host side is the real block table: `KvLane.pages[l]` = { bitmap `map`, free-list `free`,
  billed `blocks` } per layer per lane. `kv_page_ensure` bills blocks on first touch
  (`blocks == ceil(positions / 256)` -- asserted by gate arm 2) and grows the buffer;
  `kv_page_reset` (called when a lane is admitted a new request) returns all blocks to the
  free-list while keeping the device high-water mark for reuse. This bitmap + free-list is the
  structure item 3.2's cross-lane page sharing will hang off.
- The windowed rings (WINDOW=2048) are NOT paged -- their 2048 ring already is the paging.

## Call-path notes

- All put wrappers (`kv_write`, `kv_put_dev`, `kv_put_dev4[_at]`, `kv_put_dev4_tab`,
  `kv_put_dev8`, `kv_put_dev64`) take the cache `mut` and call `kv_page_ensure` themselves, so
  every path (single-lane, 4-lane, serve8 l8, chunk-64 prefill, prefix-pool copy) grows on
  demand. Capacity refusals now test the logical `ctx`.
- The batched 4-lane kernels take a single `cap` for four buffers, which paged lanes (different
  physical capacities) cannot share: with paging on, `kv_put_dev4[_at]` routes to the four
  per-lane `kv_put_dev` calls and `kv_attend_dev4[_at]`/`_tab` to the four per-lane
  `kv_attend_dev` calls -- both documented bit-identical to the batched launches (gate arm 3
  proves it). `kv_put_dev4_tab` (spec verify, positions from the device table) instead levels
  the four lanes' physical capacities to the widest, headroom only, never billed.
- `kv_view4` views are marked `view: true` and never grow (`kv_page_ensure` refuses loudly):
  a view's lanes are clones, so growth through one could not reach the real cache. The lanes
  scheduler (`batch_step_duty`/`batch_step_duty8`) ensures + levels the real cache to each
  live lane's `pos + CHUNK64` before dispatching, i.e. before any view is made.
- The prefix pool's own caches are paged too when the flag is on; `prefix_copy` ensures the
  destination lane's blocks before the `res_copy` and bounds `take` by the logical `ctx`.
- Startup prints (serve/serve4) report, with the flag on, per-lane bytes at the configured cap:
  full-cap vs actually allocated (`kv paged: per lane ...`); the gate's arm 4 prints the same at
  262144.

## Measured shape (gate arm 4, GPU window)

At cap 262144 a lane holds 1,023,639,552 B (0.953 GiB) unpaged. Paged: one initial block per
global layer (~0.96 MB of globals + the 42 MB of rings) before any write, and after 1024 written
positions on one layer 4 blocks are billed for it -- i.e. a lane pays ~ceil(used/256)/1024 of its
full-cap KV. (Exact numbers print in the gate log.)

## Limitations of this pass (documented, per the workplan's fallback clause)

- The device buffer is contiguous and grows geometrically, so physical capacity can be up to
  2x the billed blocks, and `kv_put_dev4_tab` leveling can size a lane's buffers to the widest
  lane in its four-lane group. Billed accounting (`blocks`) is exact; VRAM headroom is not.
- Blocks are not yet shared between lanes (item 3.2): the bitmap/free-list is in place, but
  each lane still owns its blocks; the prefix pool still copies.
- With the flag on, the 4-lane put/attend batches issue 4 launches instead of 1 (per-lane
  fallback) -- a launch-count cost, not a numerical one.

## Fix round (vibe/kv-paging-fix, after window_s48)

- Served crash `blood failure: NotPresent { layer: 0 }` (s48 serve_B_on.log): `kv_page_ensure` went
  through `kv_layer_at`, which refuses an ABSENT layer, and `kv_page_ensure_lane` /
  `kv_page_step_lanes4` walk every layer index 0..N_LAYER of a lane -- including the core-only
  second stream (kv1, layers CORE_START..CORE_END), whose layers 0..CORE_START-1 are absent.
  The first served step with the flag on therefore failed on kv1's layer 0. `kv_page_ensure` now
  reads the layer straight off the lane: an absent (or non-paged) layer is a no-op, an index past
  the model's layers still refuses NotPresent.
- Host-side span clamps in the read path (`kv_batch_ok`, `kv_batch_wrap_ok`, `kv_attend_dev8[_wrap]`,
  `kv_attend_dev64`, `kv_attend_dev4[_at]`, `kv_attend_dev4_tab`, `kv_attend_dev`, `kv_attend`) read
  the LOGICAL `ctx` instead of the physical `cap`, so a paged cache picks exactly the unpaged
  group counts at the same logical span (unpaged `ctx == cap`, so the flag-off path is unchanged).
  The `cap` handed to the shim kernels stays the physical one (the shim size-checks the buffer).
- Gate fixes in zz_s46_paging.blood (test-expectation bugs; the default path was never wrong):
  arm 1's `kv_bytes` asserts on the four-lane serving pair were missing the `* 4` lane factor
  (`kv_bytes` sums every lane); arm 2's view-refusal used pos 400, which the two billed blocks
  (positions 0..511) already cover, so the ensure was a legitimate no-op -- it now asks for
  512 (block 2) and also asserts the no-op within the billed blocks; arm 5 asserted
  `cap / KV_PAGE` blocks after a forward that writes only `tokens.len()` positions -- it now runs a
  300-token forward (blocks 0..1, crossing the 256 boundary in the engine's own put/attend path)
  and asserts `ceil(300 / KV_PAGE) == 2`.

## Gate commands (GPU window)

```
cd /home/robert/kpwt/prototype
export PATH=/home/robert/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood test zz_s46_paging.blood --release --show-output            # arms 1-4
BLOOD_PACK=/home/robert/basalt/models/Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt \
  blood test zz_s46_paging.blood --release --show-output -k 'arm 5' # engine arm
# served VRAM A/B at 262144: start the server from this worktree with BLOOD_KV_PAGED=1 vs unset
# and read the startup 'kv paged: per lane ...' / 'kv bytes:' lines.
```

## Fix round 2 (vibe/kv-paging-fix2, after window_s49)

- Served crash `blood failure: SizeMismatch { expected: 8388608, actual: 4194304 }` (s49 serve_B_on.log,
  right after `lane 0: 58415 tokens in`): the crash is the **prefix-pool capture at `PREFIX_CAP`**
  (`taken == PREFIX_CAP` mid-prefill, n = 32768), in the `res_copy` inside `prefix_copy`. `prefix_copy`
  ensured only the **destination** lane blocks to `n-1`; the **source** lane blocks were assumed
  to already cover the span. Under `BLOOD_LOOP=off` prefill writes only kv0 (pass 0 runs to
  N_LAYER on kv0 alone), so the core-only kv1 layers sat at the pre-reset high-water (64 blocks,
  4194304 B) with only 11 blocks billed, and the copy of `take = 32768` positions (8388608 B)
  read past the src buffer -> the host size check refused. `prefix_copy` now takes the src `mut`
  and ensures **both** sides to `n-1` before the copy (no-op when not paged, and a no-op on the
  src in the common case where its billed blocks already reach `n`), re-reading both layers after,
  so the launched `res_copy` always gets buffers that cover `take` positions. Callers
  (`prefix_take`, `prefix_fill`, `prefix_set_take`, `prefix_set_fill`) pass the src `mut` through.
- Audit of every `kv_page_grow`/`kv_page_grow_phys` caller and every place the physical cap or
  base pointer is cached across a grow: all put wrappers (`kv_write`, `kv_put_dev`, `kv_put_dev4*`,
  `kv_put_dev8`, `kv_put_dev64`, `kv_put_dev4_tab`) already ensure-then-re-read; the scheduler
  (`kv_page_step_lanes4` in `batch_step_duty`/`duty8`) ensures the real cache to each lane
  `pos + CHUNK64` and levels before any `kv_view4` is made (views refuse growth); the read-only
  attend/snap wrappers are always preceded by the put that ensures their span. `kv_attend_dev64`
  (the h32 prefill attend) now also ensures `pos0 + rows - 1` itself before re-reading the layer,
  so the wide-CHUNK_WIDE batch launch always has blocks through `pos0+rows-1` allocated and gets
  the current `cap`, independent of caller ordering.
- Gate: `zz_s46_paging.blood` arm 6 -- 6a grows across the block-256 edge with a wide chunk
  (pos0 = 65280, rows = 2048, crossing position 65536) and asserts the shim received
  `cap >= ceil((pos0+rows-1)/KV_PAGE) * KV_PAGE` with `cells.bytes >= cap * 256`; 6b captures
  n = 600 positions from a src lane holding only its initial block and asserts both block tables
  bill `ceil(n/KV_PAGE)` (pre-fix this arm dies with the same SizeMismatch).


## E4M3 fp8 paged KV (WORKPLAN-R2 B2, vibe/kv-fp8, BLOOD_KV_FP8=1)

With `BLOOD_KV_PAGED=1` **and** `BLOOD_KV_FP8=1`, a serving cache's paged global layers store
their KV entries as **E4M3 fp8 cells** (format code 3) instead of NVFP4/int8: 512 B of cells +
16 B of scales a position -- the int8 size -- with the scale of each 128-value group (K h0, K h1,
V h0, V h1) stored alongside as the group's `absmax/448` in the existing f32 scales slot (448 is
E4M3's max finite magnitude). Reads dequantise on the fly to f32/f16 in the kernels' `fp4 == 3`
arms (`vendor/cuda/shim.c`: `kv8_val` decodes a byte exactly by bit-splice, `kv8_code` encodes
round-to-nearest-even saturating at +-448; the put kernels `kv_put`/`kv_put_l4`/`kv_put_l4_pos`/
`kv_put_b8`/`kv_put_b64` and the attend kernels `kv_attn_partial`/`_l4`/`_l4_pos`,
`kv_attn_partial_m`, and the h32 family `kv_attn_partial_h32{,_f32,_r16}` all carry the arm).
The block table, the growth, the accounting and the prefix `res_copy` are untouched: fp8 cells
are the int8 size, so `kv_page_grow_phys`, the shim host size checks and `prefix_copy`'s word
counts all fall through their int8 branches. Windowed rings are never fp8 (their ring already is
the paging). The TensorRT-LLM `fp8_kv` / llama.cpp `-ctk q8_0` analog.

Default off, and fp8 without paging is off too: only a paged layer can be fp8 (the constructors
set `fp8 = fp8_paged && paged && !windowed`), so with `BLOOD_KV_FP8` unset -- or with paging
off -- every cache, kernel call and byte is identical to main. The serving paths read the flag once
per cache build (`kv_fp8_on()` in `glimmer_timing.blood`) and pass it through
`kv_new_lanes_fp4` / `kv_new_ranged_auto_fp4` / `prefix_set_new` as the `fp8_paged` argument; the
startup print adds a `kv fp8:` line when it is on. Note the size trade: fp8 is 528 B/pos against
NVFP4's 288 B/pos, so at the full 262144 cap the fp8 layout costs more VRAM than the fp4 one --
the point of the flag is the numerics (E4M3 has three mantissa bits against E2M1's one and no
per-16 scale quantisation step), measured by the gate, not the bytes.

Gate: `prototype/zz_s51_kv_fp8.blood` -- arm 1 (CPU) env parse + byte math; arm 2 (CPU) the codec
(`fp8_val`/`fp8_code` host mirrors: exact decodes, RNE vectors, half-ulp round trip); arm 3
flag-off bit-identity (also fp8-without-paging is a no-op); arm 4 cell-level: downloaded
cells/scales match the host codec (scale `absmax/448` bit-exact, every cell within half an E4M3
ulp) plus the KV-level `S51_DELTA` worst |delta| of `kv_attend` vs the flag-off cache; arm 5 the
batched paged paths (dev4 per-lane, dev8/m, dev64/h32) with block accounting and printed
deltas; arm 6 (BLOOD_PACK) the engine arm: the looped forward on a paged fp8 cache vs the flag-off
cache over a fixed 300-token prompt, printing worst |dlogits| (`S51_ENGINE`) and asserting the
argmax is unchanged.
