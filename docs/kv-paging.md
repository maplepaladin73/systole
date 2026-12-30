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
cd $HOME/kpwt/prototype
export PATH=$HOME/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
blood test zz_s46_paging.blood --release --show-output            # arms 1-4
BLOOD_PACK=$HOME/basalt/models/Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt \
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

## Item 3.2 — cross-lane prefix page sharing (branch `vibe/page-share`, BLOOD_PREFIX_SHARE=on, default OFF)

With `BLOOD_KV_PAGED=on` blocks are shareable, so a lane reusing a cached prefix no longer copies
the whole entry: `prefix_set_take` (glimmer_prefix.blood) marks the destination lane's page-table
blocks `0..ceil(len/KV_PAGE)-1` as SHARED aliases of the source entry's blocks instead of running
`prefix_copy`'s D2D copy.

- The alias hangs off the existing page table: `KvPageTable` gains `sh_cells`/`sh_scales`/
  `sh_end` (the aliased prefix length in positions; 0 = none, the default and the flag-off state), and
  `KvLane` gains `sh_on`/`sh_slot` (which pool entry the lane aliases). Because the paged layout is
  the identity map -- block `b` at byte offset `b * KV_PAGE * row_bytes` in EVERY buffer -- the
  entry's block `b` sits at the SAME offset in the entry's buffer, so a read of position `p < sh_end`
  just switches base pointer: the read kernels (`kv_attn_partial`, `_f`, `_m`, the `mp` twins, and
  the three `h32` kernels in vendor/cuda/shim.c) take `sh_cells`/`sh_scales`/`sh_end` and pick the base
  per position (`slot < sh_end ? sh_cells : cells`); with `sh_end == 0` the ternary never fires, so
  the flag-off path is byte-identical to main. New `bi_*_sh` shim entries and `cuda.Gpu.*_sh` service
  fns carry the triple; the old entries pass 0 and are untouched. Bit-identity holds because the
  same bytes are read in the same order by the same arithmetic -- only the base pointer differs.
- Refcounted, free only when both drop: `PrefixSlot.refs` counts the lanes aliasing an entry.
  `prefix_set_fill` skips slots with `refs > 0` (a capture would rewrite blocks lanes still read),
  so an entry's blocks are only overwritten/freed once no lane aliases them;
  `prefix_set_release_lane` (called at lane admission in serve4, before the block-table reset)
  decrements the slot and clears the lane's alias fields.
- Copy-on-write: any put to a position inside a shared block first materializes the shared blocks
  from that block up into the lane's OWN buffer (`kv_page_cow`, one `res_copy` per format row over
  the block range, offsets equal by the identity map) and shrinks `sh_end` to the block start, so a
  shared block is never written through and the alias stays a prefix. In the serving flow this fires
  exactly once per take -- the partial last block the first tail position lands in -- so the copy is
  one block per layer, not the entry. All put wrappers call it after `kv_page_ensure` (`kv_write`,
  `kv_put_dev`, `kv_put_dev8`, `kv_put_dev64`, `kv_put_dev4_tab`).
- Windowed rings are not paged and stay copied as today (the ring is a snapshot, not a store).
- The flag refuses to activate without paging: `prefix_share_on()` is
  `BLOOD_PREFIX_SHARE && BLOOD_KV_PAGED`; serve4 prints the refusal when SHARE is set but PAGED is not.
- Gate: `prototype/zz_s49_pageshare.blood` — arms 1-2 run without a pack (flags/alias/accounting/
  read parity on scalar+batch_m+h32 / CoW pool-block hash / refcount+release), arm 3 with
  BLOOD_PACK (cut=2000, partial last block: shared take vs copied take vs from-empty bit-identical
  logits, pool prefix cells and taken-lane tail cells bit-identical, CoW'd pool block hash unchanged).
  Run the file twice: with and without BLOOD_PREFIX_SHARE (the flag-off run is the
  byte-identical-to-main arm). Served A/B: server from this worktree with
  `BLOOD_KV_PAGED=1 BLOOD_PREFIX_SHARE=1 BLOOD_PREFIX_POOL=4` vs `BLOOD_KV_PAGED=1 BLOOD_PREFIX_POOL=4`,
  bench the shared2_ext prompt's prefill wall/tps in both (the take log line says
  'pages shared, no copy' vs '(copied)'); the copy path measured 15684 tps at s50 ppfix2.
