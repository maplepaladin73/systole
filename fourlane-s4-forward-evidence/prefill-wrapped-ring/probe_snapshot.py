#!/usr/bin/env python3
"""CPU-only probe (8.72): the wrapped-ring snapshot mask is a pure function of pos0 and cap.

`layer_res8`'s interleaved arm (8.71 priced it: 650 launches a chunk, 546 removable) runs
for a windowed layer once the 2048-slot ring has wrapped.  This probe simulates the ring
by hand — no GPU, no CUDA — and proves the *snapshot shape* that a batched wrapped-ring
arm would use:

  For a windowed layer of `cap` slots (2048) and a chunk starting at `pos0`, the eight
  positions of the chunk are p_j = pos0 + j (j = 0..7), with slots slot_j = p_j % cap.

  The interleaved arm writes position j's cells into slot_j before position j attends,
  and position j attends the newest `cap` positions when its end position is > cap, i.e.
  `[p_j - cap + 1 .. p_j]` (cap positions), or `[0 .. p_j]` before the ring fills.

  After the batch writes all eight cells in one launch (8.70's `kv_put_b8`), a read of a
  position p in that window must see the *cell content as of position j*, which is:
    - position p's own cell, for p == p_j (position j), or
    - for p < p_j: unchanged unless some position k (k <= j) already overwrote slot p%cap.
      Position k writes slot (pos0+k)%cap = (p_j - cap + k - j)%cap... and the ring hole of
      the batch is the seven *oldest* slots of position 7's window, i.e. the seven slots
      whose content would be superseded by the later positions of the batch.

  The probe: for every pos0 in a ring-overwrapped range, every j in 0..8, count which
  window positions p's slot collides with a later write of the batch (p + cap is a later
  position of the same batch), and confirm that at most seven cells are 'stale' at any
  position, all inside the last 8 positions' slots => a snapshot of the 7 overwritten
  cells (cells+scales) taken before the batch writes, resolved as:
      content(p, j) = snap[p] if p belongs to the batch and p > p_j, otherwise ring[p % cap].

  A cell content is compared by brute force against the serial interleave: the probe
  writes synthetic cell values sequentially and reads each position's window both ways,
  and asserts the snapshot-resolved read is identical to the serial read.

No GPU is touched.
"""

import sys


def serial_reads(pos0, cap, n=8):
    """Content each position j reads in the interleaved arm (windowed, wrapped ring).

    The interleaved arm writes cell_j into slot (pos0+j) % cap then reads position j's
    window: newest cap positions, oldest first, as (p, value) pairs.  For a wrapped ring
    the window is [p_j - cap + 1 .. p_j].
    Returns the list (per j) of the values read per window index.
    """
    # ring: slot -> value, initialised to a unique negative value per slot ('unwritten')
    ring = {s: ("old", s) for s in range(cap)}
    out = []
    for j in range(n):
        p = pos0 + j
        ring[p % cap] = ("new", p)  # this position's own cell, written before it reads
        lo = p - cap + 1 if p >= cap else 0
        # window p (newest cap positions): for p >= cap it is [p-cap+1, p]; below cap, [0, p]
        reads = []
        for q in range(lo, p + 1):
            reads.append(ring[q % cap])
        out.append(reads)
    return out


def snapshot_resolved_reads(pos0, cap, n=8):
    """Reads of the batched arm after all eight writes, resolved against a pre-batch snapshot.

    Batch: snapshot the cells the eight writes will overwrite (slots of pos0..pos0+7), then
    write all eight in one launch (kv_put_b8, 8.70).  A read of position j's window must
    present content(p) as of position j:
      - p == p_j                  -> new[p_j]  (position j's own write)
      - p < p_j, slot p written by an earlier batch position k < j -> that write (new[p_k])
      - p < p_j, slot p written by a LATER batch position k > j     -> the pre-batch
        snapshot content (old value at that slot before the batch)
      - p not in the batch's slots -> current ring content (old)
    """
    ring = {s: ("old", s) for s in range(cap)}
    batch = [pos0 + k for k in range(n)]
    batch_slots = {p % cap: k for k, p in enumerate(batch)}
    snap = dict(ring)  # pre-batch content of every slot (what the batch will overwrite)
    new = {}
    for k, p in enumerate(batch):
        new[p] = ("new", p)
    # After kv_put_b8 wrote them all:
    for k, p in enumerate(batch):
        ring[p % cap] = new[p]

    out = []
    for j in range(n):
        p = pos0 + j
        lo = p - cap + 1 if p >= cap else 0
        reads = []
        for q in range(lo, p + 1):
            slot = q % cap
            k = batch_slots.get(slot)
            if k is None:
                reads.append(ring[slot])          # untouched by the batch
            elif k <= j:
                reads.append(new[batch[k]])       # written by this or an earlier position
            else:
                reads.append(snap[slot])          # a LATER batch write clobbered it -> snapshot
        out.append(reads)
    return out


def kernel_emulated_reads(pos0, cap, n=8):
    """Literal emulation of the shim kernel's wrapped-batch decode (8.72).

    Mirrors `kv_attn_partial_m`'s staging + per-warp window mask as shipped in shim.c:
      npos      = pos0 + 1                 (first position's count)
      end_max   = npos + 7
      lo        = end_max - cap if windowed and npos > cap else 0
      my_end    = npos + pb
      my_lo     = my_end - cap if windowed and my_end > cap else 0
      for q in [lo, end_max): q's slot = q % cap; resolved to snapshot when
        k = (slot - (pos0 % cap) + cap) % cap  and  k < n  and  k > pb
    The warp reads q when q >= my_lo and q < my_end.  The resolved *value* is
    ("new", q) when the slot is an earlier-or-own batch write (k <= pb) and ("old", q)
    when the batch's later write clobbered it but the serial arm would have seen the old
    content (q is then q_b - cap, the old position that had the slot).
    """
    npos = pos0 + 1
    end_max = npos + n - 1
    ring_old = {s: ("old", s) for s in range(cap)}
    new = {pos0 + k: ("new", pos0 + k) for k in range(n)}
    out = []
    for pb in range(n):
        my_end = npos + pb
        lo = (npos - cap) if (npos > cap) else 0
        my_lo = (my_end - cap) if my_end > cap else 0
        reads = []
        for q in range(lo, end_max):
            if not (q >= my_lo and q < my_end):
                continue
            slot = q % cap
            k = (slot - (pos0 % cap) + cap) % cap
            if k < n and k > pb:
                # snapshot row k: the pre-batch content of that slot, which is q (q<pos0 < batch)
                # if q is the old position; the snapshot stores the slot's content: ("old", slot).
                reads.append(("old", slot))
            else:
                # the slot's post-batch content: batch write if the slot is one of the batch's
                # slots (k < n), else the untouched old content of that slot.
                if k < n:
                    reads.append(("new", pos0 + k))
                else:
                    reads.append(("old", slot))
        out.append(reads)
    return out


def main():
    cap = 2048
    n = 8
    # A wrapped-ring chunk at the operating point (262136) and every boundary near the ring,
    # plus the first chunk inside the ring (batched arm, not wrap) to show they share shape.
    starts = [0, 8, cap - 16, cap - 8, cap - 7, cap - 1, cap, cap + 1, cap + 7,
              262136, 262144 - 8, 262144]
    worst = 0
    for pos0 in starts:
        a = serial_reads(pos0, cap, n)
        b = snapshot_resolved_reads(pos0, cap, n)
        for j in range(n):
            if a[j] != b[j]:
                worst += 1
                print(f"MISMATCH pos0={pos0} j={j}")
                # show the first differing window entry
                for i, (x, y) in enumerate(zip(a[j], b[j])):
                    if x != y:
                        print("  window idx", i, "serial", x, "snapshot", y)
                        break
    print(f"snapshot-resolved read == serial read for {len(starts)} chunks x 8 positions: "
          f"{'PASS' if worst == 0 else 'FAIL (%d mismatches)' % worst}")

    # Literal emulation of the shipped shim kernel's wrapped-batch decode (its index formula and
    # per-warp window mask) against the serial interleave. This is the CPU proof that the C code
    # in shim.c computes the same window each position's warp reads.
    kworst = 0
    for pos0 in starts:
        a = serial_reads(pos0, cap, n)
        k = kernel_emulated_reads(pos0, cap, n)
        for j in range(n):
            if a[j] != k[j]:
                kworst += 1
                print(f"KERNEL MISMATCH pos0={pos0} j={j}: serial len {len(a[j])} kernel len {len(k[j])}")
                for i, (x, y) in enumerate(zip(a[j], k[j])):
                    if x != y:
                        print("  window idx", i, "serial", x, "kernel", y)
                        break
                break
    print(f"kernel-emulated wrapped read == serial read for {len(starts)} chunks x 8 positions: "
          f"{'PASS' if kworst == 0 else 'FAIL (%d mismatches)' % kworst}")
    worst += kworst

    # Count the snapshot size: which positions in a wrapped chunk's windows are 'stale' (a
    # later write of the same batch) — the snapshot must hold these cells+scales.
    total_stale = 0
    max_stale_posn = 0
    for pos0 in [cap, cap + 1, cap + 7, 262136]:
        batch = {p % cap: k for k, p in enumerate(pos0 + j for j in range(n))}
        for j in range(n):
            p = pos0 + j
            lo = p - cap + 1
            stale = sum(1 for q in range(lo, p + 1)
                        if batch.get(q % cap, j) > j)
            total_stale += stale
            max_stale_posn = max(max_stale_posn, stale)
    print(f"wrapped chunk: stale (snapshot-resolved) window entries per chunk: "
          f"{max_stale_posn} at most a position (7 slot ring hole), {total_stale} total over 4 chunks")
    print(f"snapshot bytes: 7 cells x 512 B + 7 scales x 16 B = {7*512} + {7*16} = {7*512+7*16} B a layer call")
    return 0 if worst == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
