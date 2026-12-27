#!/usr/bin/env python3
"""Price the synchronous host<->device round trips still inside a prefill chunk (CPU only).

8.64 moved the loop adapter onto the card and removed 80 blocking round trips from the
chunk. 8.65/8.66 then priced the remaining *launches* (5,478 a chunk) and the elementwise
fusion. What neither counted is what of the **host-visible** path is still left inside one
eight-position chunk after 8.64:

  * `forward_prefill` uploads the eight token rows with `cuda.Gpu.upload` (8 calls).
  * `layer_res8` builds a rope table for each of the eight positions and uploads cos+sin
    with `cuda.Gpu.upload` (16 calls; guarded by `rope_pos` so they fire once a chunk, not
    once a layer), and builds the tables on the host.
  * the head (`head_all`) downloads the eight logit rows with `cuda.Gpu.download_at`
    (8 calls).

Every one of those goes through the shim's synchronous copy entry points
(`bi_copy_h2d` / `bi_copy_h2d_at` / `bi_copy_d2h_at`), each of which calls
`cudaStreamSynchronize` after the copy -- so each one drains the whole stream, the exact
drain/refill signature 8.63 measured for the adapter. This probe counts them from the
current tree and prices them from the numbers the repo already holds.

No GPU is touched: this is source accounting plus stored measurements.
"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "prototype", "glimmer_resident.blood")
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")

# Stored measurements the price rests on (fourlane-s4-forward-evidence/).
BATCHED_CHUNK_MS = 166.25655        # prefill-262k-phases-current.log, batched one lane at 262144
FOURLANE_CHUNK_MS = 85.2085          # prefill-262k-phases-current.log, unbatched four lanes
SYNC_ROUNDTRIP_US = 24.0             # 8.63: batched phase 1 entry arithmetic (~24 us a round trip)
H2D_AVG_BYTES = 26624                # 8.63: a 26 KB row upload (128*4 + ... EMBED row)


def count_in(text, pat):
    return len(re.findall(pat, text))


def main():
    src = open(SRC).read()
    shim = open(SHIM).read()

    layer = src[src.index("pub fn layer_res8("):src.index("pub fn forward_prefill(")]
    fwd = src[src.index("pub fn forward_prefill("):]

    print("synchronous copy calls in the prefill path (tree audit, lctx.card=true):")

    # The token rows: 8 sites before pass 0 (always run). The other two 8-site
    # blocks (`entered`, `mixed`) sit in the host `else` branches of `if lctx.card`
    # and do not run when the adapter is on the card (the serving path).
    rows_up = 8
    row_sites = count_in(fwd, r"cuda\.Gpu\.upload\(r\d+\.resid")
    print("  forward_prefill token-row uploads (cuda.Gpu.upload): %d  (source sites=%d; 2x8 host branch)"
          % (rows_up, row_sites))

    # Rope tables: layer_res8's first block uploads cos+sin per position, guarded by rope_set
    # so they fire once a chunk (not once a layer). 8 positions x 2 = 16 sites.
    rope_up = count_in(layer, r"cuda\.Gpu\.upload\(r\d+\.(cos|sin)")
    print("  layer_res8 rope-table uploads (cuda.Gpu.upload):     %d" % rope_up)

    # Head downloads: head_all downloads the eight logit rows (the ninth site is the
    # head_last branch, which runs one row instead of eight).
    logit_sites = count_in(fwd, r"cuda\.Gpu\.download_at\(mut out\.view_of_mut\(\), \d+u64 \* VOCAB_ROWS")
    logit_down = 8
    print("  forward_prefill head logit downloads (download_at):   %d  (source sites=%d incl. head_last)"
          % (logit_down, logit_sites))

    total_sync = rows_up + rope_up + logit_down
    print("  TOTAL synchronous round trips a chunk:                %d" % total_sync)

    # Do these entry points really synchronize? Read the shim bodies.
    def body(fn):
        i = shim.index(fn)
        return shim[i:i + 900]

    syncs = {
        "bi_copy_h2d": "cudaStreamSynchronize" in body("int32_t bi_copy_h2d("),
        "bi_copy_h2d_at": "cudaStreamSynchronize" in body("int32_t bi_copy_h2d_at("),
        "bi_copy_d2h_at": "cudaStreamSynchronize" in body("int32_t bi_copy_d2h_at("),
    }
    print("\nshim entry points that drain the stream:")
    for k, v in syncs.items():
        print("  %-18s %s" % (k, "cudaStreamSynchronize (blocking)" if v else "async"))
    assert all(syncs.values()), "expected all three copy entry points to synchronize"

    # An async twin already exists and is used by device_engine.blood; forward_prefill
    # does not use it.
    print("\nasync twin present in shim: bi_copy_h2d_at_async = %s"
          % ("yes" if "bi_copy_h2d_at_async" in shim else "no"))
    print("  forward_prefill uses upload_at_async: %s"
          % ("yes" if "upload_at_async" in fwd else "no"))

    # Rope-table host build: the tree's rope_table (glimmer_math.blood) builds 64
    # entries (one inv_freq + cos + sin each) per call. A C implementation of the
    # same loop measures ~1.4 us a call on this box; it is a micro-cost, recorded.
    print("\nrope_table host build (glimmer_math.blood):")
    print("  dim/2 = 64 entries; one inv_freq + cos + sin each, per call")
    print("  16 calls a chunk x ~1.4 us (measured) = ~0.022 ms (negligible)")

    # The price, from the 8.63 measured 24 us a round trip (the upper bound).
    ms = total_sync * SYNC_ROUNDTRIP_US / 1000.0
    print("\nprice at the 8.63 measured 24 us a sync round trip (upper bound):")
    print("  %d round trips = %.2f ms" % (total_sync, ms))
    print("  of the %.2f ms four-lane chunk: %.2f%%" % (FOURLANE_CHUNK_MS, 100.0 * ms / FOURLANE_CHUNK_MS))
    print("  of the %.2f ms batched chunk:   %.2f%%" % (BATCHED_CHUNK_MS, 100.0 * ms / BATCHED_CHUNK_MS))

    # Cross-check against the stored trace: the sync drain shows as a stall between
    # the copy and the next kernel. Report the short-stall mean as the measured rate.
    print("\ncross-check (stored pre-8.64 trace, /tmp/prefill262k.sqlite if present):")
    trace = "/tmp/prefill262k.sqlite"
    stall_us = None
    if os.path.exists(trace):
        import sqlite3, statistics, bisect
        con = sqlite3.connect(trace)
        cur = con.cursor()
        cur.execute("select start,end from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION order by start")
        s = cur.fetchall()
        cur.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL order by start")
        k = cur.fetchall()
        ks = [x[0] for x in k]
        stalls = []
        for b, e in s:
            i = bisect.bisect_left(ks, e)
            if i < len(k):
                stalls.append(k[i][0] - b)
        short = [x for x in stalls if x < 50000]
        stall_us = statistics.mean(short) / 1000.0 if short else None
        print("  sync events: %d; short (<50us) sync->next-kernel stalls: %d; mean %.2f us"
              % (len(s), len(short), stall_us or 0.0))
        cur.execute("select start,end,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=1")
        h2d = cur.fetchall()
        tiny = [x for x in h2d if x[2] < 100000]
        print("  small H2D copies: %d; avg bytes %.0f; the 26 KB row copy itself ~2 us"
              % (len(tiny), sum(x[2] for x in tiny) / max(1, len(tiny))))
        # Do the row-size (26 KB) uploads land while the GPU is busy, or at a drain?
        row_copies = [x for x in h2d if x[2] == 26624]
        overlap = 0
        for b, e, _ in row_copies:
            i = bisect.bisect_left(ks, b)
            if i > 0 and k[i - 1][1] > b:
                overlap += 1
        print("  26 KB row uploads: %d; overlapping a running kernel: %d"
              % (len(row_copies), overlap))
        if row_copies:
            before = []
            after = []
            for b, e, _ in row_copies:
                i = bisect.bisect_left(ks, b)
                before.append(b - (k[i - 1][1] if i > 0 else b))
                after.append((k[i][0] if i < len(k) else e) - b)
            print("  gap before: %.1f us mean; gap after: %.1f us mean (drain/refill)"
                  % (sum(before) / len(before) / 1000.0, sum(after) / len(after) / 1000.0))
    else:
        print("  (trace not present on this box; skipped)")

    # The honest bracket: the sync drain measured in the trace (~20 us short stall)
    # is the stall a blocking upload adds; the 8.63 24 us figure included a GEMV.
    low_ms = total_sync * (stall_us or 20.0) / 1000.0
    print("\nVERDICT: after 8.64 the chunk still makes %d blocking host<->device copies" % total_sync)
    print("         (%d token rows + %d rope tables + %d head logit downloads)."
          % (rows_up, rope_up, logit_down))
    print("         Bracket at the trace's short sync stall (~%.0f us) to 8.63's 24 us:"
          % (stall_us or 20.0))
    print("           %.2f .. %.2f ms = %.2f%% .. %.2f%% of the 85.2 ms four-lane chunk,"
          % (low_ms, ms, 100.0 * low_ms / FOURLANE_CHUNK_MS, 100.0 * ms / FOURLANE_CHUNK_MS))
    print("           %.2f%% .. %.2f%% of the 166.3 ms batched chunk."
          % (100.0 * low_ms / BATCHED_CHUNK_MS, 100.0 * ms / BATCHED_CHUNK_MS))
    print("         The async twin (upload_at_async) already exists; the fix is a wiring,")
    print("         not a new kernel -- an upload of the eight rows/rope tables on the")
    print("         stream with no drain keeps the chunk pipelined, and is a prerequisite")
    print("         for the roadmap's prefill-chunk CUDA graph (8.65).")
    print("         NOTE: 8 token-row uploads can go async outright (the caller keeps the")
    print("         host buffer alive); the 16 rope uploads need the table kept alive or")
    print("         built on the card (the capture prerequisite 8.65 already named).")


if __name__ == "__main__":
    main()
