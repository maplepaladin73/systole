#!/usr/bin/env python3
"""Price removing the blocking host<->device copies inside a prefill chunk (8.68, CPU only).

8.67 counted 32 blocking copies in one eight-position `forward_prefill` chunk after 8.64:
8 token-row uploads, 16 rope-table uploads, 8 head logit downloads. This probe reads the
tree to confirm how many of those are still synchronous after the 8.68 wiring
(`upload_at_async` / new `download_at_async`), and prices the saving from stored
measurements. No GPU is touched.

Source audit (tree):
  * forward_prefill token rows  -> `upload_at_async` (8)
  * layer_res8 rope tables      -> `rope_upload` -> `upload_at_async` (16) via a persistent
    per-`Res` host keepalive, so the async copy's source outlives the call
  * forward_prefill head_all     -> `download_at_async` x8 + ONE `cuda.Gpu.sync()` at the end
  * the `head_all=false` (serving) arm keeps one blocking download (it is the last statement
    before return, and the caller reads `out` at once).
"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "prototype", "glimmer_resident.blood")
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")
CUDA = os.path.join(ROOT, "prototype", "vendor", "cuda", "cuda.blood")

BATCHED_CHUNK_MS = 166.25655   # prefill-262k-phases-current.log, batched one lane at 262144
SYNC_STALL_US = 19.87          # stored trace: mean short (<50us) sync->next-kernel stall (8.67)
SYNC_UPPER_US = 24.0           # 8.63: measured sync round trip (includes a GEMV)

def main():
    src = open(SRC).read()
    shim = open(SHIM).read()
    layer = src[src.index("pub fn layer_res8("):src.index("pub fn forward_prefill(")]
    fwd = src[src.index("pub fn forward_prefill("):]

    # synchronous upload()/download_at() call sites left in the two functions
    # The host-branch (`lctx.card=false`) uploads are reference-path only; the serving path is the
    # `if lctx.card` branch. Split the two so the audit names the path that ships.
    host_branch = fwd[fwd.index("} else {"):]
    sync_row = len(re.findall(r"cuda\.Gpu\.upload\(r\d+\.resid", fwd))
    sync_row_host = len(re.findall(r"cuda\.Gpu\.upload\(r\d+\.resid", host_branch))
    async_row = len(re.findall(r"upload_at_async\(r\d+\.resid", fwd))
    rope_helper = layer.count("rope_upload(")
    sync_rope = len(re.findall(r"cuda\.Gpu\.upload\(r\d+\.(cos|sin)", layer))
    print("forward_prefill token-row uploads: async %d / sync %d (card path %d, host reference %d)"
          % (async_row, sync_row, sync_row - sync_row_host, sync_row_host))
    print("layer_res8 rope uploads: rope_upload calls %d (each -> 2 async uploads)" % rope_helper)
    print("layer_res8 remaining sync rope uploads: %d" % sync_rope)
    assert async_row == 8 and rope_helper == 8 and sync_rope == 0

    # head downloads
    all_async = len(re.findall(r"download_at_async\(mut out", fwd))
    all_sync = len(re.findall(r"download_at\(mut out", fwd))
    print("forward_prefill head downloads: async %d / sync %d (serving head_all=false: 1 sync)"
          % (all_async, all_sync))
    assert all_async == 8
    print("  one explicit cuda.Gpu.sync() follows the 8 async downloads: %s"
          % ("yes" if fwd.count("cuda.Gpu.sync()?") >= 1 else "no"))

    # the async twins exist in the shim and the wrapper
    assert "bi_copy_h2d_at_async" in shim and "bi_copy_d2h_at_async" in shim
    assert "bi_copy_d2h_at_async" in open(CUDA).read()
    print("shim async twins: bi_copy_h2d_at_async, bi_copy_d2h_at_async present")

    # Two callers: the serve4 prompt chunk uses head_all=false (one blocking head download left);
    # the speculative-verify chunk uses head_all=true (8 async downloads + one sync).
    for name, removed in (("serving chunk (head_all=false)", 24), ("verify chunk (head_all=true)", 31)):
        low = removed * SYNC_STALL_US / 1000.0
        high = removed * SYNC_UPPER_US / 1000.0
        print("\n%s: %d blocking copies removed (32 -> %d)"
              % (name, removed, 8 if removed == 24 else 1))
        print("  %.2f .. %.2f ms = %.2f%% .. %.2f%% of the %.2f ms batched chunk"
              % (low, high, 100 * low / BATCHED_CHUNK_MS, 100 * high / BATCHED_CHUNK_MS,
                 BATCHED_CHUNK_MS))

    # decode step side-effect: layer_res4 / layer_res (4 lanes / 1 lane) rope uploads are now async
    l4 = src[src.index("pub fn layer_res4("):src.index("pub fn layer_res8(")]
    print("\ndecode four-lane layer_res4 rope_upload calls: %d (was 8 sync uploads per step when"
          " a lane's position changed)" % l4.count("rope_upload("))

    print("\nVERDICT: the 32 blocking copies 8.67 priced are now ordered on the stream; the serving")
    print("         chunk keeps one blocking head download and the verify chunk one head sync.")
    print("         Expected saving: 0.48-0.57 ms (serving) / 0.62-0.74 ms (verify) of the")
    print("         166.26 ms batched chunk. GPU parity + timing probe still to run.")

if __name__ == "__main__":
    main()
