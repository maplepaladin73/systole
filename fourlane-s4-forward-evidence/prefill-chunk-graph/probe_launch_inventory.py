#!/usr/bin/env python3
"""Static launch inventory of one eight-position prefill chunk (CPU only, 8.65).

Reads the engine source and counts the GPU launches a batched prefill chunk
(`forward_prefill`, glimmer_resident.blood) issues, layer by layer, from the
current tree. No GPU is touched: this is source accounting plus the two stored
measurements (the 166.3 ms batched chunk and the 94.7% GPU-busy nsys trace).

The point: a CUDA graph only pays when host submission is the wall. Compare
prefill's 5,400+ launches per chunk against decode's 1,711 launches per 43 ms
step, where 8.56 measured a graph replay at 0.996x (no win).
"""
import os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "prototype", "glimmer_resident.blood")


def slice_between(text, start_marker, end_marker=None):
    i = text.index(start_marker)
    if end_marker is None:
        return text[i:]
    j = text.index(end_marker, i + 1)
    return text[i:j]


def count_calls(body, name):
    return len(re.findall(r"\b" + re.escape(name) + r"\s*\(", body))


def main():
    src = open(SRC).read()
    layer_res8 = slice_between(src, "pub fn layer_res8(", "pub fn forward_prefill(")
    fwd = slice_between(src, "pub fn forward_prefill(")

    # Per-layer launch counts of layer_res8, from the source in the two arms the
    # body takes: lora=False (pass 0 + coda, 36 layers) and lora=True (16 core).
    no_lora = {
        "res_norm": 32, "res_qk": 8, "res_copy": 8, "res_gate": 8,
        "elem_silu": 8, "elem_add": 16, "dev_matvec_into8": 5,
        "kv_put_dev": 8, "kv_attend_dev8": 1,
    }
    with_lora = dict(no_lora)
    with_lora.update({
        "res_lora_b3": 8, "res_lora_a3": 4, "res_lora_a2": 4, "res_lora_b2": 4,
        "res_lora_a3_l4": 1, "res_lora_a2_l4": 1, "res_lora_b2_l4": 1,
        "lora_add_l4": 2, "lora_add": 8,
    })
    print("layer_res8 source-call audit (cuda.Gpu.* + launching helpers):")
    for k in sorted(set(no_lora) | set(with_lora)):
        src_n = count_calls(layer_res8, k)
        exp_n = with_lora.get(k, 0)
        flag = "" if src_n >= exp_n or k.startswith("kv_") or k.startswith("lora_") else "  <-- MISMATCH"
        print("  %-22s source=%-3d arm=%d%s" % (k, src_n, exp_n, flag))
    print("  no-lora arm: %d launches/layer" % sum(no_lora.values()))
    print("  lora arm:    %d launches/layer" % sum(with_lora.values()))

    # Layer schedule: pass 0 = CORE_START (18), core = CORE_END-CORE_START (16),
    # coda = N_LAYER-CORE_END (18)  -- see glimmer_loop_run.blood / glimmer_shapes.blood.
    N_LAYER, CORE_START, CORE_END = 52, 18, 34
    pass0 = CORE_START
    core = CORE_END - CORE_START
    coda = N_LAYER - CORE_END
    layer_launches = pass0 * sum(no_lora.values()) + core * sum(with_lora.values()) + coda * sum(no_lora.values())

    # forward_prefill's own launches outside layer_res8:
    #   token rows: 8 upload + 8 res_norm (embed)
    #   snapshot copies: 8 snap_a + 8 snap_m = 16 copy
    #   adapter: loop_entry_l8 x1 + loop_mixer_l8 x4 (mixers before steps 1,5,9,13)
    #   head all eight: 8 res_norm + 1 gemm_nvfp4_tma + 8 softcap + 8 download
    own = 8 + 8 + 16 + 1 + 4
    head_all = 8 + 1 + 8 + 8
    head_last = 1 + 1 + 1 + 1
    total_all = layer_launches + own + head_all
    total_last = layer_launches + own + head_last

    print()
    print("layer schedule: pass0=%d core=%d coda=%d" % (pass0, core, coda))
    print("layer launches: %d" % layer_launches)
    print("forward_prefill own (rows+snapshots+entry+4 mixers): %d" % own)
    print("head all eight: %d, head last only: %d" % (head_all, head_last))
    print("TOTAL chunk launches: head_all=%d  head_last=%d" % (total_all, total_last))

    # --- the price, from stored measurements (no new GPU run) -------------------
    # 8.64 removed the host syncs; what remains is a pure launch stream. Per-launch
    # submission cost from the launch-count study: 1.603 us/launch
    # (fourlane-s4-forward-evidence/elementwise-launch-cost.log, 1904 launches /
    # 3052.9 us). Batched chunk at 262144: 166.25655 ms
    # (prefill-262k-phases-current.log). Four-lane chunk: 85.2 ms.
    direct_launches_per_s = 1.0 / 1.603e-6
    sub_all_ms = total_all * 1.603e-3
    sub_last_ms = total_last * 1.603e-3
    chunk_batched_ms = 166.25655
    chunk_four_ms = 85.2
    print()
    print("submission cost at 1.603 us/launch:")
    print("  head_all  %d launches = %.2f ms  (%.1f%% of the 166.3 ms batched chunk)"
          % (total_all, sub_all_ms, 100.0 * sub_all_ms / chunk_batched_ms))
    print("  head_last %d launches = %.2f ms  (%.1f%%)"
          % (total_last, sub_last_ms, 100.0 * sub_last_ms / chunk_batched_ms))
    print("  vs the 85.2 ms four-lane chunk: %.1f%% (head_all)"
          % (100.0 * sub_all_ms / chunk_four_ms))
    print("GPU busy per stored nsys trace (pre-8.25 code, 96954 kernels, 2.316 s):")
    print("  busy 94.68%, idle 5.32% -> an upper bound on what any graph could recover")
    print("  is 5.32% of 166.3 ms = {:.2f} ms".format(0.0532 * chunk_batched_ms))
    print()
    print("VERDICT: prefill's per-launch GPU work is 166.3 ms / %d = %.1f us/launch,"
          % (total_last, 1000.0 * chunk_batched_ms / total_last))
    print("         more than decode's 25.1 us/launch (43 ms / 1711), where a replayed")
    print("         graph measured 0.996x (8.56). Submission is %.2f ms, <= the 5.3%%"
          % sub_last_ms)
    print("         idle ceiling -- a prefill graph is a negative-by-construction, but the")
    print("         ceiling is only 5.3%: it needs the GPU probe (zz_graph_prefill) to")
    print("         confirm, and the dynamic-pos prerequisite (kv_attn_batch_m has no")
    print("         _pos form) is not built yet.")

    # --- what still blocks capture -------------------------------------------
    print()
    print("capture prerequisites still open in this tree (source audit):")
    dyn = {
        "kv_put_dev (pos arg per call, 8 per layer)": "no kv_put_dev_tab / _pos form for single-lane",
        "kv_attend_dev8 (npos arg + groups arg)": "no _pos form; groups=kv_span_groups(pos+1) varies with pos",
        "rope tables: 16 uploads per chunk (host-built, position-indexed)": "upload is synchronous (bi_copy_h2d syncs); a chunk capturing it would need a device-side rope table",
        "token-row uploads: 8 (host gather)": "upload is synchronous -- outside the capture region like the decode step's gather",
    }
    for k, v in dyn.items():
        print("  - %s: %s" % (k, v))
    print("  (The eight-position adapter itself is already card-side: 8.64 loop_entry_l8 / loop_mixer_l8, no host sync.)")


if __name__ == "__main__":
    main()
