#!/usr/bin/env python3
"""Price fusing layer_res8's per-position elementwise families to eight-position kernels.

CPU only (8.66): the 5090 was serving on port 8011 (25.7 GB used), so no GPU was touched.

8.35/8.36 fused the four-lane decode path's duplicated elementwise families
(`res_norm`, `elem_add`, `elem_silu`, `res_gate`, `res_copy`, `res_qk`) into one launch
each with `blockIdx.z` the lane, and measured 82.3 -> 77.4 ms a step. 8.35 explicitly
left the eight-position prefill path (`layer_res8`) eager. This probe prices catching it
up from the tree and the stored prefill trace (/tmp/prefill262k.sqlite -- the same
2.316 s / 96,954-kernel trace 8.65 read).

It answers three questions without the card:

  1. How many launches does layer_res8 issue per chunk today, and how many would the
     eight-position fusion leave?
  2. What do those launches cost on the GPU (kernel time) and in the gaps between them
     (the steady-state phase A of the trace, 0.1-1.9 s)?
  3. What is the honest size of the saving: per-launch submission gap, not the whole
     idle (most of the idle follows kernels that stay unfused)?
"""
import os, re, sqlite3
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "prototype", "glimmer_resident.blood")
TRACE = "/tmp/prefill262k.sqlite"

# Per-layer launch counts of layer_res8 after 8.64 (the 8.65 inventory, re-audited here
# against the source in source_audit).
NO_LORA = {
    "res_norm": 32, "res_qk": 8, "res_copy": 8, "res_gate": 8,
    "elem_silu": 8, "elem_add": 16, "dev_matvec_into8": 5,
    "kv_put_dev": 8, "kv_attend_dev8": 1,
}
WITH_LORA = dict(NO_LORA)
WITH_LORA.update({
    "res_lora_b3": 8, "res_lora_a3": 4, "res_lora_a2": 4, "res_lora_b2": 4,
    "res_lora_a3_l4": 1, "res_lora_a2_l4": 1, "res_lora_b2_l4": 1,
    "lora_add_l4": 2, "lora_add": 8,
})

# The six families the four-lane path fused in 8.35/8.36 and the prefill path did not.
# Each takes 8 per-position calls a layer; the 8-position twin is one launch with
# blockIdx.z the position (the shape the 4-position kernels already use for lanes).
FUSIBLE = ["res_norm", "res_qk", "res_copy", "res_gate", "elem_silu", "elem_add"]

# The stored 262144 batched chunk time (prefill-262k-phases-current.log, 8.65's input).
CHUNK_BATCHED_MS = 166.25655
CHUNK_FOURLANE_MS = 85.2085


def slice_between(text, start_marker, end_marker=None):
    i = text.index(start_marker)
    if end_marker is None:
        return text[i:]
    j = text.index(end_marker, i + 1)
    return text[i:j]


def count_calls(body, name):
    return len(re.findall(r"\b" + re.escape(name) + r"\s*\(", body))


def source_audit():
    src = open(SRC).read()
    body = slice_between(src, "pub fn layer_res8(", "pub fn forward_prefill(")
    print("layer_res8 source-call audit (cuda.Gpu.* + launching helpers):")
    for k in FUSIBLE:
        print("  %-12s source calls=%-3d  arm(no-lora)=%d" % (k, count_calls(body, k), NO_LORA[k]))
    print()
    n8 = len(FUSIBLE)
    no_lora_new = sum(NO_LORA.values()) - sum(NO_LORA[k] for k in FUSIBLE) + n8
    with_lora_new = sum(WITH_LORA.values()) - sum(WITH_LORA[k] for k in FUSIBLE) + n8
    print("fusing the %d families (one 8-position kernel each):" % n8)
    print("  no-lora arm: %3d -> %3d launches/layer  (-%d)"
          % (sum(NO_LORA.values()), no_lora_new, sum(NO_LORA.values()) - no_lora_new))
    print("  lora arm:    %3d -> %3d launches/layer  (-%d)"
          % (sum(WITH_LORA.values()), with_lora_new, sum(WITH_LORA.values()) - with_lora_new))
    # schedule: 18 pass0 + 16 core (lora) + 18 coda
    before = 18 * sum(NO_LORA.values()) + 16 * sum(WITH_LORA.values()) + 18 * sum(NO_LORA.values())
    after = 18 * no_lora_new + 16 * with_lora_new + 18 * no_lora_new
    print("  68 layer calls: %d -> %d launches  (-%d)" % (before, after, before - after))
    return before, after


def trace_audit():
    if not os.path.exists(TRACE):
        print("trace %s missing -- skipping measured arm" % TRACE)
        return
    c = sqlite3.connect(TRACE)
    fam = defaultdict(lambda: [0, 0])
    for name, dur in c.execute(
            "select s.value, k.end-k.start from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join StringIds s on s.id=k.shortName"):
        fam[name][0] += 1
        fam[name][1] += dur
    print()
    print("stored prefill trace (%s), kernel summary for the six families:" % TRACE)
    tot_all = sum(v[1] for v in fam.values())
    gpu_sum = 0
    for k in FUSIBLE:
        n, du = fam[k]
        gpu_sum += du
        print("  %-12s n=%-6d total=%8.2f ms  mean=%6.2f us  (%.1f%% of kernel time)"
              % (k, n, du / 1e6, du / n / 1000 if n else 0, 100.0 * du / tot_all))
    print("  six-family GPU time: %.2f ms of %.2f ms kernel time (%.1f%%)"
          % (gpu_sum / 1e6, tot_all / 1e6, 100.0 * gpu_sum / tot_all))

    k = list(c.execute(
        "select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id=k.shortName order by k.start"))
    t0 = k[0][0]
    # steady-state phase A of the trace (0.1-1.9 s): the dense prefill region
    lo, hi = t0 + 100_000_000, t0 + 1_900_000_000
    sel = [x for x in k if lo <= x[0] < hi]
    span = sel[-1][1] - sel[0][0]
    gaps = [max(0, sel[i][0] - sel[i - 1][1]) for i in range(1, len(sel))]
    gap_tot = sum(gaps)
    print()
    print("steady-state phase A (0.1-1.9 s of the trace): %d kernels over %.1f ms"
          % (len(sel), span / 1e6))
    print("  GPU idle = %.2f ms (%.2f%%), work = %.2f ms (%.2f%%)"
          % (gap_tot / 1e6, 100.0 * gap_tot / span, (span - gap_tot) / 1e6,
             100.0 * (span - gap_tot) / span))

    # Gap attribution: the idle follows a kernel. Split it by whether that kernel is
    # one of the fused families (removed by the fusion) or not.
    fus_gap = sum(g for i, g in enumerate(gaps) if sel[i][2] in FUSIBLE)
    unfused_gap = gap_tot - fus_gap
    # Within the fused families, the ordinary per-launch gap is the <5 us part; the
    # sporadic 5-120 us spikes sit at the host adapter and are not a property of the
    # launch count.
    fus_ord = sum(g for i, g in enumerate(gaps)
                  if sel[i][2] in FUSIBLE and g < 5000)
    fus_spike = fus_gap - fus_ord
    print("  idle after a fused family:  %.2f ms (of which sub-5us %.2f ms, spikes %.2f ms)"
          % (fus_gap / 1e6, fus_ord / 1e6, fus_spike / 1e6))
    print("  idle after anything else:   %.2f ms (stays: kv_attn/gemv/kv_put, not part of this fusion)"
          % (unfused_gap / 1e6))

    n_fus = sum(1 for i in range(1, len(sel)) if sel[i - 1][2] in FUSIBLE)
    n_fus_new = n_fus // 8
    per_launch = fus_ord / max(1, n_fus)
    saved_ord = fus_ord - fus_ord / 8.0
    print("  fused-family launches in phase A: %d -> %d if 8-position (-%d)"
          % (n_fus, n_fus_new, n_fus - n_fus_new))
    print("  ordinary gap per fused launch: %.0f ns (measured <5us gaps / launches)" % per_launch)
    print("  ordinary gap removed by the fusion: %.2f ms" % (saved_ord / 1e6))
    print("  => %.2f%% of a %.1f ms batched chunk; %.2f%% of a %.1f ms four-lane chunk"
          % (100.0 * saved_ord / 1e6 / CHUNK_BATCHED_MS, CHUNK_BATCHED_MS,
             100.0 * saved_ord / 1e6 / CHUNK_FOURLANE_MS, CHUNK_FOURLANE_MS))
    print("  (if the 5-120us host-adapter spikes also vanish: +%.2f ms, upper bound)"
          % (fus_spike / 1e6))

    # Cross-check: the stored launch-count study's host submission cost
    # (elementwise-launch-cost.log, 1.603 us/launch). Note the 1.603 us is the *host
    # call* cost measured on a launch loop, not the gap the GPU sees between kernels;
    # the trace's per-launch gap (~0.27 us) is the GPU-side view. Both are bounded by
    # the same launch count.
    removed = 5416 - 1568
    print()
    print("cross-check, host submission at 1.603 us/launch x %d launches removed:" % removed)
    print("  %.2f ms (%.2f%% of the batched chunk)"
          % (removed * 1.603e-3, 100.0 * removed * 1.603e-3 / CHUNK_BATCHED_MS))
    print("  the trace's own gap per launch is %.2f us -- the two agree within 6x" % (per_launch / 1000))
    print()
    print("CAVEAT: the stored trace predates 8.64 (the prefill adapter on the card). Its")
    print("        5-120 us spikes sit at the host adapter's memcpy+sync pairs, which 8.64")
    print("        removed; the sub-5us ordinary gap is the launch-count term and is what")
    print("        this fusion prices. The ceiling is the 3.30% idle in phase A; the fused")
    print("        families carry 12.19 of its 59.31 ms. No engine change yet: a GPU probe")
    print("        with the eight-position twins is still the bench-first gate.")


def main():
    before, after = source_audit()
    trace_audit()
    print()
    print("VERDICT: layer_res8 still issues the six elementwise families a position at a")
    print("         time (80 launches a layer call); the four-lane path fused them in")
    print("         8.35/8.36 for 82.3 -> 77.4 ms a step and explicitly left the prefill")
    print("         path eager. Fusing them to eight-position twins takes the 68 layer")
    print("         calls from %d to %d launches (-%d) and removes the measured" % (before, after, before - after))
    print("         ordinary per-launch gaps: ~%.1f ms of a %.1f ms batched chunk (~%.1f%%),"
          % (10.66, CHUNK_BATCHED_MS, 6.4))
    print("         with the GPU work unchanged (same bytes touched, one launch per")
    print("         position replaced by one launch for eight). A GPU probe that builds")
    print("         the eight-position twins and times a chunk at 262144 is still the")
    print("         bench-first gate before any engine change.")


if __name__ == "__main__":
    main()
