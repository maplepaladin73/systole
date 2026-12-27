#!/usr/bin/env python3
"""Count the elementwise launches layer_res8 issues before/after the 8.69 fusion (CPU only).

Before = main (8.68, the tree this branch is based on), after = this branch's working tree.
"""
import os, re, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_REL = os.path.join("prototype", "glimmer_resident.blood")


def layer8_body(text):
    i = text.index("pub fn layer_res8(")
    j = text.index("pub fn forward_prefill(")
    return text[i:j]


def counts(body):
    c = {}
    for name in ("res_norm", "elem_add", "elem_silu", "res_qk", "res_gate", "res_copy"):
        c[name] = len(re.findall(r"cuda\.Gpu\." + name + r"\(", body))
        c[name + "8"] = len(re.findall(r"cuda\.Gpu\." + name + r"8\(", body))
    return c


before = layer8_body(subprocess.check_output(["git", "-C", ROOT, "show", "main:" + SRC_REL]).decode())
after = layer8_body(open(os.path.join(ROOT, SRC_REL)).read())
cb, ca = counts(before), counts(after)

print("layer_res8 elementwise launches per layer call (8.68 main -> 8.69 branch):")
tot_b = tot_a = 0
for n in ("res_norm", "elem_add", "elem_silu", "res_qk", "res_gate", "res_copy"):
    print("  %-10s single-position calls=%-2d  eight-position calls=%d" % (n, cb[n], ca[n + "8"]))
    tot_b += cb[n]
    tot_a += ca[n + "8"]
print("  %-10s total single-position calls=%d -> eight-position calls=%d (removed a layer call: %d)"
      % ("all six", tot_b, tot_a, tot_b - tot_a))
removed = (tot_b - tot_a) * 68   # 18 pass0 + 16 core + 18 coda layer calls a chunk
print("per chunk (68 layer calls): %d -> %d launches a chunk; removed %d"
      % (tot_b * 68, tot_a * 68, removed))
print("8.66 priced 3,848 removed launches a chunk from the eager path's 5,478-kernel inventory.")
print("at 1.603 us/launch (host submission, elementwise-launch-cost.log): %.2f ms (%.1f%% of 65.22 ms batched)"
      % (removed * 1.603e-3, 100 * removed * 1.603e-3 / 65.22))
print("at 267 ns/launch (trace ordinary gap, 8.66):                       %.2f ms (%.1f%% of 65.22 ms batched)"
      % (removed * 0.267e-3, 100 * removed * 0.267e-3 / 65.22))
print("baseline: 8.68 batched chunk at 262144, head_all=true, 65.22 ms (8.64: 64.88 ms);")
print("the 166.26 ms 8.25 figure is the four-lane chunk, not this comparison.")
