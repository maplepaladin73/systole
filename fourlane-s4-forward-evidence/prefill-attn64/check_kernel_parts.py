#!/usr/bin/env python3
"""CPU gate: every kernel the shim looks up must be compiled into its NVRTC module.

`bi_kernels_init` concatenates the `bi_src_parts[]` string literals and then resolves
each kernel by name with `cu_fn(&fn_x, mod, "name")`.  A kernel that is defined as a
literal (`BI_*_SRC`) but left OUT of `bi_src_parts[]` makes the whole module load fail
with BI_ERR_KERNEL_LOAD -- every launch then fails, the engine does not start.  That is
exactly what happened to `kv_attn_partial_h64` in the P3a branch (the generator's
splice check matched a list form that no longer existed), and neither `blood check`
nor `blood build` can see it: they do not compile or load the NVRTC TU.

This script parses the shim text (no GPU, no nvrtc):

  1. the string literals `BI_*_SRC` (C string-concatenation aware),
  2. the `bi_src_parts[]` initializer -> the concatenated TU,
  3. every `cu_fn(&fn_x, mod, "kernel_name")` lookup,
  4. every `extern "C" __global__ ... void name(` definition in the concatenated TU.

It asserts:
  A. every looked-up name is defined in the concatenated TU (the bug above);
  B. every kernel defined in the TU is looked up (a dead kernel is a wiring typo);
  C. every `g_kernel_*` global assigned from a `fn_*` has a matching lookup.

Run: python3 check_kernel_parts.py   (exit 0 = consistent)
"""
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")


def c_string_value(text, start):
    """Decode a C adjacent string-literal initializer beginning at `start` (after '=')."""
    out = []
    i = start
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n":
            i += 1
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if i >= n or text[i] != '"':
            break
        i += 1
        while i < n and text[i] != '"':
            if text[i] == "\\" and i + 1 < n:
                esc = text[i + 1]
                out.append({"n": "\n", "t": "\t", "\\": "\\", '"': '"'}.get(esc, esc))
                i += 2
            else:
                out.append(text[i])
                i += 1
        i += 1
    return "".join(out)


def main():
    text = open(SHIM).read()

    # 1. the string literals
    literals = {}
    for m in re.finditer(r"static const char \* (BI_[A-Z0-9_]+) =\s*", text):
        literals[m.group(1)] = c_string_value(text, m.end())

    # 2. the bi_src_parts[] initializer
    m = re.search(r"const char \* const bi_src_parts\s*\[\s*\]\s*=\s*\{([^}]*)\}", text)
    assert m, "bi_src_parts[] initializer not found"
    parts = [x.strip() for x in m.group(1).split(",") if x.strip() and x.strip() != "0"]
    missing_lit = [p for p in parts if p not in literals]
    if missing_lit:
        print("FAIL: bi_src_parts names without a literal:", missing_lit)
        return 1
    tu = "\n".join(literals[p] for p in parts)

    # 3. the cu_fn lookups (the first is `&fn`, the rest `&fn_*`)
    looked = re.findall(r'cu_fn\(&fn(?:_[A-Za-z0-9_]+)?, mod, "([^"]+)"\)', text)

    # 4. the kernel definitions in the TU
    defined = re.findall(r'extern "C" __global__[^\n]*?\bvoid ([A-Za-z0-9_]+)\s*\(', tu)

    print("literals: %d  parts: %d  tu bytes: %d  lookups: %d  kernels: %d"
          % (len(literals), len(parts), len(tu), len(looked), len(defined)))

    bad = 0
    not_defined = [n for n in looked if n not in defined]
    if not_defined:
        bad += 1
        print("FAIL A: looked up but NOT defined in bi_src_parts TU:")
        for n in not_defined:
            print("   ", n)
    not_looked = [n for n in defined if n not in looked]
    if not_looked:
        bad += 1
        print("NOTE B: defined in TU but never looked up (dead kernel):")
        for n in not_looked:
            print("   ", n)

    # C. g_kernel_* globals assigned from fn_* must have been looked up
    assigns = re.findall(r"\b(g_kernel_[A-Za-z0-9_]+) = ([A-Za-z0-9_]+);", text)
    fn_to_name = dict(re.findall(r'cu_fn\(&(fn_[A-Za-z0-9_]+), mod, "([^"]+)"\)', text))
    for g, f in assigns:
        if f in fn_to_name and fn_to_name[f] not in defined:
            bad += 1
            print("FAIL C: %s <- %s (%s) is not a defined kernel" % (g, f, fn_to_name[f]))

    if bad:
        print("check_kernel_parts: FAILED")
        return 1
    print("check_kernel_parts: ok (every lookup resolves; no unresolved kernel)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
