#!/usr/bin/env python3
"""CPU-only NVRTC compile check of the shim's embedded CUDA kernel source (8.70).

Extracts the string literals assigned to BI_KERNEL_SRC .. BI_TMA_SRC in
prototype/vendor/cuda/shim.c, concatenates them the way bi_kernels_init does,
and compiles the translation unit with NVRTC for compute_120.  No GPU is
touched: nvrtcCompileProgram is a compiler call.
"""
import ctypes
import os
import re
import sys

SHIM = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "prototype", "vendor", "cuda", "shim.c"))
PARTS = ["BI_KERNEL_SRC", "BI_LORA_L4_SRC", "BI_KV_L4_SRC", "BI_KV_F_SRC",
         "BI_KV_M_SRC", "BI_KV_M4_SRC", "BI_LOOP_SRC", "BI_WGEMM_SRC", "BI_TMA_SRC"]


def c_string_value(text, start):
    """Decode the C string literal list starting at `start` (just after '=')."""
    out = []
    i = start
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n":
            i += 1
        # C comments may sit between the concatenated literals (the shim annotates
        # the kernel source with // lines); skip them.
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
        i += 1  # closing quote
    return "".join(out)


def main():
    text = open(SHIM).read()
    pieces = []
    for name in PARTS:
        m = re.search(r"static const char \* " + name + r" =\s*", text)
        if not m:
            print("missing", name)
            return 1
        pieces.append(c_string_value(text, m.end()))
    src = "".join(pieces)
    open("/tmp/shim_kernels_870.cu", "w").write(src)
    names = ["kv_put_b8", "kv_put_l4_pos", "kv_put_l4", "gemm_nvfp4_tma",
             "kv_attn_partial", "kv_attn_combine", "res_norm8", "elem_add8",
             "elem_silu8", "res_gate8", "res_copy8", "res_qk8"]
    print("translation unit: %d bytes" % len(src))
    for nm in names:
        print("  %-18s %s" % (nm, "present" if re.search(r"\b" + nm + r"\s*\(", src) else "MISSING"))

    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"shim.cu", 0, None, None)
    print("nvrtcCreateProgram rc=%d" % rc)
    if rc != 0:
        return 1
    opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=sm_120", b"--std=c++17")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    print("nvrtcCompileProgram rc=%d" % rc)
    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    if log_size.value > 1:
        buf = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        print("log:\n" + buf.value.decode(errors="replace")[:4000])
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
