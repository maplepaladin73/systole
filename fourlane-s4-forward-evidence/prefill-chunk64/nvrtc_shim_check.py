#!/usr/bin/env python3
"""CPU-only NVRTC check of the shim translation unit (the exact bi_src_parts
concatenation bi_kernels_init compiles, including BI_P64_SRC), for sm_120."""
import ctypes, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")
# derive the part names from bi_src_parts so the check always matches the shim
text = open(SHIM).read()
m = re.search(r"bi_src_parts\[\]\s*=\s*\{([^}]*)\}", text)
if not m:
    m = re.search(r"bi_src_parts\s*\[\s*\]\s*=\s*\{([^}]*)\}", text)
names = [x.strip() for x in m.group(1).split(",") if x.strip() and x.strip() != "0"] if m else None
if names is None:
    # fall back to the literal list
    i = text.index("bi_src_parts")
    j = text.index("};", i)
    names = [x.strip() for x in text[i:j].split("{", 1)[1].split(",") if x.strip() and x.strip() != "0"]


def c_string_value(text, start):
    out = []; i = start; n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n": i += 1
        if text.startswith("//", i):
            j = text.find("\n", i); i = n if j < 0 else j + 1; continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2); i = n if j < 0 else j + 2; continue
        if i >= n or text[i] != '"': break
        i += 1
        while i < n and text[i] != '"':
            if text[i] == "\\" and i + 1 < n:
                esc = text[i + 1]
                out.append({"n": "\n", "t": "\t", "\\": "\\", '"': '"'}.get(esc, esc)); i += 2
            else:
                out.append(text[i]); i += 1
        i += 1
    return "".join(out)


pieces = []
for name in names:
    m = re.search(r"static const char \* " + name + r" =\s*", text)
    assert m, name
    pieces.append(c_string_value(text, m.end()))
src = "#include <cuda_fp16.h>\n" + "\n".join(pieces)
# The shim TU is raw PTX; a few helper types are only in the host shim. Compile as-is.
src = src.replace("#include <cuda_fp16.h>\n", "")
print("parts:", len(names), "source bytes:", len(src), "p64 present:",
      "kv_attn_partial_p64" in src, "combine present:", "kv_attn_combine_p64" in src)
nvrtc = ctypes.CDLL("libnvrtc.so.12")
prog = ctypes.c_void_p()
rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"shim.cu", 0, None, None)
assert rc == 0, rc
opts = [b"--gpu-architecture=sm_120", b"--std=c++17"]
arr = (ctypes.c_char_p * len(opts))(*opts)
rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
lsz = ctypes.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
log = ctypes.create_string_buffer(lsz.value); nvrtc.nvrtcGetProgramLog(prog, log)
if rc != 0:
    print("NVRTC rc", rc); print(log.value.decode(errors="replace")[-4000:]); sys.exit(1)
print("NVRTC compile ok (sm_120)")
errs = [l for l in log.value.decode(errors="replace").splitlines() if "error" in l.lower()]
print("errors:", len(errs))
