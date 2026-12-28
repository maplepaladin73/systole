#!/usr/bin/env python3
"""CPU-only SASS census of the H32 kernel (no GPU touch).

Compiles the standalone kernel for sm_120 with NVRTC + ptxas and reports
registers, stack/spills, shared use and the instruction mix of the HMMA span.

Usage: python3 sass_census.py [kernel.cu]
"""
import ctypes, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "attn_h32_kernel.cu")


def main():
    src_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    src = open(src_path, "rb").read()
    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"h32.cu", 0, None, None) == 0
    opts = [b"--gpu-architecture=sm_120", b"--std=c++17"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
    logsz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(logsz))
    log = ctypes.create_string_buffer(logsz.value)
    nvrtc.nvrtcGetProgramLog(prog, log)
    if rc != 0:
        print(log.value.decode(errors="replace"))
        sys.exit(1)
    ptxsz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptxsz))
    ptx = ctypes.create_string_buffer(ptxsz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    with tempfile.NamedTemporaryFile(suffix=".ptx", delete=False) as f:
        f.write(ptx.value)
        ptx_path = f.name
    cubin = ptx_path[:-4] + ".cubin"
    r = subprocess.run(["/usr/local/cuda/bin/ptxas", "-arch=sm_120", "-v", "-o", cubin, ptx_path],
                       capture_output=True, text=True)
    print(r.stderr.strip())
    if r.returncode != 0:
        sys.exit(1)
    sass = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", cubin],
                          capture_output=True, text=True).stdout
    ins = []
    for l in sass.splitlines():
        m = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(@\S+\s+)?([A-Z0-9_.]+)", l)
        if m:
            ins.append((int(m.group(1), 16), m.group(3)))
    h = [a for a, o in ins if o.startswith("HMMA")]
    span = [o for a, o in ins if h[0] <= a <= h[-1]]
    from collections import Counter
    c = Counter(span)
    print("total SASS:", len(ins), " HMMA span:", len(span))
    for k in ("HMMA.16816.F32", "LDS", "LDS.64", "FMUL", "FADD", "MUFU.EX2",
              "FSETP.GEU.AND", "PLOP3.LUT", "FMNMX", "PRMT", "F2F.F16.F32"):
        print(f"  {c[k]:5d} {k}")
    print("  spills/LDL/STL:", sum(1 for _, o in ins if o.startswith("LDL") or o.startswith("STL")))


if __name__ == "__main__":
    main()
