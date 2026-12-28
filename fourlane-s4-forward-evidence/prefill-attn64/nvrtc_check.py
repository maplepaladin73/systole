#!/usr/bin/env python3
"""CPU-only NVRTC compile check of attn_p64_kernel.cu for sm_120 (no GPU touch)."""
import ctypes, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "attn_p64_kernel.cu")


def main():
    src = open(SRC, "rb").read()
    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"attn_p64_kernel.cu", 0, None, None)
    if rc != 0:
        print("nvrtcCreateProgram rc", rc)
        return 1
    opts = [b"--gpu-architecture=sm_120", b"--std=c++17"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
    logsz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(logsz))
    log = ctypes.create_string_buffer(logsz.value)
    nvrtc.nvrtcGetProgramLog(prog, log)
    if rc != 0:
        print("nvrtcCompileProgram rc", rc)
        print(log.value.decode(errors="replace"))
        return 1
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
        print(r.stdout)
        return 1
    sass = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", cubin],
                          capture_output=True, text=True).stdout
    ops = {}
    for line in sass.splitlines():
        s = line.strip()
        if not s.startswith("/*"): continue
        parts = s.split("*/", 1)[-1].strip().split()
        if not parts: continue
        op = parts[0]
        if op.startswith("@"): op = parts[1] if len(parts) > 1 else op
        base = op.split(".")[0]
        ops[base] = ops.get(base, 0) + 1
    tot = sum(ops.values())
    print(f"\nSASS instructions (both kernels): {tot}")
    for k in sorted(ops, key=lambda x: -ops[x]):
        if ops[k] >= 4:
            print(f"  {k:10s} {ops[k]}")
    os.unlink(ptx_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
