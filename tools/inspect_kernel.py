import os
import ctypes, sys

P = os.path.expanduser("~/.openclaw/workspace/research/blood-inference-engine/prototype/vendor/cuda/shim.c")
lines = open(P).read().split("\n")
start = None
for i, l in enumerate(lines):
    if "typedef unsigned short u16" in l and l.strip().startswith('"'):
        start = i
        break
if start is None:
    print("module literal not found")
    sys.exit(1)

def unescape(l):
    s = l.strip()
    assert s.startswith('"') and s.endswith('"'), s
    body = s[1:-1]
    return body.replace('\\\\', '\x00').replace('\\"', '"').replace('\\n', '\n').replace('\t', '\t').replace('\x00', '\\')

src = []
i = start
while i < len(lines):
    t = lines[i].strip()
    if t.startswith("//") or t == "":
        i += 1
        continue
    if not t.startswith('"'):
        break
    src.append(unescape(t))
    i += 1
src = "".join(src)
print("extracted", len(src), "chars from", i - start, "lines of array")
open("/tmp/mod_now.cu", "w").write(src)

lib = None
for c in ("libnvrtc.so.12", "libnvrtc.so"):
    try:
        lib = ctypes.CDLL(c)
        break
    except OSError:
        pass

prog = ctypes.c_void_p()
lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"mod_now.cu", 0, None, None)
opts = [b"--gpu-architecture=sm_120", b"--std=c++14", b"--ptxas-options=-v"]
arr = (ctypes.c_char_p * len(opts))(*opts)
rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
n = ctypes.c_size_t()
lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
buf = ctypes.create_string_buffer(n.value + 1)
lib.nvrtcGetProgramLog(prog, buf)
log = buf.value.decode(errors="replace")
print("compile rc", rc)
out = []
cur = None
for l in log.splitlines():
    if "Function properties for" in l:
        cur = l.split("for")[-1].strip()
        out.append((cur, None, None))
    elif "registers" in l and out:
        out[-1] = (out[-1][0], l.strip(), out[-1][2])
    elif "spill" in l and out:
        out[-1] = (out[-1][0], out[-1][1], l.strip())
    elif "error" in l.lower():
        out.append((l.strip(), None, None))
for name, regs, spill in out:
    print(f"{name:28s} {regs or ''} {spill or ''}")
