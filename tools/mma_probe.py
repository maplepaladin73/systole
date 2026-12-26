import ctypes, sys

lib = None
for cand in ("libnvrtc.so.12", "libnvrtc.so", "libnvrtc.so.13"):
    try:
        lib = ctypes.CDLL(cand)
        break
    except OSError:
        continue
if lib is None:
    print("no libnvrtc")
    sys.exit(1)

def build(name, src, arch):
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), name.encode(), 0, None, None)
    if rc != 0:
        return ("create", rc, "")
    opts = [("--gpu-architecture=" + arch).encode(), b"--std=c++14"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value + 1)
    lib.nvrtcGetProgramLog(prog, buf)
    return (name, rc, buf.value.decode(errors="replace").strip())

TRIVIAL = 'extern "C" __global__ void k(float * p) { p[0] = 1.0f; }'

# The 5th-gen block-scaled FP4 MMA. Operand shape is D(4 x u32) A(4) B(2) plus the scale vectors.
MMA = r'''
typedef unsigned int u32;
extern "C" __global__ void mma_probe(const u32 * a, const u32 * b, float * d, const u32 * sa, const u32 * sb) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  u32 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
  u32 b0 = b[0], b1 = b[1];
  u32 s0 = sa[0], s1 = sb[0];
  asm volatile(
    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::1X {%0,%1,%2,%3}, "
    "{%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%13,%14,%15};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(s0), "r"(s0), "r"(s1), "r"(s1),
      "r"(s1), "r"(s1));
  d[0] = d0;
  d[1] = d1;
  d[2] = d2;
  d[3] = d3;
}
'''

# Without block scales: the plain f8f6f4 route, which would take 4-bit codes widened to e4m3.
F8 = r'''
typedef unsigned int u32;
extern "C" __global__ void mma_f8(const u32 * a, const u32 * b, float * d) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  u32 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
  u32 b0 = b[0], b1 = b[1];
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  d[0] = d0;
}

// And the conversion the block-scaled route needs anyway: two floats to one packed e2m1 byte.
extern "C" __global__ void cvt_probe(const float * x, unsigned short * out) {
  unsigned short r;
  asm volatile("cvt.rn.satfinite.e2m1x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(x[0]), "f"(x[1]));
  out[0] = r;
}
'''

for arch in ("sm_120a", "sm_120", "compute_120a", "compute_120"):
    name, rc, log = build("trivial.cu", TRIVIAL, arch)
    print(f"{arch:12s} trivial rc={rc} {log.splitlines()[:1]}")

for arch in ("sm_120a", "compute_120a", "sm_120", "compute_120"):
    for tag, src in (("mxf4nvf4", MMA), ("f8f6f4+cvt", F8)):
        name, rc, log = build("probe.cu", src, arch)
        first = [l for l in log.splitlines() if "error" in l.lower()][:2]
        print(f"{arch:12s} {tag:10s} rc={rc} {first}")
