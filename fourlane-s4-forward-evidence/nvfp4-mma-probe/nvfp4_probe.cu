// nvfp4_probe.cu: does the block-scaled NVFP4 tensor-core mma execute on this
// sm_120 card through the NVRTC path the engine's shim uses, and what are its
// scale semantics? One warp runs one m16n8k64 tile with host-loaded fragments.
//
// The test cases are built so the expected result is layout-independent where
// possible (uniform A/B codes and uniform scales), which pins: the instruction
// executes, the scales multiply through, which byte of a scale register is
// live, and which A register maps to which k-group. The row/column fragment
// layout is not exercised by these -- it is verified at port time against the
// engine's own parity gates, from the published SM12x layout (lane l holds 8
// e2m1 values a register, first in the low nibbles; rows l/4 and l/4+8 of A,
// column l/4 of B).
typedef unsigned int u32;

extern "C" __global__ void probe_nv4(const u32 * a, const u32 * b,
                                     const u32 * sfa, const u32 * sfb,
                                     float * out) {
  const int lane = threadIdx.x & 31;
  u32 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
  u32 b0 = b[0], b1 = b[1];
  u32 fa = sfa[lane];
  u32 fb = sfb[lane];
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  asm volatile(
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
    "%10, {0, 0}, %11, {0, 0};"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
      "r"(b0), "r"(b1),
      "r"(fa), "r"(fb));
  out[lane * 4 + 0] = d0;
  out[lane * 4 + 1] = d1;
  out[lane * 4 + 2] = d2;
  out[lane * 4 + 3] = d3;
}
