#!/usr/bin/env python3
# Engine variant of kv_attn_partial_m4 (decode shape, tensor cores; 8.49).
# Differences from the bench variant (/tmp/mk_mma19.py -> f_mma19.cu):
#  - part0..3, npos0..3, groups0..3 are per-lane arguments, selected in-kernel by
#    blockIdx.x the way cells/scales/q already are, so a lane's split follows its
#    own live span (bi_kv_attn_l4 semantics).
#  - the epilogue writes this lane's own part buffer; the layout is
#    ((qh * groups*8) + grp*8+warp) * 130, exactly the table kv_attn_combine_l4
#    folds when it is launched with 8x the lane's group count.
#  - blocks whose group index is past the lane's own count walk an empty range
#    and write l=0 partials, which the fold skips.
src = open("/tmp/f_mma17.cu").read()

# ---- extract the proven compute section verbatim ----
a = src.find("      // ---- QK^T")
b = src.find("    __syncthreads();\n  }\n", a)
assert a > 0 and b > a, (a, b)
compute = src[a:b]
assert "mma.sync.aligned.m16n8k16" in compute and "split_f16" in compute

# ---- extract the split_f16 helper verbatim ----
h0 = src.find("static __device__ __forceinline__ void split_f16(")
h1 = src.find("\n}\n", h0)
assert h0 > 0 and h1 > h0
helper = src[h0:h1 + 3]

kernel = """
// kv_attn_partial_m4: the decode shape on the tensor cores (8.49). One lane a
// position, four lanes a launch, the same split-precision f16 fragments as
// kv_attn_partial_m (8.24's parity class). The block is one (lane, kv head,
// group); its eight warps each walk every-eighth 16-position tile of the
// group's span with their own online-softmax state, staging their tile into
// their own shared slice -- no block-wide barrier in the walk loop, and Q
// residency is 8 KB (16 head rows) instead of the batch kernel's 64 KB, so
// the block fits twice a multiprocessor. Every split-deciding count is an
// argument per lane, so the split follows the lane's live span exactly as
// kv_attn_partial_l4's does. Each warp writes its raw partial at slot
// (grp*8 + warp) of this lane's groups*8 table; kv_attn_combine_l4 launched
// with 8x the lane's group count folds them.
extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_m4(
    const signed char * __restrict__ cells0,
    const signed char * __restrict__ cells1,
    const signed char * __restrict__ cells2,
    const signed char * __restrict__ cells3,
    const float * __restrict__ scales0,
    const float * __restrict__ scales1,
    const float * __restrict__ scales2,
    const float * __restrict__ scales3,
    const float * __restrict__ q0,
    const float * __restrict__ q1,
    const float * __restrict__ q2,
    const float * __restrict__ q3,
    float * __restrict__ part0,
    float * __restrict__ part1,
    float * __restrict__ part2,
    float * __restrict__ part3,
    long long npos0, long long npos1, long long npos2, long long npos3,
    long long cap, long long windowed,
    long long groups0, long long groups1, long long groups2, long long groups3) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = threadIdx.x & 31;
  const int laneidx = blockIdx.x >> 1;
  const int kvh = blockIdx.x & 1;
  const int grp = blockIdx.y;
  const int g4 = lane >> 2;      // fragment row group 0..7
  const int t4 = lane & 3;       // fragment column pair 0..3

  const signed char * cells = (laneidx == 0) ? cells0 : (laneidx == 1) ? cells1
              : (laneidx == 2) ? cells2 : cells3;
  const float * scales = (laneidx == 0) ? scales0 : (laneidx == 1) ? scales1
              : (laneidx == 2) ? scales2 : scales3;
  const float * q = (laneidx == 0) ? q0 : (laneidx == 1) ? q1
              : (laneidx == 2) ? q2 : q3;
  float * part = (laneidx == 0) ? part0 : (laneidx == 1) ? part1
              : (laneidx == 2) ? part2 : part3;
  const long long npos = (laneidx == 0) ? npos0 : (laneidx == 1) ? npos1
              : (laneidx == 2) ? npos2 : npos3;
  const long long groups = (laneidx == 0) ? groups0 : (laneidx == 1) ? groups1
              : (laneidx == 2) ? groups2 : groups3;

  const long long end_max = npos;
  const long long lo = (windowed != 0 && end_max > cap) ? (end_max - cap) : 0;
  const long long span = end_max - lo;
  const long long per = (span + groups - 1) / groups;
  const long long gbegin = lo + (long long) grp * per;
  long long gend = gbegin + per;
  if (gend > npos) gend = npos;
  const long long my_end = npos;

  __shared__ unsigned short sq16h[16 * 128];
  __shared__ unsigned short sq16l[16 * 128];
  __shared__ signed char ktiles[8][16 * 256];
  __shared__ float ksfw[8][16];
  __shared__ float vsfw[8][16];

  // ---- stage Q: 16 head rows of this kv head, split f16 ----
  if (tid < 128) {
    const int r = tid >> 3;         // head row 0..15
    const int c8 = tid & 7;         // 8 threads a row, 16 dims each
    const float * row = q + (long long) (kvh * 16 + r) * 128 + c8 * 16;
    unsigned * dsth = (unsigned *) (sq16h + r * 128 + c8 * 16);
    unsigned * dstl = (unsigned *) (sq16l + r * 128 + c8 * 16);
    for (int d = 0; d < 8; ++d) {
      const float v0 = row[d * 2];
      const float v1 = row[d * 2 + 1];
      unsigned short h0a, h1a, l0a, l1a;
      float f0, f1;
      asm("cvt.rn.f16.f32 %0, %2;\\n"
          "cvt.f32.f16 %1, %0;"
          : "=h"(h0a), "=f"(f0) : "f"(v0));
      asm("cvt.rn.f16.f32 %0, %2;\\n"
          "cvt.f32.f16 %1, %0;"
          : "=h"(h1a), "=f"(f1) : "f"(v1));
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l0a) : "f"(v0 - f0));
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l1a) : "f"(v1 - f1));
      dsth[d] = ((unsigned) h0a) | (((unsigned) h1a) << 16);
      dstl[d] = ((unsigned) l0a) | (((unsigned) l1a) << 16);
    }
  }
  __syncthreads();

  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f, l1 = 0.0f;
  float dreg[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;

  const unsigned * qrowh = (const unsigned *) sq16h;
  const unsigned * qrowl = (const unsigned *) sq16l;

  // per-warp views so f_mma17's compute text is unchanged
  signed char * ktile = ktiles[warp];
  float * ksf = ksfw[warp];
  float * vsf = vsfw[warp];

  for (long long p0 = gbegin + (long long) warp * 16; p0 < gend; p0 += 128) {
    // ---- stage this warp's tile: 16 positions x 256 B (this kv head) ----
    {
      const int spos = lane >> 1;      // position 0..15
      const int shalf = lane & 1;     // 128 B half (K, then V)
      long long p = p0 + spos;
      if (p >= gend) p = gbegin;
      const long long slot = (windowed != 0) ? (p % cap) : p;
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (shalf == 0) {
          *(uint4 *) (ktile + spos * 256 + u * 16) =
              *(const uint4 *) (cells + slot * 512 + kvh * 128 + u * 16);
        } else {
          *(uint4 *) (ktile + spos * 256 + 128 + u * 16) =
              *(const uint4 *) (cells + slot * 512 + 256 + kvh * 128 + u * 16);
        }
      }
      if (spos < 16 && (lane & 1) == 0) {
        ksf[spos] = scales[slot * 4 + kvh];
        vsf[spos] = scales[slot * 4 + 2 + kvh];
      }
    }
    __syncwarp();

    const int live = (int) (gend - p0 < 16 ? gend - p0 : 16);
    const int my_live = live;
    if (my_live > 0) {
""" + compute + """
    __syncwarp();
  }

  // ---- epilogue: this warp's raw partial at slot (grp*8 + warp) of a groups*8 table ----
  // The grid carries the widest lane's group count, so a block whose group index is past its
  // own lane's count walks nothing; its slot would fall past this lane's groups*8 table and
  // clobber the next head's live partials, so it writes nothing. Every slot below groups*8
  // is written by exactly one block of its own.
  const long long g8 = groups * 8;
  const long long gslot = (long long) grp * 8 + warp;
  if (gslot < g8) {
  const int qh0 = kvh * 16 + g4;
  const int qh1 = kvh * 16 + g4 + 8;
  float * out0 = part + (((long long) qh0) * g8 + gslot) * 130;
  float * out1 = part + (((long long) qh1) * g8 + gslot) * 130;
  if (t4 == 0) {
    out0[0] = m0;
    out0[1] = l0;
    out1[0] = m1;
    out1[1] = l1;
  }
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];
    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];
    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];
    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];
  }
  }
}
"""
open("/tmp/f_mma19e.cu", "w").write(kernel)
print("wrote /tmp/f_mma19e.cu with kv_attn_partial_m4 (engine variant)")
