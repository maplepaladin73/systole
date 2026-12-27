// f_mma17: the tensor-core attention, second precision revision.
//
// f_mma16 passed shape and semantics (8/8 argmax everywhere, worst logit delta
// 0.153 against the serial path) but sat 2% over the 0.15 gate: the f16 Q
// rounding contributes ~75% of the kernel's error (measured: pre-rounding Q to
// f16 on both sides of the bench drops the merged-output worst from 0.052 to
// 0.013). The fix is the classic split-precision dot: Q = Qh + Ql with both
// halves in f16, two mma.sync per fragment accumulating into the same f32
// registers. Ql is the rounding residual of Qh, so the pair carries ~22
// mantissa bits -- the Q.K dot is exact to f32 level.
//
// To fit both halves in shared memory the block now owns ONE kv head:
// grid (2, groups, 1), blockIdx.x = kvh, 256 threads, 8 warps (one a batch
// position). Q residency halves (128 rows), the tile stages only the block's
// kv head (256 B a position), and everything else -- the online softmax, the
// P.V path, the raw-partial epilogue -- is f_mma16's proven code.
//
// Raw PTX only (no headers, so the engine's NVRTC compile needs no include
// path): cvt.rn.f16.f32 for Q and P, cvt.rn.f16.s32 for the K/V cells, and
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for all three dots.
// f32 -> (f16 high, f16 low residual) of the rounding: hi + lo carries ~22
// mantissa bits, so a dot built from the two halves matches an f32 dot.
static __device__ __forceinline__ void split_f16(float v, unsigned short * hi, unsigned short * lo) {
  unsigned short h;
  float f;
  asm("cvt.rn.f16.f32 %0, %2;\n"
      "cvt.f32.f16 %1, %0;"
      : "=h"(h), "=f"(f) : "f"(v));
  unsigned short l;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(v - f));
  *hi = h;
  *lo = l;
}

extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_m(
    const signed char * __restrict__ cells,
    const float * __restrict__ scales,
    const float * __restrict__ q0,
    const float * __restrict__ q1,
    const float * __restrict__ q2,
    const float * __restrict__ q3,
    const float * __restrict__ q4,
    const float * __restrict__ q5,
    const float * __restrict__ q6,
    const float * __restrict__ q7,
    float * __restrict__ part,
    long long npos, long long cap, long long groups,
    long long windowed, long long nbatch) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = blockIdx.y;
  const int kvh = blockIdx.x;
  const int g4 = lane >> 2;      // fragment row group 0..7
  const int t4 = lane & 3;       // fragment column pair 0..3

  // the widest batch position bounds the group; rows mask their own earlier ends
  const long long end_max = npos + 7;
  const long long lo = (windowed != 0 && end_max > cap) ? (end_max - cap) : 0;
  const long long span = end_max - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > end_max) end = end_max;

  // warp = batch position; its tile rows are qh = kvh*16 + (tile row)
  const int pb = warp;
  const long long my_end = npos + pb;

  // dynamic shared: [0, 32768) f16 Q high, [32768, 65536) f16 Q low,
  // [65536, 69632) the int8 tile (16 x 256), then the scale slabs
  extern __shared__ char dynsm[];
  unsigned short * sq16h = (unsigned short *) (dynsm);              // 128 x 128 fp16
  unsigned short * sq16l = (unsigned short *) (dynsm + 32768);      // 128 x 128 fp16
  signed char * ktile = (signed char *) (dynsm + 65536);            // 16 x 256 int8
  float * ksf = (float *) (dynsm + 69632);                          // 16
  float * vsf = (float *) (dynsm + 69696);                          // 16

  // ---- stage Q: 128 rows (8 positions x 16 heads of this kv head), split f16 ----
  if (tid < 128) {
    const int r_pb = tid >> 4;
    const int r_qh = tid & 15;
    const float * src = (r_pb == 0) ? q0 : (r_pb == 1) ? q1 : (r_pb == 2) ? q2 : (r_pb == 3) ? q3
                      : (r_pb == 4) ? q4 : (r_pb == 5) ? q5 : (r_pb == 6) ? q6 : q7;
    const float * row = src + (long long) (kvh * 16 + r_qh) * 128;
    unsigned * dsth = (unsigned *) (sq16h + (size_t) tid * 128);
    unsigned * dstl = (unsigned *) (sq16l + (size_t) tid * 128);
    for (int d = 0; d < 64; ++d) {
      const float v0 = row[d * 2];
      const float v1 = row[d * 2 + 1];
      unsigned short h0, h1, l0, l1;
      float f0, f1;
      asm("cvt.rn.f16.f32 %0, %2;\n"
          "cvt.f32.f16 %1, %0;"
          : "=h"(h0), "=f"(f0) : "f"(v0));
      asm("cvt.rn.f16.f32 %0, %2;\n"
          "cvt.f32.f16 %1, %0;"
          : "=h"(h1), "=f"(f1) : "f"(v1));
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l0) : "f"(v0 - f0));
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l1) : "f"(v1 - f1));
      dsth[d] = ((unsigned) h0) | (((unsigned) h1) << 16);
      dstl[d] = ((unsigned) l0) | (((unsigned) l1) << 16);
    }
  }
  __syncthreads();

  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f, l1 = 0.0f;
  float dreg[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;

  const unsigned * qrowh = (const unsigned *) (sq16h + (size_t) (pb * 16) * 128);
  const unsigned * qrowl = (const unsigned *) (sq16l + (size_t) (pb * 16) * 128);

  for (long long p0 = begin; p0 < end; p0 += 16) {
    // ---- stage the tile: 16 positions x 256 bytes (this kv head), one uint4 x2 -----
    {
      const int ppos = tid >> 4;
      const int sub = tid & 15;
      long long p = p0 + ppos;
      if (p >= end) p = begin;
      const long long slot = (windowed != 0) ? (p % cap) : p;
      // each kv head's K and V are 128 B a position: threads 0..7 stage K, 8..15 stage V
      if (sub < 8) {
        *(uint4 *) (ktile + ppos * 256 + sub * 16) =
            *(const uint4 *) (cells + slot * 512 + kvh * 128 + sub * 16);
      } else {
        *(uint4 *) (ktile + ppos * 256 + 128 + (sub - 8) * 16) =
            *(const uint4 *) (cells + slot * 512 + 256 + kvh * 128 + (sub - 8) * 16);
      }
      if (sub == 0) {
        ksf[ppos] = scales[slot * 4 + kvh];
        vsf[ppos] = scales[slot * 4 + 2 + kvh];
      }
    }
    __syncthreads();

    const int live = (int) (end - p0 < 16 ? end - p0 : 16);
    const int my_live = (int) (my_end - p0 < 16 ? my_end - p0 : 16);
    if (my_live > 0) {
      // ---- QK^T: 8 k-chunks of 16 dims x 2 n-tiles of 8 positions -------------------
      float sf[2][4];
      sf[0][0] = 0.0f; sf[0][1] = 0.0f; sf[0][2] = 0.0f; sf[0][3] = 0.0f;
      sf[1][0] = 0.0f; sf[1][1] = 0.0f; sf[1][2] = 0.0f; sf[1][3] = 0.0f;
      #pragma unroll
      for (int kc = 0; kc < 8; ++kc) {
        const unsigned ah0 = qrowh[g4 * 64 + kc * 8 + t4];
        const unsigned ah1 = qrowh[(g4 + 8) * 64 + kc * 8 + t4];
        const unsigned ah2 = qrowh[g4 * 64 + kc * 8 + 4 + t4];
        const unsigned ah3 = qrowh[(g4 + 8) * 64 + kc * 8 + 4 + t4];
        const unsigned al0 = qrowl[g4 * 64 + kc * 8 + t4];
        const unsigned al1 = qrowl[(g4 + 8) * 64 + kc * 8 + t4];
        const unsigned al2 = qrowl[g4 * 64 + kc * 8 + 4 + t4];
        const unsigned al3 = qrowl[(g4 + 8) * 64 + kc * 8 + 4 + t4];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
          const int npos8 = f * 8 + g4;
          const int koff = npos8 * 256 + kc * 16 + t4 * 2;
          signed char c0a = ktile[koff];
          signed char c0b = ktile[koff + 1];
          signed char c1a = ktile[koff + 8];
          signed char c1b = ktile[koff + 9];
          unsigned short h0a, h0b, h1a, h1b;
          asm("cvt.rn.f16.s32 %0, %2;\n"
              "cvt.rn.f16.s32 %1, %3;" : "=h"(h0a), "=h"(h0b) : "r"((int) c0a), "r"((int) c0b));
          asm("cvt.rn.f16.s32 %0, %2;\n"
              "cvt.rn.f16.s32 %1, %3;" : "=h"(h1a), "=h"(h1b) : "r"((int) c1a), "r"((int) c1b));
          const unsigned b0 = ((unsigned) h0a) | (((unsigned) h0b) << 16);
          const unsigned b1 = ((unsigned) h1a) | (((unsigned) h1b) << 16);
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(sf[f][0]), "+f"(sf[f][1]), "+f"(sf[f][2]), "+f"(sf[f][3])
                       : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(b0), "r"(b1));
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(sf[f][0]), "+f"(sf[f][1]), "+f"(sf[f][2]), "+f"(sf[f][3])
                       : "r"(al0), "r"(al1), "r"(al2), "r"(al3), "r"(b0), "r"(b1));
        }
      }

      // ---- scores, tile max, one rescale ---------------------------------------------
      float sc0[2][2], sc1[2][2];
      float mx0 = -1.0e30f, mx1 = -1.0e30f;
      #pragma unroll
      for (int f = 0; f < 2; ++f) {
        const int n0 = f * 8 + t4 * 2;
        const float k0 = ksf[n0];
        const float k1 = ksf[n0 + 1];
        sc0[f][0] = sf[f][0] * k0;
        sc0[f][1] = sf[f][1] * k1;
        sc1[f][0] = sf[f][2] * k0;
        sc1[f][1] = sf[f][3] * k1;
        mx0 = fmaxf(mx0, fmaxf(sc0[f][0], sc0[f][1]));
        mx1 = fmaxf(mx1, fmaxf(sc1[f][0], sc1[f][1]));
      }
      #pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
      }
      const float mn0 = fmaxf(m0, mx0);
      const float mn1 = fmaxf(m1, mx1);
      const float rc0 = __expf(m0 - mn0);
      const float rc1 = __expf(m1 - mn1);
      l0 *= rc0;
      l1 *= rc1;
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        dreg[nt * 4 + 0] *= rc0;
        dreg[nt * 4 + 1] *= rc0;
        dreg[nt * 4 + 2] *= rc1;
        dreg[nt * 4 + 3] *= rc1;
      }
      m0 = mn0;
      m1 = mn1;

      // ---- P: exp, denominator, value scale folded in, fp16 A-frags by regrouping ----
      float lsum0 = 0.0f, lsum1 = 0.0f;
      float p00[2], p01[2], p10[2], p11[2];
      #pragma unroll
      for (int f = 0; f < 2; ++f) {
        const int n0 = f * 8 + t4 * 2;
        const bool liv0 = (n0 < my_live) && (n0 < live);
        const bool liv1 = (n0 + 1 < my_live) && (n0 + 1 < live);
        const float e00 = liv0 ? __expf(sc0[f][0] - m0) : 0.0f;
        const float e01 = liv1 ? __expf(sc0[f][1] - m0) : 0.0f;
        const float e10 = liv0 ? __expf(sc1[f][0] - m1) : 0.0f;
        const float e11 = liv1 ? __expf(sc1[f][1] - m1) : 0.0f;
        lsum0 += e00 + e01;
        lsum1 += e10 + e11;
        const float vs0 = vsf[n0];
        const float vs1 = vsf[n0 + 1];
        p00[f] = e00 * vs0;
        p01[f] = e01 * vs1;
        p10[f] = e10 * vs0;
        p11[f] = e11 * vs1;
      }
      #pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);
      }
      l0 += lsum0;
      l1 += lsum1;

      // A of P.V, split like Q: P = Ph + Pl, both f16, two mma a fragment.
      // P spans [0, vs] so the high part is exact to 2^-11 and the residual
      // carries the rest; the P.V dot then matches the scalar path to ~1e-6,
      // below the int8 KV cell's quantization step, so a batched prefill no
      // longer crosses cell boundaries the serial path does not cross.
      unsigned pa0, pa1, pa2, pa3;
      unsigned pl0, pl1, pl2, pl3;
      {
        unsigned short h00, h01, h10, h11, l00, l01, l10, l11;
        unsigned short h00b, h01b, h10b, h11b, l00b, l01b, l10b, l11b;
        split_f16(p00[0], &h00, &l00);
        split_f16(p01[0], &h01, &l01);
        split_f16(p10[0], &h10, &l10);
        split_f16(p11[0], &h11, &l11);
        split_f16(p00[1], &h00b, &l00b);
        split_f16(p01[1], &h01b, &l01b);
        split_f16(p10[1], &h10b, &l10b);
        split_f16(p11[1], &h11b, &l11b);
        pa0 = ((unsigned) h00) | (((unsigned) h01) << 16);
        pa1 = ((unsigned) h10) | (((unsigned) h11) << 16);
        pa2 = ((unsigned) h00b) | (((unsigned) h01b) << 16);
        pa3 = ((unsigned) h10b) | (((unsigned) h11b) << 16);
        pl0 = ((unsigned) l00) | (((unsigned) l01) << 16);
        pl1 = ((unsigned) l10) | (((unsigned) l11) << 16);
        pl2 = ((unsigned) l00b) | (((unsigned) l01b) << 16);
        pl3 = ((unsigned) l10b) | (((unsigned) l11b) << 16);
      }

      // ---- P.V: k = the tile's 16 positions, n = 8 dims a fragment --------------------
      const int vbase = 128;
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int voff = nt * 8 + g4;
        signed char w0 = ktile[t4 * 2 * 256 + vbase + voff];
        signed char w1 = ktile[(t4 * 2 + 1) * 256 + vbase + voff];
        signed char w2 = ktile[(8 + t4 * 2) * 256 + vbase + voff];
        signed char w3 = ktile[(9 + t4 * 2) * 256 + vbase + voff];
        unsigned short f0, f1, g0, g1;
        asm("cvt.rn.f16.s32 %0, %2;\n"
            "cvt.rn.f16.s32 %1, %3;" : "=h"(f0), "=h"(f1) : "r"((int) w0), "r"((int) w1));
        asm("cvt.rn.f16.s32 %0, %2;\n"
            "cvt.rn.f16.s32 %1, %3;" : "=h"(g0), "=h"(g1) : "r"((int) w2), "r"((int) w3));
        const unsigned bb0 = ((unsigned) f0) | (((unsigned) f1) << 16);
        const unsigned bb1 = ((unsigned) g0) | (((unsigned) g1) << 16);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(dreg[nt * 4 + 0]), "+f"(dreg[nt * 4 + 1]),
                       "+f"(dreg[nt * 4 + 2]), "+f"(dreg[nt * 4 + 3])
                     : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(bb0), "r"(bb1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(dreg[nt * 4 + 0]), "+f"(dreg[nt * 4 + 1]),
                       "+f"(dreg[nt * 4 + 2]), "+f"(dreg[nt * 4 + 3])
                     : "r"(pl0), "r"(pl1), "r"(pl2), "r"(pl3), "r"(bb0), "r"(bb1));
      }
    }
    __syncthreads();
  }

  // ---- epilogue: write the raw partial; kv_attn_combine divides by l ----------------
  const int qh0 = kvh * 16 + g4;
  const int qh1 = kvh * 16 + g4 + 8;
  float * out0 = part + (((long long) pb * 32 + qh0) * groups + grp) * 130;
  float * out1 = part + (((long long) pb * 32 + qh1) * groups + grp) * 130;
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
