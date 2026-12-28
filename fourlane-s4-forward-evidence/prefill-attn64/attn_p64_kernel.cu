// kv_attn_p64: the 64-position int8 prompt attention kernel (P1b).
//
// The shipped full-span prefill attention serves 8 positions a call (8 warps,
// warp w = position w x the 16 heads of one kv head, 128 f16 rows of Q in
// shared).  At chunk 64 that is 8 calls a layer: 17 layers x 8 x 698 us = 94.9
// ms a chunk (STUDY 2026-12-28 05:55).  This kernel serves 64 positions in ONE
// call by letting blockIdx.x carry a 4-position query tile:
//
//   grid  = (2 kv heads x 16 query tiles, groups)   [blockIdx.x = kvh*16+tile]
//   block = 4 warps = 128 threads; warp w = position (tile*4 + w), rows 16w..16w+15
//   Q in shared = 64 rows x 128 dims x 2 halves x 2 B = 32,768 B (half the
//     shipped 65,536 B), DEPTH 4 ring of 16-cell tiles 4,224 B -> 49,664 B ->
//     2 blocks/SM on sm_120's 100 KB cap, 8 warps/SM (the shipped kernel is 8
//     warps a block x 1 block/SM = 8 warps/SM too: same warps, 16x the grid).
//
// Arithmetic is the shipped kv_attn_mp_body<DEPTH>'s own, in its order: split-f16
// Q, 8 k-chunks of 16 dims, two n-tiles of 8 cells, cell-scale multiply, online
// softmax with __expf and quad shuffles, split-f16 P.V, raw partials in the
// shipped [position][head][group][130] layout, folded by kv_attn_combine with
// nbatch=64.  The 8.72 snapshot resolution and the wrapped-window masks
// (my_lo/my_live) follow the shipped body with pb -> tile*4+warp and 8 -> 63
// for the widest position, so parity against 8 calls of the shipped kernel is
// bit-identical (the same per-position group is a different grp index, see
// the gate: it compares via the folded outputs, not the partials).
//
// The kernel is standalone for NVRTC; the shim embeds this same file.

#define P64_STAGE 4224
#define P64_QH 16384
#define P64_QL 16384

__device__ __forceinline__ void p64v_split_f16(float v, unsigned short * hi, unsigned short * lo) {
  unsigned short h;
  float f;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  *hi = h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(*lo) : "f"(v - f));
}

template <int DEPTH>
__device__ __forceinline__ void kv_attn_p64_body(
    const signed char * __restrict__ cells,
    const float * __restrict__ scales,
    const float * __restrict__ q,       // [64 positions][32 heads][128] f32
    float * __restrict__ part,          // [64][32][groups][130] f32
    long long npos, long long cap, long long groups,
    long long windowed, long long nbatch,
    const signed char * __restrict__ snap_cells,
    const float * __restrict__ snap_scales,
    long long npositions) {             // 64: the chunk's query rows
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = blockIdx.y;
  const int kvh = blockIdx.x >> 4;          // 0 / 1
  const int tile = blockIdx.x & 15;         // 4-position query tile 0..15
  const int g4 = lane >> 2;
  const int t4 = lane & 3;
  const int ntiles_pos = npositions >> 2;   // 16 tiles of 4 positions

  // group bounds over the widest position of the 64-position batch; rows mask
  // their own ends exactly as the shipped body does for 8
  const long long end_max = npos + (npositions - 1);
  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;
  const long long span = end_max - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > end_max) end = end_max;

  // warp = one position of the tile; its 16 heads are this kv head's
  const int pb = tile * 4 + warp;
  const long long my_end = npos + pb;
  const long long my_lo = (windowed != 0 && my_end > cap) ? (my_end - cap) : 0;
  // No early return: every warp must reach the block-wide __syncthreads() calls below.  A
  // launch always has npositions a multiple of 4 (16 tiles), so pb < npositions iff tile < 16.

  extern __shared__ char dynsm[];
  unsigned short * sq16h = (unsigned short *) (dynsm);
  unsigned short * sq16l = (unsigned short *) (dynsm + P64_QH);
  char * mring = dynsm + P64_QH + P64_QL;

  // ---- stage Q: 64 rows (4 positions x 16 heads of this kv head), split f16 ----
  if (tid < 64) {
    const int r_pb = tid >> 4;
    const int r_qh = tid & 15;
    const long long qpos = (long long) tile * 4 + r_pb;
    const float * row = q + ((long long) qpos * 32 + (kvh * 16 + r_qh)) * 128;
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

  const unsigned * qrowh = (const unsigned *) (sq16h + (size_t) (warp * 16) * 128);
  const unsigned * qrowl = (const unsigned *) (sq16l + (size_t) (warp * 16) * 128);

  const long long ntiles = (end > begin) ? ((end - begin + 15) >> 4) : 0;
#define P64_ISSUE(tile_i_, st_) do { \
    const long long p0i = begin + ((long long) (tile_i_)) * 16; \
    const int pposi = tid >> 4; \
    const int subi = tid & 15; \
    long long pi = p0i + pposi; \
    if (pi >= end) pi = begin; \
    const long long sloti = (windowed != 0) ? (pi % cap) : pi; \
    const signed char * cptri = cells + sloti * 512; \
    const float * sptri = scales + sloti * 4; \
    if (snap_cells != 0 && windowed != 0 && pi < npos - 1) { \
      const long long ki = (sloti - ((npos - 1) % cap) + cap) % cap; \
      if (ki < nbatch) { \
        cptri = snap_cells + ki * 512; \
        sptri = snap_scales + ki * 4; \
      } \
    } \
    char * ktd = mring + (st_) * P64_STAGE; \
    float * ksfs = (float *) (ktd + 4096); \
    float * vsfs = (float *) (ktd + 4096 + 64); \
    if (subi < 8) { \
      unsigned dsta = (unsigned) __cvta_generic_to_shared(ktd + pposi * 256 + subi * 16); \
      const void * srca = (const void *) (cptri + kvh * 128 + subi * 16); \
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dsta), "l"(srca) : "memory"); \
    } else { \
      unsigned dsta = (unsigned) __cvta_generic_to_shared(ktd + pposi * 256 + 128 + (subi - 8) * 16); \
      const void * srca = (const void *) (cptri + 256 + kvh * 128 + (subi - 8) * 16); \
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dsta), "l"(srca) : "memory"); \
    } \
    if (subi == 0) { \
      unsigned dsk = (unsigned) __cvta_generic_to_shared(ksfs + pposi); \
      unsigned dsv = (unsigned) __cvta_generic_to_shared(vsfs + pposi); \
      const void * skp = (const void *) (sptri + kvh); \
      const void * svp = (const void *) (sptri + 2 + kvh); \
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dsk), "l"(skp) : "memory"); \
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dsv), "l"(svp) : "memory"); \
    } \
    asm volatile("cp.async.commit_group;"); \
  } while (0)

  for (int di = 0; di < DEPTH; ++di) {
    if (di < ntiles) { P64_ISSUE(di, di); }
    asm volatile("cp.async.commit_group;");
  }

  for (long long ti = 0; ti < ntiles; ++ti) {
    const long long p0 = begin + ti * 16;
    const int st = (int) (ti % DEPTH);
    if (ti + DEPTH < ntiles) {
      asm volatile("cp.async.wait_group %0;" :: "n"(DEPTH - 1) : "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    signed char * ktile = (signed char *) (mring + st * P64_STAGE);
    float * ksf = (float *) (mring + st * P64_STAGE + 4096);
    float * vsf = (float *) (mring + st * P64_STAGE + 4096 + 64);

    const int live = (int) (end - p0 < 16 ? end - p0 : 16);
    const int my_live = (int) (my_end - p0 < 16 ? my_end - p0 : 16);
    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);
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
        const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);
        const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);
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
      unsigned pa0, pa1, pa2, pa3;
      unsigned pl0, pl1, pl2, pl3;
      {
        unsigned short h00, h01, h10, h11, l00, l01, l10, l11;
        unsigned short h00b, h01b, h10b, h11b, l00b, l01b, l10b, l11b;
        p64v_split_f16(p00[0], &h00, &l00);
        p64v_split_f16(p01[0], &h01, &l01);
        p64v_split_f16(p10[0], &h10, &l10);
        p64v_split_f16(p11[0], &h11, &l11);
        p64v_split_f16(p00[1], &h00b, &l00b);
        p64v_split_f16(p01[1], &h01b, &l01b);
        p64v_split_f16(p10[1], &h10b, &l10b);
        p64v_split_f16(p11[1], &h11b, &l11b);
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
    if (ti + DEPTH < ntiles) { P64_ISSUE(ti + DEPTH, st); }
    asm volatile("cp.async.commit_group;");
  }
  #undef P64_ISSUE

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

extern "C" __global__ __launch_bounds__(128) void kv_attn_partial_p64(
    const signed char * __restrict__ cells,
    const float * __restrict__ scales,
    const float * __restrict__ q,
    float * __restrict__ part,
    long long npos, long long cap, long long groups,
    long long windowed, long long nbatch,
    const signed char * __restrict__ snap_cells,
    const float * __restrict__ snap_scales) {
  kv_attn_p64_body<4>(cells, scales, q, part, npos, cap, groups, windowed, nbatch,
                      snap_cells, snap_scales, 64);
}

// Folds the group partials of ONE (position, head) for a contiguous [positions][32]
// [groups][130] table into out[positions][32][128].  Same arithmetic and order as
// the shipped kv_attn_combine (one block a head, 128 threads = one dim a thread).
extern "C" __global__ void kv_attn_combine_p64(const float * __restrict__ part,
                                               float * __restrict__ out,
                                               long long groups, long long npos) {
  const int b = blockIdx.x >> 5;
  const int h = blockIdx.x & 31;
  if (b >= npos) return;
  const int d = threadIdx.x;
  float m = -1.0e30f;
  float l = 0.0f;
  float a = 0.0f;
  for (long long g = 0; g < groups; ++g) {
    const float * pg = part + (((long long) b * 32 + h) * groups + g) * 130;
    const float mg = pg[0];
    const float lg = pg[1];
    if (lg <= 0.0f) continue;
    const float mn = fmaxf(m, mg);
    const float c1 = __expf(m - mn);
    const float c2 = __expf(mg - mn);
    l = l * c1 + lg * c2;
    a = a * c1 + pg[2 + d] * c2;
    m = mn;
  }
  out[((long long) b * 32 + h) * 128 + d] = (l == 0.0f) ? 0.0f : (a / l);
}
