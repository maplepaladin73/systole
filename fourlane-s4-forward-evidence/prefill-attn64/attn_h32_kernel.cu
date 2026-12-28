// P1b 32-cell prefill attention kernel (H32, v3: Q fragments in registers + fast exp + rescale skip).
//
// Block: 128 threads (4 warps) = 4 query positions x 16 heads of one kv head; warp w owns
// position tile*4 + w; cells stream in tiles of 32.  Q stays the shipped split f16 hi/lo pair
// but is held in registers (64 u32 a lane: qh[8][4] + ql[8][4] for 8 k-chunks x 4 A-fragment
// regs), loaded once at kernel start, so there is no Q shared memory and no Q LDS in the loop.
// K/V int8 codes are dequantised block-cooperatively once a tile into shared f16 (k16 row-major
// [32 cells][68 u32 words], v16t transposed [128 dims][34 halves]); the codes are unscaled int8 ->
// f16 (exact in f16), the per-cell K scale is applied to the score and the V scale folded into
// P, exactly like the shipped kv_attn_mp_body, so the mma arithmetic is the shipped one.
//
// v3 (this revision): (1) exact-equality rescale skip -- when the tile max does not raise a
//   row's anchor the correction scale is exactly 1, so skip the exp and the 64 dreg rescales
//   (FlashInfer's no_correction path); (2) ex2.approx.ftz via a single MUFU.EX2 for the P
//   and rescale exponentials (base-e * LOG2E, basalt's exp2 path); (3) the shared k16/v16t
//   rows are padded (68 u32 words / 34 halves) so the 8-lane mma B-fragment loads hit distinct
//   banks (v2's stride 132h/32h gave 4-way conflicts); (4) dead my_end warning gone.
//
// Shared: k16 32*68*4 = 8,704 B | v16t 128*34*2 = 8,704 B | ksf 128 | vsf 128 -> 17,664 B.
// (8.88 fix: v3 wrongly set the u32-word row stride to 18, a 16-dim row; a 128-dim cell row is
//  64 u32 words, so v3's staging wrote/read up to 64 words into an 18-word row -- out of bounds
//  into the next cells and into v16t. 68 = 64 + 4 pad is the conflict-free 8-lane stride, still
//  3 blocks/SM: 3 x 17,664 = 52,992 B < 100 KB, 128 x 168 regs.)
// __launch_bounds__(128, 3): 3 blocks/SM = 12 warps/SM (128 threads x 168 regs = 64,512 of
// 65,536).  v2 was 16,896 B (k16 padded rows) and 168 regs.
//
// Standalone for NVRTC (raw PTX only); the shim embeds this same file.

#define H32_SK 68    // u32 words a k row: 64 (128 dims) + 4 pad -> bank step 4 (8-lane B load distinct)
#define H32_SV 34    // halves a v dim row: 32 + 2 pad -> bank step 17 words
#define H32_SMEM 17664

// v3: base-e -> ex2 (single MUFU.EX2 instruction, ftz); LOG2E constant folded by ptxas.
#define H32_LOG2E 1.4426950408889634f
__device__ __forceinline__ float h32_exp(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * H32_LOG2E));
  return r;
}

__device__ __forceinline__ float h32_wmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}

__device__ __forceinline__ float h32_wsum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}

__device__ __forceinline__ void h32_split_f16(float v, unsigned short * hi, unsigned short * lo) {
  unsigned short h;
  float f;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  *hi = h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(*lo) : "f"(v - f));
}

__device__ __forceinline__ void h32_pack2(float a, float b, unsigned * hi, unsigned * lo) {
  unsigned short ha, hb, la, lb;
  float fa, fb;
  asm("cvt.rn.f16.f32 %0, %2;\n"
      "cvt.f32.f16 %1, %0;" : "=h"(ha), "=f"(fa) : "f"(a));
  asm("cvt.rn.f16.f32 %0, %2;\n"
      "cvt.f32.f16 %1, %0;" : "=h"(hb), "=f"(fb) : "f"(b));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(la) : "f"(a - fa));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lb) : "f"(b - fb));
  *hi = ((unsigned) ha) | (((unsigned) hb) << 16);
  *lo = ((unsigned) la) | (((unsigned) lb) << 16);
}

__device__ __forceinline__ unsigned short h32_i2h(int v) {
  unsigned short h;
  asm("cvt.rn.f16.s32 %0, %1;" : "=h"(h) : "r"(v));
  return h;
}

// one 16 int8 chunk -> 8 packed f16 pairs (d0,d1), (d2,d3), ...
__device__ __forceinline__ void h32_pack16(const uint4 q, unsigned w[8]) {
  const unsigned u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int ww = (int) u[k];
    const unsigned short h0 = h32_i2h((ww << 24) >> 24);
    const unsigned short h1 = h32_i2h((ww << 16) >> 24);
    const unsigned short h2 = h32_i2h((ww << 8) >> 24);
    const unsigned short h3 = h32_i2h(ww >> 24);
    w[k * 2] = ((unsigned) h0) | (((unsigned) h1) << 16);
    w[k * 2 + 1] = ((unsigned) h2) | (((unsigned) h3) << 16);
  }
}

// byte b of a 16-byte code chunk, sign extended
__device__ __forceinline__ int h32_byte(const uint4 q, int b) {
  const unsigned w = (b < 4) ? q.x : ((b < 8) ? q.y : ((b < 12) ? q.z : q.w));
  return ((int) w << (24 - 8 * (b & 3))) >> 24;
}

extern "C" __global__ __launch_bounds__(128, 3) void kv_attn_partial_h32(
    const signed char * __restrict__ cells,
    const float * __restrict__ scales,
    const float * __restrict__ q,
    float * __restrict__ part,
    long long npos, long long cap, long long groups,
    long long windowed, long long nbatch,
    const signed char * __restrict__ snap_cells,
    const float * __restrict__ snap_scales) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = blockIdx.y;
  const int kvh = blockIdx.x >> 4;          // 0 / 1
  const int tile = blockIdx.x & 15;         // 4-position query tile 0..15
  const int g4 = lane >> 2;
  const int t4 = lane & 3;

  const long long end_max = npos + 63;
  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;
  const long long span = end_max - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > end_max) end = end_max;

  const int pb = tile * 4 + warp;
  const long long my_end = npos + pb;
  const long long my_lo = (windowed != 0 && my_end > cap) ? (my_end - cap) : 0;

  extern __shared__ char dynsm[];
  unsigned * k16 = (unsigned *) (dynsm);                       // 32 cells x 68 words (64 code words + 4 pad)
  unsigned short * v16t = (unsigned short *) (dynsm + 32 * H32_SK * 4);   // 128 dims x 34 halves (32 + 2 pad)
  float * ksf = (float *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2);
  float * vsf = ksf + 32;

  // ---- Q A-fragments into registers: lane (g4, t4) holds the m16n8k16 A layout of rows g4 and
  // g4+8 over all 8 k-chunks, hi and lo (same split as the shipped Q staging) ----
  unsigned qh[8][4];
  unsigned ql[8][4];
  {
    const int qpos = tile * 4 + warp;
    const float * row0 = q + ((long long) qpos * 32 + (kvh * 16 + g4)) * 128;
    const float * row1 = row0 + 8 * 128;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const int k0 = kc * 16 + t4 * 2;
      h32_pack2(row0[k0], row0[k0 + 1], &qh[kc][0], &ql[kc][0]);
      h32_pack2(row1[k0], row1[k0 + 1], &qh[kc][1], &ql[kc][1]);
      h32_pack2(row0[k0 + 8], row0[k0 + 9], &qh[kc][2], &ql[kc][2]);
      h32_pack2(row1[k0 + 8], row1[k0 + 9], &qh[kc][3], &ql[kc][3]);
    }
  }

  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f, l1 = 0.0f;
  float dreg[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;

  // dequant: thread -> (cell pair c0 = 2*(tid>>3), dim block d0 = 16*(tid&7))
  const int c0 = (tid >> 3) * 2;
  const int dblk = tid & 7;
  const int d0 = dblk * 16;

  const long long ntiles = (end > begin) ? ((end - begin + 31) >> 5) : 0;
  for (long long ti = 0; ti < ntiles; ++ti) {
    const long long p0 = begin + ti * 32;
    __syncthreads();

    // ---- cooperative staging of the tile's 32 cells: codes -> k16 / v16t, scales -> ksf / vsf ----
    {
      long long pi0 = p0 + c0;
      if (pi0 >= end) pi0 = begin;
      long long pi1 = pi0 + 1;
      if (pi1 >= end) pi1 = begin;
      const long long slot0 = (windowed != 0) ? (pi0 % cap) : pi0;
      const long long slot1 = (windowed != 0) ? (pi1 % cap) : pi1;
      const signed char * cp0 = cells + slot0 * 512;
      const signed char * cp1 = cells + slot1 * 512;
      const float * sp0 = scales + slot0 * 4;
      const float * sp1 = scales + slot1 * 4;
      if (snap_cells != 0 && windowed != 0 && pi0 < npos - 1) {
        const long long k0 = (slot0 - ((npos - 1) % cap) + cap) % cap;
        if (k0 < nbatch) {
          cp0 = snap_cells + k0 * 512;
          sp0 = snap_scales + k0 * 4;
        }
      }
      if (snap_cells != 0 && windowed != 0 && pi1 < npos - 1) {
        const long long k1 = (slot1 - ((npos - 1) % cap) + cap) % cap;
        if (k1 < nbatch) {
          cp1 = snap_cells + k1 * 512;
          sp1 = snap_scales + k1 * 4;
        }
      }
      if (dblk == 0) {
        ksf[c0] = sp0[kvh];
        ksf[c0 + 1] = sp1[kvh];
        vsf[c0] = sp0[2 + kvh];
        vsf[c0 + 1] = sp1[2 + kvh];
      }
      {
        const uint4 ku0 = *(const uint4 *) (cp0 + kvh * 128 + d0);
        const uint4 ku1 = *(const uint4 *) (cp1 + kvh * 128 + d0);
        unsigned wk[8];
        h32_pack16(ku0, wk);
        unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);
        for (int q = 0; q < 8; ++q) kd0[q] = wk[q];
        h32_pack16(ku1, wk);
        unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);
        for (int q = 0; q < 8; ++q) kd1[q] = wk[q];
      }
      {
        const uint4 kv0 = *(const uint4 *) (cp0 + 256 + kvh * 128 + d0);
        const uint4 kv1 = *(const uint4 *) (cp1 + 256 + kvh * 128 + d0);
#pragma unroll
        for (int di = 0; di < 16; ++di) {
          const unsigned a = h32_i2h(h32_byte(kv0, di));
          const unsigned b = h32_i2h(h32_byte(kv1, di));
          unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);
          *dst = a | (b << 16);
        }
      }
    }
    __syncthreads();

    const int live = (int) (end - p0 < 32 ? end - p0 : 32);
    const int my_live = (int) (my_end - p0 < 32 ? my_end - p0 : 32);
    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);
    if (my_live > 0) {
      // ---- QK^T: 8 k-chunks of 16 dims x 4 n-tiles of 8 cells, hi and lo ----
      float sf[4][4];
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        sf[f][0] = 0.0f; sf[f][1] = 0.0f; sf[f][2] = 0.0f; sf[f][3] = 0.0f;
      }
#pragma unroll
      for (int kc = 0; kc < 8; ++kc) {
        const unsigned ah0 = qh[kc][0];
        const unsigned ah1 = qh[kc][1];
        const unsigned ah2 = qh[kc][2];
        const unsigned ah3 = qh[kc][3];
        const unsigned al0 = ql[kc][0];
        const unsigned al1 = ql[kc][1];
        const unsigned al2 = ql[kc][2];
        const unsigned al3 = ql[kc][3];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const int ncell = f * 8 + g4;
          const unsigned * krow = k16 + (size_t) ncell * H32_SK;
          const unsigned b0 = krow[kc * 8 + t4];
          const unsigned b1 = krow[kc * 8 + t4 + 4];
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

      // ---- scores (K scale applied to the score), tile max, one rescale ----
      // Mask non-live cells to -1e30 BEFORE the max, as the shipped kv_attn_partial does
      // (mine[pi] = pi < np ? dot*scale : -1.0e30f): a dead cell (a future chunk position, a
      // slot past `end` wrapped to `begin`, or a window `lo` cell) must never win the running
      // max, or every live P = exp(s_live - m_dead) * vs underflows in the f16 P fragment and
      // the row's output collapses to a/l ~ 0. The same predicate the P stage applies below.
      float mx0 = -1.0e30f, mx1 = -1.0e30f;
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const int n0 = f * 8 + t4 * 2;
        const bool lv0 = (n0     >= my_lo_off) && (n0     < my_live) && (n0     < live);
        const bool lv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);
        const float k0 = ksf[n0];
        const float k1 = ksf[n0 + 1];
        sf[f][0] = lv0 ? sf[f][0] * k0 : -1.0e30f;
        sf[f][1] = lv1 ? sf[f][1] * k1 : -1.0e30f;
        sf[f][2] = lv0 ? sf[f][2] * k0 : -1.0e30f;
        sf[f][3] = lv1 ? sf[f][3] * k1 : -1.0e30f;
        mx0 = fmaxf(mx0, fmaxf(sf[f][0], sf[f][1]));
        mx1 = fmaxf(mx1, fmaxf(sf[f][2], sf[f][3]));
      }
      mx0 = h32_wmax(mx0);
      mx1 = h32_wmax(mx1);
      const float mn0 = fmaxf(m0, mx0);
      const float mn1 = fmaxf(m1, mx1);
      // v3: exact-equality skip (FlashInfer no_correction path).  When the tile max raises
      // neither row's anchor the correction scale is exactly 1: skip both exps and all 64 dreg
      // rescales.  The combined predicate is false on almost every tile once the running max
      // has been set (the first few hundred cells), so the hot path pays one FSETP + BRA.
      if (mn0 != m0 || mn1 != m1) {
        const float rc0 = h32_exp(m0 - mn0);
        const float rc1 = h32_exp(m1 - mn1);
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
      }

      // ---- P (value scale folded in, split hi/lo) + PV, two 16-cell k-steps ----
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        unsigned pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
        unsigned pl0 = 0u, pl1 = 0u, pl2 = 0u, pl3 = 0u;
        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int fi = 0; fi < 2; ++fi) {
          const int f = 2 * j + fi;
          const int n0 = f * 8 + t4 * 2;
          const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);
          const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);
          const float e00 = liv0 ? h32_exp(sf[f][0] - m0) : 0.0f;
          const float e01 = liv1 ? h32_exp(sf[f][1] - m0) : 0.0f;
          const float e10 = liv0 ? h32_exp(sf[f][2] - m1) : 0.0f;
          const float e11 = liv1 ? h32_exp(sf[f][3] - m1) : 0.0f;
          lsum0 += e00 + e01;
          lsum1 += e10 + e11;
          const float vs0 = vsf[n0];
          const float vs1 = vsf[n0 + 1];
          const float p00 = e00 * vs0;
          const float p01 = e01 * vs1;
          const float p10 = e10 * vs0;
          const float p11 = e11 * vs1;
          unsigned ha, la, hb, lb;
          h32_pack2(p00, p01, &ha, &la);
          h32_pack2(p10, p11, &hb, &lb);
          if (fi == 0) {
            pa0 = ha;
            pa1 = hb;
            pl0 = la;
            pl1 = lb;
          } else {
            pa2 = ha;
            pa3 = hb;
            pl2 = la;
            pl3 = lb;
          }
        }
        l0 += h32_wsum(lsum0);
        l1 += h32_wsum(lsum1);
        const int vbase = j * 16;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          const int voff = nt * 8 + g4;
          const unsigned bb0 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + t4 * 2);
          const unsigned bb1 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + 8 + t4 * 2);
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
    }
  }

  // ---- epilogue: write the raw partial; kv_attn_combine_p64 divides by l ----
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
