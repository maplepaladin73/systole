// P3c 64-cell prefill attention kernel (H32L, R=8 query positions a block via a per-warp
// 2-position loop, 128 threads -- the H32 occupancy).
//
// H32 v5 (8.89) serves 4 query positions a block (128 thr, 168 regs, 3 blocks/SM = 12 warps/SM)
// and is at 77 % of the 1.79 TB/s floor for its own read volume (2.147 GB a call = 16x the
// 0.134 GB cache).  H64 (R=8, 256 thr, 196 regs -> 1 block/SM) measured 0.760x H32 (9.11):
// halving the volume cost 1/3 the warps.  H48 (R=6, 192 thr, 163 regs -> 2 blocks/SM) is
// 0.6875x the volume (9.12).
//
// H32L reaches R=8 at H32's occupancy WITHOUT more warps: the block stays 128 threads (4 warps)
// and each warp walks TWO positions over the same staged tile -- warp w owns positions
// tile*8 + w and tile*8 + w + 4 -- reusing the same qh/dreg/m0[bi],l0[bi] register state (the Q is
// loaded for position A, the tile loop runs, then Q is loaded for position B and the tile
// loop runs again: the tile is re-staged... see the loop below).  The read volume becomes
// grid (16, groups) = 1.074 GB a call, 0.5x H32, at 3 blocks/SM = 12 warps/SM.
//
// The arithmetic, staging, swizzle, mask and softmax are the H32 v5 text unchanged (the same
// expressions, the same order); only the geometry (grid, warp->position mapping) and the
// per-warp position loop are new.  The partial layout is the shipped one: pb = tile*8 + warp
// + 4*bi for bi in {0,1}, so kv_attn_combine_p64 folds it with no change.
//
// Shared layout is H32 v5's: 8,704 k16 + 8,704 v16t + 512 scales x2 + 8,192 raw = 26,368 B.
//
// Standalone for NVRTC (raw PTX only); the shim embeds this same file.

#define H32L_SK 68    // u32 words a k row: 64 + 4 pad -> bank step 4 mod 32, 8 g4 x 4 t4 distinct
#define H32L_SV 34    // halves a v dim row: 32 + 2 pad -> bank step 17 words
#define H32L_RAW 8192    // 32 cells x 256 B raw int8 (K | V), XOR-swizzled 16-byte pieces
#define H32L_SMEM 26112  // 32*68*4 (k16) + 128*34*2 (v16t) + 512 (scales x2) + 8192 (raw tile)

// v3: base-e -> ex2 (single MUFU.EX2 instruction, ftz); LOG2E constant folded by ptxas.
#define H32L_LOG2E 1.4426950408889634f
__device__ __forceinline__ float h32l_exp(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * H32L_LOG2E));
  return r;
}

__device__ __forceinline__ float h32l_wmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}

__device__ __forceinline__ float h32l_wsum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}

__device__ __forceinline__ unsigned h32l_pack2(float a, float b) {
  unsigned short ha, hb;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
  return ((unsigned) ha) | (((unsigned) hb) << 16);
}

__device__ __forceinline__ unsigned short h32l_i2h(int v) {
  unsigned short h;
  asm("cvt.rn.f16.s32 %0, %1;" : "=h"(h) : "r"(v));
  return h;
}

// one 16 int8 chunk -> 8 packed f16 pairs (d0,d1), (d2,d3), ...
__device__ __forceinline__ void h32l_pack16(const uint4 q, unsigned w[8]) {
  const unsigned u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int ww = (int) u[k];
    const unsigned short h0 = h32l_i2h((ww << 24) >> 24);
    const unsigned short h1 = h32l_i2h((ww << 16) >> 24);
    const unsigned short h2 = h32l_i2h((ww << 8) >> 24);
    const unsigned short h3 = h32l_i2h(ww >> 24);
    w[k * 2] = ((unsigned) h0) | (((unsigned) h1) << 16);
    w[k * 2 + 1] = ((unsigned) h2) | (((unsigned) h3) << 16);
  }
}

// cp.async 16 byte global -> shared (16-byte aligned source and destination)
__device__ __forceinline__ void h32l_cp16(void * dst, const void * src) {
  const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void h32l_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void h32l_cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// byte b of a 16-byte code chunk, sign extended
__device__ __forceinline__ int h32l_byte(const uint4 q, int b) {
  const unsigned w = (b < 4) ? q.x : ((b < 8) ? q.y : ((b < 12) ? q.z : q.w));
  return ((int) w << (24 - 8 * (b & 3))) >> 24;
}

extern "C" __global__ __launch_bounds__(128, 2) void kv_attn_partial_h32l(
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
  const int kvh = blockIdx.x >> 3;          // 0 / 1
  const int tile = blockIdx.x & 7;          // 8-position query tile 0..7
  const int g4 = lane >> 2;
  const int t4 = lane & 3;

  const long long end_max = npos + 63;
  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;
  const long long span = end_max - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > end_max) end = end_max;


  extern __shared__ char dynsm[];
  unsigned * k16 = (unsigned *) (dynsm);                       // 32 cells x 68 words (64 code words + 4 pad)
  unsigned short * v16t = (unsigned short *) (dynsm + 32 * H32L_SK * 4);   // 128 dims x 34 halves (32 + 2 pad)
  float * ksfb = (float *) (dynsm + 32 * H32L_SK * 4 + 128 * H32L_SV * 2);       // 2 slots x 32 k scales + 2 x 32 v scales
  signed char * rawt = (signed char *) (dynsm + 32 * H32L_SK * 4 + 128 * H32L_SV * 2 + 512);  // 32 x 256 B raw K|V

  // ---- per-warp 2-position state: bi = 0,1 -> position tile*8 + warp + 4*bi ----
  unsigned qh[2][8][4];
  float m0[2], m1[2], l0[2], l1[2];
  float dreg[2][64];
#pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    const int qpos = tile * 8 + warp + 4 * bi;
    const float * row0 = q + ((long long) qpos * 32 + (kvh * 16 + g4)) * 128;
    const float * row1 = row0 + 8 * 128;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const int k0 = kc * 16 + t4 * 2;
      qh[bi][kc][0] = h32l_pack2(row0[k0], row0[k0 + 1]);
      qh[bi][kc][1] = h32l_pack2(row1[k0], row1[k0 + 1]);
      qh[bi][kc][2] = h32l_pack2(row0[k0 + 8], row0[k0 + 9]);
      qh[bi][kc][3] = h32l_pack2(row1[k0 + 8], row1[k0 + 9]);
    }
    m0[bi] = -1.0e30f; m1[bi] = -1.0e30f; l0[bi] = 0.0f; l1[bi] = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; ++i) dreg[bi][i] = 0.0f;
  }

  // dequant: thread -> (cell pair c0 = 2*(tid>>3), dim block d0 = 16*(tid&7))
  const int c0 = (tid >> 3) * 2;
  const int dblk = tid & 7;
  const int d0 = dblk * 16;

  // ---- tile loader: 128 threads x 4 pieces of 16 B = 512 pieces = 32 cells x (8 K + 8 V) ----
  // piece p of a cell's 256-byte row: K pieces 0..7, V pieces 8..15; stored at
  // (kind << 3) | (chunk ^ (cell & 7)) -- pieces XOR-swizzled by the row, so both the copy
  // and the dequant piece reads are conflict-free.
  const long long snap_base = (windowed != 0) ? ((npos - 1) % cap) : 0;
  const int lr = tid >> 2;      // cell 0..31 (4 threads a cell)
  const int lq = tid & 3;       // piece slot 0..3 -> pieces lq, lq+4, lq+8, lq+12
  auto issue_tile = [&](long long ti, int sl) {
    const long long p0s = begin + ti * 32;
    long long pis = p0s + lr;
    if (pis >= end) pis = begin;
    const long long slots = (windowed != 0) ? (pis % cap) : pis;
    const signed char * cps = cells + slots * 512;
    const float * sps = scales + slots * 4;
    if (snap_cells != 0 && windowed != 0 && pis < npos - 1) {
      const long long ks = (slots - snap_base + cap) % cap;
      if (ks < nbatch) { cps = snap_cells + ks * 512; sps = snap_scales + ks * 4; }
    }
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      const int piece = lq + pi * 4;
      const int kind = piece >> 3;
      const int ch = piece & 7;
      const signed char * gsrc = cps + (kind ? (256 + kvh * 128) : (kvh * 128)) + ch * 16;
      const int dstp = (kind << 3) + (ch ^ (lr & 7));
      h32l_cp16(rawt + lr * 256 + dstp * 16, gsrc);
    }
    if (lq == 0) {
      ksfb[sl * 64 + lr] = sps[kvh];
      ksfb[sl * 64 + 32 + lr] = sps[2 + kvh];
    }
    h32l_cp_commit();
  };

  const long long ntiles = (end > begin) ? ((end - begin + 31) >> 5) : 0;
  if (ntiles > 0) issue_tile(0, 0);
  #pragma unroll 1
  for (long long ti = 0; ti < ntiles; ++ti) {
    const long long p0 = begin + ti * 32;
    const int cur = (int) (ti & 1);
    const float * ksf = ksfb + cur * 64;
    const float * vsf = ksf + 32;
    h32l_cp_wait0();
    __syncthreads();   // raw tile ti + scales in; every warp done with tile ti-1
    // dequant raw -> padded k16 / v16t (same f16 values, same padded strides as v4):
    // thread (c0, dblk) owns cells c0, c0+1 and dims d0..d0+15.  The K piece ch = dblk lands
    // at k16[c][d0/2 .. d0/2+7] (16 codes = 8 u32 f16-pair words), the V piece 8+ch enters
    // v16t[d0..d0+15][c].
    {
      const int ch = d0 >> 4;
      const int krow0 = ch ^ (c0 & 7);
      const int krow1 = ch ^ ((c0 + 1) & 7);
      const signed char * rk = rawt + c0 * 256;
      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);
      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);
      unsigned wk[8];
      h32l_pack16(ku0, wk);
      unsigned * kd0 = k16 + (size_t) c0 * H32L_SK + (d0 >> 1);
      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];
      h32l_pack16(ku1, wk);
      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32L_SK + (d0 >> 1);
      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];
      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */
      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);
      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);
#pragma unroll
      for (int di = 0; di < 16; ++di) {
        const unsigned a = h32l_i2h(h32l_byte(kv0, di));
        const unsigned b = h32l_i2h(h32l_byte(kv1, di));
        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32L_SV + c0);
        *dst = a | (b << 16);
      }
    }
    __syncthreads();   // k16 / v16t ready
    if (ti + 1 < ntiles) issue_tile(ti + 1, cur ^ 1);   // in flight during this tile's mma body

    const int live = (int) (end - p0 < 32 ? end - p0 : 32);
#pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
    const long long my_e = npos + (long long) (tile * 8 + warp + 4 * bi);
    const long long my_l = (windowed != 0 && my_e > cap) ? (my_e - cap) : 0;
    const int my_live = (int) (my_e - p0 < 32 ? my_e - p0 : 32);
    const int my_lo_off = (int) (p0 < my_l ? my_l - p0 : 0);
    if (my_live > 0) {
      // ---- QK^T: 8 k-chunks of 16 dims x 4 n-tiles of 8 cells, hi and lo ----
      float sf[4][4];
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        sf[f][0] = 0.0f; sf[f][1] = 0.0f; sf[f][2] = 0.0f; sf[f][3] = 0.0f;
      }
#pragma unroll
      for (int kc = 0; kc < 8; ++kc) {
        const unsigned ah0 = qh[bi][kc][0];
        const unsigned ah1 = qh[bi][kc][1];
        const unsigned ah2 = qh[bi][kc][2];
        const unsigned ah3 = qh[bi][kc][3];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const int ncell = f * 8 + g4;
          const unsigned * krow = k16 + (size_t) ncell * H32L_SK;
          const unsigned b0 = krow[kc * 8 + t4];
          const unsigned b1 = krow[kc * 8 + t4 + 4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(sf[f][0]), "+f"(sf[f][1]), "+f"(sf[f][2]), "+f"(sf[f][3])
                       : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(b0), "r"(b1));
        }
      }

      // ---- scores (K scale applied to the score), tile max, one rescale ----
      // Mask non-live cells to -1e30 BEFORE the max, as the shipped kv_attn_partial does
      // (mine[pi] = pi < np ? dot*scale : -1.0e30f): a dead cell (a future chunk position, a
      // slot past `end` wrapped to `begin`, or a window `lo` cell) must never win the running
      // max, or every live P = exp(s_live - m_dead) * vs underflows in the f16 P fragment and
      // the row's output collapses to a/l ~ 0. The same predicate the P stage applies below.
      // (8.90 parity fix carried into v5; the v4 kernel merged as 8.87 lacked it and its
      // live-cache gate passed only because the random KV pattern never lets a dead cell win.)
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
      mx0 = h32l_wmax(mx0);
      mx1 = h32l_wmax(mx1);
      const float mn0 = fmaxf(m0[bi], mx0);
      const float mn1 = fmaxf(m1[bi], mx1);
      // v3: exact-equality skip (FlashInfer no_correction path).  When the tile max raises
      // neither row's anchor the correction scale is exactly 1: skip both exps and all 64 dreg
      // rescales.  The combined predicate is false on almost every tile once the running max
      // has been set (the first few hundred cells), so the hot path pays one FSETP + BRA.
      if (mn0 != m0[bi] || mn1 != m1[bi]) {
        const float rc0 = h32l_exp(m0[bi] - mn0);
        const float rc1 = h32l_exp(m1[bi] - mn1);
        l0[bi] *= rc0;
        l1[bi] *= rc1;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          dreg[bi][nt * 4 + 0] *= rc0;
          dreg[bi][nt * 4 + 1] *= rc0;
          dreg[bi][nt * 4 + 2] *= rc1;
          dreg[bi][nt * 4 + 3] *= rc1;
        }
        m0[bi] = mn0;
        m1[bi] = mn1;
      }

      // ---- P (value scale folded in, single f16) + PV, two 16-cell k-steps ----
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        unsigned pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int fi = 0; fi < 2; ++fi) {
          const int f = 2 * j + fi;
          const int n0 = f * 8 + t4 * 2;
          const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);
          const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);
          const float e00 = liv0 ? h32l_exp(sf[f][0] - m0[bi]) : 0.0f;
          const float e01 = liv1 ? h32l_exp(sf[f][1] - m0[bi]) : 0.0f;
          const float e10 = liv0 ? h32l_exp(sf[f][2] - m1[bi]) : 0.0f;
          const float e11 = liv1 ? h32l_exp(sf[f][3] - m1[bi]) : 0.0f;
          lsum0 += e00 + e01;
          lsum1 += e10 + e11;
          const float vs0 = vsf[n0];
          const float vs1 = vsf[n0 + 1];
          const float p00 = e00 * vs0;
          const float p01 = e01 * vs1;
          const float p10 = e10 * vs0;
          const float p11 = e11 * vs1;
          const unsigned ha = h32l_pack2(p00, p01);
          const unsigned hb = h32l_pack2(p10, p11);
          if (fi == 0) {
            pa0 = ha;
            pa1 = hb;
          } else {
            pa2 = ha;
            pa3 = hb;
          }
        }
        l0[bi] += h32l_wsum(lsum0);
        l1[bi] += h32l_wsum(lsum1);
        const int vbase = j * 16;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          const int voff = nt * 8 + g4;
          const unsigned bb0 = *(const unsigned *) (v16t + (size_t) voff * H32L_SV + vbase + t4 * 2);
          const unsigned bb1 = *(const unsigned *) (v16t + (size_t) voff * H32L_SV + vbase + 8 + t4 * 2);
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(dreg[bi][nt * 4 + 0]), "+f"(dreg[bi][nt * 4 + 1]),
                         "+f"(dreg[bi][nt * 4 + 2]), "+f"(dreg[bi][nt * 4 + 3])
                       : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(bb0), "r"(bb1));
        }
      }
    }
    }  // bi
  }  // ti

  // ---- epilogue: write the raw partial; kv_attn_combine_p64 divides by l ----
  const int qh0 = kvh * 16 + g4;
  const int qh1 = kvh * 16 + g4 + 8;
#pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    const int pbe = tile * 8 + warp + 4 * bi;
    float * out0 = part + (((long long) pbe * 32 + qh0) * groups + grp) * 130;
    float * out1 = part + (((long long) pbe * 32 + qh1) * groups + grp) * 130;
    if (t4 == 0) {
      out0[0] = m0[bi]; out0[1] = l0[bi];
      out1[0] = m1[bi]; out1[1] = l1[bi];
    }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      out0[2 + nt * 8 + t4 * 2 + 0] = dreg[bi][nt * 4 + 0];
      out0[2 + nt * 8 + t4 * 2 + 1] = dreg[bi][nt * 4 + 1];
      out1[2 + nt * 8 + t4 * 2 + 0] = dreg[bi][nt * 4 + 2];
      out1[2 + nt * 8 + t4 * 2 + 1] = dreg[bi][nt * 4 + 3];
    }
  }
}
