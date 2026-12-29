// P2b: 32-cell prefill attention on NVFP4 KV cells (kv_attn_partial_h32_kv4).
//
// Twin of kv_attn_partial_h32 (P1b, v5): same block geometry (128 threads = 4 query
// positions x 16 heads of one kv head, 32-cell tiles, 16 query tiles x 2 kv heads x
// groups blocks), same cp.async double-buffered raw tile, same k16/v16t padded f16
// staging and the identical mma body (single-f16 Q/P, ex2.approx.ftz, dead-cell mask,
// exact-equality rescale skip, 64 HMMA a tile).  Only the tile source differs: the
// 288-B KV4 cells (kv4_kernel.cu layout: K 144 | V 144 a position; per side codes
// [n_kv=2][64] B then scales [n_kv=2][8] B; per kv head 64 code bytes + 8 scale
// bytes a side).
//
// Per 16-channel group the cell holds 8 E2M1 code bytes (one byte = two nibbles) and
// one E4M3 scale byte; code*scale is exact in f16, so the decode-on-stage produces the
// same f16 K/V values the int8 path would after its scale application: the group
// scale is folded into the staged f16 values, ksf/vsf are 1.0, and the mma body is
// H32 v5 unchanged.
//
// Raw tile: 32 positions x 160 B (K codes 64 B, V codes 64 B, K scales 16 B for both
// heads, V scales 16 B for both heads; 16 B copies of the K|V scales blocks are shared
// by the two kv heads, the other head's 8 bytes are simply ignored).  5,120 B raw ->
// total shared 8,704 + 8,704 + 512 + 5,120 = 23,040 B -> 4 blocks/SM (92,160 B < 100 KB)
// but __launch_bounds__(128, 3) kept as v5 (168 regs); 3 blocks/SM unchanged.
//
// Standalone for NVRTC (raw PTX only); gen_kv4.py embeds this file.

#define KV4H_SK 68    // u32 words a k row: 64 + 4 pad (H32's padded stride)
#define KV4H_SV 34    // halves a v dim row: 32 + 2 pad
#define KV4H_RAW 5120 // 32 cells x 160 B raw KV4 (K codes 64 | V codes 64 | scales 32)
#define KV4H_SMEM 23040 // 32*68*4 + 128*34*2 + 512 + 5120

#define KV4H_LOG2E 1.4426950408889634f
__device__ __forceinline__ float kv4h_exp(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * KV4H_LOG2E));
  return r;
}

__device__ __forceinline__ float kv4h_wmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}

__device__ __forceinline__ float kv4h_wsum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}

__device__ __forceinline__ unsigned kv4h_pack2(float a, float b) {
  unsigned short ha, hb;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
  return ((unsigned) ha) | (((unsigned) hb) << 16);
}

// E4M3 byte -> exact f16 bits (same bit-math as kv4_kernel.cu / w4a16).
__device__ __forceinline__ unsigned int kv4h_e4m3_to_f16(unsigned int b) {
  const unsigned int u = b & 0xFFu;
  const unsigned int s = (u & 0x80u) << 8;
  const unsigned int norm = ((u & 0x7Fu) << 7) + 0x2000u;
  const unsigned int subhi = __byte_perm(0x1E1C1800u, 0x23222120u, u & 7u);
  const unsigned int sub = (subhi & 0xFFu) << 8;
  const unsigned int bits = ((u & 0x78u) != 0u) ? norm : sub;
  return bits | s;
}

// E2M1 pair (two codes in the low nibbles of w) -> f16x2 (PRMT magnitude table).
__device__ __forceinline__ unsigned int kv4h_e2m1x2_f16x2(unsigned int w) {
  const unsigned int hi = __byte_perm(0x3E3C3800u, 0x46444240u,
                                  ((w & 7u) << 4) | (((w >> 4) & 7u) << 12));
  const unsigned int out = hi & 0xFF00FF00u;
  return out | ((w & 8u) << 12) | ((w & 0x80u) << 24);
}

// One code nibble -> f16 bits (magnitude table 0/.5/1/1.5/2/3/4/6).
__device__ __forceinline__ unsigned int kv4h_e2m1_to_f16(unsigned int c) {
  const unsigned int hi = __byte_perm(0x3E3C3800u, 0x46444240u, (c & 7u) << 4);
  const unsigned int out = hi & 0xFF00u;
  return out | ((c & 8u) << 12);
}

// cp.async 16 byte global -> shared (16-byte aligned source and destination)
__device__ __forceinline__ void kv4h_cp16(void * dst, const void * src) {
  const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void kv4h_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void kv4h_cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// one code byte (two E2M1 nibbles) -> f16x2 multiplied by the group's E4M3 scale (f16x2)
__device__ __forceinline__ unsigned kv4h_pair_scaled(unsigned byte, unsigned sc2x) {
  const unsigned raw = kv4h_e2m1x2_f16x2(byte);
  unsigned out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(sc2x));
  return out;
}

extern "C" __global__ __launch_bounds__(128, 3) void kv_attn_partial_h32_kv4(
    const unsigned char * __restrict__ cells,
    const float * __restrict__ q,
    float * __restrict__ part,
    long long npos, long long cap, long long groups,
    long long windowed, long long nbatch) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = blockIdx.y;
  const int kvh = blockIdx.x >> 4;          // 0 / 1
  const int tile = blockIdx.x & 15;         // 4-position query tile 0..15
  const int g4 = lane >> 2;
  const int t4 = lane & 3;

  // P2 wire: the kernel is the 64-row H32 geometry but takes nbatch query rows (1..64), like
  // the int8 batch_m kernel: the last live position is npos + nbatch - 1 and the tiles past
  // nbatch write nothing. nbatch == 64 is exactly the prefill arm (end_max = npos + 63).
  if (tile * 4 >= nbatch) return;
  const long long end_max = npos + nbatch - 1;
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
  unsigned * k16 = (unsigned *) (dynsm);                                   // 32 cells x 68 words
  unsigned short * v16t = (unsigned short *) (dynsm + 32 * KV4H_SK * 4);   // 128 dims x 34 halves
  float * ksfb = (float *) (dynsm + 32 * KV4H_SK * 4 + 128 * KV4H_SV * 2); // 2 x (32 K + 32 V)
  unsigned char * rawt = (unsigned char *) (dynsm + 32 * KV4H_SK * 4 + 128 * KV4H_SV * 2 + 512); // 32 x 160 B

  // ---- Q A-fragments into registers (H32 v5 body unchanged) ----
  // P2 wire fix: a partial last tile (nbatch not a multiple of 4, e.g. the nbatch = 1
  // call of `kv_attend_dev` / `kv_attend_dev8`) has warps past nbatch in tile 0.  They must
  // still enter the loop for the staging `__syncthreads()` calls, but their Q row is past the
  // caller's [nbatch][32][128] buffer: zero the fragments and skip the Q load (the compute
  // below is skipped by the same predicate, and the epilogue already guards `pb < nbatch`).
  const bool live_row = pb < nbatch;
  unsigned qh[8][4];
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    qh[kc][0] = 0u; qh[kc][1] = 0u; qh[kc][2] = 0u; qh[kc][3] = 0u;
  }
  if (live_row) {
    const int qpos = tile * 4 + warp;
    const float * row0 = q + ((long long) qpos * 32 + (kvh * 16 + g4)) * 128;
    const float * row1 = row0 + 8 * 128;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const int k0 = kc * 16 + t4 * 2;
      qh[kc][0] = kv4h_pack2(row0[k0], row0[k0 + 1]);
      qh[kc][1] = kv4h_pack2(row1[k0], row1[k0 + 1]);
      qh[kc][2] = kv4h_pack2(row0[k0 + 8], row0[k0 + 9]);
      qh[kc][3] = kv4h_pack2(row1[k0 + 8], row1[k0 + 9]);
    }
  }

  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f, l1 = 0.0f;
  float dreg[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;

  // dequant owner: thread -> (cell pair c0 = 2*(tid>>3), dim block dblk = tid&7)
  const int c0 = (tid >> 3) * 2;
  const int dblk = tid & 7;
  const int d0 = dblk * 16;

  // ---- tile loader: 128 threads x 4 pieces of 16 B = 512 pieces = 32 cells x (4 K codes
  // + 4 V codes + 2 scale blocks).  Per cell row (160 B): K codes at 0..63 (4 pieces),
  // V codes at 64..127 (4 pieces), K scales (both heads) at 128..143, V scales (both
  // heads) at 144..159.  The piece is XOR-swizzled by the cell row within each 64-B code
  // block, as the int8 kernel does, so the copy and dequant piece reads are conflict-free.
  // Threads lr = tid>>2 (cell 0..31), lq = tid&3: 4 pieces a thread -> loop pi 0..3 gives
  // pieces lq, lq+4, lq+8, lq+12 = K chunk lq, K chunk lq+4? No: pieces 0..3 = K codes
  // 0..63, pieces 4..7 = V codes, pieces 8..9 = scale blocks: 10 pieces per cell, 128
  // threads x 4 = 512 slots vs 32 cells x 10 = 320 -> use only lq < 3 for the 2 scale
  // blocks + 8 codes per cell: 32 cells x 10 pieces a cell but 4 threads -> 4,4,2.
  // Simpler and exact: 10 pieces a cell = 320 total; thread t handles piece t, t+128,
  // t+256 for t < 320: piece index P = t + k*128, cell = P / 10, piece_in_cell = P % 10.
  // (division by 10 is a compile-time-strength-reduced multiply.)
  auto issue_tile = [&](long long ti, int sl) {
    const long long p0s = begin + ti * 32;
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int P = tid + kk * 128;
      if (P < 320) {
        const int lr = P / 10;          // cell 0..31
        const int pj = P - lr * 10;     // piece 0..9
        const long long pis = p0s + lr;
        const long long slot = (windowed != 0) ? (pis % cap) : pis;
        const unsigned char * cps = cells + slot * 288;
        unsigned char * dst = rawt + lr * 160;
        if (pj < 8) {
          const int kind = pj >> 2;             // 0 = K, 1 = V
          const int ch = pj & 3;                // 16-B chunk in the 64-B head code block
          const unsigned char * gsrc = cps + kind * 144 + kvh * 64 + ch * 16;
          const int dstp = ch ^ (lr & 3);
          kv4h_cp16(dst + kind * 64 + dstp * 16, gsrc);
        } else {
          const int kind = pj - 8;              // 0 = K scales, 1 = V scales
          const unsigned char * gsrc = cps + kind * 144 + 128;   // both heads' scales (16 B)
          kv4h_cp16(dst + 128 + kind * 16, gsrc);
        }
      }
    }
    kv4h_cp_commit();
  };

  const long long ntiles = (end > begin) ? ((end - begin + 31) >> 5) : 0;
  if (ntiles > 0) issue_tile(0, 0);
  #pragma unroll 1
  for (long long ti = 0; ti < ntiles; ++ti) {
    const long long p0 = begin + ti * 32;
    const int cur = (int) (ti & 1);
    float * ksf = ksfb + cur * 64;
    float * vsf = ksf + 32;
    kv4h_cp_wait0();
    __syncthreads();   // raw tile ti in; every warp done with tile ti-1
    // dequant raw KV4 -> padded k16 / v16t.  Thread (c0, dblk) owns cells c0 and c0+1
    // and the 16-channel dim group d0..d0+15 = NVFP4 group dblk: 8 code bytes (piece
    // ch = dblk>>1 of the 64-B block, half = dblk&1) plus the E4M3 scale byte dblk of
    // the cell's scale block (head kvh: byte kvh*8 + dblk in the 16-byte block).
    {
      const int ch = dblk >> 1;        // 16-B piece 0..3
      const int half = dblk & 1;       // which 8 bytes of that piece
      const int scoff = kvh * 8 + dblk; // scale byte in the 16-B K/V scale block
      unsigned char * rk0 = rawt + c0 * 160;
      unsigned char * rk1 = rawt + (c0 + 1) * 160;
      const int p0c = ch ^ (c0 & 3);
      const int p1c = ch ^ ((c0 + 1) & 3);
      // K: 8 code bytes -> 16 f16 (8 u32 words) into k16[c][d0/2 .. d0/2+7]
      {
        const unsigned char * kb0 = rk0 + p0c * 16 + half * 8;
        const unsigned char * kb1 = rk1 + p1c * 16 + half * 8;
        const unsigned sc0 = kv4h_e4m3_to_f16((unsigned) rk0[128 + scoff]);
        const unsigned sc1 = kv4h_e4m3_to_f16((unsigned) rk1[128 + scoff]);
        const unsigned sc0x = sc0 | (sc0 << 16);
        const unsigned sc1x = sc1 | (sc1 << 16);
        unsigned * kd0 = k16 + (size_t) c0 * KV4H_SK + (d0 >> 1);
        unsigned * kd1 = k16 + (size_t) (c0 + 1) * KV4H_SK + (d0 >> 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          kd0[j] = kv4h_pair_scaled((unsigned) kb0[j], sc0x);
          kd1[j] = kv4h_pair_scaled((unsigned) kb1[j], sc1x);
        }
      }
      // V: the same 16 dims of cells c0, c0+1 from the V blocks -> v16t[d][c]
#pragma unroll
      for (int di = 0; di < 16; ++di) {
        const int b = di >> 1;
        const int nib = (di & 1) ? 4 : 0;
        const unsigned char * vb0 = rk0 + 64 + p0c * 16 + half * 8;
        const unsigned char * vb1 = rk1 + 64 + p1c * 16 + half * 8;
        const unsigned scv0 = kv4h_e4m3_to_f16((unsigned) rk0[144 + scoff]);
        const unsigned scv1 = kv4h_e4m3_to_f16((unsigned) rk1[144 + scoff]);
        const unsigned c0n = ((unsigned) vb0[b] >> nib) & 15u;
        const unsigned c1n = ((unsigned) vb1[b] >> nib) & 15u;
        unsigned v0 = kv4h_e2m1_to_f16(c0n);
        unsigned v1 = kv4h_e2m1_to_f16(c1n);
        unsigned v0x, v1x;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v0x) : "r"(v0 | (v0 << 16)), "r"(scv0 | (scv0 << 16)));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v1x) : "r"(v1 | (v1 << 16)), "r"(scv1 | (scv1 << 16)));
        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * KV4H_SV + c0);
        *dst = (v0x & 0xFFFFu) | ((v1x & 0xFFFFu) << 16);
      }
    }
    __syncthreads();   // k16 / v16t ready
    if (ti + 1 < ntiles) issue_tile(ti + 1, cur ^ 1);   // in flight during this tile's mma body

    // scales are folded into the staged f16 values: ksf/vsf are 1.0 (one slot a lane)
    ksf[lane] = 1.0f;
    vsf[lane] = 1.0f;

    const int live = (int) (end - p0 < 32 ? end - p0 : 32);
    const int my_live = (int) (my_end - p0 < 32 ? my_end - p0 : 32);
    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);
    if (live_row && my_live > 0) {
      // ---- QK^T: 8 k-chunks of 16 dims x 4 n-tiles of 8 cells (H32 v5 body) ----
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
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const int ncell = f * 8 + g4;
          const unsigned * krow = k16 + (size_t) ncell * KV4H_SK;
          const unsigned b0 = krow[kc * 8 + t4];
          const unsigned b1 = krow[kc * 8 + t4 + 4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(sf[f][0]), "+f"(sf[f][1]), "+f"(sf[f][2]), "+f"(sf[f][3])
                       : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(b0), "r"(b1));
        }
      }

      // ---- scores, dead-cell mask before the max (H32 v5), tile max, one rescale ----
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
      mx0 = kv4h_wmax(mx0);
      mx1 = kv4h_wmax(mx1);
      const float mn0 = fmaxf(m0, mx0);
      const float mn1 = fmaxf(m1, mx1);
      if (mn0 != m0 || mn1 != m1) {
        const float rc0 = kv4h_exp(m0 - mn0);
        const float rc1 = kv4h_exp(m1 - mn1);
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

      // ---- P (single f16) + PV, two 16-cell k-steps (H32 v5 body) ----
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
          const float e00 = liv0 ? kv4h_exp(sf[f][0] - m0) : 0.0f;
          const float e01 = liv1 ? kv4h_exp(sf[f][1] - m0) : 0.0f;
          const float e10 = liv0 ? kv4h_exp(sf[f][2] - m1) : 0.0f;
          const float e11 = liv1 ? kv4h_exp(sf[f][3] - m1) : 0.0f;
          lsum0 += e00 + e01;
          lsum1 += e10 + e11;
          const float vs0 = vsf[n0];
          const float vs1 = vsf[n0 + 1];
          const float p00 = e00 * vs0;
          const float p01 = e01 * vs1;
          const float p10 = e10 * vs0;
          const float p11 = e11 * vs1;
          const unsigned ha = kv4h_pack2(p00, p01);
          const unsigned hb = kv4h_pack2(p10, p11);
          if (fi == 0) {
            pa0 = ha;
            pa1 = hb;
          } else {
            pa2 = ha;
            pa3 = hb;
          }
        }
        l0 += kv4h_wsum(lsum0);
        l1 += kv4h_wsum(lsum1);
        const int vbase = j * 16;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          const int voff = nt * 8 + g4;
          const unsigned bb0 = *(const unsigned *) (v16t + (size_t) voff * KV4H_SV + vbase + t4 * 2);
          const unsigned bb1 = *(const unsigned *) (v16t + (size_t) voff * KV4H_SV + vbase + 8 + t4 * 2);
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(dreg[nt * 4 + 0]), "+f"(dreg[nt * 4 + 1]),
                         "+f"(dreg[nt * 4 + 2]), "+f"(dreg[nt * 4 + 3])
                       : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(bb0), "r"(bb1));
        }
      }
    }
  }

  // ---- epilogue: the same partial layout as H32 v5 (combine p64 folds it) ----
  // P2 wire: a partial last tile (nbatch not a multiple of 4) has warps past nbatch; they
  // took part in the tile staging's syncthreads but write no row into the partial.
  if (pb < nbatch) {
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
}
