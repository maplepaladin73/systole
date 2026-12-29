// P1b 32-cell prefill attention kernel (H32, v4: single-f16 Q and P -- 64 HMMA a tile instead of 128).
//
// v4 (H16): the v3 kernel is at the f16 tensor-core roofline (198 of ~209 TFLOP/s): 128 HMMA a tile,
// half of them the split hi/lo correction of Q (QK) and P (PV).  This revision drops the split and
// keeps Q and P as single f16 (the industry FlashAttention / FlashInfer / vLLM precisions; the same
// trade the shipped W4A16 decode took for activations in 8.83): 64 HMMA a tile, Q and P rounded once
// by cvt.rn.f16.f32.  K/V codes are exact int8 -> f16 either way; the scales are f32 (unchanged).
//
// Block: 128 threads (4 warps) = 4 query positions x 16 heads of one kv head; warp w owns
// position tile*4 + w; cells stream in tiles of 32.  Q stays the shipped split f16 hi/lo pair
// but is held in registers (32 u32 a lane: qh[8][4] for 8 k-chunks x 4 A-fragment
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
//   banks (v2's stride 132h/32h gave 4-way conflicts); (4) dead my_end warning gone;
//   (5) v4: k16 row stride 68 words -- v3's 18 words hold only 64 of K's 128 dims, so the
//   staging threads wrote across the next cells' rows and the QK scores were garbage;
//   zz_s7v2 (live cache) catches it, the old zz_s7v parity was vacuous (all-zero outputs).
//
// Shared: k16 32*68*4 = 8,704 B | v16t 128*34*2 = 8,704 B | ksf 128 | vsf 128 -> 17,664 B.
// __launch_bounds__(128, 3): 3 blocks/SM = 12 warps/SM (128 threads x 168 regs = 64,512 of
// 65,536).  v2 was 16,896 B (k16 padded rows) and 168 regs.
//
// v5 (8.89): the per-tile global load moves to cp.async on a raw int8 staging buffer
// (32 cells x 256 B: K | V, 16-byte pieces XOR-swizzled by the cell row, the reference
// prompt-i8 swizzle), issued right after the barrier publishing tile ti so the whole next
// tile is in flight during the mma body.  The block-cooperative dequant then reads the raw
// tile from shared (no global latency in the dequant; the f16 values are bit-identical to
// v4's staged ones, verified CPU-side).  Scales are double-buffered (2 x 256 B) so the next
// tile's loader cannot overwrite the current tile's ksf/vsf during the mma body.  Shared:
// 8,704 + 8,704 + 512 + 8,192 = 26,368 B -> 3 blocks/SM (79,104 B < 100 KB), 128 threads
// x 168 regs: same occupancy.  The inner mma body is v4 unchanged.
//
// Standalone for NVRTC (raw PTX only); the shim embeds this same file.

#define H32_SK 68    // u32 words a k row: 64 + 4 pad -> bank step 4 mod 32, 8 g4 x 4 t4 distinct
#define H32_SV 34    // halves a v dim row: 32 + 2 pad -> bank step 17 words
#define H32_RAW 8192    // 32 cells x 256 B raw int8 (K | V), XOR-swizzled 16-byte pieces
#define H32_SMEM 26368  // 32*68*4 (k16) + 128*34*2 (v16t) + 512 (scales x2) + 8192 (raw tile)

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

__device__ __forceinline__ unsigned h32_pack2(float a, float b) {
  unsigned short ha, hb;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
  return ((unsigned) ha) | (((unsigned) hb) << 16);
}

__device__ __forceinline__ unsigned short h32_i2h(int v) {
  unsigned short h;
  asm("cvt.rn.f16.s32 %0, %1;" : "=h"(h) : "r"(v));
  return h;
}

// P2 NVFP4 KV: the codec helpers the fp4 cells need, kept local (h32_ prefix) so this file stays
// standalone for NVRTC; the decoder is basalt's kv4_decode8 rule (E2M1 code x E4M3 group scale).
__device__ __forceinline__ float h32_kv4_sval(unsigned b) {
  const unsigned e = (b >> 3) & 15u;
  const unsigned m = b & 7u;
  const float mag = (e == 0u) ? ((float) m * 0.001953125f)
                              : __int_as_float((int) (((e + 120u) << 23) | (m << 20)));
  return (b & 0x80u) ? -mag : mag;
}
__device__ __forceinline__ float h32_kv4_mag(unsigned nib) {
  return (nib == 0u) ? 0.0f : (nib == 1u) ? 0.5f : (nib == 2u) ? 1.0f : (nib == 3u) ? 1.5f
       : (nib == 4u) ? 2.0f : (nib == 5u) ? 3.0f : (nib == 6u) ? 4.0f : 6.0f;
}
__device__ __forceinline__ void h32_kv4_pair(unsigned b, float * lo, float * hi) {
  const float a = h32_kv4_mag(b & 7u);
  const float c = h32_kv4_mag((b >> 4) & 7u);
  *lo = (b & 8u) ? -a : a;
  *hi = (b & 0x80u) ? -c : c;
}
__device__ __forceinline__ unsigned h32_kv4_pack2(float a, float b) {
  unsigned short ha, hb;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
  return ((unsigned) ha) | (((unsigned) hb) << 16);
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

// cp.async 16 byte global -> shared (16-byte aligned source and destination)
__device__ __forceinline__ void h32_cp16(void * dst, const void * src) {
  const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void h32_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void h32_cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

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
    const float * __restrict__ snap_scales,
    long long fp4) {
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
  float * ksfb = (float *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2);       // 2 slots x 32 k scales + 2 x 32 v scales
  signed char * rawt = (signed char *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2 + 512);  // 32 x 256 B raw K|V
  __shared__ unsigned kv4_lut16[256];
  __shared__ unsigned short kv4_slut[256];
  if (fp4 != 0) {
    kv4_lut_build((unsigned) tid, kv4_lut16, kv4_slut);
    kv4_lut_build((unsigned) (tid + 128), kv4_lut16, kv4_slut);
  }

  // ---- Q A-fragments into registers: lane (g4, t4) holds the m16n8k16 A layout of rows g4 and
  // g4+8 over all 8 k-chunks, hi and lo (same split as the shipped Q staging) ----
  unsigned qh[8][4];
  {
    const int qpos = tile * 4 + warp;
    const float * row0 = q + ((long long) qpos * 32 + (kvh * 16 + g4)) * 128;
    const float * row1 = row0 + 8 * 128;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const int k0 = kc * 16 + t4 * 2;
      qh[kc][0] = h32_pack2(row0[k0], row0[k0 + 1]);
      qh[kc][1] = h32_pack2(row1[k0], row1[k0 + 1]);
      qh[kc][2] = h32_pack2(row0[k0 + 8], row0[k0 + 9]);
      qh[kc][3] = h32_pack2(row1[k0 + 8], row1[k0 + 9]);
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
    if (fp4 != 0) {
      // NVFP4 cell: 128 code bytes (K 64 | V 64) and 16 scale bytes (K 8 | V 8) a position, half
      // the int8 tile's bytes; codes into rawt[0, 4096) with the same XOR piece swizzle (4 pieces
      // a 64-B half), scales into rawt[4096, 5120) double-buffered 16 B a cell. A global layer
      // never wraps, so there is no snapshot row to resolve here.
      const signed char * c4 = cells + slots * 256 + kvh * 64;
      const char * s4 = (const char *) scales + slots * 32 + kvh * 16;
      const int sw = lr & 3;
      h32_cp16(rawt + lr * 128 + (lq ^ sw) * 16, c4 + lq * 16);
      h32_cp16(rawt + lr * 128 + 64 + (lq ^ sw) * 16, c4 + 128 + lq * 16);
      if (lq == 0) {
        h32_cp16(rawt + 4096 + sl * 512 + lr * 16, s4);
        ksfb[sl * 64 + lr] = 1.0f;
        ksfb[sl * 64 + 32 + lr] = 1.0f;
      }
      h32_cp_commit();
      return;
    }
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
      h32_cp16(rawt + lr * 256 + dstp * 16, gsrc);
    }
    if (lq == 0) {
      ksfb[sl * 64 + lr] = sps[kvh];
      ksfb[sl * 64 + 32 + lr] = sps[2 + kvh];
    }
    h32_cp_commit();
  };

  const long long ntiles = (end > begin) ? ((end - begin + 31) >> 5) : 0;
  if (ntiles > 0) issue_tile(0, 0);
  #pragma unroll 1
  for (long long ti = 0; ti < ntiles; ++ti) {
    const long long p0 = begin + ti * 32;
    const int cur = (int) (ti & 1);
    const float * ksf = ksfb + cur * 64;
    const float * vsf = ksf + 32;
    h32_cp_wait0();
    __syncthreads();   // raw tile ti + scales in; every warp done with tile ti-1
    // dequant raw -> padded k16 / v16t (same f16 values, same padded strides as v4):
    // thread (c0, dblk) owns cells c0, c0+1 and dims d0..d0+15.  The K piece ch = dblk lands
    // at k16[c][d0/2 .. d0/2+7] (16 codes = 8 u32 f16-pair words), the V piece 8+ch enters
    // v16t[d0..d0+15][c].
    if (fp4 != 0) {
      // thread (c0, dblk) owns cells c0, c0+1 and dim group dblk (16 dims = one NVFP4 group):
      // 8 code bytes and one scale byte a cell for K, and the same for V. The decoded values are
      // exact f16 (E2M1 code x E4M3 scale), so the mma body below is the int8 one unchanged:
      // ksf/vsf are 1.0 and the group scales are already in the values.
      const int ch = dblk >> 1;            // 16-B piece in the 64-B K or V half
      const int half = dblk & 1;           // which 8 bytes of that piece
      const unsigned char * sb = (const unsigned char *) (rawt + 4096 + cur * 512);
      const unsigned ks0 = (unsigned) kv4_slut[sb[c0 * 16 + dblk]];
      const unsigned ks1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + dblk]];
      const unsigned vs0 = (unsigned) kv4_slut[sb[c0 * 16 + 8 + dblk]];
      const unsigned vs1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + 8 + dblk]];
      const unsigned char * k0p = (const unsigned char *) (rawt + c0 * 128 + (ch ^ (c0 & 3)) * 16 + half * 8);
      const unsigned char * k1p = (const unsigned char *) (rawt + (c0 + 1) * 128 + (ch ^ ((c0 + 1) & 3)) * 16 + half * 8);
      const unsigned char * v0p = k0p + 64;
      const unsigned char * v1p = k1p + 64;
      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);
      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);
      for (int j = 0; j < 8; ++j) {
        kd0[j] = kv4_h2mul(kv4_lut16[k0p[j]], ks0);
        kd1[j] = kv4_h2mul(kv4_lut16[k1p[j]], ks1);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const unsigned m0 = kv4_h2mul(kv4_lut16[v0p[j]], vs0);
        const unsigned m1 = kv4_h2mul(kv4_lut16[v1p[j]], vs1);
        *(unsigned *) (v16t + (size_t) (d0 + j * 2) * H32_SV + c0) = (m0 & 0xffffu) | (m1 << 16);
        *(unsigned *) (v16t + (size_t) (d0 + j * 2 + 1) * H32_SV + c0) = (m0 >> 16) | (m1 & 0xffff0000u);
      }
    } else {
      const int ch = d0 >> 4;
      const int krow0 = ch ^ (c0 & 7);
      const int krow1 = ch ^ ((c0 + 1) & 7);
      const signed char * rk = rawt + c0 * 256;
      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);
      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);
      unsigned wk[8];
      h32_pack16(ku0, wk);
      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);
      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];
      h32_pack16(ku1, wk);
      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);
      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];
      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */
      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);
      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);
#pragma unroll
      for (int di = 0; di < 16; ++di) {
        const unsigned a = h32_i2h(h32_byte(kv0, di));
        const unsigned b = h32_i2h(h32_byte(kv1, di));
        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);
        *dst = a | (b << 16);
      }
    }
    __syncthreads();   // k16 / v16t ready
    if (ti + 1 < ntiles) issue_tile(ti + 1, cur ^ 1);   // in flight during this tile's mma body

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
          const unsigned ha = h32_pack2(p00, p01);
          const unsigned hb = h32_pack2(p10, p11);
          if (fi == 0) {
            pa0 = ha;
            pa1 = hb;
          } else {
            pa2 = ha;
            pa3 = hb;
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

