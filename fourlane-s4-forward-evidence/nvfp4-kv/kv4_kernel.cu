// P2: NVFP4 KV cells for the global layers (E2M1 codes + E4M3 scale per 16 channels).
//
// Format (basalt src/models/museglimmer/kernels/kv_fp4.cuh + kernels.hpp kv_cell_bytes,
// MIT; design-level port, written from scratch):
//   * one cell = one position's K or V (n_kv=2 heads x 128 dims = 256 values).
//   * 16-channel groups, no tensor scale: scale = fp8_e4m3(amax / 6, satfinite), codes
//     E2M1 round-to-nearest ties-to-even against the decoded scale.
//   * layout (basalt kv_cell_bytes(KvType::N4)): codes [n_kv][hd/2] = 2 x 64 B, then
//     scales [n_kv][hd/16] = 2 x 8 B, padded to 16 B -> 144 B.
//   * our cells buffer holds K and V side by side for a position (the int8 path's
//     512 B = K 256 + V 256), so a KV4 position is K 144 + V 144 = 288 B.
//   * code * scale is exact in fp16, so decode-on-read never rounds; sm_120 has no
//     cvt.rn.f16x2.e2m1x2, so the decode uses the same branchless PRMT E2M1 table and
//     E4M3 bit-math as w4a16 (bit-identical to the reference decoder).
//
// Two kernels: kv_put4_b64 (the 64-position prefill write, 144-B cells) and
// kv_attn_partial_m4_kv4 (the four-lane decode attention reading the 288-B cells).

// Headerless: NVRTC (the shim's TU, and the CPU compile check) has no include
// path, so the kernel uses only builtin integer types.
#define KV4_GROUP 16
#define KV4_HD 128
#define KV4_NKV 2
#define KV4_SIDE ((KV4_NKV * (KV4_HD / 2)) + (KV4_NKV * (KV4_HD / KV4_GROUP)))  // 144
#define KV4_CELL (2 * KV4_SIDE)                                                  // 288
#define KV4_TILE_HALF ((KV4_HD / 2) + (KV4_HD / KV4_GROUP))                      // 72 B: one head's codes+scales

// ---- the reference quantiser, branchless -------------------------------------------------

// f32 -> E4M3 satfinite, round-to-nearest-even (bit-exact against __nv_cvt_float_to_fp8
// on 280k inputs in the CPU probe; the same encoder the write kernel uses).
__device__ __forceinline__ unsigned int kv4_scale_code(float x) {
  const unsigned int u = __float_as_uint(x);
  const unsigned int sign = (u >> 31) << 7;
  const unsigned int a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return sign | 0x7Fu;
  if (a > 0x43E00000u) return sign | 0x7Eu;               // > 448: satfinite
  const int e = (int) ((a >> 23) & 0xFFu) - 127;
  if (e < -9) return sign | ((a > 0x3A800000u) ? 1u : 0u); // 2^-10 tie -> 0 (even)
  const unsigned int m = a & 0x7FFFFFu;
  if (e < -6) {
    const int sh = 14 - e;                                  // units of 2^-9
    const unsigned int v = (1u << 23) | m;
    unsigned int val = v >> sh;
    const unsigned int rem = v & ((1u << sh) - 1u);
    const unsigned int half = 1u << (sh - 1);
    if (rem > half || (rem == half && (val & 1u))) val++;
    if (val >= 8u) return sign | 0x08u;
    return sign | val;
  }
  int ee = e + 7;
  unsigned int m3 = m >> 20;
  const unsigned int rem = m & 0xFFFFFu;
  const unsigned int half = 0x80000u;
  if (rem > half || (rem == half && (m3 & 1u))) {
    m3++;
    if (m3 == 8u) { m3 = 0u; ee++; }
  }
  if (ee >= 15) return sign | 0x7Eu;
  return sign | (((unsigned int) ee & 15u) << 3) | m3;
}

// E4M3 byte -> exact f16 bits (same bit-math as w4a16 / the shim's lut16 decoder).
__device__ __forceinline__ unsigned int kv4_e4m3_to_f16(unsigned int b) {
  const unsigned int u = b & 0xFFu;
  const unsigned int s = (u & 0x80u) << 8;
  const unsigned int norm = ((u & 0x7Fu) << 7) + 0x2000u;
  const unsigned int subhi = __byte_perm(0x1E1C1800u, 0x23222120u, u & 7u);
  const unsigned int sub = (subhi & 0xFFu) << 8;
  const unsigned int bits = ((u & 0x78u) != 0u) ? norm : sub;
  return bits | s;
}

// f16 bits -> float (the scale value the quantiser divides by).
__device__ __forceinline__ float kv4_h2f(unsigned int h) {
  const unsigned int s = (h & 0x8000u) ? 0x80000000u : 0u;
  const unsigned int e = (h >> 10) & 0x1Fu;
  const unsigned int m = h & 0x3FFu;
  unsigned int out;
  if (e == 0u) {
    if (m == 0u) {
      out = s;
    } else {
      int sh = 0;
      unsigned int mm = m;
      while (!(mm & 0x400u)) { mm <<= 1; sh++; }
      mm &= 0x3FFu;
      out = s | ((unsigned int) (113 - sh) << 23) | (mm << 13);
    }
  } else if (e == 31u) {
    out = s | 0x7F800000u | (m << 13);
  } else {
    out = s | ((e + 112u) << 23) | (m << 13);
  }
  return __uint_as_float(out);
}

// E2M1 pair (two codes in the low nibbles of w) -> f16x2 (the PRMT magnitude table:
// basalt nvfp4_grouped_mma e2m1x2_half2 / vLLM Marlin / llama.cpp mmvq technique).
__device__ __forceinline__ unsigned int kv4_e2m1x2_f16x2(unsigned int w) {
  const unsigned int hi = __byte_perm(0x3E3C3800u, 0x46444240u,
                                  ((w & 7u) << 4) | (((w >> 4) & 7u) << 12));
  const unsigned int out = hi & 0xFF00FF00u;
  return out | ((w & 8u) << 12) | ((w & 0x80u) << 24);
}

// One code nibble -> f16 bits (magnitude table 0/.5/1/1.5/2/3/4/6).
__device__ __forceinline__ unsigned int kv4_e2m1_to_f16(unsigned int c) {
  const unsigned int hi = __byte_perm(0x3E3C3800u, 0x46444240u, (c & 7u) << 4);
  const unsigned int out = hi & 0xFF00u;
  return out | ((c & 8u) << 12);
}

// The E2M1 code of a value (basalt kv4_code: ties to even on the thresholds). Returns
// the 4-bit code (magnitude 0..7 + sign bit 3).
__device__ __forceinline__ unsigned int kv4_code(float v) {
  const float a = fabsf(v);
  unsigned int m;
  if (a <= 0.25f) m = 0;
  else if (a < 0.75f) m = 1;
  else if (a <= 1.25f) m = 2;
  else if (a < 1.75f) m = 3;
  else if (a <= 2.5f) m = 4;
  else if (a < 3.5f) m = 5;
  else if (a <= 5.0f) m = 6;
  else m = 7;
  return m | ((__float_as_uint(v) >> 31) << 3);
}

// ---- the write path: 64 positions, 128 threads, one block a position ---------------------

// `kv` is [rows][512] f32 (K 256 | V 256) as the int8 kv_put_b64 takes it. Writes the
// 288-B cells (K 144 | V 144) for positions pos0 .. pos0+rows-1, slot pos % cap.
extern "C" __global__ __launch_bounds__(128) void kv_put4_b64(
    unsigned char * __restrict__ cells,
    const float * __restrict__ kv,
    long long pos0, long long cap, long long rows) {
  if (blockDim.x != 128) return;
  const int b = blockIdx.x;
  if (b >= rows) return;
  __shared__ float tile[512];
  __shared__ unsigned char nb[512];
  const int t = threadIdx.x;
  const long long pos = pos0 + b;
  const long long slot = pos % cap;
  const float * kvr = kv + (long long) b * 512;
  for (int i = t; i < 512; i += 128) tile[i] = kvr[i];
  __syncthreads();
  // 512 values -> 32 groups of 16; a half-warp (16 lanes) owns one group. Each pass
  // handles 8 groups (the 8 half-warps).
  const int half = t >> 4;        // 0..7
  const int lane16 = t & 15;      // channel within the group
  unsigned char * cell = cells + slot * KV4_CELL;
  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int g = pass * 8 + half;          // value group 0..31
    const int side = g >> 4;                // 0 = K, 1 = V
    const int gside = g & 15;
    const int head = gside >> 3;
    const int ghead = gside & 7;
    const float v = tile[g * 16 + lane16];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const unsigned int sb = kv4_scale_code(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f);
    const float sd = kv4_h2f(kv4_e4m3_to_f16(sb));
    float x = v / sd;
    x = fminf(fmaxf(x, -6.0f), 6.0f);
    nb[g * 16 + lane16] = (unsigned char) kv4_code(x);
    __syncthreads();
    if (lane16 < 8) {
      const int ch = g * 16 + lane16 * 2;
      const unsigned char b0 = nb[ch], b1 = nb[ch + 1];
      cell[side * KV4_SIDE + head * 64 + ghead * 8 + lane16] =
          (unsigned char) ((b0 & 15u) | ((b1 & 15u) << 4));
    }
    if (lane16 == 0) {
      cell[side * KV4_SIDE + 128 + head * 8 + ghead] = (unsigned char) sb;
    }
    __syncthreads();
  }
}

// ---- the read path: four-lane decode attention on KV4 cells --------------------------------

// One block = (lane, kv head, group); 8 warps walk every-eighth 16-position tile of the
// group's span (8.49 m4 geometry). The tile staged in shared is the RAW KV4 row per
// position (this kv head: K 72 B + V 72 B, padded to 80 B each); each mma fragment
// reads codes+scale from shared and decodes to f16 in registers (basalt attn_mma.cu
// stage_raw/decode-in-registers). The Q tile, online softmax, P split and partial
// layout are the m4 kernel's own.
__device__ __forceinline__ void kv4_split_f16(float v, unsigned short * hi, unsigned short * lo) {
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

extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_m4_kv4(
    const unsigned char * __restrict__ cells0,
    const unsigned char * __restrict__ cells1,
    const unsigned char * __restrict__ cells2,
    const unsigned char * __restrict__ cells3,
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
  const int lane = tid & 31;
  const int laneidx = blockIdx.x >> 1;
  const int kvh = blockIdx.x & 1;
  const int grp = blockIdx.y;
  const int g4 = lane >> 2;
  const int t4 = lane & 3;

  const unsigned char * cells = (laneidx == 0) ? cells0 : (laneidx == 1) ? cells1
              : (laneidx == 2) ? cells2 : cells3;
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

  __shared__ unsigned short sq16h[16 * 128];
  __shared__ unsigned short sq16l[16 * 128];
  // per-warp raw KV4 tile: 16 positions x [K 72 B | V 72 B] = 144 B a position, padded
  // to 160 B so each position's row is 16-B aligned (codes 64 + scales 8 per side).
  __shared__ unsigned char rawt[8][16 * 160];

  // ---- stage Q: 16 head rows of this kv head, split f16 (m4's own) ----
  if (tid < 128) {
    const int r = tid >> 3;
    const int c8 = tid & 7;
    const float * row = q + (long long) (kvh * 16 + r) * 128 + c8 * 16;
    unsigned * dsth = (unsigned *) (sq16h + r * 128 + c8 * 16);
    unsigned * dstl = (unsigned *) (sq16l + r * 128 + c8 * 16);
    for (int d = 0; d < 8; ++d) {
      const float v0 = row[d * 2];
      const float v1 = row[d * 2 + 1];
      unsigned short h0a, h1a, l0a, l1a;
      float f0, f1;
      asm("cvt.rn.f16.f32 %0, %2;\n"
          "cvt.f32.f16 %1, %0;"
          : "=h"(h0a), "=f"(f0) : "f"(v0));
      asm("cvt.rn.f16.f32 %0, %2;\n"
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
  unsigned char * rt = rawt[warp];

  for (long long p0 = gbegin + (long long) warp * 16; p0 < gend; p0 += 128) {
    // ---- stage this warp's raw KV4 rows: 16 positions, K then V for this kv head ----
    {
      const int spos = lane >> 1;
      const int shalf = lane & 1;      // 0 = K, 1 = V
      long long p = p0 + spos;
      if (p >= gend) p = gbegin;
      const long long slot = (windowed != 0) ? (p % cap) : p;
      // basalt cell layout: a side is codes [n_kv][64] then scales [n_kv][8]; this block
      // needs head kvh's 64 code bytes (at kvh*64) and its 8 scale bytes (at 128 + kvh*8).
      const unsigned char * sidep = cells + slot * KV4_CELL + shalf * KV4_SIDE;
      unsigned char * dst = rt + spos * 160 + shalf * 80;
      *(uint4 *) (dst + 0) = *(const uint4 *) (sidep + kvh * 64 + 0);
      *(uint4 *) (dst + 16) = *(const uint4 *) (sidep + kvh * 64 + 16);
      *(uint4 *) (dst + 32) = *(const uint4 *) (sidep + kvh * 64 + 32);
      *(uint4 *) (dst + 48) = *(const uint4 *) (sidep + kvh * 64 + 48);
      *(uint2 *) (dst + 64) = *(const uint2 *) (sidep + 128 + kvh * 8);
    }
    __syncwarp();

    const int live = (int) (gend - p0 < 16 ? gend - p0 : 16);
    const int my_live = live;
    if (my_live > 0) {
      // ---- QK^T: 8 k-chunks (each one 16-channel group, one E4M3 scale) x 2 n-tiles ---
      // K chunk kc: thread t4 owns dims 2t4,2t4+1 (code byte t4) and 8+2t4,.. (byte t4+4).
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
          const unsigned char * kbase = rt + npos8 * 160;                 // K side
          const unsigned int byte0 = (unsigned int) kbase[kc * 8 + t4];           // dims 2t4,2t4+1
          const unsigned int byte1 = (unsigned int) kbase[kc * 8 + 4 + t4];       // dims 8+2t4,9+2t4
          const unsigned int scb = (unsigned int) kbase[64 + kc];                 // group scale
          const unsigned int sc2 = kv4_e4m3_to_f16(scb);
          const unsigned int sc2x = sc2 | (sc2 << 16);
          const unsigned int b0raw = kv4_e2m1x2_f16x2(byte0);
          const unsigned int b1raw = kv4_e2m1x2_f16x2(byte1);
          unsigned int b0, b1;
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(b0) : "r"(b0raw), "r"(sc2x));
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(b1) : "r"(b1raw), "r"(sc2x));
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

      // ---- scores, tile max, one rescale (m4's own) ----
      float sc0[2][2], sc1[2][2];
      float mx0 = -1.0e30f, mx1 = -1.0e30f;
      #pragma unroll
      for (int f = 0; f < 2; ++f) {
        sc0[f][0] = sf[f][0];
        sc0[f][1] = sf[f][1];
        sc1[f][0] = sf[f][2];
        sc1[f][1] = sf[f][3];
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

      // ---- P: exp, denominator ----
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
        p00[f] = e00;
        p01[f] = e01;
        p10[f] = e10;
        p11[f] = e11;
      }
      #pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);
      }
      l0 += lsum0;
      l1 += lsum1;

      // A of P.V, split like Q (m4's own)
      unsigned pa0, pa1, pa2, pa3;
      unsigned pl0, pl1, pl2, pl3;
      {
        unsigned short h00, h01, h10, h11, l00, l01, l10, l11;
        unsigned short h00b, h01b, h10b, h11b, l00b, l01b, l10b, l11b;
        kv4_split_f16(p00[0], &h00, &l00);
        kv4_split_f16(p01[0], &h01, &l01);
        kv4_split_f16(p10[0], &h10, &l10);
        kv4_split_f16(p11[0], &h11, &l11);
        kv4_split_f16(p00[1], &h00b, &l00b);
        kv4_split_f16(p01[1], &h01b, &l01b);
        kv4_split_f16(p10[1], &h10b, &l10b);
        kv4_split_f16(p11[1], &h11b, &l11b);
        pa0 = ((unsigned) h00) | (((unsigned) h01) << 16);
        pa1 = ((unsigned) h10) | (((unsigned) h11) << 16);
        pa2 = ((unsigned) h00b) | (((unsigned) h01b) << 16);
        pa3 = ((unsigned) h10b) | (((unsigned) h11b) << 16);
        pl0 = ((unsigned) l00) | (((unsigned) l01) << 16);
        pl1 = ((unsigned) l10) | (((unsigned) l11) << 16);
        pl2 = ((unsigned) l00b) | (((unsigned) l01b) << 16);
        pl3 = ((unsigned) l10b) | (((unsigned) l11b) << 16);
      }

      // ---- P.V: k = the tile's 16 positions, n = 8 dims a fragment -------------------
      // V side starts at offset 80 in the row; dim d = nt*8+g4 lives in group g=d/16,
      // byte (d/2)&7, nibble d&1. The dequantised value is code*scale (f16 exact).
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int d = nt * 8 + g4;
        const int g = d >> 4;
        const int b = (d >> 1) & 7;
        const unsigned int nib = (d & 1) ? 4u : 0u;
        const unsigned char * r0 = rt + (t4 * 2) * 160 + 80;
        const unsigned char * r1 = rt + (t4 * 2 + 1) * 160 + 80;
        const unsigned char * r2 = rt + (8 + t4 * 2) * 160 + 80;
        const unsigned char * r3 = rt + (9 + t4 * 2) * 160 + 80;
        const unsigned int c0 = (unsigned int) ((r0[g * 8 + b] >> nib) & 15u);
        const unsigned int c1 = (unsigned int) ((r1[g * 8 + b] >> nib) & 15u);
        const unsigned int c2 = (unsigned int) ((r2[g * 8 + b] >> nib) & 15u);
        const unsigned int c3 = (unsigned int) ((r3[g * 8 + b] >> nib) & 15u);
        const unsigned int s0 = kv4_e4m3_to_f16((unsigned int) r0[64 + g]);
        const unsigned int s1 = kv4_e4m3_to_f16((unsigned int) r1[64 + g]);
        const unsigned int s2 = kv4_e4m3_to_f16((unsigned int) r2[64 + g]);
        const unsigned int s3 = kv4_e4m3_to_f16((unsigned int) r3[64 + g]);
        const unsigned int cf0 = kv4_e2m1_to_f16(c0);
        const unsigned int cf1 = kv4_e2m1_to_f16(c1);
        const unsigned int cf2 = kv4_e2m1_to_f16(c2);
        const unsigned int cf3 = kv4_e2m1_to_f16(c3);
        unsigned int v0, v1, v2, v3;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v0) : "r"(cf0), "r"(s0));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v1) : "r"(cf1), "r"(s1));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v2) : "r"(cf2), "r"(s2));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v3) : "r"(cf3), "r"(s3));
        const unsigned int bb0 = (v0 & 0xFFFFu) | ((v1 & 0xFFFFu) << 16);
        const unsigned int bb1 = (v2 & 0xFFFFu) | ((v3 & 0xFFFFu) << 16);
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
    __syncwarp();
  }

  // ---- epilogue: this warp's raw partial at slot (grp*8 + warp) of a groups*8 table ----
  // The grid carries the widest lane's group count; a block past its own lane's count
  // walks nothing and its slot would fall past that lane's groups*8 table, so it
  // writes nothing (m4's own owner rule).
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
