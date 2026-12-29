// fourlane-s4-forward-evidence/prefill-w4a4/a4_kernel.cu
//
// P3 (W4A4 prefill): a block-scaled FP4 x FP4 tensor-core GEMM for sm_120
// (mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col
// .f32.e2m1.e2m1.f32.ue4m3), plus the per-row activation quantizer and a
// scalar reference kernel.
//
// The design is the basalt fp4_dense.js tile (`~/refs/basalt/src/prefill/
// fp4_dense.cu`): 128 weight rows x 64 tokens a block, 8 warps, K chunk 128
// values (2 x k64), 4 stages of cp.async, ldmatrix.x4 fragments, the ull
// fragment/scale mapping copied from fp4_dense_tile.cuh:130-190 and the mma
// asm from fp4_dense.cu:112-120. What is not basalt: basalt feeds the tile
// through TMA + mbarrier and bf16 output slabs; this kernel runs a cp.async
// ring (the p64/w4a16 pattern) and a plain f32 [tokens][rows] epilogue.
//
// Code order convention (see the study in README.md): the pack's device codes
// are the pack-swizzle of the on-disk plain k order -- device byte j of an
// 8-byte (16-value) group holds plain pair q(j) with
//   q = {0, 4, 1, 5, 2, 6, 3, 7}  (j = 0..7; pair p = k values 2p, 2p+1).
// The m16n8k64 fragment reads fragment byte offset o as k' = 2o, 2o+1, so the
// weight device plane is read linearly (no byte shuffle) and the activation
// quantizer writes its 8 code bytes a group in the same order: byte j holds
// pair q(j). Both operands then meet at the same true k for every k' and the
// group scale (8 device bytes = 16 values) is the same group on both sides.
//
// Activation scales: one ue4m3 a 16-value group, and one f32 per token gs[t]:
//   g = amax/(6*448) (dynamic, or fixed_g[t] when supplied)
//   sb = e4m3_satfinite(m * (1/g) / 6),  sd = e4m3(sb), inv = 1/(sd*g)
//   code = e2m1(v * inv)    -- basalt fp4_dense_quant.cu:29-51.
// The product then is y[t][r] = ts * gs[t] * sum_k dequant_w * dequant_x.

#define A4_BR 128
#define A4_BT 64
#define A4_THREADS 256
#define A4_ST 4
#define A4_PF 3
#define A4_CH 128
#define A4_GB 64
#define A4_SC 8
#define A4_SMEM (A4_ST * (A4_BR * A4_GB + A4_BR * A4_SC + A4_BT * A4_GB + A4_BT * A4_SC))

__device__ __forceinline__ float a4_abs(float v) { return v < 0.0f ? -v : v; }

// ---- activation quantizer: one block a token row, 256 threads -----------------
extern "C" __global__ __launch_bounds__(A4_THREADS) void a4_quantize_rows(
    const float * __restrict__ x,
    unsigned char * __restrict__ codes,
    unsigned char * __restrict__ scales,
    float * __restrict__ gs,
    int cols, int tokens, const float * __restrict__ fixed_g) {
  const int t = (int) blockIdx.x;
  if (t >= tokens) return;
  const int tid = (int) threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nb = cols >> 4;
  const float * xr = x + (long long) t * cols;
  __shared__ float smax[8];
  float amax = 0.0f;
  for (int g = tid; g < nb; g += A4_THREADS) {
    const float * p = xr + (long long) g * 16;
    const float4 a = *(const float4 *) p;
    const float4 b = *(const float4 *) (p + 4);
    const float4 c = *(const float4 *) (p + 8);
    const float4 d = *(const float4 *) (p + 12);
    const float v[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                         c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float av = a4_abs(v[i]);
      if (av > amax) amax = av;
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float o2 = __shfl_xor_sync(0xffffffffu, amax, o);
    if (o2 > amax) amax = o2;
  }
  if (lane == 0) smax[warp] = amax;
  __syncthreads();
  if (tid == 0) {
    float m = smax[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) if (smax[i] > m) m = smax[i];
    smax[0] = m;
  }
  __syncthreads();
  const float amax_all = smax[0];
  float g;
  if (fixed_g != 0) g = fixed_g[t];
  else g = amax_all * (1.0f / (6.0f * 448.0f));
  if (tid == 0) gs[t] = g;
  const float inv_g = (g > 0.0f) ? (1.0f / g) : 0.0f;
  for (int gi = tid; gi < nb; gi += A4_THREADS) {
    const float * p = xr + (long long) gi * 16;
    const float4 a = *(const float4 *) p;
    const float4 b = *(const float4 *) (p + 4);
    const float4 c = *(const float4 *) (p + 8);
    const float4 d = *(const float4 *) (p + 12);
    float v[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                   c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
    float m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float av = a4_abs(v[i]);
      if (av > m) m = av;
    }
    unsigned short sb16 = 0;
    const float q = m * inv_g * (1.0f / 6.0f);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(sb16) : "f"(0.0f), "f"(q));
    const unsigned sb = (unsigned) (sb16 & 0xffu);
    unsigned h2 = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short) (sb | (sb << 8))));
    const unsigned short lo = (unsigned short) (h2 & 0xffffu);
    float sd = 0.0f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(sd) : "h"(lo));
    const float sd_g = sd * g;
    const float raw_inv = sd_g > 0.0f ? (1.0f / sd_g) : 0.0f;
    float inv = 0.0f;
    if (raw_inv > 0.0f && raw_inv <= 3.0e38f) inv = raw_inv;
    unsigned w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int pidx = (j & 1) * 4 + (j >> 1);   // device byte j carries plain pair pidx
      unsigned short cc;
      asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
          : "=h"(cc) : "f"(v[2 * pidx] * inv), "f"(v[2 * pidx + 1] * inv));
      const unsigned byte = (unsigned) (cc & 0xffu);
      if (j < 4) w0 |= byte << (8 * j);
      else w1 |= byte << (8 * (j - 4));
    }
    unsigned char * cro = codes + (long long) t * (cols >> 1) + (long long) gi * 8;
    *(unsigned *) cro = w0;
    *(unsigned *) (cro + 4) = w1;
    scales[(long long) t * nb + gi] = (unsigned char) sb;
  }
}

// ---- the W4A4 GEMM ------------------------------------------------------------
__device__ __forceinline__ unsigned a4_smem(const void * p) {
  return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void a4_cp16(unsigned d, const void * s, bool live) {
  if (live) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s));
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(d), "l"(s));
}
__device__ __forceinline__ void a4_cp8(unsigned d, const void * s, bool live) {
  if (live) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(d), "l"(s));
  else asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 0;\n" :: "r"(d), "l"(s));
}
__device__ __forceinline__ void a4_commit(void) {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void a4_wait(void) {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void a4_ldmatrix_x4(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3,
                                               unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void a4_mma(float * c, const unsigned * a, unsigned b0, unsigned b1,
                                       unsigned sfa, unsigned sfb) {
  constexpr unsigned short kId = 0;
  asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                 "r"(sfb), "h"(kId), "h"(kId));
}

// rows: weight rows (any >= 1), cols: K (multiple of 128).  tokens: any >= 1.
// wcodes/wscales: the pack's device plane [rows][cols/2] / [rows][cols/16].
// acodes/ascales: a4_quantize_rows output [tokens][cols/2] / [tokens][cols/16],
// gs: [tokens].  y: [tokens][rows] f32.
extern "C" __global__ __launch_bounds__(A4_THREADS, 1) void gemm_nvfp4_a4(
    const unsigned char * __restrict__ wcodes,
    const unsigned char * __restrict__ wscales,
    const unsigned char * __restrict__ acodes,
    const unsigned char * __restrict__ ascales,
    const float * __restrict__ gs,
    float * __restrict__ y,
    int rows, int cols, float ts, int tokens) {
  const int tid = (int) threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok_tiles = (tokens + A4_BT - 1) / A4_BT;
  const int tok_tile = (int) blockIdx.x % tok_tiles;
  const int row_tile = (int) blockIdx.x / tok_tiles;
  const int first = row_tile * A4_BR;
  const int token_begin = tok_tile * A4_BT;
  const int ngroups = cols >> 4;
  const int nchunk = cols >> 7;
  const long long halfcols = (long long) (cols >> 1);

  extern __shared__ __align__(16) unsigned char a4_buf[];
  unsigned char * swc = a4_buf;                                          // ST * 128 * 64
  unsigned char * sws = swc + A4_ST * A4_BR * A4_GB;                     // ST * 128 * 8
  unsigned char * sac = sws + A4_ST * A4_BR * A4_SC;                     // ST * 64 * 64
  unsigned char * sas = sac + A4_ST * A4_BT * A4_GB;                     // ST * 64 * 8

  auto a4_stage = [&](int c, int slot) {
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int p = tid + k * A4_THREADS;
      const int r = p >> 2;
      const int j = p & 3;
      const int grow = first + r;
      const long long off = (long long) c * A4_GB + (long long) j * 16;
      const bool live = (grow < rows) && (off + 16 <= halfcols);
      const unsigned char * src = wcodes + (live ? (long long) grow * halfcols + off : 0);
      const int swz = j ^ ((r >> 1) & 3);
      a4_cp16(a4_smem(swc + slot * (A4_BR * A4_GB) + r * A4_GB + swz * 16), src, live);
    }
    {
      const int r = tid >> 2;
      const int j = tid & 3;
      const int gtok = token_begin + r;
      const long long off = (long long) c * A4_GB + (long long) j * 16;
      const bool live = (gtok < tokens) && (off + 16 <= halfcols);
      const unsigned char * src = acodes + (live ? (long long) gtok * halfcols + off : 0);
      const int swz = j ^ ((r >> 1) & 3);
      a4_cp16(a4_smem(sac + slot * (A4_BT * A4_GB) + r * A4_GB + swz * 16), src, live);
    }
    if (tid < A4_BR) {
      const int r = tid;
      const int grow = first + r;
      const long long off = (long long) c * A4_SC;
      const bool live = (grow < rows) && (off + A4_SC <= (long long) ngroups);
      const unsigned char * src = wscales + (live ? (long long) grow * ngroups + off : 0);
      a4_cp8(a4_smem(sws + slot * (A4_BR * A4_SC) + r * A4_SC), src, live);
    }
    if (tid < A4_BT) {
      const int r = tid;
      const int gtok = token_begin + r;
      const long long off = (long long) c * A4_SC;
      const bool live = (gtok < tokens) && (off + A4_SC <= (long long) ngroups);
      const unsigned char * src = ascales + (live ? (long long) gtok * ngroups + off : 0);
      a4_cp8(a4_smem(sas + slot * (A4_BT * A4_SC) + r * A4_SC), src, live);
    }
    a4_commit();
  };

  #pragma unroll
  for (int i = 0; i < A4_PF; ++i) {
    if (i < nchunk) a4_stage(i, i);
    else a4_commit();
  }

  float acc[4][2][4];
  #pragma unroll
  for (int mm = 0; mm < 4; ++mm)
    #pragma unroll
    for (int mn = 0; mn < 2; ++mn)
      #pragma unroll
      for (int e = 0; e < 4; ++e) acc[mm][mn][e] = 0.0f;

  // fragment constants (fp4_dense_tile.cuh:130-137)
  const int a_matrix = lane >> 3;
  const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_column_byte = (a_matrix >> 1) * 16;
  const int b_row_offset = (lane & 7) + ((lane >> 4) * 8);
  const int b_column_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  for (int c = 0; c < nchunk; ++c) {
    const int slot = c % A4_ST;
    a4_wait<A4_PF - 1>();
    __syncthreads();
    const unsigned char * wc = swc + slot * (A4_BR * A4_GB);
    const unsigned char * ws = sws + slot * (A4_BR * A4_SC);
    const unsigned char * ac = sac + slot * (A4_BT * A4_GB);
    const unsigned char * as = sas + slot * (A4_BT * A4_SC);
    #pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
      unsigned af[4][4];
      #pragma unroll
      for (int mm = 0; mm < 4; ++mm) {
        const int row = mm * 16 + a_row_offset;
        const int lb = k64 * 32 + a_column_byte;
        const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
        a4_ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], a4_smem(ac + row * A4_GB + pb));
      }
      unsigned asc[4];
      #pragma unroll
      for (int mm = 0; mm < 4; ++mm)
        asc[mm] = *(const unsigned *) (as + (mm * 16 + sfa_row) * A4_SC + k64 * 4);
      unsigned bf[2][2];
      {
        const int row = warp * 16 + b_row_offset;
        const int lb = k64 * 32 + b_column_byte;
        const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
        a4_ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], a4_smem(wc + row * A4_GB + pb));
      }
      unsigned bsc[2];
      #pragma unroll
      for (int mn = 0; mn < 2; ++mn)
        bsc[mn] = *(const unsigned *) (ws + (warp * 16 + mn * 8 + sfb_row) * A4_SC + k64 * 4);
      #pragma unroll
      for (int mm = 0; mm < 4; ++mm)
        #pragma unroll
        for (int mn = 0; mn < 2; ++mn)
          a4_mma(acc[mm][mn], af[mm], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
    }
    const int cnext = c + A4_PF;
    if (cnext < nchunk) a4_stage(cnext, cnext % A4_ST);
    else a4_commit();
  }
  a4_wait<0>();

  // epilogue: d[0],d[1] = token (lane>>2), weight rows 2t4, 2t4+1 of the
  // fragment; d[2],d[3] = token (lane>>2)+8 (fp4_dense_tile.cuh:265-285).
  #pragma unroll
  for (int mm = 0; mm < 4; ++mm) {
    const int t0 = token_begin + mm * 16 + (lane >> 2);
    const int t1 = t0 + 8;
    const float g0 = (t0 < tokens) ? gs[t0] * ts : 0.0f;
    const float g1 = (t1 < tokens) ? gs[t1] * ts : 0.0f;
    #pragma unroll
    for (int mn = 0; mn < 2; ++mn) {
      const int r = first + warp * 16 + mn * 8 + 2 * (lane & 3);
      if (r < rows) {
        if (t0 < tokens) y[(long long) t0 * rows + r] = acc[mm][mn][0] * g0;
        if (t1 < tokens) y[(long long) t1 * rows + r] = acc[mm][mn][2] * g1;
      }
      if (r + 1 < rows) {
        if (t0 < tokens) y[(long long) t0 * rows + r + 1] = acc[mm][mn][1] * g0;
        if (t1 < tokens) y[(long long) t1 * rows + r + 1] = acc[mm][mn][3] * g1;
      }
    }
  }
}

// ---- scalar reference: y[t][r] = ts*gs[t] * sum_k w*k * x*k in f32 -----------
// Reads the same device planes the GEMM reads; a group's two operands share the
// byte offset so the true k labels cancel (see the order convention above).
__device__ __forceinline__ float a4_e2m1(unsigned n) {
  const unsigned mag = n & 7u;
  float v;
  if (mag == 0u) v = 0.0f;
  else if (mag == 1u) v = 0.5f;
  else if (mag == 2u) v = 1.0f;
  else if (mag == 3u) v = 1.5f;
  else if (mag == 4u) v = 2.0f;
  else if (mag == 5u) v = 3.0f;
  else if (mag == 6u) v = 4.0f;
  else v = 6.0f;
  return (n & 8u) ? -v : v;
}
__device__ __forceinline__ float a4_e4m3(unsigned b) {
  const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
  if (e == 15u && m == 7u) return s ? -480.0f : 480.0f;
  float v;
  if (e == 0u) v = (float) m * (1.0f / 512.0f);
  else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
  return s ? -v : v;
}

extern "C" __global__ void a4_ref(
    const unsigned char * __restrict__ wcodes,
    const unsigned char * __restrict__ wscales,
    const unsigned char * __restrict__ acodes,
    const unsigned char * __restrict__ ascales,
    const float * __restrict__ gs,
    float * __restrict__ y,
    int rows, int cols, float ts, int tokens) {
  const int t = (int) blockIdx.x;
  if (t >= tokens) return;
  const int ngroups = cols >> 4;
  for (int r = (int) threadIdx.x; r < rows; r += (int) blockDim.x) {
    const unsigned char * wrow = wcodes + (long long) r * (cols >> 1);
    const unsigned char * wsc = wscales + (long long) r * ngroups;
    const unsigned char * arow = acodes + (long long) t * (cols >> 1);
    const unsigned char * asc = ascales + (long long) t * ngroups;
    float acc = 0.0f;
    for (int g = 0; g < ngroups; ++g) {
      const float ws = a4_e4m3(wsc[g]);
      const float as = a4_e4m3(asc[g]);
      const float s = ws * as;
      for (int j = 0; j < 8; ++j) {
        const unsigned wb = wrow[g * 8 + j];
        const unsigned ab = arow[g * 8 + j];
        float p = a4_e2m1(wb & 15u) * a4_e2m1(ab & 15u);
        p += a4_e2m1(wb >> 4) * a4_e2m1(ab >> 4);
        acc += s * p;
      }
    }
    y[(long long) t * rows + r] = acc * (ts * gs[t]);
  }
}
