// gemm_nvfp4_w4a16: the tensor-core W4A16 decode weight kernel (8.77, P0).
//
// The slice: 18.0 GB of NVFP4 weights per decode step, 22.1 ms of the 42.62 ms
// four-lane step at 814 GB/s through gemm_nvfp4_tma / gemm_nvfp4_k4t.  Floor
// 10.1 ms at 1.79 TB/s; target 1.4 TB/s (12.86 ms).
//
// Design (own code; technique credit: basalt window_gemm_nvfp4.cu, MIT; cutlass
// examples/79a sm120 block-scaled GEMM, BSD-3; vLLM Marlin fp4, Apache-2.0):
//   * one block = 64 weight rows, 128 threads (4 warps, each warp one 16-row
//     m-tile); a 4-stage shared ring stages a CH=256-dim chunk of the raw
//     swizzled codes (64 rows x 128 B = 8192 B) and the scales (16 groups x
//     64 rows = 1024 B) -> 9216 B a stage, 36864 B static shared.  (First cut:
//     plain ld.global + st.shared, one stage issued ahead of the mma; the
//     cp.async.cg ring is the next step if the rate falls short.)
//   * the weight fragment is decoded IN REGISTERS per thread: one code byte
//     holds two E2M1 nibbles (dims 2k, 2k+1); the 16-value group's scale is one
//     E4M3 byte.  e2m1(code) * e4m3(scale) is a finite f16 (basalt says exact:
//     e2m1 magnitude <= 6 and e4m3 <= 448 -> 2688 fits f16), so the nibble pair
//     is decoded to f16x2 and multiplied by the broadcast scale with mul.f16x2.
//   * mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with the weights as
//     the A operand (16 rows x 16 K) and the token columns as the N=8 tile
//     (4 live lanes, 4 pad).  Thread (g4, t4) holds weight rows g4, g4+8 at
//     k-slots 2t4,2t4+1 and 2t4+8,2t4+9: the two swizzled code bytes of the
//     group at device positions 2*t4 and 2*t4+1 (one u16 load).
//   * the activation is loaded as f32 from global and converted to f16 (w_f16)
//     and assembled to f16x2: B fragment, lane column g4 (token), k-pairs
//     (2t4, 2t4+1) and (2t4+8, 2t4+9).  Not quantised; f16 rounding is what the
//     0.05 parity bound allows.
//   * K loop: chunks of CH=256 = 16 groups; 16 groups -> 16 mma k-steps, one a
//     group.  One m16n8k16 consumes a 16-K window = one group; the lane's 4 A
//     regs hold the 8 values it owns in that window (rows g4/g4+8, k-pairs
//     t4/t4+4).  4-stage ring of chunks so the next chunk's loads overlap the
//     mma of the current one.
//   * epilogue: 16 rows x 8 token columns per warp in f32; multiply by ts.

__device__ __forceinline__ unsigned short w4_f16(float v) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return h;
}

// One E2M1 nibble -> its exact f16 bit pattern.  The 8 magnitudes
// {0,.5,1,1.5,2,3,4,6}; the sign is bit 3 of the nibble.
__device__ __forceinline__ unsigned short w4_e2m1_f16(unsigned nib) {
  const unsigned m = nib & 7u;
  const float mag = (m == 0u) ? 0.0f : (m == 1u) ? 0.5f : (m == 2u) ? 1.0f
                  : (m == 3u) ? 1.5f : (m == 4u) ? 2.0f : (m == 5u) ? 3.0f
                  : (m == 6u) ? 4.0f : 6.0f;
  const float v = (nib & 8u) ? -mag : mag;
  return w4_f16(v);
}

// A code byte -> two f16 values as one f16x2 (low nibble = dim 2k, high = 2k+1).
__device__ __forceinline__ unsigned w4_byte_f16x2(unsigned byte) {
  const unsigned short lo = w4_e2m1_f16(byte & 0x0fu);
  const unsigned short hi = w4_e2m1_f16(byte >> 4);
  return ((unsigned) lo) | (((unsigned) hi) << 16);
}

// The E4M3 scale byte -> its exact value as f16, broadcast to both halves.
__device__ __forceinline__ unsigned w4_sc_f16x2(unsigned char b) {
  const unsigned e = (unsigned) (b >> 3) & 15u;
  const unsigned m = (unsigned) b & 7u;
  const float mag = (e == 0u) ? ((float) m * 0.001953125f)
                              : __int_as_float((int) (((e + 120u) << 23) | (m << 20)));
  const float v = (b & 0x80u) ? -mag : mag;
  const unsigned short h = w4_f16(v);
  return ((unsigned) h) | (((unsigned) h) << 16);
}

#define W4_RS 64
#define W4_CH 256
#define W4_ST 4
#define W4_CB (W4_CH / 2)                 // 128 B of codes a row a chunk
#define W4_SC (W4_CH / 16)               // 16 scale bytes a row a chunk

extern "C" __global__ __launch_bounds__(128) void gemm_nvfp4_w4a16(
    const unsigned char * __restrict__ codes,
    const unsigned char * __restrict__ scales,
    const float * __restrict__ x0, const float * __restrict__ x1,
    const float * __restrict__ x2, const float * __restrict__ x3,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    int rows, int cols, float ts) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;              // 0..3: m-tile of 16 rows
  const int lane = tid & 31;
  const int g4 = lane >> 2;               // 0..7: row-in-fragment / token column
  const int t4 = lane & 3;                // 0..3: k-pair index

  const int first = blockIdx.x * W4_RS;
  const int groups = cols >> 4;
  const int nchunk = (groups + 15) >> 4;
  const long long halfcols = (long long) (cols >> 1);

  __shared__ unsigned char scode[W4_ST][W4_RS * W4_CB];
  __shared__ unsigned char sscale[W4_ST][W4_RS * W4_SC];

  // ---- staging: 128 threads copy 8192 B codes + 1024 B scales per stage -----
  // codes: tid -> row tid>>1 (0..63), half (tid&1) of the 128 B row (64 B = 4 uint4)
  // scales: tid -> row tid>>1, 8 scales half (tid&1): 2 u32 = 8 B a thread -> 64*16 B
  const int s_r = tid >> 1;
  const int s_half = tid & 1;
  auto w4_stage = [&](int c, int slot) {
    const long long cb = (long long) c * W4_CB;
    const int row = first + s_r;
    const bool rl = row < rows;
    const unsigned char * cs = codes + (long long) (rl ? row : 0) * halfcols + cb + s_half * 64;
    unsigned char * cd = &scode[slot][s_r * W4_CB + s_half * 64];
    // 4 x 16 B: the loop is unrolled by the compiler
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool live = rl && (cb + s_half * 64 + k * 16 < halfcols);
      unsigned a = 0, b = 0, cc = 0, d = 0;
      if (live) {
        const unsigned char * p = cs + k * 16;
        a = *(const unsigned *) p; b = *(const unsigned *) (p + 4);
        cc = *(const unsigned *) (p + 8); d = *(const unsigned *) (p + 12);
      }
      const unsigned long long dst = (unsigned long long) __cvta_generic_to_shared(cd + k * 16);
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                   :: "l"(dst), "r"(a), "r"(b), "r"(cc), "r"(d));
    }
    // scales: 16 bytes a row; thread s_half copies 8 bytes (2 u32)
    const long long gb = (long long) c * W4_SC + s_half * 8;
    const unsigned sc0 = (rl && gb < groups) ? (unsigned) scales[(long long) row * groups + gb] : 0u;
    const unsigned sc1 = (rl && gb + 1 < groups) ? (unsigned) scales[(long long) row * groups + gb + 1] : 0u;
    const unsigned sc2 = (rl && gb + 2 < groups) ? (unsigned) scales[(long long) row * groups + gb + 2] : 0u;
    const unsigned sc3 = (rl && gb + 3 < groups) ? (unsigned) scales[(long long) row * groups + gb + 3] : 0u;
    const unsigned sc4 = (rl && gb + 4 < groups) ? (unsigned) scales[(long long) row * groups + gb + 4] : 0u;
    const unsigned sc5 = (rl && gb + 5 < groups) ? (unsigned) scales[(long long) row * groups + gb + 5] : 0u;
    const unsigned sc6 = (rl && gb + 6 < groups) ? (unsigned) scales[(long long) row * groups + gb + 6] : 0u;
    const unsigned sc7 = (rl && gb + 7 < groups) ? (unsigned) scales[(long long) row * groups + gb + 7] : 0u;
    unsigned char * sd = &sscale[slot][s_r * W4_SC + s_half * 8];
    const unsigned long long sdst = (unsigned long long) __cvta_generic_to_shared(sd);
    const unsigned p0 = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
    const unsigned p1 = sc4 | (sc5 << 8) | (sc6 << 16) | (sc7 << 24);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "l"(sdst), "r"(p0), "r"(p1));
  };

  // synchronous staging for the first version (4 stages of plain loads, then
  // one __syncthreads a chunk; the cp.async ring is the next step if the rate
  // needs it: the 8.76 ring bought 17% on a latency-bound walk)
  w4_stage(0, 0);
  __syncthreads();

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const float * xk[4] = {x0, x1, x2, x3};

  for (int c = 0; c < nchunk; ++c) {
    const int slot = c % W4_ST;
    // stage the next chunk into the next slot while we compute this one
    const int cnext = c + 1;
    if (cnext < nchunk) w4_stage(cnext, cnext % W4_ST);

    // per group g in this chunk (16 groups): one mma m16n8k16 over the
    // 16-value window.
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
      const int gi = (c << 4) + g;          // global group index
      if (gi >= groups) break;
      // weight rows for this warp's tile: row_in_tile = warp*16 + g4 (+8)
      const int r0 = warp * 16 + g4;
      const int r1 = r0 + 8;
      // the lane's two code bytes in the group: device positions 2*t4, 2*t4+1
      const unsigned short pair =
          *(const unsigned short *) (&scode[slot][r0 * W4_CB + g * 8 + 2 * t4]);
      const unsigned scb = sscale[slot][r0 * W4_SC + g];
      const unsigned w0 = w4_byte_f16x2(pair & 0xffu);
      const unsigned w1 = w4_byte_f16x2(pair >> 8);
      const unsigned sc2 = w4_sc_f16x2((unsigned char) scb);
      unsigned a0, a2;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a0) : "r"(w0), "r"(sc2));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a2) : "r"(w1), "r"(sc2));

      const unsigned short pair1 =
          *(const unsigned short *) (&scode[slot][r1 * W4_CB + g * 8 + 2 * t4]);
      const unsigned scb1 = sscale[slot][r1 * W4_SC + g];
      const unsigned u0 = w4_byte_f16x2(pair1 & 0xffu);
      const unsigned u1 = w4_byte_f16x2(pair1 >> 8);
      const unsigned sc2b = w4_sc_f16x2((unsigned char) scb1);
      unsigned a1, a3;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a1) : "r"(u0), "r"(sc2b));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a3) : "r"(u1), "r"(sc2b));

      // activation: token column g4 (4 live), k-pairs (2t4, 2t4+1) and (8+2t4, 8+2t4+1)
      unsigned b0 = 0u, b1 = 0u;
      if (g4 < 4) {
        const float * xp = xk[g4];
        const int k0 = gi * 16;
        const float xa = (k0 + 2 * t4 < cols) ? __ldg(xp + k0 + 2 * t4) : 0.0f;
        const float xb = (k0 + 2 * t4 + 1 < cols) ? __ldg(xp + k0 + 2 * t4 + 1) : 0.0f;
        const float xc = (k0 + 8 + 2 * t4 < cols) ? __ldg(xp + k0 + 8 + 2 * t4) : 0.0f;
        const float xd = (k0 + 8 + 2 * t4 + 1 < cols) ? __ldg(xp + k0 + 8 + 2 * t4 + 1) : 0.0f;
        b0 = (unsigned) w4_f16(xa) | (((unsigned) w4_f16(xb)) << 16);
        b1 = (unsigned) w4_f16(xc) | (((unsigned) w4_f16(xd)) << 16);
      }
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __syncthreads();
  }

  // epilogue: D fragment layout for m16n8k16: lane (g4, t4) holds
  //   d0 = D[row g4][col 2t4], d1 = D[row g4][col 2t4+1]
  //   d2 = D[row g4+8][col 2t4], d3 = D[row g4+8][col 2t4+1]
  // with the weight row = warp*16 + (g4 or g4+8) and the token column = 2t4 or 2t4+1.
  const int row0 = first + warp * 16 + g4;
  const int row1 = row0 + 8;
  float * yp[4] = {y0, y1, y2, y3};
  if (t4 < 2) {               // token columns 0..3 = the four live lanes
    const int tok0 = 2 * t4;
    if (row0 < rows) {
      yp[tok0][row0] = d0 * ts;
      yp[tok0 + 1][row0] = d1 * ts;
    }
    if (row1 < rows) {
      yp[tok0][row1] = d2 * ts;
      yp[tok0 + 1][row1] = d3 * ts;
    }
  }
}
