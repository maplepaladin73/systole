// w_gemm.cu: the tensor-core weight GEMM for NVFP4 weights.
//
// One block owns 64 weight rows (1024 threads, 32 warps) and walks the full K
// in 256-dim chunks; warps are eight mma N-tiles (8 weight rows) x four
// K-parities (a warp takes every fourth 16-dim group of a chunk), merged
// through shared at the end. The activation side is M = 16 (eight positions,
// eight pad rows) staged once a chunk as f16 split into a high and a low
// residual, so the A dot is exact to ~22 mantissa bits; the weight side needs
// no split: an e2m1 code times an e4m3 scale is exact in f16, and sm_120 has
// no cvt from e2m1 (ptxas refuses it), so the code byte goes through a
// 256-entry byte -> f16x2 table in shared built once a block, the e4m3 scale
// through a 256-entry f16 table the same way. Each chunk's four B fragments
// are assembled before the mma loop so the table lookups of all four are in
// flight behind the loads.
//
// Every shared stride is padded so the eight rows a warp reads in one mma
// land in eight different banks: code rows 144 B apart, scales 17 halves, x
// 258 halves. Staging is double-buffered with the next chunk's global loads
// held in registers through the current chunk's compute. Static shared only.
//
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, raw PTX, NVRTC, no
// include path.

__device__ __forceinline__ unsigned short w_f16(float v) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return h;
}

#define WG_CODEROW 144          // 128 B of codes + 16 B pad (uint4 aligned, banks spread)
#define WG_SCAROW 17            // 16 scales + 1 pad (u16)
#define WG_XROW 258             // 256 dims + 2 pad (u16)

extern "C" __global__ __launch_bounds__(1024) void gemm_nvfp4_m(
    const u8 * __restrict__ codes,
    const u8 * __restrict__ scales,
    const float * __restrict__ x0, const float * __restrict__ x1,
    const float * __restrict__ x2, const float * __restrict__ x3,
    const float * __restrict__ x4, const float * __restrict__ x5,
    const float * __restrict__ x6, const float * __restrict__ x7,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g4 = lane >> 2;      // mma fragment M row / B column
  const int t4 = lane & 3;       // mma fragment K pair
  const int nt = warp & 7;       // this warp's weight-row tile (0..7)
  const int kh = warp >> 3;      // this warp's K parity (0..3)

  const int first = blockIdx.x * WG_RPB;
  const int groups = cols >> 4;
  const int nchunk = (groups + 15) >> 4;      // chunks over the full K
  const long long halfcols = (long long) (cols >> 1);

  __shared__ u8 scode[2][WG_RPB * WG_CODEROW];
  __shared__ u16 sscale[2][WG_RPB * WG_SCAROW];
  __shared__ u16 sxh[2][WG_POS * WG_XROW];
  __shared__ u16 sxl[2][WG_POS * WG_XROW];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];           // kh, nt, pos, row-in-tile

  if (tid < 256) {
    const int b = tid;
    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);
    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);
    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);
    slut[b] = w_f16(ue4m3((u8) b));
  }
  __syncthreads();

  // staging map (fixed per thread): codes for rows 0..63 (threads 0..511),
  // one scale each (1024 = 64 x 16), two x floats each (1024 x 2 = 2048)
  const int s_r = tid >> 3;                  // 0..127; guarded to WG_RPB
  const int s_q = tid & 7;                   // uint4 within the chunk's 128 B
  const int s_s = tid;                       // one scale each (64 x 16 = 1024)
  const int s_sr = s_s >> 4;                 // 0..63 row
  const int s_sg = s_s & 15;                 // 0..15 group within chunk
  const int s_x = tid << 1;                  // 2 consecutive x elements
  const int s_xp = s_x >> 8;                 // 0..7 position
  const int s_xd = s_x & 255;                // 0..254 dim within chunk
  const float * xsrc = (s_xp == 0) ? x0 : (s_xp == 1) ? x1 : (s_xp == 2) ? x2 : (s_xp == 3) ? x3
                    : (s_xp == 4) ? x4 : (s_xp == 5) ? x5 : (s_xp == 6) ? x6 : x7;

  uint4 rc; u32 rs; float rx[2];
  #define WG_STAGE(c) do { \
    const long long db = (long long) (c) * WG_CHUNK; \
    const long long cb = db >> 1; \
    const bool rl = (s_r < WG_RPB) && (first + s_r) < rows; \
    const bool cl = rl && (cb + (long long) (s_q << 4) + 15) < halfcols; \
    if (cl) { \
      rc = *(const uint4 *) (codes + (long long) (first + s_r) * halfcols + cb + (s_q << 4)); \
    } else { rc.x = 0u; rc.y = 0u; rc.z = 0u; rc.w = 0u; } \
    rs = 0u; \
    if ((first + s_sr) < rows) { \
      const long long gb = db >> 4; \
      const u8 * sp = scales + (long long) (first + s_sr) * groups + gb + s_sg; \
      rs = ((gb + s_sg) < groups) ? (u32) sp[0] : 0u; \
    } \
    _Pragma("unroll") \
    for (int i = 0; i < 2; ++i) { \
      const int d = (int) db + s_xd + i; \
      rx[i] = (d < cols) ? __ldg(xsrc + d) : 0.0f; \
    } \
  } while (0)

  #define WG_STORE(b) do { \
    if (s_r < WG_RPB) *(uint4 *) (scode[b] + s_r * WG_CODEROW + (s_q << 4)) = rc; \
    sscale[b][s_sr * WG_SCAROW + s_sg] = slut[rs & 0xffu]; \
    _Pragma("unroll") \
    for (int i = 0; i < 2; ++i) { \
      const unsigned short h = w_f16(rx[i]); \
      float f; \
      asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); \
      sxl[b][s_xp * WG_XROW + s_xd + i] = w_f16(rx[i] - f); \
      sxh[b][s_xp * WG_XROW + s_xd + i] = h; \
    } \
  } while (0)

  WG_STAGE(0);
  WG_STORE(0);
  __syncthreads();

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  // d0/d1: D[pos g4][rows 2t4, 2t4+1]; d2/d3: the pad M rows, discarded

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    if (c + 1 < nchunk) {
      WG_STAGE(c + 1);
    }
    const int gbase = c << 4;                 // first group of this chunk (global)
    // B fragments for the warp's four groups of this chunk, assembled first
    // so the code-byte load, the table lookup and the scale multiply of all
    // four are in flight before the first mma consumes them.
    const int r = (nt << 3) + g4;
    u32 bb0[4]; u32 bb1[4]; u32 blive = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kt = kh + 4 * j;
      if (gbase + kt < groups) {
        const int boff = r * WG_CODEROW + (kt << 3);
        const u32 c0 = lut16[scode[buf][boff + t4]];
        const u32 c1 = lut16[scode[buf][boff + 4 + t4]];
        const u16 sc = sscale[buf][r * WG_SCAROW + kt];
        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb0[j]) : "r"(c0), "r"(sc2));
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb1[j]) : "r"(c1), "r"(sc2));
        blive |= (1u << j);
      }
    }
    const u32 * xhp = (const u32 *) (sxh[buf] + g4 * WG_XROW);
    const u32 * xlp = (const u32 *) (sxl[buf] + g4 * WG_XROW);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(blive & (1u << j))) break;
      const int kt = kh + 4 * j;
      // A: position g4 (rows g4+8 are pad), dims 2t4..2t4+1 and 8+2t4..8+2t4+9
      const int w2 = (kt << 3) + t4;
      const u32 a0h = xhp[w2];
      const u32 a2h = xhp[w2 + 4];
      const u32 a0l = xlp[w2];
      const u32 a2l = xlp[w2 + 4];
      const u32 z = 0u;
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                   : "r"(a0h), "r"(z), "r"(a2h), "r"(z), "r"(bb0[j]), "r"(bb1[j]));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                   : "r"(a0l), "r"(z), "r"(a2l), "r"(z), "r"(bb0[j]), "r"(bb1[j]));
    }
    __syncthreads();
    if (c + 1 < nchunk) {
      WG_STORE((c + 1) & 1);
      __syncthreads();
    }
  }

  red[kh][nt][g4][t4 * 2] = d0;
  red[kh][nt][g4][t4 * 2 + 1] = d1;
  __syncthreads();
  if (tid < 512) {
    const int o_nt = tid >> 6;
    const int o_pos = (tid >> 3) & 7;
    const int o_row = tid & 7;
    const int row = first + o_nt * 8 + o_row;
    if (row < rows) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}

// The scalar reference: the shipped kernel's math, one thread an output, so
// the bench parity is against the exact dequant the engine already trusts.
extern "C" __global__ void gemm_ref(
    const u8 * __restrict__ codes, const u8 * __restrict__ scales,
    const float * __restrict__ x, float * __restrict__ y,
    int rows, int cols, float ts) {
  const int pos = blockIdx.y;
  const int row = blockIdx.x * 64 + threadIdx.x;
  if (row >= rows) return;
  const int groups = cols >> 4;
  const u8 * crow = codes + (long long) row * (cols >> 1);
  const u8 * srow = scales + (long long) row * groups;
  const float * xv = x + (long long) pos * cols;
  float acc = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const float sc = ue4m3(srow[g]) * ts;
    float s = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
      const u8 byte = crow[(g << 3) + b];
      const float w0 = ((byte & 8) ? -1.0f : 1.0f) * e2m1_magnitude(byte & 7);
      const float w1 = ((byte & 128) ? -1.0f : 1.0f) * e2m1_magnitude((byte >> 4) & 7);
      s += w0 * xv[(g << 4) + 2 * b] + w1 * xv[(g << 4) + 2 * b + 1];
    }
    acc += s * sc;
  }
  y[(long long) pos * rows + row] = acc;
}
