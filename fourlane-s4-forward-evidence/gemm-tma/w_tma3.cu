// w_tma3.cu: the tensor-tile TMA variant of the weight GEMM.
//
// Staging per chunk: ONE cp.async.bulk.tensor.2d copies the block's whole
// 64x128-byte codes tile (tensormap over the [rows, halfcols] UINT8 tensor,
// box {128,64}, SWIZZLE_128B), 16 cp.async.bulk 1D copies stage the
// pre-split f16 activations (8 hi + 8 lo, 512 B a position), scales stay on
// the per-thread raw-byte path. expect_tx is the constant full-box byte
// count: the tensormap zero-fills out-of-bounds (the K tail) and still
// charges the full box, proven by probe. The swizzle restores what the lost
// 144-B row padding did: the eight rows a warp reads land in eight banks,
// because the 16-B unit index is XORed with (row & 7) -- and row & 7 is the
// warp's g4, so the consumption address is r*128 + ((u ^ g4) << 4) + inner,
// u = kt >> 1.
//
// Everything else is gemm_nvfp4_m verbatim: same tables, fragments, mma
// order, epilogue. Numerics identical by construction.

#define WT_SCAROW 17
#define WT_XROW 264

extern "C" __global__ void x_split(const float * __restrict__ x,
                                   u16 * __restrict__ xh, u16 * __restrict__ xl,
                                   int cols) {
  const int c = blockIdx.x;
  const int d = (c << 8) + threadIdx.x;
  const bool live = d < cols;
  for (int p = 0; p < 8; ++p) {
    const float v = live ? __ldg(x + (long long) p * cols + d) : 0.0f;
    const unsigned short h = w_f16(v);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    const long long i = (((long long) c << 3) + p) << 8 | threadIdx.x;
    xh[i] = h;
    xl[i] = w_f16(v - f);
  }
}

extern "C" __global__ __launch_bounds__(1024) void gemm_nvfp4_tma(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g4 = lane >> 2;
  const int t4 = lane & 3;
  const int nt = warp & 7;
  const int kh = warp >> 3;

  const int first = blockIdx.x * WG_RPB;
  const int groups = cols >> 4;
  const int nchunk = (groups + 15) >> 4;

  __shared__ __align__(1024) u8 scode[2][WG_RPB * 128];
  __shared__ u8 sscale8[2][WG_RPB * WT_SCAROW];
  __shared__ u16 sxh[2][WG_POS * WT_XROW];
  __shared__ u16 sxl[2][WG_POS * WT_XROW];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[2];

  if (tid < 256) {
    const int b = tid;
    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);
    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);
    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);
    slut[b] = w_f16(ue4m3((u8) b));
  }
  unsigned long long sc_s, sxh_s, sxl_s, m_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sc_s) : "l"((unsigned long long) &scode[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxh_s) : "l"((unsigned long long) &sxh[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxl_s) : "l"((unsigned long long) &sxl[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));

  const int s_sr = tid >> 4;
  const int s_sg = tid & 15;
  u32 sreg;
  #define WT_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WT_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WT_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid < 17) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      if (tid == 0) { \
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                     " [%0], [%1, {%3, %2}], [%4];" \
                     :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                        "l"((unsigned long long) tm_codes), "r"(first), \
                        "r"(cc << 7), "l"(md) : "memory"); \
      } else if (tid < 9) { \
        const u16 * src = xh + (((long long) cc << 3) + (tid - 1)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxh_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL) + (unsigned long long)(tid - 1) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } else { \
        const u16 * src = xl + (((long long) cc << 3) + (tid - 9)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxl_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL) + (unsigned long long)(tid - 9) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } \
    } \
  } while (0)

  #define WT_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WT_EXPECT(0);
  }
  __syncthreads();
  WT_COPIES(0);
  WT_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WT_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WT_WAIT(buf, (c >> 1) & 1);
    WT_EXPECT(c + 1);
    __syncthreads();
    WT_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WT_SLOAD(c + 2);

    const int gbase = c << 4;
    const int r = (nt << 3) + g4;
    const int rbase = r * 128;
    u32 bb0[4]; u32 bb1[4]; u32 blive = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kt = kh + 4 * j;
      if (gbase + kt < groups) {
        const int sw = (((kt >> 1) ^ g4) << 4) + rbase;
        const int inu0 = ((kt & 1) ? 8 : 0) + t4;
        const int inu1 = ((kt & 1) ? 12 : 4) + t4;
        const u32 c0 = lut16[scode[buf][sw + inu0]];
        const u32 c1 = lut16[scode[buf][sw + inu1]];
        const u16 sc = slut[sscale8[buf][r * WT_SCAROW + kt]];
        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb0[j]) : "r"(c0), "r"(sc2));
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb1[j]) : "r"(c1), "r"(sc2));
        blive |= (1u << j);
      }
    }
    const u32 * xhp = (const u32 *) (sxh[buf] + g4 * WT_XROW);
    const u32 * xlp = (const u32 *) (sxl[buf] + g4 * WT_XROW);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(blive & (1u << j))) break;
      const int kt = kh + 4 * j;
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
