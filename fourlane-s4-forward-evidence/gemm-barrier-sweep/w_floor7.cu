typedef unsigned short u16; typedef unsigned char u8; typedef unsigned int u32;
__device__ float h2f(u16 h) {
  u32 s = (h & 0x8000u) ? 0x80000000u : 0u;
  u32 e = (h >> 10) & 0x1fu;
  u32 m = h & 0x3ffu;
  u32 out;
  if (e == 0u) {
    if (m == 0u) { out = s; }
    else { int sh = 0; while (!(m & 0x400u)) { m <<= 1; sh++; } m &= 0x3ffu;
           out = s | ((u32)(113 - sh) << 23) | (m << 13); }
  } else if (e == 31u) { out = s | 0x7f800000u | (m << 13); }
  else { out = s | ((e + 112u) << 23) | (m << 13); }
  return __int_as_float((int)out);
}
extern "C" __global__ void dequant_q8_0(const u8 * src, float * dst, long long n_blocks) {
  long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  const u8 * blk = src + b * 34;
  u16 bits = (u16)blk[0] | ((u16)blk[1] << 8);
  float scale = h2f(bits);
  float * out = dst + b * 32;
  for (int i = 0; i < 32; ++i) out[i] = scale * (float)(signed char)blk[2 + i];
}
extern "C" __global__ void gemv_q8_0(const u8 * w, const float * x, float * y,
                                      int rows, int cols, int blocks_per_row) {
  extern __shared__ float sx[];
  for (int i = threadIdx.x; i < cols; i += blockDim.x) sx[i] = x[i];
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  for (int r = blockIdx.x * warps + warp; r < rows; r += gridDim.x * warps) {
    const u8 * row = w + (long long)r * blocks_per_row * 34;
    float acc = 0.0f;
    for (int b = lane; b < blocks_per_row; b += 32) {
      const u8 * blk = row + b * 34;
      float scale = h2f((u16)blk[0] | ((u16)blk[1] << 8));
      const float * xb = sx + b * 32;
      float s = 0.0f;
      for (int i = 0; i < 32; ++i) s += (float)(signed char)blk[2 + i] * xb[i];
      acc += scale * s;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[r] = acc;
  }
}
#define NV4_TILE 4096
#define NV4_KTILE 1024
#define NV4_KMAX 8
__device__ float e2m1_magnitude(int m) {
  return (m == 0) ? 0.0f : (m == 1) ? 0.5f : (m == 2) ? 1.0f : (m == 3) ? 1.5f :
         (m == 4) ? 2.0f : (m == 5) ? 3.0f : (m == 6) ? 4.0f : 6.0f;
}
__device__ float ue4m3(u8 b) {
  u32 e = (b >> 3) & 15u, m = b & 7u;
  int k = (int)e - 7;
  float p = 1.0f;
  if (k >= 0) { for (int i = 0; i < k; ++i) p *= 2.0f; }
  else { for (int i = 0; i < -k; ++i) p *= 0.5f; }
  float mag = (e == 0u) ? ((float)m * 0.125f * 0.015625f) : ((1.0f + (float)m * 0.125f) * p);
  return (b & 0x80u) ? -mag : mag;
}
extern "C" __global__ void gemv_nvfp4(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                     const float * __restrict__ x, float * __restrict__ y,
                                     int rows, int cols, float ts) {
  extern __shared__ float smem[];
  float * tile = smem;                 // NV4_TILE floats of the activation vector
  float * tab = smem + NV4_TILE;       // the sixteen E2M1 magnitudes
  if (threadIdx.x < 16) {
    int nib = (int)threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const int r = blockIdx.x * warps + warp;
  const bool active = r < rows;
  const int rr = active ? r : 0;
  const u8 * row = codes + (long long)rr * (cols >> 1);
  const u8 * srow = scales + (long long)rr * groups;
  float acc = 0.0f;
  for (int base = 0; base < cols; base += NV4_TILE) {
    const int n = (cols - base < NV4_TILE) ? (cols - base) : NV4_TILE;
    for (int i = threadIdx.x; i < n; i += blockDim.x) tile[i] = x[base + i];
    __syncthreads();
    if (active) {
      const int g0 = base >> 4;
      const int g1 = (base + n) >> 4;
      for (int g = g0 + lane; g < g1; g += 32) {
        const u32 * cg = (const u32 *)(row + ((long long)g << 3));
        const float * xb = tile + (g << 4) - base;
        const float4 * xv = (const float4 *)xb;
        float xs[16];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float4 v = xv[k];
          xs[4 * k + 0] = v.x; xs[4 * k + 1] = v.y; xs[4 * k + 2] = v.z; xs[4 * k + 3] = v.w;
        }
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          u32 w = cg[i >> 2];
          u8 byte = (u8)((w >> (((i & 3) << 3))) & 0xffu);
          s += tab[byte & 0x0fu] * xs[2 * i] + tab[byte >> 4] * xs[2 * i + 1];
        }
        acc += (ue4m3(srow[g]) * ts) * s;
      }
    }
    __syncthreads();
  }
  if (active) {
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[r] = acc;
  }
}
// --- R rows to a lane ----------------------------------------------------------------------------
// The one-column kernel gives a warp one row and a lane one group of that row, so the codes of a
// warp arrive as 256 contiguous bytes -- coalesced, and still only 1.03 TB/s against the 1.69 the
// same bytes stream at in `read_bench`. The activation side is why: a lane re-reads sixteen floats
// of the tile for every eight bytes of codes it consumes, sixteen times the tile traffic the codes
// need, and the tile read is 37 of the 179 us. Giving a lane R rows at the same column offset makes
// one sixteen-float read serve R rows, so the tile traffic per code byte falls by R, while each row
// still arrives as a warp-wide 256-byte run -- coalescing and reuse pull in opposite directions here
// and this is the mapping where they do not.
template <int R>
__device__ __forceinline__ void gemv_r_body(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                            const float * __restrict__ x, float * __restrict__ y,
                                            int rows, int cols, float ts) {
  __shared__ float tab[16];
  if (threadIdx.x < 16) {
    const int nib = (int) threadIdx.x;
    const float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long hc = cols >> 1;
  const int r0 = (blockIdx.x * warps + warp) * R;
  float acc[R];
  #pragma unroll
  for (int j = 0; j < R; ++j) acc[j] = 0.0f;
  for (int g = lane; g < groups; g += 32) {
    // One group of activations, sixteen floats, read as four float4s: it is what the codes of all R
    // rows are multiplied by, and x is small enough to be served from the cache rather than a tile.
    const float4 * xv = (const float4 *) (x + ((long long) g << 4));
    const float4 a = xv[0];
    const float4 b = xv[1];
    const float4 c = xv[2];
    const float4 d = xv[3];
    float xs[16];
    xs[0] = a.x; xs[1] = a.y; xs[2] = a.z; xs[3] = a.w;
    xs[4] = b.x; xs[5] = b.y; xs[6] = b.z; xs[7] = b.w;
    xs[8] = c.x; xs[9] = c.y; xs[10] = c.z; xs[11] = c.w;
    xs[12] = d.x; xs[13] = d.y; xs[14] = d.z; xs[15] = d.w;
    #pragma unroll
    for (int j = 0; j < R; ++j) {
      const int r = r0 + j;
      if (r < rows) {
        const u8 * row = codes + (long long) r * hc;
        const u32 * cg = (const u32 *) (row + ((long long) g << 3));
        const u32 w0 = cg[0];
        const u32 w1 = cg[1];
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const u8 by = (u8) ((w0 >> (i << 3)) & 0xffu);
          s += tab[by & 0x0fu] * xs[2 * i] + tab[by >> 4] * xs[2 * i + 1];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const u8 by = (u8) ((w1 >> (i << 3)) & 0xffu);
          s += tab[by & 0x0fu] * xs[8 + 2 * i] + tab[by >> 4] * xs[9 + 2 * i];
        }
        acc[j] += (ue4m3(scales[(long long) r * groups + g]) * ts) * s;
      }
    }
  }
  #pragma unroll
  for (int j = 0; j < R; ++j) {
    float v = acc[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0 && r0 + j < rows) y[r0 + j] = v;
  }
}
extern "C" __global__ void gemv_nvfp4_r2(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                         const float * __restrict__ x, float * __restrict__ y,
                                         int rows, int cols, float ts) {
  gemv_r_body<2>(codes, scales, x, y, rows, cols, ts);
}
extern "C" __global__ void gemv_nvfp4_r4(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                         const float * __restrict__ x, float * __restrict__ y,
                                         int rows, int cols, float ts) {
  gemv_r_body<4>(codes, scales, x, y, rows, cols, ts);
}
extern "C" __global__ void gemv_nvfp4_r8(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                         const float * __restrict__ x, float * __restrict__ y,
                                         int rows, int cols, float ts) {
  gemv_r_body<8>(codes, scales, x, y, rows, cols, ts);
}
// --- k columns, tiled, R rows to a lane, the dequant shared ---------------------------------------
// Per code byte a lane spends 64 bytes of activations at one column and one row, and that ratio with
// k columns and R rows to a lane is 8k/R. Tiling the activations alone did not pay: k=8 measured
// 896 us against 181 for one column, 4.95 passes, because the dequant was still per column -- sixteen
// table lookups a weight a column. The row is dequantised once here, into sixteen registers a row, and
// each column then costs sixteen reads and sixteen FMAs against values already held. That is the
// difference between 109 + k*(33+74) and 109 + 33 + k*74: at k=8, 896 now against ~250.
#define KT_BK_FLOATS 8192
template <int R>
__device__ __forceinline__ void gemv_kt_body(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                             const float * __restrict__ x, float * __restrict__ y,
                                             int rows, int cols, int k, float ts) {
  extern __shared__ float smem[];
  float * tab = smem;
  float * tile = smem + 16;
  if (threadIdx.x < 16) {
    const int nib = (int) threadIdx.x;
    const float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long hc = cols >> 1;
  // A tile holds this many groups of every column, so the tile is KT_BK_FLOATS whatever k is.
  const int bk = KT_BK_FLOATS / (16 * k);
  const int r0 = (blockIdx.x * warps + warp) * R;
  float acc[R][8];
  #pragma unroll
  for (int j = 0; j < R; ++j) {
    #pragma unroll
    for (int c = 0; c < 8; ++c) acc[j][c] = 0.0f;
  }
  for (int base = 0; base < groups; base += bk) {
    const int n = (groups - base < bk) ? (groups - base) : bk;
    const int n16 = n << 4;
    for (int c = 0; c < k; ++c) {
      const float * src = x + (long long) c * cols + (long long) (base << 4);
      float * dst = tile + c * (bk << 4);
      for (int i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    for (int gg = lane; gg < n; gg += 32) {
      const int g = base + gg;
      // One read of R rows' codes at this group, dequantised once into registers.
      float sc[R];
      float dq[R][16];
      #pragma unroll
      for (int j = 0; j < R; ++j) {
        const int r = r0 + j;
        const int rr = (r < rows) ? r : 0;
        const u32 * cg = (const u32 *) (codes + (long long) rr * hc + ((long long) g << 3));
        const u32 w0 = cg[0];
        const u32 w1 = cg[1];
        sc[j] = (r < rows) ? (ue4m3(scales[(long long) r * groups + g]) * ts) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const u8 by = (u8) ((w0 >> (i << 3)) & 0xffu);
          dq[j][2 * i] = tab[by & 0x0fu];
          dq[j][2 * i + 1] = tab[by >> 4];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const u8 by = (u8) ((w1 >> (i << 3)) & 0xffu);
          dq[j][8 + 2 * i] = tab[by & 0x0fu];
          dq[j][9 + 2 * i] = tab[by >> 4];
        }
      }
      // And now each column is sixteen activations against sixteen values already in registers.
      #pragma unroll
      for (int c = 0; c < 8; ++c) {
        if (c < k) {
          const float4 * xv = (const float4 *) (tile + c * (bk << 4) + gg * 16);
          const float4 a0 = xv[0];
          const float4 a1 = xv[1];
          const float4 a2 = xv[2];
          const float4 a3 = xv[3];
          float xs[16];
          xs[0] = a0.x; xs[1] = a0.y; xs[2] = a0.z; xs[3] = a0.w;
          xs[4] = a1.x; xs[5] = a1.y; xs[6] = a1.z; xs[7] = a1.w;
          xs[8] = a2.x; xs[9] = a2.y; xs[10] = a2.z; xs[11] = a2.w;
          xs[12] = a3.x; xs[13] = a3.y; xs[14] = a3.z; xs[15] = a3.w;
          #pragma unroll
          for (int j = 0; j < R; ++j) {
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s += dq[j][i] * xs[i];
            acc[j][c] += sc[j] * s;
          }
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int j = 0; j < R; ++j) {
    if (r0 + j < rows) {
      #pragma unroll
      for (int c = 0; c < 8; ++c) {
        if (c < k) {
          float v = acc[j][c];
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
          if (lane == 0) y[(long long) (r0 + j) * k + c] = v;
        }
      }
    }
  }
}
extern "C" __global__ void gemv_nvfp4_kt(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                         const float * __restrict__ x, float * __restrict__ y,
                                         int rows, int cols, int k, float ts) {
  gemv_kt_body<4>(codes, scales, x, y, rows, cols, k, ts);
}
// --- several activations against one weight read ------------------------------------------------
// `y[r*k + j] = dequant(codes row r) * x[:, j] * ts`, with `x` column-major at `x[j*cols + c]`. The codes
// are read once for all k columns, which is the whole claim: a decode pass that has k tokens to place --
// a prompt, or a speculative draft being verified -- should cost one pass over the weights, not k.
//
// The lane mapping is the one-column kernel's, because coalescing decides it: a warp's lanes take
// consecutive groups of one row, so the codes arrive as one contiguous read. That forces the activation
// slice to differ per lane, so the activation traffic scales with k, and measured on 16384 x 19968 it
// is what caps this: one column 246 us, two 370, four 637, eight 1155 -- 144 us a column at k=8 against
// 179 for the one-column kernel, so eight columns buy 1.24x and not 8x.
//
// The arithmetic of why: a block holds sixteen rows, which is 160 KB of codes, against k * cols * 4
// bytes of activations -- 640 KB at k=8. The activations are four times the weights the block is trying
// to amortise. What fixes it is a tile with far more rows to a block, so one copy of the shared
// activation tile is used against all of them: at 64 rows the k=8 tile is level with the codes, at 256 it
// is a quarter. Sixteen rows was the right answer only for k=1, where the activations were a seventh of
// the codes -- which is why all four single-column variants of gemv_nvfp4 lost. That tile is also where
// the tensor cores belong, so it is one piece of work, not two.
extern "C" __global__ void gemv_nvfp4_k(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                        const float * __restrict__ x, float * __restrict__ y,
                                        int rows, int cols, int k, float ts) {
  extern __shared__ float smem[];
  float * tile = smem;                          // NV4_KMAX * NV4_KTILE floats
  float * tab = smem + NV4_KMAX * NV4_KTILE;    // the sixteen E2M1 magnitudes
  if (threadIdx.x < 16) {
    int nib = (int)threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const int r = blockIdx.x * warps + warp;
  const bool active = r < rows;
  const int rr = active ? r : 0;
  const u8 * row = codes + (long long)rr * (cols >> 1);
  const u8 * srow = scales + (long long)rr * groups;
  float acc[NV4_KMAX];
  #pragma unroll
  for (int j = 0; j < NV4_KMAX; ++j) acc[j] = 0.0f;
  for (int base = 0; base < cols; base += NV4_KTILE) {
    const int n = (cols - base < NV4_KTILE) ? (cols - base) : NV4_KTILE;
    for (int j = 0; j < k; ++j) {
      const float * src = x + (long long)j * cols + base;
      float * dst = tile + j * NV4_KTILE;
      for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    if (active) {
      const int g0 = base >> 4;
      const int g1 = (base + n) >> 4;
      for (int g = g0 + lane; g < g1; g += 32) {
        const uint2 c = *(const uint2 *)(row + ((long long)g << 3));
        const u32 wr[2] = {c.x, c.y};
        const float sc = ue4m3(srow[g]) * ts;
        #pragma unroll
        for (int j = 0; j < NV4_KMAX; ++j) {
          if (j >= k) continue;
          const float4 * xv = (const float4 *)(tile + j * NV4_KTILE + ((g << 4) - base));
          float xs[16];
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = xv[q];
            xs[4 * q + 0] = v.x; xs[4 * q + 1] = v.y; xs[4 * q + 2] = v.z; xs[4 * q + 3] = v.w;
          }
          float s = 0.0f;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const u8 byte = (u8)((wr[i >> 2] >> (((i & 3) << 3))) & 0xffu);
            s += tab[byte & 0x0fu] * xs[2 * i] + tab[byte >> 4] * xs[2 * i + 1];
          }
          acc[j] += sc * s;
        }
      }
    }
    __syncthreads();
  }
  if (active) {
    #pragma unroll
    for (int j = 0; j < NV4_KMAX; ++j) {
      if (j >= k) continue;
      float a = acc[j];
      for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
      if (lane == 0) y[(long long)r * k + j] = a;
    }
  }
}
// A diagnostic, not a product: the one-column kernel with the activation tile removed, so the only thing
// left is the code read. Everything else is identical -- same rows, same warps, same group loop, same
// arithmetic -- so the difference from `gemv_nvfp4` is the activations and nothing else.
//
// It exists because two measurements disagreed with the traffic model: more rows a block should have cut
// the activation traffic four-fold and instead lost 16%. Measured on 16384 x 19968, 184 MB:
//   gemv_nvfp4, as it stands                                179 us  1.03 TB/s
//   this probe, same loop with no activation tile           142 us  1.30 TB/s
//   the same probe reading sixteen bytes a lane             142 us  (no change)
//   the same probe computing E2M1 instead of looking it up  259 us  (much worse)
// read_bench streams the same 184 MB at 1.69 TB/s, so the tile is 19% of the gap and the rest is in the
// code read itself -- the eight-byte load width is not it and the table is not it. What is left is the
// scale byte: a warp reads four sectors of codes and two of scales for every 512 bytes, and 1.69 * 4/6
// is 1.13, near enough to what the probe gets to be the next thing to attack.
//
// It computes a wrong answer on purpose and is never called by the engine.
extern "C" __global__ void gemv_nvfp4_probe(const u8 * __restrict__ codes, const u8 * __restrict__ scales,
                                            const float * __restrict__ x, float * __restrict__ y,
                                            int rows, int cols, float ts) {
  __shared__ float tab[16];
  if (threadIdx.x < 16) {
    int nib = (int)threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const int r = blockIdx.x * warps + warp;
  const bool active = r < rows;
  const int rr = active ? r : 0;
  const u8 * row = codes + (long long)rr * (cols >> 1);
  const u8 * srow = scales + (long long)rr * groups;
  // One activation value, read once, standing in for the 16 a group really needs.
  const float xone = x[lane & 15];
  float acc = 0.0f;
  if (active) {
    for (int g = 2 * lane; g + 1 < groups; g += 64) {
      const uint4 c = *(const uint4 *)(row + ((long long)g << 3));
      const u32 wa[2] = {c.x, c.y};
      const u32 wb[2] = {c.z, c.w};
      float s0 = 0.0f;
      float s1 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const u8 ba = (u8)((wa[i >> 2] >> (((i & 3) << 3))) & 0xffu);
        const u8 bb = (u8)((wb[i >> 2] >> (((i & 3) << 3))) & 0xffu);
        s0 += tab[ba & 0x0fu] * xone + tab[ba >> 4] * xone;
        s1 += tab[bb & 0x0fu] * xone + tab[bb >> 4] * xone;
      }
      const u16 sc = *(const u16 *)(srow + g);
      acc += (ue4m3((u8)(sc & 0xffu)) * ts) * s0;
      acc += (ue4m3((u8)(sc >> 8)) * ts) * s1;
    }
  }
  if (active) {
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[r] = acc;
  }
}
extern "C" __global__ void read_bench(const uint4 * src, float * out, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  unsigned acc = 0u;
  for (; i < n; i += stride) {
    uint4 v = src[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xffffffffu) out[0] = 1.0f;
}
// ------------------------------------------------------------------------------------------------
// The KV cache. Keys and values live on the card as int8 cells with one scale a head and a part:
// 512 bytes a position for two KV heads of 128 values each, plus sixteen bytes of scales. fp16
// would be 1 KiB and does not fit four lanes of 262144 next to the weights; int8 is 7.3 GB and does.
//
// The quantisation is per head rather than per group because the weightless QK norm has already
// bounded each head's range, so the scale is the head's own absmax/127 and there is nothing left for
// a group to track that a head does not.
//
// `kv_attn` is split over position groups: a group is one block of sixteen warps, one warp a query
// head, and each warp keeps its own running max, denominator and accumulator across the chunk, so
// the sixteen query heads sharing a KV head read that head's cells once between them.
#define KVC_DIM 128
#define KVC_KVHEADS 2
#define KVC_QPERKV 16
#define KVC_CHUNK 512

// fmaxf drops NaN, but the quantiser's safety gate below depends on seeing it. Both reductions
// therefore keep a NaN operand as a deterministic quiet NaN instead of discarding it.
__device__ __forceinline__ float kv_nan_max(float a, float b) {
  return (a != a || b != b) ? __int_as_float(0x7fc00000) : fmaxf(a, b);
}

extern "C" __global__ __launch_bounds__(128) void kv_put(signed char * __restrict__ cells,
                                  float * __restrict__ scales,
                                  const float * __restrict__ kv, long long pos, long long cap) {
  // 128 threads exactly: tile[t] and red[t >> 5] are in range only for t < 128, and a wider block
  // would read past tile and write past red without a word of complaint.
  if (blockDim.x != 128) return;
  __shared__ float tile[512];
  __shared__ float red[4];
  const int t = threadIdx.x;
  const long long slot = pos % cap;
  for (int i = t; i < 512; i += blockDim.x) tile[i] = kv[i];
  __syncthreads();
  for (int g = 0; g < 4; ++g) {
    const float v = tile[g * KVC_DIM + t];
    float m = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));
    if ((t & 31) == 0) red[t >> 5] = m;
    __syncthreads();
    m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));
    const float s = m / 127.0f;
    if (t == 0) scales[slot * 4 + g] = s;
    // Multiply by 127 and divide by the absmax rather than multiply by a reciprocal: the
    // reciprocal of a third is not a third in binary, and the error lands exactly on the
    // half-integer ties this quantiser must round anyway. Ties go away from zero, which is a
    // rule an independent implementation can reproduce.
    // NaN safety gate: m > 0.0f is false when m is NaN, so q stays finite here and
    // no NaN ever reaches the rounding, clamp, or (int) cast below. Do not rewrite this
    // as m != 0.0f.
    float q = (m > 0.0f) ? (v * 127.0f / m) : 0.0f;
    q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    cells[slot * 512 + g * KVC_DIM + t] = (signed char)(int) q;
    __syncthreads();
  }
}

// One block a (position group, KV head). Warp `w` owns query head `kvh * 16 + w`, keeps its own
// running state, and writes one partial: the running max, the denominator, and the 128 sums of
// value cells weighted by their exponentials.
extern "C" __global__ __launch_bounds__(512) void kv_attn_partial(
    const signed char * __restrict__ cells,
                                           const float * __restrict__ scales,
                                           const float * __restrict__ q0,
                                           const float * __restrict__ q1,
                                           const float * __restrict__ q2,
                                           const float * __restrict__ q3,
                                           const float * __restrict__ q4,
                                           const float * __restrict__ q5,
                                           const float * __restrict__ q6,
                                           const float * __restrict__ q7,
                                           float * __restrict__ part,
                                           long long npos, long long cap, long long groups,
                                           long long windowed, long long nbatch) {
  // 512 threads: sc has exactly sixteen rows, one a warp, and a narrower block would leave eight
  // of the sixteen query heads with no partial at all, which the combine would then fold as zeros.
  if (blockDim.x != 512) return;
  // A third grid dimension over the positions of one prefill batch: block `b` answers position
  // `npos + b - 1` from its own query row, and the batch is the fastest dimension so the blocks
  // of eight consecutive positions are dispatched together and meet in the cache.
  const int b = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = blockIdx.y;
  const int kvh = blockIdx.z;
  const int qh = kvh * KVC_QPERKV + warp;
  const float * q = (b == 0) ? q0 : (b == 1) ? q1 : (b == 2) ? q2 : (b == 3) ? q3
                     : (b == 4) ? q4 : (b == 5) ? q5 : (b == 6) ? q6 : q7;
  // One position a block, so a batch of one is the single-position call unchanged.
  npos += (long long) b;
  const int qbase = lane * 4;

  // A windowed layer only reads the last `cap` positions, oldest first around its ring.
  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;
  const long long span = npos - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > npos) end = npos;

  __shared__ float sc[16][KVC_CHUNK];
  float * mine = sc[warp];
  const float * qrow = q + qh * KVC_DIM;
  // Eight lanes a position, four positions a warp: a lane owns sixteen of the 128 key
  // dimensions and its eight-lane group is one position, so the reduction is three shuffles
  // wide instead of five. Lanes 0..7 read position p0's row, 8..15 the next, and sixteen
  // bytes a lane still fills one 128-byte segment, so the loads keep coalescing.
  const int psl = lane >> 3;
  const int sub = lane & 7;
  const int qoff = sub * 16;
  const float4 qa = *(const float4 *) (qrow + qoff + 0);
  const float4 qb = *(const float4 *) (qrow + qoff + 4);
  const float4 qc = *(const float4 *) (qrow + qoff + 8);
  const float4 qd = *(const float4 *) (qrow + qoff + 12);
  float m = -1.0e30f;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (long long p0 = begin; p0 < end; p0 += KVC_CHUNK) {
    long long p1 = p0 + KVC_CHUNK;
    if (p1 > end) p1 = end;
    const int np = (int) (p1 - p0);
    // Every lane stays in the loop for the shuffles; a lane past `np` reads the chunk's first
    // position and its score is discarded, which costs nothing and avoids a partial warp.
    const int npad = (np + 31) & ~31;
    const long long keep = (windowed != 0) ? (p0 % cap) : p0;
    for (int i = 0; i < npad; i += 4) {
      const int pi = i + psl;
      const long long p = p0 + (pi < np ? pi : 0);
      const long long slot = (windowed != 0) ? (p % cap) : p;
      const signed char * row = cells + slot * 512 + kvh * KVC_DIM + qoff;
      const char4 ka = *(const char4 *) (row + 0);
      const char4 kb = *(const char4 *) (row + 4);
      const char4 kc = *(const char4 *) (row + 8);
      const char4 kd = *(const char4 *) (row + 12);
      float dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z
                + qa.w * (float) ka.w;
      dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z
                + qb.w * (float) kb.w;
      dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z
                + qc.w * (float) kc.w;
      dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z
                + qd.w * (float) kd.w;
      for (int off = 4; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      if (sub == 0) mine[pi] = (pi < np) ? (dot * scales[slot * 4 + kvh]) : -1.0e30f;
    }
    __syncwarp();
    float cm = -1.0e30f;
    for (int i = lane; i < npad; i += 32) cm = fmaxf(cm, mine[i]);
    for (int off = 16; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, off));
    const float mn = fmaxf(m, cm);
    const float corr = __expf(m - mn);
    l *= corr;
    acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;
    m = mn;
    float sum = 0.0f;
    for (int i = lane; i < npad; i += 32) {
      const float e = __expf(mine[i] - m);
      mine[i] = e;
      sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    l += sum;
    __syncwarp();
    // Every lane owns four of the 128 dimensions, so one lane has to walk *every* position for
    // those four: striding the positions by lane, as the score loop does, gives each dimension a
    // thirty-second of its sum, which is the shape of the bug this line replaces. Four positions
    // an iteration, because each is an independent load and a single serial walk leaves the warp
    // waiting on one load at a time; a position past the chunk weighs zero and lands nowhere.
    for (int i = 0; i < np; i += 4) {
      for (int k = 0; k < 4; ++k) {
        const int ip = (i + k < np) ? (i + k) : (np - 1);
        const long long p = p0 + ip;
        const long long slot = (windowed != 0) ? (p % cap) : p;
        const signed char * row = cells + slot * 512 + 256 + kvh * KVC_DIM;
        const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;
        const char4 pv = *(const char4 *) (row + qbase);
        acc0 += w * (float) pv.x;
        acc1 += w * (float) pv.y;
        acc2 += w * (float) pv.z;
        acc3 += w * (float) pv.w;
      }
    }
    __syncwarp();
    (void) keep;
  }

  float * out = part + (((long long) b * 32 + qh) * groups + grp) * (KVC_DIM + 2);
  if (lane == 0) {
    out[0] = m;
    out[1] = l;
  }
  out[2 + qbase + 0] = acc0;
  out[2 + qbase + 1] = acc1;
  out[2 + qbase + 2] = acc2;
  out[2 + qbase + 3] = acc3;
}

// Folds the group partials of one query head: the largest max wins, every group's denominator and
// sums are rescaled by its distance from it, and the sums are divided by the total.
extern "C" __global__ void kv_attn_combine(const float * __restrict__ part,
                                           float * __restrict__ o0, float * __restrict__ o1,
                                           float * __restrict__ o2, float * __restrict__ o3,
                                           float * __restrict__ o4, float * __restrict__ o5,
                                           float * __restrict__ o6, float * __restrict__ o7,
                                           long long groups, long long nbatch) {
  // Thirty-two blocks a position, so block `b * 32 + h` folds head `h` of position `b` and a
  // batch of one is the thirty-two-block launch it always was.
  const int b = blockIdx.x >> 5;
  const int h = blockIdx.x & 31;
  float * out = (b == 0) ? o0 : (b == 1) ? o1 : (b == 2) ? o2 : (b == 3) ? o3
                : (b == 4) ? o4 : (b == 5) ? o5 : (b == 6) ? o6 : o7;
  const int d = threadIdx.x;
  float m = -1.0e30f;
  float l = 0.0f;
  float a = 0.0f;
  for (long long g = 0; g < groups; ++g) {
    const float * pg = part + (((long long) b * 32 + h) * groups + g) * (KVC_DIM + 2);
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
  out[h * KVC_DIM + d] = (l == 0.0f) ? 0.0f : (a / l);
}
// Four lanes at once: the same weights, four activation vectors, so one pass over 17.1 GB of codes
// answers four sequences instead of one. Decode is bound by reading the weights, not by arithmetic,
// which is why batching lanes is nearly free: this kernel reads exactly the bytes the single-lane one
// reads and does four times the multiply-accumulate for them.
//
// `x` is `cols` positions of four floats, interleaved by lane ([position][lane]), and `y` is the same
// shape, so a lane's vector is one float4 the whole way through and the shuffle reductions are four
// wide instead of one.
#define NV4L_TILE 2048

extern "C" __global__ void gemv_nvfp4_l4(const u8 * __restrict__ codes,
                                        const u8 * __restrict__ scales,
                                        const float * __restrict__ x, float * __restrict__ y,
                                        int rows, int cols, float ts) {
  __shared__ float tab_store[16];
  float * tab = tab_store;
  if (threadIdx.x < 16) {
    int nib = (int) threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const int r = blockIdx.x * warps + warp;
  const bool active = r < rows;
  const int rr = active ? r : 0;
  const u8 * row = codes + (long long) rr * (cols >> 1);
  const u8 * srow = scales + (long long) rr * groups;
  const float4 * xv = (const float4 *) x;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  // The activations are read straight through the cache rather than staged in shared memory. Four
  // lanes make the shared tile four times as wide, and it was the shared bandwidth -- not the
  // weights -- that set the pace: measured 4.56 passes of a single-lane pass. The vector is 320 KB
  // for the widest tensor and every block reads the same one, so it lives in L2.
  if (active) {
    for (int g = lane; g < groups; g += 32) {
      const u32 * cg = (const u32 *) (row + ((long long) g << 3));
      const float4 * xb = xv + (g << 4);
      float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        u32 w = cg[i >> 2];
        u8 byte = (u8) ((w >> ((i & 3) << 3)) & 0xffu);
        const float a0 = tab[byte & 0x0fu];
        const float a1 = tab[byte >> 4];
        const float4 v0 = __ldg(xb + 2 * i);
        const float4 v1 = __ldg(xb + 2 * i + 1);
        s.x += a0 * v0.x + a1 * v1.x;
        s.y += a0 * v0.y + a1 * v1.y;
        s.z += a0 * v0.z + a1 * v1.z;
        s.w += a0 * v0.w + a1 * v1.w;
      }
      const float sc = ue4m3(srow[g]) * ts;
      acc.x += sc * s.x;
      acc.y += sc * s.y;
      acc.z += sc * s.z;
      acc.w += sc * s.w;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc.x += __shfl_down_sync(0xffffffffu, acc.x, off);
    acc.y += __shfl_down_sync(0xffffffffu, acc.y, off);
    acc.z += __shfl_down_sync(0xffffffffu, acc.z, off);
    acc.w += __shfl_down_sync(0xffffffffu, acc.w, off);
  }
  if (active && lane == 0) {
    *(float4 *) (y + (long long) r * 4) = acc;
  }
}
// Four lanes through one pass of the weights, transposed: a lane owns one group of sixteen columns
// instead of one row. It holds that group's sixteen activations for all four lanes in registers -- 64
// floats -- and then walks rows, so the activations are read once for every row the block covers
// rather than once per row, and the codes stay the only per-row traffic: eight bytes a lane, 256 a
// warp, one coalesced request.
// The earlier lane-per-row shape read the whole activation vector for every row, four times over per
// row because four lanes wanted it: 320 KB a row, ~5 GB a pass, and a measured 289 GB/s. It could not
// be fixed by reading harder, only by not reading again.
// A row's sum runs over every group, so a block covers all of them: sixteen warps, each taking 32
// groups at a time and looping over the group windows, with the per-warp partials rejoined through
// shared memory by four threads at the end. One deterministic order, no atomics and no second pass --
// atomic adds would have made the result depend on which block got there first, and a token must not
// depend on that. Split-k over groups with a tree join is how vLLM's Marlin and llama.cpp's mul_mat_q
// handle a row wider than one block; the code here is ours.
extern "C" __global__ void gemv_nvfp4_k4m(const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  __shared__ float tab_store[16];
  __shared__ float red[32][16][4];
  float * tab = tab_store;
  if (threadIdx.x < 16) {
    int nib = (int) threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long halfcols = (long long) (cols >> 1);
  const int first = row_base + blockIdx.x * rows_per;
  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {
    const int g = (chunk * warps + warp) * 32 + lane;
    const bool live = g < groups;
    const int gg = live ? g : (groups - 1);
    const int base16 = gg << 4;
    float a0[16];
    float a1[16];
    float a2[16];
    float a3[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;
      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;
      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;
      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;
    }
    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);
    const u8 * srow0 = scales + ((long long) first) * groups + gg;
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      const u32 * cp = (const u32 *) (row0 + (long long) i * halfcols);
      const u32 c0 = cp[0];
      const u32 c1 = cp[1];
      const float sc = live ? ue4m3(srow0[(long long) i * groups]) * ts : 0.0f;
      float s0 = 0.0f;
      float s1 = 0.0f;
      float s2 = 0.0f;
      float s3 = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const u32 cw = (k < 4) ? c0 : c1;
        const u8 byte = (u8) ((cw >> ((k & 3) << 3)) & 0xffu);
        const float w0 = tab[byte & 0x0fu];
        const float w1 = tab[byte >> 4];
        const int p = 2 * k;
        s0 += w0 * a0[p] + w1 * a0[p + 1];
        s1 += w0 * a1[p] + w1 * a1[p + 1];
        s2 += w0 * a2[p] + w1 * a2[p + 1];
        s3 += w0 * a3[p] + w1 * a3[p + 1];
      }
      s0 *= sc;
      s1 *= sc;
      s2 *= sc;
      s3 *= sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
      }
      if (lane == 0) {
        if (chunk == 0) {
          red[i][warp][0] = s0;
          red[i][warp][1] = s1;
          red[i][warp][2] = s2;
          red[i][warp][3] = s3;
        } else {
          red[i][warp][0] += s0;
          red[i][warp][1] += s1;
          red[i][warp][2] += s2;
          red[i][warp][3] += s3;
        }
      }
    }
  }
  __syncthreads();
  // Four threads a row: thread j sums column j over the warps in warp order, so the result does not
  // depend on how the blocks were scheduled.
  const int tid = threadIdx.x;
  if (tid < 4) {
    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      float acc = 0.0f;
      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];
      yp[r] = acc;
    }
  }
}

// Four rows in flight a warp: `gemv_nvfp4_k4m` with its row loop pipelined.
//
// `k4m` runs at 528,000 MB/s on a card that streams 1.79 TB/s, 30%, and its layout is not what
// holds it there. Its row loop is
//
//   for (int i = 0; i < rows_per; ++i) { load eight bytes; use them; reduce; store; }
//
// with a runtime bound and nothing unrolled, so a warp keeps exactly one row's codes in flight and
// waits out the whole DRAM latency before it can issue the next row's. Little's law fixes the rate
// at bytes in flight over latency: thirteen warps of 288 B is 3,744 B a multiprocessor, 170
// multiprocessors is 636 KB, and 636 KB at 528,000 MB/s is 1.2 us of latency -- about four thousand
// cycles for a warp-row whose arithmetic is a few hundred. The kernel is idle five times over while
// it waits, and no rearrangement of the tile changes that.
//
// This kernel fetches DEPTH rows of codes and DEPTH scales before it consumes any of them, so a warp
// keeps DEPTH x 288 B in flight instead of 288 and the rate follows the bytes. The reduction order is
// untouched -- the same k loop, the same butterfly, the same chunk-major fold through shared memory
// -- so every output is bit-identical to `gemv_nvfp4_k4m`, which the parity arm of the probe checks.
//
// DEPTH is a template parameter so the measurement picks it: `gemv_nvfp4_k4p` instantiates four and
// `gemv_nvfp4_k4q` eight. Depth buys in-flight bytes and spends registers, and where those trade is
// what the probe reports.
//
// Holding several independent loads in flight across a memory-bound reduction is the idea
// llama.cpp's mul_mat_vec_q takes from its column unroll and that Marlin and CUTLASS take from
// multi-stage cp.async copy; the source here is ours. Credited in PERFORMANCE.md section 9.
static __device__ __forceinline__ float4 gemv_k4p_row(u32 c0, u32 c1, float sc,
                                                      const float * a0, const float * a1,
                                                      const float * a2, const float * a3,
                                                      const float * tab) {
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float s3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const u32 cw = (k < 4) ? c0 : c1;
    const u8 byte = (u8) ((cw >> ((k & 3) << 3)) & 0xffu);
    const float w0 = tab[byte & 0x0fu];
    const float w1 = tab[byte >> 4];
    const int p = 2 * k;
    s0 += w0 * a0[p] + w1 * a0[p + 1];
    s1 += w0 * a1[p] + w1 * a1[p + 1];
    s2 += w0 * a2[p] + w1 * a2[p + 1];
    s3 += w0 * a3[p] + w1 * a3[p + 1];
  }
  s0 *= sc;
  s1 *= sc;
  s2 *= sc;
  s3 *= sc;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s0 += __shfl_down_sync(0xffffffffu, s0, off);
    s1 += __shfl_down_sync(0xffffffffu, s1, off);
    s2 += __shfl_down_sync(0xffffffffu, s2, off);
    s3 += __shfl_down_sync(0xffffffffu, s3, off);
  }
  return make_float4(s0, s1, s2, s3);
}
template <int DEPTH>
__device__ __forceinline__ void gemv_k4p_body(const u8 * __restrict__ codes,
                                              const u8 * __restrict__ scales,
                                              const float * __restrict__ x0,
                                              const float * __restrict__ x1,
                                              const float * __restrict__ x2,
                                              const float * __restrict__ x3,
                                              float * __restrict__ y0, float * __restrict__ y1,
                                              float * __restrict__ y2, float * __restrict__ y3,
                                              int rows, int cols, int rows_per, int row_base,
                                              float ts, float * tab, float * red) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long halfcols = (long long) (cols >> 1);
  const int first = row_base + blockIdx.x * rows_per;
  int live_rows = rows - first;
  if (live_rows > rows_per) live_rows = rows_per;
  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {
    const int g = (chunk * warps + warp) * 32 + lane;
    const bool live = g < groups;
    const int gg = live ? g : (groups - 1);
    const int base16 = gg << 4;
    float a0[16];
    float a1[16];
    float a2[16];
    float a3[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;
      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;
      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;
      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;
    }
    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);
    const u8 * srow0 = scales + ((long long) first) * groups + gg;
    int i = 0;
    for (; i + DEPTH <= live_rows; i += DEPTH) {
      u32 cw0[DEPTH];
      u32 cw1[DEPTH];
      float sf[DEPTH];
      #pragma unroll
      for (int d = 0; d < DEPTH; ++d) {
        const u8 * at = row0 + (long long) (i + d) * halfcols;
        cw0[d] = *(const u32 *) at;
        cw1[d] = *(const u32 *) (at + 4);
        sf[d] = live ? ue4m3(srow0[(long long) (i + d) * groups]) * ts : 0.0f;
      }
      #pragma unroll
      for (int d = 0; d < DEPTH; ++d) {
        const float4 r = gemv_k4p_row(cw0[d], cw1[d], sf[d], a0, a1, a2, a3, tab);
        if (lane == 0) {
          float * p = red + ((i + d) * 16 + warp) * 4;
          if (chunk == 0) {
            p[0] = r.x; p[1] = r.y; p[2] = r.z; p[3] = r.w;
          } else {
            p[0] += r.x; p[1] += r.y; p[2] += r.z; p[3] += r.w;
          }
        }
      }
    }
    for (; i < live_rows; ++i) {
      const u8 * at = row0 + (long long) i * halfcols;
      const float sc = live ? ue4m3(srow0[(long long) i * groups]) * ts : 0.0f;
      const float4 r = gemv_k4p_row(*(const u32 *) at, *(const u32 *) (at + 4), sc,
                                    a0, a1, a2, a3, tab);
      if (lane == 0) {
        float * p = red + (i * 16 + warp) * 4;
        if (chunk == 0) {
          p[0] = r.x; p[1] = r.y; p[2] = r.z; p[3] = r.w;
        } else {
          p[0] += r.x; p[1] += r.y; p[2] += r.z; p[3] += r.w;
        }
      }
    }
  }
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < 4) {
    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      float acc = 0.0f;
      for (int w = 0; w < warps; ++w) acc += red[(i * 16 + w) * 4 + tid];
      yp[r] = acc;
    }
  }
}
extern "C" __global__ void gemv_nvfp4_k4p(const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  __shared__ float tab_store[16];
  __shared__ float red[32][16][4];
  if (threadIdx.x < 16) {
    const int nib = (int) threadIdx.x;
    const float mag = e2m1_magnitude(nib & 7);
    tab_store[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  gemv_k4p_body<4>(codes, scales, x0, x1, x2, x3, y0, y1, y2, y3, rows, cols, rows_per,
                   row_base, ts, tab_store, &red[0][0][0]);
}
extern "C" __global__ void gemv_nvfp4_k4q(const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  __shared__ float tab_store[16];
  __shared__ float red[32][16][4];
  if (threadIdx.x < 16) {
    const int nib = (int) threadIdx.x;
    const float mag = e2m1_magnitude(nib & 7);
    tab_store[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  gemv_k4p_body<8>(codes, scales, x0, x1, x2, x3, y0, y1, y2, y3, rows, cols, rows_per,
                   row_base, ts, tab_store, &red[0][0][0]);
}
// Eight positions through one pass of the codes: the prefill mirror of gemv_nvfp4_k4m.
//
// A prefill walks all 68 layer calls once per position and reads the 18 GB of weights again for each
// one, which is the same waste four lanes had on the other axis: the weight bytes are the same for
// every position, so one read can serve eight. The shape is the four-lane kernel's -- a lane owns a
// group of sixteen columns and keeps that group's activations in registers, `rows_per` rows a block,
// the group windows rejoined through shared memory in fixed warp order so a row's sum does not depend
// on how the blocks were scheduled -- with eight activation rows instead of four, which is 128 floats
// a lane and the reason `rows_per` stays at the sixteen that measured best on the four-lane one.
extern "C" __global__ void gemv_nvfp4_k8m(const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          const float * __restrict__ x4, const float * __restrict__ x5,
                                          const float * __restrict__ x6, const float * __restrict__ x7,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          float * __restrict__ y4, float * __restrict__ y5,
                                          float * __restrict__ y6, float * __restrict__ y7,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  __shared__ float tab_store[16];
  __shared__ float red[32][16][8];
  float * tab = tab_store;
  if (threadIdx.x < 16) {
    int nib = (int) threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long halfcols = (long long) (cols >> 1);
  const int first = row_base + blockIdx.x * rows_per;
  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {
    const int g = (chunk * warps + warp) * 32 + lane;
    const bool live = g < groups;
    const int gg = live ? g : (groups - 1);
    const int base16 = gg << 4;
    float a0[16]; float a1[16]; float a2[16]; float a3[16];
    float a4[16]; float a5[16]; float a6[16]; float a7[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;
      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;
      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;
      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;
      a4[i] = live ? __ldg(x4 + base16 + i) : 0.0f;
      a5[i] = live ? __ldg(x5 + base16 + i) : 0.0f;
      a6[i] = live ? __ldg(x6 + base16 + i) : 0.0f;
      a7[i] = live ? __ldg(x7 + base16 + i) : 0.0f;
    }
    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);
    const u8 * srow0 = scales + ((long long) first) * groups + gg;
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      const u32 * cp = (const u32 *) (row0 + (long long) i * halfcols);
      const u32 c0 = cp[0];
      const u32 c1 = cp[1];
      const float sc = live ? ue4m3(srow0[(long long) i * groups]) * ts : 0.0f;
      float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f; float s3 = 0.0f;
      float s4 = 0.0f; float s5 = 0.0f; float s6 = 0.0f; float s7 = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const u32 cw = (k < 4) ? c0 : c1;
        const u8 byte = (u8) ((cw >> ((k & 3) << 3)) & 0xffu);
        const float w0 = tab[byte & 0x0fu];
        const float w1 = tab[byte >> 4];
        const int p = 2 * k;
        s0 += w0 * a0[p] + w1 * a0[p + 1];
        s1 += w0 * a1[p] + w1 * a1[p + 1];
        s2 += w0 * a2[p] + w1 * a2[p + 1];
        s3 += w0 * a3[p] + w1 * a3[p + 1];
        s4 += w0 * a4[p] + w1 * a4[p + 1];
        s5 += w0 * a5[p] + w1 * a5[p + 1];
        s6 += w0 * a6[p] + w1 * a6[p + 1];
        s7 += w0 * a7[p] + w1 * a7[p + 1];
      }
      s0 *= sc; s1 *= sc; s2 *= sc; s3 *= sc;
      s4 *= sc; s5 *= sc; s6 *= sc; s7 *= sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
        s4 += __shfl_down_sync(0xffffffffu, s4, off);
        s5 += __shfl_down_sync(0xffffffffu, s5, off);
        s6 += __shfl_down_sync(0xffffffffu, s6, off);
        s7 += __shfl_down_sync(0xffffffffu, s7, off);
      }
      if (lane == 0) {
        if (chunk == 0) {
          red[i][warp][0] = s0; red[i][warp][1] = s1;
          red[i][warp][2] = s2; red[i][warp][3] = s3;
          red[i][warp][4] = s4; red[i][warp][5] = s5;
          red[i][warp][6] = s6; red[i][warp][7] = s7;
        } else {
          red[i][warp][0] += s0; red[i][warp][1] += s1;
          red[i][warp][2] += s2; red[i][warp][3] += s3;
          red[i][warp][4] += s4; red[i][warp][5] += s5;
          red[i][warp][6] += s6; red[i][warp][7] += s7;
        }
      }
    }
  }
  __syncthreads();
  // Eight threads a row: thread j sums position j over the warps in warp order.
  const int tid = threadIdx.x;
  if (tid < 8) {
    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : ((tid == 3) ? y3 :
                ((tid == 4) ? y4 : ((tid == 5) ? y5 : ((tid == 6) ? y6 : y7))))));
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      float acc = 0.0f;
      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];
      yp[r] = acc;
    }
  }
}

// --- the same eight positions, at two blocks a multiprocessor --------------------------------------
//
// `gemv_nvfp4_k8m` measured 725 us on the 184,025,088-byte tensor: 253,827 MB/s against a card that
// streams 1.79 TB/s, 14%. ptxas accounts for it before any measurement does. On this source, sm_120:
//
//   gemv_nvfp4_k8m   167 registers, 0 spills, 16,448 B smem
//   gemv_nvfp4_k4m    80 registers, 0 spills,  8,256 B smem
//   gemv_nvfp4_k8v    96 registers, 0 spills, 16,448 B smem   (this kernel)
//
// 256 threads x 167 is one block a multiprocessor, so eight warps is all k8m can ever have. The rate
// then follows the bytes a resident warp keeps in flight, and nothing else. Both existing kernels
// agree on that to the digit, because both carry 288 B a warp a row (32 lanes of 8 code bytes, plus
// 32 scale bytes):
//
//   k8m   8 warps x 288 B = 2,304 B a multiprocessor -> 253,827 MB/s   measured
//   k4m  16 warps x 288 B = 4,608 B a multiprocessor ->   528,000 MB/s  measured
//
// twice the bytes in flight, twice the rate: 2.08x measured against 2.00x modelled. Little's law puts
// the same thing the other way round. The codes are 163 MB, past the 92 MB L2, so every row is a DRAM
// read: 1,360 warps x 288 B is 383 KB in flight, which at 253,827 MB/s is 1.51 us of exposed latency a
// warp-iteration, 4,700 cycles at 3.105 GHz. The row loop is `for (i = 0; i < rows_per; ++i)` with a
// runtime bound, so it cannot unroll or double-buffer: one 8-byte load a lane, its whole latency
// exposed, two warps a scheduler to cover it. That is the 725 us -- about 322 warp-instructions a
// lane-row issued once in 4,792 cycles, fifteen cycles of stall each, 13% of the card's issue
// capacity. The kernel is idle waiting, five to seven times over.
//
// It is not the activation gather that limits it. A warp's `__ldg(x0 + base16 + i)` puts its 32 lanes
// 64 B apart, so each load touches 32 sectors of 32 B -- 1,024 B fetched for 128 B used, an 8x
// over-fetch -- which is 128 KiB a warp-chunk and 5.2 GB over this tensor. But the 16 loads of a
// position walk one 64 B line a lane, so all but 32 of those sectors are L1 hits and the 5.2 GB is L2
// traffic at worst. It is also not the 40 shuffles a row nor the join table: 13% issue says so.
//
// Three changes, and the sweep is what says which of them pays:
//
//   * half the activation floats a lane. Positions 0-3 and 4-7 are independent sums -- each partial is
//     scaled by the group's scale and reduced on its own -- so the pass runs twice over the block's
//     rows, four positions at a time, and `a[4][16]` replaces `a0..a7[16]`: 64 floats instead of 128.
//     The codes are then read twice, but the second read is a 32 KB block-chunk that is still in L1
//     or at worst L2, so DRAM traffic does not move.
//   * two rows in flight. Both rows' code words and both scale bytes are loaded before either row's
//     arithmetic starts, which doubles the bytes a warp leaves outstanding for four accumulators.
//     With 96 registers that is two blocks a multiprocessor: 16 warps x 576 B = 9,216 B in flight,
//     four times the old kernel, and 1.51 us of latency stops being the wall.
//   * the scale decode. `ue4m3` is a runtime loop of up to fifteen dependent multiplies, divergent
//     across the warp, called once a row a lane and sitting on the row's critical path. It is now the
//     bit pattern E4M3 already is; checked equal on all 256 byte values. Computing E2M1 instead of
//     reading the sixteen-entry table cost 259 us against 142 in the note above, and this was the same
//     mistake in the other constant.
//
// The first two are exact. A position's sum and a row's sum are independent, so no term is reordered
// and no leaf of the butterfly changes: every output is bit-identical to `gemv_nvfp4_k8m`'s. One
// deviation is exact and worth naming, because getting it wrong is silent: a lane past the last group
// stops zeroing its four activations and is zeroed by its scale instead. A zero scale times a finite
// activation is a zero leaf, the same product the old select produced, and adding a zero leaf to a
// real one is exact. The scale itself must still be the thing zeroed -- the loaded group is clamped to
// a real one, so without the guard that group's weight would be summed a second time and the row
// would be wrong in the first digit, not the last.
//
// Where the numbers say this lands: the weights alone are 103-109 us (184 MB at 1.79 TB/s, or at the
// 1.69 TB/s `read_bench` measured), the issue floor is 97 us for the same ~322 warp-instructions a
// lane-row, and 9,216 B in flight over 1.51 us of latency models 1.04 TB/s, which is 177 us. So
// 150-250 us is the range this was built for. What it will *not* do is threaten the issue floor:
// `s += f0 * a[p] + f1 * a[p + 1]` is a mul, an fma and an add for two multiply-adds, three fifths of
// the tensor's instructions. Writing it as two dependent fmas would cut a lane-row to ~200
// instructions and the floor to ~60 us, but it re-associates each position's sum, so it is not
// bit-exact and is left for a caller who wants it.
//
// What is not done here, deliberately: staging the activations in shared memory. The block's
// activations are already read once a chunk and reused by every row it covers; a shared copy would add
// sixteen LDS a row per position to save nothing, and the warp-specialised version of that -- some
// warps gathering while others stream codes -- leaves the gather warps idle through the streaming,
// which is the same load a quarter of the warps to move the same bytes.

__device__ float ue4m3b(u8 b) {
  // E4M3, bias 7, three mantissa bits, no infinities: exact in the bit pattern, so no loop and no
  // divergence. e == 0 is the subnormal m * 2^-9.
  const u32 e = (u32) ((b >> 3) & 15u);
  const u32 m = (u32) (b & 7u);
  const float mag = (e == 0u) ? ((float) m * 0.001953125f)
                              : __int_as_float((int) (((e + 120u) << 23) | (m << 20)));
  return (b & 0x80u) ? -mag : mag;
}

// k4m's row loop with three register-neutral fixes and its shape untouched.
//
// The measurement that motivates it (`zz_s7h_pipe.blood`): unrolling the row loop four deep raised the
// bytes in flight a warp from 288 to 1152 and came out SLOWER, 450 GB/s against k4m's 530. The unroll
// costs about twelve registers, which takes a 256-thread block from three resident blocks to two, so
// 24 warps of one row became 16 warps of four rows: more bytes in flight and fewer warps to hide
// anything else behind. The in-flight hypothesis was not tested there, it was confounded by occupancy.
//
// This kernel isolates it. One row in flight, 80 registers, three blocks a multiprocessor, 24 warps --
// and only the changes that cost no register worth counting:
//
//   1. The code load is one LDG.64 as a `uint2`, where k4m issues two LDG.32 because a `u32 *` proves
//      only four-byte alignment while the address is eight-byte aligned by construction (`gg << 3`).
//      One scoreboard entry a row instead of two, for the same bytes.
//   2. The scale is decoded by `ue4m3b`, exact in the bit pattern, instead of `ue4m3`'s loop of up to
//      fifteen dependent multiplies that diverges across a warp and sits on the row's critical path.
//      PERFORMANCE.md section 8.9 proved `ue4m3b` exact over all 256 byte values.
//   3. The row three ahead is prefetched into L2. No register destination, so no occupancy query can
//      see it, and on a kernel carrying five to seven times more exposed latency than it hides that is
//      the only lever that does not pay in warps.
//
// If this beats k4m by more than a few percent, load latency is what bounds the kernel and any unroll
// has to buy its in-flight bytes from something other than the register file, such as a staged
// copy into shared memory. If it does not, the row loop is not the bound at all, and the activation
// gather is the next thing to measure rather than the next thing to assume.
//
// Prefetching the next row's weights at a fixed distance is the idea llama.cpp's mul_mat_vec_q takes
// from `mmvq_prefetch_l2`; the source here is ours. Credited in PERFORMANCE.md section 9.
extern "C" __global__ void gemv_nvfp4_k4r(const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  __shared__ float tab_store[16];
  __shared__ float red[32][16][4];
  float * tab = tab_store;
  if (threadIdx.x < 16) {
    int nib = (int) threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long halfcols = (long long) (cols >> 1);
  const int first = row_base + blockIdx.x * rows_per;
  int live_rows = rows - first;
  if (live_rows > rows_per) live_rows = rows_per;
  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {
    const int g = (chunk * warps + warp) * 32 + lane;
    const bool live = g < groups;
    const int gg = live ? g : (groups - 1);
    const int base16 = gg << 4;
    float a0[16];
    float a1[16];
    float a2[16];
    float a3[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;
      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;
      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;
      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;
    }
    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);
    const u8 * srow0 = scales + ((long long) first) * groups + gg;
    for (int i = 0; i < live_rows; ++i) {
      // Three ahead is twelve bytes past nothing: a row is fetched once and the distance only has to
      // be longer than the latency the loop exposes, not as long as the tensor.
      const int ahead = i + 3;
      if (ahead < live_rows) {
        const void * pp = (const void *) (row0 + (long long) ahead * halfcols);
        asm volatile("prefetch.global.L2 [%0];" : : "l"(pp));
      }
      const uint2 cw = __ldg((const uint2 *) (row0 + (long long) i * halfcols));
      const float sc = live ? ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts : 0.0f;
      float s0 = 0.0f;
      float s1 = 0.0f;
      float s2 = 0.0f;
      float s3 = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const u32 cwk = (k < 4) ? cw.x : cw.y;
        const u8 byte = (u8) ((cwk >> ((k & 3) << 3)) & 0xffu);
        const float w0 = tab[byte & 0x0fu];
        const float w1 = tab[byte >> 4];
        const int p = 2 * k;
        s0 += w0 * a0[p] + w1 * a0[p + 1];
        s1 += w0 * a1[p] + w1 * a1[p + 1];
        s2 += w0 * a2[p] + w1 * a2[p + 1];
        s3 += w0 * a3[p] + w1 * a3[p + 1];
      }
      s0 *= sc;
      s1 *= sc;
      s2 *= sc;
      s3 *= sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
      }
      if (lane == 0) {
        if (chunk == 0) {
          red[i][warp][0] = s0;
          red[i][warp][1] = s1;
          red[i][warp][2] = s2;
          red[i][warp][3] = s3;
        } else {
          red[i][warp][0] += s0;
          red[i][warp][1] += s1;
          red[i][warp][2] += s2;
          red[i][warp][3] += s3;
        }
      }
    }
  }
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < 4) {
    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      float acc = 0.0f;
      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];
      yp[r] = acc;
    }
  }
}
// Two positions a pass, two passes a row block: the same product as k4r, and the point of it is the
// register file. k4r holds all four activation vectors live across the whole row loop, which is 64 of its
// 80 registers, and 65536/(80*32) = 25.6 warps is the ceiling that puts it at 24 warps a multiprocessor --
// three resident blocks. That is the number the rate follows: measured 254 GB/s at 8 warps (k8m), 528 at
// 24 (k4m), 600 at 24 with a shorter dependent chain (k4r), and 450 at 16 (k4p, whose unroll bought
// in-flight bytes and spent the warps). Fitting R(W) = 1873*W/(W + 51) to those four points reproduces all
// four and says Wh, not bandwidth, is the whole gap to the card.
//
// So this kernel buys warps instead of depth: half the activations live at a time, 32 registers instead of
// 64, which puts a block near 48 registers and 40 warps in reach. The cost is that a row's codes are read
// once per pass, twice a row block -- paid in L1 and L2, not HBM, since the second pass walks the same
// addresses a few thousand cycles later and a block at rows_per 8 owns 26.6 KB of them.
//
// The reduction order is k4r's exactly, per position: k ascending into one accumulator, the scale, the
// five-level butterfly, the chunk-major accumulate, the join over warps in fixed order. The pass split
// changes which registers hold what and nothing about the arithmetic, so bit parity with k4m is the test.
// Halving the positions a pass and taking two passes is `gemv_nvfp4_k8v`'s own structure, one size down.
extern "C" __global__ void gemv_nvfp4_k4s(const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  __shared__ float tab_store[16];
  __shared__ float red[32][16][4];
  float * tab = tab_store;
  if (threadIdx.x < 16) {
    int nib = (int) threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long halfcols = (long long) (cols >> 1);
  const int first = row_base + blockIdx.x * rows_per;
  int live_rows = rows - first;
  if (live_rows > rows_per) live_rows = rows_per;
  const float * xp[4] = {x0, x1, x2, x3};
  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {
    const int g = (chunk * warps + warp) * 32 + lane;
    const bool live = g < groups;
    const int gg = live ? g : (groups - 1);
    const int base16 = gg << 4;
    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);
    const u8 * srow0 = scales + ((long long) first) * groups + gg;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      float a0[16];
      float a1[16];
      const float4 * q0 = (const float4 *) (xp[half * 2 + 0] + base16);
      const float4 * q1 = (const float4 *) (xp[half * 2 + 1] + base16);
      #pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float4 r0 = __ldg(q0 + v);
        const float4 r1 = __ldg(q1 + v);
        a0[4 * v + 0] = r0.x; a0[4 * v + 1] = r0.y; a0[4 * v + 2] = r0.z; a0[4 * v + 3] = r0.w;
        a1[4 * v + 0] = r1.x; a1[4 * v + 1] = r1.y; a1[4 * v + 2] = r1.z; a1[4 * v + 3] = r1.w;
      }
      for (int i = 0; i < live_rows; ++i) {
        const int ahead = i + 3;
        if (ahead < live_rows) {
          const void * pp = (const void *) (row0 + (long long) ahead * halfcols);
          asm volatile("prefetch.global.L2 [%0];" : : "l"(pp));
        }
        const uint2 cw = __ldg((const uint2 *) (row0 + (long long) i * halfcols));
        const float sc = live ? ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts : 0.0f;
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const u32 cwk = (k < 4) ? cw.x : cw.y;
          const u8 byte = (u8) ((cwk >> ((k & 3) << 3)) & 0xffu);
          const float w0 = tab[byte & 0x0fu];
          const float w1 = tab[byte >> 4];
          const int p = 2 * k;
          s0 += w0 * a0[p] + w1 * a0[p + 1];
          s1 += w0 * a1[p] + w1 * a1[p + 1];
        }
        s0 *= sc;
        s1 *= sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s0 += __shfl_down_sync(0xffffffffu, s0, off);
          s1 += __shfl_down_sync(0xffffffffu, s1, off);
        }
        if (lane == 0) {
          if (chunk == 0) {
            red[i][warp][half * 2 + 0] = s0;
            red[i][warp][half * 2 + 1] = s1;
          } else {
            red[i][warp][half * 2 + 0] += s0;
            red[i][warp][half * 2 + 1] += s1;
          }
        }
      }
    }
  }
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < 4) {
    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      float acc = 0.0f;
      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];
      yp[r] = acc;
    }
  }
}
// The same two-pass split as k4s, with the register budget forced instead of hoped for. `__launch_bounds__
// (256, 4)` caps the kernel at 64 registers, which is four resident blocks and 32 warps where k4r runs 24
// -- below the 40 the fit predicts but above the wall it is stuck against -- and the half loop is rolled
// with two selects so the compiler cannot hoist the second pass's activation loads and hold all four
// vectors live. k4s proved the arithmetic is free to split (bit-identical to k4m) and that the split alone
// is not enough (568.7 GB/s against k4r's 595.0); this asks whether the warps were ever the lever.
//
// Cost if it wins: a row's codes read twice a row block, the tile back in L1. Cost if it loses: the same
// 64-register cap held over a kernel that wanted more, which is how a spill shows up as a slower product.
// The four blocks a multiprocessor bound is also why this kernel wants at most eight warps a block.
extern "C" __global__ __launch_bounds__(256, 4) void gemv_nvfp4_k4t(
                                          const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  __shared__ float tab_store[16];
  __shared__ float red[32][16][4];
  float * tab = tab_store;
  if (threadIdx.x < 16) {
    int nib = (int) threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long halfcols = (long long) (cols >> 1);
  const int first = row_base + blockIdx.x * rows_per;
  int live_rows = rows - first;
  if (live_rows > rows_per) live_rows = rows_per;
  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {
    const int g = (chunk * warps + warp) * 32 + lane;
    const bool live = g < groups;
    const int gg = live ? g : (groups - 1);
    const int base16 = gg << 4;
    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);
    const u8 * srow0 = scales + ((long long) first) * groups + gg;
    // Not unrolled on purpose. With the pass split unrolled, the compiler hoists the second pass's
    // activation loads into the first pass and holds all four vectors live anyway, which is exactly the
    // register budget this kernel exists to avoid: k4s measured 568.7 GB/s against k4r's 595.0, its code
    // read paid twice and its warps unchanged. A rolled loop with two selects keeps 32 floats live.
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      const float * xa = (half == 0) ? x0 : x2;
      const float * xb = (half == 0) ? x1 : x3;
      float a0[16];
      float a1[16];
      const float4 * q0 = (const float4 *) (xa + base16);
      const float4 * q1 = (const float4 *) (xb + base16);
      #pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float4 r0 = __ldg(q0 + v);
        const float4 r1 = __ldg(q1 + v);
        a0[4 * v + 0] = r0.x; a0[4 * v + 1] = r0.y; a0[4 * v + 2] = r0.z; a0[4 * v + 3] = r0.w;
        a1[4 * v + 0] = r1.x; a1[4 * v + 1] = r1.y; a1[4 * v + 2] = r1.z; a1[4 * v + 3] = r1.w;
      }
      for (int i = 0; i < live_rows; ++i) {
        const int ahead = i + 3;
        if (ahead < live_rows) {
          const void * pp = (const void *) (row0 + (long long) ahead * halfcols);
          asm volatile("prefetch.global.L2 [%0];" : : "l"(pp));
        }
        const uint2 cw = __ldg((const uint2 *) (row0 + (long long) i * halfcols));
        const float sc = live ? ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts : 0.0f;
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const u32 cwk = (k < 4) ? cw.x : cw.y;
          const u8 byte = (u8) ((cwk >> ((k & 3) << 3)) & 0xffu);
          const float w0 = tab[byte & 0x0fu];
          const float w1 = tab[byte >> 4];
          const int p = 2 * k;
          s0 += w0 * a0[p] + w1 * a0[p + 1];
          s1 += w0 * a1[p] + w1 * a1[p + 1];
        }
        s0 *= sc;
        s1 *= sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s0 += __shfl_down_sync(0xffffffffu, s0, off);
          s1 += __shfl_down_sync(0xffffffffu, s1, off);
        }
        if (lane == 0) {
          if (chunk == 0) {
            red[i][warp][half * 2 + 0] = s0;
            red[i][warp][half * 2 + 1] = s1;
          } else {
            red[i][warp][half * 2 + 0] += s0;
            red[i][warp][half * 2 + 1] += s1;
          }
        }
      }
    }
  }
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < 4) {
    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      float acc = 0.0f;
      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];
      yp[r] = acc;
    }
  }
}
extern "C" __global__ void gemv_nvfp4_k8v(const u8 * __restrict__ codes,
                                          const u8 * __restrict__ scales,
                                          const float * __restrict__ x0, const float * __restrict__ x1,
                                          const float * __restrict__ x2, const float * __restrict__ x3,
                                          const float * __restrict__ x4, const float * __restrict__ x5,
                                          const float * __restrict__ x6, const float * __restrict__ x7,
                                          float * __restrict__ y0, float * __restrict__ y1,
                                          float * __restrict__ y2, float * __restrict__ y3,
                                          float * __restrict__ y4, float * __restrict__ y5,
                                          float * __restrict__ y6, float * __restrict__ y7,
                                          int rows, int cols, int rows_per, int row_base,
                                          float ts) {
  // A row a per-warp slot, sixteen warps deep, eight positions: 16 KB, the same table and the same
  // fixed warp order at the join as k8m, so a row's sum never depends on how the blocks were
  // scheduled.
  __shared__ float tab_store[16];
  __shared__ float red[32 * 16 * 8];
  float * tab = tab_store;
  if (threadIdx.x < 16) {
    int nib = (int) threadIdx.x;
    float mag = e2m1_magnitude(nib & 7);
    tab[nib] = (nib & 8) ? -mag : mag;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int groups = cols >> 4;
  const long long halfcols = (long long) (cols >> 1);
  const int first = row_base + blockIdx.x * rows_per;
  const float * xp[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {
    const int g = (chunk * warps + warp) * 32 + lane;
    const bool live = g < groups;
    const int gg = live ? g : (groups - 1);
    const int base16 = gg << 4;
    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);
    const u8 * srow0 = scales + ((long long) first) * groups + gg;
    // Two passes, four positions each. The pointers are picked through a constant index because the
    // loop is unrolled, which keeps them in registers; a runtime index would push the array into local
    // memory and cost more than the activation tile it saves.
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      float a0[16];
      float a1[16];
      float a2[16];
      float a3[16];
      // Sixteen floats a position is four 16-byte loads, and lane l's sixteen columns start at 64*l
      // bytes, so a warp-load of one of those is a contiguous 2 KB run instead of sixteen strided
      // sweeps. The base is 16-byte aligned because base16 is a multiple of sixteen floats.
      const float4 * q0 = (const float4 *) (xp[half * 4 + 0] + base16);
      const float4 * q1 = (const float4 *) (xp[half * 4 + 1] + base16);
      const float4 * q2 = (const float4 *) (xp[half * 4 + 2] + base16);
      const float4 * q3 = (const float4 *) (xp[half * 4 + 3] + base16);
      #pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float4 r0 = __ldg(q0 + v);
        const float4 r1 = __ldg(q1 + v);
        const float4 r2 = __ldg(q2 + v);
        const float4 r3 = __ldg(q3 + v);
        a0[4 * v + 0] = r0.x; a0[4 * v + 1] = r0.y; a0[4 * v + 2] = r0.z; a0[4 * v + 3] = r0.w;
        a1[4 * v + 0] = r1.x; a1[4 * v + 1] = r1.y; a1[4 * v + 2] = r1.z; a1[4 * v + 3] = r1.w;
        a2[4 * v + 0] = r2.x; a2[4 * v + 1] = r2.y; a2[4 * v + 2] = r2.z; a2[4 * v + 3] = r2.w;
        a3[4 * v + 0] = r3.x; a3[4 * v + 1] = r3.y; a3[4 * v + 2] = r3.z; a3[4 * v + 3] = r3.w;
      }
      // Rows in pairs: both rows' code words and both scale bytes are in registers before either row's
      // arithmetic begins. An odd `rows_per` loads its last row twice and contributes it once.
      for (int i = 0; i < rows_per; i += 2) {
        const int r = first + i;
        if (r >= rows) break;
        const bool second = (i + 1) < rows_per;
        const int j = second ? (i + 1) : i;
        const u32 * pa = (const u32 *) (row0 + (long long) i * halfcols);
        const u32 * pb = (const u32 *) (row0 + (long long) j * halfcols);
        const u32 c0a = __ldg(pa + 0);
        const u32 c1a = __ldg(pa + 1);
        const u32 c0b = __ldg(pb + 0);
        const u32 c1b = __ldg(pb + 1);
        const float sca = live ? (ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts) : 0.0f;
        const float scb = (second && live)
                              ? (ue4m3b(__ldg(srow0 + (long long) j * groups)) * ts) : 0.0f;
        float s0a = 0.0f, s1a = 0.0f, s2a = 0.0f, s3a = 0.0f;
        float s0b = 0.0f, s1b = 0.0f, s2b = 0.0f, s3b = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const u32 wa = (k < 4) ? c0a : c1a;
          const u32 wb = (k < 4) ? c0b : c1b;
          const u8 ba = (u8) ((wa >> ((k & 3) << 3)) & 0xffu);
          const u8 bb = (u8) ((wb >> ((k & 3) << 3)) & 0xffu);
          const float f0a = tab[ba & 0x0fu];
          const float f1a = tab[ba >> 4];
          const float f0b = tab[bb & 0x0fu];
          const float f1b = tab[bb >> 4];
          const int p = 2 * k;
          s0a += f0a * a0[p] + f1a * a0[p + 1];
          s1a += f0a * a1[p] + f1a * a1[p + 1];
          s2a += f0a * a2[p] + f1a * a2[p + 1];
          s3a += f0a * a3[p] + f1a * a3[p + 1];
          s0b += f0b * a0[p] + f1b * a0[p + 1];
          s1b += f0b * a1[p] + f1b * a1[p + 1];
          s2b += f0b * a2[p] + f1b * a2[p + 1];
          s3b += f0b * a3[p] + f1b * a3[p + 1];
        }
        s0a *= sca; s1a *= sca; s2a *= sca; s3a *= sca;
        s0b *= scb; s1b *= scb; s2b *= scb; s3b *= scb;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s0a += __shfl_down_sync(0xffffffffu, s0a, off);
          s1a += __shfl_down_sync(0xffffffffu, s1a, off);
          s2a += __shfl_down_sync(0xffffffffu, s2a, off);
          s3a += __shfl_down_sync(0xffffffffu, s3a, off);
          s0b += __shfl_down_sync(0xffffffffu, s0b, off);
          s1b += __shfl_down_sync(0xffffffffu, s1b, off);
          s2b += __shfl_down_sync(0xffffffffu, s2b, off);
          s3b += __shfl_down_sync(0xffffffffu, s3b, off);
        }
        if (lane == 0) {
          float * ta = red + (i * 16 + warp) * 8 + half * 4;
          float * tb = red + (j * 16 + warp) * 8 + half * 4;
          if (chunk == 0) {
            ta[0] = s0a; ta[1] = s1a; ta[2] = s2a; ta[3] = s3a;
            if (second) { tb[0] = s0b; tb[1] = s1b; tb[2] = s2b; tb[3] = s3b; }
          } else {
            ta[0] += s0a; ta[1] += s1a; ta[2] += s2a; ta[3] += s3a;
            if (second) { tb[0] += s0b; tb[1] += s1b; tb[2] += s2b; tb[3] += s3b; }
          }
        }
      }
    }
  }
  __syncthreads();
  // Eight threads a row: thread j sums position j over the warps in warp order, as k8m does.
  const int tid = threadIdx.x;
  if (tid < 8) {
    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : ((tid == 3) ? y3 :
                ((tid == 4) ? y4 : ((tid == 5) ? y5 : ((tid == 6) ? y6 : y7))))));
    for (int i = 0; i < rows_per; ++i) {
      const int r = first + i;
      if (r >= rows) break;
      float acc = 0.0f;
      for (int w = 0; w < warps; ++w) acc += red[(i * 16 + w) * 8 + tid];
      yp[r] = acc;
    }
  }
}

// The elementwise work of a layer, moved off the host: a norm, the SwiGLU product, and the residual
// add. Each was 6656 or 19968 values a layer on the wrong side of the bus, and measured at 42.5 ms a
// token against the products' 18.8 ms, which is why they are here.
extern "C" __global__ void elem_norm(const float * __restrict__ src, const float * __restrict__ w,
                                     float * __restrict__ dst, int n, float eps) {
  // `1 / sqrt(mean(v^2) + eps)`, the epsilon inside the root, then the centred weight.
  __shared__ float red[32];
  const int stride = blockDim.x * gridDim.x;
  float sumsq = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  __shared__ unsigned count;
  __shared__ float total;
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];
    total = t;
    count = gridDim.x;
    atomicAdd(&count, 0u);
  }
  __syncthreads();
  const float inv = rsqrtf(total / (float) n + eps);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[i]);
  }
}

// `silu(g) * u`, the SwiGLU gate, 19968 values a layer.
extern "C" __global__ void elem_silu(const float * __restrict__ g, const float * __restrict__ u,
                                     float * __restrict__ dst, int n) {
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = g[i];
    dst[i] = (v / (1.0f + __expf(-v))) * u[i];
  }
}

// `x += y`, the residual.
extern "C" __global__ void elem_add(float * __restrict__ x, const float * __restrict__ y, int n) {
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += y[i];
}

// --- the resident decode path ------------------------------------------------------------------
// These five kernels exist so that a decode step never leaves the card. What they replace, and what each
// of those round trips measured at, is in speed_probe.blood and HANDOFF.md.

// dst = src * (1/sqrt(mean(src^2) + eps)) * w[woff ..], with w == 0 for a weightless norm. One block: the
// sum needs a block reduction, so it cannot be a grid without a second kernel between them. `src` may be
// `dst`: every read of src completes before the first write.
extern "C" __global__ void res_norm(const float * __restrict__ src, const float * __restrict__ w,
                                    float * __restrict__ dst, long long woff, int n, float eps) {
  __shared__ float red[32];
  __shared__ float total;
  const int stride = blockDim.x * gridDim.x;
  float sumsq = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];
    total = t;
  }
  __syncthreads();
  const float inv = rsqrtf(total / (float) n + eps);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[woff + i]);
  }
}

// The four lanes through one launch: `blockIdx.z` is the lane, so each lane's reduction runs
// with the same single-block, 1024-thread mapping `res_norm` used and the arithmetic is
// bit-identical to four separate calls. `kv_attend_dev4` batches the attention the same way.
extern "C" __global__ void res_norm4(const float * __restrict__ s0, const float * __restrict__ s1,
                                      const float * __restrict__ s2, const float * __restrict__ s3,
                                      const float * __restrict__ w0, const float * __restrict__ w1,
                                      const float * __restrict__ w2, const float * __restrict__ w3,
                                      float * __restrict__ d0, float * __restrict__ d1,
                                      float * __restrict__ d2, float * __restrict__ d3,
                                      long long woff, int n, float eps) {
  __shared__ float red[32];
  __shared__ float total;
  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : s3;
  const float * w = (z == 0) ? w0 : (z == 1) ? w1 : (z == 2) ? w2 : w3;
  float * dst = (z == 0) ? d0 : (z == 1) ? d1 : (z == 2) ? d2 : d3;
  float sumsq = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];
    total = t;
  }
  __syncthreads();
  const float inv = rsqrtf(total / (float) n + eps);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[woff + i]);
  }
}

// The four-lane elementwise kernels (PERFORMANCE.md 8.35): the same bodies as the
// single-lane kernels with `blockIdx.z` the lane. Each lane keeps its kernel's exact
// grid.x x blockDim.x mapping, so every lane's result is bit-identical to its own call.
extern "C" __global__ void elem_add4(float * __restrict__ x0, float * __restrict__ x1,
                                     float * __restrict__ x2, float * __restrict__ x3,
                                     const float * __restrict__ y0, const float * __restrict__ y1,
                                     const float * __restrict__ y2, const float * __restrict__ y3,
                                     int n) {
  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  float * x = (z == 0) ? x0 : (z == 1) ? x1 : (z == 2) ? x2 : x3;
  const float * y = (z == 0) ? y0 : (z == 1) ? y1 : (z == 2) ? y2 : y3;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += y[i];
}

extern "C" __global__ void elem_silu4(const float * __restrict__ g0, const float * __restrict__ g1,
                                       const float * __restrict__ g2, const float * __restrict__ g3,
                                       const float * __restrict__ u0, const float * __restrict__ u1,
                                       const float * __restrict__ u2, const float * __restrict__ u3,
                                       float * __restrict__ dst0, float * __restrict__ dst1,
                                       float * __restrict__ dst2, float * __restrict__ dst3,
                                       int n) {
  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  const float * g = (z == 0) ? g0 : (z == 1) ? g1 : (z == 2) ? g2 : g3;
  const float * u = (z == 0) ? u0 : (z == 1) ? u1 : (z == 2) ? u2 : u3;
  float * dst = (z == 0) ? dst0 : (z == 1) ? dst1 : (z == 2) ? dst2 : dst3;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = g[i];
    dst[i] = (v / (1.0f + __expf(-v))) * u[i];
  }
}

extern "C" __global__ void res_gate4(float * __restrict__ o0, float * __restrict__ o1,
                                    float * __restrict__ o2, float * __restrict__ o3,
                                    const float * __restrict__ s0, const float * __restrict__ s1,
                                    const float * __restrict__ s2, const float * __restrict__ s3,
                                    long long goff, int n) {
  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  float * out = (z == 0) ? o0 : (z == 1) ? o1 : (z == 2) ? o2 : o3;
  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : s3;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float g = src[goff + i];
    out[i] = out[i] * (1.0f / (1.0f + __expf(-g)));
  }
}

extern "C" __global__ void res_copy4(float * __restrict__ d0, float * __restrict__ d1,
                                    float * __restrict__ d2, float * __restrict__ d3,
                                    long long doff,
                                    const float * __restrict__ s0, const float * __restrict__ s1,
                                    const float * __restrict__ s2, const float * __restrict__ s3,
                                    long long soff, int n) {
  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  float * dst = (z == 0) ? d0 : (z == 1) ? d1 : (z == 2) ? d2 : d3;
  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : s3;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];
}

extern "C" __global__ void res_qk4(float * __restrict__ q0, float * __restrict__ q1,
                                   float * __restrict__ q2, float * __restrict__ q3,
                                   float * __restrict__ k0, float * __restrict__ k1,
                                   float * __restrict__ k2, float * __restrict__ k3,
                                   const float * __restrict__ src0, const float * __restrict__ src1,
                                   const float * __restrict__ src2, const float * __restrict__ src3,
                                   long long koff, float qscale,
                                   const float * __restrict__ cos0, const float * __restrict__ cos1,
                                   const float * __restrict__ cos2, const float * __restrict__ cos3,
                                   const float * __restrict__ sin0, const float * __restrict__ sin1,
                                   const float * __restrict__ sin2, const float * __restrict__ sin3,
                                   int dim, int nq, int nk, int rope, float eps) {
  __shared__ float red[32];
  __shared__ float inv;
  const int z = blockIdx.z;
  float * q = (z == 0) ? q0 : (z == 1) ? q1 : (z == 2) ? q2 : q3;
  float * k = (z == 0) ? k0 : (z == 1) ? k1 : (z == 2) ? k2 : k3;
  const float * src = (z == 0) ? src0 : (z == 1) ? src1 : (z == 2) ? src2 : src3;
  const float * cos = (z == 0) ? cos0 : (z == 1) ? cos1 : (z == 2) ? cos2 : cos3;
  const float * sin = (z == 0) ? sin0 : (z == 1) ? sin1 : (z == 2) ? sin2 : sin3;
  const int blk = blockIdx.x;
  const int isq = blk < nq;
  const int h = isq ? blk : (blk - nq);
  if (!isq && h >= nk) return;
  const float * row = src + (isq ? (long long) h * dim : koff + (long long) h * dim);
  float * dst = isq ? (q + (long long) h * dim) : (k + (long long) h * dim);
  float sumsq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += row[i] * row[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];
    inv = rsqrtf(t / (float) dim + eps);
  }
  __syncthreads();
  const float sc = inv * (isq ? qscale : 1.0f);
  if (rope == 0) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = row[i] * sc;
    return;
  }
  const int half = dim >> 1;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float a = row[i] * sc;
    const float b = row[i + half] * sc;
    dst[i] = a * cos[i] - b * sin[i];
    dst[i + half] = b * cos[i] + a * sin[i];
  }
}

// One block a head: the first `nq` blocks norm, scale and rotate a query head, the next `nk` a key head.
// `src` holds q | gate | k | v by rows, so the key heads start at `koff`. The rotation is rotate-half, the
// convention `rope_rotate_tab` uses: `cos[i]` and `sin[i]` turn `(i, i + dim/2)`.
extern "C" __global__ void res_qk(float * __restrict__ q, float * __restrict__ k,
                                  const float * __restrict__ src, long long koff, float qscale,
                                  const float * __restrict__ cos, const float * __restrict__ sin,
                                  int dim, int nq, int nk, int rope, float eps) {
  __shared__ float red[32];
  __shared__ float inv;
  const int blk = blockIdx.x;
  const int isq = blk < nq;
  const int h = isq ? blk : (blk - nq);
  if (!isq && h >= nk) return;
  const float * row = src + (isq ? (long long) h * dim : koff + (long long) h * dim);
  float * dst = isq ? (q + (long long) h * dim) : (k + (long long) h * dim);
  float sumsq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += row[i] * row[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];
    inv = rsqrtf(t / (float) dim + eps);
  }
  __syncthreads();
  const float sc = inv * (isq ? qscale : 1.0f);
  if (rope == 0) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = row[i] * sc;
    return;
  }
  const int half = dim >> 1;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float a = row[i] * sc;
    const float b = row[i + half] * sc;
    dst[i] = a * cos[i] - b * sin[i];
    dst[i + half] = b * cos[i] + a * sin[i];
  }
}

// out[i] *= sigmoid(src[goff + i]): the per-channel gate the attention output is multiplied by, read
// straight out of the fused projection's gate rows.
extern "C" __global__ void res_gate(float * __restrict__ out, const float * __restrict__ src,
                                    long long goff, int n) {
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float g = src[goff + i];
    out[i] = out[i] * (1.0f / (1.0f + __expf(-g)));
  }
}

// dst[doff + i] = src[soff + i], which the value rows need: `kv_put` wants k and v adjacent.
extern "C" __global__ void res_copy(float * __restrict__ dst, long long doff,
                                    const float * __restrict__ src, long long soff, int n) {
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];
}

// One LoRA projection, fused: y[yoff + r] += scale * sum_i b[r*rank+i] * (gate[goff+i] * sum_c a[i*k+c] * x[c]).
// A warp a rank channel for the first product and every thread over the output rows for the second, so one
// launch stands in for two matvecs and four round trips. The rank channels are multiplied by their gate
// before the second product, which is where the gate belongs: multiplying the finished delta is a different
// function whenever the channels differ, and glimmer_loop.blood's test pins that.
extern "C" __global__ void res_lora(float * __restrict__ y, const float * __restrict__ x,
                                    const float * __restrict__ a, const float * __restrict__ b,
                                    const float * __restrict__ gate, long long goff, int k, int rank,
                                    int out, long long yoff, float scale) {
  __shared__ float h[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (warp < rank) {
    const float * row = a + (long long) warp * k;
    float acc = 0.0f;
    for (int c = lane; c < k; c += 32) acc += row[c] * x[c];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) h[warp] = acc * gate[goff + warp];
  }
  __syncthreads();
  for (int r = threadIdx.x; r < out; r += blockDim.x) {
    const float * brow = b + (long long) r * rank;
    float s = 0.0f;
    for (int i = 0; i < rank; ++i) s += brow[i] * h[i];
    y[yoff + r] += scale * s;
  }
}
// --- the LoRA pair, split so that neither phase runs on one SM ---------------------------------------
// The single-launch version below reads `a` -- 425 KB for the ffn projections -- on one block, which is
// one SM, and a measured 52 us a projection: 5.8 ms of a 28 ms token across the core's sixteen layers.
// These two launches share the work across the card and cost 2.4 us of launch each instead.

extern "C" __global__ void res_lora_a(float * __restrict__ h, const float * __restrict__ x,
                                      const float * __restrict__ a, const float * __restrict__ gate,
                                      long long goff, int k, int rank) {
  __shared__ float red[32];
  const int i = blockIdx.x;
  if (i >= rank) return;
  const float * row = a + (long long)i * k;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
    h[i] = t * gate[goff + i];
  }
}

// `y[yoff + r] += scale * sum_i b[r*rank+i] * h[i]`, an output row a thread.
extern "C" __global__ void res_lora_b(float * __restrict__ y, const float * __restrict__ h,
                                      const float * __restrict__ b, int rank, int out,
                                      long long yoff, float scale) {
  const int stride = blockDim.x * gridDim.x;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < out; r += stride) {
    const float * brow = b + (long long)r * rank;
    float s = 0.0f;
    for (int i = 0; i < rank; ++i) s += brow[i] * h[i];
    y[yoff + r] += scale * s;
  }
}

// --- a group of projections in one launch ---------------------------------------------------------
// A launch here costs 6.6 us of critical path and the arithmetic it carries is a few hundred thousand
// multiply-adds, so the pair for seven projections is fourteen launches and 96 us of nothing. The q, k and
// v adapters share their input and their rank, and so do gate and up, so each group is one launch for the
// first half of the pair and one for the second. The rank channels of a group sit at `slot * rank`.
extern "C" __global__ void res_lora_a3(float * __restrict__ h, const float * __restrict__ x,
                                       const float * __restrict__ a0, const float * __restrict__ a1,
                                       const float * __restrict__ a2, const float * __restrict__ gate,
                                       long long goff, int k, int rank) {
  __shared__ float red[32];
  const int slot = blockIdx.x / rank;
  const int i = blockIdx.x - slot * rank;
  const float * a = slot == 0 ? a0 : (slot == 1 ? a1 : a2);
  const float * row = a + (long long) i * k;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
    const int j = slot * rank + i;
    h[j] = t * gate[goff + j];
  }
}
extern "C" __global__ void res_lora_b3(float * __restrict__ y, const float * __restrict__ h,
                                       const float * __restrict__ b0, const float * __restrict__ b1,
                                       const float * __restrict__ b2, int rank, int out0, int out1,
                                       int out2, long long yoff0, long long yoff1, long long yoff2,
                                       int per, float scale) {
  const int slot = blockIdx.x / per;
  const int blk = blockIdx.x - slot * per;
  const int out = slot == 0 ? out0 : (slot == 1 ? out1 : out2);
  const float * b = slot == 0 ? b0 : (slot == 1 ? b1 : b2);
  const long long yoff = slot == 0 ? yoff0 : (slot == 1 ? yoff1 : yoff2);
  const float * hs = h + slot * rank;
  const int stride = blockDim.x * per;
  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {
    const float * brow = b + (long long) r * rank;
    float s = 0.0f;
    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];
    y[yoff + r] += scale * s;
  }
}
extern "C" __global__ void res_lora_a2(float * __restrict__ h, const float * __restrict__ x,
                                       const float * __restrict__ a0, const float * __restrict__ a1,
                                       const float * __restrict__ gate, long long goff, int k, int rank) {
  __shared__ float red[32];
  const int slot = blockIdx.x / rank;
  const int i = blockIdx.x - slot * rank;
  const float * a = slot == 0 ? a0 : a1;
  const float * row = a + (long long) i * k;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
    const int j = slot * rank + i;
    h[j] = t * gate[goff + j];
  }
}
extern "C" __global__ void res_lora_b2(float * __restrict__ y0, float * __restrict__ y1,
                                       const float * __restrict__ h, const float * __restrict__ b0,
                                       const float * __restrict__ b1, int rank, int out, int per,
                                       long long yoff, float scale) {
  const int slot = blockIdx.x / per;
  const int blk = blockIdx.x - slot * per;
  float * y = slot == 0 ? y0 : y1;
  const float * b = slot == 0 ? b0 : b1;
  const float * hs = h + slot * rank;
  const int stride = blockDim.x * per;
  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {
    const float * brow = b + (long long) r * rank;
    float s = 0.0f;
    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];
    y[yoff + r] += scale * s;
  }
}
// `dst[i] = cap * tanh(src[i] * mult / cap)`, the head's softcap. It was a loop over 202112 values on the
// host, which is 1.3 ms of a 2.07 ms head.
extern "C" __global__ void res_softcap(float * __restrict__ dst, const float * __restrict__ src, int n,
                                       float mult, float cap) {
  const int stride = blockDim.x * gridDim.x;
  const float k = mult / cap;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = cap * tanhf(src[i] * k);
  }
}

#define WG_POS 8            // batch positions through one weight read
#define WG_CHUNK 256        // staged dims a chunk (16 k-tiles)
#define WG_RPB 64           // rows a block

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

// The four-lane decode variant: the same tiles as gemm_nvfp4_m with four live M rows (the
// four lanes) and twelve dead ones, which cost nothing in a memory-bound kernel. The
// staging map is untouched -- x slots four to seven re-read lane xp4, so the dead rows
// carry real data that the store, masked to four positions, never writes out.
extern "C" __global__ __launch_bounds__(1024) void gemm_nvfp4_k4(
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
  const int xp4 = s_xp & 3;             // four lanes live; slots four to seven re-read lane xp4
  const float * xsrc = (xp4 == 0) ? x0 : (xp4 == 1) ? x1 : (xp4 == 2) ? x2 : x3;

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
  if (tid < 256) {
    const int o_nt = tid >> 5;
    const int o_pos = (tid >> 3) & 3;
    const int o_row = tid & 7;
    const int row = first + o_nt * 8 + o_row;
    if (row < rows) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : y3;
      yp[row] = v;
    }
  }
}

// The tensor-tile TMA staging of the weight GEMM (PERFORMANCE.md 8.31): the same tiles,
// tables, fragments and mma order as gemm_nvfp4_m, with the staging on the bulk engine -- one
// cp.async.bulk.tensor.2d a chunk for the codes tile (tensormap over the [rows, halfcols] UINT8
// tensor, box {128,64}, SWIZZLE_128B), 16 one-dimensional 512 B copies for the pre-split
// activations, scales per-thread raw bytes stored one chunk ahead, one __syncthreads a chunk.
#define WT_SCAROW 17            // raw u8 scale row, as WG_SCAROW
#define WT_XROW 264             // 528 B, 16-aligned, banks spread in u32 words
// The activation pre-split of the TMA-staged GEMM (8.31): the f32 -> f16 hi/lo halves of
// all eight positions, once per GEMM call, chunk-major [chunk][pos][256], with zeros past the
// live columns so the bulk copies of a tail chunk carry no garbage into the dot.
extern "C" __global__ void x_split8(const float * __restrict__ x0, const float * __restrict__ x1,
                                    const float * __restrict__ x2, const float * __restrict__ x3,
                                    const float * __restrict__ x4, const float * __restrict__ x5,
                                    const float * __restrict__ x6, const float * __restrict__ x7,
                                    u16 * __restrict__ xh, u16 * __restrict__ xl, int cols) {
  const int c = blockIdx.x;
  const int d = (c << 8) + threadIdx.x;
  const bool live = d < cols;
  const float * xp[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
  for (int p = 0; p < 8; ++p) {
    const float v = live ? __ldg(xp[p] + d) : 0.0f;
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
    int rows, int cols, float ts, int live) {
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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}

// ---- N-stage sweep variants (design B: original shape, N buffers) ----

extern "C" __global__ void x_split8p(const float * __restrict__ x0, const float * __restrict__ x1,
                                    const float * __restrict__ x2, const float * __restrict__ x3,
                                    const float * __restrict__ x4, const float * __restrict__ x5,
                                    const float * __restrict__ x6, const float * __restrict__ x7,
                                    u16 * __restrict__ xh, u16 * __restrict__ xl, int cols) {
  const int c = blockIdx.x;
  const int d = (c << 8) + threadIdx.x;
  const bool live = d < cols;
  const float * xp[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
  for (int p = 0; p < 8; ++p) {
    const float v = live ? __ldg(xp[p] + d) : 0.0f;
    const unsigned short h = w_f16(v);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    const long long i = (((long long) c << 3) + p) * 264 + threadIdx.x;
    xh[i] = h;
    xl[i] = w_f16(v - f);
  }
}


extern "C" __global__ void x_split8i(const float * __restrict__ x0,
                                    const float * __restrict__ x1,
                                    const float * __restrict__ x2,
                                    const float * __restrict__ x3,
                                    const float * __restrict__ x4,
                                    const float * __restrict__ x5,
                                    const float * __restrict__ x6,
                                    const float * __restrict__ x7,
                                    u32 * __restrict__ xw, int cols) {
  const int c = blockIdx.x;
  const int d = (c << 8) + threadIdx.x;
  const bool live = d < cols;
  const float * xp[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
  const int kt = threadIdx.x >> 4;
  const int dw = threadIdx.x & 15;
  const int t4 = (dw & 7) >> 1;
  const int slot = (dw >> 3) & 1;
  const int half = dw & 1;
  for (int p = 0; p < 8; ++p) {
    const float v = live ? __ldg(xp[p] + d) : 0.0f;
    const unsigned short h = w_f16(v);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    const unsigned short l = w_f16(v - f);
    const long long base32 = (((long long) c << 3) + p) * 272 + (kt << 4) + (t4 << 2) + slot;
    unsigned short * dh = (unsigned short *) (xw + base32);
    dh[half] = h;
    unsigned short * dl = (unsigned short *) (xw + base32 + 2);
    dl[half] = l;
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_q(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
    slut[tid] = w_f16(ue4m3((u8) tid));
  }
  unsigned long long sc_s, sxh_s, sxl_s, m_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sc_s) : "l"((unsigned long long) &scode[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxh_s) : "l"((unsigned long long) &sxh[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxl_s) : "l"((unsigned long long) &sxl[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));

  // f16 high bytes of the e2m1 magnitudes {0,.5,1,1.5,2,3,4,6}: the PRMT pool
  const u32 mag_a = 0x3E3C3800u;
  const u32 mag_b = 0x46444240u;
  const int s_sr = tid >> 4;
  const int s_sg = tid & 15;
  u32 sreg;
  #define WQ_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WQ_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WQ_COPIES(c) do { \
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

  #define WQ_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WQ_EXPECT(0);
  }
  __syncthreads();
  WQ_COPIES(0);
  WQ_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WQ_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WQ_WAIT(buf, (c >> 1) & 1);
    WQ_EXPECT(c + 1);
    __syncthreads();
    WQ_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WQ_SLOAD(c + 2);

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
        const u8 q0 = scode[buf][sw + inu0];
        const u8 q1 = scode[buf][sw + inu1];
        u32 t0, t1, t2, t3;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t0) : "r"(mag_a), "r"(mag_b), "r"((u32)(q0 & 7)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t1) : "r"(mag_a), "r"(mag_b), "r"((u32)((q0 >> 4) & 7)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t2) : "r"(mag_a), "r"(mag_b), "r"((u32)(q1 & 7)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t3) : "r"(mag_a), "r"(mag_b), "r"((u32)((q1 >> 4) & 7)));
        const u32 c0 = (((u32)(q0 & 8)) << 12) | ((t0 & 0xFFu) << 8)
                     | (((u32)(q0 & 0x80u)) << 24) | ((t1 & 0xFFu) << 24);
        const u32 c1 = (((u32)(q1 & 8)) << 12) | ((t2 & 0xFFu) << 8)
                     | (((u32)(q1 & 0x80u)) << 24) | ((t3 & 0xFFu) << 24);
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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_x(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  #define WX_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WX_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(8192)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WX_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                   " [%0], [%1, {%3, %2}], [%4];" \
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                      "l"((unsigned long long) tm_codes), "r"(first), \
                      "r"(cc << 7), "l"(md) : "memory"); \
    } \
  } while (0)

  #define WX_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WX_EXPECT(0);
  }
  __syncthreads();
  WX_COPIES(0);
  WX_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WX_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WX_WAIT(buf, (c >> 1) & 1);
    WX_EXPECT(c + 1);
    __syncthreads();
    WX_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WX_SLOAD(c + 2);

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
    const u32 * xhp = (const u32 *) (xh + (((long long) c << 3) + g4) * 256);
    const u32 * xlp = (const u32 *) (xl + (((long long) c << 3) + g4) * 256);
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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_z(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  #define WZ_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WZ_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WZ_COPIES(c) do { \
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

  #define WZ_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WZ_EXPECT(0);
  }
  __syncthreads();
  WZ_COPIES(0);
  WZ_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WZ_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WZ_WAIT(buf, (c >> 1) & 1);
    WZ_EXPECT(c + 1);
    __syncthreads();
    WZ_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WZ_SLOAD(c + 2);

    d0 += (float) scode[buf][((nt << 3) + g4) * 128 + kh]
         + (float) sxh[buf][g4 * WT_XROW + kh];
  }

  red[kh][nt][g4][t4 * 2] = d0;
  red[kh][nt][g4][t4 * 2 + 1] = d1;
  __syncthreads();
  if (tid < 512) {
    const int o_nt = tid >> 6;
    const int o_pos = (tid >> 3) & 7;
    const int o_row = tid & 7;
    const int row = first + o_nt * 8 + o_row;
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_w(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  #define WW_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WW_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(8192 + 2 * (WG_POS * WT_XROW * 2))); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  // one codes tile + one padded x tile a half: three bulk ops a chunk
  #define WW_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                   " [%0], [%1, {%3, %2}], [%4];" \
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                      "l"((unsigned long long) tm_codes), "r"(first), \
                      "r"(cc << 7), "l"(md) : "memory"); \
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "l"(sxh_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL)), \
                      "l"((unsigned long long)(xh + (long long) cc * (8 * WT_XROW))), \
                      "r"(WG_POS * WT_XROW * 2), "l"(md) : "memory"); \
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "l"(sxl_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL)), \
                      "l"((unsigned long long)(xl + (long long) cc * (8 * WT_XROW))), \
                      "r"(WG_POS * WT_XROW * 2), "l"(md) : "memory"); \
    } \
  } while (0)

  #define WW_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WW_EXPECT(0);
  }
  __syncthreads();
  WW_COPIES(0);
  WW_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WW_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WW_WAIT(buf, (c >> 1) & 1);
    WW_EXPECT(c + 1);
    __syncthreads();
    WW_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WW_SLOAD(c + 2);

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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_m(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  #define WM_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WM_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WM_COPIES(c) do { \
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

  #define WM_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WM_EXPECT(0);
  }
  __syncthreads();
  WM_COPIES(0);
  WM_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WM_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WM_WAIT(buf, (c >> 1) & 1);
    WM_EXPECT(c + 1);
    __syncthreads();
    WM_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WM_SLOAD(c + 2);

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
        const u32 c0 = 0x3C3C3C3Cu;
        const u32 c1 = 0x3C3C3C3Cu;
        const u16 sc = (u16) (0x3800 + kt);
        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb0[j]) : "r"(c0), "r"(sc2));
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb1[j]) : "r"(c1), "r"(sc2));
        blive |= (1u << j);
      }
    }
    const u32 xh0 = 0x3C003C00u;
    const u32 xh2 = 0x3C003C00u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(blive & (1u << j))) break;
      const int kt = kh + 4 * j;
      const int w2 = (kt << 3) + t4;
      const u32 a0h = xh0;
      const u32 a2h = xh2;
      const u32 a0l = 0u;
      const u32 a2l = 0u;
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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_u(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  __shared__ __align__(16) u32 sxhl[2][2176];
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
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxh_s) : "l"((unsigned long long) &sxhl[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));

  const int s_sr = tid >> 4;
  const int s_sg = tid & 15;
  u32 sreg;
  #define WU_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WU_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(8192 + 8704)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WU_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                   " [%0], [%1, {%3, %2}], [%4];" \
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                      "l"((unsigned long long) tm_codes), "r"(first), \
                      "r"(cc << 7), "l"(md) : "memory"); \
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "l"(sxh_s + (bf ? 8704ULL : 0ULL)), \
                      "l"((unsigned long long)(xh + (long long) cc * 4352)), \
                      "r"(8704), "l"(md) : "memory"); \
    } \
  } while (0)

  #define WU_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WU_EXPECT(0);
  }
  __syncthreads();
  WU_COPIES(0);
  WU_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WU_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WU_WAIT(buf, (c >> 1) & 1);
    WU_EXPECT(c + 1);
    __syncthreads();
    WU_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WU_SLOAD(c + 2);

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
    const u32 * xbase = (const u32 *) (sxhl[buf]) + g4 * 272;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(blive & (1u << j))) break;
      const int kt = kh + 4 * j;
      const uint4 xv = *(const uint4 *) (xbase + (kt << 4) + (t4 << 2));
      const u32 a0h = xv.x;
      const u32 a2h = xv.y;
      const u32 a0l = xv.z;
      const u32 a2l = xv.w;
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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_n2(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  #define WS2_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WS2_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc % 2) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WS2_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid < 17) { \
      const int bf = cc % 2; \
      const unsigned long long md = m_s + (bf << 3); \
      if (tid == 0) { \
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                     " [%0], [%1, {%3, %2}], [%4];" \
                     :: "l"(sc_s + (unsigned long long) bf * (WG_RPB * 128)), \
                        "l"((unsigned long long) tm_codes), "r"(first), \
                        "r"(cc << 7), "l"(md) : "memory"); \
      } else if (tid < 9) { \
        const u16 * src = xh + (((long long) cc << 3) + (tid - 1)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxh_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 1) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } else { \
        const u16 * src = xl + (((long long) cc << 3) + (tid - 9)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxl_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 9) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } \
    } \
  } while (0)

  #define WS2_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    for (int i = 0; i < 2; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + ((unsigned long long) i << 3)));
    for (int k = 0; k < 1; ++k)
      WS2_EXPECT(k);
  }
  __syncthreads();
  for (int k = 0; k < 1; ++k)
    WS2_COPIES(k);
  for (int k = 0; k < 1; ++k) {
    WS2_SLOAD(k);
    sscale8[k % 2][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  }
  WS2_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c % 2;
    WS2_WAIT(buf, (c / 2) & 1);
    WS2_EXPECT(c + 1);
    __syncthreads();
    WS2_COPIES(c + 1);
    sscale8[(c + 1) % 2][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WS2_SLOAD(c + 2);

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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_n3(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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

  __shared__ __align__(1024) u8 scode[3][WG_RPB * 128];
  __shared__ u8 sscale8[3][WG_RPB * WT_SCAROW];
  __shared__ u16 sxh[3][WG_POS * WT_XROW];
  __shared__ u16 sxl[3][WG_POS * WT_XROW];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[3];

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
  #define WS3_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WS3_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc % 3) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WS3_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid < 17) { \
      const int bf = cc % 3; \
      const unsigned long long md = m_s + (bf << 3); \
      if (tid == 0) { \
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                     " [%0], [%1, {%3, %2}], [%4];" \
                     :: "l"(sc_s + (unsigned long long) bf * (WG_RPB * 128)), \
                        "l"((unsigned long long) tm_codes), "r"(first), \
                        "r"(cc << 7), "l"(md) : "memory"); \
      } else if (tid < 9) { \
        const u16 * src = xh + (((long long) cc << 3) + (tid - 1)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxh_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 1) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } else { \
        const u16 * src = xl + (((long long) cc << 3) + (tid - 9)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxl_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 9) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } \
    } \
  } while (0)

  #define WS3_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    for (int i = 0; i < 3; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + ((unsigned long long) i << 3)));
    for (int k = 0; k < 2; ++k)
      WS3_EXPECT(k);
  }
  __syncthreads();
  for (int k = 0; k < 2; ++k)
    WS3_COPIES(k);
  for (int k = 0; k < 2; ++k) {
    WS3_SLOAD(k);
    sscale8[k % 3][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  }
  WS3_SLOAD(2);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c % 3;
    WS3_WAIT(buf, (c / 3) & 1);
    WS3_EXPECT(c + 2);
    __syncthreads();
    WS3_COPIES(c + 2);
    sscale8[(c + 2) % 3][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WS3_SLOAD(c + 3);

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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_n4(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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

  __shared__ __align__(1024) u8 scode[4][WG_RPB * 128];
  __shared__ u8 sscale8[4][WG_RPB * WT_SCAROW];
  __shared__ u16 sxh[4][WG_POS * WT_XROW];
  __shared__ u16 sxl[4][WG_POS * WT_XROW];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[4];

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
  #define WS4_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WS4_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc % 4) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WS4_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid < 17) { \
      const int bf = cc % 4; \
      const unsigned long long md = m_s + (bf << 3); \
      if (tid == 0) { \
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                     " [%0], [%1, {%3, %2}], [%4];" \
                     :: "l"(sc_s + (unsigned long long) bf * (WG_RPB * 128)), \
                        "l"((unsigned long long) tm_codes), "r"(first), \
                        "r"(cc << 7), "l"(md) : "memory"); \
      } else if (tid < 9) { \
        const u16 * src = xh + (((long long) cc << 3) + (tid - 1)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxh_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 1) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } else { \
        const u16 * src = xl + (((long long) cc << 3) + (tid - 9)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxl_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 9) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } \
    } \
  } while (0)

  #define WS4_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    for (int i = 0; i < 4; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + ((unsigned long long) i << 3)));
    for (int k = 0; k < 3; ++k)
      WS4_EXPECT(k);
  }
  __syncthreads();
  for (int k = 0; k < 3; ++k)
    WS4_COPIES(k);
  for (int k = 0; k < 3; ++k) {
    WS4_SLOAD(k);
    sscale8[k % 4][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  }
  WS4_SLOAD(3);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c % 4;
    WS4_WAIT(buf, (c / 4) & 1);
    WS4_EXPECT(c + 3);
    __syncthreads();
    WS4_COPIES(c + 3);
    sscale8[(c + 3) % 4][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WS4_SLOAD(c + 4);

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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_n5(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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

  __shared__ __align__(1024) u8 scode[5][WG_RPB * 128];
  __shared__ u8 sscale8[5][WG_RPB * WT_SCAROW];
  __shared__ u16 sxh[5][WG_POS * WT_XROW];
  __shared__ u16 sxl[5][WG_POS * WT_XROW];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[5];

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
  #define WS5_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WS5_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc % 5) << 3)), "r"(16384)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WS5_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid < 17) { \
      const int bf = cc % 5; \
      const unsigned long long md = m_s + (bf << 3); \
      if (tid == 0) { \
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                     " [%0], [%1, {%3, %2}], [%4];" \
                     :: "l"(sc_s + (unsigned long long) bf * (WG_RPB * 128)), \
                        "l"((unsigned long long) tm_codes), "r"(first), \
                        "r"(cc << 7), "l"(md) : "memory"); \
      } else if (tid < 9) { \
        const u16 * src = xh + (((long long) cc << 3) + (tid - 1)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxh_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 1) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } else { \
        const u16 * src = xl + (((long long) cc << 3) + (tid - 9)) * 256; \
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
          :: "l"(sxl_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2) + (unsigned long long)(tid - 9) * (WT_XROW * 2)), \
             "l"((unsigned long long) src), "r"(512), "l"(md) : "memory"); \
      } \
    } \
  } while (0)

  #define WS5_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))

  if (tid == 0) {
    for (int i = 0; i < 5; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + ((unsigned long long) i << 3)));
    for (int k = 0; k < 4; ++k)
      WS5_EXPECT(k);
  }
  __syncthreads();
  for (int k = 0; k < 4; ++k)
    WS5_COPIES(k);
  for (int k = 0; k < 4; ++k) {
    WS5_SLOAD(k);
    sscale8[k % 5][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  }
  WS5_SLOAD(4);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c % 5;
    WS5_WAIT(buf, (c / 5) & 1);
    WS5_EXPECT(c + 4);
    __syncthreads();
    WS5_COPIES(c + 4);
    sscale8[(c + 4) % 5][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WS5_SLOAD(c + 5);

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
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}


// ---- scalar reference ----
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


extern "C" __global__ __launch_bounds__(1024) void gemm_tma_b6f(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  __shared__ u8 sscale8[3][WG_RPB * WT_SCAROW];
  __shared__ __align__(16) u32 sxhl[2][2176];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[2];
  __shared__ __align__(8) unsigned long long cbar[3];

  if (tid < 256) {
    const int b = tid;
    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);
    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);
    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);
    slut[b] = w_f16(ue4m3((u8) b));
  }
  unsigned long long sc_s, sxh_s, sxl_s, m_s, cb_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sc_s) : "l"((unsigned long long) &scode[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxh_s) : "l"((unsigned long long) &sxhl[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(cb_s) : "l"((unsigned long long) &cbar[0]));

  const int s_sr = tid >> 4;
  const int s_sg = tid & 15;
  u32 sreg;
  #define WU_SLOAD(c) do { \
    const int gb = (c) << 4; \
    sreg = 0u; \
    if ((first + s_sr) < rows && gb + s_sg < groups) \
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WU_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(8192 + 8704)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WU_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                   " [%0], [%1, {%3, %2}], [%4];" \
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                      "l"((unsigned long long) tm_codes), "r"(first), \
                      "r"(cc << 7), "l"(md) : "memory"); \
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "l"(sxh_s + (bf ? 8704ULL : 0ULL)), \
                      "l"((unsigned long long)(xh + (long long) cc * 4352)), \
                      "r"(8704), "l"(md) : "memory"); \
    } \
  } while (0)

  #define WU_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))
  // async pipeline sync: wait until every thread finished end-of-iteration
  // (c-1) -- covers the scale write of slot (c)%3 and the x/scode reads tid 0
  // is about to overwrite with chunk (c+1)'s copy
  #define WU_CWAIT(slot, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WCW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WCW;\n\t" \
    "}\n" :: "l"(cb_s + ((slot) << 3)), "r"(ph))


  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 16));
    WU_EXPECT(0);
  }
  __syncthreads();
  WU_COPIES(0);
  WU_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WU_SLOAD(1);
  __syncthreads();

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WU_WAIT(buf, (c >> 1) & 1);
    if (c >= 1) {
      WU_CWAIT((c % 3), (((c - 1) / 3) & 1));
    }
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);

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
        const u16 sc = slut[sscale8[c % 3][r * WT_SCAROW + kt]];
        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb0[j]) : "r"(c0), "r"(sc2));
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb1[j]) : "r"(c1), "r"(sc2));
        blive |= (1u << j);
      }
    }
    const u32 * xbase = (const u32 *) (sxhl[buf]) + g4 * 272;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(blive & (1u << j))) break;
      const int kt = kh + 4 * j;
      const uint4 xv = *(const uint4 *) (xbase + (kt << 4) + (t4 << 2));
      const u32 a0h = xv.x;
      const u32 a2h = xv.y;
      const u32 a0l = xv.z;
      const u32 a2l = xv.w;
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
    sscale8[(c + 1) % 3][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "l"(cb_s + (((c + 1) % 3) << 3)) : "memory");
    WU_SLOAD(c + 2);
  }

  red[kh][nt][g4][t4 * 2] = d0;
  red[kh][nt][g4][t4 * 2 + 1] = d1;
  __syncthreads();
  if (tid < 512) {
    const int o_nt = tid >> 6;
    const int o_pos = (tid >> 3) & 7;
    const int o_row = tid & 7;
    const int row = first + o_nt * 8 + o_row;
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}





extern "C" __global__ __launch_bounds__(1024) void gemm_tma_b7(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  __shared__ __align__(16) u32 sxhl[2][2176];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[2];
  __shared__ __align__(8) unsigned long long cbar[2];

  if (tid < 256) {
    const int b = tid;
    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);
    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);
    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);
    slut[b] = w_f16(ue4m3((u8) b));
  }
  unsigned long long sc_s, sxh_s, sxl_s, m_s, cb_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sc_s) : "l"((unsigned long long) &scode[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxh_s) : "l"((unsigned long long) &sxhl[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(cb_s) : "l"((unsigned long long) &cbar[0]));

  // per-thread register scales: this thread reads scale bytes at
  // (r, kt) for kt = kh + 4j -- its own four bytes a chunk, prefetched two
  // chunks ahead, so no shared scale staging and no block-wide ordering.
  const int s_r = (nt << 3) + g4;
  u8 scur[4];
  u8 snxt[4];
  #define WU_SLOAD4(c, dst) do { \
    const int gb = (c) << 4; \
    _Pragma("unroll") \
    for (int jj = 0; jj < 4; ++jj) { \
      const int kt = kh + 4 * jj; \
      dst[jj] = 0u; \
      if ((first + s_r) < rows && gb + kt < groups) \
        dst[jj] = scales[(long long)(first + s_r) * groups + gb + kt]; \
    } \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WU_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(8192 + 8704)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WU_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                   " [%0], [%1, {%3, %2}], [%4];" \
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                      "l"((unsigned long long) tm_codes), "r"(first), \
                      "r"(cc << 7), "l"(md) : "memory"); \
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "l"(sxh_s + (bf ? 8704ULL : 0ULL)), \
                      "l"((unsigned long long)(xh + (long long) cc * 4352)), \
                      "r"(8704), "l"(md) : "memory"); \
    } \
  } while (0)

  #define WU_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))
  // tid-0-only consumer gate: chunk (c+1)'s copy overwrites the buffer last
  // consumed at chunk (c-1); issue it only after every thread arrived that use
  #define WU_CWAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WCW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WCW;\n\t" \
    "}\n" :: "l"(cb_s + ((buf) << 3)), "r"(ph))


  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 8));
    WU_EXPECT(0);
  }
  __syncthreads();
  WU_COPIES(0);
  WU_SLOAD4(0, scur);
  WU_SLOAD4(1, snxt);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WU_WAIT(buf, (c >> 1) & 1);
    if (tid == 0 && c >= 1) {
      WU_CWAIT(((c + 1) & 1), (((c - 1) >> 1) & 1));
    }
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);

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
        const u16 sc = slut[scur[j]];
        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb0[j]) : "r"(c0), "r"(sc2));
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb1[j]) : "r"(c1), "r"(sc2));
        blive |= (1u << j);
      }
    }
    const u32 * xbase = (const u32 *) (sxhl[buf]) + g4 * 272;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(blive & (1u << j))) break;
      const int kt = kh + 4 * j;
      const uint4 xv = *(const uint4 *) (xbase + (kt << 4) + (t4 << 2));
      const u32 a0h = xv.x;
      const u32 a2h = xv.y;
      const u32 a0l = xv.z;
      const u32 a2l = xv.w;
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
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "l"(cb_s + (buf << 3)) : "memory");
    _Pragma("unroll")
    for (int jj = 0; jj < 4; ++jj) scur[jj] = snxt[jj];
    WU_SLOAD4(c + 2, snxt);
  }

  red[kh][nt][g4][t4 * 2] = d0;
  red[kh][nt][g4][t4 * 2 + 1] = d1;
  __syncthreads();
  if (tid < 512) {
    const int o_nt = tid >> 6;
    const int o_pos = (tid >> 3) & 7;
    const int o_row = tid & 7;
    const int row = first + o_nt * 8 + o_row;
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}





extern "C" __global__ __launch_bounds__(1024) void gemm_tma_z7(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  __shared__ __align__(16) u32 sxhl[2][2176];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[2];
  __shared__ __align__(8) unsigned long long cbar[2];

  if (tid < 256) {
    const int b = tid;
    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);
    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);
    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);
    slut[b] = w_f16(ue4m3((u8) b));
  }
  unsigned long long sc_s, sxh_s, sxl_s, m_s, cb_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sc_s) : "l"((unsigned long long) &scode[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxh_s) : "l"((unsigned long long) &sxhl[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(cb_s) : "l"((unsigned long long) &cbar[0]));

  // per-thread register scales: this thread reads scale bytes at
  // (r, kt) for kt = kh + 4j -- its own four bytes a chunk, prefetched two
  // chunks ahead, so no shared scale staging and no block-wide ordering.
  const int s_r = (nt << 3) + g4;
  u8 scur[4];
  u8 snxt[4];
  #define WU_SLOAD4(c, dst) do { \
    const int gb = (c) << 4; \
    _Pragma("unroll") \
    for (int jj = 0; jj < 4; ++jj) { \
      const int kt = kh + 4 * jj; \
      dst[jj] = 0u; \
      if ((first + s_r) < rows && gb + kt < groups) \
        dst[jj] = scales[(long long)(first + s_r) * groups + gb + kt]; \
    } \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WU_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(8192 + 8704)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WU_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                   " [%0], [%1, {%3, %2}], [%4];" \
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                      "l"((unsigned long long) tm_codes), "r"(first), \
                      "r"(cc << 7), "l"(md) : "memory"); \
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "l"(sxh_s + (bf ? 8704ULL : 0ULL)), \
                      "l"((unsigned long long)(xh + (long long) cc * 4352)), \
                      "r"(8704), "l"(md) : "memory"); \
    } \
  } while (0)

  #define WU_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))
  // tid-0-only consumer gate: chunk (c+1)'s copy overwrites the buffer last
  // consumed at chunk (c-1); issue it only after every thread arrived that use
  #define WU_CWAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WCW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WCW;\n\t" \
    "}\n" :: "l"(cb_s + ((buf) << 3)), "r"(ph))


  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 8));
    WU_EXPECT(0);
  }
  __syncthreads();
  WU_COPIES(0);
  WU_SLOAD4(0, scur);
  WU_SLOAD4(1, snxt);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WU_WAIT(buf, (c >> 1) & 1);
    if (tid == 0 && c >= 1) {
      WU_CWAIT(((c + 1) & 1), (((c - 1) >> 1) & 1));
    }
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);

    const u32 * zbase = (const u32 *) (scode[buf]);
    const u32 t0 = zbase[(tid + c) & 63];
    const u32 t1 = ((const u32 *) (sxhl[buf]))[(t0 + tid) & 2175];
    d0 = d0 + (float) t1 * 1.0e-9f + (float) t0 * 1.0e-9f;
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "l"(cb_s + (buf << 3)) : "memory");
    _Pragma("unroll")
    for (int jj = 0; jj < 4; ++jj) scur[jj] = snxt[jj];
    WU_SLOAD4(c + 2, snxt);
  }

  red[kh][nt][g4][t4 * 2] = d0;
  red[kh][nt][g4][t4 * 2 + 1] = d1;
  __syncthreads();
  if (tid < 512) {
    const int o_nt = tid >> 6;
    const int o_pos = (tid >> 3) & 7;
    const int o_row = tid & 7;
    const int row = first + o_nt * 8 + o_row;
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}





extern "C" __global__ __launch_bounds__(1024) void gemm_tma_m7(
    const unsigned long long * __restrict__ tm_codes,
    const u16 * __restrict__ xh, const u16 * __restrict__ xl,
    const u8 * __restrict__ scales,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int live) {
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
  __shared__ __align__(16) u32 sxhl[2][2176];
  __shared__ u32 lut16[256];
  __shared__ u16 slut[256];
  __shared__ float red[4][8][8][8];
  __shared__ __align__(8) unsigned long long mbar[2];
  __shared__ __align__(8) unsigned long long cbar[2];

  if (tid < 256) {
    const int b = tid;
    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);
    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);
    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);
    slut[b] = w_f16(ue4m3((u8) b));
  }
  unsigned long long sc_s, sxh_s, sxl_s, m_s, cb_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sc_s) : "l"((unsigned long long) &scode[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sxh_s) : "l"((unsigned long long) &sxhl[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(cb_s) : "l"((unsigned long long) &cbar[0]));

  // per-thread register scales: this thread reads scale bytes at
  // (r, kt) for kt = kh + 4j -- its own four bytes a chunk, prefetched two
  // chunks ahead, so no shared scale staging and no block-wide ordering.
  const int s_r = (nt << 3) + g4;
  u8 scur[4];
  u8 snxt[4];
  #define WU_SLOAD4(c, dst) do { \
    const int gb = (c) << 4; \
    _Pragma("unroll") \
    for (int jj = 0; jj < 4; ++jj) { \
      const int kt = kh + 4 * jj; \
      dst[jj] = 0u; \
      if ((first + s_r) < rows && gb + kt < groups) \
        dst[jj] = scales[(long long)(first + s_r) * groups + gb + kt]; \
    } \
  } while (0)

  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 16x512)
  #define WU_EXPECT(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) \
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" \
                   :: "l"(m_s + ((cc & 1) << 3)), "r"(8192 + 8704)); \
  } while (0)

  // tid 0: one tensor-tile copy of the whole codes chunk; tids 1..16: the
  // activation rows
  #define WU_COPIES(c) do { \
    const int cc = (c); \
    if (cc < nchunk && tid == 0) { \
      const int bf = cc & 1; \
      const unsigned long long md = m_s + (bf << 3); \
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \
                   " [%0], [%1, {%3, %2}], [%4];" \
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \
                      "l"((unsigned long long) tm_codes), "r"(first), \
                      "r"(cc << 7), "l"(md) : "memory"); \
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "l"(sxh_s + (bf ? 8704ULL : 0ULL)), \
                      "l"((unsigned long long)(xh + (long long) cc * 4352)), \
                      "r"(8704), "l"(md) : "memory"); \
    } \
  } while (0)

  #define WU_WAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WTW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WTW;\n\t" \
    "}\n" :: "l"(m_s + ((buf) << 3)), "r"(ph))
  // tid-0-only consumer gate: chunk (c+1)'s copy overwrites the buffer last
  // consumed at chunk (c-1); issue it only after every thread arrived that use
  #define WU_CWAIT(buf, ph) asm volatile( \
    "{\n\t.reg .pred P;\n" \
    "WCW:\n\t" \
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t" \
    "@!P bra WCW;\n\t" \
    "}\n" :: "l"(cb_s + ((buf) << 3)), "r"(ph))


  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 8));
    WU_EXPECT(0);
  }
  __syncthreads();
  WU_COPIES(0);
  WU_SLOAD4(0, scur);
  WU_SLOAD4(1, snxt);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WU_WAIT(buf, (c >> 1) & 1);
    if (tid == 0 && c >= 1) {
      WU_CWAIT(((c + 1) & 1), (((c - 1) >> 1) & 1));
    }
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);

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
        const u32 c0 = 0x3C003C00u;
        const u32 c1 = 0x3C003C00u;
        const u16 sc = slut[scur[j]];
        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb0[j]) : "r"(c0), "r"(sc2));
        asm("mul.f16x2 %0, %1, %2;" : "=r"(bb1[j]) : "r"(c1), "r"(sc2));
        blive |= (1u << j);
      }
    }
    const u32 * xbase = (const u32 *) (sxhl[buf]) + g4 * 272;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(blive & (1u << j))) break;
      const int kt = kh + 4 * j;
      const uint4 xv = make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
      const u32 a0h = xv.x;
      const u32 a2h = xv.y;
      const u32 a0l = xv.z;
      const u32 a2l = xv.w;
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
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "l"(cb_s + (buf << 3)) : "memory");
    _Pragma("unroll")
    for (int jj = 0; jj < 4; ++jj) scur[jj] = snxt[jj];
    WU_SLOAD4(c + 2, snxt);
  }

  red[kh][nt][g4][t4 * 2] = d0;
  red[kh][nt][g4][t4 * 2 + 1] = d1;
  __syncthreads();
  if (tid < 512) {
    const int o_nt = tid >> 6;
    const int o_pos = (tid >> 3) & 7;
    const int o_row = tid & 7;
    const int row = first + o_nt * 8 + o_row;
    if (row < rows && o_pos < live) {
      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]
                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;
      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3
                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;
      yp[row] = v;
    }
  }
}




