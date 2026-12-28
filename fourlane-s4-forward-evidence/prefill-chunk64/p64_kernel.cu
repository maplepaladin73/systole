// gemm_nvfp4_p64: the wide-chunk (NT token tiles) tensor-core W4A16 weight
// kernel for prefill chunk 8 -> 64 (P1).  Built from the shipped 8.82
// gemm_nvfp4_w4a16 body (decode NT=1: 4 of the mma's 8 token columns live,
// 4 pad) by letting one weight fragment feed NT independent 8-token tiles.
//
// Slice (probe_chunk64.py): the 8-position chunk at 262144 is 43.15 ms
// (5.39 ms/pos, 185 tok/s); 18.51 GB of NVFP4 weights are read ONCE per
// chunk through gemm_nvfp4_tma at ~814 GB/s = 23.7 ms (54.9 %), floor
// 10.76 ms at 1.79 TB/s.  One weight pass is per CHUNK, not per position,
// so chunk 64 amortises the same read over 8x the tokens: the ceiling is
// ~5,950 tok/s at the 1.79 TB/s floor, ~2,700 tok/s at the current 814 GB/s
// rate, ~4,650 tok/s at the 1.4 TB/s W4A16 gate.
//
// Design (technique credit, design only): basalt src/kernels/cuda/
// window_gemm_nvfp4.cu:26-54 (nvfp4_wide(nt): RS_W=128, MW=2, CH=256, ST=4,
// NT = 1..4 and 6/8 with CS=2 warps splitting the columns, MIT) and
// window_gemm.cuh:298-334, 446-466 (per-warp token column base
// ct0 = (warp/(NM*kWarpsPerM))*NT*8; `acc[MW][NT][4]`; `live[t] = ct0+t*8+g < T`;
// kHoldB = KB for NT<=4; activations held in registers per chunk);
// cutlass examples/79_blackwell_geforce_gemm (BSD-3) block-scaled NVFP4;
// vLLM Marlin fp4 (Apache-2.0) and llama.cpp mmvq.cu (MIT) register LUT decode.
//
// Geometry (NT = 2 first, 16 tokens; NT = 4 = 32, NT = 8 = 64 with CS=2):
//   * 128 threads (4 warps = m-tiles of 16 rows), 64-row block, same
//     W4_RS/W4_CH/W4_ST ring as the shipped decode kernel (4 stages, cp.async
//     16 B codes + 8 B scale half-rows, wait_group<ST-1> + one syncthreads).
//   * mma.m16n8k16 has 8 token columns: g4 (0..7) is the token column, so ONE
//     mma serves 8 tokens (NT=1 = 8 tokens, no pad, vs the shipped decode
//     kernel's 4 live + 4 pad).
//   * NT tiles: the weight fragment (a0..a3, decoded once a group) feeds NT
//     mmas against NT B fragments (`b0[t]`, `b1[t]`, one 8-token tile each)
//     into `d[t][4]` accumulators.  Register cost: A 4 + B 2*NT + D 4*NT +
//     temps: NT=2 ~ 30 live -> ~64-90 regs; NT=4 ~ 50 live -> ~96-120.
//   * activations: the chunk's x is staged as f16 into shared (one float4
//     load a thread a token per chunk ahead: NT x 256 f16 = NT x 512 B a
//     token-row slice; `sxf[2][NT][8 * W4_CH]` double-buffered).
//   * grid: blockIdx.x = row tile (64 rows), blockIdx.y = token tile
//     (NT*8 tokens) -> grid (tiles, ceil(tokens / (NT*8))) so the same row
//     tile's codes are shared in L2 across its token-tile blocks (a row
//     tile's chunk is 64 rows x 3328 B + 64 x 416 B = 240 KB at K=6656;
//     L2 ~96 MB).
//   * no split-K in this variant: at chunk 64 there are NT token tiles a row
//     tile, so the grid is already 2-8x the decode grid and fills the 170 SMs.
//
// Parity: each output column is the same K-sum of the same f16 products the
// shipped gemm_nvfp4_w4a16 computes for that token (token order in the mma is
// the only difference: token column = g4 in a single tile, vs column 2t4 for
// the 4 live columns of the decode kernel); the gate compares against NT
// separate gemm_nvfp4_w4a16 calls on the same fixture, bound 0.05.

#define P64_RS 64
#define P64_CH 256
#define P64_ST 3   // 3 stages: scode 3*64*128=24,576 + sscale 3,072 + x tile 16,384 + LUT 2,048 = 46,080 <= 48 KB static
#define P64_CB (P64_CH / 2)      // 128 B of codes a row a chunk
#define P64_SC (P64_CH / 16)     // 16 scale bytes a row a chunk
#define P64_NT 2                 // token tiles of 8: 16 tokens (overridable by -DP64_NT)

__device__ __forceinline__ void p64_cp16(unsigned smem, const void * gmem, bool live) {
  if (live) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem), "l"(gmem));
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(smem), "l"(gmem));
}
__device__ __forceinline__ void p64_cp8(unsigned smem, const void * gmem, bool live) {
  if (live) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem), "l"(gmem));
  else asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 0;\n" ::"r"(smem), "l"(gmem));
}
__device__ __forceinline__ void p64_commit(void) {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void p64_wait(void) {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// The 8.81 shared LUTs (bit-identical to the branchless 8.78 decoders).
__device__ __forceinline__ unsigned p64_sc_entry(unsigned b);
__device__ __forceinline__ unsigned p64_byte_entry(unsigned b);

extern "C" __global__ __launch_bounds__(128) void gemm_nvfp4_p64(
    const unsigned char * __restrict__ codes,
    const unsigned char * __restrict__ scales,
    const float * __restrict__ x,       // [tokens][cols] f32, row-major
    float * __restrict__ y,             // [tokens][rows] f32, row-major
    int rows, int cols, float ts, int tokens) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;              // 0..3: m-tile of 16 rows
  const int lane = tid & 31;
  const int g4 = lane >> 2;               // 0..7: token column of the mma tile
  const int t4 = lane & 3;                // 0..3: k-pair index

  const int tiles = (rows + P64_RS - 1) / P64_RS;
  const int tile = blockIdx.x;            // row tile
  const int tt = blockIdx.y;              // token tile (P64_NT * 8 tokens)
  const int first = tile * P64_RS;
  const int tok0 = tt * P64_NT * 8;       // this block's first token
  const int groups = cols >> 4;
  const int nchunk = (groups + 15) >> 4;
  const long long halfcols = (long long) (cols >> 1);

  __shared__ __align__(16) unsigned char scode[P64_ST][P64_RS * P64_CB];
  __shared__ __align__(16) unsigned char sscale[P64_ST][P64_RS * P64_SC];
  __shared__ __align__(16) unsigned s_tab[256];
  __shared__ __align__(16) unsigned c_tab[256];
  // f16 activations: [chunk-parity][tile t][8 token columns][P64_CH]
  // one float4 load a thread per (tile, token-column) per chunk.
  __shared__ __align__(16) unsigned short sxf[2][P64_NT][8 * P64_CH];

  #pragma unroll
  for (int k = 0; k < 2; ++k) {
    const unsigned idx = (unsigned) (tid + k * 128);
    s_tab[idx] = p64_sc_entry(idx);
    c_tab[idx] = p64_byte_entry(idx);
  }
  __syncthreads();

  const int s_p = tid;
  auto p64_stage = [&](int c, int slot) {
    const long long cb = (long long) c * P64_CB;
    for (int k = 0; k < 4; ++k) {
      const int p = s_p + k * 128;
      const int r = p >> 3;
      const int q = p & 7;
      const int row = first + r;
      const long long off = cb + (long long) (q << 4);
      const bool live = (row < rows) && (off + 16 <= halfcols);
      const unsigned char * src = codes + (long long) (live ? row : 0) * halfcols + (live ? off : 0);
      const unsigned dst = (unsigned) __cvta_generic_to_shared(&scode[slot][r * P64_CB + (q << 4)]);
      p64_cp16(dst, src, live);
    }
    {
      const int r = s_p >> 1;
      const int h = s_p & 1;
      const int row = first + r;
      const long long goff = (long long) c * P64_SC + (long long) (h << 3);
      const bool live = (row < rows) && (goff + 8 <= groups);
      const unsigned char * src = scales + (long long) (live ? row : 0) * groups + (live ? goff : 0);
      const unsigned dst = (unsigned) __cvta_generic_to_shared(&sscale[slot][r * P64_SC + (h << 3)]);
      p64_cp8(dst, src, live);
    }
    p64_commit();
  };

  #pragma unroll
  for (int i = 0; i < P64_ST; ++i) {
    if (i < nchunk) p64_stage(i, i);
    else p64_commit();
  }

  // ---- activations: this chunk's f16 tile, converted once per block --------
  // thread (tid) covers 8 values of the 256-dim chunk (two float4 loads) per
  // (token column, tile) pair: 128 threads x 8 = 1024 values = 4 token
  // columns x 256 dims a pass, so 2*P64_NT passes cover P64_NT*8 columns.
  const int xoff = (tid & 31) * 8;
  const int xrow = tid >> 5;              // 0..3: token column within a pass
  auto p64_putx = [&](int parity, int c) {
    const int kbase0 = (c << 8) + xoff;
    #pragma unroll
    for (int t = 0; t < P64_NT; ++t) {
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int col = half * 4 + xrow;   // 0..7 token column
        const int tk = tok0 + t * 8 + col;
        const int kb = kbase0;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tk < tokens && kb + 7 < cols) {
          const float * xp = x + (long long) tk * cols + kb;
          a = *(const float4 *) xp;
          b = *(const float4 *) (xp + 4);
        } else if (tk < tokens && kb < cols) {
          const float * xp = x + (long long) tk * cols;
          if (kb + 0 < cols) a.x = xp[kb + 0];
          if (kb + 1 < cols) a.y = xp[kb + 1];
          if (kb + 2 < cols) a.z = xp[kb + 2];
          if (kb + 3 < cols) a.w = xp[kb + 3];
          if (kb + 4 < cols) b.x = xp[kb + 4];
          if (kb + 5 < cols) b.y = xp[kb + 5];
          if (kb + 6 < cols) b.z = xp[kb + 6];
          if (kb + 7 < cols) b.w = xp[kb + 7];
        }
        uint4 pack;
        // raw PTX cvt (the shim's NVRTC TU is headerless: no cuda_fp16.h intrinsics)
        unsigned short ha, hb, hc, hd, he, hf, hg, hh;
        asm("cvt.rn.f16.f32 %0, %2;\ncvt.rn.f16.f32 %1, %3;" : "=h"(ha), "=h"(hb) : "f"(a.x), "f"(a.y));
        asm("cvt.rn.f16.f32 %0, %2;\ncvt.rn.f16.f32 %1, %3;" : "=h"(hc), "=h"(hd) : "f"(a.z), "f"(a.w));
        asm("cvt.rn.f16.f32 %0, %2;\ncvt.rn.f16.f32 %1, %3;" : "=h"(he), "=h"(hf) : "f"(b.x), "f"(b.y));
        asm("cvt.rn.f16.f32 %0, %2;\ncvt.rn.f16.f32 %1, %3;" : "=h"(hg), "=h"(hh) : "f"(b.z), "f"(b.w));
        pack.x = ((unsigned) ha) | (((unsigned) hb) << 16);
        pack.y = ((unsigned) hc) | (((unsigned) hd) << 16);
        pack.z = ((unsigned) he) | (((unsigned) hf) << 16);
        pack.w = ((unsigned) hg) | (((unsigned) hh) << 16);
        *(uint4 *) &sxf[parity][t][col * P64_CH + xoff] = pack;
      }
    }
  };

  // chunk 0 activation tile: the ring prologue staged only the weights, so the
  // parity-0 f16 tile the first chunk computes on is converted here (the
  // top-of-chunk syncthreads orders it before the first compute).
  p64_putx(0, 0);

  float d[P64_NT][4];
  #pragma unroll
  for (int t = 0; t < P64_NT; ++t) {
    d[t][0] = d[t][1] = d[t][2] = d[t][3] = 0.0f;
  }

  // chunk c computes on parity c&1 while chunk c+1's x is converted into the
  // other parity inside the same chunk body (2 syncthreads per chunk, like the
  // shipped ring): wait, sync, putx next, compute, sync, issue c+ST.
  auto p64_chunk = [&](int c) {
    const int slot = c % P64_ST;
    const int parity = c & 1;
    if (c + P64_ST <= nchunk) p64_wait<P64_ST - 1>();
    else p64_wait<0>();
    __syncthreads();
    if (c + 1 < nchunk) p64_putx(parity ^ 1, c + 1);
    else p64_putx(parity ^ 1, c);        // harmless: keeps the f16 tile valid for tail guards
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
      const int gi = (c << 4) + g;
      if (gi >= groups) break;
      const int r0 = warp * 16 + g4;
      const int r1 = r0 + 8;
      // weight fragment (A, decoded once a group)
      const unsigned short pair =
          *(const unsigned short *) (&scode[slot][r0 * P64_CB + g * 8 + 2 * t4]);
      const unsigned scb = sscale[slot][r0 * P64_SC + g];
      const unsigned w0 = c_tab[pair & 0xffu];
      const unsigned w1 = c_tab[pair >> 8];
      const unsigned sc2 = s_tab[scb];
      unsigned a0, a2;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a0) : "r"(w0), "r"(sc2));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a2) : "r"(w1), "r"(sc2));
      const unsigned short pair1 =
          *(const unsigned short *) (&scode[slot][r1 * P64_CB + g * 8 + 2 * t4]);
      const unsigned scb1 = sscale[slot][r1 * P64_SC + g];
      const unsigned u0 = c_tab[pair1 & 0xffu];
      const unsigned u1 = c_tab[pair1 >> 8];
      const unsigned sc2b = s_tab[scb1];
      unsigned a1, a3;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a1) : "r"(u0), "r"(sc2b));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a3) : "r"(u1), "r"(sc2b));

      // NT token tiles: the same A fragment, NT B fragments (shared f16)
      #pragma unroll
      for (int t = 0; t < P64_NT; ++t) {
        const unsigned short * xr = &sxf[parity][t][g4 * P64_CH + g * 16];
        const unsigned b0 = *(const unsigned *) (xr + 2 * t4);
        const unsigned b1 = *(const unsigned *) (xr + 8 + 2 * t4);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
    const int cnext = c + P64_ST;
    if (cnext < nchunk) p64_stage(cnext, cnext % P64_ST);
    else p64_commit();
  };

  for (int c = 0; c < nchunk; ++c) p64_chunk(c);
  p64_wait<0>();

  // epilogue: D fragment layout for m16n8k16: lane (g4, t4) holds
  //   d[t][0] = D[row g4][col 2t4],   d[t][1] = D[row g4][col 2t4+1]
  //   d[t][2] = D[row g4+8][col 2t4], d[t][3] = D[row g4+8][col 2t4+1]
  // token column = t*8 + 2t4 (even) / +1 (odd) of this block's token range.
  const int row0 = first + warp * 16 + g4;
  const int row1 = row0 + 8;
  #pragma unroll
  for (int t = 0; t < P64_NT; ++t) {
    const int col0 = tok0 + t * 8 + 2 * t4;
    const int col1 = col0 + 1;
    if (row0 < rows) {
      if (col0 < tokens) y[(long long) col0 * rows + row0] = d[t][0] * ts;
      if (col1 < tokens) y[(long long) col1 * rows + row0] = d[t][1] * ts;
    }
    if (row1 < rows) {
      if (col0 < tokens) y[(long long) col0 * rows + row1] = d[t][2] * ts;
      if (col1 < tokens) y[(long long) col1 * rows + row1] = d[t][3] * ts;
    }
  }
}

// The 8.81 LUT entries (defined here so this file compiles standalone for the
// NVRTC check; in the shim they are the shipped w4_sc_table_entry /
// w4_byte_table_entry from BI_W4A16_SRC).
__device__ __forceinline__ unsigned p64_e2m1x2_f16x2(unsigned w) {
  const unsigned hi = __byte_perm(0x3E3C3800u, 0x46444240u,
                                  ((w & 7u) << 4) | (((w >> 4) & 7u) << 12));
  const unsigned out = (hi & 0xFF00FF00u);
  return out | ((w & 8u) << 12) | ((w & 0x80u) << 24);
}
__device__ __forceinline__ unsigned p64_e4m3_f16(unsigned char b) {
  const unsigned u = (unsigned) b;
  const unsigned s = (u & 0x80u) << 8;
  const unsigned norm = ((u & 0x7Fu) << 7) + 0x2000u;
  const unsigned subhi = __byte_perm(0x1E1C1800u, 0x23222120u, u & 7u);
  const unsigned sub = (subhi & 0xFFu) << 8;
  const unsigned bits = ((u & 0x78u) != 0u) ? norm : sub;
  return bits | s;
}
__device__ __forceinline__ unsigned p64_sc_entry(unsigned b) {
  const unsigned h = p64_e4m3_f16((unsigned char) b) & 0xFFFFu;
  return h | (h << 16);
}
__device__ __forceinline__ unsigned p64_byte_entry(unsigned b) {
  return p64_e2m1x2_f16x2(b & 0xFFu);
}
