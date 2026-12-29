// gemm_nvfp4_p64: the wide-chunk (64 token) tensor-core W4A16 weight kernel
// for prefill chunk 8 -> 64 (P1).  Geometry E of STUDY.md 2026-12-28 07:55.
//
// Slice: 18.51 GB of NVFP4 weights a chunk-64 chunk (68 layers x 272.2 MB) +
// 756.7 MB head.  The 8.84 kernel (RS=64, NT=2 = 16 tokens a block, grid
// (row tile, token tile)) did 4 weight passes a chunk (measured 396.5 us on
// the 74.76 MB ffn shape, 99.3 us at 8 tokens; 98 ms of weights) and read f32
// x from every row-tile block (532 MB a call, ~7x the weight bytes).  One
// weight pass at 755 GB/s is 25.5 ms a chunk (floor 10.8 ms at 1.79 TB/s);
// 600 tok/s (107 ms) needs weights <= 25 ms and attention <= 40 ms.
//
// Geometry E (basalt window_gemm_nvfp4.cu:26-54 nvfp4_wide(nt): RS=128,
// MW=2, CH=256, ST=4, NT, CS=2; window_gemm.cuh:300-334 per-warp column
// base / acc[MW][NT][4] / ks split; cutlass examples/79_blackwell_geforce_gemm
// block-scaled NVFP4; vLLM Marlin fp4; llama.cpp mmvq.cu LUT decode):
//   * block: 128 rows (8 m-warps of 16 rows) x CS=2 column halves = 16 warps
//     = 512 threads; grid (ceil(rows/128), 1) -- ALL tokens (<= 64) in one
//     block, so each row tile's codes and scales are read ONCE per call.
//   * warp w: wm = w & 7 -> rows wm*16..wm*16+15 (MW=1 m-tile),
//     wc = w >> 3 -> token base ct0 = wc*32, NT = 4 n-tiles of 8 tokens.
//     16 warps/SM (1 block: 71,680 B dynamic smem > 50 KB on sm_120's 100 KB
//     cap) -- the extra warps over the 8.84 kernel's 8 warps/SM are the point
//     of 512 threads at MW=1 (acc[4][4] = 16 f32 a thread).
//   * weight ring: CH=128 (8 groups of 16), ST=4: stage = 128 rows x (64 B
//     codes + 8 B scales) = 9,216 B -> 36,864 B.  cp.async.cg 16 B codes
//     (512 pieces = 1 copy a thread), cp.async.ca 8 B scale rows (128
//     threads), wait_group<ST-1> + syncthreads, issue c+ST after compute.
//   * activations: x is f16 [tokens][cols] (converted once per call from
//     f32 by p64_cvt_x with raw PTX cvt.rn.f16.f32 -- bit-identical to the
//     shipped w4a16 w4_f16), staged per chunk as 64 x 128 f16 = 16,384 B
//     into a double-buffered shared tile sxf[2][64*128]: 512 threads x 2
//     pieces of 8 f16 (one 16-byte load + store each) into parity (c&1) and
//     consumed via the same lane (g4, t4) convention as 8.84:
//     b0 = sxf[col][g*16 + 2*t4], b1 = +8.  The staging happens for c+1 at the
//     top of chunk c, ordered by the next syncthreads.  Chunk 0 is staged in
//     the prologue (never left to the uninitialised tile).
//   * epilogue: d[t][0..3] x ts into y[token][row], same fragment layout as
//     8.84 (d[t][0] = row g4, col 2t4; [1] = +1; [2] = row g4+8; [3] = +1).
//   * tail: tokens < 64 and cols % 128 != 0 guarded (zero-fill codes/scales
//     with cp.async src-size 0, x zero, group loop breaks at gi >= groups,
//     epilogue skips col >= tokens / row >= rows).
//
// Parity: each output column is the same K-sum of the same f16 products
// (same LUT decode, same mma m16n8k16 f16 f32, same group order 0..groups-1)
// as the shipped 8.82 gemm_nvfp4_w4a16, which the 8.84 gate compared at
// 5.67e-5 (bound 0.05); the only change is which warp owns a tile.
//
// v3 (P1a-2): bank-conflict padding + hardware scale convert + hoisted x loads.
// v2's 242.1 us (64 tok) / 232.8 us (8 tok) on the 74.76 MB ffn shape was
// 309 GB/s, not DRAM-bound: (a) the B-fragment reads (8 token rows a warp, same
// k) all hit the same bank with the 128-half x row, an 8-way conflict on 64 LDS
// a thread a chunk; (b) the A-fragment pair reads (code row stride 64 B)
// conflicted 4-way on the 16-bit pair loads; (c) the scale LUT was 2 more
// random-address LDS a group; (d) the x tile was loaded and stored at the top
// of a chunk with a barrier right after, exposing the DRAM latency of every
// chunk.  v3: x tile row stride P64_HS = 136 halves (B-fragment bank =
// (4*token + t4), 32 distinct banks), shared code row stride P64_CB = 80 B
// (64 B codes + 16 B pad: pair bank = 20*g4 + t4/2 + 2*g, conflict-free, and
// 16-byte aligned for cp.async; the global chunk stride stays P64_GB = 64 B),
// the scale is one
// cvt.rn.f16x2.e4m3x2 instead of the LUT, and x(c+1) is loaded into registers
// at the top of chunk c and stored after the mma loop (the next chunk's single
// syncthreads orders it).  The arithmetic is unchanged (finite e4m3 values are
// exact in f16); diag: 111.1 us at 64 tokens (673 GB/s), 98.1 us at 8
// (762 GB/s), 2.18x v2.
//
// Name hygiene: this source is concatenated into the shim TU (bi_src_parts),
// where the earlier kernels already declare `smem` / `dynsm`; the dynamic
// shared block here is p64_smem / p64_tok so the concatenated TU compiles.

#define P64_RS 128              // rows a block
#define P64_CH 128              // k values a chunk (8 groups of 16)
#define P64_ST 5                // weight ring slots (5 slots, depth 3)
#define P64_PF 3                // weight prefetch depth (chunks ahead)
#define P64_GB (P64_CH / 2)     // global chunk stride: 64 B of codes
#define P64_CB 80               // shared code row stride: 64 B + 16 B bank pad
#define P64_HS 136              // x tile row stride: 128 f16 + 8 pad halves
#define P64_SC (P64_CH / 16)    // 8 scale bytes a row a chunk
#define P64_NT 4                // token tiles of 8 a warp (CS=2 -> 64 tokens)
#define P64_THREADS 512
#define P64_SMEM 92160          // 5*128*80 codes + 5*128*8 scales + 2*64*136*2 x + 1024 c_tab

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

// E4M3 scale byte -> f16x2 (both halves), the exact hardware convert
// (cvt.rn.f16x2.e4m3x2, sm_89+): finite e4m3 values are exact in f16, so this
// is the same value as p64_sc_entry's LUT entry.
__device__ __forceinline__ unsigned p64_scale_f16x2(unsigned b) {
  unsigned d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"((unsigned short) (b | (b << 8))));
  // The shipped LUT (w4_sc_table_entry) maps e4m3 NaN (0x7F, 0xFF) to +-480.0, not NaN;
  // the gate compares against that kernel, so keep its value for those two bytes.
  if ((b & 0x7Fu) == 0x7Fu) {
    d = (b & 0x80u) ? 0xDF80DF80u : 0x5F805F80u;
  }
  return d;
}

// The 8.81 shared LUTs (bit-identical to the branchless 8.78 decoders).
__device__ __forceinline__ unsigned p64_sc_entry(unsigned b);
__device__ __forceinline__ unsigned p64_byte_entry(unsigned b);

// f32 [n] -> f16 [n], the same cvt.rn.f16.f32 the shipped w4a16 kernel uses
// (bit-identical).  256 threads, 8 values a thread (two float4 loads -> one
// 16-byte store of 8 f16), grid ceil(n / 2048).
extern "C" __global__ __launch_bounds__(256) void p64_cvt_x(
    const float * __restrict__ x, unsigned short * __restrict__ xh, int n) {
  const int base = (blockIdx.x * 256 + threadIdx.x) * 8;
  if (base >= n) return;
  float v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = 0.0f;
  if (base + 8 <= n) {
    const float4 a = *(const float4 *) (x + base);
    const float4 b = *(const float4 *) (x + base + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  } else {
    for (int i = 0; i < 8; ++i) if (base + i < n) v[i] = x[base + i];
  }
  unsigned short h[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h[i]) : "f"(v[i]));
  if (base + 8 <= n) {
    uint4 pack;
    pack.x = (unsigned) h[0] | ((unsigned) h[1] << 16);
    pack.y = (unsigned) h[2] | ((unsigned) h[3] << 16);
    pack.z = (unsigned) h[4] | ((unsigned) h[5] << 16);
    pack.w = (unsigned) h[6] | ((unsigned) h[7] << 16);
    *(uint4 *) (xh + base) = pack;
  } else {
    for (int i = 0; i < 8 && base + i < n; ++i) xh[base + i] = h[i];
  }
}

extern "C" __global__ __launch_bounds__(P64_THREADS, 1) void gemm_nvfp4_p64(
    const unsigned char * __restrict__ codes,
    const unsigned char * __restrict__ scales,
    const unsigned short * __restrict__ x,   // [tokens][cols] f16, row-major
    float * __restrict__ y,                   // [tokens][rows] f32, row-major
    int rows, int cols, float ts, int tokens,
    int ks, float * __restrict__ partial, int * __restrict__ tickets) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;              // 0..15
  const int lane = tid & 31;
  const int g4 = lane >> 2;               // 0..7: token column of the mma tile
  const int t4 = lane & 3;                // 0..3: k-pair index
  const int wm = warp & 7;                // 0..7: m-tile of 16 rows
  const int wc = warp >> 3;               // 0..1: column half (32 tokens)
  const int ct0 = wc * P64_NT * 8;        // this warp's first token column

  // split-K (8.80's decode technique on this kernel): the grid is
  // tiles * ks blocks; blockIdx.x is tile-major so neighbouring blocks share
  // a row tile's codes in L2.  A slice owns the chunk range [c_lo, c_hi).
  const int tiles = (rows + P64_RS - 1) / P64_RS;
  const int tile = blockIdx.x % tiles;    // row tile (all tokens in this block)
  const int slice = blockIdx.x / tiles;   // K slice, 0..ks-1
  const int first = tile * P64_RS;
  const int groups = cols >> 4;
  const int nchunk = (groups + 7) >> 3;   // ceil(groups / 8)
  const int cps = (nchunk + ks - 1) / ks; // chunks a slice
  const int c_lo = slice * cps;
  const int c_hi = (c_lo + cps < nchunk) ? c_lo + cps : nchunk;
  // the chunk loop runs local index lc = 0 cp_count-1 over global chunk
  // c = c_lo + lc; the staging offsets and the ring slot still use c.

  // dynamic smem: [codes ST][scales ST][x f16 2][c_tab 256]
  extern __shared__ __align__(16) unsigned char p64_smem[];
  unsigned char * scode = p64_smem;                             // ST * 128 * 80
  unsigned char * sscale = scode + P64_ST * P64_RS * P64_CB;    // ST * 128 * 8
  unsigned short * sxf = (unsigned short *) (sscale + P64_ST * P64_RS * P64_SC);
  unsigned * c_tab = (unsigned *) (sxf + 2 * 64 * P64_HS);      // 256 code-pair LUT

  // the code-pair LUT: 256 entries, one a thread, before the barrier.
  if (tid < 256) c_tab[tid] = p64_byte_entry(tid);
  __syncthreads();

  // ---- weight ring: 128 rows x 64 B codes (512 x 16 B = one copy a thread)
  // and 128 rows x 8 B scales (128 x 8 B = the first 128 threads). --------
  auto p64_stage = [&](int c, int slot) {
    const int r = tid >> 2;                 // 0..127 rows
    const int q = tid & 3;                  // 0..3 16-byte pieces
    const int row = first + r;
    const long long off = (long long) c * P64_GB + (long long) (q << 4);
    const long long halfcols = (long long) (cols >> 1);
    const bool live = (row < rows) && (off + 16 <= halfcols);
    const unsigned char * src = codes + (long long) (live ? row : 0) * halfcols + (live ? off : 0);
    const unsigned dst = (unsigned) __cvta_generic_to_shared(scode + slot * (P64_RS * P64_CB) + r * P64_CB + (q << 4));
    p64_cp16(dst, src, live);
    if (tid < P64_RS) {                     // 128 rows x 8 B = one cp.async.8 a row
      const int rs = tid;
      const int srow = first + rs;
      const long long goff = (long long) c * P64_SC;
      const bool slive = (srow < rows) && (goff + 8 <= (long long) groups);
      const unsigned char * ssrc = scales + (long long) (slive ? srow : 0) * groups + (slive ? goff : 0);
      const unsigned sdst = (unsigned) __cvta_generic_to_shared(sscale + slot * (P64_RS * P64_SC) + rs * P64_SC);
      p64_cp8(sdst, ssrc, slive);
    }
    p64_commit();
  };

  #pragma unroll
  for (int i = 0; i < P64_PF; ++i) {
    const int c = c_lo + i;
    if (c < c_hi) p64_stage(c, i);
    else p64_commit();
  }

  // ---- activations: this chunk's f16 tile (64 tokens x 128 k = 16,384 B),
  // staged from the f16 x as 1024 pieces of 16 B (8 f16): token = p >> 4,
  // piece q = p & 15; 512 threads x 2 pieces.  Row stride P64_HS = 136 halves:
  // the B-fragment read of lane (g4, t4) hits bank (4*col + t4) mod 32, so the
  // 8 token rows of a warp are 32 distinct banks.
  auto p64_loadx = [&](int c, uint4 * v) {
    const int kb = c * P64_CH;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int p = tid + k * P64_THREADS;   // 0..1023
      const int tk = p >> 4;                 // 0..63 token
      const int q = p & 15;                  // 0..15 piece of 8 f16 (16 B)
      const int ko = kb + q * 8;
      uint4 w = make_uint4(0, 0, 0, 0);
      if (tk < tokens && ko + 8 <= cols) {
        w = *(const uint4 *) (x + (long long) tk * cols + ko);
      } else if (tk < tokens && ko < cols) {
        const unsigned short * xp = x + (long long) tk * cols;
        unsigned short * hp = (unsigned short *) &w;
        for (int j = 0; j < 8; ++j) if (ko + j < cols) hp[j] = xp[ko + j];
      }
      v[k] = w;
    }
  };
  auto p64_storex = [&](int parity, const uint4 * v) {
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int p = tid + k * P64_THREADS;
      const int tk = p >> 4;
      const int q = p & 15;
      *(uint4 *) (sxf + parity * (64 * P64_HS) + tk * P64_HS + q * 8) = v[k];
    }
  };

  // chunk 0 activation tile (the weight prologue staged only weights).
  {
    uint4 v0[2];
    p64_loadx(c_lo, v0);
    p64_storex(0, v0);
  }

  float d[P64_NT][4];
  #pragma unroll
  for (int t = 0; t < P64_NT; ++t) {
    d[t][0] = d[t][1] = d[t][2] = d[t][3] = 0.0f;
  }

  // chunk c computes on x parity (c&1).  x(c+1) is loaded into registers at
  // the top of chunk c and stored to the other parity after the mma loop, so
  // its DRAM latency hides behind the compute; the top-of-chunk syncthreads of
  // chunk c+1 makes the stores visible, so there is one barrier a chunk.  The
  // 5-slot weight ring delays the stage of chunk c+PF to the end of chunk c:
  // its slot (c+PF)%5 differs from the slot being read (c%5) and was last read
  // three chunks ago, so no barrier is needed between the reads and the stage.
  auto p64_chunk = [&](int lc) {
    const int c = c_lo + lc;                // global chunk
    const int slot = lc % P64_ST;           // ring slot over this slice's chunks
    const int parity = lc & 1;
    p64_wait<P64_PF - 1>();
    __syncthreads();
    const bool hasx = (lc + 1 < (c_hi - c_lo));
    uint4 xn[2];
    if (hasx) p64_loadx(c + 1, xn);

    const unsigned char * sc = scode + slot * (P64_RS * P64_CB);
    const unsigned char * ss = sscale + slot * (P64_RS * P64_SC);
    const int r0 = wm * 16 + g4;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int g = 0; g < P64_CH / 16; ++g) {   // 8 groups
      const int gi = (c << 3) + g;
      if (gi >= groups) break;
      // weight fragment (A, one m-tile): rows g4, g4+8 at k 2t4, 2t4+1, 8+2t4, 8+2t4+1
      const unsigned short pair0 = *(const unsigned short *) (&sc[r0 * P64_CB + g * 8 + 2 * t4]);
      const unsigned scb0 = ss[r0 * P64_SC + g];
      const unsigned w0 = c_tab[pair0 & 0xffu];
      const unsigned w1 = c_tab[pair0 >> 8];
      const unsigned sc20 = p64_scale_f16x2(scb0);
      unsigned a0, a2;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a0) : "r"(w0), "r"(sc20));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a2) : "r"(w1), "r"(sc20));
      const unsigned short pair1 = *(const unsigned short *) (&sc[r1 * P64_CB + g * 8 + 2 * t4]);
      const unsigned scb1 = ss[r1 * P64_SC + g];
      const unsigned u0 = c_tab[pair1 & 0xffu];
      const unsigned u1 = c_tab[pair1 >> 8];
      const unsigned sc21 = p64_scale_f16x2(scb1);
      unsigned a1, a3;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a1) : "r"(u0), "r"(sc21));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a3) : "r"(u1), "r"(sc21));

      // NT token tiles: the same A fragment, NT B fragments (shared f16)
      #pragma unroll
      for (int t = 0; t < P64_NT; ++t) {
        const int col = ct0 + t * 8 + g4;
        const int kl = g * 16;
        const unsigned short * xr = sxf + parity * (64 * P64_HS) + col * P64_HS;
        const unsigned b0 = *(const unsigned *) (xr + kl + 2 * t4);
        const unsigned b1 = *(const unsigned *) (xr + kl + 8 + 2 * t4);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    if (hasx) p64_storex(parity ^ 1, xn);
    const int cnext = c + P64_PF;
    if (cnext < c_hi) p64_stage(cnext, (lc + P64_PF) % P64_ST);
    else p64_commit();
  };

  const int ns = c_hi - c_lo;
  for (int lc = 0; lc < ns; ++lc) p64_chunk(lc);
  p64_wait<0>();

  // epilogue: D fragment layout for m16n8k16 exactly as 8.84:
  //   d[t][0] = D[row g4][col 2t4],   d[t][1] = D[row g4][col 2t4+1]
  //   d[t][2] = D[row g4+8][col 2t4], d[t][3] = D[row g4+8][col 2t4+1]
  // token column = ct0 + t*8 + 2*t4 (+1) of this block's token range.
  const int row0 = first + wm * 16 + g4;
  const int row1 = row0 + 8;
  if (ks == 1) {
    // shipped path (byte-for-byte the 8.86d epilogue)
    #pragma unroll
    for (int t = 0; t < P64_NT; ++t) {
      const int col0 = ct0 + t * 8 + 2 * t4;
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
  } else {
    // split-K: this slice's f32 accumulators go to partial[slice][token][row];
    // the last slice of the tile sums slices 0..ks-1 in order (basalt
    // window_gemm.cuh:473-540 protocol: __syncthreads publish, threadfence,
    // one atomicAdd ticket, the last slice reads the partials with __ldcg and
    // resets the ticket for reuse).
    // Layout: partial[tile][slice][token][row - tile*128]; tile-local 128-row
    // stride, so the workspace is tiles*ks*tokens*128 f32 (11.1 MB for the
    // 68-tile qgkv shape) rather than the rows-strided matrix (757.6 MB).
    const long long ptile = (long long) tile * ks * tokens * P64_RS;
    const int lr0 = row0 - first;
    const int lr1 = row1 - first;
    #pragma unroll
    for (int t = 0; t < P64_NT; ++t) {
      const int col0 = ct0 + t * 8 + 2 * t4;
      const int col1 = col0 + 1;
      if (row0 < rows) {
        if (col0 < tokens) partial[ptile + ((long long) slice * tokens + col0) * P64_RS + lr0] = d[t][0];
        if (col1 < tokens) partial[ptile + ((long long) slice * tokens + col1) * P64_RS + lr0] = d[t][1];
      }
      if (row1 < rows) {
        if (col0 < tokens) partial[ptile + ((long long) slice * tokens + col0) * P64_RS + lr1] = d[t][2];
        if (col1 < tokens) partial[ptile + ((long long) slice * tokens + col1) * P64_RS + lr1] = d[t][3];
      }
    }
    __syncthreads();
    __threadfence();
    __shared__ int p64_last;
    if (tid == 0) {
      // device-scope acquire-release ticket, as basalt's __NV_ATOMIC_ACQ_REL
      const int old = atomicAdd(tickets + tile, 1);
      p64_last = (old == ks - 1) ? 1 : 0;
    }
    __syncthreads();
    if (p64_last) {
      // The last slice's own d holds its partial (also written above), so the
      // slice-ordered sum starts from zero -- basalt clears acc here too
      // (window_gemm.cuh:511).  Adding onto the live d would double count the
      // last slice.
      #pragma unroll
      for (int t = 0; t < P64_NT; ++t) {
        d[t][0] = 0.0f; d[t][1] = 0.0f; d[t][2] = 0.0f; d[t][3] = 0.0f;
      }
      for (int k = 0; k < ks; ++k) {
        const float * bk = partial + ptile + (long long) k * tokens * P64_RS;
        #pragma unroll
        for (int t = 0; t < P64_NT; ++t) {
          const int col0 = ct0 + t * 8 + 2 * t4;
          const int col1 = col0 + 1;
          if (row0 < rows) {
            if (col0 < tokens) d[t][0] += __ldcg(bk + (long long) col0 * P64_RS + lr0);
            if (col1 < tokens) d[t][1] += __ldcg(bk + (long long) col1 * P64_RS + lr0);
          }
          if (row1 < rows) {
            if (col0 < tokens) d[t][2] += __ldcg(bk + (long long) col0 * P64_RS + lr1);
            if (col1 < tokens) d[t][3] += __ldcg(bk + (long long) col1 * P64_RS + lr1);
          }
        }
      }
      if (tid == 0) tickets[tile] = 0;
      #pragma unroll
      for (int t = 0; t < P64_NT; ++t) {
        const int col0 = ct0 + t * 8 + 2 * t4;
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
