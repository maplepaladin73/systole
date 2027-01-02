// gemm_nvfp4_w8a16: the tensor-core W4A16 decode weight kernel for EIGHT lanes (P4).
//
// The 8-lane twin of gemm_nvfp4_w4a16 (8.77-8.82, P0). The mma m16n8k16's N=8
// column tile already has eight columns; the w4 kernel only fills four of them
// (token column g4, g4 < 4) and pads the rest. Here all eight g4 < 8 are live:
// token column g4 = lane's activation, and the D fragment's columns 2*t4 and
// 2*t4+1 (t4 = 0..3) cover tokens 0..7 -- the same d0..d3 registers, so the
// weight read, the in-register E2M1/E4M3 decode and the mma order are
// byte-for-byte the w4 kernel's arithmetic for lane g4.
//
// What changes against w4a16_kernel.cu:
//   * eight activation vectors x0..x7 and eight outputs y0..y7;
//   * each of the four warps stages two tokens' chunks into shared f16 (warp w
//     handles tokens w and w+4: two float4 pairs a chunk, one chunk ahead);
//   * the group loop reads sxf[cb][g4 * CH] with no g4 < 4 guard;
//   * the epilogues (ks == 1 and split-K) write all four token pairs
//     (2*t4, 2*t4+1) through an eight-way y select, and the split-K partial is
//     [slice][lane][row] with pstride = rows * 8 (host pbytes rows*32*ks).
//
// Technique credit (unchanged from w4a16): basalt src/kernels/cuda/window_gemm.cuh
// (cp_async/cp_commit/cp_wait/swz, MIT), cutlass examples/79a block-scaled GEMM
// (BSD-3), vLLM Marlin fp4 (Apache-2.0), llama.cpp mmvq.cu (MIT).
//
// Plan A (BLOOD_W8A16_SWZ, default off): bank-conflict variant.  The shipped
// scode row stride (128 B) and sxf token row stride (512 B) are both multiples
// of 128 B, the width of all 32 banks, so a warp's eight g4 rows hit the same
// banks.  The SWZ instantiation XOR-swizzles the eight 16-byte code pieces of
// every 128 B row by (row & 7), and pads the sxf token row from 256 to 264
// halves (528 B, a 4-bank shift), so the eight g4 rows occupy distinct banks.
// Address-only: the arithmetic and K order are unchanged; the default
// instantiation keeps the shipped layout and its 46,084 B of shared memory.
// Technique credit: basalt window_gemm.cuh swz (MIT); the p64 v3 row-padding
// analysis in this file.

__device__ __forceinline__ unsigned short w8_f16(float v) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return h;
}

// Branchless E2M1 pair -> f16x2 (the PRMT-table technique: basalt
// nvfp4_grouped_mma.cuh e2m1x2_half2, vLLM Marlin fp4, llama.cpp mmvq.cu; the
// magnitude table is the 8 f16 high bytes {0, 38, 3C, 3E, 40, 42, 44, 46}x100).
// Two E2M1 codes in the low nibbles of w: result half0 = code in bits 0..3,
// half1 = code in bits 4..7; sign is bit 3 (half0) / bit 7 (half1).
__device__ __forceinline__ unsigned w8_e2m1x2_f16x2(unsigned w) {
  // select the two high bytes of the f16 values; the f16 low byte is always 0
  const unsigned hi = __byte_perm(0x3E3C3800u, 0x46444240u,
                                  ((w & 7u) << 4) | (((w >> 4) & 7u) << 12));
  // place the two high bytes in bits 8..15 of each half; sign bits at 15 / 31
  const unsigned out = (hi & 0xFF00FF00u);
  return out | ((w & 8u) << 12) | ((w & 0x80u) << 24);
}

// E4M3 byte -> exact f16 bits, branchless (bit arithmetic: f16 = (s<<15) |
// ((e+8)<<10) | (m<<7); subnormal e=0 is a high-byte table, low byte 0).
__device__ __forceinline__ unsigned w8_e4m3_f16(unsigned char b) {
  const unsigned u = (unsigned) b;
  const unsigned s = (u & 0x80u) << 8;
  const unsigned norm = ((u & 0x7Fu) << 7) + 0x2000u;
  // subnormal high-byte table: 00 18 1c 1e 20 21 22 23 for m = 0..7 (low byte 0)
  const unsigned subhi = __byte_perm(0x1E1C1800u, 0x23222120u, u & 7u);
  const unsigned sub = (subhi & 0xFFu) << 8;
  const unsigned bits = ((u & 0x78u) != 0u) ? norm : sub;   // selp
  return bits | s;
}

// A code byte -> two f16 values as one f16x2 (low nibble = dim 2k, high = 2k+1).
__device__ __forceinline__ unsigned w8_byte_f16x2(unsigned byte) {
  return w8_e2m1x2_f16x2(byte & 0xFFu);
}

// The E4M3 scale byte -> its exact value as f16, broadcast to both halves.
__device__ __forceinline__ unsigned w8_sc_f16x2(unsigned char b) {
  const unsigned h = w8_e4m3_f16(b) & 0xFFFFu;
  return h | (h << 16);
}

// 8.81: the same mapping as a 256-entry shared table (f16x2 broadcast, 1 KB).
// Initialized once per block by the 128 threads (2 entries each); the group loop
// then does one LDS.U32 per row instead of ~13 ALU ops per scale decode. The
// table is bit-identical to w8_e4m3_f16 for all 256 bytes.
__device__ __forceinline__ unsigned w8_sc_table_entry(unsigned b) {
  const unsigned h = w8_e4m3_f16((unsigned char) b) & 0xFFFFu;
  return h | (h << 16);
}

// 8.81b: the code-byte -> f16x2 table (256 entries, 1 KB), bit-identical to
// w8_byte_f16x2 over all 256 byte values: replaces the PRMT + shift/mask chain
// in the group loop with one LDS.U32.
__device__ __forceinline__ unsigned w8_byte_table_entry(unsigned b) {
  return w8_byte_f16x2(b & 0xFFu);
}

// cp.async with a bounded source: 16 bytes codes (cg) or 8 bytes scales (ca); src=0
// zero-fills (the PTX src-size argument), so a tail chunk needs no branch in the
// consumer and no extra commit accounting.
__device__ __forceinline__ void w8_cp16(unsigned smem, const void * gmem, bool live) {
  if (live) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem), "l"(gmem));
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(smem), "l"(gmem));
  }
}
__device__ __forceinline__ void w8_cp8(unsigned smem, const void * gmem, bool live) {
  if (live) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem), "l"(gmem));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 0;\n" ::"r"(smem), "l"(gmem));
  }
}
__device__ __forceinline__ void w8_commit(void) {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void w8_wait(void) {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

#define W8_RS 64
#define W8_CH 256
#define W8_ST 4
#define W8_CB (W8_CH / 2)                 // 128 B of codes a row a chunk
#define W8_SC (W8_CH / 16)               // 16 scale bytes a row a chunk
#define W8_XSTRIDE 264                     // SWZ: 256 + 8 halves (528 B) = 4-bank row shift

// 8.80: split-K. grid.x = tiles * ks (tile fast bit: tile = blockIdx.x % tiles,
// slice = blockIdx.x / tiles, so the blocks running together share one row
// tile's codes in L2). Slice s owns chunks [s*cps, min((s+1)*cps, nchunk)),
// cps = ceil(nchunk / ks). ks == 1 is the shipped 8.79 path (shipped epilogue).
// ks > 1: the slice's f32 accumulators go to partial[slice][lane][row], one
// ticket a row tile (atomicAdd); the last arriving slice sums partials
// 0..ks-1 in slice order (the unsplit K order) x ts into the real outputs and
// resets the ticket. Technique credit: basalt window_gemm.cuh:473-540 (ks/cps
// slices, workspace partials, ticket writer, __ldcg slice-order sums, MIT);
// llama.cpp ggml-cuda/conv3d.cu:237-260,343-356 (two-phase split-K bounds).
// Template on SWZ: false is the shipped layout; true is BLOOD_W8A16_SWZ.
template <bool SWZ>
__device__ __forceinline__ void gemm_nvfp4_w8a16_body(
    const unsigned char * __restrict__ codes,
    const unsigned char * __restrict__ scales,
    const float * __restrict__ x0, const float * __restrict__ x1,
    const float * __restrict__ x2, const float * __restrict__ x3,
    const float * __restrict__ x4, const float * __restrict__ x5,
    const float * __restrict__ x6, const float * __restrict__ x7,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int ks, float * __restrict__ partial,
    int * __restrict__ tickets) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;              // 0..3: m-tile of 16 rows
  const int lane = tid & 31;
  const int g4 = lane >> 2;               // 0..7: row-in-fragment / token column
  const int t4 = lane & 3;                // 0..3: k-pair index

  const int tiles = (rows + W8_RS - 1) / W8_RS;
  const int tile = blockIdx.x % tiles;
  const int slice = blockIdx.x / tiles;   // 0..ks-1
  const int first = tile * W8_RS;
  const int groups = cols >> 4;
  const int nchunk = (groups + 15) >> 4;
  // this slice's chunk range [c_lo, c_hi) of the global chunk list
  const int cps = (nchunk + ks - 1) / ks;
  const int c_lo = slice * cps;
  int c_hi = c_lo + cps;
  if (c_hi > nchunk) c_hi = nchunk;
  const int nloc = (c_lo < c_hi) ? (c_hi - c_lo) : 0;
  const long long halfcols = (long long) (cols >> 1);

  // 16-byte aligned code rows (the swizzle groups are 8 bytes; a row may have an
  // odd half-length at cols % 32 != 0 -- the pack's cols are multiples of 256).
  __shared__ __align__(16) unsigned char scode[W8_ST][W8_RS * W8_CB];
  __shared__ __align__(16) unsigned char sscale[W8_ST][W8_RS * W8_SC];
  // 8.81: scale-byte -> f16x2 table (1 KB), bit-identical to w8_sc_f16x2.
  __shared__ __align__(16) unsigned s_tab[256];
  // 8.82: the chunk's activations as f16, converted once per block (two float4
  // loads a thread) -- the group loop reads two LDS.U32 per group instead of
  // converting its own 64 values and 32 LDG.64 a thread a chunk.
  // The SWZ variant pads each 256-half token row to 264 halves; the default
  // instantiation's bound folds back to exactly 8 * W8_CH.
  constexpr int W8_XS = SWZ ? W8_XSTRIDE : W8_CH;
  __shared__ __align__(16) unsigned short sxf[2][8 * W8_XS];
  #pragma unroll
  for (int k = 0; k < 2; ++k) {
    const unsigned idx = (unsigned) (tid + k * 128);
    s_tab[idx] = w8_sc_table_entry(idx);
  }
  __syncthreads();

  // ---- staging: 128 threads copy 8192 B codes + 1024 B scales a stage ---------
  // codes: p = tid + 128*i over the block's 512 16-byte pieces, piece p row p>>3,
  //        byte offset (p&7)*16 within the 128 B chunk; SWZ permutes the 16-byte
  //        destination piece q ^ (r & 7); off is the unswizzled default path.
  // scales: tid < 64 -> rows 0..63 both halves? 64 rows x 16 B = 1024 B = 128 x 8 B:
  //        p = tid: row p>>1, half p&1 (8 B each) -> one 8 B cp.async.ca a thread.
  const int s_p = tid;                     // 0..127
  auto w8_stage = [&](int c, int slot) {
    const int gc = c_lo + c;               // global chunk of this slice-local chunk
    const long long cb = (long long) gc * W8_CB;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int p = s_p + k * 128;         // 0..511
      const int r = p >> 3;                // 0..63
      const int q = p & 7;                 // 0..7 16-byte piece in the 128 B row
      const int qs = SWZ ? (q ^ (r & 7)) : q;
      const int row = first + r;
      const long long off = cb + (long long) (q << 4);
      const bool live = (row < rows) && (off + 16 <= halfcols);
      const unsigned char * src = codes + (long long) (live ? row : 0) * halfcols + (live ? off : 0);
      const unsigned dst = (unsigned) __cvta_generic_to_shared(&scode[slot][r * W8_CB + (qs << 4)]);
      w8_cp16(dst, src, live);
    }
    {
      const int r = s_p >> 1;              // 0..63
      const int h = s_p & 1;               // 0..1: 8-byte half
      const int row = first + r;
      const long long goff = (long long) gc * W8_SC + (long long) (h << 3);
      const bool live = (row < rows) && (goff + 8 <= groups);
      const unsigned char * src = scales + (long long) (live ? row : 0) * groups + (live ? goff : 0);
      const unsigned dst = (unsigned) __cvta_generic_to_shared(&sscale[slot][r * W8_SC + (h << 3)]);
      w8_cp8(dst, src, live);
    }
    w8_commit();
  };

  // prologue: ST stages in flight (each its own commit group), as the 8.76 ring:
  // chunk c's group is the oldest of ST pending at the top of iteration c, so
  // wait_group(ST-1) leaves ST-1 newer groups in flight and retires chunk c.
  #pragma unroll
  for (int i = 0; i < W8_ST; ++i) {
    if (i < nloc) w8_stage(i, i);
    else w8_commit();                         // keep the positional group count
  }

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  // ---- activation path (8.82 shape, eight lanes) ---------------------------
  // mma.m16n8k16, 16 rows x 16 K: lane (g4, t4) holds weight rows g4 / g4+8 at
  // K slots {2t4, 2t4+1} and {8+2t4, 8+2t4+1}, so its B fragment is those four
  // activations of token column g4 -- here all eight columns 0..7 are live (in
  // w4a16 columns 4..7 were padding). A CH=256 chunk = 16 groups = 256 floats
  // a token; the block converts all 8 x 256 to f16 into shared memory at the
  // chunk top. Warp w (0..3) stages tokens w and w+4: 16 values a thread, four
  // float4 loads (two tokens), one chunk ahead in registers (8.82b), so the
  // chunk-top conversion never waits on DRAM.
  const int tkl = tid >> 5;               // warp 0..3: stages tokens tkl and tkl+4
  const int xoff = (tid & 31) * 8;        // 8 values a thread a token
  const float * xsA = (tkl == 0) ? x0 : (tkl == 1) ? x1 : (tkl == 2) ? x2 : x3;
  const float * xsB = (tkl == 0) ? x4 : (tkl == 1) ? x5 : (tkl == 2) ? x6 : x7;
  float4 xpa, xpb, xpc, xpd;
  auto w8_load8 = [&](const float * xsrc, int kbase, float4 & a, float4 & b) {
    a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (kbase + 7 < cols) {
      a = *(const float4 *) (xsrc + kbase);
      b = *(const float4 *) (xsrc + kbase + 4);
    } else {
      if (kbase + 0 < cols) a.x = xsrc[kbase + 0];
      if (kbase + 1 < cols) a.y = xsrc[kbase + 1];
      if (kbase + 2 < cols) a.z = xsrc[kbase + 2];
      if (kbase + 3 < cols) a.w = xsrc[kbase + 3];
      if (kbase + 4 < cols) b.x = xsrc[kbase + 4];
      if (kbase + 5 < cols) b.y = xsrc[kbase + 5];
      if (kbase + 6 < cols) b.z = xsrc[kbase + 6];
      if (kbase + 7 < cols) b.w = xsrc[kbase + 7];
    }
  };
  auto w8_prefx = [&](int cc) {
    const int kbase = ((c_lo + cc) << 8) + xoff;
    w8_load8(xsA, kbase, xpa, xpb);
    w8_load8(xsB, kbase, xpc, xpd);
  };
  auto w8_putx = [&](int b, int cc) {
    uint4 pack, pack2;
    pack.x = (unsigned) w8_f16(xpa.x) | (((unsigned) w8_f16(xpa.y)) << 16);
    pack.y = (unsigned) w8_f16(xpa.z) | (((unsigned) w8_f16(xpa.w)) << 16);
    pack.z = (unsigned) w8_f16(xpb.x) | (((unsigned) w8_f16(xpb.y)) << 16);
    pack.w = (unsigned) w8_f16(xpb.z) | (((unsigned) w8_f16(xpb.w)) << 16);
    *(uint4 *) &sxf[b][tkl * W8_XS + xoff] = pack;
    pack2.x = (unsigned) w8_f16(xpc.x) | (((unsigned) w8_f16(xpc.y)) << 16);
    pack2.y = (unsigned) w8_f16(xpc.z) | (((unsigned) w8_f16(xpc.w)) << 16);
    pack2.z = (unsigned) w8_f16(xpd.x) | (((unsigned) w8_f16(xpd.y)) << 16);
    pack2.w = (unsigned) w8_f16(xpd.z) | (((unsigned) w8_f16(xpd.w)) << 16);
    *(uint4 *) &sxf[b][(tkl + 4) * W8_XS + xoff] = pack2;
  };

  // chunk c computing on (x0, x1) while chunk nc's x prefetches into (n0, n1)
  auto w8_chunk = [&](int c, int cb) {
    const int slot = c % W8_ST;
    // 8.76 ordering: wait for chunk c, barrier, compute it, barrier, then issue
    // chunk c + ST into the freed stage and commit.  The trailing barrier is
    // what guarantees no thread is still reading the stage being overwritten.
    if (c + W8_ST <= nloc) w8_wait<W8_ST - 1>();
    else w8_wait<0>();
    __syncthreads();
    w8_putx(cb, c);
    if (c + 1 < nloc) w8_prefx(c + 1);
    __syncthreads();

    // per group g in this chunk (16 groups): one mma m16n8k16 over the 16-value
    // window.
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
      const int gi = ((c_lo + c) << 4) + g;  // global group index
      if (gi >= groups) break;
      const int r0 = warp * 16 + g4;
      const int r1 = r0 + 8;
      // SWZ: the lane's 16-byte piece in each row is ((g >> 1) ^ g4); r1 has
      // the same low three bits as r0, so both rows use the same offset.
      const int goff = SWZ ? ((((g >> 1) ^ g4) << 4) + ((g & 1) << 3) + 2 * t4)
                           : (g * 8 + 2 * t4);
      // the lane's two code bytes in the group: device positions 2*t4, 2*t4+1
      const unsigned short pair =
          *(const unsigned short *) (&scode[slot][r0 * W8_CB + goff]);
      const unsigned scb = sscale[slot][r0 * W8_SC + g];
      const unsigned w0 = w8_byte_f16x2(pair & 0xffu);
      const unsigned w1 = w8_byte_f16x2(pair >> 8);
      const unsigned sc2 = s_tab[scb];
      unsigned a0, a2;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a0) : "r"(w0), "r"(sc2));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a2) : "r"(w1), "r"(sc2));

      const unsigned short pair1 =
          *(const unsigned short *) (&scode[slot][r1 * W8_CB + goff]);
      const unsigned scb1 = sscale[slot][r1 * W8_SC + g];
      const unsigned u0 = w8_byte_f16x2(pair1 & 0xffu);
      const unsigned u1 = w8_byte_f16x2(pair1 >> 8);
      const unsigned sc2b = s_tab[scb1];
      unsigned a1, a3;
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a1) : "r"(u0), "r"(sc2b));
      asm("mul.f16x2 %0, %1, %2;" : "=r"(a3) : "r"(u1), "r"(sc2b));

      // activation: this lane's two f16x2 pairs of the group from shared
      // (token column g4; all eight columns are live here)
      const unsigned short * xr = &sxf[cb][g4 * W8_XS + g * 16];
      const unsigned b0 = *(const unsigned *) (xr + 2 * t4);
      const unsigned b1 = *(const unsigned *) (xr + 8 + 2 * t4);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __syncthreads();
    const int cnext = c + W8_ST;
    if (cnext < nloc) w8_stage(cnext, cnext % W8_ST);
    else w8_commit();                         // positional group count stays ST ahead
  };

  if (nloc > 0) w8_prefx(0);
  for (int c = 0; c < nloc; ++c) w8_chunk(c, c & 1);
  w8_wait<0>();

  // epilogue: D fragment layout for m16n8k16: lane (g4, t4) holds
  //   d0 = D[row g4][col 2t4], d1 = D[row g4][col 2t4+1]
  //   d2 = D[row g4+8][col 2t4], d3 = D[row g4+8][col 2t4+1]
  const int row0 = first + warp * 16 + g4;
  const int row1 = row0 + 8;
  // token columns 0..7: pair tok0 = 2*t4 (t4 = 0..3); column pairs are (0,1)..(6,7)
  const int tok0 = 2 * t4;
  float * const ya8 = (tok0 == 0) ? y0 : (tok0 == 2) ? y2 : (tok0 == 4) ? y4 : y6;
  float * const yb8 = (tok0 == 0) ? y1 : (tok0 == 2) ? y3 : (tok0 == 4) ? y5 : y7;
  if (ks == 1) {
    // unsplit epilogue: no partials, no tickets
    if (row0 < rows) {
      ya8[row0] = d0 * ts;
      yb8[row0] = d1 * ts;
    }
    if (row1 < rows) {
      ya8[row1] = d2 * ts;
      yb8[row1] = d3 * ts;
    }
    return;
  }

  // split-K epilogue. partial is laid out [slice][lane][row] so a slice's
  // eight token columns are separate contiguous runs (coalesced 4-byte stores).
  const long long pstride = (long long) rows * 8;
  {
    float * pa = partial + (long long) slice * pstride + (long long) tok0 * rows;
    float * pb = pa + rows;
    if (row0 < rows) {
      pa[row0] = d0;
      pb[row0] = d1;
    }
    if (row1 < rows) {
      pa[row1] = d2;
      pb[row1] = d3;
    }
  }
  // Publish this slice's partials, then take the tile's ticket. The last slice
  // to arrive sums slices 0..ks-1 in K order (each slice's accumulators are the
  // f32 mma accumulators, so adding them in slice order reproduces the unsplit
  // K order) and writes * ts into the real outputs.
  __shared__ int w8_last;
  __syncthreads();
  if (tid == 0) {
    __threadfence();                        // publish this slice's partials (device scope)
    w8_last = (atomicAdd(tickets + tile, 1) == ks - 1) ? 1 : 0;
  }
  __syncthreads();
  if (w8_last) {
    __threadfence();                        // acquire the other slices' partials
  }
  if (w8_last) {
    {
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      for (int s = 0; s < ks; ++s) {
        const float * pa = partial + (long long) s * pstride + (long long) tok0 * rows;
        const float * pb = pa + rows;
        if (row0 < rows) {
          acc0 += __ldcg(pa + row0);
          acc1 += __ldcg(pb + row0);
        }
        if (row1 < rows) {
          acc2 += __ldcg(pa + row1);
          acc3 += __ldcg(pb + row1);
        }
      }
      if (row0 < rows) {
        ya8[row0] = acc0 * ts;
        yb8[row0] = acc1 * ts;
      }
      if (row1 < rows) {
        ya8[row1] = acc2 * ts;
        yb8[row1] = acc3 * ts;
      }
    }
    if (tid == 0) tickets[tile] = 0;          // reusable workspace (after our reads)
  }
}

// Two extern "C" entry points: the shipped kernel keeps SWZ=false, and the
// env-gated BLOOD_W8A16_SWZ path launches SWZ=true.  Separate kernels let the
// default instantiation keep its exact address arithmetic and shared memory.
extern "C" __global__ __launch_bounds__(128) void gemm_nvfp4_w8a16(
    const unsigned char * __restrict__ codes,
    const unsigned char * __restrict__ scales,
    const float * __restrict__ x0, const float * __restrict__ x1,
    const float * __restrict__ x2, const float * __restrict__ x3,
    const float * __restrict__ x4, const float * __restrict__ x5,
    const float * __restrict__ x6, const float * __restrict__ x7,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int ks, float * __restrict__ partial,
    int * __restrict__ tickets) {
  gemm_nvfp4_w8a16_body<false>(codes, scales,
      x0, x1, x2, x3, x4, x5, x6, x7,
      y0, y1, y2, y3, y4, y5, y6, y7,
      rows, cols, ts, ks, partial, tickets);
}

extern "C" __global__ __launch_bounds__(128) void gemm_nvfp4_w8a16_swz(
    const unsigned char * __restrict__ codes,
    const unsigned char * __restrict__ scales,
    const float * __restrict__ x0, const float * __restrict__ x1,
    const float * __restrict__ x2, const float * __restrict__ x3,
    const float * __restrict__ x4, const float * __restrict__ x5,
    const float * __restrict__ x6, const float * __restrict__ x7,
    float * __restrict__ y0, float * __restrict__ y1,
    float * __restrict__ y2, float * __restrict__ y3,
    float * __restrict__ y4, float * __restrict__ y5,
    float * __restrict__ y6, float * __restrict__ y7,
    int rows, int cols, float ts, int ks, float * __restrict__ partial,
    int * __restrict__ tickets) {
  gemm_nvfp4_w8a16_body<true>(codes, scales,
      x0, x1, x2, x3, x4, x5, x6, x7,
      y0, y1, y2, y3, y4, y5, y6, y7,
      rows, cols, ts, ks, partial, tickets);
}

