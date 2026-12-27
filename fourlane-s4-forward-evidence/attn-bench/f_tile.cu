
// ---- tile: K/V staged in shared memory, one cooperative request a byte ----------------
// The walk is request-bound, not byte-bound: time is linear in the batch even though every
// position reads the same cells, because each of a block's sixteen warps re-requests the
// sectors the others are still fetching and L1 cannot merge a miss under a miss. Here the
// block loads its tile of positions once, co-operatively and fully coalesced, and the
// sixteen warps compute their query heads' dots from shared memory.
#define TILE_POS 128

extern "C" __global__ __launch_bounds__(512) void f_tile(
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
  if (blockDim.x != 512) return;
  const int b = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = blockIdx.y;
  const int kvh = blockIdx.z;
  const int qh = kvh * KVC_QPERKV + warp;
  const float * q = (b == 0) ? q0 : (b == 1) ? q1 : (b == 2) ? q2 : (b == 3) ? q3
                     : (b == 4) ? q4 : (b == 5) ? q5 : (b == 6) ? q6 : q7;
  npos += (long long) b;
  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;
  const long long span = npos - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > npos) end = npos;

  const float * qrow = q + qh * KVC_DIM;
  const int pl = lane >> 4;
  const int sub = lane & 15;
  const int qoff = sub * 8;
  const float4 qa = *(const float4 *) (qrow + qoff + 0);
  const float4 qb = *(const float4 *) (qrow + qoff + 4);
  float m = -1.0e30f;
  float l = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  __shared__ signed char tile[TILE_POS][256];
  __shared__ float tks[TILE_POS];
  __shared__ float tvs[TILE_POS];
  const int tid = threadIdx.x;

  for (long long t0 = begin; t0 < end; t0 += TILE_POS) {
    long long t1 = t0 + TILE_POS;
    if (t1 > end) t1 = end;
    const int tn = (int) (t1 - t0);
    // one thread a sixteen-byte chunk: position p's key in the first eight, its value in the
    // second, so the sixteen chunks of a position are two contiguous 128-byte spans.
    const int chunks = tn * 16;
    for (int u = tid; u < chunks; u += 512) {
      const int pl_ = u >> 4;
      const int c = u & 15;
      const long long p = t0 + pl_;
      const long long slot = (windowed != 0) ? (p % cap) : p;
      const uint4 v = *(const uint4 *) (cells + slot * 512 + kvh * KVC_DIM
                                        + (c < 8 ? c * 16 : 128 + (c - 8) * 16));
      *(uint4 *) (&tile[pl_][c * 16]) = v;
    }
    for (int pl_ = tid; pl_ < tn; pl_ += 512) {
      const long long p = t0 + pl_;
      const long long slot = (windowed != 0) ? (p % cap) : p;
      tks[pl_] = scales[slot * 4 + kvh];
      tvs[pl_] = scales[slot * 4 + 2 + kvh];
    }
    __syncthreads();

    for (int pi = 0; pi < tn; pi += 2) {
      const int pa = pi + pl;
      const bool live = (pa < tn);
      const int pc = live ? pa : 0;
      const signed char * krow = &tile[pc][0] + qoff;
      const char4 ka = *(const char4 *) (krow + 0);
      const char4 kb = *(const char4 *) (krow + 4);
      float dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z + qa.w * (float) ka.w
                + qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z + qb.w * (float) kb.w;
      for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float s = live ? (dot * tks[pc]) : -1.0e30f;
      const float mn = fmaxf(m, s);
      const float corr = __expf(m - mn);
      const float pw = live ? __expf(s - mn) : 0.0f;
      const signed char * vrow = &tile[pc][128] + qoff;
      const char4 va = *(const char4 *) (vrow + 0);
      const char4 vb = *(const char4 *) (vrow + 4);
      const float w = pw * tvs[pc];
      l = l * corr + pw;
      a0 = a0 * corr + w * (float) va.x;
      a1 = a1 * corr + w * (float) va.y;
      a2 = a2 * corr + w * (float) va.z;
      a3 = a3 * corr + w * (float) va.w;
      a4 = a4 * corr + w * (float) vb.x;
      a5 = a5 * corr + w * (float) vb.y;
      a6 = a6 * corr + w * (float) vb.z;
      a7 = a7 * corr + w * (float) vb.w;
      m = mn;
    }
    __syncthreads();
  }

  const float mo = __shfl_xor_sync(0xffffffffu, m, 16);
  const float lf = __shfl_xor_sync(0xffffffffu, l, 16);
  const float mf = fmaxf(m, mo);
  const float c1 = __expf(m - mf);
  const float c2 = __expf(mo - mf);
  const float tf = l * c1 + lf * c2;
  a0 = a0 * c1 + __shfl_xor_sync(0xffffffffu, a0, 16) * c2;
  a1 = a1 * c1 + __shfl_xor_sync(0xffffffffu, a1, 16) * c2;
  a2 = a2 * c1 + __shfl_xor_sync(0xffffffffu, a2, 16) * c2;
  a3 = a3 * c1 + __shfl_xor_sync(0xffffffffu, a3, 16) * c2;
  a4 = a4 * c1 + __shfl_xor_sync(0xffffffffu, a4, 16) * c2;
  a5 = a5 * c1 + __shfl_xor_sync(0xffffffffu, a5, 16) * c2;
  a6 = a6 * c1 + __shfl_xor_sync(0xffffffffu, a6, 16) * c2;
  a7 = a7 * c1 + __shfl_xor_sync(0xffffffffu, a7, 16) * c2;

  float * out = part + (((long long) b * 32 + qh) * groups + grp) * (KVC_DIM + 2);
  if (lane == 0) {
    out[0] = mf;
    out[1] = tf;
  }
  if (pl == 0) {
    out[2 + qoff + 0] = a0;
    out[2 + qoff + 1] = a1;
    out[2 + qoff + 2] = a2;
    out[2 + qoff + 3] = a3;
    out[2 + qoff + 4] = a4;
    out[2 + qoff + 5] = a5;
    out[2 + qoff + 6] = a6;
    out[2 + qoff + 7] = a7;
  }
}
