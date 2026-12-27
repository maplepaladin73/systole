// Variant matrix for the fused attention walk. Same signature and math as the shipped
// kv_attn_partial_f; each variant changes one thing about the inner loop, so the bench
// isolates it. All must produce the same partial layout.

#define WALK_PARAMS const signed char * __restrict__ cells, const float * __restrict__ scales, \
    const float * q, int kvh, int qh, int lane, int pl, int sub, \
    long long begin, long long end, long long cap, long long windowed

#define WALK_STATE \
  const float * qrow = q + qh * KVC_DIM; \
  const int qoff = sub * 8; \
  const float4 qa = *(const float4 *) (qrow + qoff + 0); \
  const float4 qb = *(const float4 *) (qrow + qoff + 4); \
  float m = -1.0e30f; \
  float l = 0.0f; \
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

#define WALK_STEP(slot, ka, kb, va, vb, live) \
    const signed char * krow = cells + (slot) * 512 + kvh * KVC_DIM + qoff; \
    const char4 ka = *(const char4 *) (krow + 0); \
    const char4 kb = *(const char4 *) (krow + 4); \
    float dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z + qa.w * (float) ka.w \
              + qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z + qb.w * (float) kb.w; \
    for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off); \
    const float s = (live) ? (dot * scales[(slot) * 4 + kvh]) : -1.0e30f; \
    const float mn = fmaxf(m, s); \
    const float corr = __expf(m - mn); \
    const float pw = (live) ? __expf(s - mn) : 0.0f; \
    const signed char * vrow = cells + (slot) * 512 + 256 + kvh * KVC_DIM + qoff; \
    const char4 va = *(const char4 *) (vrow + 0); \
    const char4 vb = *(const char4 *) (vrow + 4); \
    const float w = pw * scales[(slot) * 4 + 2 + kvh]; \
    l = l * corr + pw; \
    a0 = a0 * corr + w * (float) va.x; \
    a1 = a1 * corr + w * (float) va.y; \
    a2 = a2 * corr + w * (float) va.z; \
    a3 = a3 * corr + w * (float) va.w; \
    a4 = a4 * corr + w * (float) vb.x; \
    a5 = a5 * corr + w * (float) vb.y; \
    a6 = a6 * corr + w * (float) vb.z; \
    a7 = a7 * corr + w * (float) vb.w; \
    m = mn;

#define FOLD_AND_STORE \
  const float mo = __shfl_xor_sync(0xffffffffu, m, 16); \
  const float lf = __shfl_xor_sync(0xffffffffu, l, 16); \
  const float mf = fmaxf(m, mo); \
  const float c1 = __expf(m - mf); \
  const float c2 = __expf(mo - mf); \
  const float tf = l * c1 + lf * c2; \
  a0 = a0 * c1 + __shfl_xor_sync(0xffffffffu, a0, 16) * c2; \
  a1 = a1 * c1 + __shfl_xor_sync(0xffffffffu, a1, 16) * c2; \
  a2 = a2 * c1 + __shfl_xor_sync(0xffffffffu, a2, 16) * c2; \
  a3 = a3 * c1 + __shfl_xor_sync(0xffffffffu, a3, 16) * c2; \
  a4 = a4 * c1 + __shfl_xor_sync(0xffffffffu, a4, 16) * c2; \
  a5 = a5 * c1 + __shfl_xor_sync(0xffffffffu, a5, 16) * c2; \
  a6 = a6 * c1 + __shfl_xor_sync(0xffffffffu, a6, 16) * c2; \
  a7 = a7 * c1 + __shfl_xor_sync(0xffffffffu, a7, 16) * c2;

#define KERNEL_BODY(NAME) \
extern "C" __global__ __launch_bounds__(512) void NAME( \
    const signed char * __restrict__ cells, \
    const float * __restrict__ scales, \
    const float * __restrict__ q0, \
    const float * __restrict__ q1, \
    const float * __restrict__ q2, \
    const float * __restrict__ q3, \
    const float * __restrict__ q4, \
    const float * __restrict__ q5, \
    const float * __restrict__ q6, \
    const float * __restrict__ q7, \
    float * __restrict__ part, \
    long long npos, long long cap, long long groups, \
    long long windowed, long long nbatch) { \
  if (blockDim.x != 512) return; \
  const int b = blockIdx.x; \
  const int warp = threadIdx.x >> 5; \
  const int lane = threadIdx.x & 31; \
  const int grp = blockIdx.y; \
  const int kvh = blockIdx.z; \
  const int qh = kvh * KVC_QPERKV + warp; \
  const float * q = (b == 0) ? q0 : (b == 1) ? q1 : (b == 2) ? q2 : (b == 3) ? q3 \
                     : (b == 4) ? q4 : (b == 5) ? q5 : (b == 6) ? q6 : q7; \
  npos += (long long) b; \
  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0; \
  const long long span = npos - lo; \
  const long long per = (span + groups - 1) / groups; \
  const long long begin = lo + (long long) grp * per; \
  long long end = begin + per; \
  if (end > npos) end = npos; \
  const int pl = lane >> 4; \
  const int sub = lane & 15; \
  float * out = part + (((long long) b * 32 + qh) * groups + grp) * (KVC_DIM + 2);

// ---- v1: the shipped kernel -------------------------------------------------
KERNEL_BODY(f_v1)
  WALK_STATE
  for (long long p0 = begin; p0 < end; p0 += 2) {
    long long p = p0 + pl;
    const bool live = (p < end);
    if (!live) p = begin;
    const long long slot = (windowed != 0) ? (p % cap) : p;
    WALK_STEP(slot, ka, kb, va, vb, live)
  }
  FOLD_AND_STORE
  if (lane == 0) { out[0] = mf; out[1] = tf; }
  if (pl == 0) {
    out[2 + qoff + 0] = a0; out[2 + qoff + 1] = a1; out[2 + qoff + 2] = a2; out[2 + qoff + 3] = a3;
    out[2 + qoff + 4] = a4; out[2 + qoff + 5] = a5; out[2 + qoff + 6] = a6; out[2 + qoff + 7] = a7;
  }
}

// ---- linear: the walk without the windowed select, benchmarked on the linear path --
KERNEL_BODY(f_linear)
  WALK_STATE
  for (long long p0 = begin; p0 < end; p0 += 2) {
    long long p = p0 + pl;
    const bool live = (p < end);
    if (!live) p = begin;
    const long long slot = p;
    WALK_STEP(slot, ka, kb, va, vb, live)
  }
  FOLD_AND_STORE
  if (lane == 0) { out[0] = mf; out[1] = tf; }
  if (pl == 0) {
    out[2 + qoff + 0] = a0; out[2 + qoff + 1] = a1; out[2 + qoff + 2] = a2; out[2 + qoff + 3] = a3;
    out[2 + qoff + 4] = a4; out[2 + qoff + 5] = a5; out[2 + qoff + 6] = a6; out[2 + qoff + 7] = a7;
  }
}

// ---- unroll2: the shipped walk, pragma unroll 2 ------------------------------
KERNEL_BODY(f_unroll2)
  WALK_STATE
#pragma unroll 2
  for (long long p0 = begin; p0 < end; p0 += 2) {
    long long p = p0 + pl;
    const bool live = (p < end);
    if (!live) p = begin;
    const long long slot = (windowed != 0) ? (p % cap) : p;
    WALK_STEP(slot, ka, kb, va, vb, live)
  }
  FOLD_AND_STORE
  if (lane == 0) { out[0] = mf; out[1] = tf; }
  if (pl == 0) {
    out[2 + qoff + 0] = a0; out[2 + qoff + 1] = a1; out[2 + qoff + 2] = a2; out[2 + qoff + 3] = a3;
    out[2 + qoff + 4] = a4; out[2 + qoff + 5] = a5; out[2 + qoff + 6] = a6; out[2 + qoff + 7] = a7;
  }
}

// ---- pipe: one iteration of key+value prefetch held in registers ---------------
KERNEL_BODY(f_pipe)
  WALK_STATE
  long long p0 = begin;
  if (p0 < end) {
    long long p = p0 + pl;
    if (p >= end) p = begin;
    const long long slot = (windowed != 0) ? (p % cap) : p;
    const signed char * krow = cells + slot * 512 + kvh * KVC_DIM + qoff;
    const signed char * vrow = cells + slot * 512 + 256 + kvh * KVC_DIM + qoff;
    char4 nka = *(const char4 *) (krow + 0);
    char4 nkb = *(const char4 *) (krow + 4);
    char4 nva = *(const char4 *) (vrow + 0);
    char4 nvb = *(const char4 *) (vrow + 4);
    float ns0 = scales[slot * 4 + kvh];
    float ns1 = scales[slot * 4 + 2 + kvh];
    for (; p0 < end; ) {
      const bool live = (p0 + pl < end);
      const char4 ka = nka, kb = nkb, va = nva, vb = nvb;
      const float s0 = ns0, s1 = ns1;
      p0 += 2;
      if (p0 < end) {
        long long np = p0 + pl;
        if (np >= end) np = begin;
        const long long nslot = (windowed != 0) ? (np % cap) : np;
        const signed char * nkrow = cells + nslot * 512 + kvh * KVC_DIM + qoff;
        const signed char * nvrow = cells + nslot * 512 + 256 + kvh * KVC_DIM + qoff;
        nka = *(const char4 *) (nkrow + 0);
        nkb = *(const char4 *) (nkrow + 4);
        nva = *(const char4 *) (nvrow + 0);
        nvb = *(const char4 *) (nvrow + 4);
        ns0 = scales[nslot * 4 + kvh];
        ns1 = scales[nslot * 4 + 2 + kvh];
      }
      float dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z + qa.w * (float) ka.w
                + qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z + qb.w * (float) kb.w;
      for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float s = live ? (dot * s0) : -1.0e30f;
      const float mn = fmaxf(m, s);
      const float corr = __expf(m - mn);
      const float pw = live ? __expf(s - mn) : 0.0f;
      const float w = pw * s1;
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
  }
  FOLD_AND_STORE
  if (lane == 0) { out[0] = mf; out[1] = tf; }
  if (pl == 0) {
    out[2 + qoff + 0] = a0; out[2 + qoff + 1] = a1; out[2 + qoff + 2] = a2; out[2 + qoff + 3] = a3;
    out[2 + qoff + 4] = a4; out[2 + qoff + 5] = a5; out[2 + qoff + 6] = a6; out[2 + qoff + 7] = a7;
  }
}
