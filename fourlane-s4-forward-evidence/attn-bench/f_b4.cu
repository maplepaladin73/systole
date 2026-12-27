
// ---- b4: four pair-iterations batched, all loads issued before any processing -------------
// The walk is DRAM-latency-bound: a half-warp issues its position's loads and waits ~1450
// cycles for them, and nothing about occupancy or subdivision changes the total, which is
// chains x latency / resident warps. Batching four pair-iterations issues eight positions'
// loads together, so one latency serves four times the work.
extern "C" __global__ __launch_bounds__(512) void f_b4(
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

  long long p0 = begin;
  // the batch: eight positions in flight, this lane's eight key bytes and eight value bytes
  // for its half-warp's four positions, issued as one group of loads.
  for (; p0 + 6 < end; p0 += 8) {
    const long long p1 = p0 + 2 * pl;
    const long long p2 = p1 + 2;
    const long long p3 = p2 + 2;
    const long long p4 = p3 + 2;
    const long long s1 = (windowed != 0) ? (p1 % cap) : p1;
    const long long s2 = (windowed != 0) ? (p2 % cap) : p2;
    const long long s3 = (windowed != 0) ? (p3 % cap) : p3;
    const long long s4 = (windowed != 0) ? (p4 % cap) : p4;
    const signed char * kr1 = cells + s1 * 512 + kvh * KVC_DIM + qoff;
    const signed char * kr2 = cells + s2 * 512 + kvh * KVC_DIM + qoff;
    const signed char * kr3 = cells + s3 * 512 + kvh * KVC_DIM + qoff;
    const signed char * kr4 = cells + s4 * 512 + kvh * KVC_DIM + qoff;
    const char4 ka1 = *(const char4 *) (kr1 + 0);
    const char4 kb1 = *(const char4 *) (kr1 + 4);
    const char4 ka2 = *(const char4 *) (kr2 + 0);
    const char4 kb2 = *(const char4 *) (kr2 + 4);
    const char4 ka3 = *(const char4 *) (kr3 + 0);
    const char4 kb3 = *(const char4 *) (kr3 + 4);
    const char4 ka4 = *(const char4 *) (kr4 + 0);
    const char4 kb4 = *(const char4 *) (kr4 + 4);
    const char4 va1 = *(const char4 *) (kr1 + 256);
    const char4 vb1 = *(const char4 *) (kr1 + 260);
    const char4 va2 = *(const char4 *) (kr2 + 256);
    const char4 vb2 = *(const char4 *) (kr2 + 260);
    const char4 va3 = *(const char4 *) (kr3 + 256);
    const char4 vb3 = *(const char4 *) (kr3 + 260);
    const char4 va4 = *(const char4 *) (kr4 + 256);
    const char4 vb4 = *(const char4 *) (kr4 + 260);
    const float k1 = scales[s1 * 4 + kvh];
    const float k2 = scales[s2 * 4 + kvh];
    const float k3 = scales[s3 * 4 + kvh];
    const float k4 = scales[s4 * 4 + kvh];
    const float v1 = scales[s1 * 4 + 2 + kvh];
    const float v2 = scales[s2 * 4 + 2 + kvh];
    const float v3 = scales[s3 * 4 + 2 + kvh];
    const float v4 = scales[s4 * 4 + 2 + kvh];
    const float4 qas[4] = {qa, qa, qa, qa};
    (void) qas;

    // position p1
    {
      float dot = qa.x * (float) ka1.x + qa.y * (float) ka1.y + qa.z * (float) ka1.z + qa.w * (float) ka1.w
                + qb.x * (float) kb1.x + qb.y * (float) kb1.y + qb.z * (float) kb1.z + qb.w * (float) kb1.w;
      for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float s = dot * k1;
      const float mn = fmaxf(m, s);
      const float corr = __expf(m - mn);
      const float pw = __expf(s - mn);
      const float w = pw * v1;
      l = l * corr + pw;
      a0 = a0 * corr + w * (float) va1.x;
      a1 = a1 * corr + w * (float) va1.y;
      a2 = a2 * corr + w * (float) va1.z;
      a3 = a3 * corr + w * (float) va1.w;
      a4 = a4 * corr + w * (float) vb1.x;
      a5 = a5 * corr + w * (float) vb1.y;
      a6 = a6 * corr + w * (float) vb1.z;
      a7 = a7 * corr + w * (float) vb1.w;
      m = mn;
    }
    {
      float dot = qa.x * (float) ka2.x + qa.y * (float) ka2.y + qa.z * (float) ka2.z + qa.w * (float) ka2.w
                + qb.x * (float) kb2.x + qb.y * (float) kb2.y + qb.z * (float) kb2.z + qb.w * (float) kb2.w;
      for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float s = dot * k2;
      const float mn = fmaxf(m, s);
      const float corr = __expf(m - mn);
      const float pw = __expf(s - mn);
      const float w = pw * v2;
      l = l * corr + pw;
      a0 = a0 * corr + w * (float) va2.x;
      a1 = a1 * corr + w * (float) va2.y;
      a2 = a2 * corr + w * (float) va2.z;
      a3 = a3 * corr + w * (float) va2.w;
      a4 = a4 * corr + w * (float) vb2.x;
      a5 = a5 * corr + w * (float) vb2.y;
      a6 = a6 * corr + w * (float) vb2.z;
      a7 = a7 * corr + w * (float) vb2.w;
      m = mn;
    }
    {
      float dot = qa.x * (float) ka3.x + qa.y * (float) ka3.y + qa.z * (float) ka3.z + qa.w * (float) ka3.w
                + qb.x * (float) kb3.x + qb.y * (float) kb3.y + qb.z * (float) kb3.z + qb.w * (float) kb3.w;
      for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float s = dot * k3;
      const float mn = fmaxf(m, s);
      const float corr = __expf(m - mn);
      const float pw = __expf(s - mn);
      const float w = pw * v3;
      l = l * corr + pw;
      a0 = a0 * corr + w * (float) va3.x;
      a1 = a1 * corr + w * (float) va3.y;
      a2 = a2 * corr + w * (float) va3.z;
      a3 = a3 * corr + w * (float) va3.w;
      a4 = a4 * corr + w * (float) vb3.x;
      a5 = a5 * corr + w * (float) vb3.y;
      a6 = a6 * corr + w * (float) vb3.z;
      a7 = a7 * corr + w * (float) vb3.w;
      m = mn;
    }
    {
      float dot = qa.x * (float) ka4.x + qa.y * (float) ka4.y + qa.z * (float) ka4.z + qa.w * (float) ka4.w
                + qb.x * (float) kb4.x + qb.y * (float) kb4.y + qb.z * (float) kb4.z + qb.w * (float) kb4.w;
      for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float s = dot * k4;
      const float mn = fmaxf(m, s);
      const float corr = __expf(m - mn);
      const float pw = __expf(s - mn);
      const float w = pw * v4;
      l = l * corr + pw;
      a0 = a0 * corr + w * (float) va4.x;
      a1 = a1 * corr + w * (float) va4.y;
      a2 = a2 * corr + w * (float) va4.z;
      a3 = a3 * corr + w * (float) va4.w;
      a4 = a4 * corr + w * (float) vb4.x;
      a5 = a5 * corr + w * (float) vb4.y;
      a6 = a6 * corr + w * (float) vb4.z;
      a7 = a7 * corr + w * (float) vb4.w;
      m = mn;
    }
  }
  // the tail: fewer than eight positions left, one pair at a time
  for (; p0 < end; p0 += 2) {
    long long p = p0 + pl;
    const bool live = (p < end);
    if (!live) p = begin;
    const long long slot = (windowed != 0) ? (p % cap) : p;
    const signed char * krow = cells + slot * 512 + kvh * KVC_DIM + qoff;
    const char4 ka = *(const char4 *) (krow + 0);
    const char4 kb = *(const char4 *) (krow + 4);
    float dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z + qa.w * (float) ka.w
              + qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z + qb.w * (float) kb.w;
    for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float s = live ? (dot * scales[slot * 4 + kvh]) : -1.0e30f;
    const float mn = fmaxf(m, s);
    const float corr = __expf(m - mn);
    const float pw = live ? __expf(s - mn) : 0.0f;
    const signed char * vrow = cells + slot * 512 + 256 + kvh * KVC_DIM + qoff;
    const char4 va = *(const char4 *) (vrow + 0);
    const char4 vb = *(const char4 *) (vrow + 4);
    const float w = pw * scales[slot * 4 + 2 + kvh];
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
