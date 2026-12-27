
// ---- slice: block = one query head, warp = one of 16 position slices -------------
// The 16 warps of the shipped kernel all walk the same rows, so their misses collapse
// into one shared stream and the SM holds one warp's worth of bytes in flight. Here the
// block is ONE query head and each warp walks a distinct sixteenth of the range: the
// block holds 16 streams in flight, the 16 slice partials fold in shared memory, and
// the partial layout the combine reads is unchanged.
extern "C" __global__ __launch_bounds__(512) void f_slice(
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
  const int qh = blockIdx.z;
  const int kvh = qh / KVC_QPERKV;
  const float * q = (b == 0) ? q0 : (b == 1) ? q1 : (b == 2) ? q2 : (b == 3) ? q3
                     : (b == 4) ? q4 : (b == 5) ? q5 : (b == 6) ? q6 : q7;
  npos += (long long) b;
  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;
  const long long span = npos - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > npos) end = npos;

  const int pl = lane >> 4;
  const int sub = lane & 15;
  const int qoff = sub * 8;
  const float * qrow = q + qh * KVC_DIM;
  const float4 qa = *(const float4 *) (qrow + qoff + 0);
  const float4 qb = *(const float4 *) (qrow + qoff + 4);
  float m = -1.0e30f;
  float l = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  // this warp's sixteenth of the group's range
  const long long total = end - begin;
  const long long sper = (total + 15) / 16;
  const long long sbegin = begin + (long long) warp * sper;
  long long send = sbegin + sper;
  if (send > end) send = end;

  for (long long p0 = sbegin; p0 < send; p0 += 2) {
    long long p = p0 + pl;
    const bool live = (p < send);
    if (!live) p = sbegin;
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

  __shared__ float sm[16][130];
  if (lane == 0) { sm[warp][0] = mf; sm[warp][1] = tf; }
  if (pl == 0) {
    sm[warp][2 + qoff + 0] = a0;
    sm[warp][2 + qoff + 1] = a1;
    sm[warp][2 + qoff + 2] = a2;
    sm[warp][2 + qoff + 3] = a3;
    sm[warp][2 + qoff + 4] = a4;
    sm[warp][2 + qoff + 5] = a5;
    sm[warp][2 + qoff + 6] = a6;
    sm[warp][2 + qoff + 7] = a7;
  }
  __syncthreads();

  // fold the 16 slice partials the way the group fold does: 130 threads, one an output
  // element, each walking the 16 slices with its own online rescale.
  const int t = threadIdx.x;
  if (t < 130) {
    float fm = -1.0e30f;
    float fl = 0.0f;
    float fa = 0.0f;
    for (int w = 0; w < 16; w++) {
      const float mw = sm[w][0];
      const float lw = sm[w][1];
      if (lw <= 0.0f) continue;
      const float mn = fmaxf(fm, mw);
      const float cc1 = __expf(fm - mn);
      const float cc2 = __expf(mw - mn);
      fl = fl * cc1 + lw * cc2;
      if (t < 128) fa = fa * cc1 + sm[w][2 + t] * cc2;
      fm = mn;
    }
    float * out = part + (((long long) b * 32 + qh) * groups + grp) * (KVC_DIM + 2);
    if (t == 0) out[0] = fm;
    else if (t == 1) out[1] = fl;
    else out[2 + (t - 2)] = fa;
  }
}
