extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_mz1(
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
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = blockIdx.y;
  const int kvh = blockIdx.x;
  const int g4 = lane >> 2;      // fragment row group 0..7
  const int t4 = lane & 3;       // fragment column pair 0..3

  // the widest batch position bounds the group; rows mask their own earlier ends
  const long long end_max = npos + 7;
  const long long lo = (windowed != 0 && end_max > cap) ? (end_max - cap) : 0;
  const long long span = end_max - lo;
  const long long per = (span + groups - 1) / groups;
  const long long begin = lo + (long long) grp * per;
  long long end = begin + per;
  if (end > end_max) end = end_max;

  // warp = batch position; its tile rows are qh = kvh*16 + (tile row)
  const int pb = warp;
  const long long my_end = npos + pb;

  // dynamic shared: [0, 32768) f16 Q high, [32768, 65536) f16 Q low,
  // [65536, 69632) the int8 tile (16 x 256), then the scale slabs
  extern __shared__ char dynsm[];
  unsigned short * sq16h = (unsigned short *) (dynsm);              // 128 x 128 fp16
  unsigned short * sq16l = (unsigned short *) (dynsm + 32768);      // 128 x 128 fp16
  signed char * ktile = (signed char *) (dynsm + 65536);            // 16 x 256 int8
  float * ksf = (float *) (dynsm + 69632);                          // 16
  float * vsf = (float *) (dynsm + 69696);                          // 16

  // ---- stage Q: 128 rows (8 positions x 16 heads of this kv head), split f16 ----
  if (tid < 128) {
    const int r_pb = tid >> 4;
    const int r_qh = tid & 15;
    const float * src = (r_pb == 0) ? q0 : (r_pb == 1) ? q1 : (r_pb == 2) ? q2 : (r_pb == 3) ? q3
                      : (r_pb == 4) ? q4 : (r_pb == 5) ? q5 : (r_pb == 6) ? q6 : q7;
    const float * row = src + (long long) (kvh * 16 + r_qh) * 128;
    unsigned * dsth = (unsigned *) (sq16h + (size_t) tid * 128);
    unsigned * dstl = (unsigned *) (sq16l + (size_t) tid * 128);
    for (int d = 0; d < 64; ++d) {
      const float v0 = row[d * 2];
      const float v1 = row[d * 2 + 1];
      unsigned short h0, h1, l0, l1;
      float f0, f1;
      asm("cvt.rn.f16.f32 %0, %2;\n"
          "cvt.f32.f16 %1, %0;"
          : "=h"(h0), "=f"(f0) : "f"(v0));
      asm("cvt.rn.f16.f32 %0, %2;\n"
          "cvt.f32.f16 %1, %0;"
          : "=h"(h1), "=f"(f1) : "f"(v1));
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l0) : "f"(v0 - f0));
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l1) : "f"(v1 - f1));
      dsth[d] = ((unsigned) h0) | (((unsigned) h1) << 16);
      dstl[d] = ((unsigned) l0) | (((unsigned) l1) << 16);
    }
  }
  __syncthreads();

  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f, l1 = 0.0f;
  float dreg[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;

  const unsigned * qrowh = (const unsigned *) (sq16h + (size_t) (pb * 16) * 128);
  const unsigned * qrowl = (const unsigned *) (sq16l + (size_t) (pb * 16) * 128);

  for (long long p0 = begin; p0 < end; p0 += 16) {
    // ---- stage the tile: 16 positions x 256 bytes (this kv head), one uint4 x2 -----
    {
      const int ppos = tid >> 4;
      const int sub = tid & 15;
      long long p = p0 + ppos;
      if (p >= end) p = begin;
      const long long slot = (windowed != 0) ? (p % cap) : p;
      // each kv head's K and V are 128 B a position: threads 0..7 stage K, 8..15 stage V
      if (sub < 8) {
        *(uint4 *) (ktile + ppos * 256 + sub * 16) =
            *(const uint4 *) (cells + slot * 512 + kvh * 128 + sub * 16);
      } else {
        *(uint4 *) (ktile + ppos * 256 + 128 + (sub - 8) * 16) =
            *(const uint4 *) (cells + slot * 512 + 256 + kvh * 128 + (sub - 8) * 16);
      }
      if (sub == 0) {
        ksf[ppos] = scales[slot * 4 + kvh];
        vsf[ppos] = scales[slot * 4 + 2 + kvh];
      }
    }
    __syncthreads();

    const int live = (int) (end - p0 < 16 ? end - p0 : 16);
    const int my_live = (int) (my_end - p0 < 16 ? my_end - p0 : 16);
    if (my_live > 0) {
      dreg[0] += (float) ktile[tid & 4095] + (float) ksf[tid & 15];
    }
  }

  // ---- epilogue: write the raw partial; kv_attn_combine divides by l ----------------
  const int qh0 = kvh * 16 + g4;
  const int qh1 = kvh * 16 + g4 + 8;
  float * out0 = part + (((long long) pb * 32 + qh0) * groups + grp) * 130;
  float * out1 = part + (((long long) pb * 32 + qh1) * groups + grp) * 130;
  if (t4 == 0) {
    out0[0] = m0;
    out0[1] = l0;
    out1[0] = m1;
    out1[1] = l1;
  }
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];
    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];
    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];
    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];
  }
}

