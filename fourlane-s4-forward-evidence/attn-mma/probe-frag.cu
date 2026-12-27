static __device__ __forceinline__ unsigned short f2hp(float v) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return h;
}

// Fragment-layout probe for mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
// With B one-hot (B[k][n] = k==n), D[r][n] = A[r][n]: the output IS the A layout.
// With A one-hot (A[r][k] = r==k), D[r][n] = B[r][n]: the output IS the B layout.
extern "C" __global__ void probe_frag(float * out, int mode) {
  __shared__ unsigned short sa[16][16];
  __shared__ unsigned short sb[16][8];
  const int tid = threadIdx.x;
  if (tid < 256) {
    const int r = tid / 16;
    const int c = tid % 16;
    sa[r][c] = f2hp(mode == 0 ? (float) (r * 16 + c + 1) : (float) ((r == c) ? 1 : 0));
  }
  if (tid >= 256 && tid < 384) {
    const int k = (tid - 256) / 8;
    const int n = (tid - 256) % 8;
    sb[k][n] = f2hp(mode == 0 ? (float) ((k == n) ? 1 : 0) : (float) (k * 8 + n + 1));
  }
  __syncthreads();
  if (threadIdx.x >= 32) return;
  const int g4 = threadIdx.x / 4;
  const int t4 = threadIdx.x % 4;
  unsigned a0, a1, a2, a3, b0, b1;
  {
    unsigned short lo, hi;
    lo = sa[g4][2 * t4]; hi = sa[g4][2 * t4 + 1];
    a0 = ((unsigned) lo) | (((unsigned) hi) << 16);
    lo = sa[g4 + 8][2 * t4]; hi = sa[g4 + 8][2 * t4 + 1];
    a1 = ((unsigned) lo) | (((unsigned) hi) << 16);
    lo = sa[g4][2 * t4 + 8]; hi = sa[g4][2 * t4 + 9];
    a2 = ((unsigned) lo) | (((unsigned) hi) << 16);
    lo = sa[g4 + 8][2 * t4 + 8]; hi = sa[g4 + 8][2 * t4 + 9];
    a3 = ((unsigned) lo) | (((unsigned) hi) << 16);
    lo = sb[2 * t4][g4]; hi = sb[2 * t4 + 1][g4];
    b0 = ((unsigned) lo) | (((unsigned) hi) << 16);
    lo = sb[2 * t4 + 8][g4]; hi = sb[2 * t4 + 9][g4];
    b1 = ((unsigned) lo) | (((unsigned) hi) << 16);
  }
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  out[g4 * 8 + 2 * t4] = c0;
  out[g4 * 8 + 2 * t4 + 1] = c1;
  out[(g4 + 8) * 8 + 2 * t4] = c2;
  out[(g4 + 8) * 8 + 2 * t4 + 1] = c3;
}
