// w_head.cu: prelude for the weight-GEMM bench. Self-contained: no headers,
// NVRTC-safe, matching the engine's own type aliases and dequant helpers.
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned short u16;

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

#define WG_ROWS 8192        // the engine's per-tensor N
#define WG_COLS 44928       // the engine's per-tensor K
#define WG_POS 8            // batch positions through one weight read
#define WG_CHUNK 256        // staged dims a chunk (16 k-tiles)
#define WG_NTILE 8          // weight rows an mma N covers
#define WG_RPB 64           // rows a block
