// pdl_pair: device source for the programmatic-dependent-launch probe.
//
// prev_kernel signals griddepcontrol.launch_dependents at the TOP of its
// body, so a dependent launched with the PDL attribute starts immediately and
// overlaps whatever it can before its wait.
//
// wg_kernel models the weight GEMM. `pre` bytes per grid are read BEFORE
// griddepcontrol.wait (weight bytes are static, safe to read while the
// predecessor runs); the rest after. pre=0 is the engine-realistic case (the
// GEMM needs x early, so only launch latency hides); pre=wbytes is the
// ceiling (the whole weight stream overlapped with the predecessor).
struct __align__(16) u4 { unsigned int x, y, z, w; };

extern "C" __global__ __launch_bounds__(1024) void prev_kernel(
    float* __restrict__ out, const float* __restrict__ in, int n,
    int rep, int mode) {
  asm volatile("griddepcontrol.launch_dependents;");
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  if (mode == 0) {
    for (int r = 0; r < rep; ++r) {
      for (int j = i; j < n; j += stride) {
        out[j] = fmaf(in[j], 1.0001f, out[j]);
      }
    }
  } else {
    float a = threadIdx.x * 1.0e-6f + 1.0e-6f;
    for (int s = 0; s < rep; ++s) {
      a = fmaf(a, 1.0000001f, 1.0e-7f);
    }
    if (a == 12345.678f) out[0] = a;
  }
}

extern "C" __global__ __launch_bounds__(1024) void wg_kernel(
    const unsigned char* __restrict__ w, const float* __restrict__ dep,
    float* __restrict__ sums, long long wbytes, long long pre, int pdl) {
  const long long per_block = (wbytes / gridDim.x) & ~15LL;
  long long pre_block = (pre / gridDim.x) & ~15LL;
  if (pre_block > per_block) pre_block = per_block;
  const unsigned char* base = w + (long long) blockIdx.x * per_block;
  unsigned int acc = 0u;
  const int pre_words = (int) (pre_block / 16);
  for (int it = threadIdx.x; it < pre_words; it += blockDim.x) {
    const u4 v = *reinterpret_cast<const u4*>(base + (size_t) it * 16);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (pdl) {
    asm volatile("griddepcontrol.wait;");
  }
  const int words = (int) (per_block / 16);
  for (int it = threadIdx.x + pre_words; it < words; it += blockDim.x) {
    const u4 v = *reinterpret_cast<const u4*>(base + (size_t) it * 16);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  for (int off = 16; off; off >>= 1) acc ^= __shfl_xor_sync(~0u, acc, off);
  __shared__ unsigned int red[32];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned int t = 0u;
    for (int i = 0; i < 32; ++i) t ^= red[i];
    sums[blockIdx.x] = __uint_as_float(t) + dep[(blockIdx.x * 31) & 8191];
  }
}
