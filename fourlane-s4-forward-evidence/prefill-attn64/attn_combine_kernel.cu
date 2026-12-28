// Contiguous-output attention combine kernel (P1b): folds the [groups] online-softmax
// partials of one (position, head) into out[npos][32][128]; 32 blocks a position,
// 128 threads a block (one output dim a thread).  The arithmetic is the shipped
// kv_attn_combine fold (max rescale, l-weighted sum, divide by l).
//
// Standalone for NVRTC (raw PTX only); the shim embeds this same file.

extern "C" __global__ void kv_attn_combine_p64(const float * __restrict__ part,
                                               float * __restrict__ out,
                                               long long groups, long long npos) {
  const int b = blockIdx.x >> 5;
  const int h = blockIdx.x & 31;
  if (b >= npos) return;
  const int d = threadIdx.x;
  float m = -1.0e30f;
  float l = 0.0f;
  float a = 0.0f;
  for (long long g = 0; g < groups; ++g) {
    const float * pg = part + (((long long) b * 32 + h) * groups + g) * 130;
    const float mg = pg[0];
    const float lg = pg[1];
    if (lg <= 0.0f) continue;
    const float mn = fmaxf(m, mg);
    const float c1 = __expf(m - mn);
    const float c2 = __expf(mg - mn);
    l = l * c1 + lg * c2;
    a = a * c1 + pg[2 + d] * c2;
    m = mn;
  }
  out[((long long) b * 32 + h) * 128 + d] = (l == 0.0f) ? 0.0f : (a / l);
}
