// tma_copy.cu: TMA per-copy throughput probe. Each fill moves a constant
// 32768 B as N = 32768/cw bulk copies of cw bytes (single ring slot, one
// mbarrier, expect by thread 0, copies spread over threads 0..63), so the
// sweep isolates the bulk engine's per-copy overhead from raw bandwidth.
extern "C" __global__ __launch_bounds__(1024) void tma_copy(
    const unsigned char * __restrict__ src, unsigned char * __restrict__ dst,
    int nchunk, int cw) {
  const int tid = threadIdx.x;
  __shared__ __align__(16) unsigned char buf[32768];
  __shared__ __align__(8) unsigned long long mbar;
  unsigned long long b_s, m_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(b_s) : "l"((unsigned long long) &buf[0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar));
  const int n = 32768 / cw;
  if (tid == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
  __syncthreads();
  for (int c = 0; c < nchunk; ++c) {
    if (tid == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "l"(m_s), "r"(32768));
    __syncthreads();
    if (tid < 64) {
      for (int i = tid; i < n; i += 64) {
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
          :: "l"(b_s + (unsigned long long) i * cw),
             "l"((unsigned long long) src + ((unsigned long long) c * n + i) * cw), "r"(cw), "l"(m_s) : "memory");
      }
    }
    asm volatile(
      "{\n\t.reg .pred P;\n"
      "TCW:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
      "@!P bra TCW;\n\t"
      "}\n" :: "l"(m_s), "r"(c & 1));
    if (tid == 0) dst[0] = buf[c & 4095];
  }
}
