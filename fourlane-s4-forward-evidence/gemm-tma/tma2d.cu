// tma2d.cu: tensor-tile TMA probe with OOB test. One 64x128-byte tile at
// (row0, x0) of a [rows, halfcols] UINT8 tensor; the OOB variant reads a tile
// that overruns the inner dimension so the tail behavior (zero fill, full-box
// tx accounting) is proven before the GEMM relies on it.
extern "C" __global__ void tma2d_probe(const unsigned long long * __restrict__ tm,
                                       unsigned char * __restrict__ dst,
                                       int row0, int x0, int * __restrict__ rc) {
  __shared__ __align__(128) unsigned char buf[64 * 128];
  __shared__ __align__(8) unsigned long long mbar;
  unsigned long long b_s, m_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(b_s) : "l"((unsigned long long) &buf[0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar));
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "l"(m_s), "r"(8192));
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%3, %2}], [%4];"
                 :: "l"(b_s), "l"((unsigned long long) tm), "r"(row0), "r"(x0), "l"(m_s) : "memory");
    asm volatile(
      "{\n\t.reg .pred P;\n"
      "T2W:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n\t"
      "@!P bra T2W;\n\t"
      "}\n" :: "l"(m_s));
    asm volatile("" ::: "memory");
    for (int i = 0; i < 64 * 128; i++) dst[i] = buf[i];
    rc[0] = 1;
  }
}
