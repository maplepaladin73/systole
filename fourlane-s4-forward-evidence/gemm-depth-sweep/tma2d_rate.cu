typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32;
// tma2d_rate.cu: pure rate of the GEMM's tensor-tile copies. Each block
// streams its own 64x128-byte codes tiles through an NSTAGE-deep mbarrier
// ring with the same issue/wait shape as gemm_nvfp4_tma, but no compute,
// no x copies, no scales. Isolates the TMA 2D-tile path's throughput.
struct __align__(16) u4 { unsigned int x, y, z, w; };

#define TR_TILE 8192

extern "C" __global__ __launch_bounds__(1024) void tma2d_rate(
    const unsigned long long * __restrict__ tm, int nchunk) {
  const int tid = threadIdx.x;
  __shared__ __align__(1024) u8 sbuf[4][TR_TILE];
  __shared__ __align__(8) unsigned long long mbar[4];
  __shared__ u32 sink;
  unsigned long long b_s, m_s;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(b_s) : "l"((unsigned long long) &sbuf[0][0]));
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));
  const int nst = 4;
  if (tid == 0) {
    for (int i = 0; i < nst; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + ((unsigned long long) i << 3)));
    for (int k = 0; k < nst; ++k)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "l"(m_s + ((unsigned long long)(k % nst) << 3)), "r"(TR_TILE));
  }
  __syncthreads();
  if (tid == 0) {
    for (int k = 0; k < nst; ++k)
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                   " [%0], [%1, {%2, %3}], [%4];"
                   :: "l"(b_s + (unsigned long long)(k % nst) * TR_TILE),
                      "l"((unsigned long long) tm), "r"(k * 128), "r"(blockIdx.x * 64),
                      "l"(m_s + ((unsigned long long)(k % nst) << 3)) : "memory");
  }
  for (int c = 0; c < nchunk; ++c) {
    const int buf = c % nst;
    const int ph = (c / nst) & 1;
    asm volatile(
      "{\n\t.reg .pred P;\n"
      "TRW:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
      "@!P bra TRW;\n\t"
      "}\n" :: "l"(m_s + ((unsigned long long) buf << 3)), "r"(ph));
    if (c + nst < nchunk && tid == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "l"(m_s + ((unsigned long long) buf << 3)), "r"(TR_TILE));
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                   " [%0], [%1, {%2, %3}], [%4];"
                   :: "l"(b_s + (unsigned long long) buf * TR_TILE),
                      "l"((unsigned long long) tm), "r"((c + nst) * 128), "r"(blockIdx.x * 64),
                      "l"(m_s + ((unsigned long long) buf << 3)) : "memory");
    }
    __syncthreads();
    if (tid == 0 && c == nchunk - 1) {
      const u4 v = *reinterpret_cast<const u4*>(&sbuf[buf][0]);
      sink = v.x ^ v.y ^ v.z ^ v.w;
    }
  }
}
