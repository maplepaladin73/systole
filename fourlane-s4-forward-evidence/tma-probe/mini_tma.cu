// TMA probe: does cp.async.bulk (1D bulk copy, global -> shared, mbarrier
// completion) execute on this sm_120 rig, or trap at runtime like cp.async?
// Single block, single issuing thread: init mbarrier, expect_tx 512 bytes,
// bulk-copy 512 bytes global->shared, wait on phase 0, copy shared back to
// global for host-side comparison.
extern "C" __global__ void tma_probe(const unsigned char* src, unsigned char* dst) {
    __shared__ __align__(128) unsigned char buf[512];
    __shared__ __align__(8) unsigned long long mbar;
    unsigned long long mbar_s, buf_s;
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(mbar_s) : "l"((unsigned long long)&mbar));
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(buf_s) : "l"((unsigned long long)&buf));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(mbar_s));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "l"(mbar_s), "r"(512));
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "l"(buf_s), "l"((unsigned long long)src), "r"(512), "l"(mbar_s) : "memory");
        asm volatile(
            "{\n\t"
            ".reg .pred P;\n"
            "TMA_WAIT:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n\t"
            "@!P bra TMA_WAIT;\n\t"
            "}\n" :: "l"(mbar_s));
        asm volatile("" ::: "memory");
        for (int i = 0; i < 512; i++) dst[i] = buf[i];
    }
}
