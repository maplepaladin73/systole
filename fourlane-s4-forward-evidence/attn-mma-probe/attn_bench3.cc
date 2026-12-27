// Standalone driver-API bench for the fused attention kernel. Loads the NVRTC-built PTX of
// /tmp/f1.cu (kv_attn_partial_f), runs the zz_s7j shape, prints medians. Driver API only, so
// no cuda_runtime.h host-math conflicts.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <math.h>

typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cumemcpy_t)(void *, void *, unsigned long long, int);
typedef int (*cumemsetd8_t)(void *, unsigned char, unsigned long long);

typedef int (*cueventcreate_t)(void **, int);
typedef int (*cueventrecord_t)(void *, void *);
typedef int (*cueventsync_t)(void *);
typedef int (*cueventelapsed_t)(float *, void *, void *);

#define CU_CHECK(x, msg) do { int e = (int) (x); if (e != 0) { \
    fprintf(stderr, "driver error %d at %s\n", e, msg); return 1; } } while (0)

int main(int argc, char ** argv) {
    void * drv = dlopen("libcuda.so.1", 2);
    if (!drv) drv = dlopen("libcuda.so", 2);
    if (!drv) { fprintf(stderr, "no libcuda\n"); return 1; }
    cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
    cuctx_t cu_primary = (cuctx_t) dlsym(drv, "cuDevicePrimaryCtxRetain");
    typedef int (*cuset_t)(void *);
    cuset_t cu_set = (cuset_t) dlsym(drv, "cuCtxSetCurrent");
    cumod_t cu_load = (cumod_t) dlsym(drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
    cueventcreate_t cu_ecreate = (cueventcreate_t) dlsym(drv, "cuEventCreate");
    cueventrecord_t cu_erecord = (cueventrecord_t) dlsym(drv, "cuEventRecord");
    cueventsync_t cu_esync = (cueventsync_t) dlsym(drv, "cuEventSynchronize");
    cueventelapsed_t cu_eelapsed = (cueventelapsed_t) dlsym(drv, "cuEventElapsedTime");

    CU_CHECK(cu_init(0), "init");
    int dev = 0;
    CU_CHECK(cu_dev(&dev, 0), "dev");
    void * ctx = 0;
    CU_CHECK(cu_primary(&ctx, dev), "ctx");
    CU_CHECK(cu_set(ctx), "setctx");
    // cuCtxSetCurrent via primary retain already sets it

    FILE * f = fopen("/tmp/f7.ptx", "rb");
    if (!f) { fprintf(stderr, "no ptx\n"); return 1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * ptx = (char *) malloc(n + 1);
    fread(ptx, 1, n, f);
    ptx[n] = 0;
    fclose(f);
    void * mod = 0;
    CU_CHECK(cu_load(&mod, ptx), "load");
    void * fn = 0;
    if (cu_fn(&fn, mod, argc > 1 ? argv[1] : (char*) "f_v1") != 0) { fprintf(stderr, "no kernel\n"); return 1; }
    const char * kname = argc > 1 ? argv[1] : "f_v1";
    const int mma = (strcmp(kname, "f_mma") == 0) || (strcmp(kname, "kv_attn_partial_m") == 0);
    const int m16 = (strncmp(kname, "kv_attn_partial_m", 17) == 0);
    const unsigned msmem = m16 ? 69760u : 0u;
    if (m16) {
        typedef int (*cufattr_t)(void *, int, int, void *);
        cufattr_t cu_fattr = (cufattr_t) dlsym(drv, "cuFuncSetAttribute");
        CU_CHECK(cu_fattr(fn, 8, 69760, 0), "smem attr");
    }

    const unsigned long long CAP = 262144;
    const int NBATCH = (argc > 3 ? atoi(argv[3]) : 8);
    int groups_list[] = {85, 128, 170, 256, 340};

    unsigned long long cells = 0, scales = 0, q = 0, part = 0;
    unsigned long long qsep[8] = {0,0,0,0,0,0,0,0};
    CU_CHECK(cu_alloc(&cells, CAP * 512), "alloc cells");
    CU_CHECK(cu_alloc(&scales, CAP * 16), "alloc scales");
    CU_CHECK(cu_alloc(&q, 8ULL * 32 * 128 * 4), "alloc q");
    CU_CHECK(cu_alloc(&part, 8ULL * 32 * 340 * 130 * 4), "alloc part");
    int sameq = (getenv("BI_SAMEQ") != 0);
    if (!sameq) {
        float * hqs = (float *) malloc(32 * 128 * 4);
        for (int b = 0; b < 8; b++) {
            for (int i = 0; i < 32 * 128; i++)
                hqs[i] = 0.4f * (float) ((((unsigned)(i * 2654435761u) + b * 987654321u) & 0xffff) / 65535.0) - 0.2f;
            CU_CHECK(cu_alloc(&qsep[b], 32ULL * 128 * 4), "alloc qsep");
            CU_CHECK(cu_memcpy((void *) qsep[b], hqs, 32ULL * 128 * 4, 1), "copy qsep");
        }
        free(hqs);
        printf("8 distinct q buffers in use\n");
    }

    signed char * hc = (signed char *) malloc(CAP * 512);
    for (unsigned long long i = 0; i < CAP * 512; i++)
        hc[i] = (signed char) (((i * 7 + (i >> 9)) & 0xff) - 128);
    CU_CHECK(cu_memcpy((void *) cells, hc, CAP * 512, 1), "copy cells");
    float * hs = (float *) malloc(CAP * 16);
    for (unsigned long long i = 0; i < CAP; i++) {
        const float kb = 0.02f + 0.18f * (float) (((i * 7) & 15) / 15.0);
        const float vb = 0.05f + 0.45f * (float) (((i * 13) & 31) / 31.0);
        hs[i * 4 + 0] = kb;
        hs[i * 4 + 1] = kb * 0.9f;
        hs[i * 4 + 2] = vb;
        hs[i * 4 + 3] = vb * 1.1f;
    }
    CU_CHECK(cu_memcpy((void *) scales, hs, CAP * 16, 1), "copy scales");
    float * hq = (float *) malloc(32 * 128 * 4 * 8);
    for (int i = 0; i < 32 * 128 * 8; i++)
        hq[i] = 0.4f * (float) (((i * 2654435761u) & 0xffff) / 65535.0) - 0.2f;
    CU_CHECK(cu_memcpy((void *) q, hq, 8ULL * 32 * 128 * 4, 1), "copy q");
    if (getenv("BI_ZERO1")) {
        typedef int (*cusync_t)(void *);
        cusync_t cu_sync0 = (cusync_t) dlsym(drv, "cuCtxSynchronize");
        cumemsetd8_t cu_memset0 = (cumemsetd8_t) dlsym(drv, "cuMemsetD8_v2");
        CU_CHECK(cu_memset0((void *) (q + 32LL * 128), 0, 32LL * 128 * 4), "zero q1");
        CU_CHECK(cu_sync0(0), "zero sync");
        printf("q1 (batch position 1 rows) zeroed\n");
    }
    if (getenv("BI_QRND")) {
        typedef int (*cusync_t)(void *);
        cusync_t cu_sync0 = (cusync_t) dlsym(drv, "cuCtxSynchronize");
        void * fnr = 0;
        if (cu_fn(&fnr, mod, "round_q") != 0) { fprintf(stderr, "no round_q\n"); return 1; }
        long long qn = 8LL * 32 * 128;
        void * rargs[2] = {&q, &qn};
        CU_CHECK(cu_launch(fnr, (unsigned) ((qn + 255) / 256), 1, 1, 256, 1, 1, 0, 0, (void **) rargs, 0), "round launch");
        CU_CHECK(cu_sync0(0), "round sync");
        printf("Q rounded to f16 precision (BI_QRND)\n");
    }

    for (int gi = 0; gi < 5; gi++) {
        long long groups = groups_list[gi];
        long long npos = (long long) CAP - 8;
        unsigned long long capll = CAP;
        long long windowed = 0;
        long long nbatch = NBATCH;
        unsigned long long qaddr = q;
        unsigned long long qptrs[8];
        for (int b = 0; b < 8; b++) qptrs[b] = sameq ? q : qsep[b];
        unsigned long long oaddr = q;  // outputs unused; same buffer is fine for timing
        void * args[16] = {&cells, &scales, &qaddr, &qaddr, &qaddr, &qaddr, &qaddr, &qaddr, &qaddr, &qaddr,
                           &part, &npos, &capll, &groups, &windowed, &nbatch};
        // fix: cap must be passed as its own lvalue
        args[12] = &capll;
        args[13] = &groups;
        args[14] = &windowed;
        args[15] = &nbatch;
        float times[5];
        for (int rep = 0; rep < 5; rep++) {
            void * e0 = 0, * e1 = 0;
            cu_ecreate(&e0, 0);
            cu_ecreate(&e1, 0);
            cu_erecord(e0, 0);
            CU_CHECK(cu_launch(fn, mma ? 2u : (unsigned) NBATCH, (unsigned) groups, mma ? 1u : (unsigned) (argc > 2 ? atoi(argv[2]) : 2), 256, 1, 1, msmem, 0,
                               (void **) args, 0), "launch");
            cu_erecord(e1, 0);
            cu_esync(e1);
            float ms = 0;
            cu_eelapsed(&ms, e0, e1);
            times[rep] = ms * 1000.0f;
        }
        for (int i = 0; i < 5; i++)
            for (int j = i + 1; j < 5; j++)
                if (times[j] < times[i]) { float t = times[i]; times[i] = times[j]; times[j] = t; }
        printf("BENCH groups=%lld us=%.1f\n", groups, times[2]);
    }
    if (mma) {
        typedef int (*cumemcpyd_t)(void *, void *, unsigned long long);
        cumemcpyd_t cu_memcpyd = (cumemcpyd_t) dlsym(drv, "cuMemcpyDtoH_v2");
        typedef int (*cusync_t)(void *);
        cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
        unsigned long long part2 = 0;
        CU_CHECK(cu_alloc(&part2, 8ULL * 32 * 340 * 130 * 4), "alloc part2");
        unsigned long long part3 = 0;
        CU_CHECK(cu_alloc(&part3, 8ULL * 32 * 340 * 130 * 4), "alloc part3");
        void * fn16 = 0;
        int have16 = (cu_fn(&fn16, mod, "kv_attn_partial_k16") == 0);
        if (!have16) fprintf(stderr, "no k16 (diagnostics only, skipped\n");
        if (have16) {
            typedef int (*cufattr_t)(void *, int, int, void *);
            cufattr_t cu_fattr2 = (cufattr_t) dlsym(drv, "cuFuncSetAttribute");
            CU_CHECK(cu_fattr2(fn16, 8, 73984, 0), "smem attr 16");
        }
        void * fnv = 0;
        if (cu_fn(&fnv, mod, "f_v1") != 0) { fprintf(stderr, "no f_v1\n"); return 1; }
        long long groups = 170;
        long long npos = (long long) CAP - 8;
        if (getenv("BI_NPOS")) npos = atoll(getenv("BI_NPOS"));
        unsigned long long capll = CAP;
        long long windowed = 0;
        long long nbatch = 8;
        unsigned long long qaddr = q;
        unsigned long long qptrs[8];
        for (int b = 0; b < 8; b++) qptrs[b] = sameq ? q : qsep[b];
        unsigned long long p1 = part, p2 = part2;
        void * a1[16] = {&cells, &scales, &qptrs[0], &qptrs[1], &qptrs[2], &qptrs[3], &qptrs[4], &qptrs[5], &qptrs[6], &qptrs[7],
                         &p1, &npos, &capll, &groups, &windowed, &nbatch};
        void * a2[16] = {&cells, &scales, &qptrs[0], &qptrs[1], &qptrs[2], &qptrs[3], &qptrs[4], &qptrs[5], &qptrs[6], &qptrs[7],
                         &p2, &npos, &capll, &groups, &windowed, &nbatch};
        CU_CHECK(cu_launch(fnv, 8, (unsigned) groups, 2, 512, 1, 1, 0, 0, (void **) a1, 0), "launch v1");
        CU_CHECK(cu_launch(fn, 2, (unsigned) groups, 1, 256, 1, 1, msmem, 0, (void **) a2, 0), "launch mma");
        if (have16) {
            unsigned long long p3 = part3;
            void * a3[16] = {&cells, &scales, &qptrs[0], &qptrs[1], &qptrs[2], &qptrs[3], &qptrs[4], &qptrs[5], &qptrs[6], &qptrs[7],
                             &p3, &npos, &capll, &groups, &windowed, &nbatch};
            CU_CHECK(cu_launch(fn16, 1, (unsigned) groups, 1, 512, 1, 1, 73984, 0, (void **) a3, 0), "launch k16");
        }
        CU_CHECK(cu_sync(0), "sync");
        unsigned long long floats = 8ULL * 32 * groups * 130;
        float * h1 = (float *) malloc(floats * 4);
        float * h2 = (float *) malloc(floats * 4);
        float * h3 = (float *) malloc(floats * 4);
        CU_CHECK(cu_memcpyd(h1, (void *) part, floats * 4), "down 1");
        CU_CHECK(cu_memcpyd(h2, (void *) part2, floats * 4), "down 2");
        CU_CHECK(cu_memcpyd(h3, (void *) part3, floats * 4), "down 3");
        // LSE-merge partials across groups per (b,h) exactly as kv_attn_combine does,
        // then compare the merged outputs: the true engine contract.
        double worst = 0.0;
        double worst_m = 0.0;
        long long nbad_blocks = 0;
        static int badset[8 * 32];
        static int gcount[1024];
        for (int i = 0; i < 8 * 32; i++) badset[i] = 0;
        for (int i = 0; i < 1024; i++) gcount[i] = 0;
        double worst_l = 0.0;
        long long nb = 0;
        long long wb = -1, wh = -1, wd = -1;
        double sum_df = 0.0;
        long long ndf = 0;
        long long nbad_v = 0;
        float * mv1 = (float *) malloc(32 * 128 * 4 * 2);
        float * mv2 = (float *) malloc(32 * 128 * 4 * 2);
        float * l1a = (float *) malloc(4 * 4);
        float * l2a = (float *) malloc(4 * 4);
        (void) l1a; (void) l2a;
        for (long long b = 0; b < 8; b++) for (long long h = 0; h < 32; h++) {
            double M1 = -1e300, M2 = -1e300;
            for (long long g = 0; g < groups; g++) {
                long long base = ((b * 32 + h) * groups + g) * 130;
                if (h1[base + 0] > M1) M1 = h1[base + 0];
                if (h2[base + 0] > M2) M2 = h2[base + 0];
            }
            double L1 = 0.0, L2 = 0.0;
            for (int d = 0; d < 128; d++) { mv1[d] = 0.0f; mv2[d] = 0.0f; }
            for (long long g = 0; g < groups; g++) {
                long long base = ((b * 32 + h) * groups + g) * 130;
                float mg1 = h1[base + 0], lg1 = h1[base + 1];
                float mg2 = h2[base + 0], lg2 = h2[base + 1];
                double w1 = (lg1 > 0.0f) ? exp((double) mg1 - M1) : 0.0;
                double w2 = (mg2 > -1e29f) ? exp((double) mg2 - M2) : 0.0;
                if (lg1 > 0.0f) L1 += (double) lg1 * w1;
                if (lg2 > 0.0f) L2 += (double) lg2 * w2;
                if (lg1 > 0.0f) for (int d = 0; d < 128; d++) mv1[d] += (float) ((double) h1[base + 2 + d] * w1);
                if (lg2 > 0.0f) for (int d = 0; d < 128; d++) mv2[d] += (float) ((double) h2[base + 2 + d] * w2);
            }
            double dm = M1 - M2; if (dm < 0) dm = -dm;
            if (dm > worst_m) worst_m = dm;
            for (long long g = 0; g < groups; g++) {
                long long base = ((b * 32 + h) * groups + g) * 130;
                float g1 = h1[base + 0], g2 = h2[base + 0];
                float gl1 = h1[base + 1], gl2 = h2[base + 1];
                int bad = 0;
                if (have16) {
                    float m4 = h3[base + 0], l4 = h3[base + 1];
                    if (g2 != m4 && (g2 - m4 > 0.5f || m4 - g2 > 0.5f)) bad = 1;
                    if (gl2 > 0.0f && l4 > 0.0f) {
                        float lr = gl2 / l4; if (lr < 1.0f) lr = 1.0f / lr;
                        if (lr - 1.0f > 0.05f) bad = 1;
                    } else if ((gl2 <= 0.0f) != (l4 <= 0.0f)) {
                        bad = 1;
                    }
                }
                if (bad) {
                    nbad_blocks++;
                    gcount[g]++;
                    if (nbad_blocks <= 2) {
                        printf("   BADDETAIL b=%lld h=%lld g=%lld: m1=%.4f m2=%.4f m3=%.4f l1=%.4f l2=%.4f l3=%.4f\n", b, h, g, g1, g2, h3[base + 0], gl1, gl2, h3[base + 1]);
                        printf("     dims m2 (v17): ");
                        for (int d = 0; d < 16; d++) printf("%.3f ", h2[base + 2 + d]);
                        printf("\n     dims m3 (k16): ");
                        for (int d = 0; d < 16; d++) printf("%.3f ", h3[base + 2 + d]);
                        printf("\n     dims m3 64..79: ");
                        for (int d = 64; d < 80; d++) printf("%.3f ", h3[base + 2 + d]);
                        printf("\n     dims m2 64..79: ");
                        for (int d = 64; d < 80; d++) printf("%.3f ", h2[base + 2 + d]);
                        printf("\n");
                    }
                }
            }
            if (L1 > 0.0 && L2 > 0.0) {
                double dl = L1 / L2; if (dl < 1.0) dl = 1.0 / dl;
                if (dl - 1.0 > worst_l) worst_l = dl - 1.0;
            }
            if (L1 <= 0.0 && L2 <= 0.0) continue;
            nb++;
            for (int d = 0; d < 128; d++) {
                float v1 = (L1 > 0.0) ? (float) (mv1[d] / L1) : 0.0f;
                float v2 = (L2 > 0.0) ? (float) (mv2[d] / L2) : 0.0f;
                double df = v1 - v2; if (df < 0) df = -df;
                sum_df += df; ndf++;
                if (df > 0.05) nbad_v++;
                if (df > worst) { worst = df; wb = b; wh = h; wd = d; }
            }
        }
        printf("   bad-block g histogram:");
        for (int gi = 0; gi < (groups < 1024 ? (int) groups : 1024); gi++) if (gcount[gi]) printf(" g%d:%d", gi, gcount[gi]);
        printf("\n");
        printf("MERGED-PARITY groups=%lld blocks=%lld worst=%.6g@b=%lld h=%lld d=%lld worst_m=%.6g worst_lrel=%.6g mean_df=%.6g nbad_v=%lld\n",
               groups, nb, worst, wb, wh, wd, worst_m, worst_l, sum_df / (ndf > 0 ? ndf : 1), nbad_v);
    }
    return 0;
}
