// Standalone bench for the ENGINE variant of kv_attn_partial_m4 (per-lane
// part/npos/groups, the shape bi_kv_attn_m4 launches). Parity: per lane, the
// host merges that lane's groups*8 partials and compares against f_v1 run on
// the same lane with the same npos.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *);
typedef int (*cuctx_t)(void *, int);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*cumemcpy_t)(void *, const void *, unsigned long long, int);
typedef int (*cumemcpyd_t)(void *, void *, unsigned long long);
typedef int (*cumodule_t)(void **, const char *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                          unsigned, unsigned, void *, void **, void **);
typedef int (*cusync_t)(void);
typedef int (*cueventcreate_t)(void **, unsigned);
typedef int (*cueventrecord_t)(void *, void *);
typedef int (*cueventsync_t)(void *);
typedef int (*cueventelapsed_t)(float *, void *, void *);

#define CU_CHECK(x, msg) do { int e = (int) (x); if (e != 0) { \
    fprintf(stderr, "FAIL %s: %d\n", msg, e); return 1; } } while (0)

int main(int argc, char ** argv) {
    const char * drvpath = "libcuda.so.1";
    void * drv = dlopen(drvpath, RTLD_NOW);
    if (!drv) drv = dlopen("libcuda.dylib", RTLD_NOW);
    if (!drv) { fprintf(stderr, "no driver\n"); return 1; }
    cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
    cuctx_t cu_ctx = (cuctx_t) dlsym(drv, "cuCtxCreate");
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc");
    cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD");
    cumemcpyd_t cu_memcpyd = (cumemcpyd_t) dlsym(drv, "cuMemcpyDtoH");
    cumodule_t cu_load = (cumodule_t) dlsym(drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cueventcreate_t cu_ecreate = (cueventcreate_t) dlsym(drv, "cuEventCreate");
    cueventrecord_t cu_erecord = (cueventrecord_t) dlsym(drv, "cuEventRecord");
    cueventsync_t cu_esync = (cueventsync_t) dlsym(drv, "cuEventSynchronize");
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
    cueventelapsed_t cu_eelapsed = (cueventelapsed_t) dlsym(drv, "cuEventElapsedTime");
    CU_CHECK(cu_init(0), "init");
    int dev = 0;
    CU_CHECK(cu_dev(&dev), "dev");
    void * ctx = 0;
    CU_CHECK(cu_ctx(&ctx, dev), "ctx");

    FILE * f = fopen("/tmp/f7.ptx", "rb");
    if (!f) { fprintf(stderr, "no /tmp/f7.ptx (run nvrtc_dump first)\n"); return 1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * ptx = (char *) malloc(n + 1);
    if (fread(ptx, 1, n, f) != (size_t) n) return 1;
    ptx[n] = 0;
    fclose(f);
    void * mod = 0;
    CU_CHECK(cu_load(&mod, ptx), "load");
    void * fn = 0;
    CU_CHECK(cu_fn(&fn, mod, argc > 1 ? argv[1] : (char*) "kv_attn_partial_m4"), "kernel");
    void * fnv = 0;
    CU_CHECK(cu_fn(&fnv, mod, "f_v1"), "f_v1");

    const unsigned long long CAP = 262144;
    long long capll = (long long) CAP;
    // Per-lane live spans: full, half, a third, and full-minus-a-gap, so the
    // per-lane selection and the empty-group blocks both carry real traffic.
    long long npos[4] = { (long long) CAP - 8, (long long) CAP / 2,
                          (long long) CAP / 3, (long long) CAP - 1000 };
    long long groups[4] = { 170, 128, 85, 170 };
    long long windowed = 0;

    unsigned long long cells[4] = {0,0,0,0}, scales[4] = {0,0,0,0}, q[4] = {0,0,0,0};
    unsigned long long part[4] = {0,0,0,0}, partv = 0;
    for (int l = 0; l < 4; l++) {
        CU_CHECK(cu_alloc(&cells[l], CAP * 512), "alloc cells");
        CU_CHECK(cu_alloc(&scales[l], CAP * 16), "alloc scales");
        CU_CHECK(cu_alloc(&q[l], 32ULL * 128 * 4), "alloc q");
        CU_CHECK(cu_alloc(&part[l], 32ULL * (340 * 8) * 130 * 4), "alloc part");
    }
    CU_CHECK(cu_alloc(&partv, 32ULL * 1 * 130 * 4), "alloc partv");

    for (int l = 0; l < 4; l++) {
        signed char * hc = (signed char *) malloc(CAP * 512);
        for (unsigned long long i = 0; i < CAP * 512; i++)
            hc[i] = (signed char) (((i * 7 + (i >> 9) + l * 131) & 0xff) - 128);
        CU_CHECK(cu_memcpy((void *) cells[l], hc, CAP * 512, 1), "copy cells");
        free(hc);
        float * hs = (float *) malloc(CAP * 16);
        for (unsigned long long i = 0; i < CAP; i++) {
            const float kb = 0.02f + 0.18f * (float) (((i * 7 + l) & 15) / 15.0);
            const float vb = 0.05f + 0.45f * (float) (((i * 13 + l) & 31) / 31.0);
            hs[i * 4 + 0] = kb;
            hs[i * 4 + 1] = kb * 0.9f;
            hs[i * 4 + 2] = vb;
            hs[i * 4 + 3] = vb * 1.1f;
        }
        CU_CHECK(cu_memcpy((void *) scales[l], hs, CAP * 16, 1), "copy scales");
        free(hs);
        float * hq = (float *) malloc(32 * 128 * 4);
        for (int i = 0; i < 32 * 128; i++)
            hq[i] = 0.4f * (float) ((((unsigned)(i * 2654435761u) + l * 987654321u) & 0xffff) / 65535.0) - 0.2f;
        CU_CHECK(cu_memcpy((void *) q[l], hq, 32ULL * 128 * 4, 1), "copy q");
        free(hq);
    }

    // ---- timing at the operating point: all lanes full span, 170 groups each ----
    {
        long long tpos[4] = { (long long) CAP - 8, (long long) CAP - 8,
                             (long long) CAP - 8, (long long) CAP - 8 };
        long long tgr[4] = { 170, 170, 170, 170 };
        void * args[26] = {&cells[0], &cells[1], &cells[2], &cells[3],
                           &scales[0], &scales[1], &scales[2], &scales[3],
                           &q[0], &q[1], &q[2], &q[3],
                           &part[0], &part[1], &part[2], &part[3],
                           &tpos[0], &tpos[1], &tpos[2], &tpos[3],
                           &capll, &windowed,
                           &tgr[0], &tgr[1], &tgr[2], &tgr[3]};
        float times[5];
        for (int rep = 0; rep < 5; rep++) {
            void * e0 = 0, * e1 = 0;
            cu_ecreate(&e0, 0);
            cu_ecreate(&e1, 0);
            cu_erecord(e0, 0);
            CU_CHECK(cu_launch(fn, 8, 170, 1, 256, 1, 1, 0, 0, (void **) args, 0), "launch m4");
            cu_erecord(e1, 0);
            cu_esync(e1);
            float ms = 0;
            cu_eelapsed(&ms, e0, e1);
            times[rep] = ms * 1000.0f;
        }
        for (int i = 0; i < 5; i++)
            for (int j = i + 1; j < 5; j++)
                if (times[j] < times[i]) { float t = times[i]; times[i] = times[j]; times[j] = t; }
        const double bytes = (double) CAP * 512.0 * 4.0;
        printf("BENCH-e full4 g170 us=%.1f gbs=%.1f\n", times[2],
               bytes / (times[2] * 1000.0));
    }

    // ---- parity: per-lane merge of that lane's groups*8 partials vs f_v1 ----
    {
        long long widest = 170;
        void * args[26] = {&cells[0], &cells[1], &cells[2], &cells[3],
                           &scales[0], &scales[1], &scales[2], &scales[3],
                           &q[0], &q[1], &q[2], &q[3],
                           &part[0], &part[1], &part[2], &part[3],
                           &npos[0], &npos[1], &npos[2], &npos[3],
                           &capll, &windowed,
                           &groups[0], &groups[1], &groups[2], &groups[3]};
        CU_CHECK(cu_launch(fn, 8, (unsigned) widest, 1, 256, 1, 1, 0, 0, (void **) args, 0), "parity m4e");
        CU_CHECK(cu_sync(), "parity sync");

        long long one = 1, nbone = 1;
        double worst = 0.0, sum_df = 0.0;
        long long ndf = 0, nb = 0;
        long long nbl[4] = {0,0,0,0};
        long long nzero[4] = {0,0,0,0};
        long long nvzero[4] = {0,0,0,0};
        for (int l = 0; l < 4; l++) {
            unsigned long long ql = q[l];
            void * a1[16] = {&cells[l], &scales[l], &ql, &ql, &ql, &ql, &ql, &ql, &ql, &ql,
                             &partv, &npos[l], &capll, &one, &windowed, &nbone};
            CU_CHECK(cu_launch(fnv, 1, 1, 2, 512, 1, 1, 0, 0, (void **) a1, 0), "v1 lane");
            CU_CHECK(cu_sync(), "v1 sync");
            const long long g8 = groups[l] * 8;
            float * hm = (float *) malloc(32ULL * g8 * 130 * 4);
            CU_CHECK(cu_memcpyd(hm, (void *) part[l], 32ULL * g8 * 130 * 4), "down m4");
            float * hv = (float *) malloc(32ULL * 130 * 4);
            CU_CHECK(cu_memcpyd(hv, (void *) partv, 32ULL * 130 * 4), "down v1");
            for (int h = 0; h < 32; h++) {
                double M = -1e300;
                for (long long g = 0; g < g8; g++) {
                    float mg = hm[(h * g8 + g) * 130 + 0];
                    if (mg > M) M = mg;
                }
                double L = 0.0;
                float * mv = (float *) malloc(128 * 4);
                for (int d = 0; d < 128; d++) mv[d] = 0.0f;
                for (long long g = 0; g < g8; g++) {
                    const float * base = hm + (h * g8 + g) * 130;
                    if (base[1] <= 0.0f) continue;
                    const double w = exp((double) base[0] - M);
                    L += (double) base[1] * w;
                    for (int d = 0; d < 128; d++) mv[d] += (float) ((double) base[2 + d] * w);
                }
                const float * v1p = hv + h * 130;
                if (L <= 0.0) { nzero[l]++; continue; }
                if (v1p[1] <= 0.0f) { nvzero[l]++; continue; }
                nb++; nbl[l]++;
                for (int d = 0; d < 128; d++) {
                    float a = (float) (mv[d] / L);
                    float b = v1p[2 + d] / v1p[1];
                    double df = a - b; if (df < 0) df = -df;
                    sum_df += df; ndf++;
                    if (df > worst) worst = df;
                }
                free(mv);
            }
            free(hm);
            free(hv);
        }
        printf("M4E-PARITY worst=%.6g mean_df=%.6g blocks=%lld per-lane=%lld/%lld/%lld/%lld m4zero=%lld/%lld/%lld/%lld v1zero=%lld/%lld/%lld/%lld\n",
               worst, sum_df / (ndf > 0 ? ndf : 1), nb,
               nbl[0], nbl[1], nbl[2], nbl[3],
               nzero[0], nzero[1], nzero[2], nzero[3],
               nvzero[0], nvzero[1], nvzero[2], nvzero[3]);
    }
    return 0;
}
