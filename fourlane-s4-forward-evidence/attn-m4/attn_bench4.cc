// Standalone bench for kv_attn_partial_m4 (decode shape: 4 lanes x 1 position).
// Driver API only; loads /tmp/f7.ptx. Times the m4 launch at three group counts,
// then checks merged-output parity per (lane, head) against f_v1 (the scalar
// single-lane walk over the full span, one group), LSE-merged exactly as
// kv_attn_combine does.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <math.h>

typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cuset_t)(void *);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cumemcpy_t)(void *, void *, unsigned long long, int);
typedef int (*cumemcpyd_t)(void *, void *, unsigned long long);
typedef int (*cusync_t)(void);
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
    cuset_t cu_set = (cuset_t) dlsym(drv, "cuCtxSetCurrent");
    cumod_t cu_load = (cumod_t) dlsym(drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
    cumemcpyd_t cu_memcpyd = (cumemcpyd_t) dlsym(drv, "cuMemcpyDtoH_v2");
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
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

    FILE * f = fopen("/tmp/f7.ptx", "rb");
    if (!f) { fprintf(stderr, "no ptx\n"); return 1; }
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
    long long npos = (long long) CAP - 8;
    if (getenv("BI_NPOS")) npos = atoll(getenv("BI_NPOS"));
    long long capll = (long long) CAP;

    unsigned long long cells[4] = {0,0,0,0}, scales[4] = {0,0,0,0}, q[4] = {0,0,0,0};
    unsigned long long part = 0, partv = 0;
    for (int l = 0; l < 4; l++) {
        CU_CHECK(cu_alloc(&cells[l], CAP * 512), "alloc cells");
        CU_CHECK(cu_alloc(&scales[l], CAP * 16), "alloc scales");
        CU_CHECK(cu_alloc(&q[l], 32ULL * 128 * 4), "alloc q");
    }
    const int GMAX = 340;
    CU_CHECK(cu_alloc(&part, 4ULL * 32 * (GMAX * 8) * 130 * 4), "alloc part");
    CU_CHECK(cu_alloc(&partv, 4ULL * 32 * 1 * 130 * 4), "alloc partv");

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

    int groups_list[] = {85, 170, 340};
    for (int gi = 0; gi < 3; gi++) {
        long long groups = groups_list[gi];
        long long windowed = 0;
        void * args[17] = {&cells[0], &cells[1], &cells[2], &cells[3],
                           &scales[0], &scales[1], &scales[2], &scales[3],
                           &q[0], &q[1], &q[2], &q[3],
                           &part, &npos, &capll, &groups, &windowed};
        float times[5];
        for (int rep = 0; rep < 5; rep++) {
            void * e0 = 0, * e1 = 0;
            cu_ecreate(&e0, 0);
            cu_ecreate(&e1, 0);
            cu_erecord(e0, 0);
            CU_CHECK(cu_launch(fn, 8, (unsigned) groups, 1, 256, 1, 1, 0, 0, (void **) args, 0), "launch m4");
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
        printf("BENCH groups=%lld us=%.1f gbs=%.1f\n", groups, times[2],
               bytes / (times[2] * 1000.0));
    }

    // ---- parity: m4 (groups=170) vs f_v1 full-span single-group, per lane ----
    {
        long long groups = 170;
        long long windowed = 0;
        void * args[17] = {&cells[0], &cells[1], &cells[2], &cells[3],
                           &scales[0], &scales[1], &scales[2], &scales[3],
                           &q[0], &q[1], &q[2], &q[3],
                           &part, &npos, &capll, &groups, &windowed};
        CU_CHECK(cu_launch(fn, 8, (unsigned) groups, 1, 256, 1, 1, 0, 0, (void **) args, 0), "parity m4");
        long long one = 1;
        long long nbone = 1;
        for (int l = 0; l < 4; l++) {
            unsigned long long ql = q[l];
            void * a1[16] = {&cells[l], &scales[l], &ql, &ql, &ql, &ql, &ql, &ql, &ql, &ql,
                             &partv, &npos, &capll, &one, &windowed, &nbone};
            CU_CHECK(cu_launch(fnv, 1, 1, 2, 512, 1, 1, 0, 0, (void **) a1, 0), "parity v1");
            // note: f_v1 writes part slots for b=0; partv reused per lane, so read after each launch
        }
        CU_CHECK(cu_sync(), "parity sync");
        // download m4 partials for all lanes; partv holds the LAST lane only -- rerun per lane
        double worst = 0.0, sum_df = 0.0;
        long long ndf = 0, nb = 0;
        for (int l = 0; l < 4; l++) {
            unsigned long long ql = q[l];
            void * a1[16] = {&cells[l], &scales[l], &ql, &ql, &ql, &ql, &ql, &ql, &ql, &ql,
                             &partv, &npos, &capll, &one, &windowed, &nbone};
            CU_CHECK(cu_launch(fnv, 1, 1, 2, 512, 1, 1, 0, 0, (void **) a1, 0), "v1 again");
            CU_CHECK(cu_sync(), "v1 sync");
            const long long g8 = groups * 8;
            float * hm = (float *) malloc(32ULL * g8 * 130 * 4);
            CU_CHECK(cu_memcpyd(hm, (void *) (part + (unsigned long long) l * 32 * g8 * 130 * 4),
                               32ULL * g8 * 130 * 4), "down m4");
            float * hv = (float *) malloc(32ULL * 130 * 4);
            CU_CHECK(cu_memcpyd(hv, (void *) partv, 32ULL * 130 * 4), "down v1");
            for (int h = 0; h < 32; h++) {
                // merge m4's g8 partials for (l, h)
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
                if (L <= 0.0 || v1p[1] <= 0.0f) continue;
                nb++;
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
        printf("M4-PARITY groups=%lld blocks=%lld worst=%.6g mean_df=%.6g\n",
               groups, nb, worst, sum_df / (ndf > 0 ? ndf : 1));
    }
    return 0;
}
