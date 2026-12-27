// Standalone driver-API bench for the fused attention kernel. Loads the NVRTC-built PTX of
// /tmp/f1.cu (kv_attn_partial_f), runs the zz_s7j shape, prints medians. Driver API only, so
// no cuda_runtime.h host-math conflicts.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cumemcpy_t)(void *, void *, unsigned long long, int);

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

    FILE * f = fopen("/tmp/f5.ptx", "rb");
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

    const unsigned long long CAP = 262144;
    const int NBATCH = (argc > 3 ? atoi(argv[3]) : 8);
    int groups_list[] = {85, 128, 170, 256, 340};

    unsigned long long cells = 0, scales = 0, q = 0, part = 0;
    CU_CHECK(cu_alloc(&cells, CAP * 512), "alloc cells");
    CU_CHECK(cu_alloc(&scales, CAP * 16), "alloc scales");
    CU_CHECK(cu_alloc(&q, 8ULL * 32 * 128 * 4), "alloc q");
    CU_CHECK(cu_alloc(&part, 8ULL * 32 * 340 * 130 * 4), "alloc part");

    signed char * hc = (signed char *) malloc(CAP * 512);
    for (unsigned long long i = 0; i < CAP * 512; i++)
        hc[i] = (signed char) (((i * 7 + (i >> 9)) & 0xff) - 128);
    CU_CHECK(cu_memcpy((void *) cells, hc, CAP * 512, 1), "copy cells");
    float * hs = (float *) malloc(CAP * 16);
    for (unsigned long long i = 0; i < CAP * 4; i++) hs[i] = 0.01f;
    CU_CHECK(cu_memcpy((void *) scales, hs, CAP * 16, 1), "copy scales");
    float * hq = (float *) malloc(32 * 128 * 4 * 8);
    for (int i = 0; i < 32 * 128 * 8; i++) hq[i] = 0.5f;
    CU_CHECK(cu_memcpy((void *) q, hq, 8ULL * 32 * 128 * 4, 1), "copy q");

    for (int gi = 0; gi < 5; gi++) {
        long long groups = groups_list[gi];
        long long npos = (long long) CAP - 8;
        unsigned long long capll = CAP;
        long long windowed = 0;
        long long nbatch = NBATCH;
        unsigned long long qaddr = q;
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
            CU_CHECK(cu_launch(fn, (unsigned) NBATCH, (unsigned) groups, (unsigned) (argc > 2 ? atoi(argv[2]) : 2), 512, 1, 1, 0, 0,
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
    return 0;
}
