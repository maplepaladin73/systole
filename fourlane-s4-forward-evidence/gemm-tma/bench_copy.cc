// bench_copy: times tma_copy across codes-copy sizes, driver API.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#define CU_CHECK(x, what) { int _r = (x); if (_r) { fprintf(stderr, what " -> %d\n", _r); return 1; } }
typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*cusync_t)(void *);
typedef int (*cueventcreate_t)(void **, int);
typedef int (*cueventrecord_t)(void *, void *);
typedef int (*cueventsync_t)(void *);
typedef int (*cueventelapsed_t)(float *, void *, void *);
int main(int argc, char ** argv) {
    void * drv = dlopen("libcuda.so.1", 2);
    if (!drv) drv = dlopen("libcuda.so", 2);
    cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
    cuctx_t cu_primary = (cuctx_t) dlsym(drv, "cuDevicePrimaryCtxRetain");
    typedef int (*cuset_t)(void *);
    cuset_t cu_set = (cuset_t) dlsym(drv, "cuCtxSetCurrent");
    cumod_t cu_load = (cumod_t) dlsym(drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
    cueventcreate_t cu_ecreate = (cueventcreate_t) dlsym(drv, "cuEventCreate");
    cueventrecord_t cu_erecord = (cueventrecord_t) dlsym(drv, "cuEventRecord");
    cueventsync_t cu_esync = (cueventsync_t) dlsym(drv, "cuEventSynchronize");
    cueventelapsed_t cu_eelapsed = (cueventelapsed_t) dlsym(drv, "cuEventElapsedTime");
    CU_CHECK(cu_init(0), "init");
    int dev = 0; CU_CHECK(cu_dev(&dev, 0), "dev");
    void * ctx; CU_CHECK(cu_primary(&ctx, dev), "ctx");
    CU_CHECK(cu_set(ctx), "setctx");
    FILE * f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char * ptx = (char *) malloc(n + 1);
    if (fread(ptx, 1, n, f) != (size_t) n) return 1;
    fclose(f); ptx[n] = 0;
    void * mod; CU_CHECK(cu_load(&mod, ptx), "load");
    void * fn; if (cu_fn(&fn, mod, "tma_copy") != 0) { fprintf(stderr, "no tma_copy\n"); return 1; }
    const int nchunk = 176, blocks = 128;
    const unsigned long long srcb = 64ULL * nchunk * 4096;
    unsigned long long src = 0, dst = 0;
    CU_CHECK(cu_alloc(&src, srcb), "alloc src");
    CU_CHECK(cu_alloc(&dst, 256), "alloc dst");
    int i_nc = nchunk;
    for (int cw = 128; cw <= 4096; cw *= 2) {
        unsigned long long sa = src, da = dst;
        void * args[4] = { &sa, &da, &i_nc, &cw };
        float times[5];
        for (int rep = 0; rep < 5; rep++) {
            void * e0 = 0, * e1 = 0;
            cu_ecreate(&e0, 0); cu_ecreate(&e1, 0);
            cu_erecord(e0, 0);
            CU_CHECK(cu_launch(fn, blocks, 1, 1, 1024, 1, 1, 0, 0, args, 0), "launch");
            cu_erecord(e1, 0);
            cu_esync(e1);
            float ms = 0; cu_eelapsed(&ms, e0, e1);
            times[rep] = ms * 1000.0f;
        }
        for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) if (times[j] < times[i]) { float t = times[i]; times[i] = times[j]; times[j] = t; }
        const double bytes = (double) blocks * nchunk * (64.0 * cw + 8192);
        printf("cw=%5d us=%8.1f GB/s=%6.0f\n", cw, times[2], bytes / (times[2] * 1e-6) / 1e9);
    }
    return 0;
}
