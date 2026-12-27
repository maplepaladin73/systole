// Driver for the TMA probe kernel: load PTX, launch one block, check result.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CU_CHECK(x, what) { int _r = (x); if (_r) { fprintf(stderr, what " -> %d\n", _r); return 1; } }
typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*cumemcpy_t)(void *, void *, unsigned long long, int);
typedef int (*cumemcpyd_t)(void *, void *, unsigned long long);
typedef int (*cusync_t)(void);
typedef int (*cugeterr_t)(const char **);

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
    cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
    cumemcpyd_t cu_dtoh = (cumemcpyd_t) dlsym(drv, "cuMemcpyDtoH_v2");
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
    cugeterr_t cu_geterr = (cugeterr_t) dlsym(drv, "cuGetErrorString");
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
    void * fn; if (cu_fn(&fn, mod, "tma_probe") != 0) { fprintf(stderr, "no tma_probe\n"); return 1; }

    unsigned char host[512], out[512];
    for (int i = 0; i < 512; i++) host[i] = (unsigned char)(i * 7 + 3);
    memset(out, 0, sizeof(out));
    unsigned long long g_src = 0, g_dst = 0;
    CU_CHECK(cu_alloc(&g_src, 1024), "alloc src");
    CU_CHECK(cu_alloc(&g_dst, 1024), "alloc dst");
    CU_CHECK(cu_memcpy((void*)g_src, host, 512, 0), "memcpy h2d src");
    CU_CHECK(cu_memcpy((void*)g_dst, out, 512, 0), "memcpy h2d dst");
    void * p_src = (void*)g_src, * p_dst = (void*)g_dst;
    void * args[] = { &p_src, &p_dst };
    int rc = cu_launch(fn, 1, 1, 1, 32, 1, 1, 0, 0, args, 0);
    if (rc) { const char * e = 0; cu_geterr(&e); fprintf(stderr, "launch -> %d (%s)\n", rc, e ? e : "?"); return 2; }
    rc = cu_sync();
    if (rc) { const char * e = 0; cu_geterr(&e); fprintf(stderr, "sync -> %d (%s)\n", rc, e ? e : "?"); return 3; }
    CU_CHECK(cu_dtoh(out, (void*)g_dst, 512), "memcpy d2h");
    int bad = -1;
    for (int i = 0; i < 512; i++) if (out[i] != host[i]) { bad = i; break; }
    if (bad >= 0) { fprintf(stderr, "MISMATCH at %d: got %u want %u\n", bad, out[bad], host[bad]); return 4; }
    fprintf(stderr, "TMA PROBE PASS: cp.async.bulk global->shared executed, 512/512 bytes correct\n");
    return 0;
}
