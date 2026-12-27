// Fragment-layout probe driver, modeled on attn_bench2.cc (driver API only).
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CU_CHECK(x, what) { int _r = (x); if (_r) { fprintf(stderr, what " -> %d\n", _r); return 1; } }
typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cumemcpyt_t)(void *, void *, unsigned long long);
typedef int (*cumemsetd8_t)(void *, unsigned char, unsigned long long);
typedef int (*cuset_t)(void *);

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
    cumemcpyt_t cu_dtoh = (cumemcpyt_t) dlsym(drv, "cuMemcpyDtoH_v2");
    cumemsetd8_t cu_memset = (cumemsetd8_t) dlsym(drv, "cuMemsetD8_v2");
    CU_CHECK(cu_init(0), "init");
    int dev = 0;
    CU_CHECK(cu_dev(&dev, 0), "dev");
    void * ctx;
    CU_CHECK(cu_primary(&ctx, dev), "ctx");
    CU_CHECK(cu_set(ctx), "setctx");
    FILE * f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> ptx(sz + 1);
    if (fread(ptx.data(), 1, sz, f) != (size_t) sz) { fprintf(stderr, "read\n"); return 1; }
    fclose(f);
    ptx[sz] = 0;
    void * mod;
    CU_CHECK(cu_load(&mod, ptx.data()), "load");
    void * fn;
    if (cu_fn(&fn, mod, "probe_frag") != 0) { fprintf(stderr, "no kernel\n"); return 1; }
    unsigned long long out;
    CU_CHECK(cu_alloc(&out, 128 * 4), "alloc");
    std::vector<float> host(128, 0.0f);
    for (int m = 0; m < 2; m++) {
        CU_CHECK(cu_memset((void *) out, 0, 128 * 4), "memset");
        void * args[2];
        args[0] = (void *) &out;
        args[1] = (void *) &m;
        CU_CHECK(cu_launch(fn, 1, 1, 1, 512, 1, 1, 0, 0, args, 0), "launch");
        CU_CHECK(cu_dtoh(host.data(), (void *) out, 128 * 4), "dtoh");
        printf("== mode %d: %s ==\n", m, m == 0 ? "A layout (B one-hot: D[r][n]=A[r][n])" : "B layout (A one-hot: D[r][n]=B[r][n])");
        printf("     n=0    1    2    3    4    5    6    7\n");
        for (int r = 0; r < 16; r++) {
            printf("r%-2d", r);
            for (int n = 0; n < 8; n++) printf(" %4.0f", host[r * 8 + n]);
            printf("\n");
        }
    }
    return 0;
}
