// bench_tma2d.c: times the pure tensor-tile copy stream (tma2d_rate) at the
// GEMM's shape: 128 blocks x 176 tiles of 8192 B, each block its own 64 rows.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x, what) { int _r = (x); if (_r) { fprintf(stderr, what " -> %d\n", _r); return 1; } }
typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int*, int);
typedef int (*cuctx_t)(void**, int);
typedef int (*cuset_t)(void*);
typedef int (*cumod_t)(void**, const void*);
typedef int (*cufn_t)(void**, void*, const char*);
typedef int (*culaunch_t)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
typedef int (*cualloc_t)(unsigned long long*, unsigned long long);
typedef int (*cumemset_t)(void*, int, unsigned long long);
typedef int (*cusync_t)(void);
typedef int (*cutm_t)(void*, int, unsigned, void*, const unsigned long long*, const unsigned long long*,
                      const unsigned int*, const unsigned int*, int, int, int, int);
typedef int (*cueventcreate_t)(void**, int);
typedef int (*cueventrecord_t)(void*, void*);
typedef int (*cueventsync_t)(void*);
typedef int (*cueventelapsed_t)(float*, void*, void*);
typedef int (*nvcreate_t)(void**, const char*, const char*, int, const char**, const char**);
typedef int (*nvcompile_t)(void*, int, const char**);
typedef int (*nvsize_t)(void*, unsigned long long*);
typedef int (*nvget_t)(void*, char*);

int main(int argc, char** argv) {
    void* drv = dlopen("libcuda.so.1", 2);
    if (!drv) drv = dlopen("libcuda.so", 2);
    cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
    cuctx_t cu_primary = (cuctx_t) dlsym(drv, "cuDevicePrimaryCtxRetain");
    cuset_t cu_set = (cuset_t) dlsym(drv, "cuCtxSetCurrent");
    cumod_t cu_load = (cumod_t) dlsym(drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
    cumemset_t cu_memset = (cumemset_t) dlsym(drv, "cuMemsetD8Async");
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
    cutm_t cu_tm = (cutm_t) dlsym(drv, "cuTensorMapEncodeTiled");
    cueventcreate_t cu_ecreate = (cueventcreate_t) dlsym(drv, "cuEventCreate");
    cueventrecord_t cu_erecord = (cueventrecord_t) dlsym(drv, "cuEventRecord");
    cueventsync_t cu_esync = (cueventsync_t) dlsym(drv, "cuEventSynchronize");
    cueventelapsed_t cu_eelapsed = (cueventelapsed_t) dlsym(drv, "cuEventElapsedTime");
    CHECK(cu_init(0), "init");
    fprintf(stderr, "a init ok\n");
    int dev = 0; CHECK(cu_dev(&dev, 0), "dev");
    void* ctx; CHECK(cu_primary(&ctx, dev), "ctx"); CHECK(cu_set(ctx), "setctx");

    void* rtc = dlopen("libnvrtc.so", 2);
    if (!rtc) rtc = dlopen("libnvrtc.so.12", 2);
    if (!rtc) rtc = dlopen("/usr/local/cuda/lib64/libnvrtc.so", 2);
    nvcreate_t nv_create = (nvcreate_t) dlsym(rtc, "nvrtcCreateProgram");
    nvcompile_t nv_compile = (nvcompile_t) dlsym(rtc, "nvrtcCompileProgram");
    nvsize_t nv_ptx_size = (nvsize_t) dlsym(rtc, "nvrtcGetPTXSize");
    nvget_t nv_ptx = (nvget_t) dlsym(rtc, "nvrtcGetPTX");
    nvsize_t nv_log_size = (nvsize_t) dlsym(rtc, "nvrtcGetProgramLogSize");
    nvget_t nv_log = (nvget_t) dlsym(rtc, "nvrtcGetProgramLog");

    FILE* f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char* src = (char*) malloc(n + 1);
    if (fread(src, 1, n, f) != (size_t) n) return 1;
    fclose(f); src[n] = 0;
    fprintf(stderr, "b\n");
    void* prog = 0;
    if (nv_create(&prog, src, "tma2d_rate.cu", 0, 0, 0) != 0) return 1;
    const char* opts[2] = {"--gpu-architecture=compute_120", "--std=c++17"};
    if (nv_compile(prog, 2, opts) != 0) {
        unsigned long long lb = 0;
        if (nv_log_size(prog, &lb) == 0 && lb > 1) {
            char* t = (char*) malloc(lb + 1);
            if (nv_log(prog, t) == 0) { t[lb] = 0; fprintf(stderr, "nvrtc:\n%s\n", t); }
        }
        return 1;
    }
    unsigned long long pb = 0;
    if (nv_ptx_size(prog, &pb) != 0) return 1;
    char* ptx = (char*) malloc(pb + 1);
    if (nv_ptx(prog, ptx) != 0) return 1;
    ptx[pb] = 0;
    fprintf(stderr, "c\n");
    void* mod; CHECK(cu_load(&mod, ptx), "load");
    void* fn; CHECK(cu_fn(&fn, mod, "tma2d_rate"), "fn");

    const int rows = 8192, halfcols = 22464, nchunk = 176;
    const double bytes = (double) 128 * nchunk * 8192;
    unsigned long long codes = 0, tm_dev = 0;
    CHECK(cu_alloc(&codes, (unsigned long long) rows * halfcols), "alloc");
    CHECK(cu_alloc(&tm_dev, 1024), "alloc tm");
    unsigned char tm[128]; memset(tm, 0, sizeof(tm));
    unsigned long long dims[2] = { (unsigned long long) halfcols, (unsigned long long) rows };
    unsigned long long strides[1] = { (unsigned long long) halfcols };
    unsigned int box[2] = { 128, 64 };
    unsigned int estr[2] = { 1, 1 };
    int rc = cu_tm(tm, 0, 2, (void*) codes, dims, strides, box, estr, 0, 3, 2, 0);
    if (rc) { fprintf(stderr, "EncodeTiled -> %d\n", rc); return 1; }
    {
        typedef int (*cumemcpy_t)(void*, void*, unsigned long long, int);
        cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
        CHECK(cu_memcpy((void*) tm_dev, tm, 128, 1), "copy tm");
    }
    fprintf(stderr, "f\n");
    unsigned long long tma = tm_dev;
    int i_nchunk = nchunk;
    void* args[2] = { &tma, &i_nchunk };
    float best = 1e30f;
    for (int rep = 0; rep < 7; rep++) {
        void *e0 = 0, *e1 = 0;
        cu_ecreate(&e0, 0); cu_ecreate(&e1, 0);
        cu_erecord(e0, 0);
        CHECK(cu_launch(fn, 128, 1, 1, 1024, 1, 1, 0, 0, args, 0), "launch");
        cu_erecord(e1, 0);
        cu_esync(e1);
        float ms = 0; cu_eelapsed(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    printf("tma2d pure tile stream: %.1f us, %.0f GB/s of %.0f MB (%d tiles/block)\n",
           best * 1e3, bytes / (best / 1e3) / 1e9, bytes / 1e6, nchunk);
    return 0;
}
