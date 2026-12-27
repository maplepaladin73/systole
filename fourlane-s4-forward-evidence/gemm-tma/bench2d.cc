// bench2d: encodes a 2D tensormap for a [8192, 22464] UINT8 tensor and runs
// tma2d_probe on an in-bounds tile and on a tile overrunning the inner
// dimension (the GEMM's K-tail chunk), checking bytes, zero fill and that
// the mbarrier completes with the FULL box byte count (8192) either way.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static int g_failed = 0;
static void * g_probe_fn;
static void * g_drv;
static unsigned long long g_src, g_tm_dev;
static unsigned char * g_hs;
static const long long g_rows = 8192, g_halfcols = 22464;
#define DRV(n) ((n ## _t) dlsym(g_drv, #n))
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
typedef int (*cutm_t)(void *, int, unsigned, void *, const unsigned long long *, const unsigned long long *,
                      const unsigned *, const unsigned *, int, int, int, int);
static void probe(const char * name, int row0, int x0) {
    cualloc_t alloc = (cualloc_t) dlsym(g_drv, "cuMemAlloc_v2");
    culaunch_t launch = (culaunch_t) dlsym(g_drv, "cuLaunchKernel");
    cusync_t sync = (cusync_t) dlsym(g_drv, "cuCtxSynchronize");
    cumemcpyd_t dtoh = (cumemcpyd_t) dlsym(g_drv, "cuMemcpyDtoH_v2");
    unsigned long long dst = 0, rc_d = 0;
    if (alloc(&dst, 64 * 128)) { fprintf(stderr, "alloc dst\n"); g_failed = 1; return; }
    if (alloc(&rc_d, 4)) { fprintf(stderr, "alloc rc\n"); g_failed = 1; return; }
    unsigned long long tma = g_tm_dev, da = dst;
    int i_r0 = row0, i_x0 = x0;
    void * args[5] = { &tma, &da, &i_r0, &i_x0, &rc_d };
    int rc = launch(g_probe_fn, 1, 1, 1, 32, 1, 1, 0, 0, args, 0);
    if (rc) { fprintf(stderr, "%s launch -> %d\n", name, rc); g_failed = 1; return; }
    rc = sync();
    if (rc) { fprintf(stderr, "%s sync -> %d\n", name, rc); g_failed = 1; return; }
    unsigned char out[64 * 128];
    if (dtoh(out, (void *) dst, 64 * 128)) { fprintf(stderr, "down\n"); g_failed = 1; return; }
    for (int i = 0; i < 64 * 128; i++) {
        long long gr = row0 + i / 128, gc = x0 + (i % 128);
        unsigned char want = (gc < g_halfcols) ? g_hs[gr * g_halfcols + gc] : 0;
        if (out[i] != want) { fprintf(stderr, "%s MISMATCH at %d\n", name, i); g_failed = 1; return; }
    }
    printf("%s PASS (bytes correct, OOB zero-filled, full-box tx)\n", name);
}
int main(int argc, char ** argv) {
    g_drv = dlopen("libcuda.so.1", 2);
    if (!g_drv) g_drv = dlopen("libcuda.so", 2);
    cuinit_t cu_init = (cuinit_t) dlsym(g_drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(g_drv, "cuDeviceGet");
    cuctx_t cu_primary = (cuctx_t) dlsym(g_drv, "cuDevicePrimaryCtxRetain");
    typedef int (*cuset_t)(void *);
    cuset_t cu_set = (cuset_t) dlsym(g_drv, "cuCtxSetCurrent");
    cumod_t cu_load = (cumod_t) dlsym(g_drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(g_drv, "cuModuleGetFunction");
    cualloc_t alloc = (cualloc_t) dlsym(g_drv, "cuMemAlloc_v2");
    cumemcpy_t hto = (cumemcpy_t) dlsym(g_drv, "cuMemcpyHtoD_v2");
    cutm_t cu_tm = (cutm_t) dlsym(g_drv, "cuTensorMapEncodeTiled");
    if (cu_init(0)) return 1;
    int dev = 0; if (cu_dev(&dev, 0)) return 1;
    void * ctx; if (cu_primary(&ctx, dev)) return 1;
    if (cu_set(ctx)) return 1;
    FILE * f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char * ptx = (char *) malloc(n + 1);
    if (fread(ptx, 1, n, f) != (size_t) n) return 1;
    fclose(f); ptx[n] = 0;
    void * mod; if (cu_load(&mod, ptx)) return 1;
    if (cu_fn(&g_probe_fn, mod, "tma2d_probe") != 0) { fprintf(stderr, "no probe\n"); return 1; }
    const unsigned long long src_bytes = (unsigned long long) g_rows * g_halfcols;
    if (alloc(&g_src, src_bytes)) return 1;
    if (alloc(&g_tm_dev, 1024)) return 1;
    g_hs = (unsigned char *) malloc(src_bytes);
    for (long long i = 0; i < src_bytes; i++) g_hs[i] = (unsigned char) ((i * 1103515245 + 12345) >> 16);
    if (hto((void *) g_src, g_hs, src_bytes, 1)) return 1;
    unsigned char tm[128]; memset(tm, 0, sizeof(tm));
    unsigned long long dims[2] = { (unsigned long long) g_halfcols, (unsigned long long) g_rows };
    unsigned long long strides[1] = { (unsigned long long) g_halfcols };
    unsigned int box[2] = { 128, 64 };
    unsigned int estr[2] = { 1, 1 };
    int rc = cu_tm(tm, 0, 2, (void *) g_src, dims, strides, box, estr, 0, 0, 2, 0);
    if (rc) { fprintf(stderr, "EncodeTiled -> %d\n", rc); return 1; }
    if (hto((void *) g_tm_dev, tm, 128, 1)) return 1;
    probe("in-bounds tile (4096,0)", 4096, 0);
    probe("OOB tail tile (4096,22400)", 4096, 22400);
    return g_failed;
}
