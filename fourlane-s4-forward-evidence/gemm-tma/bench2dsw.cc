// bench2dsw: encodes the same 2D tensormap with a swizzle mode from argv[2]
// and verifies the exact shared-memory placement: for swizzle NONE the tile
// lands linear (byte = r*128+c); for SWIZZLE_128B the 16-B unit index of each
// row is XORed with (r % 8) (byte = r*128 + (((c>>4)^(r&7))<<4) + (c&15)).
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
int main(int argc, char ** argv) {
    const int swz = atoi(argv[2]);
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
    cumemcpyd_t dtoh = (cumemcpyd_t) dlsym(g_drv, "cuMemcpyDtoH_v2");
    culaunch_t launch = (culaunch_t) dlsym(g_drv, "cuLaunchKernel");
    cusync_t sync = (cusync_t) dlsym(g_drv, "cuCtxSynchronize");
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
    unsigned long long dst = 0, rc_d = 0;
    if (alloc(&dst, 64 * 128)) return 1;
    if (alloc(&rc_d, 4)) return 1;
    g_hs = (unsigned char *) malloc(src_bytes);
    for (long long i = 0; i < src_bytes; i++) g_hs[i] = (unsigned char) ((i * 1103515245 + 12345) >> 16);
    if (hto((void *) g_src, g_hs, src_bytes, 1)) return 1;
    unsigned char tm[128]; memset(tm, 0, sizeof(tm));
    unsigned long long dims[2] = { (unsigned long long) g_halfcols, (unsigned long long) g_rows };
    unsigned long long strides[1] = { (unsigned long long) g_halfcols };
    unsigned int box[2] = { 128, 64 };
    unsigned int estr[2] = { 1, 1 };
    int rc = cu_tm(tm, 0, 2, (void *) g_src, dims, strides, box, estr, 0, swz, 2, 0);
    if (rc) { fprintf(stderr, "EncodeTiled swz=%d -> %d\n", swz, rc); return 1; }
    if (hto((void *) g_tm_dev, tm, 128, 1)) return 1;
    const int row0 = 4096, x0 = 0;
    unsigned long long tma = g_tm_dev, da = dst;
    int i_r0 = row0, i_x0 = x0;
    void * args[5] = { &tma, &da, &i_r0, &i_x0, &rc_d };
    rc = launch(g_probe_fn, 1, 1, 1, 32, 1, 1, 0, 0, args, 0);
    if (rc) { fprintf(stderr, "launch -> %d\n", rc); return 2; }
    rc = sync();
    if (rc) { fprintf(stderr, "sync -> %d\n", rc); return 3; }
    unsigned char out[64 * 128];
    if (dtoh(out, (void *) dst, 64 * 128)) return 1;
    int bad = -1;
    for (int r = 0; r < 64 && bad < 0; r++) {
        for (int c = 0; c < 128; c++) {
            int sm = (swz == 0) ? (r * 128 + c)
                               : (r * 128 + ((((c >> 4) ^ (r & 7)) << 4) + (c & 15)));
            if (out[sm] != g_hs[(long long)(row0 + r) * g_halfcols + x0 + c]) { bad = r * 1000 + c; break; }
        }
    }
    if (bad >= 0) { fprintf(stderr, "swz=%d MISMATCH at r,c=%d\n", swz, bad); return 4; }
    printf("swz=%d PASS: placement formula verified\n", swz);
    return 0;
}
