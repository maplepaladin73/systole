// bench_tma3: driver for the tensor-tile TMA GEMM: encodes the codes
// tensormap ([rows, halfcols] UINT8, box {128,64}, swizzle 128B), runs
// x_split + gemm_nvfp4_tma, parity vs gemm_ref, timing split+gemm.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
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
typedef int (*cutm_t)(void *, int, unsigned, void *, const unsigned long long *, const unsigned long long *,
                      const unsigned *, const unsigned *, int, int, int, int);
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
    cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
    cumemcpyd_t cu_dtoh = (cumemcpyd_t) dlsym(drv, "cuMemcpyDtoH_v2");
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
    cutm_t cu_tm = (cutm_t) dlsym(drv, "cuTensorMapEncodeTiled");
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
    void * fnm; if (cu_fn(&fnm, mod, "gemm_nvfp4_tma") != 0) { fprintf(stderr, "no gemm_nvfp4_tma\n"); return 1; }
    void * fns; if (cu_fn(&fns, mod, "x_split") != 0) { fprintf(stderr, "no x_split\n"); return 1; }
    void * fnr; if (cu_fn(&fnr, mod, "gemm_ref") != 0) { fprintf(stderr, "no gemm_ref\n"); return 1; }

    const int rows = (argc > 2 ? atoi(argv[2]) : 8192);
    const int cols = (argc > 3 ? atoi(argv[3]) : 44928);
    const int groups = cols / 16, npos = 8;
    const int nchunk = (groups + 15) >> 4;
    const double code_bytes = (double) rows * (cols / 2);
    const double scale_bytes = (double) rows * groups;
    const double x_bytes = (double) npos * cols * 4;
    unsigned long long codes = 0, scales = 0, x = 0, y = 0, yr = 0, xh = 0, xl = 0, tm_dev = 0;
    CU_CHECK(cu_alloc(&codes, code_bytes), "alloc codes");
    CU_CHECK(cu_alloc(&scales, scale_bytes), "alloc scales");
    CU_CHECK(cu_alloc(&x, x_bytes), "alloc x");
    CU_CHECK(cu_alloc(&y, (unsigned long long) npos * rows * 4), "alloc y");
    CU_CHECK(cu_alloc(&yr, (unsigned long long) npos * rows * 4), "alloc yr");
    const unsigned long long split_bytes = (unsigned long long) nchunk * 8 * 256 * 2;
    CU_CHECK(cu_alloc(&xh, split_bytes), "alloc xh");
    CU_CHECK(cu_alloc(&xl, split_bytes), "alloc xl");
    CU_CHECK(cu_alloc(&tm_dev, 1024), "alloc tm");

    unsigned char * hc = (unsigned char *) malloc(code_bytes);
    for (long long i = 0; i < (long long) code_bytes; i++) hc[i] = (unsigned char) ((i * 1103515245 + 12345) >> 16);
    CU_CHECK(cu_memcpy((void *) codes, hc, code_bytes, 1), "copy codes");
    unsigned char * hs = (unsigned char *) malloc(scale_bytes);
    for (long long i = 0; i < (long long) scale_bytes; i++) hs[i] = (unsigned char) ((i * 786433 + 2971) >> 12);
    CU_CHECK(cu_memcpy((void *) scales, hs, scale_bytes, 1), "copy scales");
    float * hx = (float *) malloc(x_bytes);
    for (long long i = 0; i < (long long) npos * cols; i++)
        hx[i] = 2.0f * (((unsigned) (i * 2654435761u) & 0xffff) / 65535.0f) - 1.0f;
    CU_CHECK(cu_memcpy((void *) x, hx, x_bytes, 1), "copy x");

    // tensormap over the codes tensor
    unsigned char tm[128]; memset(tm, 0, sizeof(tm));
    unsigned long long dims[2] = { (unsigned long long) (cols / 2), (unsigned long long) rows };
    unsigned long long strides[1] = { (unsigned long long) (cols / 2) };
    unsigned int box[2] = { 128, 64 };
    unsigned int estr[2] = { 1, 1 };
    int rc = cu_tm(tm, 0, 2, (void *) codes, dims, strides, box, estr, 0, 3, 2, 0);
    if (rc) { fprintf(stderr, "EncodeTiled -> %d\n", rc); return 1; }
    CU_CHECK(cu_memcpy((void *) tm_dev, tm, 128, 1), "copy tm");

    int i_rows = rows, i_cols = cols;
    float ts = 0.01f;
    unsigned long long ca = codes, sa = scales, xa = x, ya = y, yra = yr, xha = xh, xla = xl, tma = tm_dev;
    unsigned long long yp[8];
    for (int p = 0; p < 8; p++) yp[p] = y + (unsigned long long) p * rows * 4;
    void * am[15] = { &tma, &xha, &xla, &sa, &yp[0], &yp[1], &yp[2], &yp[3],
                      &yp[4], &yp[5], &yp[6], &yp[7], &i_rows, &i_cols, &ts };
    void * asp[4] = { &xa, &xha, &xla, &i_cols };
    void * ar[7] = { &ca, &sa, &xa, &yra, &i_rows, &i_cols, &ts };

    CU_CHECK(cu_launch(fns, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, asp, 0), "launch split");
    CU_CHECK(cu_launch(fnm, (unsigned) ((rows + 63) / 64), 1, 1, 1024, 1, 1, 0, 0, am, 0), "launch tma");
    CU_CHECK(cu_launch(fnr, (unsigned) ((rows + 47) / 48), (unsigned) npos, 1, 64, 1, 1, 0, 0, ar, 0), "launch ref");
    CU_CHECK(cu_sync(), "sync");

    float * h1 = (float *) malloc((size_t) npos * rows * 4);
    float * h2 = (float *) malloc((size_t) npos * rows * 4);
    CU_CHECK(cu_dtoh(h1, (void *) y, (unsigned long long) npos * rows * 4), "down y");
    CU_CHECK(cu_dtoh(h2, (void *) yr, (unsigned long long) npos * rows * 4), "down yr");
    double worst = 0.0, sum = 0.0;
    long long nbad = 0;
    long long badpos[8] = {0};
    for (long long i = 0; i < (long long) npos * rows; i++) {
        double df = h1[i] - h2[i]; if (df < 0) df = -df;
        sum += df;
        if (df > 1e-3) { nbad++; badpos[i / rows]++; }
        if (df > worst) worst = df;
    }
    printf("   bad by pos:"); for (int p = 0; p < 8; p++) printf(" %lld", badpos[p]);
    printf("\n");
    double sum_abs_ref = 0.0, max_abs_ref = 0.0;
    for (long long i = 0; i < (long long) npos * rows; i++) {
        double a = fabs(h2[i]); sum_abs_ref += a; if (a > max_abs_ref) max_abs_ref = a;
    }
    printf("PARITY n=%lld worst=%.6g mean=%.6g mean_abs_y=%.4g max_abs_y=%.4g rel_mean=%.3g rel_worst=%.3g nbad(>1e-3)=%lld\n",
           (long long) npos * rows, worst, sum / (npos * (double) rows),
           sum_abs_ref / (npos * (double) rows), max_abs_ref,
           (sum / (npos * (double) rows)) / (sum_abs_ref / (npos * (double) rows)),
           worst / max_abs_ref, nbad);

    const double total_bytes = code_bytes + scale_bytes + x_bytes;
    float tg[7], tc[7];
    for (int rep = 0; rep < 7; rep++) {
        void * e0 = 0, * e1 = 0, * e2 = 0;
        cu_ecreate(&e0, 0); cu_ecreate(&e1, 0); cu_ecreate(&e2, 0);
        cu_erecord(e0, 0);
        CU_CHECK(cu_launch(fns, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, asp, 0), "launch split");
        cu_erecord(e1, 0);
        CU_CHECK(cu_launch(fnm, (unsigned) ((rows + 63) / 64), 1, 1, 1024, 1, 1, 0, 0, am, 0), "launch tma");
        cu_erecord(e2, 0);
        cu_esync(e2);
        float ms = 0; cu_eelapsed(&ms, e0, e2); tc[rep] = ms * 1000.0f;
        cu_eelapsed(&ms, e1, e2); tg[rep] = ms * 1000.0f;
    }
    for (int i = 0; i < 7; i++) for (int j = i + 1; j < 7; j++) if (tg[j] < tg[i]) { float t = tg[i]; tg[i] = tg[j]; tg[j] = t; }
    for (int i = 0; i < 7; i++) for (int j = i + 1; j < 7; j++) if (tc[j] < tc[i]) { float t = tc[i]; tc[i] = tc[j]; tc[j] = t; }
    printf("BENCH tma3 gemm-only us=%.1f GB/s=%.0f | split+gemm us=%.1f GB/s=%.0f of 207.7 MB (codes %.0f + scales %.0f + x %.1f)\n",
           tg[3], total_bytes / (tg[3] * 1e-6) / 1e9,
           tc[3], total_bytes / (tc[3] * 1e-6) / 1e9, code_bytes / 1e6, scale_bytes / 1e6, x_bytes / 1e6);
    return 0;
}
