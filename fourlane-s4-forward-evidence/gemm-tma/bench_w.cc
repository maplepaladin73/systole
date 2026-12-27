// bench_w: driver-API bench for the tensor-core weight GEMM vs the scalar
// reference, on the engine's own tensor shape (8192 x 44928 NVFP4).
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
    void * fnm; if (cu_fn(&fnm, mod, "gemm_nvfp4_m") != 0) { fprintf(stderr, "no gemm_nvfp4_m\n"); return 1; }
    void * fnr; if (cu_fn(&fnr, mod, "gemm_ref") != 0) { fprintf(stderr, "no gemm_ref\n"); return 1; }

    const int rows = (argc > 2 ? atoi(argv[2]) : 8192);
    const int cols = (argc > 3 ? atoi(argv[3]) : 44928);
    const int groups = cols / 16, npos = 8;
    const double code_bytes = (double) rows * (cols / 2);
    const double scale_bytes = (double) rows * groups;
    const double x_bytes = (double) npos * cols * 4;
    unsigned long long codes = 0, scales = 0, x = 0, y = 0, yr = 0;
    CU_CHECK(cu_alloc(&codes, code_bytes), "alloc codes");
    CU_CHECK(cu_alloc(&scales, scale_bytes), "alloc scales");
    CU_CHECK(cu_alloc(&x, x_bytes), "alloc x");
    CU_CHECK(cu_alloc(&y, (unsigned long long) npos * rows * 4), "alloc y");
    CU_CHECK(cu_alloc(&yr, (unsigned long long) npos * rows * 4), "alloc yr");

    unsigned char * hc = (unsigned char *) malloc(code_bytes);
    for (long long i = 0; i < (long long) code_bytes; i++) hc[i] = (unsigned char) ((i * 1103515245 + 12345) >> 16);
    if (getenv("BI_CODES")) { int v = (int) strtol(getenv("BI_CODES"), 0, 0); for (long long i = 0; i < (long long) code_bytes; i++) hc[i] = (unsigned char) v; }
    CU_CHECK(cu_memcpy((void *) codes, hc, code_bytes, 1), "copy codes");
    unsigned char * hs = (unsigned char *) malloc(scale_bytes);
    for (long long i = 0; i < (long long) scale_bytes; i++) hs[i] = (unsigned char) ((i * 786433 + 2971) >> 12);
    if (getenv("BI_SCALES")) { int v = (int) strtol(getenv("BI_SCALES"), 0, 0); for (long long i = 0; i < (long long) scale_bytes; i++) hs[i] = (unsigned char) v; }
    CU_CHECK(cu_memcpy((void *) scales, hs, scale_bytes, 1), "copy scales");
    float * hx = (float *) malloc(x_bytes);
    for (long long i = 0; i < (long long) npos * cols; i++)
        hx[i] = 2.0f * (((unsigned) (i * 2654435761u) & 0xffff) / 65535.0f) - 1.0f;
    if (getenv("BI_X")) { float v = (float) atof(getenv("BI_X")); for (long long i = 0; i < (long long) npos * cols; i++) hx[i] = v; }
    if (getenv("BI_X1")) { // one-hot: dim D0 only
        int d0 = atoi(getenv("BI_X1"));
        for (long long i = 0; i < (long long) npos * cols; i++) hx[i] = 0.0f;
        for (int p = 0; p < npos; p++) hx[(long long) p * cols + d0] = 1.0f;
    }
    CU_CHECK(cu_memcpy((void *) x, hx, x_bytes, 1), "copy x");

    int i_rows = rows, i_cols = cols;
    float ts = 0.01f;
    unsigned long long ya = y, yra = yr, ca = codes, sa = scales;
    unsigned long long xp[8];
    for (int p = 0; p < 8; p++) xp[p] = x + (unsigned long long) p * cols * 4;
    unsigned long long yp[8];
    for (int p = 0; p < 8; p++) yp[p] = y + (unsigned long long) p * rows * 4;
    unsigned long long xa = x;
    void * am[21] = {&ca, &sa, &xa, &xa, &xa, &xa, &xa, &xa, &xa, &xa,
                     &ya, &ya, &ya, &ya, &ya, &ya, &ya, &ya,
                     &i_rows, &i_cols, &ts};
    // gemm_nvfp4_m takes 8 distinct x pointers, all the same buffer here
    void * am2[21] = {&ca, &sa, &xp[0], &xp[1], &xp[2], &xp[3], &xp[4], &xp[5], &xp[6], &xp[7],
                      &yp[0], &yp[1], &yp[2], &yp[3], &yp[4], &yp[5], &yp[6], &yp[7],
                      &i_rows, &i_cols, &ts};

    // reference: grid (rows/256, npos)
    void * ar[8] = {&ca, &sa, &xa, &yra, &i_rows, &i_cols, &ts};
    CU_CHECK(cu_launch(fnr, (unsigned) ((rows + 63) / 64), (unsigned) npos, 1, 64, 1, 1, 0, 0, (void **) ar, 0), "launch ref");
    CU_CHECK(cu_launch(fnm, (unsigned) ((rows + 63) / 64), 1, 1, 1024, 1, 1, 0, 0, (void **) am2, 0), "launch m");
    typedef int (*cusync_t)(void *);
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
    CU_CHECK(cu_sync(0), "sync");

    float * h1 = (float *) malloc((size_t) npos * rows * 4);
    float * h2 = (float *) malloc((size_t) npos * rows * 4);
    CU_CHECK(cu_dtoh(h1, (void *) y, (unsigned long long) npos * rows * 4), "down y");
    CU_CHECK(cu_dtoh(h2, (void *) yr, (unsigned long long) npos * rows * 4), "down yr");
    double worst = 0.0, worst_rel = 0.0, sum = 0.0;
    long long nbad = 0;
    long long badpos[8] = {0}, badrowblk[1024] = {0};
    long long wb = -1; double wbv = 0;
    for (long long i = 0; i < (long long) npos * rows; i++) {
        double df = h1[i] - h2[i]; if (df < 0) df = -df;
        double rel = df / (fabs(h2[i]) > 1e-6 ? fabs(h2[i]) : 1.0);
        sum += df;
        if (df > 1e-3) { nbad++; badpos[i / rows]++; badrowblk[(i % rows) / 64]++; }
        if (df > worst) worst = df;
        if (rel > worst_rel) worst_rel = rel;
        if (df > wbv) { wbv = df; wb = i; }
    }
    printf("   bad by pos:"); for (int p = 0; p < 8; p++) printf(" %lld", badpos[p]);
    printf("   worst at pos=%lld row=%lld (blk %lld)\n", wb / rows, wb % rows, (wb % rows) / 64);
    long long nb0 = 0;
    for (int b = 0; b < 1024; b++) if (badrowblk[b]) nb0++;
    printf("   blocks with any bad: %lld of 128; first few:", nb0);
    for (int b = 0, k = 0; b < 128 && k < 8; b++) if (badrowblk[b]) { printf(" %d:%lld", b, badrowblk[b]); k++; }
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

    // host-side expected values for a small sample: port of the engine's dequant
    if (rows <= 256 && cols <= 512) {
        auto e2m1 = [](int m) { return (m == 0) ? 0.0f : (m == 1) ? 0.5f : (m == 2) ? 1.0f : (m == 3) ? 1.5f
                       : (m == 4) ? 2.0f : (m == 5) ? 3.0f : (m == 6) ? 4.0f : 6.0f; };
        auto ue4m3 = [&](unsigned char b) {
            unsigned e = (b >> 3) & 15u, m = b & 7u;
            int k = (int) e - 7;
            float p = 1.0f;
            if (k >= 0) { for (int i = 0; i < k; ++i) p *= 2.0f; }
            else { for (int i = 0; i < -k; ++i) p *= 0.5f; }
            float mag = (e == 0u) ? ((float) m * 0.125f * 0.015625f) : ((1.0f + (float) m * 0.125f) * p);
            return (b & 0x80u) ? -mag : mag;
        };
        for (int p = 0; p < 2; p++) {
            for (int r = 0; r < 4; r++) {
                float acc = 0.0f;
                for (int g = 0; g < groups; g++) {
                    float s = 0.0f;
                    for (int b = 0; b < 8; b++) {
                        unsigned char byte = hc[(long long) r * (cols / 2) + g * 8 + b];
                        float w0 = ((byte & 8) ? -1.0f : 1.0f) * e2m1(byte & 7);
                        float w1 = ((byte & 128) ? -1.0f : 1.0f) * e2m1((byte >> 4) & 7);
                        s += w0 * hx[(long long) p * cols + g * 16 + 2 * b]
                           + w1 * hx[(long long) p * cols + g * 16 + 2 * b + 1];
                    }
                    acc += s * (ue4m3(hs[(long long) r * groups + g]) * 0.01f);
                }
                long long i = (long long) p * rows + r;
                printf("   p%d r%d host=%.6f m=%.6f ref=%.6f\n", p, r, acc, h1[i], h2[i]);
            }
        }
    }

    // timing
    const double total_bytes = code_bytes + scale_bytes + x_bytes;
    float times[7];
    for (int rep = 0; rep < 7; rep++) {
        void * e0 = 0, * e1 = 0;
        cu_ecreate(&e0, 0); cu_ecreate(&e1, 0);
        cu_erecord(e0, 0);
        CU_CHECK(cu_launch(fnm, (unsigned) ((rows + 63) / 64), 1, 1, 1024, 1, 1, 0, 0, (void **) am2, 0), "launch m");
        cu_erecord(e1, 0);
        cu_esync(e1);
        float ms = 0; cu_eelapsed(&ms, e0, e1);
        times[rep] = ms * 1000.0f;
    }
    for (int i = 0; i < 7; i++) for (int j = i + 1; j < 7; j++) if (times[j] < times[i]) { float t = times[i]; times[i] = times[j]; times[j] = t; }
    printf("BENCH gemm_nvfp4_m us=%.1f GB/s=%.0f of 207.7 MB (codes %.0f + scales %.0f + x %.1f)\n",
           times[3], total_bytes / (times[3] * 1e-6) / 1e9, code_bytes / 1e6, scale_bytes / 1e6, x_bytes / 1e6);
    return 0;
}
