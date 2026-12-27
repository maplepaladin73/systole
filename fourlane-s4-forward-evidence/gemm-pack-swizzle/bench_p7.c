// bench_sweep.c: NVRTC-compiles the extracted engine kernel source plus the
// N-stage TMA GEMM variants, and times each against parity from gemm_ref.
// Mirrors the engine's own compile path (nvrtc -> driver JIT) and the
// standalone tma3 bench's tensormap and timing method.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define CHECK(x, what) { int _r = (x); if (_r) { fprintf(stderr, what " -> %d\n", _r); return 1; } }
typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int*, int);
typedef int (*cuctx_t)(void**, int);
typedef int (*cuset_t)(void*);
typedef int (*cumod_t)(void**, const void*);
typedef int (*cufn_t)(void**, void*, const char*);
typedef int (*culaunch_t)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
typedef int (*cualloc_t)(unsigned long long*, unsigned long long);
typedef int (*cumemcpy_t)(void*, void*, unsigned long long, int);
typedef int (*cumemcpyd_t)(void*, void*, unsigned long long);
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
    if (!drv) dlopen("libcuda.so", 2);
    cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
    cuctx_t cu_primary = (cuctx_t) dlsym(drv, "cuDevicePrimaryCtxRetain");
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
    CHECK(cu_init(0), "init");
    int dev = 0; CHECK(cu_dev(&dev, 0), "dev");
    void* ctx; CHECK(cu_primary(&ctx, dev), "ctx"); CHECK(cu_set(ctx), "setctx");

    void* rtc = dlopen("libnvrtc.so", 2);
    if (!rtc) rtc = dlopen("libnvrtc.so.12", 2);
    if (!rtc) rtc = dlopen("/usr/local/cuda/lib64/libnvrtc.so", 2);
    if (!rtc) { fprintf(stderr, "no nvrtc\n"); return 1; }
    nvcreate_t nv_create = (nvcreate_t) dlsym(rtc, "nvrtcCreateProgram");
    nvcompile_t nv_compile = (nvcompile_t) dlsym(rtc, "nvrtcCompileProgram");
    nvsize_t nv_ptx_size = (nvsize_t) dlsym(rtc, "nvrtcGetPTXSize");
    nvget_t nv_ptx = (nvget_t) dlsym(rtc, "nvrtcGetPTX");
    nvsize_t nv_log_size = (nvsize_t) dlsym(rtc, "nvrtcGetProgramLogSize");
    nvget_t nv_log = (nvget_t) dlsym(rtc, "nvrtcGetProgramLog");

    FILE* f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "no source\n"); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char* src = (char*) malloc(n + 1);
    if (fread(src, 1, n, f) != (size_t) n) return 1;
    fclose(f); src[n] = 0;
    void* prog = 0;
    if (nv_create(&prog, src, "w_sweep.cu", 0, 0, 0) != 0) { fprintf(stderr, "create\n"); return 1; }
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
    void* mod; CHECK(cu_load(&mod, ptx), "load");
    void *fn_split, *fn_ref;
    CHECK(cu_fn(&fn_split, mod, "x_split8"), "split");
    void* fn_split_p;
    CHECK(cu_fn(&fn_split_p, mod, "x_split8p"), "splitp");
    void* fn_split_i;
    CHECK(cu_fn(&fn_split_i, mod, "x_split8i"), "spliti");
    CHECK(cu_fn(&fn_ref, mod, "gemm_ref"), "ref");

    const int rows = (argc > 2 ? atoi(argv[2]) : 8192);
    const int cols = (argc > 3 ? atoi(argv[3]) : 44928);
    const int groups = cols / 16, npos = 8;
    const int nchunk = (groups + 15) >> 4;
    const double code_bytes = (double) rows * (cols / 2);
    const double scale_bytes = (double) rows * groups;
    const double x_bytes = (double) npos * cols * 4;
    unsigned long long codes = 0, scales = 0, x = 0, y = 0, yr = 0, xh = 0, xl = 0, tm_dev = 0;
    CHECK(cu_alloc(&codes, code_bytes), "alloc codes");
    CHECK(cu_alloc(&scales, scale_bytes), "alloc scales");
    CHECK(cu_alloc(&x, x_bytes), "alloc x");
    CHECK(cu_alloc(&y, (unsigned long long) npos * rows * 4), "alloc y");
    CHECK(cu_alloc(&yr, (unsigned long long) npos * rows * 4), "alloc yr");
    const unsigned long long split_bytes = (unsigned long long) nchunk * 8 * 264 * 2;
    const unsigned long long isplit_bytes = (unsigned long long) nchunk * 8 * 272 * 4;
    CHECK(cu_alloc(&xh, split_bytes), "alloc xh");
    CHECK(cu_alloc(&xl, split_bytes), "alloc xl");
    CHECK(cu_alloc(&tm_dev, 1024), "alloc tm");
    unsigned long long xi = 0;
    CHECK(cu_alloc(&xi, (unsigned long long) nchunk * 8 * 272 * 4), "alloc xi");

    unsigned char* hc = (unsigned char*) malloc(code_bytes);
    for (long long i = 0; i < (long long) code_bytes; i++) hc[i] = (unsigned char) ((i * 1103515245 + 12345) >> 16);
    CHECK(cu_memcpy((void*) codes, hc, code_bytes, 1), "copy codes");
    unsigned char* hs = (unsigned char*) malloc(scale_bytes);
    for (long long i = 0; i < (long long) scale_bytes; i++) hs[i] = (unsigned char) ((i * 786433 + 2971) >> 12);
    CHECK(cu_memcpy((void*) scales, hs, scale_bytes, 1), "copy scales");
    float* hx = (float*) malloc(x_bytes);
    for (long long i = 0; i < (long long) npos * cols; i++)
        hx[i] = 2.0f * (((unsigned) (i * 2654435761u) & 0xffff) / 65535.0f) - 1.0f;
    CHECK(cu_memcpy((void*) x, hx, x_bytes, 1), "copy x");

    unsigned char tm[128]; memset(tm, 0, sizeof(tm));
    unsigned long long dims[2] = { (unsigned long long) (cols / 2), (unsigned long long) rows };
    unsigned long long strides[1] = { (unsigned long long) (cols / 2) };
    unsigned int box[2] = { 128, 64 };
    unsigned int estr[2] = { 1, 1 };
    int rc = cu_tm(tm, 0, 2, (void*) codes, dims, strides, box, estr, 0, 3, 2, 0);
    if (rc) { fprintf(stderr, "EncodeTiled -> %d\n", rc); return 1; }
    CHECK(cu_memcpy((void*) tm_dev, tm, 128, 1), "copy tm");

    // p7's codes: each 8-byte group reordered to [0,4,1,5,2,6,3,7], so the
    // consumer's u16 pair read is the exact inverse and the result is bit-identical.
    unsigned long long pcodes = 0;
    CHECK(cu_alloc(&pcodes, code_bytes), "alloc pcodes");
    unsigned char* hcp = (unsigned char*) malloc(code_bytes);
    for (long long i = 0; i < (long long) code_bytes; i += 8) {
        for (int j = 0; j < 4; ++j) {
            hcp[i + 2 * j] = hc[i + j];
            hcp[i + 2 * j + 1] = hc[i + j + 4];
        }
    }
    CHECK(cu_memcpy((void*) pcodes, hcp, code_bytes, 1), "copy pcodes");
    unsigned char tm2[128]; memset(tm2, 0, sizeof(tm2));
    rc = cu_tm(tm2, 0, 2, (void*) pcodes, dims, strides, box, estr, 0, 3, 2, 0);
    if (rc) { fprintf(stderr, "EncodeTiled2 -> %d\n", rc); return 1; }
    unsigned long long tm2_dev = 0;
    CHECK(cu_alloc(&tm2_dev, 1024), "alloc tm2");
    CHECK(cu_memcpy((void*) tm2_dev, tm2, 128, 1), "copy tm2");

    int i_rows = rows, i_cols = cols, i_live = 8;
    float ts = 0.01f;
    unsigned long long ca = codes, sa = scales, xa = x, ya = y, yra = yr, xha = xh, xla = xl, tma = tm_dev;
    unsigned long long xp[8], yp[8];
    for (int p = 0; p < 8; p++) { xp[p] = x + (unsigned long long) p * cols * 4; yp[p] = y + (unsigned long long) p * rows * 4; }
    void* asp[11] = { &xp[0], &xp[1], &xp[2], &xp[3], &xp[4], &xp[5], &xp[6], &xp[7], &xha, &xla, &i_cols };
    void* am[16] = { &tma, &xha, &xla, &sa, &yp[0], &yp[1], &yp[2], &yp[3],
                     &yp[4], &yp[5], &yp[6], &yp[7], &i_rows, &i_cols, &ts, &i_live };
    void* ar[7] = { &ca, &sa, &xa, &yra, &i_rows, &i_cols, &ts };

    float* h1 = (float*) malloc((size_t) npos * rows * 4);
    float* h2 = (float*) malloc((size_t) npos * rows * 4);
    const double total_bytes = code_bytes + scale_bytes + x_bytes;
    const unsigned gblocks = (unsigned) ((rows + 63) / 64);

    const char* names[3] = {"gemm_tma_b7", "gemm_tma_p7", 0};
    for (int v = 0; v < 2; ++v) {
        const char* name = names[v];
        void* fn;
        if (cu_fn(&fn, mod, name) != 0) { fprintf(stderr, "no %s\n", name); return 1; }
        unsigned long long xia = xi;
        void* asp_u[10] = { &xp[0], &xp[1], &xp[2], &xp[3], &xp[4], &xp[5], &xp[6], &xp[7],
                            &xia, &i_cols };
        void* am_u[16] = { &tma, &xia, &xia, &sa, &yp[0], &yp[1], &yp[2], &yp[3],
                           &yp[4], &yp[5], &yp[6], &yp[7], &i_rows, &i_cols, &ts, &i_live };
        unsigned long long tm2a = tm2_dev;
        void* am_p[16];
        memcpy(am_p, am_u, sizeof(am_u));
        am_p[0] = &tm2a;
        const int is_u = 1;  (void) name;
        void* fs = is_u ? fn_split_i : (strcmp(name, "gemm_tma_w") == 0) ? fn_split_p : fn_split;
        void** aspv = is_u ? asp_u : asp;
        void** amv = (v == 0) ? am_u : am_p;
        CHECK(cu_launch(fs, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, aspv, 0), "split");
        int lrc = cu_launch(fn, gblocks, 1, 1, 1024, 1, 1, 0, 0, amv, 0);
        if (lrc != 0) { printf("%s launch -> %d (shared over limit?)\n", name, lrc); continue; }
        CHECK(cu_launch(fn_ref, (unsigned) ((rows + 47) / 48), (unsigned) npos, 1, 64, 1, 1, 0, 0, ar, 0), "ref");
        CHECK(cu_sync(), "sync");
        CHECK(cu_dtoh(h1, (void*) y, (unsigned long long) npos * rows * 4), "down y");
        CHECK(cu_dtoh(h2, (void*) yr, (unsigned long long) npos * rows * 4), "down yr");
        double worst = 0.0, sum = 0.0;
        long long nbad = 0;
        long long shown = 0;
        for (long long i = 0; i < (long long) npos * rows; i++) {
            double df = h1[i] - h2[i]; if (df < 0) df = -df;
            sum += df;
            if (df > 1e-3) {
                nbad++;
                if (shown < 12) {
                    long long pos = i / rows, row = i % rows;
                    printf("  bad pos=%lld row=%lld (blk %lld r%lld) got=%.6g want=%.6g\n",
                           pos, row, row / 64, row % 64, h1[i], h2[i]);
                    shown++;
                }
            }
            if (df > worst) worst = df;
        }
        float tg[7], tc[7];
        for (int rep = 0; rep < 7; rep++) {
            void *e0 = 0, *e1 = 0, *e2 = 0;
            cu_ecreate(&e0, 0); cu_ecreate(&e1, 0); cu_ecreate(&e2, 0);
            cu_erecord(e0, 0);
            cu_launch(fs, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, aspv, 0);
            cu_erecord(e1, 0);
            cu_launch(fn, gblocks, 1, 1, 1024, 1, 1, 0, 0, amv, 0);
            cu_erecord(e2, 0);
            cu_esync(e2);
            float ms = 0; cu_eelapsed(&ms, e0, e2); tc[rep] = ms * 1000.0f;
            cu_eelapsed(&ms, e1, e2); tg[rep] = ms * 1000.0f;
        }
        for (int i = 0; i < 7; i++) for (int j = i + 1; j < 7; j++) if (tg[j] < tg[i]) { float t = tg[i]; tg[i] = tg[j]; tg[j] = t; }
        for (int i = 0; i < 7; i++) for (int j = i + 1; j < 7; j++) if (tc[j] < tc[i]) { float t = tc[i]; tc[i] = tc[j]; tc[j] = t; }
        printf("%s PARITY worst=%.6g mean=%.6g nbad=%lld | gemm us=%.1f GB/s=%.0f | split+gemm us=%.1f GB/s=%.0f\n",
               name, worst, sum / (npos * (double) rows), nbad,
               tg[3], total_bytes / (tg[3] * 1e-6) / 1e9,
               tc[3], total_bytes / (tc[3] * 1e-6) / 1e9);
    }
    return 0;
}
