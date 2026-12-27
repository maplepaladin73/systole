// check_ugemm.c: gemm_tma_u on a minimal shape (64 rows, 512 cols, 2 chunks),
// full dump of got vs want per (pos, row) — the layout bug must be visible
// at this size. Splits verified separately by check_split.c.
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
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
    cumemcpyd_t cu_dtoh = (cumemcpyd_t) dlsym(drv, "cuMemcpyDtoH_v2");
    cusync_t cu_sync = (cusync_t) dlsym(drv, "cuCtxSynchronize");
    cutm_t cu_tm = (cutm_t) dlsym(drv, "cuTensorMapEncodeTiled");
    void* rtc = dlopen("libnvrtc.so", 2);
    if (!rtc) rtc = dlopen("libnvrtc.so.12", 2);
    if (!rtc) rtc = dlopen("/usr/local/cuda/lib64/libnvrtc.so", 2);
    nvcreate_t nv_create = (nvcreate_t) dlsym(rtc, "nvrtcCreateProgram");
    nvcompile_t nv_compile = (nvcompile_t) dlsym(rtc, "nvrtcCompileProgram");
    nvsize_t nv_ptx_size = (nvsize_t) dlsym(rtc, "nvrtcGetPTXSize");
    nvget_t nv_ptx = (nvget_t) dlsym(rtc, "nvrtcGetPTX");
    nvsize_t nv_log_size = (nvsize_t) dlsym(rtc, "nvrtcGetProgramLogSize");
    nvget_t nv_log = (nvget_t) dlsym(rtc, "nvrtcGetProgramLog");
    CHECK(cu_init(0), "init");
    int dev = 0; CHECK(cu_dev(&dev, 0), "dev");
    void* ctx; CHECK(cu_primary(&ctx, dev), "ctx"); CHECK(cu_set(ctx), "setctx");
    FILE* f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char* src = (char*) malloc(n + 1);
    if (fread(src, 1, n, f) != (size_t) n) return 1;
    fclose(f); src[n] = 0;
    void* prog = 0;
    if (nv_create(&prog, src, "w_sweep.cu", 0, 0, 0) != 0) return 1;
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
    void *fn_i, *fn_u, *fn_ref, *fn_b, *fn_sb, *fn_u3, *fn_u4;
    CHECK(cu_fn(&fn_i, mod, "x_split8i"), "spliti");
    CHECK(cu_fn(&fn_u, mod, "gemm_tma_u"), "u");
    CHECK(cu_fn(&fn_ref, mod, "gemm_ref"), "ref");
    CHECK(cu_fn(&fn_b, mod, "gemm_nvfp4_tma"), "base");
    CHECK(cu_fn(&fn_sb, mod, "x_split8"), "splitbase");
    if (cu_fn(&fn_u3, mod, "gemm_tma_u3") != 0) fn_u3 = 0;
    if (cu_fn(&fn_u4, mod, "gemm_tma_u4") != 0) fn_u4 = 0;

    const int rows = 64, cols = 512, nchunk = 2, npos = 8;
    const long long code_bytes = (long long) rows * (cols / 2);
    const long long scale_bytes = (long long) rows * (cols / 16);
    unsigned long long x = 0, xi = 0, xh = 0, xl = 0, codes = 0, scales = 0, y = 0, yr = 0, yb = 0, tm_dev = 0;
    CHECK(cu_alloc(&x, (unsigned long long) npos * cols * 4), "alloc x");
    CHECK(cu_alloc(&xi, (unsigned long long) nchunk * npos * 272 * 4), "alloc xi");
    CHECK(cu_alloc(&xh, (unsigned long long) nchunk * npos * 264 * 2), "alloc xh");
    CHECK(cu_alloc(&xl, (unsigned long long) nchunk * npos * 264 * 2), "alloc xl");
    CHECK(cu_alloc(&codes, code_bytes), "alloc codes");
    CHECK(cu_alloc(&scales, scale_bytes), "alloc scales");
    CHECK(cu_alloc(&y, (unsigned long long) npos * rows * 4), "alloc y");
    CHECK(cu_alloc(&yb, (unsigned long long) npos * rows * 4), "alloc yb");
    CHECK(cu_alloc(&yr, (unsigned long long) npos * rows * 4), "alloc yr");
    CHECK(cu_alloc(&tm_dev, 1024), "alloc tm");
    float* hx = (float*) malloc((size_t) npos * cols * 4);
    for (long long i = 0; i < (long long) npos * cols; i++)
        hx[i] = 2.0f * (((unsigned) (i * 2654435761u) & 0xffff) / 65535.0f) - 1.0f;
    CHECK(cu_memcpy((void*) x, hx, (unsigned long long) npos * cols * 4, 1), "copy x");
    unsigned char* hc = (unsigned char*) malloc(code_bytes);
    for (long long i = 0; i < code_bytes; i++) hc[i] = (unsigned char) ((i * 1103515245 + 12345) >> 16);
    CHECK(cu_memcpy((void*) codes, hc, code_bytes, 1), "copy codes");
    unsigned char* hs = (unsigned char*) malloc(scale_bytes);
    for (long long i = 0; i < scale_bytes; i++) hs[i] = (unsigned char) ((i * 786433 + 2971) >> 12);
    CHECK(cu_memcpy((void*) scales, hs, scale_bytes, 1), "copy scales");

    unsigned char tm[128]; memset(tm, 0, sizeof(tm));
    unsigned long long dims[2] = { (unsigned long long) (cols / 2), (unsigned long long) rows };
    unsigned long long strides[1] = { (unsigned long long) (cols / 2) };
    unsigned int box[2] = { 128, 64 };
    unsigned int estr[2] = { 1, 1 };
    int rc = cu_tm(tm, 0, 2, (void*) codes, dims, strides, box, estr, 0, 3, 2, 0);
    if (rc) { fprintf(stderr, "EncodeTiled -> %d\n", rc); return 1; }
    CHECK(cu_memcpy((void*) tm_dev, tm, 128, 1), "copy tm");

    int i_rows = rows, i_cols = cols, i_live = 8;
    float ts = 0.01f;
    unsigned long long xp[8], yp[8], ybp[8];
    for (int p = 0; p < 8; p++) {
        xp[p] = x + (unsigned long long) p * cols * 4;
        yp[p] = y + (unsigned long long) p * rows * 4;
        ybp[p] = yb + (unsigned long long) p * rows * 4;
    }
    unsigned long long xia = xi, xha = xh, xla = xl, ca = codes, sa = scales, ya = y, yra = yr, tma = tm_dev;
    void* asi[10] = { &xp[0], &xp[1], &xp[2], &xp[3], &xp[4], &xp[5], &xp[6], &xp[7], &xia, &i_cols };
    void* amu[16] = { &tma, &xia, &xia, &sa, &yp[0], &yp[1], &yp[2], &yp[3],
                      &yp[4], &yp[5], &yp[6], &yp[7], &i_rows, &i_cols, &ts, &i_live };
    void* asb[11] = { &xp[0], &xp[1], &xp[2], &xp[3], &xp[4], &xp[5], &xp[6], &xp[7], &xha, &xla, &i_cols };
    void* amb[16] = { &tma, &xha, &xla, &sa, &ybp[0], &ybp[1], &ybp[2], &ybp[3],
                      &ybp[4], &ybp[5], &ybp[6], &ybp[7], &i_rows, &i_cols, &ts, &i_live };
    void* ar[7] = { &ca, &sa, &x, &yra, &i_rows, &i_cols, &ts };
    CHECK(cu_launch(fn_sb, nchunk, 1, 1, 256, 1, 1, 0, 0, asb, 0), "splitbase");
    CHECK(cu_launch(fn_b, 1, 1, 1, 1024, 1, 1, 0, 0, amb, 0), "base");
    CHECK(cu_launch(fn_i, nchunk, 1, 1, 256, 1, 1, 0, 0, asi, 0), "spliti");
    if (argc > 2) {
        // sync between split and gemm (toggle: any 2nd arg enables)
        unsigned int* hi_buf = (unsigned int*) malloc((size_t) nchunk * 8 * 272 * 4);
        CHECK(cu_dtoh(hi_buf, (void*) xi, (unsigned long long) nchunk * 8 * 272 * 4), "down xi");
        long long nonzero = 0;
        for (long long i = 0; i < (long long) nchunk * 8 * 272; ++i)
            if (hi_buf[i] != 0) nonzero++;
        printf("xi nonzero u32 words=%lld of %lld\n",
               nonzero, (long long) nchunk * 8 * 272);
        free(hi_buf);
    }
    CHECK(cu_launch(fn_u, 1, 1, 1, 1024, 1, 1, 0, 0, amu, 0), "u");
    CHECK(cu_launch(fn_ref, (unsigned) ((rows + 47) / 48), npos, 1, 64, 1, 1, 0, 0, ar, 0), "ref");
    CHECK(cu_sync(), "sync");
    float* h1 = (float*) malloc((size_t) npos * rows * 4);
    float* h2 = (float*) malloc((size_t) npos * rows * 4);
    float* h3 = (float*) malloc((size_t) npos * rows * 4);
    CHECK(cu_dtoh(h3, (void*) yb, (unsigned long long) npos * rows * 4), "down yb");
    CHECK(cu_dtoh(h1, (void*) y, (unsigned long long) npos * rows * 4), "down y");
    CHECK(cu_dtoh(h2, (void*) yr, (unsigned long long) npos * rows * 4), "down yr");
    long long badb = 0;
    for (long long i = 0; i < (long long) npos * rows; ++i) {
        double df = h3[i] - h2[i];
        if (df < 0) df = -df;
        if (df > 1e-2) badb++;
    }
    printf("base bad=%lld of %d\n", badb, npos * rows);
    long long bad = 0;
    for (int p = 0; p < npos; ++p) {
        for (int r = 0; r < rows; ++r) {
            double df = h1[(long long) p * rows + r] - h2[(long long) p * rows + r];
            if (df < 0) df = -df;
            if (df > 1e-2) {
                if (bad < 24) printf("pos=%d row=%d got=%.6g want=%.6g\n", p, r, h1[(long long) p * rows + r], h2[(long long) p * rows + r]);
                bad++;
            }
        }
    }
    printf("u bad=%lld of %d\n", bad, npos * rows);
    if (fn_u3) {
        CHECK(cu_launch(fn_u3, 1, 1, 1, 1024, 1, 1, 0, 0, amu, 0), "u3");
        CHECK(cu_sync(), "sync3");
        CHECK(cu_dtoh(h1, (void*) y, (unsigned long long) npos * rows * 4), "down y3");
        long long b3 = 0;
        for (long long i = 0; i < (long long) npos * rows; ++i) {
            double df = h1[i] - h2[i];
            if (df < 0) df = -df;
            if (df > 1e-2) b3++;
        }
        printf("u3 bad=%lld of %d\n", b3, npos * rows);
    }
    if (fn_u4) {
        CHECK(cu_launch(fn_u4, 1, 1, 1, 1024, 1, 1, 0, 0, amu, 0), "u4");
        CHECK(cu_sync(), "sync4");
        CHECK(cu_dtoh(h1, (void*) y, (unsigned long long) npos * rows * 4), "down y4");
        long long b4 = 0;
        for (long long i = 0; i < (long long) npos * rows; ++i) {
            double df = h1[i] - h2[i];
            if (df < 0) df = -df;
            if (df > 1e-2) b4++;
        }
        printf("u4 bad=%lld of %d\n", b4, npos * rows);
    }
    return 0;
}
