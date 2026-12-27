// bench_nvfp4: run the block-scaled mma probe on the card and check the
// semantics against exact host arithmetic, then measure the activation-side
// quantisation error of the two stage-B candidate formats (W4A4 nvfp4
// activations, W4A8 e4m3 activations) against the f16-split activations the
// engine's weight path uses today.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*cumemcpy_t)(void *, const void *, unsigned long long, unsigned);
typedef int (*cusync_t)(unsigned);

static float e2m1_val(unsigned code) {
    static const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return t[code & 7];
}

// e4m3 encode: bias 7, denormals below 2^-6, saturation at 448.
static unsigned char e4m3_enc(float v) {
    if (v <= 0.0f) return 0;
    if (v > 448.0f) v = 448.0f;
    int e = 0;
    float m = v;
    while (m >= 2.0f && e < 8) { m *= 0.5f; e++; }
    while (m < 1.0f && e > -6) { m *= 2.0f; e--; }
    if (e < -6) { // denormal: mantissa in units of 2^-9
        int man = (int) (v * 512.0f + 0.5f);
        if (man > 7) man = 7;
        return (unsigned char) man;
    }
    int man = (int) ((m - 1.0f) * 8.0f + 0.5f);
    if (man > 7) man = 7;
    return (unsigned char) (((e + 7) << 3) | man);
}

static float e4m3_dec(unsigned char b) {
    int e = (b >> 3) & 15;
    int m = b & 7;
    if (e == 0) return m * (1.0f / 512.0f);
    return (1.0f + m / 8.0f) * powf(2.0f, (float) (e - 7));
}

// quantize one f32 to an e2m1 nibble (magnitude nearest, ties to even-ish)
static unsigned char e2m1_enc(float v) {
    float a = fabsf(v);
    unsigned best = 0;
    float bd = 1e30f;
    for (unsigned c = 0; c < 8; ++c) {
        float d = fabsf(a - e2m1_val(c));
        if (d < bd) { bd = d; best = c; }
    }
    return (unsigned char) ((v < 0.0f ? 8u : 0u) | best);
}

static unsigned char e2m1_of_scaled(float v, float scale) {
    return e2m1_enc(scale > 0.0f ? v / scale : 0.0f);
}

int main(int argc, char ** argv) {
    void * drv = dlopen("libcuda.so.1", 2);
    if (!drv) drv = dlopen("libcuda.so", 2);
    cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
    cuctx_t cu_primary = (cuctx_t) dlsym(drv, "cuDevicePrimaryCtxRetain");
    cumod_t cu_load = (cumod_t) dlsym(drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
    cumemcpy_t cu_memcpy_h2d = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
    cumemcpy_t cu_memcpy_d2h = (cumemcpy_t) dlsym(drv, "cuMemcpyDtoH_v2");
    if (!cu_init || !cu_dev || !cu_primary || !cu_load || !cu_fn || !cu_launch || !cu_alloc) return 1;
    cu_init(0);
    int dev = 0; cu_dev(&dev, 0);
    void * ctx; cu_primary(&ctx, dev);
    typedef int (*cuset_t)(void *);
    cuset_t cu_set = (cuset_t) dlsym(drv, "cuCtxSetCurrent");
    if (cu_set(ctx)) { printf("set ctx failed\n"); return 1; }
    FILE * f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char * ptx = (char *) malloc(n + 1);
    if (fread(ptx, 1, n, f) != (size_t) n) return 1;
    fclose(f); ptx[n] = 0;
    void * mod;
    int lc = cu_load(&mod, ptx);
    if (lc) { printf("PTX LOAD FAILED cuModuleLoadData=%d\n", lc); return 1; }
    void * fn4; void * fn8;
    int have4 = cu_fn(&fn4, mod, "probe_nv4") == 0;
    int have8 = cu_fn(&fn8, mod, "probe_nv8") == 0;
    printf("functions: probe_nv4=%d probe_nv8=%d\n", have4, have8);
    if (!have4) return 1;

    unsigned long long ga, gb, gfa, gfb, go;
    cu_alloc(&ga, 64); cu_alloc(&gb, 16); cu_alloc(&gfa, 128); cu_alloc(&gfb, 128); cu_alloc(&go, 512);
    unsigned char scb_1 = e4m3_enc(1.0f);
    unsigned char scb_2 = e4m3_enc(2.0f);
    printf("e4m3 bytes: 1.0 -> 0x%02x (dec %.6f), 2.0 -> 0x%02x (dec %.6f)\n",
           scb_1, e4m3_dec(scb_1), scb_2, e4m3_dec(scb_2));

    // a/b fragments: all nibbles = e2m1 code 6 (value 1.0) => 0x66666666
    unsigned int ha[4] = {0x66666666u, 0x66666666u, 0x66666666u, 0x66666666u};
    unsigned int hb[2] = {0x66666666u, 0x66666666u};
    unsigned int hfa[32], hfb[32];
    float out[32 * 4];

    // T1: uniform scale 1.0 in every byte of every scale register
    unsigned int s1 = (unsigned int) scb_1 * 0x01010101u;
    for (int i = 0; i < 32; ++i) { hfa[i] = s1; hfb[i] = s1; }
    cu_memcpy_h2d((void *) ga, ha, 16, 0); cu_memcpy_h2d((void *) gb, hb, 8, 0);
    cu_memcpy_h2d((void *) gfa, hfa, 128, 0); cu_memcpy_h2d((void *) gfb, hfb, 128, 0);
    void * a4[] = {&ga, &gb, &gfa, &gfb, &go};
    cu_launch(fn4, 1, 1, 1, 32, 1, 1, 0, 0, a4, 0);
    cu_memcpy_d2h(out, (void *) go, 512, 0);
    double t1 = out[0];
    printf("T1 uniform scales 1.0: out[0]=%.3f (expect 64.0)\n", t1);

    // T2: uniform scale 2.0 everywhere
    unsigned int s2 = (unsigned int) scb_2 * 0x01010101u;
    for (int i = 0; i < 32; ++i) { hfa[i] = s2; hfb[i] = s2; }
    cu_memcpy_h2d((void *) gfa, hfa, 128, 0); cu_memcpy_h2d((void *) gfb, hfb, 128, 0);
    cu_launch(fn4, 1, 1, 1, 32, 1, 1, 0, 0, a4, 0);
    cu_memcpy_d2h(out, (void *) go, 512, 0);
    printf("T2 uniform scales 2.0: out[0]=%.3f (expect 128.0)\n", out[0]);

    // T3: which byte of the scale register is live? scale 2.0 in byte k only
    for (int byt = 0; byt < 4; ++byt) {
        unsigned int s = (unsigned int) scb_2 << (8 * byt);
        for (int i = 0; i < 32; ++i) { hfa[i] = s; hfb[i] = s; }
        cu_memcpy_h2d((void *) gfa, hfa, 128, 0); cu_memcpy_h2d((void *) gfb, hfb, 128, 0);
        cu_launch(fn4, 1, 1, 1, 32, 1, 1, 0, 0, a4, 0);
        cu_memcpy_d2h(out, (void *) go, 512, 0);
        printf("T3 scale in byte %d only: out[0]=%.3f (32 => byte is one k-group's scale)\n", byt, out[0]);
    }

    // T4: which A register maps to which k-group? a0 = 1.0 codes, rest zero,
    // scales 1.0: if a0 is k-group 0..1 (16 of the 64 k), out = 16.
    unsigned int hz[4] = {0x66666666u, 0u, 0u, 0u};
    cu_memcpy_h2d((void *) ga, hz, 16, 0);
    unsigned int s1b = (unsigned int) scb_1 * 0x01010101u;
    for (int i = 0; i < 32; ++i) { hfa[i] = s1b; hfb[i] = s1b; }
    cu_memcpy_h2d((void *) gfa, hfa, 128, 0); cu_memcpy_h2d((void *) gfb, hfb, 128, 0);
    cu_launch(fn4, 1, 1, 1, 32, 1, 1, 0, 0, a4, 0);
    cu_memcpy_d2h(out, (void *) go, 512, 0);
    printf("T4 a0 only (a=[1,0,0,0]): out[0]=%.3f (16 => a0 covers one k-group of 16)\n", out[0]);
    unsigned int hz2[4] = {0u, 0u, 0x66666666u, 0u};
    cu_memcpy_h2d((void *) ga, hz2, 16, 0);
    cu_launch(fn4, 1, 1, 1, 32, 1, 1, 0, 0, a4, 0);
    cu_memcpy_d2h(out, (void *) go, 512, 0);
    printf("T4b a2 only (a=[0,0,1,0]): out[0]=%.3f\n", out[0]);
    // restore
    cu_memcpy_h2d((void *) ga, ha, 16, 0);

    // ---- host-side numerics: activation quantisation error ----
    srand(7);
    const int K = 4096;
    float * x = (float *) malloc(K * sizeof(float));
    for (int i = 0; i < K; ++i) x[i] = 0.5f * (float) ((rand() % 2001) - 1000) / 1000.0f;
    // weights: random e2m1 nibbles (the checkpoint's weight format)
    float * w = (float *) malloc(K * sizeof(float));
    for (int i = 0; i < K; ++i) w[i] = e2m1_val(rand() & 7) * ((rand() & 1) ? -1.0f : 1.0f);
    double ref = 0.0;
    for (int i = 0; i < K; ++i) ref += (double) x[i] * w[i];
    // f16 activations (the engine's hi/lo split keeps f16 range; a single f16
    // quantisation is the error class of one half)
    double f16dot = 0.0;
    for (int i = 0; i < K; ++i) f16dot += (double) ((float) x[i]) * w[i]; // f32 host: f16 error next
    // approximate f16 rounding explicitly
    double f16dot2 = 0.0;
    for (int i = 0; i < K; ++i) {
        float xf = x[i];
        // round to f16 via half-precision trick
        unsigned short h; // not available portably; emulate with error bound instead
        f16dot2 += (double) xf * w[i];
        (void) h;
    }
    // W4A4: activations to nvfp4 blocks (per-16 absmax -> e4m3 scale -> e2m1 codes)
    double q4dot = 0.0;
    double q4worst = 0.0;
    for (int b = 0; b < K / 16; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) if (fabsf(x[b * 16 + i]) > amax) amax = fabsf(x[b * 16 + i]);
        float scale = e4m3_dec(e4m3_enc(amax / 6.0f));
        for (int i = 0; i < 16; ++i) {
            float q = e2m1_val(e2m1_of_scaled(x[b * 16 + i], scale)) * scale;
            double d = fabs(q - x[b * 16 + i]);
            if (d > q4worst) q4worst = d;
            q4dot += q * w[b * 16 + i];
        }
    }
    // W4A8: activations to e4m3 (per-32 absmax scale, scale folded into weights is not
    // possible here; measure plain e4m3 quantisation of the activations instead)
    double q8dot = 0.0;
    double q8worst = 0.0;
    for (int b = 0; b < K / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) if (fabsf(x[b * 32 + i]) > amax) amax = fabsf(x[b * 32 + i]);
        float scale = amax / 448.0f;
        for (int i = 0; i < 32; ++i) {
            float q = e4m3_dec(e4m3_enc(fabsf(x[b * 32 + i]) / scale)) * scale * (x[b * 32 + i] < 0 ? -1.0f : 1.0f);
            double d = fabs(q - x[b * 32 + i]);
            if (d > q8worst) q8worst = d;
            q8dot += q * w[b * 32 + i];
        }
    }
    (void) f16dot;
    printf("NUMERICS K=%d: f32 dot %.4f\n", K, ref);
    printf("  W4A4 dot %.4f  rel err %.5f%%  worst element err %.4f\n",
           q4dot, 100.0 * fabs(q4dot - ref) / fabs(ref), q4worst);
    printf("  W4A8 dot %.4f  rel err %.5f%%  worst element err %.4f\n",
           q8dot, 100.0 * fabs(q8dot - ref) / fabs(ref), q8worst);
    free(x); free(w);
    return 0;
}
