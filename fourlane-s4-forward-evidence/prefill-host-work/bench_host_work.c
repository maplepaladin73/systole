// The prefill chunk's host-side arithmetic slice, measured on the CPU.
//
// forward_prefill (glimmer_resident.blood:2949) does three kinds of host work around the card:
//   1. row_nvfp4 x 8 -- the embedding gather: read two bytes-per-column codes and the untiled
//      scale plane, dequantise EMBED=6656 floats (8 rows a chunk).
//   2. loop_entry x 8 -- the workspace entry (glimmer_loop.blood:218): loop_rms, two loop_grms,
//      a [32, 2*6656] matvec then a [6656, 32] matvec, two loop_gate (tanh over 6656), the mix.
//   3. loop_mixer x 8, four times (before core steps 1, 5, 9, 13) -- loop_mixer (glimmer_loop.blood:285):
//      loop_grms on mprev, a [32, 6656] matvec then a [6656, 32] matvec, two loop_gate, the mix.
//
// None of this can ever be removed by a captured graph: a graph records device launches, and
// these run on the host between them. The probe prices the slice on the CPU that runs the Blood
// binary, single-threaded, with the same f32 arithmetic and the same shapes the engine calls.
//
// Build: gcc -O2 -o bench_host_work bench_host_work.c -lm
// Run:   ./bench_host_work
//
// The f32 loops are transcription of the engine's own (row_nvfp4's pack.dequant, loop_rms,
// loop_grms, loop_gate, loop_matvec_host, loop_entry, loop_mixer); this is a timing probe, not a
// second implementation -- no result here is asserted against the card.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EMBED 6656u
#define FFN 19968u
#define GROUP 16u
#define ENTRY_RANK 32u
#define N_TARGET 7u
#define CORE_LEN 16u
#define LOOP_EPS 1.0e-6f
#define AMP 1.0f

// e2m1 nibble table and ue4m3 byte table, as pack_nvfp4.blood's e2m1/ue4m3.
static const float E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float ue4m3(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 15;
    int man = b & 7;
    float v;
    if (exp == 0) {
        v = (float)man / 8.0f * (1.0f / 64.0f);
    } else if (exp == 15) {
        v = 448.0f;
    } else {
        v = (1.0f + (float)man / 8.0f) * (float)(1 << (exp - 7));
    }
    return sign ? -v : v;
}

// pack.dequant for one row: codes of k/2 bytes, untiled scales of k/GROUP, k floats out.
static void dequant_row(const uint8_t *codes, const uint8_t *scales, uint32_t k, float ts,
                        float *out) {
    for (uint32_t col = 0; col < k; col++) {
        uint8_t byte = codes[col / 2u];
        uint8_t nib = (col % 2u == 0u) ? (byte & 0x0Fu) : (byte >> 4u);
        out[col] = E2M1[nib] * (ue4m3(scales[col / GROUP]) * ts);
    }
}

// loop_rms: sqrt(mean(x^2) + eps)
static float loop_rms(const float *v, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; i++) s += v[i] * v[i];
    return sqrtf(s / (float)n + LOOP_EPS);
}

// loop_grms: x * w / rms(x)
static void loop_grms(const float *x, const float *w, uint32_t n, float *out) {
    float inv = 1.0f / loop_rms(x, n);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * w[i] * inv;
}

// loop_gate: tanh(amp * (base + pass + rem))
static void loop_gate(const float *base, const float *pass, const float *rem, uint32_t n,
                      float *out) {
    for (uint32_t i = 0; i < n; i++) out[i] = tanhf(AMP * (base[i] + pass[i] + rem[i]));
}

// loop_matvec_host: y = W x, row-major rows x k, row-ordered f32 accumulation
static void loop_matvec_host(const float *w, uint32_t rows, uint32_t k, const float *x,
                             float *y) {
    for (uint32_t r = 0; r < rows; r++) {
        float acc = 0.0f;
        const float *row = w + (size_t)r * k;
        for (uint32_t c = 0; c < k; c++) acc += row[c] * x[c];
        y[r] = acc;
    }
}

// loop_entry for one position: anchor, mprev, and the entry's weights.
typedef struct {
    float *norm_s, *norm_a;   // EMBED
    float *entry_a;           // ENTRY_RANK x 2*EMBED
    float *entry_b;           // EMBED x ENTRY_RANK
    float *gs_base, *gs_pass, *gs_rem;
    float *gm_base, *gm_pass, *gm_rem;
} EntryW;

static void loop_entry(const float *anchor, const float *mprev, const EntryW *w, float *out) {
    uint32_t h = EMBED;
    float *ns = malloc(h * sizeof(float));
    float *na = malloc(h * sizeof(float));
    float *both = malloc(2 * h * sizeof(float));
    float *mid = malloc(ENTRY_RANK * sizeof(float));
    float *delta = malloc(h * sizeof(float));
    float *gs = malloc(h * sizeof(float));
    float *gm = malloc(h * sizeof(float));

    float rms_a = loop_rms(anchor, h);
    loop_grms(mprev, w->norm_s, h, ns);
    loop_grms(anchor, w->norm_a, h, na);
    memcpy(both, ns, h * sizeof(float));
    memcpy(both + h, na, h * sizeof(float));
    loop_matvec_host(w->entry_a, ENTRY_RANK, 2 * h, both, mid);
    loop_matvec_host(w->entry_b, h, ENTRY_RANK, mid, delta);
    loop_gate(w->gs_base, w->gs_pass, w->gs_rem, h, gs);
    loop_gate(w->gm_base, w->gm_pass, w->gm_rem, h, gm);

    float s_scale = rms_a / loop_rms(ns, h);
    float d_scale = rms_a / loop_rms(delta, h);
    for (uint32_t i = 0; i < h; i++) {
        float s_hat = ns[i] * s_scale;
        float d = delta[i] * d_scale;
        out[i] = anchor[i] + gs[i] * (s_hat - anchor[i]) + gm[i] * d;
    }

    free(ns); free(na); free(both); free(mid); free(delta); free(gs); free(gm);
}

// loop_mixer for one position: r (the current residual), mprev, the mixer's weights.
typedef struct {
    float *norm;                         // EMBED
    float *mix_a;                        // ENTRY_RANK x EMBED
    float *mix_b;                        // EMBED x ENTRY_RANK
    float *gamma, *gamma_pass, *gamma_rem;
    float *dkappa, *dkappa_pass, *dkappa_rem;
} MixW;

static void loop_mixer(const float *r, const float *mprev, const MixW *w, float *out) {
    uint32_t h = EMBED;
    float *u = malloc(h * sizeof(float));
    float *mid = malloc(ENTRY_RANK * sizeof(float));
    float *delta = malloc(h * sizeof(float));
    float *g = malloc(h * sizeof(float));
    float *dk = malloc(h * sizeof(float));

    loop_grms(mprev, w->norm, h, u);
    loop_matvec_host(w->mix_a, ENTRY_RANK, h, u, mid);
    loop_matvec_host(w->mix_b, h, ENTRY_RANK, mid, delta);
    loop_gate(w->gamma, w->gamma_pass, w->gamma_rem, h, g);
    loop_gate(w->dkappa, w->dkappa_pass, w->dkappa_rem, h, dk);

    float scale = loop_rms(r, h) / loop_rms(delta, h);
    for (uint32_t i = 0; i < h; i++) {
        float d = delta[i] * scale;
        out[i] = r[i] + dk[i] * r[i] + g[i] * d;
    }
    free(u); free(mid); free(delta); free(g); free(dk);
}

static float *alloc_fill(size_t n, unsigned seed) {
    float *p = malloc(n * sizeof(float));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = ((float)((seed >> 8) & 0xFFFF) / 65535.0f - 0.5f) * 0.5f;
    }
    return p;
}

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(void) {
    printf("prefill host-arithmetic slice, single-threaded f32, this CPU\n");

    // (1) row_nvfp4 x 8: one embedding row is EMBED/2 codes bytes + EMBED/GROUP untiled scales
    // bytes (the pack.dequant after untile, which is a byte permutation outside this loop).
    uint32_t k = EMBED;
    uint32_t groups = k / GROUP;
    uint8_t *codes = malloc(k / 2);
    uint8_t *scales = malloc(groups);
    for (uint32_t i = 0; i < k / 2; i++) codes[i] = (uint8_t)(i * 37u + 11u);
    for (uint32_t i = 0; i < groups; i++) scales[i] = (uint8_t)(0x38u + (i % 7u));
    float *rowout = malloc(k * sizeof(float));
    float ts = 0.01f;

    int reps = 200;
    double t0 = now_ns();
    for (int r = 0; r < reps; r++) {
        for (int j = 0; j < 8; j++) dequant_row(codes, scales, k, ts, rowout);
    }
    double t_row = (now_ns() - t0) / reps;           // ns for 8 rows
    printf("  row_nvfp4 x 8 (embedding dequant, %u floats each): %.1f us a chunk\n",
           k, t_row / 1000.0);

    // (2) loop_entry x 8
    EntryW ew;
    ew.norm_s = alloc_fill(EMBED, 1); ew.norm_a = alloc_fill(EMBED, 2);
    ew.entry_a = alloc_fill((size_t)ENTRY_RANK * 2 * EMBED, 3);
    ew.entry_b = alloc_fill((size_t)EMBED * ENTRY_RANK, 4);
    ew.gs_base = alloc_fill(EMBED, 5); ew.gs_pass = alloc_fill(EMBED, 6);
    ew.gs_rem = alloc_fill(EMBED, 7);
    ew.gm_base = alloc_fill(EMBED, 8); ew.gm_pass = alloc_fill(EMBED, 9);
    ew.gm_rem = alloc_fill(EMBED, 10);
    float *anchor = alloc_fill(EMBED, 11), *mprev = alloc_fill(EMBED, 12);
    float *out = malloc(EMBED * sizeof(float));

    // warm-up (cache, branch predictors)
    for (int j = 0; j < 8; j++) loop_entry(anchor, mprev, &ew, out);
    int reps_e = 100;
    t0 = now_ns();
    for (int r = 0; r < reps_e; r++) {
        for (int j = 0; j < 8; j++) loop_entry(anchor, mprev, &ew, out);
    }
    double t_entry = (now_ns() - t0) / reps_e;
    printf("  loop_entry x 8 (entry matvec pair + gates): %.1f us a chunk\n", t_entry / 1000.0);

    // (3) loop_mixer x 8 x 4 mixers
    MixW mw;
    mw.norm = alloc_fill(EMBED, 13);
    mw.mix_a = alloc_fill((size_t)ENTRY_RANK * EMBED, 14);
    mw.mix_b = alloc_fill((size_t)EMBED * ENTRY_RANK, 15);
    mw.gamma = alloc_fill(EMBED, 16); mw.gamma_pass = alloc_fill(EMBED, 17);
    mw.gamma_rem = alloc_fill(EMBED, 18);
    mw.dkappa = alloc_fill(EMBED, 19); mw.dkappa_pass = alloc_fill(EMBED, 20);
    mw.dkappa_rem = alloc_fill(EMBED, 21);
    float *cur = alloc_fill(EMBED, 22);

    for (int j = 0; j < 8; j++) loop_mixer(cur, mprev, &mw, out);
    int reps_m = 100;
    t0 = now_ns();
    for (int r = 0; r < reps_m; r++) {
        for (int m = 0; m < 4; m++) {
            for (int j = 0; j < 8; j++) loop_mixer(cur, mprev, &mw, out);
        }
    }
    double t_mixer = (now_ns() - t0) / reps_m;
    printf("  loop_mixer x 8 x 4 (four mixers, four matvec pairs each): %.1f us a chunk\n",
           t_mixer / 1000.0);

    double total_us = (t_row + t_entry + t_mixer) / 1000.0;
    printf("  total host arithmetic a chunk: %.1f us = %.3f ms\n", total_us, total_us / 1000.0);
    printf("  against a measured prefill chunk at 262144 of 85.2 ms (8 positions, four lanes,\n");
    printf("  fourlane-s4-forward-evidence/prefill-262k-phases-current.log): %.2f%% of the chunk;\n",
           total_us / 1000.0 / 85.2 * 100.0);
    printf("  against a batched chunk of 166.3 ms at 262144 (same log): %.2f%% of the chunk\n",
           total_us / 1000.0 / 166.3 * 100.0);

    // Also: the matvec pair inside loop_entry is the dominant part; split it for the record.
    float *mid = malloc(ENTRY_RANK * sizeof(float));
    float *delta = malloc(EMBED * sizeof(float));
    float *both = alloc_fill(2 * EMBED, 23);
    int reps_mv = 1000;
    t0 = now_ns();
    for (int r = 0; r < reps_mv; r++) loop_matvec_host(ew.entry_a, ENTRY_RANK, 2 * EMBED, both, mid);
    double t_a = (now_ns() - t0) / reps_mv;
    t0 = now_ns();
    for (int r = 0; r < reps_mv; r++) loop_matvec_host(ew.entry_b, EMBED, ENTRY_RANK, mid, delta);
    double t_b = (now_ns() - t0) / reps_mv;
    printf("  inside loop_entry: entry_a %.1f us, entry_b %.1f us (one position)\n",
           t_a / 1000.0, t_b / 1000.0);
    printf("  entry_b compute: %u rows x %u k x 4 flops = %.0f flops at one position\n",
           EMBED, ENTRY_RANK, (double)EMBED * ENTRY_RANK * 4.0);

    return 0;
}
