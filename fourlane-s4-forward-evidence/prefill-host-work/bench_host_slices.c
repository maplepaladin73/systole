// Host-only slices of loop_entry / loop_mixer, as called from forward_prefill.
// In the prefill chunk lctx.card=true, so the two matvecs go to cuBLAS via loop_matvec_card
// (upload_at -> gemm_at -> download_at: each a sync), while EVERYTHING ELSE stays on the host:
// loop_rms, loop_grms, the [ns;na] concat, loop_gate (2 x 6656 tanh per gate), the final combine.
// Those are the seconds a captured graph can never remove, because they never reach the card.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define EMBED 6656u
#define ENTRY_RANK 32u
#define AMP 1.0f
#define LOOP_EPS 1.0e-6f

static float *fill(size_t n, unsigned seed) {
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) { seed = seed * 1664525u + 1013904223u; p[i] = ((float)((seed >> 8) & 0xFFFF) / 65535.0f - 0.5f) * 0.5f; }
    return p;
}
static double now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec; }
static float loop_rms(const float *v, uint32_t n) { float s = 0; for (uint32_t i = 0; i < n; i++) s += v[i]*v[i]; return sqrtf(s/(float)n + LOOP_EPS); }
static void grms(const float *x, const float *w, uint32_t n, float *o) { float inv = 1.0f/loop_rms(x,n); for (uint32_t i=0;i<n;i++) o[i]=x[i]*w[i]*inv; }
static void gate(const float *b, const float *p, const float *r, uint32_t n, float *o) { for (uint32_t i=0;i<n;i++) o[i]=tanhf(AMP*(b[i]+p[i]+r[i])); }

int main(void) {
    uint32_t h = EMBED;
    float *a = fill(h, 1), *m = fill(h, 2), *ns = fill(h, 3), *na = fill(h, 4);
    float *norm_s = fill(h, 5), *norm_a = fill(h, 6);
    float *gb = fill(h,7), *gp = fill(h,8), *gr = fill(h,9), *gb2 = fill(h,10), *gp2 = fill(h,11), *gr2 = fill(h,12);
    float *out = fill(h, 13);
    int reps = 1000;

    // one entry's host part: rms, 2 grms, 2 gates, combine  (matvecs excluded: those are card)
    double t0 = now_ns();
    for (int k = 0; k < reps; k++) {
        float rms_a = loop_rms(a, h);
        grms(m, norm_s, h, ns);
        grms(a, norm_a, h, na);
        gate(gb, gp, gr, h, out);
        gate(gb2, gp2, gr2, h, out);
        float ss = rms_a / loop_rms(ns, h);
        float ds = rms_a / loop_rms(m, h);
        for (uint32_t i = 0; i < h; i++) { float sh = ns[i]*ss, d = na[i]*ds; out[i] = a[i] + gb[i]*(sh-a[i]) + gb2[i]*d; }
    }
    double t_entry_host = (now_ns() - t0) / reps;
    printf("loop_entry host part (rms+2 grms+2 gates(6656 tanh each)+combine): %.1f us\n", t_entry_host/1000.0);

    // one mixer's host part: 1 grms, 2 gates, combine
    t0 = now_ns();
    for (int k = 0; k < reps; k++) {
        grms(m, norm_s, h, ns);
        gate(gb, gp, gr, h, out);
        gate(gb2, gp2, gr2, h, out);
        float sr = loop_rms(a, h);
        float sd = loop_rms(m, h);
        float scale = sr / sd;
        for (uint32_t i = 0; i < h; i++) { float d = na[i]*scale; out[i] = a[i] + gb2[i]*a[i] + gb[i]*d; }
    }
    double t_mixer_host = (now_ns() - t0) / reps;
    printf("loop_mixer host part (grms+2 gates+combine): %.1f us\n", t_mixer_host/1000.0);

    // one gate alone: 6656 tanh
    t0 = now_ns();
    for (int k = 0; k < reps; k++) gate(gb, gp, gr, h, out);
    double t_gate = (now_ns() - t0) / reps;
    printf("loop_gate (6656 tanh): %.1f us\n", t_gate/1000.0);

    // per chunk: 8 entries + 4 mixers x 8 positions
    double entry_all = 8.0 * t_entry_host / 1000.0;
    double mixer_all = 32.0 * t_mixer_host / 1000.0;
    printf("\nper prefill chunk (8 positions, 4 mixers):\n");
    printf("  entry host part  x8 : %.1f us\n", entry_all);
    printf("  mixer host part x32 : %.1f us\n", mixer_all);
    printf("  total host-only part: %.1f us = %.3f ms\n", entry_all+mixer_all, (entry_all+mixer_all)/1000.0);
    printf("  plus the card path's round trips: 8 entries x 2 matvecs + 32 mixers x 2 matvecs\n");
    printf("    = 80 cuBLAS GEMV calls each preceded by upload_at + followed by download_at (2 syncs each)\n");
    return 0;
}
