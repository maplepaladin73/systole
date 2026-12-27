// bench_graph: 3000 trivial kernel launches, eager vs captured-graph replay,
// through the same dlsym driver-API path the engine's shim uses. Answers two
// questions before any graph work starts: does stream capture work on this
// rig, and what is the launch overhead the engine's ~3000-launches-a-step
// decode loop is paying.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int *, int);
typedef int (*cuctx_t)(void **, int);
typedef int (*cumod_t)(void **, const void *);
typedef int (*cufn_t)(void **, void *, const char *);
typedef int (*culaunch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*cualloc_t)(unsigned long long *, unsigned long long);
typedef int (*custreamcreate_t)(void **, unsigned, unsigned);
typedef int (*cubegincapture_t)(void *, unsigned);
typedef int (*cuendcapture_t)(void *, void **);
typedef int (*cuinstantiate_t)(void **, void *, unsigned long long);
typedef int (*cugraphlaunch_t)(void *, void *);
typedef int (*custreamsync_t)(void *);
typedef int (*cueventcreate_t)(void **, int);
typedef int (*cueventrecord_t)(void *, void *);
typedef int (*cueventsync_t)(void *);
typedef int (*cueventelapsed_t)(float *, void *, void *);
int main(int argc, char ** argv) {
    const int N = 3000;
    void * drv = dlopen("libcuda.so.1", 2);
    if (!drv) drv = dlopen("libcuda.so", 2);
    cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
    cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
    cuctx_t cu_primary = (cuctx_t) dlsym(drv, "cuDevicePrimaryCtxRetain");
    typedef int (*cuset_t)(void *);
    cuset_t cu_set = (cuset_t) dlsym(drv, "cuCtxSetCurrent");
    cumod_t cu_load = (cumod_t) dlsym(drv, "cuModuleLoadData");
    cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
    culaunch_t cu_launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
    cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
    custreamcreate_t cu_mkstream = (custreamcreate_t) (dlsym(drv, "cuStreamCreate_v2") ? dlsym(drv, "cuStreamCreate_v2") : dlsym(drv, "cuStreamCreate"));
    cubegincapture_t cu_begin = (cubegincapture_t) dlsym(drv, "cuStreamBeginCapture");
    cuendcapture_t cu_end = (cuendcapture_t) dlsym(drv, "cuStreamEndCapture");
    cuinstantiate_t cu_inst = (cuinstantiate_t) (dlsym(drv, "cuGraphInstantiateWithFlags") ? dlsym(drv, "cuGraphInstantiateWithFlags") : dlsym(drv, "cuGraphInstantiate"));
    cugraphlaunch_t cu_glaunch = (cugraphlaunch_t) dlsym(drv, "cuGraphLaunch");
    custreamsync_t cu_ssync = (custreamsync_t) dlsym(drv, "cuStreamSynchronize");
    cueventcreate_t cu_ecreate = (cueventcreate_t) dlsym(drv, "cuEventCreate");
    cueventrecord_t cu_erecord = (cueventrecord_t) dlsym(drv, "cuEventRecord");
    cueventsync_t cu_esync = (cueventsync_t) dlsym(drv, "cuEventSynchronize");
    cueventelapsed_t cu_eelapsed = (cueventelapsed_t) dlsym(drv, "cuEventElapsedTime");
    struct { const char * n; void * p; } syms[] = {
        {"cuStreamCreate", (void*) cu_mkstream}, {"cuStreamBeginCapture", (void*) cu_begin},
        {"cuStreamEndCapture", (void*) cu_end}, {"cuGraphInstantiateWithFlags", (void*) cu_inst},
        {"cuGraphLaunch", (void*) cu_glaunch}, {"cuStreamSynchronize", (void*) cu_ssync},
        {"cuEventCreate", (void*) cu_ecreate}, {"cuEventRecord", (void*) cu_erecord},
        {"cuEventSynchronize", (void*) cu_esync}, {"cuEventElapsedTime", (void*) cu_eelapsed},
        {"cuLaunchKernel", (void*) cu_launch}, {"cuMemAlloc_v2", (void*) cu_alloc},
    };
    for (int i = 0; i < 12; i++) if (syms[i].p == 0) { fprintf(stderr, "missing %s\n", syms[i].n); return 2; }
    if (cu_init(0)) return 1;
    int dev = 0; if (cu_dev(&dev, 0)) return 1;
    fprintf(stderr, "init ok\n");
    void * ctx; if (cu_primary(&ctx, dev)) return 1;
    if (cu_set(ctx)) return 1;
    FILE * f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char * ptx = (char *) malloc(n + 1);
    if (fread(ptx, 1, n, f) != (size_t) n) return 1;
    fclose(f); ptx[n] = 0;
    void * mod; if (cu_load(&mod, ptx)) { fprintf(stderr, "load failed\n"); return 1; }
    void * fn; if (cu_fn(&fn, mod, "tick")) { fprintf(stderr, "no tick\n"); return 1; }
    unsigned long long ctr = 0;
    if (cu_alloc(&ctr, 4096)) return 1;
    void * stream = 0;
    if (cu_mkstream(&stream, 0, 0)) { fprintf(stderr, "stream create failed\n"); return 1; }
    fprintf(stderr, "stream ok\n");
    void * e0 = 0, * e1 = 0;
    cu_ecreate(&e0, 0); cu_ecreate(&e1, 0);
    unsigned long long ca = ctr;
    void * args[] = { &ca };

    // warm-up
    for (int i = 0; i < 100; i++) cu_launch(fn, 1, 1, 1, 32, 1, 1, 0, stream, args, 0);
    cu_ssync(stream);

    // eager
    fprintf(stderr, "eager start\n");
    cu_erecord(e0, stream);
    for (int i = 0; i < N; i++) {
        if (cu_launch(fn, 1, 1, 1, 32, 1, 1, 0, stream, args, 0)) { fprintf(stderr, "eager launch fail\n"); return 1; }
    }
    cu_erecord(e1, stream);
    cu_esync(e1);
    float eager_ms = 0; cu_eelapsed(&eager_ms, e0, e1);

    // capture
    fprintf(stderr, "capture start\n");
    if (cu_begin(stream, 0)) { fprintf(stderr, "begin capture failed\n"); return 1; }
    for (int i = 0; i < N; i++) {
        if (cu_launch(fn, 1, 1, 1, 32, 1, 1, 0, stream, args, 0)) { fprintf(stderr, "capture launch fail\n"); return 1; }
    }
    fprintf(stderr, "ending\n");
    void * graph = 0;
    if (cu_end(stream, &graph)) { fprintf(stderr, "end capture failed\n"); return 1; }
    fprintf(stderr, "graph ok\n");
    void * exec = 0;
    if (cu_inst(&exec, graph, 0)) { fprintf(stderr, "instantiate failed\n"); return 1; }
    fprintf(stderr, "exec ok\n");

    // replay
    cu_erecord(e0, stream);
    if (cu_glaunch(exec, stream)) { fprintf(stderr, "graph launch failed\n"); return 1; }
    cu_erecord(e1, stream);
    cu_esync(e1);
    float graph_ms = 0; cu_eelapsed(&graph_ms, e0, e1);

    // replay again (steady)
    cu_erecord(e0, stream);
    cu_glaunch(exec, stream);
    cu_erecord(e1, stream);
    cu_esync(e1);
    float graph2_ms = 0; cu_eelapsed(&graph2_ms, e0, e1);

    printf("CAPTURE PROBE PASS: %d trivial launches, eager %.3f ms, graph replay %.3f ms, replay again %.3f ms\n",
           N, eager_ms, graph_ms, graph2_ms);
    printf("  launch overhead: eager %.2f us a launch, graph %.2f us a launch, saved %.1f ms a %d-launch step\n",
           eager_ms * 1000.0f / N, graph2_ms * 1000.0f / N, eager_ms - graph2_ms, N);
    return 0;
}
