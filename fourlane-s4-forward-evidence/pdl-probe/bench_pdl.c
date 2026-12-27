// bench_pdl.c: pair-timing for programmatic dependent launch on the weight
// path. Compiles pdl_pair.cu with NVRTC (the engine's own path), loads the
// PTX with the driver, and times (prev, wg) pairs serially vs with the
// PROGRAMMATIC_STREAM_SERIALIZATION launch attribute on wg, with a bitwise
// correctness check of the wg sums between the two modes.
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x, what) { int _r = (x); if (_r) { fprintf(stderr, what " -> %d\n", _r); return 1; } }
typedef int (*cuinit_t)(unsigned);
typedef int (*cudev_t)(int*, int);
typedef int (*cuctx_t)(void**, int);
typedef int (*cuset_t)(void*);
typedef int (*cumod_t)(void**, const void*);
typedef int (*cufn_t)(void**, void*, const char*);
typedef int (*culaunch_t)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
typedef int (*culaunchex_t)(const CUlaunchConfig*, void*, void**, void**);
typedef int (*cualloc_t)(unsigned long long*, unsigned long long);
typedef int (*cumemcpy_t)(void*, void*, unsigned long long, int);
typedef int (*cumemcpyd_t)(void*, void*, unsigned long long);
typedef int (*cueventcreate_t)(void**, int);
typedef int (*cueventrecord_t)(void*, void*);
typedef int (*cueventsync_t)(void*);
typedef int (*cueventelapsed_t)(float*, void*, void*);
typedef int (*nvcreate_t)(void**, const char*, const char*, int, const char**, const char**);
typedef int (*nvcompile_t)(void*, int, const char**);
typedef int (*nvsize_t)(void*, unsigned long long*);
typedef int (*nvget_t)(void*, char*);

static void* drv;
static culaunchex_t cu_launchex;

static void launch_plain(void* fn, unsigned gx, unsigned bx, void** args) {
  culaunch_t launch = (culaunch_t) dlsym(drv, "cuLaunchKernel");
  if (launch(fn, gx, 1, 1, bx, 1, 1, 0, 0, args, 0) != 0) {
    fprintf(stderr, "plain launch failed\n"); exit(1);
  }
}

static void launch_pdl(void* fn, unsigned gx, unsigned bx, void** args) {
  CUlaunchAttribute attr;
  memset(&attr, 0, sizeof(attr));
  attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  attr.value.programmaticStreamSerializationAllowed = 1;
  CUlaunchConfig cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.gridDimX = gx; cfg.gridDimY = 1; cfg.gridDimZ = 1;
  cfg.blockDimX = bx; cfg.blockDimY = 1; cfg.blockDimZ = 1;
  cfg.sharedMemBytes = 0; cfg.hStream = 0;
  cfg.attrs = &attr; cfg.numAttrs = 1;
  if (cu_launchex(&cfg, fn, args, 0) != 0) {
    fprintf(stderr, "pdl launch failed\n"); exit(1);
  }
}

int main(int argc, char** argv) {
  drv = dlopen("libcuda.so.1", 2);
  if (!drv) drv = dlopen("libcuda.so", 2);
  cu_launchex = (culaunchex_t) dlsym(drv, "cuLaunchKernelEx");
  if (!cu_launchex) { fprintf(stderr, "no cuLaunchKernelEx\n"); return 1; }
  cuinit_t cu_init = (cuinit_t) dlsym(drv, "cuInit");
  cudev_t cu_dev = (cudev_t) dlsym(drv, "cuDeviceGet");
  cuctx_t cu_primary = (cuctx_t) dlsym(drv, "cuDevicePrimaryCtxRetain");
  cuset_t cu_set = (cuset_t) dlsym(drv, "cuCtxSetCurrent");
  cumod_t cu_load = (cumod_t) dlsym(drv, "cuModuleLoadData");
  cufn_t cu_fn = (cufn_t) dlsym(drv, "cuModuleGetFunction");
  cualloc_t cu_alloc = (cualloc_t) dlsym(drv, "cuMemAlloc_v2");
  cumemcpy_t cu_memcpy = (cumemcpy_t) dlsym(drv, "cuMemcpyHtoD_v2");
  cumemcpyd_t cu_dtoh = (cumemcpyd_t) dlsym(drv, "cuMemcpyDtoH_v2");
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
  if (nv_create(&prog, src, "pdl_pair.cu", 0, 0, 0) != 0) { fprintf(stderr, "create\n"); return 1; }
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
  void *fn_prev, *fn_wg;
  CHECK(cu_fn(&fn_prev, mod, "prev_kernel"), "prev");
  CHECK(cu_fn(&fn_wg, mod, "wg_kernel"), "wg");

  const long long wbytes = 207 * 1024 * 1024;
  const int nfloats = 16 * 1024 * 1024;
  const int grid = 340, block = 1024;
  const int prev_grid = 8;
  unsigned long long w = 0, in = 0, out = 0, dep = 0, sums = 0;
  CHECK(cu_alloc(&w, wbytes), "alloc w");
  CHECK(cu_alloc(&in, (unsigned long long) nfloats * 4), "alloc in");
  CHECK(cu_alloc(&out, (unsigned long long) nfloats * 4), "alloc out");
  CHECK(cu_alloc(&dep, 8192 * 4), "alloc dep");
  CHECK(cu_alloc(&sums, 1024 * 4), "alloc sums");
  float* hin = (float*) malloc((size_t) nfloats * 4);
  for (int i = 0; i < nfloats; ++i) hin[i] = 2.0f * (((unsigned) (i * 2654435761u) & 0xffff) / 65535.0f) - 1.0f;
  CHECK(cu_memcpy((void*) in, hin, (unsigned long long) nfloats * 4, 1), "copy in");
  float* hdep = (float*) malloc(8192 * 4);
  for (int i = 0; i < 8192; ++i) hdep[i] = 0.25f * i;
  CHECK(cu_memcpy((void*) dep, hdep, 8192 * 4, 1), "copy dep");

  void *ev0, *ev1;
  CHECK(cu_ecreate(&ev0, 0), "ev"); CHECK(cu_ecreate(&ev1, 0), "ev");

  int i_n = nfloats, i_mode = 0, i_rep = 0, i_pdl = 0;
  long long ll_wb = wbytes;
  long long ll_pre = 0;
  unsigned long long a_w = w, a_in = in, a_out = out, a_dep = dep, a_sums = sums;
  void* prev_args[5] = { &a_out, &a_in, &i_n, &i_rep, &i_mode };
  void* wg_args[6] = { &a_w, &a_dep, &a_sums, &ll_wb, &ll_pre, &i_pdl };

  const int pairs = 20;
  CHECK(cu_erecord(ev0, 0), "rec");
  for (int i = 0; i < pairs; ++i) launch_plain(fn_wg, grid, block, wg_args);
  CHECK(cu_erecord(ev1, 0), "rec"); CHECK(cu_esync(ev1), "sync");
  float wg_solo; CHECK(cu_eelapsed(&wg_solo, ev0, ev1), "el");
  wg_solo /= pairs;

  float* s0 = (float*) malloc(1024 * 4);
  float* s1 = (float*) malloc(1024 * 4);

  struct Row { int mode, rep; };
  struct Row rows[] = {
    {1, 2500}, {1, 6000}, {1, 12500}, {1, 25000},
  };
  const long long pres[] = { 0, wbytes };
  printf("%-18s %10s %10s %10s %10s %10s %8s\n", "prev", "prev_solo",
         "ser", "pdl_pre0", "gain0", "pdl_full", "correct");
  for (unsigned r = 0; r < sizeof(rows) / sizeof(rows[0]); ++r) {
    i_mode = rows[r].mode; i_rep = rows[r].rep;
    CHECK(cu_erecord(ev0, 0), "rec");
    for (int i = 0; i < pairs; ++i) launch_plain(fn_prev, prev_grid, block, prev_args);
    CHECK(cu_erecord(ev1, 0), "rec"); CHECK(cu_esync(ev1), "sync");
    float prev_solo; CHECK(cu_eelapsed(&prev_solo, ev0, ev1), "el");
    prev_solo /= pairs;

    // serial baseline (pre irrelevant, pdl off)
    i_pdl = 0;
    CHECK(cu_erecord(ev0, 0), "rec");
    for (int i = 0; i < pairs; ++i) {
      launch_plain(fn_prev, prev_grid, block, prev_args);
      launch_plain(fn_wg, grid, block, wg_args);
    }
    CHECK(cu_erecord(ev1, 0), "rec"); CHECK(cu_esync(ev1), "sync");
    float pair_ser; CHECK(cu_eelapsed(&pair_ser, ev0, ev1), "el");
    pair_ser /= pairs;
    CHECK(cu_dtoh(s0, (void*) sums, 1024 * 4), "dtoh");

    // pdl, both pre settings
    float pair_pdl[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
      ll_pre = pres[p];
      i_pdl = 1;
      CHECK(cu_erecord(ev0, 0), "rec");
      for (int i = 0; i < pairs; ++i) {
        launch_plain(fn_prev, prev_grid, block, prev_args);
        launch_pdl(fn_wg, grid, block, wg_args);
      }
      CHECK(cu_erecord(ev1, 0), "rec"); CHECK(cu_esync(ev1), "sync");
      CHECK(cu_eelapsed(&pair_pdl[p], ev0, ev1), "el");
      pair_pdl[p] /= pairs;
      CHECK(cu_dtoh(s1, (void*) sums, 1024 * 4), "dtoh");
      if (p == 1 && memcmp(s0, s1, 1024 * 4) != 0) {
        fprintf(stderr, "correctness: sums differ between serial and pdl\n");
        return 1;
      }
    }
    i_pdl = 0; ll_pre = 0;

    const char* name = rows[r].mode == 0 ? "memory" : "spin";
    printf("%-8s rep=%-8d %10.1f %10.1f %10.1f %10.1f %10.1f %8s\n",
           name, rows[r].rep, prev_solo * 1e3, pair_ser * 1e3,
           pair_pdl[0] * 1e3, (pair_ser - pair_pdl[0]) * 1e3,
           pair_pdl[1] * 1e3, "yes");
  }
  printf("wg solo: %.1f us (%.0f GB/s of %.1f MB)\n", wg_solo * 1e3,
         (double) wbytes / (wg_solo / 1e3) / 1e9, wbytes / 1048576.0);
  return 0;
}
