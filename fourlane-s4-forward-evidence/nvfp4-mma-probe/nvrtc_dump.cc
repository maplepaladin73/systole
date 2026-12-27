// nvrtc_dump: compile a .cu to PTX through NVRTC via dlsym, the same path
// the engine's shim uses, with the arch as an argument so the probe can
// compare compute_120a against compute_120.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

typedef int (*nvcreate_t)(void **, const char *, const char *, size_t, const char **, size_t *);
typedef int (*nvcomp_t)(void *, int, const char **, void *);
typedef int (*nvsize_t_)(void *, size_t *);
typedef int (*nvget_t)(void *, char *);

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: nvrtc_dump <in.cu> <out.ptx> <arch>\n"); return 2; }
    void * rtc = dlopen("libnvrtc.so", 2);
    if (!rtc) rtc = dlopen("libnvrtc.so.12", 2);
    if (!rtc) { fprintf(stderr, "no libnvrtc\n"); return 1; }
    nvcreate_t nv_create = (nvcreate_t) dlsym(rtc, "nvrtcCreateProgram");
    nvcomp_t nv_compile = (nvcomp_t) dlsym(rtc, "nvrtcCompileProgram");
    nvsize_t_ nv_ptx_size = (nvsize_t_) dlsym(rtc, "nvrtcGetPTXSize");
    nvget_t nv_ptx = (nvget_t) dlsym(rtc, "nvrtcGetPTX");
    nvsize_t_ nv_log_size = (nvsize_t_) dlsym(rtc, "nvrtcGetProgramLogSize");
    nvget_t nv_log = (nvget_t) dlsym(rtc, "nvrtcGetProgramLog");
    if (!nv_create || !nv_compile || !nv_ptx_size || !nv_ptx || !nv_log_size || !nv_log) {
        fprintf(stderr, "missing nvrtc symbols\n"); return 1;
    }
    FILE * f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "no input %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char * src = (char *) malloc(n + 1);
    if (fread(src, 1, n, f) != (size_t) n) return 1;
    src[n] = 0; fclose(f);
    void * prog = 0;
    if (nv_create(&prog, src, argv[1], 0, 0, 0)) { fprintf(stderr, "create failed\n"); return 1; }
    char opt[64];
    snprintf(opt, sizeof opt, "--gpu-architecture=%s", argv[3]);
    const char * opts[2] = {opt, "--std=c++17"};
    if (nv_compile(prog, 2, opts, 0) != 0) {
        size_t ls = 0; nv_log_size(prog, &ls);
        char * log = (char *) malloc(ls + 1);
        nv_log(prog, log); log[ls] = 0;
        printf("COMPILE FAILED (%s):\n%s\n", argv[3], log);
        return 1;
    }
    size_t ps = 0; nv_ptx_size(prog, &ps);
    char * ptx = (char *) malloc(ps + 1);
    nv_ptx(prog, ptx); ptx[ps] = 0;
    FILE * o = fopen(argv[2], "wb");
    fwrite(ptx, 1, ps, o); fclose(o);
    printf("compiled %s -> %s (%ld bytes ptx)\n", argv[3], argv[2], (long) ps);
    return 0;
}
