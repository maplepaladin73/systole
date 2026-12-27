#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

typedef int (*nvcreate_t)(void **, const char *, const char *, int, const char **, void **);
typedef int (*nvcompile_t)(void *, int, const char **);
typedef int (*nvptxsize_t)(void *, unsigned long *);
typedef int (*nvptx_t)(void *, char *);
typedef int (*nvlogsize_t)(void *, unsigned long *);
typedef int (*nvlog_t)(void *, char *);

int main(int argc, char ** argv) {
    void * rtc = dlopen("libnvrtc.so", 2);
    if (!rtc) rtc = dlopen("libnvrtc.so.12", 2);
    if (!rtc) rtc = dlopen("/usr/local/cuda/lib64/libnvrtc.so", 2);
    if (!rtc) { fprintf(stderr, "no nvrtc\n"); return 1; }
    nvcreate_t create = (nvcreate_t) dlsym(rtc, "nvrtcCreateProgram");
    nvcompile_t compile = (nvcompile_t) dlsym(rtc, "nvrtcCompileProgram");
    nvptxsize_t ptxsize = (nvptxsize_t) dlsym(rtc, "nvrtcGetPTXSize");
    nvptx_t ptxget = (nvptx_t) dlsym(rtc, "nvrtcGetPTX");
    nvlogsize_t logsize = (nvlogsize_t) dlsym(rtc, "nvrtcGetProgramLogSize");
    nvlog_t logget = (nvlog_t) dlsym(rtc, "nvrtcGetProgramLog");
    FILE * f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * src = malloc(n + 1);
    size_t got = fread(src, 1, n, f);
    src[got] = 0;
    fclose(f);
    void * prog = 0;
    if (create(&prog, src, "k.cu", 0, 0, 0) != 0) { fprintf(stderr, "create failed\n"); return 1; }
    const char * opts[2] = { "--gpu-architecture=sm_120", "--std=c++17" };
    if (compile(prog, 2, opts) != 0) {
        unsigned long lb = 0;
        logsize(prog, &lb);
        char * log = malloc(lb + 1);
        logget(prog, log);
        fprintf(stderr, "compile failed: %s\n", log);
        return 1;
    }
    unsigned long pb = 0;
    ptxsize(prog, &pb);
    char * ptx = malloc(pb + 1);
    ptxget(prog, ptx);
    FILE * o = fopen(argv[2], "wb");
    fwrite(ptx, 1, pb, o);
    fclose(o);
    fprintf(stderr, "ptx written: %lu bytes\n", pb);
    return 0;
}
