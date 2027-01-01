// Value-ABI shim over the CUDA runtime and cuBLAS for the `cuda` Blood package.
//
// Two constraints shape this file:
//
// 1. Blood cannot build a typed pointer from a plain integer (that needs `std.Unsafe`), so every
//    device pointer crosses this boundary as an `int64_t` handle and every host buffer crosses as
//    a flat `float*` taken from a Blood slice. No pointer arithmetic happens in Blood.
// 2. A Blood package may not read CUDA's headers: `include_dirs` must stay inside the package,
//    `c_flags` admits `-I` only for the package or a fixed system tree (/usr/include,
//    /usr/local/include, ...), `/usr/local/cuda/include` is neither, and a package may not hold a
//    symlink to it. So the entry points used here are declared below against the stable CUDA 12 C
//    ABI, and every symbol name was confirmed present in libcudart.so.12 / libcublas.so.12 with
//    `nm -D` before being declared.
//
// The shim is also the only place that knows which handles are live and how big they are, because
// a bare `cudaFree` of a stale pointer succeeds and silently destroys whatever now lives at that
// address, and because an under-sized `cudaMemcpy` succeeds and silently leaves the tail stale.
// Both of those are shape-arithmetic bugs waiting to happen in step 4, so they fail here instead.
//
// ABI assumptions, each a documented, long-stable property of these libraries:
//   - `cudaError_t` and `cublasStatus_t` are `int`-sized enums; success is 0.
//   - `cudaMemcpyKind`: HostToHost 0, HostToDevice 1, DeviceToHost 2.
//   - `cublasOperation_t`: CUBLAS_OP_N 0. cuBLAS handles are opaque pointers.
//   - `size_t`/`unsigned long` is 64-bit here (x86-64 LP64); asserted below.
//   - `struct cudaDeviceProp` starts with `char name[256]`; only that prefix is read.
//
// Return convention: 0 on success, a negative `BI_ERR_*` sentinel for a shim-level refusal, or a
// non-negative `cudaError_t`/`cublasStatus_t` passthrough. Callers can tell the spaces apart.
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <stdio.h>
#include <dlfcn.h>
#include <string.h>

typedef unsigned long bi_size_t;
typedef int32_t bi_rc;

typedef struct cublasContext * bi_cublas_handle;
typedef struct CUstream_st * bi_stream;

extern int cudaGetDeviceCount(int * count);
extern int cudaSetDevice(int device);
extern int cudaGetDevice(int * device);
extern int cudaMemGetInfo(bi_size_t * free_bytes, bi_size_t * total_bytes);
extern int cudaMalloc(void ** dev_ptr, bi_size_t size);
extern int cudaFree(void * dev_ptr);
// Stream-ordered free (CUDA >= 11.2): unlike cudaFree it does not implicitly synchronize the
// device, so the per-chunk res64 free storm costs no host-side device sync (nsys on the served
// 65k run: 784 cudaFree calls = 9.56 s of the 20.6 s wall).
extern int cudaFreeAsync(void * dev_ptr, bi_stream stream);
// Async-pool allocation paired with cudaFreeAsync: blocks freed on the stream become reusable by
// later cudaMallocAsync calls on the same pool without any device sync (plain cudaMalloc does not
// see async-freed blocks in time and OOMs under co-resident load - measured AllocFailed 28.7 MB).
extern int cudaMallocAsync(void ** dev_ptr, bi_size_t size, bi_stream stream);
extern int cudaMemcpyAsync(void * dst, const void * src, bi_size_t count, int kind, bi_stream stream);
extern int cudaMemsetAsync(void * dev_ptr, int value, bi_size_t count, bi_stream stream);
extern int cudaStreamCreate(bi_stream * stream);
extern int cudaStreamSynchronize(bi_stream stream);
extern int cudaStreamDestroy(bi_stream stream);
extern int cudaGetLastError(void);
extern int cudaGetDeviceProperties_v2(void * prop, int device);

extern int cublasCreate_v2(bi_cublas_handle * handle);
extern int cublasDestroy_v2(bi_cublas_handle handle);
extern int cublasGetVersion_v2(bi_cublas_handle handle, int * version);
extern int cublasSetStream_v2(bi_cublas_handle handle, bi_stream stream);
extern int cublasSgemm_v2(bi_cublas_handle handle, int transa, int transb,
                          int m, int n, int k,
                          const float * alpha, const float * a, int lda,
                          const float * b, int ldb,
                          const float * beta, float * c, int ldc);

// Compile-time guards on the assumptions above: if the header or platform ever disagrees, this
// fails the build instead of corrupting memory at run time.
_Static_assert(sizeof(bi_size_t) == 8, "bi_size_t must be a 64-bit unsigned long");
_Static_assert(sizeof(int) == 4, "cudaError_t/cublasStatus_t are 4-byte enums");

#define BI_MEMCPY_H2D 1
#define BI_MEMCPY_D2D 3
#define BI_MEMCPY_D2H 2
#define BI_OP_N 0

// Shim-level refusals, distinct from CUDA's own non-negative codes.
#define BI_ERR_NO_CUBLAS (-1)
#define BI_ERR_CUBLAS_CALL (-2)
#define BI_ERR_REGISTRY_FULL (-3)
#define BI_ERR_UNKNOWN_HANDLE (-4)
#define BI_ERR_SIZE_MISMATCH (-5)
#define BI_ERR_NO_STREAM (-6)
#define BI_ERR_LIVE_BUFFERS (-7)

// Handles are (generation, slot), never raw addresses. `cudaMalloc` hands the same address back
// as soon as it is freed, so an address-keyed registry makes a released handle valid again the
// moment another allocation lands on it — and releasing it would then free live memory. Bumping
// the slot's generation on every issue makes a stale handle permanently refused.
#define BI_MAX_BUFFERS 4096
#define BI_ROWS_MAX_STOCK 2048  /* the shipped widest row-batched (chunk) launch */
#define BI_ROWS_MAX_CAP 8192    /* BLOOD_PREFILL_CHUNK's ceiling: the *64 twins and the wide H32
                                  accept at most this many rows (mirrors CHUNK_WIDE_MAX in
                                  prototype/glimmer_prefill64.blood) */
/* R2-A3 (WORKPLAN-R2 item A3, PR #91): the widest row-batched (chunk) launch the *64 twins and
   the wide H32 accept, from BLOOD_PREFILL_CHUNK=<u64>. Accepted: a power of two in
   [64, BI_ROWS_MAX_CAP]; anything else -- unset, malformed, past the ceiling, not a power of two,
   under 64 -- falls back to 2048, so an unset flag keeps every cap exactly as shipped. Parsed
   once and cached; whitespace is trimmed on both ends byte-wise over the same six-byte set
   the blood side's is_env_ws (glimmer_prefill64.blood) trims. The final accept re-asserts the
   BI_ROWS_MAX_CAP ceiling: the running guard below (p > BI_ROWS_MAX_CAP before each digit
   folds in) alone still lets 16384/32768/65536 through as powers of two past the cap, which
   the blood-side parse (prefill_chunk_of) refuses -- both parsers enforce the cap at the end
   so they accept exactly the same strings. */
static int64_t bi_rows_max(void) {
    static int64_t cached = -1;
    if (cached < 0) {
        int64_t v = BI_ROWS_MAX_STOCK;
        const char * e = getenv("BLOOD_PREFILL_CHUNK");
        if (e != 0) {
            while (*e == ' ' || *e == '\t' || *e == '\n' || *e == '\r' || *e == '\v' || *e == '\f') ++e;
            const char * end = e + strlen(e);
            while (end > e && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\n' || end[-1] == '\r'
                               || end[-1] == '\v' || end[-1] == '\f')) --end;
            int64_t p = 0;
            int ok = (*e != 0 && end > e);
            for (const char * s = e; ok && s < end; ++s) {
                if (*s < '0' || *s > '9' || p > BI_ROWS_MAX_CAP) { ok = 0; break; }
                p = p * 10 + (int64_t) (*s - '0');
            }
            if (ok && p >= 64 && p <= BI_ROWS_MAX_CAP && (p & (p - 1)) == 0) v = p;
        }
        cached = v;
    }
    return cached;
}

/* R2-A3: exported query of the parsed BLOOD_PREFILL_CHUNK cap, so the blood-side wrapper layer
   (vendor/cuda/cuda.blood's rows_max) can take the shim's own value over the FFI instead of
   replaying the parse -- the wrapper and the shim then agree on every string by construction,
   unset included (BI_ROWS_MAX_STOCK, 2048, on both sides). A pure read of the cached parse:
   no driver call. */
int64_t bi_rows_max_env(void) {
    return bi_rows_max();
}
#define BI_SLOT_BITS 12
#define BI_SLOT_MASK ((1 << BI_SLOT_BITS) - 1)
#define BI_GEN_MASK 0xFFFFF

typedef struct {
    int64_t address;
    int64_t bytes;
    int32_t generation;
    int32_t live;
} bi_slot;

static bi_cublas_handle g_handle = 0;
static bi_stream g_stream = 0;
static bi_slot g_slots[BI_MAX_BUFFERS];

static int64_t make_handle(int32_t slot, int32_t generation) {
    return ((int64_t) (generation & BI_GEN_MASK) << BI_SLOT_BITS) | (int64_t) slot;
}

// Resolves a handle to its slot, refusing one that was never issued, already released, or issued
// in an earlier generation of that slot.
static bi_slot * resolve(int64_t handle_) {
    if (handle_ <= 0) {
        return 0;
    }
    int32_t slot = (int32_t) (handle_ & BI_SLOT_MASK);
    int32_t generation = (int32_t) ((handle_ >> BI_SLOT_BITS) & BI_GEN_MASK);
    if (slot >= BI_MAX_BUFFERS || generation == 0) {
        return 0;
    }
    if (!g_slots[slot].live || g_slots[slot].generation != generation) {
        return 0;
    }
    return &g_slots[slot];
}

// Records a fresh allocation in the first free slot. Returns the handle, or 0 when full.
static int64_t remember(int64_t address, int64_t bytes) {
    for (int32_t slot = 0; slot < BI_MAX_BUFFERS; slot++) {
        if (!g_slots[slot].live) {
            int32_t generation = (g_slots[slot].generation + 1) & BI_GEN_MASK;
            if (generation == 0) {
                generation = 1;
            }
            g_slots[slot].address = address;
            g_slots[slot].bytes = bytes;
            g_slots[slot].generation = generation;
            g_slots[slot].live = 1;
            return make_handle(slot, generation);
        }
    }
    return 0;
}

static int32_t live_count(void) {
    int32_t n = 0;
    for (int32_t slot = 0; slot < BI_MAX_BUFFERS; slot++) {
        if (g_slots[slot].live) {
            n++;
        }
    }
    return n;
}

static bi_cublas_handle handle(void) {
    if (g_handle == 0) {
        bi_cublas_handle created = 0;
        if (cublasCreate_v2(&created) != 0) {
            return 0;
        }
        g_handle = created;
    }
    return g_handle;
}

// One stream for the process: cuBLAS and every copy share it, so a download is ordered after the
// gemm that produced it. Exposed as `bi_sync` for callers that want the ordering explicit.
static bi_stream stream(void) {
    if (g_stream == 0) {
        bi_stream created = 0;
        if (cudaStreamCreate(&created) != 0) {
            return 0;
        }
        g_stream = created;
    }
    return g_stream;
}

// Device count through an out-param: CUDA error codes are positive, so a count and a code in one
// `int32_t` cannot be told apart.
int32_t bi_gpu_count(int32_t * count) {
    int devices = 0;
    *count = 0;
    int rc = cudaGetDeviceCount(&devices);
    if (rc != 0) {
        return (int32_t) rc;
    }
    *count = (int32_t) devices;
    return 0;
}

int32_t bi_device_index(void) {
    int device = 0;
    if (cudaGetDevice(&device) != 0) {
        return -1;
    }
    return device;
}

int32_t bi_set_device(int32_t index) {
    int rc = cudaSetDevice((int) index);
    return (int32_t) rc;
}

int64_t bi_free_bytes(void) {
    bi_size_t free_bytes = 0;
    bi_size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != 0) {
        return -1;
    }
    return (int64_t) free_bytes;
}

int64_t bi_total_bytes(void) {
    bi_size_t free_bytes = 0;
    bi_size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != 0) {
        return -1;
    }
    return (int64_t) total_bytes;
}

// Writes the name of `device` as UTF-8 without its NUL into `out`, capped at `cap` bytes, and
// reports the length through `written`. Never overloads the return code with a length: CUDA error
// codes are positive, so a length and a code in one `int32_t` is a trap waiting to be sliced.
int32_t bi_device_name(int32_t device, char * out, int64_t cap, int64_t * written) {
    static unsigned char prop[4096];
    *written = 0;
    for (int i = 0; i < 4096; i++) {
        prop[i] = 0;
    }
    int rc = cudaGetDeviceProperties_v2(prop, (int) device);
    if (rc != 0) {
        return (int32_t) rc;
    }
    int64_t n = 0;
    while (n < cap && n < 255 && prop[n] != 0) {
        out[n] = (char) prop[n];
        n++;
    }
    *written = n;
    return 0;
}

int32_t bi_last_error(void) {
    return (int32_t) cudaGetLastError();
}

// s30 (BLOOD_ALLOC_CACHE=1): an exact-size free-list behind the allocator. The wide prefill chunk
// allocates and releases its whole activation set (24 fixed-size buffers) every chunk, and each
// cudaMalloc/cudaFree round-trips through the driver (cudaMalloc can implicitly synchronise the
// device). With the flag on, bi_free parks a block on this list instead of freeing it and bi_alloc
// reissues a cached exact-size block, so a steady-state chunk loop performs no driver allocation at
// all. Handles stay (generation, slot): a cached address is only ever reissued through remember(),
// so a stale handle is still refused, and a parked block is never live while it sits here.
//
// s30.1 (vibe/prefill-overlap2): the free-list is BOUNDED, because the served window po_logs/
// 20261230_014135 showed the unbounded list OOM-ing the card — requests of width 388/1072 parked
// their activation sets, then the 3803-token request's 156 MB cudaMalloc was refused
// (AllocFailed code 2) with comfy + pack + 4-lane KV resident. Parked blocks now cap at
// BI_CACHE_MAX entries AND BI_CACHE_MAX_BYTES total (512 MiB): bi_free parks only while both
// bounds hold, evicting the oldest parked blocks through the real cudaFree until the incoming
// block fits, and a block larger than the whole budget is freed directly. Exact-size reuse is
// unchanged, so a steady-state chunk width keeps its whole set parked; transient widths churn
// through the driver instead of filling the card. bi_shutdown still releases every parked block.
static int g_alloc_cache = -1;
#define BI_CACHE_MAX 64
// 512 MiB of parked blocks at most by default: small enough to leave headroom beside comfy +
// pack + KV. The budget is env-tunable (BI_CACHE_MAX_BYTES, bytes) so a co-resident workload can
// shrink it (e.g. 128 MiB) instead of OOM-ing.
#define BI_CACHE_MAX_BYTES_DEFAULT ((int64_t) 512 * 1024 * 1024)
static int64_t g_cache_budget = -1;
static int64_t cache_budget(void) {
    if (g_cache_budget < 0) {
        const char * e = getenv("BI_CACHE_MAX_BYTES");
        g_cache_budget = (e != 0) ? strtoll(e, 0, 10) : BI_CACHE_MAX_BYTES_DEFAULT;
        if (g_cache_budget <= 0) {
            g_cache_budget = BI_CACHE_MAX_BYTES_DEFAULT;
        }
    }
    return g_cache_budget;
}
static struct { int64_t address; int64_t bytes; } g_cache[BI_CACHE_MAX];
static int32_t g_cache_n = 0;
static int64_t g_cache_bytes = 0;

static int alloc_cache_on(void) {
    if (g_alloc_cache < 0) {
        const char * e = getenv("BLOOD_ALLOC_CACHE");
        g_alloc_cache = (e != 0 && e[0] == '1') ? 1 : 0;
    }
    return g_alloc_cache;
}

// Removes the oldest parked block (index 0) and returns its memory to the driver. The list is kept
// in parking order: bi_alloc's reuse removal shifts instead of swapping, so index 0 is always the
// block parked longest ago, which is the one a transient width is least likely to ask for again.
static void cache_evict_oldest(void) {
    if (g_cache_n <= 0) {
        return;
    }
    bi_stream st = stream();
    if (st != 0) {
        cudaFreeAsync((void *) (intptr_t) g_cache[0].address, st);
    } else {
        cudaFree((void *) (intptr_t) g_cache[0].address);
    }
    g_cache_bytes -= g_cache[0].bytes;
    for (int32_t i = 1; i < g_cache_n; i++) {
        g_cache[i - 1] = g_cache[i];
    }
    g_cache_n--;
    g_cache[g_cache_n].address = 0;
    g_cache[g_cache_n].bytes = 0;
}

// Parks `address`/`bytes` on the free-list, evicting oldest parked blocks through cudaFree until
// both the count and the byte budget hold. Returns 0 when parked, 1 when the caller must free the
// block itself (it alone exceeds the byte budget).
static int cache_park(int64_t address, int64_t bytes) {
    const int64_t budget = cache_budget();
    if (bytes > budget) {
        return 1;
    }
    while (g_cache_n > 0 &&
           (g_cache_n >= BI_CACHE_MAX || g_cache_bytes + bytes > budget)) {
        cache_evict_oldest();
    }
    if (g_cache_n >= BI_CACHE_MAX || g_cache_bytes + bytes > budget) {
        return 1;
    }
    g_cache[g_cache_n].address = address;
    g_cache[g_cache_n].bytes = bytes;
    g_cache_n++;
    g_cache_bytes += bytes;
    return 0;
}

// Bytes currently parked on the BLOOD_ALLOC_CACHE free-list (0 while the flag is off). Pure
// counter read: no driver call, so it is safe to poll from a CPU-only check.
int64_t bi_alloc_cache_parked_bytes(void) {
    return g_cache_bytes;
}

// The parked-byte ceiling bi_free evicts against (BI_CACHE_MAX_BYTES env, default 512 MiB).
int64_t bi_alloc_cache_budget(void) {
    return cache_budget();
}

// Blocks currently parked on the free-list.
int32_t bi_alloc_cache_count(void) {
    return g_cache_n;
}

// `err` receives 0 on success (or a negative sentinel); the handle is 0 when allocation failed.
int64_t bi_alloc(int64_t bytes, int32_t * err) {
    *err = 0;
    if (bytes <= 0) {
        *err = BI_ERR_SIZE_MISMATCH;
        return 0;
    }
    if (alloc_cache_on()) {
        for (int32_t i = 0; i < g_cache_n; i++) {
            if (g_cache[i].bytes == bytes) {
                int64_t address = g_cache[i].address;
                // Remove in place, keeping the list in parking order (index 0 = oldest parked).
                for (int32_t j = i; j < g_cache_n - 1; j++) {
                    g_cache[j] = g_cache[j + 1];
                }
                g_cache_n--;
                g_cache[g_cache_n].address = 0;
                g_cache[g_cache_n].bytes = 0;
                g_cache_bytes -= bytes;
                int64_t handle_ = remember(address, bytes);
                if (handle_ == 0) {
                    // Registry full: re-park at the tail rather than dropping the block.
                    g_cache[g_cache_n].address = address;
                    g_cache[g_cache_n].bytes = bytes;
                    g_cache_n++;
                    g_cache_bytes += bytes;
                    *err = BI_ERR_REGISTRY_FULL;
                    return 0;
                }
                return handle_;
            }
        }
    }
    void * ptr = 0;
    bi_stream st = stream();
    int rc;
    if (st != 0) {
        rc = cudaMallocAsync(&ptr, (bi_size_t) bytes, st);
        if (rc != 0) {
            // pool exhausted or stream missing: fall back to the synchronizing allocator
            rc = cudaMalloc(&ptr, (bi_size_t) bytes);
        }
    } else {
        rc = cudaMalloc(&ptr, (bi_size_t) bytes);
    }
    if (rc != 0) {
        *err = (int32_t) rc;
        return 0;
    }
    int64_t handle_ = remember((int64_t) (intptr_t) ptr, bytes);
    if (handle_ == 0) {
        cudaFree(ptr);
        *err = BI_ERR_REGISTRY_FULL;
        return 0;
    }
    return handle_;
}

// Reports the buffer's byte size through `bytes`, refusing a handle this shim never issued, has
// already released, or issued in an earlier generation of its slot.
int32_t bi_buffer_bytes(int64_t handle_, int64_t * bytes) {
    bi_slot * slot = resolve(handle_);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    *bytes = slot->bytes;
    return 0;
}

int32_t bi_free(int64_t handle_) {
    bi_slot * slot = resolve(handle_);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    int64_t address = slot->address;
    int64_t bytes = slot->bytes;
    slot->live = 0;
    slot->address = 0;
    slot->bytes = 0;
    if (alloc_cache_on() && cache_park(address, bytes) == 0) {
        return 0;
    }
    // Async free on the shim stream: the driver reclaims the block once the stream passes this
    // point, and the host never blocks on a device sync here.
    bi_stream st = stream();
    if (st != 0) {
        return (int32_t) cudaFreeAsync((void *) (intptr_t) address, st);
    }
    return (int32_t) cudaFree((void *) (intptr_t) address);
}

int32_t bi_sync(void) {
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    return (int32_t) cudaStreamSynchronize(s);
}

// Rejects a copy whose element count does not match the allocation, in either direction: an
// under-sized copy otherwise succeeds and silently leaves the tail stale.
int32_t bi_copy_h2d(int64_t dst, const float * src, int64_t elems) {
    bi_slot * slot = resolve(dst);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (elems < 0 || elems * (int64_t) sizeof(float) != slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    int rc = cudaMemcpyAsync((void *) (intptr_t) slot->address, src, (bi_size_t) slot->bytes,
                             BI_MEMCPY_H2D, s);
    if (rc != 0) {
        return (int32_t) rc;
    }
    return (int32_t) cudaStreamSynchronize(s);
}

int32_t bi_copy_d2h(float * dst, int64_t src, int64_t elems) {
    bi_slot * slot = resolve(src);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (elems < 0 || elems * (int64_t) sizeof(float) != slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    int rc = cudaMemcpyAsync(dst, (const void *) (intptr_t) slot->address,
                             (bi_size_t) slot->bytes, BI_MEMCPY_D2H, s);
    if (rc != 0) {
        return (int32_t) rc;
    }
    // Synchronous from Blood's point of view: the host buffer is safe to read on return.
    return (int32_t) cudaStreamSynchronize(s);
}

// Row-major `c[m,n] = a[m,k] * b[k,n]` on the shared stream.
//
// cuBLAS is column-major, so this computes c^T[n,m] = b^T[n,k] * a^T[k,m]: the operands swap
// places and the leading dimensions are `n` for b/c and `k` for a.
int32_t bi_sgemm(int64_t m, int64_t n, int64_t k, int64_t a, int64_t b, int64_t c) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sa = resolve(a);
    bi_slot * sb = resolve(b);
    bi_slot * sc = resolve(c);
    if (sa == 0 || sb == 0 || sc == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    const int64_t f32 = (int64_t) sizeof(float);
    if (sa->bytes != m * k * f32 || sb->bytes != k * n * f32 || sc->bytes != m * n * f32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_cublas_handle h = handle();
    if (h == 0) {
        return BI_ERR_NO_CUBLAS;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    if (cublasSetStream_v2(h, s) != 0) {
        return BI_ERR_CUBLAS_CALL;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    int rc = cublasSgemm_v2(
        h,
        BI_OP_N, BI_OP_N,
        (int) n, (int) m, (int) k,
        &alpha,
        (const float *) (intptr_t) sb->address, (int) n,
        (const float *) (intptr_t) sa->address, (int) k,
        &beta,
        (float *) (intptr_t) sc->address, (int) n);
    if (rc != 0) {
        return BI_ERR_CUBLAS_CALL;
    }
    return 0;
}

int32_t bi_cublas_version(void) {
    bi_cublas_handle h = handle();
    if (h == 0) {
        return BI_ERR_NO_CUBLAS;
    }
    int version = 0;
    if (cublasGetVersion_v2(h, &version) != 0) {
        return BI_ERR_CUBLAS_CALL;
    }
    return version;
}

// Destroys this shim's stream and cuBLAS handle. Refuses (`BI_ERR_LIVE_BUFFERS`) while any buffer
// is still live, so a shutdown cannot orphan device memory behind the caller's back. Deliberately
// not `cudaDeviceReset`: a library must not tear down the process-wide device context.
int32_t bi_shutdown(void) {
    if (live_count() > 0) {
        return BI_ERR_LIVE_BUFFERS;
    }
    while (g_cache_n > 0) {
        g_cache_n--;
        cudaFree((void *) (intptr_t) g_cache[g_cache_n].address);
        g_cache[g_cache_n].address = 0;
        g_cache[g_cache_n].bytes = 0;
    }
    g_cache_bytes = 0;
    int32_t rc = 0;
    if (g_handle != 0) {
        if (cublasDestroy_v2(g_handle) != 0) {
            rc = BI_ERR_CUBLAS_CALL;
        }
        g_handle = 0;
    }
    if (g_stream != 0) {
        if (cudaStreamDestroy(g_stream) != 0) {
            rc = BI_ERR_NO_STREAM;
        }
        g_stream = 0;
    }
    return rc;
}

// ---------------------------------------------------------------------------
// Runtime-compiled kernels: NVRTC + the driver API, both loaded with dlopen
// ---------------------------------------------------------------------------
//
// `nvcc` cannot compile anything on this host: glibc 2.43 declares `rsqrt`/`rsqrtf` with a
// `noexcept(true)` specification and CUDA 12.9's `crt/math_functions.h` disagrees, which kills even
// a three-line `<<<1,1>>>` file, under both g++-12 and g++-14 and every flag workaround tried. So
// kernels are compiled at run time by NVRTC, which needs no host compiler and no CUDA headers.
//
// Two consequences shape the code below:
//
// 1. Both libraries are opened with `dlopen` rather than linked, so the package's `ffi.symbols`
//    stays the only list of symbols Blood may reach and no build flags are needed. A failure to
//    open one is reported as a code, not a crash.
// 2. The driver API needs the same context as `cudart`, or a kernel would be launched into a
//    context that cannot see any buffer `cudaMalloc` handed out. `cuCtxSetCurrent` on the *primary*
//    context is what makes them one; a private context from `cuCtxCreate` would silently not work.
#define BI_ERR_NO_NVRTC (-9)
#define BI_ERR_KERNEL_LOAD (-10)
#define BI_ERR_KERNEL_LAUNCH (-11)

typedef int (*bi_fn_cuinit)(unsigned int);
typedef int (*bi_fn_cudev)(int *, int);
typedef int (*bi_fn_cupctx)(void **, int);
typedef int (*bi_fn_cusetctx)(void *);
typedef int (*bi_fn_cuattr)(int *, int, int);
typedef int (*bi_fn_cumod)(void **, const void *);
typedef int (*bi_fn_cufn)(void **, void *, const char *);
typedef int (*bi_fn_culaunch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                              unsigned, unsigned, void *, void **, void **);
typedef int (*bi_fn_nvcreate)(void **, const char *, const char *, int, const char *const *,
                              const char *const *);
typedef int (*bi_fn_nvcompile)(void *, int, const char *const *);
typedef int (*bi_fn_nvsize)(void *, bi_size_t *);
typedef int (*bi_fn_nvget)(void *, char *);

// The kernel source is a plain string: NVRTC has no include path here, so `h2f` converts f16 to f32
// by hand rather than depending on `cuda_fp16.h`. It reproduces the host dequant bit for bit, which
// is what keeps the device path's numerics identical to the CPU engine's rather than merely close.
static const char * BI_KERNEL_SRC =
    "typedef unsigned short u16; typedef unsigned char u8; typedef unsigned int u32;\n"
    "__device__ float h2f(u16 h) {\n"
    "  u32 s = (h & 0x8000u) ? 0x80000000u : 0u;\n"
    "  u32 e = (h >> 10) & 0x1fu;\n"
    "  u32 m = h & 0x3ffu;\n"
    "  u32 out;\n"
    "  if (e == 0u) {\n"
    "    if (m == 0u) { out = s; }\n"
    "    else { int sh = 0; while (!(m & 0x400u)) { m <<= 1; sh++; } m &= 0x3ffu;\n"
    "           out = s | ((u32)(113 - sh) << 23) | (m << 13); }\n"
    "  } else if (e == 31u) { out = s | 0x7f800000u | (m << 13); }\n"
    "  else { out = s | ((e + 112u) << 23) | (m << 13); }\n"
    "  return __int_as_float((int)out);\n"
    "}\n"
    "// NVFP4 KV cells (P2): groups of 16 channels, an E4M3 scale and E2M1 codes,\n"
    "// the encoding Meta publishes and basalt's kv_fp4.cuh implements (scale code\n"
    "// RN-even satfinite of amax/6 with the 2^-9 floor, codes RN-even against the\n"
    "// decoded scale). A 512-value cell is 32 groups: 256 code bytes (two codes a\n"
    "// byte, even channel in the low nibble) and 32 scale bytes. Cells are laid out\n"
    "// [K h0 | K h1 | V h0 | V h1] (64 code bytes a head); scales [K h0 V h0 |\n"
    "// K h1 V h1] (8 + 8 bytes a head), so a head's K and V scales are 16 aligned.\n"
    "__device__ __forceinline__ float kv4_sval(unsigned b) {\n"
    "  const unsigned e = (b >> 3) & 15u;\n"
    "  const unsigned m = b & 7u;\n"
    "  const float mag = (e == 0u) ? ((float) m * 0.001953125f)\n"
    "                              : __int_as_float((int) (((e + 120u) << 23) | (m << 20)));\n"
    "  return (b & 0x80u) ? -mag : mag;\n"
    "}\n"
    "__device__ __forceinline__ unsigned kv4_scode(float amax) {\n"
    "  const float x = fmaxf(amax, 0.01171875f) / 6.0f;\n"
    "  if (x >= 448.0f) return 0x7eu;\n"
    "  if (x < 0.015625f) {\n"
    "    const float y = x * 512.0f;\n"
    "    const float fl = floorf(y);\n"
    "    const float fr = y - fl;\n"
    "    int q = (int) fl;\n"
    "    if (fr > 0.5f || (fr == 0.5f && (q & 1))) q++;\n"
    "    if (q > 8) q = 8;\n"
    "    return (unsigned) q;\n"
    "  }\n"
    "  int e = 0;\n"
    "  float p = 1.0f;\n"
    "  if (x >= 1.0f) { while (x >= p + p) { p *= 2.0f; e++; } }\n"
    "  else { while (x < p) { p *= 0.5f; e--; } }\n"
    "  const float y = (x / p - 1.0f) * 8.0f;\n"
    "  const float fl = floorf(y);\n"
    "  const float fr = y - fl;\n"
    "  int q = (int) fl;\n"
    "  if (fr > 0.5f || (fr == 0.5f && (q & 1))) q++;\n"
    "  if (q == 8) { q = 0; e++; }\n"
    "  if (e > 8 || (e == 8 && q > 6)) return 0x7eu;\n"
    "  return (unsigned) (((e + 7) << 3) | q);\n"
    "}\n"
    "__device__ __forceinline__ unsigned kv4_code(float v) {\n"
    "  const float a = fabsf(v);\n"
    "  unsigned m;\n"
    "  if (a <= 0.25f) m = 0u;\n"
    "  else if (a < 0.75f) m = 1u;\n"
    "  else if (a <= 1.25f) m = 2u;\n"
    "  else if (a < 1.75f) m = 3u;\n"
    "  else if (a <= 2.5f) m = 4u;\n"
    "  else if (a < 3.5f) m = 5u;\n"
    "  else if (a <= 5.0f) m = 6u;\n"
    "  else m = 7u;\n"
    "  return m | ((__float_as_uint(v) >> 31) << 3);\n"
    "}\n"
    "__device__ __forceinline__ float kv4_mag(unsigned nib) {\n"
    "  return (nib == 0u) ? 0.0f : (nib == 1u) ? 0.5f : (nib == 2u) ? 1.0f : (nib == 3u) ? 1.5f\n"
    "       : (nib == 4u) ? 2.0f : (nib == 5u) ? 3.0f : (nib == 6u) ? 4.0f : 6.0f;\n"
    "}\n"
    "__device__ __forceinline__ float kv4_nib(unsigned b, int hi) {\n"
    "  const unsigned n = hi ? (b >> 4) : (b & 15u);\n"
    "  const float mag = kv4_mag(n & 7u);\n"
    "  return (n & 8u) ? -mag : mag;\n"
    "}\n"
    "__device__ __forceinline__ void kv4_pair(unsigned b, float * lo, float * hi) {\n"
    "  const float a = kv4_mag(b & 7u);\n"
    "  const float c = kv4_mag((b >> 4) & 7u);\n"
    "  *lo = (b & 8u) ? -a : a;\n"
    "  *hi = (b & 0x80u) ? -c : c;\n"
    "}\n"
    "__device__ __forceinline__ unsigned kv4_pack2(float a, float b) {\n"
    "  unsigned short ha, hb;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(ha) : \"f\"(a));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(hb) : \"f\"(b));\n"
    "  return ((unsigned) ha) | (((unsigned) hb) << 16);\n"
    "}\n"
    "__device__ __forceinline__ void kv4_put_cell(const float * tile, signed char * cells, float * scales, long long slot, int t) {\n"
    "  // Thread t owns four channels of group g = t>>2: quadrant s = g>>3 (K h0, K h1, V h0, V h1),\n"
    "  // in-quadrant group gg = g&7, channel slot j = t&3 (channels gg*16 + j*4 .. +3 of the 128).\n"
    "  // The four threads of a group are lanes 4g..4g+3 of one warp, so the amax reduction is two\n"
    "  // XOR shuffles and the thread with j == 0 writes the group's scale byte.\n"
    "  const int g = t >> 2;\n"
    "  const int gg = g & 7;\n"
    "  const int j = t & 3;\n"
    "  const int s = g >> 3;\n"
    "  const float * vp = tile + s * 128 + gg * 16 + j * 4;\n"
    "  float amax = 0.0f;\n"
    "  for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(vp[i]));\n"
    "  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));\n"
    "  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));\n"
    "  const unsigned sc = kv4_scode(amax);\n"
    "  const float sd = kv4_sval(sc);\n"
    "  unsigned c[4];\n"
    "  for (int i = 0; i < 4; ++i) c[i] = kv4_code(fminf(fmaxf(vp[i] / sd, -6.0f), 6.0f));\n"
    "  unsigned char * cb = (unsigned char *) cells;\n"
    "  cb[slot * 256 + s * 64 + gg * 8 + j * 2] = (unsigned char) (c[0] | (c[1] << 4));\n"
    "  cb[slot * 256 + s * 64 + gg * 8 + j * 2 + 1] = (unsigned char) (c[2] | (c[3] << 4));\n"
    "  if (j == 0) {\n"
    "    const int so = (s & 1) * 16 + (s >> 1) * 8 + gg;\n"
    "    ((unsigned char *) scales)[slot * 32 + so] = (unsigned char) sc;\n"
    "  }\n"
    "}\n"
    "// Decode tables for the NVFP4 attention loops: `lut16[b]` is the f16x2 pair of code byte b\n"
    "// (even channel in the low nibble) and `slut[b]` the f16 of an E4M3 scale byte. An E2M1 code\n"
    "// times an E4M3 scale is exact in f16 (at most six significant bits, 2^-10 .. 2688), so a table\n"
    "// lookup and an f16x2 multiply is bit-identical to the f32 decode and shorter than the arithmetic\n"
    "// decode; sm_120 has no e2m1 conversion instruction (ptxas refuses cvt.rn.f16x2.e2m1x2).\n"
    "__device__ __forceinline__ void kv4_lut_build(unsigned b, unsigned * lut16, unsigned short * slut) {\n"
    "  const float a = kv4_mag(b & 7u);\n"
    "  const float c = kv4_mag((b >> 4) & 7u);\n"
    "  unsigned short lo, hi, sc;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(lo) : \"f\"((b & 8u) ? -a : a));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(hi) : \"f\"((b & 0x80u) ? -c : c));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(sc) : \"f\"(kv4_sval(b)));\n"
    "  lut16[b] = ((unsigned) lo) | (((unsigned) hi) << 16);\n"
    "  slut[b] = sc;\n"
    "}\n"
    "__device__ __forceinline__ unsigned kv4_h2mul(unsigned x, unsigned s) {\n"
    "  const unsigned s2 = (s & 0xffffu) | ((s & 0xffffu) << 16);\n"
    "  unsigned r;\n"
    "  asm(\"mul.rn.f16x2 %0, %1, %2;\" : \"=r\"(r) : \"r\"(x), \"r\"(s2));\n"
    "  return r;\n"
    "}\n"
    "__device__ __forceinline__ unsigned kv4_same2(unsigned b0, unsigned b1, int hi, const unsigned * lut16,\n"
    "                                              unsigned s0, unsigned s1) {\n"
    "  const int sh = hi ? 4 : 0;\n"
    "  const unsigned sym = ((b0 >> sh) & 15u) | (((b1 >> sh) & 15u) << 4);\n"
    "  unsigned r;\n"
    "  asm(\"mul.rn.f16x2 %0, %1, %2;\" : \"=r\"(r) : \"r\"(lut16[sym]), \"r\"(s0 | (s1 << 16)));\n"
    "  return r;\n"
    "}\n"
    "// vibe/kv-fp8 (WORKPLAN-R2 B2, BLOOD_KV_FP8=1, fmt 3): E4M3 cells -- 512 B a position, the same\n"
    "// four f32 scales a position as int8, the group's absmax/448 a scale (448 is E4M3's max finite\n"
    "// magnitude). `kv8_val` decodes a cell byte exactly (the h32_kv4_sval bit-splice rule);\n"
    "// `kv8_code` encodes with round-to-nearest-even on the f32 mantissa's top three bits and\n"
    "// saturates at +-448 (0x7E), so no NaN code (0x7F) is ever produced.\n"
    "__device__ __forceinline__ float kv8_val(unsigned char b) {\n"
    "  const unsigned e = (b >> 3) & 15u;\n"
    "  const unsigned m = b & 7u;\n"
    "  const float mag = (e == 0u) ? ((float) m * 0.001953125f)\n"
    "                              : __int_as_float((int) (((e + 120u) << 23) | (m << 20)));\n"
    "  return (b & 0x80u) ? -mag : mag;\n"
    "}\n"
    "__device__ __forceinline__ unsigned char kv8_code(float v) {\n"
    "  const unsigned int x = __float_as_uint(v);\n"
    "  const unsigned int sign = (x >> 24) & 0x80u;\n"
    "  unsigned int a = x & 0x7fffffffu;\n"
    "  if (!(a < 0x43E00000u)) return (unsigned char) (sign | 0x7Eu); // |v| >= 448 (or NaN) saturates\n"
    "  if (a <= 0x3A800000u) return (unsigned char) sign;          // |v| <= 2^-10 rounds to +-0\n"
    "  if (a < 0x3C800000u) {  // v < 2^-6: E4M3 subnormal range\n"
    "    // E4M3 subnormal: v * 512 is exact in f32; m is its round-to-nearest-even integer.\n"
    "    const float w = __int_as_float(a + (9u << 23));\n"
    "    const unsigned int m = (unsigned int) rintf(w);\n"
    "    if (m >= 8u) return (unsigned char) (sign | 0x08u); // rounded up to 2^-6 (e=1, m=0)\n"
    "    return (unsigned char) (sign | m);\n"
    "  }\n"
    "  a = (a + 0x7FFFFu + ((a >> 20) & 1u)) & 0xFFF00000u;\n"
    "  return (unsigned char) (sign | (((a >> 23) - 120u) << 3) | ((a >> 20) & 7u));\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void dequant_q8_0(const u8 * src, float * dst, long long n_blocks) {\n"
    "  long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
    "  if (b >= n_blocks) return;\n"
    "  const u8 * blk = src + b * 34;\n"
    "  u16 bits = (u16)blk[0] | ((u16)blk[1] << 8);\n"
    "  float scale = h2f(bits);\n"
    "  float * out = dst + b * 32;\n"
    "  for (int i = 0; i < 32; ++i) out[i] = scale * (float)(signed char)blk[2 + i];\n"
    "}\n"
    // The dequantise-then-gemm path writes 4 bytes of f32 per weight and reads them back, so a token
    // moves 20 GB of a 1.73 GB model. This kernel multiplies straight out of Q8_0: one warp per row,
    // each lane taking every 32nd block of 32 values, then a shuffle reduction. The weights are read
    // once and never written, which is the difference between ~54 ms and a few ms a token.
    "extern \"C\" __global__ void gemv_q8_0(const u8 * w, const float * x, float * y,\n"
    "                                      int rows, int cols, int blocks_per_row) {\n"
    "  extern __shared__ float sx[];\n"
    "  for (int i = threadIdx.x; i < cols; i += blockDim.x) sx[i] = x[i];\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  for (int r = blockIdx.x * warps + warp; r < rows; r += gridDim.x * warps) {\n"
    "    const u8 * row = w + (long long)r * blocks_per_row * 34;\n"
    "    float acc = 0.0f;\n"
    "    for (int b = lane; b < blocks_per_row; b += 32) {\n"
    "      const u8 * blk = row + b * 34;\n"
    "      float scale = h2f((u16)blk[0] | ((u16)blk[1] << 8));\n"
    "      const float * xb = sx + b * 32;\n"
    "      float s = 0.0f;\n"
    "      for (int i = 0; i < 32; ++i) s += (float)(signed char)blk[2 + i] * xb[i];\n"
    "      acc += scale * s;\n"
    "    }\n"
    "    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "    if (lane == 0) y[r] = acc;\n"
    "  }\n"
    "}\n"
    // The same shape for NVFP4_PLANES, which is what the 30B we have to beat is stored in: 4.5 bits a
    // weight, two E2M1 codes to a byte and one UE4M3 scale per sixteen values.
    //
    // The scales arrive untiled and row-major, because the repacker deals with the tile layout once
    // rather than every load. Each lane takes every 32nd group of sixteen values, sums the codes against
    // the shared copy of `x`, and multiplies by the group's scale at the end, then one shuffle
    // reduction. `x` may be read straight from global when it is too wide for shared memory: 19968
    // columns is 78 KB and the 48 KB ceiling is the default, and a column count that silently failed to
    // launch would be worse than reading through L2.
    // The same shape for NVFP4_PLANES, which is what the 30B we have to beat is stored in: 4.5 bits a
    // weight, two E2M1 codes to a byte and one UE4M3 scale per sixteen values.
    //
    // The first version put one warp on one row and read `x` from L2 for every row, which is 78 KB
    // re-read 6656 times: measured 180 us for 74.8 MB, 415 GB/s, a quarter of the card's bandwidth.
    // Four attempts to get past 1.03 TB/s, all measured on 16384 x 19968 (184 MB, twice the L2) against
    // a 1.69 TB/s streaming wall, and every one slower than this shape at 178-180 us:
    //   two groups a lane, 32 groups apart    201 us -- the activation reads split across the tile
    //   two adjacent groups, one 16-byte load 256 us -- 32 live floats a lane spills
    //   four rows a warp, tile read once      208 us, and 130 us on the 74 MB tensor -- the row pointers
    //                                          and accumulators cost more than the tile traffic saved
    //   __launch_bounds__(512, 4)             185 us -- forcing 32 registers spills
    // Prefetching the next group's codes changed nothing (178), so the loop is not latency bound. What is
    // left is a different shape: dequantise a tile into bf16 in shared and let the tensor cores multiply,
    // which is a rewrite rather than a tweak.
    //
    // This one gives a block sixteen rows and walks `x` in tiles through shared memory, so a tile is
    // loaded once for sixteen rows instead of once per row, and the code table lives in shared memory
    // next to it. Codes are read eight bytes at a time because eight bytes is exactly one group.
    //
    // The scales arrive untiled and row-major: our pack format deals with the 128 x 4 tile layout once
    // at repack time rather than on every load.
    "#define NV4_TILE 4096\n"
    "#define NV4_KTILE 1024\n"
    "#define NV4_KMAX 8\n"
    "__device__ float e2m1_magnitude(int m) {\n"
    "  return (m == 0) ? 0.0f : (m == 1) ? 0.5f : (m == 2) ? 1.0f : (m == 3) ? 1.5f :\n"
    "         (m == 4) ? 2.0f : (m == 5) ? 3.0f : (m == 6) ? 4.0f : 6.0f;\n"
    "}\n"
    "__device__ float ue4m3(u8 b) {\n"
    "  u32 e = (b >> 3) & 15u, m = b & 7u;\n"
    "  int k = (int)e - 7;\n"
    "  float p = 1.0f;\n"
    "  if (k >= 0) { for (int i = 0; i < k; ++i) p *= 2.0f; }\n"
    "  else { for (int i = 0; i < -k; ++i) p *= 0.5f; }\n"
    "  float mag = (e == 0u) ? ((float)m * 0.125f * 0.015625f) : ((1.0f + (float)m * 0.125f) * p);\n"
    "  return (b & 0x80u) ? -mag : mag;\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                     const float * __restrict__ x, float * __restrict__ y,\n"
    "                                     int rows, int cols, float ts) {\n"
    "  extern __shared__ float smem[];\n"
    "  float * tile = smem;                 // NV4_TILE floats of the activation vector\n"
    "  float * tab = smem + NV4_TILE;       // the sixteen E2M1 magnitudes\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int)threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const int r = blockIdx.x * warps + warp;\n"
    "  const bool active = r < rows;\n"
    // Clamped rather than left past the end: an idle warp still must not form an out-of-range address.
    "  const int rr = active ? r : 0;\n"
    "  const u8 * row = codes + (long long)rr * (cols >> 1);\n"
    "  const u8 * srow = scales + (long long)rr * groups;\n"
    "  float acc = 0.0f;\n"
    "  for (int base = 0; base < cols; base += NV4_TILE) {\n"
    "    const int n = (cols - base < NV4_TILE) ? (cols - base) : NV4_TILE;\n"
    "    for (int i = threadIdx.x; i < n; i += blockDim.x) tile[i] = x[base + i];\n"
    "    __syncthreads();\n"
    "    if (active) {\n"
    "      const int g0 = base >> 4;\n"
    "      const int g1 = (base + n) >> 4;\n"
    "      for (int g = g0 + lane; g < g1; g += 32) {\n"
    "        const u32 * cg = (const u32 *)(row + ((long long)g << 3));\n"
    "        const float * xb = tile + (g << 4) - base;\n"
    // Four 16-byte shared loads into registers rather than sixteen 4-byte ones, and the sixteen values
    // a group needs arrive as float4s. `xb` is 64-byte aligned: a group is sixteen floats and the tile
    // starts at a multiple of the tile size.
    "        const float4 * xv = (const float4 *)xb;\n"
    "        float xs[16];\n"
    "        #pragma unroll\n"
    "        for (int k = 0; k < 4; ++k) {\n"
    "          float4 v = xv[k];\n"
    "          xs[4 * k + 0] = v.x; xs[4 * k + 1] = v.y; xs[4 * k + 2] = v.z; xs[4 * k + 3] = v.w;\n"
    "        }\n"
    "        float s = 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int i = 0; i < 8; ++i) {\n"
    "          const int pi = 2 * (i & 3) + (i >> 2);\n"
    "        u32 w = cg[pi >> 2];\n"
    "          u8 byte = (u8)((w >> ((pi & 3) << 3)) & 0xffu);\n"
    "          s += tab[byte & 0x0fu] * xs[2 * i] + tab[byte >> 4] * xs[2 * i + 1];\n"
    "        }\n"
    "        acc += (ue4m3(srow[g]) * ts) * s;\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "  }\n"
    "  if (active) {\n"
    "    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "    if (lane == 0) y[r] = acc;\n"
    "  }\n"
    "}\n"
    "// --- R rows to a lane ----------------------------------------------------------------------------\n"
    "// The one-column kernel gives a warp one row and a lane one group of that row, so the codes of a\n"
    "// warp arrive as 256 contiguous bytes -- coalesced, and still only 1.03 TB/s against the 1.69 the\n"
    "// same bytes stream at in `read_bench`. The activation side is why: a lane re-reads sixteen floats\n"
    "// of the tile for every eight bytes of codes it consumes, sixteen times the tile traffic the codes\n"
    "// need, and the tile read is 37 of the 179 us. Giving a lane R rows at the same column offset makes\n"
    "// one sixteen-float read serve R rows, so the tile traffic per code byte falls by R, while each row\n"
    "// still arrives as a warp-wide 256-byte run -- coalescing and reuse pull in opposite directions here\n"
    "// and this is the mapping where they do not.\n"
    "template <int R>\n"
    "__device__ __forceinline__ void gemv_r_body(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                            const float * __restrict__ x, float * __restrict__ y,\n"
    "                                            int rows, int cols, float ts) {\n"
    "  __shared__ float tab[16];\n"
    "  if (threadIdx.x < 16) {\n"
    "    const int nib = (int) threadIdx.x;\n"
    "    const float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long hc = cols >> 1;\n"
    "  const int r0 = (blockIdx.x * warps + warp) * R;\n"
    "  float acc[R];\n"
    "  #pragma unroll\n"
    "  for (int j = 0; j < R; ++j) acc[j] = 0.0f;\n"
    "  for (int g = lane; g < groups; g += 32) {\n"
    "    // One group of activations, sixteen floats, read as four float4s: it is what the codes of all R\n"
    "    // rows are multiplied by, and x is small enough to be served from the cache rather than a tile.\n"
    "    const float4 * xv = (const float4 *) (x + ((long long) g << 4));\n"
    "    const float4 a = xv[0];\n"
    "    const float4 b = xv[1];\n"
    "    const float4 c = xv[2];\n"
    "    const float4 d = xv[3];\n"
    "    float xs[16];\n"
    "    xs[0] = a.x; xs[1] = a.y; xs[2] = a.z; xs[3] = a.w;\n"
    "    xs[4] = b.x; xs[5] = b.y; xs[6] = b.z; xs[7] = b.w;\n"
    "    xs[8] = c.x; xs[9] = c.y; xs[10] = c.z; xs[11] = c.w;\n"
    "    xs[12] = d.x; xs[13] = d.y; xs[14] = d.z; xs[15] = d.w;\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < R; ++j) {\n"
    "      const int r = r0 + j;\n"
    "      if (r < rows) {\n"
    "        const u8 * row = codes + (long long) r * hc;\n"
    "        const u32 * cg = (const u32 *) (row + ((long long) g << 3));\n"
    "        const u32 w0 = cg[0];\n"
    "        const u32 w1 = cg[1];\n"
    "        float s = 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int i = 0; i < 4; ++i) {\n"
    "          const u8 by = (u8) ((((i >> 1) ? w1 : w0) >> (((i & 1) ? 2 : 0) << 3)) & 0xffu);\n"
    "          s += tab[by & 0x0fu] * xs[2 * i] + tab[by >> 4] * xs[2 * i + 1];\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (int i = 0; i < 4; ++i) {\n"
    "          const u8 by = (u8) ((((i >> 1) ? w1 : w0) >> (((i & 1) ? 3 : 1) << 3)) & 0xffu);\n"
    "          s += tab[by & 0x0fu] * xs[8 + 2 * i] + tab[by >> 4] * xs[9 + 2 * i];\n"
    "        }\n"
    "        acc[j] += (ue4m3(scales[(long long) r * groups + g]) * ts) * s;\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int j = 0; j < R; ++j) {\n"
    "    float v = acc[j];\n"
    "    #pragma unroll\n"
    "    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);\n"
    "    if (lane == 0 && r0 + j < rows) y[r0 + j] = v;\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4_r2(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                         const float * __restrict__ x, float * __restrict__ y,\n"
    "                                         int rows, int cols, float ts) {\n"
    "  gemv_r_body<2>(codes, scales, x, y, rows, cols, ts);\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4_r4(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                         const float * __restrict__ x, float * __restrict__ y,\n"
    "                                         int rows, int cols, float ts) {\n"
    "  gemv_r_body<4>(codes, scales, x, y, rows, cols, ts);\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4_r8(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                         const float * __restrict__ x, float * __restrict__ y,\n"
    "                                         int rows, int cols, float ts) {\n"
    "  gemv_r_body<8>(codes, scales, x, y, rows, cols, ts);\n"
    "}\n"
    "// --- k columns, tiled, R rows to a lane, the dequant shared ---------------------------------------\n"
    "// Per code byte a lane spends 64 bytes of activations at one column and one row, and that ratio with\n"
    "// k columns and R rows to a lane is 8k/R. Tiling the activations alone did not pay: k=8 measured\n"
    "// 896 us against 181 for one column, 4.95 passes, because the dequant was still per column -- sixteen\n"
    "// table lookups a weight a column. The row is dequantised once here, into sixteen registers a row, and\n"
    "// each column then costs sixteen reads and sixteen FMAs against values already held. That is the\n"
    "// difference between 109 + k*(33+74) and 109 + 33 + k*74: at k=8, 896 now against ~250.\n"
    "#define KT_BK_FLOATS 8192\n"
    "template <int R>\n"
    "__device__ __forceinline__ void gemv_kt_body(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                             const float * __restrict__ x, float * __restrict__ y,\n"
    "                                             int rows, int cols, int k, float ts) {\n"
    "  extern __shared__ float smem[];\n"
    "  float * tab = smem;\n"
    "  float * tile = smem + 16;\n"
    "  if (threadIdx.x < 16) {\n"
    "    const int nib = (int) threadIdx.x;\n"
    "    const float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long hc = cols >> 1;\n"
    "  // A tile holds this many groups of every column, so the tile is KT_BK_FLOATS whatever k is.\n"
    "  const int bk = KT_BK_FLOATS / (16 * k);\n"
    "  const int r0 = (blockIdx.x * warps + warp) * R;\n"
    "  float acc[R][8];\n"
    "  #pragma unroll\n"
    "  for (int j = 0; j < R; ++j) {\n"
    "    #pragma unroll\n"
    "    for (int c = 0; c < 8; ++c) acc[j][c] = 0.0f;\n"
    "  }\n"
    "  for (int base = 0; base < groups; base += bk) {\n"
    "    const int n = (groups - base < bk) ? (groups - base) : bk;\n"
    "    const int n16 = n << 4;\n"
    "    for (int c = 0; c < k; ++c) {\n"
    "      const float * src = x + (long long) c * cols + (long long) (base << 4);\n"
    "      float * dst = tile + c * (bk << 4);\n"
    "      for (int i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];\n"
    "    }\n"
    "    __syncthreads();\n"
    "    for (int gg = lane; gg < n; gg += 32) {\n"
    "      const int g = base + gg;\n"
    "      // One read of R rows' codes at this group, dequantised once into registers.\n"
    "      float sc[R];\n"
    "      float dq[R][16];\n"
    "      #pragma unroll\n"
    "      for (int j = 0; j < R; ++j) {\n"
    "        const int r = r0 + j;\n"
    "        const int rr = (r < rows) ? r : 0;\n"
    "        const u32 * cg = (const u32 *) (codes + (long long) rr * hc + ((long long) g << 3));\n"
    "        const u32 w0 = cg[0];\n"
    "        const u32 w1 = cg[1];\n"
    "        sc[j] = (r < rows) ? (ue4m3(scales[(long long) r * groups + g]) * ts) : 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int i = 0; i < 4; ++i) {\n"
    "          const u8 by = (u8) ((((i >> 1) ? w1 : w0) >> (((i & 1) ? 2 : 0) << 3)) & 0xffu);\n"
    "          dq[j][2 * i] = tab[by & 0x0fu];\n"
    "          dq[j][2 * i + 1] = tab[by >> 4];\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (int i = 0; i < 4; ++i) {\n"
    "          const u8 by = (u8) ((((i >> 1) ? w1 : w0) >> (((i & 1) ? 3 : 1) << 3)) & 0xffu);\n"
    "          dq[j][8 + 2 * i] = tab[by & 0x0fu];\n"
    "          dq[j][9 + 2 * i] = tab[by >> 4];\n"
    "        }\n"
    "      }\n"
    "      // And now each column is sixteen activations against sixteen values already in registers.\n"
    "      #pragma unroll\n"
    "      for (int c = 0; c < 8; ++c) {\n"
    "        if (c < k) {\n"
    "          const float4 * xv = (const float4 *) (tile + c * (bk << 4) + gg * 16);\n"
    "          const float4 a0 = xv[0];\n"
    "          const float4 a1 = xv[1];\n"
    "          const float4 a2 = xv[2];\n"
    "          const float4 a3 = xv[3];\n"
    "          float xs[16];\n"
    "          xs[0] = a0.x; xs[1] = a0.y; xs[2] = a0.z; xs[3] = a0.w;\n"
    "          xs[4] = a1.x; xs[5] = a1.y; xs[6] = a1.z; xs[7] = a1.w;\n"
    "          xs[8] = a2.x; xs[9] = a2.y; xs[10] = a2.z; xs[11] = a2.w;\n"
    "          xs[12] = a3.x; xs[13] = a3.y; xs[14] = a3.z; xs[15] = a3.w;\n"
    "          #pragma unroll\n"
    "          for (int j = 0; j < R; ++j) {\n"
    "            float s = 0.0f;\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < 16; ++i) s += dq[j][i] * xs[i];\n"
    "            acc[j][c] += sc[j] * s;\n"
    "          }\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int j = 0; j < R; ++j) {\n"
    "    if (r0 + j < rows) {\n"
    "      #pragma unroll\n"
    "      for (int c = 0; c < 8; ++c) {\n"
    "        if (c < k) {\n"
    "          float v = acc[j][c];\n"
    "          #pragma unroll\n"
    "          for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);\n"
    "          if (lane == 0) y[(long long) (r0 + j) * k + c] = v;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4_kt(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                         const float * __restrict__ x, float * __restrict__ y,\n"
    "                                         int rows, int cols, int k, float ts) {\n"
    "  gemv_kt_body<4>(codes, scales, x, y, rows, cols, k, ts);\n"
    "}\n"
    "// --- several activations against one weight read ------------------------------------------------\n"
    "// `y[r*k + j] = dequant(codes row r) * x[:, j] * ts`, with `x` column-major at `x[j*cols + c]`. The codes\n"
    "// are read once for all k columns, which is the whole claim: a decode pass that has k tokens to place --\n"
    "// a prompt, or a speculative draft being verified -- should cost one pass over the weights, not k.\n"
    "//\n"
    "// The lane mapping is the one-column kernel's, because coalescing decides it: a warp's lanes take\n"
    "// consecutive groups of one row, so the codes arrive as one contiguous read. That forces the activation\n"
    "// slice to differ per lane, so the activation traffic scales with k, and measured on 16384 x 19968 it\n"
    "// is what caps this: one column 246 us, two 370, four 637, eight 1155 -- 144 us a column at k=8 against\n"
    "// 179 for the one-column kernel, so eight columns buy 1.24x and not 8x.\n"
    "//\n"
    "// The arithmetic of why: a block holds sixteen rows, which is 160 KB of codes, against k * cols * 4\n"
    "// bytes of activations -- 640 KB at k=8. The activations are four times the weights the block is trying\n"
    "// to amortise. What fixes it is a tile with far more rows to a block, so one copy of the shared\n"
    "// activation tile is used against all of them: at 64 rows the k=8 tile is level with the codes, at 256 it\n"
    "// is a quarter. Sixteen rows was the right answer only for k=1, where the activations were a seventh of\n"
    "// the codes -- which is why all four single-column variants of gemv_nvfp4 lost. That tile is also where\n"
    "// the tensor cores belong, so it is one piece of work, not two.\n"
    "extern \"C\" __global__ void gemv_nvfp4_k(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                        const float * __restrict__ x, float * __restrict__ y,\n"
    "                                        int rows, int cols, int k, float ts) {\n"
    "  extern __shared__ float smem[];\n"
    "  float * tile = smem;                          // NV4_KMAX * NV4_KTILE floats\n"
    "  float * tab = smem + NV4_KMAX * NV4_KTILE;    // the sixteen E2M1 magnitudes\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int)threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const int r = blockIdx.x * warps + warp;\n"
    "  const bool active = r < rows;\n"
    "  const int rr = active ? r : 0;\n"
    "  const u8 * row = codes + (long long)rr * (cols >> 1);\n"
    "  const u8 * srow = scales + (long long)rr * groups;\n"
    "  float acc[NV4_KMAX];\n"
    "  #pragma unroll\n"
    "  for (int j = 0; j < NV4_KMAX; ++j) acc[j] = 0.0f;\n"
    "  for (int base = 0; base < cols; base += NV4_KTILE) {\n"
    "    const int n = (cols - base < NV4_KTILE) ? (cols - base) : NV4_KTILE;\n"
    "    for (int j = 0; j < k; ++j) {\n"
    "      const float * src = x + (long long)j * cols + base;\n"
    "      float * dst = tile + j * NV4_KTILE;\n"
    "      for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];\n"
    "    }\n"
    "    __syncthreads();\n"
    "    if (active) {\n"
    "      const int g0 = base >> 4;\n"
    "      const int g1 = (base + n) >> 4;\n"
    "      for (int g = g0 + lane; g < g1; g += 32) {\n"
    "        const uint2 c = *(const uint2 *)(row + ((long long)g << 3));\n"
    "        const u32 wr[2] = {c.x, c.y};\n"
    "        const float sc = ue4m3(srow[g]) * ts;\n"
    "        #pragma unroll\n"
    "        for (int j = 0; j < NV4_KMAX; ++j) {\n"
    "          if (j >= k) continue;\n"
    "          const float4 * xv = (const float4 *)(tile + j * NV4_KTILE + ((g << 4) - base));\n"
    "          float xs[16];\n"
    "          #pragma unroll\n"
    "          for (int q = 0; q < 4; ++q) {\n"
    "            const float4 v = xv[q];\n"
    "            xs[4 * q + 0] = v.x; xs[4 * q + 1] = v.y; xs[4 * q + 2] = v.z; xs[4 * q + 3] = v.w;\n"
    "          }\n"
    "          float s = 0.0f;\n"
    "          #pragma unroll\n"
    "          for (int i = 0; i < 8; ++i) {\n"
    "            const int pi = 2 * (i & 3) + (i >> 2);\n"
    "            const u8 byte = (u8)((wr[pi >> 2] >> ((pi & 3) << 3)) & 0xffu);\n"
    "            s += tab[byte & 0x0fu] * xs[2 * i] + tab[byte >> 4] * xs[2 * i + 1];\n"
    "          }\n"
    "          acc[j] += sc * s;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "  }\n"
    "  if (active) {\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < NV4_KMAX; ++j) {\n"
    "      if (j >= k) continue;\n"
    "      float a = acc[j];\n"
    "      for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);\n"
    "      if (lane == 0) y[(long long)r * k + j] = a;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "// A diagnostic, not a product: the one-column kernel with the activation tile removed, so the only thing\n"
    "// left is the code read. Everything else is identical -- same rows, same warps, same group loop, same\n"
    "// arithmetic -- so the difference from `gemv_nvfp4` is the activations and nothing else.\n"
    "//\n"
    "// It exists because two measurements disagreed with the traffic model: more rows a block should have cut\n"
    "// the activation traffic four-fold and instead lost 16%. Measured on 16384 x 19968, 184 MB:\n"
    "//   gemv_nvfp4, as it stands                                179 us  1.03 TB/s\n"
    "//   this probe, same loop with no activation tile           142 us  1.30 TB/s\n"
    "//   the same probe reading sixteen bytes a lane             142 us  (no change)\n"
    "//   the same probe computing E2M1 instead of looking it up  259 us  (much worse)\n"
    "// read_bench streams the same 184 MB at 1.69 TB/s, so the tile is 19% of the gap and the rest is in the\n"
    "// code read itself -- the eight-byte load width is not it and the table is not it. What is left is the\n"
    "// scale byte: a warp reads four sectors of codes and two of scales for every 512 bytes, and 1.69 * 4/6\n"
    "// is 1.13, near enough to what the probe gets to be the next thing to attack.\n"
    "//\n"
    "// It computes a wrong answer on purpose and is never called by the engine.\n"
    "extern \"C\" __global__ void gemv_nvfp4_probe(const u8 * __restrict__ codes, const u8 * __restrict__ scales,\n"
    "                                            const float * __restrict__ x, float * __restrict__ y,\n"
    "                                            int rows, int cols, float ts) {\n"
    "  __shared__ float tab[16];\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int)threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const int r = blockIdx.x * warps + warp;\n"
    "  const bool active = r < rows;\n"
    "  const int rr = active ? r : 0;\n"
    "  const u8 * row = codes + (long long)rr * (cols >> 1);\n"
    "  const u8 * srow = scales + (long long)rr * groups;\n"
    "  // One activation value, read once, standing in for the 16 a group really needs.\n"
    "  const float xone = x[lane & 15];\n"
    "  float acc = 0.0f;\n"
    "  if (active) {\n"
    "    for (int g = 2 * lane; g + 1 < groups; g += 64) {\n"
    "      const uint4 c = *(const uint4 *)(row + ((long long)g << 3));\n"
    "      const u32 wa[2] = {c.x, c.y};\n"
    "      const u32 wb[2] = {c.z, c.w};\n"
    "      float s0 = 0.0f;\n"
    "      float s1 = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const int pi = 2 * (i & 3) + (i >> 2);\n"
    "        const u8 ba = (u8)((wa[pi >> 2] >> ((pi & 3) << 3)) & 0xffu);\n"
    "        const u8 bb = (u8)((wb[pi >> 2] >> ((pi & 3) << 3)) & 0xffu);\n"
    "        s0 += tab[ba & 0x0fu] * xone + tab[ba >> 4] * xone;\n"
    "        s1 += tab[bb & 0x0fu] * xone + tab[bb >> 4] * xone;\n"
    "      }\n"
    "      const u16 sc = *(const u16 *)(srow + g);\n"
    "      acc += (ue4m3((u8)(sc & 0xffu)) * ts) * s0;\n"
    "      acc += (ue4m3((u8)(sc >> 8)) * ts) * s1;\n"
    "    }\n"
    "  }\n"
    "  if (active) {\n"
    "    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "    if (lane == 0) y[r] = acc;\n"
    "  }\n"
    "}\n"
    // What the card can stream at all, so the GEMV has something honest to be measured against: sixteen
    // bytes a thread per step, XORed so nothing is optimised away, and the result only stored when an
    // impossible condition holds.
    "extern \"C\" __global__ void read_bench(const uint4 * src, float * out, long long n) {\n"
    "  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
    "  const long long stride = (long long)gridDim.x * blockDim.x;\n"
    "  unsigned acc = 0u;\n"
    "  for (; i < n; i += stride) {\n"
    "    uint4 v = src[i];\n"
    "    acc ^= v.x ^ v.y ^ v.z ^ v.w;\n"
    "  }\n"
    "  if (acc == 0xffffffffu) out[0] = 1.0f;\n"
    "}\n"

    "// ------------------------------------------------------------------------------------------------\n"
    "// The KV cache. Keys and values live on the card as int8 cells with one scale a head and a part:\n"
    "// 512 bytes a position for two KV heads of 128 values each, plus sixteen bytes of scales. fp16\n"
    "// would be 1 KiB and does not fit four lanes of 262144 next to the weights; int8 is 7.3 GB and does.\n"
    "//\n"
    "// The quantisation is per head rather than per group because the weightless QK norm has already\n"
    "// bounded each head's range, so the scale is the head's own absmax/127 and there is nothing left for\n"
    "// a group to track that a head does not.\n"
    "//\n"
    "// `kv_attn` is split over position groups: a group is one block of sixteen warps, one warp a query\n"
    "// head, and each warp keeps its own running max, denominator and accumulator across the chunk, so\n"
    "// the sixteen query heads sharing a KV head read that head's cells once between them.\n"
    "#define KVC_DIM 128\n"
    "#define KVC_KVHEADS 2\n"
    "#define KVC_QPERKV 16\n"
    "#define KVC_CHUNK 512\n"
    "__device__ long long g_kv_f32acc = 0;\n"
    "// vibe/attn-prec BLOOD_ATTN_F32: 0 (default) selects the shipped fast __expf /\n"
    "// ex2.approx.ftz path byte-identically; 1 selects the accurate libdevice expf.\n"
    "#define KV_EXP(x) (g_kv_f32acc ? expf(x) : __expf(x))\n"
    "extern \"C\" __global__ void kv_set_f32acc(long long v) { g_kv_f32acc = v; }\n"
    "\n"
    "// fmaxf drops NaN, but the quantiser's safety gate below depends on seeing it. Both reductions\n"
    "// therefore keep a NaN operand as a deterministic quiet NaN instead of discarding it.\n"
    "__device__ __forceinline__ float kv_nan_max(float a, float b) {\n"
    "  return (a != a || b != b) ? __int_as_float(0x7fc00000) : fmaxf(a, b);\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(128) void kv_put(signed char * __restrict__ cells,\n"
    "                                  float * __restrict__ scales,\n"
    "                                  const float * __restrict__ kv, long long pos, long long cap, long long fp4) {\n"
    "  // 128 threads exactly: tile[t] and red[t >> 5] are in range only for t < 128, and a wider block\n"
    "  // would read past tile and write past red without a word of complaint.\n"
    "  if (blockDim.x != 128) return;\n"
    "  __shared__ float tile[512];\n"
    "  __shared__ float red[4];\n"
    "  const int t = threadIdx.x;\n"
    "  const long long slot = pos % cap;\n"
    "  for (int i = t; i < 512; i += blockDim.x) tile[i] = kv[i];\n"
    "  __syncthreads();\n"
    "  if (fp4 == 1) { kv4_put_cell(tile, cells, scales, slot, t); return; }\n"
    "  // vibe/attn-prec BLOOD_KV_I16: fmt 2 stores int16 cells (1024 B a position, the\n"
    "  // same 4 f32 scales a position), absmax/32767 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 2) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 32767.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 32767.0f / m) : 0.0f;\n"
    "      q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "      q = fminf(fmaxf(q, -32767.0f), 32767.0f);\n"
    "      ((short *) cells)[slot * 512 + g * KVC_DIM + t] = (short) (int) q;\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  // vibe/kv-fp8 BLOOD_KV_FP8=1: fmt 3 stores E4M3 cells (512 B a position, the same 4 f32\n"
    "  // scales a position), absmax/448 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 3) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 448.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 448.0f / m) : 0.0f;\n"
    "      q = fminf(fmaxf(q, -448.0f), 448.0f);\n"
    "      ((unsigned char *) cells)[slot * 512 + g * KVC_DIM + t] = kv8_code(q);\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  for (int g = 0; g < 4; ++g) {\n"
    "    const float v = tile[g * KVC_DIM + t];\n"
    "    float m = fabsf(v);\n"
    "    for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "    if ((t & 31) == 0) red[t >> 5] = m;\n"
    "    __syncthreads();\n"
    "    m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "    const float s = m / 127.0f;\n"
    "    if (t == 0) scales[slot * 4 + g] = s;\n"
    "    // Multiply by 127 and divide by the absmax rather than multiply by a reciprocal: the\n"
    "    // reciprocal of a third is not a third in binary, and the error lands exactly on the\n"
    "    // half-integer ties this quantiser must round anyway. Ties go away from zero, which is a\n"
    "    // rule an independent implementation can reproduce.\n"
    "    // NaN safety gate: m > 0.0f is false when m is NaN, so q stays finite here and\n"
    "    // no NaN ever reaches the rounding, clamp, or (int) cast below. Do not rewrite this\n"
    "    // as m != 0.0f.\n"
    "    float q = (m > 0.0f) ? (v * 127.0f / m) : 0.0f;\n"
    "    q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "    q = fminf(fmaxf(q, -127.0f), 127.0f);\n"
    "    cells[slot * 512 + g * KVC_DIM + t] = (signed char)(int) q;\n"
    "    __syncthreads();\n"
    "  }\n"
    "}\n"
    "\n"
    "// One block a (position group, KV head). Warp `w` owns query head `kvh * 16 + w`, keeps its own\n"
    "// running state, and writes one partial: the running max, the denominator, and the 128 sums of\n"
    "// value cells weighted by their exponentials.\n"
    "// The four lanes' KV writes as one launch (8.52): the same 128-thread body as `kv_put`, a\n"
    "// block a lane, positions still host arguments. Bit-identical to the four separate calls\n"
    "// because nothing inside a block moves: the lane selects its cells, scales and kv buffer,\n"
    "// and the arithmetic is `kv_put`'s own.\n"
    "extern \"C\" __global__ __launch_bounds__(128) void kv_put_l4(\n"
    "    signed char * __restrict__ cells0, signed char * __restrict__ cells1,\n"
    "    signed char * __restrict__ cells2, signed char * __restrict__ cells3,\n"
    "    float * __restrict__ scales0, float * __restrict__ scales1,\n"
    "    float * __restrict__ scales2, float * __restrict__ scales3,\n"
    "    const float * __restrict__ kv0, const float * __restrict__ kv1,\n"
    "    const float * __restrict__ kv2, const float * __restrict__ kv3,\n"
    "    long long p0, long long p1, long long p2, long long p3, long long cap, long long fp4) {\n"
    "  if (blockDim.x != 128) return;\n"
    "  const int lane = blockIdx.x;\n"
    "  signed char * cells = (lane == 0) ? cells0 : (lane == 1) ? cells1\n"
    "                : (lane == 2) ? cells2 : cells3;\n"
    "  float * scales = (lane == 0) ? scales0 : (lane == 1) ? scales1\n"
    "              : (lane == 2) ? scales2 : scales3;\n"
    "  const float * kv = (lane == 0) ? kv0 : (lane == 1) ? kv1\n"
    "              : (lane == 2) ? kv2 : kv3;\n"
    "  const long long pos = (lane == 0) ? p0 : (lane == 1) ? p1\n"
    "              : (lane == 2) ? p2 : p3;\n"
    "  __shared__ float tile[512];\n"
    "  __shared__ float red[4];\n"
    "  const int t = threadIdx.x;\n"
    "  const long long slot = pos % cap;\n"
    "  for (int i = t; i < 512; i += blockDim.x) tile[i] = kv[i];\n"
    "  __syncthreads();\n"
    "  if (fp4 == 1) { kv4_put_cell(tile, cells, scales, slot, t); return; }\n"
    "  // vibe/attn-prec BLOOD_KV_I16: fmt 2 stores int16 cells (1024 B a position, the\n"
    "  // same 4 f32 scales a position), absmax/32767 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 2) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 32767.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 32767.0f / m) : 0.0f;\n"
    "      q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "      q = fminf(fmaxf(q, -32767.0f), 32767.0f);\n"
    "      ((short *) cells)[slot * 512 + g * KVC_DIM + t] = (short) (int) q;\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  // vibe/kv-fp8 BLOOD_KV_FP8=1: fmt 3 stores E4M3 cells (512 B a position, the same 4 f32\n"
    "  // scales a position), absmax/448 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 3) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 448.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 448.0f / m) : 0.0f;\n"
    "      q = fminf(fmaxf(q, -448.0f), 448.0f);\n"
    "      ((unsigned char *) cells)[slot * 512 + g * KVC_DIM + t] = kv8_code(q);\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  for (int g = 0; g < 4; ++g) {\n"
    "    const float v = tile[g * KVC_DIM + t];\n"
    "    float m = fabsf(v);\n"
    "    for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "    if ((t & 31) == 0) red[t >> 5] = m;\n"
    "    __syncthreads();\n"
    "    m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "    const float s = m / 127.0f;\n"
    "    if (t == 0) scales[slot * 4 + g] = s;\n"
    "    float q = (m > 0.0f) ? (v * 127.0f / m) : 0.0f;\n"
    "    q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "    q = fminf(fmaxf(q, -127.0f), 127.0f);\n"
    "    cells[slot * 512 + g * KVC_DIM + t] = (signed char)(int) q;\n"
    "    __syncthreads();\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(128) void kv_put_l4_pos(\n"
    "    signed char * __restrict__ cells0, signed char * __restrict__ cells1,\n"
    "    signed char * __restrict__ cells2, signed char * __restrict__ cells3,\n"
    "    float * __restrict__ scales0, float * __restrict__ scales1,\n"
    "    float * __restrict__ scales2, float * __restrict__ scales3,\n"
    "    const float * __restrict__ kv0, const float * __restrict__ kv1,\n"
    "    const float * __restrict__ kv2, const float * __restrict__ kv3,\n"
    "    const long long * __restrict__ npos_tab, long long cap, long long fp4) {\n"
    "  if (blockDim.x != 128) return;\n"
    "  const int lane = blockIdx.x;\n"
    "  signed char * cells = (lane == 0) ? cells0 : (lane == 1) ? cells1\n"
    "                : (lane == 2) ? cells2 : cells3;\n"
    "  float * scales = (lane == 0) ? scales0 : (lane == 1) ? scales1\n"
    "              : (lane == 2) ? scales2 : scales3;\n"
    "  const float * kv = (lane == 0) ? kv0 : (lane == 1) ? kv1\n"
    "              : (lane == 2) ? kv2 : kv3;\n"
    "  // The table carries the span, the attention value; the write position is the\n"
    "  // span minus one, the put value, so one table serves every pos form.\n"
    "  const long long pos = npos_tab[lane] - 1;\n"
    "  __shared__ float tile[512];\n"
    "  __shared__ float red[4];\n"
    "  const int t = threadIdx.x;\n"
    "  const long long slot = pos % cap;\n"
    "  for (int i = t; i < 512; i += blockDim.x) tile[i] = kv[i];\n"
    "  __syncthreads();\n"
    "  if (fp4 == 1) { kv4_put_cell(tile, cells, scales, slot, t); return; }\n"
    "  // vibe/attn-prec BLOOD_KV_I16: fmt 2 stores int16 cells (1024 B a position, the\n"
    "  // same 4 f32 scales a position), absmax/32767 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 2) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 32767.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 32767.0f / m) : 0.0f;\n"
    "      q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "      q = fminf(fmaxf(q, -32767.0f), 32767.0f);\n"
    "      ((short *) cells)[slot * 512 + g * KVC_DIM + t] = (short) (int) q;\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  // vibe/kv-fp8 BLOOD_KV_FP8=1: fmt 3 stores E4M3 cells (512 B a position, the same 4 f32\n"
    "  // scales a position), absmax/448 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 3) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 448.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 448.0f / m) : 0.0f;\n"
    "      q = fminf(fmaxf(q, -448.0f), 448.0f);\n"
    "      ((unsigned char *) cells)[slot * 512 + g * KVC_DIM + t] = kv8_code(q);\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  for (int g = 0; g < 4; ++g) {\n"
    "    const float v = tile[g * KVC_DIM + t];\n"
    "    float m = fabsf(v);\n"
    "    for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "    if ((t & 31) == 0) red[t >> 5] = m;\n"
    "    __syncthreads();\n"
    "    m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "    const float s = m / 127.0f;\n"
    "    if (t == 0) scales[slot * 4 + g] = s;\n"
    "    float q = (m > 0.0f) ? (v * 127.0f / m) : 0.0f;\n"
    "    q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "    q = fminf(fmaxf(q, -127.0f), 127.0f);\n"
    "    cells[slot * 512 + g * KVC_DIM + t] = (signed char)(int) q;\n"
    "    __syncthreads();\n"
    "  }\n"
    "}\n"
    "\n"
    "// The eight prefill positions' KV writes as one launch (8.70): `kv_put`'s own 128-thread\n"
    "// body a block, blockIdx.x the position. Bit-identical to the eight separate `kv_put`\n"
    "// calls because nothing inside a block moves: the block selects its cell, scale and kv\n"
    "// buffer, and the arithmetic is `kv_put`'s own (its off-by-one ties included). The\n"
    "// positions are host arguments p0..p7, as in `kv_put_l4`, so the launch is a fixed\n"
    "// grid of eight blocks and nothing depends on the span.\n"
    "extern \"C\" __global__ __launch_bounds__(128) void kv_put_b8(\n"
    "    signed char * __restrict__ cells0, signed char * __restrict__ cells1,\n"
    "    signed char * __restrict__ cells2, signed char * __restrict__ cells3,\n"
    "    signed char * __restrict__ cells4, signed char * __restrict__ cells5,\n"
    "    signed char * __restrict__ cells6, signed char * __restrict__ cells7,\n"
    "    float * __restrict__ scales0, float * __restrict__ scales1,\n"
    "    float * __restrict__ scales2, float * __restrict__ scales3,\n"
    "    float * __restrict__ scales4, float * __restrict__ scales5,\n"
    "    float * __restrict__ scales6, float * __restrict__ scales7,\n"
    "    const float * __restrict__ kv0, const float * __restrict__ kv1,\n"
    "    const float * __restrict__ kv2, const float * __restrict__ kv3,\n"
    "    const float * __restrict__ kv4, const float * __restrict__ kv5,\n"
    "    const float * __restrict__ kv6, const float * __restrict__ kv7,\n"
    "    long long p0, long long p1, long long p2, long long p3,\n"
    "    long long p4, long long p5, long long p6, long long p7, long long cap, long long fp4) {\n"
    "  if (blockDim.x != 128) return;\n"
    "  const int b = blockIdx.x;\n"
    "  signed char * cells = (b == 0) ? cells0 : (b == 1) ? cells1 : (b == 2) ? cells2\n"
    "                : (b == 3) ? cells3 : (b == 4) ? cells4 : (b == 5) ? cells5\n"
    "                : (b == 6) ? cells6 : cells7;\n"
    "  float * scales = (b == 0) ? scales0 : (b == 1) ? scales1 : (b == 2) ? scales2\n"
    "              : (b == 3) ? scales3 : (b == 4) ? scales4 : (b == 5) ? scales5\n"
    "              : (b == 6) ? scales6 : scales7;\n"
    "  const float * kv = (b == 0) ? kv0 : (b == 1) ? kv1 : (b == 2) ? kv2\n"
    "              : (b == 3) ? kv3 : (b == 4) ? kv4 : (b == 5) ? kv5\n"
    "              : (b == 6) ? kv6 : kv7;\n"
    "  const long long pos = (b == 0) ? p0 : (b == 1) ? p1 : (b == 2) ? p2\n"
    "              : (b == 3) ? p3 : (b == 4) ? p4 : (b == 5) ? p5\n"
    "              : (b == 6) ? p6 : p7;\n"
    "  __shared__ float tile[512];\n"
    "  __shared__ float red[4];\n"
    "  const int t = threadIdx.x;\n"
    "  const long long slot = pos % cap;\n"
    "  for (int i = t; i < 512; i += blockDim.x) tile[i] = kv[i];\n"
    "  __syncthreads();\n"
    "  if (fp4 == 1) { kv4_put_cell(tile, cells, scales, slot, t); return; }\n"
    "  // vibe/attn-prec BLOOD_KV_I16: fmt 2 stores int16 cells (1024 B a position, the\n"
    "  // same 4 f32 scales a position), absmax/32767 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 2) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 32767.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 32767.0f / m) : 0.0f;\n"
    "      q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "      q = fminf(fmaxf(q, -32767.0f), 32767.0f);\n"
    "      ((short *) cells)[slot * 512 + g * KVC_DIM + t] = (short) (int) q;\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  // vibe/kv-fp8 BLOOD_KV_FP8=1: fmt 3 stores E4M3 cells (512 B a position, the same 4 f32\n"
    "  // scales a position), absmax/448 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 3) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 448.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 448.0f / m) : 0.0f;\n"
    "      q = fminf(fmaxf(q, -448.0f), 448.0f);\n"
    "      ((unsigned char *) cells)[slot * 512 + g * KVC_DIM + t] = kv8_code(q);\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  for (int g = 0; g < 4; ++g) {\n"
    "    const float v = tile[g * KVC_DIM + t];\n"
    "    float m = fabsf(v);\n"
    "    for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "    if ((t & 31) == 0) red[t >> 5] = m;\n"
    "    __syncthreads();\n"
    "    m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "    const float s = m / 127.0f;\n"
    "    if (t == 0) scales[slot * 4 + g] = s;\n"
    "    float q = (m > 0.0f) ? (v * 127.0f / m) : 0.0f;\n"
    "    q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "    q = fminf(fmaxf(q, -127.0f), 127.0f);\n"
    "    cells[slot * 512 + g * KVC_DIM + t] = (signed char)(int) q;\n"
    "    __syncthreads();\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(512) void kv_attn_partial(\n"
    "    const signed char * __restrict__ cells,\n"
    "                                           const float * __restrict__ scales,\n"
    "                                           const float * __restrict__ q0,\n"
    "                                           const float * __restrict__ q1,\n"
    "                                           const float * __restrict__ q2,\n"
    "                                           const float * __restrict__ q3,\n"
    "                                           const float * __restrict__ q4,\n"
    "                                           const float * __restrict__ q5,\n"
    "                                           const float * __restrict__ q6,\n"
    "                                           const float * __restrict__ q7,\n"
    "                                           float * __restrict__ part,\n"
    "                                           long long npos, long long cap, long long groups,\n"
    "                                           long long windowed, long long nbatch, long long fp4) {\n"
    "  // 512 threads: sc has exactly sixteen rows, one a warp, and a narrower block would leave eight\n"
    "  // of the sixteen query heads with no partial at all, which the combine would then fold as zeros.\n"
    "  if (blockDim.x != 512) return;\n"
    "  // A third grid dimension over the positions of one prefill batch: block `b` answers position\n"
    "  // `npos + b - 1` from its own query row, and the batch is the fastest dimension so the blocks\n"
    "  // of eight consecutive positions are dispatched together and meet in the cache.\n"
    "  const int b = blockIdx.x;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int kvh = blockIdx.z;\n"
    "  const int qh = kvh * KVC_QPERKV + warp;\n"
    "  const float * q = (b == 0) ? q0 : (b == 1) ? q1 : (b == 2) ? q2 : (b == 3) ? q3\n"
    "                     : (b == 4) ? q4 : (b == 5) ? q5 : (b == 6) ? q6 : q7;\n"
    "  // One position a block, so a batch of one is the single-position call unchanged.\n"
    "  npos += (long long) b;\n"
    "  const int qbase = lane * 4;\n"
    "\n"
    "  // A windowed layer only reads the last `cap` positions, oldest first around its ring.\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = npos - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > npos) end = npos;\n"
    "\n"
    "  __shared__ float sc[16][KVC_CHUNK];\n"
    "  float * mine = sc[warp];\n"
    "  const float * qrow = q + qh * KVC_DIM;\n"
    "  // Eight lanes a position, four positions a warp: a lane owns sixteen of the 128 key\n"
    "  // dimensions and its eight-lane group is one position, so the reduction is three shuffles\n"
    "  // wide instead of five. Lanes 0..7 read position p0's row, 8..15 the next, and sixteen\n"
    "  // bytes a lane still fills one 128-byte segment, so the loads keep coalescing.\n"
    "  const int psl = lane >> 3;\n"
    "  const int sub = lane & 7;\n"
    "  const int qoff = sub * 16;\n"
    "  const float4 qa = *(const float4 *) (qrow + qoff + 0);\n"
    "  const float4 qb = *(const float4 *) (qrow + qoff + 4);\n"
    "  const float4 qc = *(const float4 *) (qrow + qoff + 8);\n"
    "  const float4 qd = *(const float4 *) (qrow + qoff + 12);\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "\n"
    "  for (long long p0 = begin; p0 < end; p0 += KVC_CHUNK) {\n"
    "    long long p1 = p0 + KVC_CHUNK;\n"
    "    if (p1 > end) p1 = end;\n"
    "    const int np = (int) (p1 - p0);\n"
    "    // Every lane stays in the loop for the shuffles; a lane past `np` reads the chunk's first\n"
    "    // position and its score is discarded, which costs nothing and avoids a partial warp.\n"
    "    const int npad = (np + 31) & ~31;\n"
    "    const long long keep = (windowed != 0) ? (p0 % cap) : p0;\n"
    "    for (int i = 0; i < npad; i += 4) {\n"
    "      const int pi = i + psl;\n"
    "      const long long p = p0 + (pi < np ? pi : 0);\n"
    "      const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "      float dot = 0.0f;\n"
    "      if (fp4 == 1) {\n"
    "        const unsigned long long kb8 = *(const unsigned long long *) (cells + slot * 256 + kvh * 64 + sub * 8);\n"
    "        float d0, d1;\n"
    "        kv4_pair((unsigned) (kb8 & 0xffu), &d0, &d1);\n"
    "        dot = qa.x * d0 + qa.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 8) & 0xffu), &d0, &d1);\n"
    "        dot += qa.z * d0 + qa.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 16) & 0xffu), &d0, &d1);\n"
    "        dot += qb.x * d0 + qb.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 24) & 0xffu), &d0, &d1);\n"
    "        dot += qb.z * d0 + qb.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 32) & 0xffu), &d0, &d1);\n"
    "        dot += qc.x * d0 + qc.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 40) & 0xffu), &d0, &d1);\n"
    "        dot += qc.z * d0 + qc.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 48) & 0xffu), &d0, &d1);\n"
    "        dot += qd.x * d0 + qd.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 56) & 0xffu), &d0, &d1);\n"
    "        dot += qd.z * d0 + qd.w * d1;\n"
    "        dot *= kv4_sval(((const unsigned char *) scales)[slot * 32 + kvh * 16 + sub]);\n"
    "      } else if (fp4 == 2) {\n"
    "        const short * row = (const short *) cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const short4 ka = *(const short4 *) (row + 0);\n"
    "        const short4 kb = *(const short4 *) (row + 4);\n"
    "        const short4 kc = *(const short4 *) (row + 8);\n"
    "        const short4 kd = *(const short4 *) (row + 12);\n"
    "        dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z\n"
    "            + qa.w * (float) ka.w;\n"
    "        dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z\n"
    "             + qb.w * (float) kb.w;\n"
    "        dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z\n"
    "             + qc.w * (float) kc.w;\n"
    "        dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z\n"
    "             + qd.w * (float) kd.w;\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      } else if (fp4 == 3) {\n"
    "        // vibe/kv-fp8: E4M3 cells, 512 B a position and the same scales; decode in place.\n"
    "        const unsigned char * row = (const unsigned char *) cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const uchar4 ka = *(const uchar4 *) (row + 0);\n"
    "        const uchar4 kb = *(const uchar4 *) (row + 4);\n"
    "        const uchar4 kc = *(const uchar4 *) (row + 8);\n"
    "        const uchar4 kd = *(const uchar4 *) (row + 12);\n"
    "        dot = qa.x * kv8_val(ka.x) + qa.y * kv8_val(ka.y) + qa.z * kv8_val(ka.z)\n"
    "            + qa.w * kv8_val(ka.w);\n"
    "        dot += qb.x * kv8_val(kb.x) + qb.y * kv8_val(kb.y) + qb.z * kv8_val(kb.z)\n"
    "             + qb.w * kv8_val(kb.w);\n"
    "        dot += qc.x * kv8_val(kc.x) + qc.y * kv8_val(kc.y) + qc.z * kv8_val(kc.z)\n"
    "             + qc.w * kv8_val(kc.w);\n"
    "        dot += qd.x * kv8_val(kd.x) + qd.y * kv8_val(kd.y) + qd.z * kv8_val(kd.z)\n"
    "             + qd.w * kv8_val(kd.w);\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      } else {\n"
    "        const signed char * row = cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const char4 ka = *(const char4 *) (row + 0);\n"
    "        const char4 kb = *(const char4 *) (row + 4);\n"
    "        const char4 kc = *(const char4 *) (row + 8);\n"
    "        const char4 kd = *(const char4 *) (row + 12);\n"
    "        dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z\n"
    "            + qa.w * (float) ka.w;\n"
    "        dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z\n"
    "             + qb.w * (float) kb.w;\n"
    "        dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z\n"
    "             + qc.w * (float) kc.w;\n"
    "        dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z\n"
    "             + qd.w * (float) kd.w;\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      }\n"
    "      for (int off = 4; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n"
    "      if (sub == 0) mine[pi] = (pi < np) ? dot : -1.0e30f;\n"
    "    }\n"
    "    __syncwarp();\n"
    "    float cm = -1.0e30f;\n"
    "    for (int i = lane; i < npad; i += 32) cm = fmaxf(cm, mine[i]);\n"
    "    for (int off = 16; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, off));\n"
    "    const float mn = fmaxf(m, cm);\n"
    "    const float corr = KV_EXP(m - mn);\n"
    "    l *= corr;\n"
    "    acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;\n"
    "    m = mn;\n"
    "    float sum = 0.0f;\n"
    "    for (int i = lane; i < npad; i += 32) {\n"
    "      const float e = KV_EXP(mine[i] - m);\n"
    "      mine[i] = e;\n"
    "      sum += e;\n"
    "    }\n"
    "    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);\n"
    "    l += sum;\n"
    "    __syncwarp();\n"
    "    // Every lane owns four of the 128 dimensions, so one lane has to walk *every* position for\n"
    "    // those four: striding the positions by lane, as the score loop does, gives each dimension a\n"
    "    // thirty-second of its sum, which is the shape of the bug this line replaces. Four positions\n"
    "    // an iteration, because each is an independent load and a single serial walk leaves the warp\n"
    "    // waiting on one load at a time; a position past the chunk weighs zero and lands nowhere.\n"
    "    for (int i = 0; i < np; i += 4) {\n"
    "      for (int k = 0; k < 4; ++k) {\n"
    "        const int ip = (i + k < np) ? (i + k) : (np - 1);\n"
    "        const long long p = p0 + ip;\n"
    "        const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "        if (fp4 == 1) {\n"
    "          const int sg = qbase >> 4, so = qbase & 15;\n"
    "          const unsigned short vb = *(const unsigned short *) (cells + slot * 256 + 128 + kvh * 64 + sg * 8 + (so >> 1));\n"
    "          const float w = (i + k < np)\n"
    "              ? (mine[ip] * kv4_sval(((const unsigned char *) scales)[slot * 32 + kvh * 16 + 8 + sg])) : 0.0f;\n"
    "          float v0, v1, v2, v3;\n"
    "          kv4_pair((unsigned) (vb & 0xffu), &v0, &v1);\n"
    "          kv4_pair((unsigned) ((vb >> 8) & 0xffu), &v2, &v3);\n"
    "          acc0 += w * v0;\n"
    "          acc1 += w * v1;\n"
    "          acc2 += w * v2;\n"
    "          acc3 += w * v3;\n"
    "        } else if (fp4 == 2) {\n"
    "          const short * row = (const short *) cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const short4 pv = *(const short4 *) (row + qbase);\n"
    "          acc0 += w * (float) pv.x;\n"
    "          acc1 += w * (float) pv.y;\n"
    "          acc2 += w * (float) pv.z;\n"
    "          acc3 += w * (float) pv.w;\n"
    "        } else if (fp4 == 3) {\n"
    "          const unsigned char * row = (const unsigned char *) cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const uchar4 pv = *(const uchar4 *) (row + qbase);\n"
    "          acc0 += w * kv8_val(pv.x);\n"
    "          acc1 += w * kv8_val(pv.y);\n"
    "          acc2 += w * kv8_val(pv.z);\n"
    "          acc3 += w * kv8_val(pv.w);\n"
    "        } else {\n"
    "          const signed char * row = cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const char4 pv = *(const char4 *) (row + qbase);\n"
    "          acc0 += w * (float) pv.x;\n"
    "          acc1 += w * (float) pv.y;\n"
    "          acc2 += w * (float) pv.z;\n"
    "          acc3 += w * (float) pv.w;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncwarp();\n"
    "    (void) keep;\n"
    "  }\n"
    "\n"
    "  float * out = part + (((long long) b * 32 + qh) * groups + grp) * (KVC_DIM + 2);\n"
    "  if (lane == 0) {\n"
    "    out[0] = m;\n"
    "    out[1] = l;\n"
    "  }\n"
    "  out[2 + qbase + 0] = acc0;\n"
    "  out[2 + qbase + 1] = acc1;\n"
    "  out[2 + qbase + 2] = acc2;\n"
    "  out[2 + qbase + 3] = acc3;\n"
    "}\n"
    "\n"
    "// Folds the group partials of one query head: the largest max wins, every group's denominator and\n"
    "// sums are rescaled by its distance from it, and the sums are divided by the total.\n"
    "extern \"C\" __global__ void kv_attn_combine(const float * __restrict__ part,\n"
    "                                           float * __restrict__ o0, float * __restrict__ o1,\n"
    "                                           float * __restrict__ o2, float * __restrict__ o3,\n"
    "                                           float * __restrict__ o4, float * __restrict__ o5,\n"
    "                                           float * __restrict__ o6, float * __restrict__ o7,\n"
    "                                           long long groups, long long nbatch) {\n"
    "  // Thirty-two blocks a position, so block `b * 32 + h` folds head `h` of position `b` and a\n"
    "  // batch of one is the thirty-two-block launch it always was.\n"
    "  const int b = blockIdx.x >> 5;\n"
    "  const int h = blockIdx.x & 31;\n"
    "  float * out = (b == 0) ? o0 : (b == 1) ? o1 : (b == 2) ? o2 : (b == 3) ? o3\n"
    "                : (b == 4) ? o4 : (b == 5) ? o5 : (b == 6) ? o6 : o7;\n"
    "  const int d = threadIdx.x;\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float a = 0.0f;\n"
    "  for (long long g = 0; g < groups; ++g) {\n"
    "    const float * pg = part + (((long long) b * 32 + h) * groups + g) * (KVC_DIM + 2);\n"
    "    const float mg = pg[0];\n"
    "    const float lg = pg[1];\n"
    "    if (lg <= 0.0f) continue;\n"
    "    const float mn = fmaxf(m, mg);\n"
    "    const float c1 = KV_EXP(m - mn);\n"
    "    const float c2 = KV_EXP(mg - mn);\n"
    "    l = l * c1 + lg * c2;\n"
    "    a = a * c1 + pg[2 + d] * c2;\n"
    "    m = mn;\n"
    "  }\n"
    "  out[h * KVC_DIM + d] = (l == 0.0f) ? 0.0f : (a / l);\n"
    "}\n"

    "// vibe/spec-i16: the batched int16 ring attend. Same walk as `kv_attn_partial` above -- one block\n"
    "// a (batch position, group, kv head), the online-softmax rescale a chunk at a time -- but the only\n"
    "// read arm is fmt 2: cells are int16, 1024 B a position (K half at short offset slot*512, V half at\n"
    "// +256), scales 4 f32 a position, dequant `cell * (absmax / 32767)`. `qstride > 0` selects the\n"
    "// strided query mode the chunk-64 path uses (block b's query row is qall + (qrow0 + b) * qstride\n"
    "// floats); otherwise the q0..q7 pointer array serves exactly as `kv_attn_partial` reads it. The\n"
    "// optional snapshot (snap_cells != 0) resolves a wrapped ring's overwritten slots the way the 8.72\n"
    "// m kernels do: an old position p < snap_pos0 whose slot a batch position snap_pos0 + sk owns reads\n"
    "// snapshot row sk = (slot - (snap_pos0 % cap) + cap) % cap when sk < snap_n (rows of 1024 B + 4 f32).\n"
    "extern \"C\" __global__ __launch_bounds__(512) void kv_attn_partial_i16(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q0,\n"
    "    const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2,\n"
    "    const float * __restrict__ q3,\n"
    "    const float * __restrict__ q4,\n"
    "    const float * __restrict__ q5,\n"
    "    const float * __restrict__ q6,\n"
    "    const float * __restrict__ q7,\n"
    "    const float * __restrict__ qall,\n"
    "    long long qrow0, long long qstride,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales,\n"
    "    long long snap_pos0, long long snap_n) {\n"
    "  if (blockDim.x != 512) return;\n"
    "  const int b = blockIdx.x;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int kvh = blockIdx.z;\n"
    "  const int qh = kvh * KVC_QPERKV + warp;\n"
    "  const float * q = (qstride > 0) ? (qall + (long long) (qrow0 + b) * qstride)\n"
    "                     : (b == 0) ? q0 : (b == 1) ? q1 : (b == 2) ? q2 : (b == 3) ? q3\n"
    "                     : (b == 4) ? q4 : (b == 5) ? q5 : (b == 6) ? q6 : q7;\n"
    "  npos += (long long) b;\n"
    "  const int qbase = lane * 4;\n"
    "\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = npos - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > npos) end = npos;\n"
    "\n"
    "  __shared__ float sc[16][KVC_CHUNK];\n"
    "  float * mine = sc[warp];\n"
    "  const float * qrow = q + qh * KVC_DIM;\n"
    "  const int psl = lane >> 3;\n"
    "  const int sub = lane & 7;\n"
    "  const int qoff = sub * 16;\n"
    "  const float4 qa = *(const float4 *) (qrow + qoff + 0);\n"
    "  const float4 qb = *(const float4 *) (qrow + qoff + 4);\n"
    "  const float4 qc = *(const float4 *) (qrow + qoff + 8);\n"
    "  const float4 qd = *(const float4 *) (qrow + qoff + 12);\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "\n"
    "  for (long long p0 = begin; p0 < end; p0 += KVC_CHUNK) {\n"
    "    long long p1 = p0 + KVC_CHUNK;\n"
    "    if (p1 > end) p1 = end;\n"
    "    const int np = (int) (p1 - p0);\n"
    "    const int npad = (np + 31) & ~31;\n"
    "    for (int i = 0; i < npad; i += 4) {\n"
    "      const int pi = i + psl;\n"
    "      const long long p = p0 + (pi < np ? pi : 0);\n"
    "      const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "      float dot = 0.0f;\n"
    "      const short * krow = (const short *) cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "      float ksc = scales[slot * 4 + kvh];\n"
    "      if (snap_cells != 0 && windowed != 0 && p < snap_pos0) {\n"
    "        const long long sk = (slot - (snap_pos0 % cap) + cap) % cap;\n"
    "        if (sk < snap_n) {\n"
    "          krow = (const short *) snap_cells + sk * 512 + kvh * KVC_DIM + qoff;\n"
    "          ksc = snap_scales[sk * 4 + kvh];\n"
    "        }\n"
    "      }\n"
    "      const short4 ka = *(const short4 *) (krow + 0);\n"
    "      const short4 kb = *(const short4 *) (krow + 4);\n"
    "      const short4 kc = *(const short4 *) (krow + 8);\n"
    "      const short4 kd = *(const short4 *) (krow + 12);\n"
    "      dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z\n"
    "          + qa.w * (float) ka.w;\n"
    "      dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z\n"
    "           + qb.w * (float) kb.w;\n"
    "      dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z\n"
    "           + qc.w * (float) kc.w;\n"
    "      dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z\n"
    "           + qd.w * (float) kd.w;\n"
    "      dot *= ksc;\n"
    "      for (int off = 4; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n"
    "      if (sub == 0) mine[pi] = (pi < np) ? dot : -1.0e30f;\n"
    "    }\n"
    "    __syncwarp();\n"
    "    float cm = -1.0e30f;\n"
    "    for (int i = lane; i < npad; i += 32) cm = fmaxf(cm, mine[i]);\n"
    "    for (int off = 16; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, off));\n"
    "    const float mn = fmaxf(m, cm);\n"
    "    const float corr = KV_EXP(m - mn);\n"
    "    l *= corr;\n"
    "    acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;\n"
    "    m = mn;\n"
    "    float sum = 0.0f;\n"
    "    for (int i = lane; i < npad; i += 32) {\n"
    "      const float e = KV_EXP(mine[i] - m);\n"
    "      mine[i] = e;\n"
    "      sum += e;\n"
    "    }\n"
    "    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);\n"
    "    l += sum;\n"
    "    __syncwarp();\n"
    "    for (int i = 0; i < np; i += 4) {\n"
    "      for (int k = 0; k < 4; ++k) {\n"
    "        const int ip = (i + k < np) ? (i + k) : (np - 1);\n"
    "        const long long p = p0 + ip;\n"
    "        const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "        const short * vrow = (const short *) cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "        float vsc = scales[slot * 4 + 2 + kvh];\n"
    "        if (snap_cells != 0 && windowed != 0 && p < snap_pos0) {\n"
    "          const long long sk = (slot - (snap_pos0 % cap) + cap) % cap;\n"
    "          if (sk < snap_n) {\n"
    "            vrow = (const short *) snap_cells + sk * 512 + 256 + kvh * KVC_DIM;\n"
    "            vsc = snap_scales[sk * 4 + 2 + kvh];\n"
    "          }\n"
    "        }\n"
    "        const float w = (i + k < np) ? (mine[ip] * vsc) : 0.0f;\n"
    "        const short4 pv = *(const short4 *) (vrow + qbase);\n"
    "        acc0 += w * (float) pv.x;\n"
    "        acc1 += w * (float) pv.y;\n"
    "        acc2 += w * (float) pv.z;\n"
    "        acc3 += w * (float) pv.w;\n"
    "      }\n"
    "    }\n"
    "    __syncwarp();\n"
    "  }\n"
    "\n"
    "  float * out = part + (((long long) b * 32 + qh) * groups + grp) * (KVC_DIM + 2);\n"
    "  if (lane == 0) {\n"
    "    out[0] = m;\n"
    "    out[1] = l;\n"
    "  }\n"
    "  out[2 + qbase + 0] = acc0;\n"
    "  out[2 + qbase + 1] = acc1;\n"
    "  out[2 + qbase + 2] = acc2;\n"
    "  out[2 + qbase + 3] = acc3;\n"
    "}\n"
    "\n"
    "// vibe/spec-i16: the fold twin of `kv_attn_combine` for the batched int16 kernel -- same partial\n"
    "// layout, same rescale-and-divide; `ostride > 0` selects the strided answer mode (block b's answer\n"
    "// lands at oall + (orow0 + b) * ostride), otherwise the o0..o7 pointer array serves.\n"
    "extern \"C\" __global__ void kv_attn_combine_i16(const float * __restrict__ part,\n"
    "    float * __restrict__ o0, float * __restrict__ o1,\n"
    "    float * __restrict__ o2, float * __restrict__ o3,\n"
    "    float * __restrict__ o4, float * __restrict__ o5,\n"
    "    float * __restrict__ o6, float * __restrict__ o7,\n"
    "    float * __restrict__ oall, long long orow0, long long ostride,\n"
    "    long long groups, long long nbatch) {\n"
    "  const int b = blockIdx.x >> 5;\n"
    "  const int h = blockIdx.x & 31;\n"
    "  float * out = (ostride > 0) ? (oall + (long long) (orow0 + b) * ostride)\n"
    "                : (b == 0) ? o0 : (b == 1) ? o1 : (b == 2) ? o2 : (b == 3) ? o3\n"
    "                : (b == 4) ? o4 : (b == 5) ? o5 : (b == 6) ? o6 : o7;\n"
    "  const int d = threadIdx.x;\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float a = 0.0f;\n"
    "  for (long long g = 0; g < groups; ++g) {\n"
    "    const float * pg = part + (((long long) b * 32 + h) * groups + g) * (KVC_DIM + 2);\n"
    "    const float mg = pg[0];\n"
    "    const float lg = pg[1];\n"
    "    if (lg <= 0.0f) continue;\n"
    "    const float mn = fmaxf(m, mg);\n"
    "    const float c1 = KV_EXP(m - mn);\n"
    "    const float c2 = KV_EXP(mg - mn);\n"
    "    l = l * c1 + lg * c2;\n"
    "    a = a * c1 + pg[2 + d] * c2;\n"
    "    m = mn;\n"
    "  }\n"
    "  out[h * KVC_DIM + d] = (l == 0.0f) ? 0.0f : (a / l);\n"
    "}\n"
    "\n"
    "// vibe/spec-i16: the pre-batch snapshot of a wrapped int16 ring: `rows` slots of 1024 B cells plus\n"
    "// 16 B scales a row, the slot batch position pos0 + k owns, copied into snapshot row k as raw words.\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_snap_i16(\n"
    "    const signed char * __restrict__ cells, const float * __restrict__ scales,\n"
    "    signed char * __restrict__ snap_cells, float * __restrict__ snap_scales,\n"
    "    long long pos0, long long cap, long long rows) {\n"
    "  const int k = blockIdx.x;\n"
    "  if (k >= rows) return;\n"
    "  const int t = threadIdx.x;\n"
    "  const long long slot = (pos0 + k) % cap;\n"
    "  ((int *) snap_cells)[k * 256 + t] = ((const int *) cells)[slot * 256 + t];\n"
    "  if (t < 4) snap_scales[k * 4 + t] = scales[slot * 4 + t];\n"
    "}\n"
    "\n"
    "// vibe/spec-i16-fix: the verify snapshot transfer, both directions, format-aware. dir 0 copies\n"
    "// the ring slot of pos0+k into snapshot row k; dir 1 writes snapshot rows from..rows-1 back\n"
    "// into the ring slots they were taken from, undoing a wrapped verify batch's rejected tail.\n"
    "// The snapshot base is pre-offset by the caller (a per-layer region of a larger buffer), so\n"
    "// one allocation holds every layer's snapshot across a forward's layer loop. `cbytes` is the\n"
    "// ring's cell row size: 512 for int8, 1024 for int16 (scales are 16 B a row either way).\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_snap_xfer(\n"
    "    const signed char * __restrict__ cells, const float * __restrict__ scales,\n"
    "    signed char * __restrict__ snap_cells, float * __restrict__ snap_scales,\n"
    "    long long pos0, long long cap, long long from, long long rows,\n"
    "    long long dir, long long cbytes) {\n"
    "  const int k = blockIdx.x;\n"
    "  if (k >= rows) return;\n"
    "  if (dir != 0 && k < from) return;\n"
    "  const int t = threadIdx.x;\n"
    "  if ((long long) t * 4 >= cbytes) return;\n"
    "  const long long slot = (pos0 + k) % cap;\n"
    "  signed char * cb = (signed char *) cells + slot * cbytes + (long long) t * 4;\n"
    "  float * sb = (float *) scales + slot * 4;\n"
    "  signed char * nb = snap_cells + (long long) k * cbytes + (long long) t * 4;\n"
    "  float * ns = snap_scales + k * 4;\n"
    "  if (dir == 0) {\n"
    "    nb[0] = cb[0]; nb[1] = cb[1]; nb[2] = cb[2]; nb[3] = cb[3];\n"
    "    if (t < 4) ns[t] = sb[t];\n"
    "  } else {\n"
    "    cb[0] = nb[0]; cb[1] = nb[1]; cb[2] = nb[2]; cb[3] = nb[3];\n"
    "    if (t < 4) sb[t] = ns[t];\n"
    "  }\n"
    "}\n"
    "\n"
    "\n"
    "// Four lanes at once: the same weights, four activation vectors, so one pass over 17.1 GB of codes\n"
    "// answers four sequences instead of one. Decode is bound by reading the weights, not by arithmetic,\n"
    "// which is why batching lanes is nearly free: this kernel reads exactly the bytes the single-lane one\n"
    "// reads and does four times the multiply-accumulate for them.\n"
    "//\n"
    "// `x` is `cols` positions of four floats, interleaved by lane ([position][lane]), and `y` is the same\n"
    "// shape, so a lane's vector is one float4 the whole way through and the shuffle reductions are four\n"
    "// wide instead of one.\n"
    "#define NV4L_TILE 2048\n"
    "\n"
    "extern \"C\" __global__ void gemv_nvfp4_l4(const u8 * __restrict__ codes,\n"
    "                                        const u8 * __restrict__ scales,\n"
    "                                        const float * __restrict__ x, float * __restrict__ y,\n"
    "                                        int rows, int cols, float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  float * tab = tab_store;\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int) threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const int r = blockIdx.x * warps + warp;\n"
    "  const bool active = r < rows;\n"
    "  const int rr = active ? r : 0;\n"
    "  const u8 * row = codes + (long long) rr * (cols >> 1);\n"
    "  const u8 * srow = scales + (long long) rr * groups;\n"
    "  const float4 * xv = (const float4 *) x;\n"
    "  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "  // The activations are read straight through the cache rather than staged in shared memory. Four\n"
    "  // lanes make the shared tile four times as wide, and it was the shared bandwidth -- not the\n"
    "  // weights -- that set the pace: measured 4.56 passes of a single-lane pass. The vector is 320 KB\n"
    "  // for the widest tensor and every block reads the same one, so it lives in L2.\n"
    "  if (active) {\n"
    "    for (int g = lane; g < groups; g += 32) {\n"
    "      const u32 * cg = (const u32 *) (row + ((long long) g << 3));\n"
    "      const float4 * xb = xv + (g << 4);\n"
    "      float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const int pi = 2 * (i & 3) + (i >> 2);\n"
    "        u32 w = cg[pi >> 2];\n"
    "        u8 byte = (u8) ((w >> ((pi & 3) << 3)) & 0xffu);\n"
    "        const float a0 = tab[byte & 0x0fu];\n"
    "        const float a1 = tab[byte >> 4];\n"
    "        const float4 v0 = __ldg(xb + 2 * i);\n"
    "        const float4 v1 = __ldg(xb + 2 * i + 1);\n"
    "        s.x += a0 * v0.x + a1 * v1.x;\n"
    "        s.y += a0 * v0.y + a1 * v1.y;\n"
    "        s.z += a0 * v0.z + a1 * v1.z;\n"
    "        s.w += a0 * v0.w + a1 * v1.w;\n"
    "      }\n"
    "      const float sc = ue4m3(srow[g]) * ts;\n"
    "      acc.x += sc * s.x;\n"
    "      acc.y += sc * s.y;\n"
    "      acc.z += sc * s.z;\n"
    "      acc.w += sc * s.w;\n"
    "    }\n"
    "  }\n"
    "  for (int off = 16; off > 0; off >>= 1) {\n"
    "    acc.x += __shfl_down_sync(0xffffffffu, acc.x, off);\n"
    "    acc.y += __shfl_down_sync(0xffffffffu, acc.y, off);\n"
    "    acc.z += __shfl_down_sync(0xffffffffu, acc.z, off);\n"
    "    acc.w += __shfl_down_sync(0xffffffffu, acc.w, off);\n"
    "  }\n"
    "  if (active && lane == 0) {\n"
    "    *(float4 *) (y + (long long) r * 4) = acc;\n"
    "  }\n"
    "}\n"

    "// Four lanes through one pass of the weights, transposed: a lane owns one group of sixteen columns\n"
    "// instead of one row. It holds that group's sixteen activations for all four lanes in registers -- 64\n"
    "// floats -- and then walks rows, so the activations are read once for every row the block covers\n"
    "// rather than once per row, and the codes stay the only per-row traffic: eight bytes a lane, 256 a\n"
    "// warp, one coalesced request.\n"
    "// The earlier lane-per-row shape read the whole activation vector for every row, four times over per\n"
    "// row because four lanes wanted it: 320 KB a row, ~5 GB a pass, and a measured 289 GB/s. It could not\n"
    "// be fixed by reading harder, only by not reading again.\n"
    "// A row's sum runs over every group, so a block covers all of them: sixteen warps, each taking 32\n"
    "// groups at a time and looping over the group windows, with the per-warp partials rejoined through\n"
    "// shared memory by four threads at the end. One deterministic order, no atomics and no second pass --\n"
    "// atomic adds would have made the result depend on which block got there first, and a token must not\n"
    "// depend on that. Split-k over groups with a tree join is how vLLM's Marlin and llama.cpp's mul_mat_q\n"
    "// handle a row wider than one block; the code here is ours.\n"
    "extern \"C\" __global__ void gemv_nvfp4_k4m(const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32][16][4];\n"
    "  float * tab = tab_store;\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int) threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "  const int first = row_base + blockIdx.x * rows_per;\n"
    "  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {\n"
    "    const int g = (chunk * warps + warp) * 32 + lane;\n"
    "    const bool live = g < groups;\n"
    "    const int gg = live ? g : (groups - 1);\n"
    "    const int base16 = gg << 4;\n"
    "    float a0[16];\n"
    "    float a1[16];\n"
    "    float a2[16];\n"
    "    float a3[16];\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < 16; ++i) {\n"
    "      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;\n"
    "      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;\n"
    "      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;\n"
    "      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;\n"
    "    }\n"
    "    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);\n"
    "    const u8 * srow0 = scales + ((long long) first) * groups + gg;\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      const u32 * cp = (const u32 *) (row0 + (long long) i * halfcols);\n"
    "      const u32 c0 = cp[0];\n"
    "      const u32 c1 = cp[1];\n"
    "      const float sc = live ? ue4m3(srow0[(long long) i * groups]) * ts : 0.0f;\n"
    "      float s0 = 0.0f;\n"
    "      float s1 = 0.0f;\n"
    "      float s2 = 0.0f;\n"
    "      float s3 = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int k = 0; k < 8; ++k) {\n"
    "        const u32 cw = (k & 2) ? c1 : c0;\n"
    "        const u8 byte = (u8) ((cw >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "        const float w0 = tab[byte & 0x0fu];\n"
    "        const float w1 = tab[byte >> 4];\n"
    "        const int p = 2 * k;\n"
    "        s0 += w0 * a0[p] + w1 * a0[p + 1];\n"
    "        s1 += w0 * a1[p] + w1 * a1[p + 1];\n"
    "        s2 += w0 * a2[p] + w1 * a2[p + 1];\n"
    "        s3 += w0 * a3[p] + w1 * a3[p + 1];\n"
    "      }\n"
    "      s0 *= sc;\n"
    "      s1 *= sc;\n"
    "      s2 *= sc;\n"
    "      s3 *= sc;\n"
    "      #pragma unroll\n"
    "      for (int off = 16; off > 0; off >>= 1) {\n"
    "        s0 += __shfl_down_sync(0xffffffffu, s0, off);\n"
    "        s1 += __shfl_down_sync(0xffffffffu, s1, off);\n"
    "        s2 += __shfl_down_sync(0xffffffffu, s2, off);\n"
    "        s3 += __shfl_down_sync(0xffffffffu, s3, off);\n"
    "      }\n"
    "      if (lane == 0) {\n"
    "        if (chunk == 0) {\n"
    "          red[i][warp][0] = s0;\n"
    "          red[i][warp][1] = s1;\n"
    "          red[i][warp][2] = s2;\n"
    "          red[i][warp][3] = s3;\n"
    "        } else {\n"
    "          red[i][warp][0] += s0;\n"
    "          red[i][warp][1] += s1;\n"
    "          red[i][warp][2] += s2;\n"
    "          red[i][warp][3] += s3;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  // Four threads a row: thread j sums column j over the warps in warp order, so the result does not\n"
    "  // depend on how the blocks were scheduled.\n"
    "  const int tid = threadIdx.x;\n"
    "  if (tid < 4) {\n"
    "    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      float acc = 0.0f;\n"
    "      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];\n"
    "      yp[r] = acc;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"

    "// Four rows in flight a warp: `gemv_nvfp4_k4m` with its row loop pipelined.\n"
    "//\n"
    "// `k4m` runs at 528,000 MB/s on a card that streams 1.79 TB/s, 30%, and its layout is not what\n"
    "// holds it there. Its row loop is\n"
    "//\n"
    "//   for (int i = 0; i < rows_per; ++i) { load eight bytes; use them; reduce; store; }\n"
    "//\n"
    "// with a runtime bound and nothing unrolled, so a warp keeps exactly one row's codes in flight and\n"
    "// waits out the whole DRAM latency before it can issue the next row's. Little's law fixes the rate\n"
    "// at bytes in flight over latency: thirteen warps of 288 B is 3,744 B a multiprocessor, 170\n"
    "// multiprocessors is 636 KB, and 636 KB at 528,000 MB/s is 1.2 us of latency -- about four thousand\n"
    "// cycles for a warp-row whose arithmetic is a few hundred. The kernel is idle five times over while\n"
    "// it waits, and no rearrangement of the tile changes that.\n"
    "//\n"
    "// This kernel fetches DEPTH rows of codes and DEPTH scales before it consumes any of them, so a warp\n"
    "// keeps DEPTH x 288 B in flight instead of 288 and the rate follows the bytes. The reduction order is\n"
    "// untouched -- the same k loop, the same butterfly, the same chunk-major fold through shared memory\n"
    "// -- so every output is bit-identical to `gemv_nvfp4_k4m`, which the parity arm of the probe checks.\n"
    "//\n"
    "// DEPTH is a template parameter so the measurement picks it: `gemv_nvfp4_k4p` instantiates four and\n"
    "// `gemv_nvfp4_k4q` eight. Depth buys in-flight bytes and spends registers, and where those trade is\n"
    "// what the probe reports.\n"
    "//\n"
    "// Holding several independent loads in flight across a memory-bound reduction is the idea\n"
    "// llama.cpp's mul_mat_vec_q takes from its column unroll and that Marlin and CUTLASS take from\n"
    "// multi-stage cp.async copy; the source here is ours. Credited in PERFORMANCE.md section 9.\n"
    "static __device__ __forceinline__ float4 gemv_k4p_row(u32 c0, u32 c1, float sc,\n"
    "                                                      const float * a0, const float * a1,\n"
    "                                                      const float * a2, const float * a3,\n"
    "                                                      const float * tab) {\n"
    "  float s0 = 0.0f;\n"
    "  float s1 = 0.0f;\n"
    "  float s2 = 0.0f;\n"
    "  float s3 = 0.0f;\n"
    "  #pragma unroll\n"
    "  for (int k = 0; k < 8; ++k) {\n"
    "    const u32 cw = (k & 2) ? c1 : c0;\n"
    "    const u8 byte = (u8) ((cw >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "    const float w0 = tab[byte & 0x0fu];\n"
    "    const float w1 = tab[byte >> 4];\n"
    "    const int p = 2 * k;\n"
    "    s0 += w0 * a0[p] + w1 * a0[p + 1];\n"
    "    s1 += w0 * a1[p] + w1 * a1[p + 1];\n"
    "    s2 += w0 * a2[p] + w1 * a2[p + 1];\n"
    "    s3 += w0 * a3[p] + w1 * a3[p + 1];\n"
    "  }\n"
    "  s0 *= sc;\n"
    "  s1 *= sc;\n"
    "  s2 *= sc;\n"
    "  s3 *= sc;\n"
    "  #pragma unroll\n"
    "  for (int off = 16; off > 0; off >>= 1) {\n"
    "    s0 += __shfl_down_sync(0xffffffffu, s0, off);\n"
    "    s1 += __shfl_down_sync(0xffffffffu, s1, off);\n"
    "    s2 += __shfl_down_sync(0xffffffffu, s2, off);\n"
    "    s3 += __shfl_down_sync(0xffffffffu, s3, off);\n"
    "  }\n"
    "  return make_float4(s0, s1, s2, s3);\n"
    "}\n"
    "template <int DEPTH>\n"
    "__device__ __forceinline__ void gemv_k4p_body(const u8 * __restrict__ codes,\n"
    "                                              const u8 * __restrict__ scales,\n"
    "                                              const float * __restrict__ x0,\n"
    "                                              const float * __restrict__ x1,\n"
    "                                              const float * __restrict__ x2,\n"
    "                                              const float * __restrict__ x3,\n"
    "                                              float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                              float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                              int rows, int cols, int rows_per, int row_base,\n"
    "                                              float ts, float * tab, float * red) {\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "  const int first = row_base + blockIdx.x * rows_per;\n"
    "  int live_rows = rows - first;\n"
    "  if (live_rows > rows_per) live_rows = rows_per;\n"
    "  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {\n"
    "    const int g = (chunk * warps + warp) * 32 + lane;\n"
    "    const bool live = g < groups;\n"
    "    const int gg = live ? g : (groups - 1);\n"
    "    const int base16 = gg << 4;\n"
    "    float a0[16];\n"
    "    float a1[16];\n"
    "    float a2[16];\n"
    "    float a3[16];\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < 16; ++i) {\n"
    "      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;\n"
    "      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;\n"
    "      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;\n"
    "      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;\n"
    "    }\n"
    "    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);\n"
    "    const u8 * srow0 = scales + ((long long) first) * groups + gg;\n"
    "    int i = 0;\n"
    "    for (; i + DEPTH <= live_rows; i += DEPTH) {\n"
    "      u32 cw0[DEPTH];\n"
    "      u32 cw1[DEPTH];\n"
    "      float sf[DEPTH];\n"
    "      #pragma unroll\n"
    "      for (int d = 0; d < DEPTH; ++d) {\n"
    "        const u8 * at = row0 + (long long) (i + d) * halfcols;\n"
    "        cw0[d] = *(const u32 *) at;\n"
    "        cw1[d] = *(const u32 *) (at + 4);\n"
    "        sf[d] = live ? ue4m3(srow0[(long long) (i + d) * groups]) * ts : 0.0f;\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int d = 0; d < DEPTH; ++d) {\n"
    "        const float4 r = gemv_k4p_row(cw0[d], cw1[d], sf[d], a0, a1, a2, a3, tab);\n"
    "        if (lane == 0) {\n"
    "          float * p = red + ((i + d) * 16 + warp) * 4;\n"
    "          if (chunk == 0) {\n"
    "            p[0] = r.x; p[1] = r.y; p[2] = r.z; p[3] = r.w;\n"
    "          } else {\n"
    "            p[0] += r.x; p[1] += r.y; p[2] += r.z; p[3] += r.w;\n"
    "          }\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    for (; i < live_rows; ++i) {\n"
    "      const u8 * at = row0 + (long long) i * halfcols;\n"
    "      const float sc = live ? ue4m3(srow0[(long long) i * groups]) * ts : 0.0f;\n"
    "      const float4 r = gemv_k4p_row(*(const u32 *) at, *(const u32 *) (at + 4), sc,\n"
    "                                    a0, a1, a2, a3, tab);\n"
    "      if (lane == 0) {\n"
    "        float * p = red + (i * 16 + warp) * 4;\n"
    "        if (chunk == 0) {\n"
    "          p[0] = r.x; p[1] = r.y; p[2] = r.z; p[3] = r.w;\n"
    "        } else {\n"
    "          p[0] += r.x; p[1] += r.y; p[2] += r.z; p[3] += r.w;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int tid = threadIdx.x;\n"
    "  if (tid < 4) {\n"
    "    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      float acc = 0.0f;\n"
    "      for (int w = 0; w < warps; ++w) acc += red[(i * 16 + w) * 4 + tid];\n"
    "      yp[r] = acc;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4_k4p(const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32][16][4];\n"
    "  if (threadIdx.x < 16) {\n"
    "    const int nib = (int) threadIdx.x;\n"
    "    const float mag = e2m1_magnitude(nib & 7);\n"
    "    tab_store[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  gemv_k4p_body<4>(codes, scales, x0, x1, x2, x3, y0, y1, y2, y3, rows, cols, rows_per,\n"
    "                   row_base, ts, tab_store, &red[0][0][0]);\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4_k4q(const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32][16][4];\n"
    "  if (threadIdx.x < 16) {\n"
    "    const int nib = (int) threadIdx.x;\n"
    "    const float mag = e2m1_magnitude(nib & 7);\n"
    "    tab_store[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  gemv_k4p_body<8>(codes, scales, x0, x1, x2, x3, y0, y1, y2, y3, rows, cols, rows_per,\n"
    "                   row_base, ts, tab_store, &red[0][0][0]);\n"
    "}\n"
    "// Eight positions through one pass of the codes: the prefill mirror of gemv_nvfp4_k4m.\n"
    "//\n"
    "// A prefill walks all 68 layer calls once per position and reads the 18 GB of weights again for each\n"
    "// one, which is the same waste four lanes had on the other axis: the weight bytes are the same for\n"
    "// every position, so one read can serve eight. The shape is the four-lane kernel's -- a lane owns a\n"
    "// group of sixteen columns and keeps that group's activations in registers, `rows_per` rows a block,\n"
    "// the group windows rejoined through shared memory in fixed warp order so a row's sum does not depend\n"
    "// on how the blocks were scheduled -- with eight activation rows instead of four, which is 128 floats\n"
    "// a lane and the reason `rows_per` stays at the sixteen that measured best on the four-lane one.\n"
    "extern \"C\" __global__ void gemv_nvfp4_k8m(const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          const float * __restrict__ x4, const float * __restrict__ x5,\n"
    "                                          const float * __restrict__ x6, const float * __restrict__ x7,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          float * __restrict__ y4, float * __restrict__ y5,\n"
    "                                          float * __restrict__ y6, float * __restrict__ y7,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32][16][8];\n"
    "  float * tab = tab_store;\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int) threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "  const int first = row_base + blockIdx.x * rows_per;\n"
    "  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {\n"
    "    const int g = (chunk * warps + warp) * 32 + lane;\n"
    "    const bool live = g < groups;\n"
    "    const int gg = live ? g : (groups - 1);\n"
    "    const int base16 = gg << 4;\n"
    "    float a0[16]; float a1[16]; float a2[16]; float a3[16];\n"
    "    float a4[16]; float a5[16]; float a6[16]; float a7[16];\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < 16; ++i) {\n"
    "      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;\n"
    "      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;\n"
    "      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;\n"
    "      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;\n"
    "      a4[i] = live ? __ldg(x4 + base16 + i) : 0.0f;\n"
    "      a5[i] = live ? __ldg(x5 + base16 + i) : 0.0f;\n"
    "      a6[i] = live ? __ldg(x6 + base16 + i) : 0.0f;\n"
    "      a7[i] = live ? __ldg(x7 + base16 + i) : 0.0f;\n"
    "    }\n"
    "    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);\n"
    "    const u8 * srow0 = scales + ((long long) first) * groups + gg;\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      const u32 * cp = (const u32 *) (row0 + (long long) i * halfcols);\n"
    "      const u32 c0 = cp[0];\n"
    "      const u32 c1 = cp[1];\n"
    "      const float sc = live ? ue4m3(srow0[(long long) i * groups]) * ts : 0.0f;\n"
    "      float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f; float s3 = 0.0f;\n"
    "      float s4 = 0.0f; float s5 = 0.0f; float s6 = 0.0f; float s7 = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int k = 0; k < 8; ++k) {\n"
    "        const u32 cw = (k & 2) ? c1 : c0;\n"
    "        const u8 byte = (u8) ((cw >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "        const float w0 = tab[byte & 0x0fu];\n"
    "        const float w1 = tab[byte >> 4];\n"
    "        const int p = 2 * k;\n"
    "        s0 += w0 * a0[p] + w1 * a0[p + 1];\n"
    "        s1 += w0 * a1[p] + w1 * a1[p + 1];\n"
    "        s2 += w0 * a2[p] + w1 * a2[p + 1];\n"
    "        s3 += w0 * a3[p] + w1 * a3[p + 1];\n"
    "        s4 += w0 * a4[p] + w1 * a4[p + 1];\n"
    "        s5 += w0 * a5[p] + w1 * a5[p + 1];\n"
    "        s6 += w0 * a6[p] + w1 * a6[p + 1];\n"
    "        s7 += w0 * a7[p] + w1 * a7[p + 1];\n"
    "      }\n"
    "      s0 *= sc; s1 *= sc; s2 *= sc; s3 *= sc;\n"
    "      s4 *= sc; s5 *= sc; s6 *= sc; s7 *= sc;\n"
    "      #pragma unroll\n"
    "      for (int off = 16; off > 0; off >>= 1) {\n"
    "        s0 += __shfl_down_sync(0xffffffffu, s0, off);\n"
    "        s1 += __shfl_down_sync(0xffffffffu, s1, off);\n"
    "        s2 += __shfl_down_sync(0xffffffffu, s2, off);\n"
    "        s3 += __shfl_down_sync(0xffffffffu, s3, off);\n"
    "        s4 += __shfl_down_sync(0xffffffffu, s4, off);\n"
    "        s5 += __shfl_down_sync(0xffffffffu, s5, off);\n"
    "        s6 += __shfl_down_sync(0xffffffffu, s6, off);\n"
    "        s7 += __shfl_down_sync(0xffffffffu, s7, off);\n"
    "      }\n"
    "      if (lane == 0) {\n"
    "        if (chunk == 0) {\n"
    "          red[i][warp][0] = s0; red[i][warp][1] = s1;\n"
    "          red[i][warp][2] = s2; red[i][warp][3] = s3;\n"
    "          red[i][warp][4] = s4; red[i][warp][5] = s5;\n"
    "          red[i][warp][6] = s6; red[i][warp][7] = s7;\n"
    "        } else {\n"
    "          red[i][warp][0] += s0; red[i][warp][1] += s1;\n"
    "          red[i][warp][2] += s2; red[i][warp][3] += s3;\n"
    "          red[i][warp][4] += s4; red[i][warp][5] += s5;\n"
    "          red[i][warp][6] += s6; red[i][warp][7] += s7;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  // Eight threads a row: thread j sums position j over the warps in warp order.\n"
    "  const int tid = threadIdx.x;\n"
    "  if (tid < 8) {\n"
    "    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : ((tid == 3) ? y3 :\n"
    "                ((tid == 4) ? y4 : ((tid == 5) ? y5 : ((tid == 6) ? y6 : y7))))));\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      float acc = 0.0f;\n"
    "      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];\n"
    "      yp[r] = acc;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// --- the same eight positions, at two blocks a multiprocessor --------------------------------------\n"
    "//\n"
    "// `gemv_nvfp4_k8m` measured 725 us on the 184,025,088-byte tensor: 253,827 MB/s against a card that\n"
    "// streams 1.79 TB/s, 14%. ptxas accounts for it before any measurement does. On this source, sm_120:\n"
    "//\n"
    "//   gemv_nvfp4_k8m   167 registers, 0 spills, 16,448 B smem\n"
    "//   gemv_nvfp4_k4m    80 registers, 0 spills,  8,256 B smem\n"
    "//   gemv_nvfp4_k8v    96 registers, 0 spills, 16,448 B smem   (this kernel)\n"
    "//\n"
    "// 256 threads x 167 is one block a multiprocessor, so eight warps is all k8m can ever have. The rate\n"
    "// then follows the bytes a resident warp keeps in flight, and nothing else. Both existing kernels\n"
    "// agree on that to the digit, because both carry 288 B a warp a row (32 lanes of 8 code bytes, plus\n"
    "// 32 scale bytes):\n"
    "//\n"
    "//   k8m   8 warps x 288 B = 2,304 B a multiprocessor -> 253,827 MB/s   measured\n"
    "//   k4m  16 warps x 288 B = 4,608 B a multiprocessor ->   528,000 MB/s  measured\n"
    "//\n"
    "// twice the bytes in flight, twice the rate: 2.08x measured against 2.00x modelled. Little's law puts\n"
    "// the same thing the other way round. The codes are 163 MB, past the 92 MB L2, so every row is a DRAM\n"
    "// read: 1,360 warps x 288 B is 383 KB in flight, which at 253,827 MB/s is 1.51 us of exposed latency a\n"
    "// warp-iteration, 4,700 cycles at 3.105 GHz. The row loop is `for (i = 0; i < rows_per; ++i)` with a\n"
    "// runtime bound, so it cannot unroll or double-buffer: one 8-byte load a lane, its whole latency\n"
    "// exposed, two warps a scheduler to cover it. That is the 725 us -- about 322 warp-instructions a\n"
    "// lane-row issued once in 4,792 cycles, fifteen cycles of stall each, 13% of the card's issue\n"
    "// capacity. The kernel is idle waiting, five to seven times over.\n"
    "//\n"
    "// It is not the activation gather that limits it. A warp's `__ldg(x0 + base16 + i)` puts its 32 lanes\n"
    "// 64 B apart, so each load touches 32 sectors of 32 B -- 1,024 B fetched for 128 B used, an 8x\n"
    "// over-fetch -- which is 128 KiB a warp-chunk and 5.2 GB over this tensor. But the 16 loads of a\n"
    "// position walk one 64 B line a lane, so all but 32 of those sectors are L1 hits and the 5.2 GB is L2\n"
    "// traffic at worst. It is also not the 40 shuffles a row nor the join table: 13% issue says so.\n"
    "//\n"
    "// Three changes, and the sweep is what says which of them pays:\n"
    "//\n"
    "//   * half the activation floats a lane. Positions 0-3 and 4-7 are independent sums -- each partial is\n"
    "//     scaled by the group's scale and reduced on its own -- so the pass runs twice over the block's\n"
    "//     rows, four positions at a time, and `a[4][16]` replaces `a0..a7[16]`: 64 floats instead of 128.\n"
    "//     The codes are then read twice, but the second read is a 32 KB block-chunk that is still in L1\n"
    "//     or at worst L2, so DRAM traffic does not move.\n"
    "//   * two rows in flight. Both rows' code words and both scale bytes are loaded before either row's\n"
    "//     arithmetic starts, which doubles the bytes a warp leaves outstanding for four accumulators.\n"
    "//     With 96 registers that is two blocks a multiprocessor: 16 warps x 576 B = 9,216 B in flight,\n"
    "//     four times the old kernel, and 1.51 us of latency stops being the wall.\n"
    "//   * the scale decode. `ue4m3` is a runtime loop of up to fifteen dependent multiplies, divergent\n"
    "//     across the warp, called once a row a lane and sitting on the row's critical path. It is now the\n"
    "//     bit pattern E4M3 already is; checked equal on all 256 byte values. Computing E2M1 instead of\n"
    "//     reading the sixteen-entry table cost 259 us against 142 in the note above, and this was the same\n"
    "//     mistake in the other constant.\n"
    "//\n"
    "// The first two are exact. A position's sum and a row's sum are independent, so no term is reordered\n"
    "// and no leaf of the butterfly changes: every output is bit-identical to `gemv_nvfp4_k8m`'s. One\n"
    "// deviation is exact and worth naming, because getting it wrong is silent: a lane past the last group\n"
    "// stops zeroing its four activations and is zeroed by its scale instead. A zero scale times a finite\n"
    "// activation is a zero leaf, the same product the old select produced, and adding a zero leaf to a\n"
    "// real one is exact. The scale itself must still be the thing zeroed -- the loaded group is clamped to\n"
    "// a real one, so without the guard that group's weight would be summed a second time and the row\n"
    "// would be wrong in the first digit, not the last.\n"
    "//\n"
    "// Where the numbers say this lands: the weights alone are 103-109 us (184 MB at 1.79 TB/s, or at the\n"
    "// 1.69 TB/s `read_bench` measured), the issue floor is 97 us for the same ~322 warp-instructions a\n"
    "// lane-row, and 9,216 B in flight over 1.51 us of latency models 1.04 TB/s, which is 177 us. So\n"
    "// 150-250 us is the range this was built for. What it will *not* do is threaten the issue floor:\n"
    "// `s += f0 * a[p] + f1 * a[p + 1]` is a mul, an fma and an add for two multiply-adds, three fifths of\n"
    "// the tensor's instructions. Writing it as two dependent fmas would cut a lane-row to ~200\n"
    "// instructions and the floor to ~60 us, but it re-associates each position's sum, so it is not\n"
    "// bit-exact and is left for a caller who wants it.\n"
    "//\n"
    "// What is not done here, deliberately: staging the activations in shared memory. The block's\n"
    "// activations are already read once a chunk and reused by every row it covers; a shared copy would add\n"
    "// sixteen LDS a row per position to save nothing, and the warp-specialised version of that -- some\n"
    "// warps gathering while others stream codes -- leaves the gather warps idle through the streaming,\n"
    "// which is the same load a quarter of the warps to move the same bytes.\n"
    "\n"
    "__device__ float ue4m3b(u8 b) {\n"
    "  // E4M3, bias 7, three mantissa bits, no infinities: exact in the bit pattern, so no loop and no\n"
    "  // divergence. e == 0 is the subnormal m * 2^-9.\n"
    "  const u32 e = (u32) ((b >> 3) & 15u);\n"
    "  const u32 m = (u32) (b & 7u);\n"
    "  const float mag = (e == 0u) ? ((float) m * 0.001953125f)\n"
    "                              : __int_as_float((int) (((e + 120u) << 23) | (m << 20)));\n"
    "  return (b & 0x80u) ? -mag : mag;\n"
    "}\n"
    "\n"
    "// k4m's row loop with three register-neutral fixes and its shape untouched.\n"
    "//\n"
    "// The measurement that motivates it (`zz_s7h_pipe.blood`): unrolling the row loop four deep raised the\n"
    "// bytes in flight a warp from 288 to 1152 and came out SLOWER, 450 GB/s against k4m's 530. The unroll\n"
    "// costs about twelve registers, which takes a 256-thread block from three resident blocks to two, so\n"
    "// 24 warps of one row became 16 warps of four rows: more bytes in flight and fewer warps to hide\n"
    "// anything else behind. The in-flight hypothesis was not tested there, it was confounded by occupancy.\n"
    "//\n"
    "// This kernel isolates it. One row in flight, 80 registers, three blocks a multiprocessor, 24 warps --\n"
    "// and only the changes that cost no register worth counting:\n"
    "//\n"
    "//   1. The code load is one LDG.64 as a `uint2`, where k4m issues two LDG.32 because a `u32 *` proves\n"
    "//      only four-byte alignment while the address is eight-byte aligned by construction (`gg << 3`).\n"
    "//      One scoreboard entry a row instead of two, for the same bytes.\n"
    "//   2. The scale is decoded by `ue4m3b`, exact in the bit pattern, instead of `ue4m3`'s loop of up to\n"
    "//      fifteen dependent multiplies that diverges across a warp and sits on the row's critical path.\n"
    "//      PERFORMANCE.md section 8.9 proved `ue4m3b` exact over all 256 byte values.\n"
    "//   3. The row three ahead is prefetched into L2. No register destination, so no occupancy query can\n"
    "//      see it, and on a kernel carrying five to seven times more exposed latency than it hides that is\n"
    "//      the only lever that does not pay in warps.\n"
    "//\n"
    "// If this beats k4m by more than a few percent, load latency is what bounds the kernel and any unroll\n"
    "// has to buy its in-flight bytes from something other than the register file, such as a staged\n"
    "// copy into shared memory. If it does not, the row loop is not the bound at all, and the activation\n"
    "// gather is the next thing to measure rather than the next thing to assume.\n"
    "//\n"
    "// Prefetching the next row's weights at a fixed distance is the idea llama.cpp's mul_mat_vec_q takes\n"
    "// from `mmvq_prefetch_l2`; the source here is ours. Credited in PERFORMANCE.md section 9.\n"
    "extern \"C\" __global__ void gemv_nvfp4_k4r(const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32][16][4];\n"
    "  float * tab = tab_store;\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int) threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "  const int first = row_base + blockIdx.x * rows_per;\n"
    "  int live_rows = rows - first;\n"
    "  if (live_rows > rows_per) live_rows = rows_per;\n"
    "  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {\n"
    "    const int g = (chunk * warps + warp) * 32 + lane;\n"
    "    const bool live = g < groups;\n"
    "    const int gg = live ? g : (groups - 1);\n"
    "    const int base16 = gg << 4;\n"
    "    float a0[16];\n"
    "    float a1[16];\n"
    "    float a2[16];\n"
    "    float a3[16];\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < 16; ++i) {\n"
    "      a0[i] = live ? __ldg(x0 + base16 + i) : 0.0f;\n"
    "      a1[i] = live ? __ldg(x1 + base16 + i) : 0.0f;\n"
    "      a2[i] = live ? __ldg(x2 + base16 + i) : 0.0f;\n"
    "      a3[i] = live ? __ldg(x3 + base16 + i) : 0.0f;\n"
    "    }\n"
    "    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);\n"
    "    const u8 * srow0 = scales + ((long long) first) * groups + gg;\n"
    "    for (int i = 0; i < live_rows; ++i) {\n"
    "      // Three ahead is twelve bytes past nothing: a row is fetched once and the distance only has to\n"
    "      // be longer than the latency the loop exposes, not as long as the tensor.\n"
    "      const int ahead = i + 3;\n"
    "      if (ahead < live_rows) {\n"
    "        const void * pp = (const void *) (row0 + (long long) ahead * halfcols);\n"
    "        asm volatile(\"prefetch.global.L2 [%0];\" : : \"l\"(pp));\n"
    "      }\n"
    "      const uint2 cw = __ldg((const uint2 *) (row0 + (long long) i * halfcols));\n"
    "      const float sc = live ? ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts : 0.0f;\n"
    "      float s0 = 0.0f;\n"
    "      float s1 = 0.0f;\n"
    "      float s2 = 0.0f;\n"
    "      float s3 = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int k = 0; k < 8; ++k) {\n"
    "        const u32 cwk = (k & 2) ? cw.y : cw.x;\n"
    "        const u8 byte = (u8) ((cwk >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "        const float w0 = tab[byte & 0x0fu];\n"
    "        const float w1 = tab[byte >> 4];\n"
    "        const int p = 2 * k;\n"
    "        s0 += w0 * a0[p] + w1 * a0[p + 1];\n"
    "        s1 += w0 * a1[p] + w1 * a1[p + 1];\n"
    "        s2 += w0 * a2[p] + w1 * a2[p + 1];\n"
    "        s3 += w0 * a3[p] + w1 * a3[p + 1];\n"
    "      }\n"
    "      s0 *= sc;\n"
    "      s1 *= sc;\n"
    "      s2 *= sc;\n"
    "      s3 *= sc;\n"
    "      #pragma unroll\n"
    "      for (int off = 16; off > 0; off >>= 1) {\n"
    "        s0 += __shfl_down_sync(0xffffffffu, s0, off);\n"
    "        s1 += __shfl_down_sync(0xffffffffu, s1, off);\n"
    "        s2 += __shfl_down_sync(0xffffffffu, s2, off);\n"
    "        s3 += __shfl_down_sync(0xffffffffu, s3, off);\n"
    "      }\n"
    "      if (lane == 0) {\n"
    "        if (chunk == 0) {\n"
    "          red[i][warp][0] = s0;\n"
    "          red[i][warp][1] = s1;\n"
    "          red[i][warp][2] = s2;\n"
    "          red[i][warp][3] = s3;\n"
    "        } else {\n"
    "          red[i][warp][0] += s0;\n"
    "          red[i][warp][1] += s1;\n"
    "          red[i][warp][2] += s2;\n"
    "          red[i][warp][3] += s3;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int tid = threadIdx.x;\n"
    "  if (tid < 4) {\n"
    "    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      float acc = 0.0f;\n"
    "      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];\n"
    "      yp[r] = acc;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "// Two positions a pass, two passes a row block: the same product as k4r, and the point of it is the\n"
    "// register file. k4r holds all four activation vectors live across the whole row loop, which is 64 of its\n"
    "// 80 registers, and 65536/(80*32) = 25.6 warps is the ceiling that puts it at 24 warps a multiprocessor --\n"
    "// three resident blocks. That is the number the rate follows: measured 254 GB/s at 8 warps (k8m), 528 at\n"
    "// 24 (k4m), 600 at 24 with a shorter dependent chain (k4r), and 450 at 16 (k4p, whose unroll bought\n"
    "// in-flight bytes and spent the warps). Fitting R(W) = 1873*W/(W + 51) to those four points reproduces all\n"
    "// four and says Wh, not bandwidth, is the whole gap to the card.\n"
    "//\n"
    "// So this kernel buys warps instead of depth: half the activations live at a time, 32 registers instead of\n"
    "// 64, which puts a block near 48 registers and 40 warps in reach. The cost is that a row's codes are read\n"
    "// once per pass, twice a row block -- paid in L1 and L2, not HBM, since the second pass walks the same\n"
    "// addresses a few thousand cycles later and a block at rows_per 8 owns 26.6 KB of them.\n"
    "//\n"
    "// The reduction order is k4r's exactly, per position: k ascending into one accumulator, the scale, the\n"
    "// five-level butterfly, the chunk-major accumulate, the join over warps in fixed order. The pass split\n"
    "// changes which registers hold what and nothing about the arithmetic, so bit parity with k4m is the test.\n"
    "// Halving the positions a pass and taking two passes is `gemv_nvfp4_k8v`'s own structure, one size down.\n"
    "extern \"C\" __global__ void gemv_nvfp4_k4s(const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32][16][4];\n"
    "  float * tab = tab_store;\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int) threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "  const int first = row_base + blockIdx.x * rows_per;\n"
    "  int live_rows = rows - first;\n"
    "  if (live_rows > rows_per) live_rows = rows_per;\n"
    "  const float * xp[4] = {x0, x1, x2, x3};\n"
    "  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {\n"
    "    const int g = (chunk * warps + warp) * 32 + lane;\n"
    "    const bool live = g < groups;\n"
    "    const int gg = live ? g : (groups - 1);\n"
    "    const int base16 = gg << 4;\n"
    "    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);\n"
    "    const u8 * srow0 = scales + ((long long) first) * groups + gg;\n"
    "    #pragma unroll\n"
    "    for (int half = 0; half < 2; ++half) {\n"
    "      float a0[16];\n"
    "      float a1[16];\n"
    "      const float4 * q0 = (const float4 *) (xp[half * 2 + 0] + base16);\n"
    "      const float4 * q1 = (const float4 *) (xp[half * 2 + 1] + base16);\n"
    "      #pragma unroll\n"
    "      for (int v = 0; v < 4; ++v) {\n"
    "        const float4 r0 = __ldg(q0 + v);\n"
    "        const float4 r1 = __ldg(q1 + v);\n"
    "        a0[4 * v + 0] = r0.x; a0[4 * v + 1] = r0.y; a0[4 * v + 2] = r0.z; a0[4 * v + 3] = r0.w;\n"
    "        a1[4 * v + 0] = r1.x; a1[4 * v + 1] = r1.y; a1[4 * v + 2] = r1.z; a1[4 * v + 3] = r1.w;\n"
    "      }\n"
    "      for (int i = 0; i < live_rows; ++i) {\n"
    "        const int ahead = i + 3;\n"
    "        if (ahead < live_rows) {\n"
    "          const void * pp = (const void *) (row0 + (long long) ahead * halfcols);\n"
    "          asm volatile(\"prefetch.global.L2 [%0];\" : : \"l\"(pp));\n"
    "        }\n"
    "        const uint2 cw = __ldg((const uint2 *) (row0 + (long long) i * halfcols));\n"
    "        const float sc = live ? ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts : 0.0f;\n"
    "        float s0 = 0.0f;\n"
    "        float s1 = 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int k = 0; k < 8; ++k) {\n"
    "          const u32 cwk = (k & 2) ? cw.y : cw.x;\n"
    "          const u8 byte = (u8) ((cwk >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "          const float w0 = tab[byte & 0x0fu];\n"
    "          const float w1 = tab[byte >> 4];\n"
    "          const int p = 2 * k;\n"
    "          s0 += w0 * a0[p] + w1 * a0[p + 1];\n"
    "          s1 += w0 * a1[p] + w1 * a1[p + 1];\n"
    "        }\n"
    "        s0 *= sc;\n"
    "        s1 *= sc;\n"
    "        #pragma unroll\n"
    "        for (int off = 16; off > 0; off >>= 1) {\n"
    "          s0 += __shfl_down_sync(0xffffffffu, s0, off);\n"
    "          s1 += __shfl_down_sync(0xffffffffu, s1, off);\n"
    "        }\n"
    "        if (lane == 0) {\n"
    "          if (chunk == 0) {\n"
    "            red[i][warp][half * 2 + 0] = s0;\n"
    "            red[i][warp][half * 2 + 1] = s1;\n"
    "          } else {\n"
    "            red[i][warp][half * 2 + 0] += s0;\n"
    "            red[i][warp][half * 2 + 1] += s1;\n"
    "          }\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int tid = threadIdx.x;\n"
    "  if (tid < 4) {\n"
    "    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      float acc = 0.0f;\n"
    "      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];\n"
    "      yp[r] = acc;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "// The same two-pass split as k4s, with the register budget forced instead of hoped for. `__launch_bounds__\n"
    "// (256, 4)` caps the kernel at 64 registers, which is four resident blocks and 32 warps where k4r runs 24\n"
    "// -- below the 40 the fit predicts but above the wall it is stuck against -- and the half loop is rolled\n"
    "// with two selects so the compiler cannot hoist the second pass's activation loads and hold all four\n"
    "// vectors live. k4s proved the arithmetic is free to split (bit-identical to k4m) and that the split alone\n"
    "// is not enough (568.7 GB/s against k4r's 595.0); this asks whether the warps were ever the lever.\n"
    "//\n"
    "// Cost if it wins: a row's codes read twice a row block, the tile back in L1. Cost if it loses: the same\n"
    "// 64-register cap held over a kernel that wanted more, which is how a spill shows up as a slower product.\n"
    "// The four blocks a multiprocessor bound is also why this kernel wants at most eight warps a block.\n"
    "extern \"C\" __global__ __launch_bounds__(256, 4) void gemv_nvfp4_k4t(\n"
    "                                          const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32][16][4];\n"
    "  float * tab = tab_store;\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int) threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "  const int first = row_base + blockIdx.x * rows_per;\n"
    "  int live_rows = rows - first;\n"
    "  if (live_rows > rows_per) live_rows = rows_per;\n"
    "  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {\n"
    "    const int g = (chunk * warps + warp) * 32 + lane;\n"
    "    const bool live = g < groups;\n"
    "    const int gg = live ? g : (groups - 1);\n"
    "    const int base16 = gg << 4;\n"
    "    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);\n"
    "    const u8 * srow0 = scales + ((long long) first) * groups + gg;\n"
    "    // Not unrolled on purpose. With the pass split unrolled, the compiler hoists the second pass's\n"
    "    // activation loads into the first pass and holds all four vectors live anyway, which is exactly the\n"
    "    // register budget this kernel exists to avoid: k4s measured 568.7 GB/s against k4r's 595.0, its code\n"
    "    // read paid twice and its warps unchanged. A rolled loop with two selects keeps 32 floats live.\n"
    "    #pragma unroll 1\n"
    "    for (int half = 0; half < 2; ++half) {\n"
    "      const float * xa = (half == 0) ? x0 : x2;\n"
    "      const float * xb = (half == 0) ? x1 : x3;\n"
    "      float a0[16];\n"
    "      float a1[16];\n"
    "      const float4 * q0 = (const float4 *) (xa + base16);\n"
    "      const float4 * q1 = (const float4 *) (xb + base16);\n"
    "      #pragma unroll\n"
    "      for (int v = 0; v < 4; ++v) {\n"
    "        const float4 r0 = __ldg(q0 + v);\n"
    "        const float4 r1 = __ldg(q1 + v);\n"
    "        a0[4 * v + 0] = r0.x; a0[4 * v + 1] = r0.y; a0[4 * v + 2] = r0.z; a0[4 * v + 3] = r0.w;\n"
    "        a1[4 * v + 0] = r1.x; a1[4 * v + 1] = r1.y; a1[4 * v + 2] = r1.z; a1[4 * v + 3] = r1.w;\n"
    "      }\n"
    "      for (int i = 0; i < live_rows; ++i) {\n"
    "        const int ahead = i + 3;\n"
    "        if (ahead < live_rows) {\n"
    "          const void * pp = (const void *) (row0 + (long long) ahead * halfcols);\n"
    "          asm volatile(\"prefetch.global.L2 [%0];\" : : \"l\"(pp));\n"
    "        }\n"
    "        const uint2 cw = __ldg((const uint2 *) (row0 + (long long) i * halfcols));\n"
    "        const float sc = live ? ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts : 0.0f;\n"
    "        float s0 = 0.0f;\n"
    "        float s1 = 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int k = 0; k < 8; ++k) {\n"
    "          const u32 cwk = (k & 2) ? cw.y : cw.x;\n"
    "          const u8 byte = (u8) ((cwk >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "          const float w0 = tab[byte & 0x0fu];\n"
    "          const float w1 = tab[byte >> 4];\n"
    "          const int p = 2 * k;\n"
    "          s0 += w0 * a0[p] + w1 * a0[p + 1];\n"
    "          s1 += w0 * a1[p] + w1 * a1[p + 1];\n"
    "        }\n"
    "        s0 *= sc;\n"
    "        s1 *= sc;\n"
    "        #pragma unroll\n"
    "        for (int off = 16; off > 0; off >>= 1) {\n"
    "          s0 += __shfl_down_sync(0xffffffffu, s0, off);\n"
    "          s1 += __shfl_down_sync(0xffffffffu, s1, off);\n"
    "        }\n"
    "        if (lane == 0) {\n"
    "          if (chunk == 0) {\n"
    "            red[i][warp][half * 2 + 0] = s0;\n"
    "            red[i][warp][half * 2 + 1] = s1;\n"
    "          } else {\n"
    "            red[i][warp][half * 2 + 0] += s0;\n"
    "            red[i][warp][half * 2 + 1] += s1;\n"
    "          }\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int tid = threadIdx.x;\n"
    "  if (tid < 4) {\n"
    "    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : y3));\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      float acc = 0.0f;\n"
    "      for (int w = 0; w < warps; ++w) acc += red[i][w][tid];\n"
    "      yp[r] = acc;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void gemv_nvfp4_k8v(const u8 * __restrict__ codes,\n"
    "                                          const u8 * __restrict__ scales,\n"
    "                                          const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                          const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                          const float * __restrict__ x4, const float * __restrict__ x5,\n"
    "                                          const float * __restrict__ x6, const float * __restrict__ x7,\n"
    "                                          float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                          float * __restrict__ y2, float * __restrict__ y3,\n"
    "                                          float * __restrict__ y4, float * __restrict__ y5,\n"
    "                                          float * __restrict__ y6, float * __restrict__ y7,\n"
    "                                          int rows, int cols, int rows_per, int row_base,\n"
    "                                          float ts) {\n"
    "  // A row a per-warp slot, sixteen warps deep, eight positions: 16 KB, the same table and the same\n"
    "  // fixed warp order at the join as k8m, so a row's sum never depends on how the blocks were\n"
    "  // scheduled.\n"
    "  __shared__ float tab_store[16];\n"
    "  __shared__ float red[32 * 16 * 8];\n"
    "  float * tab = tab_store;\n"
    "  if (threadIdx.x < 16) {\n"
    "    int nib = (int) threadIdx.x;\n"
    "    float mag = e2m1_magnitude(nib & 7);\n"
    "    tab[nib] = (nib & 8) ? -mag : mag;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int warps = blockDim.x >> 5;\n"
    "  const int groups = cols >> 4;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "  const int first = row_base + blockIdx.x * rows_per;\n"
    "  const float * xp[8] = {x0, x1, x2, x3, x4, x5, x6, x7};\n"
    "  for (int chunk = 0; chunk * warps * 32 < groups; ++chunk) {\n"
    "    const int g = (chunk * warps + warp) * 32 + lane;\n"
    "    const bool live = g < groups;\n"
    "    const int gg = live ? g : (groups - 1);\n"
    "    const int base16 = gg << 4;\n"
    "    const u8 * row0 = codes + ((long long) first) * halfcols + ((long long) gg << 3);\n"
    "    const u8 * srow0 = scales + ((long long) first) * groups + gg;\n"
    "    // Two passes, four positions each. The pointers are picked through a constant index because the\n"
    "    // loop is unrolled, which keeps them in registers; a runtime index would push the array into local\n"
    "    // memory and cost more than the activation tile it saves.\n"
    "    #pragma unroll\n"
    "    for (int half = 0; half < 2; ++half) {\n"
    "      float a0[16];\n"
    "      float a1[16];\n"
    "      float a2[16];\n"
    "      float a3[16];\n"
    "      // Sixteen floats a position is four 16-byte loads, and lane l's sixteen columns start at 64*l\n"
    "      // bytes, so a warp-load of one of those is a contiguous 2 KB run instead of sixteen strided\n"
    "      // sweeps. The base is 16-byte aligned because base16 is a multiple of sixteen floats.\n"
    "      const float4 * q0 = (const float4 *) (xp[half * 4 + 0] + base16);\n"
    "      const float4 * q1 = (const float4 *) (xp[half * 4 + 1] + base16);\n"
    "      const float4 * q2 = (const float4 *) (xp[half * 4 + 2] + base16);\n"
    "      const float4 * q3 = (const float4 *) (xp[half * 4 + 3] + base16);\n"
    "      #pragma unroll\n"
    "      for (int v = 0; v < 4; ++v) {\n"
    "        const float4 r0 = __ldg(q0 + v);\n"
    "        const float4 r1 = __ldg(q1 + v);\n"
    "        const float4 r2 = __ldg(q2 + v);\n"
    "        const float4 r3 = __ldg(q3 + v);\n"
    "        a0[4 * v + 0] = r0.x; a0[4 * v + 1] = r0.y; a0[4 * v + 2] = r0.z; a0[4 * v + 3] = r0.w;\n"
    "        a1[4 * v + 0] = r1.x; a1[4 * v + 1] = r1.y; a1[4 * v + 2] = r1.z; a1[4 * v + 3] = r1.w;\n"
    "        a2[4 * v + 0] = r2.x; a2[4 * v + 1] = r2.y; a2[4 * v + 2] = r2.z; a2[4 * v + 3] = r2.w;\n"
    "        a3[4 * v + 0] = r3.x; a3[4 * v + 1] = r3.y; a3[4 * v + 2] = r3.z; a3[4 * v + 3] = r3.w;\n"
    "      }\n"
    "      // Rows in pairs: both rows' code words and both scale bytes are in registers before either row's\n"
    "      // arithmetic begins. An odd `rows_per` loads its last row twice and contributes it once.\n"
    "      for (int i = 0; i < rows_per; i += 2) {\n"
    "        const int r = first + i;\n"
    "        if (r >= rows) break;\n"
    "        const bool second = (i + 1) < rows_per;\n"
    "        const int j = second ? (i + 1) : i;\n"
    "        const u32 * pa = (const u32 *) (row0 + (long long) i * halfcols);\n"
    "        const u32 * pb = (const u32 *) (row0 + (long long) j * halfcols);\n"
    "        const u32 c0a = __ldg(pa + 0);\n"
    "        const u32 c1a = __ldg(pa + 1);\n"
    "        const u32 c0b = __ldg(pb + 0);\n"
    "        const u32 c1b = __ldg(pb + 1);\n"
    "        const float sca = live ? (ue4m3b(__ldg(srow0 + (long long) i * groups)) * ts) : 0.0f;\n"
    "        const float scb = (second && live)\n"
    "                              ? (ue4m3b(__ldg(srow0 + (long long) j * groups)) * ts) : 0.0f;\n"
    "        float s0a = 0.0f, s1a = 0.0f, s2a = 0.0f, s3a = 0.0f;\n"
    "        float s0b = 0.0f, s1b = 0.0f, s2b = 0.0f, s3b = 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int k = 0; k < 8; ++k) {\n"
    "          const u32 wa = (k & 2) ? c1a : c0a;\n"
    "          const u32 wb = (k & 2) ? c1b : c0b;\n"
    "          const u8 ba = (u8) ((wa >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "          const u8 bb = (u8) ((wb >> ((((k & 1) ? ((k >> 2) + 2) : (k >> 2)) << 3))) & 0xffu);\n"
    "          const float f0a = tab[ba & 0x0fu];\n"
    "          const float f1a = tab[ba >> 4];\n"
    "          const float f0b = tab[bb & 0x0fu];\n"
    "          const float f1b = tab[bb >> 4];\n"
    "          const int p = 2 * k;\n"
    "          s0a += f0a * a0[p] + f1a * a0[p + 1];\n"
    "          s1a += f0a * a1[p] + f1a * a1[p + 1];\n"
    "          s2a += f0a * a2[p] + f1a * a2[p + 1];\n"
    "          s3a += f0a * a3[p] + f1a * a3[p + 1];\n"
    "          s0b += f0b * a0[p] + f1b * a0[p + 1];\n"
    "          s1b += f0b * a1[p] + f1b * a1[p + 1];\n"
    "          s2b += f0b * a2[p] + f1b * a2[p + 1];\n"
    "          s3b += f0b * a3[p] + f1b * a3[p + 1];\n"
    "        }\n"
    "        s0a *= sca; s1a *= sca; s2a *= sca; s3a *= sca;\n"
    "        s0b *= scb; s1b *= scb; s2b *= scb; s3b *= scb;\n"
    "        #pragma unroll\n"
    "        for (int off = 16; off > 0; off >>= 1) {\n"
    "          s0a += __shfl_down_sync(0xffffffffu, s0a, off);\n"
    "          s1a += __shfl_down_sync(0xffffffffu, s1a, off);\n"
    "          s2a += __shfl_down_sync(0xffffffffu, s2a, off);\n"
    "          s3a += __shfl_down_sync(0xffffffffu, s3a, off);\n"
    "          s0b += __shfl_down_sync(0xffffffffu, s0b, off);\n"
    "          s1b += __shfl_down_sync(0xffffffffu, s1b, off);\n"
    "          s2b += __shfl_down_sync(0xffffffffu, s2b, off);\n"
    "          s3b += __shfl_down_sync(0xffffffffu, s3b, off);\n"
    "        }\n"
    "        if (lane == 0) {\n"
    "          float * ta = red + (i * 16 + warp) * 8 + half * 4;\n"
    "          float * tb = red + (j * 16 + warp) * 8 + half * 4;\n"
    "          if (chunk == 0) {\n"
    "            ta[0] = s0a; ta[1] = s1a; ta[2] = s2a; ta[3] = s3a;\n"
    "            if (second) { tb[0] = s0b; tb[1] = s1b; tb[2] = s2b; tb[3] = s3b; }\n"
    "          } else {\n"
    "            ta[0] += s0a; ta[1] += s1a; ta[2] += s2a; ta[3] += s3a;\n"
    "            if (second) { tb[0] += s0b; tb[1] += s1b; tb[2] += s2b; tb[3] += s3b; }\n"
    "          }\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  // Eight threads a row: thread j sums position j over the warps in warp order, as k8m does.\n"
    "  const int tid = threadIdx.x;\n"
    "  if (tid < 8) {\n"
    "    float * yp = (tid == 0) ? y0 : ((tid == 1) ? y1 : ((tid == 2) ? y2 : ((tid == 3) ? y3 :\n"
    "                ((tid == 4) ? y4 : ((tid == 5) ? y5 : ((tid == 6) ? y6 : y7))))));\n"
    "    for (int i = 0; i < rows_per; ++i) {\n"
    "      const int r = first + i;\n"
    "      if (r >= rows) break;\n"
    "      float acc = 0.0f;\n"
    "      for (int w = 0; w < warps; ++w) acc += red[(i * 16 + w) * 8 + tid];\n"
    "      yp[r] = acc;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// The elementwise work of a layer, moved off the host: a norm, the SwiGLU product, and the residual\n"
    "// add. Each was 6656 or 19968 values a layer on the wrong side of the bus, and measured at 42.5 ms a\n"
    "// token against the products' 18.8 ms, which is why they are here.\n"
    "extern \"C\" __global__ void elem_norm(const float * __restrict__ src, const float * __restrict__ w,\n"
    "                                     float * __restrict__ dst, int n, float eps) {\n"
    "  // `1 / sqrt(mean(v^2) + eps)`, the epsilon inside the root, then the centred weight.\n"
    "  __shared__ float red[32];\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  __shared__ unsigned count;\n"
    "  __shared__ float total;\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];\n"
    "    total = t;\n"
    "    count = gridDim.x;\n"
    "    atomicAdd(&count, 0u);\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float inv = rsqrtf(total / (float) n + eps);\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[i]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// `silu(g) * u`, the SwiGLU gate, 19968 values a layer.\n"
    "extern \"C\" __global__ void elem_silu(const float * __restrict__ g, const float * __restrict__ u,\n"
    "                                     float * __restrict__ dst, int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float v = g[i];\n"
    "    dst[i] = (v / (1.0f + __expf(-v))) * u[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "// `x += y`, the residual.\n"
    "extern \"C\" __global__ void elem_add(float * __restrict__ x, const float * __restrict__ y, int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += y[i];\n"
    "}\n"
    "\n"
    "// --- the resident decode path ------------------------------------------------------------------\n"
    "// These five kernels exist so that a decode step never leaves the card. What they replace, and what each\n"
    "// of those round trips measured at, is in speed_probe.blood and HANDOFF.md.\n"
    "\n"
    "// dst = src * (1/sqrt(mean(src^2) + eps)) * w[woff ..], with w == 0 for a weightless norm. One block: the\n"
    "// sum needs a block reduction, so it cannot be a grid without a second kernel between them. `src` may be\n"
    "// `dst`: every read of src completes before the first write.\n"
    "extern \"C\" __global__ void res_norm(const float * __restrict__ src, const float * __restrict__ w,\n"
    "                                    float * __restrict__ dst, long long woff, int n, float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float total;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];\n"
    "    total = t;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float inv = rsqrtf(total / (float) n + eps);\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[woff + i]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// The four lanes through one launch: `blockIdx.z` is the lane, so each lane's reduction runs\n"
    "// with the same single-block, 1024-thread mapping `res_norm` used and the arithmetic is\n"
    "// bit-identical to four separate calls. `kv_attend_dev4` batches the attention the same way.\n"
    "extern \"C\" __global__ void res_norm4(const float * __restrict__ s0, const float * __restrict__ s1,\n"
    "                                      const float * __restrict__ s2, const float * __restrict__ s3,\n"
    "                                      const float * __restrict__ w0, const float * __restrict__ w1,\n"
    "                                      const float * __restrict__ w2, const float * __restrict__ w3,\n"
    "                                      float * __restrict__ d0, float * __restrict__ d1,\n"
    "                                      float * __restrict__ d2, float * __restrict__ d3,\n"
    "                                      long long woff, int n, float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float total;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : s3;\n"
    "  const float * w = (z == 0) ? w0 : (z == 1) ? w1 : (z == 2) ? w2 : w3;\n"
    "  float * dst = (z == 0) ? d0 : (z == 1) ? d1 : (z == 2) ? d2 : d3;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];\n"
    "    total = t;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float inv = rsqrtf(total / (float) n + eps);\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[woff + i]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// The four-lane elementwise kernels (PERFORMANCE.md 8.35): the same bodies as the\n"
    "// single-lane kernels with `blockIdx.z` the lane. Each lane keeps its kernel's exact\n"
    "// grid.x x blockDim.x mapping, so every lane's result is bit-identical to its own call.\n"
    "extern \"C\" __global__ void elem_add4(float * __restrict__ x0, float * __restrict__ x1,\n"
    "                                     float * __restrict__ x2, float * __restrict__ x3,\n"
    "                                     const float * __restrict__ y0, const float * __restrict__ y1,\n"
    "                                     const float * __restrict__ y2, const float * __restrict__ y3,\n"
    "                                     int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  float * x = (z == 0) ? x0 : (z == 1) ? x1 : (z == 2) ? x2 : x3;\n"
    "  const float * y = (z == 0) ? y0 : (z == 1) ? y1 : (z == 2) ? y2 : y3;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += y[i];\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void elem_silu4(const float * __restrict__ g0, const float * __restrict__ g1,\n"
    "                                       const float * __restrict__ g2, const float * __restrict__ g3,\n"
    "                                       const float * __restrict__ u0, const float * __restrict__ u1,\n"
    "                                       const float * __restrict__ u2, const float * __restrict__ u3,\n"
    "                                       float * __restrict__ dst0, float * __restrict__ dst1,\n"
    "                                       float * __restrict__ dst2, float * __restrict__ dst3,\n"
    "                                       int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  const float * g = (z == 0) ? g0 : (z == 1) ? g1 : (z == 2) ? g2 : g3;\n"
    "  const float * u = (z == 0) ? u0 : (z == 1) ? u1 : (z == 2) ? u2 : u3;\n"
    "  float * dst = (z == 0) ? dst0 : (z == 1) ? dst1 : (z == 2) ? dst2 : dst3;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float v = g[i];\n"
    "    dst[i] = (v / (1.0f + __expf(-v))) * u[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_gate4(float * __restrict__ o0, float * __restrict__ o1,\n"
    "                                    float * __restrict__ o2, float * __restrict__ o3,\n"
    "                                    const float * __restrict__ s0, const float * __restrict__ s1,\n"
    "                                    const float * __restrict__ s2, const float * __restrict__ s3,\n"
    "                                    long long goff, int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  float * out = (z == 0) ? o0 : (z == 1) ? o1 : (z == 2) ? o2 : o3;\n"
    "  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : s3;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float g = src[goff + i];\n"
    "    out[i] = out[i] * (1.0f / (1.0f + __expf(-g)));\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_copy4(float * __restrict__ d0, float * __restrict__ d1,\n"
    "                                    float * __restrict__ d2, float * __restrict__ d3,\n"
    "                                    long long doff,\n"
    "                                    const float * __restrict__ s0, const float * __restrict__ s1,\n"
    "                                    const float * __restrict__ s2, const float * __restrict__ s3,\n"
    "                                    long long soff, int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  float * dst = (z == 0) ? d0 : (z == 1) ? d1 : (z == 2) ? d2 : d3;\n"
    "  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : s3;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_qk4(float * __restrict__ q0, float * __restrict__ q1,\n"
    "                                   float * __restrict__ q2, float * __restrict__ q3,\n"
    "                                   float * __restrict__ k0, float * __restrict__ k1,\n"
    "                                   float * __restrict__ k2, float * __restrict__ k3,\n"
    "                                   const float * __restrict__ src0, const float * __restrict__ src1,\n"
    "                                   const float * __restrict__ src2, const float * __restrict__ src3,\n"
    "                                   long long koff, float qscale,\n"
    "                                   const float * __restrict__ cos0, const float * __restrict__ cos1,\n"
    "                                   const float * __restrict__ cos2, const float * __restrict__ cos3,\n"
    "                                   const float * __restrict__ sin0, const float * __restrict__ sin1,\n"
    "                                   const float * __restrict__ sin2, const float * __restrict__ sin3,\n"
    "                                   int dim, int nq, int nk, int rope, float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float inv;\n"
    "  const int z = blockIdx.z;\n"
    "  float * q = (z == 0) ? q0 : (z == 1) ? q1 : (z == 2) ? q2 : q3;\n"
    "  float * k = (z == 0) ? k0 : (z == 1) ? k1 : (z == 2) ? k2 : k3;\n"
    "  const float * src = (z == 0) ? src0 : (z == 1) ? src1 : (z == 2) ? src2 : src3;\n"
    "  const float * cos = (z == 0) ? cos0 : (z == 1) ? cos1 : (z == 2) ? cos2 : cos3;\n"
    "  const float * sin = (z == 0) ? sin0 : (z == 1) ? sin1 : (z == 2) ? sin2 : sin3;\n"
    "  const int blk = blockIdx.x;\n"
    "  const int isq = blk < nq;\n"
    "  const int h = isq ? blk : (blk - nq);\n"
    "  if (!isq && h >= nk) return;\n"
    "  const float * row = src + (isq ? (long long) h * dim : koff + (long long) h * dim);\n"
    "  float * dst = isq ? (q + (long long) h * dim) : (k + (long long) h * dim);\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += row[i] * row[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];\n"
    "    inv = rsqrtf(t / (float) dim + eps);\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float sc = inv * (isq ? qscale : 1.0f);\n"
    "  if (rope == 0) {\n"
    "    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = row[i] * sc;\n"
    "    return;\n"
    "  }\n"
    "  const int half = dim >> 1;\n"
    "  for (int i = threadIdx.x; i < half; i += blockDim.x) {\n"
    "    const float a = row[i] * sc;\n"
    "    const float b = row[i + half] * sc;\n"
    "    dst[i] = a * cos[i] - b * sin[i];\n"
    "    dst[i + half] = b * cos[i] + a * sin[i];\n"
    "  }\n"
    "}\n"

// The eight-position res_norm8 (8.69): the same body as the single-position
// kernel with `blockIdx.z` the position. Each position keeps its kernel's exact
// grid.x x blockDim.x mapping, so every position is bit-identical to its own call.
    "extern \"C\" __global__ void res_norm8(const float * __restrict__ s0,\n"
    "    const float * __restrict__ s1,\n"
    "    const float * __restrict__ s2,\n"
    "    const float * __restrict__ s3,\n"
    "    const float * __restrict__ s4,\n"
    "    const float * __restrict__ s5,\n"
    "    const float * __restrict__ s6,\n"
    "    const float * __restrict__ s7,\n"
    "    const float * __restrict__ w0,\n"
    "    const float * __restrict__ w1,\n"
    "    const float * __restrict__ w2,\n"
    "    const float * __restrict__ w3,\n"
    "    const float * __restrict__ w4,\n"
    "    const float * __restrict__ w5,\n"
    "    const float * __restrict__ w6,\n"
    "    const float * __restrict__ w7,\n"
    "    float * __restrict__ d0,\n"
    "    float * __restrict__ d1,\n"
    "    float * __restrict__ d2,\n"
    "    float * __restrict__ d3,\n"
    "    float * __restrict__ d4,\n"
    "    float * __restrict__ d5,\n"
    "    float * __restrict__ d6,\n"
    "    float * __restrict__ d7,\n"
    "    long long woff,\n"
    "    int n,\n"
    "    float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float total;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : (z == 3) ? s3 : (z == 4) ? s4 : (z == 5) ? s5 : (z == 6) ? s6 : s7;\n"
    "  const float * w = (z == 0) ? w0 : (z == 1) ? w1 : (z == 2) ? w2 : (z == 3) ? w3 : (z == 4) ? w4 : (z == 5) ? w5 : (z == 6) ? w6 : w7;\n"
    "  float * dst = (z == 0) ? d0 : (z == 1) ? d1 : (z == 2) ? d2 : (z == 3) ? d3 : (z == 4) ? d4 : (z == 5) ? d5 : (z == 6) ? d6 : d7;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];\n"
    "    total = t;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float inv = rsqrtf(total / (float) n + eps);\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[woff + i]);\n"
    "  }\n"
    "}\n"

// The eight-position elem_add8 (8.69): the same body as the single-position
// kernel with `blockIdx.z` the position. Each position keeps its kernel's exact
// grid.x x blockDim.x mapping, so every position is bit-identical to its own call.
    "extern \"C\" __global__ void elem_add8(float * __restrict__ x0,\n"
    "    float * __restrict__ x1,\n"
    "    float * __restrict__ x2,\n"
    "    float * __restrict__ x3,\n"
    "    float * __restrict__ x4,\n"
    "    float * __restrict__ x5,\n"
    "    float * __restrict__ x6,\n"
    "    float * __restrict__ x7,\n"
    "    const float * __restrict__ y0,\n"
    "    const float * __restrict__ y1,\n"
    "    const float * __restrict__ y2,\n"
    "    const float * __restrict__ y3,\n"
    "    const float * __restrict__ y4,\n"
    "    const float * __restrict__ y5,\n"
    "    const float * __restrict__ y6,\n"
    "    const float * __restrict__ y7,\n"
    "    int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  float * x = (z == 0) ? x0 : (z == 1) ? x1 : (z == 2) ? x2 : (z == 3) ? x3 : (z == 4) ? x4 : (z == 5) ? x5 : (z == 6) ? x6 : x7;\n"
    "  const float * y = (z == 0) ? y0 : (z == 1) ? y1 : (z == 2) ? y2 : (z == 3) ? y3 : (z == 4) ? y4 : (z == 5) ? y5 : (z == 6) ? y6 : y7;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += y[i];\n"
    "}\n"

// The eight-position elem_silu8 (8.69): the same body as the single-position
// kernel with `blockIdx.z` the position. Each position keeps its kernel's exact
// grid.x x blockDim.x mapping, so every position is bit-identical to its own call.
    "extern \"C\" __global__ void elem_silu8(const float * __restrict__ g0,\n"
    "    const float * __restrict__ g1,\n"
    "    const float * __restrict__ g2,\n"
    "    const float * __restrict__ g3,\n"
    "    const float * __restrict__ g4,\n"
    "    const float * __restrict__ g5,\n"
    "    const float * __restrict__ g6,\n"
    "    const float * __restrict__ g7,\n"
    "    const float * __restrict__ u0,\n"
    "    const float * __restrict__ u1,\n"
    "    const float * __restrict__ u2,\n"
    "    const float * __restrict__ u3,\n"
    "    const float * __restrict__ u4,\n"
    "    const float * __restrict__ u5,\n"
    "    const float * __restrict__ u6,\n"
    "    const float * __restrict__ u7,\n"
    "    float * __restrict__ dst0,\n"
    "    float * __restrict__ dst1,\n"
    "    float * __restrict__ dst2,\n"
    "    float * __restrict__ dst3,\n"
    "    float * __restrict__ dst4,\n"
    "    float * __restrict__ dst5,\n"
    "    float * __restrict__ dst6,\n"
    "    float * __restrict__ dst7,\n"
    "    int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  const float * g = (z == 0) ? g0 : (z == 1) ? g1 : (z == 2) ? g2 : (z == 3) ? g3 : (z == 4) ? g4 : (z == 5) ? g5 : (z == 6) ? g6 : g7;\n"
    "  const float * u = (z == 0) ? u0 : (z == 1) ? u1 : (z == 2) ? u2 : (z == 3) ? u3 : (z == 4) ? u4 : (z == 5) ? u5 : (z == 6) ? u6 : u7;\n"
    "  float * dst = (z == 0) ? dst0 : (z == 1) ? dst1 : (z == 2) ? dst2 : (z == 3) ? dst3 : (z == 4) ? dst4 : (z == 5) ? dst5 : (z == 6) ? dst6 : dst7;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float v = g[i];\n"
    "    dst[i] = (v / (1.0f + __expf(-v))) * u[i];\n"
    "  }\n"
    "}\n"

// The eight-position res_gate8 (8.69): the same body as the single-position
// kernel with `blockIdx.z` the position. Each position keeps its kernel's exact
// grid.x x blockDim.x mapping, so every position is bit-identical to its own call.
    "extern \"C\" __global__ void res_gate8(float * __restrict__ o0,\n"
    "    float * __restrict__ o1,\n"
    "    float * __restrict__ o2,\n"
    "    float * __restrict__ o3,\n"
    "    float * __restrict__ o4,\n"
    "    float * __restrict__ o5,\n"
    "    float * __restrict__ o6,\n"
    "    float * __restrict__ o7,\n"
    "    const float * __restrict__ s0,\n"
    "    const float * __restrict__ s1,\n"
    "    const float * __restrict__ s2,\n"
    "    const float * __restrict__ s3,\n"
    "    const float * __restrict__ s4,\n"
    "    const float * __restrict__ s5,\n"
    "    const float * __restrict__ s6,\n"
    "    const float * __restrict__ s7,\n"
    "    long long goff,\n"
    "    int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  float * out = (z == 0) ? o0 : (z == 1) ? o1 : (z == 2) ? o2 : (z == 3) ? o3 : (z == 4) ? o4 : (z == 5) ? o5 : (z == 6) ? o6 : o7;\n"
    "  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : (z == 3) ? s3 : (z == 4) ? s4 : (z == 5) ? s5 : (z == 6) ? s6 : s7;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float g = src[goff + i];\n"
    "    out[i] = out[i] * (1.0f / (1.0f + __expf(-g)));\n"
    "  }\n"
    "}\n"

// The eight-position res_copy8 (8.69): the same body as the single-position
// kernel with `blockIdx.z` the position. Each position keeps its kernel's exact
// grid.x x blockDim.x mapping, so every position is bit-identical to its own call.
    "extern \"C\" __global__ void res_copy8(float * __restrict__ d0,\n"
    "    float * __restrict__ d1,\n"
    "    float * __restrict__ d2,\n"
    "    float * __restrict__ d3,\n"
    "    float * __restrict__ d4,\n"
    "    float * __restrict__ d5,\n"
    "    float * __restrict__ d6,\n"
    "    float * __restrict__ d7,\n"
    "    long long doff,\n"
    "    const float * __restrict__ s0,\n"
    "    const float * __restrict__ s1,\n"
    "    const float * __restrict__ s2,\n"
    "    const float * __restrict__ s3,\n"
    "    const float * __restrict__ s4,\n"
    "    const float * __restrict__ s5,\n"
    "    const float * __restrict__ s6,\n"
    "    const float * __restrict__ s7,\n"
    "    long long soff,\n"
    "    int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const int z = blockIdx.z;\n"
    "  float * dst = (z == 0) ? d0 : (z == 1) ? d1 : (z == 2) ? d2 : (z == 3) ? d3 : (z == 4) ? d4 : (z == 5) ? d5 : (z == 6) ? d6 : d7;\n"
    "  const float * src = (z == 0) ? s0 : (z == 1) ? s1 : (z == 2) ? s2 : (z == 3) ? s3 : (z == 4) ? s4 : (z == 5) ? s5 : (z == 6) ? s6 : s7;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];\n"
    "}\n"

// The eight-position res_qk8 (8.69): the same body as the single-position
// kernel with `blockIdx.z` the position. Each position keeps its kernel's exact
// grid.x x blockDim.x mapping, so every position is bit-identical to its own call.
    "extern \"C\" __global__ void res_qk8(float * __restrict__ q0,\n"
    "    float * __restrict__ q1,\n"
    "    float * __restrict__ q2,\n"
    "    float * __restrict__ q3,\n"
    "    float * __restrict__ q4,\n"
    "    float * __restrict__ q5,\n"
    "    float * __restrict__ q6,\n"
    "    float * __restrict__ q7,\n"
    "    float * __restrict__ k0,\n"
    "    float * __restrict__ k1,\n"
    "    float * __restrict__ k2,\n"
    "    float * __restrict__ k3,\n"
    "    float * __restrict__ k4,\n"
    "    float * __restrict__ k5,\n"
    "    float * __restrict__ k6,\n"
    "    float * __restrict__ k7,\n"
    "    const float * __restrict__ src0,\n"
    "    const float * __restrict__ src1,\n"
    "    const float * __restrict__ src2,\n"
    "    const float * __restrict__ src3,\n"
    "    const float * __restrict__ src4,\n"
    "    const float * __restrict__ src5,\n"
    "    const float * __restrict__ src6,\n"
    "    const float * __restrict__ src7,\n"
    "    long long koff,\n"
    "    float qscale,\n"
    "    const float * __restrict__ cos0,\n"
    "    const float * __restrict__ cos1,\n"
    "    const float * __restrict__ cos2,\n"
    "    const float * __restrict__ cos3,\n"
    "    const float * __restrict__ cos4,\n"
    "    const float * __restrict__ cos5,\n"
    "    const float * __restrict__ cos6,\n"
    "    const float * __restrict__ cos7,\n"
    "    const float * __restrict__ sin0,\n"
    "    const float * __restrict__ sin1,\n"
    "    const float * __restrict__ sin2,\n"
    "    const float * __restrict__ sin3,\n"
    "    const float * __restrict__ sin4,\n"
    "    const float * __restrict__ sin5,\n"
    "    const float * __restrict__ sin6,\n"
    "    const float * __restrict__ sin7,\n"
    "    int dim,\n"
    "    int nq,\n"
    "    int nk,\n"
    "    int rope,\n"
    "    float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float inv;\n"
    "  const int z = blockIdx.z;\n"
    "  float * q = (z == 0) ? q0 : (z == 1) ? q1 : (z == 2) ? q2 : (z == 3) ? q3 : (z == 4) ? q4 : (z == 5) ? q5 : (z == 6) ? q6 : q7;\n"
    "  float * k = (z == 0) ? k0 : (z == 1) ? k1 : (z == 2) ? k2 : (z == 3) ? k3 : (z == 4) ? k4 : (z == 5) ? k5 : (z == 6) ? k6 : k7;\n"
    "  const float * src = (z == 0) ? src0 : (z == 1) ? src1 : (z == 2) ? src2 : (z == 3) ? src3 : (z == 4) ? src4 : (z == 5) ? src5 : (z == 6) ? src6 : src7;\n"
    "  const float * cos = (z == 0) ? cos0 : (z == 1) ? cos1 : (z == 2) ? cos2 : (z == 3) ? cos3 : (z == 4) ? cos4 : (z == 5) ? cos5 : (z == 6) ? cos6 : cos7;\n"
    "  const float * sin = (z == 0) ? sin0 : (z == 1) ? sin1 : (z == 2) ? sin2 : (z == 3) ? sin3 : (z == 4) ? sin4 : (z == 5) ? sin5 : (z == 6) ? sin6 : sin7;\n"
    "  const int blk = blockIdx.x;\n"
    "  const int isq = blk < nq;\n"
    "  const int h = isq ? blk : (blk - nq);\n"
    "  if (!isq && h >= nk) return;\n"
    "  const float * row = src + (isq ? (long long) h * dim : koff + (long long) h * dim);\n"
    "  float * dst = isq ? (q + (long long) h * dim) : (k + (long long) h * dim);\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += row[i] * row[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];\n"
    "    inv = rsqrtf(t / (float) dim + eps);\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float sc = inv * (isq ? qscale : 1.0f);\n"
    "  if (rope == 0) {\n"
    "    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = row[i] * sc;\n"
    "    return;\n"
    "  }\n"
    "  const int half = dim >> 1;\n"
    "  for (int i = threadIdx.x; i < half; i += blockDim.x) {\n"
    "    const float a = row[i] * sc;\n"
    "    const float b = row[i + half] * sc;\n"
    "    dst[i] = a * cos[i] - b * sin[i];\n"
    "    dst[i + half] = b * cos[i] + a * sin[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "// One block a head: the first `nq` blocks norm, scale and rotate a query head, the next `nk` a key head.\n"
    "// `src` holds q | gate | k | v by rows, so the key heads start at `koff`. The rotation is rotate-half, the\n"
    "// convention `rope_rotate_tab` uses: `cos[i]` and `sin[i]` turn `(i, i + dim/2)`.\n"
    "extern \"C\" __global__ void res_qk(float * __restrict__ q, float * __restrict__ k,\n"
    "                                  const float * __restrict__ src, long long koff, float qscale,\n"
    "                                  const float * __restrict__ cos, const float * __restrict__ sin,\n"
    "                                  int dim, int nq, int nk, int rope, float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float inv;\n"
    "  const int blk = blockIdx.x;\n"
    "  const int isq = blk < nq;\n"
    "  const int h = isq ? blk : (blk - nq);\n"
    "  if (!isq && h >= nk) return;\n"
    "  const float * row = src + (isq ? (long long) h * dim : koff + (long long) h * dim);\n"
    "  float * dst = isq ? (q + (long long) h * dim) : (k + (long long) h * dim);\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += row[i] * row[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];\n"
    "    inv = rsqrtf(t / (float) dim + eps);\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float sc = inv * (isq ? qscale : 1.0f);\n"
    "  if (rope == 0) {\n"
    "    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = row[i] * sc;\n"
    "    return;\n"
    "  }\n"
    "  const int half = dim >> 1;\n"
    "  for (int i = threadIdx.x; i < half; i += blockDim.x) {\n"
    "    const float a = row[i] * sc;\n"
    "    const float b = row[i + half] * sc;\n"
    "    dst[i] = a * cos[i] - b * sin[i];\n"
    "    dst[i + half] = b * cos[i] + a * sin[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "// out[i] *= sigmoid(src[goff + i]): the per-channel gate the attention output is multiplied by, read\n"
    "// straight out of the fused projection's gate rows.\n"
    "extern \"C\" __global__ void res_gate(float * __restrict__ out, const float * __restrict__ src,\n"
    "                                    long long goff, int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float g = src[goff + i];\n"
    "    out[i] = out[i] * (1.0f / (1.0f + __expf(-g)));\n"
    "  }\n"
    "}\n"
    "\n"
    "// dst[doff + i] = src[soff + i], which the value rows need: `kv_put` wants k and v adjacent.\n"
    "extern \"C\" __global__ void res_copy(float * __restrict__ dst, long long doff,\n"
    "                                    const float * __restrict__ src, long long soff, int n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];\n"
    "}\n"
    "\n"
    "// One LoRA projection, fused: y[yoff + r] += scale * sum_i b[r*rank+i] * (gate[goff+i] * sum_c a[i*k+c] * x[c]).\n"
    "// A warp a rank channel for the first product and every thread over the output rows for the second, so one\n"
    "// launch stands in for two matvecs and four round trips. The rank channels are multiplied by their gate\n"
    "// before the second product, which is where the gate belongs: multiplying the finished delta is a different\n"
    "// function whenever the channels differ, and glimmer_loop.blood's test pins that.\n"
    "extern \"C\" __global__ void res_lora(float * __restrict__ y, const float * __restrict__ x,\n"
    "                                    const float * __restrict__ a, const float * __restrict__ b,\n"
    "                                    const float * __restrict__ gate, long long goff, int k, int rank,\n"
    "                                    int out, long long yoff, float scale) {\n"
    "  __shared__ float h[32];\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (warp < rank) {\n"
    "    const float * row = a + (long long) warp * k;\n"
    "    float acc = 0.0f;\n"
    "    for (int c = lane; c < k; c += 32) acc += row[c] * x[c];\n"
    "    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "    if (lane == 0) h[warp] = acc * gate[goff + warp];\n"
    "  }\n"
    "  __syncthreads();\n"
    "  for (int r = threadIdx.x; r < out; r += blockDim.x) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * h[i];\n"
    "    y[yoff + r] += scale * s;\n"
    "  }\n"
    "}\n"
    "// --- the LoRA pair, split so that neither phase runs on one SM ---------------------------------------\n"
    "// The single-launch version below reads `a` -- 425 KB for the ffn projections -- on one block, which is\n"
    "// one SM, and a measured 52 us a projection: 5.8 ms of a 28 ms token across the core's sixteen layers.\n"
    "// These two launches share the work across the card and cost 2.4 us of launch each instead.\n"
    "\n"
    "extern \"C\" __global__ void res_lora_a(float * __restrict__ h, const float * __restrict__ x,\n"
    "                                      const float * __restrict__ a, const float * __restrict__ gate,\n"
    "                                      long long goff, int k, int rank) {\n"
    "  __shared__ float red[32];\n"
    "  const int i = blockIdx.x;\n"
    "  if (i >= rank) return;\n"
    "  const float * row = a + (long long)i * k;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (lane == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    h[i] = t * gate[goff + i];\n"
    "  }\n"
    "}\n"
    "\n"
    "// `y[yoff + r] += scale * sum_i b[r*rank+i] * h[i]`, an output row a thread.\n"
    "extern \"C\" __global__ void res_lora_b(float * __restrict__ y, const float * __restrict__ h,\n"
    "                                      const float * __restrict__ b, int rank, int out,\n"
    "                                      long long yoff, float scale) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long)r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * h[i];\n"
    "    y[yoff + r] += scale * s;\n"
    "  }\n"
    "}\n"
    "\n"
    "// --- a group of projections in one launch ---------------------------------------------------------\n"
    "// A launch here costs 6.6 us of critical path and the arithmetic it carries is a few hundred thousand\n"
    "// multiply-adds, so the pair for seven projections is fourteen launches and 96 us of nothing. The q, k and\n"
    "// v adapters share their input and their rank, and so do gate and up, so each group is one launch for the\n"
    "// first half of the pair and one for the second. The rank channels of a group sit at `slot * rank`.\n"
    "extern \"C\" __global__ void res_lora_a3(float * __restrict__ h, const float * __restrict__ x,\n"
    "                                       const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "                                       const float * __restrict__ a2, const float * __restrict__ gate,\n"
    "                                       long long goff, int k, int rank) {\n"
    "  __shared__ float red[32];\n"
    "  const int slot = blockIdx.x / rank;\n"
    "  const int i = blockIdx.x - slot * rank;\n"
    "  const float * a = slot == 0 ? a0 : (slot == 1 ? a1 : a2);\n"
    "  const float * row = a + (long long) i * k;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (lane == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    const int j = slot * rank + i;\n"
    "    h[j] = t * gate[goff + j];\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void res_lora_b3(float * __restrict__ y, const float * __restrict__ h,\n"
    "                                       const float * __restrict__ b0, const float * __restrict__ b1,\n"
    "                                       const float * __restrict__ b2, int rank, int out0, int out1,\n"
    "                                       int out2, long long yoff0, long long yoff1, long long yoff2,\n"
    "                                       int per, float scale) {\n"
    "  const int slot = blockIdx.x / per;\n"
    "  const int blk = blockIdx.x - slot * per;\n"
    "  const int out = slot == 0 ? out0 : (slot == 1 ? out1 : out2);\n"
    "  const float * b = slot == 0 ? b0 : (slot == 1 ? b1 : b2);\n"
    "  const long long yoff = slot == 0 ? yoff0 : (slot == 1 ? yoff1 : yoff2);\n"
    "  const float * hs = h + slot * rank;\n"
    "  const int stride = blockDim.x * per;\n"
    "  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];\n"
    "    y[yoff + r] += scale * s;\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void res_lora_a2(float * __restrict__ h, const float * __restrict__ x,\n"
    "                                       const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "                                       const float * __restrict__ gate, long long goff, int k, int rank) {\n"
    "  __shared__ float red[32];\n"
    "  const int slot = blockIdx.x / rank;\n"
    "  const int i = blockIdx.x - slot * rank;\n"
    "  const float * a = slot == 0 ? a0 : a1;\n"
    "  const float * row = a + (long long) i * k;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (lane == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    const int j = slot * rank + i;\n"
    "    h[j] = t * gate[goff + j];\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void res_lora_b2(float * __restrict__ y0, float * __restrict__ y1,\n"
    "                                       const float * __restrict__ h, const float * __restrict__ b0,\n"
    "                                       const float * __restrict__ b1, int rank, int out, int per,\n"
    "                                       long long yoff, float scale) {\n"
    "  const int slot = blockIdx.x / per;\n"
    "  const int blk = blockIdx.x - slot * per;\n"
    "  float * y = slot == 0 ? y0 : y1;\n"
    "  const float * b = slot == 0 ? b0 : b1;\n"
    "  const float * hs = h + slot * rank;\n"
    "  const int stride = blockDim.x * per;\n"
    "  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];\n"
    "    y[yoff + r] += scale * s;\n"
    "  }\n"
    "}\n"
    "// `dst[i] = cap * tanh(src[i] * mult / cap)`, the head's softcap. It was a loop over 202112 values on the\n"
    "// host, which is 1.3 ms of a 2.07 ms head.\n"
    "extern \"C\" __global__ void res_softcap(float * __restrict__ dst, const float * __restrict__ src, int n,\n"
    "                                       float mult, float cap) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  const float k = mult / cap;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    dst[i] = cap * tanhf(src[i] * k);\n"
    "  }\n"
    "}\n"
    "// Greedy row argmax of eight logits buffers: one block per row, first maximum wins ties\n"
    "// (the same convention as the host argmax/argmax_from). out[j] = row j's argmax index.\n"
    "// Replaces a verify's 8-row logits download and host scan with 32 bytes.\n"
    "extern \"C\" __global__ void logit_argmax8(const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "                                         const float * __restrict__ a2, const float * __restrict__ a3,\n"
    "                                         const float * __restrict__ a4, const float * __restrict__ a5,\n"
    "                                         const float * __restrict__ a6, const float * __restrict__ a7,\n"
    "                                         int n, unsigned int * __restrict__ out) {\n"
    "  __shared__ float sm[256];\n"
    "  __shared__ unsigned int si[256];\n"
    "  int b = (int) blockIdx.x;\n"
    "  const float * x = b == 0 ? a0 : b == 1 ? a1 : b == 2 ? a2 : b == 3 ? a3\n"
    "                  : b == 4 ? a4 : b == 5 ? a5 : b == 6 ? a6 : a7;\n"
    "  int i = (int) threadIdx.x;\n"
    "  float best = -3.402823466e38f;\n"
    "  unsigned int bi = 0u;\n"
    "  if (i < n) { best = x[i]; bi = (unsigned int) i; }\n"
    "  for (i += 256; i < n; i += 256) {\n"
    "    float v = x[i];\n"
    "    if (v > best) { best = v; bi = (unsigned int) i; }\n"
    "  }\n"
    "  sm[threadIdx.x] = best; si[threadIdx.x] = bi;\n"
    "  __syncthreads();\n"
    "  for (int st = 128; st > 0; st >>= 1) {\n"
    "    if ((int) threadIdx.x < st) {\n"
    "      float o = sm[threadIdx.x + st];\n"
    "      unsigned int oi = si[threadIdx.x + st];\n"
    "      if (o > sm[threadIdx.x] || (o == sm[threadIdx.x] && oi < si[threadIdx.x])) {\n"
    "        sm[threadIdx.x] = o; si[threadIdx.x] = oi;\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "  }\n"
    "  if (threadIdx.x == 0) out[b] = si[0];\n"
    "}\n"
    ;

// The four-lane attention pair, a separate source so the kernels above stay byte-unchanged.
// NVRTC compiles the two as one translation unit, so these see KVC_DIM and the rest.
static const char * BI_LORA_L4_SRC =
    "// --- the LoRA pair's four-lane forms (8.53) -------------------------------------------------------\n"
    "// The same kernels as the a3/b3/a2/b2/a/b group above, one block a lane: blockIdx.x is the\n"
    "// lane, blockIdx.y is the launch grid the single-lane kernel used. The weights (a, b) are\n"
    "// shared across lanes; the h, x, y and gate buffers are the lane's own. Nothing inside a\n"
    "// block moves, so each lane's result is bit-identical to its separate call.\n"
    "extern \"C\" __global__ void res_lora_a3_l4(\n"
    "    float * __restrict__ h0, float * __restrict__ h1,\n"
    "    float * __restrict__ h2, float * __restrict__ h3,\n"
    "    const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "    const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "    const float * __restrict__ a2, const float * __restrict__ gate0,\n"
    "    const float * __restrict__ gate1, const float * __restrict__ gate2,\n"
    "    const float * __restrict__ gate3, long long goff, int k, int rank) {\n"
    "  __shared__ float red[32];\n"
    "  const int lane = blockIdx.x;\n"
    "  float * h = (lane == 0) ? h0 : (lane == 1) ? h1 : (lane == 2) ? h2 : h3;\n"
    "  const float * x = (lane == 0) ? x0 : (lane == 1) ? x1 : (lane == 2) ? x2 : x3;\n"
    "  const float * gate = (lane == 0) ? gate0 : (lane == 1) ? gate1 : (lane == 2) ? gate2 : gate3;\n"
    "  const int slot = blockIdx.y / rank;\n"
    "  const int i = blockIdx.y - slot * rank;\n"
    "  const float * a = slot == 0 ? a0 : (slot == 1 ? a1 : a2);\n"
    "  const float * row = a + (long long) i * k;\n"
    "  const int tl = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (tl == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    const int j = slot * rank + i;\n"
    "    h[j] = t * gate[goff + j];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_b3_l4(\n"
    "    float * __restrict__ y0, float * __restrict__ y1,\n"
    "    float * __restrict__ y2, float * __restrict__ y3,\n"
    "    const float * __restrict__ h0, const float * __restrict__ h1,\n"
    "    const float * __restrict__ h2, const float * __restrict__ h3,\n"
    "    const float * __restrict__ b0, const float * __restrict__ b1,\n"
    "    const float * __restrict__ b2, int rank, int out0, int out1,\n"
    "    int out2, long long yoff0, long long yoff1, long long yoff2,\n"
    "    int per, float scale) {\n"
    "  const int lane = blockIdx.x;\n"
    "  float * y = (lane == 0) ? y0 : (lane == 1) ? y1 : (lane == 2) ? y2 : y3;\n"
    "  const float * h = (lane == 0) ? h0 : (lane == 1) ? h1 : (lane == 2) ? h2 : h3;\n"
    "  const int slot = blockIdx.y / per;\n"
    "  const int blk = blockIdx.y - slot * per;\n"
    "  const int out = slot == 0 ? out0 : (slot == 1 ? out1 : out2);\n"
    "  const float * b = slot == 0 ? b0 : (slot == 1 ? b1 : b2);\n"
    "  const long long yoff = slot == 0 ? yoff0 : (slot == 1 ? yoff1 : yoff2);\n"
    "  const float * hs = h + slot * rank;\n"
    "  const int stride = blockDim.x * per;\n"
    "  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];\n"
    "    y[yoff + r] += scale * s;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_a2_l4(\n"
    "    float * __restrict__ h0, float * __restrict__ h1,\n"
    "    float * __restrict__ h2, float * __restrict__ h3,\n"
    "    const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "    const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "    const float * __restrict__ gate0, const float * __restrict__ gate1,\n"
    "    const float * __restrict__ gate2, const float * __restrict__ gate3,\n"
    "    long long goff, int k, int rank) {\n"
    "  __shared__ float red[32];\n"
    "  const int lane = blockIdx.x;\n"
    "  float * h = (lane == 0) ? h0 : (lane == 1) ? h1 : (lane == 2) ? h2 : h3;\n"
    "  const float * x = (lane == 0) ? x0 : (lane == 1) ? x1 : (lane == 2) ? x2 : x3;\n"
    "  const float * gate = (lane == 0) ? gate0 : (lane == 1) ? gate1 : (lane == 2) ? gate2 : gate3;\n"
    "  const int slot = blockIdx.y / rank;\n"
    "  const int i = blockIdx.y - slot * rank;\n"
    "  const float * a = slot == 0 ? a0 : a1;\n"
    "  const float * row = a + (long long) i * k;\n"
    "  const int tl = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (tl == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    const int j = slot * rank + i;\n"
    "    h[j] = t * gate[goff + j];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_b2_l4(\n"
    "    float * __restrict__ y00, float * __restrict__ y01,\n"
    "    float * __restrict__ y10, float * __restrict__ y11,\n"
    "    float * __restrict__ y20, float * __restrict__ y21,\n"
    "    float * __restrict__ y30, float * __restrict__ y31,\n"
    "    const float * __restrict__ h0, const float * __restrict__ h1,\n"
    "    const float * __restrict__ h2, const float * __restrict__ h3,\n"
    "    const float * __restrict__ b0, const float * __restrict__ b1,\n"
    "    int rank, int out, int per, long long yoff, float scale) {\n"
    "  const int lane = blockIdx.x;\n"
    "  const int slot = blockIdx.y / per;\n"
    "  const int blk = blockIdx.y - slot * per;\n"
    "  float * y = (lane == 0) ? (slot == 0 ? y00 : y01)\n"
    "            : (lane == 1) ? (slot == 0 ? y10 : y11)\n"
    "            : (lane == 2) ? (slot == 0 ? y20 : y21)\n"
    "            : (slot == 0 ? y30 : y31);\n"
    "  const float * h = (lane == 0) ? h0 : (lane == 1) ? h1 : (lane == 2) ? h2 : h3;\n"
    "  const float * b = slot == 0 ? b0 : b1;\n"
    "  const float * hs = h + slot * rank;\n"
    "  const int stride = blockDim.x * per;\n"
    "  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];\n"
    "    y[yoff + r] += scale * s;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_a_l4(\n"
    "    float * __restrict__ h0, float * __restrict__ h1,\n"
    "    float * __restrict__ h2, float * __restrict__ h3,\n"
    "    const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "    const float * __restrict__ a, const float * __restrict__ gate0,\n"
    "    const float * __restrict__ gate1, const float * __restrict__ gate2,\n"
    "    const float * __restrict__ gate3, long long goff, int k, int rank) {\n"
    "  __shared__ float red[32];\n"
    "  const int lane = blockIdx.x;\n"
    "  float * h = (lane == 0) ? h0 : (lane == 1) ? h1 : (lane == 2) ? h2 : h3;\n"
    "  const float * x = (lane == 0) ? x0 : (lane == 1) ? x1 : (lane == 2) ? x2 : x3;\n"
    "  const float * gate = (lane == 0) ? gate0 : (lane == 1) ? gate1 : (lane == 2) ? gate2 : gate3;\n"
    "  const int i = blockIdx.y;\n"
    "  if (i >= rank) return;\n"
    "  const float * row = a + (long long) i * k;\n"
    "  const int tl = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += row[c] * x[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (tl == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    h[i] = t * gate[goff + i];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_b_l4(\n"
    "    float * __restrict__ y0, float * __restrict__ y1,\n"
    "    float * __restrict__ y2, float * __restrict__ y3,\n"
    "    const float * __restrict__ h0, const float * __restrict__ h1,\n"
    "    const float * __restrict__ h2, const float * __restrict__ h3,\n"
    "    const float * __restrict__ b, int rank, int out, long long yoff, float scale) {\n"
    "  const int lane = blockIdx.x;\n"
    "  float * y = (lane == 0) ? y0 : (lane == 1) ? y1 : (lane == 2) ? y2 : y3;\n"
    "  const float * h = (lane == 0) ? h0 : (lane == 1) ? h1 : (lane == 2) ? h2 : h3;\n"
    "  const int blk = blockIdx.y;\n"
    "  const int stride = blockDim.x * gridDim.y;\n"
    "  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * h[i];\n"
    "    y[yoff + r] += scale * s;\n"
    "  }\n"
    "}\n"
    ;

static const char * BI_KV_L4_SRC =
    "// Four lanes through one pair of launches. `kv_attn_partial` already reads `blockIdx.x` as a batch\n"
    "// index; this kernel reads it as the lane instead. The cells, the scales, the query, the partial\n"
    "// buffer and the span are selected from lane `b`'s own pointer, and everything inside the block is\n"
    "// the single-lane body unchanged, line for line. It exists because of a measured fill rather than a\n"
    "// guessed one: a windowed layer at a 2048-position ring is 32 position groups of two KV heads, so\n"
    "// the partial launch is 1 x 32 x 2 = 64 blocks of 512 threads against 170 multiprocessors that hold\n"
    "// two blocks each -- 19% of the card, and a four-lane step issues that same 64-block launch four\n"
    "// times, one lane after another, on one stream. As one launch the same work is 256 blocks. The\n"
    "// per-lane arithmetic, the group boundaries and the order the groups fold in are untouched, so each\n"
    "// lane's output is bit-identical to its single-lane call (PERFORMANCE.md section 8.6).\n"
    "extern \"C\" __global__ __launch_bounds__(512) void kv_attn_partial_l4(\n"
    "    const signed char * __restrict__ c0, const signed char * __restrict__ c1,\n"
    "    const signed char * __restrict__ c2, const signed char * __restrict__ c3,\n"
    "    const float * __restrict__ s0, const float * __restrict__ s1,\n"
    "    const float * __restrict__ s2, const float * __restrict__ s3,\n"
    "    const float * __restrict__ qq0, const float * __restrict__ qq1,\n"
    "    const float * __restrict__ qq2, const float * __restrict__ qq3,\n"
    "    float * __restrict__ p0, float * __restrict__ p1,\n"
    "    float * __restrict__ p2, float * __restrict__ p3,\n"
    "    long long npos0, long long npos1, long long npos2, long long npos3,\n"
    "    long long cap, long long windowed,\n"
    "    long long gr0, long long gr1, long long gr2, long long gr3, long long fp4) {\n"
    "  if (blockDim.x != 512) return;\n"
    "  const int b = blockIdx.x;\n"
    "  if (b < 0 || b > 3) return;\n"
    "  const signed char * cells = (b == 0) ? c0 : (b == 1) ? c1 : (b == 2) ? c2 : c3;\n"
    "  const float * scales = (b == 0) ? s0 : (b == 1) ? s1 : (b == 2) ? s2 : s3;\n"
    "  const float * q = (b == 0) ? qq0 : (b == 1) ? qq1 : (b == 2) ? qq2 : qq3;\n"
    "  float * part = (b == 0) ? p0 : (b == 1) ? p1 : (b == 2) ? p2 : p3;\n"
    "  long long npos = (b == 0) ? npos0 : (b == 1) ? npos1 : (b == 2) ? npos2 : npos3;\n"
    "  const long long groups = (b == 0) ? gr0 : (b == 1) ? gr1 : (b == 2) ? gr2 : gr3;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  // The grid is `max(groups)` deep so one launch can carry four lanes whose spans land in different\n"
    "  // rows of the span table; a block past a lane's own count would write past its partial buffer.\n"
    "  if ((long long) grp >= groups) return;\n"
    "  const int kvh = blockIdx.z;\n"
    "  const int qh = kvh * KVC_QPERKV + warp;\n"
    "  const int qbase = lane * 4;\n"
    "\n"
    "  // A windowed layer only reads the last `cap` positions, oldest first around its ring.\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = npos - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > npos) end = npos;\n"
    "\n"
    "  __shared__ float sc[16][KVC_CHUNK];\n"
    "  float * mine = sc[warp];\n"
    "  const float * qrow = q + qh * KVC_DIM;\n"
    "  const int psl = lane >> 3;\n"
    "  const int sub = lane & 7;\n"
    "  const int qoff = sub * 16;\n"
    "  const float4 qa = *(const float4 *) (qrow + qoff + 0);\n"
    "  const float4 qb = *(const float4 *) (qrow + qoff + 4);\n"
    "  const float4 qc = *(const float4 *) (qrow + qoff + 8);\n"
    "  const float4 qd = *(const float4 *) (qrow + qoff + 12);\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "\n"
    "  for (long long p0 = begin; p0 < end; p0 += KVC_CHUNK) {\n"
    "    long long p1 = p0 + KVC_CHUNK;\n"
    "    if (p1 > end) p1 = end;\n"
    "    const int np = (int) (p1 - p0);\n"
    "    const int npad = (np + 31) & ~31;\n"
    "    for (int i = 0; i < npad; i += 4) {\n"
    "      const int pi = i + psl;\n"
    "      const long long p = p0 + (pi < np ? pi : 0);\n"
    "      const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "      float dot = 0.0f;\n"
    "      if (fp4 == 1) {\n"
    "        const unsigned long long kb8 = *(const unsigned long long *) (cells + slot * 256 + kvh * 64 + sub * 8);\n"
    "        float d0, d1;\n"
    "        kv4_pair((unsigned) (kb8 & 0xffu), &d0, &d1);\n"
    "        dot = qa.x * d0 + qa.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 8) & 0xffu), &d0, &d1);\n"
    "        dot += qa.z * d0 + qa.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 16) & 0xffu), &d0, &d1);\n"
    "        dot += qb.x * d0 + qb.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 24) & 0xffu), &d0, &d1);\n"
    "        dot += qb.z * d0 + qb.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 32) & 0xffu), &d0, &d1);\n"
    "        dot += qc.x * d0 + qc.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 40) & 0xffu), &d0, &d1);\n"
    "        dot += qc.z * d0 + qc.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 48) & 0xffu), &d0, &d1);\n"
    "        dot += qd.x * d0 + qd.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 56) & 0xffu), &d0, &d1);\n"
    "        dot += qd.z * d0 + qd.w * d1;\n"
    "        dot *= kv4_sval(((const unsigned char *) scales)[slot * 32 + kvh * 16 + sub]);\n"
    "      } else if (fp4 == 2) {\n"
    "        const short * row = (const short *) cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const short4 ka = *(const short4 *) (row + 0);\n"
    "        const short4 kb = *(const short4 *) (row + 4);\n"
    "        const short4 kc = *(const short4 *) (row + 8);\n"
    "        const short4 kd = *(const short4 *) (row + 12);\n"
    "        dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z\n"
    "            + qa.w * (float) ka.w;\n"
    "        dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z\n"
    "             + qb.w * (float) kb.w;\n"
    "        dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z\n"
    "             + qc.w * (float) kc.w;\n"
    "        dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z\n"
    "             + qd.w * (float) kd.w;\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      } else if (fp4 == 3) {\n"
    "        // vibe/kv-fp8: E4M3 cells, 512 B a position and the same scales; decode in place.\n"
    "        const unsigned char * row = (const unsigned char *) cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const uchar4 ka = *(const uchar4 *) (row + 0);\n"
    "        const uchar4 kb = *(const uchar4 *) (row + 4);\n"
    "        const uchar4 kc = *(const uchar4 *) (row + 8);\n"
    "        const uchar4 kd = *(const uchar4 *) (row + 12);\n"
    "        dot = qa.x * kv8_val(ka.x) + qa.y * kv8_val(ka.y) + qa.z * kv8_val(ka.z)\n"
    "            + qa.w * kv8_val(ka.w);\n"
    "        dot += qb.x * kv8_val(kb.x) + qb.y * kv8_val(kb.y) + qb.z * kv8_val(kb.z)\n"
    "             + qb.w * kv8_val(kb.w);\n"
    "        dot += qc.x * kv8_val(kc.x) + qc.y * kv8_val(kc.y) + qc.z * kv8_val(kc.z)\n"
    "             + qc.w * kv8_val(kc.w);\n"
    "        dot += qd.x * kv8_val(kd.x) + qd.y * kv8_val(kd.y) + qd.z * kv8_val(kd.z)\n"
    "             + qd.w * kv8_val(kd.w);\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      } else {\n"
    "        const signed char * row = cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const char4 ka = *(const char4 *) (row + 0);\n"
    "        const char4 kb = *(const char4 *) (row + 4);\n"
    "        const char4 kc = *(const char4 *) (row + 8);\n"
    "        const char4 kd = *(const char4 *) (row + 12);\n"
    "        dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z\n"
    "            + qa.w * (float) ka.w;\n"
    "        dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z\n"
    "             + qb.w * (float) kb.w;\n"
    "        dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z\n"
    "             + qc.w * (float) kc.w;\n"
    "        dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z\n"
    "             + qd.w * (float) kd.w;\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      }\n"
    "      for (int off = 4; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n"
    "      if (sub == 0) mine[pi] = (pi < np) ? dot : -1.0e30f;\n"
    "    }\n"
    "    __syncwarp();\n"
    "    float cm = -1.0e30f;\n"
    "    for (int i = lane; i < npad; i += 32) cm = fmaxf(cm, mine[i]);\n"
    "    for (int off = 16; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, off));\n"
    "    const float mn = fmaxf(m, cm);\n"
    "    const float corr = KV_EXP(m - mn);\n"
    "    l *= corr;\n"
    "    acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;\n"
    "    m = mn;\n"
    "    float sum = 0.0f;\n"
    "    for (int i = lane; i < npad; i += 32) {\n"
    "      const float e = KV_EXP(mine[i] - m);\n"
    "      mine[i] = e;\n"
    "      sum += e;\n"
    "    }\n"
    "    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);\n"
    "    l += sum;\n"
    "    __syncwarp();\n"
    "    for (int i = 0; i < np; i += 4) {\n"
    "      for (int k = 0; k < 4; ++k) {\n"
    "        const int ip = (i + k < np) ? (i + k) : (np - 1);\n"
    "        const long long p = p0 + ip;\n"
    "        const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "        if (fp4 == 1) {\n"
    "          const int sg = qbase >> 4, so = qbase & 15;\n"
    "          const unsigned short vb = *(const unsigned short *) (cells + slot * 256 + 128 + kvh * 64 + sg * 8 + (so >> 1));\n"
    "          const float w = (i + k < np)\n"
    "              ? (mine[ip] * kv4_sval(((const unsigned char *) scales)[slot * 32 + kvh * 16 + 8 + sg])) : 0.0f;\n"
    "          float v0, v1, v2, v3;\n"
    "          kv4_pair((unsigned) (vb & 0xffu), &v0, &v1);\n"
    "          kv4_pair((unsigned) ((vb >> 8) & 0xffu), &v2, &v3);\n"
    "          acc0 += w * v0;\n"
    "          acc1 += w * v1;\n"
    "          acc2 += w * v2;\n"
    "          acc3 += w * v3;\n"
    "        } else if (fp4 == 2) {\n"
    "          const short * row = (const short *) cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const short4 pv = *(const short4 *) (row + qbase);\n"
    "          acc0 += w * (float) pv.x;\n"
    "          acc1 += w * (float) pv.y;\n"
    "          acc2 += w * (float) pv.z;\n"
    "          acc3 += w * (float) pv.w;\n"
    "        } else if (fp4 == 3) {\n"
    "          const unsigned char * row = (const unsigned char *) cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const uchar4 pv = *(const uchar4 *) (row + qbase);\n"
    "          acc0 += w * kv8_val(pv.x);\n"
    "          acc1 += w * kv8_val(pv.y);\n"
    "          acc2 += w * kv8_val(pv.z);\n"
    "          acc3 += w * kv8_val(pv.w);\n"
    "        } else {\n"
    "          const signed char * row = cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const char4 pv = *(const char4 *) (row + qbase);\n"
    "          acc0 += w * (float) pv.x;\n"
    "          acc1 += w * (float) pv.y;\n"
    "          acc2 += w * (float) pv.z;\n"
    "          acc3 += w * (float) pv.w;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncwarp();\n"
    "  }\n"
    "\n"
    "  // Each lane owns its whole partial buffer, so there is no batch offset here: lane `b`'s block\n"
    "  // writes the row a single-lane call writes.\n"
    "  float * out = part + (((long long) qh) * groups + grp) * (KVC_DIM + 2);\n"
    "  if (lane == 0) {\n"
    "    out[0] = m;\n"
    "    out[1] = l;\n"
    "  }\n"
    "  out[2 + qbase + 0] = acc0;\n"
    "  out[2 + qbase + 1] = acc1;\n"
    "  out[2 + qbase + 2] = acc2;\n"
    "  out[2 + qbase + 3] = acc3;\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(512) void kv_attn_partial_l4_pos(\n"
    "    const signed char * __restrict__ c0, const signed char * __restrict__ c1,\n"
    "    const signed char * __restrict__ c2, const signed char * __restrict__ c3,\n"
    "    const float * __restrict__ s0, const float * __restrict__ s1,\n"
    "    const float * __restrict__ s2, const float * __restrict__ s3,\n"
    "    const float * __restrict__ qq0, const float * __restrict__ qq1,\n"
    "    const float * __restrict__ qq2, const float * __restrict__ qq3,\n"
    "    float * __restrict__ p0, float * __restrict__ p1,\n"
    "    float * __restrict__ p2, float * __restrict__ p3,\n"
    "    const long long * __restrict__ npos_tab,\n"
    "    long long cap, long long windowed,\n"
    "    long long gr0, long long gr1, long long gr2, long long gr3, long long fp4) {\n"
    "  if (blockDim.x != 512) return;\n"
    "  const int b = blockIdx.x;\n"
    "  if (b < 0 || b > 3) return;\n"
    "  const signed char * cells = (b == 0) ? c0 : (b == 1) ? c1 : (b == 2) ? c2 : c3;\n"
    "  const float * scales = (b == 0) ? s0 : (b == 1) ? s1 : (b == 2) ? s2 : s3;\n"
    "  const float * q = (b == 0) ? qq0 : (b == 1) ? qq1 : (b == 2) ? qq2 : qq3;\n"
    "  float * part = (b == 0) ? p0 : (b == 1) ? p1 : (b == 2) ? p2 : p3;\n"
    "  const long long npos = npos_tab[b];\n"
    "  const long long groups = (b == 0) ? gr0 : (b == 1) ? gr1 : (b == 2) ? gr2 : gr3;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  // The grid is `max(groups)` deep so one launch can carry four lanes whose spans land in different\n"
    "  // rows of the span table; a block past a lane's own count would write past its partial buffer.\n"
    "  if ((long long) grp >= groups) return;\n"
    "  const int kvh = blockIdx.z;\n"
    "  const int qh = kvh * KVC_QPERKV + warp;\n"
    "  const int qbase = lane * 4;\n"
    "\n"
    "  // A windowed layer only reads the last `cap` positions, oldest first around its ring.\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = npos - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > npos) end = npos;\n"
    "\n"
    "  __shared__ float sc[16][KVC_CHUNK];\n"
    "  float * mine = sc[warp];\n"
    "  const float * qrow = q + qh * KVC_DIM;\n"
    "  const int psl = lane >> 3;\n"
    "  const int sub = lane & 7;\n"
    "  const int qoff = sub * 16;\n"
    "  const float4 qa = *(const float4 *) (qrow + qoff + 0);\n"
    "  const float4 qb = *(const float4 *) (qrow + qoff + 4);\n"
    "  const float4 qc = *(const float4 *) (qrow + qoff + 8);\n"
    "  const float4 qd = *(const float4 *) (qrow + qoff + 12);\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "\n"
    "  for (long long p0 = begin; p0 < end; p0 += KVC_CHUNK) {\n"
    "    long long p1 = p0 + KVC_CHUNK;\n"
    "    if (p1 > end) p1 = end;\n"
    "    const int np = (int) (p1 - p0);\n"
    "    const int npad = (np + 31) & ~31;\n"
    "    for (int i = 0; i < npad; i += 4) {\n"
    "      const int pi = i + psl;\n"
    "      const long long p = p0 + (pi < np ? pi : 0);\n"
    "      const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "      float dot = 0.0f;\n"
    "      if (fp4 == 1) {\n"
    "        const unsigned long long kb8 = *(const unsigned long long *) (cells + slot * 256 + kvh * 64 + sub * 8);\n"
    "        float d0, d1;\n"
    "        kv4_pair((unsigned) (kb8 & 0xffu), &d0, &d1);\n"
    "        dot = qa.x * d0 + qa.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 8) & 0xffu), &d0, &d1);\n"
    "        dot += qa.z * d0 + qa.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 16) & 0xffu), &d0, &d1);\n"
    "        dot += qb.x * d0 + qb.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 24) & 0xffu), &d0, &d1);\n"
    "        dot += qb.z * d0 + qb.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 32) & 0xffu), &d0, &d1);\n"
    "        dot += qc.x * d0 + qc.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 40) & 0xffu), &d0, &d1);\n"
    "        dot += qc.z * d0 + qc.w * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 48) & 0xffu), &d0, &d1);\n"
    "        dot += qd.x * d0 + qd.y * d1;\n"
    "        kv4_pair((unsigned) ((kb8 >> 56) & 0xffu), &d0, &d1);\n"
    "        dot += qd.z * d0 + qd.w * d1;\n"
    "        dot *= kv4_sval(((const unsigned char *) scales)[slot * 32 + kvh * 16 + sub]);\n"
    "      } else if (fp4 == 2) {\n"
    "        const short * row = (const short *) cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const short4 ka = *(const short4 *) (row + 0);\n"
    "        const short4 kb = *(const short4 *) (row + 4);\n"
    "        const short4 kc = *(const short4 *) (row + 8);\n"
    "        const short4 kd = *(const short4 *) (row + 12);\n"
    "        dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z\n"
    "            + qa.w * (float) ka.w;\n"
    "        dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z\n"
    "             + qb.w * (float) kb.w;\n"
    "        dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z\n"
    "             + qc.w * (float) kc.w;\n"
    "        dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z\n"
    "             + qd.w * (float) kd.w;\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      } else if (fp4 == 3) {\n"
    "        // vibe/kv-fp8: E4M3 cells, 512 B a position and the same scales; decode in place.\n"
    "        const unsigned char * row = (const unsigned char *) cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const uchar4 ka = *(const uchar4 *) (row + 0);\n"
    "        const uchar4 kb = *(const uchar4 *) (row + 4);\n"
    "        const uchar4 kc = *(const uchar4 *) (row + 8);\n"
    "        const uchar4 kd = *(const uchar4 *) (row + 12);\n"
    "        dot = qa.x * kv8_val(ka.x) + qa.y * kv8_val(ka.y) + qa.z * kv8_val(ka.z)\n"
    "            + qa.w * kv8_val(ka.w);\n"
    "        dot += qb.x * kv8_val(kb.x) + qb.y * kv8_val(kb.y) + qb.z * kv8_val(kb.z)\n"
    "             + qb.w * kv8_val(kb.w);\n"
    "        dot += qc.x * kv8_val(kc.x) + qc.y * kv8_val(kc.y) + qc.z * kv8_val(kc.z)\n"
    "             + qc.w * kv8_val(kc.w);\n"
    "        dot += qd.x * kv8_val(kd.x) + qd.y * kv8_val(kd.y) + qd.z * kv8_val(kd.z)\n"
    "             + qd.w * kv8_val(kd.w);\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      } else {\n"
    "        const signed char * row = cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "        const char4 ka = *(const char4 *) (row + 0);\n"
    "        const char4 kb = *(const char4 *) (row + 4);\n"
    "        const char4 kc = *(const char4 *) (row + 8);\n"
    "        const char4 kd = *(const char4 *) (row + 12);\n"
    "        dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z\n"
    "            + qa.w * (float) ka.w;\n"
    "        dot += qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z\n"
    "             + qb.w * (float) kb.w;\n"
    "        dot += qc.x * (float) kc.x + qc.y * (float) kc.y + qc.z * (float) kc.z\n"
    "             + qc.w * (float) kc.w;\n"
    "        dot += qd.x * (float) kd.x + qd.y * (float) kd.y + qd.z * (float) kd.z\n"
    "             + qd.w * (float) kd.w;\n"
    "        dot *= scales[slot * 4 + kvh];\n"
    "      }\n"
    "      for (int off = 4; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n"
    "      if (sub == 0) mine[pi] = (pi < np) ? dot : -1.0e30f;\n"
    "    }\n"
    "    __syncwarp();\n"
    "    float cm = -1.0e30f;\n"
    "    for (int i = lane; i < npad; i += 32) cm = fmaxf(cm, mine[i]);\n"
    "    for (int off = 16; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, off));\n"
    "    const float mn = fmaxf(m, cm);\n"
    "    const float corr = KV_EXP(m - mn);\n"
    "    l *= corr;\n"
    "    acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;\n"
    "    m = mn;\n"
    "    float sum = 0.0f;\n"
    "    for (int i = lane; i < npad; i += 32) {\n"
    "      const float e = KV_EXP(mine[i] - m);\n"
    "      mine[i] = e;\n"
    "      sum += e;\n"
    "    }\n"
    "    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);\n"
    "    l += sum;\n"
    "    __syncwarp();\n"
    "    for (int i = 0; i < np; i += 4) {\n"
    "      for (int k = 0; k < 4; ++k) {\n"
    "        const int ip = (i + k < np) ? (i + k) : (np - 1);\n"
    "        const long long p = p0 + ip;\n"
    "        const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "        if (fp4 == 1) {\n"
    "          const int sg = qbase >> 4, so = qbase & 15;\n"
    "          const unsigned short vb = *(const unsigned short *) (cells + slot * 256 + 128 + kvh * 64 + sg * 8 + (so >> 1));\n"
    "          const float w = (i + k < np)\n"
    "              ? (mine[ip] * kv4_sval(((const unsigned char *) scales)[slot * 32 + kvh * 16 + 8 + sg])) : 0.0f;\n"
    "          float v0, v1, v2, v3;\n"
    "          kv4_pair((unsigned) (vb & 0xffu), &v0, &v1);\n"
    "          kv4_pair((unsigned) ((vb >> 8) & 0xffu), &v2, &v3);\n"
    "          acc0 += w * v0;\n"
    "          acc1 += w * v1;\n"
    "          acc2 += w * v2;\n"
    "          acc3 += w * v3;\n"
    "        } else if (fp4 == 2) {\n"
    "          const short * row = (const short *) cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const short4 pv = *(const short4 *) (row + qbase);\n"
    "          acc0 += w * (float) pv.x;\n"
    "          acc1 += w * (float) pv.y;\n"
    "          acc2 += w * (float) pv.z;\n"
    "          acc3 += w * (float) pv.w;\n"
    "        } else if (fp4 == 3) {\n"
    "          const unsigned char * row = (const unsigned char *) cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const uchar4 pv = *(const uchar4 *) (row + qbase);\n"
    "          acc0 += w * kv8_val(pv.x);\n"
    "          acc1 += w * kv8_val(pv.y);\n"
    "          acc2 += w * kv8_val(pv.z);\n"
    "          acc3 += w * kv8_val(pv.w);\n"
    "        } else {\n"
    "          const signed char * row = cells + slot * 512 + 256 + kvh * KVC_DIM;\n"
    "          const float w = (i + k < np) ? (mine[ip] * scales[slot * 4 + 2 + kvh]) : 0.0f;\n"
    "          const char4 pv = *(const char4 *) (row + qbase);\n"
    "          acc0 += w * (float) pv.x;\n"
    "          acc1 += w * (float) pv.y;\n"
    "          acc2 += w * (float) pv.z;\n"
    "          acc3 += w * (float) pv.w;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncwarp();\n"
    "  }\n"
    "\n"
    "  // Each lane owns its whole partial buffer, so there is no batch offset here: lane `b`'s block\n"
    "  // writes the row a single-lane call writes.\n"
    "  float * out = part + (((long long) qh) * groups + grp) * (KVC_DIM + 2);\n"
    "  if (lane == 0) {\n"
    "    out[0] = m;\n"
    "    out[1] = l;\n"
    "  }\n"
    "  out[2 + qbase + 0] = acc0;\n"
    "  out[2 + qbase + 1] = acc1;\n"
    "  out[2 + qbase + 2] = acc2;\n"
    "  out[2 + qbase + 3] = acc3;\n"
    "}\n"
    "\n"
    "// The fold for the same four lanes: block `b * 32 + h` folds head `h` of lane `b`, in group index\n"
    "// order, exactly as the single-lane fold does. Reading a lane's own partial buffer is the only\n"
    "// change, so a lane's result cannot move.\n"
    "extern \"C\" __global__ void kv_attn_combine_l4(const float * __restrict__ p0,\n"
    "                                             const float * __restrict__ p1,\n"
    "                                             const float * __restrict__ p2,\n"
    "                                             const float * __restrict__ p3,\n"
    "                                             float * __restrict__ o0, float * __restrict__ o1,\n"
    "                                             float * __restrict__ o2, float * __restrict__ o3,\n"
    "                                             long long gr0, long long gr1,\n"
    "                                             long long gr2, long long gr3) {\n"
    "  const int b = blockIdx.x >> 5;\n"
    "  const int h = blockIdx.x & 31;\n"
    "  if (b > 3) return;\n"
    "  const float * part = (b == 0) ? p0 : (b == 1) ? p1 : (b == 2) ? p2 : p3;\n"
    "  float * out = (b == 0) ? o0 : (b == 1) ? o1 : (b == 2) ? o2 : o3;\n"
    "  const long long groups = (b == 0) ? gr0 : (b == 1) ? gr1 : (b == 2) ? gr2 : gr3;\n"
    "  const int d = threadIdx.x;\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float a = 0.0f;\n"
    "  for (long long g = 0; g < groups; ++g) {\n"
    "    const float * pg = part + (((long long) h) * groups + g) * (KVC_DIM + 2);\n"
    "    const float mg = pg[0];\n"
    "    const float lg = pg[1];\n"
    "    if (lg <= 0.0f) continue;\n"
    "    const float mn = fmaxf(m, mg);\n"
    "    const float c1 = KV_EXP(m - mn);\n"
    "    const float c2 = KV_EXP(mg - mn);\n"
    "    l = l * c1 + lg * c2;\n"
    "    a = a * c1 + pg[2 + d] * c2;\n"
    "    m = mn;\n"
    "  }\n"
    "  out[h * KVC_DIM + d] = (l == 0.0f) ? 0.0f : (a / l);\n"
    "}\n"
    ;

static int32_t g_kernel_state = 0;   // 0 = not tried, 1 = ready, negative = the failure
static void * g_kernel_module = 0;
static void * g_kernel_dequant = 0;
static void * g_kernel_gemv = 0;
static void * g_kernel_gemv_nv4 = 0;
static void * g_kernel_read = 0;
static void * g_kernel_kv_put = 0;
static void * g_kernel_kv_put_l4 = 0;
static void * g_kernel_kv_partial = 0;
static void * g_kernel_kv_partial_i16 = 0;
static void * g_kernel_kv_partial_f = 0;
static void * g_kernel_kv_partial_m = 0;
static void * g_kernel_kv_combine_p64 = 0;
static void * g_kernel_kv_combine_p64b = 0;
static void * g_kernel_kv_put_b64 = 0;
static void * g_kernel_kv_snap_b64 = 0;
static void * g_kernel_kv_partial_h32 = 0;
static void * g_kernel_kv_partial_h32_r16 = 0;
static void * g_kernel_kv_partial_h32_f32 = 0;
/* BLOOD_ATTN_H32_F32 (default off): -1 until the first launch reads the env, then 0/1 --
   1 selects kv_attn_partial_h32_f32 (split-f16 Q/P) over the shipped kv_attn_partial_h32
   in bi_kv_attn_batch_h32.  bi_kv_set_h32_f32 overrides it at runtime so a gate can run both
   arms in one process. */
static int g_attn_h32_f32 = -1;
/* BLOOD_ATTN_H32_F32_WIN (default off): -1 until the first launch reads the env, then 0/1 --
   1 selects kv_attn_partial_h32_f32 in bi_kv_attn_batch_h32 ONLY for windowed layers (the
   launch's `windowed` argument, which the caller sets from the layer's is_window); global
   layers keep the shipped kv_attn_partial_h32.  BLOOD_ATTN_H32_F32 (all layers) wins when
   both are set.  bi_kv_set_h32_f32_win overrides it at runtime so a gate can run both arms
   in one process. */
static int g_attn_h32_f32_win = -1;
/* BLOOD_ATTN_PREFILL_F32 (default off): -1 until the first launch reads the env, then 0/1 --
   1 selects kv_attn_partial_h32_f32 in bi_kv_attn_batch_h32 on EVERY layer, windowed and
   global alike (WORKPLAN-R2 item B3: extends BLOOD_ATTN_H32_F32_WIN beyond the windowed
   layers, so the prefill chunk attention runs in f32 on all layers and the stored KV is
   not degraded by f16 prefill chunks).  BLOOD_ATTN_H32_F32 (all layers) is the same
   selection; BLOOD_ATTN_H32_F32_WIN still applies only when both all-layer flags are off.
   bi_kv_set_prefill_f32 overrides it at runtime so a gate can run both arms in one process. */
static int g_attn_prefill_f32 = -1;
/* BLOOD_DFLASH_ATTN_SPLIT (default off): -1 until the first dflash_attn launch reads the
   env, then the split count -- 0 runs the shipped single-kernel dflash_attn, 2..16 runs
   dflash_attn_split over that many contiguous key chunks of the window followed by
   dflash_attn_combine.  bi_dflash_attn_set_split overrides it at runtime so a gate can run
   both arms in one process. */
static int g_dflash_attn_split = -1;
/* Persistent split-K partial workspace, allocated once on the first split launch (the
   g_xh_ws pattern): n 16 * 32 q heads * 16 splits * (128 o + 2 m/l) floats. */
static void * g_dfa_part = 0;
static void * g_kernel_kv_partial_mp2 = 0;
static void * g_kernel_kv_partial_mp4 = 0;
static void * g_kernel_kv_partial_mp8 = 0;
static void * g_kernel_kv_combine = 0;
static void * g_kernel_kv_combine_i16 = 0;
static void * g_kernel_kv_partial_l4 = 0;
static void * g_kernel_kv_partial_m4 = 0;
static void * g_kernel_kv_put_l4_pos = 0;
static void * g_kernel_kv_put_b8 = 0;
static void * g_kernel_kv_snap_b8 = 0;
static void * g_kernel_kv_snap_i16 = 0;
static void * g_kernel_kv_snap_xfer = 0;
static void * g_kernel_kv_partial_l4_pos = 0;
static void * g_kernel_kv_partial_m4_pos = 0;
static void * g_kernel_loop_mixer_l4 = 0;
static void * g_kernel_loop_entry_l4 = 0;
static void * g_kernel_loop_mixer_l8 = 0;
static void * g_kernel_loop_entry_l8 = 0;
static void * g_kernel_kv_combine_l4 = 0;
static void * g_kernel_gemv_nv4_l4 = 0;
static void * g_kernel_gemv_nv4_k4m = 0;
static void * g_kernel_gemv_nv4_k8m = 0;
static void * g_kernel_gemm_wm = 0;
static void * g_kernel_gemm_k4 = 0;
static void * g_kernel_gemm_tma = 0;
static void * g_kernel_gemm_w4a16 = 0;
static void * g_kernel_gemm_w8a16 = 0;
static void * g_kernel_gemm_p64 = 0;
static void * g_kernel_a4_quant = 0;
static void * g_kernel_gemm_a4 = 0;
static void * g_kernel_a4_ref = 0;
static void * g_kernel_embd_dequant = 0;
static void * g_kernel_p64_cvt_x = 0;
static void * g_kernel_x_split8 = 0;
static void * g_kernel_gemv_nv4_k8v = 0;
static void * g_kernel_gemv_nv4_k4p = 0;
static void * g_kernel_gemv_nv4_k4q = 0;
static void * g_kernel_gemv_nv4_k4r = 0;
static void * g_kernel_gemv_nv4_k4s = 0;
static void * g_kernel_gemv_nv4_k4t = 0;
static void * g_kernel_elem_norm = 0;
static void * g_kernel_elem_silu = 0;
static void * g_kernel_elem_add = 0;
static void * g_kernel_res_norm = 0;
static void * g_kernel_res_norm4 = 0;
static void * g_kernel_elem_add4 = 0;
static void * g_kernel_elem_silu4 = 0;
static void * g_kernel_res_gate4 = 0;
static void * g_kernel_res_copy4 = 0;
static void * g_kernel_res_qk4 = 0;
static void * g_kernel_res_norm8 = 0;
static void * g_kernel_elem_add8 = 0;
static void * g_kernel_elem_silu8 = 0;
static void * g_kernel_res_gate8 = 0;
static void * g_kernel_res_copy8 = 0;
static void * g_kernel_res_qk8 = 0;
static void * g_kernel_res_norm64 = 0;
static void * g_kernel_elem_add64 = 0;
static void * g_kernel_dflash_ring_put = 0;
static void * g_kernel_dflash_bf16_gemm = 0;
static void * g_kernel_dflash_conv2 = 0;
static void * g_kernel_dflash_qk_prepare = 0;
static void * g_kernel_dflash_attn = 0;
static void * g_kernel_dflash_attn_split = 0;
static void * g_kernel_dflash_attn_combine = 0;
static void * g_kernel_dflash_f32_to_bf16 = 0;
static void * g_kernel_dflash_lp_chunk = 0;
static void * g_kernel_dflash_lp_merge = 0;
static void * g_kernel_dflash_candidate_path = 0;
static void * g_kernel_elem_silu64 = 0;
static void * g_kernel_res_gate64 = 0;
static void * g_kernel_res_copy64 = 0;
static void * g_kernel_res_qk64 = 0;
static void * g_kernel_res_norm_add64 = 0;
static void * g_kernel_res_qkv64 = 0;
static void * g_kernel_copy_flat64 = 0;
static void * g_kernel_loop_mixer_64 = 0;
static void * g_kernel_loop_entry_64 = 0;
static void * g_kernel_res_lora_a3_64 = 0;
static void * g_kernel_res_lora_b3_64 = 0;
static void * g_kernel_res_lora_a2_64 = 0;
static void * g_kernel_res_lora_b2_64 = 0;
static void * g_kernel_res_lora_a_64 = 0;
static void * g_kernel_res_lora_b_64 = 0;
static void * g_kernel_res_qk = 0;
static void * g_kernel_res_gate = 0;
static void * g_kernel_res_copy = 0;
static void * g_kernel_res_lora = 0;
static void * g_kernel_gemv_nv4_kt = 0;
static void * g_kernel_gemv_nv4_r2 = 0;
static void * g_kernel_gemv_nv4_r4 = 0;
static void * g_kernel_gemv_nv4_r8 = 0;
static void * g_kernel_res_lora_a3 = 0;
static void * g_kernel_res_lora_a3_l4 = 0;
static void * g_kernel_res_lora_b3_l4 = 0;
static void * g_kernel_res_lora_a2_l4 = 0;
static void * g_kernel_res_lora_b2_l4 = 0;
static void * g_kernel_res_lora_a_l4 = 0;
static void * g_kernel_res_lora_b_l4 = 0;
static void * g_kernel_res_lora_b3 = 0;
static void * g_kernel_res_lora_a2 = 0;
static void * g_kernel_res_lora_b2 = 0;
static void * g_kernel_res_lora_a = 0;
static void * g_kernel_res_lora_b = 0;
static void * g_kernel_res_softcap = 0;
static void * g_kernel_logit_argmax8 = 0;
static void * g_kernel_gemv_nv4_k = 0;
static void * g_kernel_gemv_nv4_probe = 0;
// Which `--gpu-architecture` the kernel was actually compiled for, so a caller can print it and see
// at a glance whether the seed ran native or through JIT.
static char g_kernel_arch[32] = {0};

static const char * BI_KV_F_SRC =
    "// The batched attention of `kv_attn_partial`, one fused walk instead of two: the key and the\n"
    "// value of a position are loaded once and the running sums are rescaled online, the shape\n"
    "// FlashAttention gave prefix-scan attention. No score is staged in shared memory, no cell is\n"
    "// walked twice, and no `__syncwarp` separates the score pass from the value pass.\n"
    "//\n"
    "// Two positions a warp-iteration, sixteen lanes a position, eight dimensions a lane: the two\n"
    "// half-warps keep independent running (max, denominator, sums) over their own positions and are\n"
    "// folded at the end exactly as the group partials are by `kv_attn_combine`. The output layout is\n"
    "// that kernel's, so the fold is unchanged.\n"
    "extern \"C\" __global__ __launch_bounds__(512) void kv_attn_partial_f(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q0,\n"
    "    const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2,\n"
    "    const float * __restrict__ q3,\n"
    "    const float * __restrict__ q4,\n"
    "    const float * __restrict__ q5,\n"
    "    const float * __restrict__ q6,\n"
    "    const float * __restrict__ q7,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch) {\n"
    "  if (blockDim.x != 512) return;\n"
    "  const int b = blockIdx.x;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int kvh = blockIdx.z;\n"
    "  const int qh = kvh * KVC_QPERKV + warp;\n"
    "  const float * q = (b == 0) ? q0 : (b == 1) ? q1 : (b == 2) ? q2 : (b == 3) ? q3\n"
    "                     : (b == 4) ? q4 : (b == 5) ? q5 : (b == 6) ? q6 : q7;\n"
    "  npos += (long long) b;\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = npos - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > npos) end = npos;\n"
    "\n"
    "  const float * qrow = q + qh * KVC_DIM;\n"
    "  const int pl = lane >> 4;\n"
    "  const int sub = lane & 15;\n"
    "  const int qoff = sub * 8;\n"
    "  const float4 qa = *(const float4 *) (qrow + qoff + 0);\n"
    "  const float4 qb = *(const float4 *) (qrow + qoff + 4);\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
    "  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n"
    "\n"
    "  for (long long p0 = begin; p0 < end; p0 += 2) {\n"
    "    long long p = p0 + pl;\n"
    "    const bool live = (p < end);\n"
    "    // A dead lane still reads a valid row so the warp stays whole; its weight is zero.\n"
    "    if (!live) p = begin;\n"
    "    const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "    const signed char * krow = cells + slot * 512 + kvh * KVC_DIM + qoff;\n"
    "    const char4 ka = *(const char4 *) (krow + 0);\n"
    "    const char4 kb = *(const char4 *) (krow + 4);\n"
    "    float dot = qa.x * (float) ka.x + qa.y * (float) ka.y + qa.z * (float) ka.z + qa.w * (float) ka.w\n"
    "              + qb.x * (float) kb.x + qb.y * (float) kb.y + qb.z * (float) kb.z + qb.w * (float) kb.w;\n"
    "    // Four shuffles stay inside the sixteen-lane half, so the two positions never mix.\n"
    "    for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n"
    "    const float s = live ? (dot * scales[slot * 4 + kvh]) : -1.0e30f;\n"
    "    const float mn = fmaxf(m, s);\n"
    "    const float corr = KV_EXP(m - mn);\n"
    "    const float pw = live ? KV_EXP(s - mn) : 0.0f;\n"
    "    const signed char * vrow = cells + slot * 512 + 256 + kvh * KVC_DIM + qoff;\n"
    "    const char4 va = *(const char4 *) (vrow + 0);\n"
    "    const char4 vb = *(const char4 *) (vrow + 4);\n"
    "    const float w = pw * scales[slot * 4 + 2 + kvh];\n"
    "    l = l * corr + pw;\n"
    "    a0 = a0 * corr + w * (float) va.x;\n"
    "    a1 = a1 * corr + w * (float) va.y;\n"
    "    a2 = a2 * corr + w * (float) va.z;\n"
    "    a3 = a3 * corr + w * (float) va.w;\n"
    "    a4 = a4 * corr + w * (float) vb.x;\n"
    "    a5 = a5 * corr + w * (float) vb.y;\n"
    "    a6 = a6 * corr + w * (float) vb.z;\n"
    "    a7 = a7 * corr + w * (float) vb.w;\n"
    "    m = mn;\n"
    "  }\n"
    "\n"
    "  // Fold the two half-warps: two partial online-softmax states over disjoint positions, combined\n"
    "  // the same way `kv_attn_combine` combines group partials. Every lane ends with the whole sum.\n"
    "  const float mo = __shfl_xor_sync(0xffffffffu, m, 16);\n"
    "  const float lf = __shfl_xor_sync(0xffffffffu, l, 16);\n"
    "  const float mf = fmaxf(m, mo);\n"
    "  const float c1 = KV_EXP(m - mf);\n"
    "  const float c2 = KV_EXP(mo - mf);\n"
    "  const float tf = l * c1 + lf * c2;\n"
    "  a0 = a0 * c1 + __shfl_xor_sync(0xffffffffu, a0, 16) * c2;\n"
    "  a1 = a1 * c1 + __shfl_xor_sync(0xffffffffu, a1, 16) * c2;\n"
    "  a2 = a2 * c1 + __shfl_xor_sync(0xffffffffu, a2, 16) * c2;\n"
    "  a3 = a3 * c1 + __shfl_xor_sync(0xffffffffu, a3, 16) * c2;\n"
    "  a4 = a4 * c1 + __shfl_xor_sync(0xffffffffu, a4, 16) * c2;\n"
    "  a5 = a5 * c1 + __shfl_xor_sync(0xffffffffu, a5, 16) * c2;\n"
    "  a6 = a6 * c1 + __shfl_xor_sync(0xffffffffu, a6, 16) * c2;\n"
    "  a7 = a7 * c1 + __shfl_xor_sync(0xffffffffu, a7, 16) * c2;\n"
    "\n"
    "  float * out = part + (((long long) b * 32 + qh) * groups + grp) * (KVC_DIM + 2);\n"
    "  if (lane == 0) {\n"
    "    out[0] = mf;\n"
    "    out[1] = tf;\n"
    "  }\n"
    "  if (pl == 0) {\n"
    "    out[2 + qoff + 0] = a0;\n"
    "    out[2 + qoff + 1] = a1;\n"
    "    out[2 + qoff + 2] = a2;\n"
    "    out[2 + qoff + 3] = a3;\n"
    "    out[2 + qoff + 4] = a4;\n"
    "    out[2 + qoff + 5] = a5;\n"
    "    out[2 + qoff + 6] = a6;\n"
    "    out[2 + qoff + 7] = a7;\n"
    "  }\n"
    "}\n"
    "\n"
    ;

static const char * BI_KV_M_SRC =
    "// f_mma17: the tensor-core attention, second precision revision.\n"
    "//\n"
    "// f_mma16 passed shape and semantics (8/8 argmax everywhere, worst logit delta\n"
    "// 0.153 against the serial path) but sat 2% over the 0.15 gate: the f16 Q\n"
    "// rounding contributes ~75% of the kernel's error (measured: pre-rounding Q to\n"
    "// f16 on both sides of the bench drops the merged-output worst from 0.052 to\n"
    "// 0.013). The fix is the classic split-precision dot: Q = Qh + Ql with both\n"
    "// halves in f16, two mma.sync per fragment accumulating into the same f32\n"
    "// registers. Ql is the rounding residual of Qh, so the pair carries ~22\n"
    "// mantissa bits -- the Q.K dot is exact to f32 level.\n"
    "//\n"
    "// To fit both halves in shared memory the block now owns ONE kv head:\n"
    "// grid (2, groups, 1), blockIdx.x = kvh, 256 threads, 8 warps (one a batch\n"
    "// position). Q residency halves (128 rows), the tile stages only the block's\n"
    "// kv head (256 B a position), and everything else -- the online softmax, the\n"
    "// P.V path, the raw-partial epilogue -- is f_mma16's proven code.\n"
    "//\n"
    "// Raw PTX only (no headers, so the engine's NVRTC compile needs no include\n"
    "// path): cvt.rn.f16.f32 for Q and P, cvt.rn.f16.s32 for the K/V cells, and\n"
    "// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for all three dots.\n"
    "// f32 -> (f16 high, f16 low residual) of the rounding: hi + lo carries ~22\n"
    "// mantissa bits, so a dot built from the two halves matches an f32 dot.\n"
    "static __device__ __forceinline__ void split_f16(float v, unsigned short * hi, unsigned short * lo) {\n"
    "  unsigned short h;\n"
    "  float f;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "      \"cvt.f32.f16 %1, %0;\"\n"
    "      : \"=h\"(h), \"=f\"(f) : \"f\"(v));\n"
    "  unsigned short l;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l) : \"f\"(v - f));\n"
    "  *hi = h;\n"
    "  *lo = l;\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_m(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q0,\n"
    "    const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2,\n"
    "    const float * __restrict__ q3,\n"
    "    const float * __restrict__ q4,\n"
    "    const float * __restrict__ q5,\n"
    "    const float * __restrict__ q6,\n"
    "    const float * __restrict__ q7,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales, long long fp4) {\n"
    "  // 8.72: an optional pre-batch snapshot, used only when a windowed ring has wrapped.\n"
    "  // The batch wrote all `nbatch` cells before any position attends, so a read of a\n"
    "  // window position whose slot the batch overwrote must resolve to the content that\n"
    "  // existed when this warp's position wrote: the snapshot row of the later batch\n"
    "  // position that owns the slot (index k = (slot - (npos - 1)) mod cap, when k < nbatch).\n"
    "  // `snap_cells == 0` is the shipped path and touches nothing extra.\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int kvh = blockIdx.x;\n"
    "  const int g4 = lane >> 2;      // fragment row group 0..7\n"
    "  const int t4 = lane & 3;       // fragment column pair 0..3\n"
    "\n"
    "  // the widest batch position bounds the group; rows mask their own ends\n"
    "  // 8.72: the lowest window start over the batch is max(0, npos - cap), not end_max - cap: the\n"
    "  // first position of a batch that straddles the ring still reads the oldest cells (its own\n"
    "  // `my_lo` masks the rest of the tile below), and the widest end minus cap would skip them.\n"
    "  const long long end_max = npos + 7;\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = end_max - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > end_max) end = end_max;\n"
    "\n"
    "  // warp = batch position; its tile rows are qh = kvh*16 + (tile row)\n"
    "  const int pb = warp;\n"
    "  const long long my_end = npos + pb;\n"
    "  // 8.72: this warp's own lower window bound (a wrapped windowed layer's newest cap positions).\n"
    "  // The shipped path (windowed == 0 or my_end <= cap) leaves it at 0 and changes nothing.\n"
    "  const long long my_lo = (windowed != 0 && my_end > cap) ? (my_end - cap) : 0;\n"
    "\n"
    "  // dynamic shared: [0, 32768) f16 Q high, [32768, 65536) f16 Q low,\n"
    "  // [65536, 69632) the int8 tile (16 x 256), then the scale slabs\n"
    "  extern __shared__ char dynsm[];\n"
    "  unsigned short * sq16h = (unsigned short *) (dynsm);              // 128 x 128 fp16\n"
    "  unsigned short * sq16l = (unsigned short *) (dynsm + 32768);      // 128 x 128 fp16\n"
    "  signed char * ktile = (signed char *) (dynsm + 65536);            // 16 x 256 int8\n"
    "  float * ksf = (float *) (dynsm + 69632);                          // 16\n"
    "  float * vsf = (float *) (dynsm + 69696);                          // 16\n"
    "  __shared__ unsigned kv4_lut16[256];\n"
    "  __shared__ unsigned short kv4_slut[256];\n"
    "\n"
    "  // ---- stage Q: 128 rows (8 positions x 16 heads of this kv head), split f16 ----\n"
    "  if (tid < 128) {\n"
    "    const int r_pb = tid >> 4;\n"
    "    const int r_qh = tid & 15;\n"
    "    const float * src = (r_pb == 0) ? q0 : (r_pb == 1) ? q1 : (r_pb == 2) ? q2 : (r_pb == 3) ? q3\n"
    "                      : (r_pb == 4) ? q4 : (r_pb == 5) ? q5 : (r_pb == 6) ? q6 : q7;\n"
    "    const float * row = src + (long long) (kvh * 16 + r_qh) * 128;\n"
    "    unsigned * dsth = (unsigned *) (sq16h + (size_t) tid * 128);\n"
    "    unsigned * dstl = (unsigned *) (sq16l + (size_t) tid * 128);\n"
    "    for (int d = 0; d < 64; ++d) {\n"
    "      const float v0 = row[d * 2];\n"
    "      const float v1 = row[d * 2 + 1];\n"
    "      unsigned short h0, h1, l0, l1;\n"
    "      float f0, f1;\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h0), \"=f\"(f0) : \"f\"(v0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h1), \"=f\"(f1) : \"f\"(v1));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l0) : \"f\"(v0 - f0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l1) : \"f\"(v1 - f1));\n"
    "      dsth[d] = ((unsigned) h0) | (((unsigned) h1) << 16);\n"
    "      dstl[d] = ((unsigned) l0) | (((unsigned) l1) << 16);\n"
    "    }\n"
    "  }\n"
    "  if (fp4 == 1) kv4_lut_build((unsigned) tid, kv4_lut16, kv4_slut);\n"
    "  __syncthreads();\n"
    "\n"
    "  float m0 = -1.0e30f, m1 = -1.0e30f;\n"
    "  float l0 = 0.0f, l1 = 0.0f;\n"
    "  float dreg[64];\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;\n"
    "\n"
    "  const unsigned * qrowh = (const unsigned *) (sq16h + (size_t) (pb * 16) * 128);\n"
    "  const unsigned * qrowl = (const unsigned *) (sq16l + (size_t) (pb * 16) * 128);\n"
    "\n"
    "  for (long long p0 = begin; p0 < end; p0 += 16) {\n"
    "    // ---- stage the tile: 16 positions x 256 bytes (this kv head), one uint4 x2 -----\n"
    "    {\n"
    "      const int ppos = tid >> 4;\n"
    "      const int sub = tid & 15;\n"
    "      long long p = p0 + ppos;\n"
    "      if (p >= end) p = begin;\n"
    "      const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "      // 8.72: resolve an old position whose ring slot the batch overwrote to its snapshot\n"
    "      // row.  The tile is shared by the eight warps, so the resolution is by the staged\n"
    "      // position `p`, not by the staging thread's warp: a new batch position (p >= npos - 1)\n"
    "      // reads the ring slot its own write filled, and an old position (p < npos - 1) whose\n"
    "      // slot is in the batch range reads the snapshot row k = (slot - (npos - 1)) mod cap.\n"
    "      // The warps that should not see an old position mask it out (my_lo), and those that\n"
    "      // should not see a new position mask it out (my_live).  snap_cells == 0 is the\n"
    "      // shipped path and never enters the branch.\n"
    "      const signed char * cptr = cells + slot * 512;\n"
    "      const float * sptr = scales + slot * 4;\n"
    "      if (snap_cells != 0 && windowed != 0 && p < npos - 1) {\n"
    "        // npos is the first position's count (pos0 + 1), so the batch starts at npos - 1.\n"
    "        const long long k = (slot - ((npos - 1) % cap) + cap) % cap;\n"
    "        if (k < nbatch) {\n"
    "          cptr = snap_cells + k * 512;\n"
    "          sptr = snap_scales + k * 4;\n"
    "        }\n"
    "      }\n"
    "      if (fp4 == 1) {\n"
    "        // NVFP4 cell: 64 code bytes a head, 8 K + 8 V scale bytes a head. The tile row keeps\n"
    "        // the int8 stride (256 B): K codes at 0, K scales at 64, V codes at 128, V scales at 192,\n"
    "        // so the QK and PV loops index the same `ktile` for both formats; ksf/vsf stay 1.0 and\n"
    "        // the group scales are folded into the decoded f16 values.\n"
    "        const signed char * c4 = cells + slot * 256;\n"
    "        const unsigned char * s4 = (const unsigned char *) scales + slot * 32 + kvh * 16;\n"
    "        if (sub < 8) {\n"
    "          *(uint2 *) (ktile + ppos * 256 + sub * 8) =\n"
    "              *(const uint2 *) (c4 + kvh * 64 + sub * 8);\n"
    "        } else {\n"
    "          *(uint2 *) (ktile + ppos * 256 + 128 + (sub - 8) * 8) =\n"
    "              *(const uint2 *) (c4 + 128 + kvh * 64 + (sub - 8) * 8);\n"
    "        }\n"
    "        if (sub == 0) {\n"
    "          *(uint2 *) (ktile + ppos * 256 + 64) = *(const uint2 *) s4;\n"
    "          *(uint2 *) (ktile + ppos * 256 + 192) = *(const uint2 *) (s4 + 8);\n"
    "          ksf[ppos] = 1.0f;\n"
    "          vsf[ppos] = 1.0f;\n"
    "        }\n"
    "      } else {\n"
    "        // each kv head's K and V are 128 B a position: threads 0..7 stage K, 8..15 stage V\n"
    "        if (sub < 8) {\n"
    "          *(uint4 *) (ktile + ppos * 256 + sub * 16) =\n"
    "              *(const uint4 *) (cptr + kvh * 128 + sub * 16);\n"
    "        } else {\n"
    "          *(uint4 *) (ktile + ppos * 256 + 128 + (sub - 8) * 16) =\n"
    "              *(const uint4 *) (cptr + 256 + kvh * 128 + (sub - 8) * 16);\n"
    "        }\n"
    "        if (sub == 0) {\n"
    "          ksf[ppos] = sptr[kvh];\n"
    "          vsf[ppos] = sptr[2 + kvh];\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "\n"
    "    const int live = (int) (end - p0 < 16 ? end - p0 : 16);\n"
    "    const int my_live = (int) (my_end - p0 < 16 ? my_end - p0 : 16);\n"
    "    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);\n"
    "    if (my_live > 0) {\n"
    "      // ---- QK^T: 8 k-chunks of 16 dims x 2 n-tiles of 8 positions -------------------\n"
    "      float sf[2][4];\n"
    "      sf[0][0] = 0.0f; sf[0][1] = 0.0f; sf[0][2] = 0.0f; sf[0][3] = 0.0f;\n"
    "      sf[1][0] = 0.0f; sf[1][1] = 0.0f; sf[1][2] = 0.0f; sf[1][3] = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int kc = 0; kc < 8; ++kc) {\n"
    "        const unsigned ah0 = qrowh[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned ah1 = qrowh[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned ah2 = qrowh[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned ah3 = qrowh[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al0 = qrowl[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned al1 = qrowl[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned al2 = qrowl[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al3 = qrowl[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        #pragma unroll\n"
    "        for (int f = 0; f < 2; ++f) {\n"
    "          const int npos8 = f * 8 + g4;\n"
    "          unsigned b0, b1;\n"
    "          if (fp4 == 1) {\n"
    "            const int kbase = npos8 * 256;\n"
    "            const unsigned ks = (unsigned) kv4_slut[(unsigned char) ktile[kbase + 64 + kc]];\n"
    "            b0 = kv4_h2mul(kv4_lut16[(unsigned char) ktile[kbase + kc * 8 + t4]], ks);\n"
    "            b1 = kv4_h2mul(kv4_lut16[(unsigned char) ktile[kbase + kc * 8 + 4 + t4]], ks);\n"
    "          } else if (fp4 == 3) {\n"
    "            const int koff = npos8 * 256 + kc * 16 + t4 * 2;\n"
    "            const unsigned char c0a = (unsigned char) ktile[koff];\n"
    "            const unsigned char c0b = (unsigned char) ktile[koff + 1];\n"
    "            const unsigned char c1a = (unsigned char) ktile[koff + 8];\n"
    "            const unsigned char c1b = (unsigned char) ktile[koff + 9];\n"
    "            unsigned short h0a, h0b, h1a, h1b;\n"
    "            asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.f32 %1, %3;\" : \"=h\"(h0a), \"=h\"(h0b) : \"f\"(kv8_val(c0a)), \"f\"(kv8_val(c0b)));\n"
    "            asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.f32 %1, %3;\" : \"=h\"(h1a), \"=h\"(h1b) : \"f\"(kv8_val(c1a)), \"f\"(kv8_val(c1b)));\n"
    "            b0 = ((unsigned) h0a) | (((unsigned) h0b) << 16);\n"
    "            b1 = ((unsigned) h1a) | (((unsigned) h1b) << 16);\n"
    "          } else {\n"
    "            const int koff = npos8 * 256 + kc * 16 + t4 * 2;\n"
    "            signed char c0a = ktile[koff];\n"
    "            signed char c0b = ktile[koff + 1];\n"
    "            signed char c1a = ktile[koff + 8];\n"
    "            signed char c1b = ktile[koff + 9];\n"
    "            unsigned short h0a, h0b, h1a, h1b;\n"
    "            asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h0a), \"=h\"(h0b) : \"r\"((int) c0a), \"r\"((int) c0b));\n"
    "            asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h1a), \"=h\"(h1b) : \"r\"((int) c1a), \"r\"((int) c1b));\n"
    "            b0 = ((unsigned) h0a) | (((unsigned) h0b) << 16);\n"
    "            b1 = ((unsigned) h1a) | (((unsigned) h1b) << 16);\n"
    "          }\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(ah0), \"r\"(ah1), \"r\"(ah2), \"r\"(ah3), \"r\"(b0), \"r\"(b1));\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(al0), \"r\"(al1), \"r\"(al2), \"r\"(al3), \"r\"(b0), \"r\"(b1));\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // ---- scores, tile max, one rescale ---------------------------------------------\n"
    "      float sc0[2][2], sc1[2][2];\n"
    "      float mx0 = -1.0e30f, mx1 = -1.0e30f;\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const float k0 = ksf[n0];\n"
    "        const float k1 = ksf[n0 + 1];\n"
    "        sc0[f][0] = sf[f][0] * k0;\n"
    "        sc0[f][1] = sf[f][1] * k1;\n"
    "        sc1[f][0] = sf[f][2] * k0;\n"
    "        sc1[f][1] = sf[f][3] * k1;\n"
    "        mx0 = fmaxf(mx0, fmaxf(sc0[f][0], sc0[f][1]));\n"
    "        mx1 = fmaxf(mx1, fmaxf(sc1[f][0], sc1[f][1]));\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));\n"
    "        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));\n"
    "      }\n"
    "      const float mn0 = fmaxf(m0, mx0);\n"
    "      const float mn1 = fmaxf(m1, mx1);\n"
    "      const float rc0 = KV_EXP(m0 - mn0);\n"
    "      const float rc1 = KV_EXP(m1 - mn1);\n"
    "      l0 *= rc0;\n"
    "      l1 *= rc1;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        dreg[nt * 4 + 0] *= rc0;\n"
    "        dreg[nt * 4 + 1] *= rc0;\n"
    "        dreg[nt * 4 + 2] *= rc1;\n"
    "        dreg[nt * 4 + 3] *= rc1;\n"
    "      }\n"
    "      m0 = mn0;\n"
    "      m1 = mn1;\n"
    "\n"
    "      // ---- P: exp, denominator, value scale folded in, fp16 A-frags by regrouping ----\n"
    "      float lsum0 = 0.0f, lsum1 = 0.0f;\n"
    "      float p00[2], p01[2], p10[2], p11[2];\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);\n"
    "        const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "        const float e00 = liv0 ? KV_EXP(sc0[f][0] - m0) : 0.0f;\n"
    "        const float e01 = liv1 ? KV_EXP(sc0[f][1] - m0) : 0.0f;\n"
    "        const float e10 = liv0 ? KV_EXP(sc1[f][0] - m1) : 0.0f;\n"
    "        const float e11 = liv1 ? KV_EXP(sc1[f][1] - m1) : 0.0f;\n"
    "        lsum0 += e00 + e01;\n"
    "        lsum1 += e10 + e11;\n"
    "        const float vs0 = vsf[n0];\n"
    "        const float vs1 = vsf[n0 + 1];\n"
    "        p00[f] = e00 * vs0;\n"
    "        p01[f] = e01 * vs1;\n"
    "        p10[f] = e10 * vs0;\n"
    "        p11[f] = e11 * vs1;\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);\n"
    "        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);\n"
    "      }\n"
    "      l0 += lsum0;\n"
    "      l1 += lsum1;\n"
    "\n"
    "      // A of P.V, split like Q: P = Ph + Pl, both f16, two mma a fragment.\n"
    "      // P spans [0, vs] so the high part is exact to 2^-11 and the residual\n"
    "      // carries the rest; the P.V dot then matches the scalar path to ~1e-6,\n"
    "      // below the int8 KV cell's quantization step, so a batched prefill no\n"
    "      // longer crosses cell boundaries the serial path does not cross.\n"
    "      unsigned pa0, pa1, pa2, pa3;\n"
    "      unsigned pl0, pl1, pl2, pl3;\n"
    "      {\n"
    "        unsigned short h00, h01, h10, h11, l00, l01, l10, l11;\n"
    "        unsigned short h00b, h01b, h10b, h11b, l00b, l01b, l10b, l11b;\n"
    "        split_f16(p00[0], &h00, &l00);\n"
    "        split_f16(p01[0], &h01, &l01);\n"
    "        split_f16(p10[0], &h10, &l10);\n"
    "        split_f16(p11[0], &h11, &l11);\n"
    "        split_f16(p00[1], &h00b, &l00b);\n"
    "        split_f16(p01[1], &h01b, &l01b);\n"
    "        split_f16(p10[1], &h10b, &l10b);\n"
    "        split_f16(p11[1], &h11b, &l11b);\n"
    "        pa0 = ((unsigned) h00) | (((unsigned) h01) << 16);\n"
    "        pa1 = ((unsigned) h10) | (((unsigned) h11) << 16);\n"
    "        pa2 = ((unsigned) h00b) | (((unsigned) h01b) << 16);\n"
    "        pa3 = ((unsigned) h10b) | (((unsigned) h11b) << 16);\n"
    "        pl0 = ((unsigned) l00) | (((unsigned) l01) << 16);\n"
    "        pl1 = ((unsigned) l10) | (((unsigned) l11) << 16);\n"
    "        pl2 = ((unsigned) l00b) | (((unsigned) l01b) << 16);\n"
    "        pl3 = ((unsigned) l10b) | (((unsigned) l11b) << 16);\n"
    "      }\n"
    "\n"
    "      // ---- P.V: k = the tile's 16 positions, n = 8 dims a fragment --------------------\n"
    "      const int vbase = 128;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        const int voff = nt * 8 + g4;\n"
    "        unsigned bb0, bb1;\n"
    "        if (fp4 == 1) {\n"
    "          const int vg = voff >> 4, vhi = voff & 1;\n"
    "          const int vo = vbase + (voff >> 1);\n"
    "          const unsigned s0 = (unsigned) kv4_slut[(unsigned char) ktile[t4 * 2 * 256 + 192 + vg]];\n"
    "          const unsigned s1 = (unsigned) kv4_slut[(unsigned char) ktile[(t4 * 2 + 1) * 256 + 192 + vg]];\n"
    "          const unsigned s2 = (unsigned) kv4_slut[(unsigned char) ktile[(8 + t4 * 2) * 256 + 192 + vg]];\n"
    "          const unsigned s3 = (unsigned) kv4_slut[(unsigned char) ktile[(9 + t4 * 2) * 256 + 192 + vg]];\n"
    "          bb0 = kv4_same2((unsigned char) ktile[t4 * 2 * 256 + vo], (unsigned char) ktile[(t4 * 2 + 1) * 256 + vo], vhi, kv4_lut16, s0, s1);\n"
    "          bb1 = kv4_same2((unsigned char) ktile[(8 + t4 * 2) * 256 + vo], (unsigned char) ktile[(9 + t4 * 2) * 256 + vo], vhi, kv4_lut16, s2, s3);\n"
    "        } else if (fp4 == 3) {\n"
    "          const unsigned char w0 = (unsigned char) ktile[t4 * 2 * 256 + vbase + voff];\n"
    "          const unsigned char w1 = (unsigned char) ktile[(t4 * 2 + 1) * 256 + vbase + voff];\n"
    "          const unsigned char w2 = (unsigned char) ktile[(8 + t4 * 2) * 256 + vbase + voff];\n"
    "          const unsigned char w3 = (unsigned char) ktile[(9 + t4 * 2) * 256 + vbase + voff];\n"
    "          unsigned short f0, f1, g0, g1;\n"
    "          asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.f32 %1, %3;\" : \"=h\"(f0), \"=h\"(f1) : \"f\"(kv8_val(w0)), \"f\"(kv8_val(w1)));\n"
    "          asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.f32 %1, %3;\" : \"=h\"(g0), \"=h\"(g1) : \"f\"(kv8_val(w2)), \"f\"(kv8_val(w3)));\n"
    "          bb0 = ((unsigned) f0) | (((unsigned) f1) << 16);\n"
    "          bb1 = ((unsigned) g0) | (((unsigned) g1) << 16);\n"
    "        } else {\n"
    "          signed char w0 = ktile[t4 * 2 * 256 + vbase + voff];\n"
    "          signed char w1 = ktile[(t4 * 2 + 1) * 256 + vbase + voff];\n"
    "          signed char w2 = ktile[(8 + t4 * 2) * 256 + vbase + voff];\n"
    "          signed char w3 = ktile[(9 + t4 * 2) * 256 + vbase + voff];\n"
    "          unsigned short f0, f1, g0, g1;\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(f0), \"=h\"(f1) : \"r\"((int) w0), \"r\"((int) w1));\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(g0), \"=h\"(g1) : \"r\"((int) w2), \"r\"((int) w3));\n"
    "          bb0 = ((unsigned) f0) | (((unsigned) f1) << 16);\n"
    "          bb1 = ((unsigned) g0) | (((unsigned) g1) << 16);\n"
    "        }\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(bb0), \"r\"(bb1));\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pl0), \"r\"(pl1), \"r\"(pl2), \"r\"(pl3), \"r\"(bb0), \"r\"(bb1));\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "  }\n"
    "\n"
    "  // ---- epilogue: write the raw partial; kv_attn_combine divides by l ----------------\n"
    "  const int qh0 = kvh * 16 + g4;\n"
    "  const int qh1 = kvh * 16 + g4 + 8;\n"
    "  float * out0 = part + (((long long) pb * 32 + qh0) * groups + grp) * 130;\n"
    "  float * out1 = part + (((long long) pb * 32 + qh1) * groups + grp) * 130;\n"
    "  if (t4 == 0) {\n"
    "    out0[0] = m0;\n"
    "    out0[1] = l0;\n"
    "    out1[0] = m1;\n"
    "    out1[1] = l1;\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int nt = 0; nt < 16; ++nt) {\n"
    "    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];\n"
    "    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];\n"
    "  }\n"
    "}\n"
    "\n"
    "// 8.72: the pre-batch snapshot for a wrapped windowed ring.  One block a batch offset k, 128\n"
    "// threads: copy this batch position's ring slot (512 B of cells, 4 scales) into snapshot row k.\n"
    "// The batch's kv_put_b8 then overwrites the ring; the wrapped attention reads row k wherever a\n"
    "// window position's slot was overwritten by a later position of the same batch.\n"
    "extern \"C\" __global__ __launch_bounds__(128) void kv_snap_b8(\n"
    "    const signed char * __restrict__ cells, const float * __restrict__ scales,\n"
    "    signed char * __restrict__ snap_cells, float * __restrict__ snap_scales,\n"
    "    long long pos0, long long cap) {\n"
    "  const int k = blockIdx.x;\n"
    "  const int t = threadIdx.x;\n"
    "  const long long slot = (pos0 + k) % cap;\n"
    "  snap_cells[k * 512 + t * 4 + 0] = cells[slot * 512 + t * 4 + 0];\n"
    "  snap_cells[k * 512 + t * 4 + 1] = cells[slot * 512 + t * 4 + 1];\n"
    "  snap_cells[k * 512 + t * 4 + 2] = cells[slot * 512 + t * 4 + 2];\n"
    "  snap_cells[k * 512 + t * 4 + 3] = cells[slot * 512 + t * 4 + 3];\n"
    "  if (t < 4) {\n"
    "    snap_scales[k * 4 + t] = scales[slot * 4 + t];\n"
    "  }\n"
    "}\n"
    "\n"
    ;

// `CUdevice_attribute` values, from cuda.h: 75 is compute capability major, 76 minor.
#define BI_CU_ATTR_CC_MAJOR 75
#define BI_CU_ATTR_CC_MINOR 76
#define BI_CU_ATTR_MULTIPROCESSOR_COUNT 16
// cuFuncGetAttribute: NUM_REGS is 4 and SHARED_SIZE_BYTES is 1 in the driver API.
#define BI_CU_FUNC_NUM_REGS 4
#define BI_CU_FUNC_SHARED_BYTES 1

static void build_arch(char * out, bi_size_t cap, const char * prefix, int major, int minor) {
    snprintf(out, (size_t) cap, "%s%d%d", prefix, major, minor);
}

static void * bi_dlopen_first(const char * const * names) {
    for (int i = 0; names[i] != 0; i++) {
        void * lib = dlopen(names[i], 2 /* RTLD_NOW */);
        if (lib != 0) {
            return lib;
        }
    }
    return 0;
}

static const char * BI_KV_MP_SRC =
    "template<int DEPTH>\n"
    "__device__ __forceinline__ void kv_attn_mp_body(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q0,\n"
    "    const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2,\n"
    "    const float * __restrict__ q3,\n"
    "    const float * __restrict__ q4,\n"
    "    const float * __restrict__ q5,\n"
    "    const float * __restrict__ q6,\n"
    "    const float * __restrict__ q7,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales) {\n"
    "  // 8.72: an optional pre-batch snapshot, used only when a windowed ring has wrapped.\n"
    "  // The batch wrote all `nbatch` cells before any position attends, so a read of a\n"
    "  // window position whose slot the batch overwrote must resolve to the content that\n"
    "  // existed when this warp's position wrote: the snapshot row of the later batch\n"
    "  // position that owns the slot (index k = (slot - (npos - 1)) mod cap, when k < nbatch).\n"
    "  // `snap_cells == 0` is the shipped path and touches nothing extra.\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int kvh = blockIdx.x;\n"
    "  const int g4 = lane >> 2;      // fragment row group 0..7\n"
    "  const int t4 = lane & 3;       // fragment column pair 0..3\n"
    "\n"
    "  // the widest batch position bounds the group; rows mask their own ends\n"
    "  // 8.72: the lowest window start over the batch is max(0, npos - cap), not end_max - cap: the\n"
    "  // first position of a batch that straddles the ring still reads the oldest cells (its own\n"
    "  // `my_lo` masks the rest of the tile below), and the widest end minus cap would skip them.\n"
    "  const long long end_max = npos + 7;\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = end_max - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > end_max) end = end_max;\n"
    "\n"
    "  // warp = batch position; its tile rows are qh = kvh*16 + (tile row)\n"
    "  const int pb = warp;\n"
    "  const long long my_end = npos + pb;\n"
    "  // 8.72: this warp's own lower window bound (a wrapped windowed layer's newest cap positions).\n"
    "  // The shipped path (windowed == 0 or my_end <= cap) leaves it at 0 and changes nothing.\n"
    "  const long long my_lo = (windowed != 0 && my_end > cap) ? (my_end - cap) : 0;\n"
    "\n"
    "  // dynamic shared: [0, 32768) f16 Q high, [32768, 65536) f16 Q low,\n"
    "  // [65536, 69632) the int8 tile (16 x 256), then the scale slabs\n"
    "  extern __shared__ char dynsm[];\n"
    "  unsigned short * sq16h = (unsigned short *) (dynsm);              // 128 x 128 fp16\n"
    "  unsigned short * sq16l = (unsigned short *) (dynsm + 32768);      // 128 x 128 fp16\n"
    "  // 8.76: the tile ring: DEPTH stages of [16x256 cells | ksf 16 | vsf 16] = 4224 B\n"
    "  #define BI_MP_STAGE 4224\n"
    "  char * mring = dynsm + 65536;\n"
    "  signed char * ktile = (signed char *) (mring);\n"
    "  float * ksf = (float *) (mring + 4096);\n"
    "  float * vsf = (float *) (mring + 4096 + 64);\n"
    "\n"
    "  // ---- stage Q: 128 rows (8 positions x 16 heads of this kv head), split f16 ----\n"
    "  if (tid < 128) {\n"
    "    const int r_pb = tid >> 4;\n"
    "    const int r_qh = tid & 15;\n"
    "    const float * src = (r_pb == 0) ? q0 : (r_pb == 1) ? q1 : (r_pb == 2) ? q2 : (r_pb == 3) ? q3\n"
    "                      : (r_pb == 4) ? q4 : (r_pb == 5) ? q5 : (r_pb == 6) ? q6 : q7;\n"
    "    const float * row = src + (long long) (kvh * 16 + r_qh) * 128;\n"
    "    unsigned * dsth = (unsigned *) (sq16h + (size_t) tid * 128);\n"
    "    unsigned * dstl = (unsigned *) (sq16l + (size_t) tid * 128);\n"
    "    for (int d = 0; d < 64; ++d) {\n"
    "      const float v0 = row[d * 2];\n"
    "      const float v1 = row[d * 2 + 1];\n"
    "      unsigned short h0, h1, l0, l1;\n"
    "      float f0, f1;\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h0), \"=f\"(f0) : \"f\"(v0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h1), \"=f\"(f1) : \"f\"(v1));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l0) : \"f\"(v0 - f0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l1) : \"f\"(v1 - f1));\n"
    "      dsth[d] = ((unsigned) h0) | (((unsigned) h1) << 16);\n"
    "      dstl[d] = ((unsigned) l0) | (((unsigned) l1) << 16);\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  float m0 = -1.0e30f, m1 = -1.0e30f;\n"
    "  float l0 = 0.0f, l1 = 0.0f;\n"
    "  float dreg[64];\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;\n"
    "\n"
    "  const unsigned * qrowh = (const unsigned *) (sq16h + (size_t) (pb * 16) * 128);\n"
    "  const unsigned * qrowl = (const unsigned *) (sq16l + (size_t) (pb * 16) * 128);\n"
    "\n"
    "  // 8.76: DEPTH-stage cp.async ring.  One stage = 16 positions x 256 B of cells\n"
    "  // (this kv head) + ksf[16] + vsf[16].  The 8.72 snapshot resolution and the clamp\n"
    "  // are the shipped staging code, issued as cp.async (16 B cells, 4 B scales) so the\n"
    "  // tile loads of DEPTH tiles are in flight while the block computes.\n"
    "  const long long ntiles = (end > begin) ? ((end - begin + 15) >> 4) : 0;\n"
    "#define BI_MP_ISSUE(tile_i_, st_) do { \\\n"
    "    const long long p0i = begin + ((long long) (tile_i_)) * 16; \\\n"
    "    const int pposi = tid >> 4; \\\n"
    "    const int subi = tid & 15; \\\n"
    "    long long pi = p0i + pposi; \\\n"
    "    if (pi >= end) pi = begin; \\\n"
    "    const long long sloti = (windowed != 0) ? (pi % cap) : pi; \\\n"
    "    const signed char * cptri = cells + sloti * 512; \\\n"
    "    const float * sptri = scales + sloti * 4; \\\n"
    "    if (snap_cells != 0 && windowed != 0 && pi < npos - 1) { \\\n"
    "      const long long ki = (sloti - ((npos - 1) % cap) + cap) % cap; \\\n"
    "      if (ki < nbatch) { \\\n"
    "        cptri = snap_cells + ki * 512; \\\n"
    "        sptri = snap_scales + ki * 4; \\\n"
    "      } \\\n"
    "    } \\\n"
    "    char * ktd = mring + (st_) * BI_MP_STAGE; \\\n"
    "    float * ksfs = (float *) (ktd + 4096); \\\n"
    "    float * vsfs = (float *) (ktd + 4096 + 64); \\\n"
    "    if (subi < 8) { \\\n"
    "      unsigned dsta = (unsigned) __cvta_generic_to_shared(ktd + pposi * 256 + subi * 16); \\\n"
    "      const void * srca = (const void *) (cptri + kvh * 128 + subi * 16); \\\n"
    "      asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(dsta), \"l\"(srca) : \"memory\"); \\\n"
    "    } else { \\\n"
    "      unsigned dsta = (unsigned) __cvta_generic_to_shared(ktd + pposi * 256 + 128 + (subi - 8) * 16); \\\n"
    "      const void * srca = (const void *) (cptri + 256 + kvh * 128 + (subi - 8) * 16); \\\n"
    "      asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(dsta), \"l\"(srca) : \"memory\"); \\\n"
    "    } \\\n"
    "    if (subi == 0) { \\\n"
    "      unsigned dsk = (unsigned) __cvta_generic_to_shared(ksfs + pposi); \\\n"
    "      unsigned dsv = (unsigned) __cvta_generic_to_shared(vsfs + pposi); \\\n"
    "      const void * skp = (const void *) (sptri + kvh); \\\n"
    "      const void * svp = (const void *) (sptri + 2 + kvh); \\\n"
    "      asm volatile(\"cp.async.ca.shared.global [%0], [%1], 4;\" :: \"r\"(dsk), \"l\"(skp) : \"memory\"); \\\n"
    "      asm volatile(\"cp.async.ca.shared.global [%0], [%1], 4;\" :: \"r\"(dsv), \"l\"(svp) : \"memory\"); \\\n"
    "    } \\\n"
    "  } while (0)\n"
    "  // prologue: DEPTH commits, so the pending group count is always DEPTH\n"
    "  for (int di = 0; di < DEPTH; ++di) {\n"
    "    if (di < ntiles) { BI_MP_ISSUE(di, di); }\n"
    "    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n"
    "  }\n"
    "\n"
    "  for (long long ti = 0; ti < ntiles; ++ti) {\n"
    "    const long long p0 = begin + ti * 16;\n"
    "    const int st = (int) (ti % DEPTH);\n"
    "    // 8.76: only wait DEPTH-1 when DEPTH real tiles are still ahead; an empty commit\n"
    "    // (fewer tiles than DEPTH) cannot be relied on to hold the wait back, so the tail\n"
    "    // waits for everything (there is nothing left to overlap there anyway).\n"
    "    if (ti + DEPTH < ntiles) {\n"
    "      asm volatile(\"cp.async.wait_group %0;\" :: \"n\"(DEPTH - 1) : \"memory\");\n"
    "    } else {\n"
    "      asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n"
    "    }\n"
    "__syncthreads();\n"
    "    ktile = (signed char *) (mring + st * BI_MP_STAGE);\n"
    "    ksf = (float *) (mring + st * BI_MP_STAGE + 4096);\n"
    "    vsf = (float *) (mring + st * BI_MP_STAGE + 4096 + 64);\n"
    "\n"
    "    const int live = (int) (end - p0 < 16 ? end - p0 : 16);\n"
    "    const int my_live = (int) (my_end - p0 < 16 ? my_end - p0 : 16);\n"
    "    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);\n"
    "    if (my_live > 0) {\n"
    "      // ---- QK^T: 8 k-chunks of 16 dims x 2 n-tiles of 8 positions -------------------\n"
    "      float sf[2][4];\n"
    "      sf[0][0] = 0.0f; sf[0][1] = 0.0f; sf[0][2] = 0.0f; sf[0][3] = 0.0f;\n"
    "      sf[1][0] = 0.0f; sf[1][1] = 0.0f; sf[1][2] = 0.0f; sf[1][3] = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int kc = 0; kc < 8; ++kc) {\n"
    "        const unsigned ah0 = qrowh[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned ah1 = qrowh[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned ah2 = qrowh[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned ah3 = qrowh[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al0 = qrowl[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned al1 = qrowl[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned al2 = qrowl[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al3 = qrowl[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        #pragma unroll\n"
    "        for (int f = 0; f < 2; ++f) {\n"
    "          const int npos8 = f * 8 + g4;\n"
    "          const int koff = npos8 * 256 + kc * 16 + t4 * 2;\n"
    "          signed char c0a = ktile[koff];\n"
    "          signed char c0b = ktile[koff + 1];\n"
    "          signed char c1a = ktile[koff + 8];\n"
    "          signed char c1b = ktile[koff + 9];\n"
    "          unsigned short h0a, h0b, h1a, h1b;\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h0a), \"=h\"(h0b) : \"r\"((int) c0a), \"r\"((int) c0b));\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h1a), \"=h\"(h1b) : \"r\"((int) c1a), \"r\"((int) c1b));\n"
    "          const unsigned b0 = ((unsigned) h0a) | (((unsigned) h0b) << 16);\n"
    "          const unsigned b1 = ((unsigned) h1a) | (((unsigned) h1b) << 16);\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(ah0), \"r\"(ah1), \"r\"(ah2), \"r\"(ah3), \"r\"(b0), \"r\"(b1));\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(al0), \"r\"(al1), \"r\"(al2), \"r\"(al3), \"r\"(b0), \"r\"(b1));\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // ---- scores, tile max, one rescale ---------------------------------------------\n"
    "      float sc0[2][2], sc1[2][2];\n"
    "      float mx0 = -1.0e30f, mx1 = -1.0e30f;\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const float k0 = ksf[n0];\n"
    "        const float k1 = ksf[n0 + 1];\n"
    "        sc0[f][0] = sf[f][0] * k0;\n"
    "        sc0[f][1] = sf[f][1] * k1;\n"
    "        sc1[f][0] = sf[f][2] * k0;\n"
    "        sc1[f][1] = sf[f][3] * k1;\n"
    "        mx0 = fmaxf(mx0, fmaxf(sc0[f][0], sc0[f][1]));\n"
    "        mx1 = fmaxf(mx1, fmaxf(sc1[f][0], sc1[f][1]));\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));\n"
    "        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));\n"
    "      }\n"
    "      const float mn0 = fmaxf(m0, mx0);\n"
    "      const float mn1 = fmaxf(m1, mx1);\n"
    "      const float rc0 = KV_EXP(m0 - mn0);\n"
    "      const float rc1 = KV_EXP(m1 - mn1);\n"
    "      l0 *= rc0;\n"
    "      l1 *= rc1;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        dreg[nt * 4 + 0] *= rc0;\n"
    "        dreg[nt * 4 + 1] *= rc0;\n"
    "        dreg[nt * 4 + 2] *= rc1;\n"
    "        dreg[nt * 4 + 3] *= rc1;\n"
    "      }\n"
    "      m0 = mn0;\n"
    "      m1 = mn1;\n"
    "\n"
    "      // ---- P: exp, denominator, value scale folded in, fp16 A-frags by regrouping ----\n"
    "      float lsum0 = 0.0f, lsum1 = 0.0f;\n"
    "      float p00[2], p01[2], p10[2], p11[2];\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);\n"
    "        const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "        const float e00 = liv0 ? KV_EXP(sc0[f][0] - m0) : 0.0f;\n"
    "        const float e01 = liv1 ? KV_EXP(sc0[f][1] - m0) : 0.0f;\n"
    "        const float e10 = liv0 ? KV_EXP(sc1[f][0] - m1) : 0.0f;\n"
    "        const float e11 = liv1 ? KV_EXP(sc1[f][1] - m1) : 0.0f;\n"
    "        lsum0 += e00 + e01;\n"
    "        lsum1 += e10 + e11;\n"
    "        const float vs0 = vsf[n0];\n"
    "        const float vs1 = vsf[n0 + 1];\n"
    "        p00[f] = e00 * vs0;\n"
    "        p01[f] = e01 * vs1;\n"
    "        p10[f] = e10 * vs0;\n"
    "        p11[f] = e11 * vs1;\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);\n"
    "        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);\n"
    "      }\n"
    "      l0 += lsum0;\n"
    "      l1 += lsum1;\n"
    "\n"
    "      // A of P.V, split like Q: P = Ph + Pl, both f16, two mma a fragment.\n"
    "      // P spans [0, vs] so the high part is exact to 2^-11 and the residual\n"
    "      // carries the rest; the P.V dot then matches the scalar path to ~1e-6,\n"
    "      // below the int8 KV cell's quantization step, so a batched prefill no\n"
    "      // longer crosses cell boundaries the serial path does not cross.\n"
    "      unsigned pa0, pa1, pa2, pa3;\n"
    "      unsigned pl0, pl1, pl2, pl3;\n"
    "      {\n"
    "        unsigned short h00, h01, h10, h11, l00, l01, l10, l11;\n"
    "        unsigned short h00b, h01b, h10b, h11b, l00b, l01b, l10b, l11b;\n"
    "        split_f16(p00[0], &h00, &l00);\n"
    "        split_f16(p01[0], &h01, &l01);\n"
    "        split_f16(p10[0], &h10, &l10);\n"
    "        split_f16(p11[0], &h11, &l11);\n"
    "        split_f16(p00[1], &h00b, &l00b);\n"
    "        split_f16(p01[1], &h01b, &l01b);\n"
    "        split_f16(p10[1], &h10b, &l10b);\n"
    "        split_f16(p11[1], &h11b, &l11b);\n"
    "        pa0 = ((unsigned) h00) | (((unsigned) h01) << 16);\n"
    "        pa1 = ((unsigned) h10) | (((unsigned) h11) << 16);\n"
    "        pa2 = ((unsigned) h00b) | (((unsigned) h01b) << 16);\n"
    "        pa3 = ((unsigned) h10b) | (((unsigned) h11b) << 16);\n"
    "        pl0 = ((unsigned) l00) | (((unsigned) l01) << 16);\n"
    "        pl1 = ((unsigned) l10) | (((unsigned) l11) << 16);\n"
    "        pl2 = ((unsigned) l00b) | (((unsigned) l01b) << 16);\n"
    "        pl3 = ((unsigned) l10b) | (((unsigned) l11b) << 16);\n"
    "      }\n"
    "\n"
    "      // ---- P.V: k = the tile's 16 positions, n = 8 dims a fragment --------------------\n"
    "      const int vbase = 128;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        const int voff = nt * 8 + g4;\n"
    "        signed char w0 = ktile[t4 * 2 * 256 + vbase + voff];\n"
    "        signed char w1 = ktile[(t4 * 2 + 1) * 256 + vbase + voff];\n"
    "        signed char w2 = ktile[(8 + t4 * 2) * 256 + vbase + voff];\n"
    "        signed char w3 = ktile[(9 + t4 * 2) * 256 + vbase + voff];\n"
    "        unsigned short f0, f1, g0, g1;\n"
    "        asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "            \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(f0), \"=h\"(f1) : \"r\"((int) w0), \"r\"((int) w1));\n"
    "        asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "            \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(g0), \"=h\"(g1) : \"r\"((int) w2), \"r\"((int) w3));\n"
    "        const unsigned bb0 = ((unsigned) f0) | (((unsigned) f1) << 16);\n"
    "        const unsigned bb1 = ((unsigned) g0) | (((unsigned) g1) << 16);\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(bb0), \"r\"(bb1));\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pl0), \"r\"(pl1), \"r\"(pl2), \"r\"(pl3), \"r\"(bb0), \"r\"(bb1));\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "    if (ti + DEPTH < ntiles) { BI_MP_ISSUE(ti + DEPTH, st); }\n"
    "    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n"
    "  }\n"
    "  #undef BI_MP_ISSUE\n"
    "\n"
    "  // ---- epilogue: write the raw partial; kv_attn_combine divides by l ----------------\n"
    "  const int qh0 = kvh * 16 + g4;\n"
    "  const int qh1 = kvh * 16 + g4 + 8;\n"
    "  float * out0 = part + (((long long) pb * 32 + qh0) * groups + grp) * 130;\n"
    "  float * out1 = part + (((long long) pb * 32 + qh1) * groups + grp) * 130;\n"
    "  if (t4 == 0) {\n"
    "    out0[0] = m0;\n"
    "    out0[1] = l0;\n"
    "    out1[0] = m1;\n"
    "    out1[1] = l1;\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int nt = 0; nt < 16; ++nt) {\n"
    "    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];\n"
    "    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_mp2(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q0, const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2, const float * __restrict__ q3,\n"
    "    const float * __restrict__ q4, const float * __restrict__ q5,\n"
    "    const float * __restrict__ q6, const float * __restrict__ q7,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales) {\n"
    "  kv_attn_mp_body<2>(cells, scales, q0, q1, q2, q3, q4, q5, q6, q7,\n"
    "                     part, npos, cap, groups, windowed, nbatch,\n"
    "                     snap_cells, snap_scales);\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_mp4(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q0, const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2, const float * __restrict__ q3,\n"
    "    const float * __restrict__ q4, const float * __restrict__ q5,\n"
    "    const float * __restrict__ q6, const float * __restrict__ q7,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales) {\n"
    "  kv_attn_mp_body<4>(cells, scales, q0, q1, q2, q3, q4, q5, q6, q7,\n"
    "                     part, npos, cap, groups, windowed, nbatch,\n"
    "                     snap_cells, snap_scales);\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_mp8(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q0, const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2, const float * __restrict__ q3,\n"
    "    const float * __restrict__ q4, const float * __restrict__ q5,\n"
    "    const float * __restrict__ q6, const float * __restrict__ q7,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales) {\n"
    "  kv_attn_mp_body<8>(cells, scales, q0, q1, q2, q3, q4, q5, q6, q7,\n"
    "                     part, npos, cap, groups, windowed, nbatch,\n"
    "                     snap_cells, snap_scales);\n"
    "}\n";

static const char * BI_KV_M4_SRC =
    "\n"
    "// kv_attn_partial_m4: the decode shape on the tensor cores (8.49). One lane a\n"
    "// position, four lanes a launch, the same split-precision f16 fragments as\n"
    "// kv_attn_partial_m (8.24's parity class). The block is one (lane, kv head,\n"
    "// group); its eight warps each walk every-eighth 16-position tile of the\n"
    "// group's span with their own online-softmax state, staging their tile into\n"
    "// their own shared slice -- no block-wide barrier in the walk loop, and Q\n"
    "// residency is 8 KB (16 head rows) instead of the batch kernel's 64 KB, so\n"
    "// the block fits twice a multiprocessor. Every split-deciding count is an\n"
    "// argument per lane, so the split follows the lane's live span exactly as\n"
    "// kv_attn_partial_l4's does. Each warp writes its raw partial at slot\n"
    "// (grp*8 + warp) of this lane's groups*8 table; kv_attn_combine_l4 launched\n"
    "// with 8x the lane's group count folds them.\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_m4(\n"
    "    const signed char * __restrict__ cells0,\n"
    "    const signed char * __restrict__ cells1,\n"
    "    const signed char * __restrict__ cells2,\n"
    "    const signed char * __restrict__ cells3,\n"
    "    const float * __restrict__ scales0,\n"
    "    const float * __restrict__ scales1,\n"
    "    const float * __restrict__ scales2,\n"
    "    const float * __restrict__ scales3,\n"
    "    const float * __restrict__ q0,\n"
    "    const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2,\n"
    "    const float * __restrict__ q3,\n"
    "    float * __restrict__ part0,\n"
    "    float * __restrict__ part1,\n"
    "    float * __restrict__ part2,\n"
    "    float * __restrict__ part3,\n"
    "    long long npos0, long long npos1, long long npos2, long long npos3,\n"
    "    long long cap, long long windowed,\n"
    "    long long groups0, long long groups1, long long groups2, long long groups3, long long fp4) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int laneidx = blockIdx.x >> 1;\n"
    "  const int kvh = blockIdx.x & 1;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int g4 = lane >> 2;      // fragment row group 0..7\n"
    "  const int t4 = lane & 3;       // fragment column pair 0..3\n"
    "\n"
    "  const signed char * cells = (laneidx == 0) ? cells0 : (laneidx == 1) ? cells1\n"
    "              : (laneidx == 2) ? cells2 : cells3;\n"
    "  const float * scales = (laneidx == 0) ? scales0 : (laneidx == 1) ? scales1\n"
    "              : (laneidx == 2) ? scales2 : scales3;\n"
    "  const float * q = (laneidx == 0) ? q0 : (laneidx == 1) ? q1\n"
    "              : (laneidx == 2) ? q2 : q3;\n"
    "  float * part = (laneidx == 0) ? part0 : (laneidx == 1) ? part1\n"
    "              : (laneidx == 2) ? part2 : part3;\n"
    "  const long long npos = (laneidx == 0) ? npos0 : (laneidx == 1) ? npos1\n"
    "              : (laneidx == 2) ? npos2 : npos3;\n"
    "  const long long groups = (laneidx == 0) ? groups0 : (laneidx == 1) ? groups1\n"
    "              : (laneidx == 2) ? groups2 : groups3;\n"
    "\n"
    "  const long long end_max = npos;\n"
    "  const long long lo = (windowed != 0 && end_max > cap) ? (end_max - cap) : 0;\n"
    "  const long long span = end_max - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long gbegin = lo + (long long) grp * per;\n"
    "  long long gend = gbegin + per;\n"
    "  if (gend > npos) gend = npos;\n"
    "  const long long my_end = npos;\n"
    "\n"
    "  __shared__ unsigned short sq16h[16 * 128];\n"
    "  __shared__ unsigned short sq16l[16 * 128];\n"
    "  __shared__ signed char ktiles[8][16 * 272];\n"
    "  __shared__ float ksfw[8][16];\n"
    "  __shared__ float vsfw[8][16];\n"
    "  __shared__ unsigned kv4_lut16[256];\n"
    "  __shared__ unsigned short kv4_slut[256];\n"
    "\n"
    "  // ---- stage Q: 16 head rows of this kv head, split f16 ----\n"
    "  if (tid < 128) {\n"
    "    const int r = tid >> 3;         // head row 0..15\n"
    "    const int c8 = tid & 7;         // 8 threads a row, 16 dims each\n"
    "    const float * row = q + (long long) (kvh * 16 + r) * 128 + c8 * 16;\n"
    "    unsigned * dsth = (unsigned *) (sq16h + r * 128 + c8 * 16);\n"
    "    unsigned * dstl = (unsigned *) (sq16l + r * 128 + c8 * 16);\n"
    "    for (int d = 0; d < 8; ++d) {\n"
    "      const float v0 = row[d * 2];\n"
    "      const float v1 = row[d * 2 + 1];\n"
    "      unsigned short h0a, h1a, l0a, l1a;\n"
    "      float f0, f1;\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h0a), \"=f\"(f0) : \"f\"(v0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h1a), \"=f\"(f1) : \"f\"(v1));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l0a) : \"f\"(v0 - f0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l1a) : \"f\"(v1 - f1));\n"
    "      dsth[d] = ((unsigned) h0a) | (((unsigned) h1a) << 16);\n"
    "      dstl[d] = ((unsigned) l0a) | (((unsigned) l1a) << 16);\n"
    "    }\n"
    "  }\n"
    "  if (fp4 == 1) kv4_lut_build((unsigned) tid, kv4_lut16, kv4_slut);\n"
    "  __syncthreads();\n"
    "\n"
    "  float m0 = -1.0e30f, m1 = -1.0e30f;\n"
    "  float l0 = 0.0f, l1 = 0.0f;\n"
    "  float dreg[64];\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;\n"
    "\n"
    "  const unsigned * qrowh = (const unsigned *) sq16h;\n"
    "  const unsigned * qrowl = (const unsigned *) sq16l;\n"
    "\n"
    "  // per-warp views so f_mma17's compute text is unchanged\n"
    "  signed char * ktile = ktiles[warp];\n"
    "  float * ksf = ksfw[warp];\n"
    "  float * vsf = vsfw[warp];\n"
    "\n"
    "  for (long long p0 = gbegin + (long long) warp * 16; p0 < gend; p0 += 128) {\n"
    "    // ---- stage this warp's tile: 16 positions x 272 B (this kv head) ----\n"
    "    {\n"
    "      const int spos = lane >> 1;      // position 0..15\n"
    "      const int shalf = lane & 1;     // 128 B half (K, then V)\n"
    "      long long p = p0 + spos;\n"
    "      if (p >= gend) p = gbegin;\n"
    "      const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "      if (fp4 == 1) {\n"
    "        const unsigned char * s4 = (const unsigned char *) scales + slot * 32 + kvh * 16;\n"
    "        #pragma unroll\n"
    "        for (int u = 0; u < 4; ++u) {\n"
    "          if (shalf == 0) {\n"
    "            *(uint4 *) (ktile + spos * 272 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 256 + kvh * 64 + u * 16);\n"
    "          } else {\n"
    "            *(uint4 *) (ktile + spos * 272 + 128 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 256 + 128 + kvh * 64 + u * 16);\n"
    "          }\n"
    "        }\n"
    "        if (shalf == 0) {\n"
    "          *(uint2 *) (ktile + spos * 272 + 64) = *(const uint2 *) s4;\n"
    "          ksf[spos] = 1.0f;\n"
    "        } else {\n"
    "          *(uint2 *) (ktile + spos * 272 + 192) = *(const uint2 *) (s4 + 8);\n"
    "          vsf[spos] = 1.0f;\n"
    "        }\n"
    "      } else {\n"
    "        #pragma unroll\n"
    "        for (int u = 0; u < 8; ++u) {\n"
    "          if (shalf == 0) {\n"
    "            *(uint4 *) (ktile + spos * 272 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 512 + kvh * 128 + u * 16);\n"
    "          } else {\n"
    "            *(uint4 *) (ktile + spos * 272 + 128 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 512 + 256 + kvh * 128 + u * 16);\n"
    "          }\n"
    "        }\n"
    "        if (spos < 16 && (lane & 1) == 0) {\n"
    "          ksf[spos] = scales[slot * 4 + kvh];\n"
    "          vsf[spos] = scales[slot * 4 + 2 + kvh];\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncwarp();\n"
    "\n"
    "    const int live = (int) (gend - p0 < 16 ? gend - p0 : 16);\n"
    "    const int my_live = live;\n"
    "    if (my_live > 0) {\n"
    "      // ---- QK^T: 8 k-chunks of 16 dims x 2 n-tiles of 8 positions -------------------\n"
    "      float sf[2][4];\n"
    "      sf[0][0] = 0.0f; sf[0][1] = 0.0f; sf[0][2] = 0.0f; sf[0][3] = 0.0f;\n"
    "      sf[1][0] = 0.0f; sf[1][1] = 0.0f; sf[1][2] = 0.0f; sf[1][3] = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int kc = 0; kc < 8; ++kc) {\n"
    "        const unsigned ah0 = qrowh[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned ah1 = qrowh[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned ah2 = qrowh[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned ah3 = qrowh[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al0 = qrowl[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned al1 = qrowl[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned al2 = qrowl[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al3 = qrowl[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        #pragma unroll\n"
    "        for (int f = 0; f < 2; ++f) {\n"
    "          const int npos8 = f * 8 + g4;\n"
    "          unsigned b0, b1;\n"
    "          if (fp4 == 1) {\n"
    "            const int kbase = npos8 * 272;\n"
    "            const unsigned ks = (unsigned) kv4_slut[(unsigned char) ktile[kbase + 64 + kc]];\n"
    "            b0 = kv4_h2mul(kv4_lut16[(unsigned char) ktile[kbase + kc * 8 + t4]], ks);\n"
    "            b1 = kv4_h2mul(kv4_lut16[(unsigned char) ktile[kbase + kc * 8 + 4 + t4]], ks);\n"
    "          } else {\n"
    "            const int koff = npos8 * 272 + kc * 16 + t4 * 2;\n"
    "            signed char c0a = ktile[koff];\n"
    "            signed char c0b = ktile[koff + 1];\n"
    "            signed char c1a = ktile[koff + 8];\n"
    "            signed char c1b = ktile[koff + 9];\n"
    "            unsigned short h0a, h0b, h1a, h1b;\n"
    "            asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h0a), \"=h\"(h0b) : \"r\"((int) c0a), \"r\"((int) c0b));\n"
    "            asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h1a), \"=h\"(h1b) : \"r\"((int) c1a), \"r\"((int) c1b));\n"
    "            b0 = ((unsigned) h0a) | (((unsigned) h0b) << 16);\n"
    "            b1 = ((unsigned) h1a) | (((unsigned) h1b) << 16);\n"
    "          }\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(ah0), \"r\"(ah1), \"r\"(ah2), \"r\"(ah3), \"r\"(b0), \"r\"(b1));\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(al0), \"r\"(al1), \"r\"(al2), \"r\"(al3), \"r\"(b0), \"r\"(b1));\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // ---- scores, tile max, one rescale ---------------------------------------------\n"
    "      float sc0[2][2], sc1[2][2];\n"
    "      float mx0 = -1.0e30f, mx1 = -1.0e30f;\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const float k0 = ksf[n0];\n"
    "        const float k1 = ksf[n0 + 1];\n"
    "        sc0[f][0] = sf[f][0] * k0;\n"
    "        sc0[f][1] = sf[f][1] * k1;\n"
    "        sc1[f][0] = sf[f][2] * k0;\n"
    "        sc1[f][1] = sf[f][3] * k1;\n"
    "        mx0 = fmaxf(mx0, fmaxf(sc0[f][0], sc0[f][1]));\n"
    "        mx1 = fmaxf(mx1, fmaxf(sc1[f][0], sc1[f][1]));\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));\n"
    "        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));\n"
    "      }\n"
    "      const float mn0 = fmaxf(m0, mx0);\n"
    "      const float mn1 = fmaxf(m1, mx1);\n"
    "      const float rc0 = KV_EXP(m0 - mn0);\n"
    "      const float rc1 = KV_EXP(m1 - mn1);\n"
    "      l0 *= rc0;\n"
    "      l1 *= rc1;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        dreg[nt * 4 + 0] *= rc0;\n"
    "        dreg[nt * 4 + 1] *= rc0;\n"
    "        dreg[nt * 4 + 2] *= rc1;\n"
    "        dreg[nt * 4 + 3] *= rc1;\n"
    "      }\n"
    "      m0 = mn0;\n"
    "      m1 = mn1;\n"
    "\n"
    "      // ---- P: exp, denominator, value scale folded in, fp16 A-frags by regrouping ----\n"
    "      float lsum0 = 0.0f, lsum1 = 0.0f;\n"
    "      float p00[2], p01[2], p10[2], p11[2];\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const bool liv0 = (n0 < my_live) && (n0 < live);\n"
    "        const bool liv1 = (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "        const float e00 = liv0 ? KV_EXP(sc0[f][0] - m0) : 0.0f;\n"
    "        const float e01 = liv1 ? KV_EXP(sc0[f][1] - m0) : 0.0f;\n"
    "        const float e10 = liv0 ? KV_EXP(sc1[f][0] - m1) : 0.0f;\n"
    "        const float e11 = liv1 ? KV_EXP(sc1[f][1] - m1) : 0.0f;\n"
    "        lsum0 += e00 + e01;\n"
    "        lsum1 += e10 + e11;\n"
    "        const float vs0 = vsf[n0];\n"
    "        const float vs1 = vsf[n0 + 1];\n"
    "        p00[f] = e00 * vs0;\n"
    "        p01[f] = e01 * vs1;\n"
    "        p10[f] = e10 * vs0;\n"
    "        p11[f] = e11 * vs1;\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);\n"
    "        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);\n"
    "      }\n"
    "      l0 += lsum0;\n"
    "      l1 += lsum1;\n"
    "\n"
    "      // A of P.V, split like Q: P = Ph + Pl, both f16, two mma a fragment.\n"
    "      // P spans [0, vs] so the high part is exact to 2^-11 and the residual\n"
    "      // carries the rest; the P.V dot then matches the scalar path to ~1e-6,\n"
    "      // below the int8 KV cell's quantization step, so a batched prefill no\n"
    "      // longer crosses cell boundaries the serial path does not cross.\n"
    "      unsigned pa0, pa1, pa2, pa3;\n"
    "      unsigned pl0, pl1, pl2, pl3;\n"
    "      {\n"
    "        unsigned short h00, h01, h10, h11, l00, l01, l10, l11;\n"
    "        unsigned short h00b, h01b, h10b, h11b, l00b, l01b, l10b, l11b;\n"
    "        split_f16(p00[0], &h00, &l00);\n"
    "        split_f16(p01[0], &h01, &l01);\n"
    "        split_f16(p10[0], &h10, &l10);\n"
    "        split_f16(p11[0], &h11, &l11);\n"
    "        split_f16(p00[1], &h00b, &l00b);\n"
    "        split_f16(p01[1], &h01b, &l01b);\n"
    "        split_f16(p10[1], &h10b, &l10b);\n"
    "        split_f16(p11[1], &h11b, &l11b);\n"
    "        pa0 = ((unsigned) h00) | (((unsigned) h01) << 16);\n"
    "        pa1 = ((unsigned) h10) | (((unsigned) h11) << 16);\n"
    "        pa2 = ((unsigned) h00b) | (((unsigned) h01b) << 16);\n"
    "        pa3 = ((unsigned) h10b) | (((unsigned) h11b) << 16);\n"
    "        pl0 = ((unsigned) l00) | (((unsigned) l01) << 16);\n"
    "        pl1 = ((unsigned) l10) | (((unsigned) l11) << 16);\n"
    "        pl2 = ((unsigned) l00b) | (((unsigned) l01b) << 16);\n"
    "        pl3 = ((unsigned) l10b) | (((unsigned) l11b) << 16);\n"
    "      }\n"
    "\n"
    "      // ---- P.V: k = the tile's 16 positions, n = 8 dims a fragment --------------------\n"
    "      const int vbase = 128;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        const int voff = nt * 8 + g4;\n"
    "        unsigned bb0, bb1;\n"
    "        if (fp4 == 1) {\n"
    "          const int vg = voff >> 4, vhi = voff & 1;\n"
    "          const int vo = vbase + (voff >> 1);\n"
    "          const unsigned s0 = (unsigned) kv4_slut[(unsigned char) ktile[t4 * 2 * 272 + 192 + vg]];\n"
    "          const unsigned s1 = (unsigned) kv4_slut[(unsigned char) ktile[(t4 * 2 + 1) * 272 + 192 + vg]];\n"
    "          const unsigned s2 = (unsigned) kv4_slut[(unsigned char) ktile[(8 + t4 * 2) * 272 + 192 + vg]];\n"
    "          const unsigned s3 = (unsigned) kv4_slut[(unsigned char) ktile[(9 + t4 * 2) * 272 + 192 + vg]];\n"
    "          bb0 = kv4_same2((unsigned char) ktile[t4 * 2 * 272 + vo], (unsigned char) ktile[(t4 * 2 + 1) * 272 + vo], vhi, kv4_lut16, s0, s1);\n"
    "          bb1 = kv4_same2((unsigned char) ktile[(8 + t4 * 2) * 272 + vo], (unsigned char) ktile[(9 + t4 * 2) * 272 + vo], vhi, kv4_lut16, s2, s3);\n"
    "        } else {\n"
    "          signed char w0 = ktile[t4 * 2 * 272 + vbase + voff];\n"
    "          signed char w1 = ktile[(t4 * 2 + 1) * 272 + vbase + voff];\n"
    "          signed char w2 = ktile[(8 + t4 * 2) * 272 + vbase + voff];\n"
    "          signed char w3 = ktile[(9 + t4 * 2) * 272 + vbase + voff];\n"
    "          unsigned short f0, f1, g0, g1;\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(f0), \"=h\"(f1) : \"r\"((int) w0), \"r\"((int) w1));\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(g0), \"=h\"(g1) : \"r\"((int) w2), \"r\"((int) w3));\n"
    "          bb0 = ((unsigned) f0) | (((unsigned) f1) << 16);\n"
    "          bb1 = ((unsigned) g0) | (((unsigned) g1) << 16);\n"
    "        }\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(bb0), \"r\"(bb1));\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pl0), \"r\"(pl1), \"r\"(pl2), \"r\"(pl3), \"r\"(bb0), \"r\"(bb1));\n"
    "      }\n"
    "    }\n"
    "\n"
    "    __syncwarp();\n"
    "  }\n"
    "\n"
    "  // ---- epilogue: this warp's raw partial at slot (grp*8 + warp) of a groups*8 table ----\n"
    "  // The grid carries the widest lane's group count, so a block whose group index is past its\n"
    "  // own lane's count walks nothing; its slot would fall past this lane's groups*8 table and\n"
    "  // clobber the next head's live partials, so it writes nothing. Every slot below groups*8\n"
    "  // is written by exactly one block of its own.\n"
    "  const long long g8 = groups * 8;\n"
    "  const long long gslot = (long long) grp * 8 + warp;\n"
    "  if (gslot < g8) {\n"
    "  const int qh0 = kvh * 16 + g4;\n"
    "  const int qh1 = kvh * 16 + g4 + 8;\n"
    "  float * out0 = part + (((long long) qh0) * g8 + gslot) * 130;\n"
    "  float * out1 = part + (((long long) qh1) * g8 + gslot) * 130;\n"
    "  if (t4 == 0) {\n"
    "    out0[0] = m0;\n"
    "    out0[1] = l0;\n"
    "    out1[0] = m1;\n"
    "    out1[1] = l1;\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int nt = 0; nt < 16; ++nt) {\n"
    "    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];\n"
    "    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];\n"
    "  }\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_m4_pos(\n"
    "    const signed char * __restrict__ cells0,\n"
    "    const signed char * __restrict__ cells1,\n"
    "    const signed char * __restrict__ cells2,\n"
    "    const signed char * __restrict__ cells3,\n"
    "    const float * __restrict__ scales0,\n"
    "    const float * __restrict__ scales1,\n"
    "    const float * __restrict__ scales2,\n"
    "    const float * __restrict__ scales3,\n"
    "    const float * __restrict__ q0,\n"
    "    const float * __restrict__ q1,\n"
    "    const float * __restrict__ q2,\n"
    "    const float * __restrict__ q3,\n"
    "    float * __restrict__ part0,\n"
    "    float * __restrict__ part1,\n"
    "    float * __restrict__ part2,\n"
    "    float * __restrict__ part3,\n"
    "    const long long * __restrict__ npos_tab,\n"
    "    long long cap, long long windowed,\n"
    "    long long groups0, long long groups1, long long groups2, long long groups3, long long fp4) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int laneidx = blockIdx.x >> 1;\n"
    "  const int kvh = blockIdx.x & 1;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int g4 = lane >> 2;      // fragment row group 0..7\n"
    "  const int t4 = lane & 3;       // fragment column pair 0..3\n"
    "\n"
    "  const signed char * cells = (laneidx == 0) ? cells0 : (laneidx == 1) ? cells1\n"
    "              : (laneidx == 2) ? cells2 : cells3;\n"
    "  const float * scales = (laneidx == 0) ? scales0 : (laneidx == 1) ? scales1\n"
    "              : (laneidx == 2) ? scales2 : scales3;\n"
    "  const float * q = (laneidx == 0) ? q0 : (laneidx == 1) ? q1\n"
    "              : (laneidx == 2) ? q2 : q3;\n"
    "  float * part = (laneidx == 0) ? part0 : (laneidx == 1) ? part1\n"
    "              : (laneidx == 2) ? part2 : part3;\n"
    "  const long long npos = npos_tab[laneidx];\n"
    "  const long long groups = (laneidx == 0) ? groups0 : (laneidx == 1) ? groups1\n"
    "              : (laneidx == 2) ? groups2 : groups3;\n"
    "\n"
    "  const long long end_max = npos;\n"
    "  const long long lo = (windowed != 0 && end_max > cap) ? (end_max - cap) : 0;\n"
    "  const long long span = end_max - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long gbegin = lo + (long long) grp * per;\n"
    "  long long gend = gbegin + per;\n"
    "  if (gend > npos) gend = npos;\n"
    "  const long long my_end = npos;\n"
    "\n"
    "  __shared__ unsigned short sq16h[16 * 128];\n"
    "  __shared__ unsigned short sq16l[16 * 128];\n"
    "  __shared__ signed char ktiles[8][16 * 272];\n"
    "  __shared__ float ksfw[8][16];\n"
    "  __shared__ float vsfw[8][16];\n"
    "  __shared__ unsigned kv4_lut16[256];\n"
    "  __shared__ unsigned short kv4_slut[256];\n"
    "\n"
    "  // ---- stage Q: 16 head rows of this kv head, split f16 ----\n"
    "  if (tid < 128) {\n"
    "    const int r = tid >> 3;         // head row 0..15\n"
    "    const int c8 = tid & 7;         // 8 threads a row, 16 dims each\n"
    "    const float * row = q + (long long) (kvh * 16 + r) * 128 + c8 * 16;\n"
    "    unsigned * dsth = (unsigned *) (sq16h + r * 128 + c8 * 16);\n"
    "    unsigned * dstl = (unsigned *) (sq16l + r * 128 + c8 * 16);\n"
    "    for (int d = 0; d < 8; ++d) {\n"
    "      const float v0 = row[d * 2];\n"
    "      const float v1 = row[d * 2 + 1];\n"
    "      unsigned short h0a, h1a, l0a, l1a;\n"
    "      float f0, f1;\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h0a), \"=f\"(f0) : \"f\"(v0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "          \"cvt.f32.f16 %1, %0;\"\n"
    "          : \"=h\"(h1a), \"=f\"(f1) : \"f\"(v1));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l0a) : \"f\"(v0 - f0));\n"
    "      asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(l1a) : \"f\"(v1 - f1));\n"
    "      dsth[d] = ((unsigned) h0a) | (((unsigned) h1a) << 16);\n"
    "      dstl[d] = ((unsigned) l0a) | (((unsigned) l1a) << 16);\n"
    "    }\n"
    "  }\n"
    "  if (fp4 == 1) kv4_lut_build((unsigned) tid, kv4_lut16, kv4_slut);\n"
    "  __syncthreads();\n"
    "\n"
    "  float m0 = -1.0e30f, m1 = -1.0e30f;\n"
    "  float l0 = 0.0f, l1 = 0.0f;\n"
    "  float dreg[64];\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;\n"
    "\n"
    "  const unsigned * qrowh = (const unsigned *) sq16h;\n"
    "  const unsigned * qrowl = (const unsigned *) sq16l;\n"
    "\n"
    "  // per-warp views so f_mma17's compute text is unchanged\n"
    "  signed char * ktile = ktiles[warp];\n"
    "  float * ksf = ksfw[warp];\n"
    "  float * vsf = vsfw[warp];\n"
    "\n"
    "  for (long long p0 = gbegin + (long long) warp * 16; p0 < gend; p0 += 128) {\n"
    "    // ---- stage this warp's tile: 16 positions x 272 B (this kv head) ----\n"
    "    {\n"
    "      const int spos = lane >> 1;      // position 0..15\n"
    "      const int shalf = lane & 1;     // 128 B half (K, then V)\n"
    "      long long p = p0 + spos;\n"
    "      if (p >= gend) p = gbegin;\n"
    "      const long long slot = (windowed != 0) ? (p % cap) : p;\n"
    "      if (fp4 == 1) {\n"
    "        const unsigned char * s4 = (const unsigned char *) scales + slot * 32 + kvh * 16;\n"
    "        #pragma unroll\n"
    "        for (int u = 0; u < 4; ++u) {\n"
    "          if (shalf == 0) {\n"
    "            *(uint4 *) (ktile + spos * 272 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 256 + kvh * 64 + u * 16);\n"
    "          } else {\n"
    "            *(uint4 *) (ktile + spos * 272 + 128 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 256 + 128 + kvh * 64 + u * 16);\n"
    "          }\n"
    "        }\n"
    "        if (shalf == 0) {\n"
    "          *(uint2 *) (ktile + spos * 272 + 64) = *(const uint2 *) s4;\n"
    "          ksf[spos] = 1.0f;\n"
    "        } else {\n"
    "          *(uint2 *) (ktile + spos * 272 + 192) = *(const uint2 *) (s4 + 8);\n"
    "          vsf[spos] = 1.0f;\n"
    "        }\n"
    "      } else {\n"
    "        #pragma unroll\n"
    "        for (int u = 0; u < 8; ++u) {\n"
    "          if (shalf == 0) {\n"
    "            *(uint4 *) (ktile + spos * 272 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 512 + kvh * 128 + u * 16);\n"
    "          } else {\n"
    "            *(uint4 *) (ktile + spos * 272 + 128 + u * 16) =\n"
    "                *(const uint4 *) (cells + slot * 512 + 256 + kvh * 128 + u * 16);\n"
    "          }\n"
    "        }\n"
    "        if (spos < 16 && (lane & 1) == 0) {\n"
    "          ksf[spos] = scales[slot * 4 + kvh];\n"
    "          vsf[spos] = scales[slot * 4 + 2 + kvh];\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    __syncwarp();\n"
    "\n"
    "    const int live = (int) (gend - p0 < 16 ? gend - p0 : 16);\n"
    "    const int my_live = live;\n"
    "    if (my_live > 0) {\n"
    "      // ---- QK^T: 8 k-chunks of 16 dims x 2 n-tiles of 8 positions -------------------\n"
    "      float sf[2][4];\n"
    "      sf[0][0] = 0.0f; sf[0][1] = 0.0f; sf[0][2] = 0.0f; sf[0][3] = 0.0f;\n"
    "      sf[1][0] = 0.0f; sf[1][1] = 0.0f; sf[1][2] = 0.0f; sf[1][3] = 0.0f;\n"
    "      #pragma unroll\n"
    "      for (int kc = 0; kc < 8; ++kc) {\n"
    "        const unsigned ah0 = qrowh[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned ah1 = qrowh[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned ah2 = qrowh[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned ah3 = qrowh[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al0 = qrowl[g4 * 64 + kc * 8 + t4];\n"
    "        const unsigned al1 = qrowl[(g4 + 8) * 64 + kc * 8 + t4];\n"
    "        const unsigned al2 = qrowl[g4 * 64 + kc * 8 + 4 + t4];\n"
    "        const unsigned al3 = qrowl[(g4 + 8) * 64 + kc * 8 + 4 + t4];\n"
    "        #pragma unroll\n"
    "        for (int f = 0; f < 2; ++f) {\n"
    "          const int npos8 = f * 8 + g4;\n"
    "          unsigned b0, b1;\n"
    "          if (fp4 == 1) {\n"
    "            const int kbase = npos8 * 272;\n"
    "            const unsigned ks = (unsigned) kv4_slut[(unsigned char) ktile[kbase + 64 + kc]];\n"
    "            b0 = kv4_h2mul(kv4_lut16[(unsigned char) ktile[kbase + kc * 8 + t4]], ks);\n"
    "            b1 = kv4_h2mul(kv4_lut16[(unsigned char) ktile[kbase + kc * 8 + 4 + t4]], ks);\n"
    "          } else {\n"
    "            const int koff = npos8 * 272 + kc * 16 + t4 * 2;\n"
    "            signed char c0a = ktile[koff];\n"
    "            signed char c0b = ktile[koff + 1];\n"
    "            signed char c1a = ktile[koff + 8];\n"
    "            signed char c1b = ktile[koff + 9];\n"
    "            unsigned short h0a, h0b, h1a, h1b;\n"
    "            asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h0a), \"=h\"(h0b) : \"r\"((int) c0a), \"r\"((int) c0b));\n"
    "            asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "                \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(h1a), \"=h\"(h1b) : \"r\"((int) c1a), \"r\"((int) c1b));\n"
    "            b0 = ((unsigned) h0a) | (((unsigned) h0b) << 16);\n"
    "            b1 = ((unsigned) h1a) | (((unsigned) h1b) << 16);\n"
    "          }\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(ah0), \"r\"(ah1), \"r\"(ah2), \"r\"(ah3), \"r\"(b0), \"r\"(b1));\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(al0), \"r\"(al1), \"r\"(al2), \"r\"(al3), \"r\"(b0), \"r\"(b1));\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // ---- scores, tile max, one rescale ---------------------------------------------\n"
    "      float sc0[2][2], sc1[2][2];\n"
    "      float mx0 = -1.0e30f, mx1 = -1.0e30f;\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const float k0 = ksf[n0];\n"
    "        const float k1 = ksf[n0 + 1];\n"
    "        sc0[f][0] = sf[f][0] * k0;\n"
    "        sc0[f][1] = sf[f][1] * k1;\n"
    "        sc1[f][0] = sf[f][2] * k0;\n"
    "        sc1[f][1] = sf[f][3] * k1;\n"
    "        mx0 = fmaxf(mx0, fmaxf(sc0[f][0], sc0[f][1]));\n"
    "        mx1 = fmaxf(mx1, fmaxf(sc1[f][0], sc1[f][1]));\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));\n"
    "        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));\n"
    "      }\n"
    "      const float mn0 = fmaxf(m0, mx0);\n"
    "      const float mn1 = fmaxf(m1, mx1);\n"
    "      const float rc0 = KV_EXP(m0 - mn0);\n"
    "      const float rc1 = KV_EXP(m1 - mn1);\n"
    "      l0 *= rc0;\n"
    "      l1 *= rc1;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        dreg[nt * 4 + 0] *= rc0;\n"
    "        dreg[nt * 4 + 1] *= rc0;\n"
    "        dreg[nt * 4 + 2] *= rc1;\n"
    "        dreg[nt * 4 + 3] *= rc1;\n"
    "      }\n"
    "      m0 = mn0;\n"
    "      m1 = mn1;\n"
    "\n"
    "      // ---- P: exp, denominator, value scale folded in, fp16 A-frags by regrouping ----\n"
    "      float lsum0 = 0.0f, lsum1 = 0.0f;\n"
    "      float p00[2], p01[2], p10[2], p11[2];\n"
    "      #pragma unroll\n"
    "      for (int f = 0; f < 2; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const bool liv0 = (n0 < my_live) && (n0 < live);\n"
    "        const bool liv1 = (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "        const float e00 = liv0 ? KV_EXP(sc0[f][0] - m0) : 0.0f;\n"
    "        const float e01 = liv1 ? KV_EXP(sc0[f][1] - m0) : 0.0f;\n"
    "        const float e10 = liv0 ? KV_EXP(sc1[f][0] - m1) : 0.0f;\n"
    "        const float e11 = liv1 ? KV_EXP(sc1[f][1] - m1) : 0.0f;\n"
    "        lsum0 += e00 + e01;\n"
    "        lsum1 += e10 + e11;\n"
    "        const float vs0 = vsf[n0];\n"
    "        const float vs1 = vsf[n0 + 1];\n"
    "        p00[f] = e00 * vs0;\n"
    "        p01[f] = e01 * vs1;\n"
    "        p10[f] = e10 * vs0;\n"
    "        p11[f] = e11 * vs1;\n"
    "      }\n"
    "      #pragma unroll\n"
    "      for (int off = 1; off <= 2; off <<= 1) {\n"
    "        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);\n"
    "        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);\n"
    "      }\n"
    "      l0 += lsum0;\n"
    "      l1 += lsum1;\n"
    "\n"
    "      // A of P.V, split like Q: P = Ph + Pl, both f16, two mma a fragment.\n"
    "      // P spans [0, vs] so the high part is exact to 2^-11 and the residual\n"
    "      // carries the rest; the P.V dot then matches the scalar path to ~1e-6,\n"
    "      // below the int8 KV cell's quantization step, so a batched prefill no\n"
    "      // longer crosses cell boundaries the serial path does not cross.\n"
    "      unsigned pa0, pa1, pa2, pa3;\n"
    "      unsigned pl0, pl1, pl2, pl3;\n"
    "      {\n"
    "        unsigned short h00, h01, h10, h11, l00, l01, l10, l11;\n"
    "        unsigned short h00b, h01b, h10b, h11b, l00b, l01b, l10b, l11b;\n"
    "        split_f16(p00[0], &h00, &l00);\n"
    "        split_f16(p01[0], &h01, &l01);\n"
    "        split_f16(p10[0], &h10, &l10);\n"
    "        split_f16(p11[0], &h11, &l11);\n"
    "        split_f16(p00[1], &h00b, &l00b);\n"
    "        split_f16(p01[1], &h01b, &l01b);\n"
    "        split_f16(p10[1], &h10b, &l10b);\n"
    "        split_f16(p11[1], &h11b, &l11b);\n"
    "        pa0 = ((unsigned) h00) | (((unsigned) h01) << 16);\n"
    "        pa1 = ((unsigned) h10) | (((unsigned) h11) << 16);\n"
    "        pa2 = ((unsigned) h00b) | (((unsigned) h01b) << 16);\n"
    "        pa3 = ((unsigned) h10b) | (((unsigned) h11b) << 16);\n"
    "        pl0 = ((unsigned) l00) | (((unsigned) l01) << 16);\n"
    "        pl1 = ((unsigned) l10) | (((unsigned) l11) << 16);\n"
    "        pl2 = ((unsigned) l00b) | (((unsigned) l01b) << 16);\n"
    "        pl3 = ((unsigned) l10b) | (((unsigned) l11b) << 16);\n"
    "      }\n"
    "\n"
    "      // ---- P.V: k = the tile's 16 positions, n = 8 dims a fragment --------------------\n"
    "      const int vbase = 128;\n"
    "      #pragma unroll\n"
    "      for (int nt = 0; nt < 16; ++nt) {\n"
    "        const int voff = nt * 8 + g4;\n"
    "        unsigned bb0, bb1;\n"
    "        if (fp4 == 1) {\n"
    "          const int vg = voff >> 4, vhi = voff & 1;\n"
    "          const int vo = vbase + (voff >> 1);\n"
    "          const unsigned s0 = (unsigned) kv4_slut[(unsigned char) ktile[t4 * 2 * 272 + 192 + vg]];\n"
    "          const unsigned s1 = (unsigned) kv4_slut[(unsigned char) ktile[(t4 * 2 + 1) * 272 + 192 + vg]];\n"
    "          const unsigned s2 = (unsigned) kv4_slut[(unsigned char) ktile[(8 + t4 * 2) * 272 + 192 + vg]];\n"
    "          const unsigned s3 = (unsigned) kv4_slut[(unsigned char) ktile[(9 + t4 * 2) * 272 + 192 + vg]];\n"
    "          bb0 = kv4_same2((unsigned char) ktile[t4 * 2 * 272 + vo], (unsigned char) ktile[(t4 * 2 + 1) * 272 + vo], vhi, kv4_lut16, s0, s1);\n"
    "          bb1 = kv4_same2((unsigned char) ktile[(8 + t4 * 2) * 272 + vo], (unsigned char) ktile[(9 + t4 * 2) * 272 + vo], vhi, kv4_lut16, s2, s3);\n"
    "        } else {\n"
    "          signed char w0 = ktile[t4 * 2 * 272 + vbase + voff];\n"
    "          signed char w1 = ktile[(t4 * 2 + 1) * 272 + vbase + voff];\n"
    "          signed char w2 = ktile[(8 + t4 * 2) * 272 + vbase + voff];\n"
    "          signed char w3 = ktile[(9 + t4 * 2) * 272 + vbase + voff];\n"
    "          unsigned short f0, f1, g0, g1;\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(f0), \"=h\"(f1) : \"r\"((int) w0), \"r\"((int) w1));\n"
    "          asm(\"cvt.rn.f16.s32 %0, %2;\\n\"\n"
    "              \"cvt.rn.f16.s32 %1, %3;\" : \"=h\"(g0), \"=h\"(g1) : \"r\"((int) w2), \"r\"((int) w3));\n"
    "          bb0 = ((unsigned) f0) | (((unsigned) f1) << 16);\n"
    "          bb1 = ((unsigned) g0) | (((unsigned) g1) << 16);\n"
    "        }\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(bb0), \"r\"(bb1));\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                       \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                     : \"r\"(pl0), \"r\"(pl1), \"r\"(pl2), \"r\"(pl3), \"r\"(bb0), \"r\"(bb1));\n"
    "      }\n"
    "    }\n"
    "\n"
    "    __syncwarp();\n"
    "  }\n"
    "\n"
    "  // ---- epilogue: this warp's raw partial at slot (grp*8 + warp) of a groups*8 table ----\n"
    "  // The grid carries the widest lane's group count, so a block whose group index is past its\n"
    "  // own lane's count walks nothing; its slot would fall past this lane's groups*8 table and\n"
    "  // clobber the next head's live partials, so it writes nothing. Every slot below groups*8\n"
    "  // is written by exactly one block of its own.\n"
    "  const long long g8 = groups * 8;\n"
    "  const long long gslot = (long long) grp * 8 + warp;\n"
    "  if (gslot < g8) {\n"
    "  const int qh0 = kvh * 16 + g4;\n"
    "  const int qh1 = kvh * 16 + g4 + 8;\n"
    "  float * out0 = part + (((long long) qh0) * g8 + gslot) * 130;\n"
    "  float * out1 = part + (((long long) qh1) * g8 + gslot) * 130;\n"
    "  if (t4 == 0) {\n"
    "    out0[0] = m0;\n"
    "    out0[1] = l0;\n"
    "    out1[0] = m1;\n"
    "    out1[1] = l1;\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int nt = 0; nt < 16; ++nt) {\n"
    "    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];\n"
    "    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];\n"
    "  }\n"
    "  }\n"
    "}\n"
    ;

static const char * BI_LOOP_SRC =
    "__device__ __forceinline__ float loop_block_sum(float v, float * red, int tid, int nt) {\n"
    "  __syncthreads();\n"
    "  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);\n"
    "  if ((tid & 31) == 0) red[tid >> 5] = v;\n"
    "  __syncthreads();\n"
    "  float t = 0.0f;\n"
    "  for (int k = 0; k < (nt >> 5); ++k) t += red[k];\n"
    "  __syncthreads();\n"
    "  return t;\n"
    "}\n"
    "\n"
    "\n"
    "// The loop adapter's mixer and entry on the card, four lanes one launch (8.51). The host\n"
    "// versions (glimmer_loop.blood's loop_mixer / loop_entry) are the pinned reference; these\n"
    "// kernels are the same arithmetic fused so the decode step stops paying a device-to-host\n"
    "// round trip and a host combine at each of the nine sites (the entry and the eight\n"
    "// mixers). One block a lane, 512 threads; every reduction is a block reduction; ns, na\n"
    "// and u are formed on the fly from their inputs rather than staged, so the block needs\n"
    "// no large shared: just the rank-wide mid table and the reduction scratch.\n"
    "extern \"C\" __global__ __launch_bounds__(512) void loop_mixer_l4(\n"
    "    float * __restrict__ r0, float * __restrict__ r1,\n"
    "    float * __restrict__ r2, float * __restrict__ r3,\n"
    "    const float * __restrict__ m0, const float * __restrict__ m1,\n"
    "    const float * __restrict__ m2, const float * __restrict__ m3,\n"
    "    const float * __restrict__ norm,\n"
    "    const float * __restrict__ mix_a, const float * __restrict__ mix_b,\n"
    "    const float * __restrict__ gamma, const float * __restrict__ gamma_p,\n"
    "    const float * __restrict__ gamma_r,\n"
    "    const float * __restrict__ dkap, const float * __restrict__ dkap_p,\n"
    "    const float * __restrict__ dkap_r,\n"
    "    long long h, long long rank, float amp, float eps) {\n"
    "  const int lane = blockIdx.x;\n"
    "  float * r = (lane == 0) ? r0 : (lane == 1) ? r1 : (lane == 2) ? r2 : r3;\n"
    "  const float * m = (lane == 0) ? m0 : (lane == 1) ? m1 : (lane == 2) ? m2 : m3;\n"
    "  const int tid = threadIdx.x;\n"
    "  const int nt = (int) blockDim.x;\n"
    "  __shared__ float sh_mid[32];\n"
    "  __shared__ float sh_red[32];\n"
    "  __shared__ float sh_part[512];\n"
    "\n"
    "  // block sum: every thread leaves with the total\n"
    "\n"
    "  // ---- rms(M), rms(R): the two norms the mixer needs first ----\n"
    "  float sm = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sm += m[i] * m[i];\n"
    "  sm = loop_block_sum(sm, sh_red, tid, nt);\n"
    "  const float inv_m = 1.0f / sqrtf(sm / (float) h + eps);\n"
    "  float sr = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sr += r[i] * r[i];\n"
    "  sr = loop_block_sum(sr, sh_red, tid, nt);\n"
    "  const float rms_r = sqrtf(sr / (float) h + eps);\n"
    "\n"
    "  // ---- mid = mix_a . u with u = M * norm / rms(M) formed on the fly ----\n"
    "  const int row = tid >> 4;          // rank row, 16 threads a row (rank <= 32)\n"
    "  const int sub = tid & 15;\n"
    "  if (row < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (long long i = sub; i < h; i += 16) acc += mix_a[row * h + i] * (m[i] * norm[i] * inv_m);\n"
    "    sh_part[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (tid < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];\n"
    "    sh_mid[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  // ---- delta and its squares, in registers: 13 elements a thread at h = 6656 ----\n"
    "  float dreg[16];\n"
    "  int dn = 0;\n"
    "  float sd = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) {\n"
    "    float acc = 0.0f;\n"
    "    const float * brow = mix_b + i * rank;\n"
    "    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];\n"
    "    dreg[dn++] = acc;\n"
    "    sd += acc * acc;\n"
    "  }\n"
    "  sd = loop_block_sum(sd, sh_red, tid, nt);\n"
    "  const float rms_d = sqrtf(sd / (float) h + eps);\n"
    "  const float scale = rms_r / rms_d;\n"
    "\n"
    "  // ---- the combine, in place on R: R' = R + dk*R + g*(delta*scale) ----\n"
    "  for (long long i = tid, k = 0; i < h; i += nt, ++k) {\n"
    "    const float g = tanhf(amp * (gamma[i] + gamma_p[i] + gamma_r[i]));\n"
    "    const float dk = tanhf(amp * (dkap[i] + dkap_p[i] + dkap_r[i]));\n"
    "    const float d = dreg[k] * scale;\n"
    "    r[i] = r[i] + dk * r[i] + g * d;\n"
    "  }\n"
    "}\n"
    "\n"
    "// The workspace entry: R = A + gs * (s_hat - A) + gm * d, with s_hat the normed previous\n"
    "// stream rescaled to the anchor's rms and d the entry delta rescaled to it. ns and na are\n"
    "// formed on the fly inside the matvec and the combine, so nothing wide is ever staged.\n"
    "extern \"C\" __global__ __launch_bounds__(512) void loop_entry_l4(\n"
    "    float * __restrict__ r0, float * __restrict__ r1,\n"
    "    float * __restrict__ r2, float * __restrict__ r3,\n"
    "    const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "    const float * __restrict__ a2, const float * __restrict__ a3,\n"
    "    const float * __restrict__ m0, const float * __restrict__ m1,\n"
    "    const float * __restrict__ m2, const float * __restrict__ m3,\n"
    "    const float * __restrict__ norm_s, const float * __restrict__ norm_a,\n"
    "    const float * __restrict__ entry_a, const float * __restrict__ entry_b,\n"
    "    const float * __restrict__ gs_b, const float * __restrict__ gs_p,\n"
    "    const float * __restrict__ gs_r,\n"
    "    const float * __restrict__ gm_b, const float * __restrict__ gm_p,\n"
    "    const float * __restrict__ gm_r,\n"
    "    long long h, long long rank, float amp, float eps) {\n"
    "  const int lane = blockIdx.x;\n"
    "  float * r = (lane == 0) ? r0 : (lane == 1) ? r1 : (lane == 2) ? r2 : r3;\n"
    "  const float * a = (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 : a3;\n"
    "  const float * m = (lane == 0) ? m0 : (lane == 1) ? m1 : (lane == 2) ? m2 : m3;\n"
    "  const int tid = threadIdx.x;\n"
    "  const int nt = (int) blockDim.x;\n"
    "  __shared__ float sh_mid[32];\n"
    "  __shared__ float sh_red[32];\n"
    "  __shared__ float sh_part[512];\n"
    "\n"
    "\n"
    "  // ---- rms(A) once (the rescale numerator and na's denominator), rms(M) for ns ----\n"
    "  float sa = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sa += a[i] * a[i];\n"
    "  sa = loop_block_sum(sa, sh_red, tid, nt);\n"
    "  const float rms_a = sqrtf(sa / (float) h + eps);\n"
    "  const float inv_a = 1.0f / rms_a;\n"
    "  float sm2 = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sm2 += m[i] * m[i];\n"
    "  sm2 = loop_block_sum(sm2, sh_red, tid, nt);\n"
    "  const float inv_m = 1.0f / sqrtf(sm2 / (float) h + eps);\n"
    "\n"
    "  // ---- mid = entry_a . [ns ; na], both halves formed on the fly ----\n"
    "  const int row = tid >> 4;\n"
    "  const int sub = tid & 15;\n"
    "  if (row < rank) {\n"
    "    const float * wa = entry_a + (long long) row * (2 * h);\n"
    "    float acc = 0.0f;\n"
    "    for (long long i = sub; i < h; i += 16) {\n"
    "      const float ns = m[i] * norm_s[i] * inv_m;\n"
    "      acc += wa[i] * ns;\n"
    "    }\n"
    "    for (long long i = sub; i < h; i += 16) {\n"
    "      const float na = a[i] * norm_a[i] * inv_a;\n"
    "      acc += wa[h + i] * na;\n"
    "    }\n"
    "    sh_part[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (tid < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];\n"
    "    sh_mid[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  // ---- delta in registers, and rms(ns) for the s_hat rescale ----\n"
    "  float dreg[16];\n"
    "  int dn = 0;\n"
    "  float sd = 0.0f;\n"
    "  float sns = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) {\n"
    "    float acc = 0.0f;\n"
    "    const float * brow = entry_b + i * rank;\n"
    "    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];\n"
    "    dreg[dn++] = acc;\n"
    "    sd += acc * acc;\n"
    "    const float ns = m[i] * norm_s[i] * inv_m;\n"
    "    sns += ns * ns;\n"
    "  }\n"
    "  sd = loop_block_sum(sd, sh_red, tid, nt);\n"
    "  const float rms_d = sqrtf(sd / (float) h + eps);\n"
    "  sns = loop_block_sum(sns, sh_red, tid, nt);\n"
    "  const float rms_ns = sqrtf(sns / (float) h + eps);\n"
    "  const float s_scale = rms_a / rms_ns;\n"
    "  const float d_scale = rms_a / rms_d;\n"
    "\n"
    "  // ---- the entry combine: the base is the ANCHOR, not R ----\n"
    "  // R (the residual) holds the previous pass's leaving stream at entry time; the anchor\n"
    "  // is the separate snapshot in A. The entered stream overwrites R element by element,\n"
    "  // and every element reads only its own A slot, so the in-place write is safe.\n"
    "  for (long long i = tid, k = 0; i < h; i += nt, ++k) {\n"
    "    const float gs = tanhf(amp * (gs_b[i] + gs_p[i] + gs_r[i]));\n"
    "    const float gm = tanhf(amp * (gm_b[i] + gm_p[i] + gm_r[i]));\n"
    "    const float s_hat = (m[i] * norm_s[i] * inv_m) * s_scale;\n"
    "    const float d = dreg[k] * d_scale;\n"
    "    r[i] = a[i] + gs * (s_hat - a[i]) + gm * d;\n"
    "  }\n"
    "}\n"
    "\n"
    "// The prefill adapter (8.64): the same two kernels for EIGHT positions, one block a\n"
    "// position. forward_prefill runs eight positions through one weight read and its loop\n"
    "// adapter was never ported by 8.51: it still called the host loop_entry x8 and\n"
    "// loop_mixer x32, each hosted matvec an upload_at + gemm_at + download_at pair (two\n"
    "// cudaStreamSynchronize), 80 blocking round trips and ~1.8 ms of host arithmetic a\n"
    "// chunk (8.63). These launch beside the _l4 pair: same arithmetic, the eight positions'\n"
    "// buffers selected by blockIdx.x, nothing staged. The reduction order is the _l4 one,\n"
    "// so each position's answer is the _l4 answer, which zz_s7l pins against the host\n"
    "// twins to 1.2e-7.\n"
    "extern \"C\" __global__ __launch_bounds__(512) void loop_mixer_l8(\n"
    "    float * __restrict__ r0, float * __restrict__ r1,\n"
    "    float * __restrict__ r2, float * __restrict__ r3,\n"
    "    float * __restrict__ r4, float * __restrict__ r5,\n"
    "    float * __restrict__ r6, float * __restrict__ r7,\n"
    "    const float * __restrict__ m0, const float * __restrict__ m1,\n"
    "    const float * __restrict__ m2, const float * __restrict__ m3,\n"
    "    const float * __restrict__ m4, const float * __restrict__ m5,\n"
    "    const float * __restrict__ m6, const float * __restrict__ m7,\n"
    "    const float * __restrict__ norm,\n"
    "    const float * __restrict__ mix_a, const float * __restrict__ mix_b,\n"
    "    const float * __restrict__ gamma, const float * __restrict__ gamma_p,\n"
    "    const float * __restrict__ gamma_r,\n"
    "    const float * __restrict__ dkap, const float * __restrict__ dkap_p,\n"
    "    const float * __restrict__ dkap_r,\n"
    "    long long h, long long rank, float amp, float eps) {\n"
    "  const int lane = blockIdx.x;\n"
    "  float * r = (lane == 0) ? r0 : (lane == 1) ? r1 : (lane == 2) ? r2 :\n"
    "              (lane == 3) ? r3 : (lane == 4) ? r4 : (lane == 5) ? r5 :\n"
    "              (lane == 6) ? r6 : r7;\n"
    "  const float * m = (lane == 0) ? m0 : (lane == 1) ? m1 : (lane == 2) ? m2 :\n"
    "                    (lane == 3) ? m3 : (lane == 4) ? m4 : (lane == 5) ? m5 :\n"
    "                    (lane == 6) ? m6 : m7;\n"
    "  const int tid = threadIdx.x;\n"
    "  const int nt = (int) blockDim.x;\n"
    "  __shared__ float sh_mid[32];\n"
    "  __shared__ float sh_red[32];\n"
    "  __shared__ float sh_part[512];\n"
    "\n"
    "  float sm = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sm += m[i] * m[i];\n"
    "  sm = loop_block_sum(sm, sh_red, tid, nt);\n"
    "  const float inv_m = 1.0f / sqrtf(sm / (float) h + eps);\n"
    "  float sr = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sr += r[i] * r[i];\n"
    "  sr = loop_block_sum(sr, sh_red, tid, nt);\n"
    "  const float rms_r = sqrtf(sr / (float) h + eps);\n"
    "\n"
    "  const int row = tid >> 4;\n"
    "  const int sub = tid & 15;\n"
    "  if (row < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (long long i = sub; i < h; i += 16) acc += mix_a[row * h + i] * (m[i] * norm[i] * inv_m);\n"
    "    sh_part[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (tid < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];\n"
    "    sh_mid[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  float dreg[16];\n"
    "  int dn = 0;\n"
    "  float sd = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) {\n"
    "    float acc = 0.0f;\n"
    "    const float * brow = mix_b + i * rank;\n"
    "    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];\n"
    "    dreg[dn++] = acc;\n"
    "    sd += acc * acc;\n"
    "  }\n"
    "  sd = loop_block_sum(sd, sh_red, tid, nt);\n"
    "  const float rms_d = sqrtf(sd / (float) h + eps);\n"
    "  const float scale = rms_r / rms_d;\n"
    "\n"
    "  for (long long i = tid, k = 0; i < h; i += nt, ++k) {\n"
    "    const float g = tanhf(amp * (gamma[i] + gamma_p[i] + gamma_r[i]));\n"
    "    const float dk = tanhf(amp * (dkap[i] + dkap_p[i] + dkap_r[i]));\n"
    "    const float d = dreg[k] * scale;\n"
    "    r[i] = r[i] + dk * r[i] + g * d;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(512) void loop_entry_l8(\n"
    "    float * __restrict__ r0, float * __restrict__ r1,\n"
    "    float * __restrict__ r2, float * __restrict__ r3,\n"
    "    float * __restrict__ r4, float * __restrict__ r5,\n"
    "    float * __restrict__ r6, float * __restrict__ r7,\n"
    "    const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "    const float * __restrict__ a2, const float * __restrict__ a3,\n"
    "    const float * __restrict__ a4, const float * __restrict__ a5,\n"
    "    const float * __restrict__ a6, const float * __restrict__ a7,\n"
    "    const float * __restrict__ m0, const float * __restrict__ m1,\n"
    "    const float * __restrict__ m2, const float * __restrict__ m3,\n"
    "    const float * __restrict__ m4, const float * __restrict__ m5,\n"
    "    const float * __restrict__ m6, const float * __restrict__ m7,\n"
    "    const float * __restrict__ norm_s, const float * __restrict__ norm_a,\n"
    "    const float * __restrict__ entry_a, const float * __restrict__ entry_b,\n"
    "    const float * __restrict__ gs_b, const float * __restrict__ gs_p,\n"
    "    const float * __restrict__ gs_r,\n"
    "    const float * __restrict__ gm_b, const float * __restrict__ gm_p,\n"
    "    const float * __restrict__ gm_r,\n"
    "    long long h, long long rank, float amp, float eps) {\n"
    "  const int lane = blockIdx.x;\n"
    "  float * r = (lane == 0) ? r0 : (lane == 1) ? r1 : (lane == 2) ? r2 :\n"
    "              (lane == 3) ? r3 : (lane == 4) ? r4 : (lane == 5) ? r5 :\n"
    "              (lane == 6) ? r6 : r7;\n"
    "  const float * a = (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 :\n"
    "                    (lane == 3) ? a3 : (lane == 4) ? a4 : (lane == 5) ? a5 :\n"
    "                    (lane == 6) ? a6 : a7;\n"
    "  const float * m = (lane == 0) ? m0 : (lane == 1) ? m1 : (lane == 2) ? m2 :\n"
    "                    (lane == 3) ? m3 : (lane == 4) ? m4 : (lane == 5) ? m5 :\n"
    "                    (lane == 6) ? m6 : m7;\n"
    "  const int tid = threadIdx.x;\n"
    "  const int nt = (int) blockDim.x;\n"
    "  __shared__ float sh_mid[32];\n"
    "  __shared__ float sh_red[32];\n"
    "  __shared__ float sh_part[512];\n"
    "\n"
    "  float sa = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sa += a[i] * a[i];\n"
    "  sa = loop_block_sum(sa, sh_red, tid, nt);\n"
    "  const float rms_a = sqrtf(sa / (float) h + eps);\n"
    "  const float inv_a = 1.0f / rms_a;\n"
    "  float sm2 = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sm2 += m[i] * m[i];\n"
    "  sm2 = loop_block_sum(sm2, sh_red, tid, nt);\n"
    "  const float inv_m = 1.0f / sqrtf(sm2 / (float) h + eps);\n"
    "\n"
    "  const int row = tid >> 4;\n"
    "  const int sub = tid & 15;\n"
    "  if (row < rank) {\n"
    "    const float * wa = entry_a + (long long) row * (2 * h);\n"
    "    float acc = 0.0f;\n"
    "    for (long long i = sub; i < h; i += 16) {\n"
    "      const float ns = m[i] * norm_s[i] * inv_m;\n"
    "      acc += wa[i] * ns;\n"
    "    }\n"
    "    for (long long i = sub; i < h; i += 16) {\n"
    "      const float na = a[i] * norm_a[i] * inv_a;\n"
    "      acc += wa[h + i] * na;\n"
    "    }\n"
    "    sh_part[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (tid < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];\n"
    "    sh_mid[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  float dreg[16];\n"
    "  int dn = 0;\n"
    "  float sd = 0.0f;\n"
    "  float sns = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) {\n"
    "    float acc = 0.0f;\n"
    "    const float * brow = entry_b + i * rank;\n"
    "    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];\n"
    "    dreg[dn++] = acc;\n"
    "    sd += acc * acc;\n"
    "    const float ns = m[i] * norm_s[i] * inv_m;\n"
    "    sns += ns * ns;\n"
    "  }\n"
    "  sd = loop_block_sum(sd, sh_red, tid, nt);\n"
    "  const float rms_d = sqrtf(sd / (float) h + eps);\n"
    "  sns = loop_block_sum(sns, sh_red, tid, nt);\n"
    "  const float rms_ns = sqrtf(sns / (float) h + eps);\n"
    "  const float s_scale = rms_a / rms_ns;\n"
    "  const float d_scale = rms_a / rms_d;\n"
    "\n"
    "  for (long long i = tid, k = 0; i < h; i += nt, ++k) {\n"
    "    const float gs = tanhf(amp * (gs_b[i] + gs_p[i] + gs_r[i]));\n"
    "    const float gm = tanhf(amp * (gm_b[i] + gm_p[i] + gm_r[i]));\n"
    "    const float s_hat = (m[i] * norm_s[i] * inv_m) * s_scale;\n"
    "    const float d = dreg[k] * d_scale;\n"
    "    r[i] = a[i] + gs * (s_hat - a[i]) + gm * d;\n"
    "  }\n"
    "}\n"
    ;

// Compiles and loads the kernel once. Returns 0 or a negative code; a failed attempt is remembered
// so a broken toolkit does not retry on every matvec.
static const char * BI_WGEMM_SRC =
    "#define WG_POS 8            // batch positions through one weight read\n"
    "#define WG_CHUNK 256        // staged dims a chunk (16 k-tiles)\n"
    "#define WG_RPB 64           // rows a block\n"
    "\n"
    "// w_gemm.cu: the tensor-core weight GEMM for NVFP4 weights.\n"
    "//\n"
    "// One block owns 64 weight rows (1024 threads, 32 warps) and walks the full K\n"
    "// in 256-dim chunks; warps are eight mma N-tiles (8 weight rows) x four\n"
    "// K-parities (a warp takes every fourth 16-dim group of a chunk), merged\n"
    "// through shared at the end. The activation side is M = 16 (eight positions,\n"
    "// eight pad rows) staged once a chunk as f16 split into a high and a low\n"
    "// residual, so the A dot is exact to ~22 mantissa bits; the weight side needs\n"
    "// no split: an e2m1 code times an e4m3 scale is exact in f16, and sm_120 has\n"
    "// no cvt from e2m1 (ptxas refuses it), so the code byte goes through a\n"
    "// 256-entry byte -> f16x2 table in shared built once a block, the e4m3 scale\n"
    "// through a 256-entry f16 table the same way. Each chunk's four B fragments\n"
    "// are assembled before the mma loop so the table lookups of all four are in\n"
    "// flight behind the loads.\n"
    "//\n"
    "// Every shared stride is padded so the eight rows a warp reads in one mma\n"
    "// land in eight different banks: code rows 144 B apart, scales 17 halves, x\n"
    "// 258 halves. Staging is double-buffered with the next chunk's global loads\n"
    "// held in registers through the current chunk's compute. Static shared only.\n"
    "//\n"
    "// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, raw PTX, NVRTC, no\n"
    "// include path.\n"
    "\n"
    "__device__ __forceinline__ unsigned short w_f16(float v) {\n"
    "  unsigned short h;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(v));\n"
    "  return h;\n"
    "}\n"
    "\n"
    "#define WG_CODEROW 144          // 128 B of codes + 16 B pad (uint4 aligned, banks spread)\n"
    "#define WG_SCAROW 17            // 16 scales + 1 pad (u16)\n"
    "#define WG_XROW 258             // 256 dims + 2 pad (u16)\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(1024) void gemm_nvfp4_m(\n"
    "    const u8 * __restrict__ codes,\n"
    "    const u8 * __restrict__ scales,\n"
    "    const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "    const float * __restrict__ x4, const float * __restrict__ x5,\n"
    "    const float * __restrict__ x6, const float * __restrict__ x7,\n"
    "    float * __restrict__ y0, float * __restrict__ y1,\n"
    "    float * __restrict__ y2, float * __restrict__ y3,\n"
    "    float * __restrict__ y4, float * __restrict__ y5,\n"
    "    float * __restrict__ y6, float * __restrict__ y7,\n"
    "    int rows, int cols, float ts) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int g4 = lane >> 2;      // mma fragment M row / B column\n"
    "  const int t4 = lane & 3;       // mma fragment K pair\n"
    "  const int nt = warp & 7;       // this warp's weight-row tile (0..7)\n"
    "  const int kh = warp >> 3;      // this warp's K parity (0..3)\n"
    "\n"
    "  const int first = blockIdx.x * WG_RPB;\n"
    "  const int groups = cols >> 4;\n"
    "  const int nchunk = (groups + 15) >> 4;      // chunks over the full K\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "\n"
    "  __shared__ u8 scode[2][WG_RPB * WG_CODEROW];\n"
    "  __shared__ u16 sscale[2][WG_RPB * WG_SCAROW];\n"
    "  __shared__ u16 sxh[2][WG_POS * WG_XROW];\n"
    "  __shared__ u16 sxl[2][WG_POS * WG_XROW];\n"
    "  __shared__ u32 lut16[256];\n"
    "  __shared__ u16 slut[256];\n"
    "  __shared__ float red[4][8][8][8];           // kh, nt, pos, row-in-tile\n"
    "\n"
    "  if (tid < 256) {\n"
    "    const int b = tid;\n"
    "    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);\n"
    "    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);\n"
    "    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);\n"
    "    slut[b] = w_f16(ue4m3((u8) b));\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  // staging map (fixed per thread): codes for rows 0..63 (threads 0..511),\n"
    "  // one scale each (1024 = 64 x 16), two x floats each (1024 x 2 = 2048)\n"
    "  const int s_r = tid >> 3;                  // 0..127; guarded to WG_RPB\n"
    "  const int s_q = tid & 7;                   // uint4 within the chunk's 128 B\n"
    "  const int s_s = tid;                       // one scale each (64 x 16 = 1024)\n"
    "  const int s_sr = s_s >> 4;                 // 0..63 row\n"
    "  const int s_sg = s_s & 15;                 // 0..15 group within chunk\n"
    "  const int s_x = tid << 1;                  // 2 consecutive x elements\n"
    "  const int s_xp = s_x >> 8;                 // 0..7 position\n"
    "  const int s_xd = s_x & 255;                // 0..254 dim within chunk\n"
    "  const float * xsrc = (s_xp == 0) ? x0 : (s_xp == 1) ? x1 : (s_xp == 2) ? x2 : (s_xp == 3) ? x3\n"
    "                    : (s_xp == 4) ? x4 : (s_xp == 5) ? x5 : (s_xp == 6) ? x6 : x7;\n"
    "\n"
    "  uint4 rc; u32 rs; float rx[2];\n"
    "  #define WG_STAGE(c) do { \\\n"
    "    const long long db = (long long) (c) * WG_CHUNK; \\\n"
    "    const long long cb = db >> 1; \\\n"
    "    const bool rl = (s_r < WG_RPB) && (first + s_r) < rows; \\\n"
    "    const bool cl = rl && (cb + (long long) (s_q << 4) + 15) < halfcols; \\\n"
    "    if (cl) { \\\n"
    "      rc = *(const uint4 *) (codes + (long long) (first + s_r) * halfcols + cb + (s_q << 4)); \\\n"
    "    } else { rc.x = 0u; rc.y = 0u; rc.z = 0u; rc.w = 0u; } \\\n"
    "    rs = 0u; \\\n"
    "    if ((first + s_sr) < rows) { \\\n"
    "      const long long gb = db >> 4; \\\n"
    "      const u8 * sp = scales + (long long) (first + s_sr) * groups + gb + s_sg; \\\n"
    "      rs = ((gb + s_sg) < groups) ? (u32) sp[0] : 0u; \\\n"
    "    } \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (int i = 0; i < 2; ++i) { \\\n"
    "      const int d = (int) db + s_xd + i; \\\n"
    "      rx[i] = (d < cols) ? __ldg(xsrc + d) : 0.0f; \\\n"
    "    } \\\n"
    "  } while (0)\n"
    "\n"
    "  #define WG_STORE(b) do { \\\n"
    "    if (s_r < WG_RPB) *(uint4 *) (scode[b] + s_r * WG_CODEROW + (s_q << 4)) = rc; \\\n"
    "    sscale[b][s_sr * WG_SCAROW + s_sg] = slut[rs & 0xffu]; \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (int i = 0; i < 2; ++i) { \\\n"
    "      const unsigned short h = w_f16(rx[i]); \\\n"
    "      float f; \\\n"
    "      asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h)); \\\n"
    "      sxl[b][s_xp * WG_XROW + s_xd + i] = w_f16(rx[i] - f); \\\n"
    "      sxh[b][s_xp * WG_XROW + s_xd + i] = h; \\\n"
    "    } \\\n"
    "  } while (0)\n"
    "\n"
    "  WG_STAGE(0);\n"
    "  WG_STORE(0);\n"
    "  __syncthreads();\n"
    "\n"
    "  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "  // d0/d1: D[pos g4][rows 2t4, 2t4+1]; d2/d3: the pad M rows, discarded\n"
    "\n"
    "  for (int c = 0; c < nchunk; ++c) {\n"
    "    const int buf = c & 1;\n"
    "    if (c + 1 < nchunk) {\n"
    "      WG_STAGE(c + 1);\n"
    "    }\n"
    "    const int gbase = c << 4;                 // first group of this chunk (global)\n"
    "    // B fragments for the warp's four groups of this chunk, assembled first\n"
    "    // so the code-byte load, the table lookup and the scale multiply of all\n"
    "    // four are in flight before the first mma consumes them.\n"
    "    const int r = (nt << 3) + g4;\n"
    "    u32 bb0[4]; u32 bb1[4]; u32 blive = 0u;\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "      const int kt = kh + 4 * j;\n"
    "      if (gbase + kt < groups) {\n"
    "        const int boff = r * WG_CODEROW + (kt << 3);\n"
    "        const u32 c0 = lut16[scode[buf][boff + t4]];\n"
    "        const u32 c1 = lut16[scode[buf][boff + 4 + t4]];\n"
    "        const u16 sc = sscale[buf][r * WG_SCAROW + kt];\n"
    "        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);\n"
    "        asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(bb0[j]) : \"r\"(c0), \"r\"(sc2));\n"
    "        asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(bb1[j]) : \"r\"(c1), \"r\"(sc2));\n"
    "        blive |= (1u << j);\n"
    "      }\n"
    "    }\n"
    "    const u32 * xhp = (const u32 *) (sxh[buf] + g4 * WG_XROW);\n"
    "    const u32 * xlp = (const u32 *) (sxl[buf] + g4 * WG_XROW);\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "      if (!(blive & (1u << j))) break;\n"
    "      const int kt = kh + 4 * j;\n"
    "      // A: position g4 (rows g4+8 are pad), dims 2t4..2t4+1 and 8+2t4..8+2t4+9\n"
    "      const int w2 = (kt << 3) + t4;\n"
    "      const u32 a0h = xhp[w2];\n"
    "      const u32 a2h = xhp[w2 + 4];\n"
    "      const u32 a0l = xlp[w2];\n"
    "      const u32 a2l = xlp[w2 + 4];\n"
    "      const u32 z = 0u;\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0h), \"r\"(z), \"r\"(a2h), \"r\"(z), \"r\"(bb0[j]), \"r\"(bb1[j]));\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0l), \"r\"(z), \"r\"(a2l), \"r\"(z), \"r\"(bb0[j]), \"r\"(bb1[j]));\n"
    "    }\n"
    "    __syncthreads();\n"
    "    if (c + 1 < nchunk) {\n"
    "      WG_STORE((c + 1) & 1);\n"
    "      __syncthreads();\n"
    "    }\n"
    "  }\n"
    "\n"
    "  red[kh][nt][g4][t4 * 2] = d0;\n"
    "  red[kh][nt][g4][t4 * 2 + 1] = d1;\n"
    "  __syncthreads();\n"
    "  if (tid < 512) {\n"
    "    const int o_nt = tid >> 6;\n"
    "    const int o_pos = (tid >> 3) & 7;\n"
    "    const int o_row = tid & 7;\n"
    "    const int row = first + o_nt * 8 + o_row;\n"
    "    if (row < rows) {\n"
    "      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]\n"
    "                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;\n"
    "      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3\n"
    "                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;\n"
    "      yp[row] = v;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// The four-lane decode variant: the same tiles as gemm_nvfp4_m with four live M rows (the\n"
    "// four lanes) and twelve dead ones, which cost nothing in a memory-bound kernel. The\n"
    "// staging map is untouched -- x slots four to seven re-read lane xp4, so the dead rows\n"
    "// carry real data that the store, masked to four positions, never writes out.\n"
    "extern \"C\" __global__ __launch_bounds__(1024) void gemm_nvfp4_k4(\n"
    "    const u8 * __restrict__ codes,\n"
    "    const u8 * __restrict__ scales,\n"
    "    const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "    const float * __restrict__ x4, const float * __restrict__ x5,\n"
    "    const float * __restrict__ x6, const float * __restrict__ x7,\n"
    "    float * __restrict__ y0, float * __restrict__ y1,\n"
    "    float * __restrict__ y2, float * __restrict__ y3,\n"
    "    float * __restrict__ y4, float * __restrict__ y5,\n"
    "    float * __restrict__ y6, float * __restrict__ y7,\n"
    "    int rows, int cols, float ts) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int g4 = lane >> 2;      // mma fragment M row / B column\n"
    "  const int t4 = lane & 3;       // mma fragment K pair\n"
    "  const int nt = warp & 7;       // this warp's weight-row tile (0..7)\n"
    "  const int kh = warp >> 3;      // this warp's K parity (0..3)\n"
    "\n"
    "  const int first = blockIdx.x * WG_RPB;\n"
    "  const int groups = cols >> 4;\n"
    "  const int nchunk = (groups + 15) >> 4;      // chunks over the full K\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "\n"
    "  __shared__ u8 scode[2][WG_RPB * WG_CODEROW];\n"
    "  __shared__ u16 sscale[2][WG_RPB * WG_SCAROW];\n"
    "  __shared__ u16 sxh[2][WG_POS * WG_XROW];\n"
    "  __shared__ u16 sxl[2][WG_POS * WG_XROW];\n"
    "  __shared__ u32 lut16[256];\n"
    "  __shared__ u16 slut[256];\n"
    "  __shared__ float red[4][8][8][8];           // kh, nt, pos, row-in-tile\n"
    "\n"
    "  if (tid < 256) {\n"
    "    const int b = tid;\n"
    "    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);\n"
    "    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);\n"
    "    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);\n"
    "    slut[b] = w_f16(ue4m3((u8) b));\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  // staging map (fixed per thread): codes for rows 0..63 (threads 0..511),\n"
    "  // one scale each (1024 = 64 x 16), two x floats each (1024 x 2 = 2048)\n"
    "  const int s_r = tid >> 3;                  // 0..127; guarded to WG_RPB\n"
    "  const int s_q = tid & 7;                   // uint4 within the chunk's 128 B\n"
    "  const int s_s = tid;                       // one scale each (64 x 16 = 1024)\n"
    "  const int s_sr = s_s >> 4;                 // 0..63 row\n"
    "  const int s_sg = s_s & 15;                 // 0..15 group within chunk\n"
    "  const int s_x = tid << 1;                  // 2 consecutive x elements\n"
    "  const int s_xp = s_x >> 8;                 // 0..7 position\n"
    "  const int s_xd = s_x & 255;                // 0..254 dim within chunk\n"
    "  const int xp4 = s_xp & 3;             // four lanes live; slots four to seven re-read lane xp4\n"
    "  const float * xsrc = (xp4 == 0) ? x0 : (xp4 == 1) ? x1 : (xp4 == 2) ? x2 : x3;\n"
    "\n"
    "  uint4 rc; u32 rs; float rx[2];\n"
    "  #define WG_STAGE(c) do { \\\n"
    "    const long long db = (long long) (c) * WG_CHUNK; \\\n"
    "    const long long cb = db >> 1; \\\n"
    "    const bool rl = (s_r < WG_RPB) && (first + s_r) < rows; \\\n"
    "    const bool cl = rl && (cb + (long long) (s_q << 4) + 15) < halfcols; \\\n"
    "    if (cl) { \\\n"
    "      rc = *(const uint4 *) (codes + (long long) (first + s_r) * halfcols + cb + (s_q << 4)); \\\n"
    "    } else { rc.x = 0u; rc.y = 0u; rc.z = 0u; rc.w = 0u; } \\\n"
    "    rs = 0u; \\\n"
    "    if ((first + s_sr) < rows) { \\\n"
    "      const long long gb = db >> 4; \\\n"
    "      const u8 * sp = scales + (long long) (first + s_sr) * groups + gb + s_sg; \\\n"
    "      rs = ((gb + s_sg) < groups) ? (u32) sp[0] : 0u; \\\n"
    "    } \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (int i = 0; i < 2; ++i) { \\\n"
    "      const int d = (int) db + s_xd + i; \\\n"
    "      rx[i] = (d < cols) ? __ldg(xsrc + d) : 0.0f; \\\n"
    "    } \\\n"
    "  } while (0)\n"
    "\n"
    "  #define WG_STORE(b) do { \\\n"
    "    if (s_r < WG_RPB) *(uint4 *) (scode[b] + s_r * WG_CODEROW + (s_q << 4)) = rc; \\\n"
    "    sscale[b][s_sr * WG_SCAROW + s_sg] = slut[rs & 0xffu]; \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (int i = 0; i < 2; ++i) { \\\n"
    "      const unsigned short h = w_f16(rx[i]); \\\n"
    "      float f; \\\n"
    "      asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h)); \\\n"
    "      sxl[b][s_xp * WG_XROW + s_xd + i] = w_f16(rx[i] - f); \\\n"
    "      sxh[b][s_xp * WG_XROW + s_xd + i] = h; \\\n"
    "    } \\\n"
    "  } while (0)\n"
    "\n"
    "  WG_STAGE(0);\n"
    "  WG_STORE(0);\n"
    "  __syncthreads();\n"
    "\n"
    "  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "  // d0/d1: D[pos g4][rows 2t4, 2t4+1]; d2/d3: the pad M rows, discarded\n"
    "\n"
    "  for (int c = 0; c < nchunk; ++c) {\n"
    "    const int buf = c & 1;\n"
    "    if (c + 1 < nchunk) {\n"
    "      WG_STAGE(c + 1);\n"
    "    }\n"
    "    const int gbase = c << 4;                 // first group of this chunk (global)\n"
    "    // B fragments for the warp's four groups of this chunk, assembled first\n"
    "    // so the code-byte load, the table lookup and the scale multiply of all\n"
    "    // four are in flight before the first mma consumes them.\n"
    "    const int r = (nt << 3) + g4;\n"
    "    u32 bb0[4]; u32 bb1[4]; u32 blive = 0u;\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "      const int kt = kh + 4 * j;\n"
    "      if (gbase + kt < groups) {\n"
    "        const int boff = r * WG_CODEROW + (kt << 3);\n"
    "        const u32 c0 = lut16[scode[buf][boff + t4]];\n"
    "        const u32 c1 = lut16[scode[buf][boff + 4 + t4]];\n"
    "        const u16 sc = sscale[buf][r * WG_SCAROW + kt];\n"
    "        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);\n"
    "        asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(bb0[j]) : \"r\"(c0), \"r\"(sc2));\n"
    "        asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(bb1[j]) : \"r\"(c1), \"r\"(sc2));\n"
    "        blive |= (1u << j);\n"
    "      }\n"
    "    }\n"
    "    const u32 * xhp = (const u32 *) (sxh[buf] + g4 * WG_XROW);\n"
    "    const u32 * xlp = (const u32 *) (sxl[buf] + g4 * WG_XROW);\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "      if (!(blive & (1u << j))) break;\n"
    "      const int kt = kh + 4 * j;\n"
    "      // A: position g4 (rows g4+8 are pad), dims 2t4..2t4+1 and 8+2t4..8+2t4+9\n"
    "      const int w2 = (kt << 3) + t4;\n"
    "      const u32 a0h = xhp[w2];\n"
    "      const u32 a2h = xhp[w2 + 4];\n"
    "      const u32 a0l = xlp[w2];\n"
    "      const u32 a2l = xlp[w2 + 4];\n"
    "      const u32 z = 0u;\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0h), \"r\"(z), \"r\"(a2h), \"r\"(z), \"r\"(bb0[j]), \"r\"(bb1[j]));\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0l), \"r\"(z), \"r\"(a2l), \"r\"(z), \"r\"(bb0[j]), \"r\"(bb1[j]));\n"
    "    }\n"
    "    __syncthreads();\n"
    "    if (c + 1 < nchunk) {\n"
    "      WG_STORE((c + 1) & 1);\n"
    "      __syncthreads();\n"
    "    }\n"
    "  }\n"
    "\n"
    "  red[kh][nt][g4][t4 * 2] = d0;\n"
    "  red[kh][nt][g4][t4 * 2 + 1] = d1;\n"
    "  __syncthreads();\n"
    "  if (tid < 256) {\n"
    "    const int o_nt = tid >> 5;\n"
    "    const int o_pos = (tid >> 3) & 3;\n"
    "    const int o_row = tid & 7;\n"
    "    const int row = first + o_nt * 8 + o_row;\n"
    "    if (row < rows) {\n"
    "      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]\n"
    "                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;\n"
    "      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : y3;\n"
    "      yp[row] = v;\n"
    "    }\n"
    "  }\n"
    "}\n"

;

static const char * BI_TMA_SRC =
    "// The tensor-tile TMA staging of the weight GEMM (PERFORMANCE.md 8.31): the same tiles,\n"
    "// tables, fragments and mma order as gemm_nvfp4_m, with the staging on the bulk engine -- one\n"
    "// cp.async.bulk.tensor.2d a chunk for the codes tile (tensormap over the [rows, halfcols] UINT8\n"
    "// tensor, box {128,64}, SWIZZLE_128B), 16 one-dimensional 512 B copies for the pre-split\n"
    "// activations, scales per-thread in registers two chunks ahead (8.45), one consumer-gated copy a chunk.\n"
    "#define WT_SCAROW 17            // raw u8 scale row, as WG_SCAROW\n"
    "#define WT_XROW 272             // 8.44: interleaved row, 1088 B, 16-aligned\n"
    "// The activation pre-split of the TMA-staged GEMM (8.31, interleaved 8.44): the f32 -> f16\n"
    "// hi/lo halves of all eight positions, once per GEMM call, chunk-major\n"
    "// [chunk][pos][272 u32]: per (kt, t4) quad the four u32 words\n"
    "// [hi{2t4,2t4+1} | hi{2t4+8,2t4+9} | lo{2t4,2t4+1} | lo{2t4+8,2t4+9}], so one 1088 B row\n"
    "// feeds one uint4 shared load in the dot loop and one 8704 B bulk copy stages a chunk.\n"
    "// Zeros past the live columns keep tail-chunk copies garbage-free.\n"
    "extern \"C\" __global__ void x_split8i(const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "                                    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "                                    const float * __restrict__ x4, const float * __restrict__ x5,\n"
    "                                    const float * __restrict__ x6, const float * __restrict__ x7,\n"
    "                                    u32 * __restrict__ xw, int cols) {\n"
    "  const int c = blockIdx.x;\n"
    "  const int d = (c << 8) + threadIdx.x;\n"
    "  const bool live = d < cols;\n"
    "  const float * xp[8] = {x0, x1, x2, x3, x4, x5, x6, x7};\n"
    "  const int kt = threadIdx.x >> 4;\n"
    "  const int dw = threadIdx.x & 15;\n"
    "  const int t4 = (dw & 7) >> 1;\n"
    "  const int slot = (dw >> 3) & 1;\n"
    "  const int half = dw & 1;\n"
    "  for (int p = 0; p < 8; ++p) {\n"
    "    const float v = live ? __ldg(xp[p] + d) : 0.0f;\n"
    "    const unsigned short h = w_f16(v);\n"
    "    float f;\n"
    "    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h));\n"
    "    const unsigned short l = w_f16(v - f);\n"
    "    const long long base32 = (((long long) c << 3) + p) * 272 + (kt << 4) + (t4 << 2) + slot;\n"
    "    unsigned short * dh = (unsigned short *) (xw + base32);\n"
    "    dh[half] = h;\n"
    "    unsigned short * dl = (unsigned short *) (xw + base32 + 2);\n"
    "    dl[half] = l;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(1024) void gemm_nvfp4_tma(\n"
    "    const unsigned long long * __restrict__ tm_codes,\n"
    "    const u32 * __restrict__ xw,\n"
    "    const u8 * __restrict__ scales,\n"
    "    float * __restrict__ y0, float * __restrict__ y1,\n"
    "    float * __restrict__ y2, float * __restrict__ y3,\n"
    "    float * __restrict__ y4, float * __restrict__ y5,\n"
    "    float * __restrict__ y6, float * __restrict__ y7,\n"
    "    int rows, int cols, float ts, int live) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int g4 = lane >> 2;\n"
    "  const int t4 = lane & 3;\n"
    "  const int nt = warp & 7;\n"
    "  const int kh = warp >> 3;\n"
    "\n"
    "  const int first = blockIdx.x * WG_RPB;\n"
    "  const int groups = cols >> 4;\n"
    "  const int nchunk = (groups + 15) >> 4;\n"
    "\n"
    "  __shared__ __align__(1024) u8 scode[2][WG_RPB * 128];\n"
    "  __shared__ __align__(16) u32 sxhl[2][8 * 272];\n"
    "  __shared__ u32 lut16[256];\n"
    "  __shared__ u16 slut[256];\n"
    "  __shared__ float red[4][8][8][8];\n"
    "  __shared__ __align__(8) unsigned long long mbar[2];\n"
    "  __shared__ __align__(8) unsigned long long cbar[2];\n"
    "\n"
    "  if (tid < 256) {\n"
    "    const int b = tid;\n"
    "    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);\n"
    "    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);\n"
    "    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);\n"
    "    slut[b] = w_f16(ue4m3((u8) b));\n"
    "  }\n"
    "  unsigned long long sc_s, sxh_s, m_s, cb_s;\n"
    "  asm volatile(\"cvta.to.shared.u64 %0, %1;\" : \"=l\"(sc_s) : \"l\"((unsigned long long) &scode[0][0]));\n"
    "  asm volatile(\"cvta.to.shared.u64 %0, %1;\" : \"=l\"(sxh_s) : \"l\"((unsigned long long) &sxhl[0][0]));\n"
    "  asm volatile(\"cvta.to.shared.u64 %0, %1;\" : \"=l\"(m_s) : \"l\"((unsigned long long) &mbar[0]));\n"
    "  asm volatile(\"cvta.to.shared.u64 %0, %1;\" : \"=l\"(cb_s) : \"l\"((unsigned long long) &cbar[0]));\n"
    "\n"
    "  // per-thread register scales (8.45): this thread reads its own four\n"
    "  // scale bytes a chunk at (r, kt), kt = kh + 4j, prefetched two chunks\n"
    "  // ahead -- no shared scale staging, so no block-wide ordering at all.\n"
    "  const int s_r = (nt << 3) + g4;\n"
    "  u8 scur[4];\n"
    "  u8 snxt[4];\n"
    "  #define WT_SLOAD4(c, dst) do { \\\n"
    "    const int gb = (c) << 4; \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (int jj = 0; jj < 4; ++jj) { \\\n"
    "      const int kt = kh + 4 * jj; \\\n"
    "      dst[jj] = 0u; \\\n"
    "      if ((first + s_r) < rows && gb + kt < groups) \\\n"
    "        dst[jj] = scales[(long long)(first + s_r) * groups + gb + kt]; \\\n"
    "    } \\\n"
    "  } while (0)\n"
    "\n"
    "  // tid 0 opens the fill phase (constant tx: codes tile 8192 + x 8704 interleaved)\n"
    "  #define WT_EXPECT(c) do { \\\n"
    "    const int cc = (c); \\\n"
    "    if (cc < nchunk && tid == 0) \\\n"
    "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\" \\\n"
    "                   :: \"l\"(m_s + ((cc & 1) << 3)), \"r\"(8192 + 8704)); \\\n"
    "  } while (0)\n"
    "\n"
    "  // tid 0: one tensor-tile copy of the whole codes chunk plus one 8704 B copy\n"
    "  // of the interleaved activation chunk\n"
    "  #define WT_COPIES(c) do { \\\n"
    "    const int cc = (c); \\\n"
    "    if (cc < nchunk && tid == 0) { \\\n"
    "      const int bf = cc & 1; \\\n"
    "      const unsigned long long md = m_s + (bf << 3); \\\n"
    "      asm volatile(\"cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes\" \\\n"
    "                   \" [%0], [%1, {%3, %2}], [%4];\" \\\n"
    "                   :: \"l\"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \\\n"
    "                      \"l\"((unsigned long long) tm_codes), \"r\"(first), \\\n"
    "                      \"r\"(cc << 7), \"l\"(md) : \"memory\"); \\\n"
    "      asm volatile(\"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\" \\\n"
    "                   :: \"l\"(sxh_s + (bf ? 8704ULL : 0ULL)), \\\n"
    "                      \"l\"((unsigned long long) (xw + (long long) cc * 2176)), \\\n"
    "                      \"r\"(8704), \"l\"(md) : \"memory\"); \\\n"
    "    } \\\n"
    "  } while (0)\n"
    "  #define WT_WAIT(buf, ph) asm volatile( \\\n"
    "    \"{\\n\\t.reg .pred P;\\n\" \\\n"
    "    \"WTW:\\n\\t\" \\\n"
    "    \"mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\\n\\t\" \\\n"
    "    \"@!P bra WTW;\\n\\t\" \\\n"
    "    \"}\\n\" :: \"l\"(m_s + ((buf) << 3)), \"r\"(ph))\n"
    "  // tid-0-only consumer gate (8.45): chunk (c+1)'s copy overwrites the\n"
    "  // buffer last consumed at chunk (c-1); tid 0 waits every thread's\n"
    "  // arrival of that use before issuing it. No other thread waits on\n"
    "  // anything but the data barriers.\n"
    "  #define WT_CWAIT(buf, ph) asm volatile( \\\n"
    "    \"{\\n\\t.reg .pred P;\\n\" \\\n"
    "    \"WCW:\\n\\t\" \\\n"
    "    \"mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\\n\\t\" \\\n"
    "    \"@!P bra WCW;\\n\\t\" \\\n"
    "    \"}\\n\" :: \"l\"(cb_s + ((buf) << 3)), \"r\"(ph))\n"
    "\n"
    "  if (tid == 0) {\n"
    "    asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\" :: \"l\"(m_s));\n"
    "    asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\" :: \"l\"(m_s + 8));\n"
    "    asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1024;\" :: \"l\"(cb_s));\n"
    "    asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1024;\" :: \"l\"(cb_s + 8));\n"
    "    WT_EXPECT(0);\n"
    "  }\n"
    "  __syncthreads();\n"
    "  WT_COPIES(0);\n"
    "  WT_SLOAD4(0, scur);\n"
    "  WT_SLOAD4(1, snxt);\n"
    "\n"
    "  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "\n"
    "  for (int c = 0; c < nchunk; ++c) {\n"
    "    const int buf = c & 1;\n"
    "    WT_WAIT(buf, (c >> 1) & 1);\n"
    "    WT_EXPECT(c + 1);\n"
    "    if (tid == 0 && c >= 1) {\n"
    "      WT_CWAIT(((c + 1) & 1), (((c - 1) >> 1) & 1));\n"
    "    }\n"
    "    WT_COPIES(c + 1);\n"
    "\n"
    "    const int gbase = c << 4;\n"
    "    const int r = (nt << 3) + g4;\n"
    "    const int rbase = r * 128;\n"
    "    u32 bb0[4]; u32 bb1[4]; u32 blive = 0u;\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "      const int kt = kh + 4 * j;\n"
    "      if (gbase + kt < groups) {\n"
    "        const int sw = (((kt >> 1) ^ g4) << 4) + rbase;\n"
    "        const u16 pr = *(const u16 *) (&scode[buf][sw + (((kt & 1) ? 8 : 0) + (t4 << 1))]);\n"
    "        const u32 c0 = lut16[(u32) (pr & 0xffu)];\n"
    "        const u32 c1 = lut16[(u32) (pr >> 8)];\n"
    "        const u16 sc = slut[scur[j]];\n"
    "        const u32 sc2 = ((u32) sc) | (((u32) sc) << 16);\n"
    "        asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(bb0[j]) : \"r\"(c0), \"r\"(sc2));\n"
    "        asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(bb1[j]) : \"r\"(c1), \"r\"(sc2));\n"
    "        blive |= (1u << j);\n"
    "      }\n"
    "    }\n"
    "    const u32 * xbase = sxhl[buf] + g4 * 272;\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "      if (!(blive & (1u << j))) break;\n"
    "      const int kt = kh + 4 * j;\n"
    "      const uint4 xv = *(const uint4 *) (xbase + (kt << 4) + (t4 << 2));\n"
    "      const u32 a0h = xv.x;\n"
    "      const u32 a2h = xv.y;\n"
    "      const u32 a0l = xv.z;\n"
    "      const u32 a2l = xv.w;\n"
    "      const u32 z = 0u;\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0h), \"r\"(z), \"r\"(a2h), \"r\"(z), \"r\"(bb0[j]), \"r\"(bb1[j]));\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0l), \"r\"(z), \"r\"(a2l), \"r\"(z), \"r\"(bb0[j]), \"r\"(bb1[j]));\n"
    "    }\n"
    "    asm volatile(\"mbarrier.arrive.shared::cta.b64 _, [%0];\"\n"
    "                 :: \"l\"(cb_s + (buf << 3)) : \"memory\");\n"
    "    _Pragma(\"unroll\")\n"
    "    for (int jj = 0; jj < 4; ++jj) scur[jj] = snxt[jj];\n"
    "    WT_SLOAD4(c + 2, snxt);\n"
    "  }\n"
    "\n"
    "  red[kh][nt][g4][t4 * 2] = d0;\n"
    "  red[kh][nt][g4][t4 * 2 + 1] = d1;\n"
    "  __syncthreads();\n"
    "  if (tid < 512) {\n"
    "    const int o_nt = tid >> 6;\n"
    "    const int o_pos = (tid >> 3) & 7;\n"
    "    const int o_row = tid & 7;\n"
    "    const int row = first + o_nt * 8 + o_row;\n"
    "    if (row < rows && o_pos < live) {\n"
    "      const float v = (red[0][o_nt][o_pos][o_row] + red[1][o_nt][o_pos][o_row]\n"
    "                    + red[2][o_nt][o_pos][o_row] + red[3][o_nt][o_pos][o_row]) * ts;\n"
    "      float * yp = (o_pos == 0) ? y0 : (o_pos == 1) ? y1 : (o_pos == 2) ? y2 : (o_pos == 3) ? y3\n"
    "                : (o_pos == 4) ? y4 : (o_pos == 5) ? y5 : (o_pos == 6) ? y6 : y7;\n"
    "      yp[row] = v;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n";

// --- W4A16 decode weight kernel (PERFORMANCE.md 8.77, P0): in-register e2m1 decode ---
// --- 8.78: cp.async.cg 16 B / cp.async.ca 8 B 4-stage ring, ST-1 stages in flight ---
static const char * BI_W4A16_SRC =
    "// gemm_nvfp4_w4a16: the tensor-core W4A16 decode weight kernel (8.77, P0; 8.78 cp.async ring).\n"
    "//\n"
    "// The slice: 18.0 GB of NVFP4 weights per decode step, 22.1 ms of the 42.62 ms\n"
    "// four-lane step at 814 GB/s through gemm_nvfp4_tma / gemm_nvfp4_k4t.  Floor\n"
    "// 10.1 ms at 1.79 TB/s; target 1.4 TB/s (12.86 ms).\n"
    "//\n"
    "// 8.77 built the arithmetic (parity 1.64e-4, 4/4 lanes) but its staging was plain\n"
    "// 4-byte loads + st.shared + byte-at-a-time scales and its decode was if-chains:\n"
    "// 163 GB/s cold on the ffn gate (5432 SASS instructions a chunk, 390 branches).\n"
    "// 8.78 keeps the fragment order and the 8.77 arithmetic's exact values, and rebuilds:\n"
    "//   * staging as a 4-stage cp.async ring, 128 threads in the strided piece pattern\n"
    "//     (p = tid + k*128 over 512 pieces: row = p >> 3, piece = p & 7) with\n"
    "//     cp.async.cg 16 B for codes and cp.async.ca 8 B for a scale half-row (one a\n"
    "//     thread); a bounded tail uses the PTX src-size 0 zero-fill.\n"
    "//   * prologue issues ST=4 stages with one cp.async.commit_group each; the loop\n"
    "//     waits wait_group<3> (wait_group 0 in the tail), __syncthreads(), computes\n"
    "//     chunk c, __syncthreads(), then issues chunk c+ST into the freed stage and\n"
    "//     commits -- the 8.76 ordering (wait, sync, compute, sync, issue).\n"
    "//   * decode IN REGISTERS, branchless: an E2M1 pair -> f16x2 via a PRMT magnitude\n"
    "//     table, an E4M3 scale -> f16 via f16 bit arithmetic + selp for e=0, then\n"
    "//     mul.f16x2 (e2m1 * e4m3 is a finite f16); no shared LUT.\n"
    "//   * mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, weights as A, four token\n"
    "//     lanes as the N=8 tile (4 pad); thread (g4, t4) reads the two swizzled code\n"
    "//     bytes at positions 2*t4, 2*t4+1 (one u16 shared load, 8.61 swizzle inverse).\n"
    "//   * epilogue: 16 rows x 8 token columns per warp in f32, multiply by ts.\n"
    "// 8.79 rebuilds the activation path -- the lead's ablation of 8.78 put the whole\n"
    "// gap there (staging alone 1.404 TB/s, full minus x 1.31 TB/s, full 323 GB/s;\n"
    "// x loads hoisted to the chunk top 869 GB/s): lane (g4, t4) needs four of a\n"
    "// group's 16 activations (k 2t4, 2t4+1 and 8+2t4, 8+2t4+1 of token column g4);\n"
    "// 8.78 issued the 64 scalar loads a chunk inside the group loop, four\n"
    "// instructions before the mma that consumes them, so every group paid DRAM\n"
    "// latency.  Now the whole chunk's x is loaded as float2 (8 B, table wide) into\n"
    "// a register array BEFORE the group loop -- every load issued before the first\n"
    "// cvt, one latency for all 32 -- and the next chunk is prefetched into a second\n"
    "// array while this one computes (two chunk bodies per loop turn: ping-pong).\n"
    "// Weights, decode and mma order are untouched (same values, same mma order).\n"
    "//\n"
    "// Technique credit: basalt src/kernels/cuda/window_gemm.cuh (cp_async/cp_commit/\n"
    "// cp_wait/swz, MIT), cutlass examples/79a block-scaled GEMM (BSD-3), vLLM Marlin fp4\n"
    "// (Apache-2.0), llama.cpp mmvq.cu (MIT).\n"
    "\n"
    "__device__ __forceinline__ unsigned short w4_f16(float v) {\n"
    "  unsigned short h;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(v));\n"
    "  return h;\n"
    "}\n"
    "\n"
    "// Branchless E2M1 pair -> f16x2 (the PRMT-table technique: basalt\n"
    "// nvfp4_grouped_mma.cuh e2m1x2_half2, vLLM Marlin fp4, llama.cpp mmvq.cu; the\n"
    "// magnitude table is the 8 f16 high bytes {0, 38, 3C, 3E, 40, 42, 44, 46}x100).\n"
    "// Two E2M1 codes in the low nibbles of w: result half0 = code in bits 0..3,\n"
    "// half1 = code in bits 4..7; sign is bit 3 (half0) / bit 7 (half1).\n"
    "__device__ __forceinline__ unsigned w4_e2m1x2_f16x2(unsigned w) {\n"
    "  // select the two high bytes of the f16 values; the f16 low byte is always 0\n"
    "  const unsigned hi = __byte_perm(0x3E3C3800u, 0x46444240u,\n"
    "                                  ((w & 7u) << 4) | (((w >> 4) & 7u) << 12));\n"
    "  // place the two high bytes in bits 8..15 of each half; sign bits at 15 / 31\n"
    "  const unsigned out = (hi & 0xFF00FF00u);\n"
    "  return out | ((w & 8u) << 12) | ((w & 0x80u) << 24);\n"
    "}\n"
    "\n"
    "// E4M3 byte -> exact f16 bits, branchless (bit arithmetic: f16 = (s<<15) |\n"
    "// ((e+8)<<10) | (m<<7); subnormal e=0 is a high-byte table, low byte 0).\n"
    "__device__ __forceinline__ unsigned w4_e4m3_f16(unsigned char b) {\n"
    "  const unsigned u = (unsigned) b;\n"
    "  const unsigned s = (u & 0x80u) << 8;\n"
    "  const unsigned norm = ((u & 0x7Fu) << 7) + 0x2000u;\n"
    "  // subnormal high-byte table: 00 18 1c 1e 20 21 22 23 for m = 0..7 (low byte 0)\n"
    "  const unsigned subhi = __byte_perm(0x1E1C1800u, 0x23222120u, u & 7u);\n"
    "  const unsigned sub = (subhi & 0xFFu) << 8;\n"
    "  const unsigned bits = ((u & 0x78u) != 0u) ? norm : sub;   // selp\n"
    "  return bits | s;\n"
    "}\n"
    "\n"
    "// A code byte -> two f16 values as one f16x2 (low nibble = dim 2k, high = 2k+1).\n"
    "__device__ __forceinline__ unsigned w4_byte_f16x2(unsigned byte) {\n"
    "  return w4_e2m1x2_f16x2(byte & 0xFFu);\n"
    "}\n"
    "\n"
    "// The E4M3 scale byte -> its exact value as f16, broadcast to both halves.\n"
    "__device__ __forceinline__ unsigned w4_sc_f16x2(unsigned char b) {\n"
    "  const unsigned h = w4_e4m3_f16(b) & 0xFFFFu;\n"
    "  return h | (h << 16);\n"
    "}\n"
    "\n"
    "// 8.81: the same mapping as a 256-entry shared table (f16x2 broadcast, 1 KB).\n"
    "// Initialized once per block by the 128 threads (2 entries each); the group loop\n"
    "// then does one LDS.U32 per row instead of ~13 ALU ops per scale decode. The\n"
    "// table is bit-identical to w4_e4m3_f16 for all 256 bytes.\n"
    "__device__ __forceinline__ unsigned w4_sc_table_entry(unsigned b) {\n"
    "  const unsigned h = w4_e4m3_f16((unsigned char) b) & 0xFFFFu;\n"
    "  return h | (h << 16);\n"
    "}\n"
    "\n"
    "// 8.81b: the code-byte -> f16x2 table (256 entries, 1 KB), bit-identical to\n"
    "// w4_byte_f16x2 over all 256 byte values: replaces the PRMT + shift/mask chain\n"
    "// in the group loop with one LDS.U32.\n"
    "__device__ __forceinline__ unsigned w4_byte_table_entry(unsigned b) {\n"
    "  return w4_byte_f16x2(b & 0xFFu);\n"
    "}\n"
    "\n"
    "// cp.async with a bounded source: 16 bytes codes (cg) or 8 bytes scales (ca); src=0\n"
    "// zero-fills (the PTX src-size argument), so a tail chunk needs no branch in the\n"
    "// consumer and no extra commit accounting.\n"
    "__device__ __forceinline__ void w4_cp16(unsigned smem, const void * gmem, bool live) {\n"
    "  if (live) {\n"
    "    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  } else {\n"
    "    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, 0;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  }\n"
    "}\n"
    "__device__ __forceinline__ void w4_cp8(unsigned smem, const void * gmem, bool live) {\n"
    "  if (live) {\n"
    "    asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  } else {\n"
    "    asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8, 0;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  }\n"
    "}\n"
    "__device__ __forceinline__ void w4_commit(void) {\n"
    "  asm volatile(\"cp.async.commit_group;\\n\" ::);\n"
    "}\n"
    "template <int N>\n"
    "__device__ __forceinline__ void w4_wait(void) {\n"
    "  asm volatile(\"cp.async.wait_group %0;\\n\" ::\"n\"(N));\n"
    "}\n"
    "\n"
    "#define W4_RS 64\n"
    "#define W4_CH 256\n"
    "#define W4_ST 4\n"
    "#define W4_CB (W4_CH / 2)                 // 128 B of codes a row a chunk\n"
    "#define W4_SC (W4_CH / 16)               // 16 scale bytes a row a chunk\n"
    "\n"
    "// 8.80: split-K. grid.x = tiles * ks (tile fast bit: tile = blockIdx.x % tiles,\n"
    "// slice = blockIdx.x / tiles, so the blocks running together share one row\n"
    "// tile's codes in L2). Slice s owns chunks [s*cps, min((s+1)*cps, nchunk)),\n"
    "// cps = ceil(nchunk / ks). ks == 1 is the shipped 8.79 path (shipped epilogue).\n"
    "// ks > 1: the slice's f32 accumulators go to partial[slice][lane][row], one\n"
    "// ticket a row tile (atomicAdd); the last arriving slice sums partials\n"
    "// 0..ks-1 in slice order (the unsplit K order) x ts into the real outputs and\n"
    "// resets the ticket. Technique credit: basalt window_gemm.cuh:473-540 (ks/cps\n"
    "// slices, workspace partials, ticket writer, __ldcg slice-order sums, MIT);\n"
    "// llama.cpp ggml-cuda/conv3d.cu:237-260,343-356 (two-phase split-K bounds).\n"
    "extern \"C\" __global__ __launch_bounds__(128) void gemm_nvfp4_w4a16(\n"
    "    const unsigned char * __restrict__ codes,\n"
    "    const unsigned char * __restrict__ scales,\n"
    "    const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "    float * __restrict__ y0, float * __restrict__ y1,\n"
    "    float * __restrict__ y2, float * __restrict__ y3,\n"
    "    int rows, int cols, float ts, int ks, float * __restrict__ partial,\n"
    "    int * __restrict__ tickets) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;              // 0..3: m-tile of 16 rows\n"
    "  const int lane = tid & 31;\n"
    "  const int g4 = lane >> 2;               // 0..7: row-in-fragment / token column\n"
    "  const int t4 = lane & 3;                // 0..3: k-pair index\n"
    "\n"
    "  const int tiles = (rows + W4_RS - 1) / W4_RS;\n"
    "  const int tile = blockIdx.x % tiles;\n"
    "  const int slice = blockIdx.x / tiles;   // 0..ks-1\n"
    "  const int first = tile * W4_RS;\n"
    "  const int groups = cols >> 4;\n"
    "  const int nchunk = (groups + 15) >> 4;\n"
    "  // this slice's chunk range [c_lo, c_hi) of the global chunk list\n"
    "  const int cps = (nchunk + ks - 1) / ks;\n"
    "  const int c_lo = slice * cps;\n"
    "  int c_hi = c_lo + cps;\n"
    "  if (c_hi > nchunk) c_hi = nchunk;\n"
    "  const int nloc = (c_lo < c_hi) ? (c_hi - c_lo) : 0;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "\n"
    "  // 16-byte aligned code rows (the swizzle groups are 8 bytes; a row may have an\n"
    "  // odd half-length at cols % 32 != 0 -- the pack's cols are multiples of 256).\n"
    "  __shared__ __align__(16) unsigned char scode[W4_ST][W4_RS * W4_CB];\n"
    "  __shared__ __align__(16) unsigned char sscale[W4_ST][W4_RS * W4_SC];\n"
    "  // 8.81: scale-byte -> f16x2 table (1 KB), bit-identical to w4_sc_f16x2.\n"
    "  __shared__ __align__(16) unsigned s_tab[256];\n"
    "  // 8.82: the chunk's activations as f16, converted once per block (two float4\n"
    "  // loads a thread) -- the group loop reads two LDS.U32 per group instead of\n"
    "  // converting its own 64 values and 32 LDG.64 a thread a chunk.\n"
    "  __shared__ __align__(16) unsigned short sxf[2][4 * W4_CH];\n"
    "  #pragma unroll\n"
    "  for (int k = 0; k < 2; ++k) {\n"
    "    const unsigned idx = (unsigned) (tid + k * 128);\n"
    "    s_tab[idx] = w4_sc_table_entry(idx);\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  // ---- staging: 128 threads copy 8192 B codes + 1024 B scales a stage ---------\n"
    "  // codes: p = tid + 128*i over the block's 512 16-byte pieces, piece p row p>>3,\n"
    "  //        byte offset (p&7)*16 within the 128 B chunk; the destination is the\n"
    "  //        same row-major linear address the consumer reads (scode[slot][r*128+off]).\n"
    "  // scales: tid < 64 -> rows 0..63 both halves? 64 rows x 16 B = 1024 B = 128 x 8 B:\n"
    "  //        p = tid: row p>>1, half p&1 (8 B each) -> one 8 B cp.async.ca a thread.\n"
    "  const int s_p = tid;                     // 0..127\n"
    "  auto w4_stage = [&](int c, int slot) {\n"
    "    const int gc = c_lo + c;               // global chunk of this slice-local chunk\n"
    "    const long long cb = (long long) gc * W4_CB;\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 4; ++k) {\n"
    "      const int p = s_p + k * 128;         // 0..511\n"
    "      const int r = p >> 3;                // 0..63\n"
    "      const int q = p & 7;                 // 0..7 16-byte piece in the 128 B row\n"
    "      const int row = first + r;\n"
    "      const long long off = cb + (long long) (q << 4);\n"
    "      const bool live = (row < rows) && (off + 16 <= halfcols);\n"
    "      const unsigned char * src = codes + (long long) (live ? row : 0) * halfcols + (live ? off : 0);\n"
    "      const unsigned dst = (unsigned) __cvta_generic_to_shared(&scode[slot][r * W4_CB + (q << 4)]);\n"
    "      w4_cp16(dst, src, live);\n"
    "    }\n"
    "    {\n"
    "      const int r = s_p >> 1;              // 0..63\n"
    "      const int h = s_p & 1;               // 0..1: 8-byte half\n"
    "      const int row = first + r;\n"
    "      const long long goff = (long long) gc * W4_SC + (long long) (h << 3);\n"
    "      const bool live = (row < rows) && (goff + 8 <= groups);\n"
    "      const unsigned char * src = scales + (long long) (live ? row : 0) * groups + (live ? goff : 0);\n"
    "      const unsigned dst = (unsigned) __cvta_generic_to_shared(&sscale[slot][r * W4_SC + (h << 3)]);\n"
    "      w4_cp8(dst, src, live);\n"
    "    }\n"
    "    w4_commit();\n"
    "  };\n"
    "\n"
    "  // prologue: ST stages in flight (each its own commit group), as the 8.76 ring:\n"
    "  // chunk c's group is the oldest of ST pending at the top of iteration c, so\n"
    "  // wait_group(ST-1) leaves ST-1 newer groups in flight and retires chunk c.\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < W4_ST; ++i) {\n"
    "    if (i < nloc) w4_stage(i, i);\n"
    "    else w4_commit();                         // keep the positional group count\n"
    "  }\n"
    "\n"
    "  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "  // a lane's activation row (no pointer array: it spilled to local memory)\n"
    "  const float * xp = (g4 == 0) ? x0 : (g4 == 1) ? x1 : (g4 == 2) ? x2 : (g4 == 3) ? x3 : x0;\n"
    "\n"
    "  // ---- activation path (8.82) ------------------------------------------------\n"
    "  // mma.m16n8k16, 16 rows x 16 K: lane (g4, t4) holds weight rows g4 / g4+8 at\n"
    "  // K slots {2t4, 2t4+1} and {8+2t4, 8+2t4+1} of the group, so its B fragment is\n"
    "  // x[k0+2t4], x[k0+2t4+1], x[k0+8+2t4], x[k0+8+2t4+1] of token column g4 (the\n"
    "  // four live g4 < 4; the rest are pad).  A CH=256 chunk = 16 groups = 256 floats\n"
    "  // a lane; the block converts all 4 x 256 to f16 into shared memory at the chunk\n"
    "  // top (8 values a thread, two float4 loads), once instead of per warp.\n"
    "  // 8.82b: the 8 values this thread converts are loaded one chunk ahead into\n"
    "  // registers (two float4), so the chunk-top conversion never waits on DRAM.\n"
    "  const int tkl = tid >> 5;               // token lane 0..3\n"
    "  const int xoff = (tid & 31) * 8;        // 8 values a thread\n"
    "  const float * xsrc = (tkl == 0) ? x0 : (tkl == 1) ? x1 : (tkl == 2) ? x2 : x3;\n"
    "  float4 xpa, xpb;\n"
    "  auto w4_prefx = [&](int cc) {\n"
    "    const int kbase = ((c_lo + cc) << 8) + xoff;\n"
    "    xpa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "    xpb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "    if (kbase + 7 < cols) {\n"
    "      xpa = *(const float4 *) (xsrc + kbase);\n"
    "      xpb = *(const float4 *) (xsrc + kbase + 4);\n"
    "    } else {\n"
    "      if (kbase + 0 < cols) xpa.x = xsrc[kbase + 0];\n"
    "      if (kbase + 1 < cols) xpa.y = xsrc[kbase + 1];\n"
    "      if (kbase + 2 < cols) xpa.z = xsrc[kbase + 2];\n"
    "      if (kbase + 3 < cols) xpa.w = xsrc[kbase + 3];\n"
    "      if (kbase + 4 < cols) xpb.x = xsrc[kbase + 4];\n"
    "      if (kbase + 5 < cols) xpb.y = xsrc[kbase + 5];\n"
    "      if (kbase + 6 < cols) xpb.z = xsrc[kbase + 6];\n"
    "      if (kbase + 7 < cols) xpb.w = xsrc[kbase + 7];\n"
    "    }\n"
    "  };\n"
    "  auto w4_putx = [&](int b, int cc) {\n"
    "    uint4 pack;\n"
    "    pack.x = (unsigned) w4_f16(xpa.x) | (((unsigned) w4_f16(xpa.y)) << 16);\n"
    "    pack.y = (unsigned) w4_f16(xpa.z) | (((unsigned) w4_f16(xpa.w)) << 16);\n"
    "    pack.z = (unsigned) w4_f16(xpb.x) | (((unsigned) w4_f16(xpb.y)) << 16);\n"
    "    pack.w = (unsigned) w4_f16(xpb.z) | (((unsigned) w4_f16(xpb.w)) << 16);\n"
    "    *(uint4 *) &sxf[b][tkl * W4_CH + xoff] = pack;\n"
    "  };\n"
    "\n"
    "\n"
    "  // chunk c computing on (x0, x1) while chunk nc's x prefetches into (n0, n1)\n"
    "  auto w4_chunk = [&](int c, int cb) {\n"
    "    const int slot = c % W4_ST;\n"
    "    // 8.76 ordering: wait for chunk c, barrier, compute it, barrier, then issue\n"
    "    // chunk c + ST into the freed stage and commit.  The trailing barrier is\n"
    "    // what guarantees no thread is still reading the stage being overwritten.\n"
    "    if (c + W4_ST <= nloc) w4_wait<W4_ST - 1>();\n"
    "    else w4_wait<0>();\n"
    "    __syncthreads();\n"
    "    w4_putx(cb, c);\n"
    "    if (c + 1 < nloc) w4_prefx(c + 1);\n"
    "    __syncthreads();\n"
    "\n"
    "    // per group g in this chunk (16 groups): one mma m16n8k16 over the 16-value\n"
    "    // window.\n"
    "    #pragma unroll\n"
    "    for (int g = 0; g < 16; ++g) {\n"
    "      const int gi = ((c_lo + c) << 4) + g;  // global group index\n"
    "      if (gi >= groups) break;\n"
    "      const int r0 = warp * 16 + g4;\n"
    "      const int r1 = r0 + 8;\n"
    "      // the lane's two code bytes in the group: device positions 2*t4, 2*t4+1\n"
    "      const unsigned short pair =\n"
    "          *(const unsigned short *) (&scode[slot][r0 * W4_CB + g * 8 + 2 * t4]);\n"
    "      const unsigned scb = sscale[slot][r0 * W4_SC + g];\n"
    "      const unsigned w0 = w4_byte_f16x2(pair & 0xffu);\n"
    "      const unsigned w1 = w4_byte_f16x2(pair >> 8);\n"
    "      const unsigned sc2 = s_tab[scb];\n"
    "      unsigned a0, a2;\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a0) : \"r\"(w0), \"r\"(sc2));\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a2) : \"r\"(w1), \"r\"(sc2));\n"
    "\n"
    "      const unsigned short pair1 =\n"
    "          *(const unsigned short *) (&scode[slot][r1 * W4_CB + g * 8 + 2 * t4]);\n"
    "      const unsigned scb1 = sscale[slot][r1 * W4_SC + g];\n"
    "      const unsigned u0 = w4_byte_f16x2(pair1 & 0xffu);\n"
    "      const unsigned u1 = w4_byte_f16x2(pair1 >> 8);\n"
    "      const unsigned sc2b = s_tab[scb1];\n"
    "      unsigned a1, a3;\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a1) : \"r\"(u0), \"r\"(sc2b));\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a3) : \"r\"(u1), \"r\"(sc2b));\n"
    "\n"
    "      // activation: this lane's two f16x2 pairs of the group from shared\n"
    "      unsigned b0 = 0u, b1 = 0u;\n"
    "      if (g4 < 4) {\n"
    "        const unsigned short * xr = &sxf[cb][g4 * W4_CH + g * 16];\n"
    "        b0 = *(const unsigned *) (xr + 2 * t4);\n"
    "        b1 = *(const unsigned *) (xr + 8 + 2 * t4);\n"
    "      }\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n"
    "    }\n"
    "    __syncthreads();\n"
    "    const int cnext = c + W4_ST;\n"
    "    if (cnext < nloc) w4_stage(cnext, cnext % W4_ST);\n"
    "    else w4_commit();                         // positional group count stays ST ahead\n"
    "  };\n"
    "\n"
    "  if (nloc > 0) w4_prefx(0);\n"
    "  for (int c = 0; c < nloc; ++c) w4_chunk(c, c & 1);\n"
    "  w4_wait<0>();\n"
    "\n"
    "  // epilogue: D fragment layout for m16n8k16: lane (g4, t4) holds\n"
    "  //   d0 = D[row g4][col 2t4], d1 = D[row g4][col 2t4+1]\n"
    "  //   d2 = D[row g4+8][col 2t4], d3 = D[row g4+8][col 2t4+1]\n"
    "  const int row0 = first + warp * 16 + g4;\n"
    "  const int row1 = row0 + 8;\n"
    "  if (ks == 1) {\n"
    "    // shipped 8.79 epilogue: no partials, no tickets\n"
    "    if (t4 < 2) {               // token columns 0..3 = the four live lanes\n"
    "      const int tok0 = 2 * t4;\n"
    "      float * ya = (tok0 == 0) ? y0 : y2;\n"
    "      float * yb = (tok0 == 0) ? y1 : y3;\n"
    "      if (row0 < rows) {\n"
    "        ya[row0] = d0 * ts;\n"
    "        yb[row0] = d1 * ts;\n"
    "      }\n"
    "      if (row1 < rows) {\n"
    "        ya[row1] = d2 * ts;\n"
    "        yb[row1] = d3 * ts;\n"
    "      }\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "\n"
    "  // 8.80 split-K epilogue. partial is laid out [slice][lane][row] so a slice's\n"
    "  // four token columns are separate contiguous runs (coalesced 4-byte stores).\n"
    "  const long long pstride = (long long) rows * 4;\n"
    "  if (t4 < 2) {\n"
    "    const int tok0 = 2 * t4;\n"
    "    float * pa = partial + (long long) slice * pstride + (long long) tok0 * rows;\n"
    "    float * pb = pa + rows;\n"
    "    if (row0 < rows) {\n"
    "      pa[row0] = d0;\n"
    "      pb[row0] = d1;\n"
    "    }\n"
    "    if (row1 < rows) {\n"
    "      pa[row1] = d2;\n"
    "      pb[row1] = d3;\n"
    "    }\n"
    "  }\n"
    "  // Publish this slice's partials, then take the tile's ticket. The last slice\n"
    "  // to arrive sums slices 0..ks-1 in K order (each slice's accumulators are the\n"
    "  // f32 mma accumulators, so adding them in slice order reproduces the unsplit\n"
    "  // K order) and writes * ts into the real outputs.\n"
    "  __shared__ int w4_last;\n"
    "  __syncthreads();\n"
    "  if (tid == 0) {\n"
    "    __threadfence();                        // publish this slice's partials (device scope)\n"
    "    w4_last = (atomicAdd(tickets + tile, 1) == ks - 1) ? 1 : 0;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (w4_last) {\n"
    "    __threadfence();                        // acquire the other slices' partials\n"
    "  }\n"
    "  if (w4_last) {\n"
    "    if (t4 < 2) {\n"
    "      const int tok0 = 2 * t4;\n"
    "      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "      for (int s = 0; s < ks; ++s) {\n"
    "        const float * pa = partial + (long long) s * pstride + (long long) tok0 * rows;\n"
    "        const float * pb = pa + rows;\n"
    "        if (row0 < rows) {\n"
    "          acc0 += __ldcg(pa + row0);\n"
    "          acc1 += __ldcg(pb + row0);\n"
    "        }\n"
    "        if (row1 < rows) {\n"
    "          acc2 += __ldcg(pa + row1);\n"
    "          acc3 += __ldcg(pb + row1);\n"
    "        }\n"
    "      }\n"
    "      float * ya = (tok0 == 0) ? y0 : y2;\n"
    "      float * yb = (tok0 == 0) ? y1 : y3;\n"
    "      if (row0 < rows) {\n"
    "        ya[row0] = acc0 * ts;\n"
    "        yb[row0] = acc1 * ts;\n"
    "      }\n"
    "      if (row1 < rows) {\n"
    "        ya[row1] = acc2 * ts;\n"
    "        yb[row1] = acc3 * ts;\n"
    "      }\n"
    "    }\n"
    "    if (tid == 0) tickets[tile] = 0;          // reusable workspace (after our reads)\n"
    "  }\n"
    "}\n"
    "\n";

// --- W8A16 eight-lane decode weight kernel (P4): w4a16's mma tile with all 8 N columns live ---
static const char * BI_W8A16_SRC =
    "// gemm_nvfp4_w8a16: the tensor-core W4A16 decode weight kernel for EIGHT lanes (P4).\n"
    "//\n"
    "// The 8-lane twin of gemm_nvfp4_w4a16 (8.77-8.82, P0). The mma m16n8k16's N=8\n"
    "// column tile already has eight columns; the w4 kernel only fills four of them\n"
    "// (token column g4, g4 < 4) and pads the rest. Here all eight g4 < 8 are live:\n"
    "// token column g4 = lane's activation, and the D fragment's columns 2*t4 and\n"
    "// 2*t4+1 (t4 = 0..3) cover tokens 0..7 -- the same d0..d3 registers, so the\n"
    "// weight read, the in-register E2M1/E4M3 decode and the mma order are\n"
    "// byte-for-byte the w4 kernel's arithmetic for lane g4.\n"
    "//\n"
    "// What changes against w4a16_kernel.cu:\n"
    "//   * eight activation vectors x0..x7 and eight outputs y0..y7;\n"
    "//   * each of the four warps stages two tokens' chunks into shared f16 (warp w\n"
    "//     handles tokens w and w+4: two float4 pairs a chunk, one chunk ahead);\n"
    "//   * the group loop reads sxf[cb][g4 * CH] with no g4 < 4 guard;\n"
    "//   * the epilogues (ks == 1 and split-K) write all four token pairs\n"
    "//     (2*t4, 2*t4+1) through an eight-way y select, and the split-K partial is\n"
    "//     [slice][lane][row] with pstride = rows * 8 (host pbytes rows*32*ks).\n"
    "//\n"
    "// Technique credit (unchanged from w4a16): basalt src/kernels/cuda/window_gemm.cuh\n"
    "// (cp_async/cp_commit/cp_wait/swz, MIT), cutlass examples/79a block-scaled GEMM\n"
    "// (BSD-3), vLLM Marlin fp4 (Apache-2.0), llama.cpp mmvq.cu (MIT).\n"
    "\n"
    "__device__ __forceinline__ unsigned short w8_f16(float v) {\n"
    "  unsigned short h;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(v));\n"
    "  return h;\n"
    "}\n"
    "\n"
    "// Branchless E2M1 pair -> f16x2 (the PRMT-table technique: basalt\n"
    "// nvfp4_grouped_mma.cuh e2m1x2_half2, vLLM Marlin fp4, llama.cpp mmvq.cu; the\n"
    "// magnitude table is the 8 f16 high bytes {0, 38, 3C, 3E, 40, 42, 44, 46}x100).\n"
    "// Two E2M1 codes in the low nibbles of w: result half0 = code in bits 0..3,\n"
    "// half1 = code in bits 4..7; sign is bit 3 (half0) / bit 7 (half1).\n"
    "__device__ __forceinline__ unsigned w8_e2m1x2_f16x2(unsigned w) {\n"
    "  // select the two high bytes of the f16 values; the f16 low byte is always 0\n"
    "  const unsigned hi = __byte_perm(0x3E3C3800u, 0x46444240u,\n"
    "                                  ((w & 7u) << 4) | (((w >> 4) & 7u) << 12));\n"
    "  // place the two high bytes in bits 8..15 of each half; sign bits at 15 / 31\n"
    "  const unsigned out = (hi & 0xFF00FF00u);\n"
    "  return out | ((w & 8u) << 12) | ((w & 0x80u) << 24);\n"
    "}\n"
    "\n"
    "// E4M3 byte -> exact f16 bits, branchless (bit arithmetic: f16 = (s<<15) |\n"
    "// ((e+8)<<10) | (m<<7); subnormal e=0 is a high-byte table, low byte 0).\n"
    "__device__ __forceinline__ unsigned w8_e4m3_f16(unsigned char b) {\n"
    "  const unsigned u = (unsigned) b;\n"
    "  const unsigned s = (u & 0x80u) << 8;\n"
    "  const unsigned norm = ((u & 0x7Fu) << 7) + 0x2000u;\n"
    "  // subnormal high-byte table: 00 18 1c 1e 20 21 22 23 for m = 0..7 (low byte 0)\n"
    "  const unsigned subhi = __byte_perm(0x1E1C1800u, 0x23222120u, u & 7u);\n"
    "  const unsigned sub = (subhi & 0xFFu) << 8;\n"
    "  const unsigned bits = ((u & 0x78u) != 0u) ? norm : sub;   // selp\n"
    "  return bits | s;\n"
    "}\n"
    "\n"
    "// A code byte -> two f16 values as one f16x2 (low nibble = dim 2k, high = 2k+1).\n"
    "__device__ __forceinline__ unsigned w8_byte_f16x2(unsigned byte) {\n"
    "  return w8_e2m1x2_f16x2(byte & 0xFFu);\n"
    "}\n"
    "\n"
    "// The E4M3 scale byte -> its exact value as f16, broadcast to both halves.\n"
    "__device__ __forceinline__ unsigned w8_sc_f16x2(unsigned char b) {\n"
    "  const unsigned h = w8_e4m3_f16(b) & 0xFFFFu;\n"
    "  return h | (h << 16);\n"
    "}\n"
    "\n"
    "// 8.81: the same mapping as a 256-entry shared table (f16x2 broadcast, 1 KB).\n"
    "// Initialized once per block by the 128 threads (2 entries each); the group loop\n"
    "// then does one LDS.U32 per row instead of ~13 ALU ops per scale decode. The\n"
    "// table is bit-identical to w8_e4m3_f16 for all 256 bytes.\n"
    "__device__ __forceinline__ unsigned w8_sc_table_entry(unsigned b) {\n"
    "  const unsigned h = w8_e4m3_f16((unsigned char) b) & 0xFFFFu;\n"
    "  return h | (h << 16);\n"
    "}\n"
    "\n"
    "// 8.81b: the code-byte -> f16x2 table (256 entries, 1 KB), bit-identical to\n"
    "// w8_byte_f16x2 over all 256 byte values: replaces the PRMT + shift/mask chain\n"
    "// in the group loop with one LDS.U32.\n"
    "__device__ __forceinline__ unsigned w8_byte_table_entry(unsigned b) {\n"
    "  return w8_byte_f16x2(b & 0xFFu);\n"
    "}\n"
    "\n"
    "// cp.async with a bounded source: 16 bytes codes (cg) or 8 bytes scales (ca); src=0\n"
    "// zero-fills (the PTX src-size argument), so a tail chunk needs no branch in the\n"
    "// consumer and no extra commit accounting.\n"
    "__device__ __forceinline__ void w8_cp16(unsigned smem, const void * gmem, bool live) {\n"
    "  if (live) {\n"
    "    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  } else {\n"
    "    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, 0;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  }\n"
    "}\n"
    "__device__ __forceinline__ void w8_cp8(unsigned smem, const void * gmem, bool live) {\n"
    "  if (live) {\n"
    "    asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  } else {\n"
    "    asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8, 0;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  }\n"
    "}\n"
    "__device__ __forceinline__ void w8_commit(void) {\n"
    "  asm volatile(\"cp.async.commit_group;\\n\" ::);\n"
    "}\n"
    "template <int N>\n"
    "__device__ __forceinline__ void w8_wait(void) {\n"
    "  asm volatile(\"cp.async.wait_group %0;\\n\" ::\"n\"(N));\n"
    "}\n"
    "\n"
    "#define W8_RS 64\n"
    "#define W8_CH 256\n"
    "#define W8_ST 4\n"
    "#define W8_CB (W8_CH / 2)                 // 128 B of codes a row a chunk\n"
    "#define W8_SC (W8_CH / 16)               // 16 scale bytes a row a chunk\n"
    "\n"
    "// 8.80: split-K. grid.x = tiles * ks (tile fast bit: tile = blockIdx.x % tiles,\n"
    "// slice = blockIdx.x / tiles, so the blocks running together share one row\n"
    "// tile's codes in L2). Slice s owns chunks [s*cps, min((s+1)*cps, nchunk)),\n"
    "// cps = ceil(nchunk / ks). ks == 1 is the shipped 8.79 path (shipped epilogue).\n"
    "// ks > 1: the slice's f32 accumulators go to partial[slice][lane][row], one\n"
    "// ticket a row tile (atomicAdd); the last arriving slice sums partials\n"
    "// 0..ks-1 in slice order (the unsplit K order) x ts into the real outputs and\n"
    "// resets the ticket. Technique credit: basalt window_gemm.cuh:473-540 (ks/cps\n"
    "// slices, workspace partials, ticket writer, __ldcg slice-order sums, MIT);\n"
    "// llama.cpp ggml-cuda/conv3d.cu:237-260,343-356 (two-phase split-K bounds).\n"
    "extern \"C\" __global__ __launch_bounds__(128) void gemm_nvfp4_w8a16(\n"
    "    const unsigned char * __restrict__ codes,\n"
    "    const unsigned char * __restrict__ scales,\n"
    "    const float * __restrict__ x0, const float * __restrict__ x1,\n"
    "    const float * __restrict__ x2, const float * __restrict__ x3,\n"
    "    const float * __restrict__ x4, const float * __restrict__ x5,\n"
    "    const float * __restrict__ x6, const float * __restrict__ x7,\n"
    "    float * __restrict__ y0, float * __restrict__ y1,\n"
    "    float * __restrict__ y2, float * __restrict__ y3,\n"
    "    float * __restrict__ y4, float * __restrict__ y5,\n"
    "    float * __restrict__ y6, float * __restrict__ y7,\n"
    "    int rows, int cols, float ts, int ks, float * __restrict__ partial,\n"
    "    int * __restrict__ tickets) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;              // 0..3: m-tile of 16 rows\n"
    "  const int lane = tid & 31;\n"
    "  const int g4 = lane >> 2;               // 0..7: row-in-fragment / token column\n"
    "  const int t4 = lane & 3;                // 0..3: k-pair index\n"
    "\n"
    "  const int tiles = (rows + W8_RS - 1) / W8_RS;\n"
    "  const int tile = blockIdx.x % tiles;\n"
    "  const int slice = blockIdx.x / tiles;   // 0..ks-1\n"
    "  const int first = tile * W8_RS;\n"
    "  const int groups = cols >> 4;\n"
    "  const int nchunk = (groups + 15) >> 4;\n"
    "  // this slice's chunk range [c_lo, c_hi) of the global chunk list\n"
    "  const int cps = (nchunk + ks - 1) / ks;\n"
    "  const int c_lo = slice * cps;\n"
    "  int c_hi = c_lo + cps;\n"
    "  if (c_hi > nchunk) c_hi = nchunk;\n"
    "  const int nloc = (c_lo < c_hi) ? (c_hi - c_lo) : 0;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "\n"
    "  // 16-byte aligned code rows (the swizzle groups are 8 bytes; a row may have an\n"
    "  // odd half-length at cols % 32 != 0 -- the pack's cols are multiples of 256).\n"
    "  __shared__ __align__(16) unsigned char scode[W8_ST][W8_RS * W8_CB];\n"
    "  __shared__ __align__(16) unsigned char sscale[W8_ST][W8_RS * W8_SC];\n"
    "  // 8.81: scale-byte -> f16x2 table (1 KB), bit-identical to w8_sc_f16x2.\n"
    "  __shared__ __align__(16) unsigned s_tab[256];\n"
    "  // 8.82: the chunk's activations as f16, converted once per block (two float4\n"
    "  // loads a thread) -- the group loop reads two LDS.U32 per group instead of\n"
    "  // converting its own 64 values and 32 LDG.64 a thread a chunk.\n"
    "  __shared__ __align__(16) unsigned short sxf[2][8 * W8_CH];\n"
    "  #pragma unroll\n"
    "  for (int k = 0; k < 2; ++k) {\n"
    "    const unsigned idx = (unsigned) (tid + k * 128);\n"
    "    s_tab[idx] = w8_sc_table_entry(idx);\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  // ---- staging: 128 threads copy 8192 B codes + 1024 B scales a stage ---------\n"
    "  // codes: p = tid + 128*i over the block's 512 16-byte pieces, piece p row p>>3,\n"
    "  //        byte offset (p&7)*16 within the 128 B chunk; the destination is the\n"
    "  //        same row-major linear address the consumer reads (scode[slot][r*128+off]).\n"
    "  // scales: tid < 64 -> rows 0..63 both halves? 64 rows x 16 B = 1024 B = 128 x 8 B:\n"
    "  //        p = tid: row p>>1, half p&1 (8 B each) -> one 8 B cp.async.ca a thread.\n"
    "  const int s_p = tid;                     // 0..127\n"
    "  auto w8_stage = [&](int c, int slot) {\n"
    "    const int gc = c_lo + c;               // global chunk of this slice-local chunk\n"
    "    const long long cb = (long long) gc * W8_CB;\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 4; ++k) {\n"
    "      const int p = s_p + k * 128;         // 0..511\n"
    "      const int r = p >> 3;                // 0..63\n"
    "      const int q = p & 7;                 // 0..7 16-byte piece in the 128 B row\n"
    "      const int row = first + r;\n"
    "      const long long off = cb + (long long) (q << 4);\n"
    "      const bool live = (row < rows) && (off + 16 <= halfcols);\n"
    "      const unsigned char * src = codes + (long long) (live ? row : 0) * halfcols + (live ? off : 0);\n"
    "      const unsigned dst = (unsigned) __cvta_generic_to_shared(&scode[slot][r * W8_CB + (q << 4)]);\n"
    "      w8_cp16(dst, src, live);\n"
    "    }\n"
    "    {\n"
    "      const int r = s_p >> 1;              // 0..63\n"
    "      const int h = s_p & 1;               // 0..1: 8-byte half\n"
    "      const int row = first + r;\n"
    "      const long long goff = (long long) gc * W8_SC + (long long) (h << 3);\n"
    "      const bool live = (row < rows) && (goff + 8 <= groups);\n"
    "      const unsigned char * src = scales + (long long) (live ? row : 0) * groups + (live ? goff : 0);\n"
    "      const unsigned dst = (unsigned) __cvta_generic_to_shared(&sscale[slot][r * W8_SC + (h << 3)]);\n"
    "      w8_cp8(dst, src, live);\n"
    "    }\n"
    "    w8_commit();\n"
    "  };\n"
    "\n"
    "  // prologue: ST stages in flight (each its own commit group), as the 8.76 ring:\n"
    "  // chunk c's group is the oldest of ST pending at the top of iteration c, so\n"
    "  // wait_group(ST-1) leaves ST-1 newer groups in flight and retires chunk c.\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < W8_ST; ++i) {\n"
    "    if (i < nloc) w8_stage(i, i);\n"
    "    else w8_commit();                         // keep the positional group count\n"
    "  }\n"
    "\n"
    "  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "\n"
    "  // ---- activation path (8.82 shape, eight lanes) ---------------------------\n"
    "  // mma.m16n8k16, 16 rows x 16 K: lane (g4, t4) holds weight rows g4 / g4+8 at\n"
    "  // K slots {2t4, 2t4+1} and {8+2t4, 8+2t4+1}, so its B fragment is those four\n"
    "  // activations of token column g4 -- here all eight columns 0..7 are live (in\n"
    "  // w4a16 columns 4..7 were padding). A CH=256 chunk = 16 groups = 256 floats\n"
    "  // a token; the block converts all 8 x 256 to f16 into shared memory at the\n"
    "  // chunk top. Warp w (0..3) stages tokens w and w+4: 16 values a thread, four\n"
    "  // float4 loads (two tokens), one chunk ahead in registers (8.82b), so the\n"
    "  // chunk-top conversion never waits on DRAM.\n"
    "  const int tkl = tid >> 5;               // warp 0..3: stages tokens tkl and tkl+4\n"
    "  const int xoff = (tid & 31) * 8;        // 8 values a thread a token\n"
    "  const float * xsA = (tkl == 0) ? x0 : (tkl == 1) ? x1 : (tkl == 2) ? x2 : x3;\n"
    "  const float * xsB = (tkl == 0) ? x4 : (tkl == 1) ? x5 : (tkl == 2) ? x6 : x7;\n"
    "  float4 xpa, xpb, xpc, xpd;\n"
    "  auto w8_load8 = [&](const float * xsrc, int kbase, float4 & a, float4 & b) {\n"
    "    a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "    b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "    if (kbase + 7 < cols) {\n"
    "      a = *(const float4 *) (xsrc + kbase);\n"
    "      b = *(const float4 *) (xsrc + kbase + 4);\n"
    "    } else {\n"
    "      if (kbase + 0 < cols) a.x = xsrc[kbase + 0];\n"
    "      if (kbase + 1 < cols) a.y = xsrc[kbase + 1];\n"
    "      if (kbase + 2 < cols) a.z = xsrc[kbase + 2];\n"
    "      if (kbase + 3 < cols) a.w = xsrc[kbase + 3];\n"
    "      if (kbase + 4 < cols) b.x = xsrc[kbase + 4];\n"
    "      if (kbase + 5 < cols) b.y = xsrc[kbase + 5];\n"
    "      if (kbase + 6 < cols) b.z = xsrc[kbase + 6];\n"
    "      if (kbase + 7 < cols) b.w = xsrc[kbase + 7];\n"
    "    }\n"
    "  };\n"
    "  auto w8_prefx = [&](int cc) {\n"
    "    const int kbase = ((c_lo + cc) << 8) + xoff;\n"
    "    w8_load8(xsA, kbase, xpa, xpb);\n"
    "    w8_load8(xsB, kbase, xpc, xpd);\n"
    "  };\n"
    "  auto w8_putx = [&](int b, int cc) {\n"
    "    uint4 pack, pack2;\n"
    "    pack.x = (unsigned) w8_f16(xpa.x) | (((unsigned) w8_f16(xpa.y)) << 16);\n"
    "    pack.y = (unsigned) w8_f16(xpa.z) | (((unsigned) w8_f16(xpa.w)) << 16);\n"
    "    pack.z = (unsigned) w8_f16(xpb.x) | (((unsigned) w8_f16(xpb.y)) << 16);\n"
    "    pack.w = (unsigned) w8_f16(xpb.z) | (((unsigned) w8_f16(xpb.w)) << 16);\n"
    "    *(uint4 *) &sxf[b][tkl * W8_CH + xoff] = pack;\n"
    "    pack2.x = (unsigned) w8_f16(xpc.x) | (((unsigned) w8_f16(xpc.y)) << 16);\n"
    "    pack2.y = (unsigned) w8_f16(xpc.z) | (((unsigned) w8_f16(xpc.w)) << 16);\n"
    "    pack2.z = (unsigned) w8_f16(xpd.x) | (((unsigned) w8_f16(xpd.y)) << 16);\n"
    "    pack2.w = (unsigned) w8_f16(xpd.z) | (((unsigned) w8_f16(xpd.w)) << 16);\n"
    "    *(uint4 *) &sxf[b][(tkl + 4) * W8_CH + xoff] = pack2;\n"
    "  };\n"
    "\n"
    "  // chunk c computing on (x0, x1) while chunk nc's x prefetches into (n0, n1)\n"
    "  auto w8_chunk = [&](int c, int cb) {\n"
    "    const int slot = c % W8_ST;\n"
    "    // 8.76 ordering: wait for chunk c, barrier, compute it, barrier, then issue\n"
    "    // chunk c + ST into the freed stage and commit.  The trailing barrier is\n"
    "    // what guarantees no thread is still reading the stage being overwritten.\n"
    "    if (c + W8_ST <= nloc) w8_wait<W8_ST - 1>();\n"
    "    else w8_wait<0>();\n"
    "    __syncthreads();\n"
    "    w8_putx(cb, c);\n"
    "    if (c + 1 < nloc) w8_prefx(c + 1);\n"
    "    __syncthreads();\n"
    "\n"
    "    // per group g in this chunk (16 groups): one mma m16n8k16 over the 16-value\n"
    "    // window.\n"
    "    #pragma unroll\n"
    "    for (int g = 0; g < 16; ++g) {\n"
    "      const int gi = ((c_lo + c) << 4) + g;  // global group index\n"
    "      if (gi >= groups) break;\n"
    "      const int r0 = warp * 16 + g4;\n"
    "      const int r1 = r0 + 8;\n"
    "      // the lane's two code bytes in the group: device positions 2*t4, 2*t4+1\n"
    "      const unsigned short pair =\n"
    "          *(const unsigned short *) (&scode[slot][r0 * W8_CB + g * 8 + 2 * t4]);\n"
    "      const unsigned scb = sscale[slot][r0 * W8_SC + g];\n"
    "      const unsigned w0 = w8_byte_f16x2(pair & 0xffu);\n"
    "      const unsigned w1 = w8_byte_f16x2(pair >> 8);\n"
    "      const unsigned sc2 = s_tab[scb];\n"
    "      unsigned a0, a2;\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a0) : \"r\"(w0), \"r\"(sc2));\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a2) : \"r\"(w1), \"r\"(sc2));\n"
    "\n"
    "      const unsigned short pair1 =\n"
    "          *(const unsigned short *) (&scode[slot][r1 * W8_CB + g * 8 + 2 * t4]);\n"
    "      const unsigned scb1 = sscale[slot][r1 * W8_SC + g];\n"
    "      const unsigned u0 = w8_byte_f16x2(pair1 & 0xffu);\n"
    "      const unsigned u1 = w8_byte_f16x2(pair1 >> 8);\n"
    "      const unsigned sc2b = s_tab[scb1];\n"
    "      unsigned a1, a3;\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a1) : \"r\"(u0), \"r\"(sc2b));\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a3) : \"r\"(u1), \"r\"(sc2b));\n"
    "\n"
    "      // activation: this lane's two f16x2 pairs of the group from shared\n"
    "      // (token column g4; all eight columns are live here)\n"
    "      const unsigned short * xr = &sxf[cb][g4 * W8_CH + g * 16];\n"
    "      const unsigned b0 = *(const unsigned *) (xr + 2 * t4);\n"
    "      const unsigned b1 = *(const unsigned *) (xr + 8 + 2 * t4);\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
    "                   : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n"
    "    }\n"
    "    __syncthreads();\n"
    "    const int cnext = c + W8_ST;\n"
    "    if (cnext < nloc) w8_stage(cnext, cnext % W8_ST);\n"
    "    else w8_commit();                         // positional group count stays ST ahead\n"
    "  };\n"
    "\n"
    "  if (nloc > 0) w8_prefx(0);\n"
    "  for (int c = 0; c < nloc; ++c) w8_chunk(c, c & 1);\n"
    "  w8_wait<0>();\n"
    "\n"
    "  // epilogue: D fragment layout for m16n8k16: lane (g4, t4) holds\n"
    "  //   d0 = D[row g4][col 2t4], d1 = D[row g4][col 2t4+1]\n"
    "  //   d2 = D[row g4+8][col 2t4], d3 = D[row g4+8][col 2t4+1]\n"
    "  const int row0 = first + warp * 16 + g4;\n"
    "  const int row1 = row0 + 8;\n"
    "  // token columns 0..7: pair tok0 = 2*t4 (t4 = 0..3); column pairs are (0,1)..(6,7)\n"
    "  const int tok0 = 2 * t4;\n"
    "  float * const ya8 = (tok0 == 0) ? y0 : (tok0 == 2) ? y2 : (tok0 == 4) ? y4 : y6;\n"
    "  float * const yb8 = (tok0 == 0) ? y1 : (tok0 == 2) ? y3 : (tok0 == 4) ? y5 : y7;\n"
    "  if (ks == 1) {\n"
    "    // unsplit epilogue: no partials, no tickets\n"
    "    if (row0 < rows) {\n"
    "      ya8[row0] = d0 * ts;\n"
    "      yb8[row0] = d1 * ts;\n"
    "    }\n"
    "    if (row1 < rows) {\n"
    "      ya8[row1] = d2 * ts;\n"
    "      yb8[row1] = d3 * ts;\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "\n"
    "  // split-K epilogue. partial is laid out [slice][lane][row] so a slice's\n"
    "  // eight token columns are separate contiguous runs (coalesced 4-byte stores).\n"
    "  const long long pstride = (long long) rows * 8;\n"
    "  {\n"
    "    float * pa = partial + (long long) slice * pstride + (long long) tok0 * rows;\n"
    "    float * pb = pa + rows;\n"
    "    if (row0 < rows) {\n"
    "      pa[row0] = d0;\n"
    "      pb[row0] = d1;\n"
    "    }\n"
    "    if (row1 < rows) {\n"
    "      pa[row1] = d2;\n"
    "      pb[row1] = d3;\n"
    "    }\n"
    "  }\n"
    "  // Publish this slice's partials, then take the tile's ticket. The last slice\n"
    "  // to arrive sums slices 0..ks-1 in K order (each slice's accumulators are the\n"
    "  // f32 mma accumulators, so adding them in slice order reproduces the unsplit\n"
    "  // K order) and writes * ts into the real outputs.\n"
    "  __shared__ int w8_last;\n"
    "  __syncthreads();\n"
    "  if (tid == 0) {\n"
    "    __threadfence();                        // publish this slice's partials (device scope)\n"
    "    w8_last = (atomicAdd(tickets + tile, 1) == ks - 1) ? 1 : 0;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (w8_last) {\n"
    "    __threadfence();                        // acquire the other slices' partials\n"
    "  }\n"
    "  if (w8_last) {\n"
    "    {\n"
    "      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "      for (int s = 0; s < ks; ++s) {\n"
    "        const float * pa = partial + (long long) s * pstride + (long long) tok0 * rows;\n"
    "        const float * pb = pa + rows;\n"
    "        if (row0 < rows) {\n"
    "          acc0 += __ldcg(pa + row0);\n"
    "          acc1 += __ldcg(pb + row0);\n"
    "        }\n"
    "        if (row1 < rows) {\n"
    "          acc2 += __ldcg(pa + row1);\n"
    "          acc3 += __ldcg(pb + row1);\n"
    "        }\n"
    "      }\n"
    "      if (row0 < rows) {\n"
    "        ya8[row0] = acc0 * ts;\n"
    "        yb8[row0] = acc1 * ts;\n"
    "      }\n"
    "      if (row1 < rows) {\n"
    "        ya8[row1] = acc2 * ts;\n"
    "        yb8[row1] = acc3 * ts;\n"
    "      }\n"
    "    }\n"
    "    if (tid == 0) tickets[tile] = 0;          // reusable workspace (after our reads)\n"
    "  }\n"
    "}\n"
    "\n";


// --- P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64, geometry E) ---
static const char * BI_P64_SRC =
    "// gemm_nvfp4_p64: the wide-chunk (64 token) tensor-core W4A16 weight kernel\n"
    "// for prefill chunk 8 -> 64 (P1).  Geometry E of STUDY.md 2026-12-28 07:55.\n"
    "//\n"
    "// Slice: 18.51 GB of NVFP4 weights a chunk-64 chunk (68 layers x 272.2 MB) +\n"
    "// 756.7 MB head.  The 8.84 kernel (RS=64, NT=2 = 16 tokens a block, grid\n"
    "// (row tile, token tile)) did 4 weight passes a chunk (measured 396.5 us on\n"
    "// the 74.76 MB ffn shape, 99.3 us at 8 tokens; 98 ms of weights) and read f32\n"
    "// x from every row-tile block (532 MB a call, ~7x the weight bytes).  One\n"
    "// weight pass at 755 GB/s is 25.5 ms a chunk (floor 10.8 ms at 1.79 TB/s);\n"
    "// 600 tok/s (107 ms) needs weights <= 25 ms and attention <= 40 ms.\n"
    "//\n"
    "// Geometry E (basalt window_gemm_nvfp4.cu:26-54 nvfp4_wide(nt): RS=128,\n"
    "// MW=2, CH=256, ST=4, NT, CS=2; window_gemm.cuh:300-334 per-warp column\n"
    "// base / acc[MW][NT][4] / ks split; cutlass examples/79_blackwell_geforce_gemm\n"
    "// block-scaled NVFP4; vLLM Marlin fp4; llama.cpp mmvq.cu LUT decode):\n"
    "//   * block: 128 rows (8 m-warps of 16 rows) x CS=2 column halves = 16 warps\n"
    "//     = 512 threads; grid (ceil(rows/128), 1) -- ALL tokens (<= 64) in one\n"
    "//     block, so each row tile's codes and scales are read ONCE per call.\n"
    "//   * warp w: wm = w & 7 -> rows wm*16..wm*16+15 (MW=1 m-tile),\n"
    "//     wc = w >> 3 -> token base ct0 = wc*32, NT = 4 n-tiles of 8 tokens.\n"
    "//     16 warps/SM (1 block: 71,680 B dynamic smem > 50 KB on sm_120's 100 KB\n"
    "//     cap) -- the extra warps over the 8.84 kernel's 8 warps/SM are the point\n"
    "//     of 512 threads at MW=1 (acc[4][4] = 16 f32 a thread).\n"
    "//   * weight ring: CH=128 (8 groups of 16), ST=4: stage = 128 rows x (64 B\n"
    "//     codes + 8 B scales) = 9,216 B -> 36,864 B.  cp.async.cg 16 B codes\n"
    "//     (512 pieces = 1 copy a thread), cp.async.ca 8 B scale rows (128\n"
    "//     threads), wait_group<ST-1> + syncthreads, issue c+ST after compute.\n"
    "//   * activations: x is f16 [tokens][cols] (converted once per call from\n"
    "//     f32 by p64_cvt_x with raw PTX cvt.rn.f16.f32 -- bit-identical to the\n"
    "//     shipped w4a16 w4_f16), staged per chunk as 64 x 128 f16 = 16,384 B\n"
    "//     into a double-buffered shared tile sxf[2][64*128]: 512 threads x 2\n"
    "//     pieces of 8 f16 (one 16-byte load + store each) into parity (c&1) and\n"
    "//     consumed via the same lane (g4, t4) convention as 8.84:\n"
    "//     b0 = sxf[col][g*16 + 2*t4], b1 = +8.  The staging happens for c+1 at the\n"
    "//     top of chunk c, ordered by the next syncthreads.  Chunk 0 is staged in\n"
    "//     the prologue (never left to the uninitialised tile).\n"
    "//   * epilogue: d[t][0..3] x ts into y[token][row], same fragment layout as\n"
    "//     8.84 (d[t][0] = row g4, col 2t4; [1] = +1; [2] = row g4+8; [3] = +1).\n"
    "//   * tail: tokens < 64 and cols % 128 != 0 guarded (zero-fill codes/scales\n"
    "//     with cp.async src-size 0, x zero, group loop breaks at gi >= groups,\n"
    "//     epilogue skips col >= tokens / row >= rows).\n"
    "//\n"
    "// Parity: each output column is the same K-sum of the same f16 products\n"
    "// (same LUT decode, same mma m16n8k16 f16 f32, same group order 0..groups-1)\n"
    "// as the shipped 8.82 gemm_nvfp4_w4a16, which the 8.84 gate compared at\n"
    "// 5.67e-5 (bound 0.05); the only change is which warp owns a tile.\n"
    "//\n"
    "// v3 (P1a-2): bank-conflict padding + hardware scale convert + hoisted x loads.\n"
    "// v2's 242.1 us (64 tok) / 232.8 us (8 tok) on the 74.76 MB ffn shape was\n"
    "// 309 GB/s, not DRAM-bound: (a) the B-fragment reads (8 token rows a warp, same\n"
    "// k) all hit the same bank with the 128-half x row, an 8-way conflict on 64 LDS\n"
    "// a thread a chunk; (b) the A-fragment pair reads (code row stride 64 B)\n"
    "// conflicted 4-way on the 16-bit pair loads; (c) the scale LUT was 2 more\n"
    "// random-address LDS a group; (d) the x tile was loaded and stored at the top\n"
    "// of a chunk with a barrier right after, exposing the DRAM latency of every\n"
    "// chunk.  v3: x tile row stride P64_HS = 136 halves (B-fragment bank =\n"
    "// (4*token + t4), 32 distinct banks), shared code row stride P64_CB = 80 B\n"
    "// (64 B codes + 16 B pad: pair bank = 20*g4 + t4/2 + 2*g, conflict-free, and\n"
    "// 16-byte aligned for cp.async; the global chunk stride stays P64_GB = 64 B),\n"
    "// the scale is one\n"
    "// cvt.rn.f16x2.e4m3x2 instead of the LUT, and x(c+1) is loaded into registers\n"
    "// at the top of chunk c and stored after the mma loop (the next chunk's single\n"
    "// syncthreads orders it).  The arithmetic is unchanged (finite e4m3 values are\n"
    "// exact in f16); diag: 111.1 us at 64 tokens (673 GB/s), 98.1 us at 8\n"
    "// (762 GB/s), 2.18x v2.\n"
    "//\n"
    "// Name hygiene: this source is concatenated into the shim TU (bi_src_parts),\n"
    "// where the earlier kernels already declare `smem` / `dynsm`; the dynamic\n"
    "// shared block here is p64_smem / p64_tok so the concatenated TU compiles.\n"
    "\n"
    "#define P64_RS 128              // rows a block\n"
    "#define P64_CH 128              // k values a chunk (8 groups of 16)\n"
    "#define P64_ST 5                // weight ring slots (5 slots, depth 3)\n"
    "#define P64_PF 3                // weight prefetch depth (chunks ahead)\n"
    "#define P64_GB (P64_CH / 2)     // global chunk stride: 64 B of codes\n"
    "#define P64_CB 80               // shared code row stride: 64 B + 16 B bank pad\n"
    "#define P64_HS 136              // x tile row stride: 128 f16 + 8 pad halves\n"
    "#define P64_SC (P64_CH / 16)    // 8 scale bytes a row a chunk\n"
    "#define P64_NT 4                // token tiles of 8 a warp (CS=2 -> 64 tokens)\n"
    "#define P64_THREADS 512\n"
    "#define P64_SMEM 92160          // 5*128*80 codes + 5*128*8 scales + 2*64*136*2 x + 1024 c_tab\n"
    "\n"
    "__device__ __forceinline__ void p64_cp16(unsigned smem, const void * gmem, bool live) {\n"
    "  if (live) asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  else asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, 0;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "}\n"
    "__device__ __forceinline__ void p64_cp8(unsigned smem, const void * gmem, bool live) {\n"
    "  if (live) asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "  else asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8, 0;\\n\" ::\"r\"(smem), \"l\"(gmem));\n"
    "}\n"
    "__device__ __forceinline__ void p64_commit(void) {\n"
    "  asm volatile(\"cp.async.commit_group;\\n\" ::);\n"
    "}\n"
    "template <int N>\n"
    "__device__ __forceinline__ void p64_wait(void) {\n"
    "  asm volatile(\"cp.async.wait_group %0;\\n\" ::\"n\"(N));\n"
    "}\n"
    "\n"
    "// E4M3 scale byte -> f16x2 (both halves), the exact hardware convert\n"
    "// (cvt.rn.f16x2.e4m3x2, sm_89+): finite e4m3 values are exact in f16, so this\n"
    "// is the same value as p64_sc_entry's LUT entry.\n"
    "__device__ __forceinline__ unsigned p64_scale_f16x2(unsigned b) {\n"
    "  unsigned d;\n"
    "  asm(\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(d) : \"h\"((unsigned short) (b | (b << 8))));\n"
    "  // The shipped LUT (w4_sc_table_entry) maps e4m3 NaN (0x7F, 0xFF) to +-480.0, not NaN;\n"
    "  // the gate compares against that kernel, so keep its value for those two bytes.\n"
    "  if ((b & 0x7Fu) == 0x7Fu) {\n"
    "    d = (b & 0x80u) ? 0xDF80DF80u : 0x5F805F80u;\n"
    "  }\n"
    "  return d;\n"
    "}\n"
    "\n"
    "// The 8.81 shared LUTs (bit-identical to the branchless 8.78 decoders).\n"
    "__device__ __forceinline__ unsigned p64_sc_entry(unsigned b);\n"
    "__device__ __forceinline__ unsigned p64_byte_entry(unsigned b);\n"
    "\n"
    "// f32 [n] -> f16 [n], the same cvt.rn.f16.f32 the shipped w4a16 kernel uses\n"
    "// (bit-identical).  256 threads, 8 values a thread (two float4 loads -> one\n"
    "// 16-byte store of 8 f16), grid ceil(n / 2048).\n"
    "extern \"C\" __global__ __launch_bounds__(256) void p64_cvt_x(\n"
    "    const float * __restrict__ x, unsigned short * __restrict__ xh, int n) {\n"
    "  const int base = (blockIdx.x * 256 + threadIdx.x) * 8;\n"
    "  if (base >= n) return;\n"
    "  float v[8];\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < 8; ++i) v[i] = 0.0f;\n"
    "  if (base + 8 <= n) {\n"
    "    const float4 a = *(const float4 *) (x + base);\n"
    "    const float4 b = *(const float4 *) (x + base + 4);\n"
    "    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;\n"
    "    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;\n"
    "  } else {\n"
    "    for (int i = 0; i < 8; ++i) if (base + i < n) v[i] = x[base + i];\n"
    "  }\n"
    "  unsigned short h[8];\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < 8; ++i) asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h[i]) : \"f\"(v[i]));\n"
    "  if (base + 8 <= n) {\n"
    "    uint4 pack;\n"
    "    pack.x = (unsigned) h[0] | ((unsigned) h[1] << 16);\n"
    "    pack.y = (unsigned) h[2] | ((unsigned) h[3] << 16);\n"
    "    pack.z = (unsigned) h[4] | ((unsigned) h[5] << 16);\n"
    "    pack.w = (unsigned) h[6] | ((unsigned) h[7] << 16);\n"
    "    *(uint4 *) (xh + base) = pack;\n"
    "  } else {\n"
    "    for (int i = 0; i < 8 && base + i < n; ++i) xh[base + i] = h[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(P64_THREADS, 1) void gemm_nvfp4_p64(\n"
    "    const unsigned char * __restrict__ codes,\n"
    "    const unsigned char * __restrict__ scales,\n"
    "    const unsigned short * __restrict__ x,   // [tokens][cols] f16, row-major\n"
    "    float * __restrict__ y,                   // [tokens][rows] f32, row-major\n"
    "    int rows, int cols, float ts, int tokens,\n"
    "    int ks, float * __restrict__ partial, int * __restrict__ tickets) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;              // 0..15\n"
    "  const int lane = tid & 31;\n"
    "  const int g4 = lane >> 2;               // 0..7: token column of the mma tile\n"
    "  const int t4 = lane & 3;                // 0..3: k-pair index\n"
    "  const int wm = warp & 7;                // 0..7: m-tile of 16 rows\n"
    "  const int wc = warp >> 3;               // 0..1: column half (32 tokens)\n"
    "  const int ct0 = wc * P64_NT * 8;        // this warp's first token column\n"
    "\n"
    "  // split-K (8.80's decode technique on this kernel): the grid is\n"
    "  // tiles * ks blocks; blockIdx.x is tile-major so neighbouring blocks share\n"
    "  // a row tile's codes in L2.  A slice owns the chunk range [c_lo, c_hi).\n"
    "  const int tiles = (rows + P64_RS - 1) / P64_RS;\n"
    "  const int tile = blockIdx.x % tiles;    // row tile (all tokens in this block)\n"
    "  const int slice = blockIdx.x / tiles;   // K slice, 0..ks-1\n"
    "  const int first = tile * P64_RS;\n"
    "  const int groups = cols >> 4;\n"
    "  const int nchunk = (groups + 7) >> 3;   // ceil(groups / 8)\n"
    "  const int cps = (nchunk + ks - 1) / ks; // chunks a slice\n"
    "  const int c_lo = slice * cps;\n"
    "  const int c_hi = (c_lo + cps < nchunk) ? c_lo + cps : nchunk;\n"
    "  // the chunk loop runs local index lc = 0 cp_count-1 over global chunk\n"
    "  // c = c_lo + lc; the staging offsets and the ring slot still use c.\n"
    "\n"
    "  // dynamic smem: [codes ST][scales ST][x f16 2][c_tab 256]\n"
    "  extern __shared__ __align__(16) unsigned char p64_smem[];\n"
    "  unsigned char * scode = p64_smem;                             // ST * 128 * 80\n"
    "  unsigned char * sscale = scode + P64_ST * P64_RS * P64_CB;    // ST * 128 * 8\n"
    "  unsigned short * sxf = (unsigned short *) (sscale + P64_ST * P64_RS * P64_SC);\n"
    "  unsigned * c_tab = (unsigned *) (sxf + 2 * 64 * P64_HS);      // 256 code-pair LUT\n"
    "\n"
    "  // the code-pair LUT: 256 entries, one a thread, before the barrier.\n"
    "  if (tid < 256) c_tab[tid] = p64_byte_entry(tid);\n"
    "  __syncthreads();\n"
    "\n"
    "  // ---- weight ring: 128 rows x 64 B codes (512 x 16 B = one copy a thread)\n"
    "  // and 128 rows x 8 B scales (128 x 8 B = the first 128 threads). --------\n"
    "  auto p64_stage = [&](int c, int slot) {\n"
    "    const int r = tid >> 2;                 // 0..127 rows\n"
    "    const int q = tid & 3;                  // 0..3 16-byte pieces\n"
    "    const int row = first + r;\n"
    "    const long long off = (long long) c * P64_GB + (long long) (q << 4);\n"
    "    const long long halfcols = (long long) (cols >> 1);\n"
    "    const bool live = (row < rows) && (off + 16 <= halfcols);\n"
    "    const unsigned char * src = codes + (long long) (live ? row : 0) * halfcols + (live ? off : 0);\n"
    "    const unsigned dst = (unsigned) __cvta_generic_to_shared(scode + slot * (P64_RS * P64_CB) + r * P64_CB + (q << 4));\n"
    "    p64_cp16(dst, src, live);\n"
    "    if (tid < P64_RS) {                     // 128 rows x 8 B = one cp.async.8 a row\n"
    "      const int rs = tid;\n"
    "      const int srow = first + rs;\n"
    "      const long long goff = (long long) c * P64_SC;\n"
    "      const bool slive = (srow < rows) && (goff + 8 <= (long long) groups);\n"
    "      const unsigned char * ssrc = scales + (long long) (slive ? srow : 0) * groups + (slive ? goff : 0);\n"
    "      const unsigned sdst = (unsigned) __cvta_generic_to_shared(sscale + slot * (P64_RS * P64_SC) + rs * P64_SC);\n"
    "      p64_cp8(sdst, ssrc, slive);\n"
    "    }\n"
    "    p64_commit();\n"
    "  };\n"
    "\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < P64_PF; ++i) {\n"
    "    const int c = c_lo + i;\n"
    "    if (c < c_hi) p64_stage(c, i);\n"
    "    else p64_commit();\n"
    "  }\n"
    "\n"
    "  // ---- activations: this chunk's f16 tile (64 tokens x 128 k = 16,384 B),\n"
    "  // staged from the f16 x as 1024 pieces of 16 B (8 f16): token = p >> 4,\n"
    "  // piece q = p & 15; 512 threads x 2 pieces.  Row stride P64_HS = 136 halves:\n"
    "  // the B-fragment read of lane (g4, t4) hits bank (4*col + t4) mod 32, so the\n"
    "  // 8 token rows of a warp are 32 distinct banks.\n"
    "  auto p64_loadx = [&](int c, uint4 * v) {\n"
    "    const int kb = c * P64_CH;\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 2; ++k) {\n"
    "      const int p = tid + k * P64_THREADS;   // 0..1023\n"
    "      const int tk = p >> 4;                 // 0..63 token\n"
    "      const int q = p & 15;                  // 0..15 piece of 8 f16 (16 B)\n"
    "      const int ko = kb + q * 8;\n"
    "      uint4 w = make_uint4(0, 0, 0, 0);\n"
    "      if (tk < tokens && ko + 8 <= cols) {\n"
    "        w = *(const uint4 *) (x + (long long) tk * cols + ko);\n"
    "      } else if (tk < tokens && ko < cols) {\n"
    "        const unsigned short * xp = x + (long long) tk * cols;\n"
    "        unsigned short * hp = (unsigned short *) &w;\n"
    "        for (int j = 0; j < 8; ++j) if (ko + j < cols) hp[j] = xp[ko + j];\n"
    "      }\n"
    "      v[k] = w;\n"
    "    }\n"
    "  };\n"
    "  auto p64_storex = [&](int parity, const uint4 * v) {\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 2; ++k) {\n"
    "      const int p = tid + k * P64_THREADS;\n"
    "      const int tk = p >> 4;\n"
    "      const int q = p & 15;\n"
    "      *(uint4 *) (sxf + parity * (64 * P64_HS) + tk * P64_HS + q * 8) = v[k];\n"
    "    }\n"
    "  };\n"
    "\n"
    "  // chunk 0 activation tile (the weight prologue staged only weights).\n"
    "  {\n"
    "    uint4 v0[2];\n"
    "    p64_loadx(c_lo, v0);\n"
    "    p64_storex(0, v0);\n"
    "  }\n"
    "\n"
    "  float d[P64_NT][4];\n"
    "  #pragma unroll\n"
    "  for (int t = 0; t < P64_NT; ++t) {\n"
    "    d[t][0] = d[t][1] = d[t][2] = d[t][3] = 0.0f;\n"
    "  }\n"
    "\n"
    "  // chunk c computes on x parity (c&1).  x(c+1) is loaded into registers at\n"
    "  // the top of chunk c and stored to the other parity after the mma loop, so\n"
    "  // its DRAM latency hides behind the compute; the top-of-chunk syncthreads of\n"
    "  // chunk c+1 makes the stores visible, so there is one barrier a chunk.  The\n"
    "  // 5-slot weight ring delays the stage of chunk c+PF to the end of chunk c:\n"
    "  // its slot (c+PF)%5 differs from the slot being read (c%5) and was last read\n"
    "  // three chunks ago, so no barrier is needed between the reads and the stage.\n"
    "  auto p64_chunk = [&](int lc) {\n"
    "    const int c = c_lo + lc;                // global chunk\n"
    "    const int slot = lc % P64_ST;           // ring slot over this slice's chunks\n"
    "    const int parity = lc & 1;\n"
    "    p64_wait<P64_PF - 1>();\n"
    "    __syncthreads();\n"
    "    const bool hasx = (lc + 1 < (c_hi - c_lo));\n"
    "    uint4 xn[2];\n"
    "    if (hasx) p64_loadx(c + 1, xn);\n"
    "\n"
    "    const unsigned char * sc = scode + slot * (P64_RS * P64_CB);\n"
    "    const unsigned char * ss = sscale + slot * (P64_RS * P64_SC);\n"
    "    const int r0 = wm * 16 + g4;\n"
    "    const int r1 = r0 + 8;\n"
    "    #pragma unroll\n"
    "    for (int g = 0; g < P64_CH / 16; ++g) {   // 8 groups\n"
    "      const int gi = (c << 3) + g;\n"
    "      if (gi >= groups) break;\n"
    "      // weight fragment (A, one m-tile): rows g4, g4+8 at k 2t4, 2t4+1, 8+2t4, 8+2t4+1\n"
    "      const unsigned short pair0 = *(const unsigned short *) (&sc[r0 * P64_CB + g * 8 + 2 * t4]);\n"
    "      const unsigned scb0 = ss[r0 * P64_SC + g];\n"
    "      const unsigned w0 = c_tab[pair0 & 0xffu];\n"
    "      const unsigned w1 = c_tab[pair0 >> 8];\n"
    "      const unsigned sc20 = p64_scale_f16x2(scb0);\n"
    "      unsigned a0, a2;\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a0) : \"r\"(w0), \"r\"(sc20));\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a2) : \"r\"(w1), \"r\"(sc20));\n"
    "      const unsigned short pair1 = *(const unsigned short *) (&sc[r1 * P64_CB + g * 8 + 2 * t4]);\n"
    "      const unsigned scb1 = ss[r1 * P64_SC + g];\n"
    "      const unsigned u0 = c_tab[pair1 & 0xffu];\n"
    "      const unsigned u1 = c_tab[pair1 >> 8];\n"
    "      const unsigned sc21 = p64_scale_f16x2(scb1);\n"
    "      unsigned a1, a3;\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a1) : \"r\"(u0), \"r\"(sc21));\n"
    "      asm(\"mul.f16x2 %0, %1, %2;\" : \"=r\"(a3) : \"r\"(u1), \"r\"(sc21));\n"
    "\n"
    "      // NT token tiles: the same A fragment, NT B fragments (shared f16)\n"
    "      #pragma unroll\n"
    "      for (int t = 0; t < P64_NT; ++t) {\n"
    "        const int col = ct0 + t * 8 + g4;\n"
    "        const int kl = g * 16;\n"
    "        const unsigned short * xr = sxf + parity * (64 * P64_HS) + col * P64_HS;\n"
    "        const unsigned b0 = *(const unsigned *) (xr + kl + 2 * t4);\n"
    "        const unsigned b1 = *(const unsigned *) (xr + kl + 8 + 2 * t4);\n"
    "        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                     : \"+f\"(d[t][0]), \"+f\"(d[t][1]), \"+f\"(d[t][2]), \"+f\"(d[t][3])\n"
    "                     : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n"
    "      }\n"
    "    }\n"
    "    if (hasx) p64_storex(parity ^ 1, xn);\n"
    "    const int cnext = c + P64_PF;\n"
    "    if (cnext < c_hi) p64_stage(cnext, (lc + P64_PF) % P64_ST);\n"
    "    else p64_commit();\n"
    "  };\n"
    "\n"
    "  const int ns = c_hi - c_lo;\n"
    "  for (int lc = 0; lc < ns; ++lc) p64_chunk(lc);\n"
    "  p64_wait<0>();\n"
    "\n"
    "  // epilogue: D fragment layout for m16n8k16 exactly as 8.84:\n"
    "  //   d[t][0] = D[row g4][col 2t4],   d[t][1] = D[row g4][col 2t4+1]\n"
    "  //   d[t][2] = D[row g4+8][col 2t4], d[t][3] = D[row g4+8][col 2t4+1]\n"
    "  // token column = ct0 + t*8 + 2*t4 (+1) of this block's token range.\n"
    "  const int row0 = first + wm * 16 + g4;\n"
    "  const int row1 = row0 + 8;\n"
    "  if (ks == 1) {\n"
    "    // shipped path (byte-for-byte the 8.86d epilogue)\n"
    "    #pragma unroll\n"
    "    for (int t = 0; t < P64_NT; ++t) {\n"
    "      const int col0 = ct0 + t * 8 + 2 * t4;\n"
    "      const int col1 = col0 + 1;\n"
    "      if (row0 < rows) {\n"
    "        if (col0 < tokens) y[(long long) col0 * rows + row0] = d[t][0] * ts;\n"
    "        if (col1 < tokens) y[(long long) col1 * rows + row0] = d[t][1] * ts;\n"
    "      }\n"
    "      if (row1 < rows) {\n"
    "        if (col0 < tokens) y[(long long) col0 * rows + row1] = d[t][2] * ts;\n"
    "        if (col1 < tokens) y[(long long) col1 * rows + row1] = d[t][3] * ts;\n"
    "      }\n"
    "    }\n"
    "  } else {\n"
    "    // split-K: this slice's f32 accumulators go to partial[slice][token][row];\n"
    "    // the last slice of the tile sums slices 0..ks-1 in order (basalt\n"
    "    // window_gemm.cuh:473-540 protocol: __syncthreads publish, threadfence,\n"
    "    // one atomicAdd ticket, the last slice reads the partials with __ldcg and\n"
    "    // resets the ticket for reuse).\n"
    "    // Layout: partial[tile][slice][token][row - tile*128]; tile-local 128-row\n"
    "    // stride, so the workspace is tiles*ks*tokens*128 f32 (11.1 MB for the\n"
    "    // 68-tile qgkv shape) rather than the rows-strided matrix (757.6 MB).\n"
    "    const long long ptile = (long long) tile * ks * tokens * P64_RS;\n"
    "    const int lr0 = row0 - first;\n"
    "    const int lr1 = row1 - first;\n"
    "    #pragma unroll\n"
    "    for (int t = 0; t < P64_NT; ++t) {\n"
    "      const int col0 = ct0 + t * 8 + 2 * t4;\n"
    "      const int col1 = col0 + 1;\n"
    "      if (row0 < rows) {\n"
    "        if (col0 < tokens) partial[ptile + ((long long) slice * tokens + col0) * P64_RS + lr0] = d[t][0];\n"
    "        if (col1 < tokens) partial[ptile + ((long long) slice * tokens + col1) * P64_RS + lr0] = d[t][1];\n"
    "      }\n"
    "      if (row1 < rows) {\n"
    "        if (col0 < tokens) partial[ptile + ((long long) slice * tokens + col0) * P64_RS + lr1] = d[t][2];\n"
    "        if (col1 < tokens) partial[ptile + ((long long) slice * tokens + col1) * P64_RS + lr1] = d[t][3];\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "    __threadfence();\n"
    "    __shared__ int p64_last;\n"
    "    if (tid == 0) {\n"
    "      // device-scope acquire-release ticket, as basalt's __NV_ATOMIC_ACQ_REL\n"
    "      const int old = atomicAdd(tickets + tile, 1);\n"
    "      p64_last = (old == ks - 1) ? 1 : 0;\n"
    "    }\n"
    "    __syncthreads();\n"
    "    if (p64_last) {\n"
    "      // The last slice's own d holds its partial (also written above), so the\n"
    "      // slice-ordered sum starts from zero -- basalt clears acc here too\n"
    "      // (window_gemm.cuh:511).  Adding onto the live d would double count the\n"
    "      // last slice.\n"
    "      #pragma unroll\n"
    "      for (int t = 0; t < P64_NT; ++t) {\n"
    "        d[t][0] = 0.0f; d[t][1] = 0.0f; d[t][2] = 0.0f; d[t][3] = 0.0f;\n"
    "      }\n"
    "      for (int k = 0; k < ks; ++k) {\n"
    "        const float * bk = partial + ptile + (long long) k * tokens * P64_RS;\n"
    "        #pragma unroll\n"
    "        for (int t = 0; t < P64_NT; ++t) {\n"
    "          const int col0 = ct0 + t * 8 + 2 * t4;\n"
    "          const int col1 = col0 + 1;\n"
    "          if (row0 < rows) {\n"
    "            if (col0 < tokens) d[t][0] += __ldcg(bk + (long long) col0 * P64_RS + lr0);\n"
    "            if (col1 < tokens) d[t][1] += __ldcg(bk + (long long) col1 * P64_RS + lr0);\n"
    "          }\n"
    "          if (row1 < rows) {\n"
    "            if (col0 < tokens) d[t][2] += __ldcg(bk + (long long) col0 * P64_RS + lr1);\n"
    "            if (col1 < tokens) d[t][3] += __ldcg(bk + (long long) col1 * P64_RS + lr1);\n"
    "          }\n"
    "        }\n"
    "      }\n"
    "      if (tid == 0) tickets[tile] = 0;\n"
    "      #pragma unroll\n"
    "      for (int t = 0; t < P64_NT; ++t) {\n"
    "        const int col0 = ct0 + t * 8 + 2 * t4;\n"
    "        const int col1 = col0 + 1;\n"
    "        if (row0 < rows) {\n"
    "          if (col0 < tokens) y[(long long) col0 * rows + row0] = d[t][0] * ts;\n"
    "          if (col1 < tokens) y[(long long) col1 * rows + row0] = d[t][1] * ts;\n"
    "        }\n"
    "        if (row1 < rows) {\n"
    "          if (col0 < tokens) y[(long long) col0 * rows + row1] = d[t][2] * ts;\n"
    "          if (col1 < tokens) y[(long long) col1 * rows + row1] = d[t][3] * ts;\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// The 8.81 LUT entries (defined here so this file compiles standalone for the\n"
    "// NVRTC check; in the shim they are the shipped w4_sc_table_entry /\n"
    "// w4_byte_table_entry from BI_W4A16_SRC).\n"
    "__device__ __forceinline__ unsigned p64_e2m1x2_f16x2(unsigned w) {\n"
    "  const unsigned hi = __byte_perm(0x3E3C3800u, 0x46444240u,\n"
    "                                  ((w & 7u) << 4) | (((w >> 4) & 7u) << 12));\n"
    "  const unsigned out = (hi & 0xFF00FF00u);\n"
    "  return out | ((w & 8u) << 12) | ((w & 0x80u) << 24);\n"
    "}\n"
    "__device__ __forceinline__ unsigned p64_e4m3_f16(unsigned char b) {\n"
    "  const unsigned u = (unsigned) b;\n"
    "  const unsigned s = (u & 0x80u) << 8;\n"
    "  const unsigned norm = ((u & 0x7Fu) << 7) + 0x2000u;\n"
    "  const unsigned subhi = __byte_perm(0x1E1C1800u, 0x23222120u, u & 7u);\n"
    "  const unsigned sub = (subhi & 0xFFu) << 8;\n"
    "  const unsigned bits = ((u & 0x78u) != 0u) ? norm : sub;\n"
    "  return bits | s;\n"
    "}\n"
    "__device__ __forceinline__ unsigned p64_sc_entry(unsigned b) {\n"
    "  const unsigned h = p64_e4m3_f16((unsigned char) b) & 0xFFFFu;\n"
    "  return h | (h << 16);\n"
    "}\n"
    "__device__ __forceinline__ unsigned p64_byte_entry(unsigned b) {\n"
    "  return p64_e2m1x2_f16x2(b & 0xFFu);\n"
    "}\n"
    "\n";

// --- contiguous-output attention combine ---
static const char * BI_ATTN_COMBINE_SRC =
    "// Contiguous-output attention combine kernel (P1b): folds the [groups] online-softmax\n"
    "// partials of one (position, head) into out[npos][32][128]; 32 blocks a position,\n"
    "// 128 threads a block (one output dim a thread).  The arithmetic is the shipped\n"
    "// kv_attn_combine fold (max rescale, l-weighted sum, divide by l).\n"
    "//\n"
    "// Standalone for NVRTC (raw PTX only); the shim embeds this same file.\n"
    "\n"
    "extern \"C\" __global__ void kv_attn_combine_p64(const float * __restrict__ part,\n"
    "                                               float * __restrict__ out,\n"
    "                                               long long groups, long long npos) {\n"
    "  const int b = blockIdx.x >> 5;\n"
    "  const int h = blockIdx.x & 31;\n"
    "  if (b >= npos) return;\n"
    "  const int d = threadIdx.x;\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float a = 0.0f;\n"
    "  for (long long g = 0; g < groups; ++g) {\n"
    "    const float * pg = part + (((long long) b * 32 + h) * groups + g) * 130;\n"
    "    const float mg = pg[0];\n"
    "    const float lg = pg[1];\n"
    "    if (lg <= 0.0f) continue;\n"
    "    const float mn = fmaxf(m, mg);\n"
    "    const float c1 = KV_EXP(m - mn);\n"
    "    const float c2 = KV_EXP(mg - mn);\n"
    "    l = l * c1 + lg * c2;\n"
    "    a = a * c1 + pg[2 + d] * c2;\n"
    "    m = mn;\n"
    "  }\n"
    "  out[((long long) b * 32 + h) * 128 + d] = (l == 0.0f) ? 0.0f : (a / l);\n"
    "}\n"
    "\n";


// --- P1b 32-cell prefill attention (kv_attn_partial_h32) ---
static const char * BI_CHUNK64_SRC =
    "// --- chunk-64 (P1): the b8 position slot becomes a flat [64][row] pointer + stride ---\n"
    "// Same arithmetic as the shipped 8-position / 1-position kernels; blockIdx.z is the row.\n"
    "// Standalone for NVRTC (raw PTX only); the shim embeds this same text.\n"
    "\n"
    "extern \"C\" __global__ void res_norm64(const float * __restrict__ src, const float * __restrict__ w,\n"
    "    float * __restrict__ dst, long long woff, long long n, long long rows, float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float total;\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const float * s = src + (long long) row * n;\n"
    "  float * d = dst + (long long) row * n;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = threadIdx.x; i < n; i += blockDim.x) sumsq += s[i] * s[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];\n"
    "    total = t;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float inv = rsqrtf(total / (float) n + eps);\n"
    "  for (int i = threadIdx.x; i < n; i += blockDim.x) {\n"
    "    d[i] = s[i] * inv * (w == 0 ? 1.0f : w[woff + i]);\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void elem_add64(float * __restrict__ x, const float * __restrict__ y,\n"
    "    long long n, long long rows) {\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  float * xr = x + (long long) row * n;\n"
    "  const float * yr = y + (long long) row * n;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) xr[i] += yr[i];\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void elem_silu64(const float * __restrict__ g, const float * __restrict__ u,\n"
    "    float * __restrict__ dst, long long n, long long rows) {\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const float * gr = g + (long long) row * n;\n"
    "  const float * ur = u + (long long) row * n;\n"
    "  float * dr = dst + (long long) row * n;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float v = gr[i];\n"
    "    dr[i] = (v / (1.0f + __expf(-v))) * ur[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_gate64(float * __restrict__ out, const float * __restrict__ src,\n"
    "    long long goff, long long n, long long qrows, long long rows) {\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  float * o = out + (long long) row * n;\n"
    "  const float * s = src + (long long) row * qrows;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n"
    "    const float g = s[goff + i];\n"
    "    o[i] = o[i] * (1.0f / (1.0f + __expf(-g)));\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_copy64(float * __restrict__ dst, long long doff,\n"
    "    const float * __restrict__ src, long long soff, long long n, long long drows,\n"
    "    long long srows, long long rows) {\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  float * d = dst + (long long) row * drows + doff;\n"
    "  const float * s = src + (long long) row * srows + soff;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) d[i] = s[i];\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_qk64(float * __restrict__ q, float * __restrict__ k,\n"
    "    const float * __restrict__ src, long long src_rows, long long koff, long long krows,\n"
    "    float qscale,\n"
    "    const float * __restrict__ cos, const float * __restrict__ sin,\n"
    "    int dim, int nq, int nk, int rope, float eps, int rows) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float inv;\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const int blk = blockIdx.x;\n"
    "  const int isq = blk < nq;\n"
    "  const int h = isq ? blk : (blk - nq);\n"
    "  if (!isq && h >= nk) return;\n"
    "  const float * srow = src + (long long) row * src_rows;\n"
    "  const float * pr = srow + (isq ? 0 : koff) + (long long) h * dim;\n"
    "  float * qd = q + (long long) row * nq * dim + (long long) h * dim;\n"
    "  float * kd = k + (long long) row * krows + (long long) h * dim;\n"
    "  float * dst = isq ? qd : kd;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += pr[i] * pr[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];\n"
    "    inv = rsqrtf(t / (float) dim + eps);\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float sc = inv * (isq ? qscale : 1.0f);\n"
    "  if (rope == 0) {\n"
    "    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = pr[i] * sc;\n"
    "    return;\n"
    "  }\n"
    "  const int half = dim >> 1;\n"
    "  const float * cr = cos + (long long) row * half;\n"
    "  const float * sr = sin + (long long) row * half;\n"
    "  for (int i = threadIdx.x; i < half; i += blockDim.x) {\n"
    "    const float a = pr[i] * sc;\n"
    "    const float b = pr[i + half] * sc;\n"
    "    dst[i] = a * cr[i] - b * sr[i];\n"
    "    dst[i + half] = b * cr[i] + a * sr[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(128) void kv_put_b64(\n"
    "    signed char * __restrict__ cells, float * __restrict__ scales,\n"
    "    const float * __restrict__ kv, long long pos0, long long cap, long long rows, long long fp4) {\n"
    "  if (blockDim.x != 128) return;\n"
    "  const int b = blockIdx.x;\n"
    "  if (b >= rows) return;\n"
    "  __shared__ float tile[512];\n"
    "  __shared__ float red[4];\n"
    "  const int t = threadIdx.x;\n"
    "  const long long pos = pos0 + b;\n"
    "  const long long slot = pos % cap;\n"
    "  const float * kvr = kv + (long long) b * 512;\n"
    "  for (int i = t; i < 512; i += blockDim.x) tile[i] = kvr[i];\n"
    "  __syncthreads();\n"
    "  if (fp4 == 1) { kv4_put_cell(tile, cells, scales, slot, t); return; }\n"
    "  // vibe/attn-prec BLOOD_KV_I16: fmt 2 stores int16 cells (1024 B a position, the\n"
    "  // same 4 f32 scales a position), absmax/32767 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 2) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 32767.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 32767.0f / m) : 0.0f;\n"
    "      q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "      q = fminf(fmaxf(q, -32767.0f), 32767.0f);\n"
    "      ((short *) cells)[slot * 512 + g * KVC_DIM + t] = (short) (int) q;\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  // vibe/kv-fp8 BLOOD_KV_FP8=1: fmt 3 stores E4M3 cells (512 B a position, the same 4 f32\n"
    "  // scales a position), absmax/448 a scale -- the int8 arm below unchanged.\n"
    "  if (fp4 == 3) {\n"
    "    for (int g = 0; g < 4; ++g) {\n"
    "      const float v = tile[g * KVC_DIM + t];\n"
    "      float m = fabsf(v);\n"
    "      for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "      if ((t & 31) == 0) red[t >> 5] = m;\n"
    "      __syncthreads();\n"
    "      m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "      const float s = m / 448.0f;\n"
    "      if (t == 0) scales[slot * 4 + g] = s;\n"
    "      float q = (m > 0.0f) ? (v * 448.0f / m) : 0.0f;\n"
    "      q = fminf(fmaxf(q, -448.0f), 448.0f);\n"
    "      ((unsigned char *) cells)[slot * 512 + g * KVC_DIM + t] = kv8_code(q);\n"
    "      __syncthreads();\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  for (int g = 0; g < 4; ++g) {\n"
    "    const float v = tile[g * 128 + t];\n"
    "    float m = fabsf(v);\n"
    "    for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));\n"
    "    if ((t & 31) == 0) red[t >> 5] = m;\n"
    "    __syncthreads();\n"
    "    m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));\n"
    "    const float s = m / 127.0f;\n"
    "    if (t == 0) scales[slot * 4 + g] = s;\n"
    "    float q = (m > 0.0f) ? (v * 127.0f / m) : 0.0f;\n"
    "    q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);\n"
    "    q = fminf(fmaxf(q, -127.0f), 127.0f);\n"
    "    cells[slot * 512 + g * 128 + t] = (signed char)(int) q;\n"
    "    __syncthreads();\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(128) void kv_snap_b64(\n"
    "    const signed char * __restrict__ cells, const float * __restrict__ scales,\n"
    "    signed char * __restrict__ snap_cells, float * __restrict__ snap_scales,\n"
    "    long long pos0, long long cap, long long rows) {\n"
    "  const int k = blockIdx.x;\n"
    "  if (k >= rows) return;\n"
    "  const int t = threadIdx.x;\n"
    "  const long long slot = (pos0 + k) % cap;\n"
    "  const int base = k * 512 + t * 4;\n"
    "  snap_cells[base + 0] = cells[slot * 512 + t * 4 + 0];\n"
    "  snap_cells[base + 1] = cells[slot * 512 + t * 4 + 1];\n"
    "  snap_cells[base + 2] = cells[slot * 512 + t * 4 + 2];\n"
    "  snap_cells[base + 3] = cells[slot * 512 + t * 4 + 3];\n"
    "  if (t < 4) snap_scales[k * 4 + t] = scales[slot * 4 + t];\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void kv_attn_combine_p64b(const float * __restrict__ part,\n"
    "    float * __restrict__ out, long long groups, long long npos) {\n"
    "  const int b = blockIdx.x >> 5;\n"
    "  const int h = blockIdx.x & 31;\n"
    "  if (b >= npos) return;\n"
    "  const int d = threadIdx.x;\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float a = 0.0f;\n"
    "  for (long long g = 0; g < groups; ++g) {\n"
    "    const float * pg = part + (((long long) b * 32 + h) * groups + g) * 130;\n"
    "    const float mg = pg[0];\n"
    "    const float lg = pg[1];\n"
    "    if (lg <= 0.0f) continue;\n"
    "    const float mn = fmaxf(m, mg);\n"
    "    const float c1 = KV_EXP(m - mn);\n"
    "    const float c2 = KV_EXP(mg - mn);\n"
    "    l = l * c1 + lg * c2;\n"
    "    a = a * c1 + pg[2 + d] * c2;\n"
    "    m = mn;\n"
    "  }\n"
    "  out[((long long) b * 32 + h) * 128 + d] = (l == 0.0f) ? 0.0f : (a / l);\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void copy_flat64(float * __restrict__ dst, long long doff,\n"
    "    const float * __restrict__ src, long long soff, long long n) {\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(512) void loop_mixer_64(\n"
    "    float * __restrict__ r, const float * __restrict__ m,\n"
    "    const float * __restrict__ norm,\n"
    "    const float * __restrict__ mix_a, const float * __restrict__ mix_b,\n"
    "    const float * __restrict__ gamma, const float * __restrict__ gamma_p,\n"
    "    const float * __restrict__ gamma_r,\n"
    "    const float * __restrict__ dkap, const float * __restrict__ dkap_p,\n"
    "    const float * __restrict__ dkap_r,\n"
    "    long long h, long long rank, float amp, float eps, int rows) {\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  float * rr = r + (long long) row * h;\n"
    "  const float * mm = m + (long long) row * h;\n"
    "  const int tid = threadIdx.x;\n"
    "  const int nt = (int) blockDim.x;\n"
    "  __shared__ float sh_mid[32];\n"
    "  __shared__ float sh_red[32];\n"
    "  __shared__ float sh_part[512];\n"
    "\n"
    "  float sm = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sm += mm[i] * mm[i];\n"
    "  sm = loop_block_sum(sm, sh_red, tid, nt);\n"
    "  const float inv_m = 1.0f / sqrtf(sm / (float) h + eps);\n"
    "  float sr = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sr += rr[i] * rr[i];\n"
    "  sr = loop_block_sum(sr, sh_red, tid, nt);\n"
    "  const float rms_r = sqrtf(sr / (float) h + eps);\n"
    "\n"
    "  const int prow = tid >> 4;\n"
    "  const int sub = tid & 15;\n"
    "  if (prow < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (long long i = sub; i < h; i += 16) acc += mix_a[prow * h + i] * (mm[i] * norm[i] * inv_m);\n"
    "    sh_part[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (tid < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];\n"
    "    sh_mid[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  float dreg[16];\n"
    "  int dn = 0;\n"
    "  float sd = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) {\n"
    "    float acc = 0.0f;\n"
    "    const float * brow = mix_b + i * rank;\n"
    "    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];\n"
    "    dreg[dn++] = acc;\n"
    "    sd += acc * acc;\n"
    "  }\n"
    "  sd = loop_block_sum(sd, sh_red, tid, nt);\n"
    "  const float rms_d = sqrtf(sd / (float) h + eps);\n"
    "  const float scale = rms_r / rms_d;\n"
    "\n"
    "  for (long long i = tid, k = 0; i < h; i += nt, ++k) {\n"
    "    const float g = tanhf(amp * (gamma[i] + gamma_p[i] + gamma_r[i]));\n"
    "    const float dk = tanhf(amp * (dkap[i] + dkap_p[i] + dkap_r[i]));\n"
    "    const float d = dreg[k] * scale;\n"
    "    rr[i] = rr[i] + dk * rr[i] + g * d;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(512) void loop_entry_64(\n"
    "    float * __restrict__ r, const float * __restrict__ a, const float * __restrict__ m,\n"
    "    const float * __restrict__ norm_s, const float * __restrict__ norm_a,\n"
    "    const float * __restrict__ entry_a, const float * __restrict__ entry_b,\n"
    "    const float * __restrict__ gs_b, const float * __restrict__ gs_p,\n"
    "    const float * __restrict__ gs_r,\n"
    "    const float * __restrict__ gm_b, const float * __restrict__ gm_p,\n"
    "    const float * __restrict__ gm_r,\n"
    "    long long h, long long rank, float amp, float eps, int rows) {\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  float * rr = r + (long long) row * h;\n"
    "  const float * aa = a + (long long) row * h;\n"
    "  const float * mm = m + (long long) row * h;\n"
    "  const int tid = threadIdx.x;\n"
    "  const int nt = (int) blockDim.x;\n"
    "  __shared__ float sh_mid[32];\n"
    "  __shared__ float sh_red[32];\n"
    "  __shared__ float sh_part[512];\n"
    "\n"
    "  float sa = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sa += aa[i] * aa[i];\n"
    "  sa = loop_block_sum(sa, sh_red, tid, nt);\n"
    "  const float rms_a = sqrtf(sa / (float) h + eps);\n"
    "  const float inv_a = 1.0f / rms_a;\n"
    "  float sm2 = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) sm2 += mm[i] * mm[i];\n"
    "  sm2 = loop_block_sum(sm2, sh_red, tid, nt);\n"
    "  const float inv_m = 1.0f / sqrtf(sm2 / (float) h + eps);\n"
    "\n"
    "  const int prow = tid >> 4;\n"
    "  const int sub = tid & 15;\n"
    "  if (prow < rank) {\n"
    "    const float * wa = entry_a + (long long) prow * (2 * h);\n"
    "    float acc = 0.0f;\n"
    "    for (long long i = sub; i < h; i += 16) {\n"
    "      const float ns = mm[i] * norm_s[i] * inv_m;\n"
    "      acc += wa[i] * ns;\n"
    "    }\n"
    "    for (long long i = sub; i < h; i += 16) {\n"
    "      const float na = aa[i] * norm_a[i] * inv_a;\n"
    "      acc += wa[h + i] * na;\n"
    "    }\n"
    "    sh_part[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (tid < rank) {\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];\n"
    "    sh_mid[tid] = acc;\n"
    "  }\n"
    "  __syncthreads();\n"
    "\n"
    "  float dreg[16];\n"
    "  int dn = 0;\n"
    "  float sd = 0.0f;\n"
    "  float sns = 0.0f;\n"
    "  for (long long i = tid; i < h; i += nt) {\n"
    "    float acc = 0.0f;\n"
    "    const float * brow = entry_b + i * rank;\n"
    "    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];\n"
    "    dreg[dn++] = acc;\n"
    "    sd += acc * acc;\n"
    "    const float ns = mm[i] * norm_s[i] * inv_m;\n"
    "    sns += ns * ns;\n"
    "  }\n"
    "  sd = loop_block_sum(sd, sh_red, tid, nt);\n"
    "  const float rms_d = sqrtf(sd / (float) h + eps);\n"
    "  sns = loop_block_sum(sns, sh_red, tid, nt);\n"
    "  const float rms_ns = sqrtf(sns / (float) h + eps);\n"
    "  const float s_scale = rms_a / rms_ns;\n"
    "  const float d_scale = rms_a / rms_d;\n"
    "\n"
    "  for (long long i = tid, k = 0; i < h; i += nt, ++k) {\n"
    "    const float gs = tanhf(amp * (gs_b[i] + gs_p[i] + gs_r[i]));\n"
    "    const float gm = tanhf(amp * (gm_b[i] + gm_p[i] + gm_r[i]));\n"
    "    const float s_hat = (mm[i] * norm_s[i] * inv_m) * s_scale;\n"
    "    const float d = dreg[k] * d_scale;\n"
    "    rr[i] = aa[i] + gs * (s_hat - aa[i]) + gm * d;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_a3_64(float * __restrict__ h, const float * __restrict__ x,\n"
    "    const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "    const float * __restrict__ a2, const float * __restrict__ gate,\n"
    "    long long goff, int k, int rank, int rows, long long hrows, long long xrows, long long grows) {\n"
    "  __shared__ float red[32];\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const int slot = blockIdx.x / rank;\n"
    "  const int i = blockIdx.x - slot * rank;\n"
    "  const float * a = slot == 0 ? a0 : (slot == 1 ? a1 : a2);\n"
    "  const float * arow = a + (long long) i * k;\n"
    "  const float * xr = x + (long long) row * xrows;\n"
    "  const float * gr = gate + (long long) row * grows;\n"
    "  float * hr = h + (long long) row * hrows;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += arow[c] * xr[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (lane == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    const int j = slot * rank + i;\n"
    "    hr[j] = t * gr[goff + j];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_b3_64(float * __restrict__ y, const float * __restrict__ h,\n"
    "    const float * __restrict__ b0, const float * __restrict__ b1,\n"
    "    const float * __restrict__ b2, int rank, int out0, int out1, int out2,\n"
    "    long long yoff0, long long yoff1, long long yoff2, int per, float scale,\n"
    "    int rows, long long yrows, long long hrows) {\n"
    "  const int row = blockIdx.z;\n"
    "  if (row >= rows) return;\n"
    "  const int slot = blockIdx.x / per;\n"
    "  const int blk = blockIdx.x - slot * per;\n"
    "  const int out = slot == 0 ? out0 : (slot == 1 ? out1 : out2);\n"
    "  const float * b = slot == 0 ? b0 : (slot == 1 ? b1 : b2);\n"
    "  const long long yoff = slot == 0 ? yoff0 : (slot == 1 ? yoff1 : yoff2);\n"
    "  const float * hs = h + (long long) row * hrows + slot * rank;\n"
    "  float * yr = y + (long long) row * yrows + yoff;\n"
    "  const int stride = blockDim.x * per;\n"
    "  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];\n"
    "    yr[r] += scale * s;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_a2_64(float * __restrict__ h, const float * __restrict__ x,\n"
    "    const float * __restrict__ a0, const float * __restrict__ a1,\n"
    "    const float * __restrict__ gate, long long goff, int k, int rank,\n"
    "    int rows, long long hrows, long long xrows, long long grows) {\n"
    "  __shared__ float red[32];\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const int slot = blockIdx.x / rank;\n"
    "  const int i = blockIdx.x - slot * rank;\n"
    "  const float * a = slot == 0 ? a0 : a1;\n"
    "  const float * arow = a + (long long) i * k;\n"
    "  const float * xr = x + (long long) row * xrows;\n"
    "  const float * gr = gate + (long long) row * grows;\n"
    "  float * hr = h + (long long) row * hrows;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += arow[c] * xr[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (lane == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    const int j = slot * rank + i;\n"
    "    hr[j] = t * gr[goff + j];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_b2_64(float * __restrict__ y0, float * __restrict__ y1,\n"
    "    const float * __restrict__ h, const float * __restrict__ b0,\n"
    "    const float * __restrict__ b1, int rank, int out, int per,\n"
    "    long long yoff, float scale, int rows, long long yrows, long long hrows) {\n"
    "  const int row = blockIdx.z;\n"
    "  if (row >= rows) return;\n"
    "  const int slot = blockIdx.x / per;\n"
    "  const int blk = blockIdx.x - slot * per;\n"
    "  float * y = slot == 0 ? y0 : y1;\n"
    "  const float * b = slot == 0 ? b0 : b1;\n"
    "  const float * hs = h + (long long) row * hrows + slot * rank;\n"
    "  float * yr = y + (long long) row * yrows + yoff;\n"
    "  const int stride = blockDim.x * per;\n"
    "  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];\n"
    "    yr[r] += scale * s;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_a_64(float * __restrict__ h, const float * __restrict__ x,\n"
    "    const float * __restrict__ a, const float * __restrict__ gate,\n"
    "    long long goff, int k, int rank, int rows, long long hrows, long long xrows,\n"
    "    long long grows) {\n"
    "  __shared__ float red[32];\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const int i = blockIdx.x;\n"
    "  if (i >= rank) return;\n"
    "  const float * arow = a + (long long) i * k;\n"
    "  const float * xr = x + (long long) row * xrows;\n"
    "  const float * gr = gate + (long long) row * grows;\n"
    "  float * hr = h + (long long) row * hrows;\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  float acc = 0.0f;\n"
    "  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += arow[c] * xr[c];\n"
    "  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
    "  if (lane == 0) red[warp] = acc;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];\n"
    "    hr[i] = t * gr[goff + i];\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_lora_b_64(float * __restrict__ y, const float * __restrict__ h,\n"
    "    const float * __restrict__ b, int rank, int out, long long yoff, float scale,\n"
    "    int rows, long long yrows, long long hrows) {\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const float * hs = h + (long long) row * hrows;\n"
    "  float * yr = y + (long long) row * yrows + yoff;\n"
    "  const int stride = blockDim.x * gridDim.x;\n"
    "  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < out; r += stride) {\n"
    "    const float * brow = b + (long long) r * rank;\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];\n"
    "    yr[r] += scale * s;\n"
    "  }\n"
    "}\n"
    ;

// --- P1b 32-cell prefill attention (kv_attn_partial_h32) ---
static const char * BI_ATTN_H32_SRC =
    "// P1b 32-cell prefill attention kernel (H32, v4: single-f16 Q and P -- 64 HMMA a tile instead of 128).\n"
    "//\n"
    "// v4 (H16): the v3 kernel is at the f16 tensor-core roofline (198 of ~209 TFLOP/s): 128 HMMA a tile,\n"
    "// half of them the split hi/lo correction of Q (QK) and P (PV).  This revision drops the split and\n"
    "// keeps Q and P as single f16 (the industry FlashAttention / FlashInfer / vLLM precisions; the same\n"
    "// trade the shipped W4A16 decode took for activations in 8.83): 64 HMMA a tile, Q and P rounded once\n"
    "// by cvt.rn.f16.f32.  K/V codes are exact int8 -> f16 either way; the scales are f32 (unchanged).\n"
    "//\n"
    "// Block: 128 threads (4 warps) = 4 query positions x 16 heads of one kv head; warp w owns\n"
    "// position tile*4 + w.  Wide batches (nbatch up to 2048, P3): grid.x is 2*ntiles and the\n"
    "// tile/kvh decode is a runtime divide -- at nbatch = 64, ntiles = 16 and the decode is the old\n"
    "// >>4 / &15, so the shipped 64-row path is bit-identical; rows past nbatch read Q row 0 and\n"
    "// write no partial (the `active` guard).\n"
    "// position tile*4 + w; cells stream in tiles of 32.  Q stays the shipped split f16 hi/lo pair\n"
    "// but is held in registers (32 u32 a lane: qh[8][4] for 8 k-chunks x 4 A-fragment\n"
    "// regs), loaded once at kernel start, so there is no Q shared memory and no Q LDS in the loop.\n"
    "// K/V int8 codes are dequantised block-cooperatively once a tile into shared f16 (k16 row-major\n"
    "// [32 cells][68 u32 words], v16t transposed [128 dims][34 halves]); the codes are unscaled int8 ->\n"
    "// f16 (exact in f16), the per-cell K scale is applied to the score and the V scale folded into\n"
    "// P, exactly like the shipped kv_attn_mp_body, so the mma arithmetic is the shipped one.\n"
    "//\n"
    "// v3 (this revision): (1) exact-equality rescale skip -- when the tile max does not raise a\n"
    "//   row's anchor the correction scale is exactly 1, so skip the exp and the 64 dreg rescales\n"
    "//   (FlashInfer's no_correction path); (2) ex2.approx.ftz via a single MUFU.EX2 for the P\n"
    "//   and rescale exponentials (base-e * LOG2E, basalt's exp2 path); (3) the shared k16/v16t\n"
    "//   rows are padded (68 u32 words / 34 halves) so the 8-lane mma B-fragment loads hit distinct\n"
    "//   banks (v2's stride 132h/32h gave 4-way conflicts); (4) dead my_end warning gone;\n"
    "//   (5) v4: k16 row stride 68 words -- v3's 18 words hold only 64 of K's 128 dims, so the\n"
    "//   staging threads wrote across the next cells' rows and the QK scores were garbage;\n"
    "//   zz_s7v2 (live cache) catches it, the old zz_s7v parity was vacuous (all-zero outputs).\n"
    "//\n"
    "// Shared: k16 32*68*4 = 8,704 B | v16t 128*34*2 = 8,704 B | ksf 128 | vsf 128 -> 17,664 B.\n"
    "// __launch_bounds__(128, 3): 3 blocks/SM = 12 warps/SM (128 threads x 168 regs = 64,512 of\n"
    "// 65,536).  v2 was 16,896 B (k16 padded rows) and 168 regs.\n"
    "//\n"
    "// v5 (8.89): the per-tile global load moves to cp.async on a raw int8 staging buffer\n"
    "// (32 cells x 256 B: K | V, 16-byte pieces XOR-swizzled by the cell row, the reference\n"
    "// prompt-i8 swizzle), issued right after the barrier publishing tile ti so the whole next\n"
    "// tile is in flight during the mma body.  The block-cooperative dequant then reads the raw\n"
    "// tile from shared (no global latency in the dequant; the f16 values are bit-identical to\n"
    "// v4's staged ones, verified CPU-side).  Scales are double-buffered (2 x 256 B) so the next\n"
    "// tile's loader cannot overwrite the current tile's ksf/vsf during the mma body.  Shared:\n"
    "// 8,704 + 8,704 + 512 + 8,192 = 26,368 B -> 3 blocks/SM (79,104 B < 100 KB), 128 threads\n"
    "// x 168 regs: same occupancy.  The inner mma body is v4 unchanged.\n"
    "//\n"
    "// Standalone for NVRTC (raw PTX only); the shim embeds this same file.\n"
    "\n"
    "#define H32_SK 68    // u32 words a k row: 64 + 4 pad -> bank step 4 mod 32, 8 g4 x 4 t4 distinct\n"
    "#define H32_SV 34    // halves a v dim row: 32 + 2 pad -> bank step 17 words\n"
    "#define H32_RAW 8192    // 32 cells x 256 B raw int8 (K | V), XOR-swizzled 16-byte pieces\n"
    "#define H32_SMEM 26368  // 32*68*4 (k16) + 128*34*2 (v16t) + 512 (scales x2) + 8192 (raw tile)\n"
    "\n"
    "// v3: base-e -> ex2 (single MUFU.EX2 instruction, ftz); LOG2E constant folded by ptxas.\n"
    "#define H32_LOG2E 1.4426950408889634f\n"
    "__device__ __forceinline__ float h32_exp(float x) {\n"
    "  float r;\n"
    "  asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x * H32_LOG2E));\n"
    "  return r;\n"
    "}\n"
    "// vibe/attn-prec BLOOD_ATTN_F32: accurate expf when g_kv_f32acc is set, the shipped\n"
    "// ex2.approx.ftz otherwise (byte-identical off path).\n"
    "#define H32_EXP(x) (g_kv_f32acc ? expf(x) : h32_exp(x))\n"
    "\n"
    "__device__ __forceinline__ float h32_wmax(float v) {\n"
    "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));\n"
    "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));\n"
    "  return v;\n"
    "}\n"
    "\n"
    "__device__ __forceinline__ float h32_wsum(float v) {\n"
    "  v += __shfl_xor_sync(0xffffffffu, v, 1);\n"
    "  v += __shfl_xor_sync(0xffffffffu, v, 2);\n"
    "  return v;\n"
    "}\n"
    "\n"
    "__device__ __forceinline__ unsigned h32_pack2(float a, float b) {\n"
    "  unsigned short ha, hb;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(ha) : \"f\"(a));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(hb) : \"f\"(b));\n"
    "  return ((unsigned) ha) | (((unsigned) hb) << 16);\n"
    "}\n"
    "// vibe/h32-prec: f32 -> (f16 high, f16 low residual), packed as one u32 per half --\n"
    "// the BI_KV_M_SRC split_f16 scheme (hi + lo carries ~22 mantissa bits, so a dot built\n"
    "// from the two halves matches an f32 dot).  Used by kv_attn_partial_h32_f32 only\n"
    "// (BLOOD_ATTN_H32_F32); the shipped kernels keep their single-f16 packing.\n"
    "static __device__ __forceinline__ void h32_split2(float a, float b, unsigned * hi, unsigned * lo) {\n"
    "  unsigned short ha, hb, la, lb;\n"
    "  float fa, fb;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "      \"cvt.f32.f16 %1, %0;\"\n"
    "      : \"=h\"(ha), \"=f\"(fa) : \"f\"(a));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %2;\\n\"\n"
    "      \"cvt.f32.f16 %1, %0;\"\n"
    "      : \"=h\"(hb), \"=f\"(fb) : \"f\"(b));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(la) : \"f\"(a - fa));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(lb) : \"f\"(b - fb));\n"
    "  *hi = ((unsigned) ha) | (((unsigned) hb) << 16);\n"
    "  *lo = ((unsigned) la) | (((unsigned) lb) << 16);\n"
    "}\n"
    "\n"
    "__device__ __forceinline__ unsigned short h32_i2h(int v) {\n"
    "  unsigned short h;\n"
    "  asm(\"cvt.rn.f16.s32 %0, %1;\" : \"=h\"(h) : \"r\"(v));\n"
    "  return h;\n"
    "}\n"
    "\n"
    "// P2 NVFP4 KV: the codec helpers the fp4 cells need, kept local (h32_ prefix) so this file stays\n"
    "// standalone for NVRTC; the decoder is basalt's kv4_decode8 rule (E2M1 code x E4M3 group scale).\n"
    "__device__ __forceinline__ float h32_kv4_sval(unsigned b) {\n"
    "  const unsigned e = (b >> 3) & 15u;\n"
    "  const unsigned m = b & 7u;\n"
    "  const float mag = (e == 0u) ? ((float) m * 0.001953125f)\n"
    "                              : __int_as_float((int) (((e + 120u) << 23) | (m << 20)));\n"
    "  return (b & 0x80u) ? -mag : mag;\n"
    "}\n"
    "__device__ __forceinline__ float h32_kv4_mag(unsigned nib) {\n"
    "  return (nib == 0u) ? 0.0f : (nib == 1u) ? 0.5f : (nib == 2u) ? 1.0f : (nib == 3u) ? 1.5f\n"
    "       : (nib == 4u) ? 2.0f : (nib == 5u) ? 3.0f : (nib == 6u) ? 4.0f : 6.0f;\n"
    "}\n"
    "__device__ __forceinline__ void h32_kv4_pair(unsigned b, float * lo, float * hi) {\n"
    "  const float a = h32_kv4_mag(b & 7u);\n"
    "  const float c = h32_kv4_mag((b >> 4) & 7u);\n"
    "  *lo = (b & 8u) ? -a : a;\n"
    "  *hi = (b & 0x80u) ? -c : c;\n"
    "}\n"
    "__device__ __forceinline__ unsigned h32_kv4_pack2(float a, float b) {\n"
    "  unsigned short ha, hb;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(ha) : \"f\"(a));\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(hb) : \"f\"(b));\n"
    "  return ((unsigned) ha) | (((unsigned) hb) << 16);\n"
    "}\n"
    "\n"
    "// one 16 int8 chunk -> 8 packed f16 pairs (d0,d1), (d2,d3), ...\n"
    "__device__ __forceinline__ void h32_pack16(const uint4 q, unsigned w[8]) {\n"
    "  const unsigned u[4] = {q.x, q.y, q.z, q.w};\n"
    "#pragma unroll\n"
    "  for (int k = 0; k < 4; ++k) {\n"
    "    const int ww = (int) u[k];\n"
    "    const unsigned short h0 = h32_i2h((ww << 24) >> 24);\n"
    "    const unsigned short h1 = h32_i2h((ww << 16) >> 24);\n"
    "    const unsigned short h2 = h32_i2h((ww << 8) >> 24);\n"
    "    const unsigned short h3 = h32_i2h(ww >> 24);\n"
    "    w[k * 2] = ((unsigned) h0) | (((unsigned) h1) << 16);\n"
    "    w[k * 2 + 1] = ((unsigned) h2) | (((unsigned) h3) << 16);\n"
    "  }\n"
    "}\n"
    "\n"
    "// cp.async 16 byte global -> shared (16-byte aligned source and destination)\n"
    "__device__ __forceinline__ void h32_cp16(void * dst, const void * src) {\n"
    "  const unsigned d = (unsigned) __cvta_generic_to_shared(dst);\n"
    "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(d), \"l\"(src) : \"memory\");\n"
    "}\n"
    "__device__ __forceinline__ void h32_cp_commit() { asm volatile(\"cp.async.commit_group;\" ::: \"memory\"); }\n"
    "__device__ __forceinline__ void h32_cp_wait0() { asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\"); }\n"
    "\n"
    "// byte b of a 16-byte code chunk, sign extended\n"
    "__device__ __forceinline__ int h32_byte(const uint4 q, int b) {\n"
    "  const unsigned w = (b < 4) ? q.x : ((b < 8) ? q.y : ((b < 12) ? q.z : q.w));\n"
    "  return ((int) w << (24 - 8 * (b & 3))) >> 24;\n"
    "}\n"
    "\n"
    "// vibe/kv-fp8 (BLOOD_KV_FP8=1, fmt 3): an E4M3 value is exact in f16 (at most four significant\n"
    "// bits), so the f16 tile is just kv8_val + cvt -- no rounding in the decode.\n"
    "__device__ __forceinline__ unsigned short h32_e2h(unsigned char b) {\n"
    "  unsigned short h;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(kv8_val(b)));\n"
    "  return h;\n"
    "}\n"
    "// one 16-byte E4M3 chunk -> 8 packed f16 pairs (d0,d1), (d2,d3), ...\n"
    "__device__ __forceinline__ void h32_pack16_e8(const uint4 q, unsigned w[8]) {\n"
    "  const unsigned u[4] = {q.x, q.y, q.z, q.w};\n"
    "#pragma unroll\n"
    "  for (int k = 0; k < 4; ++k) {\n"
    "    const unsigned ww = u[k];\n"
    "    const unsigned short h0 = h32_e2h((unsigned char) (ww >> 24));\n"
    "    const unsigned short h1 = h32_e2h((unsigned char) ((ww >> 16) & 0xffu));\n"
    "    const unsigned short h2 = h32_e2h((unsigned char) ((ww >> 8) & 0xffu));\n"
    "    const unsigned short h3 = h32_e2h((unsigned char) (ww & 0xffu));\n"
    "    w[k * 2] = ((unsigned) h0) | (((unsigned) h1) << 16);\n"
    "    w[k * 2 + 1] = ((unsigned) h2) | (((unsigned) h3) << 16);\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(128, 3) void kv_attn_partial_h32(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales,\n"
    "    long long fp4) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int qtiles = (int) ((nbatch + 3) >> 2);  // 4-position query tiles; grid.x = 2 * qtiles\n"
    "  const int kvh = blockIdx.x / qtiles;         // 0 / 1 (nbatch = 64: qtiles = 16, so /16 and -16*kvh, the old >>4 and &15)\n"
    "  const int tile = blockIdx.x - kvh * qtiles;   // 4-position query tile 0..qtiles-1\n"
    "  const int g4 = lane >> 2;\n"
    "  const int t4 = lane & 3;\n"
    "\n"
    "  const long long end_max = npos + nbatch - 1;\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = end_max - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > end_max) end = end_max;\n"
    "\n"
    "  const int pb = tile * 4 + warp;\n"
    "  const bool active = pb < nbatch;   // wide batches: the last tile can hold fewer than 4 live rows\n"
    "  const long long my_end = npos + pb;\n"
    "  const long long my_lo = (windowed != 0 && my_end > cap) ? (my_end - cap) : 0;\n"
    "\n"
    "  extern __shared__ char dynsm[];\n"
    "  unsigned * k16 = (unsigned *) (dynsm);                       // 32 cells x 68 words (64 code words + 4 pad)\n"
    "  unsigned short * v16t = (unsigned short *) (dynsm + 32 * H32_SK * 4);   // 128 dims x 34 halves (32 + 2 pad)\n"
    "  float * ksfb = (float *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2);       // 2 slots x 32 k scales + 2 x 32 v scales\n"
    "  signed char * rawt = (signed char *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2 + 512);  // 32 x 256 B raw K|V\n"
    "  __shared__ unsigned kv4_lut16[256];\n"
    "  __shared__ unsigned short kv4_slut[256];\n"
    "  if (fp4 == 1) {\n"
    "    kv4_lut_build((unsigned) tid, kv4_lut16, kv4_slut);\n"
    "    kv4_lut_build((unsigned) (tid + 128), kv4_lut16, kv4_slut);\n"
    "  }\n"
    "\n"
    "  // ---- Q A-fragments into registers: lane (g4, t4) holds the m16n8k16 A layout of rows g4 and\n"
    "  // g4+8 over all 8 k-chunks, hi and lo (same split as the shipped Q staging) ----\n"
    "  unsigned qh[8][4];\n"
    "  {\n"
    "    const int qpos = active ? pb : 0;   // an inactive warp reads row 0; its partial is never written\n"
    "    const float * row0 = q + ((long long) qpos * 32 + (kvh * 16 + g4)) * 128;\n"
    "    const float * row1 = row0 + 8 * 128;\n"
    "#pragma unroll\n"
    "    for (int kc = 0; kc < 8; ++kc) {\n"
    "      const int k0 = kc * 16 + t4 * 2;\n"
    "      qh[kc][0] = h32_pack2(row0[k0], row0[k0 + 1]);\n"
    "      qh[kc][1] = h32_pack2(row1[k0], row1[k0 + 1]);\n"
    "      qh[kc][2] = h32_pack2(row0[k0 + 8], row0[k0 + 9]);\n"
    "      qh[kc][3] = h32_pack2(row1[k0 + 8], row1[k0 + 9]);\n"
    "    }\n"
    "  }\n"
    "\n"
    "  float m0 = -1.0e30f, m1 = -1.0e30f;\n"
    "  float l0 = 0.0f, l1 = 0.0f;\n"
    "  float dreg[64];\n"
    "#pragma unroll\n"
    "  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;\n"
    "\n"
    "  // dequant: thread -> (cell pair c0 = 2*(tid>>3), dim block d0 = 16*(tid&7))\n"
    "  const int c0 = (tid >> 3) * 2;\n"
    "  const int dblk = tid & 7;\n"
    "  const int d0 = dblk * 16;\n"
    "\n"
    "  // ---- tile loader: 128 threads x 4 pieces of 16 B = 512 pieces = 32 cells x (8 K + 8 V) ----\n"
    "  // piece p of a cell's 256-byte row: K pieces 0..7, V pieces 8..15; stored at\n"
    "  // (kind << 3) | (chunk ^ (cell & 7)) -- pieces XOR-swizzled by the row, so both the copy\n"
    "  // and the dequant piece reads are conflict-free.\n"
    "  const long long snap_base = (windowed != 0) ? ((npos - 1) % cap) : 0;\n"
    "  const int lr = tid >> 2;      // cell 0..31 (4 threads a cell)\n"
    "  const int lq = tid & 3;       // piece slot 0..3 -> pieces lq, lq+4, lq+8, lq+12\n"
    "  auto issue_tile = [&](long long ti, int sl) {\n"
    "    const long long p0s = begin + ti * 32;\n"
    "    long long pis = p0s + lr;\n"
    "    if (pis >= end) pis = begin;\n"
    "    const long long slots = (windowed != 0) ? (pis % cap) : pis;\n"
    "    if (fp4 == 1) {\n"
    "      // NVFP4 cell: 128 code bytes (K 64 | V 64) and 16 scale bytes (K 8 | V 8) a position, half\n"
    "      // the int8 tile's bytes; codes into rawt[0, 4096) with the same XOR piece swizzle (4 pieces\n"
    "      // a 64-B half), scales into rawt[4096, 5120) double-buffered 16 B a cell. A global layer\n"
    "      // never wraps, so there is no snapshot row to resolve here.\n"
    "      const signed char * c4 = cells + slots * 256 + kvh * 64;\n"
    "      const char * s4 = (const char *) scales + slots * 32 + kvh * 16;\n"
    "      const int sw = lr & 3;\n"
    "      h32_cp16(rawt + lr * 128 + (lq ^ sw) * 16, c4 + lq * 16);\n"
    "      h32_cp16(rawt + lr * 128 + 64 + (lq ^ sw) * 16, c4 + 128 + lq * 16);\n"
    "      if (lq == 0) {\n"
    "        h32_cp16(rawt + 4096 + sl * 512 + lr * 16, s4);\n"
    "        ksfb[sl * 64 + lr] = 1.0f;\n"
    "        ksfb[sl * 64 + 32 + lr] = 1.0f;\n"
    "      }\n"
    "      h32_cp_commit();\n"
    "      return;\n"
    "    }\n"
    "    const signed char * cps = cells + slots * 512;\n"
    "    const float * sps = scales + slots * 4;\n"
    "    if (snap_cells != 0 && windowed != 0 && pis < npos - 1) {\n"
    "      const long long ks = (slots - snap_base + cap) % cap;\n"
    "      if (ks < nbatch) { cps = snap_cells + ks * 512; sps = snap_scales + ks * 4; }\n"
    "    }\n"
    "#pragma unroll\n"
    "    for (int pi = 0; pi < 4; ++pi) {\n"
    "      const int piece = lq + pi * 4;\n"
    "      const int kind = piece >> 3;\n"
    "      const int ch = piece & 7;\n"
    "      const signed char * gsrc = cps + (kind ? (256 + kvh * 128) : (kvh * 128)) + ch * 16;\n"
    "      const int dstp = (kind << 3) + (ch ^ (lr & 7));\n"
    "      h32_cp16(rawt + lr * 256 + dstp * 16, gsrc);\n"
    "    }\n"
    "    if (lq == 0) {\n"
    "      ksfb[sl * 64 + lr] = sps[kvh];\n"
    "      ksfb[sl * 64 + 32 + lr] = sps[2 + kvh];\n"
    "    }\n"
    "    h32_cp_commit();\n"
    "  };\n"
    "\n"
    "  const long long ntiles = (end > begin) ? ((end - begin + 31) >> 5) : 0;\n"
    "  if (ntiles > 0) issue_tile(0, 0);\n"
    "  #pragma unroll 1\n"
    "  for (long long ti = 0; ti < ntiles; ++ti) {\n"
    "    const long long p0 = begin + ti * 32;\n"
    "    const int cur = (int) (ti & 1);\n"
    "    const float * ksf = ksfb + cur * 64;\n"
    "    const float * vsf = ksf + 32;\n"
    "    h32_cp_wait0();\n"
    "    __syncthreads();   // raw tile ti + scales in; every warp done with tile ti-1\n"
    "    // dequant raw -> padded k16 / v16t (same f16 values, same padded strides as v4):\n"
    "    // thread (c0, dblk) owns cells c0, c0+1 and dims d0..d0+15.  The K piece ch = dblk lands\n"
    "    // at k16[c][d0/2 .. d0/2+7] (16 codes = 8 u32 f16-pair words), the V piece 8+ch enters\n"
    "    // v16t[d0..d0+15][c].\n"
    "    if (fp4 == 1) {\n"
    "      // thread (c0, dblk) owns cells c0, c0+1 and dim group dblk (16 dims = one NVFP4 group):\n"
    "      // 8 code bytes and one scale byte a cell for K, and the same for V. The decoded values are\n"
    "      // exact f16 (E2M1 code x E4M3 scale), so the mma body below is the int8 one unchanged:\n"
    "      // ksf/vsf are 1.0 and the group scales are already in the values.\n"
    "      const int ch = dblk >> 1;            // 16-B piece in the 64-B K or V half\n"
    "      const int half = dblk & 1;           // which 8 bytes of that piece\n"
    "      const unsigned char * sb = (const unsigned char *) (rawt + 4096 + cur * 512);\n"
    "      const unsigned ks0 = (unsigned) kv4_slut[sb[c0 * 16 + dblk]];\n"
    "      const unsigned ks1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + dblk]];\n"
    "      const unsigned vs0 = (unsigned) kv4_slut[sb[c0 * 16 + 8 + dblk]];\n"
    "      const unsigned vs1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + 8 + dblk]];\n"
    "      const unsigned char * k0p = (const unsigned char *) (rawt + c0 * 128 + (ch ^ (c0 & 3)) * 16 + half * 8);\n"
    "      const unsigned char * k1p = (const unsigned char *) (rawt + (c0 + 1) * 128 + (ch ^ ((c0 + 1) & 3)) * 16 + half * 8);\n"
    "      const unsigned char * v0p = k0p + 64;\n"
    "      const unsigned char * v1p = k1p + 64;\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int j = 0; j < 8; ++j) {\n"
    "        kd0[j] = kv4_h2mul(kv4_lut16[k0p[j]], ks0);\n"
    "        kd1[j] = kv4_h2mul(kv4_lut16[k1p[j]], ks1);\n"
    "      }\n"
    "#pragma unroll\n"
    "      for (int j = 0; j < 8; ++j) {\n"
    "        const unsigned m0 = kv4_h2mul(kv4_lut16[v0p[j]], vs0);\n"
    "        const unsigned m1 = kv4_h2mul(kv4_lut16[v1p[j]], vs1);\n"
    "        *(unsigned *) (v16t + (size_t) (d0 + j * 2) * H32_SV + c0) = (m0 & 0xffffu) | (m1 << 16);\n"
    "        *(unsigned *) (v16t + (size_t) (d0 + j * 2 + 1) * H32_SV + c0) = (m0 >> 16) | (m1 & 0xffff0000u);\n"
    "      }\n"
    "    } else if (fp4 == 3) {\n"
    "      // vibe/kv-fp8: the raw E4M3 tile staged by the int8 path above; decode to f16 (exact)\n"
    "      // into the same k16/v16t layout, the cell scales riding in ksfb as usual.\n"
    "      const int ch = d0 >> 4;\n"
    "      const int krow0 = ch ^ (c0 & 7);\n"
    "      const int krow1 = ch ^ ((c0 + 1) & 7);\n"
    "      const unsigned char * rk = (const unsigned char *) rawt + c0 * 256;\n"
    "      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);\n"
    "      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);\n"
    "      unsigned wk[8];\n"
    "      h32_pack16_e8(ku0, wk);\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];\n"
    "      h32_pack16_e8(ku1, wk);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];\n"
    "      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */\n"
    "      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);\n"
    "      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);\n"
    "#pragma unroll\n"
    "      for (int di = 0; di < 16; ++di) {\n"
    "        const unsigned a = h32_e2h((unsigned char) h32_byte(kv0, di));\n"
    "        const unsigned b = h32_e2h((unsigned char) h32_byte(kv1, di));\n"
    "        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);\n"
    "        *dst = a | (b << 16);\n"
    "      }\n"
    "    } else {\n"
    "      const int ch = d0 >> 4;\n"
    "      const int krow0 = ch ^ (c0 & 7);\n"
    "      const int krow1 = ch ^ ((c0 + 1) & 7);\n"
    "      const signed char * rk = rawt + c0 * 256;\n"
    "      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);\n"
    "      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);\n"
    "      unsigned wk[8];\n"
    "      h32_pack16(ku0, wk);\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];\n"
    "      h32_pack16(ku1, wk);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];\n"
    "      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */\n"
    "      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);\n"
    "      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);\n"
    "#pragma unroll\n"
    "      for (int di = 0; di < 16; ++di) {\n"
    "        const unsigned a = h32_i2h(h32_byte(kv0, di));\n"
    "        const unsigned b = h32_i2h(h32_byte(kv1, di));\n"
    "        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);\n"
    "        *dst = a | (b << 16);\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();   // k16 / v16t ready\n"
    "    if (ti + 1 < ntiles) issue_tile(ti + 1, cur ^ 1);   // in flight during this tile's mma body\n"
    "\n"
    "    const int live = (int) (end - p0 < 32 ? end - p0 : 32);\n"
    "    const int my_live = (int) (my_end - p0 < 32 ? my_end - p0 : 32);\n"
    "    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);\n"
    "    if (my_live > 0) {\n"
    "      // ---- QK^T: 8 k-chunks of 16 dims x 4 n-tiles of 8 cells, hi and lo ----\n"
    "      float sf[4][4];\n"
    "#pragma unroll\n"
    "      for (int f = 0; f < 4; ++f) {\n"
    "        sf[f][0] = 0.0f; sf[f][1] = 0.0f; sf[f][2] = 0.0f; sf[f][3] = 0.0f;\n"
    "      }\n"
    "#pragma unroll\n"
    "      for (int kc = 0; kc < 8; ++kc) {\n"
    "        const unsigned ah0 = qh[kc][0];\n"
    "        const unsigned ah1 = qh[kc][1];\n"
    "        const unsigned ah2 = qh[kc][2];\n"
    "        const unsigned ah3 = qh[kc][3];\n"
    "#pragma unroll\n"
    "        for (int f = 0; f < 4; ++f) {\n"
    "          const int ncell = f * 8 + g4;\n"
    "          const unsigned * krow = k16 + (size_t) ncell * H32_SK;\n"
    "          const unsigned b0 = krow[kc * 8 + t4];\n"
    "          const unsigned b1 = krow[kc * 8 + t4 + 4];\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(ah0), \"r\"(ah1), \"r\"(ah2), \"r\"(ah3), \"r\"(b0), \"r\"(b1));\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // ---- scores (K scale applied to the score), tile max, one rescale ----\n"
    "      // Mask non-live cells to -1e30 BEFORE the max, as the shipped kv_attn_partial does\n"
    "      // (mine[pi] = pi < np ? dot*scale : -1.0e30f): a dead cell (a future chunk position, a\n"
    "      // slot past `end` wrapped to `begin`, or a window `lo` cell) must never win the running\n"
    "      // max, or every live P = exp(s_live - m_dead) * vs underflows in the f16 P fragment and\n"
    "      // the row's output collapses to a/l ~ 0. The same predicate the P stage applies below.\n"
    "      // (8.90 parity fix carried into v5; the v4 kernel merged as 8.87 lacked it and its\n"
    "      // live-cache gate passed only because the random KV pattern never lets a dead cell win.)\n"
    "      float mx0 = -1.0e30f, mx1 = -1.0e30f;\n"
    "#pragma unroll\n"
    "      for (int f = 0; f < 4; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const bool lv0 = (n0     >= my_lo_off) && (n0     < my_live) && (n0     < live);\n"
    "        const bool lv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "        const float k0 = ksf[n0];\n"
    "        const float k1 = ksf[n0 + 1];\n"
    "        sf[f][0] = lv0 ? sf[f][0] * k0 : -1.0e30f;\n"
    "        sf[f][1] = lv1 ? sf[f][1] * k1 : -1.0e30f;\n"
    "        sf[f][2] = lv0 ? sf[f][2] * k0 : -1.0e30f;\n"
    "        sf[f][3] = lv1 ? sf[f][3] * k1 : -1.0e30f;\n"
    "        mx0 = fmaxf(mx0, fmaxf(sf[f][0], sf[f][1]));\n"
    "        mx1 = fmaxf(mx1, fmaxf(sf[f][2], sf[f][3]));\n"
    "      }\n"
    "      mx0 = h32_wmax(mx0);\n"
    "      mx1 = h32_wmax(mx1);\n"
    "      const float mn0 = fmaxf(m0, mx0);\n"
    "      const float mn1 = fmaxf(m1, mx1);\n"
    "      // v3: exact-equality skip (FlashInfer no_correction path).  When the tile max raises\n"
    "      // neither row's anchor the correction scale is exactly 1: skip both exps and all 64 dreg\n"
    "      // rescales.  The combined predicate is false on almost every tile once the running max\n"
    "      // has been set (the first few hundred cells), so the hot path pays one FSETP + BRA.\n"
    "      if (mn0 != m0 || mn1 != m1) {\n"
    "        const float rc0 = H32_EXP(m0 - mn0);\n"
    "        const float rc1 = H32_EXP(m1 - mn1);\n"
    "        l0 *= rc0;\n"
    "        l1 *= rc1;\n"
    "#pragma unroll\n"
    "        for (int nt = 0; nt < 16; ++nt) {\n"
    "          dreg[nt * 4 + 0] *= rc0;\n"
    "          dreg[nt * 4 + 1] *= rc0;\n"
    "          dreg[nt * 4 + 2] *= rc1;\n"
    "          dreg[nt * 4 + 3] *= rc1;\n"
    "        }\n"
    "        m0 = mn0;\n"
    "        m1 = mn1;\n"
    "      }\n"
    "\n"
    "      // ---- P (value scale folded in, single f16) + PV, two 16-cell k-steps ----\n"
    "#pragma unroll\n"
    "      for (int j = 0; j < 2; ++j) {\n"
    "        unsigned pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;\n"
    "        float lsum0 = 0.0f, lsum1 = 0.0f;\n"
    "#pragma unroll\n"
    "        for (int fi = 0; fi < 2; ++fi) {\n"
    "          const int f = 2 * j + fi;\n"
    "          const int n0 = f * 8 + t4 * 2;\n"
    "          const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);\n"
    "          const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "          const float e00 = liv0 ? H32_EXP(sf[f][0] - m0) : 0.0f;\n"
    "          const float e01 = liv1 ? H32_EXP(sf[f][1] - m0) : 0.0f;\n"
    "          const float e10 = liv0 ? H32_EXP(sf[f][2] - m1) : 0.0f;\n"
    "          const float e11 = liv1 ? H32_EXP(sf[f][3] - m1) : 0.0f;\n"
    "          lsum0 += e00 + e01;\n"
    "          lsum1 += e10 + e11;\n"
    "          const float vs0 = vsf[n0];\n"
    "          const float vs1 = vsf[n0 + 1];\n"
    "          const float p00 = e00 * vs0;\n"
    "          const float p01 = e01 * vs1;\n"
    "          const float p10 = e10 * vs0;\n"
    "          const float p11 = e11 * vs1;\n"
    "          const unsigned ha = h32_pack2(p00, p01);\n"
    "          const unsigned hb = h32_pack2(p10, p11);\n"
    "          if (fi == 0) {\n"
    "            pa0 = ha;\n"
    "            pa1 = hb;\n"
    "          } else {\n"
    "            pa2 = ha;\n"
    "            pa3 = hb;\n"
    "          }\n"
    "        }\n"
    "        l0 += h32_wsum(lsum0);\n"
    "        l1 += h32_wsum(lsum1);\n"
    "        const int vbase = j * 16;\n"
    "#pragma unroll\n"
    "        for (int nt = 0; nt < 16; ++nt) {\n"
    "          const int voff = nt * 8 + g4;\n"
    "          const unsigned bb0 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + t4 * 2);\n"
    "          const unsigned bb1 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + 8 + t4 * 2);\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                         \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                       : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(bb0), \"r\"(bb1));\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "\n"
    "  // ---- epilogue: write the raw partial; kv_attn_combine_p64 divides by l ----\n"
    "  if (!active) return;   // wide batches: the last tile's dead rows write nothing\n"
    "  const int qh0 = kvh * 16 + g4;\n"
    "  const int qh1 = kvh * 16 + g4 + 8;\n"
    "  float * out0 = part + (((long long) pb * 32 + qh0) * groups + grp) * 130;\n"
    "  float * out1 = part + (((long long) pb * 32 + qh1) * groups + grp) * 130;\n"
    "  if (t4 == 0) {\n"
    "    out0[0] = m0;\n"
    "    out0[1] = l0;\n"
    "    out1[0] = m1;\n"
    "    out1[1] = l1;\n"
    "  }\n"
    "#pragma unroll\n"
    "  for (int nt = 0; nt < 16; ++nt) {\n"
    "    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];\n"
    "    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];\n"
    "  }\n"
    "}\n"
    "\n"
    ;
static const char * BI_ATTN_H32_F32_SRC =
    "// --- F32 variant of the P1b H32 prefill attention kernel (BLOOD_ATTN_H32_F32) ---\n"
    "// kv_attn_partial_h32_f32: the kv_attn_partial_h32 body with the single-f16 Q and P\n"
    "// fragments replaced by split-f16 hi/lo pairs (h32_split2, the BI_KV_M_SRC scheme):\n"
    "// QK^T runs two mma per fragment (Qh.K + Ql.K) and P.V two mma (Ph.V + Pl.V), both\n"
    "// accumulating into the same f32 registers, so each dot matches an f32 dot to ~22\n"
    "// mantissa bits.  Scores, the online-softmax rescale, l and the dreg accumulators were\n"
    "// already f32, and the K/V int8 codes are exact in f16 either way, so the split is the\n"
    "// whole numerics delta.  Cost: ql adds 32 u32 a lane, hence __launch_bounds__(128, 2)\n"
    "// (2 blocks/SM instead of 3); smem (26,368 B), the partial layout\n"
    "// part[((pb*32+head)*groups+grp)*130], the grid and the launch args are unchanged.\n"
    "// Selected by bi_kv_attn_batch_h32 only when BLOOD_ATTN_H32_F32 is set; with the flag\n"
    "// off the shipped kv_attn_partial_h32 literal, its launch and its output are\n"
    "// byte-identical to main.  (Workplan 2.1; the m kernels already split like this.)\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(128, 2) void kv_attn_partial_h32_f32(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales,\n"
    "    long long fp4) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int qtiles = (int) ((nbatch + 3) >> 2);  // 4-position query tiles; grid.x = 2 * qtiles\n"
    "  const int kvh = blockIdx.x / qtiles;         // 0 / 1 (nbatch = 64: qtiles = 16, so /16 and -16*kvh, the old >>4 and &15)\n"
    "  const int tile = blockIdx.x - kvh * qtiles;   // 4-position query tile 0..qtiles-1\n"
    "  const int g4 = lane >> 2;\n"
    "  const int t4 = lane & 3;\n"
    "\n"
    "  const long long end_max = npos + nbatch - 1;\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = end_max - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > end_max) end = end_max;\n"
    "\n"
    "  const int pb = tile * 4 + warp;\n"
    "  const bool active = pb < nbatch;   // wide batches: the last tile can hold fewer than 4 live rows\n"
    "  const long long my_end = npos + pb;\n"
    "  const long long my_lo = (windowed != 0 && my_end > cap) ? (my_end - cap) : 0;\n"
    "\n"
    "  extern __shared__ char dynsm[];\n"
    "  unsigned * k16 = (unsigned *) (dynsm);                       // 32 cells x 68 words (64 code words + 4 pad)\n"
    "  unsigned short * v16t = (unsigned short *) (dynsm + 32 * H32_SK * 4);   // 128 dims x 34 halves (32 + 2 pad)\n"
    "  float * ksfb = (float *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2);       // 2 slots x 32 k scales + 2 x 32 v scales\n"
    "  signed char * rawt = (signed char *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2 + 512);  // 32 x 256 B raw K|V\n"
    "  __shared__ unsigned kv4_lut16[256];\n"
    "  __shared__ unsigned short kv4_slut[256];\n"
    "  if (fp4 == 1) {\n"
    "    kv4_lut_build((unsigned) tid, kv4_lut16, kv4_slut);\n"
    "    kv4_lut_build((unsigned) (tid + 128), kv4_lut16, kv4_slut);\n"
    "  }\n"
    "\n"
    "  // ---- Q A-fragments into registers: lane (g4, t4) holds the m16n8k16 A layout of rows g4 and\n"
    "  // g4+8 over all 8 k-chunks, hi and lo (same split as the shipped Q staging) ----\n"
    "  unsigned qh[8][4], ql[8][4];\n"
    "  {\n"
    "    const int qpos = active ? pb : 0;   // an inactive warp reads row 0; its partial is never written\n"
    "    const float * row0 = q + ((long long) qpos * 32 + (kvh * 16 + g4)) * 128;\n"
    "    const float * row1 = row0 + 8 * 128;\n"
    "#pragma unroll\n"
    "    for (int kc = 0; kc < 8; ++kc) {\n"
    "      const int k0 = kc * 16 + t4 * 2;\n"
    "      h32_split2(row0[k0], row0[k0 + 1], &qh[kc][0], &ql[kc][0]);\n"
    "      h32_split2(row1[k0], row1[k0 + 1], &qh[kc][1], &ql[kc][1]);\n"
    "      h32_split2(row0[k0 + 8], row0[k0 + 9], &qh[kc][2], &ql[kc][2]);\n"
    "      h32_split2(row1[k0 + 8], row1[k0 + 9], &qh[kc][3], &ql[kc][3]);\n"
    "    }\n"
    "  }\n"
    "\n"
    "  float m0 = -1.0e30f, m1 = -1.0e30f;\n"
    "  float l0 = 0.0f, l1 = 0.0f;\n"
    "  float dreg[64];\n"
    "#pragma unroll\n"
    "  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;\n"
    "\n"
    "  // dequant: thread -> (cell pair c0 = 2*(tid>>3), dim block d0 = 16*(tid&7))\n"
    "  const int c0 = (tid >> 3) * 2;\n"
    "  const int dblk = tid & 7;\n"
    "  const int d0 = dblk * 16;\n"
    "\n"
    "  // ---- tile loader: 128 threads x 4 pieces of 16 B = 512 pieces = 32 cells x (8 K + 8 V) ----\n"
    "  // piece p of a cell's 256-byte row: K pieces 0..7, V pieces 8..15; stored at\n"
    "  // (kind << 3) | (chunk ^ (cell & 7)) -- pieces XOR-swizzled by the row, so both the copy\n"
    "  // and the dequant piece reads are conflict-free.\n"
    "  const long long snap_base = (windowed != 0) ? ((npos - 1) % cap) : 0;\n"
    "  const int lr = tid >> 2;      // cell 0..31 (4 threads a cell)\n"
    "  const int lq = tid & 3;       // piece slot 0..3 -> pieces lq, lq+4, lq+8, lq+12\n"
    "  auto issue_tile = [&](long long ti, int sl) {\n"
    "    const long long p0s = begin + ti * 32;\n"
    "    long long pis = p0s + lr;\n"
    "    if (pis >= end) pis = begin;\n"
    "    const long long slots = (windowed != 0) ? (pis % cap) : pis;\n"
    "    if (fp4 == 1) {\n"
    "      // NVFP4 cell: 128 code bytes (K 64 | V 64) and 16 scale bytes (K 8 | V 8) a position, half\n"
    "      // the int8 tile's bytes; codes into rawt[0, 4096) with the same XOR piece swizzle (4 pieces\n"
    "      // a 64-B half), scales into rawt[4096, 5120) double-buffered 16 B a cell. A global layer\n"
    "      // never wraps, so there is no snapshot row to resolve here.\n"
    "      const signed char * c4 = cells + slots * 256 + kvh * 64;\n"
    "      const char * s4 = (const char *) scales + slots * 32 + kvh * 16;\n"
    "      const int sw = lr & 3;\n"
    "      h32_cp16(rawt + lr * 128 + (lq ^ sw) * 16, c4 + lq * 16);\n"
    "      h32_cp16(rawt + lr * 128 + 64 + (lq ^ sw) * 16, c4 + 128 + lq * 16);\n"
    "      if (lq == 0) {\n"
    "        h32_cp16(rawt + 4096 + sl * 512 + lr * 16, s4);\n"
    "        ksfb[sl * 64 + lr] = 1.0f;\n"
    "        ksfb[sl * 64 + 32 + lr] = 1.0f;\n"
    "      }\n"
    "      h32_cp_commit();\n"
    "      return;\n"
    "    }\n"
    "    const signed char * cps = cells + slots * 512;\n"
    "    const float * sps = scales + slots * 4;\n"
    "    if (snap_cells != 0 && windowed != 0 && pis < npos - 1) {\n"
    "      const long long ks = (slots - snap_base + cap) % cap;\n"
    "      if (ks < nbatch) { cps = snap_cells + ks * 512; sps = snap_scales + ks * 4; }\n"
    "    }\n"
    "#pragma unroll\n"
    "    for (int pi = 0; pi < 4; ++pi) {\n"
    "      const int piece = lq + pi * 4;\n"
    "      const int kind = piece >> 3;\n"
    "      const int ch = piece & 7;\n"
    "      const signed char * gsrc = cps + (kind ? (256 + kvh * 128) : (kvh * 128)) + ch * 16;\n"
    "      const int dstp = (kind << 3) + (ch ^ (lr & 7));\n"
    "      h32_cp16(rawt + lr * 256 + dstp * 16, gsrc);\n"
    "    }\n"
    "    if (lq == 0) {\n"
    "      ksfb[sl * 64 + lr] = sps[kvh];\n"
    "      ksfb[sl * 64 + 32 + lr] = sps[2 + kvh];\n"
    "    }\n"
    "    h32_cp_commit();\n"
    "  };\n"
    "\n"
    "  const long long ntiles = (end > begin) ? ((end - begin + 31) >> 5) : 0;\n"
    "  if (ntiles > 0) issue_tile(0, 0);\n"
    "  #pragma unroll 1\n"
    "  for (long long ti = 0; ti < ntiles; ++ti) {\n"
    "    const long long p0 = begin + ti * 32;\n"
    "    const int cur = (int) (ti & 1);\n"
    "    const float * ksf = ksfb + cur * 64;\n"
    "    const float * vsf = ksf + 32;\n"
    "    h32_cp_wait0();\n"
    "    __syncthreads();   // raw tile ti + scales in; every warp done with tile ti-1\n"
    "    // dequant raw -> padded k16 / v16t (same f16 values, same padded strides as v4):\n"
    "    // thread (c0, dblk) owns cells c0, c0+1 and dims d0..d0+15.  The K piece ch = dblk lands\n"
    "    // at k16[c][d0/2 .. d0/2+7] (16 codes = 8 u32 f16-pair words), the V piece 8+ch enters\n"
    "    // v16t[d0..d0+15][c].\n"
    "    if (fp4 == 1) {\n"
    "      // thread (c0, dblk) owns cells c0, c0+1 and dim group dblk (16 dims = one NVFP4 group):\n"
    "      // 8 code bytes and one scale byte a cell for K, and the same for V. The decoded values are\n"
    "      // exact f16 (E2M1 code x E4M3 scale), so the mma body below is the int8 one unchanged:\n"
    "      // ksf/vsf are 1.0 and the group scales are already in the values.\n"
    "      const int ch = dblk >> 1;            // 16-B piece in the 64-B K or V half\n"
    "      const int half = dblk & 1;           // which 8 bytes of that piece\n"
    "      const unsigned char * sb = (const unsigned char *) (rawt + 4096 + cur * 512);\n"
    "      const unsigned ks0 = (unsigned) kv4_slut[sb[c0 * 16 + dblk]];\n"
    "      const unsigned ks1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + dblk]];\n"
    "      const unsigned vs0 = (unsigned) kv4_slut[sb[c0 * 16 + 8 + dblk]];\n"
    "      const unsigned vs1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + 8 + dblk]];\n"
    "      const unsigned char * k0p = (const unsigned char *) (rawt + c0 * 128 + (ch ^ (c0 & 3)) * 16 + half * 8);\n"
    "      const unsigned char * k1p = (const unsigned char *) (rawt + (c0 + 1) * 128 + (ch ^ ((c0 + 1) & 3)) * 16 + half * 8);\n"
    "      const unsigned char * v0p = k0p + 64;\n"
    "      const unsigned char * v1p = k1p + 64;\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int j = 0; j < 8; ++j) {\n"
    "        kd0[j] = kv4_h2mul(kv4_lut16[k0p[j]], ks0);\n"
    "        kd1[j] = kv4_h2mul(kv4_lut16[k1p[j]], ks1);\n"
    "      }\n"
    "#pragma unroll\n"
    "      for (int j = 0; j < 8; ++j) {\n"
    "        const unsigned m0 = kv4_h2mul(kv4_lut16[v0p[j]], vs0);\n"
    "        const unsigned m1 = kv4_h2mul(kv4_lut16[v1p[j]], vs1);\n"
    "        *(unsigned *) (v16t + (size_t) (d0 + j * 2) * H32_SV + c0) = (m0 & 0xffffu) | (m1 << 16);\n"
    "        *(unsigned *) (v16t + (size_t) (d0 + j * 2 + 1) * H32_SV + c0) = (m0 >> 16) | (m1 & 0xffff0000u);\n"
    "      }\n"
    "    } else if (fp4 == 3) {\n"
    "      // vibe/kv-fp8: the raw E4M3 tile staged by the int8 path above; decode to f16 (exact)\n"
    "      // into the same k16/v16t layout, the cell scales riding in ksfb as usual.\n"
    "      const int ch = d0 >> 4;\n"
    "      const int krow0 = ch ^ (c0 & 7);\n"
    "      const int krow1 = ch ^ ((c0 + 1) & 7);\n"
    "      const unsigned char * rk = (const unsigned char *) rawt + c0 * 256;\n"
    "      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);\n"
    "      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);\n"
    "      unsigned wk[8];\n"
    "      h32_pack16_e8(ku0, wk);\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];\n"
    "      h32_pack16_e8(ku1, wk);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];\n"
    "      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */\n"
    "      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);\n"
    "      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);\n"
    "#pragma unroll\n"
    "      for (int di = 0; di < 16; ++di) {\n"
    "        const unsigned a = h32_e2h((unsigned char) h32_byte(kv0, di));\n"
    "        const unsigned b = h32_e2h((unsigned char) h32_byte(kv1, di));\n"
    "        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);\n"
    "        *dst = a | (b << 16);\n"
    "      }\n"
    "    } else {\n"
    "      const int ch = d0 >> 4;\n"
    "      const int krow0 = ch ^ (c0 & 7);\n"
    "      const int krow1 = ch ^ ((c0 + 1) & 7);\n"
    "      const signed char * rk = rawt + c0 * 256;\n"
    "      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);\n"
    "      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);\n"
    "      unsigned wk[8];\n"
    "      h32_pack16(ku0, wk);\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];\n"
    "      h32_pack16(ku1, wk);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];\n"
    "      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */\n"
    "      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);\n"
    "      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);\n"
    "#pragma unroll\n"
    "      for (int di = 0; di < 16; ++di) {\n"
    "        const unsigned a = h32_i2h(h32_byte(kv0, di));\n"
    "        const unsigned b = h32_i2h(h32_byte(kv1, di));\n"
    "        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);\n"
    "        *dst = a | (b << 16);\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();   // k16 / v16t ready\n"
    "    if (ti + 1 < ntiles) issue_tile(ti + 1, cur ^ 1);   // in flight during this tile's mma body\n"
    "\n"
    "    const int live = (int) (end - p0 < 32 ? end - p0 : 32);\n"
    "    const int my_live = (int) (my_end - p0 < 32 ? my_end - p0 : 32);\n"
    "    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);\n"
    "    if (my_live > 0) {\n"
    "      // ---- QK^T: 8 k-chunks of 16 dims x 4 n-tiles of 8 cells, hi and lo ----\n"
    "      float sf[4][4];\n"
    "#pragma unroll\n"
    "      for (int f = 0; f < 4; ++f) {\n"
    "        sf[f][0] = 0.0f; sf[f][1] = 0.0f; sf[f][2] = 0.0f; sf[f][3] = 0.0f;\n"
    "      }\n"
    "#pragma unroll\n"
    "      for (int kc = 0; kc < 8; ++kc) {\n"
    "        const unsigned ah0 = qh[kc][0];\n"
    "        const unsigned ah1 = qh[kc][1];\n"
    "        const unsigned ah2 = qh[kc][2];\n"
    "        const unsigned ah3 = qh[kc][3];\n"
    "        const unsigned al0 = ql[kc][0];\n"
    "        const unsigned al1 = ql[kc][1];\n"
    "        const unsigned al2 = ql[kc][2];\n"
    "        const unsigned al3 = ql[kc][3];\n"
    "#pragma unroll\n"
    "        for (int f = 0; f < 4; ++f) {\n"
    "          const int ncell = f * 8 + g4;\n"
    "          const unsigned * krow = k16 + (size_t) ncell * H32_SK;\n"
    "          const unsigned b0 = krow[kc * 8 + t4];\n"
    "          const unsigned b1 = krow[kc * 8 + t4 + 4];\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(ah0), \"r\"(ah1), \"r\"(ah2), \"r\"(ah3), \"r\"(b0), \"r\"(b1));\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(al0), \"r\"(al1), \"r\"(al2), \"r\"(al3), \"r\"(b0), \"r\"(b1));\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // ---- scores (K scale applied to the score), tile max, one rescale ----\n"
    "      // Mask non-live cells to -1e30 BEFORE the max, as the shipped kv_attn_partial does\n"
    "      // (mine[pi] = pi < np ? dot*scale : -1.0e30f): a dead cell (a future chunk position, a\n"
    "      // slot past `end` wrapped to `begin`, or a window `lo` cell) must never win the running\n"
    "      // max, or every live P = exp(s_live - m_dead) * vs underflows in the f16 P fragment and\n"
    "      // the row's output collapses to a/l ~ 0. The same predicate the P stage applies below.\n"
    "      // (8.90 parity fix carried into v5; the v4 kernel merged as 8.87 lacked it and its\n"
    "      // live-cache gate passed only because the random KV pattern never lets a dead cell win.)\n"
    "      float mx0 = -1.0e30f, mx1 = -1.0e30f;\n"
    "#pragma unroll\n"
    "      for (int f = 0; f < 4; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const bool lv0 = (n0     >= my_lo_off) && (n0     < my_live) && (n0     < live);\n"
    "        const bool lv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "        const float k0 = ksf[n0];\n"
    "        const float k1 = ksf[n0 + 1];\n"
    "        sf[f][0] = lv0 ? sf[f][0] * k0 : -1.0e30f;\n"
    "        sf[f][1] = lv1 ? sf[f][1] * k1 : -1.0e30f;\n"
    "        sf[f][2] = lv0 ? sf[f][2] * k0 : -1.0e30f;\n"
    "        sf[f][3] = lv1 ? sf[f][3] * k1 : -1.0e30f;\n"
    "        mx0 = fmaxf(mx0, fmaxf(sf[f][0], sf[f][1]));\n"
    "        mx1 = fmaxf(mx1, fmaxf(sf[f][2], sf[f][3]));\n"
    "      }\n"
    "      mx0 = h32_wmax(mx0);\n"
    "      mx1 = h32_wmax(mx1);\n"
    "      const float mn0 = fmaxf(m0, mx0);\n"
    "      const float mn1 = fmaxf(m1, mx1);\n"
    "      // v3: exact-equality skip (FlashInfer no_correction path).  When the tile max raises\n"
    "      // neither row's anchor the correction scale is exactly 1: skip both exps and all 64 dreg\n"
    "      // rescales.  The combined predicate is false on almost every tile once the running max\n"
    "      // has been set (the first few hundred cells), so the hot path pays one FSETP + BRA.\n"
    "      if (mn0 != m0 || mn1 != m1) {\n"
    "        const float rc0 = H32_EXP(m0 - mn0);\n"
    "        const float rc1 = H32_EXP(m1 - mn1);\n"
    "        l0 *= rc0;\n"
    "        l1 *= rc1;\n"
    "#pragma unroll\n"
    "        for (int nt = 0; nt < 16; ++nt) {\n"
    "          dreg[nt * 4 + 0] *= rc0;\n"
    "          dreg[nt * 4 + 1] *= rc0;\n"
    "          dreg[nt * 4 + 2] *= rc1;\n"
    "          dreg[nt * 4 + 3] *= rc1;\n"
    "        }\n"
    "        m0 = mn0;\n"
    "        m1 = mn1;\n"
    "      }\n"
    "\n"
    "      // ---- P (value scale folded in, split f16 hi/lo) + PV, two 16-cell k-steps ----\n"
    "#pragma unroll\n"
    "      for (int j = 0; j < 2; ++j) {\n"
    "        unsigned pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;\n"
    "        unsigned pl0 = 0u, pl1 = 0u, pl2 = 0u, pl3 = 0u;\n"
    "        float lsum0 = 0.0f, lsum1 = 0.0f;\n"
    "#pragma unroll\n"
    "        for (int fi = 0; fi < 2; ++fi) {\n"
    "          const int f = 2 * j + fi;\n"
    "          const int n0 = f * 8 + t4 * 2;\n"
    "          const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);\n"
    "          const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "          const float e00 = liv0 ? H32_EXP(sf[f][0] - m0) : 0.0f;\n"
    "          const float e01 = liv1 ? H32_EXP(sf[f][1] - m0) : 0.0f;\n"
    "          const float e10 = liv0 ? H32_EXP(sf[f][2] - m1) : 0.0f;\n"
    "          const float e11 = liv1 ? H32_EXP(sf[f][3] - m1) : 0.0f;\n"
    "          lsum0 += e00 + e01;\n"
    "          lsum1 += e10 + e11;\n"
    "          const float vs0 = vsf[n0];\n"
    "          const float vs1 = vsf[n0 + 1];\n"
    "          const float p00 = e00 * vs0;\n"
    "          const float p01 = e01 * vs1;\n"
    "          const float p10 = e10 * vs0;\n"
    "          const float p11 = e11 * vs1;\n"
    "          unsigned ha, hb, la, lb;\n"
    "          h32_split2(p00, p01, &ha, &la);\n"
    "          h32_split2(p10, p11, &hb, &lb);\n"
    "          if (fi == 0) {\n"
    "            pa0 = ha; pa1 = hb; pl0 = la; pl1 = lb;\n"
    "          } else {\n"
    "            pa2 = ha; pa3 = hb; pl2 = la; pl3 = lb;\n"
    "          }\n"
    "        }\n"
    "        l0 += h32_wsum(lsum0);\n"
    "        l1 += h32_wsum(lsum1);\n"
    "        const int vbase = j * 16;\n"
    "#pragma unroll\n"
    "        for (int nt = 0; nt < 16; ++nt) {\n"
    "          const int voff = nt * 8 + g4;\n"
    "          const unsigned bb0 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + t4 * 2);\n"
    "          const unsigned bb1 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + 8 + t4 * 2);\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                         \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                       : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(bb0), \"r\"(bb1));\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                         \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                       : \"r\"(pl0), \"r\"(pl1), \"r\"(pl2), \"r\"(pl3), \"r\"(bb0), \"r\"(bb1));\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "\n"
    "  // ---- epilogue: write the raw partial; kv_attn_combine_p64 divides by l ----\n"
    "  if (!active) return;   // wide batches: the last tile's dead rows write nothing\n"
    "  const int qh0 = kvh * 16 + g4;\n"
    "  const int qh1 = kvh * 16 + g4 + 8;\n"
    "  float * out0 = part + (((long long) pb * 32 + qh0) * groups + grp) * 130;\n"
    "  float * out1 = part + (((long long) pb * 32 + qh1) * groups + grp) * 130;\n"
    "  if (t4 == 0) {\n"
    "    out0[0] = m0;\n"
    "    out0[1] = l0;\n"
    "    out1[0] = m1;\n"
    "    out1[1] = l1;\n"
    "  }\n"
    "#pragma unroll\n"
    "  for (int nt = 0; nt < 16; ++nt) {\n"
    "    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];\n"
    "    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];\n"
    "  }\n"
    "}\n"
    "\n"
    ;


// --- R16 variant of the P1b H32 prefill attention kernel (BLOOD_ATTN_R16) ---
static const char * BI_ATTN_H32_R16_SRC =
    "// P1b 32-cell prefill attention kernel, R16 variant: kv_attn_partial_h32_r16, selected by\n"
    "// the BLOOD_ATTN_R16 env flag (default off) in bi_kv_attn_batch_h32.  Same body as\n"
    "// kv_attn_partial_h32 in BI_ATTN_H32_SRC above (macros and h32_* helpers are shared from\n"
    "// that part), with the query tile widened from R=4 to R=16 positions per block:\n"
    "// qtiles = ceil(nbatch/16), grid.x = 2 * qtiles, and each warp loops over the tile's 16\n"
    "// positions (rr = 0, 4, 8, 12; pb = tile*16 + warp + rr) instead of owning one position.\n"
    "// The block is not grown and the per-position registers are reused per loop pass, so\n"
    "// registers / smem (26,368 B) / occupancy match the R=4 kernel; the shipped R=4 kernel and\n"
    "// its launch stay byte-identical when the flag is off.\n"
    "\n"
    "extern \"C\" __global__ __launch_bounds__(128, 3) void kv_attn_partial_h32_r16(\n"
    "    const signed char * __restrict__ cells,\n"
    "    const float * __restrict__ scales,\n"
    "    const float * __restrict__ q,\n"
    "    float * __restrict__ part,\n"
    "    long long npos, long long cap, long long groups,\n"
    "    long long windowed, long long nbatch,\n"
    "    const signed char * __restrict__ snap_cells,\n"
    "    const float * __restrict__ snap_scales,\n"
    "    long long fp4) {\n"
    "  const int tid = threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int grp = blockIdx.y;\n"
    "  const int qtiles = (int) ((nbatch + 15) >> 4);  // 16-position query tiles; grid.x = 2 * qtiles\n"
    "  const int kvh = blockIdx.x / qtiles;         // 0 / 1 (two kv heads; the runtime divide decodes tile/kvh at any nbatch)\n"
    "  const int tile = blockIdx.x - kvh * qtiles;   // 16-position query tile 0..qtiles-1\n"
    "  const int g4 = lane >> 2;\n"
    "  const int t4 = lane & 3;\n"
    "\n"
    "  const long long end_max = npos + nbatch - 1;\n"
    "  const long long lo = (windowed != 0 && npos > cap) ? (npos - cap) : 0;\n"
    "  const long long span = end_max - lo;\n"
    "  const long long per = (span + groups - 1) / groups;\n"
    "  const long long begin = lo + (long long) grp * per;\n"
    "  long long end = begin + per;\n"
    "  if (end > end_max) end = end_max;\n"
    "\n"
    "  extern __shared__ char dynsm[];\n"
    "  unsigned * k16 = (unsigned *) (dynsm);                       // 32 cells x 68 words (64 code words + 4 pad)\n"
    "  unsigned short * v16t = (unsigned short *) (dynsm + 32 * H32_SK * 4);   // 128 dims x 34 halves (32 + 2 pad)\n"
    "  float * ksfb = (float *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2);       // 2 slots x 32 k scales + 2 x 32 v scales\n"
    "  signed char * rawt = (signed char *) (dynsm + 32 * H32_SK * 4 + 128 * H32_SV * 2 + 512);  // 32 x 256 B raw K|V\n"
    "  __shared__ unsigned kv4_lut16[256];\n"
    "  __shared__ unsigned short kv4_slut[256];\n"
    "  if (fp4 == 1) {\n"
    "    kv4_lut_build((unsigned) tid, kv4_lut16, kv4_slut);\n"
    "    kv4_lut_build((unsigned) (tid + 128), kv4_lut16, kv4_slut);\n"
    "  }\n"
    "\n"
    "  // ---- R16: per-warp position loop over this query tile's 16 positions ----------------\n"
    "  // The block is NOT grown (still 128 threads / 4 warps): warp w walks positions\n"
    "  // tile*16 + w + rr for rr in {0, 4, 8, 12}, so the four warps cover all 16 positions of the\n"
    "  // tile.  Each loop pass runs the shipped single-position body -- Q fragments in qh, the\n"
    "  // online-softmax m/l anchors and the 64 dreg accumulators, reused per pass -- and every K/V\n"
    "  // tile the block stages through the same cp.async + dequant smem pipeline is shared by the\n"
    "  // block's warps, so the register set, the 26,368 B of smem and the 128-thread /\n"
    "  // 3-blocks-per-SM occupancy (launch_bounds(128, 3)) are unchanged from the R=4 kernel; only\n"
    "  // the grid shrinks: grid.x = 2 * ceil(nbatch/16) query tiles instead of 2 * ceil(nbatch/4),\n"
    "  // a 4x cut in the query-tile count that re-reads the KV span (512 -> 128 tiles at\n"
    "  // nbatch = 2048; zz_s23_attn_r16.blood asserts the byte-count formula and this schedule).\n"
    "  for (int rr = 0; rr < 16; rr += 4) {\n"
    "  const int pb = tile * 16 + warp + rr;\n"
    "  const bool active = pb < nbatch;   // wide batches: the last tile can hold fewer than 16 live rows\n"
    "  const long long my_end = npos + pb;\n"
    "  const long long my_lo = (windowed != 0 && my_end > cap) ? (my_end - cap) : 0;\n"
    "\n"
    "  // ---- Q A-fragments into registers: lane (g4, t4) holds the m16n8k16 A layout of rows g4 and\n"
    "  // g4+8 over all 8 k-chunks, hi and lo (same split as the shipped Q staging) ----\n"
    "  unsigned qh[8][4];\n"
    "  {\n"
    "    const int qpos = active ? pb : 0;   // an inactive warp reads row 0; its partial is never written\n"
    "    const float * row0 = q + ((long long) qpos * 32 + (kvh * 16 + g4)) * 128;\n"
    "    const float * row1 = row0 + 8 * 128;\n"
    "#pragma unroll\n"
    "    for (int kc = 0; kc < 8; ++kc) {\n"
    "      const int k0 = kc * 16 + t4 * 2;\n"
    "      qh[kc][0] = h32_pack2(row0[k0], row0[k0 + 1]);\n"
    "      qh[kc][1] = h32_pack2(row1[k0], row1[k0 + 1]);\n"
    "      qh[kc][2] = h32_pack2(row0[k0 + 8], row0[k0 + 9]);\n"
    "      qh[kc][3] = h32_pack2(row1[k0 + 8], row1[k0 + 9]);\n"
    "    }\n"
    "  }\n"
    "\n"
    "  float m0 = -1.0e30f, m1 = -1.0e30f;\n"
    "  float l0 = 0.0f, l1 = 0.0f;\n"
    "  float dreg[64];\n"
    "#pragma unroll\n"
    "  for (int i = 0; i < 64; ++i) dreg[i] = 0.0f;\n"
    "\n"
    "  // dequant: thread -> (cell pair c0 = 2*(tid>>3), dim block d0 = 16*(tid&7))\n"
    "  const int c0 = (tid >> 3) * 2;\n"
    "  const int dblk = tid & 7;\n"
    "  const int d0 = dblk * 16;\n"
    "\n"
    "  // ---- tile loader: 128 threads x 4 pieces of 16 B = 512 pieces = 32 cells x (8 K + 8 V) ----\n"
    "  // piece p of a cell's 256-byte row: K pieces 0..7, V pieces 8..15; stored at\n"
    "  // (kind << 3) | (chunk ^ (cell & 7)) -- pieces XOR-swizzled by the row, so both the copy\n"
    "  // and the dequant piece reads are conflict-free.\n"
    "  const long long snap_base = (windowed != 0) ? ((npos - 1) % cap) : 0;\n"
    "  const int lr = tid >> 2;      // cell 0..31 (4 threads a cell)\n"
    "  const int lq = tid & 3;       // piece slot 0..3 -> pieces lq, lq+4, lq+8, lq+12\n"
    "  auto issue_tile = [&](long long ti, int sl) {\n"
    "    const long long p0s = begin + ti * 32;\n"
    "    long long pis = p0s + lr;\n"
    "    if (pis >= end) pis = begin;\n"
    "    const long long slots = (windowed != 0) ? (pis % cap) : pis;\n"
    "    if (fp4 == 1) {\n"
    "      // NVFP4 cell: 128 code bytes (K 64 | V 64) and 16 scale bytes (K 8 | V 8) a position, half\n"
    "      // the int8 tile's bytes; codes into rawt[0, 4096) with the same XOR piece swizzle (4 pieces\n"
    "      // a 64-B half), scales into rawt[4096, 5120) double-buffered 16 B a cell. A global layer\n"
    "      // never wraps, so there is no snapshot row to resolve here.\n"
    "      const signed char * c4 = cells + slots * 256 + kvh * 64;\n"
    "      const char * s4 = (const char *) scales + slots * 32 + kvh * 16;\n"
    "      const int sw = lr & 3;\n"
    "      h32_cp16(rawt + lr * 128 + (lq ^ sw) * 16, c4 + lq * 16);\n"
    "      h32_cp16(rawt + lr * 128 + 64 + (lq ^ sw) * 16, c4 + 128 + lq * 16);\n"
    "      if (lq == 0) {\n"
    "        h32_cp16(rawt + 4096 + sl * 512 + lr * 16, s4);\n"
    "        ksfb[sl * 64 + lr] = 1.0f;\n"
    "        ksfb[sl * 64 + 32 + lr] = 1.0f;\n"
    "      }\n"
    "      h32_cp_commit();\n"
    "      return;\n"
    "    }\n"
    "    const signed char * cps = cells + slots * 512;\n"
    "    const float * sps = scales + slots * 4;\n"
    "    if (snap_cells != 0 && windowed != 0 && pis < npos - 1) {\n"
    "      const long long ks = (slots - snap_base + cap) % cap;\n"
    "      if (ks < nbatch) { cps = snap_cells + ks * 512; sps = snap_scales + ks * 4; }\n"
    "    }\n"
    "#pragma unroll\n"
    "    for (int pi = 0; pi < 4; ++pi) {\n"
    "      const int piece = lq + pi * 4;\n"
    "      const int kind = piece >> 3;\n"
    "      const int ch = piece & 7;\n"
    "      const signed char * gsrc = cps + (kind ? (256 + kvh * 128) : (kvh * 128)) + ch * 16;\n"
    "      const int dstp = (kind << 3) + (ch ^ (lr & 7));\n"
    "      h32_cp16(rawt + lr * 256 + dstp * 16, gsrc);\n"
    "    }\n"
    "    if (lq == 0) {\n"
    "      ksfb[sl * 64 + lr] = sps[kvh];\n"
    "      ksfb[sl * 64 + 32 + lr] = sps[2 + kvh];\n"
    "    }\n"
    "    h32_cp_commit();\n"
    "  };\n"
    "\n"
    "  const long long ntiles = (end > begin) ? ((end - begin + 31) >> 5) : 0;\n"
    "  if (ntiles > 0) issue_tile(0, 0);\n"
    "  #pragma unroll 1\n"
    "  for (long long ti = 0; ti < ntiles; ++ti) {\n"
    "    const long long p0 = begin + ti * 32;\n"
    "    const int cur = (int) (ti & 1);\n"
    "    const float * ksf = ksfb + cur * 64;\n"
    "    const float * vsf = ksf + 32;\n"
    "    h32_cp_wait0();\n"
    "    __syncthreads();   // raw tile ti + scales in; every warp done with tile ti-1\n"
    "    // dequant raw -> padded k16 / v16t (same f16 values, same padded strides as v4):\n"
    "    // thread (c0, dblk) owns cells c0, c0+1 and dims d0..d0+15.  The K piece ch = dblk lands\n"
    "    // at k16[c][d0/2 .. d0/2+7] (16 codes = 8 u32 f16-pair words), the V piece 8+ch enters\n"
    "    // v16t[d0..d0+15][c].\n"
    "    if (fp4 == 1) {\n"
    "      // thread (c0, dblk) owns cells c0, c0+1 and dim group dblk (16 dims = one NVFP4 group):\n"
    "      // 8 code bytes and one scale byte a cell for K, and the same for V. The decoded values are\n"
    "      // exact f16 (E2M1 code x E4M3 scale), so the mma body below is the int8 one unchanged:\n"
    "      // ksf/vsf are 1.0 and the group scales are already in the values.\n"
    "      const int ch = dblk >> 1;            // 16-B piece in the 64-B K or V half\n"
    "      const int half = dblk & 1;           // which 8 bytes of that piece\n"
    "      const unsigned char * sb = (const unsigned char *) (rawt + 4096 + cur * 512);\n"
    "      const unsigned ks0 = (unsigned) kv4_slut[sb[c0 * 16 + dblk]];\n"
    "      const unsigned ks1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + dblk]];\n"
    "      const unsigned vs0 = (unsigned) kv4_slut[sb[c0 * 16 + 8 + dblk]];\n"
    "      const unsigned vs1 = (unsigned) kv4_slut[sb[(c0 + 1) * 16 + 8 + dblk]];\n"
    "      const unsigned char * k0p = (const unsigned char *) (rawt + c0 * 128 + (ch ^ (c0 & 3)) * 16 + half * 8);\n"
    "      const unsigned char * k1p = (const unsigned char *) (rawt + (c0 + 1) * 128 + (ch ^ ((c0 + 1) & 3)) * 16 + half * 8);\n"
    "      const unsigned char * v0p = k0p + 64;\n"
    "      const unsigned char * v1p = k1p + 64;\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int j = 0; j < 8; ++j) {\n"
    "        kd0[j] = kv4_h2mul(kv4_lut16[k0p[j]], ks0);\n"
    "        kd1[j] = kv4_h2mul(kv4_lut16[k1p[j]], ks1);\n"
    "      }\n"
    "#pragma unroll\n"
    "      for (int j = 0; j < 8; ++j) {\n"
    "        const unsigned m0 = kv4_h2mul(kv4_lut16[v0p[j]], vs0);\n"
    "        const unsigned m1 = kv4_h2mul(kv4_lut16[v1p[j]], vs1);\n"
    "        *(unsigned *) (v16t + (size_t) (d0 + j * 2) * H32_SV + c0) = (m0 & 0xffffu) | (m1 << 16);\n"
    "        *(unsigned *) (v16t + (size_t) (d0 + j * 2 + 1) * H32_SV + c0) = (m0 >> 16) | (m1 & 0xffff0000u);\n"
    "      }\n"
    "    } else if (fp4 == 3) {\n"
    "      // vibe/kv-fp8: the raw E4M3 tile staged by the int8 path above; decode to f16 (exact)\n"
    "      // into the same k16/v16t layout, the cell scales riding in ksfb as usual.\n"
    "      const int ch = d0 >> 4;\n"
    "      const int krow0 = ch ^ (c0 & 7);\n"
    "      const int krow1 = ch ^ ((c0 + 1) & 7);\n"
    "      const unsigned char * rk = (const unsigned char *) rawt + c0 * 256;\n"
    "      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);\n"
    "      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);\n"
    "      unsigned wk[8];\n"
    "      h32_pack16_e8(ku0, wk);\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];\n"
    "      h32_pack16_e8(ku1, wk);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];\n"
    "      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */\n"
    "      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);\n"
    "      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);\n"
    "#pragma unroll\n"
    "      for (int di = 0; di < 16; ++di) {\n"
    "        const unsigned a = h32_e2h((unsigned char) h32_byte(kv0, di));\n"
    "        const unsigned b = h32_e2h((unsigned char) h32_byte(kv1, di));\n"
    "        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);\n"
    "        *dst = a | (b << 16);\n"
    "      }\n"
    "    } else {\n"
    "      const int ch = d0 >> 4;\n"
    "      const int krow0 = ch ^ (c0 & 7);\n"
    "      const int krow1 = ch ^ ((c0 + 1) & 7);\n"
    "      const signed char * rk = rawt + c0 * 256;\n"
    "      const uint4 ku0 = *(const uint4 *) (rk + krow0 * 16);\n"
    "      const uint4 ku1 = *(const uint4 *) (rk + 256 + krow1 * 16);\n"
    "      unsigned wk[8];\n"
    "      h32_pack16(ku0, wk);\n"
    "      unsigned * kd0 = k16 + (size_t) c0 * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd0[q] = wk[q];\n"
    "      h32_pack16(ku1, wk);\n"
    "      unsigned * kd1 = k16 + (size_t) (c0 + 1) * H32_SK + (d0 >> 1);\n"
    "      for (int q = 0; q < 8; ++q) kd1[q] = wk[q];\n"
    "      /* V: the same 16 dims of cells c0, c0+1 from V piece 8+ch -> v16t[d][c] */\n"
    "      const uint4 kv0 = *(const uint4 *) (rk + (8 + krow0) * 16);\n"
    "      const uint4 kv1 = *(const uint4 *) (rk + 256 + (8 + krow1) * 16);\n"
    "#pragma unroll\n"
    "      for (int di = 0; di < 16; ++di) {\n"
    "        const unsigned a = h32_i2h(h32_byte(kv0, di));\n"
    "        const unsigned b = h32_i2h(h32_byte(kv1, di));\n"
    "        unsigned * dst = (unsigned *) (v16t + (size_t) (d0 + di) * H32_SV + c0);\n"
    "        *dst = a | (b << 16);\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();   // k16 / v16t ready\n"
    "    if (ti + 1 < ntiles) issue_tile(ti + 1, cur ^ 1);   // in flight during this tile's mma body\n"
    "\n"
    "    const int live = (int) (end - p0 < 32 ? end - p0 : 32);\n"
    "    const int my_live = (int) (my_end - p0 < 32 ? my_end - p0 : 32);\n"
    "    const int my_lo_off = (int) (p0 < my_lo ? my_lo - p0 : 0);\n"
    "    if (my_live > 0) {\n"
    "      // ---- QK^T: 8 k-chunks of 16 dims x 4 n-tiles of 8 cells, hi and lo ----\n"
    "      float sf[4][4];\n"
    "#pragma unroll\n"
    "      for (int f = 0; f < 4; ++f) {\n"
    "        sf[f][0] = 0.0f; sf[f][1] = 0.0f; sf[f][2] = 0.0f; sf[f][3] = 0.0f;\n"
    "      }\n"
    "#pragma unroll\n"
    "      for (int kc = 0; kc < 8; ++kc) {\n"
    "        const unsigned ah0 = qh[kc][0];\n"
    "        const unsigned ah1 = qh[kc][1];\n"
    "        const unsigned ah2 = qh[kc][2];\n"
    "        const unsigned ah3 = qh[kc][3];\n"
    "#pragma unroll\n"
    "        for (int f = 0; f < 4; ++f) {\n"
    "          const int ncell = f * 8 + g4;\n"
    "          const unsigned * krow = k16 + (size_t) ncell * H32_SK;\n"
    "          const unsigned b0 = krow[kc * 8 + t4];\n"
    "          const unsigned b1 = krow[kc * 8 + t4 + 4];\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(sf[f][0]), \"+f\"(sf[f][1]), \"+f\"(sf[f][2]), \"+f\"(sf[f][3])\n"
    "                       : \"r\"(ah0), \"r\"(ah1), \"r\"(ah2), \"r\"(ah3), \"r\"(b0), \"r\"(b1));\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // ---- scores (K scale applied to the score), tile max, one rescale ----\n"
    "      // Mask non-live cells to -1e30 BEFORE the max, as the shipped kv_attn_partial does\n"
    "      // (mine[pi] = pi < np ? dot*scale : -1.0e30f): a dead cell (a future chunk position, a\n"
    "      // slot past `end` wrapped to `begin`, or a window `lo` cell) must never win the running\n"
    "      // max, or every live P = exp(s_live - m_dead) * vs underflows in the f16 P fragment and\n"
    "      // the row's output collapses to a/l ~ 0. The same predicate the P stage applies below.\n"
    "      // (8.90 parity fix carried into v5; the v4 kernel merged as 8.87 lacked it and its\n"
    "      // live-cache gate passed only because the random KV pattern never lets a dead cell win.)\n"
    "      float mx0 = -1.0e30f, mx1 = -1.0e30f;\n"
    "#pragma unroll\n"
    "      for (int f = 0; f < 4; ++f) {\n"
    "        const int n0 = f * 8 + t4 * 2;\n"
    "        const bool lv0 = (n0     >= my_lo_off) && (n0     < my_live) && (n0     < live);\n"
    "        const bool lv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "        const float k0 = ksf[n0];\n"
    "        const float k1 = ksf[n0 + 1];\n"
    "        sf[f][0] = lv0 ? sf[f][0] * k0 : -1.0e30f;\n"
    "        sf[f][1] = lv1 ? sf[f][1] * k1 : -1.0e30f;\n"
    "        sf[f][2] = lv0 ? sf[f][2] * k0 : -1.0e30f;\n"
    "        sf[f][3] = lv1 ? sf[f][3] * k1 : -1.0e30f;\n"
    "        mx0 = fmaxf(mx0, fmaxf(sf[f][0], sf[f][1]));\n"
    "        mx1 = fmaxf(mx1, fmaxf(sf[f][2], sf[f][3]));\n"
    "      }\n"
    "      mx0 = h32_wmax(mx0);\n"
    "      mx1 = h32_wmax(mx1);\n"
    "      const float mn0 = fmaxf(m0, mx0);\n"
    "      const float mn1 = fmaxf(m1, mx1);\n"
    "      // v3: exact-equality skip (FlashInfer no_correction path).  When the tile max raises\n"
    "      // neither row's anchor the correction scale is exactly 1: skip both exps and all 64 dreg\n"
    "      // rescales.  The combined predicate is false on almost every tile once the running max\n"
    "      // has been set (the first few hundred cells), so the hot path pays one FSETP + BRA.\n"
    "      if (mn0 != m0 || mn1 != m1) {\n"
    "        const float rc0 = H32_EXP(m0 - mn0);\n"
    "        const float rc1 = H32_EXP(m1 - mn1);\n"
    "        l0 *= rc0;\n"
    "        l1 *= rc1;\n"
    "#pragma unroll\n"
    "        for (int nt = 0; nt < 16; ++nt) {\n"
    "          dreg[nt * 4 + 0] *= rc0;\n"
    "          dreg[nt * 4 + 1] *= rc0;\n"
    "          dreg[nt * 4 + 2] *= rc1;\n"
    "          dreg[nt * 4 + 3] *= rc1;\n"
    "        }\n"
    "        m0 = mn0;\n"
    "        m1 = mn1;\n"
    "      }\n"
    "\n"
    "      // ---- P (value scale folded in, single f16) + PV, two 16-cell k-steps ----\n"
    "#pragma unroll\n"
    "      for (int j = 0; j < 2; ++j) {\n"
    "        unsigned pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;\n"
    "        float lsum0 = 0.0f, lsum1 = 0.0f;\n"
    "#pragma unroll\n"
    "        for (int fi = 0; fi < 2; ++fi) {\n"
    "          const int f = 2 * j + fi;\n"
    "          const int n0 = f * 8 + t4 * 2;\n"
    "          const bool liv0 = (n0 >= my_lo_off) && (n0 < my_live) && (n0 < live);\n"
    "          const bool liv1 = (n0 + 1 >= my_lo_off) && (n0 + 1 < my_live) && (n0 + 1 < live);\n"
    "          const float e00 = liv0 ? H32_EXP(sf[f][0] - m0) : 0.0f;\n"
    "          const float e01 = liv1 ? H32_EXP(sf[f][1] - m0) : 0.0f;\n"
    "          const float e10 = liv0 ? H32_EXP(sf[f][2] - m1) : 0.0f;\n"
    "          const float e11 = liv1 ? H32_EXP(sf[f][3] - m1) : 0.0f;\n"
    "          lsum0 += e00 + e01;\n"
    "          lsum1 += e10 + e11;\n"
    "          const float vs0 = vsf[n0];\n"
    "          const float vs1 = vsf[n0 + 1];\n"
    "          const float p00 = e00 * vs0;\n"
    "          const float p01 = e01 * vs1;\n"
    "          const float p10 = e10 * vs0;\n"
    "          const float p11 = e11 * vs1;\n"
    "          const unsigned ha = h32_pack2(p00, p01);\n"
    "          const unsigned hb = h32_pack2(p10, p11);\n"
    "          if (fi == 0) {\n"
    "            pa0 = ha;\n"
    "            pa1 = hb;\n"
    "          } else {\n"
    "            pa2 = ha;\n"
    "            pa3 = hb;\n"
    "          }\n"
    "        }\n"
    "        l0 += h32_wsum(lsum0);\n"
    "        l1 += h32_wsum(lsum1);\n"
    "        const int vbase = j * 16;\n"
    "#pragma unroll\n"
    "        for (int nt = 0; nt < 16; ++nt) {\n"
    "          const int voff = nt * 8 + g4;\n"
    "          const unsigned bb0 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + t4 * 2);\n"
    "          const unsigned bb1 = *(const unsigned *) (v16t + (size_t) voff * H32_SV + vbase + 8 + t4 * 2);\n"
    "          asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "                       \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                       : \"+f\"(dreg[nt * 4 + 0]), \"+f\"(dreg[nt * 4 + 1]),\n"
    "                         \"+f\"(dreg[nt * 4 + 2]), \"+f\"(dreg[nt * 4 + 3])\n"
    "                       : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(bb0), \"r\"(bb1));\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "\n"
    "  // ---- epilogue: write the raw partial; kv_attn_combine_p64 divides by l ----\n"
    "  if (!active) continue;   // wide batches: this loop pass's dead row writes nothing\n"
    "  const int qh0 = kvh * 16 + g4;\n"
    "  const int qh1 = kvh * 16 + g4 + 8;\n"
    "  float * out0 = part + (((long long) pb * 32 + qh0) * groups + grp) * 130;\n"
    "  float * out1 = part + (((long long) pb * 32 + qh1) * groups + grp) * 130;\n"
    "  if (t4 == 0) {\n"
    "    out0[0] = m0;\n"
    "    out0[1] = l0;\n"
    "    out1[0] = m1;\n"
    "    out1[1] = l1;\n"
    "  }\n"
    "#pragma unroll\n"
    "  for (int nt = 0; nt < 16; ++nt) {\n"
    "    out0[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 0];\n"
    "    out0[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 1];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 0] = dreg[nt * 4 + 2];\n"
    "    out1[2 + nt * 8 + t4 * 2 + 1] = dreg[nt * 4 + 3];\n"
    "  }\n"
    "  }   // rr: next position of this 16-position query tile\n"
    "}\n";


// --- P3 W4A4 prefill: activation quantizer + block-scaled FP4 GEMM (a4) ---
static const char * BI_A4_SRC =
    "// fourlane-s4-forward-evidence/prefill-w4a4/a4_kernel.cu\n"
    "//\n"
    "// P3 (W4A4 prefill): a block-scaled FP4 x FP4 tensor-core GEMM for sm_120\n"
    "// (mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col\n"
    "// .f32.e2m1.e2m1.f32.ue4m3), plus the per-row activation quantizer and a\n"
    "// scalar reference kernel.\n"
    "//\n"
    "// The design is the basalt fp4_dense.js tile (`~/refs/basalt/src/prefill/\n"
    "// fp4_dense.cu`): 128 weight rows x 64 tokens a block, 8 warps, K chunk 128\n"
    "// values (2 x k64), 4 stages of cp.async, ldmatrix.x4 fragments, the ull\n"
    "// fragment/scale mapping copied from fp4_dense_tile.cuh:130-190 and the mma\n"
    "// asm from fp4_dense.cu:112-120. What is not basalt: basalt feeds the tile\n"
    "// through TMA + mbarrier and bf16 output slabs; this kernel runs a cp.async\n"
    "// ring (the p64/w4a16 pattern) and a plain f32 [tokens][rows] epilogue.\n"
    "//\n"
    "// Code order convention (see the study in README.md): the pack's device codes\n"
    "// are the pack-swizzle of the on-disk plain k order -- device byte j of an\n"
    "// 8-byte (16-value) group holds plain pair q(j) with\n"
    "//   q = {0, 4, 1, 5, 2, 6, 3, 7}  (j = 0..7; pair p = k values 2p, 2p+1).\n"
    "// The m16n8k64 fragment reads fragment byte offset o as k' = 2o, 2o+1, so the\n"
    "// weight device plane is read linearly (no byte shuffle) and the activation\n"
    "// quantizer writes its 8 code bytes a group in the same order: byte j holds\n"
    "// pair q(j). Both operands then meet at the same true k for every k' and the\n"
    "// group scale (8 device bytes = 16 values) is the same group on both sides.\n"
    "//\n"
    "// Activation scales: one ue4m3 a 16-value group, and one f32 per token gs[t]:\n"
    "//   g = amax/(6*448) (dynamic, or fixed_g[t] when supplied)\n"
    "//   sb = e4m3_satfinite(m * (1/g) / 6),  sd = e4m3(sb), inv = 1/(sd*g)\n"
    "//   code = e2m1(v * inv)    -- basalt fp4_dense_quant.cu:29-51.\n"
    "// The product then is y[t][r] = ts * gs[t] * sum_k dequant_w * dequant_x.\n"
    "\n"
    "#define A4_BR 128\n"
    "#define A4_BT 64\n"
    "#define A4_THREADS 256\n"
    "#define A4_ST 4\n"
    "#define A4_PF 3\n"
    "#define A4_CH 128\n"
    "#define A4_GB 64\n"
    "#define A4_SC 8\n"
    "#define A4_SMEM (A4_ST * (A4_BR * A4_GB + A4_BR * A4_SC + A4_BT * A4_GB + A4_BT * A4_SC))\n"
    "\n"
    "__device__ __forceinline__ float a4_abs(float v) { return v < 0.0f ? -v : v; }\n"
    "\n"
    "// ---- activation quantizer: one block a token row, 256 threads -----------------\n"
    "extern \"C\" __global__ __launch_bounds__(A4_THREADS) void a4_quantize_rows(\n"
    "    const float * __restrict__ x,\n"
    "    unsigned char * __restrict__ codes,\n"
    "    unsigned char * __restrict__ scales,\n"
    "    float * __restrict__ gs,\n"
    "    int cols, int tokens, const float * __restrict__ fixed_g) {\n"
    "  const int t = (int) blockIdx.x;\n"
    "  if (t >= tokens) return;\n"
    "  const int tid = (int) threadIdx.x;\n"
    "  const int lane = tid & 31;\n"
    "  const int warp = tid >> 5;\n"
    "  const int nb = cols >> 4;\n"
    "  const float * xr = x + (long long) t * cols;\n"
    "  __shared__ float smax[8];\n"
    "  float amax = 0.0f;\n"
    "  for (int g = tid; g < nb; g += A4_THREADS) {\n"
    "    const float * p = xr + (long long) g * 16;\n"
    "    const float4 a = *(const float4 *) p;\n"
    "    const float4 b = *(const float4 *) (p + 4);\n"
    "    const float4 c = *(const float4 *) (p + 8);\n"
    "    const float4 d = *(const float4 *) (p + 12);\n"
    "    const float v[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,\n"
    "                         c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < 16; ++i) {\n"
    "      const float av = a4_abs(v[i]);\n"
    "      if (av > amax) amax = av;\n"
    "    }\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int o = 16; o > 0; o >>= 1) {\n"
    "    const float o2 = __shfl_xor_sync(0xffffffffu, amax, o);\n"
    "    if (o2 > amax) amax = o2;\n"
    "  }\n"
    "  if (lane == 0) smax[warp] = amax;\n"
    "  __syncthreads();\n"
    "  if (tid == 0) {\n"
    "    float m = smax[0];\n"
    "    #pragma unroll\n"
    "    for (int i = 1; i < 8; ++i) if (smax[i] > m) m = smax[i];\n"
    "    smax[0] = m;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float amax_all = smax[0];\n"
    "  float g;\n"
    "  if (fixed_g != 0) g = fixed_g[t];\n"
    "  else g = amax_all * (1.0f / (6.0f * 448.0f));\n"
    "  if (tid == 0) gs[t] = g;\n"
    "  const float inv_g = (g > 0.0f) ? (1.0f / g) : 0.0f;\n"
    "  for (int gi = tid; gi < nb; gi += A4_THREADS) {\n"
    "    const float * p = xr + (long long) gi * 16;\n"
    "    const float4 a = *(const float4 *) p;\n"
    "    const float4 b = *(const float4 *) (p + 4);\n"
    "    const float4 c = *(const float4 *) (p + 8);\n"
    "    const float4 d = *(const float4 *) (p + 12);\n"
    "    float v[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,\n"
    "                   c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};\n"
    "    float m = 0.0f;\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < 16; ++i) {\n"
    "      const float av = a4_abs(v[i]);\n"
    "      if (av > m) m = av;\n"
    "    }\n"
    "    unsigned short sb16 = 0;\n"
    "    const float q = m * inv_g * (1.0f / 6.0f);\n"
    "    asm(\"cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\" : \"=h\"(sb16) : \"f\"(0.0f), \"f\"(q));\n"
    "    const unsigned sb = (unsigned) (sb16 & 0xffu);\n"
    "    unsigned h2 = 0;\n"
    "    asm(\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(h2) : \"h\"((unsigned short) (sb | (sb << 8))));\n"
    "    const unsigned short lo = (unsigned short) (h2 & 0xffffu);\n"
    "    float sd = 0.0f;\n"
    "    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(sd) : \"h\"(lo));\n"
    "    const float sd_g = sd * g;\n"
    "    const float raw_inv = sd_g > 0.0f ? (1.0f / sd_g) : 0.0f;\n"
    "    float inv = 0.0f;\n"
    "    if (raw_inv > 0.0f && raw_inv <= 3.0e38f) inv = raw_inv;\n"
    "    unsigned w0 = 0u, w1 = 0u;\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 8; ++j) {\n"
    "      const int pidx = (j & 1) * 4 + (j >> 1);   // device byte j carries plain pair pidx\n"
    "      unsigned short cc;\n"
    "      asm(\"{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\"\n"
    "          : \"=h\"(cc) : \"f\"(v[2 * pidx] * inv), \"f\"(v[2 * pidx + 1] * inv));\n"
    "      const unsigned byte = (unsigned) (cc & 0xffu);\n"
    "      if (j < 4) w0 |= byte << (8 * j);\n"
    "      else w1 |= byte << (8 * (j - 4));\n"
    "    }\n"
    "    unsigned char * cro = codes + (long long) t * (cols >> 1) + (long long) gi * 8;\n"
    "    *(unsigned *) cro = w0;\n"
    "    *(unsigned *) (cro + 4) = w1;\n"
    "    scales[(long long) t * nb + gi] = (unsigned char) sb;\n"
    "  }\n"
    "}\n"
    "\n"
    "// ---- the W4A4 GEMM ------------------------------------------------------------\n"
    "__device__ __forceinline__ unsigned a4_smem(const void * p) {\n"
    "  return (unsigned) __cvta_generic_to_shared(p);\n"
    "}\n"
    "__device__ __forceinline__ void a4_cp16(unsigned d, const void * s, bool live) {\n"
    "  if (live) asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" :: \"r\"(d), \"l\"(s));\n"
    "  else asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, 0;\\n\" :: \"r\"(d), \"l\"(s));\n"
    "}\n"
    "__device__ __forceinline__ void a4_cp8(unsigned d, const void * s, bool live) {\n"
    "  if (live) asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8;\\n\" :: \"r\"(d), \"l\"(s));\n"
    "  else asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8, 0;\\n\" :: \"r\"(d), \"l\"(s));\n"
    "}\n"
    "__device__ __forceinline__ void a4_commit(void) {\n"
    "  asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");\n"
    "}\n"
    "template <int N>\n"
    "__device__ __forceinline__ void a4_wait(void) {\n"
    "  asm volatile(\"cp.async.wait_group %0;\\n\" :: \"n\"(N) : \"memory\");\n"
    "}\n"
    "__device__ __forceinline__ void a4_ldmatrix_x4(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3,\n"
    "                                               unsigned addr) {\n"
    "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n\"\n"
    "               : \"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3)\n"
    "               : \"r\"(addr));\n"
    "}\n"
    "__device__ __forceinline__ void a4_mma(float * c, const unsigned * a, unsigned b0, unsigned b1,\n"
    "                                       unsigned sfa, unsigned sfb) {\n"
    "  constexpr unsigned short kId = 0;\n"
    "  asm volatile(\"mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 \"\n"
    "               \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\\n\"\n"
    "               : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n"
    "               : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1), \"r\"(sfa), \"h\"(kId), \"h\"(kId),\n"
    "                 \"r\"(sfb), \"h\"(kId), \"h\"(kId));\n"
    "}\n"
    "\n"
    "// rows: weight rows (any >= 1), cols: K (multiple of 128).  tokens: any >= 1.\n"
    "// wcodes/wscales: the pack's device plane [rows][cols/2] / [rows][cols/16].\n"
    "// acodes/ascales: a4_quantize_rows output [tokens][cols/2] / [tokens][cols/16],\n"
    "// gs: [tokens].  y: [tokens][rows] f32.\n"
    "extern \"C\" __global__ __launch_bounds__(A4_THREADS, 1) void gemm_nvfp4_a4(\n"
    "    const unsigned char * __restrict__ wcodes,\n"
    "    const unsigned char * __restrict__ wscales,\n"
    "    const unsigned char * __restrict__ acodes,\n"
    "    const unsigned char * __restrict__ ascales,\n"
    "    const float * __restrict__ gs,\n"
    "    float * __restrict__ y,\n"
    "    int rows, int cols, float ts, int tokens) {\n"
    "  const int tid = (int) threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int tok_tiles = (tokens + A4_BT - 1) / A4_BT;\n"
    "  const int tok_tile = (int) blockIdx.x % tok_tiles;\n"
    "  const int row_tile = (int) blockIdx.x / tok_tiles;\n"
    "  const int first = row_tile * A4_BR;\n"
    "  const int token_begin = tok_tile * A4_BT;\n"
    "  const int ngroups = cols >> 4;\n"
    "  const int nchunk = cols >> 7;\n"
    "  const long long halfcols = (long long) (cols >> 1);\n"
    "\n"
    "  extern __shared__ __align__(16) unsigned char a4_buf[];\n"
    "  unsigned char * swc = a4_buf;                                          // ST * 128 * 64\n"
    "  unsigned char * sws = swc + A4_ST * A4_BR * A4_GB;                     // ST * 128 * 8\n"
    "  unsigned char * sac = sws + A4_ST * A4_BR * A4_SC;                     // ST * 64 * 64\n"
    "  unsigned char * sas = sac + A4_ST * A4_BT * A4_GB;                     // ST * 64 * 8\n"
    "\n"
    "  auto a4_stage = [&](int c, int slot) {\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 2; ++k) {\n"
    "      const int p = tid + k * A4_THREADS;\n"
    "      const int r = p >> 2;\n"
    "      const int j = p & 3;\n"
    "      const int grow = first + r;\n"
    "      const long long off = (long long) c * A4_GB + (long long) j * 16;\n"
    "      const bool live = (grow < rows) && (off + 16 <= halfcols);\n"
    "      const unsigned char * src = wcodes + (live ? (long long) grow * halfcols + off : 0);\n"
    "      const int swz = j ^ ((r >> 1) & 3);\n"
    "      a4_cp16(a4_smem(swc + slot * (A4_BR * A4_GB) + r * A4_GB + swz * 16), src, live);\n"
    "    }\n"
    "    {\n"
    "      const int r = tid >> 2;\n"
    "      const int j = tid & 3;\n"
    "      const int gtok = token_begin + r;\n"
    "      const long long off = (long long) c * A4_GB + (long long) j * 16;\n"
    "      const bool live = (gtok < tokens) && (off + 16 <= halfcols);\n"
    "      const unsigned char * src = acodes + (live ? (long long) gtok * halfcols + off : 0);\n"
    "      const int swz = j ^ ((r >> 1) & 3);\n"
    "      a4_cp16(a4_smem(sac + slot * (A4_BT * A4_GB) + r * A4_GB + swz * 16), src, live);\n"
    "    }\n"
    "    if (tid < A4_BR) {\n"
    "      const int r = tid;\n"
    "      const int grow = first + r;\n"
    "      const long long off = (long long) c * A4_SC;\n"
    "      const bool live = (grow < rows) && (off + A4_SC <= (long long) ngroups);\n"
    "      const unsigned char * src = wscales + (live ? (long long) grow * ngroups + off : 0);\n"
    "      a4_cp8(a4_smem(sws + slot * (A4_BR * A4_SC) + r * A4_SC), src, live);\n"
    "    }\n"
    "    if (tid < A4_BT) {\n"
    "      const int r = tid;\n"
    "      const int gtok = token_begin + r;\n"
    "      const long long off = (long long) c * A4_SC;\n"
    "      const bool live = (gtok < tokens) && (off + A4_SC <= (long long) ngroups);\n"
    "      const unsigned char * src = ascales + (live ? (long long) gtok * ngroups + off : 0);\n"
    "      a4_cp8(a4_smem(sas + slot * (A4_BT * A4_SC) + r * A4_SC), src, live);\n"
    "    }\n"
    "    a4_commit();\n"
    "  };\n"
    "\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < A4_PF; ++i) {\n"
    "    if (i < nchunk) a4_stage(i, i);\n"
    "    else a4_commit();\n"
    "  }\n"
    "\n"
    "  float acc[4][2][4];\n"
    "  #pragma unroll\n"
    "  for (int mm = 0; mm < 4; ++mm)\n"
    "    #pragma unroll\n"
    "    for (int mn = 0; mn < 2; ++mn)\n"
    "      #pragma unroll\n"
    "      for (int e = 0; e < 4; ++e) acc[mm][mn][e] = 0.0f;\n"
    "\n"
    "  // fragment constants (fp4_dense_tile.cuh:130-137)\n"
    "  const int a_matrix = lane >> 3;\n"
    "  const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);\n"
    "  const int a_column_byte = (a_matrix >> 1) * 16;\n"
    "  const int b_row_offset = (lane & 7) + ((lane >> 4) * 8);\n"
    "  const int b_column_byte = ((lane >> 3) & 1) * 16;\n"
    "  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);\n"
    "  const int sfb_row = lane >> 2;\n"
    "\n"
    "  for (int c = 0; c < nchunk; ++c) {\n"
    "    const int slot = c % A4_ST;\n"
    "    a4_wait<A4_PF - 1>();\n"
    "    __syncthreads();\n"
    "    const unsigned char * wc = swc + slot * (A4_BR * A4_GB);\n"
    "    const unsigned char * ws = sws + slot * (A4_BR * A4_SC);\n"
    "    const unsigned char * ac = sac + slot * (A4_BT * A4_GB);\n"
    "    const unsigned char * as = sas + slot * (A4_BT * A4_SC);\n"
    "    #pragma unroll\n"
    "    for (int k64 = 0; k64 < 2; ++k64) {\n"
    "      unsigned af[4][4];\n"
    "      #pragma unroll\n"
    "      for (int mm = 0; mm < 4; ++mm) {\n"
    "        const int row = mm * 16 + a_row_offset;\n"
    "        const int lb = k64 * 32 + a_column_byte;\n"
    "        const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);\n"
    "        a4_ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], a4_smem(ac + row * A4_GB + pb));\n"
    "      }\n"
    "      unsigned asc[4];\n"
    "      #pragma unroll\n"
    "      for (int mm = 0; mm < 4; ++mm)\n"
    "        asc[mm] = *(const unsigned *) (as + (mm * 16 + sfa_row) * A4_SC + k64 * 4);\n"
    "      unsigned bf[2][2];\n"
    "      {\n"
    "        const int row = warp * 16 + b_row_offset;\n"
    "        const int lb = k64 * 32 + b_column_byte;\n"
    "        const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);\n"
    "        a4_ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], a4_smem(wc + row * A4_GB + pb));\n"
    "      }\n"
    "      unsigned bsc[2];\n"
    "      #pragma unroll\n"
    "      for (int mn = 0; mn < 2; ++mn)\n"
    "        bsc[mn] = *(const unsigned *) (ws + (warp * 16 + mn * 8 + sfb_row) * A4_SC + k64 * 4);\n"
    "      #pragma unroll\n"
    "      for (int mm = 0; mm < 4; ++mm)\n"
    "        #pragma unroll\n"
    "        for (int mn = 0; mn < 2; ++mn)\n"
    "          a4_mma(acc[mm][mn], af[mm], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);\n"
    "    }\n"
    "    const int cnext = c + A4_PF;\n"
    "    if (cnext < nchunk) a4_stage(cnext, cnext % A4_ST);\n"
    "    else a4_commit();\n"
    "  }\n"
    "  a4_wait<0>();\n"
    "\n"
    "  // epilogue: d[0],d[1] = token (lane>>2), weight rows 2t4, 2t4+1 of the\n"
    "  // fragment; d[2],d[3] = token (lane>>2)+8 (fp4_dense_tile.cuh:265-285).\n"
    "  #pragma unroll\n"
    "  for (int mm = 0; mm < 4; ++mm) {\n"
    "    const int t0 = token_begin + mm * 16 + (lane >> 2);\n"
    "    const int t1 = t0 + 8;\n"
    "    const float g0 = (t0 < tokens) ? gs[t0] * ts : 0.0f;\n"
    "    const float g1 = (t1 < tokens) ? gs[t1] * ts : 0.0f;\n"
    "    #pragma unroll\n"
    "    for (int mn = 0; mn < 2; ++mn) {\n"
    "      const int r = first + warp * 16 + mn * 8 + 2 * (lane & 3);\n"
    "      if (r < rows) {\n"
    "        if (t0 < tokens) y[(long long) t0 * rows + r] = acc[mm][mn][0] * g0;\n"
    "        if (t1 < tokens) y[(long long) t1 * rows + r] = acc[mm][mn][2] * g1;\n"
    "      }\n"
    "      if (r + 1 < rows) {\n"
    "        if (t0 < tokens) y[(long long) t0 * rows + r + 1] = acc[mm][mn][1] * g0;\n"
    "        if (t1 < tokens) y[(long long) t1 * rows + r + 1] = acc[mm][mn][3] * g1;\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// ---- scalar reference: y[t][r] = ts*gs[t] * sum_k w*k * x*k in f32 -----------\n"
    "// Reads the same device planes the GEMM reads; a group's two operands share the\n"
    "// byte offset so the true k labels cancel (see the order convention above).\n"
    "__device__ __forceinline__ float a4_e2m1(unsigned n) {\n"
    "  const unsigned mag = n & 7u;\n"
    "  float v;\n"
    "  if (mag == 0u) v = 0.0f;\n"
    "  else if (mag == 1u) v = 0.5f;\n"
    "  else if (mag == 2u) v = 1.0f;\n"
    "  else if (mag == 3u) v = 1.5f;\n"
    "  else if (mag == 4u) v = 2.0f;\n"
    "  else if (mag == 5u) v = 3.0f;\n"
    "  else if (mag == 6u) v = 4.0f;\n"
    "  else v = 6.0f;\n"
    "  return (n & 8u) ? -v : v;\n"
    "}\n"
    "__device__ __forceinline__ float a4_e4m3(unsigned b) {\n"
    "  const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;\n"
    "  if (e == 15u && m == 7u) return s ? -480.0f : 480.0f;\n"
    "  float v;\n"
    "  if (e == 0u) v = (float) m * (1.0f / 512.0f);\n"
    "  else v = __uint_as_float(((e + 120u) << 23) | (m << 20));\n"
    "  return s ? -v : v;\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void a4_ref(\n"
    "    const unsigned char * __restrict__ wcodes,\n"
    "    const unsigned char * __restrict__ wscales,\n"
    "    const unsigned char * __restrict__ acodes,\n"
    "    const unsigned char * __restrict__ ascales,\n"
    "    const float * __restrict__ gs,\n"
    "    float * __restrict__ y,\n"
    "    int rows, int cols, float ts, int tokens) {\n"
    "  const int t = (int) blockIdx.x;\n"
    "  if (t >= tokens) return;\n"
    "  const int ngroups = cols >> 4;\n"
    "  for (int r = (int) threadIdx.x; r < rows; r += (int) blockDim.x) {\n"
    "    const unsigned char * wrow = wcodes + (long long) r * (cols >> 1);\n"
    "    const unsigned char * wsc = wscales + (long long) r * ngroups;\n"
    "    const unsigned char * arow = acodes + (long long) t * (cols >> 1);\n"
    "    const unsigned char * asc = ascales + (long long) t * ngroups;\n"
    "    float acc = 0.0f;\n"
    "    for (int g = 0; g < ngroups; ++g) {\n"
    "      const float ws = a4_e4m3(wsc[g]);\n"
    "      const float as = a4_e4m3(asc[g]);\n"
    "      const float s = ws * as;\n"
    "      for (int j = 0; j < 8; ++j) {\n"
    "        const unsigned wb = wrow[g * 8 + j];\n"
    "        const unsigned ab = arow[g * 8 + j];\n"
    "        float p = a4_e2m1(wb & 15u) * a4_e2m1(ab & 15u);\n"
    "        p += a4_e2m1(wb >> 4) * a4_e2m1(ab >> 4);\n"
    "        acc += s * p;\n"
    "      }\n"
    "    }\n"
    "    y[(long long) t * rows + r] = acc * (ts * gs[t]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// --- s27 BLOOD_PREFILL_FUSE twins (default off): fused prefill epilogues for the chunk path.\n"
    "// Each kernel is the stock kernel's body verbatim plus one arm, so every output element is\n"
    "// computed by the same expression as the two launches it replaces -- bit-parity by construction.\n"
    "extern \"C\" __global__ void res_norm_add64(float * __restrict__ x, const float * __restrict__ src,\n"
    "    const float * __restrict__ w, float * __restrict__ dst, long long woff, long long n,\n"
    "    long long rows, float eps) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float total;\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const float * s = src + (long long) row * n;\n"
    "  float * xr = x + (long long) row * n;\n"
    "  float * d = (dst == 0) ? 0 : dst + (long long) row * n;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = threadIdx.x; i < n; i += blockDim.x) sumsq += s[i] * s[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];\n"
    "    total = t;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float inv = rsqrtf(total / (float) n + eps);\n"
    "  for (int i = threadIdx.x; i < n; i += blockDim.x) {\n"
    "    const float v = s[i] * inv * (w == 0 ? 1.0f : w[woff + i]);\n"
    "    if (d != 0) d[i] = v;\n"
    "    xr[i] += v;\n"
    "  }\n"
    "}\n"
    "\n"
    "extern \"C\" __global__ void res_qkv64(float * __restrict__ q, float * __restrict__ k,\n"
    "    const float * __restrict__ src, long long src_rows, long long koff, long long krows,\n"
    "    long long voff, long long vsoff, float qscale,\n"
    "    const float * __restrict__ cos, const float * __restrict__ sin,\n"
    "    int dim, int nq, int nk, int rope, float eps, int rows) {\n"
    "  __shared__ float red[32];\n"
    "  __shared__ float inv;\n"
    "  const int row = blockIdx.y;\n"
    "  if (row >= rows) return;\n"
    "  const int blk = blockIdx.x;\n"
    "  if (blk >= nq + nk) {\n"
    "    /* the value copy res_copy64 launched separately: one block a KV head row, the same\n"
    "       d[i] = s[i] over the same range (voff + h*dim, dim elements, h in [0, nk)) */\n"
    "    const int h = blk - nq - nk;\n"
    "    if (h >= nk) return;\n"
    "    float * d = k + (long long) row * krows + voff + (long long) h * dim;\n"
    "    const float * s = src + (long long) row * src_rows + vsoff + (long long) h * dim;\n"
    "    for (int i = threadIdx.x; i < dim; i += blockDim.x) d[i] = s[i];\n"
    "    return;\n"
    "  }\n"
    "  const int isq = blk < nq;\n"
    "  const int h = isq ? blk : (blk - nq);\n"
    "  if (!isq && h >= nk) return;\n"
    "  const float * srow = src + (long long) row * src_rows;\n"
    "  const float * pr = srow + (isq ? 0 : koff) + (long long) h * dim;\n"
    "  float * qd = q + (long long) row * nq * dim + (long long) h * dim;\n"
    "  float * kd = k + (long long) row * krows + (long long) h * dim;\n"
    "  float * dst = isq ? qd : kd;\n"
    "  float sumsq = 0.0f;\n"
    "  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += pr[i] * pr[i];\n"
    "  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);\n"
    "  const int lane = threadIdx.x & 31;\n"
    "  const int warp = threadIdx.x >> 5;\n"
    "  if (lane == 0) red[warp] = sumsq;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) {\n"
    "    float t = 0.0f;\n"
    "    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];\n"
    "    inv = rsqrtf(t / (float) dim + eps);\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const float sc = inv * (isq ? qscale : 1.0f);\n"
    "  if (rope == 0) {\n"
    "    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = pr[i] * sc;\n"
    "    return;\n"
    "  }\n"
    "  const int half = dim >> 1;\n"
    "  const float * cr = cos + (long long) row * half;\n"
    "  const float * sr = sin + (long long) row * half;\n"
    "  for (int i = threadIdx.x; i < half; i += blockDim.x) {\n"
    "    const float a = pr[i] * sc;\n"
    "    const float b = pr[i + half] * sc;\n"
    "    dst[i] = a * cr[i] - b * sr[i];\n"
    "    dst[i + half] = b * cr[i] + a * sr[i];\n"
    "  }\n"
    "}\n"
    "\n"
    "\n";

static const char * BI_EMBD_SRC =
    "// s30 (BLOOD_EMBD_GPU): the token-row dequant on the card, one block per token row.\n"
    "// out[j*k + col] = e2m1(code) * (ue4m3(scale) * ts): the same expression pack.dequant\n"
    "// evaluates on the host, in the same operand order, in f32 -- bit-identical (every value\n"
    "// inside ue4m3 is exact, so the two multiplies round exactly as the host rounds them; NVRTC\n"
    "// defaults leave mul-mul unfused, and fmad only contracts a*b+c). stage holds the n rows'\n"
    "// E2M1 code bytes (n * k/2) at offset 0 and their untiled UE4M3 scale bytes (n * k/16,\n"
    "// row-major per token, the bytes embd_row_scales extracts on the host) at scales_off.\n"
    "__device__ __forceinline__ float bi_e2m1(unsigned char nib) {\n"
    "  float m;\n"
    "  switch (nib & 7u) {\n"
    "    case 0u: m = 0.0f; break;\n"
    "    case 1u: m = 0.5f; break;\n"
    "    case 2u: m = 1.0f; break;\n"
    "    case 3u: m = 1.5f; break;\n"
    "    case 4u: m = 2.0f; break;\n"
    "    case 5u: m = 3.0f; break;\n"
    "    case 6u: m = 4.0f; break;\n"
    "    default: m = 6.0f; break;\n"
    "  }\n"
    "  return (nib & 8u) ? -m : m;\n"
    "}\n"
    "__device__ __forceinline__ float bi_two_pow(int k) {\n"
    "  float v = 1.0f;\n"
    "  if (k >= 0) { for (int i = 0; i < k; i++) v = v * 2.0f; }\n"
    "  else { for (int i = 0; i < -k; i++) v = v / 2.0f; }\n"
    "  return v;\n"
    "}\n"
    "__device__ __forceinline__ float bi_ue4m3(unsigned char b) {\n"
    "  const unsigned int e = (b >> 3) & 0xFu;\n"
    "  const unsigned int man = b & 0x7u;\n"
    "  float m;\n"
    "  if (e == 0u) { m = (float) man / 8.0f * bi_two_pow(-6); }\n"
    "  else { m = (1.0f + (float) man / 8.0f) * bi_two_pow((int) e - 7); }\n"
    "  return (b & 0x80u) ? -m : m;\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(256) void embd_dequant_rows(\n"
    "    float * __restrict__ out,\n"
    "    const unsigned char * __restrict__ stage,\n"
    "    long long n, long long k, long long scales_off, float ts) {\n"
    "  const int j = (int) blockIdx.x;\n"
    "  if (j >= n) return;\n"
    "  const unsigned char * codes = stage + (long long) j * (k >> 1);\n"
    "  const unsigned char * scales = stage + scales_off + (long long) j * (k >> 4);\n"
    "  float * orow = out + (long long) j * k;\n"
    "  for (int col = (int) threadIdx.x; col < k; col += 256) {\n"
    "    const unsigned char byte = codes[col >> 1];\n"
    "    const unsigned char nib = (col & 1) ? (unsigned char) (byte >> 4) : (unsigned char) (byte & 0xFu);\n"
    "    orow[col] = bi_e2m1(nib) * (bi_ue4m3(scales[col >> 4]) * ts);\n"
    "  }\n"
    "}\n"
    "\n";

// D2 stage 2 (docs/D2-GPU-DRAFT.md section 4.2): the drafter ring commit kernel. One block
// per (row, kv head), 128 threads one per head dim: k is RMS-normed with the layer's plain
// k_norm [128], rotated NeoX (pairs d and d+64, base 500000, position pos0 + row) and both k
// and v are stored as f16 bits into the ring cell pos % cells. v is not normed or rotated.
// K, V are [n][8][128] f32 (row r at K + r*1024); krow picks the first row (the 4/8-lane
// step commits one row of a batched product per lane).
static const char * BI_DFLASH_SRC =
    "__device__ __forceinline__ unsigned short df_f16(float v) {\n"
    "  unsigned short h;\n"
    "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(v));\n"
    "  return h;\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(128) void dflash_ring_put(\n"
    "    const float * __restrict__ K, const float * __restrict__ V,\n"
    "    const float * __restrict__ knorm, long long kwoff,\n"
    "    unsigned short * __restrict__ rk, unsigned short * __restrict__ rv,\n"
    "    long long layer, long long cells, long long krow, long long pos0,\n"
    "    long long n, float eps) {\n"
    "  const int r = (int) blockIdx.x;\n"
    "  const int h = (int) blockIdx.y;\n"
    "  if (r >= n) return;\n"
    "  const int d = (int) threadIdx.x;\n"
    "  __shared__ float s[128];\n"
    "  __shared__ float red[4];\n"
    "  const long long kvrow = krow + r;\n"
    "  const float * kx = K + kvrow * 1024 + h * 128;\n"
    "  const float x = kx[d];\n"
    "  float ss = x * x;\n"
    "  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);\n"
    "  const int lane = d & 31;\n"
    "  const int warp = d >> 5;\n"
    "  if (lane == 0) red[warp] = ss;\n"
    "  __syncthreads();\n"
    "  if (d == 0) { float t = 0.0f; for (int k = 0; k < 4; ++k) t += red[k]; red[0] = t; }\n"
    "  __syncthreads();\n"
    "  const float inv = rsqrtf(red[0] / 128.0f + eps);\n"
    "  s[d] = x * inv * knorm[kwoff + d];\n"
    "  __syncthreads();\n"
    "  const long long pos = pos0 + r;\n"
    "  const long long cell = pos % cells;\n"
    "  const long long base = ((layer * cells + cell) * 8 + h) * 128 + d;\n"
    "  const int i = d & 63;\n"
    "  const float freq = powf(500000.0f, -2.0f * (float) i / 128.0f);\n"
    "  const float ang = (float) pos * freq;\n"
    "  const float c = cosf(ang);\n"
    "  const float sn = sinf(ang);\n"
    "  const float y = (d < 64) ? (s[d] * c - s[d + 64] * sn) : (s[d] * c + s[d - 64] * sn);\n"
    "  rk[base] = df_f16(y);\n"
    "  rv[base] = df_f16(V[kvrow * 1024 + h * 128 + d]);\n"
    "}\n"
    "\n"
    "\n"
    "// ---- D2 stage 3a: DFlash 2 block kernels, ported from basalt --------------------------------\n"
    "//   dflash_bf16_gemm  <- kernels::wgemm Format::Bf16 (window_gemm.cu) with wg::pack's RNE bf16 rows\n"
    "//   dflash_conv2      <- kernels::dyn_conv2_kernel (dense_ops_attn_prep.cuh:181), mode 0 / 1\n"
    "//   dflash_qk_prepare <- kernels::attn_qk_prepare_kernel<128> (dense_ops_attn_prep.cuh:38), no segments\n"
    "//   dflash_attn       <- kernels::gqa_window_attn_segs<128>: one non-causal block's window, lo = max(min_pos,\n"
    "//                        pos0 - window + 1), hi = pos0 + T, cell p % cap, scale log2(e)/sqrt(128), fp16 ring\n"
    "// drafter shape: H 6656, n_head 32, n_kv 8, hd 128, group 16, groups 416, ld_dyn 1664, window 2048.\n"
    "\n"
    "__device__ __forceinline__ float df_h2f(unsigned short h) {\n"
    "  float f;\n"
    "  asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h));\n"
    "  return f;\n"
    "}\n"
    "\n"
    "// wg::pack's bf16_bits(x) = __float2bfloat16_rn, two values packed\n"
    "__device__ __forceinline__ unsigned df_bf16x2(float lo, float hi) {\n"
    "  unsigned a = __float_as_uint(lo);\n"
    "  unsigned b = __float_as_uint(hi);\n"
    "  a += 0x7FFFu + ((a >> 16) & 1u);\n"
    "  b += 0x7FFFu + ((b >> 16) & 1u);\n"
    "  return (a >> 16) | ((b >> 16) << 16);\n"
    "}\n"
    "\n"
    "// dense_ops_common.cuh's block_sum, every thread gets the total\n"
    "__device__ __forceinline__ float df_block_sum(float v, float * red) {\n"
    "  const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5);\n"
    "  const int nw = (int) (blockDim.x >> 5);\n"
    "  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n"
    "  __syncthreads();\n"
    "  if (lane == 0) red[warp] = v;\n"
    "  __syncthreads();\n"
    "  float t = 0.0f;\n"
    "  for (int i = 0; i < nw; ++i) t += red[i];\n"
    "  return t;\n"
    "}\n"
    "\n"
    "// y [n][N] f32 = W [N][K] bf16 * bf16(x [n][K]) (the wg::gemm Bf16 path: bf16 weights, bf16 rows, f32\n"
    "// accumulate; K % 16 == 0, N % 64 == 0, n <= 64). grid (N/64, splitK) x 256 threads: 8 warps,\n"
    "// warp w owns weight rows wblk*16 + {g4, g4+8} of the block's 64-row tile (wblk = w & 3) and the\n"
    "// 32-token half thalf = w >> 2 (four 8-token m16n8k16 N tiles). A = W rows, B = x tokens.\n"
    "// splitK > 1 slices K in 16-wide chunks and atomicAdds into y (the caller zeroes y first).\n"
    "extern \"C\" __global__ __launch_bounds__(256) void dflash_bf16_gemm(\n"
    "    const unsigned short * __restrict__ w, const float * __restrict__ x,\n"
    "    float * __restrict__ y, long long N, long long K, long long n, long long splitK) {\n"
    "  const int tid = (int) threadIdx.x;\n"
    "  const int warp = tid >> 5;\n"
    "  const int lane = tid & 31;\n"
    "  const int g4 = lane >> 2;\n"
    "  const int t4 = lane & 3;\n"
    "  const int wblk = warp & 3;\n"
    "  const int thalf = warp >> 2;\n"
    "  const long long r0 = (long long) blockIdx.x * 64 + wblk * 16 + g4;\n"
    "  const long long r1 = r0 + 8;\n"
    "  const int nt = (int) ((n + 7) / 8);\n"
    "  const int t0 = thalf * 4;\n"
    "  float acc[4][4];\n"
    "  #pragma unroll\n"
    "  for (int i = 0; i < 4; ++i) {\n"
    "    #pragma unroll\n"
    "    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;\n"
    "  }\n"
    "  const long long chunks = K / 16;\n"
    "  const long long per = (chunks + splitK - 1) / splitK;\n"
    "  const long long c0 = (long long) blockIdx.y * per;\n"
    "  long long c1 = c0 + per;\n"
    "  if (c1 > chunks) c1 = chunks;\n"
    "  for (long long ck = c0; ck < c1; ++ck) {\n"
    "    const long long k0 = ck * 16;\n"
    "    unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
    "    if (r0 < N) {\n"
    "      const unsigned short * wr0 = w + r0 * K + k0;\n"
    "      a0 = *(const unsigned *) (wr0 + 2 * t4);\n"
    "      a2 = *(const unsigned *) (wr0 + 8 + 2 * t4);\n"
    "    }\n"
    "    if (r1 < N) {\n"
    "      const unsigned short * wr1 = w + r1 * K + k0;\n"
    "      a1 = *(const unsigned *) (wr1 + 2 * t4);\n"
    "      a3 = *(const unsigned *) (wr1 + 8 + 2 * t4);\n"
    "    }\n"
    "    #pragma unroll\n"
    "    for (int tt = 0; tt < 4; ++tt) {\n"
    "      const int tile = t0 + tt;\n"
    "      if (tile >= nt) continue;\n"
    "      const long long tok = (long long) tile * 8 + g4;\n"
    "      unsigned b0 = 0, b1 = 0;\n"
    "      if (tok < n) {\n"
    "        const float * xr = x + tok * K + k0;\n"
    "        b0 = df_bf16x2(xr[2 * t4], xr[2 * t4 + 1]);\n"
    "        b1 = df_bf16x2(xr[8 + 2 * t4], xr[8 + 2 * t4 + 1]);\n"
    "      }\n"
    "      asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n"
    "                   \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "                   : \"+f\"(acc[tt][0]), \"+f\"(acc[tt][1]), \"+f\"(acc[tt][2]), \"+f\"(acc[tt][3])\n"
    "                   : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n"
    "    }\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int tt = 0; tt < 4; ++tt) {\n"
    "    const int tile = t0 + tt;\n"
    "    if (tile >= nt) continue;\n"
    "    const long long tlo = (long long) tile * 8 + 2 * t4;\n"
    "    const long long thi = tlo + 1;\n"
    "    if (r0 < N) {\n"
    "      if (tlo < n) { if (splitK == 1) y[tlo * N + r0] = acc[tt][0]; else atomicAdd(y + tlo * N + r0, acc[tt][0]); }\n"
    "      if (thi < n) { if (splitK == 1) y[thi * N + r0] = acc[tt][1]; else atomicAdd(y + thi * N + r0, acc[tt][1]); }\n"
    "    }\n"
    "    if (r1 < N) {\n"
    "      if (tlo < n) { if (splitK == 1) y[tlo * N + r1] = acc[tt][2]; else atomicAdd(y + tlo * N + r1, acc[tt][2]); }\n"
    "      if (thi < n) { if (splitK == 1) y[thi * N + r1] = acc[tt][3]; else atomicAdd(y + thi * N + r1, acc[tt][3]); }\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// dyn_conv2_kernel: the two-tap grouped dynamic conv of one side (base [2][6656] at base + side*2*6656,\n"
    "// dyn row [1664] at dyn + t*1664 + side*832; group = c/16, groups = 416). Tap 1 reads row t-1 when\n"
    "// t > seg_first(segs, t) (segfirst[t] on the device; null = one segment, first row 0).\n"
    "// mode 0: out = acc; mode 1: out += acc. grid ceil(T*6656/256) x 256 threads.\n"
    "extern \"C\" __global__ __launch_bounds__(256) void dflash_conv2(\n"
    "    const float * __restrict__ x, const float * __restrict__ dyn,\n"
    "    const float * __restrict__ base, float * __restrict__ out,\n"
    "    const int * __restrict__ segfirst, long long T, long long side, long long mode) {\n"
    "  const long long i = (long long) blockIdx.x * 256 + (long long) threadIdx.x;\n"
    "  if (i >= T * 6656) return;\n"
    "  const long long t = i / 6656, c = i % 6656;\n"
    "  const float * dr = dyn + t * 1664 + side * 832;\n"
    "  const float * bb = base + side * 2 * 6656;\n"
    "  float acc = (bb[c] + dr[c >> 4]) * x[i];\n"
    "  const long long first = segfirst ? (long long) segfirst[t] : 0;\n"
    "  if (t > first) acc += (bb[6656 + c] + dr[416 + (c >> 4)]) * x[i - 6656];\n"
    "  if (mode == 0) out[i] = acc;\n"
    "  else out[i] += acc;\n"
    "}\n"
    "\n"
    "// attn_qk_prepare_kernel<128, float, float, NoPrepSegs>: block (t, j), j < 32 a query head\n"
    "// (q_full [(t*32+head)*128+d], q_norm, f32 q_out) else kv head j-32 (k [(t*8+head)*128+d], k_norm,\n"
    "// f16 k/v into the layer's ring cell (pos0 + t) % cells, layout [5][cells][8][128] u16).\n"
    "// Plain rotate-half rope: inv_freq = 500000^(-2i/128), angle = (pos0 + t)*inv_freq, sincosf.\n"
    "// grid (n, 40) x 128 threads.\n"
    "extern \"C\" __global__ __launch_bounds__(128) void dflash_qk_prepare(\n"
    "    const float * __restrict__ q_full, const float * __restrict__ k,\n"
    "    const float * __restrict__ v, const float * __restrict__ q_norm,\n"
    "    const float * __restrict__ k_norm, float eps, long long pos0,\n"
    "    float * __restrict__ q_out, unsigned short * __restrict__ rk,\n"
    "    unsigned short * __restrict__ rv, long long cells, long long layer) {\n"
    "  __shared__ float red[4];\n"
    "  __shared__ float xs[128];\n"
    "  const long long t = (long long) blockIdx.x;\n"
    "  const int j = (int) blockIdx.y, d = (int) threadIdx.x;\n"
    "  const bool is_q = j < 32;\n"
    "  const int head = is_q ? j : j - 32;\n"
    "  const float x = is_q ? q_full[(t * 32 + head) * 128 + d] : k[(t * 8 + head) * 128 + d];\n"
    "  const float inv = rsqrtf(df_block_sum(x * x, red) / 128.0f + eps);\n"
    "  float y = x * inv * (is_q ? q_norm[d] : k_norm[d]);\n"
    "  const int half = 64;\n"
    "  xs[d] = y;\n"
    "  __syncthreads();\n"
    "  const int i = d < half ? d : d - half;\n"
    "  const float inv_freq = powf(500000.0f, -2.0f * (float) i / 128.0f);\n"
    "  const float ang = (float) (pos0 + t) * inv_freq;\n"
    "  float sn, cs;\n"
    "  sincosf(ang, &sn, &cs);\n"
    "  y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;\n"
    "  if (is_q) {\n"
    "    q_out[(t * 32 + head) * 128 + d] = y;\n"
    "    return;\n"
    "  }\n"
    "  const long long cell = (pos0 + t) % cells;\n"
    "  const long long off = (((long long) layer * cells + cell) * 8 + head) * 128 + d;\n"
    "  rk[off] = df_f16(y);\n"
    "  rv[off] = df_f16(v[(t * 8 + head) * 128 + d]);\n"
    "}\n"
    "\n"
    "// dflash block window attention (non-causal). q [n][32][128] f32 prepared, ring k/v fp16\n"
    "// [5][cells][8][128] for layer `layer`; grid (n, 8) x 128 threads: block = (row r, kv head\n"
    "// hkv), warp = q head hkv*4 + warp of the GQA group. Lane owns the 4 contiguous dims\n"
    "// 4*lane..4*lane+3: q and out as one float4, k and v as one 8-byte half4 load per position.\n"
    "// Rows share the block window: hi = pos0 + n, lo = max(min_pos, pos0 - 2047); the ring cell\n"
    "// (p % cells) is tracked incrementally (one modulo at lo, then +4/+1 with a wrap test). Four\n"
    "// positions per iteration: 4 k loads and 4 dots issued together, one interleaved 4-chain\n"
    "// butterfly, then 4 sequential online-softmax updates (exp2f, f32) so the per-position m/l/o\n"
    "// order is the scalar order. score = log2(e)/sqrt(128) * (q . k); out f32 [n][32][128].\n"
    "__device__ __forceinline__ void df_attn_upd(\n"
    "    float sc, float v0, float v1, float v2, float v3, float & m, float & l,\n"
    "    float & o0, float & o1, float & o2, float & o3) {\n"
    "  if (sc > m) {\n"
    "    float a = ((threadIdx.x & 31) == 0) ? exp2f(m - sc) : 0.0f;\n"
    "    a = __shfl_sync(0xffffffffu, a, 0);\n"
    "    l = l * a + 1.0f;\n"
    "    o0 = o0 * a + v0;\n"
    "    o1 = o1 * a + v1;\n"
    "    o2 = o2 * a + v2;\n"
    "    o3 = o3 * a + v3;\n"
    "    m = sc;\n"
    "  } else {\n"
    "    float w = ((threadIdx.x & 31) == 0) ? exp2f(sc - m) : 0.0f;\n"
    "    w = __shfl_sync(0xffffffffu, w, 0);\n"
    "    l += w;\n"
    "    o0 += w * v0;\n"
    "    o1 += w * v1;\n"
    "    o2 += w * v2;\n"
    "    o3 += w * v3;\n"
    "  }\n"
    "}\n"
    "__device__ __forceinline__ float df_attn_dot4(float q0, float q1, float q2, float q3,\n"
    "                                              unsigned x, unsigned y) {\n"
    "  return q0 * df_h2f((unsigned short) (x & 0xffffu)) + q1 * df_h2f((unsigned short) (x >> 16))\n"
    "       + q2 * df_h2f((unsigned short) (y & 0xffffu)) + q3 * df_h2f((unsigned short) (y >> 16));\n"
    "}\n"
    "__device__ __forceinline__ void df_attn_v4(unsigned x, unsigned y, float & v0, float & v1,\n"
    "                                           float & v2, float & v3) {\n"
    "  v0 = df_h2f((unsigned short) (x & 0xffffu));\n"
    "  v1 = df_h2f((unsigned short) (x >> 16));\n"
    "  v2 = df_h2f((unsigned short) (y & 0xffffu));\n"
    "  v3 = df_h2f((unsigned short) (y >> 16));\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(128) void dflash_attn(\n"
    "    const float * __restrict__ q, const unsigned short * __restrict__ rk,\n"
    "    const unsigned short * __restrict__ rv, float * __restrict__ out,\n"
    "    long long layer, long long cells, long long pos0, long long min_pos, long long n) {\n"
    "  const int r = (int) blockIdx.x;\n"
    "  const int hkv = (int) blockIdx.y;\n"
    "  const int warp = (int) (threadIdx.x >> 5);\n"
    "  const int lane = (int) (threadIdx.x & 31);\n"
    "  const int h = hkv * 4 + warp;\n"
    "  const long long hi = pos0 + n;\n"
    "  long long lo = pos0 - 2047;\n"
    "  if (lo < min_pos) lo = min_pos;\n"
    "  float * oh = out + ((long long) r * 32 + h) * 128;\n"
    "  const int b = lane * 4;\n"
    "  if (lo >= hi) {\n"
    "    *reinterpret_cast<float4 *>(oh + b) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "    return;\n"
    "  }\n"
    "  const float * qh = q + ((long long) r * 32 + h) * 128;\n"
    "  const float scale = 1.4426950408889634f / 11.313708498984761f;\n"
    "  const float4 qv = *reinterpret_cast<const float4 *>(qh + b);\n"
    "  const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;\n"
    "  const unsigned short * kbase = rk + (long long) layer * cells * 1024;\n"
    "  const unsigned short * vbase = rv + (long long) layer * cells * 1024;\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
    "  long long cell = lo % cells;\n"
    "  long long p = lo;\n"
    "  for (; p + 4 <= hi; p += 4) {\n"
    "    const long long c0 = cell;\n"
    "    const long long c1 = (c0 + 1 >= cells) ? c0 + 1 - cells : c0 + 1;\n"
    "    const long long c2 = (c0 + 2 >= cells) ? c0 + 2 - cells : c0 + 2;\n"
    "    const long long c3 = (c0 + 3 >= cells) ? c0 + 3 - cells : c0 + 3;\n"
    "    const uint2 k0v = *reinterpret_cast<const uint2 *>(kbase + (c0 * 8 + hkv) * 128 + b);\n"
    "    const uint2 k1v = *reinterpret_cast<const uint2 *>(kbase + (c1 * 8 + hkv) * 128 + b);\n"
    "    const uint2 k2v = *reinterpret_cast<const uint2 *>(kbase + (c2 * 8 + hkv) * 128 + b);\n"
    "    const uint2 k3v = *reinterpret_cast<const uint2 *>(kbase + (c3 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v0v = *reinterpret_cast<const uint2 *>(vbase + (c0 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v1v = *reinterpret_cast<const uint2 *>(vbase + (c1 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v2v = *reinterpret_cast<const uint2 *>(vbase + (c2 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v3v = *reinterpret_cast<const uint2 *>(vbase + (c3 * 8 + hkv) * 128 + b);\n"
    "    float s0 = df_attn_dot4(q0, q1, q2, q3, k0v.x, k0v.y);\n"
    "    float s1 = df_attn_dot4(q0, q1, q2, q3, k1v.x, k1v.y);\n"
    "    float s2 = df_attn_dot4(q0, q1, q2, q3, k2v.x, k2v.y);\n"
    "    float s3 = df_attn_dot4(q0, q1, q2, q3, k3v.x, k3v.y);\n"
    "    for (int off = 16; off > 0; off >>= 1) {\n"
    "      s0 += __shfl_xor_sync(0xffffffffu, s0, off);\n"
    "      s1 += __shfl_xor_sync(0xffffffffu, s1, off);\n"
    "      s2 += __shfl_xor_sync(0xffffffffu, s2, off);\n"
    "      s3 += __shfl_xor_sync(0xffffffffu, s3, off);\n"
    "    }\n"
    "    float a0, a1, a2, a3;\n"
    "    df_attn_v4(v0v.x, v0v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s0, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    df_attn_v4(v1v.x, v1v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s1, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    df_attn_v4(v2v.x, v2v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s2, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    df_attn_v4(v3v.x, v3v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s3, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    cell = c0 + 4 >= cells ? c0 + 4 - cells : c0 + 4;\n"
    "  }\n"
    "  for (; p < hi; ++p) {\n"
    "    const uint2 kv = *reinterpret_cast<const uint2 *>(kbase + (cell * 8 + hkv) * 128 + b);\n"
    "    const uint2 vv = *reinterpret_cast<const uint2 *>(vbase + (cell * 8 + hkv) * 128 + b);\n"
    "    float sc = df_attn_dot4(q0, q1, q2, q3, kv.x, kv.y);\n"
    "    for (int off = 16; off > 0; off >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, off);\n"
    "    float a0, a1, a2, a3;\n"
    "    df_attn_v4(vv.x, vv.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(sc, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    cell = cell + 1 >= cells ? cell + 1 - cells : cell + 1;\n"
    "  }\n"
    "  const float inv = 1.0f / l;\n"
    "  *reinterpret_cast<float4 *>(oh + b) = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);\n"
    "}\n"
    "// ---- D2 stage 3b/4: weight conversion, row_logprobs (basalt src/kernels/cuda/logprobs.cu) and the\n"
    "#define DF_INF (__int_as_float(0x7f800000))\n"
    "// greedy candidate_path walk (basalt src/kernels/cuda/dense_ops_candidates.cuh) ----\n"
    "// f32 -> bf16 round-to-nearest-even (wg::pack's bf16_bits via df_bf16x2), pairs; n even.\n"
    "extern \"C\" __global__ __launch_bounds__(256) void dflash_f32_to_bf16(\n"
    "    const float * __restrict__ src, unsigned short * __restrict__ dst, long long n) {\n"
    "  const long long i = ((long long) blockIdx.x * 256 + (long long) threadIdx.x) * 2;\n"
    "  if (i >= n) return;\n"
    "  const unsigned lo = df_bf16x2(src[i], 0.0f) & 0xFFFFu;\n"
    "  const unsigned hi = (i + 1 < n) ? (df_bf16x2(src[i + 1], 0.0f) & 0xFFFFu) : 0u;\n"
    "  ((unsigned *) dst)[i >> 1] = lo | (hi << 16);\n"
    "}\n"
    "// row_logprobs constants: kLogprobMaxTop 64, kLogprobChunk 2048, kLogprobStride 130, kMaxVocab 1<<20.\n"
    "// scratch: per (row, chunk) 132 f32 -- [mx, (pad), sum as double at [1..2], 64 ids at [4..67],\n"
    "// 64 values at [68..131]]; out per row 130 f32: [0] pick logprob, [1] lse, [2+2j] id, [3+2j] lp.\n"
    "#define DF_LP_CHUNK 2048\n"
    "#define DF_LP_PART 132\n"
    "__device__ __forceinline__ bool df_lp_better(float v, int i, float bv, int bi) {\n"
    "  return v > bv || (v == bv && i < bi);\n"
    "}\n"
    "// warp best (value, id): the larger value, ties to the lower id; the butterfly leaves every lane the winner\n"
    "__device__ __forceinline__ void df_lp_best(float & bv, int & bi) {\n"
    "  #pragma unroll\n"
    "  for (int o = 16; o > 0; o >>= 1) {\n"
    "    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);\n"
    "    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);\n"
    "    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
    "  }\n"
    "}\n"
    "__device__ void df_lp_block_best(float & bv, int & bi, float * s_v, int * s_i, int tid) {\n"
    "  const int lane = tid & 31, warp = tid >> 5;\n"
    "  df_lp_best(bv, bi);\n"
    "  if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }\n"
    "  __syncthreads();\n"
    "  bv = s_v[tid & 7];\n"
    "  bi = s_i[tid & 7];\n"
    "  df_lp_best(bv, bi);\n"
    "  __syncthreads();\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(256) void dflash_lp_chunk(\n"
    "    const float * __restrict__ logits, long long ld, int n_vocab, int top,\n"
    "    float * __restrict__ scratch) {\n"
    "  const int chunk = (int) blockIdx.x, row = (int) blockIdx.y, tid = (int) threadIdx.x;\n"
    "  float x[8];\n"
    "  unsigned live = 0;\n"
    "  __shared__ float s_v[8];\n"
    "  __shared__ int s_i[8];\n"
    "  __shared__ double s_d[8];\n"
    "  const int i0 = chunk * DF_LP_CHUNK;\n"
    "  const int n = min(DF_LP_CHUNK, n_vocab - i0);\n"
    "  const float * src = logits + (size_t) row * (size_t) ld + i0;\n"
    "  float mx = -DF_INF;\n"
    "  #pragma unroll\n"
    "  for (int k = 0; k < 8; ++k) {\n"
    "    const int i = tid + k * 256;\n"
    "    x[k] = i < n ? src[i] : -DF_INF;\n"
    "    mx = fmaxf(mx, x[k]);\n"
    "    if (i < n) live |= 1u << k;\n"
    "  }\n"
    "  float bv = mx;\n"
    "  int bi = 0;\n"
    "  df_lp_block_best(bv, bi, s_v, s_i, tid);\n"
    "  mx = bv;\n"
    "  double sum = 0.0;\n"
    "  if (isfinite(mx)) {\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 8; ++k) sum += (double) expf(x[k] - mx);\n"
    "  } else if (mx > 0.0f) {\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 8; ++k) sum += x[k] == mx ? 1.0 : 0.0;\n"
    "  }\n"
    "  #pragma unroll\n"
    "  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);\n"
    "  if ((tid & 31) == 0) s_d[tid >> 5] = sum;\n"
    "  __syncthreads();\n"
    "  const int nc = (n_vocab + DF_LP_CHUNK - 1) / DF_LP_CHUNK;\n"
    "  float * part = scratch + ((size_t) row * nc + chunk) * DF_LP_PART;\n"
    "  if (tid == 0) {\n"
    "    double total = 0.0;\n"
    "    for (int w = 0; w < 8; ++w) total += s_d[w];\n"
    "    part[0] = mx;\n"
    "    reinterpret_cast<double *>(part)[1] = total;\n"
    "  }\n"
    "  for (int j = 0; j < top; ++j) {\n"
    "    bv = -DF_INF;\n"
    "    bi = 0x7fffffff;\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < 8; ++k) {\n"
    "      const int id = i0 + tid + k * 256;\n"
    "      if ((live & (1u << k)) && df_lp_better(x[k], id, bv, bi)) { bv = x[k]; bi = id; }\n"
    "    }\n"
    "    df_lp_block_best(bv, bi, s_v, s_i, tid);\n"
    "    if (bi < n_vocab && (bi - i0) % 256 == tid) live &= ~(1u << ((bi - i0) / 256));\n"
    "    if (tid == 0) {\n"
    "      reinterpret_cast<int *>(part)[4 + j] = bi;\n"
    "      part[4 + 64 + j] = bv;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ __launch_bounds__(256) void dflash_lp_merge(\n"
    "    const float * __restrict__ logits, long long ld, int n_vocab,\n"
    "    const int * __restrict__ picks, int top, float * __restrict__ out,\n"
    "    const float * __restrict__ scratch) {\n"
    "  const int row = (int) blockIdx.x, tid = (int) threadIdx.x;\n"
    "  __shared__ float s_v[8];\n"
    "  __shared__ int s_i[8];\n"
    "  __shared__ double s_lse;\n"
    "  __shared__ double s_inf_lp;\n"
    "  __shared__ double s_c[(1048576 + DF_LP_CHUNK - 1) / DF_LP_CHUNK];\n"
    "  const int nc = (n_vocab + DF_LP_CHUNK - 1) / DF_LP_CHUNK;\n"
    "  const float * parts = scratch + (size_t) row * nc * DF_LP_PART;\n"
    "  float * o = out + (size_t) row * 130;\n"
    "  float bv = -DF_INF;\n"
    "  int bi = 0;\n"
    "  for (int c = tid; c < nc; c += 256) bv = fmaxf(bv, parts[(size_t) c * DF_LP_PART]);\n"
    "  df_lp_block_best(bv, bi, s_v, s_i, tid);\n"
    "  const float mx = bv;\n"
    "  for (int c = tid; c < nc; c += 256) {\n"
    "    const float cmx = parts[(size_t) c * DF_LP_PART];\n"
    "    const double csum = reinterpret_cast<const double *>(parts + (size_t) c * DF_LP_PART)[1];\n"
    "    if (isfinite(mx)) {\n"
    "      s_c[c] = isfinite(cmx) ? csum * exp((double) cmx - (double) mx) : 0.0;\n"
    "    } else if (mx > 0.0f) {\n"
    "      s_c[c] = cmx == mx ? csum : 0.0;\n"
    "    } else {\n"
    "      s_c[c] = 0.0;\n"
    "    }\n"
    "  }\n"
    "  __syncthreads();\n"
    "  if (tid == 0) {\n"
    "    double sum = 0.0;\n"
    "    for (int c = 0; c < nc; ++c) sum += s_c[c];\n"
    "    const double lse = isfinite(mx) ? ((double) mx + log(sum))\n"
    "                                    : (mx > 0.0f ? (double) DF_INF : (double) -DF_INF);\n"
    "    const double inf_lp = (mx > 0.0f && sum > 0.0) ? (sum > 1.0 ? -log(sum) : 0.0) : (double) -DF_INF;\n"
    "    s_lse = lse;\n"
    "    s_inf_lp = inf_lp;\n"
    "    const int pick = picks[row];\n"
    "    if (pick >= 0 && pick < n_vocab) {\n"
    "      const float lp = logits[(size_t) row * (size_t) ld + pick];\n"
    "      if (isfinite(mx)) o[0] = (float) ((double) lp - lse);\n"
    "      else if (mx > 0.0f) o[0] = lp == mx ? (float) inf_lp : -DF_INF;\n"
    "      else o[0] = -DF_INF;\n"
    "    } else {\n"
    "      o[0] = -DF_INF;\n"
    "    }\n"
    "    o[1] = (float) lse;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  const double lse = s_lse;\n"
    "  const double inf_lp = s_inf_lp;\n"
    "  int next[2] = {0, 0};\n"
    "  for (int j = 0; j < top; ++j) {\n"
    "    bv = -DF_INF;\n"
    "    bi = 0x7fffffff;\n"
    "    #pragma unroll\n"
    "    for (int l = 0; l < 2; ++l) {\n"
    "      const int c = tid + l * 256;\n"
    "      if (c < nc) {\n"
    "        const float * part = parts + (size_t) c * DF_LP_PART;\n"
    "        const int id = reinterpret_cast<const int *>(part)[4 + next[l]];\n"
    "        const float v = part[4 + 64 + next[l]];\n"
    "        if (id < n_vocab && df_lp_better(v, id, bv, bi)) { bv = v; bi = id; }\n"
    "      }\n"
    "    }\n"
    "    df_lp_block_best(bv, bi, s_v, s_i, tid);\n"
    "    #pragma unroll\n"
    "    for (int l = 0; l < 2; ++l)\n"
    "      if (bi / DF_LP_CHUNK == tid + l * 256) ++next[l];\n"
    "    if (tid == 0) {\n"
    "      const bool real = bi < n_vocab;\n"
    "      reinterpret_cast<int *>(o)[2 + 2 * j] = real ? bi : -1;\n"
    "      if (!real) {\n"
    "        o[3 + 2 * j] = -DF_INF;\n"
    "      } else if (isfinite(mx)) {\n"
    "        o[3 + 2 * j] = (float) ((double) bv - lse);\n"
    "      } else if (mx > 0.0f) {\n"
    "        o[3 + 2 * j] = bv == mx ? (float) inf_lp : -DF_INF;\n"
    "      } else {\n"
    "        o[3 + 2 * j] = -DF_INF;\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "}\n"
    "// candidate_path, greedy (temperature <= 0; CandidateDraw null, u_scale/c_scale null = 1.0);\n"
    "// ids/anchor ride as float bit carriers (__int_as_float) so the host reads ids with to_bits():\n"
    "// one block of `rank` threads, one position per iteration; warp w scores its candidates\n"
    "// (candidate_dot: ph = __fmul_rn(pred[i], h[i]), fma(ph, succ[i], v), xor tree), candidate_score\n"
    "// = lp + v (or -INF), then thread 0 picks argmax (ties to the lower index, NaN skipped), conf =\n"
    "// softmax(score)[best], prev = the pick's id, -1 when the row has no candidate.\n"
    "extern \"C\" __global__ __launch_bounds__(256) void dflash_candidate_path(\n"
    "    const float * __restrict__ lp, int stride, int top,\n"
    "    const float * __restrict__ h, const unsigned short * __restrict__ pred,\n"
    "    const unsigned short * __restrict__ succ, int rank,\n"
    "    const float * __restrict__ anchor, int n, float * __restrict__ ids,\n"
    "    float * __restrict__ conf) {\n"
    "  __shared__ float score[64];\n"
    "  __shared__ int s_prev;\n"
    "  const int r = (int) threadIdx.x, lane = r & 31, warp = r >> 5;\n"
    "  const int warps = (int) (blockDim.x >> 5);\n"
    "  if (r == 0) s_prev = __float_as_int(anchor[0]);\n"
    "  __syncthreads();\n"
    "  for (int p = 0; p < n; ++p) {\n"
    "    const float * row = lp + (size_t) p * stride;\n"
    "    const int prev = s_prev;\n"
    "    const float * hrow = h + (size_t) p * rank;\n"
    "    for (int k = warp; k < top; k += warps) {\n"
    "      const int cand = __float_as_int(row[2 + 2 * k]);\n"
    "      float v = 0.0f;\n"
    "      if (cand >= 0 && prev >= 0) {\n"
    "        const unsigned short * pr = pred + (size_t) prev * rank;\n"
    "        const unsigned short * sr = succ + (size_t) cand * rank;\n"
    "        for (int i = lane; i < rank; i += 32) {\n"
    "          const float ph = __fmul_rn(__uint_as_float((unsigned) pr[i] << 16), hrow[i]);\n"
    "          v = __fmaf_rn(ph, __uint_as_float((unsigned) sr[i] << 16), v);\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n"
    "      }\n"
    "      if (lane == 0) score[k] = cand >= 0 ? row[3 + 2 * k] + v : -DF_INF;\n"
    "    }\n"
    "    __syncthreads();\n"
    "    if (r == 0) {\n"
    "      int best = -1;\n"
    "      int first_valid = -1;\n"
    "      float best_s = -DF_INF;\n"
    "      for (int k = 0; k < top; ++k) {\n"
    "        const int ck = __float_as_int(row[2 + 2 * k]);\n"
    "        if (ck < 0) continue;\n"
    "        if (first_valid < 0) first_valid = k;\n"
    "        if (!isnan(score[k]) && (best < 0 || score[k] > best_s)) { best = k; best_s = score[k]; }\n"
    "      }\n"
    "      if (first_valid < 0) {\n"
    "        ids[p] = 0.0f;\n"
    "        conf[p] = 0.0f;\n"
    "        s_prev = -1;\n"
    "      } else {\n"
    "        if (best < 0) best = first_valid;\n"
    "        const bool finite_best = isfinite(best_s);\n"
    "        float z = 0.0f;\n"
    "        if (finite_best) {\n"
    "          for (int k = 0; k < top; ++k) if (score[k] > -DF_INF) z += expf(score[k] - best_s);\n"
    "        } else {\n"
    "          z = 1.0f;\n"
    "        }\n"
    "        const int pick_id = __float_as_int(row[2 + 2 * best]);\n"
    "        ids[p] = __int_as_float(pick_id);\n"
    "        conf[p] = z > 0.0f ? 1.0f / z : 0.0f;\n"
    "        s_prev = pick_id;\n"
    "      }\n"
    "    }\n"
    "    __syncthreads();\n"
    "  }\n"
    "}\n"
    "// ---- dflash_attn split-K (BLOOD_DFLASH_ATTN_SPLIT, default off) -------------------------------\n"
    "// dflash_attn_split: first stage of the split-K restructure. Grid (n, 8, nsplit) x 128\n"
    "// threads: block (row r, kv head hkv, split sp) attends the sp-th contiguous chunk of the\n"
    "// block window [lo, hi) (lo = max(min_pos, pos0 - 2047), hi = pos0 + n) with the same\n"
    "// per-warp arithmetic as dflash_attn (4 warps = the 4 query heads of the GQA group, lane\n"
    "// owns dims 4*lane..4*lane+3, 4 keys per iteration, same online-softmax update order), and\n"
    "// writes its partial (m, l, o) -- o unnormalized, relative to the split's own m -- to part:\n"
    "// o at [n][32][nsplit][128] floats, then m,l at [n][32][nsplit][2] floats. A split whose\n"
    "// chunk is empty writes m = -1e30, l = 0, o = 0. dflash_attn_combine folds the nsplit\n"
    "// partials back into out: M = max m_s, l = sum l_s * 2^(m_s - M), o = sum o_s *\n"
    "// 2^(m_s - M), out = o / l. Only the launch geometry differs: the arithmetic is identical\n"
    "// up to the reassociation of the split partials (same f32 accumulation, no m/l drift).\n"
    "extern \"C\" __global__ __launch_bounds__(128) void dflash_attn_split(\n"
    "    const float * __restrict__ q, const unsigned short * __restrict__ rk,\n"
    "    const unsigned short * __restrict__ rv, float * __restrict__ part,\n"
    "    long long layer, long long cells, long long pos0, long long min_pos, long long n,\n"
    "    long long nsplit) {\n"
    "  const int r = (int) blockIdx.x;\n"
    "  const int hkv = (int) blockIdx.y;\n"
    "  const int sp = (int) blockIdx.z;\n"
    "  const int warp = (int) (threadIdx.x >> 5);\n"
    "  const int lane = (int) (threadIdx.x & 31);\n"
    "  const int h = hkv * 4 + warp;\n"
    "  const long long hi = pos0 + n;\n"
    "  long long lo = pos0 - 2047;\n"
    "  if (lo < min_pos) lo = min_pos;\n"
    "  const long long chunk = (hi - lo + nsplit - 1) / nsplit;\n"
    "  long long p = lo + (long long) sp * chunk;\n"
    "  long long p1 = p + chunk;\n"
    "  if (p1 > hi) p1 = hi;\n"
    "  const long long nb = (long long) r * 32 + h;\n"
    "  float * po = part + (nb * nsplit + (long long) sp) * 128;\n"
    "  float * pml = part + (long long) n * 32 * nsplit * 128 + (nb * nsplit + (long long) sp) * 2;\n"
    "  const int b = lane * 4;\n"
    "  if (p >= p1) {\n"
    "    *reinterpret_cast<float4 *>(po + b) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "    if (lane == 0) { pml[0] = -1.0e30f; pml[1] = 0.0f; }\n"
    "    return;\n"
    "  }\n"
    "  const float * qh = q + ((long long) r * 32 + h) * 128;\n"
    "  const float scale = 1.4426950408889634f / 11.313708498984761f;\n"
    "  const float4 qv = *reinterpret_cast<const float4 *>(qh + b);\n"
    "  const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;\n"
    "  const unsigned short * kbase = rk + (long long) layer * cells * 1024;\n"
    "  const unsigned short * vbase = rv + (long long) layer * cells * 1024;\n"
    "  float m = -1.0e30f;\n"
    "  float l = 0.0f;\n"
    "  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
    "  long long cell = p % cells;\n"
    "  for (; p + 4 <= p1; p += 4) {\n"
    "    const long long c0 = cell;\n"
    "    const long long c1 = (c0 + 1 >= cells) ? c0 + 1 - cells : c0 + 1;\n"
    "    const long long c2 = (c0 + 2 >= cells) ? c0 + 2 - cells : c0 + 2;\n"
    "    const long long c3 = (c0 + 3 >= cells) ? c0 + 3 - cells : c0 + 3;\n"
    "    const uint2 k0v = *reinterpret_cast<const uint2 *>(kbase + (c0 * 8 + hkv) * 128 + b);\n"
    "    const uint2 k1v = *reinterpret_cast<const uint2 *>(kbase + (c1 * 8 + hkv) * 128 + b);\n"
    "    const uint2 k2v = *reinterpret_cast<const uint2 *>(kbase + (c2 * 8 + hkv) * 128 + b);\n"
    "    const uint2 k3v = *reinterpret_cast<const uint2 *>(kbase + (c3 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v0v = *reinterpret_cast<const uint2 *>(vbase + (c0 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v1v = *reinterpret_cast<const uint2 *>(vbase + (c1 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v2v = *reinterpret_cast<const uint2 *>(vbase + (c2 * 8 + hkv) * 128 + b);\n"
    "    const uint2 v3v = *reinterpret_cast<const uint2 *>(vbase + (c3 * 8 + hkv) * 128 + b);\n"
    "    float s0 = df_attn_dot4(q0, q1, q2, q3, k0v.x, k0v.y);\n"
    "    float s1 = df_attn_dot4(q0, q1, q2, q3, k1v.x, k1v.y);\n"
    "    float s2 = df_attn_dot4(q0, q1, q2, q3, k2v.x, k2v.y);\n"
    "    float s3 = df_attn_dot4(q0, q1, q2, q3, k3v.x, k3v.y);\n"
    "    for (int off = 16; off > 0; off >>= 1) {\n"
    "      s0 += __shfl_xor_sync(0xffffffffu, s0, off);\n"
    "      s1 += __shfl_xor_sync(0xffffffffu, s1, off);\n"
    "      s2 += __shfl_xor_sync(0xffffffffu, s2, off);\n"
    "      s3 += __shfl_xor_sync(0xffffffffu, s3, off);\n"
    "    }\n"
    "    float a0, a1, a2, a3;\n"
    "    df_attn_v4(v0v.x, v0v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s0, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    df_attn_v4(v1v.x, v1v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s1, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    df_attn_v4(v2v.x, v2v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s2, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    df_attn_v4(v3v.x, v3v.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(s3, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    cell = c0 + 4 >= cells ? c0 + 4 - cells : c0 + 4;\n"
    "  }\n"
    "  for (; p < p1; ++p) {\n"
    "    const uint2 kv = *reinterpret_cast<const uint2 *>(kbase + (cell * 8 + hkv) * 128 + b);\n"
    "    const uint2 vv = *reinterpret_cast<const uint2 *>(vbase + (cell * 8 + hkv) * 128 + b);\n"
    "    float sc = df_attn_dot4(q0, q1, q2, q3, kv.x, kv.y);\n"
    "    for (int off = 16; off > 0; off >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, off);\n"
    "    float a0, a1, a2, a3;\n"
    "    df_attn_v4(vv.x, vv.y, a0, a1, a2, a3);\n"
    "    df_attn_upd(sc, a0, a1, a2, a3, m, l, o0, o1, o2, o3);\n"
    "    cell = cell + 1 >= cells ? cell + 1 - cells : cell + 1;\n"
    "  }\n"
    "  *reinterpret_cast<float4 *>(po + b) = make_float4(o0, o1, o2, o3);\n"
    "  if (lane == 0) { pml[0] = m; pml[1] = l; }\n"
    "}\n"
    "// dflash_attn_combine: second stage of the split-K restructure. Grid (n, 8) x 128 threads,\n"
    "// same block geometry as dflash_attn: warp = q head, lane = 4 dims. Reads the nsplit\n"
    "// partials of its (row, q head) and folds them: M = max m_s; l = sum l_s * exp2(m_s - M);\n"
    "// o = sum o_s * exp2(m_s - M); out = o / l. An empty split (m = -1e30, l = 0) contributes\n"
    "// nothing because exp2(-1e30 - M) underflows to 0 (at least one split is non-empty because\n"
    "// the launcher only takes this path when lo < hi).\n"
    "extern \"C\" __global__ __launch_bounds__(128) void dflash_attn_combine(\n"
    "    const float * __restrict__ part, float * __restrict__ out,\n"
    "    long long nsplit, long long n) {\n"
    "  const int r = (int) blockIdx.x;\n"
    "  const int hkv = (int) blockIdx.y;\n"
    "  const int warp = (int) (threadIdx.x >> 5);\n"
    "  const int lane = (int) (threadIdx.x & 31);\n"
    "  const int h = hkv * 4 + warp;\n"
    "  const int b = lane * 4;\n"
    "  const long long nb = (long long) r * 32 + h;\n"
    "  const float * po = part + nb * nsplit * 128;\n"
    "  const float * pml = part + (long long) n * 32 * nsplit * 128 + nb * nsplit * 2;\n"
    "  float M = -1.0e30f;\n"
    "  for (long long s = 0; s < nsplit; ++s) {\n"
    "    if (pml[s * 2] > M) M = pml[s * 2];\n"
    "  }\n"
    "  float l = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
    "  for (long long s = 0; s < nsplit; ++s) {\n"
    "    const float ms = pml[s * 2];\n"
    "    const float ls = pml[s * 2 + 1];\n"
    "    const float w = exp2f(ms - M);\n"
    "    const float4 ov = *reinterpret_cast<const float4 *>(po + s * 128 + b);\n"
    "    l += ls * w;\n"
    "    o0 += ov.x * w;\n"
    "    o1 += ov.y * w;\n"
    "    o2 += ov.z * w;\n"
    "    o3 += ov.w * w;\n"
    "  }\n"
    "  const float inv = l > 0.0f ? 1.0f / l : 0.0f;\n"
    "  float * oh = out + (long long) nb * 128;\n"
    "  *reinterpret_cast<float4 *>(oh + b) = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);\n"
    "}\n"
    "\n";

static int32_t bi_kernels_init(void) {
    if (g_kernel_state != 0) {
        return g_kernel_state < 0 ? g_kernel_state : 0;
    }

    static const char * const rtc_names[] = {"libnvrtc.so", "libnvrtc.so.12",
                                             "/usr/local/cuda/lib64/libnvrtc.so", 0};
    static const char * const drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
    void * rtc = bi_dlopen_first(rtc_names);
    void * drv = bi_dlopen_first(drv_names);
    if (rtc == 0 || drv == 0) {
        g_kernel_state = BI_ERR_NO_NVRTC;
        return g_kernel_state;
    }

    bi_fn_nvcreate nv_create = (bi_fn_nvcreate) dlsym(rtc, "nvrtcCreateProgram");
    bi_fn_nvcompile nv_compile = (bi_fn_nvcompile) dlsym(rtc, "nvrtcCompileProgram");
    bi_fn_nvsize nv_ptx_size = (bi_fn_nvsize) dlsym(rtc, "nvrtcGetPTXSize");
    bi_fn_nvget nv_ptx = (bi_fn_nvget) dlsym(rtc, "nvrtcGetPTX");
    bi_fn_nvsize nv_log_size = (bi_fn_nvsize) dlsym(rtc, "nvrtcGetProgramLogSize");
    bi_fn_nvget nv_log = (bi_fn_nvget) dlsym(rtc, "nvrtcGetProgramLog");
    bi_fn_cuinit cu_init = (bi_fn_cuinit) dlsym(drv, "cuInit");
    bi_fn_cudev cu_dev = (bi_fn_cudev) dlsym(drv, "cuDeviceGet");
    bi_fn_cupctx cu_primary = (bi_fn_cupctx) dlsym(drv, "cuDevicePrimaryCtxRetain");
    bi_fn_cusetctx cu_set = (bi_fn_cusetctx) dlsym(drv, "cuCtxSetCurrent");
    bi_fn_cuattr cu_attr = (bi_fn_cuattr) dlsym(drv, "cuDeviceGetAttribute");
    bi_fn_cumod cu_load = (bi_fn_cumod) dlsym(drv, "cuModuleLoadData");
    bi_fn_cufn cu_fn = (bi_fn_cufn) dlsym(drv, "cuModuleGetFunction");
    bi_fn_culaunch cu_launch = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
    if (!nv_create || !nv_compile || !nv_ptx_size || !nv_ptx || !cu_init || !cu_dev ||
        !cu_primary || !cu_set || !cu_load || !cu_fn || !cu_launch || !cu_attr) {
        g_kernel_state = BI_ERR_NO_NVRTC;
        return g_kernel_state;
    }

    int dev_for_arch = 0;
    cu_init(0);
    if (cu_dev(&dev_for_arch, 0) != 0) {
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }

    // One translation unit from two sources: the kernels above and the four-lane attention
    // pair, which needs KVC_DIM and the other defines.
    const char * const bi_src_parts[] = {BI_KERNEL_SRC, BI_LORA_L4_SRC, BI_KV_L4_SRC,
                                         BI_KV_F_SRC, BI_KV_M_SRC, BI_KV_MP_SRC, BI_KV_M4_SRC,
                                         BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_W8A16_SRC, BI_P64_SRC, BI_A4_SRC, BI_ATTN_COMBINE_SRC, BI_ATTN_H32_SRC, BI_ATTN_H32_R16_SRC, BI_ATTN_H32_F32_SRC, BI_CHUNK64_SRC, BI_EMBD_SRC, BI_DFLASH_SRC, 0};
    size_t src_len = 1;
    for (int i = 0; bi_src_parts[i] != 0; ++i) {
        src_len += strlen(bi_src_parts[i]);
    }
    char * src_all = (char *) malloc(src_len);
    if (src_all == 0) {
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    src_all[0] = 0;
    for (int i = 0; bi_src_parts[i] != 0; ++i) {
        strcat(src_all, bi_src_parts[i]);
    }    void * prog = 0;
    if (nv_create(&prog, src_all, "blood_kernels.cu", 0, 0, 0) != 0) {
        free(src_all);
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    // The architecture is discovered, not assumed. RTX 5090 is sm_120 and the DGX Spark's GB10 is
    // sm_121, and a cubin does not cross between them, so a hardcoded target would silently exclude
    // one of the two machines this engine is for. Trying the exact target first, then the virtual
    // arch of the same version (the driver JITs PTX, which is what makes a newer minor work with an
    // older toolkit), keeps one binary valid on both.
    int cc_major = 0;
    int cc_minor = 0;
    if (cu_attr(&cc_major, BI_CU_ATTR_CC_MAJOR, dev_for_arch) != 0 ||
        cu_attr(&cc_minor, BI_CU_ATTR_CC_MINOR, dev_for_arch) != 0) {
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    char exact[32];
    char virtual_[32];
    build_arch(exact, sizeof exact, "sm_", cc_major, cc_minor);
    build_arch(virtual_, sizeof virtual_, "compute_", cc_major, cc_minor);
    // The family-specific target first: the P3 W4A4 kernels use sm_120a-only
    // instructions (mma.kind::mxf4nvf4.block_scale, cvt.e2m1x2).  NVRTC
    // accepts them under the plain arch too (it emits PTX without assembling
    // it), so a plain `sm_120` attempt would win the loop and the module load
    // would then fail; the `a` targets are tried first and NVRTC rejects them
    // where they do not exist (Hopper and older), falling through to plain.
    char exact_a[32];
    char virtual_a[32];
    snprintf(exact_a, sizeof exact_a, "%sa", exact);
    snprintf(virtual_a, sizeof virtual_a, "%sa", virtual_);

    const char * chosen = 0;
    const char * attempts[4] = {exact_a, virtual_a, exact, virtual_};
    for (int i = 0; i < 4; i++) {
        char opt[64];
        snprintf(opt, sizeof opt, "--gpu-architecture=%s", attempts[i]);
        const char * opts[2] = {opt, "--std=c++17"};
        if (nv_compile(prog, 2, opts) == 0) {
            chosen = attempts[i];
            break;
        }
        // A kernel that will not compile is a mistake in the source above, and the compiler's own
        // words are the only useful account of it.
        if (nv_log_size != 0 && nv_log != 0) {
            bi_size_t log_bytes = 0;
            if (nv_log_size(prog, &log_bytes) == 0 && log_bytes > 1) {
                char * text = (char *) malloc((size_t) log_bytes + 1);
                if (text != 0) {
                    if (nv_log(prog, text) == 0) {
                        text[log_bytes] = 0;
                        fprintf(stderr, "nvrtc (%s):\n%s\n", attempts[i], text);
                    }
                    free(text);
                }
            }
        }
    }
    if (chosen == 0) {
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    snprintf(g_kernel_arch, sizeof g_kernel_arch, "%s", chosen);
    bi_size_t ptx_size = 0;
    if (nv_ptx_size(prog, &ptx_size) != 0 || ptx_size == 0) {
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    char * ptx = (char *) malloc((size_t) ptx_size);
    if (ptx == 0 || nv_ptx(prog, ptx) != 0) {
        free(ptx);
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }

    // The primary context is the one `cudart` allocates in, so buffers from `bi_alloc` are visible
    // to these kernels.
    int dev = 0;
    void * ctx = 0;
    cu_init(0);
    if (cu_dev(&dev, 0) != 0 || cu_primary(&ctx, dev) != 0 || cu_set(ctx) != 0) {
        free(ptx);
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    void * mod = 0;
    if (cu_load(&mod, ptx) != 0) {
        free(ptx);
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    free(src_all);
    free(ptx);
    void * fn = 0;
    void * fn_gemv = 0;
    void * fn_gemv_nv4 = 0;
    void * fn_read = 0;
    void * fn_kv_put = 0;
    void * fn_kv_put_l4 = 0;
    void * fn_kv_partial = 0;
    void * fn_kv_partial_f = 0;
    void * fn_kv_partial_m = 0;
    void * fn_kv_combine_p64 = 0;
    void * fn_kv_combine_p64b = 0;
    void * fn_kv_put_b64 = 0;
    void * fn_kv_snap_b64 = 0;
    void * fn_kv_partial_h32 = 0;
    void * fn_kv_partial_h32_r16 = 0;
    void * fn_kv_partial_h32_f32 = 0;
    void * fn_kv_partial_mp2 = 0;
    void * fn_kv_partial_mp4 = 0;
    void * fn_kv_partial_mp8 = 0;
    void * fn_kv_combine = 0;
    void * fn_kv_partial_l4 = 0;
    void * fn_kv_partial_m4 = 0;
    void * fn_kv_put_l4_pos = 0;
    void * fn_kv_put_b8 = 0;
    void * fn_kv_snap_b8 = 0;
    void * fn_kv_partial_l4_pos = 0;
    void * fn_kv_partial_m4_pos = 0;
    void * fn_loop_mixer_l4 = 0;
    void * fn_loop_entry_l4 = 0;
    void * fn_loop_mixer_l8 = 0;
    void * fn_loop_entry_l8 = 0;
    void * fn_kv_combine_l4 = 0;
    void * fn_kv_partial_i16 = 0;
    void * fn_kv_combine_i16 = 0;
    void * fn_kv_snap_i16 = 0;
    void * fn_kv_snap_xfer = 0;
    void * fn_gemv_nv4_l4 = 0;
    void * fn_gemv_nv4_k4m = 0;
    void * fn_gemv_nv4_k8m = 0;
    void * fn_gemm_wm = 0;
    void * fn_gemm_k4 = 0;
    void * fn_gemm_tma = 0;
    void * fn_gemm_w4a16 = 0;
    void * fn_gemm_w8a16 = 0;
    void * fn_gemm_p64 = 0;
    void * fn_a4_quant = 0;
    void * fn_gemm_a4 = 0;
    void * fn_a4_ref = 0;
    void * fn_p64_cvt_x = 0;
    void * fn_x_split8 = 0;
    void * fn_gemv_nv4_k8v = 0;
    void * fn_gemv_nv4_k4p = 0;
    void * fn_gemv_nv4_k4q = 0;
    void * fn_gemv_nv4_k4r = 0;
    void * fn_gemv_nv4_k4s = 0;
    void * fn_gemv_nv4_k4t = 0;
    void * fn_elem_norm = 0;
    void * fn_elem_silu = 0;
    void * fn_elem_add = 0;
    void * fn_res_norm = 0;
    void * fn_res_norm4 = 0;
    void * fn_elem_add4 = 0;
    void * fn_elem_silu4 = 0;
    void * fn_res_gate4 = 0;
    void * fn_res_copy4 = 0;
    void * fn_res_qk4 = 0;
    void * fn_res_norm8 = 0;
    void * fn_elem_add8 = 0;
    void * fn_elem_silu8 = 0;
    void * fn_res_gate8 = 0;
    void * fn_res_copy8 = 0;
    void * fn_res_qk8 = 0;
    void * fn_res_norm64 = 0;
    void * fn_elem_add64 = 0;
    void * fn_elem_silu64 = 0;
    void * fn_res_gate64 = 0;
    void * fn_res_copy64 = 0;
    void * fn_res_qk64 = 0;
    void * fn_res_norm_add64 = 0;
    void * fn_res_qkv64 = 0;
    void * fn_copy_flat64 = 0;
    void * fn_loop_mixer_64 = 0;
    void * fn_loop_entry_64 = 0;
    void * fn_res_lora_a3_64 = 0;
    void * fn_res_lora_b3_64 = 0;
    void * fn_res_lora_a2_64 = 0;
    void * fn_res_lora_b2_64 = 0;
    void * fn_res_lora_a_64 = 0;
    void * fn_res_lora_b_64 = 0;
    void * fn_res_qk = 0;
    void * fn_res_gate = 0;
    void * fn_res_copy = 0;
    void * fn_res_lora = 0;
    void * fn_res_lora_a = 0;
    void * fn_res_lora_b = 0;
    void * fn_res_lora_a3 = 0;
    void * fn_res_lora_a3_l4 = 0;
    void * fn_res_lora_b3_l4 = 0;
    void * fn_res_lora_a2_l4 = 0;
    void * fn_res_lora_b2_l4 = 0;
    void * fn_res_lora_a_l4 = 0;
    void * fn_res_lora_b_l4 = 0;
    void * fn_res_lora_b3 = 0;
    void * fn_res_lora_a2 = 0;
    void * fn_res_lora_b2 = 0;
    void * fn_res_softcap = 0;
    void * fn_logit_argmax8 = 0;
    void * fn_gemv_nv4_k = 0;
    void * fn_gemv_nv4_probe = 0;
    void * fn_gemv_nv4_kt = 0;
    void * fn_gemv_nv4_r2 = 0;
    void * fn_gemv_nv4_r4 = 0;
    void * fn_gemv_nv4_r8 = 0;
    void * fn_embd = 0;
    void * fn_dflash_ring_put = 0;
    void * fn_dflash_bf16_gemm = 0;
    void * fn_dflash_conv2 = 0;
    void * fn_dflash_qk_prepare = 0;
    void * fn_dflash_attn = 0;
    void * fn_dflash_attn_split = 0;
    void * fn_dflash_attn_combine = 0;
    void * fn_dflash_f32_to_bf16 = 0;
    void * fn_dflash_lp_chunk = 0;
    void * fn_dflash_lp_merge = 0;
    void * fn_dflash_candidate_path = 0;
    if (cu_fn(&fn, mod, "dequant_q8_0") != 0 || cu_fn(&fn_gemv, mod, "gemv_q8_0") != 0
        || cu_fn(&fn_gemv_nv4, mod, "gemv_nvfp4") != 0 || cu_fn(&fn_read, mod, "read_bench") != 0
        || cu_fn(&fn_kv_put, mod, "kv_put") != 0
        || cu_fn(&fn_kv_put_l4, mod, "kv_put_l4") != 0 || cu_fn(&fn_kv_partial, mod, "kv_attn_partial") != 0
        || cu_fn(&fn_kv_partial_f, mod, "kv_attn_partial_f") != 0
        || cu_fn(&fn_kv_partial_m, mod, "kv_attn_partial_m") != 0
        || cu_fn(&fn_kv_combine_p64, mod, "kv_attn_combine_p64") != 0
        || cu_fn(&fn_kv_partial_h32, mod, "kv_attn_partial_h32") != 0
        || cu_fn(&fn_kv_partial_h32_r16, mod, "kv_attn_partial_h32_r16") != 0
        || cu_fn(&fn_kv_partial_h32_f32, mod, "kv_attn_partial_h32_f32") != 0
        || cu_fn(&fn_kv_partial_mp2, mod, "kv_attn_partial_mp2") != 0
        || cu_fn(&fn_kv_partial_mp4, mod, "kv_attn_partial_mp4") != 0
        || cu_fn(&fn_kv_partial_mp8, mod, "kv_attn_partial_mp8") != 0
        || cu_fn(&fn_kv_combine, mod, "kv_attn_combine") != 0
        || cu_fn(&fn_kv_partial_l4, mod, "kv_attn_partial_l4") != 0
        || cu_fn(&fn_kv_partial_m4, mod, "kv_attn_partial_m4") != 0
        || cu_fn(&fn_kv_put_l4_pos, mod, "kv_put_l4_pos") != 0
        || cu_fn(&fn_kv_put_b8, mod, "kv_put_b8") != 0
        || cu_fn(&fn_kv_snap_b8, mod, "kv_snap_b8") != 0
        || cu_fn(&fn_kv_partial_l4_pos, mod, "kv_attn_partial_l4_pos") != 0
        || cu_fn(&fn_kv_partial_m4_pos, mod, "kv_attn_partial_m4_pos") != 0
        || cu_fn(&fn_loop_mixer_l4, mod, "loop_mixer_l4") != 0
        || cu_fn(&fn_loop_entry_l4, mod, "loop_entry_l4") != 0
        || cu_fn(&fn_loop_mixer_l8, mod, "loop_mixer_l8") != 0
        || cu_fn(&fn_loop_entry_l8, mod, "loop_entry_l8") != 0
        || cu_fn(&fn_kv_combine_l4, mod, "kv_attn_combine_l4") != 0
        || cu_fn(&fn_kv_partial_i16, mod, "kv_attn_partial_i16") != 0
        || cu_fn(&fn_kv_combine_i16, mod, "kv_attn_combine_i16") != 0
        || cu_fn(&fn_kv_snap_i16, mod, "kv_snap_i16") != 0
        || cu_fn(&fn_kv_snap_xfer, mod, "kv_snap_xfer") != 0
        || cu_fn(&fn_gemv_nv4_l4, mod, "gemv_nvfp4_l4") != 0
        || cu_fn(&fn_gemv_nv4_k4m, mod, "gemv_nvfp4_k4m") != 0
        || cu_fn(&fn_gemv_nv4_k8m, mod, "gemv_nvfp4_k8m") != 0
        || cu_fn(&fn_gemm_wm, mod, "gemm_nvfp4_m") != 0
        || cu_fn(&fn_gemm_k4, mod, "gemm_nvfp4_k4") != 0
        || cu_fn(&fn_gemm_tma, mod, "gemm_nvfp4_tma") != 0
        || cu_fn(&fn_gemm_w4a16, mod, "gemm_nvfp4_w4a16") != 0
        || cu_fn(&fn_gemm_w8a16, mod, "gemm_nvfp4_w8a16") != 0
        || cu_fn(&fn_gemm_p64, mod, "gemm_nvfp4_p64") != 0
        || cu_fn(&fn_a4_quant, mod, "a4_quantize_rows") != 0
        || cu_fn(&fn_gemm_a4, mod, "gemm_nvfp4_a4") != 0
        || cu_fn(&fn_a4_ref, mod, "a4_ref") != 0
        || cu_fn(&fn_p64_cvt_x, mod, "p64_cvt_x") != 0
        || cu_fn(&fn_x_split8, mod, "x_split8i") != 0
        || cu_fn(&fn_gemv_nv4_k8v, mod, "gemv_nvfp4_k8v") != 0
        || cu_fn(&fn_gemv_nv4_k4p, mod, "gemv_nvfp4_k4p") != 0
        || cu_fn(&fn_gemv_nv4_k4q, mod, "gemv_nvfp4_k4q") != 0
        || cu_fn(&fn_gemv_nv4_k4r, mod, "gemv_nvfp4_k4r") != 0
        || cu_fn(&fn_gemv_nv4_k4s, mod, "gemv_nvfp4_k4s") != 0
        || cu_fn(&fn_gemv_nv4_k4t, mod, "gemv_nvfp4_k4t") != 0
        || cu_fn(&fn_elem_norm, mod, "elem_norm") != 0 || cu_fn(&fn_elem_silu, mod, "elem_silu") != 0
        || cu_fn(&fn_elem_add, mod, "elem_add") != 0
        || cu_fn(&fn_res_norm, mod, "res_norm") != 0
        || cu_fn(&fn_res_norm4, mod, "res_norm4") != 0
        || cu_fn(&fn_elem_add4, mod, "elem_add4") != 0 || cu_fn(&fn_elem_silu4, mod, "elem_silu4") != 0
        || cu_fn(&fn_res_gate4, mod, "res_gate4") != 0 || cu_fn(&fn_res_copy4, mod, "res_copy4") != 0
        || cu_fn(&fn_res_qk4, mod, "res_qk4") != 0
        || cu_fn(&fn_res_norm8, mod, "res_norm8") != 0
        || cu_fn(&fn_elem_add8, mod, "elem_add8") != 0
        || cu_fn(&fn_elem_silu8, mod, "elem_silu8") != 0
        || cu_fn(&fn_res_gate8, mod, "res_gate8") != 0
        || cu_fn(&fn_res_copy8, mod, "res_copy8") != 0
        || cu_fn(&fn_res_qk8, mod, "res_qk8") != 0
        || cu_fn(&fn_res_norm64, mod, "res_norm64") != 0
        || cu_fn(&fn_elem_add64, mod, "elem_add64") != 0
        || cu_fn(&fn_elem_silu64, mod, "elem_silu64") != 0
        || cu_fn(&fn_res_gate64, mod, "res_gate64") != 0
        || cu_fn(&fn_res_copy64, mod, "res_copy64") != 0
        || cu_fn(&fn_res_qk64, mod, "res_qk64") != 0
        || cu_fn(&fn_res_norm_add64, mod, "res_norm_add64") != 0
        || cu_fn(&fn_res_qkv64, mod, "res_qkv64") != 0
        || cu_fn(&fn_copy_flat64, mod, "copy_flat64") != 0
        || cu_fn(&fn_loop_mixer_64, mod, "loop_mixer_64") != 0
        || cu_fn(&fn_loop_entry_64, mod, "loop_entry_64") != 0
        || cu_fn(&fn_res_lora_a3_64, mod, "res_lora_a3_64") != 0
        || cu_fn(&fn_res_lora_b3_64, mod, "res_lora_b3_64") != 0
        || cu_fn(&fn_res_lora_a2_64, mod, "res_lora_a2_64") != 0
        || cu_fn(&fn_res_lora_b2_64, mod, "res_lora_b2_64") != 0
        || cu_fn(&fn_res_lora_a_64, mod, "res_lora_a_64") != 0
        || cu_fn(&fn_res_lora_b_64, mod, "res_lora_b_64") != 0
        || cu_fn(&fn_kv_combine_p64b, mod, "kv_attn_combine_p64b") != 0
        || cu_fn(&fn_kv_put_b64, mod, "kv_put_b64") != 0
        || cu_fn(&fn_kv_snap_b64, mod, "kv_snap_b64") != 0
        || cu_fn(&fn_res_qk, mod, "res_qk") != 0
        || cu_fn(&fn_res_gate, mod, "res_gate") != 0 || cu_fn(&fn_res_copy, mod, "res_copy") != 0
        || cu_fn(&fn_res_lora, mod, "res_lora") != 0
        || cu_fn(&fn_res_lora_a, mod, "res_lora_a") != 0
        || cu_fn(&fn_res_lora_b, mod, "res_lora_b") != 0
        || cu_fn(&fn_res_lora_a3, mod, "res_lora_a3") != 0
        || cu_fn(&fn_res_lora_a3_l4, mod, "res_lora_a3_l4") != 0
        || cu_fn(&fn_res_lora_b3_l4, mod, "res_lora_b3_l4") != 0
        || cu_fn(&fn_res_lora_a2_l4, mod, "res_lora_a2_l4") != 0
        || cu_fn(&fn_res_lora_b2_l4, mod, "res_lora_b2_l4") != 0
        || cu_fn(&fn_res_lora_a_l4, mod, "res_lora_a_l4") != 0
        || cu_fn(&fn_res_lora_b_l4, mod, "res_lora_b_l4") != 0
        || cu_fn(&fn_res_lora_b3, mod, "res_lora_b3") != 0
        || cu_fn(&fn_res_lora_a2, mod, "res_lora_a2") != 0
        || cu_fn(&fn_res_lora_b2, mod, "res_lora_b2") != 0
        || cu_fn(&fn_res_softcap, mod, "res_softcap") != 0
        || cu_fn(&fn_logit_argmax8, mod, "logit_argmax8") != 0
        || cu_fn(&fn_gemv_nv4_k, mod, "gemv_nvfp4_k") != 0
        || cu_fn(&fn_gemv_nv4_probe, mod, "gemv_nvfp4_probe") != 0
        || cu_fn(&fn_gemv_nv4_kt, mod, "gemv_nvfp4_kt") != 0
        || cu_fn(&fn_gemv_nv4_r2, mod, "gemv_nvfp4_r2") != 0
        || cu_fn(&fn_gemv_nv4_r4, mod, "gemv_nvfp4_r4") != 0
        || cu_fn(&fn_gemv_nv4_r8, mod, "gemv_nvfp4_r8") != 0
        || cu_fn(&fn_embd, mod, "embd_dequant_rows") != 0
        || cu_fn(&fn_dflash_ring_put, mod, "dflash_ring_put") != 0
        || cu_fn(&fn_dflash_bf16_gemm, mod, "dflash_bf16_gemm") != 0
        || cu_fn(&fn_dflash_conv2, mod, "dflash_conv2") != 0
        || cu_fn(&fn_dflash_qk_prepare, mod, "dflash_qk_prepare") != 0
        || cu_fn(&fn_dflash_attn, mod, "dflash_attn") != 0
        || cu_fn(&fn_dflash_attn_split, mod, "dflash_attn_split") != 0
        || cu_fn(&fn_dflash_attn_combine, mod, "dflash_attn_combine") != 0
        || cu_fn(&fn_dflash_f32_to_bf16, mod, "dflash_f32_to_bf16") != 0
        || cu_fn(&fn_dflash_lp_chunk, mod, "dflash_lp_chunk") != 0
        || cu_fn(&fn_dflash_lp_merge, mod, "dflash_lp_merge") != 0
        || cu_fn(&fn_dflash_candidate_path, mod, "dflash_candidate_path") != 0) {
        g_kernel_state = BI_ERR_KERNEL_LOAD;
        return g_kernel_state;
    }
    g_kernel_module = mod;
    g_kernel_dequant = fn;
    g_kernel_gemv = fn_gemv;
    g_kernel_gemv_nv4 = fn_gemv_nv4;
    g_kernel_read = fn_read;
    g_kernel_kv_put = fn_kv_put;
    g_kernel_kv_put_l4 = fn_kv_put_l4;
    g_kernel_kv_partial = fn_kv_partial;
    g_kernel_kv_partial_f = fn_kv_partial_f;
    g_kernel_kv_partial_m = fn_kv_partial_m;
    g_kernel_kv_combine_p64 = fn_kv_combine_p64;
    g_kernel_kv_partial_h32 = fn_kv_partial_h32;
    g_kernel_kv_partial_h32_r16 = fn_kv_partial_h32_r16;
    g_kernel_kv_partial_h32_f32 = fn_kv_partial_h32_f32;
    g_kernel_kv_partial_mp2 = fn_kv_partial_mp2;
    g_kernel_kv_partial_mp4 = fn_kv_partial_mp4;
    g_kernel_kv_partial_mp8 = fn_kv_partial_mp8;
    g_kernel_kv_combine = fn_kv_combine;
    g_kernel_kv_partial_l4 = fn_kv_partial_l4;
    g_kernel_kv_partial_m4 = fn_kv_partial_m4;
    g_kernel_kv_put_l4_pos = fn_kv_put_l4_pos;
    g_kernel_kv_put_b8 = fn_kv_put_b8;
    g_kernel_kv_snap_b8 = fn_kv_snap_b8;
    g_kernel_kv_partial_l4_pos = fn_kv_partial_l4_pos;
    g_kernel_kv_partial_m4_pos = fn_kv_partial_m4_pos;
    g_kernel_loop_mixer_l4 = fn_loop_mixer_l4;
    g_kernel_loop_entry_l4 = fn_loop_entry_l4;
    g_kernel_loop_mixer_l8 = fn_loop_mixer_l8;
    g_kernel_loop_entry_l8 = fn_loop_entry_l8;
    g_kernel_kv_combine_l4 = fn_kv_combine_l4;
    g_kernel_kv_partial_i16 = fn_kv_partial_i16;
    g_kernel_kv_combine_i16 = fn_kv_combine_i16;
    g_kernel_kv_snap_i16 = fn_kv_snap_i16;
    g_kernel_kv_snap_xfer = fn_kv_snap_xfer;
    g_kernel_gemv_nv4_l4 = fn_gemv_nv4_l4;
    g_kernel_gemv_nv4_k4m = fn_gemv_nv4_k4m;
    g_kernel_gemv_nv4_k8m = fn_gemv_nv4_k8m;
    g_kernel_gemm_wm = fn_gemm_wm;
    g_kernel_gemm_k4 = fn_gemm_k4;
    g_kernel_gemm_tma = fn_gemm_tma;
    g_kernel_gemm_w4a16 = fn_gemm_w4a16;
    g_kernel_gemm_w8a16 = fn_gemm_w8a16;
    g_kernel_gemm_p64 = fn_gemm_p64;
    g_kernel_a4_quant = fn_a4_quant;
    g_kernel_gemm_a4 = fn_gemm_a4;
    g_kernel_a4_ref = fn_a4_ref;
    g_kernel_p64_cvt_x = fn_p64_cvt_x;
    g_kernel_x_split8 = fn_x_split8;
    g_kernel_gemv_nv4_k8v = fn_gemv_nv4_k8v;
    g_kernel_gemv_nv4_k4p = fn_gemv_nv4_k4p;
    g_kernel_gemv_nv4_k4q = fn_gemv_nv4_k4q;
    g_kernel_gemv_nv4_k4r = fn_gemv_nv4_k4r;
    g_kernel_gemv_nv4_k4s = fn_gemv_nv4_k4s;
    g_kernel_gemv_nv4_k4t = fn_gemv_nv4_k4t;
    g_kernel_elem_norm = fn_elem_norm;
    g_kernel_elem_silu = fn_elem_silu;
    g_kernel_elem_add = fn_elem_add;
    g_kernel_res_norm = fn_res_norm;
    g_kernel_res_norm4 = fn_res_norm4;
    g_kernel_elem_add4 = fn_elem_add4;
    g_kernel_elem_silu4 = fn_elem_silu4;
    g_kernel_res_gate4 = fn_res_gate4;
    g_kernel_res_copy4 = fn_res_copy4;
    g_kernel_res_qk4 = fn_res_qk4;
    g_kernel_res_norm8 = fn_res_norm8;
    g_kernel_elem_add8 = fn_elem_add8;
    g_kernel_elem_silu8 = fn_elem_silu8;
    g_kernel_res_gate8 = fn_res_gate8;
    g_kernel_res_copy8 = fn_res_copy8;
    g_kernel_res_qk8 = fn_res_qk8;
    g_kernel_res_norm64 = fn_res_norm64;
    g_kernel_elem_add64 = fn_elem_add64;
    g_kernel_elem_silu64 = fn_elem_silu64;
    g_kernel_res_gate64 = fn_res_gate64;
    g_kernel_res_copy64 = fn_res_copy64;
    g_kernel_res_qk64 = fn_res_qk64;
    g_kernel_res_norm_add64 = fn_res_norm_add64;
    g_kernel_res_qkv64 = fn_res_qkv64;
    g_kernel_copy_flat64 = fn_copy_flat64;
    g_kernel_loop_mixer_64 = fn_loop_mixer_64;
    g_kernel_loop_entry_64 = fn_loop_entry_64;
    g_kernel_res_lora_a3_64 = fn_res_lora_a3_64;
    g_kernel_res_lora_b3_64 = fn_res_lora_b3_64;
    g_kernel_res_lora_a2_64 = fn_res_lora_a2_64;
    g_kernel_res_lora_b2_64 = fn_res_lora_b2_64;
    g_kernel_res_lora_a_64 = fn_res_lora_a_64;
    g_kernel_res_lora_b_64 = fn_res_lora_b_64;
    g_kernel_kv_combine_p64b = fn_kv_combine_p64b;
    g_kernel_kv_put_b64 = fn_kv_put_b64;
    g_kernel_kv_snap_b64 = fn_kv_snap_b64;
    g_kernel_res_qk = fn_res_qk;
    g_kernel_res_gate = fn_res_gate;
    g_kernel_res_copy = fn_res_copy;
    g_kernel_res_lora = fn_res_lora;
    g_kernel_res_lora_a = fn_res_lora_a;
    g_kernel_res_lora_b = fn_res_lora_b;
    g_kernel_res_lora_a3 = fn_res_lora_a3;
    g_kernel_res_lora_a3_l4 = fn_res_lora_a3_l4;
    g_kernel_res_lora_b3_l4 = fn_res_lora_b3_l4;
    g_kernel_res_lora_a2_l4 = fn_res_lora_a2_l4;
    g_kernel_res_lora_b2_l4 = fn_res_lora_b2_l4;
    g_kernel_res_lora_a_l4 = fn_res_lora_a_l4;
    g_kernel_res_lora_b_l4 = fn_res_lora_b_l4;
    g_kernel_res_lora_b3 = fn_res_lora_b3;
    g_kernel_res_lora_a2 = fn_res_lora_a2;
    g_kernel_res_lora_b2 = fn_res_lora_b2;
    g_kernel_res_softcap = fn_res_softcap;
    g_kernel_logit_argmax8 = fn_logit_argmax8;
    g_kernel_gemv_nv4_k = fn_gemv_nv4_k;
    g_kernel_gemv_nv4_probe = fn_gemv_nv4_probe;
    g_kernel_gemv_nv4_kt = fn_gemv_nv4_kt;
    g_kernel_gemv_nv4_r2 = fn_gemv_nv4_r2;
    g_kernel_gemv_nv4_r4 = fn_gemv_nv4_r4;
    g_kernel_gemv_nv4_r8 = fn_gemv_nv4_r8;
    g_kernel_embd_dequant = fn_embd;
    g_kernel_dflash_ring_put = fn_dflash_ring_put;
    g_kernel_dflash_bf16_gemm = fn_dflash_bf16_gemm;
    g_kernel_dflash_conv2 = fn_dflash_conv2;
    g_kernel_dflash_qk_prepare = fn_dflash_qk_prepare;
    g_kernel_dflash_attn = fn_dflash_attn;
    g_kernel_dflash_attn_split = fn_dflash_attn_split;
    g_kernel_dflash_attn_combine = fn_dflash_attn_combine;
    g_kernel_dflash_f32_to_bf16 = fn_dflash_f32_to_bf16;
    g_kernel_dflash_lp_chunk = fn_dflash_lp_chunk;
    g_kernel_dflash_lp_merge = fn_dflash_lp_merge;
    g_kernel_dflash_candidate_path = fn_dflash_candidate_path;
    g_kernel_state = 1;
    // vibe/attn-prec BLOOD_ATTN_F32 (default off): set the device global that switches
    // every attention kernel's softmax exp (KV_EXP / H32_EXP) from the fast intrinsic to
    // accurate expf.  Unset/empty/0 leaves g_kv_f32acc 0, and KV_EXP then compiles to exactly
    // the shipped __expf, so the off path is byte-identical to main.
    {
        const char * e32 = getenv("BLOOD_ATTN_F32");
        if (e32 != 0 && (strcmp(e32, "on") == 0 || strcmp(e32, "1") == 0 ||
                         strcmp(e32, "true") == 0 || strcmp(e32, "yes") == 0)) {
            void * fn_set = 0;
            if (cu_fn(&fn_set, mod, "kv_set_f32acc") == 0 && fn_set != 0) {
                int64_t one = 1;
                void * sargs[] = {&one};
                (void) cu_launch(fn_set, 1, 1, 1, 1, 1, 1, 0, (void *) stream(), sargs, 0);
            }
        }
    }
    return 0;
}

// 0 when the runtime compiler produced a kernel, otherwise the negative code from the attempt.
int32_t bi_kernel_status(void) {
    return bi_kernels_init();
}

// Uploads raw bytes: Q8_0 weights are a byte blob, not f32.
int32_t bi_copy_h2d_bytes(int64_t dst, const void * src, int64_t bytes) {
    bi_slot * slot = resolve(dst);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (bytes != slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    int rc = cudaMemcpyAsync((void *) (intptr_t) slot->address, src, (bi_size_t) bytes,
                             BI_MEMCPY_H2D, s);
    if (rc != 0) {
        return (int32_t) rc;
    }
    return (int32_t) cudaStreamSynchronize(s);
}

// s30 (BLOOD_EMBD_GPU): enqueues a raw-byte upload at byte offset `dst_byte` and returns without
// draining the stream -- the byte twin of bi_copy_h2d_at_async. The caller keeps `src` alive until
// something waits on the stream (a later synchronous copy or bi_sync), exactly as the f32 async
// upload requires.
int32_t bi_copy_h2d_bytes_at_async(int64_t dst, int64_t dst_byte, const void * src, int64_t bytes) {
    bi_slot * slot = resolve(dst);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (dst_byte < 0 || bytes <= 0 || dst_byte + bytes > slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    return (int32_t) cudaMemcpyAsync((void *) (intptr_t) (slot->address + dst_byte), src,
                                     (bi_size_t) bytes, BI_MEMCPY_H2D, s);
}

// Dequantizes `n_blocks` Q8_0 blocks starting at block `src_block` in `src` into f32 `dst` starting
// at block `dst_block`, on the same stream cuBLAS uses so a following gemm sees the result without an
// extra synchronisation.
//
// The offsets exist because the LM head is 128000 x 2048: dequantising it whole would need a 1 GB f32
// scratch next to the 1.73 GB of resident weights, which does not fit this card. Callers walk it in
// row-chunks through a 64 MB scratch instead, and that needs a block offset at both ends.
int32_t bi_dequant_q8_0(int64_t dst, int64_t dst_block, int64_t src, int64_t src_block,
                        int64_t n_blocks) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_src = resolve(src);
    if (s_dst == 0 || s_src == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    // Every bound is checked against the allocation the handle records, because a kernel launched
    // past the end of a buffer corrupts whatever the allocator put next to it.
    if (n_blocks <= 0 || src_block < 0 || dst_block < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t src_end = (src_block + n_blocks) * 34;
    int64_t dst_end = (dst_block + n_blocks) * 128;
    if (src_end > s_src->bytes || dst_end > s_dst->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_src->bytes % 34 != 0 || s_dst->bytes % 128 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    static bi_fn_culaunch launch = 0;
    if (launch == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_NO_NVRTC;
        }
        launch = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
        if (launch == 0) {
            return BI_ERR_NO_NVRTC;
        }
    }
    // The kernel takes pointers, so the offsets are applied here, after the range checks above.
    int64_t src_addr = s_src->address + src_block * 34;
    int64_t dst_addr = s_dst->address + dst_block * 128;
    void * args[] = {&src_addr, &dst_addr, &n_blocks};
    unsigned threads = 256;
    unsigned grid = (unsigned) ((n_blocks + threads - 1) / threads);
    int rc = launch(g_kernel_dequant, grid, 1, 1, threads, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The shared-memory ceiling the fused GEMV can use without opting into the larger dynamic limit: a
// column count of 7680 needs 30 KB, and asking past 48 KB would silently fail at launch time.
#define BI_GEMV_SMEM_MAX 49152

// The activation tile the NVFP4 GEMV walks `x` in, in floats. Must match NV4_TILE in the kernel source.
#define NV4_TILE 4096

// The activation tile the four-lane GEMV walks in, in positions. Must match NV4L_TILE in the kernel
// source: a mismatch would launch with too little shared memory and fail the launch rather than the
// arithmetic, which is the better of the two failures but still a failure.
#define BI_L4_TILE 2048

// KV heads, matching KVC_KVHEADS in the kernel source. The launch grid's second dimension is this
// many blocks, one a KV head, so the number is not a literal at the launch site.
#define BI_KV_HEADS 2

// Positions one attention launch covers, matching the prefill batch the resident path hands it. A
// kernel takes this many query pointers whether or not the batch uses them, so the number is the
// width of the attention entry point rather than a tuning knob.
#define BI_KV_BATCH 8

// The most blocks a launch asks for. Beyond it the launcher loops, one launch a chunk, so a tensor taller
// than the cap is fully covered; the value is a driver-limit guard, not a tuning knob.
#define MAX_GRID 2048u

// Fused Q8_0 GEMV: `y = dequant(w) * x` without ever materialising `dequant(w)`.
//
// `w` is `rows * cols / 32` blocks of 34 bytes, `x` is `cols` floats and `y` is `rows` floats. The
// bounds are checked against each allocation the handle records, the same as every other entry point
// here: a kernel launched past the end of a buffer corrupts the allocator's neighbours.
int32_t bi_gemv_q8(int64_t dst, int64_t w, int64_t x, int64_t rows, int64_t cols) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_w = resolve(w);
    bi_slot * s_x = resolve(x);
    if (s_dst == 0 || s_w == 0 || s_x == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 32 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (cols * 4 > BI_GEMV_SMEM_MAX || s_w->bytes % 34 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t bpr = cols / 32;
    if (s_w->bytes < rows * bpr * 34 || s_x->bytes < cols * 4 || s_dst->bytes < rows * 4) {
        return BI_ERR_SIZE_MISMATCH;
    }
    static bi_fn_culaunch launch = 0;
    if (launch == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_NO_NVRTC;
        }
        launch = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
        if (launch == 0) {
            return BI_ERR_NO_NVRTC;
        }
    }
    int64_t w_addr = s_w->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_dst->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_bpr = (int) bpr;
    void * args[] = {&w_addr, &x_addr, &y_addr, &i_rows, &i_cols, &i_bpr};
    // Sixteen warps a block is measured, not assumed: four, eight, sixteen and thirty-two give 33.3,
    // 30.8, 29.3 and 33.5 µs for a 2048 x 2048 matvec on this card, and sixteen also wins on the LM
    // head (290 µs against 313). A small matvec is latency-bound, so more warps a block means more
    // rows in flight per launch.
    unsigned warps = 8;
    unsigned threads = warps * 32;
    // Eight rows per block, and the tensor walked in chunks of the grid cap so nothing past it is skipped.
    const int64_t chunk_rows = (int64_t) (MAX_GRID * warps);
    int64_t done = 0;
    while (done < rows) {
        int64_t left = rows - done;
        int chunk = (int) (left < chunk_rows ? left : chunk_rows);
        int64_t w_at = w_addr + done * cols * 4;
        int64_t y_at = y_addr + done * 4;
        void * chunk_args[] = {&w_at, &x_addr, &y_at, &chunk, &i_cols, &i_bpr};
        unsigned grid = ((unsigned) chunk + warps - 1) / warps;
        int rc = launch(g_kernel_gemv, grid, 1, 1, threads, 1, 1, (unsigned) (cols * 4),
                        (void *) stream(), chunk_args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + chunk;
    }
    return 0;
}

// The tiled k-column product: `dst[r*k + j] = dequant(codes row r) * x[:, j] * ts`, one read of the
// codes for all k columns, four rows to a lane.
int32_t bi_gemv_nvfp4_kt(int64_t dst, int64_t codes, int64_t scales, int64_t x, int64_t rows,
                         int64_t cols, int64_t k_in, int64_t ts_bits, int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x = resolve(x);
    if (s_dst == 0 || s_codes == 0 || s_scales == 0 || s_x == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || k_in <= 0 || k_in > 8) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < rows * (cols / 2) || s_scales->bytes < rows * groups) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x->bytes < cols * k_in * 4 || s_dst->bytes < rows * k_in * 4) {
        return BI_ERR_SIZE_MISMATCH;
    }
    static bi_fn_culaunch launch = 0;
    if (launch == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_NO_NVRTC;
        }
        launch = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
        if (launch == 0) {
            return BI_ERR_NO_NVRTC;
        }
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_dst->address;
    int i_cols = (int) cols;
    int i_k = (int) k_in;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    unsigned warps = (unsigned) (warps_in <= 0 ? 8 : warps_in);
    unsigned threads = warps * 32;
    // The tile is a fixed number of floats whatever k is, plus the sixteen magnitudes.
    unsigned smem = (unsigned) ((8192 + 16) * 4);
    const int64_t rows_per_block = (int64_t) warps * 4;
    const int64_t chunk_rows = (int64_t) MAX_GRID * rows_per_block;
    int64_t done = 0;
    while (done < rows) {
        int64_t left = rows - done;
        int chunk = (int) (left < chunk_rows ? left : chunk_rows);
        int64_t c_at = codes_addr + done * (cols / 2);
        int64_t s_at = scales_addr + done * groups;
        int64_t y_at = y_addr + done * k_in * 4;
        void * args[] = {&c_at, &s_at, &x_addr, &y_at, &chunk, &i_cols, &i_k, &ts};
        unsigned grid = (unsigned) (((int64_t) chunk + rows_per_block - 1) / rows_per_block);
        int rc = launch(g_kernel_gemv_nv4_kt, grid, 1, 1, threads, 1, 1, smem, (void *) stream(), args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + chunk;
    }
    return 0;
}

// R rows to a lane, `variant` choosing R and `warps` the block shape: the two numbers that decide
// whether reuse or coalescing wins on this card. Same arguments as `bi_gemv_nvfp4` otherwise.
int32_t bi_gemv_nvfp4_r(int64_t dst, int64_t codes, int64_t scales, int64_t x, int64_t rows,
                        int64_t cols, int64_t ts_bits, int64_t variant, int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x = resolve(x);
    if (s_dst == 0 || s_codes == 0 || s_scales == 0 || s_x == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < rows * (cols / 2) || s_scales->bytes < rows * groups) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x->bytes < cols * 4 || s_dst->bytes < rows * 4) {
        return BI_ERR_SIZE_MISMATCH;
    }
    void * kern = 0;
    int r_rows = 0;
    if (variant == 2) {
        kern = g_kernel_gemv_nv4_r2;
        r_rows = 2;
    } else if (variant == 4) {
        kern = g_kernel_gemv_nv4_r4;
        r_rows = 4;
    } else if (variant == 8) {
        kern = g_kernel_gemv_nv4_r8;
        r_rows = 8;
    } else {
        return BI_ERR_SIZE_MISMATCH;
    }
    static bi_fn_culaunch launch = 0;
    if (launch == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_NO_NVRTC;
        }
        launch = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
        if (launch == 0) {
            return BI_ERR_NO_NVRTC;
        }
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_dst->address;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    unsigned warps = (unsigned) (warps_in <= 0 ? 8 : warps_in);
    unsigned threads = warps * 32;
    const int64_t rows_per_block = (int64_t) warps * r_rows;
    const int64_t chunk_rows = (int64_t) MAX_GRID * rows_per_block;
    int64_t done = 0;
    while (done < rows) {
        int64_t left = rows - done;
        int chunk = (int) (left < chunk_rows ? left : chunk_rows);
        int64_t c_at = codes_addr + done * (cols / 2);
        int64_t s_at = scales_addr + done * groups;
        int64_t y_at = y_addr + done * 4;
        void * args[] = {&c_at, &s_at, &x_addr, &y_at, &chunk, &i_cols, &ts};
        unsigned grid = (unsigned) (((int64_t) chunk + rows_per_block - 1) / rows_per_block);
        int rc = launch(kern, grid, 1, 1, threads, 1, 1, 0u, (void *) stream(), args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + chunk;
    }
    return 0;
}

// Fused NVFP4 GEMV: `y = dequant(codes, scales) * x * ts`, weights read once and never materialised.
//
// `codes` is `rows * cols / 2` bytes, `scales` is `rows * cols / 16` untiled scale bytes, `x` is `cols`
// floats and `y` is `rows` floats. `ts_bits` is the tensor scale's f32 bit pattern: passing the raw bits
// rather than a float keeps the ABI to integer arguments, which is the one thing the Blood side cannot
// get subtly wrong.
//
// Columns above 12288 need 48 KB of shared memory for `x`, so the kernel reads `x` through L2 for those
// and the entry point says which it wants instead of failing the launch.
int32_t bi_gemv_nvfp4(int64_t dst, int64_t codes, int64_t scales, int64_t x, int64_t rows, int64_t cols,
                      int64_t ts_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x = resolve(x);
    if (s_dst == 0 || s_codes == 0 || s_scales == 0 || s_x == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < rows * (cols / 2) || s_scales->bytes < rows * groups) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x->bytes < cols * 4 || s_dst->bytes < rows * 4) {
        return BI_ERR_SIZE_MISMATCH;
    }
    static bi_fn_culaunch launch = 0;
    if (launch == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_NO_NVRTC;
        }
        launch = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
        if (launch == 0) {
            return BI_ERR_NO_NVRTC;
        }
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_dst->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&codes_addr, &scales_addr, &x_addr, &y_addr, &i_rows, &i_cols, &ts};
    // Sixteen rows a block. Swept at the size that matters -- 16384 x 19968, 184 MB, twice the L2 --
    // where the weights cannot be cached: sixteen rows 179 us, eight rows 188, thirty-two 207. Eight
    // wins on the 74.8 MB tensor that fits in L2 (67 us against 72), which is exactly why the cached
    // number was the wrong one to tune against.
    unsigned warps = 16;
    unsigned threads = warps * 32;
    unsigned smem = (unsigned) (NV4_TILE * 4 + 16 * 4);
    // The grid is capped, and the tensor is walked in chunks of `MAX_GRID * warps` rows rather than the
    // tail past the cap being quietly never computed: the LM head is 202112 rows, six times the cap, and a
    // clamped launch left five sixths of it at zero while still returning success.
    const int64_t chunk_rows = (int64_t) (MAX_GRID * warps);
    int64_t done = 0;
    while (done < rows) {
        int64_t left = rows - done;
        int chunk = (int) (left < chunk_rows ? left : chunk_rows);
        int64_t c_addr = codes_addr + done * (cols / 2);
        int64_t s_addr = scales_addr + done * groups;
        int64_t y_at = y_addr + done * 4;
        void * chunk_args[] = {&c_addr, &s_addr, &x_addr, &y_at, &chunk, &i_cols, &ts};
        unsigned grid = ((unsigned) chunk + warps - 1) / warps;
        int rc = launch(g_kernel_gemv_nv4, grid, 1, 1, threads, 1, 1, smem, (void *) stream(), chunk_args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + chunk;
    }
    return 0;
}

// Reads a buffer at full width and reports nothing, so a caller can measure what the card streams.
// `src` must hold `bytes` (a multiple of sixteen), and `dst` is a one-float allocation the kernel only
// writes to when a value no buffer here can contain turns up.
int32_t bi_read_bench(int64_t dst, int64_t src, int64_t bytes) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_src = resolve(src);
    if (s_dst == 0 || s_src == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (bytes <= 0 || bytes % 16 != 0 || s_src->bytes < bytes || s_dst->bytes < 4) {
        return BI_ERR_SIZE_MISMATCH;
    }
    static bi_fn_culaunch launch = 0;
    if (launch == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_NO_NVRTC;
        }
        launch = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
        if (launch == 0) {
            return BI_ERR_NO_NVRTC;
        }
    }
    int64_t src_addr = s_src->address;
    int64_t dst_addr = s_dst->address;
    long long n = (long long) (bytes / 16);
    void * args[] = {&src_addr, &dst_addr, &n};
    int rc = launch(g_kernel_read, 4096, 1, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Sub-range operations
// ---------------------------------------------------------------------------
//
// The step 3 review asked for an offset+count API before a KV cache could live in VRAM, and the
// Q8-resident engine needs the same thing for a different reason: the dequantised scratch, the input
// vector and the output vector are all allocated once at their maximum size, while each matvec
// touches only part of them. The whole-buffer entry points above keep their exact-size checks; these
// check that the range asked for fits inside the allocation, which is the only safe rule when the
// buffer is deliberately larger than the operation.

// Copies `elems` floats from `src` into `dst` at element offset `dst_elem`. Used for a 2048-wide
// activation going into a buffer sized for 7680.
int32_t bi_copy_h2d_at(int64_t dst, int64_t dst_elem, const float * src, int64_t elems) {
    bi_slot * slot = resolve(dst);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    const int64_t f32 = (int64_t) sizeof(float);
    if (dst_elem < 0 || elems <= 0 || (dst_elem + elems) * f32 > slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    int rc = cudaMemcpyAsync((void *) (intptr_t) (slot->address + dst_elem * f32), src,
                             (bi_size_t) (elems * f32), BI_MEMCPY_H2D, s);
    if (rc != 0) {
        return (int32_t) rc;
    }
    return (int32_t) cudaStreamSynchronize(s);
}

// Copies `elems` floats out of `src` at element offset `src_elem` into `dst` at `dst_elem`. Scatter
// into the caller's result vector is what lets a chunked matvec fill its rows without a second copy.
int32_t bi_copy_d2h_at(float * dst, int64_t dst_elem, int64_t src, int64_t src_elem, int64_t elems) {
    bi_slot * slot = resolve(src);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    const int64_t f32 = (int64_t) sizeof(float);
    if (dst_elem < 0 || src_elem < 0 || elems <= 0 || (src_elem + elems) * f32 > slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    int rc = cudaMemcpyAsync(dst + dst_elem, (const void *) (intptr_t) (slot->address + src_elem * f32),
                             (bi_size_t) (elems * f32), BI_MEMCPY_D2H, s);
    if (rc != 0) {
        return (int32_t) rc;
    }
    return (int32_t) cudaStreamSynchronize(s);
}

// Enqueues the copy and returns without waiting.
//
// The synchronous version above is right for a one-off, but in the token loop it drains the whole
// stream before every matvec: with 154 matvecs per token that is 154 pipeline stalls, and the GPU
// spends its time waiting rather than computing. The caller only has to keep the source buffer alive
// until the copy is ordered against something that does wait, which a later `download` always is.
int32_t bi_copy_h2d_at_async(int64_t dst, int64_t dst_elem, const float * src, int64_t elems) {
    bi_slot * slot = resolve(dst);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    const int64_t f32 = (int64_t) sizeof(float);
    if (dst_elem < 0 || elems <= 0 || (dst_elem + elems) * f32 > slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    return (int32_t) cudaMemcpyAsync((void *) (intptr_t) (slot->address + dst_elem * f32), src,
                                     (bi_size_t) (elems * f32), BI_MEMCPY_H2D, s);
}

// Enqueues a download and returns without waiting, the twin of `bi_copy_h2d_at_async` above.
//
// The synchronous `bi_copy_d2h_at` drains the stream after every copy, which in the prefill head
// turned eight logit-row downloads into eight full pipeline stalls. The caller has to keep `dst`
// valid and must wait (a later `sync`, or the next synchronous copy) before reading it.
int32_t bi_copy_d2h_at_async(float * dst, int64_t dst_elem, int64_t src, int64_t src_elem, int64_t elems) {
    bi_slot * slot = resolve(src);
    if (slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    const int64_t f32 = (int64_t) sizeof(float);
    if (dst_elem < 0 || src_elem < 0 || elems <= 0 || (src_elem + elems) * f32 > slot->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    return (int32_t) cudaMemcpyAsync(dst + dst_elem, (const void *) (intptr_t) (slot->address + src_elem * f32),
                                     (bi_size_t) (elems * f32), BI_MEMCPY_D2H, s);
}

// Row-major `c = a * b` where each operand contributes a window of its allocation, so a shared
// scratch and a maximum-size vector buffer can serve shapes that are smaller than the allocation.
int32_t bi_sgemm_at(int64_t m, int64_t n, int64_t k,
                    int64_t a, int64_t a_elem, int64_t b, int64_t b_elem,
                    int64_t c, int64_t c_elem) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sa = resolve(a);
    bi_slot * sb = resolve(b);
    bi_slot * sc = resolve(c);
    if (sa == 0 || sb == 0 || sc == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    const int64_t f32 = (int64_t) sizeof(float);
    if (a_elem < 0 || b_elem < 0 || c_elem < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if ((a_elem + m * k) * f32 > sa->bytes || (b_elem + k * n) * f32 > sb->bytes ||
        (c_elem + m * n) * f32 > sc->bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_cublas_handle h = handle();
    if (h == 0) {
        return BI_ERR_NO_CUBLAS;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    if (cublasSetStream_v2(h, s) != 0) {
        return BI_ERR_CUBLAS_CALL;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Column-major c^T = b^T * a^T, so the operands swap places (see bi_sgemm above).
    int rc = cublasSgemm_v2(
        h,
        BI_OP_N, BI_OP_N,
        (int) n, (int) m, (int) k,
        &alpha,
        (const float *) (intptr_t) (sb->address + b_elem * f32), (int) n,
        (const float *) (intptr_t) (sa->address + a_elem * f32), (int) k,
        &beta,
        (float *) (intptr_t) (sc->address + c_elem * f32), (int) n);
    if (rc != 0) {
        return BI_ERR_CUBLAS_CALL;
    }
    return 0;
}

// Reports the `--gpu-architecture` the kernel was compiled for, so a caller can print it: a seed that
// ran through the JIT fallback should be visible, not guessed at.
int64_t bi_kernel_arch(char * out, int64_t cap) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return (int64_t) ready;
    }
    int64_t n = 0;
    while (g_kernel_arch[n] != 0 && n < cap - 1) {
        out[n] = g_kernel_arch[n];
        n++;
    }
    out[n] = 0;
    return n;
}

// The compute capability of device 0. Querying it is enough boilerplate that the three callers
// below share this instead of each repeating the dlopen of the driver.
static int device_cc(int * major, int * minor) {
    static const char * const drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
    void * drv = bi_dlopen_first(drv_names);
    if (drv == 0) {
        return BI_ERR_NO_NVRTC;
    }
    bi_fn_cuinit cu_init = (bi_fn_cuinit) dlsym(drv, "cuInit");
    bi_fn_cudev cu_dev = (bi_fn_cudev) dlsym(drv, "cuDeviceGet");
    bi_fn_cuattr cu_attr = (bi_fn_cuattr) dlsym(drv, "cuDeviceGetAttribute");
    if (cu_init == 0 || cu_dev == 0 || cu_attr == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int dev = 0;
    cu_init(0);
    if (cu_dev(&dev, 0) != 0 || cu_attr(major, BI_CU_ATTR_CC_MAJOR, dev) != 0 ||
        cu_attr(minor, BI_CU_ATTR_CC_MINOR, dev) != 0) {
        return BI_ERR_KERNEL_LOAD;
    }
    return 0;
}

// Largest position-group count that still fits one wave of `kv_attn_partial` on this device:
// one block per (group, KV head), so groups * BI_KV_HEADS blocks, and the driver's own occupancy
// calculation for the 512-thread kernel says how many of them fit on a multiprocessor. Deriving this
// instead of baking 170 keeps the one-wave property on a card with a different SM count or a future
// kernel with a different register/shared-memory footprint. Cached after the first successful call.
int64_t bi_kv_wave_groups(void) {
    static int64_t cached = 0;
    if (cached > 0) {
        return cached;
    }
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return (int64_t) ready;
    }
    static const char * const drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
    void * drv = bi_dlopen_first(drv_names);
    if (drv == 0) {
        return BI_ERR_NO_NVRTC;
    }
    typedef int (*bi_fn_cuocc)(int *, void *, int, size_t);
    bi_fn_cuinit cu_init = (bi_fn_cuinit) dlsym(drv, "cuInit");
    bi_fn_cudev cu_dev = (bi_fn_cudev) dlsym(drv, "cuDeviceGet");
    bi_fn_cuattr cu_attr = (bi_fn_cuattr) dlsym(drv, "cuDeviceGetAttribute");
    bi_fn_cuocc cu_occ = (bi_fn_cuocc) dlsym(drv, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    if (cu_init == 0 || cu_dev == 0 || cu_attr == 0 || cu_occ == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int dev = 0;
    int sms = 0;
    int occ = 0;
    cu_init(0);
    if (cu_dev(&dev, 0) != 0 || cu_attr(&sms, BI_CU_ATTR_MULTIPROCESSOR_COUNT, dev) != 0) {
        fprintf(stderr, "systole: kv wave unavailable (device attributes), falling back to the "
                        "cap-derived group size\n");
        return BI_ERR_KERNEL_LOAD;
    }
    if (cu_occ(&occ, g_kernel_kv_partial, 512, 0) != 0 || occ < 1) {
        fprintf(stderr, "systole: kv wave unavailable (occupancy query on %d multiprocessors), "
                        "falling back to the cap-derived group size\n", sms);
        return BI_ERR_KERNEL_LOAD;
    }
    int64_t groups = ((int64_t) sms * (int64_t) occ) / (int64_t) BI_KV_HEADS;
    if (groups < 1) {
        groups = 1;
    }
    if (groups > 4096) {
        groups = 4096;
    }
    // The two attributes that decide whether more blocks would fit: a block of 512 threads that uses
    // 33..42 registers per thread holds three blocks a multiprocessor and not four, and the shared
    // sixteen-by-sixteen score tile is what caps it below that. Printed once so a recorded run says
    // which of the two is the ceiling rather than leaving it to be inferred from `occ`.
    typedef int (*bi_fn_cufattr)(int *, int, void *);
    bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(drv, "cuFuncGetAttribute");
    int regs = -1;
    int shm = -1;
    if (cu_fattr != 0) {
        if (cu_fattr(&regs, BI_CU_FUNC_NUM_REGS, g_kernel_kv_partial) != 0) {
            regs = -1;
        }
        if (cu_fattr(&shm, BI_CU_FUNC_SHARED_BYTES, g_kernel_kv_partial) != 0) {
            shm = -1;
        }
    }
    // The same three numbers for the fused single-walk kernel, on the same line: its rate at the
    // full span (PERFORMANCE.md 8.22) is a latency question, and the answer starts with how many
    // blocks of it the card actually holds.
    int f_regs = -1;
    int f_shm = -1;
    int f_occ = -1;
    if (cu_fattr != 0 && cu_occ != 0) {
        if (cu_fattr(&f_regs, BI_CU_FUNC_NUM_REGS, g_kernel_kv_partial_f) != 0) {
            f_regs = -1;
        }
        if (cu_fattr(&f_shm, BI_CU_FUNC_SHARED_BYTES, g_kernel_kv_partial_f) != 0) {
            f_shm = -1;
        }
        if (cu_occ(&f_occ, g_kernel_kv_partial_f, 512, 0) != 0 || f_occ < 1) {
            f_occ = -1;
        }
    }
    // One line, once, so a recorded run says how `wave=170` came about: eighty-five
    // multiprocessors at two blocks each is a different card from one hundred seventy at one.
    fprintf(stderr, "systole: kv wave groups=%lld sms=%d occ=%d heads=%d regs=%d shared=%d "
                    "fused: occ=%d regs=%d shared=%d\n",
            (long long) groups, sms, occ, (int) BI_KV_HEADS, regs, shm, f_occ, f_regs, f_shm);
    cached = groups;
    return cached;
}

// The device's compute capability as "major.minor", so a caller can report what the card is.
int64_t bi_compute_cap(char * out, int64_t cap) {
    int major = 0;
    int minor = 0;
    int rc = device_cc(&major, &minor);
    if (rc != 0) {
        return (int64_t) rc;
    }
    char buf[32];
    int n = snprintf(buf, sizeof buf, "%d.%d", major, minor);
    if (n < 0 || n >= (int) sizeof buf || n >= (int) cap) {
        return (int64_t) BI_ERR_SIZE_MISMATCH;
    }
    for (int i = 0; i < n; i++) {
        out[i] = buf[i];
    }
    out[n] = 0;
    return n;
}

// 1 when the architecture the kernel was compiled for names the device it runs on, 0 when it does
// not, negative on error. This is what makes arch discovery testable: the two strings are built the
// same way `bi_kernels_init` builds its candidates, so a regression that pins the target to one
// machine (`sm_90`, or `sm_120` hardcoded while running on the Spark) turns this into a failure
// instead of a wrong cubin nobody notices until the results diverge.
int32_t bi_arch_targets_device(void) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int major = 0;
    int minor = 0;
    int rc = device_cc(&major, &minor);
    if (rc != 0) {
        return (int32_t) rc;
    }
    char exact[32];
    char virtual_[32];
    build_arch(exact, sizeof exact, "sm_", major, minor);
    build_arch(virtual_, sizeof virtual_, "compute_", major, minor);
    if (strcmp(g_kernel_arch, exact) == 0 || strcmp(g_kernel_arch, virtual_) == 0) {
        return 1;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------
// KV cache entry points.
// ------------------------------------------------------------------------------------------------

// `cuLaunchKernel`, resolved once. Every kernel entry point needs it, and each of the older ones
// resolves its own; new code shares this one.
// Every kernel this shim launches goes through here, so the count and the host time of
// submission are measurable without touching a call site. The counter is one increment a
// launch; the clock is env-gated (BI_LAUNCH_TIME=1) because a clock_gettime pair a launch
// is not free and the gates time real work.
static bi_fn_culaunch g_launch_raw = 0;
static unsigned long long g_launch_count = 0;
static unsigned long long g_launch_total = 0;
static unsigned long long g_launch_ns = 0;
static int g_launch_timed = -1;

static int bi_launch_counted(void * f, unsigned gx, unsigned gy, unsigned gz,
                             unsigned bx, unsigned by, unsigned bz,
                             unsigned smem, void * st, void ** args, void ** extra) {
    if (g_launch_timed < 0) {
        const char * e = getenv("BI_LAUNCH_TIME");
        g_launch_timed = (e != 0 && e[0] == '1') ? 1 : 0;
    }
    struct timespec ts0;
    struct timespec ts1;
    if (g_launch_timed) {
        clock_gettime(CLOCK_MONOTONIC, &ts0);
    }
    int rc = g_launch_raw(f, gx, gy, gz, bx, by, bz, smem, st, args, extra);
    if (g_launch_timed) {
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        g_launch_ns += (unsigned long long) (ts1.tv_sec - ts0.tv_sec) * 1000000000ull
                     + (unsigned long long) (ts1.tv_nsec - ts0.tv_nsec);
    }
    g_launch_count++;
    g_launch_total++;
    return rc;
}

/// Count of kernel launches since the last read; the counter resets on read.
int64_t bi_launch_count(void) {
    int64_t c = (int64_t) g_launch_count;
    g_launch_count = 0;
    return c;
}

/// Total kernel launches since process start; unlike `bi_launch_count` this never resets, so a
/// host can print the process total at exit (BLOOD_LAUNCH_COUNT) beside the per-chunk reads.
int64_t bi_launch_count_total(void) {
    return (int64_t) g_launch_total;
}

/// Host nanoseconds spent inside cuLaunchKernel since the last read (zero unless
/// BI_LAUNCH_TIME=1); the counter resets on read.
int64_t bi_launch_ns(void) {
    int64_t n = (int64_t) g_launch_ns;
    g_launch_ns = 0;
    return n;
}

static bi_fn_culaunch bi_launch(void) {
    if (g_launch_raw != 0) {
        return bi_launch_counted;
    }
    void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
    if (drv == 0) {
        return 0;
    }
    bi_fn_culaunch raw = (bi_fn_culaunch) dlsym(drv, "cuLaunchKernel");
    if (raw == 0) {
        return 0;
    }
    g_launch_raw = raw;
    return bi_launch_counted;
}

// Stores one position: `kv` holds two keys of 128 values then two values, `pos` is the absolute
// position and the slot is `pos % cap`, so a windowed layer's ring wraps without the caller caring.
int32_t bi_kv_put(int64_t cells, int64_t scales, int64_t kv, int64_t pos, int64_t cap, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_kv = resolve(kv);
    if (s_cells == 0 || s_scales == 0 || s_kv == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (pos < 0 || cap <= 0 || s_kv->bytes < 512 * 4) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) || s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t cells_addr = s_cells->address;
    int64_t scales_addr = s_scales->address;
    int64_t kv_addr = s_kv->address;
    void * args[] = {&cells_addr, &scales_addr, &kv_addr, &pos, &cap, &fp4};
    int rc = launch(g_kernel_kv_put, 1, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}


// The four lanes' KV writes as one launch (8.52): `kv_put`'s body a block a lane. The
// checks are the four calls' own, unchanged, so a refusal names the same condition it
// always did.
int32_t bi_kv_put_l4(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                     int64_t scales0, int64_t scales1, int64_t scales2, int64_t scales3,
                     int64_t kv0, int64_t kv1, int64_t kv2, int64_t kv3,
                     int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t cap, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t scales[4] = {scales0, scales1, scales2, scales3};
    int64_t kvs[4] = {kv0, kv1, kv2, kv3};
    int64_t ps[4] = {p0, p1, p2, p3};
    if (cap <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 4; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_scales = resolve(scales[b]);
        bi_slot * s_kv = resolve(kvs[b]);
        if (s_cells == 0 || s_scales == 0 || s_kv == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (ps[b] < 0) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_kv->bytes < (bi_size_t) (512 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) ||
            (bi_size_t) s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[4];
    int64_t s_addr[4];
    int64_t k_addr[4];
    for (int b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        s_addr[b] = resolve(scales[b])->address;
        k_addr[b] = resolve(kvs[b])->address;
    }
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &s_addr[0], &s_addr[1], &s_addr[2], &s_addr[3],
                      &k_addr[0], &k_addr[1], &k_addr[2], &k_addr[3],
                      &ps[0], &ps[1], &ps[2], &ps[3], &cap, &fp4};
    int rc = launch(g_kernel_kv_put_l4, 4, 1, 1, 128, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// One attention launch over `nbatch` consecutive positions of a lane's layer: `qs[b]` is position
// `npos + b - 1`'s 32 heads of 128, `outs[b]` the same shape back, and `part` is the scratch the
// group partials go through, `nbatch * 32 * groups * 130` floats -- one partial block a position,
// so the fold of a position's groups is the fold it always was.
//
// The grid is (position, group, KV head): the batch is the fastest dimension because blocks are
// dispatched in that order, so the blocks answering eight consecutive positions of one group land
// on the card together and read that group's cells once between them instead of once each.
static int32_t bi_kv_attn_launch(const int64_t * qs, const int64_t * outs, int64_t nbatch,
                                 int64_t cells, int64_t scales, int64_t part, int64_t npos,
                                 int64_t cap, int64_t groups, int64_t windowed,
                                 int64_t fp4, void * kpartial) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_part = resolve(part);
    if (s_cells == 0 || s_scales == 0 || s_part == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    // A windowed layer reads only the newest `cap` positions, so `npos` may run past `cap`; a global
    // one is addressed linearly, so `npos > cap` would read past its cells into uninitialised memory
    // and return plausible numbers. Refuse it here rather than trust the caller.
    if (npos < 0 || cap <= 0 || groups <= 0 || groups > 4096) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (nbatch < 1 || nbatch > BI_KV_BATCH) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (windowed == 0 && npos + nbatch - 1 > cap) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int64_t b = 0; b < nbatch; b++) {
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (s_q->bytes < 32 * 128 * 4 || s_out->bytes < 32 * 128 * 4) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    if (s_part->bytes < (bi_size_t) (nbatch * 32 * groups * 130 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) || s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t cells_addr = s_cells->address;
    int64_t scales_addr = s_scales->address;
    int64_t part_addr = s_part->address;
    // A kernel takes all eight pointers whatever the batch, so the unused ones repeat position 0's:
    // the launch signature is the same one, and the kernel never reads a position past `nbatch`.
    int64_t q_addr[BI_KV_BATCH];
    int64_t out_addr[BI_KV_BATCH];
    for (int64_t b = 0; b < BI_KV_BATCH; b++) {
        int64_t use = (b < nbatch) ? b : 0;
        q_addr[b] = resolve(qs[use])->address;
        out_addr[b] = resolve(outs[use])->address;
    }
    void * pargs[] = {&cells_addr, &scales_addr,
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &q_addr[4], &q_addr[5], &q_addr[6], &q_addr[7],
                      &part_addr, &npos, &cap, &groups, &windowed, &nbatch, &fp4};
    int rc = launch(kpartial, (unsigned) nbatch, (unsigned) groups, BI_KV_HEADS, 512,
                    1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * cargs[] = {&part_addr,
                      &out_addr[0], &out_addr[1], &out_addr[2], &out_addr[3],
                      &out_addr[4], &out_addr[5], &out_addr[6], &out_addr[7],
                      &groups, &nbatch};
    rc = launch(g_kernel_kv_combine, (unsigned) (32 * nbatch), 1, 1, 128, 1, 1, 0,
                (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// Attention over `npos` positions of a lane's layer, one position.
int32_t bi_kv_attn(int64_t cells, int64_t scales, int64_t q, int64_t part, int64_t out,
                   int64_t npos, int64_t cap, int64_t groups, int64_t windowed, int64_t fp4) {
    int64_t qs[BI_KV_BATCH];
    int64_t outs[BI_KV_BATCH];
    for (int b = 0; b < (int) BI_KV_BATCH; b++) {
        qs[b] = q;
        outs[b] = out;
    }
    return bi_kv_attn_launch(qs, outs, 1, cells, scales, part, npos, cap, groups, windowed, fp4,
                               g_kernel_kv_partial);
}

// The same, over eight consecutive positions of one prefill batch: `npos` is the first position's
// count, so position `b` attends `npos + b` and its partial lands in block `b`.
int32_t bi_kv_attn_batch(int64_t cells, int64_t scales,
                         int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                         int64_t q4, int64_t q5, int64_t q6, int64_t q7, int64_t part,
                         int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                         int64_t o4, int64_t o5, int64_t o6, int64_t o7,
                         int64_t npos, int64_t nbatch, int64_t cap, int64_t groups,
                         int64_t windowed, int64_t fp4) {
    int64_t qs[BI_KV_BATCH] = {q0, q1, q2, q3, q4, q5, q6, q7};
    int64_t outs[BI_KV_BATCH] = {o0, o1, o2, o3, o4, o5, o6, o7};
    return bi_kv_attn_launch(qs, outs, nbatch, cells, scales, part, npos, cap, groups, windowed, fp4,
                             g_kernel_kv_partial);
}


static int32_t res_size(int64_t handle, bi_slot ** slot, int64_t need);

// vibe/spec-i16: the batched int16 ring attend (BLOOD_KV_I16 on path), one launch over `nbatch`
// positions against an fmt-2 cell store (1024 + 16 B a position). `qstride > 0` is the strided mode
// the chunk-64 path uses: block b reads its query at qall + (qrow0 + b) * qstride floats and writes
// its answer at oall + (orow0 + b) * ostride; otherwise the q0..q7 / o0..o7 pointer arrays serve
// exactly as bi_kv_attn_batch's do. The optional snapshot (snap_cells != 0) is the wrapped-ring
// resolution the 8.72 m kernels do: snap row sk holds the pre-batch content of the slot that batch
// position snap_pos0 + sk overwrote (1024 B + 16 B a row). The checks are bi_kv_attn_launch's with
// the fmt-2 sizes; off this entry the shipped kernels are untouched.
int32_t bi_kv_attn_batch_i16(int64_t cells, int64_t scales,
                             int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                             int64_t q4, int64_t q5, int64_t q6, int64_t q7,
                             int64_t qall, int64_t qrow0, int64_t qstride,
                             int64_t part,
                             int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                             int64_t o4, int64_t o5, int64_t o6, int64_t o7,
                             int64_t oall, int64_t orow0, int64_t ostride,
                             int64_t npos, int64_t nbatch, int64_t cap, int64_t groups,
                             int64_t windowed,
                             int64_t snap_cells, int64_t snap_scales,
                             int64_t snap_pos0, int64_t snap_n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_part = resolve(part);
    if (s_cells == 0 || s_scales == 0 || s_part == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (npos < 0 || cap <= 0 || groups <= 0 || groups > 4096) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (nbatch < 1 || nbatch > BI_KV_BATCH) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (windowed != 0 && windowed != 1) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (windowed == 0 && npos + nbatch - 1 > cap) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t qs[BI_KV_BATCH] = {q0, q1, q2, q3, q4, q5, q6, q7};
    int64_t outs[BI_KV_BATCH] = {o0, o1, o2, o3, o4, o5, o6, o7};
    for (int64_t b = 0; b < nbatch; b++) {
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (s_q->bytes < 32 * 128 * 4 || s_out->bytes < 32 * 128 * 4) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    if (qstride > 0 || ostride > 0) {
        bi_slot * s_qall = resolve(qall);
        bi_slot * s_oall = resolve(oall);
        if (s_qall == 0 || s_oall == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (qstride < 32 * 128 || ostride < 32 * 128 || qrow0 < 0 || orow0 < 0) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_qall->bytes < (bi_size_t) ((qrow0 + nbatch) * qstride * 4) ||
            (bi_size_t) s_oall->bytes < (bi_size_t) ((orow0 + nbatch) * ostride * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    } else if (qstride < 0 || ostride < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_part->bytes < (bi_size_t) (nbatch * 32 * groups * 130 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_cells->bytes < (bi_size_t) (cap * 1024) || s_scales->bytes < (bi_size_t) (cap * 16)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t snap_c_addr = 0;
    int64_t snap_s_addr = 0;
    if (snap_cells != 0 || snap_scales != 0) {
        bi_slot * s_sc = resolve(snap_cells);
        bi_slot * s_ss = resolve(snap_scales);
        if (s_sc == 0 || s_ss == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (snap_pos0 < 0 || snap_n < 1 || snap_n > bi_rows_max()) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_sc->bytes < (bi_size_t) (snap_n * 1024) ||
            (bi_size_t) s_ss->bytes < (bi_size_t) (snap_n * 16)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        snap_c_addr = s_sc->address;
        snap_s_addr = s_ss->address;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t cells_addr = s_cells->address;
    int64_t scales_addr = s_scales->address;
    int64_t part_addr = s_part->address;
    int64_t q_addr[BI_KV_BATCH];
    int64_t out_addr[BI_KV_BATCH];
    for (int b = 0; b < BI_KV_BATCH; b++) {
        int64_t use = (b < nbatch) ? b : 0;
        q_addr[b] = resolve(qs[use])->address;
        out_addr[b] = resolve(outs[use])->address;
    }
    int64_t qall_addr = (qstride > 0) ? resolve(qall)->address : 0;
    int64_t oall_addr = (ostride > 0) ? resolve(oall)->address : 0;
    void * pargs[] = {&cells_addr, &scales_addr,
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &q_addr[4], &q_addr[5], &q_addr[6], &q_addr[7],
                      &qall_addr, &qrow0, &qstride,
                      &part_addr, &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr, &snap_pos0, &snap_n};
    int rc = launch(g_kernel_kv_partial_i16, (unsigned) nbatch, (unsigned) groups, BI_KV_HEADS,
                    512, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * cargs[] = {&part_addr,
                      &out_addr[0], &out_addr[1], &out_addr[2], &out_addr[3],
                      &out_addr[4], &out_addr[5], &out_addr[6], &out_addr[7],
                      &oall_addr, &orow0, &ostride, &groups, &nbatch};
    rc = launch(g_kernel_kv_combine_i16, (unsigned) (32 * nbatch), 1, 1, 128, 1, 1, 0,
                (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// vibe/spec-i16: the pre-batch snapshot of a wrapped int16 ring -- `rows` slots of 1024 B cells
// plus 16 B scales a row, the slot batch position pos0 + k owns, copied into snapshot row k. The
// checks are bi_kv_snap_b64's with the fmt-2 sizes.
int32_t bi_kv_snap_i16(int64_t cells, int64_t scales, int64_t snap_cells, int64_t snap_scales,
                       int64_t pos0, int64_t cap, int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (cap <= 0 || pos0 < 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sc = 0;
    bi_slot * ss = 0;
    bi_slot * san = 0;
    bi_slot * sas = 0;
    int32_t rc = res_size(cells, &sc, cap * 1024);
    if (rc != 0) return rc;
    rc = res_size(scales, &ss, cap * 16);
    if (rc != 0) return rc;
    rc = res_size(snap_cells, &san, rows * 1024);
    if (rc != 0) return rc;
    rc = res_size(snap_scales, &sas, rows * 16);
    if (rc != 0) return rc;
    int64_t c_addr = sc->address, s_addr = ss->address;
    int64_t san_addr = san->address, sas_addr = sas->address;
    int64_t i_pos = pos0, i_cap = cap, i_rows = rows;
    void * args[] = {&c_addr, &s_addr, &san_addr, &sas_addr, &i_pos, &i_cap, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_kv_snap_i16, (unsigned) rows, 1, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// vibe/spec-i16-fix: snapshot/restore transfer between a ring and a (per-layer) region of a
// larger verify-snapshot buffer. dir 0 copies the ring slots (pos0+k)%cap into snapshot rows
// k (k in 0..rows-1); dir 1 writes snapshot rows from..rows-1 back into those ring slots.
// `offc`/`offs` are byte offsets into the snap buffers, added to the resolved base addresses,
// so one allocation holds a region per layer and the snapshot survives a forward's layer loop.
// `cbytes` is the ring's cell row size (512 int8, 1024 int16). The checks are bi_kv_snap_i16's
// with the region offsets and the format-aware row size.
int32_t bi_kv_snap_xfer(int64_t cells, int64_t scales, int64_t snap_cells, int64_t snap_scales,
                        int64_t pos0, int64_t cap, int64_t from, int64_t rows,
                        int64_t offc, int64_t offs, int64_t dir, int64_t cbytes) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (cap <= 0 || pos0 < 0 || rows <= 0 || rows > bi_rows_max() || from < 0 || from > rows ||
        dir < 0 || dir > 1 || offc < 0 || offs < 0 || (cbytes != 512 && cbytes != 1024)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sc = 0;
    bi_slot * ss = 0;
    bi_slot * san = 0;
    bi_slot * sas = 0;
    int32_t rc = res_size(cells, &sc, cap * cbytes);
    if (rc != 0) return rc;
    rc = res_size(scales, &ss, cap * 16);
    if (rc != 0) return rc;
    rc = res_size(snap_cells, &san, offc + rows * cbytes);
    if (rc != 0) return rc;
    rc = res_size(snap_scales, &sas, offs + rows * 16);
    if (rc != 0) return rc;
    int64_t c_addr = sc->address, s_addr = ss->address;
    int64_t san_addr = san->address + offc, sas_addr = sas->address + offs;
    int64_t i_pos = pos0, i_cap = cap, i_from = from, i_rows = rows, i_dir = dir, i_cb = cbytes;
    void * args[] = {&c_addr, &s_addr, &san_addr, &sas_addr, &i_pos, &i_cap, &i_from, &i_rows,
                     &i_dir, &i_cb};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_kv_snap_xfer, (unsigned) rows, 1, 1, (unsigned) (cbytes / 4), 1, 1, 0,
                (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

#define BI_KV_M_SMEM 69760

// The eight positions through the tensor-core kernel: one block a position group, sixteen warps
// one a 16-row tile of the (batch position x query head) product, the dots on mma.sync s8 tiles.
// The grid is (1, groups, 1) because the batch lives in the block's M dimension; the partial
// layout and the fold are the split kernel's, so `kv_attn_combine` is unchanged.
static int32_t bi_kv_attn_launch_m(const int64_t * qs, const int64_t * outs, int64_t nbatch,
                                   int64_t cells, int64_t scales, int64_t part, int64_t npos,
                                   int64_t cap, int64_t groups, int64_t windowed,
                                   int64_t snap_cells, int64_t snap_scales, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_part = resolve(part);
    if (s_cells == 0 || s_scales == 0 || s_part == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (npos < 0 || cap <= 0 || groups <= 0 || groups > 4096) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (nbatch < 1 || nbatch > BI_KV_BATCH) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (windowed == 0 && npos + nbatch - 1 > cap) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int64_t b = 0; b < nbatch; b++) {
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (s_q->bytes < 32 * 128 * 4 || s_out->bytes < 32 * 128 * 4) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    if (s_part->bytes < (bi_size_t) (nbatch * 32 * groups * 130 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) || s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    if (windowed != 0 && windowed != 1) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t cells_addr = s_cells->address;
    int64_t scales_addr = s_scales->address;
    int64_t part_addr = s_part->address;
    // 8.72: the optional pre-batch snapshot (8 cells x 512 B + 8 scales x 16 B).  Zero means
    // "no snapshot" and the kernel takes the shipped path.
    int64_t snap_c_addr = 0;
    int64_t snap_s_addr = 0;
    if (snap_cells != 0 || snap_scales != 0) {
        bi_slot * s_sc = resolve(snap_cells);
        bi_slot * s_ss = resolve(snap_scales);
        if (s_sc == 0 || s_ss == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) s_sc->bytes < (bi_size_t) (BI_KV_BATCH * 512) ||
            (bi_size_t) s_ss->bytes < (bi_size_t) (BI_KV_BATCH * 4 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        snap_c_addr = s_sc->address;
        snap_s_addr = s_ss->address;
    }
    int64_t q_addr[BI_KV_BATCH];
    int64_t out_addr[BI_KV_BATCH];
    for (int64_t b = 0; b < BI_KV_BATCH; b++) {
        int64_t use = (b < nbatch) ? b : 0;
        q_addr[b] = resolve(qs[use])->address;
        out_addr[b] = resolve(outs[use])->address;
    }
    // the m kernel's shared tile is dynamic (the fp16 Q tile alone is 64 KB), so the driver
    // has to be told once that the function may use more than the static default.
    static int smem_ready = 0;
    if (smem_ready == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_kv_partial_m, 8, BI_KV_M_SMEM, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready = 1;
    }
    void * pargs[] = {&cells_addr, &scales_addr,
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &q_addr[4], &q_addr[5], &q_addr[6], &q_addr[7],
                      &part_addr, &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr, &fp4};
    int rc = launch(g_kernel_kv_partial_m, 2, (unsigned) groups, 1, 256, 1, 1, BI_KV_M_SMEM,
                    (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * cargs[] = {&part_addr,
                      &out_addr[0], &out_addr[1], &out_addr[2], &out_addr[3],
                      &out_addr[4], &out_addr[5], &out_addr[6], &out_addr[7],
                      &groups, &nbatch};
    rc = launch(g_kernel_kv_combine, (unsigned) (32 * nbatch), 1, 1, 128, 1, 1, 0,
                (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// 8.76: the multi-stage cp.async twin of `bi_kv_attn_launch_m`: same arguments, same grid
// (2, groups, 1) 256-thread block, same partial layout and combine; the difference is the
// kernel (a DEPTH-stage cp.async tile ring) and its dynamic shared size
// 65,536 Q + DEPTH * 4,224 (DEPTH = 2, 4 or 8 fits sm_120's 100 KB cap; phase 1 = the
// shipped single-stage kernel, shipped as depth 1).
static int32_t bi_kv_attn_launch_mp(const int64_t * qs, const int64_t * outs, int64_t nbatch,
                                    int64_t cells, int64_t scales, int64_t part, int64_t npos,
                                    int64_t cap, int64_t groups, int64_t windowed,
                                    int64_t snap_cells, int64_t snap_scales, int64_t depth) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_part = resolve(part);
    if (s_cells == 0 || s_scales == 0 || s_part == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (npos < 0 || cap <= 0 || groups <= 0 || groups > 4096) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (nbatch < 1 || nbatch > BI_KV_BATCH) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (windowed == 0 && npos + nbatch - 1 > cap) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int64_t b = 0; b < nbatch; b++) {
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (s_q->bytes < 32 * 128 * 4 || s_out->bytes < 32 * 128 * 4) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    if (s_part->bytes < (bi_size_t) (nbatch * 32 * groups * 130 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_cells->bytes < (bi_size_t) (cap * 512) || s_scales->bytes < (bi_size_t) (cap * 16)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    if (windowed != 0 && windowed != 1) {
        return BI_ERR_SIZE_MISMATCH;
    }
    void * kern = 0;
    size_t smem = 0;
    if (depth == 2) {
        kern = g_kernel_kv_partial_mp2;
        smem = 65536 + 2 * 4224;
    } else if (depth == 4) {
        kern = g_kernel_kv_partial_mp4;
        smem = 65536 + 4 * 4224;
    } else if (depth == 8) {
        kern = g_kernel_kv_partial_mp8;
        smem = 65536 + 8 * 4224;
    } else {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (kern == 0) {
        return BI_ERR_KERNEL_LOAD;
    }
    int64_t cells_addr = s_cells->address;
    int64_t scales_addr = s_scales->address;
    int64_t part_addr = s_part->address;
    int64_t snap_c_addr = 0;
    int64_t snap_s_addr = 0;
    if (snap_cells != 0 || snap_scales != 0) {
        bi_slot * s_sc = resolve(snap_cells);
        bi_slot * s_ss = resolve(snap_scales);
        if (s_sc == 0 || s_ss == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) s_sc->bytes < (bi_size_t) (BI_KV_BATCH * 512) ||
            (bi_size_t) s_ss->bytes < (bi_size_t) (BI_KV_BATCH * 4 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        snap_c_addr = s_sc->address;
        snap_s_addr = s_ss->address;
    }
    int64_t q_addr[BI_KV_BATCH];
    int64_t out_addr[BI_KV_BATCH];
    for (int64_t b = 0; b < BI_KV_BATCH; b++) {
        int64_t use = (b < nbatch) ? b : 0;
        q_addr[b] = resolve(qs[use])->address;
        out_addr[b] = resolve(outs[use])->address;
    }
    // the driver has to be told once per kernel that it may use more than the 48 KB default.
    typedef int (*bi_fn_cufattr)(void *, int, int, void *);
    static int smem_ready2 = 0, smem_ready4 = 0, smem_ready8 = 0;
    int * flagp = (depth == 2) ? &smem_ready2 : ((depth == 4) ? &smem_ready4 : &smem_ready8);
    if (*flagp == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(kern, 8, (int) smem, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        *flagp = 1;
    }
    void * pargs[] = {&cells_addr, &scales_addr,
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &q_addr[4], &q_addr[5], &q_addr[6], &q_addr[7],
                      &part_addr, &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr};
    int rc = launch(kern, 2, (unsigned) groups, 1, 256, 1, 1, smem,
                    (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * cargs[] = {&part_addr,
                      &out_addr[0], &out_addr[1], &out_addr[2], &out_addr[3],
                      &out_addr[4], &out_addr[5], &out_addr[6], &out_addr[7],
                      &groups, &nbatch};
    rc = launch(g_kernel_kv_combine, (unsigned) (32 * nbatch), 1, 1, 128, 1, 1, 0,
                (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// 8.76: the pipeline gate entry.  Same arguments as `bi_kv_attn_batch_m_wrap` plus a depth
// (2, 4 or 8; the shipped single-stage kernel is depth 1 and stays the default path).
int32_t bi_kv_attn_batch_mp(int64_t depth, int64_t cells, int64_t scales,
                            int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                            int64_t q4, int64_t q5, int64_t q6, int64_t q7, int64_t part,
                            int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                            int64_t o4, int64_t o5, int64_t o6, int64_t o7,
                            int64_t npos, int64_t nbatch, int64_t cap, int64_t groups,
                            int64_t windowed, int64_t snap_cells, int64_t snap_scales) {
    int64_t qs[BI_KV_BATCH] = {q0, q1, q2, q3, q4, q5, q6, q7};
    int64_t outs[BI_KV_BATCH] = {o0, o1, o2, o3, o4, o5, o6, o7};
    return bi_kv_attn_launch_mp(qs, outs, nbatch, cells, scales, part, npos, cap, groups, windowed,
                               snap_cells, snap_scales, depth);
}

// The same arguments as `bi_kv_attn_batch_f`; the batch rides in the block's M dimension.
// P1b 32-cell prefill attention launcher (H32): the partial kernel writes
// part[npos][32][groups][130], then the contiguous-output combine kernel folds it.
int32_t bi_kv_attn_batch_h32(int64_t cells, int64_t scales, int64_t q, int64_t out,
                             int64_t part, int64_t npos, int64_t nbatch, int64_t cap,
                             int64_t groups, int64_t windowed, int64_t snap_cells,
                             int64_t snap_scales, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_q = resolve(q);
    bi_slot * s_out = resolve(out);
    bi_slot * s_part = resolve(part);
    if (s_cells == 0 || s_scales == 0 || s_q == 0 || s_out == 0 || s_part == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (npos < 0 || cap <= 0 || groups <= 0 || groups > 4096) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (nbatch < 1 || nbatch > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (windowed == 0 && npos + nbatch - 1 > cap) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_q->bytes < (bi_size_t) (nbatch * 32 * 128 * 4) ||
        s_out->bytes < (bi_size_t) (nbatch * 32 * 128 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_part->bytes < (bi_size_t) (nbatch * 32 * groups * 130 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) || s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    if (windowed != 0 && windowed != 1) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t cells_addr = s_cells->address;
    int64_t scales_addr = s_scales->address;
    int64_t q_addr = s_q->address;
    int64_t out_addr = s_out->address;
    int64_t part_addr = s_part->address;
    int64_t snap_c_addr = 0;
    int64_t snap_s_addr = 0;
    if (snap_cells != 0 || snap_scales != 0) {
        bi_slot * s_sc = resolve(snap_cells);
        bi_slot * s_ss = resolve(snap_scales);
        if (s_sc == 0 || s_ss == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) s_sc->bytes < (bi_size_t) (nbatch * 512) ||
            (bi_size_t) s_ss->bytes < (bi_size_t) (nbatch * 16)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        snap_c_addr = s_sc->address;
        snap_s_addr = s_ss->address;
    }
    /* BLOOD_ATTN_R16 (default off): widen the H32 query tile from R=4 to R=16 positions a
       block.  When set, the launch below runs kv_attn_partial_h32_r16 -- the same kernel body
       with a per-warp loop over the tile's 16 positions, same registers/smem/occupancy -- on
       grid.x = 2 * ceil(nbatch/16).  When unset (the default) the shipped R=4 kernel, its
       2 * ceil(nbatch/4) grid and its launch are byte-identical to before. */
    static int attn_r16 = -1;
    if (attn_r16 < 0) {
        const char * e = getenv("BLOOD_ATTN_R16");
        attn_r16 = (e != 0 && *e != 0 && *e != '0') ? 1 : 0;
    }
    void * h32_fn = attn_r16 ? g_kernel_kv_partial_h32_r16 : g_kernel_kv_partial_h32;
    /* BLOOD_ATTN_H32_F32 (default off): select kv_attn_partial_h32_f32 -- the same kernel
       body with split-f16 Q/P fragments (h32_split2, the BI_KV_M_SRC scheme) instead of
       single-f16 ones -- for the launch below.  The grid, the smem size and every launch
       argument are unchanged (the f32 kernel is the shipped R=4 geometry), so with the flag
       off h32_fn is exactly the selection above and the output is byte-identical to main.
       bi_kv_set_h32_f32 overrides the env-derived value at runtime (gate use). */
    if (g_attn_h32_f32 < 0) {
        const char * e = getenv("BLOOD_ATTN_H32_F32");
        g_attn_h32_f32 = (e != 0 && (strcmp(e, "on") == 0 || strcmp(e, "1") == 0 ||
                                     strcmp(e, "true") == 0 || strcmp(e, "yes") == 0)) ? 1 : 0;
    }
    /* BLOOD_ATTN_PREFILL_F32 (default off, WORKPLAN-R2 item B3): the f32 kernel on ALL
       prefill layers -- bi_kv_attn_batch_h32 is the prefill chunk-attention launcher (its
       only caller is the chunk path's kv_attend_dev64), so one flag reaches every layer's
       chunk attention, windowed and global alike.  It is the same all-layers selection
       BLOOD_ATTN_H32_F32 makes; with PREFILL_F32 unset g_attn_prefill_f32 is 0 and both
       tests below reduce to the flag-off selection -- the launch and its output stay
       byte-identical to main.  bi_kv_set_prefill_f32 overrides the env-derived value at
       runtime (gate use). */
    if (g_attn_prefill_f32 < 0) {
        const char * e = getenv("BLOOD_ATTN_PREFILL_F32");
        g_attn_prefill_f32 = (e != 0 && (strcmp(e, "on") == 0 || strcmp(e, "1") == 0 ||
                                         strcmp(e, "true") == 0 || strcmp(e, "yes") == 0)) ? 1 : 0;
    }
    if (g_attn_h32_f32 > 0 || g_attn_prefill_f32 > 0) {
        h32_fn = g_kernel_kv_partial_h32_f32;
    }
    /* BLOOD_ATTN_H32_F32_WIN (default off): the per-layer hybrid (workplan 2.2) -- the f32
       kernel only on windowed layers.  Each layer's prefill attention is its own
       bi_kv_attn_batch_h32 call and `windowed` is that layer's is_window flag (the caller
       passes l.windowed from kv_layer_at), so the host picks the kernel per layer right
       here: a windowed launch gets kv_attn_partial_h32_f32, a global launch keeps the
       shipped kernel.  BLOOD_ATTN_H32_F32 and BLOOD_ATTN_PREFILL_F32 (both all layers)
       take precedence when either is set, and with all three flags off h32_fn is exactly
       the selection above -- the launch and its output are byte-identical to main.
       bi_kv_set_h32_f32_win overrides the env-derived value at runtime (gate use). */
    if (g_attn_h32_f32_win < 0) {
        const char * e = getenv("BLOOD_ATTN_H32_F32_WIN");
        g_attn_h32_f32_win = (e != 0 && (strcmp(e, "on") == 0 || strcmp(e, "1") == 0 ||
                                        strcmp(e, "true") == 0 || strcmp(e, "yes") == 0)) ? 1 : 0;
    }
    if (g_attn_h32_f32 <= 0 && g_attn_prefill_f32 <= 0 && g_attn_h32_f32_win > 0 && windowed != 0) {
        h32_fn = g_kernel_kv_partial_h32_f32;
    }
    static int smem_ready_h32 = 0;
    if (smem_ready_h32 == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_kv_partial_h32, 8, 26368, 0) != 0
            || cu_fattr(g_kernel_kv_partial_h32_r16, 8, 26368, 0) != 0
            || cu_fattr(g_kernel_kv_partial_h32_f32, 8, 26368, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_h32 = 1;
    }
    void * pargs[] = {&cells_addr, &scales_addr, &q_addr, &part_addr,
                      &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr, &fp4};
    /* wide batches: grid.x = 2 kv heads x ntiles query tiles of R positions -- R = 4 shipped
       (32 tiles at nbatch = 64, the shipped geometry), R = 16 under BLOOD_ATTN_R16; the kernel
       decodes tile/kvh with a runtime divide in both cases */
    int64_t h32_ntiles = attn_r16 ? ((nbatch + 15) / 16) : ((nbatch + 3) / 4);
    int rc = launch(h32_fn, (unsigned) (2 * h32_ntiles), (unsigned) groups, 1,
                    128, 1, 1, 26368, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * cargs[] = {&part_addr, &out_addr, &groups, &nbatch};
    rc = launch(g_kernel_kv_combine_p64, (unsigned) (32 * nbatch), 1, 1, 128, 1, 1, 0,
                (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// BLOOD_ATTN_H32_F32 (default off): runtime override of the H32 kernel selection the
// env var sets at the first launch, so a gate can run the flag-off and flag-on arms in
// one process.  v != 0 selects kv_attn_partial_h32_f32, v == 0 the shipped
// kv_attn_partial_h32 (or the R16 kernel when BLOOD_ATTN_R16 is on).
int32_t bi_kv_set_h32_f32(int64_t v) {
    g_attn_h32_f32 = (v != 0) ? 1 : 0;
    return 0;
}

// BLOOD_ATTN_H32_F32_WIN (default off): runtime override of the per-layer (windowed-only)
// f32 kernel selection the env var sets at the first launch, so a gate can run the
// flag-off and flag-on arms in one process.  v != 0 makes windowed bi_kv_attn_batch_h32
// launches use kv_attn_partial_h32_f32; global launches keep the shipped kernel either way
// (and BLOOD_ATTN_H32_F32 still selects the f32 kernel on every layer when set).
int32_t bi_kv_set_h32_f32_win(int64_t v) {
    g_attn_h32_f32_win = (v != 0) ? 1 : 0;
    return 0;
}

// BLOOD_ATTN_PREFILL_F32 (default off, WORKPLAN-R2 item B3): runtime override of the
// all-layers f32 kernel selection the env var sets at the first launch, so a gate can run
// the flag-off and flag-on arms in one process.  v != 0 makes every bi_kv_attn_batch_h32
// launch (windowed and global layers alike) use kv_attn_partial_h32_f32, v == 0 leaves the
// env-derived selection as it was (the shipped kv_attn_partial_h32, the R16 kernel under
// BLOOD_ATTN_R16, or the f32 kernel on windowed layers under BLOOD_ATTN_H32_F32_WIN).
int32_t bi_kv_set_prefill_f32(int64_t v) {
    g_attn_prefill_f32 = (v != 0) ? 1 : 0;
    return 0;
}

int32_t bi_kv_attn_batch_m(int64_t cells, int64_t scales,
                           int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                           int64_t q4, int64_t q5, int64_t q6, int64_t q7, int64_t part,
                           int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                           int64_t o4, int64_t o5, int64_t o6, int64_t o7,
                           int64_t npos, int64_t nbatch, int64_t cap, int64_t groups,
                           int64_t windowed, int64_t fp4) {
    int64_t qs[BI_KV_BATCH] = {q0, q1, q2, q3, q4, q5, q6, q7};
    int64_t outs[BI_KV_BATCH] = {o0, o1, o2, o3, o4, o5, o6, o7};
    return bi_kv_attn_launch_m(qs, outs, nbatch, cells, scales, part, npos, cap, groups, windowed,
                               0, 0, fp4);
}

// 8.72: the wrapped-ring eight-position attention.  Same as `bi_kv_attn_batch_m`, with the
// pre-batch snapshot the wrapped ring needs: the caller ran `bi_kv_snap_b8` before the batch's
// `kv_put_b8`, so `snap_cells`/`snap_scales` hold the batch's eight slots as they were before the
// writes, indexed by the batch offset k (0..nbatch-1).  The kernel resolves a window position whose
// slot a *later* batch write overwrote to that snapshot row.
int32_t bi_kv_attn_batch_m_wrap(int64_t cells, int64_t scales,
                                int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                                int64_t q4, int64_t q5, int64_t q6, int64_t q7, int64_t part,
                                int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                                int64_t o4, int64_t o5, int64_t o6, int64_t o7,
                                int64_t npos, int64_t nbatch, int64_t cap, int64_t groups,
                                int64_t windowed, int64_t snap_cells, int64_t snap_scales, int64_t fp4) {
    int64_t qs[BI_KV_BATCH] = {q0, q1, q2, q3, q4, q5, q6, q7};
    int64_t outs[BI_KV_BATCH] = {o0, o1, o2, o3, o4, o5, o6, o7};
    return bi_kv_attn_launch_m(qs, outs, nbatch, cells, scales, part, npos, cap, groups, windowed,
                               snap_cells, snap_scales, fp4);
}

// The same eight positions through the fused single-walk kernel: one walk loads a position's key and
// value once and rescales the running sums online, where the split kernel walks every cell twice and
// stages the scores in shared memory. Same arguments, same partial layout, same fold.
int32_t bi_kv_attn_batch_f(int64_t cells, int64_t scales,
                           int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                           int64_t q4, int64_t q5, int64_t q6, int64_t q7, int64_t part,
                           int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                           int64_t o4, int64_t o5, int64_t o6, int64_t o7,
                           int64_t npos, int64_t nbatch, int64_t cap, int64_t groups,
                           int64_t windowed) {
    int64_t qs[BI_KV_BATCH] = {q0, q1, q2, q3, q4, q5, q6, q7};
    int64_t outs[BI_KV_BATCH] = {o0, o1, o2, o3, o4, o5, o6, o7};
    return bi_kv_attn_launch(qs, outs, nbatch, cells, scales, part, npos, cap, groups, windowed, 0,
                             g_kernel_kv_partial_f);
}

// Attention over one layer of four lanes in two launches, the partial and the fold, instead of the
// eight a four-lane step issues today. Every count that decides a lane's split is per lane, because
// the split follows the live span: `kv_span_groups` can put two lanes of one step on opposite sides
// of a row of that table, so `groups` is an argument a lane, not a launch.
//
// Determinism is untouched by construction. Block `(lane, group, kv head)` folds exactly the
// position range it folded alone and in the same order, and the fold still walks the lane's partials
// in group index order, so each lane's output is bit-identical to its single-lane call -- which is
// what PERFORMANCE.md section 8.6 asks of any change to this pair.
int32_t bi_kv_attn_l4(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                      int64_t scales0, int64_t scales1, int64_t scales2, int64_t scales3,
                      int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                      int64_t part0, int64_t part1, int64_t part2, int64_t part3,
                      int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                      int64_t npos0, int64_t npos1, int64_t npos2, int64_t npos3,
                      int64_t groups0, int64_t groups1, int64_t groups2, int64_t groups3,
                      int64_t cap, int64_t windowed, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t scales[4] = {scales0, scales1, scales2, scales3};
    int64_t qs[4] = {q0, q1, q2, q3};
    int64_t parts[4] = {part0, part1, part2, part3};
    int64_t outs[4] = {o0, o1, o2, o3};
    int64_t np[4] = {npos0, npos1, npos2, npos3};
    int64_t gr[4] = {groups0, groups1, groups2, groups3};
    if (cap <= 0 || (windowed != 0 && windowed != 1)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t widest = 0;
    for (int64_t b = 0; b < 4; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_scales = resolve(scales[b]);
        bi_slot * s_part = resolve(parts[b]);
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_cells == 0 || s_scales == 0 || s_part == 0 || s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (np[b] < 0 || gr[b] <= 0 || gr[b] > 4096) {
            return BI_ERR_SIZE_MISMATCH;
        }
        // A windowed layer may be asked past its ring; a linear one may not, and `npos > cap` there
        // would read past its cells into uninitialised memory and return plausible numbers.
        if (windowed == 0 && np[b] > cap) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_q->bytes < (bi_size_t) (32 * 128 * 4) ||
            (bi_size_t) s_out->bytes < (bi_size_t) (32 * 128 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_part->bytes < (bi_size_t) (32 * gr[b] * 130 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) ||
            (bi_size_t) s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if (gr[b] > widest) {
            widest = gr[b];
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[4];
    int64_t s_addr[4];
    int64_t q_addr[4];
    int64_t p_addr[4];
    int64_t o_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        s_addr[b] = resolve(scales[b])->address;
        q_addr[b] = resolve(qs[b])->address;
        p_addr[b] = resolve(parts[b])->address;
        o_addr[b] = resolve(outs[b])->address;
    }
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &s_addr[0], &s_addr[1], &s_addr[2], &s_addr[3],
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &np[0], &np[1], &np[2], &np[3], &cap, &windowed,
                      &gr[0], &gr[1], &gr[2], &gr[3], &fp4};
    int rc = launch(g_kernel_kv_partial_l4, 4, (unsigned) widest, BI_KV_HEADS, 512, 1, 1, 0,
                    (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * cargs[] = {&p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &o_addr[0], &o_addr[1], &o_addr[2], &o_addr[3],
                      &gr[0], &gr[1], &gr[2], &gr[3]};
    rc = launch(g_kernel_kv_combine_l4, 4 * 32, 1, 1, 128, 1, 1, 0, (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}


// Attention over one layer of four lanes on the tensor cores, the decode shape of
// kv_attn_partial_m (8.49): one position a lane, the Q.K and P.V dots in mma.sync with the
// split-precision f16 fragments whose parity class 8.24 measured (worst merged-output delta
// 0.0089 against the scalar reference, gate 0.28). The block is one (lane, kv head, group) of
// 256 threads; its eight warps each walk every-eighth 16-position tile with their own
// online-softmax state and shared slice, so no block-wide barrier stands inside the walk, and
// Q residency is 8 KB -- the block fits twice a multiprocessor. Measured at the 262K operating
// point: 549 us a layer against the per-lane scalar path's 2944 us, 977 GB/s effective.
//
// Every split-deciding count is per lane exactly as bi_kv_attn_l4's are. Each warp writes its
// raw partial at slot (grp*8 + warp) of its lane's groups*8 table -- `part8`-shaped, eight
// times `part` -- and kv_attn_combine_l4 launched with eight times the lane's group count folds
// it; the per-warp slots land in the fold's group order, so the fold walks them in index order
// and a lane's output is deterministic. A block whose group index is past its own lane's count
// writes nothing, so the widest lane's grid is safe for the narrower lanes.
int32_t bi_kv_attn_m4(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                      int64_t scales0, int64_t scales1, int64_t scales2, int64_t scales3,
                      int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                      int64_t part0, int64_t part1, int64_t part2, int64_t part3,
                      int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                      int64_t npos0, int64_t npos1, int64_t npos2, int64_t npos3,
                      int64_t groups0, int64_t groups1, int64_t groups2, int64_t groups3,
                      int64_t cap, int64_t windowed, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t scales[4] = {scales0, scales1, scales2, scales3};
    int64_t qs[4] = {q0, q1, q2, q3};
    int64_t parts[4] = {part0, part1, part2, part3};
    int64_t outs[4] = {o0, o1, o2, o3};
    int64_t np[4] = {npos0, npos1, npos2, npos3};
    int64_t gr[4] = {groups0, groups1, groups2, groups3};
    if (cap <= 0 || (windowed != 0 && windowed != 1)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t widest = 0;
    for (int64_t b = 0; b < 4; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_scales = resolve(scales[b]);
        bi_slot * s_part = resolve(parts[b]);
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_cells == 0 || s_scales == 0 || s_part == 0 || s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (np[b] < 0 || gr[b] <= 0 || gr[b] > 4096) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if (windowed == 0 && np[b] > cap) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_q->bytes < (bi_size_t) (32 * 128 * 4) ||
            (bi_size_t) s_out->bytes < (bi_size_t) (32 * 128 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        // Eight slots a group (one a warp), so the table a lane needs is eight times l4's.
        if ((bi_size_t) s_part->bytes < (bi_size_t) (32 * gr[b] * 8 * 130 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) ||
            (bi_size_t) s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if (gr[b] > widest) {
            widest = gr[b];
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[4];
    int64_t s_addr[4];
    int64_t q_addr[4];
    int64_t p_addr[4];
    int64_t o_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        s_addr[b] = resolve(scales[b])->address;
        q_addr[b] = resolve(qs[b])->address;
        p_addr[b] = resolve(parts[b])->address;
        o_addr[b] = resolve(outs[b])->address;
    }
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &s_addr[0], &s_addr[1], &s_addr[2], &s_addr[3],
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &np[0], &np[1], &np[2], &np[3],
                      &cap, &windowed,
                      &gr[0], &gr[1], &gr[2], &gr[3], &fp4};
    int rc = launch(g_kernel_kv_partial_m4, 8, (unsigned) widest, 1, 256, 1, 1, 0,
                    (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    // The fold reads this lane's groups*8 slots, so it launches with eight times each lane's
    // group count -- the same kernel, the same launch shape, a wider table.
    int64_t gr8[4];
    for (int64_t b = 0; b < 4; b++) {
        gr8[b] = gr[b] * 8;
    }
    void * cargs[] = {&p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &o_addr[0], &o_addr[1], &o_addr[2], &o_addr[3],
                      &gr8[0], &gr8[1], &gr8[2], &gr8[3]};
    rc = launch(g_kernel_kv_combine_l4, 4 * 32, 1, 1, 128, 1, 1, 0, (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}


// The mixer on the card, four lanes one launch (8.51). `r{j}` is lane j's residual, updated
// in place: the combine reads r[i] once and writes r[i] once. `m{j}` is lane j's `mprev`
// snapshot. The weight vectors are the checkpoint's, uploaded once at load; `amp` and
// `eps` arrive as bit patterns, the float-cast convention the quantised entries use.
int32_t bi_loop_mixer_l4(int64_t r0, int64_t r1, int64_t r2, int64_t r3,
                         int64_t m0, int64_t m1, int64_t m2, int64_t m3,
                         int64_t norm, int64_t mix_a, int64_t mix_b,
                         int64_t gamma, int64_t gamma_p, int64_t gamma_r,
                         int64_t dkap, int64_t dkap_p, int64_t dkap_r,
                         int64_t h, int64_t rank, int64_t amp_bits, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t rs[4] = {r0, r1, r2, r3};
    int64_t ms[4] = {m0, m1, m2, m3};
    int64_t ws[9] = {norm, mix_a, mix_b, gamma, gamma_p, gamma_r, dkap, dkap_p, dkap_r};
    if (h <= 0 || rank <= 0 || rank > 32 || (h % 16) != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 4; b++) {
        if (resolve(rs[b]) == 0 || resolve(ms[b]) == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) resolve(rs[b])->bytes < (bi_size_t) (h * 4) ||
            (bi_size_t) resolve(ms[b])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    for (int k = 0; k < 9; k++) {
        bi_slot * t = resolve(ws[k]);
        if (t == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
    }
    if ((bi_size_t) resolve(norm)->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) resolve(mix_a)->bytes < (bi_size_t) (rank * h * 4) ||
        (bi_size_t) resolve(mix_b)->bytes < (bi_size_t) (h * rank * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int k = 3; k < 9; k++) {
        if ((bi_size_t) resolve(ws[k])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t addr_r[4];
    int64_t addr_m[4];
    int64_t addr_w[9];
    for (int b = 0; b < 4; b++) {
        addr_r[b] = resolve(rs[b])->address;
        addr_m[b] = resolve(ms[b])->address;
    }
    for (int k = 0; k < 9; k++) {
        addr_w[k] = resolve(ws[k])->address;
    }
    float amp;
    float eps;
    memcpy(&amp, &amp_bits, sizeof(float));
    memcpy(&eps, &eps_bits, sizeof(float));
    void * pargs[] = {&addr_r[0], &addr_r[1], &addr_r[2], &addr_r[3],
                      &addr_m[0], &addr_m[1], &addr_m[2], &addr_m[3],
                      &addr_w[0], &addr_w[1], &addr_w[2], &addr_w[3], &addr_w[4],
                      &addr_w[5], &addr_w[6], &addr_w[7], &addr_w[8],
                      &h, &rank, &amp, &eps};
    int rc = launch(g_kernel_loop_mixer_l4, 4, 1, 1, 512, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The workspace entry on the card, four lanes one launch (8.51). `r{j}` holds the anchor's
// values on entry and the entered residual on return; `a{j}` is the anchor snapshot and
// `m{j}` the `mprev` snapshot, both device-side copies the caller makes without a host
// round trip.
int32_t bi_loop_entry_l4(int64_t r0, int64_t r1, int64_t r2, int64_t r3,
                         int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                         int64_t m0, int64_t m1, int64_t m2, int64_t m3,
                         int64_t norm_s, int64_t norm_a, int64_t entry_a, int64_t entry_b,
                         int64_t gs_b, int64_t gs_p, int64_t gs_r,
                         int64_t gm_b, int64_t gm_p, int64_t gm_r,
                         int64_t h, int64_t rank, int64_t amp_bits, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t rs[4] = {r0, r1, r2, r3};
    int64_t as[4] = {a0, a1, a2, a3};
    int64_t ms[4] = {m0, m1, m2, m3};
    int64_t ws[10] = {norm_s, norm_a, entry_a, entry_b, gs_b, gs_p, gs_r, gm_b, gm_p, gm_r};
    if (h <= 0 || rank <= 0 || rank > 32 || (h % 16) != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 4; b++) {
        if (resolve(rs[b]) == 0 || resolve(as[b]) == 0 || resolve(ms[b]) == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) resolve(rs[b])->bytes < (bi_size_t) (h * 4) ||
            (bi_size_t) resolve(as[b])->bytes < (bi_size_t) (h * 4) ||
            (bi_size_t) resolve(ms[b])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    for (int k = 0; k < 10; k++) {
        if (resolve(ws[k]) == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
    }
    if ((bi_size_t) resolve(norm_s)->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) resolve(norm_a)->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) resolve(entry_a)->bytes < (bi_size_t) (rank * 2 * h * 4) ||
        (bi_size_t) resolve(entry_b)->bytes < (bi_size_t) (h * rank * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int k = 4; k < 10; k++) {
        if ((bi_size_t) resolve(ws[k])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t addr_r[4];
    int64_t addr_a[4];
    int64_t addr_m[4];
    int64_t addr_w[10];
    for (int b = 0; b < 4; b++) {
        addr_r[b] = resolve(rs[b])->address;
        addr_a[b] = resolve(as[b])->address;
        addr_m[b] = resolve(ms[b])->address;
    }
    for (int k = 0; k < 10; k++) {
        addr_w[k] = resolve(ws[k])->address;
    }
    float amp;
    float eps;
    memcpy(&amp, &amp_bits, sizeof(float));
    memcpy(&eps, &eps_bits, sizeof(float));
    void * pargs[] = {&addr_r[0], &addr_r[1], &addr_r[2], &addr_r[3],
                      &addr_a[0], &addr_a[1], &addr_a[2], &addr_a[3],
                      &addr_m[0], &addr_m[1], &addr_m[2], &addr_m[3],
                      &addr_w[0], &addr_w[1], &addr_w[2], &addr_w[3], &addr_w[4],
                      &addr_w[5], &addr_w[6], &addr_w[7], &addr_w[8], &addr_w[9],
                      &h, &rank, &amp, &eps};
    int rc = launch(g_kernel_loop_entry_l4, 4, 1, 1, 512, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The prefill adapter (8.64), eight positions one launch: the same arithmetic and the same
// reduction order as the _l4 pair, one block a position. forward_prefill runs eight positions
// one read of the weights, so the loop entry fires once a chunk and each mixer once a chunk,
// all on the card -- no host round trip and no host combine in the chunk.
int32_t bi_loop_mixer_l8(int64_t r0, int64_t r1, int64_t r2, int64_t r3,
                         int64_t r4, int64_t r5, int64_t r6, int64_t r7,
                         int64_t m0, int64_t m1, int64_t m2, int64_t m3,
                         int64_t m4, int64_t m5, int64_t m6, int64_t m7,
                         int64_t norm, int64_t mix_a, int64_t mix_b,
                         int64_t gamma, int64_t gamma_p, int64_t gamma_r,
                         int64_t dkap, int64_t dkap_p, int64_t dkap_r,
                         int64_t h, int64_t rank, int64_t amp_bits, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t rs[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    int64_t ms[8] = {m0, m1, m2, m3, m4, m5, m6, m7};
    int64_t ws[9] = {norm, mix_a, mix_b, gamma, gamma_p, gamma_r, dkap, dkap_p, dkap_r};
    if (h <= 0 || rank <= 0 || rank > 32 || (h % 16) != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 8; b++) {
        if (resolve(rs[b]) == 0 || resolve(ms[b]) == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) resolve(rs[b])->bytes < (bi_size_t) (h * 4) ||
            (bi_size_t) resolve(ms[b])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    for (int k = 0; k < 9; k++) {
        if (resolve(ws[k]) == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
    }
    if ((bi_size_t) resolve(norm)->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) resolve(mix_a)->bytes < (bi_size_t) (rank * h * 4) ||
        (bi_size_t) resolve(mix_b)->bytes < (bi_size_t) (h * rank * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int k = 3; k < 9; k++) {
        if ((bi_size_t) resolve(ws[k])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t addr_r[8];
    int64_t addr_m[8];
    int64_t addr_w[9];
    for (int b = 0; b < 8; b++) {
        addr_r[b] = resolve(rs[b])->address;
        addr_m[b] = resolve(ms[b])->address;
    }
    for (int k = 0; k < 9; k++) {
        addr_w[k] = resolve(ws[k])->address;
    }
    float amp;
    float eps;
    memcpy(&amp, &amp_bits, sizeof(float));
    memcpy(&eps, &eps_bits, sizeof(float));
    void * pargs[] = {&addr_r[0], &addr_r[1], &addr_r[2], &addr_r[3],
                      &addr_r[4], &addr_r[5], &addr_r[6], &addr_r[7],
                      &addr_m[0], &addr_m[1], &addr_m[2], &addr_m[3],
                      &addr_m[4], &addr_m[5], &addr_m[6], &addr_m[7],
                      &addr_w[0], &addr_w[1], &addr_w[2], &addr_w[3], &addr_w[4],
                      &addr_w[5], &addr_w[6], &addr_w[7], &addr_w[8],
                      &h, &rank, &amp, &eps};
    int rc = launch(g_kernel_loop_mixer_l8, 8, 1, 1, 512, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_loop_entry_l8(int64_t r0, int64_t r1, int64_t r2, int64_t r3,
                         int64_t r4, int64_t r5, int64_t r6, int64_t r7,
                         int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                         int64_t a4, int64_t a5, int64_t a6, int64_t a7,
                         int64_t m0, int64_t m1, int64_t m2, int64_t m3,
                         int64_t m4, int64_t m5, int64_t m6, int64_t m7,
                         int64_t norm_s, int64_t norm_a, int64_t entry_a, int64_t entry_b,
                         int64_t gs_b, int64_t gs_p, int64_t gs_r,
                         int64_t gm_b, int64_t gm_p, int64_t gm_r,
                         int64_t h, int64_t rank, int64_t amp_bits, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t rs[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    int64_t as[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    int64_t ms[8] = {m0, m1, m2, m3, m4, m5, m6, m7};
    int64_t ws[10] = {norm_s, norm_a, entry_a, entry_b, gs_b, gs_p, gs_r, gm_b, gm_p, gm_r};
    if (h <= 0 || rank <= 0 || rank > 32 || (h % 16) != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 8; b++) {
        if (resolve(rs[b]) == 0 || resolve(as[b]) == 0 || resolve(ms[b]) == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) resolve(rs[b])->bytes < (bi_size_t) (h * 4) ||
            (bi_size_t) resolve(as[b])->bytes < (bi_size_t) (h * 4) ||
            (bi_size_t) resolve(ms[b])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    for (int k = 0; k < 10; k++) {
        if (resolve(ws[k]) == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
    }
    if ((bi_size_t) resolve(norm_s)->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) resolve(norm_a)->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) resolve(entry_a)->bytes < (bi_size_t) (rank * 2 * h * 4) ||
        (bi_size_t) resolve(entry_b)->bytes < (bi_size_t) (h * rank * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int k = 4; k < 10; k++) {
        if ((bi_size_t) resolve(ws[k])->bytes < (bi_size_t) (h * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t addr_r[8];
    int64_t addr_a[8];
    int64_t addr_m[8];
    int64_t addr_w[10];
    for (int b = 0; b < 8; b++) {
        addr_r[b] = resolve(rs[b])->address;
        addr_a[b] = resolve(as[b])->address;
        addr_m[b] = resolve(ms[b])->address;
    }
    for (int k = 0; k < 10; k++) {
        addr_w[k] = resolve(ws[k])->address;
    }
    float amp;
    float eps;
    memcpy(&amp, &amp_bits, sizeof(float));
    memcpy(&eps, &eps_bits, sizeof(float));
    void * pargs[] = {&addr_r[0], &addr_r[1], &addr_r[2], &addr_r[3],
                      &addr_r[4], &addr_r[5], &addr_r[6], &addr_r[7],
                      &addr_a[0], &addr_a[1], &addr_a[2], &addr_a[3],
                      &addr_a[4], &addr_a[5], &addr_a[6], &addr_a[7],
                      &addr_m[0], &addr_m[1], &addr_m[2], &addr_m[3],
                      &addr_m[4], &addr_m[5], &addr_m[6], &addr_m[7],
                      &addr_w[0], &addr_w[1], &addr_w[2], &addr_w[3], &addr_w[4],
                      &addr_w[5], &addr_w[6], &addr_w[7], &addr_w[8], &addr_w[9],
                      &h, &rank, &amp, &eps};
    int rc = launch(g_kernel_loop_entry_l8, 8, 1, 1, 512, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// A device-to-device copy: the snapshots the entry and the mixers read (the anchor before
// the core, `mprev` at the end of pass 0) are card-side copies of a lane's residual, so no
// host round trip stands between the pass and the adapter that consumes it.
int32_t bi_copy(int64_t dst, int64_t src, int64_t bytes) {
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_src = resolve(src);
    if (s_dst == 0 || s_src == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (bytes < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if ((bi_size_t) s_dst->bytes < (bi_size_t) bytes ||
        (bi_size_t) s_src->bytes < (bi_size_t) bytes) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (bytes == 0) {
        return 0;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    // DeviceToDevice on the kernel stream: ordered with the launches around it, so the
    // snapshot a pass hands the adapter needs no sync of its own.
    int rc = cudaMemcpyAsync((void *) (intptr_t) s_dst->address,
                            (const void *) (intptr_t) s_src->address,
                            (bi_size_t) bytes, BI_MEMCPY_D2D, s);
    return (int32_t) rc;
}

// Sub-range device-to-device copy on the kernel stream: same semantics as `bi_copy`, with
// byte offsets into each buffer (the DFlash tap slots are one buffer, five tap-major slices).
int32_t bi_copy_at(int64_t dst, int64_t dst_byte, int64_t src, int64_t src_byte,
                   int64_t bytes) {
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_src = resolve(src);
    if (s_dst == 0 || s_src == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (bytes < 0 || dst_byte < 0 || src_byte < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if ((bi_size_t) s_dst->bytes < (bi_size_t) (dst_byte + bytes) ||
        (bi_size_t) s_src->bytes < (bi_size_t) (src_byte + bytes)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (bytes == 0) {
        return 0;
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    int rc = cudaMemcpyAsync((void *) (intptr_t) (s_dst->address + dst_byte),
                            (const void *) (intptr_t) (s_src->address + src_byte),
                            (bi_size_t) bytes, BI_MEMCPY_D2D, s);
    return (int32_t) rc;
}


// Four lanes through one pass: `x` is `cols * 4` floats interleaved by lane, `y` is `rows * 4`.
int32_t bi_gemv_nvfp4_l4(int64_t dst, int64_t codes, int64_t scales, int64_t x, int64_t rows,
                         int64_t cols, int64_t ts_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x = resolve(x);
    if (s_dst == 0 || s_codes == 0 || s_scales == 0 || s_x == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x->bytes < (bi_size_t) (cols * 4 * 4) || s_dst->bytes < (bi_size_t) (rows * 4 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_dst->address;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    unsigned warps = 16;                 // sixteen rows a block, as the single-lane kernel
    unsigned threads = warps * 32;
    unsigned smem = 0;
    const int64_t chunk_rows = (int64_t) (MAX_GRID * warps);
    int64_t done = 0;
    while (done < rows) {
        int64_t left = rows - done;
        int chunk = (int) (left < chunk_rows ? left : chunk_rows);
        int64_t c_addr = codes_addr + done * (cols / 2);
        int64_t s_addr = scales_addr + done * groups;
        int64_t y_at = y_addr + done * 16;
        void * args[] = {&c_addr, &s_addr, &x_addr, &y_at, &chunk, &i_cols, &ts};
        unsigned grid = ((unsigned) chunk + warps - 1) / warps;
        int rc = launch(g_kernel_gemv_nv4_l4, grid, 1, 1, threads, 1, 1, smem, (void *) stream(), args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + chunk;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------
// The transposed four-lane GEMV: `rows_per` rows a block, sixteen warps taking 32 groups each until
// the row's 1248 groups are covered. Blocks: ceil(rows / rows_per); activation traffic is one read of
// the four vectors a block.
int32_t bi_gemv_nvfp4_k4m(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                          int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                          int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    if (s_codes == 0 || s_scales == 0 || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    if (rows_per < 1) {
        rows_per = 32;
    }
    if (rows_per > 32) {
        rows_per = 32;               // the shared partial table is 32 rows deep
    }
    // The group windows a row needs is 39 for the widest tensor, and a warp count that divides it
    // wastes no lane: thirteen warps cover 39 exactly, where sixteen idle eighteen of forty-eight. The
    // shared partial table is sixteen warps deep, so that is the ceiling.
    int64_t warps = warps_in;
    if (warps < 1 || warps > 16) {
        warps = 13;
    }
    unsigned threads = (unsigned) (warps * 32);
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_rows_per = (int) rows_per;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    int64_t tiles = (rows + rows_per - 1) / rows_per;
    int64_t done = 0;
    while (done < tiles) {
        int64_t batch = tiles - done;
        if (batch > (int64_t) MAX_GRID) {
            batch = (int64_t) MAX_GRID;
        }
        int i_first = (int) (done * rows_per);
        void * args[] = {&codes_addr, &scales_addr, &xa0, &xa1, &xa2, &xa3,
                         &ya0, &ya1, &ya2, &ya3, &i_rows, &i_cols, &i_rows_per, &i_first, &ts};
        int rc = launch(g_kernel_gemv_nv4_k4m, (unsigned) batch, 1, 1, threads, 1, 1, 0,
                        (void *) stream(), args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + batch;
    }
    return 0;
}

// The two pipelined depths share one launcher: `kern` is the compiled `gemv_nvfp4_k4p` or
// `gemv_nvfp4_k4q`, and everything else is `bi_gemv_nvfp4_k4m`'s arithmetic unchanged, including the
// chunked grid walk a tensor taller than MAX_GRID tiles needs.
static int32_t bi_gemv_k4p_common(void * kern, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                                  int64_t codes, int64_t scales,
                                  int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                                  int64_t rows, int64_t cols, int64_t ts_bits,
                                  int64_t rows_per, int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    if (s_codes == 0 || s_scales == 0 || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    if (rows_per < 1) {
        rows_per = 32;
    }
    if (rows_per > 32) {
        rows_per = 32;               // the shared partial table is 32 rows deep
    }
    int64_t warps = warps_in;
    if (warps < 1 || warps > 16) {
        warps = 13;
    }
    unsigned threads = (unsigned) (warps * 32);
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_rows_per = (int) rows_per;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    int64_t tiles = (rows + rows_per - 1) / rows_per;
    int64_t done = 0;
    while (done < tiles) {
        int64_t batch = tiles - done;
        if (batch > (int64_t) MAX_GRID) {
            batch = (int64_t) MAX_GRID;
        }
        int i_first = (int) (done * rows_per);
        void * args[] = {&codes_addr, &scales_addr, &xa0, &xa1, &xa2, &xa3,
                         &ya0, &ya1, &ya2, &ya3, &i_rows, &i_cols, &i_rows_per, &i_first, &ts};
        int rc = launch(kern, (unsigned) batch, 1, 1, threads, 1, 1, 0,
                        (void *) stream(), args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + batch;
    }
    return 0;
}

// Four rows of codes in flight a warp: measured against `bi_gemv_nvfp4_k4m` on the real shapes by
// `zz_s7h_pipe.blood`. Same arguments, same outputs to the bit.
int32_t bi_gemv_nvfp4_k4p(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                          int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                          int64_t warps_in) {
    return bi_gemv_k4p_common(g_kernel_gemv_nv4_k4p, d0, d1, d2, d3, codes, scales,
                              x0, x1, x2, x3, rows, cols, ts_bits, rows_per, warps_in);
}

// Eight rows, for the depth sweep: the same product, deeper, to find where registers stop paying.
int32_t bi_gemv_nvfp4_k4q(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                          int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                          int64_t warps_in) {
    return bi_gemv_k4p_common(g_kernel_gemv_nv4_k4q, d0, d1, d2, d3, codes, scales,
                              x0, x1, x2, x3, rows, cols, ts_bits, rows_per, warps_in);
}

// The forced-occupancy two-pass arm: k4s with `__launch_bounds__(256, 4)` and a rolled half loop.
int32_t bi_gemv_nvfp4_k4t(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                          int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                          int64_t warps_in) {
    return bi_gemv_k4p_common(g_kernel_gemv_nv4_k4t, d0, d1, d2, d3, codes, scales,
                              x0, x1, x2, x3, rows, cols, ts_bits, rows_per, warps_in);
}

// Two positions a pass over the same row block: k4r's arithmetic with half the activation registers live,
// which is what the warp count needs. Measured beside k4r by `zz_s7h_pipe.blood`.
int32_t bi_gemv_nvfp4_k4s(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                          int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                          int64_t warps_in) {
    return bi_gemv_k4p_common(g_kernel_gemv_nv4_k4s, d0, d1, d2, d3, codes, scales,
                              x0, x1, x2, x3, rows, cols, ts_bits, rows_per, warps_in);
}

// k4m's shape with one LDG.64, the exact scale decode, and an L2 prefetch: the register-neutral arm of
// the same question, measured beside the two pipelines by `zz_s7h_pipe.blood`.
int32_t bi_gemv_nvfp4_k4r(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                          int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                          int64_t warps_in) {
    return bi_gemv_k4p_common(g_kernel_gemv_nv4_k4r, d0, d1, d2, d3, codes, scales,
                              x0, x1, x2, x3, rows, cols, ts_bits, rows_per, warps_in);
}

// Eight positions through one pass: the prefill mirror of `bi_gemv_nvfp4_k4m`, with the same chunked
// grid walk (a tile is `rows_per` rows, `MAX_GRID` tiles a launch, so a tensor taller than that is
// covered by several launches rather than refused) and the same two shape knobs.
int32_t bi_gemv_nvfp4_k8m(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4, int64_t d5,
                          int64_t d6, int64_t d7, int64_t codes, int64_t scales,
                          int64_t x0, int64_t x1, int64_t x2, int64_t x3, int64_t x4, int64_t x5,
                          int64_t x6, int64_t x7, int64_t rows, int64_t cols, int64_t ts_bits,
                          int64_t rows_per, int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    bi_slot * s_d4 = resolve(d4);
    bi_slot * s_d5 = resolve(d5);
    bi_slot * s_d6 = resolve(d6);
    bi_slot * s_d7 = resolve(d7);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_x4 = resolve(x4);
    bi_slot * s_x5 = resolve(x5);
    bi_slot * s_x6 = resolve(x6);
    bi_slot * s_x7 = resolve(x7);
    if (s_codes == 0 || s_scales == 0 || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0
        || s_d4 == 0 || s_d5 == 0 || s_d6 == 0 || s_d7 == 0
        || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_x4 == 0 || s_x5 == 0 || s_x6 == 0 || s_x7 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4) ||
        s_x4->bytes < (bi_size_t) (cols * 4) || s_x5->bytes < (bi_size_t) (cols * 4) ||
        s_x6->bytes < (bi_size_t) (cols * 4) || s_x7->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4) ||
        s_d4->bytes < (bi_size_t) (rows * 4) || s_d5->bytes < (bi_size_t) (rows * 4) ||
        s_d6->bytes < (bi_size_t) (rows * 4) || s_d7->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t xa4 = s_x4->address;
    int64_t xa5 = s_x5->address;
    int64_t xa6 = s_x6->address;
    int64_t xa7 = s_x7->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    int64_t ya4 = s_d4->address;
    int64_t ya5 = s_d5->address;
    int64_t ya6 = s_d6->address;
    int64_t ya7 = s_d7->address;
    if (rows_per < 1) {
        rows_per = 16;
    }
    if (rows_per > 32) {
        rows_per = 32;               // the shared partial table is 32 rows deep
    }
    int64_t warps = warps_in;
    if (warps < 1 || warps > 16) {
        warps = 8;
    }
    unsigned threads = (unsigned) (warps * 32);
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_rows_per = (int) rows_per;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    int64_t tiles = (rows + rows_per - 1) / rows_per;
    int64_t done = 0;
    while (done < tiles) {
        int64_t batch = tiles - done;
        if (batch > (int64_t) MAX_GRID) {
            batch = (int64_t) MAX_GRID;
        }
        int i_first = (int) (done * rows_per);
        void * args[] = {&codes_addr, &scales_addr,
                         &xa0, &xa1, &xa2, &xa3, &xa4, &xa5, &xa6, &xa7,
                         &ya0, &ya1, &ya2, &ya3, &ya4, &ya5, &ya6, &ya7,
                         &i_rows, &i_cols, &i_rows_per, &i_first, &ts};
        int rc = launch(g_kernel_gemv_nv4_k8m, (unsigned) batch, 1, 1, threads, 1, 1, 0,
                        (void *) stream(), args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + batch;
    }
    return 0;
}

// Eight activations through one tensor-core GEMM: the mma-based replacement for the scalar
// prefill weight path, with the same arguments and buffers. The weight decode happens in
// registers (a byte -> f16x2 table for the e2m1 codes, an f16 table for the e4m3 scales, both
// because sm_120 has no cvt from e2m1) and the products run as mma.sync m16n8k16 f16 tiles, so
// one read of the codes feeds eight positions at memory speed instead of instruction-issue
// speed: ~311 us on the 8192 x 44928 tensor, ~670 GB/s effective, where the scalar eight-column
// kernel measured 726 us / 253 GB/s and the pipelined variant 457 us / 403 GB/s. The two shape
// knobs are accepted and ignored: the tile geometry (64 rows a block, 1024 threads) is the
// kernel's own, and one launch covers any rows the size checks allow.
int32_t bi_gemm_nvfp4_m(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4, int64_t d5,
                          int64_t d6, int64_t d7, int64_t codes, int64_t scales,
                          int64_t x0, int64_t x1, int64_t x2, int64_t x3, int64_t x4, int64_t x5,
                          int64_t x6, int64_t x7, int64_t rows, int64_t cols, int64_t ts_bits,
                          int64_t rows_per, int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    bi_slot * s_d4 = resolve(d4);
    bi_slot * s_d5 = resolve(d5);
    bi_slot * s_d6 = resolve(d6);
    bi_slot * s_d7 = resolve(d7);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_x4 = resolve(x4);
    bi_slot * s_x5 = resolve(x5);
    bi_slot * s_x6 = resolve(x6);
    bi_slot * s_x7 = resolve(x7);
    if (s_codes == 0 || s_scales == 0 || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0
        || s_d4 == 0 || s_d5 == 0 || s_d6 == 0 || s_d7 == 0
        || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_x4 == 0 || s_x5 == 0 || s_x6 == 0 || s_x7 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4) ||
        s_x4->bytes < (bi_size_t) (cols * 4) || s_x5->bytes < (bi_size_t) (cols * 4) ||
        s_x6->bytes < (bi_size_t) (cols * 4) || s_x7->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4) ||
        s_d4->bytes < (bi_size_t) (rows * 4) || s_d5->bytes < (bi_size_t) (rows * 4) ||
        s_d6->bytes < (bi_size_t) (rows * 4) || s_d7->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t xa4 = s_x4->address;
    int64_t xa5 = s_x5->address;
    int64_t xa6 = s_x6->address;
    int64_t xa7 = s_x7->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    int64_t ya4 = s_d4->address;
    int64_t ya5 = s_d5->address;
    int64_t ya6 = s_d6->address;
    int64_t ya7 = s_d7->address;
    (void) rows_per;
    (void) warps_in;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&codes_addr, &scales_addr,
                     &xa0, &xa1, &xa2, &xa3, &xa4, &xa5, &xa6, &xa7,
                     &ya0, &ya1, &ya2, &ya3, &ya4, &ya5, &ya6, &ya7,
                     &i_rows, &i_cols, &ts};
    unsigned blocks = (unsigned) ((rows + 63) / 64);
    int rc = launch(g_kernel_gemm_wm, blocks, 1, 1, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// --- The tensor-tile TMA staging of PERFORMANCE.md 8.31: tensormap cache and split workspace ---
#define BI_TM_MAX 512
typedef int (* bi_fn_cutm)(void *, unsigned, unsigned, void *, const unsigned long long *,
                           const unsigned long long *, const unsigned int *, const unsigned int *,
                           unsigned, unsigned, unsigned, unsigned);
static const char * const bi_tma_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
static bi_fn_cutm g_cutm_encode = 0;
static int64_t g_tm_key_addr[BI_TM_MAX];
static int64_t g_tm_key_rows[BI_TM_MAX];
static int64_t g_tm_key_cols[BI_TM_MAX];
static int g_tm_count = 0;
static unsigned char g_tm_host[BI_TM_MAX][128];
static void * g_tm_dev = 0;
static void * g_xh_ws = 0;
static void * g_xl_ws = 0;
static bi_size_t g_ws_bytes = 0;

// Device address of the codes tensor's tensormap, encoded and uploaded on first sight. The map
// binds the codes buffer's address, so the cache is keyed by (address, rows, cols); the weight
// buffers are stable for the run, so only the first call per tensor pays the encode.
static int32_t bi_tm_lookup(int64_t codes_addr, int64_t rows, int64_t cols, int64_t * tm_out) {
    for (int i = 0; i < g_tm_count; ++i) {
        if (g_tm_key_addr[i] == codes_addr && g_tm_key_rows[i] == rows
            && g_tm_key_cols[i] == cols) {
            *tm_out = (int64_t) (intptr_t) ((unsigned char *) g_tm_dev + (bi_size_t) i * 128);
            return 0;
        }
    }
    if (g_tm_count >= BI_TM_MAX) {
        return BI_ERR_REGISTRY_FULL;
    }
    if (g_cutm_encode == 0) {
        void * drv = bi_dlopen_first(bi_tma_drv_names);
        g_cutm_encode = (bi_fn_cutm) dlsym(drv, "cuTensorMapEncodeTiled");
        if (g_cutm_encode == 0) {
            return BI_ERR_NO_NVRTC;
        }
    }
    if (g_tm_dev == 0 && cudaMalloc(&g_tm_dev, (bi_size_t) BI_TM_MAX * 128) != 0) {
        return BI_ERR_REGISTRY_FULL;
    }
    int i = g_tm_count;
    unsigned long long dims[2] = { (unsigned long long) (cols / 2), (unsigned long long) rows };
    unsigned long long strides[1] = { (unsigned long long) (cols / 2) };
    unsigned int box[2] = { 128, 64 };
    unsigned int estr[2] = { 1, 1 };
    if (g_cutm_encode(g_tm_host[i], 0u, 2u, (void *) (intptr_t) codes_addr, dims, strides, box,
                      estr, 0u, 3u, 2u, 0u) != 0) {
        return BI_ERR_KERNEL_LOAD;
    }
    if (cudaMemcpyAsync((unsigned char *) g_tm_dev + (bi_size_t) i * 128, g_tm_host[i],
                        128, 1, stream()) != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    g_tm_key_addr[i] = codes_addr;
    g_tm_key_rows[i] = rows;
    g_tm_key_cols[i] = cols;
    g_tm_count = i + 1;
    *tm_out = (int64_t) (intptr_t) ((unsigned char *) g_tm_dev + (bi_size_t) i * 128);
    return 0;
}

// Eight positions through the tensor-tile TMA GEMM of 8.31: the buffers, arguments and
// outputs of `bi_gemm_nvfp4_m`, with the staging on the bulk engine and the split pre-pass;
// the tensormap is cached per codes buffer. The two shape knobs are accepted and ignored.
int32_t bi_gemm_nvfp4_tma(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4, int64_t d5,
                          int64_t d6, int64_t d7, int64_t codes, int64_t scales,
                          int64_t x0, int64_t x1, int64_t x2, int64_t x3, int64_t x4, int64_t x5,
                          int64_t x6, int64_t x7, int64_t rows, int64_t cols, int64_t ts_bits,
                          int64_t rows_per, int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    bi_slot * s_d4 = resolve(d4);
    bi_slot * s_d5 = resolve(d5);
    bi_slot * s_d6 = resolve(d6);
    bi_slot * s_d7 = resolve(d7);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_x4 = resolve(x4);
    bi_slot * s_x5 = resolve(x5);
    bi_slot * s_x6 = resolve(x6);
    bi_slot * s_x7 = resolve(x7);
    if (s_codes == 0 || s_scales == 0 || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0
        || s_d4 == 0 || s_d5 == 0 || s_d6 == 0 || s_d7 == 0
        || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_x4 == 0 || s_x5 == 0 || s_x6 == 0 || s_x7 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4) ||
        s_x4->bytes < (bi_size_t) (cols * 4) || s_x5->bytes < (bi_size_t) (cols * 4) ||
        s_x6->bytes < (bi_size_t) (cols * 4) || s_x7->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4) ||
        s_d4->bytes < (bi_size_t) (rows * 4) || s_d5->bytes < (bi_size_t) (rows * 4) ||
        s_d6->bytes < (bi_size_t) (rows * 4) || s_d7->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t xa4 = s_x4->address;
    int64_t xa5 = s_x5->address;
    int64_t xa6 = s_x6->address;
    int64_t xa7 = s_x7->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    int64_t ya4 = s_d4->address;
    int64_t ya5 = s_d5->address;
    int64_t ya6 = s_d6->address;
    int64_t ya7 = s_d7->address;
    (void) rows_per;
    (void) warps_in;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    int64_t tm = 0;
    int32_t tm_rc = bi_tm_lookup(codes_addr, rows, cols, &tm);
    if (tm_rc != 0) {
        return tm_rc;
    }
    int64_t nchunk = ((cols / 16) + 15) / 16;
    bi_size_t ws = (bi_size_t) nchunk * 8 * 272 * 4;
    if (g_ws_bytes < ws) {
        if (g_xh_ws != 0) {
            cudaFree(g_xh_ws);
        }
        if (g_xl_ws != 0) {
            cudaFree(g_xl_ws);
        }
        g_xh_ws = 0;
        g_xl_ws = 0;
        g_ws_bytes = 0;
        if (cudaMalloc(&g_xh_ws, ws) != 0) {
            return BI_ERR_REGISTRY_FULL;
        }
        g_ws_bytes = ws;
    }
    int64_t xh_addr = (int64_t) (intptr_t) g_xh_ws;
    void * split_args[] = {&xa0, &xa1, &xa2, &xa3, &xa4, &xa5, &xa6, &xa7,
                           &xh_addr, &i_cols};
    int rc = launch(g_kernel_x_split8, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, (void *) stream(),
                    split_args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    int i_live = 8;
    void * args[] = {&tm, &xh_addr, &scales_addr,
                     &ya0, &ya1, &ya2, &ya3, &ya4, &ya5, &ya6, &ya7,
                     &i_rows, &i_cols, &ts, &i_live};
    unsigned blocks = (unsigned) ((rows + 63) / 64);
    rc = launch(g_kernel_gemm_tma, blocks, 1, 1, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// Four activations through the same tensor-core GEMM as `bi_gemm_nvfp4_m`: the decode step's four
// lanes, with the same arguments and buffers as the scalar `bi_gemv_nvfp4_k4r` it replaces. The M
// extent stays 16 -- four live rows, twelve dead -- because the wasted lanes cost nothing in a
// memory-bound kernel, and one read of the codes feeds all four lanes. The kernel keeps the
// eight-pointer signature, so the four spare slots alias the live ones; they are never read out.
// The two shape knobs are accepted and ignored, as in `bi_gemm_nvfp4_m`.
int32_t bi_gemm_nvfp4_k4(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                         int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                         int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                         int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    if (s_codes == 0 || s_scales == 0 || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    (void) rows_per;
    (void) warps_in;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&codes_addr, &scales_addr,
                     &xa0, &xa1, &xa2, &xa3, &xa0, &xa0, &xa0, &xa0,
                     &ya0, &ya1, &ya2, &ya3, &ya0, &ya0, &ya0, &ya0,
                     &i_rows, &i_cols, &ts};
    unsigned blocks = (unsigned) ((rows + 63) / 64);
    int rc = launch(g_kernel_gemm_k4, blocks, 1, 1, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The four decode lanes through the tensor-tile TMA GEMM of 8.31/8.32, with the buffers and
// arguments of `bi_gemm_nvfp4_k4`: one codes tile a chunk on the bulk engine, the split
// pre-pass feeding four live positions (the dead M rows carry lane 0's data, never written
// out -- `live` masks the epilogue). The two shape knobs are accepted and ignored.

// The tensor-core W4A16 decode weight kernel (8.77, P0): four decode lanes through one
// read of the weights, in-register e2m1 decode, 64-row blocks, 128 threads. Same buffers
// and outputs as bi_gemm_nvfp4_k4t.
//
// 8.80 split-K: when the row-tile grid leaves the 340 block slots (170 SMs x 2
// blocks/SM) underfilled (small-row shapes: 104-136 tiles = 0.31-0.40 wave), the K
// chunks are sliced across ks blocks a row tile and the last arriving slice (per-tile
// ticket) sums the f32 partials in slice order -- the unsplit K order -- x ts into the
// outputs. sum(ks) and partial/ticket are not Blood parameters: the launcher owns one
// persistent workspace (g_w4_ws/g_w4_tk, grown on demand), zeroes the tickets with one
// cudaMemsetAsync on the stream (a memset node under capture, so the 8.56 decode-graph
// capture stays legal), and passes [ks, partial, tickets] as kernel arguments. A
// host-side BLOOD_W4A16_KS override (absent or 0 = auto) exists for the gate; the engine
// never sets it.
static void * g_w4_ws = 0;
static bi_size_t g_w4_ws_bytes = 0;
static void * g_w4_tk = 0;
static bi_size_t g_w4_tk_bytes = 0;

// The slice-count choice: minimize waves * (chunks a slice + one chunk of fixed
// prologue/epilogue cost) over the candidates. Equal predicted cost keeps the smaller
// ks (fewer partials, no ticket). 1 = unsplit whenever nothing improves it.


// P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64, geometry E): 128-row block x
// CS=2 column halves = 16 warps (512 threads), all <= 64 tokens in one block, one
// weight pass per row tile.  Split-K (8.80's decode technique): the grid is
// tiles * ks blocks (tile-major) and a slice owns a chunk range, the partials and
// the ticket protocol are the p64 kernel's; the launcher picks ks to fill the
// card (bi_p64_pick_ks) and owns the persistent partial + ticket workspace.
// Buffers: codes/scales the pack's [rows][cols/2] / [rows][cols/16]; x is
// [tokens][cols] f32 and y is [tokens][rows] f32, row-major.
// x is first converted to f16 into a lazily grown scratch (bi_gemm_nvfp4_tma's
// g_xh_ws pattern): x traffic per row-tile block halves and the kernel stages
// f16 straight into shared.
static void * g_p64_xh = 0;
static bi_size_t g_p64_xh_bytes = 0;
static void * g_p64_ws = 0;
static bi_size_t g_p64_ws_bytes = 0;
static void * g_p64_tk = 0;
static bi_size_t g_p64_tk_bytes = 0;

// ks over {1,2,3,4,5,6,8,10}: minimise ceil(blocks*ks / 170) * ceil(nchunk/ks)
// (170 SMs, 1 block/SM for the 512-thread x 98-reg 92,160 B block).
static int64_t bi_p64_pick_ks(int64_t rows, int64_t cols, int64_t want) {
    int64_t blocks = (rows + 127) / 128;
    int64_t nchunk = ((cols / 16) + 7) / 8;
    if (want >= 1) {
        if (want > nchunk) want = nchunk;
        return want;
    }
    static const int64_t cand[8] = {1, 2, 3, 4, 5, 6, 8, 10};
    int64_t best_ks = 1;
    int64_t best_cost = ((blocks + 169) / 170) * nchunk;
    for (int c = 1; c < 8; c++) {
        int64_t ks = cand[c];
        if (ks > nchunk) break;
        int64_t cps = (nchunk + ks - 1) / ks;
        int64_t waves = (blocks * ks + 169) / 170;
        int64_t cost = waves * cps;
        if (cost < best_cost) {
            best_cost = cost;
            best_ks = ks;
        }
    }
    return best_ks;
}

int32_t bi_gemm_nvfp4_p64(int64_t codes, int64_t scales, int64_t x, int64_t y,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t tokens,
                          int64_t want) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x = resolve(x);
    bi_slot * s_y = resolve(y);
    if (s_codes == 0 || s_scales == 0 || s_x == 0 || s_y == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || tokens <= 0 || tokens > 64) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x->bytes < (bi_size_t) (tokens * cols * 4) ||
        s_y->bytes < (bi_size_t) (tokens * rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t ks = bi_p64_pick_ks(rows, cols, want);
    int64_t tiles = (rows + 127) / 128;
    int64_t partial_addr = 0;
    int64_t tickets_addr = 0;
    if (ks > 1) {
        // partial[tile][slice][token][row - tile*128]: tile-local 128-row stride
        bi_size_t pbytes = (bi_size_t) tiles * (bi_size_t) ks * (bi_size_t) tokens * 128 * 4;
        if (g_p64_ws_bytes < pbytes) {
            if (g_p64_ws != 0) {
                cudaFree(g_p64_ws);
            }
            g_p64_ws = 0;
            g_p64_ws_bytes = 0;
            if (cudaMalloc(&g_p64_ws, pbytes) != 0) {
                return BI_ERR_REGISTRY_FULL;
            }
            g_p64_ws_bytes = pbytes;
        }
        bi_size_t tbytes = (bi_size_t) tiles * 4 + 16;
        if (g_p64_tk_bytes < tbytes) {
            if (g_p64_tk != 0) {
                cudaFree(g_p64_tk);
            }
            g_p64_tk = 0;
            g_p64_tk_bytes = 0;
            if (cudaMalloc(&g_p64_tk, tbytes) != 0) {
                return BI_ERR_REGISTRY_FULL;
            }
            g_p64_tk_bytes = tbytes;
        }
        if (cudaMemsetAsync(g_p64_tk, 0, (bi_size_t) tiles * 4, stream()) != 0) {
            return BI_ERR_REGISTRY_FULL;
        }
        partial_addr = (int64_t) (intptr_t) g_p64_ws;
        tickets_addr = (int64_t) (intptr_t) g_p64_tk;
    }
    // f16 activation scratch, grown lazily (a stream-ordered path: the cvt launch
    // and the gemm launch are ordered on the shim stream, capture-safe).
    int64_t nvals = tokens * cols;
    bi_size_t xh_bytes = (bi_size_t) (nvals * 2);
    if (g_p64_xh_bytes < xh_bytes) {
        if (g_p64_xh != 0) {
            cudaFree(g_p64_xh);
        }
        g_p64_xh = 0;
        g_p64_xh_bytes = 0;
        if (cudaMalloc(&g_p64_xh, xh_bytes) != 0) {
            return BI_ERR_REGISTRY_FULL;
        }
        g_p64_xh_bytes = xh_bytes;
    }
    int64_t x_addr = s_x->address;
    int64_t xh_addr = (int64_t) (intptr_t) g_p64_xh;
    int i_n = (int) nvals;
    void * cargs[] = {&x_addr, &xh_addr, &i_n};
    unsigned cgrid = (unsigned) ((nvals + 2047) / 2048);
    int rc = launch(g_kernel_p64_cvt_x, cgrid, 1, 1, 256, 1, 1, 0, (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t y_addr = s_y->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_tokens = (int) tokens;
    int i_ks = (int) ks;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    // all 12 parameters in args[] and extra = 0 (8.80b: cuLaunchKernel's `extra`
    // is a parameter buffer, NOT merged with kernelParams)
    void * args[] = {&codes_addr, &scales_addr, &xh_addr, &y_addr,
                     &i_rows, &i_cols, &ts, &i_tokens,
                     &i_ks, &partial_addr, &tickets_addr};
    unsigned gx = (unsigned) (tiles * ks);
    // dynamic smem 92,160 B > 48 KB: one-time opt-in (attribute 8 = MAX_DYNAMIC_SHARED)
    static int smem_ready_p64 = 0;
    if (smem_ready_p64 == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_gemm_p64, 8, 92160, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_p64 = 1;
    }
    rc = launch(g_kernel_gemm_p64, gx, 1, 1, 512, 1, 1, 92160, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}
// P3 W4A4 prefill: the per-token activation quantizer (one block a token row),
// the block-scaled FP4 GEMM (128 weight rows x 64 tokens a block, 256 threads,
// dynamic smem 55,296 B) and the scalar reference kernel of the gate.
int32_t bi_a4_quantize(int64_t x, int64_t codes, int64_t scales, int64_t gs,
                       int64_t cols, int64_t tokens, int64_t fixed_g) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    bi_slot * s_x = resolve(x);
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_gs = resolve(gs);
    if (s_x == 0 || s_codes == 0 || s_scales == 0 || s_gs == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (cols <= 0 || cols % 128 != 0 || tokens <= 0 || tokens > 0x7fffffff) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_x->bytes < (bi_size_t) (tokens * cols * 4) ||
        s_codes->bytes < (bi_size_t) (tokens * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (tokens * groups) ||
        s_gs->bytes < (bi_size_t) (tokens * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t fixed_addr = 0;
    if (fixed_g != 0) {
        bi_slot * s_f = resolve(fixed_g);
        if (s_f == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (s_f->bytes < (bi_size_t) (tokens * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        fixed_addr = s_f->address;
    }
    int64_t x_addr = s_x->address;
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t gs_addr = s_gs->address;
    int i_cols = (int) cols;
    int i_tokens = (int) tokens;
    void * args[] = {&x_addr, &codes_addr, &scales_addr, &gs_addr,
                     &i_cols, &i_tokens, &fixed_addr};
    int rc = launch(g_kernel_a4_quant, (unsigned) tokens, 1, 1, 256, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_gemm_nvfp4_a4(int64_t wcodes, int64_t wscales, int64_t acodes, int64_t ascales,
                         int64_t gs, int64_t y, int64_t rows, int64_t cols, int64_t ts_bits,
                         int64_t tokens) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    bi_slot * s_wc = resolve(wcodes);
    bi_slot * s_ws = resolve(wscales);
    bi_slot * s_ac = resolve(acodes);
    bi_slot * s_as = resolve(ascales);
    bi_slot * s_gs = resolve(gs);
    bi_slot * s_y = resolve(y);
    if (s_wc == 0 || s_ws == 0 || s_ac == 0 || s_as == 0 || s_gs == 0 || s_y == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 128 != 0 || tokens <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_wc->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_ws->bytes < (bi_size_t) (rows * groups) ||
        s_ac->bytes < (bi_size_t) (tokens * (cols / 2)) ||
        s_as->bytes < (bi_size_t) (tokens * groups) ||
        s_gs->bytes < (bi_size_t) (tokens * 4) ||
        s_y->bytes < (bi_size_t) (tokens * rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t row_tiles = (rows + 127) / 128;
    int64_t tok_tiles = (tokens + 63) / 64;
    int64_t gx = row_tiles * tok_tiles;
    if (gx <= 0 || gx > 0x7fffffff) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t wc_addr = s_wc->address;
    int64_t ws_addr = s_ws->address;
    int64_t ac_addr = s_ac->address;
    int64_t as_addr = s_as->address;
    int64_t gs_addr = s_gs->address;
    int64_t y_addr = s_y->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_tokens = (int) tokens;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&wc_addr, &ws_addr, &ac_addr, &as_addr, &gs_addr, &y_addr,
                     &i_rows, &i_cols, &ts, &i_tokens};
    // dynamic smem 55,296 B > 48 KB: one-time opt-in (attribute 8 = MAX_DYNAMIC_SHARED)
    static int smem_ready_a4 = 0;
    if (smem_ready_a4 == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_gemm_a4, 8, 55296, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_a4 = 1;
    }
    int rc = launch(g_kernel_gemm_a4, (unsigned) gx, 1, 1, 256, 1, 1, 55296,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_a4_ref(int64_t wcodes, int64_t wscales, int64_t acodes, int64_t ascales,
                  int64_t gs, int64_t y, int64_t rows, int64_t cols, int64_t ts_bits,
                  int64_t tokens) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    bi_slot * s_wc = resolve(wcodes);
    bi_slot * s_ws = resolve(wscales);
    bi_slot * s_ac = resolve(acodes);
    bi_slot * s_as = resolve(ascales);
    bi_slot * s_gs = resolve(gs);
    bi_slot * s_y = resolve(y);
    if (s_wc == 0 || s_ws == 0 || s_ac == 0 || s_as == 0 || s_gs == 0 || s_y == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 128 != 0 || tokens <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_wc->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_ws->bytes < (bi_size_t) (rows * groups) ||
        s_ac->bytes < (bi_size_t) (tokens * (cols / 2)) ||
        s_as->bytes < (bi_size_t) (tokens * groups) ||
        s_gs->bytes < (bi_size_t) (tokens * 4) ||
        s_y->bytes < (bi_size_t) (tokens * rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t wc_addr = s_wc->address;
    int64_t ws_addr = s_ws->address;
    int64_t ac_addr = s_ac->address;
    int64_t as_addr = s_as->address;
    int64_t gs_addr = s_gs->address;
    int64_t y_addr = s_y->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_tokens = (int) tokens;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&wc_addr, &ws_addr, &ac_addr, &as_addr, &gs_addr, &y_addr,
                     &i_rows, &i_cols, &ts, &i_tokens};
    int rc = launch(g_kernel_a4_ref, (unsigned) tokens, 1, 1, 128, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}
static int64_t bi_w4_pick_ks(int64_t rows, int64_t cols, int64_t want) {
    int64_t tiles = (rows + 63) / 64;
    int64_t nchunk = ((cols / 16) + 15) / 16;
    const int64_t slots = 340;
    if (want >= 1) {
        if (want > nchunk) want = nchunk;
        return want;
    }
    static const int64_t cand[8] = {1, 2, 3, 4, 5, 6, 8, 10};
    int64_t best_ks = 1;
    int64_t best_cost = (tiles + slots - 1) / slots * (nchunk + 1);
    for (int c = 1; c < 8; c++) {
        int64_t ks = cand[c];
        if (ks > nchunk) break;
        int64_t cps = (nchunk + ks - 1) / ks;
        int64_t waves = (tiles * ks + slots - 1) / slots;
        int64_t cost = waves * (cps + 1);
        if (cost < best_cost) {
            best_cost = cost;
            best_ks = ks;
        }
    }
    return best_ks;
}

int32_t bi_gemm_nvfp4_w4a16(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                            int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                            int64_t rows, int64_t cols, int64_t ts_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    if (s_codes == 0 || s_scales == 0 || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t tiles = (rows + 63) / 64;
    int64_t want = 0;
    {
        const char * e = getenv("BLOOD_W4A16_KS");
        if (e != 0 && *e != 0) {
            want = strtoll(e, 0, 10);
        }
    }
    int64_t ks = bi_w4_pick_ks(rows, cols, want);
    int64_t partial_addr = 0;
    int64_t tickets_addr = 0;
    if (ks > 1) {
        bi_size_t pbytes = (bi_size_t) ks * (bi_size_t) rows * 16;
        if (g_w4_ws_bytes < pbytes) {
            if (g_w4_ws != 0) {
                cudaFree(g_w4_ws);
            }
            g_w4_ws = 0;
            g_w4_ws_bytes = 0;
            if (cudaMalloc(&g_w4_ws, pbytes) != 0) {
                return BI_ERR_REGISTRY_FULL;
            }
            g_w4_ws_bytes = pbytes;
        }
        bi_size_t tbytes = (bi_size_t) tiles * 4 + 16;
        if (g_w4_tk_bytes < tbytes) {
            if (g_w4_tk != 0) {
                cudaFree(g_w4_tk);
            }
            g_w4_tk = 0;
            g_w4_tk_bytes = 0;
            if (cudaMalloc(&g_w4_tk, tbytes) != 0) {
                return BI_ERR_REGISTRY_FULL;
            }
            g_w4_tk_bytes = tbytes;
        }
        // tickets back to zero on the stream: a stream memset (a memset node under
        // capture, so the 8.56 decode-graph capture stays legal -- a pageable host
        // source for cudaMemcpyAsync would fail capture). The kernels reset them too;
        // this covers a first use after a failed call or a fresh allocation.
        if (cudaMemsetAsync(g_w4_tk, 0, (bi_size_t) tiles * 4, stream()) != 0) {
            return BI_ERR_REGISTRY_FULL;
        }
        partial_addr = (int64_t) (intptr_t) g_w4_ws;
        tickets_addr = (int64_t) (intptr_t) g_w4_tk;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_ks = (int) ks;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    // 8.80b: ALL 16 kernel parameters go in args[] and extra = 0. cuLaunchKernel's
    // `extra` argument is a parameter-buffer pointer, NOT merged with kernelParams:
    // a 13-entry args[] plus 3 extras fails with CUDA_ERROR_INVALID_VALUE (Blood
    // cuda.Error tag 2) before any arm runs. Do not split them again.
    void * args[] = {&codes_addr, &scales_addr,
                     &xa0, &xa1, &xa2, &xa3,
                     &ya0, &ya1, &ya2, &ya3,
                     &i_rows, &i_cols, &ts,
                     &i_ks, &partial_addr, &tickets_addr};
    unsigned blocks = (unsigned) (tiles * ks);
    int rc = launch(g_kernel_gemm_w4a16, blocks, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The eight-lane W4A16 decode weight kernel (P4): eight decode lanes through one
// read of the weights. Same arithmetic and split-K protocol as bi_gemm_nvfp4_w4a16
// (8.80) with eight x/y pointers; `want` 0 = bi_w4_pick_ks auto, >= 1 = forced ks
// (the gate's arm; the engine passes 0). One persistent workspace, laid out
// partial[slice][lane][row] with 8 lanes (pbytes = ks * rows * 32).
static void * g_w8_ws = 0;
static bi_size_t g_w8_ws_bytes = 0;
static void * g_w8_tk = 0;
static bi_size_t g_w8_tk_bytes = 0;

int32_t bi_gemm_nvfp4_w8a16(int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                            int64_t d4, int64_t d5, int64_t d6, int64_t d7,
                            int64_t codes, int64_t scales,
                            int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                            int64_t x4, int64_t x5, int64_t x6, int64_t x7,
                            int64_t rows, int64_t cols, int64_t ts_bits, int64_t want) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x[8];
    bi_slot * s_d[8];
    int64_t xa[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    int64_t da[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    for (int b = 0; b < 8; b++) {
        s_x[b] = resolve(xa[b]);
        s_d[b] = resolve(da[b]);
        if (s_x[b] == 0 || s_d[b] == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
    }
    if (s_codes == 0 || s_scales == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 8; b++) {
        if (s_x[b]->bytes < (bi_size_t) (cols * 4) || s_d[b]->bytes < (bi_size_t) (rows * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t tiles = (rows + 63) / 64;
    int64_t ks = bi_w4_pick_ks(rows, cols, want);
    int64_t partial_addr = 0;
    int64_t tickets_addr = 0;
    if (ks > 1) {
        // partial[slice][lane][row]: 8 lanes x 4 B a row a slice
        bi_size_t pbytes = (bi_size_t) ks * (bi_size_t) rows * 32;
        if (g_w8_ws_bytes < pbytes) {
            if (g_w8_ws != 0) {
                cudaFree(g_w8_ws);
            }
            g_w8_ws = 0;
            g_w8_ws_bytes = 0;
            if (cudaMalloc(&g_w8_ws, pbytes) != 0) {
                return BI_ERR_REGISTRY_FULL;
            }
            g_w8_ws_bytes = pbytes;
        }
        bi_size_t tbytes = (bi_size_t) tiles * 4 + 16;
        if (g_w8_tk_bytes < tbytes) {
            if (g_w8_tk != 0) {
                cudaFree(g_w8_tk);
            }
            g_w8_tk = 0;
            g_w8_tk_bytes = 0;
            if (cudaMalloc(&g_w8_tk, tbytes) != 0) {
                return BI_ERR_REGISTRY_FULL;
            }
            g_w8_tk_bytes = tbytes;
        }
        if (cudaMemsetAsync(g_w8_tk, 0, (bi_size_t) tiles * 4, stream()) != 0) {
            return BI_ERR_REGISTRY_FULL;
        }
        partial_addr = (int64_t) (intptr_t) g_w8_ws;
        tickets_addr = (int64_t) (intptr_t) g_w8_tk;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xaddr[8];
    int64_t yaddr[8];
    for (int b = 0; b < 8; b++) {
        xaddr[b] = s_x[b]->address;
        yaddr[b] = s_d[b]->address;
    }
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_ks = (int) ks;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&codes_addr, &scales_addr,
                     &xaddr[0], &xaddr[1], &xaddr[2], &xaddr[3],
                     &xaddr[4], &xaddr[5], &xaddr[6], &xaddr[7],
                     &yaddr[0], &yaddr[1], &yaddr[2], &yaddr[3],
                     &yaddr[4], &yaddr[5], &yaddr[6], &yaddr[7],
                     &i_rows, &i_cols, &ts,
                     &i_ks, &partial_addr, &tickets_addr};
    unsigned blocks = (unsigned) (tiles * ks);
    int rc = launch(g_kernel_gemm_w8a16, blocks, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_gemm_nvfp4_k4t(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t codes,
                         int64_t scales, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                         int64_t rows, int64_t cols, int64_t ts_bits, int64_t rows_per,
                         int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    if (s_codes == 0 || s_scales == 0 || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    (void) rows_per;
    (void) warps_in;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    int64_t tm = 0;
    int32_t tm_rc = bi_tm_lookup(codes_addr, rows, cols, &tm);
    if (tm_rc != 0) {
        return tm_rc;
    }
    int64_t nchunk = ((cols / 16) + 15) / 16;
    bi_size_t ws = (bi_size_t) nchunk * 8 * 272 * 4;
    if (g_ws_bytes < ws) {
        if (g_xh_ws != 0) {
            cudaFree(g_xh_ws);
        }
        if (g_xl_ws != 0) {
            cudaFree(g_xl_ws);
        }
        g_xh_ws = 0;
        g_xl_ws = 0;
        g_ws_bytes = 0;
        if (cudaMalloc(&g_xh_ws, ws) != 0) {
            return BI_ERR_REGISTRY_FULL;
        }
        g_ws_bytes = ws;
    }
    int64_t xh_addr = (int64_t) (intptr_t) g_xh_ws;
    int i_live = 4;
    void * split_args[] = {&xa0, &xa1, &xa2, &xa3, &xa0, &xa0, &xa0, &xa0,
                           &xh_addr, &i_cols};
    int rc = launch(g_kernel_x_split8, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, (void *) stream(),
                    split_args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * args[] = {&tm, &xh_addr, &scales_addr,
                     &ya0, &ya1, &ya2, &ya3, &ya0, &ya0, &ya0, &ya0,
                     &i_rows, &i_cols, &ts, &i_live};
    unsigned blocks = (unsigned) ((rows + 63) / 64);
    rc = launch(g_kernel_gemm_tma, blocks, 1, 1, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// Eight positions through one pass, with the same arguments as `bi_gemv_nvfp4_k8m` so a caller can
// swap one identifier and compare: `d{j}[r] = dequant(row r) . x{j} * ts` for j in 0..7. The kernel
// keeps two rows in flight, so `rows_per` is rounded up to an even number here; eight warps at 96
// registers is two blocks a multiprocessor, and the leaner kernel leaves the outputs bit-identical.
int32_t bi_gemv_nvfp4_k8v(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4, int64_t d5,
                          int64_t d6, int64_t d7, int64_t codes, int64_t scales,
                          int64_t x0, int64_t x1, int64_t x2, int64_t x3, int64_t x4, int64_t x5,
                          int64_t x6, int64_t x7, int64_t rows, int64_t cols, int64_t ts_bits,
                          int64_t rows_per, int64_t warps_in) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_codes = resolve(codes);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_d0 = resolve(d0);
    bi_slot * s_d1 = resolve(d1);
    bi_slot * s_d2 = resolve(d2);
    bi_slot * s_d3 = resolve(d3);
    bi_slot * s_d4 = resolve(d4);
    bi_slot * s_d5 = resolve(d5);
    bi_slot * s_d6 = resolve(d6);
    bi_slot * s_d7 = resolve(d7);
    bi_slot * s_x0 = resolve(x0);
    bi_slot * s_x1 = resolve(x1);
    bi_slot * s_x2 = resolve(x2);
    bi_slot * s_x3 = resolve(x3);
    bi_slot * s_x4 = resolve(x4);
    bi_slot * s_x5 = resolve(x5);
    bi_slot * s_x6 = resolve(x6);
    bi_slot * s_x7 = resolve(x7);
    if (s_codes == 0 || s_scales == 0 || s_d0 == 0 || s_d1 == 0 || s_d2 == 0 || s_d3 == 0
        || s_d4 == 0 || s_d5 == 0 || s_d6 == 0 || s_d7 == 0
        || s_x0 == 0 || s_x1 == 0 || s_x2 == 0 || s_x3 == 0
        || s_x4 == 0 || s_x5 == 0 || s_x6 == 0 || s_x7 == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || rows > 2147483647LL || cols > 2147483647LL) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    if (s_codes->bytes < (bi_size_t) (rows * (cols / 2)) ||
        s_scales->bytes < (bi_size_t) (rows * groups)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_x0->bytes < (bi_size_t) (cols * 4) || s_x1->bytes < (bi_size_t) (cols * 4) ||
        s_x2->bytes < (bi_size_t) (cols * 4) || s_x3->bytes < (bi_size_t) (cols * 4) ||
        s_x4->bytes < (bi_size_t) (cols * 4) || s_x5->bytes < (bi_size_t) (cols * 4) ||
        s_x6->bytes < (bi_size_t) (cols * 4) || s_x7->bytes < (bi_size_t) (cols * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (s_d0->bytes < (bi_size_t) (rows * 4) || s_d1->bytes < (bi_size_t) (rows * 4) ||
        s_d2->bytes < (bi_size_t) (rows * 4) || s_d3->bytes < (bi_size_t) (rows * 4) ||
        s_d4->bytes < (bi_size_t) (rows * 4) || s_d5->bytes < (bi_size_t) (rows * 4) ||
        s_d6->bytes < (bi_size_t) (rows * 4) || s_d7->bytes < (bi_size_t) (rows * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t xa0 = s_x0->address;
    int64_t xa1 = s_x1->address;
    int64_t xa2 = s_x2->address;
    int64_t xa3 = s_x3->address;
    int64_t xa4 = s_x4->address;
    int64_t xa5 = s_x5->address;
    int64_t xa6 = s_x6->address;
    int64_t xa7 = s_x7->address;
    int64_t ya0 = s_d0->address;
    int64_t ya1 = s_d1->address;
    int64_t ya2 = s_d2->address;
    int64_t ya3 = s_d3->address;
    int64_t ya4 = s_d4->address;
    int64_t ya5 = s_d5->address;
    int64_t ya6 = s_d6->address;
    int64_t ya7 = s_d7->address;
    if (rows_per < 1) {
        rows_per = 16;
    }
    if (rows_per > 32) {
        rows_per = 32;               // the shared partial table is 32 rows deep
    }
    if ((rows_per & 1) != 0) {
        rows_per = rows_per + 1;      // the row loop takes them in pairs
    }
    int64_t warps = warps_in;
    if (warps < 1 || warps > 16) {
        warps = 8;
    }
    unsigned threads = (unsigned) (warps * 32);
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_rows_per = (int) rows_per;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    int64_t tiles = (rows + rows_per - 1) / rows_per;
    int64_t done = 0;
    while (done < tiles) {
        int64_t batch = tiles - done;
        if (batch > (int64_t) MAX_GRID) {
            batch = (int64_t) MAX_GRID;
        }
        int i_first = (int) (done * rows_per);
        void * args[] = {&codes_addr, &scales_addr,
                         &xa0, &xa1, &xa2, &xa3, &xa4, &xa5, &xa6, &xa7,
                         &ya0, &ya1, &ya2, &ya3, &ya4, &ya5, &ya6, &ya7,
                         &i_rows, &i_cols, &i_rows_per, &i_first, &ts};
        int rc = launch(g_kernel_gemv_nv4_k8v, (unsigned) batch, 1, 1, threads, 1, 1, 0,
                        (void *) stream(), args, 0);
        if (rc != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        done = done + batch;
    }
    return 0;
}

// Elementwise entry points. One block a wave over `n` values; a layer's norm is 6656 values, so a
// handful of blocks covers it and the launch costs more than the arithmetic.
// ------------------------------------------------------------------------------------------------

static int32_t bi_launch_smem(void * fn, unsigned blocks, unsigned threads, unsigned smem,
                              void ** args) {
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(fn, blocks, 1, 1, threads, 1, 1, smem, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

static int32_t bi_launch_elem(void * fn, unsigned blocks, unsigned threads, void ** args) {
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(fn, blocks, 1, 1, threads, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// `dst = src * (1 / sqrt(mean(src^2) + eps)) * w` for the centred norms; `w == 0` for a weightless one.
int32_t bi_elem_norm(int64_t dst, int64_t src, int64_t w, int64_t n, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_src = resolve(src);
    if (s_dst == 0 || s_src == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || s_src->bytes < (bi_size_t) (n * 4) || s_dst->bytes < (bi_size_t) (n * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t w_addr = 0;
    if (w != 0) {
        bi_slot * s_w = resolve(w);
        if (s_w == 0 || s_w->bytes < (bi_size_t) (n * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        w_addr = s_w->address;
    }
    int64_t src_addr = s_src->address;
    int64_t dst_addr = s_dst->address;
    int i_n = (int) n;
    float eps;
    memcpy(&eps, &eps_bits, sizeof(float));
    void * args[] = {&src_addr, &w_addr, &dst_addr, &i_n, &eps};
    // One block: the norm needs the whole vector's sum of squares before it writes anything.
    return bi_launch_elem(g_kernel_elem_norm, 1u, 1024u, args);
}

int32_t bi_elem_silu(int64_t dst, int64_t g, int64_t u, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst = resolve(dst);
    bi_slot * s_g = resolve(g);
    bi_slot * s_u = resolve(u);
    if (s_dst == 0 || s_g == 0 || s_u == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || s_g->bytes < (bi_size_t) (n * 4) || s_u->bytes < (bi_size_t) (n * 4)
        || s_dst->bytes < (bi_size_t) (n * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t dst_addr = s_dst->address;
    int64_t g_addr = s_g->address;
    int64_t u_addr = s_u->address;
    int i_n = (int) n;
    void * args[] = {&g_addr, &u_addr, &dst_addr, &i_n};
    return bi_launch_elem(g_kernel_elem_silu, 64u, 256u, args);
}

int32_t bi_elem_add(int64_t x, int64_t y, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_x = resolve(x);
    bi_slot * s_y = resolve(y);
    if (s_x == 0 || s_y == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || s_x->bytes < (bi_size_t) (n * 4) || s_y->bytes < (bi_size_t) (n * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_y->address;
    int i_n = (int) n;
    void * args[] = {&x_addr, &y_addr, &i_n};
    return bi_launch_elem(g_kernel_elem_add, 32u, 256u, args);
}

// --- the resident decode path's entry points ------------------------------------------------------
// Every one takes an f32 as its bit pattern, the ABI rule the rest of this shim follows: integer arguments
// are the one thing the Blood side cannot get subtly wrong.

static int32_t res_size(int64_t handle, bi_slot ** slot, int64_t need) {
    if (handle == 0) {
        *slot = 0;
        return 0;
    }
    *slot = resolve(handle);
    if (*slot == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (need > 0 && (*slot)->bytes < (bi_size_t) need) {
        return BI_ERR_SIZE_MISMATCH;
    }
    return 0;
}

// s30 (BLOOD_EMBD_GPU): dequantises `n` token rows of an NVFP4 tensor on the card into `out`
// (`n * k` f32, row j at `j * k`). `stage` holds the blob uploaded with bi_copy_h2d_bytes_at_async:
// the `n` rows' E2M1 code bytes at offset 0 (`n * k/2` bytes), then the `n` rows' untiled UE4M3 scale
// bytes at `scales_off` (`n * k/16` bytes, row-major per token -- the same bytes embd_row_scales
// extracts on the host). The kernel reproduces pack.dequant's arithmetic bit for bit; see
// BI_EMBD_SRC. `ts_bits` is the tensor scale as the f32's bit pattern.
int32_t bi_embd_dequant(int64_t out, int64_t stage, int64_t n, int64_t k,
                        int64_t scales_off, int64_t ts_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || n > bi_rows_max() || k <= 0 || (k & 31) != 0 || scales_off < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * so = 0;
    bi_slot * ss = 0;
    int32_t rc = res_size(out, &so, n * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(stage, &ss, scales_off + n * (k >> 4));
    if (rc != 0) {
        return rc;
    }
    if (scales_off < n * (k >> 1)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t o_addr = so->address;
    int64_t s_addr = ss->address;
    int64_t i_n = n, i_k = k, i_so = scales_off;
    float ts;
    int64_t tb = ts_bits;
    memcpy(&ts, &tb, sizeof(float));
    void * args[] = {&o_addr, &s_addr, &i_n, &i_k, &i_so, &ts};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_embd_dequant, (unsigned) n, 1, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// `dst = src * (1/sqrt(mean(src^2) + eps)) * w[woff ..]`, `w` handle 0 for a weightless norm.
int32_t bi_res_norm(int64_t dst, int64_t src, int64_t w, int64_t woff, int64_t n, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst;
    bi_slot * s_src;
    bi_slot * s_w;
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(dst, &s_dst, n * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(src, &s_src, n * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(w, &s_w, (woff + n) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t src_addr = s_src->address;
    int64_t w_addr = s_w == 0 ? 0 : s_w->address;
    int64_t dst_addr = s_dst->address;
    int i_n = (int) n;
    float eps;
    memcpy(&eps, &eps_bits, sizeof(float));
    void * args[] = {&src_addr, &w_addr, &dst_addr, &woff, &i_n, &eps};
    return bi_launch_elem(g_kernel_res_norm, 1u, 1024u, args);
}

// The four lanes' res_norm in one launch (blockIdx.z is the lane): the same single-block,
// 1024-thread reduction per lane, so the outputs are bit-identical to four `bi_res_norm` calls.
int32_t bi_res_norm4(int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                     int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                     int64_t w0, int64_t w1, int64_t w2, int64_t w3,
                     int64_t woff, int64_t n, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s_d0; bi_slot * s_d1; bi_slot * s_d2; bi_slot * s_d3;
    bi_slot * s_s0; bi_slot * s_s1; bi_slot * s_s2; bi_slot * s_s3;
    bi_slot * s_w0; bi_slot * s_w1; bi_slot * s_w2; bi_slot * s_w3;
    int32_t rc = res_size(d0, &s_d0, n * 4);
    if (rc != 0) return rc;
    rc = res_size(d1, &s_d1, n * 4);
    if (rc != 0) return rc;
    rc = res_size(d2, &s_d2, n * 4);
    if (rc != 0) return rc;
    rc = res_size(d3, &s_d3, n * 4);
    if (rc != 0) return rc;
    rc = res_size(s0, &s_s0, n * 4);
    if (rc != 0) return rc;
    rc = res_size(s1, &s_s1, n * 4);
    if (rc != 0) return rc;
    rc = res_size(s2, &s_s2, n * 4);
    if (rc != 0) return rc;
    rc = res_size(s3, &s_s3, n * 4);
    if (rc != 0) return rc;
    if (w0 != 0) { rc = res_size(w0, &s_w0, (woff + n) * 4); if (rc != 0) return rc; } else s_w0 = 0;
    if (w1 != 0) { rc = res_size(w1, &s_w1, (woff + n) * 4); if (rc != 0) return rc; } else s_w1 = 0;
    if (w2 != 0) { rc = res_size(w2, &s_w2, (woff + n) * 4); if (rc != 0) return rc; } else s_w2 = 0;
    if (w3 != 0) { rc = res_size(w3, &s_w3, (woff + n) * 4); if (rc != 0) return rc; } else s_w3 = 0;
    int64_t sa0 = s_s0->address, sa1 = s_s1->address, sa2 = s_s2->address, sa3 = s_s3->address;
    int64_t wa0 = s_w0 == 0 ? 0 : s_w0->address;
    int64_t wa1 = s_w1 == 0 ? 0 : s_w1->address;
    int64_t wa2 = s_w2 == 0 ? 0 : s_w2->address;
    int64_t wa3 = s_w3 == 0 ? 0 : s_w3->address;
    int64_t da0 = s_d0->address, da1 = s_d1->address, da2 = s_d2->address, da3 = s_d3->address;
    int i_n = (int) n;
    float eps;
    memcpy(&eps, &eps_bits, sizeof(float));
    void * args[] = {&sa0, &sa1, &sa2, &sa3, &wa0, &wa1, &wa2, &wa3,
                     &da0, &da1, &da2, &da3, &woff, &i_n, &eps};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_res_norm4, 1, 1, 4, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The four-lane elementwise launches (PERFORMANCE.md 8.35): grid.x is the single-lane kernel's
// own grid, gridDim.z is the lane, so each lane's mapping and arithmetic are its own call's.

int32_t bi_elem_add4(int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                     int64_t y0, int64_t y1, int64_t y2, int64_t y3, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t xa[4];
    int64_t ya[4];
    int64_t xs[4] = {x0, x1, x2, x3};
    int64_t ys[4] = {y0, y1, y2, y3};
    for (int i = 0; i < 4; ++i) {
        int32_t rc = res_size(xs[i], &s, n * 4);
        if (rc != 0) return rc;
        xa[i] = s->address;
        rc = res_size(ys[i], &s, n * 4);
        if (rc != 0) return rc;
        ya[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&xa[0], &xa[1], &xa[2], &xa[3], &ya[0], &ya[1], &ya[2], &ya[3], &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_elem_add4, 32, 1, 4, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_elem_silu4(int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                      int64_t g0, int64_t g1, int64_t g2, int64_t g3,
                      int64_t u0, int64_t u1, int64_t u2, int64_t u3, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t da[4];
    int64_t ga[4];
    int64_t ua[4];
    int64_t ds[4] = {d0, d1, d2, d3};
    int64_t gs[4] = {g0, g1, g2, g3};
    int64_t us[4] = {u0, u1, u2, u3};
    for (int i = 0; i < 4; ++i) {
        int32_t rc = res_size(ds[i], &s, n * 4);
        if (rc != 0) return rc;
        da[i] = s->address;
        rc = res_size(gs[i], &s, n * 4);
        if (rc != 0) return rc;
        ga[i] = s->address;
        rc = res_size(us[i], &s, n * 4);
        if (rc != 0) return rc;
        ua[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&ga[0], &ga[1], &ga[2], &ga[3], &ua[0], &ua[1], &ua[2], &ua[3],
                     &da[0], &da[1], &da[2], &da[3], &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_elem_silu4, 64, 1, 4, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_gate4(int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                     int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                     int64_t goff, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t oa[4];
    int64_t sa[4];
    int64_t os[4] = {o0, o1, o2, o3};
    int64_t ss[4] = {s0, s1, s2, s3};
    for (int i = 0; i < 4; ++i) {
        int32_t rc = res_size(os[i], &s, n * 4);
        if (rc != 0) return rc;
        oa[i] = s->address;
        rc = res_size(ss[i], &s, (goff + n) * 4);
        if (rc != 0) return rc;
        sa[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&oa[0], &oa[1], &oa[2], &oa[3], &sa[0], &sa[1], &sa[2], &sa[3],
                     &goff, &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_res_gate4, 32, 1, 4, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_copy4(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t doff,
                     int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t soff, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t da[4];
    int64_t sa[4];
    int64_t ds[4] = {d0, d1, d2, d3};
    int64_t ss[4] = {s0, s1, s2, s3};
    for (int i = 0; i < 4; ++i) {
        int32_t rc = res_size(ds[i], &s, (doff + n) * 4);
        if (rc != 0) return rc;
        da[i] = s->address;
        rc = res_size(ss[i], &s, (soff + n) * 4);
        if (rc != 0) return rc;
        sa[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&da[0], &da[1], &da[2], &da[3], &doff,
                     &sa[0], &sa[1], &sa[2], &sa[3], &soff, &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_res_copy4, 32, 1, 4, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_qk4(int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                   int64_t k0, int64_t k1, int64_t k2, int64_t k3,
                   int64_t src0, int64_t src1, int64_t src2, int64_t src3, int64_t koff,
                   int64_t qscale_bits,
                   int64_t cos0, int64_t cos1, int64_t cos2, int64_t cos3,
                   int64_t sin0, int64_t sin1, int64_t sin2, int64_t sin3,
                   int64_t dim, int64_t nq, int64_t nk, int64_t rope, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (dim <= 0 || nq <= 0 || nk < 0 || dim % 2 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t qa[4];
    int64_t ka[4];
    int64_t ra[4];
    int64_t ca[4];
    int64_t na[4];
    int64_t qs[4] = {q0, q1, q2, q3};
    int64_t ks[4] = {k0, k1, k2, k3};
    int64_t rs[4] = {src0, src1, src2, src3};
    int64_t cs[4] = {cos0, cos1, cos2, cos3};
    int64_t ns[4] = {sin0, sin1, sin2, sin3};
    for (int i = 0; i < 4; ++i) {
        int32_t rc = res_size(qs[i], &s, nq * dim * 4);
        if (rc != 0) return rc;
        qa[i] = s->address;
        rc = res_size(ks[i], &s, nk * dim * 4);
        if (rc != 0) return rc;
        ka[i] = s->address;
        rc = res_size(rs[i], &s, (koff + nk * dim) * 4);
        if (rc != 0) return rc;
        ra[i] = s->address;
        rc = res_size(cs[i], &s, (dim / 2) * 4);
        if (rc != 0) return rc;
        ca[i] = s->address;
        rc = res_size(ns[i], &s, (dim / 2) * 4);
        if (rc != 0) return rc;
        na[i] = s->address;
    }
    int i_dim = (int) dim;
    int i_nq = (int) nq;
    int i_nk = (int) nk;
    int i_rope = (int) rope;
    float qscale;
    memcpy(&qscale, &qscale_bits, sizeof(float));
    float eps;
    memcpy(&eps, &eps_bits, sizeof(float));
    void * args[] = {&qa[0], &qa[1], &qa[2], &qa[3], &ka[0], &ka[1], &ka[2], &ka[3],
                     &ra[0], &ra[1], &ra[2], &ra[3], &koff, &qscale,
                     &ca[0], &ca[1], &ca[2], &ca[3], &na[0], &na[1], &na[2], &na[3],
                     &i_dim, &i_nq, &i_nk, &i_rope, &eps};
    unsigned blocks = (unsigned) (nq + nk);
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_res_qk4, blocks, 1, 4, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}


// The eight-position elementwise launches (PERFORMANCE.md 8.69): grid.x is the single-position
// kernel's own grid, gridDim.z is the position, so each position's mapping and arithmetic are its
// own call's and the eight single-position launches become one.

int32_t bi_res_norm8(int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                     int64_t d4, int64_t d5, int64_t d6, int64_t d7,
                     int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                     int64_t s4, int64_t s5, int64_t s6, int64_t s7,
                     int64_t w0, int64_t w1, int64_t w2, int64_t w3,
                     int64_t w4, int64_t w5, int64_t w6, int64_t w7,
                     int64_t woff, int64_t n, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t da[8], sa[8], wa[8];
    int64_t ds[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    int64_t ss[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    int64_t ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    for (int i = 0; i < 8; ++i) {
        int32_t rc = res_size(ds[i], &s, n * 4);
        if (rc != 0) return rc;
        da[i] = s->address;
        rc = res_size(ss[i], &s, n * 4);
        if (rc != 0) return rc;
        sa[i] = s->address;
        if (ws[i] != 0) {
            rc = res_size(ws[i], &s, (woff + n) * 4);
            if (rc != 0) return rc;
            wa[i] = s->address;
        } else {
            wa[i] = 0;
        }
    }
    int i_n = (int) n;
    float eps;
    memcpy(&eps, &eps_bits, sizeof(float));
    void * args[] = {&sa[0], &sa[1], &sa[2], &sa[3], &sa[4], &sa[5], &sa[6], &sa[7],
                     &wa[0], &wa[1], &wa[2], &wa[3], &wa[4], &wa[5], &wa[6], &wa[7],
                     &da[0], &da[1], &da[2], &da[3], &da[4], &da[5], &da[6], &da[7],
                     &woff, &i_n, &eps};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_res_norm8, 1, 1, 8, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_elem_add8(int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                     int64_t x4, int64_t x5, int64_t x6, int64_t x7,
                     int64_t y0, int64_t y1, int64_t y2, int64_t y3,
                     int64_t y4, int64_t y5, int64_t y6, int64_t y7, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t xa[8], ya[8];
    int64_t xs[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    int64_t ys[8] = {y0, y1, y2, y3, y4, y5, y6, y7};
    for (int i = 0; i < 8; ++i) {
        int32_t rc = res_size(xs[i], &s, n * 4);
        if (rc != 0) return rc;
        xa[i] = s->address;
        rc = res_size(ys[i], &s, n * 4);
        if (rc != 0) return rc;
        ya[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&xa[0], &xa[1], &xa[2], &xa[3], &xa[4], &xa[5], &xa[6], &xa[7],
                     &ya[0], &ya[1], &ya[2], &ya[3], &ya[4], &ya[5], &ya[6], &ya[7], &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_elem_add8, 32, 1, 8, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_elem_silu8(int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                      int64_t d4, int64_t d5, int64_t d6, int64_t d7,
                      int64_t g0, int64_t g1, int64_t g2, int64_t g3,
                      int64_t g4, int64_t g5, int64_t g6, int64_t g7,
                      int64_t u0, int64_t u1, int64_t u2, int64_t u3,
                      int64_t u4, int64_t u5, int64_t u6, int64_t u7, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t da[8], ga[8], ua[8];
    int64_t ds[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    int64_t gs[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
    int64_t us[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
    for (int i = 0; i < 8; ++i) {
        int32_t rc = res_size(ds[i], &s, n * 4);
        if (rc != 0) return rc;
        da[i] = s->address;
        rc = res_size(gs[i], &s, n * 4);
        if (rc != 0) return rc;
        ga[i] = s->address;
        rc = res_size(us[i], &s, n * 4);
        if (rc != 0) return rc;
        ua[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&ga[0], &ga[1], &ga[2], &ga[3], &ga[4], &ga[5], &ga[6], &ga[7],
                     &ua[0], &ua[1], &ua[2], &ua[3], &ua[4], &ua[5], &ua[6], &ua[7],
                     &da[0], &da[1], &da[2], &da[3], &da[4], &da[5], &da[6], &da[7], &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_elem_silu8, 64, 1, 8, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_gate8(int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                      int64_t o4, int64_t o5, int64_t o6, int64_t o7,
                      int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                      int64_t s4, int64_t s5, int64_t s6, int64_t s7,
                      int64_t goff, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t oa[8], sa[8];
    int64_t os[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
    int64_t ss[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    for (int i = 0; i < 8; ++i) {
        int32_t rc = res_size(os[i], &s, n * 4);
        if (rc != 0) return rc;
        oa[i] = s->address;
        rc = res_size(ss[i], &s, (goff + n) * 4);
        if (rc != 0) return rc;
        sa[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&oa[0], &oa[1], &oa[2], &oa[3], &oa[4], &oa[5], &oa[6], &oa[7],
                     &sa[0], &sa[1], &sa[2], &sa[3], &sa[4], &sa[5], &sa[6], &sa[7],
                     &goff, &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_res_gate8, 32, 1, 8, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_copy8(int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                      int64_t d4, int64_t d5, int64_t d6, int64_t d7, int64_t doff,
                      int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                      int64_t s4, int64_t s5, int64_t s6, int64_t s7,
                      int64_t soff, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t da[8], sa[8];
    int64_t ds[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    int64_t ss[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    for (int i = 0; i < 8; ++i) {
        int32_t rc = res_size(ds[i], &s, (doff + n) * 4);
        if (rc != 0) return rc;
        da[i] = s->address;
        rc = res_size(ss[i], &s, (soff + n) * 4);
        if (rc != 0) return rc;
        sa[i] = s->address;
    }
    int i_n = (int) n;
    void * args[] = {&da[0], &da[1], &da[2], &da[3], &da[4], &da[5], &da[6], &da[7], &doff,
                     &sa[0], &sa[1], &sa[2], &sa[3], &sa[4], &sa[5], &sa[6], &sa[7], &soff, &i_n};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_res_copy8, 32, 1, 8, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_qk8(int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                    int64_t q4, int64_t q5, int64_t q6, int64_t q7,
                    int64_t k0, int64_t k1, int64_t k2, int64_t k3,
                    int64_t k4, int64_t k5, int64_t k6, int64_t k7,
                    int64_t src0, int64_t src1, int64_t src2, int64_t src3,
                    int64_t src4, int64_t src5, int64_t src6, int64_t src7, int64_t koff,
                    int64_t qscale_bits,
                    int64_t cos0, int64_t cos1, int64_t cos2, int64_t cos3,
                    int64_t cos4, int64_t cos5, int64_t cos6, int64_t cos7,
                    int64_t sin0, int64_t sin1, int64_t sin2, int64_t sin3,
                    int64_t sin4, int64_t sin5, int64_t sin6, int64_t sin7,
                    int64_t dim, int64_t nq, int64_t nk, int64_t rope, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (dim <= 0 || nq <= 0 || nk < 0 || dim % 2 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t qa[8], ka[8], ra[8], ca[8], na[8];
    int64_t qs[8] = {q0, q1, q2, q3, q4, q5, q6, q7};
    int64_t ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    int64_t rs[8] = {src0, src1, src2, src3, src4, src5, src6, src7};
    int64_t cs[8] = {cos0, cos1, cos2, cos3, cos4, cos5, cos6, cos7};
    int64_t ns[8] = {sin0, sin1, sin2, sin3, sin4, sin5, sin6, sin7};
    for (int i = 0; i < 8; ++i) {
        int32_t rc = res_size(qs[i], &s, nq * dim * 4);
        if (rc != 0) return rc;
        qa[i] = s->address;
        rc = res_size(ks[i], &s, nk * dim * 4);
        if (rc != 0) return rc;
        ka[i] = s->address;
        rc = res_size(rs[i], &s, (koff + nk * dim) * 4);
        if (rc != 0) return rc;
        ra[i] = s->address;
        rc = res_size(cs[i], &s, (dim / 2) * 4);
        if (rc != 0) return rc;
        ca[i] = s->address;
        rc = res_size(ns[i], &s, (dim / 2) * 4);
        if (rc != 0) return rc;
        na[i] = s->address;
    }
    int i_dim = (int) dim;
    int i_nq = (int) nq;
    int i_nk = (int) nk;
    int i_rope = (int) rope;
    float qscale;
    memcpy(&qscale, &qscale_bits, sizeof(float));
    float eps;
    memcpy(&eps, &eps_bits, sizeof(float));
    void * args[] = {&qa[0], &qa[1], &qa[2], &qa[3], &qa[4], &qa[5], &qa[6], &qa[7],
                     &ka[0], &ka[1], &ka[2], &ka[3], &ka[4], &ka[5], &ka[6], &ka[7],
                     &ra[0], &ra[1], &ra[2], &ra[3], &ra[4], &ra[5], &ra[6], &ra[7], &koff, &qscale,
                     &ca[0], &ca[1], &ca[2], &ca[3], &ca[4], &ca[5], &ca[6], &ca[7],
                     &na[0], &na[1], &na[2], &na[3], &na[4], &na[5], &na[6], &na[7],
                     &i_dim, &i_nq, &i_nk, &i_rope, &eps};
    unsigned blocks = (unsigned) (nq + nk);
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_res_qk8, blocks, 1, 8, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// One block a head: `nq` query heads then `nk` key heads, normed, the queries scaled, both rotated when
// `rope` is set.
int32_t bi_res_qk(int64_t q, int64_t k, int64_t src, int64_t koff, int64_t qscale_bits, int64_t cos,
                  int64_t sin, int64_t dim, int64_t nq, int64_t nk, int64_t rope, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_q;
    bi_slot * s_k;
    bi_slot * s_src;
    bi_slot * s_cos;
    bi_slot * s_sin;
    if (dim <= 0 || nq <= 0 || nk < 0 || dim % 2 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(q, &s_q, nq * dim * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(k, &s_k, nk * dim * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(src, &s_src, (koff + nk * dim) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(cos, &s_cos, (dim / 2) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(sin, &s_sin, (dim / 2) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t q_addr = s_q->address;
    int64_t k_addr = s_k->address;
    int64_t src_addr = s_src->address;
    int64_t cos_addr = s_cos->address;
    int64_t sin_addr = s_sin->address;
    int i_dim = (int) dim;
    int i_nq = (int) nq;
    int i_nk = (int) nk;
    int i_rope = (int) rope;
    float qscale;
    memcpy(&qscale, &qscale_bits, sizeof(float));
    float eps;
    memcpy(&eps, &eps_bits, sizeof(float));
    void * args[] = {&q_addr, &k_addr, &src_addr, &koff, &qscale, &cos_addr, &sin_addr,
                     &i_dim, &i_nq, &i_nk, &i_rope, &eps};
    unsigned blocks = (unsigned) (nq + nk);
    return bi_launch_elem(g_kernel_res_qk, blocks, 128u, args);
}

// `out[i] *= sigmoid(src[goff + i])`.
int32_t bi_res_gate(int64_t out, int64_t src, int64_t goff, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_out;
    bi_slot * s_src;
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(out, &s_out, n * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(src, &s_src, (goff + n) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t out_addr = s_out->address;
    int64_t src_addr = s_src->address;
    int i_n = (int) n;
    void * args[] = {&out_addr, &src_addr, &goff, &i_n};
    return bi_launch_elem(g_kernel_res_gate, 32u, 256u, args);
}

// `dst[doff + i] = src[soff + i]`.
int32_t bi_res_copy(int64_t dst, int64_t doff, int64_t src, int64_t soff, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst;
    bi_slot * s_src;
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(dst, &s_dst, (doff + n) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(src, &s_src, (soff + n) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t dst_addr = s_dst->address;
    int64_t src_addr = s_src->address;
    int i_n = (int) n;
    void * args[] = {&dst_addr, &doff, &src_addr, &soff, &i_n};
    return bi_launch_elem(g_kernel_res_copy, 32u, 256u, args);
}

// One LoRA projection, fused: `y[yoff + r] += scale * B (gate * A x)`.
int32_t bi_res_lora(int64_t y, int64_t x, int64_t a, int64_t b, int64_t gate, int64_t goff,
                    int64_t k, int64_t rank, int64_t out, int64_t yoff, int64_t scale_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_y;
    bi_slot * s_x;
    bi_slot * s_a;
    bi_slot * s_b;
    bi_slot * s_gate;
    if (k <= 0 || rank <= 0 || rank > 32 || out <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(y, &s_y, (yoff + out) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(x, &s_x, k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(a, &s_a, rank * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(b, &s_b, out * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(gate, &s_gate, (goff + rank) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t y_addr = s_y->address;
    int64_t x_addr = s_x->address;
    int64_t a_addr = s_a->address;
    int64_t b_addr = s_b->address;
    int64_t gate_addr = s_gate->address;
    int i_k = (int) k;
    int i_rank = (int) rank;
    int i_out = (int) out;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(float));
    void * args[] = {&y_addr, &x_addr, &a_addr, &b_addr, &gate_addr, &goff, &i_k, &i_rank, &i_out,
                     &yoff, &scale};
    return bi_launch_elem(g_kernel_res_lora, 1u, (unsigned) (32 * rank), args);
}

// A group of LoRA projections in one launch each for the two halves of the pair.
int32_t bi_res_lora_a3(int64_t h, int64_t x, int64_t a0, int64_t a1, int64_t a2, int64_t gate,
                       int64_t goff, int64_t k, int64_t rank) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_h;
    bi_slot * s_x;
    bi_slot * s_a0;
    bi_slot * s_a1;
    bi_slot * s_a2;
    bi_slot * s_gate;
    if (k <= 0 || rank <= 0 || rank > 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(h, &s_h, 3 * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(x, &s_x, k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(a0, &s_a0, rank * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(a1, &s_a1, rank * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(a2, &s_a2, rank * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(gate, &s_gate, (goff + 3 * rank) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t h_addr = s_h->address;
    int64_t x_addr = s_x->address;
    int64_t a0_addr = s_a0->address;
    int64_t a1_addr = s_a1->address;
    int64_t a2_addr = s_a2->address;
    int64_t gate_addr = s_gate->address;
    int i_k = (int) k;
    int i_rank = (int) rank;
    void * args[] = {&h_addr, &x_addr, &a0_addr, &a1_addr, &a2_addr, &gate_addr, &goff, &i_k, &i_rank};
    return bi_launch_elem(g_kernel_res_lora_a3, (unsigned) (3 * rank), 256u, args);
}

int32_t bi_res_lora_b3(int64_t y, int64_t h, int64_t b0, int64_t b1, int64_t b2, int64_t rank,
                       int64_t out0, int64_t out1, int64_t out2, int64_t yoff0, int64_t yoff1,
                       int64_t yoff2, int64_t scale_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_y;
    bi_slot * s_h;
    bi_slot * s_b0;
    bi_slot * s_b1;
    bi_slot * s_b2;
    if (rank <= 0 || rank > 32 || out0 <= 0 || out1 <= 0 || out2 <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t widest = out0 > out1 ? out0 : out1;
    if (out2 > widest) {
        widest = out2;
    }
    int32_t rc = res_size(y, &s_y, (yoff0 + out0) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(h, &s_h, 3 * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(b0, &s_b0, out0 * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(b1, &s_b1, out1 * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(b2, &s_b2, out2 * rank * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t y_addr = s_y->address;
    int64_t h_addr = s_h->address;
    int64_t b0_addr = s_b0->address;
    int64_t b1_addr = s_b1->address;
    int64_t b2_addr = s_b2->address;
    int i_rank = (int) rank;
    int i_out0 = (int) out0;
    int i_out1 = (int) out1;
    int i_out2 = (int) out2;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(float));
    int64_t per = (widest + 255) / 256;
    if (per > (int64_t) MAX_GRID) {
        per = (int64_t) MAX_GRID;
    }
    int i_per = (int) per;
    void * args[] = {&y_addr, &h_addr, &b0_addr, &b1_addr, &b2_addr, &i_rank, &i_out0, &i_out1,
                     &i_out2, &yoff0, &yoff1, &yoff2, &i_per, &scale};
    return bi_launch_elem(g_kernel_res_lora_b3, (unsigned) (3 * per), 256u, args);
}

int32_t bi_res_lora_a2(int64_t h, int64_t x, int64_t a0, int64_t a1, int64_t gate, int64_t goff,
                       int64_t k, int64_t rank) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_h;
    bi_slot * s_x;
    bi_slot * s_a0;
    bi_slot * s_a1;
    bi_slot * s_gate;
    if (k <= 0 || rank <= 0 || rank > 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(h, &s_h, 2 * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(x, &s_x, k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(a0, &s_a0, rank * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(a1, &s_a1, rank * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(gate, &s_gate, (goff + 2 * rank) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t h_addr = s_h->address;
    int64_t x_addr = s_x->address;
    int64_t a0_addr = s_a0->address;
    int64_t a1_addr = s_a1->address;
    int64_t gate_addr = s_gate->address;
    int i_k = (int) k;
    int i_rank = (int) rank;
    void * args[] = {&h_addr, &x_addr, &a0_addr, &a1_addr, &gate_addr, &goff, &i_k, &i_rank};
    return bi_launch_elem(g_kernel_res_lora_a2, (unsigned) (2 * rank), 256u, args);
}

int32_t bi_res_lora_b2(int64_t y0, int64_t y1, int64_t h, int64_t b0, int64_t b1, int64_t rank,
                       int64_t out, int64_t yoff, int64_t scale_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_y0;
    bi_slot * s_y1;
    bi_slot * s_h;
    bi_slot * s_b0;
    bi_slot * s_b1;
    if (rank <= 0 || rank > 32 || out <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(y0, &s_y0, (yoff + out) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(y1, &s_y1, (yoff + out) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(h, &s_h, 2 * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(b0, &s_b0, out * rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(b1, &s_b1, out * rank * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t y0_addr = s_y0->address;
    int64_t y1_addr = s_y1->address;
    int64_t h_addr = s_h->address;
    int64_t b0_addr = s_b0->address;
    int64_t b1_addr = s_b1->address;
    int i_rank = (int) rank;
    int i_out = (int) out;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(float));
    int64_t per = (out + 255) / 256;
    if (per > (int64_t) MAX_GRID) {
        per = (int64_t) MAX_GRID;
    }
    int i_per = (int) per;
    void * args[] = {&y0_addr, &y1_addr, &h_addr, &b0_addr, &b1_addr, &i_rank, &i_out, &i_per, &yoff,
                     &scale};
    return bi_launch_elem(g_kernel_res_lora_b2, (unsigned) (2 * per), 256u, args);
}

int32_t bi_res_lora_a(int64_t h, int64_t x, int64_t a, int64_t gate, int64_t goff, int64_t k,
                      int64_t rank) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_h;
    bi_slot * s_x;
    bi_slot * s_a;
    bi_slot * s_gate;
    if (k <= 0 || rank <= 0 || rank > 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(h, &s_h, rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(x, &s_x, k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(a, &s_a, rank * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(gate, &s_gate, (goff + rank) * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t h_addr = s_h->address;
    int64_t x_addr = s_x->address;
    int64_t a_addr = s_a->address;
    int64_t gate_addr = s_gate->address;
    int i_k = (int) k;
    int i_rank = (int) rank;
    void * args[] = {&h_addr, &x_addr, &a_addr, &gate_addr, &goff, &i_k, &i_rank};
    return bi_launch_elem(g_kernel_res_lora_a, (unsigned) rank, 256u, args);
}

int32_t bi_res_lora_b(int64_t y, int64_t h, int64_t b, int64_t rank, int64_t out, int64_t yoff,
                      int64_t scale_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_y;
    bi_slot * s_h;
    bi_slot * s_b;
    if (rank <= 0 || rank > 32 || out <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(y, &s_y, (yoff + out) * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(h, &s_h, rank * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(b, &s_b, out * rank * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t y_addr = s_y->address;
    int64_t h_addr = s_h->address;
    int64_t b_addr = s_b->address;
    int i_rank = (int) rank;
    int i_out = (int) out;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(float));
    void * args[] = {&y_addr, &h_addr, &b_addr, &i_rank, &i_out, &yoff, &scale};
    unsigned blocks = (unsigned) ((out + 255) / 256);
    if (blocks > MAX_GRID) blocks = MAX_GRID;
    return bi_launch_elem(g_kernel_res_lora_b, blocks, 256u, args);
}


// --- the LoRA pair's four-lane entries (8.53) ------------------------------------------------------
// The four lanes' calls to the group above, one launch each: the lane is blockIdx.x and
// blockIdx.y carries the single-lane kernel's own grid. The size checks are the separate
// calls' own, applied to every lane's buffers; the shared weight matrices are checked once.
static int32_t lora_launch2(void * fn, unsigned gy, void ** args) {
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(fn, 4, gy, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// Resolves `n` lane handles with a `bytes` minimum, writing their addresses; 0 on success.
static int32_t lora_addrs(const int64_t * handles, int64_t * addrs, int n, int64_t bytes) {
    for (int b = 0; b < n; b++) {
        bi_slot * t;
        int32_t rc = res_size(handles[b], &t, bytes);
        if (rc != 0) {
            return rc;
        }
        addrs[b] = t->address;
    }
    return 0;
}

int32_t bi_res_lora_a3_l4(int64_t h0, int64_t h1, int64_t h2, int64_t h3,
                           int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                           int64_t a0, int64_t a1, int64_t a2,
                           int64_t gate0, int64_t gate1, int64_t gate2, int64_t gate3,
                           int64_t goff, int64_t k, int64_t rank) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (k <= 0 || rank <= 0 || rank > 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t hs[4] = {h0, h1, h2, h3};
    int64_t xs[4] = {x0, x1, x2, x3};
    int64_t gs[4] = {gate0, gate1, gate2, gate3};
    int64_t ha[4];
    int64_t xa[4];
    int64_t ga[4];
    int64_t wa[3];
    int64_t ws[3] = {a0, a1, a2};
    int32_t rc = lora_addrs(hs, ha, 4, 3 * rank * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(xs, xa, 4, k * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(gs, ga, 4, (goff + 3 * rank) * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(ws, wa, 3, rank * k * 4);
    if (rc != 0) return rc;
    int i_k = (int) k;
    int i_rank = (int) rank;
    void * args[] = {&ha[0], &ha[1], &ha[2], &ha[3],
                      &xa[0], &xa[1], &xa[2], &xa[3],
                      &wa[0], &wa[1], &wa[2],
                      &ga[0], &ga[1], &ga[2], &ga[3],
                      &goff, &i_k, &i_rank};
    return lora_launch2(g_kernel_res_lora_a3_l4, (unsigned) (3 * rank), args);
}

int32_t bi_res_lora_b3_l4(int64_t y0, int64_t y1, int64_t y2, int64_t y3,
                           int64_t h0, int64_t h1, int64_t h2, int64_t h3,
                           int64_t b0, int64_t b1, int64_t b2, int64_t rank,
                           int64_t out0, int64_t out1, int64_t out2,
                           int64_t yoff0, int64_t yoff1, int64_t yoff2,
                           int64_t scale_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (rank <= 0 || rank > 32 || out0 <= 0 || out1 <= 0 || out2 <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t widest = out0 > out1 ? out0 : out1;
    if (out2 > widest) {
        widest = out2;
    }
    int64_t hmin = rank * 4 * 3;
    int64_t ys[4] = {y0, y1, y2, y3};
    int64_t hs[4] = {h0, h1, h2, h3};
    int64_t ws[3] = {b0, b1, b2};
    int64_t ya[4];
    int64_t ha[4];
    int64_t wa[3];
    // Each slot writes its own segment, so the cover is the deepest slot's end, not the widest
    // output past the deepest offset. The three weight matrices are per-slot sizes too: k and v
    // are far narrower than q, and the single-lane entry checks each with its own rows.
    int64_t yneed = yoff0 + out0;
    if (yoff1 + out1 > yneed) {
        yneed = yoff1 + out1;
    }
    if (yoff2 + out2 > yneed) {
        yneed = yoff2 + out2;
    }
    int32_t rc = lora_addrs(ys, ya, 4, yneed * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(hs, ha, 4, hmin);
    if (rc != 0) return rc;
    bi_slot * t;
    rc = res_size(ws[0], &t, out0 * rank * 4);
    if (rc != 0) return rc;
    wa[0] = t->address;
    rc = res_size(ws[1], &t, out1 * rank * 4);
    if (rc != 0) return rc;
    wa[1] = t->address;
    rc = res_size(ws[2], &t, out2 * rank * 4);
    if (rc != 0) return rc;
    wa[2] = t->address;
    int64_t per = (widest + 255) / 256;
    if (per > (int64_t) MAX_GRID) {
        per = (int64_t) MAX_GRID;
    }
    int i_rank = (int) rank;
    int i_out0 = (int) out0;
    int i_out1 = (int) out1;
    int i_out2 = (int) out2;
    int i_per = (int) per;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(float));
    void * args[] = {&ya[0], &ya[1], &ya[2], &ya[3],
                      &ha[0], &ha[1], &ha[2], &ha[3],
                      &wa[0], &wa[1], &wa[2], &i_rank, &i_out0, &i_out1,
                      &i_out2, &yoff0, &yoff1, &yoff2, &i_per, &scale};
    return lora_launch2(g_kernel_res_lora_b3_l4, (unsigned) (3 * per), args);
}

int32_t bi_res_lora_a2_l4(int64_t h0, int64_t h1, int64_t h2, int64_t h3,
                           int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                           int64_t a0, int64_t a1,
                           int64_t gate0, int64_t gate1, int64_t gate2, int64_t gate3,
                           int64_t goff, int64_t k, int64_t rank) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (k <= 0 || rank <= 0 || rank > 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t hs[4] = {h0, h1, h2, h3};
    int64_t xs[4] = {x0, x1, x2, x3};
    int64_t gs[4] = {gate0, gate1, gate2, gate3};
    int64_t ws[2] = {a0, a1};
    int64_t ha[4];
    int64_t xa[4];
    int64_t ga[4];
    int64_t wa[2];
    int32_t rc = lora_addrs(hs, ha, 4, 2 * rank * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(xs, xa, 4, k * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(gs, ga, 4, (goff + 2 * rank) * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(ws, wa, 2, rank * k * 4);
    if (rc != 0) return rc;
    int i_k = (int) k;
    int i_rank = (int) rank;
    void * args[] = {&ha[0], &ha[1], &ha[2], &ha[3],
                      &xa[0], &xa[1], &xa[2], &xa[3],
                      &wa[0], &wa[1],
                      &ga[0], &ga[1], &ga[2], &ga[3],
                      &goff, &i_k, &i_rank};
    return lora_launch2(g_kernel_res_lora_a2_l4, (unsigned) (2 * rank), args);
}

int32_t bi_res_lora_b2_l4(int64_t y00, int64_t y01, int64_t y10, int64_t y11,
                           int64_t y20, int64_t y21, int64_t y30, int64_t y31,
                           int64_t h0, int64_t h1, int64_t h2, int64_t h3,
                           int64_t b0, int64_t b1, int64_t rank, int64_t out,
                           int64_t yoff, int64_t scale_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (rank <= 0 || rank > 32 || out <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t ys[8] = {y00, y01, y10, y11, y20, y21, y30, y31};
    int64_t hs[4] = {h0, h1, h2, h3};
    int64_t ws[2] = {b0, b1};
    int64_t ya[8];
    int64_t ha[4];
    int64_t wa[2];
    int32_t rc = lora_addrs(ys, ya, 8, (yoff + out) * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(hs, ha, 4, 2 * rank * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(ws, wa, 2, out * rank * 4);
    if (rc != 0) return rc;
    int64_t per = (out + 255) / 256;
    if (per > (int64_t) MAX_GRID) {
        per = (int64_t) MAX_GRID;
    }
    int i_rank = (int) rank;
    int i_out = (int) out;
    int i_per = (int) per;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(float));
    void * args[] = {&ya[0], &ya[1], &ya[2], &ya[3], &ya[4], &ya[5], &ya[6], &ya[7],
                      &ha[0], &ha[1], &ha[2], &ha[3],
                      &wa[0], &wa[1], &i_rank, &i_out, &i_per, &yoff, &scale};
    return lora_launch2(g_kernel_res_lora_b2_l4, (unsigned) (2 * per), args);
}

int32_t bi_res_lora_a_l4(int64_t h0, int64_t h1, int64_t h2, int64_t h3,
                          int64_t x0, int64_t x1, int64_t x2, int64_t x3,
                          int64_t a, int64_t gate0, int64_t gate1, int64_t gate2, int64_t gate3,
                          int64_t goff, int64_t k, int64_t rank) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (k <= 0 || rank <= 0 || rank > 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t hs[4] = {h0, h1, h2, h3};
    int64_t xs[4] = {x0, x1, x2, x3};
    int64_t gs[4] = {gate0, gate1, gate2, gate3};
    int64_t ha[4];
    int64_t xa[4];
    int64_t ga[4];
    int64_t wa;
    int64_t ws[1] = {a};
    int32_t rc = lora_addrs(hs, ha, 4, rank * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(xs, xa, 4, k * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(gs, ga, 4, (goff + rank) * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(ws, &wa, 1, rank * k * 4);
    if (rc != 0) return rc;
    int i_k = (int) k;
    int i_rank = (int) rank;
    void * args[] = {&ha[0], &ha[1], &ha[2], &ha[3],
                      &xa[0], &xa[1], &xa[2], &xa[3],
                      &wa, &ga[0], &ga[1], &ga[2], &ga[3],
                      &goff, &i_k, &i_rank};
    return lora_launch2(g_kernel_res_lora_a_l4, (unsigned) rank, args);
}

int32_t bi_res_lora_b_l4(int64_t y0, int64_t y1, int64_t y2, int64_t y3,
                          int64_t h0, int64_t h1, int64_t h2, int64_t h3,
                          int64_t b, int64_t rank, int64_t out, int64_t yoff,
                          int64_t scale_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (rank <= 0 || rank > 32 || out <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t ys[4] = {y0, y1, y2, y3};
    int64_t hs[4] = {h0, h1, h2, h3};
    int64_t ws[1] = {b};
    int64_t ya[4];
    int64_t ha[4];
    int64_t wa;
    int32_t rc = lora_addrs(ys, ya, 4, (yoff + out) * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(hs, ha, 4, rank * 4);
    if (rc != 0) return rc;
    rc = lora_addrs(ws, &wa, 1, out * rank * 4);
    if (rc != 0) return rc;
    int64_t per = (out + 255) / 256;
    if (per > (int64_t) MAX_GRID) {
        per = (int64_t) MAX_GRID;
    }
    int i_rank = (int) rank;
    int i_out = (int) out;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(float));
    void * args[] = {&ya[0], &ya[1], &ya[2], &ya[3],
                      &ha[0], &ha[1], &ha[2], &ha[3],
                      &wa, &i_rank, &i_out, &yoff, &scale};
    return lora_launch2(g_kernel_res_lora_b_l4, (unsigned) per, args);
}

int32_t bi_res_softcap(int64_t dst, int64_t src, int64_t n, int64_t mult_bits, int64_t cap_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst;
    bi_slot * s_src;
    if (n <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(dst, &s_dst, n * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(src, &s_src, n * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t dst_addr = s_dst->address;
    int64_t src_addr = s_src->address;
    int i_n = (int) n;
    float mult;
    memcpy(&mult, &mult_bits, sizeof(float));
    float cap;
    memcpy(&cap, &cap_bits, sizeof(float));
    void * args[] = {&dst_addr, &src_addr, &i_n, &mult, &cap};
    unsigned blocks = (unsigned) ((n + 255) / 256);
    if (blocks > MAX_GRID) blocks = MAX_GRID;
    return bi_launch_elem(g_kernel_res_softcap, blocks, 256u, args);
}

/// Greedy row argmax of eight logits buffers: out[j] = argmax index of row j (u32, 8 entries,
/// 32 bytes), first maximum wins ties. n is the row length in floats.
int32_t bi_logit_argmax8(int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                         int64_t a4, int64_t a5, int64_t a6, int64_t a7,
                         int64_t n, int64_t out) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || n > 2147483647) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s;
    int64_t aa[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    for (int i = 0; i < 8; ++i) {
        int32_t rc = res_size(aa[i], &s, n * 4);
        if (rc != 0) return rc;
        aa[i] = s->address;
    }
    int32_t rc = res_size(out, &s, 8 * 4);
    if (rc != 0) return rc;
    int64_t oa = s->address;
    int i_n = (int) n;
    void * args[] = {&aa[0], &aa[1], &aa[2], &aa[3], &aa[4], &aa[5], &aa[6], &aa[7], &i_n, &oa};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int lrc = launch(g_kernel_logit_argmax8, 8, 1, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (lrc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// `y[r*k + j] = dequant(codes row r) * x[:, j] * ts`, `x` column-major. Several activations, one read of
// the codes.
int32_t bi_gemv_nvfp4_k(int64_t dst, int64_t codes, int64_t scales, int64_t x, int64_t rows, int64_t cols,
                        int64_t k, int64_t ts_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_dst;
    bi_slot * s_codes;
    bi_slot * s_scales;
    bi_slot * s_x;
    if (rows <= 0 || cols <= 0 || cols % 16 != 0 || k <= 0 || k > 8) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t groups = cols / 16;
    int32_t rc = res_size(dst, &s_dst, rows * k * 4);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(codes, &s_codes, rows * (cols / 2));
    if (rc != 0) {
        return rc;
    }
    rc = res_size(scales, &s_scales, rows * groups);
    if (rc != 0) {
        return rc;
    }
    rc = res_size(x, &s_x, cols * k * 4);
    if (rc != 0) {
        return rc;
    }
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_dst->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_k = (int) k;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&codes_addr, &scales_addr, &x_addr, &y_addr, &i_rows, &i_cols, &i_k, &ts};
    // Sixteen rows a block, sixteen warps, as the one-column kernel: the same coalescing argument.
    unsigned warps = 16;
    unsigned threads = warps * 32;
    // NV4_KMAX * NV4_KTILE floats of tile plus the sixteen-entry table.
    unsigned smem = (unsigned) (8 * 1024 * 4 + 16 * 4);
    const int64_t chunk_rows = (int64_t) (MAX_GRID * warps);
    int64_t done = 0;
    while (done < rows) {
        int64_t left = rows - done;
        int chunk = (int) (left < chunk_rows ? left : chunk_rows);
        int64_t c_addr = codes_addr + done * (cols / 2);
        int64_t s_addr = scales_addr + done * groups;
        int64_t y_at = y_addr + done * k * 4;
        void * chunk_args[] = {&c_addr, &s_addr, &x_addr, &y_at, &chunk, &i_cols, &i_k, &ts};
        unsigned grid = ((unsigned) chunk + warps - 1) / warps;
        int rc2 = bi_launch_smem(g_kernel_gemv_nv4_k, grid, threads, smem, chunk_args);
        if (rc2 != 0) {
            return rc2;
        }
        done = done + chunk;
    }
    return 0;
}

// The diagnostic above. Same launch shape as `bi_gemv_nvfp4`, no dynamic shared memory.
int32_t bi_gemv_nvfp4_probe(int64_t dst, int64_t codes, int64_t scales, int64_t x, int64_t rows, int64_t cols,
                            int64_t ts_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t groups = cols / 16;
    bi_slot * s_dst;
    bi_slot * s_codes;
    bi_slot * s_scales;
    bi_slot * s_x;
    if (rows <= 0 || cols <= 0 || cols % 16 != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int32_t rc = res_size(dst, &s_dst, rows * 4);
    if (rc != 0) return rc;
    rc = res_size(codes, &s_codes, rows * (cols / 2));
    if (rc != 0) return rc;
    rc = res_size(scales, &s_scales, rows * groups);
    if (rc != 0) return rc;
    rc = res_size(x, &s_x, 16 * 4);
    if (rc != 0) return rc;
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_dst->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&codes_addr, &scales_addr, &x_addr, &y_addr, &i_rows, &i_cols, &ts};
    unsigned warps = 16;
    unsigned threads = warps * 32;
    const int64_t chunk_rows = (int64_t) (MAX_GRID * warps);
    int64_t done = 0;
    while (done < rows) {
        int64_t left = rows - done;
        int chunk = (int) (left < chunk_rows ? left : chunk_rows);
        int64_t c_addr = codes_addr + done * (cols / 2);
        int64_t s_addr = scales_addr + done * groups;
        int64_t y_at = y_addr + done * 4;
        void * chunk_args[] = {&c_addr, &s_addr, &x_addr, &y_at, &chunk, &i_cols, &ts};
        unsigned grid = ((unsigned) chunk + warps - 1) / warps;
        int rc2 = bi_launch_elem(g_kernel_gemv_nv4_probe, grid, threads, chunk_args);
        if (rc2 != 0) return rc2;
        done = done + chunk;
    }
    return 0;
}


// --- stream-capture graphs (8.54) -------------------------------------------------------------------
// The decode step is a fixed schedule of kernels at fixed shapes; only a few values change a
// step at a time. Capturing the schedule once and replaying it replaces thousands of
// cuLaunchKernel calls with one cuGraphLaunch. Stream capture, the decode-graph technique of
// SGLang (arXiv:2312.07104) and TRT-LLM's piecewise capture, at technique level; no code read.

#define BI_MAX_GRAPHS 16
#define BI_ERR_CAPTURE (-12)

typedef struct CUgraph_st * bi_graph_obj;
typedef struct CUgraphExec_st * bi_graph_exec;

typedef int (*bi_fn_gbegin)(bi_stream, int);
typedef int (*bi_fn_gend)(bi_stream, bi_graph_obj *);
typedef int (*bi_fn_ginst)(bi_graph_exec *, bi_graph_obj, unsigned long long);
typedef int (*bi_fn_glaunch)(bi_graph_exec, bi_stream);
typedef int (*bi_fn_gexecfree)(bi_graph_exec);
typedef int (*bi_fn_gfree)(bi_graph_obj);

static bi_graph_exec g_graph_execs[BI_MAX_GRAPHS];
static int32_t g_graph_live[BI_MAX_GRAPHS];

/// Begins capture on the shim's stream. The launches that follow are recorded, not executed,
/// until `bi_graph_end`. Mode RELAXED so unrelated API traffic cannot invalidate the capture.
int32_t bi_graph_begin(void) {
    static bi_fn_gbegin fn = 0;
    if (fn == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_CAPTURE;
        }
        fn = (bi_fn_gbegin) dlsym(drv, "cuStreamBeginCapture");
        if (fn == 0) {
            return BI_ERR_CAPTURE;
        }
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    return fn(s, 2);
}

/// Ends capture, instantiates the recorded graph and keeps the executable. Returns the graph's
/// handle, or the negated driver/shim error. The template graph is destroyed either way.
int64_t bi_graph_end(void) {
    static bi_fn_gend end_fn = 0;
    static bi_fn_ginst inst_fn = 0;
    static bi_fn_gfree free_fn = 0;
    static bi_fn_gexecfree execfree_fn = 0;
    if (end_fn == 0 || inst_fn == 0 || free_fn == 0 || execfree_fn == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return -(int64_t) BI_ERR_CAPTURE;
        }
        end_fn = (bi_fn_gend) dlsym(drv, "cuStreamEndCapture");
        inst_fn = (bi_fn_ginst) dlsym(drv, "cuGraphInstantiateWithFlags");
        free_fn = (bi_fn_gfree) dlsym(drv, "cuGraphDestroy");
        execfree_fn = (bi_fn_gexecfree) dlsym(drv, "cuGraphExecDestroy");
        if (end_fn == 0 || inst_fn == 0 || free_fn == 0 || execfree_fn == 0) {
            return -(int64_t) BI_ERR_CAPTURE;
        }
    }
    bi_stream s = stream();
    if (s == 0) {
        return -(int64_t) BI_ERR_NO_STREAM;
    }
    bi_graph_obj graph = 0;
    int rc = end_fn(s, &graph);
    if (rc != 0 || graph == 0) {
        return -(int64_t) (rc != 0 ? rc : BI_ERR_CAPTURE);
    }
    bi_graph_exec exec = 0;
    rc = inst_fn(&exec, graph, 0);
    free_fn(graph);
    if (rc != 0 || exec == 0) {
        return -(int64_t) (rc != 0 ? rc : BI_ERR_CAPTURE);
    }
    for (int k = 0; k < BI_MAX_GRAPHS; ++k) {
        if (!g_graph_live[k]) {
            g_graph_execs[k] = exec;
            g_graph_live[k] = 1;
            return (int64_t) k;
        }
    }
    execfree_fn(exec);
    return -(int64_t) BI_ERR_REGISTRY_FULL;
}

/// Replays a captured graph on the shim's stream, ordered with the launches around it.
int32_t bi_graph_replay(int64_t handle) {
    static bi_fn_glaunch fn = 0;
    if (handle < 0 || handle >= BI_MAX_GRAPHS || !g_graph_live[handle]) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (fn == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_CAPTURE;
        }
        fn = (bi_fn_glaunch) dlsym(drv, "cuGraphLaunch");
        if (fn == 0) {
            return BI_ERR_CAPTURE;
        }
    }
    bi_stream s = stream();
    if (s == 0) {
        return BI_ERR_NO_STREAM;
    }
    return fn(g_graph_execs[handle], s);
}

/// Destroys a captured graph's executable; a handle that is not live is refused.
int32_t bi_graph_release(int64_t handle) {
    static bi_fn_gexecfree fn = 0;
    if (handle < 0 || handle >= BI_MAX_GRAPHS || !g_graph_live[handle]) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (fn == 0) {
        void * drv = bi_dlopen_first((const char * const[]) {"libcuda.so.1", "libcuda.so", 0});
        if (drv == 0) {
            return BI_ERR_CAPTURE;
        }
        fn = (bi_fn_gexecfree) dlsym(drv, "cuGraphExecDestroy");
        if (fn == 0) {
            return BI_ERR_CAPTURE;
        }
    }
    int rc = fn(g_graph_execs[handle]);
    if (rc == 0) {
        g_graph_live[handle] = 0;
        g_graph_execs[handle] = 0;
    }
    return rc;
}


// --- the position-table forms (8.55) ----------------------------------------------------------------
// A captured graph freezes kernel arguments, and the lane positions are the one thing that
// moves a decode step at a time. These entries are the arg forms' own kernels reading their
// position out of a device table instead: `kv_put_l4_pos`, `kv_attn_l4_pos` and
// `kv_attn_m4_pos` are byte-identical in arithmetic to `kv_put_l4`, `kv_attn_l4` and
// `kv_attn_m4` -- only the position's source moves. The caller writes the table each step with
// `kv_pos_put`, ordered on the same stream ahead of the replay, so nothing dynamic is left in
// a launch argument. The arg forms' own position validation cannot run here (the value is on
// the device by then), so the caller's invariant stands in its place: a non-windowed layer is
// never asked past `cap`. The group counts stay launch arguments -- in the deep regime they are
// constants per layer (the span table's terminal row), so a graph captures them as they are.

/// Writes the four lanes' positions into a device table, 32 bytes of int64, on the shim's
/// stream, ordered with the launches around it.
int32_t bi_kv_pos_put(int64_t table, int64_t p0, int64_t p1, int64_t p2, int64_t p3) {
    static int64_t host[4] = {0, 0, 0, 0};
    bi_slot * s = resolve(table);
    if (s == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if ((bi_size_t) s->bytes < (bi_size_t) 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_stream st = stream();
    if (st == 0) {
        return BI_ERR_NO_STREAM;
    }
    host[0] = p0;
    host[1] = p1;
    host[2] = p2;
    host[3] = p3;
    int rc = cudaMemcpyAsync((void *) (intptr_t) s->address, host, 32, BI_MEMCPY_H2D, st);
    return (int32_t) rc;
}

/// `kv_put_l4` with the four lanes spans read from the device table `table`; the write
/// position is the span minus one, so one table serves the put and the attention forms.
int32_t bi_kv_put_l4_pos(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                        int64_t scales0, int64_t scales1, int64_t scales2, int64_t scales3,
                        int64_t kv0, int64_t kv1, int64_t kv2, int64_t kv3,
                        int64_t table, int64_t cap, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t scales[4] = {scales0, scales1, scales2, scales3};
    int64_t kvs[4] = {kv0, kv1, kv2, kv3};
    if (cap <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s_tab = resolve(table);
    if (s_tab == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if ((bi_size_t) s_tab->bytes < (bi_size_t) 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 4; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_scales = resolve(scales[b]);
        bi_slot * s_kv = resolve(kvs[b]);
        if (s_cells == 0 || s_scales == 0 || s_kv == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if ((bi_size_t) s_kv->bytes < (bi_size_t) (512 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) ||
            (bi_size_t) s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[4];
    int64_t s_addr[4];
    int64_t k_addr[4];
    for (int b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        s_addr[b] = resolve(scales[b])->address;
        k_addr[b] = resolve(kvs[b])->address;
    }
    int64_t tab_addr = s_tab->address;
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &s_addr[0], &s_addr[1], &s_addr[2], &s_addr[3],
                      &k_addr[0], &k_addr[1], &k_addr[2], &k_addr[3],
                      &tab_addr, &cap, &fp4};
    int rc = launch(g_kernel_kv_put_l4_pos, 4, 1, 1, 128, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The eight prefill positions' KV writes as one launch (8.70): `kv_put`'s body a block,
// blockIdx.x the position. Same checks as the eight `bi_kv_put` calls it replaces, so a
// refusal names the same condition; bit-identical to them because no block's arithmetic
// or mapping changed (the positions are host arguments p0..p7, the cap is one value).
int32_t bi_kv_put_b8(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                     int64_t cells4, int64_t cells5, int64_t cells6, int64_t cells7,
                     int64_t scales0, int64_t scales1, int64_t scales2, int64_t scales3,
                     int64_t scales4, int64_t scales5, int64_t scales6, int64_t scales7,
                     int64_t kv0, int64_t kv1, int64_t kv2, int64_t kv3,
                     int64_t kv4, int64_t kv5, int64_t kv6, int64_t kv7,
                     int64_t p0, int64_t p1, int64_t p2, int64_t p3,
                     int64_t p4, int64_t p5, int64_t p6, int64_t p7, int64_t cap, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[8] = {cells0, cells1, cells2, cells3, cells4, cells5, cells6, cells7};
    int64_t scales[8] = {scales0, scales1, scales2, scales3, scales4, scales5, scales6, scales7};
    int64_t kvs[8] = {kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7};
    int64_t ps[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    if (cap <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    for (int b = 0; b < 8; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_scales = resolve(scales[b]);
        bi_slot * s_kv = resolve(kvs[b]);
        if (s_cells == 0 || s_scales == 0 || s_kv == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (ps[b] < 0) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_kv->bytes < (bi_size_t) (512 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) ||
            (bi_size_t) s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
            return BI_ERR_SIZE_MISMATCH;
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[8];
    int64_t s_addr[8];
    int64_t k_addr[8];
    for (int b = 0; b < 8; b++) {
        c_addr[b] = resolve(cells[b])->address;
        s_addr[b] = resolve(scales[b])->address;
        k_addr[b] = resolve(kvs[b])->address;
    }
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &c_addr[4], &c_addr[5], &c_addr[6], &c_addr[7],
                      &s_addr[0], &s_addr[1], &s_addr[2], &s_addr[3],
                      &s_addr[4], &s_addr[5], &s_addr[6], &s_addr[7],
                      &k_addr[0], &k_addr[1], &k_addr[2], &k_addr[3],
                      &k_addr[4], &k_addr[5], &k_addr[6], &k_addr[7],
                      &ps[0], &ps[1], &ps[2], &ps[3],
                      &ps[4], &ps[5], &ps[6], &ps[7], &cap, &fp4};
    int rc = launch(g_kernel_kv_put_b8, 8, 1, 1, 128, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// 8.72: snapshot the eight ring slots a wrapped batch is about to overwrite.  `pos0` is the batch's
// first position; `snap_cells`/`snap_scales` hold row k = the slot of pos0 + k, before the write.
int32_t bi_kv_snap_b8(int64_t cells, int64_t scales, int64_t snap_cells, int64_t snap_scales,
                      int64_t pos0, int64_t cap) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_scales = resolve(scales);
    bi_slot * s_sc = resolve(snap_cells);
    bi_slot * s_ss = resolve(snap_scales);
    if (s_cells == 0 || s_scales == 0 || s_sc == 0 || s_ss == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (cap <= 0 || pos0 < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * 512) ||
        (bi_size_t) s_scales->bytes < (bi_size_t) (cap * 16)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if ((bi_size_t) s_sc->bytes < (bi_size_t) (8 * 512) ||
        (bi_size_t) s_ss->bytes < (bi_size_t) (8 * 16)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t cells_addr = s_cells->address;
    int64_t scales_addr = s_scales->address;
    int64_t snap_c_addr = s_sc->address;
    int64_t snap_s_addr = s_ss->address;
    void * pargs[] = {&cells_addr, &scales_addr, &snap_c_addr, &snap_s_addr, &pos0, &cap};
    int rc = launch(g_kernel_kv_snap_b8, 8, 1, 1, 128, 1, 1, 0, (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

/// `kv_attn_l4` with the four spans' positions read from the device table `table`. The group
/// counts stay launch arguments; the caller guarantees a non-windowed layer is in range.
int32_t bi_kv_attn_l4_pos(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                          int64_t scales0, int64_t scales1, int64_t scales2, int64_t scales3,
                          int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                          int64_t part0, int64_t part1, int64_t part2, int64_t part3,
                          int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                          int64_t table,
                          int64_t groups0, int64_t groups1, int64_t groups2, int64_t groups3,
                          int64_t cap, int64_t windowed, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t scales[4] = {scales0, scales1, scales2, scales3};
    int64_t qs[4] = {q0, q1, q2, q3};
    int64_t parts[4] = {part0, part1, part2, part3};
    int64_t outs[4] = {o0, o1, o2, o3};
    int64_t gr[4] = {groups0, groups1, groups2, groups3};
    if (cap <= 0 || (windowed != 0 && windowed != 1)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s_tab = resolve(table);
    if (s_tab == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if ((bi_size_t) s_tab->bytes < (bi_size_t) 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t widest = 0;
    for (int64_t b = 0; b < 4; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_scales = resolve(scales[b]);
        bi_slot * s_part = resolve(parts[b]);
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_cells == 0 || s_scales == 0 || s_part == 0 || s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (gr[b] <= 0 || gr[b] > 4096) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_q->bytes < (bi_size_t) (32 * 128 * 4) ||
            (bi_size_t) s_out->bytes < (bi_size_t) (32 * 128 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_part->bytes < (bi_size_t) (32 * gr[b] * 130 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) ||
            (bi_size_t) s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if (gr[b] > widest) {
            widest = gr[b];
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[4];
    int64_t s_addr[4];
    int64_t q_addr[4];
    int64_t p_addr[4];
    int64_t o_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        s_addr[b] = resolve(scales[b])->address;
        q_addr[b] = resolve(qs[b])->address;
        p_addr[b] = resolve(parts[b])->address;
        o_addr[b] = resolve(outs[b])->address;
    }
    int64_t tab_addr = s_tab->address;
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &s_addr[0], &s_addr[1], &s_addr[2], &s_addr[3],
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &tab_addr, &cap, &windowed,
                      &gr[0], &gr[1], &gr[2], &gr[3], &fp4};
    int rc = launch(g_kernel_kv_partial_l4_pos, 4, (unsigned) widest, BI_KV_HEADS, 512, 1, 1, 0,
                    (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    void * cargs[] = {&p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &o_addr[0], &o_addr[1], &o_addr[2], &o_addr[3],
                      &gr[0], &gr[1], &gr[2], &gr[3]};
    rc = launch(g_kernel_kv_combine_l4, 4 * 32, 1, 1, 128, 1, 1, 0, (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

/// `kv_attn_m4` with the four spans' positions read from the device table `table`.
int32_t bi_kv_attn_m4_pos(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                          int64_t scales0, int64_t scales1, int64_t scales2, int64_t scales3,
                          int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                          int64_t part0, int64_t part1, int64_t part2, int64_t part3,
                          int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                          int64_t table,
                          int64_t groups0, int64_t groups1, int64_t groups2, int64_t groups3,
                          int64_t cap, int64_t windowed, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t scales[4] = {scales0, scales1, scales2, scales3};
    int64_t qs[4] = {q0, q1, q2, q3};
    int64_t parts[4] = {part0, part1, part2, part3};
    int64_t outs[4] = {o0, o1, o2, o3};
    int64_t gr[4] = {groups0, groups1, groups2, groups3};
    if (cap <= 0 || (windowed != 0 && windowed != 1)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s_tab = resolve(table);
    if (s_tab == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if ((bi_size_t) s_tab->bytes < (bi_size_t) 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t widest = 0;
    for (int64_t b = 0; b < 4; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_scales = resolve(scales[b]);
        bi_slot * s_part = resolve(parts[b]);
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_cells == 0 || s_scales == 0 || s_part == 0 || s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (gr[b] <= 0 || gr[b] > 4096) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_q->bytes < (bi_size_t) (32 * 128 * 4) ||
            (bi_size_t) s_out->bytes < (bi_size_t) (32 * 128 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        // Eight slots a group (one a warp), so the table a lane needs is eight times l4's.
        if ((bi_size_t) s_part->bytes < (bi_size_t) (32 * gr[b] * 8 * 130 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512))) ||
            (bi_size_t) s_scales->bytes < (bi_size_t) (cap * (fp4 == 1 ? 32 : 16))) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if (gr[b] > widest) {
            widest = gr[b];
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[4];
    int64_t s_addr[4];
    int64_t q_addr[4];
    int64_t p_addr[4];
    int64_t o_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        s_addr[b] = resolve(scales[b])->address;
        q_addr[b] = resolve(qs[b])->address;
        p_addr[b] = resolve(parts[b])->address;
        o_addr[b] = resolve(outs[b])->address;
    }
    int64_t tab_addr = s_tab->address;
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &s_addr[0], &s_addr[1], &s_addr[2], &s_addr[3],
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &tab_addr, &cap, &windowed,
                      &gr[0], &gr[1], &gr[2], &gr[3], &fp4};
    int rc = launch(g_kernel_kv_partial_m4_pos, 8, (unsigned) widest, 1, 256, 1, 1, 0,
                    (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    int64_t gr8[4];
    for (int64_t b = 0; b < 4; b++) {
        gr8[b] = gr[b] * 8;
    }
    void * cargs[] = {&p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &o_addr[0], &o_addr[1], &o_addr[2], &o_addr[3],
                      &gr8[0], &gr8[1], &gr8[2], &gr8[3]};
    rc = launch(g_kernel_kv_combine_l4, 4 * 32, 1, 1, 128, 1, 1, 0, (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// --------------------------------------------------------------------------------------------
// chunk-64 (P1) launchers: the 8-slot b8 family generalized over a flat [rows][row] layout.
// Every kernel indexes row `blockIdx.y` (or `blockIdx.x` for the block-a-row kernels) of one
// base pointer, so a 64-position chunk is one launch a layer point instead of eight.
// --------------------------------------------------------------------------------------------
int32_t bi_res_norm64(int64_t d, int64_t s, int64_t w, int64_t woff, int64_t n, int64_t rows,
                      int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sd = 0;
    bi_slot * ss = 0;
    bi_slot * sw = 0;
    int32_t rc = res_size(d, &sd, rows * n * 4);
    if (rc != 0) return rc;
    rc = res_size(s, &ss, rows * n * 4);
    if (rc != 0) return rc;
    if (w != 0) {
        rc = res_size(w, &sw, (woff + n) * 4);
        if (rc != 0) return rc;
    }
    int64_t d_addr = sd->address, s_addr = ss->address, w_addr = (w != 0) ? sw->address : 0;
    int64_t i_n = n, i_rows = rows, i_woff = woff;
    float eps;
    int64_t eb = eps_bits;
    memcpy(&eps, &eb, sizeof(float));
    void * args[] = {&s_addr, &w_addr, &d_addr, &i_woff, &i_n, &i_rows, &eps};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_res_norm64, 1, (unsigned) rows, 1, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_dflash_ring_put(int64_t k, int64_t v, int64_t knorm, int64_t kwoff,
                           int64_t rk, int64_t rv, int64_t layer, int64_t cells,
                           int64_t krow, int64_t pos0, int64_t n, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sk = resolve(k);
    bi_slot * sv = resolve(v);
    bi_slot * sn = resolve(knorm);
    bi_slot * srk = resolve(rk);
    bi_slot * srv = resolve(rv);
    if (sk == 0 || sv == 0 || sn == 0 || srk == 0 || srv == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || n > 64 || krow < 0 || krow + n > 64 || layer < 0 || layer >= 5 ||
        cells <= 0 || kwoff < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (sk->bytes < (bi_size_t) ((krow + n) * 1024 * 4) ||
        sv->bytes < (bi_size_t) ((krow + n) * 1024 * 4) ||
        sn->bytes < (bi_size_t) ((kwoff + 128) * 4) ||
        srk->bytes < (bi_size_t) (5 * cells * 1024 * 2) ||
        srv->bytes < (bi_size_t) (5 * cells * 1024 * 2)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t k_addr = sk->address, v_addr = sv->address, n_addr = sn->address;
    int64_t rk_addr = srk->address, rv_addr = srv->address;
    int64_t i_layer = layer, i_cells = cells, i_krow = krow, i_pos0 = pos0, i_n = n;
    float eps;
    int64_t eb = eps_bits;
    memcpy(&eps, &eb, sizeof(float));
    void * args[] = {&k_addr, &v_addr, &n_addr, &kwoff, &rk_addr, &rv_addr, &i_layer,
                     &i_cells, &i_krow, &i_pos0, &i_n, &eps};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_dflash_ring_put, (unsigned) n, 8, 1, 128, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}


int32_t bi_dflash_ring_put_wide(int64_t k, int64_t v, int64_t knorm, int64_t kwoff,
                           int64_t rk, int64_t rv, int64_t layer, int64_t cells,
                           int64_t krow, int64_t pos0, int64_t n, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sk = resolve(k);
    bi_slot * sv = resolve(v);
    bi_slot * sn = resolve(knorm);
    bi_slot * srk = resolve(rk);
    bi_slot * srv = resolve(rv);
    if (sk == 0 || sv == 0 || sn == 0 || srk == 0 || srv == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || n > 2048 || krow < 0 || krow + n > 2048 || layer < 0 || layer >= 5 ||
        cells <= 0 || kwoff < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (sk->bytes < (bi_size_t) ((krow + n) * 1024 * 4) ||
        sv->bytes < (bi_size_t) ((krow + n) * 1024 * 4) ||
        sn->bytes < (bi_size_t) ((kwoff + 128) * 4) ||
        srk->bytes < (bi_size_t) (5 * cells * 1024 * 2) ||
        srv->bytes < (bi_size_t) (5 * cells * 1024 * 2)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t k_addr = sk->address, v_addr = sv->address, n_addr = sn->address;
    int64_t rk_addr = srk->address, rv_addr = srv->address;
    int64_t i_layer = layer, i_cells = cells, i_krow = krow, i_pos0 = pos0, i_n = n;
    float eps;
    int64_t eb = eps_bits;
    memcpy(&eps, &eb, sizeof(float));
    void * args[] = {&k_addr, &v_addr, &n_addr, &kwoff, &rk_addr, &rv_addr, &i_layer,
                     &i_cells, &i_krow, &i_pos0, &i_n, &eps};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_dflash_ring_put, (unsigned) n, 8, 1, 128, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}



int32_t bi_dflash_bf16_gemm(int64_t w, int64_t x, int64_t y, int64_t n_out, int64_t k,
                            int64_t n, int64_t split_k) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sw = resolve(w);
    bi_slot * sx = resolve(x);
    bi_slot * sy = resolve(y);
    if (sw == 0 || sx == 0 || sy == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || n > 64 || split_k <= 0 || split_k > 64 || n_out <= 0 || (n_out % 64) != 0 ||
        k <= 0 || (k % 16) != 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (sw->bytes < (bi_size_t) (n_out * k * 2) || sx->bytes < (bi_size_t) (n * k * 4) ||
        sy->bytes < (bi_size_t) (n * n_out * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t w_addr = sw->address, x_addr = sx->address, y_addr = sy->address;
    int64_t i_N = n_out, i_K = k, i_n = n, i_ks = split_k;
    // split-K accumulates with atomicAdd into y: zero it first on the same stream. A single
    // split overwrites y (the kernel's `splitK == 1` arm) and needs nothing.
    if (split_k > 1 &&
        cudaMemsetAsync((void *) (intptr_t) sy->address, 0,
                        (bi_size_t) (n * n_out * 4), stream()) != 0) {
        return BI_ERR_REGISTRY_FULL;
    }
    void * args[] = {&w_addr, &x_addr, &y_addr, &i_N, &i_K, &i_n, &i_ks};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_dflash_bf16_gemm, (unsigned) ((n_out + 63) / 64),
                    (unsigned) split_k, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_dflash_conv2(int64_t x, int64_t dyn, int64_t base, int64_t out, int64_t n,
                        int64_t segfirst, int64_t side, int64_t mode) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sx = resolve(x);
    bi_slot * sd = resolve(dyn);
    bi_slot * sb = resolve(base);
    bi_slot * so = resolve(out);
    if (sx == 0 || sd == 0 || sb == 0 || so == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    int64_t sf_addr = 0;
    if (segfirst != 0) {
        bi_slot * ss = resolve(segfirst);
        if (ss == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (ss->bytes < (bi_size_t) (n * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        sf_addr = ss->address;
    }
    if (n <= 0 || n > 64 || side < 0 || side >= 2 || mode < 0 || mode >= 2) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (sx->bytes < (bi_size_t) (n * 6656 * 4) || sd->bytes < (bi_size_t) (n * 1664 * 4) ||
        sb->bytes < (bi_size_t) (4 * 6656 * 4) || so->bytes < (bi_size_t) (n * 6656 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t x_addr = sx->address, d_addr = sd->address, b_addr = sb->address;
    int64_t o_addr = so->address;
    int64_t i_T = n, i_side = side, i_mode = mode;
    void * args[] = {&x_addr, &d_addr, &b_addr, &o_addr, &sf_addr, &i_T, &i_side, &i_mode};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_dflash_conv2, (unsigned) ((n * 6656 + 255) / 256), 1, 1, 256, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_dflash_qk_prepare(int64_t q, int64_t k, int64_t v, int64_t qnorm, int64_t knorm,
                             int64_t qout, int64_t rk, int64_t rv, int64_t n, int64_t pos0,
                             int64_t cells, int64_t layer, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sq = resolve(q);
    bi_slot * sk = resolve(k);
    bi_slot * sv = resolve(v);
    bi_slot * sqn = resolve(qnorm);
    bi_slot * skn = resolve(knorm);
    bi_slot * sqo = resolve(qout);
    bi_slot * srk = resolve(rk);
    bi_slot * srv = resolve(rv);
    if (sq == 0 || sk == 0 || sv == 0 || sqn == 0 || skn == 0 || sqo == 0 || srk == 0 ||
        srv == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || n > 64 || cells <= 0 || layer < 0 || layer >= 5) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (sq->bytes < (bi_size_t) (n * 4096 * 4) || sk->bytes < (bi_size_t) (n * 1024 * 4) ||
        sv->bytes < (bi_size_t) (n * 1024 * 4) || sqn->bytes < (bi_size_t) (128 * 4) ||
        skn->bytes < (bi_size_t) (128 * 4) || sqo->bytes < (bi_size_t) (n * 4096 * 4) ||
        srk->bytes < (bi_size_t) (5 * cells * 1024 * 2) ||
        srv->bytes < (bi_size_t) (5 * cells * 1024 * 2)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t q_addr = sq->address, k_addr = sk->address, v_addr = sv->address;
    int64_t qn_addr = sqn->address, kn_addr = skn->address, qo_addr = sqo->address;
    int64_t rk_addr = srk->address, rv_addr = srv->address;
    int64_t i_pos0 = pos0, i_cells = cells, i_layer = layer;
    float eps;
    int64_t eb = eps_bits;
    memcpy(&eps, &eb, sizeof(float));
    void * args[] = {&q_addr, &k_addr, &v_addr, &qn_addr, &kn_addr, &eps, &i_pos0, &qo_addr,
                     &rk_addr, &rv_addr, &i_cells, &i_layer};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_dflash_qk_prepare, (unsigned) n, 40, 1, 128, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_dflash_attn(int64_t q, int64_t rk, int64_t rv, int64_t out, int64_t layer,
                       int64_t cells, int64_t pos0, int64_t min_pos, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sq = resolve(q);
    bi_slot * srk = resolve(rk);
    bi_slot * srv = resolve(rv);
    bi_slot * so = resolve(out);
    if (sq == 0 || srk == 0 || srv == 0 || so == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || n > 16 || cells <= 0 || layer < 0 || layer >= 5 || min_pos < 0 ||
        min_pos > pos0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (sq->bytes < (bi_size_t) (n * 4096 * 4) || so->bytes < (bi_size_t) (n * 4096 * 4) ||
        srk->bytes < (bi_size_t) (5 * cells * 1024 * 2) ||
        srv->bytes < (bi_size_t) (5 * cells * 1024 * 2)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t q_addr = sq->address, rk_addr = srk->address, rv_addr = srv->address;
    int64_t o_addr = so->address;
    int64_t i_layer = layer, i_cells = cells, i_pos0 = pos0, i_min = min_pos, i_n = n;
    /* BLOOD_DFLASH_ATTN_SPLIT (default off): when set, the window is split into nsplit
       contiguous key chunks, grid (n, 8, nsplit) dflash_attn_split writes the partial
       (m, l, o) of each chunk to g_dfa_part, and grid (n, 8) dflash_attn_combine folds them
       into out.  With the flag unset g_dflash_attn_split is 0 and everything below is the
       shipped single-kernel launch, byte-identical to before.  An empty window (lo >= hi)
       keeps the shipped kernel in both arms (it writes the zero rows). */
    if (g_dflash_attn_split < 0) {
        const char * e = getenv("BLOOD_DFLASH_ATTN_SPLIT");
        int v = 0;
        if (e != 0 && *e != 0) {
            if (strcmp(e, "on") == 0 || strcmp(e, "true") == 0 || strcmp(e, "yes") == 0) {
                v = 16;
            } else {
                v = atoi(e);
                if (v < 0) v = 0;
                if (v > 16) v = 16;
                if (v == 1) v = 16;
            }
        }
        g_dflash_attn_split = v;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    if (g_dflash_attn_split >= 2) {
        long long ilo = pos0 - 2047;
        if (ilo < min_pos) ilo = min_pos;
        if (ilo < pos0 + n) {
            if (g_dfa_part == 0 &&
                cudaMalloc(&g_dfa_part, (bi_size_t) (16 * 32 * 16 * 130 * 4)) != 0) {
                return BI_ERR_KERNEL_LAUNCH;
            }
            int64_t part_addr = (int64_t) (intptr_t) g_dfa_part;
            int64_t i_ns = g_dflash_attn_split;
            void * sargs[] = {&q_addr, &rk_addr, &rv_addr, &part_addr, &i_layer, &i_cells,
                              &i_pos0, &i_min, &i_n, &i_ns};
            int rc = launch(g_kernel_dflash_attn_split, (unsigned) n, 8,
                            (unsigned) g_dflash_attn_split, 128, 1, 1, 0,
                            (void *) stream(), sargs, 0);
            if (rc != 0) {
                return BI_ERR_KERNEL_LAUNCH;
            }
            void * cargs[] = {&part_addr, &o_addr, &i_ns, &i_n};
            rc = launch(g_kernel_dflash_attn_combine, (unsigned) n, 8, 1, 128, 1, 1, 0,
                        (void *) stream(), cargs, 0);
            if (rc != 0) {
                return BI_ERR_KERNEL_LAUNCH;
            }
            return 0;
        }
    }
    void * args[] = {&q_addr, &rk_addr, &rv_addr, &o_addr, &i_layer, &i_cells, &i_pos0,
                     &i_min, &i_n};
    int rc = launch(g_kernel_dflash_attn, (unsigned) n, 8, 1, 128, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// BLOOD_DFLASH_ATTN_SPLIT (default off): runtime override of the dflash_attn split-K
// selection the env var sets at the first launch, so a gate can run both arms in one
// process.  v == 0 runs the shipped single-kernel dflash_attn; v == 1 selects the default
// 16 splits; 2..16 selects that many key splits (clamped at 16).
int32_t bi_dflash_attn_set_split(int64_t v) {
    if (v <= 0) {
        g_dflash_attn_split = 0;
    } else if (v == 1) {
        g_dflash_attn_split = 16;
    } else if (v > 16) {
        g_dflash_attn_split = 16;
    } else {
        g_dflash_attn_split = (int) v;
    }
    return 0;
}

int32_t bi_dflash_f32_to_bf16(int64_t dst, int64_t dst_off, int64_t src, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sd = resolve(dst);
    bi_slot * ss = resolve(src);
    if (sd == 0 || ss == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (n <= 0 || (n % 2) != 0 || dst_off < 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (sd->bytes < (bi_size_t) ((dst_off + n) * 2) || ss->bytes < (bi_size_t) (n * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t s_addr = ss->address, d_addr = sd->address + dst_off * 2, nn = n;
    void * args[] = {&s_addr, &d_addr, &nn};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    unsigned grid = (unsigned) ((n + 511) / 512);
    int rc = launch(g_kernel_dflash_f32_to_bf16, grid, 1, 1, 256, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_dflash_row_logprobs(int64_t logits, int64_t n_rows, int64_t n_vocab,
                               int64_t picks, int64_t top, int64_t out, int64_t scratch,
                               int64_t ld) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * sl = resolve(logits);
    bi_slot * sp = resolve(picks);
    bi_slot * so = resolve(out);
    bi_slot * sc = resolve(scratch);
    if (sl == 0 || sp == 0 || so == 0 || sc == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (ld == 0) {
        ld = n_vocab;
    }
    if (n_rows <= 0 || n_rows > 16 || n_vocab <= 0 || n_vocab > (1 << 20) || ld < n_vocab ||
        top < 0 || top > 64) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t nc = (n_vocab + 2047) / 2048;
    if (sl->bytes < (bi_size_t) (n_rows * ld * 4) || sp->bytes < (bi_size_t) (n_rows * 4) ||
        so->bytes < (bi_size_t) (n_rows * 130 * 4) ||
        sc->bytes < (bi_size_t) (n_rows * nc * 132 * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t lg = sl->address, pk = sp->address, o_addr = so->address, sc_addr = sc->address;
    int64_t rows = n_rows, nv = n_vocab, ty = top, ldd = ld;
    void * chunk_args[] = {&lg, &ldd, &nv, &ty, &sc_addr};
    void * merge_args[] = {&lg, &ldd, &nv, &pk, &ty, &o_addr, &sc_addr};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_dflash_lp_chunk, (unsigned) nc, (unsigned) rows, 1, 256, 1, 1, 0,
                    (void *) stream(), chunk_args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    rc = launch(g_kernel_dflash_lp_merge, (unsigned) rows, 1, 1, 256, 1, 1, 0,
                (void *) stream(), merge_args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_dflash_candidate_path(int64_t lp, int64_t stride, int64_t top, int64_t h,
                                 int64_t pred, int64_t succ, int64_t rank, int64_t vocab,
                                 int64_t anchor, int64_t n, int64_t ids, int64_t conf) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * slp = resolve(lp);
    bi_slot * sh = resolve(h);
    bi_slot * spr = resolve(pred);
    bi_slot * ssu = resolve(succ);
    bi_slot * san = resolve(anchor);
    bi_slot * sid = resolve(ids);
    bi_slot * sco = resolve(conf);
    if (slp == 0 || sh == 0 || spr == 0 || ssu == 0 || san == 0 || sid == 0 || sco == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (stride < 2 + 2 * top || top <= 0 || top > 64 || rank <= 0 || rank > 256 ||
        (rank % 32) != 0 || n <= 0 || n > 16 || vocab <= 0 || vocab > (1 << 20)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (slp->bytes < (bi_size_t) (n * stride * 4) || sh->bytes < (bi_size_t) (n * rank * 4) ||
        spr->bytes < (bi_size_t) (vocab * rank * 2) ||
        ssu->bytes < (bi_size_t) (vocab * rank * 2) || san->bytes < 4 ||
        sid->bytes < (bi_size_t) (n * 4) || sco->bytes < (bi_size_t) (n * 4)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t lp_a = slp->address, h_a = sh->address, pr_a = spr->address, su_a = ssu->address;
    int64_t an_a = san->address, id_a = sid->address, co_a = sco->address;
    int32_t i_stride = (int32_t) stride, i_top = (int32_t) top, i_rank = (int32_t) rank;
    int32_t i_n = (int32_t) n;
    void * args[] = {&lp_a, &i_stride, &i_top, &h_a, &pr_a, &su_a, &i_rank, &an_a, &i_n,
                     &id_a, &co_a};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_dflash_candidate_path, 1, 1, 1, (unsigned) rank, 1, 1, 0,
                    (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_elem_add64(int64_t x, int64_t y, int64_t n, int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sx = 0;
    bi_slot * sy = 0;
    int32_t rc = res_size(x, &sx, rows * n * 4);
    if (rc != 0) return rc;
    rc = res_size(y, &sy, rows * n * 4);
    if (rc != 0) return rc;
    int64_t x_addr = sx->address, y_addr = sy->address, i_n = n, i_rows = rows;
    void * args[] = {&x_addr, &y_addr, &i_n, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_elem_add64, 32, (unsigned) rows, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_elem_silu64(int64_t d, int64_t g, int64_t u, int64_t n, int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sd = 0;
    bi_slot * sg = 0;
    bi_slot * su = 0;
    int32_t rc = res_size(d, &sd, rows * n * 4);
    if (rc != 0) return rc;
    rc = res_size(g, &sg, rows * n * 4);
    if (rc != 0) return rc;
    rc = res_size(u, &su, rows * n * 4);
    if (rc != 0) return rc;
    int64_t d_addr = sd->address, g_addr = sg->address, u_addr = su->address;
    int64_t i_n = n, i_rows = rows;
    void * args[] = {&g_addr, &u_addr, &d_addr, &i_n, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_elem_silu64, 64, (unsigned) rows, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_gate64(int64_t o, int64_t s, int64_t goff, int64_t n, int64_t qrows, int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * so = 0;
    bi_slot * ss = 0;
    int32_t rc = res_size(o, &so, rows * n * 4);
    if (rc != 0) return rc;
    rc = res_size(s, &ss, rows * qrows * 4);
    if (rc != 0) return rc;
    int64_t o_addr = so->address, s_addr = ss->address;
    int64_t i_n = n, i_rows = rows, i_qrows = qrows;
    void * args[] = {&o_addr, &s_addr, &goff, &i_n, &i_qrows, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_res_gate64, 32, (unsigned) rows, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_copy64(int64_t d, int64_t doff, int64_t s, int64_t soff, int64_t n,
                      int64_t drows, int64_t srows, int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sd = 0;
    bi_slot * ss = 0;
    int32_t rc = res_size(d, &sd, rows * drows * 4);
    if (rc != 0) return rc;
    rc = res_size(s, &ss, rows * srows * 4);
    if (rc != 0) return rc;
    int64_t d_addr = sd->address, s_addr = ss->address;
    int64_t i_n = n, i_drows = drows, i_srows = srows, i_rows = rows;
    void * args[] = {&d_addr, &doff, &s_addr, &soff, &i_n, &i_drows, &i_srows, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_res_copy64, 32, (unsigned) rows, 1, 256, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_res_qk64(int64_t q, int64_t k, int64_t src, int64_t src_rows,
                    int64_t koff, int64_t krows, int64_t qscale_bits, int64_t cos, int64_t sin,
                    int64_t dim, int64_t nq, int64_t nk, int64_t rope, int64_t eps_bits,
                    int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (dim <= 0 || dim % 2 != 0 || nq <= 0 || nk <= 0 || rows <= 0 || rows > bi_rows_max() || krows < nk * dim) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sq = 0;
    bi_slot * sk = 0;
    bi_slot * ss = 0;
    bi_slot * sc = 0;
    bi_slot * sn = 0;
    int32_t rc = res_size(q, &sq, rows * nq * dim * 4);
    if (rc != 0) return rc;
    rc = res_size(k, &sk, rows * krows * 4);
    if (rc != 0) return rc;
    rc = res_size(src, &ss, rows * src_rows * 4);
    if (rc != 0) return rc;
    rc = res_size(cos, &sc, rows * (dim / 2) * 4);
    if (rc != 0) return rc;
    rc = res_size(sin, &sn, rows * (dim / 2) * 4);
    if (rc != 0) return rc;
    int64_t q_addr = sq->address, k_addr = sk->address, s_addr = ss->address;
    int64_t c_addr = sc->address, n_addr = sn->address;
    int64_t i_src_rows = src_rows, i_krows = krows, i_dim = dim, i_nq = nq, i_nk = nk, i_rope = rope;
    int64_t i_rows = rows;
    float qscale, eps;
    int64_t qb = qscale_bits, eb = eps_bits;
    memcpy(&qscale, &qb, sizeof(float));
    memcpy(&eps, &eb, sizeof(float));
    void * args[] = {&q_addr, &k_addr, &s_addr, &i_src_rows, &koff, &i_krows, &qscale,
                     &c_addr, &n_addr, &i_dim, &i_nq, &i_nk, &i_rope, &eps, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t blocks = nq + nk;
    /* 128 threads a block: one block is one head row of `dim` floats (128 for this
     * model's HEAD_DIM), the same launch geometry as the single-position res_qk and
     * the 8-position res_qk8 (both 128 threads).  1024 threads made 28 of 32 warps
     * per block idle in the row reduction and pushed the 2176-block call to 6.4
     * waves of blocks instead of 0.8.  The kernel's in-block loop (`i += blockDim.x`)
     * still covers any dim, and red[32] covers up to 32 warps. */
    rc = launch(g_kernel_res_qk64, (unsigned) blocks, (unsigned) rows, 1, 128, 1, 1, 0,
                (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}


// s27 BLOOD_PREFILL_FUSE twin of bi_res_norm64 + bi_elem_add64: one launch computes the norm
// into `dst` (when non-zero) and adds it into `x` in place -- the residual add the stock path
// launches separately. Same grid/block, same reduction, same per-element expression, so the
// result is bit-identical to the two stock launches on the same buffers. `src` and `x` must be
// distinct buffers (they are at both call sites in layer_res64).
int32_t bi_res_norm_add64(int64_t x, int64_t s, int64_t w, int64_t dst, int64_t woff,
                          int64_t n, int64_t rows, int64_t eps_bits) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (n <= 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sx = 0;
    bi_slot * ss = 0;
    bi_slot * sw = 0;
    bi_slot * sd = 0;
    int32_t rc = res_size(x, &sx, rows * n * 4);
    if (rc != 0) return rc;
    rc = res_size(s, &ss, rows * n * 4);
    if (rc != 0) return rc;
    if (w != 0) {
        rc = res_size(w, &sw, (woff + n) * 4);
        if (rc != 0) return rc;
    }
    if (dst != 0) {
        rc = res_size(dst, &sd, rows * n * 4);
        if (rc != 0) return rc;
    }
    int64_t x_addr = sx->address, s_addr = ss->address;
    int64_t w_addr = (w != 0) ? sw->address : 0;
    int64_t d_addr = (dst != 0) ? sd->address : 0;
    int64_t i_n = n, i_rows = rows, i_woff = woff;
    float eps;
    int64_t eb = eps_bits;
    memcpy(&eps, &eb, sizeof(float));
    void * args[] = {&x_addr, &s_addr, &w_addr, &d_addr, &i_woff, &i_n, &i_rows, &eps};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_res_norm_add64, 1, (unsigned) rows, 1, 1024, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// s27 BLOOD_PREFILL_FUSE twin of bi_res_qk64 + bi_res_copy64: the value copy rides the qk
// launch as `nk` extra blocks (grid.x = nq + 2*nk). The q/k arms are bi_res_qk64's verbatim;
// the v arm copies the same range res_copy64 copied, one block a head row, so the result is
// bit-identical to the two stock launches on the same buffers.
int32_t bi_res_qkv64(int64_t q, int64_t k, int64_t src, int64_t src_rows,
                     int64_t koff, int64_t krows, int64_t voff, int64_t vsoff,
                     int64_t qscale_bits, int64_t cos, int64_t sin,
                     int64_t dim, int64_t nq, int64_t nk, int64_t rope, int64_t eps_bits,
                     int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (dim <= 0 || dim % 2 != 0 || nq <= 0 || nk <= 0 || rows <= 0 || rows > bi_rows_max()
        || krows < nk * dim) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (voff < 0 || vsoff < 0 || krows < voff + nk * dim || src_rows < vsoff + nk * dim) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sq = 0;
    bi_slot * sk = 0;
    bi_slot * ss = 0;
    bi_slot * sc = 0;
    bi_slot * sn = 0;
    int32_t rc = res_size(q, &sq, rows * nq * dim * 4);
    if (rc != 0) return rc;
    rc = res_size(k, &sk, rows * krows * 4);
    if (rc != 0) return rc;
    rc = res_size(src, &ss, rows * src_rows * 4);
    if (rc != 0) return rc;
    rc = res_size(cos, &sc, rows * (dim / 2) * 4);
    if (rc != 0) return rc;
    rc = res_size(sin, &sn, rows * (dim / 2) * 4);
    if (rc != 0) return rc;
    int64_t q_addr = sq->address, k_addr = sk->address, s_addr = ss->address;
    int64_t c_addr = sc->address, n_addr = sn->address;
    int64_t i_src_rows = src_rows, i_krows = krows, i_koff = koff, i_voff = voff, i_vsoff = vsoff;
    int64_t i_dim = dim, i_nq = nq, i_nk = nk, i_rope = rope;
    int64_t i_rows = rows;
    float qscale, eps;
    int64_t qb = qscale_bits, eb = eps_bits;
    memcpy(&qscale, &qb, sizeof(float));
    memcpy(&eps, &eb, sizeof(float));
    void * args[] = {&q_addr, &k_addr, &s_addr, &i_src_rows, &i_koff, &i_krows, &i_voff, &i_vsoff,
                     &qscale, &c_addr, &n_addr, &i_dim, &i_nq, &i_nk, &i_rope, &eps, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_res_qkv64, (unsigned) (nq + 2 * nk), (unsigned) rows, 1, 128, 1, 1, 0,
                (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_kv_put_b64(int64_t cells, int64_t scales, int64_t kv, int64_t pos0, int64_t cap,
                      int64_t rows, int64_t fp4) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (cap <= 0 || pos0 < 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sc = 0;
    bi_slot * ss = 0;
    bi_slot * sk = 0;
    // vibe/spec-i16-fix: the last arg is the format code (0 int8, 1 NVFP4, 2 int16), not a
    // boolean -- the fmt-2 arm of the kernel needs cap*1024 cell bytes and cap*16 scale bytes,
    // and the old `fp4 ? ... : ...` checks demanded cap*32 scales for fmt 2, refusing every
    // batched int16 put with BI_ERR_SIZE_MISMATCH (-5, seen as CopyFailed{code:-5} served).
    int32_t rc = res_size(cells, &sc, cap * (fp4 == 1 ? 256 : (fp4 == 2 ? 1024 : 512)));
    if (rc != 0) return rc;
    rc = res_size(scales, &ss, cap * (fp4 == 1 ? 32 : 16));
    if (rc != 0) return rc;
    rc = res_size(kv, &sk, rows * 512 * 4);
    if (rc != 0) return rc;
    int64_t c_addr = sc->address, s_addr = ss->address, k_addr = sk->address;
    int64_t i_pos = pos0, i_cap = cap, i_rows = rows;
    void * args[] = {&c_addr, &s_addr, &k_addr, &i_pos, &i_cap, &i_rows, &fp4};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_kv_put_b64, (unsigned) rows, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_kv_snap_b64(int64_t cells, int64_t scales, int64_t snap_cells, int64_t snap_scales,
                       int64_t pos0, int64_t cap, int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (cap <= 0 || pos0 < 0 || rows <= 0 || rows > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sc = 0;
    bi_slot * ss = 0;
    bi_slot * san = 0;
    bi_slot * sas = 0;
    int32_t rc = res_size(cells, &sc, cap * 512);
    if (rc != 0) return rc;
    rc = res_size(scales, &ss, cap * 16);
    if (rc != 0) return rc;
    rc = res_size(snap_cells, &san, rows * 512);
    if (rc != 0) return rc;
    rc = res_size(snap_scales, &sas, rows * 16);
    if (rc != 0) return rc;
    int64_t c_addr = sc->address, s_addr = ss->address;
    int64_t san_addr = san->address, sas_addr = sas->address;
    int64_t i_pos = pos0, i_cap = cap, i_rows = rows;
    void * args[] = {&c_addr, &s_addr, &san_addr, &sas_addr, &i_pos, &i_cap, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_kv_snap_b64, (unsigned) rows, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// Fold the group partials of a chunk-64 attention call, one block a (position, head).
int32_t bi_kv_attn_combine_p64b(int64_t part, int64_t out, int64_t groups, int64_t npos) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (groups <= 0 || npos <= 0 || npos > bi_rows_max()) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sp = 0;
    bi_slot * so = 0;
    int32_t rc = res_size(part, &sp, npos * 32 * groups * 130 * 4);
    if (rc != 0) return rc;
    rc = res_size(out, &so, npos * 32 * 128 * 4);
    if (rc != 0) return rc;
    int64_t p_addr = sp->address, o_addr = so->address;
    void * args[] = {&p_addr, &o_addr, &groups, &npos};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_kv_combine_p64b, (unsigned) (32 * npos), 1, 1, 128, 1, 1, 0,
                (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// --- chunk-64 (P1) loop / lora / copy launchers ---
int32_t bi_copy_flat64(int64_t dst, int64_t doff, int64_t src, int64_t soff, int64_t n) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    bi_slot * sd = resolve(dst);
    bi_slot * ss = resolve(src);
    if (sd == 0 || ss == 0) return BI_ERR_UNKNOWN_HANDLE;
    if (n <= 0 || doff < 0 || soff < 0) return BI_ERR_SIZE_MISMATCH;
    if ((bi_size_t) sd->bytes < (bi_size_t) ((doff + n) * 4) ||
        (bi_size_t) ss->bytes < (bi_size_t) ((soff + n) * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t d_addr = sd->address, s_addr = ss->address;
    int64_t i_n = n;
    void * args[] = {&d_addr, &doff, &s_addr, &soff, &i_n};
    unsigned gx = (unsigned) ((n + 255) / 256);
    return bi_launch_elem(g_kernel_copy_flat64, gx, 256u, args);
}

static int32_t bi_launch_3d(void * fn, unsigned gx, unsigned gy, unsigned gz,
                            unsigned threads, void ** args) {
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) return BI_ERR_NO_NVRTC;
    int rc = launch(fn, gx, gy, gz, threads, 1, 1, 0, (void *) stream(), args, 0);
    return rc != 0 ? BI_ERR_KERNEL_LAUNCH : 0;
}

int32_t bi_loop_mixer_64(int64_t r, int64_t m, int64_t norm, int64_t mix_a, int64_t mix_b,
                         int64_t gamma, int64_t gamma_p, int64_t gamma_r,
                         int64_t dkap, int64_t dkap_p, int64_t dkap_r,
                         int64_t h, int64_t rank, int64_t amp_bits, int64_t eps_bits,
                         int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (h <= 0 || rank <= 0 || rank > 32 || (h % 16) != 0 || rows <= 0 || rows > bi_rows_max())
        return BI_ERR_SIZE_MISMATCH;
    bi_slot * sr = resolve(r), * sm = resolve(m);
    if (sr == 0 || sm == 0) return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sr->bytes < (bi_size_t) (rows * h * 4) ||
        (bi_size_t) sm->bytes < (bi_size_t) (rows * h * 4))
        return BI_ERR_SIZE_MISMATCH;
    int64_t ws[9] = {norm, mix_a, mix_b, gamma, gamma_p, gamma_r, dkap, dkap_p, dkap_r};
    bi_slot * sw[9];
    for (int k = 0; k < 9; k++) {
        sw[k] = resolve(ws[k]);
        if (sw[k] == 0) return BI_ERR_UNKNOWN_HANDLE;
    }
    if ((bi_size_t) sw[0]->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) sw[1]->bytes < (bi_size_t) (rank * h * 4) ||
        (bi_size_t) sw[2]->bytes < (bi_size_t) (h * rank * 4))
        return BI_ERR_SIZE_MISMATCH;
    for (int k = 3; k < 9; k++)
        if ((bi_size_t) sw[k]->bytes < (bi_size_t) (h * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t r_addr = sr->address, m_addr = sm->address, w_addr[9];
    for (int k = 0; k < 9; k++) w_addr[k] = sw[k]->address;
    float amp, eps;
    int64_t ab = amp_bits, eb = eps_bits;
    memcpy(&amp, &ab, sizeof(float));
    memcpy(&eps, &eb, sizeof(float));
    int i_rows = (int) rows;
    void * args[] = {&r_addr, &m_addr, &w_addr[0], &w_addr[1], &w_addr[2],
                     &w_addr[3], &w_addr[4], &w_addr[5], &w_addr[6], &w_addr[7], &w_addr[8],
                     &h, &rank, &amp, &eps, &i_rows};
    return bi_launch_3d(g_kernel_loop_mixer_64, 1, (unsigned) rows, 1, 512u, args);
}

int32_t bi_loop_entry_64(int64_t r, int64_t a, int64_t m,
                         int64_t norm_s, int64_t norm_a, int64_t entry_a, int64_t entry_b,
                         int64_t gs_b, int64_t gs_p, int64_t gs_r,
                         int64_t gm_b, int64_t gm_p, int64_t gm_r,
                         int64_t h, int64_t rank, int64_t amp_bits, int64_t eps_bits,
                         int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (h <= 0 || rank <= 0 || rank > 32 || (h % 16) != 0 || rows <= 0 || rows > bi_rows_max())
        return BI_ERR_SIZE_MISMATCH;
    bi_slot * sr = resolve(r), * sa = resolve(a), * sm = resolve(m);
    if (sr == 0 || sa == 0 || sm == 0) return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sr->bytes < (bi_size_t) (rows * h * 4) ||
        (bi_size_t) sa->bytes < (bi_size_t) (rows * h * 4) ||
        (bi_size_t) sm->bytes < (bi_size_t) (rows * h * 4))
        return BI_ERR_SIZE_MISMATCH;
    int64_t ws[9] = {norm_s, norm_a, entry_a, entry_b, gs_b, gs_p, gs_r, gm_b, gm_p};
    int64_t ws2[1] = {gm_r};
    (void) ws2;
    bi_slot * sw[10];
    for (int k = 0; k < 9; k++) {
        sw[k] = resolve(ws[k]);
        if (sw[k] == 0) return BI_ERR_UNKNOWN_HANDLE;
    }
    sw[9] = resolve(gm_r);
    if (sw[9] == 0) return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sw[0]->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) sw[1]->bytes < (bi_size_t) (h * 4) ||
        (bi_size_t) sw[2]->bytes < (bi_size_t) (2 * rank * h * 4) ||
        (bi_size_t) sw[3]->bytes < (bi_size_t) (h * rank * 4))
        return BI_ERR_SIZE_MISMATCH;
    for (int k = 4; k < 10; k++)
        if ((bi_size_t) sw[k]->bytes < (bi_size_t) (h * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t r_addr = sr->address, a_addr = sa->address, m_addr = sm->address, w_addr[10];
    for (int k = 0; k < 10; k++) w_addr[k] = sw[k]->address;
    float amp, eps;
    int64_t ab = amp_bits, eb = eps_bits;
    memcpy(&amp, &ab, sizeof(float));
    memcpy(&eps, &eb, sizeof(float));
    int i_rows = (int) rows;
    void * args[] = {&r_addr, &a_addr, &m_addr,
                     &w_addr[0], &w_addr[1], &w_addr[2], &w_addr[3],
                     &w_addr[4], &w_addr[5], &w_addr[6], &w_addr[7], &w_addr[8], &w_addr[9],
                     &h, &rank, &amp, &eps, &i_rows};
    return bi_launch_3d(g_kernel_loop_entry_64, 1, (unsigned) rows, 1, 512u, args);
}

int32_t bi_res_lora_a3_64(int64_t h, int64_t x, int64_t a0, int64_t a1, int64_t a2,
                          int64_t gate, int64_t goff, int64_t k, int64_t rank,
                          int64_t rows, int64_t hrows, int64_t xrows, int64_t grows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (rank <= 0 || rank > 32 || k <= 0 || rows <= 0 || rows > bi_rows_max()) return BI_ERR_SIZE_MISMATCH;
    bi_slot * sh = resolve(h), * sx = resolve(x), * sg = resolve(gate);
    bi_slot * sa[3] = {resolve(a0), resolve(a1), resolve(a2)};
    if (sh == 0 || sx == 0 || sg == 0 || sa[0] == 0 || sa[1] == 0 || sa[2] == 0)
        return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sh->bytes < (bi_size_t) (rows * hrows * 4) ||
        (bi_size_t) sx->bytes < (bi_size_t) (rows * xrows * 4) ||
        (bi_size_t) sg->bytes < (bi_size_t) (rows * grows * 4))
        return BI_ERR_SIZE_MISMATCH;
    for (int kk = 0; kk < 3; kk++)
        if ((bi_size_t) sa[kk]->bytes < (bi_size_t) (rank * k * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t h_addr = sh->address, x_addr = sx->address, g_addr = sg->address;
    int64_t a_addr[3] = {sa[0]->address, sa[1]->address, sa[2]->address};
    int i_k = (int) k, i_rank = (int) rank, i_rows = (int) rows;
    void * args[] = {&h_addr, &x_addr, &a_addr[0], &a_addr[1], &a_addr[2], &g_addr,
                     &goff, &i_k, &i_rank, &i_rows, &hrows, &xrows, &grows};
    return bi_launch_3d(g_kernel_res_lora_a3_64, (unsigned) (3 * rank), (unsigned) rows, 1,
                        256u, args);
}

int32_t bi_res_lora_b3_64(int64_t y, int64_t h, int64_t b0, int64_t b1, int64_t b2,
                          int64_t rank, int64_t out0, int64_t out1, int64_t out2,
                          int64_t yoff0, int64_t yoff1, int64_t yoff2,
                          int64_t widest, int64_t scale_bits,
                          int64_t rows, int64_t yrows, int64_t hrows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (rank <= 0 || rank > 32 || rows <= 0 || rows > bi_rows_max() || widest <= 0)
        return BI_ERR_SIZE_MISMATCH;
    bi_slot * sy = resolve(y), * sh = resolve(h);
    bi_slot * sb[3] = {resolve(b0), resolve(b1), resolve(b2)};
    if (sy == 0 || sh == 0 || sb[0] == 0 || sb[1] == 0 || sb[2] == 0)
        return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sy->bytes < (bi_size_t) (rows * yrows * 4) ||
        (bi_size_t) sh->bytes < (bi_size_t) (rows * hrows * 4))
        return BI_ERR_SIZE_MISMATCH;
    int64_t outs3[3] = {out0, out1, out2};
    for (int kk = 0; kk < 3; kk++)
        if ((bi_size_t) sb[kk]->bytes < (bi_size_t) (outs3[kk] * rank * 4))
            return BI_ERR_SIZE_MISMATCH;
    int64_t y_addr = sy->address, h_addr = sh->address;
    int64_t b_addr[3] = {sb[0]->address, sb[1]->address, sb[2]->address};
    int i_rank = (int) rank, i_out0 = (int) out0, i_out1 = (int) out1, i_out2 = (int) out2;
    float scale;
    int64_t sb2 = scale_bits;
    memcpy(&scale, &sb2, sizeof(float));
    int64_t per = (widest + 255) / 256;
    if (per > (int64_t) MAX_GRID) per = (int64_t) MAX_GRID;
    int i_per = (int) per, i_rows = (int) rows;
    void * args[] = {&y_addr, &h_addr, &b_addr[0], &b_addr[1], &b_addr[2],
                     &i_rank, &i_out0, &i_out1, &i_out2, &yoff0, &yoff1, &yoff2,
                     &i_per, &scale, &i_rows, &yrows, &hrows};
    return bi_launch_3d(g_kernel_res_lora_b3_64, (unsigned) (3 * per), 1, (unsigned) rows,
                        256u, args);
}

int32_t bi_res_lora_a2_64(int64_t h, int64_t x, int64_t a0, int64_t a1,
                          int64_t gate, int64_t goff, int64_t k, int64_t rank,
                          int64_t rows, int64_t hrows, int64_t xrows, int64_t grows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (rank <= 0 || rank > 32 || k <= 0 || rows <= 0 || rows > bi_rows_max()) return BI_ERR_SIZE_MISMATCH;
    bi_slot * sh = resolve(h), * sx = resolve(x), * sg = resolve(gate);
    bi_slot * sa0 = resolve(a0), * sa1 = resolve(a1);
    if (sh == 0 || sx == 0 || sg == 0 || sa0 == 0 || sa1 == 0) return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sh->bytes < (bi_size_t) (rows * hrows * 4) ||
        (bi_size_t) sx->bytes < (bi_size_t) (rows * xrows * 4) ||
        (bi_size_t) sg->bytes < (bi_size_t) (rows * grows * 4) ||
        (bi_size_t) sa0->bytes < (bi_size_t) (rank * k * 4) ||
        (bi_size_t) sa1->bytes < (bi_size_t) (rank * k * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t h_addr = sh->address, x_addr = sx->address, g_addr = sg->address;
    int64_t a0_addr = sa0->address, a1_addr = sa1->address;
    int i_k = (int) k, i_rank = (int) rank, i_rows = (int) rows;
    void * args[] = {&h_addr, &x_addr, &a0_addr, &a1_addr, &g_addr,
                     &goff, &i_k, &i_rank, &i_rows, &hrows, &xrows, &grows};
    return bi_launch_3d(g_kernel_res_lora_a2_64, (unsigned) (2 * rank), (unsigned) rows, 1,
                        256u, args);
}

int32_t bi_res_lora_b2_64(int64_t y0, int64_t y1, int64_t h, int64_t b0, int64_t b1,
                          int64_t rank, int64_t out, int64_t yoff, int64_t scale_bits,
                          int64_t rows, int64_t yrows, int64_t hrows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (rank <= 0 || rank > 32 || out <= 0 || rows <= 0 || rows > bi_rows_max())
        return BI_ERR_SIZE_MISMATCH;
    bi_slot * sy0 = resolve(y0), * sy1 = resolve(y1), * sh = resolve(h);
    bi_slot * sb0 = resolve(b0), * sb1 = resolve(b1);
    if (sy0 == 0 || sy1 == 0 || sh == 0 || sb0 == 0 || sb1 == 0)
        return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sy0->bytes < (bi_size_t) (rows * yrows * 4) ||
        (bi_size_t) sy1->bytes < (bi_size_t) (rows * yrows * 4) ||
        (bi_size_t) sh->bytes < (bi_size_t) (rows * hrows * 4) ||
        (bi_size_t) sb0->bytes < (bi_size_t) (out * rank * 4) ||
        (bi_size_t) sb1->bytes < (bi_size_t) (out * rank * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t y0_addr = sy0->address, y1_addr = sy1->address, h_addr = sh->address;
    int64_t b0_addr = sb0->address, b1_addr = sb1->address;
    int64_t per = (out + 255) / 256;
    if (per > (int64_t) MAX_GRID) per = (int64_t) MAX_GRID;
    int i_rank = (int) rank, i_out = (int) out, i_per = (int) per, i_rows = (int) rows;
    float scale;
    int64_t sb2 = scale_bits;
    memcpy(&scale, &sb2, sizeof(float));
    void * args[] = {&y0_addr, &y1_addr, &h_addr, &b0_addr, &b1_addr,
                     &i_rank, &i_out, &i_per, &yoff, &scale, &i_rows, &yrows, &hrows};
    return bi_launch_3d(g_kernel_res_lora_b2_64, (unsigned) (2 * per), 1, (unsigned) rows,
                        256u, args);
}

int32_t bi_res_lora_a_64(int64_t h, int64_t x, int64_t a, int64_t gate,
                         int64_t goff, int64_t k, int64_t rank,
                         int64_t rows, int64_t hrows, int64_t xrows, int64_t grows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (rank <= 0 || rank > 32 || k <= 0 || rows <= 0 || rows > bi_rows_max()) return BI_ERR_SIZE_MISMATCH;
    bi_slot * sh = resolve(h), * sx = resolve(x), * sg = resolve(gate), * sa = resolve(a);
    if (sh == 0 || sx == 0 || sg == 0 || sa == 0) return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sh->bytes < (bi_size_t) (rows * hrows * 4) ||
        (bi_size_t) sx->bytes < (bi_size_t) (rows * xrows * 4) ||
        (bi_size_t) sg->bytes < (bi_size_t) (rows * grows * 4) ||
        (bi_size_t) sa->bytes < (bi_size_t) (rank * k * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t h_addr = sh->address, x_addr = sx->address, g_addr = sg->address, a_addr = sa->address;
    int i_k = (int) k, i_rank = (int) rank, i_rows = (int) rows;
    void * args[] = {&h_addr, &x_addr, &a_addr, &g_addr,
                     &goff, &i_k, &i_rank, &i_rows, &hrows, &xrows, &grows};
    return bi_launch_3d(g_kernel_res_lora_a_64, (unsigned) rank, (unsigned) rows, 1,
                        256u, args);
}

int32_t bi_res_lora_b_64(int64_t y, int64_t h, int64_t b, int64_t rank, int64_t out,
                         int64_t yoff, int64_t scale_bits,
                         int64_t rows, int64_t yrows, int64_t hrows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) return ready;
    if (rank <= 0 || rank > 32 || out <= 0 || rows <= 0 || rows > bi_rows_max())
        return BI_ERR_SIZE_MISMATCH;
    bi_slot * sy = resolve(y), * sh = resolve(h), * sb = resolve(b);
    if (sy == 0 || sh == 0 || sb == 0) return BI_ERR_UNKNOWN_HANDLE;
    if ((bi_size_t) sy->bytes < (bi_size_t) (rows * yrows * 4) ||
        (bi_size_t) sh->bytes < (bi_size_t) (rows * hrows * 4) ||
        (bi_size_t) sb->bytes < (bi_size_t) (out * rank * 4)) return BI_ERR_SIZE_MISMATCH;
    int64_t y_addr = sy->address, h_addr = sh->address, b_addr = sb->address;
    int i_rank = (int) rank, i_out = (int) out, i_rows = (int) rows;
    float scale;
    int64_t sb2 = scale_bits;
    memcpy(&scale, &sb2, sizeof(float));
    unsigned gx = (unsigned) ((out + 255) / 256);
    if (gx > MAX_GRID) gx = MAX_GRID;
    void * args[] = {&y_addr, &h_addr, &b_addr, &i_rank, &i_out, &yoff, &scale,
                     &i_rows, &yrows, &hrows};
    return bi_launch_3d(g_kernel_res_lora_b_64, gx, (unsigned) rows, 1, 256u, args);
}

