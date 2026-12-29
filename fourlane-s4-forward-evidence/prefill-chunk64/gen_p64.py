#!/usr/bin/env python3
"""Splice the wide-chunk prefill weight kernel (P1, gemm_nvfp4_p64 geometry E)
into the shim + FFI.

Adds/refreshes, idempotently:
  * BI_P64_SRC       -- the CUDA source (p64_kernel.cu: p64_cvt_x +
                        gemm_nvfp4_p64 geometry E) as a C string literal
                        (an existing literal is replaced when it differs)
  * the source into bi_src_parts (after BI_W4A16_SRC)
  * g_kernel_p64_cvt_x / g_kernel_gemm_p64 registration in bi_kernels_init
  * bi_gemm_nvfp4_p64 -- the launcher: lazily-grown f16 x scratch (g_p64_xh),
                        p64_cvt_x then gemm_nvfp4_p64 (512 threads, dynamic
                        smem 71,680 B, cuFuncSetAttribute opt-in once)
  * cuda.Gpu.gemm_nvfp4_p64 (declaration + body), sys.blood extern, package.blood entry

--apply splices; without it the script only reports.
"""
import argparse
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROTO = os.path.join(ROOT, "prototype")
SHIM = os.path.join(PROTO, "vendor", "cuda", "shim.c")
CUDA = os.path.join(PROTO, "vendor", "cuda", "cuda.blood")
SYS = os.path.join(PROTO, "vendor", "cuda", "sys.blood")
PKG = os.path.join(PROTO, "vendor", "cuda", "package.blood")
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p64_kernel.cu")
MARKER = "BI_P64_SRC"

P64_SMEM = 92160
P64_THREADS = 512
P64_RS = 128


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def kernel_literal():
    src = open(KERNEL).read()
    return ("// --- P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64, geometry E) ---\n"
            "static const char * " + MARKER + " =\n" + c_literal(src) + ";\n")


def replace_literal(text):
    """Replace the BI_P64_SRC definition (if present) with the current kernel."""
    m = re.search(r"(?:// --- P1 wide-chunk prefill weight kernel[^\n]*\n)?static const char \* " + MARKER + r" =\n", text)
    if m:
        i = m.start()
        j = text.index(";\n", m.end()) + 2
        old = text[i:j]
        new = kernel_literal()
        if old != new:
            text = text[:i] + new + text[j:]
            print("replaced BI_P64_SRC literal")
        return text
    anchor = "static int32_t bi_kernels_init(void) {"
    assert anchor in text
    return text.replace(anchor, kernel_literal() + "\n" + anchor, 1)


def splice_shim(text):
    text = replace_literal(text)
    old = "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, 0};"
    if old in text and "BI_P64_SRC" not in text.split("bi_src_parts")[1][:300]:
        text = text.replace(old, "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_P64_SRC, 0};", 1)
        print("added BI_P64_SRC to bi_src_parts")
    old = "static void * g_kernel_gemm_w4a16 = 0;\n"
    if "g_kernel_gemm_p64" not in text:
        assert old in text
        text = text.replace(old, old + "static void * g_kernel_p64_cvt_x = 0;\nstatic void * g_kernel_gemm_p64 = 0;\n", 1)
    old = "    void * fn_gemm_w4a16 = 0;\n"
    if "fn_gemm_p64" not in text:
        assert old in text
        text = text.replace(old, old + "    void * fn_p64_cvt_x = 0;\n    void * fn_gemm_p64 = 0;\n", 1)
    old = '        || cu_fn(&fn_gemm_w4a16, mod, "gemm_nvfp4_w4a16") != 0\n'
    if "fn_gemm_p64, mod" not in text:
        assert old in text
        text = text.replace(old, old + '        || cu_fn(&fn_p64_cvt_x, mod, "p64_cvt_x") != 0\n        || cu_fn(&fn_gemm_p64, mod, "gemm_nvfp4_p64") != 0\n', 1)
    old = "    g_kernel_gemm_w4a16 = fn_gemm_w4a16;\n"
    if "g_kernel_gemm_p64 = fn_gemm_p64;" not in text:
        assert old in text
        text = text.replace(old, old + "    g_kernel_p64_cvt_x = fn_p64_cvt_x;\n    g_kernel_gemm_p64 = fn_gemm_p64;\n", 1)
    launcher = """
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
"""

    # the launcher block (bi_p64_pick_ks + bi_gemm_nvfp4_p64, with its
    # g_p64_xh/ws/tk globals) is refreshed in place: replace from the first
    # g_p64_xh definition through the end of bi_gemm_nvfp4_p64 when it differs.
    beg = "static void * g_p64_xh = 0;"
    endm = "\nstatic int64_t bi_w4_pick_ks("
    if beg in text and "int32_t bi_gemm_nvfp4_p64(" in text:
        i = text.index(beg)
        # back up to the comment block that introduces the launcher (the first
        # line starting with "// P1 wide-chunk prefill weight kernel")
        j = text.rindex("// P1 wide-chunk prefill weight kernel", 0, i)
        k = text.index(endm, i)
        old = text[j:k]
        new = launcher.strip("\n")
        if old != new:
            text = text[:j] + new + text[k:]
            print("replaced p64 launcher")
        return text
    anchor = "static int64_t bi_w4_pick_ks("
    if "int32_t bi_gemm_nvfp4_p64(" not in text:
        assert anchor in text
        text = text.replace(anchor, launcher + "\n" + anchor, 1)
        print("inserted launcher")
    return text


def splice_cuda(text):
    decl = ("    /// P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64, geometry E): up to 64\n"
            "    /// tokens through one weight pass (`tokens` 1..64, one block per 128 rows).\n"
            "    fn gemm_nvfp4_p64(codes: Buffer, scales: Buffer, x: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error }\n")
    if "fn gemm_nvfp4_p64(" not in text:
        anchor = "    fn gemm_nvfp4_w4a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer, x3: Buffer, rows: u64, cols: u64, ts: f32, ks: u64) fails { Error }\n"
        assert anchor in text
        text = text.replace(anchor, anchor + decl, 1)
        print("cuda.blood decl")
    body = ("""    /// P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64, geometry E): 128-row
    /// block x CS=2 column halves, all <= 64 tokens in one weight pass.  x is
    /// [tokens][cols] f32, y is [tokens][rows] f32, both row-major.
    fn gemm_nvfp4_p64(codes: Buffer, scales: Buffer, x: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error } {
        if cols % 16u64 != 0u64 {
            fail Error.SizeMismatch { expected: cols, actual: 16u64 }
        }
        if tokens == 0u64 || tokens > 64u64 {
            fail Error.SizeMismatch { expected: tokens, actual: 64u64 }
        }
        if rows * (cols / 2u64) > codes.bytes || rows * (cols / 16u64) > scales.bytes {
            fail Error.SizeMismatch { expected: rows * (cols / 2u64), actual: codes.bytes }
        }
        if tokens * cols * 4u64 > x.bytes || tokens * rows * 4u64 > y.bytes {
            fail Error.SizeMismatch { expected: tokens * rows * 4u64, actual: y.bytes }
        }
        let rc = Sys.bi_gemm_nvfp4_p64(codes.handle.to_i64(), scales.handle.to_i64(),
            x.handle.to_i64(), y.handle.to_i64(), rows.to_i64(), cols.to_i64(),
            ts.to_bits().to_i64(), tokens.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }
""")
    marker = "fn gemm_nvfp4_p64(codes: Buffer, scales: Buffer, x: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error } {"
    if marker not in text:
        anchor = "fn gemm_nvfp4_w4a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer, x3: Buffer, rows: u64, cols: u64, ts: f32, ks: u64) fails { Error } {"
        # find the body of w4a16 and insert after it: simpler, insert before the w4a16 def
        assert anchor in text
        text = text.replace(anchor, body + "\n" + anchor, 1)
        print("cuda.blood body")
    return text


def splice_sys(text):
    decl = ("    priv fn bi_gemm_nvfp4_p64(codes: i64, scales: i64, x: i64, y: i64,\n"
            "                            rows: i64, cols: i64, ts_bits: i64, tokens: i64) -> i32 = \"bi_gemm_nvfp4_p64\";\n")
    if "bi_gemm_nvfp4_p64" not in text:
        anchor = "    priv fn bi_gemm_nvfp4_w4a16("
        i = text.index(anchor)
        j = text.index("\n", text.index(";", i)) + 1
        text = text[:j] + decl + text[j:]
        print("sys.blood extern")
    return text


def splice_pkg(text):
    if '"bi_gemm_nvfp4_p64"' not in text:
        anchor = '            "bi_gemm_nvfp4_w4a16",\n'
        assert anchor in text
        text = text.replace(anchor, anchor + '            "bi_gemm_nvfp4_p64",\n', 1)
        print("package.blood symbol")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    shim = open(SHIM).read()
    cuda = open(CUDA).read()
    sysb = open(SYS).read()
    pkg = open(PKG).read()
    n_shim = splice_shim(shim)
    n_cuda = splice_cuda(cuda)
    n_sys = splice_sys(sysb)
    n_pkg = splice_pkg(pkg)
    if a.apply:
        for path, new, old in ((SHIM, n_shim, shim), (CUDA, n_cuda, cuda), (SYS, n_sys, sysb), (PKG, n_pkg, pkg)):
            if new != old:
                open(path, "w").write(new)
                print("wrote", path)
    else:
        print("dry run: shim changed" if n_shim != shim else "dry run: shim unchanged")


if __name__ == "__main__":
    main()
