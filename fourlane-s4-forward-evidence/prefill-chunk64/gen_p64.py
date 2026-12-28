#!/usr/bin/env python3
"""Splice the wide-chunk prefill weight kernel (P1, gemm_nvfp4_p64) into the shim + FFI.

Adds, idempotently:
  * BI_P64_SRC       -- the CUDA source (p64_kernel.cu) as a C string literal
  * the source into bi_src_parts (after BI_W4A16_SRC)
  * g_kernel_gemm_p64 / fn_gemm_p64 registration in bi_kernels_init
  * bi_gemm_nvfp4_p64 -- the launcher (x/y [tokens][cols]/[tokens][rows] f32, 128 threads)
  * cuda.Gpu.gemm_nvfp4_p64 (declaration + body), sys.blood extern, package.blood entry

--apply splices; without it the script only reports.
"""
import argparse
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROTO = os.path.join(ROOT, "prototype")
SHIM = os.path.join(PROTO, "vendor", "cuda", "shim.c")
CUDA = os.path.join(PROTO, "vendor", "cuda", "cuda.blood")
SYS = os.path.join(PROTO, "vendor", "cuda", "sys.blood")
PKG = os.path.join(PROTO, "vendor", "cuda", "package.blood")
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p64_kernel.cu")
MARKER = "BI_P64_SRC"


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def kernel_literal():
    src = open(KERNEL).read()
    return ("// --- P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64): NT token tiles ---\n"
            "static const char * " + MARKER + " =\n" + c_literal(src) + ";\n")


def splice_shim(text):
    if "static const char * " + MARKER not in text:
        anchor = "static int32_t bi_kernels_init(void) {"
        assert anchor in text
        text = text.replace(anchor, kernel_literal() + "\n" + anchor, 1)
        print("inserted BI_P64_SRC literal")
    old = "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, 0};"
    if old in text and "BI_P64_SRC" not in text.split("bi_src_parts")[1][:300]:
        text = text.replace(old, "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_P64_SRC, 0};", 1)
        print("added BI_P64_SRC to bi_src_parts")
    old = "static void * g_kernel_gemm_w4a16 = 0;\n"
    if "g_kernel_gemm_p64" not in text:
        assert old in text
        text = text.replace(old, old + "static void * g_kernel_gemm_p64 = 0;\n", 1)
    old = "    void * fn_gemm_w4a16 = 0;\n"
    if "fn_gemm_p64" not in text:
        assert old in text
        text = text.replace(old, old + "    void * fn_gemm_p64 = 0;\n", 1)
    old = '        || cu_fn(&fn_gemm_w4a16, mod, "gemm_nvfp4_w4a16") != 0\n'
    if "fn_gemm_p64, mod" not in text:
        assert old in text
        text = text.replace(old, old + '        || cu_fn(&fn_gemm_p64, mod, "gemm_nvfp4_p64") != 0\n', 1)
    old = "    g_kernel_gemm_w4a16 = fn_gemm_w4a16;\n"
    if "g_kernel_gemm_p64 = fn_gemm_p64;" not in text:
        assert old in text
        text = text.replace(old, old + "    g_kernel_gemm_p64 = fn_gemm_p64;\n", 1)
    launcher = """
// P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64): one weight fragment feeds
// P64_NT (2, 16 tokens) 8-column mma tiles.  Buffers: codes/scales the pack's
// [rows][cols/2] / [rows][cols/16]; x is [tokens][cols] f32 and y is
// [tokens][rows] f32, both row-major and sized by the caller.  128 threads,
// grid (ceil(rows/64), ceil(tokens / (P64_NT*8))).
int32_t bi_gemm_nvfp4_p64(int64_t codes, int64_t scales, int64_t x, int64_t y,
                          int64_t rows, int64_t cols, int64_t ts_bits, int64_t tokens) {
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
    int64_t codes_addr = s_codes->address;
    int64_t scales_addr = s_scales->address;
    int64_t x_addr = s_x->address;
    int64_t y_addr = s_y->address;
    int i_rows = (int) rows;
    int i_cols = (int) cols;
    int i_tokens = (int) tokens;
    float ts;
    memcpy(&ts, &ts_bits, sizeof(float));
    void * args[] = {&codes_addr, &scales_addr, &x_addr, &y_addr,
                     &i_rows, &i_cols, &ts, &i_tokens};
    unsigned gx = (unsigned) ((rows + 63) / 64);
    unsigned gy = (unsigned) ((tokens + 15) / 16);   // P64_NT=2: 16 tokens a block
    int rc = launch(g_kernel_gemm_p64, gx, gy, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}
"""
    anchor = "static int64_t bi_w4_pick_ks("
    if "int32_t bi_gemm_nvfp4_p64(" not in text:
        assert anchor in text
        text = text.replace(anchor, launcher + "\n" + anchor, 1)
        print("inserted launcher")
    return text


def splice_cuda(text):
    decl = ("    /// P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64): NT token tiles of 8\n"
            "    /// tokens through one weight read (`tokens` 1..64, NT=2 -> 16 a block).\n"
            "    fn gemm_nvfp4_p64(codes: Buffer, scales: Buffer, x: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error }\n")
    if "fn gemm_nvfp4_p64(" not in text:
        anchor = "    fn gemm_nvfp4_w4a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer, x3: Buffer, rows: u64, cols: u64, ts: f32, ks: u64) fails { Error }\n"
        assert anchor in text
        text = text.replace(anchor, anchor + decl, 1)
        print("cuda.blood decl")
    body = ("""    /// P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64): one weight fragment feeds
    /// P64_NT (2, 16 tokens) 8-column mma tiles.  x is [tokens][cols] f32, y is
    /// [tokens][rows] f32, both row-major.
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
