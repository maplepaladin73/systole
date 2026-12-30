#!/usr/bin/env python3
"""Splice the 8-lane W4A16 decode weight kernel (P4) into the shim and the Blood FFI.

Adds, idempotently:
  * BI_W8A16_SRC        -- the CUDA source (w8a16_kernel.cu) as a C string literal
  * the source into bi_src_parts (after BI_W4A16_SRC; all helpers are w8_-prefixed
    because every source is concatenated into one TU)
  * g_kernel_gemm_w8a16 / fn_gemm_w8a16 registration in bi_kernels_init
  * bi_gemm_nvfp4_w8a16 -- the launcher (want = 0 auto, >= 1 forced split-K)
  * cuda.Gpu.gemm_nvfp4_w8a16 (declaration + Live body), sys.blood extern,
    package.blood entry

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
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w8a16_kernel.cu")

MARKER = "BI_W8A16_SRC"


def c_literal(text):
    out = []
    for line in text.split("\n"):
        esc = line.replace("\\", "\\\\").replace('"', '\\"')
        out.append('    "' + esc + '\\n"')
    return "\n".join(out)


def kernel_literal():
    src = open(KERNEL).read()
    return (
        "// --- W8A16 eight-lane decode weight kernel (P4): w4a16's mma tile with all 8 N columns live ---\n"
        "static const char * " + MARKER + " =\n" + c_literal(src) + ";\n"
    )


def find_literal_end(text, start):
    """Return the index just past the C statement (literal list + ';') opened at start."""
    i = text.index("=", start) + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\":
                    i += 2
                else:
                    i += 1
            i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif ch == ";":
            return i + 1
        else:
            i += 1
    raise RuntimeError("no end of literal list")


LAUNCHER = r'''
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
'''


def splice_shim(text):
    if MARKER in text:
        print("shim.c: already spliced")
        return text
    anchor = "static const char * BI_W4A16_SRC ="
    start = text.index(anchor)
    end = find_literal_end(text, start)
    text = text[:end] + "\n\n" + kernel_literal() + text[end:]
    print("added " + MARKER)
    old = "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_P64_SRC,"
    assert old in text
    text = text.replace(old, "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_W8A16_SRC, BI_P64_SRC,", 1)
    old = "static void * g_kernel_gemm_w4a16 = 0;\n"
    assert old in text
    text = text.replace(old, old + "static void * g_kernel_gemm_w8a16 = 0;\n", 1)
    old = "    void * fn_gemm_w4a16 = 0;\n"
    assert old in text
    text = text.replace(old, old + "    void * fn_gemm_w8a16 = 0;\n", 1)
    old = '        || cu_fn(&fn_gemm_w4a16, mod, "gemm_nvfp4_w4a16") != 0\n'
    assert old in text
    text = text.replace(old, old + '        || cu_fn(&fn_gemm_w8a16, mod, "gemm_nvfp4_w8a16") != 0\n', 1)
    old = "    g_kernel_gemm_w4a16 = fn_gemm_w4a16;\n"
    assert old in text
    text = text.replace(old, old + "    g_kernel_gemm_w8a16 = fn_gemm_w8a16;\n", 1)
    anchor = "int32_t bi_gemm_nvfp4_k4t("
    assert anchor in text
    text = text.replace(anchor, LAUNCHER.lstrip("\n") + "\n" + anchor, 1)
    print("added bi_gemm_nvfp4_w8a16 launcher")
    return text


DECL = (
    "    /// The eight-lane twin of `gemm_nvfp4_w4a16` (P4): eight decode lanes through one read\n"
    "    /// of the weights, all eight N columns of the mma m16n8k16 live. Same buffers and results\n"
    "    /// as two `gemm_nvfp4_w4a16` calls; `want` 0 = automatic split-K, >= 1 = forced (the gate).\n"
    "    fn gemm_nvfp4_w8a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, d4: Buffer, d5: Buffer,\n"
    "        d6: Buffer, d7: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer,\n"
    "        x3: Buffer, x4: Buffer, x5: Buffer, x6: Buffer, x7: Buffer, rows: u64, cols: u64, ts: f32,\n"
    "        want: u64) fails { Error }\n"
)

BODY = '''
    /// The eight-lane twin of `gemm_nvfp4_w4a16` (P4): eight decode lanes through one read of
    /// the weights, in-register e2m1 decode, mma m16n8k16 f16 with all eight N columns live.
    fn gemm_nvfp4_w8a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, d4: Buffer, d5: Buffer,
        d6: Buffer, d7: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer,
        x3: Buffer, x4: Buffer, x5: Buffer, x6: Buffer, x7: Buffer, rows: u64, cols: u64, ts: f32,
        want: u64) fails { Error } {
        if cols % 16u64 != 0u64 {
            fail Error.SizeMismatch { expected: cols, actual: 16u64 }
        }
        let codes_need = rows * (cols / 2u64)
        if codes_need > codes.bytes {
            fail Error.SizeMismatch { expected: codes_need, actual: codes.bytes }
        }
        let scales_need = rows * (cols / 16u64)
        if scales_need > scales.bytes {
            fail Error.SizeMismatch { expected: scales_need, actual: scales.bytes }
        }
        if cols * 4u64 > x0.bytes || cols * 4u64 > x1.bytes || cols * 4u64 > x2.bytes
            || cols * 4u64 > x3.bytes || cols * 4u64 > x4.bytes || cols * 4u64 > x5.bytes
            || cols * 4u64 > x6.bytes || cols * 4u64 > x7.bytes {
            fail Error.SizeMismatch { expected: cols * 4u64, actual: x0.bytes }
        }
        if rows * 4u64 > d0.bytes || rows * 4u64 > d1.bytes || rows * 4u64 > d2.bytes
            || rows * 4u64 > d3.bytes || rows * 4u64 > d4.bytes || rows * 4u64 > d5.bytes
            || rows * 4u64 > d6.bytes || rows * 4u64 > d7.bytes {
            fail Error.SizeMismatch { expected: rows * 4u64, actual: d0.bytes }
        }
        let rc = Sys.bi_gemm_nvfp4_w8a16(d0.handle.to_i64(), d1.handle.to_i64(), d2.handle.to_i64(),
            d3.handle.to_i64(), d4.handle.to_i64(), d5.handle.to_i64(), d6.handle.to_i64(),
            d7.handle.to_i64(), codes.handle.to_i64(), scales.handle.to_i64(), x0.handle.to_i64(),
            x1.handle.to_i64(), x2.handle.to_i64(), x3.handle.to_i64(), x4.handle.to_i64(),
            x5.handle.to_i64(), x6.handle.to_i64(), x7.handle.to_i64(), rows.to_i64(), cols.to_i64(),
            ts.to_bits().to_i64(), want.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

'''


def splice_cuda(text):
    if "gemm_nvfp4_w8a16" in text:
        print("cuda.blood: already spliced")
        return text
    anchor = "    fn gemm_nvfp4_w4a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer, x3: Buffer, rows: u64, cols: u64, ts: f32, ks: u64) fails { Error }\n"
    assert anchor in text, "decl anchor"
    text = text.replace(anchor, anchor + DECL, 1)
    anchor = "    /// The four decode lanes through the tensor-tile TMA GEMM (PERFORMANCE.md 8.32): the buffers,\n"
    first = text.index(anchor)
    second = text.index(anchor, first + 1)
    text = text[:second] + BODY + text[second:]
    return text


def splice_sys(text):
    if "bi_gemm_nvfp4_w8a16" in text:
        print("sys.blood: already spliced")
        return text
    anchor = '                                ts_bits: i64, ks: i64) -> i32 = "bi_gemm_nvfp4_w4a16";\n'
    assert anchor in text
    decl = (
        "\n    /// The eight-lane W4A16 decode weight kernel (P4).\n"
        "    priv fn bi_gemm_nvfp4_w8a16(d0: i64, d1: i64, d2: i64, d3: i64, d4: i64, d5: i64,\n"
        "                                d6: i64, d7: i64, codes: i64, scales: i64, x0: i64, x1: i64,\n"
        "                                x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64,\n"
        "                                rows: i64, cols: i64, ts_bits: i64, want: i64) -> i32 = \"bi_gemm_nvfp4_w8a16\";\n"
    )
    return text.replace(anchor, anchor + decl, 1)


def splice_pkg(text):
    if '"bi_gemm_nvfp4_w8a16"' in text:
        print("package.blood: already spliced")
        return text
    old = '            "bi_gemm_nvfp4_w4a16",\n'
    assert old in text
    return text.replace(old, old + '            "bi_gemm_nvfp4_w8a16",\n', 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    files = [(SHIM, splice_shim), (CUDA, splice_cuda), (SYS, splice_sys), (PKG, splice_pkg)]
    for path, fn in files:
        text = open(path).read()
        out = fn(text)
        if args.apply and out != text:
            open(path, "w").write(out)
            print("wrote", os.path.relpath(path, ROOT))
        elif out == text:
            print("unchanged", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
