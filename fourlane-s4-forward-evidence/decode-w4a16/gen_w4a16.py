#!/usr/bin/env python3
"""Splice the W4A16 decode weight kernel (8.77, P0) into the shim and the Blood FFI.

Adds, idempotently:
  * BI_W4A16_SRC        -- the CUDA source (w4a16_kernel.cu) as a C string literal
  * the source into bi_src_parts (after BI_TMA_SRC: the helpers it uses live in
    BI_KERNEL_SRC, which concatenates first)
  * g_kernel_gemm_w4a16 / fn_gemm_nv4_w4a16 registration in bi_kernels_init
  * bi_gemm_nvfp4_w4a16 -- the launcher (same buffers as bi_gemm_nvfp4_k4t)
  * cuda.Gpu.gemm_nvfp4_w4a16 (declaration + body), sys.blood extern, package.blood entry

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
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w4a16_kernel.cu")

MARKER = "BI_W4A16_SRC"


def c_literal(text):
    out = []
    for line in text.split("\n"):
        esc = line.replace("\\", "\\\\").replace('"', '\\"')
        out.append('    "' + esc + '\\n"')
    return "\n".join(out)


def kernel_literal():
    src = open(KERNEL).read()
    return (
        "// --- W4A16 decode weight kernel (PERFORMANCE.md 8.77, P0): in-register e2m1 decode ---\n"
        "// --- 8.78: cp.async.cg 16 B / cp.async.ca 8 B 4-stage ring, ST-1 stages in flight ---\n"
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
        elif ch == ";":
            return i + 1
        else:
            i += 1
    raise ValueError("unterminated literal")


def splice_shim(text):
    lit = kernel_literal()
    # the statement owns the two comment lines above it (kernel_literal emits them)
    head = lit.split("static const char * " + MARKER, 1)[0]
    marker_at = text.find(head + "static const char * " + MARKER + " =")
    if marker_at < 0:
        marker_at = text.find("static const char * " + MARKER + " =")
    if marker_at < 0:
        anchor = "static int32_t bi_kernels_init(void) {"
        assert anchor in text
        text = text.replace(anchor, lit + "\n" + anchor, 1)
    else:
        end = find_literal_end(text, marker_at)
        old_block = text[marker_at:end]
        if old_block != lit.rstrip("\n"):
            text = text[:marker_at] + lit.rstrip("\n") + text[end:]
            print("replaced BI_W4A16_SRC literal")

    old = "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, 0};"
    if old in text:
        text = text.replace(old, "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, 0};", 1)

    # g_kernel global
    old = "static void * g_kernel_gemm_tma = 0;\n"
    if "cudaMemsetAsync" not in text:
        decl_anchor = "extern int cudaMemcpyAsync(void * dst, const void * src, bi_size_t count, int kind, bi_stream stream);\n"
        assert decl_anchor in text
        text = text.replace(
            decl_anchor,
            decl_anchor + "extern int cudaMemsetAsync(void * dev_ptr, int value, bi_size_t count, bi_stream stream);\n",
            1,
        )
    if "g_kernel_gemm_w4a16" not in text:
        assert old in text
        text = text.replace(old, old + "static void * g_kernel_gemm_w4a16 = 0;\n", 1)

    # fn local
    old = "    void * fn_gemm_tma = 0;\n"
    if "fn_gemm_w4a16" not in text:
        assert old in text
        text = text.replace(old, old + "    void * fn_gemm_w4a16 = 0;\n", 1)

    # cu_fn lookup
    old = '        || cu_fn(&fn_gemm_tma, mod, "gemm_nvfp4_tma") != 0\n'
    if "fn_gemm_w4a16, mod" not in text:
        assert old in text
        text = text.replace(old, old + '        || cu_fn(&fn_gemm_w4a16, mod, "gemm_nvfp4_w4a16") != 0\n', 1)

    # assignment
    old = "    g_kernel_gemm_tma = fn_gemm_tma;\n"
    if "g_kernel_gemm_w4a16 = fn_gemm_w4a16;" not in text:
        assert old in text
        text = text.replace(old, old + "    g_kernel_gemm_w4a16 = fn_gemm_w4a16;\n", 1)

    # launcher: insert before bi_gemm_nvfp4_k4t
    launcher = '''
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

'''
    # replace an existing launcher block (from the 8.77 comment head to the closing of
    # bi_gemm_nvfp4_w4a16) with the current one, or insert it before bi_gemm_nvfp4_k4t
    head = "// The tensor-core W4A16 decode weight kernel (8.77, P0): four decode lanes through one\n"
    start = text.find(head)
    anchor = "int32_t bi_gemm_nvfp4_k4t("
    if start >= 0 and start < text.find(anchor):
        close = text.find("\n    return 0;\n}\n", text.find("int32_t bi_gemm_nvfp4_w4a16(", start))
        assert close > 0
        end = close + len("\n    return 0;\n}\n")
        newblock = launcher.lstrip("\n").rstrip("\n") + "\n"
        if text[start:end] != newblock:
            text = text[:start] + newblock + text[end:]
            print("replaced bi_gemm_nvfp4_w4a16 launcher")
    elif "int32_t bi_gemm_nvfp4_w4a16(" not in text:
        assert anchor in text
        text = text.replace(anchor, launcher + anchor, 1)
    return text



def splice_cuda(text):
    if "gemm_nvfp4_w4a16" in text:
        print("cuda.blood: already spliced")
        return text
    decl = (
        "    /// The tensor-core W4A16 decode weight kernel (8.77, P0): four lanes through one\n"
        "    /// read of the weights, the E2M1 codes decoded in registers and fed to mma m16n8k16\n"
        "    /// as f16 (the scale is one E4M3 a 16-value group). Same buffers and results as\n"
        "    /// `gemm_nvfp4_k4t`; the shape knobs are accepted and ignored.\n"
        "    fn gemm_nvfp4_w4a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer, x3: Buffer, rows: u64, cols: u64, ts: f32, ks: u64) fails { Error }\n"
    )
    anchor = "    fn gemm_nvfp4_k4t(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer, x3: Buffer, rows: u64, cols: u64, ts: f32, rows_per: u64, warps: u64) fails { Error }\n"
    assert anchor in text, "decl anchor"
    text = text.replace(anchor, anchor + decl, 1)

    body = '''
    /// The tensor-core W4A16 decode weight kernel (8.77, P0): four lanes through one read of
    /// the weights, in-register e2m1 decode, mma m16n8k16 f16. Same buffers and outputs as
    /// `gemm_nvfp4_k4t`; the shape knobs are accepted and ignored.
    fn gemm_nvfp4_w4a16(d0: Buffer, d1: Buffer, d2: Buffer, d3: Buffer, codes: Buffer, scales: Buffer, x0: Buffer, x1: Buffer, x2: Buffer, x3: Buffer, rows: u64, cols: u64, ts: f32, ks: u64) fails { Error } {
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
            || cols * 4u64 > x3.bytes {
            fail Error.SizeMismatch { expected: cols * 4u64, actual: x0.bytes }
        }
        if rows * 4u64 > d0.bytes || rows * 4u64 > d1.bytes || rows * 4u64 > d2.bytes
            || rows * 4u64 > d3.bytes {
            fail Error.SizeMismatch { expected: rows * 4u64, actual: d0.bytes }
        }
        let rc = Sys.bi_gemm_nvfp4_w4a16(d0.handle.to_i64(), d1.handle.to_i64(), d2.handle.to_i64(),
            d3.handle.to_i64(), codes.handle.to_i64(), scales.handle.to_i64(), x0.handle.to_i64(),
            x1.handle.to_i64(), x2.handle.to_i64(), x3.handle.to_i64(), rows.to_i64(), cols.to_i64(),
            ts.to_bits().to_i64(), ks.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

'''
    # The Live impl's k4t body carries the same doc comment as the service's
    # declaration; splice the body in front of the SECOND occurrence (the impl).
    anchor = "    /// The four decode lanes through the tensor-tile TMA GEMM (PERFORMANCE.md 8.32): the buffers,\n"
    first = text.index(anchor)
    second = text.index(anchor, first + 1)
    text = text[:second] + body + text[second:]
    return text


def splice_sys(text):
    if "bi_gemm_nvfp4_w4a16" in text:
        print("sys.blood: already spliced")
        return text
    decl = (
        "\n    /// The tensor-core W4A16 decode weight kernel (8.77, P0).\n"
        "    priv fn bi_gemm_nvfp4_w4a16(d0: i64, d1: i64, d2: i64, d3: i64, codes: i64, scales: i64,\n"
        "                                x0: i64, x1: i64, x2: i64, x3: i64, rows: i64, cols: i64,\n"
        "                                ts_bits: i64, ks: i64) -> i32 = \"bi_gemm_nvfp4_w4a16\";\n"
    )
    anchor = "                              ts_bits: i64, rows_per: i64, warps: i64) -> i32 = \"bi_gemm_nvfp4_k4t\";\n"
    assert anchor in text
    text = text.replace(anchor, anchor + decl, 1)
    return text


def splice_pkg(text):
    if '"bi_gemm_nvfp4_w4a16"' in text:
        print("package.blood: already spliced")
        return text
    old = '            "bi_gemm_nvfp4_k4t",\n'
    assert old in text
    return text.replace(old, old + '            "bi_gemm_nvfp4_w4a16",\n', 1)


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
