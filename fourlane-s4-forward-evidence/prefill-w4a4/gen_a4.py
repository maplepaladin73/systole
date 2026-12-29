#!/usr/bin/env python3
"""Splice the P3 W4A4 prefill kernels (activation quantizer + block-scaled FP4
GEMM + scalar reference) into the shim + FFI.

Adds/refreshes, idempotently:
  * BI_A4_SRC      -- a4_kernel.cu (a4_quantize_rows, gemm_nvfp4_a4, a4_ref)
  * the source into bi_src_parts (after BI_P64_SRC)
  * g_kernel_a4_quant / g_kernel_gemm_a4 / g_kernel_a4_ref registration
  * bi_a4_quantize / bi_gemm_nvfp4_a4 / bi_a4_ref launchers
  * cuda.Gpu.a4_quantize / gemm_nvfp4_a4 / a4_ref (declaration + body),
    sys.blood externs, package.blood entries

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
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a4_kernel.cu")
MARKER = "BI_A4_SRC"

A4_SMEM = 55296


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def kernel_literal():
    src = open(KERNEL).read()
    return ("// --- P3 W4A4 prefill: activation quantizer + block-scaled FP4 GEMM (a4) ---\n"
            "static const char * " + MARKER + " =\n" + c_literal(src) + ";\n")


def replace_literal(text):
    m = re.search(r"(?:// --- P3 W4A4 prefill[^\n]*\n)?static const char \* " + MARKER + r" =\n", text)
    if m:
        i = m.start()
        j = text.index(";\n", m.end()) + 2
        old = text[i:j]
        new = kernel_literal()
        if old != new:
            text = text[:i] + new + text[j:]
            print("replaced BI_A4_SRC literal")
        return text
    anchor = "static int32_t bi_kernels_init(void) {"
    assert anchor in text
    return text.replace(anchor, kernel_literal() + "\n" + anchor, 1)


LAUNCHER = r"""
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
"""


def splice_shim(text):
    text = replace_literal(text)
    old = "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_P64_SRC,"
    if "BI_P64_SRC, BI_A4_SRC," not in text:
        assert text.count(old) == 1, text.count(old)
        text = text.replace(old, old + " BI_A4_SRC,", 1)
        print("added BI_A4_SRC to bi_src_parts")
    old = "static void * g_kernel_gemm_p64 = 0;\n"
    if "g_kernel_gemm_a4" not in text:
        assert text.count(old) == 1
        text = text.replace(old, old + "static void * g_kernel_a4_quant = 0;\n"
                                      "static void * g_kernel_gemm_a4 = 0;\n"
                                      "static void * g_kernel_a4_ref = 0;\n", 1)
    old = "    void * fn_gemm_p64 = 0;\n"
    if "fn_gemm_a4" not in text:
        assert text.count(old) == 1
        text = text.replace(old, old + "    void * fn_a4_quant = 0;\n"
                                      "    void * fn_gemm_a4 = 0;\n"
                                      "    void * fn_a4_ref = 0;\n", 1)
    old = '        || cu_fn(&fn_gemm_p64, mod, "gemm_nvfp4_p64") != 0\n'
    if "fn_gemm_a4, mod" not in text:
        assert text.count(old) == 1
        text = text.replace(old, old + '        || cu_fn(&fn_a4_quant, mod, "a4_quantize_rows") != 0\n'
                                      '        || cu_fn(&fn_gemm_a4, mod, "gemm_nvfp4_a4") != 0\n'
                                      '        || cu_fn(&fn_a4_ref, mod, "a4_ref") != 0\n', 1)
    old = "    g_kernel_gemm_p64 = fn_gemm_p64;\n"
    if "g_kernel_gemm_a4 = fn_gemm_a4;" not in text:
        assert text.count(old) == 1
        text = text.replace(old, old + "    g_kernel_a4_quant = fn_a4_quant;\n"
                                      "    g_kernel_gemm_a4 = fn_gemm_a4;\n"
                                      "    g_kernel_a4_ref = fn_a4_ref;\n", 1)
    anchor = "static int64_t bi_w4_pick_ks("
    beg = "// P3 W4A4 prefill: the per-token activation quantizer"
    if beg in text:
        i = text.index(beg)
        j = text.index("\nstatic int64_t bi_w4_pick_ks(", i)
        new = LAUNCHER.strip("\n")
        if text[i:j].strip("\n") != new:
            text = text[:i] + new + text[j:]
            print("replaced a4 launcher block")
        return text
    assert text.count(anchor) == 1
    text = text.replace(anchor, LAUNCHER.strip("\n") + "\n" + anchor, 1)
    print("inserted a4 launcher block")
    return text


CUDA_DECL = """    /// P3 W4A4 prefill: quantize one block of f32 rows to E2M1 codes + UE4M3
    /// group scales + one f32 per-token scale (`fixed_g` 0 = dynamic amax).
    fn a4_quantize(x: Buffer, codes: Buffer, scales: Buffer, gs: Buffer, cols: u64, tokens: u64) fails { Error }
    /// P3 W4A4 prefill GEMM: y[t][r] = ts*gs[t] * sum_k dequant_w[r,k] * dequant_x[t,k]
    /// through mma mxf4nvf4 m16n8k64 block-scale (128 weight rows x 64 tokens a block).
    fn gemm_nvfp4_a4(wcodes: Buffer, wscales: Buffer, acodes: Buffer, ascales: Buffer, gs: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error }
    /// The scalar reference of `gemm_nvfp4_a4` (reads the same device planes).
    fn a4_ref(wcodes: Buffer, wscales: Buffer, acodes: Buffer, ascales: Buffer, gs: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error }
"""

CUDA_BODY = """    /// P3 W4A4 prefill: the per-token activation quantizer (one block a token
    /// row, 256 threads).  `codes` [tokens][cols/2] in the device code order,
    /// `scales` [tokens][cols/16], `gs` [tokens] (dynamic amax scale).
    fn a4_quantize(x: Buffer, codes: Buffer, scales: Buffer, gs: Buffer, cols: u64, tokens: u64) fails { Error } {
        if cols % 128u64 != 0u64 {
            fail Error.SizeMismatch { expected: cols, actual: 128u64 }
        }
        if tokens == 0u64 {
            fail Error.SizeMismatch { expected: tokens, actual: 1u64 }
        }
        if tokens * cols * 4u64 > x.bytes || tokens * (cols / 2u64) > codes.bytes
            || tokens * (cols / 16u64) > scales.bytes || tokens * 4u64 > gs.bytes {
            fail Error.SizeMismatch { expected: tokens * cols * 4u64, actual: x.bytes }
        }
        let rc = Sys.bi_a4_quantize(x.handle.to_i64(), codes.handle.to_i64(),
            scales.handle.to_i64(), gs.handle.to_i64(), cols.to_i64(), tokens.to_i64(), 0i64)
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

    /// P3 W4A4 prefill GEMM (see `a4_kernel.cu`): x arrives already quantized
    /// (`a4_quantize`), y is [tokens][rows] f32.
    fn gemm_nvfp4_a4(wcodes: Buffer, wscales: Buffer, acodes: Buffer, ascales: Buffer, gs: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error } {
        if cols % 128u64 != 0u64 {
            fail Error.SizeMismatch { expected: cols, actual: 128u64 }
        }
        if rows == 0u64 || tokens == 0u64 {
            fail Error.SizeMismatch { expected: tokens, actual: 1u64 }
        }
        if rows * (cols / 2u64) > wcodes.bytes || rows * (cols / 16u64) > wscales.bytes
            || tokens * (cols / 2u64) > acodes.bytes || tokens * (cols / 16u64) > ascales.bytes
            || tokens * 4u64 > gs.bytes || tokens * rows * 4u64 > y.bytes {
            fail Error.SizeMismatch { expected: tokens * rows * 4u64, actual: y.bytes }
        }
        let rc = Sys.bi_gemm_nvfp4_a4(wcodes.handle.to_i64(), wscales.handle.to_i64(),
            acodes.handle.to_i64(), ascales.handle.to_i64(), gs.handle.to_i64(), y.handle.to_i64(),
            rows.to_i64(), cols.to_i64(), ts.to_bits().to_i64(), tokens.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

    /// The scalar reference of `gemm_nvfp4_a4` (one block a token, 128 threads).
    fn a4_ref(wcodes: Buffer, wscales: Buffer, acodes: Buffer, ascales: Buffer, gs: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error } {
        if cols % 128u64 != 0u64 {
            fail Error.SizeMismatch { expected: cols, actual: 128u64 }
        }
        if rows == 0u64 || tokens == 0u64 {
            fail Error.SizeMismatch { expected: tokens, actual: 1u64 }
        }
        if rows * (cols / 2u64) > wcodes.bytes || rows * (cols / 16u64) > wscales.bytes
            || tokens * (cols / 2u64) > acodes.bytes || tokens * (cols / 16u64) > ascales.bytes
            || tokens * 4u64 > gs.bytes || tokens * rows * 4u64 > y.bytes {
            fail Error.SizeMismatch { expected: tokens * rows * 4u64, actual: y.bytes }
        }
        let rc = Sys.bi_a4_ref(wcodes.handle.to_i64(), wscales.handle.to_i64(),
            acodes.handle.to_i64(), ascales.handle.to_i64(), gs.handle.to_i64(), y.handle.to_i64(),
            rows.to_i64(), cols.to_i64(), ts.to_bits().to_i64(), tokens.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

"""

SYS_DECL = """    /// P3 W4A4 prefill: activation quantizer, block-scaled FP4 GEMM, reference.
    priv fn bi_a4_quantize(x: i64, codes: i64, scales: i64, gs: i64,
                           cols: i64, tokens: i64, fixed_g: i64) -> i32 = "bi_a4_quantize";
    priv fn bi_gemm_nvfp4_a4(wcodes: i64, wscales: i64, acodes: i64, ascales: i64,
                             gs: i64, y: i64, rows: i64, cols: i64, ts_bits: i64,
                             tokens: i64) -> i32 = "bi_gemm_nvfp4_a4";
    priv fn bi_a4_ref(wcodes: i64, wscales: i64, acodes: i64, ascales: i64,
                      gs: i64, y: i64, rows: i64, cols: i64, ts_bits: i64,
                      tokens: i64) -> i32 = "bi_a4_ref";
"""


def splice_cuda(text):
    if "fn gemm_nvfp4_a4(" not in text:
        anchor = "    /// P1 wide-chunk prefill weight kernel (gemm_nvfp4_p64): NT token tiles of 8"
        assert text.count(anchor) == 1
        text = text.replace(anchor, CUDA_DECL + anchor, 1)
        print("cuda.blood decl")
    marker = "fn gemm_nvfp4_p64(codes: Buffer, scales: Buffer, x: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error } {"
    if "fn gemm_nvfp4_a4(wcodes: Buffer, wscales: Buffer, acodes: Buffer, ascales: Buffer, gs: Buffer, y: Buffer, rows: u64, cols: u64, ts: f32, tokens: u64) fails { Error } {" not in text:
        assert text.count(marker) == 1
        text = text.replace(marker, CUDA_BODY + marker, 1)
        print("cuda.blood body")
    return text


def splice_sys(text):
    if "bi_gemm_nvfp4_a4" not in text:
        anchor = "= \"bi_gemm_nvfp4_p64\";\n"
        assert text.count(anchor) == 1
        text = text.replace(anchor, anchor + SYS_DECL, 1)
        print("sys.blood decl")
    return text


def splice_pkg(text):
    if '"bi_gemm_nvfp4_a4"' not in text:
        anchor = '            "bi_gemm_nvfp4_p64",\n'
        assert text.count(anchor) == 1
        text = text.replace(anchor, anchor + '            "bi_a4_quantize",\n'
                                             '            "bi_gemm_nvfp4_a4",\n'
                                             '            "bi_a4_ref",\n', 1)
        print("package.blood entry")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    edits = [(SHIM, splice_shim), (CUDA, splice_cuda), (SYS, splice_sys), (PKG, splice_pkg)]
    for path, fn in edits:
        text = open(path).read()
        new = fn(text)
        if new != text:
            if args.apply:
                open(path, "w").write(new)
            else:
                print("would edit", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
