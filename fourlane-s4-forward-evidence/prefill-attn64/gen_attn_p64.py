#!/usr/bin/env python3
"""Splice the 64-position prefill attention kernel (P1b, kv_attn_partial_p64) into the
shim + FFI.

Adds, idempotently:
  * BI_ATTN_P64_SRC    -- attn_p64_kernel.cu as a C string literal (the partial kernel
                          and the 64-position combine kernel)
  * the source into bi_src_parts
  * g_kernel_kv_partial_p64 / g_kernel_kv_combine_p64 registration in bi_kernels_init
  * bi_kv_attn_batch_p64 -- the launcher (contiguous q [npos][32][128] f32, contiguous
                          out [npos][32][128] f32, part [npos][32][groups][130] f32;
                          64-position batch, grid (32, groups), 128 threads, 49,664 B)
  * cuda.Gpu.kv_attn_batch_p64 (declaration + body), sys.blood extern, package.blood entry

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
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_p64_kernel.cu")
MARKER = "BI_ATTN_P64_SRC"


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def kernel_literal():
    src = open(KERNEL).read()
    return ("// --- P1b 64-position prefill attention (kv_attn_partial_p64 + combine) ---\n"
            "static const char * " + MARKER + " =\n" + c_literal(src) + ";\n")


def splice_shim(text):
    mark = "static const char * " + MARKER + " ="
    if mark not in text:
        anchor = "static int32_t bi_kernels_init(void) {"
        assert anchor in text
        text = text.replace(anchor, kernel_literal() + "\n" + anchor, 1)
        print("inserted BI_ATTN_P64_SRC literal")
    else:
        # update in place: the literal is regenerated from attn_p64_kernel.cu
        i = text.index(mark)
        end = text.index("\";", i) + 1
        text = text[:i] + kernel_literal().rstrip("\n") + text[end:]
        print("updated BI_ATTN_P64_SRC literal")
    if MARKER not in text.split("bi_src_parts")[1][:500]:
        old = "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_P64_SRC, 0};"
        assert old in text
        text = text.replace(old, "BI_LOOP_SRC, BI_WGEMM_SRC, BI_TMA_SRC, BI_W4A16_SRC, BI_P64_SRC, "
                                 + MARKER + ", 0};", 1)
        print("added BI_ATTN_P64_SRC to bi_src_parts")
    old = "static void * g_kernel_kv_partial_mp8 = 0;\n"
    if "g_kernel_kv_partial_p64" not in text:
        assert old in text
        text = text.replace(old, old + "static void * g_kernel_kv_partial_p64 = 0;\n"
                                       "static void * g_kernel_kv_combine_p64 = 0;\n", 1)
    old = "    void * fn_kv_partial_mp8 = 0;\n"
    if "fn_kv_partial_p64" not in text:
        assert old in text
        text = text.replace(old, old + "    void * fn_kv_partial_p64 = 0;\n"
                                       "    void * fn_kv_combine_p64 = 0;\n", 1)
    old = '        || cu_fn(&fn_kv_partial_mp8, mod, "kv_attn_partial_mp8") != 0\n'
    if "fn_kv_partial_p64, mod" not in text:
        assert old in text
        text = text.replace(old, old + '        || cu_fn(&fn_kv_partial_p64, mod, "kv_attn_partial_p64") != 0\n'
                                       '        || cu_fn(&fn_kv_combine_p64, mod, "kv_attn_combine_p64") != 0\n', 1)
    old = "    g_kernel_kv_partial_mp8 = fn_kv_partial_mp8;\n"
    if "g_kernel_kv_partial_p64 = fn_kv_partial_p64;" not in text:
        assert old in text
        text = text.replace(old, old + "    g_kernel_kv_partial_p64 = fn_kv_partial_p64;\n"
                                       "    g_kernel_kv_combine_p64 = fn_kv_combine_p64;\n", 1)
    launcher = """
// P1b: the 64-position prefill attention (STUDY 2026-12-28 05:55: a 64-position chunk
// issued 8 calls of the 8-position kernel a layer).  Contiguous buffers: q and out are
// [npos][32][128] f32, part is [npos][32][groups][130] f32.  Grid (32, groups): 16
// 4-position query tiles x 2 kv heads, 128 threads, 49,664 B dynamic shared.
int32_t bi_kv_attn_batch_p64(int64_t cells, int64_t scales, int64_t q, int64_t out,
                             int64_t part, int64_t npos, int64_t nbatch, int64_t cap,
                             int64_t groups, int64_t windowed, int64_t snap_cells,
                             int64_t snap_scales) {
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
    if (nbatch < 1 || nbatch > 64) {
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
        if ((bi_size_t) s_sc->bytes < (bi_size_t) (64 * 512) ||
            (bi_size_t) s_ss->bytes < (bi_size_t) (64 * 16)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        snap_c_addr = s_sc->address;
        snap_s_addr = s_ss->address;
    }
    static int smem_ready_p64 = 0;
    if (smem_ready_p64 == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_kv_partial_p64, 8, 49664, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_p64 = 1;
    }
    void * pargs[] = {&cells_addr, &scales_addr, &q_addr, &part_addr,
                      &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr};
    int rc = launch(g_kernel_kv_partial_p64, 32, (unsigned) groups, 1, 128, 1, 1, 49664,
                    (void *) stream(), pargs, 0);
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
"""
    anchor = "static int64_t bi_w4_pick_ks("
    if "int32_t bi_kv_attn_batch_p64(" not in text:
        assert anchor in text
        text = text.replace(anchor, launcher + "\n" + anchor, 1)
        print("inserted launcher")
    return text


def splice_cuda(text):
    decl = ("    /// P1b 64-position prefill attention: one call for up to 64 positions\n"
            "    /// (contiguous q/out [npos][32][128] f32, part [npos][32][groups][130] f32).\n"
            "    fn kv_attn_batch_p64(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer, part: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n")
    if "fn kv_attn_batch_p64(" not in text:
        anchor = "    fn kv_attn_batch_mp(depth: u64, cells: Buffer, scales: Buffer, q0: Buffer, q1: Buffer, q2: Buffer, q3: Buffer, q4: Buffer, q5: Buffer, q6: Buffer, q7: Buffer, part: Buffer, o0: Buffer, o1: Buffer, o2: Buffer, o3: Buffer, o4: Buffer, o5: Buffer, o6: Buffer, o7: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n"
        assert anchor in text
        text = text.replace(anchor, anchor + decl, 1)
        print("cuda.blood decl")
    body = ("""    /// P1b 64-position prefill attention: one call serves up to 64 positions (16
    /// 4-position x 16-head query tiles a kv head), contiguous q/out
    /// [npos][32][128] f32 and part [npos][32][groups][130] f32.
    fn kv_attn_batch_p64(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,
                         part: Buffer, npos: u64, nbatch: u64, cap: u64,
                         groups: u64, windowed: bool,
                         snap_cells: Buffer, snap_scales: Buffer) fails { Error } {
        let need = nbatch * 32u64 * 128u64 * 4u64
        if q.bytes < need {
            fail Error.SizeMismatch { expected: need, actual: q.bytes }
        }
        if o.bytes < need {
            fail Error.SizeMismatch { expected: need, actual: o.bytes }
        }
        let part_need = nbatch * 32u64 * groups * 130u64 * 4u64
        if part.bytes < part_need {
            fail Error.SizeMismatch { expected: part_need, actual: part.bytes }
        }
        if cells.bytes < cap * 512u64 {
            fail Error.SizeMismatch { expected: cap * 512u64, actual: cells.bytes }
        }
        if scales.bytes < cap * 16u64 {
            fail Error.SizeMismatch { expected: cap * 16u64, actual: scales.bytes }
        }
        if nbatch == 0u64 || nbatch > 64u64 {
            fail Error.SizeMismatch { expected: nbatch, actual: 64u64 }
        }
        if snap_cells.handle != 0u64 {
            if snap_cells.bytes < 64u64 * 512u64 {
                fail Error.SizeMismatch { expected: 64u64 * 512u64, actual: snap_cells.bytes }
            }
            if snap_scales.bytes < 64u64 * 16u64 {
                fail Error.SizeMismatch { expected: 64u64 * 16u64, actual: snap_scales.bytes }
            }
        }
        let flag = if windowed { 1i64 } else { 0i64 }
        let rc = Sys.bi_kv_attn_batch_p64(cells.handle.to_i64(), scales.handle.to_i64(),
            q.handle.to_i64(), o.handle.to_i64(), part.handle.to_i64(),
            npos.to_i64(), nbatch.to_i64(), cap.to_i64(), groups.to_i64(), flag,
            snap_cells.handle.to_i64(), snap_scales.handle.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }
""")
    marker = "fn kv_attn_batch_p64(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,\n"
    if marker not in text:
        anchor = "    fn kv_attn_batch_mp(depth: u64, cells: Buffer, scales: Buffer,\n"
        assert anchor in text
        text = text.replace(anchor, "    " + body + "\n" + anchor, 1)
        print("cuda.blood body")
    return text


def splice_sys(text):
    decl = ("    /// P1b 64-position prefill attention (contiguous q/out, part [npos][32][groups][130]).\n"
            "    priv fn bi_kv_attn_batch_p64(cells: i64, scales: i64, q: i64, out: i64,\n"
            "                                 part: i64, npos: i64, nbatch: i64, cap: i64,\n"
            "                                 groups: i64, windowed: i64, snap_cells: i64,\n"
            "                                 snap_scales: i64) -> i32 = \"bi_kv_attn_batch_p64\"\n")
    if "bi_kv_attn_batch_p64" not in text:
        anchor = "    priv fn bi_kv_put_l4("
        i = text.index(anchor)
        text = text[:i] + decl + text[i:]
        print("sys.blood extern")
    return text


def splice_pkg(text):
    if '"bi_kv_attn_batch_p64"' not in text:
        anchor = '            "bi_kv_attn_batch_mp",\n'
        assert anchor in text
        text = text.replace(anchor, anchor + '            "bi_kv_attn_batch_p64",\n', 1)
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
