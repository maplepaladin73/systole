#!/usr/bin/env python3
"""Splice the P2 NVFP4 KV kernels (write kv_put4_b64 + decode attention m4_kv4) into
the cuda layer, anchored on main's shim/blood files (idempotent).

Usage: python3 gen_kv4.py --apply   (run from the repo root)
"""
import argparse
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(ROOT, "fourlane-s4-forward-evidence", "nvfp4-kv")
KERNEL = os.path.join(HERE, "kv4_kernel.cu")
KERNEL_H32 = os.path.join(HERE, "kv4_h32_kernel.cu")
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")
SYSB = os.path.join(ROOT, "prototype", "vendor", "cuda", "sys.blood")
PKGB = os.path.join(ROOT, "prototype", "vendor", "cuda", "package.blood")
CUDAB = os.path.join(ROOT, "prototype", "vendor", "cuda", "cuda.blood")


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def lit(name, path, marker):
    src = open(path).read()
    return "// --- " + marker + " ---\nstatic const char * " + name + " =\n" + c_literal(src) + ";\n"


def refresh_literal(text, name, path, marker):
    """Replace an already-spliced kernel literal in place with the current file text.

    The first cut only inserted when the literal was absent, so a kernel edit never
    reached shim.c; --apply now refreshes the block [ leading comment .. terminating
    quoted line ] the same way gen_attn_h32.py does for its two literals.
    """
    mark = "static const char * " + name + " ="
    i = text.index(mark)
    ls = text.rfind("\n", 0, i) + 1
    t = ls
    while t > 0:
        prev = text.rfind("\n", 0, t - 1) + 1
        pl = text[prev:t].strip()
        if pl == "":
            t = prev
        elif pl.startswith("// --- "):
            ls = prev
            t = prev
        else:
            break
    j = text.index("\n", i) + 1
    last = j
    while True:
        k = text.index("\n", j)
        if not text[j:k].lstrip().startswith('"'):
            break
        j = k + 1
        last = j
    return text[:ls] + lit(name, path, marker) + text[last:]


LAUNCHERS = r'''
// P2: NVFP4 KV cells for the global layers (E2M1 codes + E4M3 scale per 16 channels).
// One position = 288 B (K 144 + V 144), vs the int8 path's 512 + 16 B. The write takes
// the same [rows][512] f32 K|V buffer kv_put_b64 does; the decode attention is the m4
// shape on the 288-B cells with the scale folded into the decoded fragments.
int32_t bi_kv_put4_b64(int64_t cells, int64_t kv, int64_t pos0, int64_t cap, int64_t rows) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    if (cap <= 0 || pos0 < 0 || rows <= 0 || rows > 64) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * sc = 0;
    bi_slot * sk = 0;
    int32_t rc = res_size(cells, &sc, cap * 288);
    if (rc != 0) return rc;
    rc = res_size(kv, &sk, rows * 512 * 4);
    if (rc != 0) return rc;
    int64_t c_addr = sc->address, k_addr = sk->address;
    int64_t i_pos = pos0, i_cap = cap, i_rows = rows;
    void * args[] = {&c_addr, &k_addr, &i_pos, &i_cap, &i_rows};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    rc = launch(g_kernel_kv_put4_b64, (unsigned) rows, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

// The four-lane decode attention on the NVFP4 cells: the m4 call signature without the
// int8 scale buffers (the E4M3 group scales live in the 288-B cells). `part*` are the
// m4-shaped groups*8 tables; kv_attn_combine_l4 folds them exactly as bi_kv_attn_m4 does.
int32_t bi_kv_attn_m4_kv4(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                          int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                          int64_t part0, int64_t part1, int64_t part2, int64_t part3,
                          int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                          int64_t npos0, int64_t npos1, int64_t npos2, int64_t npos3,
                          int64_t groups0, int64_t groups1, int64_t groups2, int64_t groups3,
                          int64_t cap, int64_t windowed) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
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
        bi_slot * s_part = resolve(parts[b]);
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_cells == 0 || s_part == 0 || s_q == 0 || s_out == 0) {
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
        if ((bi_size_t) s_part->bytes < (bi_size_t) (32 * gr[b] * 8 * 130 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * 288)) {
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
    int64_t q_addr[4];
    int64_t p_addr[4];
    int64_t o_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        q_addr[b] = resolve(qs[b])->address;
        p_addr[b] = resolve(parts[b])->address;
        o_addr[b] = resolve(outs[b])->address;
    }
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &np[0], &np[1], &np[2], &np[3],
                      &cap, &windowed,
                      &gr[0], &gr[1], &gr[2], &gr[3]};
    int rc = launch(g_kernel_kv_partial_m4_kv4, 8, (unsigned) widest, 1, 256, 1, 1, 0,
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

// P2b: the 32-cell prefill attention (H32 geometry) on NVFP4 cells.  Same block/grid/partial
// layout as bi_kv_attn_batch_h32, reading the 288-B KV4 cells (E2M1 codes + E4M3 scale per 16
// channels) instead of the int8 cells; the partial is folded by the same combine kernel.
int32_t bi_kv_attn_batch_h32_kv4(int64_t cells, int64_t q, int64_t out, int64_t part,
                                 int64_t npos, int64_t nbatch, int64_t cap, int64_t groups,
                                 int64_t windowed) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    bi_slot * s_cells = resolve(cells);
    bi_slot * s_q = resolve(q);
    bi_slot * s_out = resolve(out);
    bi_slot * s_part = resolve(part);
    if (s_cells == 0 || s_q == 0 || s_out == 0 || s_part == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if (npos < 0 || cap <= 0 || groups <= 0 || groups > 4096) {
        return BI_ERR_SIZE_MISMATCH;
    }
    if (nbatch < 1 || nbatch > 64 || (windowed != 0 && windowed != 1)) {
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
    if (s_cells->bytes < (bi_size_t) (cap * 288)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    static int smem_ready_kv4h = 0;
    if (smem_ready_kv4h == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_kv_partial_h32_kv4, 8, 23040, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_kv4h = 1;
    }
    int64_t cells_addr = s_cells->address;
    int64_t q_addr = s_q->address;
    int64_t out_addr = s_out->address;
    int64_t part_addr = s_part->address;
    void * pargs[] = {&cells_addr, &q_addr, &part_addr,
                      &npos, &cap, &groups, &windowed, &nbatch};
    int rc = launch(g_kernel_kv_partial_h32_kv4, 32, (unsigned) groups, 1, 128, 1, 1, 23040,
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
'''

SYS_DECL = '''
    priv fn bi_kv_put4_b64(cells: i64, kv: i64, pos0: i64, cap: i64, rows: i64) -> i32 = "bi_kv_put4_b64";
    priv fn bi_kv_attn_m4_kv4(cells0: i64, cells1: i64, cells2: i64, cells3: i64,
                              q0: i64, q1: i64, q2: i64, q3: i64,
                              part0: i64, part1: i64, part2: i64, part3: i64,
                              o0: i64, o1: i64, o2: i64, o3: i64,
                              npos0: i64, npos1: i64, npos2: i64, npos3: i64,
                              groups0: i64, groups1: i64, groups2: i64, groups3: i64,
                              cap: i64, windowed: i64) -> i32 = "bi_kv_attn_m4_kv4";
    priv fn bi_kv_attn_batch_h32_kv4(cells: i64, q: i64, out: i64, part: i64,
                                     npos: i64, nbatch: i64, cap: i64, groups: i64,
                                     windowed: i64) -> i32 = "bi_kv_attn_batch_h32_kv4";
'''

CUDA_DECL = '''
    /// P2: write `rows` positions of a [rows][512] f32 K|V buffer as 288-B NVFP4 cells
    /// (E2M1 codes + E4M3 scale per 16 channels, K 144 + V 144). `cells` holds `cap * 288` B.
    fn kv_put4_b64(cells: Buffer, kv: Buffer, pos0: u64, cap: u64, rows: u64) fails { Error }
    /// P2: the four-lane decode attention on NVFP4 cells (the kv_attn_m4 shape on the
    /// 288-B cells, scale folded into the decoded fragments, folded by kv_attn_combine_l4).
    fn kv_attn_m4_kv4(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                      q0: Buffer, q1: Buffer, q2: Buffer, q3: Buffer,
                      part0: Buffer, part1: Buffer, part2: Buffer, part3: Buffer,
                      o0: Buffer, o1: Buffer, o2: Buffer, o3: Buffer,
                      npos0: u64, npos1: u64, npos2: u64, npos3: u64,
                      groups0: u64, groups1: u64, groups2: u64, groups3: u64,
                      cap: u64, windowed: bool) fails { Error }
    /// P2b: the 32-cell prefill attention on NVFP4 cells (H32 geometry): q/o [nbatch][32][128]
    /// f32, part [nbatch][32][groups][130] f32, cells cap * 288 B (E2M1 codes + E4M3 scale per
    /// 16 channels), folded by the same combine kernel.
    fn kv_attn_batch_h32_kv4(cells: Buffer, q: Buffer, out: Buffer, part: Buffer,
                             npos: u64, nbatch: u64, cap: u64, groups: u64,
                             windowed: bool) fails { Error }
'''

CUDA_BODY = '''
    fn kv_put4_b64(cells: Buffer, kv: Buffer, pos0: u64, cap: u64, rows: u64) fails { Error } {
        if kv.bytes < rows * 512u64 * 4u64 {
            fail Error.SizeMismatch { expected: rows * 512u64 * 4u64, actual: kv.bytes }
        }
        if cells.bytes < cap * 288u64 {
            fail Error.SizeMismatch { expected: cap * 288u64, actual: cells.bytes }
        }
        let rc = Sys.bi_kv_put4_b64(cells.handle.to_i64(), kv.handle.to_i64(),
            pos0.to_i64(), cap.to_i64(), rows.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

    fn kv_attn_m4_kv4(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                      q0: Buffer, q1: Buffer, q2: Buffer, q3: Buffer,
                      part0: Buffer, part1: Buffer, part2: Buffer, part3: Buffer,
                      o0: Buffer, o1: Buffer, o2: Buffer, o3: Buffer,
                      npos0: u64, npos1: u64, npos2: u64, npos3: u64,
                      groups0: u64, groups1: u64, groups2: u64, groups3: u64,
                      cap: u64, windowed: bool) fails { Error } {
        let rc = Sys.bi_kv_attn_m4_kv4(
            cells0.handle.to_i64(), cells1.handle.to_i64(), cells2.handle.to_i64(), cells3.handle.to_i64(),
            q0.handle.to_i64(), q1.handle.to_i64(), q2.handle.to_i64(), q3.handle.to_i64(),
            part0.handle.to_i64(), part1.handle.to_i64(), part2.handle.to_i64(), part3.handle.to_i64(),
            o0.handle.to_i64(), o1.handle.to_i64(), o2.handle.to_i64(), o3.handle.to_i64(),
            npos0.to_i64(), npos1.to_i64(), npos2.to_i64(), npos3.to_i64(),
            groups0.to_i64(), groups1.to_i64(), groups2.to_i64(), groups3.to_i64(),
            cap.to_i64(), if windowed { 1i64 } else { 0i64 })
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

    fn kv_attn_batch_h32_kv4(cells: Buffer, q: Buffer, out: Buffer, part: Buffer,
                             npos: u64, nbatch: u64, cap: u64, groups: u64,
                             windowed: bool) fails { Error } {
        let need = nbatch * 32u64 * 128u64 * 4u64
        if q.bytes < need {
            fail Error.SizeMismatch { expected: need, actual: q.bytes }
        }
        if out.bytes < need {
            fail Error.SizeMismatch { expected: need, actual: out.bytes }
        }
        let part_need = nbatch * 32u64 * groups * 130u64 * 4u64
        if part.bytes < part_need {
            fail Error.SizeMismatch { expected: part_need, actual: part.bytes }
        }
        if cells.bytes < cap * 288u64 {
            fail Error.SizeMismatch { expected: cap * 288u64, actual: cells.bytes }
        }
        if nbatch == 0u64 || nbatch > 64u64 {
            fail Error.SizeMismatch { expected: nbatch, actual: 64u64 }
        }
        let flag = if windowed { 1i64 } else { 0i64 }
        let rc = Sys.bi_kv_attn_batch_h32_kv4(cells.handle.to_i64(), q.handle.to_i64(),
            out.handle.to_i64(), part.handle.to_i64(), npos.to_i64(), nbatch.to_i64(),
            cap.to_i64(), groups.to_i64(), flag)
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }
'''


def apply():
    shim = open(SHIM).read()
    if "BI_KV4_SRC" not in shim:
        src = lit("BI_KV4_SRC", KERNEL, "P2 NVFP4 KV kernels")
        # 1. source string before the P1b comment that introduces BI_ATTN_H32_SRC
        anchor = "// --- P1b 32-cell prefill attention (kv_attn_partial_h32) ---\nstatic const char * BI_ATTN_H32_SRC"
        idx = shim.index(anchor)
        shim = shim[:idx] + src + "\n" + shim[idx:]
        # 2. add to bi_src_parts
        old = "BI_ATTN_H32_SRC, BI_CHUNK64_SRC, 0};"
        new = "BI_ATTN_H32_SRC, BI_CHUNK64_SRC, BI_KV4_SRC, 0};"
        assert old in shim
        shim = shim.replace(old, new, 1)
        # 3. global kernel pointers
        anchor = "static void * g_kernel_kv_put_b64 = 0;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "static void * g_kernel_kv_put4_b64 = 0;\nstatic void * g_kernel_kv_partial_m4_kv4 = 0;\n", 1)
        # 4. fn locals
        anchor = "    void * fn_kv_put_b64 = 0;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "    void * fn_kv_put4_b64 = 0;\n    void * fn_kv_partial_m4_kv4 = 0;\n", 1)
        # 5. cu_fn registrations
        anchor = '        || cu_fn(&fn_kv_put_b64, mod, "kv_put_b64") != 0\n'
        assert anchor in shim
        shim = shim.replace(anchor, anchor +
                            '        || cu_fn(&fn_kv_put4_b64, mod, "kv_put4_b64") != 0\n'
                            '        || cu_fn(&fn_kv_partial_m4_kv4, mod, "kv_attn_partial_m4_kv4") != 0\n', 1)
        # 6. assign globals
        anchor = "    g_kernel_kv_put_b64 = fn_kv_put_b64;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "    g_kernel_kv_put4_b64 = fn_kv_put4_b64;\n    g_kernel_kv_partial_m4_kv4 = fn_kv_partial_m4_kv4;\n", 1)
        # 7. launchers: after bi_kv_put_b64's closing (before bi_kv_snap_b64)
        anchor = "\nint32_t bi_kv_snap_b64(int64_t cells, int64_t scales, int64_t snap_cells, int64_t snap_scales,"
        assert anchor in shim
        shim = shim.replace(anchor, LAUNCHERS + anchor, 1)
        open(SHIM, "w").write(shim)
        print("shim.c: spliced BI_KV4_SRC + ptrs + launchers")
    else:
        print("shim.c: already spliced")

    # --- P2b: the 32-cell prefill attention on KV4 cells (kv_attn_partial_h32_kv4) ---
    if "BI_KV4H32_SRC" not in shim:
        src2 = lit("BI_KV4H32_SRC", KERNEL_H32, "P2b NVFP4 KV prefill attention (kv_attn_partial_h32_kv4)")
        anchor = "// --- P2 NVFP4 KV kernels ---\nstatic const char * BI_KV4_SRC"
        idx = shim.index(anchor)
        shim = shim[:idx] + src2 + "\n" + shim[idx:]
        old = "BI_ATTN_H32_SRC, BI_CHUNK64_SRC, BI_KV4_SRC, 0};"
        new = "BI_ATTN_H32_SRC, BI_CHUNK64_SRC, BI_KV4_SRC, BI_KV4H32_SRC, 0};"
        assert old in shim
        shim = shim.replace(old, new, 1)
        anchor = "static void * g_kernel_kv_put4_b64 = 0;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "static void * g_kernel_kv_partial_h32_kv4 = 0;\n", 1)
        anchor = "    void * fn_kv_put4_b64 = 0;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "    void * fn_kv_partial_h32_kv4 = 0;\n", 1)
        anchor = '        || cu_fn(&fn_kv_put4_b64, mod, "kv_put4_b64") != 0\n'
        assert anchor in shim
        shim = shim.replace(anchor, anchor +
                            '        || cu_fn(&fn_kv_partial_h32_kv4, mod, "kv_attn_partial_h32_kv4") != 0\n', 1)
        anchor = "    g_kernel_kv_put4_b64 = fn_kv_put4_b64;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "    g_kernel_kv_partial_h32_kv4 = fn_kv_partial_h32_kv4;\n", 1)
        # launcher: after bi_kv_attn_m4_kv4's closing brace (inserted text ends with the m4 kv4 launcher)
        anchor = "int32_t bi_kv_attn_batch_h32_kv4("
        if anchor not in shim:
            anchor2 = "int32_t bi_kv_attn_batch_h32("
            assert anchor2 in shim
            h32l = LAUNCHERS[LAUNCHERS.index("// P2b: the 32-cell prefill attention"):]
            shim = shim.replace(anchor2, h32l + "\n" + anchor2, 1)
        open(SHIM, "w").write(shim)
        print("shim.c: spliced BI_KV4H32_SRC + ptrs + launcher")
    else:
        print("shim.c: h32 kv4 already spliced")
        shim = refresh_literal(shim, "BI_KV4H32_SRC", KERNEL_H32, "P2b NVFP4 KV prefill attention (kv_attn_partial_h32_kv4)")
        open(SHIM, "w").write(shim)

    sysb = open(SYSB).read()
    if "bi_kv_put4_b64" not in sysb:
        anchor = '    priv fn bi_kv_put_b64(cells: i64, scales: i64, kv: i64, pos0: i64, cap: i64,\n                          rows: i64) -> i32 = "bi_kv_put_b64";\n'
        assert anchor in sysb
        sysb = sysb.replace(anchor, anchor + SYS_DECL, 1)
        open(SYSB, "w").write(sysb)
        print("sys.blood: declared bi_kv_put4_b64 / bi_kv_attn_m4_kv4")
    else:
        print("sys.blood: already spliced")
    if "bi_kv_attn_batch_h32_kv4" not in sysb:
        anchor = '    priv fn bi_kv_attn_m4_kv4(cells0: i64, cells1: i64, cells2: i64, cells3: i64,\n'
        i = sysb.index(anchor)
        j = sysb.index('-> i32 = "bi_kv_attn_m4_kv4";\n', i) + len('-> i32 = "bi_kv_attn_m4_kv4";\n')
        add = ('    priv fn bi_kv_attn_batch_h32_kv4(cells: i64, q: i64, out: i64, part: i64,\n'
               '                                     npos: i64, nbatch: i64, cap: i64, groups: i64,\n'
               '                                     windowed: i64) -> i32 = "bi_kv_attn_batch_h32_kv4";\n')
        sysb = sysb[:j] + add + sysb[j:]
        open(SYSB, "w").write(sysb)
        print("sys.blood: declared bi_kv_attn_batch_h32_kv4")

    pkgb = open(PKGB).read()
    if "bi_kv_put4_b64" not in pkgb:
        anchor = '            "bi_kv_put_b64",\n'
        assert anchor in pkgb
        pkgb = pkgb.replace(anchor, anchor + '            "bi_kv_put4_b64",\n            "bi_kv_attn_m4_kv4",\n', 1)
        open(PKGB, "w").write(pkgb)
        print("package.blood: ffi names added")
    else:
        print("package.blood: already spliced")
    if '"bi_kv_attn_batch_h32_kv4"' not in pkgb:
        anchor = '            "bi_kv_attn_m4_kv4",\n'
        assert anchor in pkgb
        pkgb = pkgb.replace(anchor, anchor + '            "bi_kv_attn_batch_h32_kv4",\n', 1)
        open(PKGB, "w").write(pkgb)
        print("package.blood: ffi name bi_kv_attn_batch_h32_kv4 added")

    cudab = open(CUDAB).read()
    if "fn kv_put4_b64" not in cudab:
        anchor = "    fn kv_put_b64(cells: Buffer, scales: Buffer, kv: Buffer, pos0: u64, cap: u64, rows: u64) fails { Error }\n"
        assert anchor in cudab
        cudab = cudab.replace(anchor, anchor + CUDA_DECL, 1)
        anchor2 = "    fn kv_put_b64(cells: Buffer, scales: Buffer, kv: Buffer, pos0: u64, cap: u64, rows: u64) fails { Error } {\n"
        assert anchor2 in cudab
        # insert bodies after kv_put_b64's body: find its closing by locating the next "\n    fn " after it
        i = cudab.index(anchor2)
        j = cudab.index("\n    fn ", i + len(anchor2))
        cudab = cudab[:j] + "\n" + CUDA_BODY + cudab[j:]
        open(CUDAB, "w").write(cudab)
        print("cuda.blood: kv_put4_b64 / kv_attn_m4_kv4 wrappers added")
    else:
        print("cuda.blood: already spliced")
    if "fn kv_attn_batch_h32_kv4" not in cudab:
        # declaration next to the kv_attn_batch_h32 declaration
        anchor = "    fn kv_attn_batch_h32(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer, part: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n"
        assert anchor in cudab
        decl = ("    /// P2b: the 32-cell prefill attention on NVFP4 cells (H32 geometry): q/o\n"
                "    /// [nbatch][32][128] f32, part [nbatch][32][groups][130] f32, cells cap * 288 B.\n"
                "    fn kv_attn_batch_h32_kv4(cells: Buffer, q: Buffer, out: Buffer, part: Buffer,\n"
                "                             npos: u64, nbatch: u64, cap: u64, groups: u64,\n"
                "                             windowed: bool) fails { Error }\n")
        cudab = cudab.replace(anchor, anchor + decl, 1)
        # implementation: after kv_attn_batch_h32's body
        anchor2 = "    fn kv_attn_batch_h32(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,\n"
        i = cudab.index(anchor2)
        j = cudab.index("\n    }\n", i) + len("\n    }\n")
        impl = "\n" + CUDA_BODY[CUDA_BODY.index("    fn kv_attn_batch_h32_kv4("):] + "\n"
        cudab = cudab[:j] + impl + cudab[j:]
        open(CUDAB, "w").write(cudab)
        print("cuda.blood: kv_attn_batch_h32_kv4 wrapper added")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if not a.apply:
        print("dry run; pass --apply")
    else:
        apply()
