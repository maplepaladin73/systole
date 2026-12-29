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
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")
SYSB = os.path.join(ROOT, "prototype", "vendor", "cuda", "sys.blood")
PKGB = os.path.join(ROOT, "prototype", "vendor", "cuda", "package.blood")
CUDAB = os.path.join(ROOT, "prototype", "vendor", "cuda", "cuda.blood")


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def lit(name, path, marker):
    src = open(path).read()
    return "// --- " + marker + " ---\nstatic const char * " + name + " =\n" + c_literal(src) + ";\n"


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

    sysb = open(SYSB).read()
    if "bi_kv_put4_b64" not in sysb:
        anchor = '    priv fn bi_kv_put_b64(cells: i64, scales: i64, kv: i64, pos0: i64, cap: i64,\n                          rows: i64) -> i32 = "bi_kv_put_b64";\n'
        assert anchor in sysb
        sysb = sysb.replace(anchor, anchor + SYS_DECL, 1)
        open(SYSB, "w").write(sysb)
        print("sys.blood: declared bi_kv_put4_b64 / bi_kv_attn_m4_kv4")
    else:
        print("sys.blood: already spliced")

    pkgb = open(PKGB).read()
    if "bi_kv_put4_b64" not in pkgb:
        anchor = '            "bi_kv_put_b64",\n'
        assert anchor in pkgb
        pkgb = pkgb.replace(anchor, anchor + '            "bi_kv_put4_b64",\n            "bi_kv_attn_m4_kv4",\n', 1)
        open(PKGB, "w").write(pkgb)
        print("package.blood: ffi names added")
    else:
        print("package.blood: already spliced")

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if not a.apply:
        print("dry run; pass --apply")
    else:
        apply()
