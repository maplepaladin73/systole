#!/usr/bin/env python3
"""Splice the H32 32-cell prefill attention kernel + its contiguous-output combine kernel
into the cuda layer, anchored on main's shim/blood files (idempotent).

Usage: python3 gen_attn_h32.py --apply   (run from the repo root)
"""
import argparse, os

ROOT = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(ROOT, "fourlane-s4-forward-evidence", "prefill-attn64")
KERNEL = os.path.join(HERE, "attn_h32_kernel.cu")
KERNEL64 = os.path.join(HERE, "attn_h64_kernel.cu")
KERNEL48 = os.path.join(HERE, "attn_h48_kernel.cu")
COMBINE = os.path.join(HERE, "attn_combine_kernel.cu")
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")
SYSB = os.path.join(ROOT, "prototype", "vendor", "cuda", "sys.blood")
PKGB = os.path.join(ROOT, "prototype", "vendor", "cuda", "package.blood")
CUDAB = os.path.join(ROOT, "prototype", "vendor", "cuda", "cuda.blood")


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def h32_smem():
    import re
    m = re.search(r"#define H32_SMEM (\d+)", open(KERNEL).read())
    return int(m.group(1)) if m else 11264


def h64_smem():
    import re
    m = re.search(r"#define H64_SMEM (\d+)", open(KERNEL64).read())
    return int(m.group(1)) if m else 26112


def h48_smem():
    import re
    m = re.search(r"#define H48_SMEM (\d+)", open(KERNEL48).read())
    return int(m.group(1)) if m else 26112


def lit(name, path, marker):
    src = open(path).read()
    return "// --- " + marker + " ---\nstatic const char * " + name + " =\n" + c_literal(src) + ";\n"


LAUNCHER = r'''// P1b 32-cell prefill attention launcher (H32): the partial kernel writes
// part[npos][32][groups][130], then the contiguous-output combine kernel folds it.
int32_t bi_kv_attn_batch_h32(int64_t cells, int64_t scales, int64_t q, int64_t out,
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
    static int smem_ready_h32 = 0;
    if (smem_ready_h32 == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_kv_partial_h32, 8, 11264, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_h32 = 1;
    }
    void * pargs[] = {&cells_addr, &scales_addr, &q_addr, &part_addr,
                      &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr};
    int rc = launch(g_kernel_kv_partial_h32, 32, (unsigned) groups, 1, 128, 1, 1, 11264,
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


H64_LAUNCHER = r'''// P3a 64-cell prefill attention launcher (H64, R=8 query positions a block): the partial
// kernel writes part[npos][32][groups][130], then the contiguous-output combine folds it.
int32_t bi_kv_attn_batch_h64(int64_t cells, int64_t scales, int64_t q, int64_t out,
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
    static int smem_ready_h64 = 0;
    if (smem_ready_h64 == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_kv_partial_h64, 8, H64_SMEM_VALUE, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_h64 = 1;
    }
    void * pargs[] = {&cells_addr, &scales_addr, &q_addr, &part_addr,
                      &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr};
    int rc = launch(g_kernel_kv_partial_h64, 16, (unsigned) groups, 1, 256, 1, 1, H64_SMEM_VALUE,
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

H48_LAUNCHER = r'''// P3a v7 64-cell prefill attention launcher (H48, R=6 query positions a block, 192 threads): the partial
// kernel writes part[npos][32][groups][130], then the contiguous-output combine folds it.
int32_t bi_kv_attn_batch_h48(int64_t cells, int64_t scales, int64_t q, int64_t out,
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
    static int smem_ready_h48 = 0;
    if (smem_ready_h48 == 0) {
        static const char * const attr_drv_names[] = {"libcuda.so.1", "libcuda.so", 0};
        void * attr_drv = bi_dlopen_first(attr_drv_names);
        typedef int (*bi_fn_cufattr)(void *, int, int, void *);
        bi_fn_cufattr cu_fattr = (bi_fn_cufattr) dlsym(attr_drv, "cuFuncSetAttribute");
        if (cu_fattr == 0 || cu_fattr(g_kernel_kv_partial_h48, 8, H48_SMEM_VALUE, 0) != 0) {
            return BI_ERR_KERNEL_LAUNCH;
        }
        smem_ready_h48 = 1;
    }
    void * pargs[] = {&cells_addr, &scales_addr, &q_addr, &part_addr,
                      &npos, &cap, &groups, &windowed, &nbatch,
                      &snap_c_addr, &snap_s_addr};
    int rc = launch(g_kernel_kv_partial_h48, 22, (unsigned) groups, 1, 192, 1, 1, H48_SMEM_VALUE,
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


def splice_shim(text):
    # 1. literals (insert once, refresh in place afterwards)
    for name, path, marker in (("BI_ATTN_COMBINE_SRC", COMBINE, "contiguous-output attention combine"),
                               ("BI_ATTN_H32_SRC", KERNEL, "P1b 32-cell prefill attention (kv_attn_partial_h32)"),
                               ("BI_ATTN_H64_SRC", KERNEL64, "P3a 64-cell prefill attention (kv_attn_partial_h64)"),
                               ("BI_ATTN_H48_SRC", KERNEL48, "P3a v7 64-cell prefill attention (kv_attn_partial_h48)")):
        mark = "static const char * " + name + " ="
        fresh = lit(name, path, marker)
        if mark not in text:
            anchor = "static int32_t bi_kernels_init(void) {"
            assert anchor in text
            text = text.replace(anchor, fresh + "\n" + anchor, 1)
            print("inserted", name, "literal")
        else:
            i = text.index(mark)
            # the literal block starts at its leading comment line if present
            ls = text.rfind("\n", 0, i) + 1
            # skip back over blank lines to the leading `// --- marker ---` comment if present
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
            # the literal is a run of quoted lines after the assignment line; the loop
            # consumes them through the `    "\n";` terminator (also a quoted line) and
            # stops at the first non-quoted line, so [ls, last) is the whole block.
            j = text.index("\n", i) + 1
            last = j
            while True:
                k = text.index("\n", j)
                if not text[j:k].lstrip().startswith('"'):
                    break
                j = k + 1
                last = j
            text = text[:ls] + fresh + text[last:]
            print("updated", name, "literal")
    # 2. source part list (check the initializer itself so the splice is idempotent
    #    whatever main's list form is; the old whole-file check matched the literal
    #    definitions instead and skipped / crashed on later runs)
    src_i = text.index("const char * const bi_src_parts[]")
    src_j = text.index("};", src_i)
    src_list = text[src_i:src_j]
    if "BI_ATTN_H32_SRC" not in src_list:
        old = "BI_P64_SRC, 0};"
        assert old in text
        text = text.replace(old, "BI_P64_SRC, BI_ATTN_COMBINE_SRC, BI_ATTN_H32_SRC, 0};", 1)
        print("added the two sources to bi_src_parts")
        src_i = text.index("const char * const bi_src_parts[]")
        src_j = text.index("};", src_i)
        src_list = text[src_i:src_j]
    # H64 source part appended next to BI_ATTN_H32_SRC, in whichever list form the
    # anchor uses (main's list is `BI_ATTN_COMBINE_SRC, BI_ATTN_H32_SRC, BI_CHUNK64_SRC, 0};`,
    # not the bare `BI_ATTN_H32_SRC, 0};` the earlier splice looked for).  Check the
    # bi_src_parts initializer itself, not the whole file (the literal is defined
    # elsewhere, so a whole-file substring check would always say "present").
    src_i = text.index("const char * const bi_src_parts[]")
    src_j = text.index("};", src_i)
    src_list = text[src_i:src_j]
    if "BI_ATTN_H64_SRC" not in src_list:
        assert "BI_ATTN_H32_SRC," in src_list, "bi_src_parts lacks BI_ATTN_H32_SRC"
        new_list = src_list.replace("BI_ATTN_H32_SRC,",
                                    "BI_ATTN_H32_SRC, BI_ATTN_H64_SRC,", 1)
        text = text[:src_i] + new_list + text[src_j:]
        print("added BI_ATTN_H64_SRC to bi_src_parts")
    src_i = text.index("const char * const bi_src_parts[]")
    src_j = text.index("};", src_i)
    src_list = text[src_i:src_j]
    if "BI_ATTN_H48_SRC" not in src_list:
        assert "BI_ATTN_H64_SRC," in src_list, "bi_src_parts lacks BI_ATTN_H64_SRC"
        new_list = src_list.replace("BI_ATTN_H64_SRC,",
                                    "BI_ATTN_H64_SRC, BI_ATTN_H48_SRC,", 1)
        text = text[:src_i] + new_list + text[src_j:]
        print("added BI_ATTN_H48_SRC to bi_src_parts")
    # 3. globals
    anchor = "static void * g_kernel_kv_partial_m = 0;\n"
    if "g_kernel_kv_partial_h32 = 0;" not in text:
        assert anchor in text
        add = ("static void * g_kernel_kv_combine_p64 = 0;\n"
               "static void * g_kernel_kv_partial_h32 = 0;\n")
        text = text.replace(anchor, anchor + add, 1)
        print("declared the h32 globals")
    # 3b. h64 globals
    anchor = "static void * g_kernel_kv_partial_h32 = 0;\n"
    if "g_kernel_kv_partial_h64 = 0;" not in text:
        assert anchor in text
        text = text.replace(anchor, anchor + "static void * g_kernel_kv_partial_h64 = 0;\n", 1)
        print("declared the h64 global")
    # 3b2. h48 global
    anchor = "static void * g_kernel_kv_partial_h64 = 0;\n"
    if "g_kernel_kv_partial_h48 = 0;" not in text:
        assert anchor in text
        text = text.replace(anchor, anchor + "static void * g_kernel_kv_partial_h48 = 0;\n", 1)
        print("declared the h48 global")
    # 3c. h64 fn declaration when h32 is already present
    if "fn_kv_partial_h32 = 0;" in text and "fn_kv_partial_h64 = 0;" not in text:
        a3 = "    void * fn_kv_partial_h32 = 0;\n"
        text = text.replace(a3, a3 + "    void * fn_kv_partial_h64 = 0;\n", 1)
        print("declared the h64 fn handle")
    if "fn_kv_partial_h64 = 0;" in text and "fn_kv_partial_h48 = 0;" not in text:
        a3b = "    void * fn_kv_partial_h64 = 0;\n"
        text = text.replace(a3b, a3b + "    void * fn_kv_partial_h48 = 0;\n", 1)
        print("declared the h48 fn handle")
    # 4. fn lookups
    anchor = "    void * fn_kv_partial_m = 0;\n"
    if "fn_kv_partial_h32 = 0;" not in text:
        assert anchor in text
        text = text.replace(anchor, anchor + "    void * fn_kv_combine_p64 = 0;\n"
                                          "    void * fn_kv_partial_h32 = 0;\n"
                                          "    void * fn_kv_partial_h64 = 0;\n", 1)
        print("declared the h32 fn handles")
    anchor = '        || cu_fn(&fn_kv_partial_m, mod, "kv_attn_partial_m") != 0\n'
    if "cu_fn(&fn_kv_partial_h32" not in text:
        assert anchor in text
        text = text.replace(anchor, anchor +
                            '        || cu_fn(&fn_kv_combine_p64, mod, "kv_attn_combine_p64") != 0\n'
                            '        || cu_fn(&fn_kv_partial_h32, mod, "kv_attn_partial_h32") != 0\n'
                            '        || cu_fn(&fn_kv_partial_h64, mod, "kv_attn_partial_h64") != 0\n', 1)
        print("looked up the h32 kernels")
    elif "ku_fn_h64" not in text and "cu_fn(&fn_kv_partial_h64" not in text:
        # already had the h32 lookup (pre-h64 tree): append the h64 lookup after it
        a2 = '        || cu_fn(&fn_kv_partial_h32, mod, "kv_attn_partial_h32") != 0\n'
        if a2 in text:
            text = text.replace(a2, a2 + '        || cu_fn(&fn_kv_partial_h64, mod, "kv_attn_partial_h64") != 0\n', 1)
            print("looked up the h64 kernel")
    # h48 lookup
    if "cu_fn(&fn_kv_partial_h48" not in text:
        a4 = '        || cu_fn(&fn_kv_partial_h64, mod, "kv_attn_partial_h64") != 0\n'
        assert a4 in text
        text = text.replace(a4, a4 + '        || cu_fn(&fn_kv_partial_h48, mod, "kv_attn_partial_h48") != 0\n', 1)
        print("looked up the h48 kernel")
    anchor = "    g_kernel_kv_partial_m = fn_kv_partial_m;\n"
    if "g_kernel_kv_partial_h32 = fn_kv_partial_h32;" not in text:
        assert anchor in text
        text = text.replace(anchor, anchor +
                            "    g_kernel_kv_combine_p64 = fn_kv_combine_p64;\n"
                            "    g_kernel_kv_partial_h32 = fn_kv_partial_h32;\n"
                            "    g_kernel_kv_partial_h64 = fn_kv_partial_h64;\n", 1)
        print("assigned the h32 kernel globals")
    if "g_kernel_kv_partial_h64 = fn_kv_partial_h64;" not in text:
        a2 = "    g_kernel_kv_partial_h32 = fn_kv_partial_h32;\n"
        if a2 in text:
            text = text.replace(a2, a2 + "    g_kernel_kv_partial_h64 = fn_kv_partial_h64;\n", 1)
            print("assigned the h64 kernel global")
    if "g_kernel_kv_partial_h48 = fn_kv_partial_h48;" not in text:
        a2b = "    g_kernel_kv_partial_h64 = fn_kv_partial_h64;\n"
        assert a2b in text
        text = text.replace(a2b, a2b + "    g_kernel_kv_partial_h48 = fn_kv_partial_h48;\n", 1)
        print("assigned the h48 kernel global")
    # 5. launcher (insert once; refresh its smem size in place afterwards so a kernel
    #    shared-size change does not need a hand edit)
    if "bi_kv_attn_batch_h32(" not in text:
        anchor = "int32_t bi_kv_attn_batch_m("
        assert anchor in text
        text = text.replace(anchor, LAUNCHER.replace("11264", str(h32_smem())) + anchor, 1)
        print("inserted bi_kv_attn_batch_h32 launcher")
    else:
        s = text.index("int32_t bi_kv_attn_batch_h32(")
        e = text.index("\n}\n", s) + 3
        fn = text[s:e]
        import re as _re
        fn2 = _re.sub(r"g_kernel_kv_partial_h32, 8, \d+, 0",
                      f"g_kernel_kv_partial_h32, 8, {h32_smem()}, 0", fn)
        fn2 = _re.sub(r"g_kernel_kv_partial_h32, 32, \(unsigned\) groups, 1, 128, 1, 1, \d+,",
                      f"g_kernel_kv_partial_h32, 32, (unsigned) groups, 1, 128, 1, 1, {h32_smem()},", fn2)
        if fn2 != fn:
            text = text[:s] + fn2 + text[e:]
            print("updated the h32 launcher smem")
    # 5b. H64 launcher (insert once; refresh its smem + grid in place)
    if "bi_kv_attn_batch_h64(" not in text:
        anchor = "int32_t bi_kv_attn_batch_h32("
        assert anchor in text
        fnd = H64_LAUNCHER.replace("H64_SMEM_VALUE", str(h64_smem()))
        text = text.replace(anchor, fnd + anchor, 1)
        print("inserted bi_kv_attn_batch_h64 launcher")
    else:
        s2 = text.index("int32_t bi_kv_attn_batch_h64(")
        e2 = text.index("\n}\n", s2) + 3
        fn = text[s2:e2]
        import re as _re
        fn2 = _re.sub(r"g_kernel_kv_partial_h64, 8, \d+, 0",
                      f"g_kernel_kv_partial_h64, 8, {h64_smem()}, 0", fn)
        fn2 = _re.sub(r"g_kernel_kv_partial_h64, 16, \(unsigned\) groups, 1, 256, 1, 1, \d+,",
                      f"g_kernel_kv_partial_h64, 16, (unsigned) groups, 1, 256, 1, 1, {h64_smem()},", fn2)
        if fn2 != fn:
            text = text[:s2] + fn2 + text[e2:]
            print("updated the h64 launcher")
    # 5c. H48 launcher (insert once; refresh its smem + grid in place)
    if "bi_kv_attn_batch_h48(" not in text:
        anchor = "int32_t bi_kv_attn_batch_h64("
        assert anchor in text
        fnd = H48_LAUNCHER.replace("H48_SMEM_VALUE", str(h48_smem()))
        text = text.replace(anchor, fnd + anchor, 1)
        print("inserted bi_kv_attn_batch_h48 launcher")
    else:
        s3 = text.index("int32_t bi_kv_attn_batch_h48(")
        e3 = text.index("\n}\n", s3) + 3
        fn = text[s3:e3]
        import re as _re
        fn2 = _re.sub(r"g_kernel_kv_partial_h48, 8, \d+, 0",
                      f"g_kernel_kv_partial_h48, 8, {h48_smem()}, 0", fn)
        fn2 = _re.sub(r"g_kernel_kv_partial_h48, 22, \(unsigned\) groups, 1, 192, 1, 1, \d+,",
                      f"g_kernel_kv_partial_h48, 22, (unsigned) groups, 1, 192, 1, 1, {h48_smem()},", fn2)
        if fn2 != fn:
            text = text[:s3] + fn2 + text[e3:]
            print("updated the h48 launcher")
    return text


H32_SYS = '''    /// P1b 32-cell prefill attention (H32): 64 contiguous query positions a call, part
    /// [npos][32][groups][130], folded by the contiguous-output combine kernel.
    priv fn bi_kv_attn_batch_h32(cells: i64, scales: i64, q: i64, out: i64,
                                 part: i64, npos: i64, nbatch: i64, cap: i64,
                                 groups: i64, windowed: i64, snap_cells: i64,
                                 snap_scales: i64) -> i32 = "bi_kv_attn_batch_h32"
'''

H64_SYS = '''    /// P3a 64-cell prefill attention (H64, R=8 query positions a block): 64 contiguous
    /// query positions a call, part [npos][32][groups][130], folded by the same combine kernel.
    priv fn bi_kv_attn_batch_h64(cells: i64, scales: i64, q: i64, out: i64,
                                 part: i64, npos: i64, nbatch: i64, cap: i64,
                                 groups: i64, windowed: i64, snap_cells: i64,
                                 snap_scales: i64) -> i32 = "bi_kv_attn_batch_h64"
'''

H48_SYS = '''    /// P3a v7 64-cell prefill attention (H48, R=6 query positions a block, 192 threads):
    /// 64 contiguous query positions a call, part [npos][32][groups][130], folded by the
    /// same combine kernel.
    priv fn bi_kv_attn_batch_h48(cells: i64, scales: i64, q: i64, out: i64,
                                 part: i64, npos: i64, nbatch: i64, cap: i64,
                                 groups: i64, windowed: i64, snap_cells: i64,
                                 snap_scales: i64) -> i32 = "bi_kv_attn_batch_h48"
'''


def splice_sys(text):
    if "bi_kv_attn_batch_h32" in text:
        if "bi_kv_attn_batch_h64" not in text:
            anchor = '    priv fn bi_kv_attn_batch_h32('
            assert anchor in text
            i = text.index(anchor)
            j = text.index('\n', text.index('-> i32 = "bi_kv_attn_batch_h32"', i)) + 1
            text = text[:j] + H64_SYS + text[j:]
            print("declared bi_kv_attn_batch_h64 in sys.blood")
        if "bi_kv_attn_batch_h48" not in text:
            anchor = '    priv fn bi_kv_attn_batch_h64('
            assert anchor in text
            i = text.index(anchor)
            j = text.index('\n', text.index('-> i32 = "bi_kv_attn_batch_h64"', i)) + 1
            text = text[:j] + H48_SYS + text[j:]
            print("declared bi_kv_attn_batch_h48 in sys.blood")
        return text
    anchor = '    priv fn bi_kv_attn_batch_m(cells: i64, scales: i64,'
    assert anchor in text
    i = text.index(anchor)
    j = text.index('\n', text.index('-> i32 = "bi_kv_attn_batch_m";', i)) + 1
    text = text[:j] + H32_SYS + H64_SYS + H48_SYS + text[j:]
    print("declared bi_kv_attn_batch_h32 in sys.blood")
    return text


def splice_pkg(text):
    old = '            "bi_kv_attn_batch_m",\n'
    if '"bi_kv_attn_batch_h32"' not in text:
        assert old in text
        text = text.replace(old, old + '            "bi_kv_attn_batch_h32",\n', 1)
        print("added bi_kv_attn_batch_h32 to package.blood")
    if '"bi_kv_attn_batch_h64"' not in text:
        old2 = '            "bi_kv_attn_batch_h32",\n'
        assert old2 in text
        text = text.replace(old2, old2 + '            "bi_kv_attn_batch_h64",\n', 1)
        print("added bi_kv_attn_batch_h64 to package.blood")
    if '"bi_kv_attn_batch_h48"' not in text:
        old3 = '            "bi_kv_attn_batch_h64",\n'
        assert old3 in text
        text = text.replace(old3, old3 + '            "bi_kv_attn_batch_h48",\n', 1)
        print("added bi_kv_attn_batch_h48 to package.blood")
    return text


H32_DECL = ("    /// P1b 32-cell prefill attention: one call serves up to 64 contiguous query positions\n"
            "    /// q/o [npos][32][128] f32, part [npos][32][groups][130] f32.\n"
            "    fn kv_attn_batch_h32(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer, part: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n")

H32_IMPL = '''    /// P1b 32-cell prefill attention (H32): one call serves up to 64 contiguous query
    /// positions; q/o [npos][32][128] f32, part [npos][32][groups][130] f32.
    fn kv_attn_batch_h32(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,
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
        let rc = Sys.bi_kv_attn_batch_h32(cells.handle.to_i64(), scales.handle.to_i64(),
            q.handle.to_i64(), o.handle.to_i64(), part.handle.to_i64(),
            npos.to_i64(), nbatch.to_i64(), cap.to_i64(), groups.to_i64(), flag,
            snap_cells.handle.to_i64(), snap_scales.handle.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

'''


H64_DECL = ("    /// P3a 64-cell prefill attention (H64, R=8 query positions a block): one call serves up to\n"
            "    /// 64 contiguous query positions; q/o [npos][32][128] f32, part [npos][32][groups][130] f32.\n"
            "    fn kv_attn_batch_h64(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer, part: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n")

H64_IMPL = '''    /// P3a 64-cell prefill attention (H64, R=8 query positions a block): one call serves up to
    /// 64 contiguous query positions; q/o [npos][32][128] f32, part [npos][32][groups][130] f32.
    fn kv_attn_batch_h64(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,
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
        let rc = Sys.bi_kv_attn_batch_h64(cells.handle.to_i64(), scales.handle.to_i64(),
            q.handle.to_i64(), o.handle.to_i64(), part.handle.to_i64(),
            npos.to_i64(), nbatch.to_i64(), cap.to_i64(), groups.to_i64(), flag,
            snap_cells.handle.to_i64(), snap_scales.handle.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

'''


H48_DECL = ("    /// P3a v7 64-cell prefill attention (H48, R=6 query positions a block, 192 threads): one call serves up to\n"
            "    /// 64 contiguous query positions; q/o [npos][32][128] f32, part [npos][32][groups][130] f32.\n"
            "    fn kv_attn_batch_h48(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer, part: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n")

H48_IMPL = '''    /// P3a v7 64-cell prefill attention (H48, R=6 query positions a block, 192 threads): one call serves up to
    /// 64 contiguous query positions; q/o [npos][32][128] f32, part [npos][32][groups][130] f32.
    fn kv_attn_batch_h48(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,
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
        let rc = Sys.bi_kv_attn_batch_h48(cells.handle.to_i64(), scales.handle.to_i64(),
            q.handle.to_i64(), o.handle.to_i64(), part.handle.to_i64(),
            npos.to_i64(), nbatch.to_i64(), cap.to_i64(), groups.to_i64(), flag,
            snap_cells.handle.to_i64(), snap_scales.handle.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

'''


def splice_cuda(text):
    if "fn kv_attn_batch_h32(" not in text:
        lines = text.split("\n")
        hit = -1
        for idx, l in enumerate(lines):
            if l.startswith("    fn kv_attn_batch_m(cells: Buffer, scales: Buffer, q0: Buffer,") and l.rstrip().endswith("fails { Error }"):
                hit = idx
                break
        assert hit >= 0
        lines.insert(hit + 1, H32_DECL.rstrip("\n"))
        text = "\n".join(lines)
        print("declared kv_attn_batch_h32")
    anchor = "    fn kv_attn_batch_m(cells: Buffer, scales: Buffer,\n"
    assert anchor in text
    if "Sys.bi_kv_attn_batch_h32" not in text:
        i = text.index(anchor)
        e = text.index("\n    }\n", i) + len("\n    }\n")
        text = text[:e] + "\n" + H32_IMPL + text[e:]
        print("inserted kv_attn_batch_h32 implementation")
    if "fn kv_attn_batch_h64(" not in text:
        anchor2 = "    fn kv_attn_batch_h32(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer, part: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n"
        assert anchor2 in text
        text = text.replace(anchor2, anchor2 + H64_DECL, 1)
        print("declared kv_attn_batch_h64")
    if "Sys.bi_kv_attn_batch_h64" not in text:
        s3 = text.index("    fn kv_attn_batch_h32(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,\n")
        e3 = text.index("\n    }\n", s3) + len("\n    }\n")
        text = text[:e3] + "\n" + H64_IMPL + text[e3:]
        print("inserted kv_attn_batch_h64 implementation")
    if "fn kv_attn_batch_h48(" not in text:
        anchor3 = "    fn kv_attn_batch_h64(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer, part: Buffer, npos: u64, nbatch: u64, cap: u64, groups: u64, windowed: bool, snap_cells: Buffer, snap_scales: Buffer) fails { Error }\n"
        assert anchor3 in text
        text = text.replace(anchor3, anchor3 + H48_DECL, 1)
        print("declared kv_attn_batch_h48")
    if "Sys.bi_kv_attn_batch_h48" not in text:
        s4 = text.index("    fn kv_attn_batch_h64(cells: Buffer, scales: Buffer, q: Buffer, o: Buffer,\n")
        e4 = text.index("\n    }\n", s4) + len("\n    }\n")
        text = text[:e4] + "\n" + H48_IMPL + text[e4:]
        print("inserted kv_attn_batch_h48 implementation")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    for p, f in ((SHIM, splice_shim), (SYSB, splice_sys), (PKGB, splice_pkg), (CUDAB, splice_cuda)):
        t = open(p).read()
        t2 = f(t)
        if a.apply and t2 != t:
            open(p, "w").write(t2)
            print("wrote", p)
        elif t2 != t:
            print("would change", p)


if __name__ == "__main__":
    main()
