import re

t = open("/tmp/bench_sweep.c").read()

# padded split buffer covers both splitters
old = "    const unsigned long long split_bytes = (unsigned long long) nchunk * 8 * 256 * 2;"
assert old in t
t = t.replace(old, "    const unsigned long long split_bytes = (unsigned long long) nchunk * 8 * 264 * 2;")

old = '    CHECK(cu_fn(&fn_split, mod, "x_split8"), "split");'
assert old in t
t = t.replace(old, '''    CHECK(cu_fn(&fn_split, mod, "x_split8"), "split");
    void* fn_split_p;
    CHECK(cu_fn(&fn_split_p, mod, "x_split8p"), "splitp");''')

# per-variant: use the padded splitter for gemm_tma_w
old = '        CHECK(cu_launch(fn_split, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, asp, 0), "split");\n        int lrc = cu_launch(fn, gblocks, 1, 1, 1024, 1, 1, 0, 0, am, 0);'
assert old in t
t = t.replace(old, '''        void* fs = (strcmp(name, "gemm_tma_w") == 0) ? fn_split_p : fn_split;
        CHECK(cu_launch(fs, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, asp, 0), "split");
        int lrc = cu_launch(fn, gblocks, 1, 1, 1024, 1, 1, 0, 0, am, 0);''')

# timing loop splitter too
old = "            cu_launch(fn_split, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, asp, 0);"
assert old in t
t = t.replace(old, "            cu_launch(fs, (unsigned) nchunk, 1, 1, 256, 1, 1, 0, 0, asp, 0);")

names = 'const char* names[9] = {"gemm_nvfp4_tma", "gemm_tma_z", "gemm_tma_w", "gemm_tma_q", "gemm_tma_x", "gemm_tma_n2", "gemm_tma_n3", "gemm_tma_n4", 0};'
t = re.sub(r"const char\* names\[\d+\] = \{[^}]*\};", names, t)
t = re.sub(r"for \(int v = 0; v < \d+; \+\+v\)", "for (int v = 0; v < 8; ++v)", t)

open("/tmp/bench_sweep.c", "w").write(t)
print("bench patched for w variant")
