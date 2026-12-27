#!/usr/bin/env python3
# bench_p7.c: bench_floor7.c re-pointed at the pack-swizzle probe --
# two variants in one run: b7 over the original codes buffer, p7 over the
# byte-permuted copy (each 8-byte group reordered to [0,4,1,5,2,6,3,7], the
# inverse of the consumer's u16 pair read). Parity for both against gemm_ref
# on the original buffer: p7's y must be bit-identical to b7's.
import os
import io

EVD = os.path.expanduser("~'/.openclaw/workspace/research/blood-inference-engine/fourlane-s4-forward-evidence/gemm-barrier-sweep/")'
src = io.open(EVD + "bench_floor7.c", encoding="utf-8").read()


def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, f"count {src.count(old)} != {cnt}: {old[:70]!r}"
    src = src.replace(old, new)


# The permuted codes buffer and its tensor map, right after the original tm copy.
rep(
    '    int rc = cu_tm(tm, 0, 2, (void*) codes, dims, strides, box, estr, 0, 3, 2, 0);\n'
    '    if (rc) { fprintf(stderr, "EncodeTiled -> %d\\n", rc); return 1; }\n'
    '    CHECK(cu_memcpy((void*) tm_dev, tm, 128, 1), "copy tm");\n',
    '    int rc = cu_tm(tm, 0, 2, (void*) codes, dims, strides, box, estr, 0, 3, 2, 0);\n'
    '    if (rc) { fprintf(stderr, "EncodeTiled -> %d\\n", rc); return 1; }\n'
    '    CHECK(cu_memcpy((void*) tm_dev, tm, 128, 1), "copy tm");\n'
    '\n'
    '    // p7\'s codes: each 8-byte group reordered to [0,4,1,5,2,6,3,7], so the\n'
    '    // consumer\'s u16 pair read is the exact inverse and the result is bit-identical.\n'
    '    unsigned long long pcodes = 0;\n'
    '    CHECK(cu_alloc(&pcodes, code_bytes), "alloc pcodes");\n'
    '    unsigned char* hcp = (unsigned char*) malloc(code_bytes);\n'
    '    for (long long i = 0; i < (long long) code_bytes; i += 8) {\n'
    '        for (int j = 0; j < 4; ++j) {\n'
    '            hcp[i + 2 * j] = hc[i + j];\n'
    '            hcp[i + 2 * j + 1] = hc[i + j + 4];\n'
    '        }\n'
    '    }\n'
    '    CHECK(cu_memcpy((void*) pcodes, hcp, code_bytes, 1), "copy pcodes");\n'
    '    unsigned char tm2[128]; memset(tm2, 0, sizeof(tm2));\n'
    '    rc = cu_tm(tm2, 0, 2, (void*) pcodes, dims, strides, box, estr, 0, 3, 2, 0);\n'
    '    if (rc) { fprintf(stderr, "EncodeTiled2 -> %d\\n", rc); return 1; }\n'
    '    unsigned long long tm2_dev = 0;\n'
    '    CHECK(cu_alloc(&tm2_dev, 1024), "alloc tm2");\n'
    '    CHECK(cu_memcpy((void*) tm2_dev, tm2, 128, 1), "copy tm2");\n',
)

# Two variants: b7 (original) and p7 (permuted), p7 through the second tensor map.
rep(
    '    const char* names[4] = {"gemm_tma_b7", "gemm_tma_z7", "gemm_tma_m7", 0};\n'
    '    for (int v = 0; v < 3; ++v) {',
    '    const char* names[3] = {"gemm_tma_b7", "gemm_tma_p7", 0};\n'
    '    for (int v = 0; v < 2; ++v) {',
)

rep(
    '        void* am_u[16] = { &tma, &xia, &xia, &sa, &yp[0], &yp[1], &yp[2], &yp[3],\n'
    '                           &yp[4], &yp[5], &yp[6], &yp[7], &i_rows, &i_cols, &ts, &i_live };',
    '        void* am_u[16] = { &tma, &xia, &xia, &sa, &yp[0], &yp[1], &yp[2], &yp[3],\n'
    '                           &yp[4], &yp[5], &yp[6], &yp[7], &i_rows, &i_cols, &ts, &i_live };\n'
    '        unsigned long long tm2a = tm2_dev;\n'
    '        void* am_p[16];\n'
    '        memcpy(am_p, am_u, sizeof(am_u));\n'
    '        am_p[0] = &tm2a;',
)

rep(
    '        void** amv = is_u ? am_u : am;',
    '        void** amv = (v == 0) ? am_u : am_p;',
)

io.open("/tmp/bench_p7.c", "w", encoding="utf-8").write(src)
print("wrote /tmp/bench_p7.c")
