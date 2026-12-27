#!/usr/bin/env python3
# Floor probes against the SHIPPED b7 structure (256.0 us):
#   z7: compute replaced by 2 dependent shared loads -> the new structure's floor
#   m7: x/code loads replaced by constants, mma+mul kept -> compute cost in isolation
import sys

src = open("/tmp/w_barrier7.cu").read()
i = src.find("gemm_tma_b7(")
k = src.rfind('extern "C"', 0, i)
j = src.find('extern "C"', i + 10)
if j < 0:
    j = len(src)
b7 = src[k:j]
assert "uint4" in b7 and "WU_CWAIT" in b7

def rep(s, old, new):
    assert old in s, f"missing: {old[:70]!r}"
    return s.replace(old, new)

# ---- z7: the compute block (bb-prep + x reads + mma loop) -> 2 dependent loads ----
z7 = b7.replace("gemm_tma_b7(", "gemm_tma_z7(")
a = z7.find("    const int gbase = c << 4;")
b = z7.find('    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"')
assert a > 0 and b > a, (a, b)
floor = """    const u32 * zbase = (const u32 *) (scode[buf]);
    const u32 t0 = zbase[(tid + c) & 63];
    const u32 t1 = ((const u32 *) (sxhl[buf]))[(t0 + tid) & 2175];
    d0 = d0 + (float) t1 * 1.0e-9f + (float) t0 * 1.0e-9f;
"""
z7 = z7[:a] + floor + z7[b:]

# ---- m7: loads -> constants, mma+mul kept ----
m7 = b7.replace("gemm_tma_b7(", "gemm_tma_m7(")
m7 = rep(m7,
    "        const u32 c0 = lut16[scode[buf][sw + inu0]];",
    "        const u32 c0 = 0x3C003C00u;")
m7 = rep(m7,
    "        const u32 c1 = lut16[scode[buf][sw + inu1]];",
    "        const u32 c1 = 0x3C003C00u;")
m7 = rep(m7,
    "      const uint4 xv = *(const uint4 *) (xbase + (kt << 4) + (t4 << 2));",
    "      const uint4 xv = make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);")

open("/tmp/w_floor7.cu", "w").write(src + "\n\n" + z7 + "\n\n" + m7 + "\n")
print("wrote /tmp/w_floor7.cu with z7 (2-load floor) and m7 (constant loads, mma kept)")
