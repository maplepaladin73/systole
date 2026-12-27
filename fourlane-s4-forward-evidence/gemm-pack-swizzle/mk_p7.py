#!/usr/bin/env python3
# p7: the pack-swizzle probe (8.60 candidate).
#   The shipped b7 consumer reads two code bytes a k-tile -- t4 and t4+4 within the
#   group's 8-byte half -- as two u8 shared loads plus two lut16 lookups. The pack
#   swizzle permutes each 8-byte group to [0,4,1,5,2,6,3,7] so the pair a thread needs
#   is adjacent, and the consumer takes one u16 shared load instead (the lut16
#   lookups stay, two a k-tile). Parity is exact: the permuted buffer is a bijection
#   of the bytes and the pair read is its inverse, so p7's y is bit-identical to b7's.
import sys

src = open("/tmp/w_barrier7.cu").read()
i = src.find("gemm_tma_b7(")
k = src.rfind('extern "C"', 0, i)
j = src.find('extern "C"', i + 10)
if j < 0:
    j = len(src)
b7 = src[k:j]
assert "uint4" in b7 and "WU_CWAIT" in b7

old = """        const int inu0 = ((kt & 1) ? 8 : 0) + t4;
        const int inu1 = ((kt & 1) ? 12 : 4) + t4;
        const u32 c0 = lut16[scode[buf][sw + inu0]];
        const u32 c1 = lut16[scode[buf][sw + inu1]];"""
new = """        const u16 pr = *(const u16 *) (&scode[buf][sw + (((kt & 1) ? 8 : 0) + (t4 << 1))]);
        const u32 c0 = lut16[(u32) (pr & 0xffu)];
        const u32 c1 = lut16[(u32) (pr >> 8)];"""
assert b7.count(old) == 1, "b7 consumer anchor not found in b7 slice"

p7 = b7.replace("gemm_tma_b7(", "gemm_tma_p7(").replace(old, new)

open("/tmp/w_p7.cu", "w").write(src + "\n\n" + p7 + "\n")
print("wrote /tmp/w_p7.cu with b7 (baseline, unpermuted) and p7 (u16 pair loads, permuted codes)")
