#!/usr/bin/env python3
# b6: syncthreads -> async software-pipelined sync via consumer-arrival barriers.
# Design (derived after b5's scale-slot race):
#   - cbar[3] indexed by scale slot; init count 1024 (all threads arrive).
#   - End of iteration c (after mma reads AND the scale write of chunk c+1 into
#     slot (c+1)%3): every thread arrives cbar[(c+1)%3].
#   - Iteration c (c>=1): every thread waits cbar[c%3] phase floor((c-1)/3)
#     (parity &1) -- i.e. waits until ALL threads finished end-of-iteration c-1.
#     That single wait protects both the scale read of slot c%3 (written at end
#     of c-1) and, for tid 0, the copy of chunk c+1 into the buffer previously
#     consumed at c-1. One iteration of pipeline slack instead of a rendezvous.
#   - c=0: no wait (prologue wrote slot 0; buf 1 never used), as shipped.
import sys

src = open("/tmp/w_sweep.cu").read()
i = src.find("gemm_tma_u(")
k = src.rfind('extern "C"', 0, i)
j = src.find('extern "C"', i + 10)
if j < 0:
    j = len(src)
u = src[k:j]
assert "uint4" in u and "WU_WAIT" in u

def rep(s, old, new):
    assert old in s, f"missing: {old[:60]!r}"
    return s.replace(old, new)

b6 = u.replace("gemm_tma_u(", "gemm_tma_b6(")
b6 = rep(b6,
    "  __shared__ u8 sscale8[2][WG_RPB * WT_SCAROW];",
    "  __shared__ u8 sscale8[3][WG_RPB * WT_SCAROW];")
b6 = rep(b6,
    "  __shared__ __align__(8) unsigned long long mbar[2];",
    "  __shared__ __align__(8) unsigned long long mbar[2];\n"
    "  __shared__ __align__(8) unsigned long long cbar[3];")
b6 = rep(b6,
    "  unsigned long long sc_s, sxh_s, sxl_s, m_s;",
    "  unsigned long long sc_s, sxh_s, sxl_s, m_s, cb_s;")
b6 = rep(b6,
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));',
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));\n'
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(cb_s) : "l"((unsigned long long) &cbar[0]));')
# CWAIT macro after the WU_WAIT macro
w = b6.find("#define WU_WAIT(buf, ph)")
wend = b6.find("\n\n", w)
cwait = """
  // async pipeline sync: wait until every thread finished end-of-iteration
  // (c-1) -- covers the scale write of slot (c)%3 and the x/scode reads tid 0
  // is about to overwrite with chunk (c+1)'s copy
  #define WU_CWAIT(slot, ph) asm volatile( \\
    "{\\n\\t.reg .pred P;\\n" \\
    "WCW:\\n\\t" \\
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\\n\\t" \\
    "@!P bra WCW;\\n\\t" \\
    "}\\n" :: "l"(cb_s + ((slot) << 3)), "r"(ph))
"""
b6 = b6[:wend] + cwait + b6[wend:]
b6 = rep(b6,
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));',
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));\n'
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s));\n'
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 8));\n'
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 16));')
# loop head: syncthreads -> the pipelined wait (all threads), then tid-0 issues
b6 = rep(b6,
    """    WU_WAIT(buf, (c >> 1) & 1);
    WU_EXPECT(c + 1);
    __syncthreads();
    WU_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WU_SLOAD(c + 2);
""",
    """    WU_WAIT(buf, (c >> 1) & 1);
    if (c >= 1) {
      WU_CWAIT((c % 3), (((c - 1) / 3) & 1));
    }
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);
""")
# compute reads scale slot c%3
b6 = rep(b6,
    "        const u16 sc = slut[sscale8[buf][r * WT_SCAROW + kt]];",
    "        const u16 sc = slut[sscale8[c % 3][r * WT_SCAROW + kt]];")
# end of iteration: scale write into slot (c+1)%3, arrive, then sreg reload
tail_anchor = """      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                   : "r"(a0l), "r"(z), "r"(a2l), "r"(z), "r"(bb0[j]), "r"(bb1[j]));
    }
  }
"""
new_tail = """      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                   : "r"(a0l), "r"(z), "r"(a2l), "r"(z), "r"(bb0[j]), "r"(bb1[j]));
    }
    sscale8[(c + 1) % 3][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "l"(cb_s + (((c + 1) % 3) << 3)) : "memory");
    WU_SLOAD(c + 2);
  }
"""
assert tail_anchor in b6, "mma tail anchor not found"
b6 = b6.replace(tail_anchor, new_tail)

open("/tmp/w_barrier6.cu", "w").write(src + "\n\n" + b6 + "\n")
print("wrote /tmp/w_barrier6.cu with b6 (async pipelined sync)")
