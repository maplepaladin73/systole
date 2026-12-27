#!/usr/bin/env python3
# Barrier-path probes from the u kernel (now shipped, 270.3 us):
#   b1: no in-loop __syncthreads at all (RACY floor probe -- sizes the sync cost)
#   b5: syncthreads -> consumer-arrival back-pressure (parity-correct design)
#       - cbar[2] mbarriers, init count 1024; every thread arrives after compute
#       - tid 0 waits cbar[target] before issuing the copy that overwrites a buffer
#       - sscale8 ring deepened 2 -> 3 (the write moves after compute; lag analysis
#         under the CWAIT gate gives max lag 1, and (c-1)%3 != (c+1)%3)
import sys

src = open("/tmp/w_sweep.cu").read()
i = src.find("gemm_tma_u(")
k = src.rfind('extern "C"', 0, i)
j = src.find('extern "C"', i + 10)
if j < 0:
    j = len(src)
u = src[k:j]
assert "uint4" in u and "WU_WAIT" in u

# ---------- b1: drop the in-loop syncthreads ----------
b1 = u.replace("gemm_tma_u(", "gemm_tma_b1(")
old_loop_head = """    WU_WAIT(buf, (c >> 1) & 1);
    WU_EXPECT(c + 1);
    __syncthreads();
    WU_COPIES(c + 1);"""
new_loop_head = """    WU_WAIT(buf, (c >> 1) & 1);
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);"""
assert old_loop_head in b1, "b1 loop head not found"
b1 = b1.replace(old_loop_head, new_loop_head)

# ---------- b5: consumer-arrival back-pressure ----------
b5 = u.replace("gemm_tma_u(", "gemm_tma_b5(")

def rep(s, old, new):
    assert old in s, f"missing: {old[:60]!r}"
    return s.replace(old, new)

# shared decls: cbar + depth-3 scale ring
b5 = rep(b5,
    "  __shared__ u8 sscale8[2][WG_RPB * WT_SCAROW];",
    "  __shared__ u8 sscale8[3][WG_RPB * WT_SCAROW];")
b5 = rep(b5,
    "  __shared__ __align__(8) unsigned long long mbar[2];",
    "  __shared__ __align__(8) unsigned long long mbar[2];\n"
    "  __shared__ __align__(8) unsigned long long cbar[2];")
# cvta decl + cbar cvta
b5 = rep(b5,
    "  unsigned long long sc_s, sxh_s, sxl_s, m_s;",
    "  unsigned long long sc_s, sxh_s, sxl_s, m_s, cb_s;")
b5 = rep(b5,
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));',
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));\n'
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(cb_s) : "l"((unsigned long long) &cbar[0]));')
# CWAIT macro after WU_WAIT macro
w = b5.find("#define WU_WAIT(buf, ph)")
wend = b5.find("\n\n", w)
cwait = """
  // consumer back-pressure: tid 0 waits until every thread arrived the target
  // buffer's previous use before issuing the copy that overwrites it
  #define WU_CWAIT(buf, ph) asm volatile( \\
    "{\\n\\t.reg .pred P;\\n" \\
    "WCW:\\n\\t" \\
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\\n\\t" \\
    "@!P bra WCW;\\n\\t" \\
    "}\\n" :: "l"(cb_s + ((buf) << 3)), "r"(ph))
"""
b5 = b5[:wend] + cwait + b5[wend:]
# cbar init: count 1024
b5 = rep(b5,
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));',
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));\n'
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s));\n'
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 8));')
# loop head: drop syncthreads, add tid-0 consumer wait + copies
b5 = rep(b5, old_loop_head, """    WU_WAIT(buf, (c >> 1) & 1);
    if (tid == 0 && c >= 1) {
      WU_CWAIT(((c + 1) & 1), (((c - 1) >> 1) & 1));
    }
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);""")
# scale write + sreg reload move after compute (sreg holds chunk c+1 scales at
# the write; SLOAD(c+2) must not clobber it before then); compute reads slot c%3
b5 = rep(b5,
    "    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;\n    WU_SLOAD(c + 2);\n",
    "")
b5 = rep(b5,
    "        const u16 sc = slut[sscale8[buf][r * WT_SCAROW + kt]];",
    "        const u16 sc = slut[sscale8[c % 3][r * WT_SCAROW + kt]];")
# arrive + scale write + sreg reload after the mma loop (before the c-loop closes)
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
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "l"(cb_s + ((buf) << 3)) : "memory");
    sscale8[(c + 1) % 3][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WU_SLOAD(c + 2);
  }
"""
assert tail_anchor in b5, "mma tail anchor not found"
b5 = b5.replace(tail_anchor, new_tail)

open("/tmp/w_barrier.cu", "w").write(src + "\n\n" + b1 + "\n\n" + b5 + "\n")
print("wrote /tmp/w_barrier.cu with b1 (racy floor) and b5 (consumer back-pressure)")
