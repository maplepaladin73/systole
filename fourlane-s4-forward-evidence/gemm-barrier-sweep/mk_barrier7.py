#!/usr/bin/env python3
# b6f: b6 + one __syncthreads after the prologue scale write (the c=0 race:
#      shipped orders prologue writes with iteration-0's sync; syncthreads-free
#      variants need it explicitly). Diagnostic: validates the mbarrier sync.
# b7:  the floor-chasing design -- per-thread REGISTER scales (sscale8 gone, no
#      block-wide scale ordering at all), tid-0-only consumer wait before the
#      copy that overwrites a buffer, no other sync in the loop.
import sys

src = open("/tmp/w_sweep.cu").read()
i = src.find("gemm_tma_u(")
k = src.rfind('extern "C"', 0, i)
j = src.find('extern "C"', i + 10)
if j < 0:
    j = len(src)
u = src[k:j]
assert "uint4" in u and "WU_WAIT" in u

def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, f"count {s.count(old)} != {cnt}: {old[:60]!r}"
    return s.replace(old, new)

# ---------------- b6f ----------------
b6f = src
# regenerate b6 from the b6 generator output instead: simpler to load it
b6src = open("/tmp/w_barrier6.cu").read()
i6 = b6src.find("gemm_tma_b6(")
k6 = b6src.rfind('extern "C"', 0, i6)
j6 = b6src.find('extern "C"', i6 + 10)
if j6 < 0:
    j6 = len(b6src)
b6 = b6src[k6:j6]
b6f = b6.replace("gemm_tma_b6(", "gemm_tma_b6f(")
old_pro = """  WU_SLOAD(1);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;"""
new_pro = """  WU_SLOAD(1);
  __syncthreads();

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;"""
assert old_pro in b6f
b6f = b6f.replace(old_pro, new_pro)

# ---------------- b7 ----------------
b7 = u.replace("gemm_tma_u(", "gemm_tma_b7(")

# 1. drop the sscale8 decl and the s_sr/s_sg staging machinery
b7 = rep(b7, "  __shared__ u8 sscale8[2][WG_RPB * WT_SCAROW];\n", "")
old_stg = """  const int s_sr = tid >> 4;
  const int s_sg = tid & 15;
  u32 sreg;
  #define WU_SLOAD(c) do { \\
    const int gb = (c) << 4; \\
    sreg = 0u; \\
    if ((first + s_sr) < rows && gb + s_sg < groups) \\
      sreg = (u32) scales[(long long)(first + s_sr) * groups + gb + s_sg]; \\
  } while (0)
"""
new_stg = """  // per-thread register scales: this thread reads scale bytes at
  // (r, kt) for kt = kh + 4j -- its own four bytes a chunk, prefetched two
  // chunks ahead, so no shared scale staging and no block-wide ordering.
  const int s_r = (nt << 3) + g4;
  u8 scur[4];
  u8 snxt[4];
  #define WU_SLOAD4(c, dst) do { \\
    const int gb = (c) << 4; \\
    _Pragma("unroll") \\
    for (int jj = 0; jj < 4; ++jj) { \\
      const int kt = kh + 4 * jj; \\
      dst[jj] = 0u; \\
      if ((first + s_r) < rows && gb + kt < groups) \\
        dst[jj] = scales[(long long)(first + s_r) * groups + gb + kt]; \\
    } \\
  } while (0)
"""
assert old_stg in b7, "staging block not found"
b7 = b7.replace(old_stg, new_stg)

# 2. prologue: replace the staged writes with register loads
old_pro7 = """  WU_COPIES(0);
  WU_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WU_SLOAD(1);
"""
new_pro7 = """  WU_COPIES(0);
  WU_SLOAD4(0, scur);
  WU_SLOAD4(1, snxt);
"""
assert old_pro7 in b7
b7 = b7.replace(old_pro7, new_pro7)

# 3. cbar decls + cvta + init (count 1024)
b7 = rep(b7,
    "  __shared__ __align__(8) unsigned long long mbar[2];",
    "  __shared__ __align__(8) unsigned long long mbar[2];\n"
    "  __shared__ __align__(8) unsigned long long cbar[2];")
b7 = rep(b7,
    "  unsigned long long sc_s, sxh_s, sxl_s, m_s;",
    "  unsigned long long sc_s, sxh_s, sxl_s, m_s, cb_s;")
b7 = rep(b7,
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));',
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(m_s) : "l"((unsigned long long) &mbar[0]));\n'
    '  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(cb_s) : "l"((unsigned long long) &cbar[0]));')
b7 = rep(b7,
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));',
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));\n'
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s));\n'
    '    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1024;" :: "l"(cb_s + 8));')
# CWAIT macro (tid 0 only) after WU_WAIT
w = b7.find("#define WU_WAIT(buf, ph)")
wend = b7.find("\n\n", w)
cwait = """
  // tid-0-only consumer gate: chunk (c+1)'s copy overwrites the buffer last
  // consumed at chunk (c-1); issue it only after every thread arrived that use
  #define WU_CWAIT(buf, ph) asm volatile( \\
    "{\\n\\t.reg .pred P;\\n" \\
    "WCW:\\n\\t" \\
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\\n\\t" \\
    "@!P bra WCW;\\n\\t" \\
    "}\\n" :: "l"(cb_s + ((buf) << 3)), "r"(ph))
"""
b7 = b7[:wend] + cwait + b7[wend:]

# 4. loop head: no syncthreads; tid-0 consumer gate before the copies
old_head = """    WU_WAIT(buf, (c >> 1) & 1);
    WU_EXPECT(c + 1);
    __syncthreads();
    WU_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WU_SLOAD(c + 2);
"""
new_head = """    WU_WAIT(buf, (c >> 1) & 1);
    if (tid == 0 && c >= 1) {
      WU_CWAIT(((c + 1) & 1), (((c - 1) >> 1) & 1));
    }
    WU_EXPECT(c + 1);
    WU_COPIES(c + 1);
"""
assert old_head in b7
b7 = b7.replace(old_head, new_head)

# 5. compute: scale from the register pair for this chunk
b7 = rep(b7,
    "        const u16 sc = slut[sscale8[buf][r * WT_SCAROW + kt]];",
    "        const u16 sc = slut[scur[j]];")

# 6. end of iteration: arrive, register rotate, prefetch
old_tail = """      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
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
                 :: "l"(cb_s + (buf << 3)) : "memory");
    _Pragma("unroll")
    for (int jj = 0; jj < 4; ++jj) scur[jj] = snxt[jj];
    WU_SLOAD4(c + 2, snxt);
  }
"""
assert old_tail in b7
b7 = b7.replace(old_tail, new_tail)

open("/tmp/w_barrier7.cu", "w").write(src + "\n\n" + b6f + "\n\n" + b7 + "\n")
print("wrote /tmp/w_barrier7.cu with b6f (diagnostic) and b7 (register scales, tid-0 gate)")
