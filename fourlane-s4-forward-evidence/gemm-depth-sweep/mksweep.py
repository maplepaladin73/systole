import os
SHIM = os.path.expanduser("~'/.openclaw/workspace/research/blood-inference-engine/prototype/vendor/cuda/shim.c")'
WGEMM = os.path.expanduser("~'/.openclaw/workspace/research/blood-inference-engine/fourlane-s4-forward-evidence/gemm-tma/w_gemm.cu")'
OUT = "/tmp/w_sweep.cu"

shim = open(SHIM, encoding="utf-8").read()

def extract_block(name):
    start = shim.index("static const char * %s =" % name)
    parts = []
    for ln in shim[start:].split("\n"):
        s = ln.strip()
        if s.endswith(";"):
            break
        if not s.startswith('"'):
            continue
        i = s.index('"')
        j = s.rindex('"')
        parts.append(s[i + 1:j])
    text = "".join(parts)
    return text.encode("utf-8").decode("unicode_escape")

base = extract_block("BI_KERNEL_SRC") + "\n" + extract_block("BI_WGEMM_SRC") + "\n" + extract_block("BI_TMA_SRC")

fstart = base.index('extern "C" __global__ __launch_bounds__(1024) void gemm_nvfp4_tma(')
func = base[fstart:]
assert func.rstrip().endswith("}")

PROLOGUE_OLD = """  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + 8));
    WT_EXPECT(0);
  }
  __syncthreads();
  WT_COPIES(0);
  WT_SLOAD(0);
  sscale8[0][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  WT_SLOAD(1);
"""

LOOP_OLD = """  for (int c = 0; c < nchunk; ++c) {
    const int buf = c & 1;
    WT_WAIT(buf, (c >> 1) & 1);
    WT_EXPECT(c + 1);
    __syncthreads();
    WT_COPIES(c + 1);
    sscale8[buf ^ 1][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WT_SLOAD(c + 2);
"""

def variant(n):
    # Design B: the original's exact per-iteration shape (wait -> expect ->
    # sync -> copies -> scale store -> preload -> compute) with N buffers.
    # Chunk k lives in buffer k % N; iteration c issues chunk c+N-1 into the
    # buffer chunk c-1 just freed, after the sync that proves every thread
    # finished computing chunk c-1. For N=2 this is the original verbatim.
    t = func
    assert t.count(PROLOGUE_OLD) == 1, "prologue"
    assert t.count(LOOP_OLD) == 1, "loop"
    prologue_new = """  if (tid == 0) {
    for (int i = 0; i < @N@; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(m_s + ((unsigned long long) i << 3)));
    for (int k = 0; k < @M@; ++k)
      WT_EXPECT(k);
  }
  __syncthreads();
  for (int k = 0; k < @M@; ++k)
    WT_COPIES(k);
  for (int k = 0; k < @M@; ++k) {
    WT_SLOAD(k);
    sscale8[k % @N@][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
  }
  WT_SLOAD(@M@);
""".replace("@N@", str(n)).replace("@M@", str(n - 1))
    loop_new = """  for (int c = 0; c < nchunk; ++c) {
    const int buf = c % @N@;
    WT_WAIT(buf, (c / @N@) & 1);
    WT_EXPECT(c + @M@);
    __syncthreads();
    WT_COPIES(c + @M@);
    sscale8[(c + @M@) % @N@][s_sr * WT_SCAROW + s_sg] = (u8) sreg;
    WT_SLOAD(c + @N@);
""".replace("@N@", str(n)).replace("@M@", str(n - 1))
    t = t.replace(PROLOGUE_OLD, prologue_new)
    t = t.replace(LOOP_OLD, loop_new)
    t = t.replace("void gemm_nvfp4_tma(", "void gemm_tma_n%d(" % n, 1)
    t = t.replace("[2][WG_RPB * 128]", "[%d][WG_RPB * 128]" % n)
    t = t.replace("[2][WG_RPB * WT_SCAROW]", "[%d][WG_RPB * WT_SCAROW]" % n)
    t = t.replace("sxh[2][WG_POS * WT_XROW]", "sxh[%d][WG_POS * WT_XROW]" % n)
    t = t.replace("sxl[2][WG_POS * WT_XROW]", "sxl[%d][WG_POS * WT_XROW]" % n)
    t = t.replace("mbar[2];", "mbar[%d];" % n)
    t = t.replace("(m_s + ((cc & 1) << 3))", "(m_s + ((cc %% %d) << 3))" % n)
    t = t.replace("const int bf = cc & 1;", "const int bf = cc %% %d;" % n)
    # The staging offsets are 0-or-8192 ternaries in the two-buffer kernel;
    # with N buffers they must be real multiples of the buffer stride.
    t = t.replace("sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)",
                  "sc_s + (unsigned long long) bf * (WG_RPB * 128)")
    t = t.replace("sxh_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL)",
                  "sxh_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2)")
    t = t.replace("sxl_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL)",
                  "sxl_s + (unsigned long long) bf * (WG_POS * WT_XROW * 2)")
    t = t.replace("WT_SLOAD", "WS%d_SLOAD" % n).replace("WT_EXPECT", "WS%d_EXPECT" % n)
    t = t.replace("WT_COPIES", "WS%d_COPIES" % n).replace("WT_WAIT", "WS%d_WAIT" % n)
    return t

def prmt_variant():
    """Two-stage kernel with the lut16 shared-table dequant replaced by
    in-register PRMT byte-permute dequant. Bit-identical by construction:
    the f16 high byte of every e2m1 magnitude is one of eight constants,
    the sign bit folds in with a shift, and no summation order changes."""
    t = func
    t = t.replace("void gemm_nvfp4_tma(", "void gemm_tma_q(", 1)
    lut_old = """        const u32 c0 = lut16[scode[buf][sw + inu0]];
        const u32 c1 = lut16[scode[buf][sw + inu1]];"""
    assert t.count(lut_old) == 1, "lut16 lookups"
    lut_new = """        const u8 q0 = scode[buf][sw + inu0];
        const u8 q1 = scode[buf][sw + inu1];
        u32 t0, t1, t2, t3;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t0) : "r"(mag_a), "r"(mag_b), "r"((u32)(q0 & 7)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t1) : "r"(mag_a), "r"(mag_b), "r"((u32)((q0 >> 4) & 7)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t2) : "r"(mag_a), "r"(mag_b), "r"((u32)(q1 & 7)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t3) : "r"(mag_a), "r"(mag_b), "r"((u32)((q1 >> 4) & 7)));
        const u32 c0 = (((u32)(q0 & 8)) << 12) | ((t0 & 0xFFu) << 8)
                     | (((u32)(q0 & 0x80u)) << 24) | ((t1 & 0xFFu) << 24);
        const u32 c1 = (((u32)(q1 & 8)) << 12) | ((t2 & 0xFFu) << 8)
                     | (((u32)(q1 & 0x80u)) << 24) | ((t3 & 0xFFu) << 24);"""
    t = t.replace(lut_old, lut_new)
    # the magnitude table lives in registers; declare it next to the tables
    decl_old = """  const int s_sr = tid >> 4;
  const int s_sg = tid & 15;"""
    assert t.count(decl_old) == 1, "decl anchor"
    decl_new = """  // f16 high bytes of the e2m1 magnitudes {0,.5,1,1.5,2,3,4,6}: the PRMT pool
  const u32 mag_a = 0x3E3C3800u;
  const u32 mag_b = 0x46444240u;
  const int s_sr = tid >> 4;
  const int s_sg = tid & 15;"""
    t = t.replace(decl_old, decl_new)
    # the lut16 table build is no longer needed; keep the shared array (other
    # code indexes past it) but skip the fill to save the startup work
    build_old = """  if (tid < 256) {
    const int b = tid;
    const float lo = ((b & 8) ? -1.0f : 1.0f) * e2m1_magnitude(b & 7);
    const float hi = ((b & 128) ? -1.0f : 1.0f) * e2m1_magnitude((b >> 4) & 7);
    lut16[b] = ((u32) w_f16(lo)) | (((u32) w_f16(hi)) << 16);
    slut[b] = w_f16(ue4m3((u8) b));
  }"""
    assert t.count(build_old) == 1, "table build"
    build_new = """  if (tid < 256) {
    slut[tid] = w_f16(ue4m3((u8) tid));
  }"""
    t = t.replace(build_old, build_new)
    t = t.replace("WT_SLOAD", "WQ_SLOAD").replace("WT_EXPECT", "WQ_EXPECT")
    t = t.replace("WT_COPIES", "WQ_COPIES").replace("WT_WAIT", "WQ_WAIT")
    return t

def x_variant():
    """Two-stage kernel that drops the sixteen 512 B x bulk copies a chunk:
    the compute reads the pre-split activations straight from global (L2-
    resident, 1.4 MB shared by every block), and the mbarrier carries only
    the codes tile. One TMA op per chunk instead of seventeen."""
    t = func
    t = t.replace("void gemm_nvfp4_tma(", "void gemm_tma_x(", 1)
    # shrink the copies macro to the tensor tile alone
    cstart = t.index("  #define WT_COPIES(c) do {")
    cend = t.index("  #define WT_WAIT(")
    new_macro = """  #define WT_COPIES(c) do { \\
    const int cc = (c); \\
    if (cc < nchunk && tid == 0) { \\
      const int bf = cc & 1; \\
      const unsigned long long md = m_s + (bf << 3); \\
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \\
                   " [%0], [%1, {%3, %2}], [%4];" \\
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \\
                      "l"((unsigned long long) tm_codes), "r"(first), \\
                      "r"(cc << 7), "l"(md) : "memory"); \\
    } \\
  } while (0)

"""
    t = t[:cstart] + new_macro + t[cend:]
    # the barrier now carries only the codes tile
    assert t.count('"r"(16384)') == 1, "expect tx"
    t = t.replace('"r"(16384)', '"r"(8192)')
    # x fragments come from global, chunk-major, no staging
    xold = """    const u32 * xhp = (const u32 *) (sxh[buf] + g4 * WT_XROW);
    const u32 * xlp = (const u32 *) (sxl[buf] + g4 * WT_XROW);"""
    assert t.count(xold) == 1, "x pointers"
    xnew = """    const u32 * xhp = (const u32 *) (xh + (((long long) c << 3) + g4) * 256);
    const u32 * xlp = (const u32 *) (xl + (((long long) c << 3) + g4) * 256);"""
    t = t.replace(xold, xnew)
    t = t.replace("WT_SLOAD", "WX_SLOAD").replace("WT_EXPECT", "WX_EXPECT")
    t = t.replace("WT_COPIES", "WX_COPIES").replace("WT_WAIT", "WX_WAIT")
    return t

def z_variant():
    """Floor probe: the entire original pipeline (staging ring, barriers,
    syncs, scale loads) with the dequant/mma compute reduced to two
    dependent shared loads a chunk. Its rate is the pipeline floor; the
    gap to the real kernel is the compute section's cost."""
    t = func
    t = t.replace("void gemm_nvfp4_tma(", "void gemm_tma_z(", 1)
    gstart = t.index("    const int gbase = c << 4;")
    gend = t.index("  }\n\n  red[kh][nt][g4][t4 * 2] = d0;")
    consume = """    d0 += (float) scode[buf][((nt << 3) + g4) * 128 + kh]
         + (float) sxh[buf][g4 * WT_XROW + kh];
"""
    t = t[:gstart] + consume + t[gend:]
    t = t.replace("WT_SLOAD", "WZ_SLOAD").replace("WT_EXPECT", "WZ_EXPECT")
    t = t.replace("WT_COPIES", "WZ_COPIES").replace("WT_WAIT", "WZ_WAIT")
    return t

def w_variant():
    """Three TMA ops a chunk instead of seventeen: the pre-split x rows are
    padded to the bank-spread stride (264 u16) by a matching splitter, so a
    chunk's whole x tile is one contiguous 4224 B bulk copy per half."""
    t = func
    t = t.replace("void gemm_nvfp4_tma(", "void gemm_tma_w(", 1)
    cstart = t.index("  #define WT_COPIES(c) do {")
    cend = t.index("  #define WT_WAIT(")
    new_macro = """  // one codes tile + one padded x tile a half: three bulk ops a chunk
  #define WT_COPIES(c) do { \\
    const int cc = (c); \\
    if (cc < nchunk && tid == 0) { \\
      const int bf = cc & 1; \\
      const unsigned long long md = m_s + (bf << 3); \\
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes" \\
                   " [%0], [%1, {%3, %2}], [%4];" \\
                   :: "l"(sc_s + (bf ? (unsigned long long)(WG_RPB * 128) : 0ULL)), \\
                      "l"((unsigned long long) tm_codes), "r"(first), \\
                      "r"(cc << 7), "l"(md) : "memory"); \\
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \\
                   :: "l"(sxh_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL)), \\
                      "l"((unsigned long long)(xh + (long long) cc * (8 * WT_XROW))), \\
                      "r"(WG_POS * WT_XROW * 2), "l"(md) : "memory"); \\
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \\
                   :: "l"(sxl_s + (bf ? (unsigned long long)(WG_POS * WT_XROW * 2) : 0ULL)), \\
                      "l"((unsigned long long)(xl + (long long) cc * (8 * WT_XROW))), \\
                      "r"(WG_POS * WT_XROW * 2), "l"(md) : "memory"); \\
    } \\
  } while (0)

"""
    t = t[:cstart] + new_macro + t[cend:]
    assert t.count('"r"(16384)') == 1, "expect tx"
    t = t.replace('"r"(16384)', '"r"(8192 + 2 * (WG_POS * WT_XROW * 2))')
    t = t.replace("WT_SLOAD", "WW_SLOAD").replace("WT_EXPECT", "WW_EXPECT")
    t = t.replace("WT_COPIES", "WW_COPIES").replace("WT_WAIT", "WW_WAIT")
    return t

def x_split8_padded():
    """x_split8 with padded rows (stride WT_XROW = 264 u16) so each chunk's
    tile is one contiguous span for a single bulk copy."""
    xs = base[base.index('extern "C" __global__ void x_split8('):]
    xs = xs[:xs.index("\n}\n") + 3]
    xs = xs.replace("void x_split8(", "void x_split8p(", 1)
    old = "    const long long i = (((long long) c << 3) + p) << 8 | threadIdx.x;\\n"
    # the extracted text has real newlines, not the literal \\n
    old_real = "    const long long i = (((long long) c << 3) + p) << 8 | threadIdx.x;\n"
    assert xs.count(old_real) == 1, "split index line"
    xs = xs.replace(old_real, "    const long long i = (((long long) c << 3) + p) * 264 + threadIdx.x;\n")
    return xs

def m_variant():
    """MMA-issue probe: the full original pipeline with every shared load in
    the compute section replaced by register constants. The rate isolates
    the mma + ALU issue cost from all LDS traffic."""
    t = func
    t = t.replace("void gemm_nvfp4_tma(", "void gemm_tma_m(", 1)
    t = t.replace("const u32 c0 = lut16[scode[buf][sw + inu0]];",
                  "const u32 c0 = 0x3C3C3C3Cu;")
    t = t.replace("const u32 c1 = lut16[scode[buf][sw + inu1]];",
                  "const u32 c1 = 0x3C3C3C3Cu;")
    t = t.replace("const u16 sc = slut[sscale8[buf][r * WT_SCAROW + kt]];",
                  "const u16 sc = (u16) (0x3800 + kt);")
    t = t.replace("""    const u32 * xhp = (const u32 *) (sxh[buf] + g4 * WT_XROW);
    const u32 * xlp = (const u32 *) (sxl[buf] + g4 * WT_XROW);""",
                  """    const u32 xh0 = 0x3C003C00u;
    const u32 xh2 = 0x3C003C00u;""")
    t = t.replace("""      const u32 a0h = xhp[w2];
      const u32 a2h = xhp[w2 + 4];
      const u32 a0l = xlp[w2];
      const u32 a2l = xlp[w2 + 4];""",
                  """      const u32 a0h = xh0;
      const u32 a2h = xh2;
      const u32 a0l = 0u;
      const u32 a2l = 0u;""")
    t = t.replace("WT_SLOAD", "WM_SLOAD").replace("WT_EXPECT", "WM_EXPECT")
    t = t.replace("WT_COPIES", "WM_COPIES").replace("WT_WAIT", "WM_WAIT")
    return t

src = base + "\n// ---- N-stage sweep variants (design B: original shape, N buffers) ----\n"
src += "\n" + x_split8_padded() + "\n"
src += "\n" + prmt_variant() + "\n"
src += "\n" + x_variant() + "\n"
src += "\n" + z_variant() + "\n"
src += "\n" + w_variant() + "\n"
src += "\n" + m_variant() + "\n"
for n in (2, 3, 4, 5):
    src += "\n" + variant(n) + "\n"

wg = open(WGEMM, encoding="utf-8").read()
rstart = wg.index('extern "C" __global__ void gemm_ref(')
nxt = wg.find('extern "C"', rstart + 10)
rend = nxt if nxt != -1 else len(wg)
ref = wg[rstart:rend].rstrip()
if not ref.rstrip().endswith("}"):
    raise SystemExit("gemm_ref extraction failed")
src += "\n// ---- scalar reference ----\n" + ref + "\n"

open(OUT, "w", encoding="utf-8").write(src)
print("wrote", OUT, len(src), "bytes")
