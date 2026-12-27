SHIM = "/home/robert/.openclaw/workspace/research/blood-inference-engine/prototype/vendor/cuda/shim.c"
WGEMM = "/home/robert/.openclaw/workspace/research/blood-inference-engine/fourlane-s4-forward-evidence/gemm-tma/w_gemm.cu"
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

src = base + "\n// ---- N-stage sweep variants (design B: original shape, N buffers) ----\n"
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
