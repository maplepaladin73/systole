#!/usr/bin/env python3
"""CPU-only price of the warp-per-slice prefill attention (8.75), and the ptxas resource check.

`kv_attn_partial_m8` is the 8.49 m4 decode shape carried to the prefill batch (8.74's proposal):
one (batch position, kv head, group) block of 256 threads, its eight warps each walk
every-eighth 16-position tile of the group's union span with their own online-softmax state and
their own shared slice, Q residency 8 KB (16 head rows), 41,984 B static shared -> two blocks
fit a multiprocessor where the m batch kernel holds one (its Q tile is 64 KB).

The honest price is NOT the 8.74 probe's "134 MB read once" number: the block is one position
(16 head rows), so the eight position blocks of a group each walk the group's span -- the call
reads 8 x 134.2 MB.  Whether that is a win turns on the L2: the group's span is 1543 positions
x 512 B = 790 KB, so the seven re-reads of one group fit the 92 MB L2 (one group's bytes are
0.9% of it) if the eight position blocks of a group run close together -- the m8 grid x = 16
(8 positions x 2 kv heads) means adjacent blocks are the same group, so the L2 is asked to
serve 7 of 8 reads.

  price = 1 DRAM pass (134.2 MB) + 7 L2 passes (940 MB) at the 4.2 TB/s measured 512 B bulk
          rate, DRAM at the m4 measured 1005 GB/s (or the 1690 ceiling)
  * m4 rate: 134.2/1005e3 + 940/4200e3 s = 357 us a call
  * ceiling: 303 us a call

If the L2 misses the re-reads, 8 x 134.2 MB at the m4 rate is 1068 us a call -- a regression
against m's 826.8 us.  That is the gate's first job: the rate test at 262136, groups 85/170/256,
must show m8 < m.

No GPU is touched: nvrtcCompileProgram / ptxas are compiler calls; port 8011 was serving at the
time (~25.7 GB used).
"""
import ctypes
import re
import sys

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
SHIM = ROOT / "prototype" / "vendor" / "cuda" / "shim.c"
PARTS = ["BI_KERNEL_SRC", "BI_LORA_L4_SRC", "BI_KV_L4_SRC", "BI_KV_F_SRC",
         "BI_KV_M_SRC", "BI_KV_M4_SRC", "BI_KV_M8_SRC", "BI_LOOP_SRC",
         "BI_WGEMM_SRC", "BI_TMA_SRC"]


def c_string_value(text, start):
    out = []
    i = start
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n":
            i += 1
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if i >= n or text[i] != '"':
            break
        i += 1
        while i < n and text[i] != '"':
            if text[i] == "\\" and i + 1 < n:
                esc = text[i + 1]
                out.append({"n": "\n", "t": "\t", "\\": "\\", '"': '"'}.get(esc, esc))
                i += 2
            else:
                out.append(text[i])
                i += 1
        i += 1
    return "".join(out)


def main():
    text = SHIM.read_text()
    pieces = []
    for name in PARTS:
        m = re.search(r"static const char \* " + name + r" =\s*", text)
        if not m:
            print("missing", name)
            return 1
        pieces.append(c_string_value(text, m.end()))
    src = "".join(pieces)
    print("translation unit: %d bytes" % len(src))
    for nm in ["kv_attn_partial_m8", "kv_attn_partial_m4", "kv_attn_combine"]:
        print("  %-22s %s" % (nm, "present" if re.search(r"\b" + nm + r"\s*\(", src) else "MISSING"))

    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"shim.cu", 0, None, None)
    print("nvrtcCreateProgram rc=%d" % rc)
    if rc != 0:
        return 1
    opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=sm_120", b"--std=c++17")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    print("nvrtcCompileProgram rc=%d" % rc)
    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    if log_size.value > 1:
        buf = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        print("log:\n" + buf.value.decode(errors="replace")[:4000])
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    if rc != 0:
        return 1

    # ---- the arithmetic ----
    SPAN = 262136
    COLS = 512
    MB = SPAN * COLS / 1e6          # 134.2 MB a call
    CALLS = 17
    M_US = 826.8                    # served 170-group m (8.72 record)
    L2_GBS = 4200.0                 # measured 512 B bulk (8.30)
    M4_GBS = 1005.0                 # bench best (8.49)
    CEIL_GBS = 1690.0
    print("\n== the price (8 positions x the group's span = 8 x %.1f MB read) ==" % MB)
    for name, dram in (("m4 rate 1005 GB/s", M4_GBS), ("ceiling 1690 GB/s", CEIL_GBS)):
        t = MB / dram * 1000 + (7 * MB) / L2_GBS * 1000
        save = (M_US - t) * CALLS / 1000
        print("  DRAM %-20s + 7 L2 passes: %.0f us a call; 17 calls %.1f ms; saving %.1f ms (%.1f%% of 45.3)"
              % (name, t, t * CALLS / 1000, save, 100 * save / 45.3))
    t = 8 * MB / M4_GBS * 1000
    print("  if the L2 misses all seven re-reads: %.0f us a call, 17 calls %.1f ms (a regression)" % (t, t * CALLS / 1000))
    print("\n== what the gate measures (zz_s7r_warpattn.blood) ==")
    print("  parity: m8 vs kv_attn_batch_m at 262136, 8 positions, bound 0.05")
    print("  rate:   m8 vs m at 262136, groups 85/170/256 (the L2 question)")
    print("  engine: the batched chunk at 262144 against 45.3 ms (head_all)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
