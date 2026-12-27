#!/usr/bin/env python3
# mz1: stage + trivial consume, loop-end sync removed (racy barrier-structure floor).
# All anchors are computed on the RENAMED text so name-length shifts cannot skew cuts.
src = open("/tmp/f_mma17.cu").read()
a = src.find("extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_m(")
assert a > 0
base = src[a:]
end = base.find("\nextern")
base = base if end < 0 else base[:end]

mz1 = base.replace("kv_attn_partial_m(", "kv_attn_partial_mz1(", 1)

qk = mz1.find("      // ---- QK^T")
sync_loop = "    __syncthreads();\n  }\n"
tail = mz1.find(sync_loop, qk)
assert qk > 0 and tail > qk, (qk, tail)

body = "      dreg[0] += (float) ktile[tid & 4095] + (float) ksf[tid & 15];\n    }\n"
mz1 = mz1[:qk] + body + "  }\n" + mz1[tail + len(sync_loop):]

open("/tmp/f_mma18probe2.cu", "w").write(mz1 + "\n")
print("wrote /tmp/f_mma18probe2.cu with mz1 (renamed-text anchors)")
