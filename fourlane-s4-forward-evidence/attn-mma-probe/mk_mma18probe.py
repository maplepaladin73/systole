#!/usr/bin/env python3
# Floor probes on the f_mma17 structure:
#   zA: staging + both barriers only (compute stripped to one shared load)
#   c1: QK + scores + rescale only (P regroup and PV stripped)
src = open("/tmp/f_mma17.cu").read()
a = src.find("extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_m(")
assert a > 0
base = src[a:]
end = base.find("\nextern")
base = base if end < 0 else base[:end]

# anchor: the compute body runs from the QK comment to just before the loop's
# closing syncthreads
qk = base.find("      // ---- QK^T")
tail = base.find("    __syncthreads();\n  }\n", qk)
assert qk > 0 and tail > qk, (qk, tail)

zA = base.replace("kv_attn_partial_m(", "kv_attn_partial_mz(", 1)
zA = zA[:qk] + "      dreg[0] += (float) ktile[tid & 4095] + (float) ksf[tid & 15];\n    }\n" + zA[tail:]

c1 = base.replace("kv_attn_partial_m(", "kv_attn_partial_mc(", 1)
pmark = c1.find("      // ---- P: exp, denominator, value scale folded in, fp16 A-frags by regrouping ----")
assert pmark > qk
c1 = c1[:pmark] + "    }\n" + c1[tail:]

open("/tmp/f_mma18probe.cu", "w").write(zA + "\n\n" + c1 + "\n")
print("wrote /tmp/f_mma18probe.cu with zA (stage+barrier floor) and c1 (QK+softmax only)")
