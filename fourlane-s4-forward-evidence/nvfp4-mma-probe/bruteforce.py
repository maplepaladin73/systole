#!/usr/bin/env python3
# Brute-force the block-scaled nvfp4 mma against ptxas across instruction
# spellings and operand lists; print the first real error for each.
import subprocess

HEAD = """.version 8.8
.target sm_120a
.visible .entry probe()
{
    .reg .b32 %r<24>;
    .reg .f32 %f<16>;
"""
TAIL = """
    ret;
}
"""

def regs(prefix, n, base):
    return "{" + ",".join("%%%s%d" % (prefix, base + i) for i in range(n)) + "}"

def build(insn, d, a, b, c, sa, sb, order):
    movs = []
    for i in range(1, 24):
        movs.append("    mov.b32 %%r%d, 0;" % i)
    for i in range(1, 16):
        movs.append("    mov.f32 %%f%d, 0.0;" % i)
    ops = {"d": regs("f", d, 0), "a": regs("r", a, 0), "b": regs("r", b, 4),
           "c": regs("f", c, 4), "sa": regs("r", sa, 6), "sb": regs("r", sb, 10)}
    body = insn + " " + ", ".join(ops[k] for k in order) + ";"
    return HEAD + "\n".join(movs) + "\n" + body + TAIL

insns = []
for kind in ["mxf4nvf4", "mxf4nv4"]:
    for order_i in ["shape_first", "kind_first"]:
        for types in ["f32.e2m1.e2m1.f32.ue4m3", "f32.e2m1.e2m1.ue4m3.f32"]:
            if order_i == "shape_first":
                s = ("mma.sync.aligned.m16n8k64.row.col.kind::%s.block_scale"
                     ".scale_vec::4X.%s" % (kind, types))
            else:
                s = ("mma.sync.aligned.kind::%s.block_scale.scale_vec::4X"
                     ".m16n8k64.row.col.%s" % (kind, types))
            insns.append(s)

ok = []
for insn in insns:
    for order in [["d", "a", "b", "c", "sa", "sb"], ["d", "a", "b", "sa", "sb", "c"]]:
        for nsa in [4, 2, 1]:
            ptx = build(insn, 4, 4, 2, 4, nsa, nsa, order)
            open("/tmp/cand.ptx", "w").write(ptx)
            r = subprocess.run(["/usr/local/cuda/bin/ptxas", "/tmp/cand.ptx",
                                 "-arch=sm_120a", "-o", "/tmp/cand.cubin"],
                                capture_output=True, text=True)
            if r.returncode == 0:
                print("ACCEPTED:", insn, "order=" + "-".join(order), "scales=%d" % nsa)
                ok.append((insn, order, nsa))
            else:
                first = next((l for l in r.stderr.splitlines() if "error" in l), "?")
                print("fail: %s | order=%s sa=%d | %s" %
                      (insn.split("kind::")[1][:9], "-".join(order[:1] + order[3:]), nsa, first[:110]))
print()
print("ACCEPTED COUNT:", len(ok))
for a in ok:
    print(" ", a)
