#!/usr/bin/env python3
# Brute-force the mixed fp8 x fp4 block-scaled mma (kind::mxf8f6f4) operand
# form against ptxas for sm_120a, now that the nvfp4 form is known:
# the scale operands are a data register plus an index pair each.
import subprocess

HEAD = """.version 8.8
.target sm_120a
.visible .entry probe()
{
    .reg .b32 %r<40>;
    .reg .f32 %f<16>;
"""
TAIL = """
    ret;
}
"""

def regs(prefix, n, base):
    return "{" + ",".join("%%%s%d" % (prefix, base + i) for i in range(n)) + "}"

def build(insn, na, nb, nc, order):
    movs = []
    for i in range(1, 40):
        movs.append("    mov.b32 %%r%d, 0;" % i)
    for i in range(1, 16):
        movs.append("    mov.f32 %%f%d, 0.0;" % i)
    ops = {"d": regs("f", 4, 0), "a": regs("r", na, 0), "b": regs("r", nb, 20),
           "c": regs("f", nc, 4)}
    body = insn + " " + ", ".join(ops[k] for k in order) + ";"
    return HEAD + "\n".join(movs) + "\n" + body + TAIL

insns = []
for sv in ["2X", "4X"]:
    for types in ["f32.e4m3.e2m1.f32.ue4m3", "f32.e4m3.e2m1.f32.ue8m0",
                  "f32.e4m3.e2m1.ue4m3.f32"]:
        insns.append(("mma.sync.aligned.m16n8k64.row.col.kind::mxf8f6f4.block_scale"
                      ".scale_vec::%s.%s" % (sv, types)))

ok = []
for insn in insns:
    for na in [4, 8]:
        for order, extra in [(["d", "a", "b", "c"], "regidx"),
                             (["d", "a", "b", "c"], "pairidx"),
                             (["d", "a", "b"], "regidx")]:
            # regidx: scales appended as two plain regs; pairidx: reg + {0,0} pairs
            movs_note = ""
            if extra == "pairidx":
                tail_ops = "%r30, {0, 0}, %r31, {0, 0}"
            else:
                tail_ops = "%r30, %r31"
            ptx = build(insn, na, 2, 4, order)
            # append scale operands before the final ';' line
            if order == ["d", "a", "b"]:
                # c omitted: d doubles as c (accumulate) -- rebuild with c=d
                pass
            ptx = ptx.replace(";\n    ret;", ", " + tail_ops + ";\n    ret;")
            open("/tmp/cand.ptx", "w").write(ptx)
            r = subprocess.run(["/usr/local/cuda/bin/ptxas", "/tmp/cand.ptx",
                                 "-arch=sm_120a", "-o", "/tmp/cand.cubin"],
                                capture_output=True, text=True)
            tag = "%s na=%d %s %s" % (insn.split("scale_vec::")[1][:2], na,
                                      extra, "-".join(order))
            if r.returncode == 0:
                print("ACCEPTED:", tag)
                ok.append(tag)
            else:
                first = next((l for l in r.stderr.splitlines() if "error" in l), "?")
                print("fail:", tag, "|", first[:100])
print("ACCEPTED:", ok)
