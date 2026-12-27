#!/usr/bin/env python3
# Variant A of kv_attn_partial_m: hoist the loop-invariant Q A-fragments into
# registers before the tile loop (the per-tile shared reloads exist only because
# __syncthreads + char* aliasing stops the compiler hoisting them).
src = open("/tmp/f_mma17.cu").read()
a = src.find("extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_m(")
assert a > 0
v = src[a:]
end = v.find("\nextern")  # f_mma17.cu has only this kernel; take the rest
v = src[a:] if end < 0 else v[:end]
v = v.replace("kv_attn_partial_m(", "kv_attn_partial_mA(", 1)

old_anchor = """  const unsigned * qrowh = (const unsigned *) (sq16h + (size_t) (pb * 16) * 128);
  const unsigned * qrowl = (const unsigned *) (sq16l + (size_t) (pb * 16) * 128);
"""
new_anchor = """  const unsigned * qrowh = (const unsigned *) (sq16h + (size_t) (pb * 16) * 128);
  const unsigned * qrowl = (const unsigned *) (sq16l + (size_t) (pb * 16) * 128);

  // The Q A-fragments are loop-invariant: this thread reads the same eight
  // words a k-chunk from sq16h/sq16l on every tile. The __syncthreads of the
  // tile loop and the char* view of the shared block stop the compiler
  // hoisting them, so hoist by hand -- 64 u32 registers replace 128 shared
  // loads a thread a tile.
  unsigned qah[8][4], qal[8][4];
  #pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    qah[kc][0] = qrowh[g4 * 64 + kc * 8 + t4];
    qah[kc][1] = qrowh[(g4 + 8) * 64 + kc * 8 + t4];
    qah[kc][2] = qrowh[g4 * 64 + kc * 8 + 4 + t4];
    qah[kc][3] = qrowh[(g4 + 8) * 64 + kc * 8 + 4 + t4];
    qal[kc][0] = qrowl[g4 * 64 + kc * 8 + t4];
    qal[kc][1] = qrowl[(g4 + 8) * 64 + kc * 8 + t4];
    qal[kc][2] = qrowl[g4 * 64 + kc * 8 + 4 + t4];
    qal[kc][3] = qrowl[(g4 + 8) * 64 + kc * 8 + 4 + t4];
  }
"""
assert old_anchor in v, "qrow anchor not found"
v = v.replace(old_anchor, new_anchor)

old_frag = """        const unsigned ah0 = qrowh[g4 * 64 + kc * 8 + t4];
        const unsigned ah1 = qrowh[(g4 + 8) * 64 + kc * 8 + t4];
        const unsigned ah2 = qrowh[g4 * 64 + kc * 8 + 4 + t4];
        const unsigned ah3 = qrowh[(g4 + 8) * 64 + kc * 8 + 4 + t4];
        const unsigned al0 = qrowl[g4 * 64 + kc * 8 + t4];
        const unsigned al1 = qrowl[(g4 + 8) * 64 + kc * 8 + t4];
        const unsigned al2 = qrowl[g4 * 64 + kc * 8 + 4 + t4];
        const unsigned al3 = qrowl[(g4 + 8) * 64 + kc * 8 + 4 + t4];"""
new_frag = """        const unsigned ah0 = qah[kc][0];
        const unsigned ah1 = qah[kc][1];
        const unsigned ah2 = qah[kc][2];
        const unsigned ah3 = qah[kc][3];
        const unsigned al0 = qal[kc][0];
        const unsigned al1 = qal[kc][1];
        const unsigned al2 = qal[kc][2];
        const unsigned al3 = qal[kc][3];"""
assert old_frag in v, "fragment loads not found"
v = v.replace(old_frag, new_frag)

open("/tmp/f_mma18a.cu", "w").write(v + "\n")
print("wrote /tmp/f_mma18a.cu with kv_attn_partial_mA")
