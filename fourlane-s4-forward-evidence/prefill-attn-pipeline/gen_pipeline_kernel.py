#!/usr/bin/env python3
"""Generate the multi-stage cp.async prefill attention twins (8.76).

8.75's m8 negative (a warp-per-slice block read the KV 8x, not L2-served) left the
one-read geometry -- kv_attn_partial_m -- as the place to attack the slice.  8.48's
diagnosis is that the wall is latency at 8 warps/SM: the block stages ONE 16-position
tile per step with plain loads, then two __syncthreads() around the mma/softmax, so
nothing is in flight while it computes (4,096 B a block; 340 blocks = 1.39 MB, 0.78 us
at 1.79 TB/s, against a measured 4.26 us tile time).

This generator emits DEPTH-stage cp.async ring twins of the SAME walk:

  * kv_attn_partial_mp2 / mp4 / mp8 -- the shipped `kv_attn_partial_m` body (extracted
    from shim.c verbatim, so the arithmetic is literally the same source) with the
    staging block replaced by a ring: each stage is 16 positions x 256 B of cells
    (4,096 B) + ksf[16] + vsf[16] (128 B) = 4,224 B; DEPTH stages fit the sm_120
    100 KB shared budget (65,536 Q + DEPTH x 4,224 <= 102,400 for DEPTH <= 8);
  * prologue: issue up to DEPTH tiles with cp.async.cg 16 B for the cells and
    cp.async.ca 4 B for the two scales, one commit_group a tile (empty groups when
    fewer tiles exist, so the group count is always DEPTH);
  * the walk: wait_group(DEPTH-1) (or wait_group 0 once fewer than DEPTH tiles are still
    ahead, so the wait never leans on the empty tail commits) + one __syncthreads() makes
    tile t's stage visible,
    computes on stage t % DEPTH (identical arithmetic, casts and order), then after
    the end-of-tile __syncthreads() issues tile t+DEPTH into the freed stage and
    commits.  Same two barriers a tile; same arithmetic; so every partial is
    bit-identical to depth 1.

The 8.72 snapshot resolution, the 8.72 my_lo/my_live masks, and the wrap logic are
the shipped body's own text (they are inside the extracted staging/compute code).

--apply splices the C string constant into shim.c before BI_KV_M4_SRC; without it the
fragments print for review.  The CUDA source is emitted as a C string literal, one
line per shim.c line, like the rest of shim.c.
"""
import argparse
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")

STAGE = 16 * 256 + 2 * 16 * 4   # 4224
Q_BYTES = 65536
DEPTHS = (2, 4, 8)


def extract_m_body(src):
    """The shipped kv_attn_partial_m definition, decoded from its C string literal."""
    lines = src.split("\n")
    start = None
    end = None
    for i, l in enumerate(lines):
        if 'void kv_attn_partial_m(' in l and 'extern' in l:
            start = i
        if start is not None and i > start + 10 and l.strip() in ('"}"', '"}\\n"'):
            end = i
            break
    if start is None or end is None:
        raise SystemExit("kv_attn_partial_m not found")
    out = []
    for l in lines[start:end + 1]:
        m = re.match(r'\s*"(.*)"\s*,?\s*$', l)
        if not m:
            raise SystemExit("unexpected shim line: " + l)
        s = m.group(1)
        s = s.replace('\\"', '"').replace('\\\\', '\\')
        if s.endswith('\\n'):
            s = s[:-2]
        out.append(s)
    return out


def find_line(body, needle, start=0):
    for i in range(start, len(body)):
        if needle in body[i]:
            return i
    raise SystemExit("anchor not found: " + needle)


def make_ring_body(body):
    """Return the body lines with the staging block replaced by a cp.async ring."""
    b = list(body)
    # 1. kernel signature: rename, take DEPTH as a template parameter
    i_sig = find_line(b, 'void kv_attn_partial_m(')
    assert 'extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_m(' in b[i_sig]
    b[i_sig:i_sig + 1] = [
        'template<int DEPTH>',
        '__device__ __forceinline__ void kv_attn_mp_body(',
    ]
    # drop the signature's opening brace line handling: the body's last line is the
    # closing brace of the kernel; keep it (it closes the function).
    # 2. shared layout: replace the one-tile lines with the stage ring (same offsets: the
    #    ring starts where ktile was, so the Q tile above it is untouched)
    i_kt = find_line(b, 'signed char * ktile = (signed char *) (dynsm + 65536);')
    i_vsf = find_line(b, 'float * vsf = (float *) (dynsm + 69696);')
    assert i_vsf == i_kt + 2
    b[i_kt:i_vsf + 1] = [
        '  // 8.76: the tile ring: DEPTH stages of [16x256 cells | ksf 16 | vsf 16] = 4224 B',
        '  #define BI_MP_STAGE %d' % STAGE,
        '  char * mring = dynsm + 65536;',
        '  signed char * ktile = (signed char *) (mring);',
        '  float * ksf = (float *) (mring + 4096);',
        '  float * vsf = (float *) (mring + 4096 + 64);',
    ]
    # 3. the staging block + loop header -> ring prologue + ring walk
    i_loop = find_line(b, 'for (long long p0 = begin; p0 < end; p0 += 16) {')
    i_after = find_line(b, '__syncthreads();', i_loop)
    # the staging block is i_loop+1 .. i_after-1 (inclusive of the closing '}' and blank)
    # sanity: it must contain the 8.72 snapshot text and the plain uint4 store
    stage_txt = "\n".join(b[i_loop:i_after])
    for anchor in ('snap_cells + k * 512', 'uint4 *) (ktile + ppos * 256 + sub * 16)',
                   'ksf[ppos] = sptr[kvh];'):
        assert anchor in stage_txt, anchor
    new_head = [
        '  // 8.76: DEPTH-stage cp.async ring.  One stage = 16 positions x 256 B of cells',
        '  // (this kv head) + ksf[16] + vsf[16].  The 8.72 snapshot resolution and the clamp',
        '  // are the shipped staging code, issued as cp.async (16 B cells, 4 B scales) so the',
        '  // tile loads of DEPTH tiles are in flight while the block computes.',
        '  const long long ntiles = (end > begin) ? ((end - begin + 15) >> 4) : 0;',
        '#define BI_MP_ISSUE(tile_i_, st_) do { \\',
        '    const long long p0i = begin + ((long long) (tile_i_)) * 16; \\',
        '    const int pposi = tid >> 4; \\',
        '    const int subi = tid & 15; \\',
        '    long long pi = p0i + pposi; \\',
        '    if (pi >= end) pi = begin; \\',
        '    const long long sloti = (windowed != 0) ? (pi % cap) : pi; \\',
        '    const signed char * cptri = cells + sloti * 512; \\',
        '    const float * sptri = scales + sloti * 4; \\',
        '    if (snap_cells != 0 && windowed != 0 && pi < npos - 1) { \\',
        '      const long long ki = (sloti - ((npos - 1) % cap) + cap) % cap; \\',
        '      if (ki < nbatch) { \\',
        '        cptri = snap_cells + ki * 512; \\',
        '        sptri = snap_scales + ki * 4; \\',
        '      } \\',
        '    } \\',
        '    char * ktd = mring + (st_) * BI_MP_STAGE; \\',
        '    float * ksfs = (float *) (ktd + 4096); \\',
        '    float * vsfs = (float *) (ktd + 4096 + 64); \\',
        '    if (subi < 8) { \\',
        '      unsigned dsta = (unsigned) __cvta_generic_to_shared(ktd + pposi * 256 + subi * 16); \\',
        '      const void * srca = (const void *) (cptri + kvh * 128 + subi * 16); \\',
        '      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dsta), "l"(srca) : "memory"); \\',
        '    } else { \\',
        '      unsigned dsta = (unsigned) __cvta_generic_to_shared(ktd + pposi * 256 + 128 + (subi - 8) * 16); \\',
        '      const void * srca = (const void *) (cptri + 256 + kvh * 128 + (subi - 8) * 16); \\',
        '      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dsta), "l"(srca) : "memory"); \\',
        '    } \\',
        '    if (subi == 0) { \\',
        '      unsigned dsk = (unsigned) __cvta_generic_to_shared(ksfs + pposi); \\',
        '      unsigned dsv = (unsigned) __cvta_generic_to_shared(vsfs + pposi); \\',
        '      const void * skp = (const void *) (sptri + kvh); \\',
        '      const void * svp = (const void *) (sptri + 2 + kvh); \\',
        '      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dsk), "l"(skp) : "memory"); \\',
        '      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dsv), "l"(svp) : "memory"); \\',
        '    } \\',
        '  } while (0)',
        '  // prologue: DEPTH commits, so the pending group count is always DEPTH',
        '  for (int di = 0; di < DEPTH; ++di) {',
        '    if (di < ntiles) { BI_MP_ISSUE(di, di); }',
        '    asm volatile("cp.async.commit_group;" ::: "memory");',
        '  }',
        '',
        '  for (long long ti = 0; ti < ntiles; ++ti) {',
        '    const long long p0 = begin + ti * 16;',
        '    const int st = (int) (ti % DEPTH);',
        '    // 8.76: only wait DEPTH-1 when DEPTH real tiles are still ahead; an empty commit',
        '    // (fewer tiles than DEPTH) cannot be relied on to hold the wait back, so the tail',
        '    // waits for everything (there is nothing left to overlap there anyway).',
        '    if (ti + DEPTH < ntiles) {',
        '      asm volatile("cp.async.wait_group %0;" :: "n"(DEPTH - 1) : "memory");',
        '    } else {',
        '      asm volatile("cp.async.wait_group 0;" ::: "memory");',
        '    }',
        '__syncthreads();',
        '    ktile = (signed char *) (mring + st * BI_MP_STAGE);',
        '    ksf = (float *) (mring + st * BI_MP_STAGE + 4096);',
        '    vsf = (float *) (mring + st * BI_MP_STAGE + 4096 + 64);',
    ]
    # replace the staging block and its trailing __syncthreads()
    b[i_loop:i_after + 1] = new_head
    # 4. at the end of the loop body: after the closing __syncthreads(); }  -- issue ti+DEPTH
    i_end = None
    for k in range(i_after, len(b)):
        if b[k].strip() == '__syncthreads();' and b[k + 1].strip() == '}':
            i_end = k
            break
    if i_end is None:
        raise SystemExit("loop end not found")
    tail = [
        '    __syncthreads();',
        '    if (ti + DEPTH < ntiles) { BI_MP_ISSUE(ti + DEPTH, st); }',
        '    asm volatile("cp.async.commit_group;" ::: "memory");',
        '  }',
        '  #undef BI_MP_ISSUE',
    ]
    b[i_end:i_end + 2] = tail
    # 5. the kernel wrappers: one extern "C" entry point a depth
    wrappers = []
    for d in DEPTHS:
        wrappers += [
            '',
            'extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_mp%d(' % d,
            '    const signed char * __restrict__ cells,',
            '    const float * __restrict__ scales,',
            '    const float * __restrict__ q0, const float * __restrict__ q1,',
            '    const float * __restrict__ q2, const float * __restrict__ q3,',
            '    const float * __restrict__ q4, const float * __restrict__ q5,',
            '    const float * __restrict__ q6, const float * __restrict__ q7,',
            '    float * __restrict__ part,',
            '    long long npos, long long cap, long long groups,',
            '    long long windowed, long long nbatch,',
            '    const signed char * __restrict__ snap_cells,',
            '    const float * __restrict__ snap_scales) {',
            '  kv_attn_mp_body<%d>(cells, scales, q0, q1, q2, q3, q4, q5, q6, q7,' % d,
            '                     part, npos, cap, groups, windowed, nbatch,',
            '                     snap_cells, snap_scales);',
            '}',
        ]
    b = b + wrappers
    return b


def c_string(lines):
    out = []
    for l in lines:
        s = l.replace('\\', '\\\\').replace('"', '\\"')
        out.append('    "%s\\n"' % s)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    src = open(SHIM).read()
    body = extract_m_body(src)
    ring = make_ring_body(body)
    frag = "static const char * BI_KV_MP_SRC =\n" + c_string(ring) + ";\n\n"
    if not args.apply:
        print(frag)
        return
    head = "static const char * BI_KV_MP_SRC =\n"
    anchor = "static const char * BI_KV_M4_SRC ="
    if head in src:
        # replace the existing block (idempotent re-generation)
        i = src.index(head)
        j = src.index(anchor, i)
        src = src[:i] + frag + src[j:]
        print("replaced BI_KV_MP_SRC in shim.c")
    else:
        i = src.index(anchor)
        src = src[:i] + frag + src[i:]
        print("spliced BI_KV_MP_SRC before BI_KV_M4_SRC")
    open(SHIM, "w").write(src)


if __name__ == "__main__":
    main()
