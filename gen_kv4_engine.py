#!/usr/bin/env python3
"""P2 wire: splice the two extra kernels the engine's global-layer KV4 path needs.

1. `kv_put4_l4` -- the four-lane decode-step KV4 write: one block a lane (grid 4 x 128
   threads), the 288-B cell quantiser of `kv_put4_b64` (the prefill write) run once over
   4 lanes in one launch (the shape of `kv_put_l4`).
2. `kv_attn_partial_m4_kv4_pos` -- `kv_attn_partial_m4_kv4` with the four lanes' npos read
   from the 32-byte device position table (`kv_pos_put`), the device-side arm the CUDA-graph
   decode capture replays (`kv_attn_partial_m4_pos`'s twin).  Derived verbatim from the
   PR #41 kernel text: the only edits are the signature (npos0..3 -> npos_tab) and the
   npos load; the arithmetic, staging, fragments and partial layout are that kernel's own.

Also splices the launchers `bi_kv_put4_l4` / `bi_kv_attn_m4_kv4_pos`, their FFI declarations
(sys.blood / package.blood) and wrappers (cuda.blood).  Idempotent.

Usage: python3 gen_kv4_engine.py --apply   (run from the repo root)
"""
import argparse
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(ROOT, "fourlane-s4-forward-evidence", "nvfp4-kv")
KERNEL = os.path.join(HERE, "kv4_kernel.cu")
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")
SYSB = os.path.join(ROOT, "prototype", "vendor", "cuda", "sys.blood")
PKGB = os.path.join(ROOT, "prototype", "vendor", "cuda", "package.blood")
CUDAB = os.path.join(ROOT, "prototype", "vendor", "cuda", "cuda.blood")

MARK = "BI_KV4E_SRC"


def c_literal(text):
    return "\n".join("    \"" + l.replace("\\", "\\\\").replace('"', '\\"') + "\\n\"" for l in text.split("\n"))


def build_kernel_src():
    """The two engine kernels, derived from the PR #41 kernel text (verbatim except the
    documented signature/npos edit)."""
    src = open(KERNEL).read()

    # --- kv_attn_partial_m4_kv4_pos: the PR #41 kernel body, npos from the device table ---
    head = "extern \"C\" __global__ __launch_bounds__(256) void kv_attn_partial_m4_kv4(\n"
    i = src.index(head)
    body = src[i:]
    sig_old = """extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_m4_kv4(
    const unsigned char * __restrict__ cells0,
    const unsigned char * __restrict__ cells1,
    const unsigned char * __restrict__ cells2,
    const unsigned char * __restrict__ cells3,
    const float * __restrict__ q0,
    const float * __restrict__ q1,
    const float * __restrict__ q2,
    const float * __restrict__ q3,
    float * __restrict__ part0,
    float * __restrict__ part1,
    float * __restrict__ part2,
    float * __restrict__ part3,
    long long npos0, long long npos1, long long npos2, long long npos3,
    long long cap, long long windowed,
    long long groups0, long long groups1, long long groups2, long long groups3) {"""
    sig_new = """extern "C" __global__ __launch_bounds__(256) void kv_attn_partial_m4_kv4_pos(
    const unsigned char * __restrict__ cells0,
    const unsigned char * __restrict__ cells1,
    const unsigned char * __restrict__ cells2,
    const unsigned char * __restrict__ cells3,
    const float * __restrict__ q0,
    const float * __restrict__ q1,
    const float * __restrict__ q2,
    const float * __restrict__ q3,
    float * __restrict__ part0,
    float * __restrict__ part1,
    float * __restrict__ part2,
    float * __restrict__ part3,
    const long long * __restrict__ npos_tab,
    long long cap, long long windowed,
    long long groups0, long long groups1, long long groups2, long long groups3) {"""
    assert body.count(sig_old) == 1, "m4_kv4 signature anchor"
    pos = body.replace(sig_old, sig_new, 1)
    old = """  const long long npos = (laneidx == 0) ? npos0 : (laneidx == 1) ? npos1
              : (laneidx == 2) ? npos2 : npos3;"""
    new = "  const long long npos = npos_tab[laneidx];"
    assert pos.count(old) == 1, "npos load anchor"
    pos = pos.replace(old, new, 1)
    assert pos == body.replace(sig_old, sig_new, 1).replace(old, new, 1)

    # --- kv_put4_l4: the b64 write body, four lanes in one launch (one block a lane) ---
    b64_head = """extern "C" __global__ __launch_bounds__(128) void kv_put4_b64(
    unsigned char * __restrict__ cells,
    const float * __restrict__ kv,
    long long pos0, long long cap, long long rows) {"""
    i = src.index(b64_head)
    j = src.index("\n}\n", i) + len("\n}\n")
    b64 = src[i:j]
    l4 = """extern "C" __global__ __launch_bounds__(128) void kv_put4_l4(
    unsigned char * __restrict__ cells0, unsigned char * __restrict__ cells1,
    unsigned char * __restrict__ cells2, unsigned char * __restrict__ cells3,
    const float * __restrict__ kv0, const float * __restrict__ kv1,
    const float * __restrict__ kv2, const float * __restrict__ kv3,
    long long p0, long long p1, long long p2, long long p3, long long cap) {
  if (blockDim.x != 128) return;
  const int lane = blockIdx.x;
  unsigned char * cells = (lane == 0) ? cells0 : (lane == 1) ? cells1
                  : (lane == 2) ? cells2 : cells3;
  const float * kvr = (lane == 0) ? kv0 : (lane == 1) ? kv1
                  : (lane == 2) ? kv2 : kv3;
  const long long pos = (lane == 0) ? p0 : (lane == 1) ? p1
                  : (lane == 2) ? p2 : p3;
  __shared__ float tile[512];
  __shared__ unsigned char nb[512];
  const int t = threadIdx.x;
  const long long slot = pos % cap;
  for (int i = t; i < 512; i += 128) tile[i] = kvr[i];
  __syncthreads();
  const int half = t >> 4;
  const int lane16 = t & 15;
  unsigned char * cell = cells + slot * KV4_CELL;
  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int g = pass * 8 + half;
    const int side = g >> 4;
    const int gside = g & 15;
    const int head = gside >> 3;
    const int ghead = gside & 7;
    const float v = tile[g * 16 + lane16];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const unsigned int sb = kv4_scale_code(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f);
    const float sd = kv4_h2f(kv4_e4m3_to_f16(sb));
    float x = v / sd;
    x = fminf(fmaxf(x, -6.0f), 6.0f);
    nb[g * 16 + lane16] = (unsigned char) kv4_code(x);
    __syncthreads();
    if (lane16 < 8) {
      const int ch = g * 16 + lane16 * 2;
      const unsigned char b0 = nb[ch], b1 = nb[ch + 1];
      cell[side * KV4_SIDE + head * 64 + ghead * 8 + lane16] =
          (unsigned char) ((b0 & 15u) | ((b1 & 15u) << 4));
    }
    if (lane16 == 0) {
      cell[side * KV4_SIDE + 128 + head * 8 + ghead] = (unsigned char) sb;
    }
    __syncthreads();
  }
}
"""
    # kv_put4_l4_pos: the same write with the four lanes' position read from the device
    # position table (the graph arm), exactly kv_put_l4_pos's convention (pos = table - 1).
    l4p = l4.replace(
        """extern "C" __global__ __launch_bounds__(128) void kv_put4_l4(
    unsigned char * __restrict__ cells0, unsigned char * __restrict__ cells1,
    unsigned char * __restrict__ cells2, unsigned char * __restrict__ cells3,
    const float * __restrict__ kv0, const float * __restrict__ kv1,
    const float * __restrict__ kv2, const float * __restrict__ kv3,
    long long p0, long long p1, long long p2, long long p3, long long cap) {""",
        """extern "C" __global__ __launch_bounds__(128) void kv_put4_l4_pos(
    unsigned char * __restrict__ cells0, unsigned char * __restrict__ cells1,
    unsigned char * __restrict__ cells2, unsigned char * __restrict__ cells3,
    const float * __restrict__ kv0, const float * __restrict__ kv1,
    const float * __restrict__ kv2, const float * __restrict__ kv3,
    const long long * __restrict__ npos_tab, long long cap) {""", 1)
    l4p = l4p.replace(
        """  const long long pos = (lane == 0) ? p0 : (lane == 1) ? p1
                  : (lane == 2) ? p2 : p3;""",
        "  const long long pos = npos_tab[lane] - 1;", 1)

    return ("// P2 wire: four-lane KV4 write + the graph-arm KV4 decode attention (derived from\n"
            "// kv4_kernel.cu: the b64 write body run one block a lane, and the m4_kv4 kernel with\n"
            "// npos read from the device position table).\n\n"
            + l4 + "\n" + l4p + "\n" + pos)


LAUNCHERS = r'''
// P2 wire: the four-lane decode-step KV4 write (one launch for the four lanes, 4 blocks x
// 128 threads like kv_put_l4) and the graph-arm KV4 decode attention (npos from the device
// position table, like kv_attn_partial_m4_pos).
int32_t bi_kv_put4_l4(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                      int64_t kv0, int64_t kv1, int64_t kv2, int64_t kv3,
                      int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t cap) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t kvs[4] = {kv0, kv1, kv2, kv3};
    int64_t ps[4] = {p0, p1, p2, p3};
    if (cap <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t c_addr[4];
    int64_t k_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        bi_slot * sc = 0;
        bi_slot * sk = 0;
        int32_t rc = res_size(cells[b], &sc, cap * 288);
        if (rc != 0) return rc;
        rc = res_size(kvs[b], &sk, 512 * 4);
        if (rc != 0) return rc;
        c_addr[b] = sc->address;
        k_addr[b] = sk->address;
    }
    void * args[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                     &k_addr[0], &k_addr[1], &k_addr[2], &k_addr[3],
                     &ps[0], &ps[1], &ps[2], &ps[3], &cap};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_kv_put4_l4, 4, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_kv_put4_l4_pos(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                          int64_t kv0, int64_t kv1, int64_t kv2, int64_t kv3,
                          int64_t table, int64_t cap) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t kvs[4] = {kv0, kv1, kv2, kv3};
    if (cap <= 0) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s_tab = resolve(table);
    if (s_tab == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if ((bi_size_t) s_tab->bytes < (bi_size_t) 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t c_addr[4];
    int64_t k_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        bi_slot * sc = 0;
        bi_slot * sk = 0;
        int32_t rc = res_size(cells[b], &sc, cap * 288);
        if (rc != 0) return rc;
        rc = res_size(kvs[b], &sk, 512 * 4);
        if (rc != 0) return rc;
        c_addr[b] = sc->address;
        k_addr[b] = sk->address;
    }
    int64_t tab_addr = s_tab->address;
    void * args[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                     &k_addr[0], &k_addr[1], &k_addr[2], &k_addr[3],
                     &tab_addr, &cap};
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int rc = launch(g_kernel_kv_put4_l4_pos, 4, 1, 1, 128, 1, 1, 0, (void *) stream(), args, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}

int32_t bi_kv_attn_m4_kv4_pos(int64_t cells0, int64_t cells1, int64_t cells2, int64_t cells3,
                              int64_t q0, int64_t q1, int64_t q2, int64_t q3,
                              int64_t part0, int64_t part1, int64_t part2, int64_t part3,
                              int64_t o0, int64_t o1, int64_t o2, int64_t o3,
                              int64_t table,
                              int64_t groups0, int64_t groups1, int64_t groups2, int64_t groups3,
                              int64_t cap, int64_t windowed) {
    int32_t ready = bi_kernels_init();
    if (ready != 0) {
        return ready;
    }
    int64_t cells[4] = {cells0, cells1, cells2, cells3};
    int64_t qs[4] = {q0, q1, q2, q3};
    int64_t parts[4] = {part0, part1, part2, part3};
    int64_t outs[4] = {o0, o1, o2, o3};
    int64_t gr[4] = {groups0, groups1, groups2, groups3};
    if (cap <= 0 || (windowed != 0 && windowed != 1)) {
        return BI_ERR_SIZE_MISMATCH;
    }
    bi_slot * s_tab = resolve(table);
    if (s_tab == 0) {
        return BI_ERR_UNKNOWN_HANDLE;
    }
    if ((bi_size_t) s_tab->bytes < (bi_size_t) 32) {
        return BI_ERR_SIZE_MISMATCH;
    }
    int64_t widest = 0;
    for (int64_t b = 0; b < 4; b++) {
        bi_slot * s_cells = resolve(cells[b]);
        bi_slot * s_part = resolve(parts[b]);
        bi_slot * s_q = resolve(qs[b]);
        bi_slot * s_out = resolve(outs[b]);
        if (s_cells == 0 || s_part == 0 || s_q == 0 || s_out == 0) {
            return BI_ERR_UNKNOWN_HANDLE;
        }
        if (gr[b] <= 0 || gr[b] > 4096) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_q->bytes < (bi_size_t) (32 * 128 * 4) ||
            (bi_size_t) s_out->bytes < (bi_size_t) (32 * 128 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_part->bytes < (bi_size_t) (32 * gr[b] * 8 * 130 * 4)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if ((bi_size_t) s_cells->bytes < (bi_size_t) (cap * 288)) {
            return BI_ERR_SIZE_MISMATCH;
        }
        if (gr[b] > widest) {
            widest = gr[b];
        }
    }
    bi_fn_culaunch launch = bi_launch();
    if (launch == 0) {
        return BI_ERR_NO_NVRTC;
    }
    int64_t c_addr[4];
    int64_t q_addr[4];
    int64_t p_addr[4];
    int64_t o_addr[4];
    for (int64_t b = 0; b < 4; b++) {
        c_addr[b] = resolve(cells[b])->address;
        q_addr[b] = resolve(qs[b])->address;
        p_addr[b] = resolve(parts[b])->address;
        o_addr[b] = resolve(outs[b])->address;
    }
    int64_t tab_addr = s_tab->address;
    void * pargs[] = {&c_addr[0], &c_addr[1], &c_addr[2], &c_addr[3],
                      &q_addr[0], &q_addr[1], &q_addr[2], &q_addr[3],
                      &p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &tab_addr, &cap, &windowed,
                      &gr[0], &gr[1], &gr[2], &gr[3]};
    int rc = launch(g_kernel_kv_partial_m4_kv4_pos, 8, (unsigned) widest, 1, 256, 1, 1, 0,
                    (void *) stream(), pargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    int64_t gr8[4];
    for (int64_t b = 0; b < 4; b++) {
        gr8[b] = gr[b] * 8;
    }
    void * cargs[] = {&p_addr[0], &p_addr[1], &p_addr[2], &p_addr[3],
                      &o_addr[0], &o_addr[1], &o_addr[2], &o_addr[3],
                      &gr8[0], &gr8[1], &gr8[2], &gr8[3]};
    rc = launch(g_kernel_kv_combine_l4, 4 * 32, 1, 1, 128, 1, 1, 0, (void *) stream(), cargs, 0);
    if (rc != 0) {
        return BI_ERR_KERNEL_LAUNCH;
    }
    return 0;
}
'''

SYS_DECL = '''
    priv fn bi_kv_put4_l4(cells0: i64, cells1: i64, cells2: i64, cells3: i64,
                          kv0: i64, kv1: i64, kv2: i64, kv3: i64,
                          p0: i64, p1: i64, p2: i64, p3: i64, cap: i64) -> i32 = "bi_kv_put4_l4";
    priv fn bi_kv_put4_l4_pos(cells0: i64, cells1: i64, cells2: i64, cells3: i64,
                              kv0: i64, kv1: i64, kv2: i64, kv3: i64,
                              table: i64, cap: i64) -> i32 = "bi_kv_put4_l4_pos";
    priv fn bi_kv_attn_m4_kv4_pos(cells0: i64, cells1: i64, cells2: i64, cells3: i64,
                                  q0: i64, q1: i64, q2: i64, q3: i64,
                                  part0: i64, part1: i64, part2: i64, part3: i64,
                                  o0: i64, o1: i64, o2: i64, o3: i64,
                                  table: i64,
                                  groups0: i64, groups1: i64, groups2: i64, groups3: i64,
                                  cap: i64, windowed: i64) -> i32 = "bi_kv_attn_m4_kv4_pos";
'''

CUDA_DECL = '''
    /// P2 wire: the four-lane decode-step KV4 write (one launch for four lanes, 288-B cells).
    fn kv_put4_l4(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                  kv0: Buffer, kv1: Buffer, kv2: Buffer, kv3: Buffer,
                  p0: u64, p1: u64, p2: u64, p3: u64, cap: u64) fails { Error }
    /// P2 wire: the four-lane KV4 write through the device position table (graph arm).
    fn kv_put4_l4_pos(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                      kv0: Buffer, kv1: Buffer, kv2: Buffer, kv3: Buffer,
                      table: Buffer, cap: u64) fails { Error }
    /// P2 wire: the KV4 decode attention through the device position table (graph arm):
    /// npos0..3 are read from `table`, the groups/cap/windowed as kv_attn_m4_kv4.
    fn kv_attn_m4_kv4_pos(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                          q0: Buffer, q1: Buffer, q2: Buffer, q3: Buffer,
                          part0: Buffer, part1: Buffer, part2: Buffer, part3: Buffer,
                          o0: Buffer, o1: Buffer, o2: Buffer, o3: Buffer,
                          table: Buffer,
                          groups0: u64, groups1: u64, groups2: u64, groups3: u64,
                          cap: u64, windowed: bool) fails { Error }
'''

CUDA_BODY = '''
    fn kv_put4_l4(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                  kv0: Buffer, kv1: Buffer, kv2: Buffer, kv3: Buffer,
                  p0: u64, p1: u64, p2: u64, p3: u64, cap: u64) fails { Error } {
        if cells0.bytes < cap * 288u64 || cells1.bytes < cap * 288u64 ||
            cells2.bytes < cap * 288u64 || cells3.bytes < cap * 288u64 {
            fail Error.SizeMismatch { expected: cap * 288u64, actual: cells0.bytes }
        }
        if kv0.bytes < 512u64 * 4u64 || kv1.bytes < 512u64 * 4u64 ||
            kv2.bytes < 512u64 * 4u64 || kv3.bytes < 512u64 * 4u64 {
            fail Error.SizeMismatch { expected: 2048u64, actual: kv0.bytes }
        }
        let rc = Sys.bi_kv_put4_l4(cells0.handle.to_i64(), cells1.handle.to_i64(),
            cells2.handle.to_i64(), cells3.handle.to_i64(),
            kv0.handle.to_i64(), kv1.handle.to_i64(), kv2.handle.to_i64(), kv3.handle.to_i64(),
            p0.to_i64(), p1.to_i64(), p2.to_i64(), p3.to_i64(), cap.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

    fn kv_put4_l4_pos(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                      kv0: Buffer, kv1: Buffer, kv2: Buffer, kv3: Buffer,
                      table: Buffer, cap: u64) fails { Error } {
        if cells0.bytes < cap * 288u64 || cells1.bytes < cap * 288u64 ||
            cells2.bytes < cap * 288u64 || cells3.bytes < cap * 288u64 {
            fail Error.SizeMismatch { expected: cap * 288u64, actual: cells0.bytes }
        }
        if kv0.bytes < 512u64 * 4u64 || kv1.bytes < 512u64 * 4u64 ||
            kv2.bytes < 512u64 * 4u64 || kv3.bytes < 512u64 * 4u64 {
            fail Error.SizeMismatch { expected: 2048u64, actual: kv0.bytes }
        }
        let rc = Sys.bi_kv_put4_l4_pos(cells0.handle.to_i64(), cells1.handle.to_i64(),
            cells2.handle.to_i64(), cells3.handle.to_i64(),
            kv0.handle.to_i64(), kv1.handle.to_i64(), kv2.handle.to_i64(), kv3.handle.to_i64(),
            table.handle.to_i64(), cap.to_i64())
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }

    fn kv_attn_m4_kv4_pos(cells0: Buffer, cells1: Buffer, cells2: Buffer, cells3: Buffer,
                          q0: Buffer, q1: Buffer, q2: Buffer, q3: Buffer,
                          part0: Buffer, part1: Buffer, part2: Buffer, part3: Buffer,
                          o0: Buffer, o1: Buffer, o2: Buffer, o3: Buffer,
                          table: Buffer,
                          groups0: u64, groups1: u64, groups2: u64, groups3: u64,
                          cap: u64, windowed: bool) fails { Error } {
        let rc = Sys.bi_kv_attn_m4_kv4_pos(
            cells0.handle.to_i64(), cells1.handle.to_i64(), cells2.handle.to_i64(), cells3.handle.to_i64(),
            q0.handle.to_i64(), q1.handle.to_i64(), q2.handle.to_i64(), q3.handle.to_i64(),
            part0.handle.to_i64(), part1.handle.to_i64(), part2.handle.to_i64(), part3.handle.to_i64(),
            o0.handle.to_i64(), o1.handle.to_i64(), o2.handle.to_i64(), o3.handle.to_i64(),
            table.handle.to_i64(),
            groups0.to_i64(), groups1.to_i64(), groups2.to_i64(), groups3.to_i64(),
            cap.to_i64(), if windowed { 1i64 } else { 0i64 })
        if rc == SHIM_NO_NVRTC || rc == SHIM_KERNEL_LOAD {
            fail Error.KernelLoadFailed { code: rc }
        }
        fail_for(rc, Error.KernelLaunchFailed { code: rc })?
    }
'''


def apply():
    shim = open(SHIM).read()
    if MARK not in shim:
        src = "// --- P2 wire KV4 engine kernels (kv_put4_l4, kv_attn_partial_m4_kv4_pos) ---\nstatic const char * " + MARK + " =\n" + c_literal(build_kernel_src()) + ";\n"
        anchor = "// --- P2b NVFP4 KV prefill attention (kv_attn_partial_h32_kv4) ---\nstatic const char * BI_KV4H32_SRC"
        idx = shim.index(anchor)
        shim = shim[:idx] + src + "\n" + shim[idx:]
        old = "BI_ATTN_H32_SRC, BI_CHUNK64_SRC, BI_KV4_SRC, BI_KV4H32_SRC, 0};"
        assert old in shim
        shim = shim.replace(old, "BI_ATTN_H32_SRC, BI_CHUNK64_SRC, BI_KV4_SRC, BI_KV4H32_SRC, " + MARK + ", 0};", 1)
        anchor = "static void * g_kernel_kv_partial_m4_kv4 = 0;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "static void * g_kernel_kv_put4_l4 = 0;\nstatic void * g_kernel_kv_put4_l4_pos = 0;\nstatic void * g_kernel_kv_partial_m4_kv4_pos = 0;\n", 1)
        anchor = "    void * fn_kv_partial_m4_kv4 = 0;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "    void * fn_kv_put4_l4 = 0;\n    void * fn_kv_put4_l4_pos = 0;\n    void * fn_kv_partial_m4_kv4_pos = 0;\n", 1)
        anchor = '        || cu_fn(&fn_kv_partial_m4_kv4, mod, "kv_attn_partial_m4_kv4") != 0\n'
        assert anchor in shim
        shim = shim.replace(anchor, anchor +
                            '        || cu_fn(&fn_kv_put4_l4, mod, "kv_put4_l4") != 0\n'
                            '        || cu_fn(&fn_kv_put4_l4_pos, mod, "kv_put4_l4_pos") != 0\n'
                            '        || cu_fn(&fn_kv_partial_m4_kv4_pos, mod, "kv_attn_partial_m4_kv4_pos") != 0\n', 1)
        anchor = "    g_kernel_kv_partial_m4_kv4 = fn_kv_partial_m4_kv4;\n"
        assert anchor in shim
        shim = shim.replace(anchor, anchor + "    g_kernel_kv_put4_l4 = fn_kv_put4_l4;\n    g_kernel_kv_put4_l4_pos = fn_kv_put4_l4_pos;\n    g_kernel_kv_partial_m4_kv4_pos = fn_kv_partial_m4_kv4_pos;\n", 1)
        # after the last launcher (res_size is defined before those), at the end of the file
        shim = shim.rstrip("\n") + "\n" + LAUNCHERS
        open(SHIM, "w").write(shim)
        print("shim.c: spliced %s + ptrs + launchers" % MARK)
    else:
        print("shim.c: already spliced")

    sysb = open(SYSB).read()
    if "bi_kv_put4_l4" not in sysb:
        anchor = '    priv fn bi_kv_attn_batch_h32_kv4(cells: i64, q: i64, out: i64, part: i64,\n'
        i = sysb.index(anchor)
        j = sysb.index('-> i32 = "bi_kv_attn_batch_h32_kv4";\n', i) + len('-> i32 = "bi_kv_attn_batch_h32_kv4";\n')
        sysb = sysb[:j] + SYS_DECL + sysb[j:]
        open(SYSB, "w").write(sysb)
        print("sys.blood: declared bi_kv_put4_l4 / bi_kv_attn_m4_kv4_pos")
    else:
        print("sys.blood: already spliced")

    pkgb = open(PKGB).read()
    if '"bi_kv_put4_l4"' not in pkgb:
        anchor = '            "bi_kv_attn_batch_h32_kv4",\n'
        assert anchor in pkgb
        pkgb = pkgb.replace(anchor, anchor + '            "bi_kv_put4_l4",\n            "bi_kv_put4_l4_pos",\n            "bi_kv_attn_m4_kv4_pos",\n', 1)
        open(PKGB, "w").write(pkgb)
        print("package.blood: ffi names added")
    else:
        print("package.blood: already spliced")

    cudab = open(CUDAB).read()
    if "fn kv_put4_l4" not in cudab:
        anchor = ("    fn kv_attn_batch_h32_kv4(cells: Buffer, q: Buffer, out: Buffer, part: Buffer,\n"
                  "                             npos: u64, nbatch: u64, cap: u64, groups: u64,\n"
                  "                             windowed: bool) fails { Error }\n")
        assert anchor in cudab
        cudab = cudab.replace(anchor, anchor + CUDA_DECL, 1)
        # body after kv_attn_batch_h32_kv4's implementation closing (end of the P2b wrapper)
        anchor2 = "    fn kv_attn_batch_h32_kv4(cells: Buffer, q: Buffer, out: Buffer, part: Buffer,\n"
        i = cudab.index(anchor2)
        j = cudab.index("\n    }\n", i) + len("\n    }\n")
        cudab = cudab[:j] + CUDA_BODY + cudab[j:]
        open(CUDAB, "w").write(cudab)
        print("cuda.blood: kv_put4_l4 / kv_put4_l4_pos / kv_attn_m4_kv4_pos wrappers added")
    else:
        print("cuda.blood: already spliced")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if not a.apply:
        print("dry run; pass --apply")
    else:
        apply()
