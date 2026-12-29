#!/usr/bin/env python3
"""Generator for the chunk-64 (P1) kernels: the 8 position slots the shipped b8 family
unrolls become 64 flat rows of one base pointer and a row stride.

The shipped eight-position family (`res_norm8`, `elem_add8`, `elem_silu8`, `res_gate8`,
`res_copy8`, `res_qk8`, `kv_put_b8`, `kv_snap_b8`) takes eight base pointers, one per
position; a 64-position prefill chunk does not want eight calls of each a layer (that is the
old chunk-8 shape).  The 64-position twins keep the same arithmetic one row at a time --
`blockIdx.z` is the position in the b8 kernel and becomes the row here -- so a position's
output is bit-identical to the b8 kernel's for the same row.

The generator writes C string literal lines to stdout; `--apply` splices them into
prototype/vendor/cuda/shim.c just before the `bi_src_parts` table (and the launchers before
`bi_kernels_init`'s neighbours are appended by hand -- see README).

Kernels emitted:
  res_norm64, elem_add64, elem_silu64, res_gate64, res_copy64, res_qk64,
  kv_put_b64, kv_snap_b64, kv_attn_combine_p64b (the 64-position fold: one block a
  (position, head), the same arithmetic as kv_attn_combine_p64 without the 32-head cap).

Bodies are written out as C text here; the arithmetic lines are the shipped kernels'
lines with the 8-way pointer select replaced by `base + row * stride`.
"""
import sys

HEADER = """// --- chunk-64 (P1): the b8 position slot becomes a flat [64][row] pointer + stride ---
// Same arithmetic as the shipped 8-position / 1-position kernels; blockIdx.z is the row.
// Standalone for NVRTC (raw PTX only); the shim embeds this same text.
"""


def c(text):
    return text


def res_norm64():
    # one block a row (1024 threads), the b8 mapping with the row from the base
    return """extern "C" __global__ void res_norm64(const float * __restrict__ src, const float * __restrict__ w,
    float * __restrict__ dst, long long woff, long long n, long long rows, float eps) {
  __shared__ float red[32];
  __shared__ float total;
  const int row = blockIdx.y;
  if (row >= rows) return;
  const float * s = src + (long long) row * n;
  float * d = dst + (long long) row * n;
  float sumsq = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sumsq += s[i] * s[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];
    total = t;
  }
  __syncthreads();
  const float inv = rsqrtf(total / (float) n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    d[i] = s[i] * inv * (w == 0 ? 1.0f : w[woff + i]);
  }
}
"""


def elem_add64():
    return """extern "C" __global__ void elem_add64(float * __restrict__ x, const float * __restrict__ y,
    long long n, long long rows) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  float * xr = x + (long long) row * n;
  const float * yr = y + (long long) row * n;
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) xr[i] += yr[i];
}
"""


def elem_silu64():
    return """extern "C" __global__ void elem_silu64(const float * __restrict__ g, const float * __restrict__ u,
    float * __restrict__ dst, long long n, long long rows) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const float * gr = g + (long long) row * n;
  const float * ur = u + (long long) row * n;
  float * dr = dst + (long long) row * n;
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = gr[i];
    dr[i] = (v / (1.0f + __expf(-v))) * ur[i];
  }
}
"""


def res_gate64():
    return """extern "C" __global__ void res_gate64(float * __restrict__ out, const float * __restrict__ src,
    long long goff, long long n, long long qrows, long long rows) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  float * o = out + (long long) row * n;
  const float * s = src + (long long) row * qrows;
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float g = s[goff + i];
    o[i] = o[i] * (1.0f / (1.0f + __expf(-g)));
  }
}
"""


def res_copy64():
    return """extern "C" __global__ void res_copy64(float * __restrict__ dst, long long doff,
    const float * __restrict__ src, long long soff, long long n, long long drows,
    long long srows, long long rows) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  float * d = dst + (long long) row * drows + doff;
  const float * s = src + (long long) row * srows + soff;
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) d[i] = s[i];
}
"""


def res_qk64():
    # per-row cos/sin tables: [rows][dim/2]
    return """extern "C" __global__ void res_qk64(float * __restrict__ q, float * __restrict__ k,
    const float * __restrict__ src, long long src_rows, long long koff, long long krows,
    float qscale,
    const float * __restrict__ cos, const float * __restrict__ sin,
    int dim, int nq, int nk, int rope, float eps, int rows) {
  __shared__ float red[32];
  __shared__ float inv;
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int blk = blockIdx.x;
  const int isq = blk < nq;
  const int h = isq ? blk : (blk - nq);
  if (!isq && h >= nk) return;
  const float * srow = src + (long long) row * src_rows;
  const float * pr = srow + (isq ? 0 : koff) + (long long) h * dim;
  float * qd = q + (long long) row * nq * dim + (long long) h * dim;
  float * kd = k + (long long) row * krows + (long long) h * dim;
  float * dst = isq ? qd : kd;
  float sumsq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += pr[i] * pr[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w2 = 0; w2 < (int) (blockDim.x >> 5); ++w2) t += red[w2];
    inv = rsqrtf(t / (float) dim + eps);
  }
  __syncthreads();
  const float sc = inv * (isq ? qscale : 1.0f);
  if (rope == 0) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = pr[i] * sc;
    return;
  }
  const int half = dim >> 1;
  const float * cr = cos + (long long) row * half;
  const float * sr = sin + (long long) row * half;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float a = pr[i] * sc;
    const float b = pr[i + half] * sc;
    dst[i] = a * cr[i] - b * sr[i];
    dst[i + half] = b * cr[i] + a * sr[i];
  }
}
"""


def kv_put_b64():
    # one block a row (128 threads), the kv_put_b8 body; kv is [rows][512]
    return """extern "C" __global__ __launch_bounds__(128) void kv_put_b64(
    signed char * __restrict__ cells, float * __restrict__ scales,
    const float * __restrict__ kv, long long pos0, long long cap, long long rows) {
  if (blockDim.x != 128) return;
  const int b = blockIdx.x;
  if (b >= rows) return;
  __shared__ float tile[512];
  __shared__ float red[4];
  const int t = threadIdx.x;
  const long long pos = pos0 + b;
  const long long slot = pos % cap;
  const float * kvr = kv + (long long) b * 512;
  for (int i = t; i < 512; i += blockDim.x) tile[i] = kvr[i];
  __syncthreads();
  for (int g = 0; g < 4; ++g) {
    const float v = tile[g * 128 + t];
    float m = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) m = kv_nan_max(m, __shfl_xor_sync(0xffffffffu, m, off));
    if ((t & 31) == 0) red[t >> 5] = m;
    __syncthreads();
    m = kv_nan_max(kv_nan_max(red[0], red[1]), kv_nan_max(red[2], red[3]));
    const float s = m / 127.0f;
    if (t == 0) scales[slot * 4 + g] = s;
    float q = (m > 0.0f) ? (v * 127.0f / m) : 0.0f;
    q = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    cells[slot * 512 + g * 128 + t] = (signed char)(int) q;
    __syncthreads();
  }
}
"""


def kv_snap_b64():
    return """extern "C" __global__ __launch_bounds__(128) void kv_snap_b64(
    const signed char * __restrict__ cells, const float * __restrict__ scales,
    signed char * __restrict__ snap_cells, float * __restrict__ snap_scales,
    long long pos0, long long cap, long long rows) {
  const int k = blockIdx.x;
  if (k >= rows) return;
  const int t = threadIdx.x;
  const long long slot = (pos0 + k) % cap;
  const int base = k * 512 + t * 4;
  snap_cells[base + 0] = cells[slot * 512 + t * 4 + 0];
  snap_cells[base + 1] = cells[slot * 512 + t * 4 + 1];
  snap_cells[base + 2] = cells[slot * 512 + t * 4 + 2];
  snap_cells[base + 3] = cells[slot * 512 + t * 4 + 3];
  if (t < 4) snap_scales[k * 4 + t] = scales[slot * 4 + t];
}
"""


def kv_attn_combine_p64b():
    return """extern "C" __global__ void kv_attn_combine_p64b(const float * __restrict__ part,
    float * __restrict__ out, long long groups, long long npos) {
  const int b = blockIdx.x >> 5;
  const int h = blockIdx.x & 31;
  if (b >= npos) return;
  const int d = threadIdx.x;
  float m = -1.0e30f;
  float l = 0.0f;
  float a = 0.0f;
  for (long long g = 0; g < groups; ++g) {
    const float * pg = part + (((long long) b * 32 + h) * groups + g) * 130;
    const float mg = pg[0];
    const float lg = pg[1];
    if (lg <= 0.0f) continue;
    const float mn = fmaxf(m, mg);
    const float c1 = __expf(m - mn);
    const float c2 = __expf(mg - mn);
    l = l * c1 + lg * c2;
    a = a * c1 + pg[2 + d] * c2;
    m = mn;
  }
  out[((long long) b * 32 + h) * 128 + d] = (l == 0.0f) ? 0.0f : (a / l);
}
"""



def copy_flat64():
    # element-offset copy between two flat buffers: one block, 256 threads
    return """extern "C" __global__ void copy_flat64(float * __restrict__ dst, long long doff,
    const float * __restrict__ src, long long soff, long long n) {
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];
}
"""


def loop_mixer_64():
    # the l8 body with blockIdx.y = row; r/m are [rows][h]
    return """extern "C" __global__ __launch_bounds__(512) void loop_mixer_64(
    float * __restrict__ r, const float * __restrict__ m,
    const float * __restrict__ norm,
    const float * __restrict__ mix_a, const float * __restrict__ mix_b,
    const float * __restrict__ gamma, const float * __restrict__ gamma_p,
    const float * __restrict__ gamma_r,
    const float * __restrict__ dkap, const float * __restrict__ dkap_p,
    const float * __restrict__ dkap_r,
    long long h, long long rank, float amp, float eps, int rows) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  float * rr = r + (long long) row * h;
  const float * mm = m + (long long) row * h;
  const int tid = threadIdx.x;
  const int nt = (int) blockDim.x;
  __shared__ float sh_mid[32];
  __shared__ float sh_red[32];
  __shared__ float sh_part[512];

  float sm = 0.0f;
  for (long long i = tid; i < h; i += nt) sm += mm[i] * mm[i];
  sm = loop_block_sum(sm, sh_red, tid, nt);
  const float inv_m = 1.0f / sqrtf(sm / (float) h + eps);
  float sr = 0.0f;
  for (long long i = tid; i < h; i += nt) sr += rr[i] * rr[i];
  sr = loop_block_sum(sr, sh_red, tid, nt);
  const float rms_r = sqrtf(sr / (float) h + eps);

  const int prow = tid >> 4;
  const int sub = tid & 15;
  if (prow < rank) {
    float acc = 0.0f;
    for (long long i = sub; i < h; i += 16) acc += mix_a[prow * h + i] * (mm[i] * norm[i] * inv_m);
    sh_part[tid] = acc;
  }
  __syncthreads();
  if (tid < rank) {
    float acc = 0.0f;
    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];
    sh_mid[tid] = acc;
  }
  __syncthreads();

  float dreg[16];
  int dn = 0;
  float sd = 0.0f;
  for (long long i = tid; i < h; i += nt) {
    float acc = 0.0f;
    const float * brow = mix_b + i * rank;
    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];
    dreg[dn++] = acc;
    sd += acc * acc;
  }
  sd = loop_block_sum(sd, sh_red, tid, nt);
  const float rms_d = sqrtf(sd / (float) h + eps);
  const float scale = rms_r / rms_d;

  for (long long i = tid, k = 0; i < h; i += nt, ++k) {
    const float g = tanhf(amp * (gamma[i] + gamma_p[i] + gamma_r[i]));
    const float dk = tanhf(amp * (dkap[i] + dkap_p[i] + dkap_r[i]));
    const float d = dreg[k] * scale;
    rr[i] = rr[i] + dk * rr[i] + g * d;
  }
}
"""


def loop_entry_64():
    # the l8 body with blockIdx.y = row; r/a/m are [rows][h]
    return """extern "C" __global__ __launch_bounds__(512) void loop_entry_64(
    float * __restrict__ r, const float * __restrict__ a, const float * __restrict__ m,
    const float * __restrict__ norm_s, const float * __restrict__ norm_a,
    const float * __restrict__ entry_a, const float * __restrict__ entry_b,
    const float * __restrict__ gs_b, const float * __restrict__ gs_p,
    const float * __restrict__ gs_r,
    const float * __restrict__ gm_b, const float * __restrict__ gm_p,
    const float * __restrict__ gm_r,
    long long h, long long rank, float amp, float eps, int rows) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  float * rr = r + (long long) row * h;
  const float * aa = a + (long long) row * h;
  const float * mm = m + (long long) row * h;
  const int tid = threadIdx.x;
  const int nt = (int) blockDim.x;
  __shared__ float sh_mid[32];
  __shared__ float sh_red[32];
  __shared__ float sh_part[512];

  float sa = 0.0f;
  for (long long i = tid; i < h; i += nt) sa += aa[i] * aa[i];
  sa = loop_block_sum(sa, sh_red, tid, nt);
  const float rms_a = sqrtf(sa / (float) h + eps);
  const float inv_a = 1.0f / rms_a;
  float sm2 = 0.0f;
  for (long long i = tid; i < h; i += nt) sm2 += mm[i] * mm[i];
  sm2 = loop_block_sum(sm2, sh_red, tid, nt);
  const float inv_m = 1.0f / sqrtf(sm2 / (float) h + eps);

  const int prow = tid >> 4;
  const int sub = tid & 15;
  if (prow < rank) {
    const float * wa = entry_a + (long long) prow * (2 * h);
    float acc = 0.0f;
    for (long long i = sub; i < h; i += 16) {
      const float ns = mm[i] * norm_s[i] * inv_m;
      acc += wa[i] * ns;
    }
    for (long long i = sub; i < h; i += 16) {
      const float na = aa[i] * norm_a[i] * inv_a;
      acc += wa[h + i] * na;
    }
    sh_part[tid] = acc;
  }
  __syncthreads();
  if (tid < rank) {
    float acc = 0.0f;
    for (int k = 0; k < 16; ++k) acc += sh_part[tid * 16 + k];
    sh_mid[tid] = acc;
  }
  __syncthreads();

  float dreg[16];
  int dn = 0;
  float sd = 0.0f;
  float sns = 0.0f;
  for (long long i = tid; i < h; i += nt) {
    float acc = 0.0f;
    const float * brow = entry_b + i * rank;
    for (long long j = 0; j < rank; ++j) acc += brow[j] * sh_mid[j];
    dreg[dn++] = acc;
    sd += acc * acc;
    const float ns = mm[i] * norm_s[i] * inv_m;
    sns += ns * ns;
  }
  sd = loop_block_sum(sd, sh_red, tid, nt);
  const float rms_d = sqrtf(sd / (float) h + eps);
  sns = loop_block_sum(sns, sh_red, tid, nt);
  const float rms_ns = sqrtf(sns / (float) h + eps);
  const float s_scale = rms_a / rms_ns;
  const float d_scale = rms_a / rms_d;

  for (long long i = tid, k = 0; i < h; i += nt, ++k) {
    const float gs = tanhf(amp * (gs_b[i] + gs_p[i] + gs_r[i]));
    const float gm = tanhf(amp * (gm_b[i] + gm_p[i] + gm_r[i]));
    const float s_hat = (mm[i] * norm_s[i] * inv_m) * s_scale;
    const float d = dreg[k] * d_scale;
    rr[i] = aa[i] + gs * (s_hat - aa[i]) + gm * d;
  }
}
"""


def res_lora_a3_64():
    # h/x/gate are [rows][n]; h row stride = 3*rank; x row stride = k
    return """extern "C" __global__ void res_lora_a3_64(float * __restrict__ h, const float * __restrict__ x,
    const float * __restrict__ a0, const float * __restrict__ a1,
    const float * __restrict__ a2, const float * __restrict__ gate,
    long long goff, int k, int rank, int rows, long long hrows, long long xrows, long long grows) {
  __shared__ float red[32];
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int slot = blockIdx.x / rank;
  const int i = blockIdx.x - slot * rank;
  const float * a = slot == 0 ? a0 : (slot == 1 ? a1 : a2);
  const float * arow = a + (long long) i * k;
  const float * xr = x + (long long) row * xrows;
  const float * gr = gate + (long long) row * grows;
  float * hr = h + (long long) row * hrows;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += arow[c] * xr[c];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
    const int j = slot * rank + i;
    hr[j] = t * gr[goff + j];
  }
}
"""


def res_lora_b3_64():
    return """extern "C" __global__ void res_lora_b3_64(float * __restrict__ y, const float * __restrict__ h,
    const float * __restrict__ b0, const float * __restrict__ b1,
    const float * __restrict__ b2, int rank, int out0, int out1, int out2,
    long long yoff0, long long yoff1, long long yoff2, int per, float scale,
    int rows, long long yrows, long long hrows) {
  const int row = blockIdx.z;
  if (row >= rows) return;
  const int slot = blockIdx.x / per;
  const int blk = blockIdx.x - slot * per;
  const int out = slot == 0 ? out0 : (slot == 1 ? out1 : out2);
  const float * b = slot == 0 ? b0 : (slot == 1 ? b1 : b2);
  const long long yoff = slot == 0 ? yoff0 : (slot == 1 ? yoff1 : yoff2);
  const float * hs = h + (long long) row * hrows + slot * rank;
  float * yr = y + (long long) row * yrows + yoff;
  const int stride = blockDim.x * per;
  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {
    const float * brow = b + (long long) r * rank;
    float s = 0.0f;
    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];
    yr[r] += scale * s;
  }
}
"""


def res_lora_a2_64():
    return """extern "C" __global__ void res_lora_a2_64(float * __restrict__ h, const float * __restrict__ x,
    const float * __restrict__ a0, const float * __restrict__ a1,
    const float * __restrict__ gate, long long goff, int k, int rank,
    int rows, long long hrows, long long xrows, long long grows) {
  __shared__ float red[32];
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int slot = blockIdx.x / rank;
  const int i = blockIdx.x - slot * rank;
  const float * a = slot == 0 ? a0 : a1;
  const float * arow = a + (long long) i * k;
  const float * xr = x + (long long) row * xrows;
  const float * gr = gate + (long long) row * grows;
  float * hr = h + (long long) row * hrows;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += arow[c] * xr[c];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
    const int j = slot * rank + i;
    hr[j] = t * gr[goff + j];
  }
}
"""


def res_lora_b2_64():
    return """extern "C" __global__ void res_lora_b2_64(float * __restrict__ y0, float * __restrict__ y1,
    const float * __restrict__ h, const float * __restrict__ b0,
    const float * __restrict__ b1, int rank, int out, int per,
    long long yoff, float scale, int rows, long long yrows, long long hrows) {
  const int row = blockIdx.z;
  if (row >= rows) return;
  const int slot = blockIdx.x / per;
  const int blk = blockIdx.x - slot * per;
  float * y = slot == 0 ? y0 : y1;
  const float * b = slot == 0 ? b0 : b1;
  const float * hs = h + (long long) row * hrows + slot * rank;
  float * yr = y + (long long) row * yrows + yoff;
  const int stride = blockDim.x * per;
  for (int r = blk * blockDim.x + threadIdx.x; r < out; r += stride) {
    const float * brow = b + (long long) r * rank;
    float s = 0.0f;
    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];
    yr[r] += scale * s;
  }
}
"""


def res_lora_a_64():
    return """extern "C" __global__ void res_lora_a_64(float * __restrict__ h, const float * __restrict__ x,
    const float * __restrict__ a, const float * __restrict__ gate,
    long long goff, int k, int rank, int rows, long long hrows, long long xrows,
    long long grows) {
  __shared__ float red[32];
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int i = blockIdx.x;
  if (i >= rank) return;
  const float * arow = a + (long long) i * k;
  const float * xr = x + (long long) row * xrows;
  const float * gr = gate + (long long) row * grows;
  float * hr = h + (long long) row * hrows;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < k; c += blockDim.x) acc += arow[c] * xr[c];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
    hr[i] = t * gr[goff + i];
  }
}
"""


def res_lora_b_64():
    return """extern "C" __global__ void res_lora_b_64(float * __restrict__ y, const float * __restrict__ h,
    const float * __restrict__ b, int rank, int out, long long yoff, float scale,
    int rows, long long yrows, long long hrows) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const float * hs = h + (long long) row * hrows;
  float * yr = y + (long long) row * yrows + yoff;
  const int stride = blockDim.x * gridDim.x;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < out; r += stride) {
    const float * brow = b + (long long) r * rank;
    float s = 0.0f;
    for (int i = 0; i < rank; ++i) s += brow[i] * hs[i];
    yr[r] += scale * s;
  }
}
"""

def res_norm_bpr():
    # Block per row (grid (1, rows), rows blocks -- the shipped *64 grid), 256 threads a block
    # (8 warps), 16-byte float4 loads of src and w and stores of dst, one red[8] fold and ONE
    # __syncthreads (the shipped res_norm64 has 1024 threads, 32 warps, 2 barriers and 4-byte
    # scalar loads; the warp-per-row U32 twin lost at 64 rows because it launched 16 blocks).
    # Sum order: per-thread f32 sum over its strided float4 elements, warp shfl tree, then
    # red[0..7] folded in warp order -- the same shape as the shipped tree, smaller.
    return """extern "C" __global__ void res_norm_bpr(const float * __restrict__ src, const float * __restrict__ w,
    float * __restrict__ dst, long long woff, long long n, long long rows, float eps) {
  __shared__ float red[8];
  __shared__ float total;
  const int row = blockIdx.y;
  if (row >= (int) rows) return;
  const float * s = src + (long long) row * n;
  float * d = dst + (long long) row * n;
  const float * wp = (w == 0) ? 0 : (w + woff);
  const int tid = threadIdx.x;
  const long long nv = n >> 2;
  const float4 * sv = (const float4 *) s;
  const float4 * wv = (const float4 *) wp;
  float4 * dv = (float4 *) d;
  float sumsq = 0.0f;
  for (long long i = tid; i < nv; i += blockDim.x) {
    const float4 v = sv[i];
    sumsq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  for (long long i = (nv << 2) + tid; i < n; i += blockDim.x) sumsq += s[i] * s[i];
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) red[warp] = sumsq;
  __syncthreads();
  if (tid == 0) {
    float t = 0.0f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];
    total = t;
  }
  __syncthreads();
  const float inv = rsqrtf(total / (float) n + eps);
  for (long long i = tid; i < nv; i += blockDim.x) {
    float4 v = sv[i];
    if (wp != 0) { const float4 g = wv[i]; v.x *= g.x; v.y *= g.y; v.z *= g.z; v.w *= g.w; }
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    dv[i] = v;
  }
  for (long long i = (nv << 2) + tid; i < n; i += blockDim.x) {
    d[i] = s[i] * inv * (wp == 0 ? 1.0f : wp[i]);
  }
}
"""


def elem_add_bpr():
    # The shipped grid (32, rows) x 256 threads, 16-byte float4: keeps the card fill (2048
    # blocks at 64 rows) and widens the scalar 4-byte loop to float4 (2.6 loads a thread).
    return """extern "C" __global__ void elem_add_bpr(float * __restrict__ x, const float * __restrict__ y,
    long long n, long long rows) {
  const int row = blockIdx.y;
  if (row >= (int) rows) return;
  float * xr = x + (long long) row * n;
  const float * yr = y + (long long) row * n;
  const long long nv = n >> 2;
  float4 * xv = (float4 *) xr;
  const float4 * yv = (const float4 *) yr;
  const int stride = blockDim.x * gridDim.x;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < nv; i += stride) {
    const float4 b = yv[i];
    float4 a = xv[i];
    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    xv[i] = a;
  }
  for (long long i = (nv << 2) + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    xr[i] += yr[i];
}
"""


def elem_silu_bpr():
    # The shipped grid (64, rows) x 256 threads, 16-byte float4: dst = silu(g) * u.
    return """extern "C" __global__ void elem_silu_bpr(const float * __restrict__ g, const float * __restrict__ u,
    float * __restrict__ dst, long long n, long long rows) {
  const int row = blockIdx.y;
  if (row >= (int) rows) return;
  const float * gr = g + (long long) row * n;
  const float * ur = u + (long long) row * n;
  float * dr = dst + (long long) row * n;
  const long long nv = n >> 2;
  const float4 * gv = (const float4 *) gr;
  const float4 * uv = (const float4 *) ur;
  float4 * dv = (float4 *) dr;
  const int stride = blockDim.x * gridDim.x;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < nv; i += stride) {
    const float4 a = gv[i];
    const float4 b = uv[i];
    float4 r;
    r.x = (a.x / (1.0f + __expf(-a.x))) * b.x;
    r.y = (a.y / (1.0f + __expf(-a.y))) * b.y;
    r.z = (a.z / (1.0f + __expf(-a.z))) * b.z;
    r.w = (a.w / (1.0f + __expf(-a.w))) * b.w;
    dv[i] = r;
  }
  for (long long i = (nv << 2) + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = gr[i];
    dr[i] = (v / (1.0f + __expf(-v))) * ur[i];
  }
}
"""


def res_gate_bpr():
    # The shipped grid (32, rows) x 256 threads, float4: out *= sigmoid(src[goff + i]).
    return """extern "C" __global__ void res_gate_bpr(float * __restrict__ out, const float * __restrict__ src,
    long long goff, long long n, long long qrows, long long rows) {
  const int row = blockIdx.y;
  if (row >= (int) rows) return;
  float * o = out + (long long) row * n;
  const float * s = src + (long long) row * qrows + goff;
  const long long nv = n >> 2;
  float4 * ov = (float4 *) o;
  const float4 * sv = (const float4 *) s;
  const int stride = blockDim.x * gridDim.x;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < nv; i += stride) {
    const float4 g = sv[i];
    float4 a = ov[i];
    a.x *= 1.0f / (1.0f + __expf(-g.x));
    a.y *= 1.0f / (1.0f + __expf(-g.y));
    a.z *= 1.0f / (1.0f + __expf(-g.z));
    a.w *= 1.0f / (1.0f + __expf(-g.w));
    ov[i] = a;
  }
  for (long long i = (nv << 2) + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    o[i] = o[i] * (1.0f / (1.0f + __expf(-s[i])));
}
"""


def res_copy_bpr():
    # The shipped grid (32, rows) x 256 threads, float4: dst[doff + i] = src[soff + i].
    # n = 256 (KV_ROWS): 64 float4 a row, 2 a thread with the 32-blocks-a-row grid.
    return """extern "C" __global__ void res_copy_bpr(float * __restrict__ dst, long long doff,
    const float * __restrict__ src, long long soff, long long n, long long drows,
    long long srows, long long rows) {
  const int row = blockIdx.y;
  if (row >= (int) rows) return;
  float * d = dst + (long long) row * drows + doff;
  const float * s = src + (long long) row * srows + soff;
  const long long nv = n >> 2;
  float4 * dv = (float4 *) d;
  const float4 * sv = (const float4 *) s;
  const int stride = blockDim.x * gridDim.x;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < nv; i += stride) dv[i] = sv[i];
  for (long long i = (nv << 2) + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    d[i] = s[i];
}
"""


KERNELS = [
    ("res_norm64", res_norm64),
    ("elem_add64", elem_add64),
    ("elem_silu64", elem_silu64),
    ("res_gate64", res_gate64),
    ("res_copy64", res_copy64),
    ("res_qk64", res_qk64),
    ("res_norm_bpr", res_norm_bpr),
    ("elem_add_bpr", elem_add_bpr),
    ("elem_silu_bpr", elem_silu_bpr),
    ("res_gate_bpr", res_gate_bpr),
    ("res_copy_bpr", res_copy_bpr),
    ("kv_put_b64", kv_put_b64),
    ("kv_snap_b64", kv_snap_b64),
    ("kv_attn_combine_p64b", kv_attn_combine_p64b),
    ("copy_flat64", copy_flat64),
    ("loop_mixer_64", loop_mixer_64),
    ("loop_entry_64", loop_entry_64),
    ("res_lora_a3_64", res_lora_a3_64),
    ("res_lora_b3_64", res_lora_b3_64),
    ("res_lora_a2_64", res_lora_a2_64),
    ("res_lora_b2_64", res_lora_b2_64),
    ("res_lora_a_64", res_lora_a_64),
    ("res_lora_b_64", res_lora_b_64),
]


def to_c_literal(text):
    out = []
    out.append('static const char * BI_CHUNK64_SRC =')
    for line in text.splitlines(True):
        esc = (line.replace("\\", "\\\\").replace('"', '\\"')
                   .replace("\n", "\\n"))
        out.append('    "%s"' % esc)
    out.append('    ;')
    out.append('')
    return "\n".join(out)


def emit_all():
    body = HEADER
    for name, fn in KERNELS:
        body += "\n" + fn()
    return body


def apply(path):
    src = open(path).read()
    marker = "static const char * BI_CHUNK64_SRC ="
    start = src.find(marker)
    body = emit_all()
    lit = to_c_literal(body)
    if start >= 0:
        end = src.find(";", src.find('    "', src.rfind('BI_CHUNK64_SRC'))) + 2
        # replace from marker to the next 'static ' after it
        nxt = src.find("\nstatic ", start + len(marker))
        src = src[:start] + lit + src[nxt:]
    else:
        anchor = "static const char * BI_ATTN_H32_SRC ="
        idx = src.find(anchor)
        if idx < 0:
            raise SystemExit("anchor BI_ATTN_H32_SRC not found")
        src = src[:idx] + lit + src[idx:]
    # register the part in the source table
    old = "BI_P64_SRC, BI_ATTN_COMBINE_SRC, BI_ATTN_H32_SRC, 0};"
    new = "BI_P64_SRC, BI_ATTN_COMBINE_SRC, BI_ATTN_H32_SRC, BI_CHUNK64_SRC, 0};"
    if old in src:
        src = src.replace(old, new)
    open(path, "w").write(src)
    print("spliced %d kernels, %d bytes" % (len(KERNELS), len(lit)))


if __name__ == "__main__":
    if "--apply" in sys.argv:
        path = [a for a in sys.argv[1:] if a != "--apply"][0]
        apply(path)
    else:
        sys.stdout.write(emit_all())
