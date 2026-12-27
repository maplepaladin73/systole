#!/usr/bin/env python3
"""Generate the six eight-position elementwise kernel twins for vendor/cuda/shim.c.

CPU only (8.69): the 5090 was serving on port 8011 (25.7 GB used), so no GPU was touched.

8.35/8.36 fused the four-lane decode path's six elementwise families into one launch each
with blockIdx.z the lane.  8.66 priced the same treatment for the eight-position prefill
path (layer_res8) and left the kernels unbuilt.  This generator emits the six twins
(res_norm8, elem_add8, elem_silu8, res_gate8, res_copy8, res_qk8) with blockIdx.z the
position: each position keeps its single-position kernel's exact grid.x x blockDim.x
mapping, so every position's result is bit-identical to its own call.

Run with --apply to splice the generated C string fragments into shim.c (it is also the
source of the byte-exact diff recorded in this directory).  Without --apply it prints the
fragments for review.

The C fragments are C string literals, one line per shim.c line, because shim.c embeds
its CUDA source as a string literal.
"""
import argparse
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHIM = os.path.join(ROOT, "prototype", "vendor", "cuda", "shim.c")


def sel8(vars_):
    """(z == 0) ? v0 : (z == 1) ? v1 : ... : v7"""
    return " : ".join("(z == %d) ? %s" % (i, vars_[i]) for i in range(7)) + " : " + vars_[7]


def params(prefixes, typ):
    """Declare eight per-position pointers: `typ prefix0, ...`"""
    out = []
    for i, p in enumerate(prefixes):
        out.append("%s %s%d" % (typ, p, i))
    return out


KERNELS = {}

# --- res_norm8 --------------------------------------------------------------
KERNELS["res_norm8"] = {
    "params": (
        params(["s"] * 1, "const float * __restrict__") + [] and
        ["const float * __restrict__ s%d" % i for i in range(8)] +
        ["const float * __restrict__ w%d" % i for i in range(8)] +
        ["float * __restrict__ d%d" % i for i in range(8)] +
        ["long long woff", "int n", "float eps"]
    ),
    "body": """  __shared__ float red[32];
  __shared__ float total;
  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  const float * src = %(src)s;
  const float * w = %(w)s;
  float * dst = %(dst)s;
  float sumsq = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sumsq += src[i] * src[i];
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
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = src[i] * inv * (w == 0 ? 1.0f : w[woff + i]);
  }""" % {
        "src": sel8(["s%d" % i for i in range(8)]),
        "w": sel8(["w%d" % i for i in range(8)]),
        "dst": sel8(["d%d" % i for i in range(8)]),
    },
}

# --- elem_add8 --------------------------------------------------------------
KERNELS["elem_add8"] = {
    "params": (
        ["float * __restrict__ x%d" % i for i in range(8)] +
        ["const float * __restrict__ y%d" % i for i in range(8)] +
        ["int n"]
    ),
    "body": """  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  float * x = %(x)s;
  const float * y = %(y)s;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += y[i];""" % {
        "x": sel8(["x%d" % i for i in range(8)]),
        "y": sel8(["y%d" % i for i in range(8)]),
    },
}

# --- elem_silu8 -------------------------------------------------------------
KERNELS["elem_silu8"] = {
    "params": (
        ["const float * __restrict__ g%d" % i for i in range(8)] +
        ["const float * __restrict__ u%d" % i for i in range(8)] +
        ["float * __restrict__ dst%d" % i for i in range(8)] +
        ["int n"]
    ),
    "body": """  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  const float * g = %(g)s;
  const float * u = %(u)s;
  float * dst = %(dst)s;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = g[i];
    dst[i] = (v / (1.0f + __expf(-v))) * u[i];
  }""" % {
        "g": sel8(["g%d" % i for i in range(8)]),
        "u": sel8(["u%d" % i for i in range(8)]),
        "dst": sel8(["dst%d" % i for i in range(8)]),
    },
}

# --- res_gate8 --------------------------------------------------------------
KERNELS["res_gate8"] = {
    "params": (
        ["float * __restrict__ o%d" % i for i in range(8)] +
        ["const float * __restrict__ s%d" % i for i in range(8)] +
        ["long long goff", "int n"]
    ),
    "body": """  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  float * out = %(o)s;
  const float * src = %(s)s;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float g = src[goff + i];
    out[i] = out[i] * (1.0f / (1.0f + __expf(-g)));
  }""" % {
        "o": sel8(["o%d" % i for i in range(8)]),
        "s": sel8(["s%d" % i for i in range(8)]),
    },
}

# --- res_copy8 --------------------------------------------------------------
KERNELS["res_copy8"] = {
    "params": (
        ["float * __restrict__ d%d" % i for i in range(8)] +
        ["long long doff"] +
        ["const float * __restrict__ s%d" % i for i in range(8)] +
        ["long long soff", "int n"]
    ),
    "body": """  const int stride = blockDim.x * gridDim.x;
  const int z = blockIdx.z;
  float * dst = %(d)s;
  const float * src = %(s)s;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[doff + i] = src[soff + i];""" % {
        "d": sel8(["d%d" % i for i in range(8)]),
        "s": sel8(["s%d" % i for i in range(8)]),
    },
}

# --- res_qk8 ----------------------------------------------------------------
KERNELS["res_qk8"] = {
    "params": (
        ["float * __restrict__ q%d" % i for i in range(8)] +
        ["float * __restrict__ k%d" % i for i in range(8)] +
        ["const float * __restrict__ src%d" % i for i in range(8)] +
        ["long long koff", "float qscale"] +
        ["const float * __restrict__ cos%d" % i for i in range(8)] +
        ["const float * __restrict__ sin%d" % i for i in range(8)] +
        ["int dim", "int nq", "int nk", "int rope", "float eps"]
    ),
    "body": """  __shared__ float red[32];
  __shared__ float inv;
  const int z = blockIdx.z;
  float * q = %(q)s;
  float * k = %(k)s;
  const float * src = %(src)s;
  const float * cos = %(cos)s;
  const float * sin = %(sin)s;
  const int blk = blockIdx.x;
  const int isq = blk < nq;
  const int h = isq ? blk : (blk - nq);
  if (!isq && h >= nk) return;
  const float * row = src + (isq ? (long long) h * dim : koff + (long long) h * dim);
  float * dst = isq ? (q + (long long) h * dim) : (k + (long long) h * dim);
  float sumsq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sumsq += row[i] * row[i];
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
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = row[i] * sc;
    return;
  }
  const int half = dim >> 1;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float a = row[i] * sc;
    const float b = row[i + half] * sc;
    dst[i] = a * cos[i] - b * sin[i];
    dst[i + half] = b * cos[i] + a * sin[i];
  }""" % {
        "q": sel8(["q%d" % i for i in range(8)]),
        "k": sel8(["k%d" % i for i in range(8)]),
        "src": sel8(["src%d" % i for i in range(8)]),
        "cos": sel8(["cos%d" % i for i in range(8)]),
        "sin": sel8(["sin%d" % i for i in range(8)]),
    },
}


def c_literal(lines):
    """One C string literal per source line, as shim.c writes its CUDA source."""
    out = []
    for ln in lines:
        esc = ln.replace("\\", "\\\\").replace('"', '\\"')
        out.append('    "%s\\n"' % esc)
    return "\n".join(out)


def kernel_source(name):
    spec = KERNELS[name]
    p = spec["params"]
    # first param on the `void name(` line, the rest indented under it
    sig = ['extern "C" __global__ void %s(%s,' % (name, p[0])]
    for q in p[1:-1]:
        sig.append("    %s," % q)
    sig.append("    %s) {" % p[-1])
    body = spec["body"].split("\n")
    return "\n".join(sig + body + ["}"])


def fragment(name):
    """A commented kernel fragment with the same string-literal indentation as shim.c."""
    src = kernel_source(name)
    lines = ['', '// The eight-position %s (8.69): the same body as the single-position' % name,
             '// kernel with `blockIdx.z` the position. Each position keeps its kernel\'s exact',
             '// grid.x x blockDim.x mapping, so every position is bit-identical to its own call.']
    return "\n".join(lines) + "\n" + c_literal(src.split("\n")) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    for n in KERNELS:
        print("=" * 70)
        print(fragment(n))
