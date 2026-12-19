#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
using B = __nv_bfloat16;
using U = unsigned long long;
__device__ float scale(unsigned char x) {
  __nv_fp8_e4m3 s;
  s.__x = x;
  return float(s);
}
__device__ float2 pair(U a, int i) {
  return __half22float2(
      __half2(__nv_cvt_fp4x2_to_halfraw2(a >> (8 * i), __NV_E2M1)));
}
// Each lane consumes one 16-element scale group. The global scale is
// common to every group in a row and applied after the warp reduction.
template <int K, int M = 1>
__global__ void mv(B *out, const B *x, const U *w, const unsigned char *s,
                   const float *g) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float sum[M] = {};
#pragma unroll(M == 1 ? 4 : 1)
  for (int j = lane; j < K / 16; j += 32) {
    int p = row * (K / 16) + j;
    U a = w[p];
    float dot[M] = {};
    uint4 raw[M][2];
#pragma unroll
    for (int r = 0; r < M; ++r) {
      auto src = reinterpret_cast<const uint4 *>(x + r * K + j * 16);
      raw[r][0] = src[0];
      raw[r][1] = src[1];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float2 v = pair(a, i);
#pragma unroll
      for (int r = 0; r < M; ++r) {
        float2 b = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162 *>(raw[r])[i]);
        dot[r] += v.x * b.x + v.y * b.y;
      }
    }
#pragma unroll
    for (int r = 0; r < M; ++r)
      sum[r] += dot[r] * scale(s[p]);
  }
#pragma unroll
  for (int r = 0; r < M; ++r) {
    for (int d = 16; d; d /= 2)
      sum[r] += __shfl_down_sync(0xffffffff, sum[r], d);
    if (!lane)
      out[row + r * gridDim.x * 4] = sum[r] * g[row];
  }
}
__global__ void unpack(B *out, const U *w, const unsigned char *s,
                       const float *g, int groups) {
  int p = blockIdx.x * 128 + threadIdx.x;
  float m = scale(s[p]) * g[p / groups];
  U a = w[p];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float2 v = pair(a, i);
    ((__nv_bfloat162 *)out)[8 * p + i] =
        __floats2bfloat162_rn(v.x * m, v.y * m);
  }
}
// Quantize FFN activations. Write scales in cuBLASLt's 128x4 tiled layout.
template<bool MMA = false>
__global__ void quant(const B *x, U *w, unsigned char *s, B *fake, float gs,
                      int groups, int size) {
  int p = blockIdx.x * 128 + threadIdx.x;
  if (p >= size)
    return;
  // Two aligned vector loads per NVFP4 group instead of 16 strided loads.
  const auto *src = reinterpret_cast<const uint4 *>(x);
  uint4 raw[2] = {src[2 * p], src[2 * p + 1]};
  float a[16], m = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    a[i] = float(reinterpret_cast<const B *>(raw)[i]);
    m = fmaxf(m, fabsf(a[i]));
  }
  __nv_fp8_e4m3 sf(m / (6.f * gs));
  float f = float(sf) * gs, inv = f > 0 ? 1.f / f : 0;
  int r = p / groups, c = p % groups;
  if constexpr (MMA) {
    s[(c / 4 * 16 + (r % 8) * 2 + r / 8) * 4 + c % 4] = sf.__x;
  } else if (s)
    s[(r / 128) * 128 * groups + c / 4 * 512 + (r % 32) * 16 +
      (r % 128) / 32 * 4 + c % 4] = sf.__x;
  U bits = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    unsigned char v = __nv_cvt_float2_to_fp4x2(
        make_float2(a[2 * i] * inv, a[2 * i + 1] * inv), __NV_E2M1,
        cudaRoundNearest);
    bits |= U(v) << (8 * i);
    if (fake) {
      float2 t = pair(v, 0);
      ((__nv_bfloat162 *)fake)[8 * p + i] =
          __floats2bfloat162_rn(t.x * f, t.y * f);
    }
  }
  if constexpr (MMA) {
    // Pack a 16x64 activation tile in the same lane order as weights.
    int lane = (r % 8) * 4 + (c % 2) * 2;
    int dst = (c / 4 * 32 + lane) * 4 + (c % 4) / 2 * 2 + r / 8;
    reinterpret_cast<unsigned *>(w)[dst] = unsigned(bits);
    reinterpret_cast<unsigned *>(w)[dst + 4] = unsigned(bits >> 32);
  } else if (w) {
    w[p] = bits;
  }
}
extern "C" void linear(cudaStream_t stream, B *out, B *x, U *w,
                       unsigned char *s, float *g, int n, int k) {
  if (!x)
    unpack<<<n * k / 2048, 128, 0, stream>>>(out, w, s, g, k / 16);
  else if (k == 6656)
    mv<6656><<<n / 4, 128, 0, stream>>>(out, x, w, s, g);
  else if (k == 4096)
    mv<4096><<<n / 4, 128, 0, stream>>>(out, x, w, s, g);
  else
    mv<19968><<<n / 4, 128, 0, stream>>>(out, x, w, s, g);
}
extern "C" void pack(cudaStream_t stream, B *x, U *w, unsigned char *s, B *fake,
                     float gs, int m, int k) {
  quant<false><<<(m * k / 16 + 127) / 128, 128, 0, stream>>>(x, w, s, fake, gs, k / 16,
                                                      m * k / 16);
}

// Verify a short continuation while sharing the packed weight reads.
extern "C" void verify4(cudaStream_t stream, B *out, B *x, U *w,
                        unsigned char *s, float *g, int n, int k) {
  if (k == 6656)
    mv<6656, 4><<<n / 4, 128, 0, stream>>>(out, x, w, s, g);
  else
    mv<4096, 4><<<n / 4, 128, 0, stream>>>(out, x, w, s, g);
}
extern "C" void verify8(cudaStream_t stream, B *out, B *x, U *w,
                        unsigned char *s, float *g, int n, int k) {
  if (k == 6656)
    mv<6656, 8><<<n / 4, 128, 0, stream>>>(out, x, w, s, g);
  else
    mv<4096, 8><<<n / 4, 128, 0, stream>>>(out, x, w, s, g);
}

// A 4-bit value times its E4M3 group scale is exactly representable in BF16.
// Keep the common global scale outside the FP32 accumulation.
using B2 = __nv_bfloat162;
__device__ unsigned convert(U bits, int i, B2 s) {
  B2 b = __hmul2(B2(__nv_cvt_fp4x2_to_bf162raw(bits >> (8 * i), __NV_E2M1)), s);
  return reinterpret_cast<unsigned &>(b);
}

// Each warp reads a tile of 16 outputs by 64 input channels. Each lane
// owns two packed groups, in rows eight apart. The same permutation of
// the K axis on both operands allows vector loads with no shuffles.
// The second 8-token fragment reuses dequantized weights and uses the
// same accumulation order as the first (including for a one-token step).
template <int K, int M, int WARPS = 8>
__global__ void project(B *__restrict__ out, const B *__restrict__ x,
                        const uint4 *__restrict__ w, const unsigned short *__restrict__ s,
                        const float *__restrict__ g, int n) {
  int lane = threadIdx.x % 32, col = lane % 4, r = lane / 4;
  int warp = threadIdx.x / 32;
  int row = blockIdx.x * 16;
  constexpr int T = M / 8;
  float4 a[T] = {};
#pragma unroll 4
  for (int j = warp; j < K / 64; j += WARPS) {
    int off = (blockIdx.x * (K / 64) + j) * 32 + lane;
    uint4 wt = w[off];
    unsigned sh = s[off];
    B2 su = __float2bfloat162_rn(scale(sh));
    B2 sv = __float2bfloat162_rn(scale(sh >> 8));
    U u = ((U *)&wt)[0], v = ((U *)&wt)[1];
    uint4 raw[T][2];
#pragma unroll
    for (int i = 0; i < T; i++) {
      const uint4 *src = reinterpret_cast<const uint4 *>(
          x + (r + 8 * i) * K + j * 64 + col * 16);
      raw[i][0] = src[0];
      raw[i][1] = src[1];
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
      unsigned u0 = convert(u, t, su);
      unsigned v0 = convert(v, t, sv);
      unsigned u1 = convert(u, t + 4, su);
      unsigned v1 = convert(v, t + 4, sv);
#pragma unroll
      for (int i = 0; i < T; i++) {
        unsigned l = ((unsigned *)raw[i])[t], h = ((unsigned *)raw[i])[t + 4];
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(a[i].x), "+f"(a[i].y), "+f"(a[i].z), "+f"(a[i].w)
            : "r"(u0), "r"(v0), "r"(u1), "r"(v1), "r"(l), "r"(h));
      }
    }
  }
  __shared__ float4 partial[T][WARPS * 32];
#pragma unroll
  for (int i = 0; i < T; i++)
    partial[i][threadIdx.x] = a[i];
  __syncthreads();
  if (warp) return;
  float f = g[row];
#pragma unroll
  for (int i = 0; i < T; i++) {
#pragma unroll
    for (int t = 1; t < WARPS; t++) {
      float4 b = partial[i][t * 32 + lane];
      a[i].x += b.x;
      a[i].y += b.y;
      a[i].z += b.z;
      a[i].w += b.w;
    }
    auto dst = out + row + r + (i * 8 + 2 * col) * n;
    dst[0] = a[i].x * f;
    dst[n] = a[i].y * f;
    dst[8] = a[i].z * f;
    dst[n + 8] = a[i].w * f;
  }
}

extern "C" void project_fp4(cudaStream_t stream, B *out, B *x, uint4 *w,
                            unsigned short *s, float *g, int n, int k, int m) {
  if (k == 6656) {
    if (m <= 8)
      project<6656, 8><<<n / 16, 256, 0, stream>>>(out, x, w, s, g, n);
    else
      project<6656, 16><<<n / 16, 256, 0, stream>>>(out, x, w, s, g, n);
  } else if (k == 33280) {
    if (m <= 8)
      project<33280, 8><<<n / 16, 256, 0, stream>>>(out, x, w, s, g, n);
    else
      project<33280, 16><<<n / 16, 256, 0, stream>>>(out, x, w, s, g, n);
  } else if (k == 4096) {
    if (m <= 8)
      project<4096, 8><<<n / 16, 256, 0, stream>>>(out, x, w, s, g, n);
    else
      project<4096, 16><<<n / 16, 256, 0, stream>>>(out, x, w, s, g, n);
  }
}

// Select the 15 prefixes with largest cumulative log-probability in the
// DFlash2 lattice. Each lane keeps one candidate per expanded parent.
// Scores are non-positive, so expanding the best frontier node always
// visits the parent before its children. Paths are logical -> physical
// KV indices and, like the node ids, are valid for every shorter prefix
// of the tree. No model state is committed by this kernel.
__global__ void best_prefixes(const float *edges, const long *candidates,
                              const long *anchor, long *ids, long *parents,
                              int *paths, long *depths) {
  constexpr int N = 16;
  int lane = threadIdx.x;
  float pending[N];
  __shared__ int path[N][N];
  int depth = 0, previous = 0;
  float score = 0;
  if (!lane) {
    ids[0] = anchor[0];
    parents[0] = -1;
    depths[0] = 0;
  }
  paths[lane] = path[0][lane] = lane ? -1 : 0;
#pragma unroll
  for (int i = 1; i < N; ++i) {
    // A non-finite draft score must not lead to an invalid warp ballot
    // or an out-of-bounds path, even for a corrupted proposal.
    float edge = edges[(depth * N + previous) * N + lane];
    pending[i - 1] = score + (isfinite(edge) ? fmaxf(edge, -1.e6f) : -1.e6f);
    float best = pending[0];
    int parent = 0;
#pragma unroll
    for (int j = 1; j < i; ++j) {
      if (pending[j] > best) {
        best = pending[j];
        parent = j;
      }
    }
    score = best;
#pragma unroll
    for (int d = N / 2; d; d /= 2)
      score = fmaxf(score, __shfl_xor_sync(0xffff, score, d, N));
    previous = __ffs(__ballot_sync(0xffff, best == score)) - 1;
    parent = __shfl_sync(0xffff, parent, previous, N);
#pragma unroll
    for (int j = 0; j < i; ++j)
      if (j == parent && lane == previous) pending[j] = -INFINITY;
    __syncwarp(0xffff);
    int predecessor = path[parent][lane];
    // All valid entries precede the first -1. The newest entry is
    // the physical row of the parent itself.
    depth = __popc(__ballot_sync(0xffff, predecessor >= 0));
    int entry = lane == depth ? i : predecessor;
    paths[i * N + lane] = path[i][lane] = entry;
    if (!lane) {
      depths[i] = depth;
      parents[i] = parent;
      ids[i] = candidates[(depth - 1) * N + previous];
    }
  }
}

extern "C" void build_tree(cudaStream_t stream, float *edges, long *candidates,
                           long *anchor, long *ids, long *parents, int *paths,
                           long *depths) {
  best_prefixes<<<1, 16, 0, stream>>>(edges, candidates, anchor, ids, parents, paths, depths);
}

// One block copies up to 16 rows for one pair of KV heads. Stage the
// entire gather in registers before overwriting any old cache location.
__global__ void compact(uint4 **all, const int *path, int start, int base,
                        int count) {
  int col = threadIdx.x % 32, t = threadIdx.x / 32;
  int bank = blockIdx.x;
  uint4 *buf = all[bank];
  int prefix = start, stride = 32;
  bool ring = bank >= 52 * 2;
  if (ring)
    stride = 128;
  else if ((bank / 2) % 4 != 3)
    prefix -= base;
  int src = prefix + path[t], dst = prefix + t;
  if (ring) {
    src &= 4095;
    dst &= 4095;
  }
  uint4 value;
  if (t < count) value = buf[src * stride + col];
  __syncthreads();
  if (t < count) buf[dst * stride + col] = value;
}

extern "C" void commit_path(cudaStream_t stream, uint4 **all, const int *path,
                            int start, int base, int count, int banks) {
  compact<<<banks, 512, 0, stream>>>(all, path, start, base, count);
}

// Decode-only NVFP4 FFN. A warp loads one 16x64 weight tile and a
// 16x64 activation tile directly in MMA register order. Four K stripes
// allow even the narrower down projection to occupy the full GPU.
__device__ __forceinline__ void fp4_mma(float4 &x, uint4 a, unsigned b0,
                                          unsigned b1, unsigned sa, unsigned sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
      "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(x.x), "+f"(x.y), "+f"(x.z), "+f"(x.w)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

template<int K, int W = 4>
__global__ void ffn(B *__restrict__ out, const uint4 *__restrict__ x,
                    const unsigned *__restrict__ xs, const uint4 *__restrict__ w,
                    const unsigned *__restrict__ ws, float alpha, int n) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int r = lane / 4, c = lane % 4;
  int tile = blockIdx.x;
  float4 acc[2] = {};
#pragma unroll 8
  for (int j = warp; j < K / 64; j += W) {
    int wi = tile * (K / 64) + j;
    uint4 a = w[wi * 32 + lane];
    unsigned sa = ws[wi * 16 + r * 2 + c % 2];
    uint4 b = x[j * 32 + lane];
    unsigned sb = xs[j * 16 + r * 2];
    unsigned sd = xs[j * 16 + r * 2 + 1];
    fp4_mma(acc[0], a, b.x, b.z, sa, sb);
    fp4_mma(acc[1], a, b.y, b.w, sa, sd);
  }
  __shared__ float4 sm[2][32 * W];
  sm[0][threadIdx.x] = acc[0];
  sm[1][threadIdx.x] = acc[1];
  __syncthreads();
  if (warp) return;
#pragma unroll
  for (int t = 0; t < 2; t++) {
#pragma unroll
    for (int i = 1; i < W; i++) {
      float4 v = sm[t][i * 32 + lane];
      acc[t].x += v.x;
      acc[t].y += v.y;
      acc[t].z += v.z;
      acc[t].w += v.w;
    }
    auto dst = out + (2 * c + 8 * t) * n + 16 * tile + r;
    dst[0] = acc[t].x * alpha;
    dst[8] = acc[t].z * alpha;
    dst[n] = acc[t].y * alpha;
    dst[8 + n] = acc[t].w * alpha;
  }
}

extern "C" void ffn_fp4(cudaStream_t stream, B *out, B *input, uint4 *x,
                        unsigned *xs, uint4 *w, unsigned *ws, float scale,
                        float alpha, int m, int n, int k) {
  int groups = m * k / 16;
  quant<true><<<(groups + 127) / 128, 128, 0, stream>>>(
      input, (U *)x, (unsigned char *)xs, nullptr, scale, k / 16, groups);
  if (k == 6656)
    ffn<6656><<<n / 16, 128, 0, stream>>>(out, x, xs, w, ws, alpha, n);
  else
    ffn<19968><<<n / 16, 128, 0, stream>>>(out, x, xs, w, ws, alpha, n);
}

// Match the reference reduction tree: four adjacent BF16 values per
// thread, 128 threads, 13 passes for a 6656-wide row. The normalized
// projection is rounded before residual addition.
__device__ __forceinline__ float warp_sum(float total) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    total += __shfl_xor_sync(0xffffffff, total, d);
  return total;
}

template<bool ADD>
__global__ void residual_rms(uint2 *__restrict__ out, const uint2 *__restrict__ x,
                             const uint2 *__restrict__ gamma,
                             const uint2 *__restrict__ residual, float eps) {
  constexpr int passes = 13, threads = 128;
  int t = threadIdx.x;
  int base = blockIdx.x * passes * threads + t;
  __shared__ float partial[4];
  uint2 values[passes];
  float ss = 0;
#pragma unroll
  for (int j = 0; j < passes; j++) {
    values[j] = x[base + j * threads];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float v = float(reinterpret_cast<B *>(&values[j])[k]);
      ss += v * v;
    }
  }
  ss = warp_sum(ss);
  if (!(t % 32)) partial[t / 32] = ss;
  __syncthreads();
  ss = (partial[0] + partial[2]) + (partial[1] + partial[3]);
  float inv = rsqrtf(ss / 6656.f + eps);
#pragma unroll
  for (int j = 0; j < passes; j++) {
    int at = base + j * threads;
    uint2 g = gamma[t + j * threads], dst;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float v = float(reinterpret_cast<B *>(&values[j])[k]);
      float w = float(reinterpret_cast<B *>(&g)[k]);
      reinterpret_cast<B *>(&dst)[k] = v * inv * w;
    }
    if constexpr (ADD) {
      uint2 skip = residual[at];
#pragma unroll
      for (int k = 0; k < 2; k++)
        reinterpret_cast<B2 *>(&dst)[k] = __hadd2(
            reinterpret_cast<B2 *>(&dst)[k], reinterpret_cast<B2 *>(&skip)[k]);
    }
    out[at] = dst;
  }
}

extern "C" void rms(cudaStream_t stream, uint2 *out, uint2 *x, uint2 *w,
                    uint2 *residual, float eps, int m) {
  if (residual)
    residual_rms<true><<<m, 128, 0, stream>>>(out, x, w, residual, eps);
  else
    residual_rms<false><<<m, 128, 0, stream>>>(out, x, w, nullptr, eps);
}

// One warp per normalized Q or K head. Two K warps also scatter V.
// The rotation is deliberately separate FP32 mul/add after BF16 RMS.
template<bool LOCAL>
__global__ void write_heads(uint2 *__restrict__ q, const uint2 *__restrict__ z,
                            uint2 *__restrict__ k, uint2 *__restrict__ v,
                            const long *pos, const float4 *cos, const float4 *sin) {
  int lane = threadIdx.x % 32;
  int h = (blockIdx.x * 2 + threadIdx.x / 32) % 34;
  int row = (blockIdx.x * 2 + threadIdx.x / 32) / 34;
  int src = (row * 68 + h) * 32 + lane;
  uint2 raw = z[src];
  float x[4], ss = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = float(reinterpret_cast<B *>(&raw)[i]);
    ss += x[i] * x[i];
  }
  float inv = rsqrtf(warp_sum(ss) * (1.f / 128) + 1e-5f);
  uint2 dst;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    reinterpret_cast<B *>(&dst)[i] = x[i] * inv;
  if constexpr (LOCAL) {
    float4 c = cos[row * 16 + lane % 16], s = sin[row * 16 + lane % 16];
    uint2 pair = make_uint2(__shfl_xor_sync(0xffffffff, dst.x, 16),
                            __shfl_xor_sync(0xffffffff, dst.y, 16));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float r = float(reinterpret_cast<B *>(&dst)[i]);
      float t = float(reinterpret_cast<B *>(&pair)[i]);
      float a = __fmul_rn(r, reinterpret_cast<float *>(&c)[i]);
      float b = __fmul_rn(t, reinterpret_cast<float *>(&s)[i]);
      reinterpret_cast<B *>(&dst)[i] = lane < 16 ? a - b : a + b;
    }
  }
  if (h < 32) {
    q[(row * 32 + h) * 32 + lane] = dst;
  } else {
    int at = (pos[row] * 2 + h - 32) * 32 + lane;
    k[at] = dst;
    v[at] = z[src + 2 * 32];
  }
}

extern "C" void qkv(cudaStream_t stream, uint2 *q, uint2 *z, uint2 *k, uint2 *v,
                    long *pos, float4 *cos, float4 *sin, int m, int local) {
  if (local)
    write_heads<true><<<m * 17, 64, 0, stream>>>(q, z, k, v, pos, cos, sin);
  else
    write_heads<false><<<m * 17, 64, 0, stream>>>(q, z, k, v, pos, cos, sin);
}
