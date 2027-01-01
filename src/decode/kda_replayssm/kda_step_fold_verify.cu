/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "kda_step_fold.h"
#include <hggc_bf16.h>
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
#include <hggc_mma.h>
#include <cmath>
#include <type_traits>
#define DEV __device__ __forceinline__
namespace pla::kda_mtp::step {
namespace {
using BF = __ppu_bfloat16;
constexpr int K=64,V=128;
constexpr float L2_EPS=1e-6f;
__device__ __forceinline__ float ppu_sigmoid(float x) {
#if defined(__HGGC_ARCH__)
  return __ppu_sgmdf(x);
#else
  return 1.0f / (1.0f + __expf(-x));
#endif
}
__device__ __forceinline__ float ppu_silu(float x) { return x * ppu_sigmoid(x); }

// A finite A_log may overflow expf. The mathematical product is still zero
// when the gate sum is zero; avoid forming inf * 0 before the sigmoid.
__device__ __forceinline__ float gate_product(float exp_a, float gate_sum) {
  return gate_sum == 0.f ? 0.f : exp_a * gate_sum;
}
__device__ __forceinline__ float bfly_add(float x, int width) {
  for (int off = width >> 1; off >= 1; off >>= 1)
    x += __shfl_xor_sync(__activemask(), x, off, 32);
  return x;
}
__device__ __forceinline__ float onorm_value(const OnormArgs& onorm, long tok,
                                             long channel, int v, float o) {
  const float gate = PLA_BF162FLOAT(
      static_cast<const BF*>(onorm.gate)[tok * onorm.gate_stride + channel]);
  return o * onorm.weight[v] * ppu_sigmoid(gate);
}
// Butterfly transpose-reduce. On entry each lane holds N partials; every level
// keeps one half of the live values, adds in the partner lane's copy of that
// half and hands it the other half, so after log2(W) levels value g of a lane
// holds the W-lane group sum of index g + (N/W) * (lane % W). N values cost
// N - N/W shuffles instead of the N * log2(W) of one butterfly per value.
template <int N, int O>
__device__ __forceinline__ void transpose_step(float* v, int lane) {
  if constexpr (O >= 1) {
    const bool upper = (lane & O) != 0;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
      const float send = upper ? v[i] : v[i + N / 2];
      const float keep = upper ? v[i + N / 2] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O, 32);
    }
    transpose_step<N / 2, O / 2>(v, lane);
  }
}

// Sums each of the N values over aligned W-lane groups and passes every sum to
// emit(index, sum) on exactly one lane of its group, using whichever of the
// transpose-reduce and the per-value butterfly needs fewer shuffles.
template <int N, int W, typename Emit>
__device__ __forceinline__ void group_sums(const float (&in)[N], int lane, Emit emit) {
  constexpr int LOG = W >= 32 ? 5 : W >= 16 ? 4 : W >= 8 ? 3 : W >= 4 ? 2 : W >= 2 ? 1 : 0;
  constexpr int PAD = (N + W - 1) / W * W;
  if constexpr (PAD - PAD / W < N * LOG) {
    float v[PAD];
#pragma unroll
    for (int i = 0; i < PAD; ++i) v[i] = i < N ? in[i < N ? i : 0] : 0.f;
    transpose_step<PAD, W / 2>(v, lane);
#pragma unroll
    for (int g = 0; g < PAD / W; ++g) {
      const int idx = g + (PAD / W) * (lane % W);
      if (idx < N) emit(idx, v[g]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const float s = bfly_add(in[i], W);
      if (lane % W == 0) emit(i, s);
    }
  }
}

template <int STEPS>
struct VerifySteps {
  static constexpr int KK_OFF = 2 * STEPS;                         // [0,S) |q|^2, [S,2S) |k|^2
  static constexpr int KQ_OFF = KK_OFF + STEPS * (STEPS - 1) / 2;  // L[t][p], p < t
  static constexpr int SUMS = KQ_OFF + STEPS * (STEPS + 1) / 2;    // R[t][p], p <= t
  static constexpr int BETA_OFF = SUMS;
  static constexpr int TOTAL = BETA_OFF + STEPS;
  __host__ __device__ static constexpr int kk(int t, int p) {
    return KK_OFF + t * (t - 1) / 2 + p;
  }
  __host__ __device__ static constexpr int kq(int t, int p) {
    return KQ_OFF + t * (t + 1) / 2 + p;
  }
};

// Normal heads accumulate accepted updates in FP32 for either H dtype.
struct __align__(128) FoldFP32 {
  float d[8][V], k[8][K], decay[K];
};
// Match each lane's four contiguous FP32 values to two K8 fragments.
template<class StateT>
DEV int projection_column(int k) {
  // The 16-byte state load contains eight BF16 or four FP32 channels.
  if constexpr (std::is_same_v<StateT, BF>)
    return (2*(k/32) + (k/4)%2)*16 + (k%4)*4 + (k/8)%4;
  return (k / 16) * 16 + (k % 4) * 4 + (k / 4) % 4;
}

template<int S> struct __align__(128) Projection {
  // Only repair builds need beta*V beyond the 2*S solved columns.
  float qw[kNativeNumericalProtection && 4*S > 16 ? 4*S : 16][K];
  float retained[S];
  DEV float* beta_v(int t, int v) { return &qw[2*S + 2*t + v/K][v%K]; }

  float abs_sum[2*S][2];  // L1 norm of each half of the Qeff and W vectors.
};

// Precompute the K suffix products for the accepted prefix only.
DEV void prep(FoldFP32& p, const State& b, long base, int a, int c) {
  float suffix = 1.f;
#pragma unroll
  for (int t = 7; t >= 0; --t) {
    if (t < a) {
      const long off = (base + t) * K + c;
      reinterpret_cast<float2*>(p.d[t])[c] = reinterpret_cast<const float2*>(b.d)[off];
      p.k[t][c] = b.key[off] * suffix;
      suffix *= __expf(b.log_g[off]);
    }
  }
  p.decay[c] = suffix;
}

// hgcc --use_fast_math may assume finite operands in floating comparisons.
DEV bool nonfinite(float x) {
  return (__float_as_uint(x) & 0x7fffffffu) >= 0x7f800000u;
}

DEV float4 unpack_state(uint2 raw) {
  __ppu_bfloat162 pairs[2];
  __builtin_memcpy(pairs, &raw, sizeof(raw));
  const float2 xy = PLA_BF1622FLOAT2(pairs[0]);
  const float2 zw = PLA_BF1622FLOAT2(pairs[1]);
  return make_float4(xy.x, xy.y, zw.x, zw.y);
}

DEV uint2 pack_state(float4 h) {
  const __ppu_bfloat162 pairs[2] = {PLA_FLOAT22BF162_RN(make_float2(h.x, h.y)),
                                   PLA_FLOAT22BF162_RN(make_float2(h.z, h.w))};
  uint2 raw;
  __builtin_memcpy(&raw, pairs, sizeof(raw));
  return raw;
}

// Four adjacent lanes cover a K=64 row. A thread holds 4 V rows,
// each with four float4 fragments, through Fold and both projections.
template<class StateT>
struct StateRows {
  static constexpr bool bf16 = std::is_same_v<StateT, BF>;
  static constexpr int Lanes = 4;
  // A 16-byte transaction carries two float4 fragments for BF16 H.
  static constexpr int Pack = 16 / (4 * sizeof(StateT));
  DEV static int column(int lane, int j) {
    return ((j / Pack * Lanes + lane) * Pack + j % Pack) * 4;
  }
  static constexpr int Stride = 128 / Lanes;
  static constexpr int Rows = V / Stride;
  static constexpr int Parts = K / (4 * Lanes);
  using Fragment = std::conditional_t<bf16, uint2, float4>;
  Fragment x[Rows][Parts];

  // Overlap half the FP32 checkpoint load with the triangular solve.
  // BF16 fits in half as many transactions and loads after the solve.
  static constexpr int PrefetchRows = bf16 ? 0 : 2;
  using Vec = std::conditional_t<bf16, uint4, float4>;
  template<int Begin, int End>
  DEV void load(const StateT* state) {
    static_assert(0 <= Begin && Begin <= End && End <= Rows);
    const int row = threadIdx.x / Lanes, lane = threadIdx.x % Lanes;
    auto* ptr = reinterpret_cast<const Vec*>(state) + row * (K / (4 * Pack)) + lane;
#pragma unroll
    for (int r = Begin; r < End; ++r) {
#pragma unroll
      for (int j = 0; j < Parts; j += Pack) {
        const Vec raw = ptr[r * Stride * (K / (4 * Pack)) + j / Pack * Lanes];
        if constexpr (bf16) {
          x[r][j] = make_uint2(raw.x, raw.y);
          x[r][j + 1] = make_uint2(raw.z, raw.w);
        } else {
          x[r][j] = raw;
        }
      }
    }
  }

  template<int First = 0>
  DEV void load_and_fold(StateT* state, const FoldFP32& hist, int a) {
    const int row = threadIdx.x / Lanes, lane = threadIdx.x % Lanes;
    auto* ptr = reinterpret_cast<Vec*>(state) + row * (K / (4 * Pack)) + lane;
    load<First, Rows>(state);
    if (!a) return;
    float4 h[Rows][Parts];

#pragma unroll
    for (int j = 0; j < Parts; ++j) {
      const float4 decay = state_load4(hist.decay + column(lane, j));
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        if constexpr (bf16) h[r][j] = unpack_state(x[r][j]);
        else h[r][j] = x[r][j];
        h[r][j].x *= decay.x;
        h[r][j].y *= decay.y;
        h[r][j].z *= decay.z;
        h[r][j].w *= decay.w;
      }
    }
    // The previous window can be longer than the current one.
#pragma unroll 1
    for (int t = 0; t < a; ++t) {
#pragma unroll
      for (int j = 0; j < Parts; ++j) {
        const float4 k = state_load4(hist.k[t] + column(lane, j));
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          const float d = hist.d[t][row + r * Stride];
          h[r][j].x = fmaf(d, k.x, h[r][j].x);
          h[r][j].y = fmaf(d, k.y, h[r][j].y);
          h[r][j].z = fmaf(d, k.z, h[r][j].z);
          h[r][j].w = fmaf(d, k.w, h[r][j].w);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int j = 0; j < Parts; j += Pack) {
        Vec* dst = ptr + r * Stride * (K / (4 * Pack)) + j / Pack * Lanes;
        if constexpr (bf16) {
          // MMA and the stored checkpoint consume the same rounded bits.
          const uint2 first = pack_state(h[r][j]);
          const uint2 second = pack_state(h[r][j + 1]);
          x[r][j] = first;
          x[r][j + 1] = second;
          __stcg(dst, make_uint4(first.x, first.y, second.x, second.y));
        } else {
          x[r][j] = h[r][j];
          __stcg(dst, x[r][j]);
        }
      }
    }
  }
};

template<int S> struct __align__(128) Front {
  float bias[S][V];
};
template<int S> struct __align__(128) Solved {
  float U[S][128];
};

struct PreciseStep {
  double inv_q[8], inv_k[8], beta[8], decay[8][K];
};
static_assert(sizeof(PreciseStep) <= sizeof(FoldFP32));

template<int S> struct __align__(128) Packed {
  union {
    FoldFP32 hist;
    PreciseStep precise;
  };
  Projection<S> coeff;
  Solved<S> sol;
};

// Warps 2 and 3 write pairs of unmodified BF16 values while warps 0 and 1
// compute the convolution. Each lane owns one Q or K pair and one V pair.
template<int S>
DEV void save_window(const Verify& in, int H, int record, int scratch, int bos) {
  const int pitch = H * (2 * K + V);
  const int p = threadIdx.x - 64, h = blockIdx.x;
  const auto* conv = static_cast<const BF*>(in.conv) + (long)record * 3 * pitch;
  const auto* input_qk = static_cast<const BF*>(in.x) + (long)bos * in.xs;
  const auto* input_v = static_cast<const BF*>(in.xv) + (long)bos * in.xvs;
  auto* window = static_cast<BF*>(in.win) + (long)scratch * in.ws;
  const int qk_ch = (p / 32) * H * K + h * K + (p % 32) * 2;
  const int v_ch = h * V + p * 2;
  const int offset[2] = {qk_ch, 2 * H * K + v_ch};
  const BF* src_ptr[2] = {input_qk + qk_ch, input_v + v_ch};
  const long src_stride[2] = {in.xs, in.xvs};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int ch = offset[i];
    const BF* in_p = src_ptr[i];
    const long in_s = src_stride[i];
    uint32_t x0 = *reinterpret_cast<const uint32_t*>(conv + pitch + ch);
    uint32_t x1 = *reinterpret_cast<const uint32_t*>(conv + 2 * pitch + ch);
#pragma unroll
    for (int t = 0; t < S; ++t) {
      const uint32_t x2 = *reinterpret_cast<const uint32_t*>(in_p + t * in_s);
      auto* dst = window + t * in.wt + ch;
      // Sliding windows overlap by two rows. Write those rows only once.
      if (t == 0 || in.wt != pitch) {
        __stcg(reinterpret_cast<uint32_t*>(dst), x0);
        __stcg(reinterpret_cast<uint32_t*>(dst + pitch), x1);
      }
      __stcg(reinterpret_cast<uint32_t*>(dst + 2 * pitch), x2);
      x0 = x1;
      x1 = x2;
    }
  }
}

// A finite checkpoint may give |D| > FLT_MAX even if D*K and H' fit.
// For those entries scale by 2^-8 and swap the words. A rounded high
// word dominates its rounding error, so the order uniquely tags the scale.
// K=64, T<=8: the initial row norm and eight unit-norm updates bound
// |D| by (sqrt(K)+T)*FLT_MAX for finite V and non-positive log gates.
DEV float2 encode_delta(double d) {
  const bool wide = ::fabs(d) > 0x1.fffffep127;
  const double x = wide ? d * 0x1p-8 : d;
  const float hi = float(x), lo = float(x - double(hi));
  return wide ? make_float2(lo, hi) : make_float2(hi, lo);
}

DEV double decode_delta(float hi, float lo) {
  const double d = double(hi) + double(lo);
  return fabsf(lo) > fabsf(hi) ? d * 0x1p8 : d;
}

// Both halves describe the same window. Only a scaled D reverses word order.
// A repaired head must consume both before the next VERIFY reuses the slots.
template<class StateT>
DEV void fold_precise(const State& s, StateT* state, long base, int a, int lane, int stride) {
  const long low = base + s.length / 2;
#pragma unroll 1
  for (int i = lane; i < V * K; i += stride) {
    const int v = i / K, c = i % K;
    double x = float(state[i]);
#pragma unroll 1
    for (int t = 0; t < a; ++t) {
      const double d = decode_delta(s.d[(base+t)*V+v], s.d[(low+t)*V+v]);
      const double k = double(s.key[(base+t)*K+c]) + s.key[(low+t)*K+c];
      x = x * ::exp(double(s.log_g[(base+t)*K+c])) + d * k;
    }
    state[i] = StateT(float(x));
  }
}

// The tag is outside the active gate range and valid only for published rows.
DEV long repair_tag(const State& s, long base) {
  return (base + s.length / 2) * K;
}

// Warps 0 and 1 prepare the current window. Warps 2 and 3 read
// previous records before the first barrier allows in-place updates.
template<int S, class StateT>
DEV int front(const Verify& in, int H, int L, int record, int scratch, int bos,
              Front<S>& f, Packed<S>& work, StateRows<StateT>& rows,
              StateT* state, int& repair) {
  using Layout = VerifySteps<S>;
  const long z=H*64L;
  const BF *x_q=static_cast<const BF*>(in.x), *x_k=x_q+z, *x_v=static_cast<const BF*>(in.xv);
  const auto w_q=in.w, w_k=in.w+z*4, w_v=in.w+z*8;
  const BF *cs_q=static_cast<const BF*>(in.conv), *cs_k=cs_q+z, *cs_v=cs_q+2*z;
  const BF *g_in=static_cast<const BF*>(in.gate), *beta_in=static_cast<const BF*>(in.beta);
  const auto a_log=in.al,dt_bias=in.dt;
  const float scale=.125f, lower_bound=in.lower_bound;
  auto &value_bias=f.bias;
  __shared__ float partial[2][Layout::SUMS], total[Layout::TOTAL];
  float q[S],k[S],d[S],log_g[S]; float2 v[S];
  const int tid=threadIdx.x,lane=tid&31, warp=tid>>5;
  const long stripe = in.xs;
  const int h=blockIdx.x;
  const long base=((long)record*H+h)*L;
  const long rec_off=base*K+tid;
  __shared__ int remaining;
  if constexpr (kNativeNumericalProtection) {
    // An RMS gain above 2^20 can expose a lost coordinate directly.
    if (!tid) repair = in.norm && in.eps < 0x1p-40f ? -1 : 0;
  }
  if (tid >= 64) {
    // A live VERIFY row owns its record. Read the pending length while
    // the other warps convolve, then clear it after the first CTA barrier.
    const int n = in.state.pending[long(record)*H+h];
    const int a = unsigned(n) <= 8 && n <= L/2 ? n : 0;
    const bool precise = kNativeNumericalProtection && a != 0 &&
                         in.state.log_g[repair_tag(in.state, base)] == 1.f;
    if (tid == 64) remaining = precise ? 0 : a;
    if (precise) fold_precise(in.state, state, base, a, tid - 64, 64);
    else if (a) prep(work.hist, in.state, base, a, tid - 64);
    save_window<S>(in, H, record, scratch, bos);
  } else {
    using Pair = __ppu_bfloat162;
    const int kc = h * K + tid, vc = 2 * kc, pitch = H * (2 * K + V);
    const auto load_pair = [](const BF* p) {
      return PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(p));
    };
    const float4 wq = reinterpret_cast<const float4*>(w_q)[kc];
    const float4 wk = reinterpret_cast<const float4*>(w_k)[kc];
    const float4 w0 = reinterpret_cast<const float4*>(w_v)[vc];
    const float4 w1 = reinterpret_cast<const float4*>(w_v)[vc + 1];
    const float bias = dt_bias[kc], alpha = __expf(a_log[h]);
    // Apply the request offset once. Token strides are in BF16 elements.
    const auto input = [bos](const BF* ptr, long step) {
      return ptr + (long)bos * step;
    };
    x_q = input(x_q, stripe);
    x_k = input(x_k, stripe);
    x_v = input(x_v, in.xvs);
    g_in = input(g_in, in.gs);
    const long history = (long)record * 3 * pitch;
    float cq[3], ck[3];
    float2 cv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      cq[j] = PLA_BF162FLOAT(cs_q[history + j * pitch + kc]);
      ck[j] = PLA_BF162FLOAT(cs_k[history + j * pitch + kc]);
      cv[j] = load_pair(cs_v + history + j * pitch + vc);
    }
    const auto conv = [](float x, float a, float b, float c, float4 w) {
      float y = x * w.w;
      y += a * w.x;
      y += b * w.y;
      y += c * w.z;
      return ppu_silu(y);
    };
#pragma unroll
    for (int t = 0; t < S; ++t) {
      const float qa = PLA_BF162FLOAT(x_q[t * stripe + kc]);
      const float ka = PLA_BF162FLOAT(x_k[t * stripe + kc]);
      const float2 va = load_pair(x_v + t * in.xvs + vc);
      const float g = PLA_BF162FLOAT(g_in[t * in.gs + kc]);
      float product = gate_product(alpha, g + bias);
      if constexpr (kNativeNumericalProtection) {
        if (nonfinite(alpha)) {
          const double sum = double(g) + double(bias);
          product = sum == 0. ? 0.f : float(::exp(double(a_log[h])) * sum);
        }
      }
      const float gate = lower_bound * ppu_sigmoid(product);
      d[t] = __expf(gate);
      q[t] = conv(qa, cq[0], cq[1], cq[2], wq);
      k[t] = conv(ka, ck[0], ck[1], ck[2], wk);
      v[t] = make_float2(conv(va.x, cv[0].x, cv[1].x, cv[2].x, w0),
                         conv(va.y, cv[0].y, cv[1].y, cv[2].y, w1));
      cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = qa;
      ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ka;
      cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = va;
      // The first CTA barrier protects the previous step's in-place log gates.
      log_g[t]=gate;
    }
    if (tid < S) {
      const float beta = ppu_sigmoid(PLA_BF162FLOAT(beta_in[(long)(bos + tid) * in.bs + h]));
      total[Layout::BETA_OFF + tid] = beta;
    }

    // One warp reduction suffices when norms and both triangles fit.
    // Otherwise reduce norms first to limit live registers for long windows.
    constexpr bool joint = Layout::SUMS <= 32;
    constexpr int first = joint ? 0 : 2*S;
    float norms[2*S], terms[Layout::SUMS - first];
#pragma unroll
    for (int t = 0; t < S; ++t) {
      norms[t] = q[t] * q[t];
      norms[S+t] = k[t] * k[t];
    }
    if constexpr (joint) {
#pragma unroll
      for (int i = 0; i < 2*S; ++i) terms[i] = norms[i];
    } else {
      group_sums<2*S, 32>(norms, lane, [&](int i, float x) { partial[warp][i] = x; });
    }
#pragma unroll
    for (int t = 0; t < S; ++t) {
      float decay = 1.f;
#pragma unroll
      for (int p = t; p >= 0; --p) {
        if (p < t) decay *= d[p + 1];
        const float kd = k[p] * decay;
        if (p < t) terms[Layout::kk(t, p) - first] = kd * k[t];
        terms[Layout::kq(t, p) - first] = kd * q[t];
      }
    }
    group_sums<Layout::SUMS - first, 32>(terms, lane, [&](int i, float x) {
      partial[warp][i + first] = x;
    });
  }
  __syncthreads();
  if (tid<64) {
#pragma unroll
    for(int t=0;t<S;++t) in.state.log_g[rec_off+t*K]=log_g[t];
  }
  rows.template load<0, StateRows<StateT>::PrefetchRows>(state);
  // Assign one entry per lane, keeping whole warps active for the shuffles.
  static_assert(Layout::SUMS <= 128);
  if (warp * 32 < Layout::SUMS) {
    const float inv = lane < 2 * S ? rsqrtf(partial[0][lane] + partial[1][lane] + L2_EPS)
                                       * (lane < S ? scale : 1.f) : 0.f;
    const bool is_q = tid >= Layout::KQ_OFF;
    const int i = tid - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
    const int row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) +
                    (i >= 21) + (i >= 28);
    const int col = i < 0 ? 0 : i - row * (row + 1) / 2;
    const float kp = __shfl_sync(0xffffffffu, inv, (S + col) & 31, 32);
    const float qt = __shfl_sync(0xffffffffu, inv, is_q ? row : S + row + 1, 32);
    if (tid < Layout::SUMS) {
      const float sum = partial[0][tid] + partial[1][tid];
      total[tid] = tid < 2 * S ? inv : sum * kp * qt;
      if constexpr (kNativeNumericalProtection) {
        // Check the unnormalized sum too: rsqrt(+inf) is a finite zero.
        bool unstable = nonfinite(sum);
        // An isolated update can nearly erase H in the key direction
        // even if no current query or later key observes that direction.
        if (tid >= S && tid < 2 * S) {
          const float update = total[Layout::BETA_OFF + tid - S] * (sum * inv * inv);
          work.coeff.retained[tid - S] = sum > 0.f ? 1.f - update : 0.f;
          unstable |= update >= 1.f - 0x1p-10f;
          // When the regularizer is below 1/16 of FP32 relative epsilon,
          // a rounded unit key can erase a residual even for dense Q and
          // substantial decay. Only request inspection, not FP64 yet.
          if (sum * 0x1p-27f >= L2_EPS) atomicCAS(&repair, 0, -1);
        }
        // Nearly parallel pairs can already be ill-conditioned before solving.
        if (tid >= Layout::KK_OFF) {
          const float corr = fabsf(total[tid]) * (is_q ? 1.f / scale : 1.f);
          unstable |= corr * total[Layout::BETA_OFF + col] >= 1.f - 0x1p-10f;
        }
        if (unstable) atomicExch(&repair, 1);
      }
    }
  }
  __syncthreads();
  if(tid<64){
    // Once the triangles are complete k and v can hold the solved updates.
    float coeff_norm[2 * S];
    bool collapsed = false, inspect = false;
    float cum = 1.f;
#pragma unroll
    for (int t = 0; t < S; ++t) {
      if constexpr (kNativeNumericalProtection) {
        // A weakly damped or unobserved update can lose one state
        // coordinate without affecting either projection in this step.
        inspect |= k[t] != 0.f && (q[t] == 0.f || d[t] >= 1.f - 0x1p-20f);
      }
      cum *= d[t];
      const float wk = cum * k[t] * total[S + t];
      float uk = wk;
      float2 uv = v[t];
#pragma unroll
      for (int p = 0; p < t; ++p) {
        const float l = total[Layout::kk(t, p)];
        uk = fmaf(-l, k[p], uk);
        uv.x = fmaf(-l, v[p].x, uv.x);
        uv.y = fmaf(-l, v[p].y, uv.y);
      }
      const float beta = total[Layout::BETA_OFF + t];
      in.state.key[rec_off+t*K]=k[t]*total[S+t];
      if constexpr (kNativeNumericalProtection) {
        *reinterpret_cast<float2*>(work.coeff.beta_v(t, 2 * tid)) =
            make_float2(beta * v[t].x, beta * v[t].y);
      }
      k[t] = uk * beta;
      v[t] = make_float2(uv.x * beta, uv.y * beta);
      const float wq = cum * q[t] * total[t];
      float pq = wq;
      float2 pv = make_float2(0.f, 0.f);
#pragma unroll
      for (int p = 0; p <= t; ++p) {
        const float r = total[Layout::kq(t, p)];
        pq = fmaf(-r, k[p], pq);
        pv.x = fmaf(r, v[p].x, pv.x);
        pv.y = fmaf(r, v[p].y, pv.y);
      }
      if constexpr (kNativeNumericalProtection) {
        // One update is covered by the pair test. For multiple updates, flag
        // a nonzero half-vector whose solved coefficients have collapsed.
        const auto lost = [](float before, float after) {
          const unsigned live = __ballot_sync(0xffffffffu, fabsf(after) > 0x1p-10f * fabsf(before));
          return !live && before != 0.f;
        };
        if (t >= 1) collapsed |= lost(wq, pq);
        if (t >= 2) collapsed |= lost(wk, uk);
      }
      reinterpret_cast<float2*>(work.sol.U[t])[tid]=v[t];
      // Each K8 MMA consumes two columns from each of four lanes. A
      // 16-byte BF16 load holds twice as many columns as its FP32 peer.
      const int col = projection_column<StateT>(tid);
      work.coeff.qw[2*t][col] = pq;
      work.coeff.qw[2*t+1][col] = k[t];
      if constexpr (kNativeNumericalProtection && std::is_same_v<StateT, float>) {
        coeff_norm[t] = fabsf(pq);
        coeff_norm[S + t] = fabsf(k[t]);
      }
      reinterpret_cast<float2*>(value_bias[t])[tid] = pv;
    }
    if constexpr (kNativeNumericalProtection) {
      // Keep the state contribution when a product of gates would underflow.
      // The same repair tag protects the subsequent accepted-prefix Fold.
      if (collapsed || cum < 0x1p-115f) atomicExch(&repair, 1);
      else if (inspect) atomicCAS(&repair, 0, -1);  // Never downgrade a full repair.
    }
    constexpr int used = kNativeNumericalProtection ? 4 * S : 2 * S;
#pragma unroll
    for (int t = used; t < 16; ++t) work.coeff.qw[t][tid] = 0.f;
    if constexpr (kNativeNumericalProtection && std::is_same_v<StateT, float>) {
      group_sums<2 * S, 32>(coeff_norm, lane, [&](int t, float sum) {
        work.coeff.abs_sum[t][warp] = sum;
      });
    }
  }
  return remaining;
}

// FP32 can round 1 - beta * ||K_normalized||^2 to zero before projecting H.
// For an ill-conditioned request/head, keep the small residual by evaluating
// the equivalent recurrence in FP64 after Fold, using the original Q/K/V.
template<int S, class StateT>
DEV void precise_verify(const Verify& in, int bos, int record, long base, const StateT* checkpoint,
                        Front<S>& f, Packed<S>& work) {
  using Tile = StateRows<float>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  auto& raw = work.coeff.qw;
  const int head = blockIdx.x;
  const int channels = in.state.heads * (2*K + V);
  const auto* x_qk = static_cast<const BF*>(in.x) + long(bos) * in.xs;
  const auto* x_v = static_cast<const BF*>(in.xv) + long(bos) * in.xvs;
  const auto* conv = static_cast<const BF*>(in.conv) + long(record) * 3 * channels;
  // Re-read only on the exceptional path. Solving and projecting may already
  // have overwritten every working copy of Q/K/V.
  for (int c = tid; c < 2*K + V; c += blockDim.x) {
    const int ch = c < 2*K ? ((c / K) * in.state.heads + head) * K + c % K
                           : 2 * in.state.heads * K + head * V + c - 2*K;
    const float4 w = reinterpret_cast<const float4*>(in.w)[ch];
    float u0 = PLA_BF162FLOAT(conv[ch]);
    float u1 = PLA_BF162FLOAT(conv[channels + ch]);
    float u2 = PLA_BF162FLOAT(conv[2 * channels + ch]);
#pragma unroll 1
    for (int t = 0; t < S; ++t) {
      const float u3 = c < 2*K
          ? PLA_BF162FLOAT(x_qk[t * in.xs + ch])
          : PLA_BF162FLOAT(x_v[t * in.xvs + head * V + c - 2*K]);
      const float y = ppu_silu(u3*w.w + u0*w.x + u1*w.y + u2*w.z);
      if (c < 2*K) raw[(c / K) * S + t][c % K] = y;
      else work.sol.U[t][c - 2*K] = y;
      u0 = u1; u1 = u2; u2 = u3;
    }
  }
  __syncthreads();
  const long low = base + long(in.state.length / 2) * K;
  // The Fold scratch is free after rows.load_and_fold() and the CTA barrier.
  auto& p = work.precise;
#pragma unroll 1
  for (int t = warp; t < S; t += 4) {
    double qq = 0., kk = 0.;
#pragma unroll
    for (int c = lane; c < K; c += 32) {
      const double q = raw[t][c], k = raw[S+t][c];
      qq += q * q;
      kk += k * k;
      p.decay[t][c] = ::exp(double(in.state.log_g[base + t*K + c]));
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) {
      qq += __shfl_xor_sync(__activemask(), qq, i, 32);
      kk += __shfl_xor_sync(__activemask(), kk, i, 32);
    }
    const double ik = ::rsqrt(kk + 1.e-6);
    if (!lane) {
      const auto* beta = static_cast<const BF*>(in.beta);
      const double b = PLA_BF162FLOAT(beta[long(bos+t) * in.bs + blockIdx.x]);
      // The denominator is in [1,2]. Refine a float reciprocal without
      // pulling a general double-division slow path into the main kernel.
      const double e = ::exp(-::fabs(b));
      double inv = 1.f / float(1. + e);
      inv *= 2. - (1. + e) * inv;
      inv *= 2. - (1. + e) * inv;
      p.beta[t] = b < 0. ? e * inv : inv;
      p.inv_q[t] = 0.125 * ::rsqrt(qq + 1.e-6);
      p.inv_k[t] = ik;
    }
#pragma unroll
    for (int c = lane; c < K; c += 32) {
      const double key = raw[S+t][c] * ik;
      in.state.key[base + t*K + c] = float(key);
      in.state.key[low + t*K + c] = float(key - double(float(key)));
    }
  }
  __syncthreads();

  // Reread just one folded row at a time on this exceptional path. This
  // keeps the full FP32 tile out of the FP64 recurrence's live registers.
  // Four lanes own a V row. Keep H and D in double across tokens. Split
  // each D and normalized K into two FP32 words for the next Fold.
  constexpr int W = Tile::Lanes;
  const int part = lane % W;
#pragma unroll 1
  for (int r = 0; r < Tile::Rows; ++r) {
    const int v = tid / W + r * Tile::Stride;
    double h[Tile::Parts][4];
#pragma unroll
    for (int j = 0; j < Tile::Parts; ++j) {
      const auto* ptr = checkpoint + v * K + Tile::column(part, j);
      float4 x;
      if constexpr (std::is_same_v<StateT, BF>)
        x = unpack_state(*reinterpret_cast<const uint2*>(ptr));
      else x = *reinterpret_cast<const float4*>(ptr);
      h[j][0] = x.x; h[j][1] = x.y; h[j][2] = x.z; h[j][3] = x.w;
    }
#pragma unroll 1
    for (int t = 0; t < S; ++t) {
      double hk = 0.;
#pragma unroll
      for (int j = 0; j < Tile::Parts; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c = Tile::column(part, j) + i;
          h[j][i] *= p.decay[t][c];
          hk += h[j][i] * raw[S+t][c];
        }
      }
#pragma unroll
      for (int i = W / 2; i; i >>= 1)
        hk += __shfl_xor_sync(0xffffffffu, hk, i, 32);
      const double d = p.beta[t] * (work.sol.U[t][v] - hk * p.inv_k[t]);
      double hq = 0.;
#pragma unroll
      for (int j = 0; j < Tile::Parts; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c = Tile::column(part, j) + i;
          h[j][i] += (d * p.inv_k[t]) * raw[S+t][c];
          hq += h[j][i] * raw[t][c];
        }
      }
#pragma unroll
      for (int i = W / 2; i; i >>= 1)
        hq += __shfl_xor_sync(0xffffffffu, hq, i, 32);
      __syncwarp();  // Finish all V reads before reusing its slot for D.
      if (!part) {
        const float2 encoded = encode_delta(d);
        work.sol.U[t][v] = encoded.x;
        in.state.d[2 * low + t*V + v] = encoded.y;
        f.bias[t][v] = float(hq * p.inv_q[t]);
      }
    }
  }
}

// All lanes of the warp own one output row. A finite FP32 row may
// overflow when squared. Keep its scale and product wide until normalized.
DEV float4 normalize_row(float4 o, float eps) {
  const float sum = bfly_add(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w, 32);
  if (!kNativeNumericalProtection || !nonfinite(sum)) {
    const float inv = rsqrtf(sum * (1.f / V) + eps);
    return make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
  }
  double sq = double(o.x)*o.x + double(o.y)*o.y + double(o.z)*o.z + double(o.w)*o.w;
#pragma unroll
  for (int i = 16; i; i >>= 1) sq += __shfl_xor_sync(__activemask(), sq, i, 32);
  const double inv = ::rsqrt(sq * (1. / V) + eps);
  return make_float4(float(o.x * inv), float(o.y * inv), float(o.z * inv), float(o.w * inv));
}

template<int S>
DEV void finish(const Verify &in,int H,int h,int bos,Front<S>& f,int norm){
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  auto out=static_cast<BF*>(in.o);
  auto &result=f.bias;
  const int vc=h*128+tid*2;
  const auto store_pair = [](BF* p,float2 v){
    *reinterpret_cast<__ppu_bfloat162*>(p)=PLA_FLOAT22BF162_RN(v);
  };
  if(norm) {
    OnormArgs onorm{in.norm,in.nw,nullptr,in.ns,in.eps};
    const int i = lane * 4, ch = h * V + i;
#pragma unroll
    for (int t = warp; t < S; t += 4) {
      const long tok = bos + t;
      const float4 o = normalize_row(reinterpret_cast<const float4*>(result[t])[lane], onorm.eps);
      BF* dst = out + tok * H * V + ch;
      store_pair(dst, make_float2(onorm_value(onorm, tok, ch, i, o.x),
                                  onorm_value(onorm, tok, ch + 1, i + 1, o.y)));
      store_pair(dst + 2, make_float2(onorm_value(onorm, tok, ch + 2, i + 2, o.z),
                                      onorm_value(onorm, tok, ch + 3, i + 3, o.w)));
    }
  } else if(tid<64) {
#pragma unroll
    for (int t = 0; t < S; ++t)
      store_pair(out + (long)(bos + t) * H * V + vc, reinterpret_cast<const float2*>(result[t])[tid]);
  }
}

// Measure the residual in output units. D lacks the 1/sqrt(K) query
// scale. As for O, use 16 FP32 epsilons with an absolute floor so tiny
// terms alone do not force a full recurrence.
DEV float cancellation(float result, float bias, float term) {
  return fmaf(-0x1p19f, fabsf(result), fabsf(bias) + fabsf(term));
}

// beta * H_t k_t = beta * v_t - (1 - beta * ||k_t||^2) * d_t.
// This direction is observable by future queries even if all current Q vanish.
template<int S>
DEV float state_risk(Projection<S>& p, int t, int v, float d) {
  const float a = *p.beta_v(t, v);
  // Near cancellation |a| is half the combined magnitude to first order.
  const float residual = fmaf(-p.retained[t], d, a);
  // Keep the large-update guard in addition to the prefix check. Above
  // 128 one FP32 ulp exceeds 1e-5. A bit test catches NaN/Inf with fast math.
  if ((__float_as_uint(d) & 0x7fffffffu) > __float_as_uint(128.f)) return INFINITY;
  return 2.f * fmaf(-0x1p18f, fabsf(residual), fabsf(a));
}

// Both paths project with FP32 MMA. BF16 checkpoints are widened in
// registers; no second, rounded projection of the coefficients is needed.
template<int S, class StateT>
DEV void project(const StateRows<StateT>& state, const StateT* checkpoint,
                 Projection<S>& p, Front<S>& f, Solved<S>& sol, int& repair) {
  using Tile = StateRows<StateT>;
  using A = awmma::fragment<awmma::matrix_a, 16, 16, 8, float, awmma::row_major>;
  using B = awmma::fragment<awmma::matrix_b, 16, 16, 8, float, awmma::col_major>;
  using C = awmma::fragment<awmma::accumulator, 16, 16, 8, float>;
  constexpr int W = Tile::Lanes;
  static_assert(W == 4 && Tile::Rows == 4 && Tile::Parts == 4);
  float risk = Tile::bf16 ? -INFINITY : 0.f;
  unsigned repairs = 0;
  const int lane = threadIdx.x & 31, row = threadIdx.x / W;
  float peak[Tile::Rows] = {}, squares[4] = {};
  const auto fragment_a = [](float4 x, float4 y, int i) {
    A h;
    h.x[0] = i == 0 ? x.x : x.z;
    h.x[1] = i == 0 ? y.x : y.z;
    h.x[2] = i == 0 ? x.y : x.w;
    h.x[3] = i == 0 ? y.y : y.w;
    return h;
  };
  C acc[2];
  awmma::fill_fragment(acc[0], 0.f);
  awmma::fill_fragment(acc[1], 0.f);
#pragma unroll
  for (int j = 0; j < Tile::Parts; ++j) {
#pragma unroll
    for (int r = 0; r < Tile::Rows; ++r) {
      if constexpr (kNativeNumericalProtection && !Tile::bf16) {
        const float4 h = state.x[r][j];
        peak[r] = fmaxf(peak[r], fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)),
                                       fmaxf(fabsf(h.z), fabsf(h.w))));
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      B coeff;
      awmma::load_matrix_sync(coeff, &p.qw[0][j * 16 + i * 8], K);
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        // One K8 fragment interleaves two V rows, each with two K values.
        const auto fragment = [&](int r) {
          if constexpr (Tile::bf16) return unpack_state(state.x[r][j]);
          else return state.x[r][j];
        };
        const A h = fragment_a(fragment(2*g), fragment(2*g+1), i);
        awmma::mma_sync(acc[g], h, coeff, acc[g]);
        if constexpr (kNativeNumericalProtection && Tile::bf16) {
#pragma unroll
          for (int z = 0; z < 4; ++z)
            squares[z] = fmaf(h.x[z], h.x[z], squares[z]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Tile::Rows; ++r) {
#pragma unroll
    for (int i = W / 2; i; i >>= 1)
      if constexpr (kNativeNumericalProtection && !Tile::bf16)
        peak[r] = fmaxf(peak[r], __shfl_xor_sync(0xffffffffu, peak[r], i, 32));
  }
#pragma unroll
  for (int r = 0; r < Tile::Rows; ++r) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int v = row + r * Tile::Stride;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int t = (lane % W) + W * i;
        if (t < S) {
          float& value = acc[r / 2].x[4 * i + 2 * (r % 2) + side];
          float delta = value;
          if constexpr (kNativeNumericalProtection && !Tile::bf16) {
            const auto& norm = p.abs_sum[side * S + t];
            const float bound = peak[r] * (norm[0] + norm[1]);
            const bool danger = bound > 0.f && fabsf(value) <= 0x1p-18f * bound;
            repairs |= unsigned(danger) << (4 * r + 2 * side + i);
            if (danger) delta = 0.f;
          }
          // Both O = bias + Hq and D = U - Hk may lose the residual.
          float& dst = side ? sol.U[t][v] : f.bias[t][v];
          const float bias = dst;
          dst = side ? bias - delta : bias + delta;
          if constexpr (kNativeNumericalProtection) {
            if (side) risk = fmaxf(risk, 0.125f * state_risk(p, t, v, dst));
            const float scale = side ? 0.125f : 1.f;
            if constexpr (Tile::bf16) {
              value = scale * fmaf(-0x1p19f, fabsf(dst), fabsf(bias));
              risk = fmaxf(risk, value);
            } else {
              risk = fmaxf(risk, scale * cancellation(dst, bias, delta));
            }
          }
        }
      }
    }
  }

  if constexpr (!kNativeNumericalProtection) return;
  if constexpr (Tile::bf16) {
    // Gate decay and I - beta*k*k^T are contractions. The solved Q and
    // scaled K columns have L2 norm <= 1/8. Cauchy-Schwarz bounds the
    // absolute dot by the four-row Frobenius norm / 8 (allow rounding).
    float energy = (squares[0] + squares[1]) + (squares[2] + squares[3]);
#pragma unroll
    for (int i = W / 2; i; i >>= 1)
      energy += __shfl_xor_sync(0xffffffffu, energy, i, 32);
    if (!__ballot_sync(0xffffffffu, sqrtf(energy) * 0.126f + risk > 0.125f)) return;

    // Refine the bound only in suspect warps. Reuse the actual rounded
    // checkpoint to compute sum |H_i * c_i| before deciding on FP64.
    C mag[2];
    awmma::fill_fragment(mag[0], 0.f);
    awmma::fill_fragment(mag[1], 0.f);
#pragma unroll 1
    for (int j = 0; j < Tile::Parts; ++j) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        B coeff;
        awmma::load_matrix_sync(coeff, &p.qw[0][j * 16 + i * 8], K);
#pragma unroll
        for (int k = 0; k < 4; ++k) coeff.x[k] = fabsf(coeff.x[k]);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          const auto load = [&](int r) {
            const auto* ptr = checkpoint + (row + r * Tile::Stride) * K + Tile::column(lane % W, j);
            return unpack_state(*reinterpret_cast<const uint2*>(ptr));
          };
          A h = fragment_a(load(2*g), load(2*g+1), i);
#pragma unroll
          for (int k = 0; k < 4; ++k) h.x[k] = fabsf(h.x[k]);
          awmma::mma_sync(mag[g], h, coeff, mag[g]);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (lane % W + W * (j / 4) < S)
          risk = fmaxf(risk, acc[g].x[j] + (j & 1 ? 0.125f : 1.f) * mag[g].x[j]);
      }
    }
  }
  if (risk > 0.125f) atomicExch(&repair, 1);
  if constexpr (Tile::bf16) return;
  // Normally one vote finishes the projection. Only flagged dots reread
  // the folded checkpoint, visible since the barrier after load_and_fold.
  for (;;) {
    const unsigned active = __ballot_sync(0xffffffffu, repairs != 0);
    if (!active) break;
    const int src = __ffs(active) - 1;
    const int bit = __ffs(__shfl_sync(0xffffffffu, repairs, src, 32)) - 1;
    if (lane == src) repairs &= repairs - 1;
    const int v = ((threadIdx.x & ~31u) + src) / W + (bit / 4) * Tile::Stride;
    const int t = src % W + W * (bit & 1);
    const int side = (bit >> 1) & 1;
    const float* coeff = p.qw[2 * t + side];
    double sum = 0.;
#pragma unroll
    for (int c = lane; c < K; c += 32)
      sum += double(float(checkpoint[v * K + c])) * coeff[projection_column<StateT>(c)];
#pragma unroll
    for (int i = 16; i; i >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, i, 32);
    if (lane == src) {
      float& dst = side ? sol.U[t][v] : f.bias[t][v];
      const float bias = dst, term = float(sum);
      dst = side ? bias - term : bias + term;
      if (cancellation(dst, bias, term) > (side ? 1.f : 0.125f) ||
          (side && state_risk(p, t, v, dst) > 1.f))
        atomicExch(&repair, 1);
    }
  }
}

// A small projection residual is sufficient but not necessary for a
// coordinate to cancel. Inspect the actual prefixes before publishing D/K.
// This path reads the checkpoint, never changes it, and only uses this CTA.
template<int S, class StateT>
DEV void check_coordinates(const State& s, long base, const StateT* h,
                           const Solved<S>& sol, int& repair) {
  const int c = threadIdx.x % K;
  float k[S], decay[S];
#pragma unroll
  for (int t = 0; t < S; ++t) {
    const long off = (base + t) * K + c;
    k[t] = s.key[off];
    decay[t] = __expf(s.log_g[off]);
  }
  __syncthreads();  // All warps have read the inspection flag.
  bool lost = false;
#pragma unroll 2
  for (int v = threadIdx.x / K; v < V; v += 2) {
    float x = float(h[v * K + c]);
#pragma unroll
    for (int t = 0; t < S; ++t) {
      const float before = x * decay[t];
      x = fmaf(sol.U[t][v], k[t], before);
      lost |= before != 0.f && fabsf(x) <= 0x1p-20f * fabsf(before);
    }
  }
  if (lost) atomicExch(&repair, 1);
  __syncthreads();
}

// Each request owns one state slot. No other CTA writes its (slot, head).
template<int S, class StateT>
__global__ __launch_bounds__(128) void kda_k64_step_fold_verify(Verify in) {
  const int tid=threadIdx.x,lane=tid&31,h=blockIdx.x,n=blockIdx.y,warp=tid>>5;
  const int H=in.state.heads, L=in.state.length;
  const int slot=checked_index(in.idx,n),record=checked_index(in.record,n),scratch=checked_index(in.scratch,n);
  const int bos=n*S;
  const bool valid = unsigned(slot) < in.state.h_slots && unsigned(record) < in.state.slots &&
                     unsigned(scratch) < in.scratch_rows && checked_index(in.cu, n) == bos &&
                     checked_index(in.cu, n + 1) == bos + S;
  // Commit and conv rollback must skip exactly the rows rejected by VERIFY.
  if (in.commit_indices && h == 0 && tid == 0)
    in.commit_indices[n] = valid ? record : -1;
  if (!valid) {
    for(int t=0;t<S;t++)static_cast<BF*>(in.o)[((long)(bos+t)*H+h)*V+tid]=BF(0.f);
    return;
  }
  const long rec_row=(long)record*H+h, base=rec_row*L;
  // 0: normal, -1: inspect prefixes, 1: recompute in FP64.
  __shared__ int repair;
  auto* state = static_cast<StateT*>(in.state.h) + long(slot)*in.state.h_slot_stride + long(h)*V*K;
  __shared__ Front<S> f;
  __shared__ Packed<S> work;
  StateRows<StateT> rows;
  const int a = front(in, H, L, record, scratch, bos, f, work, rows, state, repair);
  rows.template load_and_fold<StateRows<StateT>::PrefetchRows>(state, work.hist, a);
  __syncthreads();
  project<S>(rows, state, work.coeff, f, work.sol, repair);
  __syncthreads();
  if constexpr (kNativeNumericalProtection) {
    if (repair < 0) check_coordinates(in.state, base, state, work.sol, repair);
  }
  const bool precise = kNativeNumericalProtection && repair > 0;
  if (!tid) {
    in.state.log_g[repair_tag(in.state, base)] = float(precise);
    in.state.pending[rec_row] = 0;
  }
  if (precise) {
    precise_verify<S>(in, bos, record, base*K, state, f, work);
    __syncthreads();
  }
#pragma unroll
  for(int t=warp;t<S;t+=4)
    reinterpret_cast<float4*>(in.state.d+(base+t)*V)[lane]=reinterpret_cast<const float4*>(work.sol.U[t])[lane];
  finish(in,H,h,bos,f,in.norm!=nullptr);
}

// VERIFY writes -1 for padding, even when its raw record aliases a live row.
__global__ void publish(State s, IndexArg commit_indices, IndexArg lens, int max_steps) {
  const int slot = checked_index(commit_indices, blockIdx.x);
  if (unsigned(slot) >= s.slots) return;
  const int a = checked_index(lens, blockIdx.x);
  for (int i = threadIdx.x; i < s.layers * s.heads; i += blockDim.x) {
    const long row = (long(i / s.heads) * s.slots + slot) * s.heads + i % s.heads;
    s.pending[row] = unsigned(a) <= max_steps ? a : 0;
  }
}

// Each destination has one source record. Elect one writer for identical
// pairs, even when a source is exported to several different checkpoints.
template<bool InitCounter>
__global__ void select_destinations(State s, IndexArg slots, IndexArg records,
                                    int n, int* owners) {
  if constexpr (InitCounter) {
    if (blockIdx.x == 0 && threadIdx.x == 0) owners[s.h_slots] = 0;
  }
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int slot = checked_index(slots, i), rec = checked_index(records, i);
  if (unsigned(slot) < s.h_slots && unsigned(rec) < s.slots)
    atomicExch(owners + slot, i);
}

__global__ void collect_active(State s, IndexArg slots, IndexArg records,
                               int n, int* owners) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int slot = checked_index(slots, i), rec = checked_index(records, i);
  if (unsigned(slot) < s.h_slots && unsigned(rec) < s.slots && owners[slot] == i) {
    const int pos = atomicAdd(owners + s.h_slots, 1);
    owners[s.h_slots + 1 + pos] = i;
  }
}

template<class StateT>
DEV void fold_one_destination(const State& s, int layer, int head, int slot, int record,
                              int tid, FoldFP32& hist) {
  const long rec_row = (long(layer) * s.slots + record) * s.heads + head;
  const int a = s.pending[rec_row];
  if (a <= 0 || a > 8 || a > s.length / 2) return;
  auto* state = static_cast<StateT*>(s.h) + long(layer)*s.h_layer_stride
                + long(slot)*s.h_slot_stride + long(head)*V*K;
  if (kNativeNumericalProtection && s.log_g[repair_tag(s, rec_row * s.length)] == 1.f) {
    fold_precise(s, state, rec_row * s.length, a, tid, blockDim.x);
    return;
  }
  if (tid < 64) prep(hist, s, rec_row * s.length, a, tid);
  __syncthreads();
  StateRows<StateT> rows;
  rows.load_and_fold(state, hist, a);
}

// All destinations read the original pending count on the same stream.
template<class StateT>
__global__ __launch_bounds__(128) void materialize_direct(State s, IndexArg slots, IndexArg records,
                                                          const int* owners) {
  const int n = blockIdx.y, head = blockIdx.x, layer = blockIdx.z;
  const int slot = checked_index(slots, n);
  const int record = checked_index(records, n);
  if (unsigned(slot) >= s.h_slots || unsigned(record) >= s.slots) return;
  if (owners[slot] != n) return;
  __shared__ FoldFP32 hist;
  fold_one_destination<StateT>(s, layer, head, slot, record, threadIdx.x, hist);
}

template<class StateT>
__global__ __launch_bounds__(128) void materialize(State s, IndexArg slots, IndexArg records,
                                                   const int* owners) {
  const int count = owners[s.h_slots];
  if (count <= 0) return;
  const int head = blockIdx.x, layer = blockIdx.z;
  const int tid = threadIdx.x;
  __shared__ FoldFP32 hist;
  for (int k = blockIdx.y; k < count; k += gridDim.y) {
    const int n = owners[s.h_slots + 1 + k];
    const int slot = checked_index(slots, n);
    const int record = checked_index(records, n);
    fold_one_destination<StateT>(s, layer, head, slot, record, tid, hist);
    __syncthreads();
  }
}

// Stream ordering guarantees all readers have completed before clearing.
__global__ void clear_exported(State s, IndexArg slots, IndexArg records, const int* owners) {
  const int n = blockIdx.x;
  const int slot = checked_index(slots, n), record = checked_index(records, n);
  if (unsigned(slot) >= s.h_slots || unsigned(record) >= s.slots || owners[slot] != n) return;
  for (int i = threadIdx.x; i < s.layers * s.heads; i += blockDim.x) {
    const long row = (long(i / s.heads) * s.slots + record) * s.heads + i % s.heads;
    atomicExch(s.pending + row, 0);
  }
}

template<class StateT>
void launch_verify(Verify in, int steps, hggcStream_t stream) {
  const dim3 grid(in.state.heads, in.batch);
#define RUN(T) case T: kda_k64_step_fold_verify<T, StateT><<<grid,128,0,stream>>>(in); break
  switch (steps) {
    RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8);
  }
#undef RUN
}
}  // namespace

void verify(Verify in, int steps, hggcStream_t stream) {
  if (in.state.dtype == StateDType::kFloat32) launch_verify<float>(in, steps, stream);
  else launch_verify<BF>(in, steps, stream);
}

void commit(State s, IndexArg slots, IndexArg lens, int n, hggcStream_t stream) {
  if (n) publish<<<n,128,0,stream>>>(s, slots, lens, s.length);
}
void flush(State s, IndexArg slots, IndexArg records, int n, int* owners, hggcStream_t stream) {
  const int idx_blocks = (n + 127) / 128;
  if (!use_compact_flush(s.heads, s.layers, n)) {
    select_destinations<false><<<idx_blocks, 128, 0, stream>>>(s, slots, records, n, owners);
    const dim3 grid(s.heads, n, s.layers);
    if (s.dtype == StateDType::kFloat32)
      materialize_direct<float><<<grid, 128, 0, stream>>>(s, slots, records, owners);
    else
      materialize_direct<BF><<<grid, 128, 0, stream>>>(s, slots, records, owners);
    clear_exported<<<n, 128, 0, stream>>>(s, slots, records, owners);
    return;
  }
  select_destinations<true><<<idx_blocks, 128, 0, stream>>>(s, slots, records, n, owners);
  collect_active<<<idx_blocks, 128, 0, stream>>>(s, slots, records, n, owners);
  const int row_blocks = compact_flush_row_blocks(s.heads, s.layers, n);
  const dim3 grid(s.heads, row_blocks, s.layers);
  if (s.dtype == StateDType::kFloat32)
    materialize<float><<<grid, 128, 0, stream>>>(s, slots, records, owners);
  else
    materialize<BF><<<grid, 128, 0, stream>>>(s, slots, records, owners);
  clear_exported<<<n, 128, 0, stream>>>(s, slots, records, owners);
}
}  // namespace pla::kda_mtp::step
#undef DEV
#endif
