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

// PPU1.5 port of fused_kda_decode_mtp_dspark (SGLang KDA MTP-verify).
//
// Ported verbatim in structure from the H20 (SM90) CUDA C++ version
// (csrc/_h20_kda_verify.cu.orig). This kernel uses NO tensor cells -- it is a
// CUDA-core delta-rule recurrence with warp-shuffle reductions and a
// register-resident state -- so the port only swaps device intrinsics and
// retargets the launch config; the algorithm is unchanged. Device intrinsics
// used are pla's standard __expf / rsqrtf / __bfloat16* conversions plus a
// local ppu_sigmoid / ppu_silu (mirroring
// src/decode/k-last/fused_kda_decode_mega_kernel.cuh); there is no
// per-namespace compat shim.
//
// Scope (fixed K3/dspark contract): head_dim 128 for q/k/v,
// num_q_heads == num_k_heads == num_v_heads, conv width 4, exactly
// 1 + num_spec dense tokens per request, CACHE_RING, optional fused gated
// output RMSNorm (a compile-time output mode, so the plain build is untouched).
//
// Arithmetic follows the DSL/H20, including the two places it differs from the
// commit-side fold:
//   * q/k normalise with rsqrt-multiply, where the fold uses the division form.
//   * the ring records PRE-norm k and the PRE-exp gate; the fold re-derives both.
#include "pla_sdk_builtins.h"
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <cstdint>
#include <algorithm>
#include <type_traits>
#include <cmath>
#include <utility>

#include "kda_mtp_abi.h"

namespace {

using BF16 = __ppu_bfloat16;
using pla::kda_mtp::bf16_perm_raw8;
using pla::kda_mtp::bf16_perm_u4_offset;
using pla::kda_mtp::bf16_perm_unpack8;
using pla::kda_mtp::bf16_unpack4;
using pla::kda_mtp::IndexArg;
using pla::kda_mtp::ring_offset;
using pla::kda_mtp::state_load4;
using pla::kda_mtp::state_load4_bf16_raw;
using pla::kda_mtp::state_load8_bf16_raw;

// Branch-free: an int64 index's low word (== static_cast<int>, little endian)
// is int32 element 2*i. A wide/narrow branch made the compiler drain every
// outstanding scalar load before the next index load, serializing the cold
// slot / cu_seqlens misses at CTA start.
__device__ __forceinline__ int index_at(IndexArg idx, int i) {
  return __ldg(static_cast<const int*>(idx.data) +
               (static_cast<int64_t>(i) * idx.stride << (idx.wide ? 1 : 0)));
}

// PPU sigmoid uses the hardware __ppu_sgmdf intrinsic; the host-side fallback
// matches the H20 reference. Same pattern as
// src/decode/k-last/fused_kda_decode_mega_kernel.cuh::ppu_sigmoid.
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

constexpr int DIM = 128;
constexpr int CONV_W = 4;
constexpr int CONV_WIN = CONV_W - 1;
constexpr float L2_EPS = 1e-6f;

// Empirical FP32 conditioning guard, qualified by directed cancellation and
// checkpoint-derived replay. A large beta alone is not evidence of loss of
// precision: require the computed residual to be small relative to the terms
// that formed it. This is not a proof for all unrestricted finite inputs.
__device__ __forceinline__ bool precision_risk(float residual, float terms) {
  constexpr float max_finite = 0x1.fffffep127f;
  return !(residual <= max_finite && terms <= max_finite) ||
         (terms > 0.f && residual <= 1e-2f * terms);
}

#ifndef KDA_V_THREADS
#define KDA_V_THREADS 256
#endif
#ifndef KDA_V_KGRPS
// PPU1.5 sweep (card 6, THREADS x KGRPS over 128/256/512 x 4/8/16/32): KGRPS=4
// with THREADS=256 is the consistent best (bs=1/8/16/64: 28.6/41.0/70.1/212.0us
// vs 29.5/42.7/73.9/214.6 at KGRPS=8). KGRPS=4 -> VROWS=64, VPASSES=2, a 2-step
// crosslane butterfly instead of 3; the extra state registers cost less than the
// reduction they save at this occupancy. (H20's best was 8; PPU differs.)
#define KDA_V_KGRPS 4
#endif
constexpr int THREADS = KDA_V_THREADS;
constexpr int KGRPS = KDA_V_KGRPS;
constexpr int VROWS = THREADS / KGRPS;
constexpr int VPASSES = DIM / VROWS;

// PPU1.5 structural knob: at low batch the verify grid (H x N) is far under one
// wave (bs=8: 96 blocks / 39 CU = 0.62 waves), so memory/sync latency cannot be
// hidden. VSPLIT partitions the VPASSES value-row passes across VSPLIT blocks on
// grid.z, multiplying the grid by VSPLIT. Each split recomputes phase-1
// (conv/norm/gate) locally but only split 0 writes the shared rings / conv
// windows, preserving single-write semantics.
//
// KDA_V_VSPLIT = 0 -> AUTO: the host picks VSPLIT=2 when H*N < KDA_V_VSPLIT_GATE
// (measured crossover ~256: bs<=16 wins by 3-15%, bs>=32 loses to duplicated
// phase-1), else 1. Set 1 or 2 to force (used by the sweep).
#ifndef KDA_V_VSPLIT
#define KDA_V_VSPLIT 0
#endif
constexpr int VSPLIT_FORCE = KDA_V_VSPLIT;
constexpr bool CAN_SPLIT2 = (VPASSES % 2 == 0);
#ifndef KDA_V_VSPLIT_GATE
#define KDA_V_VSPLIT_GATE 256
#endif

static_assert(THREADS % 32 == 0, "whole warps");
static_assert(THREADS % KGRPS == 0, "KGRPS must divide THREADS");
static_assert(KGRPS >= 1 && KGRPS <= 32 && 32 % KGRPS == 0,
              "the KGRPS threads of a v row must share a warp and tile the row");
static_assert(DIM % VROWS == 0, "v rows must tile DIM");

__device__ __forceinline__ float bfly_add(float x, int width) {
  for (int off = width >> 1; off >= 1; off >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, off, 32);
  return x;
}

__device__ __forceinline__ float bfly_max(float x, int width) {
  for (int off = width >> 1; off >= 1; off >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off, 32));
  return x;
}

using pla::kda_mtp::NativeVerify;
using pla::kda_mtp::OnormArgs;

// Output epilogue of the verify kernels. kPlain stores bf16 o. kNorm applies
// the gated output RMSNorm in the CTA; it needs all 128 value rows of a head,
// so only the unsplit (VS == 1) stepwise kernel uses it. kStage stores fp32 o
// to onorm.staging for onorm_kernel: split stepwise launches and the generic
// kernel, where an in-CTA norm on the serial token loop cost 13% over the
// plain kernel against 4% for the epilogue (H=12, N=32, 10 steps, ZW-M890P).
//
// The trailing pack carries only the active mode argument. SGLang plain
// takes no extra argument, SGLang norm modes take OnormArgs, and native
// replay takes NativeVerify with plain output.
enum class Out { kPlain, kNorm, kStage, kStageWindow16, kNormPrefetch4, kNormWide256, kNormWide256Prefetch4, kNormSinglePass4, kPlainSinglePass4, kPlainPacked6, kPlainTile6, kPlainTc02S4, kNormTc02S4, kNormTc02S2, kNormTc02S8Eager, kPlainTc02S3, kStageTc02S8 };

template <typename T, bool ENABLED, typename... Args>
__device__ __forceinline__ T verify_arg(const Args&... args) {
  if constexpr (ENABLED) return (args, ...);
  else return T{};
}

__device__ __forceinline__ float onorm_value(const OnormArgs& onorm, long tok,
                                             long channel, int v, float o,
                                             float rms) {
  const float gate = PLA_BF162FLOAT(
      static_cast<const BF16*>(onorm.gate)[tok * onorm.gate_stride + channel]);
  return o * rms * onorm.weight[v] * ppu_sigmoid(gate);
}

__device__ __forceinline__ void onorm_row(BF16* out, const OnormArgs& onorm,
                                          long row, int H, float4 o, int lane) {
  const float rms = rsqrtf(
      bfly_add(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w, 32) *
          (1.0f / DIM) + onorm.eps);
  const long tok = row / H;
  const long channel = (long)(row % H) * DIM + lane * 4;
  BF16* dst = out + (long)row * DIM + lane * 4;
  dst[0] = PLA_FLOAT2BF16(onorm_value(onorm, tok, channel + 0, lane * 4 + 0, o.x, rms));
  dst[1] = PLA_FLOAT2BF16(onorm_value(onorm, tok, channel + 1, lane * 4 + 1, o.y, rms));
  dst[2] = PLA_FLOAT2BF16(onorm_value(onorm, tok, channel + 2, lane * 4 + 2, o.z, rms));
  dst[3] = PLA_FLOAT2BF16(onorm_value(onorm, tok, channel + 3, lane * 4 + 3, o.w, rms));
}

// One warp per (token, head) row of the fp32 output staged by a split launch.
constexpr int ONORM_ROWS_PER_CTA = 8;
__global__ __launch_bounds__(32 * ONORM_ROWS_PER_CTA) void onorm_kernel(
    BF16* __restrict__ out, OnormArgs onorm, int rows, int H) {
  const int row = blockIdx.x * ONORM_ROWS_PER_CTA + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const float4 o = reinterpret_cast<const float4*>(onorm.staging)[
      (long)row * (DIM / 4) + lane];
  onorm_row(out, onorm, row, H, o, lane);
}

template <int PITCH>
struct VerifyConv {
  float wq[CONV_WIN][PITCH], wk[CONV_WIN][PITCH], wv[CONV_WIN][PITCH];
  float cw_q[CONV_W][PITCH], cw_k[CONV_W][PITCH], cw_v[CONV_W][PITCH];
};

// Shared by the channel-preparation workers and the recurrent value-row workers.
struct __align__(16) PreparedToken {
  float q[DIM], k[DIM], decay[DIM], v[DIM], beta;
};

struct Smem {
  float q[DIM];
  float k[DIM];
  float decay[DIM];
  float v[DIM];
  float beta;
  float red[THREADS / 32 + 1];
  VerifyConv<DIM> conv;
};

// Layout strides come from the torch-free ABI so the host wrapper and this
// device TU agree on the exact struct passed by value into the kernel.
using pla::kda_mtp::ConvStrides;
using pla::kda_mtp::WindowStrides;
using pla::kda_mtp::VerifyStrides;

template <int VS, Out MODE, bool NATIVE = false, typename StateT = float, int DK = DIM, typename... Args>
__global__ __launch_bounds__(THREADS) void verify_kernel(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const StateT* __restrict__ h0,
    BF16* __restrict__ out, BF16* __restrict__ ic_q,
    BF16* __restrict__ ic_k, BF16* __restrict__ ic_v,
    BF16* __restrict__ ring_rawv, BF16* __restrict__ ring_rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx,
    IndexArg cu_seqlens, int H, int T_LOOP, int L, float scale,
    float lower_bound, VerifyStrides strides, Args... args) {
  static_assert(MODE != Out::kNormPrefetch4 &&
                (MODE != Out::kNorm || (DK == 64 && VS == 1)));
  static_assert(!NATIVE || MODE == Out::kPlain, "native replay emits plain output");
  static_assert(sizeof...(Args) == (NATIVE || MODE != Out::kPlain ? 1 : 0),
                "verify takes only the argument for its active layout or epilogue");
  const auto native = verify_arg<NativeVerify, NATIVE>(args...);
  [[maybe_unused]] const auto onorm = verify_arg<OnormArgs, MODE != Out::kPlain>(args...);
  constexpr bool PROTECT = NATIVE && pla::kda_mtp::kNativeNumericalProtection;
  static_assert(DK == DIM || (DK == 64 && MODE != Out::kStageWindow16));
  // A lane owns at least one float4. A 32-lane DK128 mapping therefore
  // becomes two independent 16-lane DK64 rows per warp.
  constexpr int KGRPS = KDA_V_KGRPS > DK / 4 ? DK / 4 : KDA_V_KGRPS;
  constexpr int VROWS = THREADS / KGRPS;
  constexpr int VPASSES = DIM / VROWS;
  static_assert(DIM % VROWS == 0 && DK % (4 * KGRPS) == 0);
  constexpr int KeyVectors = DK / (4 * KGRPS);
  const int i_hv = blockIdx.x;
  const int i_n = blockIdx.y;
  const int i_vs = VS == 1 ? 0 : int(blockIdx.z);  // v-split index (0..VS-1)
  const bool ring_writer = (i_vs == 0);     // only split 0 writes shared rings
  constexpr int PASSES_PB = VPASSES / VS;   // value-row passes per block
  static_assert(VPASSES % VS == 0, "VS must divide VPASSES");
  const int tid = threadIdx.x;
  if constexpr (PROTECT) {
    static_assert(VS == 1, "native conditioning owns all four value tiles");
    if (native.precision_flags && tid < 4)
      native.precision_flags[((long)i_n * H + i_hv) * 4 + tid] = 0;
  }

  auto read_index = [](IndexArg arg, int n) -> int64_t {
    if constexpr (NATIVE)
      return arg.wide ? static_cast<const int64_t*>(arg.data)[n * arg.stride] :
                        static_cast<const int*>(arg.data)[n * arg.stride];
    return pla::kda_mtp::checked_index(arg, n);
  };
  const int64_t begin = read_index(cu_seqlens, i_n);
  const int64_t end = read_index(cu_seqlens, i_n + 1);
  const int64_t state_slot = read_index(slot_idx, i_n);
  if constexpr (NATIVE) {
    if (read_index(cu_seqlens, 0) != 0 || begin < 0 || end < begin ||
        end > native.tokens || end - begin > T_LOOP ||
        state_slot >= native.slots || begin == end) return;
  }
  const int bos = begin, n_tok = end - begin, slot = state_slot;
  const int srow = NATIVE ? i_n : pla::kda_mtp::checked_index(scratch_idx, i_n);
  const auto& replay = strides.replay;
  const int ring_row = NATIVE ? i_n : replay.rings.data ? pla::kda_mtp::checked_index(replay.rings, i_n) : slot;
  if constexpr (!NATIVE) {
    if (begin < 0 || end < begin || end > replay.tokens || end - begin != T_LOOP ||
        slot >= replay.state_slots || (slot >= 0 &&
        (ring_row < 0 || ring_row >= replay.ring_rows ||
         srow < 0 || srow >= replay.scratch_rows))) return;
  }
  const long head_off = (long)i_hv * DIM;

  // CUDA-graph padding rows: zero the output, touch no cache.
  if (NATIVE ? state_slot <= native.null_block_id : slot < 0) {
    if (ring_writer)
      for (int t = 0; t < (NATIVE ? n_tok : T_LOOP); ++t)
        for (int j = tid; j < DIM; j += THREADS) {
          if constexpr (MODE == Out::kStage || MODE == Out::kStageWindow16)
            onorm.staging[(long)(bos + t) * H * DIM + head_off + j] = 0.f;
          else
            out[(long)(bos + t) * H * DIM + head_off + j] = PLA_FLOAT2BF16(0.f);
        }
    return;
  }

  extern __shared__ char smem_raw[];
  Smem& sh = *reinterpret_cast<Smem*>(smem_raw);
  constexpr bool BUFFERED = MODE == Out::kStageWindow16;
  static_assert(!BUFFERED || ((VS == 1 || VS == 2) && !NATIVE && THREADS == 2 * DIM));
  auto* prepared = reinterpret_cast<PreparedToken*>(smem_raw);
  // Used only by the native instantiation. Each warp covers 32/KGRPS rows.
  __shared__ float condition[PROTECT ? 4 : 1][PROTECT ? 4 : 1][PROTECT ? KGRPS : 1];
  __shared__ float4 norm_row[MODE == Out::kNorm ? DIM / 4 : 1];

  const int v_local = tid / KGRPS;
  const int k_grp = tid % KGRPS;

  const float exp_A = __expf(A_log[i_hv]);
  auto init_conv = [&](auto& conv, int lane, int j, int first) {
#pragma unroll
    for (int w = 0; w < CONV_W; ++w) {
      conv.cw_q[w][lane] = w_q[(head_off + j) * CONV_W + w];
      conv.cw_k[w][lane] = w_k[(head_off + j) * CONV_W + w];
      conv.cw_v[w][lane] = w_v[(head_off + j) * CONV_W + w];
    }
#pragma unroll
    for (int w = 0; w < CONV_WIN; ++w) {
      conv.wq[w][lane] = first ? PLA_BF162FLOAT(x_q[
          (bos + first - CONV_WIN + w) * strides.x_q + head_off + j]) : PLA_BF162FLOAT(cs_q[
          slot * strides.cs_q.slot + (head_off + j) * strides.cs_q.channel +
          w * strides.cs_q.window]);
      conv.wk[w][lane] = first ? PLA_BF162FLOAT(x_k[
          (bos + first - CONV_WIN + w) * strides.x_k + head_off + j]) : PLA_BF162FLOAT(cs_k[
          slot * strides.cs_k.slot + (head_off + j) * strides.cs_k.channel +
          w * strides.cs_k.window]);
      conv.wv[w][lane] = first ? PLA_BF162FLOAT(x_v[
          (bos + first - CONV_WIN + w) * strides.x_v + head_off + j]) : PLA_BF162FLOAT(cs_v[
          slot * strides.cs_v.slot + (head_off + j) * strides.cs_v.channel +
          w * strides.cs_v.window]);
    }
  };
  auto prepare_channel = [&](auto& conv, int lane, int j, int t, int tok, auto& token) {
    const float xq = PLA_BF162FLOAT(x_q[tok * strides.x_q + head_off + j]);
    const float xk = PLA_BF162FLOAT(x_k[tok * strides.x_k + head_off + j]);
    const float xv = PLA_BF162FLOAT(x_v[tok * strides.x_v + head_off + j]);

    float cq, ck, cv;
    if constexpr (BUFFERED) {
      // Match the tc01 generic: round the oldest tap's product, fuse the current
      // tap, then accumulate the two middle taps. Fast-math may interchange the
      // first multiply and FMA when the four coefficients move into registers.
      cq = __fmaf_rn(xq, conv.cw_q[3][lane], __fmul_rn(conv.wq[0][lane], conv.cw_q[0][lane]));
      ck = __fmaf_rn(xk, conv.cw_k[3][lane], __fmul_rn(conv.wk[0][lane], conv.cw_k[0][lane]));
      cv = __fmaf_rn(xv, conv.cw_v[3][lane], __fmul_rn(conv.wv[0][lane], conv.cw_v[0][lane]));
#pragma unroll
      for (int w = 1; w < CONV_WIN; ++w) {
        cq = __fmaf_rn(conv.wq[w][lane], conv.cw_q[w][lane], cq);
        ck = __fmaf_rn(conv.wk[w][lane], conv.cw_k[w][lane], ck);
        cv = __fmaf_rn(conv.wv[w][lane], conv.cw_v[w][lane], cv);
      }
    } else {
      cq = xq * conv.cw_q[CONV_W - 1][lane];
      ck = xk * conv.cw_k[CONV_W - 1][lane];
      cv = xv * conv.cw_v[CONV_W - 1][lane];
#pragma unroll
      for (int w = 0; w < CONV_WIN; ++w) {
        cq += conv.wq[w][lane] * conv.cw_q[w][lane];
        ck += conv.wk[w][lane] * conv.cw_k[w][lane];
        cv += conv.wv[w][lane] * conv.cw_v[w][lane];
      }
    }
    cq = ppu_silu(cq);
    ck = ppu_silu(ck);
    cv = ppu_silu(cv);

    const float gk = lower_bound *
                     ppu_sigmoid(gate_product(exp_A, (PLA_BF162FLOAT(g_in[
                                            tok * strides.g + head_off + j]) +
                                            dt_bias[head_off + j])));
    if (ring_writer) {
      auto offset = [&](const auto& layout) {
        const long inner = (static_cast<long>(i_hv) * L + t) * DIM + j;
        if constexpr (NATIVE) return static_cast<long>(ring_row) * H * L * DIM + inner;
        if constexpr (BUFFERED) return static_cast<long>(ring_row) * layout.row + inner;
        return static_cast<long>(ring_offset(layout, 0, ring_row, i_hv, t, j));
      };
      ring_rawk[offset(replay.rawk)] = PLA_FLOAT2BF16(ck);
      ring_rawv[offset(replay.rawv)] = PLA_FLOAT2BF16(cv);
      ring_g[offset(replay.gate)] = gk;
    }

    token.q[j] = cq;
    token.k[j] = ck;
    token.v[j] = cv;
    token.decay[j] = __expf(gk);

    // advance, then snapshot: the window AFTER consuming x_t is what the conv
    // rollback restores
    conv.wq[0][lane] = conv.wq[1][lane]; conv.wq[1][lane] = conv.wq[2][lane]; conv.wq[2][lane] = xq;
    conv.wk[0][lane] = conv.wk[1][lane]; conv.wk[1][lane] = conv.wk[2][lane]; conv.wk[2][lane] = xk;
    conv.wv[0][lane] = conv.wv[1][lane]; conv.wv[1][lane] = conv.wv[2][lane]; conv.wv[2][lane] = xv;
    if (ring_writer) {
      const int64_t iq = srow * strides.ic_q.row + t * strides.ic_q.step +
                         (head_off + j) * strides.ic_q.channel;
      const int64_t ik = srow * strides.ic_k.row + t * strides.ic_k.step +
                         (head_off + j) * strides.ic_k.channel;
      const int64_t iv = srow * strides.ic_v.row + t * strides.ic_v.step +
                         (head_off + j) * strides.ic_v.channel;
#pragma unroll
      for (int w = 0; w < CONV_WIN; ++w) {
        ic_q[iq + w * strides.ic_q.window] = PLA_FLOAT2BF16(conv.wq[w][lane]);
        ic_k[ik + w * strides.ic_k.window] = PLA_FLOAT2BF16(conv.wk[w][lane]);
        ic_v[iv + w * strides.ic_v.window] = PLA_FLOAT2BF16(conv.wv[w][lane]);
      }
    }
  };
  auto prepare_beta = [&](float& beta, int t, int tok) {
    beta = ppu_sigmoid(PLA_BF162FLOAT(beta_in[tok * strides.beta + i_hv]));
    if (ring_writer) {
      const long index = NATIVE ? (static_cast<long>(ring_row) * H + i_hv) * L + t :
          (BUFFERED ? static_cast<long>(ring_row) * replay.beta.row + i_hv * L + t :
                      ring_offset(replay.beta, 0, ring_row, i_hv, t));
      ring_beta[index] = beta;
    }
  };

  // For 64/128 one block covers all 64 Q, 64 K and 128 V channels.
  // Each worker carries its own three-tap history across the draft window.
  constexpr int Parts = (2 * DK + DIM + THREADS - 1) / THREADS;
  float taps[Parts][CONV_WIN], coeff[Parts][CONV_W];
  auto projection = [&](int ch, int t) {
    const bool v = ch >= 2 * DK, k = ch >= DK && !v;
    const int channel = v ? ch - 2 * DK : ch % DK;
    const long off = long(i_hv) * (v ? DIM : DK) + channel;
    const int p = ch / THREADS;
    if (t < 0) {
      const auto& pitch = v ? strides.cs_v : k ? strides.cs_k : strides.cs_q;
      const BF16* history = v ? cs_v : k ? cs_k : cs_q;
      const float* weight = v ? w_v : k ? w_k : w_q;
#pragma unroll
      for (int j = 0; j < CONV_WIN; ++j)
        taps[p][j] = PLA_BF162FLOAT(history[slot * pitch.slot + off * pitch.channel + j * pitch.window]);
#pragma unroll
      for (int j = 0; j < CONV_W; ++j) coeff[p][j] = weight[off * CONV_W + j];
      return;
    }
    const long tok = bos + t;
    const BF16* input = v ? x_v : k ? x_k : x_q;
    const long row = v ? strides.x_v : k ? strides.x_k : strides.x_q;
    const float x = PLA_BF162FLOAT(input[tok * row + off]);
    float sum = x * coeff[p][3];
#pragma unroll
    for (int j = 0; j < CONV_WIN; ++j) sum += taps[p][j] * coeff[p][j];
    const float y = ppu_silu(sum);
    if (v) {
      sh.v[channel] = y;
      if (ring_writer) ring_rawv[ring_offset(replay.rawv, 0, ring_row, i_hv, t, channel)] = PLA_FLOAT2BF16(y);
    } else if (k) {
      sh.k[channel] = y;
      const float z = PLA_BF162FLOAT(g_in[tok * strides.g + off]) + dt_bias[off];
      const float g = lower_bound * ppu_sigmoid(gate_product(exp_A, z));
      sh.decay[channel] = __expf(g);
      if (ring_writer) {
        ring_rawk[ring_offset(replay.rawk, 0, ring_row, i_hv, t, channel)] = PLA_FLOAT2BF16(y);
        ring_g[ring_offset(replay.gate, 0, ring_row, i_hv, t, channel)] = g;
      }
    } else {
      sh.q[channel] = y;
    }
    taps[p][0] = taps[p][1];
    taps[p][1] = taps[p][2];
    taps[p][2] = x;
    if (ring_writer) {
      const auto& pitch = v ? strides.ic_v : k ? strides.ic_k : strides.ic_q;
      BF16* dst = (v ? ic_v : k ? ic_k : ic_q) +
                  srow * pitch.row + t * pitch.step + off * pitch.channel;
#pragma unroll
      for (int j = 0; j < CONV_WIN; ++j) dst[j * pitch.window] = PLA_FLOAT2BF16(taps[p][j]);
    }
  };
  if constexpr (DK == 64) {
#pragma unroll
    for (int j = tid; j < 2 * DK + DIM; j += THREADS) projection(j, -1);
  } else if constexpr (BUFFERED) {
    // Each half CTA prepares eight consecutive tokens. The later half reconstructs
    // its initial causal window from three tokens in this request.
    const int channel = tid % DIM;
    const int first = (tid / DIM) * 8;
    VerifyConv<1> conv;
    init_conv(conv, 0, channel, first);
#pragma unroll 1
    for (int t = first; t < first + 8; ++t) {
      prepare_channel(conv, 0, channel, t, bos + t, prepared[t]);
      if (channel == 0) prepare_beta(prepared[t].beta, t, bos + t);
    }
  } else {
    for (int j = tid; j < DIM; j += THREADS) init_conv(sh.conv, j, j, 0);
  }

  float4 st[PASSES_PB][KeyVectors];
  if constexpr (sizeof(StateT) == sizeof(BF16)) {
    static_assert(KGRPS % 2 == 0 && KeyVectors % 2 == 0);
    uint4 raw_st[PASSES_PB][KeyVectors / 2];
#pragma unroll
    for (int p = 0; p < PASSES_PB; ++p) {
      const int v = v_local + (i_vs * PASSES_PB + p) * VROWS;
      const StateT* row = h0 + (long)slot *
          (NATIVE ? native.state_slot_stride : replay.state.slot) +
          ((long)i_hv * DIM + v) * DK;
#pragma unroll
      for (int j = 0; j < KeyVectors / 2; ++j)
        raw_st[p][j] = state_load8_bf16_raw(
            row + bf16_perm_u4_offset<KGRPS>(k_grp, j));
    }
#pragma unroll
    for (int p = 0; p < PASSES_PB; ++p)
#pragma unroll
      for (int j = 0; j < KeyVectors / 2; ++j)
        bf16_perm_unpack8(raw_st[p][j], k_grp & 1,
                          st[p][2 * j], st[p][2 * j + 1]);
  } else {
#pragma unroll
    for (int p = 0; p < PASSES_PB; ++p) {
      const int v = v_local + (i_vs * PASSES_PB + p) * VROWS;
      const StateT* row = h0 + (long)slot *
          (NATIVE ? native.state_slot_stride : replay.state.slot) +
          ((long)i_hv * DIM + v) * DK;
#pragma unroll
      for (int i = 0; i < KeyVectors; ++i)
        st[p][i] = state_load4(row + 4 * (k_grp + KGRPS * i));
    }
  }

  __syncthreads();
  if constexpr (BUFFERED && VS == 1) {
    // A warp owns a complete token. Use the original four FMA terms per lane
    // and the same butterfly before multiplying each component in place.
    const int lane = tid & 31;
    for (int t = tid >> 5; t < 16; t += THREADS / 32) {
      float lq = 0.f, lk = 0.f;
#pragma unroll
      for (int m = 0; m < DK / 32; ++m) {
        const float q = prepared[t].q[lane + m * 32];
        const float k = prepared[t].k[lane + m * 32];
        lq = __fmaf_rn(q, q, lq);
        lk = __fmaf_rn(k, k, lk);
      }
      lq = bfly_add(lq, 32);
      lk = bfly_add(lk, 32);
      float nq = 0.f, nk = 0.f;
      if (lane == 0) {
        nq = rsqrtf(lq + L2_EPS) * scale;
        nk = rsqrtf(lk + L2_EPS);
      }
      nq = __shfl_sync(0xffffffffu, nq, 0, 32);
      nk = __shfl_sync(0xffffffffu, nk, 0, 32);
#pragma unroll
      for (int m = 0; m < DK / 32; ++m) {
        prepared[t].q[lane + m * 32] *= nq;
        prepared[t].k[lane + m * 32] *= nk;
      }
    }
    __syncthreads();
  }

  for (int t = 0; t < (NATIVE ? n_tok : T_LOOP); ++t) {
    if constexpr (!BUFFERED) {
      const int tok = bos + (t < n_tok ? t : n_tok - 1);
      if constexpr (DK == 64) {
#pragma unroll
        for (int j = tid; j < 2 * DK + DIM; j += THREADS) projection(j, t);
      } else {
        for (int j = tid; j < DIM; j += THREADS) prepare_channel(sh.conv, j, j, t, tok, sh);
      }
      if (tid == 0) prepare_beta(sh.beta, t, tok);
      __syncthreads();
    }
    const float* query = BUFFERED ? prepared[t].q : sh.q;
    const float* key = BUFFERED ? prepared[t].k : sh.k;
    const float* decay = BUFFERED ? prepared[t].decay : sh.decay;
    const float* value = BUFFERED ? prepared[t].v : sh.v;
    // L2 norm.  On the low-batch VS>=2 path, every warp redundantly computes
    // the same 128-channel reduction.  The extra TSM reads/FALU work are cheap
    // at this under-filled grid and avoid the dominant cross-warp publication
    // barrier.  VS=1 keeps the single-warp + smem broadcast path because its
    // many resident blocks already hide that barrier.
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float nq, nk;
    if constexpr (VS >= 2) {
      float lq = 0.f, lk = 0.f;
#pragma unroll
      for (int m = 0; m < DK / 32; ++m) {
        const float qq = query[lane + m * 32];
        const float kk = key[lane + m * 32];
        lq += qq * qq;
        lk += kk * kk;
      }
      lq = bfly_add(lq, 32);
      lk = bfly_add(lk, 32);
      nq = 0.f;
      nk = 0.f;
      if (lane == 0) {
        nq = rsqrtf(lq + L2_EPS) * scale;
        nk = rsqrtf(lk + L2_EPS);
      }
      nq = __shfl_sync(0xffffffffu, nq, 0, 32);
      nk = __shfl_sync(0xffffffffu, nk, 0, 32);
    } else if constexpr (!BUFFERED) {
      if (wid == 0) {
        float lq = 0.f, lk = 0.f;
#pragma unroll
        for (int m = 0; m < DK / 32; ++m) {
          const float qq = query[lane + m * 32];
          const float kk = key[lane + m * 32];
          lq += qq * qq;
          lk += kk * kk;
        }
        lq = bfly_add(lq, 32);
        lk = bfly_add(lk, 32);
        if (lane == 0) {
          sh.red[0] = rsqrtf(lq + L2_EPS) * scale;
          sh.red[1] = rsqrtf(lk + L2_EPS);
        }
      }
      __syncthreads();
      nq = sh.red[0];
      nk = sh.red[1];
    }
    // VS>=2 (low batch, sync-bound): fold the L2 norm into phase-2 as post-
    // reduction scalars (norm is linear), dropping the normalize smem pass and
    // one __syncthreads per token. VS<2 (high batch, occupancy-bound): keep the
    // original in-place normalize pass -- measured faster there, since the extra
    // live scalars cost occupancy where syncs are already hidden by many warps.
    if constexpr (VS < 2 && !BUFFERED) {
      for (int j = tid; j < DK; j += THREADS) {
        sh.q[j] *= nq;
        sh.k[j] *= nk;
      }
      __syncthreads();
    }
    const float kfold = (VS >= 2) ? nk : 1.0f;   // compile-time select
    const float qfold = (VS >= 2) ? nq : 1.0f;

    const float4* sq4 = reinterpret_cast<const float4*>(query);
    const float4* sk4 = reinterpret_cast<const float4*>(key);
    const float4* sd4 = reinterpret_cast<const float4*>(decay);
    const float beta = BUFFERED ? prepared[t].beta : sh.beta;

#pragma unroll
    for (int p = 0; p < PASSES_PB; ++p) {
      const int v = v_local + (i_vs * PASSES_PB + p) * VROWS;
      float shk = 0.f;
#pragma unroll
      for (int i = 0; i < KeyVectors; ++i) {
        const int f4 = k_grp + KGRPS * i;
        const float4 d4 = sd4[f4], kk = sk4[f4];
        st[p][i].x *= d4.x; st[p][i].y *= d4.y;
        st[p][i].z *= d4.z; st[p][i].w *= d4.w;
        // At VS=1 the grid is large enough that the fixed FMA chain wins
        // (~1.3-1.8% at bs=32/64).  On the latency-bound VS=2 path it adds
        // ~1% at bs=1, so keep the compiler's original expression there.
        if constexpr (VS < 2) {
          shk = fmaf(st[p][i].w, kk.w,
                     fmaf(st[p][i].z, kk.z,
                          fmaf(st[p][i].y, kk.y,
                               fmaf(st[p][i].x, kk.x, shk))));
        } else {
          shk += st[p][i].x * kk.x + st[p][i].y * kk.y + st[p][i].z * kk.z +
                 st[p][i].w * kk.w;
        }
      }
      shk = bfly_add(shk, KGRPS) * kfold;   // kfold = nk (VS>=2) or 1 (folded)
      const float vn = (value[v] - shk) * beta;
      const float vnk = vn * kfold;         // rank-1: st += vn * (kfold*k)

      float shq = 0.f;
      float state_residual = 0.f, state_terms = 0.f, projection_terms = 0.f;
#pragma unroll
      for (int i = 0; i < KeyVectors; ++i) {
        const int f4 = k_grp + KGRPS * i;
        const float4 kk = sk4[f4], qq = sq4[f4];
        if constexpr (PROTECT) {
          if (native.precision_flags)
            state_terms += fabsf(st[p][i].x) + fabsf(st[p][i].y) +
                           fabsf(st[p][i].z) + fabsf(st[p][i].w) +
                           fabsf(vnk * kk.x) + fabsf(vnk * kk.y) +
                           fabsf(vnk * kk.z) + fabsf(vnk * kk.w);
        }
        st[p][i].x = fmaf(vnk, kk.x, st[p][i].x);
        st[p][i].y = fmaf(vnk, kk.y, st[p][i].y);
        st[p][i].z = fmaf(vnk, kk.z, st[p][i].z);
        st[p][i].w = fmaf(vnk, kk.w, st[p][i].w);
        if constexpr (PROTECT) {
          if (native.precision_flags) {
            state_residual += fabsf(st[p][i].x) + fabsf(st[p][i].y) +
                              fabsf(st[p][i].z) + fabsf(st[p][i].w);
            projection_terms += fabsf(st[p][i].x * qq.x) + fabsf(st[p][i].y * qq.y) +
                                fabsf(st[p][i].z * qq.z) + fabsf(st[p][i].w * qq.w);
          }
        }
        if constexpr (VS < 2) {
          shq = fmaf(st[p][i].w, qq.w,
                     fmaf(st[p][i].z, qq.z,
                          fmaf(st[p][i].y, qq.y,
                               fmaf(st[p][i].x, qq.x, shq))));
        } else {
          shq += st[p][i].x * qq.x + st[p][i].y * qq.y + st[p][i].z * qq.z +
                 st[p][i].w * qq.w;
        }
      }
      shq = bfly_add(shq, KGRPS) * qfold;   // qfold = nq (VS>=2) or 1
      if constexpr (PROTECT) {
        if (native.precision_flags) {
          const float sr = bfly_add(state_residual, 32);
          const float sb = bfly_add(state_terms, 32);
          const float qr = bfly_add(k_grp == 0 ? fabsf(shq) : 0.f, 32);
          const float qb = bfly_add(projection_terms, 32) * fabsf(qfold);
          if (lane == 0) {
            const int first_value = p * VROWS + wid * (32 / KGRPS);
            const int tile = first_value / 32;
            const int part = (first_value % 32) / (32 / KGRPS);
            condition[0][tile][part] = sr;
            condition[1][tile][part] = sb;
            condition[2][tile][part] = qr;
            condition[3][tile][part] = qb;
          }
        }
      }
      if (k_grp == 0 && t < n_tok) {
        if constexpr (MODE == Out::kStage || MODE == Out::kStageWindow16)
          onorm.staging[(long)(bos + t) * H * DIM + head_off + v] = shq;
        else if constexpr (MODE == Out::kNorm)
          reinterpret_cast<float*>(norm_row)[v] = shq;
        else
          out[(long)(bos + t) * H * DIM + head_off + v] = PLA_FLOAT2BF16(shq);
      }
    }
    if constexpr (!BUFFERED) __syncthreads();
    if constexpr (MODE == Out::kNorm) {
      // The block owns the entire row. Invalid and padding rows have already
      // returned, and the next token's preparation barrier protects reuse.
      if (tid < 32)
        onorm_row(out, onorm, (long)(bos + t) * H + i_hv, H, norm_row[tid], tid);
    }
    if constexpr (PROTECT) {
      if (native.precision_flags && tid < 4) {
        float sr = 0.f, sb = 0.f, qr = 0.f, qb = 0.f;
#pragma unroll
        for (int part = 0; part < KGRPS; ++part) {
          sr += condition[0][tid][part];
          sb += condition[1][tid][part];
          qr += condition[2][tid][part];
          qb += condition[3][tid][part];
        }
        if (precision_risk(sr, sb) || precision_risk(qr, qb))
          native.precision_flags[((long)i_n * H + i_hv) * 4 + tid] = 1;
      }
    }
  }
  // recurrent_state is read-only for verify: nothing is written back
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

// verify_steps_kernel<STEPS, VS>:
// D(t,j) = product(d_r, r=j+1..t), Pk_t = D(t,-1)*k_t, Pq_t = D(t,-1)*q_t.
// L[t,j] = dot(k_j*D(t,j), k_t), R[t,j] = dot(k_j*D(t,j), q_t).
// W_t = beta_t * (Pk_t - sum(j<t, L[t,j]*W_j)).
// U_t = beta_t * (v_t  - sum(j<t, L[t,j]*U_j)).
// Qeff_t = Pq_t - sum(j<=t, R[t,j]*W_j).
// bias_t = sum(j<=t, R[t,j]*U_j), out_t = H0*Qeff_t + bias_t.
//
// One 128-thread CTA per (head, request, value split). Everything before the
// state projection is channel-parallel: thread c keeps q/k/decay/v of channel
// c for every step in registers, forms its terms of the L2 norms and of the
// L/R triangles on the pre-norm q/k (the norms scale the reduced sums), and
// runs the elimination for its channel. Each warp reduces all of those terms
// with one transpose-reduce (3 x 31 shuffles at STEPS=8) instead of a
// warp-per-step schedule with two 32-lane butterflies per (t, j) pair; ACU on
// H=4/N=1/STEPS=8 showed that schedule plus the four dependent state rounds
// behind it running as a single-warp latency chain at 0.64% occupancy.
//
// VS > 1 splits the 128 value rows of the state projection over grid.z so a
// small H*N grid reaches more CUs. Every split re-derives the channel phases
// (cheap) but only split 0 writes the rings and conv snapshots. A split CTA
// loads its first state rows right after the slot check, so their DRAM latency
// overlaps the channel phases. EAGER gives VS = 1 the same early rows, at the
// register cost the host weighs in verify_steps_eager.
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

// A packed rectangular head has 64 key channels and 128 value channels.
// Assign one key and an adjacent pair of values to each thread. Both warps
// contribute to the same triangular solve as verify_steps_kernel. The initial
// checkpoint is read only for the final projection.
template <int S, typename StateT = float, typename... Norm>
__global__ __launch_bounds__(64) void verify64_steps(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, BF16* __restrict__ out,
    BF16* __restrict__ ic_q, BF16* __restrict__ ic_k,
    BF16* __restrict__ ic_v, BF16* __restrict__ rawv, BF16* __restrict__ rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu, int H, int L,
    float scale, float lower_bound, VerifyStrides strides,
    const StateT* __restrict__ h0, Norm... norm) {
  constexpr int K = 64, V = 128;
  static_assert(S >= 2 && S <= 10 && sizeof...(Norm) <= 1);
  using Layout = VerifySteps<S>;
  using Pair = __ppu_bfloat162;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = blockIdx.x, n = blockIdx.y;
  const int kc = h * K + tid, vc = 2 * kc, pitch = H * (2 * K + V);
  const auto load_pair = [](const BF16* p) {
    return PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(p));
  };
  const auto store_pair = [](BF16* p, float2 x) {
    *reinterpret_cast<Pair*>(p) = PLA_FLOAT22BF162_RN(x);
  };
  const float4 wq = reinterpret_cast<const float4*>(w_q)[kc];
  const float4 wk = reinterpret_cast<const float4*>(w_k)[kc];
  const float4 w0 = reinterpret_cast<const float4*>(w_v)[vc];
  const float4 w1 = reinterpret_cast<const float4*>(w_v)[vc + 1];
  const float bias = dt_bias[kc], alpha = __expf(a_log[h]);
  const int slot = pla::kda_mtp::checked_index(slot_idx, n);
  const int scratch = pla::kda_mtp::checked_index(scratch_idx, n);
  const int bos = pla::kda_mtp::checked_index(cu, n);
  const int eos = pla::kda_mtp::checked_index(cu, n + 1);
  const auto& replay = strides.replay;
  const int ring = replay.rings.data ? pla::kda_mtp::checked_index(replay.rings, n) : slot;
  if (bos < 0 || eos < bos || eos > replay.tokens || eos - bos != S ||
      slot >= replay.state_slots) return;
  if (slot < 0) {
#pragma unroll
    for (int t = 0; t < S; ++t)
      store_pair(out + (long)(bos + t) * H * V + vc, make_float2(0.f, 0.f));
    return;
  }
  if (ring < 0 || ring >= replay.ring_rows ||
      scratch < 0 || scratch >= replay.scratch_rows) return;

  __shared__ float partial[2][Layout::SUMS], total[Layout::TOTAL];
  __shared__ __align__(16) float qeff[S][K];
  __shared__ __align__(16) float value_bias[S][V];
  __shared__ __align__(16) float result[S][V];
  float q[S], k[S], d[S];
  float2 v[S];
  const long record = ((long)ring * H + h) * L * K + tid;
  // Q/K and V may be slices of separate projections. Scratch capacity
  // can also exceed this launch's step count.
  ic_q += (long)scratch * strides.ic_q.row;
  ic_k += (long)scratch * strides.ic_k.row;
  ic_v += (long)scratch * strides.ic_v.row;
  // Advance by the full 64-bit request offset once. Within the short
  // window the dispatch check guarantees that each token offset fits.
  const auto input = [bos](const BF16* ptr, long step) {
    return ptr + (long)bos * step;
  };
  x_q = input(x_q, strides.x_q);
  x_k = input(x_k, strides.x_k);
  x_v = input(x_v, strides.x_v);
  g_in = input(g_in, strides.g);
  const long history = (long)slot * 3 * pitch;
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
    const float qa = PLA_BF162FLOAT(x_q[t * static_cast<int>(strides.x_q) + kc]);
    const float ka = PLA_BF162FLOAT(x_k[t * static_cast<int>(strides.x_k) + kc]);
    const float2 va = load_pair(x_v + t * static_cast<int>(strides.x_v) + vc);
    const float g = PLA_BF162FLOAT(g_in[t * static_cast<int>(strides.g) + kc]);
    const float gate = lower_bound * ppu_sigmoid(gate_product(alpha, g + bias));
    d[t] = __expf(gate);
    q[t] = conv(qa, cq[0], cq[1], cq[2], wq);
    k[t] = conv(ka, ck[0], ck[1], ck[2], wk);
    v[t] = make_float2(conv(va.x, cv[0].x, cv[1].x, cv[2].x, w0),
                       conv(va.y, cv[0].y, cv[1].y, cv[2].y, w1));
    cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = qa;
    ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ka;
    cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = va;
    rawk[record + t * K] = PLA_FLOAT2BF16(k[t]);
    ring_g[record + t * K] = gate;
    store_pair(rawv + 2 * (record + t * K), v[t]);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const long p = (3 * t + j) * pitch;
      ic_q[p + kc] = PLA_FLOAT2BF16(cq[j]);
      ic_k[p + kc] = PLA_FLOAT2BF16(ck[j]);
      store_pair(ic_v + p + vc, cv[j]);
    }
  }
  if (tid < S) {
    const float beta = ppu_sigmoid(PLA_BF162FLOAT(beta_in[(long)(bos + tid) * strides.beta + h]));
    total[Layout::BETA_OFF + tid] = beta;
    ring_beta[((long)ring * H + h) * L + tid] = beta;
  }

  // Reduce the two norms and the K/K and K/Q triangles together.
  float terms[Layout::SUMS];
#pragma unroll
  for (int t = 0; t < S; ++t) {
    terms[t] = q[t] * q[t];
    terms[S + t] = k[t] * k[t];
    float decay = 1.f;
#pragma unroll
    for (int p = t; p >= 0; --p) {
      if (p < t) decay *= d[p + 1];
      const float kd = k[p] * decay;
      if (p < t) terms[Layout::kk(t, p)] = kd * k[t];
      terms[Layout::kq(t, p)] = kd * q[t];
    }
  }
  group_sums<Layout::SUMS, 32>(terms, lane, [&](int i, float x) { partial[warp][i] = x; });
  __syncthreads();

  // Each warp holds both sets of norms. Round up the loop bound so all
  // lanes participate in every shuffle, including the last partial group.
  const float inv = lane < 2 * S ? rsqrtf(partial[0][lane] + partial[1][lane] + L2_EPS)
                                     * (lane < S ? scale : 1.f) : 0.f;
#pragma unroll
  for (int idx = tid; idx < (Layout::SUMS + 63) / 64 * 64; idx += 64) {
    const bool is_q = idx >= Layout::KQ_OFF;
    const int i = idx - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
    const int row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) +
                    (i >= 21) + (i >= 28) + (i >= 36) + (i >= 45);
    const int col = i < 0 ? 0 : i - row * (row + 1) / 2;
    const float kp = __shfl_sync(0xffffffffu, inv, (S + col) & 31, 32);
    const float qt = __shfl_sync(0xffffffffu, inv, is_q ? row : S + row + 1, 32);
    if (idx < Layout::SUMS)
      total[idx] = idx < 2 * S ? inv : (partial[0][idx] + partial[1][idx]) * kp * qt;
  }
  __syncthreads();

  // Once the triangles are complete k and v can hold the solved updates.
  float cum = 1.f;
#pragma unroll
  for (int t = 0; t < S; ++t) {
    cum *= d[t];
    float uk = cum * k[t] * total[S + t];
    float2 uv = v[t];
#pragma unroll
    for (int p = 0; p < t; ++p) {
      const float l = total[Layout::kk(t, p)];
      uk = fmaf(-l, k[p], uk);
      uv.x = fmaf(-l, v[p].x, uv.x);
      uv.y = fmaf(-l, v[p].y, uv.y);
    }
    const float beta = total[Layout::BETA_OFF + t];
    k[t] = uk * beta;
    v[t] = make_float2(uv.x * beta, uv.y * beta);
    float pq = cum * q[t] * total[t];
    float2 pv = make_float2(0.f, 0.f);
#pragma unroll
    for (int p = 0; p <= t; ++p) {
      const float r = total[Layout::kq(t, p)];
      pq = fmaf(-r, k[p], pq);
      pv.x = fmaf(r, v[p].x, pv.x);
      pv.y = fmaf(r, v[p].y, pv.y);
    }
    qeff[t][tid] = pq;
    reinterpret_cast<float2*>(value_bias[t])[tid] = pv;
  }
  __syncthreads();

  // Eight lanes cover a 64-element state row in two float4 loads each.
  // Project four rows at a time to reuse the query vectors across rows.
  constexpr int Group = 8, Rows = 4, RowStep = 64 / Group, Vec = K / (4 * Group);
  const int kg = tid % Group;
  const StateT* state_base = h0 + (long)slot * replay.state.slot + (long)h * K * V;
#pragma unroll
  for (int row = tid / Group; row < V; row += Rows * RowStep) {
    float4 sv[Rows][Vec];
    if constexpr (sizeof(StateT) == sizeof(BF16)) {
      static_assert(Vec == 2);
      uint4 raw[Rows];
      const int u4_off = bf16_perm_u4_offset<Group>(kg, 0);
#pragma unroll
      for (int p = 0; p < Rows; ++p)
        raw[p] = state_load8_bf16_raw(state_base + (row + p * RowStep) * K + u4_off);
#pragma unroll
      for (int p = 0; p < Rows; ++p)
        bf16_perm_unpack8(raw[p], kg & 1, sv[p][0], sv[p][1]);
    } else {
      const float4* state = reinterpret_cast<const float4*>(state_base);
#pragma unroll
      for (int p = 0; p < Rows; ++p)
#pragma unroll
        for (int i = 0; i < Vec; ++i)
          sv[p][i] = state[(row + p * RowStep) * (K / 4) + kg + i * Group];
    }
    float dot[Rows][S] = {};
#pragma unroll
    for (int i = 0; i < Vec; ++i)
#pragma unroll
      for (int t = 0; t < S; ++t) {
        const float4 u = reinterpret_cast<const float4*>(qeff[t])[kg + i * Group];
#pragma unroll
        for (int p = 0; p < Rows; ++p) {
          const float4 f = sv[p][i];
          dot[p][t] = fmaf(f.w, u.w, fmaf(f.z, u.z,
                      fmaf(f.y, u.y, fmaf(f.x, u.x, dot[p][t]))));
        }
      }
#pragma unroll
    for (int p = 0; p < Rows; ++p)
      group_sums<S, Group>(dot[p], lane, [&](int t, float x) {
        const int j = row + p * RowStep;
        result[t][j] = x + value_bias[t][j];
      });
  }
  __syncthreads();
  if constexpr (sizeof...(Norm)) {
    // Each warp normalizes a different token. Both indices are already
    // known, so the output path needs no row division or remainder.
    const auto& onorm = (norm, ...);
    const int i = lane * 4, ch = h * V + i;
#pragma unroll
    for (int t = warp; t < S; t += 2) {
      const long tok = bos + t;
      const float4 o = reinterpret_cast<const float4*>(result[t])[lane];
      const float rms = rsqrtf(bfly_add(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w, 32) *
                               (1.f / V) + onorm.eps);
      BF16* dst = out + tok * H * V + ch;
      store_pair(dst, make_float2(onorm_value(onorm, tok, ch, i, o.x, rms),
                                  onorm_value(onorm, tok, ch + 1, i + 1, o.y, rms)));
      store_pair(dst + 2, make_float2(onorm_value(onorm, tok, ch + 2, i + 2, o.z, rms),
                                      onorm_value(onorm, tok, ch + 3, i + 3, o.w, rms)));
    }
  } else {
#pragma unroll
    for (int t = 0; t < S; ++t)
      store_pair(out + (long)(bos + t) * H * V + vc, reinterpret_cast<const float2*>(result[t])[tid]);
  }
}

// PPU 1.5 streaming load/store cache-policy helpers (fall back cleanly on ppu_10).
__device__ __forceinline__ void v64n_st_cs_u16(BF16* p, BF16 v) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  const uint16_t bits = *reinterpret_cast<const uint16_t*>(&v);
  asm volatile("ppu.st.cs.u16 [%0], %1;" :: "l"(p), "h"(bits));
#else
  *p = v;
#endif
}

__device__ __forceinline__ void v64n_st_cs_u32(BF16* p, __ppu_bfloat162 v) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  const uint32_t bits = *reinterpret_cast<const uint32_t*>(&v);
  asm volatile("ppu.st.cs.u32 [%0], %1;" :: "l"(p), "r"(bits));
#else
  *reinterpret_cast<__ppu_bfloat162*>(p) = v;
#endif
}

__device__ __forceinline__ void v64n_st_cs_u64(void* p, uint2 v) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  asm volatile("ppu.st.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y));
#else
  *reinterpret_cast<uint2*>(p) = v;
#endif
}

__device__ __forceinline__ void v64n_st_cs_u128(void* p, uint4 v) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  asm volatile("ppu.st.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
  *reinterpret_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ void v64n_st_cs_f32(float* p, float v) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  asm volatile("ppu.st.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
#else
  *p = v;
#endif
}

__device__ __forceinline__ float4 v64n_ld_cg_f4(const float4* p) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  float4 out;
  asm volatile("ppu.ld.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
               : "l"(p));
  return out;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint4 v64n_ld_cg_u4(const uint4* p) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  uint4 out;
  asm volatile("ppu.ld.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(p));
  return out;
#else
  return *p;
#endif
}

// Chunked triangular reduction: keeps per-thread temporary array <= 32 floats
// for all S in [1, 10] (SUMS up to 120), avoiding register spills at S=8..10.
template <int S, int START, int COUNT>
__device__ __forceinline__ void verify64_reduce_chunk(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS]) {
  using Layout = VerifySteps<S>;
  constexpr int END = START + COUNT;
  float terms[COUNT];
#pragma unroll
  for (int t = 0; t < S; ++t) {
    if (t >= START && t < END) terms[t - START] = q[t] * q[t];
    if (S + t >= START && S + t < END) terms[S + t - START] = k[t] * k[t];
    float decay = 1.f;
#pragma unroll
    for (int p = t; p >= 0; --p) {
      if (p < t) decay *= d[p + 1];
      const float kd = k[p] * decay;
      if (p < t) {
        const int kk_idx = Layout::kk(t, p);
        if (kk_idx >= START && kk_idx < END) terms[kk_idx - START] = kd * k[t];
      }
      const int kq_idx = Layout::kq(t, p);
      if (kq_idx >= START && kq_idx < END) terms[kq_idx - START] = kd * q[t];
    }
  }
  group_sums<COUNT, 32>(terms, lane, [&](int i, float x) { partial[warp][START + i] = x; });
}

__device__ __forceinline__ void v64n_st_wb_u16(BF16* p, BF16 v) { *p = v; }

__device__ __forceinline__ void v64n_st_wb_u32(BF16* p, __ppu_bfloat162 v) {
  *reinterpret_cast<__ppu_bfloat162*>(p) = v;
}

__device__ __forceinline__ void v64n_st_wb_u64(void* p, uint2 v) {
  *reinterpret_cast<uint2*>(p) = v;
}

__device__ __forceinline__ void v64n_st_wb_f32(float* p, float v) { *p = v; }

// Helper to emit one 3-BF16 conv window for Q/K (2 stores: u32+u16 or u16+u32)
// and two contiguous 3-BF16 windows for V (3 u32 stores) — zero shuffles,
// zero SMEM, 7 stores/step instead of 12.
template <bool USE_CS>
__device__ __forceinline__ void v64n_store_conv3_qk(
    BF16* base, bool odd, const float (&c)[3]) {
  const int off32 = odd ? 1 : 0;
  const int off16 = odd ? 0 : 2;
  const __ppu_bfloat162 p32 = odd ? PLA_FLOATS2BF162_RN(c[1], c[2])
                                  : PLA_FLOATS2BF162_RN(c[0], c[1]);
  const BF16 p16 = PLA_FLOAT2BF16(odd ? c[0] : c[2]);
  if constexpr (USE_CS) {
    v64n_st_cs_u32(base + off32, p32);
    v64n_st_cs_u16(base + off16, p16);
  } else {
    v64n_st_wb_u32(base + off32, p32);
    v64n_st_wb_u16(base + off16, p16);
  }
}

template <bool USE_CS>
__device__ __forceinline__ void v64n_store_conv6_v(
    BF16* base, const float2 (&c)[3]) {
  const __ppu_bfloat162 p0 = PLA_FLOATS2BF162_RN(c[0].x, c[1].x);
  const __ppu_bfloat162 p1 = PLA_FLOATS2BF162_RN(c[2].x, c[0].y);
  const __ppu_bfloat162 p2 = PLA_FLOATS2BF162_RN(c[1].y, c[2].y);
  if constexpr (USE_CS) {
    v64n_st_cs_u32(base + 0, p0);
    v64n_st_cs_u32(base + 2, p1);
    v64n_st_cs_u32(base + 4, p2);
  } else {
    v64n_st_wb_u32(base + 0, p0);
    v64n_st_wb_u32(base + 2, p1);
    v64n_st_wb_u32(base + 4, p2);
  }
}

template <int S, int T>
__device__ __forceinline__ void verify64_reduce_row(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS]) {
  using Layout = VerifySteps<S>;
  float row_kk[T > 0 ? T : 1];
  float row_kq[T + 1];
  float decay = 1.f;
#pragma unroll
  for (int p = T; p >= 0; --p) {
    if (p < T) decay *= d[p + 1];
    const float kd = k[p] * decay;
    if (p < T) row_kk[p] = kd * k[T];
    row_kq[p] = kd * q[T];
  }
  if constexpr (T > 0) {
    group_sums<T, 32>(row_kk, lane, [&](int p, float x) {
      partial[warp][Layout::kk(T, p)] = x;
    });
  }
  group_sums<T + 1, 32>(row_kq, lane, [&](int p, float x) {
    partial[warp][Layout::kq(T, p)] = x;
  });
}

template <int S, std::size_t... Is>
__device__ __forceinline__ void verify64_reduce_rows(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS],
    std::index_sequence<Is...>) {
  (verify64_reduce_row<S, static_cast<int>(Is)>(q, k, d, lane, warp, partial), ...);
}

template <int S, int CHUNK = 32>
__device__ __forceinline__ void verify64_reduce_terms_chunked(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS]) {
  constexpr int SUMS = VerifySteps<S>::SUMS;
  if constexpr (SUMS <= 32) {
    verify64_reduce_chunk<S, 0, SUMS>(q, k, d, lane, warp, partial);
  } else if constexpr (SUMS <= 64) {
    verify64_reduce_chunk<S, 0, 32>(q, k, d, lane, warp, partial);
    verify64_reduce_chunk<S, 32, SUMS - 32>(q, k, d, lane, warp, partial);
  } else if constexpr (SUMS <= 96) {
    verify64_reduce_chunk<S, 0, 32>(q, k, d, lane, warp, partial);
    verify64_reduce_chunk<S, 32, 32>(q, k, d, lane, warp, partial);
    verify64_reduce_chunk<S, 64, SUMS - 64>(q, k, d, lane, warp, partial);
  } else {
    verify64_reduce_chunk<S, 0, 32>(q, k, d, lane, warp, partial);
    verify64_reduce_chunk<S, 32, 32>(q, k, d, lane, warp, partial);
    verify64_reduce_chunk<S, 64, 32>(q, k, d, lane, warp, partial);
    verify64_reduce_chunk<S, 96, SUMS - 96>(q, k, d, lane, warp, partial);
  }
}

// Single-pass row-batched triangular reduction: computes decay *= d[p+1] and
// kd = k[p] * decay ONCE per (t, p) pair (3x fewer FMAs at S=8..10 vs 3-chunk)
// while keeping per-thread temp arrays <= 2*S <= 20 floats.
template <int S, bool ROW_RED>
__device__ __forceinline__ void verify64_reduce_terms_v2(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS]) {
  if constexpr (ROW_RED && S >= 5) {
    {
      float norms[2 * S];
#pragma unroll
      for (int t = 0; t < S; ++t) {
        norms[t] = q[t] * q[t];
        norms[S + t] = k[t] * k[t];
      }
      group_sums<2 * S, 32>(norms, lane, [&](int i, float x) { partial[warp][i] = x; });
    }
    verify64_reduce_rows<S>(q, k, d, lane, warp, partial, std::make_index_sequence<S>{});
  } else {
    verify64_reduce_terms_chunked<S, 32>(q, k, d, lane, warp, partial);
  }
}

// TensorCell Gen2 warp-level MMA helpers (zero-shuffle column-paired layout).
__device__ __forceinline__ void v64n_mma_m16n8k8_f32(
    float& d0, float& d1, float& d2, float& d3,
    float a0, float a1, float a2, float a3,
    float b0, float b1) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  uint32_t ua0 = __float_as_uint(a0), ua1 = __float_as_uint(a1);
  uint32_t ua2 = __float_as_uint(a2), ua3 = __float_as_uint(a3);
  uint32_t ub0 = __float_as_uint(b0), ub1 = __float_as_uint(b1);
  uint32_t uc0 = __float_as_uint(d0), uc1 = __float_as_uint(d1);
  uint32_t uc2 = __float_as_uint(d2), uc3 = __float_as_uint(d3);
  uint32_t ud0, ud1, ud2, ud3;
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.f32.f32.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
      : "=r"(ud0), "=r"(ud1), "=r"(ud2), "=r"(ud3)
      : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3),
        "r"(ub0), "r"(ub1),
        "r"(uc0), "r"(uc1), "r"(uc2), "r"(uc3));
  d0 = __uint_as_float(ud0); d1 = __uint_as_float(ud1);
  d2 = __uint_as_float(ud2); d3 = __uint_as_float(ud3);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void v64n_mma_m16n16k8_f32(
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7,
    float a0, float a1, float a2, float a3,
    float b0, float b1, float b2, float b3) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  uint32_t ua0 = __float_as_uint(a0), ua1 = __float_as_uint(a1);
  uint32_t ua2 = __float_as_uint(a2), ua3 = __float_as_uint(a3);
  uint32_t ub0 = __float_as_uint(b0), ub1 = __float_as_uint(b1);
  uint32_t ub2 = __float_as_uint(b2), ub3 = __float_as_uint(b3);
  uint32_t uc0 = __float_as_uint(d0), uc1 = __float_as_uint(d1);
  uint32_t uc2 = __float_as_uint(d2), uc3 = __float_as_uint(d3);
  uint32_t uc4 = __float_as_uint(d4), uc5 = __float_as_uint(d5);
  uint32_t uc6 = __float_as_uint(d6), uc7 = __float_as_uint(d7);
  uint32_t ud0, ud1, ud2, ud3, ud4, ud5, ud6, ud7;
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.f32.f32.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},{%12,%13,%14,%15},"
      "{%16,%17,%18,%19,%20,%21,%22,%23};\n"
      : "=r"(ud0), "=r"(ud1), "=r"(ud2), "=r"(ud3),
        "=r"(ud4), "=r"(ud5), "=r"(ud6), "=r"(ud7)
      : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3),
        "r"(ub0), "r"(ub1), "r"(ub2), "r"(ub3),
        "r"(uc0), "r"(uc1), "r"(uc2), "r"(uc3),
        "r"(uc4), "r"(uc5), "r"(uc6), "r"(uc7));
  d0 = __uint_as_float(ud0); d1 = __uint_as_float(ud1);
  d2 = __uint_as_float(ud2); d3 = __uint_as_float(ud3);
  d4 = __uint_as_float(ud4); d5 = __uint_as_float(ud5);
  d6 = __uint_as_float(ud6); d7 = __uint_as_float(ud7);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)d4; (void)d5; (void)d6; (void)d7;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)b2; (void)b3;
#endif
}

// Compile-time zero-recompute range batch for verify64_reduce_terms_part:
// computes decay *= d[p+1] and kd = k[p] * decay EXACTLY ONCE per (t, p).
template <int S, int T0, int T1>
__device__ __forceinline__ void verify64_reduce_t_range(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS]) {
  using Layout = VerifySteps<S>;
  constexpr int kStart = Layout::KK_OFF + T0 * (T0 - 1) / 2;
  constexpr int kKKCount = T1 * (T1 - 1) / 2 - T0 * (T0 - 1) / 2;
  constexpr int kKQStart = Layout::KQ_OFF + T0 * (T0 + 1) / 2;
  constexpr int kKQCount = T1 * (T1 + 1) / 2 - T0 * (T0 + 1) / 2;
  constexpr int kTotal = kKKCount + kKQCount;
  float terms[kTotal];
#pragma unroll
  for (int t = T0; t < T1; ++t) {
    float decay = 1.f;
#pragma unroll
    for (int p = t; p >= 0; --p) {
      if (p < t) decay *= d[p + 1];
      const float kd = k[p] * decay;
      if (p < t) terms[Layout::kk(t, p) - kStart] = kd * k[t];
      terms[kKKCount + (Layout::kq(t, p) - kKQStart)] = kd * q[t];
    }
  }
  group_sums<kTotal, 32>(terms, lane, [&](int i, float x) {
    const int dst = i < kKKCount ? (kStart + i) : (kKQStart + (i - kKKCount));
    partial[warp][dst] = x;
  });
}

// Zero-recompute partitioned reduction for all S in [1..10]:
//   S<=4: single batch (SUMS<=24)
//   S>=5: norms + [0..4)(16) + [4..min(S,6))(9..20) + [6..min(S,8))(13..28) + [8](17) + [9](19)
template <int S>
__device__ __forceinline__ void verify64_reduce_terms_part(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS]) {
  if constexpr (S <= 4) {
    verify64_reduce_terms_chunked<S, 32>(q, k, d, lane, warp, partial);
  } else {
    {
      float norms[2 * S];
#pragma unroll
      for (int t = 0; t < S; ++t) {
        norms[t] = q[t] * q[t];
        norms[S + t] = k[t] * k[t];
      }
      group_sums<2 * S, 32>(norms, lane, [&](int i, float x) { partial[warp][i] = x; });
    }
    verify64_reduce_t_range<S, 0, 4>(q, k, d, lane, warp, partial);
    verify64_reduce_t_range<S, 4, (S < 6 ? S : 6)>(q, k, d, lane, warp, partial);
    if constexpr (S >= 7)
      verify64_reduce_t_range<S, 6, (S < 8 ? S : 8)>(q, k, d, lane, warp, partial);
    if constexpr (S >= 9)
      verify64_reduce_t_range<S, 8, 9>(q, k, d, lane, warp, partial);
    if constexpr (S >= 10)
      verify64_reduce_t_range<S, 9, 10>(q, k, d, lane, warp, partial);
  }
}

// CONV_MODE:
//   0 = 12x scalar st.cs.u16 (.kp4)
//   3 = 7-store vectorized st.cs.u32/u16 (.kp4)
//   4 = 7-store vectorized normal cacheable store
//   5 = 12x scalar normal cacheable store
// TC_MODE:
//   0 = FALU state projection
//   1 = tc02 FP32 MMA (m16n8k8 for S<=8, m16n16k8 for S=9..10)
//   2 = tc02 TF32 MMA (m16n8k8, S<=8)
template <int S, int VS, int ProjRows, bool Prefetch, bool CONV_SD, int CONV_MODE,
          int GROUP = 8, bool SPILL_V = false, bool SWAP_GRID = false, bool OUT_CS = true,
          int TC_MODE = 0>
__global__ __launch_bounds__(64) void verify64_native(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, BF16* __restrict__ out,
    BF16* __restrict__ ic_q, BF16* __restrict__ ic_k,
    BF16* __restrict__ ic_v, BF16* __restrict__ rawv, BF16* __restrict__ rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg cu, int H, int L,
    float scale, float lower_bound, VerifyStrides strides,
    const float* __restrict__ h0, NativeVerify native) {
  constexpr int K = 64, K_PAD = (S <= 8) ? 80 : K, V = 128, V_PAD = V + 4;
  constexpr int ROWS = V / VS;
  constexpr int kRowStep = 64 / GROUP;
  static_assert(S >= 1 && S <= 10 && (VS == 1 || VS == 2 || VS == 4 || VS == 8));
  static_assert(GROUP == 4 || GROUP == 8);
  static_assert(ROWS % (ProjRows * kRowStep) == 0);
  using Layout = VerifySteps<S>;
  using Pair = __ppu_bfloat162;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = SWAP_GRID ? blockIdx.y : blockIdx.x;
  const int n = SWAP_GRID ? blockIdx.x : blockIdx.y;
  const int row0 = (VS == 1) ? 0 : static_cast<int>(blockIdx.z) * ROWS;
  const bool writer = (VS == 1) || (blockIdx.z == 0);
  const bool odd = (tid & 1) != 0;

  const auto read_index = [](IndexArg arg, int i) -> int64_t {
    return arg.wide ? static_cast<const int64_t*>(arg.data)[i * arg.stride]
                    : static_cast<const int*>(arg.data)[i * arg.stride];
  };
  const int64_t begin = read_index(cu, n);
  const int64_t end = read_index(cu, n + 1);
  const int64_t source = read_index(slot_idx, n);
  if (read_index(cu, 0) != 0 || begin < 0 || end < begin ||
      end > native.tokens || end - begin > S || begin == end ||
      source >= native.slots) return;

  const int bos = static_cast<int>(begin);
  const int n_tok = static_cast<int>(end - begin);
  const int slot = source <= native.null_block_id ? -1 : static_cast<int>(source);
  const int kc = h * K + tid, vc_local = 2 * tid, vc = h * V + vc_local;

  const bool out_pair_ok = (reinterpret_cast<uintptr_t>(out) & 3u) == 0;
  const auto store_pair = [](BF16* p, float2 x) {
    *reinterpret_cast<Pair*>(p) = PLA_FLOAT22BF162_RN(x);
  };
  if (slot < 0) {
    if (VS == 1 || (vc_local >= row0 && vc_local < row0 + ROWS)) {
      if (out_pair_ok) {
#pragma unroll
        for (int t = 0; t < S; ++t) {
          if (t < n_tok) store_pair(out + (long)(bos + t) * H * V + vc, make_float2(0.f, 0.f));
        }
      } else {
        for (int t = 0; t < n_tok; ++t) {
          BF16* dst = out + (long)(bos + t) * H * V + vc;
          dst[0] = PLA_FLOAT2BF16(0.f);
          dst[1] = PLA_FLOAT2BF16(0.f);
        }
      }
    }
    return;
  }

  const float4 wq = reinterpret_cast<const float4*>(w_q)[kc];
  const float4 wk = reinterpret_cast<const float4*>(w_k)[kc];
  const float4 w0 = reinterpret_cast<const float4*>(w_v)[vc];
  const float4 w1 = reinterpret_cast<const float4*>(w_v)[vc + 1];
  const float bias = dt_bias[kc], alpha = __expf(a_log[h]);

  __shared__ float partial[2][Layout::SUMS], total[Layout::TOTAL];
  __shared__ __align__(16) float qeff[S][K_PAD];
  __shared__ __align__(16) float value_bias[S][V_PAD];

  const long record_base = ((long)n * H + h) * L;
  BF16* rawk_p = rawk + record_base * K + tid;
  float* ring_g_p = ring_g + record_base * K + tid;
  BF16* rawv_p = rawv + record_base * V + vc_local;

  const long ic_step = strides.ic_q.step;
  BF16* ic_q_p = ic_q + (long)n * strides.ic_q.row + (long)kc * 3;
  BF16* ic_k_p = ic_k + (long)n * strides.ic_k.row + (long)kc * 3;
  BF16* ic_v_p = ic_v + (long)n * strides.ic_v.row + (long)vc * 3;

  const long xq_s = strides.x_q;
  const long xk_s = strides.x_k;
  const long xv_s = strides.x_v;
  const long g_s = strides.g;
  const BF16* x_q_p = x_q + (long)bos * xq_s + kc;
  const BF16* x_k_p = x_k + (long)bos * xk_s + kc;
  const BF16* x_v_p = x_v + (long)bos * xv_s + vc;
  const BF16* g_p = g_in + (long)bos * g_s + kc;

  const bool xv_pair_ok = ((reinterpret_cast<uintptr_t>(x_v_p) |
                            static_cast<uintptr_t>(xv_s * 2)) & 3u) == 0;
  const bool ic_u32_ok = (CONV_MODE == 3 || CONV_MODE == 4) &&
      ((reinterpret_cast<uintptr_t>(ic_q) |
        reinterpret_cast<uintptr_t>(ic_k) |
        reinterpret_cast<uintptr_t>(ic_v) |
        static_cast<uintptr_t>(strides.ic_q.row * 2) |
        static_cast<uintptr_t>(ic_step * 2)) & 3u) == 0;

  float cq[3], ck[3];
  float2 cv[3];
  if constexpr (CONV_SD) {
    const long cs_slot_off = (long)slot * strides.cs_q.slot;
    const long cs_win = strides.cs_q.window;
    const bool csv_pair_ok = ((reinterpret_cast<uintptr_t>(cs_v) |
                               static_cast<uintptr_t>(strides.cs_v.slot * 2) |
                               static_cast<uintptr_t>(strides.cs_v.window * 2)) & 3u) == 0;
    if (csv_pair_ok) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const long row_off = cs_slot_off + (long)j * cs_win;
        cq[j] = PLA_BF162FLOAT(cs_q[row_off + kc]);
        ck[j] = PLA_BF162FLOAT(cs_k[row_off + kc]);
        cv[j] = PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(cs_v + row_off + vc));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const long row_off = cs_slot_off + (long)j * cs_win;
        cq[j] = PLA_BF162FLOAT(cs_q[row_off + kc]);
        ck[j] = PLA_BF162FLOAT(cs_k[row_off + kc]);
        const BF16* pv = cs_v + row_off + vc;
        cv[j] = make_float2(PLA_BF162FLOAT(pv[0]), PLA_BF162FLOAT(pv[1]));
      }
    }
  } else {
    const long cs_slot_off = (long)slot * strides.cs_q.slot;
    const long cs_ch = strides.cs_q.channel;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      cq[j] = PLA_BF162FLOAT(cs_q[cs_slot_off + (long)kc * cs_ch + j]);
      ck[j] = PLA_BF162FLOAT(cs_k[cs_slot_off + (long)kc * cs_ch + j]);
      cv[j].x = PLA_BF162FLOAT(cs_v[cs_slot_off + (long)vc * cs_ch + j]);
      cv[j].y = PLA_BF162FLOAT(cs_v[cs_slot_off + (long)(vc + 1) * cs_ch + j]);
    }
  }

  const auto conv = [](float x, float a, float b, float c, float4 w) {
    float y = x * w.w;
    y += a * w.x;
    y += b * w.y;
    y += c * w.z;
    return ppu_silu(y);
  };

  auto emit_conv_step = [&](BF16* pq, BF16* pk, BF16* pv) __attribute__((always_inline)) {
    if constexpr (CONV_MODE == 3 || CONV_MODE == 4) {
      constexpr bool USE_CS = (CONV_MODE == 3);
      if (ic_u32_ok) {
        v64n_store_conv3_qk<USE_CS>(pq, odd, cq);
        v64n_store_conv3_qk<USE_CS>(pk, odd, ck);
        v64n_store_conv6_v<USE_CS>(pv, cv);
        return;
      }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if constexpr (CONV_MODE == 4 || CONV_MODE == 5) {
        v64n_st_wb_u16(pq + j, PLA_FLOAT2BF16(cq[j]));
        v64n_st_wb_u16(pk + j, PLA_FLOAT2BF16(ck[j]));
        v64n_st_wb_u16(pv + j, PLA_FLOAT2BF16(cv[j].x));
        v64n_st_wb_u16(pv + 3 + j, PLA_FLOAT2BF16(cv[j].y));
      } else {
        v64n_st_cs_u16(pq + j, PLA_FLOAT2BF16(cq[j]));
        v64n_st_cs_u16(pk + j, PLA_FLOAT2BF16(ck[j]));
        v64n_st_cs_u16(pv + j, PLA_FLOAT2BF16(cv[j].x));
        v64n_st_cs_u16(pv + 3 + j, PLA_FLOAT2BF16(cv[j].y));
      }
    }
  };

  float q[S], k[S], d[S];
  float2 v[SPILL_V ? 1 : S];
#pragma unroll
  for (int t = 0; t < S; ++t) {
    if (t < n_tok) {
      const float qa = PLA_BF162FLOAT(*x_q_p);
      const float ka = PLA_BF162FLOAT(*x_k_p);
      const float2 va = xv_pair_ok ? PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(x_v_p))
                                   : make_float2(PLA_BF162FLOAT(x_v_p[0]), PLA_BF162FLOAT(x_v_p[1]));
      const float g = PLA_BF162FLOAT(*g_p);
      x_q_p += xq_s; x_k_p += xk_s; x_v_p += xv_s; g_p += g_s;
      const float gate = lower_bound * ppu_sigmoid(gate_product(alpha, g + bias));
      d[t] = __expf(gate);
      q[t] = conv(qa, cq[0], cq[1], cq[2], wq);
      k[t] = conv(ka, ck[0], ck[1], ck[2], wk);
      const float2 vt = make_float2(conv(va.x, cv[0].x, cv[1].x, cv[2].x, w0),
                                    conv(va.y, cv[0].y, cv[1].y, cv[2].y, w1));
      if constexpr (SPILL_V) {
        reinterpret_cast<float2*>(value_bias[t])[tid] = vt;
      } else {
        v[t] = vt;
      }
      cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = qa;
      ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ka;
      cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = va;
      if (writer) {
        if constexpr (CONV_MODE == 4 || CONV_MODE == 5) {
          v64n_st_wb_u16(rawk_p, PLA_FLOAT2BF16(k[t]));
          v64n_st_wb_f32(ring_g_p, gate);
          v64n_st_wb_u32(rawv_p, PLA_FLOAT22BF162_RN(vt));
        } else {
          v64n_st_cs_u16(rawk_p, PLA_FLOAT2BF16(k[t]));
          v64n_st_cs_f32(ring_g_p, gate);
          v64n_st_cs_u32(rawv_p, PLA_FLOAT22BF162_RN(vt));
        }
        rawk_p += K; ring_g_p += K; rawv_p += V;
        emit_conv_step(ic_q_p, ic_k_p, ic_v_p);
        ic_q_p += ic_step; ic_k_p += ic_step; ic_v_p += ic_step;
      }
    } else {
      q[t] = 0.f; k[t] = 0.f; d[t] = 1.f;
      if constexpr (SPILL_V) {
        reinterpret_cast<float2*>(value_bias[t])[tid] = make_float2(0.f, 0.f);
      } else {
        v[t] = make_float2(0.f, 0.f);
      }
    }
  }
  if (tid < S) {
    if (tid < n_tok) {
      const float beta = ppu_sigmoid(PLA_BF162FLOAT(beta_in[(long)(bos + tid) * strides.beta + h]));
      total[Layout::BETA_OFF + tid] = beta;
      if (writer) {
        if constexpr (CONV_MODE == 4 || CONV_MODE == 5)
          v64n_st_wb_f32(ring_beta + record_base + tid, beta);
        else
          v64n_st_cs_f32(ring_beta + record_base + tid, beta);
      }
    } else {
      total[Layout::BETA_OFF + tid] = 0.f;
    }
  }

  verify64_reduce_terms_part<S>(q, k, d, lane, warp, partial);
  __syncthreads();

  if constexpr (S == 1) {
    if (tid == 0) {
      const float inv_q = rsqrtf(partial[0][0] + partial[1][0] + L2_EPS) * scale;
      const float inv_k = rsqrtf(partial[0][1] + partial[1][1] + L2_EPS);
      total[0] = inv_q;
      total[1] = inv_k;
      total[2] = (partial[0][2] + partial[1][2]) * inv_k * inv_q;
    }
  } else {
    const float inv = lane < 2 * S
        ? rsqrtf(partial[0][lane] + partial[1][lane] + L2_EPS) * (lane < S ? scale : 1.f)
        : 0.f;
#pragma unroll
    for (int idx = tid; idx < (Layout::SUMS + 63) / 64 * 64; idx += 64) {
      const bool is_q = idx >= Layout::KQ_OFF;
      const int i = idx - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
      const int row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) +
                      (i >= 21) + (i >= 28) + (i >= 36) + (i >= 45);
      const int col = i < 0 ? 0 : i - row * (row + 1) / 2;
      const float kp = __shfl_sync(0xffffffffu, inv, (S + col) & 31, 32);
      const float qt = __shfl_sync(0xffffffffu, inv, is_q ? row : S + row + 1, 32);
      if (idx < Layout::SUMS)
        total[idx] = idx < 2 * S ? inv : (partial[0][idx] + partial[1][idx]) * kp * qt;
    }
  }
  __syncthreads();

  if constexpr (SPILL_V) {
    // Load solved v back out of value_bias only if needed? No: store solved v
    // back into value_bias[t] after reading raw v, wait: we need raw v[0..t-1]
    // to compute uv and pv, so reading from value_bias[p] works in-place if we
    // overwrite value_bias[t] with solved v[t] first, then compute pv in a
    // second pass! Zero extra SMEM, zero v[S] register array!
    float cum = 1.f;
#pragma unroll
    for (int t = 0; t < S; ++t) {
      cum *= d[t];
      float uk = cum * k[t] * total[S + t];
      float2 uv = reinterpret_cast<const float2*>(value_bias[t])[tid];
#pragma unroll
      for (int p = 0; p < t; ++p) {
        const float l = total[Layout::kk(t, p)];
        uk = fmaf(-l, k[p], uk);
        const float2 vp = reinterpret_cast<const float2*>(value_bias[p])[tid];
        uv.x = fmaf(-l, vp.x, uv.x);
        uv.y = fmaf(-l, vp.y, uv.y);
      }
      const float beta = total[Layout::BETA_OFF + t];
      k[t] = uk * beta;
      reinterpret_cast<float2*>(value_bias[t])[tid] = make_float2(uv.x * beta, uv.y * beta);
      float pq = cum * q[t] * total[t];
#pragma unroll
      for (int p = 0; p <= t; ++p) {
        pq = fmaf(-total[Layout::kq(t, p)], k[p], pq);
      }
      qeff[t][tid] = pq;
    }
    // Now compute pv in reverse order (t = S-1 .. 0) so solved v[0..t] stay
    // intact until overwritten by pv[t]!
#pragma unroll
    for (int t = S - 1; t >= 0; --t) {
      float2 pv = make_float2(0.f, 0.f);
#pragma unroll
      for (int p = 0; p <= t; ++p) {
        const float r = total[Layout::kq(t, p)];
        const float2 vp = reinterpret_cast<const float2*>(value_bias[p])[tid];
        pv.x = fmaf(r, vp.x, pv.x);
        pv.y = fmaf(r, vp.y, pv.y);
      }
      reinterpret_cast<float2*>(value_bias[t])[tid] = pv;
    }
  } else {
    float cum = 1.f;
#pragma unroll
    for (int t = 0; t < S; ++t) {
      cum *= d[t];
      float uk = cum * k[t] * total[S + t];
      float2 uv = v[t];
#pragma unroll
      for (int p = 0; p < t; ++p) {
        const float l = total[Layout::kk(t, p)];
        uk = fmaf(-l, k[p], uk);
        uv.x = fmaf(-l, v[p].x, uv.x);
        uv.y = fmaf(-l, v[p].y, uv.y);
      }
      const float beta = total[Layout::BETA_OFF + t];
      k[t] = uk * beta;
      v[t] = make_float2(uv.x * beta, uv.y * beta);
      float pq = cum * q[t] * total[t];
      float2 pv = make_float2(0.f, 0.f);
#pragma unroll
      for (int p = 0; p <= t; ++p) {
        const float r = total[Layout::kq(t, p)];
        pq = fmaf(-r, k[p], pq);
        pv.x = fmaf(r, v[p].x, pv.x);
        pv.y = fmaf(r, v[p].y, pv.y);
      }
      qeff[t][tid] = pq;
      reinterpret_cast<float2*>(value_bias[t])[tid] = pv;
    }
  }
  __syncthreads();

  // Software-pipelined .kp2 state projection over [row0, row0 + ROWS).
  constexpr int Group = GROUP, Rows = ProjRows, RowStep = kRowStep, Vec = K / (4 * Group);
  constexpr int kPasses = ROWS / (Rows * RowStep);
  const int kg = tid % Group;
  const int r_base = row0 + (tid / Group);
  const float4* state = reinterpret_cast<const float4*>(
      h0 + (long)slot * native.state_slot_stride + (long)h * K * V);

  if constexpr (TC_MODE != 0 && VS == 1) {
    // TensorCell Gen2 warp-level MMA projection (64T = 2 warps, 4 M-tiles x 16 rows/warp).
    const int g = lane >> 2;  // 0..7
    const int c = lane & 3;   // 0..3
    const int warp_m0 = warp * 64;
    if constexpr (S <= 8) {
      const int n0 = 2 * c;
      const int n1 = 2 * c + 1;
      float acc[4][4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int m0 = warp_m0 + mt * 16 + g;
        const int m1 = m0 + 8;
        acc[mt][0] = (n0 < S) ? value_bias[n0][m0] : 0.f;
        acc[mt][1] = (n1 < S) ? value_bias[n1][m0] : 0.f;
        acc[mt][2] = (n0 < S) ? value_bias[n0][m1] : 0.f;
        acc[mt][3] = (n1 < S) ? value_bias[n1][m1] : 0.f;
      }
      const bool n_in = g < S;
#pragma unroll
      for (int k16 = 0; k16 < K; k16 += 16) {
        const float4 qb = n_in ? reinterpret_cast<const float4*>(qeff[g])[k16 / 4 + c]
                               : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 f0_cur = v64n_ld_cg_f4(state + (warp_m0 + g) * (K / 4) + (k16 / 4) + c);
        float4 f1_cur = v64n_ld_cg_f4(state + (warp_m0 + 8 + g) * (K / 4) + (k16 / 4) + c);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          float4 f0_nxt, f1_nxt;
          if (mt < 3) {
            const int nm = warp_m0 + (mt + 1) * 16 + g;
            f0_nxt = v64n_ld_cg_f4(state + nm * (K / 4) + (k16 / 4) + c);
            f1_nxt = v64n_ld_cg_f4(state + (nm + 8) * (K / 4) + (k16 / 4) + c);
          }
          if constexpr (TC_MODE == 1) {
            v64n_mma_m16n8k8_f32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                 f0_cur.x, f1_cur.x, f0_cur.y, f1_cur.y, qb.x, qb.y);
            v64n_mma_m16n8k8_f32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                 f0_cur.z, f1_cur.z, f0_cur.w, f1_cur.w, qb.z, qb.w);
          }
          if (mt < 3) { f0_cur = f0_nxt; f1_cur = f1_nxt; }
        }
      }
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int m0 = warp_m0 + mt * 16 + g;
        const int m1 = m0 + 8;
        if (n0 < S) { value_bias[n0][m0] = acc[mt][0]; value_bias[n0][m1] = acc[mt][2]; }
        if (n1 < S) { value_bias[n1][m0] = acc[mt][1]; value_bias[n1][m1] = acc[mt][3]; }
      }
    } else {
      const int n0 = 2 * c, n1 = 2 * c + 1;
      const int n2 = 8 + 2 * c, n3 = 8 + 2 * c + 1;
      float acc[4][8];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int m0 = warp_m0 + mt * 16 + g;
        const int m1 = m0 + 8;
        acc[mt][0] = (n0 < S) ? value_bias[n0][m0] : 0.f;
        acc[mt][1] = (n1 < S) ? value_bias[n1][m0] : 0.f;
        acc[mt][2] = (n0 < S) ? value_bias[n0][m1] : 0.f;
        acc[mt][3] = (n1 < S) ? value_bias[n1][m1] : 0.f;
        acc[mt][4] = (n2 < S) ? value_bias[n2][m0] : 0.f;
        acc[mt][5] = (n3 < S) ? value_bias[n3][m0] : 0.f;
        acc[mt][6] = (n2 < S) ? value_bias[n2][m1] : 0.f;
        acc[mt][7] = (n3 < S) ? value_bias[n3][m1] : 0.f;
      }
      const bool n_hi = (g + 8) < S;
#pragma unroll
      for (int k16 = 0; k16 < K; k16 += 16) {
        const float4 qb_lo = reinterpret_cast<const float4*>(qeff[g])[k16 / 4 + c];
        const float4 qb_hi = n_hi ? reinterpret_cast<const float4*>(qeff[g + 8])[k16 / 4 + c]
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int m_base = warp_m0 + mt * 16 + g;
          float4 f0 = v64n_ld_cg_f4(state + m_base * (K / 4) + (k16 / 4) + c);
          float4 f1 = v64n_ld_cg_f4(state + (m_base + 8) * (K / 4) + (k16 / 4) + c);
          v64n_mma_m16n16k8_f32(
              acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
              acc[mt][4], acc[mt][5], acc[mt][6], acc[mt][7],
              f0.x, f1.x, f0.y, f1.y, qb_lo.x, qb_lo.y, qb_hi.x, qb_hi.y);
          v64n_mma_m16n16k8_f32(
              acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
              acc[mt][4], acc[mt][5], acc[mt][6], acc[mt][7],
              f0.z, f1.z, f0.w, f1.w, qb_lo.z, qb_lo.w, qb_hi.z, qb_hi.w);
        }
      }
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int m0 = warp_m0 + mt * 16 + g;
        const int m1 = m0 + 8;
        if (n0 < S) { value_bias[n0][m0] = acc[mt][0]; value_bias[n0][m1] = acc[mt][2]; }
        if (n1 < S) { value_bias[n1][m0] = acc[mt][1]; value_bias[n1][m1] = acc[mt][3]; }
        if (n2 < S) { value_bias[n2][m0] = acc[mt][4]; value_bias[n2][m1] = acc[mt][6]; }
        if (n3 < S) { value_bias[n3][m0] = acc[mt][5]; value_bias[n3][m1] = acc[mt][7]; }
      }
    }
  } else {
  float4 sv_cur[Rows][Vec];
#pragma unroll
  for (int p = 0; p < Rows; ++p)
#pragma unroll
    for (int i = 0; i < Vec; ++i)
      sv_cur[p][i] = v64n_ld_cg_f4(state + (r_base + p * RowStep) * (K / 4) + kg + i * Group);

#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = r_base + pass * (Rows * RowStep);
    float4 sv_nxt[Rows][Vec];
    if constexpr (Prefetch) {
      if (pass + 1 < kPasses) {
        const int nxt_row = row + Rows * RowStep;
#pragma unroll
        for (int p = 0; p < Rows; ++p)
#pragma unroll
          for (int i = 0; i < Vec; ++i)
            sv_nxt[p][i] =
                v64n_ld_cg_f4(state + (nxt_row + p * RowStep) * (K / 4) + kg + i * Group);
      }
    }
    float dot[Rows][S] = {};
#pragma unroll
    for (int i = 0; i < Vec; ++i)
#pragma unroll
      for (int t = 0; t < S; ++t) {
        const float4 u = reinterpret_cast<const float4*>(qeff[t])[kg + i * Group];
#pragma unroll
        for (int p = 0; p < Rows; ++p) {
          const float4 f = sv_cur[p][i];
          dot[p][t] = fmaf(f.w, u.w, fmaf(f.z, u.z,
                      fmaf(f.y, u.y, fmaf(f.x, u.x, dot[p][t]))));
        }
      }
    if constexpr (!Prefetch) {
      if (pass + 1 < kPasses) {
        const int nxt_row = row + Rows * RowStep;
#pragma unroll
        for (int p = 0; p < Rows; ++p)
#pragma unroll
          for (int i = 0; i < Vec; ++i)
            sv_cur[p][i] =
                v64n_ld_cg_f4(state + (nxt_row + p * RowStep) * (K / 4) + kg + i * Group);
      }
    }
#pragma unroll
    for (int p = 0; p < Rows; ++p)
      group_sums<S, Group>(dot[p], lane, [&](int t, float x) {
        value_bias[t][row + p * RowStep] += x;
      });
    if constexpr (Prefetch) {
      if (pass + 1 < kPasses) {
#pragma unroll
        for (int p = 0; p < Rows; ++p)
#pragma unroll
          for (int i = 0; i < Vec; ++i)
            sv_cur[p][i] = sv_nxt[p][i];
      }
    }
  }
  }
  __syncthreads();

  if (VS == 1 || (vc_local >= row0 && vc_local < row0 + ROWS)) {
    if (out_pair_ok) {
#pragma unroll
      for (int t = 0; t < S; ++t) {
        if (t < n_tok) {
          const __ppu_bfloat162 packed =
              PLA_FLOAT22BF162_RN(reinterpret_cast<const float2*>(value_bias[t])[tid]);
          if constexpr (OUT_CS)
            v64n_st_cs_u32(out + (long)(bos + t) * H * V + vc, packed);
          else
            v64n_st_wb_u32(out + (long)(bos + t) * H * V + vc, packed);
        }
      }
    } else {
      for (int t = 0; t < n_tok; ++t) {
        const float2 val = reinterpret_cast<const float2*>(value_bias[t])[tid];
        BF16* dst = out + (long)(bos + t) * H * V + vc;
        dst[0] = PLA_FLOAT2BF16(val.x);
        dst[1] = PLA_FLOAT2BF16(val.y);
      }
    }
  }
}

// 256-thread single-pass native DK64/DV128 verify kernel:
// Warps 2..7 prefetch 75% of h0 via .kp2 in parallel with warps 0..1 running
// conv + direct/7-store conv writes + reduction + triangular solve;
// all 256 threads project the entire [128, 64] head in ONE single pass.
template <int S, bool CONV_SD, int CONV_MODE = 3>
__global__ __launch_bounds__(256) void verify64_native_256(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, BF16* __restrict__ out,
    BF16* __restrict__ ic_q, BF16* __restrict__ ic_k,
    BF16* __restrict__ ic_v, BF16* __restrict__ rawv, BF16* __restrict__ rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg cu, int H, int L,
    float scale, float lower_bound, VerifyStrides strides,
    const float* __restrict__ h0, NativeVerify native) {
  constexpr int K = 64, V = 128, V_PAD = V + 4;
  constexpr int Group = 8, Rows = 4, RowStep = 32, Vec = 2;
  static_assert(S >= 1 && S <= 10);
  using Layout = VerifySteps<S>;
  using Pair = __ppu_bfloat162;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = blockIdx.x, n = blockIdx.y;

  const auto read_index = [](IndexArg arg, int i) -> int64_t {
    return arg.wide ? static_cast<const int64_t*>(arg.data)[i * arg.stride]
                    : static_cast<const int*>(arg.data)[i * arg.stride];
  };
  const int64_t begin = read_index(cu, n);
  const int64_t end = read_index(cu, n + 1);
  const int64_t source = read_index(slot_idx, n);
  if (read_index(cu, 0) != 0 || begin < 0 || end < begin ||
      end > native.tokens || end - begin > S || begin == end ||
      source >= native.slots) return;

  const int bos = static_cast<int>(begin);
  const int n_tok = static_cast<int>(end - begin);
  const int slot = source <= native.null_block_id ? -1 : static_cast<int>(source);
  const bool out_pair_ok = (reinterpret_cast<uintptr_t>(out) & 3u) == 0;
  const auto store_pair = [](BF16* p, float2 x) {
    *reinterpret_cast<Pair*>(p) = PLA_FLOAT22BF162_RN(x);
  };
  if (slot < 0) {
    if (tid < 64) {
      const int vc = h * V + 2 * tid;
      for (int t = 0; t < n_tok; ++t) {
        BF16* dst = out + (long)(bos + t) * H * V + vc;
        if (out_pair_ok) store_pair(dst, make_float2(0.f, 0.f));
        else { dst[0] = PLA_FLOAT2BF16(0.f); dst[1] = PLA_FLOAT2BF16(0.f); }
      }
    }
    return;
  }

  __shared__ float partial[2][Layout::SUMS], total[Layout::TOTAL];
  __shared__ __align__(16) float qeff[S][K];
  __shared__ __align__(16) float value_bias[S][V_PAD];

  const int kg = tid & 7;
  const int v_local = tid >> 3;
  const float4* state = reinterpret_cast<const float4*>(
      h0 + (long)slot * native.state_slot_stride + (long)h * K * V);
  float4 st[Rows][Vec];
  float q[S], k[S], d[S];
  float2 v[S];

  if (tid < 64) {
    const int kc = h * K + tid, vc_local = 2 * tid, vc = h * V + vc_local;
    const bool odd = (tid & 1) != 0;
    const float4 wq = reinterpret_cast<const float4*>(w_q)[kc];
    const float4 wk = reinterpret_cast<const float4*>(w_k)[kc];
    const float4 w0 = reinterpret_cast<const float4*>(w_v)[vc];
    const float4 w1 = reinterpret_cast<const float4*>(w_v)[vc + 1];
    const float bias = dt_bias[kc], alpha = __expf(a_log[h]);
    const long record_base = ((long)n * H + h) * L;
    BF16* rawk_p = rawk + record_base * K + tid;
    float* ring_g_p = ring_g + record_base * K + tid;
    BF16* rawv_p = rawv + record_base * V + vc_local;
    const long ic_step = strides.ic_q.step;
    BF16* ic_q_p = ic_q + (long)n * strides.ic_q.row + (long)kc * 3;
    BF16* ic_k_p = ic_k + (long)n * strides.ic_k.row + (long)kc * 3;
    BF16* ic_v_p = ic_v + (long)n * strides.ic_v.row + (long)vc * 3;
    const long xq_s = strides.x_q, xk_s = strides.x_k, xv_s = strides.x_v, g_s = strides.g;
    const BF16* xqr = x_q + (long)bos * xq_s + kc;
    const BF16* xkr = x_k + (long)bos * xk_s + kc;
    const BF16* xvr = x_v + (long)bos * xv_s + vc;
    const BF16* gr = g_in + (long)bos * g_s + kc;
    const bool xv_pair_ok = ((reinterpret_cast<uintptr_t>(xvr) |
                              static_cast<uintptr_t>(xv_s * 2)) & 3u) == 0;
    const bool ic_u32_ok = (CONV_MODE == 3 || CONV_MODE == 4) &&
        ((reinterpret_cast<uintptr_t>(ic_q) |
          reinterpret_cast<uintptr_t>(ic_k) |
          reinterpret_cast<uintptr_t>(ic_v) |
          static_cast<uintptr_t>(strides.ic_q.row * 2) |
          static_cast<uintptr_t>(ic_step * 2)) & 3u) == 0;
    float cq[3], ck[3];
    float2 cv[3];
    if constexpr (CONV_SD) {
      const long cs_slot_off = (long)slot * strides.cs_q.slot;
      const long cs_win = strides.cs_q.window;
      const bool csv_pair_ok = ((reinterpret_cast<uintptr_t>(cs_v) |
                                 static_cast<uintptr_t>(strides.cs_v.slot * 2) |
                                 static_cast<uintptr_t>(strides.cs_v.window * 2)) & 3u) == 0;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const long row_off = cs_slot_off + (long)j * cs_win;
        cq[j] = PLA_BF162FLOAT(cs_q[row_off + kc]);
        ck[j] = PLA_BF162FLOAT(cs_k[row_off + kc]);
        const BF16* pv = cs_v + row_off + vc;
        if (csv_pair_ok) cv[j] = PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(pv));
        else cv[j] = make_float2(PLA_BF162FLOAT(pv[0]), PLA_BF162FLOAT(pv[1]));
      }
    } else {
      const long cs_slot_off = (long)slot * strides.cs_q.slot;
      const long cs_ch = strides.cs_q.channel;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        cq[j] = PLA_BF162FLOAT(cs_q[cs_slot_off + (long)kc * cs_ch + j]);
        ck[j] = PLA_BF162FLOAT(cs_k[cs_slot_off + (long)kc * cs_ch + j]);
        cv[j].x = PLA_BF162FLOAT(cs_v[cs_slot_off + (long)vc * cs_ch + j]);
        cv[j].y = PLA_BF162FLOAT(cs_v[cs_slot_off + (long)(vc + 1) * cs_ch + j]);
      }
    }
    const auto conv = [](float x, float a, float b, float c, float4 w) {
      float y = x * w.w;
      y += a * w.x;
      y += b * w.y;
      y += c * w.z;
      return ppu_silu(y);
    };
    auto emit_conv = [&](BF16* pq, BF16* pk, BF16* pv) __attribute__((always_inline)) {
      if constexpr (CONV_MODE == 3 || CONV_MODE == 4) {
        constexpr bool USE_CS = (CONV_MODE == 3);
        if (ic_u32_ok) {
          v64n_store_conv3_qk<USE_CS>(pq, odd, cq);
          v64n_store_conv3_qk<USE_CS>(pk, odd, ck);
          v64n_store_conv6_v<USE_CS>(pv, cv);
          return;
        }
      }
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        if constexpr (CONV_MODE == 4) {
          v64n_st_wb_u16(pq + j, PLA_FLOAT2BF16(cq[j]));
          v64n_st_wb_u16(pk + j, PLA_FLOAT2BF16(ck[j]));
          v64n_st_wb_u16(pv + j, PLA_FLOAT2BF16(cv[j].x));
          v64n_st_wb_u16(pv + 3 + j, PLA_FLOAT2BF16(cv[j].y));
        } else {
          v64n_st_cs_u16(pq + j, PLA_FLOAT2BF16(cq[j]));
          v64n_st_cs_u16(pk + j, PLA_FLOAT2BF16(ck[j]));
          v64n_st_cs_u16(pv + j, PLA_FLOAT2BF16(cv[j].x));
          v64n_st_cs_u16(pv + 3 + j, PLA_FLOAT2BF16(cv[j].y));
        }
      }
    };
#pragma unroll
    for (int t = 0; t < S; ++t) {
      if (t < n_tok) {
        const float qa = PLA_BF162FLOAT(*xqr);
        const float ka = PLA_BF162FLOAT(*xkr);
        const float2 va = xv_pair_ok ? PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(xvr))
                                     : make_float2(PLA_BF162FLOAT(xvr[0]), PLA_BF162FLOAT(xvr[1]));
        const float g = PLA_BF162FLOAT(*gr);
        xqr += xq_s; xkr += xk_s; xvr += xv_s; gr += g_s;
        const float gate = lower_bound * ppu_sigmoid(gate_product(alpha, g + bias));
        d[t] = __expf(gate);
        q[t] = conv(qa, cq[0], cq[1], cq[2], wq);
        k[t] = conv(ka, ck[0], ck[1], ck[2], wk);
        v[t] = make_float2(conv(va.x, cv[0].x, cv[1].x, cv[2].x, w0),
                           conv(va.y, cv[0].y, cv[1].y, cv[2].y, w1));
        cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = qa;
        ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ka;
        cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = va;
        if constexpr (CONV_MODE == 4) {
          v64n_st_wb_u16(rawk_p, PLA_FLOAT2BF16(k[t]));
          v64n_st_wb_f32(ring_g_p, gate);
          v64n_st_wb_u32(rawv_p, PLA_FLOAT22BF162_RN(v[t]));
        } else {
          v64n_st_cs_u16(rawk_p, PLA_FLOAT2BF16(k[t]));
          v64n_st_cs_f32(ring_g_p, gate);
          v64n_st_cs_u32(rawv_p, PLA_FLOAT22BF162_RN(v[t]));
        }
        rawk_p += K; ring_g_p += K; rawv_p += V;
        emit_conv(ic_q_p, ic_k_p, ic_v_p);
        ic_q_p += ic_step; ic_k_p += ic_step; ic_v_p += ic_step;
      } else {
        q[t] = 0.f; k[t] = 0.f; d[t] = 1.f;
        v[t] = make_float2(0.f, 0.f);
      }
    }
    if (tid < S) {
      if (tid < n_tok) {
        const float beta = ppu_sigmoid(PLA_BF162FLOAT(beta_in[(long)(bos + tid) * strides.beta + h]));
        total[Layout::BETA_OFF + tid] = beta;
        if constexpr (CONV_MODE == 4)
          v64n_st_wb_f32(ring_beta + record_base + tid, beta);
        else
          v64n_st_cs_f32(ring_beta + record_base + tid, beta);
      } else {
        total[Layout::BETA_OFF + tid] = 0.f;
      }
    }
    verify64_reduce_terms_v2<S, true>(q, k, d, lane, warp, partial);
  } else {
#pragma unroll
    for (int p = 0; p < Rows; ++p)
#pragma unroll
      for (int i = 0; i < Vec; ++i)
        st[p][i] = v64n_ld_cg_f4(state + (v_local + p * RowStep) * (K / 4) + kg + i * Group);
  }
  __syncthreads();

  if (tid < 64) {
    if constexpr (S == 1) {
      if (tid == 0) {
        const float inv_q = rsqrtf(partial[0][0] + partial[1][0] + L2_EPS) * scale;
        const float inv_k = rsqrtf(partial[0][1] + partial[1][1] + L2_EPS);
        total[0] = inv_q;
        total[1] = inv_k;
        total[2] = (partial[0][2] + partial[1][2]) * inv_k * inv_q;
      }
    } else {
      const float inv = lane < 2 * S
          ? rsqrtf(partial[0][lane] + partial[1][lane] + L2_EPS) * (lane < S ? scale : 1.f)
          : 0.f;
#pragma unroll
      for (int idx = tid; idx < (Layout::SUMS + 63) / 64 * 64; idx += 64) {
        const bool is_q = idx >= Layout::KQ_OFF;
        const int i = idx - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
        const int row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) +
                        (i >= 21) + (i >= 28) + (i >= 36) + (i >= 45);
        const int col = i < 0 ? 0 : i - row * (row + 1) / 2;
        const float kp = __shfl_sync(0xffffffffu, inv, (S + col) & 31, 32);
        const float qt = __shfl_sync(0xffffffffu, inv, is_q ? row : S + row + 1, 32);
        if (idx < Layout::SUMS)
          total[idx] = idx < 2 * S ? inv : (partial[0][idx] + partial[1][idx]) * kp * qt;
      }
    }
  }
  __syncthreads();

  if (tid < 64) {
    float cum = 1.f;
#pragma unroll
    for (int t = 0; t < S; ++t) {
      cum *= d[t];
      float uk = cum * k[t] * total[S + t];
      float2 uv = v[t];
#pragma unroll
      for (int p = 0; p < t; ++p) {
        const float l = total[Layout::kk(t, p)];
        uk = fmaf(-l, k[p], uk);
        uv.x = fmaf(-l, v[p].x, uv.x);
        uv.y = fmaf(-l, v[p].y, uv.y);
      }
      const float beta = total[Layout::BETA_OFF + t];
      k[t] = uk * beta;
      v[t] = make_float2(uv.x * beta, uv.y * beta);
      float pq = cum * q[t] * total[t];
      float2 pv = make_float2(0.f, 0.f);
#pragma unroll
      for (int p = 0; p <= t; ++p) {
        const float r = total[Layout::kq(t, p)];
        pq = fmaf(-r, k[p], pq);
        pv.x = fmaf(r, v[p].x, pv.x);
        pv.y = fmaf(r, v[p].y, pv.y);
      }
      qeff[t][tid] = pq;
      reinterpret_cast<float2*>(value_bias[t])[tid] = pv;
    }
#pragma unroll
    for (int p = 0; p < Rows; ++p)
#pragma unroll
      for (int i = 0; i < Vec; ++i)
        st[p][i] = v64n_ld_cg_f4(state + (v_local + p * RowStep) * (K / 4) + kg + i * Group);
  }
  __syncthreads();

  float dot[Rows][S] = {};
#pragma unroll
  for (int i = 0; i < Vec; ++i)
#pragma unroll
    for (int t = 0; t < S; ++t) {
      const float4 u = reinterpret_cast<const float4*>(qeff[t])[kg + i * Group];
#pragma unroll
      for (int p = 0; p < Rows; ++p) {
        const float4 f = st[p][i];
        dot[p][t] = fmaf(f.w, u.w, fmaf(f.z, u.z,
                    fmaf(f.y, u.y, fmaf(f.x, u.x, dot[p][t]))));
      }
    }
#pragma unroll
  for (int p = 0; p < Rows; ++p)
    group_sums<S, Group>(dot[p], lane, [&](int t, float x) {
      value_bias[t][v_local + p * RowStep] += x;
    });
  __syncthreads();

  const int ch = h * V + lane * 4;
  const bool out_u2_ok = (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
#pragma unroll
  for (int t = warp; t < S; t += 8) {
    if (t < n_tok) {
      const float4 o = reinterpret_cast<const float4*>(value_bias[t])[lane];
      BF16* dst = out + (long)(bos + t) * H * V + ch;
      if (out_u2_ok) {
        const Pair p0 = PLA_FLOAT22BF162_RN(make_float2(o.x, o.y));
        const Pair p1 = PLA_FLOAT22BF162_RN(make_float2(o.z, o.w));
        v64n_st_cs_u64(dst, make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                       *reinterpret_cast<const uint32_t*>(&p1)));
      } else {
        dst[0] = PLA_FLOAT2BF16(o.x);
        dst[1] = PLA_FLOAT2BF16(o.y);
        dst[2] = PLA_FLOAT2BF16(o.z);
        dst[3] = PLA_FLOAT2BF16(o.w);
      }
    }
  }
}

// Literal unrolled 32-lane butterfly reduction (zero __ppukernelstub).
__device__ __forceinline__ float v64n_bfly32_sum(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 16, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 8, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 4, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 2, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 1, 32);
  return x;
}

// 256-thread chunked (CHUNK=8) WY TensorCell Gen2 DK64/DV128 verify kernel
// for Q in [11..32]. All 256 threads prepare 1 channel each of conv/gate/ring/ic
// writes, warps 0..1 solve exact WY factors (L, R, qeff, pv, W, U, K_hat),
// and all 8 warps emit output via 8x m16n8k8.f32.f32 and update state via
// 8x m16n8k8 + 4x m16n16k8.f32.f32 MMAs.
template <bool CONV_SD, int MIN_BLOCKS>
__global__ __launch_bounds__(256, MIN_BLOCKS) void verify64_native_wide(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, BF16* __restrict__ out,
    BF16* __restrict__ ic_q, BF16* __restrict__ ic_k,
    BF16* __restrict__ ic_v, BF16* __restrict__ rawv, BF16* __restrict__ rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg cu, int H, int L,
    float scale, float lower_bound, VerifyStrides strides,
    const float* __restrict__ h0, NativeVerify native) {
  constexpr int K = 64, V = 128, CHUNK = 8;
  constexpr int K_PAD = 80, V_PAD = 132;
  constexpr int kKKPairs = CHUNK * (CHUNK - 1) / 2;  // 28
  constexpr int kKQPairs = CHUNK * (CHUNK + 1) / 2;  // 36
  using Pair = __ppu_bfloat162;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, c = lane & 3;
  const int m_base = warp * 16;
  const int h = blockIdx.x, n = blockIdx.y;

  const auto read_index = [](IndexArg arg, int i) -> int64_t {
    return arg.wide ? static_cast<const int64_t*>(arg.data)[i * arg.stride]
                    : static_cast<const int*>(arg.data)[i * arg.stride];
  };
  const int64_t begin = read_index(cu, n);
  const int64_t end = read_index(cu, n + 1);
  const int64_t source = read_index(slot_idx, n);
  if (read_index(cu, 0) != 0 || begin < 0 || end < begin ||
      end > native.tokens || end - begin > L || begin == end ||
      source >= native.slots) return;

  const int bos = static_cast<int>(begin);
  const int n_tok = static_cast<int>(end - begin);
  const int slot = source <= native.null_block_id ? -1 : static_cast<int>(source);
  const bool out_pair_ok = (reinterpret_cast<uintptr_t>(out) & 3u) == 0;
  const bool out_u2_ok = (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
  if (slot < 0) {
    if (tid < 64) {
      const int vc = h * V + 2 * tid;
      for (int t = 0; t < n_tok; ++t) {
        BF16* dst = out + (long)(bos + t) * H * V + vc;
        if (out_pair_ok) *reinterpret_cast<Pair*>(dst) = PLA_FLOAT22BF162_RN(make_float2(0.f, 0.f));
        else { dst[0] = PLA_FLOAT2BF16(0.f); dst[1] = PLA_FLOAT2BF16(0.f); }
      }
    }
    return;
  }

  __shared__ __align__(16) float s_q[CHUNK][K_PAD];
  __shared__ __align__(16) float s_k[CHUNK][K_PAD];
  __shared__ __align__(16) float s_d[CHUNK][K_PAD];
  __shared__ __align__(16) float s_W[CHUNK][K_PAD];
  __shared__ __align__(16) float s_Khat[CHUNK][K_PAD];
  __shared__ __align__(16) float s_v[CHUNK][V_PAD];
  __shared__ __align__(16) float s_u[CHUNK][V_PAD];
  __shared__ __align__(16) float s_dtot[K];
  __shared__ float s_beta[CHUNK];
  __shared__ float s_LR[64];

  // Each warp owns one [16, 64] M-tile of H0 in 16B coalesced float4 layout.
  const float4* state = reinterpret_cast<const float4*>(
      h0 + (long)slot * native.state_slot_stride + (long)h * K * V);
  float4 h0_r0[4], h0_r1[4];
#pragma unroll
  for (int kp = 0; kp < 4; ++kp) {
    h0_r0[kp] = v64n_ld_cg_f4(state + (m_base + g) * (K / 4) + kp * 4 + c);
    h0_r1[kp] = v64n_ld_cg_f4(state + (m_base + 8 + g) * (K / 4) + kp * 4 + c);
  }

  // All 256 threads own 1 channel each across Q(0..63), K(64..127), V(128..255).
  const bool is_q = tid < K;
  const bool is_k = tid >= K && tid < 2 * K;
  const bool is_v = tid >= 2 * K;
  const int ch_local = is_v ? (tid - 2 * K) : (is_k ? (tid - K) : tid);
  const int ch_global = is_v ? (h * V + ch_local) : (h * K + ch_local);
  const long record_base = ((long)n * H + h) * L;
  const long ic_step = strides.ic_q.step;
  const BF16* x_ch_p = (is_v ? x_v : (is_k ? x_k : x_q)) +
                       (long)bos * (is_v ? strides.x_v : (is_k ? strides.x_k : strides.x_q)) +
                       ch_global;
  const long x_ch_s = is_v ? strides.x_v : (is_k ? strides.x_k : strides.x_q);
  const BF16* g_p = g_in + (long)bos * strides.g + ch_global;
  BF16* ic_ch_p = (is_v ? ic_v : (is_k ? ic_k : ic_q)) +
                  (long)n * (is_v ? strides.ic_v.row : (is_k ? strides.ic_k.row : strides.ic_q.row)) +
                  (long)ch_global * 3;
  const bool ic_ch_u32_ok =
      ((reinterpret_cast<uintptr_t>(ic_q) |
        reinterpret_cast<uintptr_t>(ic_k) |
        reinterpret_cast<uintptr_t>(ic_v) |
        static_cast<uintptr_t>(strides.ic_q.row * 2) |
        static_cast<uintptr_t>(ic_step * 2)) & 3u) == 0;
  const bool odd_ch = (ch_local & 1) != 0;

  const float4 w_ch = reinterpret_cast<const float4*>(is_v ? w_v : (is_k ? w_k : w_q))[ch_global];
  const float bias = is_k ? dt_bias[ch_global] : 0.f;
  const float alpha = is_k ? __expf(a_log[h]) : 0.f;
  float ch_tap[3];
  {
    const BF16* cs_base = is_v ? cs_v : (is_k ? cs_k : cs_q);
    if constexpr (CONV_SD) {
      const long cs_slot_off = (long)slot * strides.cs_q.slot;
      const long cs_win = strides.cs_q.window;
#pragma unroll
      for (int j = 0; j < 3; ++j)
        ch_tap[j] = PLA_BF162FLOAT(cs_base[cs_slot_off + (long)j * cs_win + ch_global]);
    } else {
      const long cs_slot_off = (long)slot * strides.cs_q.slot;
      const long cs_ch = strides.cs_q.channel;
#pragma unroll
      for (int j = 0; j < 3; ++j)
        ch_tap[j] = PLA_BF162FLOAT(cs_base[cs_slot_off + (long)ch_global * cs_ch + j]);
    }
  }
  const auto conv = [](float x, float a, float b, float c_, float4 w) {
    return ppu_silu(x * w.w + a * w.x + b * w.y + c_ * w.z);
  };

  static constexpr int8_t kLR_T[64] = {
    // kk: 0 <= p < t < 8 (28 entries)
    1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7,
    // kq: 0 <= p <= t < 8 (36 entries)
    0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7
  };
  static constexpr int8_t kLR_P[64] = {
    // kk
    0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4,
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6,
    // kq
    0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4,
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7
  };
  (void)kKKPairs; (void)kKQPairs;

  for (int t0 = 0; t0 < n_tok; t0 += CHUNK) {
    const int rem = n_tok - t0;
    const int len = rem < CHUNK ? rem : CHUNK;
    const bool has_next = (t0 + CHUNK) < n_tok;

    // Step A: all 256 threads run 1 channel of conv/gate/ring/ic writes.
    for (int lt = 0; lt < len; ++lt) {
      const float xa = PLA_BF162FLOAT(*x_ch_p);
      x_ch_p += x_ch_s;
      const float y = conv(xa, ch_tap[0], ch_tap[1], ch_tap[2], w_ch);
      ch_tap[0] = ch_tap[1]; ch_tap[1] = ch_tap[2]; ch_tap[2] = xa;
      if (ic_ch_u32_ok) {
        v64n_store_conv3_qk<true>(ic_ch_p, odd_ch, ch_tap);
      } else {
#pragma unroll
        for (int j = 0; j < 3; ++j)
          v64n_st_cs_u16(ic_ch_p + j, PLA_FLOAT2BF16(ch_tap[j]));
      }
      ic_ch_p += ic_step;
      if (is_q) {
        s_q[lt][ch_local] = y;
      } else if (is_k) {
        const float gval = PLA_BF162FLOAT(*g_p);
        g_p += strides.g;
        const float gate = lower_bound * ppu_sigmoid(gate_product(alpha, gval + bias));
        s_k[lt][ch_local] = y;
        s_d[lt][ch_local] = __expf(gate);
        const long rk_off = record_base * K + (long)(t0 + lt) * K + ch_local;
        v64n_st_cs_u16(rawk + rk_off, PLA_FLOAT2BF16(y));
        v64n_st_cs_f32(ring_g + rk_off, gate);
      } else {
        s_v[lt][ch_local] = y;
        v64n_st_cs_u16(rawv + record_base * V + (long)(t0 + lt) * V + ch_local, PLA_FLOAT2BF16(y));
      }
    }
    if (len < CHUNK) {
      for (int lt = len; lt < CHUNK; ++lt) {
        if (is_q) s_q[lt][ch_local] = 0.f;
        else if (is_k) { s_k[lt][ch_local] = 0.f; s_d[lt][ch_local] = 1.f; }
        else s_v[lt][ch_local] = 0.f;
      }
    }
    if (tid < CHUNK) {
      if (tid < len) {
        const float b = ppu_sigmoid(PLA_BF162FLOAT(beta_in[(long)(bos + t0 + tid) * strides.beta + h]));
        s_beta[tid] = b;
        v64n_st_cs_f32(ring_beta + record_base + t0 + tid, b);
      } else {
        s_beta[tid] = 0.f;
      }
    }
    __syncthreads();

    // Step B part 1a (ALL 8 warps unconditionally): normalize s_q/s_k in-place
    // so s_LR holds already-normalized L(t, p) and R(t, p) with zero post-scaling!
    const float2 q2 = reinterpret_cast<const float2*>(s_q[warp])[lane];
    const float2 k2 = reinterpret_cast<const float2*>(s_k[warp])[lane];
    const float sq_q = v64n_bfly32_sum(q2.x * q2.x + q2.y * q2.y);
    const float sq_k = v64n_bfly32_sum(k2.x * k2.x + k2.y * k2.y);
    const float inv_q = rsqrtf(sq_q + L2_EPS) * scale;
    const float inv_k = rsqrtf(sq_k + L2_EPS);
    reinterpret_cast<float2*>(s_q[warp])[lane] = make_float2(q2.x * inv_q, q2.y * inv_q);
    reinterpret_cast<float2*>(s_k[warp])[lane] = make_float2(k2.x * inv_k, k2.y * inv_k);
    __syncthreads();

    // Compute each KK and KQ column in forward time to reuse decay products.
    // Warp w gets w strict-lower KK entries and 8-w KQ entries.
    if constexpr (MIN_BLOCKS == 3) {
      float2 dec = make_float2(1.f, 1.f);
#pragma unroll
      for (int i = 0; i < CHUNK; ++i) {
        const bool kk = i < warp;
        const int p = kk ? CHUNK - 1 - warp : warp;
        const int t = kk ? CHUNK - warp + i : i;
        const float2 d = reinterpret_cast<const float2*>(s_d[t])[lane];
        dec.x = i == warp ? 1.f : dec.x * d.x;
        dec.y = i == warp ? 1.f : dec.y * d.y;
        const float2 kp = reinterpret_cast<const float2*>(s_k[p])[lane];
        const float2 xt = reinterpret_cast<const float2*>(kk ? s_k[t] : s_q[t])[lane];
        const float s = v64n_bfly32_sum(kp.x * dec.x * xt.x + kp.y * dec.y * xt.y);
        const int offset = kk ? t * (t - 1) / 2 : kKKPairs + t * (t + 1) / 2;
        if (lane == 0) s_LR[offset + p] = s;
      }
    } else {
      float out_s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = warp * 8 + i;
        const bool is_q_pair = idx >= 28;
        const int t = kLR_T[idx];
        const int p = kLR_P[idx];
        float2 dec = make_float2(1.f, 1.f);
        for (int j = p + 1; j <= t; ++j) {
          const float2 dj = reinterpret_cast<const float2*>(s_d[j])[lane];
          dec.x *= dj.x;
          dec.y *= dj.y;
        }
        const float2 kp = reinterpret_cast<const float2*>(s_k[p])[lane];
        const float2 xt = reinterpret_cast<const float2*>(is_q_pair ? s_q[t] : s_k[t])[lane];
        const float s = v64n_bfly32_sum(kp.x * dec.x * xt.x + kp.y * dec.y * xt.y);
        if (lane == i) out_s = s;
      }
      if (lane < 8) s_LR[warp * 8 + lane] = out_s;
    }
    __syncthreads();

    // Step B part 2 (ALL 8 warps / 256 threads in parallel, 1 column/thread):
    // Warps 0..1 solve W/qeff, warps 2..5 solve U/value_bias, warps 6..7 compute K_hat/d_tot.
    if (tid < 64) {
      const int col = tid;
      float w_sol[CHUNK];
      float cum = 1.f;
      int kk_base = 0, kq_base = 0;
#pragma unroll
      for (int t = 0; t < CHUNK; ++t) {
        cum *= s_d[t][col];
        float wt = cum * s_k[t][col];
#pragma unroll
        for (int p = 0; p < t; ++p)
          wt = fmaf(-s_LR[kk_base + p], w_sol[p], wt);
        w_sol[t] = wt * s_beta[t];
        if (has_next) s_W[t][col] = -w_sol[t];
        float pq = cum * s_q[t][col];
#pragma unroll
        for (int p = 0; p <= t; ++p)
          pq = fmaf(-s_LR[28 + kq_base + p], w_sol[p], pq);
        s_q[t][col] = pq;
        kk_base += t;
        kq_base += t + 1;
      }
    } else if (tid < 192) {
      const int col = tid - 64;
      float u_sol[CHUNK];
      int kk_base = 0, kq_base = 0;
#pragma unroll
      for (int t = 0; t < CHUNK; ++t) {
        float ut = s_v[t][col];
#pragma unroll
        for (int p = 0; p < t; ++p)
          ut = fmaf(-s_LR[kk_base + p], u_sol[p], ut);
        u_sol[t] = ut * s_beta[t];
        if (has_next) s_u[t][col] = u_sol[t];
        float pv = 0.f;
#pragma unroll
        for (int p = 0; p <= t; ++p)
          pv = fmaf(s_LR[28 + kq_base + p], u_sol[p], pv);
        s_v[t][col] = pv;
        kk_base += t;
        kq_base += t + 1;
      }
    } else {
      if (has_next) {
        const int col = tid - 192;
        float suf = 1.f;
#pragma unroll
        for (int t = CHUNK - 1; t >= 0; --t) {
          s_Khat[t][col] = suf * s_k[t][col];
          suf *= s_d[t][col];
        }
        s_dtot[col] = suf;
      }
    }
    __syncthreads();

    // Step C (all 8 warps): zero-shuffle 16B float4 bit-permute layout!
    // Emit out (8x m16n8k8) and update H (8x m16n8k8 + 4x m16n16k8).
    const int n0 = 2 * c, n1 = 2 * c + 1;
    const int m0 = m_base + g, m1 = m0 + 8;
    float oacc0 = s_v[n0][m0], oacc1 = s_v[n1][m0];
    float oacc2 = s_v[n0][m1], oacc3 = s_v[n1][m1];
    float uacc0 = has_next ? s_u[n0][m0] : 0.f;
    float uacc1 = has_next ? s_u[n1][m0] : 0.f;
    float uacc2 = has_next ? s_u[n0][m1] : 0.f;
    float uacc3 = has_next ? s_u[n1][m1] : 0.f;
#pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
      const float4 qb = reinterpret_cast<const float4*>(s_q[g])[kp * 4 + c];
      v64n_mma_m16n8k8_f32(oacc0, oacc1, oacc2, oacc3,
          h0_r0[kp].x, h0_r1[kp].x, h0_r0[kp].y, h0_r1[kp].y, qb.x, qb.y);
      v64n_mma_m16n8k8_f32(oacc0, oacc1, oacc2, oacc3,
          h0_r0[kp].z, h0_r1[kp].z, h0_r0[kp].w, h0_r1[kp].w, qb.z, qb.w);
      if (has_next) {
        const float4 wb = reinterpret_cast<const float4*>(s_W[g])[kp * 4 + c];
        v64n_mma_m16n8k8_f32(uacc0, uacc1, uacc2, uacc3,
            h0_r0[kp].x, h0_r1[kp].x, h0_r0[kp].y, h0_r1[kp].y, wb.x, wb.y);
        v64n_mma_m16n8k8_f32(uacc0, uacc1, uacc2, uacc3,
            h0_r0[kp].z, h0_r1[kp].z, h0_r0[kp].w, h0_r1[kp].w, wb.z, wb.w);
      }
    }
    s_v[n0][m0] = oacc0; s_v[n1][m0] = oacc1;
    s_v[n0][m1] = oacc2; s_v[n1][m1] = oacc3;

    if (has_next) {
      const int src_lo = c >> 1, src_hi = src_lo + 2;
      const bool take_odd = (c & 1) != 0;
      const float l0 = __shfl_sync(0xffffffffu, uacc0, src_lo, 4);
      const float l1 = __shfl_sync(0xffffffffu, uacc1, src_lo, 4);
      const float h0s = __shfl_sync(0xffffffffu, uacc0, src_hi, 4);
      const float h1s = __shfl_sync(0xffffffffu, uacc1, src_hi, 4);
      const float da0 = take_odd ? l1 : l0;
      const float da2 = take_odd ? h1s : h0s;
      const float p0 = __shfl_sync(0xffffffffu, uacc2, src_lo, 4);
      const float p1 = __shfl_sync(0xffffffffu, uacc3, src_lo, 4);
      const float q0 = __shfl_sync(0xffffffffu, uacc2, src_hi, 4);
      const float q1 = __shfl_sync(0xffffffffu, uacc3, src_hi, 4);
      const float da1 = take_odd ? p1 : p0;
      const float da3 = take_odd ? q1 : q0;
      const int k_lo = ((g & 6) << 1) | (g & 1);
      const int k_hi = k_lo + 2;
#pragma unroll
      for (int kp = 0; kp < 4; ++kp) {
        const int k0 = kp * 16;
        const float4 dt = reinterpret_cast<const float4*>(s_dtot)[kp * 4 + c];
        h0_r0[kp].x *= dt.x; h0_r0[kp].y *= dt.y; h0_r0[kp].z *= dt.z; h0_r0[kp].w *= dt.w;
        h0_r1[kp].x *= dt.x; h0_r1[kp].y *= dt.y; h0_r1[kp].z *= dt.z; h0_r1[kp].w *= dt.w;
        const float b0 = s_Khat[c][k0 + k_lo];
        const float b1 = s_Khat[c + 4][k0 + k_lo];
        const float b2 = s_Khat[c][k0 + k_hi];
        const float b3 = s_Khat[c + 4][k0 + k_hi];
        v64n_mma_m16n16k8_f32(
            h0_r0[kp].x, h0_r0[kp].y, h0_r1[kp].x, h0_r1[kp].y,
            h0_r0[kp].z, h0_r0[kp].w, h0_r1[kp].z, h0_r1[kp].w,
            da0, da1, da2, da3, b0, b1, b2, b3);
      }
    }
    __syncthreads();

    const int ch = h * V + lane * 4;
    if (warp < len) {
      const float4 o = reinterpret_cast<const float4*>(s_v[warp])[lane];
      BF16* dst = out + (long)(bos + t0 + warp) * H * V + ch;
      if (out_u2_ok) {
        const Pair pair0 = PLA_FLOAT22BF162_RN(make_float2(o.x, o.y));
        const Pair pair1 = PLA_FLOAT22BF162_RN(make_float2(o.z, o.w));
        v64n_st_cs_u64(dst, make_uint2(*reinterpret_cast<const uint32_t*>(&pair0),
                                       *reinterpret_cast<const uint32_t*>(&pair1)));
      } else {
        dst[0] = PLA_FLOAT2BF16(o.x);
        dst[1] = PLA_FLOAT2BF16(o.y);
        dst[2] = PLA_FLOAT2BF16(o.z);
        dst[3] = PLA_FLOAT2BF16(o.w);
      }
    }
    if (has_next) __syncthreads();
  }
}

// ppu.st.cs lowers to the .kp4 store policy, which bypasses the LLC
// (0% dirty-eviction penalty) for these write-only ring/conv buffers.
__device__ __forceinline__ void verify64_st_cs_bf16(BF16* p, BF16 v) {
  const uint16_t bits = *reinterpret_cast<const uint16_t*>(&v);
  asm volatile("ppu.st.cs.u16 [%0], %1;" :: "l"(p), "h"(bits));
}

__device__ __forceinline__ void verify64_st_cs_f32(float* p, float v) {
  asm volatile("ppu.st.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
}

__device__ __forceinline__ void verify64_st_cs_pair(BF16* p, float2 x) {
  const __ppu_bfloat162 packed = PLA_FLOAT22BF162_RN(x);
  const uint32_t bits = *reinterpret_cast<const uint32_t*>(&packed);
  asm volatile("ppu.st.cs.u32 [%0], %1;" :: "l"(p), "r"(bits));
}

// ppu.ld.cg lowers to the .kp2 streaming load policy for read-once state rows.
__device__ __forceinline__ float4 verify64_ld_cg_f4(const float4* p) {
  float4 out;
  asm volatile("ppu.ld.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
               : "l"(p));
  return out;
}

// Split triangular reduction into <=32-element chunks when 32 < SUMS <= 64
// (S in {5, 6, 7}) so peak per-thread terms+v registers drop from 127 to 64
// while keeping the exact same 32-lane butterfly sum per entry.
template <int S>
__device__ __forceinline__ void verify64_reduce_terms(
    const float (&q)[S], const float (&k)[S], const float (&d)[S],
    int lane, int warp, float (&partial)[2][VerifySteps<S>::SUMS]) {
  using Layout = VerifySteps<S>;
  if constexpr (Layout::SUMS > 32 && Layout::SUMS <= 64) {
    constexpr int kSplit = 32;
    constexpr int kRem = Layout::SUMS - kSplit;
    {
      float t0[kSplit];
#pragma unroll
      for (int t = 0; t < S; ++t) {
        if (t < kSplit) t0[t] = q[t] * q[t];
        if (S + t < kSplit) t0[S + t] = k[t] * k[t];
        float decay = 1.f;
#pragma unroll
        for (int p = t; p >= 0; --p) {
          if (p < t) decay *= d[p + 1];
          const float kd = k[p] * decay;
          if (p < t) {
            const int idx = Layout::kk(t, p);
            if (idx < kSplit) t0[idx] = kd * k[t];
          }
          const int qidx = Layout::kq(t, p);
          if (qidx < kSplit) t0[qidx] = kd * q[t];
        }
      }
      group_sums<kSplit, 32>(t0, lane, [&](int i, float x) { partial[warp][i] = x; });
    }
    {
      float t1[kRem];
#pragma unroll
      for (int t = 0; t < S; ++t) {
        if (t >= kSplit) t1[t - kSplit] = q[t] * q[t];
        if (S + t >= kSplit) t1[S + t - kSplit] = k[t] * k[t];
        float decay = 1.f;
#pragma unroll
        for (int p = t; p >= 0; --p) {
          if (p < t) decay *= d[p + 1];
          const float kd = k[p] * decay;
          if (p < t) {
            const int idx = Layout::kk(t, p);
            if (idx >= kSplit) t1[idx - kSplit] = kd * k[t];
          }
          const int qidx = Layout::kq(t, p);
          if (qidx >= kSplit) t1[qidx - kSplit] = kd * q[t];
        }
      }
      group_sums<kRem, 32>(t1, lane, [&](int i, float x) { partial[warp][kSplit + i] = x; });
    }
  } else {
    float terms[Layout::SUMS];
#pragma unroll
    for (int t = 0; t < S; ++t) {
      terms[t] = q[t] * q[t];
      terms[S + t] = k[t] * k[t];
      float decay = 1.f;
#pragma unroll
      for (int p = t; p >= 0; --p) {
        if (p < t) decay *= d[p + 1];
        const float kd = k[p] * decay;
        if (p < t) terms[Layout::kk(t, p)] = kd * k[t];
        terms[Layout::kq(t, p)] = kd * q[t];
      }
    }
    group_sums<Layout::SUMS, 32>(terms, lane, [&](int i, float x) { partial[warp][i] = x; });
  }
}

// Mode 1 (64T): removes redundant result[S][V] (-3.5 KB SMEM), pads value_bias
// stride to V+4=132 (zero 7-way SMEM bank conflicts), splits terms<=32 (-63 regs),
// emits .kp4 LLC-bypass stores for write-only conv/ring buffers,
// double-buffers .kp2 state loads across 2-row passes, and vectorizes onorm.
// ProjRows/Prefetch shrink the projection register footprint to reach higher
// VREG occupancy tiers (single-buffer 2-row targets <=96R, 1-row targets <=80R).
template <int S, int ProjRows = 2, bool Prefetch = true, typename... Norm>
__global__ __launch_bounds__(64) void verify64_steps_opt(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, BF16* __restrict__ out,
    BF16* __restrict__ ic_q, BF16* __restrict__ ic_k,
    BF16* __restrict__ ic_v, BF16* __restrict__ rawv, BF16* __restrict__ rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu, int H, int L,
    float scale, float lower_bound, VerifyStrides strides,
    const float* __restrict__ h0, Norm... norm) {
  constexpr int K = 64, V = 128, V_PAD = V + 4;
  static_assert(S >= 2 && S <= 10 && sizeof...(Norm) <= 1);
  using Layout = VerifySteps<S>;
  using Pair = __ppu_bfloat162;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = blockIdx.x, n = blockIdx.y;
  const int kc = h * K + tid, vc = 2 * kc, pitch = H * (2 * K + V);
  const auto load_pair = [](const BF16* p) {
    return PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(p));
  };
  const auto store_pair = [](BF16* p, float2 x) {
    *reinterpret_cast<Pair*>(p) = PLA_FLOAT22BF162_RN(x);
  };
  const float4 wq = reinterpret_cast<const float4*>(w_q)[kc];
  const float4 wk = reinterpret_cast<const float4*>(w_k)[kc];
  const float4 w0 = reinterpret_cast<const float4*>(w_v)[vc];
  const float4 w1 = reinterpret_cast<const float4*>(w_v)[vc + 1];
  const float bias = dt_bias[kc], alpha = __expf(a_log[h]);
  const int slot = pla::kda_mtp::checked_index(slot_idx, n);
  const int scratch = pla::kda_mtp::checked_index(scratch_idx, n);
  const int bos = pla::kda_mtp::checked_index(cu, n);
  const int eos = pla::kda_mtp::checked_index(cu, n + 1);
  const auto& replay = strides.replay;
  const int ring = replay.rings.data ? pla::kda_mtp::checked_index(replay.rings, n) : slot;
  if (bos < 0 || eos < bos || eos > replay.tokens || eos - bos != S ||
      slot >= replay.state_slots) return;
  if (slot < 0) {
#pragma unroll
    for (int t = 0; t < S; ++t)
      store_pair(out + (long)(bos + t) * H * V + vc, make_float2(0.f, 0.f));
    return;
  }
  if (ring < 0 || ring >= replay.ring_rows ||
      scratch < 0 || scratch >= replay.scratch_rows) return;

  __shared__ float partial[2][Layout::SUMS], total[Layout::TOTAL];
  __shared__ __align__(16) float qeff[S][K];
  __shared__ __align__(16) float value_bias[S][V_PAD];
  float q[S], k[S], d[S];
  float2 v[S];
  const long record = ((long)ring * H + h) * L * K + tid;
  ic_q += (long)scratch * strides.ic_q.row;
  ic_k += (long)scratch * strides.ic_k.row;
  ic_v += (long)scratch * strides.ic_v.row;
  const auto input = [bos](const BF16* ptr, long step) {
    return ptr + (long)bos * step;
  };
  x_q = input(x_q, strides.x_q);
  x_k = input(x_k, strides.x_k);
  x_v = input(x_v, strides.x_v);
  g_in = input(g_in, strides.g);
  const long history = (long)slot * 3 * pitch;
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
    const float qa = PLA_BF162FLOAT(x_q[t * static_cast<int>(strides.x_q) + kc]);
    const float ka = PLA_BF162FLOAT(x_k[t * static_cast<int>(strides.x_k) + kc]);
    const float2 va = load_pair(x_v + t * static_cast<int>(strides.x_v) + vc);
    const float g = PLA_BF162FLOAT(g_in[t * static_cast<int>(strides.g) + kc]);
    const float gate = lower_bound * ppu_sigmoid(gate_product(alpha, g + bias));
    d[t] = __expf(gate);
    q[t] = conv(qa, cq[0], cq[1], cq[2], wq);
    k[t] = conv(ka, ck[0], ck[1], ck[2], wk);
    v[t] = make_float2(conv(va.x, cv[0].x, cv[1].x, cv[2].x, w0),
                       conv(va.y, cv[0].y, cv[1].y, cv[2].y, w1));
    cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = qa;
    ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ka;
    cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = va;
    verify64_st_cs_bf16(rawk + record + t * K, PLA_FLOAT2BF16(k[t]));
    verify64_st_cs_f32(ring_g + record + t * K, gate);
    verify64_st_cs_pair(rawv + 2 * (record + t * K), v[t]);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const long p = (3 * t + j) * pitch;
      verify64_st_cs_bf16(ic_q + p + kc, PLA_FLOAT2BF16(cq[j]));
      verify64_st_cs_bf16(ic_k + p + kc, PLA_FLOAT2BF16(ck[j]));
      verify64_st_cs_pair(ic_v + p + vc, cv[j]);
    }
  }
  if (tid < S) {
    const float beta = ppu_sigmoid(PLA_BF162FLOAT(beta_in[(long)(bos + tid) * strides.beta + h]));
    total[Layout::BETA_OFF + tid] = beta;
    verify64_st_cs_f32(ring_beta + ((long)ring * H + h) * L + tid, beta);
  }

  verify64_reduce_terms<S>(q, k, d, lane, warp, partial);
  __syncthreads();

  const float inv = lane < 2 * S ? rsqrtf(partial[0][lane] + partial[1][lane] + L2_EPS)
                                     * (lane < S ? scale : 1.f) : 0.f;
#pragma unroll
  for (int idx = tid; idx < (Layout::SUMS + 63) / 64 * 64; idx += 64) {
    const bool is_q = idx >= Layout::KQ_OFF;
    const int i = idx - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
    const int row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) +
                    (i >= 21) + (i >= 28) + (i >= 36) + (i >= 45);
    const int col = i < 0 ? 0 : i - row * (row + 1) / 2;
    const float kp = __shfl_sync(0xffffffffu, inv, (S + col) & 31, 32);
    const float qt = __shfl_sync(0xffffffffu, inv, is_q ? row : S + row + 1, 32);
    if (idx < Layout::SUMS)
      total[idx] = idx < 2 * S ? inv : (partial[0][idx] + partial[1][idx]) * kp * qt;
  }
  __syncthreads();

  float cum = 1.f;
#pragma unroll
  for (int t = 0; t < S; ++t) {
    cum *= d[t];
    float uk = cum * k[t] * total[S + t];
    float2 uv = v[t];
#pragma unroll
    for (int p = 0; p < t; ++p) {
      const float l = total[Layout::kk(t, p)];
      uk = fmaf(-l, k[p], uk);
      uv.x = fmaf(-l, v[p].x, uv.x);
      uv.y = fmaf(-l, v[p].y, uv.y);
    }
    const float beta = total[Layout::BETA_OFF + t];
    k[t] = uk * beta;
    v[t] = make_float2(uv.x * beta, uv.y * beta);
    float pq = cum * q[t] * total[t];
    float2 pv = make_float2(0.f, 0.f);
#pragma unroll
    for (int p = 0; p <= t; ++p) {
      const float r = total[Layout::kq(t, p)];
      pq = fmaf(-r, k[p], pq);
      pv.x = fmaf(r, v[p].x, pv.x);
      pv.y = fmaf(r, v[p].y, pv.y);
    }
    qeff[t][tid] = pq;
    reinterpret_cast<float2*>(value_bias[t])[tid] = pv;
  }
  __syncthreads();

  // Software-pipelined .kp2 state projection. Prefetch=true double-buffers
  // (32 regs for sv_cur+sv_nxt); Prefetch=false single-buffers to cut registers.
  constexpr int Group = 8, Rows = ProjRows, RowStep = 64 / Group, Vec = K / (4 * Group);
  constexpr int kPasses = V / (Rows * RowStep);
  const int kg = tid % Group;
  const int r_base = tid / Group;
  const float4* state = reinterpret_cast<const float4*>(h0 + ((long)slot * H + h) * K * V);

  float4 sv_cur[Rows][Vec];
#pragma unroll
  for (int p = 0; p < Rows; ++p)
#pragma unroll
    for (int i = 0; i < Vec; ++i)
      sv_cur[p][i] = verify64_ld_cg_f4(state + (r_base + p * RowStep) * (K / 4) + kg + i * Group);

#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = r_base + pass * (Rows * RowStep);
    float4 sv_nxt[Rows][Vec];
    if constexpr (Prefetch) {
      if (pass + 1 < kPasses) {
        const int nxt_row = row + Rows * RowStep;
#pragma unroll
        for (int p = 0; p < Rows; ++p)
#pragma unroll
          for (int i = 0; i < Vec; ++i)
            sv_nxt[p][i] =
                verify64_ld_cg_f4(state + (nxt_row + p * RowStep) * (K / 4) + kg + i * Group);
      }
    }
    float dot[Rows][S] = {};
#pragma unroll
    for (int i = 0; i < Vec; ++i)
#pragma unroll
      for (int t = 0; t < S; ++t) {
        const float4 u = reinterpret_cast<const float4*>(qeff[t])[kg + i * Group];
#pragma unroll
        for (int p = 0; p < Rows; ++p) {
          const float4 f = sv_cur[p][i];
          dot[p][t] = fmaf(f.w, u.w, fmaf(f.z, u.z,
                      fmaf(f.y, u.y, fmaf(f.x, u.x, dot[p][t]))));
        }
      }
    if constexpr (!Prefetch) {
      // sv_cur is dead after the FMA loop; reload now so DRAM latency overlaps
      // the group_sums shuffle reduction below.
      if (pass + 1 < kPasses) {
        const int nxt_row = row + Rows * RowStep;
#pragma unroll
        for (int p = 0; p < Rows; ++p)
#pragma unroll
          for (int i = 0; i < Vec; ++i)
            sv_cur[p][i] =
                verify64_ld_cg_f4(state + (nxt_row + p * RowStep) * (K / 4) + kg + i * Group);
      }
    }
#pragma unroll
    for (int p = 0; p < Rows; ++p)
      group_sums<S, Group>(dot[p], lane, [&](int t, float x) {
        const int j = row + p * RowStep;
        value_bias[t][j] += x;
      });
    if constexpr (Prefetch) {
      if (pass + 1 < kPasses) {
#pragma unroll
        for (int p = 0; p < Rows; ++p)
#pragma unroll
          for (int i = 0; i < Vec; ++i)
            sv_cur[p][i] = sv_nxt[p][i];
      }
    }
  }
  __syncthreads();
  if constexpr (sizeof...(Norm)) {
    const auto& onorm = (norm, ...);
    const int i = lane * 4, ch = h * V + i;
    // FP32 [128] views may carry a storage offset (4-byte alignment only),
    // so the 16-byte vector load needs an alignment guard.
    float4 w_reg;
    if ((reinterpret_cast<uintptr_t>(onorm.weight) & 15) == 0) {
      w_reg = __ldg(reinterpret_cast<const float4*>(onorm.weight + i));
    } else {
      w_reg = make_float4(onorm.weight[i], onorm.weight[i + 1],
                          onorm.weight[i + 2], onorm.weight[i + 3]);
    }
    const bool gate_u2_ok =
        ((reinterpret_cast<uintptr_t>(onorm.gate) & 7u) == 0) && ((onorm.gate_stride & 3L) == 0);
    const bool out_u2_ok = (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
#pragma unroll
    for (int t = warp; t < S; t += 2) {
      const long tok = bos + t;
      const float4 o = reinterpret_cast<const float4*>(value_bias[t])[lane];
      const float rms = rsqrtf(
          bfly_add(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w, 32) * (1.f / V) + onorm.eps);
      const BF16* gptr = static_cast<const BF16*>(onorm.gate) + tok * onorm.gate_stride + ch;
      float2 g01, g23;
      if (gate_u2_ok) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(gptr));
        g01 = PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(&raw.x));
        g23 = PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(&raw.y));
      } else {
        g01 = make_float2(PLA_BF162FLOAT(gptr[0]), PLA_BF162FLOAT(gptr[1]));
        g23 = make_float2(PLA_BF162FLOAT(gptr[2]), PLA_BF162FLOAT(gptr[3]));
      }
      const float2 y01 = make_float2(
          o.x * rms * w_reg.x * ppu_sigmoid(g01.x),
          o.y * rms * w_reg.y * ppu_sigmoid(g01.y));
      const float2 y23 = make_float2(
          o.z * rms * w_reg.z * ppu_sigmoid(g23.x),
          o.w * rms * w_reg.w * ppu_sigmoid(g23.y));
      BF16* dst = out + tok * H * V + ch;
      if (out_u2_ok) {
        const Pair p0 = PLA_FLOAT22BF162_RN(y01);
        const Pair p1 = PLA_FLOAT22BF162_RN(y23);
        const uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&p0),
            *reinterpret_cast<const uint32_t*>(&p1));
        *reinterpret_cast<uint2*>(dst) = packed;
      } else {
        store_pair(dst, y01);
        store_pair(dst + 2, y23);
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < S; ++t)
      store_pair(out + (long)(bos + t) * H * V + vc, reinterpret_cast<const float2*>(value_bias[t])[tid]);
  }
}

// Mode 2 (256T / 8-warp): mirrors fold_dk64_fast_kernel single-pass state
// projection (ROWS=4, ROW_STEP=32, Vec=2). Warps 2..7 prefetch 75% of h0 via
// .kp2 loads in parallel with Warps 0..1 running conv + .kp4 stores + split
// triangular solve; all 256 threads project h0 in a single pass into conflict-free
// value_bias[S][V+4], then 7 warps execute fused vectorized onorm in parallel.
template <int S, typename... Norm>
__global__ __launch_bounds__(256) void verify64_steps_256(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, BF16* __restrict__ out,
    BF16* __restrict__ ic_q, BF16* __restrict__ ic_k,
    BF16* __restrict__ ic_v, BF16* __restrict__ rawv, BF16* __restrict__ rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu, int H, int L,
    float scale, float lower_bound, VerifyStrides strides,
    const float* __restrict__ h0, Norm... norm) {
  constexpr int K = 64, V = 128, V_PAD = V + 4;
  constexpr int Group = 8, Rows = 4, RowStep = 32, Vec = 2;
  static_assert(S >= 2 && S <= 10 && sizeof...(Norm) <= 1);
  using Layout = VerifySteps<S>;
  using Pair = __ppu_bfloat162;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = blockIdx.x, n = blockIdx.y;
  const auto load_pair = [](const BF16* p) {
    return PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(p));
  };
  const auto store_pair = [](BF16* p, float2 x) {
    *reinterpret_cast<Pair*>(p) = PLA_FLOAT22BF162_RN(x);
  };

  const int slot = pla::kda_mtp::checked_index(slot_idx, n);
  const int scratch = pla::kda_mtp::checked_index(scratch_idx, n);
  const int bos = pla::kda_mtp::checked_index(cu, n);
  const int eos = pla::kda_mtp::checked_index(cu, n + 1);
  const auto& replay = strides.replay;
  const int ring = replay.rings.data ? pla::kda_mtp::checked_index(replay.rings, n) : slot;
  if (bos < 0 || eos < bos || eos > replay.tokens || eos - bos != S ||
      slot >= replay.state_slots) return;
  if (slot < 0) {
    const int ch = h * V + lane * 4;
#pragma unroll
    for (int t = warp; t < S; t += 8) {
      BF16* dst = out + (long)(bos + t) * H * V + ch;
      store_pair(dst, make_float2(0.f, 0.f));
      store_pair(dst + 2, make_float2(0.f, 0.f));
    }
    return;
  }
  if (ring < 0 || ring >= replay.ring_rows ||
      scratch < 0 || scratch >= replay.scratch_rows) return;

  __shared__ float partial[2][Layout::SUMS], total[Layout::TOTAL];
  __shared__ __align__(16) float qeff[S][K];
  __shared__ __align__(16) float value_bias[S][V_PAD];

  const int kg = tid & 7;
  const int v_local = tid >> 3;
  const float4* state = reinterpret_cast<const float4*>(h0 + ((long)slot * H + h) * K * V);
  float4 st[Rows][Vec];
  float q[S], k[S], d[S];
  float2 v[S];

  // Phase 1: Warps 0..1 run conv + .kp4 ring/conv stores + split reduction
  // while Warps 2..7 immediately issue 75% of h0 .kp2 loads in parallel.
  if (tid < 64) {
    const int kc = h * K + tid, vc = 2 * kc, pitch = H * (2 * K + V);
    const float4 wq = reinterpret_cast<const float4*>(w_q)[kc];
    const float4 wk = reinterpret_cast<const float4*>(w_k)[kc];
    const float4 w0 = reinterpret_cast<const float4*>(w_v)[vc];
    const float4 w1 = reinterpret_cast<const float4*>(w_v)[vc + 1];
    const float bias = dt_bias[kc], alpha = __expf(a_log[h]);
    const long record = ((long)ring * H + h) * L * K + tid;
    BF16* ic_q_r = ic_q + (long)scratch * strides.ic_q.row;
    BF16* ic_k_r = ic_k + (long)scratch * strides.ic_k.row;
    BF16* ic_v_r = ic_v + (long)scratch * strides.ic_v.row;
    const BF16* xq_r = x_q + (long)bos * strides.x_q;
    const BF16* xk_r = x_k + (long)bos * strides.x_k;
    const BF16* xv_r = x_v + (long)bos * strides.x_v;
    const BF16* g_r = g_in + (long)bos * strides.g;
    const long history = (long)slot * 3 * pitch;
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
      const float qa = PLA_BF162FLOAT(xq_r[t * static_cast<int>(strides.x_q) + kc]);
      const float ka = PLA_BF162FLOAT(xk_r[t * static_cast<int>(strides.x_k) + kc]);
      const float2 va = load_pair(xv_r + t * static_cast<int>(strides.x_v) + vc);
      const float g = PLA_BF162FLOAT(g_r[t * static_cast<int>(strides.g) + kc]);
      const float gate = lower_bound * ppu_sigmoid(gate_product(alpha, g + bias));
      d[t] = __expf(gate);
      q[t] = conv(qa, cq[0], cq[1], cq[2], wq);
      k[t] = conv(ka, ck[0], ck[1], ck[2], wk);
      v[t] = make_float2(conv(va.x, cv[0].x, cv[1].x, cv[2].x, w0),
                         conv(va.y, cv[0].y, cv[1].y, cv[2].y, w1));
      cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = qa;
      ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ka;
      cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = va;
      verify64_st_cs_bf16(rawk + record + t * K, PLA_FLOAT2BF16(k[t]));
      verify64_st_cs_f32(ring_g + record + t * K, gate);
      verify64_st_cs_pair(rawv + 2 * (record + t * K), v[t]);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const long p = (3 * t + j) * pitch;
        verify64_st_cs_bf16(ic_q_r + p + kc, PLA_FLOAT2BF16(cq[j]));
        verify64_st_cs_bf16(ic_k_r + p + kc, PLA_FLOAT2BF16(ck[j]));
        verify64_st_cs_pair(ic_v_r + p + vc, cv[j]);
      }
    }
    if (tid < S) {
      const float beta = ppu_sigmoid(PLA_BF162FLOAT(beta_in[(long)(bos + tid) * strides.beta + h]));
      total[Layout::BETA_OFF + tid] = beta;
      verify64_st_cs_f32(ring_beta + ((long)ring * H + h) * L + tid, beta);
    }
    verify64_reduce_terms<S>(q, k, d, lane, warp, partial);
  } else {
#pragma unroll
    for (int p = 0; p < Rows; ++p)
#pragma unroll
      for (int i = 0; i < Vec; ++i)
        st[p][i] = verify64_ld_cg_f4(state + (v_local + p * RowStep) * (K / 4) + kg + i * Group);
  }
  __syncthreads();

  // Phase 2: Warps 0..1 normalize L/R triangles.
  if (tid < 64) {
    const float inv = lane < 2 * S ? rsqrtf(partial[0][lane] + partial[1][lane] + L2_EPS)
                                       * (lane < S ? scale : 1.f) : 0.f;
#pragma unroll
    for (int idx = tid; idx < (Layout::SUMS + 63) / 64 * 64; idx += 64) {
      const bool is_q = idx >= Layout::KQ_OFF;
      const int i = idx - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
      const int row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) +
                      (i >= 21) + (i >= 28) + (i >= 36) + (i >= 45);
      const int col = i < 0 ? 0 : i - row * (row + 1) / 2;
      const float kp = __shfl_sync(0xffffffffu, inv, (S + col) & 31, 32);
      const float qt = __shfl_sync(0xffffffffu, inv, is_q ? row : S + row + 1, 32);
      if (idx < Layout::SUMS)
        total[idx] = idx < 2 * S ? inv : (partial[0][idx] + partial[1][idx]) * kp * qt;
    }
  }
  __syncthreads();

  // Phase 3: Warps 0..1 solve qeff/value_bias, then load their 25% of h0.
  if (tid < 64) {
    float cum = 1.f;
#pragma unroll
    for (int t = 0; t < S; ++t) {
      cum *= d[t];
      float uk = cum * k[t] * total[S + t];
      float2 uv = v[t];
#pragma unroll
      for (int p = 0; p < t; ++p) {
        const float l = total[Layout::kk(t, p)];
        uk = fmaf(-l, k[p], uk);
        uv.x = fmaf(-l, v[p].x, uv.x);
        uv.y = fmaf(-l, v[p].y, uv.y);
      }
      const float beta = total[Layout::BETA_OFF + t];
      k[t] = uk * beta;
      v[t] = make_float2(uv.x * beta, uv.y * beta);
      float pq = cum * q[t] * total[t];
      float2 pv = make_float2(0.f, 0.f);
#pragma unroll
      for (int p = 0; p <= t; ++p) {
        const float r = total[Layout::kq(t, p)];
        pq = fmaf(-r, k[p], pq);
        pv.x = fmaf(r, v[p].x, pv.x);
        pv.y = fmaf(r, v[p].y, pv.y);
      }
      qeff[t][tid] = pq;
      reinterpret_cast<float2*>(value_bias[t])[tid] = pv;
    }
#pragma unroll
    for (int p = 0; p < Rows; ++p)
#pragma unroll
      for (int i = 0; i < Vec; ++i)
        st[p][i] = verify64_ld_cg_f4(state + (v_local + p * RowStep) * (K / 4) + kg + i * Group);
  }
  __syncthreads();

  // Phase 4: All 256 threads project the entire [128, 64] head in 1 single pass.
  float dot[Rows][S] = {};
#pragma unroll
  for (int i = 0; i < Vec; ++i)
#pragma unroll
    for (int t = 0; t < S; ++t) {
      const float4 u = reinterpret_cast<const float4*>(qeff[t])[kg + i * Group];
#pragma unroll
      for (int p = 0; p < Rows; ++p) {
        const float4 f = st[p][i];
        dot[p][t] = fmaf(f.w, u.w, fmaf(f.z, u.z,
                    fmaf(f.y, u.y, fmaf(f.x, u.x, dot[p][t]))));
      }
    }
#pragma unroll
  for (int p = 0; p < Rows; ++p)
    group_sums<S, Group>(dot[p], lane, [&](int t, float x) {
      value_bias[t][v_local + p * RowStep] += x;
    });
  __syncthreads();

  // Phase 5: 1-shot parallel epilogue (up to 8 steps concurrently across 8 warps).
  const int i = lane * 4, ch = h * V + i;
  const bool out_u2_ok = (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
  if constexpr (sizeof...(Norm)) {
    const auto& onorm = (norm, ...);
    // FP32 [128] views may carry a storage offset (4-byte alignment only),
    // so the 16-byte vector load needs an alignment guard.
    float4 w_reg;
    if ((reinterpret_cast<uintptr_t>(onorm.weight) & 15) == 0) {
      w_reg = __ldg(reinterpret_cast<const float4*>(onorm.weight + i));
    } else {
      w_reg = make_float4(onorm.weight[i], onorm.weight[i + 1],
                          onorm.weight[i + 2], onorm.weight[i + 3]);
    }
    const bool gate_u2_ok =
        ((reinterpret_cast<uintptr_t>(onorm.gate) & 7u) == 0) && ((onorm.gate_stride & 3L) == 0);
#pragma unroll
    for (int t = warp; t < S; t += 8) {
      const long tok = bos + t;
      const float4 o = reinterpret_cast<const float4*>(value_bias[t])[lane];
      const float rms = rsqrtf(
          bfly_add(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w, 32) * (1.f / V) + onorm.eps);
      const BF16* gptr = static_cast<const BF16*>(onorm.gate) + tok * onorm.gate_stride + ch;
      float2 g01, g23;
      if (gate_u2_ok) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(gptr));
        g01 = PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(&raw.x));
        g23 = PLA_BF1622FLOAT2(*reinterpret_cast<const Pair*>(&raw.y));
      } else {
        g01 = make_float2(PLA_BF162FLOAT(gptr[0]), PLA_BF162FLOAT(gptr[1]));
        g23 = make_float2(PLA_BF162FLOAT(gptr[2]), PLA_BF162FLOAT(gptr[3]));
      }
      const float2 y01 = make_float2(
          o.x * rms * w_reg.x * ppu_sigmoid(g01.x),
          o.y * rms * w_reg.y * ppu_sigmoid(g01.y));
      const float2 y23 = make_float2(
          o.z * rms * w_reg.z * ppu_sigmoid(g23.x),
          o.w * rms * w_reg.w * ppu_sigmoid(g23.y));
      BF16* dst = out + tok * H * V + ch;
      if (out_u2_ok) {
        const Pair p0 = PLA_FLOAT22BF162_RN(y01);
        const Pair p1 = PLA_FLOAT22BF162_RN(y23);
        const uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&p0),
            *reinterpret_cast<const uint32_t*>(&p1));
        *reinterpret_cast<uint2*>(dst) = packed;
      } else {
        store_pair(dst, y01);
        store_pair(dst + 2, y23);
      }
    }
  } else {
#pragma unroll
    for (int t = warp; t < S; t += 8) {
      const float4 o = reinterpret_cast<const float4*>(value_bias[t])[lane];
      BF16* dst = out + (long)(bos + t) * H * V + ch;
      if (out_u2_ok) {
        const Pair p0 = PLA_FLOAT22BF162_RN(make_float2(o.x, o.y));
        const Pair p1 = PLA_FLOAT22BF162_RN(make_float2(o.z, o.w));
        const uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&p0),
            *reinterpret_cast<const uint32_t*>(&p1));
        *reinterpret_cast<uint2*>(dst) = packed;
      } else {
        store_pair(dst, make_float2(o.x, o.y));
        store_pair(dst + 2, make_float2(o.z, o.w));
      }
    }
  }
}

template <int STEPS, int VS, bool EAGER, Out MODE, bool NATIVE = false,
          typename StateT = float, int DK = DIM, typename... Args>
__global__ __launch_bounds__((MODE == Out::kNormWide256 || MODE == Out::kNormWide256Prefetch4) ? 256 : 128) void verify_steps_kernel(
    const BF16* __restrict__ x_q, const BF16* __restrict__ x_k,
    const BF16* __restrict__ x_v, const BF16* __restrict__ g_in,
    const BF16* __restrict__ beta_in, const float* __restrict__ w_q,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    const BF16* __restrict__ cs_q, const BF16* __restrict__ cs_k,
    const BF16* __restrict__ cs_v, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, BF16* __restrict__ out,
    BF16* __restrict__ ic_q, BF16* __restrict__ ic_k,
    BF16* __restrict__ ic_v, BF16* __restrict__ rawv, BF16* __restrict__ rawk,
    float* __restrict__ ring_g, float* __restrict__ ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu, int H, int L,
    float scale, float lower_bound, VerifyStrides strides,
    const StateT* __restrict__ h0, Args... args) {
  static_assert(!NATIVE || MODE == Out::kPlain, "native replay emits plain output");
  constexpr bool tc02_s4 = MODE == Out::kPlainTc02S4 || MODE == Out::kNormTc02S4;
  constexpr bool tc02_s2 = MODE == Out::kNormTc02S2;
  constexpr bool tc02_s3 = MODE == Out::kPlainTc02S3;
  constexpr bool tc02_s8 = MODE == Out::kNormTc02S8Eager;
  constexpr bool tc02_s8_stage = MODE == Out::kStageTc02S8;
  constexpr bool tc02_packed = tc02_s2 || tc02_s3 || tc02_s8 || tc02_s8_stage;
  constexpr bool tc02_fast = tc02_s4 || tc02_packed;
  constexpr bool tc02_fast_norm = MODE == Out::kNormTc02S4 || tc02_s2 || tc02_s8;
  if constexpr (MODE == Out::kPlainPacked6 || tc02_packed) {
    const long channels = static_cast<long>(H) * DIM;
    const long qkv = 3 * channels;
    const long window = 3 * qkv;
    strides.x_q = strides.x_k = strides.x_v = qkv;
    strides.g = channels;
    strides.beta = H;
    strides.cs_q = strides.cs_k = strides.cs_v = {window, 1, qkv};
    strides.ic_q = strides.ic_k = strides.ic_v = {STEPS * window, window, 1, qkv};
    strides.replay.state.slot = channels * DIM;
    strides.replay.rawk.row = strides.replay.rawv.row = strides.replay.gate.row = 16 * channels;
    strides.replay.beta.row = 16L * H;
    L = 16;
  }
  constexpr bool plain = MODE == Out::kPlain || MODE == Out::kPlainSinglePass4 || MODE == Out::kPlainPacked6 || MODE == Out::kPlainTile6 || MODE == Out::kPlainTc02S4 || tc02_s3;
  static_assert(!tc02_s4 ||
                (STEPS == 4 && VS == 1 && !EAGER && !NATIVE && sizeof(StateT) == sizeof(float)),
                "tc02 four-step lazy float projection");
  static_assert(!tc02_s2 ||
                (STEPS == 2 && VS == 1 && !EAGER && !NATIVE && sizeof(StateT) == sizeof(float)),
                "tc02 two-step lazy float norm projection");
  static_assert(!tc02_s3 ||
                (STEPS == 3 && VS == 2 && !EAGER && !NATIVE && sizeof(StateT) == sizeof(float)),
                "tc02 three-step split-2 packed plain float projection");
  static_assert(!tc02_s8 ||
                (STEPS == 8 && VS == 1 && EAGER && !NATIVE && sizeof(StateT) == sizeof(float)),
                "tc02 eight-step eager float norm projection");
  static_assert(!tc02_s8_stage ||
                (STEPS == 8 && VS == 8 && !EAGER && !NATIVE && sizeof(StateT) == sizeof(float)),
                "tc02 eight-step split-8 staged float projection");
  static_assert(sizeof...(Args) == (NATIVE || !plain ? 1 : 0),
                "verify takes only the argument for its active layout or epilogue");
  const auto native = verify_arg<NativeVerify, NATIVE>(args...);
  [[maybe_unused]] const auto onorm = verify_arg<OnormArgs, !plain>(args...);
  constexpr bool PROTECT = NATIVE && pla::kda_mtp::kNativeNumericalProtection;
  using Layout = VerifySteps<STEPS>;
  static_assert(!PROTECT || Layout::SUMS >= 4 * STEPS + 1,
                "native final conditioning must fit the shared reduction table");
  // Only the DK key channels participate in the triangular reductions.
  // All DIM value channels still contribute to the output.
  static_assert(DK == DIM || (DK == 64 && VS == 1 &&
                             (MODE == Out::kPlain || MODE == Out::kNorm)));
  static_assert(Layout::SUMS <= 128, "one reduction result per worker");
  constexpr int WARPS = DK / 32;
  constexpr int ROWS = DIM / VS;  // value rows projected by this CTA
  constexpr int GROUPS = DK / 16;  // 16 state elements per thread
  constexpr int VECTORS = DK / 4 / GROUPS;
  constexpr bool WIDE = MODE == Out::kNormWide256 || MODE == Out::kNormWide256Prefetch4;
  static_assert(!WIDE || (STEPS == 2 && VS == 1 && !EAGER && !NATIVE &&
                          sizeof(StateT) == sizeof(float)), "two-step fused FP32 projection");
  constexpr int PROJECTION_THREADS = WIDE ? 256 : 128;
  constexpr int PASS_ROWS = PROJECTION_THREADS / GROUPS;
  constexpr int PASSES = ROWS / PASS_ROWS;
  // The split grids are latency-bound and keep the first two passes of state
  // rows in flight across the channel phases (all rows for VS>=4; holding all
  // four passes at VS=2 cost 144-160 registers). VS=1 is occupancy-bound at
  // large H*N (ACU at H=96/N=512/STEPS=4: 120 registers -> 8 blocks/CU vs 14
  // for a 72-register build), so by default it keeps no state in flight and
  // lets other CTAs hide the per-pass loads; EAGER keeps two passes anyway.
  constexpr int EARLY = VS == 1 && !EAGER ? 0 : PASSES < 2 ? PASSES : 2;
  // The isolated small-grid norm mode leaves every original instantiation intact.
  constexpr bool single_pass = MODE == Out::kNormSinglePass4 || MODE == Out::kPlainSinglePass4 || tc02_s4;
  static_assert(MODE != Out::kPlainPacked6 || (STEPS == 6 && VS == 1 && !EAGER && !NATIVE));
  constexpr int PREFETCH = (single_pass || MODE == Out::kPlainPacked6) ? 1 :
      MODE == Out::kNormPrefetch4 || MODE == Out::kNormWide256Prefetch4 ? 4 :
      PASSES < 2 ? PASSES : 2;
  static_assert(!(MODE == Out::kNormSinglePass4 || MODE == Out::kPlainSinglePass4) ||
                (STEPS == 4 && VS == 1 && !EAGER && !NATIVE && sizeof(StateT) == sizeof(float)),
                "four-step lazy fused float projection");
  static_assert(MODE != Out::kNormPrefetch4 ||
                (STEPS == 2 && VS == 1 && !EAGER && !NATIVE &&
                 sizeof(StateT) == sizeof(float)), "two-step lazy float norm only");
  static_assert(VS == 1 || VS == 2 || VS == 4 || VS == 8, "value split");
  static_assert(VS == 1 || !EAGER, "split CTAs always load early");
  static_assert(PASSES >= 1 && PASSES % PREFETCH == 0, "state passes");
  static_assert((MODE != Out::kNorm && MODE != Out::kNormPrefetch4) || VS == 1,
                "the in-CTA norm needs every value row of the head");
  const int n = blockIdx.y, h = blockIdx.x;
  const int row0 = VS == 1 ? 0 : static_cast<int>(blockIdx.z) * ROWS;
  const bool writer = VS == 1 || blockIdx.z == 0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if constexpr (PROTECT) {
    static_assert(VS == 1, "native conditioning owns all four value tiles");
    static_assert(Layout::SUMS >= 4 * STEPS, "native conditioning scratch capacity");
  }
  const bool channel_worker = !WIDE || tid < DIM;
  const int channel = tid;
  const long ch = h * DIM + channel;
  const bool key_worker = DK == DIM || channel < DK;
  const long kc = h * DK + channel;
  float4 wq, wk, wv;
  float a_h, bias;
  const auto load_weights = [&]() {
    wq = key_worker ? reinterpret_cast<const float4*>(w_q)[kc] : float4{};
    wk = key_worker ? reinterpret_cast<const float4*>(w_k)[kc] : float4{};
    wv = reinterpret_cast<const float4*>(w_v)[ch];
    a_h = a_log[h];
    bias = key_worker ? dt_bias[kc] : 0.f;
  };
  // Weight addresses are request-independent; load before bounds checks to hide index latency.
  // Native, tc02_s4, and tc02_s2 defer weights until after index validation to reduce vregs.
  if constexpr (!NATIVE && !tc02_s4 && !tc02_s2) { if (channel_worker) load_weights(); }
  int slot, bos, n_tok, srow;
  if constexpr (NATIVE) {
    auto read_index = [](IndexArg arg, int i) -> int64_t {
      return arg.wide ? static_cast<const int64_t*>(arg.data)[i * arg.stride] :
                        static_cast<const int*>(arg.data)[i * arg.stride];
    };
    const int64_t begin = read_index(cu, n), end = read_index(cu, n + 1);
    const int64_t source = read_index(slot_idx, n);
    if (read_index(cu, 0) != 0 || begin < 0 || end < begin ||
        end > native.tokens || end - begin > STEPS || begin == end ||
        source >= native.slots) {
      if constexpr (PROTECT) {
        if (native.precision_flags && tid < 4)
          native.precision_flags[((long)n * H + h) * 4 + tid] = 0;
      }
      return;
    }
    bos = static_cast<int>(begin);
    n_tok = static_cast<int>(end - begin);
    slot = source <= native.null_block_id ? -1 : static_cast<int>(source);
    srow = n;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  } else if constexpr (tc02_packed) {
    // Issue request index loads together before validation so cold misses overlap.
    slot = pla::kda_mtp::checked_index(slot_idx, n);
    bos = pla::kda_mtp::checked_index(cu, n);
    const int end = pla::kda_mtp::checked_index(cu, n + 1);
    srow = pla::kda_mtp::checked_index(scratch_idx, n);
    n_tok = end - bos;
    if (bos < 0 || end < bos || end > strides.replay.tokens) return;
#endif
  } else {
    slot = pla::kda_mtp::checked_index(slot_idx, n);
    bos = pla::kda_mtp::checked_index(cu, n);
    const int end = pla::kda_mtp::checked_index(cu, n + 1);
    if (bos < 0 || end < bos || end > strides.replay.tokens) return;
    n_tok = end - bos;
    srow = pla::kda_mtp::checked_index(scratch_idx, n);
  }
  const auto& replay = strides.replay;
  const int ring_row = NATIVE ? n : replay.rings.data ? pla::kda_mtp::checked_index(replay.rings, n) : slot;
  if constexpr (!NATIVE) {
    if (bos < 0 || n_tok != STEPS || slot >= replay.state_slots ||
        (slot >= 0 && (ring_row < 0 || ring_row >= replay.ring_rows ||
         srow < 0 || srow >= replay.scratch_rows))) return;
  }
  // Native, tc02_s4, and tc02_s2 defer weights until after index validation.
  if constexpr (NATIVE || tc02_s4 || tc02_s2) load_weights();
  if (slot < 0) {
    if constexpr (PROTECT) {
      if (native.precision_flags && tid < 4)
        native.precision_flags[((long)n * H + h) * 4 + tid] = 0;
    }
    for (int i = tid; i < (NATIVE ? n_tok : STEPS) * ROWS; i += PROJECTION_THREADS) {
      if constexpr (MODE == Out::kStage || MODE == Out::kStageTc02S8)
        onorm.staging[(long)(bos + i / ROWS) * H * DIM + h * DIM + row0 + i % ROWS] =
            0.f;
      else
        out[(long)(bos + i / ROWS) * H * DIM + h * DIM + row0 + i % ROWS] =
            PLA_FLOAT2BF16(0.f);
    }
    return;
  }
  constexpr bool BF16_STATE = sizeof(StateT) == sizeof(BF16);
  // Single-step BF16 verify is memory-bound and wins with branchless 128-bit
  // warp-permuted loads; multi-step BF16 verify is VALU/IALU-bound and wins
  // with shuffle-free 64-bit loads at lower VGPR pressure.
  constexpr bool BF16_USE_U4 = BF16_STATE && (STEPS == 1);
  static_assert(!BF16_STATE || (!NATIVE && GROUPS % 2 == 0 && VECTORS % 2 == 0));
  constexpr int BF16_PAIRS = VECTORS / 2;
  const int kg = tid % GROUPS, rlocal = tid / GROUPS;
  const long state_stride = NATIVE ? native.state_slot_stride : replay.state.slot;
  const StateT* state = h0 + (long)slot * state_stride + ((long)h * DIM + row0) * DK;
  float4 early[(!BF16_STATE && EARLY > 0) ? EARLY : 1][VECTORS];
  uint4 early_raw8[(BF16_USE_U4 && EARLY > 0) ? EARLY : 1][BF16_USE_U4 ? BF16_PAIRS : 1];
  uint2 early_raw4[((BF16_STATE && !BF16_USE_U4) && EARLY > 0) ? EARLY : 1][VECTORS];
#pragma unroll
  for (int p = 0; p < EARLY; ++p) {
    if constexpr (BF16_USE_U4) {
#pragma unroll
      for (int j = 0; j < BF16_PAIRS; ++j)
        early_raw8[p][j] = state_load8_bf16_raw(
            state + (rlocal + p * PASS_ROWS) * DK + bf16_perm_u4_offset<GROUPS>(kg, j));
    } else if constexpr (BF16_STATE) {
#pragma unroll
      for (int i = 0; i < VECTORS; ++i)
        early_raw4[p][i] = state_load4_bf16_raw(
            state + (rlocal + p * PASS_ROWS) * DK + 4 * (kg + GROUPS * i));
    } else {
#pragma unroll
      for (int i = 0; i < VECTORS; ++i)
        early[p][i] = state_load4(state + (rlocal + p * PASS_ROWS) * DK + 4 * (kg + GROUPS * i));
    }
  }

  __shared__ float partial[WARPS][Layout::SUMS];
  __shared__ float total[Layout::TOTAL];
  __shared__ __align__(16) float result[2 * STEPS][DIM];
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  alignas(tc02_fast_norm ? 16 : 4) __shared__ float stage[STEPS][ROWS];
#else
  __shared__ float stage[STEPS][ROWS];
#endif
  __shared__ float query_terms[PROTECT ? STEPS : 1][PROTECT ? DIM : 1];
  __shared__ float state_max[PROTECT ? ROWS : 1];
  float q[STEPS], k[STEPS], d[STEPS], v[STEPS];
  if (channel_worker) {
    float cq[3], ck[3], cv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      cq[j] = key_worker ? PLA_BF162FLOAT(cs_q[slot * strides.cs_q.slot +
          kc * strides.cs_q.channel + j * strides.cs_q.window]) : 0.f;
      ck[j] = key_worker ? PLA_BF162FLOAT(cs_k[slot * strides.cs_k.slot +
          kc * strides.cs_k.channel + j * strides.cs_k.window]) : 0.f;
      cv[j] = PLA_BF162FLOAT(cs_v[slot * strides.cs_v.slot +
          ch * strides.cs_v.channel + j * strides.cs_v.window]);
    }
    const float exp_a = __expf(a_h);
#pragma unroll
    for (int step = 0; step < STEPS; ++step) {
      if constexpr (NATIVE) {
        if (step >= n_tok) {
          q[step] = k[step] = v[step] = 0.f;
          d[step] = 1.f;
          if (channel == 0) total[Layout::BETA_OFF + step] = 0.f;
          continue;
        }
      }
      const int tok = bos + (step < n_tok ? step : n_tok - 1);
      const float xq = key_worker ? PLA_BF162FLOAT(x_q[tok * strides.x_q + kc]) : 0.f;
      const float xk = key_worker ? PLA_BF162FLOAT(x_k[tok * strides.x_k + kc]) : 0.f;
      const float xv = PLA_BF162FLOAT(x_v[tok * strides.x_v + ch]);
      const float gate_input = key_worker ? PLA_BF162FLOAT(g_in[tok * strides.g + kc]) : 0.f;
      const float beta_input = PLA_BF162FLOAT(beta_in[tok * strides.beta + h]);
      float cq_t = xq * wq.w, ck_t = xk * wk.w, cv_t = xv * wv.w;
      cq_t += cq[0] * wq.x; cq_t += cq[1] * wq.y; cq_t += cq[2] * wq.z;
      ck_t += ck[0] * wk.x; ck_t += ck[1] * wk.y; ck_t += ck[2] * wk.z;
      cv_t += cv[0] * wv.x; cv_t += cv[1] * wv.y; cv_t += cv[2] * wv.z;
      q[step] = ppu_silu(cq_t);
      k[step] = ppu_silu(ck_t);
      v[step] = ppu_silu(cv_t);
      const float g = lower_bound * ppu_sigmoid(gate_product(exp_a, gate_input + bias));
      d[step] = __expf(g);
      cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = xq;
      ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = xk;
      cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = xv;
      const float b = ppu_sigmoid(beta_input);
      if (channel == 0) total[Layout::BETA_OFF + step] = b;
      if (writer) {
        const long ri = ((long)n * H + h) * L * DIM + step * DIM + channel;
        // Stepwise dispatch validates dense inner strides and preserves independent row pitches.
        const long inner = (long)h * L * DIM + step * DIM + channel;
        if constexpr (tc02_fast) {
          const long rbase = (long)ring_row * replay.rawk.row + inner;
          rawk[rbase] = PLA_FLOAT2BF16(k[step]);
          rawv[rbase] = PLA_FLOAT2BF16(v[step]);
          ring_g[rbase] = g;
        } else {
          if (key_worker) {
            const long key_inner = ((long)h * L + step) * DK + channel;
            const long rk_off = NATIVE
                ? ring_offset(replay.rawk, 0, n, h, step, channel)
                : (long)ring_row * replay.rawk.row + key_inner;
            const long g_off = NATIVE
                ? ring_offset(replay.gate, 0, n, h, step, channel)
                : (long)ring_row * replay.gate.row + key_inner;
            rawk[rk_off] = PLA_FLOAT2BF16(k[step]);
            ring_g[g_off] = g;
          }
          const long rv_off = NATIVE
              ? ring_offset(replay.rawv, 0, n, h, step, channel)
              : (long)ring_row * replay.rawv.row + inner;
          rawv[rv_off] = PLA_FLOAT2BF16(v[step]);
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          if (key_worker) {
            ic_q[srow * strides.ic_q.row + step * strides.ic_q.step +
                kc * strides.ic_q.channel + j * strides.ic_q.window] =
                PLA_FLOAT2BF16(cq[j]);
            ic_k[srow * strides.ic_k.row + step * strides.ic_k.step +
                kc * strides.ic_k.channel + j * strides.ic_k.window] =
                PLA_FLOAT2BF16(ck[j]);
          }
          ic_v[srow * strides.ic_v.row + step * strides.ic_v.step +
              ch * strides.ic_v.channel + j * strides.ic_v.window] =
              PLA_FLOAT2BF16(cv[j]);
        }
        if (channel == 0)
          ring_beta[NATIVE ? ((long)n * H + h) * L + step :
                    (long)ring_row * replay.beta.row + (long)h * L + step] = b;
      }
    }
  }
  if (channel_worker && key_worker) {
    float terms[Layout::SUMS];
#pragma unroll
    for (int t = 0; t < STEPS; ++t) {
      terms[t] = q[t] * q[t];
      terms[STEPS + t] = k[t] * k[t];
    }
#pragma unroll
    for (int t = 0; t < STEPS; ++t) {
      float decay = 1.f;  // D(t, p)
#pragma unroll
      for (int p = t; p >= 0; --p) {
        if (p < t) decay *= d[p + 1];
        const float kd = k[p] * decay;
        if (p < t) terms[Layout::kk(t, p)] = kd * k[t];
        terms[Layout::kq(t, p)] = kd * q[t];
      }
    }
    group_sums<Layout::SUMS, 32>(terms, lane,
                                 [&](int i, float s) { partial[warp][i] = s; });
  }
  __syncthreads();
  if constexpr (MODE == Out::kPlainTile6 || BF16_STATE) {
    // Each warp computes the 2*STEPS norms once and exchanges them by shuffle
    // before publishing its subset of the two triangular corrections.
    static_assert(2 * STEPS <= 32, "norms fit in one warp");
    if (warp < (Layout::SUMS + 31) / 32) {
      auto reduced = [&](int i) {
        float s = partial[0][i];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) s += partial[w][i];
        return s;
      };
      float norm = 0.f;
      if (lane < 2 * STEPS) {
        norm = rsqrtf(reduced(lane) + L2_EPS);
        if (lane < STEPS) norm *= scale;
      }
      const bool is_q = tid >= Layout::KQ_OFF;
      const int i = tid - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
      const int row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) +
                      (i >= 21) + (i >= 28) + (i >= 36) + (i >= 45);
      const int p = i < 0 ? 0 : i - row * (row + 1) / 2;
      const int t = row + !is_q;
      const float kp = __shfl_sync(0xffffffffu, norm, (STEPS + p) & 31, 32);
      const float qt = __shfl_sync(0xffffffffu, norm, (is_q ? t : STEPS + t) & 31, 32);
      if (tid < Layout::SUMS)
        total[tid] = tid < 2 * STEPS ? norm : reduced(tid) * kp * qt;
    }
  } else if constexpr (tc02_fast) {
    if (warp < (Layout::SUMS + 31) / 32) {
      auto reduced = [&](int i) {
        float s = partial[0][i];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) s += partial[w][i];
        return s;
      };
      float norm = 0.f;
      if (lane < 2 * STEPS) {
        norm = rsqrtf(reduced(lane) + L2_EPS);
        if (lane < STEPS) norm *= scale;
      }
      const bool is_q = tid >= Layout::KQ_OFF;
      const int i = tid - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
      int row = 0;
      if constexpr (STEPS == 2) {
        row = (i >= 1);
      } else if constexpr (STEPS == 3) {
        row = (i >= 1) + (i >= 3);
      } else if constexpr (STEPS == 4) {
        row = (i >= 1) + (i >= 3) + (i >= 6);
      } else if constexpr (STEPS == 8) {
        row = (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) +
              (i >= 15) + (i >= 21) + (i >= 28);
      }
      const int p = i < 0 ? 0 : i - row * (row + 1) / 2;
      const int t = row + !is_q;
      const float kp = __shfl_sync(0xffffffffu, norm, STEPS + p, 32);
      const float qt = __shfl_sync(0xffffffffu, norm, is_q ? t : STEPS + t, 32);
      if (tid < Layout::SUMS)
        total[tid] = tid < 2 * STEPS ? norm : reduced(tid) * kp * qt;
    }
  } else if (tid < Layout::SUMS) {
    auto reduced = [&](int i) {
      float s = partial[0][i];
#pragma unroll
      for (int w = 1; w < WARPS; ++w) s += partial[w][i];
      return s;
    };
    auto inv_q = [&](int t) { return rsqrtf(reduced(t) + L2_EPS) * scale; };
    auto inv_k = [&](int t) { return rsqrtf(reduced(STEPS + t) + L2_EPS); };
    float val;
    if (tid < STEPS) {
      val = inv_q(tid);
    } else if (tid < 2 * STEPS) {
      val = inv_k(tid - STEPS);
    } else {
      // row t of the L triangle holds t entries, row t of R holds t + 1
      const bool is_q = tid >= Layout::KQ_OFF;
      int p = tid - (is_q ? Layout::KQ_OFF : Layout::KK_OFF);
      int t = 0, len = is_q ? 1 : 0;
      while (p >= len) {
        p -= len;
        ++t;
        ++len;
      }
      val = reduced(tid) * inv_k(p) * (is_q ? inv_q(t) : inv_k(t));
    }
    total[tid] = val;
  }
  __syncthreads();
  if (channel_worker) {
    float update_k[STEPS], update_v[STEPS];
    float cum = 1.f;  // D(step, -1)
#pragma unroll
    for (int step = 0; step < STEPS; ++step) {
      cum *= d[step];
      float uk = cum * k[step] * total[STEPS + step];
      float uv = v[step];
#pragma unroll
      for (int prev = 0; prev < step; ++prev) {
        const float c = total[Layout::kk(step, prev)];
        uk = fmaf(-c, update_k[prev], uk);
        uv = fmaf(-c, update_v[prev], uv);
      }
      const float b = total[Layout::BETA_OFF + step];
      update_k[step] = b * uk;
      update_v[step] = b * uv;
      float pq = cum * q[step] * total[step];
      float pq_terms = fabsf(pq);
      float pv = 0.f, pv_terms = 0.f;
#pragma unroll
      for (int prev = 0; prev <= step; ++prev) {
        const float c = total[Layout::kq(step, prev)];
        if constexpr (PROTECT) {
          if (native.precision_flags) {
            pq_terms += fabsf(c * update_k[prev]);
            pv_terms += fabsf(c * update_v[prev]);
          }
        }
        pq = fmaf(-c, update_k[prev], pq);
        pv = fmaf(c, update_v[prev], pv);
      }
      result[step][channel] = pq;
      result[STEPS + step][channel] = pv;
      if constexpr (PROTECT) {
        // Stage is not needed for output until projection. Reuse it to carry
        // the absolute value-update terms without another shared allocation.
        if (native.precision_flags) {
          stage[step][channel] = pv_terms;
          query_terms[step][channel] = pq_terms;
        }
      }
    }
  }
  __syncthreads();
  if constexpr (BF16_USE_U4) {
    constexpr bool USE_TILE4 = (plain && STEPS <= 6 && PASSES >= 4);
    constexpr int ROW_TILE = USE_TILE4 ? 4 : PREFETCH;
    static_assert(PASSES % ROW_TILE == 0);
    const int odd = kg & 1;
    const long out_step = (long)H * DIM;
    BF16* out_head = plain ? (out + (long)bos * out_step + h * DIM + row0) : nullptr;
#pragma unroll
    for (int base = 0; base < PASSES; base += ROW_TILE) {
      float dot[ROW_TILE][STEPS] = {};
      uint4 slice_raw[2][ROW_TILE];
      auto load_slice = [&](int bank, int j) {
        const int u4_off = bf16_perm_u4_offset<GROUPS>(kg, j);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
          const int pass = base + r;
          slice_raw[bank][r] = pass < EARLY
              ? early_raw8[pass < EARLY ? pass : 0][j]
              : state_load8_bf16_raw(state + (rlocal + pass * PASS_ROWS) * DK + u4_off);
        }
      };
      load_slice(0, 0);
#pragma unroll
      for (int j = 0; j < BF16_PAIRS; ++j) {
        if (j + 1 < BF16_PAIRS) load_slice((j + 1) & 1, j + 1);
        uint4 perm_raw[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
          perm_raw[r] = bf16_perm_raw8(slice_raw[j & 1][r], odd);
        float4 h_row[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
          h_row[r] = bf16_unpack4(perm_raw[r].x, perm_raw[r].y);
        const int f4_lo = kg + GROUPS * (2 * j);
#pragma unroll
        for (int t = 0; t < STEPS; ++t) {
          const float4 a = reinterpret_cast<const float4*>(result[t])[f4_lo];
#pragma unroll
          for (int r = 0; r < ROW_TILE; ++r) {
            const float4 h4 = h_row[r];
            dot[r][t] = fmaf(h4.w, a.w, fmaf(h4.z, a.z,
                fmaf(h4.y, a.y, fmaf(h4.x, a.x, dot[r][t]))));
          }
        }
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
          h_row[r] = bf16_unpack4(perm_raw[r].z, perm_raw[r].w);
        const int f4_hi = f4_lo + GROUPS;
#pragma unroll
        for (int t = 0; t < STEPS; ++t) {
          const float4 a = reinterpret_cast<const float4*>(result[t])[f4_hi];
#pragma unroll
          for (int r = 0; r < ROW_TILE; ++r) {
            const float4 h4 = h_row[r];
            dot[r][t] = fmaf(h4.w, a.w, fmaf(h4.z, a.z,
                fmaf(h4.y, a.y, fmaf(h4.x, a.x, dot[r][t]))));
          }
        }
      }
#pragma unroll
      for (int r = 0; r < ROW_TILE; ++r) {
        const int row = rlocal + (base + r) * PASS_ROWS;
        group_sums<STEPS, GROUPS>(dot[r], lane, [&](int t, float sum) {
          const float val = sum + result[STEPS + t][row0 + row];
          if constexpr (plain)
            out_head[(long)t * out_step + row] = PLA_FLOAT2BF16(val);
          else
            stage[t][row] = val;
        });
      }
    }
    if constexpr (plain) return;
  } else if constexpr (BF16_STATE) {
    if constexpr (plain && STEPS <= 6 && PASSES >= 4) {
      constexpr int ROW_TILE = 4;
      static_assert(PASSES % ROW_TILE == 0);
      const long out_step = (long)H * DIM;
      BF16* out_head = out + (long)bos * out_step + h * DIM + row0;
#pragma unroll
      for (int base = 0; base < PASSES; base += ROW_TILE) {
        float dot[ROW_TILE][STEPS] = {};
        uint2 slice_raw[2][ROW_TILE];
        auto load_slice = [&](int bank, int i) {
          const int off = 4 * (kg + GROUPS * i);
#pragma unroll
          for (int r = 0; r < ROW_TILE; ++r) {
            const int pass = base + r;
            slice_raw[bank][r] = pass < EARLY
                ? early_raw4[pass < EARLY ? pass : 0][i]
                : state_load4_bf16_raw(state + (rlocal + pass * PASS_ROWS) * DK + off);
          }
        };
        load_slice(0, 0);
#pragma unroll
        for (int i = 0; i < VECTORS; ++i) {
          if (i + 1 < VECTORS) load_slice((i + 1) & 1, i + 1);
          float4 h_row[ROW_TILE];
#pragma unroll
          for (int r = 0; r < ROW_TILE; ++r) {
            const uint2 raw = slice_raw[i & 1][r];
            h_row[r] = bf16_unpack4(raw.x, raw.y);
          }
          const int f4 = kg + GROUPS * i;
#pragma unroll
          for (int t = 0; t < STEPS; ++t) {
            const float4 a = reinterpret_cast<const float4*>(result[t])[f4];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
              const float4 h4 = h_row[r];
              dot[r][t] = fmaf(h4.w, a.w, fmaf(h4.z, a.z,
                  fmaf(h4.y, a.y, fmaf(h4.x, a.x, dot[r][t]))));
            }
          }
        }
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
          const int row = rlocal + (base + r) * PASS_ROWS;
          group_sums<STEPS, GROUPS>(dot[r], lane, [&](int t, float sum) {
            out_head[(long)t * out_step + row] =
                PLA_FLOAT2BF16(sum + result[STEPS + t][row0 + row]);
          });
        }
      }
      return;
    } else {
      static_assert(!PROTECT, "native protection uses FP32 state");
#pragma unroll
      for (int pass = 0; pass < PASSES; pass += PREFETCH) {
        uint2 loaded_raw[PREFETCH][VECTORS];
#pragma unroll
        for (int pair = 0; pair < PREFETCH; ++pair) {
          const int p = pass + pair;
#pragma unroll
          for (int i = 0; i < VECTORS; ++i) {
            loaded_raw[pair][i] = p < EARLY
                ? early_raw4[p < EARLY ? p : 0][i]
                : state_load4_bf16_raw(
                      state + (rlocal + p * PASS_ROWS) * DK + 4 * (kg + GROUPS * i));
          }
        }
        float dot[PREFETCH][STEPS] = {};
#pragma unroll
        for (int i = 0; i < VECTORS; ++i) {
          float4 s_row[PREFETCH];
#pragma unroll
          for (int pair = 0; pair < PREFETCH; ++pair) {
            const uint2 raw = loaded_raw[pair][i];
            s_row[pair] = bf16_unpack4(raw.x, raw.y);
          }
          const int f4 = kg + GROUPS * i;
#pragma unroll
          for (int p = 0; p < STEPS; ++p) {
            const float4 a = reinterpret_cast<const float4*>(result[p])[f4];
#pragma unroll
            for (int pair = 0; pair < PREFETCH; ++pair) {
              const float4 s = s_row[pair];
              dot[pair][p] = fmaf(s.w, a.w, fmaf(s.z, a.z,
                  fmaf(s.y, a.y, fmaf(s.x, a.x, dot[pair][p]))));
            }
          }
        }
#pragma unroll
        for (int pair = 0; pair < PREFETCH; ++pair) {
          const int row = rlocal + (pass + pair) * PASS_ROWS;
          group_sums<STEPS, GROUPS>(dot[pair], lane, [&](int step, float s) {
            stage[step][row] = s + result[STEPS + step][row0 + row];
          });
        }
      }
    }
  } else if constexpr (MODE == Out::kPlainTile6) {
    static_assert(STEPS == 6 && VS == 1 && !NATIVE && sizeof(StateT) == sizeof(float));
    constexpr int ROW_TILE = 4;
    static_assert(PASSES % ROW_TILE == 0);
#pragma unroll
    for (int base = 0; base < PASSES; base += ROW_TILE) {
      float dot[ROW_TILE][STEPS] = {};
      float4 slice[2][ROW_TILE];
      auto load_slice = [&](int bank, int i) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
          const int pass = base + r;
          slice[bank][r] = pass < EARLY ? early[pass < EARLY ? pass : 0][i] :
              state_load4(state + (rlocal + pass * PASS_ROWS) * DK + 4 * (kg + GROUPS * i));
        }
      };
      load_slice(0, 0);
#pragma unroll
      for (int i = 0; i < VECTORS; ++i) {
        if (i + 1 < VECTORS) load_slice((i + 1) & 1, i + 1);
        const int f4 = kg + GROUPS * i;
#pragma unroll
        for (int t = 0; t < STEPS; ++t) {
          const float4 a = reinterpret_cast<const float4*>(result[t])[f4];
#pragma unroll
          for (int r = 0; r < ROW_TILE; ++r) {
            const float4 h4 = slice[i & 1][r];
            dot[r][t] = fmaf(h4.w, a.w, fmaf(h4.z, a.z,
                fmaf(h4.y, a.y, fmaf(h4.x, a.x, dot[r][t]))));
          }
        }
      }
#pragma unroll
      for (int r = 0; r < ROW_TILE; ++r) {
        const int row = rlocal + (base + r) * PASS_ROWS;
        group_sums<STEPS, GROUPS>(dot[r], lane, [&](int t, float sum) {
          out[(long)(bos + t) * H * DIM + h * DIM + row] =
              PLA_FLOAT2BF16(sum + result[STEPS + t][row]);
        });
      }
    }
  } else {
#pragma unroll
  for (int pass = 0; pass < PASSES; pass += PREFETCH) {
    float4 loaded[PREFETCH][VECTORS];
#pragma unroll
    for (int pair = 0; pair < PREFETCH; ++pair) {
      const int p = pass + pair;
      float magnitude = 0.f;
#pragma unroll
      for (int i = 0; i < VECTORS; ++i) {
        loaded[pair][i] = p < EARLY
            ? early[p < EARLY ? p : 0][i]
            : state_load4(state + (rlocal + p * PASS_ROWS) * DK + 4 * (kg + GROUPS * i));
        if constexpr (PROTECT) {
          if (native.precision_flags) {
            const float4 s = loaded[pair][i];
            magnitude = fmaxf(magnitude,
                fmaxf(fmaxf(fabsf(s.x), fabsf(s.y)),
                      fmaxf(fabsf(s.z), fabsf(s.w))));
          }
        }
      }
      if constexpr (PROTECT) {
        if (native.precision_flags) {
          magnitude = bfly_max(magnitude, GROUPS);
          if (kg == 0) state_max[rlocal + p * PASS_ROWS] = magnitude;
        }
      }
    }
    float dot[PREFETCH][STEPS] = {};
#pragma unroll
    for (int i = 0; i < VECTORS; ++i) {
      const int f4 = kg + GROUPS * i;
#pragma unroll
      for (int p = 0; p < STEPS; ++p) {
        const float4 a = reinterpret_cast<const float4*>(result[p])[f4];
#pragma unroll
        for (int pair = 0; pair < PREFETCH; ++pair) {
          const float4 s = loaded[pair][i];
          dot[pair][p] = fmaf(s.w, a.w, fmaf(s.z, a.z,
              fmaf(s.y, a.y, fmaf(s.x, a.x, dot[pair][p]))));
        }
      }
    }
#pragma unroll
    for (int pair = 0; pair < PREFETCH; ++pair) {
      const int row = rlocal + (pass + pair) * PASS_ROWS;
      group_sums<STEPS, GROUPS>(dot[pair], lane, [&](int step, float s) {
        const float bias = result[STEPS + step][row0 + row];
        if constexpr (PROTECT) {
          if (native.precision_flags) {
            // Preserve the value-update term bound in the consumed bias slot.
            // The final guard adds ||H0_row||inf * ||qeff_step||1, which also
            // bounds cancellation inside the state projection itself.
            result[STEPS + step][row0 + row] = stage[step][row];
          }
        }
        stage[step][row] = s + bias;
      });
    }
  }
  }
  if constexpr (MODE == Out::kPlainTile6) return;
  if constexpr (MODE == Out::kNorm || MODE == Out::kNormPrefetch4 || WIDE || MODE == Out::kNormSinglePass4 || tc02_fast_norm) {
    // Thread tid owns value row tid of every step; issue its gate and weight
    // loads before the barrier so they overlap it.
    float gate[STEPS], weight;
    if (channel_worker) {
    const long gate_stride = tc02_packed ? static_cast<long>(H) * DIM : onorm.gate_stride;
#pragma unroll
    for (int step = 0; step < STEPS; ++step) {
      const int tok = bos + (step < n_tok ? step : n_tok - 1);
      gate[step] = PLA_BF162FLOAT(static_cast<const BF16*>(onorm.gate)[
          tok * gate_stride + ch]);
    }
    weight = onorm.weight[channel];
    }
    __syncthreads();
    if (!channel_worker) return;
#pragma unroll
    for (int step = 0; step < STEPS; ++step) {
      // Every warp reduces the whole row itself rather than publishing one sum.
      float sum = 0.f;
      if constexpr (tc02_fast_norm) {
        const float4 o = reinterpret_cast<const float4*>(stage[step])[lane];
        sum = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
      } else {
#pragma unroll
        for (int m = 0; m < DIM / 32; ++m) {
          const float o = stage[step][lane + m * 32];
          sum += o * o;
        }
      }
      const float rms = rsqrtf(bfly_add(sum, 32) * (1.0f / DIM) + onorm.eps);
      if (step < n_tok)
        out[(long)(bos + step) * H * DIM + ch] = PLA_FLOAT2BF16(
            stage[step][channel] * rms * weight * ppu_sigmoid(gate[step]));
    }
    return;
  }
  __syncthreads();
  if constexpr (PROTECT) {
    if (native.precision_flags) {
      // The state projection is finished, so these reduction temporaries do
      // not overlap its live registers. One transpose reduction replaces the
      // separate query reduction and four pairs of output butterflies.
      float conditioning[4 * STEPS + 1];
#pragma unroll
      for (int step = 0; step < STEPS; ++step) {
        const float value = stage[step][tid];
        conditioning[step] = fabsf(result[step][tid]);
        conditioning[STEPS + step] = query_terms[step][tid];
        conditioning[2 * STEPS + step] = fabsf(value);
        conditioning[3 * STEPS + step] = result[STEPS + step][tid];
        if (step < n_tok)
          out[(long)(bos + step) * H * DIM + h * DIM + tid] =
              PLA_FLOAT2BF16(value);
      }
      conditioning[4 * STEPS] = state_max[tid];
      group_sums<4 * STEPS + 1, 32>(conditioning, lane,
          [&](int i, float s) { partial[warp][i] = s; });
      __syncthreads();
      // Four adjacent lanes publish one contiguous head flag vector. Every
      // valid head writes once; early-return paths above write explicit zeroes.
      if (tid < 4) {
        bool risky = false;
#pragma unroll
        for (int step = 0; step < STEPS; ++step) {
          float residual = 0.f, terms = 0.f;
#pragma unroll
          for (int w = 0; w < WARPS; ++w) {
            residual += partial[w][step];
            terms += partial[w][STEPS + step];
          }
          if (step < n_tok)
            risky |= precision_risk(residual, terms) ||
                     precision_risk(partial[tid][2 * STEPS + step],
                                    residual * partial[tid][4 * STEPS] +
                                    partial[tid][3 * STEPS + step]);
        }
        native.precision_flags[((long)n * H + h) * 4 + tid] = risky;
      }
      return;
    }
  }
  if constexpr (MODE == Out::kPlainTc02S4) {
#pragma unroll
    for (int step = 0; step < STEPS; ++step)
      out[(long)(bos + step) * H * DIM + ch] = PLA_FLOAT2BF16(stage[step][channel]);
    return;
  }
  for (int i = tid; i < STEPS * ROWS; i += 128) {
    const int step = i / ROWS, r = i % ROWS;
    if (step < n_tok) {
      if constexpr (MODE == Out::kStage || MODE == Out::kStageTc02S8)
        onorm.staging[(long)(bos + step) * H * DIM + h * DIM + row0 + r] =
            stage[step][r];
      else
        out[(long)(bos + step) * H * DIM + h * DIM + row0 + r] =
            PLA_FLOAT2BF16(stage[step][r]);
    }
  }
}

__device__ __forceinline__ double accurate_sigmoid(double x) {
  if (x >= 0.0) return 1.0 / (1.0 + ::exp(-x));
  const double e = ::exp(x);
  return e / (1.0 + e);
}

__device__ __forceinline__ double accurate_gate(double a, double x,
                                                double lower_bound) {
  if (x == 0.0) return lower_bound * 0.5;
  // x is a sum of finite BF16/FP32 inputs. Outside this range even the
  // smallest nonzero such sum is saturated, or the product is negligible.
  if (a > 700.0) return x > 0.0 ? lower_bound : 0.0;
  if (a < -700.0) return lower_bound * 0.5;
  return lower_bound * accurate_sigmoid(::exp(a) * x);
}

__device__ __forceinline__ double accurate_warp_sum(double x) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
  return x;
}

// Conditional native precision repair. A separate kernel keeps FP64 state and math
// out of the common kernels' register allocation. Each CTA first scans 128
// head/request pairs and cooperatively repairs only selected pairs. Persistent
// state is read-only, so the common output can safely be overwritten here.
//
// The common kernels publish observed cancellation flags. Very negative gate
// bounds retain a direct guard; A_log and beta magnitudes alone do not select
// this slow path. This is not a universal finite-input conditioning proof.
__global__ __launch_bounds__(128) void verify_precise_native(
    const BF16* x_q, const BF16* x_k, const BF16* x_v,
    const BF16* g_in, const BF16* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const BF16* cs_q, const BF16* cs_k, const BF16* cs_v,
    const float* a_log, const float* dt_bias, const float* h0,
    BF16* out, BF16* ic_q, BF16* ic_k, BF16* ic_v,
    BF16* rawv, BF16* rawk, float* ring_g, float* ring_beta,
    IndexArg slots, IndexArg cu, int H, int N, int Q,
    float scale, float lower_bound, VerifyStrides strides,
    pla::kda_mtp::NativeVerify native) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  auto read_index = [](IndexArg arg, int i) -> int64_t {
    return arg.wide ? static_cast<const int64_t*>(arg.data)[i * arg.stride] :
                      static_cast<const int*>(arg.data)[i * arg.stride];
  };
  const int64_t first = static_cast<int64_t>(blockIdx.x) * 128;
  const int64_t candidate = first + tid;
  bool repair = false;
  if (candidate < static_cast<int64_t>(H) * N) {
    const int n = candidate / H, h = candidate % H;
    const int64_t begin = read_index(cu, n), end = read_index(cu, n + 1);
    const int64_t source = read_index(slots, n);
    if (read_index(cu, 0) == 0 && begin >= 0 && end > begin &&
        end <= native.tokens && end - begin <= Q &&
        source > native.null_block_id && source < native.slots) {
      repair = lower_bound < -32.f;
      if (native.precision_flags) {
        const int* flags = native.precision_flags + candidate * 4;
        repair |= flags[0] || flags[1] || flags[2] || flags[3];
      }
    }
  }
  __shared__ unsigned masks[4];
  const unsigned mask = __ballot_sync(0xffffffffu, repair);
  if (lane == 0) masks[warp] = mask;
  __syncthreads();
  if (!(masks[0] | masks[1] | masks[2] | masks[3])) return;

  __shared__ double sq[DIM], sk[DIM], sv[DIM], sd[DIM];
  __shared__ double norm_q[4], norm_k[4], inv_q, inv_k;
  // Four warps own 32 value rows per pass. Each lane retains only four key
  // components for each of eight rows, rather than an entire state row.
  constexpr int VALUE_ROWS = 8;
  for (int group = 0; group < 4; ++group) {
    unsigned remaining = masks[group];
    while (remaining) {
      const int selected = __ffs(remaining) - 1;
      remaining &= remaining - 1;
      const int64_t identity = first + group * 32 + selected;
      const int n = identity / H, h = identity % H;
      const int64_t begin = read_index(cu, n), end = read_index(cu, n + 1);
      const int source = static_cast<int>(read_index(slots, n));
      const long channel = static_cast<long>(h) * DIM + tid;
      double weights_q[4], weights_k[4], weights_v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        weights_q[j] = w_q[channel * 4 + j];
        weights_k[j] = w_k[channel * 4 + j];
        weights_v[j] = w_v[channel * 4 + j];
      }
      const double a = a_log[h], bias = dt_bias[channel];
      for (int pass = 0; pass < DIM / (4 * VALUE_ROWS); ++pass) {
        double state[VALUE_ROWS][4];
#pragma unroll
        for (int row = 0; row < VALUE_ROWS; ++row) {
          const int value_row = pass * 4 * VALUE_ROWS + warp * VALUE_ROWS + row;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            state[row][j] = h0[static_cast<long>(source) * native.state_slot_stride +
                (static_cast<long>(h) * DIM + value_row) * DIM + lane + j * 32];
        }
        double history_q[3], history_k[3], history_v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          history_q[j] = PLA_BF162FLOAT(cs_q[static_cast<long>(source) * strides.cs_q.slot +
              channel * strides.cs_q.channel + j * strides.cs_q.window]);
          history_k[j] = PLA_BF162FLOAT(cs_k[static_cast<long>(source) * strides.cs_k.slot +
              channel * strides.cs_k.channel + j * strides.cs_k.window]);
          history_v[j] = PLA_BF162FLOAT(cs_v[static_cast<long>(source) * strides.cs_v.slot +
              channel * strides.cs_v.channel + j * strides.cs_v.window]);
        }
        for (int t = 0; t < end - begin; ++t) {
          const long token = begin + t;
          const double xq = PLA_BF162FLOAT(x_q[token * strides.x_q + channel]);
          const double xk = PLA_BF162FLOAT(x_k[token * strides.x_k + channel]);
          const double xv = PLA_BF162FLOAT(x_v[token * strides.x_v + channel]);
          double q = xq * weights_q[3], k = xk * weights_k[3], v = xv * weights_v[3];
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            q += history_q[j] * weights_q[j];
            k += history_k[j] * weights_k[j];
            v += history_v[j] * weights_v[j];
          }
          q *= accurate_sigmoid(q);
          k *= accurate_sigmoid(k);
          v *= accurate_sigmoid(v);
          const double gate = accurate_gate(a,
              static_cast<double>(PLA_BF162FLOAT(g_in[token * strides.g + channel])) + bias,
              static_cast<double>(lower_bound));
          const double beta = accurate_sigmoid(
              static_cast<double>(PLA_BF162FLOAT(beta_in[token * strides.beta + h])));
          history_q[0] = history_q[1]; history_q[1] = history_q[2]; history_q[2] = xq;
          history_k[0] = history_k[1]; history_k[1] = history_k[2]; history_k[2] = xk;
          history_v[0] = history_v[1]; history_v[1] = history_v[2]; history_v[2] = xv;
          sq[tid] = q; sk[tid] = k; sv[tid] = v; sd[tid] = ::exp(gate);
          const double qsum = accurate_warp_sum(q * q);
          const double ksum = accurate_warp_sum(k * k);
          if (lane == 0) { norm_q[warp] = qsum; norm_k[warp] = ksum; }
          if (pass == 0) {
            const long record = ((static_cast<long>(n) * H + h) * Q + t) * DIM + tid;
            rawk[record] = PLA_FLOAT2BF16(static_cast<float>(k));
            rawv[record] = PLA_FLOAT2BF16(static_cast<float>(v));
            ring_g[record] = static_cast<float>(gate);
            if (tid == 0) ring_beta[(static_cast<long>(n) * H + h) * Q + t] = static_cast<float>(beta);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
              ic_q[static_cast<long>(n) * strides.ic_q.row + t * strides.ic_q.step +
                  channel * strides.ic_q.channel + j * strides.ic_q.window] =
                  PLA_FLOAT2BF16(static_cast<float>(history_q[j]));
              ic_k[static_cast<long>(n) * strides.ic_k.row + t * strides.ic_k.step +
                  channel * strides.ic_k.channel + j * strides.ic_k.window] =
                  PLA_FLOAT2BF16(static_cast<float>(history_k[j]));
              ic_v[static_cast<long>(n) * strides.ic_v.row + t * strides.ic_v.step +
                  channel * strides.ic_v.channel + j * strides.ic_v.window] =
                  PLA_FLOAT2BF16(static_cast<float>(history_v[j]));
            }
          }
          __syncthreads();
          if (tid == 0) {
            inv_q = static_cast<double>(scale) / ::sqrt(norm_q[0] + norm_q[1] + norm_q[2] + norm_q[3] + 1.0e-6);
            inv_k = 1.0 / ::sqrt(norm_k[0] + norm_k[1] + norm_k[2] + norm_k[3] + 1.0e-6);
          }
          __syncthreads();
          sq[tid] *= inv_q; sk[tid] *= inv_k;
          __syncthreads();
#pragma unroll
          for (int row = 0; row < VALUE_ROWS; ++row) {
            const int value_row = pass * 4 * VALUE_ROWS + warp * VALUE_ROWS + row;
            double dot_k = 0.0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int key = lane + j * 32;
              state[row][j] *= sd[key];
              dot_k = ::fma(state[row][j], sk[key], dot_k);
            }
            dot_k = accurate_warp_sum(dot_k);
            const double delta = (sv[value_row] - dot_k) * beta;
            double dot_q = 0.0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int key = lane + j * 32;
              state[row][j] = ::fma(delta, sk[key], state[row][j]);
              dot_q = ::fma(state[row][j], sq[key], dot_q);
            }
            dot_q = accurate_warp_sum(dot_q);
            if (lane == 0)
              out[token * H * DIM + static_cast<long>(h) * DIM + value_row] =
                  PLA_FLOAT2BF16(static_cast<float>(dot_q));
          }
          __syncthreads();
        }
      }
    }
  }
}

}  // namespace

namespace pla {
namespace kda_mtp {
namespace {
template <typename StateT, int VS, Out MODE, int DK = DIM>
void launch_verify_vsplit(
    const void* x_q, const void* x_k, const void* x_v,
    const void* g_in, const void* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const void* cs_q, const void* cs_k, const void* cs_v,
    const float* a_log, const float* dt_bias, const void* h0,
    void* out, void* ic_q, void* ic_k, void* ic_v,
    void* ring_rawv, void* ring_rawk, float* ring_g, float* ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu_seqlens,
    int H, int N, int t_loop, int ring_len,
    float scale, float lower_bound, VerifyStrides strides,
    const OnormArgs& onorm, hggcStream_t stream) {
  const int smem = MODE == Out::kStageWindow16 ? 16 * sizeof(PreparedToken) : sizeof(Smem);
  dim3 grid(H, N, VS);
#define PLA_VERIFY_GENERIC_ARGS                                                \
      static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k),            \
      static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in),           \
      static_cast<const BF16*>(beta_in), w_q, w_k, w_v,                        \
      static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k),          \
      static_cast<const BF16*>(cs_v), a_log, dt_bias, static_cast<const StateT*>(h0), \
      static_cast<BF16*>(out), static_cast<BF16*>(ic_q),                       \
      static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v),                      \
      static_cast<BF16*>(ring_rawv), static_cast<BF16*>(ring_rawk),            \
      ring_g, ring_beta, slot_idx, scratch_idx, cu_seqlens,                    \
      H, t_loop, ring_len, scale, lower_bound, strides
  if constexpr (MODE == Out::kPlain) {
    if (smem > 48 * 1024) {
      hggcFuncSetAttribute(verify_kernel<VS, MODE, false, StateT, DK>,
                           hggcFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    verify_kernel<VS, MODE, false, StateT, DK><<<grid, THREADS, smem, stream>>>(PLA_VERIFY_GENERIC_ARGS);
  } else {
    if (smem > 48 * 1024) {
      hggcFuncSetAttribute(verify_kernel<VS, MODE, false, StateT, DK, OnormArgs>,
                           hggcFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    verify_kernel<VS, MODE, false, StateT, DK, OnormArgs><<<grid, THREADS, smem, stream>>>(
        PLA_VERIFY_GENERIC_ARGS, onorm);
  }
#undef PLA_VERIFY_GENERIC_ARGS
}

// DK64 processes a complete value row and can normalize it in the same block.
template <typename StateT, int VS, bool WINDOW16 = false, int DK = DIM, typename... Args>
void launch_verify_generic(const OnormArgs& onorm, hggcStream_t stream,
                           Args... args) {
  if constexpr (WINDOW16)
    launch_verify_vsplit<StateT, VS, Out::kStageWindow16, DK>(args..., onorm, stream);
  else if (onorm.gate == nullptr)
    launch_verify_vsplit<StateT, VS, Out::kPlain, DK>(args..., onorm, stream);
  else if constexpr (DK == 64)
    launch_verify_vsplit<StateT, VS, Out::kNorm, DK>(args..., onorm, stream);
  else
    launch_verify_vsplit<StateT, VS, Out::kStage, DK>(args..., onorm, stream);
}

void launch_onorm(void* out, const OnormArgs& onorm, int rows, int H,
                  hggcStream_t stream) {
  onorm_kernel<<<(rows + ONORM_ROWS_PER_CTA - 1) / ONORM_ROWS_PER_CTA,
                 32 * ONORM_ROWS_PER_CTA, 0, stream>>>(
      static_cast<BF16*>(out), onorm, rows, H);
}

// Cache lazy/eager resident CTA counts per thread, window, and state dtype
// for the current device. Refresh on device changes; failed queries use lazy.
template <int STEPS, typename StateT = float>
bool verify_steps_eager_at(int64_t ctas, int device) {
  const int64_t forced = verify_eager_override();
  if (forced != 0) return forced > 0;
  static thread_local int cached_device = -1;
  static thread_local std::pair<int64_t, int64_t> caps(0, 0);
  if (cached_device != device) {
    int cus = 0, lazy = 0, eager = 0;
    if (hggcDeviceGetAttribute(&cus, hggcDevAttrMultiProcessorCount, device) !=
            hggcSuccess ||
        hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &lazy, verify_steps_kernel<STEPS, 1, false, Out::kPlain, false, StateT>, 128, 0) !=
            hggcSuccess ||
        hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &eager, verify_steps_kernel<STEPS, 1, true, Out::kPlain, false, StateT>, 128, 0) !=
            hggcSuccess)
      return false;
    caps = std::pair<int64_t, int64_t>(static_cast<int64_t>(cus) * lazy,
                                       static_cast<int64_t>(cus) * eager);
    cached_device = device;
  }
  return verify_steps_eager(ctas, caps.first, caps.second);
}

// Cache the CC 8.x minor version for shape-based dispatch; retry failed queries.
int verify_cc8_minor_at(int device) {
  static thread_local int cached_device = -1;
  static thread_local int cc_minor = -1;
  if (cached_device != device) {
    int major = 0, minor = 0;
    if (hggcDeviceGetAttribute(&major, hggcDevAttrComputeCapabilityMajor, device) !=
            hggcSuccess ||
        hggcDeviceGetAttribute(&minor, hggcDevAttrComputeCapabilityMinor, device) !=
            hggcSuccess)
      return -1;
    cc_minor = major == 8 ? minor : -1;
    cached_device = device;
  }
  return cc_minor;
}

bool verify_tc01_at(int device) {
  return verify_cc8_minor_at(device) == 0;
}

bool verify_norm_prefetch4_at(int H, int N, int device) {
  const int64_t ctas = static_cast<int64_t>(H) * N;
  return ctas > 8 && ctas <= 36 && verify_tc01_at(device);
}


bool verify_norm_wide256_at(int H, int N, int device) {
  const int64_t ctas = static_cast<int64_t>(H) * N;
  return ctas > 36 && ctas <= 48 && verify_tc01_at(device);
}

int verify_compute_units_at(int device) {
  static thread_local int cached_device = -1;
  static thread_local int cus = 0;
  if (cached_device != device) {
    int count = 0;
    if (hggcDeviceGetAttribute(&count, hggcDevAttrMultiProcessorCount, device) != hggcSuccess)
      return 0;
    cus = count;
    cached_device = device;
  }
  return cus;
}

bool verify_tc01_64cu_at(int device) {
  return verify_tc01_at(device) && verify_compute_units_at(device) == 64;
}

bool verify_tc02_39cu_at(int device) {
  return verify_cc8_minor_at(device) == 9 && verify_compute_units_at(device) == 39;
}

template <int STEPS, typename StateT = float>
bool verify_steps_eager_tc02(int64_t ctas, bool norm, int device, bool tc02_39cu,
                             bool float_aligned_l16) {
  const int64_t forced = verify_eager_override();
  if (forced != 0) return forced > 0;
  if constexpr (std::is_same_v<StateT, BF16>) {
    // Double-buffered 4-row BF16 projection hides per-pass HBM latency without
    // holding 16 VGPRs of early state across the channel/triangle phases once
    // STEPS >= 4; STEPS <= 3 has low enough registers to follow occupancy.
    if constexpr (STEPS >= 4) {
      if (!norm) return false;
    }
  }
  if (tc02_39cu && float_aligned_l16) {
    if constexpr (STEPS == 2) {
      if (norm) {
        if (ctas > 48 && ctas <= 168) return true;
        if (ctas > 512 && ctas <= 16 * 39) return false;
      }
    } else if constexpr (STEPS == 3) {
      if (!norm && ctas >= 232 && ctas <= 312) return true;
    } else if constexpr (STEPS == 4) {
      if (norm && ctas > 60 && ctas <= 192) return true;
      if (ctas > 468 && ctas <= 546) return false;
    } else if constexpr (STEPS == 6) {
      if (!norm && ctas > 468) return false;
    } else if constexpr (STEPS == 8) {
      if (norm) {
        if (ctas >= 60 && ctas <= 6 * 39) return true;
        if (ctas > 390) return false;
      }
    }
  }
  return verify_steps_eager_at<STEPS, StateT>(ctas, device);
}

bool verify_single_pass4_at(int H, int N, int device, bool norm) {
  const int64_t ctas = static_cast<int64_t>(H) * N;
  if ((ctas <= 1536 || ctas > 1728) && (!norm || ctas <= 2304 || ctas > 2400)) return false;
  return verify_tc01_64cu_at(device);
}
template <int DK = DIM>
bool steps_packed(int H, int steps, const VerifyStrides& strides, int ring_len = 16) {
  const long channels = static_cast<long>(H) * DK;
  const long qkv = 2 * channels + static_cast<long>(H) * DIM;
  const long window = 3 * qkv;
  const auto packed_conv = [=](const auto& s) {
    return s.channel == 1 && s.window == qkv && s.slot == window;
  };
  const auto packed_scratch = [=](const auto& s) {
    const long used = static_cast<long>(steps) * window;
    return s.channel == 1 && s.window == qkv && s.step == window &&
           (DK == 64 ? s.row >= used : s.row == used);
  };
  if constexpr (DK == 64) {
    // The verify host validates the minimum input widths. Every BF16
    // pair access must stay aligned after stepping to the next row.
    if ((strides.x_v | strides.ic_v.row) & 1L) return false;
    // Each pitch also covers the channels of one token.
    const long limit = INT32_MAX / steps;
    if (strides.x_q > limit || strides.x_k > limit || strides.x_v > limit || strides.g > limit)
      return false;
  } else if (strides.x_q != qkv || strides.x_k != qkv || strides.x_v != qkv ||
             strides.g != channels || strides.beta != H) {
    return false;
  }
  const long ring_heads = static_cast<long>(ring_len) * H;
  if (!packed_conv(strides.cs_q) || !packed_conv(strides.cs_k) || !packed_conv(strides.cs_v) ||
      !packed_scratch(strides.ic_q) || !packed_scratch(strides.ic_k) || !packed_scratch(strides.ic_v) ||
      strides.replay.state.slot != channels * DIM || strides.replay.rawk.row != ring_heads * DK ||
      strides.replay.rawv.row != ring_heads * DIM || strides.replay.gate.row != ring_heads * DK ||
      strides.replay.beta.row != ring_heads) return false;
  return true;
}
bool plain_six_packed(int H, const VerifyStrides& strides) {
  return steps_packed(H, 6, strides);
}

}  // namespace

template <typename StateT>
void launch_verify_typed(
    const void* x_q, const void* x_k, const void* x_v,
    const void* g_in, const void* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const void* cs_q, const void* cs_k, const void* cs_v,
    const float* a_log, const float* dt_bias, const void* h0,
    void* out, void* ic_q, void* ic_k, void* ic_v,
    void* ring_rawv, void* ring_rawk, float* ring_g, float* ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu_seqlens,
    int H, int N, int t_loop, int ring_len,
    float scale, float lower_bound, VerifyStrides strides,
    const OnormArgs& onorm, hggcStream_t stream) {
  const bool norm = onorm.gate != nullptr;
  const int rows = N * t_loop * H;
  int device = -1;
#define PLA_VERIFY_ARGS                                                        \
  onorm, stream, x_q, x_k, x_v, g_in, beta_in, w_q, w_k, w_v, cs_q, cs_k,    \
      cs_v, a_log, dt_bias, h0, out, ic_q, ic_k, ic_v, ring_rawv, ring_rawk,   \
      ring_g, ring_beta, slot_idx, scratch_idx, cu_seqlens, H, N, t_loop,      \
      ring_len, scale, lower_bound, strides
#define PLA_VERIFY_STEPS_ARGS                                                  \
      static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k),            \
      static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in),           \
      static_cast<const BF16*>(beta_in), w_q, w_k, w_v,                        \
      static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k),          \
      static_cast<const BF16*>(cs_v), a_log, dt_bias,                          \
      static_cast<BF16*>(out), static_cast<BF16*>(ic_q),                       \
      static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v),                      \
      static_cast<BF16*>(ring_rawv), static_cast<BF16*>(ring_rawk),            \
      ring_g, ring_beta, slot_idx, scratch_idx, cu_seqlens,                    \
      H, ring_len, scale, lower_bound, strides, static_cast<const StateT*>(h0)
  const bool aligned_weights = reinterpret_cast<uintptr_t>(w_q) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(w_k) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(w_v) % 16 == 0;
  if (strides.replay.key_dim == 64) {
    // Dense rectangular windows use the same projected-state algorithm.
    // Keep the recurrent kernel for non-dense rings and general windows.
    if constexpr (std::is_same_v<StateT, float> || std::is_same_v<StateT, BF16>) {
      if (strides.replay.dense_rings && aligned_weights && strides.replay.state_aligned &&
          verify_fast_gate() >= 0 && (int64_t)H * N >= verify_fast_gate() &&
          t_loop >= 2 && t_loop <= 10 && current_device_is_ppu15()) {
        const bool packed64 = ring_len >= t_loop && H <= INT32_MAX / (10 * 3 * 256) &&
            steps_packed<64>(H, t_loop, strides, ring_len) &&
            ((reinterpret_cast<uintptr_t>(x_v) | reinterpret_cast<uintptr_t>(cs_v) |
              reinterpret_cast<uintptr_t>(ic_v) | reinterpret_cast<uintptr_t>(ring_rawv) |
              reinterpret_cast<uintptr_t>(out)) & 3u) == 0;
        const auto launch = [&](auto steps) {
          constexpr int count = decltype(steps)::value;
          if (packed64) {
            // The optional DK64 kernels take FP32 checkpoints. BF16 uses
            // the typed packed kernel below for every VERIFY64 mode.
            if constexpr (std::is_same_v<StateT, float>) {
              const int64_t v64_mode = pla::kda_mtp::verify64_opt_mode();
              if (v64_mode == 2) {
                if (norm)
                  verify64_steps_256<count, OnormArgs>
                      <<<dim3(H, N), 256, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
                else
                  verify64_steps_256<count>
                      <<<dim3(H, N), 256, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
                return;
              }
              if (v64_mode >= 1) {
                if (v64_mode == 3) {
                  if (norm)
                    verify64_steps_opt<count, 2, false, OnormArgs>
                        <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
                  else
                    verify64_steps_opt<count, 2, false>
                        <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
                  return;
                }
                if (v64_mode == 4) {
                  if (norm)
                    verify64_steps_opt<count, 1, false, OnormArgs>
                        <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
                  else
                    verify64_steps_opt<count, 1, false>
                        <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
                  return;
                }
                if (v64_mode == 5) {
                  if (norm)
                    verify64_steps_opt<count, 1, true, OnormArgs>
                        <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
                  else
                    verify64_steps_opt<count, 1, true>
                        <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
                  return;
                }
                if (norm)
                  verify64_steps_opt<count, 2, true, OnormArgs>
                      <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
                else
                  verify64_steps_opt<count, 2, true>
                      <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
                return;
              }
            }
            if (norm)
              verify64_steps<count, StateT, OnormArgs>
                  <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
            else
              verify64_steps<count, StateT>
                  <<<dim3(H, N), 64, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            return;
          }
          if (norm)
            verify_steps_kernel<count, 1, false, Out::kNorm, false, StateT, 64, OnormArgs>
                <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
          else
            verify_steps_kernel<count, 1, false, Out::kPlain, false, StateT, 64>
                <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
        };
        switch (t_loop) {
          case 2: launch(std::integral_constant<int, 2>{}); return;
          case 3: launch(std::integral_constant<int, 3>{}); return;
          case 4: launch(std::integral_constant<int, 4>{}); return;
          case 5: launch(std::integral_constant<int, 5>{}); return;
          case 6: launch(std::integral_constant<int, 6>{}); return;
          case 7: launch(std::integral_constant<int, 7>{}); return;
          case 8: launch(std::integral_constant<int, 8>{}); return;
          case 9: launch(std::integral_constant<int, 9>{}); return;
          case 10: launch(std::integral_constant<int, 10>{}); return;
        }
      }
    }
    launch_verify_generic<StateT, 1, false, 64>(PLA_VERIFY_ARGS);
    return;
  }
  if (strides.replay.dense_rings && use_verify_fast(H, N, t_loop) &&
      hggcGetDevice(&device) == hggcSuccess && aligned_weights) {
    int split = norm ? verify_steps_split_norm(H, N, t_loop)
                     : verify_steps_split(H, N, t_loop);
    const bool tc02_39cu = verify_tc02_39cu_at(device);
    const bool float_aligned_l16 =
        std::is_same_v<StateT, float> && ring_len == 16 && strides.replay.state_aligned;
    if constexpr (sizeof(StateT) == sizeof(float)) {
      const int64_t ctas = static_cast<int64_t>(H) * N;
      if (!norm && t_loop == 4 && split == 2 && ctas >= 64 && ctas <= 72 &&
          ring_len == 16 && strides.replay.state_aligned && verify_split_override() == 0 &&
          verify_eager_override() == 0 && verify_tc01_64cu_at(device)) {
        split = 4;
      }
      // Isolated crossover experiment; indices and accepts remain device-dynamic.
      if (!norm && verify_split_override() == 0 && strides.replay.state_aligned &&
          t_loop == 4 && ring_len == 16 &&
          (static_cast<int64_t>(H) * N >= 176 && static_cast<int64_t>(H) * N < 200) &&
          current_device_is_ppu15()) {
        split = 1;
      }
      if (tc02_39cu && verify_split_override() == 0 && float_aligned_l16) {
        if (!norm) {
          if ((t_loop == 3 || t_loop == 4) && ctas >= 64 && ctas <= 96) split = 4;
          else if (t_loop == 4 && ctas >= 144 && ctas < 200) split = 1;
          else if (t_loop == 6 && ctas >= 120 && ctas <= 144) split = 2;
        } else {
          if (t_loop == 2 && ctas > 8 && ctas <= 48) split = 4;
          else if (t_loop == 4 && ctas >= 48 && ctas <= 60) split = 4;
          else if (t_loop == 8 && ctas > 12 && ctas <= 54) split = 4;
        }
      }
    }
#define PLA_VERIFY_STEPS_MODES(STEPS, VS, EAGER, NORM_MODE)                    \
  {                                                                            \
    if (norm)                                                                  \
      verify_steps_kernel<STEPS, VS, EAGER, NORM_MODE, false, StateT, DIM, OnormArgs> \
          <<<dim3(H, N, VS), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);  \
    else                                                                       \
      verify_steps_kernel<STEPS, VS, EAGER, Out::kPlain, false, StateT>          \
          <<<dim3(H, N, VS), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);         \
  }
#define PLA_VERIFY_STEPS_LAUNCH(STEPS)                                         \
  switch (split) {                                                             \
    case 8: PLA_VERIFY_STEPS_MODES(STEPS, 8, false, Out::kStage) break;        \
    case 4: PLA_VERIFY_STEPS_MODES(STEPS, 4, false, Out::kStage) break;        \
    case 2: PLA_VERIFY_STEPS_MODES(STEPS, 2, false, Out::kStage) break;        \
    default:                                                                   \
      if (verify_steps_eager_tc02<STEPS, StateT>(static_cast<int64_t>(H) * N, norm, \
                                                 device, tc02_39cu, float_aligned_l16)) \
        PLA_VERIFY_STEPS_MODES(STEPS, 1, true, Out::kNorm)                     \
      else                                                                     \
        PLA_VERIFY_STEPS_MODES(STEPS, 1, false, Out::kNorm)                    \
      break;                                                                   \
  }
    bool launched = true;
    switch (t_loop) {
      case 1: PLA_VERIFY_STEPS_LAUNCH(1); break;
      case 2:
        if constexpr (std::is_same_v<StateT, float>) {
          const int64_t ctas = static_cast<int64_t>(H) * N;
          if (norm && split == 1 && ring_len == 16 && strides.replay.state_aligned &&
              ctas > 512 &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              tc02_39cu) {
            if (steps_packed(H, 2, strides) && onorm.gate_stride == static_cast<long>(H) * DIM) {
              verify_steps_kernel<2, 1, false, Out::kNormTc02S2, false, StateT, DIM, OnormArgs>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
              break;
            }
            if (ctas <= 16 * 39) {
              verify_steps_kernel<2, 1, false, Out::kNorm, false, StateT, DIM, OnormArgs>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
              break;
            }
          }
        }
        if constexpr (sizeof(StateT) == sizeof(float)) {
          if (norm && split == 1 && strides.replay.state_aligned && ring_len == 16 &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              verify_norm_wide256_at(H, N, device) &&
              !verify_steps_eager_at<2>(static_cast<int64_t>(H) * N, device)) {
            verify_steps_kernel<2, 1, false, Out::kNormWide256, false, StateT, DIM, OnormArgs>
                <<<dim3(H, N), 256, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
            break;
          }
          if (norm && split == 1 && strides.replay.state_aligned && ring_len == 16 &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              verify_norm_prefetch4_at(H, N, device)) {
            verify_steps_kernel<2, 1, false, Out::kNormWide256Prefetch4, false, StateT, DIM, OnormArgs>
                <<<dim3(H, N), 256, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
            break;
          }
        }
        PLA_VERIFY_STEPS_LAUNCH(2); break;
      case 3:
        if constexpr (std::is_same_v<StateT, float>) {
          if (tc02_39cu && !norm && split == 2 && float_aligned_l16 &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              steps_packed(H, 3, strides)) {
            verify_steps_kernel<3, 2, false, Out::kPlainTc02S3, false, StateT>
                <<<dim3(H, N, 2), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            break;
          }
        }
        PLA_VERIFY_STEPS_LAUNCH(3); break;
      case 4:
        if constexpr (sizeof(StateT) == sizeof(float)) {
          const int64_t ctas = static_cast<int64_t>(H) * N;
          const bool shared_ring_pitch =
              strides.replay.rawk.row == strides.replay.rawv.row &&
              strides.replay.rawk.row == strides.replay.gate.row;
          if (tc02_39cu && split == 1 && float_aligned_l16 && shared_ring_pitch &&
              (norm ? ctas >= 200 : ctas > 468) &&
              !verify_steps_eager_tc02<4>(ctas, norm, device, tc02_39cu, float_aligned_l16)) {
            if (norm)
              verify_steps_kernel<4, 1, false, Out::kNormTc02S4, false, StateT, DIM, OnormArgs>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
            else
              verify_steps_kernel<4, 1, false, Out::kPlainTc02S4, false, StateT>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            break;
          }
          if (split == 1 && strides.replay.state_aligned && ring_len == 16 &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              verify_single_pass4_at(H, N, device, norm) &&
              !verify_steps_eager_at<4>(ctas, device)) {
            if (norm)
              verify_steps_kernel<4, 1, false, Out::kNormSinglePass4, false, StateT, DIM, OnormArgs>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
            else
              verify_steps_kernel<4, 1, false, Out::kPlainSinglePass4, false, StateT>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            break;
          }
        }
        PLA_VERIFY_STEPS_LAUNCH(4); break;
      case 5: PLA_VERIFY_STEPS_LAUNCH(5); break;
      case 6:
        if constexpr (std::is_same_v<StateT, float>) {
          const int64_t heads = static_cast<int64_t>(H) * N;
          if (!norm && split == 1 && ring_len == 16 && strides.replay.state_aligned &&
              H <= 16 && heads > 1280 && heads <= 1408 && verify_split_override() == 0 &&
              verify_eager_override() == 0 && verify_tc01_64cu_at(device) &&
              plain_six_packed(H, strides)) {
            verify_steps_kernel<6, 1, false, Out::kPlainPacked6, false, StateT>
                <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            break;
          }
          if (!norm && split == 1 && ring_len == 16 && strides.replay.state_aligned &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              heads >= 156 && heads <= 390 && tc02_39cu) {
            verify_steps_kernel<6, 1, false, Out::kPlainTile6, false, StateT>
                <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            break;
          }
          if (!norm && split == 1 && ring_len == 16 && strides.replay.state_aligned &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              (heads > 640 && heads <= 768) &&
              verify_tc01_64cu_at(device)) {
            if (verify_steps_eager_at<6>(heads, device)) {
              verify_steps_kernel<6, 1, true, Out::kPlainTile6, false, StateT>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            } else {
              verify_steps_kernel<6, 1, false, Out::kPlainTile6, false, StateT>
                  <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS);
            }
            break;
          }
        }
        PLA_VERIFY_STEPS_LAUNCH(6); break;
      case 7: PLA_VERIFY_STEPS_LAUNCH(7); break;
      case 8:
        if constexpr (sizeof(StateT) == sizeof(float)) {
          const int64_t ctas = static_cast<int64_t>(H) * N;
          if (tc02_39cu && norm && split == 8 && float_aligned_l16 &&
              verify_split_override() == 0 && verify_eager_override() == 0 &&
              steps_packed(H, 8, strides)) {
            verify_steps_kernel<8, 8, false, Out::kStageTc02S8, false, StateT, DIM, OnormArgs>
                <<<dim3(H, N, 8), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
            break;
          }
          if (tc02_39cu && norm && split == 1 && float_aligned_l16 &&
              steps_packed(H, 8, strides) && onorm.gate_stride == static_cast<long>(H) * DIM &&
              verify_steps_eager_tc02<8>(ctas, norm, device, tc02_39cu, float_aligned_l16)) {
            verify_steps_kernel<8, 1, true, Out::kNormTc02S8Eager, false, StateT, DIM, OnormArgs>
                <<<dim3(H, N), 128, 0, stream>>>(PLA_VERIFY_STEPS_ARGS, onorm);
            break;
          }
        }
        PLA_VERIFY_STEPS_LAUNCH(8); break;
      default: launched = false; break;  // wider windows use the generic path
    }
#undef PLA_VERIFY_STEPS_LAUNCH
#undef PLA_VERIFY_STEPS_MODES
#undef PLA_VERIFY_STEPS_ARGS
    if (launched) {
      if (norm && split > 1) launch_onorm(out, onorm, rows, H, stream);
      return;
    }
  }
  if constexpr ((std::is_same_v<StateT, float> || std::is_same_v<StateT, BF16>) &&
                THREADS == 2 * DIM && KGRPS == 4) {
    const int64_t heads = static_cast<int64_t>(H) * N;
    if (VSPLIT_FORCE == 0 && norm && t_loop == 16 && ring_len == 16 &&
        strides.replay.dense_rings && strides.replay.state_aligned &&
        verify_fast_gate() >= 0 && heads >= verify_fast_gate() &&
        hggcGetDevice(&device) == hggcSuccess && verify_tc02_39cu_at(device)) {
      if (heads < 60 || (heads > 78 && heads <= 192)) {
        launch_verify_generic<StateT, 2, true>(PLA_VERIFY_ARGS);
      } else {
        launch_verify_generic<StateT, 1, true>(PLA_VERIFY_ARGS);
      }
      launch_onorm(out, onorm, rows, H, stream);
      return;
    }
  }
  int vsplit = VSPLIT_FORCE;
  if (vsplit == 0) {
    vsplit = (CAN_SPLIT2 && static_cast<long>(H) * N < KDA_V_VSPLIT_GATE) ? 2 : 1;
  }
  const bool split2 = CAN_SPLIT2 && vsplit == 2;
  if (split2) {
    if constexpr (CAN_SPLIT2) {
      if constexpr ((std::is_same_v<StateT, float> || std::is_same_v<StateT, BF16>) &&
                    THREADS == 2 * DIM && KGRPS == 4) {
        // Prepare the sixteen-step convolution window once per split on the
        // measured small grids. The 64-CU board crosses over above 128 heads.
        const int64_t heads = static_cast<int64_t>(H) * N;
        if (norm && strides.replay.dense_rings && t_loop == 16 && ring_len == 16 &&
            heads >= 16 && heads <= 192 && verify_fast_gate() >= 0 && heads >= verify_fast_gate() &&
            hggcGetDevice(&device) == hggcSuccess &&
            ((heads > 128 && verify_tc01_64cu_at(device)) ||
             (verify_cc8_minor_at(device) == 9 && verify_compute_units_at(device) == 39))) {
          launch_verify_generic<StateT, 2, true>(PLA_VERIFY_ARGS);
          launch_onorm(out, onorm, rows, H, stream);
          return;
        }
      }
      launch_verify_generic<StateT, 2>(PLA_VERIFY_ARGS);
    }
  } else {
    if constexpr ((std::is_same_v<StateT, float> || std::is_same_v<StateT, BF16>) &&
                  THREADS == 2 * DIM && KGRPS == 4) {
      const int64_t heads = static_cast<int64_t>(H) * N;
      if (norm && t_loop == 16 && ring_len == 16 && strides.replay.dense_rings &&
          strides.replay.state_aligned && heads >= 256 && heads <= 2560 &&
          verify_fast_gate() >= 0 && heads >= verify_fast_gate() &&
          hggcGetDevice(&device) == hggcSuccess &&
          verify_cc8_minor_at(device) == 9 && verify_compute_units_at(device) == 39) {
        launch_verify_generic<StateT, 1, true>(PLA_VERIFY_ARGS);
        launch_onorm(out, onorm, rows, H, stream);
        return;
      }
    }
    launch_verify_generic<StateT, 1>(PLA_VERIFY_ARGS);
  }
#undef PLA_VERIFY_ARGS
  if (norm) launch_onorm(out, onorm, rows, H, stream);
}

void launch_verify(
    const void* x_q, const void* x_k, const void* x_v,
    const void* g_in, const void* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const void* cs_q, const void* cs_k, const void* cs_v,
    const float* a_log, const float* dt_bias, const void* h0,
    void* out, void* ic_q, void* ic_k, void* ic_v,
    void* ring_rawv, void* ring_rawk, float* ring_g, float* ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu_seqlens,
    int H, int N, int t_loop, int ring_len,
    float scale, float lower_bound, VerifyStrides strides,
    const OnormArgs& onorm, hggcStream_t stream) {
#define PLA_TYPED_VERIFY_ARGS x_q, x_k, x_v, g_in, beta_in, w_q, w_k, w_v, \
    cs_q, cs_k, cs_v, a_log, dt_bias, h0, out, ic_q, ic_k, ic_v, \
    ring_rawv, ring_rawk, ring_g, ring_beta, slot_idx, scratch_idx, cu_seqlens, \
    H, N, t_loop, ring_len, scale, lower_bound, strides, onorm, stream
  if (strides.replay.dtype == StateDType::kBFloat16)
    launch_verify_typed<BF16>(PLA_TYPED_VERIFY_ARGS);
  else
    launch_verify_typed<float>(PLA_TYPED_VERIFY_ARGS);
#undef PLA_TYPED_VERIFY_ARGS
}

namespace {
template <int DK>
void launch_verify_native_typed(
    const void* x_q, const void* x_k, const void* x_v,
    const void* g_in, const void* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const void* cs_q, const void* cs_k, const void* cs_v,
    const float* a_log, const float* dt_bias, const float* h0,
    void* out, void* ic_q, void* ic_k, void* ic_v,
    void* rawv, void* rawk, float* gate, float* beta,
    IndexArg slots, IndexArg cu, int H, int N, int Q,
    float scale, float lower_bound, VerifyStrides strides,
    NativeVerify native, hggcStream_t stream) {
  if (N == 0) return;
  int device = -1, units = 0;
  const bool ppu15 = current_device_is_ppu15(&device);
  if (ppu15)
    hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device);
  if constexpr (DK == 64 && !kNativeNumericalProtection) {
    if (ppu15 && Q >= 1 && Q <= 32 &&
        reinterpret_cast<uintptr_t>(w_q) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w_k) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w_v) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(rawv) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(rawk) % 2 == 0) {
      const bool conv_sd = strides.cs_q.channel == 1;
      const bool conv_ds = strides.cs_q.window == 1;
      if (conv_sd || conv_ds) {
        if (Q > 10) {
          // On the M890P two waves of the default wide kernel lose to a
          // single wave of the recurrent kernel. Reduce per-wave work here.
          // Use host-side capacities only: cu and slots may change on replay.
          const int64_t blocks = static_cast<int64_t>(H) * N;
          const bool reuse_prefix = Q == 32 && units == 39 &&
              native.tokens == static_cast<int64_t>(N) * Q &&
              blocks > 3 * units && blocks <= 5 * units;
          auto launch_wide = [&](auto sd, auto min_blocks) {
            verify64_native_wide<decltype(sd)::value, decltype(min_blocks)::value>
                <<<dim3(H, N, 1), 256, 0, stream>>>(
                static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k),
                static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in),
                static_cast<const BF16*>(beta_in), w_q, w_k, w_v,
                static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k),
                static_cast<const BF16*>(cs_v), a_log, dt_bias,
                static_cast<BF16*>(out), static_cast<BF16*>(ic_q),
                static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v),
                static_cast<BF16*>(rawv), static_cast<BF16*>(rawk), gate, beta,
                slots, cu, H, Q, scale, lower_bound, strides, h0, native);
          };
          auto issue_wide = [&](auto sd) {
            if (reuse_prefix)
              launch_wide(sd, std::integral_constant<int, 3>{});
            else
              launch_wide(sd, std::integral_constant<int, 1>{});
          };
          if (conv_sd) issue_wide(std::true_type{});
          else issue_wide(std::false_type{});
          return;
        }
        const int64_t grid_ctas = static_cast<int64_t>(H) * N;
        auto launch_v64n = [&](auto steps, auto is_sd) {
          constexpr int S = decltype(steps)::value;
          constexpr bool SD = decltype(is_sd)::value;
#define PLA_V64N_CALL(PR_, CM_, SV_, SW_, TC_, GRID_) \
          verify64_native<S, 1, PR_, false, SD, CM_, 8, SV_, SW_, true, TC_><<<GRID_, 64, 0, stream>>>( \
              static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k), \
              static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in), \
              static_cast<const BF16*>(beta_in), w_q, w_k, w_v, \
              static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k), \
              static_cast<const BF16*>(cs_v), a_log, dt_bias, \
              static_cast<BF16*>(out), static_cast<BF16*>(ic_q), \
              static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v), \
              static_cast<BF16*>(rawv), static_cast<BF16*>(rawk), gate, beta, \
              slots, cu, H, Q, scale, lower_bound, strides, h0, native)
#define PLA_V64N256_CALL(CM_) \
          verify64_native_256<S, SD, CM_><<<dim3(H, N, 1), 256, 0, stream>>>( \
              static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k), \
              static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in), \
              static_cast<const BF16*>(beta_in), w_q, w_k, w_v, \
              static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k), \
              static_cast<const BF16*>(cs_v), a_log, dt_bias, \
              static_cast<BF16*>(out), static_cast<BF16*>(ic_q), \
              static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v), \
              static_cast<BF16*>(rawv), static_cast<BF16*>(rawk), gate, beta, \
              slots, cu, H, Q, scale, lower_bound, strides, h0, native)
          if constexpr (S == 1) {
            if (grid_ctas <= 128) PLA_V64N256_CALL(0);
            else if (grid_ctas >= 2048) PLA_V64N_CALL(1, 0, false, true, 0, dim3(N, H, 1));
            else PLA_V64N_CALL(1, 3, false, false, 0, dim3(H, N, 1));
          } else if constexpr (S <= 4) {
            if (grid_ctas <= 128) PLA_V64N256_CALL(3);
            else PLA_V64N_CALL(4, 0, false, false, 0, dim3(H, N, 1));
          } else if constexpr (S <= 7) {
            if (grid_ctas <= 32) PLA_V64N256_CALL(3);
            else PLA_V64N_CALL(1, 0, true, false, 1, dim3(H, N, 1));
          } else {
            // S in [8..10]: TensorCell Gen2 FP32 MMA + SPILL_V (96 vregs vs 136 vregs).
            if (grid_ctas <= 128) PLA_V64N_CALL(1, 0, true, true, 1, dim3(N, H, 1));
            else PLA_V64N_CALL(1, 0, true, false, 1, dim3(H, N, 1));
          }
#undef PLA_V64N_CALL
#undef PLA_V64N256_CALL
        };
#define PLA_V64N_CASE(S) \
        case S: \
          if (conv_sd) launch_v64n(std::integral_constant<int, S>{}, std::true_type{}); \
          else launch_v64n(std::integral_constant<int, S>{}, std::false_type{}); \
          return;
        switch (Q) {
          PLA_V64N_CASE(1) PLA_V64N_CASE(2) PLA_V64N_CASE(3) PLA_V64N_CASE(4)
          PLA_V64N_CASE(5) PLA_V64N_CASE(6) PLA_V64N_CASE(7) PLA_V64N_CASE(8)
          PLA_V64N_CASE(9) PLA_V64N_CASE(10)
        }
#undef PLA_V64N_CASE
      }
    }
  }
  // Dense [N, H, Q, width] record pitches consumed by the NATIVE record paths.
  strides.replay.rawv = {0, (int64_t)H * Q * DIM, (int64_t)Q * DIM, DIM, 1};
  strides.replay.rawk = {0, (int64_t)H * Q * DK, (int64_t)Q * DK, DK, 1};
  strides.replay.gate = {0, (int64_t)H * Q * DK, (int64_t)Q * DK, DK, 1};
  strides.replay.beta = {0, (int64_t)H * Q, (int64_t)Q, 1, 0};
  const bool parallel = kNativeNumericalProtection
      ? (DK == DIM && Q == 4 && static_cast<int64_t>(H) * N >= 768)
      : (Q <= 8 && units > 0 &&
         static_cast<int64_t>(H) * std::min(N, native.tokens) >= units);
  if (parallel &&
      use_verify_fast(H, N, Q) && ppu15 &&
      reinterpret_cast<uintptr_t>(w_q) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(w_k) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(w_v) % 16 == 0) {
    auto issue = [&](auto steps) {
      verify_steps_kernel<decltype(steps)::value, 1, false, Out::kPlain, true, float, DK>
          <<<dim3(H, N, 1), 128, 0, stream>>>(
        static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k),
        static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in),
        static_cast<const BF16*>(beta_in), w_q, w_k, w_v,
        static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k),
        static_cast<const BF16*>(cs_v), a_log, dt_bias,
        static_cast<BF16*>(out), static_cast<BF16*>(ic_q),
        static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v),
        static_cast<BF16*>(rawv), static_cast<BF16*>(rawk), gate, beta,
        slots, slots, cu, H, Q, scale, lower_bound, strides, h0, native);
    };
    // A non-template if constexpr still instantiates T=1,2, whose shared
    // reduction tables cannot hold the conditioning scratch.
#if PLA_KDA_NATIVE_FP64_REPAIR
    issue(std::integral_constant<int, 4>{});
#else
#define PLA_NATIVE_VERIFY_STEPS(S) case S: issue(std::integral_constant<int, S>{}); break
    switch (Q) {
      PLA_NATIVE_VERIFY_STEPS(1); PLA_NATIVE_VERIFY_STEPS(2);
      PLA_NATIVE_VERIFY_STEPS(3); PLA_NATIVE_VERIFY_STEPS(4);
      PLA_NATIVE_VERIFY_STEPS(5); PLA_NATIVE_VERIFY_STEPS(6);
      PLA_NATIVE_VERIFY_STEPS(7); PLA_NATIVE_VERIFY_STEPS(8);
    }
#undef PLA_NATIVE_VERIFY_STEPS
#endif
  } else {
    verify_kernel<1, Out::kPlain, true, float, DK><<<dim3(H, N, 1), THREADS, sizeof(Smem), stream>>>(
      static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k),
      static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in),
      static_cast<const BF16*>(beta_in), w_q, w_k, w_v,
      static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k),
      static_cast<const BF16*>(cs_v), a_log, dt_bias, h0,
      static_cast<BF16*>(out), static_cast<BF16*>(ic_q),
      static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v),
      static_cast<BF16*>(rawv), static_cast<BF16*>(rawk), gate, beta,
      slots, slots, cu, H, Q, Q, scale, lower_bound, strides, native);
  }
  if constexpr (kNativeNumericalProtection && DK == DIM) {
    if (ppu15) verify_precise_native<<<(static_cast<int64_t>(H) * N + 127) / 128, 128, 0, stream>>>(
      static_cast<const BF16*>(x_q), static_cast<const BF16*>(x_k),
      static_cast<const BF16*>(x_v), static_cast<const BF16*>(g_in),
      static_cast<const BF16*>(beta_in), w_q, w_k, w_v,
      static_cast<const BF16*>(cs_q), static_cast<const BF16*>(cs_k),
      static_cast<const BF16*>(cs_v), a_log, dt_bias, h0,
      static_cast<BF16*>(out), static_cast<BF16*>(ic_q),
      static_cast<BF16*>(ic_k), static_cast<BF16*>(ic_v),
      static_cast<BF16*>(rawv), static_cast<BF16*>(rawk), gate, beta,
      slots, cu, H, N, Q, scale, lower_bound, strides, native);
  }
}
}  // namespace

void launch_verify_native(
    const void* x_q, const void* x_k, const void* x_v,
    const void* g_in, const void* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const void* cs_q, const void* cs_k, const void* cs_v,
    const float* a_log, const float* dt_bias, const float* h0,
    void* out, void* ic_q, void* ic_k, void* ic_v,
    void* rawv, void* rawk, float* gate, float* beta,
    IndexArg slots, IndexArg cu, int H, int N, int Q,
    float scale, float lower_bound, VerifyStrides strides,
    NativeVerify native, hggcStream_t stream) {
#define PLA_LAUNCH_NATIVE_VERIFY_TYPED(KD)                                    \
  launch_verify_native_typed<KD>(x_q, x_k, x_v, g_in, beta_in, w_q, w_k, w_v, \
      cs_q, cs_k, cs_v, a_log, dt_bias, h0, out, ic_q, ic_k, ic_v, rawv, rawk, \
      gate, beta, slots, cu, H, N, Q, scale, lower_bound, strides, native, stream)
  if (strides.replay.key_dim == 64) {
    PLA_LAUNCH_NATIVE_VERIFY_TYPED(64);
  } else {
    PLA_LAUNCH_NATIVE_VERIFY_TYPED(128);
  }
#undef PLA_LAUNCH_NATIVE_VERIFY_TYPED
}

}  // namespace kda_mtp
}  // namespace pla
