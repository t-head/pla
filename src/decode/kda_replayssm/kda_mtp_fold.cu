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

// PPU1.5 port of kda_replayssm_exact_fold_kernel + conv_window_scatter
// (SGLang KDA commit-after-verify). Ported in structure from the H20 CUDA C++
// version (csrc/_h20_kda_fold.cu.orig); pure CUDA-core, register-resident
// state, warp-shuffle reductions. Device intrinsics used are pla's standard
// __expf / rsqrtf / __bfloat16* conversions -- there is no per-namespace
// compat shim.
//
// The fast path retains the recurrent baseline's IS_KDA evaluation order:
//   division-form L2 norm with eps inside the sqrt, per-K gate decay,
//   h *= exp(gk), then decay -> delta -> rank-1.
// Selected ill-conditioned native updates use a separate FP64 recurrence until
// FP32 stores; that path is intentionally not bitwise identical to the baseline.
#include "pla_sdk_builtins.h"
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <cstdint>
#include <type_traits>

#include "kda_mtp_abi.h"

namespace {

using BF16 = __ppu_bfloat16;
using pla::kda_mtp::bf16_pack_perm8;
using pla::kda_mtp::bf16_pack4;
using pla::kda_mtp::bf16_perm_u4_offset;
using pla::kda_mtp::bf16_perm_unpack8;
using pla::kda_mtp::bf16_unpack4;
using pla::kda_mtp::IndexArg;
using pla::kda_mtp::PackedConvPair;
using pla::kda_mtp::RingStrides;
using pla::kda_mtp::ReplayIO;
using pla::kda_mtp::state_load4;
using pla::kda_mtp::state_load4_bf16_raw;
using pla::kda_mtp::state_load8_bf16_raw;
using pla::kda_mtp::state_store4;
using pla::kda_mtp::state_store4_bf16_raw;
using pla::kda_mtp::state_store8_bf16_raw;

// Branch-free: an int64 index's low word (== static_cast<int>, little endian)
// is int32 element 2*i. A wide/narrow branch made the compiler drain every
// outstanding scalar load before the next index load, serializing the cold
// slot / accept_lens misses at CTA start.
__device__ __forceinline__ int index_at(IndexArg idx, int i) {
  return __ldg(static_cast<const int*>(idx.data) + (i * idx.stride << (idx.wide ? 1 : 0)));
}

constexpr int KDIM = 128;
#ifndef KDA_FOLD_BV
#define KDA_FOLD_BV 32
#endif
constexpr int BV = KDA_FOLD_BV;
#ifndef KDA_FOLD_THREADS
// PPU1.5 sweep (card 6, THREADS x BV over 64/128/256 x 16/32/64): THREADS=256,
// BV=32 (=> KGRPS=8, K_PER_THREAD=16, F4_PER_THREAD=4) is the consistent best
// (bs=1/8/64: 62.6/675.2/5240us vs 73.8/765.7/5890 at THREADS=128). Doubling
// threads/v-column halves the register-resident state tile per thread, lifting
// occupancy on this state-bandwidth-bound kernel. (H20's best was 128; PPU differs.)
#define KDA_FOLD_THREADS 256
#endif
constexpr int THREADS = KDA_FOLD_THREADS;
// The staged tile is 32 state rows x 128; a thread owns ROWS of those rows over
// the same 16 K columns, so ROWS rows share every k/decay shared-memory load
// (threads = STAGE_LANES / ROWS).
constexpr int STAGE_LANES = 256;
constexpr int STAGE_BV = 32;
constexpr int KGRPS_CHK = THREADS / KDA_FOLD_BV;
static_assert(THREADS % 32 == 0, "THREADS must be whole warps");
static_assert(THREADS % KDA_FOLD_BV == 0, "BV must divide THREADS");
static_assert(KGRPS_CHK >= 1 && KGRPS_CHK <= 32 && 32 % KGRPS_CHK == 0,
              "KGRPS must divide the 32 float4 of a K row and fit in a warp");
// Interleaved float4 ownership: thread k_grp takes float4 index k_grp + KGRPS*i,
// so the KGRPS threads of one v column (consecutive tids -> same warp) cover
// contiguous bytes per iteration and consecutive i walks the row forward.
template <int GROUPS>
__device__ __forceinline__ int f4_index(int k_grp, int i) {
  return k_grp + GROUPS * i;
}
constexpr float L2_EPS = 1e-6f;

__device__ __forceinline__ void store_native_state_vector(float4* dst, float4 value) {
#ifdef __HGGC_ARCH__
  typedef float F4 __attribute__((ext_vector_type(4)));
  *(__attribute__((address_space(1))) F4*)dst = *reinterpret_cast<F4*>(&value);
#else
  *dst = value;
#endif
}

__device__ __forceinline__ float warp_bfly_add(float x, int width) {
  for (int off = width >> 1; off >= 1; off >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, off, 32);
  return x;
}

// Literal unrolled 32-lane butterfly reduction with zero runtime loop bounds
// so hgcc never falls back to __ppukernelstub_shuffle_bfly_sync_pred.
__device__ __forceinline__ float fold_bfly32_sum(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 16, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 8, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 4, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 2, 32);
  x += __shfl_xor_sync(0xffffffffu, x, 1, 32);
  return x;
}

__device__ __forceinline__ float sum_abs4(float4 value) {
  // Addition propagates non-finite components into the aggregate; fmaxf can
  // silently discard a NaN while combining otherwise finite components.
  return fabsf(value.x) + fabsf(value.y) + fabsf(value.z) + fabsf(value.w);
}

__device__ __forceinline__ double warp_bfly_add_double(double x) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, off, 32);
  return x;
}

// A nearly unit beta can leave a small residual after the rank-1 subtraction.
// Keep that recurrence in double until the final/boundary FP32 stores. One warp
// owns one value row at a time, so each lane needs only four double state values.
// Boundary storage may alias the source, but the current row stays in registers
// through every accepted step; later rows have disjoint state elements.
template <bool GLOBAL_STORE, int KD_ = KDIM>
__device__ __forceinline__ void fold_accurate_rows(
    const float* source, float* destination, float* boundary,
    const BF16* rawv, const BF16* rawk, const float* gates, const float* betas,
    int n_commit, int v_base, int V, int track_step) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const bool active = lane * 4 < KD_;
  for (int local_v = warp; local_v < STAGE_BV; local_v += warps) {
    const int v = v_base + local_v;
    if (v >= V) continue;
    const long offset = (long)v * KD_ + lane * 4;
    const float4 initial = active
        ? *reinterpret_cast<const float4*>(source + offset)
        : make_float4(0.f, 0.f, 0.f, 0.f);
    double state[4] = {initial.x, initial.y, initial.z, initial.w};
    for (int t = 0; t < n_commit; ++t) {
      double key[4] = {0.0, 0.0, 0.0, 0.0};
      double squared = 0.0;
      if (active) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          key[i] = static_cast<double>(PLA_BF162FLOAT(
              rawk[(long)t * KD_ + lane * 4 + i]));
          squared += key[i] * key[i];
        }
      }
      const double norm = sqrt(warp_bfly_add_double(squared) + 1e-6);
      double projected = 0.0;
      if (active) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          key[i] /= norm;
          state[i] *= exp(static_cast<double>(gates[(long)t * KD_ + lane * 4 + i]));
          projected += state[i] * key[i];
        }
      }
      projected = warp_bfly_add_double(projected);
      const double value = static_cast<double>(PLA_BF162FLOAT(rawv[(long)t * V + v]));
      const double delta = (value - projected) * static_cast<double>(betas[t]);
      if (active) {
#pragma unroll
        for (int i = 0; i < 4; ++i) state[i] = fma(delta, key[i], state[i]);
        if (boundary && t == track_step) {
          const float4 result = make_float4(static_cast<float>(state[0]),
              static_cast<float>(state[1]), static_cast<float>(state[2]),
              static_cast<float>(state[3]));
          float4* target = reinterpret_cast<float4*>(boundary + offset);
          if constexpr (GLOBAL_STORE) store_native_state_vector(target, result);
          else *target = result;
        }
      }
    }
    if (active) {
      const float4 result = make_float4(static_cast<float>(state[0]),
          static_cast<float>(state[1]), static_cast<float>(state[2]),
          static_cast<float>(state[3]));
      float4* target = reinterpret_cast<float4*>(destination + offset);
      if constexpr (GLOBAL_STORE) store_native_state_vector(target, result);
      else *target = result;
    }
  }
}

static_assert(KDIM % 32 == 0, "K must spread evenly over a warp");

// Stage the whole accepted window once, up front (H20 "attempt C"): barriers
// drop from 3*n_commit to exactly one. Each warp takes whole steps so its ksq
// reduction is warp-local; the single __syncthreads only publishes the table.
template <bool STAGE_VALUES, int DK, int BV, bool RV_ALIGNED = false>
__device__ __forceinline__ void stage_window(
    float* __restrict__ s_kk, float* __restrict__ s_dc, int warp, int lane,
    int nwarps, int n_commit, const BF16* __restrict__ rawk_p,
    const float* __restrict__ gk_p, float* s_v, float* s_beta,
    const BF16* rawv_p, const float* beta_p, int v_base, int V,
    RingStrides ks, RingStrides gs, RingStrides vs, RingStrides bs) {
  constexpr int K_PER_LANE = DK / 32;
  for (int t = warp; t < n_commit; t += nwarps) {
    const BF16* rk = rawk_p + (long)t * ks.step;
    const float* gk = gk_p + (long)t * gs.step;
    float* kk_t = s_kk + (long)t * DK;
    float* dc_t = s_dc + (long)t * DK;
    if constexpr (STAGE_VALUES && DK == 64) {
      const float2 key = PLA_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(rk)[lane]);
      const float2 gate = reinterpret_cast<const float2*>(gk)[lane];
      const float norm = rsqrtf(warp_bfly_add(key.x * key.x + key.y * key.y, 32) + L2_EPS);
      reinterpret_cast<float2*>(kk_t)[lane] = make_float2(key.x * norm, key.y * norm);
      reinterpret_cast<float2*>(dc_t)[lane] = make_float2(__expf(gate.x), __expf(gate.y));
#pragma unroll
      for (int j = 0; j < BV; j += 32)
        s_v[t * BV + j + lane] = PLA_BF162FLOAT(rawv_p[(long)t * V + v_base + j + lane]);
      if (!lane) s_beta[t] = beta_p[t];
    } else if constexpr (STAGE_VALUES) {
      const uint2 packed = reinterpret_cast<const uint2*>(rk)[lane];
      const float4 gate = reinterpret_cast<const float4*>(gk)[lane];
      const float bv = beta_p[t];
      const BF16* rv_row = rawv_p + (long)t * V + v_base;
      float values[(BV + 31) / 32];
      uint2 vraw4{};
      __ppu_bfloat162 vraw2{};
      if constexpr (BV == 128 && RV_ALIGNED) {
        vraw4 = state_load4_bf16_raw(rv_row + 4 * lane);
      } else if constexpr (BV == 64 && RV_ALIGNED) {
        vraw2 = reinterpret_cast<const __ppu_bfloat162*>(rv_row)[lane];
      } else {
        const bool rv_aligned8 = (reinterpret_cast<uintptr_t>(rv_row) & 7u) == 0;
        const bool rv_aligned4 = (reinterpret_cast<uintptr_t>(rv_row) & 3u) == 0;
        if constexpr (BV == 128) {
          if (rv_aligned8) vraw4 = state_load4_bf16_raw(rv_row + 4 * lane);
          else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
              values[i] = PLA_BF162FLOAT(rv_row[lane + i * 32]);
          }
        } else if constexpr (BV == 64) {
          if (rv_aligned4) vraw2 = reinterpret_cast<const __ppu_bfloat162*>(rv_row)[lane];
          else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
              values[i] = PLA_BF162FLOAT(rv_row[lane + i * 32]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < (BV + 31) / 32; ++i) {
            const int v = lane + i * 32;
            values[i] = v < BV && v_base + v < V ?
                PLA_BF162FLOAT(rv_row[v]) : 0.f;
          }
        }
      }
      const float2 lo = PLA_BF1622FLOAT2(
          *reinterpret_cast<const __ppu_bfloat162*>(&packed.x));
      const float2 hi = PLA_BF1622FLOAT2(
          *reinterpret_cast<const __ppu_bfloat162*>(&packed.y));
      float sq = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
      const float kinv = 1.0f / sqrtf(warp_bfly_add(sq, 32) + L2_EPS);
      reinterpret_cast<float4*>(kk_t)[lane] =
          make_float4(lo.x * kinv, lo.y * kinv, hi.x * kinv, hi.y * kinv);
      reinterpret_cast<float4*>(dc_t)[lane] =
          make_float4(__expf(gate.x), __expf(gate.y), __expf(gate.z), __expf(gate.w));
      if constexpr (BV == 128 && RV_ALIGNED) {
        reinterpret_cast<float4*>(s_v + t * BV)[lane] = bf16_unpack4(vraw4.x, vraw4.y);
      } else if constexpr (BV == 64 && RV_ALIGNED) {
        reinterpret_cast<float2*>(s_v + t * BV)[lane] = PLA_BF1622FLOAT2(vraw2);
      } else {
        const bool rv_aligned8 = (reinterpret_cast<uintptr_t>(rv_row) & 7u) == 0;
        const bool rv_aligned4 = (reinterpret_cast<uintptr_t>(rv_row) & 3u) == 0;
        if constexpr (BV == 128) {
          if (rv_aligned8)
            reinterpret_cast<float4*>(s_v + t * BV)[lane] = bf16_unpack4(vraw4.x, vraw4.y);
          else {
#pragma unroll
            for (int i = 0; i < 4; ++i) s_v[t * BV + lane + i * 32] = values[i];
          }
        } else if constexpr (BV == 64) {
          if (rv_aligned4)
            reinterpret_cast<float2*>(s_v + t * BV)[lane] = PLA_BF1622FLOAT2(vraw2);
          else {
#pragma unroll
            for (int i = 0; i < 2; ++i) s_v[t * BV + lane + i * 32] = values[i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < (BV + 31) / 32; ++i)
            if (lane + i * 32 < BV) s_v[t * BV + lane + i * 32] = values[i];
        }
      }
      if (lane == 0) s_beta[t] = bv;
    } else {
      float kv[K_PER_LANE];
      float sq = 0.f;
#pragma unroll
      for (int m = 0; m < K_PER_LANE; ++m) {
        kv[m] = PLA_BF162FLOAT(rk[(lane + m * 32) * ks.channel]);
        sq += kv[m] * kv[m];
      }
      sq = warp_bfly_add(sq, 32);
      const float kinv = 1.0f / sqrtf(sq + L2_EPS);
#pragma unroll
      for (int m = 0; m < K_PER_LANE; ++m) {
        const int k = lane + m * 32;
        kk_t[k] = kv[m] * kinv;
        dc_t[k] = __expf(gk[k * gs.channel]);
      }
    }
  }
  if constexpr (!STAGE_VALUES) __syncthreads();
}

// h0     [layers, slots, HV, V, K] fp32, folded in place
// rawv   [layers, slots, HV, L, V] bf16
// rawk   [layers, slots, H,  L, K] bf16
// gk     [layers, slots, HV, L, K] fp32
// beta   [layers, slots, HV, L]    fp32
struct TiledRollback : pla::kda_mtp::PackedRollback {};
struct InlineRollback : pla::kda_mtp::PackedRollback {};

template <typename Copy>
__device__ __forceinline__ bool is_rollback_block(int heads, const Copy&) {
  if constexpr (std::is_same_v<Copy, TiledRollback>)
    return blockIdx.y >= static_cast<unsigned>(heads);
  return blockIdx.y == static_cast<unsigned>(heads);
}

template <typename Copy>
__device__ __forceinline__ void rollback_row(Copy conv, IndexArg slots, int row, int heads) {
  const int dst = pla::kda_mtp::checked_index(slots, row);
  const int step = pla::kda_mtp::checked_index(conv.step, row);
  const int src = conv.source.data ? pla::kda_mtp::checked_index(conv.source, row) : row;
  if (dst < 0 || dst >= conv.dst_rows || step < 0 || step >= conv.steps ||
      src < 0 || src >= conv.src_rows) return;
  const auto* from = static_cast<const uint4*>(conv.src) + src * conv.src_pitch +
                     step * conv.step_pitch;
  auto* to = static_cast<uint4*>(conv.dst) + dst * conv.dst_pitch;
  unsigned block = blockIdx.x, blocks = gridDim.x;
  if constexpr (std::is_same_v<Copy, TiledRollback>) {
    block += (blockIdx.y - static_cast<unsigned>(heads)) * gridDim.x;
    blocks *= gridDim.y - static_cast<unsigned>(heads);
  }
  for (int64_t i = block * blockDim.x + threadIdx.x; i < conv.vectors;
       i += blocks * blockDim.x) to[i] = from[i];
}

template <typename Copy>
__device__ __forceinline__ void inline_rollback_row(Copy conv, int dst, int row) {
  const int start = (static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
                     static_cast<int>(blockIdx.x)) * static_cast<int>(blockDim.x);
  const int vectors = static_cast<int>(conv.vectors);
  if (start >= vectors) return;
  const int step = pla::kda_mtp::checked_index(conv.step, row);
  const int src = conv.source.data ? pla::kda_mtp::checked_index(conv.source, row) : row;
  if (dst < 0 || dst >= conv.dst_rows || step < 0 || step >= conv.steps ||
      src < 0 || src >= conv.src_rows) return;
  const auto* from = static_cast<const uint4*>(conv.src) + src * conv.src_pitch +
                     step * conv.step_pitch;
  auto* to = static_cast<uint4*>(conv.dst) + dst * conv.dst_pitch;
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y) *
                     static_cast<int>(blockDim.x);
  for (int i = start + static_cast<int>(threadIdx.x); i < vectors; i += stride)
    to[i] = from[i];
}

// Keep the launch and kernel in sync. A wide DK64 block shares
// the key and decay vectors across all four 32-row value tiles.
template <bool Staged, int Rows, int DK, int BVOverride = 0>
struct FoldTile {
  static constexpr bool wide_dk64 = Staged && DK == 64 && Rows == 4 && BVOverride == 0;
  static constexpr int plain_rows = KGRPS_CHK > DK / 4 ? KDA_FOLD_THREADS / (DK / 4) : KDA_FOLD_BV;
  static constexpr int values = wide_dk64 ? 128 : Staged ? (BVOverride > 0 ? BVOverride : STAGE_BV) : plain_rows;
  static constexpr int threads = wide_dk64 ? 256 :
      Staged ? (BVOverride > 0 ? (values * 8) / Rows : STAGE_LANES / Rows) : KDA_FOLD_THREADS;
  static constexpr bool wide = Staged && Rows == 4 && (threads * Rows / values) == 8;
};

template <bool STAGE_VALUES, int ROWS, bool NATIVE = false, bool GLOBAL_STORE = false,
          bool INPLACE = false, typename StateT = float, bool REVERSE = false,
          int DK = KDIM, int BV_OVERRIDE = 0, bool BF16_U4 = false, typename... Rollback>
__global__ __launch_bounds__((FoldTile<STAGE_VALUES, ROWS, DK, BV_OVERRIDE>::threads))
void fold_kernel(
    StateT* __restrict__ h0, const BF16* __restrict__ rawv,
    const BF16* __restrict__ rawk, const float* __restrict__ gkc,
    const float* __restrict__ betac, IndexArg slot_idx, IndexArg accept_lens,
    IndexArg track_idx, IndexArg track_step, long stride_h_layer,
    long stride_h_slot, long stride_rawv_layer, long stride_rawv_slot,
    long stride_rawk_layer, long stride_rawk_slot, long stride_gk_layer,
    long stride_gk_slot, long stride_beta_layer, long stride_beta_slot, int H,
    int HV, int V, int L, int null_block_id, bool has_track,
    pla::kda_mtp::NativeFold native = {}, ReplayIO replay = {}, Rollback... rollback) {
  static_assert(!REVERSE || (STAGE_VALUES && !NATIVE && sizeof...(Rollback) == 1));
  constexpr bool INLINE_ROLLBACK = (std::is_same_v<Rollback, InlineRollback> || ...);
  const int request_row = REVERSE ? gridDim.z - 1 - blockIdx.z : blockIdx.z;
  if constexpr (sizeof...(Rollback) == 1 && !INLINE_ROLLBACK) {
    static_assert(STAGE_VALUES && !NATIVE);  // The host excludes tracking for joint rollback.
    if (is_rollback_block(HV, rollback...)) {
      rollback_row(rollback..., slot_idx, request_row, HV);
      return;
    }
  }
  constexpr bool PROTECT = NATIVE && GLOBAL_STORE && pla::kda_mtp::kNativeNumericalProtection;
  static_assert(STAGE_VALUES || ROWS == 1, "only the staged path blocks rows");
  using Tile = FoldTile<STAGE_VALUES, ROWS, DK, BV_OVERRIDE>;
  constexpr bool wide = Tile::wide;
  constexpr int THREADS = Tile::threads;
  // The tc02 joint launch admits only requests without checkpoint tracking.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  constexpr bool UNTRACKED = INPLACE || sizeof...(Rollback) == 1;
#else
  constexpr bool UNTRACKED = INPLACE || INLINE_ROLLBACK;
#endif
  if constexpr (UNTRACKED) has_track = false;
  constexpr int BV = Tile::values;
  constexpr int KGRPS = THREADS * ROWS / BV;
  constexpr int ROW_STEP = BV / ROWS;  // a thread's rows are ROW_STEP apart
  constexpr int F4_PER_THREAD = DK / KGRPS / 4;
  static_assert(BV % ROWS == 0 && KGRPS * F4_PER_THREAD * 4 == DK, "row blocking");
  // All index loads issue before any branch on them so their cold misses
  // overlap; the head/layer split is 32-bit (a long divide here was a
  // ~100-instruction software sequence ahead of the loads).
  const int i_n = STAGE_VALUES ? request_row : blockIdx.y;
  int* precision_flag = nullptr;
  if constexpr (PROTECT) {
    precision_flag = native.precision_flags +
        ((long)i_n * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    // The caller zeros the contiguous flag buffer on this stream before each
    // invocation, including graph replays. Only selected tiles write a flag.
  }
  int n_commit;
  if constexpr (NATIVE && GLOBAL_STORE) {
    n_commit = __ldg(static_cast<const int*>(accept_lens.data) + i_n);
    if (n_commit <= 0) return;
  }
  const auto read_index = [](IndexArg arg, int row) {
    if constexpr (NATIVE) return index_at(arg, row);
    else return pla::kda_mtp::checked_index(arg, row);
  };
  const int slot = read_index(slot_idx, i_n);
  if constexpr (!(NATIVE && GLOBAL_STORE))
    n_commit = read_index(accept_lens, i_n);
  if constexpr (INLINE_ROLLBACK) {
    static_assert(STAGE_VALUES && !NATIVE && sizeof...(Rollback) == 1);
    inline_rollback_row((rollback, ...), slot, i_n);
  }
  // Without tracking the host aliases track_* to slot_idx/accept_lens, so the
  // unconditional loads stay in bounds and need no branch.
  const int t_track_raw = UNTRACKED ? 0 : read_index(track_step, i_n);
  const int slot_track_raw = UNTRACKED ? null_block_id : read_index(track_idx, i_n);
  const int t_track = has_track ? t_track_raw - (NATIVE ? 1 : 0) : -1;
  const int slot_track = has_track ? slot_track_raw : null_block_id;
  const int i_vtile = blockIdx.x;
  const int i_hvl = STAGE_VALUES ? blockIdx.y : blockIdx.z;
  // Joint rollback has one layer. Its copy CTAs have already returned.
  constexpr bool one_layer = (INPLACE && sizeof...(Rollback) == 1) || INLINE_ROLLBACK;
  const long i_layer = one_layer ? 0 : i_hvl / HV;
  const int i_hv = one_layer ? static_cast<int>(blockIdx.y) : i_hvl % HV;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  const int i_h = (one_layer && H == HV) ? i_hv : i_hv / (HV / H);
#else
  const int i_h = (INLINE_ROLLBACK && H == HV) ? i_hv : i_hv / (HV / H);
#endif
  if (slot <= null_block_id || n_commit <= 0) return;
  if constexpr (NATIVE) {
    const int64_t* table = native.layers + i_layer * pla::kda_mtp::kReplayColumns;
    const auto descriptor = [&](int column) {
      if constexpr (GLOBAL_STORE) return __ldg(table + column);
      else return table[column];
    };
    h0 = reinterpret_cast<float*>(descriptor(pla::kda_mtp::kState));
    rawv = reinterpret_cast<const BF16*>(descriptor(pla::kda_mtp::kRawV));
    rawk = reinterpret_cast<const BF16*>(descriptor(pla::kda_mtp::kRawK));
    gkc = reinterpret_cast<const float*>(descriptor(pla::kda_mtp::kGate));
    betac = reinterpret_cast<const float*>(descriptor(pla::kda_mtp::kBeta));
    stride_h_layer = stride_rawv_layer = stride_rawk_layer = 0;
    stride_gk_layer = stride_beta_layer = 0;
    stride_h_slot = descriptor(pla::kda_mtp::kStateStride);
    stride_rawv_slot = (long)HV * L * V;
    stride_rawk_slot = (long)H * L * DK;
    stride_gk_slot = (long)HV * L * DK;
    stride_beta_slot = (long)HV * L;
  }
  const int record_row = NATIVE ? i_n : replay.rings.data ? read_index(replay.rings, i_n) : slot;
  if constexpr (!NATIVE) {
    if (slot < 0 || slot >= replay.state_slots || record_row < 0 ||
        record_row >= replay.ring_rows || n_commit > L) return;
    if (slot_track < 0 || slot_track >= replay.state_slots) has_track = false;
  }
  // Staged dispatch validates dense inner strides; layer/row pitches remain independent.
  const RingStrides ks = NATIVE || STAGE_VALUES ? RingStrides{0, 0, (long)L * DK, DK, 1} : replay.rawk;
  const RingStrides gs = NATIVE || STAGE_VALUES ? RingStrides{0, 0, (long)L * DK, DK, 1} : replay.gate;
  const RingStrides vs = NATIVE || STAGE_VALUES ? RingStrides{0, 0, (long)L * V, V, 1} : replay.rawv;
  const RingStrides bs = NATIVE || STAGE_VALUES ? RingStrides{0, 0, L, 1, 0} : replay.beta;

  const int tid = threadIdx.x;
  const int v_local = tid / KGRPS;
  const int k_grp = tid % KGRPS;
  const int v = i_vtile * BV + v_local;
  const bool v_ok = (NATIVE && GLOBAL_STORE) || v < V;

  StateT* h_base = h0 + i_layer * stride_h_layer + slot * stride_h_slot +
                      (long)i_hv * V * DK;
  // element (v, k) lives at v*K + k -- the Triton tile is [K, V] transposed
  StateT* p_h_row = h_base + (long)v * DK;

  const BF16* rawk_p =
      rawk + i_layer * stride_rawk_layer + record_row * stride_rawk_slot +
      (long)i_h * ks.head;
  const BF16* rawv_p =
      rawv + i_layer * stride_rawv_layer + record_row * stride_rawv_slot +
      (long)i_hv * vs.head;
  const float* gk_p = gkc + i_layer * stride_gk_layer + record_row * stride_gk_slot +
                      (long)i_hv * gs.head;
  const float* beta_p = betac + i_layer * stride_beta_layer +
                        record_row * stride_beta_slot + (long)i_hv * bs.head;

  bool check_condition = false;
  if constexpr (PROTECT) {
    // Short windows measure residual conditioning only when their largest beta
    // exceeds this count-aware empirical threshold. This is not a universal
    // condition-number bound for unrestricted state/value inputs.
    const float condition_beta = 1.f - 0.025f * n_commit;
    for (int t = 0; t < n_commit; ++t)
      check_condition |= __ldg(beta_p + t) >= condition_beta;
    // Long sequences can accumulate error without a severely conditioned
    // individual step. Keep prequalified long windows entirely in FP64.
    if (n_commit > 16 && check_condition) {
      if (tid == 0) *precision_flag = 1;
      return;
    }
    // A provisional source-aliasing boundary would destroy the checkpoint
    // needed by a later repair. Route it before any state access or writes.
    if (has_track && slot_track == slot && t_track >= 0 && t_track < n_commit - 1) {
      if (tid == 0) *precision_flag = 1;
      return;
    }
  }

  extern __shared__ char smem_raw[];
  float* const s_kk = reinterpret_cast<float*>(smem_raw);
  float* const s_dc = s_kk + (long)L * DK;

  // Wide tiles also serve multi-layer views with unaligned slot or layer pitches.
  // Single-layer BF16 rollback (typically L=1) opts into branchless 128-bit
  // warp-permuted loads via BF16_U4; multi-step BF16 folds stay on 64-bit
  // shuffle-free loads for lower VGPR pressure and higher CU throughput.
  constexpr bool BF16_PERM8 =
      BF16_U4 && STAGE_VALUES && sizeof(StateT) == sizeof(BF16) &&
      (KGRPS % 2 == 0) && (F4_PER_THREAD % 2 == 0);
  constexpr bool BF16_U2 =
      !BF16_PERM8 && STAGE_VALUES && sizeof(StateT) == sizeof(BF16);
  const bool aligned_state = NATIVE || INLINE_ROLLBACK || replay.state_aligned;
  const int odd = k_grp & 1;
  float4 st[ROWS][F4_PER_THREAD];
  if constexpr (!STAGE_VALUES) {
    if (v_ok) {
      if (aligned_state) {
#pragma unroll
        for (int i = 0; i < F4_PER_THREAD; ++i)
          st[0][i] = state_load4(p_h_row + 4 * f4_index<KGRPS>(k_grp, i), true);
      } else {
#pragma unroll
        for (int i = 0; i < F4_PER_THREAD; ++i)
          st[0][i] = state_load4(p_h_row + 4 * f4_index<KGRPS>(k_grp, i), false);
      }
    } else {
#pragma unroll
      for (int i = 0; i < F4_PER_THREAD; ++i) st[0][i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  float* const s_v = s_dc + (long)L * DK;
  float* const s_beta = s_v + (STAGE_VALUES ? L * BV : 0);
  stage_window<STAGE_VALUES, DK, BV, (BV_OVERRIDE > 0)>(
      s_kk, s_dc, tid >> 5, tid & 31, THREADS / 32,
      n_commit, rawk_p, gk_p, s_v, s_beta, rawv_p, beta_p, i_vtile * BV, V, ks, gs, vs, bs);
  if constexpr (STAGE_VALUES) {
    if constexpr (BF16_PERM8) {
      if (aligned_state) {
        uint4 raw_st[ROWS][F4_PER_THREAD / 2];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          const StateT* row_p = p_h_row + (long)r * ROW_STEP * DK;
#pragma unroll
          for (int j = 0; j < F4_PER_THREAD / 2; ++j)
            raw_st[r][j] = state_load8_bf16_raw(row_p + bf16_perm_u4_offset<KGRPS>(k_grp, j));
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int j = 0; j < F4_PER_THREAD / 2; ++j)
            bf16_perm_unpack8(raw_st[r][j], odd, st[r][2 * j], st[r][2 * j + 1]);
      } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            st[r][i] = state_load4(p_h_row + (long)r * ROW_STEP * DK +
                                   4 * f4_index<KGRPS>(k_grp, i), false);
      }
    } else if constexpr (BF16_U2) {
      if (aligned_state) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          const StateT* row_p = p_h_row + (long)r * ROW_STEP * DK;
          uint2 raw_r[F4_PER_THREAD];
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            raw_r[i] = state_load4_bf16_raw(row_p + 4 * f4_index<KGRPS>(k_grp, i));
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            st[r][i] = bf16_unpack4(raw_r[i].x, raw_r[i].y);
        }
      } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            st[r][i] = state_load4(p_h_row + (long)r * ROW_STEP * DK +
                                   4 * f4_index<KGRPS>(k_grp, i), false);
      }
    } else {
#pragma unroll
      for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int i = 0; i < F4_PER_THREAD; ++i)
          st[r][i] = state_load4(p_h_row + r * ROW_STEP * DK +
                                4 * f4_index<KGRPS>(k_grp, i), aligned_state);
    }
    __syncthreads();
  }

  bool repair_needed = false;
  for (int t = 0; t < n_commit; ++t) {
    const float4* sh_kk4 =
        reinterpret_cast<const float4*>(s_kk + (long)t * DK);
    const float4* sh_dc4 =
        reinterpret_cast<const float4*>(s_dc + (long)t * DK);

    // One k/decay load per float4 serves all ROWS rows and both the projection
    // and the rank-1 update.
    float4 k4[F4_PER_THREAD];
    float key_scale = 0.f;
    float shk[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) shk[r] = 0.f;
#pragma unroll
    for (int i = 0; i < F4_PER_THREAD; ++i) {
      const int f4 = f4_index<KGRPS>(k_grp, i);
      k4[i] = sh_kk4[f4];
      if constexpr (PROTECT) {
        if (check_condition) key_scale += sum_abs4(k4[i]);
      }
      const float4 d4 = sh_dc4[f4];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        float4& s = st[r][i];
        s.x *= d4.x; s.y *= d4.y; s.z *= d4.z; s.w *= d4.w;
        if constexpr (STAGE_VALUES) {
          shk[r] = fmaf(s.w, k4[i].w, fmaf(s.z, k4[i].z,
                   fmaf(s.y, k4[i].y, fmaf(s.x, k4[i].x, shk[r]))));
        } else {
          shk[r] += s.x * k4[i].x + s.y * k4[i].y + s.z * k4[i].z +
                    s.w * k4[i].w;
        }
      }
    }

    // Reduce four rows together. After the first shuffle a lane keeps
    // one pair, after the second it keeps one row and after the third
    // adjacent lanes share the same residual.
    float reduced_v = 0.f;
    if constexpr (wide) {
      static_assert(KGRPS == 8 && ROWS == 4);
      const bool hi = (k_grp & 4) != 0;
      float a = (hi ? shk[2] : shk[0]) + __shfl_xor_sync(0xffffffffu, hi ? shk[0] : shk[2], 4, 8);
      float b = (hi ? shk[3] : shk[1]) + __shfl_xor_sync(0xffffffffu, hi ? shk[1] : shk[3], 4, 8);
      const bool odd = (k_grp & 2) != 0;
      float c = (odd ? b : a) + __shfl_xor_sync(0xffffffffu, odd ? a : b, 2, 8);
      c += __shfl_xor_sync(0xffffffffu, c, 1, 8);
      reduced_v = (s_v[t * BV + v_local + (k_grp / 2) * ROW_STEP] - c) * s_beta[t];
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float vn;
      if constexpr (wide) {
        vn = __shfl_sync(0xffffffffu, reduced_v, r * 2, 8);
      } else {
        const float sum = warp_bfly_add(shk[r], KGRPS);
        const float vv = STAGE_VALUES ? s_v[t * BV + v_local + r * ROW_STEP] :
            (v_ok ? PLA_BF162FLOAT(rawv_p[(long)t * vs.step + v * vs.channel]) : 0.f);
        vn = (vv - sum) * (STAGE_VALUES ? s_beta[t] : beta_p[t * bs.step]);
      }
      float state_scale = 0.f, residual_scale = 0.f;
#pragma unroll
      for (int i = 0; i < F4_PER_THREAD; ++i) {
        float4& s = st[r][i];
        if constexpr (PROTECT) {
          if (check_condition)
            state_scale += sum_abs4(s);
        }
        s.x = fmaf(vn, k4[i].x, s.x);
        s.y = fmaf(vn, k4[i].y, s.y);
        s.z = fmaf(vn, k4[i].z, s.z);
        s.w = fmaf(vn, k4[i].w, s.w);
        if constexpr (PROTECT) {
          if (check_condition) {
            residual_scale += sum_abs4(s);
          }
        }
      }
      if constexpr (PROTECT) {
        if (check_condition) {
          // Each value row has its own condition measure. Combining maxima
          // across rows can hide a small residual behind a larger row.
          const float terms = warp_bfly_add(state_scale + fabsf(vn) * key_scale, KGRPS);
          const float residual = warp_bfly_add(residual_scale, KGRPS);
          repair_needed |= !isfinite(terms) || !isfinite(residual) ||
              residual < 0.25f * terms;
        }
      }
    }

    const bool defer_boundary = PROTECT && check_condition && slot_track == slot;
    if (has_track && t == t_track && slot_track > null_block_id && v_ok && !defer_boundary) {
      StateT* p_tr = h0 + i_layer * stride_h_layer + (long)slot_track * stride_h_slot +
          (long)i_hv * V * DK + (long)v * DK;
      if constexpr (BF16_PERM8) {
        if (aligned_state) {
#pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            StateT* dst_row = p_tr + (long)r * ROW_STEP * DK;
#pragma unroll
            for (int j = 0; j < F4_PER_THREAD / 2; ++j)
              state_store8_bf16_raw(
                  dst_row + bf16_perm_u4_offset<KGRPS>(k_grp, j),
                  bf16_pack_perm8(st[r][2 * j], st[r][2 * j + 1], odd));
          }
        } else {
#pragma unroll
          for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < F4_PER_THREAD; ++i)
              state_store4(p_tr + (long)r * ROW_STEP * DK + 4 * f4_index<KGRPS>(k_grp, i),
                           st[r][i], false);
        }
      } else if constexpr (BF16_U2) {
        if (aligned_state) {
#pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            StateT* dst_row = p_tr + (long)r * ROW_STEP * DK;
#pragma unroll
            for (int i = 0; i < F4_PER_THREAD; ++i)
              state_store4_bf16_raw(dst_row + 4 * f4_index<KGRPS>(k_grp, i),
                                    bf16_pack4(st[r][i]));
          }
        } else {
#pragma unroll
          for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < F4_PER_THREAD; ++i)
              state_store4(p_tr + (long)r * ROW_STEP * DK + 4 * f4_index<KGRPS>(k_grp, i),
                           st[r][i], false);
        }
      } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i) {
            const int offset = r * ROW_STEP * DK / 4 + f4_index<KGRPS>(k_grp, i);
            if constexpr (NATIVE && GLOBAL_STORE)
              store_native_state_vector(reinterpret_cast<float4*>(p_tr) + offset, st[r][i]);
            else
              state_store4(p_tr + 4 * offset, st[r][i], aligned_state);
          }
      }
    }
  }

  if constexpr (PROTECT) {
    if (check_condition) {
      __shared__ int repair_votes[THREADS / 32];
      const int warp_repair = __any_sync(0xffffffffu, repair_needed);
      if ((tid & 31) == 0) repair_votes[tid >> 5] = warp_repair;
      __syncthreads();
      bool repair = false;
#pragma unroll
      for (int warp = 0; warp < THREADS / 32; ++warp) repair |= repair_votes[warp] != 0;
      if (repair) {
        if (tid == 0) *precision_flag = 1;
        return;  // Leave the original checkpoint intact for sparse FP64 repair.
      }
      // The source-aliasing final boundary was deferred until this decision.
      if (has_track && slot_track == slot && t_track == n_commit - 1) {
        float4* boundary = reinterpret_cast<float4*>(p_h_row);
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            store_native_state_vector(boundary + r * ROW_STEP * DK / 4 +
                                      f4_index<KGRPS>(k_grp, i), st[r][i]);
      }
    }
  }

  if (v_ok) {
    StateT* destination = p_h_row;
    if constexpr (NATIVE && !INPLACE)
      destination = h0 + (long)index_at(native.final_indices, i_n) * stride_h_slot +
                    (long)i_hv * V * DK + (long)v * DK;
    if constexpr (BF16_PERM8) {
      if (aligned_state) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          StateT* dst_row = destination + (long)r * ROW_STEP * DK;
#pragma unroll
          for (int j = 0; j < F4_PER_THREAD / 2; ++j)
            state_store8_bf16_raw(
                dst_row + bf16_perm_u4_offset<KGRPS>(k_grp, j),
                bf16_pack_perm8(st[r][2 * j], st[r][2 * j + 1], odd));
        }
      } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            state_store4(destination + (long)r * ROW_STEP * DK + 4 * f4_index<KGRPS>(k_grp, i),
                         st[r][i], false);
      }
    } else if constexpr (BF16_U2) {
      if (aligned_state) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          StateT* dst_row = destination + (long)r * ROW_STEP * DK;
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            state_store4_bf16_raw(dst_row + 4 * f4_index<KGRPS>(k_grp, i),
                                  bf16_pack4(st[r][i]));
        }
      } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int i = 0; i < F4_PER_THREAD; ++i)
            state_store4(destination + (long)r * ROW_STEP * DK + 4 * f4_index<KGRPS>(k_grp, i),
                         st[r][i], false);
      }
    } else {
#pragma unroll
      for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int i = 0; i < F4_PER_THREAD; ++i) {
          const int offset = r * ROW_STEP * DK / 4 + f4_index<KGRPS>(k_grp, i);
          if constexpr (NATIVE && GLOBAL_STORE)
            store_native_state_vector(reinterpret_cast<float4*>(destination) + offset, st[r][i]);
          else
            state_store4(destination + 4 * offset, st[r][i], aligned_state);
        }
    }
  }
}

// Scan 128 original fold tiles per CTA, then cooperate only on flagged tiles.
// Unselected tiles never load checkpoint state. Fast fold leaves every selected
// source tile untouched, including source-aliasing boundary cases.
template <bool INPLACE, int KD_ = KDIM>
__global__ __launch_bounds__(128) void fold_precise_native(
    const int64_t* layers, IndexArg source, IndexArg lengths,
    IndexArg final_indices, IndexArg boundary_indices, IndexArg boundary_lengths,
    int nlayers, int batch, int heads, int Q, int null_block_id,
    int value_dim, const int* precision_flags) {
  const int tiles_per_row = value_dim / STAGE_BV;
  const long total = (long)batch * heads * nlayers * tiles_per_row;
  const long first = (long)blockIdx.x * blockDim.x;
  const long candidate = first + threadIdx.x;
  const bool selected = candidate < total && __ldg(precision_flags + candidate) != 0;
  __shared__ unsigned selected_warps[4];
  const unsigned mask = __ballot_sync(0xffffffffu, selected);
  if ((threadIdx.x & 31) == 0) selected_warps[threadIdx.x >> 5] = mask;
  __syncthreads();
  for (int warp = 0; warp < 4; ++warp) {
    unsigned pending = selected_warps[warp];
    while (pending) {
      const int bit = __ffs(pending) - 1;
      pending &= pending - 1;
      const long tile = first + warp * 32 + bit;
      const int vtile = tile % tiles_per_row;
      const long head_row = tile / tiles_per_row;
      const int head_layer = head_row % (heads * nlayers);
      const int row = head_row / (heads * nlayers);
      const int layer = head_layer / heads, head = head_layer % heads;
      const int count = index_at(lengths, row);
      const int slot = index_at(source, row);
      if (count <= 0 || slot <= null_block_id) continue;
      const int64_t* table = layers + (long)layer * pla::kda_mtp::kReplayColumns;
      auto descriptor = [&](int column) { return __ldg(table + column); };
      float* state = reinterpret_cast<float*>(descriptor(pla::kda_mtp::kState));
      const long stride = descriptor(pla::kda_mtp::kStateStride);
      const BF16* rawv = reinterpret_cast<const BF16*>(descriptor(pla::kda_mtp::kRawV));
      const BF16* rawk = reinterpret_cast<const BF16*>(descriptor(pla::kda_mtp::kRawK));
      const float* gate = reinterpret_cast<const float*>(descriptor(pla::kda_mtp::kGate));
      const float* beta = reinterpret_cast<const float*>(descriptor(pla::kda_mtp::kBeta));
      const long record = ((long)row * heads + head) * Q;
      const long state_head = (long)head * value_dim * KD_;
      const int final_slot = INPLACE ? slot : index_at(final_indices, row);
      float* destination = state + (long)final_slot * stride + state_head;
      float* boundary = nullptr;
      int track_step = -1;
      if constexpr (!INPLACE) {
        const int boundary_slot = index_at(boundary_indices, row);
        track_step = index_at(boundary_lengths, row) - 1;
        if (track_step >= 0 && boundary_slot > null_block_id)
          boundary = state + (long)boundary_slot * stride + state_head;
      }
      fold_accurate_rows<true, KD_>(state + (long)slot * stride + state_head,
          destination, boundary, rawv + record * value_dim, rawk + record * KD_,
          gate + record * KD_, beta + record, count, vtile * STAGE_BV, value_dim, track_step);
    }
  }
}

// dst [layers, cache, dim, KM1] contiguous;
// src [layers, spec, steps, dim, KM1] overlapping strided view.
// Walk d (not the flat element) so KM1 is a template param, the w loop unrolls,
// no integer division is emitted, and each thread owns D_PER_THREAD rows.
template <typename T, int KM1, int D_PER_THREAD, bool PACKED>
__global__ void conv_scatter_kernel(
    const T* __restrict__ src, T* __restrict__ dst,
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int dim, long s_layer, long s_req, long s_step, long s_dim, long s_win,
    long d_layer, long d_req, long d_dim, long d_win,
    int src_req_size, int src_step_size,
    int dst_req_size) {
  const int i_req = blockIdx.x;
  const long i_layer = blockIdx.y;
  const int step = pla::kda_mtp::checked_index(step_idx, i_req);
  const int d_i = pla::kda_mtp::checked_index(dst_idx, i_req);  // issued with step, not after
  const int s_i = src_idx.data ? pla::kda_mtp::checked_index(src_idx, i_req) : i_req;
  if (step < 0) return;
  if (!(d_i >= 0 && d_i < dst_req_size && s_i >= 0 && s_i < src_req_size &&
        step < src_step_size))
    return;

  const long src_base = i_layer * s_layer + (long)s_i * s_req +
                        (long)step * s_step;
  const long dst_base = i_layer * d_layer + (long)d_i * d_req;
  if constexpr (PACKED) {
    constexpr int ELEMENTS = sizeof(uint4) / sizeof(T);
    const int per_tile = (int)blockDim.x * 4;
    const long first = (long)blockIdx.z * per_tile;
    const long total_vecs = (long)dim * KM1 / ELEMENTS;
    const uint4* sp = reinterpret_cast<const uint4*>(src + src_base);
    uint4* dp = reinterpret_cast<uint4*>(dst + dst_base);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const long idx = first + threadIdx.x + r * (long)blockDim.x;
      if (idx < total_vecs) dp[idx] = sp[idx];
    }
    return;
  }
  const int d0 = blockIdx.z * (blockDim.x * D_PER_THREAD) + threadIdx.x;

#pragma unroll
  for (int r = 0; r < D_PER_THREAD; ++r) {
    const int d = d0 + r * (int)blockDim.x;
    if (d >= dim) break;
    const T* sp = src + src_base + (long)d * s_dim;
    T* dp = dst + dst_base + (long)d * d_dim;
#pragma unroll
    for (int w = 0; w < KM1; ++w) dp[(long)w * d_win] = sp[(long)w * s_win];
  }
}


__global__ __launch_bounds__(256)
void conv_scatter3_packed_kernel(
    PackedConvPair p0, PackedConvPair p1, PackedConvPair p2,
    int tiles0, int tiles01,
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int src_req_size, int src_step_size, int dst_req_size) {
  const int i_req = blockIdx.x;
  const long i_layer = blockIdx.y;
  const int step = pla::kda_mtp::checked_index(step_idx, i_req);
  const int d_i = pla::kda_mtp::checked_index(dst_idx, i_req);
  const int s_i = src_idx.data ? pla::kda_mtp::checked_index(src_idx, i_req) : i_req;
  if (step < 0 || d_i < 0 || d_i >= dst_req_size ||
      s_i < 0 || s_i >= src_req_size || step >= src_step_size)
    return;
  constexpr int64_t kVecsPerTile = 256 * 4;
  const int tz = static_cast<int>(blockIdx.z);
  const uint4* sp;
  uint4* dp;
  int64_t vecs;
  int local_tile;
  if (tz < tiles0) {
    local_tile = tz;
    vecs = p0.vectors;
    sp = static_cast<const uint4*>(p0.src) + i_layer * p0.src_layer +
         static_cast<int64_t>(s_i) * p0.src_req + static_cast<int64_t>(step) * p0.src_step;
    dp = static_cast<uint4*>(p0.dst) + i_layer * p0.dst_layer +
         static_cast<int64_t>(d_i) * p0.dst_req;
  } else if (tz < tiles01) {
    local_tile = tz - tiles0;
    vecs = p1.vectors;
    sp = static_cast<const uint4*>(p1.src) + i_layer * p1.src_layer +
         static_cast<int64_t>(s_i) * p1.src_req + static_cast<int64_t>(step) * p1.src_step;
    dp = static_cast<uint4*>(p1.dst) + i_layer * p1.dst_layer +
         static_cast<int64_t>(d_i) * p1.dst_req;
  } else {
    local_tile = tz - tiles01;
    vecs = p2.vectors;
    sp = static_cast<const uint4*>(p2.src) + i_layer * p2.src_layer +
         static_cast<int64_t>(s_i) * p2.src_req + static_cast<int64_t>(step) * p2.src_step;
    dp = static_cast<uint4*>(p2.dst) + i_layer * p2.dst_layer +
         static_cast<int64_t>(d_i) * p2.dst_req;
  }
  const int64_t first = static_cast<int64_t>(local_tile) * kVecsPerTile;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int64_t idx = first + threadIdx.x + r * 256;
    if (idx < vecs) dp[idx] = sp[idx];
  }
}

template <typename StateT, bool HAS_TRACK_ARG, bool HAS_RINGS, bool WIDE_IDX>
__global__ __launch_bounds__(256)
void fold_dk64_fast_kernel(
    StateT* __restrict__ h0, const BF16* __restrict__ rawv,
    const BF16* __restrict__ rawk, const float* __restrict__ gkc,
    const float* __restrict__ betac, IndexArg slot_idx, IndexArg accept_lens,
    IndexArg track_idx, IndexArg track_step, int64_t stride_h_layer,
    int64_t stride_h_slot, int64_t stride_rawv_layer, int64_t stride_rawv_slot,
    int64_t stride_rawk_layer, int64_t stride_rawk_slot, int64_t stride_gk_layer,
    int64_t stride_gk_slot, int64_t stride_beta_layer, int64_t stride_beta_slot,
    int H, int HV, int L, int null_block_id, ReplayIO replay) {
  constexpr int DK = 64, V = 128, KGRPS = 8, ROWS = 4, ROW_STEP = 32, F4 = 2;
  const int i_hv = blockIdx.x;
  const int i_n = blockIdx.y;
  const int64_t i_layer = blockIdx.z;

  const auto rd = [](IndexArg a, int idx) -> int {
    if constexpr (WIDE_IDX) return pla::kda_mtp::checked_index(a, idx);
    else return __ldg(static_cast<const int*>(a.data) + idx * a.stride);
  };

  const int slot = rd(slot_idx, i_n);
  const int n_commit = rd(accept_lens, i_n);
  if (slot <= null_block_id || n_commit <= 0 || slot >= replay.state_slots || n_commit > L) return;

  const int record_row = (HAS_RINGS && replay.rings.data) ? pla::kda_mtp::checked_index(replay.rings, i_n) : slot;
  if constexpr (HAS_RINGS) {
    if (record_row < 0 || record_row >= replay.ring_rows) return;
  }

  const int i_h = (H == HV) ? i_hv : i_hv / (HV / H);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int v_local = tid / KGRPS, k_grp = tid % KGRPS;

  __shared__ float s_kk[8 * DK];
  __shared__ float s_dc[8 * DK];
  __shared__ float s_v[8 * V];
  __shared__ float s_beta[8];
  __shared__ int s_track_step;
  __shared__ StateT* s_track_base;

  if constexpr (HAS_TRACK_ARG) {
    if (tid == 0) {
      const int st_slot = pla::kda_mtp::checked_index(track_idx, i_n);
      const int st_step = pla::kda_mtp::checked_index(track_step, i_n);
      if (st_slot > null_block_id && st_slot < replay.state_slots && st_step >= 0 && st_step < n_commit) {
        s_track_step = st_step;
        s_track_base = h0 + i_layer * stride_h_layer + (int64_t)st_slot * stride_h_slot + (int64_t)i_hv * V * DK;
      } else {
        s_track_step = -1;
        s_track_base = nullptr;
      }
    }
  }

  const BF16* rawk_p = rawk + i_layer * stride_rawk_layer +
      (int64_t)record_row * stride_rawk_slot + (int64_t)i_h * L * DK;
  const BF16* rawv_p = rawv + i_layer * stride_rawv_layer +
      (int64_t)record_row * stride_rawv_slot + (int64_t)i_hv * L * V;
  const float* gk_p = gkc + i_layer * stride_gk_layer +
      (int64_t)record_row * stride_gk_slot + (int64_t)i_hv * L * DK;
  const float* beta_p = betac + i_layer * stride_beta_layer +
      (int64_t)record_row * stride_beta_slot + (int64_t)i_hv * L;

  for (int t = warp; t < n_commit; t += 8) {
    const float2 key = PLA_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(rawk_p + (int64_t)t * DK)[lane]);
    const float2 gate = reinterpret_cast<const float2*>(gk_p + (int64_t)t * DK)[lane];
    const float norm = rsqrtf(warp_bfly_add(key.x * key.x + key.y * key.y, 32) + L2_EPS);
    reinterpret_cast<float2*>(s_kk + t * DK)[lane] = make_float2(key.x * norm, key.y * norm);
    reinterpret_cast<float2*>(s_dc + t * DK)[lane] = make_float2(__expf(gate.x), __expf(gate.y));
    const uint2 vraw = reinterpret_cast<const uint2*>(rawv_p + (int64_t)t * V)[lane];
    const float2 v0 = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&vraw.x));
    const float2 v1 = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&vraw.y));
    reinterpret_cast<float4*>(s_v + t * V)[lane] = make_float4(v0.x, v0.y, v1.x, v1.y);
    if (!lane) s_beta[t] = beta_p[t];
  }

  StateT* p_h_row = h0 + i_layer * stride_h_layer + (int64_t)slot * stride_h_slot +
                    (int64_t)i_hv * V * DK + (int64_t)v_local * DK;
  const int odd64 = k_grp & 1;
  const int u4_off64 = bf16_perm_u4_offset<KGRPS>(k_grp, 0);
  float4 st[ROWS][F4];
  if constexpr (sizeof(StateT) == sizeof(BF16)) {
    uint4 raw_st[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      raw_st[r] = state_load8_bf16_raw(p_h_row + r * ROW_STEP * DK + u4_off64);
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      bf16_perm_unpack8(raw_st[r], odd64, st[r][0], st[r][1]);
  } else {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int i = 0; i < F4; ++i)
        st[r][i] = reinterpret_cast<const float4*>(p_h_row + r * ROW_STEP * DK)[k_grp + KGRPS * i];
  }
  __syncthreads();

  const int ts_local = HAS_TRACK_ARG ? s_track_step : -1;
  auto do_step = [&](int t) __attribute__((always_inline)) {
    const float4* sh_kk4 = reinterpret_cast<const float4*>(s_kk + t * DK);
    const float4* sh_dc4 = reinterpret_cast<const float4*>(s_dc + t * DK);
    float4 k4[F4];
    float shk[ROWS] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < F4; ++i) {
      const int f4 = k_grp + KGRPS * i;
      k4[i] = sh_kk4[f4];
      const float4 d4 = sh_dc4[f4];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        float4& s = st[r][i];
        s.x *= d4.x; s.y *= d4.y; s.z *= d4.z; s.w *= d4.w;
        shk[r] = fmaf(s.w, k4[i].w, fmaf(s.z, k4[i].z,
                 fmaf(s.y, k4[i].y, fmaf(s.x, k4[i].x, shk[r]))));
      }
    }
    const bool hi = (k_grp & 4) != 0;
    float a = (hi ? shk[2] : shk[0]) + __shfl_xor_sync(0xffffffffu, hi ? shk[0] : shk[2], 4, 8);
    float b = (hi ? shk[3] : shk[1]) + __shfl_xor_sync(0xffffffffu, hi ? shk[1] : shk[3], 4, 8);
    const bool odd = (k_grp & 2) != 0;
    float c = (odd ? b : a) + __shfl_xor_sync(0xffffffffu, odd ? a : b, 2, 8);
    c += __shfl_xor_sync(0xffffffffu, c, 1, 8);
    const float reduced_v = (s_v[t * V + v_local + (k_grp / 2) * ROW_STEP] - c) * s_beta[t];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float vn = __shfl_sync(0xffffffffu, reduced_v, r * 2, 8);
#pragma unroll
      for (int i = 0; i < F4; ++i) {
        float4& s = st[r][i];
        s.x = fmaf(vn, k4[i].x, s.x); s.y = fmaf(vn, k4[i].y, s.y);
        s.z = fmaf(vn, k4[i].z, s.z); s.w = fmaf(vn, k4[i].w, s.w);
      }
    }
    if constexpr (HAS_TRACK_ARG) {
      if (t == ts_local) {
        StateT* p_tr = s_track_base + (int64_t)v_local * DK;
        if constexpr (sizeof(StateT) == sizeof(BF16)) {
#pragma unroll
          for (int r = 0; r < ROWS; ++r)
            state_store8_bf16_raw(p_tr + r * ROW_STEP * DK + u4_off64,
                                  bf16_pack_perm8(st[r][0], st[r][1], odd64));
        } else {
#pragma unroll
          for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < F4; ++i)
              reinterpret_cast<float4*>(p_tr + r * ROW_STEP * DK)[k_grp + KGRPS * i] = st[r][i];
        }
      }
    }
  };
  if (n_commit == 6) {
#pragma unroll
    for (int t = 0; t < 6; ++t) do_step(t);
  } else if (n_commit == 7) {
#pragma unroll
    for (int t = 0; t < 7; ++t) do_step(t);
  } else if (n_commit == 5) {
#pragma unroll
    for (int t = 0; t < 5; ++t) do_step(t);
  } else if (n_commit == 4) {
#pragma unroll
    for (int t = 0; t < 4; ++t) do_step(t);
  } else {
    for (int t = 0; t < n_commit; ++t) do_step(t);
  }

  if constexpr (sizeof(StateT) == sizeof(BF16)) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      state_store8_bf16_raw(p_h_row + r * ROW_STEP * DK + u4_off64,
                            bf16_pack_perm8(st[r][0], st[r][1], odd64));
  } else {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int i = 0; i < F4; ++i)
        reinterpret_cast<float4*>(p_h_row + r * ROW_STEP * DK)[k_grp + KGRPS * i] = st[r][i];
  }
}

}  // namespace

namespace pla {
namespace kda_mtp {

enum class FoldDevice { kOther, kTc01_64cu, kTc02 };

static FoldDevice fold_device() {
  thread_local int cached_device = -1;
  thread_local FoldDevice kind = FoldDevice::kOther;
  int device = -1;
  if (hggcGetDevice(&device) != hggcSuccess) return FoldDevice::kOther;
  if (device != cached_device) {
    int major = 0, minor = 0;
    if (hggcDeviceGetAttribute(&major, hggcDevAttrComputeCapabilityMajor, device) != hggcSuccess ||
        hggcDeviceGetAttribute(&minor, hggcDevAttrComputeCapabilityMinor, device) != hggcSuccess)
      return FoldDevice::kOther;
    FoldDevice next = FoldDevice::kOther;
    if (major == 8 && minor == 9) {
      next = FoldDevice::kTc02;
    } else if (major == 8 && minor == 0) {
      int cus = 0;
      if (hggcDeviceGetAttribute(&cus, hggcDevAttrMultiProcessorCount, device) != hggcSuccess)
        return FoldDevice::kOther;
      if (cus == 64) next = FoldDevice::kTc01_64cu;
    }
    kind = next;
    cached_device = device;
  }
  return kind;
}

template <typename StateT>
bool launch_fold_typed(
    void* h0, const void* rawv, const void* rawk,
    const float* gk, const float* beta,
    IndexArg slot_idx, IndexArg accept_lens,
    IndexArg track_idx, IndexArg track_step,
    int64_t h0_s0, int64_t h0_s1,
    int64_t rawv_s0, int64_t rawv_s1,
    int64_t rawk_s0, int64_t rawk_s1,
    int64_t gk_s0, int64_t gk_s1,
    int64_t beta_s0, int64_t beta_s1,
    int layers, int B, int num_k_heads, int HV, int V, int L,
    int null_block_id, bool has_track, ReplayIO replay, hggcStream_t stream,
    const PackedRollback* rollback) {
  const int64_t stage_gate = fold_stage_gate();
  const bool stage_allowed = replay.dense_rings && stage_gate >= 0 &&
      static_cast<int64_t>(B) * HV * layers >= stage_gate;
  // Rectangular state uses the same accepted-prefix fold. Stage two K
  // elements per lane only for dense rings with aligned vector accesses.
  if (replay.key_dim == 64) {
    const bool stage = stage_allowed && rawk_s0 % 2 == 0 && rawk_s1 % 2 == 0 &&
        gk_s0 % 2 == 0 && gk_s1 % 2 == 0 &&
        reinterpret_cast<uintptr_t>(rawk) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(gk) % 8 == 0;
    if (rollback && (!stage || layers != 1 || has_track || !replay.state_aligned ||
                     fold_device() != FoldDevice::kTc02))
      return false;
    auto launch = [&](auto row_count, auto... copy) {
      constexpr int rows = decltype(row_count)::value;
      constexpr bool staged = rows > 1;
      using Tile = FoldTile<staged, rows, 64>;
      constexpr int tile = Tile::values;
      constexpr int threads = Tile::threads;
      dim3 grid((V + tile - 1) / tile, staged ? HV * layers : B, staged ? B : HV * layers);
      const int smem = sizeof(float) * L * (2 * 64 + (staged ? tile + 1 : 0));
      fold_kernel<staged, rows, false, false, false, StateT, false, 64, 0, false, decltype(copy)...>
          <<<grid, threads, smem, stream>>>(
              static_cast<StateT*>(h0), static_cast<const BF16*>(rawv),
              static_cast<const BF16*>(rawk), gk, beta, slot_idx, accept_lens,
              track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0, rawk_s1,
              gk_s0, gk_s1, beta_s0, beta_s1, num_k_heads, HV, V, L, null_block_id,
              has_track, {}, replay, copy...);
    };
    if (rollback) {
      // With one CTA per head, small grids need the extra tile parallelism.
      if (int64_t(B) * HV >= 512)
        launch(std::integral_constant<int, 4>{}, InlineRollback{*rollback});
      else
        launch(std::integral_constant<int, 2>{}, InlineRollback{*rollback});
    } else if (!stage) launch(std::integral_constant<int, 1>{});
    else if (int64_t(B) * HV * layers >= (std::is_same_v<StateT, BF16> ? 256 : 1024)) {
      if (V == 128 && L <= 8 && replay.state_aligned &&
          rawv_s0 % 4 == 0 && rawv_s1 % 4 == 0 &&
          reinterpret_cast<uintptr_t>(rawv) % 8 == 0 &&
          HV <= 65535 && B <= 65535 && layers <= 65535) {
        const dim3 fast_grid(HV, B, layers);
        const bool has_rings = replay.rings.data != nullptr;
        const bool wide_idx = slot_idx.wide || accept_lens.wide;
#define PLA_DK64_FAST_CALL(TR, RG, WI)   fold_dk64_fast_kernel<StateT, TR, RG, WI><<<fast_grid, 256, 0, stream>>>(       static_cast<StateT*>(h0), static_cast<const BF16*>(rawv),       static_cast<const BF16*>(rawk), gk, beta, slot_idx, accept_lens,       track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0, rawk_s1,       gk_s0, gk_s1, beta_s0, beta_s1, num_k_heads, HV, L, null_block_id, replay)
        if (!has_track && !has_rings && !wide_idx) PLA_DK64_FAST_CALL(false, false, false);
        else if (has_track && !has_rings && !wide_idx) PLA_DK64_FAST_CALL(true, false, false);
        else if (!has_track) PLA_DK64_FAST_CALL(false, true, true);
        else PLA_DK64_FAST_CALL(true, true, true);
#undef PLA_DK64_FAST_CALL
        return true;
      }
      launch(std::integral_constant<int, 4>{});
    } else launch(std::integral_constant<int, 2>{});
    return true;
  }
  // The staged layout is sized by the runtime L (host enforces 1..32, which
  // stays under 37 KiB of shared memory), so no ring-length condition applies;
  // mamba tracking is the same per-step state store on either path.
  const bool stage_values = stage_allowed &&
      rawk_s0 % 4 == 0 && rawk_s1 % 4 == 0 &&
      gk_s0 % 4 == 0 && gk_s1 % 4 == 0 &&
      V == 128 &&
      reinterpret_cast<uintptr_t>(rawk) % 8 == 0 &&
      reinterpret_cast<uintptr_t>(gk) % 16 == 0;
  const int rows = stage_values ? fold_stage_rows() : 1;
  const int tile = stage_values ? STAGE_BV : BV;
  const int threads = stage_values ? STAGE_LANES / rows : THREADS;
  const unsigned int head_layers = static_cast<unsigned int>(HV) * layers;
  dim3 grid((V + tile - 1) / tile,
            stage_values ? head_layers : B, stage_values ? B : head_layers);
  const int smem = static_cast<int>(sizeof(float)) * L *
      (2 * KDIM + (stage_values ? tile + 1 : 0));
  if (rollback) {
    if (!stage_values || rows != 2 ||
        layers != 1 || grid.y >= 65535 || has_track || !replay.state_aligned) return false;
    if (fold_device() == FoldDevice::kTc02) {
      if constexpr (std::is_same_v<StateT, BF16>) {
        // For BF16 single-layer rollback on 39-CU tc02, HV >= 48 benefits from
        // ROWS=4, BV=64 (128T, 2 CTAs/head) with branchless 128-bit state access.
        if ((HV == 48 || HV >= 64) &&
            rawv_s0 % 4 == 0 && rawv_s1 % 4 == 0 &&
            reinterpret_cast<uintptr_t>(rawv) % 8 == 0) {
          constexpr int kBv64 = 64;
          const unsigned gx64 = (V + kBv64 - 1) / kBv64;
          const int thr64 = 128;  // ROWS=4, BV=64 -> 128 threads
          const int smem64 = static_cast<int>(sizeof(float)) * L * (2 * KDIM + kBv64 + 1);
          const int64_t vecs_per_row = static_cast<int64_t>(gx64) * thr64 * 4;
          const int64_t copy_rows = (rollback->vectors + vecs_per_row - 1) / vecs_per_row;
          if (copy_rows <= 65535 - grid.y) {
            const dim3 joint64(gx64, grid.y + static_cast<unsigned>(copy_rows), grid.z);
            fold_kernel<true, 4, false, false, true, StateT, false, 128, kBv64, true, TiledRollback>
                <<<joint64, thr64, smem64, stream>>>(
                  static_cast<StateT*>(h0), static_cast<const BF16*>(rawv),
                  static_cast<const BF16*>(rawk), gk, beta, slot_idx, accept_lens,
                  track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0,
                  rawk_s1, gk_s0, gk_s1, beta_s0, beta_s1, num_k_heads, HV, V,
                  L, null_block_id, false, {}, replay, TiledRollback{*rollback});
            return true;
          }
        }
      }
      // On 39-CU tc02 (14 blocks/CU = 546 CTAs/wave):
      // - HV <= 4 (+25% CTAs) and HV == 32 (4608 vecs on 1 copy row) always win inline.
      // - For HV <= 16: S4/S6/S16 benefit from parallel 96-sreg copy CTAs unless +1 row
      //   spills a wave; S2/S3/S8 and wave-spilling cases win inline.
      // - For HV == 24: use 2-row tiled rollback when it fits in the same wave count as 1 row,
      //   halving copy work per thread; otherwise 1-row packed rollback.
      // - For HV >= 48: parallel one_layer=true tiled copy CTAs (4 vecs/thread/row).
      constexpr int64_t kWave = 14 * 39;
      const int64_t fold_ctas = static_cast<int64_t>(grid.x) * HV * B;
      const int64_t packed_ctas = static_cast<int64_t>(grid.x) * (HV + 1) * B;
      const bool saves_wave =
          ((fold_ctas + kWave - 1) / kWave) < ((packed_ctas + kWave - 1) / kWave);
      const bool packed_steps =
          rollback->steps == 4 || rollback->steps == 6 || rollback->steps == 16;
      if (HV <= 4 || HV == 32 || (HV <= 16 && (!packed_steps || saves_wave))) {
        fold_kernel<true, 2, false, false, false, StateT, false, 128, 0, false, InlineRollback>
            <<<grid, threads, smem, stream>>>(
              static_cast<StateT*>(h0), static_cast<const BF16*>(rawv),
              static_cast<const BF16*>(rawk), gk, beta, slot_idx, accept_lens,
              track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0,
              rawk_s1, gk_s0, gk_s1, beta_s0, beta_s1, num_k_heads, HV, V,
              L, null_block_id, false, {}, replay, InlineRollback{*rollback});
        return true;
      }
      const int64_t vectors_per_row = static_cast<int64_t>(grid.x) * threads * 4;
      const int64_t copy_rows = (rollback->vectors + vectors_per_row - 1) / vectors_per_row;
      const bool tile_hv24 = HV == 24 && copy_rows == 2 &&
          ((static_cast<int64_t>(grid.x) * (HV + 2) * B + kWave - 1) / kWave) ==
          ((packed_ctas + kWave - 1) / kWave);
      if (HV == 48 || HV >= 64 || tile_hv24) {
        if (copy_rows > 65535 - grid.y) return false;
        const dim3 joint_grid(grid.x, grid.y + static_cast<unsigned>(copy_rows), grid.z);
        fold_kernel<true, 2, false, false, true, StateT, false, 128, 0, false, TiledRollback>
            <<<joint_grid, threads, smem, stream>>>(
              static_cast<StateT*>(h0), static_cast<const BF16*>(rawv),
              static_cast<const BF16*>(rawk), gk, beta, slot_idx, accept_lens,
              track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0,
              rawk_s1, gk_s0, gk_s1, beta_s0, beta_s1, num_k_heads, HV, V,
              L, null_block_id, false, {}, replay, TiledRollback{*rollback});
        return true;
      }
      const dim3 joint_grid(grid.x, grid.y + 1, grid.z);
      fold_kernel<true, 2, false, false, true, StateT, false, 128, 0, false, pla::kda_mtp::PackedRollback>
          <<<joint_grid, threads, smem, stream>>>(
            static_cast<StateT*>(h0), static_cast<const BF16*>(rawv),
            static_cast<const BF16*>(rawk), gk, beta, slot_idx, accept_lens,
            track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0,
            rawk_s1, gk_s0, gk_s1, beta_s0, beta_s1, num_k_heads, HV, V,
            L, null_block_id, false, {}, replay, *rollback);
      return true;
    }
    // With few heads, the copy row moves short four-token folds into another wave.
    const int64_t head_rows = static_cast<int64_t>(B) * HV;
    if (HV <= 4 && rollback->steps == 4 && head_rows > 160 && head_rows <= 192 &&
        fold_device() == FoldDevice::kTc01_64cu) return false;
    const auto launch_mode = [&](const auto& copy, unsigned copy_rows, auto order, auto inplace) {
      constexpr bool reverse = decltype(order)::value;
      const dim3 joint_grid(grid.x, grid.y + copy_rows, grid.z);
      fold_kernel<true, 2, false, false, decltype(inplace)::value, StateT, reverse, 128, 0>
          <<<joint_grid, threads, smem, stream>>>(
            static_cast<StateT*>(h0), static_cast<const BF16*>(rawv),
            static_cast<const BF16*>(rawk), gk, beta, slot_idx, accept_lens,
            track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0,
            rawk_s1, gk_s0, gk_s1, beta_s0, beta_s1, num_k_heads, HV, V,
              L, null_block_id, false, {}, replay, copy);
    };
    // At 128 x 128 FP32 elements per head, 1024 heads occupy 64 MiB.
    // Start with the request tiles touched most recently by verify.
    const bool reverse_requests = head_rows > 1024 &&
        fold_device() == FoldDevice::kTc01_64cu;
    const bool short_untracked = L == 16 &&
        ((rollback->steps == 6 && head_rows > 640 && head_rows <= 768) ||
         (rollback->steps == 4 && head_rows > 128 && head_rows <= 160)) &&
        fold_device() == FoldDevice::kTc01_64cu;
    const auto launch_joint = [&](const auto& copy, unsigned copy_rows) {
      if (reverse_requests)
        launch_mode(copy, copy_rows, std::true_type{}, std::false_type{});
      else if (short_untracked)
        launch_mode(copy, copy_rows, std::false_type{}, std::true_type{});
      else
        launch_mode(copy, copy_rows, std::false_type{}, std::false_type{});
    };
    if (HV == 48 || HV >= 64) {
      const int64_t vectors_per_row = static_cast<int64_t>(grid.x) * threads * 4;
      const int64_t rows = (rollback->vectors + vectors_per_row - 1) / vectors_per_row;
      if (rows > 65535 - grid.y) return false;
      launch_joint(TiledRollback{*rollback}, static_cast<unsigned>(rows));
    } else {
      launch_joint(*rollback, 1);
    }
    return true;
  }
#define PLA_FOLD_LAUNCH_BV(STAGE, ROWS, INPLACE, BV_OVR, GRID_ARG, THR_ARG, SMEM_ARG) \
  do {                                                                        \
    if ((SMEM_ARG) > 48 * 1024)                                               \
      hggcFuncSetAttribute(                                                   \
          fold_kernel<STAGE, ROWS, false, false, INPLACE, StateT, false, 128, BV_OVR>, \
          hggcFuncAttributeMaxDynamicSharedMemorySize, (SMEM_ARG));           \
    fold_kernel<STAGE, ROWS, false, false, INPLACE, StateT, false, 128, BV_OVR> \
        <<<(GRID_ARG), (THR_ARG), (SMEM_ARG), stream>>>(                      \
        static_cast<StateT*>(h0), static_cast<const BF16*>(rawv), static_cast<const BF16*>(rawk), \
        gk, beta, slot_idx, accept_lens, track_idx, track_step,               \
        h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0, rawk_s1,                     \
        gk_s0, gk_s1, beta_s0, beta_s1,                                       \
        num_k_heads, HV, V, L, null_block_id, has_track, {}, replay);         \
  } while (false)
#define PLA_FOLD_LAUNCH(STAGE, ROWS, INPLACE) \
  PLA_FOLD_LAUNCH_BV(STAGE, ROWS, INPLACE, 0, grid, threads, smem)
  if constexpr (std::is_same_v<StateT, float>) {
    // Only this 32-step ring shape range qualified for short and long accepts.
    // The gate uses capture-stable metadata; accept_lens can change on replay.
    if (stage_values && rows == 2 && !has_track && replay.state_aligned &&
        L == 32 && layers == 69 && num_k_heads == 12 && HV == 12 && B >= 1 && B <= 8) {
      const int64_t beta_slot = static_cast<int64_t>(HV) * L;
      const int64_t ring_slot = beta_slot * KDIM;
      const int64_t state_slot = static_cast<int64_t>(HV) * V * KDIM;
      const auto packed = [](int64_t s0, int64_t s1, int64_t slot, int count) {
        return s1 == slot && s0 == slot * count;
      };
      if (packed(h0_s0, h0_s1, state_slot, replay.state_slots) &&
          packed(rawv_s0, rawv_s1, ring_slot, replay.ring_rows) &&
          packed(rawk_s0, rawk_s1, ring_slot, replay.ring_rows) &&
          packed(gk_s0, gk_s1, ring_slot, replay.ring_rows) &&
          packed(beta_s0, beta_s1, beta_slot, replay.ring_rows) &&
          fold_device() == FoldDevice::kTc02) {
        PLA_FOLD_LAUNCH(true, 2, true);
        return true;
      }
    }
  }
  if constexpr (std::is_same_v<StateT, BF16>) {
    if (stage_values && !has_track) {
      if (rows == 1) {
        PLA_FOLD_LAUNCH(true, 1, true);
        return true;
      }
      if (rows == 4) {
        PLA_FOLD_LAUNCH(true, 4, true);
        return true;
      }
      const int64_t total_heads = static_cast<int64_t>(B) * HV * layers;
      if (L > 1 && total_heads >= 128 &&
          rawv_s0 % 4 == 0 && rawv_s1 % 4 == 0 &&
          reinterpret_cast<uintptr_t>(rawv) % 8 == 0) {
        constexpr int kTile64 = 64;
        const dim3 grid64((V + kTile64 - 1) / kTile64, head_layers, B);
        const int smem64 = static_cast<int>(sizeof(float)) * L * (2 * KDIM + kTile64 + 1);
        PLA_FOLD_LAUNCH_BV(true, 4, true, kTile64, grid64, 128, smem64);
      } else {
        PLA_FOLD_LAUNCH(true, 2, true);
      }
      return true;
    }
  }
  if (!stage_values) PLA_FOLD_LAUNCH(false, 1, false);
  else if (rows == 1) PLA_FOLD_LAUNCH(true, 1, false);
  else if (rows == 4) PLA_FOLD_LAUNCH(true, 4, false);
  else PLA_FOLD_LAUNCH(true, 2, false);
#undef PLA_FOLD_LAUNCH
#undef PLA_FOLD_LAUNCH_BV
  return true;
}

bool try_launch_fold(
    void* h0, const void* rawv, const void* rawk,
    const float* gk, const float* beta,
    IndexArg slot_idx, IndexArg accept_lens,
    IndexArg track_idx, IndexArg track_step,
    int64_t h0_s0, int64_t h0_s1,
    int64_t rawv_s0, int64_t rawv_s1,
    int64_t rawk_s0, int64_t rawk_s1,
    int64_t gk_s0, int64_t gk_s1,
    int64_t beta_s0, int64_t beta_s1,
    int layers, int B, int num_k_heads, int HV, int V, int L,
    int null_block_id, bool has_track, ReplayIO replay, hggcStream_t stream,
    const PackedRollback* rollback) {
#define PLA_TYPED_FOLD_ARGS h0, rawv, rawk, gk, beta, slot_idx, accept_lens, \
    track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1, rawk_s0, rawk_s1, \
    gk_s0, gk_s1, beta_s0, beta_s1, layers, B, num_k_heads, HV, V, L, \
    null_block_id, has_track, replay, stream, rollback
  if (replay.dtype == StateDType::kBFloat16)
    return launch_fold_typed<BF16>(PLA_TYPED_FOLD_ARGS);
  else
    return launch_fold_typed<float>(PLA_TYPED_FOLD_ARGS);
#undef PLA_TYPED_FOLD_ARGS
}

void launch_fold(
    void* h0, const void* rawv, const void* rawk, const float* gk, const float* beta,
    IndexArg slot_idx, IndexArg accept_lens, IndexArg track_idx, IndexArg track_step,
    int64_t h0_s0, int64_t h0_s1, int64_t rawv_s0, int64_t rawv_s1,
    int64_t rawk_s0, int64_t rawk_s1, int64_t gk_s0, int64_t gk_s1,
    int64_t beta_s0, int64_t beta_s1, int layers, int B, int num_k_heads,
    int HV, int V, int L, int null_block_id, bool has_track,
    ReplayIO replay, hggcStream_t stream) {
  try_launch_fold(h0, rawv, rawk, gk, beta, slot_idx, accept_lens,
                  track_idx, track_step, h0_s0, h0_s1, rawv_s0, rawv_s1,
                  rawk_s0, rawk_s1, gk_s0, gk_s1, beta_s0, beta_s1, layers,
                  B, num_k_heads, HV, V, L, null_block_id, has_track, replay, stream, nullptr);
}

namespace {
constexpr int kConvBlock = 256;
constexpr int kConvDPerThread = 4;

template <typename T, int KM1>
void launch_conv_scatter_typed(
    const void* src, void* dst,
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int layers, int dim, int reqs,
    int64_t src_s0, int64_t src_s1, int64_t src_s2,
    int64_t src_s3, int64_t src_s4,
    int64_t dst_s0, int64_t dst_s1, int64_t dst_s2, int64_t dst_s3,
    int src_reqs, int src_steps, int dst_reqs,
    hggcStream_t stream) {
  const int per_block = kConvBlock * kConvDPerThread;
  dim3 grid(reqs, layers, (dim + per_block - 1) / per_block);
  constexpr int elements = sizeof(uint4) / sizeof(T);
  const int64_t packed_gate = conv_packed_gate();
  const bool inner_packed =
      (src_s3 == KM1 && src_s4 == 1 && dst_s2 == KM1 && dst_s3 == 1) ||
      (src_s3 == 1 && src_s4 == dim && dst_s2 == 1 && dst_s3 == dim);
  const bool packed = sizeof(T) == sizeof(BF16) && KM1 == 3 &&
      packed_gate >= 0 &&
      static_cast<int64_t>(reqs) * dim * layers >= packed_gate &&
      inner_packed &&
      (static_cast<int64_t>(dim) * KM1) % elements == 0 &&
      src_s0 % elements == 0 && src_s1 % elements == 0 && src_s2 % elements == 0 &&
      dst_s0 % elements == 0 && dst_s1 % elements == 0 &&
      reinterpret_cast<uintptr_t>(src) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(dst) % 16 == 0;
#define PLA_CONV_SCATTER_ARGS                                                \
    static_cast<const T*>(src), static_cast<T*>(dst), dst_idx, step_idx, src_idx,       \
    dim, src_s0, src_s1, src_s2, src_s3, src_s4, dst_s0, dst_s1,               \
    dst_s2, dst_s3, src_reqs, src_steps, dst_reqs
  if (packed) {
    const int64_t total_vecs = (static_cast<int64_t>(dim) * KM1) / elements;
    const int64_t vecs_per_cta = static_cast<int64_t>(kConvBlock) * 4;
    const dim3 packed_grid(reqs, layers,
                           static_cast<unsigned>((total_vecs + vecs_per_cta - 1) / vecs_per_cta));
    conv_scatter_kernel<T, KM1, kConvDPerThread, true>
        <<<packed_grid, kConvBlock, 0, stream>>>(PLA_CONV_SCATTER_ARGS);
  } else {
    conv_scatter_kernel<T, KM1, kConvDPerThread, false>
        <<<grid, kConvBlock, 0, stream>>>(PLA_CONV_SCATTER_ARGS);
  }
#undef PLA_CONV_SCATTER_ARGS
}

template <typename T>
void dispatch_conv_window(
    int km1, const void* src, void* dst,
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int layers, int dim, int reqs,
    int64_t src_s0, int64_t src_s1, int64_t src_s2,
    int64_t src_s3, int64_t src_s4,
    int64_t dst_s0, int64_t dst_s1, int64_t dst_s2, int64_t dst_s3,
    int src_reqs, int src_steps, int dst_reqs,
    hggcStream_t stream) {
#define PLA_CONV_LAUNCH(KM1)                                                   \
  launch_conv_scatter_typed<T, KM1>(                                          \
      src, dst, dst_idx, step_idx, src_idx, layers, dim, reqs,                         \
      src_s0, src_s1, src_s2, src_s3, src_s4, dst_s0, dst_s1,                 \
      dst_s2, dst_s3, src_reqs, src_steps, dst_reqs, stream)
  switch (km1) {
    case 1: PLA_CONV_LAUNCH(1); break;
    case 2: PLA_CONV_LAUNCH(2); break;
    case 3: PLA_CONV_LAUNCH(3); break;
    case 4: PLA_CONV_LAUNCH(4); break;
  }
#undef PLA_CONV_LAUNCH
}
}  // namespace

bool try_launch_conv_scatter3(
    const PackedConvPair (&pairs)[3],
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int layers, int reqs, int src_reqs, int src_steps, int dst_reqs,
    hggcStream_t stream) {
  if (reqs <= 0 || layers <= 0 || layers > 65535) return false;
  constexpr int64_t kVecsPerTile = 256 * 4;
  const int64_t t0 = (pairs[0].vectors + kVecsPerTile - 1) / kVecsPerTile;
  const int64_t t1 = (pairs[1].vectors + kVecsPerTile - 1) / kVecsPerTile;
  const int64_t t2 = (pairs[2].vectors + kVecsPerTile - 1) / kVecsPerTile;
  const int64_t total_tiles = t0 + t1 + t2;
  if (t0 <= 0 || t1 <= 0 || t2 <= 0 || total_tiles > 65535) return false;
  conv_scatter3_packed_kernel<<<dim3(reqs, layers, static_cast<unsigned>(total_tiles)), 256, 0, stream>>>(
      pairs[0], pairs[1], pairs[2], static_cast<int>(t0), static_cast<int>(t0 + t1),
      dst_idx, step_idx, src_idx, src_reqs, src_steps, dst_reqs);
  return true;
}

void launch_conv_scatter(
    ConvDType dtype, int km1,
    const void* src, void* dst,
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int layers, int dim, int reqs,
    int64_t src_s0, int64_t src_s1, int64_t src_s2,
    int64_t src_s3, int64_t src_s4,
    int64_t dst_s0, int64_t dst_s1, int64_t dst_s2, int64_t dst_s3,
    int src_reqs, int src_steps, int dst_reqs,
    hggcStream_t stream) {
#define PLA_CONV_ARGS                                                          \
  km1, src, dst, dst_idx, step_idx, src_idx, layers, dim, reqs,                        \
      src_s0, src_s1, src_s2, src_s3, src_s4, dst_s0, dst_s1,                 \
      dst_s2, dst_s3, src_reqs, src_steps, dst_reqs, stream
  if (dtype == ConvDType::kBFloat16) {
    dispatch_conv_window<BF16>(PLA_CONV_ARGS);
  } else {
    dispatch_conv_window<float>(PLA_CONV_ARGS);
  }
#undef PLA_CONV_ARGS
}

namespace {
// PPU 1.5 streaming load/store cache-policy helpers (fall back cleanly on ppu_10).
__device__ __forceinline__ float4 fold_ld_cg_f4(const float4* p) {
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

__device__ __forceinline__ void fold_st_cs_f4(float4* p, float4 v) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  asm volatile("ppu.st.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
  store_native_state_vector(p, v);
#endif
}

__device__ __forceinline__ uint4 fold_ld_cg_u4(const uint4* p) {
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

__device__ __forceinline__ void fold_st_cs_u4(uint4* p, uint4 v) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  asm volatile("ppu.st.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
  *p = v;
#endif
}

__device__ __forceinline__ uint16_t bf16_to_u16(BF16 v) {
  return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ BF16 u16_to_bf16(uint16_t v) {
  return *reinterpret_cast<const BF16*>(&v);
}

// Per-head fused conv scatter for DK=64, DV=128 (256 threads).
// Head h owns: Q=[h*64, +64] (24 uint4), K=[H*64+h*64, +64] (24 uint4),
//              V=[H*128+h*128, +128] (48 uint4) => 96 uint4 = 1536 bytes.
// Reuses caller-provided dead SMEM s_conv (at least 768 BF16s = 1536 B).
__device__ __forceinline__ void scatter_head_conv_dk64(
    BF16* __restrict__ s_conv, const int64_t* table, int row, int h, int H,
    int Q, int dst_slot, int step_idx, int slots, int null_block_id) {
  if (dst_slot <= null_block_id || dst_slot >= slots || step_idx < 0) return;
  const int tid = threadIdx.x;
  const BF16* src_base = reinterpret_cast<const BF16*>(__ldg(table + kWindows));
  BF16* dst_base = reinterpret_cast<BF16*>(__ldg(table + kConv));
  const int64_t conv_slot_stride = __ldg(table + kConvSlot);
  const int64_t conv_ch_stride = __ldg(table + kConvChannel);
  const int64_t conv_win_stride = __ldg(table + kConvWindow);

  const int dim = H * 256;
  const int q_off = h * 64;
  const int k_off = H * 64 + h * 64;
  const int v_off = H * 128 + h * 128;
  const int64_t src_step = ((int64_t)row * Q + step_idx) * dim * 3;
  const BF16* sq = src_base + src_step + (int64_t)q_off * 3;
  const BF16* sk = src_base + src_step + (int64_t)k_off * 3;
  const BF16* sv = src_base + src_step + (int64_t)v_off * 3;
  BF16* dst = dst_base + (int64_t)dst_slot * conv_slot_stride;

  const bool src_u4_ok = (reinterpret_cast<uintptr_t>(src_base) & 15u) == 0;
  const bool dst_u4_base_ok =
      ((reinterpret_cast<uintptr_t>(dst_base) |
        static_cast<uintptr_t>(conv_slot_stride * 2)) & 15u) == 0;

  // Case 1: DS packed (channel_stride == 3, window_stride == 1) — zero SMEM, zero barrier.
  if (conv_ch_stride == 3 && conv_win_stride == 1 && src_u4_ok && dst_u4_base_ok) {
    if (tid < 96) {
      const BF16* sp;
      BF16* dp;
      if (tid < 24) {
        const int u = tid * 8;
        sp = sq + u; dp = dst + q_off * 3 + u;
      } else if (tid < 48) {
        const int u = (tid - 24) * 8;
        sp = sk + u; dp = dst + k_off * 3 + u;
      } else {
        const int u = (tid - 48) * 8;
        sp = sv + u; dp = dst + v_off * 3 + u;
      }
      fold_st_cs_u4(reinterpret_cast<uint4*>(dp),
                    fold_ld_cg_u4(reinterpret_cast<const uint4*>(sp)));
    }
    return;
  }

  // Stage head's 256 x 3 BF16 window into s_conv (Q:[0..191], K:[192..383], V:[384..767]).
  if (src_u4_ok) {
    if (tid < 96) {
      const BF16* sp;
      if (tid < 24) sp = sq + tid * 8;
      else if (tid < 48) sp = sk + (tid - 24) * 8;
      else sp = sv + (tid - 48) * 8;
      reinterpret_cast<uint4*>(s_conv)[tid] =
          fold_ld_cg_u4(reinterpret_cast<const uint4*>(sp));
    }
  } else {
    const BF16* sp = tid < 64 ? sq + tid * 3
                   : tid < 128 ? sk + (tid - 64) * 3
                               : sv + (tid - 128) * 3;
    BF16* tp = s_conv + tid * 3;
    tp[0] = sp[0]; tp[1] = sp[1]; tp[2] = sp[2];
  }
  __syncthreads();

  // Case 2: SD layout (channel_stride == 1).
  if (conv_ch_stride == 1) {
    const bool sd_u4_ok = dst_u4_base_ok && ((conv_win_stride & 7L) == 0);
    if (sd_u4_ok) {
      if (tid < 96) {
        const int w = tid >> 5;
        const int u = tid & 31;
        int s_base, d_off;
        if (u < 8) {
          s_base = u * 8 * 3;
          d_off = q_off + u * 8;
        } else if (u < 16) {
          s_base = (64 + (u - 8) * 8) * 3;
          d_off = k_off + (u - 8) * 8;
        } else {
          s_base = (128 + (u - 16) * 8) * 3;
          d_off = v_off + (u - 16) * 8;
        }
        uint16_t e[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          e[i] = bf16_to_u16(s_conv[s_base + i * 3 + w]);
        const uint4 packed = make_uint4(
            static_cast<uint32_t>(e[0]) | (static_cast<uint32_t>(e[1]) << 16),
            static_cast<uint32_t>(e[2]) | (static_cast<uint32_t>(e[3]) << 16),
            static_cast<uint32_t>(e[4]) | (static_cast<uint32_t>(e[5]) << 16),
            static_cast<uint32_t>(e[6]) | (static_cast<uint32_t>(e[7]) << 16));
        fold_st_cs_u4(reinterpret_cast<uint4*>(dst + (int64_t)w * conv_win_stride + d_off), packed);
      }
    } else {
      const int ch = tid < 64 ? q_off + tid
                   : tid < 128 ? k_off + (tid - 64)
                               : v_off + (tid - 128);
      const BF16* tp = s_conv + tid * 3;
#pragma unroll
      for (int w = 0; w < 3; ++w)
        dst[(int64_t)w * conv_win_stride + ch] = tp[w];
    }
    return;
  }

  // Case 3: DS non-packed (e.g. history > 3) or general strided.
  const int ch = tid < 64 ? q_off + tid
               : tid < 128 ? k_off + (tid - 64)
                           : v_off + (tid - 128);
  const BF16* tp = s_conv + tid * 3;
  BF16* dp = dst + (int64_t)ch * conv_ch_stride;
  if (conv_win_stride == 1) {
#pragma unroll
    for (int w = 0; w < 3; ++w) dp[w] = tp[w];
  } else {
#pragma unroll
    for (int w = 0; w < 3; ++w) dp[(int64_t)w * conv_win_stride] = tp[w];
  }
}

// Dedicated native DK64/DV128 fold kernel on PPU 1.5.
// Supports arbitrary Q in [1..32] via chunked static SMEM (CHUNK=8, ~8.1 KB),
// VSPLIT in {1, 2, 4} for small-grid latency hiding, optional fused per-head
// conv scatter, duplicate boundary==final skip, and .kp2/.kp4 streaming IO.
template <bool INPLACE, bool FUSED_CONV, int VSPLIT, bool ST_CS, bool LD_CG = true>
__global__ __launch_bounds__(256)
void fold_dk64_native(
    const int64_t* __restrict__ layers, IndexArg source, IndexArg lengths,
    IndexArg final_indices, IndexArg boundary_indices, IndexArg boundary_lengths,
    int heads, int Q, int slots, int null_block_id) {
  constexpr int DK = 64, V = 128, CHUNK = 8;
  constexpr int ROWS = 4 / VSPLIT;  // 4, 2, or 1
  constexpr int KG = 8, ROW_STEP = 32, F4 = 2;
  constexpr int TILE_V = ROWS * ROW_STEP;  // 128, 64, 32
  static_assert(VSPLIT == 1 || VSPLIT == 2 || VSPLIT == 4);
  static_assert(ROWS * ROW_STEP == V / VSPLIT);

  const int row = blockIdx.y;
  const int n_commit = __ldg(static_cast<const int*>(lengths.data) + row);
  if (n_commit <= 0) return;

  const int slot = index_at(source, row);
  if (slot <= null_block_id || slot >= slots) return;

  const int vtile = (VSPLIT == 1) ? 0 : static_cast<int>(blockIdx.x % VSPLIT);
  const int h = (VSPLIT == 1) ? static_cast<int>(blockIdx.x)
                              : static_cast<int>(blockIdx.x / VSPLIT);
  const int64_t layer = blockIdx.z;

  const int final_slot = INPLACE ? slot : index_at(final_indices, row);
  const int boundary_slot = INPLACE ? null_block_id : index_at(boundary_indices, row);
  const int bc = INPLACE ? 0 : index_at(boundary_lengths, row);
  const bool write_final = INPLACE || (final_slot > null_block_id && final_slot < slots);
  const bool write_boundary = !INPLACE && bc > 0 &&
      boundary_slot > null_block_id && boundary_slot < slots &&
      !(bc == n_commit && boundary_slot == final_slot);

  const int64_t* table = layers + layer * kReplayColumns;
  float* h0 = reinterpret_cast<float*>(__ldg(table + kState));
  const int64_t stride_h_slot = __ldg(table + kStateStride);
  const BF16* rawv = reinterpret_cast<const BF16*>(__ldg(table + kRawV));
  const BF16* rawk = reinterpret_cast<const BF16*>(__ldg(table + kRawK));
  const float* gkc = reinterpret_cast<const float*>(__ldg(table + kGate));
  const float* betac = reinterpret_cast<const float*>(__ldg(table + kBeta));

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int v_local = tid / KG;
  const int k_grp = tid % KG;
  const int v_base = vtile * TILE_V;

  __shared__ float s_kk[CHUNK * DK];
  __shared__ float s_dc[CHUNK * DK];
  __shared__ float s_v[CHUNK * V];
  __shared__ float s_beta[CHUNK];
  static_assert(sizeof(BF16) * 256 * 3 <= sizeof(s_kk), "s_conv must fit in s_kk");

  const int64_t record_base = ((int64_t)row * heads + h) * Q;
  const BF16* rawk_p = rawk + record_base * DK;
  const BF16* rawv_p = rawv + record_base * V;
  const float* gk_p = gkc + record_base * DK;
  const float* beta_p = betac + record_base;

  float4* p_h_base = reinterpret_cast<float4*>(
      h0 + (int64_t)slot * stride_h_slot + (int64_t)h * V * DK + (int64_t)(v_base + v_local) * DK);
  float4* p_dest_base = INPLACE ? p_h_base : reinterpret_cast<float4*>(
      h0 + (int64_t)final_slot * stride_h_slot + (int64_t)h * V * DK + (int64_t)(v_base + v_local) * DK);
  float4* p_bnd_base = write_boundary ? reinterpret_cast<float4*>(
      h0 + (int64_t)boundary_slot * stride_h_slot + (int64_t)h * V * DK + (int64_t)(v_base + v_local) * DK)
      : nullptr;

  float4 st[ROWS][F4];
  auto stage_chunk = [&](int t0, int count) __attribute__((always_inline)) {
    float2 key = make_float2(0.f, 0.f);
    float2 gate = make_float2(0.f, 0.f);
    uint2 vraw = make_uint2(0u, 0u);
    float b = 0.f;
    if (warp < count) {
      const int t = t0 + warp;
      key = PLA_BF1622FLOAT2(
          reinterpret_cast<const __ppu_bfloat162*>(rawk_p + (int64_t)t * DK)[lane]);
      gate = reinterpret_cast<const float2*>(gk_p + (int64_t)t * DK)[lane];
      vraw = reinterpret_cast<const uint2*>(rawv_p + (int64_t)t * V)[lane];
      if (!lane) b = beta_p[t];
    }
    const float sq = fold_bfly32_sum(key.x * key.x + key.y * key.y);
    if (warp < count) {
      const float norm = rsqrtf(sq + L2_EPS);
      reinterpret_cast<float2*>(s_kk + warp * DK)[lane] = make_float2(key.x * norm, key.y * norm);
      reinterpret_cast<float2*>(s_dc + warp * DK)[lane] = make_float2(__expf(gate.x), __expf(gate.y));
      const float2 v0 = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&vraw.x));
      const float2 v1 = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&vraw.y));
      reinterpret_cast<float4*>(s_v + warp * V)[lane] = make_float4(v0.x, v0.y, v1.x, v1.y);
      if (!lane) s_beta[warp] = b;
    }
  };

  auto store_vec = [](float4* dst, float4 val) __attribute__((always_inline)) {
    if constexpr (ST_CS) fold_st_cs_f4(dst, val);
    else store_native_state_vector(dst, val);
  };

  const int first_len = n_commit < CHUNK ? n_commit : CHUNK;
  stage_chunk(0, first_len);
  // Overlap streaming state loads with first-chunk staging before the barrier.
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int i = 0; i < F4; ++i) {
      float4* src = p_h_base + r * ROW_STEP * (DK / 4) + k_grp + KG * i;
      st[r][i] = LD_CG ? fold_ld_cg_f4(src) : *src;
    }
  __syncthreads();

  auto do_step = [&](int local_t, int global_t) __attribute__((always_inline)) {
    const float4* sh_kk4 = reinterpret_cast<const float4*>(s_kk + local_t * DK);
    const float4* sh_dc4 = reinterpret_cast<const float4*>(s_dc + local_t * DK);
    float4 k4[F4];
    float shk[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) shk[r] = 0.f;
#pragma unroll
    for (int i = 0; i < F4; ++i) {
      const int f4 = k_grp + KG * i;
      k4[i] = sh_kk4[f4];
      const float4 d4 = sh_dc4[f4];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        float4& s = st[r][i];
        s.x *= d4.x; s.y *= d4.y; s.z *= d4.z; s.w *= d4.w;
        shk[r] = fmaf(s.w, k4[i].w, fmaf(s.z, k4[i].z,
                 fmaf(s.y, k4[i].y, fmaf(s.x, k4[i].x, shk[r]))));
      }
    }
    if constexpr (ROWS == 4) {
      const bool hi = (k_grp & 4) != 0;
      float a = (hi ? shk[2] : shk[0]) + __shfl_xor_sync(0xffffffffu, hi ? shk[0] : shk[2], 4, 8);
      float b = (hi ? shk[3] : shk[1]) + __shfl_xor_sync(0xffffffffu, hi ? shk[1] : shk[3], 4, 8);
      const bool odd = (k_grp & 2) != 0;
      float c = (odd ? b : a) + __shfl_xor_sync(0xffffffffu, odd ? a : b, 2, 8);
      c += __shfl_xor_sync(0xffffffffu, c, 1, 8);
      const float reduced_v = (s_v[local_t * V + v_local + (k_grp >> 1) * ROW_STEP] - c) * s_beta[local_t];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float vn = __shfl_sync(0xffffffffu, reduced_v, r * 2, 8);
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          float4& s = st[r][i];
          s.x = fmaf(vn, k4[i].x, s.x); s.y = fmaf(vn, k4[i].y, s.y);
          s.z = fmaf(vn, k4[i].z, s.z); s.w = fmaf(vn, k4[i].w, s.w);
        }
      }
    } else if constexpr (ROWS == 2) {
      const bool hi = (k_grp & 4) != 0;
      float c = (hi ? shk[1] : shk[0]) + __shfl_xor_sync(0xffffffffu, hi ? shk[0] : shk[1], 4, 8);
      c += __shfl_xor_sync(0xffffffffu, c, 2, 8);
      c += __shfl_xor_sync(0xffffffffu, c, 1, 8);
      const float reduced_v =
          (s_v[local_t * V + v_base + v_local + (k_grp >> 2) * ROW_STEP] - c) * s_beta[local_t];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float vn = __shfl_sync(0xffffffffu, reduced_v, r * 4, 8);
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          float4& s = st[r][i];
          s.x = fmaf(vn, k4[i].x, s.x); s.y = fmaf(vn, k4[i].y, s.y);
          s.z = fmaf(vn, k4[i].z, s.z); s.w = fmaf(vn, k4[i].w, s.w);
        }
      }
    } else {
      float sum = shk[0];
      sum += __shfl_xor_sync(0xffffffffu, sum, 4, 8);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2, 8);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1, 8);
      const float vn = (s_v[local_t * V + v_base + v_local] - sum) * s_beta[local_t];
#pragma unroll
      for (int i = 0; i < F4; ++i) {
        float4& s = st[0][i];
        s.x = fmaf(vn, k4[i].x, s.x); s.y = fmaf(vn, k4[i].y, s.y);
        s.z = fmaf(vn, k4[i].z, s.z); s.w = fmaf(vn, k4[i].w, s.w);
      }
    }
    if constexpr (!INPLACE) {
      if (write_boundary && global_t == bc - 1) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
          for (int i = 0; i < F4; ++i)
            store_vec(p_bnd_base + r * ROW_STEP * (DK / 4) + k_grp + KG * i, st[r][i]);
      }
    }
  };

  for (int t0 = 0; t0 < n_commit; t0 += CHUNK) {
    if (t0 > 0) {
      const int rem = n_commit - t0;
      const int len = rem < CHUNK ? rem : CHUNK;
      stage_chunk(t0, len);
      __syncthreads();
    }
    const int rem = n_commit - t0;
    const int len = rem < CHUNK ? rem : CHUNK;
    if (len == 4) {
#pragma unroll
      for (int lt = 0; lt < 4; ++lt) do_step(lt, t0 + lt);
    } else if (len == 6) {
#pragma unroll
      for (int lt = 0; lt < 6; ++lt) do_step(lt, t0 + lt);
    } else if (len == 8) {
#pragma unroll
      for (int lt = 0; lt < 8; ++lt) do_step(lt, t0 + lt);
    } else {
      for (int lt = 0; lt < len; ++lt) do_step(lt, t0 + lt);
    }
    if (t0 + CHUNK < n_commit || (FUSED_CONV && vtile == 0)) __syncthreads();
  }

  if (write_final) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int i = 0; i < F4; ++i)
        store_vec(p_dest_base + r * ROW_STEP * (DK / 4) + k_grp + KG * i, st[r][i]);
  }

  if constexpr (FUSED_CONV) {
    if (vtile == 0) {
      BF16* s_conv = reinterpret_cast<BF16*>(s_kk);
      scatter_head_conv_dk64(s_conv, table, row, h, heads, Q, final_slot, n_commit - 1,
                             slots, null_block_id);
      if constexpr (!INPLACE) {
        if (write_boundary) {
          __syncthreads();
          scatter_head_conv_dk64(s_conv, table, row, h, heads, Q, boundary_slot, bc - 1,
                                 slots, null_block_id);
        }
      }
    }
  }
}

template <int DK>
bool launch_fold_native_typed(const int64_t* layers, IndexArg source,
                              IndexArg lengths, IndexArg final_indices,
                              IndexArg boundary, IndexArg boundary_lengths,
                              int nlayers, int batch, int heads, int Q, int slots,
                              int null_block_id, bool has_align, int* precision_flags,
                              int value_dim, hggcStream_t stream) {
  if (!batch) return true;
  if constexpr (DK == 64 && !kNativeNumericalProtection) {
    if (value_dim == 128 && current_device_is_ppu15() &&
        batch <= 65535 && nlayers <= 65535) {
      const int64_t grid_heads = static_cast<int64_t>(heads) * batch * nlayers;
      // Pick VSPLIT for small grids to keep all 39 CUs saturated.
      const int vsplit = (grid_heads < 96 && heads * 4 <= 65535) ? 4
                       : (grid_heads < 192 && heads * 2 <= 65535) ? 2 : 1;
      if (heads * vsplit <= 65535) {
        const dim3 grid(heads * vsplit, batch, nlayers);
#define PLA_DK64N_CALL(INP, FC, VS, STCS) \
        fold_dk64_native<INP, FC, VS, STCS, true><<<grid, 256, 0, stream>>>( \
            layers, source, lengths, final_indices, boundary, boundary_lengths, \
            heads, Q, slots, null_block_id)
        if (!has_align) {
          if (vsplit == 4) PLA_DK64N_CALL(true, true, 4, true);
          else if (vsplit == 2) PLA_DK64N_CALL(true, true, 2, true);
          else PLA_DK64N_CALL(true, true, 1, true);
        } else {
          if (vsplit == 4) PLA_DK64N_CALL(false, true, 4, true);
          else if (vsplit == 2) PLA_DK64N_CALL(false, true, 2, true);
          else PLA_DK64N_CALL(false, true, 1, true);
        }
#undef PLA_DK64N_CALL
        return true;
      }
    }
  }
  constexpr int rows = 2;
  constexpr int threads = FoldTile<true, rows, DK>::threads;
  const int smem = Q * (2 * DK + STAGE_BV + 1) * sizeof(float);
#define PLA_NATIVE_FOLD_LAUNCH(GLOBAL_STORE, INPLACE)                          \
  do {                                                                        \
    if (smem > 48 * 1024)                                                      \
      hggcFuncSetAttribute(fold_kernel<true, rows, true, GLOBAL_STORE, INPLACE, float, false, DK>, \
                          hggcFuncAttributeMaxDynamicSharedMemorySize, smem);  \
    fold_kernel<true, rows, true, GLOBAL_STORE, INPLACE, float, false, DK>            \
        <<<dim3(value_dim / STAGE_BV, heads * nlayers, batch),                       \
           threads, smem, stream>>>(                                             \
        nullptr, nullptr, nullptr, nullptr, nullptr, source, lengths,          \
        boundary, boundary_lengths, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,              \
        heads, heads, value_dim, Q, null_block_id, true,                        \
        {layers, final_indices, slots, precision_flags});                      \
  } while (false)
  if (current_device_is_ppu15()) {
    if (has_align) PLA_NATIVE_FOLD_LAUNCH(true, false);
    else PLA_NATIVE_FOLD_LAUNCH(true, true);
    if constexpr (kNativeNumericalProtection) {
      const long tiles = (long)batch * heads * nlayers * (value_dim / STAGE_BV);
      if (has_align)
        fold_precise_native<false, DK><<<(tiles + 127) / 128, 128, 0, stream>>>(
            layers, source, lengths, final_indices, boundary, boundary_lengths,
            nlayers, batch, heads, Q, null_block_id, value_dim, precision_flags);
      else
        fold_precise_native<true, DK><<<(tiles + 127) / 128, 128, 0, stream>>>(
            layers, source, lengths, final_indices, boundary, boundary_lengths,
            nlayers, batch, heads, Q, null_block_id, value_dim, precision_flags);
    }
  } else PLA_NATIVE_FOLD_LAUNCH(false, false);
#undef PLA_NATIVE_FOLD_LAUNCH
  return false;
}
}  // namespace

bool launch_fold_native(const int64_t* layers, IndexArg source,
                        IndexArg lengths, IndexArg final_indices,
                        IndexArg boundary, IndexArg boundary_lengths,
                        int nlayers, int batch, int heads, int Q, int slots,
                        int null_block_id, bool has_align, int* precision_flags,
                        int key_dim, int value_dim, hggcStream_t stream) {
#define PLA_LAUNCH_FOLD_NATIVE_TYPED(KD)                                      \
  return launch_fold_native_typed<KD>(layers, source, lengths, final_indices, \
      boundary, boundary_lengths, nlayers, batch, heads, Q, slots,            \
      null_block_id, has_align, precision_flags, value_dim, stream)
  if (key_dim == 64) PLA_LAUNCH_FOLD_NATIVE_TYPED(64);
  else PLA_LAUNCH_FOLD_NATIVE_TYPED(128);
#undef PLA_LAUNCH_FOLD_NATIVE_TYPED
}

namespace {
__device__ __forceinline__ void copy_native_conv_vector(const BF16* src, BF16* dst) {
#ifdef __HGGC_ARCH__
  typedef unsigned int U4 __attribute__((ext_vector_type(4)));
  *(__attribute__((address_space(1))) U4*)dst =
      *(const __attribute__((address_space(1))) U4*)src;
#else
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

template <bool TILED>
__global__ void native_conv_scatter(const int64_t* layers, IndexArg lengths,
                                    IndexArg final_indices, IndexArg boundary,
                                    IndexArg boundary_lengths, int conv_channels, int Q,
                                    int slots, int null_block_id) {
  const int row = blockIdx.x, layer = blockIdx.y;
  const int count = index_at(lengths, row);
  if (count <= 0) return;
  const int64_t* table = layers + layer * kReplayColumns;
  BF16* dst = reinterpret_cast<BF16*>(table[kConv]);
  const BF16* src = reinterpret_cast<const BF16*>(table[kWindows]);
  const int final_slot = index_at(final_indices, row);
  const int boundary_slot = index_at(boundary, row);
  const int bc = index_at(boundary_lengths, row);
  const int dim = conv_channels;
  if constexpr (TILED) {
    const bool final_valid = final_slot > null_block_id && final_slot < slots;
    const bool boundary_valid = bc > 0 && boundary_slot > null_block_id &&
        boundary_slot < slots && !(bc == count && boundary_slot == final_slot);
    const long final_src = ((long)row * Q + count - 1) * dim * 3;
    const long boundary_src = ((long)row * Q + bc - 1) * dim * 3;
    const long final_dst = (long)final_slot * table[kConvSlot];
    const long boundary_dst = (long)boundary_slot * table[kConvSlot];
    const bool packed = table[kConvChannel] == 3 && table[kConvWindow] == 1 &&
        table[kConvSlot] % 8 == 0 && ((long)dim * 3) % 8 == 0 &&
        reinterpret_cast<uintptr_t>(src) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(dst) % 16 == 0;
    if (packed) {
      constexpr int vectors_per_tile = kConvBlock * kConvDPerThread * 3 / 8;
      const long first = (long)blockIdx.z * vectors_per_tile;
      for (int i = threadIdx.x; i < vectors_per_tile; i += kConvBlock) {
        const long offset = (first + i) * 8;
        if (offset >= (long)dim * 3) continue;
        if (boundary_valid)
          fold_st_cs_u4(reinterpret_cast<uint4*>(dst + boundary_dst + offset),
                        fold_ld_cg_u4(reinterpret_cast<const uint4*>(src + boundary_src + offset)));
        if (final_valid)
          fold_st_cs_u4(reinterpret_cast<uint4*>(dst + final_dst + offset),
                        fold_ld_cg_u4(reinterpret_cast<const uint4*>(src + final_src + offset)));
      }
      return;
    }
    const bool sd_packed = table[kConvChannel] == 1 &&
        table[kConvSlot] % 8 == 0 && table[kConvWindow] % 8 == 0 &&
        (dim % 8 == 0) &&
        reinterpret_cast<uintptr_t>(src) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(dst) % 16 == 0;
    if (sd_packed) {
      constexpr int kSubTile = kConvBlock;  // 256 channels per sub-tile -> 96 uint4
      constexpr int kTileSpan = kConvBlock * kConvDPerThread;  // matches grid.z
      __shared__ BF16 s_tile[kSubTile * 3];
      const int block_base = blockIdx.z * kTileSpan;
      const int64_t win_stride = table[kConvWindow];
      auto copy_sd_slot = [&](long s_off, long d_off) {
        for (int sub = 0; sub < kTileSpan; sub += kSubTile) {
          const int ch_base = block_base + sub;
          if (ch_base >= dim) break;
          const int tile_ch = min(kSubTile, dim - ch_base);
          const int tile_u4 = (tile_ch * 3) / 8;
          if (sub > 0) __syncthreads();
          for (int i = threadIdx.x; i < tile_u4; i += kConvBlock)
            reinterpret_cast<uint4*>(s_tile)[i] =
                fold_ld_cg_u4(reinterpret_cast<const uint4*>(src + s_off + (long)ch_base * 3 + i * 8));
          __syncthreads();
          const int u8_cnt = tile_ch / 8;
          const int total_out = u8_cnt * 3;
          for (int idx = threadIdx.x; idx < total_out; idx += kConvBlock) {
            const int w = idx / u8_cnt;
            const int u = idx - w * u8_cnt;
            uint16_t e[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
              e[j] = bf16_to_u16(s_tile[(u * 8 + j) * 3 + w]);
            const uint4 p = make_uint4(
                static_cast<uint32_t>(e[0]) | (static_cast<uint32_t>(e[1]) << 16),
                static_cast<uint32_t>(e[2]) | (static_cast<uint32_t>(e[3]) << 16),
                static_cast<uint32_t>(e[4]) | (static_cast<uint32_t>(e[5]) << 16),
                static_cast<uint32_t>(e[6]) | (static_cast<uint32_t>(e[7]) << 16));
            fold_st_cs_u4(
                reinterpret_cast<uint4*>(dst + d_off + (int64_t)w * win_stride + ch_base + u * 8), p);
          }
        }
      };
      if (boundary_valid) {
        copy_sd_slot(boundary_src, boundary_dst);
        if (final_valid) __syncthreads();
      }
      if (final_valid) copy_sd_slot(final_src, final_dst);
      return;
    }
    const int channel0 = blockIdx.z * (kConvBlock * kConvDPerThread) + threadIdx.x;
#pragma unroll
    for (int r = 0; r < kConvDPerThread; ++r) {
      const int channel = channel0 + r * kConvBlock;
      if (channel >= dim) break;
#pragma unroll
      for (int w = 0; w < 3; ++w) {
        const long offset = (long)channel * table[kConvChannel] + w * table[kConvWindow];
        if (boundary_valid)
          dst[boundary_dst + offset] = src[boundary_src + channel * 3 + w];
        if (final_valid)
          dst[final_dst + offset] = src[final_src + channel * 3 + w];
      }
    }
    return;
  }
  for (int i = blockIdx.z * blockDim.x + threadIdx.x; i < dim * 3;
       i += gridDim.z * blockDim.x) {
    const int channel = i / 3, w = i % 3;
    const long offset = (long)channel * table[kConvChannel] + w * table[kConvWindow];
    if (bc > 0 && boundary_slot > null_block_id && boundary_slot < slots &&
        !(bc == count && boundary_slot == final_slot))
      dst[(long)boundary_slot * table[kConvSlot] + offset] =
          src[((long)row * Q + bc - 1) * dim * 3 + i];
    if (final_slot > null_block_id && final_slot < slots)
      dst[(long)final_slot * table[kConvSlot] + offset] =
          src[((long)row * Q + count - 1) * dim * 3 + i];
  }
}
}
void launch_conv_native(const int64_t* layers, IndexArg lengths,
                        IndexArg final_indices, IndexArg boundary,
                        IndexArg boundary_lengths, int nlayers, int batch,
                        int heads, int Q, int slots, int null_block_id,
                        int key_dim, int value_dim, hggcStream_t stream) {
  if (!batch) return;
  const int conv_channels = heads * (2 * key_dim + value_dim);
  const int64_t gate = conv_packed_gate();
  if (gate >= 0 && (int64_t)batch * conv_channels * nlayers >= gate &&
      current_device_is_ppu15()) {
    const int tiles = (conv_channels + kConvBlock * kConvDPerThread - 1) /
                      (kConvBlock * kConvDPerThread);
    native_conv_scatter<true><<<dim3(batch, nlayers, tiles), kConvBlock, 0, stream>>>(
        layers, lengths, final_indices, boundary, boundary_lengths, conv_channels, Q, slots, null_block_id);
  } else {
    native_conv_scatter<false><<<dim3(batch, nlayers, (conv_channels * 3 + 255) / 256),
                                256, 0, stream>>>(layers, lengths, final_indices, boundary,
                                                  boundary_lengths, conv_channels, Q, slots, null_block_id);
  }
}

}  // namespace kda_mtp
}  // namespace pla
