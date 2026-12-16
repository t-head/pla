#include "gdn_mega_common.cuh"
#include "gdn_mega_fusion.h"
__device__ __forceinline__ float2 conv_pair_product(unsigned a, unsigned b) {
  __ppu_bfloat162_raw x, y;
  x.x = a & 65535u;
  x.y = a >> 16;
  y.x = b & 65535u;
  y.y = b >> 16;
  return PLA_BF1622FLOAT2(PLA_BF162_MUL(__ppu_bfloat162(x), __ppu_bfloat162(y)));
}
__device__ __forceinline__ unsigned
conv_pair_convolve(unsigned s0, unsigned s1, unsigned s2, unsigned x, uint4 w) {
  const auto p0 = conv_pair_product(s0, pack(lo(w.x), lo(w.z)));
  float a = __fadd_rn(0.0f, p0.x), b = __fadd_rn(0.0f, p0.y);
  const auto p1 = conv_pair_product(s1, pack(hi(w.x), hi(w.z)));
  a = __fadd_rn(a, p1.x);
  b = __fadd_rn(b, p1.y);
  const auto p2 = conv_pair_product(s2, pack(lo(w.y), lo(w.w)));
  a = __fadd_rn(a, p2.x);
  b = __fadd_rn(b, p2.y);
  const auto p3 = conv_pair_product(x, pack(hi(w.y), hi(w.w)));
  a = __fadd_rn(a, p3.x);
  b = __fadd_rn(b, p3.y);
  const __ppu_bfloat16_raw out0 =
      PLA_FLOAT2BF16_RN(__fmul_rn(a, __ppu_sgmdf(a)));
  const __ppu_bfloat16_raw out1 =
      PLA_FLOAT2BF16_RN(__fmul_rn(b, __ppu_sgmdf(b)));
  return pack(out0.x, out1.x);
}

struct VerifyConvFragment {
  uint2 output, next0, next1, next2;
  __device__ __forceinline__ void store(unsigned short *p) const {
    *reinterpret_cast<uint2 *>(p) = next0;
    *reinterpret_cast<uint2 *>(p + 4) = next1;
    *reinterpret_cast<uint2 *>(p + 8) = next2;
  }
};
__device__ __forceinline__ VerifyConvFragment verify_conv_window(uint2 a,
                                                                 uint2 b,
                                                                 uint2 c) {
  VerifyConvFragment r{};
  r.next0 = make_uint2(pack(lo(a.x), lo(b.x)), pack(lo(c.x), hi(a.x)));
  r.next1 = make_uint2(pack(hi(b.x), hi(c.x)), pack(lo(a.y), lo(b.y)));
  r.next2 = make_uint2(pack(lo(c.y), hi(a.y)), pack(hi(b.y), hi(c.y)));
  return r;
}
template <int I>
__device__ __forceinline__ uint2 verify_conv_tap(const unsigned short *raw,
                                                 int stride, uint2 h0, uint2 h1,
                                                 uint2 h2) {
  if constexpr (I == -3)
    return h0;
  else if constexpr (I == -2)
    return h1;
  else if constexpr (I == -1)
    return h2;
  else
    return *reinterpret_cast<const uint2 *>(raw + int64_t(I) * stride);
}
template <int TT>
__device__ __forceinline__ VerifyConvFragment
verify_conv_fragment(const unsigned short *raw, const unsigned short *state,
                     const unsigned short *weight, int stride) {
  uint2 h0 = make_uint2(0, 0), h1 = h0, h2 = h0;
  if constexpr (TT < 3) {
    const uint2 a = *reinterpret_cast<const uint2 *>(state);
    const uint2 b = *reinterpret_cast<const uint2 *>(state + 4);
    const uint2 c = *reinterpret_cast<const uint2 *>(state + 8);
    h0 = make_uint2(pack(lo(a.x), hi(a.y)), pack(lo(b.y), hi(c.x)));
    h1 = make_uint2(pack(hi(a.x), lo(b.x)), pack(hi(b.y), lo(c.y)));
    h2 = make_uint2(pack(lo(a.y), hi(b.x)), pack(lo(c.x), hi(c.y)));
  }
  const uint2 a = verify_conv_tap<TT - 3>(raw, stride, h0, h1, h2),
              b = verify_conv_tap<TT - 2>(raw, stride, h0, h1, h2);
  const uint2 c = verify_conv_tap<TT - 1>(raw, stride, h0, h1, h2),
              d = verify_conv_tap<TT>(raw, stride, h0, h1, h2);
  const uint4 w0 = *reinterpret_cast<const uint4 *>(weight),
              w1 = *reinterpret_cast<const uint4 *>(weight + 8);

  const unsigned y0 = conv_pair_convolve(a.x, b.x, c.x, d.x, w0);
  const unsigned y1 = conv_pair_convolve(a.y, b.y, c.y, d.y, w1);
  auto r = verify_conv_window(b, c, d);
  r.output = make_uint2(y0, y1);
  return r;
}

// Four-channel owners publish each physical sliding-window element once.
__device__ __forceinline__ unsigned window_component(uint2 value, int channel) {
  return channel == 0   ? lo(value.x)
         : channel == 1 ? hi(value.x)
         : channel == 2 ? lo(value.y)
                        : hi(value.y);
}
template <int TK>
__device__ __forceinline__ void
store_dedup_window(const unsigned short *raw, const unsigned short *state,
                   unsigned short *windows, int dim, int width) {
  const uint2 a = *reinterpret_cast<const uint2 *>(state);
  const uint2 b = *reinterpret_cast<const uint2 *>(state + 4);
  const uint2 c = *reinterpret_cast<const uint2 *>(state + 8);
  uint2 taps[TK + 2];
  taps[0] = make_uint2(pack(hi(a.x), lo(b.x)), pack(hi(b.y), lo(c.y)));
  taps[1] = make_uint2(pack(lo(a.y), hi(b.x)), pack(lo(c.x), hi(c.y)));
#pragma unroll
  for (int t = 0; t < TK; ++t)
    taps[t + 2] = *reinterpret_cast<const uint2 *>(raw + int64_t(t) * dim);
  if (width == TK + 2) {
// The four-channel strip starts on an eight-byte boundary, including
// odd window widths. Pack across channel boundaries for vector stores.
#pragma unroll
    for (int word = 0; word < TK + 2; ++word) {
      const unsigned x0 = window_component(taps[(word * 4 + 0) % (TK + 2)],
                                           (word * 4 + 0) / (TK + 2));
      const unsigned x1 = window_component(taps[(word * 4 + 1) % (TK + 2)],
                                           (word * 4 + 1) / (TK + 2));
      const unsigned x2 = window_component(taps[(word * 4 + 2) % (TK + 2)],
                                           (word * 4 + 2) / (TK + 2));
      const unsigned x3 = window_component(taps[(word * 4 + 3) % (TK + 2)],
                                           (word * 4 + 3) / (TK + 2));
      reinterpret_cast<uint2 *>(windows)[word] =
          make_uint2(pack(x0, x1), pack(x2, x3));
    }
  } else {
// Larger snapshot capacities retain their unwritten physical tail.
#pragma unroll
    for (int channel = 0; channel < 4; ++channel) {
#pragma unroll
      for (int t = 0; t < TK + 2; ++t)
        windows[channel * width + t] = window_component(taps[t], channel);
    }
  }
}

/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include <hggc_bf16.h>
#include <hggc_fp16.h>
#include <hggc_runtime.h>
#include <stdexcept>
#include <type_traits>

#include "k_last_shared_layout.h"
#include "pla_device_helpers.cuh"

// Pair-row recurrence uses native FP32 state and BF16 FIR activations.
__device__ __forceinline__ float4 load_state4(const float *ptr) {
  return *reinterpret_cast<const float4 *>(ptr);
}

template <int N, int I = 0, typename F>
__device__ __forceinline__ void static_rows(F fn) {
  if constexpr (I < N) {
    fn(std::integral_constant<int, I>{});
    static_rows<N, I + 1>(fn);
  }
}

template <int TK, int WARP_NUM, int BV>
__device__ __forceinline__ void gdn_mega_fusion_verify_body(
    const float *__restrict__ A_log, const __ppu_bfloat16 *__restrict__ a,
    const __ppu_bfloat16 *__restrict__ dt_bias,
    const __ppu_bfloat16 *__restrict__ q, const __ppu_bfloat16 *__restrict__ b,
    __ppu_bfloat16 *__restrict__ o, const float *__restrict__ h0_source,
    const int32_t *__restrict__ cu_seqlens,
    float *__restrict__ intermediate_states_buffer,
    const int32_t *__restrict__ h0_indices,
    const int32_t *__restrict__ intermediate_state_indices, int cache_steps,
    int H, int HV, unsigned ratio_shift, const unsigned short *conv_state,
    const unsigned short *conv_weights, unsigned short *conv_windows,
    int pool_size, int snapshot_pool, unsigned conv_ratio, bool compact_rows,
    bool dedup_windows) {
  using scalar_t = __ppu_bfloat16;
  using state_t = float;
  constexpr int K = 128, V = 128, T = TK, T_max = TK;
  constexpr float scale = 0.08838834764831845f;
  constexpr float softplus_beta_or_lower_bound = 1.0f;
  constexpr float softplus_threshold = 20.0f;
  constexpr int V_ITERS = BV / WARP_NUM;
  static_assert(V_ITERS % 2 == 0);
  const int stride_a = HV, stride_b = HV;
  const int64_t h0_slot_stride = int64_t(HV) * 16384;
  const int i_n = blockIdx.z;
  const int i_h = conv_ratio == 3    ? int(unsigned(blockIdx.y) / 3u)
                  : ratio_shift < 32 ? int(blockIdx.y >> ratio_shift)
                                     : int(unsigned(blockIdx.y) / conv_ratio);
  const int hv_base = blockIdx.y, v_base = blockIdx.x * BV;
  int meta_bos = cu_seqlens[i_n], meta_eos = cu_seqlens[i_n + 1];
  int meta_slot = h0_indices[i_n], meta_row = intermediate_state_indices[i_n];
  unsigned meta_A = 0, meta_dt = 0;
  if (threadIdx.y == WARP_NUM - 1) {
    meta_A = *reinterpret_cast<const unsigned *>(A_log + hv_base);
    meta_dt = *reinterpret_cast<const unsigned short *>(dt_bias + hv_base);
    asm volatile("" ::"r"(meta_bos), "r"(meta_eos), "r"(meta_slot),
                 "r"(meta_row), "r"(meta_A), "r"(meta_dt));
  }
  asm volatile("" ::"r"(meta_bos), "r"(meta_eos), "r"(meta_slot),
               "r"(meta_row));
  const int bos = meta_bos, eos = meta_eos, h0_idx = meta_slot;
  if (!gdn_mega_valid_window<TK>(i_n, int(gridDim.z), bos, eos, h0_idx,
                                 compact_rows)) {
    __trap();
    return;
  }
  if (bos == eos)
    return;
  const int warp_id = __shfl_sync(0xffffffff, threadIdx.y, 0);
  const int lane_id = threadIdx.x, tid = warp_id * 32 + lane_id,
            k_idx = lane_id * 4;
  if (h0_idx == -1) {
#pragma unroll
    for (int t = 0; t < T; ++t)
      if (tid < BV)
        o[(bos + t) * HV * 128 + hv_base * 128 + v_base + tid] = scalar_t(0.0f);
    return;
  }
  const int cache_idx = meta_row;
  if (h0_idx >= pool_size || cache_idx < 0 || cache_idx >= snapshot_pool) {
    __trap();
    return;
  }
  const int conv_dim = (2 * H + HV) * 128;
  const auto *raw_input =
      reinterpret_cast<const unsigned short *>(q) + int64_t(bos) * conv_dim;
  const auto *conv_slot = conv_state + int64_t(h0_idx) * conv_dim * 3;
  auto *window_slot =
      conv_windows + int64_t(cache_idx) * conv_dim *
                         (dedup_windows ? cache_steps + 2 : cache_steps * 3);
  const bool snapshot_qk_owner =
      blockIdx.x == 0 && hv_base == i_h * int(conv_ratio);
  extern __shared__ __align__(16) unsigned char smem_bytes[];
  const pla::KLastSharedLayout layout(0, K, WARP_NUM, BV, 1,
                                      false, true, T_max, sizeof(scalar_t));
  scalar_t *smem_v_mtp =
      reinterpret_cast<scalar_t *>(smem_bytes + layout.v_mtp);
  float *smem_q_mtp = reinterpret_cast<float *>(smem_bytes + layout.q_mtp);
  float *smem_k_mtp = reinterpret_cast<float *>(smem_bytes + layout.k_mtp);
  float *smem_qk_mtp = reinterpret_cast<float *>(smem_bytes + layout.q_raw);
  float *smem_beta_mtp =
      reinterpret_cast<float *>(smem_bytes + layout.beta_mtp);
  float *smem_bg_mtp = reinterpret_cast<float *>(smem_bytes + layout.bg_mtp);
  const float *h0_cta_base = h0_source + int64_t(h0_idx) * h0_slot_stride +
                             hv_base * 16384 + v_base * 128 + k_idx;
  {
    const int pair_key = (lane_id & 15) * 4;
    static_assert(V_ITERS % 2 == 0);


    // A single warp owns every token of each V channel tile. It writes all
    // intermediate windows; persistent convolution state stays read-only.
    if (warp_id == (WARP_NUM > TK + 1 ? TK : 2) && lane_id < BV / 4) {
      const int channel = 2 * H * 128 + hv_base * 128 + v_base + lane_id * 4;
      static_rows<TK>([&](auto step) {
        constexpr int tt = decltype(step)::value;
        auto fragment = verify_conv_fragment<tt>(
            raw_input + channel, conv_slot + channel * 3,
            conv_weights + channel * 4, conv_dim);
        *reinterpret_cast<uint2 *>(smem_v_mtp + tt * BV + lane_id * 4) =
            fragment.output;
        if (!dedup_windows)
          fragment.store(window_slot + int64_t(tt) * conv_dim * 3 +
                         channel * 3);
      });
      if (dedup_windows)
        store_dedup_window<TK>(raw_input + channel, conv_slot + channel * 3,
                               window_slot +
                                   int64_t(channel) * (cache_steps + 2),
                               conv_dim, cache_steps + 2);
    }

    // Gates and normalized Q/K are produced once per timestep.
    {

      // The last warp prepares each timestep gate once.
      auto prepare_gate = [&](int tt) {
        int tt_idx = bos + tt;
#pragma unroll
        for (int hv_step = 0; hv_step < 1; ++hv_step) {
          int i_hv = hv_base + hv_step;
          {
            {
              float b_A_log = (__uint_as_float(meta_A));
              float b_val = static_cast<float>(b[tt_idx * stride_b + i_hv]);
              smem_beta_mtp[tt * 1 + hv_step] = __ppu_sgmdf(b_val);
              float a_val = static_cast<float>(a[tt_idx * stride_a + i_hv]);
              float dt_val = (__uint_as_float(meta_dt << 16));
              smem_bg_mtp[tt * 1 + hv_step] = compute_bg<false>(
                  a_val, dt_val, b_A_log, softplus_beta_or_lower_bound,
                  softplus_threshold);
            }
          }
        }
      };
      {
        if (warp_id == WARP_NUM - 1)
          for (int tt = lane_id; tt < T; tt += 32)
            prepare_gate(tt);
      }

      if (snapshot_qk_owner && dedup_windows && warp_id == 0) {
        const int q_channel = i_h * 128 + k_idx;
        const int k_channel = H * 128 + i_h * 128 + k_idx;
        store_dedup_window<TK>(raw_input + q_channel, conv_slot + q_channel * 3,
                               window_slot +
                                   int64_t(q_channel) * (cache_steps + 2),
                               conv_dim, cache_steps + 2);
        store_dedup_window<TK>(raw_input + k_channel, conv_slot + k_channel * 3,
                               window_slot +
                                   int64_t(k_channel) * (cache_steps + 2),
                               conv_dim, cache_steps + 2);
      }
      // Each timestep warp normalizes its convolution results.
      static_rows<TK>([&](auto step) {
        constexpr int tt = decltype(step)::value;
        if (warp_id != tt % WARP_NUM)
          return;

        const int q_channel = i_h * 128 + k_idx,
                  k_channel = H * 128 + i_h * 128 + k_idx;
        auto q_fragment = verify_conv_fragment<tt>(
            raw_input + q_channel, conv_slot + q_channel * 3,
            conv_weights + q_channel * 4, conv_dim);
        auto k_fragment = verify_conv_fragment<tt>(
            raw_input + k_channel, conv_slot + k_channel * 3,
            conv_weights + k_channel * 4, conv_dim);
        if (snapshot_qk_owner && !dedup_windows) {
          q_fragment.store(window_slot + int64_t(tt) * conv_dim * 3 +
                           q_channel * 3);
          k_fragment.store(window_slot + int64_t(tt) * conv_dim * 3 +
                           k_channel * 3);
        }

        uint2 q_raw = q_fragment.output, k_raw = k_fragment.output;
        float2 q01 = TypeConverter<scalar_t>::convert(q_raw.x);
        float2 q23 = TypeConverter<scalar_t>::convert(q_raw.y);
        float2 k01 = TypeConverter<scalar_t>::convert(k_raw.x);
        float2 k23 = TypeConverter<scalar_t>::convert(k_raw.y);
        {
          float q_sq =
              q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y;
          float k_sq =
              k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
          for (int offset = 16; offset > 0; offset /= 2) {
            {
              q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
              k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
            }
          }

          float q_norm = rsqrtf(q_sq + 1e-6f) * scale;
          float k_norm = rsqrtf(k_sq + 1e-6f);
          q01.x *= q_norm;
          q01.y *= q_norm;
          q23.x *= q_norm;
          q23.y *= q_norm;
          k01.x *= k_norm;
          k01.y *= k_norm;
          k23.x *= k_norm;
          k23.y *= k_norm;
        }
        *reinterpret_cast<float4 *>(smem_q_mtp + tt * 128 + k_idx) =
            make_float4(q01.x, q01.y, q23.x, q23.y);
        *reinterpret_cast<float4 *>(smem_k_mtp + tt * 128 + k_idx) =
            make_float4(k01.x, k01.y, k23.x, k23.y);
        {
          float qk =
              q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
#pragma unroll
          for (int offset = 16; offset > 0; offset /= 2)
            qk += __shfl_down_sync(0xffffffff, qk, offset);
          if (lane_id == 0)
            smem_qk_mtp[tt] = qk;
        }
      });
      __syncthreads();
    }



#pragma unroll
    for (int hv_step = 0; hv_step < 1; ++hv_step) {
      int i_hv = hv_base + hv_step;

      float4 h_vals[V_ITERS];
      static_rows<V_ITERS>([&](auto row) {
        const int v_i = row;
        {
          constexpr int plane = decltype(row)::value;
          const int pair_row =
              warp_id + ((lane_id >> 4) + 2 * (plane / 2)) * WARP_NUM;
          const int kk = pair_key + (plane % 2) * 64;
                      h_vals[plane] =
                load_state4(h0_cta_base - k_idx + pair_row * 128 + kk);

        }
      });

      for (int t = 0; t < T; ++t) {
        float mtp_output_lane = 0.0f;
        int t_idx = bos + t;

        float *step_state_buf = intermediate_states_buffer;
        const int64_t step_state_slot = int64_t(cache_idx) * cache_steps + t;
        const int64_t step_state_slot_stride = int64_t(HV) * 16384;

        // --- Read precomputed normalized q,k from shared (computed once in
        // prologue) ---

        // --- Read precomputed beta, bg from shared (computed once in prologue)
        // ---
        float b_beta = smem_beta_mtp[t * 1 + hv_step];
        float mtp_kq = 0.0f;
        mtp_kq = smem_qk_mtp[t];
        float bg_sc;
        {
          bg_sc = smem_bg_mtp[t * 1 + hv_step];
        }

        // --- V is preloaded into smem_v_mtp in prologue; read from smem in v_i
        // loop ---

        // --- Process all V-tiles for this timestep ---
        {
          float4 cached_q_low, cached_q_high, cached_k_low, cached_k_high;
          if constexpr (WARP_NUM == 8) {
            cached_q_low = *reinterpret_cast<const float4 *>(
                smem_q_mtp + t * 128 + pair_key);
            cached_q_high = *reinterpret_cast<const float4 *>(
                smem_q_mtp + t * 128 + pair_key + 64);
            cached_k_low = *reinterpret_cast<const float4 *>(
                smem_k_mtp + t * 128 + pair_key);
            cached_k_high = *reinterpret_cast<const float4 *>(
                smem_k_mtp + t * 128 + pair_key + 64);
          }
          static_rows<V_ITERS / 2>([&](auto pair) {
            const int pair_row =
                warp_id + ((lane_id >> 4) + 2 * pair) * WARP_NUM;
            const int pair_v = v_base + pair_row;
            float4 h_low = h_vals[2 * pair];
            float4 h_high = h_vals[2 * pair + 1];
            {
              h_low.x *= bg_sc;
              h_low.y *= bg_sc;
              h_low.z *= bg_sc;
              h_low.w *= bg_sc;
              h_high.x *= bg_sc;
              h_high.y *= bg_sc;
              h_high.z *= bg_sc;
              h_high.w *= bg_sc;
            }
            const float v_val =
                static_cast<float>(smem_v_mtp[t * BV + pair_row]);
            float mtp_p;
            float v_delta = 0.0f;
            const float4 k_low = WARP_NUM == 8
                                     ? cached_k_low
                                     : *reinterpret_cast<const float4 *>(
                                           smem_k_mtp + t * 128 + pair_key);
            {
              const float4 q_low = WARP_NUM == 8
                                       ? cached_q_low
                                       : *reinterpret_cast<const float4 *>(
                                             smem_q_mtp + t * 128 + pair_key);
              mtp_p = h_low.x * q_low.x + h_low.y * q_low.y +
                      h_low.z * q_low.z + h_low.w * q_low.w;
              v_delta += h_low.x * k_low.x;
              v_delta += h_low.y * k_low.y;
              v_delta += h_low.z * k_low.z;
              v_delta += h_low.w * k_low.w;
            }
            const float4 k_high =
                WARP_NUM == 8 ? cached_k_high
                         : *reinterpret_cast<const float4 *>(
                               smem_k_mtp + t * 128 + pair_key + 64);
            {
              const float4 q_high =
                  WARP_NUM == 8 ? cached_q_high
                           : *reinterpret_cast<const float4 *>(
                                 smem_q_mtp + t * 128 + pair_key + 64);
              const float p_high = h_high.x * q_high.x + h_high.y * q_high.y +
                                   h_high.z * q_high.z + h_high.w * q_high.w;
              float delta_high = 0.0f;
              delta_high += h_high.x * k_high.x;
              delta_high += h_high.y * k_high.y;
              delta_high += h_high.z * k_high.z;
              delta_high += h_high.w * k_high.w;
              // Match the original warp's XOR16 first stage:
              // independent four-term partials, one rounded add.
              mtp_p = __fadd_rn(mtp_p, p_high);
              v_delta = __fadd_rn(v_delta, delta_high);
            }
#pragma unroll
            for (int offset = 8; offset > 0; offset /= 2) {
              v_delta += __shfl_xor_sync(0xffffffff, v_delta, offset, 16);
              mtp_p += __shfl_xor_sync(0xffffffff, mtp_p, offset, 16);
            }
            const float v_new = (v_val - v_delta) * b_beta;
            h_low.x += k_low.x * v_new;
            h_low.y += k_low.y * v_new;
            h_low.z += k_low.z * v_new;
            h_low.w += k_low.w * v_new;
            h_high.x += k_high.x * v_new;
            h_high.y += k_high.y * v_new;
            h_high.z += k_high.z * v_new;
            h_high.w += k_high.w * v_new;
            if (step_state_buf != nullptr) {
              const int64_t cache_offset =
                  step_state_slot * step_state_slot_stride + i_hv * 16384;
              state_t *snapshot =
                  step_state_buf + cache_offset + pair_v * 128 + pair_key;
              {
                __stcg(reinterpret_cast<float4 *>(snapshot), h_low);
                __stcg(reinterpret_cast<float4 *>(snapshot + 64), h_high);
              }
            }
            const float o_val = mtp_p + v_new * mtp_kq;
            mtp_output_lane = (lane_id & 15) == pair ? o_val : mtp_output_lane;
            h_vals[2 * pair] = h_low;
            h_vals[2 * pair + 1] = h_high;
          });
        }
        {
          const int row_lane = lane_id & 15;
          if (row_lane < V_ITERS / 2)
            o[t_idx * HV * 128 + i_hv * 128 + v_base + warp_id +
              ((lane_id >> 4) + 2 * row_lane) * WARP_NUM] =
                PLA_FLOAT2BF16_RN(mtp_output_lane);
        }
      }
    }
  }
  /* No outstanding async group in fused chain specialization. */
}

#include <hggc_bf16.h>
#include <hggc_runtime.h>
using BF16 = __ppu_bfloat16;
template <int TK, int WN, int BV>
__device__ __forceinline__ void
work(uint64_t control, int snapshot_pool, const BF16 *__restrict__ raw,
     const float *__restrict__ A, const BF16 *__restrict__ dt,
     const BF16 *__restrict__ a, const BF16 *__restrict__ b,
     const unsigned short *__restrict__ weights, const int32_t *__restrict__ cu,
     const int32_t *__restrict__ slots, const int32_t *__restrict__ rows,
     const float *__restrict__ state, const unsigned short *__restrict__ conv,
     float *__restrict__ snapshots, unsigned short *__restrict__ windows,
     BF16 *__restrict__ out) {
  const int H = control & 511, HV = (control >> 9) & 511,
            pool = (control >> 18) & 65535, steps = (control >> 34) & 255;
  const unsigned encoded = (control >> 42) & 15,
                 shift = encoded == 15 ? 255 : encoded,
                 ratio = (control >> 46) & 511;
  gdn_mega_fusion_verify_body<TK, WN, BV>(
      A, a, dt, raw, b, out, state, cu, snapshots, slots, rows, steps, H, HV,
      shift, conv, weights, windows, pool, snapshot_pool, ratio,
      (control >> 55) & 1, (control >> 56) & 1);
}
template <typename T>
__device__ __forceinline__ T *relative_pointer(const BF16 *raw,
                                               int32_t offset) {
  const uint64_t address =
      __cvta_generic_to_global(raw) + uint64_t(int64_t(offset));
  return reinterpret_cast<T *>(__cvta_global_to_generic(address));
}
template <int TK, int WN, int BV>
__global__ void gdn_mega_fusion_verify_relative_kernel(
    uint64_t control, int snapshot_pool, const float *__restrict__ A,
    const BF16 *__restrict__ dt, const int32_t *__restrict__ cu,
    const int32_t *__restrict__ slots, const int32_t *__restrict__ rows,
    const BF16 *__restrict__ raw, const float *__restrict__ state,
    float *__restrict__ snapshots, unsigned short *__restrict__ windows,
    int32_t oa, int32_t ob, int32_t ow, int32_t oc, int32_t oo) {
  work<TK, WN, BV>(
      control, snapshot_pool, raw, A, dt, relative_pointer<const BF16>(raw, oa),
      relative_pointer<const BF16>(raw, ob),
      relative_pointer<const unsigned short>(raw, ow), cu, slots, rows, state,
      relative_pointer<const unsigned short>(raw, oc), snapshots, windows,
      relative_pointer<BF16>(raw, oo));
}
template <int TK, int WN, int BV>
__global__ void gdn_mega_fusion_verify_wide_kernel(
    uint64_t control, int snapshot_pool, const BF16 *__restrict__ raw,
    const float *__restrict__ A, const BF16 *__restrict__ dt,
    const BF16 *__restrict__ a, const BF16 *__restrict__ b,
    const unsigned short *__restrict__ weights, const int32_t *__restrict__ cu,
    const int32_t *__restrict__ slots, const int32_t *__restrict__ rows,
    const float *__restrict__ state, const unsigned short *__restrict__ conv,
    float *__restrict__ snapshots, unsigned short *__restrict__ windows,
    BF16 *__restrict__ out) {
  work<TK, WN, BV>(control, snapshot_pool, raw, A, dt, a, b, weights,
                             cu, slots, rows, state, conv, snapshots, windows,
                             out);
}
template <int TK, int WN, int BV>
void launch(GdnMegaVerifyArgs x, bool compact, hggcStream_t stream) {
  const unsigned ratio = x.HV / x.H,
                 shift = (ratio && !(ratio & (ratio - 1)))
                             ? unsigned(__builtin_ctz(ratio))
                             : 15u;
  const uint64_t control = uint64_t(x.H) | (uint64_t(x.HV) << 9) |
                           (uint64_t(x.pool) << 18) |
                           (uint64_t(x.steps) << 34) | (uint64_t(shift) << 42) |
                           (uint64_t(ratio) << 46) | (uint64_t(compact) << 55) |
                           (uint64_t(x.dedup_windows) << 56);
  constexpr pla::KLastSharedLayout layout(0, 128, WN, BV, 1,
                                          false, true, TK, 2);
  const dim3 grid(128 / BV, x.HV, x.B), block(32, WN);
  if (x.compressed) {
    gdn_mega_fusion_verify_relative_kernel<TK, WN, BV>
        <<<grid, block, layout.total_bytes, stream>>>(
            control, x.snapshot_pool, static_cast<const float *>(x.A),
            static_cast<const BF16 *>(x.dt), x.cu, x.slots, x.rows,
            static_cast<const BF16 *>(x.raw),
            static_cast<const float *>(x.state),
            static_cast<float *>(x.snapshots),
            static_cast<unsigned short *>(x.windows), x.offsets[0],
            x.offsets[1], x.offsets[2], x.offsets[3], x.offsets[4]);
  } else {
    gdn_mega_fusion_verify_wide_kernel<TK, WN, BV>
        <<<grid, block, layout.total_bytes, stream>>>(
            control, x.snapshot_pool, static_cast<const BF16 *>(x.raw),
            static_cast<const float *>(x.A), static_cast<const BF16 *>(x.dt),
            static_cast<const BF16 *>(x.a), static_cast<const BF16 *>(x.b),
            static_cast<const unsigned short *>(x.weights), x.cu, x.slots,
            x.rows, static_cast<const float *>(x.state),
            static_cast<const unsigned short *>(x.conv),
            static_cast<float *>(x.snapshots),
            static_cast<unsigned short *>(x.windows),
            static_cast<BF16 *>(x.out));
  }
}
template <int Steps>
void launch_verify_tile(GdnMegaVerifyArgs args, GdnMegaVerifyTile tile, bool compact,
                        hggcStream_t stream) {
  switch (tile) {
  case GdnMegaVerifyTile::Narrow: launch<Steps, 4, 8>(args, compact, stream); break;
  case GdnMegaVerifyTile::Regular: launch<Steps, 8, 32>(args, compact, stream); break;
  case GdnMegaVerifyTile::Wide: launch<Steps, 8, 64>(args, compact, stream); break;
  }
}

extern "C" void gdn_mega_fusion_verify_launch(GdnMegaVerifyArgs args,
                                              GdnMegaVerifyTile tile, bool compact,
                                              void *raw_stream) {
  const auto stream = reinterpret_cast<hggcStream_t>(raw_stream);
  switch (args.T) {
  case 3:
    launch_verify_tile<3>(args, tile, compact, stream);
    break;
  case 4:
    launch_verify_tile<4>(args, tile, compact, stream);
    break;
  case 5:
    launch_verify_tile<5>(args, tile, compact, stream);
    break;
  default:
    throw std::invalid_argument("Uniform T3/4/5 required");
  }
  const auto error = hggcGetLastError();
  if (error != hggcSuccess)
    throw std::runtime_error(hggcGetErrorString(error));
}
