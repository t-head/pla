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

#pragma once
#include "pla_sdk_builtins.h"

#include <hggc_runtime.h>
#include <hggc_fp16.h>
#include <hggc_bf16.h>
#include <stdexcept>
#include <type_traits>

#include "../../pla_device_helpers.cuh"
#include "k_last_shared_layout.h"

// Fast-decode (T=1) pipeline structure:
//   * State staging: per-warp cp.async rolling pipeline (every warp
//     prefetches its OWN staging rows smem_h[warp_id*128 + k_idx] and
//     refills stage (task+SN) right after consuming the task).
//   * The prologue is barrier-free on the GDN path: beta/bg are recomputed
//     per warp into registers (L2/LLC hits), and warp0 alone normalizes q/k
//     into smem — the (WN-1) sibling copies of the l2norm chain were pure
//     issue-bandwidth waste once the kernel turned out to be
//     instruction-budget bound (453M warp instructions / (39 CU x 5.58
//     inst/cycle) == the measured 2.08M cycles; DRAM 85% just rides along).
//     warp0's q/k publication is ordered by the task-0 barrier everyone
//     hits anyway behind the first state wait.
//   * The tiny V tile rides the state cp.async pipeline inside group 0
//     (issued by every warp's lanes into its OWN group, so no cross-warp
//     publication is needed at all).
//   * Issue-budget discipline (Candidate D): per-warp base pointers with
//     fully-unrolled constant offsets (no per-task v.madl/v.madw address
//     MADs), butterfly (XOR) warp reductions (no re-broadcast shuffle),
//     and a full-prefetch specialization (TOTAL_TASKS <= STAGE_NUM, e.g.
//     {32,4,8}/{64,8,8}) that drops the empty commit_group churn and waits
//     exactly on group (task_idx).
//   * KDA keeps its per-K bg vector in smem (published by the same task-0
//     barrier) and, when STAGE data is AIU-bulked (macro undefined), the
//     warp0 bulk + deferred barrier path is preserved.
#define PLA_KLAST_STATE_CPASYNC 1


// dt_bias is read as fp32 only on the KDA MTP-verify path: there the per-K decay
// is recomputed for every draft token, so rounding dt_bias to the activation dtype
// compounds through the recurrence. Pure decode evaluates the gate once, so it
// keeps dt_bias at scalar_t -- which also halves that load. GDN is scalar_t
// throughout, where dt_bias is one scalar per head. Deriving the type here rather
// than adding a template parameter leaves the instantiation count unchanged.
template <bool IS_KDA, bool MTP_VERIFY, typename scalar_t>
using dt_bias_t = std::conditional_t<IS_KDA && MTP_VERIFY, float, scalar_t>;

// State is stored natively as FP32/BF16; the recurrence is always computed in FP32 registers.
template <typename state_t>
__device__ __forceinline__ float4 k_last_load_state4(const state_t* ptr) {
    if constexpr (std::is_same_v<state_t, float>) {
        return *reinterpret_cast<const float4*>(ptr);
    } else {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        float2 lo = TypeConverter<state_t>::convert(raw.x);
        float2 hi = TypeConverter<state_t>::convert(raw.y);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    }
}

template <typename state_t>
__device__ __forceinline__ void k_last_store_state4(state_t* ptr, float4 value) {
    if constexpr (std::is_same_v<state_t, float>) {
#ifdef __HGGC_ARCH__
        *(Global v4float*)ptr = *reinterpret_cast<v4float*>(&value);
#else
        *reinterpret_cast<float4*>(ptr) = value;
#endif
    } else {
        __ppu_bfloat162 lo = PLA_FLOAT22BF162_RN(make_float2(value.x, value.y));
        __ppu_bfloat162 hi = PLA_FLOAT22BF162_RN(make_float2(value.z, value.w));
        uint2 packed = make_uint2(*reinterpret_cast<uint32_t*>(&lo),
                                 *reinterpret_cast<uint32_t*>(&hi));
#ifdef __HGGC_ARCH__
        *(Global v2uint*)ptr = *reinterpret_cast<v2uint*>(&packed);
#else
        *reinterpret_cast<uint2*>(ptr) = packed;
#endif
    }
}

template <typename state_t>
__device__ __forceinline__ void k_last_prefetch_state4(
    uint32_t dst, const state_t* src, bool pred) {
    if constexpr (std::is_same_v<state_t, float>) {
        asm volatile(
            "{\n .reg .pred p;\n ppu.cmpp.ne.b32 p, %0, 0;\n"
            " @p ppu.cp.async.cg.shared.global [%1], [%2], 16;\n}\n"
            :: "r"((int)pred), "r"(dst), "l"(src));
    } else {
        // Each lane moves 4 BF16 values on its own, avoiding cross-lane async read dependencies.
        asm volatile(
            "{\n .reg .pred p;\n ppu.cmpp.ne.b32 p, %0, 0;\n"
            " @p ppu.cp.async.ca.shared.global [%1], [%2], 8;\n}\n"
            :: "r"((int)pred), "r"(dst), "l"(src));
    }
}

template <typename alog_t, typename scalar_t, int WARP_NUM, int BV, int HV_PER_CTA, int STAGE_NUM, bool IS_KDA, bool USE_LOWER_BOUND, bool MTP_VERIFY, bool use_initial_state=true, typename state_t=float, bool GDN_CHAIN_16=false>
__global__ void fused_sigmoid_gating_delta_kernel(
    const alog_t* __restrict__ A_log,
    const scalar_t* __restrict__ a,
    const dt_bias_t<IS_KDA, MTP_VERIFY, scalar_t>* __restrict__ dt_bias,
    const float softplus_beta_or_lower_bound,
    const float softplus_threshold,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const scalar_t* __restrict__ b,
    scalar_t* __restrict__ o,
    state_t* __restrict__ h0_source,
    const int32_t* __restrict__ cu_seqlens,
    state_t* __restrict__ intermediate_states_buffer,
    const int32_t* __restrict__ h0_indices,
    const int32_t* __restrict__ intermediate_state_indices,
    const int cache_steps,
    const int64_t* __restrict__ retrieve_parent_token_ptr,
    const int stride_retrieve_parent_token_seq,
    const int stride_retrieve_parent_token_token,
    const float scale,
    const int T_max,
    const int stride_a, const int stride_q, const int stride_k, const int stride_v, const int stride_b,
    const int64_t h0_slot_stride,
    const int B, const int H, const int HV, const int K, const int V,
    const bool cache_intermediate_states,
    const bool has_eagle_tree,
    const bool use_qk_l2norm,
    const bool disable_state_update,
    // vLLM spec decode passes a 2D [N, S] slot table through h0_indices, whose
    // row stride is stride_h0_indices_seq (0 selects the 1D sglang layout);
    // num_accepted_tokens then picks the starting column for each request.
    const int32_t* __restrict__ num_accepted_tokens,
    const int stride_h0_indices_seq,
    // The two frameworks disagree on which slot id means "invalid": sglang's
    // MambaPool allocates an extra scratch row so slot 0 is valid and -1 is the
    // pad id, while vLLM's BlockPool reserves block 0 as null_block.
    const bool is_sglang)
{
    constexpr int V_ITERS = BV / WARP_NUM;
    constexpr int TOTAL_TASKS = HV_PER_CTA * V_ITERS;

    int i_n;
    int i_h;
    int hv_per_h;
    if constexpr (USE_LOWER_BOUND) {
        i_n = blockIdx.z / H;
        i_h = blockIdx.z % H;
        hv_per_h = HV / H;
    } else if ((H & (H - 1)) == 0) {
        i_n = divide_by_power_of_two(blockIdx.z, H);
        i_h = blockIdx.z & (H - 1);
        hv_per_h = divide_by_power_of_two(HV, H);
    } else {
        // H is guaranteed positive by the host; this branch is uniform across the CTA and independent of the gate type.
        i_n = blockIdx.z / H;
        i_h = blockIdx.z % H;
        hv_per_h = HV / H;
    }
    int hv_base = i_h * hv_per_h + blockIdx.y * HV_PER_CTA;
    int v_base = blockIdx.x * BV;

    int bos = (cu_seqlens != nullptr) ? cu_seqlens[i_n] : (i_n * T_max);
    const int64_t eos = (cu_seqlens != nullptr) ? cu_seqlens[i_n + 1] : (int64_t(bos) + T_max);
    // This executes on graph replay as well. Do not silently truncate corrupt
    // metadata: it would hide incorrect output/state and can overflow MTP smem.
    if (bos < 0 || eos < bos || eos - bos > T_max) {
        __trap();
        return;
    }
    const int T = static_cast<int>(eos - bos);
    // Padded requests have no token or state access, including accepted/slot loads.
    if (T == 0) return;

    // Empty requests preserve their state and cache. Uniform across the CTA,
    // and before any asynchronous issue or block-wide synchronization.
    if (T <= 0) return;

    int warp_id = __shfl_sync(0xffffffff, threadIdx.y, 0);
    int lane_id = threadIdx.x;
    int tid = warp_id * 32 + lane_id;
    int k_idx = lane_id * 4;

    int h0_idx = -1;
    if constexpr (use_initial_state) {
        if (h0_indices != nullptr) {
            if (stride_h0_indices_seq > 0) {
                // vLLM spec decode: resume from the last accepted token's slot.
                const int accepted = (num_accepted_tokens != nullptr) ? num_accepted_tokens[i_n] : 1;
                // Clamp before subtracting so INT32_MIN has the same padding
                // semantics without signed overflow. Accepted counts refer to
                // prior-step columns, not the current sequence length.
                const int i_t = accepted > 0 ? accepted - 1 : 0;
                h0_idx = h0_indices[i_n * stride_h0_indices_seq + i_t];
            } else {
                h0_idx = h0_indices[i_n];
            }
        }
    }

    // Invalid state slot: emit zeros and bail out, matching the Triton kernels.
    // h0_idx only depends on i_n, so every CTA of a request agrees on this and
    // the early return can never desynchronise a later __syncthreads().
    if constexpr (use_initial_state) {
        if (h0_indices != nullptr && (is_sglang ? (h0_idx < 0) : (h0_idx <= 0))) {
            for (int t = 0; t < T; ++t) {
                #pragma unroll
                for (int hv_step = 0; hv_step < HV_PER_CTA; ++hv_step) {
                    if (tid < BV) {
                        o[(bos + t) * HV * 128 + (hv_base + hv_step) * 128 + v_base + tid] =
                            static_cast<scalar_t>(0.0f);
                    }
                }
            }
            return;
        }
    }

    int cache_idx = -1;
    if constexpr (MTP_VERIFY) {
        if (cache_intermediate_states && intermediate_state_indices != nullptr) {
            cache_idx = intermediate_state_indices[i_n];
        }
    }

    extern __shared__ __align__(16) unsigned char smem_bytes[];
    const pla::KLastSharedLayout layout(
        STAGE_NUM, K, WARP_NUM, BV, HV_PER_CTA, IS_KDA, MTP_VERIFY, T_max, sizeof(scalar_t));
    state_t* smem_h_flat = reinterpret_cast<state_t*>(smem_bytes + layout.h);
    float* smem_q = reinterpret_cast<float*>(smem_bytes + layout.q);
    float* smem_k = reinterpret_cast<float*>(smem_bytes + layout.k);
    scalar_t* smem_bv = reinterpret_cast<scalar_t*>(smem_bytes + layout.bv);
    float* smem_reduction_q = reinterpret_cast<float*>(smem_bytes + layout.reduction_q);
    float* smem_reduction_k = reinterpret_cast<float*>(smem_bytes + layout.reduction_k);
    float* smem_b_beta = reinterpret_cast<float*>(smem_bytes + layout.beta);
    float* smem_bg = reinterpret_cast<float*>(smem_bytes + layout.bg);
    float* smem_bg_scalar = smem_bg;
    scalar_t* smem_v_mtp = reinterpret_cast<scalar_t*>(smem_bytes + layout.v_mtp);
    float* smem_q_mtp = reinterpret_cast<float*>(smem_bytes + layout.q_mtp);
    float* smem_k_mtp = reinterpret_cast<float*>(smem_bytes + layout.k_mtp);
    scalar_t* smem_q_raw = reinterpret_cast<scalar_t*>(smem_bytes + layout.q_raw);
    scalar_t* smem_k_raw = reinterpret_cast<scalar_t*>(smem_bytes + layout.k_raw);
    float* smem_beta_mtp = reinterpret_cast<float*>(smem_bytes + layout.beta_mtp);
    float* smem_bg_mtp = reinterpret_cast<float*>(smem_bytes + layout.bg_mtp);

    // Streamlined Base Offset bypassing deep inner-loop Integer Multipliers
    state_t* h0_cta_base = nullptr;
    // Per-warp gmem state row (v_i = 0); with the task loops fully unrolled,
    // every in-loop offset below folds to base+const instead of a fresh
    // v.madl/v.madw address MAD — pcsamp parked ~14% of not_selected
    // samples on exactly those address MADs (issue-bandwidth bound kernel).
    state_t* h0_row0 = nullptr;
    // use_initial_state = use_initial_state && h0_idx >= 0;
    if constexpr (use_initial_state) {
        h0_cta_base = h0_source + (int64_t)h0_idx * h0_slot_stride + hv_base * 16384 + v_base * 128 + k_idx;
        h0_row0 = h0_cta_base + warp_id * 128;
    }

    uint32_t smem_h_ptr_per_warp = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_h_flat[warp_id * 128 + k_idx]));
    auto issue_async_stage = [&](int task, int stage, bool pred_guard) {
        int hv_step = task / V_ITERS;
        int v_i = task % V_ITERS;
        // float* h0_ptr = h0_cta_base + hv_step * 16384 + (warp_id * V_ITERS + v_i) * 128;
        state_t* h0_ptr = h0_row0 + hv_step * 16384 + v_i * (WARP_NUM * 128);
        uint32_t smem_h_ptr = smem_h_ptr_per_warp + (stage * WARP_NUM * 128 * sizeof(state_t));
        k_last_prefetch_state4(smem_h_ptr, h0_ptr, pred_guard);
    };


    // NOTE: the fast-decode pipeline no longer preloads V through the AIU
    // here. The V tile (BV*HV_PER_CTA scalar_t, a few hundred bytes) rides the
    // state cp.async pipeline inside group 0 (see the prologue loop below),
    // which removes both the AIU command and the deferred block barrier from
    // the consume side. The MTP_VERIFY pipeline keeps its own V preload.

    // issue prefetch of H0
    auto issue_aiu_ld = [&](int stage, int coord_w, int coord_n) {
        constexpr int DIM_C = 128;  // K
        constexpr int DIM_W = BV;
        constexpr int DIM_N = HV_PER_CTA;
        constexpr int CUBE_C = DIM_C;
        constexpr int CUBE_W = STAGE_NUM * WARP_NUM;
        constexpr int CUBE_W_S1 = WARP_NUM;
        constexpr int CUBE_N = HV_PER_CTA;
        constexpr int64_t tensor_stride_w = DIM_C * sizeof(state_t);
        constexpr int64_t tensor_stride_n = 128 * 128 * sizeof(state_t); // K * V
        state_t* h0_offset_v_head_base = h0_source + (int64_t)h0_idx * h0_slot_stride + hv_base * 16384 + v_base * 128;

        // preload V input
        if (warp_id == 0) {
            if (stage == 1) {
                ppu_aiu_load<CUBE_C, CUBE_W_S1, CUBE_N, DIM_C, DIM_W, DIM_N, tensor_stride_w, tensor_stride_n, sizeof(state_t) == 4>(
                    smem_h_flat,
                    h0_offset_v_head_base,
                    0, coord_w, coord_n);
            } else {
                ppu_aiu_load<CUBE_C, CUBE_W, CUBE_N, DIM_C, DIM_W, DIM_N, tensor_stride_w, tensor_stride_n, sizeof(state_t) == 4>(
                    smem_h_flat,
                    h0_offset_v_head_base,
                    0, coord_w, coord_n);
            }
        }
    };

    // =========================================================================
    // FAST DECODING PIPELINE (MTP_VERIFY = false, T = 1)
    // =========================================================================
    if constexpr (!MTP_VERIFY) {
#if defined(PLA_USE_AIU) && !defined(PLA_KLAST_STATE_CPASYNC)
        // issue prefetch of H0 for whole STAGE of data in V_ITERS, and commit in group0
        issue_aiu_ld(STAGE_NUM, 0, 0);
#endif
        // 1. Issue exactly Stage 0 exclusively to jump-start the HBM cache.
        //    The V tile rides the SAME group 0 as state stage 0: a handful of
        //    lanes issue 16B-granular cp.async covering BV*HV_PER_CTA, and the
        //    warp-collective commit folds them into the group drained by the
        //    first cp_async_wait of the consume loop — no AIU command, no
        //    deferred block barrier.
        constexpr int V_ELEMS = BV * HV_PER_CTA;
        constexpr int V_LANES = (V_ELEMS * (int)sizeof(scalar_t)) / 16;
        if constexpr (use_initial_state) {
            #pragma unroll
            for (int i = 0; i < STAGE_NUM; ++i) {
#if !defined(PLA_USE_AIU) || defined(PLA_KLAST_STATE_CPASYNC)
                if (i == 0 && lane_id < V_LANES) {
                    int v_off = lane_id * (16 / (int)sizeof(scalar_t));
                    int v_row = v_off / BV;
                    int v_col = v_off % BV;
                    const scalar_t* v_src = v + bos * stride_v + (hv_base + v_row) * 128 + v_base + v_col;
                    uint32_t v_dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_bv + v_off));
                    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16;\n"
                                 :: "r"(v_dst), "l"(v_src), "n"(16));
                }
                issue_async_stage(i, i, i < TOTAL_TASKS);
#endif
                // only warp0 has real aiu ld task
                cp_async_commit();
            }
        } else {
            // No state pipeline: V gets its own per-warp group (every warp
            // issues the same tile into ITS group 0, so each warp's wait<0>
            // covers its own copy — no cross-warp publication needed),
            // drained right here. The block-wide publication of q/k/KDA bg
            // happens at the unified !use_initial_state barrier below.
            if (lane_id < V_LANES) {
                int v_off = lane_id * (16 / (int)sizeof(scalar_t));
                int v_row = v_off / BV;
                int v_col = v_off % BV;
                const scalar_t* v_src = v + bos * stride_v + (hv_base + v_row) * 128 + v_base + v_col;
                uint32_t v_dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_bv + v_off));
                asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(v_dst), "l"(v_src), "n"(16));
            }
            cp_async_commit();
            cp_async_wait<0>();
        }

        // Head Dependent Initializations.
        // KDA keeps its per-K bg VECTOR in smem (warp<HPC producer + the barrier
        // below publishes it). beta/bg as per-hv SCALARS move into registers:
        // every warp recomputes them (redundant loads hit L2/LLC — grid.y
        // siblings of the same (i_n,i_h) already touched these lines), which
        // removes the tid<HPC producer thread, the smem publication and the
        // barrier on the GDN path.
        float b_beta_arr[HV_PER_CTA];
        float bg_arr[HV_PER_CTA];
        #pragma unroll
        for (int hs = 0; hs < HV_PER_CTA; ++hs) {
            int i_hv = hv_base + hs;
            float b_A_log = A_log[i_hv];
            float b_val = static_cast<float>(b[bos * stride_b + i_hv]);
            #if defined(__HGGC_ARCH__)
                b_beta_arr[hs] = __ppu_sgmdf(b_val);
            #else
                b_beta_arr[hs] = 1.0f / (1.0f + __expf(-b_val));
            #endif
            float a_val = static_cast<float>(a[bos * stride_a + i_hv]);
            float dt_val = static_cast<float>(dt_bias[i_hv]);
            bg_arr[hs] = compute_bg<USE_LOWER_BOUND>(a_val, dt_val, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
        }
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
        constexpr bool SplitInputProducers = IS_KDA && WARP_NUM >= HV_PER_CTA + 2;
#else
        constexpr bool SplitInputProducers = false;
#endif
        if constexpr (IS_KDA) {
            const unsigned gate_warp = unsigned(warp_id) - (SplitInputProducers ? 2u : 0u);
            if (gate_warp < HV_PER_CTA) {
                int i_hv = hv_base + gate_warp;
                float b_A_log = A_log[i_hv];

                uint2 a_raw = *reinterpret_cast<const uint2*>(a + bos * stride_a + i_hv * 128 + k_idx);
                uint2 dt_raw = *reinterpret_cast<const uint2*>(dt_bias + i_hv * 128 + k_idx);

                float2 a01 = TypeConverter<scalar_t>::convert(a_raw.x);
                float2 a23 = TypeConverter<scalar_t>::convert(a_raw.y);

                float2 dt01 = TypeConverter<scalar_t>::convert(dt_raw.x);
                float2 dt23 = TypeConverter<scalar_t>::convert(dt_raw.y);

                float bg0 = compute_bg<USE_LOWER_BOUND>(a01.x, dt01.x, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                float bg1 = compute_bg<USE_LOWER_BOUND>(a01.y, dt01.y, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                float bg2 = compute_bg<USE_LOWER_BOUND>(a23.x, dt23.x, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                float bg3 = compute_bg<USE_LOWER_BOUND>(a23.y, dt23.y, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);

                *reinterpret_cast<float4*>(smem_bg + gate_warp * K + k_idx) = make_float4(bg0, bg1, bg2, bg3);
            }
        }

        // Publish normalized Q/K before the existing first-state barrier.
        // KDA splits producers; the GDN path keeps them in
        // warp 0. Siblings consume the shared vectors once after that join.
        float4 q_vec_decode;
        float4 k_vec_decode;
        if constexpr (SplitInputProducers) {
            // Q, K and the KDA gate have independent producers. Their stores
            // join at the existing first-state barrier, with no extra sync.
            if (warp_id < 2) {
                const scalar_t* src = warp_id == 0
                    ? q + bos * stride_q + i_h * 128 + k_idx
                    : k + bos * stride_k + i_h * 128 + k_idx;
                const uint2 raw = *reinterpret_cast<const uint2*>(src);
                float2 lo = TypeConverter<scalar_t>::convert(raw.x);
                float2 hi = TypeConverter<scalar_t>::convert(raw.y);
                float factor = warp_id == 0 ? scale : 1.f;
                if (use_qk_l2norm) {
                    float sq = lo.x*lo.x + lo.y*lo.y + hi.x*hi.x + hi.y*hi.y;
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2)
                        sq += __shfl_xor_sync(0xffffffff, sq, offset);
                    factor *= rsqrtf(sq + 1e-6f);
                }
                lo.x *= factor; lo.y *= factor; hi.x *= factor; hi.y *= factor;
                *reinterpret_cast<float4*>((warp_id == 0 ? smem_q : smem_k) + k_idx)
                    = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
        } else if (warp_id == 0) {
            const scalar_t* q_src = q + bos * stride_q + i_h * 128 + k_idx;
            const scalar_t* k_src = k + bos * stride_k + i_h * 128 + k_idx;
            uint2 q_raw = *reinterpret_cast<const uint2*>(q_src);
            uint2 k_raw = *reinterpret_cast<const uint2*>(k_src);
            float2 q01 = TypeConverter<scalar_t>::convert(q_raw.x);
            float2 q23 = TypeConverter<scalar_t>::convert(q_raw.y);
            float2 k01 = TypeConverter<scalar_t>::convert(k_raw.x);
            float2 k23 = TypeConverter<scalar_t>::convert(k_raw.y);
            if (use_qk_l2norm) {
                float q_sq = q01.x*q01.x + q01.y*q01.y + q23.x*q23.x + q23.y*q23.y;
                float k_sq = k01.x*k01.x + k01.y*k01.y + k23.x*k23.x + k23.y*k23.y;
                // Butterfly reduction: all lanes hold the sums, no broadcast.
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) {
                    q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
                    k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
                }
                float q_norm = rsqrtf(q_sq + 1e-6f) * scale;
                float k_norm = rsqrtf(k_sq + 1e-6f);
                q01.x *= q_norm; q01.y *= q_norm; q23.x *= q_norm; q23.y *= q_norm;
                k01.x *= k_norm; k01.y *= k_norm; k23.x *= k_norm; k23.y *= k_norm;
            } else {
                q01.x *= scale; q01.y *= scale; q23.x *= scale; q23.y *= scale;
            }
            *reinterpret_cast<float4*>(&smem_q[k_idx]) = make_float4(q01.x, q01.y, q23.x, q23.y);
            *reinterpret_cast<float4*>(&smem_k[k_idx]) = make_float4(k01.x, k01.y, k23.x, k23.y);
        }
        if constexpr (!use_initial_state) {
            // Unified !use_initial_state publication barrier: V's drain
            // (wait<0> happened earlier), warp0's q/k and KDA's bg vector are
            // all published by this single block barrier.
            __syncthreads();
        }

        int task_idx = 0;
        float4 bg_vec;
        float bg_sc;

        // Per-warp bases (D1): one setup per warp replaces the per-task
        // v.madl/v.madw address MADs. With the task loops fully unrolled,
        // every remaining offset (hv_step, v_i, stage) is a compile-time
        // constant, so each access below is base+const.
        const state_t* smem_h_lane0 = &smem_h_flat[warp_id * 128 + k_idx];
        const scalar_t* smem_bv_lane0 = smem_bv + warp_id;
        // o is [B, HV, V]: the per-hv stride is i_hv*128 with NO qk-head
        // grouping (i_h*128 belongs to the q/k loads only — adding it here
        // shifted every o store to the wrong hv slot).
        scalar_t* o_warp = o + bos * (HV * 128) + v_base + warp_id;

        #pragma unroll
        for (int hv_step = 0; hv_step < HV_PER_CTA; ++hv_step) {
            float b_beta = b_beta_arr[hv_step];
            int i_hv = hv_base + hv_step;
            scalar_t* o_row = o_warp + i_hv * 128;

            float4 h_val;
            #pragma unroll
            for (int v_i = 0; v_i < V_ITERS; ++v_i) {
                int stage = task_idx % STAGE_NUM;

                if constexpr (use_initial_state) {
                    // Task-0 barrier: every warp just parked on (nearly) the
                    // same DRAM round-trip in the wait above, so arrivals are
                    // already aligned and this barrier costs ~nothing. It
                    // publishes warp0's smem_q/smem_k and KDA's smem_bg (V
                    // itself rides each warp's OWN group 0, issued by that
                    // warp's lanes, so it needs no cross-warp publication).
                    if constexpr (TOTAL_TASKS <= STAGE_NUM) {
                        // Full-prefetch shape (e.g. {32,4,8}/{64,8,8}): all
                        // TOTAL_TASKS groups were committed in the prologue
                        // and this loop commits none, so the per-task
                        // wait-depth chain would need a runtime-dependent
                        // template argument (illegal). Instead one wait<0>
                        // at task-0 drains every group — the per-task waits +
                        // empty commit_group churn it replaces were pure
                        // issue-bandwidth waste, and the extra startup
                        // latency hides behind the ~14 resident CTAs per CU.
                        if (hv_step == 0 && v_i == 0) {
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    } else {
                        cp_async_wait<STAGE_NUM - 1>();
                        if (hv_step == 0 && v_i == 0) {
                            __syncthreads();
                        }
                    }
                    h_val = k_last_load_state4(smem_h_lane0 + stage * (WARP_NUM * 128));
                }

                if (v_i == 0) {
                    if (hv_step == 0) {
                        // One-time post-barrier inputs: warp0's normalized
                        // q/k (published to smem_q/smem_k ahead of the task-0
                        // barrier under use_initial_state, or ahead of the
                        // unified !use_initial_state prologue barrier).
                        q_vec_decode = *reinterpret_cast<const float4*>(&smem_q[k_idx]);
                        k_vec_decode = *reinterpret_cast<const float4*>(&smem_k[k_idx]);
                    }
                    // KDA's bg vector is the last smem-published input read on
                    // this path: its first read must sit AFTER the task-0
                    // barrier above (use_initial_state) or after the
                    // !use_initial_state prologue barrier. bg_sc reads a
                    // register array and needs no ordering — it moves here
                    // only to keep the two variants symmetric.
                    if constexpr (IS_KDA) {
                        bg_vec = *reinterpret_cast<const float4*>(smem_bg + hv_step * K + k_idx);
                    } else {
                        bg_sc = bg_arr[hv_step];
                    }
                }

                float v_val = static_cast<float>(smem_bv_lane0[hv_step * BV + v_i * WARP_NUM]);

                if constexpr (IS_KDA) {
                    h_val.x *= bg_vec.x; h_val.y *= bg_vec.y; h_val.z *= bg_vec.z; h_val.w *= bg_vec.w;
                } else {
                    h_val.x *= bg_sc; h_val.y *= bg_sc; h_val.z *= bg_sc; h_val.w *= bg_sc;
                }

                float v_delta = .0f;
                v_delta += h_val.x * k_vec_decode.x;
                v_delta += h_val.y * k_vec_decode.y;
                v_delta += h_val.z * k_vec_decode.z;
                v_delta += h_val.w * k_vec_decode.w;

                // Butterfly (XOR) reduction: every lane ends up holding the
                // warp sum, which removes the re-broadcast shuffle (one shfl
                // fewer per task, and the sum feeds k_vec * v_new directly).
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) v_delta += __shfl_xor_sync(0xffffffff, v_delta, offset);

                float v_new = (v_val - v_delta) * b_beta;

                if constexpr (TOTAL_TASKS > STAGE_NUM) {
                    // Rolling-refill shape only: issue prefetch of the next
                    // stage of H0. Full-prefetch shapes (TOTAL_TASKS <=
                    // STAGE_NUM) committed everything in the prologue and
                    // skip this entirely — the empty commit/wait pair was
                    // pure issue-bandwidth waste there.
                    int next_task = task_idx + STAGE_NUM;
                    const bool refill = next_task < TOTAL_TASKS;
#ifdef __HGGC_ARCH__
                    // Finish reading this state before cp.async overwrites the same stage.
                    if (use_initial_state && refill) __ppu_wait_tsmcnt(0);
#endif
                    issue_async_stage(next_task, next_task % STAGE_NUM, refill);
                    cp_async_commit();
                }

                h_val.x += k_vec_decode.x * v_new;
                h_val.y += k_vec_decode.y * v_new;
                h_val.z += k_vec_decode.z * v_new;
                h_val.w += k_vec_decode.w * v_new;

                if constexpr (use_initial_state) {
                    k_last_store_state4(h0_row0 + hv_step * 16384 + v_i * (WARP_NUM * 128), h_val);
                }

                float o_val = .0f;
                o_val += h_val.x * q_vec_decode.x;
                o_val += h_val.y * q_vec_decode.y;
                o_val += h_val.z * q_vec_decode.z;
                o_val += h_val.w * q_vec_decode.w;

                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) o_val += __shfl_xor_sync(0xffffffff, o_val, offset);

                if (lane_id == 0) {
                    o_row[v_i * WARP_NUM] = static_cast<scalar_t>(o_val);
                }
                task_idx++;
            }
        }
    }
    // =========================================================================
    // MTP_VERIFY PIPELINE (T > 1) — Optimized: t-loop outside v_i-loop
    // Q/K loaded once per timestep, V prefetched into smem, states in registers
    // =========================================================================
    else {
        // === MTP prologue precompute (computed ONCE per timestep, shared by all warps) ===
        // Eliminates the WARP_NUM-fold redundant l2norm/scale of q,k and __expf/softplus of
        // bg,beta that previously ran per-(hv_step,t) inside every warp. Raw q,k are async
        // prefetched via AIU so their transfer overlaps the beta/bg transcendental compute.
        {
            constexpr int QK_VEC = sizeof(float4) / sizeof(scalar_t);  // 8 for bf16
#ifdef PLA_USE_AIU
            for (int tt = warp_id; tt < T; tt += WARP_NUM) {
                ppu_aiu_load<128, 1, 1, 128, 1, 1, 128 * (int64_t)sizeof(scalar_t), 128 * (int64_t)sizeof(scalar_t), false>(
                    smem_q_raw + tt * 128, q + (bos + tt) * stride_q + i_h * 128, 0, 0, 0);
                ppu_aiu_load<128, 1, 1, 128, 1, 1, 128 * (int64_t)sizeof(scalar_t), 128 * (int64_t)sizeof(scalar_t), false>(
                    smem_k_raw + tt * 128, k + (bos + tt) * stride_k + i_h * 128, 0, 0, 0);
            }
#else
            for (int tt = warp_id; tt < T; tt += WARP_NUM) {
                if (lane_id < 128 / QK_VEC) {
                    const scalar_t* q_src = q + (bos + tt) * stride_q + i_h * 128 + lane_id * QK_VEC;
                    const scalar_t* k_src = k + (bos + tt) * stride_k + i_h * 128 + lane_id * QK_VEC;
                    uint32_t q_dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_q_raw + tt * 128 + lane_id * QK_VEC));
                    uint32_t k_dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_k_raw + tt * 128 + lane_id * QK_VEC));
                    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], %2;\n" :: "r"(q_dst), "l"(q_src), "n"(16));
                    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], %2;\n" :: "r"(k_dst), "l"(k_src), "n"(16));
                }
            }
#endif
            // [ASYNC GROUP A = q/k] Commit immediately after issue to close the q/k group, so its
            // DMA transfer overlaps the beta/bg transcendental compute below.
            //   PRELOAD point : q/k issued just above (AIU or cp.async).
            //   COMMIT point  : here (defines the group boundary).
            //   PAIRED WAIT   : "[DRAIN GROUP A]" below, right before q/k normalization.
            cp_async_commit();
            // Compute beta,bg once per (t,hv_step); overlaps with the q/k async transfer above.
            for (int tt = warp_id; tt < T; tt += WARP_NUM) {
                int tt_idx = bos + tt;
                #pragma unroll
                for (int hv_step = 0; hv_step < HV_PER_CTA; ++hv_step) {
                    int i_hv = hv_base + hv_step;
                    if constexpr (!IS_KDA) {
                        if (lane_id == 0) {
                            float b_A_log = A_log[i_hv];
                            float b_val = static_cast<float>(b[tt_idx * stride_b + i_hv]);
                            #if defined(__HGGC_ARCH__)
                                smem_beta_mtp[tt * HV_PER_CTA + hv_step] = __ppu_sgmdf(b_val);
                            #else
                                smem_beta_mtp[tt * HV_PER_CTA + hv_step] = 1.0f / (1.0f + __expf(-b_val));
                            #endif
                            float a_val = static_cast<float>(a[tt_idx * stride_a + i_hv]);
                            float dt_val = static_cast<float>(dt_bias[i_hv]);
                            smem_bg_mtp[tt * HV_PER_CTA + hv_step] = compute_bg<USE_LOWER_BOUND>(a_val, dt_val, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                        }
                    } else {
                        float b_A_log = A_log[i_hv];
                        if (lane_id == 0) {
                            float b_val = static_cast<float>(b[tt_idx * stride_b + i_hv]);
                            #if defined(__HGGC_ARCH__)
                                smem_beta_mtp[tt * HV_PER_CTA + hv_step] = __ppu_sgmdf(b_val);
                            #else
                                smem_beta_mtp[tt * HV_PER_CTA + hv_step] = 1.0f / (1.0f + __expf(-b_val));
                            #endif
                        }
                        uint2 a_raw = *reinterpret_cast<const uint2*>(a + tt_idx * stride_a + i_hv * 128 + k_idx);
                        float4 dt = *reinterpret_cast<const float4*>(dt_bias + i_hv * 128 + k_idx);
                        float2 a01 = TypeConverter<scalar_t>::convert(a_raw.x);
                        float2 a23 = TypeConverter<scalar_t>::convert(a_raw.y);
                        float bg0 = compute_bg<USE_LOWER_BOUND>(a01.x, dt.x, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                        float bg1 = compute_bg<USE_LOWER_BOUND>(a01.y, dt.y, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                        float bg2 = compute_bg<USE_LOWER_BOUND>(a23.x, dt.z, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                        float bg3 = compute_bg<USE_LOWER_BOUND>(a23.y, dt.w, b_A_log, softplus_beta_or_lower_bound, softplus_threshold);
                        *reinterpret_cast<float4*>(smem_bg_mtp + (tt * HV_PER_CTA + hv_step) * 128 + k_idx) = make_float4(bg0, bg1, bg2, bg3);
                    }
                }
            }
            // Drain q/k async prefetch before normalizing.
            // [DRAIN A = q/k] cp_async_wait<0> waits until all committed groups (the q/k GROUP A
            // above) complete; the barrier then publishes smem_q_raw/smem_k_raw before normalize reads them.
#ifdef PLA_USE_AIU
            cp_async_wait<0>();
            __ppu_barrier_sync_defer(0, WARP_NUM * 32, 1);
#else
            cp_async_wait<0>();
            __syncthreads();
#endif
            // Normalize + scale q/k from the staged raw tile (one warp per timestep).
            for (int tt = warp_id; tt < T; tt += WARP_NUM) {
                uint2 q_raw = *reinterpret_cast<const uint2*>(smem_q_raw + tt * 128 + k_idx);
                uint2 k_raw = *reinterpret_cast<const uint2*>(smem_k_raw + tt * 128 + k_idx);
                float2 q01 = TypeConverter<scalar_t>::convert(q_raw.x);
                float2 q23 = TypeConverter<scalar_t>::convert(q_raw.y);
                float2 k01 = TypeConverter<scalar_t>::convert(k_raw.x);
                float2 k23 = TypeConverter<scalar_t>::convert(k_raw.y);
                if (use_qk_l2norm) {
                    float q_sq = q01.x*q01.x + q01.y*q01.y + q23.x*q23.x + q23.y*q23.y;
                    float k_sq = k01.x*k01.x + k01.y*k01.y + k23.x*k23.x + k23.y*k23.y;
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2) {
                        q_sq += __shfl_down_sync(0xffffffff, q_sq, offset);
                        k_sq += __shfl_down_sync(0xffffffff, k_sq, offset);
                    }
                    q_sq = __shfl_sync(0xffffffff, q_sq, 0);
                    k_sq = __shfl_sync(0xffffffff, k_sq, 0);
                    float q_norm = rsqrtf(q_sq + 1e-6f) * scale;
                    float k_norm = rsqrtf(k_sq + 1e-6f);
                    q01.x *= q_norm; q01.y *= q_norm; q23.x *= q_norm; q23.y *= q_norm;
                    k01.x *= k_norm; k01.y *= k_norm; k23.x *= k_norm; k23.y *= k_norm;
                } else {
                    q01.x *= scale; q01.y *= scale; q23.x *= scale; q23.y *= scale;
                }
                *reinterpret_cast<float4*>(smem_q_mtp + tt * 128 + k_idx) = make_float4(q01.x, q01.y, q23.x, q23.y);
                *reinterpret_cast<float4*>(smem_k_mtp + tt * 128 + k_idx) = make_float4(k01.x, k01.y, k23.x, k23.y);
            }
            __syncthreads();
        }

        // [GROUP B = V preload] Issued below. When use_initial_state, V is NOT committed on its own:
        // it is folded into GROUP C (H0) and committed by the H0 cp_async_commit, then drained together
        // with H0 by [DRAIN C] in the v_i loop (t==0). When !use_initial_state it is committed + drained
        // locally right after issue (see the if constexpr(!use_initial_state) block).
        // Preload all T timesteps x HV_PER_CTA heads of V into shared, to offload
        // per-iteration scalar V loads (sld -> SALU) into shared loads (lds).
#ifdef PLA_USE_AIU
        // Async prefetch via AIU: each warp issues the AIU load for its timestep(s)
        // (loop if WARP_NUM < T). For use_initial_state, these are committed by the
        // H0 cp_async_commit and drained by the existing cp_async_wait + defer barrier
        // before the first V read. For !use_initial_state there is no H0 async path,
        // so commit + drain V explicitly here.
        {
            constexpr int DIM_C = BV;
            constexpr int DIM_W = 1;
            constexpr int DIM_N = HV_PER_CTA;
            constexpr int CUBE_C = DIM_C;
            constexpr int CUBE_W = 1;
            constexpr int CUBE_N = DIM_N;
            constexpr int64_t tensor_stride_w = DIM_C * sizeof(scalar_t);
            constexpr int64_t tensor_stride_n = 128 * sizeof(scalar_t); // K * V
            for (int tt = warp_id; tt < T; tt += WARP_NUM) {
                const scalar_t* v_src = v + (bos + tt) * stride_v + hv_base * 128 + v_base;
                ppu_aiu_load<CUBE_C, CUBE_W, CUBE_N, DIM_C, DIM_W, DIM_N, tensor_stride_w, tensor_stride_n, false>(
                    smem_v_mtp + tt * HV_PER_CTA * BV,
                    v_src,
                    0, 0, 0);
            }
            if constexpr (!use_initial_state) {
                cp_async_commit();
                #ifdef __HGGC_ARCH__
                __ppu_barrier_sync_defer(0, WARP_NUM * 32, 1);
                #else
                cp_async_wait<0>();
                __syncthreads();
                #endif
            }
        }
#else
        // Fallback (non-AIU): asynchronous prefetch via cp.async. Issue all rows,
        // then commit + drain before the compute loop (drained here, before the H0
        // cp.async pipeline starts, so no group-count entanglement).
        {
            constexpr int V_VEC_LEN = sizeof(float4) / sizeof(scalar_t); // 8 for bf16/fp16
            constexpr int VECS_PER_ROW = BV / V_VEC_LEN;
            int total_rows = T * HV_PER_CTA;
            for (int row = warp_id; row < total_rows; row += WARP_NUM) {
                int tt = row / HV_PER_CTA;
                int hh = row - tt * HV_PER_CTA;
                if (lane_id < VECS_PER_ROW) {
                    const scalar_t* v_src = v + (bos + tt) * stride_v + (hv_base + hh) * 128 + v_base + lane_id * V_VEC_LEN;
                    uint32_t smem_dst = static_cast<uint32_t>(__cvta_generic_to_shared(
                        smem_v_mtp + (tt * HV_PER_CTA + hh) * BV + lane_id * V_VEC_LEN));
                    asm volatile(
                        "ppu.cp.async.cg.shared.global [%0], [%1], %2;\n" ::
                        "r"(smem_dst), "l"(v_src), "n"(16));
                }
            }
            if constexpr (!use_initial_state) {
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();
            }
        }
#endif

        #pragma unroll
        for (int hv_step = 0; hv_step < HV_PER_CTA; ++hv_step) {
            int i_hv = hv_base + hv_step;

            float4 h_vals[V_ITERS];
            #pragma unroll
            for (int v_i = 0; v_i < V_ITERS; ++v_i) {
                h_vals[v_i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }

            // probeD: H0 at t=0 no longer goes through the AIU bulk + smem stage ring (the recycle refill
            // when V_ITERS>SN is the second suspect path of this bug); the consumer instead has each warp do a direct synchronous global read
            // (see the t==0 branch of the v_i loop), so H0 no longer occupies any async group.
            // In the original implementation the V preload (GROUP B) was folded into the first H0 commit; here it is closed explicitly
            // and drained with the same discipline as [DRAIN A], so the data is ready before t=0 first reads smem_v_mtp.
            // V (issued unconditionally above) is folded into this commit/drain.
            // probeD replaced the H0 async prefetch with a direct global read, so
            // this drain must NOT be gated on h0_idx>=0: when initial_state_indices
            // is None the host passes a null h0_indices, giving h0_idx<0 with NO
            // early return (the invalid-slot bail-out above requires h0_indices !=
            // nullptr). Gating here would then let the v_i loop read smem_v_mtp
            // (line ~942) before the V AIU/cp.async load has any completion barrier
            // -> race. Every provided-but-invalid slot already early-returns, so
            // reaching here with h0_idx<0 is exactly (and only) the None case;
            // h0_idx>=0 is the sole production path and stays behaviour-identical.
            if constexpr (use_initial_state) {
                cp_async_commit();
                cp_async_wait<0>();
#ifdef __HGGC_ARCH__
                __ppu_barrier_sync_defer(0, WARP_NUM * 32, 1);
#else
                __syncthreads();
#endif
            }

            if constexpr (GDN_CHAIN_16) {
                static_assert(!IS_KDA && MTP_VERIFY && use_initial_state && HV_PER_CTA == 1);
                static_assert(BV % (2 * WARP_NUM) == 0);
                // Two V rows per warp. Pair the original lanes i and i+16
                // locally to preserve the first level of the FP32 reduction.
                constexpr int rows = V_ITERS / 2;
                const int lane = lane_id % 16;
                const int first_row = warp_id + (lane_id / 16) * WARP_NUM;
                float4 h[rows][2];
                #pragma unroll
                for (int r = 0; r < rows; ++r) {
                    const int row = first_row + r * 2 * WARP_NUM;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p)
                        h[r][p] = k_last_load_state4(h0_cta_base - k_idx + row * 128 + p * 64 + lane * 4);
                }
                // The slot pitch uses the allocated step count, even for shorter chains.
                const int64_t first_offset = (int64_t(cache_idx) * cache_steps * HV + i_hv) * 16384
                    + (v_base + first_row) * 128 + lane * 4;
                for (int t = 0; t < T; ++t) {
                    float outputs[rows];
                    float4 qv[2], kv[2];
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int idx = t * 128 + p * 64 + lane * 4;
                        qv[p] = *reinterpret_cast<const float4*>(smem_q_mtp + idx);
                        kv[p] = *reinterpret_cast<const float4*>(smem_k_mtp + idx);
                    }
                    const float beta = smem_beta_mtp[t], g = smem_bg_mtp[t];
                    const int64_t step = first_offset + int64_t(t) * HV * 16384;
                    #pragma unroll
                    for (int r = 0; r < rows; ++r) {
                        const int row = first_row + r * 2 * WARP_NUM;
                        const float val = static_cast<float>(smem_v_mtp[t * BV + row]);
                        float d[2], y[2];
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            float4& u = h[r][p];
                            u.x *= g; u.y *= g; u.z *= g; u.w *= g;
                            d[p] = 0.f;
                            d[p] += u.x * kv[p].x; d[p] += u.y * kv[p].y;
                            d[p] += u.z * kv[p].z; d[p] += u.w * kv[p].w;
                        }
                        float dot = d[0] + d[1];
                        #pragma unroll
                        for (int i = 8; i; i /= 2) dot += __shfl_xor_sync(0xffffffff, dot, i);
                        const float delta = (val - dot) * beta;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            float4& u = h[r][p];
                            u.x += kv[p].x * delta; u.y += kv[p].y * delta;
                            u.z += kv[p].z * delta; u.w += kv[p].w * delta;
                            if (cache_idx >= 0)
                                k_last_store_state4(intermediate_states_buffer + step
                                    + r * 2 * WARP_NUM * 128 + p * 64, u);
                            y[p] = 0.f;
                            y[p] += u.x * qv[p].x; y[p] += u.y * qv[p].y;
                            y[p] += u.z * qv[p].z; y[p] += u.w * qv[p].w;
                        }
                        float result = y[0] + y[1];
                        #pragma unroll
                        for (int i = 8; i; i /= 2) result += __shfl_down_sync(0xffffffff, result, i, 16);
                        outputs[r] = result;
                    }
                    if (lane == 0) {
                        const int out_base = ((bos + t) * HV + i_hv) * 128 + v_base + first_row;
                        #pragma unroll
                        for (int r = 0; r < rows; ++r)
                            o[out_base + r * 2 * WARP_NUM] = static_cast<scalar_t>(outputs[r]);
                    }
                }
                return;
            }

            for (int t = 0; t < T; ++t) {
                int t_idx = bos + t;

                // Resolve where this timestep's state has to land. sglang keeps
                // intermediate states in a dedicated buffer laid out as
                // [cache_idx][step], whereas vLLM hands every draft token its own
                // slot of the main state pool through the 2D h0_indices table.
                // The two buffers have different slot strides: SGLang's
                // intermediate_states_buffer is contiguous (stride = HV*V*K),
                // while vLLM's h0_source is page-packed (stride = h0_slot_stride,
                // which exceeds HV*V*K because conv_state shares the page).
                state_t* step_state_buf = nullptr;
                int64_t step_state_slot = 0;
                int64_t step_state_slot_stride = (int64_t)HV * 16384;
                if (is_sglang) {
                    if (cache_intermediate_states && cache_idx >= 0) {
                        step_state_buf = intermediate_states_buffer;
                        step_state_slot = (int64_t)cache_idx * cache_steps + t;
                        // stride stays HV * 16384 (contiguous buffer)
                    }
                } else if (stride_h0_indices_seq > 0 && h0_indices != nullptr) {
                    int step_slot = h0_indices[i_n * stride_h0_indices_seq + t];
                    if (step_slot > 0) {
                        step_state_buf = h0_source;
                        step_state_slot = step_slot;
                        step_state_slot_stride = h0_slot_stride;
                    }
                }

                // --- Read precomputed normalized q,k from shared (computed once in prologue) ---
                float4 q_vec = *reinterpret_cast<const float4*>(smem_q_mtp + t * 128 + k_idx);
                float4 k_vec = *reinterpret_cast<const float4*>(smem_k_mtp + t * 128 + k_idx);

                // --- Read precomputed beta, bg from shared (computed once in prologue) ---
                float b_beta = smem_beta_mtp[t * HV_PER_CTA + hv_step];
                float bg_sc;
                float4 bg_vec;
                if constexpr (!IS_KDA) {
                    bg_sc = smem_bg_mtp[t * HV_PER_CTA + hv_step];
                } else {
                    bg_vec = *reinterpret_cast<const float4*>(smem_bg_mtp + (t * HV_PER_CTA + hv_step) * 128 + k_idx);
                }

                // --- V is preloaded into smem_v_mtp in prologue; read from smem in v_i loop ---

                // --- Eagle tree: load parent step once per timestep ---
                int parent_step = -1;
                if (has_eagle_tree && t != 0 && cache_idx >= 0) {
                    if (lane_id == 0) parent_step = retrieve_parent_token_ptr[i_n * stride_retrieve_parent_token_seq + t * stride_retrieve_parent_token_token];
                    parent_step = __shfl_sync(0xffffffff, parent_step, 0);
                    if (parent_step >= t) {
                        __trap();
                        return;
                    }
                }

                // Eagle tree: preload intermediate states via async pipeline
                // [GROUP D = eagle states] Issued (AIU or cp.async) and committed in the loop below,
                // in its own group per timestep. Paired drain: [DRAIN D] Eagle tree: drain in v_i loop.
                bool need_eagle_reload = (parent_step >= 0 && parent_step != t - 1);
                state_t* eagle_preload_base = nullptr;
                if (need_eagle_reload) {
                    // Cross-warp / cross-timestep global hazard. The slot we are about
                    // to reload, intermediate_states_buffer[cache_idx][parent_step], was
                    // produced by an EARLIER timestep at the end of the v_i loop (see the
                    // step_state_buf store below), written per-warp: each warp owns the
                    // v-columns v_base+warp_id+v_i*WARP_NUM. Plain timesteps carry no
                    // block barrier, so warps drift; a fast warp can reach this eagle
                    // reload and read columns a lagging warp has not written yet -> the
                    // cp.async/AIU load then pulls stale/partial parent state, producing
                    // run-to-run nondeterminism (KDA amplifies it through the per-K
                    // bg_vec decay). Fence our own global writes to device scope, then a
                    // full block barrier so every warp's writes (and their fences) are
                    // globally visible before ANY warp reloads this slot. need_eagle_reload
                    // is uniform across the CTA (depends only on i_n and t), so the barrier
                    // is not divergent.
                    __threadfence();
                    __syncthreads();
                    int64_t eagle_cache_offset = (int64_t)cache_idx * cache_steps * HV * 16384 + parent_step * HV * 16384 + i_hv * 16384 + v_base * 128;
                    eagle_preload_base = intermediate_states_buffer + eagle_cache_offset + k_idx;
#ifdef PLA_USE_AIU
                    {
                        constexpr int DIM_C = 128;
                        constexpr int DIM_W = BV;
                        constexpr int DIM_N = 1;
                        constexpr int CUBE_C = DIM_C;
                        constexpr int CUBE_W = STAGE_NUM * WARP_NUM;
                        constexpr int CUBE_N = 1;
                        constexpr int64_t tensor_stride_w = DIM_C * sizeof(state_t);
                        constexpr int64_t tensor_stride_n = 128 * 128 * sizeof(state_t);
                        state_t* eagle_offset = intermediate_states_buffer + eagle_cache_offset;
                        if (warp_id == 0) {
                            ppu_aiu_load<CUBE_C, CUBE_W, CUBE_N, DIM_C, DIM_W, DIM_N, tensor_stride_w, tensor_stride_n, sizeof(state_t) == 4>(
                                smem_h_flat, eagle_offset, 0, 0, 0);
                        }
                    }
#endif
                    #pragma unroll
                    for (int i = 0; i < STAGE_NUM; ++i) {
#ifndef PLA_USE_AIU
                        {
                            state_t* ptr = eagle_preload_base + (i * WARP_NUM + warp_id) * 128;
                            uint32_t smem_ptr = smem_h_ptr_per_warp + (i * WARP_NUM * 128 * sizeof(state_t));
                            bool pred = i < V_ITERS;
                            k_last_prefetch_state4(smem_ptr, ptr, pred);
                        }
#endif
                        cp_async_commit();
                    }
                }

                // --- Process all V-tiles for this timestep ---
                #pragma unroll
                for (int v_i = 0; v_i < V_ITERS; ++v_i) {
                    float4 h_val;
                    int v_col = v_base + warp_id + v_i * WARP_NUM;

                    // probeD: for the first-step H0 each warp synchronously reads the columns it owns (same addresses as
                    // issue_async_stage), fully bypassing the smem stage ring, AIU bulk,
                    // group-count waits and recycle refill; the eagle path keeps probeC unchanged.
                    if (t == 0 && h0_idx >= 0) {
                        if constexpr (use_initial_state) {
                            h_val = k_last_load_state4(h0_row0 + hv_step * 16384 + v_i * (WARP_NUM * 128));
                        } else {
                            h_val = h_vals[v_i];
                        }
                    } else {
                        h_val = h_vals[v_i];
                    }

                    if (need_eagle_reload) {
                        // probeC: the first round (v_i<SN, no recycling) keeps the original AIU bulk + stage and the
                        // v_i==0 publish barrier; only the recycled part (v_i>=SN) switches to each warp doing a direct
                        // synchronous global read of the parent-state columns, no longer refilling the stage ring.
                        if (v_i < STAGE_NUM) {
#ifdef PLA_USE_AIU
                            // PPU: warp0's single AIU bulk lands in group 0 and the
                            // remaining STAGE_NUM-1 commits are empty, so wait<SN-1>
                            // drains the whole first ring on the first consume.
                            cp_async_wait<STAGE_NUM - 1>();
#else
                            // Non-AIU fallback: each prefetched stage is a distinct
                            // cp.async group. The per-stage commit that used to
                            // advance the wait window was removed, so a fixed
                            // wait<SN-1> would only ever guarantee group 0 and read
                            // stale rows for v_i>=1. Drain every stage once up front.
                            if (v_i == 0) cp_async_wait<0>();
#endif
                            if (v_i == 0) {
#ifdef __HGGC_ARCH__
                                __ppu_barrier_sync_defer(0, WARP_NUM*32, 1);
#endif
                            }
                            h_val = k_last_load_state4(&smem_h_flat[(v_i % STAGE_NUM) * WARP_NUM * 128 + warp_id * 128 + k_idx]);
                        } else {
                            h_val = k_last_load_state4(
                                eagle_preload_base + (v_i * WARP_NUM + warp_id) * 128);
                        }
                    }

                    float v_val = static_cast<float>(smem_v_mtp[(t * HV_PER_CTA + hv_step) * BV + warp_id + v_i * WARP_NUM]);

                    if constexpr (IS_KDA) {
                        h_val.x *= bg_vec.x; h_val.y *= bg_vec.y; h_val.z *= bg_vec.z; h_val.w *= bg_vec.w;
                    } else {
                        h_val.x *= bg_sc; h_val.y *= bg_sc; h_val.z *= bg_sc; h_val.w *= bg_sc;
                    }

                    float v_delta = .0f;
                    v_delta += h_val.x * k_vec.x;
                    v_delta += h_val.y * k_vec.y;
                    v_delta += h_val.z * k_vec.z;
                    v_delta += h_val.w * k_vec.w;

#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
                    if constexpr (IS_KDA) {
                        #pragma unroll
                        for (int offset = 16; offset > 0; offset /= 2)
                            v_delta += __shfl_xor_sync(0xffffffff, v_delta, offset);
                    } else
#endif
                    {
                        #pragma unroll
                        for (int offset = 16; offset > 0; offset /= 2)
                            v_delta += __shfl_down_sync(0xffffffff, v_delta, offset);
                        v_delta = __shfl_sync(0xffffffff, v_delta, 0);
                    }

                    float v_new = (v_val - v_delta) * b_beta;

                    h_val.x += k_vec.x * v_new;
                    h_val.y += k_vec.y * v_new;
                    h_val.z += k_vec.z * v_new;
                    h_val.w += k_vec.w * v_new;

                    if (step_state_buf != nullptr) {
                        int64_t cache_offset = step_state_slot * step_state_slot_stride + i_hv * 16384;
                        k_last_store_state4(step_state_buf + cache_offset + v_col * 128 + k_idx, h_val);
                    }

                    float o_val = .0f;
                    o_val += h_val.x * q_vec.x;
                    o_val += h_val.y * q_vec.y;
                    o_val += h_val.z * q_vec.z;
                    o_val += h_val.w * q_vec.w;

                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2) o_val += __shfl_down_sync(0xffffffff, o_val, offset);

                    if (lane_id == 0) {
                        o[t_idx * HV * 128 + i_hv * 128 + v_col] = static_cast<scalar_t>(o_val);
                    }

                    h_vals[v_i] = h_val;
                }

                // Flush async pipeline after first timestep or eagle tree reload
                if ((t == 0 && h0_idx >= 0) || need_eagle_reload) {
                    cp_async_wait<0>();
                }
            }

            // Write final states back
            if (!disable_state_update && h0_idx >= 0) {
                #pragma unroll
                for (int v_i = 0; v_i < V_ITERS; ++v_i) {
                    k_last_store_state4(h0_cta_base + hv_step * 16384 + (warp_id + v_i * WARP_NUM) * 128, h_vals[v_i]);
                }
            }
        }
    }
    cp_async_wait<0>();
}

// KDA row-specialized Decode and linear Verify share these kernels across
// PPU generations and packed/nonpacked activation views.
namespace pla::k_last {

using BF16 = __ppu_bfloat16;
constexpr int kD = 128, kStages = 4, kStateElems = kD*kD;
constexpr int kTallRowSplits = 4;

#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
// Keep 16 contiguous bytes per lane with an explicit cache-global policy.
__device__ __forceinline__ float warp_sum_all(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
}

__device__ __forceinline__ float warp_sum_lane0(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(0xffffffff, x, offset);
    }
    return x;
}

__device__ __forceinline__ void half_warp_sum_all_pair(float &x0, float &x1) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        x0 += __shfl_xor_sync(0xffffffff, x0, offset, 16);
        x1 += __shfl_xor_sync(0xffffffff, x1, offset, 16);
    }
}

__device__ __forceinline__ void half_warp_sum_lane0_pair(float &x0, float &x1) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        x0 += __shfl_down_sync(0xffffffff, x0, offset, 16);
        x1 += __shfl_down_sync(0xffffffff, x1, offset, 16);
    }
}


__device__ __forceinline__ void store_float4_global_cg(float *ptr, float4 value) {
#ifdef __HGGC_ARCH__
    __stcg(reinterpret_cast<float4 *>(ptr), value);
#else
    *reinterpret_cast<float4 *>(ptr) = value;
#endif
}

template <bool CacheGlobal = false>
__device__ __forceinline__ void store_bf16_state8_global(BF16 *ptr, float4 lo, float4 hi) {
    __ppu_bfloat162 x0 = PLA_FLOATS2BF162_RN(lo.x, lo.y);
    __ppu_bfloat162 x1 = PLA_FLOATS2BF162_RN(lo.z, lo.w);
    __ppu_bfloat162 x2 = PLA_FLOATS2BF162_RN(hi.x, hi.y);
    __ppu_bfloat162 x3 = PLA_FLOATS2BF162_RN(hi.z, hi.w);
    uint4 raw = make_uint4(*reinterpret_cast<uint32_t *>(&x0), *reinterpret_cast<uint32_t *>(&x1),
                           *reinterpret_cast<uint32_t *>(&x2), *reinterpret_cast<uint32_t *>(&x3));
    if constexpr (CacheGlobal) __stcg(reinterpret_cast<uint4 *>(ptr), raw);
    else *reinterpret_cast<uint4 *>(ptr) = raw;
}

// Reuse the existing generation-specific AIU encoder. Rows remain dense;
// source offsets and the padded destination pitch are explicit layout parameters.
template <typename StateT, int Rows, int StatePitch = kD, int SourceRows = kD>
__device__ __forceinline__ void aiu_load_rows(StateT *smem, StateT const *gmem, int row_offset = 0) {
    ppu_aiu_load<StatePitch, Rows, 1, kD, SourceRows, 1,
        int64_t(kD) * sizeof(StateT), int64_t(SourceRows) * kD * sizeof(StateT),
        sizeof(StateT) == sizeof(float)>(smem, gmem, 0, row_offset, 0);
}

__device__ __forceinline__ void warp_sum_all_pair(float &x0, float &x1) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x0 += __shfl_xor_sync(0xffffffff, x0, offset);
        x1 += __shfl_xor_sync(0xffffffff, x1, offset);
    }
}

__device__ __forceinline__ void warp_sum_lane0_pair(float &x0, float &x1) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x0 += __shfl_down_sync(0xffffffff, x0, offset);
        x1 += __shfl_down_sync(0xffffffff, x1, offset);
    }
}

__device__ __forceinline__ float decay_factor(float gate, float dt, float exp_A, float lower_bound,
                               bool use_lower_bound, float softplus_beta, float softplus_threshold) {
    float x = gate + dt;
    if (use_lower_bound) {
        // Kimi K3 safe gate: lower_bound * sigmoid(exp(A_log) * x).
        return __expf(lower_bound * __ppu_sgmdf(exp_A * x));
    }
    float bx = softplus_beta * x;
    float softplus = bx <= softplus_threshold ? __logf(1.0f + __expf(bx)) / softplus_beta : x;
    return __expf(-exp_A * softplus);
}

__device__ __forceinline__ void cp_async_fence_all() {
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("ppu.cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
    asm volatile("ppu.cp.async.cg.shared.global.LLC::128B [%0], [%1], 16;"
                 :: "r"(address), "l"(global));
}

#endif

template <typename StateT, bool kUseBulkAiu, int NumWarps, int RowSplits = 1,
          int StatePitch = kD, bool Normalize = true>
__device__ __forceinline__ void decode_rows(
    const BF16* __restrict__ q_input,
    const BF16* __restrict__ k_input,
    const BF16* __restrict__ v_input,
    const BF16* __restrict__ gate,
    const BF16* __restrict__ beta,
    const BF16* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    StateT* __restrict__ state,
    BF16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    int64_t state_slot_stride,
    int q_stride,
    int k_stride,
    int v_stride,
    int gate_stride,
    int beta_stride,
    int H,
    int state_slots,
    int tokens,
    float scale,
    float lower_bound,
    float softplus_threshold,
    bool use_lower_bound,
    bool is_sglang) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
    static_assert(StatePitch >= kD && (StatePitch * sizeof(StateT)) % 16 == 0);
    static_assert(kUseBulkAiu || StatePitch == kD);
    // BF16 padded tiles keep the low/high packets in contiguous planes.
    constexpr bool TwoPlaneParameters = sizeof(StateT) == sizeof(BF16) &&
        kUseBulkAiu && NumWarps == 8 && StatePitch == 136;
    constexpr int kWarps = NumWarps;
    constexpr int kRowsPerHead = kD / RowSplits;
    constexpr int kRowsPerWarp = kRowsPerHead / kWarps;
    constexpr bool kHalfWarpRows = sizeof(StateT) == sizeof(BF16) || (kUseBulkAiu && kRowsPerHead <= 16);
    constexpr int kRowsPerBulkGroup = 4 * kWarps;
    static_assert(!kUseBulkAiu || (kHalfWarpRows && kRowsPerHead % kRowsPerBulkGroup == 0));
    constexpr int kBulkGroupsPerHead = kRowsPerHead / kRowsPerBulkGroup;
    int const batch = blockIdx.z;
    int const head = blockIdx.y;
    int const warp = threadIdx.y;
    int const lane = threadIdx.x;
    int const tid = warp * 32 + lane;
    int const k0 = lane * 4;
    // The half-warp consumer owns two four-float packets. Put the low/high
    // packets in separate 64-float planes so each vector load is contiguous
    // across its 16 logical lanes; normalization/gate values stay unchanged.
    int const parameter_k0 = TwoPlaneParameters ? (lane >> 1) * 4 + (lane & 1) * 64 : k0;
    int const row_base = blockIdx.x * kRowsPerHead;
    int const slot = state_indices[batch];
    int const head_offset = head * kD;
    const bool readable_state = (is_sglang ? slot >= 0 : slot > 0) && slot < state_slots;

    extern __shared__ float smem[];
    StateT *sm_state = reinterpret_cast<StateT *>(smem);
    constexpr int kStateRows = kUseBulkAiu ? kRowsPerHead : kStages * kWarps;
    float *sm_q = reinterpret_cast<float *>(sm_state + kStateRows * StatePitch);
    float *sm_k = sm_q + kD;
    BF16 *sm_v = reinterpret_cast<BF16 *>(sm_k + kD);
    float *sm_decay = reinterpret_cast<float *>(sm_v + kD);
    float *sm_beta = sm_decay + kD;

    StateT *state_head = state;
    if (readable_state)
        state_head += int64_t(slot) * state_slot_stride + int64_t(head) * kStateElems;

    // Pool addressing is independent of token addressing. Start the valid
    // state read first, overlapping the device prefix loads and input setup.
    if (readable_state) {
        if constexpr (kUseBulkAiu) {
            // Split the 128 state rows across resident CTAs.  Each CTA issues one
            // contiguous AIU descriptor, halving its shared footprint while
            // preserving full-width row traffic and the total recurrence warps.
            if (warp == 0)
                aiu_load_rows<StateT, kRowsPerHead, StatePitch>(sm_state, state_head, row_base);
            cp_async_fence_all();
        } else {
            // Seed every resident rolling stage with one contiguous AIU transfer.
            if (warp == 0) {
                aiu_load_rows<StateT, kStages * kWarps>(sm_state, state_head, row_base);
            }
            #pragma unroll
            for (int i = 0; i < kStages; ++i)
                cp_async_fence_all();
        }

    }

    const int token = cu_seqlens ? cu_seqlens[batch] : batch;
    const int end = cu_seqlens ? cu_seqlens[batch + 1] : token + 1;
    const bool invalid_span = token < 0 || end < token || end - token > 1 || end > tokens;
    if (invalid_span || token == end) {
        // Even an empty or rejected request must drain its early state
        // copy before the CTA releases the shared allocation.
        cp_async_wait_all<0>();
        __ppu_barrier_sync_defer(0, kWarps * 32, 1);
        if (invalid_span) __trap();
        return;
    }

    if (is_sglang ? slot < 0 : slot <= 0) {
        if (tid < kRowsPerHead) {
            out[(token * H + head) * kD + row_base + tid] = BF16(0.0f);
        }
        return;
    }

    if (slot >= state_slots) { __trap(); return; }

    // Four independent producer warps overlap all scalar/vector preparation:
    // Q norm, K norm, KDA decay+beta, and V staging.
    if (warp == 0 || warp == 1) {
        const auto *input = static_cast<const BF16*>(warp == 0 ? q_input : k_input);
        BF16 const *src = input + int64_t(token) * (warp == 0 ? q_stride : k_stride) + head_offset;
        float4 x = k_last_load_state4(src + k0);
        float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        float inv_norm = Normalize ? rsqrtf(warp_sum_all(sq) + 1.0e-6f) : 1.f;
        if (warp == 0)
            inv_norm *= scale;
        x.x *= inv_norm;
        x.y *= inv_norm;
        x.z *= inv_norm;
        x.w *= inv_norm;
        *reinterpret_cast<float4 *>((warp == 0 ? sm_q : sm_k) + parameter_k0) = x;
    } else if (warp == 2) {
        float exp_A = __shfl_sync(0xffffffff, lane == 0 ? __expf(A_log[head]) : 0.0f, 0);
        float4 g = k_last_load_state4(gate + int64_t(token) * gate_stride + head_offset + k0);
        float4 dt = k_last_load_state4(dt_bias + head_offset + k0);
        float4 d = make_float4(decay_factor(g.x, dt.x, exp_A, lower_bound, use_lower_bound, lower_bound, softplus_threshold),
                               decay_factor(g.y, dt.y, exp_A, lower_bound, use_lower_bound, lower_bound, softplus_threshold),
                               decay_factor(g.z, dt.z, exp_A, lower_bound, use_lower_bound, lower_bound, softplus_threshold),
                               decay_factor(g.w, dt.w, exp_A, lower_bound, use_lower_bound, lower_bound, softplus_threshold));
        *reinterpret_cast<float4 *>(sm_decay + parameter_k0) = d;
        if (lane == 0) {
            sm_beta[0] = __ppu_sgmdf(float(beta[int64_t(token) * beta_stride + head]));
        }
    } else if (warp == 3 && lane * 4 < kRowsPerHead) {
        int const v_offset = row_base + lane * 4;
        BF16 const *src_v = static_cast<const BF16*>(v_input) + int64_t(token)*v_stride + head_offset + v_offset;
        *reinterpret_cast<uint2 *>(sm_v + v_offset) = *reinterpret_cast<uint2 const *>(src_v);
    }
    if constexpr (kUseBulkAiu) cp_async_wait_all<0>();
    // One join publishes completed bulk copies and the input producer stores.
    __ppu_barrier_sync_defer(0, kWarps * 32, 1);

    float4 q = *reinterpret_cast<float4 const *>(sm_q + k0);
    float4 k = *reinterpret_cast<float4 const *>(sm_k + k0);
    float4 decay = *reinterpret_cast<float4 const *>(sm_decay + k0);
    float beta_value = sm_beta[0];

    if constexpr (kUseBulkAiu) {
        int half = 0;
        int half_lane = 0;
        int col0 = 0;
        float4 q0_invariant, q1_invariant;
        float4 k0_invariant, k1_invariant;
        float4 d0_invariant, d1_invariant;
        constexpr bool kCacheHalfParameters =
            kHalfWarpRows && (RowSplits == 1 || sizeof(StateT) == sizeof(BF16));
        if constexpr (kCacheHalfParameters) {
            half = lane >> 4;
            half_lane = lane & 15;
            col0 = half_lane * 8;
            q0_invariant =
                *reinterpret_cast<float4 const *>(sm_q + (TwoPlaneParameters ? col0 / 2 : col0));
            q1_invariant = *reinterpret_cast<float4 const *>(
                sm_q + (TwoPlaneParameters ? col0 / 2 + 64 : col0 + 4));
            k0_invariant =
                *reinterpret_cast<float4 const *>(sm_k + (TwoPlaneParameters ? col0 / 2 : col0));
            k1_invariant = *reinterpret_cast<float4 const *>(
                sm_k + (TwoPlaneParameters ? col0 / 2 + 64 : col0 + 4));
            d0_invariant = *reinterpret_cast<float4 const *>(
                sm_decay + (TwoPlaneParameters ? col0 / 2 : col0));
            d1_invariant = *reinterpret_cast<float4 const *>(
                sm_decay + (TwoPlaneParameters ? col0 / 2 + 64 : col0 + 4));
        } else if constexpr (kHalfWarpRows) {
            half = lane >> 4;
            half_lane = lane & 15;
            col0 = half_lane * 8;
        }
        #pragma unroll
        for (int group = 0; group < kBulkGroupsPerHead; ++group) {
            if constexpr (kHalfWarpRows) {
                int const row0 = row_base + group * kRowsPerBulkGroup + warp * 2 + half;
                int const row1 = row0 + 2 * kWarps;
                float4 q0, q1, k0v, k1v, d0, d1;
                if constexpr (kCacheHalfParameters) {
                    q0 = q0_invariant;
                    q1 = q1_invariant;
                    k0v = k0_invariant;
                    k1v = k1_invariant;
                    d0 = d0_invariant;
                    d1 = d1_invariant;
                } else {
                    q0 = *reinterpret_cast<float4 const *>(sm_q +
                                                           (TwoPlaneParameters ? col0 / 2 : col0));
                    q1 = *reinterpret_cast<float4 const *>(
                        sm_q + (TwoPlaneParameters ? col0 / 2 + 64 : col0 + 4));
                    k0v = *reinterpret_cast<float4 const *>(sm_k +
                                                            (TwoPlaneParameters ? col0 / 2 : col0));
                    k1v = *reinterpret_cast<float4 const *>(
                        sm_k + (TwoPlaneParameters ? col0 / 2 + 64 : col0 + 4));
                    d0 = *reinterpret_cast<float4 const *>(sm_decay +
                                                           (TwoPlaneParameters ? col0 / 2 : col0));
                    d1 = *reinterpret_cast<float4 const *>(
                        sm_decay + (TwoPlaneParameters ? col0 / 2 + 64 : col0 + 4));
                }
                StateT *state_ptr0 =
                    sm_state + (group * kRowsPerBulkGroup + warp * 2 + half) * StatePitch + col0;
                StateT *state_ptr1 = state_ptr0 + 2 * kWarps * StatePitch;
                float4 h00 = k_last_load_state4(state_ptr0);
                float4 h01 = k_last_load_state4(state_ptr0 + 4);
                float4 h10 = k_last_load_state4(state_ptr1);
                float4 h11 = k_last_load_state4(state_ptr1 + 4);

                h00.x *= d0.x;
                h00.y *= d0.y;
                h00.z *= d0.z;
                h00.w *= d0.w;
                h01.x *= d1.x;
                h01.y *= d1.y;
                h01.z *= d1.z;
                h01.w *= d1.w;
                h10.x *= d0.x;
                h10.y *= d0.y;
                h10.z *= d0.z;
                h10.w *= d0.w;
                h11.x *= d1.x;
                h11.y *= d1.y;
                h11.z *= d1.z;
                h11.w *= d1.w;

                float hk0 = h00.x * k0v.x + h00.y * k0v.y + h00.z * k0v.z + h00.w * k0v.w +
                            h01.x * k1v.x + h01.y * k1v.y + h01.z * k1v.z + h01.w * k1v.w;
                float hk1 = h10.x * k0v.x + h10.y * k0v.y + h10.z * k0v.z + h10.w * k0v.w +
                            h11.x * k1v.x + h11.y * k1v.y + h11.z * k1v.z + h11.w * k1v.w;
                half_warp_sum_all_pair(hk0, hk1);
                float const v_new0 = (float(sm_v[row0]) - hk0) * beta_value;
                float const v_new1 = (float(sm_v[row1]) - hk1) * beta_value;

                h00.x += k0v.x * v_new0;
                h00.y += k0v.y * v_new0;
                h00.z += k0v.z * v_new0;
                h00.w += k0v.w * v_new0;
                h01.x += k1v.x * v_new0;
                h01.y += k1v.y * v_new0;
                h01.z += k1v.z * v_new0;
                h01.w += k1v.w * v_new0;
                h10.x += k0v.x * v_new1;
                h10.y += k0v.y * v_new1;
                h10.z += k0v.z * v_new1;
                h10.w += k0v.w * v_new1;
                h11.x += k1v.x * v_new1;
                h11.y += k1v.y * v_new1;
                h11.z += k1v.z * v_new1;
                h11.w += k1v.w * v_new1;

                if constexpr (sizeof(StateT) == sizeof(BF16)) {
                    store_bf16_state8_global(state_head + row0 * kD + col0, h00, h01);
                    store_bf16_state8_global(state_head + row1 * kD + col0, h10, h11);
                } else {
                    k_last_store_state4(state_head + row0 * kD + col0, h00);
                    k_last_store_state4(state_head + row0 * kD + col0 + 4, h01);
                    k_last_store_state4(state_head + row1 * kD + col0, h10);
                    k_last_store_state4(state_head + row1 * kD + col0 + 4, h11);
                }

                float hq0 = h00.x * q0.x + h00.y * q0.y + h00.z * q0.z + h00.w * q0.w +
                            h01.x * q1.x + h01.y * q1.y + h01.z * q1.z + h01.w * q1.w;
                float hq1 = h10.x * q0.x + h10.y * q0.y + h10.z * q0.z + h10.w * q0.w +
                            h11.x * q1.x + h11.y * q1.y + h11.z * q1.z + h11.w * q1.w;
                half_warp_sum_lane0_pair(hq0, hq1);
                if (half_lane == 0) {
                    out[(token * H + head) * kD + row0] = BF16(hq0);
                    out[(token * H + head) * kD + row1] = BF16(hq1);
                }
            }
        }
    } else {
        #pragma unroll
        for (int v_pair = 0; v_pair < kRowsPerWarp; v_pair += 2) {
            int const stage0 = v_pair % kStages;
            int const stage1 = (v_pair + 1) % kStages;
            int const row0 = row_base + v_pair * kWarps + warp;
            int const row1 = row0 + kWarps;
            cp_async_wait_all<kStages - 2>();
            if (v_pair == 0) {
                __ppu_barrier_sync_defer(0, kWarps * 32, 1);
            }

            float *stage_ptr0 = sm_state + (stage0 * kWarps + warp) * kD + k0;
            float *stage_ptr1 = sm_state + (stage1 * kWarps + warp) * kD + k0;
            float4 h0 = *reinterpret_cast<float4 const *>(stage_ptr0);
            float4 h1 = *reinterpret_cast<float4 const *>(stage_ptr1);
            h0.x *= decay.x;
            h0.y *= decay.y;
            h0.z *= decay.z;
            h0.w *= decay.w;
            h1.x *= decay.x;
            h1.y *= decay.y;
            h1.z *= decay.z;
            h1.w *= decay.w;

            float hk0 = h0.x * k.x + h0.y * k.y + h0.z * k.z + h0.w * k.w;
            float hk1 = h1.x * k.x + h1.y * k.y + h1.z * k.z + h1.w * k.w;
            warp_sum_all_pair(hk0, hk1);
            float const v_new0 = (float(sm_v[row0]) - hk0) * beta_value;
            float const v_new1 = (float(sm_v[row1]) - hk1) * beta_value;

            int const next0 = v_pair + kStages;
            int const next1 = next0 + 1;
            if (next0 < kRowsPerWarp) {
                // Both state reads must finish before the pair of stages is reused.
                __ppu_wait_tsmcnt(0);
                float const *src0 = state_head + (row_base + next0 * kWarps + warp) * kD + k0;
                copy16(stage_ptr0, src0);
            }
            cp_async_fence_all();
            if (next1 < kRowsPerWarp) {
                float const *src1 = state_head + (row_base + next1 * kWarps + warp) * kD + k0;
                copy16(stage_ptr1, src1);
            }
            cp_async_fence_all();

            h0.x += k.x * v_new0;
            h0.y += k.y * v_new0;
            h0.z += k.z * v_new0;
            h0.w += k.w * v_new0;
            h1.x += k.x * v_new1;
            h1.y += k.y * v_new1;
            h1.z += k.z * v_new1;
            h1.w += k.w * v_new1;
            if constexpr (RowSplits == kTallRowSplits) {
                store_float4_global_cg(state_head + row0 * kD + k0, h0);
                store_float4_global_cg(state_head + row1 * kD + k0, h1);
            } else {
                k_last_store_state4(state_head + row0 * kD + k0, h0);
                k_last_store_state4(state_head + row1 * kD + k0, h1);
            }

            float hq0 = h0.x * q.x + h0.y * q.y + h0.z * q.z + h0.w * q.w;
            float hq1 = h1.x * q.x + h1.y * q.y + h1.z * q.z + h1.w * q.w;
            warp_sum_lane0_pair(hq0, hq1);
            if (lane == 0) {
                out[(token * H + head) * kD + row0] = BF16(hq0);
                out[(token * H + head) * kD + row1] = BF16(hq1);
            }
        }
        cp_async_wait_all<0>();
    }
#endif
}

template <typename StateT, bool kUseBulkAiu, int NumWarps, int RowSplits = 1,
          int StatePitch = kD, bool Normalize = true>
__global__ void k_last_decode_rows_kernel(
    const BF16* __restrict__ q_input,
    const BF16* __restrict__ k_input,
    const BF16* __restrict__ v_input,
    const BF16* __restrict__ gate,
    const BF16* __restrict__ beta,
    const BF16* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    StateT* __restrict__ state,
    BF16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    int64_t state_slot_stride,
    int q_stride,
    int k_stride,
    int v_stride,
    int gate_stride,
    int beta_stride,
    int H,
    int state_slots,
    int tokens,
    float scale,
    float lower_bound,
    float softplus_threshold,
    bool use_lower_bound,
    bool is_sglang) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
    decode_rows<StateT, kUseBulkAiu, NumWarps, RowSplits, StatePitch, Normalize>(
        q_input, k_input, v_input, gate, beta, dt_bias, A_log, state, out,
        cu_seqlens, state_indices, state_slot_stride, q_stride, k_stride, v_stride,
        gate_stride, beta_stride, H, state_slots, tokens, scale, lower_bound,
        softplus_threshold, use_lower_bound, is_sglang);
#endif
}

constexpr int kWarps = 4;

template <int Rows> struct VerifyScratch {
    static constexpr int kFloatStride = Rows == 32 ? kD + 4 : kD;
    static constexpr int kPayloadBytes =
        sizeof(float) * (3 * kFloatStride + 4) + sizeof(BF16) * Rows;
    static constexpr int kStrideBytes = (kPayloadBytes + 15) & ~15;
    float *q;
    float *k;
    float *decay;
    float *beta;
    BF16 *v;
};

#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)

__device__ __forceinline__ float half_warp_sum_all(float x) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, 16);
    }
    return x;
}

__device__ __forceinline__ float half_warp_sum_lane0(float x) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(0xffffffff, x, offset, 16);
    }
    return x;
}


template <int Rows>
__device__ __forceinline__ VerifyScratch<Rows> get_verify_scratch(unsigned char *raw_smem, int token) {
    unsigned char *base = raw_smem + (token & 1) * VerifyScratch<Rows>::kStrideBytes;
    float *q = reinterpret_cast<float *>(base);
    float *k = q + VerifyScratch<Rows>::kFloatStride;
    float *decay = k + VerifyScratch<Rows>::kFloatStride;
    float *beta = decay + VerifyScratch<Rows>::kFloatStride;
    BF16 *v = reinterpret_cast<BF16 *>(beta + 4);
    return {q, k, decay, beta, v};
}

// State tiles are copied by the AIU into ordinary shared memory.  Do
// not use an AIU swizzled destination here: the recurrent loop needs scalar
// element addressing for the same tile at every verify step.

template <int Rows>
__device__ __forceinline__ void
produce_token(BF16 const *q, BF16 const *k, BF16 const *v, BF16 const *gate, BF16 const *beta,
              float const *dt_bias, float exp_A, float scale, float lower_bound, int token,
              int head, int H, int64_t q_token_stride, int64_t k_token_stride,
              int64_t v_token_stride, int64_t gate_token_stride, int row_base, int warp, int lane,
              float *sm_q, float *sm_k, float *sm_decay, float *sm_beta, BF16 *sm_v) {
    // The caller passes token as the already packed B*T token index.
    int64_t const q_base = int64_t(token) * q_token_stride + head * kD;
    int64_t const k_base = int64_t(token) * k_token_stride + head * kD;
    int64_t const v_base = int64_t(token) * v_token_stride + head * kD;
    int64_t const gate_base = int64_t(token) * gate_token_stride + head * kD;
    if (warp == 0) {
        // Run the independent Q and K reductions in the two 16-lane groups.
        // This frees a second warp for the SFU-heavy gate/decay transform.
        int const half = lane >> 4;
        int const half_lane = lane & 15;
        int const col = half_lane * 8;
        BF16 const *src = half == 0 ? q + q_base : k + k_base;
        float *dst = half == 0 ? sm_q : sm_k;
        float4 x0 = k_last_load_state4(src + col);
        float4 x1 = k_last_load_state4(src + col + 4);
        float sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w + x1.x * x1.x +
                   x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
        float inv = rsqrtf(half_warp_sum_all(sq) + 1.0e-6f);
        inv *= half == 0 ? scale : 1.0f;
        x0.x *= inv;
        x0.y *= inv;
        x0.z *= inv;
        x0.w *= inv;
        x1.x *= inv;
        x1.y *= inv;
        x1.z *= inv;
        x1.w *= inv;
        *reinterpret_cast<float4 *>(dst + col) = x0;
        *reinterpret_cast<float4 *>(dst + col + 4) = x1;
    } else if (warp == 1 || warp == 2) {
        int const col = (warp - 1) * 64 + lane * 2;
        float2 a = TypeConverter<BF16>::convert(*reinterpret_cast<uint32_t const *>(gate + gate_base + col));
        float2 dt = *reinterpret_cast<float2 const *>(dt_bias + head * kD + col);
        float2 d = make_float2(__expf(lower_bound * __ppu_sgmdf(exp_A * (a.x + dt.x))),
                               __expf(lower_bound * __ppu_sgmdf(exp_A * (a.y + dt.y))));
        *reinterpret_cast<float2 *>(sm_decay + col) = d;
        if (warp == 1 && lane == 0) {
            sm_beta[0] = __ppu_sgmdf(float(beta[token * H + head]));
        }
    } else if (warp == 3) {
        // The scratch tail is 16-byte aligned without increasing its rounded
        // allocation, so copy eight BF16 V values per active lane.
        if (lane < Rows / 8) {
            int const row = lane * 8;
            *reinterpret_cast<uint4 *>(sm_v + row) =
                *reinterpret_cast<uint4 const *>(v + v_base + row_base + row);
        }
    }
}

#endif

template <typename StateT, int RowSplits>
__device__ __forceinline__ void verify_rows(
    const BF16* __restrict__ q,
    const BF16* __restrict__ k,
    const BF16* __restrict__ v,
    const BF16* __restrict__ gate,
    const BF16* __restrict__ beta,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const StateT* __restrict__ state,
    StateT* __restrict__ intermediate_states,
    BF16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ intermediate_state_indices,
    int64_t state_slot_stride,
    int64_t intermediate_slot_stride,
    int64_t intermediate_step_stride,
    int q_token_stride,
    int k_token_stride,
    int v_token_stride,
    int gate_token_stride,
    int H,
    int max_steps,
    int tokens,
    int state_slots,
    int intermediate_slots,
    float scale,
    float lower_bound) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
    constexpr int kRows = kD / RowSplits;
    int const batch = blockIdx.z;
    int const head = blockIdx.y;
    int const row_base = blockIdx.x * kRows;
    int const warp = threadIdx.y;
    int const lane = threadIdx.x;
    int const tid = warp * 32 + lane;
    int const col = lane * 4;
    const int token_begin = cu_seqlens ? cu_seqlens[batch] : batch * max_steps;
    const int token_end = cu_seqlens ? cu_seqlens[batch + 1] : token_begin + max_steps;
    const int T = token_end - token_begin;
    if (token_begin < 0 || token_end < token_begin || token_end > tokens || T > max_steps) {
        __trap(); return;
    }
    if (T == 0) return;
    int const slot = state_indices[batch];
    int const intermediate_slot = intermediate_state_indices[batch];
    constexpr bool kDoubleScratch = sizeof(StateT) == sizeof(BF16) && RowSplits == 4;

    extern __shared__ unsigned char raw_smem[];
    StateT *sm_state = reinterpret_cast<StateT *>(raw_smem);
    // The state tile is needed only for the initial AIU load. Once every warp
    // has moved its rows into registers, reuse the allocation for two aligned
    // producer-scratch stages.

    if (slot < 0) {
        for (int t = 0; t < T; ++t) {
            BF16 *out_token = out + ((token_begin + t) * H + head) * kD;
            for (int d = tid; d < kRows; d += kWarps * 32)
                out_token[row_base + d] = BF16(0.0f);
        }
        return;
    }

    if (slot >= state_slots || intermediate_slot >= intermediate_slots) {
        __trap(); return;
    }

    StateT const *state_head =
        state + int64_t(slot) * state_slot_stride + int64_t(head) * kD * kD + row_base * kD;
    if (warp == 0)
        aiu_load_rows<StateT, kRows, kD, kRows>(sm_state, state_head);
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __ppu_barrier_sync_defer(0, kWarps * 32, 1);

    if constexpr (sizeof(StateT) == sizeof(BF16) && RowSplits == 16) {
        // The eight-row tile gives each warp exactly two rows. Assign one row
        // to each 16-lane group so the register footprint stays identical to
        // the full-warp path while reductions and BF16 stores become wider.
        int const half = lane >> 4;
        int const half_lane = lane & 15;
        int const col0 = half_lane * 8;
        int const row = warp * 2 + half;
        float4 h0 = k_last_load_state4(sm_state + row * kD + col0);
        float4 h1 = k_last_load_state4(sm_state + row * kD + col0 + 4);
        __ppu_barrier_sync_defer(0, kWarps * 32, 1);

        float const exp_A = __shfl_sync(0xffffffff, lane == 0 ? __expf(A_log[head]) : 0.0f, 0);
        for (int t = 0; t < T; ++t) {
            auto scratch = get_verify_scratch<kRows>(raw_smem, kDoubleScratch ? t : 0);
            float *sm_q = scratch.q;
            float *sm_k = scratch.k;
            float *sm_decay = scratch.decay;
            float *sm_beta = scratch.beta;
            BF16 *sm_v = scratch.v;
            produce_token<kRows>(q, k, v, gate, beta, dt_bias, exp_A, scale, lower_bound,
                                 token_begin + t, head, H, q_token_stride, k_token_stride,
                                 v_token_stride, gate_token_stride, row_base, warp, lane, sm_q,
                                 sm_k, sm_decay, sm_beta, sm_v);
            __ppu_barrier_sync_defer(0, kWarps * 32, 1);

            float4 q0 = *reinterpret_cast<float4 const *>(sm_q + col0);
            float4 q1 = *reinterpret_cast<float4 const *>(sm_q + col0 + 4);
            float4 k0 = *reinterpret_cast<float4 const *>(sm_k + col0);
            float4 k1 = *reinterpret_cast<float4 const *>(sm_k + col0 + 4);
            float4 d0 = *reinterpret_cast<float4 const *>(sm_decay + col0);
            float4 d1 = *reinterpret_cast<float4 const *>(sm_decay + col0 + 4);
            float const beta_value = sm_beta[0];
            h0.x *= d0.x;
            h0.y *= d0.y;
            h0.z *= d0.z;
            h0.w *= d0.w;
            h1.x *= d1.x;
            h1.y *= d1.y;
            h1.z *= d1.z;
            h1.w *= d1.w;
            float hk = h0.x * k0.x + h0.y * k0.y + h0.z * k0.z + h0.w * k0.w + h1.x * k1.x +
                       h1.y * k1.y + h1.z * k1.z + h1.w * k1.w;
            hk = half_warp_sum_all(hk);
            float const v_new = (float(sm_v[row]) - hk) * beta_value;

            h0.x += k0.x * v_new;
            h0.y += k0.y * v_new;
            h0.z += k0.z * v_new;
            h0.w += k0.w * v_new;
            h1.x += k1.x * v_new;
            h1.y += k1.y * v_new;
            h1.z += k1.z * v_new;
            h1.w += k1.w * v_new;
            if (intermediate_slot >= 0) {
                BF16 *checkpoint_head = reinterpret_cast<BF16 *>(
                    intermediate_states + int64_t(intermediate_slot) * intermediate_slot_stride +
                    int64_t(t) * intermediate_step_stride + int64_t(head) * kD * kD +
                    row_base * kD);
                store_bf16_state8_global<true>(checkpoint_head + row * kD + col0, h0, h1);
            }
            float hq = h0.x * q0.x + h0.y * q0.y + h0.z * q0.z + h0.w * q0.w + h1.x * q1.x +
                       h1.y * q1.y + h1.z * q1.z + h1.w * q1.w;
            hq = half_warp_sum_lane0(hq);
            if (half_lane == 0) {
                out[((token_begin + t) * H + head) * kD + row_base + row] = BF16(hq);
            }
            if constexpr (!kDoubleScratch)
                __ppu_barrier_sync_defer(0, kWarps * 32, 1);
        }
    } else if constexpr (sizeof(StateT) == sizeof(BF16) && (RowSplits == 4 || RowSplits == 8)) {
        // Two independent 16-lane groups share each warp. Each lane owns eight
        // contiguous columns for two rows, preserving the original per-thread
        // FP32 state count while halving shuffle depth and issuing natural
        // aligned 16-byte BF16 checkpoint packets.
        constexpr int kRowsPerWarp = kRows / kWarps;
        constexpr int kGroupsPerWarp = kRowsPerWarp / 4;
        int const half = lane >> 4;
        int const half_lane = lane & 15;
        int const col0 = half_lane * 8;
        float4 h00[kGroupsPerWarp];
        float4 h01[kGroupsPerWarp];
        float4 h10[kGroupsPerWarp];
        float4 h11[kGroupsPerWarp];
        #pragma unroll
        for (int group = 0; group < kGroupsPerWarp; ++group) {
            int const row0 = group * 4 * kWarps + warp * 2 + half;
            int const row1 = row0 + 2 * kWarps;
            h00[group] = k_last_load_state4(sm_state + row0 * kD + col0);
            h01[group] = k_last_load_state4(sm_state + row0 * kD + col0 + 4);
            h10[group] = k_last_load_state4(sm_state + row1 * kD + col0);
            h11[group] = k_last_load_state4(sm_state + row1 * kD + col0 + 4);
        }
        __ppu_barrier_sync_defer(0, kWarps * 32, 1);

        float const exp_A = __shfl_sync(0xffffffff, lane == 0 ? __expf(A_log[head]) : 0.0f, 0);
        for (int t = 0; t < T; ++t) {
            auto scratch = get_verify_scratch<kRows>(raw_smem, kDoubleScratch ? t : 0);
            float *sm_q = scratch.q;
            float *sm_k = scratch.k;
            float *sm_decay = scratch.decay;
            float *sm_beta = scratch.beta;
            BF16 *sm_v = scratch.v;
            produce_token<kRows>(q, k, v, gate, beta, dt_bias, exp_A, scale, lower_bound,
                                 token_begin + t, head, H, q_token_stride, k_token_stride,
                                 v_token_stride, gate_token_stride, row_base, warp, lane, sm_q,
                                 sm_k, sm_decay, sm_beta, sm_v);
            __ppu_barrier_sync_defer(0, kWarps * 32, 1);

            float4 q0 = *reinterpret_cast<float4 const *>(sm_q + col0);
            float4 q1 = *reinterpret_cast<float4 const *>(sm_q + col0 + 4);
            float4 k0 = *reinterpret_cast<float4 const *>(sm_k + col0);
            float4 k1 = *reinterpret_cast<float4 const *>(sm_k + col0 + 4);
            float4 d0 = *reinterpret_cast<float4 const *>(sm_decay + col0);
            float4 d1 = *reinterpret_cast<float4 const *>(sm_decay + col0 + 4);
            float const beta_value = sm_beta[0];
            BF16 *checkpoint_head = nullptr;
            if (intermediate_slot >= 0) {
                checkpoint_head = reinterpret_cast<BF16 *>(
                    intermediate_states + int64_t(intermediate_slot) * intermediate_slot_stride +
                    int64_t(t) * intermediate_step_stride + int64_t(head) * kD * kD +
                    row_base * kD);
            }

            #pragma unroll
            for (int group = 0; group < kGroupsPerWarp; ++group) {
                int const row0 = group * 4 * kWarps + warp * 2 + half;
                int const row1 = row0 + 2 * kWarps;
                float4 &x00 = h00[group];
                float4 &x01 = h01[group];
                float4 &x10 = h10[group];
                float4 &x11 = h11[group];
                x00.x *= d0.x;
                x00.y *= d0.y;
                x00.z *= d0.z;
                x00.w *= d0.w;
                x01.x *= d1.x;
                x01.y *= d1.y;
                x01.z *= d1.z;
                x01.w *= d1.w;
                x10.x *= d0.x;
                x10.y *= d0.y;
                x10.z *= d0.z;
                x10.w *= d0.w;
                x11.x *= d1.x;
                x11.y *= d1.y;
                x11.z *= d1.z;
                x11.w *= d1.w;
                float hk0 = x00.x * k0.x + x00.y * k0.y + x00.z * k0.z + x00.w * k0.w +
                            x01.x * k1.x + x01.y * k1.y + x01.z * k1.z + x01.w * k1.w;
                float hk1 = x10.x * k0.x + x10.y * k0.y + x10.z * k0.z + x10.w * k0.w +
                            x11.x * k1.x + x11.y * k1.y + x11.z * k1.z + x11.w * k1.w;
                half_warp_sum_all_pair(hk0, hk1);
                float const v_new0 = (float(sm_v[row0]) - hk0) * beta_value;
                float const v_new1 = (float(sm_v[row1]) - hk1) * beta_value;

                x00.x += k0.x * v_new0;
                x00.y += k0.y * v_new0;
                x00.z += k0.z * v_new0;
                x00.w += k0.w * v_new0;
                x01.x += k1.x * v_new0;
                x01.y += k1.y * v_new0;
                x01.z += k1.z * v_new0;
                x01.w += k1.w * v_new0;
                x10.x += k0.x * v_new1;
                x10.y += k0.y * v_new1;
                x10.z += k0.z * v_new1;
                x10.w += k0.w * v_new1;
                x11.x += k1.x * v_new1;
                x11.y += k1.y * v_new1;
                x11.z += k1.z * v_new1;
                x11.w += k1.w * v_new1;
                if (checkpoint_head != nullptr) {
                    store_bf16_state8_global<true>(checkpoint_head + row0 * kD + col0, x00, x01);
                    store_bf16_state8_global<true>(checkpoint_head + row1 * kD + col0, x10, x11);
                }
                float hq0 = x00.x * q0.x + x00.y * q0.y + x00.z * q0.z + x00.w * q0.w +
                            x01.x * q1.x + x01.y * q1.y + x01.z * q1.z + x01.w * q1.w;
                float hq1 = x10.x * q0.x + x10.y * q0.y + x10.z * q0.z + x10.w * q0.w +
                            x11.x * q1.x + x11.y * q1.y + x11.z * q1.z + x11.w * q1.w;
                half_warp_sum_lane0_pair(hq0, hq1);
                if (half_lane == 0) {
                    out[((token_begin + t) * H + head) * kD + row_base + row0] = BF16(hq0);
                    out[((token_begin + t) * H + head) * kD + row_base + row1] = BF16(hq1);
                }
            }
            if constexpr (!kDoubleScratch)
                __ppu_barrier_sync_defer(0, kWarps * 32, 1);
        }
    } else {
        // Each warp owns a fixed set of V rows for the complete verify chain.
        // Keeping those rows in FP32 registers removes one shared read and one
        // shared write per state element per draft step. It also matches Triton's
        // recurrence semantics: BF16 is used at pool/checkpoint boundaries, while
        // the private chain state remains FP32 between steps.
        constexpr int kRowsPerWarp = kRows / kWarps;
        float4 h_regs[kRowsPerWarp];
        #pragma unroll
        for (int owned = 0; owned < kRowsPerWarp; ++owned) {
            int const row = warp + owned * kWarps;
            h_regs[owned] = k_last_load_state4(sm_state + row * kD + col);
        }
        __ppu_barrier_sync_defer(0, kWarps * 32, 1);

        float const exp_A = __shfl_sync(0xffffffff, lane == 0 ? __expf(A_log[head]) : 0.0f, 0);

        // Load the committed state once. Every subsequent step updates only the
        // private register tile, then stores it to the speculative checkpoint cache.
        for (int t = 0; t < T; ++t) {
            auto scratch = get_verify_scratch<kRows>(raw_smem, kDoubleScratch ? t : 0);
            float *sm_q = scratch.q;
            float *sm_k = scratch.k;
            float *sm_decay = scratch.decay;
            float *sm_beta = scratch.beta;
            BF16 *sm_v = scratch.v;
            produce_token<kRows>(q, k, v, gate, beta, dt_bias, exp_A, scale, lower_bound,
                                 token_begin + t, head, H, q_token_stride, k_token_stride,
                                 v_token_stride, gate_token_stride, row_base, warp, lane, sm_q,
                                 sm_k, sm_decay, sm_beta, sm_v);
            __ppu_barrier_sync_defer(0, kWarps * 32, 1);

            float4 qv = *reinterpret_cast<float4 const *>(sm_q + col);
            float4 kv = *reinterpret_cast<float4 const *>(sm_k + col);
            float4 decay = *reinterpret_cast<float4 const *>(sm_decay + col);
            float const beta_value = sm_beta[0];
            StateT *checkpoint_head = nullptr;
            if (intermediate_slot >= 0) {
                checkpoint_head =
                    intermediate_states + int64_t(intermediate_slot) * intermediate_slot_stride +
                    int64_t(t) * intermediate_step_stride + int64_t(head) * kD * kD + row_base * kD;
            }

            // Each warp owns disjoint V rows.  The recurrence for one V row is
            // independent of every other row, so no inter-CTA synchronization is
            // needed between draft steps.
            #pragma unroll
            for (int owned = 0; owned < kRowsPerWarp; ++owned) {
                int const row = warp + owned * kWarps;
                float4 &h = h_regs[owned];
                h.x *= decay.x;
                h.y *= decay.y;
                h.z *= decay.z;
                h.w *= decay.w;
                float hk = h.x * kv.x + h.y * kv.y + h.z * kv.z + h.w * kv.w;
                hk = warp_sum_all(hk);
                float const v_new = (float(sm_v[row]) - hk) * beta_value;

                h.x += kv.x * v_new;
                h.y += kv.y * v_new;
                h.z += kv.z * v_new;
                h.w += kv.w * v_new;
                if (checkpoint_head != nullptr) {
                    k_last_store_state4(checkpoint_head + row * kD + col, h);
                }
                float hq = h.x * qv.x + h.y * qv.y + h.z * qv.z + h.w * qv.w;
                hq = warp_sum_lane0(hq);
                if (lane == 0) {
                    out[((token_begin + t) * H + head) * kD + row_base + row] = BF16(hq);
                }
            }
            if constexpr (!kDoubleScratch)
                __ppu_barrier_sync_defer(0, kWarps * 32, 1);
        }
    }
#endif
}

template <typename StateT, int RowSplits>
__global__ void k_last_verify_rows_kernel(
    const BF16* __restrict__ q,
    const BF16* __restrict__ k,
    const BF16* __restrict__ v,
    const BF16* __restrict__ gate,
    const BF16* __restrict__ beta,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const StateT* __restrict__ state,
    StateT* __restrict__ intermediate_states,
    BF16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ intermediate_state_indices,
    int64_t state_slot_stride,
    int64_t intermediate_slot_stride,
    int64_t intermediate_step_stride,
    int q_token_stride,
    int k_token_stride,
    int v_token_stride,
    int gate_token_stride,
    int H,
    int max_steps,
    int tokens,
    int state_slots,
    int intermediate_slots,
    float scale,
    float lower_bound) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
    verify_rows<StateT, RowSplits>(q, k, v, gate, beta, A_log, dt_bias, state,
        intermediate_states, out, cu_seqlens, state_indices, intermediate_state_indices,
        state_slot_stride, intermediate_slot_stride, intermediate_step_stride,
        q_token_stride, k_token_stride, v_token_stride, gate_token_stride,
        H, max_steps, tokens, state_slots, intermediate_slots, scale, lower_bound);
#endif
}


}  // namespace pla::k_last
