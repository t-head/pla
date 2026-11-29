// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include "k_last_mtp_streaming.h"
#include "fused_sigmoid_gating_k_last_kernel.cuh"

namespace pla {
namespace {
template <typename Scalar, typename ALog, typename State>
void launch_streaming(
    const void* A_log, const void* a, const void* dt_bias,
    float softplus_beta_or_lower_bound, float softplus_threshold, bool use_lower_bound,
    const void* q, const void* k, const void* v, const void* b,
    void* o, void* h0_source, const int32_t* cu_seqlens,
    void* intermediate_states_buffer,
    const int32_t* h0_indices, const int32_t* intermediate_state_indices,
    int cache_steps, const int64_t* retrieve_parent_token_ptr,
    int stride_retrieve_parent_token_seq, int stride_retrieve_parent_token_token,
    float scale, int T_max,
    int stride_a, int stride_q, int stride_k, int stride_v, int stride_b,
    int64_t h0_slot_stride, int B, int H, int HV, int K, int V,
    bool cache_intermediate_states, bool has_eagle_tree,
    bool use_qk_l2norm, bool disable_state_update,
    const int32_t* num_accepted_tokens, int stride_h0_indices_seq, bool is_sglang,
    bool is_kda, int shared_mem_size, dim3 grid, hggcStream_t stream) {
    auto run = [&](auto lower_bound) {
        auto kernel = fused_sigmoid_gating_delta_kernel<ALog, Scalar,
            K_LAST_STREAM_WARPS, K_LAST_STREAM_BV, 1, K_LAST_STREAM_STAGES,
            true, decltype(lower_bound)::value, true, true, State, true>;
        kernel<<<grid, dim3(32, K_LAST_STREAM_WARPS), shared_mem_size, stream>>>(
            static_cast<const ALog*>(A_log), static_cast<const Scalar*>(a),
            static_cast<const float*>(dt_bias), softplus_beta_or_lower_bound, softplus_threshold,
            static_cast<const Scalar*>(q), static_cast<const Scalar*>(k),
            static_cast<const Scalar*>(v), static_cast<const Scalar*>(b),
            static_cast<Scalar*>(o), static_cast<State*>(h0_source), cu_seqlens,
            static_cast<State*>(intermediate_states_buffer), h0_indices, intermediate_state_indices,
            cache_steps, retrieve_parent_token_ptr,
            stride_retrieve_parent_token_seq, stride_retrieve_parent_token_token,
            scale, T_max, stride_a, stride_q, stride_k, stride_v, stride_b, h0_slot_stride,
            B, H, HV, K, V, cache_intermediate_states, has_eagle_tree,
            use_qk_l2norm, disable_state_update, num_accepted_tokens, stride_h0_indices_seq, is_sglang);
    };
    if (use_lower_bound) run(std::true_type{});
    else run(std::false_type{});
}

template <typename Scalar, typename State>
k_last_launcher_t select_alog(at::ScalarType alog) {
    if (alog == at::ScalarType::Float) return launch_streaming<Scalar, float, State>;
    if (alog == at::ScalarType::Half) return launch_streaming<Scalar, __half, State>;
    if (alog == at::ScalarType::BFloat16) return launch_streaming<Scalar, __ppu_bfloat16, State>;
    return nullptr;
}

template <typename State>
k_last_launcher_t select_scalar(at::ScalarType scalar, at::ScalarType alog) {
    if (scalar == at::ScalarType::Half) return select_alog<__half, State>(alog);
    if (scalar == at::ScalarType::BFloat16) return select_alog<__ppu_bfloat16, State>(alog);
    return nullptr;
}
} // namespace

k_last_launcher_t get_k_last_streaming_launcher(
    at::ScalarType scalar, at::ScalarType alog, at::ScalarType state) {
    if (state == at::ScalarType::Float) return select_scalar<float>(scalar, alog);
    if (state == at::ScalarType::BFloat16) return select_scalar<__ppu_bfloat16>(scalar, alog);
    return nullptr;
}
} // namespace pla
