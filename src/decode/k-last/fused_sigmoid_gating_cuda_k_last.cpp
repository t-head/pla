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

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "../../ppu_torch_stream.h"
#include <hggc_runtime.h>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <variant>

#include "common.cuh"
#include "k_last_shared_layout.h"
#include "k_last_launch.h"
#include "sanity_check.h"
#include "bypass_exec.h"
#include "op_forge_case.h"
#include "sanity_checks.h"
#include <limits>
#include <algorithm>
#include <unordered_set>
#include <unordered_map>
#include "generated/fused_sigmoid_gating_dispatch_k_last.h"
#include "generated/tuned_dispatch.h"


namespace pla {

static int k_last_device_data(int device) {
    static std::array<std::atomic<int>, 64> devices{};
    if (device < 0 || device >= int(devices.size())) return 0;
    int info = devices[device].load(std::memory_order_relaxed);
    if (info == 0) {
        hggcDeviceProp properties{};
        if (hggcGetDeviceProperties(&properties, device) != hggcSuccess)
            throw std::runtime_error("KDA device properties query failed");
        // The low bit selects the TC02 padded state layout; TC01 uses dense rows.
        // Cache capability together with CU count so the hot path makes one query.
        info = properties.major == 8 && properties.multiProcessorCount > 0
            && (properties.minor == 0 || properties.minor == 9)
            ? 2 * properties.multiProcessorCount + int(properties.minor == 9) : -1;
        devices[device].store(info, std::memory_order_relaxed);
    }
    return info;
}

// Plans encode transport and row layouts from capability and logical work.
KLastDecodePlan k_last_decode_plan(int device, int batch, int heads, bool bf16_state,
                                   int fallback_rows) {
    const int info = k_last_device_data(device);
    if (info <= 0) return {};
    const int capacity = info / 2;
    const int pitch = (info & 1) ? 136 : 128;
    auto plan = [=](KLastDecodePlan::Kind kind) { return KLastDecodePlan{kind, pitch}; };
    const int64_t work = int64_t(batch) * heads;
    if (bf16_state) {
        if (3 * work <= capacity) return plan(KLastDecodePlan::Kind::Small);
        return plan(work <= 64 * capacity ? KLastDecodePlan::Kind::BulkSplit : KLastDecodePlan::Kind::BulkWhole);
    }
    if (2 * work < capacity) return plan(KLastDecodePlan::Kind::SmallBulk);
    if (work <= 3 * capacity) return plan(KLastDecodePlan::Kind::Small);
    // A saturated FP32 grid benefits from the existing V-tiled launcher:
    // its shorter state rows expose more independent memory operations.
    if (fallback_rows < 128 && work >= 24 * capacity) return plan(KLastDecodePlan::Kind::Fallback);
    // At intermediate density, rolling rows avoid a second split and
    // keep state traffic independent of the number of heads per slot.
    return plan(KLastDecodePlan::Kind::Rolling);
}

int k_last_verify_splits(int device, int batch, int heads, bool bf16_state) {
    const int info = k_last_device_data(device);
    const int capacity = info > 0 ? info / 2 : 0;
    if (capacity <= 0) return 0;
    const int64_t work = int64_t(batch) * heads;
    // FP32 rolling remains effective once the grid has two CU waves. BF16
    // amortizes a register-resident chain across the whole concurrency range.
    if (!bf16_state && work > 2 * capacity) return 0;
    if (3 * work <= capacity) return 16;
    return 2 * work <= 5 * capacity ? 8 : 4;
}

// Keep the existing launcher and environment switches for callers of both layouts.
bool launch_kda_chain64_vllm_fast(const KdaChain64Args& args, hggcStream_t stream) {
    if (args.update) return false;
    const char* impl = std::getenv(args.sglang ? "PLA_KDA_CHAIN64_SGLANG_IMPL" : "PLA_KDA_CHAIN64_VLLM_IMPL");
    const bool warp = impl && !std::strcmp(impl, "warp");
    if (args.sglang) {
        if (!impl || std::strcmp(impl, "fast") || !args.cache || !args.scratch ||
            args.slot_pitch || args.accepted || args.cache_slots <= 0 ||
            reinterpret_cast<uintptr_t>(args.cache) % 16 || args.cache_pitch % 4 || args.step_pitch % 4)
            return false;
    } else {
        if (impl && (!std::strcmp(impl, "0") || !std::strcmp(impl, "chain64") ||
                     !std::strcmp(impl, "ref"))) return false;
        if ((!args.cu && !warp) || args.cache || args.scratch || args.slot_pitch <= 0 ||
            args.columns < args.steps)
            return false;
    }
    if (!args.bounded || !args.normalize || !args.fp32_dt || args.fp16 || args.bf16_state) {
        return false;
    }
    if (args.batch <= 0 || args.batch > 32767 || args.heads <= 0 || args.heads > 65535 ||
        args.steps <= 0 || args.steps > 16) {
        return false;
    }
    if (!args.q || !args.k || !args.v || !args.gate || !args.beta || !args.dt || !args.a_log ||
        !args.state || !args.out || !args.slots) {
        return false;
    }
    if (reinterpret_cast<uintptr_t>(args.state) % 16 != 0 || (args.state_pitch % 4) != 0) {
        return false;
    }
    launch_kda_chain64_verify(args, stream, warp);
    return true;
}

}  // namespace pla

#define CHECK_DTYPE(x, dataType) TORCH_CHECK(x.dtype() == dataType, #x "'s data type should be " #dataType)


// Only checks metadata and never synchronizes the device; the plain and tunable entries share one head-count contract.
static void check_k_last_heads(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& A_log, const torch::Tensor& dt_bias,
    const std::optional<torch::Tensor>& state,
    const std::optional<torch::Tensor>& cache, bool is_kda) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "q, k, v must have shape [B, T, heads, dim]");
    const auto H = k.size(2), HV = v.size(2), K = k.size(3), V = v.size(3);
    TORCH_CHECK(H > 0 && HV >= H && HV % H == 0,
                "HV must be a positive multiple of H, got H=", H, ", HV=", HV);
    TORCH_CHECK(q.sizes() == k.sizes() && v.size(0) == k.size(0) && v.size(1) == k.size(1),
                "q/k shapes and q/k/v token dimensions must match");
    const auto gate_width = is_kda ? HV * K : HV;
    TORCH_CHECK(a.dim() >= 2 &&
                ((a.dim() == 4 && a.size(2) == HV && a.size(3) == (is_kda ? K : 1)) ||
                 (is_kda && a.dim() == 3 && a.size(1) == HV && a.size(2) == K) ||
                 (a.dim() != 4 && a.size(-1) == gate_width)),
                "a head dimensions must match HV and the gate type");
    TORCH_CHECK(b.dim() >= 2 && b.size(-1) == HV,
                "b head dimension must match HV");
    TORCH_CHECK(A_log.numel() == HV && dt_bias.numel() == gate_width,
                "A_log/dt_bias head dimensions must match HV and the gate type");
    for (const auto* tensor : {&state, &cache}) {
        if (tensor->has_value()) {
            const auto& t = tensor->value();
            // The kernel addresses one slot as h0_idx * t.stride(0) + hv*V*K + v*K + k, so
            // besides the physical [.., HV, V, K] layout it also accepts vLLM's flattened pool rows (e.g. warmup's
            // 2D [num_slots, HV*V*K], where stride(0) is the slot pitch): it only requires the innermost dim to be contiguous
            // and one slot to hold a [HV, V, K] block; the pitch is still controlled by the caller.
            const bool physical = t.dim() >= 4 && t.size(-3) == HV
                                  && t.size(-2) == V && t.size(-1) == K;
            const bool flattened = t.dim() >= 2 && t.stride(-1) == 1
                                   && t.stride(0) >= (int64_t)HV * V * K;
            TORCH_CHECK(physical || flattened,
                        "state/cache head dimensions must match [HV, V, K], or be "
                        "a flattened pool whose stride(0) covers HV*V*K with a "
                        "unit-stride innermost dim");
        }
    }
}

// Split the shared parameter into the two things the kernel actually needs.
static void unpack_cache_steps_or_num_accept(
    const std::optional<CacheStepsOrNumAccept>& value,
    int* cache_steps_out,
    const int32_t** num_accepted_tokens_out,
    bool* has_cache_steps_out
) {
    *cache_steps_out = 0;
    *num_accepted_tokens_out = nullptr;
    *has_cache_steps_out = false;
    if (!value.has_value()) return;

    if (std::holds_alternative<int64_t>(value.value())) {
        *cache_steps_out = static_cast<int>(std::get<int64_t>(value.value()));
        *has_cache_steps_out = true;
    } else {
        const torch::Tensor& t = std::get<torch::Tensor>(value.value());
        CHECK_DTYPE(t, torch::kInt32);
        *num_accepted_tokens_out = t.data_ptr<int32_t>();
    }
}

// vLLM spec decode hands us a 2D [N, S] slot table; sglang always uses 1D.
static int state_indices_row_stride(const std::optional<torch::Tensor>& indices) {
    if (!indices.has_value() || indices.value().dim() != 2) return 0;
    return static_cast<int>(indices.value().stride(0));
}


// The initial state and per-step snapshots share one storage dtype; no temporary FP32 pool is allocated and in-place write-back semantics are unchanged.
static at::ScalarType check_state_dtype(
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& intermediate_states
) {
    const auto dtype = initial_state.has_value() ? initial_state->scalar_type()
        : intermediate_states.has_value() ? intermediate_states->scalar_type()
        : at::ScalarType::Float;
    TORCH_CHECK(dtype == at::ScalarType::Float || dtype == at::ScalarType::BFloat16,
                "k-last state dtype must be float32 or bfloat16, got ", dtype);
    TORCH_CHECK(!intermediate_states.has_value() || intermediate_states->scalar_type() == dtype,
                "initial_state_source and intermediate_states_buffer must have the same dtype");
    return dtype;
}

// Returns the caller's out buffer when one is given, otherwise allocates a fresh one.
// The kernel writes o as a dense [B, T, HV, V] block (decode and MTP verify alike),
// so a caller buffer must be contiguous and match v's shape, dtype and device.
static torch::Tensor resolve_k_last_out(
    const std::optional<torch::Tensor>& out, const torch::Tensor& v
) {
    if (!out.has_value()) return torch::empty(v.sizes(), v.options());
    const torch::Tensor& o = out.value();
    TORCH_CHECK(o.device() == v.device(),
                "out must be on the same device as v, got ", o.device(), " vs ", v.device());
    TORCH_CHECK(o.scalar_type() == v.scalar_type(),
                "out dtype must match v (", v.scalar_type(), "), got ", o.scalar_type());
    TORCH_CHECK(o.sizes() == v.sizes(),
                "out shape must match v ", v.sizes(), ", got ", o.sizes());
    TORCH_CHECK(o.is_contiguous(), "out must be contiguous");
    return o;
}

static void launch_k_last_impl(
    k_last_launcher_t launcher, int shared_mem_size, dim3 grid, hggcStream_t stream,
    torch::Tensor& A_log, torch::Tensor& a, torch::Tensor& dt_bias,
    float softplus_beta_or_lower_bound, float softplus_threshold,
    bool use_lower_bound,
    torch::Tensor& q, torch::Tensor& k, torch::Tensor& v, torch::Tensor& b,
    torch::Tensor& o,
    void* h0_ptr, const int32_t* cu_seq_ptr,
    void* inter_buf_ptr,
    const int32_t* h0_idx_ptr, const int32_t* inter_idx_ptr, int cache_steps_val,
    const int64_t* parent_ptr, int stride_parent_seq, int stride_parent_token,
    float scale_val, int T_max,
    int stride_a, int stride_q, int stride_k, int stride_v, int stride_b,
    int64_t h0_slot_stride,
    int B, int H, int HV, int K, int V,
    bool cache_intermediate_states, bool has_eagle_tree,
    bool use_qk_l2norm_in_kernel, bool disable_state_update,
    const int32_t* num_accepted_tokens, int stride_h0_indices_seq, bool is_sglang,
    bool is_kda
) {
    launcher(
        A_log.data_ptr(), a.data_ptr(), dt_bias.data_ptr(),
        softplus_beta_or_lower_bound, softplus_threshold,
        use_lower_bound,
        q.data_ptr(), k.data_ptr(), v.data_ptr(), b.data_ptr(),
        o.data_ptr(), h0_ptr, cu_seq_ptr, inter_buf_ptr,
        h0_idx_ptr, inter_idx_ptr, cache_steps_val,
        parent_ptr, stride_parent_seq, stride_parent_token,
        scale_val, T_max,
        stride_a, stride_q, stride_k, stride_v, stride_b,
        h0_slot_stride,
        B, H, HV, K, V,
        cache_intermediate_states, has_eagle_tree,
        use_qk_l2norm_in_kernel, disable_state_update,
        num_accepted_tokens, stride_h0_indices_seq, is_sglang,
        is_kda,
        shared_mem_size, grid, stream
    );
}

// dt_bias is the one gate input whose dtype is not q's: the kernel reads it as
// fp32 on the KDA MTP-verify path (where the per-K decay is recomputed per draft
// token) and as the activation dtype everywhere else. Check rather than cast -- a
// silent conversion would both hide caller bugs and add a per-call launch to a
// decode entry point.
static void check_dt_bias_dtype(
    const torch::Tensor& dt_bias, const torch::Tensor& q,
    bool is_kda, bool mtp_verify
) {
    const bool wants_fp32 = is_kda && mtp_verify;
    const auto want = wants_fp32 ? at::ScalarType::Float : q.scalar_type();
    TORCH_CHECK(dt_bias.scalar_type() == want,
                "dt_bias must be ", want, " here (is_kda=", is_kda,
                ", mtp_verify=", mtp_verify, "): only KDA MTP verify reads it as "
                "float32, every other path reads it as q's dtype. Got ",
                dt_bias.scalar_type());
}

// Whether a k_last call with this shape will take the MTP-verify path, which is
// what decides dt_bias's dtype (see check_dt_bias_dtype above). Exposed so the KDA
// wrapper in fused_recurrent_kda.cpp can hand dt_bias over in the dtype this call
// actually reads, without duplicating the T_max derivation. Assumes the caller
// passes no intermediate-state cache and no eagle tree, which is true of that
// wrapper -- its only target-verify trigger is a 2D slot table.
bool k_last_takes_mtp_path(
    const torch::Tensor& k, const torch::Tensor& cu_seqlens,
    const torch::Tensor& initial_state_indices, bool disable_state_update
) {
    const int stride_h0_indices_seq = state_indices_row_stride(initial_state_indices);
    const bool target_verify = stride_h0_indices_seq > 0;
    const int logical_slot_columns = target_verify ? initial_state_indices.size(1) : 0;
    const int B = static_cast<int>(cu_seqlens.size(0) - 1);
    const int T_max = get_packed_t_max(k, B, target_verify, /*cache_steps=*/0,
                                       logical_slot_columns);
    return T_max > 1 || disable_state_update || target_verify;
}


torch::Tensor fused_sigmoid_gating_delta_rule_forward_k_last(
    torch::Tensor A_log, torch::Tensor a, torch::Tensor dt_bias,
    float softplus_beta, float softplus_threshold,
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor b,
    std::optional<torch::Tensor> initial_state_source,
    std::optional<torch::Tensor> initial_state_indices,
    std::optional<float> scale,
    bool use_qk_l2norm_in_kernel,
    std::optional<torch::Tensor> cu_seqlens,
    bool is_kda,
    bool disable_state_update,
    std::optional<torch::Tensor> intermediate_states_buffer,
    std::optional<torch::Tensor> intermediate_state_indices,
    std::optional<CacheStepsOrNumAccept> cache_steps_or_num_accept,
    std::optional<torch::Tensor> retrieve_parent_token,
    std::optional<float> lower_bound,
    std::optional<bool> is_sglang,
    std::optional<torch::Tensor> out
) {
    if (pla::bypass::enabled()) {
        const auto* accepted = cache_steps_or_num_accept
            ? std::get_if<torch::Tensor>(&*cache_steps_or_num_accept) : nullptr;
        std::ostringstream flags;
        flags << "is_kda=" << is_kda << " is_sglang=" << is_sglang.value_or(true)
              << " disable_state_update=" << disable_state_update
              << " use_qk_l2norm=" << use_qk_l2norm_in_kernel
              << " softplus_beta=" << softplus_beta << " softplus_threshold=" << softplus_threshold;
        if (scale) flags << " scale=" << *scale;
        if (cache_steps_or_num_accept && !accepted)
            flags << " cache_steps=" << std::get<int64_t>(*cache_steps_or_num_accept);
        if (lower_bound) flags << " lower_bound=" << *lower_bound;
        if (pla::instrument::show_params()) pla::instrument::dump_metadata("k_last", {
            {"q", &q}, {"k", &k}, {"v", &v}, {"a", &a}, {"b", &b},
            {"A_log", &A_log}, {"dt_bias", &dt_bias},
            {"state", initial_state_source ? &*initial_state_source : nullptr},
            {"slots", initial_state_indices ? &*initial_state_indices : nullptr},
            {"cu", cu_seqlens ? &*cu_seqlens : nullptr}, {"accepted", accepted},
            {"cache", intermediate_states_buffer ? &*intermediate_states_buffer : nullptr},
            {"cache_indices", intermediate_state_indices ? &*intermediate_state_indices : nullptr},
            {"parent", retrieve_parent_token ? &*retrieve_parent_token : nullptr},
            {"out", out ? &*out : nullptr}}, flags.str());
        if (k.dim() == 4 && v.dim() == 4) {
            const int B = cu_seqlens && cu_seqlens->dim() == 1 ? cu_seqlens->numel() - 1 : k.size(0);
            const int T = cu_seqlens && initial_state_indices && initial_state_indices->dim() == 2
                ? initial_state_indices->size(1) : k.size(1);
            if (pla::instrument::show_params()) pla::instrument::dump_case(B, T, k.size(3), v.size(3), k.size(2), v.size(2),
                get_dtype_string(q), is_kda, cu_seqlens ? &*cu_seqlens : nullptr, lower_bound.value_or(-5.0f));
        }
        return out.has_value() ? *out : pla::bypass::output(v.sizes(), v.options());
    }
    // SGLang may pass the entire preallocated scratch index vector. DK64
    // addresses only the active batch prefix. Keep the same view for sanity
    // checks and for the launch, without reading device values on the CPU.
    if (is_kda && is_sglang.value_or(true) && k.dim() == 4 && k.size(-1) == 64 &&
        intermediate_states_buffer && intermediate_state_indices &&
        intermediate_state_indices->dim() == 1 && (!cu_seqlens || cu_seqlens->dim() == 1)) {
        const int64_t active = cu_seqlens ? cu_seqlens->size(0) - 1 : k.size(0);
        if (active > 0 && intermediate_state_indices->size(0) > active)
            intermediate_state_indices = intermediate_state_indices->narrow(0, 0, active);
    }
    sanity_k_last_inputs(A_log, a, dt_bias, softplus_beta, softplus_threshold,
        q, k, v, b, initial_state_source, initial_state_indices, scale, cu_seqlens,
        is_kda, disable_state_update, intermediate_states_buffer, intermediate_state_indices,
        cache_steps_or_num_accept, retrieve_parent_token, lower_bound, is_sglang.value_or(true));
    TORCH_CHECK(!lower_bound.has_value() || is_kda, "lower_bound is only supported for KDA");
    float softplus_beta_or_lower_bound = lower_bound.value_or(softplus_beta);

    int cache_steps_val = 0;
    const int32_t* num_accepted_ptr = nullptr;
    bool has_cache_steps = false;
    unpack_cache_steps_or_num_accept(cache_steps_or_num_accept, &cache_steps_val,
                                     &num_accepted_ptr, &has_cache_steps);

    const int stride_h0_indices_seq = state_indices_row_stride(initial_state_indices);
    const bool is_sglang_val = is_sglang.value_or(true);
    // A 2D initial_state_indices means vLLM spec decode: one state slot per draft
    // token, so the kernel walks the table instead of using an intermediate buffer.
    const bool vllm_spec = stride_h0_indices_seq > 0;
    TORCH_CHECK(!vllm_spec || !is_sglang_val,
                "2D initial_state_indices is the vLLM spec-decode layout; pass is_sglang=False");
    TORCH_CHECK(!(vllm_spec && has_cache_steps),
                "vLLM spec decode expects num_accepted_tokens (a tensor) in "
                "cache_steps_or_num_accept, but received an int");

    check_k_last_heads(q, k, v, a, b, A_log, dt_bias,
                       initial_state_source, intermediate_states_buffer, is_kda);
    const auto state_dtype = check_state_dtype(initial_state_source, intermediate_states_buffer);
    int B = cu_seqlens.has_value() ? (cu_seqlens.value().size(0) - 1) : k.size(0);
    bool target_verify = intermediate_states_buffer.has_value()
                         || intermediate_state_indices.has_value()
                         || retrieve_parent_token.has_value()
                         || has_cache_steps
                         || vllm_spec;
    int T_max = cu_seqlens.has_value()
                ? get_packed_t_max(
                      k, B, target_verify, cache_steps_val,
                      vllm_spec ? initial_state_indices->size(1) : 0)
                : k.size(1);
    int H = k.size(2);
    int K = k.size(3);
    int HV = v.size(2);
    int V = v.size(3);
    const bool dk64 = is_kda && K == 64 && V == 128;
    TORCH_CHECK(dk64 || (K == 128 && V == 128),
                "fused_sigmoid_gating_delta_rule_forward_k_last requires "
                "K=V=128 or KDA K=64 V=128, got K=", K, ", V=", V);

    if (g_ppu_lib_perf_instrument || g_ppu_lib_show_params) {
        const torch::Tensor* dump_cu_seqlens =
            cu_seqlens.has_value() ? &cu_seqlens.value() : nullptr;
        std::string ut_tag = generate_ut_tag(
            B, T_max, K, V, H, HV, get_dtype_string(q), is_kda,
            dump_cu_seqlens, lower_bound.value_or(-5.0f));
        push_hgtx_and_print(ut_tag, true);
    }

    float scale_val = scale.has_value() ? static_cast<float>(scale.value()) : (1.0f / sqrtf((float)K));
    auto o = resolve_k_last_out(out, v);

    // KDA accepts both [tokens, HV, K] and the flattened [tokens, HV*K].
    int stride_a = a.dim() == 4 ? a.stride(1)
        : (is_kda && a.dim() == 3 && a.size(1) == HV && a.size(2) == K)
            ? a.stride(0) : a.stride(a.dim() - 2);
    int stride_q = q.dim() == 4 ? q.stride(1) : q.stride(0);
    int stride_k = k.dim() == 4 ? k.stride(1) : k.stride(0);
    int stride_v = v.dim() == 4 ? v.stride(1) : v.stride(0);
    int stride_b = b.stride(b.dim() - 2);

    bool mtp_verify = T_max > 1 || disable_state_update || target_verify;
    check_dt_bias_dtype(dt_bias, q, is_kda, mtp_verify);
    if (dk64) {
        TORCH_CHECK(q.is_cuda(), "DK64 requires CUDA tensors");
        const c10::cuda::CUDAGuard guard(q.device());
        const int device = pla::k_last_device_data(q.get_device());
        TORCH_CHECK(device > 0 && (device & 1), "DK64 KDA verify requires TC02");
        TORCH_CHECK(!retrieve_parent_token, "DK64 supports linear chains only");
        TORCH_CHECK(initial_state_source && initial_state_indices && H == HV && H <= 65535 &&
                    B > 0 && T_max > 0 && q.size(0)*q.size(1) <= INT32_MAX,
                    "DK64 requires a state pool, indices and matching Q/K/V heads");
        const auto& state = *initial_state_source;
        const auto& slots = *initial_state_indices;
        const int64_t tokens = q.size(0)*q.size(1), width = int64_t(H)*V*K;
        TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf,
                    "DK64 inputs must be BF16 or FP16");
        auto token_stride = [&](const torch::Tensor& x, int axis, int64_t size) {
            TORCH_CHECK(x.device() == q.device() && x.scalar_type() == q.scalar_type() &&
                        x.numel() == tokens*size && x.stride(axis) >= size,
                        "expected token rows of width ", size, " with q's device and dtype");
            int64_t pitch = 1;
            for (int i = x.dim()-1; i > axis; --i) {
                TORCH_CHECK(x.size(i) == 1 || x.stride(i) == pitch, "non-contiguous head/feature");
                pitch *= x.size(i);
            }
            TORCH_CHECK(pitch == size, "unexpected token width");
            pitch = x.stride(axis) * x.size(axis);
            for (int i = axis-1; i >= 0; --i) {
                TORCH_CHECK(x.size(i) == 1 || x.stride(i) == pitch, "non-affine token strides");
                pitch *= x.size(i);
            }
            return x.stride(axis);
        };
        const int a_axis = a.dim() == 4 ? 1 :
            (a.dim() == 3 && a.size(1) == H && a.size(2) == K ? 0 : a.dim()-2);
        TORCH_CHECK(A_log.device() == q.device() && A_log.is_floating_point() &&
                    dt_bias.device() == q.device() && dt_bias.is_contiguous(),
                    "invalid DK64 gate weights");
        const auto alpha = A_log.to(at::kFloat).contiguous();
        auto check_index = [&](const torch::Tensor& x, int64_t count) {
            TORCH_CHECK(x.device() == q.device() && x.scalar_type() == at::kInt &&
                        x.dim() == 1 && x.size(0) == count && x.is_contiguous(),
                        "expected a contiguous int32 index vector of length ", count);
        };
        if (cu_seqlens) check_index(*cu_seqlens, int64_t(B)+1);
        if (vllm_spec) {
            TORCH_CHECK(slots.device() == q.device() && slots.scalar_type() == at::kInt &&
                        slots.size(0) == B && slots.size(1) >= T_max && slots.size(1) <= INT32_MAX &&
                        slots.stride(1) == 1 && slots.stride(0) >= slots.size(1),
                        "expected int32 [B, >=steps] slot table");
        } else check_index(slots, B);
        if (num_accepted_ptr) {
            TORCH_CHECK(vllm_spec, "accepted counts require a vLLM slot table");
            check_index(std::get<torch::Tensor>(*cache_steps_or_num_accept), B);
        }
        auto check_pool = [&](const torch::Tensor& pool, int axis) {
            TORCH_CHECK(pool.device() == q.device() && pool.size(0) > 0 && pool.size(0) <= INT32_MAX &&
                        pool.stride(axis) >= width && pool.stride(axis) % 4 == 0 &&
                        reinterpret_cast<uintptr_t>(pool.data_ptr()) % (4 * pool.element_size()) == 0,
                        "DK64 pools require aligned slot starts");
            TORCH_CHECK((pool.dim() == axis+4 && pool.size(-3) == H && pool.size(-2) == V &&
                         pool.size(-1) == K && pool.stride(-1) == 1 && pool.stride(-2) == K &&
                         pool.stride(-3) == V*K) ||
                        (pool.dim() == axis+2 && pool.size(-1) >= width && pool.stride(-1) == 1),
                        "DK64 pool must have dense [H,128,64] slot contents");
        };
        check_pool(state, 0);
        auto cache = intermediate_states_buffer;
        const auto& indices = intermediate_state_indices;
        TORCH_CHECK(cache.has_value() == indices.has_value() && (!cache || is_sglang_val),
                    "DK64 SGLang snapshots require both cache and indices");
        if (cache) {
            check_index(*indices, B);
            // A tight [requests * steps, H, V, K] cache has no explicit
            // request axis. Split only that axis, without copying storage.
            if (cache->dim() == 4) {
                const int steps = has_cache_steps ? cache_steps_val : T_max;
                TORCH_CHECK(steps >= T_max && cache->size(0) % steps == 0,
                            "invalid flattened DK64 snapshot capacity");
                cache = cache->unflatten(0, {cache->size(0) / steps, steps});
            }
            check_pool(*cache, 1);
            TORCH_CHECK(cache->size(1) >= T_max && cache->stride(0) >= cache->size(1)*cache->stride(1)
                        && cache->stride(0)%4 == 0, "insufficient DK64 snapshot capacity");
        }
        const pla::KdaChain64Args args{
            q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(), dt_bias.data_ptr(),
            alpha.data_ptr<float>(), state.data_ptr(), cache ? cache->data_ptr() : nullptr, o.data_ptr(),
            cu_seqlens ? cu_seqlens->data_ptr<int32_t>() : nullptr, slots.data_ptr<int32_t>(),
            indices ? indices->data_ptr<int32_t>() : nullptr, num_accepted_ptr,
            state.stride(0), cache ? cache->stride(0) : 0, cache ? cache->stride(1) : 0,
            token_stride(q, 1, H*K), token_stride(k, 1, H*K), token_stride(v, 1, H*V),
            token_stride(a, a_axis, H*K), token_stride(b, b.dim()-2, H),
            vllm_spec ? slots.stride(0) : 0, B, H, int(tokens), T_max, int(state.size(0)),
            cache ? int(cache->size(0)) : 0, vllm_spec ? int(slots.size(1)) : 1,
            scale_val, softplus_beta_or_lower_bound, softplus_threshold,
            lower_bound.has_value(), use_qk_l2norm_in_kernel, is_sglang_val,
            !disable_state_update && !vllm_spec, mtp_verify,
            q.scalar_type() == at::kHalf, state_dtype == at::kBFloat16};
        if (pla::launch_kda_chain64_vllm_fast(args, pla::current_stream())) {
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return o;
        }
        pla::launch_kda_chain64(args, pla::current_stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return o;
    }
    // The MTP tables are split by chain/tree mode: an eagle-tree call always
    // carries retrieve_parent_token while a chain call never does. The host
    // cannot cheaply inspect the device-side parent values, so has_value is
    // the mode signal -- a framework that passes linear parents for a chain
    // conservatively lands on the tree table (correctness is unaffected).
    TunedParams tp = mtp_verify ? get_tuned_k_last_mtp(B, H, HV, K, V, retrieve_parent_token.has_value())
                                : get_tuned_k_last(B, H, HV, K, V);

    // Shared vector and state-pool contract for KDA row kernels.
    auto row_inputs = [&] {
        return H == HV && q.scalar_type() == at::kBFloat16
        && A_log.scalar_type() == at::kFloat && A_log.is_contiguous()
        && a.is_contiguous() && b.is_contiguous() && dt_bias.is_contiguous()
        && initial_state_source && initial_state_indices
        && initial_state_indices->dim() == 1 && initial_state_indices->is_contiguous()
        && q.stride(2) == K && k.stride(2) == K && v.stride(2) == V
        && q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1
        && ((initial_state_source->dim() == 4
             && initial_state_source->stride(-1) == 1
             && initial_state_source->stride(-2) == K
             && initial_state_source->stride(-3) == V*K)
            || (initial_state_source->dim() == 2
                && initial_state_source->stride(1) == 1
                && initial_state_source->size(1) >= int64_t(HV)*V*K))
        && reinterpret_cast<uintptr_t>(initial_state_source->data_ptr()) % 16 == 0
        && initial_state_source->stride(0)*initial_state_source->element_size() % 16 == 0;
    };

    if (is_kda && !mtp_verify && row_inputs()) {
        const auto plan = pla::k_last_decode_plan(
            q.get_device(), B, H, state_dtype == at::kBFloat16, tp.bv);
        if (plan.kind != pla::KLastDecodePlan::Kind::Fallback) {
            const pla::KLastDecodeArgs args{
                q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(), dt_bias.data_ptr(),
                A_log.data_ptr<float>(), initial_state_source->data_ptr(), o.data_ptr(),
                cu_seqlens ? cu_seqlens->data_ptr<int32_t>() : nullptr,
                initial_state_indices->data_ptr<int32_t>(), initial_state_source->stride(0),
                stride_q, stride_k, stride_v, stride_a, stride_b,
                B, H, static_cast<int>(initial_state_source->size(0)),
                static_cast<int>(q.size(0)*q.size(1)), scale_val,
                softplus_beta_or_lower_bound, softplus_threshold, lower_bound.has_value(),
                use_qk_l2norm_in_kernel, is_sglang_val, state_dtype == at::kBFloat16};
            pla::launch_k_last_decode(args, plan, pla::current_stream());
            return o;
        }
    }

    // Dense SGLang chains use a register-resident state tile. Branching,
    // GQA, writeback and layouts outside the vector contract keep the general
    // launcher; the optional fast path never changes their public semantics.
    if (is_kda && mtp_verify && is_sglang_val && disable_state_update
        && use_qk_l2norm_in_kernel && lower_bound && !retrieve_parent_token
        && dt_bias.scalar_type() == at::kFloat
        && intermediate_states_buffer && intermediate_state_indices
        && intermediate_state_indices->dim() == 1 && intermediate_state_indices->is_contiguous()
        && intermediate_states_buffer->dim() == 5 && intermediate_states_buffer->is_contiguous()
        && intermediate_states_buffer->stride(1) == int64_t(HV) * V * K
        && intermediate_states_buffer->stride(0) ==
            intermediate_states_buffer->size(1) * int64_t(HV) * V * K
        && reinterpret_cast<uintptr_t>(intermediate_states_buffer->data_ptr()) % 16 == 0
        && row_inputs()) {
        const int splits = pla::k_last_verify_splits(q.get_device(), B, H, state_dtype == at::kBFloat16);
        if (splits != 0) {
            const pla::KLastVerifyArgs args{
                q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(),
                A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), initial_state_source->data_ptr(),
                intermediate_states_buffer->data_ptr(), o.data_ptr(),
                cu_seqlens ? cu_seqlens->data_ptr<int32_t>() : nullptr,
                initial_state_indices->data_ptr<int32_t>(), intermediate_state_indices->data_ptr<int32_t>(),
                initial_state_source->stride(0), intermediate_states_buffer->stride(0),
                intermediate_states_buffer->stride(1), stride_q, stride_k, stride_v, stride_a,
                B, H, T_max, static_cast<int>(q.size(0)*q.size(1)),
                static_cast<int>(initial_state_source->size(0)),
                static_cast<int>(intermediate_states_buffer->size(0)), scale_val, *lower_bound,
                state_dtype == at::kBFloat16};
            pla::launch_k_last_verify(args, splits, pla::current_stream());
            return o;
        }
    }

    int hv_per_h = HV / H;
    TORCH_CHECK(tp.bv > 0 && tp.wn > 0 && tp.sn > 0 && V % tp.bv == 0,
                "invalid k-last tile parameters");
    TORCH_CHECK(tp.hv_per_cta > 0 && tp.hv_per_cta <= hv_per_h && hv_per_h % tp.hv_per_cta == 0,
                "HV_PER_CTA must divide HV/H");
    int NV = V / tp.bv;
    dim3 grid(NV, hv_per_h / tp.hv_per_cta, B * H);

    const int32_t* cu_seq_ptr = nullptr;
    const int32_t* h0_idx_ptr = nullptr;
    const int32_t* inter_idx_ptr = nullptr;
    const int64_t* parent_ptr = nullptr;
    torch::Tensor parent_i64;  // keep upconverted int64 alive until launch
    int stride_parent_seq = 0, stride_parent_token = 0;

    if (cu_seqlens.has_value()) { CHECK_DTYPE(cu_seqlens.value(), torch::kInt32); cu_seq_ptr = cu_seqlens.value().data_ptr<int32_t>(); }
    if (initial_state_indices.has_value()) { CHECK_DTYPE(initial_state_indices.value(), torch::kInt32); h0_idx_ptr = initial_state_indices.value().data_ptr<int32_t>(); }
    if (intermediate_state_indices.has_value()) { CHECK_DTYPE(intermediate_state_indices.value(), torch::kInt32); inter_idx_ptr = intermediate_state_indices.value().data_ptr<int32_t>(); }
    if (retrieve_parent_token.has_value()) {
        auto pt = retrieve_parent_token.value();
        TORCH_CHECK(pt.scalar_type() == torch::kInt64 || pt.scalar_type() == torch::kInt32,
                    "retrieve_parent_token dtype should be int32 or int64");
        // sglang CUDA-graph path allocates this buffer as int32; upconvert so the
        // kernel (which reads int64) works without a framework-side change.
        parent_i64 = (pt.scalar_type() == torch::kInt64) ? pt : pt.to(torch::kInt64);
        parent_ptr = parent_i64.data_ptr<int64_t>();
        stride_parent_seq = parent_i64.stride(0);
        stride_parent_token = parent_i64.stride(1);
    }

    const pla::KLastSharedLayout shared_layout(tp.sn, K, tp.wn, tp.bv, tp.hv_per_cta,
        is_kda, mtp_verify, T_max);
    TORCH_CHECK(shared_layout.total_bytes <= std::numeric_limits<int>::max(), "shared allocation exceeds int range");
    const int shared_mem_size = static_cast<int>(shared_layout.total_bytes);

    k_last_launcher_t launcher = get_k_last_launcher_dispatch(
        tp.bv, tp.wn, tp.sn, tp.hv_per_cta,
        q.scalar_type(), A_log.scalar_type(), mtp_verify, state_dtype);
    TORCH_CHECK(launcher != nullptr, "No kernel instantiation for BV=", tp.bv, " WN=", tp.wn, " SN=", tp.sn, " HV_PER_CTA=", tp.hv_per_cta);

    // Request-dim stride must be the buffer's ALLOCATED step dim, not the runtime
    // draft_token_num passed as cache_steps (they differ under --speculative-adaptive:
    // buffer is [req, maxT, HV, K, V] but cache_steps=runtime T). Derive from the
    // buffer's explicit step dim (ndim>=5) to stay aligned with sglang's commit.
    int cache_steps_eff = (intermediate_states_buffer.has_value() && intermediate_states_buffer.value().dim() >= 5)
        ? static_cast<int>(intermediate_states_buffer.value().size(1))
        : cache_steps_val;

    launch_k_last_impl(launcher, shared_mem_size, grid, pla::current_stream(),
        A_log, a, dt_bias, softplus_beta_or_lower_bound, softplus_threshold,
        lower_bound.has_value(),
        q, k, v, b, o,
        initial_state_source.has_value() ? initial_state_source.value().data_ptr() : nullptr,
        cu_seq_ptr,
        intermediate_states_buffer.has_value() ? intermediate_states_buffer.value().data_ptr() : nullptr,
        h0_idx_ptr, inter_idx_ptr, cache_steps_eff,
        parent_ptr, stride_parent_seq, stride_parent_token,
        scale_val, T_max, stride_a, stride_q, stride_k, stride_v, stride_b,
        // vLLM packs conv_state and ssm_state into one page, so the slot
        // stride of its ssm_state view exceeds HV*V*K; SGLang is contiguous.
        initial_state_source.has_value() ? initial_state_source.value().stride(0) : 0,
        B, H, HV, K, V,
        intermediate_states_buffer.has_value(), retrieve_parent_token.has_value(),
        use_qk_l2norm_in_kernel, disable_state_update,
        num_accepted_ptr, stride_h0_indices_seq, is_sglang_val,
        is_kda
    );
    return o;
}


torch::Tensor fused_sigmoid_gating_delta_rule_forward_k_last_tunable(
    torch::Tensor A_log, torch::Tensor a, torch::Tensor dt_bias,
    float softplus_beta, float softplus_threshold,
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor b,
    std::optional<torch::Tensor> initial_state_source,
    std::optional<torch::Tensor> initial_state_indices,
    std::optional<float> scale,
    bool use_qk_l2norm_in_kernel,
    std::optional<torch::Tensor> cu_seqlens,
    bool is_kda,
    bool disable_state_update,
    std::optional<torch::Tensor> intermediate_states_buffer,
    std::optional<torch::Tensor> intermediate_state_indices,
    std::optional<CacheStepsOrNumAccept> cache_steps_or_num_accept,
    std::optional<torch::Tensor> retrieve_parent_token,
    int bv, int wn, int sn, int hv_per_cta,
    std::optional<bool> is_sglang,
    std::optional<float> lower_bound,
    std::optional<torch::Tensor> out
) {
    if (pla::bypass::enabled()) {
        const auto* accepted = cache_steps_or_num_accept
            ? std::get_if<torch::Tensor>(&*cache_steps_or_num_accept) : nullptr;
        std::ostringstream flags;
        flags << "is_kda=" << is_kda << " is_sglang=" << is_sglang.value_or(true)
              << " disable_state_update=" << disable_state_update
              << " use_qk_l2norm=" << use_qk_l2norm_in_kernel
              << " softplus_beta=" << softplus_beta << " softplus_threshold=" << softplus_threshold;
        if (scale) flags << " scale=" << *scale;
        if (cache_steps_or_num_accept && !accepted)
            flags << " cache_steps=" << std::get<int64_t>(*cache_steps_or_num_accept);
        flags << " bv=" << bv << " wn=" << wn << " sn=" << sn << " hv_per_cta=" << hv_per_cta;
        if (pla::instrument::show_params()) pla::instrument::dump_metadata("k_last_tunable", {
            {"q", &q}, {"k", &k}, {"v", &v}, {"a", &a}, {"b", &b},
            {"A_log", &A_log}, {"dt_bias", &dt_bias},
            {"state", initial_state_source ? &*initial_state_source : nullptr},
            {"slots", initial_state_indices ? &*initial_state_indices : nullptr},
            {"cu", cu_seqlens ? &*cu_seqlens : nullptr}, {"accepted", accepted},
            {"cache", intermediate_states_buffer ? &*intermediate_states_buffer : nullptr},
            {"cache_indices", intermediate_state_indices ? &*intermediate_state_indices : nullptr},
            {"parent", retrieve_parent_token ? &*retrieve_parent_token : nullptr},
            {"out", out ? &*out : nullptr}}, flags.str());
        if (k.dim() == 4 && v.dim() == 4) {
            const int B = cu_seqlens && cu_seqlens->dim() == 1 ? cu_seqlens->numel() - 1 : k.size(0);
            const int T = cu_seqlens && initial_state_indices && initial_state_indices->dim() == 2
                ? initial_state_indices->size(1) : k.size(1);
            if (pla::instrument::show_params()) pla::instrument::dump_case(B, T, k.size(3), v.size(3), k.size(2), v.size(2),
                get_dtype_string(q), is_kda, cu_seqlens ? &*cu_seqlens : nullptr, -5.0f);
        }
        return out.has_value() ? *out : pla::bypass::output(v.sizes(), v.options());
    }
    sanity_k_last_inputs(A_log, a, dt_bias, softplus_beta, softplus_threshold,
        q, k, v, b, initial_state_source, initial_state_indices, scale, cu_seqlens,
        is_kda, disable_state_update, intermediate_states_buffer, intermediate_state_indices,
        cache_steps_or_num_accept, retrieve_parent_token, std::nullopt, is_sglang.value_or(true));
    TORCH_CHECK(!lower_bound.has_value() || is_kda, "lower_bound is only supported for KDA");
    int cache_steps_val = 0;
    const int32_t* num_accepted_ptr = nullptr;
    bool has_cache_steps = false;
    unpack_cache_steps_or_num_accept(cache_steps_or_num_accept, &cache_steps_val,
                                     &num_accepted_ptr, &has_cache_steps);

    const int stride_h0_indices_seq = state_indices_row_stride(initial_state_indices);
    const bool is_sglang_val = is_sglang.value_or(true);
    const bool vllm_spec = stride_h0_indices_seq > 0;
    TORCH_CHECK(!vllm_spec || !is_sglang_val,
                "2D initial_state_indices is the vLLM spec-decode layout; pass is_sglang=False");
    TORCH_CHECK(!(vllm_spec && has_cache_steps),
                "vLLM spec decode expects num_accepted_tokens rather than integer cache_steps");

    check_k_last_heads(q, k, v, a, b, A_log, dt_bias,
                       initial_state_source, intermediate_states_buffer, is_kda);
    const auto state_dtype = check_state_dtype(initial_state_source, intermediate_states_buffer);
    int B = cu_seqlens.has_value() ? (cu_seqlens.value().size(0) - 1) : k.size(0);
    bool target_verify = intermediate_states_buffer.has_value()
                         || intermediate_state_indices.has_value()
                         || retrieve_parent_token.has_value()
                         || has_cache_steps
                         || vllm_spec;
    int T_max = cu_seqlens.has_value()
                ? get_packed_t_max(
                      k, B, target_verify, cache_steps_val,
                      vllm_spec ? initial_state_indices->size(1) : 0)
                : k.size(1);
    int H = k.size(2);
    int K = k.size(3);
    int HV = v.size(2);
    int V = v.size(3);
    TORCH_CHECK(K == 128 && V == 128,
                "fused_sigmoid_gating_delta_rule_forward_k_last_tunable requires "
                "head_dim K == V == 128, got K=", K, ", V=", V);

    float scale_val = scale.has_value() ? static_cast<float>(scale.value()) : (1.0f / sqrtf((float)K));
    auto o = resolve_k_last_out(out, v);

    // KDA accepts both [tokens, HV, K] and the flattened [tokens, HV*K].
    int stride_a = a.dim() == 4 ? a.stride(1)
        : (is_kda && a.dim() == 3 && a.size(1) == HV && a.size(2) == K)
            ? a.stride(0) : a.stride(a.dim() - 2);
    int stride_q = q.dim() == 4 ? q.stride(1) : q.stride(0);
    int stride_k = k.dim() == 4 ? k.stride(1) : k.stride(0);
    int stride_v = v.dim() == 4 ? v.stride(1) : v.stride(0);
    int stride_b = b.stride(b.dim() - 2);

    bool mtp_verify = T_max > 1 || disable_state_update || target_verify;
    check_dt_bias_dtype(dt_bias, q, is_kda, mtp_verify);

    int hv_per_h = HV / H;
    TORCH_CHECK(bv > 0 && wn > 0 && sn > 0 && V % bv == 0,
                "invalid k-last tile parameters");
    TORCH_CHECK(hv_per_cta > 0 && hv_per_cta <= hv_per_h && hv_per_h % hv_per_cta == 0,
                "HV_PER_CTA must divide HV/H");
    int NV = V / bv;
    dim3 grid(NV, hv_per_h / hv_per_cta, B * H);

    const int32_t* cu_seq_ptr = nullptr;
    const int32_t* h0_idx_ptr = nullptr;
    const int32_t* inter_idx_ptr = nullptr;
    const int64_t* parent_ptr = nullptr;
    torch::Tensor parent_i64;  // keep upconverted int64 alive until launch
    int stride_parent_seq = 0, stride_parent_token = 0;

    if (cu_seqlens.has_value()) { CHECK_DTYPE(cu_seqlens.value(), torch::kInt32); cu_seq_ptr = cu_seqlens.value().data_ptr<int32_t>(); }
    if (initial_state_indices.has_value()) { CHECK_DTYPE(initial_state_indices.value(), torch::kInt32); h0_idx_ptr = initial_state_indices.value().data_ptr<int32_t>(); }
    if (intermediate_state_indices.has_value()) { CHECK_DTYPE(intermediate_state_indices.value(), torch::kInt32); inter_idx_ptr = intermediate_state_indices.value().data_ptr<int32_t>(); }
    if (retrieve_parent_token.has_value()) {
        auto pt = retrieve_parent_token.value();
        TORCH_CHECK(pt.scalar_type() == torch::kInt64 || pt.scalar_type() == torch::kInt32,
                    "retrieve_parent_token dtype should be int32 or int64");
        // sglang CUDA-graph path allocates this buffer as int32; upconvert so the
        // kernel (which reads int64) works without a framework-side change.
        parent_i64 = (pt.scalar_type() == torch::kInt64) ? pt : pt.to(torch::kInt64);
        parent_ptr = parent_i64.data_ptr<int64_t>();
        stride_parent_seq = parent_i64.stride(0);
        stride_parent_token = parent_i64.stride(1);
    }

    const pla::KLastSharedLayout shared_layout(sn, K, wn, bv, hv_per_cta,
        is_kda, mtp_verify, T_max);
    TORCH_CHECK(shared_layout.total_bytes <= std::numeric_limits<int>::max(), "shared allocation exceeds int range");
    const int shared_mem_size = static_cast<int>(shared_layout.total_bytes);

    k_last_launcher_t launcher = get_k_last_launcher_dispatch(
        bv, wn, sn, hv_per_cta, q.scalar_type(), A_log.scalar_type(), mtp_verify, state_dtype);
    TORCH_CHECK(launcher != nullptr, "No kernel instantiation for BV=", bv, " WN=", wn, " SN=", sn, " HV_PER_CTA=", hv_per_cta);

    // Request-dim stride must be the buffer's ALLOCATED step dim, not the runtime
    // draft_token_num passed as cache_steps (they differ under --speculative-adaptive:
    // buffer is [req, maxT, HV, K, V] but cache_steps=runtime T). Derive from the
    // buffer's explicit step dim (ndim>=5) to stay aligned with sglang's commit.
    int cache_steps_eff = (intermediate_states_buffer.has_value() && intermediate_states_buffer.value().dim() >= 5)
        ? static_cast<int>(intermediate_states_buffer.value().size(1))
        : cache_steps_val;

    launch_k_last_impl(launcher, shared_mem_size, grid, pla::current_stream(),
        A_log, a, dt_bias, lower_bound.value_or(softplus_beta), softplus_threshold,
        lower_bound.has_value(),
        q, k, v, b, o,
        initial_state_source.has_value() ? initial_state_source.value().data_ptr() : nullptr,
        cu_seq_ptr,
        intermediate_states_buffer.has_value() ? intermediate_states_buffer.value().data_ptr() : nullptr,
        h0_idx_ptr, inter_idx_ptr, cache_steps_eff,
        parent_ptr, stride_parent_seq, stride_parent_token,
        scale_val, T_max, stride_a, stride_q, stride_k, stride_v, stride_b,
        // vLLM packs conv_state and ssm_state into one page, so the slot
        // stride of its ssm_state view exceeds HV*V*K; SGLang is contiguous.
        initial_state_source.has_value() ? initial_state_source.value().stride(0) : 0,
        B, H, HV, K, V,
        intermediate_states_buffer.has_value(), retrieve_parent_token.has_value(),
        use_qk_l2norm_in_kernel, disable_state_update,
        num_accepted_ptr, stride_h0_indices_seq, is_sglang_val,
        is_kda
    );
    return o;
}
