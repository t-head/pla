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

// Torch-facing wrapper for the KDA MTP verify kernel.
// The shared device implementation is reached through kda_mtp_abi.h.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <optional>
#include <string>

#include "sanity_checks.h"
#include "../../bypass_exec.h"
#include "../../op_forge_case.h"
#include "../../ppu_torch_stream.h"
#include "../kda_replayssm/kda_mtp_abi.h"

void kda_verify_dspark(torch::Tensor x_q, torch::Tensor x_k, torch::Tensor x_v,
                       torch::Tensor g_in, torch::Tensor beta_in,
                       torch::Tensor w_q, torch::Tensor w_k, torch::Tensor w_v,
                       torch::Tensor cs_q, torch::Tensor cs_k, torch::Tensor cs_v,
                       torch::Tensor A_log, torch::Tensor dt_bias,
                       torch::Tensor h0, torch::Tensor out, torch::Tensor ic_q,
                       torch::Tensor ic_k, torch::Tensor ic_v,
                       torch::Tensor ring_rawv, torch::Tensor ring_rawk,
                       torch::Tensor ring_g, torch::Tensor ring_beta,
                       torch::Tensor slot_idx, torch::Tensor scratch_idx,
                       torch::Tensor cu_seqlens, double scale,
                       double lower_bound,
                       std::optional<torch::Tensor> onorm_gate,
                       std::optional<torch::Tensor> onorm_weight,
                       std::optional<double> onorm_eps,
                       std::optional<torch::Tensor> ring_idx) {
  const bool apply_onorm = onorm_gate.has_value();
  TORCH_CHECK(onorm_weight.has_value() == apply_onorm &&
                  onorm_eps.has_value() == apply_onorm,
              "fused output norm requires onorm_gate, onorm_weight and onorm_eps");
  if (pla::bypass::enabled()) {
    const int batch = cu_seqlens.numel() > 0 ? cu_seqlens.numel() - 1 : 0;
    const int tokens = x_q.dim() >= 2 ? x_q.size(1) : 0;
    const int heads = x_q.dim() >= 3 ? x_q.size(2) : 0;
    const int value_heads = x_v.dim() >= 3 ? x_v.size(2) : 0;
    const int key_dim = x_q.dim() >= 4 ? x_q.size(3) : 0;
    const int value_dim = x_v.dim() >= 4 ? x_v.size(3) : 0;
    if (pla::instrument::show_params()) pla::instrument::dump_case(batch, batch > 0 ? tokens / batch : tokens,
                          key_dim, value_dim, heads, value_heads,
                          get_dtype_string(x_q), true, &cu_seqlens,
                          static_cast<float>(lower_bound));
    if (pla::instrument::show_params()) pla::instrument::dump_metadata("kda_verify_dspark", {
        {"x_q", &x_q}, {"x_k", &x_k}, {"x_v", &x_v},
        {"g", &g_in}, {"beta", &beta_in},
        {"w_q", &w_q}, {"w_k", &w_k}, {"w_v", &w_v},
        {"cs_q", &cs_q}, {"cs_k", &cs_k}, {"cs_v", &cs_v},
        {"A_log", &A_log}, {"dt_bias", &dt_bias}, {"h0", &h0}, {"out", &out},
        {"ic_q", &ic_q}, {"ic_k", &ic_k}, {"ic_v", &ic_v},
        {"ring_rawv", &ring_rawv}, {"ring_rawk", &ring_rawk},
        {"ring_g", &ring_g}, {"ring_beta", &ring_beta},
        {"slot_idx", &slot_idx}, {"scratch_idx", &scratch_idx},
        {"cu_seqlens", &cu_seqlens}, {"ring_idx", ring_idx ? &*ring_idx : nullptr},
        {"onorm_gate", apply_onorm ? &*onorm_gate : nullptr},
        {"onorm_weight", apply_onorm ? &*onorm_weight : nullptr}},
        "scale=" + std::to_string(scale) +
            (apply_onorm ? " onorm_eps=" + std::to_string(*onorm_eps) : ""));
    return;
  }
  sanity_verify_dspark_inputs(x_q, x_k, x_v, g_in, beta_in, w_q, w_k, w_v,
                              cs_q, cs_k, cs_v, A_log, dt_bias, h0, out,
                              ic_q, ic_k, ic_v, ring_rawv, ring_rawk, ring_g,
                              ring_beta, slot_idx, scratch_idx, cu_seqlens,
                              scale, lower_bound, onorm_gate, onorm_weight,
                              onorm_eps, ring_idx);
  // Layout constants shared with the device TU.
  constexpr int V = 128;
  constexpr int CONV_W = 4;
  constexpr int CONV_WIN = CONV_W - 1;
  TORCH_CHECK(x_q.dim() == 4 && x_q.size(0) == 1, "x_q must be [1, T, H, K]");
  TORCH_CHECK(x_q.is_cuda(), "verify requires CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(x_q.device());
  const int T = x_q.size(1), H = x_q.size(2);
  TORCH_CHECK(x_q.size(3) == 64 || x_q.size(3) == 128, "verify requires K=64 or 128");
  const int K = x_q.size(3);
  TORCH_CHECK(x_v.sizes() == torch::IntArrayRef({1, T, H, V}), "x_v must be [1,T,H,128]");
  const int N = cu_seqlens.numel() - 1;
  TORCH_CHECK(N > 0 && T > 0 && H > 0 && T % N == 0,
              "dense 1 + num_spec tokens per request");
  const int T_LOOP = T / N;
  TORCH_CHECK(ring_rawv.dim() == 4, "rawv ring must be [slot, H, L, 128]");
  const int L = ring_rawv.size(2), ring_rows = ring_rawv.size(0);
  TORCH_CHECK(h0.dim() == 4, "state must have four dimensions");
  const int slots = h0.size(0);
  TORCH_CHECK(L >= T_LOOP, "ring shorter than the draft window");
  TORCH_CHECK(K != 64 || L <= 32, "DK64 ring length exceeds commit capacity (32)");
  TORCH_CHECK(h0.scalar_type() == torch::kFloat32 || h0.scalar_type() == torch::kBFloat16,
              "recurrent state must be fp32/bf16");
  TORCH_CHECK(x_q.scalar_type() == torch::kBFloat16, "inputs must be bf16");
  TORCH_CHECK(h0.sizes() == torch::IntArrayRef({slots, H, V, K}),
              "state must be [slot, H, 128, K]");
  for (const auto& t : {x_k, x_v, g_in, beta_in, w_q, w_k, w_v,
                        cs_q, cs_k, cs_v, A_log, dt_bias, h0, out, ic_q, ic_k,
                        ic_v, ring_rawv, ring_rawk, ring_g, ring_beta,
                        slot_idx, scratch_idx, cu_seqlens})
    TORCH_CHECK(t.device() == x_q.device(), "verify tensors must share one device");
  for (const auto& t : {ring_rawk, ring_g})
    TORCH_CHECK(t.sizes() == torch::IntArrayRef({ring_rows, H, L, K}),
                "invalid verify ring shape");
  TORCH_CHECK(ring_rawv.sizes() == torch::IntArrayRef({ring_rows, H, L, V}) &&
              ring_beta.sizes() == torch::IntArrayRef({ring_rows, H, L}) &&
              ring_rawv.scalar_type() == torch::kBFloat16 &&
              ring_rawk.scalar_type() == torch::kBFloat16 &&
              ring_g.scalar_type() == torch::kFloat32 &&
              ring_beta.scalar_type() == torch::kFloat32, "invalid verify ring dtype/shape");
  auto check_weight = [&](const torch::Tensor& t, int dim) {
    TORCH_CHECK(t.sizes() == torch::IntArrayRef({H * dim, CONV_W}) &&
                t.is_contiguous() && t.scalar_type() == torch::kFloat32,
                "conv weights must be contiguous fp32 [H*dim, 4]");
  };
  check_weight(w_q, K);
  check_weight(w_k, K);
  check_weight(w_v, V);
  TORCH_CHECK(A_log.numel() == H && dt_bias.numel() == H * K &&
              A_log.is_contiguous() && dt_bias.is_contiguous() &&
              A_log.scalar_type() == torch::kFloat32 &&
              dt_bias.scalar_type() == torch::kFloat32, "invalid gate weights");
  TORCH_CHECK(h0.stride(3) == 1 && h0.stride(2) == K &&
              h0.stride(1) == V * K,
              "recurrent state inner dimensions must be contiguous");
  kda_positive_layout(h0, "h0");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(h0.data_ptr()) % 16 == 0 &&
              h0.stride(0) % (16 / h0.element_size()) == 0,
              "verify state base and slot pitch must be 16-byte aligned");
  for (const auto& t : {ring_rawv, ring_rawk, ring_g, ring_beta})
    kda_positive_layout(t, "verify ring");
  auto check_index = [&](const torch::Tensor& t, int64_t count) {
    TORCH_CHECK(t.device() == x_q.device() && t.dim() == 1 && t.numel() >= count &&
                (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64),
                "verify indices must be int32/int64 vectors of sufficient length");
    kda_positive_layout(t, "verify index");
  };
  check_index(slot_idx, N);
  TORCH_CHECK(slot_idx.numel() == N, "verify state index count mismatch");
  check_index(scratch_idx, N);
  check_index(cu_seqlens, N + 1);
  if (ring_idx) check_index(*ring_idx, N);

  // Layout strides (in elements). The kernel addresses q/k/v, conv states and
  // scratch windows purely through these, so native sglang split/transpose
  // views are consumed without a contiguity copy.
  auto input_stride = [&](const torch::Tensor& x, int dim) -> int64_t {
    TORCH_CHECK(x.sizes() == torch::IntArrayRef({1, T, H, dim}) && x.scalar_type() == torch::kBFloat16,
                "Q/K/V and g must be bf16 [1, T, H, dim]");
    TORCH_CHECK(x.stride(3) == 1 && x.stride(2) == dim && x.stride(1) >= H * dim,
                "Q/K/V and g must have contiguous head/channel dimensions");
    return x.stride(1);
  };
  auto conv_strides = [&](const torch::Tensor& x, int dim) -> pla::kda_mtp::ConvStrides {
    TORCH_CHECK(x.dim() == 3 && x.size(0) == slots && x.size(1) == H * dim &&
                x.size(2) == CONV_WIN && x.scalar_type() == torch::kBFloat16,
                "conv states must be bf16 [slot, H*dim, 3]");
    TORCH_CHECK(x.stride(0) > 0 && x.stride(1) > 0 && x.stride(2) > 0,
                "conv state strides must be positive");
    return {x.stride(0), x.stride(1), x.stride(2)};
  };
  auto window_strides = [&](const torch::Tensor& x, int dim) -> pla::kda_mtp::WindowStrides {
    TORCH_CHECK(x.dim() == 4 && x.size(1) >= T_LOOP && x.size(2) == H * dim &&
                x.size(3) == CONV_WIN && x.scalar_type() == torch::kBFloat16,
                "conv windows must be bf16 [scratch, step, H*dim, 3]");
    TORCH_CHECK(x.stride(0) > 0 && x.stride(1) > 0 && x.stride(2) > 0 &&
                x.stride(3) > 0,
                "conv window strides must be positive");
    return {x.stride(0), x.stride(1), x.stride(2), x.stride(3)};
  };
  TORCH_CHECK(beta_in.dim() == 3 && beta_in.size(0) == 1 &&
              beta_in.size(1) == T && beta_in.size(2) == H &&
              beta_in.scalar_type() == torch::kBFloat16 &&
              beta_in.stride(2) == 1 && beta_in.stride(1) >= H,
              "beta must be bf16 [1, T, H] with contiguous heads");
  TORCH_CHECK(out.sizes() == x_v.sizes() && out.is_contiguous() &&
              out.scalar_type() == torch::kBFloat16,
              "output must be contiguous bf16");
  for (const auto& t : {cs_q, cs_k, cs_v, ic_q, ic_k, ic_v})
    kda_positive_layout(t, "conv state/window");
  TORCH_CHECK(ic_q.size(0) == ic_k.size(0) && ic_q.size(0) == ic_v.size(0),
              "verify scratch capacities must match");
  const pla::kda_mtp::VerifyStrides strides{
      input_stride(x_q, K), input_stride(x_k, K), input_stride(x_v, V),
      input_stride(g_in, K), beta_in.stride(1),
      conv_strides(cs_q, K), conv_strides(cs_k, K), conv_strides(cs_v, V),
      window_strides(ic_q, K), window_strides(ic_k, K), window_strides(ic_v, V),
      kda_replay_io(h0, ring_rawv, ring_rawk, ring_g, ring_beta, false,
                    slot_idx, ring_idx, ic_q.size(0), T)};

  pla::kda_mtp::OnormArgs onorm{nullptr, nullptr, nullptr, 0, 0.f};
  torch::Tensor onorm_staging;
  if (apply_onorm) {
    const auto& gate = *onorm_gate;
    const auto& weight = *onorm_weight;
    TORCH_CHECK(gate.device() == x_q.device() && weight.device() == x_q.device(),
                "output-norm tensors must share the verify device");
    TORCH_CHECK(gate.sizes() == x_v.sizes() && gate.scalar_type() == torch::kBFloat16 &&
                    gate.stride(3) == 1 && gate.stride(2) == V &&
                    gate.stride(1) >= H * V,
                "output-norm gate must be bf16 [1, T, H, 128] with contiguous "
                "head/channel dimensions");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == V && weight.is_contiguous() &&
                    weight.scalar_type() == torch::kFloat32,
                "output-norm weight must be contiguous fp32 [128]");
    TORCH_CHECK(std::isfinite(*onorm_eps) && *onorm_eps >= 0.0,
                "output-norm eps must be finite and non-negative");
    if (K == 128)
      onorm_staging = torch::empty({T, H, V}, x_q.options().dtype(torch::kFloat32));
    onorm = {gate.data_ptr(), weight.data_ptr<float>(),
             K == 128 ? onorm_staging.data_ptr<float>() : nullptr, gate.stride(1),
             static_cast<float>(*onorm_eps)};
  }

  sanity_verify_dspark_values(x_q, x_k, x_v, w_q, w_k, w_v, cs_q, cs_k, cs_v,
                              h0, ic_q, ic_k, ic_v, slot_idx, scratch_idx,
                              cu_seqlens, N, T, T_LOOP, slots, onorm_weight, ring_idx, ring_rows);


  pla::kda_mtp::launch_verify(
      x_q.data_ptr(), x_k.data_ptr(), x_v.data_ptr(),
      g_in.data_ptr(), beta_in.data_ptr(),
      w_q.data_ptr<float>(), w_k.data_ptr<float>(), w_v.data_ptr<float>(),
      cs_q.data_ptr(), cs_k.data_ptr(), cs_v.data_ptr(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), h0.data_ptr(),
      out.data_ptr(), ic_q.data_ptr(), ic_k.data_ptr(), ic_v.data_ptr(),
      ring_rawv.data_ptr(), ring_rawk.data_ptr(),
      ring_g.data_ptr<float>(), ring_beta.data_ptr<float>(),
      kda_index(slot_idx), kda_index(scratch_idx), kda_index(cu_seqlens),
      H, N, T_LOOP, L, (float)scale, (float)lower_bound, strides, onorm,
      pla::current_stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
