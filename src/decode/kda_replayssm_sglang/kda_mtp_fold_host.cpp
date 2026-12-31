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

// Torch-facing wrappers for the KDA MTP fold and conv-scatter kernels.
// The shared device implementation is reached through kda_mtp_abi.h.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

#include "sanity_checks.h"
#include "../../bypass_exec.h"
#include "../../op_forge_case.h"
#include "../../ppu_torch_stream.h"
#include "../kda_replayssm/kda_mtp_abi.h"

namespace {
void check_fold(const torch::Tensor& t, const char* nm, int dim) {
  TORCH_CHECK(t.is_cuda(), nm, " must be CUDA");
  TORCH_CHECK(t.dim() == dim, nm, " expected ", dim, " dims, got ", t.dim());
}

}  // namespace

static bool fold_all_layers(torch::Tensor h0, torch::Tensor rawv,
                         torch::Tensor rawk, torch::Tensor gk,
                         torch::Tensor beta, torch::Tensor slot_idx,
                         torch::Tensor accept_lens,
                         std::optional<torch::Tensor> track_idx,
                         std::optional<torch::Tensor> track_step,
                         int64_t num_k_heads, int64_t null_block_id,
                         std::optional<torch::Tensor> ring_idx,
                         const pla::kda_mtp::PackedRollback* rollback) {
  if (pla::bypass::enabled()) {
    if (pla::instrument::show_params()) pla::instrument::dump_metadata("kda_fold_all_layers", {
        {"h0", &h0}, {"rawv", &rawv}, {"rawk", &rawk}, {"gk", &gk},
        {"beta", &beta}, {"slot_idx", &slot_idx}, {"accept_lens", &accept_lens},
        {"track_idx", track_idx ? &*track_idx : nullptr},
        {"track_step", track_step ? &*track_step : nullptr},
        {"ring_idx", ring_idx ? &*ring_idx : nullptr}},
        "num_k_heads=" + std::to_string(num_k_heads) +
        " null_block_id=" + std::to_string(null_block_id));
    return true;
  }
  sanity_fold_all_layers_inputs(h0, rawv, rawk, gk, beta, slot_idx, accept_lens,
                                track_idx, track_step, num_k_heads, null_block_id, ring_idx);
  check_fold(h0, "h0", 5);
  const c10::cuda::CUDAGuard device_guard(h0.device());
  check_fold(rawv, "rawv", 5);
  check_fold(rawk, "rawk", 5);
  check_fold(gk, "gk", 5);
  check_fold(beta, "beta", 4);
  TORCH_CHECK(h0.scalar_type() == torch::kFloat32 || h0.scalar_type() == torch::kBFloat16,
              "h0 must be fp32/bf16");
  TORCH_CHECK(rawv.scalar_type() == torch::kBFloat16 &&
                  rawk.scalar_type() == torch::kBFloat16,
              "rawv/rawk must be bf16");
  TORCH_CHECK(gk.scalar_type() == torch::kFloat32 &&
                  beta.scalar_type() == torch::kFloat32,
              "gk/beta must be fp32");

  const int layers = h0.size(0), HV = h0.size(2), V = h0.size(3),
            K = h0.size(4);
  TORCH_CHECK(K == 128 || (K == 64 && V == 128), "expected K=128 or K=64 with V=128");
  const int B = slot_idx.size(0), L = rawv.size(3);
  TORCH_CHECK(num_k_heads > 0 && HV % num_k_heads == 0 && V > 0 &&
              layers > 0 && HV > 0 && L >= 1 && L <= 32,
              "fold requires grouped heads, positive dimensions, and ring length 1..32");
  TORCH_CHECK(h0.stride(4) == 1 && h0.stride(3) == K && h0.stride(2) == V * K,
              "fold state inner dimensions must be contiguous");
  TORCH_CHECK(track_idx.has_value() == track_step.has_value(),
              "tracking indices and steps must be supplied together");
  const int slots = h0.size(1), ring_rows = rawv.size(1);
  TORCH_CHECK(rawv.sizes() == torch::IntArrayRef({layers, ring_rows, HV, L, V}) &&
              rawk.sizes() == torch::IntArrayRef({layers, ring_rows, num_k_heads, L, K}) &&
              gk.sizes() == torch::IntArrayRef({layers, ring_rows, HV, L, K}) &&
              beta.sizes() == torch::IntArrayRef({layers, ring_rows, HV, L}),
              "fold ring shape mismatch");
  for (const auto& t : {h0, rawv, rawk, gk, beta}) {
    TORCH_CHECK(t.device() == h0.device(), "fold tensors must share one device");
    kda_positive_layout(t, "fold state/ring");
  }
  auto check_index = [&](const torch::Tensor& t) {
    TORCH_CHECK(t.device() == h0.device() && t.dim() == 1 && t.numel() == B &&
                (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64),
                "fold indices must be int32/int64 [B] on the state device");
    kda_positive_layout(t, "fold index");
  };
  check_index(slot_idx);
  check_index(accept_lens);
  if (ring_idx) check_index(*ring_idx);
  if (track_idx.has_value()) {
    check_index(*track_idx);
    check_index(*track_step);
  }
  if (B == 0) return true;
  const bool has_track = track_idx.has_value() && track_step.has_value();

  sanity_fold_all_layers_values(h0, rawv, rawk, beta, slot_idx, accept_lens,
                                track_idx, track_step, B, L, slots, null_block_id, ring_idx, ring_rows);

  const auto replay = kda_replay_io(h0, rawv, rawk, gk, beta, true, slot_idx, ring_idx);
  const auto ti = kda_index(has_track ? *track_idx : slot_idx);
  const auto ts = kda_index(has_track ? *track_step : accept_lens);

  const bool launched = pla::kda_mtp::try_launch_fold(
      h0.data_ptr(), rawv.data_ptr(), rawk.data_ptr(),
      gk.data_ptr<float>(), beta.data_ptr<float>(), kda_index(slot_idx),
      kda_index(accept_lens), ti, ts,
      h0.stride(0), h0.stride(1), rawv.stride(0), rawv.stride(1),
      rawk.stride(0), rawk.stride(1), gk.stride(0), gk.stride(1),
      beta.stride(0), beta.stride(1), layers, B, (int)num_k_heads, HV, V, L,
      (int)null_block_id, has_track, replay, pla::current_stream(), rollback);
  if (launched) C10_CUDA_KERNEL_LAUNCH_CHECK();
  return launched;
}

void kda_fold_all_layers(torch::Tensor h0, torch::Tensor rawv,
                         torch::Tensor rawk, torch::Tensor gk,
                         torch::Tensor beta, torch::Tensor slot_idx,
                         torch::Tensor accept_lens,
                         std::optional<torch::Tensor> track_idx,
                         std::optional<torch::Tensor> track_step,
                         int64_t num_k_heads, int64_t null_block_id,
                         std::optional<torch::Tensor> ring_idx) {
  fold_all_layers(h0, rawv, rawk, gk, beta, slot_idx, accept_lens, track_idx,
                  track_step, num_k_heads, null_block_id, ring_idx, nullptr);
}

// Views backed by the same allocation can rely on the original launch order.
// A conservative byte-range check also covers separate storages over one buffer.
static bool overlaps(const torch::Tensor& a, const torch::Tensor& b) {
  const auto x = reinterpret_cast<uintptr_t>(a.storage().data_ptr().get());
  const auto y = reinterpret_cast<uintptr_t>(b.storage().data_ptr().get());
  return x <= y ? y - x < a.storage().nbytes() : x - y < b.storage().nbytes();
}

bool kda_try_fold_rollback(torch::Tensor h0, torch::Tensor rawv, torch::Tensor rawk,
                           torch::Tensor gk, torch::Tensor beta, torch::Tensor slots,
                           torch::Tensor accept, int64_t heads, int64_t null_block,
                           std::optional<torch::Tensor> rings, torch::Tensor dst,
                           torch::Tensor src, torch::Tensor step,
                           std::optional<torch::Tensor> source) {
  if (pla::bypass::enabled() || pla::sanity::enabled() ||
      !h0.is_cuda() || h0.dim() != 5 || h0.size(0) != 1 ||
      (h0.size(4) != 64 && h0.size(4) != 128) || h0.size(3) != 128 ||
      (h0.scalar_type() != torch::kFloat32 && h0.scalar_type() != torch::kBFloat16) || slots.dim() != 1 || slots.numel() == 0 ||
      src.dim() != 5 || dst.dim() != 4 || src.size(0) != 1 || dst.size(0) != 1 ||
      src.device() != h0.device() || dst.device() != h0.device() ||
      src.scalar_type() != torch::kBFloat16 || dst.scalar_type() != torch::kBFloat16 ||
      dst.size(2) != src.size(3) || dst.size(3) != src.size(4) ||
      heads <= 0 || heads > INT32_MAX ||
      dst.size(2) != 2 * heads * h0.size(4) + h0.size(2) * 128 || dst.size(3) != 3 ||
      dst.stride(2) != src.stride(3) || dst.stride(3) != src.stride(4) ||
      !((dst.stride(2) == 1 && dst.stride(3) == dst.size(2)) ||
        (dst.stride(2) == 3 && dst.stride(3) == 1)) ||
      (reinterpret_cast<uintptr_t>(dst.data_ptr()) | reinterpret_cast<uintptr_t>(src.data_ptr())) % 16 ||
      src.stride(1) % 8 || src.stride(2) % 8 || dst.stride(1) % 8 ||
      dst.size(1) > INT32_MAX || src.size(1) > INT32_MAX || src.size(2) > INT32_MAX ||
      pla::kda_mtp::conv_packed_gate() != 0) return false;
  const auto valid_index = [&](const torch::Tensor& t) {
    return t.device() == h0.device() && t.dim() == 1 && t.numel() == slots.numel() &&
           (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64);
  };
  if (!valid_index(step) || (source && !valid_index(*source))) return false;
  for (const auto& input : {h0, rawv, rawk, gk, beta, slots, accept, step, src})
    if (input.device() != h0.device() || overlaps(dst, input)) return false;
  if ((rings && (rings->device() != h0.device() || overlaps(dst, *rings))) ||
      (source && (overlaps(dst, *source) || overlaps(h0, *source))) ||
      overlaps(h0, src) || overlaps(h0, slots) || overlaps(h0, step)) return false;

  kda_positive_layout(dst, "conv destination");
  kda_positive_layout(src, "conv source", false);
  kda_positive_layout(step, "conv step indices");
  if (source) kda_positive_layout(*source, "conv source indices");
  pla::kda_mtp::PackedRollback rollback{
      dst.data_ptr(), src.data_ptr(), kda_index(step),
      source ? kda_index(*source) : pla::kda_mtp::IndexArg{nullptr, false, 1},
      dst.stride(1) / 8, src.stride(1) / 8, src.stride(2) / 8, dst.size(2) * 3 / 8,
      static_cast<int>(dst.size(1)), static_cast<int>(src.size(1)), static_cast<int>(src.size(2))};
  return fold_all_layers(h0, rawv, rawk, gk, beta, slots, accept, std::nullopt,
                         std::nullopt, heads, null_block, rings, &rollback);
}

void kda_conv_window_scatter(torch::Tensor dst, torch::Tensor src,
                             torch::Tensor dst_idx, torch::Tensor step_idx,
                             std::optional<torch::Tensor> src_idx) {
  if (pla::bypass::enabled()) {
    if (pla::instrument::show_params()) pla::instrument::dump_metadata("kda_conv_window_scatter", {
        {"dst", &dst}, {"src", &src}, {"dst_idx", &dst_idx}, {"step_idx", &step_idx},
        {"src_idx", src_idx ? &*src_idx : nullptr}});
    return;
  }
  const pla::sanity::Context sanity("kda_conv_window_scatter", dst);
  if (sanity) {
    for (const auto& item : std::initializer_list<std::pair<const char*, torch::Tensor>>{
             {"dst", dst}, {"src", src}, {"dst_idx", dst_idx}, {"step_idx", step_idx}})
      kda_sglang_tensor(sanity, item.second, item.first);
  }
  TORCH_CHECK(dst.dim() == 4 && src.dim() == 5, "ranks: dst 4, src 5");
  TORCH_CHECK(dst.is_cuda() && src.device() == dst.device() &&
              dst.scalar_type() == src.scalar_type(),
              "conv source and destination must have the same CUDA device and dtype");
  const c10::cuda::CUDAGuard device_guard(dst.device());
  TORCH_CHECK(src.size(0) == dst.size(0) && src.size(3) == dst.size(2) &&
              src.size(4) == dst.size(3), "conv source/destination shape mismatch");
  TORCH_CHECK((dst.stride(3) == 1 && dst.stride(2) == dst.size(3)) ||
              (dst.stride(2) == 1 && dst.stride(3) == dst.size(2)),
              "conv destination inner dimensions must be contiguous");
  kda_positive_layout(dst, "conv destination");
  kda_positive_layout(src, "conv source", false);
  TORCH_CHECK(dst_idx.device() == dst.device() && step_idx.device() == dst.device() &&
              dst_idx.dim() == 1 && step_idx.dim() == 1 &&
              dst_idx.numel() == step_idx.numel(), "invalid conv scatter indices");
  auto check_index = [&](const torch::Tensor& t) {
    TORCH_CHECK(t.device() == dst.device() && t.dim() == 1 && t.numel() == dst_idx.numel() &&
                (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64),
                "conv scatter indices must be int32/int64 [B] on the same device");
    kda_positive_layout(t, "conv scatter index");
  };
  check_index(dst_idx);
  check_index(step_idx);
  if (src_idx) {
    check_index(*src_idx);
    if (sanity) kda_sglang_tensor(sanity, *src_idx, "src_idx");
  }
  const int layers = dst.size(0), dim = dst.size(2), km1 = dst.size(3);
  if (sanity) {
    sanity.check(dst_idx.numel() == 0 || (layers > 0 && dim > 0),
                 "nonempty scatter requires positive layer/channel dimensions");
    if (sanity.values_enabled()) {
      const auto destinations = kda_sglang_int32_values(sanity, dst_idx);
      const auto steps = kda_sglang_int32_values(sanity, step_idx);
      const auto sources = src_idx ? kda_sglang_int32_values(sanity, *src_idx) :
                                   std::vector<int64_t>{};
      std::unordered_set<int64_t> writers;
      for (size_t n = 0; n < steps.size(); ++n) {
        const int64_t source = src_idx ? sources[n] : static_cast<int64_t>(n);
        // Negative steps and destinations are documented no-op masks.
        if (steps[n] < 0 || destinations[n] < 0 || source < 0) continue;
        sanity.check(destinations[n] < dst.size(1) &&
                         source < src.size(1) && steps[n] < src.size(2),
                     "active conv scatter destination/source step is out of bounds");
        sanity.check(writers.insert(destinations[n]).second,
                     "active requests must not scatter into the same conv slot");
        // The copy is byte-exact, so NaN/Inf in the source is permitted here.
      }
    }
  }
  const int reqs = step_idx.size(0);
  if (reqs == 0) return;
  TORCH_CHECK(km1 >= 1 && km1 <= 4,
              "conv scatter: unsupported conv window ", km1);
  pla::kda_mtp::ConvDType dtype;
  if (dst.scalar_type() == torch::kBFloat16) {
    dtype = pla::kda_mtp::ConvDType::kBFloat16;
  } else {
    TORCH_CHECK(dst.scalar_type() == torch::kFloat32,
                "conv scatter: unsupported dtype ", dst.scalar_type());
    dtype = pla::kda_mtp::ConvDType::kFloat32;
  }
  pla::kda_mtp::launch_conv_scatter(
      dtype, km1, src.data_ptr(), dst.data_ptr(),
      kda_index(dst_idx), kda_index(step_idx),
      src_idx ? kda_index(*src_idx) : pla::kda_mtp::IndexArg{nullptr, false, 1},
      layers, dim, reqs,
      src.stride(0), src.stride(1), src.stride(2), src.stride(3), src.stride(4),
      dst.stride(0), dst.stride(1), dst.stride(2), dst.stride(3),
      (int)src.size(1), (int)src.size(2), (int)dst.size(1),
      pla::current_stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool kda_try_conv_window_scatter_3(
    torch::Tensor dst0, torch::Tensor src0,
    torch::Tensor dst1, torch::Tensor src1,
    torch::Tensor dst2, torch::Tensor src2,
    torch::Tensor dst_idx, torch::Tensor step_idx,
    std::optional<torch::Tensor> src_idx) {
  if (pla::bypass::enabled() || pla::sanity::enabled() ||
      pla::kda_mtp::conv_packed_gate() != 0)
    return false;
  if (!dst0.is_cuda() || dst_idx.dim() != 1 || step_idx.dim() != 1 ||
      dst_idx.numel() != step_idx.numel() || dst_idx.device() != dst0.device() ||
      step_idx.device() != dst0.device() ||
      (dst_idx.scalar_type() != torch::kInt32 && dst_idx.scalar_type() != torch::kInt64) ||
      (step_idx.scalar_type() != torch::kInt32 && step_idx.scalar_type() != torch::kInt64))
    return false;
  if (dst_idx.stride(0) <= 0 || step_idx.stride(0) <= 0) return false;
  if (src_idx && (src_idx->device() != dst0.device() || src_idx->dim() != 1 ||
                  src_idx->numel() != dst_idx.numel() || src_idx->stride(0) <= 0 ||
                  (src_idx->scalar_type() != torch::kInt32 &&
                   src_idx->scalar_type() != torch::kInt64)))
    return false;
  const int64_t reqs = step_idx.numel();
  if (reqs == 0) return true;
  if (dst0.dim() != 4 || src0.dim() != 5) return false;
  const int64_t layers = dst0.size(0), dst_reqs = dst0.size(1);
  const int64_t src_reqs = src0.size(1), src_steps = src0.size(2);
  if (layers <= 0 || layers > 65535 || reqs > INT32_MAX ||
      dst_reqs <= 0 || dst_reqs > INT32_MAX ||
      src_reqs <= 0 || src_reqs > INT32_MAX ||
      src_steps <= 0 || src_steps > INT32_MAX)
    return false;

  const torch::Tensor dsts[3] = {dst0, dst1, dst2};
  const torch::Tensor srcs[3] = {src0, src1, src2};
  pla::kda_mtp::PackedConvPair pairs[3]{};
  constexpr int64_t kElems = sizeof(uint4) / sizeof(at::BFloat16);  // 8
  for (int i = 0; i < 3; ++i) {
    const auto& d = dsts[i];
    const auto& s = srcs[i];
    if (d.device() != dst0.device() || s.device() != dst0.device() ||
        d.scalar_type() != torch::kBFloat16 || s.scalar_type() != torch::kBFloat16 ||
        d.dim() != 4 || s.dim() != 5 ||
        d.size(0) != layers || s.size(0) != layers ||
        d.size(1) != dst_reqs || s.size(1) != src_reqs || s.size(2) != src_steps ||
        d.size(3) != 3 || s.size(4) != 3 || d.size(2) != s.size(3) || d.size(2) <= 0)
      return false;
    const int64_t dim = d.size(2);
    const bool inner_packed =
        (s.stride(3) == 3 && s.stride(4) == 1 && d.stride(2) == 3 && d.stride(3) == 1) ||
        (s.stride(3) == 1 && s.stride(4) == dim && d.stride(2) == 1 && d.stride(3) == dim);
    if (!inner_packed || (dim * 3) % kElems != 0 ||
        s.stride(0) % kElems != 0 || s.stride(1) % kElems != 0 || s.stride(2) % kElems != 0 ||
        d.stride(0) % kElems != 0 || d.stride(1) % kElems != 0 ||
        (reinterpret_cast<uintptr_t>(d.data_ptr()) |
         reinterpret_cast<uintptr_t>(s.data_ptr())) % 16 != 0)
      return false;
    for (int ax = 0; ax < d.dim(); ++ax) if (d.stride(ax) <= 0) return false;
    for (int ax = 0; ax < s.dim(); ++ax) if (s.stride(ax) <= 0) return false;
    if (overlaps(d, dst_idx) || overlaps(d, step_idx) ||
        (src_idx && overlaps(d, *src_idx)))
      return false;
    for (int j = 0; j < 3; ++j) {
      if (overlaps(d, srcs[j])) return false;
      if (j < i && overlaps(d, dsts[j])) return false;
    }
    kda_positive_layout(d, "conv destination");
    kda_positive_layout(s, "conv source", false);
    pairs[i] = {d.data_ptr(), s.data_ptr(),
                d.stride(0) / kElems, d.stride(1) / kElems,
                s.stride(0) / kElems, s.stride(1) / kElems, s.stride(2) / kElems,
                (dim * 3) / kElems};
  }
  const c10::cuda::CUDAGuard device_guard(dst0.device());
  const bool launched = pla::kda_mtp::try_launch_conv_scatter3(
      pairs, kda_index(dst_idx), kda_index(step_idx),
      src_idx ? kda_index(*src_idx) : pla::kda_mtp::IndexArg{nullptr, false, 1},
      static_cast<int>(layers), static_cast<int>(reqs),
      static_cast<int>(src_reqs), static_cast<int>(src_steps), static_cast<int>(dst_reqs),
      pla::current_stream());
  if (launched) C10_CUDA_KERNEL_LAUNCH_CHECK();
  return launched;
}
