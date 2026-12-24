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

#include <torch/extension.h>
#include <c10/util/SmallVector.h>

#include "../../sanity_check.h"

#include "../kda_replayssm/kda_mtp_abi.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

inline void kda_positive_layout(const torch::Tensor& t, const char* name,
                                bool nonoverlap = true) {
  // ReplaySSM tensors have at most five dimensions; common layout checks use inline storage.
  c10::SmallVector<std::pair<int64_t, int64_t>, 5> axes;
  int64_t span = 1;
  for (int d = 0; d < t.dim(); ++d) {
    TORCH_CHECK(t.stride(d) > 0, name, " strides must be positive");
    if (t.size(d) > 1) axes.emplace_back(t.stride(d), t.size(d));
  }
  std::sort(axes.begin(), axes.end());
  for (const auto& axis : axes) {
    TORCH_CHECK(!nonoverlap || axis.first >= span, name, " has overlapping entries");
    TORCH_CHECK(axis.first <= (std::numeric_limits<int64_t>::max() - span) / (axis.second - 1),
                name, " stride span overflows int64");
    span += axis.first * (axis.second - 1);
  }
  TORCH_CHECK(t.numel() == 0 ||
      span <= static_cast<int64_t>(t.storage().nbytes() / t.element_size()) - t.storage_offset(),
      name, " exceeds its backing storage");
}

inline pla::kda_mtp::IndexArg kda_index(const torch::Tensor& t) {
  TORCH_CHECK(t.stride(0) > 0, "index stride must be positive");
  return {t.data_ptr(), t.scalar_type() == torch::kInt64, t.stride(0)};
}

inline pla::kda_mtp::RingStrides kda_ring_strides(
    const torch::Tensor& t, bool stacked, bool beta = false) {
  const int row = stacked ? 1 : 0;
  return {stacked ? t.stride(0) : 0, t.stride(row), t.stride(row + 1),
          t.stride(row + 2), beta ? 0 : t.stride(row + 3)};
}

inline bool kda_dense_inner(const torch::Tensor& t, int first) {
  int64_t stride = 1;
  for (int d = t.dim() - 1; d >= first; --d) {
    if (t.stride(d) != stride) return false;
    stride *= t.size(d);
  }
  return true;
}

inline pla::kda_mtp::ReplayIO kda_replay_io(
    const torch::Tensor& h0, const torch::Tensor& rawv, const torch::Tensor& rawk,
    const torch::Tensor& gate, const torch::Tensor& beta, bool stacked,
    const torch::Tensor& slot_idx, const std::optional<torch::Tensor>& ring_indices,
    int scratch_rows = 0, int tokens = 0) {
  pla::kda_mtp::ReplayIO io;
  const int row = stacked ? 1 : 0;
  io.dtype = h0.scalar_type() == torch::kBFloat16 ?
      pla::kda_mtp::StateDType::kBFloat16 : pla::kda_mtp::StateDType::kFloat32;
  io.state = {stacked ? h0.stride(0) : 0, h0.stride(row)};
  io.rawv = kda_ring_strides(rawv, stacked);
  io.rawk = kda_ring_strides(rawk, stacked);
  io.gate = kda_ring_strides(gate, stacked);
  io.beta = kda_ring_strides(beta, stacked, true);
  if (ring_indices && !ring_indices->is_same(slot_idx)) io.rings = kda_index(*ring_indices);
  io.state_slots = h0.size(row);
  io.key_dim = h0.size(-1);
  io.ring_rows = rawv.size(row);
  io.scratch_rows = scratch_rows;
  io.tokens = tokens;
  const int align = 16 / h0.element_size();
  io.state_aligned = reinterpret_cast<uintptr_t>(h0.data_ptr()) % 16 == 0 &&
      io.state.slot % align == 0 && io.state.layer % align == 0;
  io.dense_rings = kda_dense_inner(rawv, row + 1) && kda_dense_inner(rawk, row + 1) &&
      kda_dense_inner(gate, row + 1) && kda_dense_inner(beta, row + 1);
  return io;
}

inline std::vector<int64_t> kda_sglang_int32_values(
    const pla::sanity::Context& check, const at::Tensor& tensor) {
  auto values = check.integers(tensor);
  for (const auto value : values)
    check.check(value >= std::numeric_limits<int32_t>::min() &&
                    value <= std::numeric_limits<int32_t>::max(),
                "index value cannot be represented by the int32 kernel ABI: ", value);
  return values;
}

inline void kda_sglang_tensor(
    const pla::sanity::Context& check, const at::Tensor& tensor, const char* name) {
  check.tensor(tensor, name);
  for (const auto dimension : tensor.sizes())
    check.check(dimension <= std::numeric_limits<int32_t>::max(),
                name, " dimension exceeds the int32 kernel ABI");
}

inline void sanity_verify_dspark_inputs(
    const torch::Tensor& x_q, const torch::Tensor& x_k, const torch::Tensor& x_v,
    const torch::Tensor& g_in, const torch::Tensor& beta_in,
    const torch::Tensor& w_q, const torch::Tensor& w_k, const torch::Tensor& w_v,
    const torch::Tensor& cs_q, const torch::Tensor& cs_k, const torch::Tensor& cs_v,
    const torch::Tensor& A_log, const torch::Tensor& dt_bias,
    const torch::Tensor& h0, const torch::Tensor& out,
    const torch::Tensor& ic_q, const torch::Tensor& ic_k, const torch::Tensor& ic_v,
    const torch::Tensor& ring_rawv, const torch::Tensor& ring_rawk,
    const torch::Tensor& ring_g, const torch::Tensor& ring_beta,
    const torch::Tensor& slot_idx, const torch::Tensor& scratch_idx,
    const torch::Tensor& cu_seqlens, double scale, double lower_bound,
    const std::optional<torch::Tensor>& onorm_gate,
    const std::optional<torch::Tensor>& onorm_weight,
    const std::optional<double>& onorm_eps,
    const std::optional<torch::Tensor>& ring_idx) {
  const pla::sanity::Context sanity("kda_verify_dspark", x_q);
  if (sanity) {
    for (const auto& item : std::initializer_list<std::pair<const char*, torch::Tensor>>{
             {"x_q", x_q}, {"x_k", x_k}, {"x_v", x_v}, {"g", g_in},
             {"beta", beta_in}, {"w_q", w_q}, {"w_k", w_k}, {"w_v", w_v},
             {"cs_q", cs_q}, {"cs_k", cs_k}, {"cs_v", cs_v}, {"A_log", A_log},
             {"dt_bias", dt_bias}, {"h0", h0}, {"out", out},
             {"ic_q", ic_q}, {"ic_k", ic_k}, {"ic_v", ic_v},
             {"ring_rawv", ring_rawv}, {"ring_rawk", ring_rawk},
             {"ring_g", ring_g}, {"ring_beta", ring_beta},
             {"slot_idx", slot_idx}, {"scratch_idx", scratch_idx},
             {"cu_seqlens", cu_seqlens}})
      kda_sglang_tensor(sanity, item.second, item.first);
    if (ring_idx) kda_sglang_tensor(sanity, *ring_idx, "ring_idx");
    if (onorm_gate) kda_sglang_tensor(sanity, *onorm_gate, "onorm_gate");
    if (onorm_weight) kda_sglang_tensor(sanity, *onorm_weight, "onorm_weight");
    sanity.check(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)),
                 "scale must be representable as a finite float32 value");
    sanity.check(std::isfinite(lower_bound) && lower_bound < 0.0 &&
                     std::isfinite(static_cast<float>(lower_bound)),
                 "lower_bound must be a finite negative float32 value");
    if (onorm_eps)
      sanity.check(std::isfinite(static_cast<float>(*onorm_eps)) && *onorm_eps >= 0.0,
                   "onorm_eps must be a finite non-negative float32 value");
  }
}

inline void sanity_verify_dspark_values(
    const torch::Tensor& x_q, const torch::Tensor& x_k, const torch::Tensor& x_v,
    const torch::Tensor& w_q, const torch::Tensor& w_k, const torch::Tensor& w_v,
    const torch::Tensor& cs_q, const torch::Tensor& cs_k, const torch::Tensor& cs_v,
    const torch::Tensor& h0,
    const torch::Tensor& ic_q, const torch::Tensor& ic_k, const torch::Tensor& ic_v,
    const torch::Tensor& slot_idx, const torch::Tensor& scratch_idx,
    const torch::Tensor& cu_seqlens,
    int64_t N, int64_t T, int64_t T_LOOP, int64_t slots,
    const std::optional<torch::Tensor>& onorm_weight,
    const std::optional<torch::Tensor>& ring_idx, int64_t ring_rows) {
  const pla::sanity::Context sanity("kda_verify_dspark", x_q);
  if (sanity.values_enabled()) {
    const auto slot_values = kda_sglang_int32_values(sanity, slot_idx);
    const auto scratch_values = kda_sglang_int32_values(sanity, scratch_idx);
    const auto ring_values = ring_idx ? kda_sglang_int32_values(sanity, *ring_idx) : slot_values;
    const auto offsets = kda_sglang_int32_values(sanity, cu_seqlens);
    sanity.check(offsets.front() == 0 && offsets.back() == T,
                 "cu_seqlens must exactly cover the packed token storage");
    std::unordered_set<int64_t> ring_writers, window_writers;
    bool has_active_input = false;
    for (int n = 0; n < N; ++n) {
      // Output writes always cover T_LOOP positions, including padding rows;
      // ragged cu intervals would overlap the next request's output writes.
      sanity.check(offsets[n + 1] - offsets[n] == T_LOOP,
                   "verify requires a dense fixed token window for every request");
      const auto slot = slot_values[n];
      if (slot < 0) continue;
      has_active_input = true;
      sanity.check(slot < slots, "state slot is out of bounds at request ", n);
      const auto ring = ring_values[n];
      sanity.check(ring >= 0 && ring < ring_rows, "ring row is out of bounds at request ", n);
      const auto scratch = scratch_values[n];
      sanity.check(scratch >= 0 && scratch < ic_q.size(0) &&
                       scratch < ic_k.size(0) && scratch < ic_v.size(0),
                   "scratch row is out of bounds at request ", n);
      sanity.check(ring_writers.insert(ring).second,
                   "active requests must not write the same ring slot");
      sanity.check(window_writers.insert(scratch).second,
                   "active requests must not write the same scratch row");
      sanity.finite(h0.select(0, slot), "selected h0");
      sanity.finite(cs_q.select(0, slot), "selected cs_q");
      sanity.finite(cs_k.select(0, slot), "selected cs_k");
      sanity.finite(cs_v.select(0, slot), "selected cs_v");
      sanity.finite(x_q.narrow(1, offsets[n], T_LOOP), "selected x_q");
      sanity.finite(x_k.narrow(1, offsets[n], T_LOOP), "selected x_k");
      sanity.finite(x_v.narrow(1, offsets[n], T_LOOP), "selected x_v");
    }
    if (has_active_input) {
      sanity.finite(w_q, "w_q");
      sanity.finite(w_k, "w_k");
      sanity.finite(w_v, "w_v");
      if (onorm_weight) sanity.finite(*onorm_weight, "onorm_weight");
    }
    // Raw gate/beta logits (including the output-norm gate) can contain valid
    // saturating infinities.
  }
}

inline void sanity_fold_all_layers_inputs(
    const torch::Tensor& h0, const torch::Tensor& rawv, const torch::Tensor& rawk,
    const torch::Tensor& gk, const torch::Tensor& beta,
    const torch::Tensor& slot_idx, const torch::Tensor& accept_lens,
    const std::optional<torch::Tensor>& track_idx,
    const std::optional<torch::Tensor>& track_step,
    int64_t num_k_heads, int64_t null_block_id,
    const std::optional<torch::Tensor>& ring_idx) {
  const pla::sanity::Context sanity("kda_fold_all_layers", h0);
  if (sanity) {
    for (const auto& item : std::initializer_list<std::pair<const char*, torch::Tensor>>{
             {"h0", h0}, {"rawv", rawv}, {"rawk", rawk}, {"gk", gk},
             {"beta", beta}, {"slot_idx", slot_idx}, {"accept_lens", accept_lens}})
      kda_sglang_tensor(sanity, item.second, item.first);
    if (ring_idx) kda_sglang_tensor(sanity, *ring_idx, "ring_idx");
    if (track_idx) kda_sglang_tensor(sanity, *track_idx, "track_idx");
    if (track_step) kda_sglang_tensor(sanity, *track_step, "track_step");
    sanity.check(num_k_heads > 0 && num_k_heads <= std::numeric_limits<int32_t>::max(),
                 "num_k_heads must fit the positive int32 kernel ABI");
    sanity.check(null_block_id >= std::numeric_limits<int32_t>::min() &&
                     null_block_id <= std::numeric_limits<int32_t>::max(),
                 "null_block_id must fit the int32 kernel ABI");
  }
}

inline void sanity_fold_all_layers_values(
    const torch::Tensor& h0, const torch::Tensor& rawv, const torch::Tensor& rawk,
    const torch::Tensor& beta,
    const torch::Tensor& slot_idx, const torch::Tensor& accept_lens,
    const std::optional<torch::Tensor>& track_idx,
    const std::optional<torch::Tensor>& track_step,
    int64_t B, int64_t L, int64_t slots, int64_t null_block_id,
    const std::optional<torch::Tensor>& ring_idx, int64_t ring_rows) {
  const pla::sanity::Context sanity("kda_fold_all_layers", h0);
  if (sanity.values_enabled()) {
    const bool has_track = track_idx.has_value() && track_step.has_value();
    const auto slots_in = kda_sglang_int32_values(sanity, slot_idx);
    const auto rings = ring_idx ? kda_sglang_int32_values(sanity, *ring_idx) : slots_in;
    const auto accepts = kda_sglang_int32_values(sanity, accept_lens);
    const auto tracks = has_track ? kda_sglang_int32_values(sanity, *track_idx)
                                 : std::vector<int64_t>{};
    const auto steps = has_track ? kda_sglang_int32_values(sanity, *track_step)
                                : std::vector<int64_t>{};
    std::unordered_set<int64_t> writers;
    for (int64_t n = 0; n < B; ++n) {
      if (slots_in[n] <= null_block_id || accepts[n] <= 0 || rings[n] < 0) continue;
      sanity.check(accepts[n] <= L,
                   "accepted prefix length exceeds ring length, request ", n);
      sanity.check(slots_in[n] >= 0 && slots_in[n] < slots,
                   "state slot out of bounds at request ", n);
      sanity.check(rings[n] < ring_rows, "ring row out of bounds at request ", n);
      sanity.check(writers.insert(slots_in[n]).second,
                   "active requests must not update the same state slot");
    }
    for (int64_t n = 0; n < B; ++n) {
      const auto slot = slots_in[n];
      if (slot <= null_block_id || accepts[n] <= 0 || rings[n] < 0) continue;
      if (has_track && tracks[n] > null_block_id && steps[n] >= 0) {
        sanity.check(tracks[n] >= 0 && tracks[n] < slots && steps[n] < accepts[n],
                     "tracking slot/step is outside the state pool or accepted prefix");
        const bool same_final_state = tracks[n] == slot && steps[n] == accepts[n] - 1;
        sanity.check(same_final_state || writers.insert(tracks[n]).second,
                     "tracking writes overlap another state update");
      }
      sanity.finite(h0.select(1, slot), "selected h0");
      sanity.finite(rawv.select(1, rings[n]).narrow(2, 0, accepts[n]), "accepted rawv");
      sanity.finite(rawk.select(1, rings[n]).narrow(2, 0, accepts[n]), "accepted rawk");
      // gk is a pre-exp gate: -Inf validly means zero decay.
      sanity.finite(beta.select(1, rings[n]).narrow(2, 0, accepts[n]), "accepted beta");
    }
  }
}
