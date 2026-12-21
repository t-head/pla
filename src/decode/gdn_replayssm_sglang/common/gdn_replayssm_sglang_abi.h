// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../gdn_replayssm/common/gdn_replayssm_abi.h"

namespace pla::gdn_replayssm {

struct Cursors {
  Tensor wp, base, flush, accepted, replay, slots;
  int batch, replay_slots, capacity, max_steps, buffer_len, null_slot;
  bool fold_every_commit;
};

struct ConvScatterOut {
  int32_t* slots = nullptr;
  int32_t* track_steps = nullptr;
  int32_t* src = nullptr;
  const int32_t* track_in = nullptr;
  const int32_t* steps_in = nullptr;
};

struct ConvIndexArg {
  const void* data = nullptr;
  int64_t stride = 1;
  bool is_i64 = false;
};

struct ConvScatterParams {
  const void* src = nullptr;
  void* dst = nullptr;
  ConvIndexArg dst_idx{}, step_idx{}, src_idx{}, track_idx{}, track_step{};
  int64_t src_s0 = 0, src_s1 = 0, src_s2 = 0, src_s3 = 0, src_s4 = 0;
  int64_t dst_s0 = 0, dst_s1 = 0, dst_s2 = 0, dst_s3 = 0;
  int layers = 0, dim = 0, km1 = 0, batch = 0;
  int src_req_size = 0, src_step_size = 0, dst_req_size = 0;
  int elem_bytes = 0;
  int null_slot = -1;
  bool has_track = false;
};

struct SglangCommitPlan {
  FastCommitPlan fast;
  std::size_t shared = 0;
};

void launch_sglang_fold_and_verify(const Verify&, hggcStream_t);
SglangCommitPlan plan_sglang_materialize(const Commit&);
void launch_sglang_materialize(const Commit&, const SglangCommitPlan&, hggcStream_t);
void launch_sglang_materialize_after_verify(const Commit&, const SglangCommitPlan&, int, bool, hggcStream_t);
void launch_sglang_finish(const Commit&, hggcStream_t);
void launch_cursors(const Cursors&, hggcStream_t);
bool can_fuse_sglang_cursors_finish(const Cursors&);
void launch_sglang_cursors_finish(const Cursors&, int, hggcStream_t, ConvScatterOut = {});
void launch_sglang_conv_scatter_prep(const Cursors&, ConvScatterOut, hggcStream_t);
void launch_sglang_conv_scatter(const ConvScatterParams&, hggcStream_t);
bool try_finish_and_scatter_single(const Cursors&, int, const ConvScatterParams&, hggcStream_t);

}  // namespace pla::gdn_replayssm
