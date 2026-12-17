// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <hggc_runtime.h>

namespace pla::gdn_replayssm {

enum DType : int { F32, F16, BF16, I32, I64, I8 };

struct Tensor {
  void* data = nullptr;
  int64_t stride[6] = {};
  DType dtype = F32;
};

struct Verify {
  Tensor q, k, v, a, b, A_log, dt_bias, state;
  Tensor d, keys, g, rawv, rawk, beta, out;
  Tensor starts, slots, replay, wp, base, flush;
  float* workspace = nullptr;
  int batch, heads, value_heads, key_dim, value_dim, capacity, max_steps;
  int state_slots, replay_slots, tokens, null_slot;
  float scale;
  bool normalize, exact, residual, tf32, processed_gates = false;
  bool legacy_dot_precision = false;
  int mode, norm_policy = 1;
  float epsilon = 1e-6f;
};

inline bool small_verify_aligned(const Verify& p) {
  auto aligned = [](const Tensor& t, int bytes, int elements) {
    return t.data && (reinterpret_cast<uintptr_t>(t.data) & (bytes - 1)) == 0 &&
           t.stride[0] % elements == 0;
  };
  return aligned(p.state, 16, 4) && aligned(p.keys, 16, 8) && aligned(p.d, 16, 8) &&
         aligned(p.q, 8, 4) && aligned(p.k, 16, 8);
}

struct Commit {
  Tensor state, d, keys, g, dr, kr;
  Tensor slots, replay, wp, base, flush, accepted, track, steps;
  int layers, batch, heads, value_heads, key_dim, value_dim, capacity;
  int state_slots, replay_slots, null_slot;
  bool residual, tracking;
  bool extended_base = false;
};

struct FastCommitPlan {
  int tile_v = 0;
  int64_t head_work = 0;
  std::size_t shared = 0;
};

enum HistoryFormat : int { CompactDKG, RawWindow, CachedUKG };

struct Materialize {
  Tensor state, values, keys, gates, value_residual, key_residual, beta;
  Tensor state_indices, replay_indices, lengths, starts, buffers, metadata_indices;
  Tensor targets, enabled, items, n_items, descriptors;
  int layers, batch, heads, value_heads, key_dim, value_dim, capacity;
  int state_slots, replay_slots, metadata_slots, null_slot;
  HistoryFormat format;
  int norm_policy = 1;
  float epsilon = 1e-6f;
  bool residual = false;
  int overflow_steps = 0;
};

void launch_verify(const Verify&, hggcStream_t);
void launch_materialize(const Materialize&, hggcStream_t);
FastCommitPlan plan_fast_commit(const Commit&);
void launch_fast_commit(const Commit&, const FastCommitPlan&, hggcStream_t);
bool launch_fast_commit(const Commit&, hggcStream_t);

}
