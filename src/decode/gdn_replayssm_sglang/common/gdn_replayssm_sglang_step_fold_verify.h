// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../gdn_replayssm/common/gdn_replayssm_abi.h"

struct __ppu_bfloat16;

namespace pla::gdn_replayssm::step_fold {

using BF16 = __ppu_bfloat16;

// Fixed local geometry for step-fold verification (MTP112/213/314).
constexpr int H = 16, HV = 48, K = 128, V = 128;
constexpr int Ring = 16, MaxSteps = 4;

struct DecayArgs {
  Tensor gates, decays, pending, slots, replay, counts, base;
  int layers, batch, state_slots, replay_slots;
};

void launch_prepare_step_fold_decays(const DecayArgs&, hggcStream_t);

enum class StateType { BF16, FP16, FP32 };

struct Args {
  const BF16 *q, *k, *v, *a, *b;
  const float* al;
  const float* bias_fp32;
  const BF16* bias_bf16;
  BF16* out;
  void* state;
  float *ds, *ks, *gs;
  const int *offset;
  const int *states;  // SGLang decode graph slot indices.
  const int *replay, *wp, *base;
  const signed char *flush;
  const float *decays;
  int stride_qkv, stride_ab, slots, rings, rows, spec_len;
  float scale;
};

void launch_step_fold_verify(const Args& args, StateType dtype, bool reduced_projection,
                             int batch, hggcStream_t stream);

}  // namespace pla::gdn_replayssm::step_fold
