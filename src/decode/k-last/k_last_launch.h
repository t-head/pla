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

#include <cstdint>
#include <hggc_runtime.h>

namespace pla {

struct KLastDecodePlan {
    enum class Kind { Fallback, Small, Rolling, BulkSplit, BulkWhole, SmallBulk };
    Kind kind = Kind::Fallback;
    int state_pitch = 128;
};

// Tensor-independent ABI; validation and optional tensor handling stay in the
// existing Torch wrapper.
struct KLastDecodeArgs {
    const void *q, *k, *v, *gate, *beta, *dt_bias;
    const float* a_log;
    void *state, *out;
    const int32_t *cu_seqlens, *state_indices;
    int64_t state_stride;
    int q_stride, k_stride, v_stride, gate_stride, beta_stride;
    int batch, heads, state_slots, tokens;
    float scale, softplus_beta_or_lower_bound, softplus_threshold;
    bool use_lower_bound, use_qk_l2norm, is_sglang, bf16_state;
};

// Select a compiled transport/row layout from device capacity and logical work.
KLastDecodePlan k_last_decode_plan(int device, int batch, int heads, bool bf16_state,
                                   int fallback_rows);
void launch_k_last_decode(const KLastDecodeArgs& args, KLastDecodePlan plan, hggcStream_t stream);

// Metadata may mix int32 and int64 on the same call, e.g. after cumsum.
// Preserve the original widths so graph replay does not need cast kernels.
struct KdaIndexView {
    const void* data;
    bool wide;
};

// Indexed KDA takes strided outputs and mixed-width metadata directly.
struct KdaIndexed64Args {
    const void *q, *k, *v, *g, *beta;
    const float *a_log, *bias;
    float* state;
    void* out;
    KdaIndexView offsets, indices, accepted;
    int64_t q_row, k_row, v_row, g_row, beta_row, out_row;
    int64_t state_slot, index_row, slots, columns;
    int tokens, heads, batch;
    float lower_bound;
    bool is_sglang, fp16;
};

void launch_kda_indexed64(const KdaIndexed64Args& args, hggcStream_t stream);

// The dense chain owns a private FP32 state; storage dtype applies only to
// initial reads and checkpoint writes. Pool pitches remain caller supplied.
struct KLastVerifyArgs {
    const void *q, *k, *v, *gate, *beta;
    const float *a_log, *dt_bias;
    const void *state;
    void *cache, *out;
    const int32_t *cu_seqlens, *state_indices, *cache_indices;
    int64_t state_stride, cache_stride, cache_step_stride;
    int q_stride, k_stride, v_stride, gate_stride;
    int batch, heads, max_steps, tokens, state_slots, cache_slots;
    float scale, lower_bound;
    bool bf16_state;
};

// Zero keeps the established PLA rolling path.
int k_last_verify_splits(int device, int batch, int heads, bool bf16_state);
void launch_k_last_verify(const KLastVerifyArgs& args, int splits, hggcStream_t stream);

// Rectangular chain verify. SGLang snapshots use independent request/step
// pitches, while a vLLM slot table points directly into the persistent pool.
struct KdaChain64Args {
    const void *q, *k, *v, *gate, *beta, *dt;
    const float* a_log;
    void *state, *cache, *out;
    const int32_t *cu, *slots, *scratch, *accepted;
    int64_t state_pitch, cache_pitch, step_pitch;
    int64_t qs, ks, vs, gs, bs, slot_pitch;
    int batch, heads, tokens, steps, state_slots, cache_slots, columns;
    float scale, gate_parameter, threshold;
    bool bounded, normalize, sglang, update, fp32_dt, fp16, bf16_state;
};
void launch_kda_chain64(const KdaChain64Args& args, hggcStream_t stream);

// Linear DK64/DV128 verify with vLLM slots or SGLang scratch.
// Returns false without launching when disabled or when the layout is not supported.
bool launch_kda_chain64_vllm_fast(const KdaChain64Args& args, hggcStream_t stream);
// Device launch only, after the host has checked fast-path eligibility.
void launch_kda_chain64_verify(const KdaChain64Args& args, hggcStream_t stream, bool warp);

}  // namespace pla
