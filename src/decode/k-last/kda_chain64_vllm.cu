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

/*
 * TC02 KDA rectangular vLLM verify fast path for kda_chain64 (K=64, V=128).
 *
 * Target contract (already checked by the host wrapper before KdaChain64Args):
 *   - linear chains with a 2D per-request slot table (slots[b, t]), no scratch
 *     buffer and no final state write-back (vLLM speculative verify);
 *   - BF16 activations, FP32 state pool, FP32 dt_bias, FP32 A_log;
 *   - lower-bound safe gate and QK L2 norm enabled.
 *
 * Each CTA (512 threads) owns one whole (request b, head h) state tile
 * (BV=128 V rows, KS=4 lanes per V row, 16 state floats per thread) on a
 * (H, B) grid. Q/K normalization, decay and beta are computed once in a
 * parallel prologue into shared memory, while initial state fragments are
 * issued from global memory before the prologue barriers to overlap HBM read
 * latency. Recurrent steps run with zero block barriers and write-through
 * (__stwt) float4 snapshots to avoid L2 write-allocate pollution when most
 * draft snapshots are not read back.
 */

#include "pla_sdk_builtins.h"
#include <hggc_runtime.h>
#include <hggc_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "pla_device_helpers.cuh"
#include "k_last_launch.h"

namespace pla {
namespace k_last {

template <int TMAX>
__global__ void __launch_bounds__(512)
kda_chain64_vllm_kernel(const KdaChain64Args p) {
    constexpr int BV = 128, NT = 512;
    constexpr int K = 64, V = 128;
    constexpr int KS = NT / BV;       // lanes cooperating on one V row (4)
    constexpr int W = K / KS;         // state floats per thread (16)
    constexpr int WF = W / 4;         // float4 vectors per thread (4)
    static_assert(K % KS == 0 && (K / KS) % 4 == 0, "state fragment must tile float4");

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= p.batch) return;

    const int tokens = p.tokens;
    const int slots_w = p.columns;
    const int64_t bos_raw = p.cu ? int64_t(p.cu[b]) : int64_t(b) * p.steps;
    const int64_t end_raw = p.cu ? int64_t(p.cu[b + 1]) : bos_raw + p.steps;
    const int64_t bos = min(max(bos_raw, int64_t(0)), int64_t(tokens));
    const int64_t cap = min(int64_t(TMAX), min(int64_t(slots_w), int64_t(tokens) - bos));
    const int seqlen = int(max(int64_t(0),
        min(min(end_raw - bos_raw, int64_t(p.steps)), cap)));

    __shared__ __align__(16) float sm_q[TMAX][K];
    __shared__ __align__(16) float sm_k[TMAX][K];
    __shared__ __align__(16) float sm_eg[TMAX][K];
    __shared__ float sm_beta[TMAX];
    __shared__ float sm_wsum[16][2][2];

    const int lane_in_row = tid % KS;
    const int row_in_cta = tid / KS;
    const int v_idx = row_in_cta;
    auto* op = static_cast<__ppu_bfloat16*>(p.out) + bos * (int64_t(p.heads) * V) + int64_t(h) * V + v_idx;

    const int accepted = p.accepted ? p.accepted[b] : 1;
    const int resume_raw = accepted > 0 ? accepted - 1 : 0;
    const int resume = min(max(resume_raw, 0), slots_w - 1);
    const int64_t init_slot = int64_t(p.slots[int64_t(b) * p.slot_pitch + resume]);

    if (init_slot <= 0 || init_slot >= p.state_slots) {
        if (lane_in_row == 0) {
            for (int t = 0; t < seqlen; ++t) op[int64_t(t) * p.heads * V] = __ppu_bfloat16(0.f);
        }
        return;
    }

    float s_reg[W];
    auto* state = static_cast<float*>(p.state);
    {
        const float* src = state + init_slot * p.state_pitch + (int64_t(h) * V + v_idx) * K;
        #pragma unroll
        for (int u = 0; u < WF; ++u) {
            const int koff = (u * KS + lane_in_row) * 4;
            const float4 val = *reinterpret_cast<const float4*>(src + koff);
            s_reg[u * 4] = val.x; s_reg[u * 4 + 1] = val.y;
            s_reg[u * 4 + 2] = val.z; s_reg[u * 4 + 3] = val.w;
        }
    }

    const auto* qp = static_cast<const __ppu_bfloat16*>(p.q);
    const auto* kp = static_cast<const __ppu_bfloat16*>(p.k);
    const auto* gp = static_cast<const __ppu_bfloat16*>(p.gate);
    const auto* bp = static_cast<const __ppu_bfloat16*>(p.beta);
    const float* dt_bias = static_cast<const float*>(p.dt);
    const float alpha = p.a_log[h];
    const float gate_param = p.gate_parameter;
    const float threshold = p.threshold;

    const int p_grp = tid >> 6;
    const int p_k = tid & 63;
    const float bias_v = dt_bias[h * K + p_k];

    #pragma unroll
    for (int t = p_grp; t < TMAX; t += (NT >> 6)) {
        const bool valid = t < seqlen;
        const int64_t tok = min(max(bos + t, 0L), int64_t(tokens) - 1);
        const float qv = valid ? float(qp[tok * p.qs + h * K + p_k]) : 0.f;
        const float kv = valid ? float(kp[tok * p.ks + h * K + p_k]) : 0.f;
        const float gv = valid ? float(gp[tok * p.gs + h * K + p_k]) : 0.f;
        sm_eg[t][p_k] = valid ? compute_bg<true>(gv, bias_v, alpha, gate_param, threshold) : 1.f;
        sm_q[t][p_k] = qv;
        sm_k[t][p_k] = kv;
        float q2 = qv * qv, k2 = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_down_sync(0xffffffff, q2, off);
            k2 += __shfl_down_sync(0xffffffff, k2, off);
        }
        if ((p_k & 31) == 0) {
            const int wi = (tid & 63) >> 5;
            sm_wsum[t][wi][0] = q2;
            sm_wsum[t][wi][1] = k2;
        }
    }
    if (tid < TMAX) {
        const int t = tid;
        const bool valid = t < seqlen;
        const float bv = valid ? float(bp[min(bos + t, int64_t(tokens) - 1) * p.bs + h]) : 0.f;
        sm_beta[t] = 1.f / (1.f + __expf(-bv));
    }
    __syncthreads();
    #pragma unroll
    for (int t = p_grp; t < TMAX; t += (NT >> 6)) {
        const float qv = sm_q[t][p_k];
        const float kv = sm_k[t][p_k];
        const float iq = rsqrtf(sm_wsum[t][0][0] + sm_wsum[t][1][0] + 1.e-6f) * p.scale;
        const float ik = rsqrtf(sm_wsum[t][0][1] + sm_wsum[t][1][1] + 1.e-6f);
        sm_q[t][p_k] = qv * iq;
        sm_k[t][p_k] = kv * ik;
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if (t >= seqlen) break;
        float delta = 0.f;
        #pragma unroll
        for (int u = 0; u < WF; ++u) {
            const int koff = (u * KS + lane_in_row) * 4;
            const float4 eg4 = *reinterpret_cast<const float4*>(&sm_eg[t][koff]);
            const float4 k4 = *reinterpret_cast<const float4*>(&sm_k[t][koff]);
            float s0 = s_reg[u * 4] * eg4.x; s_reg[u * 4] = s0; delta += s0 * k4.x;
            float s1 = s_reg[u * 4 + 1] * eg4.y; s_reg[u * 4 + 1] = s1; delta += s1 * k4.y;
            float s2 = s_reg[u * 4 + 2] * eg4.z; s_reg[u * 4 + 2] = s2; delta += s2 * k4.z;
            float s3 = s_reg[u * 4 + 3] * eg4.w; s_reg[u * 4 + 3] = s3; delta += s3 * k4.w;
        }
        #pragma unroll
        for (int off = KS / 2; off > 0; off >>= 1)
            delta += __shfl_xor_sync(0xffffffff, delta, off);

        const float vv = (float(static_cast<const __ppu_bfloat16*>(p.v)[(bos + t) * p.vs + int64_t(h) * V + v_idx]) - delta) * sm_beta[t];
        float outv = 0.f;
        #pragma unroll
        for (int u = 0; u < WF; ++u) {
            const int koff = (u * KS + lane_in_row) * 4;
            const float4 k4 = *reinterpret_cast<const float4*>(&sm_k[t][koff]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sm_q[t][koff]);
            float s0 = s_reg[u * 4] + vv * k4.x; s_reg[u * 4] = s0; outv += s0 * q4.x;
            float s1 = s_reg[u * 4 + 1] + vv * k4.y; s_reg[u * 4 + 1] = s1; outv += s1 * q4.y;
            float s2 = s_reg[u * 4 + 2] + vv * k4.z; s_reg[u * 4 + 2] = s2; outv += s2 * q4.z;
            float s3 = s_reg[u * 4 + 3] + vv * k4.w; s_reg[u * 4 + 3] = s3; outv += s3 * q4.w;
        }
        #pragma unroll
        for (int off = KS / 2; off > 0; off >>= 1)
            outv += __shfl_xor_sync(0xffffffff, outv, off);

        if (lane_in_row == 0) {
            op[int64_t(t) * p.heads * V] = __ppu_bfloat16(outv);
        }

        const int dst_slot = p.slots[int64_t(b) * p.slot_pitch + t];
        if (dst_slot > 0 && dst_slot < p.state_slots) {
            float* dst = state + int64_t(dst_slot) * p.state_pitch + (int64_t(h) * V + v_idx) * K;
            #pragma unroll
            for (int u = 0; u < WF; ++u) {
                const int koff = (u * KS + lane_in_row) * 4;
                const float4 val = make_float4(s_reg[u * 4], s_reg[u * 4 + 1], s_reg[u * 4 + 2], s_reg[u * 4 + 3]);
#ifdef __HGGC_ARCH__
                __stwt(reinterpret_cast<uint4*>(dst + koff), *reinterpret_cast<const uint4*>(&val));
#else
                *(float4*)(dst + koff) = val;
#endif
            }
        }
    }
}

}  // namespace k_last

bool launch_kda_chain64_vllm_fast(const KdaChain64Args& args, hggcStream_t stream) {
    const char* impl = std::getenv("PLA_KDA_CHAIN64_VLLM_IMPL");
    if (impl && (!std::strcmp(impl, "0") || !std::strcmp(impl, "chain64") ||
                 !std::strcmp(impl, "ref"))) {
        return false;
    }
    if (args.sglang || args.update || args.cache || args.scratch || args.slot_pitch <= 0) {
        return false;
    }
    if (!args.bounded || !args.normalize || !args.fp32_dt || args.fp16 || args.bf16_state) {
        return false;
    }
    if (!args.cu || args.batch <= 0 || args.batch > 32767 || args.heads <= 0 || args.heads > 65535 ||
        args.steps <= 0 || args.steps > 16 || args.columns < args.steps) {
        return false;
    }
    if (!args.q || !args.k || !args.v || !args.gate || !args.beta || !args.dt || !args.a_log ||
        !args.state || !args.out || !args.slots) {
        return false;
    }
    if (reinterpret_cast<uintptr_t>(args.state) % 16 != 0 || (args.state_pitch % 4) != 0) {
        return false;
    }

    const dim3 grid(args.heads, args.batch);
    if (args.steps <= 4) {
        k_last::kda_chain64_vllm_kernel<4><<<grid, 512, 0, stream>>>(args);
    } else if (args.steps <= 8) {
        k_last::kda_chain64_vllm_kernel<8><<<grid, 512, 0, stream>>>(args);
    } else {
        k_last::kda_chain64_vllm_kernel<16><<<grid, 512, 0, stream>>>(args);
    }
    return true;
}

}  // namespace pla
