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
 * TC02 KDA linear verify (K=64, V=128). A 512-thread CTA owns one
 * (sequence, head) tile. Both schedules keep 16 FP32 state values per
 * thread and use write-through snapshots. vLLM preserves the four-lane
 * reductions and exchanges fragments for coalesced writes. SGLang has
 * independent snapshots and shares Q/K/decay across two rows per group.
 *
 * vLLM reads and writes a 2D table of state slots (zero is padding).
 * SGLang reads one committed slot and writes only the separate scratch
 * buffer (zero is valid for both indices). Both use a bounded gate,
 * normalized Q/K, BF16 activations and FP32 state and gate weights.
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

__device__ __forceinline__ void store_snapshot(float* dst, float4 val) {
#ifdef __HGGC_ARCH__
    __stwt(reinterpret_cast<uint4*>(dst),
           make_uint4(__float_as_uint(val.x), __float_as_uint(val.y),
                      __float_as_uint(val.z), __float_as_uint(val.w)));
#else
    *reinterpret_cast<float4*>(dst) = val;
#endif
}

// Involutive transpose of two neighboring four-lane groups. Exchange
// A's high fragment with B's low one, between lanes 0/4, 1/5, 2/6, 3/7.
// This maps two logical rows to two contiguous 128-byte transactions
// and back, preserving the order of all FP32 operations in the recurrence.
__device__ __forceinline__ void exchange_pair(float (&x)[8]) {
    const bool odd = (threadIdx.x & 4) != 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = x[i], hi = x[i + 4];
        const float swap = __shfl_xor_sync(0xffffffff, odd ? lo : hi, 4);
        x[i] = odd ? swap : lo;
        x[i + 4] = odd ? hi : swap;
    }
}

__device__ __forceinline__ void store_pair(float* pair, const float (&s)[16], int tid) {
    #pragma unroll
    for (int u = 0; u < 16; u += 8) {
        float frag[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) frag[i] = s[u + i];
        exchange_pair(frag);
        const int col = u * 4 + (tid & 7) * 4;
        store_snapshot(pair + col, make_float4(frag[0], frag[1], frag[2], frag[3]));
        store_snapshot(pair + 64 + col, make_float4(frag[4], frag[5], frag[6], frag[7]));
    }
}

template <int TMAX, bool Warp, bool Scratch>
__global__ void __launch_bounds__(512)
kda_chain64_vllm_kernel(const KdaChain64Args p) {
    constexpr int BV = 128, NT = 512;
    constexpr int K = 64, V = 128;
    constexpr bool Exchange = Warp && !Scratch;
    static_assert(!Scratch || Warp, "scratch requires the warp prologue");
    constexpr int Rows = Scratch ? 2 : 1;
    constexpr int KS = NT * Rows / BV;
    constexpr int W = K / KS;         // state floats per row per lane
    constexpr int WF = W / 4;         // float4 vectors per row per lane
    static_assert(TMAX <= NT / 32, "warp prologue needs one warp per step");
    static_assert(K % KS == 0 && (K / KS) % 4 == 0, "state fragment must tile float4");

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= p.batch) return;

    const int64_t bos = p.cu ? p.cu[b] : int64_t(b) * p.steps;
    const int64_t end = p.cu ? p.cu[b + 1] : bos + p.steps;
    const int tokens = p.tokens;
    if (bos < 0 || end < bos || end > tokens || end - bos > p.steps) {
        __trap();
        return;
    }
    if (end == bos) return;
    const int seqlen = int(end - bos);

    __shared__ __align__(16) float sm_q[TMAX][K];
    __shared__ __align__(16) float sm_k[TMAX][K];
    __shared__ __align__(16) float sm_eg[TMAX][K];
    __shared__ float sm_beta[TMAX];
    __shared__ float sm_wsum[16][2][2];

    const int lane_in_row = tid % KS;
    const int first_row = tid / KS;
    auto* op = static_cast<__ppu_bfloat16*>(p.out) + bos * (int64_t(p.heads) * V) + int64_t(h) * V;

    const auto* slots = p.slots + (Scratch ? b : int64_t(b) * p.slot_pitch);
    const int accepted = !Scratch && p.accepted ? p.accepted[b] : 1;
    const int resume = accepted > 0 ? accepted - 1 : 0;
    if (resume >= p.columns) { __trap(); return; }
    const int init_slot = slots[resume];

    if (init_slot < (Scratch ? 0 : 1)) {
        if (tid < V) {
            for (int t = 0; t < seqlen; ++t) op[int64_t(t) * p.heads * V + tid] = __ppu_bfloat16(0.f);
        }
        return;
    }

    const int scratch = Scratch ? p.scratch[b] : -1;
    if (init_slot >= p.state_slots || scratch >= p.cache_slots) { __trap(); return; }

    float reg[Rows][W];
    auto* state = static_cast<float*>(p.state);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int v_idx = first_row + r * (V / Rows);
        auto& s_reg = reg[r];
        if constexpr (Exchange && TMAX > 4) {
            const float* pair = state + init_slot * p.state_pitch + (int64_t(h) * V + (v_idx & ~1)) * K;
            #pragma unroll
            for (int u = 0; u < 16; u += 8) {
                const int col = u * 4 + (tid & 7) * 4;
                const float4 av = *reinterpret_cast<const float4*>(pair + col);
                const float4 bv = *reinterpret_cast<const float4*>(pair + K + col);
                float frag[8] = {av.x, av.y, av.z, av.w, bv.x, bv.y, bv.z, bv.w};
                exchange_pair(frag);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_reg[u + i] = frag[i];
            }
            continue;
        }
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

    __shared__ float sm_v[TMAX][V];
    __shared__ int sm_slot[TMAX];
    if constexpr (Warp) {
        const auto* vp = static_cast<const __ppu_bfloat16*>(p.v);

        // Each warp normalizes one step. Pair columns j and j+16 so the
        // reduction tree matches the two-warp prologue, including the last
        // cross-half add. Only published, normalized fragments reach SMEM.
        const int t = tid >> 5;
        if (t < seqlen) {
            const int j = (tid & 15) + ((tid & 16) << 1);
            const int64_t tok = bos + t;
            const int col = h * K + j;
            const float q0 = float(qp[tok * p.qs + col]);
            const float q1 = float(qp[tok * p.qs + col + 16]);
            const float k0 = float(kp[tok * p.ks + col]);
            const float k1 = float(kp[tok * p.ks + col + 16]);
            const float g0 = float(gp[tok * p.gs + col]);
            const float g1 = float(gp[tok * p.gs + col + 16]);
            // Group the four V reads with Q/K/gate for the same token.
            float vfrag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                vfrag[i] = float(vp[tok * p.vs + h * V + (tid & 31) + i * 32]);
            const float beta = float(bp[tok * p.bs + h]);
            const int slot = Scratch ? 0 : slots[t];
            float qq = q0 * q0 + q1 * q1;
            float kk = k0 * k0 + k1 * k1;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                qq += __shfl_xor_sync(0xffffffff, qq, off);
                kk += __shfl_xor_sync(0xffffffff, kk, off);
            }
            qq += __shfl_xor_sync(0xffffffff, qq, 16);
            kk += __shfl_xor_sync(0xffffffff, kk, 16);
            const float iq = rsqrtf(qq + 1.e-6f) * p.scale;
            const float ik = rsqrtf(kk + 1.e-6f);
            sm_q[t][j] = q0 * iq;
            sm_q[t][j + 16] = q1 * iq;
            sm_k[t][j] = k0 * ik;
            sm_k[t][j + 16] = k1 * ik;
            sm_eg[t][j] = compute_bg<true>(g0, dt_bias[col], alpha, gate_param, threshold);
            sm_eg[t][j + 16] = compute_bg<true>(g1, dt_bias[col + 16], alpha, gate_param, threshold);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                sm_v[t][(tid & 31) + i * 32] = vfrag[i];
            if ((tid & 31) == 0) {
                sm_beta[t] = 1.f / (1.f + __expf(-beta));
                if (!Scratch) sm_slot[t] = slot;
            }
        }
    } else {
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
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if (t >= seqlen) break;
        float* snapshot = nullptr;
        if constexpr (Scratch) {
            if (scratch >= 0)
                snapshot = static_cast<float*>(p.cache) + scratch * p.cache_pitch + t * p.step_pitch;
        } else {
            const int slot = Warp ? sm_slot[t] : slots[t];
            if (slot >= p.state_slots) { __trap(); return; }
            if (slot > 0) snapshot = state + slot * p.state_pitch;
        }

        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int v_idx = first_row + r * (V / Rows);
            auto& s_reg = reg[r];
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

            const float v = Warp ? sm_v[t][v_idx] :
                float(static_cast<const __ppu_bfloat16*>(p.v)[(bos + t) * p.vs + int64_t(h) * V + v_idx]);
            const float vv = (v - delta) * sm_beta[t];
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
                op[int64_t(t) * p.heads * V + v_idx] = __ppu_bfloat16(outv);
            }

            if (snapshot) {
                if constexpr (Exchange) {
                    store_pair(snapshot + (int64_t(h) * V + (v_idx & ~1)) * K, s_reg, tid);
                } else {
                    float* dst = snapshot + (int64_t(h) * V + v_idx) * K;
                    #pragma unroll
                    for (int u = 0; u < WF; ++u) {
                        const int koff = (u * KS + lane_in_row) * 4;
                        const float* frag = s_reg + u * 4;
                        store_snapshot(dst + koff, make_float4(frag[0], frag[1], frag[2], frag[3]));
                    }
                }
            }
        }
    }
}

template <bool Warp, bool Scratch>
void launch_verify(const KdaChain64Args& args, hggcStream_t stream) {
    const dim3 grid(args.heads, args.batch);
    if (args.steps <= 4) {
        kda_chain64_vllm_kernel<4, Warp, Scratch><<<grid, 512, 0, stream>>>(args);
    } else if (args.steps <= 8) {
        kda_chain64_vllm_kernel<8, Warp, Scratch><<<grid, 512, 0, stream>>>(args);
    } else {
        kda_chain64_vllm_kernel<16, Warp, Scratch><<<grid, 512, 0, stream>>>(args);
    }
}

}  // namespace k_last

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

    if (args.sglang)
        k_last::launch_verify<true, true>(args, stream);
    else if (warp)
        k_last::launch_verify<true, false>(args, stream);
    else
        k_last::launch_verify<false, false>(args, stream);
    return true;
}

}  // namespace pla
