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

#include "kda_verify_64.h"

#include <hggc_bf16.h>
#include <hggc_fp16.h>

#include "../../pla_device_helpers.cuh"

namespace pla::k_last {
namespace {

constexpr int K = 64;
constexpr int V = 128;
constexpr int Warps = 4;
constexpr int Tile = 32;

__device__ __forceinline__ int64_t read_index(IndexView64 view, int64_t i) {
    return view.wide ? static_cast<const int64_t*>(view.data)[i]
                     : static_cast<const int32_t*>(view.data)[i];
}

template <int Width>
__device__ __forceinline__ float reduce_sum(float x) {
    #pragma unroll
    for (int d = Width / 2; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ __forceinline__ float dot4(float4 x, float4 y) {
    return x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
}

// The eight-lane layout pairs columns 32 apart, preserving the first
// addition of the 16-lane XOR reduction without a cross-lane shuffle.
template <int Parts>
__device__ __forceinline__ float dot(const float4 (&x)[Parts], const float4 (&y)[Parts]) {
    if constexpr (Parts == 2)
        return reduce_sum<8>(dot4(x[0], y[0]) + dot4(x[1], y[1]));
    else
        return reduce_sum<16>(dot4(x[0], y[0]));
}

template <int Parts>
struct StepInputs {
    float4 key[Parts], query[Parts], decay[Parts];
};

template <int Parts>
__device__ __forceinline__ StepInputs<Parts> load_step(
    const float* k, const float* q, const float* decay, int col) {
    StepInputs<Parts> inputs;
    #pragma unroll
    for (int j = 0; j < Parts; ++j) {
        const int c = col + j * (K / Parts);
        inputs.key[j] = *reinterpret_cast<const float4*>(k + c);
        inputs.query[j] = *reinterpret_cast<const float4*>(q + c);
        inputs.decay[j] = *reinterpret_cast<const float4*>(decay + c);
    }
    return inputs;
}

// One CTA keeps a disjoint tile of V rows in registers for the entire chain.
template <typename T, bool BoundedVerify4 = false>
__global__ void verify64(Verify64Args a) {
    constexpr int Parts = BoundedVerify4 ? 2 : 1;
    constexpr int Lanes = K / (4 * Parts);
    constexpr int RowStride = Warps * 32 / Lanes;
    constexpr int Rows = Tile / RowStride;
    constexpr int ColStride = K / Parts;
    static_assert(Rows * RowStride == Tile && Tile == 32, "Each warp prepares and writes one 32-value tile");
    const int request = BoundedVerify4 ? blockIdx.z : blockIdx.x;
    const int head = blockIdx.y;
    const int base = (BoundedVerify4 ? blockIdx.x : blockIdx.z) * Tile;
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int row = tid / Lanes, col = (tid % Lanes) * 4;
    const int64_t begin = read_index(a.offsets, request);
    const int64_t end = read_index(a.offsets, request + 1);
    if (begin < 0 || end <= begin || end > a.tokens) return;

    const int64_t table = request * a.index_row;
    const int64_t accepted = a.accepted.data ? read_index(a.accepted, request) : 1;
    const int64_t first = accepted > 0 ? accepted - 1 : 0;
    const bool per_step = BoundedVerify4 || a.columns > 0;
    const bool valid = !per_step || (first < a.columns && end - begin <= a.columns);
    const int64_t slot = valid ? read_index(a.indices, table + first) : -1;
    T* out = static_cast<T*>(a.out) + head * V + base;
    const int minimum = a.is_sglang ? 0 : 1;
    // Check every active destination before the first state write. Replay can
    // change the table. Nonpositive vLLM destinations skip individual writes.
    bool invalid = slot < minimum || slot >= a.slots;
    int64_t targets[Warps];
    if constexpr (BoundedVerify4) {
        #pragma unroll
        for (int step = 0; step < Warps; ++step) {
            targets[step] = step < end - begin ? read_index(a.indices, table + step) : -1;
            invalid |= targets[step] >= a.slots;
        }
    } else if (per_step && valid) {
        // Each warp checks the full chain, including later four-token tiles.
        bool bad_target = false;
        for (int64_t step = lane; step < end - begin; step += 32)
            bad_target |= read_index(a.indices, table + step) >= a.slots;
        invalid |= __any_sync(0xffffffff, bad_target);
    }
    if (invalid) {
        if (tid < Tile)
            for (int64_t t = begin; t < end; ++t) out[t * a.out_row + tid] = T(0.f);
        return;
    }

    float* tile = a.state + ((head * V + base + row) * K + col);
    float4 state[Rows][Parts];
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        #pragma unroll
        for (int j = 0; j < Parts; ++j) {
            const auto* src = reinterpret_cast<const float4*>(
                tile + slot * a.state_slot + i * RowStride * K + j * ColStride);
            state[i][j] = BoundedVerify4 ? __ldcg(src) : *src;
        }
    }

    __shared__ __align__(16) float q[Warps][K], k[Warps][K], decay[Warps][K];
    __shared__ float value[Warps][Tile], results[Warps][Tile], beta[Warps];
    __shared__ int64_t dst[Warps];
    for (int64_t start = begin; start < end; start += Warps) {
        // Each warp prepares an independent token before the recurrence.
        const int64_t t = start + warp;
        if (t < end) {
            // Issue V and beta before reducing Q and K.
            float input_v, input_beta;
            if constexpr (BoundedVerify4) {
                input_v = float(static_cast<const T*>(a.v)[t * a.v_row + head * V + base + lane]);
                input_beta = float(static_cast<const T*>(a.beta)[t * a.beta_row + head]);
            }
            float qv[2], kv[2];
            const float log_a = a.a_log[head];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = lane + 32 * j;
                const int d = head * K + c;
                qv[j] = float(static_cast<const T*>(a.q)[t * a.q_row + d]);
                kv[j] = float(static_cast<const T*>(a.k)[t * a.k_row + d]);
                const float g = float(static_cast<const T*>(a.g)[t * a.g_row + d]);
                decay[warp][c] = (BoundedVerify4 || a.lower_bound < 0.f)
                    ? compute_bg<true>(g, a.bias[d], log_a, a.lower_bound, 20.f)
                    : __expf(-__expf(log_a) * ((g + a.bias[d]) > 20.f
                        ? g + a.bias[d] : log1pf(__expf(g + a.bias[d]))));
            }
            const float qs = 0.125f * rsqrtf(reduce_sum<32>(qv[0] * qv[0] + qv[1] * qv[1]) + 1.e-6f);
            const float ks = rsqrtf(reduce_sum<32>(kv[0] * kv[0] + kv[1] * kv[1]) + 1.e-6f);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                q[warp][lane + 32 * j] = qv[j] * qs;
                k[warp][lane + 32 * j] = kv[j] * ks;
            }
            if constexpr (BoundedVerify4) {
                value[warp][lane] = input_v;
                if (lane == 0) beta[warp] = __ppu_sgmdf(input_beta);
            } else {
                value[warp][lane] = float(static_cast<const T*>(a.v)[t * a.v_row + head * V + base + lane]);
                if (lane == 0) {
                    const float b = float(static_cast<const T*>(a.beta)[t * a.beta_row + head]);
                    beta[warp] = __ppu_sgmdf(b);
                    dst[warp] = per_step ? read_index(a.indices, table + (t - begin))
                                         : (t + 1 == end ? slot : -1);
                }
            }
        }
        __syncthreads();

        StepInputs<Parts> prefetched;
        if constexpr (BoundedVerify4)
            prefetched = load_step<Parts>(k[0], q[0], decay[0], col);
        #pragma unroll
        for (int step = 0; step < Warps; ++step) {
            if (start + step >= end) break;
            StepInputs<Parts> inputs;
            if constexpr (BoundedVerify4) {
                // Fetch the next token before starting the current row reductions.
                // Only active warps initialized their portion of shared memory.
                inputs = prefetched;
                if (step + 1 < Warps && start + step + 1 < end) {
                    const int next = step + 1;
                    prefetched = load_step<Parts>(k[next], q[next], decay[next], col);
                }
            } else {
                inputs = load_step<Parts>(k[step], q[step], decay[step], col);
            }
            float values[Rows], step_beta;
            if constexpr (BoundedVerify4) {
                #pragma unroll
                for (int i = 0; i < Rows; ++i) values[i] = value[step][row + i * RowStride];
                step_beta = beta[step];
            }
            const int64_t target = BoundedVerify4 ? targets[step] : dst[step];
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                const int v = row + i * RowStride;
                float4 s[Parts];
                #pragma unroll
                for (int j = 0; j < Parts; ++j) {
                    s[j] = state[i][j];
                    s[j].x *= inputs.decay[j].x;
                    s[j].y *= inputs.decay[j].y;
                    s[j].z *= inputs.decay[j].z;
                    s[j].w *= inputs.decay[j].w;
                }
                const float val = BoundedVerify4 ? values[i] : value[step][v];
                const float b = BoundedVerify4 ? step_beta : beta[step];
                const float e = (val - dot(s, inputs.key)) * b;
                #pragma unroll
                for (int j = 0; j < Parts; ++j) {
                    s[j].x += e * inputs.key[j].x;
                    s[j].y += e * inputs.key[j].y;
                    s[j].z += e * inputs.key[j].z;
                    s[j].w += e * inputs.key[j].w;
                    state[i][j] = s[j];
                    if (target >= minimum && target < a.slots)
                        __stcg(reinterpret_cast<float4*>(
                            tile + target * a.state_slot + i * RowStride * K + j * ColStride), s[j]);
                }
                const float y = dot(s, inputs.query);
                if (col == 0) results[step][v] = y;
            }
        }
        // Regroup row results into a contiguous store per token.
        __syncthreads();
        if (t < end) out[t * a.out_row + lane] = T(results[warp][lane]);
        // A four-column table fits in one iteration, including partial requests.
        if constexpr (BoundedVerify4) break;
        if (start + Warps < end) __syncthreads();
    }
}

}  // namespace

void launch_verify64(const Verify64Args& a, int requests, bool bf16, hggcStream_t stream) {
    // For full-head Kimi K3.2 verification, schedule consecutive CTAs on
    // adjacent rows of the same state page instead of unrelated request slots.
    if (bf16 && a.heads == 64 && a.columns == Warps && requests <= 65535 && a.lower_bound < 0.f) {
        const dim3 grid(V / Tile, a.heads, requests);
        verify64<__ppu_bfloat16, true><<<grid, Warps * 32, 0, stream>>>(a);
        return;
    }
    const dim3 grid(requests, a.heads, V / Tile);
    if (bf16)
        verify64<__ppu_bfloat16><<<grid, Warps * 32, 0, stream>>>(a);
    else
        verify64<__half><<<grid, Warps * 32, 0, stream>>>(a);
}

}  // namespace pla::k_last
