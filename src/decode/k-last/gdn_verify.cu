// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "k_last_launch.h"
#include "pla_sdk_builtins.h"
#include <hggc_bf16.h>
#include <hggc_fp16.h>
#include "../../pla_device_helpers.cuh"

namespace pla {
namespace {
using Bf = __ppu_bfloat16;

constexpr int kSteps = 4;
constexpr int kWarpSize = 32;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * kWarpSize;
constexpr int kDim = 128;
constexpr int kLanes = 8;
constexpr int kRows = kWarpSize / kLanes;
constexpr int kParts = kDim / (kLanes * 4);
static_assert(kDim % (kRows * kWarps) == 0);

__device__ __forceinline__ float4 read4(const void* src, int64_t offset) {
    const auto* p = static_cast<const Bf*>(src) + offset;
    return make_float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    // Match the accumulator order of the general chain kernel.
    float acc = 0.f;
    acc += a.x * b.x;
    acc += a.y * b.y;
    acc += a.z * b.z;
    acc += a.w * b.w;
    return acc;
}

__device__ __forceinline__ float4 mul(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ float4 update(float4 h, float4 k, float s) {
    return make_float4(h.x + k.x * s, h.y + k.y * s, h.z + k.z * s, h.w + k.w * s);
}

// One warp per request checks replay-time metadata before any state is read
// or written. Live slots are read-only and may be shared. Active checkpoints
// need a unique writer, including when a graph changes its slot mapping.
__device__ __forceinline__ void check_request(const GdnVerifyArgs& x, int seq, int lane) {
    const int begin = x.offsets[seq], end = x.offsets[seq + 1];
    if ((seq == 0 && begin != 0) || begin < 0 || end < begin || end > x.tokens || end - begin > kSteps) {
        __trap();
        return;
    }
    if (begin == end || x.slots[seq] < 0) return;
    const int sid = x.scratch[seq];
    if (x.slots[seq] >= x.state_slots || sid >= x.cache_slots) {
        __trap();
        return;
    }
    if (sid < 0) return;
    for (int prev = lane; prev < seq; prev += kWarpSize) {
        if (x.offsets[prev] != x.offsets[prev + 1] && x.slots[prev] >= 0 && x.scratch[prev] == sid)
            __trap();
    }
}

// Dedicated warps validate the replay metadata independently of Q/K normalization.
// The verification kernel runs after this entire grid on the same stream.
__global__ void prepare(GdnVerifyArgs x) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = blockIdx.x * kWarps + threadIdx.x / kWarpSize;
    if (warp < x.batch) {
        check_request(x, warp, lane);
        return;
    }

    // One warp per Q/K row, then one lane per (token, value head) gate.
    const int row = warp - x.batch;
    if (row >= x.tokens * x.heads) {
        const int idx = (row - x.tokens * x.heads) * kWarpSize + lane;
        if (idx >= x.tokens * x.value_heads) return;
        const int token = idx / x.value_heads;
        const int hv = idx % x.value_heads;
        float a = float(static_cast<const Bf*>(x.a)[int64_t(token) * x.a_stride + hv]);
        float b = float(static_cast<const Bf*>(x.b)[int64_t(token) * x.b_stride + hv]);
        float bias = float(static_cast<const Bf*>(x.bias)[hv]);
        float decay = compute_bg(a, bias, x.a_log[hv], x.softplus_beta, x.threshold);
        auto* gates = reinterpret_cast<float2*>(x.workspace + x.tokens * x.heads * (2 * kDim));
        gates[idx] = make_float2(decay, __ppu_sgmdf(b));
        return;
    }
    const int token = row / x.heads;
    const int head = row % x.heads;
    const int col = head * kDim + 4 * lane;
    float4 q = read4(x.q, int64_t(token) * x.q_stride + col);
    float4 k = read4(x.k, int64_t(token) * x.k_stride + col);
    float qq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    float kk = k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
#pragma unroll
    for (int i = 16; i > 0; i /= 2) {
        qq += __shfl_down_sync(0xffffffff, qq, i);
        kk += __shfl_down_sync(0xffffffff, kk, i);
    }
    qq = rsqrtf(__shfl_sync(0xffffffff, qq, 0) + 1e-6f) * x.scale;
    kk = rsqrtf(__shfl_sync(0xffffffff, kk, 0) + 1e-6f);
    auto* out = reinterpret_cast<float4*>(x.workspace) + row * (2 * kWarpSize);
    out[lane] = mul(q, qq);
    out[lane + kWarpSize] = mul(k, kk);
}

// The four partials cover keys 32 apart. Fold the 64-key pairs first
// to preserve the reduction tree of a full warp on the same row.
__device__ __forceinline__ float reduce_row(const float (&partial)[kParts]) {
    static_assert(kParts == 4);
    float sum = (partial[0] + partial[2]) + (partial[1] + partial[3]);
#pragma unroll
    for (int j = kLanes / 2; j > 0; j /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, j);
    return sum;
}

template <bool WriteCache>
__device__ __forceinline__ void verify_chain(const GdnVerifyArgs& x, int group, int lane, int tile, int hv,
                                             int begin, int end, int slot, int sid) {
    // Each group of eight lanes owns one value row for all four tokens.
    const int row = tile * kRows + lane / kLanes;
    const int col = lane % kLanes;
    const int offset = (hv * kDim + row) * kDim + 4 * col;
    const float* src = x.state + int64_t(slot) * x.state_stride + offset;
    float4 h[kParts];
#pragma unroll
    for (int p = 0; p < kParts; ++p)
        h[p] = __ldcg(reinterpret_cast<const float4*>(src + p * kLanes * 4));

    // Prefetch V before the dependent updates. A short chain can only
    // prefetch through its own last token, even on graph replay.
    Bf values[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        const int t = min(begin + i, end - 1);
        values[i] = static_cast<const Bf*>(x.v)[int64_t(t) * x.v_stride + hv * kDim + row];
    }

    const auto* gates = reinterpret_cast<const float2*>(x.workspace + x.tokens * x.heads * (2 * kDim));
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        const int t = begin + i;
        if (t >= end) break;
        const auto* qk = reinterpret_cast<const float4*>(x.workspace)
                       + (t * x.heads + hv / group) * (2 * kWarpSize) + col;
        float4 q[kParts], k[kParts];
#pragma unroll
        for (int p = 0; p < kParts; ++p) {
            q[p] = __ldg(qk + p * kLanes);
            k[p] = __ldg(qk + p * kLanes + kWarpSize);
        }
        const float2 gate = __ldg(gates + t * x.value_heads + hv);
        float pred[kParts], result[kParts];
#pragma unroll
        for (int p = 0; p < kParts; ++p) {
            h[p] = mul(h[p], gate.x);
            pred[p] = dot4(h[p], k[p]);
        }
        const float delta = (float(values[i]) - reduce_row(pred)) * gate.y;
#pragma unroll
        for (int p = 0; p < kParts; ++p) {
            h[p] = update(h[p], k[p], delta);
            // Later steps reuse h in registers. Stream each checkpoint
            // through the cache before reducing the output.
            if constexpr (WriteCache) {
                float* dst = x.cache + int64_t(sid) * x.cache_stride
                           + int64_t(i) * x.value_heads * kDim * kDim + offset;
                __stwt(reinterpret_cast<float4*>(dst + p * kLanes * 4), h[p]);
            }
            result[p] = dot4(h[p], q[p]);
        }
        const float y = reduce_row(result);
        if (col == 0)
            static_cast<Bf*>(x.out)[(t * x.value_heads + hv) * kDim + row] = Bf(y);
    }
}

__global__ void verify(GdnVerifyArgs x, int group) {
    const int lane = threadIdx.x % kWarpSize;
    const int tile = blockIdx.x * kWarps + threadIdx.x / kWarpSize;
    const int seq = blockIdx.z;
    const int hv = blockIdx.y;
    const int begin = x.offsets[seq], end = x.offsets[seq + 1];
    if (end == begin) return;
    const int slot = x.slots[seq];
    if (slot < 0) {
        if (lane < kRows) {
            for (int t = begin; t < end; ++t)
                static_cast<Bf*>(x.out)[(t * x.value_heads + hv) * kDim + tile * kRows + lane] = Bf(0.f);
        }
        return;
    }
    const int sid = x.scratch[seq];
    // A missing scratch slot still produces outputs. Decide once for all four steps.
    if (sid >= 0)
        verify_chain<true>(x, group, lane, tile, hv, begin, end, slot, sid);
    else
        verify_chain<false>(x, group, lane, tile, hv, begin, end, slot, sid);
}
} // namespace

hggcError_t launch_gdn_verify(const GdnVerifyArgs& x, hggcStream_t stream) {
    const int group = x.value_heads / x.heads;
    const int gate_warps = (x.tokens * x.value_heads + kWarpSize - 1) / kWarpSize;
    const int prep_warps = x.batch + x.tokens * x.heads + gate_warps;
    prepare<<<(prep_warps + kWarps - 1) / kWarps, kThreads, 0, stream>>>(x);
    const auto status = hggcGetLastError();
    if (status != hggcSuccess) return status;
    const dim3 grid(kDim / (kRows * kWarps), x.value_heads, x.batch);
    verify<<<grid, kThreads, 0, stream>>>(x, group);
    return hggcGetLastError();
}
} // namespace pla
