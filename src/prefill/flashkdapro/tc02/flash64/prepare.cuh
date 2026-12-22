// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA.

#pragma once

#include "pla_sdk_builtins.h"
#include "prefill/flashkdapro/common/launch_api.h"
#include "prefill/flashkdapro/common/conditioned_api.h"
#include "flashkda_ppu_util.cuh"
#include "traits.cuh"

namespace flashkda::flash64 {
struct PrepareStorage {
    alignas(128) BF16 q[16 * 72], k[16 * 72], g[16 * 72];
    alignas(128) BF16 kd[16 * 72], qd[16 * 72];
    alignas(128) float lower[16 * 20], dt[64], gt[64], beta[32];
    int repair[4];
};

CUTE_DEVICE uint32_t pack_pair(float x, float y) {
    const auto packed = PLA_FLOATS2BF162_RN(x, y);
    return *reinterpret_cast<const uint32_t *>(&packed);
}

// Halfwarps own independent inverse rows. Pivots above the largest live
// row are exact zero updates for finite L; keep only the needed solves.
template <int Threads, int Warp>
CUTE_DEVICE void solve_finite_rows(float (&inverse)[256 / Threads], float const *lower,
                                    int column, int lane) {
    constexpr int Rows = 256 / Threads, Step = Threads / 16;
    CUTE_UNROLL
    for (int pivot = 1 + 2 * Warp + (Rows - 1) * Step; pivot > 0; --pivot) {
        const float factor = lower[pivot * 20 + column];
        CUTE_UNROLL
        for (int r = Rows - 1; r >= 0; --r) {
            if (pivot <= 1 + 2 * Warp + r * Step) {
                const float x = __shfl_sync(0xffffffff, inverse[r], (lane & 16) + pivot);
                inverse[r] = fmaf(-factor, x, inverse[r]);
            }
        }
    }
}


// A CTA owns the live part of one sequence-local tile. Only the CTA owning
// the last partial tile can read a masked row. Extra packed slots are unused.
__global__ __launch_bounds__(128, 4)
void prepare(ConditionedArguments a, Slot* slots, int tiles) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    using namespace cute;
    constexpr int Threads = 128, InputPitch = 72;
    constexpr int Parts = 4, PairLanes = 8, PartRows = 4;
    int const tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int const head = blockIdx.y;
    int local = blockIdx.x;
    int bos = 0, eos = 0;
    for (int seq = 0; seq < a.sequences; ++seq) {
        bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
        eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
        const int chunks = (eos - bos + 15) / 16;
        if (local < chunks) break;
        local -= chunks;
        if (seq == a.sequences - 1) return;
    }
    const int row0 = bos + local * 16;
    const int valid = min(16, eos - row0);
    if (valid <= 0) return;
    Slot& slot = slots[int64_t(head) * tiles + blockIdx.x];
    __shared__ PrepareStorage sm;
    const auto* q = static_cast<const BF16*>(a.q) + int64_t(row0) * a.q_stride + head * 64;
    const auto* k = static_cast<const BF16*>(a.k) + int64_t(row0) * a.k_stride + head * 64;
    const auto* g = static_cast<const BF16*>(a.g) + (int64_t(row0) * a.heads + head) * 64;
    cp_async_tile<16, 64, InputPitch, Threads>(sm.q, q, a.q_stride, valid, tid);
    cp_async_tile<16, 64, InputPitch, Threads>(sm.k, k, a.k_stride, valid, tid);
    cp_async_tile<16, 64, InputPitch, Threads>(sm.g, g, a.heads * 64, valid, tid);
    cp_async_fence_all();
    if (tid < 64) sm.dt[tid] = a.dt_bias[head * 64 + tid];
    if (tid < 16) {
        float const beta = tid < valid ? flashkda::sigmoid_tanh_approx_f32(float(
            static_cast<const BF16*>(a.beta)[int64_t(row0 + tid) * a.beta_stride + head])) : 0.f;
        sm.beta[tid] = beta;
    }
    const float rate = expf(a.a_log[head]), scale = float(a.scale);
    cp_async_wait_all<0>();
    __syncthreads();

    // Eight lanes normalize one row. The gate-independent diagonal uses
    // the rounded normalized operands before applying the prefix factors.
    const int norm_col = (tid % 8) * 8;
    {
        const int row = tid / 8;
        float qv[8], kv[8], qsum = 0.f, ksum = 0.f;
        const uint4 qp = *reinterpret_cast<const uint4 *>(sm.q + row * InputPitch + norm_col);
        const uint4 kp = *reinterpret_cast<const uint4 *>(sm.k + row * InputPitch + norm_col);
        const uint32_t qw[4] = {qp.x, qp.y, qp.z, qp.w};
        const uint32_t kw[4] = {kp.x, kp.y, kp.z, kp.w};
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            const float2 q = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162 *>(qw + j));
            const float2 k = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162 *>(kw + j));
            qv[2 * j] = q.x; qv[2 * j + 1] = q.y;
            kv[2 * j] = k.x; kv[2 * j + 1] = k.y;
            qsum += q.x * q.x; ksum += k.x * k.x;
            qsum += q.y * q.y; ksum += k.y * k.y;
        }
        CUTE_UNROLL
        for (int d = 4; d; d >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, d);
            ksum += __shfl_xor_sync(0xffffffff, ksum, d);
        }
        float const qi = rsqrtf(qsum + 1e-6f), ki = rsqrtf(ksum + 1e-6f);
        uint32_t qn[4], kn[4];
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            qn[j] = pack_pair(qv[2 * j] * qi, qv[2 * j + 1] * qi);
            kn[j] = pack_pair(kv[2 * j] * ki, kv[2 * j + 1] * ki);
        }
        // The raw FP32 recurrence needs the gate-independent diagonal.
        // Reuse normalized BF16 packets while they are still in registers,
        // as the original prepare kernel does, instead of reloading Q/K for
        // a separate full Gram tile whose off-diagonal values are discarded.
        {
            float dot = 0.f;
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                const float2 q = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(qn + j));
                const float2 k = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(kn + j));
                dot += q.x * k.x;
                dot += q.y * k.y;
            }
            CUTE_UNROLL
            for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
            if (norm_col == 0) sm.beta[16 + row] = float(BF16(dot * scale));
        }
        const uint4 normalized_key = make_uint4(kn[0], kn[1], kn[2], kn[3]);
        *reinterpret_cast<uint4 *>(sm.q + row * InputPitch + norm_col) =
            make_uint4(qn[0], qn[1], qn[2], qn[3]);
        *reinterpret_cast<uint4 *>(sm.k + row * InputPitch + norm_col) = normalized_key;
    }
    // Four 8-lane groups in each warp own consecutive quarters of the
    // same 16 columns. Preserve the ordered 8+8 FP32 prefix reduction.
    const int part = lane / PairLanes, col = 2 * (warp * PairLanes + lane % PairLanes);
    const float dt[2] = {sm.dt[col], sm.dt[col + 1]};
    auto read_pair = [](BF16 const *p) {
        const uint32_t bits = *reinterpret_cast<uint32_t const *>(p);
        return PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162 *>(&bits));
    };
    auto write_pair = [](BF16 *p, float x, float y) {
        *reinterpret_cast<uint32_t *>(p) = pack_pair(x, y);
    };

    float activated[2][PartRows], sums[2] = {0.f, 0.f};
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        const int row = part * PartRows + i;
        const float2 value = read_pair(sm.g + row * InputPitch + col);
        const float raw[2] = {value.x, value.y};
        CUTE_UNROLL
        for (int c = 0; c < 2; ++c)
            activated[c][i] = row < valid ? -7.213475204444817f *
                flashkda::sigmoid_tanh_approx_f32(rate * (raw[c] + dt[c])) : 0.f;
    }
    {
        // Form the lower quarter's ordered carry in every lane, then run
        // both quarters through the same instruction sequence. Each upper
        // quarter still adds its four values after the original carry.
        float carry[2] = {0.f, 0.f};
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i)
            CUTE_UNROLL
            for (int c = 0; c < 2; ++c) carry[c] += activated[c][i];
        CUTE_UNROLL
        for (int c = 0; c < 2; ++c) {
            const float preceding = __shfl_sync(0xffffffff, carry[c], (lane & 16) + lane % PairLanes);
            sums[c] = part & 1 ? preceding : 0.f;
        }
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i)
            CUTE_UNROLL
            for (int c = 0; c < 2; ++c) { sums[c] += activated[c][i]; activated[c][i] = sums[c]; }
    }
    float total[2];
    CUTE_UNROLL
    for (int c = 0; c < 2; ++c) {
        constexpr int FirstPart = Parts / 2 - 1;
        const float first = __shfl_sync(0xffffffff, sums[c], lane % PairLanes + FirstPart * PairLanes);
        const float last = __shfl_sync(0xffffffff, sums[c], lane % PairLanes + 32 - PairLanes);
        const float preceding = part >= Parts / 2 ? first : 0.f;
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i) activated[c][i] += preceding;
        total[c] = kda_exp2(first + last);
        if (part == Parts - 1) sm.gt[col + c] = total[c];
    }

    // Every normalized packet is now visible. Each lane consumes exactly
    // the two columns it replaces with KI and KR, without changing owners.
    __syncthreads();
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        const int off = (part * PartRows + i) * InputPitch + col;
        const float2 qv = read_pair(sm.q + off);
        const float2 kv = read_pair(sm.k + off);
        const float dx = kda_exp2(activated[0][i]), dy = kda_exp2(activated[1][i]);
        write_pair(sm.kd + off, kv.x * dx, kv.y * dy);
        write_pair(sm.qd + off, qv.x * dx * scale, qv.y * dy * scale);
        const uint32_t ki = pack_pair(kv.x * __ppu_rcpf(dx), kv.y * __ppu_rcpf(dy));
        const float2 rounded = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&ki));
        *reinterpret_cast<uint32_t*>(sm.q + off) = ki;
        write_pair(sm.k + off, rounded.x * total[0], rounded.y * total[1]);
    }
    __syncthreads();

    // KD @ KI^T provides L and QD @ KI^T provides the causal output
    // projection. The two remaining warps publish the two projection planes.
    bool unsafe = false;
    TiledMma mma;
    auto thr = mma.get_slice(lane);
    if (warp < 2) {
        Tensor ta = padded_tile<16, 64>(warp == 0 ? sm.kd : sm.qd);
        Tensor tb = padded_tile<16, 64>(sm.q);
        Tensor small = padded_tile<16, 16>(sm.g);
        auto acc = thr.make_fragment_C(thr.partition_C(small));
        clear(acc);
        CUTE_UNROLL
        for (int kb = 0; kb < 4; ++kb) {
            auto aa = local_tile(ta, Shape<_16, _16>{}, make_coord(0, kb));
            auto bb = local_tile(tb, Shape<_16, _16>{}, make_coord(0, kb));
            auto ra = thr.partition_fragment_A(aa);
            auto rb = thr.partition_fragment_B(bb);
            copy(AutoVectorizingCopy{}, thr.partition_A(aa), ra);
            copy(AutoVectorizingCopy{}, thr.partition_B(bb), rb);
            cute::gemm(thr, ra, rb, acc);
        }

        CUTE_UNROLL
        for (int j = 0; j < decltype(size(acc))::value; ++j) {
            const FragCoord c = frag_coord_mn(lane, j);
            if (warp == 0) {
                const float x = c.m <= c.n ? 0.f : float(half_t(float(half_t(acc(j))) * sm.beta[c.m]));
                sm.lower[c.m * 20 + c.n] = x;
                unsafe |= !isfinite(x) || (c.m == c.n + 1 && fabsf(acc(j)) >= .875f);
            } else {
                const BF16 value = c.m < c.n ? BF16(0.f) : BF16(c.m == c.n ? sm.beta[16 + c.m] : acc(j));
                sm.g[c.m * 24 + c.n] = value;
                unsafe |= !isfinite(float(value));
            }
        }
    } else {
        const int writer = tid - 64;
        slot.gt[writer] = sm.gt[writer];
        CUTE_UNROLL
        for (int base = 0; base < 128; base += 64) {
            const int vec = writer + base, src = (vec / 8) * InputPitch + (vec % 8) * 8;
            reinterpret_cast<uint4*>(slot.kd)[vec] = *reinterpret_cast<const uint4*>(sm.kd + src);
            reinterpret_cast<uint4*>(slot.qd)[vec] = *reinterpret_cast<const uint4*>(sm.qd + src);
        }
    }
    __syncthreads();

    // Each half warp solves two rows of the unit lower triangular system.
    // Risky tiles are recomputed from the untouched input by the scan.
    const int column = tid % 16;
    float inv[2] = {float(tid / 16 == column), float(tid / 16 + 8 == column)};
    if (warp == 0) solve_finite_rows<Threads, 0>(inv, sm.lower, column, lane);
    else if (warp == 1) solve_finite_rows<Threads, 1>(inv, sm.lower, column, lane);
    else if (warp == 2) solve_finite_rows<Threads, 2>(inv, sm.lower, column, lane);
    else solve_finite_rows<Threads, 3>(inv, sm.lower, column, lane);
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r) {
        sm.q[column * 24 + tid / 16 + 8 * r] = BF16(inv[r]);
        unsafe |= !isfinite(inv[r]);
    }
    __syncthreads();

    // With B = diag(beta) and L the unit lower triangle, fold the solve into
    // B L^-T KR and MQK L^-1 B once per tile. All value slices can then use
    // the same residual V - S KD^T without solving again in the recurrence.
    Tensor trans = padded_tile<16, 16>(sm.q);
    Tensor kt = make_tensor(make_smem_ptr(sm.k + 16 * warp),
        Layout<Shape<_16, _16>, Stride<_1, Int<InputPitch>>>{});
    auto ra = thr.partition_fragment_A(trans);
    auto rb = thr.partition_fragment_B(kt);
    auto left = thr.make_fragment_C(thr.partition_C(trans));
    copy(AutoVectorizingCopy{}, thr.partition_A(trans), ra);
    copy(AutoVectorizingCopy{}, thr.partition_B(kt), rb);
    clear(left);
    cute::gemm(thr, ra, rb, left);
    CUTE_UNROLL
    for (int j = 0; j < 8; j += 2) {
        const FragCoord c = frag_coord_mn(lane, j);
        const float b = sm.beta[c.m];
        write_pair(slot.kr + c.m * 64 + warp * 16 + c.n, left(j) * b, left(j+1) * b);
        unsafe |= !isfinite(left(j)) || !isfinite(left(j+1));
    }
    if (warp == 0) {
        Tensor mqk = padded_tile<16, 16>(sm.g);
        auto ma = thr.partition_fragment_A(mqk);
        auto ib = thr.partition_fragment_B(trans);
        auto m = thr.make_fragment_C(thr.partition_C(trans));
        copy(AutoVectorizingCopy{}, thr.partition_A(mqk), ma);
        copy(AutoVectorizingCopy{}, thr.partition_B(trans), ib);
        clear(m);
        cute::gemm(thr, ma, ib, m);
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
            const FragCoord c = frag_coord_mn(lane, j);
            slot.mqk[c.m * 16 + c.n] = BF16(m(j) * sm.beta[c.n]);
            unsafe |= !isfinite(m(j));
        }
    }
    if (tid < valid) unsafe |= sm.beta[tid] == 1.f || sm.beta[tid] <= 0x1p-24f;
    const int repair = int(__any_sync(0xffffffff, unsafe));
    if (!lane) sm.repair[warp] = repair;
    __syncthreads();
    if (tid == 0) {
        const int64_t tile = int64_t(head) * tiles + blockIdx.x;
        repair_flags(slots, tiles, a.heads)[tile] =
            sm.repair[0] | sm.repair[1] | sm.repair[2] | sm.repair[3];
    }
#endif
}
} // namespace flashkda::flash64
