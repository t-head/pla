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

namespace flashkda::dim64 {
struct PrepareStorage {
    alignas(128) BF16 q[16 * 72], k[16 * 72], g[16 * 72];
    alignas(128) BF16 kd[16 * 72], qd[16 * 72];
    alignas(128) float lower[16 * 20], dt[64], gt[64], beta[32];
    int repair[4];
};

struct RepairPrepareStorage {
    alignas(128) BF16 q[16 * 72], k[16 * 72], g[16 * 72];
    alignas(128) float kd[16 * 68], qd[16 * 68], ki[16 * 68], kr[16 * 68];
    alignas(128) float lower[16 * 20], mqk[16 * 20], inv[16 * 20], diag[16];
    alignas(128) float dt[64], gt[64], beta[16];
    int ok[4];
    float4 red[4];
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
template <bool EnableRepair = true>
__global__ __launch_bounds__(128, 4)
void prepare(ConditionedArguments a, Slot* slots, int tiles, const int32_t* tile_prefix = nullptr) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    using namespace cute;
    constexpr int Threads = 128, InputPitch = 72;
    constexpr int Parts = 4, PairLanes = 8, PartRows = 4;
    int const tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int const head = blockIdx.y;
    int bos = 0, eos = 0, local = 0;
    const bool live = locate_tile(a, tile_prefix, blockIdx.x, bos, eos, local);
    const int row0 = live ? bos + local * 16 : 0;
    const int valid = live ? min(16, eos - row0) : 0;
    if (!live || valid <= 0) {
        if constexpr (EnableRepair) {
            if (tid == 0)
                repair_flags(slots, tiles, a.heads)[int64_t(head) * tiles + blockIdx.x] = FlagSafe;
        }
        return;
    }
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
                if constexpr (EnableRepair)
                    unsafe |= !isfinite(x) || (c.m == c.n + 1 && fabsf(acc(j)) >= .875f);
            } else {
                const BF16 value = c.m < c.n ? BF16(0.f) : BF16(c.m == c.n ? sm.beta[16 + c.m] : acc(j));
                sm.g[c.m * 24 + c.n] = value;
                if constexpr (EnableRepair)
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

    const int column = tid % 16;
    float inv[2] = {float(tid / 16 == column), float(tid / 16 + 8 == column)};
    if (warp == 0) solve_finite_rows<Threads, 0>(inv, sm.lower, column, lane);
    else if (warp == 1) solve_finite_rows<Threads, 1>(inv, sm.lower, column, lane);
    else if (warp == 2) solve_finite_rows<Threads, 2>(inv, sm.lower, column, lane);
    else solve_finite_rows<Threads, 3>(inv, sm.lower, column, lane);
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r) {
        sm.q[column * 24 + tid / 16 + 8 * r] = BF16(inv[r]);
        if constexpr (EnableRepair)
            unsafe |= !isfinite(inv[r]);
    }
    __syncthreads();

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
        if constexpr (EnableRepair)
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
            if constexpr (EnableRepair)
                unsafe |= !isfinite(m(j));
        }
    }
    if constexpr (EnableRepair) {
        if (tid < valid) unsafe |= sm.beta[tid] == 1.f || sm.beta[tid] <= 0x1p-24f;
        const int repair = int(__any_sync(0xffffffff, unsafe));
        if (!lane) sm.repair[warp] = repair;
        __syncthreads();
        if (tid == 0) {
            const int64_t tile = int64_t(head) * tiles + blockIdx.x;
            repair_flags(slots, tiles, a.heads)[tile] =
                sm.repair[0] | sm.repair[1] | sm.repair[2] | sm.repair[3];
        }
    }
#endif
}

// Separate on-demand FP32 prepare kernel for flagged tiles only.
// Overwrites Slot in-place with power-of-2 block-scaled FP16 factors for
// native 13-MMA MmaFP16 execution in scan_repair (zero extra workspace bytes).
__global__ __launch_bounds__(128, 4)
void prepare_repair(ConditionedArguments a, Slot* slots, int tiles, const int32_t* tile_prefix = nullptr) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    constexpr int Threads = 128, InputPitch = 72, Pitch = 68, MatPitch = 20;
    constexpr int Parts = 4, PairLanes = 8, PartRows = 4;
    const int head = blockIdx.y;
    const int64_t tile_idx = int64_t(head) * tiles + blockIdx.x;
    if (repair_flags(slots, tiles, a.heads)[tile_idx] == FlagSafe) return;

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int bos = 0, eos = 0, local = 0;
    if (!locate_tile(a, tile_prefix, blockIdx.x, bos, eos, local)) return;
    const int row0 = bos + local * 16;
    const int valid = min(16, eos - row0);
    if (valid <= 0) return;

    __shared__ RepairPrepareStorage sm;
    Slot& slot = slots[tile_idx];

    const auto* q = static_cast<const BF16*>(a.q) + int64_t(row0) * a.q_stride + head * 64;
    const auto* k = static_cast<const BF16*>(a.k) + int64_t(row0) * a.k_stride + head * 64;
    const auto* g = static_cast<const BF16*>(a.g) + (int64_t(row0) * a.heads + head) * 64;
    cp_async_tile<16, 64, InputPitch, Threads>(sm.q, q, a.q_stride, valid, tid);
    cp_async_tile<16, 64, InputPitch, Threads>(sm.k, k, a.k_stride, valid, tid);
    cp_async_tile<16, 64, InputPitch, Threads>(sm.g, g, a.heads * 64, valid, tid);
    cp_async_fence_all();
    if (tid < 64) sm.dt[tid] = a.dt_bias[head * 64 + tid];
    if (tid < 16) {
        const float beta = tid < valid ? flashkda::sigmoid_tanh_approx_f32(float(
            static_cast<const BF16*>(a.beta)[int64_t(row0 + tid) * a.beta_stride + head])) : 0.f;
        sm.beta[tid] = beta;
    }
    const float rate = expf(a.a_log[head]), scale = float(a.scale);
    // Overlap branchless BF16 uint16 magnitude scan of V with q/k/g async loads.
    uint32_t v_max_u16 = 0u;
    {
        const auto* v_base = static_cast<const BF16*>(a.v) + int64_t(row0) * a.v_stride + head * 128;
        if ((a.v_stride % 8 == 0) && ((reinterpret_cast<uintptr_t>(v_base) & 15) == 0)) {
            for (int vec = tid; vec < valid * 16; vec += Threads) {
                const int r = vec >> 4, c8 = (vec & 15) << 3;
                const uint4 vp = *reinterpret_cast<const uint4*>(v_base + int64_t(r) * a.v_stride + c8);
                const uint32_t vw[4] = {vp.x, vp.y, vp.z, vp.w};
                CUTE_UNROLL
                for (int p = 0; p < 4; ++p) {
                    const uint32_t w = vw[p];
                    v_max_u16 = max(v_max_u16, max(w & 0x7fffu, (w >> 16) & 0x7fffu));
                }
            }
        } else {
            for (int idx = tid; idx < valid * 128; idx += Threads) {
                const int r = idx >> 7, c = idx & 127;
                const uint32_t bits = uint32_t(v_base[int64_t(r) * a.v_stride + c].storage) & 0x7fffu;
                v_max_u16 = max(v_max_u16, bits);
            }
        }
    }
    cp_async_wait_all<0>();
    __syncthreads();

    // Step A: FP32 L2-normalize Q and K (no BF16 rounding), compute exact FP32 diagonal.
    {
        const int row = tid / 8, norm_col = (tid % 8) * 8;
        float qv[8], kv[8], qsum = 0.f, ksum = 0.f;
        const uint4 qp = *reinterpret_cast<const uint4*>(sm.q + row * InputPitch + norm_col);
        const uint4 kp = *reinterpret_cast<const uint4*>(sm.k + row * InputPitch + norm_col);
        const uint32_t qw[4] = {qp.x, qp.y, qp.z, qp.w};
        const uint32_t kw[4] = {kp.x, kp.y, kp.z, kp.w};
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            const float2 qf = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(qw + j));
            const float2 kf = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(kw + j));
            qv[2 * j] = qf.x; qv[2 * j + 1] = qf.y;
            kv[2 * j] = kf.x; kv[2 * j + 1] = kf.y;
            qsum = fmaf(qf.x, qf.x, qsum); ksum = fmaf(kf.x, kf.x, ksum);
            qsum = fmaf(qf.y, qf.y, qsum); ksum = fmaf(kf.y, kf.y, ksum);
        }
        CUTE_UNROLL
        for (int d = 4; d; d >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, d);
            ksum += __shfl_xor_sync(0xffffffff, ksum, d);
        }
        const float qi = row < valid ? rsqrtf(qsum + 1e-6f) : 0.f;
        const float ki = row < valid ? rsqrtf(ksum + 1e-6f) : 0.f;
        float dot = 0.f;
        CUTE_UNROLL
        for (int e = 0; e < 8; ++e) {
            const float qn = qv[e] * qi;
            const float kn = kv[e] * ki;
            sm.qd[row * Pitch + norm_col + e] = qn;
            sm.kd[row * Pitch + norm_col + e] = kn;
            dot = fmaf(qn, kn, dot);
        }
        CUTE_UNROLL
        for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
        if (norm_col == 0) sm.diag[row] = row < valid ? dot * scale : 0.f;
    }

    // Step B: Warp-shuffle FP32 prefix log2-decay + compute kd/qd/ki/kr + kd/qd max_abs.
    const int part = lane / PairLanes, col = 2 * (warp * PairLanes + lane % PairLanes);
    const float dt[2] = {sm.dt[col], sm.dt[col + 1]};
    float activated[2][PartRows], sums[2] = {0.f, 0.f};
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        const int row = part * PartRows + i;
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(sm.g + row * InputPitch + col);
        const float2 val = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&bits));
        const float raw[2] = {val.x, val.y};
        CUTE_UNROLL
        for (int c = 0; c < 2; ++c)
            activated[c][i] = row < valid ? -7.213475204444817f *
                flashkda::sigmoid_tanh_approx_f32(rate * (raw[c] + dt[c])) : 0.f;
    }
    {
        float carry[2] = {0.f, 0.f};
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i)
            CUTE_UNROLL
            for (int c = 0; c < 2; ++c) carry[c] += activated[c][i];
        CUTE_UNROLL
        for (int c = 0; c < 2; ++c) {
            const float preceding = __shfl_sync(0xffffffff, carry[c], (lane & 16) + lane % PairLanes);
            sums[c] = (part & 1) ? preceding : 0.f;
        }
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i)
            CUTE_UNROLL
            for (int c = 0; c < 2; ++c) { sums[c] += activated[c][i]; activated[c][i] = sums[c]; }
    }
    float total_log[2];
    CUTE_UNROLL
    for (int c = 0; c < 2; ++c) {
        constexpr int FirstPart = Parts / 2 - 1;
        const float first = __shfl_sync(0xffffffff, sums[c], lane % PairLanes + FirstPart * PairLanes);
        const float last = __shfl_sync(0xffffffff, sums[c], lane % PairLanes + 32 - PairLanes);
        const float preceding = (part >= Parts / 2) ? first : 0.f;
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i) activated[c][i] += preceding;
        total_log[c] = first + last;
        if (part == Parts - 1) sm.gt[col + c] = kda_exp2(total_log[c]);
    }
    __syncthreads();

    auto in_direct_range = [](float m) {
        return m == 0.f || (m >= 0x1p-6f && m <= 128.f);
    };
    auto choose_scale = [&](float m, float& s, float& inv_s) {
        if (in_direct_range(m)) {
            s = 1.f;
            inv_s = 1.f;
        } else {
            pow2_scale_pair(m, s, inv_s);
        }
    };

    bool finite = true;
    float kd_max = 0.f, qd_max = 0.f;
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        const int row = part * PartRows + i;
        const bool live = row < valid;
        CUTE_UNROLL
        for (int c = 0; c < 2; ++c) {
            const int off = row * Pitch + col + c;
            const float qn = sm.qd[off];
            const float kn = sm.kd[off];
            const float dx = kda_exp2(activated[c][i]);
            const bool ok_g = !live || (isfinite(dx) && dx >= 0x1p-119f);
            finite &= ok_g;
            const float kdv = live ? kn * dx : 0.f;
            const float qdv = live ? qn * dx * scale : 0.f;
            sm.kd[off] = kdv;
            sm.qd[off] = qdv;
            sm.ki[off] = (live && ok_g) ? (kn / dx) : 0.f;
            sm.kr[off] = live ? kn * kda_exp2(total_log[c] - activated[c][i]) : 0.f;
            kd_max = fmaxf(kd_max, fabsf(kdv));
            qd_max = fmaxf(qd_max, fabsf(qdv));
        }
    }
    auto warp_max_f = [](float v) {
        CUTE_UNROLL
        for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, d));
        return v;
    };
    CUTE_UNROLL
    for (int d = 16; d; d >>= 1) v_max_u16 = max(v_max_u16, __shfl_xor_sync(0xffffffff, v_max_u16, d));
    const float w_kd = warp_max_f(kd_max);
    const float w_qd = warp_max_f(qd_max);
    if (lane == 0) sm.red[warp] = make_float4(w_kd, w_qd, float(v_max_u16), 0.f);
    __syncthreads();
    const float kd_m = fmaxf(fmaxf(sm.red[0].x, sm.red[1].x), fmaxf(sm.red[2].x, sm.red[3].x));
    const float qd_m = fmaxf(fmaxf(sm.red[0].y, sm.red[1].y), fmaxf(sm.red[2].y, sm.red[3].y));
    const uint32_t vm = uint32_t(fmaxf(fmaxf(sm.red[0].z, sm.red[1].z), fmaxf(sm.red[2].z, sm.red[3].z)));
    const bool v_direct = (vm == 0u) || (vm >= 0x3c80u && vm <= 0x4300u);
    float s_kd, inv_kd, s_qd, inv_qd;
    choose_scale(kd_m, s_kd, inv_kd);
    choose_scale(qd_m, s_qd, inv_qd);

    // Step C: MmaF32 L & Mqk on warps 0..1; scaled FP16 flush kd/qd/gt on warps 2..3.
    using Frag8 = decltype(cute::make_tensor<float>(cute::Shape<cute::_8>{}));
    if (warp < 2) {
        const float* a_mat = (warp == 0) ? sm.kd : sm.qd;
        Frag8 acc;
        cute::clear(acc);
        CUTE_UNROLL
        for (int kb = 0; kb < 8; ++kb) {
            float ar[4], br[4];
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                ar[j] = a_mat[mma_f32_row(lane, j, false) * Pitch + kb * 8 + mma_f32_col(lane, j, false)];
                br[j] = sm.ki[mma_f32_row(lane, j, true) * Pitch + kb * 8 + mma_f32_col(lane, j, true)];
            }
            mma_f32_product(acc, ar, br);
        }
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
            const FragCoord c = frag_coord_mn(lane, j);
            if (warp == 0) {
                const float x = (c.m <= c.n) ? 0.f : (acc(j) * sm.beta[c.m]);
                sm.lower[c.m * MatPitch + c.n] = x;
                finite &= isfinite(x);
            } else {
                const float x = (c.m < c.n) ? 0.f : (c.m == c.n ? sm.diag[c.m] : acc(j));
                sm.mqk[c.m * MatPitch + c.n] = x;
                finite &= isfinite(x);
            }
        }
    } else {
        const int writer = tid - 64; // 0..63
        slot.gt[writer] = sm.gt[writer];
        finite &= isfinite(sm.gt[writer]);
        CUTE_UNROLL
        for (int vec = writer; vec < 16 * 8; vec += 64) {
            const int r = vec / 8, c8 = (vec % 8) * 8;
            const float* pk = sm.kd + r * Pitch + c8;
            const float* pq = sm.qd + r * Pitch + c8;
            uint32_t kh[4], qh[4];
            CUTE_UNROLL
            for (int p = 0; p < 4; ++p) {
                kh[p] = pack_half_pair(pk[2 * p] * s_kd, pk[2 * p + 1] * s_kd);
                qh[p] = pack_half_pair(pq[2 * p] * s_qd, pq[2 * p + 1] * s_qd);
            }
            reinterpret_cast<uint4*>(slot.kd)[vec] = make_uint4(kh[0], kh[1], kh[2], kh[3]);
            reinterpret_cast<uint4*>(slot.qd)[vec] = make_uint4(qh[0], qh[1], qh[2], qh[3]);
        }
    }
    __syncthreads();

    // Step D: Solve unit lower triangular (I + L)^-1 in FP32, store transposed as (I + L)^-T.
    {
        const int column = tid % 16;
        float inv[2] = {float(tid / 16 == column), float(tid / 16 + 8 == column)};
        if (warp == 0) solve_finite_rows<Threads, 0>(inv, sm.lower, column, lane);
        else if (warp == 1) solve_finite_rows<Threads, 1>(inv, sm.lower, column, lane);
        else if (warp == 2) solve_finite_rows<Threads, 2>(inv, sm.lower, column, lane);
        else solve_finite_rows<Threads, 3>(inv, sm.lower, column, lane);
        CUTE_UNROLL
        for (int r = 0; r < 2; ++r) {
            sm.inv[column * MatPitch + tid / 16 + 8 * r] = inv[r];
            finite &= isfinite(inv[r]) && fabsf(inv[r]) <= 256.f;
        }
    }
    __syncthreads();

    // Step E: Kr_eff = (B * L^-T) @ Kr_raw, block-scaled FP16 staged in dead sm.q.
    float kr_vals[8];
    float kr_max = 0.f;
    {
        Frag8 left;
        cute::clear(left);
        CUTE_UNROLL
        for (int half = 0; half < 2; ++half) {
            float ar[4], br[4];
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                ar[j] = sm.inv[mma_f32_row(lane, j, false) * MatPitch + half * 8 + mma_f32_col(lane, j, false)];
                br[j] = sm.kr[(half * 8 + mma_f32_col(lane, j, true)) * Pitch + warp * 16 + mma_f32_row(lane, j, true)];
            }
            mma_f32_product(left, ar, br);
        }
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
            const FragCoord c = frag_coord_mn(lane, j);
            const float x = left(j) * sm.beta[c.m];
            kr_vals[j] = x;
            kr_max = fmaxf(kr_max, fabsf(x));
            finite &= isfinite(x);
        }
    }
    const float w_kr = warp_max_f(kr_max);
    if (lane == 0) sm.red[warp].x = w_kr;
    __syncthreads();
    const float kr_m = fmaxf(fmaxf(sm.red[0].x, sm.red[1].x), fmaxf(sm.red[2].x, sm.red[3].x));
    float s_kr, inv_kr;
    if (kr_m == 0.f || (kr_m >= 0x1p-6f && kr_m <= 16.f)) {
        s_kr = 1.f;
        inv_kr = 1.f;
    } else {
        pow2_scale_pair(kr_m, s_kr, inv_kr);
    }
    CUTE_UNROLL
    for (int j = 0; j < 8; j += 2) {
        const FragCoord c = frag_coord_mn(lane, j);
        *reinterpret_cast<uint32_t*>(sm.q + c.m * 64 + warp * 16 + c.n) =
            pack_half_pair(kr_vals[j] * s_kr, kr_vals[j + 1] * s_kr);
    }

    // Mqk_eff = Mqk @ (L^-1 * B) on warp 0, warp-local max_abs + scaled FP16 write.
    float inv_mqk = 1.f;
    if (warp == 0) {
        Frag8 m_acc;
        cute::clear(m_acc);
        CUTE_UNROLL
        for (int half = 0; half < 2; ++half) {
            float ar[4], br[4];
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                ar[j] = sm.mqk[mma_f32_row(lane, j, false) * MatPitch + half * 8 + mma_f32_col(lane, j, false)];
                br[j] = sm.inv[mma_f32_row(lane, j, true) * MatPitch + half * 8 + mma_f32_col(lane, j, true)];
            }
            mma_f32_product(m_acc, ar, br);
        }
        float mqk_vals[8], mqk_max = 0.f;
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
            const FragCoord c = frag_coord_mn(lane, j);
            const float x = m_acc(j) * sm.beta[c.n];
            mqk_vals[j] = x;
            mqk_max = fmaxf(mqk_max, fabsf(x));
            finite &= isfinite(x);
        }
        CUTE_UNROLL
        for (int d = 16; d; d >>= 1) mqk_max = fmaxf(mqk_max, __shfl_xor_sync(0xffffffff, mqk_max, d));
        float s_mqk;
        choose_scale(mqk_max, s_mqk, inv_mqk);
        CUTE_UNROLL
        for (int j = 0; j < 8; j += 2) {
            const FragCoord c = frag_coord_mn(lane, j);
            *reinterpret_cast<uint32_t*>(slot.mqk + c.m * 16 + c.n) =
                pack_half_pair(mqk_vals[j] * s_mqk, mqk_vals[j + 1] * s_mqk);
        }
    }
    const int warp_ok = int(__all_sync(0xffffffff, finite));
    if (!lane) sm.ok[warp] = warp_ok;
    __syncthreads();
    reinterpret_cast<uint4*>(slot.kr)[tid] = reinterpret_cast<const uint4*>(sm.q)[tid];
    if (tid == 0) {
        const int all_ok = sm.ok[0] & sm.ok[1] & sm.ok[2] & sm.ok[3];
        const bool direct = v_direct && (inv_kd == 1.f) && (inv_qd == 1.f) &&
                            (inv_kr == 1.f) && (inv_mqk == 1.f);
        fp16_scales(slots, tiles, a.heads)[tile_idx] = make_float4(inv_kd, inv_qd, inv_kr, inv_mqk);
        repair_flags(slots, tiles, a.heads)[tile_idx] =
            !all_ok ? FlagScalarFallback : (direct ? FlagFp16Direct : FlagFp16Scaled);
    }
#endif
}
} // namespace flashkda::dim64
