// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA (prepare.cuh).
// Fused split-(qk, v) causal_conv1d (W=4, no bias, SiLU) + TC02 DK=64 prepare.
// 128 threads (4 warps: Q, K, V_lo, V_hi), BT=16, 14.3 KB SMEM -> 4 CTAs/CU.

#pragma once

#include "prepare.cuh"

namespace flashkda::dim64 {

struct ConvPrepare16Storage {
    alignas(128) BF16 q[16 * 72];
    alignas(128) BF16 k[16 * 72];
    union {
        struct {
            alignas(128) BF16 q_in[19 * 64];
            alignas(128) BF16 k_in[19 * 64];
            alignas(128) BF16 v0[19 * 64];
            alignas(128) BF16 v1[19 * 64];
        } halo;
        struct {
            alignas(128) BF16 g[16 * 72];
            alignas(128) BF16 kd[16 * 72];
            alignas(128) BF16 qd[16 * 72];
            alignas(128) float lower[16 * 20];
            alignas(128) float dt[64], gt[64], beta[32];
        } prep;
    } u;
};

CUTE_DEVICE float2 unpack_bf16x2_u32(uint32_t bits) {
    return PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&bits));
}

CUTE_DEVICE uint32_t conv_step2_silu(float2 p0, float2 p1, float2 p2, float2 p3,
                                     float2 w0, float2 w1, float2 w2, float2 w3) {
    const float y0 = fmaf(p3.x, w3.x, fmaf(p2.x, w2.x, fmaf(p1.x, w1.x, p0.x * w0.x)));
    const float y1 = fmaf(p3.y, w3.y, fmaf(p2.y, w2.y, fmaf(p1.y, w1.y, p0.y * w0.y)));
    const float o0 = y0 * flashkda::sigmoid_tanh_approx_f32(y0);
    const float o1 = y1 * flashkda::sigmoid_tanh_approx_f32(y1);
    return pack_pair(o0, o1);
}

CUTE_DEVICE void load_conv_weights_pair(const float* __restrict__ conv_weight,
                                        int global_ch,
                                        float2& w0, float2& w1, float2& w2, float2& w3) {
    const float* wp = conv_weight + int64_t(global_ch) * 4;
    const float4 wa = *reinterpret_cast<const float4*>(wp);
    const float4 wb = *reinterpret_cast<const float4*>(wp + 4);
    w0 = make_float2(wa.x, wb.x);
    w1 = make_float2(wa.y, wb.y);
    w2 = make_float2(wa.z, wb.z);
    w3 = make_float2(wa.w, wb.w);
}

CUTE_DEVICE void update_conv_pool_tail_u32(const BF16* __restrict__ x_base, int64_t x_stride,
                                           BF16* __restrict__ state_base, int64_t pool_row_stride,
                                           int bos, int eos, int seqlen,
                                           uint32_t ic1, uint32_t ic2) {
    uint32_t s0, s1, s2;
    if (seqlen >= 3) {
        const BF16* ep = x_base + int64_t(eos - 3) * x_stride;
        s0 = *reinterpret_cast<const uint32_t*>(ep);
        s1 = *reinterpret_cast<const uint32_t*>(ep + x_stride);
        s2 = *reinterpret_cast<const uint32_t*>(ep + 2 * x_stride);
    } else if (seqlen == 1) {
        s0 = ic1;
        s1 = ic2;
        s2 = *reinterpret_cast<const uint32_t*>(x_base + int64_t(bos) * x_stride);
    } else {
        const BF16* bp = x_base + int64_t(bos) * x_stride;
        s0 = ic2;
        s1 = *reinterpret_cast<const uint32_t*>(bp);
        s2 = *reinterpret_cast<const uint32_t*>(bp + x_stride);
    }
    *reinterpret_cast<uint32_t*>(state_base + 0 * pool_row_stride) = s0;
    *reinterpret_cast<uint32_t*>(state_base + 1 * pool_row_stride) = s1;
    *reinterpret_cast<uint32_t*>(state_base + 2 * pool_row_stride) = s2;
}

CUTE_DEVICE bool locate_tile_with_seq(const ConditionedArguments& a,
                                      const int32_t* tile_prefix,
                                      int tile, int& seq_id,
                                      int& bos, int& eos, int& local) {
    if (tile_prefix) {
        if (tile >= tile_prefix[a.sequences]) return false;
        int lo = 0, hi = a.sequences;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (tile_prefix[mid] <= tile) lo = mid;
            else hi = mid;
        }
        seq_id = lo;
        bos = a.cu[lo];
        eos = a.cu[lo + 1];
        local = tile - tile_prefix[lo];
        return true;
    }
    if (!a.cu) {
        const int per_seq = a.tokens / a.sequences;
        const int chunks = (per_seq + 15) / 16;
        if (chunks <= 0) return false;
        const int seq = tile / chunks;
        if (seq >= a.sequences) return false;
        seq_id = seq;
        bos = seq * per_seq;
        eos = (seq + 1) * per_seq;
        local = tile - seq * chunks;
        return true;
    }
    int rem = tile;
    for (int seq = 0; seq < a.sequences; ++seq) {
        bos = a.cu[seq];
        eos = a.cu[seq + 1];
        const int chunks = (eos - bos + 15) / 16;
        if (rem < chunks) {
            seq_id = seq;
            local = rem;
            return true;
        }
        rem -= chunks;
    }
    return false;
}

CUTE_DEVICE void cp_async_halo19(BF16* __restrict__ dst, const BF16* __restrict__ src_base,
                                 int64_t src_stride, int row0, int bos, int eos, int tid) {
    for (int i = tid; i < 19 * 8; i += 128) {
        const int r = i >> 3;
        const int c = (i & 7) << 3;
        const int tok = row0 - 3 + r;
        BF16* d = dst + r * 64 + c;
        if (tok >= bos && tok < eos) {
            CpAsyncVec16::copy(
                *reinterpret_cast<const cute::uint128_t*>(src_base + int64_t(tok) * src_stride + c),
                *reinterpret_cast<cute::uint128_t*>(d));
        } else {
            *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ __launch_bounds__(128, 4)
void conv_prepare(ConditionedArguments a, Dim64ConvArguments conv,
                  Slot* slots, int tiles, const int32_t* tile_prefix) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    using namespace cute;
    constexpr int Threads = 128, InputPitch = 72;
    constexpr int Parts = 4, PairLanes = 8, PartRows = 4;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = blockIdx.y;

    int seq_id = 0, bos = 0, eos = 0, local = 0;
    if (!locate_tile_with_seq(a, tile_prefix, blockIdx.x, seq_id, bos, eos, local)) {
        return;
    }
    const int row0 = bos + local * 16;
    const int valid = min(16, eos - row0);
    if (valid <= 0) return;

    __shared__ ConvPrepare16Storage sm;

    const int q_dim = a.heads * 64;
    const int qk_dim = 2 * q_dim;
    const int v_dim = a.heads * 128;

    const auto* qk_raw = static_cast<const BF16*>(conv.qk_raw);
    const auto* v_raw = static_cast<const BF16*>(conv.v_raw);
    auto* v_conv = static_cast<BF16*>(conv.v_conv);
    auto* conv_pool = static_cast<BF16*>(conv.conv_pool);

    // Phase 0: Async 19-row halo loads for Q, K, V_lo, V_hi.
    cp_async_halo19(sm.u.halo.q_in, qk_raw + head * 64, conv.stride_qk_tok, row0, bos, eos, tid);
    cp_async_halo19(sm.u.halo.k_in, qk_raw + q_dim + head * 64, conv.stride_qk_tok, row0, bos, eos, tid);
    cp_async_halo19(sm.u.halo.v0, v_raw + head * 128, conv.stride_v_tok, row0, bos, eos, tid);
    cp_async_halo19(sm.u.halo.v1, v_raw + head * 128 + 64, conv.stride_v_tok, row0, bos, eos, tid);
    cp_async_fence_all();

    // Overlap conv weight loads + conv_pool initial state read + tail state update.
    // Use conv.conv_indices exclusively (nullptr means sequence-ordered [0..N-1] scratch).
    const int col = lane * 2;
    const int slot_id = conv.conv_indices ? conv.conv_indices[seq_id] : seq_id;
    const bool has_init = conv.has_initial_state ? conv.has_initial_state[seq_id] : false;

    int global_ch = 0;
    const BF16* raw_src = nullptr;
    int64_t raw_stride = 0;
    if (warp == 0) {
        global_ch = head * 64 + col;
        raw_src = qk_raw + global_ch;
        raw_stride = conv.stride_qk_tok;
    } else if (warp == 1) {
        global_ch = q_dim + head * 64 + col;
        raw_src = qk_raw + global_ch;
        raw_stride = conv.stride_qk_tok;
    } else {
        const int v_local_ch = head * 128 + (warp == 3 ? 64 : 0) + col;
        global_ch = qk_dim + v_local_ch;
        raw_src = v_raw + v_local_ch;
        raw_stride = conv.stride_v_tok;
    }

    float2 w0, w1, w2, w3;
    load_conv_weights_pair(conv.conv_weight, global_ch, w0, w1, w2, w3);

    uint32_t ic0 = 0u, ic1 = 0u, ic2 = 0u;
    if (local == 0 && conv_pool && slot_id >= 0 && slot_id < conv.pool_slots) {
        BF16* state_base = conv_pool + int64_t(slot_id) * conv.stride_pool_slot + global_ch;
        if (has_init) {
            ic0 = *reinterpret_cast<const uint32_t*>(state_base + 0 * conv.stride_pool_row);
            ic1 = *reinterpret_cast<const uint32_t*>(state_base + 1 * conv.stride_pool_row);
            ic2 = *reinterpret_cast<const uint32_t*>(state_base + 2 * conv.stride_pool_row);
        }
        update_conv_pool_tail_u32(raw_src, raw_stride, state_base, conv.stride_pool_row,
                                  bos, eos, eos - bos, ic1, ic2);
    }

    cp_async_wait_all<0>();
    __syncthreads();

    // Phase 1: 4-warp parallel depthwise causal conv1d + SiLU (16 rows x 64 cols each).
    // W0 -> sm.q, W1 -> sm.k, W2 -> v_conv (V_lo), W3 -> v_conv (V_hi).
    {
        const BF16* ip = nullptr;
        BF16* dst = nullptr;
        int64_t dst_stride = InputPitch;
        const bool is_smem = (warp < 2);
        if (warp == 0) {
            ip = sm.u.halo.q_in + col;
            dst = sm.q + col;
        } else if (warp == 1) {
            ip = sm.u.halo.k_in + col;
            dst = sm.k + col;
        } else if (warp == 2) {
            ip = sm.u.halo.v0 + col;
            dst = v_conv + int64_t(row0) * v_dim + head * 128 + col;
            dst_stride = v_dim;
        } else {
            ip = sm.u.halo.v1 + col;
            dst = v_conv + int64_t(row0) * v_dim + head * 128 + 64 + col;
            dst_stride = v_dim;
        }

        const uint32_t c0 = (local == 0) ? ic0 : *reinterpret_cast<const uint32_t*>(ip + 0 * 64);
        const uint32_t c1 = (local == 0) ? ic1 : *reinterpret_cast<const uint32_t*>(ip + 1 * 64);
        const uint32_t c2 = (local == 0) ? ic2 : *reinterpret_cast<const uint32_t*>(ip + 2 * 64);
        ip += 3 * 64;

        float2 p0 = unpack_bf16x2_u32(c0);
        float2 p1 = unpack_bf16x2_u32(c1);
        float2 p2 = unpack_bf16x2_u32(c2);

        if (valid == 16) {
            #pragma unroll 1
            for (int r = 0; r < 16; r += 4) {
                const float2 q0 = unpack_bf16x2_u32(*reinterpret_cast<const uint32_t*>(ip + 0 * 64));
                const float2 q1 = unpack_bf16x2_u32(*reinterpret_cast<const uint32_t*>(ip + 1 * 64));
                const float2 q2 = unpack_bf16x2_u32(*reinterpret_cast<const uint32_t*>(ip + 2 * 64));
                const float2 q3 = unpack_bf16x2_u32(*reinterpret_cast<const uint32_t*>(ip + 3 * 64));
                ip += 4 * 64;
                *reinterpret_cast<uint32_t*>(dst + 0 * dst_stride) = conv_step2_silu(p0, p1, p2, q0, w0, w1, w2, w3);
                *reinterpret_cast<uint32_t*>(dst + 1 * dst_stride) = conv_step2_silu(p1, p2, q0, q1, w0, w1, w2, w3);
                *reinterpret_cast<uint32_t*>(dst + 2 * dst_stride) = conv_step2_silu(p2, q0, q1, q2, w0, w1, w2, w3);
                *reinterpret_cast<uint32_t*>(dst + 3 * dst_stride) = conv_step2_silu(q0, q1, q2, q3, w0, w1, w2, w3);
                dst += 4 * dst_stride;
                p0 = q1; p1 = q2; p2 = q3;
            }
        } else {
            for (int r = 0; r < valid; ++r) {
                const float2 p3 = unpack_bf16x2_u32(*reinterpret_cast<const uint32_t*>(ip));
                ip += 64;
                *reinterpret_cast<uint32_t*>(dst) = conv_step2_silu(p0, p1, p2, p3, w0, w1, w2, w3);
                dst += dst_stride;
                p0 = p1; p1 = p2; p2 = p3;
            }
            if (is_smem) {
                for (int r = valid; r < 16; ++r) {
                    *reinterpret_cast<uint32_t*>(dst) = 0u;
                    dst += dst_stride;
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: Reuse u.prep (zero extra SMEM) and run exact BT=16 prepare.
    Slot& slot = slots[int64_t(head) * tiles + blockIdx.x];
    const auto* g = static_cast<const BF16*>(a.g) + (int64_t(row0) * a.heads + head) * 64;
    cp_async_tile<16, 64, InputPitch, Threads>(sm.u.prep.g, g, a.heads * 64, valid, tid);
    cp_async_fence_all();
    if (tid < 64) sm.u.prep.dt[tid] = a.dt_bias[head * 64 + tid];
    if (tid < 16) {
        const float beta = tid < valid ? flashkda::sigmoid_tanh_approx_f32(float(
            static_cast<const BF16*>(a.beta)[int64_t(row0 + tid) * a.beta_stride + head])) : 0.f;
        sm.u.prep.beta[tid] = beta;
    }
    const float rate = expf(a.a_log[head]), scale = float(a.scale);

    // Overlap Q/K L2Norm with async g load!
    const int norm_col = (tid % 8) * 8;
    {
        const int row = tid / 8;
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
            qsum += qf.x * qf.x + qf.y * qf.y;
            ksum += kf.x * kf.x + kf.y * kf.y;
        }
        CUTE_UNROLL
        for (int d = 4; d; d >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, d);
            ksum += __shfl_xor_sync(0xffffffff, ksum, d);
        }
        const float qi = rsqrtf(qsum + 1e-6f), ki = rsqrtf(ksum + 1e-6f);
        uint32_t qn[4], kn[4];
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            qn[j] = pack_pair(qv[2 * j] * qi, qv[2 * j + 1] * qi);
            kn[j] = pack_pair(kv[2 * j] * ki, kv[2 * j + 1] * ki);
        }
        float dot = 0.f;
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            const float2 qf = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(qn + j));
            const float2 kf = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(kn + j));
            dot += qf.x * kf.x + qf.y * kf.y;
        }
        CUTE_UNROLL
        for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
        if (norm_col == 0) sm.u.prep.beta[16 + row] = float(BF16(dot * scale));
        *reinterpret_cast<uint4*>(sm.q + row * InputPitch + norm_col) =
            make_uint4(qn[0], qn[1], qn[2], qn[3]);
        *reinterpret_cast<uint4*>(sm.k + row * InputPitch + norm_col) =
            make_uint4(kn[0], kn[1], kn[2], kn[3]);
    }

    cp_async_wait_all<0>();
    __syncthreads();

    const int part = lane / PairLanes, gcol = 2 * (warp * PairLanes + lane % PairLanes);
    const float dt[2] = {sm.u.prep.dt[gcol], sm.u.prep.dt[gcol + 1]};
    auto read_pair = [](BF16 const* p) {
        const uint32_t bits = *reinterpret_cast<uint32_t const*>(p);
        return PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&bits));
    };
    auto write_pair = [](BF16* p, float x, float y) {
        *reinterpret_cast<uint32_t*>(p) = pack_pair(x, y);
    };

    float activated[2][PartRows], sums[2] = {0.f, 0.f};
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        const int row = part * PartRows + i;
        const float2 value = read_pair(sm.u.prep.g + row * InputPitch + gcol);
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
        if (part == Parts - 1) sm.u.prep.gt[gcol + c] = total[c];
    }

    __syncthreads();
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        const int off = (part * PartRows + i) * InputPitch + gcol;
        const float2 qv = read_pair(sm.q + off);
        const float2 kv = read_pair(sm.k + off);
        const float dx = kda_exp2(activated[0][i]), dy = kda_exp2(activated[1][i]);
        write_pair(sm.u.prep.kd + off, kv.x * dx, kv.y * dy);
        write_pair(sm.u.prep.qd + off, qv.x * dx * scale, qv.y * dy * scale);
        const uint32_t ki = pack_pair(kv.x * __ppu_rcpf(dx), kv.y * __ppu_rcpf(dy));
        const float2 rounded = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&ki));
        *reinterpret_cast<uint32_t*>(sm.q + off) = ki;
        write_pair(sm.k + off, rounded.x * total[0], rounded.y * total[1]);
    }
    __syncthreads();

    TiledMma mma;
    auto thr = mma.get_slice(lane);
    if (warp < 2) {
        Tensor ta = padded_tile<16, 64>(warp == 0 ? sm.u.prep.kd : sm.u.prep.qd);
        Tensor tb = padded_tile<16, 64>(sm.q);
        Tensor small = padded_tile<16, 16>(sm.u.prep.g);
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
                const float x = c.m <= c.n ? 0.f : float(half_t(float(half_t(acc(j))) * sm.u.prep.beta[c.m]));
                sm.u.prep.lower[c.m * 20 + c.n] = x;
            } else {
                const BF16 value = c.m < c.n ? BF16(0.f) : BF16(c.m == c.n ? sm.u.prep.beta[16 + c.m] : acc(j));
                sm.u.prep.g[c.m * 24 + c.n] = value;
            }
        }
    } else {
        const int writer = tid - 64;
        slot.gt[writer] = sm.u.prep.gt[writer];
        CUTE_UNROLL
        for (int base = 0; base < 128; base += 64) {
            const int vec = writer + base, src = (vec / 8) * InputPitch + (vec % 8) * 8;
            reinterpret_cast<uint4*>(slot.kd)[vec] = *reinterpret_cast<const uint4*>(sm.u.prep.kd + src);
            reinterpret_cast<uint4*>(slot.qd)[vec] = *reinterpret_cast<const uint4*>(sm.u.prep.qd + src);
        }
    }
    __syncthreads();

    const int column = tid % 16;
    float inv[2] = {float(tid / 16 == column), float(tid / 16 + 8 == column)};
    if (warp == 0) solve_finite_rows<Threads, 0>(inv, sm.u.prep.lower, column, lane);
    else if (warp == 1) solve_finite_rows<Threads, 1>(inv, sm.u.prep.lower, column, lane);
    else if (warp == 2) solve_finite_rows<Threads, 2>(inv, sm.u.prep.lower, column, lane);
    else solve_finite_rows<Threads, 3>(inv, sm.u.prep.lower, column, lane);
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r) {
        sm.q[column * 24 + tid / 16 + 8 * r] = BF16(inv[r]);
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
        const float b = sm.u.prep.beta[c.m];
        write_pair(slot.kr + c.m * 64 + warp * 16 + c.n, left(j) * b, left(j + 1) * b);
    }
    if (warp == 0) {
        Tensor mqk = padded_tile<16, 16>(sm.u.prep.g);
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
            slot.mqk[c.m * 16 + c.n] = BF16(m(j) * sm.u.prep.beta[c.n]);
        }
    }
#endif
}

} // namespace flashkda::dim64
