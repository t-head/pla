// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA.

#pragma once

#include "pla_sdk_builtins.h"
#include "prefill/flashkdapro/common/launch_api.h"
#include <type_traits>
#include <algorithm>
#include "flashkda_ppu_util.cuh"
#include "traits.cuh"

namespace flashkda::flash64 {
struct Arguments {
    ConditionedArguments desc;
    Slot const *ws;
    int tiles;
};
template <int Rows, int Stages> struct Storage {
    struct alignas(1024) Stage {
        AiuTile<BF16, 48, 64, 1> kq;
        AiuTile<BF16, 16, 64, 1> v;
        alignas(128) BF16 mqk[16 * 24];
        alignas(128) float gt[64];
    };
    // Two adjacent tiles share one input and one output transaction.
    static_assert(Stages == 4);
    Stage in[Stages];
    alignas(128) BF16 output[2][32 * (Rows + 8)];
    unsigned repairs[Stages / 2];
    AsyncInPipeline<Stages / 2, 32, 32 * (Rows / 16)> pipe;
    SyncOutPipeline<2, 32 * (Rows / 16), 32> output_pipe;
};

// Use the original tokens for a flagged tile. Preserve FP32 state across both paths.
template <int Rows, class Fragment>
CUTE_DEVICE void repair_tile(const ConditionedArguments& a, Fragment (&master)[4],
    BF16* output, int token_begin, int eos, int head, int dv, int worker, int lane) {
    auto out = padded_tile<16, Rows>(output);
    const float rate = expf(a.a_log[head]);
    for (int row = 0; row < min(16, eos - token_begin); ++row) {
        const int token = token_begin + row;
        const auto* key = static_cast<const BF16*>(a.k) + int64_t(token) * a.k_stride + head * 64;
        const auto* query = static_cast<const BF16*>(a.q) + int64_t(token) * a.q_stride + head * 64;
        const auto* gate = static_cast<const BF16*>(a.g) + (int64_t(token) * a.heads + head) * 64;
        float kn = float(key[lane]) * float(key[lane]) + float(key[lane + 32]) * float(key[lane + 32]);
        float qn = float(query[lane]) * float(query[lane]) + float(query[lane + 32]) * float(query[lane + 32]);
        CUTE_UNROLL
        for (int d = 16; d; d >>= 1) {
            kn += __shfl_xor_sync(0xffffffff, kn, d);
            qn += __shfl_xor_sync(0xffffffff, qn, d);
        }
        kn = rsqrtf(kn + 1e-6f);
        qn = rsqrtf(qn + 1e-6f);
        float prediction[2] = {};
        CUTE_UNROLL
        for (int k = 0; k < 4; ++k) {
            CUTE_UNROLL
            for (int j = 0; j < 8; ++j) {
                const auto c = frag_coord_mn(lane, j);
                const int col = k * 16 + c.n;
                const float x = rate * (float(gate[col]) + a.dt_bias[head * 64 + col]);
                master[k](j) *= expf(-5.f * sigmoid_tanh_approx_f32(x));
                prediction[(j / 2) & 1] = fmaf(master[k](j),
                    float(key[col]) * kn, prediction[(j / 2) & 1]);
            }
        }
        float delta[2];
        const auto* v = static_cast<const BF16*>(a.v);
        const float beta = sigmoid_tanh_approx_f32(float(
            static_cast<const BF16*>(a.beta)[int64_t(token) * a.beta_stride + head]));
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            float p = prediction[i];
            p += __shfl_xor_sync(0xffffffff, p, 1, 4);
            p += __shfl_xor_sync(0xffffffff, p, 2, 4);
            const float value = float(v[int64_t(token) * a.v_stride + head * 128
                + dv + lane / 4 + i * 8]);
            delta[i] = beta * (value - p);
        }
        float result[2] = {};
        CUTE_UNROLL
        for (int k = 0; k < 4; ++k) {
            CUTE_UNROLL
            for (int j = 0; j < 8; ++j) {
                const auto c = frag_coord_mn(lane, j);
                const int col = k * 16 + c.n;
                master[k](j) = fmaf(delta[(j / 2) & 1], float(key[col]) * kn, master[k](j));
                result[(j / 2) & 1] = fmaf(master[k](j),
                    float(query[col]) * qn, result[(j / 2) & 1]);
            }
        }
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            float value = result[i];
            value += __shfl_xor_sync(0xffffffff, value, 1, 4);
            value += __shfl_xor_sync(0xffffffff, value, 2, 4);
            if ((lane & 3) == 0)
                out(row, worker * 16 + lane / 4 + i * 8)
                    = BF16(value * float(a.scale));
        }
    }
}


template <int Rows, int Stages, bool CheckRepair>
CUTE_DEVICE void recurrence(const Arguments& args, Storage<Rows, Stages>& sm, int seq, int slice) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    using namespace cute;
    constexpr int Workers = Rows / 16;
    constexpr int PreparedRows = 48, KeyRows = 32;
    const auto& a = args.desc;
    const int tid = threadIdx.x, lane = tid % 32;
    const int warp = cutlass::canonical_warp_idx_sync();
    const int head = blockIdx.y;
    int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    // N <= 2, so only the first sequence can precede this one.
    const int tile_base = seq ? (bos + 15) / 16 : 0;
    const int input_slot = a.indices ? a.indices[seq] : seq;
    const int output_slot = input_slot;
    const int nt = (eos - bos + 15) / 16;
    float* published = static_cast<float*>(a.final_state);
    const int dv_cta = slice * Rows;
    int const worker = warp;
    int const dv = dv_cta + worker * 16;
    TiledMma mma;
    auto thr = mma.get_slice(lane);
    Tensor ref = padded_tile<16, 16>(sm.in[0].mqk);
    using AF = decltype(thr.partition_fragment_A(ref));
    using BF = decltype(thr.partition_fragment_B(ref));
    using AC = decltype(thr.make_fragment_C(thr.partition_C(ref)));
    AF state[4];
    AC master[4];

    if (warp < Workers) {
        CUTE_UNROLL
        for (int k = 0; k < 4; ++k) {
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                const auto c = frag_coord_mn(lane, 2 * j);
                float2 value = make_float2(0.f, 0.f);
                if (a.initial_state && input_slot >= 0 && input_slot < a.initial_slots) {
                    const int64_t off = ((int64_t(input_slot) * a.heads + head) * 128
                        + dv + c.m) * 64 + k * 16 + c.n;
                    value = *reinterpret_cast<const float2*>(static_cast<const float*>(a.initial_state) + off);
                }
                master[k](2 * j) = value.x;
                master[k](2 * j + 1) = value.y;
            }
            narrow_into(state[k], master[k]);
        }
    }
    sm.pipe.init(tid);
    __syncthreads();
    if (warp == Workers) {
        AiuTileLoader<BF16, PreparedRows, 64, 1> lkq;
        AiuTileLoader<BF16, 16, 64, 1> lv;
        lv.init(static_cast<const BF16*>(a.v) + head * 128 + (dv_cta / 64) * 64,
                eos, 128 - (dv_cta / 64) * 64, a.v_stride);
        const int64_t start = int64_t(head) * args.tiles + tile_base;
        const int* repairs = repair_flags(args.ws, args.tiles, a.heads) + start;
        unsigned mask = 0;
        for (int t = 0; t < nt; t += 2) {
            const int pair = t / 2, st = pair % 2;
            sm.pipe.producer_acquire(st, pair);
            auto* slot = args.ws + start + t;
            if (CheckRepair && (t & 31) == 0)
                mask = __ballot_sync(0xffffffff, lane < nt - t && repairs[t + lane]);
            const unsigned flags = (mask >> (t & 31)) & 3u;
            if (CheckRepair && lane == 0) sm.repairs[st] = flags;
            CUTE_UNROLL
            for (int i = 0; i < 2; ++i) {
                if (t + i < nt && (!CheckRepair || !(flags & (1u << i)))) {
                    auto& z = sm.in[2 * st + i];
                    lkq.init(slot[i].kd, PreparedRows, 64, 64);
                    lkq.load(z.kq.data(), 0);
                    lv.load(z.v.data(), bos + 16 * (t + i));
                    cp_async_tile<16, 16, 24, 32>(z.mqk, slot[i].mqk, 16, 16, lane);
                    cp_async_contiguous<32>(z.gt, slot[i].gt, 64 * sizeof(float), lane);
                }
            }
            cp_async_fence_all();
            kda_fence_block();
            sm.pipe.producer_commit(st);
        }
    }
    auto* output = static_cast<BF16*>(a.out);
    if (warp == Workers + 1) {
        for (int t = 0; t < nt; t += 2) {
            const int pair = t / 2, st = pair % 2;
            sm.output_pipe.consumer_wait(st, pair);
            // Both outputs occupy consecutive padded rows. Mask the final pair.
            for (int packet = lane; packet < 32 * Rows / 8; packet += 32) {
                const int row = packet / (Rows / 8), col = (packet % (Rows / 8)) * 8;
                const int64_t token = int64_t(bos) + int64_t(t) * 16 + row;
                if (token < eos) {
                    const int64_t off = token * a.heads * 128
                        + head * 128 + dv_cta + col;
                    *reinterpret_cast<uint4 *>(output + off) =
                        *reinterpret_cast<const uint4 *>(sm.output[st] + row * (Rows + 8) + col);
                }
            }
            kda_fence_block();
            sm.output_pipe.consumer_release(st);
        }
    }

    if (warp < Workers) {
        constexpr int OutputTile = 16 * (Rows + 8);
        for (int t = 0; t < nt; t += 2) {
            const int pair = t / 2, st = pair % 2;
            sm.output_pipe.producer_acquire(st, pair);
            sm.pipe.consumer_wait(st, pair);
            const unsigned flags = CheckRepair ? sm.repairs[st] : 0;
            AC r;
            // A complete safe pair carries the first two KD products across
            // the boundary in their original FP32 accumulation order.
            auto advance = [&](int i, auto send_tag, auto receive_tag) {
                constexpr bool send = decltype(send_tag)::value;
                constexpr bool receive = decltype(receive_tag)::value;
                auto& z = sm.in[2 * st + i];
                AC o;
                if (!receive) clear(r);
                clear(o);
                int const kqbase = __ppu_read_firstlane(unsigned(uintptr_t(z.kq.data()) / 16));
                CUTE_UNROLL
                for (int k = 0; k < 4; ++k) {
                    BF kb;
                    AF qa;
                    if (!receive || k >= 2)
                        TsmOps<PreparedRows, 64, 1>::load_b(&kb(0), kqbase, k, 0);
                    TsmOps<PreparedRows, 64, 1>::load_a(&qa(0), kqbase, k, 16);
                    if (!receive || k >= 2) cute::gemm(thr, state[k], kb, r);
                    cute::gemm(thr, qa, as_B(state[k]), o);
                }
                {
                    BF vt;
                    int const vb = __ppu_read_firstlane(unsigned(uintptr_t(z.v.data()) / 16));
                    TsmOps<16, 64, (Rows + 63) / 64>::load_bt(
                        &vt(0), vb, (dv_cta % 64) / 16 + worker, 0);
                    auto vv = as_A(vt);
                    CUTE_UNROLL
                    for (int j = 0; j < decltype(size(r))::value; ++j) {
                        r(j) = float(vv(j)) - r(j);
                    }
                }
                AF residual;
                narrow_into(residual, r);
                // Each lane's two output rows have the same two decay
                // pairs per panel. Prefetch once before KR, except on
                // the widest CTA where four MMA warps compete for registers.
                constexpr bool Early = Rows < 64;
                float2 decay[Early ? 4 : 1][2];
                auto load_decay = [&](int k) {
                    CUTE_UNROLL
                    for (int j = 0; j < 2; ++j) {
                        const auto c = frag_coord_mn(lane, 4 * j);
                        decay[Early ? k : 0][j] =
                            *reinterpret_cast<const float2*>(z.gt + k * 16 + c.n);
                    }
                };
                if constexpr (Early) {
                    CUTE_UNROLL
                    for (int k = 0; k < 4; ++k) load_decay(k);
                }
                BF kr[2];
                TsmOps<PreparedRows, 64, 1>::load_bt(&kr[0](0), kqbase, 0, KeyRows);
                Tensor m = padded_tile<16, 16>(z.mqk);
                AF ma = thr.partition_fragment_A(m);
                copy(AutoVectorizingCopy{}, thr.partition_A(m), ma);
                cute::gemm(thr, ma, as_B(residual), o);
                BF bridge;
                const int nextbase = send ? __ppu_read_firstlane(unsigned(
                    uintptr_t(sm.in[2 * st + 1].kq.data()) / 16)) : 0;
                if (send) clear(r);
                CUTE_UNROLL
                for (int k = 0; k < 4; ++k) {
                    if constexpr (!Early) load_decay(k);
                    if (k + 1 < 4)
                        TsmOps<48, 64, 1>::load_bt(&kr[(k + 1) & 1](0), kqbase, k + 1, KeyRows);
                    AC delta;
                    clear(delta);
                    cute::gemm(thr, residual, kr[k & 1], delta);
                    // Consume the preceding rounded panel while the current
                    // KR product is in flight. Keep just one future KD operand.
                    if (send && k > 0 && k <= 2)
                        cute::gemm(thr, state[k - 1], bridge, r);
                    if (send && k < 2)
                        TsmOps<PreparedRows, 64, 1>::load_b(&bridge(0), nextbase, k, 0);
                    if (k == 0) {
                        auto out = padded_tile<16, Rows>(sm.output[st] + i * OutputTile);
                        CUTE_UNROLL
                        for (int j = 0; j < decltype(size(o))::value / 2; ++j) {
                            FragCoord const c = frag_coord_mn(lane, 2 * j);
                            BF16 values[2] = {BF16(o(2 * j)), BF16(o(2 * j + 1))};
                            *reinterpret_cast<uint32_t *>(&out(c.m, warp * 16 + c.n)) =
                                *reinterpret_cast<const uint32_t *>(values);
                        }
                    }
                    auto words = cute::recast<uint32_t>(state[k]);
                    CUTE_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const float x = fmaf(master[k](2 * j), decay[Early ? k : 0][j / 2].x, delta(2 * j));
                        const float y = fmaf(master[k](2 * j + 1), decay[Early ? k : 0][j / 2].y, delta(2 * j + 1));
                        master[k](2 * j) = x;
                        master[k](2 * j + 1) = y;
                        const auto updated = PLA_FLOATS2BF162_RN(x, y);
                        const uint32_t word = *reinterpret_cast<const uint32_t *>(&updated);
                        words(j) = word;
                    }
                }
            };
            if (t + 1 < nt && flags == 0) {
                advance(0, std::true_type{}, std::false_type{});
                advance(1, std::false_type{}, std::true_type{});
            } else {
                // Restart each projection from the complete carry when a
                // repair intervenes or the pair has no successor.
                for (int i = 0; i < 2 && t + i < nt; ++i) {
                    if (flags & (1u << i)) {
                        repair_tile<Rows>(a, master, sm.output[st] + i * OutputTile,
                            bos + (t + i) * 16, eos, head, dv, worker, lane);
                        CUTE_UNROLL
                        for (int k = 0; k < 4; ++k) narrow_into(state[k], master[k]);
                    } else {
                        advance(i, std::false_type{}, std::false_type{});
                    }
                }
            }
            kda_fence_block();
            sm.output_pipe.producer_commit(st);
            sm.pipe.consumer_release(st);
        }
        if (published && output_slot >= 0 && output_slot < a.final_slots) {
            CUTE_UNROLL
            for (int k = 0; k < 4; ++k) {
                CUTE_UNROLL
                for (int j = 0; j < 8; j += 2) {
                    const auto c = frag_coord_mn(lane, j);
                    const int64_t off = ((int64_t(output_slot) * a.heads + head) * 128
                        + dv + c.m) * 64 + k * 16 + c.n;
                    *reinterpret_cast<float2*>(published + off) =
                        make_float2(master[k](j), master[k](j + 1));
                }
            }
        }
    }
    __syncthreads();
#endif
}
} // namespace flashkda::flash64
