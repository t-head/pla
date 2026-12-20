// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA.

#include "pla_sdk_builtins.h"
#include "prefill/flashkdapro/common/launch_api.h"
#include <type_traits>
#include <algorithm>
#define ACOMPUTE_VERSION 10500
#include "prefill/flashkdapro/common/tc02/memory.cuh"
#include "conditioned_repair.cuh"

namespace pla_c16_bf16 {
using namespace flashkda_paired;
using namespace flashkda;

// One input producer per CTA. A lone MMA warp can drain its own tile
// in one packet per lane, without an inter-warp output pipeline.
template <int Rows> constexpr int ScanWarps = Rows / 16 + 1 + int(Rows != 16);

template <int Rows> struct InitialStorage {
    alignas(128) BF16 data[Rows * 136];
};
template <int Rows, int Stages> struct OutputStorage {
    alignas(128) BF16 output[Stages][16 * (Rows + 8)];
    SyncOutPipeline<Stages, 32 * (Rows / 16), 32> output_pipe;
};
template <int Stages> struct OutputStorage<16, Stages> {
    alignas(128) BF16 output[Stages][16 * 24];
};

struct SliceV {
    alignas(128) BF16 values[16 * 24];
};

struct RawInput {
    alignas(128) BF16 inverse[16 * 24];
    alignas(128) float beta[16];
    int condition;
};
template <int Rows, int Stages> struct SharedStorage : OutputStorage<Rows, Stages> {
    struct CombinedInput {
        AiuTile<BF16, 48, 64, 2> kq;
        std::conditional_t<Rows == 16, SliceV, AiuTile<BF16, 16, 64, (Rows + 63) / 64>> v;
    };
    // Preserve the active raw FP32 stage layout and its 1 KiB TSM grouping.
    struct alignas(1024) Stage {
        CombinedInput input;
        alignas(128) BF16 mqk[16 * 24];
        alignas(128) float gt[128];
        RawInput raw;
    };
    static_assert(sizeof(InitialStorage<Rows>) <= sizeof(Stage) * Stages);
    union {
        Stage in[Stages];
        AiuTile<BF16, Rows, 64, 2> initial;
        InitialStorage<Rows> initial_linear;
    };
    AsyncInPipeline<Stages, 32, 32 * (Rows / 16)> pipe;
    int nonzero[ScanWarps<Rows>];
};

struct Arguments {
    BF16 const *v, *ws;
    BF16 *out;
    void const *initial;
    void *final;
    int32_t const *input_indices, *output_indices, *cu, *tile_prefix, *direct_requests;
    int tokens, heads, sequences, tiles;
    int64_t v_stride;
    bool fp32;
    float* boundaries = nullptr;
    int parts = 1;
    ConditionedArguments repair;
};

// A four-lane group owns two complete value rows of the live FP32 fragments.
// Repair only this C16 tile, then resume MMA without rounding the master state.
template <int Rows, class Fragment>
CUTE_DEVICE void repair_tile(Arguments const& a, Fragment (&master)[8],
    BF16 const* keys, BF16* output, int token_begin, int eos, int head, int dv,
    int worker, int lane) {
    const float a_exp = expf(a.repair.a_log[head]);
    for (int row = 0; row < min(16, eos - token_begin); ++row) {
        const int token = token_begin + row;
        float prediction[2] = {};
        CUTE_UNROLL
        for (int k = 0; k < 8; ++k) {
            float decay[4];
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int col = k * 16 + 2 * (lane & 3) + (j & 1) + 8 * (j / 2);
                float value = 0.f;
                if (lane < 4) value = conditioned::decay32(a.repair,
                    conditioned::activated_gate32(a.repair, token, head, col, a_exp));
                decay[j] = __shfl_sync(0xffffffff, value, lane & 3);
            }
            CUTE_UNROLL
            for (int j = 0; j < 8; ++j) {
                const auto c = frag_coord_mn(lane, j);
                master[k](j) *= decay[(j & 1) + 2 * (j / 4)];
                prediction[(j / 2) & 1] = fmaf(master[k](j),
                    float(keys[row * 128 + k * 16 + c.n]), prediction[(j / 2) & 1]);
            }
        }
        float delta[2];
        const float beta = conditioned::activated_beta32(a.repair, token, head);
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            float p = prediction[i];
            p += __shfl_xor_sync(0xffffffff, p, 1, 4);
            p += __shfl_xor_sync(0xffffffff, p, 2, 4);
            const float value = float(a.v[int64_t(token) * a.v_stride + head * 128
                + dv + lane / 4 + i * 8]);
            delta[i] = beta * (value - p);
        }
        float result[2] = {};
        CUTE_UNROLL
        for (int k = 0; k < 8; ++k) {
            CUTE_UNROLL
            for (int j = 0; j < 8; ++j) {
                const auto c = frag_coord_mn(lane, j);
                const int col = row * 128 + k * 16 + c.n;
                master[k](j) = fmaf(delta[(j / 2) & 1], float(keys[col]), master[k](j));
                result[(j / 2) & 1] = fmaf(master[k](j),
                    float(keys[16 * 128 + col]), result[(j / 2) & 1]);
            }
        }
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            float value = result[i];
            value += __shfl_xor_sync(0xffffffff, value, 1, 4);
            value += __shfl_xor_sync(0xffffffff, value, 2, 4);
            if ((lane & 3) == 0)
                output[row * (Rows + 8) + worker * 16 + lane / 4 + i * 8]
                    = BF16(value * float(a.repair.scale));
        }
    }
}

// Each MMA warp owns 16 value rows. State stays in A fragments; as_B() changes
// only the register view for Q @ S^T and O @ residual^T. One dedicated warp
// fills the next shared stages while the consumers advance the recurrence.
template <int Rows, int Stages> using RecurrenceStorage = SharedStorage<Rows, Stages>;

CUTE_DEVICE int serial_tile_base(const Arguments& a, int seq, int bos, int eos) {
    int tile_base = 0;
    if (a.tile_prefix) {
        tile_base = a.tile_prefix[seq];
    } else if (a.cu) {
        for (int i = 0; i < seq; ++i)
            tile_base += (a.cu[i + 1] - a.cu[i] + 15) / 16;
    } else {
        tile_base = seq * ((eos - bos + 15) / 16);
    }
    return tile_base;
}

// Each noninitial window computes a provisional FP32 carry from an
// overlapping prefix, starting from zero. No decay assumption is made.
constexpr int Overlap = 4;
CUTE_DEVICE int window_count(const Arguments& a, int nt) {
    return max(1, min(a.parts, nt / 16));
}

template <int Rows, int Stages, int PublicState = -1, bool Track = false,
          bool LocalRepair = false, bool DirectOutput = false, bool ShortFp32 = false, bool Window = false>
CUTE_DEVICE void recurrence_body(Arguments a, RecurrenceStorage<Rows, Stages>& sm, int seq, int value_slice,
                                 const TrackState* track = nullptr) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    using namespace cute;
    // Nonnegative PublicState is dispatched only when both public states
    // exist. Specialize their I/O while retaining the FP32 master.
    const bool public_state_fp32 = PublicState >= 0 ? bool(PublicState) : a.fp32;
    const bool has_initial = PublicState >= 0 || a.initial != nullptr;
    const bool has_final = PublicState >= 0 || a.final != nullptr;
    constexpr int Workers = Rows / 16;
    constexpr int Warps = ScanWarps<Rows>;
    constexpr bool SelfStore = Rows == 16;
    static_assert(!SelfStore || Stages >= 2);
    constexpr int KeyRows = 32;
    constexpr int PreparedRows = KeyRows + 16;
    static_assert(WS_OFF_KR_U == 32 * 128);
    int const tid = threadIdx.x;
    int const lane = tid % 32;
    int const warp = cutlass::canonical_warp_idx_sync();
    int const head = int(blockIdx.y);
    int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    int tile_base = serial_tile_base(a, seq, bos, eos);
    int input_slot = a.input_indices ? a.input_indices[seq] : seq;
    int output_slot = a.output_indices ? a.output_indices[seq] : seq;
    int nt = (eos - bos + 15) / 16;
    const int head_start = tile_base, head_tiles = nt;
    int overlap = 0;
    float* published = static_cast<float*>(a.final);
    if constexpr (Window) {
        const int part = int(blockIdx.z);
        const int count = window_count(a, nt);
        if (part >= count) return;
        if (count > 1) {
            // States at 2*p and 2*p+1 are the provisional input and actual
            // final state. Keep original indexed slots intact until verification.
            // Divide nt - Overlap evenly, then extend each span by Overlap.
            // Each window ends where the next finishes its warmup.
            const int width = (nt - Overlap) / count;
            const int extra = nt - Overlap - width * count;
            const int start = part * width + min(part, extra);
            nt = width + Overlap + int(part < extra);
            overlap = part ? Overlap : 0;
            if (part) input_slot = -1;
            if (part + 1 < count) eos = bos + (start + nt) * 16;
            bos += start * 16;
            tile_base += start;
            published = a.boundaries;
            output_slot = 2 * (seq * a.parts + part) + 1;
        }
    }
    const int track_boundary = Track ? conditioned::track_token(*track, seq, eos - bos) : -1;
    {
        if (nt == 0) {
            conditioned::copy_empty_values(a.repair, seq, head, value_slice * Rows,
                                           Rows, tid, 32 * Warps);
            return;
        }
        // The producer already normalized the tiny fragments once. Use the
        // same cached decay values as the public short-request path.
        if (eos > bos && eos - bos <= KDA_DIRECT_MAX_TOKENS) {
            const auto* prepared = reinterpret_cast<const conditioned::RepairToken*>(
                a.ws + (int64_t(head) * a.tiles + tile_base) * WS_SLOT_UNITS);
            for (int r = warp; r < Rows; r += Warps)
                conditioned::repair_cached_values<1, float>(
                    a.repair, seq, head, value_slice * Rows + r, lane, prepared);
            return;
        }
    }
    // K1 may leave factors unwritten on flagged tiles. Rebuild them locally
    // using normalized Q/K and continue from this CTA's FP32 master.
    static_assert(!Track && !DirectOutput && !ShortFp32);
    int const dv_cta = value_slice * Rows;
    // The masked MMA coordinate exposes the same legal worker range as
    // FlashKDA, without specializing any public tensor dimensions.
    int const worker = warp;
    int const dv = dv_cta + worker * 16;
    auto mma = make_tiled_mma(MMA_Atom<MmaBF16>{}, Layout<Shape<_1, _1, _1>>{},
                              Tile<_16, _16, _16>{});
    auto thr = mma.get_slice(lane);
    Tensor ref = make_tensor(make_smem_ptr(sm.in[0].mqk),
                             Layout<Shape<_16, _16>, Stride<Int<24>, _1>>{});
    using AF = decltype(thr.partition_fragment_A(ref));
    using BF = decltype(thr.partition_fragment_B(ref));
    using AC = decltype(thr.make_fragment_C(thr.partition_C(ref)));
    AF state[8];
    AC master[8];
    // Stage public states cooperatively before the input pipeline reuses the
    // same storage. Unaligned views keep the elementwise loading path.
    const bool staged_initial =
        has_initial && !public_state_fp32 && input_slot >= 0 && (reinterpret_cast<uintptr_t>(a.initial) & 127) == 0;
    const bool paired_fp32_initial = has_initial && public_state_fp32 && input_slot >= 0
        && (reinterpret_cast<uintptr_t>(a.initial) & 7) == 0;
    if (staged_initial) {
        if (warp == 0) {
            AiuTileLoader<BF16,Rows,64,2> loader;
            loader.init(static_cast<const BF16 *>(a.initial)
                +(int64_t(input_slot)*a.heads+head) * 128 * 128
                +int64_t(dv_cta)*128,Rows,128,128);
            loader.load(sm.initial.data(),0);
            cp_async_fence_all();
            cp_async_wait_all<0>();
        }
        __syncthreads();
        if (warp < Workers) {
            const int base=__ppu_read_firstlane(unsigned(uintptr_t(sm.initial.data())/16));
            CUTE_UNROLL
            for (int k = 0; k < 8; ++k)
                TsmOps<Rows,64,2>::load_a(&state[k](0),base,k,worker*16);
        }
    } else if (has_initial && !public_state_fp32 && input_slot >= 0 &&
               (reinterpret_cast<uintptr_t>(a.initial) & 15) == 0) {
        const int64_t base = (int64_t(input_slot) * a.heads + head) * 128 * 128
            + int64_t(dv_cta) * 128;
        for (int packet = tid; packet < Rows * 128 / 8; packet += 32 * Warps) {
            const int row = packet / 16, col = (packet % 16) * 8;
            const int64_t off = base + row * 128 + col;
            const uint4 values = *reinterpret_cast<const uint4 *>(
                static_cast<const BF16 *>(a.initial) + off);
            *reinterpret_cast<uint4 *>(sm.initial_linear.data + row * 136 + col) = values;
        }
        __syncthreads();
        if (warp < Workers) {
            auto matrix = make_tensor(make_smem_ptr(sm.initial_linear.data),
                Layout<Shape<Int<Rows>, _128>, Stride<Int<136>, _1>>{});
            CUTE_UNROLL
            for (int k = 0; k < 8; ++k) {
                auto tile = local_tile(matrix, Shape<_16, _16>{}, make_coord(warp, k));
                copy(AutoVectorizingCopy{}, thr.partition_A(tile), state[k]);
            }
        }
    } else {
        if (warp < Workers && paired_fp32_initial) {
            // A/C fragment value pairs occupy adjacent columns. Load aligned
            // public FP32 pairs directly and retain the same BF16 rounding.
            CUTE_UNROLL
            for (int k = 0; k < 8; ++k) {
                CUTE_UNROLL
                for (int j = 0; j < decltype(size(state[0]))::value / 2; ++j) {
                    const auto c = frag_coord_mn(lane, 2 * j);
                    const int64_t off =
                        (int64_t(input_slot) * a.heads + head) * 128 * 128 + int64_t(dv + c.m) * 128 + k * 16 + c.n;
                    const float2 value = *reinterpret_cast<const float2*>(static_cast<const float*>(a.initial) + off);
                    master[k](2 * j) = value.x;
                    master[k](2 * j + 1) = value.y;
                    const auto packed = PLA_FLOATS2BF162_RN(value.x, value.y);
                    *reinterpret_cast<uint32_t*>(&state[k](2 * j)) = *reinterpret_cast<const uint32_t*>(&packed);
                }
            }
        } else {
            if (warp < Workers) {
                CUTE_UNROLL
                for (int k = 0; k < 8; ++k) {
                    CUTE_UNROLL
                    for (int j = 0; j < decltype(size(state[0]))::value; ++j) {
                        FragCoord const c = frag_coord_mn(lane, j);
                        int64_t const off =
                            (int64_t(input_slot) * a.heads + head) * 128 * 128 + int64_t(dv + c.m) * 128 + k * 16 + c.n;
                        float x = 0.f;
                        if (has_initial && input_slot >= 0) {
                            x = public_state_fp32 ? static_cast<float const*>(a.initial)[off]
                                                  : float(static_cast<BF16 const*>(a.initial)[off]);
                        }
                        state[k](j) = BF16(x);
                    }
                }
            }
        }
    }
    {
        if (warp < Workers && !paired_fp32_initial) {
            CUTE_UNROLL
            for (int k = 0; k < 8; ++k) {
                CUTE_UNROLL
                for (int j = 0; j < decltype(size(state[0]))::value; ++j) {
                    const auto c = frag_coord_mn(lane, j);
                    const int64_t off = (int64_t(input_slot) * a.heads + head) * 128 * 128
                        + int64_t(dv + c.m) * 128 + k * 16 + c.n;
                    master[k](j) = has_initial && public_state_fp32 && input_slot >= 0
                        ? static_cast<const float*>(a.initial)[off] : float(state[k](j));
                }
            }
        }
    }
    sm.pipe.init(tid);
    __syncthreads();
    if (warp == Workers) {
        AiuTileLoader<BF16, PreparedRows, 64, 2> lkq;
        AiuTileLoader<BF16, 16, 64, (Rows + 63) / 64> lv;
        if constexpr (!SelfStore)
            lv.init(a.v + head * 128 + (dv_cta / 64) * 64, eos, 128 - (dv_cta / 64) * 64,
                    a.v_stride);
        unsigned mask = 0;
        int protect = -1;
        for (int t = 0; t < nt; ++t) {
            int const st = t % Stages;
            sm.pipe.producer_acquire(st, t);
            auto &z = sm.in[st];
            BF16 const *slot = a.ws + (int64_t(head) * a.tiles + tile_base + t) * WS_SLOT_UNITS;
            // Stripe metadata fetches across lanes. All lanes consume the
            // same ballot before the stage is published to the MMA warps.
            if (LocalRepair && (t & 31) == 0) {
                int flags = 0;
                if (lane < nt - t) {
                    const BF16* f = slot + lane * WS_SLOT_UNITS + WS_OFF_CONDITION_U;
                    flags = *reinterpret_cast<const int32_t*>(f);
                }
                mask = __ballot_sync(0xffffffff, flags & 1);
                if constexpr (LocalRepair) {
                    // A marked tile can be before or after the projection,
                    // even in another window. Check the live, unsplit head
                    // at most once per producer warp and only on weak decay.
                    const unsigned weak = __ballot_sync(0xffffffff, flags & 4);
                    if (weak && protect < 0) {
                        bool mandatory = false;
                        for (int i = lane; i < head_tiles; i += 32) {
                            const BF16* f = a.ws + (int64_t(head) * a.tiles + head_start + i)
                                * WS_SLOT_UNITS + WS_OFF_CONDITION_U;
                            mandatory |= (*reinterpret_cast<const int32_t*>(f) & 1) != 0;
                        }
                        protect = int(__any_sync(0xffffffff, mandatory));
                    }
                    if (protect == 1) mask |= weak;
                }
            }
            const bool local_repair = (mask >> (t & 31)) & 1u;
            if (LocalRepair && lane == 0) z.raw.condition = int(local_repair);
            if (local_repair) {
                if constexpr (LocalRepair && !Track) {
                    // Ordinary K1 may leave selected transforms unwritten.
                    // Reuse the snapshot preparer's normalization primitives
                    // directly in this stage, without a separate launch.
                    for (int row = lane / 16; row < 16; row += 2) {
                        const int token = min(bos + t * 16 + row, eos - 1);
                        float qnorm, knorm;
                        conditioned::repair_norm(a.repair, token, head, lane, qnorm, knorm);
                        CUTE_UNROLL
                        for (int j = 0; j < 8; ++j) {
                            const int col = (lane & 15) * 8 + j;
                            z.input.kq.data()[row * 128 + col] = conditioned::repair_component(
                                float(static_cast<const BF16*>(a.repair.k)[
                                    conditioned::input_activation(a.repair.k_stride, token, head, col)]),
                                knorm, a.repair.fla_normalization);
                            z.input.kq.data()[(row + 16) * 128 + col] = conditioned::repair_component(
                                float(static_cast<const BF16*>(a.repair.q)[
                                    conditioned::input_activation(a.repair.q_stride, token, head, col)]),
                                qnorm, a.repair.fla_normalization);
                        }
                    }
                } else {
                    cp_async_contiguous<32>(z.input.kq.data(), slot, 32 * 128 * sizeof(BF16), lane);
                }
            } else {
                lkq.init(slot, PreparedRows, 128, 128);
                lkq.load(z.input.kq.data(), 0);
            }
            if constexpr (SelfStore) {
                // Load just this warp's 16 columns, including on the last
                // packed tile. Repair reads its own V directly.
                if (!local_repair) {
                    const int first = bos + 16 * t;
                    cp_async_tile<16, 16, 24, 32, false>(z.input.v.values,
                        a.v + int64_t(first) * a.v_stride + head * 128 + dv_cta,
                        a.v_stride, min(16, eos - first), lane);
                }
            } else {
                lv.load(z.input.v.data(), bos + 16 * t);
            }
            { cp_async_tile<16, 16, 24, 32>(z.mqk, slot + WS_OFF_MQK_U, 16, 16, lane); }
            cp_async_contiguous<32>(z.gt, slot + WS_OFF_GT_U, 128 * sizeof(float), lane);
            {
                cp_async_tile<16, 16, 24, 32>(z.raw.inverse, slot + WS_OFF_INV_U, 16, 16, lane);
                cp_async_contiguous<32>(z.raw.beta, slot + WS_OFF_BETA_U, 16 * sizeof(float), lane);
            }
            cp_async_fence_all();
            kda_fence_block();
            sm.pipe.producer_commit(st);
        }
    }
    if constexpr (!SelfStore) {
        if (!DirectOutput && warp == Workers + 1) {
            for (int t = 0; t < nt; ++t) {
                const int st = t % Stages;
                sm.output_pipe.consumer_wait(st, t);
                // Aggregate the MMA fragments into aligned 16-byte stores.
                // Tail rows remain masked in the public output tensor.
                for (int packet = lane; packet < 16 * Rows / 8; packet += 32) {
                    const int row = packet / (Rows / 8), col = (packet % (Rows / 8)) * 8;
                    const int64_t token = int64_t(bos) + int64_t(t) * 16 + row;
                    if (t >= overlap && token < eos) {
                        const int64_t off = token * a.heads * 128
                            + head * 128 + dv_cta + col;
                        *reinterpret_cast<uint4 *>(a.out + off) =
                            *reinterpret_cast<const uint4 *>(sm.output[st] + row * (Rows + 8) + col);
                    }
                }
                kda_fence_block();
                sm.output_pipe.consumer_release(st);
            }
        }
    }
    if (warp < Workers) {
        // Hoist the generic head stride and fragment coordinates out of the
        // recurrence. Keep an integer offset so masked tail rows never form
        // an out-of-bounds pointer, even when they issue no store.
        const int64_t output_stride = int64_t(a.heads) * 128;
        for (int t = 0; t < nt; ++t) {
            int const st = t % Stages;
            if constexpr (!SelfStore && !DirectOutput) sm.output_pipe.producer_acquire(st, t);
            sm.pipe.consumer_wait(st, t);
            auto &z = sm.in[st];
            bool local_repair = false;
            if constexpr (Track || LocalRepair) local_repair = z.raw.condition != 0;
            if (local_repair) {
                if constexpr (Track || LocalRepair) {
                    repair_tile<Rows>(a, master, z.input.kq.data(), sm.output[st],
                        bos + t * 16, eos, head, dv, worker, lane);
                    CUTE_UNROLL
                    for (int k = 0; k < 8; ++k) narrow_into(state[k], master[k]);
                }
            } else {
                AC r, o;
                clear(r);
                clear(o);
                int const kqbase = __ppu_read_firstlane(unsigned(uintptr_t(z.input.kq.data()) / 16));
                constexpr int Elements = decltype(size(r))::value;
                BF16 slice_v[Elements];
                CUTE_UNROLL
                for (int k = 0; k < 8; ++k) {
                    // Queue both independent operands before consuming either.
                    // Accumulate the two projections in their original order.
                    BF kb;
                    AF qa;
                    TsmOps<PreparedRows, 64, 2>::load_b(&kb(0), kqbase, k, 0);
                    TsmOps<PreparedRows, 64, 2>::load_a(&qa(0), kqbase, k, 16);
                    if constexpr (SelfStore) {
                        // Issue the compact V reads alongside the last K/Q
                        // loads, before either projection consumes its operand.
                        if (k == 7) {
                            CUTE_UNROLL
                            for (int j = 0; j < Elements; ++j) {
                                const auto c = frag_coord_mn(lane, j);
                                slice_v[j] = z.input.v.values[c.n * 24 + c.m];
                            }
                        }
                    }
                    cute::gemm(thr, state[k], kb, r);
                    cute::gemm(thr, qa, as_B(state[k]), o);
                }
                if constexpr (SelfStore) {
                    // Each group of four covers the same two tokens in two
                    // value rows. Reuse their FP32 betas in fragment order.
                    static_assert(Elements == 8);
                    CUTE_UNROLL
                    for (int base = 0; base < Elements; base += 4) {
                        const float beta[2] = {z.raw.beta[frag_coord_mn(lane, base).n],
                                               z.raw.beta[frag_coord_mn(lane, base + 1).n]};
                        CUTE_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            r(base + i) = float(slice_v[base + i]) - r(base + i);
                            r(base + i) *= beta[i & 1];
                        }
                    }
                } else {
                    BF vt;
                    int const vb = __ppu_read_firstlane(unsigned(uintptr_t(z.input.v.data()) / 16));
                    TsmOps<16, 64, (Rows + 63) / 64>::load_bt(
                        &vt(0), vb, (dv_cta % 64) / 16 + worker, 0);
                    auto vv = as_A(vt);
                    CUTE_UNROLL
                    for (int j = 0; j < decltype(size(r))::value; ++j) {
                        r(j) = float(vv(j)) - r(j);
                        r(j) *= z.raw.beta[frag_coord_mn(lane, j).n];
                    }
                }
                AF residual;
                narrow_into(residual, r);
                {
                    // R[DV,Tin] @ INV[Tout,Tin]^T -> U[DV,Tout].
                    Tensor inverse = make_tensor(make_smem_ptr(z.raw.inverse),
                        Layout<Shape<_16, _16>, Stride<Int<24>, _1>>{});
                    BF inverse_b = thr.partition_fragment_B(inverse);
                    copy(AutoVectorizingCopy{}, thr.partition_B(inverse), inverse_b);
                    AC update;
                    clear(update);
                    cute::gemm(thr, residual, inverse_b, update);
                    narrow_into(residual, update);
                }
                // KR is independent of the output projection. Start its first
                // load here and keep one fragment ahead of the state update.
                constexpr bool PrefetchKR = !(Window && Rows == 32);
                BF kr[2];
                if constexpr (PrefetchKR)
                    TsmOps<PreparedRows, 64, 2>::load_bt(&kr[0](0), kqbase, 0, KeyRows);
                {
                    Tensor m = make_tensor(make_smem_ptr(z.mqk),
                        Layout<Shape<_16, _16>, Stride<Int<24>, _1>>{});
                    AF ma = thr.partition_fragment_A(m);
                    copy(AutoVectorizingCopy{}, thr.partition_A(m), ma);
                    cute::gemm(thr, ma, as_B(residual), o);
                    CUTE_UNROLL
                    for (int j = 0; j < decltype(size(o))::value / 2; ++j) {
                        FragCoord const c = frag_coord_mn(lane, 2 * j);
                        BF16 pair[2] = {BF16(o(2 * j)), BF16(o(2 * j + 1))};
                        if constexpr (DirectOutput) {
                            const int64_t token = int64_t(bos) + int64_t(t) * 16 + c.m;
                            if (token < eos) {
                                const int64_t off = token * output_stride + head * 128 + dv + c.n;
                                *reinterpret_cast<uint32_t *>(a.out + off) =
                                    *reinterpret_cast<const uint32_t *>(pair);
                            }
                        } else {
                            *reinterpret_cast<uint32_t *>(sm.output[st]
                                + c.m * (Rows + 8) + warp * 16 + c.n) =
                                *reinterpret_cast<const uint32_t *>(pair);
                        }
                    }
                }
                CUTE_UNROLL
                for (int k = 0; k < 8; ++k) {
                    // C fragments use adjacent, even-aligned column pairs
                    // (also used for public float2 state I/O). Queue the
                    // stage-local decay reads before computing this delta.
                    constexpr bool PairDecay = Rows == 64 && !Window;
                    float2 decay[Elements / 2];
                    if constexpr (PairDecay) {
                        CUTE_UNROLL
                        for (int j = 0; j < Elements / 2; ++j) {
                            const auto c = frag_coord_mn(lane, 2 * j);
                            decay[j] = *reinterpret_cast<const float2*>(z.gt + k * 16 + c.n);
                        }
                    }
                    AC delta;
                    if constexpr (PrefetchKR) {
                        if (k + 1 < 8)
                            TsmOps<PreparedRows, 64, 2>::load_bt(
                                &kr[(k + 1) & 1](0), kqbase, k + 1, KeyRows);
                        clear(delta);
                        cute::gemm(thr, residual, kr[k & 1], delta);
                    } else {
                        BF w;
                        TsmOps<PreparedRows, 64, 2>::load_bt(&w(0), kqbase, k, KeyRows);
                        clear(delta);
                        cute::gemm(thr, residual, w, delta);
                    }
                    // Keep each already-rounded BF16 pair in one register word.
                    // Decay, FMA accumulation and rounding remain FP32/BF16 as
                    // before; checkpoints consume the same word without another
                    // walk over all eight live state fragments.
                    auto words = cute::recast<uint32_t>(state[k]);
                    CUTE_UNROLL
                    for (int j = 0; j < decltype(size(delta))::value / 2; ++j) {
                        const auto c = frag_coord_mn(lane, 2 * j);
                        float x, y;
                        {
                            const float gx = PairDecay ? decay[j].x : z.gt[k * 16 + c.n];
                            const float gy = PairDecay ? decay[j].y : z.gt[k * 16 + c.n + 1];
                            x = fmaf(master[k](2 * j), gx, delta(2 * j));
                            y = fmaf(master[k](2 * j + 1), gy, delta(2 * j + 1));
                            master[k](2 * j) = x;
                            master[k](2 * j + 1) = y;
                        }
                        const auto updated = PLA_FLOATS2BF162_RN(x, y);
                        const uint32_t word = *reinterpret_cast<const uint32_t *>(&updated);
                        words(j) = word;
                    }

                }
            }
            if constexpr (Window) {
                if (t + 1 == overlap) {
                    CUTE_UNROLL
                    for (int k = 0; k < 8; ++k) {
                        CUTE_UNROLL
                        for (int j = 0; j < decltype(size(state[0]))::value; j += 2) {
                            const auto c = frag_coord_mn(lane, j);
                            const int64_t off = ((int64_t(output_slot - 1) * a.heads + head) * 128
                                + dv + c.m) * 128 + k * 16 + c.n;
                            *reinterpret_cast<float2*>(published + off) =
                                make_float2(master[k](j), master[k](j + 1));
                        }
                    }
                }
            }
            if constexpr (SelfStore) {
                // Both repair and MMA wrote the same padded tile. Publish only
                // after the state update. The next stage's warp sync also
                // orders all reads before this buffer can be reused.
                __syncwarp();
                const int row = lane / 2, col = (lane & 1) * 8;
                const int64_t token = int64_t(bos) + int64_t(t) * 16 + row;
                if (t >= overlap && token < eos) {
                    const int64_t off = token * output_stride + head * 128 + dv_cta + col;
                    *reinterpret_cast<uint4*>(a.out + off) =
                        *reinterpret_cast<const uint4*>(sm.output[st] + row * 24 + col);
                }
            } else if constexpr (!DirectOutput) {
                kda_fence_block();
                sm.output_pipe.producer_commit(st);
            }
            // Every consumer must release its stage.
            sm.pipe.consumer_release(st);
        }
        if (has_final && output_slot >= 0) {
            CUTE_UNROLL
            for (int k = 0; k < 8; ++k) {
                CUTE_UNROLL
                for (int j = 0; j < decltype(size(state[0]))::value / 2; ++j) {
                    FragCoord const c = frag_coord_mn(lane, 2 * j);
                    int64_t const off = (int64_t(output_slot) * a.heads + head) * 128 * 128
                        + int64_t(dv + c.m) * 128 + k * 16 + c.n;
                    BF16 pair[2] = {state[k](2 * j), state[k](2 * j + 1)};
                    if (public_state_fp32) {
                        *reinterpret_cast<float2*>(published + off) =
                            make_float2(master[k](2 * j), master[k](2 * j + 1));
                    } else {
                        *reinterpret_cast<uint32_t *>(static_cast<BF16 *>(a.final) + off) =
                            *reinterpret_cast<uint32_t const *>(pair);
                    }
                }
            }
        }
    }
    __syncthreads();
#endif
}

} // namespace pla_c16_bf16
