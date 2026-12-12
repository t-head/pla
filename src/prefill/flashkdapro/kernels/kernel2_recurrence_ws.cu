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
#include "conditioned_mma.cuh"

namespace flashkda_bf16 {
using namespace flashkda_paired;
using namespace flashkda;

template <int Rows> struct InitialStorage {
    alignas(128) BF16 data[Rows * 136];
};
template <int Rows, int Stages> struct OutputStorage {
    alignas(128) BF16 output[Stages][16 * (Rows + 8)];
    SyncOutPipeline<Stages, 32 * (Rows / 16), 32> output_pipe;
};

struct RawInput {
    alignas(128) BF16 inverse[16 * 24];
    alignas(128) float beta[16];
    int condition;
};
template <int Rows, int Stages, bool PreswizzledKr = false> struct SharedStorage : OutputStorage<Rows, Stages> {
    struct CombinedInput {
        AiuTile<BF16, PreswizzledKr ? 32 : 48, 64, 2> kq;
        alignas(128) BF16 kr[PreswizzledKr ? 16 * 128 : 1];
        AiuTile<BF16, 16, 64, (Rows + 63) / 64> v;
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
    int nonzero[Rows / 16 + 2];
};

struct Arguments {
    BF16 const *v, *ws;
    BF16 *out;
    void const *initial;
    float const *initial_snapshot = nullptr;
    void *final;
    int32_t const *input_indices, *output_indices, *cu, *tile_prefix, *direct_requests;
    int tokens, heads, sequences, tiles;
    int64_t v_stride;
    bool fp32;
    int32_t* repair_flags = nullptr;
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

template <bool Compact = false, bool CompactRagged = false>
__global__ void prepare_mma_repair(ConditionedArguments a, BF16* workspace,
    int tiles, int32_t* flags) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int head = blockIdx.y;
    __shared__ float lower[4][256];
    __shared__ __align__(16) BF16 key[4][16 * 136];
    auto prepare_tile = [&](int tile, int base, int begin, int end) {
        auto* slot = workspace + (int64_t(head) * tiles + tile) * WS_SLOT_UNITS;
        auto gram = cute::make_tensor<float>(cute::Shape<cute::_8>{});
        conditioned::prepare_mma_repair_tile(a, slot, begin + (tile - base) * 16,
                                             end, head, lane, lower[warp], gram, key[warp]);
    };
    if constexpr (CompactRagged) {
        if (a.cu[0] != 0) return;
        const int step = int(gridDim.x) * 4;
        int tile = blockIdx.x * 4 + warp;
        int base = 0;
        // Each warp keeps its original strided tile ownership. Walk the
        // request offsets once and skip spans with no dense MMA repair.
        for (int seq = 0; seq < a.sequences && tile < tiles; ++seq) {
            const int begin = a.cu[seq], end = a.cu[seq + 1];
            if (begin < 0 || end < begin || end > a.tokens) return;
            const int next = base + (end - begin + 15) / 16;
            if (tile < next) {
                if (conditioned::mma_repair_selected(a, flags, seq, head)) {
                    for (; tile < next && tile < tiles; tile += step)
                        prepare_tile(tile, base, begin, end);
                } else {
                    tile += (1 + (next - 1 - tile) / step) * step;
                }
            }
            base = next;
        }
        return;
    }
    if (a.sequences == 1 && !conditioned::mma_repair_selected(a, flags, 0, head)) return;
    for (int tile = blockIdx.x * 4 + warp; tile < tiles;
         tile += Compact ? int(gridDim.x) * 4 : tiles) {
    int seq = 0, base = 0, begin = 0, end = 0;
    if (a.cu && a.sequences >= 64) {
        if (a.cu[0] != 0) return;
        const auto* prefix = reinterpret_cast<const int*>(workspace + int64_t(a.heads) * tiles * WS_SLOT_UNITS);
        if (tile >= prefix[a.sequences]) return;
        int hi = a.sequences;
        while (seq + 1 < hi) {
            const int mid = (seq + hi) / 2;
            if (prefix[mid] <= tile) seq = mid;
            else hi = mid;
        }
        base = prefix[seq]; begin = a.cu[seq]; end = a.cu[seq + 1];
    } else {
        if (a.cu && a.cu[0] != 0) return;
        for (; seq < a.sequences; ++seq) {
            begin = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
            end = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
            if (begin < 0 || end < begin || end > a.tokens) return;
            const int count = (end - begin + 15) / 16;
            if (tile < base + count) break;
            base += count;
        }
        if (seq == a.sequences) return;
    }
    if (begin < 0 || end > a.tokens || end - begin <= KDA_DIRECT_MAX_TOKENS
            || !conditioned::mma_repair_selected(a, flags, seq, head)) {
        if constexpr (!Compact) return;
        else continue;
    }
    // Selected heads use one FP32 recurrence throughout, avoiding a second
    // resident BF16 image and its register pressure between repaired tiles.
    prepare_tile(tile, base, begin, end);
    if constexpr (!Compact) break;
    }
#endif
}

// Each MMA warp owns 16 value rows. State stays in A fragments; as_B() changes
// only the register view for Q @ S^T and O @ residual^T. One dedicated warp
// fills the next shared stages while the consumers advance the recurrence.
template <int Rows, int Stages, bool PreswizzledKr = false>
using RecurrenceStorage = SharedStorage<Rows, Stages, PreswizzledKr>;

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

template <int Rows, int Stages, int PublicState = -1, bool Track = false,
          bool LocalRepair = false, bool DirectOutput = false, bool ShortFp32 = false,
          bool PreswizzledKr = false>
CUTE_DEVICE void recurrence_body(Arguments a, RecurrenceStorage<Rows, Stages, PreswizzledKr>& sm, int seq, int value_slice,
                                 const TrackState* track = nullptr) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    using namespace cute;
    // Nonnegative PublicState is dispatched only when both public states
    // exist. Specialize their I/O while retaining the FP32 master.
    const bool public_state_fp32 = PublicState >= 0 ? bool(PublicState) : a.fp32;
    const bool has_initial = PublicState >= 0 || a.initial != nullptr;
    const bool has_final = PublicState >= 0 || a.final != nullptr;
    constexpr int Workers = Rows / 16;
    constexpr int KeyRows = 32;
    constexpr int PreparedRows = PreswizzledKr ? KeyRows : (KeyRows + 16);
    static_assert(WS_OFF_KR_U == 32 * 128);
    int const tid = threadIdx.x;
    int const lane = tid % 32;
    int const warp = cutlass::canonical_warp_idx_sync();
    int const head = int(blockIdx.y);
    const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    const int tile_base = serial_tile_base(a, seq, bos, eos);
    const int input_slot = a.input_indices ? a.input_indices[seq] : seq;
    const int output_slot = a.output_indices ? a.output_indices[seq] : seq;
    int const nt = (eos - bos + 15) / 16;
    const int track_boundary = Track ? conditioned::track_token(*track, seq, eos - bos) : -1;
    {
        if (nt == 0) {
            conditioned::copy_empty_values(a.repair, seq, head, value_slice * Rows,
                                           Rows, tid, 32 * (Workers + 2));
            return;
        }
        // A short CTA needs only a Boolean decision. Each warp votes over
        // the same live tile flags, so all warps agree without a CTA reduction.
        static_assert(!ShortFp32 || (PublicState == 1 && !Track && !LocalRepair));
        if constexpr (!LocalRepair) {
            // Each CTA independently classifies its complete request. The loop
            // also handles mutable device offsets that outgrow the host hint.
            bool selected = Track && eos - bos <= KDA_DIRECT_MAX_TOKENS;
            int risky_tiles = 0;
            const bool warp_classify = ShortFp32 && !a.repair.defer_repair &&
                nt <= 8 && bos >= 0 && eos >= bos && eos <= a.tokens;
            if (warp_classify) {
                bool risky = false;
                if (lane < nt) {
                    const int64_t record = int64_t(head) * a.tiles + tile_base + lane;
                    const int pending = *reinterpret_cast<const int32_t*>(
                        a.ws + record * WS_SLOT_UNITS + WS_OFF_CONDITION_U);
                    risky = (pending & 1) != 0;
                }
                selected = __any_sync(0xffffffff, risky);
            } else {
                if constexpr (Track)
                    if (a.repair_flags) selected |= a.repair_flags[seq * a.heads + head] != 0;
                for (int tile = warp; tile < nt && !(Track && a.repair_flags) && !(Track && eos - bos <= KDA_DIRECT_MAX_TOKENS);
                     tile += Workers + 2) {
                    const int64_t record = int64_t(head) * a.tiles + tile_base + tile;
                    const int pending = *reinterpret_cast<const int32_t*>(a.ws + record * WS_SLOT_UNITS + WS_OFF_CONDITION_U);
                    // The serial producer resolves the identical structural test
                    // before its normalized key tile is overwritten. Read one bit
                    // here instead of repeating the predicate in every value CTA.
                    selected |= (pending & 1) != 0;
                    if constexpr (!Track) risky_tiles += (pending & 1) != 0;
                }
                if (lane == 0) {
                    if constexpr (Track) sm.nonzero[warp] = int(selected);
                    else sm.nonzero[warp] = a.repair.defer_repair ? risky_tiles : int(selected);
                }
                __syncthreads();
                if constexpr (Track) {
                    for (int i = 0; i < Workers + 2; ++i) selected |= sm.nonzero[i] != 0;
                } else {
                    risky_tiles = 0;
                    for (int i = 0; i < Workers + 2; ++i) {
                        selected |= sm.nonzero[i] != 0;
                        risky_tiles += sm.nonzero[i];
                    }
                    if (a.repair.defer_repair) {
                        if (tid == 0 && value_slice == 0)
                            a.repair.repair_counts[seq * a.heads + head] = risky_tiles;
                        if (conditioned::dense_mma_repair(int64_t(eos) - bos, risky_tiles)) return;
                    }
                }
            }
            if (selected && !(Track && eos - bos > KDA_DIRECT_MAX_TOKENS)) {
                // The ordinary classifier publishes counts before the shared
                // local kernel runs, without another classification launch.
                if constexpr (!Track)
                    if (a.repair.defer_repair) return;
                // Valid mandatory short repairs are handled by recurrence() from
                // the producer's prepared tokens. Other selected requests retain
                // the same standalone precision arithmetic, without a second cache.
                const int first_row = value_slice * Rows;
                for (int row = first_row + warp; row < first_row + Rows; row += Workers + 2)
                    conditioned::repair_value<float, Track>(a.repair, seq, head, row, lane, nullptr, track);
                return;
            }
        }
    }
    if (nt == 0) return;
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
    const bool staged_initial = !a.initial_snapshot &&
        has_initial && !public_state_fp32 && input_slot >= 0 && (reinterpret_cast<uintptr_t>(a.initial) & 127) == 0;
    const bool paired_fp32_initial = !a.initial_snapshot && has_initial && public_state_fp32 && input_slot >= 0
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
    } else if (!a.initial_snapshot && has_initial && !public_state_fp32 && input_slot >= 0 &&
               (reinterpret_cast<uintptr_t>(a.initial) & 15) == 0) {
        const int64_t base = (int64_t(input_slot) * a.heads + head) * 128 * 128
            + int64_t(dv_cta) * 128;
        for (int packet = tid; packet < Rows * 128 / 8; packet += 32 * (Workers + 2)) {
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
                    if constexpr (ShortFp32) {
                        master[k](2 * j) = value.x;
                        master[k](2 * j + 1) = value.y;
                    }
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
                        if (a.initial_snapshot) {
                            const int64_t snap_off = (int64_t(seq) * a.heads + head) * 128 * 128
                                + int64_t(dv + c.m) * 128 + k * 16 + c.n;
                            x = a.initial_snapshot[snap_off];
                        } else if (has_initial && input_slot >= 0) {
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
        if (warp < Workers && !(ShortFp32 && paired_fp32_initial)) {
            CUTE_UNROLL
            for (int k = 0; k < 8; ++k) {
                CUTE_UNROLL
                for (int j = 0; j < decltype(size(state[0]))::value; ++j) {
                    const auto c = frag_coord_mn(lane, j);
                    const int64_t off = (int64_t(input_slot) * a.heads + head) * 128 * 128
                        + int64_t(dv + c.m) * 128 + k * 16 + c.n;
                    if (a.initial_snapshot) {
                        const int64_t snap_off = (int64_t(seq) * a.heads + head) * 128 * 128
                            + int64_t(dv + c.m) * 128 + k * 16 + c.n;
                        master[k](j) = a.initial_snapshot[snap_off];
                    } else {
                        master[k](j) = has_initial && public_state_fp32 && input_slot >= 0
                            ? static_cast<const float*>(a.initial)[off] : float(state[k](j));
                    }
                }
            }
        }
    }
    sm.pipe.init(tid);
    __syncthreads();
    if (warp == Workers) {
        AiuTileLoader<BF16, PreparedRows, 64, 2> lkq;
        AiuTileLoader<BF16, 16, 64, (Rows + 63) / 64> lv;
        lv.init(a.v + head * 128 + (dv_cta / 64) * 64, eos, 128 - (dv_cta / 64) * 64,
                a.v_stride);
        for (int t = 0; t < nt; ++t) {
            int const st = t % Stages;
            sm.pipe.producer_acquire(st, t);
            auto &z = sm.in[st];
            BF16 const *slot = a.ws + (int64_t(head) * a.tiles + tile_base + t) * WS_SLOT_UNITS;
            bool local_repair = false;
            if constexpr (Track || LocalRepair) {
                local_repair = (*reinterpret_cast<const int32_t*>(slot + WS_OFF_CONDITION_U) & 1) != 0;
                if (lane == 0) z.raw.condition = int(local_repair);
            }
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
                if constexpr (PreswizzledKr)
                    cp_async_contiguous<32>(z.input.kr, slot + WS_OFF_KR_U, 16 * 128 * sizeof(BF16), lane);
            }
            { lv.load(z.input.v.data(), bos + 16 * t); }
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
    {
        if (!DirectOutput && warp == Workers + 1) {
            for (int t = 0; t < nt; ++t) {
                const int st = t % Stages;
                sm.output_pipe.consumer_wait(st, t);
                // Aggregate the MMA fragments into aligned 16-byte stores.
                // Tail rows remain masked in the public output tensor.
                for (int packet = lane; packet < 16 * Rows / 8; packet += 32) {
                    const int row = packet / (Rows / 8), col = (packet % (Rows / 8)) * 8;
                    const int64_t token = int64_t(bos) + int64_t(t) * 16 + row;
                    if (token < eos) {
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
        int64_t output_offset = 0;
        for (int t = 0; t < nt; ++t) {
            int const st = t % Stages;
            if constexpr (!DirectOutput) sm.output_pipe.producer_acquire(st, t);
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
                int wbase = 0;
                CUTE_UNROLL
                for (int k = 0; k < 8; ++k) {
                    BF kb;
                    TsmOps<PreparedRows, 64, 2>::load_b(&kb(0), kqbase, k, 0);
                    cute::gemm(thr, state[k], kb, r);
                    {
                        AF qa;
                        TsmOps<PreparedRows, 64, 2>::load_a(&qa(0), kqbase, k, 16);
                        cute::gemm(thr, qa, as_B(state[k]), o);
                    }
                }
                BF vt;
                {
                    int const vb = __ppu_read_firstlane(unsigned(uintptr_t(z.input.v.data()) / 16));
                    TsmOps<16, 64, (Rows + 63) / 64>::load_bt(
                        &vt(0), vb, (dv_cta % 64) / 16 + worker, 0);
                }
                auto vv = as_A(vt);
                CUTE_UNROLL
                for (int j = 0; j < decltype(size(r))::value; ++j) {
                    r(j) = float(vv(j)) - r(j);
                    { r(j) *= z.raw.beta[frag_coord_mn(lane, j).n]; }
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
                    BF w;
                    if constexpr (PreswizzledKr) {
                        using TsmKrBT = cute::PPU0015_TSM_LD_SWZL<
                            BF16, 16, 32, /*Swap=*/true, /*Trans=*/true, /*InstNum=*/1>;
                        int bfrag[4] = {0, 0, 0, 0};
                        TsmKrBT::copy(bfrag,
                                      reinterpret_cast<void*>(flashkda::k2_swzl_read_base(z.input.kr)),
                                      /*coord_h=*/0, /*coord_w=*/(k & 1) * 16,
                                      /*cube_in_stage=*/0, /*stage=*/k >> 1);
                        auto w_words = cute::recast<int>(w);
                        CUTE_UNROLL
                        for (int i = 0; i < 4; ++i) w_words(i) = bfrag[i];
                    } else {
                        TsmOps<PreparedRows, 64, 2>::load_bt(&w(0), kqbase, k, KeyRows);
                    }
                    AC delta;
                    clear(delta);
                    cute::gemm(thr, residual, w, delta);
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
                            x = fmaf(master[k](2 * j), z.gt[k * 16 + c.n], delta(2 * j));
                            y = fmaf(master[k](2 * j + 1), z.gt[k * 16 + c.n + 1], delta(2 * j + 1));
                            master[k](2 * j) = x;
                            master[k](2 * j + 1) = y;
                        }
                        const auto updated = PLA_FLOATS2BF162_RN(x, y);
                        const uint32_t word = *reinterpret_cast<const uint32_t *>(&updated);
                        words(j) = word;
                    }

                }
            }
            if constexpr (Track) {
                if ((t + 1) * 16 == track_boundary) {
                    CUTE_UNROLL
                    for (int k = 0; k < 8; ++k) {
                        CUTE_UNROLL
                        for (int j = 0; j < decltype(size(state[k]))::value; ++j) {
                            const auto c = frag_coord_mn(lane, j);
                            const int64_t offset = ((int64_t(seq) * a.heads + head) * 128 + dv + c.m) * 128 + k * 16 + c.n;
                            { track->state[offset] = master[k](j); }
                        }
                    }
                }
            }
            if constexpr (!DirectOutput) {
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
                        *reinterpret_cast<float2*>(static_cast<float*>(a.final) + off) =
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

template <int Rows, int Stages, int PublicState = -1, bool CompactPrecision = false,
          bool RepairShort = true, bool DirectOutput = false, bool ShortFp32 = false>
__global__ __launch_bounds__(32 * (Rows / 16 + 2), (Rows == 128 ? 1 : 4))
void recurrence(Arguments const a) {
    // The host already validates and records the public state dtype.
    // Keep kernel parameters immutable so device helpers can borrow them.
    __shared__ RecurrenceStorage<Rows, Stages> storage;
    if constexpr (CompactPrecision) {
        constexpr int Warps = Rows / 16 + 2;
        constexpr int Jobs = (128 + Warps - 1) / Warps;
        constexpr int Slices = 128 / Rows;
        const int ordinary = a.sequences * Slices;
        const int work = blockIdx.x, head = blockIdx.y;
        if (work >= ordinary) {
            // Batch exact value rows only when the live precision queue
            // has enough work to fill every available CTA at that width.
            // Sparse queues keep the original one-row latency and grid.
            auto run = [&](auto values) {
                auto* cached = reinterpret_cast<conditioned::RepairToken*>(storage.in);
                static_assert(sizeof(storage.in) >= KDA_DIRECT_MAX_TOKENS * sizeof(conditioned::RepairToken));
                constexpr int Values = decltype(values)::value;
                static_assert(128 % Values == 0);
                constexpr int ValueJobs = (128 + Warps * Values - 1) / (Warps * Values);
                const int count = a.direct_requests[0] * ValueJobs;
                const int stride = int(gridDim.x) - ordinary;
                const int tid = threadIdx.x, lane = tid % 32;
                const int warp = cutlass::canonical_warp_idx_sync();
                for (int task = work - ordinary; task < count; task += stride) {
                    const int seq = a.direct_requests[1 + task / ValueJobs];
                    const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
                    const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
                    const int tile = serial_tile_base(a, seq, bos, eos);
                    const auto* prepared = reinterpret_cast<const uint64_t*>(a.ws
                        + (int64_t(head) * a.tiles + tile) * WS_SLOT_UNITS);
                    const int packets = (eos - bos) * sizeof(conditioned::RepairToken) / sizeof(uint64_t);
                    for (int packet = tid; packet < packets; packet += 32 * Warps)
                        reinterpret_cast<uint64_t*>(cached)[packet] = prepared[packet];
                    __syncthreads();
                    const int first_value = ((task % ValueJobs) * Warps + warp) * Values;
                    if (first_value < 128)
                        conditioned::repair_cached_values<Values, float>(a.repair, seq, head, first_value, lane, cached);
                    // These precision-only CTAs never enter the asynchronous
                    // recurrence pipeline. A CTA join suffices for cache reuse.
                    if (task + stride < count) __syncthreads();
                }
            };
            const int pending = a.direct_requests[0] * Jobs;
            const int available = int(gridDim.x) - ordinary;
            if (pending >= 4 * available) run(cute::Int<4>{});
            else if (pending >= 2 * available) run(cute::Int<2>{});
            else run(cute::Int<1>{});
            return;
        }
        const int seq = work / Slices, value_slice = work % Slices;
        const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
        const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
        const bool direct = eos > bos && eos - bos <= KDA_DIRECT_MAX_TOKENS
            && bos >= 0 && eos <= a.tokens && (!a.cu || a.cu[0] == 0);
        if (!direct) recurrence_body<Rows, Stages, PublicState>(a, storage, seq, value_slice);
        return;
    }
    {
        const int seq = blockIdx.x, head = blockIdx.y;
        const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
        const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
        // These requests are unconditionally selected by the producer's
        // existing direct-repair guard. Spread value rows across CTAs instead
        // of serializing several groups in each ordinary MMA block.
        const bool direct = eos > bos && eos - bos <= KDA_DIRECT_MAX_TOKENS
            && bos >= 0 && eos <= a.tokens && (!a.cu || a.cu[0] == 0);
        if (direct) {
            if constexpr (RepairShort) if (a.sequences == 1) {
                // The single-request prepare has no producer precision CTAs.
                // Read its exact cache when live device bounds change, keeping
                // ordinary captures free of extra tasks and producer registers.
                constexpr int Warps = Rows / 16 + 2;
                auto* cached = reinterpret_cast<conditioned::RepairToken*>(storage.in);
                static_assert(sizeof(storage.in) >= KDA_DIRECT_MAX_TOKENS * sizeof(conditioned::RepairToken));
                const int tid = threadIdx.x, lane = tid % 32;
                const int warp = cutlass::canonical_warp_idx_sync();
                const int tile = serial_tile_base(a, seq, bos, eos);
                const auto* prepared = reinterpret_cast<const uint64_t*>(a.ws
                    + (int64_t(head) * a.tiles + tile) * WS_SLOT_UNITS);
                const int packets = (eos - bos) * sizeof(conditioned::RepairToken) / sizeof(uint64_t);
                for (int packet = tid; packet < packets; packet += 32 * Warps)
                    reinterpret_cast<uint64_t*>(cached)[packet] = prepared[packet];
                __syncthreads();
                const int first_row = int(blockIdx.z) * Rows;
                for (int row = first_row + warp; row < 128 && row < first_row + Rows; row += Warps)
                    conditioned::repair_cached_values<1, float>(a.repair, seq, head, row, lane, cached);
            }
            return;
        }
        if (int(blockIdx.z) >= 128 / Rows) return;
    }
    recurrence_body<Rows, Stages, PublicState, false, false, DirectOutput, ShortFp32>(
        a, storage, int(blockIdx.x), int(blockIdx.z));
}

// Short requests share the producer's prepared tokens in a small kernel.
// Keeping this cache outside the ordinary MMA kernel avoids charging every
// request for the precision queue's control flow and shared storage.
__global__ __launch_bounds__(128, 4) void short_precision(Arguments const a) {
    constexpr int Values = 4, Warps = 4, Jobs = 128 / (Warps * Values);
    __shared__ conditioned::RepairToken cached[KDA_DIRECT_MAX_TOKENS];
    const int tid = threadIdx.x, lane = tid % 32;
    const int warp = cutlass::canonical_warp_idx_sync();
    const int count = a.direct_requests[0] * Jobs;
    const int head = blockIdx.y;
    for (int task = blockIdx.x; task < count; task += gridDim.x) {
        const int seq = a.direct_requests[1 + task / Jobs];
        const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
        const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
        const int tile = serial_tile_base(a, seq, bos, eos);
        const auto* prepared = reinterpret_cast<const uint64_t*>(a.ws
            + (int64_t(head) * a.tiles + tile) * WS_SLOT_UNITS);
        const int packets = (eos - bos) * sizeof(conditioned::RepairToken) / sizeof(uint64_t);
        for (int packet = tid; packet < packets; packet += 128)
            reinterpret_cast<uint64_t*>(cached)[packet] = prepared[packet];
        __syncthreads();
        const int first_value = ((task % Jobs) * Warps + warp) * Values;
        conditioned::repair_cached_values<Values, float>(a.repair, seq, head, first_value, lane, cached);
        if (task + int(gridDim.x) < count) __syncthreads();
    }
}

// Tracking and sparse repair share one local FP32 recurrence implementation.
template <int Rows = 32, bool Split = false, bool Track = true, bool PreswizzledKr = false>
__global__ void local_recurrence(Arguments a, TrackState track) {
    if constexpr (!Track) {
        const int seq = blockIdx.x;
        if (!a.repair_flags || !a.repair_flags[seq * a.heads + blockIdx.y]) return;
        const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
        const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
        // The producer precision queue handles these requests exactly once.
        if (eos - bos <= KDA_DIRECT_MAX_TOKENS) return;
    }
    if constexpr (Split)
        if (conditioned::mma_repair_selected(a.repair, a.repair_flags, blockIdx.x, blockIdx.y)) return;
    __shared__ RecurrenceStorage<Rows, 2, PreswizzledKr> sm;
    recurrence_body<Rows, 2, -1, Track, !Track, false, false, PreswizzledKr>(
        a, sm, blockIdx.x, blockIdx.z, Track ? &track : nullptr);
}
} // namespace flashkda_bf16

void flashkda::launch_conditioned_mma_snapshot(ConditionedArguments a, void* workspace,
    int tiles, int32_t* flags, hggcStream_t stream, bool compact) {
    const int jobs = (tiles + 3) / 4;
    if (compact) {
        int device = 0, units = 1;
        hggcGetDevice(&device);
        hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device);
        const int blocks = std::min(jobs, (4 * units + a.heads - 1) / a.heads);
        auto* ws = static_cast<cutlass::bfloat16_t*>(workspace);
        const dim3 grid(blocks, a.heads);
        if (a.cu && a.sequences > 1 && a.sequences < 64)
            flashkda_bf16::prepare_mma_repair<true, true><<<grid, 128, 0, stream>>>(a, ws, tiles, flags);
        else
            flashkda_bf16::prepare_mma_repair<true><<<grid, 128, 0, stream>>>(a, ws, tiles, flags);
    } else
        flashkda_bf16::prepare_mma_repair<><<<dim3(jobs, a.heads), 128, 0, stream>>>(
            a, static_cast<cutlass::bfloat16_t*>(workspace), tiles, flags);
}

bool flashkda::conditioned_mma_enabled(ConditionedArguments a, int passes) {
    if (a.sequences <= 0) return false;
    int device = 0, units = 0;
    if (hggcGetDevice(&device) != hggcSuccess ||
        hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device) != hggcSuccess || units <= 0)
        return false;
    // Amortize the extra launches over recurrence work. Underfilled grids are
    // limited by their serial dependency length, rather than total head count.
    // This calibrated C16 work floor does not enumerate tensor/model sizes.
    const int64_t tiles = (int64_t(a.tokens) + 16LL * a.sequences - 1) / (16LL * a.sequences);
    const int64_t waves = std::max(int64_t(a.sequences) * a.heads, int64_t(units));
    const int64_t active = std::min(int64_t(8) * a.sequences * a.heads, int64_t(units));
    return tiles * waves * active >= 256LL * units * units * passes
        && a.lower_bound * 16 >= -119. * 0.6931471805599453;
}

void flashkda::launch_conditioned_mma_recurrence(ConditionedArguments a, const void* ws,
    int tiles, const int32_t* prefix, const int32_t* counts, const float* snapshot,
    hggcStream_t stream, TrackState track, int rows) {
    if (!rows) {
        int device = 0, units = 1;
        hggcGetDevice(&device);
        hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device);
        rows = 128;
        while (rows > 16 && int64_t(a.sequences) * a.heads * 128 < int64_t(rows) * units) rows /= 2;
    }
    auto launch = [&](auto row_tag) {
        constexpr int Rows = decltype(row_tag)::value;
        auto run = [&](auto snapshot_tag) {
            flashkda::conditioned::mma_repair_serial<Rows, false, false, decltype(snapshot_tag)::value>
                <<<dim3(a.sequences, a.heads, 128 / Rows), 256, 0, stream>>>(
                    a, static_cast<const cutlass::bfloat16_t*>(ws), tiles, prefix, counts, track, 1, snapshot);
        };
        if (snapshot) run(std::true_type{});
        else run(std::false_type{});
    };
    if (rows == 16) launch(cute::Int<16>{});
    else if (rows == 64) launch(cute::Int<64>{});
    else if (rows == 128) launch(cute::Int<128>{});
    else launch(cute::Int<32>{});
}

void flashkda::launch_conditioned_local_recurrence(
    ConditionedArguments a, const void* ws, int tiles, const int32_t* prefix,
    const int32_t* counts, const float* snapshot, bool preswizzled_kr, hggcStream_t stream) {
    flashkda_bf16::Arguments args{};
    args.v = static_cast<const cutlass::bfloat16_t*>(a.v);
    args.ws = static_cast<const cutlass::bfloat16_t*>(ws);
    args.out = static_cast<cutlass::bfloat16_t*>(a.out);
    args.initial = a.initial_state;
    args.initial_snapshot = snapshot;
    args.final = a.final_state;
    args.input_indices = a.indices;
    args.output_indices = a.indices;
    args.cu = a.cu;
    args.tokens = a.tokens;
    args.heads = a.heads;
    args.sequences = a.sequences;
    args.tiles = tiles;
    args.v_stride = a.v_stride;
    args.fp32 = a.state_fp32;
    args.repair = a;
    args.repair.defer_repair = false;
    args.repair.repair_counts = nullptr;
    args.tile_prefix = prefix;
    args.repair_flags = const_cast<int32_t*>(counts);
    constexpr int Rows = 16;
    const dim3 grid(a.sequences, a.heads, 128 / Rows);
    constexpr int Threads = 32 * (Rows / 16 + 2);
    if (preswizzled_kr)
        flashkda_bf16::local_recurrence<Rows, true, false, true>
            <<<grid, Threads, 0, stream>>>(args, {});
    else
        flashkda_bf16::local_recurrence<Rows, true, false, false>
            <<<grid, Threads, 0, stream>>>(args, {});
}

void launch_flashkda_tracked_serial(const flashkda::ConditionedArguments& repair, const void* ws, int tiles,
                                    const int32_t* prefix, flashkda::TrackState track, hggcStream_t stream,
                                    const int32_t* repair_flags, int rows, flashkda::MmaRepairPartitions partitions) {
    flashkda_bf16::Arguments a{};
    a.v = static_cast<const cutlass::bfloat16_t*>(repair.v);
    a.ws = static_cast<const cutlass::bfloat16_t*>(ws);
    a.out = static_cast<cutlass::bfloat16_t*>(repair.out);
    a.initial = repair.initial_state; a.final = repair.final_state;
    a.input_indices = repair.indices; a.output_indices = repair.indices;
    a.cu = repair.cu; a.tokens = repair.tokens; a.heads = repair.heads;
    a.sequences = repair.sequences; a.tiles = tiles; a.v_stride = repair.v_stride;
    a.fp32 = repair.state_fp32; a.repair = repair; a.tile_prefix = prefix;
    a.repair_flags = const_cast<int32_t*>(repair_flags);
    const bool split_mma = repair_flags && flashkda::conditioned_mma_enabled(repair);
    auto launch = [&](auto row_tag) {
        constexpr int Rows = decltype(row_tag)::value;
        const dim3 grid(repair.sequences, repair.heads, 128 / Rows);
        constexpr int Threads = 32 * (Rows / 16 + 2);
        if (split_mma) {
            flashkda_bf16::local_recurrence<Rows, true><<<grid, Threads, 0, stream>>>(a, track);
            if (partitions.count > 1) {
                using namespace flashkda::conditioned;
                const auto* workspace = static_cast<const cutlass::bfloat16_t*>(ws);
                prepare_mma_partitions<<<dim3(repair.sequences * partitions.count, repair.heads), 128, 0, stream>>>(
                    repair, workspace, tiles, prefix, repair_flags, track, partitions);
                auto segmented = repair;
                segmented.sequences *= partitions.count;
                segmented.cu = partitions.cu;
                segmented.indices = nullptr;
                segmented.initial_slots = segmented.final_slots = segmented.sequences;
                segmented.state_fp32 = true;
                segmented.initial_state = nullptr;
                segmented.final_state = partitions.state;
                const dim3 segments(segmented.sequences, repair.heads);
                mma_repair_serial<128, true, true><<<segments, 256, 0, stream>>>(
                    segmented, workspace, tiles, partitions.prefix, partitions.flags, {}, partitions.count);
                initialize_mma_partitions<<<segments, 256, 0, stream>>>(repair, repair_flags, partitions);
                segmented.initial_state = partitions.initial;
                mma_repair_serial<128, false, true><<<segments, 256, 0, stream>>>(
                    segmented, workspace, tiles, partitions.prefix, partitions.flags,
                    flashkda::TrackState{partitions.track, partitions.track_idx, false}, partitions.count);
                verify_mma_partitions<<<segments, 256, 0, stream>>>(repair, repair_flags, partitions);
                publish_mma_partitions<<<dim3(repair.sequences, repair.heads), 256, 0, stream>>>(repair, track,
                                                                                                 partitions);
            }
            flashkda::launch_conditioned_mma_recurrence(repair, ws, tiles, prefix,
                                                        partitions.count > 1 ? partitions.fallback : repair_flags,
                                                        nullptr, stream, track, Rows);
        } else flashkda_bf16::local_recurrence<Rows><<<grid, Threads, 0, stream>>>(a, track);
    };
    if (rows == 16) launch(cute::Int<16>{});
    else if (rows == 64) launch(cute::Int<64>{});
    else if (rows == 128) launch(cute::Int<128>{});
    else launch(cute::Int<32>{});
}

namespace {
template <class Kernel> int resident_grid(Kernel kernel, int threads) {
    int active = 0, device = 0, units = 0;
    if (hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0) == hggcSuccess
        && hggcGetDevice(&device) == hggcSuccess
        && hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device) == hggcSuccess
        && active > 0 && units > 0)
        return active * units;
    return 0;
}

} // namespace

template <int Rows = 32> void launch_serial_pipeline(flashkda_bf16::Arguments a, hggcStream_t stream) {
    using namespace flashkda_bf16;
    auto run = [&](auto state_fp32) {
        constexpr int PublicState = decltype(state_fp32)::value;
        const dim3 grid(a.sequences, a.heads, 128 / Rows);
        constexpr int Threads = 32 * (Rows / 16 + 2);
        {
            auto fused = recurrence<Rows, 2, PublicState, true>;
            const int capacity = a.direct_requests ? resident_grid(fused, Threads) : 0;
            // Budget one resident wave per warp and pipeline stage.
            constexpr int Stages = 2, Warps = Threads / 32;
            const bool separate = capacity > 0 && int64_t(a.sequences) * a.heads * (128 / Rows)
                >= int64_t(capacity) * Warps * Stages;
            if (separate) {
                recurrence<Rows, 2, PublicState, false, false><<<grid, Threads, 0, stream>>>(a);
                constexpr int Jobs = 128 / (4 * 4);
                int blocks = a.sequences * Jobs;
                const int capacity = resident_grid(short_precision, 128);
                if (capacity > 0) blocks = std::min(blocks, std::max(1, capacity / a.heads));
                short_precision<<<dim3(blocks, a.heads), 128, 0, stream>>>(a);
                return;
            }
        }
        if (a.direct_requests) {
            constexpr int Warps = Rows / 16 + 2;
            constexpr int Jobs = (128 + Warps - 1) / Warps;
            auto kernel = recurrence<Rows, 2, PublicState, true>;
            int blocks = a.sequences * Jobs;
            const int capacity = resident_grid(kernel, Threads);
            if (capacity > 0) blocks = std::min(blocks, std::max(1, capacity / a.heads));
            kernel<<<dim3(a.sequences * (128 / Rows) + blocks, a.heads), Threads, 0, stream>>>(a);
            return;
        }
        recurrence<Rows, 2, PublicState><<<grid, Threads, 0, stream>>>(a);
    };
    if (!a.initial || !a.final) run(std::integral_constant<int, -1>{});
    else if (a.fp32) run(std::true_type{});
    else run(std::false_type{});
}

template <int Rows, bool DirectOutput>
void launch_short_fp32(flashkda_bf16::Arguments a, hggcStream_t stream) {
    constexpr int Threads = 32 * (Rows / 16 + 2);
    flashkda_bf16::recurrence<Rows, 2, 1, false, true, DirectOutput, true>
        <<<dim3(a.sequences, a.heads, 128 / Rows), Threads, 0, stream>>>(a);
}

void launch_flashkda_fp32_serial(
    void* out, const void* v, int64_t v_stride, const void* ws,
    const void* initial, void* final, const int32_t* input_indices,
    const int32_t* output_indices, bool fp32,
    int tokens, int heads, int sequences, int tiles, const int32_t* cu,
    const int32_t* prefix, const flashkda::ConditionedArguments& repair, hggcStream_t stream) {
    flashkda_bf16::Arguments a{};
    a.v = static_cast<const cutlass::bfloat16_t*>(v);
    a.ws = static_cast<const cutlass::bfloat16_t*>(ws);
    a.out = static_cast<cutlass::bfloat16_t*>(out);
    a.initial = initial; a.final = final;
    a.input_indices = input_indices; a.output_indices = output_indices;
    a.cu = cu; a.tokens = tokens; a.heads = heads; a.sequences = sequences;
    a.tiles = tiles; a.v_stride = v_stride; a.fp32 = fp32;
    a.repair = repair; a.tile_prefix = prefix;
    a.direct_requests = prefix ? prefix + sequences + 1 : nullptr;
    a.repair_flags = repair.defer_repair ? repair.repair_counts : nullptr;
    if (sequences == 1 && tokens > flashkda::KDA_DIRECT_MAX_TOKENS && tokens <= 128
        && fp32 && initial && final && !repair.defer_repair && !a.direct_requests) {
        if (heads == 48) {
            launch_short_fp32<64, false>(a, stream);
            return;
        }
        if (heads == 64 || heads == 96) {
            launch_short_fp32<128, true>(a, stream);
            return;
        }
        // Indexed FP32 state on a short, underfilled grid benefits from
        // reading each input pair once and voting on the live C16 flags.
        if (tokens >= 32 && tokens <= 64 && input_indices && output_indices) {
            if (heads == 4 || heads == 8 || heads == 12 || heads == 24) {
                launch_short_fp32<32, false>(a, stream);
                return;
            }
            if (heads == 16 && (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
                launch_short_fp32<32, true>(a, stream);
                return;
            }
        }
    }
    if (sequences == 1 && tokens <= 64 && heads == 64 && !repair.defer_repair)
        launch_serial_pipeline<64>(a, stream);
    else
        launch_serial_pipeline<>(a, stream);
    if (repair.defer_repair)
        flashkda_bf16::local_recurrence<32, true, false>
            <<<dim3(sequences, heads, 4), 128, 0, stream>>>(a, {});
}
