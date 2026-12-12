// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <type_traits>

#include "conditioned_repair.cuh"
#include "prefill/flashkdapro/common/workspace_abi.h"

namespace flashkda::conditioned {

// Risk tiles reuse the ordinary workspace and pipeline stage. Unflagged tiles
// retain the original image. The flag remains outside this packed prefix.
struct alignas(16) MmaRepairTile {
    BF16 key[16 * 128];
    float cumulative[16 * 128];
    float inverse[16 * 15 / 2];
    float query_key[16 * 17 / 2];
    float qnorm[16];
    float beta[16];
};
inline constexpr int MmaRepairReady = 4;
static_assert(sizeof(MmaRepairTile) <= WS_OFF_CONDITION_U * sizeof(BF16));

// The FP32 block kernel has a larger register footprint. Amortize its safe-tile
// overhead using actual risk work, independently of model and tensor dimensions.
// By default only dense heads use block MMA. With sparse_mma_repair enabled,
// any flagged head in a sequence longer than KDA_DIRECT_MAX_TOKENS qualifies.
__device__ __forceinline__ bool mma_repair_selected(
    const ConditionedArguments& a, const int32_t* counts, int seq, int head) {
    const int begin = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int end = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    return mma_repair_handles(a, int64_t(end) - begin, counts[seq * a.heads + head]);
}

template <class Fragment>
__device__ __forceinline__ void mma_repair_product(
    Fragment& result, const float (&a)[4], const float (&b)[4]) {
    const auto* ar = reinterpret_cast<const uint32_t*>(a);
    const auto* br = reinterpret_cast<const uint32_t*>(b);
    flashkda_paired::MmaF32::fma(result(0), result(1), result(2), result(3),
        result(4), result(5), result(6), result(7), ar[0], ar[1], ar[2], ar[3],
        br[0], br[1], br[2], br[3], result(0), result(1), result(2), result(3),
        result(4), result(5), result(6), result(7));
}

// C[16,16] -> A[16,8] or B[16,8], with no shared-memory round trip.
// FP32 operands distribute columns over different lanes than the C fragment.
template <bool B, class Fragment>
__device__ __forceinline__ void mma_repair_operand(
    const Fragment& source, float (&out)[4], int half, int lane) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int high_row = B ? j / 2 : j % 2;
        const int high_col = B ? j % 2 : j / 2;
        const int from = (lane & ~3) + (lane & 3) / 2 + 2 * high_col;
        const int base = 2 * high_row + 4 * half;
        const float even = __shfl_sync(0xffffffff, source(base), from);
        const float odd = __shfl_sync(0xffffffff, source(base + 1), from);
        out[j] = lane & 1 ? odd : even;
    }
}

__device__ __forceinline__ int mma_repair_row(int lane, int value, bool b) {
    return lane / 4 + 8 * (b ? value / 2 : value % 2);
}
__device__ __forceinline__ int mma_repair_column(int lane, int value, bool b) {
    return lane % 4 + 4 * (b ? value % 2 : value / 2);
}

// One warp prepares a whole C16 transform. Transformed operands, the triangular
// solve and the resident carry stay FP32, retaining the existing Q/K normalization.
template <class Fragment>
__device__ __forceinline__ void prepare_mma_repair_tile(
    const ConditionedArguments& a, BF16* workspace, int begin, int end,
    int head, int lane, float* lower, Fragment& gram, BF16* staged) {
    auto& tile = *reinterpret_cast<MmaRepairTile*>(workspace);
    auto* key = staged;
    constexpr int key_stride = 136;
    const int valid = min(16, end - begin);
    float prefix[4] = {1.f, 1.f, 1.f, 1.f};
    const float gain = expf(a.a_log[head]);
    bool finite = true;
    #pragma unroll 1
    for (int row = 0; row < 16; ++row) {
        const int token = min(begin + row, end - 1);
        float qnorm, knorm;
        repair_norm(a, token, head, lane, qnorm, knorm);
        if (lane == 0) {
            tile.qnorm[row] = qnorm;
            tile.beta[row] = row < valid ? activated_beta32(a, token, head) : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = lane + 32 * j;
            const float k = float(static_cast<const BF16*>(a.k)[
                input_activation(a.k_stride, token, head, col)]);
            key[row * key_stride + col] = row < valid
                ? repair_component(k, knorm, a.fla_normalization) : BF16(0.f);
            if (row < valid)
                prefix[j] *= decay32(a, activated_gate32(a, token, head, col, gain));
            tile.cumulative[row * 128 + col] = prefix[j];
            // Bound the reciprocal and 128-term dot product away from overflow.
            finite &= isfinite(prefix[j]) && prefix[j] >= 0x1p-119f;
        }
    }
    __threadfence_block();
    __syncwarp();
    if (__all_sync(0xffffffff, finite)) {
        cute::clear(gram);
        Fragment matrix = gram;
        #pragma unroll
        for (int block = 0; block < 16; ++block) {
            float ar[4], br[4], query[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int row = mma_repair_row(lane, j, false);
                int col = block * 8 + mma_repair_column(lane, j, false);
                ar[j] = float(key[row * key_stride + col]) * tile.cumulative[row * 128 + col]
                    * tile.beta[row];
                const float raw = float(static_cast<const BF16*>(a.q)[
                    input_activation(a.q_stride, min(begin + row, end - 1), head, col)]);
                query[j] = float(repair_component(raw, tile.qnorm[row], a.fla_normalization))
                    * tile.cumulative[row * 128 + col];
                row = mma_repair_row(lane, j, true);
                col = block * 8 + mma_repair_column(lane, j, true);
                br[j] = float(key[row * key_stride + col]) / tile.cumulative[row * 128 + col];
            }
            mma_repair_product(gram, ar, br);
            mma_repair_product(matrix, query, br);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto c = flashkda_paired::frag_coord_mn(lane, j);
            lower[c.m * 16 + c.n] = c.m > c.n ? gram(j) : 0.f;
            if (c.n <= c.m) tile.query_key[c.m * (c.m + 1) / 2 + c.n] = matrix(j);
            finite &= isfinite(gram(j));
            finite &= isfinite(matrix(j));
        }
        __syncwarp();
        float inverse[8];
        const int col = lane & 15;
        #pragma unroll
        for (int j = 0; j < 8; ++j) inverse[j] = int(lane / 16 + 2 * j == col);
        #pragma unroll
        for (int pivot = 15; pivot >= 0; --pivot) {
            const float factor = lower[pivot * 16 + col];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x = __shfl_sync(0xffffffff, inverse[j], (lane & 16) + pivot);
                inverse[j] = fmaf(-factor, x, inverse[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = lane / 16 + 2 * j;
            if (col < row) tile.inverse[row * (row - 1) / 2 + col] = inverse[j];
            finite &= isfinite(inverse[j]);
        }
    }
    for (int i = lane; i < 256; i += 32)
        reinterpret_cast<uint4*>(tile.key)[i] = *reinterpret_cast<const uint4*>(
            staged + (i / 16) * 136 + (i % 16) * 8);
    const bool ready = __all_sync(0xffffffff, finite);
    if (!ready) {
        // Restore the ordinary scalar-repair Q image after overwriting it with
        // cumulative decays. K remains in the original first workspace field.
        #pragma unroll 1
        for (int row = 0; row < 16; ++row) {
            const int token = min(begin + row, end - 1);
            const float norm = tile.qnorm[row];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + 32 * j;
                workspace[16 * 128 + row * 128 + col] = repair_component(
                    float(static_cast<const BF16*>(a.q)[input_activation(a.q_stride, token, head, col)]),
                    norm, a.fla_normalization);
            }
        }
    }
    __threadfence_block();
    __syncwarp();
    if (lane == 0) *reinterpret_cast<int32_t*>(workspace + WS_OFF_CONDITION_U)
        = 1 | (ready ? MmaRepairReady : 0);
}

// Reuse the resident value-row partition. Eight warps divide those value rows
// and the K dimension; only the key-sharing group joins projections and delta.
__device__ __forceinline__ bool mma_partitions_selected(
    const int32_t* flags, int row, int head, int heads, int count) {
    const int first = row / count * count;
    for (int part = 0; part < count; ++part)
        if (!flags[(first + part) * heads + head]) return false;
    return true;
}

template <int Rows, bool Prescan = false, bool Segmented = false, bool Snapshot = false>
__global__ void mma_repair_serial(ConditionedArguments a, const BF16* workspace,
    int tiles, const int32_t* prefix, const int32_t* counts, TrackState track,
    int partition_count = 1, const float* snapshot = nullptr) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    using namespace flashkda_paired;
    const int seq = blockIdx.x, head = blockIdx.y;
    if constexpr (Segmented) {
        if (!mma_partitions_selected(counts, seq, head, a.heads, partition_count)) return;
        if constexpr (Prescan)
            if (seq % partition_count + 1 == partition_count) return;
    }
    else if (!mma_repair_selected(a, counts, seq, head)) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    constexpr int Groups = Rows / 16, KWarps = 8 / Groups, KChunks = Groups;
    const int group = warp / KWarps, key_warp = warp % KWarps;
    const int value_base = blockIdx.z * Rows, dv = value_base + group * 16;
    const int key_base = key_warp * KChunks * 16;
    const int original_begin = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int end = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    constexpr int Tail = 256;
    const int begin = Prescan ? original_begin + max(0, (end - original_begin - Tail) / 16) * 16
                              : original_begin;
    int base = 0;
    if (prefix) base = prefix[seq];
    else if (a.cu)
        for (int i = 0; i < seq; ++i) base += (a.cu[i + 1] - a.cu[i] + 15) / 16;
    else base = seq * ((end - original_begin + 15) / 16);
    base += (begin - original_begin) / 16;
    using Fragment = decltype(cute::make_tensor<float>(cute::Shape<cute::_8>{}));
    Fragment master[KChunks];
    const int state_slot = slot(a, seq);
    #pragma unroll
    for (int block = 0; block < KChunks; ++block)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto c = flashkda_paired::frag_coord_mn(lane, j);
            const int64_t off = ((int64_t(state_slot) * a.heads + head) * 128 + dv + c.m) * 128
                + key_base + block * 16 + c.n;
            if constexpr (Prescan) master[block](j) = 0.f;
            else if constexpr (Snapshot)
                master[block](j) = snapshot[((int64_t(seq) * a.heads + head) * 128 + dv + c.m) * 128
                    + key_base + block * 16 + c.n];
            else master[block](j) = a.initial_state && state_slot >= 0 && state_slot < a.initial_slots
                ? a.state_fp32 ? static_cast<const float*>(a.initial_state)[off]
                    : float(static_cast<const BF16*>(a.initial_state)[off]) : 0.f;
        }
    auto publish_state = [&] {
        if (a.final_state && state_slot >= 0 && state_slot < a.final_slots)
            #pragma unroll
            for (int block = 0; block < KChunks; ++block)
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto c = flashkda_paired::frag_coord_mn(lane, j);
                    const int64_t off = ((int64_t(state_slot) * a.heads + head) * 128 + dv + c.m) * 128
                        + key_base + block * 16 + c.n;
                    if (a.state_fp32) static_cast<float*>(a.final_state)[off] = master[block](j);
                    else static_cast<BF16*>(a.final_state)[off] = BF16(master[block](j));
                }
    };
    if (begin == end) { publish_state(); return; }
    struct Inputs {
        alignas(16) BF16 key[16 * 136];
        alignas(16) float cumulative[16 * 136];
        alignas(16) float inverse[120], query_key[136], qnorm[16], beta[16];
        alignas(16) BF16 query[16 * 136], value[16 * (Rows + 8)];
        int mode;
    };
    constexpr int Stages = Rows < 128 ? 2 : 1;
    __shared__ Inputs stages[Stages];
    // Amortize transformed operands across value groups. Without a key
    // reduction, only the 16 scalar-repair values need projection scratch.
    constexpr bool SharedOperands = Groups >= 4;
    constexpr int PartialValues = KWarps == 1 ? 16 : 256;
    __shared__ float partial[2][8][PartialValues], delta[Groups][256];
    struct OperandStorage { alignas(16) float key[16 * 136], query[16 * 136], update[16 * 136]; };
    struct ResidentStorage { alignas(16) float state[Rows][132]; };
    __shared__ std::conditional_t<SharedOperands, OperandStorage, ResidentStorage> operands;
    const int boundary = !Prescan && track.chunk_idx ? track_token(track, seq, end - begin) : -1;
    const float gain = expf(a.a_log[head]);
    auto prefetch = [&](int first, int stage) {
        auto& tile = stages[stage];
        const int tile_index = base + (first - begin) / 16;
        const auto* image = workspace + (int64_t(head) * tiles + tile_index) * WS_SLOT_UNITS;
        const auto& source = *reinterpret_cast<const MmaRepairTile*>(image);
        const int tid = threadIdx.x, valid = min(16, end - first);
        cp_async_tile<16, 128, 136, 256>(tile.key, source.key, 128, 16, tid);
        cp_async_tile<16, 256, 272, 256>(reinterpret_cast<BF16*>(tile.cumulative),
            reinterpret_cast<const BF16*>(source.cumulative), 256, 16, tid);
        cp_async_contiguous<256>(tile.inverse, source.inverse, sizeof(tile.inverse), tid);
        if constexpr (!Prescan)
            cp_async_contiguous<256>(tile.query_key, source.query_key, sizeof(tile.query_key), tid);
        cp_async_contiguous<256>(tile.qnorm, source.qnorm, sizeof(tile.qnorm), tid);
        cp_async_contiguous<256>(tile.beta, source.beta, sizeof(tile.beta), tid);
        auto load_input = [&]<int Width>(BF16* target, const void* input, int64_t stride, int channel) {
            const auto* start = static_cast<const BF16*>(input) + int64_t(first) * stride + head * 128 + channel;
            if ((reinterpret_cast<uintptr_t>(start) & 15) == 0 && (stride & 7) == 0)
                cp_async_tile<16, Width, Width + 8, 256>(target, start, stride, valid, tid);
            else
                for (int i = tid; i < 16 * Width; i += 256) {
                    const int row = i / Width, col = i % Width;
                    target[row * (Width + 8) + col] = row < valid ? start[int64_t(row) * stride + col] : BF16(0.f);
                }
        };
        if constexpr (!Prescan) load_input.template operator()<128>(tile.query, a.q, a.q_stride, 0);
        load_input.template operator()<Rows>(tile.value, a.v, a.v_stride, value_base);
        if (tid == 0) tile.mode = *reinterpret_cast<const int32_t*>(image + WS_OFF_CONDITION_U);
        cp_async_fence_all();
    };
    if constexpr (Stages == 2) prefetch(begin, 0);
    for (int first = begin; first < end; first += 16) {
        const int stage = Stages == 2 ? ((first - begin) / 16) & 1 : 0;
        if constexpr (Stages == 1) prefetch(first, 0);
        auto& tile = stages[stage];
        cp_async_wait_all<0>();
        __syncthreads();
        // Copies own the other stage while all warps consume this one. The
        // loop's final join releases the stage before it is reused two tiles on.
        if constexpr (Stages == 2)
            if (first + 16 < end) prefetch(first + 16, stage ^ 1);
        const bool ready = (tile.mode & MmaRepairReady) != 0;
        if (ready) {
            if constexpr (SharedOperands) {
                for (int i = threadIdx.x; i < 16 * 128; i += 256) {
                    const int row = i / 128, col = i % 128;
                    const int offset = row * 136 + col;
                    const float key = float(tile.key[row * 136 + col]);
                    const float g = tile.cumulative[row * 136 + col];
                    operands.key[offset] = key * g;
                    operands.update[offset] = key * (tile.cumulative[15 * 136 + col] / g);
                    if constexpr (!Prescan) {
                        const float raw = float(tile.query[row * 136 + col]);
                        operands.query[offset] = float(repair_component(raw,
                            tile.qnorm[row], a.fla_normalization)) * g;
                    }
                }
                __syncthreads();
            }
            auto join = [] {
                if constexpr (KWarps == 1) __syncwarp();
                else __syncthreads();
            };
            if constexpr (!SharedOperands) {
                // Small value slices reuse this plane instead of repeatedly
                // shuffling C fragments into the FP32 projection operands.
                #pragma unroll
                for (int block = 0; block < KChunks; ++block)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const auto c = flashkda_paired::frag_coord_mn(lane, j);
                        operands.state[group * 16 + c.m][key_base + block * 16 + c.n] = master[block](j);
                    }
                __syncwarp();
            }
            Fragment prediction, output;
            cute::clear(prediction); cute::clear(output);
            #pragma unroll
            for (int block = 0; block < KChunks; ++block) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float resident[4], key[4], query[4];
                    if constexpr (SharedOperands)
                        mma_repair_operand<false>(master[block], resident, half, lane);
                    else
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            resident[j] = operands.state[group * 16 + mma_repair_row(lane, j, false)]
                                [key_base + block * 16 + half * 8 + mma_repair_column(lane, j, false)];
                    if constexpr (SharedOperands) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int row = mma_repair_row(lane, j, true);
                            const int col = key_base + block * 16 + half * 8 + mma_repair_column(lane, j, true);
                            key[j] = operands.key[row * 136 + col];
                            if constexpr (!Prescan) query[j] = operands.query[row * 136 + col];
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int row = mma_repair_row(lane, j, true);
                            const int col = key_base + block * 16 + half * 8 + mma_repair_column(lane, j, true);
                            const float g = tile.cumulative[row * 136 + col];
                            key[j] = float(tile.key[row * 136 + col]) * g;
                            if constexpr (!Prescan) {
                                const float raw = float(tile.query[row * 136 + col]);
                                query[j] = float(repair_component(raw, tile.qnorm[row], a.fla_normalization)) * g;
                            }
                        }
                    }
                    mma_repair_product(prediction, resident, key);
                    if constexpr (!Prescan) mma_repair_product(output, resident, query);
                }
            }
            if constexpr (KWarps > 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    partial[0][warp][j * 32 + lane] = prediction(j);
                    if constexpr (!Prescan) partial[1][warp][j * 32 + lane] = output(j);
                }
                join();
                // Each key warp reduces disjoint fragment elements. Reusing
                // the first partial is safe because no other warp reads them.
                #pragma unroll
                for (int j = key_warp; j < 8; j += KWarps) {
                    const auto c = flashkda_paired::frag_coord_mn(lane, j);
                    float p = 0.f, o = 0.f;
                    #pragma unroll
                    for (int w = group * KWarps; w < (group + 1) * KWarps; ++w) {
                        p += partial[0][w][j * 32 + lane];
                        if constexpr (!Prescan) o += partial[1][w][j * 32 + lane];
                    }
                    const float v = float(tile.value[c.n * (Rows + 8) + group * 16 + c.m]);
                    partial[0][group * KWarps][j * 32 + lane] = (v - p) * tile.beta[c.n];
                    if constexpr (!Prescan) partial[1][group * KWarps][j * 32 + lane] = o;
                }
                join();
                if (key_warp == 0) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        prediction(j) = partial[0][group * KWarps][j * 32 + lane];
                        if constexpr (!Prescan) output(j) = partial[1][group * KWarps][j * 32 + lane];
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto c = flashkda_paired::frag_coord_mn(lane, j);
                    const float v = float(tile.value[c.n * (Rows + 8) + group * 16 + c.m]);
                    prediction(j) = (v - prediction(j)) * tile.beta[c.n];
                }
            }
            if (key_warp == 0) {
                Fragment correction;
                cute::clear(correction);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float ar[4], br[4];
                    mma_repair_operand<false>(prediction, ar, half, lane);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int row = mma_repair_row(lane, j, true);
                        const int col = half * 8 + mma_repair_column(lane, j, true);
                        br[j] = col < row ? tile.inverse[row * (row - 1) / 2 + col] : float(col == row);
                    }
                    mma_repair_product(correction, ar, br);
                }
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float ar[4], br[4];
                    mma_repair_operand<false>(correction, ar, half, lane);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) delta[group][half * 128 + j * 32 + lane] = ar[j];
                    if constexpr (!Prescan)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int row = mma_repair_row(lane, j, true);
                            const int col = half * 8 + mma_repair_column(lane, j, true);
                            br[j] = col <= row ? tile.query_key[row * (row + 1) / 2 + col] : 0.f;
                        }
                    if constexpr (!Prescan) mma_repair_product(output, ar, br);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto c = flashkda_paired::frag_coord_mn(lane, j);
                    if constexpr (!Prescan) if (first + c.n < end)
                        tile.value[c.n * (Rows + 8) + group * 16 + c.m] = BF16(output(j) * float(a.scale));
                }
            }
            join();
            if constexpr (!Prescan) if (key_warp == 0) {
                // V is dead after projection. Reuse its padded image to
                // coalesce output without another buffer or rendezvous.
                const int row = lane / 2, col = (lane & 1) * 8;
                if (first + row < end) {
                    auto* target = static_cast<BF16*>(a.out)
                        + (int64_t(first + row) * a.heads + head) * 128 + dv + col;
                    const auto* source = tile.value + row * (Rows + 8) + group * 16 + col;
                    if ((reinterpret_cast<uintptr_t>(target) & 15) == 0)
                        *reinterpret_cast<uint4*>(target) = *reinterpret_cast<const uint4*>(source);
                    else
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) target[j] = source[j];
                }
            }
            float correction[2][4];
            #pragma unroll
            for (int half = 0; half < 2; ++half)
                #pragma unroll
                for (int j = 0; j < 4; ++j) correction[half][j] = delta[group][half * 128 + j * 32 + lane];
            #pragma unroll
            for (int block = 0; block < KChunks; ++block) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto c = flashkda_paired::frag_coord_mn(lane, j);
                    master[block](j) *= tile.cumulative[15 * 136 + key_base + block * 16 + c.n];
                }
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float br[4];
                    if constexpr (SharedOperands) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int row = half * 8 + mma_repair_column(lane, j, true);
                            const int col = key_base + block * 16 + mma_repair_row(lane, j, true);
                            br[j] = operands.update[row * 136 + col];
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int row = half * 8 + mma_repair_column(lane, j, true);
                            const int col = key_base + block * 16 + mma_repair_row(lane, j, true);
                            br[j] = float(tile.key[row * 136 + col])
                                * (tile.cumulative[15 * 136 + col] / tile.cumulative[row * 136 + col]);
                        }
                    }
                    mma_repair_product(master[block], correction[half], br);
                }
            }
        } else {
            // The original recurrence remains available when block transforms
            // cannot be constructed; keep its state FP32 across every token.
            for (int token = first; token < min(first + 16, end); ++token) {
                float p[2] = {}, o[2] = {};
                #pragma unroll
                for (int block = 0; block < KChunks; ++block) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const auto c = flashkda_paired::frag_coord_mn(lane, j);
                        const int col = key_base + block * 16 + c.n;
                        master[block](j) *= decay32(a, activated_gate32(a, token, head, col, gain));
                        p[(j / 2) & 1] += master[block](j) * float(tile.key[(token - first) * 136 + col]);
                    }
                }
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    p[row] += __shfl_xor_sync(0xffffffff, p[row], 1, 4);
                    p[row] += __shfl_xor_sync(0xffffffff, p[row], 2, 4);
                    if ((lane & 3) == 0) partial[0][warp][lane / 4 + row * 8] = p[row];
                }
                __syncthreads();
                if (key_warp == 0 && lane < 16) {
                    float p = 0.f;
                    #pragma unroll
                    for (int w = group * KWarps; w < (group + 1) * KWarps; ++w) p += partial[0][w][lane];
                    const float v = float(tile.value[(token - first) * (Rows + 8) + group * 16 + lane]);
                    delta[group][lane] = activated_beta32(a, token, head) * (v - p);
                }
                __syncthreads();
                #pragma unroll
                for (int block = 0; block < KChunks; ++block) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const auto c = flashkda_paired::frag_coord_mn(lane, j);
                        const int col = key_base + block * 16 + c.n;
                        master[block](j) = fmaf(delta[group][c.m], float(tile.key[(token - first) * 136 + col]), master[block](j));
                        if constexpr (!Prescan) {
                            const float q = float(tile.query[(token - first) * 136 + col]);
                            o[(j / 2) & 1] += master[block](j) * float(repair_component(q, tile.qnorm[token - first], a.fla_normalization));
                        }
                    }
                }
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    o[row] += __shfl_xor_sync(0xffffffff, o[row], 1, 4);
                    o[row] += __shfl_xor_sync(0xffffffff, o[row], 2, 4);
                    if ((lane & 3) == 0) partial[1][warp][lane / 4 + row * 8] = o[row];
                }
                __syncthreads();
                if constexpr (!Prescan) if (key_warp == 0 && lane < 16) {
                    float o = 0.f;
                    #pragma unroll
                    for (int w = group * KWarps; w < (group + 1) * KWarps; ++w) o += partial[1][w][lane];
                    static_cast<BF16*>(a.out)[(int64_t(token) * a.heads + head) * 128 + dv + lane]
                        = BF16(o * float(a.scale));
                }
                __syncthreads();
            }
        }
        if constexpr (!Prescan) if (first + 16 - begin == boundary)
            #pragma unroll
            for (int block = 0; block < KChunks; ++block)
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto c = flashkda_paired::frag_coord_mn(lane, j);
                    track.state[((int64_t(seq) * a.heads + head) * 128 + dv + c.m) * 128
                                + key_base + block * 16 + c.n] = master[block](j);
                }
        __syncthreads();
    }
    publish_state();
#endif
}
// Cuts are chunk aligned, so existing tile images and radix checkpoints can
// be reused without padding or reinterpreting request-local metadata.
__device__ __forceinline__ int mma_partition_cut(int length, int part, int count) {
    return int(min(int64_t(length), 64 * (((int64_t(length) + 63) / 64) * part / count)));
}

__global__ void prepare_mma_partitions(ConditionedArguments a, const BF16* workspace,
    int tiles, const int32_t* prefix, const int32_t* counts, TrackState track,
    MmaRepairPartitions p) {
    const int row = blockIdx.x, seq = row / p.count, part = row % p.count;
    const int head = blockIdx.y, tid = threadIdx.x;
    const int begin = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int end = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    const int length = end - begin;
    int base = prefix ? prefix[seq] : 0;
    if (!prefix)
        for (int i = 0; i < seq; ++i)
            base += a.cu ? (a.cu[i + 1] - a.cu[i] + 15) / 16 : (length + 15) / 16;
    const int boundary = track_token(track, seq, length);
    if (tid == 0 && head == 0) {
        const int first = mma_partition_cut(length, part, p.count);
        const int last = mma_partition_cut(length, part + 1, p.count);
        p.cu[row] = begin + first;
        p.prefix[row] = base + first / 16;
        p.track_idx[row] = boundary > first && boundary < last ? (boundary - first) / 64 : -1;
        if (row + 1 == a.sequences * p.count) {
            p.cu[a.sequences * p.count] = end;
            p.prefix[a.sequences * p.count] = base + (length + 15) / 16;
        }
    }
    bool eligible = begin >= 0 && end <= a.tokens && length >= p.count * 512
        && (!a.cu || a.cu[0] == 0) && mma_repair_selected(a, counts, seq, head);
    // A work predictor only: weakly decaying heads skip speculation. Accuracy
    // is established later by comparing every element of every boundary.
    if (part + 1 < p.count && eligible) {
        const int first = mma_partition_cut(length, part, p.count);
        const int last = mma_partition_cut(length, part + 1, p.count);
        const int tail = first + max(0, (last - first - 256) / 16) * 16;
        float decay = 1.f;
        for (int token = tail; token < last; token += 16) {
            const int tile = base + token / 16;
            const auto* image = workspace + (int64_t(head) * tiles + tile) * WS_SLOT_UNITS;
            const auto& prepared = *reinterpret_cast<const MmaRepairTile*>(image);
            eligible &= (*reinterpret_cast<const int32_t*>(image + WS_OFF_CONDITION_U) & MmaRepairReady) != 0;
            decay *= prepared.cumulative[15 * 128 + tid];
        }
        eligible &= isfinite(decay) && decay < 0x1p-119f;
    }
    __shared__ int admitted[4];
    const int lane = tid & 31, warp = tid / 32;
    const bool unanimous = __all_sync(0xffffffff, eligible);
    if (lane == 0) admitted[warp] = unanimous;
    __syncthreads();
    if (tid == 0) {
        const bool accept = admitted[0] && admitted[1] && admitted[2] && admitted[3];
        p.flags[row * a.heads + head] = accept;
    }
}

__global__ void initialize_mma_partitions(ConditionedArguments a, const int32_t* counts,
    MmaRepairPartitions p) {
    const int row = blockIdx.x, head = blockIdx.y, seq = row / p.count;
    const bool eligible = mma_partitions_selected(p.flags, row, head, a.heads, p.count);
    if (threadIdx.x == 0 && row % p.count == 0)
        p.fallback[seq * a.heads + head] = eligible ? 0 : counts[seq * a.heads + head];
    if (!eligible) return;
    const int state_slot = slot(a, seq);
    const int64_t base = (int64_t(row) * a.heads + head) * 128 * 128;
    for (int i = threadIdx.x; i < 128 * 128; i += blockDim.x) {
        const int64_t source = (int64_t(state_slot) * a.heads + head) * 128 * 128 + i;
        p.initial[base + i] = row % p.count ? p.state[base - a.heads * 128 * 128 + i]
            : a.initial_state && state_slot >= 0 && state_slot < a.initial_slots
                ? a.state_fp32 ? static_cast<const float*>(a.initial_state)[source]
                    : float(static_cast<const BF16*>(a.initial_state)[source]) : 0.f;
    }
}

__global__ void verify_mma_partitions(ConditionedArguments a, const int32_t* counts,
    MmaRepairPartitions p) {
    const int row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    const int seq = row / p.count;
    if (row % p.count + 1 == p.count
        || !mma_partitions_selected(p.flags, row, head, a.heads, p.count)) return;
    bool valid = true;
    const int64_t base = (int64_t(row) * a.heads + head) * 128 * 128;
    for (int i = tid; i < 128 * 128; i += blockDim.x) {
        const float actual = p.state[base + i];
        valid &= isfinite(actual) && actual == p.initial[base + a.heads * 128 * 128 + i];
    }
    __shared__ int matches[8];
    const bool unanimous = __all_sync(0xffffffff, valid);
    if ((tid & 31) == 0) matches[tid / 32] = unanimous;
    __syncthreads();
    for (int warp = 0; warp < 8; ++warp) valid &= matches[warp];
    if (!valid && tid == 0)
        atomicExch(p.fallback + seq * a.heads + head, counts[seq * a.heads + head]);
}

__global__ void publish_mma_partitions(ConditionedArguments a, TrackState track,
    MmaRepairPartitions p) {
    const int seq = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    if (!p.flags[(seq * p.count) * a.heads + head] || p.fallback[seq * a.heads + head]) return;
    const int state_slot = slot(a, seq);
    const int begin = p.cu[seq * p.count], length = p.cu[(seq + 1) * p.count] - begin;
    const int boundary = track_token(track, seq, length);
    const float* checkpoint = nullptr;
    if (boundary > 0)
        for (int part = 0; part < p.count; ++part) {
            const int row = seq * p.count + part;
            const int first = p.cu[row] - begin, last = p.cu[row + 1] - begin;
            const int64_t base = (int64_t(row) * a.heads + head) * 128 * 128;
            if (boundary == first) checkpoint = p.initial + base;
            else if (boundary > first && boundary < last) checkpoint = p.track + base;
        }
    const int64_t final_base = (int64_t((seq + 1) * p.count - 1) * a.heads + head) * 128 * 128;
    for (int i = tid; i < 128 * 128; i += blockDim.x) {
        if (checkpoint) track.state[(int64_t(seq) * a.heads + head) * 128 * 128 + i] = checkpoint[i];
        if (a.final_state && state_slot >= 0 && state_slot < a.final_slots) {
            const int64_t off = (int64_t(state_slot) * a.heads + head) * 128 * 128 + i;
            if (a.state_fp32) static_cast<float*>(a.final_state)[off] = p.state[final_base + i];
            else static_cast<BF16*>(a.final_state)[off] = BF16(p.state[final_base + i]);
        }
    }
}
} // namespace flashkda::conditioned
