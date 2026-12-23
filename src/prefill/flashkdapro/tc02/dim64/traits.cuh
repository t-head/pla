// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA.

#pragma once

#include "launch.h"
#define ACOMPUTE_VERSION 10500
#include "prefill/flashkdapro/common/tc02/memory.cuh"

namespace flashkda::dim64 {

using FP16 = cutlass::half_t;

using TiledMma = decltype(cute::make_tiled_mma(
    cute::MMA_Atom<flashkda_paired::MmaBF16>{},
    cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>{},
    cute::Tile<cute::_16, cute::_16, cute::_16>{}));

using TiledMmaFP16 = decltype(cute::make_tiled_mma(
    cute::MMA_Atom<cute::PPU0015_16x16x16_F32F16F16F32_TN>{},
    cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>{},
    cute::Tile<cute::_16, cute::_16, cute::_16>{}));

template <int Rows, int Cols>
using PaddedLayout = cute::Layout<cute::Shape<cute::Int<Rows>, cute::Int<Cols>>,
                                  cute::Stride<cute::Int<Cols + 8>, cute::_1>>;

template <int Rows, int Cols, class T>
CUTE_DEVICE auto padded_tile(T* ptr) {
    return cute::make_tensor(cute::make_smem_ptr(ptr), PaddedLayout<Rows, Cols>{});
}

using namespace flashkda_paired;

// Compile-time proof that MmaFP16 shares identical thread/value layouts with MmaBF16.
namespace fp16_check {
using F16Traits = cute::MMA_Traits<cute::PPU0015_16x16x16_F32F16F16F32_TN>;
using BF16Traits = cute::MMA_Traits<MmaBF16>;
static_assert(cute::size(typename F16Traits::ALayout{}) == cute::size(typename BF16Traits::ALayout{}));
static_assert(cute::stride<0, 0>(typename F16Traits::ALayout{}) == cute::stride<0, 0>(typename BF16Traits::ALayout{}));
static_assert(cute::stride<0, 1>(typename F16Traits::ALayout{}) == cute::stride<0, 1>(typename BF16Traits::ALayout{}));
static_assert(cute::stride<1, 0>(typename F16Traits::ALayout{}) == cute::stride<1, 0>(typename BF16Traits::ALayout{}));
static_assert(cute::stride<1, 1>(typename F16Traits::ALayout{}) == cute::stride<1, 1>(typename BF16Traits::ALayout{}));
static_assert(cute::stride<1, 2>(typename F16Traits::ALayout{}) == cute::stride<1, 2>(typename BF16Traits::ALayout{}));
static_assert(cute::stride<0, 0>(typename F16Traits::BLayout{}) == cute::stride<0, 0>(typename BF16Traits::BLayout{}));
static_assert(cute::stride<0, 1>(typename F16Traits::BLayout{}) == cute::stride<0, 1>(typename BF16Traits::BLayout{}));
static_assert(cute::stride<1, 0>(typename F16Traits::BLayout{}) == cute::stride<1, 0>(typename BF16Traits::BLayout{}));
static_assert(cute::stride<1, 1>(typename F16Traits::BLayout{}) == cute::stride<1, 1>(typename BF16Traits::BLayout{}));
static_assert(cute::stride<1, 2>(typename F16Traits::BLayout{}) == cute::stride<1, 2>(typename BF16Traits::BLayout{}));
static_assert(cute::stride<0, 0>(typename F16Traits::CLayout{}) == cute::stride<0, 0>(typename BF16Traits::CLayout{}));
static_assert(cute::stride<0, 1>(typename F16Traits::CLayout{}) == cute::stride<0, 1>(typename BF16Traits::CLayout{}));
static_assert(cute::stride<1, 0>(typename F16Traits::CLayout{}) == cute::stride<1, 0>(typename BF16Traits::CLayout{}));
static_assert(cute::stride<1, 1>(typename F16Traits::CLayout{}) == cute::stride<1, 1>(typename BF16Traits::CLayout{}));
static_assert(cute::stride<1, 2>(typename F16Traits::CLayout{}) == cute::stride<1, 2>(typename BF16Traits::CLayout{}));
} // namespace fp16_check

inline constexpr int FlagSafe = 0;
inline constexpr int FlagScalarFallback = 1;
inline constexpr int FlagFp16Direct = 2;
inline constexpr int FlagFp16Scaled = 3;

// Map a global tile index to its owning sequence bounds and sequence-local tile index.
// When tile_prefix is provided (N > 2 with device cu_seqlens), binary search skips
// empty sequences in O(log N) with zero host synchronization.
CUTE_DEVICE bool locate_tile(const ConditionedArguments& a, const int32_t* tile_prefix,
                             int tile, int& bos, int& eos, int& local) {
    if (tile_prefix) {
        if (tile >= tile_prefix[a.sequences]) return false;
        int lo = 0, hi = a.sequences;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (tile_prefix[mid] <= tile) lo = mid;
            else hi = mid;
        }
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
            local = rem;
            return true;
        }
        rem -= chunks;
    }
    return false;
}

CUTE_DEVICE int sequence_tile_base(const ConditionedArguments& a,
                                   const int32_t* tile_prefix, int seq) {
    if (tile_prefix) return tile_prefix[seq];
    if (!a.cu) return seq * (((a.tokens / a.sequences) + 15) / 16);
    return seq ? (a.cu[1] - a.cu[0] + 15) / 16 : 0;
}

// Contiguous K/Q/KR make a single 48x64 AIU tensor transfer. For flagged tiles,
// prepare_repair overwrites Slot in-place with block-scaled FP16 raw 16-bit data.
struct alignas(256) Slot {
    BF16 kd[16 * 64], qd[16 * 64], kr[16 * 64], mqk[256];
    float gt[64];
};
// Flags (4 B/tile) and per-matrix FP16 inverse scales (16 B/tile) fit inside
// the existing 256 B padding of Dim64TileBytes -> ZERO extra workspace bytes.
static_assert(sizeof(Slot) + sizeof(int) + sizeof(float4) + 16 <= Dim64TileBytes);
static_assert(offsetof(Slot, mqk) == 48 * 64 * sizeof(BF16));

template <class T>
CUTE_DEVICE auto repair_flags(T* slots, int tiles, int heads) {
    using Flag = std::conditional_t<std::is_const_v<T>, const int, int>;
    return reinterpret_cast<Flag*>(slots + int64_t(tiles) * heads);
}

template <class T>
CUTE_DEVICE auto fp16_scales(T* slots, int tiles, int heads) {
    using Scale = std::conditional_t<std::is_const_v<T>, const float4, float4>;
    const size_t n = size_t(tiles) * heads;
    const size_t raw_off = n * sizeof(Slot) + n * sizeof(int);
    const size_t aligned_off = (raw_off + 15) & ~size_t(15);
    using BytePtr = std::conditional_t<std::is_const_v<T>, const char*, char*>;
    return reinterpret_cast<Scale*>(reinterpret_cast<BytePtr>(slots) + aligned_off);
}

CUTE_DEVICE uint32_t pack_half_pair(float x, float y) {
    const auto packed = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&packed);
}

// Exact power-of-2 block scaling into [256, 512) for FP16 normal range.
CUTE_DEVICE void pow2_scale_pair(float max_abs, float& scale, float& inv_scale) {
    if (!(max_abs > 0.f) || !isfinite(max_abs)) {
        scale = 1.f;
        inv_scale = 1.f;
        return;
    }
    const int exp = (int(__float_as_uint(max_abs) >> 23) & 0xff) - 127;
    const int shift = max(-100, min(100, 8 - exp));
    scale = __uint_as_float(uint32_t(shift + 127) << 23);
    inv_scale = __uint_as_float(uint32_t(-shift + 127) << 23);
}

CUTE_DEVICE int mma_f32_row(int lane, int value, bool b) {
    return lane / 4 + 8 * (b ? value / 2 : value % 2);
}
CUTE_DEVICE int mma_f32_col(int lane, int value, bool b) {
    return lane % 4 + 4 * (b ? value % 2 : value / 2);
}
template <class Fragment>
CUTE_DEVICE void mma_f32_product(Fragment& result, const float (&a)[4], const float (&b)[4]) {
    const auto* ar = reinterpret_cast<const uint32_t*>(a);
    const auto* br = reinterpret_cast<const uint32_t*>(b);
    MmaF32::fma(result(0), result(1), result(2), result(3),
        result(4), result(5), result(6), result(7), ar[0], ar[1], ar[2], ar[3],
        br[0], br[1], br[2], br[3], result(0), result(1), result(2), result(3),
        result(4), result(5), result(6), result(7));
}

} // namespace flashkda::dim64
