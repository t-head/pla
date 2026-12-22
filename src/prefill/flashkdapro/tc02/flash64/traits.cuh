// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA.

#pragma once

#include "launch.h"
#define ACOMPUTE_VERSION 10500
#include "prefill/flashkdapro/common/tc02/memory.cuh"

namespace flashkda::flash64 {

// One BF16 MMA warp owns a 16x16 tile. Both the Gram products and the
// recurrence accumulate into FP32 fragments with the same lane mapping.
using TiledMma = decltype(cute::make_tiled_mma(
    cute::MMA_Atom<flashkda_paired::MmaBF16>{},
    cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>{},
    cute::Tile<cute::_16, cute::_16, cute::_16>{}));

// Linear tiles retain eight BF16 elements of padding per row. The normal
// AIU input path uses its own swizzled layout and TSM copy operations.
template <int Rows, int Cols>
using PaddedLayout = cute::Layout<cute::Shape<cute::Int<Rows>, cute::Int<Cols>>,
                                  cute::Stride<cute::Int<Cols + 8>, cute::_1>>;

template <int Rows, int Cols, class T>
CUTE_DEVICE auto padded_tile(T* ptr) {
    return cute::make_tensor(cute::make_smem_ptr(ptr), PaddedLayout<Rows, Cols>{});
}

using namespace flashkda_paired;

// Contiguous K/Q/KR make a single 48x64 AIU tensor transfer. The 16x16
// causal output transform and FP32 per-column decay follow the factors.
struct alignas(256) Slot {
    BF16 kd[16 * 64], qd[16 * 64], kr[16 * 64], mqk[256];
    float gt[64];
};
// The producer requests the next 32 repair flags in one coalesced
// transaction. The metadata plane occupies the original slot padding.
static_assert(sizeof(Slot) + sizeof(int) <= Flash64TileBytes);
template <class T>
CUTE_DEVICE auto repair_flags(T* slots, int tiles, int heads) {
    using Flag = std::conditional_t<std::is_const_v<T>, const int, int>;
    return reinterpret_cast<Flag*>(slots + int64_t(tiles) * heads);
}
static_assert(offsetof(Slot, mqk) == 48 * 64 * sizeof(BF16));
} // namespace flashkda::flash64
