// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA.

#pragma once

#define ACOMPUTE_VERSION 10500
#include "prefill/flashkdapro/common/tc02/memory.cuh"

namespace flashkda::c16 {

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

// Repair reuses the input stage as two unpadded planes of normalized K and Q.
// The producer and consumer must agree on this view even for a partial tile.
template <class T>
CUTE_DEVICE auto repair_kq(T* ptr) {
    using Layout = cute::Layout<cute::Shape<cute::_16, cute::_128, cute::_2>,
                                cute::Stride<cute::_128, cute::_1, cute::Int<16 * 128>>>;
    return cute::make_tensor(cute::make_smem_ptr(ptr), Layout{});
}

} // namespace flashkda::c16
