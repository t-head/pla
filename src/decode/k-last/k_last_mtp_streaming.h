// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <ATen/core/ScalarType.h>
#include "generated/fused_sigmoid_gating_dispatch_k_last.h"

namespace pla {
// A fixed state tile; input storage is independent of the draft-chain length.
inline constexpr int K_LAST_STREAM_BV = 32;
inline constexpr int K_LAST_STREAM_WARPS = 4;
inline constexpr int K_LAST_STREAM_STAGES = 2;

k_last_launcher_t get_k_last_streaming_launcher(
    at::ScalarType scalar, at::ScalarType alog, at::ScalarType state);
} // namespace pla
