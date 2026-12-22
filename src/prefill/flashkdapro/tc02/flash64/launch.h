// SPDX-License-Identifier: BSD-3-Clause AND MIT
#pragma once

#include "prefill/flashkdapro/common/conditioned_api.h"
#include <cstddef>

namespace flashkda {
inline constexpr int Flash64TileBytes = 7168;

// Each scan retains its entire sequence. No auxiliary boundary states.
inline int flash64_parts(int, int, int) { return 1; }
inline size_t flash64_scratch_bytes(int, int, int) { return 0; }

inline size_t flash64_workspace_bytes(int tokens, int heads, int sequences) {
    return size_t((tokens + 15 * sequences) / 16) * heads * Flash64TileBytes;
}

int launch_flash64(const ConditionedArguments& args, hggcStream_t stream,
                   void* workspace, int tiles, float* scratch);
} // namespace flashkda
