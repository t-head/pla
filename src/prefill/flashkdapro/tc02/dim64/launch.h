// SPDX-License-Identifier: BSD-3-Clause AND MIT
#pragma once

#include "prefill/flashkdapro/common/conditioned_api.h"
#include <cstddef>

namespace flashkda {
inline constexpr int Dim64TileBytes = 7168;

// Each scan retains its entire sequence. No auxiliary boundary states.
inline int dim64_parts(int, int, int) { return 1; }
inline size_t dim64_scratch_bytes(int, int, int) { return 0; }

inline int dim64_tile_count(int tokens, int sequences) {
    return int((int64_t(tokens) + 15 * int64_t(sequences)) / 16);
}

inline size_t dim64_workspace_bytes(int tokens, int heads, int sequences) {
    const size_t tiles = size_t(dim64_tile_count(tokens, sequences));
    const size_t base = tiles * size_t(heads) * Dim64TileBytes;
    const size_t extra = sequences > 2
        ? ((size_t(sequences) + 1) * sizeof(int32_t) + 15) & ~size_t(15)
        : 0;
    return base + extra;
}

int launch_dim64(const ConditionedArguments& args, hggcStream_t stream,
                   void* workspace, int tiles, float* scratch,
                   bool enable_repair = false);
} // namespace flashkda
