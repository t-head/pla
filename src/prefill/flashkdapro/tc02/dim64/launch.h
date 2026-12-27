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

inline size_t dim64_conv_workspace_bytes(int tokens, int heads, int sequences) {
    const size_t tiles = size_t(dim64_tile_count(tokens, sequences));
    const size_t base = tiles * size_t(heads) * Dim64TileBytes;
    const size_t pfx = ((size_t(sequences) + 1) * sizeof(int32_t) + 15) & ~size_t(15);
    const size_t aligned = (base + pfx + 127) & ~size_t(127);
    const size_t v_conv_bytes = size_t(tokens) * size_t(heads) * 128 * 2;
    return aligned + v_conv_bytes;
}

struct Dim64ConvArguments {
    const void* qk_raw;
    const void* v_raw;
    const float* conv_weight;
    void* conv_pool;
    const bool* has_initial_state;
    const int32_t* conv_indices;
    void* v_conv;
    int64_t stride_qk_tok;
    int64_t stride_v_tok;
    int64_t stride_pool_slot;
    int64_t stride_pool_row;
    int pool_slots;
};

int launch_dim64(const ConditionedArguments& args, hggcStream_t stream,
                   void* workspace, int tiles, float* scratch,
                   bool enable_repair = false);

int launch_dim64_conv(const ConditionedArguments& args,
                      const Dim64ConvArguments& conv,
                      hggcStream_t stream,
                      void* workspace, int tiles);

// Device-side masked gather/scatter helpers for misaligned/strided fallback views.
// Zero host synchronization, Graph-capture/replay safe, and never read/write
// invalid or empty-sequence destination slots.
int launch_dim64_gather_state_slots(
    const float* src, float* dst, const int32_t* indices,
    int sequences, int slots, int heads,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    hggcStream_t stream);

int launch_dim64_scatter_state_slots(
    const float* src, float* dst, const int32_t* indices,
    int sequences, int slots, int heads,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    hggcStream_t stream);

int launch_dim64_gather_conv_pool_slots(
    const void* src, void* dst, const int32_t* indices,
    const int32_t* cu, const bool* has_init,
    int sequences, int slots, int channels,
    int64_t s0, int64_t s1,
    hggcStream_t stream);

int launch_dim64_scatter_conv_pool_slots(
    const void* src, void* dst, const int32_t* indices,
    const int32_t* cu,
    int sequences, int slots, int channels,
    int64_t d0, int64_t d1,
    hggcStream_t stream);
} // namespace flashkda
