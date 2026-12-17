// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "prefill/flashkdapro/common/conditioned_api.h"

namespace flashkda {
// Partitioning depends only on capture-stable dimensions. Each live sequence
// can use fewer windows according to its device offsets at replay time.
inline int c16_parts(int tokens, int heads, int sequences) {
    if (heads > 12 || sequences > 16 || tokens < 1536 || heads < 1 || sequences < 1) return 1;
    if (sequences >= 4 && heads * sequences >= 36) return 1;
    int parts = (sequences >= 3 ? 56 : 96) / heads;
    if (parts > tokens / 256) parts = tokens / 256;
    if (parts > 512 / (heads * sequences)) parts = 512 / (heads * sequences);
    return parts >= 2 ? parts : 1;
}
int launch_ppukda_c16(const ConditionedArguments& args, hggcStream_t stream,
                      void* workspace, int tiles, float* scratch);
} // namespace flashkda
