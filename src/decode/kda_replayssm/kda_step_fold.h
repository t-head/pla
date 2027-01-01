/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once
#include "kda_mtp_abi.h"

namespace pla::kda_mtp::step {
struct State {
  void* h;
  float *d, *key, *log_g;
  int* pending;
  int layers, slots, heads, length;
  int h_slots;
  StateDType dtype;
  int64_t h_slot_stride, h_layer_stride;
};
struct Verify {
  State state;
  const void *x, *xv, *gate, *beta, *conv, *norm;
  const float *w, *al, *dt, *nw;
  void *o, *win;
  int* commit_indices;  // Optional [batch] output, -1 for skipped rows.
  IndexArg idx, record, scratch, cu;
  int batch, scratch_rows;
  int64_t xs, xvs, gs, bs, ws, wt, ns;
  float lower_bound, eps;
};

// Direct (non-compacting) materialization threshold and compacted CTA budget.
// Calls with heads * layers * n <= kDirectFlushMaxBlocks skip compaction to
// avoid extra kernel launch and atomic overhead on small dense batches.
// Larger calls compact active destinations on-device and retain multiple row
// blocks up to kCompactFlushGridBudget total CTAs so dense and FP64-repair
// batches preserve row-level parallelism while empty/sparse masks exit fast.
inline constexpr int64_t kDirectFlushMaxBlocks = 8192;
inline constexpr int64_t kCompactFlushGridBudget = 12288;

inline bool use_compact_flush(int heads, int layers, int n) {
  return int64_t(heads) * layers * n > kDirectFlushMaxBlocks;
}

inline int compact_flush_row_blocks(int heads, int layers, int n) {
  const int64_t hl = int64_t(heads) * layers;
  const int cap = int(kCompactFlushGridBudget / hl);
  const int max_rows = cap > 1 ? cap : 1;
  return n < max_rows ? n : max_rows;
}

void verify(Verify, int, hggcStream_t);
void commit(State, IndexArg, IndexArg, int, hggcStream_t);
void flush(State, IndexArg, IndexArg, int, int*, hggcStream_t);
}  // namespace pla::kda_mtp::step
