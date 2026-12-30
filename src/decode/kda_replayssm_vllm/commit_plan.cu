// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include "commit_plan.h"
#include <climits>

namespace pla::kda_mtp {
namespace {
__device__ int64_t value(IndexArg a, int64_t i) {
  return a.wide ? static_cast<const int64_t*>(a.data)[i * a.stride] :
                  static_cast<const int*>(a.data)[i * a.stride];
}
__device__ bool valid_slot(int64_t slot, const PlanInputs& p) {
  return slot > p.null_id && slot >= 0 && slot < p.slots;
}
__device__ bool valid_interval(int64_t begin, int64_t end, const PlanInputs& p) {
  return begin >= 0 && end > begin && end <= p.token_capacity && end - begin <= p.Q;
}
__global__ void build_plan(PlanInputs p, int* candidate) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= p.capacity) return;
  int count = 0, final = 0, boundary = 0, bc = 0;
  if (b < p.batch) {
    const int64_t row = p.mapping.data ? value(p.mapping, b) : b;
    const int64_t source = value(p.source, b);
    const int64_t begin = value(p.offsets, b), end = value(p.offsets, b + 1);
    if (value(p.offsets, 0) == 0 && row >= 0 && row < p.sampler_rows && valid_slot(source, p) &&
        valid_interval(begin, end, p)) {
      const int64_t sampled = value(p.sampled, row);
      count = sampled <= 0 ? 0 : sampled > end - begin ? end - begin : sampled;
      final = source;
      if (count && p.block_size) {
        if (row >= p.block_rows) {
          count = 0;
        } else {
          const int64_t pos = value(p.computed, row);
          if (pos < 0 || pos > INT64_MAX - p.Q) {
            count = 0;
          } else {
            int64_t col = (pos + count - 1) / p.block_size;
            if (col >= p.block_cols) col = p.block_cols - 1;
            const int64_t f = value(p.blocks,
                row * p.block_row_stride + col * p.block_col_stride);
            if (!valid_slot(f, p)) count = 0;
            else final = f;
            // Derive distance without multiplying a potentially huge block index.
            const int64_t distance = p.block_size - pos % p.block_size;
            if (count && count >= distance) {
              const int64_t boundary_col = pos / p.block_size;
              if (boundary_col >= p.block_cols) {
                count = 0;
              } else {
                const int64_t dest = value(p.blocks,
                    row * p.block_row_stride + boundary_col * p.block_col_stride);
                if (!valid_slot(dest, p) || (dest == final && distance != count))
                  count = 0;
                else { boundary = dest; bc = distance; }
              }
            }
          }
        }
      }
    }
  }
  candidate[b] = count;
  candidate[p.capacity + b] = count ? final : 0;
  candidate[2 * p.capacity + b] = count ? boundary : 0;
  candidate[3 * p.capacity + b] = count ? bc : 0;
}

// Read immutable candidates, then publish a separate plan. Conflicting rows are
// masked symmetrically; no ordering-dependent read/write race in the plan itself.
template <bool PARALLEL, bool CTA_ROW = false>
__global__ void protect_plan(PlanInputs p, const int* candidate, int* plan) {
  const int lane = threadIdx.x & 31;
  const int b = CTA_ROW ? blockIdx.x :
      (PARALLEL ? blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32 :
                  blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= p.capacity) return;
  bool conflict = false;
  if (candidate[b]) {
    const int64_t source = value(p.source, b);
    const int f = candidate[p.capacity + b];
    const int d = candidate[2 * p.capacity + b];
    const bool has_d = candidate[3 * p.capacity + b] > 0;
    for (int other = CTA_ROW ? threadIdx.x : (PARALLEL ? lane : 0);
         other < p.batch; other += CTA_ROW ? blockDim.x : (PARALLEL ? 32 : 1)) {
      if (other == b) continue;
      const int64_t os = value(p.source, other);
      const int64_t begin = value(p.offsets, other), end = value(p.offsets, other + 1);
      // A real query with c=0 still owns its source checkpoint.
      if (valid_slot(os, p) && valid_interval(begin, end, p))
        conflict |= f == os || (has_d && d == os);
      if (!candidate[other]) continue;
      const int of = candidate[p.capacity + other];
      const int od = candidate[2 * p.capacity + other];
      const bool has_od = candidate[3 * p.capacity + other] > 0;
      conflict |= f == os || f == of || (has_od && f == od) ||
                  (has_d && (d == os || d == of || (has_od && d == od))) ||
                  source == of || (has_od && source == od);
    }
  }
  if constexpr (PARALLEL) conflict = __any_sync(0xffffffffu, conflict);
  if constexpr (CTA_ROW) {
    __shared__ int warp_conflicts[4];
    if (lane == 0) warp_conflicts[threadIdx.x / 32] = conflict;
    __syncthreads();
    if (threadIdx.x != 0) return;
    conflict = warp_conflicts[0] || warp_conflicts[1] ||
               warp_conflicts[2] || warp_conflicts[3];
  }
  if (!PARALLEL || lane == 0)
    for (int col = 0; col < 4; ++col)
      plan[col * p.capacity + b] = conflict ? 0 : candidate[col * p.capacity + b];
}
// Single-CTA SMEM commit plan for capacity <= 512 on PPU 1.5:
// eliminates the second kernel launch and O(B^2) global memory traffic.
template <bool HAS_ALIGN>
__global__ __launch_bounds__(256) void build_and_protect_plan(
    PlanInputs p, int* __restrict__ plan) {
  constexpr int kCap = 512;
  __shared__ int s_count[kCap];
  __shared__ int s_final[kCap];
  __shared__ int s_boundary[kCap];
  __shared__ int s_bc[kCap];
  __shared__ int s_source[kCap];
  __shared__ uint8_t s_active_src[kCap];

  const int tid = threadIdx.x;
  const bool offsets0_ok = value(p.offsets, 0) == 0;
  for (int b = tid; b < p.capacity; b += 256) {
    int count = 0, final = 0, boundary = 0, bc = 0;
    int src_val = 0;
    uint8_t active_src = 0;
    if (b < p.batch) {
      const int64_t row = p.mapping.data ? value(p.mapping, b) : b;
      const int64_t source = value(p.source, b);
      const int64_t begin = value(p.offsets, b), end = value(p.offsets, b + 1);
      const bool src_valid = valid_slot(source, p);
      const bool iv_valid = valid_interval(begin, end, p);
      src_val = static_cast<int>(source);
      active_src = (src_valid && iv_valid) ? 1u : 0u;
      if (offsets0_ok && row >= 0 && row < p.sampler_rows && src_valid && iv_valid) {
        const int64_t sampled = value(p.sampled, row);
        count = sampled <= 0 ? 0 : sampled > end - begin ? end - begin : sampled;
        final = static_cast<int>(source);
        if constexpr (HAS_ALIGN) {
          if (count) {
            if (row >= p.block_rows) {
              count = 0;
            } else {
              const int64_t pos = value(p.computed, row);
              if (pos < 0 || pos > INT64_MAX - p.Q) {
                count = 0;
              } else {
                int64_t col = (pos + count - 1) / p.block_size;
                if (col >= p.block_cols) col = p.block_cols - 1;
                const int64_t f = value(p.blocks,
                    row * p.block_row_stride + col * p.block_col_stride);
                if (!valid_slot(f, p)) count = 0;
                else final = static_cast<int>(f);
                const int64_t distance = p.block_size - pos % p.block_size;
                if (count && count >= distance) {
                  const int64_t boundary_col = pos / p.block_size;
                  if (boundary_col >= p.block_cols) {
                    count = 0;
                  } else {
                    const int64_t dest = value(p.blocks,
                        row * p.block_row_stride + boundary_col * p.block_col_stride);
                    if (!valid_slot(dest, p) || (dest == final && distance != count))
                      count = 0;
                    else { boundary = static_cast<int>(dest); bc = static_cast<int>(distance); }
                  }
                }
              }
            }
          }
        }
      }
    }
    s_count[b] = count;
    s_final[b] = count ? final : 0;
    s_boundary[b] = count ? boundary : 0;
    s_bc[b] = count ? bc : 0;
    s_source[b] = src_val;
    s_active_src[b] = active_src;
  }
  __syncthreads();

  // Parallelize the O(B^2) conflict scan across lanes within each warp/block
  // so small/medium batches (e.g. B=64) saturate all 256 threads instead of
  // leaving 6/8 warps idle!
  const int lane = tid & 31;
  if (p.capacity <= 128) {
    // 1..128 rows: 1 warp per row? Even better: divide 256 threads into groups
    // of G = 256 / next_pow2(capacity) lanes (up to 32 lanes/row, warp-local!).
    // For capacity <= 8: G=32; <=16: G=16; <=32: G=8; <=64: G=4; <=128: G=2.
    const int G = p.capacity <= 8 ? 32 : p.capacity <= 16 ? 16
                : p.capacity <= 32 ? 8 : p.capacity <= 64 ? 4 : 2;
    const int rows_per_iter = 256 / G;
    const int sub = tid & (G - 1);
    const int g_base = tid / G;
    const int rounded_cap = ((p.capacity + rows_per_iter - 1) / rows_per_iter) * rows_per_iter;
    for (int b = g_base; b < rounded_cap; b += rows_per_iter) {
      const int c = (b < p.capacity) ? s_count[b] : 0;
      bool conflict = false;
      if (c) {
        const int f = s_final[b];
        const int src = s_source[b];
        const int d = HAS_ALIGN ? s_boundary[b] : 0;
        const bool has_d = HAS_ALIGN && (s_bc[b] > 0);
        for (int other = sub; other < p.batch; other += G) {
          if (other == b) continue;
          const int os = s_source[other];
          if (s_active_src[other]) {
            conflict |= (f == os) || (HAS_ALIGN && has_d && (d == os));
          }
          if (!s_count[other]) continue;
          const int of = s_final[other];
          if constexpr (HAS_ALIGN) {
            const int od = s_boundary[other];
            const bool has_od = s_bc[other] > 0;
            conflict |= (f == os) || (f == of) || (has_od && (f == od)) ||
                        (has_d && ((d == os) || (d == of) || (has_od && (d == od)))) ||
                        (src == of) || (has_od && (src == od));
          } else {
            conflict |= (f == os);
          }
        }
      }
      // Reduce conflict across the G contiguous lanes inside the same warp
      // using unconditional width=32 shuffles (zero __ppukernelstub).
      int ci = conflict ? 1 : 0;
      const int x1 = __shfl_xor_sync(0xffffffffu, ci, 1, 32);
      if (G >= 2) ci |= x1;
      const int x2 = __shfl_xor_sync(0xffffffffu, ci, 2, 32);
      if (G >= 4) ci |= x2;
      const int x4 = __shfl_xor_sync(0xffffffffu, ci, 4, 32);
      if (G >= 8) ci |= x4;
      const int x8 = __shfl_xor_sync(0xffffffffu, ci, 8, 32);
      if (G >= 16) ci |= x8;
      const int x16 = __shfl_xor_sync(0xffffffffu, ci, 16, 32);
      if (G >= 32) ci |= x16;
      conflict = (ci != 0);
      if (sub == 0 && b < p.capacity) {
        plan[b] = conflict ? 0 : c;
        plan[p.capacity + b] = conflict ? 0 : s_final[b];
        plan[2 * p.capacity + b] = conflict ? 0 : (HAS_ALIGN ? s_boundary[b] : 0);
        plan[3 * p.capacity + b] = conflict ? 0 : (HAS_ALIGN ? s_bc[b] : 0);
      }
    }
    (void)lane;
    return;
  }

  for (int b = tid; b < p.capacity; b += 256) {
    const int c = s_count[b];
    bool conflict = false;
    if (c) {
      const int f = s_final[b];
      const int src = s_source[b];
      const int d = HAS_ALIGN ? s_boundary[b] : 0;
      const bool has_d = HAS_ALIGN && (s_bc[b] > 0);
      for (int other = 0; other < p.batch; ++other) {
        if (other == b) continue;
        const int os = s_source[other];
        if (s_active_src[other]) {
          conflict |= (f == os) || (HAS_ALIGN && has_d && (d == os));
        }
        if (!s_count[other]) continue;
        const int of = s_final[other];
        if constexpr (HAS_ALIGN) {
          const int od = s_boundary[other];
          const bool has_od = s_bc[other] > 0;
          conflict |= (f == os) || (f == of) || (has_od && (f == od)) ||
                      (has_d && ((d == os) || (d == of) || (has_od && (d == od)))) ||
                      (src == of) || (has_od && (src == od));
        } else {
          // Without align, final == source for every active row.
          conflict |= (f == os);
        }
      }
    }
    plan[b] = conflict ? 0 : c;
    plan[p.capacity + b] = conflict ? 0 : s_final[b];
    plan[2 * p.capacity + b] = conflict ? 0 : (HAS_ALIGN ? s_boundary[b] : 0);
    plan[3 * p.capacity + b] = conflict ? 0 : (HAS_ALIGN ? s_bc[b] : 0);
  }
}
}  // namespace

void launch_commit_plan(PlanInputs inputs, int* candidate, int* plan,
                        hggcStream_t stream) {
  if (!inputs.capacity) return;
  if (inputs.capacity <= 512 && current_device_is_ppu15()) {
    if (inputs.block_size != 0 && inputs.batch >= 48) {
      // For align mode at B >= 48, 2-kernel parallel protect_plan gives
      // B CTAs across all 39 CUs (~15us vs 45us single-CTA).
      const int blocks = (inputs.capacity + 127) / 128;
      build_plan<<<blocks, 128, 0, stream>>>(inputs, candidate);
      protect_plan<true, true><<<inputs.capacity, 128, 0, stream>>>(
          inputs, candidate, plan);
      return;
    }
    if (inputs.block_size != 0)
      build_and_protect_plan<true><<<1, 256, 0, stream>>>(inputs, plan);
    else
      build_and_protect_plan<false><<<1, 256, 0, stream>>>(inputs, plan);
    return;
  }
  const int blocks = (inputs.capacity + 127) / 128;
  build_plan<<<blocks, 128, 0, stream>>>(inputs, candidate);
  if (inputs.batch >= 32 && current_device_is_ppu15()) {
    protect_plan<true, true><<<inputs.capacity, 128, 0, stream>>>(
        inputs, candidate, plan);
  } else {
    protect_plan<false><<<blocks, 128, 0, stream>>>(inputs, candidate, plan);
  }
}
}  // namespace pla::kda_mtp
