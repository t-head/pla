// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gdn_replayssm_sglang_abi.h"

#include <cassert>

namespace pla::gdn_replayssm {
namespace {

constexpr int SGLANG_METADATA_THREADS = 256;

// The common path passes only the pointers and bounds each kernel needs.
template <class FlushT>
__global__ __launch_bounds__(SGLANG_METADATA_THREADS) void sglang_cursors_i32_kernel(
    int32_t* __restrict__ write_pos, int32_t* __restrict__ cache_base, FlushT* __restrict__ is_flush,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ replay_indices,
    const int32_t* __restrict__ state_indices, int batch, int replay_slots, int null_slot, int max_steps, int capacity,
    int buffer_len, int flush_threshold) {
  for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < batch; row += gridDim.x * blockDim.x) {
    if (state_indices[row] <= null_slot) continue;
    const int replay = replay_indices[row];
    assert(replay >= 0 && replay < replay_slots);
    const int accepted = num_accepted[row];
    const int pos = write_pos[replay];
    const int base = cache_base[replay];
    const bool flush = is_flush[replay] != 0;
    assert(accepted >= 0 && accepted <= max_steps && pos >= 0 && pos <= capacity &&
           base >= 0 && base < buffer_len);
    const int next = flush ? accepted : pos + accepted;
    assert(next <= capacity);
    cache_base[replay] = flush && accepted > 0 ? (base + pos) & (buffer_len - 1) : base;
    write_pos[replay] = next;
    is_flush[replay] = static_cast<FlushT>(next > flush_threshold);
  }
}

template <class FlushT>
__global__ __launch_bounds__(SGLANG_METADATA_THREADS) void sglang_finish_i32_kernel(
    const int32_t* __restrict__ state_indices, const int32_t* __restrict__ replay_indices,
    int32_t* __restrict__ write_pos, int32_t* __restrict__ cache_base, FlushT* __restrict__ is_flush,
    int batch, int state_slots, int replay_slots, int null_slot, int capacity) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= batch) return;
  const int slot = state_indices[row], replay = replay_indices[row];
  if (slot <= null_slot) return;
  assert(slot >= 0 && slot < state_slots && replay >= 0 && replay < replay_slots);
  const bool flush = is_flush[replay] != 0;
  const int pos = write_pos[replay], base = cache_base[replay];
  if (!flush) return;
  assert(pos >= 0 && pos <= capacity && base >= 0);
  cache_base[replay] = ((base & (capacity - 1)) + pos) & (capacity - 1);
  write_pos[replay] = 0;
  is_flush[replay] = static_cast<FlushT>(0);
}

inline bool contiguous_metadata(const Tensor& tensor, DType dtype) {
  return tensor.dtype == dtype && tensor.stride[0] == 1;
}

inline bool can_fuse_contiguous_sglang_cursors_finish(const Cursors& p) {
  return contiguous_metadata(p.wp, I32) &&
         contiguous_metadata(p.base, I32) && p.flush.stride[0] == 1 &&
         (p.flush.dtype == I8 || p.flush.dtype == I32) &&
         contiguous_metadata(p.accepted, I32) && contiguous_metadata(p.replay, I32) &&
         contiguous_metadata(p.slots, I32) && p.buffer_len == p.capacity;
}

template <class FlushT>
__device__ __forceinline__ void finish_sglang_cursors_i32_range(
    int32_t* __restrict__ write_pos, int32_t* __restrict__ cache_base, FlushT* __restrict__ is_flush,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ replay_indices,
    const int32_t* __restrict__ state_indices, int batch, int state_slots, int replay_slots,
    int null_slot, int max_steps, int capacity, int flush_threshold, ConvScatterOut conv,
    int start, int stride) {
  for (int row = start; row < batch; row += stride) {
    const int slot = state_indices[row];
    if (conv.slots) conv.slots[row] = slot <= null_slot ? -1 : slot;
    if (conv.track_steps) {
      const int trg = conv.track_in[row];
      const bool inactive = (slot <= null_slot) || (null_slot >= 0 && trg <= null_slot);
      conv.track_steps[row] = inactive ? -1 : conv.steps_in[row];
    }
    if (conv.src) conv.src[row] = row;
    if (slot <= null_slot) continue;
    const int replay = replay_indices[row];
    assert(slot >= 0 && slot < state_slots && replay >= 0 && replay < replay_slots);
    const int accepted = num_accepted[row];
    const int pos = write_pos[replay];
    const int base = cache_base[replay];
    const bool flush = is_flush[replay] != 0;
    assert(accepted >= 0 && accepted <= max_steps && pos >= 0 && pos <= capacity &&
           base >= 0 && base < capacity);
    const int next = flush ? accepted : pos + accepted;
    assert(next <= capacity);
    const int next_base = flush && accepted > 0 ? (base + pos) & (capacity - 1) : base;
    if (next > flush_threshold) {
      cache_base[replay] = (next_base + next) & (capacity - 1);
      write_pos[replay] = 0;
      is_flush[replay] = static_cast<FlushT>(0);
    } else {
      cache_base[replay] = next_base;
      write_pos[replay] = next;
      is_flush[replay] = static_cast<FlushT>(0);
    }
  }
}

template <class FlushT>
__device__ __forceinline__ void finish_sglang_cursors_i32(
    int32_t* __restrict__ write_pos, int32_t* __restrict__ cache_base, FlushT* __restrict__ is_flush,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ replay_indices,
    const int32_t* __restrict__ state_indices, int batch, int state_slots, int replay_slots,
    int null_slot, int max_steps, int capacity, int flush_threshold, ConvScatterOut conv) {
  finish_sglang_cursors_i32_range(
      write_pos, cache_base, is_flush, num_accepted, replay_indices, state_indices,
      batch, state_slots, replay_slots, null_slot, max_steps, capacity, flush_threshold, conv,
      blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

template <class FlushT>
__global__ __launch_bounds__(SGLANG_METADATA_THREADS) void sglang_cursors_finish_i32_kernel(
    int32_t* __restrict__ write_pos, int32_t* __restrict__ cache_base, FlushT* __restrict__ is_flush,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ replay_indices,
    const int32_t* __restrict__ state_indices, int batch, int state_slots, int replay_slots,
    int null_slot, int max_steps, int capacity, int flush_threshold, ConvScatterOut conv) {
  finish_sglang_cursors_i32(write_pos, cache_base, is_flush, num_accepted, replay_indices, state_indices,
                            batch, state_slots, replay_slots, null_slot, max_steps, capacity, flush_threshold, conv);
}

__global__ __launch_bounds__(SGLANG_METADATA_THREADS) void sglang_conv_scatter_prep_kernel(
    const int32_t* __restrict__ state_indices, int batch, int null_slot, ConvScatterOut conv) {
  for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < batch; row += gridDim.x * blockDim.x) {
    const int slot = state_indices[row];
    if (conv.slots) conv.slots[row] = slot <= null_slot ? -1 : slot;
    if (conv.track_steps) {
      const int trg = conv.track_in[row];
      const bool inactive = (slot <= null_slot) || (null_slot >= 0 && trg <= null_slot);
      conv.track_steps[row] = inactive ? -1 : conv.steps_in[row];
    }
    if (conv.src) conv.src[row] = row;
  }
}

inline bool launch_contiguous_sglang_cursors(const Cursors& p, hggcStream_t stream) {
  if (!contiguous_metadata(p.wp, I32) ||
      !contiguous_metadata(p.base, I32) || p.flush.stride[0] != 1 ||
      (p.flush.dtype != I8 && p.flush.dtype != I32) ||
      !contiguous_metadata(p.accepted, I32) || !contiguous_metadata(p.replay, I32) ||
      !contiguous_metadata(p.slots, I32))
    return false;
  const int flush_threshold = p.fold_every_commit ? 0 : p.capacity - 2 * p.max_steps;
  const int threads = p.batch <= 32 ? 32 : (p.batch <= 256 ? 64 : 256);
  const int blocks = p.batch <= 256 ? 1 : (p.batch + threads - 1) / threads;
  if (p.flush.dtype == I8) {
    sglang_cursors_i32_kernel<int8_t><<<blocks, threads, 0, stream>>>(
        static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
        static_cast<int8_t*>(p.flush.data), static_cast<const int32_t*>(p.accepted.data),
        static_cast<const int32_t*>(p.replay.data), static_cast<const int32_t*>(p.slots.data),
        p.batch, p.replay_slots, p.null_slot,
        p.max_steps, p.capacity, p.buffer_len, flush_threshold);
  } else {
    sglang_cursors_i32_kernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
        static_cast<int32_t*>(p.flush.data), static_cast<const int32_t*>(p.accepted.data),
        static_cast<const int32_t*>(p.replay.data), static_cast<const int32_t*>(p.slots.data),
        p.batch, p.replay_slots, p.null_slot,
        p.max_steps, p.capacity, p.buffer_len, flush_threshold);
  }
  return true;
}

inline bool launch_contiguous_sglang_finish(const Commit& p, hggcStream_t stream) {
  if (!contiguous_metadata(p.wp, I32) ||
      !contiguous_metadata(p.base, I32) || p.flush.stride[0] != 1 ||
      (p.flush.dtype != I8 && p.flush.dtype != I32) ||
      !contiguous_metadata(p.slots, I32) || !contiguous_metadata(p.replay, I32))
    return false;
  const int threads = p.batch <= 32 ? 32 : (p.batch <= 256 ? 64 : 256);
  const int blocks = (p.batch + threads - 1) / threads;
  if (p.flush.dtype == I8) {
    sglang_finish_i32_kernel<int8_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(p.slots.data), static_cast<const int32_t*>(p.replay.data),
        static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
        static_cast<int8_t*>(p.flush.data), p.batch, p.state_slots, p.replay_slots, p.null_slot,
        p.capacity);
  } else {
    sglang_finish_i32_kernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(p.slots.data), static_cast<const int32_t*>(p.replay.data),
        static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
        static_cast<int32_t*>(p.flush.data), p.batch, p.state_slots, p.replay_slots, p.null_slot,
        p.capacity);
  }
  return true;
}

inline void launch_contiguous_sglang_cursors_finish(const Cursors& p, int state_slots, hggcStream_t stream,
                                                   ConvScatterOut conv = {}) {
  const int flush_threshold = p.fold_every_commit ? 0 : p.capacity - 2 * p.max_steps;
  const int threads = p.batch <= 32 ? 32 : (p.batch <= 256 ? 64 : 256);
  const int blocks = p.batch <= 1024 ? 1 : (p.batch + threads - 1) / threads;
  if (p.flush.dtype == I8) {
    sglang_cursors_finish_i32_kernel<int8_t><<<blocks, threads, 0, stream>>>(
        static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
        static_cast<int8_t*>(p.flush.data), static_cast<const int32_t*>(p.accepted.data),
        static_cast<const int32_t*>(p.replay.data), static_cast<const int32_t*>(p.slots.data),
        p.batch, state_slots, p.replay_slots, p.null_slot, p.max_steps, p.capacity, flush_threshold, conv);
  } else {
    sglang_cursors_finish_i32_kernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
        static_cast<int32_t*>(p.flush.data), static_cast<const int32_t*>(p.accepted.data),
        static_cast<const int32_t*>(p.replay.data), static_cast<const int32_t*>(p.slots.data),
        p.batch, state_slots, p.replay_slots, p.null_slot, p.max_steps, p.capacity, flush_threshold, conv);
  }
}

inline void launch_contiguous_sglang_conv_scatter_prep(const Cursors& p, ConvScatterOut conv, hggcStream_t stream) {
  if (!conv.slots && !conv.track_steps && !conv.src) return;
  const int threads = p.batch <= 32 ? 32 : (p.batch <= 256 ? 64 : 256);
  const int blocks = p.batch <= 1024 ? 1 : (p.batch + threads - 1) / threads;
  sglang_conv_scatter_prep_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const int32_t*>(p.slots.data), p.batch, p.null_slot, conv);
}

__device__ __forceinline__ int64_t read_conv_index(const ConvIndexArg& arg, int row) {
  return arg.is_i64 ? static_cast<const int64_t*>(arg.data)[row * arg.stride]
                    : static_cast<int64_t>(static_cast<const int32_t*>(arg.data)[row * arg.stride]);
}

template <class ElemT, bool TrackPass, int KM1>
__device__ __forceinline__ void scatter_conv_window(const ConvScatterParams& p) {
  const int i_req = blockIdx.x;
  const int64_t i_layer = blockIdx.y;
  const int64_t primary = read_conv_index(p.dst_idx, i_req);
  if (primary <= p.null_slot) return;
  const int64_t slot = TrackPass ? read_conv_index(p.track_idx, i_req) : primary;
  const int64_t step = read_conv_index(TrackPass ? p.track_step : p.step_idx, i_req);
  if (slot < 0 || slot <= p.null_slot || slot >= p.dst_req_size ||
      step < 0 || step >= p.src_step_size) return;
  const int64_t s_i = p.src_idx.data ? read_conv_index(p.src_idx, i_req) : int64_t(i_req);
  if (s_i < 0 || s_i >= p.src_req_size) return;

  const ElemT* __restrict__ src_ptr = static_cast<const ElemT*>(p.src) +
      i_layer * p.src_s0 + s_i * p.src_s1;
  ElemT* __restrict__ dst_layer = static_cast<ElemT*>(p.dst) + i_layer * p.dst_s0;
  const int km1 = (KM1 > 0) ? KM1 : p.km1;
  const int64_t total_elems = int64_t(p.dim) * km1;
  const int64_t start = int64_t(blockIdx.z) * blockDim.x + threadIdx.x;
  const int64_t grid_stride = int64_t(gridDim.z) * blockDim.x;
  for (int64_t e = start; e < total_elems; e += grid_stride) {
    const int64_t d = e / km1;
    const int64_t w = e % km1;
    const int64_t src_inner = d * p.src_s3 + w * p.src_s4;
    const int64_t dst_inner = d * p.dst_s2 + w * p.dst_s3;
    dst_layer[slot * p.dst_s1 + dst_inner] = src_ptr[step * p.src_s2 + src_inner];
  }
}

template <class ElemT, bool TrackPass, int KM1>
__global__ void sglang_conv_window_scatter_kernel(ConvScatterParams p) {
  scatter_conv_window<ElemT, TrackPass, KM1>(p);
}

template <class VecT>
__device__ __forceinline__ void copy_conv_vec(VecT* __restrict__ dst, const VecT* __restrict__ src,
                                              int64_t vecs, int64_t start, int64_t grid_stride) {
  int64_t idx = start;
  const int64_t step4 = grid_stride * 4;
  for (; idx + grid_stride * 3 < vecs; idx += step4) {
    const VecT v0 = src[idx];
    const VecT v1 = src[idx + grid_stride];
    const VecT v2 = src[idx + grid_stride * 2];
    const VecT v3 = src[idx + grid_stride * 3];
    dst[idx] = v0;
    dst[idx + grid_stride] = v1;
    dst[idx + grid_stride * 2] = v2;
    dst[idx + grid_stride * 3] = v3;
  }
  for (; idx < vecs; idx += grid_stride) {
    dst[idx] = src[idx];
  }
}

template <class VecT, bool TrackPass>
__device__ __forceinline__ void scatter_conv_window_vec(const ConvScatterParams& p, int64_t vecs) {
  const int i_req = blockIdx.x;
  const int64_t i_layer = blockIdx.y;
  const int64_t primary = read_conv_index(p.dst_idx, i_req);
  if (primary <= p.null_slot) return;
  const int64_t slot = TrackPass ? read_conv_index(p.track_idx, i_req) : primary;
  const int64_t step = read_conv_index(TrackPass ? p.track_step : p.step_idx, i_req);
  if (slot < 0 || slot <= p.null_slot || slot >= p.dst_req_size ||
      step < 0 || step >= p.src_step_size) return;
  const int64_t s_i = p.src_idx.data ? read_conv_index(p.src_idx, i_req) : int64_t(i_req);
  if (s_i < 0 || s_i >= p.src_req_size) return;

  const int64_t src_byte_off = (i_layer * p.src_s0 + s_i * p.src_s1 + step * p.src_s2) * p.elem_bytes;
  const int64_t dst_byte_off = (i_layer * p.dst_s0 + slot * p.dst_s1) * p.elem_bytes;
  const VecT* __restrict__ src_ptr = reinterpret_cast<const VecT*>(static_cast<const char*>(p.src) + src_byte_off);
  VecT* __restrict__ dst_ptr = reinterpret_cast<VecT*>(static_cast<char*>(p.dst) + dst_byte_off);
  const int64_t start = int64_t(blockIdx.z) * blockDim.x + threadIdx.x;
  const int64_t grid_stride = int64_t(gridDim.z) * blockDim.x;
  copy_conv_vec(dst_ptr, src_ptr, vecs, start, grid_stride);
}

template <class VecT, bool TrackPass>
__global__ void sglang_conv_window_scatter_vec_kernel(ConvScatterParams p, int64_t vecs) {
  scatter_conv_window_vec<VecT, TrackPass>(p, vecs);
}

// A single request has no cross-request aliases. The same thread writes
// each element in both passes, so a valid track always wins a tie.
// The extra CTA only updates cursors, which cannot alias the scatter.
template <class ElemT>
__global__ void finish_and_scatter_single_kernel(Cursors c, int state_slots, ConvScatterParams p) {
  if (blockIdx.y == p.layers) {
    if (blockIdx.z == 0) {
      const int threshold = c.fold_every_commit ? 0 : c.capacity - 2 * c.max_steps;
      finish_sglang_cursors_i32(
          static_cast<int32_t*>(c.wp.data), static_cast<int32_t*>(c.base.data),
          static_cast<int8_t*>(c.flush.data), static_cast<const int32_t*>(c.accepted.data),
          static_cast<const int32_t*>(c.replay.data), static_cast<const int32_t*>(c.slots.data),
          c.batch, state_slots, c.replay_slots, c.null_slot, c.max_steps, c.capacity, threshold, {});
    }
    return;
  }
  scatter_conv_window<ElemT, false, 3>(p);
  scatter_conv_window<ElemT, true, 3>(p);
}

template <class VecT>
__global__ void finish_and_scatter_single_vec_kernel(Cursors c, int state_slots, ConvScatterParams p, int64_t vecs) {
  if (blockIdx.y == p.layers) {
    if (blockIdx.z == 0) {
      const int threshold = c.fold_every_commit ? 0 : c.capacity - 2 * c.max_steps;
      finish_sglang_cursors_i32(
          static_cast<int32_t*>(c.wp.data), static_cast<int32_t*>(c.base.data),
          static_cast<int8_t*>(c.flush.data), static_cast<const int32_t*>(c.accepted.data),
          static_cast<const int32_t*>(c.replay.data), static_cast<const int32_t*>(c.slots.data),
          c.batch, state_slots, c.replay_slots, c.null_slot, c.max_steps, c.capacity, threshold, {});
    }
    return;
  }
  scatter_conv_window_vec<VecT, false>(p, vecs);
  scatter_conv_window_vec<VecT, true>(p, vecs);
}

template <class VecT>
__global__ void finish_and_scatter_notrack_vec_kernel(Cursors c, int state_slots, ConvScatterParams p, int64_t vecs) {
  if (blockIdx.y == p.layers) {
    if (blockIdx.x == 0 && blockIdx.z == 0) {
      const int threshold = c.fold_every_commit ? 0 : c.capacity - 2 * c.max_steps;
      finish_sglang_cursors_i32_range(
          static_cast<int32_t*>(c.wp.data), static_cast<int32_t*>(c.base.data),
          static_cast<int8_t*>(c.flush.data), static_cast<const int32_t*>(c.accepted.data),
          static_cast<const int32_t*>(c.replay.data), static_cast<const int32_t*>(c.slots.data),
          c.batch, state_slots, c.replay_slots, c.null_slot, c.max_steps, c.capacity, threshold, {},
          threadIdx.x, blockDim.x);
    }
    return;
  }
  scatter_conv_window_vec<VecT, false>(p, vecs);
}

template <class ElemT, int KM1>
__global__ void finish_and_scatter_notrack_kernel(Cursors c, int state_slots, ConvScatterParams p) {
  if (blockIdx.y == p.layers) {
    if (blockIdx.x == 0 && blockIdx.z == 0) {
      const int threshold = c.fold_every_commit ? 0 : c.capacity - 2 * c.max_steps;
      finish_sglang_cursors_i32_range(
          static_cast<int32_t*>(c.wp.data), static_cast<int32_t*>(c.base.data),
          static_cast<int8_t*>(c.flush.data), static_cast<const int32_t*>(c.accepted.data),
          static_cast<const int32_t*>(c.replay.data), static_cast<const int32_t*>(c.slots.data),
          c.batch, state_slots, c.replay_slots, c.null_slot, c.max_steps, c.capacity, threshold, {},
          threadIdx.x, blockDim.x);
    }
    return;
  }
  scatter_conv_window<ElemT, false, KM1>(p);
}

inline int conv_scatter_vec_bytes(const ConvScatterParams& p) {
  if (p.dst_s3 != 1 || p.src_s4 != 1 || p.dst_s2 != p.km1 || p.src_s3 != p.km1) return 0;
  const uintptr_t addrs = reinterpret_cast<uintptr_t>(p.src) | reinterpret_cast<uintptr_t>(p.dst);
  const int64_t total_elems = int64_t(p.dim) * p.km1;
  const int e = p.elem_bytes;
  auto aligned = [&](int vec_bytes) -> bool {
    if (e <= 0 || e > vec_bytes || (vec_bytes % e) != 0) return false;
    const int ve = vec_bytes / e;
    return (addrs & (vec_bytes - 1)) == 0 &&
           (total_elems % ve) == 0 &&
           (p.src_s0 % ve) == 0 && (p.src_s1 % ve) == 0 && (p.src_s2 % ve) == 0 &&
           (p.dst_s0 % ve) == 0 && (p.dst_s1 % ve) == 0;
  };
  if (aligned(16)) return 16;
  if (aligned(8)) return 8;
  if (aligned(4)) return 4;
  return 0;
}

inline dim3 conv_scatter_vec_grid(int batch, int layers, int64_t vecs, int& threads) {
  threads = vecs <= 32 ? 32 : (vecs <= 64 ? 64 : 256);
  const int64_t max_bz = (vecs + threads - 1) / threads;
  const int64_t base_ctas = int64_t(batch) * layers;
  const int64_t target_bz = base_ctas >= 512 ? 1 : (base_ctas >= 128 ? 2 : (base_ctas >= 32 ? 4 : 8));
  int64_t bz = max_bz < target_bz ? max_bz : target_bz;
  if (bz < 1) bz = 1;
  if (bz > 65535) bz = 65535;
  return dim3(batch, layers, static_cast<unsigned>(bz));
}

template <class ElemT, bool TrackPass>
inline void launch_conv_scatter_km1(const ConvScatterParams& p, dim3 grid, int threads, hggcStream_t stream) {
  if (p.km1 == 3) {
    sglang_conv_window_scatter_kernel<ElemT, TrackPass, 3><<<grid, threads, 0, stream>>>(p);
  } else {
    sglang_conv_window_scatter_kernel<ElemT, TrackPass, 0><<<grid, threads, 0, stream>>>(p);
  }
}

template <class ElemT>
inline void launch_conv_scatter_typed(const ConvScatterParams& p, dim3 grid, int threads, hggcStream_t stream) {
  // A track destination can also be another request's primary destination.
  // Preserve the original scatter order across CTAs without host reads.
  launch_conv_scatter_km1<ElemT, false>(p, grid, threads, stream);
  if (p.has_track) launch_conv_scatter_km1<ElemT, true>(p, grid, threads, stream);
}

template <class VecT>
inline void launch_conv_scatter_vec_typed(const ConvScatterParams& p, int64_t vecs, hggcStream_t stream) {
  int threads = 256;
  const dim3 grid = conv_scatter_vec_grid(p.batch, p.layers, vecs, threads);
  sglang_conv_window_scatter_vec_kernel<VecT, false><<<grid, threads, 0, stream>>>(p, vecs);
  if (p.has_track) {
    sglang_conv_window_scatter_vec_kernel<VecT, true><<<grid, threads, 0, stream>>>(p, vecs);
  }
}

inline void launch_sglang_conv_scatter_impl(const ConvScatterParams& p, hggcStream_t stream) {
  const int64_t total_elems = int64_t(p.dim) * p.km1;
  if (p.batch <= 0 || p.layers <= 0 || total_elems <= 0) return;
  const int vec_bytes = conv_scatter_vec_bytes(p);
  if (vec_bytes > 0) {
    const int64_t vecs = (total_elems * p.elem_bytes) / vec_bytes;
    if (vec_bytes == 16) launch_conv_scatter_vec_typed<uint4>(p, vecs, stream);
    else if (vec_bytes == 8) launch_conv_scatter_vec_typed<uint2>(p, vecs, stream);
    else launch_conv_scatter_vec_typed<uint32_t>(p, vecs, stream);
    return;
  }
  const int threads = total_elems <= 32 ? 32 : (total_elems <= 64 ? 64 : 256);
  const int64_t blocks_z = (total_elems + threads - 1) / threads;
  const dim3 grid(p.batch, p.layers, static_cast<unsigned>(blocks_z > 65535 ? 65535 : blocks_z));
  if (p.elem_bytes == 2) launch_conv_scatter_typed<uint16_t>(p, grid, threads, stream);
  else if (p.elem_bytes == 4) launch_conv_scatter_typed<uint32_t>(p, grid, threads, stream);
  else if (p.elem_bytes == 1) launch_conv_scatter_typed<uint8_t>(p, grid, threads, stream);
  else launch_conv_scatter_typed<uint64_t>(p, grid, threads, stream);
}

}  // namespace
}  // namespace pla::gdn_replayssm
