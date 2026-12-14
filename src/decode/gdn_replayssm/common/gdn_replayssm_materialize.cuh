// SPDX-License-Identifier: Apache-2.0
#pragma once

struct MaterializeRange {
  int64_t source, replay, target, start, count, buffer;
  bool active;
};

__device__ __forceinline__ int64_t work_item(const Tensor& t, int row, int column) {
  const int64_t offset = row * t.stride[0] + column * t.stride[1];
  return t.dtype == I64 ? static_cast<const int64_t*>(t.data)[offset] :
                          static_cast<const int32_t*>(t.data)[offset];
}

__device__ __forceinline__ int materialize_rows(const Materialize& p) {
  if (!p.n_items.data) return p.batch;
  const int64_t count = index(p.n_items, 0);
  assert(count >= 0 && count <= p.batch);
  return count >= 0 && count <= p.batch ? int(count) : 0;
}

__device__ __forceinline__ MaterializeRange materialize_range(const Materialize& p, int row) {
  MaterializeRange w{};
  if (p.items.data) {
    w.source = w.replay = work_item(p.items, row, 1);
    w.count = work_item(p.items, row, 2);
    w.buffer = work_item(p.items, row, 3);
  } else {
    w.source = index(p.state_indices, row);
    if (w.source <= p.null_slot) return w;
    w.replay = index(p.replay_indices, row);
    const int64_t metadata = p.metadata_indices.data ? index(p.metadata_indices, row) : row;
    assert(metadata >= 0 && metadata < p.metadata_slots);
    if (p.enabled.data && !index(p.enabled, metadata)) return w;
    w.count = index(p.lengths, metadata);
    w.start = p.starts.data ? index(p.starts, metadata) : 0;
    w.buffer = p.buffers.data ? index(p.buffers, metadata) : 0;
  }
  if (w.source <= p.null_slot) return w;
  w.target = p.targets.data ? index(p.targets, row) : w.source;
  if (w.target <= p.null_slot) return w;
  assert(w.source >= 0 && w.source < p.state_slots && w.target >= 0 && w.target < p.state_slots);
  assert(w.replay >= 0 && w.replay < p.replay_slots);
  assert(w.start >= 0 && w.start < p.capacity && w.count >= 0 && w.count <= p.capacity);
  assert(p.format == CompactDKG || w.start + w.count <= p.capacity);
  assert(p.format == CachedUKG ? w.buffer >= 0 && w.buffer < 2 : w.buffer == 0);
  if (p.overflow_steps > 0 && w.count + p.overflow_steps <= p.capacity) return w;
  w.active = w.count > 0 || w.source != w.target;
  return w;
}

__device__ __forceinline__ int materialize_position(const Materialize& p,
                                                   const MaterializeRange& w, int t) {
  return p.format == CompactDKG ? int((w.start + t) & (p.capacity - 1)) : int(w.start + t);
}

__device__ __forceinline__ int64_t history_vector_offset(const Materialize& p, const Tensor& t,
                                                        int layer, const MaterializeRange& w,
                                                        int head, int position, int channel) {
  int64_t offset = layer * t.stride[0] + w.replay * t.stride[1];
  if (p.format == CachedUKG)
    return offset + w.buffer * t.stride[2] + position * t.stride[3] +
           head * t.stride[4] + channel * t.stride[5];
  return offset + head * t.stride[2] + position * t.stride[3] + channel * t.stride[4];
}

__device__ __forceinline__ int64_t history_gate_offset(const Materialize& p, const Tensor& t,
                                                      int layer, const MaterializeRange& w,
                                                      int head, int position) {
  const int64_t offset = layer * t.stride[0] + w.replay * t.stride[1];
  if (p.format == CachedUKG)
    return offset + w.buffer * t.stride[2] + head * t.stride[3] + position * t.stride[4];
  return offset + head * t.stride[2] + position * t.stride[3];
}

template <class S>
__device__ __forceinline__ S* materialize_state(const Materialize& p, int layer, int64_t slot) {
  if (p.descriptors.data) {
    const auto* desc = static_cast<const int64_t*>(p.descriptors.data) + layer * p.descriptors.stride[0];
    assert(desc[0] != 0 && desc[1] >= int64_t(p.value_heads) * p.value_dim * p.key_dim);
    return reinterpret_cast<S*>(desc[0]) + slot * desc[1];
  }
  return static_cast<S*>(p.state.data) + layer * p.state.stride[0] + slot * p.state.stride[1];
}

// Each CTA loads a head's keys once and reuses them across its V tiles. The active
// prefix stays on device and may change between replays of the same graph.
template <class S, int V>
__global__ __launch_bounds__(128) void materialize_cached_kernel(Materialize p) {
  constexpr int K = 128, T = 16, E = sizeof(uint4) / sizeof(S);
  constexpr int U = T * V / 128;  // One group of adjacent values per thread.
  const int tid = threadIdx.x, warp = tid / 32;
  const int t = tid * U / V, v = tid * U % V;
  // The host limits both factors to 65535. The product and final grid stride fit in uint32.
  const unsigned heads = p.layers * p.value_heads;
  const unsigned work = materialize_rows(p) * heads;
  // Pad each operand row by one vector to separate shared-memory banks.
  constexpr int KP = K + 8, VP = V + 8;
  __shared__ __align__(32) BF keys[T * KP], hi[T * VP], lo[T * VP];
  __shared__ __align__(32) float delta[V * K];

  // Use the active count, not the captured batch size. Sparse replays split
  // each head across V tiles. With enough heads, one block handles all tiles.
  constexpr unsigned tiles = K / V;
  const bool reuse = work >= gridDim.x;
  const unsigned first = reuse ? blockIdx.x : blockIdx.x / tiles;
  const unsigned stride = reuse ? gridDim.x : gridDim.x / tiles;
  const int start = reuse ? 0 : blockIdx.x % tiles * V;
  const int step_v = reuse ? V : K;

  for (unsigned i = first; i < work; i += stride) {
    const int row = i / heads, head = i % heads;
    const MaterializeRange w = materialize_range(p, row);
    if (!w.active) continue;
    const int layer = head / p.value_heads, hv = head % p.value_heads;
    const int h = hv / (p.value_heads / p.heads);
    const int64_t gate = history_gate_offset(p, p.gates, layer, w, hv, 0);
    const float last = read<float>(p.gates, gate + w.count - 1);
    const BF* kptr = static_cast<const BF*>(p.keys.data) +
                     history_vector_offset(p, p.keys, layer, w, h, 0, 0);
    const BF* uptr = static_cast<const BF*>(p.values.data) +
                     history_vector_offset(p, p.values, layer, w, hv, 0, 0);
    S* state = materialize_state<S>(p, layer, w.source) + hv * p.value_dim * K;
    const bool aligned = (reinterpret_cast<uintptr_t>(state) & 15) == 0;
    const float weight = t < w.count ? expf(last - read<float>(p.gates, gate + t)) : 0.f;
    const float decay = expf(last);

    // Mask both operands before the matrix product. Unused history may contain NaNs.
    #pragma unroll
    for (int x = tid; x < T * K / 8; x += 128) {
      const int step = x / (K / 8), k = x % (K / 8) * 8;
      uint4 key = make_uint4(0, 0, 0, 0);
      if (step < w.count) {
        const BF* src = kptr + step * p.keys.stride[3] + k;
        if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) key = *reinterpret_cast<const uint4*>(src);
        else __builtin_memcpy(&key, src, sizeof(uint4));
      }
      reinterpret_cast<uint4*>(keys + step * KP)[k / 8] = key;
    }

    for (int vbase = start; vbase < K; vbase += step_v) {
      S* tile_state = state + vbase * K;
      uint4 old[V / E];
      #pragma unroll
      for (int j = 0; j < V / E; ++j) {
        const int x = j * K + tid;
        if (aligned) old[j] = reinterpret_cast<const uint4*>(tile_state)[x];
        else __builtin_memcpy(&old[j], tile_state + x * E, sizeof(uint4));
      }

      BF values[U]{};
      if (t < w.count)
        __builtin_memcpy(values, uptr + t * p.values.stride[3] + vbase + v, sizeof(values));
      #pragma unroll
      for (int e = 0; e < U; ++e) {
        const int off = t * VP + v + e;
        const float scaled = float(values[e]) * weight;
        hi[off] = BF(scaled);
        lo[off] = BF(scaled - float(hi[off]));
      }
      __syncthreads();

      // Accumulate both BF16 parts of the weighted update in FP32.
      #pragma unroll
      for (int tile = warp; tile < (V / 16) * (K / 16); tile += 4) {
        const int vt = tile / (K / 16) * 16, kt = tile % (K / 16) * 16;
        awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major> a;
        awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::row_major> b;
        awmma::fragment<awmma::accumulator, 16, 16, 16, float> acc;
        awmma::fill_fragment(acc, 0.f);
        awmma::load_matrix_sync(b, keys + kt, KP);
        awmma::load_matrix_sync(a, hi + vt, VP);
        awmma::mma_sync(acc, a, b, acc);
        awmma::load_matrix_sync(a, lo + vt, VP);
        awmma::mma_sync(acc, a, b, acc);
        awmma::store_matrix_sync(delta + vt * K + kt, acc, K, awmma::mem_row_major);
      }
      __syncthreads();

      #pragma unroll
      for (int j = 0; j < V / E; ++j) {
        const int x = j * K + tid;
        S* elements = reinterpret_cast<S*>(&old[j]);
        #pragma unroll
        for (int e = 0; e < E; ++e)
          elements[e] = S(float(elements[e]) * decay + delta[x * E + e]);
        if (aligned) __stcs(reinterpret_cast<uint4*>(tile_state) + x, old[j]);
        else __builtin_memcpy(tile_state + x * E, &old[j], sizeof(uint4));
      }
      __syncthreads();
    }
  }
}

template <class S, int V>
void launch_cached_tiles(const Materialize& p, unsigned heads, hggcStream_t stream) {
  // Bound launch overhead on empty steps while keeping dense updates parallel.
  constexpr unsigned max_head_blocks = 512;
  const unsigned grid = (p.value_dim / V) * (heads < max_head_blocks ? heads : max_head_blocks);
  materialize_cached_kernel<S, V><<<grid, 128, 0, stream>>>(p);
}

template <class S, class C>
__global__ __launch_bounds__(128) void materialize_compact_kernel(Materialize p) {
  const int row = blockIdx.y, layer = blockIdx.z / p.value_heads;
  if (row >= materialize_rows(p)) return;
  const int hv = blockIdx.z % p.value_heads, h = hv / (p.value_heads / p.heads);
  const MaterializeRange w = materialize_range(p, row);
  if (!w.active) return;
  const int tid = threadIdx.x, K = p.key_dim, vbase = blockIdx.x * 8;
  const S* source = materialize_state<S>(p, layer, w.source);
  S* target = materialize_state<S>(p, layer, w.target);
  if (w.count == 0) {
    for (int x = tid; x < 8 * K; x += 128) {
      const int v = vbase + x / K;
      if (v < p.value_dim) {
        const int64_t offset = (hv * int64_t(p.value_dim) + v) * K + x % K;
        target[offset] = source[offset];
      }
    }
    return;
  }
  extern __shared__ float materialize_mem[];
  float* keys = materialize_mem;
  float* hi = keys + p.capacity * K;
  float* lo = hi + p.capacity * 8;
  float* weights = lo + p.capacity * 8;
  float* total_decay = weights + p.capacity;
  for (int x = tid; x < w.count * K; x += 128) {
    const int t = x / K, channel = x % K, pos = materialize_position(p, w, t);
    keys[x] = read<C>(p.keys, history_vector_offset(p, p.keys, layer, w, h, pos, channel));
  }
  if (tid == 0) {
    float total = 0.f;
    if (p.format == CachedUKG) {
      const float origin = w.start > 0 ? read<float>(p.gates,
          history_gate_offset(p, p.gates, layer, w, hv, int(w.start - 1))) : 0.f;
      const float last = read<float>(p.gates,
          history_gate_offset(p, p.gates, layer, w, hv, int(w.start + w.count - 1)));
      for (int t = 0; t < w.count; ++t) {
        const float current = read<float>(p.gates,
            history_gate_offset(p, p.gates, layer, w, hv, int(w.start + t)));
        weights[t] = expf(last - current);
      }
      total = last - origin;
    } else {
      for (int t = w.count - 1; t >= 0; --t) {
        const int pos = materialize_position(p, w, t);
        weights[t] = expf(total);
        total += read<float>(p.gates, history_gate_offset(p, p.gates, layer, w, hv, pos));
      }
    }
    *total_decay = expf(total);
  }
  __syncthreads();
  for (int x = tid; x < w.count * 8; x += 128) {
    const int t = x / 8, v = vbase + x % 8, pos = materialize_position(p, w, t);
    const float value = v < p.value_dim ? read<C>(p.values,
        history_vector_offset(p, p.values, layer, w, hv, pos, v)) : 0.f;
    if (p.residual) {
      const float extra = v < p.value_dim ? read<C>(p.value_residual,
          history_vector_offset(p, p.value_residual, layer, w, hv, pos, v)) : 0.f;
      hi[x] = scaled_fold_value<C>(value, weights[t]);
      lo[x] = scaled_fold_value<C>(extra, weights[t]);
    } else {
      const float scaled = value * weights[t];
      hi[x] = rounded<C>(scaled);
      lo[x] = rounded<C>(scaled - hi[x]);
    }
  }
  __syncthreads();
  for (int x = tid; x < 8 * K; x += 128) {
    const int v = vbase + x / K, k = x % K;
    if (v >= p.value_dim) continue;
    const int64_t offset = (hv * int64_t(p.value_dim) + v) * K + k;
    const float decayed_state = float(source[offset]) * *total_decay;
    if (p.residual) {
      ResidualFold delta;
      for (int t = 0; t < w.count; ++t) {
        const int pos = materialize_position(p, w, t), vo = t * 8 + v - vbase;
        const float extra = read<C>(p.key_residual,
            history_vector_offset(p, p.key_residual, layer, w, h, pos, k));
        delta.add(keys[t * K + k], extra, hi[vo], lo[vo]);
      }
      target[offset] = static_cast<S>(delta.result(decayed_state));
    } else {
      float delta = 0.f;
      for (int t = 0; t < w.count; ++t) {
        const int vo = t * 8 + v - vbase;
        delta += keys[t * K + k] * hi[vo];
        delta += keys[t * K + k] * lo[vo];
      }
      target[offset] = static_cast<S>(decayed_state + delta);
    }
  }
}

template <class S, class C>
__global__ __launch_bounds__(128) void materialize_raw_kernel(Materialize p) {
  const int row = blockIdx.y, layer = blockIdx.z / p.value_heads;
  if (row >= materialize_rows(p)) return;
  const int hv = blockIdx.z % p.value_heads, h = hv / (p.value_heads / p.heads);
  const MaterializeRange w = materialize_range(p, row);
  if (!w.active) return;
  const int tid = threadIdx.x, lane = tid & 3, v = blockIdx.x * 32 + tid / 4, K = p.key_dim;
  const S* source = materialize_state<S>(p, layer, w.source);
  S* target = materialize_state<S>(p, layer, w.target);
  const int64_t offset = (hv * int64_t(p.value_dim) + v) * K;
  if (w.count == 0) {
    if (v < p.value_dim)
      for (int k = lane; k < K; k += 4) target[offset + k] = source[offset + k];
    return;
  }
  float state[64] = {};
  if (v < p.value_dim)
    for (int k = lane, i = 0; k < K; k += 4, ++i) state[i] = float(source[offset + k]);
  extern __shared__ float raw_materialize_mem[];
  float* keys = raw_materialize_mem;
  float* values = keys + K;
  float* scalar = values + 32;
  for (int t = 0; t < w.count; ++t) {
    const int pos = materialize_position(p, w, t);
    for (int k = tid; k < K; k += 128)
      keys[k] = read<C>(p.keys, history_vector_offset(p, p.keys, layer, w, h, pos, k));
    if (tid < 32) {
      const int value_channel = blockIdx.x * 32 + tid;
      values[tid] = value_channel < p.value_dim ? read<C>(p.values,
          history_vector_offset(p, p.values, layer, w, hv, pos, value_channel)) : 0.f;
    }
    if (tid == 0) {
      scalar[0] = expf(read<float>(p.gates, history_gate_offset(p, p.gates, layer, w, hv, pos)));
      scalar[1] = read<float>(p.beta, history_gate_offset(p, p.beta, layer, w, hv, pos));
    }
    __syncthreads();
    if (tid < 32) {
      float square_sum = 0.f;
      for (int k = tid; k < K; k += 32) square_sum += keys[k] * keys[k];
      square_sum = sum_warp(square_sum);
      if (tid == 0) scalar[2] = norm_denominator(square_sum, p.norm_policy, p.epsilon);
    }
    __syncthreads();
    float predicted = 0.f;
    for (int k = lane, i = 0; k < K; k += 4, ++i) {
      state[i] *= scalar[0];
      predicted += state[i] * (keys[k] / scalar[2]);
    }
    predicted = sum_row(predicted);
    const float update = (values[tid / 4] - predicted) * scalar[1];
    for (int k = lane, i = 0; k < K; k += 4, ++i)
      state[i] += (keys[k] / scalar[2]) * update;
    __syncthreads();
  }
  if (v < p.value_dim)
    for (int k = lane, i = 0; k < K; k += 4, ++i)
      target[offset + k] = static_cast<S>(state[i]);
}

template <class S, class C>
void materialize_typed(const Materialize& p, hggcStream_t stream) {
  const int tile_v = p.format == RawWindow ? 32 : 8;
  const size_t bytes = sizeof(float) * (p.format == RawWindow ?
      p.key_dim + 35 : int64_t(p.capacity) * (p.key_dim + 17) + 1);
  if (bytes > 48 * 1024) throw std::invalid_argument("materialize exceeds 48KiB shared memory");
  const dim3 grid((p.value_dim + tile_v - 1) / tile_v, p.batch, p.layers * p.value_heads);
  if (p.format == RawWindow)
    materialize_raw_kernel<S, C><<<grid, 128, bytes, stream>>>(p);
  else
    materialize_compact_kernel<S, C><<<grid, 128, bytes, stream>>>(p);
}
