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
  // Null rows need no valid replay or metadata index.
  w.source = p.items.data ? work_item(p.items, row, 1) : index(p.state_indices, row);
  if (w.source <= p.null_slot) return w;
  w.target = p.targets.data ? index(p.targets, row) : w.source;
  if (w.target <= p.null_slot) return w;
  if (p.items.data) {
    w.replay = w.source;
    w.count = work_item(p.items, row, 2);
    w.buffer = work_item(p.items, row, 3);
  } else {
    const int64_t metadata = p.metadata_indices.data ? index(p.metadata_indices, row) : row;
    assert(metadata >= 0 && metadata < p.metadata_slots);
    if (p.enabled.data && !index(p.enabled, metadata)) return w;
    w.replay = index(p.replay_indices, row);
    w.count = index(p.lengths, metadata);
    w.start = p.starts.data ? index(p.starts, metadata) : 0;
    w.buffer = p.buffers.data ? index(p.buffers, metadata) : 0;
  }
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
// General also handles indexed subranges and out-of-place checkpoints. Keep
// the fixed-width in-place work list specialized for the layered HLM API.
// A short launch encodes the V partition in grid.x. The persistent launch
// (ShortSplits == 0) picks its partition from the device-resident count.
template <class S, int V, bool General, bool Packed = false, unsigned ShortSplits = 0,
          bool TwoPass = true, bool GateCache = false, bool PairRows = false,
          bool StreamState = false>
__global__ __launch_bounds__(128) void materialize_cached_kernel(Materialize p) {
  constexpr int K = 128, T = 16, E = sizeof(uint4) / sizeof(S);
  constexpr int U = T * V / 128;  // One group of adjacent values per thread.
  const int tid = threadIdx.x, warp = tid / 32;
  const int t = tid * U / V, v = tid * U % V;
  // The host limits both factors to 65535. The product and final grid stride fit in uint32.
  const unsigned heads = p.layers * p.value_heads;
  constexpr bool Short = ShortSplits != 0;
  static_assert(!Packed || (!General && V == 32 &&
      (std::is_same_v<S, float> ||
       (!TwoPass && !Short && !GateCache && !PairRows && !StreamState && std::is_same_v<S, BF>))));
  static_assert(!Short || (Packed && TwoPass && (ShortSplits == 1 || ShortSplits == 2)));
  static_assert(!PairRows || (!Short && Packed && TwoPass));
  static_assert(!StreamState || (Packed && TwoPass && GateCache && !Short && !PairRows));
  // The single-batch launch uses y and z directly for the value head
  // and layer. Read the split from the grid to share the loop schedule.
  constexpr bool Single = ShortSplits == 2 && !GateCache;
  constexpr bool StageInput = PairRows;
  unsigned work;
  if constexpr (Packed) {
    const int n = *static_cast<const int32_t*>(p.n_items.data);
    assert(n >= 0 && n <= p.batch);
    if constexpr (Short) {
      if (n < 0 || n > p.batch || (!Single && blockIdx.y >= n)) return;
    }
    // A paired grid already encodes layer and head in z and y.
    work = (n >= 0 && n <= p.batch ? n : 0) * (PairRows ? 1u : heads);
  } else {
    work = materialize_rows(p) * heads;
  }
  if (work == 0) return;
  // Pad operand rows to separate shared-memory banks.
  constexpr int KP = K + 8, VP = V + 8, DP = K + 4;
  constexpr bool use_stripe = Packed && TwoPass;
  __shared__ __align__(32) float stripe_storage[use_stripe ? 16 * DP : 1];
  __shared__ __align__(32) BF key_storage[Packed ? 1 : T * KP], hi[T * VP], lo[T * VP];
  __shared__ __align__(32) float delta[use_stripe ? 1 : V * K];
  static_assert(!use_stripe || sizeof(stripe_storage) >= T * KP * sizeof(BF));
  static_assert(!Packed || use_stripe || sizeof(delta) >= T * KP * sizeof(BF));
  BF* const keys = use_stripe ? reinterpret_cast<BF*>(stripe_storage)
                              : (Packed ? reinterpret_cast<BF*>(delta) : key_storage);

  // Use the active count, not the captured batch size. Sparse replays split
  // each head across V tiles. With enough heads, one block handles all tiles.
  const int width = General ? p.value_dim : K;
  const unsigned tiles = width / V;
  // The narrow in-place launch uses one CTA per (head, tile) at capacity.
  // Reducing n_writes can only remove work from this grid.
  constexpr bool single_tile = Short || (!General && V == 16);
  constexpr unsigned reuse_limit = TwoPass ? 128u : 384u;
  const unsigned threshold = !Packed ? gridDim.x :
      (gridDim.x / 2u < reuse_limit ? gridDim.x / 2u : reuse_limit);
  // StreamState has more than half a grid of heads even for a single
  // active request. Its CTAs always own all four V tiles of a head.
  const bool reuse = StreamState || PairRows || (!single_tile && work >= threshold);
  // A power-of-two split avoids dividing CTA indices by a runtime count.
  const unsigned split_shift = PairRows ? unsigned(work == 1) : Short ? (ShortSplits == 2 ? 1u : 0u) :
      (StreamState || !Packed || !reuse) ? 0u :
      (TwoPass && work <= gridDim.x / 4u ? 2u : (work <= gridDim.x / 2u ? 1u : 0u));
  const unsigned first = Short ? 0u : (reuse ? blockIdx.x >> split_shift : blockIdx.x / tiles);
  const unsigned stride = PairRows ? 2u : (reuse ? gridDim.x >> split_shift : gridDim.x / tiles);
  const int v_count = Single ? int(tiles / gridDim.x) :
      ((Short || reuse) ? int(tiles >> split_shift) : 1);
  const unsigned split_mask = (1u << split_shift) - 1u;
  const int base_tile = (Short || reuse) ? int(blockIdx.x & split_mask) * v_count
                                         : int(blockIdx.x % tiles);
  const int start = base_tile * V;
  const int end_v = start + v_count * V;

  for (unsigned i = first; i < work; i = single_tile ? work : i + stride) {
    const int row = Single ? 0 : (PairRows ? i : (Short ? blockIdx.y : i / heads));
    const int head = Short ? blockIdx.z : i % heads;
    MaterializeRange w{};
    if constexpr (Packed) {
      const auto* item = static_cast<const int32_t*>(p.items.data) + 4 * row;
      const int slot = item[1];
      if (slot <= p.null_slot) continue;
      const int n = item[2], bank = item[3];
      assert(slot >= 0 && slot < p.state_slots && slot < p.replay_slots);
      assert(n >= 0 && n <= T && bank >= 0 && bank < 2);
      if (n == 0) continue;
      w.source = slot;
      w.replay = slot;
      w.count = n;
      w.buffer = bank;
    } else {
      w = materialize_range(p, row);
      if (!w.active) continue;
    }
    const int layer = (PairRows || Single) ? blockIdx.z : head / p.value_heads;
    const int hv = (PairRows || Single) ? blockIdx.y : head % p.value_heads;
    const int h = hv / (p.value_heads / p.heads);
    // HV <= 65535 and width <= 256 keep one head offset inside int32.
    const int offset = hv * width * K;
    S* state;
    if constexpr (Packed)
      state = static_cast<S*>(p.state.data) + layer * p.state.stride[0] + w.source * p.state.stride[1] + offset;
    else
      state = materialize_state<S>(p, layer, w.source) + offset;
    S* target = state;
    if constexpr (General) {
      if (w.target != w.source)
        target = materialize_state<S>(p, layer, w.target) + offset;
      // An empty out-of-place range copies state without reading history.
      if (w.count == 0) {
        for (int vbase = start; vbase < end_v; vbase += V)
          for (int x = tid; x < V * K; x += 128)
            target[vbase * K + x] = state[vbase * K + x];
        continue;
      }
    }
    const int begin = General ? int(w.start) : 0;
    const int64_t history = (int64_t(layer) * p.replay_slots + w.source) * 2 + w.buffer;
    const int64_t gate = Packed ? (history * p.value_heads + hv) * T
                                : history_gate_offset(p, p.gates, layer, w, hv, begin);
    const BF* kptr = static_cast<const BF*>(p.keys.data) +
                     (Packed ? (history * T * p.heads + h) * K :
                               history_vector_offset(p, p.keys, layer, w, h, begin, 0));
    const BF* uptr = static_cast<const BF*>(p.values.data) +
                     (Packed ? (history * T * p.value_heads + hv) * K :
                               history_vector_offset(p, p.values, layer, w, hv, begin, 0));
    __shared__ float gate_w[GateCache ? 17 : 1];
    const float last = (!GateCache || tid <= 16) ? read<float>(p.gates, gate + w.count - 1) : 0.f;
    if constexpr (GateCache) {
      if (tid <= 16) {
        gate_w[tid] = tid == 16 ? expf(last)
                                : (tid < w.count ? expf(last - read<float>(p.gates, gate + tid)) : 0.f);
      }
    }
    const bool aligned = Packed || (reinterpret_cast<uintptr_t>(state) & 15) == 0;
    uint4 pre_old[(!Short && !TwoPass && Packed && !General) ? (V / E) : 1];
    if constexpr (!Short && !TwoPass && Packed && !General) {
      if (!reuse) {
        S* tile_state = state + start * K;
        #pragma unroll
        for (int j = 0; j < V / E; ++j)
          pre_old[j] = reinterpret_cast<const uint4*>(tile_state)[j * K + tid];
      }
    }

    const int tiles_per_cta = v_count;
    const int swizzle = (Packed && TwoPass && (Short || reuse)) ? ((layer + hv) & (tiles_per_cta - 1)) : 0;
    // Stagger the first four state rows across the 2 KiB quarters of an
    // 8 KiB stripe. Skip the head bits already used to select the V tile.
    // Prefetch, shared delta and output all use the same row permutation.
    const int quarter = StreamState ? ((layer + (hv >> 2)) & 3) :
                        Single ? ((layer + (hv >> 1)) & 3) : 0;
    const int row_local_s = (tid >> 5), col_local_s = (tid & 31) * 4;
    uint2 first_values{};
    if constexpr (StageInput) {
      // Start the first value load before the keys cross the block barrier.
      if (t < w.count) {
        const BF* src = uptr + t * p.value_heads * K + (base_tile + swizzle) * V + v;
        first_values = *reinterpret_cast<const uint2*>(src);
      }
    }
    constexpr bool PrefetchState = Packed && TwoPass && (Short || PairRows || StreamState);
    uint4 old_pre[PrefetchState ? 4 : 1];
    if constexpr (PrefetchState) {
      const S* const s0 = state + ((base_tile + swizzle) * V) * K;
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        old_pre[j] = *reinterpret_cast<const uint4*>(s0 + ((j ^ quarter) * 4 + row_local_s) * K + col_local_s);
    }

    // Mask both operands before the matrix product. Unused history may contain NaNs.
    #pragma unroll
    for (int x = tid; x < T * K / 8; x += 128) {
      const int step = x / (K / 8), k = x % (K / 8) * 8;
      uint4 key = make_uint4(0, 0, 0, 0);
      if (step < w.count) {
        const BF* src = kptr + step * (Packed ? p.heads * K : p.keys.stride[3]) + k;
        if (Packed || (reinterpret_cast<uintptr_t>(src) & 15) == 0) key = *reinterpret_cast<const uint4*>(src);
        else __builtin_memcpy(&key, src, sizeof(uint4));
      }
      reinterpret_cast<uint4*>(keys + step * KP)[k / 8] = key;
    }

    using KeyTile = awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::row_major>;
    KeyTile cached_keys[2];
    if constexpr (Packed) {
      // Each warp uses two K tiles across all four V tiles. The barrier
      // below the U conversion protects these reads from the first delta.
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < 2; ++i)
        awmma::load_matrix_sync(cached_keys[i], keys + (warp + i * 4) * 16, KP);
    }
    const float weight = GateCache ? gate_w[t] : (t < w.count ? expf(last - read<float>(p.gates, gate + t)) : 0.f);
    const float decay = GateCache ? gate_w[16] : (begin ? expf(last - read<float>(p.gates, gate - 1)) : expf(last));
    if constexpr (Packed && TwoPass) {
      #pragma unroll 1
      for (int step = 0; step < tiles_per_cta; ++step) {
        const int vbase = (base_tile + ((step + swizzle) & (tiles_per_cta - 1))) * V;
        S* tile_state = state + vbase * K;
        BF values[U]{};
        if (StageInput && step == 0) {
          __builtin_memcpy(values, &first_values, sizeof(values));
        } else if (t < w.count) {
          const BF* src = uptr + t * p.value_heads * K + vbase + v;
          const uint2 value = *reinterpret_cast<const uint2*>(src);
          __builtin_memcpy(values, &value, sizeof(values));
        }
        #pragma unroll
        for (int e = 0; e < U; ++e) {
          const int off = t * VP + v + e;
          const float scaled = float(values[e]) * weight;
          hi[off] = BF(scaled);
          lo[off] = BF(scaled - float(hi[off]));
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int vt = s * 16;
          uint4 old_s[PrefetchState ? 1 : 4];
          if constexpr (!PrefetchState) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
              old_s[j] = *reinterpret_cast<const uint4*>(tile_state + (vt + j * 4 + row_local_s) * K + col_local_s);
          }
          awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major> a_hi, a_lo;
          awmma::load_matrix_sync(a_hi, hi + vt, VP);
          awmma::load_matrix_sync(a_lo, lo + vt, VP);
          #pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            awmma::fragment<awmma::accumulator, 16, 16, 16, float> acc;
            awmma::fill_fragment(acc, 0.f);
            awmma::mma_sync(acc, a_hi, cached_keys[kh], acc);
            awmma::mma_sync(acc, a_lo, cached_keys[kh], acc);
            awmma::store_matrix_sync(stripe_storage + (kh * 4 + warp) * 16, acc, DP, awmma::mem_row_major);
          }
          __syncthreads();
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int row_local = (j ^ quarter) * 4 + row_local_s;
            const uint4 dv = *reinterpret_cast<const uint4*>(stripe_storage + row_local * DP + col_local_s);
            uint4 cur = PrefetchState ? old_pre[j] : old_s[j];
            float* e = reinterpret_cast<float*>(&cur);
            const float* d = reinterpret_cast<const float*>(&dv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) e[k] = e[k] * decay + d[k];
            __stcs(reinterpret_cast<uint4*>(target + (vbase + vt + row_local) * K + col_local_s), cur);
          }
          if constexpr (PrefetchState) {
            if (s == 0) {
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int rl = (j ^ quarter) * 4 + row_local_s;
                old_pre[j] = *reinterpret_cast<const uint4*>(tile_state + (16 + rl) * K + col_local_s);
              }
            } else if (step + 1 < tiles_per_cta) {
              const S* const s_next = state + ((base_tile + ((step + 1 + swizzle) & (tiles_per_cta - 1))) * V) * K;
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int rl = (j ^ quarter) * 4 + row_local_s;
                old_pre[j] = *reinterpret_cast<const uint4*>(s_next + rl * K + col_local_s);
              }
            }
          }
          // The two halves share one stripe. At a V tile boundary the
          // next U barrier already separates stripe reads from writes.
          if (s == 0) __syncthreads();
        }
      }
      // A new head overwrites the stripe with keys before that U barrier.
      if (!Short && i + stride < work) __syncthreads();
    } else {
      #pragma unroll 1
      for (int vbase = start; vbase < end_v; vbase += V) {
        S* tile_state = state + vbase * K;
        uint4 old[use_stripe ? 1 : V / E];
        #pragma unroll
        for (int j = 0; j < V / E; ++j) {
          if constexpr (!Short && !TwoPass && Packed && !General) {
            if (!reuse) { old[j] = pre_old[j]; continue; }
          }
          const int x = j * K + tid;
          if (aligned) old[j] = reinterpret_cast<const uint4*>(tile_state)[x];
          else __builtin_memcpy(&old[j], tile_state + x * E, sizeof(uint4));
        }

        BF values[U]{};
        if (t < w.count) {
          const BF* src = uptr + t * (Packed ? p.value_heads * K : p.values.stride[3]) + vbase + v;
          if constexpr (Packed) {
            const uint2 value = *reinterpret_cast<const uint2*>(src);
            __builtin_memcpy(values, &value, sizeof(values));
          } else {
            __builtin_memcpy(values, src, sizeof(values));
          }
        }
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
        for (int group = 0; group < (V / 16) * (K / 16) / 4; ++group) {
          const int tile = group * 4 + warp;
          const int vt = tile / (K / 16) * 16, kt = tile % (K / 16) * 16;
          awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major> a;
          awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::row_major> b;
          awmma::fragment<awmma::accumulator, 16, 16, 16, float> acc;
          awmma::fill_fragment(acc, 0.f);
          if constexpr (Packed) b = cached_keys[group % 2];
          else awmma::load_matrix_sync(b, keys + kt, KP);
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
          S* out = target + vbase * K;
          if constexpr (std::is_same_v<S, BF>) {
            float old_f[8];
            load_bf16x8(&old[j], old_f);
            const float4 d0 = *reinterpret_cast<const float4*>(delta + x * E);
            const float4 d1 = *reinterpret_cast<const float4*>(delta + x * E + 4);
            const uint4 packed_out = make_uint4(
                pack_bf16x2(fmaf(old_f[0], decay, d0.x), fmaf(old_f[1], decay, d0.y)),
                pack_bf16x2(fmaf(old_f[2], decay, d0.z), fmaf(old_f[3], decay, d0.w)),
                pack_bf16x2(fmaf(old_f[4], decay, d1.x), fmaf(old_f[5], decay, d1.y)),
                pack_bf16x2(fmaf(old_f[6], decay, d1.z), fmaf(old_f[7], decay, d1.w)));
            if (Packed || (reinterpret_cast<uintptr_t>(out) & 15) == 0)
              __stcs(reinterpret_cast<uint4*>(out) + x, packed_out);
            else __builtin_memcpy(out + x * E, &packed_out, sizeof(uint4));
          } else {
            S* elements = reinterpret_cast<S*>(&old[j]);
            #pragma unroll
            for (int e = 0; e < E; ++e)
              elements[e] = S(float(elements[e]) * decay + delta[x * E + e]);
            if (Packed || (reinterpret_cast<uintptr_t>(out) & 15) == 0)
              __stcs(reinterpret_cast<uint4*>(out) + x, old[j]);
            else __builtin_memcpy(out + x * E, &old[j], sizeof(uint4));
          }
        }
        if constexpr (Short || !single_tile) {
          if (vbase + V < end_v || (!Short && i + stride < work)) __syncthreads();
        }
      }
    }
  }
}

inline bool packed_materialize_layout(const Materialize& p, int state_vec = 4) {
  if (p.capacity != 16 || (reinterpret_cast<uintptr_t>(p.values.data) & 7u)) return false;
  if (!p.items.data || !p.n_items.data || p.targets.data || p.descriptors.data || p.overflow_steps ||
      p.items.dtype != I32 || p.n_items.dtype != I32 || p.items.stride[0] != 4 || p.items.stride[1] != 1 ||
      p.state.stride[4] != 1 || p.state.stride[3] != 128 || p.state.stride[2] != int64_t(p.value_dim) * 128 ||
      p.state.stride[0] % state_vec || p.state.stride[1] % state_vec ||
      (reinterpret_cast<uintptr_t>(p.state.data) & 15u) || (reinterpret_cast<uintptr_t>(p.keys.data) & 15u)) return false;
  const auto dense_vectors = [&](const Tensor& t, int heads, int dim) {
    return t.stride[5] == 1 && t.stride[4] == dim && t.stride[3] == int64_t(heads) * dim &&
        t.stride[2] == int64_t(p.capacity) * heads * dim && t.stride[1] == int64_t(2) * p.capacity * heads * dim &&
        t.stride[0] == int64_t(p.replay_slots) * t.stride[1];
  };
  if (!dense_vectors(p.values, p.value_heads, p.value_dim) || !dense_vectors(p.keys, p.heads, 128) ||
      p.gates.stride[4] != 1 || p.gates.stride[3] != p.capacity || p.gates.stride[2] != int64_t(p.value_heads) * p.capacity ||
      p.gates.stride[1] != int64_t(2) * p.value_heads * p.capacity || p.gates.stride[0] != int64_t(p.replay_slots) * p.gates.stride[1]) return false;
  return true;
}

// Pure SIMT FP32-accumulate FMA kernel for packed BF16 cached materialization on PPU 1.0 (810E).
// Avoids TC01 MMA padding overhead for short replays (n < 16) while preserving full FP32 rounding.
__global__ __launch_bounds__(128) void materialize_cached_bf16_fma_kernel(Materialize p) {
  constexpr int K = 128, V = 128, T = 16, TILE_V = 64;
  constexpr int VECS_PER_ROW = K / 8;     // 16 threads per row (each owns 8 BF16s = uint4)
  constexpr int ROWS_PER_ITER = 128 / VECS_PER_ROW;  // 8 rows per pass
  constexpr int PASS_ROWS = 4;            // 4 rows in flight per thread (32 FP32 accumulators)
  constexpr int PASSES = (TILE_V / ROWS_PER_ITER) / PASS_ROWS;  // 2 passes
  const int tid = threadIdx.x;
  const int n_writes = *static_cast<const int32_t*>(p.n_items.data);
  assert(n_writes >= 0 && n_writes <= p.batch);
  if (n_writes <= 0 || n_writes > p.batch) return;
  const unsigned heads = p.layers * p.value_heads;
  const unsigned work = unsigned(n_writes) * heads;
  if (work == 0) return;

  __shared__ __align__(16) float k_smem[T * K];
  __shared__ __align__(16) float u_smem[T * TILE_V];
  __shared__ float w_smem[T + 1];

  const int v_lane = tid / VECS_PER_ROW;
  const int k_col = (tid % VECS_PER_ROW) * 8;
  const int u_t = tid / (TILE_V / 8);
  const int u_v = (tid % (TILE_V / 8)) * 8;

  for (unsigned i = blockIdx.x; i < work; i += gridDim.x) {
    const int row = i / heads;
    const int head = i % heads;
    const int32_t* item = static_cast<const int32_t*>(p.items.data) + 4 * row;
    const int slot = item[1];
    if (slot <= p.null_slot) continue;
    const int count = item[2];
    const int bank = item[3];
    assert(slot >= 0 && slot < p.state_slots && slot < p.replay_slots);
    assert(count >= 0 && count <= T && bank >= 0 && bank < 2);
    if (count == 0) continue;

    const int layer = head / p.value_heads;
    const int hv = head % p.value_heads;
    const int h = hv / (p.value_heads / p.heads);
    const int64_t history = (int64_t(layer) * p.replay_slots + slot) * 2 + bank;
    const int64_t gate_base = (history * p.value_heads + hv) * T;
    const BF* kptr = static_cast<const BF*>(p.keys.data) + (history * T * p.heads + h) * K;
    const BF* uptr = static_cast<const BF*>(p.values.data) + (history * T * p.value_heads + hv) * V;
    BF* state = static_cast<BF*>(p.state.data) + layer * p.state.stride[0] +
                slot * p.state.stride[1] + int64_t(hv) * V * K;

    if (tid <= T) {
      const float last = read<float>(p.gates, gate_base + count - 1);
      w_smem[tid] = (tid == T) ? expf(last)
                               : (tid < count ? expf(last - read<float>(p.gates, gate_base + tid)) : 0.f);
    }
    #pragma unroll
    for (int s = 0; s < T; s += ROWS_PER_ITER) {
      const int t = s + v_lane;
      if (t < count) {
        float kv[8];
        load_bf16x8(kptr + int64_t(t) * p.heads * K + k_col, kv);
        *reinterpret_cast<float4*>(k_smem + t * K + k_col) = make_float4(kv[0], kv[1], kv[2], kv[3]);
        *reinterpret_cast<float4*>(k_smem + t * K + k_col + 4) = make_float4(kv[4], kv[5], kv[6], kv[7]);
      }
    }
    __syncthreads();
    const float decay = w_smem[T];
    const float u_w = (u_t < count) ? w_smem[u_t] : 0.f;

    #pragma unroll 1
    for (int vbase = 0; vbase < V; vbase += TILE_V) {
      if (u_t < count) {
        float uv[8];
        load_bf16x8(uptr + int64_t(u_t) * p.value_heads * V + vbase + u_v, uv);
        *reinterpret_cast<float4*>(u_smem + u_t * TILE_V + u_v) =
            make_float4(uv[0] * u_w, uv[1] * u_w, uv[2] * u_w, uv[3] * u_w);
        *reinterpret_cast<float4*>(u_smem + u_t * TILE_V + u_v + 4) =
            make_float4(uv[4] * u_w, uv[5] * u_w, uv[6] * u_w, uv[7] * u_w);
      }
      __syncthreads();

      #pragma unroll
      for (int pass = 0; pass < PASSES; ++pass) {
        uint4 old_raw[PASS_ROWS];
        #pragma unroll
        for (int r = 0; r < PASS_ROWS; ++r) {
          const int rv = vbase + (pass * PASS_ROWS + r) * ROWS_PER_ITER + v_lane;
          old_raw[r] = *reinterpret_cast<const uint4*>(state + int64_t(rv) * K + k_col);
        }
        float acc[PASS_ROWS][8]{};
        for (int t = 0; t < count; ++t) {
          const float4 k0 = *reinterpret_cast<const float4*>(k_smem + t * K + k_col);
          const float4 k1 = *reinterpret_cast<const float4*>(k_smem + t * K + k_col + 4);
          #pragma unroll
          for (int r = 0; r < PASS_ROWS; ++r) {
            const int lv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + v_lane;
            const float uval = u_smem[t * TILE_V + lv];
            acc[r][0] = fmaf(uval, k0.x, acc[r][0]);
            acc[r][1] = fmaf(uval, k0.y, acc[r][1]);
            acc[r][2] = fmaf(uval, k0.z, acc[r][2]);
            acc[r][3] = fmaf(uval, k0.w, acc[r][3]);
            acc[r][4] = fmaf(uval, k1.x, acc[r][4]);
            acc[r][5] = fmaf(uval, k1.y, acc[r][5]);
            acc[r][6] = fmaf(uval, k1.z, acc[r][6]);
            acc[r][7] = fmaf(uval, k1.w, acc[r][7]);
          }
        }
        #pragma unroll
        for (int r = 0; r < PASS_ROWS; ++r) {
          float oldf[8];
          load_bf16x8(&old_raw[r], oldf);
          const uint4 out_u4 = make_uint4(
              pack_bf16x2(fmaf(oldf[0], decay, acc[r][0]), fmaf(oldf[1], decay, acc[r][1])),
              pack_bf16x2(fmaf(oldf[2], decay, acc[r][2]), fmaf(oldf[3], decay, acc[r][3])),
              pack_bf16x2(fmaf(oldf[4], decay, acc[r][4]), fmaf(oldf[5], decay, acc[r][5])),
              pack_bf16x2(fmaf(oldf[6], decay, acc[r][6]), fmaf(oldf[7], decay, acc[r][7])));
          const int rv = vbase + (pass * PASS_ROWS + r) * ROWS_PER_ITER + v_lane;
          __stcs(reinterpret_cast<uint4*>(state + int64_t(rv) * K + k_col), out_u4);
        }
      }
      if (vbase + TILE_V < V || i + gridDim.x < work) __syncthreads();
    }
  }
}

// Pure SIMT FP32-accumulate FMA kernel for packed FP32 cached materialization.
// Avoids TensorCell MMA routing (runs on all 64 generic CUs on 810E instead of 20 TC CUs).
template <int PASS_ROWS = 4>
__global__ __launch_bounds__(128, 8) void materialize_cached_fp32_fma_kernel(Materialize p) {
  constexpr int K = 128, V = 128, T = 16;
  constexpr int ROWS_PER_ITER = 4;  // 1 warp = 1 V row (32 lanes x float4 = 128 floats)
  static_assert(V % (ROWS_PER_ITER * PASS_ROWS) == 0);
  constexpr int PASSES = V / (ROWS_PER_ITER * PASS_ROWS);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_col = lane * 4;

  const int n_writes = *static_cast<const int32_t*>(p.n_items.data);
  assert(n_writes >= 0 && n_writes <= p.batch);
  if (n_writes <= 0 || n_writes > p.batch) return;
  const unsigned heads = p.layers * p.value_heads;
  const unsigned work = unsigned(n_writes) * heads;
  if (work == 0) return;

  __shared__ __align__(16) float k_smem[T * K];
  __shared__ __align__(16) float u_smem[T * V];
  __shared__ float w_smem[T + 1];

  const int k_row = tid >> 4;          // 0..7 (16 threads/row x 8 BF16 = 128)
  const int k_c = (tid & 15) * 8;
  const int u_row = tid >> 5;          // 0..3 (32 threads/row x 4 BF16 = 128)
  const int u_c = (tid & 31) * 4;

  for (unsigned i = blockIdx.x; i < work; i += gridDim.x) {
    const int row = i / heads;
    const int head = i % heads;
    const int32_t* item = static_cast<const int32_t*>(p.items.data) + 4 * row;
    const int slot = item[1];
    if (slot <= p.null_slot) continue;
    const int count = item[2];
    const int bank = item[3];
    assert(slot >= 0 && slot < p.state_slots && slot < p.replay_slots);
    assert(count >= 0 && count <= T && bank >= 0 && bank < 2);
    if (count == 0) continue;

    const int layer = head / p.value_heads;
    const int hv = head % p.value_heads;
    const int h = hv / (p.value_heads / p.heads);
    const int64_t history = (int64_t(layer) * p.replay_slots + slot) * 2 + bank;
    const int64_t gate_base = (history * p.value_heads + hv) * T;
    const BF* kptr = static_cast<const BF*>(p.keys.data) + (history * T * p.heads + h) * K;
    const BF* uptr = static_cast<const BF*>(p.values.data) + (history * T * p.value_heads + hv) * V;
    float* state = static_cast<float*>(p.state.data) + layer * p.state.stride[0] +
                   slot * p.state.stride[1] + int64_t(hv) * V * K;

    if (tid <= T) {
      const float last = read<float>(p.gates, gate_base + count - 1);
      w_smem[tid] = (tid == T) ? expf(last)
                               : (tid < count ? expf(last - read<float>(p.gates, gate_base + tid)) : 0.f);
    }
    #pragma unroll
    for (int s = 0; s < T; s += 8) {
      const int t = s + k_row;
      if (t < count) {
        float kv[8];
        load_bf16x8(kptr + int64_t(t) * p.heads * K + k_c, kv);
        *reinterpret_cast<float4*>(k_smem + t * K + k_c) = make_float4(kv[0], kv[1], kv[2], kv[3]);
        *reinterpret_cast<float4*>(k_smem + t * K + k_c + 4) = make_float4(kv[4], kv[5], kv[6], kv[7]);
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const int u_t = s * 4 + u_row;
      if (u_t < count) {
        float uv[4];
        load_bf16x4(uptr + int64_t(u_t) * p.value_heads * V + u_c, uv);
        const float u_w = w_smem[u_t];
        *reinterpret_cast<float4*>(u_smem + u_t * V + u_c) =
            make_float4(uv[0] * u_w, uv[1] * u_w, uv[2] * u_w, uv[3] * u_w);
      }
    }
    const float decay = w_smem[T];
    __syncthreads();

    #pragma unroll 1
    for (int pass = 0; pass < PASSES; ++pass) {
      float4 old_raw[PASS_ROWS];
      #pragma unroll
      for (int r = 0; r < PASS_ROWS; ++r) {
        const int rv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
        old_raw[r] = *reinterpret_cast<const float4*>(state + int64_t(rv) * K + k_col);
      }
      float acc[PASS_ROWS][4]{};
      if (count == T) {
        #pragma unroll 2
        for (int t = 0; t < T; ++t) {
          const float4 kv = *reinterpret_cast<const float4*>(k_smem + t * K + k_col);
          #pragma unroll
          for (int r = 0; r < PASS_ROWS; ++r) {
            const int rv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
            const float uv = u_smem[t * V + rv];
            acc[r][0] = fmaf(uv, kv.x, acc[r][0]);
            acc[r][1] = fmaf(uv, kv.y, acc[r][1]);
            acc[r][2] = fmaf(uv, kv.z, acc[r][2]);
            acc[r][3] = fmaf(uv, kv.w, acc[r][3]);
          }
        }
      } else {
        for (int t = 0; t < count; ++t) {
          const float4 kv = *reinterpret_cast<const float4*>(k_smem + t * K + k_col);
          #pragma unroll
          for (int r = 0; r < PASS_ROWS; ++r) {
            const int rv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
            const float uv = u_smem[t * V + rv];
            acc[r][0] = fmaf(uv, kv.x, acc[r][0]);
            acc[r][1] = fmaf(uv, kv.y, acc[r][1]);
            acc[r][2] = fmaf(uv, kv.z, acc[r][2]);
            acc[r][3] = fmaf(uv, kv.w, acc[r][3]);
          }
        }
      }
      #pragma unroll
      for (int r = 0; r < PASS_ROWS; ++r) {
        const float4 out = make_float4(
            fmaf(old_raw[r].x, decay, acc[r][0]),
            fmaf(old_raw[r].y, decay, acc[r][1]),
            fmaf(old_raw[r].z, decay, acc[r][2]),
            fmaf(old_raw[r].w, decay, acc[r][3]));
        const int rv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
        __stcs(reinterpret_cast<float4*>(state + int64_t(rv) * K + k_col), out);
      }
    }
    if (i + gridDim.x < work) __syncthreads();
  }
}

template <class S, int V, bool General = false>
void launch_cached_tiles(const Materialize& p, unsigned heads, hggcStream_t stream, bool is_890p = false) {
  // Bound launch overhead on empty steps while keeping dense updates parallel.
  constexpr unsigned max_head_blocks = 512;
  if constexpr (!General && V == 16) assert(heads <= max_head_blocks);
  const unsigned grid = (p.value_dim / V) * (heads < max_head_blocks ? heads : max_head_blocks);
  if constexpr (!General && V == 32 && std::is_same_v<S, float>) {
    if (packed_materialize_layout(p)) {
      if (is_890p) {
        if (heads <= 384u) {
          const dim3 tiles(1u, p.batch, p.layers * p.value_heads);
          materialize_cached_kernel<S, V, General, true, 1><<<tiles, 128, 0, stream>>>(p);
        } else {
          materialize_cached_kernel<S, V, General, true, 0, false><<<grid, 128, 0, stream>>>(p);
        }
        return;
      }
      const unsigned fma_grid = heads < 1024u ? heads : 1024u;
      materialize_cached_fp32_fma_kernel<4><<<fma_grid, 128, 0, stream>>>(p);
      return;
    }
  }
  if constexpr (!General && V == 32 && std::is_same_v<S, BF>) {
    if (packed_materialize_layout(p, 8)) {
      if (!is_890p) {
        if ((reinterpret_cast<uintptr_t>(p.values.data) & 15u) == 0) {
          const unsigned fma_grid = heads < 1024u ? heads : 1024u;
          materialize_cached_bf16_fma_kernel<<<fma_grid, 128, 0, stream>>>(p);
          return;
        }
      } else {
        materialize_cached_kernel<S, V, General, true, 0, false><<<grid, 128, 0, stream>>>(p);
        return;
      }
    }
  }
  materialize_cached_kernel<S, V, General><<<grid, 128, 0, stream>>>(p);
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
