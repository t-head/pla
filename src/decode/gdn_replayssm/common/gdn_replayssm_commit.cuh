// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pla_sdk_builtins.h"

constexpr int FAST_COMMIT_THREADS = 128;

// Metadata read by the early-exit path comes first so it shares the leading constant lines.
struct CommitLite {
  int state_slots, replay_slots, null_slot;
  bool residual, extended_base;
  LiteTensor slots, replay, flush, wp, base, state, d, keys, g, dr, kr;
  int heads, value_heads, value_dim, capacity;
};
static_assert(sizeof(CommitLite) == 384);

constexpr int FAST_COMMIT_K = 128;

// The update retains both cache-precision roundings before the FP32 accumulation.
__device__ __forceinline__ void fast_commit_accumulate4(float4& delta, const float4& key, float update) {
  delta.x = fmaf(key.x, update, delta.x);
  delta.y = fmaf(key.y, update, delta.y);
  delta.z = fmaf(key.z, update, delta.z);
  delta.w = fmaf(key.w, update, delta.w);
}

__device__ __forceinline__ float* fast_commit_state(const CommitLite& p, int layer, int64_t slot,
                                                   int hv, int v, int k) {
  return static_cast<float*>(p.state.data) + layer * p.state.stride[0] + slot * p.state.stride[1] +
         (hv * int64_t(p.value_dim) + v) * FAST_COMMIT_K + k;
}

template <class C, bool WIDE = false>
__device__ __forceinline__ void fast_commit_load_vector(const LiteTensor& t, int64_t offset,
                                                        float (&out)[16 / sizeof(C)]) {
  const C* source = static_cast<const C*>(t.data) + offset;
  uint4 raw;
  if constexpr (WIDE) {
    // Keep the aligned 16-byte transfer intact through unpacking.
    asm volatile("ppu.ld.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(source));
  } else {
    raw = *reinterpret_cast<const uint4*>(source);
  }
  const C* elements = reinterpret_cast<const C*>(&raw);
  #pragma unroll
  for (int i = 0; i < int(16 / sizeof(C)); ++i) out[i] = static_cast<float>(elements[i]);
}

// Three dependent load levels: row indices, per-row cursors, then state plus the whole ring.
template <bool I8_FLAG, class TT>
__device__ __forceinline__ bool fold_enabled(const TT& t, int64_t replay) {
  if (!t.data) return true;
  if constexpr (I8_FLAG) return static_cast<const int8_t*>(t.data)[replay * t.stride[0]] != 0;
  else return index(t, replay) != 0;
}

template <class C, int MAXC, bool I32, int TILE, bool I8_FLAG = false, bool WIDE = false>
__global__ __launch_bounds__(FAST_COMMIT_THREADS) void fast_commit_kernel(CommitLite p) {
  constexpr int TILE_V = TILE;
  static_assert(FAST_COMMIT_K == FAST_COMMIT_THREADS, "one key element per thread");
  const int row = blockIdx.y, layer = blockIdx.z / p.value_heads;
  const int hv = blockIdx.z % p.value_heads, h = hv / (p.value_heads / p.heads);
  const int64_t slot = meta_index<I32>(p.slots, row), replay = meta_index<I32>(p.replay, row);
  if (slot <= p.null_slot) return;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  if (!fold_enabled<I8_FLAG>(p.flush, replay)) return;
  const int64_t n_history = meta_index<I32>(p.wp, replay);
  assert(n_history >= 0 && n_history <= p.capacity);
  const int base = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
  const int count = static_cast<int>(n_history), n = count;
  if (count == 0) return;
  const int tid = threadIdx.x;
  const int vbase = static_cast<int>(int64_t(blockIdx.x) * TILE_V);

  extern __shared__ float4 fast_commit_mem[];
  float* keys = reinterpret_cast<float*>(fast_commit_mem);
  float* key_low = p.residual ? keys + p.capacity * FAST_COMMIT_K : nullptr;
  float* fold_hi = keys + (p.residual ? 2 : 1) * p.capacity * FAST_COMMIT_K;
  float* fold_low = p.residual ? fold_hi + p.capacity * TILE_V : nullptr;
  float* total_decay = fold_hi + (p.residual ? 2 : 1) * p.capacity * TILE_V;

  // Unconditional aligned prefetches keep loads in flight without a branch-merge drain.
  constexpr int BUNDLE = 4;
  const int k4 = (tid % 32) * 4;
  float4 prefetched[BUNDLE];
  #pragma unroll
  for (int i = 0; i < BUNDLE; ++i)
    prefetched[i] = *reinterpret_cast<const float4*>(
        fast_commit_state(p, layer, slot, hv, vbase + tid / 32 + i * 4, k4));
  constexpr int E = 16 / sizeof(C);
  constexpr int KEY_THREADS = FAST_COMMIT_K / E, KEY_ROWS = FAST_COMMIT_THREADS / KEY_THREADS;
  constexpr int KEY_LOADS = (MAXC + KEY_ROWS - 1) / KEY_ROWS;
  const int key_row = tid / KEY_THREADS, key_col = (tid % KEY_THREADS) * E;
  const LiteTensor& key_residual = p.residual ? p.kr : p.keys;
  const LiteTensor& value_residual = p.residual ? p.dr : p.d;
  float key_values[KEY_LOADS][E], key_extra[KEY_LOADS][E];
  #pragma unroll
  for (int i = 0; i < KEY_LOADS; ++i) {
    const int phys = static_cast<int>((base + i * KEY_ROWS + key_row) & (p.capacity - 1));
    fast_commit_load_vector<C, WIDE>(p.keys, ring_offset(p.keys, layer, replay, h, phys, FAST_COMMIT_K,
                                                   key_col, p.capacity), key_values[i]);
    fast_commit_load_vector<C, WIDE>(key_residual, ring_offset(key_residual, layer, replay, h, phys,
                                                         FAST_COMMIT_K, key_col, p.capacity), key_extra[i]);
  }
  constexpr int UPDATE_THREADS = TILE_V / E, UPDATE_ROWS = FAST_COMMIT_THREADS / UPDATE_THREADS;
  constexpr int UPDATE_LOADS = (MAXC + UPDATE_ROWS - 1) / UPDATE_ROWS;
  const int update_row = tid / UPDATE_THREADS, update_col = (tid % UPDATE_THREADS) * E;
  float updates[UPDATE_LOADS][E], update_extra[UPDATE_LOADS][E];
  #pragma unroll
  for (int i = 0; i < UPDATE_LOADS; ++i) {
    const int phys = static_cast<int>((base + i * UPDATE_ROWS + update_row) & (p.capacity - 1));
    fast_commit_load_vector<C, WIDE>(p.d, ring_offset(p.d, layer, replay, hv, phys, p.value_dim,
                                                vbase + update_col, p.capacity), updates[i]);
    fast_commit_load_vector<C, WIDE>(value_residual, ring_offset(value_residual, layer, replay, hv, phys,
                                                           p.value_dim, vbase + update_col, p.capacity),
                               update_extra[i]);
  }
  const int64_t head_g = layer * p.g.stride[0] + replay * p.g.stride[1] + int64_t(hv) * p.capacity;
  const int lane = tid & 31, t_gate = count - 1 - lane;
  const float loaded_gate = read<float>(p.g, head_g + ((static_cast<int>(base) + t_gate) & (p.capacity - 1)));
  const float prefix = warp_inclusive_sum(t_gate >= 0 ? loaded_gate : 0.f, lane);
  const float previous = __shfl_up_sync(0xffffffffu, prefix, 1);
  const float total = __shfl_sync(0xffffffffu, prefix, 31);
  const float lane_decay = t_gate >= 0 ? expf(lane == 0 ? 0.f : previous) : 0.f;
  if (tid == 0) *total_decay = expf(total);
  #pragma unroll
  for (int i = 0; i < KEY_LOADS; ++i) {
    const int t = i * KEY_ROWS + key_row;
    if (t < count) {
      #pragma unroll
      for (int e = 0; e < E; ++e) {
        const int offset = t * FAST_COMMIT_K + key_col + e;
        keys[offset] = key_values[i][e];
        if (p.residual) key_low[offset] = key_extra[i][e];
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < UPDATE_LOADS; ++i) {
    const int t = i * UPDATE_ROWS + update_row;
    const float decay_t = __shfl_sync(0xffffffffu, lane_decay, (n - 1 - t) & 31);
    if (t < count) {
      #pragma unroll
      for (int e = 0; e < E; ++e) {
        const int offset = t * TILE_V + update_col + e;
        fold_hi[offset] = scaled_fold_value<C>(updates[i][e], decay_t);
        if (p.residual) fold_low[offset] = scaled_fold_value<C>(update_extra[i][e], decay_t);
      }
    }
  }
  __syncthreads();

  if (p.residual) {
    for (int v = tid / 32; v < TILE_V; v += 4) {
      float4* target = reinterpret_cast<float4*>(fast_commit_state(p, layer, slot, hv, vbase + v, k4));
      const float4 old = *target;
      float4 delta{}, v_low{}, k_low{}, cross{};
      for (int t = 0; t < count; ++t) {
        const float4 key = *reinterpret_cast<const float4*>(keys + t * FAST_COMMIT_K + k4);
        const float4 extra_key = *reinterpret_cast<const float4*>(key_low + t * FAST_COMMIT_K + k4);
        const float value = fold_hi[t * TILE_V + v], extra_value = fold_low[t * TILE_V + v];
        fast_commit_accumulate4(delta, key, value);
        fast_commit_accumulate4(v_low, key, extra_value);
        fast_commit_accumulate4(k_low, extra_key, value);
        fast_commit_accumulate4(cross, extra_key, extra_value);
      }
      const float decay = *total_decay;
      *target = make_float4((old.x * decay + delta.x) + ((v_low.x + k_low.x) + cross.x),
                            (old.y * decay + delta.y) + ((v_low.y + k_low.y) + cross.y),
                            (old.z * decay + delta.z) + ((v_low.z + k_low.z) + cross.z),
                            (old.w * decay + delta.w) + ((v_low.w + k_low.w) + cross.w));
    }
    return;
  }

  for (int pass = 0; pass < TILE_V / 4; pass += BUNDLE) {
    float4 delta[BUNDLE] = {};
    #pragma unroll 4
    for (int t = 0; t < count; ++t) {
      const float4 key = *reinterpret_cast<const float4*>(keys + t * FAST_COMMIT_K + k4);
      #pragma unroll
      for (int i = 0; i < BUNDLE; ++i) {
        const int uo = t * TILE_V + tid / 32 + (pass + i) * 4;
        fast_commit_accumulate4(delta[i], key, fold_hi[uo]);
      }
    }
    float4 next[BUNDLE];
    #pragma unroll
    for (int i = 0; i < BUNDLE; ++i) {
      const int v = vbase + tid / 32 + (pass + BUNDLE + i) * 4;
      next[i] = pass + BUNDLE < TILE_V / 4 ?
          *reinterpret_cast<const float4*>(fast_commit_state(p, layer, slot, hv, v, k4)) :
          make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const float decay = *total_decay;
    #pragma unroll
    for (int i = 0; i < BUNDLE; ++i) {
      const int v = vbase + tid / 32 + (pass + i) * 4;
      *reinterpret_cast<float4*>(fast_commit_state(p, layer, slot, hv, v, k4)) =
          make_float4(prefetched[i].x * decay + delta[i].x, prefetched[i].y * decay + delta[i].y,
                      prefetched[i].z * decay + delta[i].z, prefetched[i].w * decay + delta[i].w);
      prefetched[i] = next[i];
    }
  }

}

template <int TILE_V, bool I32, bool I8_FLAG = false>
__global__ __launch_bounds__(128) void tensor_commit_kernel(CommitLite p) {
  constexpr int K = 128, CAP = 16;
  static_assert((2 * CAP * K + 4 * CAP * TILE_V) * sizeof(BF) +
                TILE_V * K * sizeof(float) <= 48 * 1024);
  const int row = blockIdx.y, hv = blockIdx.z % p.value_heads;
  const int layer = blockIdx.z / p.value_heads, h = hv / (p.value_heads / p.heads);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t slot = meta_index<I32>(p.slots, row), replay = meta_index<I32>(p.replay, row);
  if (slot <= p.null_slot) return;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  if (!fold_enabled<I8_FLAG>(p.flush, replay)) return;
  const int64_t count_raw = meta_index<I32>(p.wp, replay);
  assert(count_raw >= 0 && count_raw <= p.capacity);
  const int count = static_cast<int>(count_raw);
  const int base = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
  if (count == 0) return;
  const int vbase = blockIdx.x * TILE_V;
  __shared__ __align__(32) BF keys[CAP * K], key_residual[CAP * K];
  __shared__ __align__(32) BF hi[CAP * TILE_V], lo[CAP * TILE_V];
  __shared__ __align__(32) BF dr_hi[CAP * TILE_V], dr_lo[CAP * TILE_V];
  // Each warp replaces its own accumulator tile after reading the checkpoint.
  __shared__ __align__(32) float state[TILE_V * K];
  #pragma unroll
  for (int i = 0; i < TILE_V / 4; ++i) {
    const int v = warp + i * 4, k4 = lane * 4;
    *reinterpret_cast<float4*>(state + v * K + k4) =
        *reinterpret_cast<const float4*>(fast_commit_state(p, layer, slot, hv, vbase + v, k4));
  }
  const int t_gate = count - 1 - lane;
  const int gate_pos = (base + t_gate) & (p.capacity - 1);
  const float loaded_gate = read<float>(p.g, layer * p.g.stride[0] + replay * p.g.stride[1] +
                                        hv * p.capacity + gate_pos);
  const float prefix = warp_inclusive_sum(t_gate >= 0 ? loaded_gate : 0.f, lane);
  const float previous = __shfl_up_sync(0xffffffffu, prefix, 1);
  const float weight = t_gate >= 0 ? expf(lane == 0 ? 0.f : previous) : 0.f;
  const float total_decay = expf(__shfl_sync(0xffffffffu, prefix, 31));
  const uint4 zero = make_uint4(0, 0, 0, 0);
  #pragma unroll
  for (int i = 0; i < CAP * K / (8 * 128); ++i) {
    const int x = tid + i * 128, t = x / (K / 8), k = x % (K / 8) * 8;
    const int phys = (base + t) & (p.capacity - 1);
    const int off = t * K + k;
    uint4 key = zero, extra = zero;
    if (t < count) {
      const int64_t src = ring_offset(p.keys, layer, replay, h, phys, K, k, p.capacity);
      key = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.keys.data) + src);
      if (p.residual) {
        const int64_t residual_src = ring_offset(p.kr, layer, replay, h, phys, K, k, p.capacity);
        extra = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.kr.data) + residual_src);
      }
    }
    *reinterpret_cast<uint4*>(keys + off) = key;
    *reinterpret_cast<uint4*>(key_residual + off) = extra;
  }
  #pragma unroll
  for (int i = 0; i < CAP * TILE_V / 128; ++i) {
    const int x = tid + i * 128, t = x / TILE_V, v = vbase + x % TILE_V;
    const int phys = (base + t) & (p.capacity - 1);
    const float update = read<BF>(p.d, ring_offset(p.d, layer, replay, hv, phys, 128, v, p.capacity));
    const float decay = __shfl_sync(0xffffffffu, weight, (count - 1 - t) & 31);
    const float scaled = t < count ? update * decay : 0.f;
    hi[x] = BF(scaled);
    lo[x] = BF(scaled - float(hi[x]));
    if (p.residual) {
      const float extra = read<BF>(p.dr, ring_offset(p.dr, layer, replay, hv, phys, 128, v, p.capacity));
      const float scaled_extra = t < count ? extra * decay : 0.f;
      dr_hi[x] = BF(scaled_extra);
      dr_lo[x] = BF(scaled_extra - float(dr_hi[x]));
    }
  }
  __syncthreads();
  for (int tile = warp; tile < (TILE_V / 16) * (K / 16); tile += 4) {
    const int vtile = tile / (K / 16) * 16, ktile = tile % (K / 16) * 16;
    awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major> a_hi, a_lo;
    awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::row_major> b_hi, b_lo;
    awmma::fragment<awmma::accumulator, 16, 16, 16, float> delta, correction;
    awmma::fill_fragment(delta, 0.f);
    awmma::fill_fragment(correction, 0.f);
    awmma::load_matrix_sync(a_hi, hi + vtile, TILE_V);
    awmma::load_matrix_sync(a_lo, lo + vtile, TILE_V);
    awmma::load_matrix_sync(b_hi, keys + ktile, K);
    awmma::mma_sync(delta, a_hi, b_hi, delta);
    awmma::mma_sync(delta, a_lo, b_hi, delta);
    if (p.residual) {
      awmma::load_matrix_sync(b_lo, key_residual + ktile, K);
      awmma::mma_sync(correction, a_hi, b_lo, correction);
      awmma::mma_sync(correction, a_lo, b_lo, correction);
      decltype(correction) value_low, cross;
      awmma::fill_fragment(value_low, 0.f);
      awmma::fill_fragment(cross, 0.f);
      awmma::load_matrix_sync(a_hi, dr_hi + vtile, TILE_V);
      awmma::load_matrix_sync(a_lo, dr_lo + vtile, TILE_V);
      awmma::mma_sync(value_low, a_hi, b_hi, value_low);
      awmma::mma_sync(value_low, a_lo, b_hi, value_low);
      awmma::mma_sync(cross, a_hi, b_lo, cross);
      awmma::mma_sync(cross, a_lo, b_lo, cross);
      #pragma unroll
      for (int e = 0; e < decltype(correction)::num_elements; ++e)
        correction.x[e] = (correction.x[e] + value_low.x[e]) + cross.x[e];
    }
    float* tile_state = state + vtile * K + ktile;
    decltype(delta) checkpoint;
    awmma::load_matrix_sync(checkpoint, tile_state, K, awmma::mem_row_major);
    #pragma unroll
    for (int e = 0; e < decltype(checkpoint)::num_elements; ++e)
      checkpoint.x[e] = (checkpoint.x[e] * total_decay + delta.x[e]) + correction.x[e];
    awmma::store_matrix_sync(tile_state, checkpoint, K, awmma::mem_row_major);
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < TILE_V / 4; ++i) {
    const int v = warp + i * 4, off = v * K + lane * 4;
    *reinterpret_cast<float4*>(fast_commit_state(p, layer, slot, hv, vbase + v, lane * 4)) =
        *reinterpret_cast<const float4*>(state + off);
  }
}

template <int TILE_V>
inline void launch_tensor_commit(const CommitLite& p, bool i32, dim3 grid, hggcStream_t stream) {
  grid.x = p.value_dim / TILE_V;
  if constexpr (TILE_V > 16) {
    tensor_commit_kernel<TILE_V, true, true><<<grid, 128, 0, stream>>>(p);
  } else if (i32 && p.flush.dtype == I8) {
    tensor_commit_kernel<TILE_V, true, true><<<grid, 128, 0, stream>>>(p);
  } else if (i32) {
    tensor_commit_kernel<TILE_V, true><<<grid, 128, 0, stream>>>(p);
  } else {
    tensor_commit_kernel<TILE_V, false><<<grid, 128, 0, stream>>>(p);
  }
}

template <int MAXC, bool I32, int TILE>
inline void launch_fast_commit_typed(const CommitLite& p, dim3 grid, size_t shared, hggcStream_t stream) {
  if (p.d.dtype == F32)
    fast_commit_kernel<float, MAXC, I32, TILE><<<grid, FAST_COMMIT_THREADS, shared, stream>>>(p);
  else if (p.d.dtype == F16)
    fast_commit_kernel<HF, MAXC, I32, TILE><<<grid, FAST_COMMIT_THREADS, shared, stream>>>(p);
  else
    fast_commit_kernel<BF, MAXC, I32, TILE><<<grid, FAST_COMMIT_THREADS, shared, stream>>>(p);
}

template <bool I32, int TILE>
inline void launch_fast_commit_capacity(const CommitLite& p, dim3 grid, size_t shared,
                                        hggcStream_t stream) {
  if (p.capacity <= 16) launch_fast_commit_typed<16, I32, TILE>(p, grid, shared, stream);
  else launch_fast_commit_typed<32, I32, TILE>(p, grid, shared, stream);
}


// The second strides of accepted and track carry batch and layer counts.
struct CommitTrackLite {
  CommitLite base;
  LiteTensor accepted, track, steps;
  bool cursor_step;
  int max_steps;
  int flush_threshold;
};

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const auto v = PLA_FLOATS2BF162_RN(a, b);
  uint32_t bits;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

// Pre-adding a low key to its high part in FP32 can discard the entire
// correction before the high products cancel across the replay window.
struct CommitCorrection {
  float4 value_low, key_low, cross;

  __device__ __forceinline__ void accumulate(const float4& k, const float4& kr, float d, float dr) {
    fast_commit_accumulate4(value_low, k, dr);
    fast_commit_accumulate4(key_low, kr, d);
    fast_commit_accumulate4(cross, kr, dr);
  }

  __device__ __forceinline__ float4 sum() const {
    return make_float4((value_low.x + key_low.x) + cross.x, (value_low.y + key_low.y) + cross.y,
                       (value_low.z + key_low.z) + cross.z, (value_low.w + key_low.w) + cross.w);
  }
};

__device__ __forceinline__ float4 commit_key4(const BF* src) {
  float k[4];
  load_bf16x4(src, k);
  return make_float4(k[0], k[1], k[2], k[3]);
}

__device__ __forceinline__ float4 commit_key4(const float* src) {
  return *reinterpret_cast<const float4*>(src);
}

template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG, bool Residual, bool Tracking,
          bool StageBoth = false, bool RowOuter = false>
__global__ __launch_bounds__(128) void sglang_fma_commit_kernel(CommitTrackLite q, int batch = 0) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ < 150 || 1
  if constexpr (
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
      !(std::is_same<S, float>::value && I32 && I8_FLAG && Tracking)
#else
      false
#endif
  ) {
    return;
  }
  const CommitLite& p = q.base;
  constexpr int CAP = 16, K8 = K / 8;
  constexpr int ELEMS = 16 / sizeof(S), VECS_PER_ROW = K / ELEMS;
  constexpr int ROWS_PER_ITER = 128 / VECS_PER_ROW;
  // Limit residual accumulators to 64 floats per thread.
  constexpr int MAX_BUNDLE = std::is_same<S, float>::value ? (K == 64 && !Residual ? 8 : 4) : 2;
  constexpr int BUNDLE = (TILE_V / ROWS_PER_ITER) < MAX_BUNDLE ? (TILE_V / ROWS_PER_ITER) : MAX_BUNDLE;
  constexpr int PASSES = TILE_V / (ROWS_PER_ITER * BUNDLE);
  static_assert((K == 64 && V == 64) || (K == 128 && V == 128));
  static_assert(std::is_same<S, float>::value || std::is_same<S, BF>::value);
  static_assert(TILE_V % (ROWS_PER_ITER * BUNDLE) == 0);
  // Small tracking grids reuse both keys across the track and fold phases.
  // Expand each plane only once, keeping the low term separate until correction.
  static_assert(!StageBoth || (Tracking && Residual && TILE_V == 16));
  using Key = typename std::conditional<Residual && !StageBoth, BF, float>::type;
  constexpr int D_SIZE = (StageBoth ? 2 : 1) * CAP * TILE_V;
  static_assert(((Residual ? 2 : 1) * CAP * K) * sizeof(Key) +
                (D_SIZE + (Residual ? D_SIZE : 1) + (StageBoth ? 2 : 1)) * sizeof(float) <= 20 * 1024 + 8);
  __shared__ __align__(32) Key k_full[(Residual ? 2 : 1) * CAP * K];
  __shared__ __align__(32) float values[D_SIZE];
  __shared__ __align__(32) float residuals[Residual ? D_SIZE : 1];

  const int tid = threadIdx.x, lane = tid & 31;
  const int row = RowOuter ? (int(blockIdx.z) % batch) : int(blockIdx.y);
  const int head = RowOuter ? ((int(blockIdx.z) / batch) * p.value_heads + int(blockIdx.y)) : int(blockIdx.z);
  const int vbase = blockIdx.x * TILE_V;
  const int64_t slot = meta_index<I32>(p.slots, row);
  if (slot <= p.null_slot) return;
  const int64_t replay = meta_index<I32>(p.replay, row);
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  int n_val, base_val;
  bool fold;
  if (StageBoth || q.cursor_step) {
    const int accepted_c = static_cast<int>(meta_index<I32>(q.accepted, row));
    const int pos_c = static_cast<int>(meta_index<I32>(p.wp, replay));
    const int b0 = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
    const bool fl0 = fold_enabled<I8_FLAG>(p.flush, replay);
    assert(accepted_c >= 0 && accepted_c <= q.max_steps && pos_c >= 0 && pos_c <= p.capacity &&
           b0 >= 0 && b0 < p.capacity);
    n_val = fl0 ? accepted_c : pos_c + accepted_c;
    assert(n_val <= p.capacity);
    base_val = (fl0 && accepted_c > 0) ? ((b0 + pos_c) & (p.capacity - 1)) : b0;
    fold = n_val > q.flush_threshold;
  } else {
    fold = fold_enabled<I8_FLAG>(p.flush, replay);
    const int64_t n_raw = meta_index<I32>(p.wp, replay);
    assert(n_raw >= 0 && n_raw <= p.capacity);
    n_val = static_cast<int>(n_raw);
    base_val = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
  }
  const int64_t target = Tracking ? meta_index<I32>(q.track, row) : p.null_slot;
  const int64_t step = Tracking ? meta_index<I32>(q.steps, row) : -1;
  const bool track = Tracking && target > p.null_slot && step >= 0;
  if (!fold && !track) return;

  const int layer = head / p.value_heads, hv = head % p.value_heads;
  const int h = hv / (p.value_heads / p.heads);
  const int n = n_val;
  const int base = base_val;
  const int64_t accepted_raw = track ? meta_index<I32>(q.accepted, row) : 0;
  assert(accepted_raw >= 0 && accepted_raw <= p.capacity);
  const int accepted = static_cast<int>(accepted_raw);
  const int64_t track_length = track ? int64_t(n) - accepted + step + 1 : 0;
  assert(!track || (step < p.capacity && target >= 0 && target < p.state_slots));
  assert(track_length >= 0 && track_length <= p.capacity);
  const int nt = static_cast<int>(track_length);
  const bool do_fold = fold && n > 0 && !(track && target == slot);
  const bool do_track_copy = track && nt == 0 && target != slot;
  const bool do_track_mm = track && nt > 0;
  if (!do_fold && !do_track_copy && !do_track_mm) return;
  const int64_t state_head_off = layer * p.state.stride[0] + int64_t(hv) * p.value_dim * K;
  const int v_lane = tid / VECS_PER_ROW, k_col = (tid % VECS_PER_ROW) * ELEMS;
  using Raw = typename std::conditional<std::is_same<S, float>::value, float4, uint4>::type;
  const S* const state_src_base = static_cast<const S*>(p.state.data) + state_head_off + slot * p.state.stride[1];
  Raw single_old[PASSES == 1 ? BUNDLE : 1];
  if constexpr (PASSES == 1) {
    #pragma unroll
    for (int i = 0; i < BUNDLE; ++i)
      single_old[i] = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + v_lane + i * ROWS_PER_ITER) * K + k_col);
  }

  if constexpr (Tracking) {
    if (do_track_copy) {
      if constexpr (PASSES == 1) {
        S* const track_dst = static_cast<S*>(p.state.data) + state_head_off + target * p.state.stride[1];
        #pragma unroll
        for (int i = 0; i < BUNDLE; ++i)
          *reinterpret_cast<Raw*>(track_dst + int64_t(vbase + v_lane + i * ROWS_PER_ITER) * K + k_col) = single_old[i];
      } else {
        for (int v0 = 0; v0 < TILE_V; v0 += ROWS_PER_ITER) {
          const int v = vbase + v0 + tid / VECS_PER_ROW;
          const int k = (tid % VECS_PER_ROW) * ELEMS;
          const int64_t off = state_head_off + int64_t(v) * K + k;
          *reinterpret_cast<uint4*>(static_cast<S*>(p.state.data) + off + target * p.state.stride[1]) =
              *reinterpret_cast<const uint4*>(static_cast<const S*>(p.state.data) + off + slot * p.state.stride[1]);
        }
      }
      if (!do_fold) return;
    }
  }

  const int count = max(do_fold ? n : 0, do_track_mm ? nt : 0);
  #pragma unroll
  for (int i = 0; i < CAP * K / (8 * 128); ++i) {
    const int x = tid + i * 128, t = x / K8, k = (x % K8) * 8;
    if (t < count) {
      const int phys = (base + t) & (p.capacity - 1);
      const BF* src = static_cast<const BF*>(p.keys.data) +
          ring_offset(p.keys, layer, replay, h, phys, K, k, p.capacity);
      if constexpr (Residual) {
        const BF* low = static_cast<const BF*>(p.kr.data) +
            ring_offset(p.kr, layer, replay, h, phys, K, k, p.capacity);
        if constexpr (StageBoth) {
          float hi[8], lo[8];
          load_bf16x8(src, hi);
          load_bf16x8(low, lo);
          #pragma unroll
          for (int j = 0; j < 8; j += 4) {
            *reinterpret_cast<float4*>(k_full + t * K + k + j) =
                make_float4(hi[j], hi[j + 1], hi[j + 2], hi[j + 3]);
            *reinterpret_cast<float4*>(k_full + CAP * K + t * K + k + j) =
                make_float4(lo[j], lo[j + 1], lo[j + 2], lo[j + 3]);
          }
        } else {
          *reinterpret_cast<uint4*>(k_full + t * K + k) = *reinterpret_cast<const uint4*>(src);
          *reinterpret_cast<uint4*>(k_full + CAP * K + t * K + k) = *reinterpret_cast<const uint4*>(low);
        }
      } else {
        float kv[8];
        load_bf16x8(src, kv);
        *reinterpret_cast<float4*>(k_full + t * K + k) = make_float4(kv[0], kv[1], kv[2], kv[3]);
        *reinterpret_cast<float4*>(k_full + t * K + k + 4) = make_float4(kv[4], kv[5], kv[6], kv[7]);
      }
    }
  }

  auto stage_values = [&](int length, int loader, float* d_w, float* dr_w) {
    const int t_gate = length - 1 - lane;
    const float gate = t_gate >= 0 ? read<float>(p.g, layer * p.g.stride[0] +
        replay * p.g.stride[1] + int64_t(hv) * p.capacity +
        ((base + t_gate) & (p.capacity - 1))) : 0.f;
    const float prefix = warp_inclusive_sum(gate, lane);
    const float previous = __shfl_up_sync(0xffffffffu, prefix, 1);
    const float total = __shfl_sync(0xffffffffu, prefix, 31);
    const float weight = t_gate >= 0 ? expf(lane == 0 ? 0.f : previous) : 0.f;
    const float decay = expf(total);

    constexpr int D_COLS = TILE_V / 8;
    const int dt = loader / D_COLS, dv = (loader % D_COLS) * 8;
    const float w = __shfl_sync(0xffffffffu, weight, (length - 1 - dt) & 31);
    if (dt < length) {
      const int phys = (base + dt) & (p.capacity - 1);
      float u[8];
      load_bf16x8(static_cast<const BF*>(p.d.data) +
          ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u);
      *reinterpret_cast<float4*>(d_w + dt * TILE_V + dv) = make_float4(u[0] * w, u[1] * w, u[2] * w, u[3] * w);
      *reinterpret_cast<float4*>(d_w + dt * TILE_V + dv + 4) = make_float4(u[4] * w, u[5] * w, u[6] * w, u[7] * w);
      if constexpr (Residual) {
        float r[8];
        load_bf16x8(static_cast<const BF*>(p.dr.data) +
            ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
        *reinterpret_cast<float4*>(dr_w + dt * TILE_V + dv) = make_float4(r[0] * w, r[1] * w, r[2] * w, r[3] * w);
        *reinterpret_cast<float4*>(dr_w + dt * TILE_V + dv + 4) = make_float4(r[4] * w, r[5] * w, r[6] * w, r[7] * w);
      }
    }
    return decay;
  };

  // One warp per phase covers 16 tokens of 16 values. The phases use
  // independent reverse scans, then share a single barrier with the keys.
  __shared__ float phase_decay[StageBoth ? 2 : 1];
  if constexpr (StageBoth) {
    const int phase = tid / 32;
    if (phase < 2 && (phase == 0 ? do_track_mm : do_fold)) {
      const int offset = phase * CAP * TILE_V;
      const float decay = stage_values(phase == 0 ? nt : n, lane, values + offset, residuals + offset);
      if (lane == 0) phase_decay[phase] = decay;
    }
    __syncthreads();
  }
  constexpr int PHASES = Tracking ? 2 : 1;
  #pragma unroll 1
  for (int phase = 0; phase < PHASES; ++phase) {
    const bool active = Tracking ? (phase == 0 ? do_track_mm : do_fold) : do_fold;
    if (!active) continue;
    const int length = (Tracking && phase == 0) ? nt : n;
    const int64_t dst_slot = (Tracking && phase == 0) ? target : slot;
    const int offset = StageBoth ? phase * CAP * TILE_V : 0;
    float* const d_w = values + offset;
    float* const dr_w = residuals + offset;
    const float decay = StageBoth ? phase_decay[phase] : stage_values(length, tid, d_w, dr_w);
    S* const state_dst_base = static_cast<S*>(p.state.data) + state_head_off + dst_slot * p.state.stride[1];
    Raw old_cur[BUNDLE];
    #pragma unroll
    for (int i = 0; i < BUNDLE; ++i) {
      if constexpr (PASSES == 1)
        old_cur[i] = single_old[i];
      else
        old_cur[i] = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + v_lane + i * ROWS_PER_ITER) * K + k_col);
    }
    if constexpr (!StageBoth) __syncthreads();

    #pragma unroll 1
    for (int pass = 0; pass < PASSES; ++pass) {
      const int v_pass = v_lane + pass * BUNDLE * ROWS_PER_ITER;
      if constexpr (std::is_same<S, float>::value) {
        float4 delta[BUNDLE] = {};
        CommitCorrection corr[Residual ? BUNDLE : 1] = {};
        #pragma unroll 4
        for (int t = 0; t < length; ++t) {
          const Key* kp = k_full + t * K + k_col;
          const float4 kv = commit_key4(kp);
          float4 kr;
          if constexpr (Residual) kr = commit_key4(kp + CAP * K);
          #pragma unroll
          for (int i = 0; i < BUNDLE; ++i) {
            const int vr = v_pass + i * ROWS_PER_ITER;
            const float dw = d_w[t * TILE_V + vr];
            fast_commit_accumulate4(delta[i], kv, dw);
            if constexpr (Residual) corr[i].accumulate(kv, kr, dw, dr_w[t * TILE_V + vr]);
          }
        }
        Raw old_next[BUNDLE];
        if (pass + 1 < PASSES) {
          const int v_next = v_lane + (pass + 1) * BUNDLE * ROWS_PER_ITER;
          #pragma unroll
          for (int i = 0; i < BUNDLE; ++i)
            old_next[i] = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + v_next + i * ROWS_PER_ITER) * K + k_col);
        }
        #pragma unroll
        for (int i = 0; i < BUNDLE; ++i) {
          float4 res = make_float4(fmaf(old_cur[i].x, decay, delta[i].x), fmaf(old_cur[i].y, decay, delta[i].y),
                                   fmaf(old_cur[i].z, decay, delta[i].z), fmaf(old_cur[i].w, decay, delta[i].w));
          if constexpr (Residual) {
            const float4 c = corr[i].sum();
            res.x += c.x; res.y += c.y; res.z += c.z; res.w += c.w;
          }
          uint4 out_u4;
          __builtin_memcpy(&out_u4, &res, sizeof(out_u4));
          __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase + v_pass + i * ROWS_PER_ITER) * K + k_col), out_u4);
          if (pass + 1 < PASSES) old_cur[i] = old_next[i];
        }
      } else {
        float4 d0[BUNDLE] = {}, d1[BUNDLE] = {};
        CommitCorrection c0[Residual ? BUNDLE : 1] = {}, c1[Residual ? BUNDLE : 1] = {};
        #pragma unroll 4
        for (int t = 0; t < length; ++t) {
          const Key* kp = k_full + t * K + k_col;
          const float4 kv0 = commit_key4(kp), kv1 = commit_key4(kp + 4);
          float4 kr0, kr1;
          if constexpr (Residual) {
            kr0 = commit_key4(kp + CAP * K);
            kr1 = commit_key4(kp + CAP * K + 4);
          }
          #pragma unroll
          for (int i = 0; i < BUNDLE; ++i) {
            const int vr = v_pass + i * ROWS_PER_ITER;
            const float dw = d_w[t * TILE_V + vr];
            fast_commit_accumulate4(d0[i], kv0, dw);
            fast_commit_accumulate4(d1[i], kv1, dw);
            if constexpr (Residual) {
              const float drw = dr_w[t * TILE_V + vr];
              c0[i].accumulate(kv0, kr0, dw, drw);
              c1[i].accumulate(kv1, kr1, dw, drw);
            }
          }
        }
        Raw old_next[BUNDLE];
        if (pass + 1 < PASSES) {
          const int v_next = v_lane + (pass + 1) * BUNDLE * ROWS_PER_ITER;
          #pragma unroll
          for (int i = 0; i < BUNDLE; ++i)
            old_next[i] = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + v_next + i * ROWS_PER_ITER) * K + k_col);
        }
        #pragma unroll
        for (int i = 0; i < BUNDLE; ++i) {
          float old_f[8];
          load_bf16x8(&old_cur[i], old_f);
          float o[8] = {
              fmaf(old_f[0], decay, d0[i].x), fmaf(old_f[1], decay, d0[i].y),
              fmaf(old_f[2], decay, d0[i].z), fmaf(old_f[3], decay, d0[i].w),
              fmaf(old_f[4], decay, d1[i].x), fmaf(old_f[5], decay, d1[i].y),
              fmaf(old_f[6], decay, d1[i].z), fmaf(old_f[7], decay, d1[i].w)};
          if constexpr (Residual) {
            const float4 lo = c0[i].sum(), hi = c1[i].sum();
            o[0] += lo.x; o[1] += lo.y; o[2] += lo.z; o[3] += lo.w;
            o[4] += hi.x; o[5] += hi.y; o[6] += hi.z; o[7] += hi.w;
          }
          __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase + v_pass + i * ROWS_PER_ITER) * K + k_col),
                 make_uint4(pack_bf16x2(o[0], o[1]), pack_bf16x2(o[2], o[3]),
                            pack_bf16x2(o[4], o[5]), pack_bf16x2(o[6], o[7])));
          if (pass + 1 < PASSES) old_cur[i] = old_next[i];
        }
      }
    }
    if constexpr (Tracking && !StageBoth) {
      if (phase == 0 && do_fold) __syncthreads();
    }
  }
#endif
}

template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG, bool Residual>
inline void launch_sglang_fma_commit_tracking(CommitTrackLite q, dim3 grid, bool tracking, hggcStream_t stream) {
  if (tracking) sglang_fma_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, true><<<grid, 128, 0, stream>>>(q);
  else sglang_fma_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, false><<<grid, 128, 0, stream>>>(q);
}
template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG>
inline void launch_sglang_fma_commit_residual(CommitTrackLite q, dim3 grid, bool residual, bool tracking, hggcStream_t stream) {
  if (residual) launch_sglang_fma_commit_tracking<S, K, V, TILE_V, I32, I8_FLAG, true>(q, grid, tracking, stream);
  else launch_sglang_fma_commit_tracking<S, K, V, TILE_V, I32, I8_FLAG, false>(q, grid, tracking, stream);
}
template <class S, int K, int V, int TILE_V, bool I32>
inline void launch_sglang_fma_commit_flag(CommitTrackLite q, dim3 grid, bool i8, bool residual, bool tracking, hggcStream_t stream) {
  if (i8) launch_sglang_fma_commit_residual<S, K, V, TILE_V, I32, true>(q, grid, residual, tracking, stream);
  else launch_sglang_fma_commit_residual<S, K, V, TILE_V, I32, false>(q, grid, residual, tracking, stream);
}
template <class S, int K, int V, int TILE_V>
inline void launch_sglang_fma_commit_index(CommitTrackLite q, dim3 grid, bool i32, bool i8, bool residual, bool tracking, hggcStream_t stream) {
  if (i32) launch_sglang_fma_commit_flag<S, K, V, TILE_V, true>(q, grid, i8, residual, tracking, stream);
  else launch_sglang_fma_commit_flag<S, K, V, TILE_V, false>(q, grid, i8, residual, tracking, stream);
}

#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ >= 150
// Same transposed TC02 operand layout as the cached fold matrix kernel.
template <bool OperandA, class Fragment>
__device__ __forceinline__ void sglang_load_fold_tile(Fragment& fragment, const BF* base,
                                                       int pitch, int lane) {
  static_assert(sizeof(fragment.x) == sizeof(uint4));
  const int row = (lane & 7) + (OperandA ? (lane & 16) / 2 : (lane & 8));
  const int col = OperandA ? (lane & 8) : (lane & 16) / 2;
  const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + row * pitch + col));
  uint4 raw;
  asm volatile(
      "ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "r"(addr) : "memory");
  __builtin_memcpy(fragment.x, &raw, sizeof(raw));
}

// The K64 tracking and fold phases share a single FP32 checkpoint.
// Issue one group before either phase reads the tile.
template <int K, int Pitch, int Vectors, class S>
__device__ __forceinline__ void sglang_prefetch_checkpoint(S* state_tile, const S* source, int tid) {
  constexpr int E = sizeof(uint4) / sizeof(S);
  static_assert(K % E == 0 && Pitch % E == 0);
  static_assert(K == 64 && sizeof(S) == 4 && Vectors >= 1 && Vectors <= 8);
  #pragma unroll
  for (int j = 0; j < Vectors; ++j) {
    const int x = (j * 128 + tid) * E;
    const int sm = (x / K) * Pitch + x % K;
    const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(state_tile + sm));
    const S* src = source + x;
    asm volatile("ppu.cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(dst), "l"(src) : "memory");
  }
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
#endif

template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG, bool Residual, bool Tracking, int ROWS_PER_CTA = 1, bool CursorStep = false, bool PipeOld = false>
__global__ __launch_bounds__(128) void sglang_tensor_commit_kernel(CommitTrackLite q, int batch = 0) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ >= 150
  CommitLite& p = q.base;
  constexpr int CAP = 16, KP = K + 8, VP = TILE_V + 8;
  constexpr int SUB_V = (TILE_V == 64) ? 32 : TILE_V;
  constexpr int SUB_PASSES = TILE_V / SUB_V;
  constexpr int K8 = K / 8, DE = TILE_V / 8, K_TILES = K / 64, GROUPS = ((SUB_V / 16) * (K / 16)) / 4;
  constexpr int E = sizeof(uint4) / sizeof(S);
  constexpr int V_ELEMS = (SUB_V * K) / (E * 128);
  // The residual path stages a full tile in checkpoint precision.
  constexpr int STATE_PITCH = K + 8;
  // A tracked output and its fold consume the same original checkpoint.
  constexpr bool REUSE_STATE = Residual && Tracking && K == 64 && sizeof(S) == 4;
  constexpr int STATE_VECTORS = TILE_V * K / (128 * E);
  constexpr bool KEEP_OLD = !Residual && Tracking && (sizeof(S) == 2 || TILE_V == 32);
  constexpr bool PIPE_OLD = !Residual && PipeOld && !Tracking && (SUB_PASSES > 1);
  constexpr int ROW_THREADS = K / 4, RGROUPS = 128 / ROW_THREADS, V_ITERS = 16 / RGROUPS, V_STEPS = TILE_V / 16;
  static_assert((K == 64 && V == 64) || (K == 128 && V == 128));
  static_assert(TILE_V == 32 || TILE_V == 64);
  static_assert(15 * VP + TILE_V - 1 < CAP * VP && 15 * KP + K - 1 < CAP * KP);
  constexpr bool ONE_PASS_64_ALIAS = (K == 64 && TILE_V == 64 && !Residual && !Tracking && sizeof(S) == 2);
  // Reuse key storage on all wide K128 residual tiles to lower shared memory usage.
  constexpr bool ALIAS_KEYS_DELTA = Residual ? (K == 128 && TILE_V == 64)
      : ((K == 128 && Tracking) || (K == 64 && !Tracking && !ONE_PASS_64_ALIAS));
  constexpr int KEY_SLOTS = Residual ? 2 * CAP * KP : CAP * KP;
  constexpr size_t KEY_BYTES = sizeof(BF) * KEY_SLOTS;
  constexpr size_t HI_BYTES = sizeof(BF) * CAP * VP;
  constexpr size_t DELTA_BYTES = Residual ? sizeof(S) * TILE_V * STATE_PITCH
      : sizeof(float) * (ONE_PASS_64_ALIAS ? TILE_V : SUB_V) * K;
  constexpr size_t ALIAS_MIN_BYTES = KEY_BYTES + 2 * HI_BYTES;
  constexpr size_t BUF_U4 = ONE_PASS_64_ALIAS
      ? (((DELTA_BYTES > ALIAS_MIN_BYTES ? DELTA_BYTES : ALIAS_MIN_BYTES) + 15) / 16)
      : (ALIAS_KEYS_DELTA ? (((KEY_BYTES > DELTA_BYTES ? KEY_BYTES : DELTA_BYTES) + 15) / 16)
                          : ((DELTA_BYTES + 15) / 16));
  constexpr int VALUE_SLOTS = ONE_PASS_64_ALIAS ? 1 : (Residual ? 2 : 1) * CAP * VP;
  union SharedCommit {
    struct {
      __align__(32) uint4 buf[ONE_PASS_64_ALIAS ? 1 : BUF_U4];
      __align__(32) BF keys_sep[(ALIAS_KEYS_DELTA || ONE_PASS_64_ALIAS) ? 1 : KEY_SLOTS];
      __align__(32) BF hi[VALUE_SLOTS];
      __align__(32) BF lo[VALUE_SLOTS];
    } std_mem;
    __align__(32) uint4 alias_buf[ONE_PASS_64_ALIAS ? BUF_U4 : 1];
  };
  __shared__ SharedCommit smem;
  static_assert(!ONE_PASS_64_ALIAS || sizeof(smem) == 16384);
  static_assert(sizeof(smem) <= 48 * 1024);
  BF* const keys = ONE_PASS_64_ALIAS
      ? reinterpret_cast<BF*>(smem.alias_buf)
      : (ALIAS_KEYS_DELTA ? reinterpret_cast<BF*>(smem.std_mem.buf) : smem.std_mem.keys_sep);
  BF* const key_residual = keys + CAP * KP;
  BF* const hi = ONE_PASS_64_ALIAS ? (keys + CAP * KP) : smem.std_mem.hi;
  BF* const lo = ONE_PASS_64_ALIAS ? (hi + CAP * VP) : smem.std_mem.lo;
  float* const delta_smem = reinterpret_cast<float*>(ONE_PASS_64_ALIAS ? smem.alias_buf : smem.std_mem.buf);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t head = blockIdx.z;
  const int vbase = blockIdx.x * TILE_V;
  const int layer = head / p.value_heads, hv = head % p.value_heads;
  const int h = hv / (p.value_heads / p.heads);

  // Small FP32 folds already scan one row per lane. Keep the cursor with that
  // lane so each active row needs no second dependent lookup after the ballot.
  constexpr bool REUSE_FOLD_META = ROWS_PER_CTA > 1 && I32 && I8_FLAG && !Tracking &&
      !CursorStep && !Residual && !PipeOld && K == 64 && TILE_V == 64 && std::is_same_v<S, float>;
  int lane_slot = 0, lane_replay = 0, lane_pos = 0, lane_base = 0;
  uint32_t row_mask = 1u;
  if constexpr (ROWS_PER_CTA > 1) {
    bool active_r = false;
    if (lane < ROWS_PER_CTA) {
      const int r = int(blockIdx.y) + lane * int(gridDim.y);
      if (r < batch) {
        const int64_t sl = meta_index<I32>(p.slots, r);
        if constexpr (REUSE_FOLD_META) {
          lane_slot = static_cast<int>(sl);
          lane_replay = static_cast<int>(meta_index<I32>(p.replay, r));
          if (sl > p.null_slot) {
            const bool valid = sl >= 0 && sl < p.state_slots &&
                               lane_replay >= 0 && lane_replay < p.replay_slots;
            assert(valid);
            if (valid) {
              active_r = fold_enabled<I8_FLAG>(p.flush, lane_replay);
              lane_pos = static_cast<int>(meta_index<I32>(p.wp, lane_replay));
              lane_base = static_cast<int>(meta_index<I32>(p.base, lane_replay));
            }
          }
        } else if (sl > p.null_slot) {
          const int64_t rp = meta_index<I32>(p.replay, r);
          assert(sl >= 0 && sl < p.state_slots && rp >= 0 && rp < p.replay_slots);
          bool fld = false;
          if constexpr (CursorStep) {
            const int acc = static_cast<int>(meta_index<I32>(q.accepted, r));
            const int pos = static_cast<int>(meta_index<I32>(p.wp, rp));
            const bool fl0 = fold_enabled<I8_FLAG>(p.flush, rp);
            fld = (fl0 ? acc : pos + acc) > q.flush_threshold;
          } else {
            fld = fold_enabled<I8_FLAG>(p.flush, rp);
          }
          const int64_t trg = Tracking ? meta_index<I32>(q.track, r) : p.null_slot;
          const int64_t stp = Tracking ? meta_index<I32>(q.steps, r) : -1;
          const bool trk = Tracking && trg > p.null_slot && stp >= 0;
          if (fld || trk) active_r = true;
        }
      }
    }
    row_mask = __ballot_sync(0xffffffffu, active_r);
    if (row_mask == 0) return;
  }

  while (row_mask) {
    const int r_off = ROWS_PER_CTA == 1 ? 0 : (__ffs(row_mask) - 1);
    row_mask &= row_mask - 1;
    const int64_t row = ROWS_PER_CTA == 1 ? int64_t(blockIdx.y) : int64_t(int(blockIdx.y) + r_off * int(gridDim.y));
    do {
      const int64_t slot = REUSE_FOLD_META ? __shfl_sync(0xffffffffu, lane_slot, r_off)
                                           : meta_index<I32>(p.slots, row);
      const int64_t replay = REUSE_FOLD_META ? __shfl_sync(0xffffffffu, lane_replay, r_off)
                                             : meta_index<I32>(p.replay, row);
      if (slot <= p.null_slot) break;
      assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
      int n_val, base_val;
      bool fold;
      if constexpr (REUSE_FOLD_META) {
        fold = true;
        n_val = __shfl_sync(0xffffffffu, lane_pos, r_off);
        assert(n_val >= 0 && n_val <= p.capacity);
        base_val = physical_base(__shfl_sync(0xffffffffu, lane_base, r_off), p.capacity, p.extended_base);
      } else if constexpr (CursorStep) {
        const int accepted_c = static_cast<int>(meta_index<I32>(q.accepted, row));
        const int pos_c = static_cast<int>(meta_index<I32>(p.wp, replay));
        const int b0 = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
        const bool fl0 = fold_enabled<I8_FLAG>(p.flush, replay);
        assert(accepted_c >= 0 && accepted_c <= q.max_steps && pos_c >= 0 && pos_c <= p.capacity &&
               b0 >= 0 && b0 < p.capacity);
        n_val = fl0 ? accepted_c : pos_c + accepted_c;
        assert(n_val <= p.capacity);
        base_val = (fl0 && accepted_c > 0) ? ((b0 + pos_c) & (p.capacity - 1)) : b0;
        fold = n_val > q.flush_threshold;
      } else {
        fold = fold_enabled<I8_FLAG>(p.flush, replay);
        const int64_t n_raw = meta_index<I32>(p.wp, replay);
        assert(n_raw >= 0 && n_raw <= p.capacity);
        n_val = static_cast<int>(n_raw);
        base_val = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
      }
      const int64_t target = Tracking ? meta_index<I32>(q.track, row) : p.null_slot;
      const int64_t step = Tracking ? meta_index<I32>(q.steps, row) : -1;
      const bool track = Tracking && target > p.null_slot && step >= 0;
      if (!fold && !track) break;
      const int n = n_val;
      const int base = base_val;
      const int64_t accepted_raw = track ? meta_index<I32>(q.accepted, row) : 0;
      assert(accepted_raw >= 0 && accepted_raw <= p.capacity);
      const int accepted = static_cast<int>(accepted_raw);
      const int64_t track_length = track ? int64_t(n) - accepted + step + 1 : 0;
      assert(!track || (step < p.capacity && target >= 0 && target < p.state_slots));
      assert(track_length >= 0 && track_length <= p.capacity);
      const int nt = static_cast<int>(track_length);
      const bool do_fold = fold && n > 0 && !(track && target == slot);
      const bool do_track_copy = track && nt == 0 && target != slot;
      const bool do_track_mm = track && nt > 0;
      if (!do_fold && !do_track_copy && !do_track_mm) break;

      using Raw = typename std::conditional<sizeof(S) == 4, uint4, uint2>::type;
      const int64_t state_head_off = layer * p.state.stride[0] + int64_t(hv) * p.value_dim * K;
      const S* const state_src_base = static_cast<const S*>(p.state.data) + state_head_off + slot * p.state.stride[1];
      if constexpr (Tracking) {
        if (do_track_copy) {
          S* const track_dst = static_cast<S*>(p.state.data) + state_head_off + target * p.state.stride[1];
          #pragma unroll
          for (int s = 0; s < V_STEPS; ++s) {
            #pragma unroll
            for (int j = 0; j < V_ITERS; ++j) {
              const int v = vbase + s * 16 + j * RGROUPS + tid / ROW_THREADS, k = (tid % ROW_THREADS) * 4;
              const int64_t off = int64_t(v) * K + k;
              __stcs(reinterpret_cast<Raw*>(track_dst + off), *reinterpret_cast<const Raw*>(state_src_base + off));
            }
          }
          if (!do_fold) break;
        }
      }

      const int count = max(do_fold ? n : 0, do_track_mm ? nt : 0);
      if (count == 0) break;

      S* const state_tile = reinterpret_cast<S*>(smem.std_mem.buf);
      if constexpr (REUSE_STATE) {
        sglang_prefetch_checkpoint<K, STATE_PITCH, STATE_VECTORS>(state_tile, state_src_base + vbase * K, tid);
      }

      // Both phases consume prefixes of the same ring. Stage raw BF16 bits
      // before key loading, but apply each phase's weight independently.
      constexpr bool CACHE_INPUTS = REUSE_STATE && TILE_V == 64;
      uint4 cached_d{}, cached_dr{};
      float cached_gate = 0.f;
      if constexpr (CACHE_INPUTS) {
        const int t = tid >> 3, v = vbase + (tid & 7) * DE;
        if (t < count) {
          const int phys = (base + t) & (p.capacity - 1);
          cached_d = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.d.data) +
              ring_offset(p.d, layer, replay, hv, phys, p.value_dim, v, p.capacity));
          cached_dr = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.dr.data) +
              ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, v, p.capacity));
        }
        if (lane < count)
          cached_gate = read<float>(p.g, layer * p.g.stride[0] +
              replay * p.g.stride[1] + int64_t(hv) * p.capacity +
              ((base + lane) & (p.capacity - 1)));
      }

      {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < CAP * K / (8 * 128); ++i) {
          const int x = tid + i * 128, t = x / K8, k = (x % K8) * 8;
          uint4 key = zero, extra = zero;
          if (t < count) {
            const int phys = (base + t) & (p.capacity - 1);
            key = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.keys.data) +
                ring_offset(p.keys, layer, replay, h, phys, K, k, p.capacity));
            if constexpr (Residual)
              extra = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.kr.data) +
                  ring_offset(p.kr, layer, replay, h, phys, K, k, p.capacity));
          }
          *reinterpret_cast<uint4*>(keys + t * KP + k) = key;
          if constexpr (Residual) *reinterpret_cast<uint4*>(key_residual + t * KP + k) = extra;
        }
      }
      uint4 old_kept[KEEP_OLD ? SUB_PASSES * V_ELEMS : (PIPE_OLD ? V_ELEMS : 1)];
      if constexpr (KEEP_OLD) {
        #pragma unroll
        for (int sub = 0; sub < SUB_PASSES; ++sub) {
          const int vbase_sub = vbase + sub * SUB_V;
          #pragma unroll
          for (int j = 0; j < V_ELEMS; ++j) {
            const int u = j * 128 + tid;
            old_kept[sub * V_ELEMS + j] = reinterpret_cast<const uint4*>(state_src_base + int64_t(vbase_sub) * K)[u];
          }
        }
      } else if constexpr (PIPE_OLD) {
        #pragma unroll
        for (int j = 0; j < V_ELEMS; ++j) {
          const int u = j * 128 + tid;
          old_kept[j] = reinterpret_cast<const uint4*>(state_src_base + int64_t(vbase) * K)[u];
        }
      }
      using KeyTile = awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::row_major>;
      KeyTile cached_keys[ONE_PASS_64_ALIAS ? 1 : K_TILES], cached_kr[(Residual && !ONE_PASS_64_ALIAS) ? K_TILES : 1];
      if constexpr ((!Residual && Tracking) || ALIAS_KEYS_DELTA) {
        __syncthreads();
        #pragma unroll
        for (int kt_i = 0; kt_i < K_TILES; ++kt_i) {
          const int kt = (warp + kt_i * 4) * 16;
          if constexpr (Residual) {
            sglang_load_fold_tile<false>(cached_keys[kt_i], keys + kt, KP, lane);
            sglang_load_fold_tile<false>(cached_kr[kt_i], key_residual + kt, KP, lane);
          } else {
            awmma::load_matrix_sync(cached_keys[kt_i], keys + kt, KP);
          }
        }
        if constexpr (Residual) __syncthreads();
      }

      const int dt = tid >> 3, dv = (tid & 7) * DE;
      constexpr int PHASES = Tracking ? 2 : 1;
      #pragma unroll 1
      for (int phase = 0; phase < PHASES; ++phase) {
        const bool active = Tracking ? (phase == 0 ? do_track_mm : do_fold) : do_fold;
        if (!active) continue;
        const int length = Tracking ? (phase == 0 ? nt : n) : n;
        const int64_t dst_slot = Tracking ? (phase == 0 ? target : slot) : slot;
        constexpr bool EARLY_OLD = K == 64 && TILE_V == 64 && sizeof(S) == 4 && !Residual && !Tracking && !KEEP_OLD && !PIPE_OLD;
        uint4 old_sub[(Residual || KEEP_OLD || PIPE_OLD || ONE_PASS_64_ALIAS) ? 1 : V_ELEMS];
        if constexpr (Residual && !REUSE_STATE) {
          // Start the phase-local copy before scanning the gates and splitting D/Dr.
          // A wide FP32 tile needs two groups. Moving this loop into the shared
          // prefetch helper increases code size on the K128 tracking path.
          static_assert(K % E == 0 && STATE_PITCH % E == 0);
          static_assert(STATE_VECTORS >= 1 && STATE_VECTORS <= 16);
          #pragma unroll
          for (int j = 0; j < STATE_VECTORS; ++j) {
            const int x = (j * 128 + tid) * E;
            const int sm = (x / K) * STATE_PITCH + x % K;
            const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(state_tile + sm));
            const S* src = state_src_base + vbase * K + x;
            asm volatile("ppu.cp.async.ca.shared.global [%0], [%1], 16;"
                         :: "r"(dst), "l"(src) : "memory");
            if ((j & 7) == 7 || j + 1 == STATE_VECTORS)
              asm volatile("ppu.cp.async.commit_group;" ::: "memory");
          }
        }
        if constexpr (EARLY_OLD) {
          #pragma unroll
          for (int j = 0; j < V_ELEMS; ++j) {
            const int u = j * 128 + tid;
            old_sub[j] = reinterpret_cast<const uint4*>(state_src_base + int64_t(vbase) * K)[u];
          }
        }
        const int t_gate = length - 1 - lane;
        float gate;
        if constexpr (CACHE_INPUTS) {
          // All lanes must participate. Preserve the original reverse scan
          // including its zero padding and FP32 reduction order.
          const float g = __shfl_sync(0xffffffffu, cached_gate, t_gate & 31);
          gate = t_gate >= 0 ? g : 0.f;
        } else {
          gate = t_gate >= 0 ? read<float>(p.g, layer * p.g.stride[0] +
              replay * p.g.stride[1] + int64_t(hv) * p.capacity +
              ((base + t_gate) & (p.capacity - 1))) : 0.f;
        }
        const float prefix = warp_inclusive_sum(gate, lane);
        const float previous = __shfl_up_sync(0xffffffffu, prefix, 1);
        const float total = __shfl_sync(0xffffffffu, prefix, 31);
        const float weight = t_gate >= 0 ? expf(lane == 0 ? 0.f : previous) : 0.f;
        const float decay = expf(total);
        const float w = __shfl_sync(0xffffffffu, weight, (length - 1 - dt) & 31);

        alignas(16) BF hi_pack[DE] = {}, lo_pack[DE] = {};
        alignas(16) BF dr_hi[Residual ? DE : 1] = {}, dr_lo[Residual ? DE : 1] = {};
        if (dt < length) {
          float u[DE];
          const int phys = (base + dt) & (p.capacity - 1);
          if constexpr (CACHE_INPUTS)
            load_bf16x8(&cached_d, u);
          else if constexpr (DE == 8)
            load_bf16x8(static_cast<const BF*>(p.d.data) +
                ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u);
          else
            load_bf16x4(static_cast<const BF*>(p.d.data) +
                ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u);
          #pragma unroll
          for (int e = 0; e < DE; ++e) {
            const float scaled = u[e] * w;
            hi_pack[e] = BF(scaled);
            lo_pack[e] = BF(scaled - float(hi_pack[e]));
          }
          if constexpr (Residual) {
            float r[DE];
            if constexpr (CACHE_INPUTS)
              load_bf16x8(&cached_dr, r);
            else if constexpr (DE == 8)
              load_bf16x8(static_cast<const BF*>(p.dr.data) +
                  ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
            else
              load_bf16x4(static_cast<const BF*>(p.dr.data) +
                  ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
            // D_low can be smaller than one ULP of the weighted D_high rounding error.
            // Split it independently so cancellation of D_high cannot erase D_low.
            #pragma unroll
            for (int e = 0; e < DE; ++e) {
              const float scaled = r[e] * w;
              dr_hi[e] = BF(scaled);
              dr_lo[e] = BF(scaled - float(dr_hi[e]));
            }
          }
        }
        using PackVec = typename std::conditional<DE == 8, uint4, uint2>::type;
        *reinterpret_cast<PackVec*>(hi + dt * VP + dv) = *reinterpret_cast<const PackVec*>(hi_pack);
        *reinterpret_cast<PackVec*>(lo + dt * VP + dv) = *reinterpret_cast<const PackVec*>(lo_pack);
        if constexpr (Residual) {
          const int off = (CAP + dt) * VP + dv;
          *reinterpret_cast<PackVec*>(hi + off) = *reinterpret_cast<const PackVec*>(dr_hi);
          *reinterpret_cast<PackVec*>(lo + off) = *reinterpret_cast<const PackVec*>(dr_lo);
        }
        if constexpr (Residual && !REUSE_STATE) {
          asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        S* const state_dst_base = static_cast<S*>(p.state.data) + state_head_off + dst_slot * p.state.stride[1];
        if constexpr (Residual) {
          using A = awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major>;
          using Acc = awmma::fragment<awmma::accumulator, 16, 16, 16, float>;
          using Pair = typename std::conditional<sizeof(S) == 4, uint2, uint32_t>::type;
          static_assert(Acc::num_elements == 8 && sizeof(Pair) == 2 * sizeof(S));
          if constexpr (!ALIAS_KEYS_DELTA) {
            if (!REUSE_STATE || phase == 0 || !do_track_mm) {
              #pragma unroll
              for (int ks = 0; ks < K_TILES; ++ks) {
                const int kt = 16 * warp + 64 * ks;
                sglang_load_fold_tile<false>(cached_keys[ks], keys + kt, KP, lane);
                sglang_load_fold_tile<false>(cached_kr[ks], key_residual + kt, KP, lane);
              }
            }
          }
          if constexpr (REUSE_STATE) {
            if (phase == 0 || !do_track_mm) {
              asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
              __syncthreads();
            }
          }
          // A warp owns the same K columns for the whole tile. Each accumulator
          // pair replaces its own two checkpoint values, without a CTA round trip.
          constexpr int V_UNROLL = (K == 64 && (TILE_V == 32 || (REUSE_STATE && TILE_V == 64 && ROWS_PER_CTA == 1))) ? 2 : 1;
          #pragma unroll V_UNROLL
          for (int vt = 0; vt < TILE_V; vt += 16) {
            A a_hi, a_lo, r_hi, r_lo;
            sglang_load_fold_tile<true>(a_hi, hi + vt, VP, lane);
            sglang_load_fold_tile<true>(a_lo, lo + vt, VP, lane);
            sglang_load_fold_tile<true>(r_hi, hi + CAP * VP + vt, VP, lane);
            sglang_load_fold_tile<true>(r_lo, lo + CAP * VP + vt, VP, lane);
            #pragma unroll
            for (int ks = 0; ks < K_TILES; ++ks) {
              const int kt = 16 * warp + 64 * ks;
              Acc delta, key_low, value_low, cross;
              awmma::fill_fragment(delta, 0.f);
              awmma::fill_fragment(key_low, 0.f);
              awmma::fill_fragment(value_low, 0.f);
              awmma::fill_fragment(cross, 0.f);
              awmma::mma_sync(delta, a_hi, cached_keys[ks], delta);
              awmma::mma_sync(delta, a_lo, cached_keys[ks], delta);
              awmma::mma_sync(key_low, a_hi, cached_kr[ks], key_low);
              awmma::mma_sync(key_low, a_lo, cached_kr[ks], key_low);
              awmma::mma_sync(value_low, r_hi, cached_keys[ks], value_low);
              awmma::mma_sync(value_low, r_lo, cached_keys[ks], value_low);
              awmma::mma_sync(cross, r_hi, cached_kr[ks], cross);
              awmma::mma_sync(cross, r_lo, cached_kr[ks], cross);
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int v = vt + (lane >> 2) + (i & 1) * 8;
                const int k = kt + (lane & 3) * 2 + (i >> 1) * 8;
                Pair* const ptr = reinterpret_cast<Pair*>(state_tile + v * STATE_PITCH + k);
                const Pair old_pair = *ptr;
                S old[2], out[2];
                __builtin_memcpy(old, &old_pair, sizeof(Pair));
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                  const int e = 2 * i + j;
                  const float correction = (key_low.x[e] + value_low.x[e]) + cross.x[e];
                  out[j] = S(fmaf(float(old[j]), decay, delta.x[e]) + correction);
                }
                Pair packed;
                __builtin_memcpy(&packed, out, sizeof(Pair));
                constexpr bool DIRECT_PAIR_WRITE = REUSE_STATE ||
                    (K == 64 && TILE_V == 32 && sizeof(S) == 4 && Residual && !Tracking && ROWS_PER_CTA == 1);
                if constexpr (DIRECT_PAIR_WRITE) {
                  // Keep the original tile intact for a possible second prefix,
                  // or skip the SMEM round trip on small single-row FP32 tiles.
                  __stcs(reinterpret_cast<Pair*>(state_dst_base + (vbase + v) * K + k), packed);
                } else {
                  *ptr = packed;
                }
              }
            }
          }
          constexpr bool DIRECT_PAIR_WRITE = REUSE_STATE ||
              (K == 64 && TILE_V == 32 && sizeof(S) == 4 && Residual && !Tracking && ROWS_PER_CTA == 1);
          if constexpr (!DIRECT_PAIR_WRITE) {
            __syncthreads();
            #pragma unroll 4
            for (int j = 0; j < STATE_VECTORS; ++j) {
              const int x = (j * 128 + tid) * E;
              const int sm = (x / K) * STATE_PITCH + x % K;
              const uint4 out = *reinterpret_cast<const uint4*>(state_tile + sm);
              __stcs(reinterpret_cast<uint4*>(state_dst_base + vbase * K + x), out);
            }
          }
          if (Tracking && phase == 0 && do_fold) __syncthreads();
        } else if constexpr (ONE_PASS_64_ALIAS) {
          awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major> a_hi, a_lo;
          awmma::load_matrix_sync(a_hi, hi + warp * 16, VP);
          awmma::load_matrix_sync(a_lo, lo + warp * 16, VP);
          KeyTile b_k[4];
          #pragma unroll
          for (int ki = 0; ki < 4; ++ki) {
            awmma::load_matrix_sync(b_k[ki], keys + ki * 16, KP);
          }
          __syncthreads();
          #pragma unroll
          for (int ki = 0; ki < 4; ++ki) {
            awmma::fragment<awmma::accumulator, 16, 16, 16, float> delta;
            awmma::fill_fragment(delta, 0.f);
            awmma::mma_sync(delta, a_hi, b_k[ki], delta);
            awmma::mma_sync(delta, a_lo, b_k[ki], delta);
            awmma::store_matrix_sync(delta_smem + (warp * 16) * K + ki * 16, delta, K, awmma::mem_row_major);
          }
          __syncthreads();
          constexpr int V_ELEMS_ALL = (TILE_V * K) / (E * 128);
          constexpr int CHUNK = V_ELEMS_ALL > 4 ? 4 : V_ELEMS_ALL;
          #pragma unroll
          for (int base_j = 0; base_j < V_ELEMS_ALL; base_j += CHUNK) {
            uint4 old_c[CHUNK];
            #pragma unroll
            for (int jj = 0; jj < CHUNK; ++jj) {
              const int u = (base_j + jj) * 128 + tid;
              old_c[jj] = reinterpret_cast<const uint4*>(state_src_base + int64_t(vbase) * K)[u];
            }
            #pragma unroll
            for (int jj = 0; jj < CHUNK; ++jj) {
              const int u = (base_j + jj) * 128 + tid;
              const int ebase = u * E;
              const uint4 old_j = old_c[jj];
              if constexpr (std::is_same_v<S, float>) {
                const float* oldp = reinterpret_cast<const float*>(&old_j);
                const float4 dv4 = *reinterpret_cast<const float4*>(delta_smem + ebase);
                const float4 res = make_float4(
                    fmaf(oldp[0], decay, dv4.x), fmaf(oldp[1], decay, dv4.y),
                    fmaf(oldp[2], decay, dv4.z), fmaf(oldp[3], decay, dv4.w));
                uint4 out_u4;
                __builtin_memcpy(&out_u4, &res, sizeof(out_u4));
                __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase) * K) + u, out_u4);
              } else {
                const S* oldp = reinterpret_cast<const S*>(&old_j);
                const float4 d0 = *reinterpret_cast<const float4*>(delta_smem + ebase);
                const float4 d1 = *reinterpret_cast<const float4*>(delta_smem + ebase + 4);
                S outp[8] = {
                    S(fmaf(float(oldp[0]), decay, d0.x)), S(fmaf(float(oldp[1]), decay, d0.y)),
                    S(fmaf(float(oldp[2]), decay, d0.z)), S(fmaf(float(oldp[3]), decay, d0.w)),
                    S(fmaf(float(oldp[4]), decay, d1.x)), S(fmaf(float(oldp[5]), decay, d1.y)),
                    S(fmaf(float(oldp[6]), decay, d1.z)), S(fmaf(float(oldp[7]), decay, d1.w))};
                uint4 out_u4;
                __builtin_memcpy(&out_u4, outp, sizeof(out_u4));
                __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase) * K) + u, out_u4);
              }
            }
          }
        } else {
        if constexpr (!Tracking && !ALIAS_KEYS_DELTA) {
          #pragma unroll
          for (int kt_i = 0; kt_i < K_TILES; ++kt_i) {
            const int kt = (warp + kt_i * 4) * 16;
            awmma::load_matrix_sync(cached_keys[kt_i], keys + kt, KP);
          }
        }
        #pragma unroll
        for (int sub = 0; sub < SUB_PASSES; ++sub) {
          const int vbase_sub = vbase + sub * SUB_V;
          if constexpr (!KEEP_OLD && !PIPE_OLD && !EARLY_OLD) {
            if (sub == 0) {
              #pragma unroll
              for (int j = 0; j < V_ELEMS; ++j) {
                const int u = j * 128 + tid;
                old_sub[j] = reinterpret_cast<const uint4*>(state_src_base + int64_t(vbase) * K)[u];
              }
            }
          }
          #pragma unroll
          for (int group = 0; group < GROUPS; ++group) {
            const int tile = group * 4 + warp;
            const int vt = (tile / (K / 16)) * 16, kt = (tile % (K / 16)) * 16;
            const int k_slot = group & (K_TILES - 1);
            awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major> a_hi, a_lo;
            awmma::load_matrix_sync(a_hi, hi + sub * SUB_V + vt, VP);
            awmma::load_matrix_sync(a_lo, lo + sub * SUB_V + vt, VP);
            awmma::fragment<awmma::accumulator, 16, 16, 16, float> delta;
            awmma::fill_fragment(delta, 0.f);
            awmma::mma_sync(delta, a_hi, cached_keys[k_slot], delta);
            awmma::mma_sync(delta, a_lo, cached_keys[k_slot], delta);
            awmma::store_matrix_sync(delta_smem + vt * K + kt, delta, K, awmma::mem_row_major);
          }
          __syncthreads();

          #pragma unroll
          for (int j = 0; j < V_ELEMS; ++j) {
            const int u = j * 128 + tid;
            const int ebase = u * E;
            const uint4 old_j = KEEP_OLD ? old_kept[sub * V_ELEMS + j] : (PIPE_OLD ? old_kept[j] : old_sub[(!KEEP_OLD && !PIPE_OLD) ? j : 0]);
            if constexpr (std::is_same_v<S, float>) {
              const float* oldp = reinterpret_cast<const float*>(&old_j);
              const float4 dv4 = *reinterpret_cast<const float4*>(delta_smem + ebase);
              const float4 res = make_float4(
                  fmaf(oldp[0], decay, dv4.x), fmaf(oldp[1], decay, dv4.y),
                  fmaf(oldp[2], decay, dv4.z), fmaf(oldp[3], decay, dv4.w));
              uint4 out_u4;
              __builtin_memcpy(&out_u4, &res, sizeof(out_u4));
              __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase_sub) * K) + u, out_u4);
            } else {
              const S* oldp = reinterpret_cast<const S*>(&old_j);
              const float4 d0 = *reinterpret_cast<const float4*>(delta_smem + ebase);
              const float4 d1 = *reinterpret_cast<const float4*>(delta_smem + ebase + 4);
              S outp[8] = {
                  S(fmaf(float(oldp[0]), decay, d0.x)), S(fmaf(float(oldp[1]), decay, d0.y)),
                  S(fmaf(float(oldp[2]), decay, d0.z)), S(fmaf(float(oldp[3]), decay, d0.w)),
                  S(fmaf(float(oldp[4]), decay, d1.x)), S(fmaf(float(oldp[5]), decay, d1.y)),
                  S(fmaf(float(oldp[6]), decay, d1.z)), S(fmaf(float(oldp[7]), decay, d1.w))};
              uint4 out_u4;
              __builtin_memcpy(&out_u4, outp, sizeof(out_u4));
              __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase_sub) * K) + u, out_u4);
            }
          }
          if constexpr (!KEEP_OLD && !PIPE_OLD) {
            if (sub + 1 < SUB_PASSES) {
              const int vbase_next = vbase + (sub + 1) * SUB_V;
              #pragma unroll
              for (int j = 0; j < V_ELEMS; ++j) {
                const int u = j * 128 + tid;
                old_sub[j] = reinterpret_cast<const uint4*>(state_src_base + int64_t(vbase_next) * K)[u];
              }
            }
          }
          if constexpr (PIPE_OLD) {
            if (sub + 1 < SUB_PASSES) {
              const int vbase_next = vbase + (sub + 1) * SUB_V;
              #pragma unroll
              for (int j = 0; j < V_ELEMS; ++j) {
                const int u = j * 128 + tid;
                old_kept[j] = reinterpret_cast<const uint4*>(state_src_base + int64_t(vbase_next) * K)[u];
              }
            }
          }
          if (sub + 1 < SUB_PASSES || (Tracking && phase == 0 && do_fold)) __syncthreads();
        }
        }
      }
    } while (false);
    if constexpr (ROWS_PER_CTA > 1) {
      if (row_mask) __syncthreads();
    }
  }
#endif
}

template <class BF>
__device__ __forceinline__ void load_bf16x2_ws(const BF* src, float (&out)[2]) {
  const uint32_t raw = *reinterpret_cast<const uint32_t*>(src);
  uint16_t b0 = static_cast<uint16_t>(raw & 0xffffu);
  uint16_t b1 = static_cast<uint16_t>(raw >> 16);
  BF f0, f1;
  memcpy(&f0, &b0, 2);
  memcpy(&f1, &b1, 2);
  out[0] = float(f0);
  out[1] = float(f1);
}

template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG, bool Residual, bool Tracking, int ROWS_PER_CTA = 1, bool CursorStep = false>
__global__ __launch_bounds__(128, 4) void sglang_ws_commit_kernel(CommitTrackLite q, int batch = 0) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ >= 150
  CommitLite& p = q.base;
  constexpr int CAP = 16, KP = K + 8, VP = TILE_V + 8;
  constexpr int K8 = K / 8, DE = TILE_V / 8, V_STEPS = TILE_V / 16, K_STEPS = K / 16;
  constexpr int ROW_THREADS = K / 4, GROUPS = 128 / ROW_THREADS, V_ITERS = 16 / GROUPS;
  static_assert((K == 64 && V == 64) || (K == 128 && V == 128));
  static_assert(TILE_V == 16 || TILE_V == 32 || TILE_V == 64);
  static_assert(std::is_same_v<S, float> || std::is_same_v<S, BF>);
  __shared__ __align__(32) BF keys[CAP * KP];
  __shared__ __align__(32) BF key_residual[Residual ? CAP * KP : 1];
  __shared__ __align__(32) BF hi[CAP * VP];
  __shared__ __align__(32) BF lo[CAP * VP];
  __shared__ __align__(32) float ws_buf[4 * 16 * 16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t head = blockIdx.z;
  const int vbase = blockIdx.x * TILE_V;
  const int layer = head / p.value_heads, hv = head % p.value_heads;
  const int h = hv / (p.value_heads / p.heads);

  uint32_t row_mask = 1u;
  if constexpr (ROWS_PER_CTA > 1) {
    bool active_r = false;
    if (lane < ROWS_PER_CTA) {
      const int r = int(blockIdx.y) + lane * int(gridDim.y);
      if (r < batch) {
        const int64_t sl = meta_index<I32>(p.slots, r);
        if (sl > p.null_slot) {
          const int64_t rp = meta_index<I32>(p.replay, r);
          assert(sl >= 0 && sl < p.state_slots && rp >= 0 && rp < p.replay_slots);
          bool fld = false;
          if constexpr (CursorStep) {
            const int acc = static_cast<int>(meta_index<I32>(q.accepted, r));
            const int pos = static_cast<int>(meta_index<I32>(p.wp, rp));
            const bool fl0 = fold_enabled<I8_FLAG>(p.flush, rp);
            fld = (fl0 ? acc : pos + acc) > q.flush_threshold;
          } else {
            fld = fold_enabled<I8_FLAG>(p.flush, rp);
          }
          const int64_t trg = Tracking ? meta_index<I32>(q.track, r) : p.null_slot;
          const int64_t stp = Tracking ? meta_index<I32>(q.steps, r) : -1;
          const bool trk = Tracking && trg > p.null_slot && stp >= 0;
          if (fld || trk) active_r = true;
        }
      }
    }
    row_mask = __ballot_sync(0xffffffffu, active_r);
    if (row_mask == 0) return;
  }

  while (row_mask) {
    const int r_off = ROWS_PER_CTA == 1 ? 0 : (__ffs(row_mask) - 1);
    row_mask &= row_mask - 1;
    const int64_t row = ROWS_PER_CTA == 1 ? int64_t(blockIdx.y) : int64_t(int(blockIdx.y) + r_off * int(gridDim.y));
    do {
      const int64_t slot = meta_index<I32>(p.slots, row), replay = meta_index<I32>(p.replay, row);
      if (slot <= p.null_slot) break;
      assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
      int n_val, base_val;
      bool fold;
      if constexpr (CursorStep) {
        const int accepted_c = static_cast<int>(meta_index<I32>(q.accepted, row));
        const int pos_c = static_cast<int>(meta_index<I32>(p.wp, replay));
        const int b0 = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
        const bool fl0 = fold_enabled<I8_FLAG>(p.flush, replay);
        assert(accepted_c >= 0 && accepted_c <= q.max_steps && pos_c >= 0 && pos_c <= p.capacity &&
               b0 >= 0 && b0 < p.capacity);
        n_val = fl0 ? accepted_c : pos_c + accepted_c;
        assert(n_val <= p.capacity);
        base_val = (fl0 && accepted_c > 0) ? ((b0 + pos_c) & (p.capacity - 1)) : b0;
        fold = n_val > q.flush_threshold;
      } else {
        fold = fold_enabled<I8_FLAG>(p.flush, replay);
        const int64_t n_raw = meta_index<I32>(p.wp, replay);
        assert(n_raw >= 0 && n_raw <= p.capacity);
        n_val = static_cast<int>(n_raw);
        base_val = physical_base(meta_index<I32>(p.base, replay), p.capacity, p.extended_base);
      }
      const int64_t target = Tracking ? meta_index<I32>(q.track, row) : p.null_slot;
      const int64_t step = Tracking ? meta_index<I32>(q.steps, row) : -1;
      const bool track = Tracking && target > p.null_slot && step >= 0;
      if (!fold && !track) break;
      const int n = n_val, base = base_val;
      const int64_t accepted_raw = track ? meta_index<I32>(q.accepted, row) : 0;
      assert(accepted_raw >= 0 && accepted_raw <= p.capacity);
      const int accepted = static_cast<int>(accepted_raw);
      const int64_t track_length = track ? int64_t(n) - accepted + step + 1 : 0;
      assert(!track || (step < p.capacity && target >= 0 && target < p.state_slots));
      assert(track_length >= 0 && track_length <= p.capacity);
      const int nt = static_cast<int>(track_length);
      const bool do_fold = fold && n > 0 && !(track && target == slot);
      const bool do_track_copy = track && nt == 0 && target != slot;
      const bool do_track_mm = track && nt > 0;
      if (!do_fold && !do_track_copy && !do_track_mm) break;

      using Raw = typename std::conditional<sizeof(S) == 4, uint4, uint2>::type;
      const int64_t state_head_off = layer * p.state.stride[0] + int64_t(hv) * p.value_dim * K;
      const S* const state_src_base = static_cast<const S*>(p.state.data) + state_head_off + slot * p.state.stride[1];
      if constexpr (Tracking) {
        if (do_track_copy) {
          S* const track_dst = static_cast<S*>(p.state.data) + state_head_off + target * p.state.stride[1];
          #pragma unroll
          for (int s = 0; s < V_STEPS; ++s) {
            #pragma unroll
            for (int j = 0; j < V_ITERS; ++j) {
              const int v = vbase + s * 16 + j * GROUPS + tid / ROW_THREADS, k = (tid % ROW_THREADS) * 4;
              const int64_t off = int64_t(v) * K + k;
              __stcs(reinterpret_cast<Raw*>(track_dst + off), *reinterpret_cast<const Raw*>(state_src_base + off));
            }
          }
          if (!do_fold) break;
        }
      }

      const int count = max(do_fold ? n : 0, do_track_mm ? nt : 0);
      if (count == 0) break;

      const int s = (V_STEPS == 4) ? warp : ((V_STEPS == 2) ? (warp & 1) : 0);
      const int vt = s * 16;
      const int kh_start = (V_STEPS == 4) ? 0 : ((V_STEPS == 2) ? (warp >> 1) : warp);
      const int kh_step = (V_STEPS == 4) ? 1 : ((V_STEPS == 2) ? 2 : 4);
      const int sr = lane >> 2, sc4 = (lane & 3) * 4;

      {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < CAP * K / (8 * 128); ++i) {
          const int x = tid + i * 128, t = x / K8, k = (x % K8) * 8;
          uint4 key = zero, extra = zero;
          if (t < count) {
            const int phys = (base + t) & (p.capacity - 1);
            key = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.keys.data) +
                ring_offset(p.keys, layer, replay, h, phys, K, k, p.capacity));
            if constexpr (Residual)
              extra = *reinterpret_cast<const uint4*>(static_cast<const BF*>(p.kr.data) +
                  ring_offset(p.kr, layer, replay, h, phys, K, k, p.capacity));
          }
          *reinterpret_cast<uint4*>(keys + t * KP + k) = key;
          if constexpr (Residual) *reinterpret_cast<uint4*>(key_residual + t * KP + k) = extra;
        }
      }

      const int dt = tid >> 3, dv = (tid & 7) * DE;
      float u_cached[Tracking ? DE : 1] = {};
      if constexpr (Tracking) {
        if (dt < count) {
          const int phys = (base + dt) & (p.capacity - 1);
          if constexpr (DE == 8)
            load_bf16x8(static_cast<const BF*>(p.d.data) +
                ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u_cached);
          else if constexpr (DE == 4)
            load_bf16x4(static_cast<const BF*>(p.d.data) +
                ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u_cached);
          else
            load_bf16x2_ws(static_cast<const BF*>(p.d.data) +
                ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u_cached);
          if constexpr (Residual) {
            float r[DE];
            if constexpr (DE == 8)
              load_bf16x8(static_cast<const BF*>(p.dr.data) +
                  ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
            else if constexpr (DE == 4)
              load_bf16x4(static_cast<const BF*>(p.dr.data) +
                  ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
            else
              load_bf16x2_ws(static_cast<const BF*>(p.dr.data) +
                  ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
            #pragma unroll
            for (int e = 0; e < DE; ++e) u_cached[e] += r[e];
          }
        }
      }

      constexpr int PHASES = Tracking ? 2 : 1;
      #pragma unroll 1
      for (int phase = 0; phase < PHASES; ++phase) {
        const bool active = Tracking ? (phase == 0 ? do_track_mm : do_fold) : do_fold;
        if (!active) continue;
        const int length = Tracking ? (phase == 0 ? nt : n) : n;
        const int64_t dst_slot = Tracking ? (phase == 0 ? target : slot) : slot;
        const int t_gate = length - 1 - lane;
        const float gate = t_gate >= 0 ? read<float>(p.g, layer * p.g.stride[0] +
            replay * p.g.stride[1] + int64_t(hv) * p.capacity +
            ((base + t_gate) & (p.capacity - 1))) : 0.f;
        const float prefix = warp_inclusive_sum(gate, lane);
        const float previous = __shfl_up_sync(0xffffffffu, prefix, 1);
        const float total = __shfl_sync(0xffffffffu, prefix, 31);
        const float weight = t_gate >= 0 ? expf(lane == 0 ? 0.f : previous) : 0.f;
        const float decay = expf(total);
        const float w = __shfl_sync(0xffffffffu, weight, (length - 1 - dt) & 31);

        alignas(16) BF hi_pack[DE] = {}, lo_pack[DE] = {};
        if (dt < length) {
          float u[DE];
          if constexpr (Tracking) {
            #pragma unroll
            for (int e = 0; e < DE; ++e) u[e] = u_cached[e];
          } else {
            const int phys = (base + dt) & (p.capacity - 1);
            if constexpr (DE == 8)
              load_bf16x8(static_cast<const BF*>(p.d.data) +
                  ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u);
            else if constexpr (DE == 4)
              load_bf16x4(static_cast<const BF*>(p.d.data) +
                  ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u);
            else
              load_bf16x2_ws(static_cast<const BF*>(p.d.data) +
                  ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u);
            if constexpr (Residual) {
              float r[DE];
              if constexpr (DE == 8)
                load_bf16x8(static_cast<const BF*>(p.dr.data) +
                    ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
              else if constexpr (DE == 4)
                load_bf16x4(static_cast<const BF*>(p.dr.data) +
                    ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
              else
                load_bf16x2_ws(static_cast<const BF*>(p.dr.data) +
                    ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
              #pragma unroll
              for (int e = 0; e < DE; ++e) u[e] += r[e];
            }
          }
          #pragma unroll
          for (int e = 0; e < DE; ++e) {
            const float scaled = u[e] * w;
            const BF bhi = BF(scaled);
            hi_pack[e] = bhi;
            lo_pack[e] = BF(scaled - float(bhi));
          }
        }
        using WsPackVec = typename std::conditional<DE == 8, uint4, typename std::conditional<DE == 4, uint2, uint32_t>::type>::type;
        *reinterpret_cast<WsPackVec*>(hi + dt * VP + dv) = *reinterpret_cast<const WsPackVec*>(hi_pack);
        *reinterpret_cast<WsPackVec*>(lo + dt * VP + dv) = *reinterpret_cast<const WsPackVec*>(lo_pack);
        __syncthreads();

        S* const state_dst_base = static_cast<S*>(p.state.data) + state_head_off + dst_slot * p.state.stride[1];
        awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major> a_hi, a_lo;
        awmma::load_matrix_sync(a_hi, hi + vt, VP);
        awmma::load_matrix_sync(a_lo, lo + vt, VP);
        Raw cur_old0 = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + vt + sr) * K + kh_start * 16 + sc4);
        Raw cur_old1 = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + vt + sr + 8) * K + kh_start * 16 + sc4);
        #pragma unroll
        for (int kh = kh_start; kh < K_STEPS; kh += kh_step) {
          const int kt = kh * 16;
          Raw raw_old0 = cur_old0, raw_old1 = cur_old1;
          awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::row_major> b_hi;
          awmma::fragment<awmma::accumulator, 16, 16, 16, float> delta;
          awmma::fill_fragment(delta, 0.f);
          awmma::load_matrix_sync(b_hi, keys + kt, KP);
          awmma::mma_sync(delta, a_hi, b_hi, delta);
          awmma::mma_sync(delta, a_lo, b_hi, delta);
          if constexpr (Residual) {
            awmma::load_matrix_sync(b_hi, key_residual + kt, KP);
            awmma::mma_sync(delta, a_hi, b_hi, delta);
            awmma::mma_sync(delta, a_lo, b_hi, delta);
          }
          if (kh + kh_step < K_STEPS) {
            const int nkt = (kh + kh_step) * 16;
            cur_old0 = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + vt + sr) * K + nkt + sc4);
            cur_old1 = *reinterpret_cast<const Raw*>(state_src_base + int64_t(vbase + vt + sr + 8) * K + nkt + sc4);
          }
          float* const ws = ws_buf + warp * (16 * 16);
          awmma::store_matrix_sync(ws, delta, 16, awmma::mem_row_major);
          __syncwarp();
          const float4 d0 = *reinterpret_cast<const float4*>(ws + sr * 16 + sc4);
          const float4 d1 = *reinterpret_cast<const float4*>(ws + (sr + 8) * 16 + sc4);
          if constexpr (std::is_same_v<S, float>) {
            float4 f_old0, f_old1;
            __builtin_memcpy(&f_old0, &raw_old0, sizeof(f_old0));
            __builtin_memcpy(&f_old1, &raw_old1, sizeof(f_old1));
            const float4 out0 = make_float4(fmaf(f_old0.x, decay, d0.x), fmaf(f_old0.y, decay, d0.y),
                                            fmaf(f_old0.z, decay, d0.z), fmaf(f_old0.w, decay, d0.w));
            const float4 out1 = make_float4(fmaf(f_old1.x, decay, d1.x), fmaf(f_old1.y, decay, d1.y),
                                            fmaf(f_old1.z, decay, d1.z), fmaf(f_old1.w, decay, d1.w));
            uint4 u0, u1;
            __builtin_memcpy(&u0, &out0, sizeof(u0));
            __builtin_memcpy(&u1, &out1, sizeof(u1));
            __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase + vt + sr) * K + kt + sc4), u0);
            __stcs(reinterpret_cast<uint4*>(state_dst_base + int64_t(vbase + vt + sr + 8) * K + kt + sc4), u1);
          } else {
            float b_old0[4], b_old1[4];
            load_bf16x4(reinterpret_cast<const BF*>(&raw_old0), b_old0);
            load_bf16x4(reinterpret_cast<const BF*>(&raw_old1), b_old1);
            const uint2 u0 = make_uint2(
                pack_bf16x2(fmaf(b_old0[0], decay, d0.x), fmaf(b_old0[1], decay, d0.y)),
                pack_bf16x2(fmaf(b_old0[2], decay, d0.z), fmaf(b_old0[3], decay, d0.w)));
            const uint2 u1 = make_uint2(
                pack_bf16x2(fmaf(b_old1[0], decay, d1.x), fmaf(b_old1[1], decay, d1.y)),
                pack_bf16x2(fmaf(b_old1[2], decay, d1.z), fmaf(b_old1[3], decay, d1.w)));
            __stcs(reinterpret_cast<uint2*>(state_dst_base + int64_t(vbase + vt + sr) * K + kt + sc4), u0);
            __stcs(reinterpret_cast<uint2*>(state_dst_base + int64_t(vbase + vt + sr + 8) * K + kt + sc4), u1);
          }
        }
        if (Tracking && phase == 0 && do_fold) __syncthreads();
      }
    } while (false);
    if constexpr (ROWS_PER_CTA > 1) {
      if (row_mask) __syncthreads();
    }
  }
#endif
}

template <int GQA_HEADS>
__global__ __launch_bounds__(128) void sglang_tensor_commit_gqa_kernel(CommitTrackLite q) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ >= 150
  static_assert(GQA_HEADS == 4 || GQA_HEADS == 8);
  CommitLite& p = q.base;
  constexpr int K = 128, TILE_V = 32, CAP = 16, KP = K + 8, VP = TILE_V + 8;
  constexpr int K8 = K / 8, DE = TILE_V / 8, K_TILES = K / 64;
  constexpr int E = 4, STATE_PITCH = K + 8;
  constexpr int STATE_VECTORS = TILE_V * K / (128 * E);
  struct SharedGqa {
    __align__(32) uint4 buf[(sizeof(float) * TILE_V * STATE_PITCH + 15) / 16];
    __align__(32) BF keys[2 * CAP * KP];
    __align__(32) BF hi[2 * CAP * VP];
    __align__(32) BF lo[2 * CAP * VP];
  };
  __shared__ SharedGqa smem;
  static_assert(sizeof(smem) <= 48 * 1024);
  BF* const keys = smem.keys;
  BF* const key_residual = keys + CAP * KP;
  BF* const hi = smem.hi;
  BF* const lo = smem.lo;
  float* const state_tile = reinterpret_cast<float*>(smem.buf);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int vbase = blockIdx.x * TILE_V;
  const int64_t row = blockIdx.y;
  const int hv_groups = p.value_heads / GQA_HEADS;
  const int layer = int(blockIdx.z) / hv_groups;
  const int hv0 = (int(blockIdx.z) % hv_groups) * GQA_HEADS;
  const int h = hv0 / (p.value_heads / p.heads);

  const int64_t slot = meta_index<true>(p.slots, row);
  if (slot <= p.null_slot) return;
  const int64_t replay = meta_index<true>(p.replay, row);
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const int accepted_c = static_cast<int>(meta_index<true>(q.accepted, row));
  const int pos_c = static_cast<int>(meta_index<true>(p.wp, replay));
  const int b0 = physical_base(meta_index<true>(p.base, replay), p.capacity, p.extended_base);
  const bool fl0 = fold_enabled<true>(p.flush, replay);
  assert(accepted_c >= 0 && accepted_c <= q.max_steps && pos_c >= 0 && pos_c <= p.capacity &&
         b0 >= 0 && b0 < p.capacity);
  const int n = fl0 ? accepted_c : pos_c + accepted_c;
  assert(n <= p.capacity);
  if (n <= q.flush_threshold || n == 0) return;
  const int base = (fl0 && accepted_c > 0) ? ((b0 + pos_c) & (p.capacity - 1)) : b0;

  // Load keys and key_residual once and keep fragments live across GQA_HEADS.
  {
    const uint4 zero = make_uint4(0, 0, 0, 0);
    #pragma unroll
    for (int i = 0; i < CAP * K / (8 * 128); ++i) {
      const int x = tid + i * 128, t = x / K8, k = (x % K8) * 8;
      uint4 key = zero, extra = zero;
      if (t < n) {
        const int phys = (base + t) & (p.capacity - 1);
        key = __ldg(reinterpret_cast<const uint4*>(static_cast<const BF*>(p.keys.data) +
            ring_offset(p.keys, layer, replay, h, phys, K, k, p.capacity)));
        extra = __ldg(reinterpret_cast<const uint4*>(static_cast<const BF*>(p.kr.data) +
            ring_offset(p.kr, layer, replay, h, phys, K, k, p.capacity)));
      }
      *reinterpret_cast<uint4*>(keys + t * KP + k) = key;
      *reinterpret_cast<uint4*>(key_residual + t * KP + k) = extra;
    }
  }
  __syncthreads();
  using KeyTile = awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::row_major>;
  using A = awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::col_major>;
  using Acc = awmma::fragment<awmma::accumulator, 16, 16, 16, float>;
  KeyTile cached_keys[K_TILES], cached_kr[K_TILES];
  #pragma unroll
  for (int kt_i = 0; kt_i < K_TILES; ++kt_i) {
    const int kt = (warp + kt_i * 4) * 16;
    sglang_load_fold_tile<false>(cached_keys[kt_i], keys + kt, KP, lane);
    sglang_load_fold_tile<false>(cached_kr[kt_i], key_residual + kt, KP, lane);
  }

  const int dt = tid >> 3, dv = (tid & 7) * DE;
  const int t_gate = n - 1 - lane;
  #pragma unroll 1
  for (int gh = 0; gh < GQA_HEADS; ++gh) {
    const int hv = hv0 + gh;
    const int64_t state_head_off = layer * p.state.stride[0] + int64_t(hv) * p.value_dim * K;
    const float* const state_src_base = static_cast<const float*>(p.state.data) + state_head_off + slot * p.state.stride[1];
    float* const state_dst_base = static_cast<float*>(p.state.data) + state_head_off + slot * p.state.stride[1];
    #pragma unroll
    for (int j = 0; j < STATE_VECTORS; ++j) {
      const int x = (j * 128 + tid) * E;
      const int sm = (x / K) * STATE_PITCH + x % K;
      const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(state_tile + sm));
      const float* src = state_src_base + vbase * K + x;
      asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16;"
                   :: "r"(dst), "l"(src) : "memory");
      if ((j & 7) == 7 || j + 1 == STATE_VECTORS)
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    }

    const float gate = t_gate >= 0 ? read<float>(p.g, layer * p.g.stride[0] +
        replay * p.g.stride[1] + int64_t(hv) * p.capacity +
        ((base + t_gate) & (p.capacity - 1))) : 0.f;
    const float prefix = warp_inclusive_sum(gate, lane);
    const float previous = __shfl_up_sync(0xffffffffu, prefix, 1);
    const float total = __shfl_sync(0xffffffffu, prefix, 31);
    const float weight = t_gate >= 0 ? expf(lane == 0 ? 0.f : previous) : 0.f;
    const float decay = expf(total);
    const float w = __shfl_sync(0xffffffffu, weight, (n - 1 - dt) & 31);

    alignas(16) BF hi_pack[DE] = {}, lo_pack[DE] = {};
    alignas(16) BF dr_hi[DE] = {}, dr_lo[DE] = {};
    if (dt < n) {
      float u[DE], r[DE];
      const int phys = (base + dt) & (p.capacity - 1);
      load_bf16x4(static_cast<const BF*>(p.d.data) +
          ring_offset(p.d, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), u);
      load_bf16x4(static_cast<const BF*>(p.dr.data) +
          ring_offset(p.dr, layer, replay, hv, phys, p.value_dim, vbase + dv, p.capacity), r);
      #pragma unroll
      for (int e = 0; e < DE; ++e) {
        const float scaled = u[e] * w;
        hi_pack[e] = BF(scaled);
        lo_pack[e] = BF(scaled - float(hi_pack[e]));
        const float rscaled = r[e] * w;
        dr_hi[e] = BF(rscaled);
        dr_lo[e] = BF(rscaled - float(dr_hi[e]));
      }
    }
    *reinterpret_cast<uint2*>(hi + dt * VP + dv) = *reinterpret_cast<const uint2*>(hi_pack);
    *reinterpret_cast<uint2*>(lo + dt * VP + dv) = *reinterpret_cast<const uint2*>(lo_pack);
    const int off = (CAP + dt) * VP + dv;
    *reinterpret_cast<uint2*>(hi + off) = *reinterpret_cast<const uint2*>(dr_hi);
    *reinterpret_cast<uint2*>(lo + off) = *reinterpret_cast<const uint2*>(dr_lo);
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    #pragma unroll
    for (int vt = 0; vt < TILE_V; vt += 16) {
      A a_hi, a_lo, r_hi, r_lo;
      sglang_load_fold_tile<true>(a_hi, hi + vt, VP, lane);
      sglang_load_fold_tile<true>(a_lo, lo + vt, VP, lane);
      sglang_load_fold_tile<true>(r_hi, hi + CAP * VP + vt, VP, lane);
      sglang_load_fold_tile<true>(r_lo, lo + CAP * VP + vt, VP, lane);
      #pragma unroll
      for (int ks = 0; ks < K_TILES; ++ks) {
        const int kt = 16 * warp + 64 * ks;
        Acc delta, key_low, value_low, cross;
        awmma::fill_fragment(delta, 0.f);
        awmma::fill_fragment(key_low, 0.f);
        awmma::fill_fragment(value_low, 0.f);
        awmma::fill_fragment(cross, 0.f);
        awmma::mma_sync(delta, a_hi, cached_keys[ks], delta);
        awmma::mma_sync(delta, a_lo, cached_keys[ks], delta);
        awmma::mma_sync(key_low, a_hi, cached_kr[ks], key_low);
        awmma::mma_sync(key_low, a_lo, cached_kr[ks], key_low);
        awmma::mma_sync(value_low, r_hi, cached_keys[ks], value_low);
        awmma::mma_sync(value_low, r_lo, cached_keys[ks], value_low);
        awmma::mma_sync(cross, r_hi, cached_kr[ks], cross);
        awmma::mma_sync(cross, r_lo, cached_kr[ks], cross);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int v = vt + (lane >> 2) + (i & 1) * 8;
          const int k = kt + (lane & 3) * 2 + (i >> 1) * 8;
          uint2* const ptr = reinterpret_cast<uint2*>(state_tile + v * STATE_PITCH + k);
          const uint2 old_pair = *ptr;
          float old[2], out[2];
          __builtin_memcpy(old, &old_pair, sizeof(uint2));
          #pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int e = 2 * i + j;
            const float correction = (key_low.x[e] + value_low.x[e]) + cross.x[e];
            out[j] = fmaf(old[j], decay, delta.x[e]) + correction;
          }
          uint2 packed;
          __builtin_memcpy(&packed, out, sizeof(uint2));
          *ptr = packed;
        }
      }
    }
    __syncthreads();
    #pragma unroll 4
    for (int j = 0; j < STATE_VECTORS; ++j) {
      const int x = (j * 128 + tid) * E;
      const int sm = (x / K) * STATE_PITCH + x % K;
      const uint4 out = *reinterpret_cast<const uint4*>(state_tile + sm);
      __stcs(reinterpret_cast<uint4*>(state_dst_base + vbase * K + x), out);
    }
    if (gh + 1 < GQA_HEADS) __syncthreads();
  }
#endif
}

template <class S, bool Residual, int ROWS_PER_CTA>
inline void launch_sglang_ws_commit_dispatch(CommitTrackLite q, dim3 grid, int batch, hggcStream_t stream) {
  sglang_ws_commit_kernel<S, 64, 64, 64, true, true, Residual, false, ROWS_PER_CTA><<<grid, 128, 0, stream>>>(q, batch);
}

template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG, bool Residual, bool Tracking, bool CursorStep>
inline void launch_sglang_tensor_commit_rows(CommitTrackLite q, dim3 grid, int batch, int rows_per_cta, hggcStream_t stream) {
  if constexpr ((std::is_same_v<S, float> || std::is_same_v<S, BF>) && I32 && I8_FLAG) {
    if constexpr ((std::is_same_v<S, float> || std::is_same_v<S, BF>) && K == 64 && TILE_V == 64 && !Tracking) {
      if (batch >= 16) {
        if (rows_per_cta == 32) { sglang_tensor_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, 32, CursorStep, true><<<grid, 128, 0, stream>>>(q, batch); return; }
        if (rows_per_cta == 8) { sglang_tensor_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, 8, CursorStep, true><<<grid, 128, 0, stream>>>(q, batch); return; }
        if (rows_per_cta == 4) { sglang_tensor_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, 4, CursorStep, true><<<grid, 128, 0, stream>>>(q, batch); return; }
      }
    }
    if constexpr (TILE_V == 64) {
      if (rows_per_cta == 32) { sglang_tensor_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, 32, CursorStep, false><<<grid, 128, 0, stream>>>(q, batch); return; }
    }
    if (rows_per_cta == 8) { sglang_tensor_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, 8, CursorStep, false><<<grid, 128, 0, stream>>>(q, batch); return; }
    if (rows_per_cta == 4) { sglang_tensor_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, 4, CursorStep, false><<<grid, 128, 0, stream>>>(q, batch); return; }
  }
  sglang_tensor_commit_kernel<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, 1, CursorStep, false><<<grid, 128, 0, stream>>>(q, batch);
}
template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG, bool Residual, bool Tracking>
inline void launch_sglang_tensor_commit_cursor(CommitTrackLite q, dim3 grid, bool cursor_step, int batch, int rows_per_cta, hggcStream_t stream) {
  if constexpr (std::is_same_v<S, float> || std::is_same_v<S, BF>) {
    if (cursor_step) { launch_sglang_tensor_commit_rows<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, true>(q, grid, batch, rows_per_cta, stream); return; }
  }
  launch_sglang_tensor_commit_rows<S, K, V, TILE_V, I32, I8_FLAG, Residual, Tracking, false>(q, grid, batch, rows_per_cta, stream);
}
template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG, bool Residual>
inline void launch_sglang_tensor_commit_tracking(CommitTrackLite q, dim3 grid, bool tracking, bool cursor_step, int batch, int rows_per_cta, hggcStream_t stream) {
  if (tracking) launch_sglang_tensor_commit_cursor<S, K, V, TILE_V, I32, I8_FLAG, Residual, true>(q, grid, cursor_step, batch, rows_per_cta, stream);
  else launch_sglang_tensor_commit_cursor<S, K, V, TILE_V, I32, I8_FLAG, Residual, false>(q, grid, cursor_step, batch, rows_per_cta, stream);
}
template <class S, int K, int V, int TILE_V, bool I32, bool I8_FLAG>
inline void launch_sglang_tensor_commit_residual(CommitTrackLite q, dim3 grid, bool residual, bool tracking, bool cursor_step, int batch, int rows_per_cta, hggcStream_t stream) {
  if (residual) launch_sglang_tensor_commit_tracking<S, K, V, TILE_V, I32, I8_FLAG, true>(q, grid, tracking, cursor_step, batch, rows_per_cta, stream);
  else launch_sglang_tensor_commit_tracking<S, K, V, TILE_V, I32, I8_FLAG, false>(q, grid, tracking, cursor_step, batch, rows_per_cta, stream);
}
template <class S, int K, int V, int TILE_V, bool I32>
inline void launch_sglang_tensor_commit_flag(CommitTrackLite q, dim3 grid, bool i8, bool residual, bool tracking, bool cursor_step, int batch, int rows_per_cta, hggcStream_t stream) {
  if (i8) launch_sglang_tensor_commit_residual<S, K, V, TILE_V, I32, true>(q, grid, residual, tracking, cursor_step, batch, rows_per_cta, stream);
  else launch_sglang_tensor_commit_residual<S, K, V, TILE_V, I32, false>(q, grid, residual, tracking, cursor_step, batch, rows_per_cta, stream);
}
template <class S, int K, int V, int TILE_V>
inline void launch_sglang_tensor_commit_index(CommitTrackLite q, dim3 grid, bool i32, bool i8, bool residual, bool tracking, bool cursor_step, int batch, int rows_per_cta, hggcStream_t stream) {
  if (i32) launch_sglang_tensor_commit_flag<S, K, V, TILE_V, true>(q, grid, i8, residual, tracking, cursor_step, batch, rows_per_cta, stream);
  else launch_sglang_tensor_commit_flag<S, K, V, TILE_V, false>(q, grid, i8, residual, tracking, cursor_step, batch, rows_per_cta, stream);
}

inline void launch_sglang_tensor_commit(const Commit& c, hggcStream_t stream, bool is_890p = false,
                                        bool cursor_step = false, int max_steps = 0, bool fold_every_commit = false) {
  assert(((c.key_dim == 64 && c.value_dim == 64) || (c.key_dim == 128 && c.value_dim == 128)) &&
         c.capacity > 0 && c.capacity <= 16);
  assert(c.d.dtype == BF16 && c.keys.dtype == BF16 && (c.state.dtype == F32 || c.state.dtype == F16 || c.state.dtype == BF16));
  const int flush_threshold = fold_every_commit ? 0 : c.capacity - 2 * max_steps;
  CommitTrackLite q{{c.state_slots, c.replay_slots, c.null_slot, c.residual, c.extended_base,
                     lite(c.slots), lite(c.replay), lite(c.flush), lite(c.wp), lite(c.base),
                     lite(c.state), lite(c.d), lite(c.keys), lite(c.g), lite(c.dr), lite(c.kr),
                     c.heads, c.value_heads, c.value_dim, c.capacity},
                    lite(c.accepted), lite(c.track), lite(c.steps), cursor_step, max_steps, flush_threshold};
  const bool i32 = c.slots.dtype == I32 && c.replay.dtype == I32 && c.wp.dtype == I32 &&
                   c.base.dtype == I32 && (!c.tracking || (c.track.dtype == I32 && c.steps.dtype == I32 && c.accepted.dtype == I32)) &&
                   (!cursor_step || c.accepted.dtype == I32);
  const int64_t total_heads = int64_t(c.batch) * c.layers * c.value_heads;
  if (total_heads == 0) return;
  const bool i8_flag = c.flush.dtype == I8;
  if (is_890p && !(c.key_dim == 128 && c.state.dtype == F32 && c.tracking && c.value_heads <= 8 && c.batch >= 8 && i32 && i8_flag)) {
    // The 32-row specialization requires a 64-wide tile. Small grids
    // use 32-wide tiles, including the single-head batch of 256 rows.
    const bool small_fp32 = c.residual && c.state.dtype == F32 &&
        total_heads <= 1536 && (c.key_dim == 128 || !c.tracking);
    const bool group_cursor = cursor_step && c.residual && !c.tracking && i32 && i8_flag &&
        c.batch >= 16 && total_heads > 1536 && !fold_every_commit;
    const bool wide_fp32_t32 = c.key_dim == 128 && c.state.dtype == F32 &&
        c.residual && !c.tracking && i32 && i8_flag && c.batch < 256 &&
        total_heads > 1536 && !group_cursor;
    const int gqa = c.heads > 0 ? (c.value_heads / c.heads) : 0;
    if (wide_fp32_t32 && cursor_step && c.batch <= 4 && c.batch <= 65535 &&
        c.heads > 0 && (c.value_heads % c.heads) == 0 && (gqa % 4 == 0)) {
      const int g = (gqa % 8 == 0) ? 8 : 4;
      if (int64_t(c.layers) * (c.value_heads / g) <= 65535) {
        const dim3 ggrid(4, c.batch, c.layers * (c.value_heads / g));
        if (g == 8) sglang_tensor_commit_gqa_kernel<8><<<ggrid, 128, 0, stream>>>(q);
        else sglang_tensor_commit_gqa_kernel<4><<<ggrid, 128, 0, stream>>>(q);
        return;
      }
    }
    const bool narrow_tile = small_fp32 || wide_fp32_t32 || (c.key_dim == 64 ? total_heads <= 256 :
        (total_heads <= 128 || (c.tracking && c.state.dtype == F32 && total_heads <= 256)));
    // Keep tracking rows independent when enough heads are available.
    const bool independent = c.residual && c.tracking && total_heads > 1536 &&
        (c.key_dim == 64 || c.state.dtype == BF16);
    int rows_per_cta = 1;
    if (group_cursor) {
      // Scan several cursor rows per CTA to skip rows with no pending fold.
      rows_per_cta = 8;
    } else if (i32 && i8_flag && c.state.dtype != F16 && !independent) {
      if (c.batch >= 256 && !narrow_tile) {
        rows_per_cta = 32;
      } else if (int64_t(c.layers) * c.value_heads >= 64 &&
                 (c.batch >= 4 || (wide_fp32_t32 && c.batch >= 2))) {
        if (wide_fp32_t32) {
          rows_per_cta = c.batch >= 4 ? 8 : 4;
        } else if (c.batch >= 64) {
          rows_per_cta = 8;
        } else if (c.batch >= 16) {
          rows_per_cta = (c.value_heads <= 8 || (c.key_dim == 128 && c.value_heads >= 32)) ? 8 : 4;
        } else if (!c.tracking) {
          rows_per_cta = c.batch >= 8 ? 8 : 4;
        }
      }
    }
    const int grid_y = (c.batch + rows_per_cta - 1) / rows_per_cta;
    if (c.key_dim == 64) {
      if (narrow_tile) {
        const dim3 grid(2, grid_y, c.layers * c.value_heads);
        if (c.state.dtype == F32)
          launch_sglang_tensor_commit_index<float, 64, 64, 32>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else if (c.state.dtype == F16)
          launch_sglang_tensor_commit_index<HF, 64, 64, 32>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else
          launch_sglang_tensor_commit_index<BF, 64, 64, 32>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
      } else {
        const dim3 grid(1, grid_y, c.layers * c.value_heads);
        if (c.state.dtype == F32)
          launch_sglang_tensor_commit_index<float, 64, 64, 64>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else if (c.state.dtype == F16)
          launch_sglang_tensor_commit_index<HF, 64, 64, 64>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else
          launch_sglang_tensor_commit_index<BF, 64, 64, 64>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
      }
    } else {
      if (narrow_tile) {
        const dim3 grid(4, grid_y, c.layers * c.value_heads);
        if (c.state.dtype == F32)
          launch_sglang_tensor_commit_index<float, 128, 128, 32>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else if (c.state.dtype == F16)
          launch_sglang_tensor_commit_index<HF, 128, 128, 32>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else
          launch_sglang_tensor_commit_index<BF, 128, 128, 32>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
      } else {
        const dim3 grid(2, grid_y, c.layers * c.value_heads);
        if (c.state.dtype == F32)
          launch_sglang_tensor_commit_index<float, 128, 128, 64>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else if (c.state.dtype == F16)
          launch_sglang_tensor_commit_index<HF, 128, 128, 64>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
        else
          launch_sglang_tensor_commit_index<BF, 128, 128, 64>(q, grid, i32, i8_flag, c.residual, c.tracking, cursor_step, c.batch, rows_per_cta, stream);
      }
    }
    return;
  }
  assert(c.state.dtype == F32 || c.state.dtype == BF16);
  if (!is_890p && total_heads <= 256 && c.state.dtype == F32 && i32 && i8_flag &&
      cursor_step && c.residual && c.tracking) {
    // One state load per output, shared by both phases even at K=128.
    const dim3 grid(c.value_dim / 16, c.batch, c.layers * c.value_heads);
    if (c.key_dim == 64)
      sglang_fma_commit_kernel<float, 64, 64, 16, true, true, true, true, true><<<grid, 128, 0, stream>>>(q);
    else
      sglang_fma_commit_kernel<float, 128, 128, 16, true, true, true, true, true><<<grid, 128, 0, stream>>>(q);
    return;
  }
  if (c.key_dim == 64) {
    if (total_heads <= 256) {
      const dim3 grid(c.value_dim / 16, c.batch, c.layers * c.value_heads);
      if (c.state.dtype == F32)
        launch_sglang_fma_commit_index<float, 64, 64, 16>(q, grid, i32, c.flush.dtype == I8, c.residual, c.tracking, stream);
      else
        launch_sglang_fma_commit_index<BF, 64, 64, 16>(q, grid, i32, c.flush.dtype == I8, c.residual, c.tracking, stream);
    } else {
      const dim3 grid(c.value_dim / 64, c.batch, c.layers * c.value_heads);
      if (c.state.dtype == F32)
        launch_sglang_fma_commit_index<float, 64, 64, 64>(q, grid, i32, c.flush.dtype == I8, c.residual, c.tracking, stream);
      else
        launch_sglang_fma_commit_index<BF, 64, 64, 64>(q, grid, i32, c.flush.dtype == I8, c.residual, c.tracking, stream);
    }
  } else {
    if (!is_890p && !c.tracking && i32 && i8_flag && c.value_heads <= 65535 &&
        int64_t(c.layers) * c.batch <= 65535) {
      const dim3 ro_grid(c.value_dim / 64, c.value_heads, c.layers * c.batch);
      if (c.state.dtype == F32) {
        if (c.residual)
          sglang_fma_commit_kernel<float, 128, 128, 64, true, true, true, false, false, true><<<ro_grid, 128, 0, stream>>>(q, c.batch);
        else
          sglang_fma_commit_kernel<float, 128, 128, 64, true, true, false, false, false, true><<<ro_grid, 128, 0, stream>>>(q, c.batch);
      } else {
        if (c.residual)
          sglang_fma_commit_kernel<BF, 128, 128, 64, true, true, true, false, false, true><<<ro_grid, 128, 0, stream>>>(q, c.batch);
        else
          sglang_fma_commit_kernel<BF, 128, 128, 64, true, true, false, false, false, true><<<ro_grid, 128, 0, stream>>>(q, c.batch);
      }
      return;
    }
    const dim3 grid(c.value_dim / 64, c.batch, c.layers * c.value_heads);
    if (c.state.dtype == F32)
      launch_sglang_fma_commit_index<float, 128, 128, 64>(q, grid, i32, c.flush.dtype == I8, c.residual, c.tracking, stream);
    else
      launch_sglang_fma_commit_index<BF, 128, 128, 64>(q, grid, i32, c.flush.dtype == I8, c.residual, c.tracking, stream);
  }
}
