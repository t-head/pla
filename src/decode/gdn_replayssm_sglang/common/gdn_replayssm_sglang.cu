// SPDX-License-Identifier: Apache-2.0
#include "gdn_replayssm_sglang_abi.h"
#include "gdn_replayssm_sglang_metadata.cuh"
#include "../../gdn_replayssm/common/gdn_replayssm_device.cuh"

#include <stdexcept>

namespace pla::gdn_replayssm {
namespace {

using namespace detail;

template <class S, class C>
__global__ __launch_bounds__(THREADS) void exact_fold_kernel(Verify p) {
  const int row = blockIdx.y, hv = blockIdx.z, h = hv / (p.value_heads / p.heads);
  const int64_t slot = index(p.slots, row), replay = index(p.replay, row);
  if (slot <= p.null_slot) return;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  if (!index(p.flush, replay)) return;
  const int n = bounded_index(p.wp, replay, 0, p.capacity), K = p.key_dim;
  const int base = physical_base(index(p.base, replay), p.capacity, true);
  if (n == 0) return;
  const int tid = threadIdx.x, vr = blockIdx.x * ROWS + tid / 4, lane = tid & 3;
  float state[64] = {};
  const int64_t offset = slot * p.state.stride[0] + (hv * int64_t(p.value_dim) + vr) * K;
  if (vr < p.value_dim)
    for (int x = lane, i = 0; x < K; x += 4, ++i) state[i] = read<S>(p.state, offset + x);
  extern __shared__ float mem[];
  float* keys = mem;
  float* vals = keys + K;
  float* scalars = vals + ROWS;
  for (int t = 0; t < n; ++t) {
    const int phys = (base + t) & (p.capacity - 1);
    for (int x = tid; x < K; x += THREADS)
      keys[x] = read<C>(p.rawk, replay * p.rawk.stride[0] + (h * p.capacity + phys) * int64_t(K) + x);
    if (tid < ROWS)
      vals[tid] = blockIdx.x * ROWS + tid < p.value_dim ?
        read<C>(p.rawv, replay * p.rawv.stride[0] +
                (hv * p.capacity + phys) * int64_t(p.value_dim) + blockIdx.x * ROWS + tid) : 0.f;
    if (tid == 0) {
      scalars[0] = expf(read<float>(p.g, replay * p.g.stride[0] + hv * p.capacity + phys));
      scalars[1] = read<float>(p.beta, replay * p.beta.stride[0] + hv * p.capacity + phys);
    }
    __syncthreads();
    if (tid < 32) {
      float norm = 0.f;
      for (int x = tid; x < K; x += 32) norm += keys[x] * keys[x];
      norm = sum_warp(norm);
      if (tid == 0) scalars[2] = norm_denominator(norm, p.norm_policy, p.epsilon);
    }
    __syncthreads();
    float proj = 0.f;
    for (int x = lane, i = 0; x < K; x += 4, ++i) {
      state[i] *= scalars[0];
      proj += state[i] * (keys[x] / scalars[2]);
    }
    proj = sum_row(proj);
    const float update = (vals[tid / 4] - proj) * scalars[1];
    for (int x = lane, i = 0; x < K; x += 4, ++i)
      state[i] += keys[x] / scalars[2] * update;
    __syncthreads();
  }
  if (vr < p.value_dim)
    for (int x = lane, i = 0; x < K; x += 4, ++i) write<S>(p.state, offset + x, state[i]);
}

template <class S, class C, bool I32, bool I8_FLAG, int V_HALF>
__global__ __launch_bounds__(128) void exact_fold_fast_kernel(Verify p) {
  const int row = blockIdx.y, hv = blockIdx.z, h = hv / (p.value_heads / p.heads);
  const int64_t slot = meta_index<I32>(p.slots, row), replay = meta_index<I32>(p.replay, row);
  if (slot <= p.null_slot) return;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const bool flush = I8_FLAG ? static_cast<const int8_t*>(p.flush.data)[replay * p.flush.stride[0]] != 0
                             : index(p.flush, replay) != 0;
  if (!flush) return;
  const int64_t n_raw = meta_index<I32>(p.wp, replay);
  assert(n_raw >= 0 && n_raw <= p.capacity);
  const int n = static_cast<int>(n_raw);
  if (n == 0) return;
  const int base = physical_base(meta_index<I32>(p.base, replay), p.capacity, true);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int VAL_W = V_HALF * 32;
  extern __shared__ float mem[];
  float* keys = mem;
  float* vals = keys + p.capacity * 128;
  float* decay = vals + p.capacity * VAL_W;
  float* beta = decay + p.capacity;
  // A warp owns each step, so normalization needs no intermediate CTA barrier.
  for (int t = warp; t < n; t += 4) {
    const int phys = (base + t) & (p.capacity - 1);
    float k[4], norm = 0.f;
    load_bf16x4(static_cast<const BF*>(p.rawk.data) + replay * p.rawk.stride[0] +
                (h * p.capacity + phys) * int64_t(128) + lane * 4, k);
    #pragma unroll
    for (int j = 0; j < 4; ++j) norm += k[j] * k[j];
    norm = sum_warp(norm);
    const float den = norm_denominator(norm, p.norm_policy, p.epsilon);
    *reinterpret_cast<float4*>(keys + t * 128 + lane * 4) =
        make_float4(k[0] / den, k[1] / den, k[2] / den, k[3] / den);
    if (lane < 4 * V_HALF) {
      float rv[8];
      load_bf16x8(static_cast<const BF*>(p.rawv.data) + replay * p.rawv.stride[0] +
                  (hv * p.capacity + phys) * int64_t(128) + blockIdx.x * VAL_W + lane * 8, rv);
      *reinterpret_cast<float4*>(vals + t * VAL_W + lane * 8) =
          make_float4(rv[0], rv[1], rv[2], rv[3]);
      *reinterpret_cast<float4*>(vals + t * VAL_W + lane * 8 + 4) =
          make_float4(rv[4], rv[5], rv[6], rv[7]);
    }
    if (lane == 0) {
      decay[t] = expf(read<float>(p.g, replay * p.g.stride[0] + hv * p.capacity + phys));
      beta[t] = read<float>(p.beta, replay * p.beta.stride[0] + hv * p.capacity + phys);
    }
  }
  __syncthreads();

  const int group = tid >> 4, glane = tid & 15;
  const int64_t head_off = slot * p.state.stride[0] + hv * int64_t(128) * 128;
  #pragma unroll
  for (int vp = 0; vp < V_HALF; ++vp) {
    const int vbase = blockIdx.x * VAL_W + vp * 32;
    float s[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int v = vbase + group + r * 8;
      const S* src = static_cast<const S*>(p.state.data) + head_off + v * int64_t(128) + glane * 8;
      if constexpr (std::is_same<S, float>::value) {
        const float4 a = *reinterpret_cast<const float4*>(src);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        s[r][0] = a.x; s[r][1] = a.y; s[r][2] = a.z; s[r][3] = a.w;
        s[r][4] = b.x; s[r][5] = b.y; s[r][6] = b.z; s[r][7] = b.w;
      } else {
        load_bf16x8(src, s[r]);
      }
    }
    for (int t = 0; t < n; ++t) {
      const float4 ka = *reinterpret_cast<const float4*>(keys + t * 128 + glane * 8);
      const float4 kb = *reinterpret_cast<const float4*>(keys + t * 128 + glane * 8 + 4);
      const float k_reg[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
      const float dg = decay[t], bt = beta[t];
      float proj[4] = {};
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          s[r][j] *= dg;
          proj[r] = fmaf(s[r][j], k_reg[j], proj[r]);
        }
      }
      #pragma unroll
      for (int mask = 8; mask >= 1; mask >>= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
          proj[r] += __shfl_xor_sync(0xffffffffu, proj[r], mask);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float u = (vals[t * VAL_W + vp * 32 + group + r * 8] - proj[r]) * bt;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          s[r][j] = fmaf(k_reg[j], u, s[r][j]);
      }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int v = vbase + group + r * 8;
      S* dst = static_cast<S*>(p.state.data) + head_off + v * int64_t(128) + glane * 8;
      if constexpr (std::is_same<S, float>::value) {
        *reinterpret_cast<float4*>(dst) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(s[r][4], s[r][5], s[r][6], s[r][7]);
      } else {
        BF packed[8] = {BF(s[r][0]), BF(s[r][1]), BF(s[r][2]), BF(s[r][3]),
                        BF(s[r][4]), BF(s[r][5]), BF(s[r][6]), BF(s[r][7])};
        uint4 out;
        __builtin_memcpy(&out, packed, sizeof(out));
        *reinterpret_cast<uint4*>(dst) = out;
      }
    }
  }
}

template <class S, class C>
void launch_exact_fold(const Verify& p, hggcStream_t stream) {
  if constexpr ((std::is_same<S, float>::value || std::is_same<S, BF>::value) &&
                std::is_same<C, BF>::value) {
    if (p.key_dim == 128 && p.value_dim == 128 && p.capacity <= 32 &&
        (reinterpret_cast<uintptr_t>(p.state.data) & 15) == 0 &&
        p.state.stride[0] % (std::is_same<S, float>::value ? 4 : 8) == 0 &&
        (reinterpret_cast<uintptr_t>(p.rawk.data) & 15) == 0 && p.rawk.stride[0] % 8 == 0 &&
        (reinterpret_cast<uintptr_t>(p.rawv.data) & 15) == 0 && p.rawv.stride[0] % 8 == 0) {
      const bool i32 = p.slots.dtype == I32 && p.replay.dtype == I32 && p.wp.dtype == I32 && p.base.dtype == I32;
      const bool i8 = p.flush.dtype == I8;
      const bool two_pass = int64_t(p.batch) * p.value_heads >= 256;
      const size_t shared = sizeof(float) * p.capacity * (128 + (two_pass ? 64 : 32) + 2);
      const dim3 fgrid(p.value_dim / (two_pass ? 64 : 32), p.batch, p.value_heads);
      if (two_pass) {
        if (i32 && i8) exact_fold_fast_kernel<S, C, true, true, 2><<<fgrid, 128, shared, stream>>>(p);
        else if (i32) exact_fold_fast_kernel<S, C, true, false, 2><<<fgrid, 128, shared, stream>>>(p);
        else exact_fold_fast_kernel<S, C, false, false, 2><<<fgrid, 128, shared, stream>>>(p);
      } else {
        if (i32 && i8) exact_fold_fast_kernel<S, C, true, true, 1><<<fgrid, 128, shared, stream>>>(p);
        else if (i32) exact_fold_fast_kernel<S, C, true, false, 1><<<fgrid, 128, shared, stream>>>(p);
        else exact_fold_fast_kernel<S, C, false, false, 1><<<fgrid, 128, shared, stream>>>(p);
      }
      return;
    }
  }
  const size_t shared = sizeof(float) * (p.key_dim + ROWS + 3);
  const dim3 grid((p.value_dim + ROWS - 1) / ROWS, p.batch, p.value_heads);
  exact_fold_kernel<S, C><<<grid, THREADS, shared, stream>>>(p);
}

template <class S, class C>
__global__ __launch_bounds__(THREADS) void compact_commit_kernel(Commit p) {
  const int row = blockIdx.y, layer = blockIdx.z / p.value_heads;
  const int hv = blockIdx.z % p.value_heads, h = hv / (p.value_heads / p.heads);
  const int64_t slot = index(p.slots, row), replay = index(p.replay, row);
  if (slot <= p.null_slot) return;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const int n = bounded_index(p.wp, replay, 0, p.capacity);
  const int base = physical_base(index(p.base, replay), p.capacity, true);
  const bool fold = index(p.flush, replay) != 0;
  const int64_t target = p.tracking ? index(p.track, row) : p.null_slot;
  const int64_t step = p.tracking ? index(p.steps, row) : -1;
  const bool track = target > p.null_slot && step >= 0;
  if (!fold && !track) return;
  assert(!track || step < p.capacity);
  const int accepted = track ? bounded_index(p.accepted, row, 0, p.capacity) : 0;
  const int64_t track_length = track ? n - accepted + step + 1 : 0;
  assert(track_length >= 0 && track_length <= p.capacity);
  const int nt = static_cast<int>(track_length);
  assert(!track || (target >= 0 && target < p.state_slots));
  const int count = max(fold ? n : 0, nt);
  const int K = p.key_dim, tid = threadIdx.x;
  const int vbase = blockIdx.x * 8;
  extern __shared__ float mem[];
  float* keys = mem;
  float* updates = keys + count * K;
  float* dg = updates + count * 8;
  float* dt = dg + count;
  float* totals = dt + count;
  for (int x = tid; x < count * K; x += THREADS) {
    const int t = x / K, k = x % K, phys = (base + t) & (p.capacity - 1);
    keys[x] = read<C>(p.keys, ring_offset(p.keys, layer, replay, h, phys, K, k, p.capacity));
  }
  for (int x = tid; x < count * 8; x += THREADS) {
    const int t = x / 8, v = vbase + x % 8, phys = (base + t) & (p.capacity - 1);
    float update = 0.f;
    if (v < p.value_dim)
      update = read<C>(p.d, ring_offset(p.d, layer, replay, hv, phys, p.value_dim, v, p.capacity));
    updates[x] = update;
  }
  if (tid == 0) {
    float total = 0.f, tracked = 0.f;
    for (int t = 0; t < count; ++t) {
      const int phys = (base + t) & (p.capacity - 1);
      const float g = read<float>(p.g, layer * p.g.stride[0] + replay * p.g.stride[1] + hv * p.capacity + phys);
      if (t < n) total += g;
      if (t < nt) tracked += g;
      dg[t] = total; dt[t] = tracked;
    }
    for (int t = 0; t < count; ++t) {
      dg[t] = t < n ? expf(total - dg[t]) : 0.f;
      dt[t] = t < nt ? expf(tracked - dt[t]) : 0.f;
    }
    totals[0] = expf(total); totals[1] = expf(tracked);
  }
  __syncthreads();
  for (int x = tid; x < 8 * K; x += THREADS) {
    const int v = vbase + x / K, k = x % K;
    if (v >= p.value_dim) continue;
    const int64_t offset = layer * p.state.stride[0] + slot * p.state.stride[1] +
                           (hv * int64_t(p.value_dim) + v) * K + k;
    const float old = read<S>(p.state, offset);
    if (p.residual) {
      ResidualFold full, tracked;
      for (int t = 0; t < count; ++t) {
        const int phys = (base + t) & (p.capacity - 1);
        const float key = keys[t * K + k];
        const float extra_key = read<C>(p.kr, ring_offset(p.kr, layer, replay, h, phys, K, k, p.capacity));
        const float value = updates[t * 8 + v - vbase];
        const float extra_value = read<C>(p.dr, ring_offset(p.dr, layer, replay, hv, phys,
                                                             p.value_dim, v, p.capacity));
        if (fold && t < n)
          full.add(key, extra_key, scaled_fold_value<C>(value, dg[t]), scaled_fold_value<C>(extra_value, dg[t]));
        if (track && t < nt)
          tracked.add(key, extra_key, scaled_fold_value<C>(value, dt[t]), scaled_fold_value<C>(extra_value, dt[t]));
      }
      if (fold) write<S>(p.state, offset, full.result(old * totals[0]));
      if (track) write<S>(p.state, offset + (target - slot) * p.state.stride[1], tracked.result(old * totals[1]));
      continue;
    }
    float df = 0.f, ds = 0.f;
    for (int t = 0; t < count; ++t) {
      const float key = keys[t * K + k];
      const float update = updates[t * 8 + v - vbase];
      if (fold && t < n) {
        const float scaled = update * dg[t];
        const float hi = rounded<C>(scaled), lo = rounded<C>(scaled - hi);
        df += key * hi;
        df += key * lo;
      }
      if (track && t < nt) {
        const float scaled = update * dt[t];
        const float hi = rounded<C>(scaled), lo = rounded<C>(scaled - hi);
        ds += key * hi;
        ds += key * lo;
      }
    }
    if (fold) write<S>(p.state, offset, old * totals[0] + df);
    if (track) write<S>(p.state, offset + (target - slot) * p.state.stride[1], old * totals[1] + ds);
  }
}

__global__ void finish_kernel(Commit p) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= p.batch) return;
  const int64_t slot = index(p.slots, row), replay = index(p.replay, row);
  if (slot <= p.null_slot) return;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  if (!index(p.flush, replay)) return;
  const int n = bounded_index(p.wp, replay, 0, p.capacity);
  const int base = physical_base(index(p.base, replay), p.capacity, true);
  put_index(p.base, replay, (base + n) & (p.capacity - 1));
  put_index(p.wp, replay, 0);
  put_index(p.flush, replay, 0);
}

template <class FlushT, class RowIdxT>
__global__ __launch_bounds__(256) void cursor_strided_i32_kernel(
    int32_t* __restrict__ wp_ptr, int32_t* __restrict__ base_ptr, FlushT* __restrict__ flush_ptr,
    const RowIdxT* __restrict__ acc_ptr, const RowIdxT* __restrict__ rep_ptr, const RowIdxT* __restrict__ slo_ptr,
    int64_t s_wp, int64_t s_base, int64_t s_flush, int64_t s_acc, int64_t s_rep, int64_t s_slo,
    int batch, int replay_slots, int null_slot, int max_steps, int capacity, int buffer_len, int flush_threshold) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= batch) return;
  if (static_cast<int64_t>(slo_ptr[row * s_slo]) <= null_slot) return;
  const int64_t replay_raw = static_cast<int64_t>(rep_ptr[row * s_rep]);
  assert(replay_raw >= 0 && replay_raw < replay_slots);
  const int replay = static_cast<int>(replay_raw);
  const int wp = wp_ptr[replay * s_wp];
  const int64_t accepted_raw = static_cast<int64_t>(acc_ptr[row * s_acc]);
  assert(wp >= 0 && wp <= capacity && accepted_raw >= 0 && accepted_raw <= max_steps);
  const int accepted = static_cast<int>(accepted_raw);
  const int base = base_ptr[replay * s_base];
  const bool flush = flush_ptr[replay * s_flush] != 0;
  assert(base >= 0 && base < buffer_len);
  const int next = flush ? accepted : wp + accepted;
  assert(next <= capacity);
  base_ptr[replay * s_base] = flush && accepted > 0 ? (base + wp) & (buffer_len - 1) : base;
  wp_ptr[replay * s_wp] = next;
  flush_ptr[replay * s_flush] = static_cast<FlushT>(next > flush_threshold);
}

__global__ void cursor_kernel(Cursors p) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= p.batch) return;
  if (index(p.slots, row) <= p.null_slot) return;
  const int64_t replay = index(p.replay, row);
  assert(replay >= 0 && replay < p.replay_slots);
  const int wp = bounded_index(p.wp, replay, 0, p.capacity);
  const int accepted = bounded_index(p.accepted, row, 0, p.max_steps);
  const int base = bounded_index(p.base, replay, 0, p.buffer_len - 1);
  const bool flush = index(p.flush, replay) != 0;
  const int next = flush ? accepted : wp + accepted;
  assert(next <= p.capacity);
  put_index(p.base, replay, flush && accepted > 0 ? (base + wp) & (p.buffer_len - 1) : base);
  put_index(p.wp, replay, next);
  put_index(p.flush, replay, p.fold_every_commit ? next > 0 : next + 2 * p.max_steps > p.capacity);
}

template <class S, class C>
void commit_typed(const Commit& p, size_t shared, hggcStream_t stream) {
  const dim3 grid((int64_t(p.value_dim) + 7) / 8, p.batch, p.value_heads * p.layers);
  compact_commit_kernel<S, C><<<grid, THREADS, shared, stream>>>(p);
}

}  // namespace

void launch_sglang_fold_and_verify(const Verify& p, hggcStream_t stream) {
  int steps = 1;
  while (steps < p.max_steps) steps *= 2;
  if (verify_shared_bytes(p, steps) > 48 * 1024)
    throw std::invalid_argument("GDN replay verify exceeds 48KiB shared memory");
  PLA_GDN_REPLAY_DISPATCH(p.state.dtype, S, PLA_GDN_REPLAY_DISPATCH(p.d.dtype, C, (launch_exact_fold<S, C>(p, stream))));
  launch_verify(p, stream);
}

SglangCommitPlan plan_sglang_materialize(const Commit& p) {
  if (p.batch == 0 || p.layers == 0) return {};
  const auto fast = plan_fast_commit(p);
  if (fast.tile_v) return {fast, 0};
  const size_t shared = sizeof(float) * (int64_t(p.capacity) * (p.key_dim + 10) + 2);
  if (shared > 48 * 1024) throw std::invalid_argument("GDN replay commit exceeds 48KiB shared memory");
  if (p.batch > 65535 || int64_t(p.value_heads) * p.layers > 65535)
    throw std::invalid_argument("GDN replay commit exceeds the launch grid limits");
  return {{}, shared};
}

void launch_sglang_materialize(const Commit& p, const SglangCommitPlan& plan, hggcStream_t stream) {
  if (plan.fast.tile_v) {
    launch_fast_commit(p, plan.fast, stream);
  } else if (plan.shared) {
    PLA_GDN_REPLAY_DISPATCH(p.state.dtype, S,
      PLA_GDN_REPLAY_DISPATCH(p.d.dtype, C, (commit_typed<S, C>(p, plan.shared, stream))));
  }
}

void launch_sglang_materialize_after_verify(const Commit& p, const SglangCommitPlan& plan,
                                            int max_steps, bool fold_every_commit, hggcStream_t stream) {
  if (plan.fast.shared == 0 && plan.fast.tile_v == 32 && p.extended_base) {
    launch_fast_commit_after_verify(p, max_steps, fold_every_commit, stream);
  } else {
    launch_sglang_materialize(p, plan, stream);
  }
}

void launch_sglang_finish(const Commit& p, hggcStream_t stream) {
  if (p.batch && p.layers && !launch_contiguous_sglang_finish(p, stream))
    finish_kernel<<<(p.batch + THREADS - 1) / THREADS, THREADS, 0, stream>>>(p);
}

void launch_cursors(const Cursors& p, hggcStream_t stream) {
  if (!p.batch || launch_contiguous_sglang_cursors(p, stream)) return;
  if (p.wp.dtype == I32 && p.base.dtype == I32 &&
      (p.accepted.dtype == I32 || p.accepted.dtype == I64) &&
      p.replay.dtype == p.accepted.dtype && p.slots.dtype == p.accepted.dtype &&
      (p.flush.dtype == I8 || p.flush.dtype == I32)) {
    const int flush_threshold = p.fold_every_commit ? 0 : p.capacity - 2 * p.max_steps;
    const int threads = p.batch <= 32 ? 32 : (p.batch <= 256 ? 64 : 256);
    const int blocks = (p.batch + threads - 1) / threads;
    auto run_row = [&](auto row_tag) {
      using RowT = decltype(row_tag);
      if (p.flush.dtype == I8) {
        cursor_strided_i32_kernel<int8_t, RowT><<<blocks, threads, 0, stream>>>(
            static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
            static_cast<int8_t*>(p.flush.data), static_cast<const RowT*>(p.accepted.data),
            static_cast<const RowT*>(p.replay.data), static_cast<const RowT*>(p.slots.data),
            p.wp.stride[0], p.base.stride[0], p.flush.stride[0],
            p.accepted.stride[0], p.replay.stride[0], p.slots.stride[0],
            p.batch, p.replay_slots, p.null_slot, p.max_steps, p.capacity, p.buffer_len, flush_threshold);
      } else {
        cursor_strided_i32_kernel<int32_t, RowT><<<blocks, threads, 0, stream>>>(
            static_cast<int32_t*>(p.wp.data), static_cast<int32_t*>(p.base.data),
            static_cast<int32_t*>(p.flush.data), static_cast<const RowT*>(p.accepted.data),
            static_cast<const RowT*>(p.replay.data), static_cast<const RowT*>(p.slots.data),
            p.wp.stride[0], p.base.stride[0], p.flush.stride[0],
            p.accepted.stride[0], p.replay.stride[0], p.slots.stride[0],
            p.batch, p.replay_slots, p.null_slot, p.max_steps, p.capacity, p.buffer_len, flush_threshold);
      }
    };
    if (p.accepted.dtype == I32) run_row(int32_t{});
    else run_row(int64_t{});
    return;
  }
  cursor_kernel<<<(p.batch + THREADS - 1) / THREADS, THREADS, 0, stream>>>(p);
}

bool can_fuse_sglang_cursors_finish(const Cursors& p) {
  return can_fuse_contiguous_sglang_cursors_finish(p);
}

void launch_sglang_cursors_finish(const Cursors& p, int state_slots, hggcStream_t stream,
                                  ConvScatterOut conv) {
  if (p.batch) launch_contiguous_sglang_cursors_finish(p, state_slots, stream, conv);
}

void launch_sglang_conv_scatter_prep(const Cursors& p, ConvScatterOut conv, hggcStream_t stream) {
  if (p.batch) launch_contiguous_sglang_conv_scatter_prep(p, conv, stream);
}

bool try_finish_and_scatter_single(const Cursors& c, int state_slots, const ConvScatterParams& p,
                                   hggcStream_t stream) {
  const int64_t elems = int64_t(p.dim) * p.km1;
  if (!p.has_track && c.flush.dtype == I8 && c.batch >= 1 && c.batch <= 1024 && p.batch == c.batch &&
      p.layers > 0 && p.layers < 65535 && elems > 0) {
    const int vec_bytes = conv_scatter_vec_bytes(p);
    if (vec_bytes > 0) {
      const int64_t vecs = (elems * p.elem_bytes) / vec_bytes;
      int threads = 256;
      dim3 grid = conv_scatter_vec_grid(p.batch, p.layers, vecs, threads);
      if (c.batch > 256 && threads < 256) threads = 256;
      grid.y = p.layers + 1;
      if (vec_bytes == 16)
        finish_and_scatter_notrack_vec_kernel<uint4><<<grid, threads, 0, stream>>>(c, state_slots, p, vecs);
      else if (vec_bytes == 8)
        finish_and_scatter_notrack_vec_kernel<uint2><<<grid, threads, 0, stream>>>(c, state_slots, p, vecs);
      else
        finish_and_scatter_notrack_vec_kernel<uint32_t><<<grid, threads, 0, stream>>>(c, state_slots, p, vecs);
      return true;
    }
    int threads = elems <= 32 ? 32 : (elems <= 64 ? 64 : 256);
    if (c.batch > 256 && threads < 256) threads = 256;
    const int64_t blocks = (elems + threads - 1) / threads;
    const dim3 grid(p.batch, p.layers + 1, static_cast<unsigned>(blocks > 65535 ? 65535 : blocks));
    auto launch = [&](auto elem_tag) {
      using ElemT = decltype(elem_tag);
      if (p.km1 == 3)
        finish_and_scatter_notrack_kernel<ElemT, 3><<<grid, threads, 0, stream>>>(c, state_slots, p);
      else
        finish_and_scatter_notrack_kernel<ElemT, 0><<<grid, threads, 0, stream>>>(c, state_slots, p);
    };
    if (p.elem_bytes == 2) launch(uint16_t{});
    else if (p.elem_bytes == 4) launch(uint32_t{});
    else if (p.elem_bytes == 1) launch(uint8_t{});
    else if (p.elem_bytes == 8) launch(uint64_t{});
    else return false;
    return true;
  }
  if (c.batch != 1 || c.flush.dtype != I8 || !p.has_track || p.km1 != 3 || p.layers >= 65535 ||
      p.dst_s1 != elems || p.dst_s0 / p.dst_req_size < elems)
    return false;
  const int vec_bytes = conv_scatter_vec_bytes(p);
  if (vec_bytes > 0 && (p.elem_bytes == 2 || p.elem_bytes == 4)) {
    const int64_t vecs = (elems * p.elem_bytes) / vec_bytes;
    int threads = 256;
    dim3 grid = conv_scatter_vec_grid(1, p.layers, vecs, threads);
    grid.y = p.layers + 1;
    if (vec_bytes == 16)
      finish_and_scatter_single_vec_kernel<uint4><<<grid, threads, 0, stream>>>(c, state_slots, p, vecs);
    else if (vec_bytes == 8)
      finish_and_scatter_single_vec_kernel<uint2><<<grid, threads, 0, stream>>>(c, state_slots, p, vecs);
    else
      finish_and_scatter_single_vec_kernel<uint32_t><<<grid, threads, 0, stream>>>(c, state_slots, p, vecs);
    return true;
  }
  const int threads = elems <= 32 ? 32 : (elems <= 64 ? 64 : 256);
  const int64_t blocks = (elems + threads - 1) / threads;
  const dim3 grid(1, p.layers + 1, static_cast<unsigned>(blocks > 65535 ? 65535 : blocks));
  if (p.elem_bytes == 4)
    finish_and_scatter_single_kernel<uint32_t><<<grid, threads, 0, stream>>>(c, state_slots, p);
  else if (p.elem_bytes == 2)
    finish_and_scatter_single_kernel<uint16_t><<<grid, threads, 0, stream>>>(c, state_slots, p);
  else
    return false;
  return true;
}

void launch_sglang_conv_scatter(const ConvScatterParams& p, hggcStream_t stream) {
  launch_sglang_conv_scatter_impl(p, stream);
}

}  // namespace pla::gdn_replayssm

#undef PLA_GDN_REPLAY_DISPATCH
