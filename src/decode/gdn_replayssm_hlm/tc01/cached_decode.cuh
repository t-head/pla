// SPDX-License-Identifier: Apache-2.0
#pragma once

template <int Group>
__device__ __forceinline__ float reduce_key_group(float value) {
  #pragma unroll
  for (int offset = Group / 2; offset > 0; offset >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  return value;
}

// One group reduces each value row. On overflow, retain the old checkpoint
// values in registers and reuse the keys brought in by the correlation warps.
template <class S, int Group, class Params>
__global__ __launch_bounds__(128) void tc01_decode_kernel(Params p) {
  constexpr int K = 128, Cap = 16, TileV = 128 / Group, Pieces = K / (4 * Group);
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int batch = blockIdx.y, hv = blockIdx.z, group = p.value_heads / p.heads, head = hv / group;
  const int64_t slot = index(p.slots, batch);
  if (slot <= p.null_slot) return;
  const int64_t replay = std::is_same_v<Params, CachedVerify> ? index(p.replay, batch) : slot;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const int64_t count_raw = index(p.lengths, replay), bank_raw = index(p.buffers, replay);
  assert(count_raw >= 0 && count_raw <= Cap && bank_raw >= 0 && bank_raw < 2);
  if (p.offsets.data) assert(index(p.offsets, replay) == 0);
  const int count = int(count_raw), bank = int(bank_raw);
  const bool overflow = count == Cap, fold = p.materialize_overflow && overflow;
  const int dest = overflow ? 1 - bank : bank, pos = overflow ? 0 : count;
  const int vbase = blockIdx.x * TileV, v = tid / Group, key_lane = tid % Group;
  const int64_t old_k_base = replay * p.keys.stride[0] + bank * p.keys.stride[1] + head * K;
  const int64_t old_u_base = replay * p.values.stride[0] + bank * p.values.stride[1] + hv * K + vbase;
  const int64_t gate_base = replay * p.gates.stride[0] + bank * p.gates.stride[1] + hv * Cap;
  const int64_t state_row = slot * p.state.stride[0] + (int64_t(hv) * K + vbase + v) * K;
  __shared__ __align__(32) BF old_k[Cap * K], old_u[Cap * TileV];
  __shared__ __align__(32) float qs[K], ks[K], scaled_u[Cap * TileV];
  __shared__ float old_g[Cap], kc[Cap], qc[Cap];
  __shared__ float origin, total, decay, gate, beta, qk;
  for (int i = tid * 8; i < count * TileV; i += 128 * 8)
    cached_copy_bf8(p.values, old_u_base + (i / TileV) * p.values.stride[2] + i % TileV, 8, old_u + i);
  if (tid < count) old_g[tid] = read<float>(p.gates, gate_base + tid);
  if (warp == 0) {
    float q[4], k[4];
    read_vector<BF,4>(p.q, int64_t(batch) * p.q.stride[0] + head * K + 4 * lane, 4, q);
    read_vector<BF,4>(p.k, int64_t(batch) * p.k.stride[0] + head * K + 4 * lane, 4, k);
    float sq = 0.f, sk = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
    const float qscale = p.scale / (sqrtf(sum_warp(sq)) + p.epsilon);
    const float kscale = 1.f / (sqrtf(sum_warp(sk)) + p.epsilon);
    float dot = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float qval = rounded<BF>(q[i] * qscale), kval = rounded<BF>(k[i] * kscale);
      qs[4 * lane + i] = qval;
      ks[4 * lane + i] = kval;
      dot += qval * kval;
    }
    dot = sum_warp(dot);
    if (lane == 0) qk = dot;
  }
  if (tid == 0) {
    float g = read_any(p.a, int64_t(batch) * p.a.stride[0] + hv);
    float b = read_any(p.b, int64_t(batch) * p.b.stride[0] + hv);
    if (!p.processed_gates) {
      const float arg = g + read<float>(p.dt_bias, hv * p.dt_bias.stride[0]);
      g = -expf(read<float>(p.A_log, hv * p.A_log.stride[0])) *
          (arg <= 20.f ? 0.6931471805599453f * __log2f(__fadd_rn(1.f, __expf(arg))) : arg);
      b = 1.f / (1.f + expf(-b));
    }
    origin = count ? read<float>(p.gates, gate_base + count - 1) : 0.f;
    gate = g;
    beta = b;
    total = origin + g;
    decay = expf(total);
  }
  __syncthreads();
  for (int j = warp; j < count; j += 4) {
    float values[4];
    read_vector<BF,4>(p.keys, old_k_base + j * p.keys.stride[2] + lane * 4, 4, values);
    float kd = 0.f, qd = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 4 * lane + i;
      if (fold) old_k[j * K + c] = BF(values[i]);
      kd += ks[c] * values[i];
      qd += qs[c] * values[i];
    }
    kd = sum_warp(kd); qd = sum_warp(qd);
    if (lane == 0) {
      const float weight = expf(total - old_g[j]);
      kc[j] = rounded<BF>(kd * weight);
      qc[j] = rounded<BF>(qd * weight);
    }
  }
  float state[Pieces][4];
  float kp[4] = {}, qp[4] = {}, kl[4] = {}, ql[4] = {};
  #pragma unroll
  for (int piece = 0; piece < Pieces; ++piece) {
    const int begin = 4 * (key_lane + piece * Group);
    if constexpr (std::is_same_v<Params, CachedVerify>) {
      read_vector<S, 4>(p.state, state_row + begin, 4, state[piece]);
    } else if constexpr (std::is_same_v<S, BF>) {
      load_bf16x4(static_cast<const BF*>(p.state.data) + state_row + begin, state[piece]);
    } else {
      const float4 value = *reinterpret_cast<const float4*>(
          static_cast<const float*>(p.state.data) + state_row + begin);
      state[piece][0] = value.x;
      state[piece][1] = value.y;
      state[piece][2] = value.z;
      state[piece][3] = value.w;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float key = ks[begin + i], query = qs[begin + i];
      const float x = state[piece][i];
      if constexpr (std::is_same_v<S,float>) {
        const float high = rounded<BF>(x), low = rounded<BF>(x - high);
        kp[i] += key * high;
        qp[i] += query * high;
        kl[i] += key * low;
        ql[i] += query * low;
      } else {
        kp[i] += key * x;
        qp[i] += query * x;
      }
    }
  }
  float kproj = reduce_key_group<Group>((kp[0] + kp[1]) + (kp[2] + kp[3]));
  float qproj = reduce_key_group<Group>((qp[0] + qp[1]) + (qp[2] + qp[3]));
  if constexpr (std::is_same_v<S,float>) {
    kproj += reduce_key_group<Group>((kl[0] + kl[1]) + (kl[2] + kl[3]));
    qproj += reduce_key_group<Group>((ql[0] + ql[1]) + (ql[2] + ql[3]));
  }
  if (count) __syncthreads();
  float kh = 0.f, qh = 0.f;
  for (int j = key_lane; j < count; j += Group) {
    const float u = float(old_u[j * TileV + v]);
    kh += kc[j] * u;
    qh += qc[j] * u;
  }
  kh = reduce_key_group<Group>(kh);
  qh = reduce_key_group<Group>(qh);
  if (key_lane == 0) {
    const int64_t out_column = hv * K + vbase + v;
    const float input = read<BF>(p.v, int64_t(batch) * p.v.stride[0] + out_column);
    const float u = beta * (input - decay * kproj - kh);
    write<BF>(p.out, int64_t(batch) * p.out.stride[0] + out_column, decay * qproj + qh + qk * u);
    write<BF>(p.values, replay * p.values.stride[0] + dest * p.values.stride[1] +
              pos * p.values.stride[2] + out_column, u);
  }
  if (blockIdx.x == 0) {
    if (hv % group == 0)
      write<BF>(p.keys, replay * p.keys.stride[0] + dest * p.keys.stride[1] +
                pos * p.keys.stride[2] + head * K + tid, ks[tid]);
    if (tid == 0)
      write<float>(p.gates, replay * p.gates.stride[0] + dest * p.gates.stride[1] + hv * Cap + pos,
                   overflow ? gate : total);
  }
  if (!fold) return;
  for (int i = tid; i < Cap * TileV; i += 128) {
    scaled_u[i] = scaled_fold_value<BF>(float(old_u[i]), expf(origin - old_g[i / TileV]));
  }
  __syncthreads();
  const float d = expf(origin);
  #pragma unroll
  for (int piece = 0; piece < Pieces; ++piece) {
    const int begin = 4 * (key_lane + piece * Group);
    float delta[4] = {};
    #pragma unroll
    for (int j = 0; j < Cap; ++j) {
      const float u = scaled_u[j * TileV + v];
      #pragma unroll
      for (int i = 0; i < 4; ++i) delta[i] += float(old_k[j * K + begin + i]) * u;
    }
    float updated[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) updated[i] = d * state[piece][i] + delta[i];
    cached_fold_store_vector<S, 4>(p.state, state_row + begin, updated);
  }
}

// Pure-SIMT 64-CU streaming FP32 cached replay kernel for PPU 1.0/1.1 (810E).
// Zero awmma instructions (mma_en=0) so projection and inline overflow fold run
// across all 64 generic CUs instead of the 20-CU TensorCell domain.
template <int T, int PASS_ROWS = 4>
__global__ __launch_bounds__(128, 4) void tc01_fp32_stream_kernel(CachedVerify p) {
  constexpr int K = 128, V = 128, Cap = 16, TILE_V = 64, ROWS_PER_ITER = 4;
  static_assert(T == 1 || T == 3 || T == 4);
  static_assert(TILE_V % (ROWS_PER_ITER * PASS_ROWS) == 0);
  constexpr int PASSES = TILE_V / (ROWS_PER_ITER * PASS_ROWS);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int hv = blockIdx.x, batch = blockIdx.y;
  const int group = p.value_heads / p.heads, head = hv / group;
  const int64_t slot = index(p.slots, batch);
  if (slot <= p.null_slot) return;
  const int64_t replay = index(p.replay, batch);
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const int64_t count_raw = index(p.lengths, replay), bank_raw = index(p.buffers, replay);
  assert(count_raw >= 0 && count_raw <= Cap && bank_raw >= 0 && bank_raw < 2);
  if (p.offsets.data) assert(index(p.offsets, replay) == 0);
  const int count = int(count_raw), bank = int(bank_raw);
  const bool overflow = count + T > Cap;
  const bool fold = p.materialize_overflow && overflow;
  const int dest = overflow ? 1 - bank : bank;
  const int wp = overflow ? 0 : count;

  const int64_t old_k_base = replay * p.keys.stride[0] + bank * p.keys.stride[1] + head * K;
  const int64_t old_u_base = replay * p.values.stride[0] + bank * p.values.stride[1] + hv * V;
  const int64_t gate_base = replay * p.gates.stride[0] + bank * p.gates.stride[1] + hv * Cap;
  const int64_t k_write_base = replay * p.keys.stride[0] + dest * p.keys.stride[1];
  const int64_t v_write_base = replay * p.values.stride[0] + dest * p.values.stride[1];
  const int64_t g_write_base = replay * p.gates.stride[0] + dest * p.gates.stride[1] + hv * Cap;
  float* const state = static_cast<float*>(p.state.data) +
      slot * p.state.stride[0] + int64_t(hv) * V * K;

  __shared__ __align__(16) float k_smem[Cap * K];
  __shared__ __align__(16) float u_smem[Cap * TILE_V];
  __shared__ __align__(16) BF qk_smem[2 * T * K];
  __shared__ __align__(16) float kh_smem[T * TILE_V], qh_smem[T * TILE_V];
  __shared__ __align__(16) BF v_smem[T * TILE_V];
  __shared__ __align__(16) float proj_smem[4][PASS_ROWS][2 * T];
  __shared__ float gh_smem[Cap], fold_w[Cap];
  __shared__ float kc_hist[T][Cap], qc_hist[T][Cap];
  __shared__ float kk_new[T][T], qk_new[T][T];
  __shared__ float g_s[T], beta_s[T], prefix_s[T], total_s[T], decay_s[T];
  __shared__ float origin_s, origin_decay_s;

  if (tid < count) gh_smem[tid] = read<float>(p.gates, gate_base + tid);
  if (tid < T) {
    const int64_t tok = int64_t(batch) * T + tid;
    float gt = read_any(p.a, tok * p.a.stride[0] + hv);
    float bt = read_any(p.b, tok * p.b.stride[0] + hv);
    if (!p.processed_gates) {
      const float arg = gt + read<float>(p.dt_bias, hv * p.dt_bias.stride[0]);
      gt = -expf(read<float>(p.A_log, hv * p.A_log.stride[0])) *
           (arg <= 20.f ? 0.6931471805599453f * __log2f(__fadd_rn(1.f, __expf(arg))) : arg);
      bt = 1.f / (1.f + expf(-bt));
    }
    g_s[tid] = gt;
    beta_s[tid] = bt;
  }
  if (warp < T) {
    const int64_t tok = int64_t(batch) * T + warp;
    float raw_q[4], raw_k[4], sq = 0.f, sk = 0.f;
    read_vector<BF, 4>(p.q, tok * p.q.stride[0] + head * K + 4 * lane, 4, raw_q);
    read_vector<BF, 4>(p.k, tok * p.k.stride[0] + head * K + 4 * lane, 4, raw_k);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      sq += raw_q[i] * raw_q[i];
      sk += raw_k[i] * raw_k[i];
    }
    const float qs = p.scale / norm_denominator(sum_warp(sq), p.norm_policy, p.epsilon);
    const float ks = 1.f / norm_denominator(sum_warp(sk), p.norm_policy, p.epsilon);
    const uint2 packed_k = make_uint2(
        cached_bf16_pair(raw_k[0] * ks, raw_k[1] * ks),
        cached_bf16_pair(raw_k[2] * ks, raw_k[3] * ks));
    const uint2 packed_q = make_uint2(
        cached_bf16_pair(raw_q[0] * qs, raw_q[1] * qs),
        cached_bf16_pair(raw_q[2] * qs, raw_q[3] * qs));
    *reinterpret_cast<uint2*>(qk_smem + (2 * warp) * K + 4 * lane) = packed_k;
    *reinterpret_cast<uint2*>(qk_smem + (2 * warp + 1) * K + 4 * lane) = packed_q;
  }
  for (int j = warp; j < count; j += 4) {
    float kv[4];
    read_vector<BF, 4>(p.keys, old_k_base + j * p.keys.stride[2] + 4 * lane, 4, kv);
    *reinterpret_cast<float4*>(k_smem + j * K + 4 * lane) = make_float4(kv[0], kv[1], kv[2], kv[3]);
  }
  __syncthreads();

  if (tid == 0) {
    const float orig = count ? gh_smem[count - 1] : 0.f;
    origin_s = orig;
    origin_decay_s = expf(orig);
    float acc = 0.f;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      acc += g_s[t];
      prefix_s[t] = acc;
      total_s[t] = orig + acc;
      decay_s[t] = expf(orig + acc);
    }
  }
  __syncthreads();

  if (fold && tid < count) fold_w[tid] = expf(origin_s - gh_smem[tid]);

  for (int j = warp; j < count; j += 4) {
    const float4 kv = *reinterpret_cast<const float4*>(k_smem + j * K + 4 * lane);
    const float g_j = gh_smem[j];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      float kt[4], qt[4];
      load_bf16x4(qk_smem + (2 * t) * K + 4 * lane, kt);
      load_bf16x4(qk_smem + (2 * t + 1) * K + 4 * lane, qt);
      float kd = kt[0] * kv.x + kt[1] * kv.y + kt[2] * kv.z + kt[3] * kv.w;
      float qd = qt[0] * kv.x + qt[1] * kv.y + qt[2] * kv.z + qt[3] * kv.w;
      kd = sum_warp(kd);
      qd = sum_warp(qd);
      if (lane == 0) {
        const float w = expf(total_s[t] - g_j);
        kc_hist[t][j] = rounded<BF>(kd * w);
        qc_hist[t][j] = rounded<BF>(qd * w);
      }
    }
  }
  if (warp < T) {
    float kw[4], qw[4];
    load_bf16x4(qk_smem + (2 * warp) * K + 4 * lane, kw);
    load_bf16x4(qk_smem + (2 * warp + 1) * K + 4 * lane, qw);
    const float total_w = total_s[warp];
    const float beta_w = beta_s[warp];
    #pragma unroll
    for (int s = 0; s < T; ++s) {
      if (s <= warp) {
        float ks[4];
        load_bf16x4(qk_smem + (2 * s) * K + 4 * lane, ks);
        float kd = 0.f, qd = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (s < warp) kd = fmaf(kw[i], ks[i], kd);
          qd = fmaf(qw[i], ks[i], qd);
        }
        if (s < warp) kd = sum_warp(kd);
        qd = sum_warp(qd);
        if (lane == 0) {
          const float factor = expf(total_w - total_s[s]);
          kk_new[warp][s] = (s < warp) ? beta_w * kd * factor : 0.f;
          qk_new[warp][s] = qd * factor;
        }
      }
    }
  }

  // Publish new keys and gates once per (batch, hv) CTA.
  if (hv % group == 0) {
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      static_cast<BF*>(p.keys.data)[k_write_base + (wp + t) * p.keys.stride[2] +
                                    head * K + tid] = qk_smem[(2 * t) * K + tid];
    }
  }
  if (tid < T) {
    write<float>(p.gates, g_write_base + wp + tid, overflow ? prefix_s[tid] : total_s[tid]);
  }
  __syncthreads();

  float k0_reg[4], q0_reg[4];
  if constexpr (T == 1) {
    load_bf16x4(qk_smem + 4 * lane, k0_reg);
    load_bf16x4(qk_smem + K + 4 * lane, q0_reg);
  }

  const int half = tid >> 6;
  const int v_local = tid & (TILE_V - 1);
  const int k_col = lane * 4;

  #pragma unroll 1
  for (int vbase = 0; vbase < V; vbase += TILE_V) {
    for (int t = half; t < T; t += 2) {
      v_smem[t * TILE_V + v_local] =
          static_cast<const BF*>(p.v.data)[(int64_t(batch) * T + t) * p.v.stride[0] +
                                           hv * V + vbase + v_local];
    }
    if (count == 0) {
      #pragma unroll
      for (int i = tid; i < T * TILE_V; i += 128) {
        kh_smem[i] = 0.f;
        qh_smem[i] = 0.f;
      }
      __syncthreads();
    } else {
      float kh_acc[T]{}, qh_acc[T]{};
      const int64_t u_col = old_u_base + vbase + v_local;
      for (int j = half; j < count; j += 2) {
        const float u = read<BF>(p.values, u_col + j * p.values.stride[2]);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
          kh_acc[t] = fmaf(kc_hist[t][j], u, kh_acc[t]);
          qh_acc[t] = fmaf(qc_hist[t][j], u, qh_acc[t]);
        }
        if (fold) u_smem[j * TILE_V + v_local] = u * fold_w[j];
      }
      if (half == 1) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
          kh_smem[t * TILE_V + v_local] = kh_acc[t];
          qh_smem[t * TILE_V + v_local] = qh_acc[t];
        }
      }
      __syncthreads();
      if (half == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
          kh_smem[t * TILE_V + v_local] += kh_acc[t];
          qh_smem[t * TILE_V + v_local] += qh_acc[t];
        }
      }
      __syncthreads();
    }

    const float orig_d = origin_decay_s;
    #pragma unroll 1
    for (int pass = 0; pass < PASSES; ++pass) {
      float4 old_raw[PASS_ROWS];
      #pragma unroll
      for (int r = 0; r < PASS_ROWS; ++r) {
        const int rv = vbase + (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
        old_raw[r] = *reinterpret_cast<const float4*>(state + int64_t(rv) * K + k_col);
      }

      if constexpr (T == 1) {
        #pragma unroll
        for (int r = 0; r < PASS_ROWS; ++r) {
          const int lv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
          const float4 s_val = old_raw[r];
          float kp = fmaf(s_val.x, k0_reg[0], fmaf(s_val.y, k0_reg[1], fmaf(s_val.z, k0_reg[2], s_val.w * k0_reg[3])));
          float qp = fmaf(s_val.x, q0_reg[0], fmaf(s_val.y, q0_reg[1], fmaf(s_val.z, q0_reg[2], s_val.w * q0_reg[3])));
          kp = sum_warp(kp);
          qp = sum_warp(qp);
          if (lane == 0) {
            const float d_t = decay_s[0];
            const float res = float(v_smem[lv]) - d_t * kp - kh_smem[lv];
            const float upd = beta_s[0] * res;
            const float out_val = d_t * qp + qh_smem[lv] + qk_new[0][0] * upd;
            kh_smem[lv] = upd;
            qh_smem[lv] = out_val;
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
          float kt[4], qt[4];
          load_bf16x4(qk_smem + (2 * t) * K + k_col, kt);
          load_bf16x4(qk_smem + (2 * t + 1) * K + k_col, qt);
          #pragma unroll
          for (int r = 0; r < PASS_ROWS; ++r) {
            const float4 s_val = old_raw[r];
            float kp = fmaf(s_val.x, kt[0], fmaf(s_val.y, kt[1], fmaf(s_val.z, kt[2], s_val.w * kt[3])));
            float qp = fmaf(s_val.x, qt[0], fmaf(s_val.y, qt[1], fmaf(s_val.z, qt[2], s_val.w * qt[3])));
            kp = sum_warp(kp);
            qp = sum_warp(qp);
            if (lane == 0) {
              proj_smem[warp][r][t] = kp;
              proj_smem[warp][r][T + t] = qp;
            }
          }
        }
        __syncwarp();
        if (lane < PASS_ROWS) {
          const int r = lane;
          const int lv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
          float u_new[T];
          #pragma unroll
          for (int t = 0; t < T; ++t) {
            const float v_in = float(v_smem[t * TILE_V + lv]);
            const float d_t = decay_s[t];
            float res = v_in - d_t * proj_smem[warp][r][t] - kh_smem[t * TILE_V + lv];
            float upd = beta_s[t] * res;
            #pragma unroll
            for (int s = 0; s < t; ++s) upd -= kk_new[t][s] * u_new[s];
            u_new[t] = upd;
            float out_val = d_t * proj_smem[warp][r][T + t] + qh_smem[t * TILE_V + lv];
            #pragma unroll
            for (int s = 0; s <= t; ++s) out_val += qk_new[t][s] * u_new[s];
            kh_smem[t * TILE_V + lv] = upd;
            qh_smem[t * TILE_V + lv] = out_val;
          }
        }
        __syncwarp();
      }

      if (fold) {
        float acc[PASS_ROWS][4]{};
        if (count == Cap) {
          #pragma unroll 2
          for (int j = 0; j < Cap; ++j) {
            const float4 kv = *reinterpret_cast<const float4*>(k_smem + j * K + k_col);
            #pragma unroll
            for (int r = 0; r < PASS_ROWS; ++r) {
              const int lv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
              const float uv = u_smem[j * TILE_V + lv];
              acc[r][0] = fmaf(uv, kv.x, acc[r][0]);
              acc[r][1] = fmaf(uv, kv.y, acc[r][1]);
              acc[r][2] = fmaf(uv, kv.z, acc[r][2]);
              acc[r][3] = fmaf(uv, kv.w, acc[r][3]);
            }
          }
        } else {
          for (int j = 0; j < count; ++j) {
            const float4 kv = *reinterpret_cast<const float4*>(k_smem + j * K + k_col);
            #pragma unroll
            for (int r = 0; r < PASS_ROWS; ++r) {
              const int lv = (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
              const float uv = u_smem[j * TILE_V + lv];
              acc[r][0] = fmaf(uv, kv.x, acc[r][0]);
              acc[r][1] = fmaf(uv, kv.y, acc[r][1]);
              acc[r][2] = fmaf(uv, kv.z, acc[r][2]);
              acc[r][3] = fmaf(uv, kv.w, acc[r][3]);
            }
          }
        }
        #pragma unroll
        for (int r = 0; r < PASS_ROWS; ++r) {
          const float4 out_s = make_float4(
              fmaf(old_raw[r].x, orig_d, acc[r][0]),
              fmaf(old_raw[r].y, orig_d, acc[r][1]),
              fmaf(old_raw[r].z, orig_d, acc[r][2]),
              fmaf(old_raw[r].w, orig_d, acc[r][3]));
          const int rv = vbase + (pass * PASS_ROWS + r) * ROWS_PER_ITER + warp;
          __stcs(reinterpret_cast<float4*>(state + int64_t(rv) * K + k_col), out_s);
        }
      }
    }
    __syncthreads();
    for (int t = half; t < T; t += 2) {
      const int64_t tok = int64_t(batch) * T + t;
      const int out_col = hv * V + vbase + v_local;
      write<BF>(p.out, tok * p.out.stride[0] + out_col, qh_smem[t * TILE_V + v_local]);
      write<BF>(p.values, v_write_base + (wp + t) * p.values.stride[2] + out_col,
                kh_smem[t * TILE_V + v_local]);
    }
    if (vbase == 0) __syncthreads();
  }
}
