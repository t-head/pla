// SPDX-License-Identifier: Apache-2.0
#pragma once

template <int Width>
__device__ __forceinline__ float project_norm_sum(const float (*partial)[Width], int column) {
  return partial[0][column] + partial[1][column] + partial[2][column] + partial[3][column];
}

// Loads are issued before the first barrier and outside data-dependent branches (a load inside a
// branch must complete before the merge): row metadata, then cursors plus every token's Q/K/V
// element, then the whole history ring. Q/K norms are reduced across the four warps.
template <int T, int MAXC, bool I32, bool CompatTf32 = false, bool Fp32State = true>
__global__ __launch_bounds__(128) void project_verify_prepare_kernel(VerifyLite p, int mode = 1) {
  const int capacity = CompatTf32 ? 16 : p.capacity;
  const bool exact = !CompatTf32 && p.exact;
  const int row = blockIdx.y, hv = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = hv / (p.value_heads / p.heads);
  const int64_t slot = meta_index<I32>(p.slots, row), replay = meta_index<I32>(p.replay, row);
  const int64_t bos = p.starts.data ? meta_index<I32>(p.starts, row) : row;
  const int64_t eos = p.starts.data ? meta_index<I32>(p.starts, row + 1) : row + 1;
  assert(bos >= 0 && eos >= bos && eos <= p.tokens && eos - bos <= T);
  const int n = static_cast<int>(eos - bos);
  if (n == 0 || slot <= p.null_slot) return;
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const int64_t safe_replay = replay >= 0 && replay < p.replay_slots ? replay : 0;
  const bool flush = p.flush.data && (CompatTf32
      ? read<int8_t>(p.flush, safe_replay * p.flush.stride[0]) != 0
      : index(p.flush, safe_replay) != 0);
  const int64_t wp_raw = meta_index<I32>(p.wp, safe_replay);
  const int64_t base_raw = meta_index<I32>(p.base, safe_replay);
  auto token_row = [&](int t) { return max(int64_t(0), min(bos + t, int64_t(p.tokens) - 1)); };
  float qv[T], kv[T], vv[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const int64_t r = token_row(t);
    qv[t] = read<BF>(p.q, r * p.q.stride[0] + h * 128 + tid);
    kv[t] = read<BF>(p.k, r * p.k.stride[0] + h * 128 + tid);
    vv[t] = read<BF>(p.v, r * p.v.stride[0] + hv * 128 + tid);
  }
  const int64_t gate_row = token_row(min(tid, T - 1));
  const bool processed = !CompatTf32 && p.processed_gates;
  const int64_t a_offset = gate_row * p.a.stride[0] + hv;
  const int64_t b_offset = gate_row * p.b.stride[0] + hv;
  const float a_raw = CompatTf32 ? read<BF>(p.a, a_offset) : read_any(p.a, a_offset);
  const float b_raw = CompatTf32 ? read<BF>(p.b, b_offset) : read_any(p.b, b_offset);
  float dt_bias, A_log;
  if constexpr (CompatTf32) {
    dt_bias = read<float>(p.dt_bias, hv * p.dt_bias.stride[0]);
    A_log = read<float>(p.A_log, hv * p.A_log.stride[0]);
  } else {
    // Processed gates use `a` as a safe source for unconditional parameter loads.
    const LiteTensor& bias_source = processed ? p.a : p.dt_bias;
    const LiteTensor& log_source = processed ? p.a : p.A_log;
    dt_bias = read_any(bias_source, processed ? 0 : hv * bias_source.stride[0]);
    A_log = read_any(log_source, processed ? 0 : hv * log_source.stride[0]);
  }

  if ((mode == 1 && flush) || (mode == 2 && !flush)) return;
  assert(wp_raw >= 0 && wp_raw <= capacity);
  const int wp = static_cast<int>(wp_raw);
  const int history = flush ? 0 : wp;
  const int base = physical_base(base_raw, capacity, p.flush.data != nullptr);
  assert(wp + n <= capacity);
  if (n == 0) return;
  const bool key_writer = hv % (p.value_heads / p.heads) == 0;

  extern __shared__ float project_prepare_mem[];
  float* qs = project_prepare_mem;
  float* ks = qs + T * 128;
  float* kh = ks + T * 128;
  float* kk = kh + (Fp32State ? 0 : T * 128);
  float* kq = kk + T * T;
  float* hist_k = kq + T * T;
  float* hist_q = hist_k + capacity * T;
  float* decay = hist_q + capacity * T;
  float* gates = decay + capacity;
  float* G = gates + T;
  float* beta = G + T;
  float* norms = beta + T;
  float* hdec = norms + 2 * T;
  __shared__ float partial[4][2 * T];

  constexpr int KEY_ROWS = (MAXC + 3) / 4;
  float hist_keys[KEY_ROWS][4], hist_d[MAXC];
  #pragma unroll
  for (int i = 0; i < KEY_ROWS; ++i) {
    const int old = min(warp + 4 * i, max(history - 1, 0));
    const int phys = (base + old) & (capacity - 1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const BF* src = history ? static_cast<const BF*>(p.keys.data) + replay * p.keys.stride[0] +
                         (h * capacity + phys) * int64_t(128) + lane + 32 * j :
                         static_cast<const BF*>(p.k.data) + bos * p.k.stride[0] + h * 128 + lane + 32 * j;
      hist_keys[i][j] = static_cast<float>(*src);
    }
  }
  #pragma unroll
  for (int old = 0; old < MAXC; ++old) {
    const int phys = (base + old) & (capacity - 1);
    hist_d[old] = read<BF>(p.d, replay * p.d.stride[0] + (hv * capacity + phys) * int64_t(128) + tid);
  }
  if (warp == 0) {
    const float exp_total = history_decay(p.g, replay * p.g.stride[0] + hv * capacity,
                                          base, history, capacity, decay, lane);
    if (lane == 0) *hdec = exp_total;
  }
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float qq = sum_warp(qv[t] * qv[t]), kk2 = sum_warp(kv[t] * kv[t]);
    if (lane == 0) { partial[warp][t] = qq; partial[warp][T + t] = kk2; }
  }
  __syncthreads();

  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float qnorm = project_norm_sum(partial, t);
    const float knorm = project_norm_sum(partial, T + t);
    float q = 0.f, k = 0.f;
    if (t < n) {
      q = qv[t] * (p.scale * (1.f / norm_denominator(qnorm, p.norm_policy, p.epsilon)));
      k = kv[t] * (1.f / norm_denominator(knorm, p.norm_policy, p.epsilon));
      if (key_writer) {
        const float hi = rounded<BF>(k), lo = rounded<BF>(k - hi);
        const int phys = (base + wp + t) & (capacity - 1);
        const int64_t off = (h * capacity + phys) * int64_t(128) + tid;
        write<BF>(p.keys, replay * p.keys.stride[0] + off, hi);
        if (exact || p.residual)
          write<BF>(p.rawk, replay * p.rawk.stride[0] + off, exact ? kv[t] : lo);
      }
    }
    qs[t * 128 + tid] = Fp32State ? operand(q, CompatTf32 || p.tf32) : rounded<BF>(q);
    const float hi = rounded<BF>(k);
    if constexpr (!Fp32State) kh[t * 128 + tid] = hi;
    ks[t * 128 + tid] = Fp32State ? operand(k, CompatTf32 || p.tf32) :
        hi + (p.residual ? rounded<BF>(k - hi) : 0.f);
  }
  if (tid < T) {
    const float x = a_raw + dt_bias;
    const float gate = processed ? a_raw : -expf(A_log) * (x <= 20.f ? log1pf(expf(x)) : x);
    gates[tid] = tid < n ? gate : 0.f;
    beta[tid] = tid < n ? (processed ? b_raw : 1.f / (1.f + expf(-b_raw))) : 0.f;
  }
  __syncthreads();

  // Every thread forms the same sequential prefix, so no further barrier is needed for G.
  float Gr[T];
  {
    float prefix = 0.f;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n) prefix += gates[t];
      Gr[t] = t < n ? prefix : 0.f;
    }
  }
  // Normalization scratch now holds exp(G) and exp(G) * history decay.
  if (tid < T) {
    norms[tid] = tid < n ? expf(Gr[tid]) : 0.f;
    norms[T + tid] = tid < n ? norms[tid] * *hdec : 0.f;
  }
  for (int pair = warp; pair < T * T; pair += 4) {
    const int t = pair / T, j = pair % T;
    float a = 0.f, f = 0.f;
    if (t < n && j <= t) {
      #pragma unroll
      for (int x = lane; x < 128; x += 32) {
        const float kj = ks[j * 128 + x];
        if (j < t) a = fmaf(ks[t * 128 + x], kj, a);
        f = fmaf(kj, float(qs[t * 128 + x]), f);
      }
    }
    a = sum_warp(a);
    f = sum_warp(f);
    if (lane == 0) {
      float gt = 0.f, gj = 0.f;
      #pragma unroll
      for (int i = 0; i < T; ++i) { if (i == t) gt = Gr[i]; if (i == j) gj = Gr[i]; }
      const float e = t < n && j <= t ? expf(gt - gj) : 0.f;
      kk[pair] = j < t ? beta[t] * e * a : 0.f;
      kq[pair] = e * f;
    }
  }
  #pragma unroll
  for (int i = 0; i < KEY_ROWS; ++i) {
    const int old = warp + 4 * i;
    if (old >= history) continue;
    float key[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) key[j] = operand(hist_keys[i][j], Fp32State && (CompatTf32 || p.tf32));
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      float a = 0.f, b = 0.f;
      if (t < n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          a = fmaf(key[j], Fp32State ? ks[t * 128 + lane + 32 * j] :
                   kh[t * 128 + lane + 32 * j], a);
          b = fmaf(key[j], qs[t * 128 + lane + 32 * j], b);
        }
      }
      a = sum_warp(a);
      b = sum_warp(b);
      if (lane == 0) {
        hist_k[old * T + t] = Fp32State ? operand(a, CompatTf32 || p.tf32) : rounded<BF>(a);
        hist_q[old * T + t] = Fp32State ? operand(b, CompatTf32 || p.tf32) : rounded<BF>(b);
      }
    }
  }
  __syncthreads();

  float hk[T] = {}, hq[T] = {}, W[T] = {}, U[T] = {};
  #pragma unroll
  for (int old = 0; old < MAXC; ++old) {
    if (old >= history) break;
    const float d = Fp32State ? operand(hist_d[old] * decay[old], CompatTf32 || p.tf32) :
        rounded<BF>(hist_d[old] * decay[old]);
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n) {
        hk[t] = fmaf(d, hist_k[old * T + t], hk[t]);
        hq[t] = fmaf(d, hist_q[old * T + t], hq[t]);
      }
    }
  }
  float* workspace = p.workspace + (int64_t(row) * p.value_heads + hv) * (4 * T * 128);
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    float qe = 0.f, bias = 0.f;
    if (t < n) {
      const float v = vv[t];
      W[t] = ((beta[t] * norms[t]) * *hdec) * ks[t * 128 + tid];
      U[t] = beta[t] * fmaf(-norms[t], hk[t], v);
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j < t) {
          W[t] = fmaf(-kk[t * T + j], W[j], W[t]);
          U[t] = fmaf(-kk[t * T + j], U[j], U[t]);
        }
      }
      qe = norms[T + t] * float(qs[t * 128 + tid]);
      bias = norms[t] * hq[t];
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j <= t) {
          qe = fmaf(-kq[t * T + j], W[j], qe);
          bias = fmaf(kq[t * T + j], U[j], bias);
        }
      }
    }
    workspace[t * 128 + tid] = W[t];
    workspace[(T + t) * 128 + tid] = qe;
    workspace[(2 * T + t) * 128 + tid] = U[t];
    workspace[(3 * T + t) * 128 + tid] = bias;
  }
  if (tid < n) {
    const int phys = (base + wp + tid) & (capacity - 1);
    write<float>(p.g, replay * p.g.stride[0] + hv * capacity + phys, gates[tid]);
    if (exact)
      write<float>(p.beta, replay * p.beta.stride[0] + hv * capacity + phys, beta[tid]);
  }
}

// Register-lean variant for large grids, where occupancy rather than load latency limits speed.
template <int T, bool I32, bool EagerNorm = false, bool Fp32State = true>
__global__ __launch_bounds__(128) void project_verify_prepare_lean_kernel(VerifyLite p, int mode = 1) {
  const int row = blockIdx.y, hv = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t slot = meta_index<I32>(p.slots, row);
  if (slot <= p.null_slot) return;
  const int64_t replay = meta_index<I32>(p.replay, row);
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const int64_t bos = p.starts.data ? meta_index<I32>(p.starts, row) : row;
  const int64_t eos = p.starts.data ? meta_index<I32>(p.starts, row + 1) : row + 1;
  assert(bos >= 0 && eos >= bos && eos <= p.tokens && eos - bos <= T);
  const int n = eos - bos;
  const bool flush = p.flush.data && index(p.flush, replay) != 0;
  if ((mode == 1 && flush) || (mode == 2 && !flush)) return;
  const int64_t wp_raw = meta_index<I32>(p.wp, replay), base_raw = meta_index<I32>(p.base, replay);
  assert(wp_raw >= 0 && wp_raw <= p.capacity);
  const int wp = static_cast<int>(wp_raw);
  const int history = flush ? 0 : wp;
  const int base = physical_base(base_raw, p.capacity, p.flush.data != nullptr);
  assert(wp + n <= p.capacity);
  if (n == 0) return;
  const int h = hv / (p.value_heads / p.heads);
  const bool key_writer = hv % (p.value_heads / p.heads) == 0;
  const LiteTensor& bias_source = p.processed_gates ? p.a : p.dt_bias;
  const LiteTensor& log_source = p.processed_gates ? p.a : p.A_log;

  extern __shared__ float project_prepare_mem[];
  float* qs = project_prepare_mem;
  float* ks = qs + T * 128;
  float* kh = ks + T * 128;
  float* kk = kh + (Fp32State ? 0 : T * 128);
  float* kq = kk + T * T;
  float* hist_k = kq + T * T;
  float* hist_q = hist_k + p.capacity * T;
  float* decay = hist_q + p.capacity * T;
  float* gates = decay + p.capacity;
  float* G = gates + T;
  float* beta = G + T;
  float* norms = beta + T;
  float* hdec = norms + 2 * T;
  auto* partial = reinterpret_cast<float (*)[2 * T]>(hdec + 1);

  if constexpr (EagerNorm) {
    // Preserve the eager reduction tree for tiles moved to this schedule.
    // Stage raw Q/K in their shared tiles so the normalization pass can reuse them.
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n) {
        const float q = read<BF>(p.q, (bos + t) * p.q.stride[0] + h * 128 + tid);
        const float k = read<BF>(p.k, (bos + t) * p.k.stride[0] + h * 128 + tid);
        qs[t * 128 + tid] = q;
        ks[t * 128 + tid] = k;
        const float qnorm = sum_warp(q * q), knorm = sum_warp(k * k);
        if (lane == 0) {
          partial[warp][t] = qnorm;
          partial[warp][T + t] = knorm;
        }
      }
    }
  }

  for (int t = warp; t < T; t += 4) {
    float qnorm = 0.f, knorm = 0.f;
    if constexpr (!EagerNorm) {
      if (t < n) {
        #pragma unroll
        for (int x = lane; x < 128; x += 32) {
          const float q = read<BF>(p.q, (bos + t) * p.q.stride[0] + h * 128 + x);
          const float k = read<BF>(p.k, (bos + t) * p.k.stride[0] + h * 128 + x);
          qnorm = fmaf(q, q, qnorm);
          knorm = fmaf(k, k, knorm);
        }
      }
      qnorm = sum_warp(qnorm);
      knorm = sum_warp(knorm);
    }
    if (lane == 0) {
      if constexpr (!EagerNorm) {
        norms[t] = 0.f;
        norms[T + t] = 0.f;
      }
      gates[t] = 0.f;
      beta[t] = 0.f;
      if (t < n) {
        if constexpr (!EagerNorm) {
          norms[t] = p.scale * (1.f / norm_denominator(qnorm, p.norm_policy, p.epsilon));
          norms[T + t] = 1.f / norm_denominator(knorm, p.norm_policy, p.epsilon);
        }
        const float a = read_any(p.a, (bos + t) * p.a.stride[0] + hv);
        const float b = read_any(p.b, (bos + t) * p.b.stride[0] + hv);
        const float dt_bias = read_any(bias_source, p.processed_gates ? 0 : hv * bias_source.stride[0]);
        const float A_log = read_any(log_source, p.processed_gates ? 0 : hv * log_source.stride[0]);
        const float x = a + dt_bias;
        gates[t] = p.processed_gates ? a : -expf(A_log) * (x <= 20.f ? log1pf(expf(x)) : x);
        beta[t] = p.processed_gates ? b : 1.f / (1.f + expf(-b));
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int t = 0; t < T; ++t) {
    float q = 0.f, k = 0.f;
    if (t < n) {
      float rawk;
      if constexpr (EagerNorm) {
        const float qnorm = project_norm_sum(partial, t);
        const float knorm = project_norm_sum(partial, T + t);
        const float rawq = qs[t * 128 + tid];
        rawk = ks[t * 128 + tid];
        q = rawq * (p.scale * (1.f / norm_denominator(qnorm, p.norm_policy, p.epsilon)));
        k = rawk * (1.f / norm_denominator(knorm, p.norm_policy, p.epsilon));
      } else {
        q = read<BF>(p.q, (bos + t) * p.q.stride[0] + h * 128 + tid) * norms[t];
        rawk = read<BF>(p.k, (bos + t) * p.k.stride[0] + h * 128 + tid);
        k = rawk * norms[T + t];
      }
      if (key_writer) {
        const float hi = rounded<BF>(k), lo = rounded<BF>(k - hi);
        const int phys = (base + wp + t) & (p.capacity - 1);
        const int64_t off = (h * p.capacity + phys) * int64_t(128) + tid;
        write<BF>(p.keys, replay * p.keys.stride[0] + off, hi);
        if (p.exact || p.residual)
          write<BF>(p.rawk, replay * p.rawk.stride[0] + off, p.exact ? rawk : lo);
      }
    }
    qs[t * 128 + tid] = Fp32State ? operand(q, p.tf32) : rounded<BF>(q);
    const float hi = rounded<BF>(k);
    if constexpr (!Fp32State) kh[t * 128 + tid] = hi;
    ks[t * 128 + tid] = Fp32State ? operand(k, p.tf32) :
        hi + (p.residual ? rounded<BF>(k - hi) : 0.f);
  }
  if (warp == 0) {
    if (lane == 0) {
      float prefix = 0.f;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < n) prefix += gates[t];
        G[t] = t < n ? prefix : 0.f;
      }
    }
    const float exp_total = history_decay(p.g, replay * p.g.stride[0] + hv * p.capacity,
                                          base, history, p.capacity, decay, lane);
    if (lane == 0) *hdec = exp_total;
  }
  __syncthreads();

  if (tid < T) {
    norms[tid] = tid < n ? expf(G[tid]) : 0.f;
    norms[T + tid] = tid < n ? norms[tid] * *hdec : 0.f;
  }
  for (int pair = warp; pair < T * T; pair += 4) {
    const int t = pair / T, j = pair % T;
    float a = 0.f, f = 0.f;
    if (t < n && j <= t) {
      #pragma unroll
      for (int x = lane; x < 128; x += 32) {
        const float kj = ks[j * 128 + x];
        if (j < t) a = fmaf(ks[t * 128 + x], kj, a);
        f = fmaf(kj, float(qs[t * 128 + x]), f);
      }
    }
    a = sum_warp(a);
    f = sum_warp(f);
    if (lane == 0) {
      const float e = t < n && j <= t ? expf(G[t] - G[j]) : 0.f;
      kk[pair] = j < t ? beta[t] * e * a : 0.f;
      kq[pair] = e * f;
    }
  }
  for (int old = warp; old < history; old += 4) {
    const int phys = (base + old) & (p.capacity - 1);
    float key[4];
    load_bf16x4(static_cast<const BF*>(p.keys.data) + replay * p.keys.stride[0] +
                (h * p.capacity + phys) * int64_t(128) + lane * 4, key);
    if constexpr (Fp32State) {
      if (p.tf32) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) key[j] = operand(key[j], true);
      }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      float a = 0.f, b = 0.f;
      if (t < n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          a = fmaf(key[j], Fp32State ? ks[t * 128 + lane * 4 + j] :
                   kh[t * 128 + lane * 4 + j], a);
          b = fmaf(key[j], qs[t * 128 + lane * 4 + j], b);
        }
      }
      a = sum_warp(a);
      b = sum_warp(b);
      if (lane == 0) {
        hist_k[old * T + t] = Fp32State ? operand(a, p.tf32) : rounded<BF>(a);
        hist_q[old * T + t] = Fp32State ? operand(b, p.tf32) : rounded<BF>(b);
      }
    }
  }
  __syncthreads();

  float hk[T] = {}, hq[T] = {}, W[T] = {}, U[T] = {};
  #pragma unroll 4
  for (int old = 0; old < history; ++old) {
    const int phys = (base + old) & (p.capacity - 1);
    const float scaled = read<BF>(p.d, replay * p.d.stride[0] +
                            (hv * p.capacity + phys) * int64_t(128) + tid) * decay[old];
    const float d = Fp32State ? operand(scaled, p.tf32) : rounded<BF>(scaled);
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n) {
        hk[t] = fmaf(d, hist_k[old * T + t], hk[t]);
        hq[t] = fmaf(d, hist_q[old * T + t], hq[t]);
      }
    }
  }
  float* workspace = p.workspace + (int64_t(row) * p.value_heads + hv) * (4 * T * 128);
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    float qe = 0.f, bias = 0.f;
    if (t < n) {
      const float v = read<BF>(p.v, (bos + t) * p.v.stride[0] + hv * 128 + tid);
      W[t] = ((beta[t] * norms[t]) * *hdec) * ks[t * 128 + tid];
      U[t] = beta[t] * fmaf(-norms[t], hk[t], v);
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j < t) {
          W[t] = fmaf(-kk[t * T + j], W[j], W[t]);
          U[t] = fmaf(-kk[t * T + j], U[j], U[t]);
        }
      }
      qe = norms[T + t] * float(qs[t * 128 + tid]);
      bias = norms[t] * hq[t];
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j <= t) {
          qe = fmaf(-kq[t * T + j], W[j], qe);
          bias = fmaf(kq[t * T + j], U[j], bias);
        }
      }
    }
    workspace[t * 128 + tid] = W[t];
    workspace[(T + t) * 128 + tid] = qe;
    workspace[(2 * T + t) * 128 + tid] = U[t];
    workspace[(3 * T + t) * 128 + tid] = bias;
  }
  if (tid < n) {
    const int phys = (base + wp + tid) & (p.capacity - 1);
    write<float>(p.g, replay * p.g.stride[0] + hv * p.capacity + phys, gates[tid]);
    if (p.exact)
      write<float>(p.beta, replay * p.beta.stride[0] + hv * p.capacity + phys, beta[tid]);
  }
}

template <int T, bool I32, bool EAGER, bool CompatTf32 = false, bool Fp32State = true>
__global__ __launch_bounds__(128) void project_verify_project_kernel(VerifyLite p, int mode = 1) {
  const int capacity = CompatTf32 ? 16 : p.capacity;
  const bool exact = !CompatTf32 && p.exact;
  const int row = blockIdx.y, hv = blockIdx.z, tid = threadIdx.x;
  const int vbase = blockIdx.x * 32;
  const int64_t slot = meta_index<I32>(p.slots, row), replay = meta_index<I32>(p.replay, row);
  const int64_t bos = p.starts.data ? meta_index<I32>(p.starts, row) : row;
  const int64_t eos = p.starts.data ? meta_index<I32>(p.starts, row + 1) : row + 1;
  assert(bos >= 0 && eos >= bos && eos <= p.tokens && eos - bos <= T);
  const int n = static_cast<int>(eos - bos);
  if (n == 0) return;
  if (slot <= p.null_slot) {
    for (int i = tid; i < T * 32; i += 128) {
      const int t = i / 32, v = vbase + i % 32;
      if (mode != 2 && t < n) write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, 0.f);
    }
    return;
  }
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const int64_t safe_slot = slot >= 0 && slot < p.state_slots ? slot : 0;
  const int64_t safe_replay = replay >= 0 && replay < p.replay_slots ? replay : 0;
  const bool flush = p.flush.data && (CompatTf32
      ? read<int8_t>(p.flush, safe_replay * p.flush.stride[0]) != 0
      : index(p.flush, safe_replay) != 0);
  const int64_t wp_raw = meta_index<I32>(p.wp, safe_replay);
  const int64_t base_raw = meta_index<I32>(p.base, safe_replay);
  // Unconditional loads (launch_project_verify admits only 16-byte aligned state rows); a load
  // inside a branch must complete before the merge.
  const float* workspace = p.workspace + (int64_t(row) * p.value_heads + hv) * (4 * T * 128);
  __shared__ float4 vectors[2 * T][32];
  __shared__ float results[2 * T][32];
  // Few heads are latency bound: stage the workspace before the checks. Many heads are
  // occupancy bound: load it after them without staging registers.
  constexpr int STAGES = EAGER ? (2 * T * 32 + 127) / 128 : 1;
  float4 staged_vectors[STAGES];
  float staged_results[STAGES];
  if constexpr (EAGER) {
    #pragma unroll
    for (int j = 0; j < STAGES; ++j) {
      const int i = min(tid + 128 * j, 2 * T * 32 - 1);
      staged_vectors[j] = *reinterpret_cast<const float4*>(workspace + i * 4);
      staged_results[j] = workspace[(2 * T + i / 32) * 128 + vbase + i % 32];
    }
  }
  const int group_lane = tid & 7, group = tid >> 3;
  float4 state_values[2][4];
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int v = vbase + pass * 16 + group;
    const int64_t offset = safe_slot * p.state.stride[0] +
                           (hv * int64_t(128) + v) * 128 + group_lane * 4;
    #pragma unroll
    for (int x = 0; x < 4; ++x) {
      if constexpr (Fp32State) {
        const float* src = static_cast<const float*>(p.state.data) + offset + x * 32;
        state_values[pass][x] = *reinterpret_cast<const float4*>(src);
      } else {
        const BF* src = static_cast<const BF*>(p.state.data) + offset + x * 32;
        float values[4];
        load_bf16x4(src, values);
        state_values[pass][x] = make_float4(values[0], values[1], values[2], values[3]);
      }
    }
  }

  if ((mode == 1 && flush) || (mode == 2 && !flush)) return;
  assert(wp_raw >= 0 && wp_raw <= capacity);
  const int wp = static_cast<int>(wp_raw);
  const int base = physical_base(base_raw, capacity, p.flush.data != nullptr);
  assert(wp + n <= capacity);
  if (n == 0) return;

  if constexpr (EAGER) {
    #pragma unroll
    for (int j = 0; j < STAGES; ++j) {
      const int i = tid + 128 * j;
      if (i < 2 * T * 32) {
        vectors[i / 32][i % 32] = staged_vectors[j];
        results[i / 32][i % 32] = staged_results[j];
      }
    }
  } else {
    #pragma unroll
    for (int i = tid; i < 2 * T * 32; i += 128) {
      vectors[i / 32][i % 32] = *reinterpret_cast<const float4*>(workspace + i * 4);
      results[i / 32][i % 32] = workspace[(2 * T + i / 32) * 128 + vbase + i % 32];
    }
  }
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    #pragma unroll
    for (int x = 0; x < 4; ++x) {
      float4& s = state_values[pass][x];
      s.x = operand(s.x, Fp32State && (CompatTf32 || p.tf32));
      s.y = operand(s.y, Fp32State && (CompatTf32 || p.tf32));
      s.z = operand(s.z, Fp32State && (CompatTf32 || p.tf32));
      s.w = operand(s.w, Fp32State && (CompatTf32 || p.tf32));
    }
  }
  __syncthreads();

  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    float dots[2 * T] = {};
    #pragma unroll
    for (int x = 0; x < 4; ++x) {
      const float4 s = state_values[pass][x];
      #pragma unroll
      for (int r = 0; r < 2 * T; ++r) {
        // W/Qeff already combine RTZ operands; only state is truncated here.
        const float4 w = vectors[r][group_lane + x * 8];
        dots[r] = fmaf(s.w, w.w, fmaf(s.z, w.z, fmaf(s.y, w.y, fmaf(s.x, w.x, dots[r]))));
      }
    }
    #pragma unroll
    for (int r = 0; r < 2 * T; ++r) {
      float dot = dots[r];
      dot += __shfl_xor_sync(0xffffffffu, dot, 4);
      dot = sum_row(dot);
      if (group_lane == 0) {
        const int local_v = pass * 16 + group;
        const float u_or_bias = results[r][local_v];
        results[r][local_v] = r < T ? u_or_bias - dot : u_or_bias + dot;
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < T * 32; i += 128) {
    const int t = i / 32, local_v = i % 32, v = vbase + local_v;
    if (t < n) {
      const float update = results[t][local_v];
      const float hi = rounded<BF>(update);
      const int phys = (base + wp + t) & (capacity - 1);
      const int64_t off = (hv * capacity + phys) * int64_t(128) + v;
      write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, results[T + t][local_v]);
      write<BF>(p.d, replay * p.d.stride[0] + off, hi);
      if (exact) {
        const float rawv = read<BF>(p.v, (bos + t) * p.v.stride[0] + hv * 128 + v);
        write<BF>(p.rawv, replay * p.rawv.stride[0] + off, rawv);
      } else if (p.residual) {
        write<BF>(p.rawv, replay * p.rawv.stride[0] + off, update - hi);
      }
    }
  }
}

template <int T, bool I32, bool CompatTf32 = false, bool Fp32State = true, int V_TILES = 1>
__global__ __launch_bounds__(128) void project_verify_tensor_kernel(VerifyLite p, int mode = 1) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ >= 150
  constexpr int TILE_V = V_TILES == 1 ? 128 : 64;
  constexpr int V_PASSES = TILE_V / 64;
  const int capacity = CompatTf32 ? 16 : p.capacity;
  const bool exact = !CompatTf32 && p.exact;
  const int row = blockIdx.y, hv = blockIdx.z, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int block_vbase = V_TILES == 2 ? blockIdx.x * 64 : 0;
  const int64_t slot = meta_index<I32>(p.slots, row), replay = meta_index<I32>(p.replay, row);
  const int64_t bos = p.starts.data ? meta_index<I32>(p.starts, row) : row;
  const int64_t eos = p.starts.data ? meta_index<I32>(p.starts, row + 1) : row + 1;
  assert(bos >= 0 && eos >= bos && eos <= p.tokens && eos - bos <= T);
  const int n = static_cast<int>(eos - bos);
  if (n == 0) return;
  if (slot <= p.null_slot) {
    for (int i = tid; i < T * TILE_V; i += 128) {
      const int t = i / TILE_V, v = block_vbase + i % TILE_V;
      if (mode != 2 && t < n) write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, 0.f);
    }
    return;
  }
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const bool flush = p.flush.data && (CompatTf32
      ? read<int8_t>(p.flush, replay * p.flush.stride[0]) != 0
      : index(p.flush, replay) != 0);
  if ((mode == 1 && flush) || (mode == 2 && !flush)) return;
  const int64_t wp_raw = meta_index<I32>(p.wp, replay);
  const int64_t base_raw = meta_index<I32>(p.base, replay);
  assert(wp_raw >= 0 && wp_raw <= capacity);
  const int wp = static_cast<int>(wp_raw);
  const int base = physical_base(base_raw, capacity, p.flush.data != nullptr);
  assert(wp + n <= capacity);

  constexpr int KP = 136;
  constexpr int SP = 40;
  constexpr int OP = 20;
  __shared__ __align__(32) BF vec_hi[16 * KP];
  __shared__ __align__(32) BF vec_lo[16 * KP];
  __shared__ __align__(32) BF s_hi[4][16 * SP];
  __shared__ __align__(32) BF s_lo[Fp32State ? 4 : 1][16 * SP];
  __shared__ __align__(32) float out_buf[4][16 * OP];

  const float* workspace = p.workspace + (int64_t(row) * p.value_heads + hv) * (4 * T * 128);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx4 = tid + i * 128;
    const int r = idx4 >> 5;
    const int k4 = (idx4 & 31) * 4;
    float4 fv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r < 2 * T) fv = *reinterpret_cast<const float4*>(workspace + r * 128 + k4);
    BF hi4[4] = {BF(fv.x), BF(fv.y), BF(fv.z), BF(fv.w)};
    BF lo4[4] = {BF(fv.x - float(hi4[0])), BF(fv.y - float(hi4[1])),
                 BF(fv.z - float(hi4[2])), BF(fv.w - float(hi4[3]))};
    *reinterpret_cast<uint2*>(vec_hi + r * KP + k4) = *reinterpret_cast<const uint2*>(hi4);
    *reinterpret_cast<uint2*>(vec_lo + r * KP + k4) = *reinterpret_cast<const uint2*>(lo4);
  }
  __syncthreads();

  #pragma unroll
  for (int vp = 0; vp < V_PASSES; ++vp) {
    const int v_warp = block_vbase + vp * 64 + warp * 16;
    const int64_t state_warp_off = slot * p.state.stride[0] + (hv * int64_t(128) + v_warp) * 128;
    awmma::fragment<awmma::accumulator, 16, 16, 16, float> acc;
    awmma::fill_fragment(acc, 0.f);
    #pragma unroll 1
    for (int k_blk = 0; k_blk < 128; k_blk += 32) {
      if constexpr (Fp32State) {
        #pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) {
          const int r = (lane >> 3) + p4 * 4;
          const int c4 = (lane & 7) * 4;
          float4 sv = *reinterpret_cast<const float4*>(
              static_cast<const float*>(p.state.data) + state_warp_off + r * 128 + k_blk + c4);
          // Truncate before splitting so the low plane cannot restore discarded TF32 bits.
          sv.x = operand(sv.x, CompatTf32 || p.tf32);
          sv.y = operand(sv.y, CompatTf32 || p.tf32);
          sv.z = operand(sv.z, CompatTf32 || p.tf32);
          sv.w = operand(sv.w, CompatTf32 || p.tf32);
          BF shi[4] = {BF(sv.x), BF(sv.y), BF(sv.z), BF(sv.w)};
          BF slo[4] = {BF(sv.x - float(shi[0])), BF(sv.y - float(shi[1])),
                       BF(sv.z - float(shi[2])), BF(sv.w - float(shi[3]))};
          *reinterpret_cast<uint2*>(s_hi[warp] + r * SP + c4) = *reinterpret_cast<const uint2*>(shi);
          *reinterpret_cast<uint2*>(s_lo[warp] + r * SP + c4) = *reinterpret_cast<const uint2*>(slo);
        }
      } else {
        #pragma unroll
        for (int p8 = 0; p8 < 2; ++p8) {
          const int r = (lane >> 2) + p8 * 8;
          const int c8 = (lane & 3) * 8;
          const uint4 sv = *reinterpret_cast<const uint4*>(
              static_cast<const BF*>(p.state.data) + state_warp_off + r * 128 + k_blk + c8);
          *reinterpret_cast<uint4*>(s_hi[warp] + r * SP + c8) = sv;
        }
      }
      __syncwarp();
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::row_major> a_hi, a_lo;
        awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::col_major> b_hi, b_lo;
        awmma::load_matrix_sync(a_hi, s_hi[warp] + kh * 16, SP);
        awmma::load_matrix_sync(b_hi, vec_hi + k_blk + kh * 16, KP);
        awmma::mma_sync(acc, a_hi, b_hi, acc);
        awmma::load_matrix_sync(b_lo, vec_lo + k_blk + kh * 16, KP);
        awmma::mma_sync(acc, a_hi, b_lo, acc);
        if constexpr (Fp32State) {
          awmma::load_matrix_sync(a_lo, s_lo[warp] + kh * 16, SP);
          awmma::mma_sync(acc, a_lo, b_hi, acc);
        }
      }
      __syncwarp();
    }
    awmma::store_matrix_sync(out_buf[warp], acc, OP, awmma::mem_row_major);
    __syncwarp();

    const int vl = lane & 15;
    const int v = v_warp + vl;
    const bool is_out = lane >= 16;
    const float* res_base = workspace + 2 * T * 128 + v;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t >= n) break;
      const int r = is_out ? (T + t) : t;
      const float dot = out_buf[warp][vl * OP + r];
      const float u_or_bias = res_base[r * 128];
      if (is_out) {
        write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, u_or_bias + dot);
      } else {
        const float update = u_or_bias - dot;
        const float hi = rounded<BF>(update);
        const int phys = (base + wp + t) & (capacity - 1);
        const int64_t off = (hv * capacity + phys) * int64_t(128) + v;
        write<BF>(p.d, replay * p.d.stride[0] + off, hi);
        if (exact) {
          const float rawv = read<BF>(p.v, (bos + t) * p.v.stride[0] + hv * 128 + v);
          write<BF>(p.rawv, replay * p.rawv.stride[0] + off, rawv);
        } else if (p.residual) {
          write<BF>(p.rawv, replay * p.rawv.stride[0] + off, update - hi);
        }
      }
    }
  }
#endif
}

template <int T, bool I32, int V_TILES>
__global__ __launch_bounds__(128) void verify_tensor_bf16_kernel(VerifyLite p, int mode = 1) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ >= 150
  constexpr int TILE_V = V_TILES == 1 ? 128 : 64;
  constexpr int V_PASSES = TILE_V / 64;
  const int row = blockIdx.y, hv = blockIdx.z, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int block_vbase = V_TILES == 2 ? blockIdx.x * 64 : 0;
  const int64_t slot = meta_index<I32>(p.slots, row);
  const int64_t bos = p.starts.data ? meta_index<I32>(p.starts, row) : row;
  const int64_t eos = p.starts.data ? meta_index<I32>(p.starts, row + 1) : row + 1;
  assert(bos >= 0 && eos >= bos && eos <= p.tokens && eos - bos <= T);
  const int n = static_cast<int>(eos - bos);
  if (n == 0) return;
  if (slot <= p.null_slot) {
    for (int i = tid; i < T * TILE_V; i += 128) {
      const int t = i / TILE_V, v = block_vbase + i % TILE_V;
      if (mode != 2 && t < n) write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, 0.f);
    }
    return;
  }
  const int64_t replay = meta_index<I32>(p.replay, row);
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const bool flush = p.flush.data && index(p.flush, replay) != 0;
  if ((mode == 1 && flush) || (mode == 2 && !flush)) return;
  const int64_t wp_raw = meta_index<I32>(p.wp, replay), base_raw = meta_index<I32>(p.base, replay);
  assert(wp_raw >= 0 && wp_raw <= p.capacity && p.capacity <= 16);
  const int wp = static_cast<int>(wp_raw);
  const int history = flush ? 0 : wp;
  const int base = physical_base(base_raw, p.capacity, p.flush.data != nullptr);
  assert(wp + n <= p.capacity);
  const int h = hv / (p.value_heads / p.heads);
  const bool meta_writer = blockIdx.x == 0;
  const bool key_writer = meta_writer && (hv % (p.value_heads / p.heads) == 0);
  const LiteTensor& bias_source = p.processed_gates ? p.a : p.dt_bias;
  const LiteTensor& log_source = p.processed_gates ? p.a : p.A_log;

  extern __shared__ float bf16_verify_mem[];
  BF* qs = reinterpret_cast<BF*>(bf16_verify_mem);
  BF* kh = qs + T * 128;
  float* ks = reinterpret_cast<float*>(kh + T * 128);
  float* kk = ks + T * 128;
  float* kq = kk + T * T;
  float* hist_k = kq + T * T;
  float* hist_q = hist_k + p.capacity * T;
  float* decay = hist_q + p.capacity * T;
  float* gates = decay + p.capacity;
  float* G = gates + T;
  float* beta = G + T;
  float* norms = beta + T;
  float* hdec = norms + 2 * T;

  for (int t = warp; t < T; t += 4) {
    float q_r[4] = {}, k_r[4] = {};
    float qnorm = 0.f, knorm = 0.f;
    if (t < n) {
      const int64_t q_off = (bos + t) * p.q.stride[0] + h * 128 + lane * 4;
      const int64_t k_off = (bos + t) * p.k.stride[0] + h * 128 + lane * 4;
      if (((reinterpret_cast<uintptr_t>(p.q.data) & 7) == 0) && ((p.q.stride[0] & 3) == 0)) {
        load_bf16x4(static_cast<const BF*>(p.q.data) + q_off, q_r);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) q_r[j] = read<BF>(p.q, q_off + j);
      }
      if (((reinterpret_cast<uintptr_t>(p.k.data) & 7) == 0) && ((p.k.stride[0] & 3) == 0)) {
        load_bf16x4(static_cast<const BF*>(p.k.data) + k_off, k_r);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) k_r[j] = read<BF>(p.k, k_off + j);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        qnorm = fmaf(q_r[j], q_r[j], qnorm);
        knorm = fmaf(k_r[j], k_r[j], knorm);
      }
    }
    qnorm = sum_warp(qnorm);
    knorm = sum_warp(knorm);
    float q_scale = 0.f, k_scale = 0.f;
    if (lane == 0) {
      norms[t] = 0.f;
      norms[T + t] = 0.f;
      gates[t] = 0.f;
      beta[t] = 0.f;
      if (t < n) {
        q_scale = p.scale * (1.f / norm_denominator(qnorm, p.norm_policy, p.epsilon));
        k_scale = 1.f / norm_denominator(knorm, p.norm_policy, p.epsilon);
        norms[t] = q_scale;
        norms[T + t] = k_scale;
        const float a = read_any(p.a, (bos + t) * p.a.stride[0] + hv);
        const float b = read_any(p.b, (bos + t) * p.b.stride[0] + hv);
        const float dt_bias = read_any(bias_source, p.processed_gates ? 0 : hv * bias_source.stride[0]);
        const float A_log = read_any(log_source, p.processed_gates ? 0 : hv * log_source.stride[0]);
        const float x = a + dt_bias;
        gates[t] = p.processed_gates ? a : -expf(A_log) * (x <= 20.f ? log1pf(expf(x)) : x);
        beta[t] = p.processed_gates ? b : 1.f / (1.f + expf(-b));
      }
    }
    q_scale = __shfl_sync(0xffffffffu, q_scale, 0);
    k_scale = __shfl_sync(0xffffffffu, k_scale, 0);
    BF key_hi[4], key_ex[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int x = lane * 4 + j;
      const float qv = t < n ? q_r[j] * q_scale : 0.f;
      const float kv = t < n ? k_r[j] * k_scale : 0.f;
      const float hi = rounded<BF>(kv);
      key_hi[j] = BF(hi);
      if constexpr (true) {
        const float lo = rounded<BF>(kv - hi);
        key_ex[j] = BF(p.exact ? k_r[j] : lo);
      }
      qs[t * 128 + x] = BF(qv);
      kh[t * 128 + x] = BF(hi);
      ks[t * 128 + x] = hi + (p.residual ? rounded<BF>(kv - hi) : 0.f);
    }
    if (t < n && key_writer) {
      const int phys = (base + wp + t) & (p.capacity - 1);
      const int64_t off = (h * p.capacity + phys) * int64_t(128) + lane * 4;
      if (((reinterpret_cast<uintptr_t>(p.keys.data) & 7) == 0) && ((p.keys.stride[0] & 3) == 0)) {
        uint2 pack_hi;
        __builtin_memcpy(&pack_hi, key_hi, sizeof(pack_hi));
        *reinterpret_cast<uint2*>(static_cast<BF*>(p.keys.data) + replay * p.keys.stride[0] + off) = pack_hi;
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) write<BF>(p.keys, replay * p.keys.stride[0] + off + j, float(key_hi[j]));
      }
      if (p.exact || p.residual) {
        if (((reinterpret_cast<uintptr_t>(p.rawk.data) & 7) == 0) && ((p.rawk.stride[0] & 3) == 0)) {
          uint2 pack_ex;
          __builtin_memcpy(&pack_ex, key_ex, sizeof(pack_ex));
          *reinterpret_cast<uint2*>(static_cast<BF*>(p.rawk.data) + replay * p.rawk.stride[0] + off) = pack_ex;
        } else {
          #pragma unroll
          for (int j = 0; j < 4; ++j) write<BF>(p.rawk, replay * p.rawk.stride[0] + off + j, float(key_ex[j]));
        }
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    if (lane == 0) {
      float prefix = 0.f;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < n) prefix += gates[t];
        G[t] = t < n ? prefix : 0.f;
      }
    }
    if (history > 0) {
      const float exp_total = history_decay(p.g, replay * p.g.stride[0] + hv * p.capacity,
                                            base, history, p.capacity, decay, lane);
      if (lane == 0) *hdec = exp_total;
    } else if (lane == 0) {
      *hdec = 1.f;
    }
  }
  __syncthreads();

  if (tid < T) {
    norms[tid] = tid < n ? expf(G[tid]) : 0.f;
    norms[T + tid] = tid < n ? norms[tid] * *hdec : 0.f;
  }
  for (int pair = warp; pair < T * T; pair += 4) {
    const int t = pair / T, j = pair % T;
    float a = 0.f, f = 0.f;
    if (t < n && j <= t) {
      #pragma unroll
      for (int x = lane; x < 128; x += 32) {
        const float kj = ks[j * 128 + x];
        if (j < t) a = fmaf(ks[t * 128 + x], kj, a);
        f = fmaf(kj, float(qs[t * 128 + x]), f);
      }
    }
    a = sum_warp(a);
    f = sum_warp(f);
    if (lane == 0) {
      const float e = t < n && j <= t ? expf(G[t] - G[j]) : 0.f;
      kk[pair] = j < t ? beta[t] * e * a : 0.f;
      kq[pair] = e * f;
    }
  }
  if (history > 0) {
    for (int old = warp; old < history; old += 4) {
      const int phys = (base + old) & (p.capacity - 1);
      float key[4];
      load_bf16x4(static_cast<const BF*>(p.keys.data) + replay * p.keys.stride[0] +
                  (h * p.capacity + phys) * int64_t(128) + lane * 4, key);
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        float a = 0.f, b = 0.f;
        if (t < n) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            a = fmaf(key[j], float(kh[t * 128 + lane * 4 + j]), a);
            b = fmaf(key[j], float(qs[t * 128 + lane * 4 + j]), b);
          }
        }
        a = sum_warp(a);
        b = sum_warp(b);
        if (lane == 0) {
          hist_k[old * T + t] = rounded<BF>(a);
          hist_q[old * T + t] = rounded<BF>(b);
        }
      }
    }
  }
  __syncthreads();

  float hk[T] = {}, hq[T] = {}, W[T] = {}, qe_arr[T] = {}, U[T] = {}, bias_arr[T] = {};
  if (history > 0) {
    #pragma unroll 4
    for (int old = 0; old < history; ++old) {
      const int phys = (base + old) & (p.capacity - 1);
      const float d = rounded<BF>(read<BF>(p.d, replay * p.d.stride[0] +
                                  (hv * p.capacity + phys) * int64_t(128) + tid) * decay[old]);
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < n) {
          hk[t] = fmaf(d, hist_k[old * T + t], hk[t]);
          hq[t] = fmaf(d, hist_q[old * T + t], hq[t]);
        }
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    float qe = 0.f, bias = 0.f;
    if (t < n) {
      const float v = read<BF>(p.v, (bos + t) * p.v.stride[0] + hv * 128 + tid);
      W[t] = ((beta[t] * norms[t]) * *hdec) * ks[t * 128 + tid];
      U[t] = beta[t] * fmaf(-norms[t], hk[t], v);
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j < t) {
          W[t] = fmaf(-kk[t * T + j], W[j], W[t]);
          U[t] = fmaf(-kk[t * T + j], U[j], U[t]);
        }
      }
      qe = norms[T + t] * float(qs[t * 128 + tid]);
      bias = norms[t] * hq[t];
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j <= t) {
          qe = fmaf(-kq[t * T + j], W[j], qe);
          bias = fmaf(kq[t * T + j], U[j], bias);
        }
      }
    }
    qe_arr[t] = qe;
    bias_arr[t] = bias;
  }
  if (meta_writer && tid < n) {
    const int phys = (base + wp + tid) & (p.capacity - 1);
    write<float>(p.g, replay * p.g.stride[0] + hv * p.capacity + phys, gates[tid]);
    if (p.exact)
      write<float>(p.beta, replay * p.beta.stride[0] + hv * p.capacity + phys, beta[tid]);
  }
  __syncthreads();

  constexpr int KP = 136, SP = 24;
  float* res_buf = bf16_verify_mem;
  BF* vec_hi = reinterpret_cast<BF*>(res_buf + 2 * T * 128);
  BF* vec_lo = vec_hi + 16 * KP;
  BF* s_hi_base = vec_lo + 16 * KP;
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const BF whi = BF(W[t]);
    vec_hi[t * KP + tid] = whi;
    vec_lo[t * KP + tid] = BF(W[t] - float(whi));
    const BF qhi = BF(qe_arr[t]);
    vec_hi[(T + t) * KP + tid] = qhi;
    vec_lo[(T + t) * KP + tid] = BF(qe_arr[t] - float(qhi));
    res_buf[t * 128 + tid] = U[t];
    res_buf[(T + t) * 128 + tid] = bias_arr[t];
  }
  if constexpr (2 * T < 16) {
    #pragma unroll
    for (int r = 2 * T; r < 16; ++r) {
      vec_hi[r * KP + tid] = BF(0.f);
      vec_lo[r * KP + tid] = BF(0.f);
    }
  }
  __syncthreads();

  BF* const s_hi_warp = s_hi_base + warp * (16 * SP);
  awmma::fragment<awmma::accumulator, 16, 16, 16, float> acc[V_PASSES];
  #pragma unroll
  for (int vp = 0; vp < V_PASSES; ++vp) awmma::fill_fragment(acc[vp], 0.f);
  const int sr = lane >> 1, sc8 = (lane & 1) * 8;
  uint4 next_sv = __ldg(reinterpret_cast<const uint4*>(
      static_cast<const BF*>(p.state.data) + slot * p.state.stride[0] +
      (hv * int64_t(128) + block_vbase + warp * 16 + sr) * 128 + sc8));
  #pragma unroll 1
  for (int k_blk = 0; k_blk < 128; k_blk += 16) {
    awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::col_major> b_hi, b_lo;
    awmma::load_matrix_sync(b_hi, vec_hi + k_blk, KP);
    awmma::load_matrix_sync(b_lo, vec_lo + k_blk, KP);
    #pragma unroll
    for (int vp = 0; vp < V_PASSES; ++vp) {
      const uint4 cur_sv = next_sv;
      if (vp + 1 < V_PASSES) {
        const int v_next = block_vbase + (vp + 1) * 64 + warp * 16;
        next_sv = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const BF*>(p.state.data) + slot * p.state.stride[0] +
            (hv * int64_t(128) + v_next + sr) * 128 + k_blk + sc8));
      } else if (k_blk + 16 < 128) {
        const int v_next = block_vbase + warp * 16;
        next_sv = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const BF*>(p.state.data) + slot * p.state.stride[0] +
            (hv * int64_t(128) + v_next + sr) * 128 + k_blk + 16 + sc8));
      }
      *reinterpret_cast<uint4*>(s_hi_warp + sr * SP + sc8) = cur_sv;
      __syncwarp();
      awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::row_major> a_hi;
      awmma::load_matrix_sync(a_hi, s_hi_warp, SP);
      awmma::mma_sync(acc[vp], a_hi, b_hi, acc[vp]);
      awmma::mma_sync(acc[vp], a_hi, b_lo, acc[vp]);
      __syncwarp();
    }
  }
  #pragma unroll
  for (int vp = 0; vp < V_PASSES; ++vp) {
    const int v_warp = block_vbase + vp * 64 + warp * 16;
    #pragma unroll
    for (int row_half = 0; row_half < 2; ++row_half) {
      const int v = v_warp + (lane >> 2) + row_half * 8;
      if constexpr (T == 4) {
        const bool is_out = (lane & 3) >= 2;
        const int t0 = (lane & 1) * 2;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + e;
          if (t < n) {
            const float dot = acc[vp].x[2 * row_half + e];
            const int r = (is_out ? 4 : 0) + t;
            const float u_or_bias = res_buf[r * 128 + v];
            if (is_out) {
              write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, u_or_bias + dot);
            } else {
              const float update = u_or_bias - dot;
              const float hi = rounded<BF>(update);
              const int phys = (base + wp + t) & (p.capacity - 1);
              const int64_t off = (hv * p.capacity + phys) * int64_t(128) + v;
              write<BF>(p.d, replay * p.d.stride[0] + off, hi);
              if (p.exact) {
                const float rawv = read<BF>(p.v, (bos + t) * p.v.stride[0] + hv * 128 + v);
                write<BF>(p.rawv, replay * p.rawv.stride[0] + off, rawv);
              } else if (p.residual) {
                write<BF>(p.rawv, replay * p.rawv.stride[0] + off, update - hi);
              }
            }
          }
        }
      } else {
        const int t0 = (lane & 3) * 2;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + e;
          if (t < n) {
            const float update = res_buf[t * 128 + v] - acc[vp].x[2 * row_half + e];
            const float hi = rounded<BF>(update);
            const int phys = (base + wp + t) & (p.capacity - 1);
            const int64_t off = (hv * p.capacity + phys) * int64_t(128) + v;
            write<BF>(p.d, replay * p.d.stride[0] + off, hi);
            if (p.exact) {
              const float rawv = read<BF>(p.v, (bos + t) * p.v.stride[0] + hv * 128 + v);
              write<BF>(p.rawv, replay * p.rawv.stride[0] + off, rawv);
            } else if (p.residual) {
              write<BF>(p.rawv, replay * p.rawv.stride[0] + off, update - hi);
            }
            write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v,
                      res_buf[(T + t) * 128 + v] + acc[vp].x[4 + 2 * row_half + e]);
          }
        }
      }
    }
  }
#endif
}

template <int T, bool I32, bool Fp32State = true>
inline void launch_project_verify_prepare(const VerifyLite& p, hggcStream_t stream,
                                          dim3 grid, size_t shared, bool eager, bool was_eager, int mode = 1) {
  if (!eager) {
    if constexpr (T == 4 || (T == 3 && I32)) {
      if (was_eager) {
        project_verify_prepare_lean_kernel<T, I32, true, Fp32State>
            <<<grid, 128, shared + sizeof(float) * 8 * T, stream>>>(p, mode);
        return;
      }
    }
    project_verify_prepare_lean_kernel<T, I32, false, Fp32State><<<grid, 128, shared, stream>>>(p, mode);
  } else if (p.capacity <= 16) {
    project_verify_prepare_kernel<T, 16, I32, false, Fp32State><<<grid, 128, shared, stream>>>(p, mode);
  } else {
    project_verify_prepare_kernel<T, 32, I32, false, Fp32State><<<grid, 128, shared, stream>>>(p, mode);
  }
}

template <int T, bool Fp32State = true>
inline void launch_project_verify_steps(const VerifyLite& p, hggcStream_t stream,
                                        bool sglang_compat = false, int mode = 1, bool is_890p = false) {
  const bool i32 = p.slots.dtype == I32 && p.replay.dtype == I32 && p.wp.dtype == I32 &&
                   p.base.dtype == I32 && (!p.starts.data || p.starts.dtype == I32);
  const int64_t head_work = int64_t(p.batch) * p.value_heads;
  if constexpr (!Fp32State && (T == 4 || T == 8)) {
    if (is_890p && p.capacity <= 16) {
      const size_t fused_shared = sizeof(float) * (2 * T * 128) + sizeof(BF) * (2 * 16 * 136 + 4 * 16 * 24);
      const bool two_tiles = head_work <= 128;
      const dim3 fgrid(two_tiles ? 2 : 1, p.batch, p.value_heads);
      if (i32) {
        if (two_tiles) verify_tensor_bf16_kernel<T, true, 2><<<fgrid, 128, fused_shared, stream>>>(p, mode);
        else verify_tensor_bf16_kernel<T, true, 1><<<fgrid, 128, fused_shared, stream>>>(p, mode);
      } else {
        if (two_tiles) verify_tensor_bf16_kernel<T, false, 2><<<fgrid, 128, fused_shared, stream>>>(p, mode);
        else verify_tensor_bf16_kernel<T, false, 1><<<fgrid, 128, fused_shared, stream>>>(p, mode);
      }
      return;
    }
  }
  const size_t shared = sizeof(float) *
      ((Fp32State ? 2 : 3) * T * 128 + 2 * T * T + 2 * p.capacity * T + p.capacity + 5 * T + 1);
  const bool two_vtiles = head_work <= 64;
  const dim3 prepare_grid(1, p.batch, p.value_heads), project_grid(4, p.batch, p.value_heads);
  const dim3 tensor_grid(two_vtiles ? 2 : 1, p.batch, p.value_heads);
  if constexpr (T == 4) {
    // Specialize the SGLang TF32 tile for its raw gates, circular capacity, and flush type.
    if (Fp32State && sglang_compat && i32 && p.tf32 && !p.exact && !p.processed_gates && p.capacity == 16 &&
        p.batch <= 32 && head_work >= 192 && head_work <= 256 && p.flush.dtype == I8 &&
        p.a.dtype == BF16 && p.b.dtype == BF16 && p.A_log.dtype == F32 && p.dt_bias.dtype == F32) {
      project_verify_prepare_kernel<4, 16, true, true><<<prepare_grid, 128, shared, stream>>>(p, mode);
      if (is_890p) {
        if (two_vtiles) project_verify_tensor_kernel<4, true, true, true, 2><<<tensor_grid, 128, 0, stream>>>(p, mode);
        else project_verify_tensor_kernel<4, true, true, true, 1><<<tensor_grid, 128, 0, stream>>>(p, mode);
      } else
        project_verify_project_kernel<4, true, true, true><<<project_grid, 128, 0, stream>>>(p, mode);
      return;
    }
  }
  // Few heads are latency bound and prefetch everything; many heads are occupancy bound.
  // T4's history prefetch reaches its register-limited second wave earlier.
  // Keep narrow grids eager; use the existing lean preparation for larger T4 grids.
  constexpr int original_eager_limit = 512;
  int eager_limit = T == 4 ? 384 : original_eager_limit;
  if constexpr (T == 3) {
    if (i32 && p.tf32 && !p.exact && p.capacity == 16 && p.flush.data && p.flush.dtype == I8)
      eager_limit = 384;
  }
  const bool eager = head_work < eager_limit;
  const bool was_eager = head_work < original_eager_limit;
  if (i32) {
    launch_project_verify_prepare<T, true, Fp32State>(p, stream, prepare_grid, shared, eager, was_eager, mode);
    if constexpr (T == 3 || T == 4) {
      if (Fp32State && p.tf32 && !p.exact && p.capacity == 16 && p.flush.data && p.flush.dtype == I8) {
        if (is_890p) {
          if (two_vtiles) project_verify_tensor_kernel<T, true, true, true, 2><<<tensor_grid, 128, 0, stream>>>(p, mode);
          else project_verify_tensor_kernel<T, true, true, true, 1><<<tensor_grid, 128, 0, stream>>>(p, mode);
        } else if (eager) project_verify_project_kernel<T, true, true, true><<<project_grid, 128, 0, stream>>>(p, mode);
        else project_verify_project_kernel<T, true, false, true><<<project_grid, 128, 0, stream>>>(p, mode);
        return;
      }
    }
    if (is_890p && (!Fp32State || p.tf32)) {
      if (two_vtiles) project_verify_tensor_kernel<T, true, false, Fp32State, 2><<<tensor_grid, 128, 0, stream>>>(p, mode);
      else project_verify_tensor_kernel<T, true, false, Fp32State, 1><<<tensor_grid, 128, 0, stream>>>(p, mode);
    } else {
      if (eager) project_verify_project_kernel<T, true, true, false, Fp32State><<<project_grid, 128, 0, stream>>>(p, mode);
      else project_verify_project_kernel<T, true, false, false, Fp32State><<<project_grid, 128, 0, stream>>>(p, mode);
    }
  } else {
    launch_project_verify_prepare<T, false, Fp32State>(p, stream, prepare_grid, shared, eager, was_eager, mode);
    if (is_890p && (!Fp32State || p.tf32)) {
      if (two_vtiles) project_verify_tensor_kernel<T, false, false, Fp32State, 2><<<tensor_grid, 128, 0, stream>>>(p, mode);
      else project_verify_tensor_kernel<T, false, false, Fp32State, 1><<<tensor_grid, 128, 0, stream>>>(p, mode);
    } else {
      if (eager) project_verify_project_kernel<T, false, true, false, Fp32State><<<project_grid, 128, 0, stream>>>(p, mode);
      else project_verify_project_kernel<T, false, false, false, Fp32State><<<project_grid, 128, 0, stream>>>(p, mode);
    }
  }
}

__device__ __forceinline__ void split_bf16_safe(float x, BF& hi, BF& lo) {
  const uint32_t u = __float_as_uint(x);
  const bool fin = (u & 0x7f800000u) != 0x7f800000u;
  const float h = fin ? __uint_as_float(u & 0xffff0000u) : x;
  hi = BF(h);
  lo = BF(fin ? (x - h) : 0.f);
}

template <int T, bool I32, int V_TILES>
__global__ __launch_bounds__(128) void verify_tensor_fp32_kernel(VerifyLite p, int mode = 1) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ >= 150
  static_assert(T == 3 || T == 4);
  static_assert(V_TILES == 1 || V_TILES == 2);
  constexpr int TILE_V = (V_TILES == 1) ? 128 : 64;
  constexpr int V_PASSES = TILE_V / 64;
  const int row = blockIdx.y, hv = blockIdx.z, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int block_vbase = (V_TILES == 2) ? blockIdx.x * 64 : 0;
  const int64_t slot = meta_index<I32>(p.slots, row);
  const int64_t bos = p.starts.data ? meta_index<I32>(p.starts, row) : row;
  const int64_t eos = p.starts.data ? meta_index<I32>(p.starts, row + 1) : row + 1;
  assert(bos >= 0 && eos >= bos && eos <= p.tokens && eos - bos <= T);
  const int n = static_cast<int>(eos - bos);
  if (n == 0) return;
  if (slot <= p.null_slot) {
    for (int i = tid; i < T * TILE_V; i += 128) {
      const int t = i / TILE_V, v = block_vbase + i % TILE_V;
      if (mode != 2 && t < n) write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, 0.f);
    }
    return;
  }
  const int64_t replay = meta_index<I32>(p.replay, row);
  assert(slot >= 0 && slot < p.state_slots && replay >= 0 && replay < p.replay_slots);
  const bool flush = p.flush.data &&
      (p.flush.dtype == I8
           ? static_cast<const int8_t*>(p.flush.data)[replay * p.flush.stride[0]] != 0
           : index(p.flush, replay) != 0);
  if ((mode == 1 && flush) || (mode == 2 && !flush)) return;
  const int64_t wp_raw = meta_index<I32>(p.wp, replay), base_raw = meta_index<I32>(p.base, replay);
  assert(wp_raw >= 0 && wp_raw <= p.capacity && p.capacity <= 16);
  const int wp = static_cast<int>(wp_raw);
  const int history = flush ? 0 : wp;
  const int base = physical_base(base_raw, p.capacity, p.flush.data != nullptr);
  assert(wp + n <= p.capacity);
  const int h = hv / (p.value_heads / p.heads);
  const bool meta_writer = (blockIdx.x == 0);
  const bool key_writer = meta_writer && (hv % (p.value_heads / p.heads) == 0);
  const LiteTensor& bias_source = p.processed_gates ? p.a : p.dt_bias;
  const LiteTensor& log_source = p.processed_gates ? p.a : p.A_log;

  // Phase 1 dynamic SMEM (~4.8 KiB at T=4); overwritten by Phase 2 tensor tiles.
  extern __shared__ float fp32_verify_mem[];
  float* qs = fp32_verify_mem;
  float* ks = qs + T * 128;
  float* kk = ks + T * 128;
  float* kq = kk + T * T;
  float* hist_k = kq + T * T;
  float* hist_q = hist_k + p.capacity * T;
  float* decay = hist_q + p.capacity * T;
  float* gates = decay + p.capacity;
  float* G = gates + T;
  float* beta = G + T;
  float* norms = beta + T;
  float* hdec = norms + 2 * T;

  for (int t = warp; t < T; t += 4) {
    float q_r[4] = {}, k_r[4] = {};
    float qnorm = 0.f, knorm = 0.f;
    if (t < n) {
      const int64_t q_off = (bos + t) * p.q.stride[0] + h * 128 + lane * 4;
      const int64_t k_off = (bos + t) * p.k.stride[0] + h * 128 + lane * 4;
      if (((reinterpret_cast<uintptr_t>(p.q.data) & 7) == 0) && ((p.q.stride[0] & 3) == 0)) {
        load_bf16x4(static_cast<const BF*>(p.q.data) + q_off, q_r);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) q_r[j] = read<BF>(p.q, q_off + j);
      }
      if (((reinterpret_cast<uintptr_t>(p.k.data) & 7) == 0) && ((p.k.stride[0] & 3) == 0)) {
        load_bf16x4(static_cast<const BF*>(p.k.data) + k_off, k_r);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) k_r[j] = read<BF>(p.k, k_off + j);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        qnorm = fmaf(q_r[j], q_r[j], qnorm);
        knorm = fmaf(k_r[j], k_r[j], knorm);
      }
    }
    qnorm = sum_warp(qnorm);
    knorm = sum_warp(knorm);
    float q_scale = 0.f, k_scale = 0.f;
    if (lane == 0) {
      norms[t] = 0.f;
      norms[T + t] = 0.f;
      gates[t] = 0.f;
      beta[t] = 0.f;
      if (t < n) {
        q_scale = p.scale * (1.f / norm_denominator(qnorm, p.norm_policy, p.epsilon));
        k_scale = 1.f / norm_denominator(knorm, p.norm_policy, p.epsilon);
        norms[t] = q_scale;
        norms[T + t] = k_scale;
        const float a = read_any(p.a, (bos + t) * p.a.stride[0] + hv);
        const float b = read_any(p.b, (bos + t) * p.b.stride[0] + hv);
        const float dt_bias = read_any(bias_source, p.processed_gates ? 0 : hv * bias_source.stride[0]);
        const float A_log = read_any(log_source, p.processed_gates ? 0 : hv * log_source.stride[0]);
        const float x = a + dt_bias;
        gates[t] = p.processed_gates ? a : -expf(A_log) * (x <= 20.f ? log1pf(expf(x)) : x);
        beta[t] = p.processed_gates ? b : 1.f / (1.f + expf(-b));
      }
    }
    q_scale = __shfl_sync(0xffffffffu, q_scale, 0);
    k_scale = __shfl_sync(0xffffffffu, k_scale, 0);
    BF key_hi[4], key_ex[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int x = lane * 4 + j;
      const float qv = t < n ? q_r[j] * q_scale : 0.f;
      const float kv = t < n ? k_r[j] * k_scale : 0.f;
      const float hi = rounded<BF>(kv);
      key_hi[j] = BF(hi);
      key_ex[j] = BF(rounded<BF>(kv - hi));
      qs[t * 128 + x] = operand(qv, p.tf32);
      ks[t * 128 + x] = operand(kv, p.tf32);
    }
    if (t < n && key_writer) {
      const int phys = (base + wp + t) & (p.capacity - 1);
      const int64_t off = (h * p.capacity + phys) * int64_t(128) + lane * 4;
      if (((reinterpret_cast<uintptr_t>(p.keys.data) & 7) == 0) && ((p.keys.stride[0] & 3) == 0)) {
        uint2 pack_hi;
        __builtin_memcpy(&pack_hi, key_hi, sizeof(pack_hi));
        *reinterpret_cast<uint2*>(static_cast<BF*>(p.keys.data) + replay * p.keys.stride[0] + off) = pack_hi;
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) write<BF>(p.keys, replay * p.keys.stride[0] + off + j, float(key_hi[j]));
      }
      if (p.residual) {
        if (((reinterpret_cast<uintptr_t>(p.rawk.data) & 7) == 0) && ((p.rawk.stride[0] & 3) == 0)) {
          uint2 pack_ex;
          __builtin_memcpy(&pack_ex, key_ex, sizeof(pack_ex));
          *reinterpret_cast<uint2*>(static_cast<BF*>(p.rawk.data) + replay * p.rawk.stride[0] + off) = pack_ex;
        } else {
          #pragma unroll
          for (int j = 0; j < 4; ++j) write<BF>(p.rawk, replay * p.rawk.stride[0] + off + j, float(key_ex[j]));
        }
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    if (lane == 0) {
      float prefix = 0.f;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < n) prefix += gates[t];
        G[t] = t < n ? prefix : 0.f;
      }
    }
    if (history > 0) {
      const float exp_total = history_decay(p.g, replay * p.g.stride[0] + hv * p.capacity,
                                            base, history, p.capacity, decay, lane);
      if (lane == 0) *hdec = exp_total;
    } else if (lane == 0) {
      *hdec = 1.f;
    }
  }
  __syncthreads();

  if (tid < T) {
    norms[tid] = tid < n ? expf(G[tid]) : 0.f;
    norms[T + tid] = tid < n ? norms[tid] * *hdec : 0.f;
  }
  for (int pair = warp; pair < T * T; pair += 4) {
    const int t = pair / T, j = pair % T;
    float a = 0.f, f = 0.f;
    if (t < n && j <= t) {
      #pragma unroll
      for (int x = lane; x < 128; x += 32) {
        const float kj = ks[j * 128 + x];
        if (j < t) a = fmaf(ks[t * 128 + x], kj, a);
        f = fmaf(kj, qs[t * 128 + x], f);
      }
    }
    a = sum_warp(a);
    f = sum_warp(f);
    if (lane == 0) {
      const float e = t < n && j <= t ? expf(G[t] - G[j]) : 0.f;
      kk[pair] = j < t ? beta[t] * e * a : 0.f;
      kq[pair] = e * f;
    }
  }
  if (history > 0) {
    for (int old = warp; old < history; old += 4) {
      const int phys = (base + old) & (p.capacity - 1);
      float key[4];
      load_bf16x4(static_cast<const BF*>(p.keys.data) + replay * p.keys.stride[0] +
                  (h * p.capacity + phys) * int64_t(128) + lane * 4, key);
      if (p.tf32) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) key[j] = operand(key[j], true);
      }
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        float a = 0.f, b = 0.f;
        if (t < n) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            a = fmaf(key[j], ks[t * 128 + lane * 4 + j], a);
            b = fmaf(key[j], qs[t * 128 + lane * 4 + j], b);
          }
        }
        a = sum_warp(a);
        b = sum_warp(b);
        if (lane == 0) {
          hist_k[old * T + t] = operand(a, p.tf32);
          hist_q[old * T + t] = operand(b, p.tf32);
        }
      }
    }
  }
  __syncthreads();

  float hk[T] = {}, hq[T] = {}, W[T] = {}, qe_arr[T] = {}, U[T] = {}, bias_arr[T] = {};
  if (history > 0) {
    #pragma unroll 4
    for (int old = 0; old < history; ++old) {
      const int phys = (base + old) & (p.capacity - 1);
      const float scaled = read<BF>(p.d, replay * p.d.stride[0] +
                                    (hv * p.capacity + phys) * int64_t(128) + tid) * decay[old];
      const float d = operand(scaled, p.tf32);
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < n) {
          hk[t] = fmaf(d, hist_k[old * T + t], hk[t]);
          hq[t] = fmaf(d, hist_q[old * T + t], hq[t]);
        }
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    float qe = 0.f, bias = 0.f;
    if (t < n) {
      const float v = read<BF>(p.v, (bos + t) * p.v.stride[0] + hv * 128 + tid);
      W[t] = ((beta[t] * norms[t]) * *hdec) * ks[t * 128 + tid];
      U[t] = beta[t] * fmaf(-norms[t], hk[t], v);
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j < t) {
          W[t] = fmaf(-kk[t * T + j], W[j], W[t]);
          U[t] = fmaf(-kk[t * T + j], U[j], U[t]);
        }
      }
      qe = norms[T + t] * qs[t * 128 + tid];
      bias = norms[t] * hq[t];
      #pragma unroll
      for (int j = 0; j < T; ++j) {
        if (j <= t) {
          qe = fmaf(-kq[t * T + j], W[j], qe);
          bias = fmaf(kq[t * T + j], U[j], bias);
        }
      }
    }
    qe_arr[t] = qe;
    bias_arr[t] = bias;
  }
  if (meta_writer && tid < n) {
    const int phys = (base + wp + tid) & (p.capacity - 1);
    write<float>(p.g, replay * p.g.stride[0] + hv * p.capacity + phys, gates[tid]);
  }
  __syncthreads();

  // Phase 2 dynamic SMEM: 8*128 float + 2*16*136 BF16 + 2*4*16*24 BF16 = 18,944 B.
  constexpr int KP = 136, SP = 24;
  float* res_buf = fp32_verify_mem;
  BF* vec_hi = reinterpret_cast<BF*>(res_buf + 8 * 128);
  BF* vec_lo = vec_hi + 16 * KP;
  BF* s_hi_base = vec_lo + 16 * KP;
  BF* s_lo_base = s_hi_base + 4 * 16 * SP;
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    BF whi, wlo, qhi, qlo;
    split_bf16_safe(W[t], whi, wlo);
    vec_hi[t * KP + tid] = whi;
    vec_lo[t * KP + tid] = wlo;
    split_bf16_safe(qe_arr[t], qhi, qlo);
    vec_hi[(4 + t) * KP + tid] = qhi;
    vec_lo[(4 + t) * KP + tid] = qlo;
    res_buf[t * 128 + tid] = U[t];
    res_buf[(4 + t) * 128 + tid] = bias_arr[t];
  }
  if constexpr (T < 4) {
    #pragma unroll
    for (int r = T; r < 4; ++r) {
      vec_hi[r * KP + tid] = BF(0.f);
      vec_lo[r * KP + tid] = BF(0.f);
    }
  }
  #pragma unroll
  for (int r = 4 + T; r < 16; ++r) {
    vec_hi[r * KP + tid] = BF(0.f);
    vec_lo[r * KP + tid] = BF(0.f);
  }
  __syncthreads();

  BF* const s_hi_warp = s_hi_base + warp * (16 * SP);
  BF* const s_lo_warp = s_lo_base + warp * (16 * SP);
  awmma::fragment<awmma::accumulator, 16, 16, 16, float> acc[V_PASSES];
  #pragma unroll
  for (int vp = 0; vp < V_PASSES; ++vp) awmma::fill_fragment(acc[vp], 0.f);

  const int sr = lane >> 2, sc4 = (lane & 3) * 4;
  const int64_t state_slot_off = slot * p.state.stride[0];
  float4 next_sv0 = __ldg(reinterpret_cast<const float4*>(
      static_cast<const float*>(p.state.data) + state_slot_off +
      (hv * int64_t(128) + block_vbase + warp * 16 + sr) * 128 + sc4));
  float4 next_sv1 = __ldg(reinterpret_cast<const float4*>(
      static_cast<const float*>(p.state.data) + state_slot_off +
      (hv * int64_t(128) + block_vbase + warp * 16 + sr + 8) * 128 + sc4));

  auto split_tf32_store = [&](int r, int c4, float4 sv) {
    // Truncate to TF32 and split via BF16 truncation so large finite values
    // (e.g. 0x1.ffcp127) cannot round to Inf and produce Inf - Inf = NaN.
    auto split_one = [](float x, BF& hi, BF& lo) {
      const uint32_t u = __float_as_uint(x);
      const bool fin = (u & 0x7f800000u) != 0x7f800000u;
      const float t = fin ? __uint_as_float(u & 0xffffe000u) : x;
      const float h = fin ? __uint_as_float(u & 0xffff0000u) : x;
      hi = BF(h);
      lo = BF(fin ? (t - h) : 0.f);
    };
    BF hi4[4], lo4[4];
    split_one(sv.x, hi4[0], lo4[0]);
    split_one(sv.y, hi4[1], lo4[1]);
    split_one(sv.z, hi4[2], lo4[2]);
    split_one(sv.w, hi4[3], lo4[3]);
    *reinterpret_cast<uint2*>(s_hi_warp + r * SP + c4) = *reinterpret_cast<const uint2*>(hi4);
    *reinterpret_cast<uint2*>(s_lo_warp + r * SP + c4) = *reinterpret_cast<const uint2*>(lo4);
  };

  #pragma unroll 1
  for (int k_blk = 0; k_blk < 128; k_blk += 16) {
    awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::col_major> b_hi, b_lo;
    awmma::load_matrix_sync(b_hi, vec_hi + k_blk, KP);
    awmma::load_matrix_sync(b_lo, vec_lo + k_blk, KP);
    #pragma unroll
    for (int vp = 0; vp < V_PASSES; ++vp) {
      const float4 cur0 = next_sv0, cur1 = next_sv1;
      if (vp + 1 < V_PASSES) {
        const int vn = block_vbase + (vp + 1) * 64 + warp * 16;
        next_sv0 = __ldg(reinterpret_cast<const float4*>(
            static_cast<const float*>(p.state.data) + state_slot_off +
            (hv * int64_t(128) + vn + sr) * 128 + k_blk + sc4));
        next_sv1 = __ldg(reinterpret_cast<const float4*>(
            static_cast<const float*>(p.state.data) + state_slot_off +
            (hv * int64_t(128) + vn + sr + 8) * 128 + k_blk + sc4));
      } else if (k_blk + 16 < 128) {
        const int vn = block_vbase + warp * 16;
        next_sv0 = __ldg(reinterpret_cast<const float4*>(
            static_cast<const float*>(p.state.data) + state_slot_off +
            (hv * int64_t(128) + vn + sr) * 128 + k_blk + 16 + sc4));
        next_sv1 = __ldg(reinterpret_cast<const float4*>(
            static_cast<const float*>(p.state.data) + state_slot_off +
            (hv * int64_t(128) + vn + sr + 8) * 128 + k_blk + 16 + sc4));
      }
      split_tf32_store(sr, sc4, cur0);
      split_tf32_store(sr + 8, sc4, cur1);
      __syncwarp();
      awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::row_major> a_hi;
      awmma::load_matrix_sync(a_hi, s_hi_warp, SP);
      awmma::mma_sync(acc[vp], a_hi, b_hi, acc[vp]);
      awmma::mma_sync(acc[vp], a_hi, b_lo, acc[vp]);
      awmma::fragment<awmma::matrix_a, 16, 16, 16, BF, awmma::row_major> a_lo;
      awmma::load_matrix_sync(a_lo, s_lo_warp, SP);
      awmma::mma_sync(acc[vp], a_lo, b_hi, acc[vp]);
      awmma::mma_sync(acc[vp], a_lo, b_lo, acc[vp]);
      __syncwarp();
    }
  }
  #pragma unroll
  for (int vp = 0; vp < V_PASSES; ++vp) {
    const int v_warp = block_vbase + vp * 64 + warp * 16;
    #pragma unroll
    for (int row_half = 0; row_half < 2; ++row_half) {
      const int v = v_warp + (lane >> 2) + row_half * 8;
      const bool is_out = (lane & 3) >= 2;
      const int t0 = (lane & 1) * 2;
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int t = t0 + e;
        if (t < n) {
          const float dot = acc[vp].x[2 * row_half + e];
          const int r = (is_out ? 4 : 0) + t;
          const float u_or_bias = res_buf[r * 128 + v];
          if (is_out) {
            write<BF>(p.out, (bos + t) * p.out.stride[0] + hv * 128 + v, u_or_bias + dot);
          } else {
            const float update = u_or_bias - dot;
            const float hi = rounded<BF>(update);
            const int phys = (base + wp + t) & (p.capacity - 1);
            const int64_t off = (hv * p.capacity + phys) * int64_t(128) + v;
            write<BF>(p.d, replay * p.d.stride[0] + off, hi);
            if (p.residual)
              write<BF>(p.rawv, replay * p.rawv.stride[0] + off, update - hi);
          }
        }
      }
    }
  }
#endif
}

inline bool can_use_fused_verify_890p(const Verify& v) {
  if (v.mode < 0 || v.mode > 2 || v.key_dim != 128 || v.value_dim != 128 ||
      v.batch <= 0 || v.batch > 65535 || v.value_heads <= 0 || v.value_heads > 65535 ||
      v.capacity <= 0 || v.capacity > 16 || (v.capacity & (v.capacity - 1)) != 0 ||
      v.q.dtype != BF16 || v.d.dtype != BF16 || v.state.dtype != F32 ||
      !v.tf32 || v.exact || (v.max_steps != 3 && v.max_steps != 4))
    return false;
  if ((reinterpret_cast<uintptr_t>(v.state.data) & 15) != 0 || v.state.stride[0] % 4 != 0 ||
      (reinterpret_cast<uintptr_t>(v.keys.data) & 7) != 0 || v.keys.stride[0] % 4 != 0)
    return false;
  return int64_t(v.batch) * v.value_heads >= 96;
}

inline bool launch_project_verify(const Verify& v, hggcStream_t stream, bool is_890p = false) {
  if (is_890p && can_use_fused_verify_890p(v)) {
    const VerifyLite p = verify_lite(v);
    const bool i32 = p.slots.dtype == I32 && p.replay.dtype == I32 && p.wp.dtype == I32 &&
                     p.base.dtype == I32 && (!p.starts.data || p.starts.dtype == I32);
    const int64_t head_work = int64_t(p.batch) * p.value_heads;
    const bool two_tiles = head_work <= 192;
    const size_t fused_shared = sizeof(float) * (8 * 128) + sizeof(BF) * (2 * 16 * 136 + 2 * 4 * 16 * 24);
    const dim3 fgrid(two_tiles ? 2 : 1, p.batch, p.value_heads);
    auto launch_t = [&](auto steps_tag) {
      constexpr int T = decltype(steps_tag)::value;
      if (i32) {
        if (two_tiles) verify_tensor_fp32_kernel<T, true, 2><<<fgrid, 128, fused_shared, stream>>>(p, v.mode);
        else verify_tensor_fp32_kernel<T, true, 1><<<fgrid, 128, fused_shared, stream>>>(p, v.mode);
      } else {
        if (two_tiles) verify_tensor_fp32_kernel<T, false, 2><<<fgrid, 128, fused_shared, stream>>>(p, v.mode);
        else verify_tensor_fp32_kernel<T, false, 1><<<fgrid, 128, fused_shared, stream>>>(p, v.mode);
      }
    };
    if (v.max_steps == 3) launch_t(std::integral_constant<int, 3>{});
    else launch_t(std::integral_constant<int, 4>{});
    return true;
  }
  if (!v.workspace) return false;
  assert(v.mode >= 0 && v.mode <= 2 && v.key_dim == 128 && v.value_dim == 128 &&
         v.capacity > 0 && v.capacity <= 32 && (v.capacity & (v.capacity - 1)) == 0 &&
         v.q.dtype == BF16 && (v.state.dtype == F32 || v.state.dtype == BF16) && v.d.dtype == BF16);
  // Unaligned state rows or workspace use the single-kernel path instead.
  if ((reinterpret_cast<uintptr_t>(v.state.data) & 15) != 0 || v.state.stride[0] % (v.state.dtype == F32 ? 4 : 8) != 0 ||
      (reinterpret_cast<uintptr_t>(v.keys.data) & 7) != 0 || v.keys.stride[0] % 4 != 0 ||
      (reinterpret_cast<uintptr_t>(v.workspace) & 15) != 0)
    return false;
  const VerifyLite p = verify_lite(v);
  switch (p.max_steps) {
    case 1:
      if (v.state.dtype == F32) launch_project_verify_steps<1, true>(p, stream, false, v.mode, is_890p);
      else launch_project_verify_steps<1, false>(p, stream, false, v.mode, is_890p);
      break;
    case 2:
      if (v.state.dtype == F32) launch_project_verify_steps<2, true>(p, stream, false, v.mode, is_890p);
      else launch_project_verify_steps<2, false>(p, stream, false, v.mode, is_890p);
      break;
    case 3:
      if (v.state.dtype == F32) launch_project_verify_steps<3, true>(p, stream, false, v.mode, is_890p);
      else launch_project_verify_steps<3, false>(p, stream, false, v.mode, is_890p);
      break;
    case 4:
      if (v.state.dtype == F32) launch_project_verify_steps<4, true>(p, stream, v.legacy_dot_precision, v.mode, is_890p);
      else launch_project_verify_steps<4, false>(p, stream, v.legacy_dot_precision, v.mode, is_890p);
      break;
    case 6:
      if (v.state.dtype == F32) launch_project_verify_steps<6, true>(p, stream, false, v.mode, is_890p);
      else launch_project_verify_steps<6, false>(p, stream, false, v.mode, is_890p);
      break;
    case 8:
      if (v.state.dtype == F32) launch_project_verify_steps<8, true>(p, stream, false, v.mode, is_890p);
      else launch_project_verify_steps<8, false>(p, stream, false, v.mode, is_890p);
      break;
    default: throw std::invalid_argument("GDN replay project supports max_steps 1, 2, 3, 4, 6 or 8");
  }
  return true;
}
