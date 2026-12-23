#include <cstddef>
#include <cstdlib>
// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// Compiled by the normal FlashQLA extension; no separate library or ABI.
#include "pla_sdk_builtins.h"
#define FLASHQLA_FOLDED_DEFINITIONS_ONLY 1
#define FLASHQLA_FWD_NAMESPACE flashqla_folded
#include "fused_fwd_cute.cu"
#undef FLASHQLA_FOLDED_DEFINITIONS_ONLY
#undef FLASHQLA_FWD_NAMESPACE

#define FLASHQLA_CORRECT_KERNEL_ONLY
#define FLASHQLA_CORRECT_NAMESPACE flashqla_folded_correction
#include "correct_h0_cute.cu"
#undef FLASHQLA_CORRECT_NAMESPACE
#undef FLASHQLA_CORRECT_KERNEL_ONLY

#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace flashqla_folded {
constexpr int FoldedAElements = FF_CS * (FF_DK + FF_CS);
constexpr int FoldedTsmPad = 1024;

// Private folded forward: dead intermediates are absent and V holds Groups halves.
// 1 KiB stagger places K/V/Q/A in distinct 4-group TSM slices (Groups 0/1/2/3)
// while keeping TOTAL <= 65536 B (4 blocks/CU).
template <int Groups = 1>
struct FoldedForwardSmemLayout {
  static constexpr int K = 0;
  static constexpr int V = K + FF_NBUF * FF_KELEMS * 2 + FoldedTsmPad;
  static constexpr int Q = V + FF_NBUF * FF_CS * 64 * Groups * 2 + FoldedTsmPad;
  static constexpr int A = Q + FF_NBUF * FF_KELEMS * 2 + FoldedTsmPad;
  static constexpr int G = A + FF_NBUF * FoldedAElements * 2;
  static constexpr int TOTAL = G + FF_NBUF * FF_CS * 4;
  static constexpr int KT=0,AGSWZ=0,HSTMT=0,WSWZ=0,VDSWZ=0,GVDSWZ=0;
  static constexpr int PG=0,B=0,GEXP=0,GREV=0,GLOG=0;
};
static_assert(FoldedForwardSmemLayout<1>::TOTAL == 64768);
static_assert(FoldedForwardSmemLayout<2>::TOTAL == 72960);

// State preparation consumes K, V, R and decay only. In particular it never
// publishes Q or the output coefficient M, and needs no shared accumulators.
// 1 KiB stagger places K/V/A in TSM Groups 0/1/2 while keeping TOTAL <= 43520 B (6 blocks/CU).
template <int Groups>
struct FoldedStateSmemLayout {
  static constexpr int K = 0;
  static constexpr int V = K + FF_NBUF * FF_KELEMS * 2 + FoldedTsmPad;
  static constexpr int A = V + FF_NBUF * FF_CS * 64 * Groups * 2 + FoldedTsmPad;
  static constexpr int G = A + FF_NBUF * FF_CS * FF_DK * 2;
  static constexpr int TOTAL = G + FF_NBUF * FF_CS * 4;
  static constexpr int Q = 0, KT = 0, AGSWZ = 0, HSTMT = 0, WSWZ = 0;
  static constexpr int VDSWZ = 0, GVDSWZ = 0, PG = 0, B = 0;
  static constexpr int GEXP = 0, GREV = 0, GLOG = 0;
};
static_assert(FoldedStateSmemLayout<1>::TOTAL == 43264);
static_assert(FoldedStateSmemLayout<2>::TOTAL == 51456);

// The folded path can use a coalesced scan and BF16 gate rounding. The
// generic path keeps its original scan in chunk_cumsum_cute.cu.
__device__ __forceinline__ float folded_gate_warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return __shfl_sync(0xffffffff, value, 0);
}

template <int H, int Hg, int FixedQKStride, int FixedGateStride, bool PackedQK>
__global__ void folded_gated_scan(
    const __ppu_bfloat16* __restrict__ a,
    const __ppu_bfloat16* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    float* __restrict__ g_cum, float* __restrict__ beta,
    const __ppu_bfloat16* __restrict__ q,
    const __ppu_bfloat16* __restrict__ k,
    __ppu_bfloat16* __restrict__ q_norm, __ppu_bfloat16* __restrict__ k_norm,
    int num_chunks, int T, int64_t stride_a_runtime, int64_t stride_b_runtime,
    int64_t stride_q_runtime, int64_t stride_k_runtime, float eps) {
  using Element = __ppu_bfloat16;
  constexpr int CS = 32;
  constexpr int D = 128;
  constexpr int QK_PER_BLOCK = 16;
  const int64_t stride_a = FixedGateStride ? FixedGateStride : stride_a_runtime;
  const int64_t stride_b = FixedGateStride ? FixedGateStride : stride_b_runtime;
  const int64_t stride_q = FixedQKStride ? FixedQKStride : stride_q_runtime;
  const int64_t stride_k = FixedQKStride ? FixedQKStride : stride_k_runtime;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  // Q/K normalization keeps the same one-warp-per-row ownership and exact
  // bf16/fp16 rounding point as the materialized-gate path.
  int qk_idx = blockIdx.x * QK_PER_BLOCK + warp * 2;
  for (int item = 0; item < 2; ++item, ++qk_idx) {
    if (qk_idx < T * Hg) {
      const int token = qk_idx / Hg;
      const int head = qk_idx - token * Hg;
      const int64_t q_base = (int64_t)token * stride_q + head * D;
      const int64_t k_base = (int64_t)token * stride_k + head * D;
      const int64_t out_base = (int64_t)qk_idx * D;
      if constexpr (PackedQK) {
        using Pair = __ppu_bfloat162;
        const Pair* qp = reinterpret_cast<const Pair*>(q + q_base);
        const Pair* kp = reinterpret_cast<const Pair*>(k + k_base);
        Pair* qo = reinterpret_cast<Pair*>(q_norm + out_base);
        Pair* ko = reinterpret_cast<Pair*>(k_norm + out_base);
        float q_values[D / 32], k_values[D / 32];
        float q_sq = 0.f, k_sq = 0.f;
#pragma unroll
        for (int pair = lane; pair < D / 2; pair += 32) {
          const float2 qv = PLA_BF1622FLOAT2(qp[pair]);
          const float2 kv = PLA_BF1622FLOAT2(kp[pair]);
          const int i = (pair / 32) * 2;
          q_values[i] = qv.x;
          q_values[i + 1] = qv.y;
          k_values[i] = kv.x;
          k_values[i + 1] = kv.y;
          q_sq += qv.x * qv.x + qv.y * qv.y;
          k_sq += kv.x * kv.x + kv.y * kv.y;
        }
        const float qi = rsqrtf(folded_gate_warp_sum(q_sq) + eps);
        const float ki = rsqrtf(folded_gate_warp_sum(k_sq) + eps);
#pragma unroll
        for (int pair = lane; pair < D / 2; pair += 32) {
          const int i = (pair / 32) * 2;
          qo[pair] = PLA_FLOAT22BF162_RN(make_float2(q_values[i] * qi, q_values[i + 1] * qi));
          ko[pair] = PLA_FLOAT22BF162_RN(make_float2(k_values[i] * ki, k_values[i + 1] * ki));
        }
      } else {
        float q_sq = 0.0f;
        float k_sq = 0.0f;
#pragma unroll
        for (int d = lane; d < D; d += 32) {
          float qv = PLA_BF162FLOAT(q[q_base + d]);
          float kv = PLA_BF162FLOAT(k[k_base + d]);
          q_sq += qv * qv;
          k_sq += kv * kv;
        }
        float q_inv = rsqrtf(folded_gate_warp_sum(q_sq) + eps);
        float k_inv = rsqrtf(folded_gate_warp_sum(k_sq) + eps);
#pragma unroll
        for (int d = lane; d < D; d += 32) {
          q_norm[out_base + d] = PLA_FLOAT2BF16_RN(PLA_BF162FLOAT(q[q_base + d]) * q_inv);
          k_norm[out_base + d] = PLA_FLOAT2BF16_RN(PLA_BF162FLOAT(k[k_base + d]) * k_inv);
        }
      }
    }
  }

  // Each warp owns four tokens; lanes own contiguous heads. Global gate
  // loads/stores stay contiguous while eight warp totals provide carry.
  __shared__ float totals[8 * 32];
  if ((int)blockIdx.x < num_chunks) {
    const int chunk_id = blockIdx.x;
    const int seq = chunk_indices[chunk_id * 2];
    const int local_chunk = chunk_indices[chunk_id * 2 + 1];
    const int begin = cu_seqlens[seq] + local_chunk * CS;
    const int end = min(begin + CS, cu_seqlens[seq + 1]);
    const int head = lane;
    float negative_scale = 0.0f, bias = 0.0f;
    if (head < H) {
      negative_scale = -expf(A_log[head]);
      bias = dt_bias[head];
    }
    float prefixes[4], betas[4];
    float local = 0.0f;
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int token = begin + warp * 4 + item;
      float gate = 0.0f, beta_value = 0.0f;
      if (head < H && token < end) {
        const float x = PLA_BF162FLOAT(a[(int64_t)token * stride_a + head]) + bias;
        const float softplus = x <= 20.0f ? log1pf(expf(x)) : x;
        gate = negative_scale * softplus;
        const float raw_beta = PLA_BF162FLOAT(b[(int64_t)token * stride_b + head]);
        beta_value = PLA_BF162FLOAT(PLA_FLOAT2BF16_RN(1.0f / (1.0f + expf(-raw_beta))));
      }
      local += gate;
      prefixes[item] = local;
      betas[item] = beta_value;
    }
    if (head < H)
      totals[warp * 32 + head] = local;
    __syncthreads();
    if (head < H) {
      float carry = 0.0f;
#pragma unroll
      for (int previous = 0; previous < 8; ++previous)
        if (previous < warp)
          carry += totals[previous * 32 + head];
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const int token = begin + warp * 4 + item;
        if (token < end) {
          const int64_t offset = (int64_t)token * H + head;
          g_cum[offset] = carry + prefixes[item];
          beta[offset] = betas[item];
        }
      }
    }
  }
}

} // namespace flashqla_folded

#if defined(FLASHQLA_ARCH_150)
namespace flashqla_folded {
using FoldE = __ppu_bfloat16;

// A channel-major R chunk is packed [DK,actual], including partial chunks.
template <typename Element>
__device__ __forceinline__ void ff_aiu_load_channel_major_r(
    Element* dst,const Element* src,int actual) {
#if defined(FLASHQLA_ARCH_150)
  using Load=flashqla::PpuAiuLoad<32*32*16,
      typename fq::ElementTraits<Element>::CuteType,false,32,32,true>;
  cute::AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t*>(src),128,actual,actual);
  CUTE_UNROLL
  for(int cube=0;cube<4;++cube) {
    uint32_t address=static_cast<uint32_t>(__cvta_generic_to_shared(dst+cube*1024));
    Load::copy(reinterpret_cast<void*>(static_cast<uintptr_t>(address)),
        reinterpret_cast<const void*>(src),desc,0,cube*32);
  }
#endif
}

// Swizzled AIU write for V [rows, Width] -> (Width/32) contiguous 32x32 cubes.
template <typename Element, int Width>
__device__ __forceinline__ void ff_aiu_swzl_write_v_cs32(
    Element* smem, const Element* gmem, int64_t row_stride_elems, int rows) {
#if defined(FLASHQLA_ARCH_150)
  using AiuWriteCube = flashqla::PpuAiuLoad<
      32 * 32 * 16, typename fq::ElementTraits<Element>::CuteType, /*Trans=*/false,
      /*CUBE_H=*/32, /*CUBE_W=*/32, /*Swzl=*/true>;
  cute::AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t*>(gmem), /*h=*/rows, /*w=*/Width,
            /*stride_w=*/static_cast<int>(row_stride_elems));
  CUTE_UNROLL
  for (int cube = 0; cube < Width / 32; ++cube) {
    uint32_t dst_shared = static_cast<uint32_t>(
        __cvta_generic_to_shared(smem + cube * 32 * 32));
    AiuWriteCube::copy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst_shared)),
                       reinterpret_cast<const void*>(gmem), desc,
                       /*coord_w=*/cube * 32, /*coord_h=*/0);
  }
#else
  (void)smem; (void)gmem; (void)row_stride_elems; (void)rows;
#endif
}

// Fast tc02 register-direct O^T [DV16, CS32] -> row-major [CS32, DV16] store:
// Uses __byte_perm for 1-op halfword repack and hoists full-chunk (actual==32)
// check out of per-row SIMT masks.
template <typename Element, typename TC>
__device__ __forceinline__ void folded_store_ot_direct(
    TC const& o_acc, Element* out, int64_t out_row_stride,
    int dv_base, int tidx, int actual) {
  const int lane = tidx & 31;
  const int warp = tidx >> 5;
  const int cs8 = lane >> 2;
  const int dv_pair = (lane & 3) * 2;
  const int src_lane0 = ((lane & 3) << 3) + (lane >> 3);
  const int src_lane1 = src_lane0 | 4;
  const uint32_t perm_sel = (lane & 4) ? 0x7632u : 0x5410u;
  cute::Tensor rO = cute::recast<float>(o_acc);

  Element* row0_ptr = out + (int64_t)cs8 * out_row_stride + (dv_base + warp * 16 + dv_pair);
  Element* row1_ptr = row0_ptr + (int64_t)8 * out_row_stride;

  CUTE_UNROLL
  for (int n = 0; n < 2; ++n) {
    uint32_t b_regs[4];
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const __ppu_bfloat162 p = PLA_FLOATS2BF162_RN(rO(2 * i, 0, n), rO(2 * i + 1, 0, n));
      const uint32_t c_reg = *reinterpret_cast<const uint32_t*>(&p);
      const uint32_t s0 = __shfl_sync(0xffffffffu, c_reg, src_lane0);
      const uint32_t s1 = __shfl_sync(0xffffffffu, c_reg, src_lane1);
      b_regs[i] = __byte_perm(s0, s1, perm_sel);
    }
    Element* p0 = row0_ptr + (int64_t)(n * 16) * out_row_stride;
    Element* p1 = row1_ptr + (int64_t)(n * 16) * out_row_stride;
    if (actual == FF_CS) {
      *reinterpret_cast<uint32_t*>(p0) = b_regs[0];
      *reinterpret_cast<uint32_t*>(p0 + 8) = b_regs[1];
      *reinterpret_cast<uint32_t*>(p1) = b_regs[2];
      *reinterpret_cast<uint32_t*>(p1 + 8) = b_regs[3];
    } else {
      const int cs0 = n * 16 + cs8;
      if (cs0 < actual) {
        *reinterpret_cast<uint32_t*>(p0) = b_regs[0];
        *reinterpret_cast<uint32_t*>(p0 + 8) = b_regs[1];
      }
      if (cs0 + 8 < actual) {
        *reinterpret_cast<uint32_t*>(p1) = b_regs[2];
        *reinterpret_cast<uint32_t*>(p1 + 8) = b_regs[3];
      }
    }
  }
}

// The first half of each coefficient tile is channel-major R. Output
// kernels also load M, while the transition kernel consumes R alone.
template <typename Element, bool StateOnly, int Width>
__device__ __forceinline__ void folded_load_tail(
    Element* Kd, Element* Vd, Element* Qd, Element* Ad, float* gd,
    const Element* q, const Element* k, const Element* v, const Element* a,
    const float* g, const float* beta, int Hg, int kv_head, int head,
    int64_t v_stride, int tokens, int v_offset, int start, int actual,
    bool zero_v) {
  const int64_t coeff_row = (int64_t)head * tokens + start;
  const int64_t qk_row = ((int64_t)start * Hg + kv_head) * FF_DK;
  if constexpr (!StateOnly)
    ff_aiu_swzl_write_kq_cs32<Element>(Qd, q + qk_row, Hg * FF_DK, actual);
  ff_aiu_swzl_write_kq_cs32<Element>(Kd, k + qk_row, Hg * FF_DK, actual);
  ff_aiu_load_2d_b16(reinterpret_cast<Element*>(gd), g + coeff_row,
                     2, actual, 4);
  if (!zero_v)
    ff_aiu_swzl_write_v_cs32<Element, Width>(
        Vd, v + (int64_t)start * v_stride + head * FF_DV + v_offset,
        v_stride, actual);
  ff_aiu_load_channel_major_r(Ad, a + coeff_row * FF_DK, actual);
  if constexpr (!StateOnly)
    ff_aiu_load_2d_b16(Ad + FF_CS * FF_DK,
                       reinterpret_cast<const Element*>(beta) + coeff_row * FF_CS,
                       FF_CS, actual, FF_CS * 2, FF_CS);
  ff_aiu_commit();
}

template <typename Element, int Hg, int Groups, bool StateOnly>
__device__ __forceinline__ void folded_preload_chunks(
    int n_chunks, int start, int first_slot, int seq_end, int warp, int lane,
    Element* Q_all, Element* K_all, Element* V_all, Element* A_all, float* g_all,
    const Element* q, const Element* k, const Element* v, const Element* a,
    const float* g, const float* beta, int kv_head, int head, int64_t v_stride,
    bool zero_v, int tokens, int v_offset) {
  constexpr int Width = 64 * Groups;
  constexpr int AElements = StateOnly ? FF_CS * FF_DK : FoldedAElements;
  for (int i = 0; i < n_chunks; ++i) {
    const int s = start + i * FF_CS;
    if (min(FF_CS, seq_end - s) < FF_CS) return;
    const int slot = (first_slot + i) % FF_NBUF;
    const int64_t coeff_row = (int64_t)head * tokens + s;
    const int64_t qk_row = ((int64_t)s * Hg + kv_head) * FF_DK;
    if constexpr (Groups == 1) {
      if (lane == 0) {
        if (warp == 0) {
          if constexpr (!StateOnly) {
            ff_aiu_swzl_write_kq_cs32<Element>(
                Q_all + slot * FF_KELEMS, q + qk_row, Hg * FF_DK, FF_CS);
          } else if (!zero_v) {
            ff_aiu_swzl_write_v_cs32<Element, Width>(
                V_all + slot * FF_CS * Width,
                v + (int64_t)s * v_stride + head * FF_DV + v_offset,
                v_stride, FF_CS);
          }
        } else if (warp == 1) {
          ff_aiu_swzl_write_kq_cs32<Element>(
              K_all + slot * FF_KELEMS, k + qk_row, Hg * FF_DK, FF_CS);
        } else if (warp == 2) {
          ff_aiu_load_channel_major_r(A_all + slot * AElements,
                                      a + coeff_row * FF_DK, FF_CS);
        } else {
          if constexpr (!StateOnly) {
            if (!zero_v)
              ff_aiu_swzl_write_v_cs32<Element, Width>(
                  V_all + slot * FF_CS * Width,
                  v + (int64_t)s * v_stride + head * FF_DV + v_offset,
                  v_stride, FF_CS);
            ff_aiu_load_2d_b16(A_all + slot * AElements + FF_CS * FF_DK,
                               reinterpret_cast<const Element*>(beta) + coeff_row * FF_CS,
                               FF_CS, FF_CS, FF_CS * 2);
          }
          ff_aiu_load_2d_b16(reinterpret_cast<Element*>(g_all + slot * FF_CS),
                             g + coeff_row, 2, FF_CS, 4);
        }
      }
    } else {
      constexpr int k_warp = 4, v_warp = 1, a_warp = 5, m_warp = 6, g_warp = 2;
      if (lane == 0) {
        if (!StateOnly && warp == 0)
          ff_aiu_swzl_write_kq_cs32<Element>(
              Q_all + slot * FF_KELEMS, q + qk_row, Hg * FF_DK, FF_CS);
        else if (warp == k_warp)
          ff_aiu_swzl_write_kq_cs32<Element>(
              K_all + slot * FF_KELEMS, k + qk_row, Hg * FF_DK, FF_CS);
        else if (!zero_v && warp == v_warp)
          ff_aiu_swzl_write_v_cs32<Element, Width>(
              V_all + slot * FF_CS * Width,
              v + (int64_t)s * v_stride + head * FF_DV + v_offset,
              v_stride, FF_CS);
        else if (warp == a_warp)
          ff_aiu_load_channel_major_r(A_all + slot * AElements,
                                      a + coeff_row * FF_DK, FF_CS);
        else if (!StateOnly && warp == m_warp)
          ff_aiu_load_2d_b16(A_all + slot * AElements + FF_CS * FF_DK,
                             reinterpret_cast<const Element*>(beta) + coeff_row * FF_CS,
                             FF_CS, FF_CS, FF_CS * 2);
        else if (warp == g_warp)
          ff_aiu_load_2d_b16(reinterpret_cast<Element*>(g_all + slot * FF_CS),
                             g + coeff_row, 2, FF_CS, 4);
      }
    }
    ff_aiu_commit();
  }
}

template <int H, int Groups, bool Prepare>
struct FoldedGeometry {
  using Smem = std::conditional_t<Prepare, FoldedStateSmemLayout<Groups>,
                                  FoldedForwardSmemLayout<Groups>>;
  static constexpr int VPitch = Groups * 64;
  static constexpr int AElements = Prepare ? FF_CS * FF_DK : FoldedAElements;
  static constexpr bool PrefetchAfterDrain = true;

  __device__ __forceinline__ static int dv_base(int prepare_task, int gid) {
    if constexpr (Prepare)
      return (prepare_task % (2 / Groups) + gid) * 64;
    if constexpr (Groups == 2)
      return gid * 64;
    return (int(blockIdx.x) & 1) * 64;
  }

  __device__ __forceinline__ static int v_base(int gid) {
    return Groups == 2 ? gid * 64 : 0;
  }
};

__device__ __forceinline__ int folded_prepare_start(
    int start, int end, int requested, bool transition) {
  const int total = (end - start + FF_CS - 1) / FF_CS;
  const int chunks = min(max(requested, 0), total);
  if (transition && !(chunks > 0 && chunks == total)) return -1;
  return min(end, start + (total - chunks) * FF_CS);
}

template <typename Tensor, typename Coordinates>
__device__ __forceinline__ void folded_seed_state(
    Tensor& state, const Coordinates& coordinates, int dv_base, const float* seed,
    bool seed_k_last = true) {
  CUTE_UNROLL
  for (int m = 0; m < cute::size<1>(coordinates); ++m) {
    CUTE_UNROLL
    for (int n = 0; n < cute::size<2>(coordinates); ++n) {
      CUTE_UNROLL
      for (int vv = 0; vv < cute::size<0>(coordinates); ++vv) {
        const auto coord = coordinates(vv, m, n);
        const int dv = dv_base + cute::get<0>(coord);
        const int dk = cute::get<1>(coord);
        state(vv, m, n) = seed_k_last ? seed[dv * FF_DK + dk] : seed[dk * FF_DV + dv];
      }
    }
  }
}

template <typename Tensor, typename Coordinates>
__device__ __forceinline__ void folded_transition_state(
    Tensor& state, const Coordinates& coordinates, int dv_base) {
  CUTE_UNROLL
  for (int m = 0; m < cute::size<1>(coordinates); ++m) {
    CUTE_UNROLL
    for (int n = 0; n < cute::size<2>(coordinates); ++n) {
      CUTE_UNROLL
      for (int vv = 0; vv < cute::size<0>(coordinates); ++vv) {
        const auto coord = coordinates(vv, m, n);
        state(vv, m, n) =
            cute::get<1>(coord) == dv_base + cute::get<0>(coord) ? 1.0f : 0.0f;
      }
    }
  }
}

template <typename StateElement>
__device__ __forceinline__ void folded_store_prepared(
    StateElement* output, float* seed, int64_t pool_base, int local, float value) {
  if (seed != nullptr)
    seed[local] = value;
  else
    fq::state_from_f32(output[pool_base + local], value);
}

__device__ __forceinline__ void folded_pad_gates(float* gates, int actual, int tx) {
  if (actual < FF_CS) {
    if (tx < FF_CS && tx >= actual) gates[tx] = gates[actual - 1];
    __syncthreads();
  }
}

template <typename Element, bool Prepare>
__device__ __forceinline__ float folded_residual(
    const Element* values, int index, float gate, float u, bool transition) {
  float residual = fq::element_to_float<Element>(values[index]) - gate * u;
  if constexpr (Prepare) {
    if (transition) residual = -gate * u;
  }
  return residual;
}

template <typename Element, bool Prepare, typename State, typename Output>
__device__ __forceinline__ void folded_update(
    const uint32_t lhs[FF_CS / 16][1][4], const Element* coefficients,
    int lane, int group, State& state, Output& output) {
  if (((lane / 32 + group) & 1) != 0)
    ff_gemm_regA_ktB_m4_acc<Element, State, true, false>(lhs, coefficients, lane, state);
  else
    ff_gemm_regA_ktB_m4_acc<Element, State, false, false>(lhs, coefficients, lane, state);
  if constexpr (!Prepare)
    ff_gemm_regA_swzlB_m4<FF_CS, FF_CS, Element>(
        lhs, coefficients + FF_CS * FF_DK, lane, output, /*clear_acc=*/false);
}

__device__ __forceinline__ int64_t folded_m_offset(int begin, int head, int col,
                                                   int tokens, int heads) {
  return (int64_t)tokens * heads * 128 + ((int64_t)head * tokens + begin) * 32 +
         col;
}
__device__ __forceinline__ int64_t folded_g_offset(int begin, int head,
                                                   int tokens, int heads) {
  return (int64_t)tokens * heads * 160 + ((int64_t)head * tokens + begin) * 2;
}

template <int Groups, int StaticH = 0, int StaticHg = 0>
__global__ void __launch_bounds__(128 * Groups, 2)
gdn_folded_grouped_kernel_gen(
    const FoldE *q, const FoldE *k, const FoldE *a,
    const float *beta, const float *g, FoldE *coefficients,
    const int *cu, const int *chunks,
    int count, int tokens, float scale, int heads, int qk_heads) {
  constexpr int C = 32, D = 128;
  const int H = StaticH ? StaticH : heads;
  const int Hg = StaticHg ? StaticHg : qk_heads;
  const int ratio = H / Hg;
  const int tiles = ratio / Groups;
  const int tasks_per_chunk = Hg * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count)
    return;
  const int rem = task - chunk * tasks_per_chunk;
  const int key_head = rem / tiles;
  const int tile_idx = rem - key_head * tiles;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int begin = cu[seq] + ci * C;
  const int actual = min(C, cu[seq + 1] - begin);
  if (actual <= 0)
    return;
  const int group = threadIdx.x / 128;
  const int tid = threadIdx.x % 128;
  const int head = key_head * ratio + tile_idx * Groups + group;
  __shared__ __align__(16) FoldE kb[C * D], qb[C * D], ab[Groups * C * C],
      ag[Groups * C * C], pg[Groups * C * C];
  __shared__ float qk[C * C], gates[Groups * C], bets[Groups * C],
      reverse[Groups * C];
  FoldE *ai = ab + group * C * C;
  FoldE *agi = ag + group * C * C;
  FoldE *pgi = pg + group * C * C;
  float *gs = gates + group * C;
  float *bs = bets + group * C;
  float *rs = reverse + group * C;
  if (threadIdx.x == 0) {
    flashqla_folded::ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * Hg * D + key_head * D, Hg * D, actual);
    flashqla_folded::ff_aiu_swzl_write_kq_cs32<FoldE>(
        qb, q + (int64_t)begin * Hg * D + key_head * D, Hg * D, actual);
  }
  if (tid == 0)
    flashqla_folded::ff_aiu_load_2d_b16(
        ai, a + (int64_t)begin * H * C + head * C, C, actual, H * C * 2, C);
  flashqla_folded::ff_aiu_commit();
  if (tid < C) {
    gs[tid] = tid < actual ? g[(int64_t)(begin + tid) * H + head] : 0.0f;
    bs[tid] = tid < actual ? beta[(int64_t)(begin + tid) * H + head] : 0.0f;
  }
  flashqla_folded::ff_aiu_wait_group<0>();
  __syncthreads();
  using Mma = flashqla::TiledMmaM32T<FoldE>;
  Mma mma;
  auto thr = mma.get_thread_slice(tid);
  if (group == 0) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
        qb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, qk, C, C, C, tid);
  }
  __syncthreads();
  if (tid < C)
    rs[tid] = exp2f((gs[actual - 1] - gs[tid]) * flashqla_folded::FF_LOG2E);
  CUTE_UNROLL
  for (int step = 0; step < C * C / 128; ++step) {
    const int z = tid + step * 128;
    const int row = z / C, col = z % C;
    float av = 0.0f, pv = 0.0f;
    if (row >= col && row < actual && col < actual) {
      const float r = exp2f((gs[row] - gs[col]) * flashqla_folded::FF_LOG2E);
      av = flashqla::element_to_float<FoldE>(ai[z]) * r * bs[col];
      pv = scale * r * qk[z];
    }
    auto ag_native = flashqla::make_smem_swzA_cs32<C, C>(agi);
    auto pg_native = flashqla::make_smem_swzA_cs32<C, C>(pgi);
    ag_native(col, row) = typename flashqla::ElementTraits<FoldE>::CuteType(av);
    pg_native(row, col) = typename flashqla::ElementTraits<FoldE>::CuteType(pv);
  }
  __syncthreads();
  {
    constexpr int QuarterD = D / 4;
    auto sa = flashqla::make_smem_tensor_h<C, C>(ai);
    auto sat = flashqla::transpose_tensor(sa);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<QuarterD>{}, cute::Int<C>{})));
    auto acc = flashqla::make_acc<QuarterD, C, Mma, FoldE>(tid);
    const int64_t base = ((int64_t)head * tokens + begin) * D;
    #pragma unroll 1
    for (int q_idx = 0; q_idx < 4; ++q_idx) {
      cute::clear(acc);
      flashqla::flashqla_gemm_ss_swzlA_trans_acc_m32<QuarterD, C, decltype(sat),
                                                     decltype(acc), FoldE>(
          kb + q_idx * (QuarterD * C), sat, tid, acc);
      auto rr = cute::recast<float>(acc);
      const int dk_base = q_idx * QuarterD;
      CUTE_UNROLL
      for (int m = 0; m < cute::size<1>(coords); ++m) {
        CUTE_UNROLL
        for (int n = 0; n < cute::size<2>(coords); ++n) {
          CUTE_UNROLL
          for (int j = 0; j < cute::size<0>(coords); j += 2) {
            const auto xy0 = coords(j, m, n), xy1 = coords(j + 1, m, n);
            const int dk0 = dk_base + cute::get<0>(xy0), cs0 = cute::get<1>(xy0);
            const int dk1 = dk_base + cute::get<0>(xy1), cs1 = cute::get<1>(xy1);
            const FoldE x0 = flashqla::float_to_element<FoldE>(
                rr(j, m, n) * bs[cs0] * rs[cs0]);
            const FoldE x1 = flashqla::float_to_element<FoldE>(
                rr(j + 1, m, n) * bs[cs1] * rs[cs1]);
            if (actual == C) {
              const uint32_t pair = flashqla::pack_b16x2_u32(
                  flashqla::element_bits16<FoldE>(x0),
                  flashqla::element_bits16<FoldE>(x1));
              *reinterpret_cast<uint32_t *>(coefficients + base + dk0 * C + cs0) =
                  pair;
            } else {
              if (cs0 < actual)
                coefficients[base + dk0 * actual + cs0] = x0;
              if (cs1 < actual)
                coefficients[base + dk1 * actual + cs1] = x1;
            }
          }
        }
      }
    }
  }
  {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, C, decltype(acc), FoldE>(
        pgi, agi, tid, acc);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<C>{}, cute::Int<C>{})));
    auto rm = cute::recast<float>(acc);
    const int64_t base = folded_m_offset(begin, head, 0, tokens, H);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m) {
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n) {
        CUTE_UNROLL
        for (int j = 0; j < cute::size<0>(coords); j += 2) {
          const auto xy = coords(j, m, n);
          const int row = cute::get<0>(xy), col = cute::get<1>(xy);
          if (row < actual) {
            const auto offset = fq::SmemLayoutSwzA_cs32<C, C>{}(
                cute::make_coord(row, col));
            *reinterpret_cast<__ppu_bfloat162 *>(coefficients + base + offset) =
                PLA_FLOATS2BF162_RN(rm(j, m, n), rm(j + 1, m, n));
          }
        }
      }
    }
  }
  const int row = tid;
  if (row < actual)
    *reinterpret_cast<float *>(
        coefficients + folded_g_offset(begin + row, head, tokens, H)) =
        exp2f(gs[row] * flashqla_folded::FF_LOG2E);
}

// Keep the existing BF16 kernel first: HGGC 2.2 otherwise increased its
// register allocation from 96 to 104 in the combined translation unit.
// Form the inverse and both folded coefficients before any BF16 rounding.
// R involves cancellation for correlated keys: rounding the inverse first
// introduces a small, persistent state update that accumulates across chunks.
__device__ __forceinline__ auto folded_fp32_mma() {
  using namespace cute;
  return make_tiled_mma(MMA_Atom<PPU0015_16x16x8_F32F32F32F32_TN>{},
                        Layout<Shape<_1, _1, _1>>{}, Tile<_16, _16, _8>{});
}

template <int Begin = 0, int End = -1, typename TA, typename TB>
__device__ __forceinline__ auto folded_fp32_product(TA a, TB b, int lane) {
  using namespace cute;
  auto mma = folded_fp32_mma();
  auto thr = mma.get_slice(lane);
  auto tile = make_tensor<float>(Layout<Shape<_16, _16>>{});
  auto acc = thr.make_fragment_C(thr.partition_C(tile));
  clear(acc);
  CUTE_UNROLL
  for (int i = Begin; i < (End < 0 ? size<1>(a) / 8 : End); ++i) {
    auto aa = local_tile(a, Shape<_16, _8>{}, make_coord(0, i));
    auto bb = local_tile(b, Shape<_16, _8>{}, make_coord(0, i));
    auto ra = thr.partition_fragment_A(aa), rb = thr.partition_fragment_B(bb);
    copy(AutoVectorizingCopy{}, thr.partition_A(aa), ra);
    copy(AutoVectorizingCopy{}, thr.partition_B(bb), rb);
    gemm(thr, ra, rb, acc);
  }
  return acc;
}

template <int Groups, int StaticH = 0, int StaticHg = 0>
__global__ void __launch_bounds__(128 * Groups, 2)
    gdn_folded_precise_kernel(const FoldE *q, const FoldE *k, FoldE *a,
                              const float *beta, const float *g,
                              FoldE *coefficients, const int *cu,
                              const int *chunks, int count, int tokens,
                              float scale, int heads, int qk_heads) {
  using namespace cute;
  constexpr int C = 32, D = 128, LD = 40, KD = 136, QLD = 36;
  const int H = StaticH ? StaticH : heads, Hg = StaticHg ? StaticHg : qk_heads;
  const int tiles = H / Hg / Groups, tasks_per_chunk = Hg * tiles;
  const int task = blockIdx.x, chunk = task / tasks_per_chunk;
  const int key_head = (task % tasks_per_chunk) / tiles;
  if (chunk >= count)
    return;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int begin = cu[seq] + ci * C, actual = min(C, cu[seq + 1] - begin);
  if (actual <= 0)
    return;
  const int group = threadIdx.x / 128, tid = threadIdx.x % 128, warp = tid / 32,
            lane = tid % 32,
            head = key_head * (H / Hg) + (task % tiles) * Groups + group;
  // Q/K are dead after the two Gram products; reuse their storage for FP32 K.
  __shared__ __align__(16) union {
    struct {
      FoldE k[C * D], q[C * D];
    } input;
    float k[C * KD];
  } shared;
  __shared__ float gram[C * C], qk[C * QLD], inverse[Groups * C * LD];
  __shared__ float gates[Groups * C], bets[Groups * C], reverse[Groups * C],
      temporary[Groups * 16 * 20];
  float *inv = inverse + group * C * LD;
  float *cross = temporary + group * 16 * 20;
  float *gs = gates + group * C, *bs = bets + group * C,
        *rs = reverse + group * C;
  if (threadIdx.x == 0) {
    ff_aiu_swzl_write_kq_cs32<FoldE>(shared.input.k,
                                     k + (int64_t)begin * Hg * D + key_head * D,
                                     Hg * D, actual);
    ff_aiu_swzl_write_kq_cs32<FoldE>(shared.input.q,
                                     q + (int64_t)begin * Hg * D + key_head * D,
                                     Hg * D, actual);
  }
  ff_aiu_commit();
  if (tid < C) {
    gs[tid] = tid < actual ? g[(int64_t)(begin + tid) * H + head] : 0.f;
    bs[tid] = tid < actual ? beta[(int64_t)(begin + tid) * H + head] : 0.f;
  }
  ff_aiu_wait_group<0>();
  __syncthreads();
  using Mma = flashqla::TiledMmaM32T<FoldE>;
  // Warp 2 produces the strictly upper 16x16 tile of K K^T and Q K^T.
  // The triangular solve and the causal coefficient products never use it.
  if (warp != 2) {
    if constexpr (Groups == 1) {
      CUTE_UNROLL
      for (int which = 0; which < 2; ++which) {
        auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
        flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
            which ? shared.input.q : shared.input.k, shared.input.k, tid, acc);
        flashqla::store_acc_to_smem_fp32<Mma>(acc, which ? qk : gram, C, C,
                                              which ? QLD : C, tid);
      }
    } else {
      if (group < 2) {
        auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
        flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
            group ? shared.input.q : shared.input.k, shared.input.k, tid, acc);
        flashqla::store_acc_to_smem_fp32<Mma>(acc, group ? qk : gram, C, C,
                                              group ? QLD : C, tid);
      }
    }
  }
  __syncthreads();
  if (tid < C)
    rs[tid] = exp2f((gs[actual - 1] - gs[tid]) * FF_LOG2E);
  // Reload unswizzled K as FP32 for the coefficient products.
  const bool vector_aligned =
      reinterpret_cast<uintptr_t>(k) % alignof(uint2) == 0;
  for (int i = threadIdx.x * 4; i < C * D; i += blockDim.x * 4) {
    const int row = i / D, dk = i % D;
    float4 values = {0.f, 0.f, 0.f, 0.f};
    if (row < actual) {
      const FoldE *src = k + (int64_t)(begin + row) * Hg * D + key_head * D + dk;
      if (vector_aligned) {
        const uint2 packed = *reinterpret_cast<const uint2 *>(src);
        const auto *pairs = reinterpret_cast<const __ppu_bfloat162 *>(&packed);
        const float2 lo = PLA_BF1622FLOAT2(pairs[0]);
        const float2 hi = PLA_BF1622FLOAT2(pairs[1]);
        values = {lo.x, lo.y, hi.x, hi.y};
      } else {
        values = {fq::element_to_float(src[0]), fq::element_to_float(src[1]),
                  fq::element_to_float(src[2]), fq::element_to_float(src[3])};
      }
    }
    *reinterpret_cast<float4 *>(shared.k + row * KD + dk) = values;
  }
  for (int i = threadIdx.x; i < C * C; i += blockDim.x)
    if (i / C < i % C)
      qk[(i / C) * QLD + i % C] = 0.f;
  if (warp == 1)
    for (int i = lane; i < 256; i += 32)
      cross[(i / 16) * 20 + i % 16] =
          gram[(i / 16 + 16) * C + i % 16] * bs[i / 16 + 16];
  if (warp == 0) {
    // Solve two diagonal 16x16 blocks concurrently, then form the cross block
    // with FP32 Tensor Cell products. Keep the inverse in FP32 until R/M.
    const int half = lane / 16, col = lane % 16;
    float column[16];
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += gram[(half * 16 + row) * C + half * 16 + j] * column[j];
      column[row] =
          col == row ? 1.f : (col < row ? -bs[half * 16 + row] * sum : 0.f);
      inv[(half * 16 + row) * LD + half * 16 + col] = column[row];
    }
  }
  __syncthreads();
  if (warp == 0) {
    auto a1 = make_tensor(make_smem_ptr(inv + 16 * LD + 16),
                          Layout<Shape<_16, _16>, Stride<Int<LD>, _1>>{});
    auto l10 = make_tensor(make_smem_ptr(cross),
                           Layout<Shape<_16, _16>, Stride<_1, Int<20>>>{});
    auto acc = folded_fp32_product(a1, l10, lane);
    auto mma = folded_fp32_mma();
    auto t = mma.get_slice(lane);
    auto tmp = make_tensor(make_smem_ptr(cross),
                           Layout<Shape<_16, _16>, Stride<Int<20>, _1>>{});
    copy(AutoVectorizingCopy{}, acc, t.partition_C(tmp));
    __syncwarp();
    auto a0t = make_tensor(make_smem_ptr(inv),
                           Layout<Shape<_16, _16>, Stride<_1, Int<LD>>>{});
    acc = folded_fp32_product(tmp, a0t, lane);
    for (int i = 0; i < size(acc); ++i)
      acc(i) = -acc(i);
    auto dst = make_tensor(make_smem_ptr(inv + 16 * LD),
                           Layout<Shape<_16, _16>, Stride<Int<LD>, _1>>{});
    copy(AutoVectorizingCopy{}, acc, t.partition_C(dst));
  }
  __syncthreads();
  // The products skip the structurally zero upper-right block of A.
  // Materialize those zeros only when exporting A.
  if (a != nullptr) {
    for (int i = tid * 2; i < actual * C; i += 256) {
      const int row = i / C, col = i % C;
      const bool zero = row < 16 && col >= 16;
      const auto lo = fq::float_to_element<FoldE>(zero ? 0.f : inv[row * LD + col]);
      const auto hi = fq::float_to_element<FoldE>(zero ? 0.f : inv[row * LD + col + 1]);
      const int64_t offset = (int64_t)(begin + row) * H * C + head * C + col;
      *reinterpret_cast<uint32_t *>(a + offset) =
          fq::pack_b16x2_u32(fq::element_bits16<FoldE>(lo), fq::element_bits16<FoldE>(hi));
    }
  }
  auto mma = folded_fp32_mma();
  auto thr = mma.get_slice(lane);
  auto coords = thr.partition_C(make_identity_tensor(Shape<_16, _16>{}));
  // R^T = K^T A diag(beta * exp(g_end - g)). A is common
  // to all four output tiles handled by this warp.
  const int r_col0 = (warp % 2) * 16;
  auto inverse_tile = make_tensor(make_smem_ptr(inv + r_col0),
                                  Layout<Shape<_16, _32>, Stride<_1, Int<LD>>>{});
  auto inverse_regs = thr.partition_fragment_B(inverse_tile);
  auto inverse_smem = thr.partition_B(inverse_tile);
  const auto b_layout = thr.partition_fragment_B(
      local_tile(inverse_tile, Shape<_16, _8>{}, make_coord(0, 0))).layout();
  static_assert(decltype(size<2>(inverse_regs))::value == 4);
  CUTE_UNROLL
  for (int k_slice = 0; k_slice < 4; ++k_slice)
    if (r_col0 == 0 || k_slice >= 2)
      copy(AutoVectorizingCopy{}, inverse_smem(_, _, k_slice),
           inverse_regs(_, _, k_slice));
  for (int tile = warp; tile < 16; tile += 4) {
    const int dk_begin = (tile / 2) * 16, col0 = r_col0;
    auto ka = make_tensor(make_smem_ptr(shared.k + dk_begin),
                          Layout<Shape<_16, _32>, Stride<_1, Int<KD>>>{});
    auto out = make_tensor<float>(Layout<Shape<_16, _16>>{});
    auto acc = thr.make_fragment_C(thr.partition_C(out));
    clear(acc);
    CUTE_UNROLL
    for (int k_slice = 0; k_slice < 4; ++k_slice) {
      if (r_col0 == 0 || k_slice >= 2) {
        auto k_tile = local_tile(ka, Shape<_16, _8>{}, make_coord(0, k_slice));
        auto k_regs = thr.partition_fragment_A(k_tile);
        copy(AutoVectorizingCopy{}, thr.partition_A(k_tile), k_regs);
        auto a_slice = inverse_regs(_, _, k_slice);
        auto a_regs = make_tensor(a_slice.data(), b_layout);
        gemm(thr, k_regs, a_regs, acc);
      }
    }
    CUTE_UNROLL
    for (int i = 0; i < size(acc); i += 2) {
      const auto xy0 = coords(i), xy1 = coords(i + 1);
      const int dk0 = dk_begin + get<0>(xy0), cs0 = col0 + get<1>(xy0);
      const int dk1 = dk_begin + get<0>(xy1), cs1 = col0 + get<1>(xy1);
      const FoldE x0 =
          flashqla::float_to_element<FoldE>(acc(i) * bs[cs0] * rs[cs0]);
      const FoldE x1 =
          flashqla::float_to_element<FoldE>(acc(i + 1) * bs[cs1] * rs[cs1]);
      const int64_t base = ((int64_t)head * tokens + begin) * D;
      if (actual == C) {
        *reinterpret_cast<uint32_t *>(coefficients + base + dk0 * C + cs0) =
            flashqla::pack_b16x2_u32(flashqla::element_bits16<FoldE>(x0),
                                     flashqla::element_bits16<FoldE>(x1));
      } else {
        if (cs0 < actual)
          coefficients[base + dk0 * actual + cs0] = x0;
        if (cs1 < actual)
          coefficients[base + dk1 * actual + cs1] = x1;
      }
    }
  }

  // M = scale * diag(exp(g)) tril(Q K^T) A diag(beta * exp(-g)).
  const int row0 = (warp / 2) * 16, col0 = (warp % 2) * 16;
  auto qa = make_tensor(make_smem_ptr(qk + row0 * QLD),
                        Layout<Shape<_16, _32>, Stride<Int<QLD>, _1>>{});
  auto ia = make_tensor(make_smem_ptr(inv + col0),
                        Layout<Shape<_16, _32>, Stride<_1, Int<LD>>>{});
  auto out_tile = make_tensor<float>(Layout<Shape<_16, _16>>{});
  auto acc = thr.make_fragment_C(thr.partition_C(out_tile));
  clear(acc);
  if (warp == 0)
    acc = folded_fp32_product<0, 2>(qa, ia, lane);
  else if (warp == 2)
    acc = folded_fp32_product(qa, ia, lane);
  else if (warp == 3)
    acc = folded_fp32_product<2>(qa, ia, lane);
  CUTE_UNROLL
  for (int i = 0; i < size(acc); i += 2) {
    // Each adjacent accumulator pair occupies an aligned column pair.
    const auto xy = coords(i);
    const int row = row0 + get<0>(xy), col = col0 + get<1>(xy);
    if (row < actual) {
      const float lo_weight =
          row >= col && col < actual
              ? scale * bs[col] * exp2f((gs[row] - gs[col]) * FF_LOG2E)
              : 0.f;
      const float hi_weight =
          row > col && col + 1 < actual
              ? scale * bs[col + 1] * exp2f((gs[row] - gs[col + 1]) * FF_LOG2E)
              : 0.f;
      const auto lo = fq::float_to_element<FoldE>(acc(i) * lo_weight);
      const auto hi = fq::float_to_element<FoldE>(acc(i + 1) * hi_weight);
      const int64_t offset = folded_m_offset(begin, head, 0, tokens, H) +
          fq::SmemLayoutSwzA_cs32<C, C>{}(make_coord(row, col));
      *reinterpret_cast<uint32_t *>(coefficients + offset) =
          fq::pack_b16x2_u32(fq::element_bits16<FoldE>(lo), fq::element_bits16<FoldE>(hi));
    }
  }
  if (tid < actual)
    *reinterpret_cast<float *>(coefficients +
                               folded_g_offset(begin + tid, head, tokens, H)) =
        exp2f(gs[tid] * FF_LOG2E);
}
template <typename Element>
__forceinline__ __device__ void
folded_load_k_cube(Element *smem, const Element *gmem, int row_stride_elems,
                   int rows, int cube) {
#if defined(__HGGC_ARCH__)
  using AiuWriteCube =
      flashqla::PpuAiuLoad<32 * 32 * 16,
                           typename fq::ElementTraits<Element>::CuteType,
                           /*Trans=*/false,
                           /*CUBE_H=*/32, /*CUBE_W=*/32, /*Swzl=*/true>;
  cute::AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t *>(gmem), /*h=*/rows, /*w=*/128,
            /*stride_w=*/row_stride_elems);
  uint32_t dst_shared =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem + cube * 32 * 32));
  AiuWriteCube::copy(
      reinterpret_cast<void *>(static_cast<uintptr_t>(dst_shared)),
      reinterpret_cast<const void *>(gmem), desc,
      /*coord_w=*/cube * 32, /*coord_h=*/0);
#else
  (void)smem;
  (void)gmem;
  (void)row_stride_elems;
  (void)rows;
  (void)cube;
#endif
}

__device__ __forceinline__ void kkt_block16_gemm(const float *a, const float *b,
                                                 float *out, int lane) {
  using namespace cute;
  auto mma = make_tiled_mma(MMA_Atom<PPU0015_16x16x8_F32F32F32F32_TN>{},
                            Layout<Shape<_1, _1, _1>>{}, Tile<_16, _16, _8>{});
  auto thr = mma.get_slice(lane);
  auto ta = make_tensor(make_smem_ptr(a),
                        Layout<Shape<_16, _16>, Stride<Int<20>, _1>>{});
  auto tb = make_tensor(make_smem_ptr(b),
                        Layout<Shape<_16, _16>, Stride<_1, Int<20>>>{});
  auto tc = make_tensor(make_smem_ptr(out),
                        Layout<Shape<_16, _16>, Stride<Int<20>, _1>>{});
  auto acc = thr.make_fragment_C(thr.partition_C(tc));
  clear(acc);
  CUTE_UNROLL
  for (int i = 0; i < 2; ++i) {
    auto aa = local_tile(ta, Shape<_16, _8>{}, make_coord(0, i));
    auto bb = local_tile(tb, Shape<_16, _8>{}, make_coord(0, i));
    auto ra = thr.partition_fragment_A(aa), rb = thr.partition_fragment_B(bb);
    copy(AutoVectorizingCopy{}, thr.partition_A(aa), ra);
    copy(AutoVectorizingCopy{}, thr.partition_B(bb), rb);
    gemm(thr, ra, rb, acc);
  }
  // All source elements were consumed before these stores. Alias with either
  // input is allowed; one warp owns the complete tile and synchronizes here.
  copy(AutoVectorizingCopy{}, acc, thr.partition_C(tc));
  __syncwarp();
}

template <int Groups>
__global__ __launch_bounds__(128, 6) void gdn_folded_kkt_bf16_kernel_gen(
    __ppu_bfloat16 *output, const __ppu_bfloat16 *k,
    const float *beta, const int *cu, const int *chunks,
    int count, int tokens, int heads, int qk_heads) {
  using E = __ppu_bfloat16;
  constexpr int C = 32, D = 128, LD = 20;
  constexpr int WorkBytes = 3 * 16 * LD * sizeof(float);
  const int ratio = heads / qk_heads;
  const int tiles = ratio / Groups;
  const int tasks_per_chunk = qk_heads * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count)
    return;
  const int rem = task - chunk * tasks_per_chunk;
  const int key_head = rem / tiles;
  const int tile_idx = rem - key_head * tiles;
  const int seq = chunks ? chunks[2 * chunk] : 0;
  const int ci = chunks ? chunks[2 * chunk + 1] : chunk;
  const int begin = cu[seq] + ci * C;
  const int actual = min(C, cu[seq + 1] - begin);
  if (actual <= 0)
    return;
  const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
  extern __shared__ __align__(16) char storage[];
  E *kb = reinterpret_cast<E *>(storage);
  float *gram = reinterpret_cast<float *>(storage + C * D * 2);
  if (lane == 0) {
    const E *source = k + (int64_t)begin * qk_heads * D + key_head * D;
    folded_load_k_cube<E>(kb, source, qk_heads * D, actual, warp);
  }
  ff_aiu_commit();
  ff_aiu_wait_group<0>();
  __syncthreads();
  if (warp != 2) {
    auto acc = fq::make_acc<C, C, fq::TiledMmaM32T<E>, E>(tx);
    fq::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), E>(kb, kb, tx, acc);
    fq::store_acc_to_smem_fp32<fq::TiledMmaM32T<E>>(acc, gram, C, C, C, tx);
  }
  __syncthreads();
  if (warp >= Groups)
    return;
  float *work = reinterpret_cast<float *>(
      storage + (warp < 2 ? warp * WorkBytes
                          : C * D * 2 + C * C * 4 + (warp - 2) * WorkBytes));
  float *a0 = work;
  float *a1 = a0 + 16 * LD;
  float *cross = a1 + 16 * LD;
  const int head = key_head * ratio + tile_idx * Groups + warp;
  const int half = lane / 16, col = lane % 16;
  float *diagonal = half ? a1 : a0;
  diagonal[col * LD + 16] =
      lane < actual ? beta[(int64_t)(begin + lane) * heads + head] : 0.f;
  __syncwarp();
  float column[16];
  CUTE_UNROLL
  for (int i = 0; i < 16; ++i)
    column[i] = 0.f;
  CUTE_UNROLL
  for (int row = 0; row < 16; ++row) {
    float sum = 0.f;
    CUTE_UNROLL
    for (int j = 0; j < row; ++j)
      sum += gram[(half * 16 + row) * C + half * 16 + j] * column[j];
    column[row] =
        col == row ? 1.f : (col < row ? -diagonal[row * LD + 16] * sum : 0.f);
    diagonal[row * LD + col] = column[row];
  }
  __syncwarp();
  if (actual > 16) {
    for (int i = lane; i < 256; i += 32) {
      const int row = i / 16, c = i % 16;
      cross[row * LD + c] = gram[(row + 16) * C + c] * a1[row * LD + 16];
    }
    __syncwarp();
    kkt_block16_gemm(a1, cross, cross, lane);
    kkt_block16_gemm(cross, a0, cross, lane);
  }
  struct alignas(16) Bf16x8 {
    __ppu_bfloat162 a, b, c, d;
  };
  for (int vec = lane; vec < actual * (C / 8); vec += 32) {
    const int row = vec / (C / 8), c8 = 8 * (vec % (C / 8));
    if (begin + row >= tokens)
      continue;
    const bool negate = row >= 16 && c8 < 16;
    const float *src = nullptr;
    if (row < 16 && c8 < 16)
      src = a0 + row * LD + c8;
    else if (row >= 16 && c8 >= 16)
      src = a1 + (row - 16) * LD + c8 - 16;
    else if (negate)
      src = cross + (row - 16) * LD + c8;
    float4 lo{0.f, 0.f, 0.f, 0.f}, hi{0.f, 0.f, 0.f, 0.f};
    if (src != nullptr) {
      const auto *chunks4 = reinterpret_cast<const float4 *>(src);
      lo = chunks4[0];
      hi = chunks4[1];
      if (negate) {
        lo = {-lo.x, -lo.y, -lo.z, -lo.w};
        hi = {-hi.x, -hi.y, -hi.z, -hi.w};
      }
    }
    const int64_t offset = ((int64_t)(begin + row) * heads + head) * C + c8;
    *reinterpret_cast<Bf16x8 *>(output + offset) =
        {PLA_FLOATS2BF162_RN(lo.x, lo.y), PLA_FLOATS2BF162_RN(lo.z, lo.w),
         PLA_FLOATS2BF162_RN(hi.x, hi.y), PLA_FLOATS2BF162_RN(hi.z, hi.w)};
  }
}

template <int Groups, bool WriteA>
__global__ void __launch_bounds__(128 * Groups, 2)
gdn_folded_bf16_coefficients_kernel(
    const FoldE *q, const FoldE *k,
    FoldE *a, const float *beta,
    const float *g, FoldE *coefficients,
    const int *cu, const int *chunks,
    int count, int tokens, float scale, int heads, int qk_heads) {
  constexpr int C = 32, D = 128;
  const int ratio = heads / qk_heads;
  const int tiles = ratio / Groups;
  const int tasks_per_chunk = qk_heads * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count)
    return;
  const int key_head = (task % tasks_per_chunk) / tiles;
  const int tile_idx = task % tiles;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int begin = cu[seq] + ci * C;
  const int actual = min(C, cu[seq + 1] - begin);
  if (actual <= 0)
    return;
  const int group = threadIdx.x / 128;
  const int tid = threadIdx.x % 128;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int head = key_head * ratio + tile_idx * Groups + group;

  __shared__ __align__(16) FoldE kb[C * D];
  __shared__ __align__(16) union {
    FoldE qb[C * D];
    struct {
      float gram[C * C];
      FoldE ab[Groups * C * C];
      FoldE l10[Groups * 16 * 16];
    } work;
    struct {
      FoldE ag[Groups * C * C];
      FoldE pg[Groups * C * C];
      FoldE ab[Groups * C * C];
    } m_in;
  } stage;
  __shared__ float qk[C * C];
  __shared__ float gates[Groups * C], bets[Groups * C], reverse[Groups * C];

  static_assert(sizeof(stage.work) <= sizeof(stage.qb), "work fits in qb");
  static_assert(offsetof(decltype(stage.m_in), ab) == offsetof(decltype(stage.work), ab), "ab offset matches");
  FoldE *ai = stage.work.ab + group * C * C;
  FoldE *l10_g = stage.work.l10 + group * 16 * 16;
  float *gram = stage.work.gram;
  FoldE *agi = stage.m_in.ag + group * C * C;
  FoldE *pgi = stage.m_in.pg + group * C * C;
  float *gs = gates + group * C;
  float *bs = bets + group * C;
  float *rs = reverse + group * C;

  // Phase 1: Split-warp AIU load K/Q + BF16 QK (into qk) then Gram (into stage.work.gram).
  if (group == 0 && warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  if (group == 0 && warp == 1 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        stage.qb, q + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  ff_aiu_commit();
  if (tid < C) {
    gs[tid] = tid < actual ? g[(int64_t)(begin + tid) * heads + head] : 0.f;
    bs[tid] = tid < actual ? beta[(int64_t)(begin + tid) * heads + head] : 0.f;
  }
  ff_aiu_wait_group<0>();
  __syncthreads();

  using Mma = flashqla::TiledMmaM32T<FoldE>;
  if (warp != 2) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
        stage.qb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, qk, C, C, C, tid);
  }
  __syncthreads();
  if (warp != 2) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
        kb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, gram, C, C, C, tid);
  }
  __syncthreads();

  // Phase 2a: 4-PU balanced diagonal solve + overlapped L10 / ai-zero / rs,g / pg_native.
  // ZERO __syncwarp() calls!
  const int solve_warp  = (group + (blockIdx.x & 3)) & 3;
  const int helper_warp = (solve_warp + 1) & 3;
  const FoldE zero_e = fq::float_to_element<FoldE>(0.f);
  if (warp == solve_warp) {
    const int half = lane / 16;
    const int col = lane % 16;
    float column[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i)
      column[i] = 0.f;
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += gram[(half * 16 + row) * C + half * 16 + j] * column[j];
      column[row] =
          col == row ? 1.f : (col < row ? -bs[half * 16 + row] * sum : 0.f);
      ai[(half * 16 + row) * C + half * 16 + col] =
          (half * 16 + row < actual) ? fq::float_to_element<FoldE>(column[row]) : zero_e;
    }
  } else if (warp == helper_warp) {
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
      const int idx = lane + step * 32;
      const int row = idx / 16, col = idx % 16;
      l10_g[idx] = (row + 16 < actual)
          ? fq::float_to_element<FoldE>(gram[(row + 16) * C + col] * bs[row + 16])
          : zero_e;
      ai[row * C + 16 + col] = zero_e;
      if (actual <= 16)
        ai[(16 + row) * C + col] = zero_e;
    }
    rs[lane] = lane < actual ? exp2f((gs[actual - 1] - gs[lane]) * FF_LOG2E) : 0.f;
    if (lane < actual)
      *reinterpret_cast<float *>(
          coefficients + folded_g_offset(begin + lane, head, tokens, heads)) =
          exp2f(gs[lane] * FF_LOG2E);
  }
  __syncthreads();

  // Phase 2b: Zero-__syncwarp() 413-TF BF16 off-diagonal A[1][0] = -a1 @ (l10 @ a0).
  if (warp == solve_warp && actual > 16) {
    auto accS = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accS);
    auto sL10 = fq::block16_view<16>(l10_g, 0, 0);
    auto sA0T = fq::transpose_tensor(fq::block16_view<C>(ai, 0, 0));
    fq::gemm16_ss_1warp_acc<decltype(sL10), decltype(sA0T), decltype(accS), FoldE>(
        sL10, sA0T, lane, accS);
    auto rS = cute::recast<float>(accS);
    CUTE_UNROLL
    for (int e = 0; e < cute::size(rS); ++e)
      rS(e) = -rS(e);
    uint32_t s_b_regs[4];
    fq::acc16_to_bfrag_swizzle_u32<FoldE>(accS, s_b_regs, lane);
    auto accA = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accA);
    auto sA1 = fq::block16_view<C>(ai, 1, 1);
    fq::gemm16_sr_1warp_acc<decltype(sA1), decltype(accA), FoldE>(
        sA1, s_b_regs, lane, accA);
    fq::TiledMma1WarpT<FoldE> mma1;
    auto thr1 = mma1.get_thread_slice(lane);
    auto coords = thr1.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<16>{}, cute::Int<16>{})));
    auto rA = cute::recast<float>(accA);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m) {
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n) {
        CUTE_UNROLL
        for (int v = 0; v < cute::size<0>(coords); ++v) {
          const auto xy = coords(v, m, n);
          const int r = cute::get<0>(xy), c = cute::get<1>(xy);
          ai[(16 + r) * C + c] = (16 + r < actual)
              ? fq::float_to_element<FoldE>(rA(v, m, n))
              : zero_e;
        }
      }
    }
  }
  __syncthreads();

  // Phase 3: Build swizzled ag (128 thr/group), optional WriteA, BF16-MMA R and M.
  if constexpr (WriteA) {
    const int row = tid / (C / 8), col8 = 8 * (tid % (C / 8));
    if (row < actual && begin + row < tokens) {
      const int64_t offset = ((int64_t)(begin + row) * heads + head) * C + col8;
      *reinterpret_cast<uint4 *>(a + offset) =
          *reinterpret_cast<const uint4 *>(ai + tid * 8);
    }
  }
  auto ag_native = flashqla::make_smem_swzA_cs32<C, C>(agi);
  auto pg_native = flashqla::make_smem_swzA_cs32<C, C>(pgi);
  CUTE_UNROLL
  for (int step = 0; step < C * C / 128; ++step) {
    const int z = tid + step * 128;
    const int row = z / C, col = z % C;
    float av = 0.f, pv = 0.f;
    if (row >= col && row < actual && col < actual) {
      const float dec = exp2f((gs[row] - gs[col]) * FF_LOG2E);
      av = flashqla::element_to_float<FoldE>(ai[z]) * dec * bs[col];
      pv = scale * dec * qk[z];
    }
    ag_native(col, row) = typename flashqla::ElementTraits<FoldE>::CuteType(av);
    pg_native(row, col) = typename flashqla::ElementTraits<FoldE>::CuteType(pv);
  }
  __syncthreads();

  Mma mma;
  auto thr = mma.get_thread_slice(tid);
  {
    constexpr int HalfD = D / 2;
    auto sa = flashqla::make_smem_tensor_h<C, C>(ai);
    auto sat = flashqla::transpose_tensor(sa);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<HalfD>{}, cute::Int<C>{})));
    auto acc = flashqla::make_acc<HalfD, C, Mma, FoldE>(tid);
    const int64_t base = ((int64_t)head * tokens + begin) * D;
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      cute::clear(acc);
      flashqla::flashqla_gemm_ss_swzlA_trans_acc_m32<HalfD, C, decltype(sat),
                                                     decltype(acc), FoldE>(
          kb + half * (HalfD * C), sat, tid, acc);
      auto rr = cute::recast<float>(acc);
      const int dk_base = half * HalfD;
      CUTE_UNROLL
      for (int m = 0; m < cute::size<1>(coords); ++m) {
        CUTE_UNROLL
        for (int n = 0; n < cute::size<2>(coords); ++n) {
          CUTE_UNROLL
          for (int j = 0; j < cute::size<0>(coords); j += 2) {
            const auto xy0 = coords(j, m, n), xy1 = coords(j + 1, m, n);
            const int dk0 = dk_base + cute::get<0>(xy0), cs0 = cute::get<1>(xy0);
            const int dk1 = dk_base + cute::get<0>(xy1), cs1 = cute::get<1>(xy1);
            const FoldE x0 = flashqla::float_to_element<FoldE>(
                rr(j, m, n) * bs[cs0] * rs[cs0]);
            const FoldE x1 = flashqla::float_to_element<FoldE>(
                rr(j + 1, m, n) * bs[cs1] * rs[cs1]);
            if (actual == C) {
              const uint32_t pair = flashqla::pack_b16x2_u32(
                  flashqla::element_bits16<FoldE>(x0),
                  flashqla::element_bits16<FoldE>(x1));
              *reinterpret_cast<uint32_t *>(coefficients + base + dk0 * C + cs0) =
                  pair;
            } else {
              if (cs0 < actual)
                coefficients[base + dk0 * actual + cs0] = x0;
              if (cs1 < actual)
                coefficients[base + dk1 * actual + cs1] = x1;
            }
          }
        }
      }
    }
  }
  {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    if (warp == 2)
      cute::clear(acc);
    else
      flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, C, decltype(acc), FoldE>(
          pgi, agi, tid, acc);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<C>{}, cute::Int<C>{})));
    auto rm = cute::recast<float>(acc);
    const int64_t base = folded_m_offset(begin, head, 0, tokens, heads);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m) {
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n) {
        CUTE_UNROLL
        for (int j = 0; j < cute::size<0>(coords); j += 2) {
          const auto xy = coords(j, m, n);
          const int row = cute::get<0>(xy), col = cute::get<1>(xy);
          if (row < actual) {
            const auto offset = fq::SmemLayoutSwzA_cs32<C, C>{}(
                cute::make_coord(row, col));
            *reinterpret_cast<__ppu_bfloat162 *>(coefficients + base + offset) =
                PLA_FLOATS2BF162_RN(rm(j, m, n), rm(j + 1, m, n));
          }
        }
      }
    }
  }
}

// Single-kernel fused BF16 coefficient builder for Groups=2 (ratio % 2 == 0).
// 24.75 KiB SMEM, 2-PU parallel solve, zero __syncwarp(), QuarterD=32 R split, no A store.
__global__ void __launch_bounds__(256, 2)
gdn_folded_bf16_coefficients_g2_kernel(
    const FoldE *q, const FoldE *k,
    const float *beta, const float *g, FoldE *coefficients,
    const int *cu, const int *chunks,
    int count, int tokens, float scale, int heads, int qk_heads) {
  constexpr int C = 32, D = 128, G = 2;
  const int ratio = heads / qk_heads;
  const int tiles = ratio / G;
  const int tasks_per_chunk = qk_heads * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count) return;
  const int rem = task - chunk * tasks_per_chunk;
  const int key_head = rem / tiles;
  const int tile_idx = rem - key_head * tiles;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int begin = cu[seq] + ci * C;
  const int actual = min(C, cu[seq + 1] - begin);
  if (actual <= 0) return;

  const int group = threadIdx.x >> 7;
  const int tid = threadIdx.x & 127;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head = key_head * ratio + tile_idx * G + group;

  __shared__ __align__(16) FoldE kb[C * D];
  __shared__ __align__(16) union {
    FoldE qb[C * D];
    struct {
      FoldE ab[G * C * C];
      FoldE l10[G * 16 * 16];
    } p2;
    struct {
      FoldE ag[G * C * C];
      FoldE pg[G * C * C];
    } m_in;
  } stage;
  __shared__ __align__(16) union {
    float gram[C * C];
    FoldE ab[G * C * C];
  } gbuf;
  __shared__ __align__(16) float qk[C * C];
  __shared__ float gates[G * C], bets[G * C], reverse[G * C];

  static_assert(sizeof(stage.p2) <= sizeof(stage.qb), "p2 fits in qb");
  static_assert(sizeof(stage.m_in) <= sizeof(stage.qb), "m_in fits in qb");
  static_assert(sizeof(gbuf.ab) <= sizeof(gbuf.gram), "ab fits in gram");

  FoldE *ai_p2 = stage.p2.ab + group * C * C;
  FoldE *l10_g = stage.p2.l10 + group * 16 * 16;
  FoldE *ai = gbuf.ab + group * C * C;
  FoldE *agi = stage.m_in.ag + group * C * C;
  FoldE *pgi = stage.m_in.pg + group * C * C;
  float *gs = gates + group * C;
  float *bs = bets + group * C;
  float *rs = reverse + group * C;

  // Phase 1: Split-warp AIU load K (warp 0) and Q (warp 4 = group 1, warp 0).
  if (group == 0 && warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  if (group == 1 && warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        stage.qb, q + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  ff_aiu_commit();
  if (tid < C) {
    gs[tid] = tid < actual ? g[(int64_t)(begin + tid) * heads + head] : 0.f;
    bs[tid] = tid < actual ? beta[(int64_t)(begin + tid) * heads + head] : 0.f;
  }
  ff_aiu_wait_group<0>();
  __syncthreads();

  // Parallel Phase 1: group 0 -> K@K^T (gram), group 1 -> Q@K^T (qk).
  using Mma = flashqla::TiledMmaM32T<FoldE>;
  if (warp != 2) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
        group ? stage.qb : kb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(
        acc, group ? qk : gbuf.gram, C, C, C, tid);
  }
  __syncthreads();

  // Phase 2a: 2-PU parallel diagonal solve (zero __syncwarp()).
  const int solve_warp = (group * 2 + (blockIdx.x & 1)) & 3;
  const int helper_warp = (solve_warp + 1) & 3;
  const FoldE zero_e = fq::float_to_element<FoldE>(0.f);
  if (warp == solve_warp) {
    const int half = lane / 16;
    const int col = lane % 16;
    float column[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) column[i] = 0.f;
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += gbuf.gram[(half * 16 + row) * C + half * 16 + j] * column[j];
      column[row] = col == row ? 1.f : (col < row ? -bs[half * 16 + row] * sum : 0.f);
      ai_p2[(half * 16 + row) * C + half * 16 + col] =
          (half * 16 + row < actual) ? fq::float_to_element<FoldE>(column[row]) : zero_e;
    }
  } else if (warp == helper_warp) {
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
      const int idx = lane + step * 32;
      const int row = idx / 16, col = idx % 16;
      l10_g[idx] = (row + 16 < actual)
          ? fq::float_to_element<FoldE>(gbuf.gram[(row + 16) * C + col] * bs[row + 16])
          : zero_e;
      ai_p2[row * C + 16 + col] = zero_e;
      if (actual <= 16) ai_p2[(16 + row) * C + col] = zero_e;
    }
    rs[lane] = lane < actual ? exp2f((gs[actual - 1] - gs[lane]) * FF_LOG2E) : 0.f;
    if (lane < actual)
      *reinterpret_cast<float *>(
          coefficients + folded_g_offset(begin + lane, head, tokens, heads)) =
          exp2f(gs[lane] * FF_LOG2E);
  }
  __syncthreads();

  // Phase 2b: Zero-__syncwarp() BF16 off-diagonal A[1][0] = -a1 @ (l10 @ a0).
  if (warp == solve_warp && actual > 16) {
    auto accS = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accS);
    auto sL10 = fq::block16_view<16>(l10_g, 0, 0);
    auto sA0T = fq::transpose_tensor(fq::block16_view<C>(ai_p2, 0, 0));
    fq::gemm16_ss_1warp_acc<decltype(sL10), decltype(sA0T), decltype(accS), FoldE>(
        sL10, sA0T, lane, accS);
    auto rS = cute::recast<float>(accS);
    CUTE_UNROLL
    for (int e = 0; e < cute::size(rS); ++e) rS(e) = -rS(e);
    uint32_t s_b_regs[4];
    fq::acc16_to_bfrag_swizzle_u32<FoldE>(accS, s_b_regs, lane);
    auto accA = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accA);
    auto sA1 = fq::block16_view<C>(ai_p2, 1, 1);
    fq::gemm16_sr_1warp_acc<decltype(sA1), decltype(accA), FoldE>(
        sA1, s_b_regs, lane, accA);
    fq::TiledMma1WarpT<FoldE> mma1;
    auto thr1 = mma1.get_thread_slice(lane);
    auto coords = thr1.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<16>{}, cute::Int<16>{})));
    auto rA = cute::recast<float>(accA);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m)
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n)
        CUTE_UNROLL
        for (int v = 0; v < cute::size<0>(coords); ++v) {
          const auto xy = coords(v, m, n);
          const int r = cute::get<0>(xy), c = cute::get<1>(xy);
          ai_p2[(16 + r) * C + c] = (16 + r < actual)
              ? fq::float_to_element<FoldE>(rA(v, m, n)) : zero_e;
        }
  }
  __syncthreads();

  // Phase 2c: Move ab[2] (4 KiB) from stage.p2.ab into gbuf.ab (aliases dead gram).
  // 256 threads x 2 uint4 (16B each) = 4,096 B! (Use regs so src/dst can't conflict.)
  {
    const uint4 v0 = reinterpret_cast<const uint4 *>(stage.p2.ab)[threadIdx.x];
    __syncthreads();
    reinterpret_cast<uint4 *>(gbuf.ab)[threadIdx.x] = v0;
  }
  __syncthreads();

  // Phase 3: Build swizzled ag[2] & pg[2] in stage.m_in.
  auto ag_native = flashqla::make_smem_swzA_cs32<C, C>(agi);
  auto pg_native = flashqla::make_smem_swzA_cs32<C, C>(pgi);
  CUTE_UNROLL
  for (int step = 0; step < C * C / 128; ++step) {
    const int z = tid + step * 128;
    const int row = z / C, col = z % C;
    float av = 0.f, pv = 0.f;
    if (row >= col && row < actual && col < actual) {
      const float dec = exp2f((gs[row] - gs[col]) * FF_LOG2E);
      av = flashqla::element_to_float<FoldE>(ai[z]) * dec * bs[col];
      pv = scale * dec * qk[z];
    }
    ag_native(col, row) = typename flashqla::ElementTraits<FoldE>::CuteType(av);
    pg_native(row, col) = typename flashqla::ElementTraits<FoldE>::CuteType(pv);
  }
  __syncthreads();

  // Phase 4: R = K^T @ A^T (QuarterD = 32 split) and M = Pg @ Ag.
  Mma mma;
  auto thr = mma.get_thread_slice(tid);
  {
    constexpr int QuarterD = D / 4;
    auto sa = flashqla::make_smem_tensor_h<C, C>(ai);
    auto sat = flashqla::transpose_tensor(sa);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<QuarterD>{}, cute::Int<C>{})));
    auto acc = flashqla::make_acc<QuarterD, C, Mma, FoldE>(tid);
    const int64_t base = ((int64_t)head * tokens + begin) * D;
    #pragma unroll 1
    for (int q_idx = 0; q_idx < 4; ++q_idx) {
      cute::clear(acc);
      flashqla::flashqla_gemm_ss_swzlA_trans_acc_m32<QuarterD, C, decltype(sat),
                                                     decltype(acc), FoldE>(
          kb + q_idx * (QuarterD * C), sat, tid, acc);
      auto rr = cute::recast<float>(acc);
      const int dk_base = q_idx * QuarterD;
      CUTE_UNROLL
      for (int m = 0; m < cute::size<1>(coords); ++m) {
        CUTE_UNROLL
        for (int n = 0; n < cute::size<2>(coords); ++n) {
          CUTE_UNROLL
          for (int j = 0; j < cute::size<0>(coords); j += 2) {
            const auto xy0 = coords(j, m, n), xy1 = coords(j + 1, m, n);
            const int dk0 = dk_base + cute::get<0>(xy0), cs0 = cute::get<1>(xy0);
            const int dk1 = dk_base + cute::get<0>(xy1), cs1 = cute::get<1>(xy1);
            const FoldE x0 = flashqla::float_to_element<FoldE>(
                rr(j, m, n) * bs[cs0] * rs[cs0]);
            const FoldE x1 = flashqla::float_to_element<FoldE>(
                rr(j + 1, m, n) * bs[cs1] * rs[cs1]);
            if (actual == C) {
              const uint32_t pair = flashqla::pack_b16x2_u32(
                  flashqla::element_bits16<FoldE>(x0),
                  flashqla::element_bits16<FoldE>(x1));
              *reinterpret_cast<uint32_t *>(coefficients + base + dk0 * C + cs0) = pair;
            } else {
              if (cs0 < actual) coefficients[base + dk0 * actual + cs0] = x0;
              if (cs1 < actual) coefficients[base + dk1 * actual + cs1] = x1;
            }
          }
        }
      }
    }
  }
  {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    if (warp == 2)
      cute::clear(acc);
    else
      flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, C, decltype(acc), FoldE>(
          pgi, agi, tid, acc);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<C>{}, cute::Int<C>{})));
    auto rm = cute::recast<float>(acc);
    const int64_t base = folded_m_offset(begin, head, 0, tokens, heads);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m) {
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n) {
        CUTE_UNROLL
        for (int j = 0; j < cute::size<0>(coords); j += 2) {
          const auto xy = coords(j, m, n);
          const int row = cute::get<0>(xy), col = cute::get<1>(xy);
          if (row < actual) {
            const auto offset = fq::SmemLayoutSwzA_cs32<C, C>{}(
                cute::make_coord(row, col));
            *reinterpret_cast<__ppu_bfloat162 *>(coefficients + base + offset) =
                PLA_FLOATS2BF162_RN(rm(j, m, n), rm(j + 1, m, n));
          }
        }
      }
    }
  }
}


// Zero-A-roundtrip fused BF16 coefficient kernel for G in {3, 4}, block=128.
// Reads K 1x, Q 1x, writes ZERO A HBM; solves all G heads in parallel (zero __syncwarp()).
// HalfD=64 (2-iter R split) + lb=2 achieves STACK=0, SREG=96, VREG=128 (SMEM <= 27.5 KiB).
template <int G, int StaticH = 0, int StaticHg = 0>
__global__ void __launch_bounds__(128, 2)
gdn_folded_fused_g_128_kernel(
    const FoldE *__restrict__ q, const FoldE *__restrict__ k,
    const float *__restrict__ beta, const float *__restrict__ g,
    FoldE *__restrict__ coefficients, const int *__restrict__ cu,
    const int *__restrict__ chunks, int count, int tokens, float scale,
    int heads_arg, int qk_heads_arg) {
  static_assert(G == 3 || G == 4, "G must be 3 or 4");
  constexpr int C = 32, D = 128, HalfD = D / 2;
  const int heads = StaticH ? StaticH : heads_arg;
  const int qk_heads = StaticHg ? StaticHg : qk_heads_arg;
  const int ratio = heads / qk_heads;
  const int tiles = ratio / G;
  const int tasks_per_chunk = qk_heads * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count)
    return;
  const int rem = task - chunk * tasks_per_chunk;
  const int key_head = rem / tiles;
  const int tile_idx = rem - key_head * tiles;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int begin = cu[seq] + ci * C;
  const int actual = min(C, cu[seq + 1] - begin);
  if (actual <= 0)
    return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head_base = key_head * ratio + tile_idx * G;

  __shared__ __align__(16) FoldE kb[C * D];          // 8,192 B
  __shared__ __align__(16) float qk[C * C];          // 4,096 B
  __shared__ __align__(16) union {
    float gram[C * C];                               // 4,096 B
    struct { FoldE ag[C * C]; FoldE pg[C * C]; } ap; // 4,096 B
  } u_ga;
  __shared__ __align__(16) union {
    FoldE qb[C * D];                                 // 8,192 B
    struct {
      FoldE ab[G * C * C];                           // <= 8,192 B
      FoldE l10[G * 16 * 16];                        // <= 2,048 B
    } sol;
  } u_qwa;
  __shared__ float gates[G * C], bets[G * C], reverse[G * C];

  if (warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  if (warp == 1 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        u_qwa.qb, q + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  ff_aiu_commit();
  if (warp < G) {
    const int hw = head_base + warp;
    gates[warp * C + lane] = lane < actual ? g[(int64_t)(begin + lane) * heads + hw] : 0.f;
    bets[warp * C + lane]  = lane < actual ? beta[(int64_t)(begin + lane) * heads + hw] : 0.f;
  }
  ff_aiu_wait_group<0>();
  __syncthreads();

  using Mma = flashqla::TiledMmaM32T<FoldE>;
  if (warp != 2) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
        u_qwa.qb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, qk, C, C, C, tid);
  }
  if (warp != 2) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
        kb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, u_ga.gram, C, C, C, tid);
  }
  __syncthreads();

  const FoldE zero_e = fq::float_to_element<FoldE>(0.f);
  if (warp < G) {
    const int hw = head_base + warp;
    FoldE *ai_w = u_qwa.sol.ab + warp * C * C;
    FoldE *l10_w = u_qwa.sol.l10 + warp * 16 * 16;
    const float *gs_w = gates + warp * C;
    const float *bs_w = bets + warp * C;
    float *rs_w = reverse + warp * C;

    const int half = lane >> 4;
    const int col = lane & 15;
    float column[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) column[i] = 0.f;
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += u_ga.gram[(half * 16 + row) * C + half * 16 + j] * column[j];
      column[row] = col == row ? 1.f : (col < row ? -bs_w[half * 16 + row] * sum : 0.f);
      ai_w[(half * 16 + row) * C + half * 16 + col] =
          (half * 16 + row < actual) ? fq::float_to_element<FoldE>(column[row]) : zero_e;
    }

    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
      const int idx = lane + step * 32;
      const int row = idx >> 4, c16 = idx & 15;
      l10_w[idx] = (row + 16 < actual)
          ? fq::float_to_element<FoldE>(u_ga.gram[(row + 16) * C + c16] * bs_w[row + 16])
          : zero_e;
      ai_w[row * C + 16 + c16] = zero_e;
      if (actual <= 16) ai_w[(16 + row) * C + c16] = zero_e;
    }

    const float gl = lane < actual ? gs_w[lane] : 0.f;
    rs_w[lane] = lane < actual ? exp2f((gs_w[actual - 1] - gl) * FF_LOG2E) : 0.f;
    if (lane < actual)
      *reinterpret_cast<float *>(
          coefficients + folded_g_offset(begin + lane, hw, tokens, heads)) =
          exp2f(gl * FF_LOG2E);
  }
  __syncthreads();

  if (warp < G && actual > 16) {
    FoldE *ai_w = u_qwa.sol.ab + warp * C * C;
    FoldE *l10_w = u_qwa.sol.l10 + warp * 16 * 16;
    auto accS = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accS);
    auto sL10 = fq::block16_view<16>(l10_w, 0, 0);
    auto sA0T = fq::transpose_tensor(fq::block16_view<C>(ai_w, 0, 0));
    fq::gemm16_ss_1warp_acc<decltype(sL10), decltype(sA0T), decltype(accS), FoldE>(
        sL10, sA0T, lane, accS);
    auto rS = cute::recast<float>(accS);
    CUTE_UNROLL
    for (int e = 0; e < cute::size(rS); ++e) rS(e) = -rS(e);
    uint32_t s_b_regs[4];
    fq::acc16_to_bfrag_swizzle_u32<FoldE>(accS, s_b_regs, lane);
    auto accA = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accA);
    auto sA1 = fq::block16_view<C>(ai_w, 1, 1);
    fq::gemm16_sr_1warp_acc<decltype(sA1), decltype(accA), FoldE>(
        sA1, s_b_regs, lane, accA);
    fq::TiledMma1WarpT<FoldE> mma1;
    auto thr1 = mma1.get_thread_slice(lane);
    auto coords = thr1.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<16>{}, cute::Int<16>{})));
    auto rA = cute::recast<float>(accA);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m)
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n)
        CUTE_UNROLL
        for (int v = 0; v < cute::size<0>(coords); ++v) {
          const auto xy = coords(v, m, n);
          const int r = cute::get<0>(xy), c = cute::get<1>(xy);
          ai_w[(16 + r) * C + c] = (16 + r < actual)
              ? fq::float_to_element<FoldE>(rA(v, m, n)) : zero_e;
        }
  }
  __syncthreads();

  Mma mma;
  auto thr = mma.get_thread_slice(tid);
  auto ag_native = flashqla::make_smem_swzA_cs32<C, C>(u_ga.ap.ag);
  auto pg_native = flashqla::make_smem_swzA_cs32<C, C>(u_ga.ap.pg);
  auto r_coords = thr.partition_C(cute::make_identity_tensor(
      cute::make_shape(cute::Int<HalfD>{}, cute::Int<C>{})));
  auto m_coords = thr.partition_C(cute::make_identity_tensor(
      cute::make_shape(cute::Int<C>{}, cute::Int<C>{})));

  #pragma unroll 1
  for (int h_local = 0; h_local < G; ++h_local) {
    const int head = head_base + h_local;
    FoldE *ai = u_qwa.sol.ab + h_local * C * C;
    const float *gs = gates + h_local * C;
    const float *bs = bets + h_local * C;
    const float *rs = reverse + h_local * C;

    CUTE_UNROLL
    for (int step = 0; step < C * C / 128; ++step) {
      const int z = tid + step * 128;
      const int row = z / C, col = z % C;
      float av = 0.f, pv = 0.f;
      if (row >= col && row < actual && col < actual) {
        const float dec = exp2f((gs[row] - gs[col]) * FF_LOG2E);
        av = flashqla::element_to_float<FoldE>(ai[z]) * dec * bs[col];
        pv = scale * dec * qk[z];
      }
      ag_native(col, row) = typename flashqla::ElementTraits<FoldE>::CuteType(av);
      pg_native(row, col) = typename flashqla::ElementTraits<FoldE>::CuteType(pv);
    }
    __syncthreads();

    {
      auto sa = flashqla::make_smem_tensor_h<C, C>(ai);
      auto sat = flashqla::transpose_tensor(sa);
      auto acc = flashqla::make_acc<HalfD, C, Mma, FoldE>(tid);
      const int64_t r_base = ((int64_t)head * tokens + begin) * D;
      #pragma unroll 1
      for (int h_idx = 0; h_idx < 2; ++h_idx) {
        cute::clear(acc);
        flashqla::flashqla_gemm_ss_swzlA_trans_acc_m32<HalfD, C, decltype(sat),
                                                       decltype(acc), FoldE>(
            kb + h_idx * (HalfD * C), sat, tid, acc);
        auto rr = cute::recast<float>(acc);
        const int dk_base = h_idx * HalfD;
        CUTE_UNROLL
        for (int m = 0; m < cute::size<1>(r_coords); ++m) {
          CUTE_UNROLL
          for (int n = 0; n < cute::size<2>(r_coords); ++n) {
            CUTE_UNROLL
            for (int j = 0; j < cute::size<0>(r_coords); j += 2) {
              const auto xy0 = r_coords(j, m, n), xy1 = r_coords(j + 1, m, n);
              const int dk0 = dk_base + cute::get<0>(xy0), cs0 = cute::get<1>(xy0);
              const int dk1 = dk_base + cute::get<0>(xy1), cs1 = cute::get<1>(xy1);
              const FoldE x0 = flashqla::float_to_element<FoldE>(
                  rr(j, m, n) * bs[cs0] * rs[cs0]);
              const FoldE x1 = flashqla::float_to_element<FoldE>(
                  rr(j + 1, m, n) * bs[cs1] * rs[cs1]);
              if (actual == C) {
                const uint32_t pair = flashqla::pack_b16x2_u32(
                    flashqla::element_bits16<FoldE>(x0),
                    flashqla::element_bits16<FoldE>(x1));
                *reinterpret_cast<uint32_t *>(coefficients + r_base + dk0 * C + cs0) = pair;
              } else {
                if (cs0 < actual) coefficients[r_base + dk0 * actual + cs0] = x0;
                if (cs1 < actual) coefficients[r_base + dk1 * actual + cs1] = x1;
              }
            }
          }
        }
      }
    }
    {
      auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
      if (warp == 2)
        cute::clear(acc);
      else
        flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, C, decltype(acc), FoldE>(
            u_ga.ap.pg, u_ga.ap.ag, tid, acc);
      auto rm = cute::recast<float>(acc);
      const int64_t m_base = folded_m_offset(begin, head, 0, tokens, heads);
      CUTE_UNROLL
      for (int m = 0; m < cute::size<1>(m_coords); ++m) {
        CUTE_UNROLL
        for (int n = 0; n < cute::size<2>(m_coords); ++n) {
          CUTE_UNROLL
          for (int j = 0; j < cute::size<0>(m_coords); j += 2) {
            const auto xy = m_coords(j, m, n);
            const int row = cute::get<0>(xy), col = cute::get<1>(xy);
            if (row < actual) {
              const auto offset = fq::SmemLayoutSwzA_cs32<C, C>{}(
                  cute::make_coord(row, col));
              *reinterpret_cast<__ppu_bfloat162 *>(coefficients + m_base + offset) =
                  PLA_FLOATS2BF162_RN(rm(j, m, n), rm(j + 1, m, n));
            }
          }
        }
      }
    }
    if (h_local + 1 < G)
      __syncthreads();
  }
}

// ==================== Warp-per-head zero-bank-conflict BF16 coeff engine ====================
__device__ __forceinline__ double wph_warp_sum_f64(double x) {
  CUTE_UNROLL
  for (int offset = 16; offset; offset >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  return x;
}

// Exact bit-for-bit copy of precision_repair.cu's structural_pair_vec for BF16.
__device__ __forceinline__ bool wph_structural_pair_bf16(
    const FoldE* k, int first, int second, int key_heads, int head, int lane) {
  float af[4], bf[4];
  if ((reinterpret_cast<uintptr_t>(k) & 7u) == 0) {
    const int64_t row0 = (int64_t(first) * key_heads + head) * 128 + lane * 4;
    const int64_t row1 = (int64_t(second) * key_heads + head) * 128 + lane * 4;
    const uint2 au = *reinterpret_cast<const uint2*>(k + row0);
    const uint2 bu = *reinterpret_cast<const uint2*>(k + row1);
    const auto* ap = reinterpret_cast<const __ppu_bfloat162*>(&au);
    const auto* bp = reinterpret_cast<const __ppu_bfloat162*>(&bu);
    const float2 a01 = PLA_BF1622FLOAT2(ap[0]), a23 = PLA_BF1622FLOAT2(ap[1]);
    const float2 b01 = PLA_BF1622FLOAT2(bp[0]), b23 = PLA_BF1622FLOAT2(bp[1]);
    af[0] = a01.x; af[1] = a01.y; af[2] = a23.x; af[3] = a23.y;
    bf[0] = b01.x; bf[1] = b01.y; bf[2] = b23.x; bf[3] = b23.y;
  } else {
    const int64_t row0 = (int64_t(first) * key_heads + head) * 128 + lane * 4;
    const int64_t row1 = (int64_t(second) * key_heads + head) * 128 + lane * 4;
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
      af[j] = PLA_BF162FLOAT(k[row0 + j]);
      bf[j] = PLA_BF162FLOAT(k[row1 + j]);
    }
  }
  float dot32 = 0.f, absolute32 = 0.f;
  bool exact_products = true;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    const float product = __fmul_rn(af[j], bf[j]);
    const uint32_t am = __float_as_uint(af[j]) & 0x7fffffffu;
    const uint32_t bm = __float_as_uint(bf[j]) & 0x7fffffffu;
    const uint32_t pm = __float_as_uint(product) & 0x7fffffffu;
    exact_products = exact_products && am < 0x7f800000u && bm < 0x7f800000u &&
        ((am == 0 || bm == 0) || (pm >= 0x00800000u && pm < 0x7f800000u));
    dot32 = __fadd_rn(dot32, product);
    absolute32 = __fadd_rn(absolute32, __uint_as_float(pm));
  }
  bool nonparallel = false;
  if (lane == 0) {
    const float a0 = af[0], a1 = af[1], b0 = bf[0], b1 = bf[1];
    const uint32_t a0m = __float_as_uint(a0) & 0x7fffffffu;
    const uint32_t a1m = __float_as_uint(a1) & 0x7fffffffu;
    const uint32_t b0m = __float_as_uint(b0) & 0x7fffffffu;
    const uint32_t b1m = __float_as_uint(b1) & 0x7fffffffu;
    const bool finite_inputs =
        (a0m == 0 || (a0m >= 0x00800000u && a0m < 0x7f800000u)) &&
        (a1m == 0 || (a1m >= 0x00800000u && a1m < 0x7f800000u)) &&
        (b0m == 0 || (b0m >= 0x00800000u && b0m < 0x7f800000u)) &&
        (b1m == 0 || (b1m >= 0x00800000u && b1m < 0x7f800000u));
    const float p = __fmul_rn(a0, b1), q = __fmul_rn(a1, b0);
    const uint32_t pm = __float_as_uint(p) & 0x7fffffffu;
    const uint32_t qm = __float_as_uint(q) & 0x7fffffffu;
    const bool exact_p = a0m == 0 || b1m == 0 || (pm >= 0x00800000u && pm < 0x7f800000u);
    const bool exact_q = a1m == 0 || b0m == 0 || (qm >= 0x00800000u && qm < 0x7f800000u);
    const bool overlap = (a0m != 0 && b0m != 0) || (a1m != 0 && b1m != 0);
    nonparallel = finite_inputs && exact_p && exact_q && overlap && p != q;
  }
  nonparallel = __any_sync(0xffffffffu, nonparallel);
  exact_products = __all_sync(0xffffffffu, exact_products);
  CUTE_UNROLL
  for (int offset = 16; offset; offset >>= 1) {
    dot32 = __fadd_rn(dot32, __shfl_xor_sync(0xffffffffu, dot32, offset));
    absolute32 = __fadd_rn(absolute32, __shfl_xor_sync(0xffffffffu, absolute32, offset));
  }
  const float bound32 = __fadd_rn(__fmul_rn(absolute32, 0x1p-20f), 0x1p-119f);
  const bool finite_sums = (__float_as_uint(dot32) & 0x7f800000u) != 0x7f800000u &&
                           (__float_as_uint(absolute32) & 0x7f800000u) != 0x7f800000u;
  const bool reject = nonparallel && exact_products && finite_sums && fabsf(dot32) > bound32;
  if (__all_sync(0xffffffffu, reject)) return false;

  double a[4], b[4];
  bool finite = true, nonzero_a = false, nonzero_b = false, overlap = false;
  int pivot = 128;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    const int dk = lane * 4 + j;
    const float av = af[j], bv = bf[j];
    a[j] = double(av); b[j] = double(bv);
    finite = finite && (__float_as_uint(av) & 0x7f800000u) != 0x7f800000u
                    && (__float_as_uint(bv) & 0x7f800000u) != 0x7f800000u;
    nonzero_a = nonzero_a || a[j] != 0.;
    nonzero_b = nonzero_b || b[j] != 0.;
    overlap = overlap || (a[j] != 0. && b[j] != 0.);
    if (a[j] != 0. && dk < pivot) pivot = dk;
  }
  if (__any_sync(0xffffffffu, !finite) ||
      !__any_sync(0xffffffffu, nonzero_a) ||
      !__any_sync(0xffffffffu, nonzero_b)) return true;
  if (!__any_sync(0xffffffffu, overlap)) return true;
  double dot64 = 0., absolute64 = 0.;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    const double product = a[j] * b[j];
    dot64 += product;
    absolute64 += fabs(product);
  }
  dot64 = wph_warp_sum_f64(dot64);
  absolute64 = wph_warp_sum_f64(absolute64);
  if (__any_sync(0xffffffffu, fabs(dot64) <= absolute64 * 0x1p-49)) return true;
  CUTE_UNROLL
  for (int offset = 16; offset; offset >>= 1) {
    const int other = __shfl_xor_sync(0xffffffffu, pivot, offset);
    pivot = pivot < other ? pivot : other;
  }
  double pa = 0., pb = 0.;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    if ((pivot & 3) == j) { pa = a[j]; pb = b[j]; }
  }
  pa = __shfl_sync(0xffffffffu, pa, pivot >> 2);
  pb = __shfl_sync(0xffffffffu, pb, pivot >> 2);
  bool parallel = true;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j)
    parallel = parallel && a[j] * pb == b[j] * pa;
  return __all_sync(0xffffffffu, parallel);
}

__device__ __forceinline__ float wph_warp_inclusive_scan(float v, int lane) {
  CUTE_UNROLL
  for (int off = 1; off < 32; off <<= 1) {
    const float prev = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += prev;
  }
  return v;
}

__device__ __forceinline__ int wph_swz32_off(int row, int col) {
  return (row << 5) | (col ^ (((row >> 1) & 3) << 3));
}

__device__ __forceinline__ void wph_mma16(
    float d[8], const uint32_t a[4], const uint32_t b[4]) {
  fq::ppu_mma_impl<FoldE>(
      d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
      a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
      d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
}

__device__ __forceinline__ void wph_gemm32_tril_1warp(
    const FoldE* A_swz, const FoldE* B_swz,
    float c00[8], float c10[8], float c11[8]) {
  using CE = typename fq::ElementTraits<FoldE>::CuteType;
  using TsmA = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, false, false, 4>;
  using TsmB = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, true, false, 4>;
  void* baseA = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(A_swz));
  void* baseB = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(B_swz));
  CUTE_UNROLL
  for (int i = 0; i < 8; ++i) { c00[i] = 0.f; c10[i] = 0.f; c11[i] = 0.f; }
  CUTE_UNROLL
  for (int kt = 0; kt < 8; ++kt) {
    const int cube = kt >> 1;
    const int col = (kt & 1) * 16;
    uint32_t a0[4], a1[4], b0[4], b1[4];
    TsmA::copy(reinterpret_cast<int*>(a0), baseA, col, 0, cube, 0);
    TsmA::copy(reinterpret_cast<int*>(a1), baseA, col, 16, cube, 0);
    TsmB::copy(reinterpret_cast<int*>(b0), baseB, col, 0, cube, 0);
    TsmB::copy(reinterpret_cast<int*>(b1), baseB, col, 16, cube, 0);
    wph_mma16(c00, a0, b0);
    wph_mma16(c10, a1, b0);
    wph_mma16(c11, a1, b1);
  }
}

__device__ __forceinline__ void wph_gemm16_tile_1warp(
    const FoldE* A_swz, const FoldE* B_swz, int rowA, int rowB, float c[8]) {
  using CE = typename fq::ElementTraits<FoldE>::CuteType;
  using TsmA = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, false, false, 4>;
  using TsmB = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, true, false, 4>;
  void* baseA = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(A_swz));
  void* baseB = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(B_swz));
  CUTE_UNROLL
  for (int i = 0; i < 8; ++i) c[i] = 0.f;
  CUTE_UNROLL
  for (int kt = 0; kt < 8; ++kt) {
    const int cube = kt >> 1;
    const int col = (kt & 1) * 16;
    uint32_t a[4], b[4];
    TsmA::copy(reinterpret_cast<int*>(a), baseA, col, rowA, cube, 0);
    TsmB::copy(reinterpret_cast<int*>(b), baseB, col, rowB, cube, 0);
    wph_mma16(c, a, b);
  }
}

__device__ __forceinline__ void wph_store_tile_ld20(
    float* dst, const float c[8], int lane) {
  const int lr0 = lane >> 2, lr1 = lr0 + 8;
  const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
  *reinterpret_cast<float2*>(&dst[lr0 * 20 + lc0]) = make_float2(c[0], c[1]);
  *reinterpret_cast<float2*>(&dst[lr1 * 20 + lc0]) = make_float2(c[2], c[3]);
  *reinterpret_cast<float2*>(&dst[lr0 * 20 + lc1]) = make_float2(c[4], c[5]);
  *reinterpret_cast<float2*>(&dst[lr1 * 20 + lc1]) = make_float2(c[6], c[7]);
}

__device__ __forceinline__ void wph_pack_pg_from_regs(
    const float qk[8], const float* gs, float scale, int rb, int cb,
    int actual, int lane, uint32_t out_u32[4]) {
  const int lr0 = lane >> 2, lr1 = lr0 + 8;
  const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
  const int r0 = rb + lr0, r1 = rb + lr1;
  const int c0 = cb + lc0, c1 = cb + lc1;
  const float gr0 = gs[r0], gr1 = gs[r1];
  const float2 gc0 = *reinterpret_cast<const float2*>(&gs[c0]);
  const float2 gc1 = *reinterpret_cast<const float2*>(&gs[c1]);
  auto pack2 = [&](int r, int c, float gr, float2 gc, float v0, float v1) -> uint32_t {
    const bool ok = r < actual;
    const float p0 = (ok && r >= c) ? (scale * exp2f((gr - gc.x) * FF_LOG2E) * v0) : 0.f;
    const float p1 = (ok && r >= c + 1) ? (scale * exp2f((gr - gc.y) * FF_LOG2E) * v1) : 0.f;
    const __ppu_bfloat162 bp = PLA_FLOATS2BF162_RN(p0, p1);
    return *reinterpret_cast<const uint32_t*>(&bp);
  };
  out_u32[0] = pack2(r0, c0, gr0, gc0, qk[0], qk[1]);
  out_u32[1] = pack2(r1, c0, gr1, gc0, qk[2], qk[3]);
  out_u32[2] = pack2(r0, c1, gr0, gc1, qk[4], qk[5]);
  out_u32[3] = pack2(r1, c1, gr1, gc1, qk[6], qk[7]);
}

__device__ __forceinline__ void wph_pack_pg_from_ld20(
    const float* qk_tile, const float* gs, float scale, int rb, int cb,
    int actual, int lane, uint32_t out_u32[4]) {
  const int lr0 = lane >> 2, lr1 = lr0 + 8;
  const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
  const float2 f0 = *reinterpret_cast<const float2*>(&qk_tile[lr0 * 20 + lc0]);
  const float2 f1 = *reinterpret_cast<const float2*>(&qk_tile[lr1 * 20 + lc0]);
  const float2 f2 = *reinterpret_cast<const float2*>(&qk_tile[lr0 * 20 + lc1]);
  const float2 f3 = *reinterpret_cast<const float2*>(&qk_tile[lr1 * 20 + lc1]);
  const float qk[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
  wph_pack_pg_from_regs(qk, gs, scale, rb, cb, actual, lane, out_u32);
}

__device__ __forceinline__ void wph_store_swz32_u32(
    FoldE* swz, int rb, int cb, int lane, const uint32_t u[4]) {
  const int lr0 = lane >> 2, lr1 = lr0 + 8;
  const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
  *reinterpret_cast<uint32_t*>(swz + wph_swz32_off(rb + lr0, cb + lc0)) = u[0];
  *reinterpret_cast<uint32_t*>(swz + wph_swz32_off(rb + lr1, cb + lc0)) = u[1];
  *reinterpret_cast<uint32_t*>(swz + wph_swz32_off(rb + lr0, cb + lc1)) = u[2];
  *reinterpret_cast<uint32_t*>(swz + wph_swz32_off(rb + lr1, cb + lc1)) = u[3];
}

__device__ __forceinline__ void wph_make_ag_bfrag(
    const uint32_t a_u32[4], const float* gs, const float* bs,
    int rb, int cb, int actual, int lane, uint32_t ag_b[4]) {
  const int lr0 = lane >> 2, lr1 = lr0 + 8;
  const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
  const int r0 = rb + lr0, r1 = rb + lr1;
  const int c0 = cb + lc0, c1 = cb + lc1;
  const float gr0 = gs[r0], gr1 = gs[r1];
  const float2 gc0 = *reinterpret_cast<const float2*>(&gs[c0]);
  const float2 gc1 = *reinterpret_cast<const float2*>(&gs[c1]);
  const float2 bc0 = *reinterpret_cast<const float2*>(&bs[c0]);
  const float2 bc1 = *reinterpret_cast<const float2*>(&bs[c1]);
  auto xform = [&](int r, int c, float gr, float2 gc, float2 bc, uint32_t u) -> uint32_t {
    const float2 av = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&u));
    const bool ok = r < actual;
    const float w0 = (ok && r >= c) ? (av.x * exp2f((gr - gc.x) * FF_LOG2E) * bc.x) : 0.f;
    const float w1 = (ok && r >= c + 1) ? (av.y * exp2f((gr - gc.y) * FF_LOG2E) * bc.y) : 0.f;
    const __ppu_bfloat162 bp = PLA_FLOATS2BF162_RN(w0, w1);
    return *reinterpret_cast<const uint32_t*>(&bp);
  };
  uint32_t c_regs[4];
  c_regs[0] = xform(r0, c0, gr0, gc0, bc0, a_u32[0]);
  c_regs[1] = xform(r1, c0, gr1, gc0, bc0, a_u32[1]);
  c_regs[2] = xform(r0, c1, gr0, gc1, bc1, a_u32[2]);
  c_regs[3] = xform(r1, c1, gr1, gc1, bc1, a_u32[3]);
  fq::cfrag_to_bfrag_swizzle_u32(c_regs, ag_b, lane);
}

template <bool PgInSmem>
__device__ __forceinline__ void wph_solve_r_m_1warp(
    const FoldE* kb, const float* gram00, const float* gram11,
    const uint32_t l10_a_regs[4], FoldE* ab_swz,
    const FoldE* pg_swz, const float* qk00, const float* qk10, const float* qk11,
    const float* gs, const float* bs, const float* rs,
    FoldE* coefficients, int begin, int actual, int head, int tokens, int heads,
    float scale, int lane, int mt_start) {
  constexpr int C = 32, D = 128;
  using CE = typename fq::ElementTraits<FoldE>::CuteType;
  using TsmA1 = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, false, false, 1>;
  using TsmA_T = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, false, true, 1>;
  using TsmB_T = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, true, true, 1>;
  const int lr0 = lane >> 2, lr1 = lr0 + 8;
  const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
  const FoldE zero_e = fq::float_to_element<FoldE>(0.f);
  const uint32_t zero4[4] = {0u, 0u, 0u, 0u};

  // 1. Diagonal 16x16 triangular solve (a00 in lanes 0..15, a11 in lanes 16..31).
  {
    const int half = lane >> 4, col = lane & 15;
    const float* gdiag = half ? gram11 : gram00;
    float column[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) column[i] = 0.f;
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += gdiag[row * 20 + j] * column[j];
      const int gr = half * 16 + row;
      column[row] = (col == row) ? 1.f : ((col < row) ? -bs[gr] * sum : 0.f);
      ab_swz[wph_swz32_off(gr, half * 16 + col)] =
          (gr < actual) ? PLA_FLOAT2BF16_RN(column[row]) : zero_e;
    }
    wph_store_swz32_u32(ab_swz, 0, 16, lane, zero4);
    if (actual <= 16) wph_store_swz32_u32(ab_swz, 16, 0, lane, zero4);
  }
  __syncwarp();

  void* ab_base = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(ab_swz));
  // 2. Off-diagonal A10 = -a11 @ (l10 @ a00).
  if (actual > 16) {
    uint32_t a0_b[4], a1_a[4], s_c[4], s_b[4];
    TsmB_T::copy(reinterpret_cast<int*>(a0_b), ab_base, 0, 0, 0, 0);
    float accS[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wph_mma16(accS, l10_a_regs, a0_b);
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const __ppu_bfloat162 bp = PLA_FLOATS2BF162_RN(-accS[2 * i], -accS[2 * i + 1]);
      s_c[i] = *reinterpret_cast<const uint32_t*>(&bp);
    }
    fq::cfrag_to_bfrag_swizzle_u32(s_c, s_b, lane);
    TsmA1::copy(reinterpret_cast<int*>(a1_a), ab_base, 16, 16, 0, 0);
    float accA[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wph_mma16(accA, a1_a, s_b);
    uint32_t a10_u[4];
    const bool ok0 = (16 + lr0) < actual;
    const bool ok1 = (16 + lr1) < actual;
    const __ppu_bfloat162 p0 = PLA_FLOATS2BF162_RN(ok0 ? accA[0] : 0.f, ok0 ? accA[1] : 0.f);
    const __ppu_bfloat162 p1 = PLA_FLOATS2BF162_RN(ok1 ? accA[2] : 0.f, ok1 ? accA[3] : 0.f);
    const __ppu_bfloat162 p2 = PLA_FLOATS2BF162_RN(ok0 ? accA[4] : 0.f, ok0 ? accA[5] : 0.f);
    const __ppu_bfloat162 p3 = PLA_FLOATS2BF162_RN(ok1 ? accA[6] : 0.f, ok1 ? accA[7] : 0.f);
    a10_u[0] = *reinterpret_cast<const uint32_t*>(&p0);
    a10_u[1] = *reinterpret_cast<const uint32_t*>(&p1);
    a10_u[2] = *reinterpret_cast<const uint32_t*>(&p2);
    a10_u[3] = *reinterpret_cast<const uint32_t*>(&p3);
    wph_store_swz32_u32(ab_swz, 16, 0, lane, a10_u);
  }
  __syncwarp();

  // 3. R = K^T @ A^T * diag(beta * rs): 24 MMAs (skips identically zero A01!).
  {
    uint32_t aB00[4], aB10[4], aB11[4];
    TsmB_T::copy(reinterpret_cast<int*>(aB00), ab_base, 0, 0, 0, 0);
    TsmB_T::copy(reinterpret_cast<int*>(aB10), ab_base, 16, 0, 0, 0);
    TsmB_T::copy(reinterpret_cast<int*>(aB11), ab_base, 16, 16, 0, 0);
    const float sc00x = bs[lc0] * rs[lc0], sc00y = bs[lc0 + 1] * rs[lc0 + 1];
    const float sc01x = bs[lc1] * rs[lc1], sc01y = bs[lc1 + 1] * rs[lc1 + 1];
    const float sc10x = bs[16 + lc0] * rs[16 + lc0], sc10y = bs[16 + lc0 + 1] * rs[16 + lc0 + 1];
    const float sc11x = bs[16 + lc1] * rs[16 + lc1], sc11y = bs[16 + lc1 + 1] * rs[16 + lc1 + 1];
    void* kb_base = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(kb));
    const int64_t r_base = ((int64_t)head * tokens + begin) * D;
    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
      const int mt = (mt_start + step) & 7;
      const int cube = mt >> 1, dk_in_cube = (mt & 1) * 16, dk_base = mt * 16;
      uint32_t kA0[4], kA1[4];
      TsmA_T::copy(reinterpret_cast<int*>(kA0), kb_base, 0, dk_in_cube, 0, cube);
      TsmA_T::copy(reinterpret_cast<int*>(kA1), kb_base, 16, dk_in_cube, 0, cube);
      float r0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float r1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      wph_mma16(r0, kA0, aB00);
      wph_mma16(r0, kA1, aB10);
      wph_mma16(r1, kA1, aB11);
      const int dk0 = dk_base + lr0, dk1 = dk_base + lr1;
      if (actual == C) {
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + lc0) =
            PLA_FLOATS2BF162_RN(r0[0] * sc00x, r0[1] * sc00y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + lc0) =
            PLA_FLOATS2BF162_RN(r0[2] * sc00x, r0[3] * sc00y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + lc1) =
            PLA_FLOATS2BF162_RN(r0[4] * sc01x, r0[5] * sc01y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + lc1) =
            PLA_FLOATS2BF162_RN(r0[6] * sc01x, r0[7] * sc01y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + 16 + lc0) =
            PLA_FLOATS2BF162_RN(r1[0] * sc10x, r1[1] * sc10y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + 16 + lc0) =
            PLA_FLOATS2BF162_RN(r1[2] * sc10x, r1[3] * sc10y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + 16 + lc1) =
            PLA_FLOATS2BF162_RN(r1[4] * sc11x, r1[5] * sc11y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + 16 + lc1) =
            PLA_FLOATS2BF162_RN(r1[6] * sc11x, r1[7] * sc11y);
      } else {
        auto st_tail = [&](int dk, int cs, float v) {
          if (cs < actual) coefficients[r_base + dk * actual + cs] = PLA_FLOAT2BF16_RN(v);
        };
        st_tail(dk0, lc0, r0[0] * sc00x); st_tail(dk0, lc0 + 1, r0[1] * sc00y);
        st_tail(dk1, lc0, r0[2] * sc00x); st_tail(dk1, lc0 + 1, r0[3] * sc00y);
        st_tail(dk0, lc1, r0[4] * sc01x); st_tail(dk0, lc1 + 1, r0[5] * sc01y);
        st_tail(dk1, lc1, r0[6] * sc01x); st_tail(dk1, lc1 + 1, r0[7] * sc01y);
        st_tail(dk0, 16 + lc0, r1[0] * sc10x); st_tail(dk0, 16 + lc0 + 1, r1[1] * sc10y);
        st_tail(dk1, 16 + lc0, r1[2] * sc10x); st_tail(dk1, 16 + lc0 + 1, r1[3] * sc10y);
        st_tail(dk0, 16 + lc1, r1[4] * sc11x); st_tail(dk0, 16 + lc1 + 1, r1[5] * sc11y);
        st_tail(dk1, 16 + lc1, r1[6] * sc11x); st_tail(dk1, 16 + lc1 + 1, r1[7] * sc11y);
      }
    }
  }

  // 4. M = Pg @ Ag: 4 MMAs (lower-triangular product), staged 1 tile at a time to keep vreg <= 128!
  {
    const int64_t m_base = folded_m_offset(begin, head, 0, tokens, heads);
    auto st_m_tile = [&](int rb, int cb, const float m[8]) {
      if (rb + lr0 < actual) {
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr0, cb + lc0)) =
            PLA_FLOATS2BF162_RN(m[0], m[1]);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr0, cb + lc1)) =
            PLA_FLOATS2BF162_RN(m[4], m[5]);
      }
      if (rb + lr1 < actual) {
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr1, cb + lc0)) =
            PLA_FLOATS2BF162_RN(m[2], m[3]);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr1, cb + lc1)) =
            PLA_FLOATS2BF162_RN(m[6], m[7]);
      }
    };
    void* pg_base = PgInSmem ? reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(pg_swz)) : nullptr;

    uint32_t a_tmp[4], agB00[4], pA_tmp[4];
    TsmA1::copy(reinterpret_cast<int*>(a_tmp), ab_base, 0, 0, 0, 0);
    wph_make_ag_bfrag(a_tmp, gs, bs, 0, 0, actual, lane, agB00);
    if constexpr (PgInSmem) TsmA1::copy(reinterpret_cast<int*>(pA_tmp), pg_base, 0, 0, 0, 0);
    else wph_pack_pg_from_ld20(qk00, gs, scale, 0, 0, actual, lane, pA_tmp);
    {
      float m00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      wph_mma16(m00, pA_tmp, agB00);
      st_m_tile(0, 0, m00);
    }

    if constexpr (PgInSmem) TsmA1::copy(reinterpret_cast<int*>(pA_tmp), pg_base, 0, 16, 0, 0);
    else wph_pack_pg_from_ld20(qk10, gs, scale, 16, 0, actual, lane, pA_tmp);
    float m10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wph_mma16(m10, pA_tmp, agB00);

    uint32_t agB10[4], pA11[4];
    TsmA1::copy(reinterpret_cast<int*>(a_tmp), ab_base, 0, 16, 0, 0);
    wph_make_ag_bfrag(a_tmp, gs, bs, 16, 0, actual, lane, agB10);
    if constexpr (PgInSmem) TsmA1::copy(reinterpret_cast<int*>(pA11), pg_base, 16, 16, 0, 0);
    else wph_pack_pg_from_ld20(qk11, gs, scale, 16, 16, actual, lane, pA11);
    wph_mma16(m10, pA11, agB10);
    st_m_tile(16, 0, m10);

    uint32_t agB11[4];
    TsmA1::copy(reinterpret_cast<int*>(a_tmp), ab_base, 16, 16, 0, 0);
    wph_make_ag_bfrag(a_tmp, gs, bs, 16, 16, actual, lane, agB11);
    {
      float m11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      wph_mma16(m11, pA11, agB11);
      st_m_tile(16, 16, m11);
    }

    if (lr0 < actual) {
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr0, 16 + lc0)) = 0u;
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr0, 16 + lc1)) = 0u;
    }
    if (lr1 < actual) {
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr1, 16 + lc0)) = 0u;
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr1, 16 + lc1)) = 0u;
    }
  }
}

// 1-warp (32-thread), 16 KiB SMEM, zero-__syncthreads(), zero-bank-conflict G=1 coeff kernel.
template <bool FuseCSG = false>
__global__ void __launch_bounds__(32, 8)
gdn_folded_coeff_g1_1w_kernel(
    const FoldE* __restrict__ q, const FoldE* __restrict__ k,
    const float* __restrict__ beta, const float* __restrict__ g,
    FoldE* __restrict__ coefficients, const int* __restrict__ cu,
    const int* __restrict__ chunks, int count, int tokens, float scale,
    int heads, int qk_heads,
    float* __restrict__ g_cum_out, int32_t* __restrict__ flags) {
  constexpr int C = 32, D = 128;
  const int task = blockIdx.x;
  const int chunk = task / qk_heads;
  if (chunk >= count) return;
  const int head = task - chunk * qk_heads;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int lane = threadIdx.x;
  if constexpr (FuseCSG) {
    if (task == 0 && lane == 0 && cu[0] != 0) __trap();
  }
  const int seq_start = cu[seq];
  const int seq_end = cu[seq + 1];
  if constexpr (FuseCSG) {
    if (seq_start < 0 || seq_end < seq_start || seq_end > tokens) __trap();
  }
  const int begin = seq_start + ci * C;
  const int actual = min(C, seq_end - begin);
  if (actual <= 0) return;

  __shared__ __align__(16) FoldE kb[C * D];         // 8,192 B
  __shared__ __align__(16) union {
    FoldE qb[C * D];                                // 8,192 B
    struct {
      float gram00[16 * 20];                        // 1,280 B
      float gram11[16 * 20];                        // 1,280 B
      float gs[C];                                  // 128 B
      float bs[C];                                  // 128 B
      float rs[C];                                  // 128 B
      char pad[4096 - (2 * 16 * 20 + 3 * C) * 4];   // aligns ab_swz to +4096 B
      FoldE ab_swz[C * C];                          // 2,048 B
      FoldE pg_swz[C * C];                          // 2,048 B
    } work;
  } u;
  static_assert(sizeof(u) == 8192, "g1_1w union must stay 8 KiB");

  if (lane == 0) {
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * qk_heads * D + head * D, qk_heads * D, actual);
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        u.qb, q + (int64_t)begin * qk_heads * D + head * D, qk_heads * D, actual);
  }
  ff_aiu_commit();
  float g_val = lane < actual ? g[(int64_t)(begin + lane) * heads + head] : 0.f;
  const float b_val = lane < actual ? beta[(int64_t)(begin + lane) * heads + head] : 0.f;
  if constexpr (FuseCSG) {
    g_val = wph_warp_inclusive_scan(g_val, lane);
    if (g_cum_out != nullptr && lane < actual)
      g_cum_out[(int64_t)(begin + lane) * heads + head] = g_val;
    const int seq_len = seq_end - seq_start;
    if (seq_len <= 3) {
      if (ci == 0 && lane == 0) atomicOr(flags + int64_t(seq) * qk_heads + head, 1);
    } else {
      bool trig = __any_sync(0xffffffffu, lane < actual && b_val == 1.0f);
      if (!trig && actual >= 2)
        trig = wph_structural_pair_bf16(k, begin, begin + 1, qk_heads, head, lane);
      if (trig && lane == 0) atomicOr(flags + int64_t(seq) * qk_heads + head, 1);
    }
  }
  const float g_last = __shfl_sync(0xffffffffu, g_val, actual - 1);
  if (lane < actual)
    *reinterpret_cast<float*>(coefficients + folded_g_offset(begin + lane, head, tokens, heads)) =
        exp2f(g_val * FF_LOG2E);
  ff_aiu_wait_group<0>();
  __syncwarp();

  float qk00[8], qk10[8], qk11[8];
  wph_gemm32_tril_1warp(u.qb, kb, qk00, qk10, qk11);
  __syncwarp();

  // qb is now dead; publish gs/bs/rs and pg_swz into u.work.
  u.work.gs[lane] = g_val;
  u.work.bs[lane] = b_val;
  u.work.rs[lane] = lane < actual ? exp2f((g_last - g_val) * FF_LOG2E) : 0.f;
  __syncwarp();
  {
    uint32_t pg_u[4];
    wph_pack_pg_from_regs(qk00, u.work.gs, scale, 0, 0, actual, lane, pg_u);
    wph_store_swz32_u32(u.work.pg_swz, 0, 0, lane, pg_u);
    wph_pack_pg_from_regs(qk10, u.work.gs, scale, 16, 0, actual, lane, pg_u);
    wph_store_swz32_u32(u.work.pg_swz, 16, 0, lane, pg_u);
    wph_pack_pg_from_regs(qk11, u.work.gs, scale, 16, 16, actual, lane, pg_u);
    wph_store_swz32_u32(u.work.pg_swz, 16, 16, lane, pg_u);
  }

  float g00[8], g10[8], g11[8];
  wph_gemm32_tril_1warp(kb, kb, g00, g10, g11);
  wph_store_tile_ld20(u.work.gram00, g00, lane);
  wph_store_tile_ld20(u.work.gram11, g11, lane);
  uint32_t l10_a_regs[4];
  {
    const int lr0 = lane >> 2, lr1 = lr0 + 8;
    const float b0 = (16 + lr0 < actual) ? u.work.bs[16 + lr0] : 0.f;
    const float b1 = (16 + lr1 < actual) ? u.work.bs[16 + lr1] : 0.f;
    const __ppu_bfloat162 p0 = PLA_FLOATS2BF162_RN(g10[0] * b0, g10[1] * b0);
    const __ppu_bfloat162 p1 = PLA_FLOATS2BF162_RN(g10[2] * b1, g10[3] * b1);
    const __ppu_bfloat162 p2 = PLA_FLOATS2BF162_RN(g10[4] * b0, g10[5] * b0);
    const __ppu_bfloat162 p3 = PLA_FLOATS2BF162_RN(g10[6] * b1, g10[7] * b1);
    l10_a_regs[0] = *reinterpret_cast<const uint32_t*>(&p0);
    l10_a_regs[1] = *reinterpret_cast<const uint32_t*>(&p1);
    l10_a_regs[2] = *reinterpret_cast<const uint32_t*>(&p2);
    l10_a_regs[3] = *reinterpret_cast<const uint32_t*>(&p3);
  }
  __syncwarp();

  wph_solve_r_m_1warp<true>(
      kb, u.work.gram00, u.work.gram11, l10_a_regs, u.work.ab_swz,
      u.work.pg_swz, nullptr, nullptr, nullptr,
      u.work.gs, u.work.bs, u.work.rs,
      coefficients, begin, actual, head, tokens, heads, scale, lane,
      (blockIdx.x & 3) * 2);
}


// 2-warp (64-thread), 16 KiB SMEM cooperating G=1 coeff kernel:
// Phase 1: warp 0 computes QK, warp 1 computes KK simultaneously.
// Phase 2: warp 0 builds Pg, warp 1 solves A (a00/a11 + A10) simultaneously.
// Phase 3: warp 0 computes M + R[0..2], warp 1 computes R[3..7] simultaneously.
template <bool FuseCSG = false>
__global__ void __launch_bounds__(64, 16)
gdn_folded_coeff_g1_2w_kernel(
    const FoldE* __restrict__ q, const FoldE* __restrict__ k,
    const float* __restrict__ beta, const float* __restrict__ g,
    FoldE* __restrict__ coefficients, const int* __restrict__ cu,
    const int* __restrict__ chunks, int count, int tokens, float scale,
    int heads, int qk_heads,
    float* __restrict__ g_cum_out, int32_t* __restrict__ flags) {
  constexpr int C = 32, D = 128;
  const int task = blockIdx.x;
  const int chunk = task / qk_heads;
  if (chunk >= count) return;
  const int head = task - chunk * qk_heads;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if constexpr (FuseCSG) {
    if (task == 0 && threadIdx.x == 0 && cu[0] != 0) __trap();
  }
  const int seq_start = cu[seq];
  const int seq_end = cu[seq + 1];
  if constexpr (FuseCSG) {
    if (seq_start < 0 || seq_end < seq_start || seq_end > tokens) __trap();
  }
  const int begin = seq_start + ci * C;
  const int actual = min(C, seq_end - begin);
  if (actual <= 0) return;

  __shared__ __align__(16) FoldE kb[C * D];         // 8,192 B (offset 0)
  __shared__ __align__(16) union {
    FoldE qb[C * D];                                // 8,192 B (offset 8,192)
    struct {
      float gram00[16 * 20];                        // 1,280 B (+0)
      float gram11[16 * 20];                        // 1,280 B (+1,280)
      float gs[C];                                  //   128 B (+2,560)
      float bs[C];                                  //   128 B (+2,688)
      float rs[C];                                  //   128 B (+2,816)
      char pad0[3072 - (2 * 16 * 20 + 3 * C) * 4];  //   128 B -> +3,072 (11,264 B, Group 3)
      FoldE ab_swz[C * C];                          // 2,048 B (+3,072 -> Groups 3, 0)
      FoldE pg_swz[C * C];                          // 2,048 B (+5,120 -> Groups 1, 2)
      char pad1[1024];                              // 1,024 B
    } work;
  } u;
  static_assert(sizeof(u) == 8192, "g1_2w union must stay 8 KiB");

  if (warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * qk_heads * D + head * D, qk_heads * D, actual);
  if (warp == 1 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        u.qb, q + (int64_t)begin * qk_heads * D + head * D, qk_heads * D, actual);
  ff_aiu_commit();

  float g_val = 0.f, r_val = 0.f;
  const float b_val = lane < actual ? beta[(int64_t)(begin + lane) * heads + head] : 0.f;
  if (warp == 0) {
    g_val = lane < actual ? g[(int64_t)(begin + lane) * heads + head] : 0.f;
    if constexpr (FuseCSG) {
      g_val = wph_warp_inclusive_scan(g_val, lane);
      if (g_cum_out != nullptr && lane < actual)
        g_cum_out[(int64_t)(begin + lane) * heads + head] = g_val;
      const int seq_len = seq_end - seq_start;
      if (seq_len <= 3) {
        if (ci == 0 && lane == 0) atomicOr(flags + int64_t(seq) * qk_heads + head, 1);
      } else {
        const bool trig_b = __any_sync(0xffffffffu, lane < actual && b_val == 1.0f);
        if (trig_b && lane == 0) atomicOr(flags + int64_t(seq) * qk_heads + head, 1);
      }
    }
    const float g_last = __shfl_sync(0xffffffffu, g_val, actual - 1);
    r_val = lane < actual ? exp2f((g_last - g_val) * FF_LOG2E) : 0.f;
    if (lane < actual)
      *reinterpret_cast<float*>(coefficients + folded_g_offset(begin + lane, head, tokens, heads)) =
          exp2f(g_val * FF_LOG2E);
  } else {
    if constexpr (FuseCSG) {
      const int seq_len = seq_end - seq_start;
      if (seq_len > 3 && actual >= 2) {
        const bool trig_k = wph_structural_pair_bf16(k, begin, begin + 1, qk_heads, head, lane);
        if (trig_k && lane == 0) atomicOr(flags + int64_t(seq) * qk_heads + head, 1);
      }
    }
  }
  ff_aiu_wait_group<0>();
  __syncthreads();

  // Phase 1 (parallel): warp 0 computes QK, warp 1 computes KK simultaneously!
  float t00[8], t10[8], t11[8];
  wph_gemm32_tril_1warp(warp == 0 ? u.qb : kb, kb, t00, t10, t11);
  __syncthreads();  // u.qb is now dead; u.work is safe to populate.

  if (warp == 0) {
    u.work.gs[lane] = g_val;
    u.work.rs[lane] = r_val;
  } else {
    u.work.bs[lane] = b_val;
    wph_store_tile_ld20(u.work.gram00, t00, lane);
    wph_store_tile_ld20(u.work.gram11, t11, lane);
  }
  __syncwarp();

  using CE = typename fq::ElementTraits<FoldE>::CuteType;
  using TsmA1 = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, false, false, 1>;
  using TsmA_T = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, false, true, 1>;
  using TsmB_T = cute::PPU0015_TSM_LD_SWZL<CE, 32, 32, true, true, 1>;
  const int lr0 = lane >> 2, lr1 = lr0 + 8;
  const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
  uint32_t l10_a_regs[4];
  if (warp == 0) {
    uint32_t pg_u[4];
    wph_pack_pg_from_regs(t00, u.work.gs, scale, 0, 0, actual, lane, pg_u);
    wph_store_swz32_u32(u.work.pg_swz, 0, 0, lane, pg_u);
    wph_pack_pg_from_regs(t10, u.work.gs, scale, 16, 0, actual, lane, pg_u);
    wph_store_swz32_u32(u.work.pg_swz, 16, 0, lane, pg_u);
    wph_pack_pg_from_regs(t11, u.work.gs, scale, 16, 16, actual, lane, pg_u);
    wph_store_swz32_u32(u.work.pg_swz, 16, 16, lane, pg_u);
  } else {
    const FoldE zero_e = fq::float_to_element<FoldE>(0.f);
    const uint32_t zero4[4] = {0u, 0u, 0u, 0u};
    const float b0 = (16 + lr0 < actual) ? u.work.bs[16 + lr0] : 0.f;
    const float b1 = (16 + lr1 < actual) ? u.work.bs[16 + lr1] : 0.f;
    const __ppu_bfloat162 p0 = PLA_FLOATS2BF162_RN(t10[0] * b0, t10[1] * b0);
    const __ppu_bfloat162 p1 = PLA_FLOATS2BF162_RN(t10[2] * b1, t10[3] * b1);
    const __ppu_bfloat162 p2 = PLA_FLOATS2BF162_RN(t10[4] * b0, t10[5] * b0);
    const __ppu_bfloat162 p3 = PLA_FLOATS2BF162_RN(t10[6] * b1, t10[7] * b1);
    l10_a_regs[0] = *reinterpret_cast<const uint32_t*>(&p0);
    l10_a_regs[1] = *reinterpret_cast<const uint32_t*>(&p1);
    l10_a_regs[2] = *reinterpret_cast<const uint32_t*>(&p2);
    l10_a_regs[3] = *reinterpret_cast<const uint32_t*>(&p3);

    const int half = lane >> 4, col = lane & 15;
    const float* gdiag = half ? u.work.gram11 : u.work.gram00;
    float column[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) column[i] = 0.f;
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += gdiag[row * 20 + j] * column[j];
      const int gr = half * 16 + row;
      column[row] = (col == row) ? 1.f : ((col < row) ? -u.work.bs[gr] * sum : 0.f);
      u.work.ab_swz[wph_swz32_off(gr, half * 16 + col)] =
          (gr < actual) ? PLA_FLOAT2BF16_RN(column[row]) : zero_e;
    }
    wph_store_swz32_u32(u.work.ab_swz, 0, 16, lane, zero4);
    if (actual <= 16) wph_store_swz32_u32(u.work.ab_swz, 16, 0, lane, zero4);
  }
  __syncwarp();

  void* ab_base = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(u.work.ab_swz));
  if (warp == 1 && actual > 16) {
    uint32_t a0_b[4], a1_a[4], s_c[4], s_b[4];
    TsmB_T::copy(reinterpret_cast<int*>(a0_b), ab_base, 0, 0, 0, 0);
    float accS[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wph_mma16(accS, l10_a_regs, a0_b);
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const __ppu_bfloat162 bp = PLA_FLOATS2BF162_RN(-accS[2 * i], -accS[2 * i + 1]);
      s_c[i] = *reinterpret_cast<const uint32_t*>(&bp);
    }
    fq::cfrag_to_bfrag_swizzle_u32(s_c, s_b, lane);
    TsmA1::copy(reinterpret_cast<int*>(a1_a), ab_base, 16, 16, 0, 0);
    float accA[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wph_mma16(accA, a1_a, s_b);
    uint32_t a10_u[4];
    const bool ok0 = (16 + lr0) < actual;
    const bool ok1 = (16 + lr1) < actual;
    const __ppu_bfloat162 p0 = PLA_FLOATS2BF162_RN(ok0 ? accA[0] : 0.f, ok0 ? accA[1] : 0.f);
    const __ppu_bfloat162 p1 = PLA_FLOATS2BF162_RN(ok1 ? accA[2] : 0.f, ok1 ? accA[3] : 0.f);
    const __ppu_bfloat162 p2 = PLA_FLOATS2BF162_RN(ok0 ? accA[4] : 0.f, ok0 ? accA[5] : 0.f);
    const __ppu_bfloat162 p3 = PLA_FLOATS2BF162_RN(ok1 ? accA[6] : 0.f, ok1 ? accA[7] : 0.f);
    a10_u[0] = *reinterpret_cast<const uint32_t*>(&p0);
    a10_u[1] = *reinterpret_cast<const uint32_t*>(&p1);
    a10_u[2] = *reinterpret_cast<const uint32_t*>(&p2);
    a10_u[3] = *reinterpret_cast<const uint32_t*>(&p3);
    wph_store_swz32_u32(u.work.ab_swz, 16, 0, lane, a10_u);
  }
  __syncthreads();  // ab_swz, pg_swz, gs, bs, rs all ready for both warps.

  // Phase 3 (parallel): warp 0 computes M first (reading only ab_swz/pg_swz) then R[0..2];
  // warp 1 computes R[3..7] (reading kb/ab_swz) simultaneously!
  if (warp == 0) {
    const int64_t m_base = folded_m_offset(begin, head, 0, tokens, heads);
    auto st_m_tile = [&](int rb, int cb, const float m[8]) {
      if (rb + lr0 < actual) {
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr0, cb + lc0)) =
            PLA_FLOATS2BF162_RN(m[0], m[1]);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr0, cb + lc1)) =
            PLA_FLOATS2BF162_RN(m[4], m[5]);
      }
      if (rb + lr1 < actual) {
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr1, cb + lc0)) =
            PLA_FLOATS2BF162_RN(m[2], m[3]);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + m_base + wph_swz32_off(rb + lr1, cb + lc1)) =
            PLA_FLOATS2BF162_RN(m[6], m[7]);
      }
    };
    void* pg_base = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(u.work.pg_swz));
    uint32_t a_tmp[4], agB00[4], pA_tmp[4];
    TsmA1::copy(reinterpret_cast<int*>(a_tmp), ab_base, 0, 0, 0, 0);
    wph_make_ag_bfrag(a_tmp, u.work.gs, u.work.bs, 0, 0, actual, lane, agB00);
    TsmA1::copy(reinterpret_cast<int*>(pA_tmp), pg_base, 0, 0, 0, 0);
    {
      float m00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      wph_mma16(m00, pA_tmp, agB00);
      st_m_tile(0, 0, m00);
    }
    TsmA1::copy(reinterpret_cast<int*>(pA_tmp), pg_base, 0, 16, 0, 0);
    float m10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wph_mma16(m10, pA_tmp, agB00);

    uint32_t agB10[4], pA11[4];
    TsmA1::copy(reinterpret_cast<int*>(a_tmp), ab_base, 0, 16, 0, 0);
    wph_make_ag_bfrag(a_tmp, u.work.gs, u.work.bs, 16, 0, actual, lane, agB10);
    TsmA1::copy(reinterpret_cast<int*>(pA11), pg_base, 16, 16, 0, 0);
    wph_mma16(m10, pA11, agB10);
    st_m_tile(16, 0, m10);

    uint32_t agB11[4];
    TsmA1::copy(reinterpret_cast<int*>(a_tmp), ab_base, 16, 16, 0, 0);
    wph_make_ag_bfrag(a_tmp, u.work.gs, u.work.bs, 16, 16, actual, lane, agB11);
    {
      float m11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      wph_mma16(m11, pA11, agB11);
      st_m_tile(16, 16, m11);
    }

    if (lr0 < actual) {
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr0, 16 + lc0)) = 0u;
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr0, 16 + lc1)) = 0u;
    }
    if (lr1 < actual) {
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr1, 16 + lc0)) = 0u;
      *reinterpret_cast<uint32_t*>(coefficients + m_base + wph_swz32_off(lr1, 16 + lc1)) = 0u;
    }
  }

  {
    uint32_t aB00[4], aB10[4], aB11[4];
    TsmB_T::copy(reinterpret_cast<int*>(aB00), ab_base, 0, 0, 0, 0);
    TsmB_T::copy(reinterpret_cast<int*>(aB10), ab_base, 16, 0, 0, 0);
    TsmB_T::copy(reinterpret_cast<int*>(aB11), ab_base, 16, 16, 0, 0);
    const float sc00x = u.work.bs[lc0] * u.work.rs[lc0];
    const float sc00y = u.work.bs[lc0 + 1] * u.work.rs[lc0 + 1];
    const float sc01x = u.work.bs[lc1] * u.work.rs[lc1];
    const float sc01y = u.work.bs[lc1 + 1] * u.work.rs[lc1 + 1];
    const float sc10x = u.work.bs[16 + lc0] * u.work.rs[16 + lc0];
    const float sc10y = u.work.bs[16 + lc0 + 1] * u.work.rs[16 + lc0 + 1];
    const float sc11x = u.work.bs[16 + lc1] * u.work.rs[16 + lc1];
    const float sc11y = u.work.bs[16 + lc1 + 1] * u.work.rs[16 + lc1 + 1];
    void* kb_base = reinterpret_cast<void*>(fq::ff_swzl_read_base<FoldE>(kb));
    const int64_t r_base = ((int64_t)head * tokens + begin) * D;
    const int mt_start = (blockIdx.x & 3) * 2;
    const int step_beg = warp ? 3 : 0;
    const int step_end = warp ? 8 : 3;
    #pragma unroll 1
    for (int step = step_beg; step < step_end; ++step) {
      const int mt = (mt_start + step) & 7;
      const int cube = mt >> 1, dk_in_cube = (mt & 1) * 16, dk_base = mt * 16;
      uint32_t kA0[4], kA1[4];
      TsmA_T::copy(reinterpret_cast<int*>(kA0), kb_base, 0, dk_in_cube, 0, cube);
      TsmA_T::copy(reinterpret_cast<int*>(kA1), kb_base, 16, dk_in_cube, 0, cube);
      float r0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float r1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      wph_mma16(r0, kA0, aB00);
      wph_mma16(r0, kA1, aB10);
      wph_mma16(r1, kA1, aB11);
      const int dk0 = dk_base + lr0, dk1 = dk_base + lr1;
      if (actual == C) {
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + lc0) =
            PLA_FLOATS2BF162_RN(r0[0] * sc00x, r0[1] * sc00y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + lc0) =
            PLA_FLOATS2BF162_RN(r0[2] * sc00x, r0[3] * sc00y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + lc1) =
            PLA_FLOATS2BF162_RN(r0[4] * sc01x, r0[5] * sc01y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + lc1) =
            PLA_FLOATS2BF162_RN(r0[6] * sc01x, r0[7] * sc01y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + 16 + lc0) =
            PLA_FLOATS2BF162_RN(r1[0] * sc10x, r1[1] * sc10y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + 16 + lc0) =
            PLA_FLOATS2BF162_RN(r1[2] * sc10x, r1[3] * sc10y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk0 * C + 16 + lc1) =
            PLA_FLOATS2BF162_RN(r1[4] * sc11x, r1[5] * sc11y);
        *reinterpret_cast<__ppu_bfloat162*>(coefficients + r_base + dk1 * C + 16 + lc1) =
            PLA_FLOATS2BF162_RN(r1[6] * sc11x, r1[7] * sc11y);
      } else {
        auto st_tail = [&](int dk, int cs, float v) {
          if (cs < actual) coefficients[r_base + dk * actual + cs] = PLA_FLOAT2BF16_RN(v);
        };
        st_tail(dk0, lc0, r0[0] * sc00x); st_tail(dk0, lc0 + 1, r0[1] * sc00y);
        st_tail(dk1, lc0, r0[2] * sc00x); st_tail(dk1, lc0 + 1, r0[3] * sc00y);
        st_tail(dk0, lc1, r0[4] * sc01x); st_tail(dk0, lc1 + 1, r0[5] * sc01y);
        st_tail(dk1, lc1, r0[6] * sc01x); st_tail(dk1, lc1 + 1, r0[7] * sc01y);
        st_tail(dk0, 16 + lc0, r1[0] * sc10x); st_tail(dk0, 16 + lc0 + 1, r1[1] * sc10y);
        st_tail(dk1, 16 + lc0, r1[2] * sc10x); st_tail(dk1, 16 + lc0 + 1, r1[3] * sc10y);
        st_tail(dk0, 16 + lc1, r1[4] * sc11x); st_tail(dk0, 16 + lc1 + 1, r1[5] * sc11y);
        st_tail(dk1, 16 + lc1, r1[6] * sc11x); st_tail(dk1, 16 + lc1 + 1, r1[7] * sc11y);
      }
    }
  }
}

// 2-warp (64-thread), 21.25 KiB SMEM, zero-A-roundtrip fused G=2 coeff kernel.
template <bool FuseCSG = false>
__global__ void __launch_bounds__(64, 4)
gdn_folded_coeff_g2_2w_kernel(
    const FoldE* __restrict__ q, const FoldE* __restrict__ k,
    const float* __restrict__ beta, const float* __restrict__ g,
    FoldE* __restrict__ coefficients, const int* __restrict__ cu,
    const int* __restrict__ chunks, int count, int tokens, float scale,
    int heads, int qk_heads,
    float* __restrict__ g_cum_out, int32_t* __restrict__ flags) {
  constexpr int C = 32, D = 128, G = 2;
  const int ratio = heads / qk_heads;
  const int tiles = ratio / G;
  const int tasks_per_chunk = qk_heads * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count) return;
  const int rem = task - chunk * tasks_per_chunk;
  const int key_head = rem / tiles;
  const int tile_idx = rem - key_head * tiles;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if constexpr (FuseCSG) {
    if (task == 0 && threadIdx.x == 0 && cu[0] != 0) __trap();
  }
  const int seq_start = cu[seq];
  const int seq_end = cu[seq + 1];
  if constexpr (FuseCSG) {
    if (seq_start < 0 || seq_end < seq_start || seq_end > tokens) __trap();
  }
  const int begin = seq_start + ci * C;
  const int actual = min(C, seq_end - begin);
  if (actual <= 0) return;

  const int head = key_head * ratio + tile_idx * G + warp;

  __shared__ __align__(16) FoldE kb[C * D];         // 8,192 B
  __shared__ __align__(16) union {
    FoldE qb[C * D];                                // 8,192 B
    struct {
      float gram00[16 * 20];                        // 1,280 B
      float gram10[16 * 20];                        // 1,280 B
      float gram11[16 * 20];                        // 1,280 B
      char pad0[4096 - 3 * 16 * 20 * 4];            // 256 B
      float qk00[16 * 20];                          // 1,280 B
      float qk10[16 * 20];                          // 1,280 B
      float qk11[16 * 20];                          // 1,280 B
    } mat;
  } u;
  __shared__ __align__(16) FoldE ab_swz[G * C * C]; // 4,096 B
  __shared__ float gs_all[G * C], bs_all[G * C], rs_all[G * C]; // 768 B

  if (warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  if (warp == 1 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        u.qb, q + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  ff_aiu_commit();
  float g_val = lane < actual ? g[(int64_t)(begin + lane) * heads + head] : 0.f;
  const float b_val = lane < actual ? beta[(int64_t)(begin + lane) * heads + head] : 0.f;
  if constexpr (FuseCSG) {
    g_val = wph_warp_inclusive_scan(g_val, lane);
    if (g_cum_out != nullptr && lane < actual)
      g_cum_out[(int64_t)(begin + lane) * heads + head] = g_val;
    const int seq_len = seq_end - seq_start;
    if (seq_len <= 3) {
      if (ci == 0 && tile_idx == 0 && warp == 0 && lane == 0)
        atomicOr(flags + int64_t(seq) * qk_heads + key_head, 1);
    } else {
      bool trig = __any_sync(0xffffffffu, lane < actual && b_val == 1.0f);
      if (!trig && actual >= 2 && tile_idx == 0 && warp == 0)
        trig = wph_structural_pair_bf16(k, begin, begin + 1, qk_heads, key_head, lane);
      if (trig && lane == 0) atomicOr(flags + int64_t(seq) * qk_heads + key_head, 1);
    }
  }
  const float g_last = __shfl_sync(0xffffffffu, g_val, actual - 1);
  gs_all[warp * C + lane] = g_val;
  bs_all[warp * C + lane] = b_val;
  rs_all[warp * C + lane] = lane < actual ? exp2f((g_last - g_val) * FF_LOG2E) : 0.f;
  if (lane < actual)
    *reinterpret_cast<float*>(coefficients + folded_g_offset(begin + lane, head, tokens, heads)) =
        exp2f(g_val * FF_LOG2E);
  ff_aiu_wait_group<0>();
  __syncthreads();

  // Parallel Phase 1: warp 0 computes QK, warp 1 computes KK simultaneously!
  float t00[8], t10[8], t11[8];
  wph_gemm32_tril_1warp(warp == 0 ? u.qb : kb, kb, t00, t10, t11);
  __syncthreads();  // u.qb is now dead for both warps.

  if (warp == 0) {
    wph_store_tile_ld20(u.mat.qk00, t00, lane);
    wph_store_tile_ld20(u.mat.qk10, t10, lane);
    wph_store_tile_ld20(u.mat.qk11, t11, lane);
  } else {
    wph_store_tile_ld20(u.mat.gram00, t00, lane);
    wph_store_tile_ld20(u.mat.gram10, t10, lane);
    wph_store_tile_ld20(u.mat.gram11, t11, lane);
  }
  __syncthreads();  // Last CTA barrier! Both warps now run independently.

  float* bs_w = bs_all + warp * C;
  uint32_t l10_a_regs[4];
  {
    const int lr0 = lane >> 2, lr1 = lr0 + 8;
    const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
    const float b0 = (16 + lr0 < actual) ? bs_w[16 + lr0] : 0.f;
    const float b1 = (16 + lr1 < actual) ? bs_w[16 + lr1] : 0.f;
    const float2 f0 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr0 * 20 + lc0]);
    const float2 f1 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr1 * 20 + lc0]);
    const float2 f2 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr0 * 20 + lc1]);
    const float2 f3 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr1 * 20 + lc1]);
    const __ppu_bfloat162 p0 = PLA_FLOATS2BF162_RN(f0.x * b0, f0.y * b0);
    const __ppu_bfloat162 p1 = PLA_FLOATS2BF162_RN(f1.x * b1, f1.y * b1);
    const __ppu_bfloat162 p2 = PLA_FLOATS2BF162_RN(f2.x * b0, f2.y * b0);
    const __ppu_bfloat162 p3 = PLA_FLOATS2BF162_RN(f3.x * b1, f3.y * b1);
    l10_a_regs[0] = *reinterpret_cast<const uint32_t*>(&p0);
    l10_a_regs[1] = *reinterpret_cast<const uint32_t*>(&p1);
    l10_a_regs[2] = *reinterpret_cast<const uint32_t*>(&p2);
    l10_a_regs[3] = *reinterpret_cast<const uint32_t*>(&p3);
  }
  wph_solve_r_m_1warp<false>(
      kb, u.mat.gram00, u.mat.gram11, l10_a_regs, ab_swz + warp * C * C,
      nullptr, u.mat.qk00, u.mat.qk10, u.mat.qk11,
      gs_all + warp * C, bs_w, rs_all + warp * C,
      coefficients, begin, actual, head, tokens, heads, scale, lane,
      warp * 4);
}

// 4-warp (128-thread), warp-per-head fused BF16 coeff kernel for G in {3, 4}.
template <int G, int StaticH = 0, int StaticHg = 0, bool FuseCSG = false>
__global__ void __launch_bounds__(128, 8)
gdn_folded_coeff_gw_kernel(
    const FoldE* __restrict__ q, const FoldE* __restrict__ k,
    const float* __restrict__ beta, const float* __restrict__ g,
    FoldE* __restrict__ coefficients, const int* __restrict__ cu,
    const int* __restrict__ chunks, int count, int tokens, float scale,
    int heads_arg, int qk_heads_arg,
    float* __restrict__ g_cum_out, int32_t* __restrict__ flags) {
  static_assert(G == 3 || G == 4, "G must be 3 or 4");
  constexpr int C = 32, D = 128;
  const int heads = StaticH ? StaticH : heads_arg;
  const int qk_heads = StaticHg ? StaticHg : qk_heads_arg;
  const int ratio = heads / qk_heads;
  const int tiles = ratio / G;
  const int tasks_per_chunk = qk_heads * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count) return;
  const int rem = task - chunk * tasks_per_chunk;
  const int key_head = rem / tiles;
  const int tile_idx = rem - key_head * tiles;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if constexpr (FuseCSG) {
    if (task == 0 && threadIdx.x == 0 && cu[0] != 0) __trap();
  }
  const int seq_start = cu[seq];
  const int seq_end = cu[seq + 1];
  if constexpr (FuseCSG) {
    if (seq_start < 0 || seq_end < seq_start || seq_end > tokens) __trap();
  }
  const int begin = seq_start + ci * C;
  const int actual = min(C, seq_end - begin);
  if (actual <= 0) return;

  const int head_base = key_head * ratio + tile_idx * G;

  __shared__ __align__(16) FoldE kb[C * D];         // 8,192 B
  __shared__ __align__(16) union {
    FoldE qb[C * D];                                // 8,192 B
    struct {
      float gram00[16 * 20];                        // 1,280 B
      float gram10[16 * 20];                        // 1,280 B
      float gram11[16 * 20];                        // 1,280 B
      char pad0[4096 - 3 * 16 * 20 * 4];            // 256 B
      float qk00[16 * 20];                          // 1,280 B
      float qk10[16 * 20];                          // 1,280 B
      float qk11[16 * 20];                          // 1,280 B
    } mat;
  } u;
  __shared__ __align__(16) FoldE ab_swz[G * C * C]; // <= 8,192 B
  __shared__ float gs_all[G * C], bs_all[G * C], rs_all[G * C]; // <= 1,536 B

  if (warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  if (warp == 1 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        u.qb, q + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  ff_aiu_commit();
  if (warp < G) {
    const int hw = head_base + warp;
    float g_val = lane < actual ? g[(int64_t)(begin + lane) * heads + hw] : 0.f;
    const float b_val = lane < actual ? beta[(int64_t)(begin + lane) * heads + hw] : 0.f;
    if constexpr (FuseCSG) {
      g_val = wph_warp_inclusive_scan(g_val, lane);
      if (g_cum_out != nullptr && lane < actual)
        g_cum_out[(int64_t)(begin + lane) * heads + hw] = g_val;
      const int seq_len = seq_end - seq_start;
      if (seq_len <= 3) {
        if (ci == 0 && tile_idx == 0 && warp == 0 && lane == 0)
          atomicOr(flags + int64_t(seq) * qk_heads + key_head, 1);
      } else {
        bool trig = __any_sync(0xffffffffu, lane < actual && b_val == 1.0f);
        if (!trig && actual >= 2 && tile_idx == 0 && warp == 0)
          trig = wph_structural_pair_bf16(k, begin, begin + 1, qk_heads, key_head, lane);
        if (trig && lane == 0) atomicOr(flags + int64_t(seq) * qk_heads + key_head, 1);
      }
    }
    const float g_last = __shfl_sync(0xffffffffu, g_val, actual - 1);
    gs_all[warp * C + lane] = g_val;
    bs_all[warp * C + lane] = b_val;
    rs_all[warp * C + lane] = lane < actual ? exp2f((g_last - g_val) * FF_LOG2E) : 0.f;
    if (lane < actual)
      *reinterpret_cast<float*>(coefficients + folded_g_offset(begin + lane, hw, tokens, heads)) =
          exp2f(g_val * FF_LOG2E);
  }
  ff_aiu_wait_group<0>();
  __syncthreads();

  // Parallel Phase 1 across all 4 warps (max 16 MMAs per warp!).
  float c0[8], c1[8];
  if (warp == 0) {
    wph_gemm16_tile_1warp(u.qb, kb, 0, 0, c0);
    wph_gemm16_tile_1warp(u.qb, kb, 16, 0, c1);
  } else if (warp == 1) {
    wph_gemm16_tile_1warp(u.qb, kb, 16, 16, c0);
    wph_gemm16_tile_1warp(kb, kb, 0, 0, c1);
  } else if (warp == 2) {
    wph_gemm16_tile_1warp(kb, kb, 16, 0, c0);
  } else {
    wph_gemm16_tile_1warp(kb, kb, 16, 16, c0);
  }
  __syncthreads();  // u.qb is now dead.

  if (warp == 0) {
    wph_store_tile_ld20(u.mat.qk00, c0, lane);
    wph_store_tile_ld20(u.mat.qk10, c1, lane);
  } else if (warp == 1) {
    wph_store_tile_ld20(u.mat.qk11, c0, lane);
    wph_store_tile_ld20(u.mat.gram00, c1, lane);
  } else if (warp == 2) {
    wph_store_tile_ld20(u.mat.gram10, c0, lane);
  } else {
    wph_store_tile_ld20(u.mat.gram11, c0, lane);
  }
  __syncthreads();  // Last CTA barrier! Each warp < G now runs one head end-to-end.

  if (warp >= G) return;
  const int head = head_base + warp;
  float* bs_w = bs_all + warp * C;
  uint32_t l10_a_regs[4];
  {
    const int lr0 = lane >> 2, lr1 = lr0 + 8;
    const int lc0 = 2 * (lane & 3), lc1 = lc0 + 8;
    const float b0 = (16 + lr0 < actual) ? bs_w[16 + lr0] : 0.f;
    const float b1 = (16 + lr1 < actual) ? bs_w[16 + lr1] : 0.f;
    const float2 f0 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr0 * 20 + lc0]);
    const float2 f1 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr1 * 20 + lc0]);
    const float2 f2 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr0 * 20 + lc1]);
    const float2 f3 = *reinterpret_cast<const float2*>(&u.mat.gram10[lr1 * 20 + lc1]);
    const __ppu_bfloat162 p0 = PLA_FLOATS2BF162_RN(f0.x * b0, f0.y * b0);
    const __ppu_bfloat162 p1 = PLA_FLOATS2BF162_RN(f1.x * b1, f1.y * b1);
    const __ppu_bfloat162 p2 = PLA_FLOATS2BF162_RN(f2.x * b0, f2.y * b0);
    const __ppu_bfloat162 p3 = PLA_FLOATS2BF162_RN(f3.x * b1, f3.y * b1);
    l10_a_regs[0] = *reinterpret_cast<const uint32_t*>(&p0);
    l10_a_regs[1] = *reinterpret_cast<const uint32_t*>(&p1);
    l10_a_regs[2] = *reinterpret_cast<const uint32_t*>(&p2);
    l10_a_regs[3] = *reinterpret_cast<const uint32_t*>(&p3);
  }
  wph_solve_r_m_1warp<false>(
      kb, u.mat.gram00, u.mat.gram11, l10_a_regs, ab_swz + warp * C * C,
      nullptr, u.mat.qk00, u.mat.qk10, u.mat.qk11,
      gs_all + warp * C, bs_w, rs_all + warp * C,
      coefficients, begin, actual, head, tokens, heads, scale, lane,
      warp * 2);
}

// G=1 (16,16) 1-fewer-barrier + FullD=128 R kernel (24.4 KiB SMEM, v=96, s=96, stk=0).
__global__ void __launch_bounds__(128, 2)
gdn_folded_bf16_coefficients_g1_nobar_kernel(
    const FoldE *__restrict__ q, const FoldE *__restrict__ k,
    const float *__restrict__ beta, const float *__restrict__ g,
    FoldE *__restrict__ coefficients, const int *__restrict__ cu,
    const int *__restrict__ chunks, int count, int tokens, float scale,
    int heads, int qk_heads) {
  constexpr int C = 32, D = 128;
  const int task = blockIdx.x;
  const int chunk = task / qk_heads;
  if (chunk >= count) return;
  const int key_head = task - chunk * qk_heads;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  const int begin = cu[seq] + ci * C;
  const int actual = min(C, cu[seq + 1] - begin);
  if (actual <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head = key_head;

  __shared__ __align__(16) FoldE kb[C * D];
  __shared__ __align__(16) float qk[C * C];
  __shared__ __align__(16) union {
    float gram[C * C];
    struct { FoldE ag[C * C]; FoldE pg[C * C]; } ap;
  } u_ga;
  __shared__ __align__(16) union {
    FoldE qb[C * D];
    struct { FoldE ab[C * C]; FoldE l10[16 * 16]; } sol;
  } u_qwa;
  __shared__ float gs[C], bs[C], rs[C];

  if (warp == 0 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(kb, k + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  if (warp == 1 && lane == 0)
    ff_aiu_swzl_write_kq_cs32<FoldE>(u_qwa.qb, q + (int64_t)begin * qk_heads * D + key_head * D, qk_heads * D, actual);
  ff_aiu_commit();
  if (tid < C) {
    gs[tid] = tid < actual ? g[(int64_t)(begin + tid) * heads + head] : 0.f;
    bs[tid] = tid < actual ? beta[(int64_t)(begin + tid) * heads + head] : 0.f;
  }
  ff_aiu_wait_group<0>();
  __syncthreads();

  using Mma = flashqla::TiledMmaM32T<FoldE>;
  if (warp != 2) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(u_qwa.qb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, qk, C, C, C, tid);
  }
  if (warp != 2) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(kb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, u_ga.gram, C, C, C, tid);
  }
  __syncthreads();

  const int solve_warp = blockIdx.x & 3;
  const int helper_warp = (solve_warp + 1) & 3;
  const FoldE zero_e = fq::float_to_element<FoldE>(0.f);
  if (warp == solve_warp) {
    const int half = lane >> 4, col = lane & 15;
    float column[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) column[i] = 0.f;
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += u_ga.gram[(half * 16 + row) * C + half * 16 + j] * column[j];
      column[row] = col == row ? 1.f : (col < row ? -bs[half * 16 + row] * sum : 0.f);
      u_qwa.sol.ab[(half * 16 + row) * C + half * 16 + col] =
          (half * 16 + row < actual) ? fq::float_to_element<FoldE>(column[row]) : zero_e;
    }
  } else if (warp == helper_warp) {
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
      const int idx = lane + step * 32;
      const int row = idx >> 4, c16 = idx & 15;
      u_qwa.sol.l10[idx] = (row + 16 < actual)
          ? fq::float_to_element<FoldE>(u_ga.gram[(row + 16) * C + c16] * bs[row + 16]) : zero_e;
      u_qwa.sol.ab[row * C + 16 + c16] = zero_e;
      if (actual <= 16) u_qwa.sol.ab[(16 + row) * C + c16] = zero_e;
    }
    const float gl = lane < actual ? gs[lane] : 0.f;
    rs[lane] = lane < actual ? exp2f((gs[actual - 1] - gl) * FF_LOG2E) : 0.f;
    if (lane < actual)
      *reinterpret_cast<float *>(coefficients + folded_g_offset(begin + lane, head, tokens, heads)) =
          exp2f(gl * FF_LOG2E);
  }
  __syncthreads();

  if (warp == solve_warp && actual > 16) {
    auto accS = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accS);
    auto sL10 = fq::block16_view<16>(u_qwa.sol.l10, 0, 0);
    auto sA0T = fq::transpose_tensor(fq::block16_view<C>(u_qwa.sol.ab, 0, 0));
    fq::gemm16_ss_1warp_acc<decltype(sL10), decltype(sA0T), decltype(accS), FoldE>(sL10, sA0T, lane, accS);
    auto rS = cute::recast<float>(accS);
    CUTE_UNROLL
    for (int e = 0; e < cute::size(rS); ++e) rS(e) = -rS(e);
    uint32_t s_b_regs[4];
    fq::acc16_to_bfrag_swizzle_u32<FoldE>(accS, s_b_regs, lane);
    auto accA = fq::make_acc16_1warp<FoldE>(lane);
    cute::clear(accA);
    auto sA1 = fq::block16_view<C>(u_qwa.sol.ab, 1, 1);
    fq::gemm16_sr_1warp_acc<decltype(sA1), decltype(accA), FoldE>(sA1, s_b_regs, lane, accA);
    fq::TiledMma1WarpT<FoldE> mma1;
    auto thr1 = mma1.get_thread_slice(lane);
    auto coords = thr1.partition_C(cute::make_identity_tensor(cute::make_shape(cute::Int<16>{}, cute::Int<16>{})));
    auto rA = cute::recast<float>(accA);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m)
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n)
        CUTE_UNROLL
        for (int v = 0; v < cute::size<0>(coords); ++v) {
          const auto xy = coords(v, m, n);
          const int r = cute::get<0>(xy), c = cute::get<1>(xy);
          u_qwa.sol.ab[(16 + r) * C + c] = (16 + r < actual) ? fq::float_to_element<FoldE>(rA(v, m, n)) : zero_e;
        }
  }
  __syncthreads();

  auto ag_native = flashqla::make_smem_swzA_cs32<C, C>(u_ga.ap.ag);
  auto pg_native = flashqla::make_smem_swzA_cs32<C, C>(u_ga.ap.pg);
  CUTE_UNROLL
  for (int step = 0; step < C * C / 128; ++step) {
    const int z = tid + step * 128;
    const int row = z / C, col = z % C;
    float av = 0.f, pv = 0.f;
    if (row >= col && row < actual && col < actual) {
      const float dec = exp2f((gs[row] - gs[col]) * FF_LOG2E);
      av = flashqla::element_to_float<FoldE>(u_qwa.sol.ab[z]) * dec * bs[col];
      pv = scale * dec * qk[z];
    }
    ag_native(col, row) = typename flashqla::ElementTraits<FoldE>::CuteType(av);
    pg_native(row, col) = typename flashqla::ElementTraits<FoldE>::CuteType(pv);
  }
  __syncthreads();

  Mma mma;
  auto thr = mma.get_thread_slice(tid);
  {
    auto sa = flashqla::make_smem_tensor_h<C, C>(u_qwa.sol.ab);
    auto sat = flashqla::transpose_tensor(sa);
    auto coords = thr.partition_C(cute::make_identity_tensor(cute::make_shape(cute::Int<D>{}, cute::Int<C>{})));
    auto acc = flashqla::make_acc<D, C, Mma, FoldE>(tid);
    const int64_t r_base = ((int64_t)head * tokens + begin) * D;
    cute::clear(acc);
    flashqla::flashqla_gemm_ss_swzlA_trans_acc_m32<D, C, decltype(sat), decltype(acc), FoldE>(
        kb, sat, tid, acc);
    auto rr = cute::recast<float>(acc);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m)
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n)
        CUTE_UNROLL
        for (int j = 0; j < cute::size<0>(coords); j += 2) {
          const auto xy0 = coords(j, m, n), xy1 = coords(j + 1, m, n);
          const int dk0 = cute::get<0>(xy0), cs0 = cute::get<1>(xy0);
          const int dk1 = cute::get<0>(xy1), cs1 = cute::get<1>(xy1);
          const FoldE x0 = flashqla::float_to_element<FoldE>(rr(j, m, n) * bs[cs0] * rs[cs0]);
          const FoldE x1 = flashqla::float_to_element<FoldE>(rr(j + 1, m, n) * bs[cs1] * rs[cs1]);
          if (actual == C) {
            *reinterpret_cast<uint32_t *>(coefficients + r_base + dk0 * C + cs0) =
                flashqla::pack_b16x2_u32(flashqla::element_bits16<FoldE>(x0), flashqla::element_bits16<FoldE>(x1));
          } else {
            if (cs0 < actual) coefficients[r_base + dk0 * actual + cs0] = x0;
            if (cs1 < actual) coefficients[r_base + dk1 * actual + cs1] = x1;
          }
        }
  }
  {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    if (warp == 2) cute::clear(acc);
    else flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, C, decltype(acc), FoldE>(u_ga.ap.pg, u_ga.ap.ag, tid, acc);
    auto coords = thr.partition_C(cute::make_identity_tensor(cute::make_shape(cute::Int<C>{}, cute::Int<C>{})));
    auto rm = cute::recast<float>(acc);
    const int64_t m_base = folded_m_offset(begin, head, 0, tokens, heads);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m)
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n)
        CUTE_UNROLL
        for (int j = 0; j < cute::size<0>(coords); j += 2) {
          const auto xy = coords(j, m, n);
          const int row = cute::get<0>(xy), col = cute::get<1>(xy);
          if (row < actual) {
            const auto offset = fq::SmemLayoutSwzA_cs32<C, C>{}(cute::make_coord(row, col));
            *reinterpret_cast<__ppu_bfloat162 *>(coefficients + m_base + offset) =
                PLA_FLOATS2BF162_RN(rm(j, m, n), rm(j + 1, m, n));
          }
        }
  }
}

template <typename Element, typename TS, typename TC>
__device__ __forceinline__ void
folded_state_hk_m4(TS const &state, const Element *Kswz, int tidx, TC &acc) {
  using Load =
      cute::PPU0015_TSM_LD_SWZL<typename fq::ElementTraits<Element>::CuteType,
                                32, 32, true, false, 4>;
  cute::clear(acc);
  auto rState = cute::recast<float>(state);
  auto r = cute::recast<float>(acc);
  CUTE_UNROLL
  for (int kt = 0; kt < FF_DK / 16; ++kt) {
    uint32_t b[2][4];
    CUTE_UNROLL
    for (int n = 0; n < 2; ++n)
      Load::copy(reinterpret_cast<int *>(b[n]),
                 reinterpret_cast<void *>(fq::ff_swzl_read_base<Element>(Kswz)),
                 (kt % 2) * 16, n * 16, kt / 2, 0);
    uint32_t a_regs[4];
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const __ppu_bfloat162 bp = PLA_FLOATS2BF162_RN(rState(2 * i, 0, kt), rState(2 * i + 1, 0, kt));
      a_regs[i] = *reinterpret_cast<const uint32_t *>(&bp);
    }
    CUTE_UNROLL
    for (int n = 0; n < 2; ++n) {
      fq::ppu_mma_impl<Element>(
          r(0, 0, n), r(1, 0, n), r(2, 0, n), r(3, 0, n), r(4, 0, n),
          r(5, 0, n), r(6, 0, n), r(7, 0, n), a_regs[0],
          a_regs[1], a_regs[2], a_regs[3], b[n][0],
          b[n][1], b[n][2], b[n][3], r(0, 0, n), r(1, 0, n), r(2, 0, n),
          r(3, 0, n), r(4, 0, n), r(5, 0, n), r(6, 0, n), r(7, 0, n));
    }
  }
}

template <int HV, int HGV, bool StateBf16>
__global__ void __launch_bounds__(128, 2)
    gdn_folded_state_kernel(const __ppu_bfloat16 *k, const __ppu_bfloat16 *v,
                            const __ppu_bfloat16 *a, const float *g,
                            const int *cu_seqlens, const int *num_warmup_chunks,
                            void *ht, void *mt, int batch_size, int num_tokens,
                            int64_t v_token_stride) {
  using Element = __ppu_bfloat16;
  constexpr int H_TPL = HV, Hg_TPL = HGV, NGRP = 1, DVH_TPL = 64;
  constexpr bool AUX_P_TPL = false, STATE_BF16 = StateBf16;
  const Element *q = k;
  const float *beta = g;
  Element *o = nullptr;
  const fq::StatePool<StateBf16> *h0 = nullptr;
  constexpr const float *seed_state = nullptr;
  constexpr bool seed_k_last = false;
  constexpr float *seed_result = nullptr;
  // Head-major NGRP=1: dim3(H * 4, batch) groups (dv_half, compute_mt) per head.
  const int folded_head = int(blockIdx.x) / 4;
  const int sub = int(blockIdx.x) & 3;
  const bool compute_mt = (sub & 1) != 0;
  const int dv_half = sub >> 1;
  const int folded_sequence = int(blockIdx.y);
  const int prepare_task = folded_sequence * 2 + dv_half;
  fq::StatePool<StateBf16> *ht_out =
      static_cast<fq::StatePool<StateBf16> *>(compute_mt ? mt : ht);
  const int *cp_seq_map = nullptr;
  const int *raw_cu_seqlens = cu_seqlens;
  const int raw_batch_size = batch_size;
  const float scale = 1.0f;
  constexpr bool FF_PREPARE_MODE = true;
#define FF_BODY_FOLDED 1
#define FF_BODY_PREPARE 1
#define FF_BODY_LEGACY_TC01 1
#include "folded_fwd_cute_body.inc"
#undef FF_BODY_LEGACY_TC01
#undef FF_BODY_PREPARE
#undef FF_BODY_FOLDED
}
template <int HV, int HGV, bool STATE_BF16>
__global__ void __launch_bounds__(128, 2)
    gdn_folded_seeded_state_kernel(const __ppu_bfloat16 *k, const __ppu_bfloat16 *v,
                            const __ppu_bfloat16 *a, const float *g,
                            const int *cu_seqlens, const int *num_warmup_chunks,
                            void *ht, void *mt, int batch_size, int num_tokens,
                            int64_t v_token_stride, const float *initial_pool,
                            const int *first_slot, float *corrected, bool seed_k_last) {
  using Element = __ppu_bfloat16;
  constexpr int H_TPL = HV, Hg_TPL = HGV, NGRP = 1, DVH_TPL = 64;
  constexpr bool AUX_P_TPL = false;
  const Element *q = k;
  const float *beta = g;
  Element *o = nullptr;
  const fq::StatePool<STATE_BF16> *h0 = nullptr;
  // Head-major compact grid: dim3(HV * 2, batch * 2 - 1).
  // y==0 runs segment 0 ht only (FP32 seed -> cp_h0[1]); y>=1 runs seg 1..batch-1 ht/mt.
  const int folded_head = int(blockIdx.x) >> 1;
  const int dv_half = int(blockIdx.x) & 1;
  const bool seed = (blockIdx.y == 0);
  const int y1 = int(blockIdx.y) - 1;
  const int folded_sequence = seed ? 0 : 1 + (y1 >> 1);
  const bool compute_mt = !seed && ((y1 & 1) != 0);
  const int prepare_task = folded_sequence * 2 + dv_half;
  const int64_t state_elems = FF_DK * FF_DV;
  const int64_t slot_idx = first_slot ? (int64_t)first_slot[0] : 0;
  const float *seed_state = (seed && initial_pool != nullptr)
      ? initial_pool + (slot_idx * H_TPL + folded_head) * state_elems
      : nullptr;
  float *seed_result = seed
      ? corrected + ((int64_t)H_TPL + folded_head) * state_elems
      : nullptr;
  fq::StatePool<STATE_BF16> *ht_out =
      static_cast<fq::StatePool<STATE_BF16> *>(compute_mt ? mt : ht);
  const int *cp_seq_map = nullptr;
  const int *raw_cu_seqlens = cu_seqlens;
  const int raw_batch_size = batch_size;
  const float scale = 1.0f;
  constexpr bool FF_PREPARE_MODE = true;
#define FF_BODY_FOLDED 1
#define FF_BODY_PREPARE 1
#define FF_BODY_LEGACY_TC01 1
#include "folded_fwd_cute_body.inc"
#undef FF_BODY_LEGACY_TC01
#undef FF_BODY_PREPARE
#undef FF_BODY_FOLDED
}
template <int HV, int HGV, bool Mapped = false>
__global__ void __launch_bounds__(128, 2)
    gdn_folded_pair_seed_kernel(const __ppu_bfloat16 *k, const __ppu_bfloat16 *v,
                                const __ppu_bfloat16 *a, const float *g,
                                const int *cu_seqlens, const int *num_warmup_chunks,
                                int batch_size, int num_tokens, int64_t v_token_stride,
                                const float *initial_pool, float *corrected,
                                const int *raw_to_cp) {
  using Element = __ppu_bfloat16;
  constexpr int H_TPL = HV, Hg_TPL = HGV, NGRP = 1, DVH_TPL = 64;
  constexpr bool AUX_P_TPL = false, STATE_BF16 = false;
  constexpr bool compute_mt = false;
  constexpr bool seed_k_last = false;
  const Element *q = k;
  const float *beta = g;
  Element *o = nullptr;
  const fq::StatePool<false> *h0 = nullptr;
  // Non-null sentinel so folded_fwd_cute_body.inc executes folded_store_prepared(seed_result).
  fq::StatePool<false> *ht_out = reinterpret_cast<fq::StatePool<false> *>(corrected);
  const int folded_head = int(blockIdx.x) >> 1;
  const int dv_half = int(blockIdx.x) & 1;
  const int raw_seq = int(blockIdx.y);
  const int folded_sequence = Mapped ? raw_to_cp[raw_seq] : raw_seq * 2;
  const int next_sequence = Mapped ? raw_to_cp[raw_seq + 1] : folded_sequence + 2;
  const int prepare_task = folded_sequence * 2 + dv_half;
  constexpr int64_t state_elems = FF_DK * FF_DV;
  const float *seed_state = initial_pool
      ? initial_pool + ((int64_t)raw_seq * H_TPL + folded_head) * state_elems
      : nullptr;
  {
    float4 *dst4 = reinterpret_cast<float4 *>(
        corrected + ((int64_t)folded_sequence * H_TPL + folded_head) * state_elems);
    const int c4_base = dv_half * 16;
    if (!seed_state) {
      const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        const int r = (threadIdx.x >> 4) + i * 8;
        const int off4 = r * 32 + c4_base + (threadIdx.x & 15);
        dst4[off4] = z4;
      }
    } else if ((reinterpret_cast<uintptr_t>(seed_state) & 15u) == 0u) {
      const float4 *src4 = reinterpret_cast<const float4 *>(seed_state);
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        const int r = (threadIdx.x >> 4) + i * 8;
        const int off4 = r * 32 + c4_base + (threadIdx.x & 15);
        dst4[off4] = src4[off4];
      }
    } else {
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        const int r = (threadIdx.x >> 4) + i * 8;
        const int off4 = r * 32 + c4_base + (threadIdx.x & 15);
        const float *p = seed_state + (off4 << 2);
        dst4[off4] = make_float4(p[0], p[1], p[2], p[3]);
      }
    }
  }
  if constexpr (Mapped) {
    if (next_sequence == folded_sequence + 1) return;
  }
  float *seed_result =
      corrected + (((int64_t)folded_sequence + 1) * H_TPL + folded_head) * state_elems;
  const int *cp_seq_map = nullptr;
  const int *raw_cu_seqlens = cu_seqlens;
  const int raw_batch_size = batch_size;
  const float scale = 1.0f;
  constexpr bool FF_PREPARE_MODE = true;
#define FF_BODY_FOLDED 1
#define FF_BODY_PREPARE 1
#define FF_BODY_LEGACY_TC01 1
#include "folded_fwd_cute_body.inc"
#undef FF_BODY_LEGACY_TC01
#undef FF_BODY_PREPARE
#undef FF_BODY_FOLDED
}
// CP composes affine state transitions. Preserve their FP32 values across
// segment boundaries; rounding each transition to BF16 accumulates with length.
template <bool SeedFirst>
__global__ void __launch_bounds__(128, 2)
    gdn_folded_correct_kernel(float *out, const float *pool, const float *ht,
                              const float *mt, const signed char *fallback,
                              const int *mapping, const int *indices, int H,
                              bool raw_h0_k_last) {
  using namespace cute;
  constexpr int D = 128, LD = 132;
  const int v0 = blockIdx.x % 8 * 16, head = blockIdx.x / 8 % H,
            seq = blockIdx.x / (8 * H), lane = threadIdx.x % 32,
            warp = threadIdx.x / 32;
  __shared__ __align__(64) float matrix[64 * LD];
  const uintptr_t mt_address = reinterpret_cast<uintptr_t>(mt);
  const bool mt_use_aiu = mt_address % 64 == 0;
  const bool mt_aligned = mt_address % alignof(float4) == 0;
  __shared__ float state[16 * LD];
  auto mma = folded_fp32_mma();
  auto thr = mma.get_slice(lane);
  auto tile = make_tensor<float>(Layout<Shape<_16, _16>>{});
  auto proto = thr.make_fragment_C(thr.partition_C(tile));
  auto coords = thr.partition_C(make_identity_tensor(Shape<_16, _16>{}));
  constexpr int N = decltype(size(proto))::value;
  float resident[2][N];
  CUTE_UNROLL
  for (int pass = 0; pass < 2; ++pass) {
    CUTE_UNROLL
    for (int i = 0; i < N; ++i) {
      const auto xy = coords(i);
      const int dk = pass * 64 + warp * 16 + get<0>(xy), dv = v0 + get<1>(xy);
      const int slot = indices ? indices[seq] : seq;
      resident[pass][i] = pool == nullptr ? 0.f
          : pool[((int64_t)slot * H + head) * D * D +
                 (raw_h0_k_last ? dv * D + dk : dk * D + dv)];
    }
  }
  const int first = mapping[seq];
  for (int cp = first; cp < mapping[seq + 1]; ++cp) {
    const int64_t base = ((int64_t)cp * H + head) * D * D;
    CUTE_UNROLL
    for (int pass = 0; pass < 2; ++pass) {
      CUTE_UNROLL
      for (int i = 0; i < N; ++i) {
        const auto xy = coords(i);
        const int dk = pass * 64 + warp * 16 + get<0>(xy), dv = get<1>(xy);
        out[base + dk * D + v0 + dv] = resident[pass][i];
        if constexpr (SeedFirst) {
          if (cp == first) {
            // Seeded prepare already wrote the first continuation state.
            resident[pass][i] = out[base + (int64_t)H * D * D + dk * D + v0 + dv];
          } else {
            state[dv * LD + dk] = resident[pass][i];
          }
        } else {
          state[dv * LD + dk] = resident[pass][i];
        }
      }
    }
    if (cp + 1 == mapping[seq + 1])
      break;
    if constexpr (SeedFirst) {
      if (cp == first)
        continue;
    }
    CUTE_UNROLL
    for (int pass = 0; pass < 2; ++pass) {
      if (fallback[cp * H + head]) {
        constexpr int Vec = 4, Width = D / Vec;
        const float *source = mt + base + pass * 64 * D;
        if (mt_use_aiu) {
          // Express the FP32 row as adjacent pairs of b16 elements; the
          // copy engine transfers both halves without numerical conversion.
          if (threadIdx.x == 0) {
            CUTE_UNROLL
            for (int row = 0; row < 64; row += 32) {
              const auto dst = static_cast<uint32_t>(
                  __cvta_generic_to_shared(matrix + row * LD));
              const float *src = source + row * D;
              asm volatile(
                  "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16"
                  " [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                  :: "r"(dst), "l"(src), "r"(2 * D), "r"(32), "r"(1),
                     "r"(2 * LD), "r"(32), "r"(1),
                     "l"(int64_t(D * sizeof(float))), "l"(int64_t(0)),
                     "r"(0), "r"(0), "r"(0), "r"(0)
                  : "memory");
            }
            ff_aiu_commit();
            ff_aiu_wait_group<0>();
          }
        } else if (mt_aligned) {
          for (int i = threadIdx.x; i < 64 * Width; i += blockDim.x)
            *reinterpret_cast<float4 *>(matrix + (i / Width) * LD + (i % Width) * Vec) =
                *reinterpret_cast<const float4 *>(source + i * Vec);
        } else {
          for (int i = threadIdx.x; i < 64 * D; i += blockDim.x)
            matrix[(i / D) * LD + i % D] = source[i];
        }
        __syncthreads();
        auto a = make_tensor(make_smem_ptr(matrix + warp * 16 * LD),
                             Layout<Shape<_16, Int<D>>, Stride<Int<LD>, _1>>{});
        auto b = make_tensor(make_smem_ptr(state),
                             Layout<Shape<_16, Int<D>>, Stride<Int<LD>, _1>>{});
        auto acc = folded_fp32_product(a, b, lane);
        CUTE_UNROLL
        for (int i = 0; i < N; ++i)
          resident[pass][i] = acc(i);
        __syncthreads();
      } else {
        CUTE_UNROLL
        for (int i = 0; i < N; ++i)
          resident[pass][i] = 0.f;
      }
      CUTE_UNROLL
      for (int i = 0; i < N; ++i) {
        const auto xy = coords(i);
        const int dk = pass * 64 + warp * 16 + get<0>(xy), dv = v0 + get<1>(xy);
        resident[pass][i] += ht[base + dk * D + dv];
      }
    }
  }
}
} // namespace flashqla_folded
#else
// Every registered kernel has an image for both PPU generations. Host dispatch
// admits only tc02; the tc01 placeholders preserve fat-binary registration.
namespace flashqla_folded {
using FoldE = __ppu_bfloat16;
template <int Groups>
__global__ void gdn_folded_kkt_bf16_kernel_gen(
    FoldE *, const FoldE *, const float *, const int *, const int *,
    int, int, int, int) {}
template <int Groups, int StaticH = 0, int StaticHg = 0>
__global__ void gdn_folded_grouped_kernel_gen(
    const FoldE *, const FoldE *, const FoldE *, const float *, const float *,
    FoldE *, const int *, const int *, int, int, float, int, int) {}
__global__ void gdn_folded_bf16_coefficients_g2_kernel(
    const FoldE *, const FoldE *, const float *, const float *, FoldE *,
    const int *, const int *, int, int, float, int, int) {}
template <int G, int StaticH = 0, int StaticHg = 0>
__global__ void gdn_folded_fused_g_128_kernel(
    const FoldE *__restrict__, const FoldE *__restrict__,
    const float *__restrict__, const float *__restrict__,
    FoldE *__restrict__, const int *__restrict__, const int *__restrict__,
    int, int, float, int, int) {}
__global__ void gdn_folded_bf16_coefficients_g1_nobar_kernel(
    const FoldE *__restrict__, const FoldE *__restrict__,
    const float *__restrict__, const float *__restrict__,
    FoldE *__restrict__, const int *__restrict__, const int *__restrict__,
    int, int, float, int, int) {}
template <bool FuseCSG = false>
__global__ void gdn_folded_coeff_g1_1w_kernel(
    const FoldE *__restrict__, const FoldE *__restrict__,
    const float *__restrict__, const float *__restrict__,
    FoldE *__restrict__, const int *__restrict__, const int *__restrict__,
    int, int, float, int, int, float *__restrict__, int32_t *__restrict__) {}
template <bool FuseCSG = false>
__global__ void gdn_folded_coeff_g1_2w_kernel(
    const FoldE *__restrict__, const FoldE *__restrict__,
    const float *__restrict__, const float *__restrict__,
    FoldE *__restrict__, const int *__restrict__, const int *__restrict__,
    int, int, float, int, int, float *__restrict__, int32_t *__restrict__) {}
template <bool FuseCSG = false>
__global__ void gdn_folded_coeff_g2_2w_kernel(
    const FoldE *__restrict__, const FoldE *__restrict__,
    const float *__restrict__, const float *__restrict__,
    FoldE *__restrict__, const int *__restrict__, const int *__restrict__,
    int, int, float, int, int, float *__restrict__, int32_t *__restrict__) {}
template <int G, int StaticH = 0, int StaticHg = 0, bool FuseCSG = false>
__global__ void gdn_folded_coeff_gw_kernel(
    const FoldE *__restrict__, const FoldE *__restrict__,
    const float *__restrict__, const float *__restrict__,
    FoldE *__restrict__, const int *__restrict__, const int *__restrict__,
    int, int, float, int, int, float *__restrict__, int32_t *__restrict__) {}
template <int HV, int HGV, bool Mapped = false>
__global__ void gdn_folded_pair_seed_kernel(
    const FoldE *, const FoldE *, const FoldE *, const float *,
    const int *, const int *, int, int, int64_t, const float *, float *, const int *) {}
template <int Groups, bool WriteA>
__global__ void gdn_folded_bf16_coefficients_kernel(
    const FoldE *, const FoldE *, FoldE *, const float *, const float *,
    FoldE *, const int *, const int *, int, int, float, int, int) {}
template <int Groups, int StaticH = 0, int StaticHg = 0>
__global__ void gdn_folded_precise_kernel(const FoldE *, const FoldE *, FoldE *,
                                          const float *, const float *, FoldE *,
                                          const int *, const int *, int, int,
                                          float, int, int) {}
template <int HV, int HGV, bool StateBf16>
__global__ void gdn_folded_state_kernel(const FoldE *, const FoldE *,
                                        const FoldE *, const float *,
                                        const int *, const int *, void *,
                                        void *, int, int, int64_t) {}
template <int HV, int HGV, bool StateBf16>
__global__ void gdn_folded_seeded_state_kernel(const FoldE *, const FoldE *,
                                        const FoldE *, const float *,
                                        const int *, const int *, void *,
                                        void *, int, int, int64_t, const float *,
                                        const int *, float *, bool) {}
template <bool SeedFirst>
__global__ void gdn_folded_correct_kernel(float *, const float *, const float *,
                                          const float *, const signed char *,
                                          const int *, const int *, int, bool) {}
} // namespace flashqla_folded
#endif

namespace flashqla_folded {

#if defined(FLASHQLA_ARCH_150)
template <typename Element, int H_TPL, int Hg_TPL>
__device__ __forceinline__ void folded_inline_fp64_repair(
    Element* __restrict__ o,
    const Element* __restrict__ q,
    const Element* __restrict__ k,
    const Element* __restrict__ v,
    const float* __restrict__ repair_g,
    const float* __restrict__ repair_beta,
    const float* __restrict__ repair_h0,
    float* __restrict__ ht_out,
    const int* __restrict__ raw_cu_seqlens,
    int raw_seq, int head_idx, int key_head, int dv_base,
    int num_tokens, int64_t v_token_stride, float scale) {
  using Accumulator = double;
  constexpr int Tile = 32, Columns = 2, Width = 8;
  const int bos = raw_cu_seqlens[raw_seq];
  const int eos = raw_cu_seqlens[raw_seq + 1];
  if (raw_cu_seqlens[0] != 0 || bos < 0 || eos < bos || eos > num_tokens) __trap();
  extern __shared__ char repair_smem[];
  Element* shared_q = reinterpret_cast<Element*>(repair_smem);
  Element* shared_k = shared_q + Tile * 128;
  Element* shared_v = shared_k + Tile * 128;
  Element* shared_out = shared_v + Tile * Width;
  Accumulator* shared_decay = reinterpret_cast<Accumulator*>(shared_out + Tile * Width);
  Accumulator* shared_beta = shared_decay + Tile;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int pass = 0; pass < 8; ++pass) {
    const int group_dv = dv_base + pass * Width;
    const int warp_dv = group_dv + warp * Columns;
    Accumulator state[Columns][4];
    #pragma unroll
    for (int c = 0; c < Columns; ++c) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (repair_h0 != nullptr) {
          const int dk = lane + 32 * j;
          const int dv = warp_dv + c;
          const int64_t off = ((int64_t)raw_seq * H_TPL + head_idx) * 128 * 128 + dk * 128 + dv;
          state[c][j] = Accumulator(repair_h0[off]);
        } else {
          state[c][j] = 0.0;
        }
      }
    }
    for (int tile = bos; tile < eos; tile += Tile) {
      const int count = (eos - tile < Tile) ? (eos - tile) : Tile;
      for (int i = tid; i < count * 128; i += 128) {
        const int token = tile + (i >> 7);
        const int dk = i & 127;
        const int64_t src = ((int64_t)token * Hg_TPL + key_head) * 128 + dk;
        shared_q[i] = q[src];
        shared_k[i] = k[src];
      }
      for (int i = tid; i < count * Width; i += 128) {
        const int token = tile + (i >> 3);
        const int dv = group_dv + (i & 7);
        shared_v[i] = v[(int64_t)token * v_token_stride + head_idx * 128 + dv];
      }
      if (tid < count) {
        const int token = tile + tid;
        shared_decay[tid] = exp(Accumulator(repair_g[(int64_t)token * H_TPL + head_idx]));
        shared_beta[tid] = Accumulator(repair_beta[(int64_t)token * H_TPL + head_idx]);
      }
      __syncthreads();
      for (int token = 0; token < count; ++token) {
        const Accumulator decay = shared_decay[token];
        const Accumulator beta_val = shared_beta[token];
        Accumulator qv[4], kv[4], pred[Columns] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int off = token * 128 + lane + 32 * j;
          qv[j] = Accumulator(PLA_BF162FLOAT(shared_q[off]));
          kv[j] = Accumulator(PLA_BF162FLOAT(shared_k[off]));
          #pragma unroll
          for (int c = 0; c < Columns; ++c) {
            state[c][j] *= decay;
            pred[c] = fma(state[c][j], kv[j], pred[c]);
          }
        }
        Accumulator val[Columns], delta[Columns], out_v[Columns] = {};
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
          #pragma unroll
          for (int offset = 16; offset; offset >>= 1)
            pred[c] += __shfl_xor_sync(0xffffffffu, pred[c], offset);
          val[c] = Accumulator(PLA_BF162FLOAT(shared_v[token * Width + warp * Columns + c]));
          delta[c] = beta_val * (val[c] - pred[c]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          #pragma unroll
          for (int c = 0; c < Columns; ++c)
            state[c][j] = fma(delta[c], kv[j], state[c][j]);
          #pragma unroll
          for (int c = 0; c < Columns; ++c)
            out_v[c] = fma(state[c][j], qv[j], out_v[c]);
        }
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
          #pragma unroll
          for (int offset = 16; offset; offset >>= 1)
            out_v[c] += __shfl_xor_sync(0xffffffffu, out_v[c], offset);
          if (lane == 0)
            shared_out[token * Width + warp * Columns + c] =
                PLA_FLOAT2BF16_RN(float(out_v[c] * Accumulator(scale)));
        }
      }
      __syncthreads();
      for (int i = tid; i < count * Width; i += 128) {
        const int token = tile + (i >> 3);
        const int dv = group_dv + (i & 7);
        o[((int64_t)token * H_TPL + head_idx) * 128 + dv] = shared_out[i];
      }
      __syncthreads();
    }
    if (ht_out != nullptr) {
      #pragma unroll
      for (int c = 0; c < Columns; ++c) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int dk = lane + 32 * j;
          const int dv = warp_dv + c;
          const int64_t off = ((int64_t)raw_seq * H_TPL + head_idx) * 128 * 128 + dk * 128 + dv;
          ht_out[off] = float(state[c][j]);
        }
      }
    }
  }
}
#endif

template <typename Element, int H_TPL, int Hg_TPL, int NGRP,
          int DVH_TPL = FF_DVH, bool AUX_P_TPL = false,
          bool STATE_BF16 = false, int RepairMode = 0>
__global__ void __launch_bounds__(FF_WG * (AUX_P_TPL ? 2 : NGRP), FF_MIN_BLOCKS)
gdn_folded_forward_kernel(
    Element* __restrict__ o,
    const Element* __restrict__ q,
    const Element* __restrict__ k,
    const Element* __restrict__ v,
    const Element* __restrict__ a,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    const fq::StatePool<STATE_BF16>* __restrict__ h0,
    fq::StatePool<STATE_BF16>* __restrict__ ht_out,
    fq::StatePool<STATE_BF16>* __restrict__ raw_state,
    const fq::StatePool<STATE_BF16>* __restrict__ raw_state_input,
    const int* __restrict__ raw_state_indices,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ cp_seq_map,
    const int* __restrict__ raw_cu_seqlens,
    const int* __restrict__ num_warmup_chunks,
    const signed char* __restrict__ fallback_mask,
    int batch_size, int num_tokens, int raw_batch_size,
    float scale, int64_t v_token_stride, const int* precision_flags,
    const float* __restrict__ repair_g,
    const float* __restrict__ repair_beta,
    const float* __restrict__ repair_h0)
{
#if defined(FLASHQLA_ARCH_150)
  constexpr bool FF_PREPARE_MODE = false;
  constexpr bool compute_mt = false;
  constexpr int prepare_task = 0;
  const int folded_head = (NGRP == 2) ? int(blockIdx.x) : (int(blockIdx.x) / 2);
  int folded_sequence = int(blockIdx.y);
  if (batch_size == 2 &&
      (cu_seqlens[2] - cu_seqlens[1]) > (cu_seqlens[1] - cu_seqlens[0])) {
    folded_sequence = 1 - folded_sequence;
  }
  if constexpr (RepairMode == 1) {
    const int raw_seq = cp_seq_map ? cp_seq_map[folded_sequence] : folded_sequence;
    const int key_head = folded_head / (H_TPL / Hg_TPL);
    if (raw_seq < 0 || raw_seq >= raw_batch_size ||
        precision_flags[int64_t(raw_seq) * Hg_TPL + key_head] != 0) return;
  } else if constexpr (RepairMode == 2) {
    const int raw_seq = cp_seq_map ? cp_seq_map[folded_sequence] : folded_sequence;
    const int key_head = folded_head / (H_TPL / Hg_TPL);
    if (raw_seq < 0 || raw_seq >= raw_batch_size) return;
    if (precision_flags[int64_t(raw_seq) * Hg_TPL + key_head] != 0) {
      if (cu_seqlens[folded_sequence] == raw_cu_seqlens[raw_seq]) {
        const int dv_base = (NGRP == 2) ? 0 : ((int(blockIdx.x) & 1) * 64);
        folded_inline_fp64_repair<Element, H_TPL, Hg_TPL>(
            o, q, k, v, repair_g, repair_beta, repair_h0,
            ht_out, raw_cu_seqlens, raw_seq, folded_head, key_head,
            dv_base, num_tokens, v_token_stride, scale);
      }
      return;
    }
  }
#define FF_BODY_FOLDED 1
#include "folded_fwd_cute_body.inc"
#undef FF_BODY_FOLDED
#endif
}

}  // namespace flashqla_folded

namespace {

template <int H, int Hg, int QKStride, int GateStride, bool PackedQK>
void launch_gdn_folded_gated_scan_impl(const void* a, const void* b, const float* alog,
    const float* bias, const int* cu, const int* chunks, float* cumulative, float* beta,
    const void* q, const void* k, void* qnorm, void* knorm, int count, int tokens, int64_t stride_a,
    int64_t stride_b, int64_t stride_q, int64_t stride_k, hggcStream_t stream) {
  const int qk_blocks = (tokens * Hg + 15) / 16;
  const int gate_blocks = count;
  const int blocks = qk_blocks > gate_blocks ? qk_blocks : gate_blocks;
  flashqla_folded::folded_gated_scan<H, Hg, QKStride, GateStride, PackedQK><<<blocks, 256, 0, stream>>>(static_cast<const __ppu_bfloat16*>(a),
      static_cast<const __ppu_bfloat16*>(b), alog, bias, cu, chunks, cumulative, beta,
      static_cast<const __ppu_bfloat16*>(q), static_cast<const __ppu_bfloat16*>(k),
      static_cast<__ppu_bfloat16*>(qnorm), static_cast<__ppu_bfloat16*>(knorm), count, tokens,
      stride_a, stride_b, stride_q, stride_k, 1e-6f);
}

template <int H, int Hg>
void launch_gdn_folded_gated_scan_for_heads(const void* a, const void* b, const float* alog,
    const float* bias, const int* cu, const int* chunks, float* cumulative, float* beta,
    const void* q, const void* k, void* qnorm, void* knorm, int count, int tokens, int64_t stride_a,
    int64_t stride_b, int64_t stride_q, int64_t stride_k, hggcStream_t stream) {
  const uintptr_t alignment = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                              reinterpret_cast<uintptr_t>(qnorm) |
                              reinterpret_cast<uintptr_t>(knorm);
  const bool packed = (alignment & 3) == 0 && (stride_q & 1) == 0 && (stride_k & 1) == 0;
  if (!packed)
    launch_gdn_folded_gated_scan_impl<H, Hg, 0, 0, false>(a, b, alog, bias, cu, chunks, cumulative, beta,
        q, k, qnorm, knorm, count, tokens, stride_a, stride_b, stride_q, stride_k, stream);
  else if (stride_q == (2 * Hg + H) * 128 && stride_k == (2 * Hg + H) * 128 &&
           stride_a == 2 * H && stride_b == 2 * H)
    launch_gdn_folded_gated_scan_impl<H, Hg, (2 * Hg + H) * 128, 2 * H, true>(a, b, alog, bias, cu, chunks, cumulative,
        beta, q, k, qnorm, knorm, count, tokens, stride_a, stride_b, stride_q, stride_k, stream);
  else
    launch_gdn_folded_gated_scan_impl<H, Hg, 0, 0, true>(a, b, alog, bias, cu, chunks, cumulative, beta, q,
        k, qnorm, knorm, count, tokens, stride_a, stride_b, stride_q, stride_k, stream);
}

} // namespace

void launch_gdn_folded_gated_scan(const void* a, const void* b, const float* alog,
    const float* bias, const int* cu, const int* chunks, float* cumulative, float* beta,
    const void* q, const void* k, void* qnorm, void* knorm, int count, int tokens, int H, int Hg,
    int64_t stride_a, int64_t stride_b, int64_t stride_q, int64_t stride_k, hggcStream_t stream) {
    if (H == 24 && Hg == 8)
        launch_gdn_folded_gated_scan_for_heads<24, 8>(a, b, alog, bias, cu, chunks,
            cumulative, beta, q, k, qnorm, knorm, count, tokens, stride_a, stride_b,
            stride_q, stride_k, stream);
    else if (H == 12 && Hg == 4)
        launch_gdn_folded_gated_scan_for_heads<12, 4>(a, b, alog, bias, cu, chunks,
            cumulative, beta, q, k, qnorm, knorm, count, tokens, stride_a, stride_b,
            stride_q, stride_k, stream);
    else
        throw std::invalid_argument("unsupported folded gating head configuration");
}

#define FOLDED_HEAD_CONFIGS(M)                                                 \
  M(128, 16)                                                                   \
  M(64, 16)                                                                    \
  M(64, 8)                                                                     \
  M(48, 16)                                                                    \
  M(32, 16)                                                                    \
  M(32, 8)                                                                     \
  M(32, 4)                                                                     \
  M(24, 8)                                                                     \
  M(16, 16)                                                                    \
  M(16, 8)                                                                     \
  M(16, 4)                                                                     \
  M(16, 2)                                                                     \
  M(12, 4)                                                                     \
  M(8, 4)                                                                      \
  M(8, 2)                                                                      \
  M(8, 1)                                                                      \
  M(6, 2)                                                                      \
  M(4, 2)

void launch_folded_coefficients_fused_csg_cute(
    const void *q, const void *k, const float *beta, const float *raw_g,
    void *coefficients, const int *cu, const int *chunks, int count, int tokens,
    int H, int Hg, int sequences, float scale, float *g_cum_out, int32_t *flags,
    hggcStream_t stream) {
  using namespace flashqla_folded;
  hggcMemsetAsync(flags, 0, sizeof(int32_t) * int64_t(sequences) * Hg, stream);
  if (count <= 0) return;
  const int ratio = H / Hg;
  if (ratio == 1) {
    const char *g1_2w_env = std::getenv("PLA_FOLDED_G1_2W");
    const bool use_g1_2w = !(g1_2w_env && g1_2w_env[0] == '0');
    if (use_g1_2w)
      gdn_folded_coeff_g1_2w_kernel<true><<<count * Hg, 64, 0, stream>>>(
          static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
          beta, raw_g, static_cast<FoldE *>(coefficients), cu, chunks,
          count, tokens, scale, H, Hg, g_cum_out, flags);
    else
      gdn_folded_coeff_g1_1w_kernel<true><<<count * Hg, 32, 0, stream>>>(
          static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
          beta, raw_g, static_cast<FoldE *>(coefficients), cu, chunks,
          count, tokens, scale, H, Hg, g_cum_out, flags);
    return;
  }
#define LAUNCH_WPH_GW_CSG(G, SH, SG)                                           \
  gdn_folded_coeff_gw_kernel<G, SH, SG, true>                                  \
      <<<count * Hg *(ratio / G), 128, 0, stream>>>(                           \
          static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),        \
          beta, raw_g, static_cast<FoldE *>(coefficients), cu, chunks,         \
          count, tokens, scale, H, Hg, g_cum_out, flags)
  if (ratio % 4 == 0) {
    if (H == 64 && Hg == 16) LAUNCH_WPH_GW_CSG(4, 64, 16);
    else if (H == 32 && Hg == 8) LAUNCH_WPH_GW_CSG(4, 32, 8);
    else if (H == 16 && Hg == 4) LAUNCH_WPH_GW_CSG(4, 16, 4);
    else if (H == 8 && Hg == 2) LAUNCH_WPH_GW_CSG(4, 8, 2);
    else LAUNCH_WPH_GW_CSG(4, 0, 0);
  } else if (ratio % 3 == 0) {
    if (H == 48 && Hg == 16) LAUNCH_WPH_GW_CSG(3, 48, 16);
    else if (H == 24 && Hg == 8) LAUNCH_WPH_GW_CSG(3, 24, 8);
    else if (H == 12 && Hg == 4) LAUNCH_WPH_GW_CSG(3, 12, 4);
    else LAUNCH_WPH_GW_CSG(3, 0, 0);
  } else if (ratio % 2 == 0) {
    gdn_folded_coeff_g2_2w_kernel<true><<<count * Hg * (ratio / 2), 64, 0, stream>>>(
        static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
        beta, raw_g, static_cast<FoldE *>(coefficients), cu, chunks,
        count, tokens, scale, H, Hg, g_cum_out, flags);
  } else {
    throw std::invalid_argument("unsupported fused csg ratio");
  }
#undef LAUNCH_WPH_GW_CSG
}

void launch_folded_coefficients_cute(const void *q, const void *k, void *a,
                                     const float *beta, const float *g,
                                     void *coefficients, const int *cu,
                                     const int *chunks, int count, int tokens,
                                     int H, int Hg, float scale, bool precise,
                                     hggcStream_t stream) {
  using namespace flashqla_folded;
  if (!precise) {
    const int ratio = H / Hg;
    const char *wph_env = std::getenv("PLA_FOLDED_WPH_COEFF");
    const bool use_wph = !(wph_env && wph_env[0] == '0');
    const char *fg_env = std::getenv("PLA_FOLDED_FUSED_G128");
    const bool allow_fg = !(fg_env && fg_env[0] == '0');
    if (ratio == 1) {
      const bool write_a = a != nullptr;
      if (write_a)
        gdn_folded_bf16_coefficients_kernel<1, true><<<count * Hg, 128, 0, stream>>>(
            static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
            static_cast<FoldE *>(a), beta, g,
            static_cast<FoldE *>(coefficients), cu, chunks, count, tokens,
            scale, H, Hg);
      else {
        const char *g1_nb = std::getenv("PLA_FOLDED_G1_NOBAR");
        const bool allow_g1 = !(g1_nb && g1_nb[0] == '0');
        const char *g1_2w_env = std::getenv("PLA_FOLDED_G1_2W");
        const bool use_g1_2w = !(g1_2w_env && g1_2w_env[0] == '0');
        if (use_wph && allow_g1 && use_g1_2w)
          gdn_folded_coeff_g1_2w_kernel<false><<<count * Hg, 64, 0, stream>>>(
              static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
              beta, g, static_cast<FoldE *>(coefficients), cu, chunks,
              count, tokens, scale, H, Hg, nullptr, nullptr);
        else if (use_wph && allow_g1)
          gdn_folded_coeff_g1_1w_kernel<false><<<count * Hg, 32, 0, stream>>>(
              static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
              beta, g, static_cast<FoldE *>(coefficients), cu, chunks,
              count, tokens, scale, H, Hg, nullptr, nullptr);
        else if (allow_g1)
          gdn_folded_bf16_coefficients_g1_nobar_kernel<<<count * Hg, 128, 0, stream>>>(
              static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
              beta, g, static_cast<FoldE *>(coefficients), cu, chunks,
              count, tokens, scale, H, Hg);
        else
          gdn_folded_bf16_coefficients_kernel<1, false><<<count * Hg, 128, 0, stream>>>(
              static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
              static_cast<FoldE *>(a), beta, g,
              static_cast<FoldE *>(coefficients), cu, chunks, count, tokens,
              scale, H, Hg);
      }
      return;
    }
#define LAUNCH_KKT_GEN(G, SMEM)                                                \
  gdn_folded_kkt_bf16_kernel_gen<G>                                            \
      <<<count * Hg *(ratio / G), 128, SMEM, stream>>>(                        \
          static_cast<FoldE *>(a), static_cast<const FoldE *>(k), beta, cu,    \
          chunks, count, tokens, H, Hg)
#define LAUNCH_GRP_GEN(G, SH, SG)                                              \
  gdn_folded_grouped_kernel_gen<G, SH, SG>                                     \
      <<<count * Hg *(ratio / G), 128 * G, 0, stream>>>(                       \
          static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),        \
          static_cast<const FoldE *>(a), beta, g,                              \
          static_cast<FoldE *>(coefficients), cu, chunks, count, tokens,       \
          scale, H, Hg)
    if (a == nullptr && allow_fg) {
#define LAUNCH_WPH_GW(G, SH, SG)                                               \
  gdn_folded_coeff_gw_kernel<G, SH, SG, false>                                 \
      <<<count * Hg *(ratio / G), 128, 0, stream>>>(                           \
          static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),        \
          beta, g, static_cast<FoldE *>(coefficients), cu, chunks,             \
          count, tokens, scale, H, Hg, nullptr, nullptr)
#define LAUNCH_FUSED_G128(G, SH, SG)                                           \
  gdn_folded_fused_g_128_kernel<G, SH, SG>                                     \
      <<<count * Hg *(ratio / G), 128, 0, stream>>>(                           \
          static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),        \
          beta, g, static_cast<FoldE *>(coefficients), cu, chunks,             \
          count, tokens, scale, H, Hg)
      if (ratio % 4 == 0) {
        if (use_wph) {
          if (H == 64 && Hg == 16) LAUNCH_WPH_GW(4, 64, 16);
          else if (H == 32 && Hg == 8) LAUNCH_WPH_GW(4, 32, 8);
          else if (H == 16 && Hg == 4) LAUNCH_WPH_GW(4, 16, 4);
          else if (H == 8 && Hg == 2) LAUNCH_WPH_GW(4, 8, 2);
          else LAUNCH_WPH_GW(4, 0, 0);
        } else {
          if (H == 64 && Hg == 16) LAUNCH_FUSED_G128(4, 64, 16);
          else if (H == 32 && Hg == 8) LAUNCH_FUSED_G128(4, 32, 8);
          else if (H == 16 && Hg == 4) LAUNCH_FUSED_G128(4, 16, 4);
          else if (H == 8 && Hg == 2) LAUNCH_FUSED_G128(4, 8, 2);
          else LAUNCH_FUSED_G128(4, 0, 0);
        }
        return;
      } else if (ratio % 3 == 0) {
        if (use_wph) {
          if (H == 48 && Hg == 16) LAUNCH_WPH_GW(3, 48, 16);
          else if (H == 24 && Hg == 8) LAUNCH_WPH_GW(3, 24, 8);
          else if (H == 12 && Hg == 4) LAUNCH_WPH_GW(3, 12, 4);
          else LAUNCH_WPH_GW(3, 0, 0);
        } else {
          if (H == 48 && Hg == 16) LAUNCH_FUSED_G128(3, 48, 16);
          else if (H == 24 && Hg == 8) LAUNCH_FUSED_G128(3, 24, 8);
          else if (H == 12 && Hg == 4) LAUNCH_FUSED_G128(3, 12, 4);
          else LAUNCH_FUSED_G128(3, 0, 0);
        }
        return;
      } else if (use_wph && ratio % 2 == 0) {
        gdn_folded_coeff_g2_2w_kernel<false><<<count * Hg * (ratio / 2), 64, 0, stream>>>(
            static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
            beta, g, static_cast<FoldE *>(coefficients), cu, chunks,
            count, tokens, scale, H, Hg, nullptr, nullptr);
        return;
      }
#undef LAUNCH_WPH_GW
#undef LAUNCH_FUSED_G128
    }
    static const int fused_g2_max_tasks = [] {
      const char *env = std::getenv("PLA_FOLDED_FUSED_G2_MAX_TASKS");
      return env ? std::atoi(env) : 0;
    }();
    if (a == nullptr && (ratio % 2 == 0) && (ratio % 3 != 0) &&
        (int64_t)count * Hg * (ratio / 2) <= fused_g2_max_tasks) {
      gdn_folded_bf16_coefficients_g2_kernel
          <<<count * Hg * (ratio / 2), 256, 0, stream>>>(
              static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),
              beta, g, static_cast<FoldE *>(coefficients), cu, chunks,
              count, tokens, scale, H, Hg);
      return;
    }
    if (ratio % 4 == 0) {
      LAUNCH_KKT_GEN(4, 19968);
      if (H == 8 && Hg == 2) LAUNCH_GRP_GEN(2, 8, 2);
      else if (H == 16 && Hg == 4) LAUNCH_GRP_GEN(2, 16, 4);
      else if (H == 32 && Hg == 8) LAUNCH_GRP_GEN(2, 32, 8);
      else if (H == 64 && Hg == 16) LAUNCH_GRP_GEN(2, 64, 16);
      else LAUNCH_GRP_GEN(2, 0, 0);
    } else if (ratio % 3 == 0) {
      LAUNCH_KKT_GEN(3, 16128);
      if (H == 24 && Hg == 8) LAUNCH_GRP_GEN(3, 24, 8);
      else if (H == 48 && Hg == 16) LAUNCH_GRP_GEN(3, 48, 16);
      else if (H == 12 && Hg == 4) LAUNCH_GRP_GEN(3, 12, 4);
      else LAUNCH_GRP_GEN(3, 0, 0);
    } else {
      LAUNCH_KKT_GEN(2, 12288);
      if (H == 32 && Hg == 16) LAUNCH_GRP_GEN(2, 32, 16);
      else LAUNCH_GRP_GEN(2, 0, 0);
    }
#undef LAUNCH_GRP_GEN
#undef LAUNCH_KKT_GEN
    return;
  }
  const int ratio = H / Hg;
#define LAUNCH_PRECISE(G, SH, SG)                                              \
  gdn_folded_precise_kernel<G, SH, SG>                                         \
      <<<count * Hg *(ratio / G), 128 * G, 0, stream>>>(                       \
          static_cast<const FoldE *>(q), static_cast<const FoldE *>(k),        \
          static_cast<FoldE *>(a), beta, g,                                    \
          static_cast<FoldE *>(coefficients), cu, chunks, count, tokens,       \
          scale, H, Hg)
  if (H == 24 && Hg == 8) {
    LAUNCH_PRECISE(3, 24, 8);
  } else if (H == 12 && Hg == 4) {
    LAUNCH_PRECISE(3, 12, 4);
  } else if (ratio == 1) {
    LAUNCH_PRECISE(1, 0, 0);
  } else if (ratio == 3) {
    LAUNCH_PRECISE(3, 0, 0);
  } else {
    LAUNCH_PRECISE(2, 0, 0);
  }
#undef LAUNCH_PRECISE
}

template <int H, int Hg, bool StateBf16>
void launch_folded_state(const void *k, const void *v, const void *coefficients,
                         const int *cu, const int *warmup, void *ht, void *mt,
                         int batch, int tokens, int64_t v_stride,
                         hggcStream_t stream) {
  using namespace flashqla_folded;
  const float *g = reinterpret_cast<const float *>(
      static_cast<const FoldE *>(coefficients) + (int64_t)tokens * H * 160);
  static std::once_flag configured;
  std::call_once(configured, [] {
    const auto status = hggcFuncSetAttribute(
        gdn_folded_state_kernel<H, Hg, StateBf16>,
        hggcFuncAttributeMaxDynamicSharedMemorySize, 130 * 1024);
    if (status != hggcSuccess)
      throw std::runtime_error(hggcGetErrorString(status));
  });
  gdn_folded_state_kernel<H, Hg, StateBf16>
      <<<dim3(H * 4, batch), dim3(128, 1),
         FoldedStateSmemLayout<1>::TOTAL,
         stream>>>(static_cast<const FoldE *>(k), static_cast<const FoldE *>(v),
                   static_cast<const FoldE *>(coefficients), g, cu, warmup, ht,
                   mt, batch, tokens, v_stride);
}

template <int H, int Hg, bool StateBf16>
void launch_folded_seeded_state(const void *k, const void *v,
                              const void *coefficients, const int *cu,
                              const int *warmup, void *ht, void *mt, int batch,
                              int tokens, int64_t v_stride, hggcStream_t stream,
                              const float *initial_pool, const int *first_slot,
                              float *corrected, bool seed_k_last) {
  using namespace flashqla_folded;
  const auto *coeff = static_cast<const FoldE *>(coefficients);
  const auto *g = reinterpret_cast<const float *>(coeff + (int64_t)tokens * H * 160);
  static std::once_flag configured;
  std::call_once(configured, [] {
    const auto status = hggcFuncSetAttribute(
        gdn_folded_seeded_state_kernel<H, Hg, StateBf16>,
        hggcFuncAttributeMaxDynamicSharedMemorySize, 130 * 1024);
    if (status != hggcSuccess)
      throw std::runtime_error(hggcGetErrorString(status));
  });
  gdn_folded_seeded_state_kernel<H, Hg, StateBf16>
      <<<dim3(H * 2, batch * 2 - 1), 128, FoldedStateSmemLayout<1>::TOTAL, stream>>>(
          static_cast<const FoldE *>(k), static_cast<const FoldE *>(v), coeff,
          g, cu, warmup, ht, mt, batch, tokens, v_stride, initial_pool, first_slot,
          corrected, seed_k_last);
}

template <int H, int Hg, bool Mapped = false>
void launch_folded_pair_seed_impl(const void *k, const void *v, const void *coefficients,
                                  const int *cu, const int *warmup, int raw_batch,
                                  int tokens, int64_t v_stride, const float *initial_pool,
                                  float *corrected, hggcStream_t stream,
                                  int cp_batch, const int *raw_to_cp) {
  using namespace flashqla_folded;
  const auto *coeff = static_cast<const FoldE *>(coefficients);
  const auto *g = reinterpret_cast<const float *>(coeff + (int64_t)tokens * H * 160);
  static std::once_flag configured;
  std::call_once(configured, [] {
    const auto status = hggcFuncSetAttribute(
        gdn_folded_pair_seed_kernel<H, Hg, Mapped>,
        hggcFuncAttributeMaxDynamicSharedMemorySize, 130 * 1024);
    if (status != hggcSuccess)
      throw std::runtime_error(hggcGetErrorString(status));
  });
  gdn_folded_pair_seed_kernel<H, Hg, Mapped>
      <<<dim3(H * 2, raw_batch), 128, FoldedStateSmemLayout<1>::TOTAL, stream>>>(
          static_cast<const FoldE *>(k), static_cast<const FoldE *>(v), coeff, g,
          cu, warmup, cp_batch, tokens, v_stride, initial_pool, corrected, raw_to_cp);
}

void launch_folded_pair_seed_cute(const void *k, const void *v, const void *coefficients,
                                  const int *cu, const int *warmup, int raw_batch,
                                  int tokens, int H, int Hg, int64_t v_stride,
                                  const float *initial_pool, float *corrected,
                                  hggcStream_t stream, int cp_batch,
                                  const int *raw_to_cp) {
#define PAIR_CASE(HV, HGV) \
  if (H == HV && Hg == HGV) { \
    if (raw_to_cp) \
      launch_folded_pair_seed_impl<HV, HGV, true>(k, v, coefficients, cu, warmup, \
          raw_batch, tokens, v_stride, initial_pool, corrected, stream, cp_batch, raw_to_cp); \
    else \
      launch_folded_pair_seed_impl<HV, HGV, false>(k, v, coefficients, cu, warmup, \
          raw_batch, tokens, v_stride, initial_pool, corrected, stream, cp_batch, nullptr); \
    return; \
  }
  FOLDED_HEAD_CONFIGS(PAIR_CASE)
#undef PAIR_CASE
  throw std::invalid_argument("unsupported folded pair seed head configuration");
}

void launch_folded_prepare_h_cute(const void *k, const void *v,
                                  const void *coefficients, const int *cu,
                                  const int *warmup, void *ht, void *mt,
                                  int batch, int tokens, int H, int Hg,
                                  int64_t v_stride, bool precise,
                                  hggcStream_t stream, const float *initial_pool,
                                  const int *first_slot, float *corrected,
                                  bool seed_k_last) {
  if (corrected != nullptr) {
    if (precise && H == 24 && Hg == 8) {
      launch_folded_seeded_state<24, 8, false>(k, v, coefficients, cu, warmup, ht, mt,
          batch, tokens, v_stride, stream, initial_pool, first_slot, corrected, seed_k_last);
      return;
    }
#define SEED_CASE(HV, HGV)     if (H == HV && Hg == HGV) {       launch_folded_seeded_state<HV, HGV, true>(k, v, coefficients, cu, warmup, ht, mt,           batch, tokens, v_stride, stream, initial_pool, first_slot, corrected, seed_k_last);       return;     }
    FOLDED_HEAD_CONFIGS(SEED_CASE)
#undef SEED_CASE
    throw std::invalid_argument("unsupported folded seeded state head configuration");
  }
  if (!precise && H == 24 && Hg == 8) {
    launch_folded_state<24, 8, true>(k, v, coefficients, cu, warmup, ht, mt,
                                     batch, tokens, v_stride, stream);
    return;
  }
#define STATE_CASE(HV, HGV)                                                    \
  if (H == HV && Hg == HGV) {                                                  \
    if (precise)                                                               \
      launch_folded_state<HV, HGV, false>(k, v, coefficients, cu, warmup, ht,  \
                                          mt, batch, tokens, v_stride,         \
                                          stream);                             \
    else                                                                       \
      launch_folded_state<HV, HGV, true>(k, v, coefficients, cu, warmup, ht,   \
                                         mt, batch, tokens, v_stride, stream); \
    return;                                                                    \
  }
  FOLDED_HEAD_CONFIGS(STATE_CASE)
#undef STATE_CASE
  throw std::invalid_argument("unsupported folded state head configuration");
}

template <int H, int Hg, int RepairMode>
void launch_folded_forward(void *output, const void *q, const void *k,
                           const void *v, const void *coefficients,
                           const int *cu, const int *mapping, const int *raw_cu,
                           const float *h0, void *ht_out, float *pool, const int *indices,
                           int batch, int tokens, int raw_batch, int device,
                           int64_t v_stride, float scale, const int* flags,
                           const float* repair_g, const float* repair_beta,
                           const float* repair_h0, hggcStream_t stream) {
  using E = __ppu_bfloat16;
  using namespace flashqla_folded;
  const E *a = static_cast<const E *>(coefficients);
  const float *m =
      reinterpret_cast<const float *>(a + (int64_t)tokens * H * 128);
  const float *g =
      reinterpret_cast<const float *>(a + (int64_t)tokens * H * 160);
  static std::once_flag configured[64];
  auto configure = [] {
    hggcFuncSetAttribute(gdn_folded_forward_kernel<E, H, Hg, 1, 64, false, false, RepairMode>,
                         hggcFuncAttributeMaxDynamicSharedMemorySize, 130 * 1024);
  };
  if (device >= 0 && device < 64)
    std::call_once(configured[device], configure);
  else
    configure();
  gdn_folded_forward_kernel<E, H, Hg, 1, 64, false, false, RepairMode>
      <<<dim3(H * 2, batch), dim3(128, 1), FoldedForwardSmemLayout<1>::TOTAL,
         stream>>>(static_cast<E *>(output), static_cast<const E *>(q),
                   static_cast<const E *>(k), static_cast<const E *>(v), a, m,
                   g, h0, static_cast<float *>(ht_out), pool, nullptr, indices, cu, mapping, raw_cu,
                   nullptr, nullptr, batch, tokens, raw_batch, scale, v_stride, flags,
                   repair_g, repair_beta, repair_h0);
}

void launch_folded_fwd_cute(void *output, const void *q, const void *k,
                            const void *v, const void *coefficients,
                            const int *cu, const int *mapping,
                            const int *raw_cu, const float *h0, void *ht_out, float *pool,
                            const int *indices, int batch, int tokens,
                            int raw_batch, int device, int H, int Hg,
                            int64_t v_stride, float scale, const int* flags,
                            int repair_mode, const float* repair_g,
                            const float* repair_beta, const float* repair_h0,
                            hggcStream_t stream) {
#define FORWARD_CASE(HV, HGV)                                                  \
  if (H == HV && Hg == HGV) {                                                  \
    const auto launch = (repair_mode == 2) ? launch_folded_forward<HV, HGV, 2> \
                      : (repair_mode == 1) ? launch_folded_forward<HV, HGV, 1> \
                                           : launch_folded_forward<HV, HGV, 0>;\
    launch(output, q, k, v, coefficients, cu, mapping, raw_cu, h0, ht_out, pool, indices,  \
           batch, tokens, raw_batch, device, v_stride, scale, flags,           \
           repair_g, repair_beta, repair_h0, stream);                          \
    return;                                                                    \
  }
  FOLDED_HEAD_CONFIGS(FORWARD_CASE)
#undef FORWARD_CASE
  throw std::invalid_argument("unsupported folded forward head configuration");
}
#undef FOLDED_HEAD_CONFIGS

void launch_folded_correct_fp32(void *corrected, const void *pool,
                                const void *ht, const void *mt,
                                const signed char *fallback, const int *mapping,
                                const int *indices, int raw_batch, int H,
                                hggcStream_t stream, bool seed_first,
                                bool raw_h0_k_last) {
  using flashqla_folded::gdn_folded_correct_kernel;
  auto *out = static_cast<float *>(corrected);
  const auto *initial = static_cast<const float *>(pool);
  const auto *affine = static_cast<const float *>(ht);
  const auto *linear = static_cast<const float *>(mt);
  const int blocks = raw_batch * H * 8;
  if (seed_first)
    gdn_folded_correct_kernel<true><<<blocks, 128, 0, stream>>>(
        out, initial, affine, linear, fallback, mapping, indices, H, raw_h0_k_last);
  else
    gdn_folded_correct_kernel<false><<<blocks, 128, 0, stream>>>(
        out, initial, affine, linear, fallback, mapping, indices, H, raw_h0_k_last);
}

namespace {

struct FoldedFirstSegment {
  template <typename State, typename Coordinates>
  __device__ __forceinline__ static void load(
      State& state, const Coordinates& coordinates, const void* corrected,
      int segment, int head, int dv_tile, int heads) {
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coordinates); ++m) {
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coordinates); ++n) {
        CUTE_UNROLL
        for (int vv = 0; vv < cute::size<0>(coordinates); ++vv) {
          const auto coord = coordinates(vv, m, n);
          const int64_t offset = flashqla_folded_correction::ch0_off(
              segment, head, cute::get<0>(coord), dv_tile,
              cute::get<1>(coord), heads);
          state(vv, m, n) = static_cast<const float*>(corrected)[offset];
        }
      }
    }
  }
};

template <typename FirstSegment>
void launch_folded_correct_bf16(
    void* corrected, const void* pool, const void* ht, const void* mt,
    const signed char* fallback, const int* mapping, const int* indices,
    int cp_batch, int raw_batch, int heads, int device, hggcStream_t stream,
    bool raw_h0_k_last) {
  using namespace flashqla_folded_correction;
  using E = __ppu_bfloat16;
  const bool raw_aligned = (pool == nullptr) ||
      (reinterpret_cast<std::uintptr_t>(pool) % alignof(float4) == 0);
  const bool ht_aligned =
      (reinterpret_cast<std::uintptr_t>(ht) % alignof(int4) == 0);
  const bool pipe = raw_aligned && ht_aligned &&
      flashqla::tc02_correct_pipeline_allowed(89, 39, raw_batch, heads, cp_batch);
  if (pipe) {
    constexpr int Groups = 1;
    constexpr int GW = 8;
    const int bytes = ch0_smem_bytes(Groups, true);
    ch0_configure_dynamic_smem<E, Groups, true, GW, 0, FirstSegment>(device, bytes);
    correct_h0_cute_kernel<E, Groups, true, GW, 0, FirstSegment>
        <<<raw_batch * heads * 4, 256, bytes, stream>>>(
            corrected, pool, indices, static_cast<const E*>(ht), static_cast<const E*>(mt),
            fallback, mapping, cp_batch, raw_batch, heads,
            pool != nullptr ? 1 : 0, raw_h0_k_last ? 1 : 0, false, false, nullptr, 0);
    return;
  }
  constexpr int Groups = 2;
  constexpr int Padding = 8;
  const int bytes = ch0_smem_bytes(Groups, false) +
                    (Groups * CH0_DVT + CH0_DK) * Padding * sizeof(E);
  ch0_configure_dynamic_smem<E, Groups, false, 4, Padding, FirstSegment>(device, bytes);
  correct_h0_cute_kernel<E, Groups, false, 4, Padding, FirstSegment>
      <<<raw_batch * heads * 2, 256, bytes, stream>>>(
          corrected, pool, indices, static_cast<const E*>(ht), static_cast<const E*>(mt),
          fallback, mapping, cp_batch, raw_batch, heads,
          pool != nullptr ? 1 : 0, raw_h0_k_last ? 1 : 0, false, false, nullptr, 0);
}

}  // namespace

void launch_gdn_correct_native(
    void* corrected, const void* pool, const void* ht, const void* mt,
    const signed char* fallback, const int* mapping, const int* indices,
    int cp_batch, int raw_batch, int heads, int device, hggcStream_t stream,
    bool seed_first, bool raw_h0_k_last) {
  const auto launch = seed_first ? launch_folded_correct_bf16<FoldedFirstSegment>
                                 : launch_folded_correct_bf16<void>;
  launch(corrected, pool, ht, mt, fallback, mapping, indices,
         cp_batch, raw_batch, heads, device, stream, raw_h0_k_last);
}
