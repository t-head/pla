// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Specialize the same CuTe register chain as the dense 128 path. One CTA
// owns a complete 64x64 state, with four warps owning 16 V columns each.
#include "pla_sdk_builtins.h"
// Both D64 layouts omit the intermediates required by the legacy schedule.
#undef FF_GEMM_REORDER
#define FF_GEMM_REORDER 1
#undef FF_REG_CHAIN
#define FF_REG_CHAIN 1
#define FLASHQLA_GDN64
#define FLASHQLA_FOLDED_DEFINITIONS_ONLY
#define FLASHQLA_FWD_NAMESPACE flashqla_gdn64
#include "fused_fwd_cute.cu"
#undef FLASHQLA_FWD_NAMESPACE
#undef FLASHQLA_FOLDED_DEFINITIONS_ONLY
#undef FLASHQLA_GDN64

namespace flashqla_gdn64 {
constexpr int kHeads = 128;
constexpr int kKeyHeads = 32;
using B16 = __ppu_bfloat16;
#include "folded_fwd_common.inc"

// A CTA scans 32 consecutive tokens across all heads, so each load/store
// instruction covers consecutive heads. The last tile never reads padding.
__global__ void gdn64_gate_scan(const float* g, float* sums, int tokens) {
  const int start = blockIdx.x * FF_CS;
  // Load ahead of the dependent FP32 additions. Preserve sequential rounding.
  float rows[FF_CS];
  #pragma unroll
  for (int i = 0; i < FF_CS; ++i) {
    const int64_t idx = int64_t(start + i) * kHeads + threadIdx.x;
    rows[i] = start + i < tokens ? g[idx] : 0.0f;
  }
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < FF_CS; ++i) {
    if (start + i < tokens) {
      const int64_t idx = int64_t(start + i) * kHeads + threadIdx.x;
      acc += rows[i];
      sums[idx] = acc;
    }
  }
}

// TC02 C-fragment pairs own adjacent token columns. Reuse the two causal
// gate ratios already computed for QK, including the diagonal mask. The
// original ungated A remains available as the second public result.
__device__ __forceinline__ void ff_store_ag_pair(
    B16* dst, const B16* a, const float* beta, int row, int col,
    int actual, float d0, float d1) {
  auto tile = fq::make_smem_swzA_cs32<FF_CS, FF_CS>(dst);
  const uint32_t pair = *reinterpret_cast<const uint32_t*>(a + row * FF_CS + col);
  const float2 b = *reinterpret_cast<const float2*>(beta + col);
  const float x = fq::element_to_float<B16>(fq::element_from_bits16<B16>(
      fq::get_b16_from_pack(pair, 0)));
  const float y = fq::element_to_float<B16>(fq::element_from_bits16<B16>(
      fq::get_b16_from_pack(pair, 1)));
  const B16 lo = fq::float_to_element<B16>(row < actual && row >= col ? x * d0 * b.x : 0.f);
  const B16 hi = fq::float_to_element<B16>(row < actual && row > col ? y * d1 * b.y : 0.f);
  *reinterpret_cast<uint32_t*>(&tile(row, col)) =
      fq::pack_b16x2_u32(fq::element_bits16<B16>(lo), fq::element_bits16<B16>(hi));
}

template <bool FullTiles>
__global__ void __launch_bounds__(FF_WG, 4) gdn64_fused_fwd(
    B16* __restrict__ o, const B16* __restrict__ q, const B16* __restrict__ k,
    const B16* __restrict__ v, const B16* __restrict__ a,
    const float* __restrict__ beta, const float* __restrict__ g,
    const float* __restrict__ h0, float* __restrict__ ht_out,
    int num_tokens, float scale) {
#if defined(FLASHQLA_ARCH_150)
  using Element = B16;
  constexpr int H_TPL = kHeads, Hg_TPL = kKeyHeads, NGRP = 1, DVH_TPL = FF_DV;
  constexpr bool AUX_P_TPL = false, STATE_BF16 = false;
  constexpr int batch_size = 1, raw_batch_size = 1;
  constexpr int64_t v_token_stride = kHeads * FF_DV;
  const int cu_seqlens[] = {0, num_tokens};
  const int* raw_cu_seqlens = cu_seqlens;
  constexpr const int *cp_seq_map = nullptr, *num_warmup_chunks = nullptr;
  constexpr const int* precision_flags = nullptr;
  constexpr const signed char* fallback_mask = nullptr;
  constexpr bool TC02_REUSE_VD = true;
#define FF_BODY_GDN64
#define FF_VD_INPLACE
#define FF_BODY_LEGACY_TC01
#include "fused_fwd_cute_body.inc"
#undef FF_BODY_LEGACY_TC01
#undef FF_VD_INPLACE
#undef FF_BODY_GDN64
#endif
}

__global__ __launch_bounds__(128, 6) void gdn64_kkt(
    B16* a, const B16* k, const float* beta, int chunks, int tokens, int* parallel) {
#if defined(FLASHQLA_ARCH_150)
  folded_kkt_body<4>(a, k, beta, nullptr, nullptr, chunks, tokens,
                     kHeads, kKeyHeads, parallel);
#endif
}

#if !defined(FLASHQLA_ARCH_150)
// Preserve registration in the TC01 image. The host admits TC02 only.
template <int Groups, int StaticH, int StaticHg>
__global__ void gdn_folded_grouped_kernel_gen(
    const B16*, const B16*, const B16*, const float*, const float*, B16*,
    const int*, const int*, int, int, float, int, int) {}
#endif

__global__ __launch_bounds__(128, 4) void gdn64_folded_fwd(
    B16* o, const B16* q, const B16* k, const B16* v, const B16* a,
    const float* beta, const float* g, const float* h0, float* ht_out,
    int num_tokens, float scale) {
#if defined(FLASHQLA_ARCH_150)
  using Element = B16;
  constexpr int H_TPL = kHeads, Hg_TPL = kKeyHeads, NGRP = 1, DVH_TPL = FF_DV;
  constexpr bool AUX_P_TPL = false, STATE_BF16 = false;
  constexpr bool FF_PREPARE_MODE = false, compute_mt = false;
  constexpr int prepare_task = 0, folded_sequence = 0, batch_size = 1, raw_batch_size = 1;
  const int folded_head = blockIdx.x;
  const int cu_seqlens[] = {0, num_tokens};
  const int* raw_cu_seqlens = cu_seqlens;
  constexpr const int *cp_seq_map = nullptr, *num_warmup_chunks = nullptr;
  constexpr const int* precision_flags = nullptr;
  constexpr const signed char* fallback_mask = nullptr;
  constexpr int64_t v_token_stride = kHeads * FF_DV;
#define FF_BODY_LEGACY_TC01 1
#define FF_BODY_FOLDED 1
#include "folded_fwd_cute_body.inc"
#undef FF_BODY_FOLDED
#undef FF_BODY_LEGACY_TC01
#endif
}

// Replay only flagged key heads from the untouched FP32 initial state.
// A warp owns four V columns. Each lane carries two K rows in registers.
__global__ void gdn64_repair(
    const B16* q, const B16* k, const B16* v, const float* g, const float* beta,
    const float* h0, B16* o, float* ht, const int* parallel,
    int chunks, int tokens, float scale) {
#if defined(FLASHQLA_ARCH_150)
  const int head = blockIdx.x / 4, kh = head / 4;
  int any = 0;
  for (int c = threadIdx.x; c < chunks; c += 128)
    any |= parallel[kh * chunks + c];
  if (!__syncthreads_or(any)) return;
  const int lane = threadIdx.x % 32;
  const int col = (blockIdx.x % 4) * 16 + (threadIdx.x / 32) * 4;
  const int base = (head * FF_DK + lane) * FF_DV + col;
  float state[4][2];
  CUTE_UNROLL
  for (int i = 0; i < 4; ++i) {
    CUTE_UNROLL
    for (int j = 0; j < 2; ++j)
      state[i][j] = h0 ? h0[base + j * 32 * FF_DV + i] : 0.f;
  }
  // Stage token tiles so each inner recurrence has no dependent HBM
  // accesses. The output tile also coalesces the four warp stores.
  constexpr int Tile = 16, Width = 16;
  __shared__ B16 qs[Tile * FF_DK], ks[Tile * FF_DK];
  __shared__ B16 vs[Tile * Width], os[Tile * Width];
  __shared__ float decay_s[Tile], bs[Tile];
  const int tx = threadIdx.x;
  const int first_col = (blockIdx.x % 4) * Width;
  for (int start = 0; start < tokens; start += Tile) {
    const int count = min(Tile, tokens - start);
    for (int i = tx; i < count * FF_DK; i += 128) {
      const int64_t idx = (int64_t(start + i / FF_DK) * kKeyHeads + kh) * FF_DK + i % FF_DK;
      qs[i] = q[idx];
      ks[i] = k[idx];
    }
    for (int i = tx; i < count * Width; i += 128)
      vs[i] = v[(int64_t(start + i / Width) * kHeads + head) * FF_DV + first_col + i % Width];
    if (tx < count) {
      const int64_t pos = int64_t(start + tx) * kHeads + head;
      decay_s[tx] = expf(g[pos]);
      bs[tx] = beta[pos];
    }
    __syncthreads();
    for (int u = 0; u < count; ++u) {
      const int row = u * FF_DK + lane;
      const float decay = decay_s[u];
      const float k0 = fq::element_to_float<B16>(ks[row]);
      const float k1 = fq::element_to_float<B16>(ks[row + 32]);
      const float q0 = fq::element_to_float<B16>(qs[row]);
      const float q1 = fq::element_to_float<B16>(qs[row + 32]);
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        const int idx = u * Width + (threadIdx.x / 32) * 4 + i;
        float& x = state[i][0];
        float& y = state[i][1];
        x *= decay;
        y *= decay;
        float dot = x * k0 + y * k1;
        CUTE_UNROLL
        for (int d = 16; d; d >>= 1)
          dot += __shfl_xor_sync(0xffffffffu, dot, d);
        const float delta = bs[u] * (fq::element_to_float<B16>(vs[idx]) - dot);
        x += delta * k0;
        y += delta * k1;
        float out = x * q0 + y * q1;
        CUTE_UNROLL
        for (int d = 16; d; d >>= 1)
          out += __shfl_xor_sync(0xffffffffu, out, d);
        if (lane == 0) os[idx] = fq::float_to_element<B16>(out * scale);
      }
    }
    __syncthreads();
    for (int i = tx; i < count * Width; i += 128)
      o[(int64_t(start + i / Width) * kHeads + head) * FF_DV + first_col + i % Width] = os[i];
    __syncthreads();
  }
  if (ht) {
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      ht[base + i] = state[i][0];
      ht[base + 32 * FF_DV + i] = state[i][1];
    }
  }
#endif
}
}  // namespace flashqla_gdn64

void launch_gdn64(const void* q_ptr, const void* k_ptr, const void* v_ptr,
                  const float* g, const float* beta, const float* h0,
                  float* sums, void* a_ptr, void* o_ptr, float* ht, int tokens,
                  float scale, int* parallel, void* coeff, hggcStream_t stream) {
  using namespace flashqla_gdn64;
  const auto* q = static_cast<const B16*>(q_ptr);
  const auto* k = static_cast<const B16*>(k_ptr);
  const auto* v = static_cast<const B16*>(v_ptr);
  auto* a = static_cast<B16*>(a_ptr);
  auto* o = static_cast<B16*>(o_ptr);
  const int chunks = (tokens + FF_CS - 1) / FF_CS;
  gdn64_gate_scan<<<chunks, kHeads, 0, stream>>>(g, sums, tokens);
  constexpr int kkt_bytes = FF_CS * FF_DK * 2 + FF_CS * FF_CS * 4 + 3 * (3 * 16 * 20 * 4);
  gdn64_kkt<<<chunks * kKeyHeads, 128, kkt_bytes, stream>>>(
      a, k, beta, chunks, tokens, parallel);
  if (coeff) {
    auto* r = static_cast<B16*>(coeff);
    auto* m = r + int64_t(tokens) * kHeads * FF_DK;
    auto* decay = m + int64_t(tokens) * kHeads * FF_CS;
    constexpr int groups = 2;
    gdn_folded_grouped_kernel_gen<groups, kHeads, kKeyHeads>
        <<<chunks * (kHeads / groups), 128 * groups, 0, stream>>>(
            q, k, a, beta, sums, r, nullptr, nullptr, chunks, tokens, scale, kHeads, kKeyHeads);
    gdn64_folded_fwd<<<kHeads, FF_WG, FoldedForwardSmemLayout<1>::TOTAL, stream>>>(
        o, q, k, v, r, reinterpret_cast<const float*>(m),
        reinterpret_cast<const float*>(decay), h0, ht, tokens, scale);
  } else {
    constexpr int bytes = FfSmemLayout<1, FF_DV, true>::TOTAL;
    auto run = [&]<bool FullTiles>() {
      gdn64_fused_fwd<FullTiles><<<dim3(1, kHeads), FF_WG, bytes, stream>>>(
          o, q, k, v, a, beta, sums, h0, ht, tokens, scale);
    };
    if (tokens % FF_CS == 0) run.template operator()<true>();
    else run.template operator()<false>();
  }
  gdn64_repair<<<kHeads * 4, 128, 0, stream>>>(
      q, k, v, g, beta, h0, o, ht, parallel, chunks, tokens, scale);
}
