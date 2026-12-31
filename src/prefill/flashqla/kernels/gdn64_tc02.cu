// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Specialize the same CuTe register chain as the dense 128 path. One CTA
// owns a complete 64x64 state, with four warps owning 16 V columns each.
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

// A CTA scans 32 consecutive tokens across all heads, so each load/store
// instruction covers consecutive heads. The last tile never reads padding.
__global__ void gdn64_gate_scan(const float* g, float* sums, int tokens) {
  const int start = blockIdx.x * FF_CS;
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < FF_CS; ++i) {
    if (start + i < tokens) {
      const int64_t idx = int64_t(start + i) * kHeads + threadIdx.x;
      acc += g[idx];
      sums[idx] = acc;
    }
  }
}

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
#define FF_BODY_LEGACY_TC01
#include "fused_fwd_cute_body.inc"
#undef FF_BODY_LEGACY_TC01
#endif
}
}  // namespace flashqla_gdn64

void launch_gdn64_kkt(const void* k, const float* beta, void* a,
                      int num_tokens, hggcStream_t stream);

void launch_gdn64(const void* q, const void* k, const void* v,
                  const float* g, const float* beta, const float* h0,
                  float* sums, void* a, void* o, float* ht, int tokens,
                  float scale, hggcStream_t stream) {
  using namespace flashqla_gdn64;
  constexpr int bytes = FfSmemLayout<1, FF_DV, true>::TOTAL;
  gdn64_gate_scan<<<(tokens + FF_CS - 1) / FF_CS, kHeads, 0, stream>>>(g, sums, tokens);
  launch_gdn64_kkt(k, beta, a, tokens, stream);
  gdn64_fused_fwd<<<dim3(1, kHeads), FF_WG, bytes, stream>>>(
      static_cast<B16*>(o), static_cast<const B16*>(q), static_cast<const B16*>(k),
      static_cast<const B16*>(v), static_cast<const B16*>(a), beta, sums,
      h0, ht, tokens, scale);
}
