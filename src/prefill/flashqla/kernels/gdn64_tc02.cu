// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Specialize the same CuTe register chain as the dense 128 path. One CTA
// owns a complete 64x64 state, with four warps owning 16 V columns each.
#include <algorithm>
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
__global__ void gdn64_gate_scan(const float* g, float* sums, int tokens, int* parallel) {
  if (blockIdx.x == 0 && threadIdx.x < kKeyHeads) parallel[threadIdx.x] = 0;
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
__device__ __forceinline__ void ff_store_ag_pair(B16* dst, const B16* a, const float* beta, int row,
                                                 int col, int actual, float d0, float d1) {
  auto tile = fq::make_smem_swzA_cs32<FF_CS, FF_CS>(dst);
  const uint32_t pair = *reinterpret_cast<const uint32_t*>(a + row * FF_CS + col);
  const float2 b = *reinterpret_cast<const float2*>(beta + col);
  const float x =
      fq::element_to_float<B16>(fq::element_from_bits16<B16>(fq::get_b16_from_pack(pair, 0)));
  const float y =
      fq::element_to_float<B16>(fq::element_from_bits16<B16>(fq::get_b16_from_pack(pair, 1)));
  const B16 lo = fq::float_to_element<B16>(row < actual && row >= col ? x * d0 * b.x : 0.f);
  const B16 hi = fq::float_to_element<B16>(row < actual && row > col ? y * d1 * b.y : 0.f);
  *reinterpret_cast<uint32_t*>(&tile(row, col)) =
      fq::pack_b16x2_u32(fq::element_bits16<B16>(lo), fq::element_bits16<B16>(hi));
}

template <bool FullTiles>
__global__ void __launch_bounds__(FF_WG, 4)
    gdn64_fused_fwd(B16* __restrict__ o, const B16* __restrict__ q, const B16* __restrict__ k,
                    const B16* __restrict__ v, const B16* __restrict__ a,
                    const float* __restrict__ beta, const float* __restrict__ g,
                    const float* __restrict__ h0, float* __restrict__ ht_out, int num_tokens,
                    float scale, const int* parallel) {
#if defined(FLASHQLA_ARCH_150)
  if (parallel[blockIdx.y / 4]) return;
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

__global__ __launch_bounds__(128, 6) void gdn64_kkt(B16* a, const B16* k, const float* beta,
                                                    int chunks, int tokens, int* parallel) {
#if defined(FLASHQLA_ARCH_150)
  folded_kkt_body<4>(a, k, beta, nullptr, nullptr, chunks, tokens, kHeads, kKeyHeads, parallel);
#endif
}

// Use a 72-element shared pitch for both the row and transposed reads.
// The engine pads eight K channels and any missing rows with zero.
__device__ __forceinline__ void repair_load(B16* dst, const B16* src, int rows,
                                            int64_t stride_bytes) {
#if defined(FLASHQLA_ARCH_150)
  const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16"
      " [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n" ::"r"(addr),
      "l"(src), "r"(64), "r"(rows), "r"(1), "r"(72), "r"(16), "r"(1), "l"(stride_bytes),
      "l"(int64_t(0)), "r"(0), "r"(0), "r"(0), "r"(0)
      : "memory");
#endif
}

// D64 repair. Use FP32 TC02 throughout, including both triangular factors.
// Each warp keeps 16 rows of H^T (16 V columns x 64 K channels) resident.
struct alignas(16) RepairTile {
  float ag[16][16], pg[16][16];
};
struct alignas(16) DecayTile {
  float prefix[16], suffix[16];
};

// Each folded head has 128 B/row for R and 64 B/row for M. A marked
// head uses its R region for Ag and Pg, and the first eighth of its M
// region for the two decay vectors. Other heads never alias these writes.
constexpr int kDecayStride = 8;
static_assert(sizeof(RepairTile) == 16 * FF_DK * sizeof(B16));
static_assert(sizeof(DecayTile) * kDecayStride == 16 * FF_CS * sizeof(B16));
static_assert(sizeof(RepairTile) + sizeof(DecayTile) == 16 * 34 * sizeof(float));

struct RepairFragment {
  float x[8];
};

#if defined(FLASHQLA_ARCH_150)
// C stores adjacent column pairs. Feeding C back as A permutes the
// reduction order to 0,2,4,6,1,3,5,7. Supply B in that same order.
__device__ __forceinline__ void repair_mma(RepairFragment& dest, const float* a, float b0, float b1,
                                           float b2, float b3) {
  float* c = dest.x;
  cute::PPU0015_16x16x8_F32F32F32F32_TN::fma(
      c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], __float_as_uint(a[0]), __float_as_uint(a[2]),
      __float_as_uint(a[1]), __float_as_uint(a[3]), __float_as_uint(b0), __float_as_uint(b1),
      __float_as_uint(b2), __float_as_uint(b3), c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
}

__device__ __forceinline__ float2 repair_pair(const B16* src) {
  return PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(src));
}
#endif

// Build a shared Gram and causal QK tile, then solve four independent
// diagonal systems. Each warp owns one value head with its own beta and g.
__global__ __launch_bounds__(128, 6) void gdn64_repair_prepare(
    const B16* q, const B16* k, const float* g, const float* beta, const int* flags, int tokens,
    int tiles, RepairTile* work, DecayTile* decays, int decay_stride) {
#if defined(FLASHQLA_ARCH_150)
  const int kh = blockIdx.x % kKeyHeads;
  if (!flags[kh]) return;
  const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
  const int vh = (warp & 1) * 2 + lane / 16;
  const int head = kh * 4 + vh;
  const int m = lane / 4, n = 2 * (lane % 4);
  __shared__ float gram[16][16], qk[16][16], gates[4][16], bets[4][16];
  __shared__ __align__(16) B16 raw[2][16 * 72];
  work += int64_t(head) * tiles;
  decays += int64_t(head) * tiles * decay_stride;
  for (int tile = blockIdx.x / kKeyHeads; tile < tiles; tile += gridDim.x / kKeyHeads) {
    const int t = tile * 16;
    auto* dst = work + tile;
    auto* gates_out = decays + tile;
    const int rows = min(16, tokens - t);
    const int64_t base = (int64_t(t) * kKeyHeads + kh) * 64;
    if (tx == 0) repair_load(raw[0], k + base, rows, kKeyHeads * 64 * 2);
    if (tx == 32) repair_load(raw[1], q + base, rows, kKeyHeads * 64 * 2);
    ff_aiu_commit();
    if (tx < 64) {
      const int r = tx / 4, h = tx % 4;
      const int64_t offset = int64_t(t + r) * kHeads + 4 * kh + h;
      gates[h][r] = r < rows ? expf(g[offset]) : 1.f;
      bets[h][r] = r < rows ? beta[offset] : 0.f;
    }
    ff_aiu_wait_group<0>();
    __syncthreads();
    if (warp < 2) {
      RepairFragment acc{};
      const auto* a = raw[warp] + m * 72 + n;
      const auto* b = raw[0] + m * 72 + n;
      CUTE_UNROLL
      for (int i = 0; i < 64; i += 8) {
        const float2 x = repair_pair(a + i), y = repair_pair(a + i + 8 * 72);
        const float2 u = repair_pair(b + i), v = repair_pair(b + i + 8 * 72);
        const float lhs[4] = {x.x, x.y, y.x, y.y};
        repair_mma(acc, lhs, u.x, u.y, v.x, v.y);
      }
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i)
        (warp ? qk : gram)[m + 8 * ((i / 2) % 2)][n + i % 2 + 8 * (i / 4)] = acc.x[i];
    }
    __syncthreads();
    const int c = lane % 16;
    // Solve (I + diag(beta) tril(K K^T, -1)) X = diag(beta).
    // A causal row i, column c is gated by prod(exp(g[c+1:i+1])).
    // Form products directly, without ratios that can divide by zero.
    float decay = 1.f, pre = 1.f;
    float col[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
      const float gate = gates[vh][i];
      if (i <= c) pre *= gate;
      if (i > c) decay *= gate;
      if (warp < 2) {
        float dot = 0.f;
        CUTE_UNROLL
        for (int j = 0; j < i; ++j) dot += gram[i][j] * col[j];
        col[i] = i == c ? bets[vh][i] : (i < c ? 0.f : -bets[vh][i] * dot);
        dst->ag[i][c] = col[i] * decay;
      } else {
        dst->pg[i][c] = i < c ? 0.f : qk[i][c] * decay;
      }
    }
    if (warp < 2) {
      gates_out->suffix[c] = decay;
    } else {
      gates_out->prefix[c] = pre;
    }
    __syncthreads();
  }
#endif
}

struct alignas(16) RepairSmem {
  B16 sq2[2][16 * 72], sk2[2][16 * 72], sv2[2][16 * 72], so[2][16 * 72];
  RepairTile sf[2];
  DecayTile sg[2];
};

__device__ __forceinline__ void repair_head(const B16* q, const B16* k, const B16* v,
                                            const float* h0, B16* o, float* ht, int tokens,
                                            int tiles, float scale, const RepairTile* work,
                                            const DecayTile* decays, int decay_stride) {
#if defined(FLASHQLA_ARCH_150)
  const int head = blockIdx.x, kh = head / 4;
  const int lane = threadIdx.x % 32;
  const int row = lane / 4, pair = 2 * (lane % 4);
  const int dv = 16 * (threadIdx.x / 32);
  RepairFragment h[4];
  CUTE_UNROLL
  for (int d = 0; d < 4; ++d) {
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      const int kv = 16 * d + pair + i % 2 + 8 * (i / 4), vv = dv + row + 8 * ((i / 2) % 2);
      h[d].x[i] = h0 ? h0[(head * 64 + kv) * 64 + vv] : 0.f;
    }
  }
  constexpr int STR = 72;
  const int tid = threadIdx.x;
  extern __shared__ char smem[];
  auto& [sq2, sk2, sv2, so, sf, sg] = *reinterpret_cast<RepairSmem*>(smem);
  auto issue = [&](int tile) {
    const int slot = tile & 1;
    const int64_t idx = (int64_t(tile) * 16 * kKeyHeads + kh) * 64;
    const int64_t vi = (int64_t(tile) * 16 * kHeads + head) * 64;
    const int rows = min(16, tokens - 16 * tile);
    if (tid == 0) repair_load(sq2[slot], q + idx, rows, kKeyHeads * 64 * 2);
    if (tid == 32) repair_load(sk2[slot], k + idx, rows, kKeyHeads * 64 * 2);
    if (tid == 64) repair_load(sv2[slot], v + vi, rows, kHeads * 64 * 2);
    // AIU copies the FP32 payloads as 128-byte rows.
    if (tid == 96) {
      ff_aiu_load_2d_b16(&sf[slot], work + int64_t(head) * tiles + tile, 64, 16, 128);
      ff_aiu_load_2d_b16(&sg[slot], decays + int64_t(head) * tiles * decay_stride + tile, 64, 1,
                         128);
    }
    ff_aiu_commit();
  };
  issue(0);
  const int vr = tid / 8, vc = tid % 8 * 8;
  for (int tile = 0; tile < tiles; ++tile) {
    const int t = 16 * tile;
    const auto& f = sf[tile & 1];
    const auto& gates = sg[tile & 1];
    auto* sq = sq2[tile & 1];
    auto* sk = sk2[tile & 1];
    auto* sv = sv2[tile & 1];
    const int64_t off = row * STR + pair;
    const int64_t vi = (int64_t(t + vr) * kHeads + head) * 64 + vc;
    ff_aiu_wait_group<0>();
    __syncthreads();
    if (tile + 1 < tiles) issue(tile + 1);
    // The input barrier also makes the preceding output tile visible.
    // Drain it now, before this slot is reused in the next iteration.
    if (tile != 0) {
      *reinterpret_cast<uint4*>(o + (vi - 16 * kHeads * 64)) =
          *reinterpret_cast<const uint4*>(so[(tile - 1) & 1] + vr * STR + vc);
    }
    // Project the incoming FP32 state onto the keys and queries.
    RepairFragment u{}, y{};
    CUTE_UNROLL
    for (int j = 0; j < 8; ++j) {
      const float2 kl = repair_pair(sk + off + 8 * j), ku = repair_pair(sk + off + 8 * j + 8 * STR);
      const float2 ql = repair_pair(sq + off + 8 * j), qu = repair_pair(sq + off + 8 * j + 8 * STR);
      repair_mma(u, h[j / 2].x + 4 * (j % 2), kl.x, kl.y, ku.x, ku.y);
      repair_mma(y, h[j / 2].x + 4 * (j % 2), ql.x, ql.y, qu.x, qu.y);
    }
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      const int tok = pair + i % 2 + 8 * (i / 4), vv = dv + row + 8 * ((i / 2) % 2);
      u.x[i] = fq::element_to_float<B16>(sv[tok * STR + vv]) - u.x[i] * gates.prefix[tok];
      y.x[i] *= gates.prefix[tok];
    }
    // W^T = (V^T - H^T K^T diag(prefix)) Ag^T. Reuse W for both
    // the causal output and the K^T diag(suffix) W state update.
    RepairFragment w{};
    CUTE_UNROLL
    for (int j = 0; j < 16; j += 8) {
      const int b = pair + j;
      repair_mma(w, u.x + j / 2, f.ag[row][b], f.ag[row][b + 1], f.ag[row + 8][b],
                 f.ag[row + 8][b + 1]);
    }
    CUTE_UNROLL
    for (int j = 0; j < 16; j += 8) {
      const int b = pair + j;
      repair_mma(y, w.x + j / 2, f.pg[row][b], f.pg[row][b + 1], f.pg[row + 8][b],
                 f.pg[row + 8][b + 1]);
    }
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      const int tok = pair + i % 2 + 8 * (i / 4), vv = dv + row + 8 * ((i / 2) % 2);
      so[tile & 1][tok * STR + vv] = fq::float_to_element<B16>(y.x[i] * scale);
      w.x[i] *= gates.suffix[tok];
    }
    CUTE_UNROLL
    for (int d = 0; d < 4; ++d) {
      // Keep the long-lived state out of the MMA accumulator. With
      // repeated keys and unit decay, rounding H on both K steps of
      // every tile introduces a systematic drift. Merge the tile once.
      RepairFragment update{};
      CUTE_UNROLL
      for (int j = 0; j < 16; j += 8) {
        const auto* b = sk + (pair + j) * STR + d * 16 + row;
        repair_mma(update, w.x + j / 2, fq::element_to_float<B16>(b[0]),
                   fq::element_to_float<B16>(b[STR]), fq::element_to_float<B16>(b[8]),
                   fq::element_to_float<B16>(b[STR + 8]));
      }
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) h[d].x[i] = fmaf(h[d].x[i], gates.prefix[15], update.x[i]);
    }
  }
  __syncthreads();
  if ((tiles - 1) * 16 + vr < tokens) {
    const int64_t vi = (int64_t((tiles - 1) * 16 + vr) * kHeads + head) * 64 + vc;
    *reinterpret_cast<uint4*>(o + vi) =
        *reinterpret_cast<const uint4*>(so[(tiles - 1) & 1] + vr * STR + vc);
  }
  if (ht) {
    CUTE_UNROLL
    for (int d = 0; d < 4; ++d) {
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        const int kv = 16 * d + pair + i % 2 + 8 * (i / 4), vv = dv + row + 8 * ((i / 2) % 2);
        ht[(head * 64 + kv) * 64 + vv] = h[d].x[i];
      }
    }
  }
#endif
}

__global__ __launch_bounds__(128, 2) void gdn64_repair_fp32(const B16* q, const B16* k,
                                                            const B16* v, const float* h0, B16* o,
                                                            float* ht, const int* flags, int tokens,
                                                            int tiles, float scale,
                                                            const RepairTile* work) {
#if defined(FLASHQLA_ARCH_150)
  const int kh = blockIdx.x / 4;
  if (!flags[kh]) return;
  repair_head(q, k, v, h0, o, ht, tokens, tiles, scale, work,
              reinterpret_cast<const DecayTile*>(work + int64_t(kHeads) * tiles), 1);
#endif
}

__global__ __launch_bounds__(128, 4) void gdn64_folded_fwd(B16* o, const B16* q, const B16* k,
                                                           const B16* v, const B16* a,
                                                           const float* beta, const float* g,
                                                           const float* h0, float* ht_out,
                                                           int num_tokens, float scale,
                                                           const int* parallel) {
#if defined(FLASHQLA_ARCH_150)
  // Select one path per CTA so FP32 and regular heads can run together.
  if (parallel[blockIdx.x / 4]) {
    static_assert(sizeof(RepairSmem) <= FoldedForwardSmemLayout<1>::TOTAL);
    repair_head(q, k, v, h0, o, ht_out, num_tokens, num_tokens / 16, scale,
                reinterpret_cast<const RepairTile*>(a), reinterpret_cast<const DecayTile*>(beta),
                kDecayStride);
    return;
  }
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

}  // namespace flashqla_gdn64

void launch_gdn64(const void* q_ptr, const void* k_ptr, const void* v_ptr, const float* g,
                  const float* beta, const float* h0, float* sums, void* a_ptr, void* o_ptr,
                  float* ht, int tokens, float scale, int* parallel, void* workspace, bool folded,
                  int window, hggcStream_t stream) {
  using namespace flashqla_gdn64;
  const auto* q = static_cast<const B16*>(q_ptr);
  const auto* k = static_cast<const B16*>(k_ptr);
  const auto* v = static_cast<const B16*>(v_ptr);
  auto* a = static_cast<B16*>(a_ptr);
  auto* o = static_cast<B16*>(o_ptr);
  const int chunks = (tokens + FF_CS - 1) / FF_CS;
  gdn64_gate_scan<<<chunks, kHeads, 0, stream>>>(g, sums, tokens, parallel);
  constexpr int kkt_bytes = FF_CS * FF_DK * 2 + FF_CS * FF_CS * 4 + 3 * (3 * 16 * 20 * 4);
  gdn64_kkt<<<chunks * kKeyHeads, 128, kkt_bytes, stream>>>(a, k, beta, chunks, tokens, parallel);
  auto* work = static_cast<RepairTile*>(workspace);
  if (folded) {
    auto* r = static_cast<B16*>(workspace);
    auto* m = r + int64_t(tokens) * kHeads * FF_DK;
    auto* decay = m + int64_t(tokens) * kHeads * FF_CS;
    constexpr int groups = 2;
    gdn_folded_grouped_kernel_gen<groups, kHeads, kKeyHeads>
        <<<chunks*(kHeads / groups), 128 * groups, 0, stream>>>(
            q, k, a, beta, sums, r, parallel, nullptr, chunks, tokens, scale, kHeads, kKeyHeads);
    gdn64_repair_prepare<<<kKeyHeads * std::min(tokens / 16, 128), 128, 0, stream>>>(
        q, k, g, beta, parallel, tokens, tokens / 16, work, reinterpret_cast<DecayTile*>(m),
        kDecayStride);
    gdn64_folded_fwd<<<kHeads, FF_WG, FoldedForwardSmemLayout<1>::TOTAL, stream>>>(
        o, q, k, v, r, reinterpret_cast<const float*>(m), reinterpret_cast<const float*>(decay), h0,
        ht, tokens, scale, parallel);
    return;
  } else {
    constexpr int bytes = FfSmemLayout<1, FF_DV, true>::TOTAL;
    auto run = [&]<bool FullTiles>() {
      gdn64_fused_fwd<FullTiles><<<dim3(1, kHeads), FF_WG, bytes, stream>>>(
          o, q, k, v, a, beta, sums, h0, ht, tokens, scale, parallel);
    };
    if (tokens % FF_CS == 0)
      run.template operator()<true>();
    else
      run.template operator()<false>();
  }
  // Only marked heads reach these kernels. The regular outputs are final
  // for every other head, including when both paths share a launch.
  // The non-folded scratch stores dense matrices followed by dense gates.
  // For later windows each CTA reads back only its own head of ht.
  for (int64_t start = 0; start < tokens; start += window) {
    const int count = std::min(window, tokens - int(start));
    const int tiles = (count + 15) / 16;
    const int64_t qk_offset = start * kKeyHeads * FF_DK;
    const int64_t gate_offset = start * kHeads;
    const int64_t v_offset = gate_offset * FF_DV;
    const int groups = std::min(tiles, 64);
    gdn64_repair_prepare<<<kKeyHeads * groups, 128, 0, stream>>>(
        q + qk_offset, k + qk_offset, g + gate_offset, beta + gate_offset, parallel, count, tiles,
        work, reinterpret_cast<DecayTile*>(work + int64_t(kHeads) * tiles), 1);
    gdn64_repair_fp32<<<kHeads, 128, sizeof(RepairSmem), stream>>>(
        q + qk_offset, k + qk_offset, v + v_offset, start == 0 ? h0 : ht, o + v_offset, ht,
        parallel, count, tiles, scale, work);
  }
}
