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
template <bool FullTiles>
__global__ void gdn64_gate_scan(const float* g, float* sums, int tokens, int* parallel) {
  if (blockIdx.x == 0 && threadIdx.x < kKeyHeads) parallel[threadIdx.x] = 0;
  const int start = blockIdx.x * FF_CS;
  // Load ahead of the dependent FP32 additions. Preserve sequential rounding.
  float rows[FF_CS];
#pragma unroll
  for (int i = 0; i < FF_CS; ++i) {
    const int64_t idx = int64_t(start + i) * kHeads + threadIdx.x;
    rows[i] = FullTiles || start + i < tokens ? g[idx] : 0.0f;
  }
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < FF_CS; ++i) {
    if (FullTiles || start + i < tokens) {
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

template <bool FullTiles>
__global__ __launch_bounds__(128, 6) void gdn64_kkt(B16* a, const B16* k, const float* beta,
                                                    int chunks, int tokens, int* parallel) {
#if defined(FLASHQLA_ARCH_150)
  folded_kkt_body<4, FullTiles>(a, k, beta, nullptr, nullptr, chunks, tokens, kHeads, kKeyHeads,
                                parallel);
#endif
}

// For the two preparation warps, pad each 64-channel row to a 72-element
// pitch. AIU also zero-fills missing rows in the final tile.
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
  // Place Ag and Pg side by side in each 128-byte row for one AIU copy.
  // The B16 swizzled loads below treat a pair of halfwords as one FP32.
  float agpg[16][32];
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

// Widen the two BF16 bit patterns without rounding or scalar conversions.
__device__ __forceinline__ float2 repair_unpack(uint32_t x) {
  return make_float2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
}

__device__ __forceinline__ float2 repair_pair(const B16* src) {
  return repair_unpack(*reinterpret_cast<const uint32_t*>(src));
}
#endif

// Build a shared Gram and causal QK tile, then solve four independent
// diagonal systems. Each half-warp forms both Ag and Pg for one value
// head so they can use the same running product of decay factors.
__global__ __launch_bounds__(64, 12) void gdn64_repair_prepare(
    const B16* q, const B16* k, const float* g, const float* beta, const int* flags, int tokens,
    int tiles, RepairTile* work, DecayTile* decays, int decay_stride) {
#if defined(FLASHQLA_ARCH_150)
  // Schedule consecutive tiles of the same key together so active CTAs
  // are not interspersed with CTAs that immediately exit.
  bool repair;
  const int kh = d64_key_for_slot(blockIdx.y, flags, repair);
  if (!repair) return;
  const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
  const int vh = tx / 16;
  const int head = kh * 4 + vh;
  const int m = lane / 4, n = 2 * (lane % 4);
  __shared__ float gram[16][16], qk[16][16], gates[4][16], bets[4][16];
  __shared__ __align__(16) B16 raw[2][16 * 72];
  work += int64_t(head) * tiles;
  decays += int64_t(head) * tiles * decay_stride;
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int t = tile * 16;
    auto* dst = work + tile;
    auto* gates_out = decays + tile;
    const int rows = min(16, tokens - t);
    const int64_t base = (int64_t(t) * kKeyHeads + kh) * 64;
    if (tx == 0) repair_load(raw[0], k + base, rows, kKeyHeads * 64 * 2);
    if (tx == 32) repair_load(raw[1], q + base, rows, kKeyHeads * 64 * 2);
    ff_aiu_commit();
    {
      const int r = tx / 4, h = tx % 4;
      const int64_t offset = int64_t(t + r) * kHeads + 4 * kh + h;
      gates[h][r] = r < rows ? expf(g[offset]) : 1.f;
      bets[h][r] = r < rows ? beta[offset] : 0.f;
    }
    ff_aiu_wait_group<0>();
    __syncthreads();
    {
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
    // Each 8-column group stores even columns followed by odd columns.
    // A single matrix load then gives the lane its adjacent FP32 pair
    // for both rows without changing the MMA reduction order.
    const int packed_col = (c & 8) + (c & 7) / 2 + 4 * (c % 2);
    // Solve (I + diag(beta) tril(K K^T, -1)) X = diag(beta).
    // A causal row i, column c is gated by prod(exp(g[c+1:i+1])).
    // Form products directly, without ratios that can divide by zero.
    float decay = 1.f, pre = 1.f;
    // Compile-time row indices keep partial sums in registers. Apply
    // each solved value to the remaining rows in the original FMA order.
    float sums[16] = {};
    cute::for_each(cute::make_seq<16>{}, [&](auto I) {
      constexpr int i = decltype(I)::value;
      if (i > c) decay *= gates[vh][i];
      if (i <= c) pre *= gates[vh][i];
      dst->agpg[i][16 + packed_col] = i < c ? 0.f : qk[i][c] * decay;
      const float value = i == c ? bets[vh][i] : (i < c ? 0.f : -bets[vh][i] * sums[i]);
      CUTE_UNROLL
      for (int j = i + 1; j < 16; ++j) sums[j] = fmaf(gram[j][i], value, sums[j]);
      dst->agpg[i][packed_col] = value * decay;
    });
    gates_out->suffix[c] = decay;
    gates_out->prefix[c] = pre;
    __syncthreads();
  }
#endif
}

#if defined(FLASHQLA_ARCH_150)
// Two adjacent tiles can share an AIU issue and one barrier. The
// recurrence still advances by 16 rows and uses K in both orientations.
template <int Batch>
__device__ __forceinline__ void repair_stage(B16* dst, const B16* src, int stride, int rows) {
  using Copy = flashqla::PpuAiuLoad<Batch * 16 * 64 * 16, typename fq::ElementTraits<B16>::CuteType,
                                    false, Batch * 16, 64, true>;
  cute::AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t*>(src), rows, 64, stride);
  auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  Copy::copy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)),
             reinterpret_cast<const void*>(src), desc, 0, 0);
}

// V uses the transposed layout without the A/B fragment swap.
template <bool Transpose, bool Swap = true>
__device__ __forceinline__ void repair_read(uint32_t (&out)[4], const B16* p, int d) {
  using Load = cute::PPU0015_TSM_LD_SWZL<typename fq::ElementTraits<B16>::CuteType, 16, 64, Swap,
                                         Transpose, 1>;
  // The TC02 atom takes a shared address in 16-byte units. Each
  // horizontal fragment advances by 16 BF16 values, i.e. two units.
  const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(p)) / 16;
  cute::PPU0015_TSM_LD_SWZL_IMPL<typename fq::ElementTraits<B16>::CuteType, Transpose>{}(
      reinterpret_cast<int*>(out), base + 2 * d, Load::lbo, Load::sbo, Load::swzl_mode);
}
#endif

template <int Batch>
struct alignas(16) RepairSmem {
  static constexpr int Slots = 2 * Batch;
  B16 sq2[Slots][16 * 64], sk2[Slots][16 * 64], sv2[Slots][16 * 64], so[Slots][16 * 72];
  RepairTile sf[Slots];
  DecayTile sg[Slots];
};

template <int Batch>
__device__ __forceinline__ void repair_head(const B16* q, const B16* k, const B16* v,
                                            const float* h0, B16* o, float* ht, int tokens,
                                            int tiles, float scale, const RepairTile* work,
                                            const DecayTile* decays, int decay_stride, int head) {
#if defined(FLASHQLA_ARCH_150)
  const int kh = head / 4;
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
  static_assert(Batch == 1 || Batch == 2);
  constexpr int Slots = RepairSmem<Batch>::Slots;
  constexpr int STR = 72;
  const int tid = threadIdx.x;
  extern __shared__ char smem[];
  auto& [sq2, sk2, sv2, so, sf, sg] = *reinterpret_cast<RepairSmem<Batch>*>(smem);
  auto issue = [&](int tile) {
    const int slot = tile % Slots;
    const int64_t idx = (int64_t(tile) * 16 * kKeyHeads + kh) * 64;
    const int64_t vi = (int64_t(tile) * 16 * kHeads + head) * 64;
    const int rows = Batch == 2 ? 32 : min(16, tokens - 16 * tile);
    // Keep descriptor setup and issue on one warp. The other three
    // can advance to the current batch while these copies are in flight.
    if (tid == 0) {
      repair_stage<Batch>(sq2[slot], q + idx, kKeyHeads * 64, rows);
      repair_stage<Batch>(sk2[slot], k + idx, kKeyHeads * 64, rows);
      repair_stage<Batch>(sv2[slot], v + vi, kHeads * 64, rows);
      // AIU copies the FP32 payloads as 128-byte rows.
      repair_stage<Batch>(reinterpret_cast<B16*>(&sf[slot]),
                          reinterpret_cast<const B16*>(work + int64_t(head) * tiles + tile), 64,
                          16 * Batch);
      ff_aiu_load_2d_b16(&sg[slot], decays + int64_t(head) * tiles * decay_stride + tile, 64, Batch,
                         128);
    }
    ff_aiu_commit();
  };
  issue(0);
  const int vr = tid / 8, vc = tid % 8 * 8;
  auto drain = [&](int first) {
    CUTE_UNROLL
    for (int i = 0; i < Batch; ++i) {
      const int tile = first + i;
      const int token = tile * 16 + vr;
      if (Batch == 2 || token < tokens) {
        const int64_t vi = (int64_t(token) * kHeads + head) * 64 + vc;
        *reinterpret_cast<uint4*>(o + vi) =
            *reinterpret_cast<const uint4*>(so[tile % Slots] + vr * STR + vc);
      }
    }
  };
  // The folded dispatch has complete 32-row batches. A partial last
  // tile can occur only in the single-tile, bounded-window path.
  for (int first = 0; first < tiles; first += Batch) {
    ff_aiu_wait_group<0>();
    __syncthreads();
    if (first + Batch < tiles) issue(first + Batch);
    // The input barrier also publishes the preceding batch of outputs.
    if (first) drain(first - Batch);
    CUTE_UNROLL
    for (int i = 0; i < Batch; ++i) {
      const int slot = (first + i) % Slots;
      const B16* f = reinterpret_cast<const B16*>(&sf[slot]);
      const auto& gates = sg[slot];
      auto* sq = sq2[slot];
      auto* sk = sk2[slot];
      auto* sv = sv2[slot];
      // Project the incoming FP32 state onto the keys and queries.
      uint32_t vrg[4];
      repair_read<true, false>(vrg, sv, dv / 16);
      const float2 p0 = *reinterpret_cast<const float2*>(gates.prefix + pair);
      const float2 p1 = *reinterpret_cast<const float2*>(gates.prefix + pair + 8);
      RepairFragment u{}, y{};
      CUTE_UNROLL
      for (int d = 0; d < 4; ++d) {
        uint32_t ka[4], qa[4];
        repair_read<false>(ka, sk, d);
        repair_read<false>(qa, sq, d);
        CUTE_UNROLL
        for (int j = 0; j < 2; ++j) {
          auto kl = repair_unpack(ka[j]), ku = repair_unpack(ka[j + 2]);
          auto ql = repair_unpack(qa[j]), qu = repair_unpack(qa[j + 2]);
          repair_mma(u, h[d].x + 4 * j, kl.x, kl.y, ku.x, ku.y);
          repair_mma(y, h[d].x + 4 * j, ql.x, ql.y, qu.x, qu.y);
        }
      }
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        const float2 p = i < 4 ? p0 : p1;
        const float prefix = i % 2 ? p.y : p.x;
        const float2 values = repair_unpack(vrg[i / 2]);
        u.x[i] = (i % 2 ? values.y : values.x) - u.x[i] * prefix;
        y.x[i] *= prefix;
      }
      // W^T = (V^T - H^T K^T diag(prefix)) Ag^T. Reuse W for both
      // the causal output and the K^T diag(suffix) W state update.
      RepairFragment w{};
      CUTE_UNROLL
      for (int j = 0; j < 2; ++j) {
        uint32_t a[4];
        repair_read<false>(a, f, j);
        repair_mma(w, u.x + 4 * j, __uint_as_float(a[0]), __uint_as_float(a[1]),
                   __uint_as_float(a[2]), __uint_as_float(a[3]));
      }
      CUTE_UNROLL
      for (int j = 0; j < 2; ++j) {
        uint32_t p[4];
        repair_read<false>(p, f, 2 + j);
        repair_mma(y, w.x + 4 * j, __uint_as_float(p[0]), __uint_as_float(p[1]),
                   __uint_as_float(p[2]), __uint_as_float(p[3]));
      }
      const float2 lo = *reinterpret_cast<const float2*>(gates.suffix + pair);
      const float2 hi = *reinterpret_cast<const float2*>(gates.suffix + pair + 8);
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        const float2 s = i < 4 ? lo : hi;
        w.x[i] *= i % 2 ? s.y : s.x;
      }
      // Interleave the four independent updates. Complete both K=8 steps
      // before folding in the incoming state with a single FP32 FMA.
      RepairFragment updates[4]{};
      uint32_t ktr[4][4];
      CUTE_UNROLL
      for (int d = 0; d < 4; ++d) repair_read<true>(ktr[d], sk, d);
      CUTE_UNROLL
      for (int j = 0; j < 2; ++j) {
        CUTE_UNROLL
        for (int d = 0; d < 4; ++d) {
          const auto lower = repair_unpack(ktr[d][j]), upper = repair_unpack(ktr[d][j + 2]);
          repair_mma(updates[d], w.x + j * 4, lower.x, lower.y, upper.x, upper.y);
        }
      }
      CUTE_UNROLL
      for (int d = 0; d < 4; d++) {
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) h[d].x[i] = fmaf(h[d].x[i], gates.prefix[15], updates[d].x[i]);
      }
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        const int tok = pair + i % 2 + 8 * (i / 4), vv = dv + row + 8 * ((i / 2) % 2);
        so[slot][tok * STR + vv] = fq::float_to_element<B16>(y.x[i] * scale);
      }
    }
  }
  __syncthreads();
  drain(tiles - Batch);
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
  repair_head<1>(q, k, v, h0, o, ht, tokens, tiles, scale, work,
                 reinterpret_cast<const DecayTile*>(work + int64_t(kHeads) * tiles), 1, blockIdx.x);
#endif
}

__global__ __launch_bounds__(128, 4) void gdn64_folded_fwd(B16* o, const B16* q, const B16* k,
                                                           const B16* v, const B16* a,
                                                           const float* beta, const float* g,
                                                           const float* h0, float* ht_out,
                                                           int num_tokens, float scale,
                                                           const int* parallel) {
#if defined(FLASHQLA_ARCH_150)
  // Preserve the four V heads of each key when reordering the grid.
  bool repair;
  const int kh = d64_key_for_slot(blockIdx.x / 4, parallel, repair, true);
  const int folded_head = 4 * kh + blockIdx.x % 4;
  if (repair) {
    repair_head<2>(q, k, v, h0, o, ht_out, num_tokens, num_tokens / 16, scale,
                   reinterpret_cast<const RepairTile*>(a), reinterpret_cast<const DecayTile*>(beta),
                   kDecayStride, folded_head);
    return;
  }
  using Element = B16;
  constexpr int H_TPL = kHeads, Hg_TPL = kKeyHeads, NGRP = 1, DVH_TPL = FF_DV;
  constexpr bool AUX_P_TPL = false, STATE_BF16 = false;
  constexpr bool FF_PREPARE_MODE = false, compute_mt = false;
  constexpr int prepare_task = 0, folded_sequence = 0, batch_size = 1, raw_batch_size = 1;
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
  auto prepare = [&]<bool FullTiles>() {
    gdn64_gate_scan<FullTiles><<<chunks, kHeads, 0, stream>>>(g, sums, tokens, parallel);
    constexpr int kkt_bytes = FF_CS * FF_DK * 2 + FF_CS * FF_CS * 4 + 3 * (3 * 16 * 20 * 4);
    gdn64_kkt<FullTiles>
        <<<chunks * kKeyHeads, 128, kkt_bytes, stream>>>(a, k, beta, chunks, tokens, parallel);
  };
  if (tokens % FF_CS == 0)
    prepare.template operator()<true>();
  else
    prepare.template operator()<false>();
  auto* work = static_cast<RepairTile*>(workspace);
  if (folded) {
    auto* r = static_cast<B16*>(workspace);
    auto* m = r + int64_t(tokens) * kHeads * FF_DK;
    auto* decay = m + int64_t(tokens) * kHeads * FF_CS;
    constexpr int groups = 2;
    gdn_folded_grouped_kernel_gen<groups, kHeads, kKeyHeads>
        <<<dim3(chunks * (kHeads / kKeyHeads / groups), kKeyHeads), 128 * groups, 0, stream>>>(
            q, k, a, beta, sums, r, parallel, nullptr, chunks, tokens, scale, kHeads, kKeyHeads);
    gdn64_repair_prepare<<<dim3(std::min(tokens / 16, 128), kKeyHeads), 64, 0, stream>>>(
        q, k, g, beta, parallel, tokens, tokens / 16, work, reinterpret_cast<DecayTile*>(m),
        kDecayStride);
    constexpr int shared_bytes =
        std::max<int>(sizeof(RepairSmem<2>), FoldedForwardSmemLayout<1>::TOTAL);
    gdn64_folded_fwd<<<kHeads, FF_WG, shared_bytes, stream>>>(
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
    gdn64_repair_prepare<<<dim3(groups, kKeyHeads), 64, 0, stream>>>(
        q + qk_offset, k + qk_offset, g + gate_offset, beta + gate_offset, parallel, count, tiles,
        work, reinterpret_cast<DecayTile*>(work + int64_t(kHeads) * tiles), 1);
    gdn64_repair_fp32<<<kHeads, 128, sizeof(RepairSmem<1>), stream>>>(
        q + qk_offset, k + qk_offset, v + v_offset, start == 0 ? h0 : ht, o + v_offset, ht,
        parallel, count, tiles, scale, work);
  }
}
