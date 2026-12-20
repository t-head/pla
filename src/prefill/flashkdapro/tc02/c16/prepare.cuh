// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// Copyright (c) 2026 MoonshotAI
// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Adapted from FlashKDA.

#include "pla_sdk_builtins.h"
#include "prefill/flashkdapro/common/launch_api.h"
#include "prefill/flashkdapro/common/conditioned_api.h"
#include "conditioned_repair.cuh"
#include <type_traits>
#include "flashkda_ppu_util.cuh"
#include "flashkda_f16acc.cuh"
#define ACOMPUTE_VERSION 10500
#include "prefill/flashkdapro/common/tc02/memory.cuh"

namespace pla_c16_bf16_prepare {
// Independent precision tasks share the prepare launch. Each CTA owns
// disjoint value rows and prepares its own finite token window locally.
inline constexpr int RepairValues = 1;
template <int Threads> inline constexpr int RepairJobs =
    (128 + RepairValues * (Threads / 32) - 1) / (RepairValues * (Threads / 32));

using namespace flashkda_paired;
using namespace flashkda;
namespace fk = flashkda;

CUTE_DEVICE uint32_t pack_pair(float x, float y) {
    const auto packed = PLA_FLOATS2BF162_RN(x, y);
    return *reinterpret_cast<const uint32_t *>(&packed);
}

// Same linear 128-column b16 transfer and leader completion protocol used
// by the qualified CP merge. Tensor height clips tails; padz fills the rest.
CUTE_DEVICE void load_linear(BF16 *destination, BF16 const *source, int rows, int64_t stride) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    uint32_t address = uint32_t(__cvta_generic_to_shared(destination));
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16"
        " [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(address), "l"(source), "r"(128), "r"(rows), "r"(1),
           "r"(128), "r"(16), "r"(1), "l"(stride * int64_t(sizeof(BF16))), "l"(int64_t(0)),
           "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
#endif
}

// Normalize Q/K in their compact AIU layout. KD/QD replace the dead gate
// input; defer KI/KR publication until every compact Q/K reader has finished.
// After both Gram warps finish, KI becomes the inverse workspace.
template <int InputPitch> struct SharedStorage {
    struct Inputs {
        alignas(128) BF16 q[16 * InputPitch], k[16 * InputPitch], g[16 * InputPitch];
    };
    struct Factors {
        alignas(128) BF16 ki[16 * 136], kr[16 * 136], kd[16 * 136], qd[16 * 136];
    };
    struct Gram {
        alignas(128) float lower[16 * 20];
        alignas(128) BF16 mqk[16 * 24], inverse[16 * 24];
    };
    union { Inputs input; Factors factor; Gram gram; };
    alignas(128) float dt[128], gt[128], beta[32];
};
static_assert(offsetof(SharedStorage<128>::Gram, lower) == offsetof(SharedStorage<128>::Factors, ki));
static_assert(offsetof(SharedStorage<128>::Gram, inverse) + 16 * 24 * sizeof(BF16)
              <= offsetof(SharedStorage<128>::Factors, kr));

// A warp scans each chunk of live request lengths without a serial global
// prefix dependency. Tail lanes contribute zero and still join every shuffle.
__global__ void build_prefix(int32_t const *cu, int *prefix, int n,
                             int tokens, bool precision) {
    const int lane = threadIdx.x;
    int base = 0, count = 0;
    int* requests = prefix + n + 1;
    const int first = cu[0];
    if (lane == 0) prefix[0] = 0;
    for (int start = 0; start < n; start += 32) {
        const int seq = start + lane;
        const int bos = seq < n ? cu[seq] : 0;
        const int eos = seq < n ? cu[seq + 1] : 0;
        int tiles = seq < n ? (eos - bos + 15) / 16 : 0;
        CUTE_UNROLL
        for (int offset = 1; offset < 32; offset *= 2) {
            const int previous = __shfl_up_sync(0xffffffff, tiles, offset);
            if (lane >= offset) tiles += previous;
        }
        if (seq < n) prefix[seq + 1] = base + tiles;
        base += __shfl_sync(0xffffffff, tiles, 31);
        if (precision) {
            const bool direct = seq < n && eos > bos && eos - bos <= KDA_DIRECT_MAX_TOKENS
                && bos >= 0 && eos <= tokens && first == 0;
            const unsigned mask = __ballot_sync(0xffffffff, direct);
            const unsigned lower = lane == 0 ? 0u : (1u << lane) - 1;
            if (direct) requests[1 + count + __popc(mask & lower)] = seq;
            count += __popc(mask);
        }
    }
    if (precision && lane == 0) requests[0] = count;
}

// Halfwarps own independent inverse rows. Pivots above the largest live
// row are exact zero updates for finite L; keep only the needed solves.
template <int Threads, int Warp>
CUTE_DEVICE void solve_finite_rows(float (&inverse)[256 / Threads], float const *lower,
                                    int column, int lane) {
    constexpr int Rows = 256 / Threads, Step = Threads / 16;
    CUTE_UNROLL
    for (int pivot = 1 + 2 * Warp + (Rows - 1) * Step; pivot > 0; --pivot) {
        const float factor = lower[pivot * 20 + column];
        CUTE_UNROLL
        for (int r = Rows - 1; r >= 0; --r) {
            if (pivot <= 1 + 2 * Warp + r * Step) {
                const float x = __shfl_sync(0xffffffff, inverse[r], (lane & 16) + pivot);
                inverse[r] = fmaf(-factor, x, inverse[r]);
            }
        }
    }
}

// Two warps per four-row band. Keep one copy of each pivot in the
// instruction stream so later bands share the same descending suffix.
template <int High, int Low>
CUTE_DEVICE float solve_finite_band(float value, float const *lower, int column,
                                    int lane, int row) {
    CUTE_UNROLL
    for (int pivot = High; pivot >= Low; --pivot) {
        const float factor = lower[pivot * 20 + column];
        // Before the first update column 15 is still the identity column.
        const float x = pivot == 15 ? float(row == 15)
            : __shfl_sync(0xffffffff, value, (lane & 16) + pivot);
        value = fmaf(-factor, x, value);
    }
    return value;
}

#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
// All lanes agree on the set of candidate rows and vote before moving on.
CUTE_DEVICE bool nonzero_prefix_query(const BF16* q, int64_t stride, unsigned rows, int lane) {
    while (rows) {
        const BF16* query = q + int64_t(__ffs(rows) - 1) * stride;
        bool nonzero = false;
        CUTE_UNROLL
        for (int col = lane; col < 128; col += 32) nonzero |= float(query[col]) != 0.f;
        if (__any_sync(0xffffffff, nonzero)) return true;
        rows &= rows - 1;
    }
    return false;
}

CUTE_DEVICE bool near_unit_key_pair(float gram) {
    const float magnitude = fabsf(gram);
    return magnitude >= 0.875f && isfinite(magnitude);
}

// Keep repair for weakly decaying, coherent prefixes even if beta makes L
// small. Gram is the existing gate-weighted key product before beta. Require
// multiple near-unit adjacent pairs, so ordinary Conv4 keys stay eligible for
// the fast inverse. This screens a structural state-projection risk.
template <class Fragment>
CUTE_DEVICE bool coherent_prefix_projection(const Fragment& gram, const float* diagonal,
    const BF16* q, int64_t stride, int valid, float scale, int lane) {
    // The 3/4 test permits at most three misses in a 16-row tile, so at
    // least one of the first four adjacent pairs must pass. With four live
    // rows, all three of their pairs must pass. The MMA fragment places
    // rows 1 and 3 in slot 0 and rows 2 and 4 in slot 1 of these lanes.
    static_assert(frag_coord_mn(4, 0).m == 1 && frag_coord_mn(4, 0).n == 0
                  && frag_coord_mn(8, 1).m == 2 && frag_coord_mn(8, 1).n == 1
                  && frag_coord_mn(13, 0).m == 3 && frag_coord_mn(13, 0).n == 2
                  && frag_coord_mn(17, 1).m == 4 && frag_coord_mn(17, 1).n == 3);
    const bool first_pair = ((lane == 4 || lane == 13) && near_unit_key_pair(gram(0)))
        || ((lane == 8 || (lane == 17 && valid > 4)) && near_unit_key_pair(gram(1)));
    if (!__any_sync(0xffffffff, first_pair)) return false;

    const unsigned rows = __ballot_sync(0xffffffff,
        lane < valid && fabsf(diagonal[lane]) <= fabsf(scale) * 0x1p-8f);
    if (!rows) return false;

    // A lane owns at most one adjacent pair in each eight-row half.
    bool lower_pair = false, upper_pair = false;
    CUTE_UNROLL
    for (int j = 0; j < decltype(cute::size(gram))::value; ++j) {
        const FragCoord c = frag_coord_mn(lane, j);
        const bool adjacent = c.m == c.n + 1 && c.m < valid && near_unit_key_pair(gram(j));
        if ((j & 2) == 0) lower_pair |= adjacent;
        else upper_pair |= adjacent;
    }
    const int adjacent = __popc(__ballot_sync(0xffffffff, lower_pair))
        + __popc(__ballot_sync(0xffffffff, upper_pair));
    return adjacent * 4 >= 3 * (valid - 1) && nonzero_prefix_query(q, stride, rows, lane);
}
#endif

template <bool Preswizzle = false, bool ResolveConditions = false, int Threads = 128, bool Cooperative = false,
          bool HeadFirst = false, bool ProducerPrecision = false>
__global__ __launch_bounds__(Threads, 4) void prepare(BF16 const *q, BF16 const *k, BF16 const *g, BF16 const *beta,
                                                      float const *a_log, float const *dt_bias, float scale,
                                                      float gate_scale, int tokens, int heads, int n, int tiles,
                                                      int beta_stride, int64_t qs, int64_t ks, int32_t const *cu,
                                                      int const *prefix, BF16 *ws, BF16 *keys, int32_t *aggregate_flags,
                                                      int32_t *tile_flags, ConditionedArguments repair,
                                                      bool fp32_initial, bool repair_finite_inverse) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    // Explicit repair controls route to PLA. Keep the current tc02 defaults
    // here, including the opt-in policy for finite inverses and FP32 prefixes.
    constexpr bool repair_fp32_prefix = false;
    repair_finite_inverse = false;
    fp32_initial = true;
    aggregate_flags = nullptr;
    tile_flags = nullptr;
    using namespace cute;
    // Cooperative copies can scatter directly into the project's padded
    // factor pitch. Bulk AIU inputs retain their qualified compact layout.
    constexpr int InputPitch = Cooperative ? 136 : 128;
    static_assert(sizeof(SharedStorage<128>) == sizeof(SharedStorage<136>));
    __shared__ SharedStorage<InputPitch> sm;
    __shared__ int raw_repair, passive_repair;
    __shared__ uint8_t warp_inv_flags[8];
    static_assert(Threads == 128 || Threads == 256);
    // Every launcher uses exactly Threads in a one-dimensional block.
    // Expose the same power-of-two ranges as the upstream prepare kernel.
    int const tid = int(threadIdx.x) & (Threads - 1), lane = tid % 32;
    int const warp = cutlass::canonical_warp_idx_sync() & (Threads / 32 - 1);
    int const tile = HeadFirst ? blockIdx.y : blockIdx.x;
    int const head = HeadFirst ? blockIdx.x : blockIdx.y;
    if constexpr (ResolveConditions && ProducerPrecision) {
        if (tile >= tiles) {
            // Only these precision-only CTAs reuse local token storage. They
            // contain no asynchronous input/output pipeline or named barriers.
            const int* requests = prefix ? prefix + n + 1 : nullptr;
            const int count = (requests ? requests[0] : n) * RepairJobs<Threads>;
            const int stride = (HeadFirst ? int(gridDim.y) : int(gridDim.x)) - tiles;
            for (int task = tile - tiles; task < count; task += stride) {
                const int index = task / RepairJobs<Threads>;
                const int seq = requests ? requests[1 + index] : index;
                const int part = task % RepairJobs<Threads>;
                if (seq >= n) continue;
                const int bos = cu ? cu[seq] : seq * (tokens / n);
                const int eos = cu ? cu[seq + 1] : (seq + 1) * (tokens / n);
                if (!(eos > bos && eos - bos <= KDA_DIRECT_MAX_TOKENS
                      && bos >= 0 && eos <= tokens && (!cu || cu[0] == 0))) continue;
                static_assert(sizeof(sm) >= KDA_DIRECT_MAX_TOKENS * sizeof(conditioned::RepairToken));
                auto* cached = reinterpret_cast<conditioned::RepairToken*>(&sm);
                const float a_exp = expf(repair.a_log[head]);
                if (tid < 128)
                    for (int token = bos; token < eos; ++token)
                        conditioned::prepare_repair_token(repair, cached[token - bos],
                                                         token, head, tid, lane, a_exp);
                __syncthreads();
                const int first_value = (part * (Threads / 32) + warp) * RepairValues;
                if (first_value < 128)
                    conditioned::repair_cached_values<RepairValues>(
                        repair, seq, head, first_value, lane, cached);
                if (task + stride < count) __syncthreads();
            }
            return;
        }
    }
    // This launch completes before classification. A single CTA initializes
    // every request/head, including requests with no tiles on Graph replay.
    if (aggregate_flags && tile == 0 && head == 0)
        for (int64_t i = tid; i < int64_t(n) * heads; i += Threads) aggregate_flags[i] = 0;
    BF16 *slot = ws + (int64_t(head) * tiles + tile) * WS_SLOT_UNITS;
    auto *flag = reinterpret_cast<int32_t *>(slot + WS_OFF_CONDITION_U);
    int condition = 0;
    int seq = 0, tile_base = 0;
    // A single request owns every tile. Keep its live device bounds,
    // and let the existing valid-row check reject unused padding tiles.
    if (cu && n > 1) {
        if (prefix) {
            int hi = n;
            while (seq + 1 < hi) {
                int const mid = (seq + hi) / 2;
                if (prefix[mid] <= tile) seq = mid;
                else hi = mid;
            }
            tile_base = prefix[seq];
        } else {
            for (; seq < n; ++seq) {
                int const count = (cu[seq + 1] - cu[seq] + 15) / 16;
                if (tile < tile_base + count) break;
                tile_base += count;
            }
        }
    } else if (!cu) {
        int const per_seq = ((tokens / n) + 15) / 16;
        seq = tile / per_seq;
        tile_base = seq * per_seq;
    }
    if (seq >= n) {
        if (tid == 0) {
            *flag = 0;
            if (tile_flags) tile_flags[int64_t(head) * tiles + tile] = 0;
        }
        return;
    }
    int const bos = cu ? cu[seq] : seq * (tokens / n);
    int const eos = cu ? cu[seq + 1] : (seq + 1) * (tokens / n);
    int const row0 = bos + (tile - tile_base) * 16;
    int const valid = min(16, eos - row0);
    if (valid <= 0) {
        if (tid == 0) {
            *flag = 0;
            if (tile_flags) tile_flags[int64_t(head) * tiles + tile] = 0;
        }
        return;
    }
    if constexpr (ResolveConditions) {
        const bool direct = eos - bos <= KDA_DIRECT_MAX_TOKENS
            && bos >= 0 && eos <= tokens && (!cu || cu[0] == 0);
        if (direct) {
            if constexpr (!ProducerPrecision) {
                // Compact consumer tasks share these exact tokens, prepared
                // once per request rather than once per value CTA.
                static_assert(KDA_DIRECT_MAX_TOKENS * sizeof(conditioned::RepairToken)
                              <= WS_OFF_CONDITION_U * sizeof(BF16));
                auto* cached = reinterpret_cast<conditioned::RepairToken*>(slot);
                const float a_exp = expf(repair.a_log[head]);
                if (tid < 128)
                    for (int token = bos; token < eos; ++token)
                        conditioned::prepare_repair_token(repair, cached[token - bos],
                                                         token, head, tid, lane, a_exp);
            }
            if (tid == 0) {
                *flag = 1;
                if (tile_flags) tile_flags[int64_t(head) * tiles + tile] = 1;
            }
            return;
        }
    }
    if constexpr (Cooperative) {
        auto load = [&](auto full) {
            cp_async_tile<16, 128, InputPitch, Threads, decltype(full)::value>(
                sm.input.q, q + int64_t(row0) * qs + head * 128, qs, valid, tid);
            cp_async_tile<16, 128, InputPitch, Threads, decltype(full)::value>(
                sm.input.k, k + int64_t(row0) * ks + head * 128, ks, valid, tid);
            cp_async_tile<16, 128, InputPitch, Threads, decltype(full)::value>(
                sm.input.g, g + int64_t(row0) * heads * 128 + head * 128,
                int64_t(heads) * 128, valid, tid);
        };
        if (valid == 16) load(std::true_type{});
        else load(std::false_type{});
        cp_async_fence_all();
    } else if (tid == 0) {
        load_linear(sm.input.q, q + int64_t(row0) * qs + head * 128, valid, qs);
        load_linear(sm.input.k, k + int64_t(row0) * ks + head * 128, valid, ks);
        load_linear(sm.input.g, g + int64_t(row0) * heads * 128 + head * 128, valid, int64_t(heads) * 128);
        cp_async_fence_all();
    }
    if (tid < 128) sm.dt[tid] = dt_bias[head * 128 + tid];
    if (tid < 16) sm.beta[tid] = tid < valid
        ? fk::sigmoid_tanh_approx_f32(float(beta[int64_t(row0 + tid) * beta_stride + head])) : 0.f;
    float const a = expf(a_log[head]);
    // Only warp zero owns live beta rows. Vote while the sigmoid results
    // are available, but defer classification until all prefixes are known.
    bool frozen = false;
    if (warp == 0) {
        frozen = __any_sync(0xffffffff, lane < valid && sm.beta[lane] <= 0x1p-24f);
        const bool saturated = __any_sync(0xffffffff,
            lane < valid && lane < 16 && sm.beta[lane] == 1.f);
        const bool short_request = aggregate_flags && eos - bos <= KDA_DIRECT_MAX_TOKENS
            && bos >= 0 && eos <= tokens && (!cu || cu[0] == 0);
        condition = int(saturated || short_request) | (valid >= 2 ? 2 : 0);
    }
    if constexpr (ResolveConditions)
        if (tid == 0) raw_repair = condition & 1;
    if (Cooperative || tid == 0) cp_async_wait_all<0>();
    __syncthreads();
    if constexpr (ResolveConditions) {
        // Raw serial consumers replace selected tiles with FP32 recurrence.
        // Their normalized inputs are prepared after classification, so no
        // ordinary transform is consumed for an already selected tile.
        if (raw_repair) {
            if (tid == 0) {
                *flag = condition;
                if (tile_flags) tile_flags[int64_t(head) * tiles + tile] = condition;
            }
            return;
        }
    }
    // Each lane owns its complete compact packet, so normalization can
    // overwrite it in place without a separate repack or packet-cache join.
    uint4 first_packet{};
    const int norm_col = (tid % 16) * 8;
    CUTE_UNROLL
    for (int r = 0; r < 256 / Threads; ++r) {
        const int row = tid / 16 + (Threads / 16) * r;
        float qv[8], kv[8], qsum = 0.f, ksum = 0.f;
        const uint4 qp = *reinterpret_cast<const uint4 *>(sm.input.q + row * InputPitch + norm_col);
        const uint4 kp = *reinterpret_cast<const uint4 *>(sm.input.k + row * InputPitch + norm_col);
        const uint32_t qw[4] = {qp.x, qp.y, qp.z, qp.w};
        const uint32_t kw[4] = {kp.x, kp.y, kp.z, kp.w};
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            const float2 q = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162 *>(qw + j));
            const float2 k = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162 *>(kw + j));
            qv[2 * j] = q.x; qv[2 * j + 1] = q.y;
            kv[2 * j] = k.x; kv[2 * j + 1] = k.y;
            qsum += q.x * q.x; ksum += k.x * k.x;
            qsum += q.y * q.y; ksum += k.y * k.y;
        }
        CUTE_UNROLL
        for (int d = 8; d; d >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, d);
            ksum += __shfl_xor_sync(0xffffffff, ksum, d);
        }
        float const qi = rsqrtf(qsum + 1e-6f), ki = rsqrtf(ksum + 1e-6f);
        uint32_t qn[4], kn[4];
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            qn[j] = pack_pair(qv[2 * j] * qi, qv[2 * j + 1] * qi);
            kn[j] = pack_pair(kv[2 * j] * ki, kv[2 * j + 1] * ki);
        }
        // The raw FP32 recurrence needs the gate-independent diagonal.
        // Reuse normalized BF16 packets while they are still in registers,
        // as the original prepare kernel does, instead of reloading Q/K for
        // a separate full Gram tile whose off-diagonal values are discarded.
        {
            float dot = 0.f;
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                const float2 q = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(qn + j));
                const float2 k = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(kn + j));
                dot += q.x * k.x;
                dot += q.y * k.y;
            }
            CUTE_UNROLL
            for (int d = 8; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
            if (norm_col == 0) sm.beta[16 + row] = float(BF16(dot * scale));
        }
        const uint4 normalized_key = make_uint4(kn[0], kn[1], kn[2], kn[3]);
        *reinterpret_cast<uint4 *>(sm.input.q + row * InputPitch + norm_col) =
            make_uint4(qn[0], qn[1], qn[2], qn[3]);
        *reinterpret_cast<uint4 *>(sm.input.k + row * InputPitch + norm_col) = normalized_key;
        if constexpr (ResolveConditions)
            if (row < 2) first_packet = normalized_key;
    }
    // Load every warp's bias pair before the existing CTA rendezvous.
    // Its shared storage is then dead and can hold the normalized key pair.
    constexpr int Parts = Threads / 64, PairLanes = 32 / Parts, PartRows = 16 / Parts;
    int const part = lane / PairLanes, col = 2 * (warp * PairLanes + lane % PairLanes);
    const float dt[2] = {sm.dt[col], sm.dt[col + 1]};
    asm volatile("" :: "f"(dt[0]), "f"(dt[1]));
    // Split activation across available subwarps. Adjacent four-row parts
    // retain the original eight-row accumulation order before joining halves.
    auto read_pair = [](BF16 const *p) {
        const uint32_t bits = *reinterpret_cast<uint32_t const *>(p);
        return PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162 *>(&bits));
    };
    auto write_pair = [](BF16 *p, float x, float y) {
        *reinterpret_cast<uint32_t *>(p) = pack_pair(x, y);
    };
    // Keep independent shared reads ahead of activation through register
    // dependencies. An all-memory asm clobber adds a hardware fence on PPU,
    // while these input-only groups require just the existing register values.
    float2 gate_input[PartRows];
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i)
        gate_input[i] = read_pair(sm.input.g + (part * PartRows + i) * InputPitch + col);
    static_assert(PartRows % 4 == 0);
    CUTE_UNROLL
    for (int first = 0; first < PartRows; first += 4)
        asm volatile("" :: "f"(gate_input[first].x), "f"(gate_input[first].y),
            "f"(gate_input[first + 1].x), "f"(gate_input[first + 1].y),
            "f"(gate_input[first + 2].x), "f"(gate_input[first + 2].y),
            "f"(gate_input[first + 3].x), "f"(gate_input[first + 3].y));
    float activated[2][PartRows], sums[2] = {0.f, 0.f};
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        int const row = part * PartRows + i;
        const float values[2] = {gate_input[i].x, gate_input[i].y};
        CUTE_UNROLL
        for (int c = 0; c < 2; ++c)
            activated[c][i] = row < valid ? gate_scale * fk::sigmoid_tanh_approx_f32(
                a * (values[c] + dt[c])) : 0.f;
    }
    if constexpr (Parts == 4) {
        // Form the lower quarter's ordered carry in every lane, then run
        // both quarters through the same instruction sequence. Each upper
        // quarter still adds its four values after the original carry.
        float carry[2] = {0.f, 0.f};
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i)
            CUTE_UNROLL
            for (int c = 0; c < 2; ++c) carry[c] += activated[c][i];
        CUTE_UNROLL
        for (int c = 0; c < 2; ++c) {
            const float preceding = __shfl_sync(0xffffffff, carry[c], (lane & 16) + lane % PairLanes);
            sums[c] = part & 1 ? preceding : 0.f;
        }
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i)
            CUTE_UNROLL
            for (int c = 0; c < 2; ++c) { sums[c] += activated[c][i]; activated[c][i] = sums[c]; }
    } else {
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i)
            CUTE_UNROLL
            for (int c = 0; c < 2; ++c) { sums[c] += activated[c][i]; activated[c][i] = sums[c]; }
    }
    float total[2];
    CUTE_UNROLL
    for (int c = 0; c < 2; ++c) {
        constexpr int FirstPart = Parts / 2 - 1;
        const float first = __shfl_sync(0xffffffff, sums[c], lane % PairLanes + FirstPart * PairLanes);
        const float last = __shfl_sync(0xffffffff, sums[c], lane % PairLanes + 32 - PairLanes);
        const float preceding = part >= Parts / 2 ? first : 0.f;
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i) activated[c][i] += preceding;
        total[c] = kda_exp2(first + last);
        if (part == Parts - 1) sm.gt[col + c] = total[c];
    }
    // Carry the warp's two predicate bits across Gram and inverse, not
    // the row-zero FP32 pair. Use the same final log2 prefix values.
    const bool weak = __any_sync(0xffffffff, part == 0 &&
        (activated[0][0] > -1.f || activated[1][0] > -1.f));
    const uint8_t gate_flags = (uint8_t(weak) << 3) | (uint8_t(frozen) << 4);
    __syncthreads();
    if constexpr (!ResolveConditions) {
        if (valid >= 2) {
            CUTE_UNROLL
            for (int i=tid;i<256;i+=Threads)
                keys[(int64_t(head)*tiles+tile)*256+i] =
                    sm.input.k[i];
        }
    }
    // Retain the corrected, gate-independent diagonal for the FP32 master.
    if constexpr (ResolveConditions) {
        static_assert(sizeof(sm.dt) >= 256 * sizeof(BF16));
        if (warp == 0 && valid >= 2)
            reinterpret_cast<uint4*>(sm.dt)[lane] = first_packet;
    }
    if constexpr (!ResolveConditions) __syncthreads();
    uint32_t pending_ki[PartRows], pending_kr[PartRows];
    CUTE_UNROLL
    for (int i = 0; i < PartRows; ++i) {
        int const row = part * PartRows + i;
        const int off = row * 136 + col;
        const float2 qv = read_pair(sm.input.q + row * InputPitch + col);
        const float2 kv = read_pair(sm.input.k + row * InputPitch + col);
        const float decay[2] = {kda_exp2(activated[0][i]), kda_exp2(activated[1][i])};
        const float inverse[2] = {__ppu_rcpf(decay[0]), __ppu_rcpf(decay[1])};
        write_pair(sm.factor.kd + off, kv.x * decay[0], kv.y * decay[1]);
        write_pair(sm.factor.qd + off, qv.x * decay[0] * scale, qv.y * decay[1] * scale);
        pending_ki[i] = pack_pair(kv.x * inverse[0], kv.y * inverse[1]);
        pending_kr[i] =
            pack_pair(float(BF16(kv.x * inverse[0])) * total[0], float(BF16(kv.y * inverse[1])) * total[1]);
        if constexpr (Cooperative) {
            // Padded inputs and KI/KR have identical row and column owners.
            // Each pair replaces only the Q/K words this thread just read.
            static_assert(InputPitch == 136);
            static_assert(offsetof(SharedStorage<InputPitch>::Inputs, q)
                          == offsetof(SharedStorage<InputPitch>::Factors, ki));
            static_assert(offsetof(SharedStorage<InputPitch>::Inputs, k)
                          == offsetof(SharedStorage<InputPitch>::Factors, kr));
            *reinterpret_cast<uint32_t *>(sm.factor.ki + off) = pending_ki[i];
            *reinterpret_cast<uint32_t *>(sm.factor.kr + off) = pending_kr[i];
        }
    }
    if constexpr (!Cooperative) {
        // Compact AIU inputs have different owners after the padded overlay.
        // Finish every Q/K read before publishing KI/KR in that layout.
        __syncthreads();
        CUTE_UNROLL
        for (int i = 0; i < PartRows; ++i) {
            const int off = (part * PartRows + i) * 136 + col;
            *reinterpret_cast<uint32_t *>(sm.factor.ki + off) = pending_ki[i];
            *reinterpret_cast<uint32_t *>(sm.factor.kr + off) = pending_kr[i];
        }
    }
    __syncthreads();
    auto mma = make_tiled_mma(MMA_Atom<MmaBF16>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_16, _16, _16>{});
    auto thr = mma.get_slice(lane);
    using Padded = Layout<Shape<_16, _128>, Stride<Int<136>, _1>>;
    using Small = Layout<Shape<_16, _16>, Stride<Int<24>, _1>>;
    Tensor small = make_tensor(make_smem_ptr(sm.gram.mqk), Small{});
    if (warp < 2) {
        Tensor ta = make_tensor(make_smem_ptr(warp == 0 ? sm.factor.kd : sm.factor.qd), Padded{});
        Tensor tb = make_tensor(make_smem_ptr(sm.factor.ki), Padded{});
        auto acc = thr.make_fragment_C(thr.partition_C(small)); clear(acc);
        CUTE_UNROLL
        for (int kb = 0; kb < 8; ++kb) {
            auto aa = local_tile(ta, Shape<_16, _16>{}, make_coord(0, kb));
            auto bb = local_tile(tb, Shape<_16, _16>{}, make_coord(0, kb));
            auto ra = thr.partition_fragment_A(aa); auto rb = thr.partition_fragment_B(bb);
            copy(AutoVectorizingCopy{}, thr.partition_A(aa), ra);
            copy(AutoVectorizingCopy{}, thr.partition_B(bb), rb);
            cute::gemm(thr, ra, rb, acc);
        }
        cutlass::arch::NamedBarrier::arrive_and_wait(64, 0);
        const bool need_l_bound = repair_fp32_prefix || repair_finite_inverse;
        float row_pair_bound = 0.f;
        bool lane_l_finite = true;
        CUTE_UNROLL
        for (int j = 0; j < decltype(size(acc))::value; ++j) {
            FragCoord const c = frag_coord_mn(lane, j);
            if (warp == 0) {
                float const x = c.m <= c.n ? 0.f : float(half_t(float(half_t(acc(j))) * sm.beta[c.m]));
                sm.gram.lower[c.m * 20 + c.n] = x;
                if (need_l_bound) row_pair_bound += isfinite(x) ? fabsf(x) : INFINITY;
                else lane_l_finite &= isfinite(x);
            } else {
                BF16 const value = c.m < c.n ? BF16(0.f) : BF16(c.m == c.n ? sm.beta[16 + c.m] : acc(j));
                { slot[WS_OFF_MQK_U + c.m * 16 + c.n] = value; }
            }
        }
        if (warp == 0) {
            if (need_l_bound) {
                // Four lanes cover two complete rows of the rounded FP16 L.
                // Their sum bounds either row; padding is dead after Gram.
                row_pair_bound += __shfl_xor_sync(0xffffffff, row_pair_bound, 1);
                row_pair_bound += __shfl_xor_sync(0xffffffff, row_pair_bound, 2);
                CUTE_UNROLL
                for (int d = 16; d; d >>= 1)
                    row_pair_bound = fmaxf(row_pair_bound,
                        __shfl_xor_sync(0xffffffff, row_pair_bound, d));
            } else {
                // With both magnitude checks disabled, only finiteness is used.
                // At most 32 finite FP16 magnitudes cannot overflow an FP32 sum.
                row_pair_bound = __all_sync(0xffffffff, lane_l_finite) ? 0.f : INFINITY;
            }
            if (lane == 0) sm.gram.lower[16] = row_pair_bound;
            if (repair_fp32_prefix && fp32_initial && !(condition & 1) && row0 == bos && valid > KDA_DIRECT_MAX_TOKENS
                    && scale != 0.f) {
                const BF16* first_query = q + int64_t(row0) * qs + head * 128;
                condition |= int(coherent_prefix_projection(acc, sm.beta + 16, first_query,
                                                             qs, valid, scale, lane));
            }
        }
    } else {
        if constexpr (ResolveConditions) {
            if (warp == 2) {
                const bool selected = conditioned::exact_structural_pair<BF16>(
                    reinterpret_cast<const BF16*>(sm.dt), valid, lane);
                if (lane == 0) {
                    {
                        raw_repair = int(selected);
                    }
                }
            }
        }
        // KR and GT are complete at the factor barrier and disjoint from
        // the Gram scratch. Overlap the passive check with both MMAs on
        // the last warp, then publish at the existing CTA barrier.
        if (warp == Threads / 32 - 1 && valid == 16) {
            const int passive = int(conditioned::weak_passive_channel(sm.factor.kr, 136, sm.gt, lane));
            if (lane == 0) passive_repair = passive;
        }
        // Keep structural and passive checks off the factor store path.
        // With eight warps, four interior warps cover two complete rounds
        // of 128 packets. The smaller CTA keeps both original writers.
        constexpr int WriterBegin = Threads == 256 ? 96 : 64;
        constexpr int WriterCount = Threads == 256 ? 128 : 64;
        const int writer = tid - WriterBegin;
        if (writer >= 0 && writer < WriterCount) {
            CUTE_UNROLL
            for (int base = 0; base < 16 * 16; base += WriterCount) {
                const int vec = writer + base;
                int const row = vec / 16, col = (vec % 16) * 8;
                *reinterpret_cast<uint4 *>(slot + WS_OFF_KD_U + row * 128 + col) =
                    *reinterpret_cast<uint4 const *>(sm.factor.kd + row * 136 + col);
                *reinterpret_cast<uint4 *>(slot + WS_OFF_QD_U + row * 128 + col) =
                    *reinterpret_cast<uint4 const *>(sm.factor.qd + row * 136 + col);
                {
                    const int dst = row * 128 + col;
                    const int src = Preswizzle ? fk::ws_kr_swzl_src_index(dst) : dst;
                    *reinterpret_cast<uint4 *>(slot + WS_OFF_KR_U + dst) =
                        *reinterpret_cast<uint4 const *>(sm.factor.kr + (src / 128) * 136 + src % 128);
                }
            }
            if (writer < 16) reinterpret_cast<float *>(slot + WS_OFF_BETA_U)[writer] = sm.beta[writer];
            for (int c = writer; c < 128; c += WriterCount)
                reinterpret_cast<float *>(slot + WS_OFF_GT_U)[c] = sm.gt[c];
        }
    }
    __syncthreads();
    if (warp == 0) {
        if constexpr (ResolveConditions) condition = (condition & 1) | raw_repair;
        // A stable triangular inverse does not bound cancellation after state
        // operands are narrowed for MMA. Retain the structural repair flags.
        if (valid == 16 && !(condition & 1)) condition |= passive_repair;
        // Keep the original first-query repair for tiles outside the adjacent
        // coherence screen when this large L^2 entry certifies legacy repair.
        if (repair_fp32_prefix && fp32_initial && !(condition & 1) && row0 == bos && valid == 16
                && sm.gram.lower[16] > 0.9375f && scale != 0.f
                && fabsf(sm.beta[16]) <= fabsf(scale) * 0x1p-20f) {
            float entry = lane > 0 && lane < 15
                ? sm.gram.lower[15 * 20 + lane] * sm.gram.lower[lane * 20] : 0.f;
            CUTE_UNROLL
            for (int step = 16; step; step >>= 1)
                entry += __shfl_xor_sync(0xffffffff, entry, step);
            // Leave margin for the FP16 accumulation used by the old test.
            if (fabsf(entry) >= 1.125f) {
                const BF16* first_query = q + int64_t(row0) * qs + head * 128;
                condition |= int(nonzero_prefix_query(first_query, qs, 1u, lane));
            }
        }
    }
    // This kernel solves (I + L)^-1 directly by FP32 triangular substitution
    // rather than an FP16 Neumann series, so ||L^2||_inf >= 1 does not imply
    // inverse instability on positively-correlated keys. Conditioning is
    // certified directly on the solved FP32 inverse rows immediately below.
    int const first_row = tid / 16, column = tid % 16;
    constexpr int InverseRows = 256 / Threads;
    float inv[InverseRows];
    CUTE_UNROLL
    for (int r = 0; r < InverseRows; ++r)
        inv[r] = first_row + r * (Threads / 16) == column ? 1.f : 0.f;
    if (isfinite(sm.gram.lower[16])) {
        if constexpr (Threads == 256) {
            // Above both rows the pivot broadcasts +0 and finite factors
            // leave the identity unchanged. Each branch is warp-uniform.
            if (warp >= 4) {
                if (warp >= 6)
                    inv[0] = solve_finite_band<15, 12>(inv[0], sm.gram.lower, column, lane, first_row);
                inv[0] = solve_finite_band<11, 8>(inv[0], sm.gram.lower, column, lane, first_row);
            }
            if (warp >= 2)
                inv[0] = solve_finite_band<7, 4>(inv[0], sm.gram.lower, column, lane, first_row);
            inv[0] = solve_finite_band<3, 1>(inv[0], sm.gram.lower, column, lane, first_row);
        } else {
            if (warp == 0) solve_finite_rows<Threads, 0>(inv, sm.gram.lower, column, lane);
            else if (warp == 1) solve_finite_rows<Threads, 1>(inv, sm.gram.lower, column, lane);
            else if (warp == 2) solve_finite_rows<Threads, 2>(inv, sm.gram.lower, column, lane);
            else if (warp == 3) solve_finite_rows<Threads, 3>(inv, sm.gram.lower, column, lane);
        }
    } else {
        // Preserve every original per-row FMA for NaN/Inf operands. This
        // uncommon loop stays compact instead of cloning four full solves.
        #pragma unroll 1
        for (int pivot = 15; pivot > 0; --pivot) {
            const float factor = sm.gram.lower[pivot * 20 + column];
            CUTE_UNROLL
            for (int r = 0; r < InverseRows; ++r) {
                const float x = __shfl_sync(0xffffffff, inv[r], (lane & 16) + pivot);
                inv[r] = fmaf(-factor, x, inv[r]);
            }
        }
    }
    float const l_bound = sm.gram.lower[16];
    // Nonfinite inverses still require repair even when finite conditioning
    // is disabled for the ordinary forward path.
    bool const need_cond_check = repair_finite_inverse && !(l_bound <= 0.9375f);
    bool lane_finite = isfinite(l_bound);
    bool lane_high_order = false;
    bool lane_cond_bad = false;
    CUTE_UNROLL
    for (int r = 0; r < InverseRows; ++r) {
        int const row = first_row + r * (Threads / 16);
        float const v = inv[r];
        slot[WS_OFF_INV_U + row * 16 + column] = BF16(v);
        lane_finite &= isfinite(v);
        if (need_cond_check) {
            float const first_order = row == column ? 1.f : -sm.gram.lower[row * 20 + column];
            float l_row_sum = fabsf(first_order);
            float row_sum = fabsf(v);
            float high_order_sum = fabsf(v - first_order);
            CUTE_UNROLL
            for (int d = 8; d; d >>= 1) {
                l_row_sum += __shfl_xor_sync(0xffffffff, l_row_sum, d, 16);
                row_sum += __shfl_xor_sync(0xffffffff, row_sum, d, 16);
                high_order_sum += __shfl_xor_sync(0xffffffff, high_order_sum, d, 16);
            }
            lane_high_order |= (high_order_sum >= 1e-5f);
            lane_cond_bad |= !(row_sum < 6.0f && l_row_sum * row_sum < 64.0f);
        }
    }
    // Each warp leader writes its own disjoint slot (no shared-memory write race).
    // Higher-order exemption (L^2 == 0 -> (I + L)^-1 == I - L) is reduced across
    // the whole tile before checking the per-row norm and condition-number bounds.
    uint8_t const w_flag =
        (uint8_t(!__all_sync(0xffffffff, lane_finite)) << 0) |
        (uint8_t(__any_sync(0xffffffff, lane_high_order)) << 1) |
        (uint8_t(__any_sync(0xffffffff, lane_cond_bad)) << 2) |
        gate_flags;
    if (lane == 0) warp_inv_flags[warp] = w_flag;
    __syncthreads();
    // Publish once after all warps complete inverse conditioning certification;
    // consumers run only after this producer completes.
    if (tid == 0) {
        uint8_t tile_flags_acc = 0;
        CUTE_UNROLL
        for (int w = 0; w < Threads / 32; ++w) tile_flags_acc |= warp_inv_flags[w];
        bool const tile_nonfinite = (tile_flags_acc & 1u) != 0;
        bool const tile_high_order = (tile_flags_acc & 2u) != 0;
        bool const tile_cond_bad = (tile_flags_acc & 4u) != 0;
        if (tile_nonfinite || (tile_high_order && tile_cond_bad)) condition |= 1;
        // Passive carry alone must not trigger whole-head repair. Weak
        // prefixes use the head vote. A frozen write under strong decay
        // can expose a tiny projection even without a marked neighbour.
        if (tile_flags_acc & 8u) condition |= 4;
        else if (tile_flags_acc & 16u) condition |= 1;
        *flag = condition;
        if (tile_flags) tile_flags[int64_t(head) * tiles + tile] = condition;
    }

#endif
}

CUTE_DEVICE bool classify_prepared_record(
    BF16* ws, const BF16* keys, const int32_t* tile_flags, int64_t record, int lane) {
    auto* flag = reinterpret_cast<int32_t*>(ws + record * flashkda::WS_SLOT_UNITS
                                             + flashkda::WS_OFF_CONDITION_U);
    const int pending = tile_flags ? tile_flags[record] : *flag;
    bool selected = (pending & 1) != 0;
    if (!selected && (pending & 2))
        selected = flashkda::conditioned::exact_structural_pair(keys + record * 256, 2, lane);
    if (lane == 0) *flag = int(selected);
    return selected;
}

// Rare FP64 geometry checks retain their independent register allocation.
// Classification can also publish the same per-request repair flags, avoiding
// a second scan of the private workspace when the original state is read-only.
} // namespace pla_c16_bf16_prepare
