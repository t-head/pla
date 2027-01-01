// Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// A 32-token tile, three value heads per Q/K head. Keep the public WY
// factor and precision repair path intact. The packed Q, K and transposed
// K fragments are shared by all three heads and all eight DV shards.
#include "flashqla_cute_traits.cuh"

namespace flashqla_small {
using E = __ppu_bfloat16;
namespace fq = flashqla;
struct Head {
    uint4 ag[4][32], pg[4][32];
    float ex[32], rev[32];
};
struct Chunk {
    uint4 q[16][32], k[16][32], kt[16][32];
    Head h[3];
};
static_assert(sizeof(Chunk) == 392 * 3 * 32);
struct Acc {
    float x[8];
};
#if defined(FLASHQLA_ARCH_100)
CUTE_DEVICE void mma(Acc &d, uint4 a, uint4 b) {
    auto &x = d.x;
    fq::ElementTraits<E>::mma(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], a.x, a.y, a.z, a.w,
                              b.x, b.y, b.z, b.w, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
}
CUTE_DEVICE E bf(float x) {
    return fq::float_to_element<E>(x);
}
CUTE_DEVICE float fp(E x) {
    return fq::element_to_float<E>(x);
}
CUTE_DEVICE unsigned pair(E x, E y) {
    return fq::pack_b16x2_u32(fq::element_bits16(x), fq::element_bits16(y));
}
CUTE_DEVICE uint4 pack(const Acc &a) {
    const float *x = a.x;
    return make_uint4(pair(bf(x[0]), bf(x[1])), pair(bf(x[2]), bf(x[3])), pair(bf(x[4]), bf(x[5])),
                      pair(bf(x[6]), bf(x[7])));
}
// For a fixed lane, tc01 C slots have columns j=l%4+4*s and A slots
// have columns p(j). Permuting the B operand cancels this relabelling.
CUTE_DEVICE int p(int j) {
    return 2 * (j & 3) + ((j >> 2) & 1) + (j & 8);
}
CUTE_DEVICE int inv(int j) {
    return (j >> 1 & 3) + 4 * (j & 1) + (j & 8);
}
CUTE_DEVICE int ac(int l, int i) {
    return 2 * (l & 3) + (i & 1) + 4 * (i & 2);
}
CUTE_DEVICE int ar(int l, int i) {
    return (l >> 2) + 2 * (i & 4);
}
CUTE_DEVICE uint4 vec(const E (&x)[8]) {
    return make_uint4(pair(x[0], x[1]), pair(x[2], x[3]), pair(x[4], x[5]), pair(x[6], x[7]));
}
#endif

__global__ void prepare(Chunk *dst, const E *q, const E *k, const E *a, const float *beta,
                        const float *g, int H, int Hg, float scale) {
#if defined(FLASHQLA_ARCH_100)
    const int tx = threadIdx.x, w = tx / 32, l = tx % 32;
    const int kh = blockIdx.x % Hg, t = blockIdx.x / Hg * 32;
    auto &d = dst[blockIdx.x];
    __shared__ __align__(16) E sq[32][136], sk[32][136];
    __shared__ float prod[32][33], gate[3][32], b[3][32];
    constexpr float log2e = 1.4426950408889634f;
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
        int r = tx / 16 + 8 * j, c = tx % 16 * 8;
        int off = ((t + r) * Hg + kh) * 128 + c;
        *reinterpret_cast<uint4 *>(&sq[r][c]) = *reinterpret_cast<const uint4 *>(q + off);
        *reinterpret_cast<uint4 *>(&sk[r][c]) = *reinterpret_cast<const uint4 *>(k + off);
    }
    if (w < 3) {
        int i = (t + l) * H + kh * 3 + w;
        gate[w][l] = g[i];
        b[w][l] = beta[i];
    }
    __syncthreads();
    Acc z = {};
    CUTE_UNROLL
    for (int j = 0; j < 8; ++j) {
        E x[8], y[8], u[8];
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
            int r = ar(l, i), c = ac(l, i);
            x[i] = sq[(w / 2) * 16 + r][j * 16 + c];
            y[i] = sk[(w % 2) * 16 + r][j * 16 + c];
            u[i] = sk[(w % 2) * 16 + inv(c)][j * 16 + p(r)];
        }
        uint4 qv = vec(x), kv = vec(y);
        if (w % 2 == 0)
            d.q[j * 2 + w / 2][l] = qv;
        if (w < 2) {
            d.k[j * 2 + w][l] = kv;
            d.kt[j * 2 + w][l] = vec(u);
        }
        mma(z, qv, kv);
    }
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i)
        prod[16 * (w / 2) + ar(l, i)][16 * (w % 2) + (l & 3) + 4 * (i & 3)] = z.x[i];
    __syncthreads();
    if (w < 3) {
        float gi = gate[w][l];
        d.h[w].ex[l] = exp2f(gi * log2e);
        d.h[w].rev[l] = exp2f((gate[w][31] - gi) * log2e);
    }
    CUTE_UNROLL
    for (int h = 0; h < 3; ++h) {
        E ag[8], pg[8];
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
            int r = 16 * (w / 2) + ar(l, i), c = 16 * (w % 2) + inv(ac(l, i));
            float diff = gate[h][r] - gate[h][c];
            float av = fp(a[((t + r) * H + kh * 3 + h) * 32 + c]);
            pg[i] = bf(c <= r ? (scale * exp2f(diff * log2e)) * prod[r][c] : 0.f);
            ag[i] = bf(c <= r ? (av * exp2f(fminf(diff, 0.f) * log2e)) * b[h][c] : 0.f);
        }
        d.h[h].ag[w][l] = vec(ag);
        d.h[h].pg[w][l] = vec(pg);
    }
#endif
}

#if defined(FLASHQLA_ARCH_100)
// Each A/B fragment has four pairs of adjacent bfloat16 values. Row pitch 136
// is a multiple of 8 and c is even, so each word load is aligned.
CUTE_DEVICE uint4 read_ab(const E (&s)[32][136], int half, int j, int lane) {
    const int r = half * 16 + (lane >> 2), c = j * 16 + 2 * (lane & 3);
    const auto* lo = reinterpret_cast<const unsigned*>(&s[r][c]);
    const auto* hi = reinterpret_cast<const unsigned*>(&s[r + 8][c]);
    return make_uint4(lo[0], lo[4], hi[0], hi[4]);
}
#endif

__global__ void prepare6(Chunk *dst, const E *q, const E *k, const E *a, const float *beta,
                         const float *g, float scale) {
#if defined(FLASHQLA_ARCH_100)
    constexpr int H = 6, Hg = 2;
    constexpr float log2e = 1.4426950408889634f;
    const int tx = threadIdx.x, w = tx / 32, l = tx % 32;
    const int kh = blockIdx.x % Hg, t = blockIdx.x / Hg * 32;
    auto &d = dst[blockIdx.x];
    __shared__ __align__(16) E sq[32][136], sk[32][136], sa[3][32][40];
    __shared__ float gate[3][32], b[3][32];
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
        int r = tx / 16 + 8 * j, c = tx % 16 * 8;
        int off = ((t + r) * Hg + kh) * 128 + c;
        *reinterpret_cast<uint4 *>(&sq[r][c]) = *reinterpret_cast<const uint4 *>(q + off);
        *reinterpret_cast<uint4 *>(&sk[r][c]) = *reinterpret_cast<const uint4 *>(k + off);
    }
    CUTE_UNROLL
    for (int h = 0; h < 3; ++h) {
        int r = tx / 4, c = (tx % 4) * 8;
        int off = ((t + r) * H + kh * 3 + h) * 32 + c;
        *reinterpret_cast<uint4 *>(&sa[h][r][c]) = *reinterpret_cast<const uint4 *>(a + off);
    }
    if (w < 3) {
        int i = (t + l) * H + kh * 3 + w;
        gate[w][l] = g[i];
        b[w][l] = beta[i];
    }
    __syncthreads();

    Acc z = {};
    CUTE_UNROLL
    for (int j = 0; j < 8; ++j) {
        const uint4 kv = read_ab(sk, w & 1, j, l);
        if (w < 2) {
            E u[8];
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i) {
                const int r = ar(l, i), c = (l & 3) + 4 * (i & 3);
                u[i] = sk[w * 16 + c][j * 16 + p(r)];
            }
            d.k[j * 2 + w][l] = kv;
            d.kt[j * 2 + w][l] = vec(u);
        }
        if (w != 1) {
            const uint4 qv = read_ab(sq, w >> 1, j, l);
            if ((w & 1) == 0)
                d.q[j * 2 + (w >> 1)][l] = qv;
            mma(z, qv, kv);
        }
    }
    if (w < 3) {
        float gi = gate[w][l];
        d.h[w].ex[l] = exp2f(gi * log2e);
        d.h[w].rev[l] = exp2f((gate[w][31] - gi) * log2e);
    }
    if (w == 1) {
        // The top right quadrant is strictly upper triangular. Keep
        // deterministic zeroes in the same packed layout as prepare().
        CUTE_UNROLL
        for (int h = 0; h < 3; ++h) {
            d.h[h].ag[1][l] = make_uint4(0, 0, 0, 0);
            d.h[h].pg[1][l] = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    CUTE_UNROLL
    for (int h = 0; h < 3; ++h) {
        E ag[8], pg[8];
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
            // inv(ac(l,i)) == (l & 3) + 4*(i & 3) is the same column
            // as the C accumulator. No inter-warp exchange is needed.
            const int r = 16 * (w / 2) + ar(l, i);
            const int c = 16 * (w % 2) + (l & 3) + 4 * (i & 3);
            const float diff = gate[h][r] - gate[h][c];
            const float e = exp2f(diff * log2e);
            const float decay = diff < 0.f ? e : 1.f;
            const float av = fp(sa[h][r][c]);
            pg[i] = bf(c <= r ? (scale * e) * z.x[i] : 0.f);
            ag[i] = bf(c <= r ? (av * decay) * b[h][c] : 0.f);
        }
        d.h[h].ag[w][l] = vec(ag);
        d.h[h].pg[w][l] = vec(pg);
    }
#endif
}

// A single linear AIU transfer loads the contiguous Q/K/KT triple.
// The other two transfers fetch this head's coefficients and V slice.
template <int Width> struct Stage {
    uint4 q[16][32], k[16][32], kt[16][32];
    Head h;
    E values[32][Width];
};
constexpr int OutputWords = 16 * 32 / 2;
#if defined(FLASHQLA_ARCH_100)
CUTE_DEVICE void load(void *dst, const void *src, int cols, int rows, int stride) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.padz.linear.2d.b16"
                 " [%0], [%1], {%2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11};\n" ::"r"(addr),
                 "l"(src), "r"(1), "r"(rows), "r"(stride), "r"(0), "r"(0), "r"(0), "r"(1),
                 "r"(rows), "r"(cols), "r"(1)
                 : "memory");
}
template <int Width>
CUTE_DEVICE void prefetch(Stage<Width> &s, const Chunk &d, const E *v, int h, int H) {
    const int tid = threadIdx.x - (Width == 16 ? 64 : 0);
    if (tid == 0)
        load(s.q, d.q, 128, 96, 128);
    if (tid == 32)
        load(&s.h, &d.h[h % 3], 64, 34, 64);
    if (tid == 33)
        load(s.values, v, Width, 32, H * 128);
    asm volatile("ppu.cp.async.commit_group;\n" ::: "memory");
}

// Two I/O warps have the same row mapping as the two split-K warps.
// The result of a 32-token tile occupies 16 * 32 BF16s in shared memory.
CUTE_DEVICE void drain_tile(E *o, const unsigned *results, int tile, int h, int H, int dv) {
    const int lane = threadIdx.x & 31, part = (threadIdx.x >> 5) & 1;
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
        const int t = tile * 32 + part * 16 + (lane & 3) + j * 4;
        const int pos = (t * H + h) * 128 + dv;
        *reinterpret_cast<unsigned *>(o + pos) =
            results[(tile & 1) * OutputWords + part * 128 + lane + j * 32];
    }
}

CUTE_DEVICE void io_loop(Stage<16> *stages, const Chunk *chunks, const E *src, E *o,
                         const unsigned *results, int count, int h, int H, int Hg, int dv) {
    // Rendezvous i publishes input i and result i-1. Before that rendezvous,
    // drain i-2, so compute can safely overwrite its output slot after it.
    // The extra rendezvous publishes the last tile, even for count == 1.
#pragma unroll 1
    for (int i = 0; i <= count; ++i) {
        if (i < count)
            prefetch(stages[i & 1], chunks[i * Hg + h / 3], src + i * 32 * H * 128, h, H);
        if (i >= 2)
            drain_tile(o, results, i - 2, h, H, dv);
        asm volatile("ppu.cp.async.wait_all;\n" ::: "memory");
        asm volatile("ppu.bar.sync 1, 128;\n" ::: "memory");
    }
    drain_tile(o, results, count - 1, h, H, dv);
}
#endif

// Both grids have 48 CTAs. With twelve heads, a warp owns
// [16,128] state and the CTA covers 32 values. With six heads the warps
// split DK for one [16,128] state and two more warps handle I/O.
// Splitting DK halves the dependency chain for H@K and H@Q at the cost
// of one FP32 reduction.
template <bool BF, bool SplitK, bool Windowed>
__global__ void fused_fwd_small(E *o, const E *v, const Chunk *chunks, void *pool, const int *ids,
                                int T, int H, int Hg, float scale, const int *flags, const int *cu,
                                int64_t slots, int full_length, int begin, float *carry) {
#if defined(FLASHQLA_ARCH_100)
    constexpr int Width = SplitK ? 16 : 32;
    constexpr int Tiles = SplitK ? 4 : 8;
    const int l = threadIdx.x % 32, local = threadIdx.x / 32;
    const int warp = blockIdx.x * 2 + (SplitK ? local % 2 : local);
    const int shard = SplitK ? warp / 2 : warp;
    const int h = shard / 8, kh = h / 3, dv = shard % 8 * 16 + 2 * (l / 4);
    const int split = SplitK ? warp & 1 : 0, base = split * 4;
    if (flags && flags[kh])
        return;
    // This path only accepts complete sequences. Never use stale plan
    // metadata or a slot outside the pool on graph replay.
    const int id = ids[0];
    if (cu[0] != 0 || cu[1] != full_length || id >= slots) {
        __trap();
        return;
    }
    using S = fq::StatePool<BF>;
    S *state = static_cast<S *>(pool) + ((int64_t(max(0, id)) * H + h) * 128 + dv) * 128;
    if constexpr (Windowed)
        carry += (h * 128 + dv) * 128;
    extern __shared__ __align__(128) unsigned char sm[];
    auto *stages = reinterpret_cast<Stage<Width> *>(sm);
    const E *src = v + h * 128 + (dv & ~(Width - 1));
    auto *results = reinterpret_cast<unsigned *>(stages + 2);
    if constexpr (SplitK) {
        if (threadIdx.x >= 64) {
            io_loop(stages, chunks, src, o, results, T / 32, h, H, Hg, dv);
            return;
        }
    } else {
        prefetch(stages[0], chunks[kh], src, h, H);
    }
    Acc st[Tiles];

    CUTE_UNROLL
    for (int j = 0; j < Tiles; ++j) {
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
            int index = (i / 4) * 128 + (j + base) * 16 + p((l & 3) + 4 * (i & 3));
            st[j].x[i] = Windowed && begin != 0 ? carry[index]
                         : id < 0               ? 0.f
                                                : fq::state_to_f32(state[index]);
        }
    }
#pragma unroll 1
    for (int t = 0; t < T; t += 32) {
        int slot = (t / 32) & 1;
        const auto &d = stages[slot];
        if constexpr (SplitK) {
            asm volatile("ppu.bar.sync 1, 128;\n" ::: "memory");
        } else {
            asm volatile("ppu.cp.async.wait_all;\n" ::: "memory");
            __syncthreads();
            if (t + 32 < T)
                prefetch(stages[1 - slot], chunks[(t / 32 + 1) * Hg + kh],
                         src + (t + 32) * H * 128, h, H);
        }
        const auto &head = d.h;
        const float decay = head.ex[31];
        Acc out[2] = {}, u[2] = {};
        CUTE_UNROLL
        for (int j = 0; j < Tiles; ++j) {
            uint4 a = pack(st[j]);
            CUTE_UNROLL
            for (int m = 0; m < 2; ++m) {
                mma(u[m], a, d.k[(j + base) * 2 + m][l]);
                mma(out[m], a, d.q[(j + base) * 2 + (m ^ split)][l]);
            }
        }
        Acc projected[SplitK ? 1 : 2];
        if constexpr (SplitK) {
            // Each warp reuses its own 4 KiB Q half once every lane is
            // done reading it. Exchange both U projections and only the
            // peer's O. The next iteration's CTA barrier protects reuse.
            __syncwarp();
            auto *own = reinterpret_cast<Acc *>(&stages[slot].q[split * 8][0]);
            auto *peer = reinterpret_cast<Acc *>(&stages[slot].q[(1 - split) * 8][0]);
            own[l] = u[0];
            own[32 + l] = u[1];
            own[64 + l] = out[1];
            // Only the two compute warps exchange partial projections.
            asm volatile("ppu.bar.sync 2, 64;\n" ::: "memory");
            projected[0] = out[0];
            Acc other = peer[64 + l];
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i)
                projected[0].x[i] += other.x[i];
            CUTE_UNROLL
            for (int m = 0; m < 2; ++m) {
                Acc pu = peer[m * 32 + l];
                CUTE_UNROLL
                for (int i = 0; i < 8; ++i)
                    u[m].x[i] += pu.x[i];
            }
        } else {
            projected[0] = out[0];
            projected[1] = out[1];
        }
        uint4 w[2];
        CUTE_UNROLL
        for (int m = 0; m < 2; ++m) {
            CUTE_UNROLL
            for (int i = 0; i < 4; ++i) {
                int c = m * 16 + (l & 3) + 4 * i;
                float ex = head.ex[c];
                unsigned a = *reinterpret_cast<const unsigned *>(&d.values[c][dv % Width]);
                u[m].x[i] = fp(fq::element_from_bits16<E>(a)) - ex * u[m].x[i];
                u[m].x[i + 4] = fp(fq::element_from_bits16<E>(a >> 16)) - ex * u[m].x[i + 4];
            }
            w[m] = pack(u[m]);
        }
        uint4 vd[2], gv[2];
        CUTE_UNROLL
        for (int m = 0; m < 2; ++m) {
            Acc tmp = {};
            mma(tmp, w[0], head.ag[2 * m][l]);
            if (m)
                mma(tmp, w[1], head.ag[2 * m + 1][l]);
            vd[m] = pack(tmp);
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i)
                tmp.x[i] = fp(bf(tmp.x[i])) * head.rev[m * 16 + (l & 3) + 4 * (i & 3)];
            gv[m] = pack(tmp);
        }
        CUTE_UNROLL
        for (int m = 0; m < (SplitK ? 1 : 2); ++m) {
            auto &myO = projected[m];
            int part = m + split;
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i)
                myO.x[i] *= scale * head.ex[part * 16 + (l & 3) + 4 * (i & 3)];
            mma(myO, vd[0], head.pg[part * 2][l]);
            if (part)
                mma(myO, vd[1], head.pg[3][l]);
            CUTE_UNROLL
            for (int i = 0; i < 4; ++i) {
                if constexpr (SplitK) {
                    results[slot * OutputWords + part * 128 + l + i * 32] =
                        pair(bf(myO.x[i]), bf(myO.x[i + 4]));
                } else {
                    int c = part * 16 + (l & 3) + 4 * i;
                    int pos = ((t + c) * H + h) * 128 + dv;
                    *reinterpret_cast<unsigned *>(o + pos) =
                        pair(bf(myO.x[i]), bf(myO.x[i + 4]));
                }
            }
        }
        CUTE_UNROLL
        for (int j = 0; j < Tiles; ++j) {
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i)
                st[j].x[i] *= decay;
            mma(st[j], gv[0], d.kt[(j + base) * 2][l]);
            mma(st[j], gv[1], d.kt[(j + base) * 2 + 1][l]);
        }
    }
    if constexpr (SplitK)
        asm volatile("ppu.bar.sync 1, 128;\n" ::: "memory");
    if (id >= 0 || (Windowed && begin + T < full_length)) {
        CUTE_UNROLL
        for (int j = 0; j < Tiles; ++j) {
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i) {
                int index = (i / 4) * 128 + (j + base) * 16 + p((l & 3) + 4 * (i & 3));
                if (Windowed && begin + T < full_length)
                    carry[index] = st[j].x[i];
                else
                    fq::state_from_f32(state[index], st[j].x[i]);
            }
        }
    }
#endif
}
// Bound the packed workspace independently of the request length. These
// are scheduling boundaries only. The recurrence stays FP32 until the
// final pool update, including when the pool itself has BF16 elements.
constexpr int Window = 8192;
} // namespace flashqla_small

int64_t gdn_small_scratch_bytes(int T, int H) {
    using namespace flashqla_small;
    const int tiles = (T < Window ? T : Window) / 32;
    return tiles * (H / 3) * sizeof(Chunk) + (T > Window ? H * 128 * 128 * sizeof(float) : 0);
}

void launch_gdn_small_tc01(void *o, const void *q, const void *k, const void *v, const void *a,
                           const float *beta, const float *g, void *pool, const int *ids, bool bf16,
                           const int *cu, int64_t slots, int T, int H, int Hg, float scale,
                           const int *flags, void *scratch, hggcStream_t stream) {
    using namespace flashqla_small;
    auto *chunks = static_cast<Chunk *>(scratch);
    auto *carry = T > Window ? reinterpret_cast<float *>(chunks + (Window / 32) * Hg) : nullptr;
    for (int begin = 0; begin < T; begin += Window) {
        const int n = T - begin < Window ? T - begin : Window;
        const int qk_offset = begin * Hg * 128, v_offset = begin * H * 128;
        if (H == 6 && (reinterpret_cast<uintptr_t>(a) & 15u) == 0) {
            prepare6<<<n / 32 * Hg, 128, 0, stream>>>(
                chunks, static_cast<const E *>(q) + qk_offset,
                static_cast<const E *>(k) + qk_offset, static_cast<const E *>(a) + begin * H * 32,
                beta + begin * H, g + begin * H, scale);
        } else {
            prepare<<<n / 32 * Hg, 128, 0, stream>>>(chunks, static_cast<const E *>(q) + qk_offset,
                                                     static_cast<const E *>(k) + qk_offset,
                                                     static_cast<const E *>(a) + begin * H * 32,
                                                     beta + begin * H, g + begin * H, H, Hg, scale);
        }
        auto run = [&]<bool BF, bool SplitK, bool Windowed>() {
            constexpr int width = SplitK ? 16 : 32;
            constexpr int threads = SplitK ? 128 : 64;
            constexpr int smem = 2 * sizeof(Stage<width>) +
                                 (SplitK ? 2 * OutputWords * sizeof(unsigned) : 0);
            static_assert(smem <= 64 * 1024);
            fused_fwd_small<BF, SplitK, Windowed><<<48, threads, smem, stream>>>(
                static_cast<E *>(o) + v_offset, static_cast<const E *>(v) + v_offset, chunks, pool,
                ids, n, H, Hg, scale, flags, cu, slots, T, begin, carry);
        };
        auto dispatch = [&]<bool SplitK, bool Windowed>() {
            if (bf16)
                run.template operator()<true, SplitK, Windowed>();
            else
                run.template operator()<false, SplitK, Windowed>();
        };
        if (H == 6) {
            if (carry)
                dispatch.template operator()<true, true>();
            else
                dispatch.template operator()<true, false>();
        } else {
            if (carry)
                dispatch.template operator()<false, true>();
            else
                dispatch.template operator()<false, false>();
        }
    }
}
