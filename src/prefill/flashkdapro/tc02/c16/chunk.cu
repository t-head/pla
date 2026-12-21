// SPDX-License-Identifier: BSD-3-Clause AND MIT
// TC02 chunkwise FlashKDA. Adapted from the PpuKDA C16 recipe (68c87165).

#include "launch.h"
#include "prepare.cuh"
#include "scan.cuh"

namespace flashkda::c16 {
using Args = consumer::Arguments;
using Element = cutlass::bfloat16_t;
constexpr int Stages = 2;
constexpr bool Direct = false;
constexpr int BlocksPerUnit = 4;
constexpr int ComputeUnits = 39;
template <int Rows> constexpr int Threads = 32 * consumer::ScanWarps<Rows>;

// Estimate independent work in units of a full 128-value head. Splitting
// 32 -> 16 doubles factor traffic but keeps the same total warp count.
// Use it only for balanced work that still fits in one target wave.
inline int slice_rows(const Args& a, int groups_per_head) {
    const bool balanced = a.sequences == 1;
    const int64_t groups = int64_t(groups_per_head) * a.heads;
    constexpr int slots = ComputeUnits * BlocksPerUnit;
    // The compact V copy uses 16-byte packets. Retain the tensor loader
    // when the base or any subsequent token may be misaligned.
    if (balanced && groups * (128 / 16) <= slots &&
        (reinterpret_cast<uintptr_t>(a.v) & 15) == 0 && a.v_stride % 8 == 0)
        return 16;

    // Require at least two CTAs per CU even for packed requests. Only
    // compare whole waves when the scans have comparable lengths.
    const int64_t blocks64 = groups * (128 / 64);
    if (blocks64 < 2 * ComputeUnits) return 32;
    if (balanced) {
        const int64_t waves32 = (2 * blocks64 + slots - 1) / slots;
        const int64_t waves64 = (blocks64 + slots - 1) / slots;
        if (5 * waves32 < 9 * waves64) return 32;
    }
    return 64;
}

// A repaired head is owned by exactly one path, including the empty
// identity. Reuse the same predicate as the standalone FP64 kernel.
CUTE_DEVICE bool standalone(const Args& a, int seq, int head) {
    if (!a.repair.repair_counts) return false;
    const int count = a.repair.repair_counts[seq * a.heads + head];
    const int len = a.cu[seq + 1] - a.cu[seq];
    return len == 0 || (count > 0 && !flashkda::conditioned::dense_mma_repair(len, count));
}

template <int Rows>
__global__ __launch_bounds__(Threads<Rows>, BlocksPerUnit) void scan(Args a) {
    __shared__ consumer::RecurrenceStorage<Rows, Stages> storage;
    const int seq = blockIdx.x / (128 / Rows);
    const int slice = blockIdx.x % (128 / Rows);
    if (standalone(a, seq, blockIdx.y)) return;
    const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    const int nt = (eos - bos + 15) / 16;
    const int tile = consumer::serial_tile_base(a, seq, bos, eos);
    const int t = int(threadIdx.x);
    bool flagged = false;
    for (int i = t; i < nt; i += Threads<Rows>) {
        auto* slot = a.ws + (int64_t(blockIdx.y) * a.tiles + tile + i) * flashkda::WS_SLOT_UNITS;
        flagged |= (*reinterpret_cast<const int32_t*>(slot + flashkda::WS_OFF_CONDITION_U) & 1) != 0;
    }
    const bool any = __any_sync(0xffffffff, flagged);
    if ((t & 31) == 0) storage.nonzero[t / 32] = int(any);
    __syncthreads();
    int repair = 0;
    CUTE_UNROLL
    for (int i = 0; i < Threads<Rows> / 32; ++i) repair |= storage.nonzero[i];
    // Retain an independent uncomplicated pipeline for unflagged inputs.
    if (repair)
        consumer::recurrence_body<Rows, Stages, 1, false, true, Direct>(a, storage, seq, slice);
    else
        consumer::recurrence_body<Rows, Stages, 1, false, false, Direct>(a, storage, seq, slice);
}
template <int Rows>
__global__ __launch_bounds__(Threads<Rows>, BlocksPerUnit) void windows(Args a) {
    if (standalone(a, blockIdx.x / (128 / Rows), blockIdx.y)) return;
    __shared__ consumer::RecurrenceStorage<Rows, Stages> storage;
    consumer::recurrence_body<Rows, Stages, 1, false, true, false, false, true>(
        a, storage, blockIdx.x / (128 / Rows), blockIdx.x % (128 / Rows));
}

// A CTA verifies all boundaries for its disjoint V slice. Equality of
// consecutive FP32 carries proves correctness by induction, including the
// rounded MMA view. On mismatch recompute from the untouched input slot.
template <int Rows>
__global__ __launch_bounds__(Threads<Rows>, BlocksPerUnit) void verify(Args a) {
    constexpr int Slices = 128 / Rows;
    const int seq = blockIdx.x / Slices, slice = blockIdx.x % Slices, head = blockIdx.y;
    if (standalone(a, seq, head)) return;
    const int len = a.cu ? a.cu[seq + 1] - a.cu[seq] : a.tokens / a.sequences;
    const int count = consumer::window_count(a, (len + 15) / 16);
    if (count <= 1) return;
    __shared__ consumer::RecurrenceStorage<Rows, Stages> storage;
    const int t = int(threadIdx.x);
    constexpr int Vecs = Rows * 128 / 4;
    constexpr int Step = Threads<Rows>;
    constexpr int Steps = Vecs / Step;
    constexpr int Half = Steps / 2;
    const int stride = a.heads * 128 * 128 / 4;
    const int64_t stride2 = int64_t(stride) * 2;
    const int slice_off = (head * Slices + slice) * Vecs + t;
    const int slot = a.output_indices ? a.output_indices[seq] : seq;
    const uint4* __restrict__ p = reinterpret_cast<const uint4*>(a.boundaries)
        + (int64_t(2 * seq) * a.parts + 1) * stride + slice_off;
    const uint4* __restrict__ q = p + stride;
    uint4 cx[Half], cy[Half], nx[Half], ny[Half];
    CUTE_UNROLL
    for (int k = 0; k < Half; ++k) { cx[k] = p[k * Step]; cy[k] = q[k * Step]; }
    unsigned d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int w = 2; w < count; ++w) {
        CUTE_UNROLL
        for (int k = 0; k < Half; ++k) { nx[k] = p[(Half + k) * Step]; ny[k] = q[(Half + k) * Step]; }
        CUTE_UNROLL
        for (int k = 0; k < Half; ++k) {
            d0 |= cx[k].x ^ cy[k].x; d1 |= cx[k].y ^ cy[k].y;
            d2 |= cx[k].z ^ cy[k].z; d3 |= cx[k].w ^ cy[k].w;
        }
        p += stride2;
        q += stride2;
        CUTE_UNROLL
        for (int k = 0; k < Half; ++k) { cx[k] = p[k * Step]; cy[k] = q[k * Step]; }
        CUTE_UNROLL
        for (int k = 0; k < Half; ++k) {
            d0 |= nx[k].x ^ ny[k].x; d1 |= nx[k].y ^ ny[k].y;
            d2 |= nx[k].z ^ ny[k].z; d3 |= nx[k].w ^ ny[k].w;
        }
    }
    CUTE_UNROLL
    for (int k = 0; k < Half; ++k) { nx[k] = p[(Half + k) * Step]; ny[k] = q[(Half + k) * Step]; }
    CUTE_UNROLL
    for (int k = 0; k < Half; ++k) {
        d0 |= cx[k].x ^ cy[k].x; d1 |= cx[k].y ^ cy[k].y;
        d2 |= cx[k].z ^ cy[k].z; d3 |= cx[k].w ^ cy[k].w;
    }
    p += stride2;
    uint4 last[Steps];
    if (slot >= 0) {
        CUTE_UNROLL
        for (int k = 0; k < Steps; ++k) last[k] = p[k * Step];
    }
    CUTE_UNROLL
    for (int k = 0; k < Half; ++k) {
        d0 |= nx[k].x ^ ny[k].x; d1 |= nx[k].y ^ ny[k].y;
        d2 |= nx[k].z ^ ny[k].z; d3 |= nx[k].w ^ ny[k].w;
    }
    const bool mismatch = __any_sync(0xffffffff, (d0 | d1 | d2 | d3) != 0);
    if ((t & 31) == 0) storage.nonzero[t / 32] = int(mismatch);
    __syncthreads();
    int replay = 0;
    CUTE_UNROLL
    for (int i = 0; i < Threads<Rows> / 32; ++i) replay |= storage.nonzero[i];
    if (replay) {
        consumer::recurrence_body<Rows, Stages, 1, false, true, Direct>(a, storage, seq, slice);
    } else if (slot >= 0) {
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(a.final)
            + int64_t(slot) * stride + slice_off;
        CUTE_UNROLL
        for (int k = 0; k < Steps; ++k) dst[k * Step] = last[k];
    }
}
} // namespace flashkda::c16

int flashkda::launch_c16(const ConditionedArguments& args, hggcStream_t stream,
                          void* workspace, int tiles, float* scratch) {
    using namespace c16;
    static_assert(flashkda::WS_SLOT_UNITS == 7040);
    const int heads = args.heads, n = args.sequences, tokens = args.tokens;
    const int32_t* cu = args.cu;
    int* prefix = (n > 1 && (!cu || n > 16
        || int64_t(n - 1) * heads * (int64_t(tiles) + 2 * n) > 16384))
        ? reinterpret_cast<int*>(static_cast<Element*>(workspace)
        + int64_t(heads) * tiles * flashkda::WS_SLOT_UNITS) : nullptr;
    if (prefix) {
        producer::build_prefix<<<1, 32, 0, stream>>>(cu, prefix, n, tokens, false);
    }
    // Independent chunks produce the triangular solve and decayed factors.
    producer::prepare<false, true, 256, true>
        <<<dim3(tiles, heads), 256, 0, stream>>>(
            static_cast<const Element*>(args.q), static_cast<const Element*>(args.k),
            static_cast<const Element*>(args.g), static_cast<const Element*>(args.beta),
            args.a_log, args.dt_bias, float(args.scale), -7.213475204444817f,
            tokens, heads, n, tiles, args.beta_stride, args.q_stride, args.k_stride, cu, prefix,
            static_cast<Element*>(workspace), nullptr, nullptr, nullptr, args, true, false);
    if (args.repair_counts) {
        // Count mandatory bits only. All in-place slots still contain the
        // original input. Repaired heads bypass scan, windows and verify.
        flashkda::launch_conditioned_workspace_snapshot(args, workspace, tiles,
            args.repair_counts, nullptr, stream, {}, true, true);
        flashkda::launch_conditioned_repair(args, args.repair_counts, nullptr, stream);
        const auto err = hggcGetLastError();
        if (err != hggcSuccess) return int(err);
    }
    Args a{};
    a.v = static_cast<const Element*>(args.v);
    a.ws = static_cast<const Element*>(workspace);
    a.out = static_cast<Element*>(args.out);
    a.initial = args.initial_state;
    a.final = args.final_state;
    a.input_indices = a.output_indices = args.indices;
    a.cu = cu;
    a.tokens = tokens;
    a.heads = heads;
    a.sequences = n;
    a.tiles = tiles;
    a.v_stride = args.v_stride;
    a.fp32 = true;
    a.repair = args;
    a.tile_prefix = prefix;
    if (scratch) {
        a.parts = flashkda::c16_parts(tokens, heads, n);
        a.boundaries = scratch;
        // Only count extra windows for a single sequence. Packed lengths
        // are device-resident and some requests may use just one part.
        const int chunks = int((int64_t(tokens) + 15) / 16);
        const int groups = n == 1 ? std::max(1, std::min(a.parts, chunks / 16)) : n;
        const int rows = slice_rows(a, groups);
        const dim3 grid(n * (128 / rows), heads, a.parts);
        if (rows == 16)
            c16::windows<16><<<grid, Threads<16>, 0, stream>>>(a);
        else if (rows == 32)
            c16::windows<32><<<grid, Threads<32>, 0, stream>>>(a);
        else
            c16::windows<64><<<grid, Threads<64>, 0, stream>>>(a);
        const auto err = hggcGetLastError();
        if (err != hggcSuccess) return int(err);
        // Boundaries are dense [head, value, key] regardless of producer
        // width. Keep the original comparison and replay granularity.
        constexpr int R = 32;
        c16::verify<R><<<dim3(n * (128 / R), heads), Threads<R>, 0, stream>>>(a);
        return int(hggcGetLastError());
    }
    // Amortize the narrow scan's duplicate factor loads over at least 16 tiles.
    // Keep factor sharing when even one 32-row CTA per CU is out of reach.
    int rows = slice_rows(a, n);
    if (rows == 16 && (int64_t(heads) * (128 / 32) < ComputeUnits || tokens < 16 * 16))
        rows = 32;
    const dim3 grid(n * (128 / rows), heads);
    if (rows == 16)
        c16::scan<16><<<grid, Threads<16>, 0, stream>>>(a);
    else if (rows == 32)
        c16::scan<32><<<grid, Threads<32>, 0, stream>>>(a);
    else
        c16::scan<64><<<grid, Threads<64>, 0, stream>>>(a);
    return int(hggcGetLastError());
}
