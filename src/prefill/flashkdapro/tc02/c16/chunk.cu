// SPDX-License-Identifier: BSD-3-Clause AND MIT
// PpuKDA 68c87165, generated C16 recipe, separate namespaces for ODR safety.
#include "launch.h"
#include "prepare.cuh"
#include "scan.cuh"

namespace ppukda {
using Args = pla_c16_bf16::Arguments;
using B = cutlass::bfloat16_t;
constexpr int Stages = 2;
constexpr bool Direct = false;
constexpr int BlocksPerUnit = 4;
template <int Rows> constexpr int Threads = 32 * (Rows / 16 + 2);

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
    __shared__ pla_c16_bf16::RecurrenceStorage<Rows, Stages> storage;
    const int seq = blockIdx.x / (128 / Rows);
    const int slice = blockIdx.x % (128 / Rows);
    if (standalone(a, seq, blockIdx.y)) return;
    const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    const int nt = (eos - bos + 15) / 16;
    const int tile = pla_c16_bf16::serial_tile_base(a, seq, bos, eos);
    const int t = int(threadIdx.x);
    bool flagged = false;
    for (int i = t; i < nt; i += Threads<Rows>) {
        auto* slot = a.ws + (int64_t(blockIdx.y) * a.tiles + tile + i) * flashkda::WS_SLOT_UNITS;
        flagged |= (*reinterpret_cast<const int32_t*>(slot + flashkda::WS_OFF_CONDITION_U) & 1) != 0;
    }
    const bool any = __any_sync(0xffffffff, flagged);
    if ((t & 31) == 0) storage.nonzero[t/32] = int(any);
    __syncthreads();
    int repair = 0;
    #pragma unroll
    for (int i = 0; i < Threads<Rows>/32; ++i) repair |= storage.nonzero[i];
    // Retain an independent uncomplicated pipeline for unflagged inputs.
    if (repair)
        pla_c16_bf16::recurrence_body<Rows, Stages, 1, false, true, Direct>(a, storage, seq, slice);
    else
        pla_c16_bf16::recurrence_body<Rows, Stages, 1, false, false, Direct>(a, storage, seq, slice);
}
template <int Rows>
__global__ __launch_bounds__(Threads<Rows>, BlocksPerUnit) void windows(Args a) {
    if (standalone(a, blockIdx.x / (128 / Rows), blockIdx.y)) return;
    __shared__ pla_c16_bf16::RecurrenceStorage<Rows, Stages> storage;
    pla_c16_bf16::recurrence_body<Rows, Stages, 1, false, true, false, false, true>(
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
    const int len = a.cu ? a.cu[seq+1] - a.cu[seq] : a.tokens / a.sequences;
    const int count = pla_c16_bf16::window_count(a, (len + 15) / 16);
    if (count <= 1) return;
    __shared__ pla_c16_bf16::RecurrenceStorage<Rows, Stages> storage;
    const int t = int(threadIdx.x);
    constexpr int Vecs = Rows * 128 / 4;
    const int stride = a.heads * 128 * 128 / 4;
    const auto* states = reinterpret_cast<const uint4*>(a.boundaries)
        + (2 * seq * a.parts + 1) * stride + (head * Slices + slice) * Vecs;
    unsigned diff = 0;
    for (int i = t; i < (count - 1) * Vecs; i += Threads<Rows>) {
        const int off = 2 * (i / Vecs) * stride + i % Vecs;
        const uint4 x = states[off], y = states[off + stride];
        diff |= (x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w);
    }
    const bool mismatch = __any_sync(0xffffffff, diff != 0);
    if ((t & 31) == 0) storage.nonzero[t / 32] = int(mismatch);
    __syncthreads();
    int replay = 0;
    #pragma unroll
    for (int i = 0; i < Threads<Rows>/32; ++i) replay |= storage.nonzero[i];
    if (replay) {
        pla_c16_bf16::recurrence_body<Rows, Stages, 1, false, true, Direct>(a, storage, seq, slice);
    } else {
        const int slot = a.output_indices ? a.output_indices[seq] : seq;
        if (slot < 0) return;
        auto* dst = reinterpret_cast<uint4*>(a.final)
            + int64_t(slot) * stride + (head * Slices + slice) * Vecs;
        for (int i = t; i < Vecs; i += Threads<Rows>) dst[i] = states[2*(count-1)*stride + i];
    }
}
} // namespace ppukda

int flashkda::launch_ppukda_c16(const ConditionedArguments& args, hggcStream_t stream,
                      void* workspace, int tiles, float* scratch) {
    using namespace ppukda;
    static_assert(flashkda::WS_SLOT_UNITS == 7040);
    const int heads = args.heads, n = args.sequences, tokens = args.tokens;
    const int32_t* cu = args.cu;
    int* prefix = (n > 1 && (!cu || n > 16
        || int64_t(n - 1) * heads * (int64_t(tiles) + 2 * n) > 16384))
        ? reinterpret_cast<int*>(static_cast<B*>(workspace)
        + int64_t(heads) * tiles * flashkda::WS_SLOT_UNITS) : nullptr;
    if (prefix) pla_c16_bf16_prepare::build_prefix<<<1, 32, 0, stream>>>(
        cu, prefix, n, tokens, false);
    // Independent chunks produce the triangular solve and decayed factors.
    pla_c16_bf16_prepare::prepare<false, true, 256, true>
        <<<dim3(tiles, heads), 256, 0, stream>>>(
            static_cast<const B*>(args.q), static_cast<const B*>(args.k), static_cast<const B*>(args.g),
            static_cast<const B*>(args.beta), args.a_log, args.dt_bias, float(args.scale), -7.213475204444817f,
            tokens, heads, n, tiles, args.beta_stride, args.q_stride, args.k_stride, cu, prefix,
            static_cast<B*>(workspace), nullptr, nullptr, nullptr, args, true, false);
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
    a.v = static_cast<const B*>(args.v); a.ws = static_cast<const B*>(workspace);
    a.out = static_cast<B*>(args.out); a.initial = args.initial_state; a.final = args.final_state;
    a.input_indices = a.output_indices = args.indices;
    a.cu = cu; a.tokens = tokens; a.heads = heads; a.sequences = n;
    a.tiles = tiles; a.v_stride = args.v_stride; a.fp32 = true;
    a.repair = args; a.tile_prefix = prefix;
    if (scratch) {
        constexpr int R = 32;
        a.parts = flashkda::c16_parts(tokens, heads, n);
        a.boundaries = scratch;
        ppukda::windows<R><<<dim3(n * (128/R), heads, a.parts), Threads<R>, 0, stream>>>(a);
        const auto err = hggcGetLastError();
        if (err != hggcSuccess) return int(err);
        ppukda::verify<R><<<dim3(n * (128/R), heads), Threads<R>, 0, stream>>>(a);
        return int(hggcGetLastError());
    }
    // Each value slice retains an FP32 master and scans its own chunk factors.
    // Only a single sequence guarantees equal scan lengths across the grid.
    // Estimate waves at the launch target, assuming factor sharing reduces
    // the cost of a wide CTA to 9/5 of the cost of a narrow CTA.
    constexpr int slots = 39 * BlocksPerUnit;
    const int64_t waves32 = (int64_t(heads) * (128 / 32) + slots - 1) / slots;
    const int64_t waves64 = (int64_t(heads) * (128 / 64) + slots - 1) / slots;
    if (n == 1 && 5 * waves32 < 9 * waves64) {
        ppukda::scan<32><<<dim3(n * (128 / 32), heads), Threads<32>, 0, stream>>>(a);
    } else {
        ppukda::scan<64><<<dim3(n * (128 / 64), heads), Threads<64>, 0, stream>>>(a);
    }
    return int(hggcGetLastError());
}
