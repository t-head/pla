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

template <int Rows>
__global__ __launch_bounds__(Threads<Rows>, BlocksPerUnit) void scan(Args a) {
    __shared__ pla_c16_bf16::RecurrenceStorage<Rows, Stages> storage;
    pla_c16_bf16::recurrence_body<Rows, Stages, 1, false, false, Direct>(
        a, storage, blockIdx.x / (128 / Rows), blockIdx.x % (128 / Rows));
}
} // namespace ppukda

int flashkda::launch_ppukda_c16(const ConditionedArguments& args, hggcStream_t stream,
                      void* workspace, int tiles) {
    using namespace ppukda;
    static_assert(flashkda::WS_SLOT_UNITS == 7040);
    const int heads = args.heads, n = args.sequences, tokens = args.tokens;
    const int32_t* cu = args.cu;
    int* prefix = n > 1 ? reinterpret_cast<int*>(static_cast<B*>(workspace)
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
    Args a{};
    a.v = static_cast<const B*>(args.v); a.ws = static_cast<const B*>(workspace);
    a.out = static_cast<B*>(args.out); a.initial = args.initial_state; a.final = args.final_state;
    a.input_indices = a.output_indices = args.indices;
    a.cu = cu; a.tokens = tokens; a.heads = heads; a.sequences = n;
    a.tiles = tiles; a.v_stride = args.v_stride; a.fp32 = true;
    a.repair = args; a.tile_prefix = prefix;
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
