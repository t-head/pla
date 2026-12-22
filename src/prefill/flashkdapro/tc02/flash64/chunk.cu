// SPDX-License-Identifier: BSD-3-Clause AND MIT
// TC02 KDA prefill with 64 key channels and 128 value channels.
#include "launch.h"
#include "prepare.cuh"
#include "scan.cuh"

namespace flashkda::flash64 {
constexpr int Stages = 4;
template <int Rows> constexpr int Threads = 32 * (Rows / 16 + 2);

// The tile flags are immutable after prepare. Reduce exactly the live
// flags in this head before opening the pipeline, including packed tails.
template <int Rows>
__global__ __launch_bounds__(Threads<Rows>, 4) void scan(Arguments args) {
    __shared__ Storage<Rows, Stages> storage;
    const auto& a = args.desc;
    const int seq = blockIdx.x / (128 / Rows);
    const int slice = blockIdx.x % (128 / Rows);
    const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    const int count = (eos - bos + 15) / 16;
    const int tid = threadIdx.x;
    const auto* flags = repair_flags(args.ws, args.tiles, a.heads)
        + int64_t(blockIdx.y) * args.tiles + (seq ? (bos + 15) / 16 : 0);
    // Every warp votes over the same immutable sequence. In particular,
    // a flagged tile switches all three roles to the repair-aware scan.
    int bits = 0;
    for (int i = tid & 31; i < count; i += 32) bits |= flags[i];
    const bool repair = __any_sync(0xffffffff, bits != 0);
    if (repair) recurrence<Rows, Stages, true>(args, storage, seq, slice);
    else recurrence<Rows, Stages, false>(args, storage, seq, slice);
}

} // namespace flashkda::flash64

int flashkda::launch_flash64(const ConditionedArguments& a, hggcStream_t stream,
                             void* workspace, int tiles, float*) {
    using namespace flash64;
    if (!workspace || tiles <= 0 || a.sequences < 1 || a.sequences > 2 ||
            !a.state_fp32 || a.lower_bound != -5.) return -1;
    auto* slots = static_cast<Slot*>(workspace);
    prepare<<<dim3(tiles, a.heads), 128, 0, stream>>>(a, slots, tiles);
    Arguments args{a, slots, tiles};
    constexpr int ComputeUnits = 39;
    const int groups = a.heads * a.sequences;
    // Keep complete sequence history within each independent value slice.
    // Prefer two CTAs per CU for 64 rows. Use 32 rows as soon as
    // their four slices per sequence-head can cover all CUs.
    if (groups >= ComputeUnits) {
        scan<64><<<dim3(2 * a.sequences, a.heads), Threads<64>, 0, stream>>>(args);
    } else if (4 * groups >= ComputeUnits) {
        scan<32><<<dim3(4 * a.sequences, a.heads), Threads<32>, 0, stream>>>(args);
    } else {
        scan<16><<<dim3(8 * a.sequences, a.heads), Threads<16>, 0, stream>>>(args);
    }
    return int(hggcGetLastError());
}
