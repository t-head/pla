// SPDX-License-Identifier: BSD-3-Clause AND MIT
// TC02 KDA prefill with 64 key channels and 128 value channels.
#include "launch.h"
#include "prepare.cuh"
#include "conv_prepare.cuh"
#include "scan.cuh"

namespace flashkda::dim64 {
constexpr int Stages = 4;
template <int Rows> constexpr int Threads = 32 * (Rows / 16 + 2);

// GPU inclusive prefix sum of ceil(seq_len / 16) for arbitrary batch size N > 2.
// Graph-replay safe: reads live device cu_seqlens with zero host sync.
__global__ __launch_bounds__(256)
void build_tile_prefix(const int32_t* cu, int32_t* prefix, int sequences) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    constexpr int Block = 256, Warps = Block / 32;
    __shared__ int32_t warp_sums[Warps];
    __shared__ int32_t carry;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) {
        prefix[0] = 0;
        carry = 0;
    }
    __syncthreads();
    for (int base = 0; base < sequences; base += Block) {
        const int idx = base + tid;
        int32_t val = (idx < sequences) ? max(0, (cu[idx + 1] - cu[idx] + 15) / 16) : 0;
        CUTE_UNROLL
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t n = __shfl_up_sync(0xffffffff, val, off);
            if (lane >= off) val += n;
        }
        if (lane == 31) warp_sums[warp] = val;
        __syncthreads();
        if (warp == 0) {
            int32_t w = (lane < Warps) ? warp_sums[lane] : 0;
            CUTE_UNROLL
            for (int off = 1; off < Warps; off <<= 1) {
                const int32_t n = __shfl_up_sync(0xffffffff, w, off);
                if (lane >= off) w += n;
            }
            if (lane < Warps) warp_sums[lane] = w;
        }
        __syncthreads();
        const int32_t block_carry = carry;
        const int32_t warp_off = (warp > 0) ? warp_sums[warp - 1] : 0;
        if (idx < sequences) prefix[idx + 1] = block_carry + warp_off + val;
        __syncthreads();
        if (tid == 0) carry = block_carry + warp_sums[Warps - 1];
        __syncthreads();
    }
#endif
}

CUTE_DEVICE bool has_flagged_tile(const Arguments& args, int seq) {
    const auto& a = args.desc;
    const int bos = a.cu ? a.cu[seq] : seq * (a.tokens / a.sequences);
    const int eos = a.cu ? a.cu[seq + 1] : (seq + 1) * (a.tokens / a.sequences);
    const int count = (eos - bos + 15) / 16;
    const int tid = threadIdx.x;
    const auto* flags = repair_flags(args.ws, args.tiles, a.heads)
        + int64_t(blockIdx.y) * args.tiles + sequence_tile_base(a, args.tile_prefix, seq);
    int bits = 0;
    for (int i = tid & 31; i < count; i += 32) bits |= flags[i];
    return __any_sync(0xffffffff, bits != 0);
}

// Fast BF16 scan. When EnableRepair is true, returns immediately on sequences
// that contain any flagged tile so scan_repair owns them cleanly.
template <int Rows, bool EnableRepair>
__global__ __launch_bounds__(Threads<Rows>, 4) void scan_fast(Arguments args) {
    __shared__ Storage<Rows, Stages> storage;
    const int seq = blockIdx.x / (128 / Rows);
    const int slice = blockIdx.x % (128 / Rows);
    if constexpr (EnableRepair) {
        if (has_flagged_tile(args, seq)) return;
    }
    recurrence<Rows, Stages, false>(args, storage, seq, slice);
}

// Dedicated MmaFP16 chunked scan for flagged sequences.
template <int Rows>
__global__ __launch_bounds__(Threads<Rows>, 4) void scan_repair(Arguments args) {
    __shared__ Fp16Storage<Rows> storage;
    const int seq = blockIdx.x / (128 / Rows);
    const int slice = blockIdx.x % (128 / Rows);
    if (!has_flagged_tile(args, seq)) return;
    recurrence_fp16<Rows>(args, storage, seq, slice);
}

template <bool EnableRepair>
static void launch_impl(const ConditionedArguments& a, hggcStream_t stream,
                        Slot* slots, int tiles) {
    int32_t* prefix = nullptr;
    if (a.cu && a.sequences > 2) {
        prefix = reinterpret_cast<int32_t*>(
            reinterpret_cast<char*>(slots) + size_t(tiles) * size_t(a.heads) * Dim64TileBytes);
        build_tile_prefix<<<1, 256, 0, stream>>>(a.cu, prefix, a.sequences);
    }
    prepare<EnableRepair><<<dim3(tiles, a.heads), 128, 0, stream>>>(a, slots, tiles, prefix);
    if constexpr (EnableRepair)
        prepare_repair<<<dim3(tiles, a.heads), 128, 0, stream>>>(a, slots, tiles, prefix);
    Arguments args{a, slots, tiles, prefix};
    constexpr int ComputeUnits = 39;
    const int64_t groups = int64_t(a.heads) * a.sequences;
    if (groups >= ComputeUnits) {
        scan_fast<64, EnableRepair><<<dim3(2 * a.sequences, a.heads), Threads<64>, 0, stream>>>(args);
        if constexpr (EnableRepair)
            scan_repair<64><<<dim3(2 * a.sequences, a.heads), Threads<64>, 0, stream>>>(args);
    } else if (4 * groups >= ComputeUnits) {
        scan_fast<32, EnableRepair><<<dim3(4 * a.sequences, a.heads), Threads<32>, 0, stream>>>(args);
        if constexpr (EnableRepair)
            scan_repair<32><<<dim3(4 * a.sequences, a.heads), Threads<32>, 0, stream>>>(args);
    } else {
        scan_fast<16, EnableRepair><<<dim3(8 * a.sequences, a.heads), Threads<16>, 0, stream>>>(args);
        if constexpr (EnableRepair)
            scan_repair<16><<<dim3(8 * a.sequences, a.heads), Threads<16>, 0, stream>>>(args);
    }
}

} // namespace flashkda::dim64

int flashkda::launch_dim64(const ConditionedArguments& a, hggcStream_t stream,
                             void* workspace, int tiles, float*, bool enable_repair) {
    using namespace dim64;
    if (!workspace || tiles <= 0 || a.sequences < 1 ||
            !a.state_fp32 || a.lower_bound != -5.) return -1;
    auto* slots = static_cast<Slot*>(workspace);
    if (enable_repair) launch_impl<true>(a, stream, slots, tiles);
    else launch_impl<false>(a, stream, slots, tiles);
    return int(hggcGetLastError());
}

int flashkda::launch_dim64_conv(const ConditionedArguments& a_in,
                                const Dim64ConvArguments& conv_in,
                                hggcStream_t stream,
                                void* workspace, int tiles) {
    using namespace dim64;
    if (!workspace || tiles <= 0 || a_in.sequences < 1 ||
            !a_in.state_fp32 || a_in.lower_bound != -5.) return -1;
    auto* slots = static_cast<Slot*>(workspace);
    const size_t base_bytes = size_t(tiles) * size_t(a_in.heads) * Dim64TileBytes;
    const size_t pfx_stride = ((size_t(a_in.sequences) + 1) * sizeof(int32_t) + 15) & ~size_t(15);
    int32_t* prefix = nullptr;
    if (a_in.cu && a_in.sequences > 2) {
        prefix = reinterpret_cast<int32_t*>(reinterpret_cast<char*>(workspace) + base_bytes);
        build_tile_prefix<<<1, 256, 0, stream>>>(a_in.cu, prefix, a_in.sequences);
    }
    const size_t v_conv_off = (base_bytes + pfx_stride + 127) & ~size_t(127);
    void* v_conv_ptr = reinterpret_cast<char*>(workspace) + v_conv_off;

    Dim64ConvArguments conv = conv_in;
    conv.v_conv = v_conv_ptr;

    ConditionedArguments a = a_in;
    a.v = v_conv_ptr;
    a.v_stride = int64_t(a.heads) * 128;

    conv_prepare<<<dim3(tiles, a.heads), 128, 0, stream>>>(
        a, conv, slots, tiles, prefix);

    Arguments args{a, slots, tiles, prefix};
    constexpr int ComputeUnits = 39;
    const int64_t groups = int64_t(a.heads) * a.sequences;
    if (groups >= ComputeUnits) {
        scan_fast<64, false><<<dim3(2 * a.sequences, a.heads), Threads<64>, 0, stream>>>(args);
    } else if (4 * groups >= ComputeUnits) {
        scan_fast<32, false><<<dim3(4 * a.sequences, a.heads), Threads<32>, 0, stream>>>(args);
    } else {
        scan_fast<16, false><<<dim3(8 * a.sequences, a.heads), Threads<16>, 0, stream>>>(args);
    }
    return int(hggcGetLastError());
}
