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

namespace flashkda::dim64 {

__global__ __launch_bounds__(256)
void gather_state_slots_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ indices,
    int slots, int heads,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    const int seq = blockIdx.x;
    const int head = blockIdx.y;
    const int slot = indices ? indices[seq] : seq;
    const bool valid = slot >= 0 && slot < slots;
    float* out = dst + (int64_t(seq) * heads + head) * (128 * 64);
    const int64_t base = valid ? (int64_t(slot) * s0 + int64_t(head) * s1) : 0;
    for (int idx = threadIdx.x; idx < 128 * 64; idx += blockDim.x) {
        if (valid) {
            const int r = idx >> 6;
            const int c = idx & 63;
            out[idx] = src[base + int64_t(r) * s2 + int64_t(c) * s3];
        } else {
            out[idx] = 0.0f;
        }
    }
#endif
}

__global__ __launch_bounds__(256)
void scatter_state_slots_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ indices,
    int slots, int heads,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    const int seq = blockIdx.x;
    const int head = blockIdx.y;
    const int slot = indices ? indices[seq] : seq;
    if (slot < 0 || slot >= slots) return;
    const float* in = src + (int64_t(seq) * heads + head) * (128 * 64);
    const int64_t base = int64_t(slot) * d0 + int64_t(head) * d1;
    for (int idx = threadIdx.x; idx < 128 * 64; idx += blockDim.x) {
        const int r = idx >> 6;
        const int c = idx & 63;
        dst[base + int64_t(r) * d2 + int64_t(c) * d3] = in[idx];
    }
#endif
}

__global__ __launch_bounds__(256)
void gather_conv_pool_slots_kernel(
    const BF16* __restrict__ src,
    BF16* __restrict__ dst,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ cu,
    const bool* __restrict__ has_init,
    int slots, int channels,
    int64_t s0, int64_t s1) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    const int seq = blockIdx.x;
    const int row = blockIdx.y;
    const bool nonempty = !cu || cu[seq] < cu[seq + 1];
    const int slot = indices ? indices[seq] : seq;
    const bool valid = nonempty && slot >= 0 && slot < slots && (!has_init || has_init[seq]);
    BF16* out = dst + (int64_t(seq) * 3 + row) * channels;
    const int64_t base = valid ? (int64_t(slot) * s0 + int64_t(row) * s1) : 0;
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        out[c] = valid ? src[base + c] : BF16(0.0f);
    }
#endif
}

__global__ __launch_bounds__(256)
void scatter_conv_pool_slots_kernel(
    const BF16* __restrict__ src,
    BF16* __restrict__ dst,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ cu,
    int slots, int channels,
    int64_t d0, int64_t d1) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    const int seq = blockIdx.x;
    const int row = blockIdx.y;
    if (cu && cu[seq] >= cu[seq + 1]) return;
    const int slot = indices ? indices[seq] : seq;
    if (slot < 0 || slot >= slots) return;
    const BF16* in = src + (int64_t(seq) * 3 + row) * channels;
    BF16* out = dst + int64_t(slot) * d0 + int64_t(row) * d1;
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        out[c] = in[c];
    }
#endif
}

} // namespace flashkda::dim64

int flashkda::launch_dim64_gather_state_slots(
    const float* src, float* dst, const int32_t* indices,
    int sequences, int slots, int heads,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    hggcStream_t stream) {
    if (sequences <= 0 || heads <= 0) return int(hggcSuccess);
    dim64::gather_state_slots_kernel<<<dim3(sequences, heads), 256, 0, stream>>>(
        src, dst, indices, slots, heads, s0, s1, s2, s3);
    return int(hggcGetLastError());
}

int flashkda::launch_dim64_scatter_state_slots(
    const float* src, float* dst, const int32_t* indices,
    int sequences, int slots, int heads,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    hggcStream_t stream) {
    if (sequences <= 0 || heads <= 0) return int(hggcSuccess);
    dim64::scatter_state_slots_kernel<<<dim3(sequences, heads), 256, 0, stream>>>(
        src, dst, indices, slots, heads, d0, d1, d2, d3);
    return int(hggcGetLastError());
}

int flashkda::launch_dim64_gather_conv_pool_slots(
    const void* src, void* dst, const int32_t* indices,
    const int32_t* cu, const bool* has_init,
    int sequences, int slots, int channels,
    int64_t s0, int64_t s1,
    hggcStream_t stream) {
    if (sequences <= 0 || channels <= 0) return int(hggcSuccess);
    dim64::gather_conv_pool_slots_kernel<<<dim3(sequences, 3), 256, 0, stream>>>(
        static_cast<const dim64::BF16*>(src), static_cast<dim64::BF16*>(dst),
        indices, cu, has_init, slots, channels, s0, s1);
    return int(hggcGetLastError());
}

int flashkda::launch_dim64_scatter_conv_pool_slots(
    const void* src, void* dst, const int32_t* indices,
    const int32_t* cu,
    int sequences, int slots, int channels,
    int64_t d0, int64_t d1,
    hggcStream_t stream) {
    if (sequences <= 0 || channels <= 0) return int(hggcSuccess);
    dim64::scatter_conv_pool_slots_kernel<<<dim3(sequences, 3), 256, 0, stream>>>(
        static_cast<const dim64::BF16*>(src), static_cast<dim64::BF16*>(dst),
        indices, cu, slots, channels, d0, d1);
    return int(hggcGetLastError());
}
