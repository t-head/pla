/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

// PPU1.0/1.1 host launch policy. Device traits are still selected independently
// from __HGGC_ARCH__ for every image emitted into the fat binary.
#define FLASHQLA_KKT_NAMESPACE flashqla_kkt_tc01
#define FLASHQLA_KKT_KERNEL kkt_solve_cute_kernel_tc01
#define FLASHQLA_KKT_LAUNCHER launch_kkt_solve_cute_tc01_baseline
#define FLASHQLA_KKT_HOST_ARCH_100 1
#include "kkt_solve_cute_impl.cuh"
#include "packed_coefficients_tc01.cuh"

namespace flashqla_kkt_tc01 {
constexpr int triple_gram_offset = 32 * 128 * 2;
constexpr int triple_beta_offset = triple_gram_offset + 32 * 33 * 4;
constexpr int triple_smem_bytes = triple_beta_offset + 3 * 32 * 4;
static_assert(triple_smem_bytes == 12800);

#if defined(FLASHQLA_ARCH_100)
// One thread owns a column of the triangular inverse, with compile-time
// indices so the compiler can scalarize all its live FP32 entries. Each
// residue chain uses the same k order as a four-lane baseline subgroup.
// Starting at zero instead of col rotates the four partials. Opposite
// residues still meet first in the reduction tree.
template <int Row, typename E>
__device__ __forceinline__ void solve_three_row(
    E* out, int pitch, int col, float (&a)[32],
    const float* gram, const float* b, int actual) {
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
    CUTE_UNROLL
    for (int k = 0; k < Row; k += 4) {
        p0 = fmaf(gram[Row * 33 + k], a[k], p0);
        if (k + 1 < Row) p1 = fmaf(gram[Row * 33 + k + 1], a[k + 1], p1);
        if (k + 2 < Row) p2 = fmaf(gram[Row * 33 + k + 2], a[k + 2], p2);
        if (k + 3 < Row) p3 = fmaf(gram[Row * 33 + k + 3], a[k + 3], p3);
    }
    const float x = -(((p0 + p2) + (p1 + p3)) * b[Row]);
    a[Row] = col < Row ? x : (col == Row ? 1.f : 0.f);
    if (Row < actual)
        out[Row * pitch + col] = fq::float_to_element<E>(a[Row]);
    if constexpr (Row < 31)
        solve_three_row<Row + 1>(out, pitch, col, a, gram, b, actual);
}

// The half-warps independently solve the two diagonal 16x16 systems.
// For rows 16..31, columns 16..31, all contributions from k<16 are
// identically zero. Preserve four FP32 FMA chains and the reduction tree.
template <int R, typename E>
__device__ __forceinline__ void diag_pair(
    E* out, int pitch, int lane, float (&d)[16],
    const float* gram, const float* b, int actual) {
    const int off = lane & 16, col = lane & 15;
    const float* g = gram + (off + R) * 33 + off;
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
    CUTE_UNROLL
    for (int k = 0; k < R; k += 4) {
        p0 = fmaf(g[k], d[k], p0);
        if (k + 1 < R) p1 = fmaf(g[k + 1], d[k + 1], p1);
        if (k + 2 < R) p2 = fmaf(g[k + 2], d[k + 2], p2);
        if (k + 3 < R) p3 = fmaf(g[k + 3], d[k + 3], p3);
    }
    const float z = -(((p0 + p2) + (p1 + p3)) * b[off + R]);
    d[R] = col < R ? z : (col == R ? 1.f : 0.f);
    if (R < actual)
        out[R * pitch + lane] = fq::float_to_element<E>(off ? 0.f : d[R]);
    if constexpr (R < 15)
        diag_pair<R + 1>(out, pitch, lane, d, gram, b, actual);
}

// For the lower left corner, lane c holds even-indexed pivots and c+16
// holds odd-indexed pivots of the same column c. One shuffle
// preserves the original reduction order by merging (p0+p2) and (p1+p3) at each row.
template <int R, typename E>
__device__ __forceinline__ void corner_row(
    E* out, int pitch, int lane, const float (&d)[16], float (&a)[16],
    const float* gram, const float* b, int actual, float prev) {
    const int odd = lane >> 4;
    const float* g = gram + R * 33 + odd;
    float p0 = 0.f, p2 = 0.f;
    CUTE_UNROLL
    for (int k = 0; k < R / 2; k += 2) {
        p0 = fmaf(g[2 * k], a[k], p0);
        if (k + 1 < R / 2) p2 = fmaf(g[2 * k + 2], a[k + 1], p2);
    }
    // Odd row: its immediate predecessor is the unpaired even pivot.
    if constexpr (R % 4 == 1) {
        if (!odd) p0 = fmaf(gram[R * 33 + R - 1], prev, p0);
    } else if constexpr (R % 4 == 3) {
        if (!odd) p2 = fmaf(gram[R * 33 + R - 1], prev, p2);
    }
    const float partial = p0 + p2;
    const float other = __shfl_xor_sync(0xffffffff, partial, 16);
    const float z = -((partial + other) * b[R]);
    if constexpr (R % 2)
        a[R / 2] = odd ? z : prev;
    if (R < actual)
        out[R * pitch + lane] = fq::float_to_element<E>(odd ? d[R - 16] : z);
    if constexpr (R < 31)
        corner_row<R + 1>(out, pitch, lane, d, a, gram, b, actual, z);
}

template <typename E>
__device__ __forceinline__ void solve_half_pair(
    E* out, int pitch, int lane, const float* gram, const float* b, int actual) {
    // Skipping structural zeros in the second diagonal block is valid
    // only for finite multipliers. Keep the original Inf * 0 / NaN * 0
    // propagation if the lower-left Gram block overflows.
    unsigned nonfinite = 0;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
        int row = 16 + (lane & 15), col = (lane >> 4) * 8 + i;
        unsigned bits = __float_as_uint(gram[row * 33 + col]);
        nonfinite |= (bits & 0x7f800000u) == 0x7f800000u;
    }
    if (__any_sync(0xffffffff, nonfinite)) {
        float full[32];
        solve_three_row<0>(out, pitch, lane, full, gram, b, actual);
        return;
    }

    float d[16], a[16];
    diag_pair<0>(out, pitch, lane, d, gram, b, actual);
    CUTE_UNROLL
    for (int k = 0; k < 8; ++k) {
        const float odd = __shfl_sync(0xffffffff, d[2 * k + 1], lane & 15);
        a[k] = (lane & 16) ? odd : d[2 * k];
    }
    corner_row<16>(out, pitch, lane, d, a, gram, b, actual, 0.f);
}

#endif

template <typename E, int H>
__global__ void __launch_bounds__(128, 6) kkt_solve_three_tc01_kernel(
    E* __restrict__ A, const E* __restrict__ K, const float* __restrict__ beta,
    const int* __restrict__ cu, int tokens) {
    static_assert(H == 6 || H == 12);
    constexpr int Hg = H / 3;
#if defined(FLASHQLA_ARCH_100)
    const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int kh = int(blockIdx.x) % Hg;
    const int head = kh * 3 + warp;
    const int start = cu[0] + (int(blockIdx.x) / Hg) * 32;
    const int actual = kkt_min(32, kkt_min(tokens, cu[1]) - start);
    if (actual <= 0) return;
    extern __shared__ __align__(16) char triple_tsm[];
    auto* tile = reinterpret_cast<E*>(triple_tsm);
    auto* gram = reinterpret_cast<float*>(triple_tsm + triple_gram_offset);
    auto* b = reinterpret_cast<float*>(triple_tsm + triple_beta_offset);
    kkt_load_k_tile_tc01<E>(
        tile, K + (int64_t(start) * Hg + kh) * 128, Hg * 128, actual, tx);
    kkt_aiu_commit();
    if (warp < 3)
        b[tx] = lane < actual ? beta[int64_t(start + lane) * H + head] : 0.f;
    kkt_aiu_wait_group<0>();
    __syncthreads();
    // All four warps produce the Gram tile. kkt_compute_head contains the
    // publication barrier and does not touch either inverse pointer on tc01.
    kkt_compute_head<E>(tile, b, gram, nullptr, nullptr, actual, tx, warp, lane);
    if (warp < 3) {
        E* out = A + (int64_t(start) * H + head) * 32;
        solve_half_pair(out, H * 32, lane, gram, b + warp * 32, actual);
    }
#endif
}
}  // namespace flashqla_kkt_tc01

void launch_kkt_solve_cute_tc01(
    const void* K, const float* beta, void* A, const int* cu_seqlens,
    const int* chunk_indices, int H, int Hg, int num_chunks, int num_tokens,
    int dtype_tag, int device_index, int num_cu, int sequences,
    hggcStream_t stream) {
    if (num_cu == 64 && dtype_tag != 0 && chunk_indices == nullptr && sequences == 1 &&
        ((H == 12 && Hg == 4) || (H == 6 && Hg == 2)) &&
        num_chunks > 0 && num_tokens >= 512 && num_tokens <= 131072 &&
        num_tokens % 32 == 0 && (reinterpret_cast<uintptr_t>(K) & 15u) == 0) {
        auto run = [&]<int Heads>() {
            flashqla_kkt_tc01::kkt_solve_three_tc01_kernel<__ppu_bfloat16, Heads>
                <<<num_chunks * Hg, 128, flashqla_kkt_tc01::triple_smem_bytes, stream>>>(
                    reinterpret_cast<__ppu_bfloat16*>(A),
                    reinterpret_cast<const __ppu_bfloat16*>(K), beta, cu_seqlens, num_tokens);
        };
        if (H == 6)
            run.template operator()<6>();
        else
            run.template operator()<12>();
        return;
    }
    launch_kkt_solve_cute_tc01_baseline(
        K, beta, A, cu_seqlens, chunk_indices, H, Hg, num_chunks,
        num_tokens, dtype_tag, device_index, num_cu, sequences, stream);
}
