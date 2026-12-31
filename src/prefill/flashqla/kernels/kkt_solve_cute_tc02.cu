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

// PPU1.5 host launch policy. Device traits are still selected independently
// from __HGGC_ARCH__ for every image emitted into the fat binary.
#define FLASHQLA_KKT_NAMESPACE flashqla_kkt_tc02
#define FLASHQLA_KKT_KERNEL kkt_solve_cute_kernel_tc02
#define FLASHQLA_KKT_LAUNCHER launch_kkt_solve_cute_tc02
#define FLASHQLA_KKT_HOST_ARCH_100 0
#include "kkt_solve_cute_impl.cuh"

// Single dense sequence. One 32x64 K tile serves all four value heads.
void launch_gdn64_kkt(const void* k, const float* beta, void* a,
                      int num_tokens, hggcStream_t stream) {
    using namespace flashqla_kkt_tc02;
    constexpr int DK = 64, H = 128, Hg = 32;
    const int chunks = 1 + (num_tokens - 1) / KKT_CS;
    kkt_solve_group_cute_kernel<__ppu_bfloat16, 1, DK>
        <<<chunks * Hg, KKT_NThreads, KktGroupLayout<DK>::Bytes, stream>>>(
            static_cast<__ppu_bfloat16*>(a), static_cast<const __ppu_bfloat16*>(k),
            beta, nullptr, nullptr, H, Hg, chunks, num_tokens);
}
