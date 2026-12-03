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

#pragma once
#include "pla_sdk_builtins.h"
#include <hggc_bf16.h>
#include <cstdint>

// The token/inter/recompute consumers share one inline implementation: FP32 sigmoid computed directly from the raw bf16 beta.
// The same header and the same fast-math flag family guarantee bit-identical results across kernels
// (see gate.cu for the fast-math precedent); the public contract changes from "exactly one ATen sigmoid" to
// "consumer-inlined, same-source implementation".
static __device__ __forceinline__ float fla_sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float fla_sigmoid_bf16(__ppu_bfloat16 value) {
  return fla_sigmoid_f32(PLA_BF162FLOAT(value));
}

static __device__ __forceinline__ float fla_sigmoid_bf16(uint16_t bits) {
  __ppu_bfloat16 value;
  *reinterpret_cast<uint16_t*>(&value) = bits;
  return fla_sigmoid_bf16(value);
}
