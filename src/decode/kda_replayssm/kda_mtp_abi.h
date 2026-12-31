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
// torch-free ABI between the KDA MTP SGLang host wrappers and device launchers.
//
// The .cu files contain the kernels and <<<>>> launch sites and are compiled by
// hgcc against the PPU-native headers. The .cpp host wrapper may keep using the
// CUDA-compatible torch API; only raw pointers, dimensions, strides and a native
// stream handle cross this boundary.

#include <cstdint>
#include <cstdlib>

#include "pla_sdk_builtins.h"
#include <hggc_runtime.h>
#if defined(__HGGCCC__)
#include <hggc_bf16.h>
#endif

namespace pla {
namespace kda_mtp {

// Default native replay uses FP32 arithmetic without conditioning scans or
// FP64 repair. Define this consistently in host/device translation units to
// enable the diagnostic robust build; metadata/ownership checks are independent.
#ifndef PLA_KDA_NATIVE_FP64_REPAIR
#define PLA_KDA_NATIVE_FP64_REPAIR 0
#endif
#if PLA_KDA_NATIVE_FP64_REPAIR != 0 && PLA_KDA_NATIVE_FP64_REPAIR != 1
#error "PLA_KDA_NATIVE_FP64_REPAIR must be 0 or 1"
#endif
inline constexpr bool kNativeNumericalProtection = PLA_KDA_NATIVE_FP64_REPAIR != 0;

enum class ConvDType : int {
  kBFloat16 = 0,
  kFloat32,
};

// Strides (in elements) describing the q/k/v conv-state and scratch-window
// layouts the verify kernel must address. Mirrors master's device-side struct
// but lives here so it can cross the torch-free ABI boundary by value.
struct ConvStrides {
  int64_t slot, channel, window;
};

struct WindowStrides {
  int64_t row, step, channel, window;
};

enum class StateDType : int { kFloat32 = 0, kBFloat16 };

struct StateStrides { int64_t layer = 0, slot = 0; };
struct RingStrides {
  int64_t layer = 0, row = 0, head = 0, step = 0, channel = 1;
};

// Optional fused gated output RMSNorm (Kimi-K3 o_norm), applied per (token,
// head) over the 128 value rows of the fp32 attention output:
//   out = o * rsqrt(mean(o^2) + eps) * weight * sigmoid(gate)
// gate == nullptr disables it. Only an unsplit stepwise launch sees a whole
// head row; split stepwise launches and the generic kernel stage fp32 o in
// `staging` ([T, H, 128], contiguous) and a separate epilogue kernel
// normalises it.
struct OnormArgs {
  const void* gate;     // bf16 [T, H, 128], token stride gate_stride
  const float* weight;  // fp32 [128], shared by every head
  float* staging;
  int64_t gate_stride;
  float eps;
};

// A 1-D index tensor exactly as the caller passed it, int32 or int64 elements.
// Kernels widen it in place, so int64 indices (the commit's
// last_correct_step_indices arrive as int64) no longer cost a cast kernel per
// call, which on small batches was as long as the scatter itself.
struct IndexArg {
  const void* data;
  bool wide;
  int64_t stride = 1;
};

// A single-layer, untracked rollback with matching contiguous inner layouts.
// Pitches and lengths below count 16-byte vectors.
struct PackedRollback {
  void* dst;
  const void* src;
  IndexArg step, source;
  int64_t dst_pitch, src_pitch, step_pitch, vectors;
  int dst_rows, src_rows, steps;
};

// A packed 16-byte-vector BF16 conv-window pair for multi-group commit scatter.
struct PackedConvPair {
  void* dst;
  const void* src;
  int64_t dst_layer, dst_req, src_layer, src_req, src_step, vectors;
};

struct ReplayIO {
  StateDType dtype = StateDType::kFloat32;
  StateStrides state;
  RingStrides rawv, rawk, gate, beta;
  IndexArg rings{nullptr, false, 1};
  int state_slots = 0, ring_rows = 0, scratch_rows = 0, tokens = 0;
  bool state_aligned = true, dense_rings = true;
  int key_dim = 128;
};

struct VerifyStrides {
  int64_t x_q, x_k, x_v, g, beta;
  ConvStrides cs_q, cs_k, cs_v;
  WindowStrides ic_q, ic_k, ic_v;
  ReplayIO replay{};
};

#if defined(__HGGCCC__)
__device__ __forceinline__ int checked_index(IndexArg arg, int i) {
  // Read words without a wide/narrow control-flow split so independent index
  // misses can overlap. For int32 both loads address the same valid word;
  // for int64 the high word must be the low word's sign extension.
  const int64_t offset = (static_cast<int64_t>(i) * arg.stride) << arg.wide;
  const int* words = static_cast<const int*>(arg.data) + offset;
  const int low = __ldg(words);
  const int high = __ldg(words + static_cast<int>(arg.wide));
  return !arg.wide || high == (low < 0 ? -1 : 0) ? low : -1;
}

__device__ __forceinline__ int64_t ring_offset(
    RingStrides s, int64_t layer, int64_t row, int head, int step, int channel = 0) {
  return layer * s.layer + row * s.row + head * s.head + step * s.step + channel * s.channel;
}

__device__ __forceinline__ uint2 state_load4_bf16_raw(const __ppu_bfloat16* p) {
#ifdef __HGGC_ARCH__
  typedef unsigned int U2 __attribute__((ext_vector_type(2)));
  const U2 raw = *(const __attribute__((address_space(1))) U2*)p;
  return make_uint2(raw[0], raw[1]);
#else
  return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ void state_store4_bf16_raw(__ppu_bfloat16* p, uint2 packed) {
#ifdef __HGGC_ARCH__
  typedef unsigned int U2 __attribute__((ext_vector_type(2)));
  *(__attribute__((address_space(1))) U2*)p = *reinterpret_cast<const U2*>(&packed);
#else
  *reinterpret_cast<uint2*>(p) = packed;
#endif
}

__device__ __forceinline__ uint4 state_load8_bf16_raw(const __ppu_bfloat16* p) {
#ifdef __HGGC_ARCH__
  typedef unsigned int U4 __attribute__((ext_vector_type(4)));
  const U4 raw = *(const __attribute__((address_space(1))) U4*)p;
  return make_uint4(raw[0], raw[1], raw[2], raw[3]);
#else
  return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ void state_store8_bf16_raw(__ppu_bfloat16* p, uint4 packed) {
#ifdef __HGGC_ARCH__
  typedef unsigned int U4 __attribute__((ext_vector_type(4)));
  *(__attribute__((address_space(1))) U4*)p = *reinterpret_cast<const U4*>(&packed);
#else
  *reinterpret_cast<uint4*>(p) = packed;
#endif
}

__device__ __forceinline__ float4 bf16_unpack4(uint32_t w0, uint32_t w1) {
  const float2 lo = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&w0));
  const float2 hi = PLA_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(&w1));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 bf16_pack4(float4 v) {
  const __ppu_bfloat162 lo = PLA_FLOATS2BF162_RN(v.x, v.y);
  const __ppu_bfloat162 hi = PLA_FLOATS2BF162_RN(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi));
}

// Coalesced 128-bit BF16 row offset for an even-sized GROUPS-lane team where
// lane kg logically owns float4 indices kg + GROUPS * (2*pair + {0, 1}).
// Even/odd lane pairs load contiguous 8-element BF16 segments and exchange
// their cross-strided 64-bit halves with a single xor-1 warp shuffle, giving
// 128-bit VMEM transactions, zero TSM bank conflicts, and exact FP32 reduction order.
template <int GROUPS>
__device__ __forceinline__ int bf16_perm_u4_offset(int kg, int pair) {
  static_assert(GROUPS >= 2 && (GROUPS % 2) == 0);
  return 8 * (pair * GROUPS + (kg >> 1) + (kg & 1) * (GROUPS / 2));
}

__device__ __forceinline__ uint4 bf16_perm_raw8(uint4 raw, int odd) {
  const uint32_t send0 = odd ? raw.x : raw.z;
  const uint32_t send1 = odd ? raw.y : raw.w;
  const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, send0, 1, 32);
  const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, send1, 1, 32);
  return make_uint4(
      odd ? recv0 : raw.x,
      odd ? recv1 : raw.y,
      odd ? raw.z : recv0,
      odd ? raw.w : recv1);
}

__device__ __forceinline__ void bf16_perm_unpack8(
    uint4 raw, int odd, float4& f4_i0, float4& f4_i1) {
  const uint4 perm = bf16_perm_raw8(raw, odd);
  f4_i0 = bf16_unpack4(perm.x, perm.y);
  f4_i1 = bf16_unpack4(perm.z, perm.w);
}

__device__ __forceinline__ uint4 bf16_pack_perm8(
    float4 f4_i0, float4 f4_i1, int odd) {
  const uint2 p0 = bf16_pack4(f4_i0);
  const uint2 p1 = bf16_pack4(f4_i1);
  const uint32_t send0 = odd ? p0.x : p1.x;
  const uint32_t send1 = odd ? p0.y : p1.y;
  const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, send0, 1, 32);
  const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, send1, 1, 32);
  return make_uint4(
      odd ? recv0 : p0.x,
      odd ? recv1 : p0.y,
      odd ? p1.x : recv0,
      odd ? p1.y : recv1);
}

template <typename T>
__device__ __forceinline__ float4 state_load4(const T* p, bool aligned = true) {
  if constexpr (sizeof(T) == sizeof(float)) {
    if (aligned) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
  } else {
    if (aligned) {
      const uint2 raw = state_load4_bf16_raw(p);
      return bf16_unpack4(raw.x, raw.y);
    }
    return make_float4(PLA_BF162FLOAT(p[0]), PLA_BF162FLOAT(p[1]),
                       PLA_BF162FLOAT(p[2]), PLA_BF162FLOAT(p[3]));
  }
}

template <typename T>
__device__ __forceinline__ void state_store4(T* p, float4 v, bool aligned = true) {
  if constexpr (sizeof(T) == sizeof(float)) {
    if (aligned) *reinterpret_cast<float4*>(p) = v;
    else { p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
  } else {
    if (aligned) {
      state_store4_bf16_raw(p, bf16_pack4(v));
    } else {
      p[0] = PLA_FLOAT2BF16(v.x); p[1] = PLA_FLOAT2BF16(v.y);
      p[2] = PLA_FLOAT2BF16(v.z); p[3] = PLA_FLOAT2BF16(v.w);
    }
  }
}
#endif

// Native replay consumes paged checkpoints and request-row records.
struct NativeVerify {
  int64_t state_slot_stride;
  int slots, tokens, null_block_id;
  int* precision_flags = nullptr;  // [request, head, value_tile=4], private scratch
};

// Columns in the persistent device table, one row per layer.
enum ReplayColumn {
  kState = 0, kStateStride, kConv, kConvSlot, kConvChannel, kConvWindow,
  kRawV, kRawK, kGate, kBeta, kWindows, kReplayColumns
};

struct NativeFold {
  const int64_t* layers;
  IndexArg final_indices;
  int slots;
  int* precision_flags = nullptr;  // [request, head_and_layer, value_tile=4]
};

void launch_verify_native(
    const void* x_q, const void* x_k, const void* x_v,
    const void* g_in, const void* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const void* cs_q, const void* cs_k, const void* cs_v,
    const float* a_log, const float* dt_bias, const float* h0,
    void* out, void* ic_q, void* ic_k, void* ic_v,
    void* rawv, void* rawk, float* gate, float* beta,
    IndexArg slots, IndexArg cu, int H, int N, int Q,
    float scale, float lower_bound, VerifyStrides strides,
    NativeVerify native, hggcStream_t stream);

bool launch_fold_native(const int64_t* layers, IndexArg source,
                        IndexArg lengths, IndexArg final_indices,
                        IndexArg boundary, IndexArg boundary_lengths,
                        int nlayers, int batch, int heads, int Q, int slots,
                        int null_block_id, bool has_align, int* precision_flags,
                        int key_dim, int value_dim, hggcStream_t stream);

void launch_conv_native(const int64_t* layers, IndexArg lengths,
                        IndexArg final_indices, IndexArg boundary,
                        IndexArg boundary_lengths, int nlayers, int batch,
                        int heads, int Q, int slots, int null_block_id,
                        int key_dim, int value_dim, hggcStream_t stream);

void launch_fold(
    void* h0, const void* rawv, const void* rawk,
    const float* gk, const float* beta,
    IndexArg slot_idx, IndexArg accept_lens,
    IndexArg track_idx, IndexArg track_step,
    int64_t h0_s0, int64_t h0_s1,
    int64_t rawv_s0, int64_t rawv_s1,
    int64_t rawk_s0, int64_t rawk_s1,
    int64_t gk_s0, int64_t gk_s1,
    int64_t beta_s0, int64_t beta_s1,
    int layers, int B, int num_k_heads, int HV, int V, int L,
    int null_block_id, bool has_track, ReplayIO replay, hggcStream_t stream);

bool try_launch_fold(
    void* h0, const void* rawv, const void* rawk,
    const float* gk, const float* beta,
    IndexArg slot_idx, IndexArg accept_lens,
    IndexArg track_idx, IndexArg track_step,
    int64_t h0_s0, int64_t h0_s1,
    int64_t rawv_s0, int64_t rawv_s1,
    int64_t rawk_s0, int64_t rawk_s1,
    int64_t gk_s0, int64_t gk_s1,
    int64_t beta_s0, int64_t beta_s1,
    int layers, int B, int num_k_heads, int HV, int V, int L,
    int null_block_id, bool has_track, ReplayIO replay, hggcStream_t stream,
    const PackedRollback* rollback);

void launch_conv_scatter(
    ConvDType dtype, int km1,
    const void* src, void* dst,
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int layers, int dim, int reqs,
    int64_t src_s0, int64_t src_s1, int64_t src_s2,
    int64_t src_s3, int64_t src_s4,
    int64_t dst_s0, int64_t dst_s1, int64_t dst_s2, int64_t dst_s3,
    int src_reqs, int src_steps, int dst_reqs,
    hggcStream_t stream);

bool try_launch_conv_scatter3(
    const PackedConvPair (&pairs)[3],
    IndexArg dst_idx, IndexArg step_idx, IndexArg src_idx,
    int layers, int reqs, int src_reqs, int src_steps, int dst_reqs,
    hggcStream_t stream);

inline bool current_device_is_ppu15(int* device_out = nullptr) {
  int device = -1, major = 0, minor = 0;
  const bool supported = hggcGetDevice(&device) == hggcSuccess &&
      hggcDeviceGetAttribute(&major, hggcDevAttrComputeCapabilityMajor,
                             device) == hggcSuccess &&
      hggcDeviceGetAttribute(&minor, hggcDevAttrComputeCapabilityMinor,
                             device) == hggcSuccess &&
      major == 8 && minor == 9;
  if (supported && device_out != nullptr) *device_out = device;
  return supported;
}

// Size gates for the three PPU1.5 fast paths. Each was first set from a single
// large shape (H*N=8192); the defaults below are instead the measured crossover
// against the fallback over the caselist shape range, swept per shape with the
// cold-cache CUDA-graph contract.
//
// verify: the stepwise kernel splits its value rows over grid.z on small
// (head, request) grids (verify_steps_split below), which removed the old
// small-grid loss (steps=4 was 0.68x at H*N=4 and 0.81x at 32 with a single
// CTA per pair). Across all 2491 shapes (steps=1/3/4/5/8), full_v7 measured
// a minimum verify speedup of 1.164x over the fallback, removing the size gate.
// After issuing fold/conv index loads early, full_v7 commit speedups ranged
// from 1.099x to 1.829x. The weakest single-step fold is near the bandwidth
// limit; small grids are latency-bound. Neither path needs a size gate.
//
// The env overrides read once; a negative value disables the fast path, which
// is how the A/B sweep and any field rollback select the fallback without a
// rebuild.
inline int64_t env_gate(const char* name, int64_t fallback) {
  const char* raw = getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  char* end = nullptr;
  const long long parsed = strtoll(raw, &end, 10);
  return (end != nullptr && *end == '\0') ? parsed : fallback;
}

inline int64_t verify_fast_gate() {
  static const int64_t gate = env_gate("PLA_KDA_VERIFY_GATE", 0);
  return gate;
}

// Optional DK64 packed verify path selector (0: baseline 64T, 1: 64T optimized
// in-place SMEM/vectorized onorm/cache-policy stores, 2: 256T single-pass state
// projection, 3: mode 1 with single-buffered 2-row projection, 4: mode 1 with
// 1-row projection, 5: mode 1 with double-buffered 1-row projection).
inline int64_t verify64_opt_mode() {
  static const int64_t mode = env_gate("PLA_KDA_VERIFY64_MODE", 0);
  return mode;
}

inline int64_t fold_stage_gate() {
  static const int64_t gate = env_gate("PLA_KDA_FOLD_GATE", 0);
  return gate;
}

inline int64_t conv_packed_gate() {
  static const int64_t gate = env_gate("PLA_KDA_CONV_GATE", 0);
  return gate;
}

// State rows per thread in the staged fold (1, 2 or 4; threads = 256 / rows).
// Each k/decay load feeds every row a thread holds. Outputs are bit-identical
// across rows; 2 is 9-12% faster than 1 on multi-step folds (e.g. 8x32x1000:
// 2645 -> 2345us) and level on single-step ones, 4 (168 regs) gains nothing.
inline int fold_stage_rows() {
  static const int64_t rows = env_gate("PLA_KDA_FOLD_ROWS", 2);
  return rows == 1 || rows == 4 ? static_cast<int>(rows) : 2;
}

// Largest draft window the stepwise verify kernel is instantiated for. The
// per-thread reduction terms grow as STEPS^2: STEPS=8 holds 80 of them and
// builds at 96-128 registers with no stack, STEPS=16 would hold 288 and spill.
// Wider windows keep using the generic path.
constexpr int kVerifyMaxSteps = 8;

inline bool use_verify_fast(int H, int N, int steps) {
  const int64_t gate = verify_fast_gate();
  return steps >= 1 && steps <= kVerifyMaxSteps && gate >= 0 &&
         static_cast<int64_t>(H) * N >= gate;
}

// Value-row split of the stepwise verify kernel (grid.z). PLA_KDA_VERIFY_SPLIT
// = 1/2/4/8 forces it; anything else picks it from the (head, request) grid
// and the window. The thresholds are the measured per-steps crossovers on
// ZW-M890P (H*N=4..1024, steps 1/3/4/5/8, with the weight loads issued ahead
// of the index misses): a split re-derives the cheap channel phases per CTA,
// so it pays while the grid is latency-bound and loses once VS=1 fills the
// CUs. VS=8 only pays for the wider windows at the smallest grids (its extra
// CTAs' weight loads queue with everyone's index misses: steps=1 at H*N=12 is
// 6.0us at VS=4 vs 6.2 at VS=8). VS=2 holds until its 2*H*N CTAs overflow one
// resident wave, which comes sooner for the higher-register windows: past
// H*N=192 at steps 3/4 (VS=2 is 25.0 vs 21.5us at 208), 152 at steps 5, ~112
// at steps 8. steps=1 has almost no channel work: VS=1 wins 2-3% from H*N=88
// and, eager (below) from 160, also matches or beats VS=2 to the end.
inline int64_t verify_split_override() {
  static const int64_t split = env_gate("PLA_KDA_VERIFY_SPLIT", 0);
  return split;
}

inline int verify_steps_split(int H, int N, int steps) {
  const int64_t forced = verify_split_override();
  if (forced == 1 || forced == 2 || forced == 4 || forced == 8)
    return static_cast<int>(forced);
  const int64_t ctas = static_cast<int64_t>(H) * N;
  if (ctas < (steps <= 2 ? 0 : steps <= 4 ? 8 : steps == 5 ? 12 : 16)) return 8;
  if (ctas < (steps <= 2 ? 40 : 64)) return 4;
  return ctas < (steps <= 2 ? 88 : steps <= 4 ? 200 : steps == 5 ? 160 : 120)
             ? 2 : 1;
}

// The same split with the fused output norm. A split launch needs the
// separate norm epilogue (one more kernel, ~2.7us) while VS=1 normalises in
// the CTA, so splitting only pays on much smaller grids. Measured on ZW-M890P
// over steps 1-6/8 x H*N=4..192 with CUDA-graph replay: max regret 1.6% against
// the best split per shape (reusing verify_steps_split: 36%, at steps=1).
inline int verify_steps_split_norm(int H, int N, int steps) {
  const int64_t forced = verify_split_override();
  if (forced == 1 || forced == 2 || forced == 4 || forced == 8)
    return static_cast<int>(forced);
  const int64_t ctas = static_cast<int64_t>(H) * N;
  if (steps <= 1) return 1;
  if (ctas <= (steps <= 2 ? 8 : 12)) return 8;
  if (ctas < 48 && steps >= 4 && steps <= 6) return steps == 6 ? 2 : 4;
  return 1;
}

// Whether a VS=1 launch keeps two passes of state rows in flight (EAGER). It
// shortens every CTA but, past steps=1, costs registers: on ZW-M890P (39 CUs)
// 72 -> 104-120 at steps 3/4, i.e. 14 -> 8 blocks/CU, so it only pays where it
// does not add a wave. cap_lazy / cap_eager are the resident CTAs per wave of
// each build (CUs x occupancy). Measured: when the lazy grid just spills into
// a second wave that the eager one also needs, eager is 6-10% faster (steps=3
// H*N=600: 40.0 vs 44.2us; steps=5 480: 44.0 vs 47.3); with the lazy grid's
// second wave over a third full it is level, and one extra wave costs 4-27%.
// steps=1 has the same registers either way; eager loses 4-6% below H*N=140
// and wins 1-3% from 160. PLA_KDA_VERIFY_EAGER = 1 / -1 forces it on / off.
inline int64_t verify_eager_override() {
  static const int64_t eager = env_gate("PLA_KDA_VERIFY_EAGER", 0);
  return eager;
}

inline bool verify_steps_eager(int64_t ctas, int64_t cap_lazy,
                               int64_t cap_eager) {
  const int64_t forced = verify_eager_override();
  if (forced != 0) return forced > 0;
  if (cap_lazy <= 0 || cap_eager <= 0) return false;
  if (cap_eager >= cap_lazy) return ctas >= 160;
  return ctas > cap_lazy && ctas <= 2 * cap_eager &&
         ctas - cap_lazy <= cap_lazy / 3;
}

void launch_verify(
    const void* x_q, const void* x_k, const void* x_v,
    const void* g_in, const void* beta_in,
    const float* w_q, const float* w_k, const float* w_v,
    const void* cs_q, const void* cs_k, const void* cs_v,
    const float* a_log, const float* dt_bias, const void* h0,
    void* out, void* ic_q, void* ic_k, void* ic_v,
    void* ring_rawv, void* ring_rawk, float* ring_g, float* ring_beta,
    IndexArg slot_idx, IndexArg scratch_idx, IndexArg cu_seqlens,
    int H, int N, int t_loop, int ring_len,
    float scale, float lower_bound, VerifyStrides strides,
    const OnormArgs& onorm, hggcStream_t stream);

}  // namespace kda_mtp
}  // namespace pla
