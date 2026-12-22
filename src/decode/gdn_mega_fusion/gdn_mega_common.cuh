#pragma once
// BF16 arithmetic and word-transpose helpers.
#include "pla_sdk_builtins.h"
#include <cstdint>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

__device__ __forceinline__ unsigned lo(unsigned x) { return x & 65535u; }
__device__ __forceinline__ unsigned hi(unsigned x) { return x >> 16; }
__device__ __forceinline__ unsigned pack(unsigned a, unsigned b) {
  return (a & 65535u) | (b << 16);
}
__device__ __forceinline__ unsigned gather(unsigned a, unsigned b, int word) {
  unsigned x = __shfl_sync(0xffffffff, a, word & 31),
           y = __shfl_sync(0xffffffff, b, word & 31);
  return word < 32 ? x : y;
}
__device__ __forceinline__ unsigned gather3(unsigned a, unsigned b, unsigned c,
                                            int word) {
  unsigned x = __shfl_sync(0xffffffff, a, word & 31),
           y = __shfl_sync(0xffffffff, b, word & 31),
           z = __shfl_sync(0xffffffff, c, word & 31);
  return word < 32 ? x : word < 64 ? y : z;
}
__device__ __forceinline__ unsigned component(unsigned a, unsigned b,
                                              unsigned c, int part, int src) {
  src &= 31; // Invalid tail writers still execute a defined, discarded shuffle.
  unsigned x = __shfl_sync(0xffffffff, a, src),
           y = __shfl_sync(0xffffffff, b, src),
           z = __shfl_sync(0xffffffff, c, src);
  return part == 0 ? x : part == 1 ? y : z;
}
__device__ __forceinline__ float product(unsigned a, unsigned b) {
  __ppu_bfloat16_raw x, y;
  x.x = static_cast<unsigned short>(a);
  y.x = static_cast<unsigned short>(b);
  // Preserve Triton's BF16 product rounding before FP32 accumulation.
  return PLA_BF162FLOAT(PLA_BF16_MUL(__ppu_bfloat16(x), __ppu_bfloat16(y)));
}
__device__ __forceinline__ unsigned convolve(unsigned s0, unsigned s1,
                                             unsigned s2, unsigned x,
                                             unsigned w01, unsigned w23) {
  float acc = __fadd_rn(0.0f, product(s0, lo(w01)));
  acc = __fadd_rn(acc, product(s1, hi(w01)));
  acc = __fadd_rn(acc, product(s2, lo(w23)));
  acc = __fadd_rn(acc, product(x, hi(w23)));
  float activated = __fmul_rn(acc, __ppu_sgmdf(acc));
  __ppu_bfloat16_raw result = PLA_FLOAT2BF16_RN(activated);
  return result.x;
}

// A graph reserves physical_rows * Steps tokens for raw, gates and output.
// Compact replay changes only the live prefix and the per-row offsets.
template <int Steps>
__device__ __forceinline__ bool
gdn_mega_valid_window(int request, int physical_rows, int bos, int eos,
                      int slot, bool compact) {
  if (slot < -1 || bos < 0 || eos < bos || eos > physical_rows * Steps)
    return false;
  if (!compact)
    return bos == request * Steps && eos == (request + 1) * Steps;
  return eos == bos || eos - bos == Steps;
}
