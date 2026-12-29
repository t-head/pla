// SPDX-License-Identifier: Apache-2.0
// On PPU1.5, launch a (batch, 2, 48) grid with 128 threads per CTA.
// One request owns one H slot and one replay slot. The caller advances the cursor.
// H is BF16, FP16 or FP32 [slots,48,128,128]. The ring has 16 FP32 entries.
// Pending and live counts range from 0 to 4 and are runtime data.
#include "../common/gdn_replayssm_sglang_step_fold_verify.h"

#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
#include "../../gdn_replayssm/common/gdn_replayssm_device.cuh"
#include <hggc_bf16.h>
#include <hggc_fp16.h>
#include <type_traits>
#include <hggc_mma.h>

namespace pla::gdn_replayssm::step_fold {
namespace {

using namespace awmma;
using BF16Pair = __ppu_bfloat162;
using A = fragment<matrix_a, 16, 16, 16, BF16, col_major>;
using B = fragment<matrix_b, 16, 16, 16, BF16, row_major>;
using C = fragment<accumulator, 16, 16, 16, float>;
using I64 = long long;
#define DEV __device__ __forceinline__
constexpr unsigned ALL = 0xffffffffu;

DEV float ro(const BF16* ptr) {
  unsigned short a = __ldg(reinterpret_cast<const unsigned short*>(ptr));
  return __bfloat162float(*reinterpret_cast<BF16*>(&a));
}

DEV BF16Pair pair(float x, float y) { return __floats2bfloat162_rn(x, y); }
DEV BF16 bf(float x) { return __float2bfloat16_rn(x); }
DEV float fp(BF16 x) { return __bfloat162float(x); }

// Match the native tc02 TF32 projection without reducing the stored state or K.
DEV float tf32_operand(float x) {
  unsigned bits = __float_as_uint(x);
  return (bits & 0x7f800000u) == 0x7f800000u ? x : __uint_as_float(bits & 0xffffe000u);
}

DEV float round_record(float x) {
  float hi = fp(bf(x));
  return hi + fp(bf(x - hi));
}

DEV float recip(float x) {
  float y;
  asm("ppu.div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(1.f), "f"(x));
  return y;
}

DEV float expval(float x) {
  float z;
  asm("ppu.ex2.approx.f32 %0, %1;" : "=f"(z) : "f"(x * 1.4426950408889634f));
  return z;
}

DEV void put(A& f, int i, BF16Pair x) {
  reinterpret_cast<BF16Pair*>(&f)[i] = x;
}

DEV unsigned shared_address(const void* ptr) {
  unsigned addr;
  asm("{.reg .u64 u; ppu.cvta.to.shared.u64 u, %1; ppu.cvt.u32.u64 %0, u;}"
      : "=r"(addr) : "l"(ptr));
  return addr;
}

// One 16x64 strip per group. AIU moves 128-byte rows without converting
// the payload, so a FP32 strip uses two adjacent 16x32 planes.
template <class S>
DEV void stage(BF16* buf, const S* state, int strip) {
  constexpr int planes = sizeof(S) / 2;
  constexpr unsigned long long stride = K * sizeof(S), span = 16 * stride;
  #pragma unroll
  for (int part = 0; part < planes; ++part) {
    int plane = strip * planes + part;
    unsigned dst = shared_address(buf + plane * 1024);
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16 "
                 "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;"
                 :: "r"(dst), "l"(state), "r"(K * planes), "r"(16), "r"(1), "r"(64),
                    "r"(16), "r"(1), "l"(stride), "l"(span), "r"(plane * 64),
                    "r"(0), "r"(0), "r"(0) : "memory");
  }
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}

DEV void wait_first() { asm volatile("ppu.cp.async.wait_group 1;" ::: "memory"); }
DEV void wait_all() { asm volatile("ppu.cp.async.wait_group 0;" ::: "memory"); }

// A 144-element row and an 8-element skew on K spread the accesses across
// shared-memory banks while keeping every K16 sub-tile at a constant offset.
struct alignas(16) Vectors {
  BF16 q[4][144], k[4][144], kr[4][144];
  float beta[4], g[4], eg[4];
  float pad[148];  // Keep the shared region on a whole KiB boundary.
};
static_assert(sizeof(Vectors) == 4096, "shared layout");

// FP32 checkpoints also need the low part of normalized Q for the projection.
struct alignas(16) WideVectors : Vectors {
  BF16 qr[4][144];
};

struct alignas(16) Pack { BF16 x[8]; };
struct alignas(16) Slice { unsigned x[4]; };
struct Dot { float q, k; };

DEV float sum8(Pack a) {
  float s = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) s += fp(a.x[i]) * fp(a.x[i]);
  #pragma unroll
  for (int d = 4; d; d >>= 1) s += __shfl_xor_sync(ALL, s, d);
  return s;
}

// Warps 0 and 2 handle two rows each. Reduce each row over eight contiguous
// elements, XOR 4/2/1, then the two K64 halves.
template <bool TF32, class Vec>
DEV void normalize(const Args& p, Vec& u, int len, int kh, int rid, int pos,
                   bool emit, uint4 qp, uint4 kp) {
  int lane = threadIdx.x & 31;
  int t = threadIdx.x / 32 + lane / 16;
  int col = (lane & 15) * 8;
  Pack q = *reinterpret_cast<Pack*>(&qp), k = *reinterpret_cast<Pack*>(&kp);
  float sq = sum8(q), sk = sum8(k);
  sq += __shfl_xor_sync(ALL, sq, 8);
  sk += __shfl_xor_sync(ALL, sk, 8);
  float iq = t < len ? p.scale * recip(sqrtf(sq + 1.e-6f)) : 0.f;
  float ik = t < len ? recip(sqrtf(sk + 1.e-6f)) : 0.f;
  Pack qh, ql, hi, lo;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float x = fp(k.x[i]) * ik;
    float qf = fp(q.x[i]) * iq;
    if constexpr (TF32) {
      x = tf32_operand(x);
      qf = tf32_operand(qf);
    }
    qh.x[i] = bf(qf);
    if constexpr (std::is_same_v<Vec, WideVectors>)
      ql.x[i] = bf(qf - fp(qh.x[i]));
    hi.x[i] = bf(x);
    lo.x[i] = bf(x - fp(hi.x[i]));
  }
  *reinterpret_cast<Pack*>(u.q[t] + col) = qh;
  if constexpr (std::is_same_v<Vec, WideVectors>)
    *reinterpret_cast<Pack*>(u.qr[t] + col) = ql;
  *reinterpret_cast<Pack*>(u.k[t] + col + 8) = hi;
  *reinterpret_cast<Pack*>(u.kr[t] + col) = lo;
  // One writer per K head. The old prefix and live rows fit within the ring.
  if (emit && t < len) {
    float* dst = p.ks + ((rid * H + kh) * 16 + ((pos + t) & (Ring - 1))) * 128 + col;
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
      float4 a;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        int id = 4 * part + i;
        reinterpret_cast<float*>(&a)[i] = TF32 ? round_record(fp(k.x[id]) * ik)
                                                 : fp(hi.x[id]) + fp(lo.x[id]);
      }
      reinterpret_cast<float4*>(dst)[part] = a;
    }
  }
}

// Warp 3. All V rows of a head share these four gates and prefix sums.
DEV void gates(const Args& p, Vectors& u, int hv, int rid, int pos,
               int len, int half_v, int t, int row, float ga, float gb) {
  float bias = p.bias_fp32 ? __ldg(p.bias_fp32 + hv) : ro(p.bias_bf16 + hv);
  float x = ga + bias;
  float beta = t < len ? recip(1.f + expval(-gb)) : 0.f;
  float g = t < len ? -expval(__ldg(p.al + hv)) * (x <= 20.f ? log1pf(expval(x)) : x) : 0.f;
  float prefix = g;
  #pragma unroll
  for (int d = 1; d <= 2; d *= 2) {
    float prev = __shfl_up_sync(ALL, prefix, d, 4);
    if (t >= d) prefix += prev;
  }
  float eg = expval(prefix);
  if (!half_v && !row && t < len)
    p.gs[(rid * HV + hv) * 16 + ((pos + t) & (Ring - 1))] = g;
  if (row == 0) {
    u.beta[t] = beta;
    u.g[t] = g;
    u.eg[t] = eg;
  }
}

// Warp 1 packs the accepted K rows once. A single 16-byte load per
// lane pair then supplies all four words of the B operand for a K16 tile.
DEV void pack_history(Slice oldk[8][16], const float* raw, int prior, int base,
                      int lane) {
  #pragma unroll
  for (int group = 0; group < 4; ++group) {
    int z = lane / 16 + group * 2;
    Slice packed;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int prev = ((lane >> 3) & 1) + 2 * (i & 1);
      int j = z * 16 + (lane & 7) + (i / 2) * 8;
      // Missing positions have zero D weight. Read only accepted K rows.
      int idx = prev < prior ? prev : 0;
      float x = raw[((base + idx) & 15) * 128 + j];
      float hi = fp(bf(x));
      BF16Pair a = pair(hi, x - hi);
      packed.x[i] = *reinterpret_cast<unsigned*>(&a);
    }
    oldk[z][(lane & 7) * 2 + ((lane >> 3) & 1)] = packed;
  }
}

DEV B history(const Slice* buf) {
  B b;
  int lane = threadIdx.x & 31;
  Slice a = buf[lane / 2];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned x = a.x[i];
    reinterpret_cast<unsigned*>(&b)[i] = x;
  }
  return b;
}

// Each pair holds Q and K. The high half holds their residuals for
// FP32 state, or two copies of the K residual for a BF16-rounded Q.
template <class Vec>
DEV B projection(const Vec& u, int k) {
  int l = threadIdx.x & 31, t = (l & 7) / 2;
  const BF16* x = (l & 16) ? u.kr[t] : ((l & 1) ? u.k[t] + 8 : u.q[t]);
  if constexpr (std::is_same_v<Vec, WideVectors>) {
    if ((l & 16) && !(l & 1)) x = u.qr[t];
  }
  unsigned addr = shared_address(x + k + (l & 8));
  B b;
  unsigned* w = reinterpret_cast<unsigned*>(&b);
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(addr) : "memory");
  return b;
}

// Reinterpret the right operand as the left operand of the Gram product.
// Odd rows hold K, and rows eight positions higher hold the matching residual.
DEV A key_left(const B& rhs) {
  A a;
  unsigned* w = reinterpret_cast<unsigned*>(&a);
  const unsigned* b = reinterpret_cast<const unsigned*>(&rhs);
  w[0] = b[0]; w[1] = b[2];
  w[2] = b[1]; w[3] = b[3];
  return a;
}

// Both 16-bit states use the same matrix load and vector writeback.
// Preserve FP16 rounding in the checkpoint before the BF16 projection.
template <bool Fold, class S>
DEV A fold_fragment(BF16* buf, const A& d, const B& k, float alpha, int col) {
  C c;
  if constexpr (Fold) {
    fill_fragment(c, 0.f);
    mma_sync(c, d, k, c);
  }
  int lane = threadIdx.x & 31, line = lane & 15;
  int offset = ((col & 48) + (lane / 16) * 8) ^ ((line & 7) * 8);
  unsigned ptr = shared_address(buf + line * 64 + offset);
  unsigned words[4];
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3])
               : "r"(ptr) : "memory");
  A a;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    using Pair = std::conditional_t<std::is_same_v<S, BF16>, BF16Pair, __half2>;
    Pair val = *reinterpret_cast<Pair*>(&words[i]);
    if constexpr (Fold) {
      int row = lane / 4;
      // Keep the K16 tile in place. Use the same XOR on write and drain,
      // with bit 3 clear so both 8-column halves have fixed offsets.
      int x = (row * 64 + (lane & 3) * 2 + (row & 6) * 8) ^ (col & 48);
      float2 old;
      if constexpr (std::is_same_v<S, BF16>) old = __bfloat1622float2(val);
      else old = __half22float2(val);
      float x0 = fmaf(alpha, old.x, c.x[i * 2]);
      float x1 = fmaf(alpha, old.y, c.x[i * 2 + 1]);
      if constexpr (std::is_same_v<S, BF16>) val = pair(x0, x1);
      else val = __floats2half2_rn(x0, x1);
      *reinterpret_cast<Pair*>(buf + x + (i >> 1) * 8 + (i & 1) * 512) = val;
    }
    if constexpr (std::is_same_v<S, BF16>) {
      put(a, i, val);
    } else {
      float2 state = __half22float2(val);
      put(a, i, pair(state.x, state.y));
    }
  }
  return a;
}

// In each 128-byte row AIU XORs the 16-byte lane with the low three
// row bits. Keep FP16/FP32 pairs in this layout until the vector store.
template <class S>
DEV int state_offset(int row, int col) {
  constexpr int cols = 128 / sizeof(S);
  return (col / cols) * 16 * cols + row * cols + ((col % cols) ^ ((row & 7) * (cols / 8)));
}

template <bool Fold, bool Reduced, class S>
DEV void project_state_pair(S* block, int k, const A& d, const B& old, float alpha,
                            const B& rhs, C& acc) {
  int lane = threadIdx.x & 31;
  C update;
  if constexpr (Fold) {
    fill_fragment(update, 0.f);
    mma_sync(update, d, old, update);
  }
  // FP16 and TF32 fit in two BF16 parts. Full FP32 can require a third.
  constexpr bool full = std::is_same_v<S, float> && !Reduced;
  A high, low, tail;
  struct alignas(2 * sizeof(S)) Pair { S x, y; };
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int r = lane / 4 + 8 * (i & 1);
    int c = k + 2 * (lane & 3) + 8 * (i >> 1);
    auto* ptr = reinterpret_cast<Pair*>(block + state_offset<S>(r, c));
    Pair val = *ptr;
    if constexpr (Fold) {
      val.x = static_cast<S>(fmaf(alpha, static_cast<float>(val.x), update.x[2 * i]));
      val.y = static_cast<S>(fmaf(alpha, static_cast<float>(val.y), update.x[2 * i + 1]));
      *ptr = val;
    }
    float x = static_cast<float>(val.x), y = static_cast<float>(val.y);
    if constexpr (Reduced && std::is_same_v<S, float>) {
      x = tf32_operand(x);
      y = tf32_operand(y);
    }
    BF16Pair top = pair(x, y);
    put(high, i, top);
    float2 rounded = __bfloat1622float2(top);
    x -= rounded.x;
    y -= rounded.y;
    BF16Pair mid = pair(x, y);
    put(low, i, mid);
    if constexpr (full) {
      float2 m = __bfloat1622float2(mid);
      put(tail, i, pair(x - m.x, y - m.y));
    }
  }
  mma_sync(acc, high, rhs, acc);
  mma_sync(acc, low, rhs, acc);
  if constexpr (full) mma_sync(acc, tail, rhs, acc);
}

template <bool Fold, bool Reduced, class S, class Vec>
DEV void project(S* h, BF16* tile, const Vec& u, const Slice oldk[8][16],
                 const A& d, float alpha, Dot (&hw)[2], float& kk, float& kq) {
  constexpr bool packed = std::is_same_v<S, BF16> || (Reduced && std::is_same_v<S, __half>);
  int lane = threadIdx.x & 31;
  #pragma unroll
  for (int strip = 0; strip < 2; ++strip) {
    if (strip == 0) wait_first();
    else wait_all();
    __syncwarp();
    BF16* buf = tile + strip * (1024 * (sizeof(S) / 2));
    C gram, acc;
    fill_fragment(gram, 0.f);
    fill_fragment(acc, 0.f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      int k = strip * 64 + z * 16;
      B rhs = projection(u, k);
      A left = key_left(rhs);
      B old;
      if constexpr (Fold) old = history(oldk[k / 16]);
      mma_sync(gram, left, rhs, gram);
      if constexpr (packed) {
        A a = fold_fragment<Fold, S>(buf, d, old, alpha, k + 2 * (lane & 3));
        mma_sync(acc, a, rhs, acc);
      } else {
        project_state_pair<Fold, Reduced>(reinterpret_cast<S*>(buf), k & 63,
                                          d, old, alpha, rhs, acc);
      }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      // Seed the sum from the first K64 block, then add the second in order.
      hw[i].q = strip ? (hw[i].q + acc.x[i * 2]) : acc.x[i * 2];
      hw[i].k = strip ? (hw[i].k + acc.x[i * 2 + 1]) : acc.x[i * 2 + 1];
      if constexpr (std::is_same_v<S, float>) {
        hw[i].q += acc.x[i * 2 + 4];
        hw[i].k += acc.x[i * 2 + 5];
      } else {
        hw[i].k += acc.x[i * 2 + 4];
      }
    }
    if constexpr (Fold && packed) {
      __syncwarp();
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        // Four groups of eight lanes each drain rows r + {0, 1, 8, 9}.
        // Only row bits 1 and 2 affect the K16 swizzle, so the column
        // address is invariant across all four vector stores.
        int r = lane / 8 * 2, col = (lane & 7) * 8;
        int add = (g & 1) + 8 * (g >> 1);
        const BF16* src = buf + r * 64 + (col ^ (r * 8)) + add * 64;
        uint4 pack = *reinterpret_cast<const uint4*>(src);
        S* dst = h + r * 128 + strip * 64 + col + add * 128;
        // The next use of H is in a subsequent kernel.
        __stcg(reinterpret_cast<uint4*>(dst), pack);
      }
    } else if constexpr (Fold) {
      __syncwarp();
      #pragma unroll
      for (int g = 0; g < 4 * (sizeof(S) / 2); ++g) {
        int r = lane / 8 + 4 * (g & 3);
        int col = ((g / 4) * 8 + (lane & 7)) * (16 / sizeof(S));
        S* src = reinterpret_cast<S*>(buf) + state_offset<S>(r, col);
        S* dst = h + r * K + strip * 64 + col;
        __stcg(reinterpret_cast<uint4*>(dst), *reinterpret_cast<const uint4*>(src));
      }
    }
    kq = strip ? (kq + gram.x[0]) : gram.x[0];
    kq += gram.x[2];
    kk = strip ? (kk + gram.x[1]) : gram.x[1];
    if constexpr (std::is_same_v<S, float>) {
      kq += gram.x[4] + gram.x[6];
      kk += gram.x[5] + gram.x[7];
      kk += gram.x[3];
    } else {
      kk += gram.x[4];
      kk += gram.x[3];
      kk += gram.x[6];
    }
  }
}

// The cursors already describe the accepted prefix. Each thread prepares
// one (layer, value head) for the next VERIFY without touching the checkpoint.
template <int Threads>
__global__ void prepare_step_fold_decays_kernel(DecayArgs p) {
  const int64_t slot = detail::index(p.slots, blockIdx.y);
  const int64_t row = detail::index(p.replay, blockIdx.y);
  if (slot < 0 || row < 0) return;
  if (slot >= p.state_slots || row >= p.replay_slots) {
    __trap();
    return;
  }
  const int64_t n = detail::index(p.counts, row);
  if (n < 0 || n > MaxSteps) {
    __trap();
    return;
  }
  const int plane = blockIdx.x * Threads + threadIdx.x;
  if (plane == 0) detail::put_index(p.pending, slot, n > 0 ? row : -1);
  if (!n || plane >= p.layers * HV) return;

  const int base = detail::physical_base(detail::index(p.base, row), Ring, true);
  const int64_t head = (plane / HV * int64_t(p.replay_slots) + row) * HV + plane % HV;
  const float* g = static_cast<const float*>(p.gates.data) + head * Ring;
  float* out = static_cast<float*>(p.decays.data) + head * (MaxSteps + 1);
  // Rejected records may be stale or NaN. Match the step-fold prefix reduction order.
  const float g0 = g[base];
  const float g1 = n > 1 ? g[(base + 1) & (Ring - 1)] : 0.f;
  const float g2 = n > 2 ? g[(base + 2) & (Ring - 1)] : 0.f;
  const float g3 = n > 3 ? g[(base + 3) & (Ring - 1)] : 0.f;
  // Keep the checkpoint reduction order and sum each update's suffix directly.
  const float g23 = g3 + g2;
  const float total = n == 3 ? (g2 + g1) + g0 : g23 + (g1 + g0);
  out[0] = expf(total);
  out[1] = expf(g23 + g1);
  out[2] = n > 1 ? expf(g23) : 0.f;
  out[3] = n > 2 ? expf(g3) : 0.f;
  out[4] = n > 3 ? 1.f : 0.f;
}

// Width == 0 uses packed offsets. The accepted prefix is independent of Width.
template <int Width, class S, bool Reduced = false>
__global__ __launch_bounds__(128) void gdn_step_fold_verify(Args p) {
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int t = lane & 3, row = lane / 4;
  // Permute tasks within each request. Both XORs are their own inverse.
  int n = blockIdx.x, half_v = blockIdx.y ^ ((n / 4) & 1);
  int hv = blockIdx.z ^ (n & 3);
  int v = (half_v * 4 + warp) * 16, kh = hv / (HV / H);
  int bos = n * Width;
  int len = Width;
  bool invalid = false;
  if constexpr (Width == 0) {
    bos = __ldg(p.offset + n);
    const int end = __ldg(p.offset + n + 1);
    const unsigned span = static_cast<unsigned>(end) - static_cast<unsigned>(bos);
    invalid = (bos < 0) | (end < bos) | (end > p.rows) | (span > static_cast<unsigned>(p.spec_len));
    len = static_cast<int>(span);
  }
  const I64 sid = __ldg(p.states + n);
  const int rid = __ldg(p.replay + n);
  // Keep independent checks together. Negative mappings denote padding.
  const bool unmapped = (static_cast<unsigned long long>(sid) >= static_cast<unsigned>(p.slots)) |
                        (static_cast<unsigned>(rid) >= static_cast<unsigned>(p.rings));
  if (invalid | unmapped) {
    if (invalid || (sid >= 0 && rid >= 0)) {
      __trap();
      return;
    }
    for (int j = lane; j < len * 16; j += 32)
      p.out[(bos + j / 16) * (HV * V) + hv * 128 + v + (j % 16)] = bf(0);
    return;
  }

  if constexpr (Width == 0) {
    if (!len && !__ldg(p.wp + rid)) return;
  }

  using Vec = std::conditional_t<std::is_same_v<S, float>, WideVectors, Vectors>;
  __shared__ __align__(128) BF16 tiles[4][16 * K * (sizeof(S) / 2)];
  __shared__ Vec u;
  __shared__ __align__(128) Slice oldk[8][16];
  BF16* tile = tiles[warp];
  S* h = static_cast<S*>(p.state) + (sid * HV + hv) * 16384 + v * 128;

  // An empty window must still fold the previous prefix, but even row
  // zero may be absent. Only nonempty windows can mask lanes to bos.
  int token = bos + (t < len ? t : 0);
  float ga = 0.f, gb = 0.f;
  uint4 qp{}, kp{};
  if (len && (warp & 1) == 0) {
    int z = warp + lane / 16, col = (lane & 15) * 8;
    int live = bos + (z < len ? z : 0);
    int off = live * p.stride_qkv + kh * 128 + col;
    qp = __ldg(reinterpret_cast<const uint4*>(p.q + off));
    kp = __ldg(reinterpret_cast<const uint4*>(p.k + off));
  } else if (len && warp == 3) {
    int gab = token * p.stride_ab + hv;
    ga = ro(p.a + gab);
    gb = ro(p.b + gab);
  }

  // All request metadata and decay rows are read-only during the launch.
  // H and the ring keep ordinary load/store semantics.
  int base = __ldg(p.base + rid) & (Ring - 1);
  const int count = __ldg(p.wp + rid);
  const float* factors = p.decays + (rid * HV + hv) * 5;
  float alpha = __ldg(factors);
  // Without a per-step flush, only an empty prefix is valid.
  const unsigned limit = p.flush[rid] ? MaxSteps : 0;
  stage(tile, h, 0);
  if (static_cast<unsigned>(count) > limit) {
    wait_all();
    __trap();
    return;
  }
  bool fold = count > 0;
  int pos = (base + count) & 15;
  const int v_stride = p.stride_qkv == H * K ? HV * V : p.stride_qkv;
  float vt[2];
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    vt[i] = len ? fp(p.v[token * v_stride + hv * 128 + v + row + i * 8]) : 0.f;
  float* ds = p.ds + (rid * HV + hv) * 2048 + v;
  // Issue D loads before independent Q/K, history and gate work.
  float da[2], db[2], w0, w1;
  if (fold) {
    int i = (lane & 3) >> 1;
    int t0 = i < count ? i : 0, t1 = i + 2 < count ? i + 2 : 0;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float* b = ds + lane / 4 + r * 8;
      da[r] = b[((base + t0) & 15) * 128];
      db[r] = b[((base + t1) & 15) * 128];
    }
    w0 = i < count ? factors[i + 1] : 0.f;
    w1 = i + 2 < count ? factors[i + 3] : 0.f;
  }
  if ((warp & 1) == 0)
    normalize<Reduced && std::is_same_v<S, float>>(
        p, u, len, kh, rid, pos, half_v == 0 && hv % (HV / H) == 0, qp, kp);
  else if (warp == 3)
    gates(p, u, hv, rid, pos, len, half_v, t, row, ga, gb);
  else if (fold)
    pack_history(oldk, p.ks + (rid * H + kh) * 2048, count, base, lane);

  // As in HLM, split each decay-weighted D into two BF16 parts. Adjacent
  // lanes multiply both parts by the same [K_hi, K_lo] in one MMA.
  A d;
  if (fold) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      float x0 = da[r] * w0, x1 = db[r] * w1;
      float a = (lane & 1) ? x0 - fp(bf(x0)) : x0;
      float b = (lane & 1) ? x1 - fp(bf(x1)) : x1;
      put(d, r, pair(a, a));
      put(d, r + 2, pair(b, b));
    }
  }
  // The only CTA rendezvous publishes Q, K, history and gates. All remaining
  // data exchanges are warp-local. Request K64..127 while consuming K0..63.
  __syncthreads();
  stage(tile, h, 1);
  float beta = u.beta[t], eg = u.eg[t];
  Dot hw[2] = {};
  float kk = 0.f, kq = 0.f;
  if (fold) project<true, Reduced>(h, tile, u, oldk, d, alpha, hw, kk, kq);
  else project<false, Reduced>(h, tile, u, oldk, d, alpha, hw, kk, kq);
  if (!len) return;

  // Each lane in an odd row owns one (source, target) pair. The consumed
  // H tile provides scratch for the causal coefficients and two V rows.
  __syncwarp();
  float* tmp = reinterpret_cast<float*>(tile);
  int source = row >> 1;
  // A large earlier gate can round two FP32 prefixes to the same value.
  // Only gates in (source, t] decay this update. The diagonal uses exp(0).
  float log_decay = 0.f;
  #pragma unroll
  for (int j = 1; j < MaxSteps; ++j) {
    if (source < j && j <= t) log_decay += u.g[j];
  }
  float decay = expval(log_decay);
  // Arrange four source coefficients contiguously per target. The Q rows
  // use disjoint scratch and are never read by the triangular solve.
  int idx = 4 * t + source + ((row & 1) ? 0 : 16);
  tmp[idx] = (source < t && t < len) ? -beta * decay * kk : 0.f;
  tmp[32 + idx] = (source <= t && t < len) ? decay * kq : 0.f;
  __syncwarp();

  float lower[4], f[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    lower[j] = tmp[4 * t + j];
    f[j] = tmp[32 + 4 * t + j];
  }
  // For the strict lower triangle L above, (I - L)^-1 = I + L + L^2 + L^3.
  // lower[j] is already zero for j >= t. Keep the reference rounding order.
  float a10 = tmp[4], a20 = tmp[8], a21 = tmp[9];
  float t20 = __fadd_rn(a20, __fmul_rn(a21, a10));
  float corr = __fmul_rn(lower[1], a10);
  // A rejected draft can be non-finite. A zero times NaN would leak
  // into an earlier prediction, even when the matrix is triangular.
  if (t == 2) lower[0] += corr;
  if (t == 3) {
    lower[0] += corr + __fmul_rn(lower[2], t20);
    lower[1] += __fmul_rn(lower[2], a21);
  }

  float update[2] = {};
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    tmp[160 + 2 * lane + i] = beta * (vt[i] - __fmul_rn(eg, hw[i].k));
  __syncwarp();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j <= t) update[i] = fmaf(tmp[160 + 2 * (row * 4 + j) + i], t == j ? 1.f : lower[j], update[i]);
    tmp[224 + 2 * lane + i] = update[i];
  }
  __syncwarp();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    float o = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j <= t) o = fmaf(tmp[224 + 2 * (row * 4 + j) + i], f[j], o);
    if (t < len) {
      ds[((pos + t) & (Ring - 1)) * 128 + row + i * 8] = round_record(update[i]);
      p.out[token * (HV * V) + hv * 128 + v + row + i * 8] = bf(__fmul_rn(eg, hw[i].q) + o);
    }
  }
}

}  // namespace

void launch_prepare_step_fold_decays(const DecayArgs& p, hggcStream_t stream) {
  constexpr int threads = detail::THREADS;
  const dim3 grid((p.layers * HV + threads - 1) / threads, p.batch);
  prepare_step_fold_decays_kernel<threads><<<grid, threads, 0, stream>>>(p);
}

template <int Width>
static void launch_width(const Args& args, StateType dtype, bool reduced_projection,
                         int batch, hggcStream_t stream) {
  const dim3 grid(batch, 2, HV);
  switch (dtype) {
    case StateType::BF16: gdn_step_fold_verify<Width, BF16><<<grid, 128, 0, stream>>>(args); break;
    case StateType::FP16:
      if (reduced_projection) gdn_step_fold_verify<Width, __half, true><<<grid, 128, 0, stream>>>(args);
      else gdn_step_fold_verify<Width, __half><<<grid, 128, 0, stream>>>(args);
      break;
    case StateType::FP32:
      if (reduced_projection) gdn_step_fold_verify<Width, float, true><<<grid, 128, 0, stream>>>(args);
      else gdn_step_fold_verify<Width, float><<<grid, 128, 0, stream>>>(args);
      break;
  }
}

void launch_step_fold_verify(const Args& args, StateType dtype, bool reduced_projection,
                             int batch, hggcStream_t stream) {
  switch (args.offset ? 0 : args.spec_len) {
    case 2: return launch_width<2>(args, dtype, reduced_projection, batch, stream);
    case 3: return launch_width<3>(args, dtype, reduced_projection, batch, stream);
    case 4: return launch_width<4>(args, dtype, reduced_projection, batch, stream);
    default: return launch_width<0>(args, dtype, reduced_projection, batch, stream);
  }
}

}  // namespace pla::gdn_replayssm::step_fold

#endif  // PPU1.5 device pass or host pass
