#include "gdn_mega_common.cuh"
#include "gdn_mega_fusion.h"

struct DecodeConvFragment {
  uint2 output, next0, next1, next2;
  __device__ __forceinline__ void store(unsigned short *dst) const {
    *reinterpret_cast<uint2 *>(dst) = next0;
    *reinterpret_cast<uint2 *>(dst + 4) = next1;
    *reinterpret_cast<uint2 *>(dst + 8) = next2;
  }
};

// Four consecutive channels, each with three tap-last BF16 history elements.
// The entire24-byte old window is read before this fragment can be written.
__device__ __forceinline__ DecodeConvFragment
decode_conv_fragment(const unsigned short *x, const unsigned short *state,
                     const unsigned short *weight) {
  const uint2 s0 = *reinterpret_cast<const uint2 *>(state);
  const uint2 s1 = *reinterpret_cast<const uint2 *>(state + 4);
  const uint2 s2 = *reinterpret_cast<const uint2 *>(state + 8);
  const uint2 raw = *reinterpret_cast<const uint2 *>(x);
  const uint4 w0 = *reinterpret_cast<const uint4 *>(weight);
  const uint4 w1 = *reinterpret_cast<const uint4 *>(weight + 8);
  const unsigned y0 =
      convolve(lo(s0.x), hi(s0.x), lo(s0.y), lo(raw.x), w0.x, w0.y);
  const unsigned y1 =
      convolve(hi(s0.y), lo(s1.x), hi(s1.x), hi(raw.x), w0.z, w0.w);
  const unsigned y2 =
      convolve(lo(s1.y), hi(s1.y), lo(s2.x), lo(raw.y), w1.x, w1.y);
  const unsigned y3 =
      convolve(hi(s2.x), lo(s2.y), hi(s2.y), hi(raw.y), w1.z, w1.w);
  DecodeConvFragment result;
  result.output = make_uint2(pack(y0, y1), pack(y2, y3));
  result.next0 =
      make_uint2(pack(hi(s0.x), lo(s0.y)), pack(lo(raw.x), lo(s1.x)));
  result.next1 =
      make_uint2(pack(hi(s1.x), hi(raw.x)), pack(hi(s1.y), lo(s2.x)));
  result.next2 =
      make_uint2(pack(lo(raw.y), lo(s2.y)), pack(hi(s2.y), hi(raw.y)));
  return result;
}

#include "k_last_shared_layout.h"
#include "pla_device_helpers.cuh"
#include <hggc_pipeline_primitives.h>
#include <stdexcept>

namespace {

using BF16 = __ppu_bfloat16;
constexpr int KeyDim = 128;
constexpr int ValueDim = 128;
constexpr int Warps = 4;
constexpr int Stages = 2;

template <int BV>
constexpr pla::KLastSharedLayout decode_layout() {
  return {Stages, KeyDim, Warps, BV, 1, false, false, 1, sizeof(BF16)};
}

template <int BV, bool BatchFirst>
__device__ __forceinline__ void decode_body(
    const int32_t *cu, const int32_t *slots, const float *log_decay,
    const BF16 *dt, const BF16 *a, const BF16 *b, const BF16 *raw,
    float *state, BF16 *out, unsigned short *conv,
    const unsigned short *weights, unsigned *readers, uint64_t control,
    int stride_a, int stride_b, int stride_qkv) {
  constexpr int Rows = BV / Warps;
  constexpr auto layout = decode_layout<BV>();
  const int H = uint16_t(control), HV = uint16_t(control >> 16);
  const int pool = uint16_t(control >> 32);
  const unsigned ratio_shift = (control >> 48) & 127;
  const unsigned encoded_ratio = uint8_t(control >> 56);
  const unsigned ratio = encoded_ratio ? encoded_ratio : 256;
  const bool compact = (control >> 55) & 1;
  const int request = BatchFirst ? blockIdx.y : blockIdx.z;
  const int head = BatchFirst ? blockIdx.z : blockIdx.y;
  const int batch = BatchFirst ? gridDim.y : gridDim.z;
  const int v_base = blockIdx.x * BV;
  const int qk_head = ratio == 3 ? int(unsigned(head) / 3u)
                    : ratio_shift < 32 ? int(unsigned(head) >> ratio_shift)
                                       : int(unsigned(head) / ratio);
  const int bos = cu[request], eos = cu[request + 1], slot = slots[request];
  if (!gdn_mega_valid_window<1>(request, batch, bos, eos, slot, compact)) {
    __trap();
    return;
  }
  if (bos == eos)
    return;

  const int lane = threadIdx.x, warp = __shfl_sync(0xffffffff, threadIdx.y, 0);
  BF16 *output = out + (bos * HV + head) * ValueDim + v_base;
  if (slot == -1) {
    if (warp * 32 + lane < BV)
      output[warp * 32 + lane] = BF16(0.0f);
    return;
  }
  if (slot >= pool) {
    __trap();
    return;
  }

  const auto *input = reinterpret_cast<const unsigned short *>(raw + bos * stride_qkv);
  const int channels = (2 * H + HV) * KeyDim;
  auto *history = conv + int64_t(slot) * channels * 3;
  const int key = lane * 4;
  extern __shared__ __align__(16) unsigned char shared[];
  auto *shared_h = reinterpret_cast<float *>(shared + layout.h);
  auto *shared_q = reinterpret_cast<float *>(shared + layout.q);
  auto *shared_k = reinterpret_cast<float *>(shared + layout.k);
  auto *shared_v = reinterpret_cast<BF16 *>(shared + layout.bv);
  auto *shared_beta = reinterpret_cast<float *>(shared + layout.beta);
  auto *shared_decay = reinterpret_cast<float *>(shared + layout.bg);

  if (warp == 2 && lane < BV / 4) {
    const int channel = (2 * H + head) * KeyDim + v_base + lane * 4;
    const auto fragment = decode_conv_fragment(input + channel, history + channel * 3,
                                               weights + channel * 4);
    *reinterpret_cast<uint2 *>(shared_v + lane * 4) = fragment.output;
    fragment.store(history + channel * 3);
  }
  if (warp == 0 && lane == 0) {
    *shared_beta = __ppu_sgmdf(static_cast<float>(b[bos * stride_b + head]));
    *shared_decay = compute_bg(static_cast<float>(a[bos * stride_a + head]),
                              static_cast<float>(dt[head]), log_decay[head], 1.0f, 20.0f);
  }
  if (warp < 2) {
    const int channel = (qk_head + warp * H) * KeyDim + key;
    const auto fragment = decode_conv_fragment(input + channel, history + channel * 3,
                                               weights + channel * 4);
    const float2 xy = TypeConverter<BF16>::convert(fragment.output.x);
    const float2 zw = TypeConverter<BF16>::convert(fragment.output.y);
    float norm = xy.x * xy.x + xy.y * xy.y + zw.x * zw.x + zw.y * zw.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
      norm += __shfl_down_sync(0xffffffff, norm, offset);
    const float inv = rsqrtf(__shfl_sync(0xffffffff, norm, 0) + 1e-6f) *
                      (warp == 0 ? 0.08838834764831845f : 1.0f);
    auto *qk = warp == 0 ? shared_q : shared_k;
    *reinterpret_cast<float4 *>(qk + key) = make_float4(xy.x * inv, xy.y * inv,
                                                        zw.x * inv, zw.y * inv);

    // Each producer warp retires its own reads before announcing completion.
    asm volatile("" ::"r"(fragment.output.x), "r"(fragment.output.y),
                 "r"(fragment.next0.x), "r"(fragment.next0.y),
                 "r"(fragment.next1.x), "r"(fragment.next1.y),
                 "r"(fragment.next2.x), "r"(fragment.next2.y) : "memory");
    __ppu_wait_vldcnt(0);
    unsigned *counter = readers + ((int64_t(request) * H + qk_head) * 2 + warp) * 32;
    unsigned owner = 0;
    if (lane == 0)
      owner = atomicAdd(counter, 1u) + 1u == ratio * (ValueDim / BV);
    if (__shfl_sync(0xffffffff, owner, 0)) {
      fragment.store(history + channel * 3);
      if (lane == 0)
        atomicExch(counter, 0u);
    }
  }
  __syncthreads();

  const auto q = *reinterpret_cast<const float4 *>(shared_q + key);
  const auto k = *reinterpret_cast<const float4 *>(shared_k + key);
  auto *h0 = state + (int64_t(slot) * HV + head) * ValueDim * KeyDim + v_base * KeyDim + key;
  auto *stage_base = shared_h + warp * KeyDim + key;
#pragma unroll
  for (int i = 0; i < Stages; ++i) {
    PLA_PIPE_MEMCPY_ASYNC(stage_base + i * Warps * KeyDim, h0 + (i * Warps + warp) * KeyDim, 16);
    PLA_PIPE_COMMIT();
  }
  const float beta = *shared_beta, decay = *shared_decay;
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    const int v = i * Warps + warp;
    auto *staged = stage_base + (i % Stages) * Warps * KeyDim;
    PLA_PIPE_WAIT_PRIOR(Stages - 1);
    if (i == 0)
      __ppu_barrier_sync_defer(0, Warps * 32, 1);
    float4 h = *reinterpret_cast<const float4 *>(staged);
    h.x *= decay;
    h.y *= decay;
    h.z *= decay;
    h.w *= decay;
    float delta = h.x * k.x + h.y * k.y + h.z * k.z + h.w * k.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
      delta += __shfl_down_sync(0xffffffff, delta, offset);
    const float update = (static_cast<float>(shared_v[v]) -
                          __shfl_sync(0xffffffff, delta, 0)) * beta;
    // Empty groups retain the same final wait depth as real copies.
    if (i + Stages < Rows) {
      __ppu_wait_tsmcnt(0);
      PLA_PIPE_MEMCPY_ASYNC(staged, h0 + (v + Stages * Warps) * KeyDim, 16);
    }
    PLA_PIPE_COMMIT();
    h.x += k.x * update;
    h.y += k.y * update;
    h.z += k.z * update;
    h.w += k.w * update;
    __stcg(reinterpret_cast<float4 *>(h0 + v * KeyDim), h);
    float result = h.x * q.x + h.y * q.y + h.z * q.z + h.w * q.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
      result += __shfl_down_sync(0xffffffff, result, offset);
    if (lane == 0)
      output[v] = PLA_FLOAT2BF16_RN(result);
  }
  PLA_PIPE_WAIT_PRIOR(0);
}

template <int BV, bool BatchFirst>
__global__ void gdn_mega_fusion_decode_kernel(
    const int32_t *cu, const int32_t *slots, const float *A, const BF16 *dt,
    const BF16 *a, const BF16 *b, const BF16 *raw, float *state, BF16 *out,
    unsigned short *conv, const unsigned short *weights, unsigned *readers,
    uint64_t control) {
  const int H = uint16_t(control), HV = uint16_t(control >> 16);
  decode_body<BV, BatchFirst>(cu, slots, A, dt, a, b, raw, state, out, conv, weights, readers,
                  control, HV, HV, (2 * H + HV) * KeyDim);
}

template <int BV, bool BatchFirst>
__global__ void gdn_mega_fusion_decode_projected_kernel(
    const int32_t *cu, const int32_t *slots, const float *A, const BF16 *dt,
    const BF16 *ba, const BF16 *qkvz, float *state, BF16 *out,
    unsigned short *conv, const unsigned short *weights, unsigned *readers,
    uint64_t control, int stride_qkvz, int stride_ba) {
  const int HV = uint16_t(control >> 16);
  decode_body<BV, BatchFirst>(cu, slots, A, dt, ba + HV, ba, qkvz, state, out, conv, weights,
                  readers, control, stride_ba, stride_ba, stride_qkvz);
}

uint64_t decode_control(const GdnMegaDecodeArgs &args, bool compact) {
  const unsigned ratio = args.HV / args.H;
  const unsigned shift = (ratio && !(ratio & (ratio - 1))) ? __builtin_ctz(ratio) : 127u;
  return uint64_t(args.H) | (uint64_t(args.HV) << 16) |
         (uint64_t(args.pool) << 32) | (uint64_t(shift) << 48) |
         (uint64_t(compact) << 55) | (uint64_t(ratio & 255u) << 56);
}

template <int BV, bool Projected, bool BatchFirst>
void launch_tile(const GdnMegaDecodeArgs &x, bool compact, int qkv_pitch, int ba_pitch,
                 hggcStream_t stream) {
  constexpr auto layout = decode_layout<BV>();
  const dim3 grid(ValueDim / BV, BatchFirst ? x.B : x.HV, BatchFirst ? x.HV : x.B);
  const dim3 block(32, Warps);
  const auto *A = static_cast<const float *>(x.A);
  const auto *dt = static_cast<const BF16 *>(x.dt);
  const auto *raw = static_cast<const BF16 *>(x.mixed);
  auto *state = static_cast<float *>(x.state);
  auto *out = static_cast<BF16 *>(x.out);
  auto *conv = static_cast<unsigned short *>(x.conv);
  const auto *weights = static_cast<const unsigned short *>(x.weights);
  auto *readers = static_cast<unsigned *>(x.readers);
  const uint64_t control = decode_control(x, compact);
  if constexpr (Projected) {
    gdn_mega_fusion_decode_projected_kernel<BV, BatchFirst><<<grid, block, layout.total_bytes, stream>>>(
        x.cu, x.slots, A, dt, static_cast<const BF16 *>(x.b), raw, state, out,
        conv, weights, readers, control, qkv_pitch, ba_pitch);
  } else {
    gdn_mega_fusion_decode_kernel<BV, BatchFirst><<<grid, block, layout.total_bytes, stream>>>(
        x.cu, x.slots, A, dt, static_cast<const BF16 *>(x.a),
        static_cast<const BF16 *>(x.b), raw, state, out, conv, weights, readers, control);
  }
}

template <bool Projected, bool BatchFirst>
void launch_schedule(const GdnMegaDecodeArgs &x, int tile, bool compact, int qkv_pitch,
                     int ba_pitch, hggcStream_t stream) {
  switch (tile) {
  case 0: launch_tile<8, Projected, BatchFirst>(x, compact, qkv_pitch, ba_pitch, stream); break;
  case 1: launch_tile<32, Projected, BatchFirst>(x, compact, qkv_pitch, ba_pitch, stream); break;
  case 2: launch_tile<64, Projected, BatchFirst>(x, compact, qkv_pitch, ba_pitch, stream); break;
  case 3: launch_tile<128, Projected, BatchFirst>(x, compact, qkv_pitch, ba_pitch, stream); break;
  default: throw std::invalid_argument("Unsupported GDN Decode tile");
  }
}

template <bool Projected>
void launch(const GdnMegaDecodeArgs &x, int tile, bool compact, int qkv_pitch,
            int ba_pitch, bool batch_first, void *raw_stream) {
  auto stream = reinterpret_cast<hggcStream_t>(raw_stream);
  if (batch_first)
    launch_schedule<Projected, true>(x, tile, compact, qkv_pitch, ba_pitch, stream);
  else
    launch_schedule<Projected, false>(x, tile, compact, qkv_pitch, ba_pitch, stream);
  const auto error = hggcGetLastError();
  if (error != hggcSuccess)
    throw std::runtime_error(hggcGetErrorString(error));
}

} // namespace

extern "C" void gdn_mega_fusion_decode_launch(GdnMegaDecodeArgs x, int tile,
                                             bool compact, bool batch_first, void *stream) {
  launch<false>(x, tile, compact, 0, 0, batch_first, stream);
}

extern "C" void gdn_mega_fusion_decode_projected_launch(
    GdnMegaDecodeArgs x, int tile, int qkv_pitch, int ba_pitch, bool batch_first,
    void *stream) {
  launch<true>(x, tile, false, qkv_pitch, ba_pitch, batch_first, stream);
}
