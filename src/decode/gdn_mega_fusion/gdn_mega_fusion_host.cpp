#include "gdn_mega_fusion.h"
// SPDX-License-Identifier: BSD-3-Clause
#include "ppu_torch_stream.h"
#include <ATen/cuda/CUDAContext.h>
#include <array>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cstring>
#include <limits>

namespace pla::gdn_mega_fusion {
namespace {
bool packed(const at::Tensor &t, const at::Tensor &raw, at::ScalarType type) {
  return t.defined() && t.layout() == at::kStrided &&
         t.device() == raw.device() && t.scalar_type() == type &&
         !t.is_conj() && !t.is_neg() && t.is_contiguous();
}
bool aligned(const at::Tensor &t, uintptr_t bytes) {
  return t.numel() > 0 && t.data_ptr() != nullptr &&
         uintptr_t(t.data_ptr()) % bytes == 0;
}
bool projected_rows(const at::Tensor &t, const at::Tensor &raw, int64_t rows,
                    int64_t columns, int vector_elements) {
  return t.defined() && t.layout() == at::kStrided &&
         t.device() == raw.device() && t.scalar_type() == at::kBFloat16 &&
         !t.is_conj() && !t.is_neg() && t.dim() == 2 &&
         t.sizes() == at::IntArrayRef({rows, columns}) && t.stride(1) == 1 &&
         t.stride(0) >= columns && t.stride(0) % vector_elements == 0 &&
         t.stride(0) <= std::numeric_limits<int>::max() / rows &&
         aligned(t, vector_elements * sizeof(uint16_t));
}
uint64_t byte_span(const at::Tensor &t) {
  uint64_t elements = 1;
  for (int64_t axis = 0; axis < t.dim(); ++axis)
    elements += uint64_t(t.size(axis) - 1) * uint64_t(t.stride(axis));
  return elements * t.element_size();
}
bool overlaps(const at::Tensor &a, const at::Tensor &b) {
  // Layouts are validated before this check. For overlapping window views,
  // compare their physical storage span, not their larger logical numel.
  const auto pa = uintptr_t(a.data_ptr()), pb = uintptr_t(b.data_ptr());
  const auto na = byte_span(a), nb = byte_span(b);
  return pa <= pb ? uint64_t(pb - pa) < na : uint64_t(pa - pb) < nb;
}
bool disjoint(const GdnMegaFusionRequest &r, const GdnMegaFusionOutputs &o,
              const GdnMegaFusionWorkspace &w) {
  // Reject aliases involving ANY writable region, even Verify's read-only H0.
  const std::array<at::Tensor, 11> inputs{
      r.qkv.value_or(at::Tensor{}), r.a.value_or(at::Tensor{}),
      r.b.value_or(at::Tensor{}), r.projected_qkvz.value_or(at::Tensor{}),
      r.projected_ba.value_or(at::Tensor{}),
      r.A_log,      r.dt_bias, r.conv_weight,
      r.cu_seqlens, r.slots,   r.verify_rows.value_or(at::Tensor{})};
  const std::array<at::Tensor, 6> writes{r.conv_state,
                                         r.ssm_state,
                                         o.out,
                                         w.conv_readers.value_or(at::Tensor{}),
                                         o.ssm_snapshots.value_or(at::Tensor{}),
                                         o.conv_windows.value_or(at::Tensor{})};
  for (size_t i = 0; i < writes.size(); ++i) {
    if (!writes[i].defined())
      continue;
    for (const auto &input : inputs)
      if (input.defined() && overlaps(writes[i], input))
        return false;
    for (size_t j = 0; j < i; ++j)
      if (writes[j].defined() && overlaps(writes[i], writes[j]))
        return false;
  }
  return true;
}
} // namespace

GdnMegaFusionLaunchResult
gdn_mega_fusion_forward_out(const GdnMegaFusionRequest &r,
                            const GdnMegaFusionOutputs &o,
                            const GdnMegaFusionWorkspace &w) {
  constexpr auto unsupported = GdnMegaFusionLaunchResult::Unsupported;
  const bool decode = r.mode == GdnMegaFusionMode::Decode;
  const bool projected =
      r.projection_layout == GdnMegaFusionProjectionLayout::ProjectedQkvzBa;
  if ((!decode && r.mode != GdnMegaFusionMode::Verify) ||
      (decode ? r.steps != 1 : (r.steps < 3 || r.steps > 5)) ||
      (!projected && r.projection_layout != GdnMegaFusionProjectionLayout::PackedQkv) ||
      (r.token_layout != GdnMegaFusionTokenLayout::FixedPhysicalRows &&
       r.token_layout != GdnMegaFusionTokenLayout::CompactFixedStepWithEmpty) ||
      r.conv_bias || r.activation != "silu" || r.valid_requests ||
      o.z_out)
    return unsupported;
  if (projected) {
    if (!decode || r.token_layout != GdnMegaFusionTokenLayout::FixedPhysicalRows ||
        !r.projected_qkvz || !r.projected_ba || r.qkv || r.a || r.b)
      return unsupported;
  } else if (!r.qkv || !r.a || !r.b || r.projected_qkvz || r.projected_ba) {
    return unsupported;
  }
  const auto &raw = projected ? *r.projected_qkvz : *r.qkv;
  if (!raw.defined() || !raw.is_cuda() || raw.dim() != 2 ||
      !r.ssm_state.defined() || r.ssm_state.dim() != 4 ||
      !r.cu_seqlens.defined() || r.cu_seqlens.dim() != 1 ||
      r.cu_seqlens.numel() < 2)
    return unsupported;

  const int64_t batch = r.cu_seqlens.numel() - 1;
  const int64_t tokens = raw.size(0);
  const int64_t hv = r.ssm_state.size(1), pool = r.ssm_state.size(0);
  if (batch > 65535 || tokens != batch * r.steps || hv <= 0 || hv > 256 ||
      pool <= 0 || pool > 65535 || r.ssm_state.size(2) != 128 ||
      r.ssm_state.size(3) != 128)
    return unsupported;
  const int64_t channels = raw.size(1) - (projected ? hv * 128 : 0);
  if (channels <= hv * 128 || channels > std::numeric_limits<int>::max() / tokens)
    return unsupported;
  // Q/K/V loads are eight-byte vectors. The gate loads are scalar BF16.
  if (projected &&
      (!projected_rows(raw, raw, tokens, raw.size(1), 4) ||
       !projected_rows(*r.projected_ba, raw, tokens, 2 * hv, 1)))
    return unsupported;
  if (!projected && !packed(raw, raw, at::kBFloat16))
    return unsupported;
  const int64_t h = (channels - hv * 128) / 256;
  if (h <= 0 || hv % h != 0 || channels != (2 * h + hv) * 128)
    return unsupported;

  for (const auto &t : {r.dt_bias, r.conv_weight, r.conv_state, o.out})
    if (!packed(t, raw, at::kBFloat16))
      return unsupported;
  if (!projected &&
      (!packed(*r.a, raw, at::kBFloat16) || !packed(*r.b, raw, at::kBFloat16) ||
       r.a->numel() != tokens * hv || r.b->numel() != tokens * hv ||
       !aligned(*r.a, 2) || !aligned(*r.b, 2)))
    return unsupported;
  for (const auto &t : {r.A_log, r.ssm_state})
    if (!packed(t, raw, at::kFloat))
      return unsupported;
  for (const auto &t : {r.cu_seqlens, r.slots})
    if (!packed(t, raw, at::kInt) || t.dim() != 1 || !aligned(t, 4))
      return unsupported;
  if ((decode && !w.conv_readers) ||
      (w.conv_readers &&
       (!packed(*w.conv_readers, raw, at::kInt) || w.conv_readers->dim() != 1 ||
        !aligned(*w.conv_readers, 4))))
    return unsupported;
  if (r.conv_weight.sizes() != at::IntArrayRef({channels, 4}) ||
      r.conv_state.sizes() != at::IntArrayRef({pool, channels, 3}) ||
      r.conv_state.strides() != at::IntArrayRef({channels * 3, 3, 1}) ||
      r.conv_weight.strides() != at::IntArrayRef({4, 1}) ||
      r.A_log.numel() < hv || r.dt_bias.numel() < hv ||
      o.out.numel() != tokens * hv * 128 || r.slots.numel() < batch ||
      (decode && w.conv_readers->numel() < batch * h * 64))
    return unsupported;
  if (!aligned(raw, 8) || !aligned(r.conv_weight, 16) ||
      !aligned(r.conv_state, 8) || !aligned(r.ssm_state, 16) ||
      !aligned(r.A_log, 4) || !aligned(r.dt_bias, 2) || !aligned(o.out, 2))
    return unsupported;

  int64_t snapshot_steps = 0, snapshot_pool = 0;
  bool dedup_windows = false;
  if (decode) {
    if (r.verify_rows || o.ssm_snapshots || o.conv_windows)
      return unsupported;
  } else {
    if (!r.verify_rows || !o.ssm_snapshots || !o.conv_windows ||
        !packed(*r.verify_rows, raw, at::kInt) || r.verify_rows->dim() != 1 ||
        r.verify_rows->numel() < batch || !aligned(*r.verify_rows, 4) ||
        !packed(*o.ssm_snapshots, raw, at::kFloat) ||
        o.ssm_snapshots->dim() != 5)
      return unsupported;
    snapshot_steps = o.ssm_snapshots->size(1);
    snapshot_pool = o.ssm_snapshots->size(0);
    const auto &windows = *o.conv_windows;
    if (snapshot_steps < r.steps || snapshot_steps > 255 ||
        snapshot_pool <= 0 || snapshot_pool > 65535 ||
        o.ssm_snapshots->sizes() !=
            at::IntArrayRef({snapshot_pool, snapshot_steps, hv, 128, 128}) ||
        !windows.defined() || windows.layout() != at::kStrided ||
        windows.device() != raw.device() ||
        windows.scalar_type() != at::kBFloat16 || windows.is_conj() ||
        windows.is_neg() ||
        windows.sizes() !=
            at::IntArrayRef({snapshot_pool, snapshot_steps, channels, 3}) ||
        !aligned(*o.ssm_snapshots, 16) || !aligned(*o.conv_windows, 8))
      return unsupported;
    const bool dense =
        windows.strides() ==
        at::IntArrayRef({snapshot_steps * channels * 3, channels * 3, 3, 1});
    dedup_windows =
        windows.strides() == at::IntArrayRef({(snapshot_steps + 2) * channels,
                                              1, snapshot_steps + 2, 1});
    if (!dense && !dedup_windows)
      return unsupported;
  }
  if (!disjoint(r, o, w))
    return unsupported;

  const c10::cuda::CUDAGuard guard(raw.device());
  const auto *properties = at::cuda::getDeviceProperties(raw.get_device());
  const int capability = properties->major * 10 + properties->minor;
  if ((capability != 80 && capability != 89) ||
      !std::strstr(properties->name, "ZW") || properties->multiProcessorCount <= 0)
    return unsupported;
  const int cu_count = properties->multiProcessorCount;
  const bool compact =
      r.token_layout == GdnMegaFusionTokenLayout::CompactFixedStepWithEmpty;
  auto stream = reinterpret_cast<void *>(pla::current_stream());

  // All Unsupported exits are above this point. These are the sole launch
  // sites; dispatch depends only on work geometry and device resources.
  if (decode) {
    const int64_t work = batch * hv;
    constexpr int resident_four_warp_ctas = 16;
    const int64_t wave_capacity = int64_t(cu_count) * resident_four_warp_ctas;
    const int64_t split_v_grid = work * (128 / 64);
    const bool split_v_tile = capability == 80 && split_v_grid >= wave_capacity / 2;
    // If a full V tile still fits in one wave, merge the two half tiles to
    // avoid repeated Q/K convolution and reader registration at the wave boundary.
    const bool full_v_tile = split_v_tile && split_v_grid >= wave_capacity && work <= wave_capacity;
    const int tile = full_v_tile ? 3 : split_v_tile ? 2 : work * 4 < cu_count ? 0 : 1;
    const int64_t state_bytes = work * 128 * 128 * sizeof(float);
    const bool sparse_third_wave = split_v_grid > 2 * wave_capacity &&
                                   split_v_grid <= 2 * wave_capacity + wave_capacity / 2;
    // Interleave request rows beyond cache when the third split wave is sparse.
    const bool batch_first = split_v_tile && sparse_third_wave && properties->l2CacheSize > 0 &&
                             state_bytes > properties->l2CacheSize;
    GdnMegaDecodeArgs args{
        raw.data_ptr(),
        projected ? nullptr : r.a->data_ptr(),
        projected ? r.projected_ba->data_ptr() : r.b->data_ptr(),
        r.A_log.data_ptr(),
        r.dt_bias.data_ptr(),
        r.conv_weight.data_ptr(),
        r.ssm_state.data_ptr(),
        r.conv_state.data_ptr(),
        o.out.data_ptr(),
        w.conv_readers->data_ptr(),
        r.cu_seqlens.data_ptr<int32_t>(),
        r.slots.data_ptr<int32_t>(),
        int(batch),
        int(h),
        int(hv),
        int(pool),
    };
    if (projected)
      gdn_mega_fusion_decode_projected_launch(
          args, tile, int(raw.stride(0)), int(r.projected_ba->stride(0)), batch_first, stream);
    else
      gdn_mega_fusion_decode_launch(args, tile, compact, batch_first, stream);
  } else {
    GdnMegaVerifyArgs args{
        raw.data_ptr(),
        r.A_log.data_ptr(),
        r.dt_bias.data_ptr(),
        r.a->data_ptr(),
        r.b->data_ptr(),
        r.conv_weight.data_ptr(),
        r.cu_seqlens.data_ptr<int32_t>(),
        r.slots.data_ptr<int32_t>(),
        r.verify_rows->data_ptr<int32_t>(),
        r.ssm_state.data_ptr(),
        r.conv_state.data_ptr(),
        o.ssm_snapshots->data_ptr(),
        o.conv_windows->data_ptr(),
        o.out.data_ptr(),
        int(batch),
        int(h),
        int(hv),
        int(pool),
        int(snapshot_pool),
        int(snapshot_steps),
        int(r.steps),
        true,
        dedup_windows,
        {},
    };
    const std::array<at::Tensor, 5> compacted{*r.a, *r.b, r.conv_weight,
                                              r.conv_state, o.out};
    const auto base = uint64_t(uintptr_t(raw.data_ptr()));
    for (size_t index = 0; index < compacted.size(); ++index) {
      const auto &tensor = compacted[index];
      if (!relative_byte_offset(base, uint64_t(uintptr_t(tensor.data_ptr())),
                                tensor.numel(), tensor.element_size(),
                                args.offsets[index]))
        args.compressed = false;
    }
    constexpr int resident_eight_warp_ctas = 8;
    const int64_t work = batch * hv;
    const int64_t regular_grid = work * (128 / 32);
    const bool regular_tile = regular_grid >= int64_t(cu_count) * 2 * resident_eight_warp_ctas;
    // A short grid can use the wider tile once there is one request/head per
    // CU. Eight warps produce the timestep convolutions in parallel and the
    // two V tiles avoid the repeated Q/K work of sixteen narrow tiles.
    const bool latency_tile = capability == 80 && !regular_tile && work >= cu_count;
    const auto tile = regular_tile ? GdnMegaVerifyTile::Regular
                                  : latency_tile ? GdnMegaVerifyTile::Wide
                                                 : GdnMegaVerifyTile::Narrow;
    gdn_mega_fusion_verify_launch(args, tile, compact, stream);
  }
  return GdnMegaFusionLaunchResult::Launched;
}
} // namespace pla::gdn_mega_fusion

// SPDX-License-Identifier: BSD-3-Clause
#include <torch/extension.h>

void bind_gdn_mega_fusion(pybind11::module_ &module) {
  namespace py = pybind11;
  using namespace pla::gdn_mega_fusion;
  using at::Tensor;
  module.attr("gdn_mega_fusion_api_version") = 1;
  module.def(
      "gdn_mega_fusion_forward_out",
      [](int mode, int64_t steps, int projection_layout, int token_layout,
         OptionalTensor qkv, OptionalTensor a, OptionalTensor b,
         OptionalTensor projected_qkvz, OptionalTensor projected_ba,
         Tensor A_log, Tensor dt_bias, Tensor conv_weight,
         OptionalTensor conv_bias, std::string activation, Tensor conv_state,
         Tensor ssm_state, Tensor cu_seqlens, Tensor slots,
         OptionalTensor valid_requests, OptionalTensor verify_rows,
         OptionalTensor ssm_snapshots, OptionalTensor conv_windows, Tensor out,
         OptionalTensor z_out, OptionalTensor conv_readers) {
        const GdnMegaFusionRequest request{
            static_cast<GdnMegaFusionMode>(mode),
            steps,
            static_cast<GdnMegaFusionProjectionLayout>(projection_layout),
            static_cast<GdnMegaFusionTokenLayout>(token_layout),
            qkv,
            a,
            b,
            projected_qkvz,
            projected_ba,
            A_log,
            dt_bias,
            conv_weight,
            conv_bias,
            activation,
            conv_state,
            ssm_state,
            cu_seqlens,
            slots,
            valid_requests,
            verify_rows};
        return static_cast<int>(gdn_mega_fusion_forward_out(
            request, {ssm_snapshots, conv_windows, out, z_out},
            {conv_readers}));
      },
      py::kw_only(), py::arg("mode"), py::arg("steps"),
      py::arg("projection_layout"), py::arg("token_layout"), py::arg("qkv"),
      py::arg("a"), py::arg("b"), py::arg("projected_qkvz"),
      py::arg("projected_ba"), py::arg("A_log"), py::arg("dt_bias"),
      py::arg("conv_weight"), py::arg("conv_bias"), py::arg("activation"),
      py::arg("conv_state"), py::arg("ssm_state"), py::arg("cu_seqlens"),
      py::arg("slots"), py::arg("valid_requests"), py::arg("verify_rows"),
      py::arg("ssm_snapshots"), py::arg("conv_windows"), py::arg("out"),
      py::arg("z_out"), py::arg("conv_readers"));
}

// SPDX-License-Identifier: BSD-3-Clause
