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

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>
#include "../../bypass_exec.h"
#include "../../ppu_torch_stream.h"
#include "kda_step_fold.h"

namespace {
using torch::Tensor;
using pla::kda_mtp::IndexArg;
namespace step = pla::kda_mtp::step;

void require_tc02() {
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 8 && prop->minor == 9, "KDA step fold requires TC02");
}

void check(const Tensor& x, const Tensor& like, at::ScalarType type,
           at::IntArrayRef shape, const char* name, bool dense = true) {
  TORCH_CHECK(x.is_cuda() && x.device() == like.device() && x.scalar_type() == type &&
              x.sizes() == shape && (!dense || x.is_contiguous()),
              "KDA step fold: invalid ", name, " layout, dtype or device");
}

void aligned(const Tensor& t, int bytes) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0,
              "misaligned tensor in KDA step fold");
}

IndexArg index_arg(const Tensor& t, const Tensor& like, int64_t n) {
  TORCH_CHECK(t.device() == like.device() && t.dim() == 1 && t.numel() == n &&
              t.stride(0) > 0 && (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong),
              "expected a device int32/int64 index vector");
  return {t.data_ptr(), t.scalar_type() == at::kLong, t.stride(0)};
}

// Describe the bytes the kernel actually touches, including views that share
// an address but have different StorageImpls. Validated layouts have at most
// two pitched dimensions (layer/slot for H, request/step for the window).
struct Buffer {
  const char* name;
  uintptr_t begin = 0, end = 0, width = 0;
  uintptr_t rows = 1, pitch = 0, groups = 1, group_pitch = 0;

  Buffer(const char* name, const Tensor& t) : name(name) {
    if (t.numel() == 0) return;
    begin = reinterpret_cast<uintptr_t>(t.data_ptr());
    if (t.is_contiguous()) {
      width = t.nbytes();
    } else {
      width = t.element_size();
      for (int i = t.dim() - 1; i >= 0; --i) {
        const uintptr_t n = t.size(i), step = t.stride(i) * t.element_size();
        if (n == 1) continue;
        if (rows == 1 && step <= width) {
          // Sliding conv windows overlap internally.
          width += (n - 1) * step;
        } else if (rows == 1) {
          rows = n;
          pitch = step;
        } else {
          TORCH_INTERNAL_ASSERT(groups == 1);
          groups = n;
          group_pitch = step;
        }
      }
      // Keep the outer loop short for many slots and few layers or steps.
      if (groups > rows) {
        std::swap(groups, rows);
        std::swap(group_pitch, pitch);
      }
    }
    end = begin + width + (rows - 1) * pitch + (groups - 1) * group_pitch;
  }

  Buffer(const char* name, const std::optional<Tensor>& t)
      : name(name) {
    if (t) *this = Buffer(name, *t);
  }

  // Find the first occupied row ending after lo, without scanning every slot.
  bool touches(uintptr_t lo, uintptr_t hi) const {
    if (rows == 1) return lo < end && begin < hi;
    for (uintptr_t g = 0; g < groups; ++g) {
      const auto base = begin + g * group_pitch;
      const auto first_end = base + width;
      const auto first = lo < first_end ? 0 : (lo - first_end) / pitch + 1;
      if (first < rows && base + first * pitch < hi) return true;
    }
    return false;
  }

  bool overlaps(const Buffer& b) const {
    if (end <= b.begin || b.end <= begin) return false;
    if (groups * rows > b.groups * b.rows) return b.overlaps(*this);
    for (uintptr_t i = 0; i < groups; ++i) {
      for (uintptr_t j = 0; j < rows; ++j) {
        const auto lo = begin + i * group_pitch + j * pitch;
        if (b.touches(lo, lo + width)) return true;
      }
    }
    return false;
  }

  void check_disjoint(const Buffer& other) const {
    TORCH_CHECK(!overlaps(other), "KDA step fold: ", name, " must not overlap ", other.name);
  }
};

void check_buffers(std::initializer_list<Buffer> writes, std::initializer_list<Buffer> reads) {
  for (auto dst = writes.begin(); dst != writes.end(); ++dst) {
    for (auto prev = writes.begin(); prev != dst; ++prev) dst->check_disjoint(*prev);
    for (const auto& src : reads) dst->check_disjoint(src);
  }
}

step::State counts(const Tensor& pending, int64_t length) {
  TORCH_CHECK(pending.is_cuda() && pending.is_contiguous() && pending.scalar_type() == at::kInt &&
              (pending.dim() == 2 || pending.dim() == 3), "pending must be int32 [layers?,slots,heads]");
  const auto layers = pending.dim() == 2 ? 1 : pending.size(0);
  const auto slots = pending.size(-2), heads = pending.size(-1);
  TORCH_CHECK(layers > 0 && layers <= 65535 && slots > 0 && slots <= INT32_MAX &&
              heads > 0 && heads <= 65535 && layers * heads <= INT32_MAX &&
              length >= 2 && length <= 32, "invalid KDA step fold size");
  step::State s{};
  s.pending = pending.data_ptr<int>();
  s.layers = int(layers);
  s.slots = int(slots);
  s.heads = int(heads);
  s.length = int(length);
  return s;
}

step::State records(const Tensor& h, const Tensor& d, const Tensor& k, const Tensor& g,
                    const Tensor& pending) {
  TORCH_CHECK(d.dim() == pending.dim()+2, "invalid D rank");
  auto s = counts(pending, d.size(-2));
  TORCH_CHECK(s.length >= 4, "KDA step fold requires room for high and low records");
  TORCH_CHECK(h.dim() == pending.dim() + 2 && h.size(-4) > 0 && h.size(-4) <= INT32_MAX,
              "invalid KDA step fold H rank or slot count");
  s.h_slots = int(h.size(-4));
  auto prefix = pending.sizes().vec();
  auto shape = [&](int rows, int cols) {
    auto x = prefix;
    x.push_back(rows);
    x.push_back(cols);
    return x;
  };
  auto h_prefix = prefix;
  h_prefix[h_prefix.size()-2] = s.h_slots;
  h_prefix.push_back(128);
  h_prefix.push_back(64);
  const auto type = h.scalar_type();
  TORCH_CHECK(type == at::kBFloat16 || type == at::kFloat,
              "KDA step fold: H must be BF16 or FP32");
  s.dtype = type == at::kFloat ? pla::kda_mtp::StateDType::kFloat32
                              : pla::kda_mtp::StateDType::kBFloat16;
  check(h, pending, type, h_prefix, "H", false);
  // H may be a strided view of a shared cache pool: only the inner
  // [heads, V, K] block must be tightly k_last contiguous; the slot
  // and layer strides are passed through to the kernel.
  const int64_t vk = h.size(-2) * h.size(-1);
  TORCH_CHECK(h.stride(-1) == 1 && h.stride(-2) == h.size(-1) &&
              h.stride(-3) == vk, "KDA step fold: H inner [heads,V,K] must be k_last contiguous");
  s.h_slot_stride = h.stride(-4);
  s.h_layer_stride = h.dim() >= 5 ? h.stride(-5) : 0;
  const int64_t vec = 16 / h.element_size();
  TORCH_CHECK(s.h_slot_stride % vec == 0 && s.h_layer_stride % vec == 0,
              "KDA step fold: H slot/layer strides must be 16B-aligned");
  const int64_t page = int64_t(s.heads) * vk;
  TORCH_CHECK((s.h_slots == 1 || s.h_slot_stride >= page) &&
              (s.layers == 1 || s.h_layer_stride >= page),
              "KDA step fold: H slot/layer blocks must not overlap");
  if (s.h_slots > 1 && s.layers > 1) {
    // Check the nearest slot offsets for each positive layer difference.
    for (int layer = 1; layer < s.layers; ++layer) {
      const int64_t distance = int64_t(layer) * s.h_layer_stride;
      const int64_t nearest = distance / s.h_slot_stride;
      const int64_t slot = nearest < s.h_slots ? nearest : int64_t(s.h_slots - 1);
      TORCH_CHECK(distance - slot * s.h_slot_stride >= page &&
                  (slot + 1 >= s.h_slots ||
                   (slot + 1) * s.h_slot_stride - distance >= page),
                  "KDA step fold: H slot/layer blocks must not overlap");
    }
  }
  check(d, pending, at::kFloat, shape(s.length,128), "D");
  check(k, pending, at::kFloat, shape(s.length,64), "K");
  check(g, pending, at::kFloat, shape(s.length,64), "log gate");
  aligned(h,16);
  aligned(d,16);
  s.h = h.data_ptr();
  s.d = d.data_ptr<float>();
  s.key = k.data_ptr<float>();
  s.log_g = g.data_ptr<float>();
  return s;
}

void verify(const Tensor& x, const Tensor& g, const Tensor& beta, const Tensor& w,
            const Tensor& al, const Tensor& dt, const Tensor& conv, const Tensor& h,
            const Tensor& d, const Tensor& k, const Tensor& log_g, const Tensor& pending,
            const Tensor& win, const Tensor& slots, const Tensor& record, const Tensor& scratch, const Tensor& cu,
            const Tensor& out, double bound, const std::optional<Tensor>& gate,
            const std::optional<Tensor>& nw, std::optional<double> eps,
            const std::optional<Tensor>& commit_indices,
            const std::optional<Tensor>& mixed_v = std::nullopt) {
  if (pla::bypass::enabled()) return;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && pending.dim() == 2, "expected single-layer KDA inputs");
  c10::cuda::CUDAGuard guard(x.device());
  require_tc02();
  step::Verify p{};
  p.state = records(h,d,k,log_g,pending);
  const int64_t n = slots.numel(), tokens = x.size(0), heads = p.state.heads, width = heads * 256;
  TORCH_CHECK(pending.device() == x.device() && n > 0 && n <= 65535 &&
              tokens % n == 0 && tokens / n >= 2 && tokens / n <= 8 &&
              tokens / n <= p.state.length / 2,
              "expected 2..8 dense tokens per sequence and cache length >= 2 * steps");
  const int steps = int(tokens/n);
  TORCH_CHECK(std::isfinite(bound) && std::isfinite(float(bound)) && bound < 0,
              "expected negative finite lower_bound");
  auto rows = [&](const Tensor& v, int64_t cols, const char* name) {
    check(v,x,at::kBFloat16,{tokens,cols},name,false);
    TORCH_CHECK(v.stride(1) == 1 && v.stride(0) >= cols, "invalid token strides");
    return v.stride(0);
  };
  if (mixed_v) {
    p.xs = rows(x, heads * 128, "mixed_qkv");
    p.xvs = rows(*mixed_v, heads * 128, "mixed_v");
    aligned(x, 4);
    aligned(*mixed_v, 4);
    TORCH_CHECK(p.xs % 2 == 0 && p.xvs % 2 == 0,
                "mixed_qkv and mixed_v need pair-aligned row strides");
  } else {
    p.xs = rows(x, width, "mixed_qkv");
    p.xvs = p.xs;
    aligned(x, 4);
    TORCH_CHECK(p.xs % 2 == 0, "mixed_qkv needs a pair-aligned row stride");
  }
  p.gs = rows(g,heads*64,"g");
  p.bs = rows(beta,heads,"beta");
  check(w,x,at::kFloat,{width,4},"conv_weight");
  check(al,x,at::kFloat,{heads},"A_log");
  check(dt,x,at::kFloat,{heads*64},"dt_bias");
  check(conv,x,at::kBFloat16,{p.state.slots,3,width},"conv_state");
  check(out,x,at::kBFloat16,{1,tokens,heads,128},"out");
  TORCH_CHECK(win.dim() == 4 && win.size(0) > 0 && win.size(0) <= INT32_MAX &&
              win.size(1) >= steps && win.size(1) <= 32, "invalid conv scratch");
  check(win,x,at::kBFloat16,{win.size(0),win.size(1),3,width},"window",false);
  p.wt = win.stride(1);
  p.ws = win.stride(0);
  TORCH_CHECK(win.stride(3) == 1 && win.stride(2) == width &&
              (p.wt == width || p.wt >= 3*width) &&
              p.ws >= (win.size(1)-1)*p.wt + 3*width &&
              (p.ws % 2 == 0) && (p.wt % 2 == 0), "invalid window strides");
  aligned(conv,4);
  aligned(win,4);
  aligned(w,16);
  aligned(out,4);
  p.idx = index_arg(slots,x,n);
  p.record = index_arg(record,x,n);
  p.scratch = index_arg(scratch,x,n);
  p.cu = index_arg(cu,x,n+1);
  p.batch = int(n);
  p.scratch_rows = int(win.size(0));
  p.lower_bound = float(bound);
  p.x = x.data_ptr();
  p.xv = mixed_v ? mixed_v->data_ptr()
                 : static_cast<const uint16_t*>(p.x) + heads * 128;
  p.gate=g.data_ptr(); p.beta=beta.data_ptr();
  p.w=w.data_ptr<float>(); p.al=al.data_ptr<float>(); p.dt=dt.data_ptr<float>();
  p.conv=conv.data_ptr(); p.win=win.data_ptr(); p.o=out.data_ptr();
  TORCH_CHECK(gate.has_value() == nw.has_value() && gate.has_value() == eps.has_value(),
              "norm requires gate, weight and eps together");
  if (gate) {
    p.ns = rows(*gate,heads*128,"onorm_gate");
    check(*nw,x,at::kFloat,{128},"onorm_weight");
    TORCH_CHECK(std::isfinite(float(*eps)) && float(*eps) > 0, "invalid RMS epsilon");
    p.norm=gate->data_ptr(); p.nw=nw->data_ptr<float>(); p.eps=float(*eps);
  }
  if (commit_indices) {
    check(*commit_indices, x, at::kInt, {n}, "commit_indices");
    p.commit_indices = commit_indices->data_ptr<int>();
  }
  // Validate before any head can write the window, records or commit mapping.
  check_buffers({{"H", h}, {"D", d}, {"K", k}, {"log_g", log_g}, {"pending", pending},
                 {"out", out}, {"window", win}, {"commit_indices", commit_indices}},
                {{"conv_state", conv}, {"mixed_qkv", x}, {"mixed_v", mixed_v}, {"g", g}, {"beta", beta},
                 {"weight", w}, {"A_log", al}, {"dt_bias", dt}, {"onorm_gate", gate},
                 {"onorm_weight", nw}, {"slots", slots}, {"record", record},
                 {"scratch", scratch}, {"cu_seqlens", cu}});
  step::verify(p,steps,pla::current_stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// SGLang rolls back the convolution window before publishing. Validate the
// same inputs before that first write and on every direct commit.
template<bool Publish>
void commit(const Tensor& pending, const Tensor& slots, const Tensor& lens, int64_t steps) {
  if (pla::bypass::enabled()) return;
  auto s = counts(pending,steps);
  c10::cuda::CUDAGuard guard(pending.device());
  require_tc02();
  const auto n = slots.numel();
  TORCH_CHECK(n <= 65535 && steps <= 8, "invalid step metadata");
  const auto slot_arg = index_arg(slots, pending, n);
  const auto lens_arg = index_arg(lens, pending, n);
  // One block can overwrite another block's unread index or length.
  check_buffers({{"pending", pending}},
                {{"commit_indices", slots}, {"accept_lens", lens}});
  if constexpr (Publish) {
    step::commit(s, slot_arg, lens_arg, int(n), pla::current_stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Validate every rollback write against the inputs of both kernels, before
// scatter can invalidate an index or an acceptance length read by publish.
void validate_rollback(const Tensor& pending, const Tensor& slots, const Tensor& lens,
                       int64_t steps, const Tensor& conv, const Tensor& window,
                       const Tensor& last, const Tensor& scratch) {
  if (pla::bypass::enabled()) return;
  commit<false>(pending, slots, lens, steps);
  TORCH_CHECK(conv.dim() == 4 && window.dim() == 5 &&
              conv.device() == pending.device() && window.device() == pending.device() &&
              conv.stride(3) == 1 && conv.stride(2) == conv.size(3) &&
              window.stride(4) == 1 && window.stride(3) == window.size(4),
              "expected width-major KDA rollback pools");
  index_arg(last, pending, slots.numel());
  index_arg(scratch, pending, slots.numel());
  const Buffer state("conv_state", conv), counts_out("pending", pending);
  check_buffers({state, counts_out}, {{"commit_indices", slots}, {"accept_lens", lens},
                                     {"last_correct_step_indices", last},
                                     {"intermediate_state_indices", scratch}});
  // A pitched window can have three outer strides. Check layer views
  // separately in that case to preserve disjoint views of a common pool.
  const auto check_window = [&](const Tensor& view) {
    const Buffer src("intermediate_conv_window", view);
    state.check_disjoint(src);
    counts_out.check_disjoint(src);
  };
  if (window.is_contiguous()) {
    check_window(window);
  } else {
    for (int64_t i = 0; i < window.size(0); ++i) check_window(window[i]);
  }
}

void materialize(const Tensor& h,const Tensor& d,const Tensor& k,const Tensor& g,
                 const Tensor& pending,const Tensor& slots,const Tensor& record) {
  if (pla::bypass::enabled()) return;
  auto s = records(h,d,k,g,pending);
  c10::cuda::CUDAGuard guard(pending.device());
  require_tc02();
  const auto n = slots.numel();
  TORCH_CHECK(n <= 65535, "too many slots");
  const auto slot_arg = index_arg(slots, pending, n);
  const auto record_arg = index_arg(record, pending, n);
  check_buffers({{"H", h}, {"D", d}, {"K", k}, {"log_g", g}, {"pending", pending}},
                {{"slots", slots}, {"record", record}});
  if (!n) return;
  // Direct flush needs one owner int per H slot; compacted flush appends the
  // active counter and up to n compacted row indices.
  const int64_t owner_elems =
      step::use_compact_flush(s.heads, s.layers, int(n)) ? s.h_slots + 1 + n : s.h_slots;
  auto owners = at::empty({owner_elems}, pending.options());
  step::flush(s, slot_arg, record_arg, int(n), owners.data_ptr<int>(), pla::current_stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

void register_kda_step_fold(pybind11::module_& m) {
  m.attr("_kda_step_fold_fp64_repair") = pybind11::bool_(pla::kda_mtp::kNativeNumericalProtection);
  m.def("kda_step_fold_verify", &verify,
        pybind11::arg("mixed_qkv"), pybind11::arg("g"), pybind11::arg("beta"),
        pybind11::arg("conv_weight"), pybind11::arg("A_log"), pybind11::arg("dt_bias"),
        pybind11::arg("conv_state"), pybind11::arg("recurrent_state"),
        pybind11::arg("d_cache"), pybind11::arg("k_cache"), pybind11::arg("g_cache"),
        pybind11::arg("pending_lens"), pybind11::arg("intermediate_conv_window"),
        pybind11::arg("ssm_state_indices"), pybind11::arg("record_indices"),
        pybind11::arg("intermediate_state_indices"), pybind11::arg("cu_seqlens"),
        pybind11::arg("out"), pybind11::arg("lower_bound"),
        pybind11::arg("onorm_gate"), pybind11::arg("onorm_weight"),
        pybind11::arg("onorm_eps"), pybind11::arg("commit_indices"),
        pybind11::arg("mixed_v") = std::nullopt);
  m.def("_validate_kda_step_fold_commit", &validate_rollback);
  m.def("kda_step_fold_commit", &commit<true>);
  m.def("kda_step_fold_materialize", &materialize);
}
