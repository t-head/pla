// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "../../../ppu_torch_stream.h"
#include "gdn_replayssm_abi.h"

namespace pla::gdn_replayssm::host {

using T = torch::Tensor;
using OptionalTensor = std::optional<T>;
namespace replay = pla::gdn_replayssm;
enum class Kind { Floating, Float32, Index, Int64, Flush };

inline int64_t multiply(int64_t a, int64_t b) {
  TORCH_CHECK(a >= 0 && b >= 0 &&
                  (b == 0 || a <= std::numeric_limits<int64_t>::max() / b),
              "tensor size/stride product exceeds int64");
  return a * b;
}

inline int64_t add(int64_t a, int64_t b) {
  TORCH_CHECK(a >= 0 && b >= 0 &&
                  a <= std::numeric_limits<int64_t>::max() - b,
              "tensor address span exceeds int64");
  return a + b;
}

inline int integer(int64_t value, const char* name, int64_t minimum = 0) {
  TORCH_CHECK(value >= minimum && value <= std::numeric_limits<int>::max(),
              name, " is outside the supported range");
  return static_cast<int>(value);
}

inline int null_index(int64_t value) {
  return integer(value, "null_block_id", std::numeric_limits<int>::min());
}

inline int capacity(int64_t value, const char* name) {
  const int result = integer(value, name, 1);
  TORCH_CHECK((value & (value - 1)) == 0, name, " must be a power of two");
  return result;
}

inline int window(int64_t steps, int64_t length) {
  TORCH_CHECK(steps > 0 && steps <= 32, "max_spec_len must be in [1, 32]");
  TORCH_CHECK(length >= steps,
              "max_cache_len must be at least max_spec_len");
  return static_cast<int>(steps);
}

inline void shape(const T& t, std::initializer_list<int64_t> sizes, const char* name) {
  TORCH_CHECK(t.sizes() == at::IntArrayRef(sizes), name, " has an invalid shape");
}

inline void same_dtype(const T& a, const T& b, const char* name) {
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), name, " has an incompatible dtype");
}

inline replay::DType dtype(const T& t) {
  switch (t.scalar_type()) {
    case at::kFloat: return replay::F32;
    case at::kHalf: return replay::F16;
    case at::kBFloat16: return replay::BF16;
    case at::kInt: return replay::I32;
    case at::kLong: return replay::I64;
    case at::kChar: return replay::I8;
    default: TORCH_CHECK(false, "unsupported tensor dtype");
  }
}

inline replay::Tensor pack(const T& t) {
  replay::Tensor result{};
  TORCH_CHECK(t.dim() <= 6, "GDN replay tensors support at most six dimensions");
  result.data = t.data_ptr();
  result.dtype = dtype(t);
  for (int i = 0; i < t.dim(); ++i) result.stride[i] = t.stride(i);
  return result;
}

inline float checked_epsilon(int norm_policy, double epsilon) {
  TORCH_CHECK(norm_policy >= 0 && norm_policy <= 2, "invalid norm_policy");
  TORCH_CHECK(std::isfinite(epsilon) && epsilon >= 0 &&
                  epsilon <= std::numeric_limits<float>::max(),
              "epsilon must be finite, nonnegative and representable as float32");
  return static_cast<float>(epsilon);
}

inline c10::Device checked_device(const T& t) {
  TORCH_CHECK(t.defined() && t.is_cuda(), "GDN replay requires CUDA tensors");
  return t.device();
}

class Checks {
  struct Entry {
    const T* tensor;
    const char* name;
    uintptr_t start;
    uintptr_t end;
    bool writes;
    bool fast;
    bool empty;
  };
  c10::Device device_;
  Entry entries_[24];
  size_t n_entries_ = 0;

 public:
  explicit Checks(const T& reference) : device_(checked_device(reference)) {}

  replay::Tensor tensor(const T& t, const char* name, int rank, int inner,
                        Kind kind, bool writes = false) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == device_,
                name, " must be on the same CUDA device");
    TORCH_CHECK(t.layout() == at::kStrided && t.dim() == rank && rank <= 6 &&
                    !t.is_conj() && !t.is_neg(), name, " has an unsupported layout");
    const auto type = t.scalar_type();
    const bool floating = type == at::kFloat || type == at::kHalf || type == at::kBFloat16;
    const bool index = type == at::kInt || type == at::kLong;
    TORCH_CHECK((kind == Kind::Floating && floating) ||
                    (kind == Kind::Float32 && type == at::kFloat) ||
                    (kind == Kind::Index && index) ||
                    (kind == Kind::Int64 && type == at::kLong) ||
                    (kind == Kind::Flush && (index || type == at::kChar)),
                name, " has an unsupported dtype");
    replay::DType dt{};
    switch (type) {
      case at::kFloat: dt = replay::F32; break;
      case at::kHalf: dt = replay::F16; break;
      case at::kBFloat16: dt = replay::BF16; break;
      case at::kInt: dt = replay::I32; break;
      case at::kLong: dt = replay::I64; break;
      case at::kChar: dt = replay::I8; break;
      default: TORCH_CHECK(false, "unsupported tensor dtype");
    }
    replay::Tensor result{};
    void* const ptr = t.data_ptr();
    result.data = ptr;
    result.dtype = dt;
    uintptr_t start = 0, end_ptr = 0;
    bool contig, empty;
    if (rank == 1) {
      const int64_t sz = t.size(0);
      const int64_t st = t.stride(0);
      result.stride[0] = st;
      empty = sz == 0;
      contig = sz <= 1 || st == 1;
      TORCH_CHECK(st >= 0, name, " has a negative stride");
      if (inner == 1) {
        TORCH_CHECK(contig, name, " must have contiguous inner dimensions");
      }
      if (!empty) {
        const int64_t span = contig ? sz : add(1, multiply(sz - 1, st));
        const int64_t bytes = multiply(span, t.element_size());
        const int64_t end = add(multiply(t.storage_offset(), t.element_size()), bytes);
        TORCH_CHECK(static_cast<uint64_t>(end) <= t.storage().nbytes(),
                    name, " exceeds its backing storage");
        if (writes && sz > 1) {
          TORCH_CHECK(st >= 1, name, " has overlapping writable elements");
        }
        start = reinterpret_cast<uintptr_t>(ptr);
        end_ptr = start + static_cast<uintptr_t>(bytes);
      }
    } else {
      const int64_t numel = t.numel();
      empty = numel == 0;
      contig = t.is_contiguous();
      for (int i = 0; i < rank; ++i) result.stride[i] = t.stride(i);
      if (contig) {
        if (!empty) {
          const int64_t bytes = multiply(numel, t.element_size());
          const int64_t end = add(multiply(t.storage_offset(), t.element_size()), bytes);
          TORCH_CHECK(static_cast<uint64_t>(end) <= t.storage().nbytes(),
                      name, " exceeds its backing storage");
          start = reinterpret_cast<uintptr_t>(ptr);
          end_ptr = start + static_cast<uintptr_t>(bytes);
        }
      } else {
        int64_t expected = 1;
        int64_t span = empty ? 0 : 1;
        std::pair<int64_t, int64_t> axes[6];
        size_t n_axes = 0;
        for (int i = rank - 1; i >= 0; --i) {
          const int64_t st_i = result.stride[i];
          const int64_t sz_i = t.size(i);
          TORCH_CHECK(st_i >= 0, name, " has a negative stride");
          if (i >= rank - inner) {
            TORCH_CHECK(sz_i <= 1 || st_i == expected,
                        name, " must have contiguous inner dimensions");
            expected = multiply(expected, sz_i);
          }
          if (span != 0) span = add(span, multiply(sz_i - 1, st_i));
          if (sz_i > 1) axes[n_axes++] = {st_i, sz_i};
        }
        if (span != 0) {
          const int64_t bytes = multiply(span, t.element_size());
          const int64_t end = add(multiply(t.storage_offset(), t.element_size()), bytes);
          TORCH_CHECK(static_cast<uint64_t>(end) <= t.storage().nbytes(),
                      name, " exceeds its backing storage");
          start = reinterpret_cast<uintptr_t>(ptr);
          end_ptr = start + static_cast<uintptr_t>(bytes);
        }
        if (writes && span != 0) {
          std::sort(axes, axes + n_axes);
          int64_t occupied = 1;
          for (size_t k = 0; k < n_axes; ++k) {
            TORCH_CHECK(axes[k].first >= occupied, name, " has overlapping writable elements");
            occupied = add(occupied, multiply(axes[k].first, axes[k].second - 1));
          }
        }
      }
    }
    TORCH_CHECK(n_entries_ < 24, "too many GDN replay tensors");
    entries_[n_entries_++] = {&t, name, start, end_ptr, writes, contig, empty};
    return result;
  }

  void aliases() const {
    for (size_t i = 0; i < n_entries_; ++i) {
      for (size_t j = i + 1; j < n_entries_; ++j) {
        const auto& a = entries_[i];
        const auto& b = entries_[j];
        if (!(a.writes || b.writes) || a.empty || b.empty) continue;
        bool disjoint = a.end <= b.start || b.end <= a.start;
        if (!disjoint && !(a.fast && b.fast)) {
          const auto overlap = at::get_overlap_status(*a.tensor, *b.tensor);
          disjoint = overlap == at::MemOverlapStatus::No;
        }
        TORCH_CHECK(disjoint, a.name, " and ", b.name,
                    " overlap or cannot be proven disjoint across a writable tensor");
      }
    }
  }
};

void bind_hlm(pybind11::module_&);
void bind_sglang(pybind11::module_&);

}  // namespace pla::gdn_replayssm::host
