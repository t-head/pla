// SPDX-License-Identifier: Apache-2.0
#include "../../gdn_replayssm/common/gdn_replayssm_host.h"
#include "gdn_replayssm_sglang_abi.h"
#include "gdn_replayssm_sglang_step_fold_verify.h"

#include <new>
#include <string_view>
#include <vector>
#include <torch/csrc/autograd/python_variable.h>

namespace pla::gdn_replayssm::host {
namespace {

bool supports_step_fold_device(const T& input) {
  const auto* prop = at::cuda::getDeviceProperties(input.get_device());
  return prop->major == 8 && prop->minor == 9 && std::string_view(prop->name) == "ZW-M890P";
}

// Check the physical per-rank layout before accessing any device data.
// A false return always leaves all five writable buffers untouched.
bool try_step_fold_verify(
    const T& q, const T& k, const T& v,
    const T& a, const T& b, const T& A_log, const T& dt_bias,
    const T& out, const T& checkpoint, const T& d, const T& keys,
    const T& gates, const OptionalTensor& offsets, const T& states,
    const T& replay, const T& write, const T& base,
    const T& flush, const T& decays, float scale, int64_t spec_len, bool reduced_projection) {
  using namespace step_fold;
  if (!q.is_cuda() || q.dim() != 3 || spec_len < 2 || spec_len > MaxSteps ||
      !std::isfinite(scale) || scale <= 0 || states.dim() != 1 ||
      checkpoint.dim() != 4 || d.dim() != 4) {
    return false;
  }
  constexpr int packed = 2 * H * K + HV * V;
  const auto batch = states.size(0);
  const auto rows = q.size(0);
  const auto slots = checkpoint.size(0), rings = d.size(0);
  // The state address is 64-bit. Row offsets and ring addresses are int32.
  if (batch < 1 || batch > std::numeric_limits<int>::max() / (packed * spec_len) ||
      (offsets ? rows > batch * spec_len : rows != batch * spec_len) ||
      slots < 1 || slots > 65536 || rings < 1 || rings > 16384) {
    return false;
  }
  auto matches = [&](const T& t, at::ScalarType type, at::IntArrayRef shape) {
    return t.device() == q.device() && t.layout() == at::kStrided &&
           t.scalar_type() == type && t.sizes() == shape && !t.is_neg();
  };
  auto dense = [&](const T& t, at::ScalarType type, at::IntArrayRef shape) {
    return matches(t, type, shape) && t.is_contiguous();
  };
  auto aligned = [](const T& t, size_t bytes) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
  };
  auto projection = [&](const T& t, int heads, int dim) {
    return matches(t, at::kBFloat16, {rows, heads, dim}) &&
           t.stride(1) == dim && t.stride(2) == 1 && aligned(t, 16);
  };
  StateType state_type;
  switch (checkpoint.scalar_type()) {
    case at::kBFloat16: state_type = StateType::BF16; break;
    case at::kHalf: state_type = StateType::FP16; break;
    case at::kFloat: state_type = StateType::FP32; break;
    default: return false;
  }
  if (!projection(q, H, K) || !projection(k, H, K) || !projection(v, HV, V) ||
      !dense(out, at::kBFloat16, {rows, HV, V}) ||
      !dense(checkpoint, checkpoint.scalar_type(), {slots, HV, V, K}) || !aligned(checkpoint, 128)) {
    return false;
  }
  if (q.stride(0) != k.stride(0) ||
      !((q.stride(0) == packed && v.stride(0) == packed) ||
        (q.stride(0) == H * K && v.stride(0) == HV * V))) {
    return false;
  }
  const bool fp32_bias = dense(dt_bias, at::kFloat, {HV});
  if (!matches(a, at::kBFloat16, {rows, HV}) || !matches(b, at::kBFloat16, {rows, HV}) ||
      a.strides() != b.strides() || a.stride(1) != 1 ||
      (a.stride(0) != HV && a.stride(0) != 2 * HV) ||
      !dense(A_log, at::kFloat, {HV}) ||
      (!fp32_bias && !dense(dt_bias, at::kBFloat16, {HV})) ||
      !dense(d, at::kFloat, {rings, HV, Ring, V}) ||
      !dense(keys, at::kFloat, {rings, H, Ring, K}) || !aligned(keys, 16) ||
      !dense(gates, at::kFloat, {rings, HV, Ring}) ||
      !dense(decays, at::kFloat, {rings, HV, MaxSteps + 1}) ||
      (offsets && !dense(*offsets, at::kInt, {batch + 1})) ||
      !dense(states, at::kInt, {batch}) ||
      !dense(replay, at::kInt, {batch}) || !dense(write, at::kInt, {rings}) ||
      !dense(base, at::kInt, {rings}) || !dense(flush, at::kChar, {rings})) {
    return false;
  }

  const c10::cuda::CUDAGuard guard(q.device());
  if (!supports_step_fold_device(q)) return false;
  // Validate all writable ranges against each other and the strided views.
  Checks check(q);
  for (auto* t : {&q, &k, &v, &a, &b, &A_log, &dt_bias, &decays})
    check.tensor(*t, "step-fold input", t->dim(), 0, Kind::Floating);
  if (offsets) check.tensor(*offsets, "offsets", 1, 1, Kind::Index);
  for (auto* t : {&states, &replay, &write, &base})
    check.tensor(*t, "step-fold index", 1, 1, Kind::Index);
  check.tensor(flush, "is_flush", 1, 1, Kind::Flush);
  for (auto* t : {&out, &checkpoint, &d, &keys, &gates})
    check.tensor(*t, "step-fold output", t->dim(), t->dim(), Kind::Floating, true);
  check.aliases();
  auto bf = [](const T& t) { return static_cast<step_fold::BF16*>(t.data_ptr()); };
  Args args{
      bf(q), bf(k), bf(v), bf(a), bf(b), A_log.data_ptr<float>(),
      fp32_bias ? dt_bias.data_ptr<float>() : nullptr, fp32_bias ? nullptr : bf(dt_bias),
      bf(out), checkpoint.data_ptr(), d.data_ptr<float>(), keys.data_ptr<float>(),
      gates.data_ptr<float>(), offsets ? offsets->data_ptr<int>() : nullptr, states.data_ptr<int>(),
      replay.data_ptr<int>(), write.data_ptr<int>(), base.data_ptr<int>(),
      flush.data_ptr<int8_t>(), decays.data_ptr<float>(),
      static_cast<int>(q.stride(0)), static_cast<int>(a.stride(0)),
      static_cast<int>(slots), static_cast<int>(rings), static_cast<int>(rows),
      static_cast<int>(spec_len), scale};
  launch_step_fold_verify(args, state_type, reduced_projection,
                          static_cast<int>(batch), pla::current_stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

void prepare_step_fold_decays(const T& gates, const T& decays, const T& pending,
                              const T& slots, const T& indices, const T& counts, const T& base) {
  using namespace step_fold;
  Checks check(gates);
  DecayArgs p{};
  p.gates = check.tensor(gates, "gates", 4, 4, Kind::Float32);
  p.decays = check.tensor(decays, "decays", 4, 4, Kind::Float32, true);
  p.pending = check.tensor(pending, "pending_rows", 1, 1, Kind::Index, true);
  p.slots = check.tensor(slots, "state_indices", 1, 0, Kind::Index);
  p.replay = check.tensor(indices, "replay_indices", 1, 0, Kind::Index);
  p.counts = check.tensor(counts, "write_pos", 1, 1, Kind::Index);
  p.base = check.tensor(base, "cache_base", 1, 1, Kind::Index);
  p.layers = integer(gates.size(0), "layers", 1);
  p.replay_slots = integer(gates.size(1), "replay slots", 1);
  p.state_slots = integer(pending.numel(), "state slots", 1);
  p.batch = integer(slots.numel(), "batch");
  TORCH_CHECK(p.layers <= std::numeric_limits<int>::max() / HV && p.batch <= 65535,
              "step-fold decay grid is too large");
  shape(gates, {p.layers, p.replay_slots, HV, Ring}, "gates");
  shape(decays, {p.layers, p.replay_slots, HV, MaxSteps + 1}, "decays");
  shape(indices, {p.batch}, "replay_indices");
  shape(counts, {p.replay_slots}, "write_pos");
  shape(base, {p.replay_slots}, "cache_base");
  check.aliases();
  if (!p.batch) return;
  const c10::cuda::CUDAGuard guard(gates.device());
  TORCH_CHECK(supports_step_fold_device(gates), "prepare_step_fold_decays requires ZW-M890P");
  launch_prepare_step_fold_decays(p, pla::current_stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

replay::Commit prepare_commit(const T& state, const T& d, const T& keys, const T& g,
                              const OptionalTensor& dr, const OptionalTensor& kr,
                              const T& slots, const T& indices, const T& wp,
                              const T& base, const T& flush, const T& accepted,
                              const OptionalTensor& track, const OptionalTensor& steps,
                              int64_t null_slot) {
  TORCH_CHECK(dr.has_value() == kr.has_value(), "residual caches must be supplied together");
  TORCH_CHECK(track.has_value() == steps.has_value(), "tracking indices and steps must be supplied together");
  replay::Commit p{};
  p.extended_base = true;
  p.residual = dr.has_value();
  p.tracking = track.has_value();
  p.null_slot = null_index(null_slot);
  Checks check(state);
  p.state = check.tensor(state, "checkpoint_state", 5, 3, Kind::Floating, true);
  p.d = check.tensor(d, "d_cache", 5, 3, Kind::Floating);
  p.keys = check.tensor(keys, "k_cache", 5, 3, Kind::Floating);
  p.g = check.tensor(g, "g_cache", 4, 2, Kind::Float32);
  p.slots = check.tensor(slots, "state_batch_indices", 1, 0, Kind::Index);
  p.replay = check.tensor(indices, "replay_indices", 1, 0, Kind::Index);
  p.wp = check.tensor(wp, "write_pos", 1, 0, Kind::Index, true);
  p.base = check.tensor(base, "cache_base", 1, 0, Kind::Index, true);
  p.flush = check.tensor(flush, "is_flush", 1, 0, Kind::Flush, true);
  p.accepted = check.tensor(accepted, "accept_lens", 1, 0, Kind::Index);
  p.layers = integer(state.size(0), "layers", 1);
  p.state_slots = integer(state.size(1), "state slots");
  p.replay_slots = integer(wp.size(0), "replay slots");
  p.batch = integer(slots.size(0), "batch");
  p.heads = integer(keys.size(2), "H", 1);
  p.value_heads = integer(state.size(2), "HV", 1);
  p.value_dim = integer(state.size(3), "V", 1);
  p.key_dim = integer(state.size(4), "K", 1);
  p.capacity = capacity(d.size(3), "cache capacity");
  TORCH_CHECK(p.key_dim <= 256 && (p.key_dim & (p.key_dim - 1)) == 0,
              "commit K must be a power of two in [1, 256]");
  TORCH_CHECK(p.value_heads % p.heads == 0, "HV must be divisible by H");
  TORCH_CHECK(d.size(0) == p.layers && d.size(1) == p.replay_slots &&
              d.size(2) == p.value_heads && d.size(3) == p.capacity && d.size(4) == p.value_dim,
              "d_cache has an invalid shape");
  TORCH_CHECK(keys.size(0) == p.layers && keys.size(1) == p.replay_slots &&
              keys.size(2) == p.heads && keys.size(3) == p.capacity && keys.size(4) == p.key_dim,
              "k_cache has an invalid shape");
  TORCH_CHECK(g.size(0) == p.layers && g.size(1) == p.replay_slots &&
              g.size(2) == p.value_heads && g.size(3) == p.capacity,
              "g_cache has an invalid shape");
  TORCH_CHECK(indices.size(0) == p.batch, "replay_indices has an invalid shape");
  TORCH_CHECK(accepted.size(0) == p.batch, "accept_lens has an invalid shape");
  TORCH_CHECK(base.size(0) == p.replay_slots, "cache_base has an invalid shape");
  TORCH_CHECK(flush.size(0) == p.replay_slots, "is_flush has an invalid shape");
  same_dtype(keys, d, "k_cache");
  if (dr) {
    p.dr = check.tensor(*dr, "d_residual_cache", 5, 3, Kind::Floating);
    p.kr = check.tensor(*kr, "k_residual_cache", 5, 3, Kind::Floating);
    TORCH_CHECK(dr->size(0) == p.layers && dr->size(1) == p.replay_slots &&
                dr->size(2) == p.value_heads && dr->size(3) == p.capacity && dr->size(4) == p.value_dim,
                "d_residual_cache has an invalid shape");
    TORCH_CHECK(kr->size(0) == p.layers && kr->size(1) == p.replay_slots &&
                kr->size(2) == p.heads && kr->size(3) == p.capacity && kr->size(4) == p.key_dim,
                "k_residual_cache has an invalid shape");
    same_dtype(*dr, d, "d_residual_cache");
    same_dtype(*kr, d, "k_residual_cache");
  }
  if (track) {
    p.track = check.tensor(*track, "mamba_track_indices", 1, 0, Kind::Index);
    p.steps = check.tensor(*steps, "mamba_steps_to_track", 1, 0, Kind::Index);
    TORCH_CHECK(track->size(0) == p.batch, "mamba_track_indices has an invalid shape");
    TORCH_CHECK(steps->size(0) == p.batch, "mamba_steps_to_track has an invalid shape");
  }
  check.aliases();
  return p;
}

void materialize_and_finish(const replay::Commit& p, const replay::SglangCommitPlan& plan,
                            hggcStream_t stream) {
  if (p.batch) {
    replay::launch_sglang_materialize(p, plan, stream);
    replay::launch_sglang_finish(p, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

replay::ConvIndexArg conv_index_arg(const T& t, int64_t batch, c10::Device dev, const char* name) {
  TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == dev && t.layout() == at::kStrided &&
              !t.is_conj() && !t.is_neg(),
              name, " must be an int32 or int64 tensor on state CUDA device");
  TORCH_CHECK(t.dim() == 1 && t.size(0) == batch, name, " has an invalid shape");
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              name, " must be int32 or int64");
  TORCH_CHECK(t.stride(0) >= 0, name, " must have non-negative stride");
  return {batch ? t.data_ptr() : nullptr, t.stride(0), t.scalar_type() == at::kLong};
}

void prepare_conv_scatter(const T& pool, const T& window, c10::Device dev,
                          const replay::ConvIndexArg& dst_idx,
                          const replay::ConvIndexArg& step_idx,
                          const replay::ConvIndexArg& src_idx,
                          const replay::ConvIndexArg& track_idx,
                          const replay::ConvIndexArg& track_step,
                          int batch, int null_slot, bool has_track,
                          std::vector<replay::ConvScatterParams>& out) {
  TORCH_CHECK(pool.defined() && window.defined() && pool.is_cuda() && window.is_cuda() &&
              pool.device() == dev && window.device() == dev,
              "conv states and windows must be on the replay CUDA device");
  TORCH_CHECK(pool.layout() == at::kStrided && window.layout() == at::kStrided &&
              !pool.is_conj() && !pool.is_neg() && !window.is_conj() && !window.is_neg(),
              "conv states and windows must be strided tensors");
  TORCH_CHECK(pool.dim() == 4 && window.dim() == 5,
              "conv states and windows must have ranks 4 and 5");
  TORCH_CHECK(pool.size(0) == window.size(0) && pool.size(2) == window.size(3) &&
              pool.size(3) == window.size(4),
              "conv states and windows must have matching layer and entry shapes");
  TORCH_CHECK(pool.scalar_type() == window.scalar_type(),
              "conv states and windows must have matching dtype");
  const size_t elem = pool.element_size();
  TORCH_CHECK(elem == 1 || elem == 2 || elem == 4 || elem == 8,
              "conv scatter: unsupported element size");
  TORCH_CHECK((pool.size(3) == 1 || pool.stride(3) == 1) &&
              (pool.size(2) == 1 || pool.stride(2) == pool.size(3)),
              "the conv state entry must be contiguous");
  for (int i = 0; i < 4; ++i) TORCH_CHECK(pool.stride(i) >= 0, "conv pool must have non-negative strides");
  for (int i = 0; i < 5; ++i) TORCH_CHECK(window.stride(i) >= 0, "conv window must have non-negative strides");
  if (pool.numel() == 0 || window.numel() == 0) return;
  TORCH_CHECK(pool.size(0) <= 65535 && batch <= 65535, "conv scatter exceeds launch grid limits");
  replay::ConvScatterParams sc{};
  sc.src = window.data_ptr();
  sc.dst = pool.data_ptr();
  sc.dst_idx = dst_idx;
  sc.step_idx = step_idx;
  sc.src_idx = src_idx;
  sc.track_idx = track_idx;
  sc.track_step = track_step;
  sc.src_s0 = window.stride(0);
  sc.src_s1 = window.stride(1);
  sc.src_s2 = window.stride(2);
  sc.src_s3 = window.stride(3);
  sc.src_s4 = window.stride(4);
  sc.dst_s0 = pool.stride(0);
  sc.dst_s1 = pool.stride(1);
  sc.dst_s2 = pool.stride(2);
  sc.dst_s3 = pool.stride(3);
  sc.layers = static_cast<int>(pool.size(0));
  sc.dim = integer(pool.size(2), "conv dim", 1);
  sc.km1 = integer(pool.size(3), "conv km1", 1);
  sc.batch = batch;
  sc.src_req_size = integer(window.size(1), "conv src_req_size", 1);
  sc.src_step_size = integer(window.size(2), "conv src_step_size", 1);
  sc.dst_req_size = integer(pool.size(1), "conv dst_req_size", 1);
  sc.elem_bytes = static_cast<int>(elem);
  sc.null_slot = null_slot;
  sc.has_track = has_track;
  out.push_back(sc);
}

replay::Cursors cursor_policy(int length, std::optional<int64_t> max_steps,
                              bool fold_every_commit, std::optional<int64_t> buffer_len,
                              int null_slot) {
  replay::Cursors p{};
  p.capacity = length;
  TORCH_CHECK(fold_every_commit || max_steps.has_value(),
              "the lazy fold needs max_spec_len for its early flush");
  p.max_steps = fold_every_commit ? p.capacity : window(*max_steps, length);
  p.buffer_len = capacity(buffer_len.value_or(length), "cache_buf_len");
  TORCH_CHECK(p.buffer_len >= p.capacity, "cache_buf_len must be >= max_cache_len");
  p.null_slot = null_slot;
  p.fold_every_commit = fold_every_commit;
  return p;
}

bool fast_prepare_commit(const T& state, const T& d, const T& keys, const T& g,
                         const OptionalTensor& dr, const OptionalTensor& kr,
                         const T& slots, const T& indices, const T& wp,
                         const T& base, const T& flush, const T& accepted,
                         const OptionalTensor& track, const OptionalTensor& steps,
                         int64_t null_slot, replay::Commit& p, int& dev_idx) {
  if (dr.has_value() != kr.has_value() || track.has_value() != steps.has_value()) return false;
  if (null_slot < std::numeric_limits<int>::min() || null_slot > std::numeric_limits<int>::max()) {
    return false;
  }
  if (!state.defined() || !state.is_cuda() || state.layout() != at::kStrided || state.dim() != 5 ||
      state.is_conj() || state.is_neg() || !state.is_contiguous()) {
    return false;
  }
  dev_idx = static_cast<int>(state.get_device());
  const int64_t layers = state.size(0);
  const int64_t state_slots = state.size(1);
  const int64_t hv = state.size(2);
  const int64_t v = state.size(3);
  const int64_t k = state.size(4);
  if (layers < 1 || layers > std::numeric_limits<int>::max() ||
      state_slots <= 0 || state_slots > std::numeric_limits<int>::max() ||
      hv < 1 || hv > std::numeric_limits<int>::max() ||
      v < 1 || v > std::numeric_limits<int>::max() ||
      k < 1 || k > 256 || (k & (k - 1)) != 0) {
    return false;
  }
  if (!wp.defined() || !wp.is_cuda() || wp.get_device() != dev_idx || wp.dim() != 1 ||
      !slots.defined() || !slots.is_cuda() || slots.get_device() != dev_idx || slots.dim() != 1 ||
      !d.defined() || !d.is_cuda() || d.get_device() != dev_idx || d.dim() != 5 ||
      !keys.defined() || !keys.is_cuda() || keys.get_device() != dev_idx || keys.dim() != 5 ||
      !g.defined() || !g.is_cuda() || g.get_device() != dev_idx || g.dim() != 4) {
    return false;
  }
  const int64_t replay_slots = wp.size(0);
  const int64_t batch = slots.size(0);
  const int64_t h = keys.size(2);
  const int64_t cap = d.size(3);
  if (replay_slots <= 0 || replay_slots > std::numeric_limits<int>::max() ||
      batch <= 0 || batch > std::numeric_limits<int>::max() ||
      h < 1 || h > std::numeric_limits<int>::max() || (hv % h) != 0 ||
      cap < 1 || cap > std::numeric_limits<int>::max() || (cap & (cap - 1)) != 0) {
    return false;
  }
  auto check_float = [&](const T& t, replay::Tensor& dst, int rank,
                         uintptr_t& lo, uintptr_t& hi) -> bool {
    if (!t.defined() || !t.is_cuda() || t.get_device() != dev_idx ||
        t.layout() != at::kStrided || t.dim() != rank || t.is_conj() || t.is_neg() ||
        !t.is_contiguous()) {
      return false;
    }
    const auto st = t.scalar_type();
    size_t elem = 0;
    if (st == at::kFloat) { dst.dtype = replay::F32; elem = 4; }
    else if (st == at::kHalf) { dst.dtype = replay::F16; elem = 2; }
    else if (st == at::kBFloat16) { dst.dtype = replay::BF16; elem = 2; }
    else return false;
    const int64_t numel = t.numel();
    const int64_t off = t.storage_offset();
    if (numel <= 0 || off < 0 ||
        static_cast<uint64_t>(numel) > std::numeric_limits<uint64_t>::max() / elem ||
        static_cast<uint64_t>(off) > std::numeric_limits<uint64_t>::max() / elem) {
      return false;
    }
    const uint64_t bytes = static_cast<uint64_t>(numel) * elem;
    const uint64_t off_bytes = static_cast<uint64_t>(off) * elem;
    if (off_bytes > t.storage().nbytes() || bytes > t.storage().nbytes() - off_bytes) return false;
    void* ptr = t.data_ptr();
    if (!ptr) return false;
    dst.data = ptr;
    for (int i = 0; i < rank; ++i) dst.stride[i] = t.stride(i);
    lo = reinterpret_cast<uintptr_t>(ptr);
    hi = lo + static_cast<uintptr_t>(bytes);
    return true;
  };
  auto check_1d = [&](const T& t, int64_t len, Kind kind, replay::Tensor& dst,
                      uintptr_t& lo, uintptr_t& hi) -> bool {
    if (!t.defined() || !t.is_cuda() || t.get_device() != dev_idx ||
        t.layout() != at::kStrided || t.dim() != 1 || t.size(0) != len ||
        t.stride(0) != 1 || t.is_conj() || t.is_neg()) {
      return false;
    }
    const auto st = t.scalar_type();
    size_t elem = 0;
    if (st == at::kInt) { dst.dtype = replay::I32; elem = 4; }
    else if (st == at::kLong) { dst.dtype = replay::I64; elem = 8; }
    else if (kind == Kind::Flush && st == at::kChar) { dst.dtype = replay::I8; elem = 1; }
    else return false;
    const int64_t off = t.storage_offset();
    if (off < 0 || static_cast<uint64_t>(len) > std::numeric_limits<uint64_t>::max() / elem ||
        static_cast<uint64_t>(off) > std::numeric_limits<uint64_t>::max() / elem) {
      return false;
    }
    const uint64_t bytes = static_cast<uint64_t>(len) * elem;
    const uint64_t off_bytes = static_cast<uint64_t>(off) * elem;
    if (off_bytes > t.storage().nbytes() || bytes > t.storage().nbytes() - off_bytes) return false;
    void* ptr = t.data_ptr();
    if (!ptr) return false;
    dst.data = ptr;
    dst.stride[0] = 1;
    lo = reinterpret_cast<uintptr_t>(ptr);
    hi = lo + static_cast<uintptr_t>(bytes);
    return true;
  };
  if (d.size(0) != layers || d.size(1) != replay_slots || d.size(2) != hv ||
      d.size(3) != cap || d.size(4) != v ||
      keys.size(0) != layers || keys.size(1) != replay_slots || keys.size(2) != h ||
      keys.size(3) != cap || keys.size(4) != k ||
      keys.scalar_type() != d.scalar_type() ||
      g.size(0) != layers || g.size(1) != replay_slots || g.size(2) != hv ||
      g.size(3) != cap || g.scalar_type() != at::kFloat) {
    return false;
  }
  uintptr_t lo[14]{}, hi[14]{};
  int n = 10;
  // Indices 0..3 are writable (state, wp, base, flush).
  if (!check_float(state, p.state, 5, lo[0], hi[0]) ||
      !check_1d(wp, replay_slots, Kind::Index, p.wp, lo[1], hi[1]) ||
      !check_1d(base, replay_slots, Kind::Index, p.base, lo[2], hi[2]) ||
      !check_1d(flush, replay_slots, Kind::Flush, p.flush, lo[3], hi[3]) ||
      !check_float(d, p.d, 5, lo[4], hi[4]) ||
      !check_float(keys, p.keys, 5, lo[5], hi[5]) ||
      !check_float(g, p.g, 4, lo[6], hi[6]) ||
      !check_1d(slots, batch, Kind::Index, p.slots, lo[7], hi[7]) ||
      !check_1d(indices, batch, Kind::Index, p.replay, lo[8], hi[8]) ||
      !check_1d(accepted, batch, Kind::Index, p.accepted, lo[9], hi[9])) {
    return false;
  }
  if (dr) {
    if (dr->dim() != 5 || kr->dim() != 5 ||
        dr->size(0) != layers || dr->size(1) != replay_slots || dr->size(2) != hv ||
        dr->size(3) != cap || dr->size(4) != v ||
        kr->size(0) != layers || kr->size(1) != replay_slots || kr->size(2) != h ||
        kr->size(3) != cap || kr->size(4) != k ||
        dr->scalar_type() != d.scalar_type() || kr->scalar_type() != d.scalar_type() ||
        !check_float(*dr, p.dr, 5, lo[n], hi[n]) ||
        !check_float(*kr, p.kr, 5, lo[n + 1], hi[n + 1])) {
      return false;
    }
    n += 2;
  }
  if (track) {
    if (!check_1d(*track, batch, Kind::Index, p.track, lo[n], hi[n]) ||
        !check_1d(*steps, batch, Kind::Index, p.steps, lo[n + 1], hi[n + 1])) {
      return false;
    }
    n += 2;
  }
  for (int i = 0; i < 4; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (lo[i] < hi[j] && lo[j] < hi[i]) return false;
    }
  }
  p.extended_base = true;
  p.residual = dr.has_value();
  p.tracking = track.has_value();
  p.null_slot = static_cast<int>(null_slot);
  p.layers = static_cast<int>(layers);
  p.state_slots = static_cast<int>(state_slots);
  p.replay_slots = static_cast<int>(replay_slots);
  p.batch = static_cast<int>(batch);
  p.heads = static_cast<int>(h);
  p.value_heads = static_cast<int>(hv);
  p.value_dim = static_cast<int>(v);
  p.key_dim = static_cast<int>(k);
  p.capacity = static_cast<int>(cap);
  return true;
}

void commit_impl(const T& state, const T& d, const T& keys, const T& g,
                 const OptionalTensor& dr, const OptionalTensor& kr,
                 const T& slots, const T& indices, const T& wp,
                 const T& base, const T& flush, const T& accepted,
                 const OptionalTensor& track, const OptionalTensor& steps,
                 int64_t null_slot) {
  replay::Commit p{};
  int dev_idx = -1;
  if (!fast_prepare_commit(state, d, keys, g, dr, kr, slots, indices, wp, base, flush,
                           accepted, track, steps, null_slot, p, dev_idx)) {
    p = prepare_commit(state, d, keys, g, dr, kr, slots, indices, wp, base, flush,
                       accepted, track, steps, null_slot);
    dev_idx = static_cast<int>(state.device().index());
  }
  const auto plan = replay::plan_sglang_materialize(p);
  c10::cuda::OptionalCUDAGuard guard;
  if (dev_idx != c10::cuda::current_device()) guard.reset_device(c10::Device(c10::kCUDA, dev_idx));
  materialize_and_finish(p, plan, pla::current_stream(dev_idx));
}

void commit(T state, T d, T keys, T g, OptionalTensor dr, OptionalTensor kr,
            T slots, T indices, T wp, T base, T flush, T accepted,
            OptionalTensor track, OptionalTensor steps, int64_t null_slot) {
  commit_impl(state, d, keys, g, dr, kr, slots, indices, wp, base, flush,
              accepted, track, steps, null_slot);
}

// Hold a reference for the call even if a user has replaced the module attribute.
PyObject* call_fallback(PyObject* self, const char* name, PyObject* const* args,
                        Py_ssize_t nargs, PyObject* kwnames) {
  auto callable = pybind11::reinterpret_steal<pybind11::object>(PyObject_GetAttrString(self, name));
  if (!callable) return nullptr;
  return PyObject_Vectorcall(callable.ptr(), args, static_cast<size_t>(nargs), kwnames);
}

// Tensor checks, argument unpacking and the launch can all throw.
template <auto Fn>
PyObject* guarded_fastcall(PyObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
  try {
    return Fn(self, args, nargs, kwnames);
  } catch (python_error& e) {
    e.restore();
  } catch (pybind11::error_already_set& e) {
    e.restore();
  } catch (const c10::IndexError& e) {
    PyErr_SetString(PyExc_IndexError, e.what());
  } catch (const c10::ValueError& e) {
    PyErr_SetString(PyExc_ValueError, e.what());
  } catch (const c10::TypeError& e) {
    PyErr_SetString(PyExc_TypeError, e.what());
  } catch (const std::invalid_argument& e) {
    PyErr_SetString(PyExc_ValueError, e.what());
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "unknown GDN replay error");
  }
  return nullptr;
}

inline bool opt_tensor_arg(PyObject* obj, OptionalTensor& out) {
  if (obj == Py_None) {
    out.reset();
    return true;
  }
  if (THPVariable_Check(obj)) {
    out = THPVariable_Unpack(obj);
    return true;
  }
  return false;
}

PyObject* py_commit(PyObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
  if (kwnames != nullptr || nargs != 15 ||
      !THPVariable_Check(args[0]) || !THPVariable_Check(args[1]) ||
      !THPVariable_Check(args[2]) || !THPVariable_Check(args[3]) ||
      !THPVariable_Check(args[6]) || !THPVariable_Check(args[7]) ||
      !THPVariable_Check(args[8]) || !THPVariable_Check(args[9]) ||
      !THPVariable_Check(args[10]) || !THPVariable_Check(args[11]) ||
      !PyLong_CheckExact(args[14])) {
    return call_fallback(self, "_commit_pybind", args, nargs, kwnames);
  }
  OptionalTensor dr, kr, track, steps;
  if (!opt_tensor_arg(args[4], dr) || !opt_tensor_arg(args[5], kr) ||
      !opt_tensor_arg(args[12], track) || !opt_tensor_arg(args[13], steps)) {
    return call_fallback(self, "_commit_pybind", args, nargs, kwnames);
  }
  const int64_t null_slot = PyLong_AsLongLong(args[14]);
  if (PyErr_Occurred()) {
    PyErr_Clear();
    return call_fallback(self, "_commit_pybind", args, nargs, kwnames);
  }
  commit_impl(THPVariable_Unpack(args[0]), THPVariable_Unpack(args[1]),
              THPVariable_Unpack(args[2]), THPVariable_Unpack(args[3]),
              dr, kr,
              THPVariable_Unpack(args[6]), THPVariable_Unpack(args[7]),
              THPVariable_Unpack(args[8]), THPVariable_Unpack(args[9]),
              THPVariable_Unpack(args[10]), THPVariable_Unpack(args[11]),
              track, steps, null_slot);
  Py_RETURN_NONE;
}

void cursors_impl(const T& wp, const T& base, const T& flush, const T& accepted, const T& indices, const T& slots,
                  int64_t length, std::optional<int64_t> max_steps, bool fold_every_commit,
                  std::optional<int64_t> buffer_len, int64_t null_slot) {
  auto p = cursor_policy(capacity(length, "max_cache_len"), max_steps, fold_every_commit,
                         buffer_len, null_index(null_slot));
  // All non-fast arguments, including unsupported layouts and overlapping
  // cursor views, go through the same validation as circular commit.
  Checks check(wp);
  p.wp = check.tensor(wp, "write_pos", 1, 0, Kind::Index, true);
  p.base = check.tensor(base, "cache_base", 1, 0, Kind::Index, true);
  p.flush = check.tensor(flush, "is_flush", 1, 0, Kind::Flush, true);
  p.accepted = check.tensor(accepted, "num_accepted", 1, 0, Kind::Index);
  p.replay = check.tensor(indices, "replay_indices", 1, 0, Kind::Index);
  p.slots = check.tensor(slots, "state_batch_indices", 1, 0, Kind::Index);
  p.batch = integer(indices.size(0), "batch");
  shape(slots, {p.batch}, "state_batch_indices");
  p.replay_slots = integer(wp.size(0), "replay slots");
  shape(base, {p.replay_slots}, "cache_base");
  shape(flush, {p.replay_slots}, "is_flush");
  shape(accepted, {p.batch}, "num_accepted");
  check.aliases();
  const int stream_dev = static_cast<int>(wp.device().index());
  c10::cuda::OptionalCUDAGuard guard;
  if (stream_dev != c10::cuda::current_device()) guard.reset_device(wp.device());
  if (p.batch != 0) replay::launch_cursors(p, pla::current_stream(stream_dev));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cursors(T wp, T base, T flush, T accepted, T indices, T slots,
             int64_t length, std::optional<int64_t> max_steps, bool fold_every_commit,
             std::optional<int64_t> buffer_len, int64_t null_slot) {
  cursors_impl(wp, base, flush, accepted, indices, slots, length, max_steps,
               fold_every_commit, buffer_len, null_slot);
}

PyObject* py_cursors(PyObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
  if (kwnames != nullptr || nargs != 11 ||
      !THPVariable_Check(args[0]) || !THPVariable_Check(args[1]) || !THPVariable_Check(args[2]) ||
      !THPVariable_Check(args[3]) || !THPVariable_Check(args[4]) || !THPVariable_Check(args[5]) ||
      !PyLong_CheckExact(args[6]) || !(args[7] == Py_None || PyLong_CheckExact(args[7])) ||
      !PyBool_Check(args[8]) || !(args[9] == Py_None || PyLong_CheckExact(args[9])) ||
      !PyLong_CheckExact(args[10])) {
    return call_fallback(self, "_cursors_pybind", args, nargs, kwnames);
  }
  if (args[7] == Py_None && args[8] == Py_False) {
    PyErr_SetString(PyExc_ValueError, "the lazy fold needs max_spec_len for its early flush");
    return nullptr;
  }
  const int64_t length = PyLong_AsLongLong(args[6]);
  const bool fold_every_commit = args[8] == Py_True;
  const int64_t max_steps_raw = args[7] == Py_None ? length : PyLong_AsLongLong(args[7]);
  const int64_t buffer_raw = args[9] == Py_None ? length : PyLong_AsLongLong(args[9]);
  const int64_t null_slot = PyLong_AsLongLong(args[10]);
  if (PyErr_Occurred()) {
    PyErr_Clear();
    return call_fallback(self, "_cursors_pybind", args, nargs, kwnames);
  }
  if (length >= 1 && length <= std::numeric_limits<int>::max() && (length & (length - 1)) == 0 &&
      null_slot >= std::numeric_limits<int>::min() && null_slot <= std::numeric_limits<int>::max() &&
      (fold_every_commit || (max_steps_raw > 0 && max_steps_raw <= 32 && length >= max_steps_raw)) &&
      buffer_raw >= length && buffer_raw <= std::numeric_limits<int>::max() && (buffer_raw & (buffer_raw - 1)) == 0) {
    const T& wp = THPVariable_Unpack(args[0]);
    const T& base = THPVariable_Unpack(args[1]);
    const T& flush = THPVariable_Unpack(args[2]);
    const T& accepted = THPVariable_Unpack(args[3]);
    const T& indices = THPVariable_Unpack(args[4]);
    const T& slots = THPVariable_Unpack(args[5]);
    const auto* wp_i = wp.unsafeGetTensorImpl();
    const auto* base_i = base.unsafeGetTensorImpl();
    const auto* flush_i = flush.unsafeGetTensorImpl();
    const auto* acc_i = accepted.unsafeGetTensorImpl();
    const auto* idx_i = indices.unsafeGetTensorImpl();
    const auto* slot_i = slots.unsafeGetTensorImpl();
    auto vector_arg = [](const c10::TensorImpl* t) {
      return t->is_cuda() && t->layout() == at::kStrided && t->dim() == 1 &&
             !t->is_conj() && !t->is_neg();
    };
    if (vector_arg(wp_i) && vector_arg(base_i) && vector_arg(flush_i) &&
        vector_arg(acc_i) && vector_arg(idx_i) && vector_arg(slot_i)) {
      const int dev_idx = wp_i->device().index();
      const int64_t b_sz = idx_i->size(0);
      const int64_t r_sz = wp_i->size(0);
      const int64_t s0 = wp_i->stride(0), s1 = base_i->stride(0), s2 = flush_i->stride(0),
                    s3 = acc_i->stride(0), s4 = idx_i->stride(0), s5 = slot_i->stride(0);
      if (b_sz >= 0 && r_sz > 0 &&
          b_sz <= std::numeric_limits<int>::max() && r_sz <= std::numeric_limits<int>::max() &&
          s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0 && s4 >= 0 && s5 >= 0 &&
          (r_sz <= 1 || (s0 > 0 && s1 > 0 && s2 > 0)) &&
          idx_i->device().index() == dev_idx &&
          base_i->device().index() == dev_idx && base_i->size(0) == r_sz &&
          flush_i->device().index() == dev_idx && flush_i->size(0) == r_sz &&
          acc_i->device().index() == dev_idx && acc_i->size(0) == b_sz &&
          slot_i->device().index() == dev_idx && slot_i->size(0) == b_sz) {
        auto idx_dt = [](const c10::TensorImpl* ti, replay::DType& dt, size_t& elem) -> bool {
          const auto st = c10::typeMetaToScalarType(ti->dtype());
          if (st == at::kInt) { dt = replay::I32; elem = 4; return true; }
          if (st == at::kLong) { dt = replay::I64; elem = 8; return true; }
          return false;
        };
        auto fl_dt = [](const c10::TensorImpl* ti, replay::DType& dt, size_t& elem) -> bool {
          const auto st = c10::typeMetaToScalarType(ti->dtype());
          if (st == at::kChar) { dt = replay::I8; elem = 1; return true; }
          if (st == at::kInt) { dt = replay::I32; elem = 4; return true; }
          if (st == at::kLong) { dt = replay::I64; elem = 8; return true; }
          return false;
        };
        replay::DType dt[6];
        size_t elem[6];
        void* ptr[6] = {wp.data_ptr(), base.data_ptr(), flush.data_ptr(),
                        accepted.data_ptr(), indices.data_ptr(), slots.data_ptr()};
        if (idx_dt(wp_i, dt[0], elem[0]) && idx_dt(base_i, dt[1], elem[1]) &&
            fl_dt(flush_i, dt[2], elem[2]) && idx_dt(acc_i, dt[3], elem[3]) &&
            idx_dt(idx_i, dt[4], elem[4]) && idx_dt(slot_i, dt[5], elem[5]) &&
            (b_sz == 0 || (ptr[0] && ptr[1] && ptr[2] && ptr[3] && ptr[4] && ptr[5]))) {
          const int64_t len[6] = {r_sz, r_sz, r_sz, b_sz, b_sz, b_sz};
          const int64_t str[6] = {s0, s1, s2, s3, s4, s5};
          const c10::TensorImpl* tensors[] = {wp_i, base_i, flush_i, acc_i, idx_i, slot_i};
          bool span_ok = true;
          uintptr_t lo[6]{}, hi[6]{};
          for (int k = 0; k < 6; ++k) {
            lo[k] = reinterpret_cast<uintptr_t>(ptr[k]);
            if (len[k] == 0) { hi[k] = lo[k]; continue; }
            const int64_t n1 = len[k] - 1;
            if (str[k] > (std::numeric_limits<int64_t>::max() - 1) / std::max<int64_t>(1, n1)) { span_ok = false; break; }
            const uint64_t elems = static_cast<uint64_t>(n1 * str[k] + 1);
            const auto offset = tensors[k]->storage_offset();
            const auto available = tensors[k]->storage().nbytes() / elem[k];
            if (offset < 0 || uint64_t(offset) > available || elems > available - uint64_t(offset)) {
              span_ok = false;
              break;
            }
            const size_t bytes = static_cast<size_t>(elems) * elem[k];
            if (lo[k] > std::numeric_limits<uintptr_t>::max() - bytes) { span_ok = false; break; }
            hi[k] = lo[k] + bytes;
          }
          bool alias = !span_ok;
          for (int i = 0; i < 3 && !alias; ++i) {
            for (int j = i + 1; j < 6; ++j) {
              if (lo[i] < hi[j] && lo[j] < hi[i]) {
                alias = true;
                break;
              }
            }
          }
          if (!alias) {
            if (b_sz == 0) { Py_RETURN_NONE; }
            auto make_1d = [](void* data, replay::DType d, int64_t stride0) -> replay::Tensor {
              replay::Tensor t{};
              t.data = data;
              t.stride[0] = stride0;
              t.dtype = d;
              return t;
            };
            replay::Cursors p{};
            p.capacity = static_cast<int>(length);
            p.max_steps = fold_every_commit ? p.capacity : static_cast<int>(max_steps_raw);
            p.buffer_len = static_cast<int>(buffer_raw);
            p.null_slot = static_cast<int>(null_slot);
            p.fold_every_commit = fold_every_commit;
            p.batch = static_cast<int>(b_sz);
            p.replay_slots = static_cast<int>(r_sz);
            p.wp = make_1d(ptr[0], dt[0], s0);
            p.base = make_1d(ptr[1], dt[1], s1);
            p.flush = make_1d(ptr[2], dt[2], s2);
            p.accepted = make_1d(ptr[3], dt[3], s3);
            p.replay = make_1d(ptr[4], dt[4], s4);
            p.slots = make_1d(ptr[5], dt[5], s5);
            c10::cuda::OptionalCUDAGuard guard;
            if (dev_idx != c10::cuda::current_device()) guard.reset_device(c10::Device(c10::kCUDA, dev_idx));
            replay::launch_cursors(p, pla::current_stream(dev_idx));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            Py_RETURN_NONE;
          }
        }
      }
    }
  }
  const std::optional<int64_t> max_steps =
      args[7] == Py_None ? std::nullopt : std::optional<int64_t>(max_steps_raw);
  const std::optional<int64_t> buffer_len =
      args[9] == Py_None ? std::nullopt : std::optional<int64_t>(buffer_raw);
  cursors_impl(THPVariable_Unpack(args[0]), THPVariable_Unpack(args[1]),
               THPVariable_Unpack(args[2]), THPVariable_Unpack(args[3]),
               THPVariable_Unpack(args[4]), THPVariable_Unpack(args[5]),
               length, max_steps, fold_every_commit, buffer_len, null_slot);
  Py_RETURN_NONE;
}

void commit_after_verify_impl(const T& state, const T& d, const T& keys, const T& g,
                              const OptionalTensor& dr, const OptionalTensor& kr,
                              const T& slots, const T& indices, const T& wp,
                              const T& base, const T& flush, const T& accepted,
                              const OptionalTensor& track, const OptionalTensor& steps,
                              int64_t null_slot, std::optional<int64_t> max_steps,
                              bool fold_every_commit,
                              const OptionalTensor& conv_slots_out,
                              const OptionalTensor& conv_track_steps_out,
                              const OptionalTensor& conv_src_out) {
  replay::Commit p{};
  int dev_idx = -1;
  if (!fast_prepare_commit(state, d, keys, g, dr, kr, slots, indices, wp, base, flush,
                           accepted, track, steps, null_slot, p, dev_idx)) {
    p = prepare_commit(state, d, keys, g, dr, kr, slots, indices, wp, base, flush,
                       accepted, track, steps, null_slot);
    dev_idx = static_cast<int>(state.device().index());
  }
  auto cursor = cursor_policy(p.capacity, max_steps, fold_every_commit, std::nullopt, p.null_slot);
  cursor.wp = p.wp;
  cursor.base = p.base;
  cursor.flush = p.flush;
  cursor.accepted = p.accepted;
  cursor.replay = p.replay;
  cursor.slots = p.slots;
  cursor.batch = p.batch;
  cursor.replay_slots = p.replay_slots;

  const auto dev = c10::Device(c10::kCUDA, dev_idx);
  replay::ConvScatterOut conv{};
  if (conv_slots_out || conv_track_steps_out || conv_src_out) {
    auto check_out = [&](const OptionalTensor& out, const char* name) -> int32_t* {
      if (!out) return nullptr;
      TORCH_CHECK(out->is_cuda() && out->device() == dev, name, " must be on state CUDA device");
      TORCH_CHECK(out->dim() == 1 && out->size(0) == p.batch && out->stride(0) == 1,
                  name, " has an invalid shape or stride");
      TORCH_CHECK(out->scalar_type() == at::kInt, name, " must be int32");
      return static_cast<int32_t*>(out->data_ptr());
    };
    conv.slots = check_out(conv_slots_out, "conv_slots_out");
    conv.track_steps = check_out(conv_track_steps_out, "conv_track_steps_out");
    conv.src = check_out(conv_src_out, "conv_src_out");
    if (conv.track_steps) {
      TORCH_CHECK(track && steps, "conv_track_steps_out requires mamba_track_indices and mamba_steps_to_track");
      TORCH_CHECK(track->scalar_type() == at::kInt && track->stride(0) == 1 &&
                  steps->scalar_type() == at::kInt && steps->stride(0) == 1,
                  "mamba tracking tensors must be contiguous int32");
      conv.track_in = static_cast<const int32_t*>(track->data_ptr());
      conv.steps_in = static_cast<const int32_t*>(steps->data_ptr());
    }
    if (conv.slots || conv.track_steps || conv.src) {
      TORCH_CHECK(slots.scalar_type() == at::kInt && slots.stride(0) == 1,
                  "state_batch_indices must be contiguous int32");
      TORCH_CHECK((!conv.slots || (conv.slots != conv.track_steps && conv.slots != conv.src &&
                                   conv.slots != p.slots.data && conv.slots != conv.track_in &&
                                   conv.slots != conv.steps_in)) &&
                  (!conv.track_steps || (conv.track_steps != conv.src && conv.track_steps != p.slots.data &&
                                         conv.track_steps != conv.track_in && conv.track_steps != conv.steps_in)) &&
                  (!conv.src || (conv.src != p.slots.data && conv.src != conv.track_in &&
                                 conv.src != conv.steps_in)),
                  "conv scatter outputs must not alias inputs or each other");
    }
  }

  const auto plan = replay::plan_sglang_materialize(p);
  c10::cuda::OptionalCUDAGuard guard;
  if (dev_idx != c10::cuda::current_device()) guard.reset_device(dev);
  const auto stream = pla::current_stream(dev_idx);
  if (p.batch && plan.fast.shared == 0 && plan.fast.tile_v == 32 && p.extended_base &&
      replay::can_fuse_sglang_cursors_finish(cursor)) {
    replay::launch_sglang_materialize_after_verify(p, plan, cursor.max_steps, cursor.fold_every_commit, stream);
    replay::launch_sglang_cursors_finish(cursor, p.state_slots, stream, conv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (cursor.batch) {
    replay::launch_cursors(cursor, stream);
  }
  materialize_and_finish(p, plan, stream);
  if (cursor.batch && (conv.slots || conv.track_steps || conv.src)) {
    replay::launch_sglang_conv_scatter_prep(cursor, conv, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void commit_after_verify(T state, T d, T keys, T g, OptionalTensor dr, OptionalTensor kr,
                         T slots, T indices, T wp, T base, T flush, T accepted,
                         OptionalTensor track, OptionalTensor steps, int64_t null_slot,
                         std::optional<int64_t> max_steps, bool fold_every_commit) {
  commit_after_verify_impl(state, d, keys, g, dr, kr, slots, indices, wp, base, flush, accepted,
                           track, steps, null_slot, max_steps, fold_every_commit,
                           std::nullopt, std::nullopt, std::nullopt);
}

PyObject* py_commit_after_verify(PyObject* self, PyObject* const* args,
                                 Py_ssize_t nargs, PyObject* kwnames) {
  if (kwnames != nullptr || nargs != 17 ||
      !THPVariable_Check(args[0]) || !THPVariable_Check(args[1]) ||
      !THPVariable_Check(args[2]) || !THPVariable_Check(args[3]) ||
      !THPVariable_Check(args[6]) || !THPVariable_Check(args[7]) ||
      !THPVariable_Check(args[8]) || !THPVariable_Check(args[9]) ||
      !THPVariable_Check(args[10]) || !THPVariable_Check(args[11]) ||
      !PyLong_CheckExact(args[14]) ||
      !(args[15] == Py_None || PyLong_CheckExact(args[15])) ||
      !PyBool_Check(args[16])) {
    return call_fallback(self, "_commit_after_verify_pybind", args, nargs, kwnames);
  }
  OptionalTensor dr, kr, track, steps;
  if (!opt_tensor_arg(args[4], dr) || !opt_tensor_arg(args[5], kr) ||
      !opt_tensor_arg(args[12], track) || !opt_tensor_arg(args[13], steps)) {
    return call_fallback(self, "_commit_after_verify_pybind", args, nargs, kwnames);
  }
  const int64_t null_slot = PyLong_AsLongLong(args[14]);
  const std::optional<int64_t> max_steps =
      args[15] == Py_None ? std::nullopt : std::optional<int64_t>(PyLong_AsLongLong(args[15]));
  const bool fold_every_commit = args[16] == Py_True;
  if (PyErr_Occurred()) {
    PyErr_Clear();
    return call_fallback(self, "_commit_after_verify_pybind", args, nargs, kwnames);
  }
  commit_after_verify_impl(THPVariable_Unpack(args[0]), THPVariable_Unpack(args[1]),
                           THPVariable_Unpack(args[2]), THPVariable_Unpack(args[3]),
                           dr, kr,
                           THPVariable_Unpack(args[6]), THPVariable_Unpack(args[7]),
                           THPVariable_Unpack(args[8]), THPVariable_Unpack(args[9]),
                           THPVariable_Unpack(args[10]), THPVariable_Unpack(args[11]),
                           track, steps, null_slot, max_steps, fold_every_commit,
                           std::nullopt, std::nullopt, std::nullopt);
  Py_RETURN_NONE;
}

// Windows may intentionally overlap across steps. Only a destination must
// have unique storage for every element.
struct ScatterAccess {
  const T* tensor;
  uintptr_t begin, end;
  bool writes;
};

ScatterAccess scatter_access(const T& t, bool writes) {
  int64_t span = t.numel();
  if (!t.is_contiguous()) {
    span = 1;
    std::pair<int64_t, int64_t> axes[5];
    int n = 0;
    TORCH_CHECK(t.dim() <= 5, "unexpected conv argument rank");
    for (int i = 0; i < t.dim(); ++i) {
      if (t.size(i) > 1) axes[n++] = {t.stride(i), t.size(i)};
    }
    if (writes) std::sort(axes, axes + n);
    for (int i = 0; i < n; ++i) {
      const auto [stride, count] = axes[i];
      TORCH_CHECK(!writes || stride >= span, "conv scatter destination has overlapping elements");
      span = add(span, multiply(stride, count - 1));
    }
  }
  const auto bytes = multiply(span, t.element_size());
  const auto end = add(multiply(t.storage_offset(), t.element_size()), bytes);
  TORCH_CHECK(static_cast<uint64_t>(end) <= t.storage().nbytes(), "conv argument exceeds backing storage");
  const auto begin = reinterpret_cast<uintptr_t>(t.data_ptr());
  TORCH_CHECK(begin && begin <= std::numeric_limits<uintptr_t>::max() - bytes,
              "invalid conv argument address");
  return {&t, begin, begin + static_cast<uintptr_t>(bytes), writes};
}

void commit_after_verify_with_conv_impl(
    const T& state, const T& d, const T& keys, const T& g,
    const OptionalTensor& dr, const OptionalTensor& kr,
    const T& slots, const T& indices, const T& wp,
    const T& base, const T& flush, const T& accepted,
    const OptionalTensor& track, const OptionalTensor& steps,
    int64_t null_slot, std::optional<int64_t> max_steps, bool fold_every_commit,
    const std::vector<T>& conv_pools, const std::vector<T>& conv_windows,
    const T& last_correct_step_indices, const OptionalTensor& src_indices_raw) {
  TORCH_CHECK(conv_pools.size() == conv_windows.size(),
              "conv states and windows must have matching lengths");
  replay::Commit p{};
  int dev_idx = -1;
  if (!fast_prepare_commit(state, d, keys, g, dr, kr, slots, indices, wp, base, flush,
                           accepted, track, steps, null_slot, p, dev_idx)) {
    p = prepare_commit(state, d, keys, g, dr, kr, slots, indices, wp, base, flush,
                       accepted, track, steps, null_slot);
    dev_idx = static_cast<int>(state.device().index());
  }
  auto cursor = cursor_policy(p.capacity, max_steps, fold_every_commit, std::nullopt, p.null_slot);
  cursor.wp = p.wp;
  cursor.base = p.base;
  cursor.flush = p.flush;
  cursor.accepted = p.accepted;
  cursor.replay = p.replay;
  cursor.slots = p.slots;
  cursor.batch = p.batch;
  cursor.replay_slots = p.replay_slots;
  const auto dev = c10::Device(c10::kCUDA, dev_idx);

  std::vector<replay::ConvScatterParams> scatters;
  if (p.batch > 0 && !conv_pools.empty()) {
    bool any_nonempty = false;
    for (const auto& pool : conv_pools) {
      if (pool.defined() && pool.numel() > 0) { any_nonempty = true; break; }
    }
    if (any_nonempty) {
      const auto dst_idx = conv_index_arg(slots, p.batch, dev, "state_batch_indices");
      const auto step_idx = conv_index_arg(last_correct_step_indices, p.batch, dev, "last_correct_step_indices");
      const auto src_idx = src_indices_raw
          ? conv_index_arg(*src_indices_raw, p.batch, dev, "src_indices_raw")
          : replay::ConvIndexArg{};
      const bool has_track = track.has_value();
      const auto trk_idx = has_track
          ? conv_index_arg(*track, p.batch, dev, "mamba_track_indices")
          : replay::ConvIndexArg{};
      const auto trk_step = has_track
          ? conv_index_arg(*steps, p.batch, dev, "mamba_steps_to_track")
          : replay::ConvIndexArg{};
      // Commit has already validated the replay tensors against one another.
      // Validate the additional reads and writes before advancing any cursor.
      std::vector<ScatterAccess> accesses;
      accesses.reserve(16 + 2 * conv_pools.size());
      auto add_access = [&](const T& t, bool writes, bool check_overlap) {
        if (t.numel() == 0) return;
        const auto a = scatter_access(t, writes);
        if (check_overlap) {
          for (const auto& b : accesses) {
            if (!(a.writes || b.writes) || a.begin >= b.end || b.begin >= a.end) continue;
            TORCH_CHECK(at::get_overlap_status(t, *b.tensor) == at::MemOverlapStatus::No,
                        "conv scatter would alias another argument");
          }
        }
        accesses.push_back(a);
      };
      for (const T* t : {&state, &wp, &base, &flush}) add_access(*t, true, false);
      for (const T* t : {&d, &keys, &g, &slots, &indices, &accepted}) add_access(*t, false, false);
      for (const auto* opt : {&dr, &kr, &track, &steps}) {
        if (*opt) add_access(**opt, false, false);
      }
      add_access(last_correct_step_indices, false, true);
      if (src_indices_raw) add_access(*src_indices_raw, false, true);
      scatters.reserve(conv_pools.size());
      for (size_t i = 0; i < conv_pools.size(); ++i) {
        if (conv_pools[i].numel() == 0) continue;
        prepare_conv_scatter(conv_pools[i], conv_windows[i], dev, dst_idx, step_idx, src_idx,
                             trk_idx, trk_step, p.batch, p.null_slot, has_track, scatters);
        if (conv_windows[i].numel() != 0) {
          add_access(conv_pools[i], true, true);
          add_access(conv_windows[i], false, true);
        }
      }
    }
  }

  const auto plan = replay::plan_sglang_materialize(p);
  c10::cuda::OptionalCUDAGuard guard;
  if (dev_idx != c10::cuda::current_device()) guard.reset_device(dev);
  const auto stream = pla::current_stream(dev_idx);
  if (p.batch && plan.fast.shared == 0 && plan.fast.tile_v == 32 && p.extended_base &&
      replay::can_fuse_sglang_cursors_finish(cursor)) {
    replay::launch_sglang_materialize_after_verify(p, plan, cursor.max_steps, cursor.fold_every_commit, stream);
    if (scatters.size() == 1 &&
        replay::try_finish_and_scatter_single(cursor, p.state_slots, scatters.front(), stream)) {
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    replay::launch_sglang_cursors_finish(cursor, p.state_slots, stream);
  } else {
    if (cursor.batch) replay::launch_cursors(cursor, stream);
    materialize_and_finish(p, plan, stream);
  }
  for (const auto& sc : scatters) {
    replay::launch_sglang_conv_scatter(sc, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void commit_after_verify_with_conv(
    T state, T d, T keys, T g, OptionalTensor dr, OptionalTensor kr,
    T slots, T indices, T wp, T base, T flush, T accepted,
    OptionalTensor track, OptionalTensor steps, int64_t null_slot,
    std::optional<int64_t> max_steps, bool fold_every_commit,
    std::vector<T> conv_pools, std::vector<T> conv_windows,
    T last_correct_step_indices, OptionalTensor src_indices_raw) {
  commit_after_verify_with_conv_impl(
      state, d, keys, g, dr, kr, slots, indices, wp, base, flush, accepted,
      track, steps, null_slot, max_steps, fold_every_commit,
      conv_pools, conv_windows, last_correct_step_indices, src_indices_raw);
}

bool unpack_tensor_seq(PyObject* obj, std::vector<T>& out) {
  if (!PyTuple_CheckExact(obj) && !PyList_CheckExact(obj)) return false;
  const Py_ssize_t n = PyTuple_CheckExact(obj) ? PyTuple_GET_SIZE(obj) : PyList_GET_SIZE(obj);
  out.clear();
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PyTuple_CheckExact(obj) ? PyTuple_GET_ITEM(obj, i) : PyList_GET_ITEM(obj, i);
    if (!THPVariable_Check(item)) return false;
    out.push_back(THPVariable_Unpack(item));
  }
  return true;
}

PyObject* py_commit_after_verify_with_conv(PyObject* self, PyObject* const* args,
                                           Py_ssize_t nargs, PyObject* kwnames) {
  if (kwnames != nullptr || nargs != 21 ||
      !THPVariable_Check(args[0]) || !THPVariable_Check(args[1]) ||
      !THPVariable_Check(args[2]) || !THPVariable_Check(args[3]) ||
      !THPVariable_Check(args[6]) || !THPVariable_Check(args[7]) ||
      !THPVariable_Check(args[8]) || !THPVariable_Check(args[9]) ||
      !THPVariable_Check(args[10]) || !THPVariable_Check(args[11]) ||
      !PyLong_CheckExact(args[14]) ||
      !(args[15] == Py_None || PyLong_CheckExact(args[15])) ||
      !PyBool_Check(args[16]) ||
      !THPVariable_Check(args[19])) {
    return call_fallback(self, "_commit_after_verify_with_conv_pybind", args, nargs, kwnames);
  }
  OptionalTensor dr, kr, track, steps, src_indices_raw;
  if (!opt_tensor_arg(args[4], dr) || !opt_tensor_arg(args[5], kr) ||
      !opt_tensor_arg(args[12], track) || !opt_tensor_arg(args[13], steps) ||
      !opt_tensor_arg(args[20], src_indices_raw)) {
    return call_fallback(self, "_commit_after_verify_with_conv_pybind", args, nargs, kwnames);
  }
  std::vector<T> conv_pools, conv_windows;
  if (!unpack_tensor_seq(args[17], conv_pools) || !unpack_tensor_seq(args[18], conv_windows)) {
    return call_fallback(self, "_commit_after_verify_with_conv_pybind", args, nargs, kwnames);
  }
  const int64_t null_slot = PyLong_AsLongLong(args[14]);
  const std::optional<int64_t> max_steps =
      args[15] == Py_None ? std::nullopt : std::optional<int64_t>(PyLong_AsLongLong(args[15]));
  const bool fold_every_commit = args[16] == Py_True;
  if (PyErr_Occurred()) {
    PyErr_Clear();
    return call_fallback(self, "_commit_after_verify_with_conv_pybind", args, nargs, kwnames);
  }
  commit_after_verify_with_conv_impl(
      THPVariable_Unpack(args[0]), THPVariable_Unpack(args[1]),
      THPVariable_Unpack(args[2]), THPVariable_Unpack(args[3]),
      dr, kr,
      THPVariable_Unpack(args[6]), THPVariable_Unpack(args[7]),
      THPVariable_Unpack(args[8]), THPVariable_Unpack(args[9]),
      THPVariable_Unpack(args[10]), THPVariable_Unpack(args[11]),
      track, steps, null_slot, max_steps, fold_every_commit,
      conv_pools, conv_windows, THPVariable_Unpack(args[19]), src_indices_raw);
  Py_RETURN_NONE;
}

}  // namespace

void bind_sglang(pybind11::module_& m) {
  m.attr("step_fold_state_dtypes") = pybind11::make_tuple("bfloat16", "float16", "float32");
  m.attr("supports_fixed_step_fold") = true;
  using pybind11::arg;
  m.def("prepare_step_fold_decays", &prepare_step_fold_decays,
        "Prepare all layers after cursor advancement. Write pending_rows and FP32 decay factors in place.",
        arg("gates"), arg("decays"), arg("pending_rows"), arg("state_indices"),
        arg("replay_indices"), arg("write_pos"), arg("cache_base"));
  m.def("try_step_fold_verify", &try_step_fold_verify,
        arg("q"), arg("k"), arg("v"), arg("a"), arg("b"), arg("A_log"), arg("dt_bias"),
        arg("out"), arg("checkpoint"), arg("d"), arg("keys"), arg("gates"), arg("offsets"),
        arg("states"), arg("replay"), arg("write"), arg("base"), arg("flush"), arg("decays"),
        arg("scale"), arg("spec_len"), arg("reduced_projection") = false);

  pybind11::cpp_function commit_fb(&commit);
  pybind11::cpp_function cursors_fb(&cursors);
  pybind11::cpp_function cav_fb(&commit_after_verify);
  pybind11::cpp_function cav_conv_fb(&commit_after_verify_with_conv);
  m.add_object("_commit_pybind", commit_fb);
  m.add_object("_cursors_pybind", cursors_fb);
  m.add_object("_commit_after_verify_pybind", cav_fb);
  m.add_object("_commit_after_verify_with_conv_pybind", cav_conv_fb);
  static PyMethodDef fast_methods[] = {
      {"commit", reinterpret_cast<PyCFunction>(guarded_fastcall<py_commit>), METH_FASTCALL | METH_KEYWORDS, nullptr},
      {"cursors", reinterpret_cast<PyCFunction>(guarded_fastcall<py_cursors>), METH_FASTCALL | METH_KEYWORDS, nullptr},
      {"commit_after_verify", reinterpret_cast<PyCFunction>(guarded_fastcall<py_commit_after_verify>), METH_FASTCALL | METH_KEYWORDS, nullptr},
      {"commit_after_verify_with_conv", reinterpret_cast<PyCFunction>(guarded_fastcall<py_commit_after_verify_with_conv>), METH_FASTCALL | METH_KEYWORDS, nullptr},
      {nullptr, nullptr, 0, nullptr},
  };
  if (PyModule_AddFunctions(m.ptr(), fast_methods) != 0) {
    throw pybind11::error_already_set();
  }
}

}  // namespace pla::gdn_replayssm::host
