#pragma once
// SPDX-License-Identifier: BSD-3-Clause
namespace pla::gdn_mega_fusion {
enum class GdnMegaFusionMode {
  Decode,
  Verify,
  EagleTree,
  RaggedVerify,
  ReplaySSM,
  MIS,
  Tracking
};
enum class GdnMegaFusionProjectionLayout { PackedQkv, ProjectedQkvzBa };
enum class GdnMegaFusionTokenLayout {
  FixedPhysicalRows,
  CompactFixedStepWithEmpty,
  Ragged
};
enum class GdnMegaFusionLaunchResult { Unsupported, Launched };
} // namespace pla::gdn_mega_fusion

// SPDX-License-Identifier: BSD-3-Clause
#if !defined(__HGGCCC__)
#include <ATen/ATen.h>
#include <optional>
#include <string>

namespace pla::gdn_mega_fusion {
using OptionalTensor = std::optional<at::Tensor>;

struct GdnMegaFusionRequest {
  GdnMegaFusionMode mode;
  int64_t steps;
  GdnMegaFusionProjectionLayout projection_layout;
  GdnMegaFusionTokenLayout token_layout;
  OptionalTensor qkv, a, b, projected_qkvz, projected_ba;
  at::Tensor A_log, dt_bias, conv_weight;
  OptionalTensor conv_bias;
  std::string activation;
  at::Tensor conv_state, ssm_state, cu_seqlens, slots;
  OptionalTensor valid_requests, verify_rows;
};
struct GdnMegaFusionOutputs {
  OptionalTensor ssm_snapshots, conv_windows;
  at::Tensor out;
  OptionalTensor z_out;
};
struct GdnMegaFusionWorkspace {
  OptionalTensor conv_readers;
};

// Host-visible unsupported mode, layout, dtype, shape, stride, alignment or
// overlapping writable storage returns Unsupported BEFORE any write or launch.
// No allocation, copy, metadata validation kernel or D2H synchronization
// occurs. Runtime/launch errors propagate; NEVER fall back after an attempted
// launch.
//
// Device metadata is a caller contract, not a host-side support probe:
// FixedPhysicalRows: cu[i]=i*steps; CompactFixedStepWithEmpty: lengths in
// {0,steps} with monotone, in-capacity offsets. Slots use -1 for padding; live
// slots and Verify rows are in range and uniquely owned. Metadata stays
// immutable until completion. Illegal GPU values retain the original kernel
// guard/trap; they cannot return Unsupported and may leave other requests
// partially updated. SAIL must route truly ragged/tree/tracking requests away
// using HOST metadata. valid_requests must be absent in v1; use slot=-1 or
// compact zero-length rows.
//
// BF16 raw [physical_B*steps,D], D=(2*H+HV)*128; BF16 a/b (token-major),
// FP32 A_log, BF16 dt_bias; BF16 weight [D,4], no bias, SiLU; FP32 k-last
// state [pool,HV,128,128]; BF16 conv state [pool,D,3], all dense/contiguous.
// Decode writes persistent SSM+conv. Verify keeps both persistent pools
// read-only and writes FP32 [snapshot_pool,cache_steps,HV,128,128] snapshots
// and BF16 [snapshot_pool,cache_steps,D,3] windows. Snapshot and state pool
// sizes are independent. Windows are dense or have deduplicated strides
// ((cache_steps+2)*D,1,cache_steps+2,1), with unique physical element owners.
// Existing Commit owns the persistent state updates after token acceptance.
// out is preallocated BF16 token-major, with physical_B*steps*HV*128 elements.
// Decode readers: contiguous int32, at least physical_B*H*64 elements.
// Verify accepts no readers; an optional supplied tensor is never used.
// All writable tensors are disjoint from every input and one another.
//
// The caller zeros Decode readers on the current stream before the first use,
// including a captured memset node before each replay's first GDN layer. Serial
// layers may reuse it because successful calls return counters to zero.
// Concurrent streams or graph executions need independent workspaces; no reuse
// after a failed execution until it has retired. Warm up the extension/device
// outside capture.
GdnMegaFusionLaunchResult
gdn_mega_fusion_forward_out(const GdnMegaFusionRequest &,
                            const GdnMegaFusionOutputs &,
                            const GdnMegaFusionWorkspace &);
} // namespace pla::gdn_mega_fusion

#endif

// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>

// Plain launch parameters shared by host dispatch and device translation units.
struct GdnMegaDecodeArgs {
  const void *mixed, *a, *b, *A, *dt, *weights;
  void *state, *conv, *out, *readers;
  const int32_t *cu, *slots;
  int B, H, HV, pool;
};
struct GdnMegaVerifyArgs {
  const void *raw, *A, *dt, *a, *b, *weights;
  const int32_t *cu, *slots, *rows;
  const void *state, *conv;
  void *snapshots, *windows, *out;
  int B, H, HV, pool, snapshot_pool, steps, T;
  bool compressed, dedup_windows;
  int32_t offsets[5];
};
extern "C" void gdn_mega_fusion_decode_launch(GdnMegaDecodeArgs, int tile,
                                              bool compact, bool batch_first,
                                              void *stream);
// The projection rows use independent strides in BF16 elements.
extern "C" void gdn_mega_fusion_decode_projected_launch(
    GdnMegaDecodeArgs, int tile, int stride_qkvz, int stride_ba, bool batch_first,
    void *stream);
enum class GdnMegaVerifyTile { Narrow, Regular, Wide };
extern "C" void gdn_mega_fusion_verify_launch(GdnMegaVerifyArgs, GdnMegaVerifyTile tile,
                                              bool compact, void *stream);

// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>

#include <cstdint>
#include <limits>
inline bool relative_byte_offset(uint64_t base, uint64_t ptr, uint64_t elements,
                                 uint64_t element_bytes, int32_t &offset) {
  if (!base || !ptr || !elements || !element_bytes)
    return false;
  const __int128 first =
      static_cast<__int128>(ptr) - static_cast<__int128>(base);
  if (first < INT32_MIN || first > INT32_MAX)
    return false;
  const uint64_t relative_room =
      uint64_t(int64_t(INT32_MAX) - int64_t(first) + 1);
  const uint64_t address_room = UINT64_MAX - ptr + 1;
  if (elements > relative_room / element_bytes ||
      elements > address_room / element_bytes)
    return false;
  offset = static_cast<int32_t>(first);
  return true;
}
