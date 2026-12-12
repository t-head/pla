# SPDX-License-Identifier: BSD-3-Clause
"""Optional convolution + GDN decode/verify entry; importing is device-safe."""
from __future__ import annotations

from enum import IntEnum
import importlib

import torch

GDN_MEGA_FUSION_API_VERSION = 1


class GdnMegaFusionMode(IntEnum):
    Decode = 0
    Verify = 1
    EagleTree = 2
    RaggedVerify = 3
    ReplaySSM = 4
    MIS = 5
    Tracking = 6


class GdnMegaFusionProjectionLayout(IntEnum):
    PackedQkv = 0
    ProjectedQkvzBa = 1


class GdnMegaFusionTokenLayout(IntEnum):
    FixedPhysicalRows = 0
    CompactFixedStepWithEmpty = 1
    Ragged = 2


class GdnMegaFusionLaunchResult(IntEnum):
    Unsupported = 0
    Launched = 1


_native_entries = {}


def _native_entry(device_index):
    if device_index in _native_entries:
        return _native_entries[device_index]
    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            # Cold capture declines without caching the rejection permanently.
            return None
        props = torch.cuda.get_device_properties(device_index)
        capability = (props.major, props.minor)
        if capability not in ((8, 0), (8, 9)) or "ZW" not in props.name:
            _native_entries[device_index] = None
            return None
        try:
            module = importlib.import_module("pla.decode._C")
            entry = (getattr(module, "gdn_mega_fusion_forward_out", None)
                     if getattr(module, "gdn_mega_fusion_api_version", None) == GDN_MEGA_FUSION_API_VERSION else None)
        except (ImportError, AttributeError):
            # An older wheel can lack the optional native entry.
            entry = None
        _native_entries[device_index] = entry
        return entry


def gdn_mega_fusion_is_available(device=None) -> bool:
    """Probe once outside capture for a matching native entry."""
    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return _native_entry(index) is not None


def gdn_mega_fusion_forward_out(
    *, mode: GdnMegaFusionMode, steps: int,
    projection_layout: GdnMegaFusionProjectionLayout, token_layout: GdnMegaFusionTokenLayout,
    qkv: torch.Tensor | None, a: torch.Tensor | None, b: torch.Tensor | None,
    A_log: torch.Tensor, dt_bias: torch.Tensor, conv_weight: torch.Tensor,
    conv_state: torch.Tensor, ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor, slots: torch.Tensor,
    out: torch.Tensor, conv_readers: torch.Tensor | None = None,
    activation: str = "silu", conv_bias: torch.Tensor | None = None,
    projected_qkvz: torch.Tensor | None = None, projected_ba: torch.Tensor | None = None,
    valid_requests: torch.Tensor | None = None, verify_rows: torch.Tensor | None = None,
    ssm_snapshots: torch.Tensor | None = None, conv_windows: torch.Tensor | None = None,
    z_out: torch.Tensor | None = None,
) -> GdnMegaFusionLaunchResult:
    """Attempt one in-place fused call using caller-owned output/workspace.

    Host-visible unsupported mode/steps/layout/dtype/shape/stride/alignment,
    bias/activation, capacity or overlapping writable storage returns Unsupported
    BEFORE any write or launch. No tensor allocation, copy, D2H readback, or
    validation kernel occurs here. Runtime errors propagate; callers must NEVER
    retry the old path after an attempted launch raises an error.

    Device metadata is a caller promise: FixedPhysicalRows has cu[i]=i*steps;
    CompactFixedStepWithEmpty permits lengths {0,steps} with monotone offsets in
    the physical token capacity. Live slots and Verify rows must be in range,
    uniquely owned and stable until completion. GPU values violating this
    declaration retain the original kernel's runtime guard/trap, NOT an
    Unsupported result; other requests may already have written state. SAIL
    must identify true ragged/tree/tracking requests from HOST metadata first.

    v1 accepts PackedQkv, BF16 raw/gates/4-tap weights, no bias, SiLU, FP32
    k-last state, dense BF16 conv_state [pool,D,3], K=V=128. Raw is
    [physical_B*steps,D], D=(2*H+HV)*128. a/b and out are contiguous token-major
    buffers containing tokens*HV and tokens*HV*128 elements, respectively.
    Decode (steps=1) updates conv and SSM state. Verify (steps=3/4/5) preserves
    persistent SSM and convolution state. It writes snapshots
    [snapshot_pool,cache_steps,HV,128,128] and conv windows
    [snapshot_pool,cache_steps,D,3]; Commit owns all persistent state updates.
    Snapshot and state pools may have different sizes. Windows may be dense,
    or a deduplicated view with strides ((cache_steps+2)*D,1,cache_steps+2,1)
    over physical [snapshot_pool,D,cache_steps+2] storage. Verify writes each
    physical window element once and does not use a reader workspace.
    valid_requests must be None: encode padding as slot=-1 or compact empty rows.

    ProjectedQkvzBa accepts FixedPhysicalRows Decode with row-major BF16
    qkvz [B,D+HV*128] and ba [B,2*HV], each with unit feature stride and
    independent row stride. The caller owns the Z view. qkv/a/b/z_out are absent.

    Decode conv_readers is contiguous int32 with >= physical_B*H*64 elements,
    disjoint from every input/output/state. Caller zeros it on
    the current stream before first use; capture an ordered zero node before
    EACH replay's first GDN layer. Serial layers may reuse zero-terminated
    counters; concurrent streams/graph executions need separate workspaces.
    Verify accepts conv_readers=None; a supplied tensor is validated but never
    read or written. Warm up gdn_mega_fusion_is_available before capture. Failed graph
    executions must retire before their workspace is reused.
    TC01 and TC02 expose Verify only in builds that include its legacy target.
    """
    unsupported = GdnMegaFusionLaunchResult.Unsupported
    projected = projection_layout == GdnMegaFusionProjectionLayout.ProjectedQkvzBa
    raw = projected_qkvz if projected else qkv
    inputs_ok = (
        qkv is None and a is None and b is None and isinstance(projected_ba, torch.Tensor)
        if projected
        else projected_qkvz is None and projected_ba is None
        and isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    )
    if (not isinstance(mode, GdnMegaFusionMode) or mode not in (GdnMegaFusionMode.Decode, GdnMegaFusionMode.Verify)
            or type(steps) is not int or steps not in ((1,) if mode == GdnMegaFusionMode.Decode else (3, 4, 5))
            or not isinstance(projection_layout, GdnMegaFusionProjectionLayout)
            or not isinstance(token_layout, GdnMegaFusionTokenLayout)
            or token_layout not in (GdnMegaFusionTokenLayout.FixedPhysicalRows, GdnMegaFusionTokenLayout.CompactFixedStepWithEmpty)
            or conv_bias is not None or activation != "silu" or valid_requests is not None
            or z_out is not None or not inputs_ok
            or not isinstance(raw, torch.Tensor) or not raw.is_cuda
            or (projected and (mode != GdnMegaFusionMode.Decode
                               or token_layout != GdnMegaFusionTokenLayout.FixedPhysicalRows))
            or not all(isinstance(t, torch.Tensor) for t in
                       (A_log, dt_bias, conv_weight, conv_state, ssm_state,
                        cu_seqlens, slots, out))
            or (mode == GdnMegaFusionMode.Decode and not isinstance(conv_readers, torch.Tensor))
            or (conv_readers is not None and not isinstance(conv_readers, torch.Tensor))
            or (mode == GdnMegaFusionMode.Verify and not all(
                isinstance(t, torch.Tensor) for t in (verify_rows, ssm_snapshots, conv_windows)))):
        return unsupported
    native = _native_entry(raw.device.index)
    if native is None:
        return unsupported
    return GdnMegaFusionLaunchResult(native(
        mode=int(mode), steps=steps, projection_layout=int(projection_layout),
        token_layout=int(token_layout), qkv=qkv, a=a, b=b,
        projected_qkvz=projected_qkvz, projected_ba=projected_ba,
        A_log=A_log, dt_bias=dt_bias, conv_weight=conv_weight, conv_bias=conv_bias,
        activation=activation, conv_state=conv_state, ssm_state=ssm_state,
        cu_seqlens=cu_seqlens, slots=slots, valid_requests=valid_requests,
        verify_rows=verify_rows, ssm_snapshots=ssm_snapshots, conv_windows=conv_windows,
        out=out, z_out=z_out, conv_readers=conv_readers,
    ))
