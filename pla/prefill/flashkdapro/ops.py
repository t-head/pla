# Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""FlashKDA CuTe end-to-end prefill API.

By default tc01 auto-routes between monolithic FLA and legacy by the frozen rules; FLA uses native packed,
BT64, FP32 recurrence. ``PLA_FLASHKDA_TC01_IMPL=fla/legacy`` explicitly overrides the auto diversion;
tc02 always keeps the original implementation. Decisions consume only host integers and tensor shapes; unknown/uncalibrated inputs or
a missing rule table always go to monolithic FLA, with no silent fallback on runtime errors.
FLA only uses the monolithic AOT extension inside the wheel and never compiles at call time.

``out`` and ``final_state`` are caller-allocated out-params, as in upstream
``flash_kda.fwd``: the caller owns the buffers, picks the state dtype, and gets
a final state only if it asks for one.

Tensors use packed tokens. In addition to DK=DV=128, the 39-CU TC02 supports
DK=64 and DV=128 with FP32 state, H in {4, 8, 16, 32, 64} and arbitrary batch size
N >= 1. This path uses lower_bound=-5, leaves output gating to the caller,
defaults precision repair to off (opt in via ``PLA_FLASHKDA_TC02_DIM64_REPAIR=1``)
and does not export track_state. ``cu_seqlens`` is consumed as int32, matching
the SGLang/vLLM serving metadata. Legacy int64 offsets remain accepted and are
converted after an explicit range check.

Inputs and states may be arbitrary strided views. Dense views, and q/k/v/beta
with a token stride over packed head rows (slices of one fused projection), are
consumed in place at no extra cost, which is what serving frameworks pass; any
other layout is materialized once on the current stream
before the first kernel, and a strided ``final_state``/``state_pool`` is
written back after the last kernel. Results are bit-identical either way.
"""
import atexit
from typing import Optional, Tuple

import torch

from . import _C as flashkda_cute
from .. import _sanity
from ._dispatch import dispatch_tc01_impl, explicit_tc01_impl, select_backend

atexit.register(flashkda_cute._cp_graph_owner_shutdown)

CHUNK_SIZE = 16          # Unified chunk size (Kernel 1 tiling, Kernel 2 recurrence)
DK = 128
DV = 128
FLASHKDA_SUPPORTS_TC02_DK64_FUSED_CONV = True


def _is_stream_capturing(reference: torch.Tensor) -> bool:
    """Query actual stream capture status regardless of PLA_SANITY_CHECK."""
    if not reference.is_cuda:
        return False
    with torch.cuda.device(reference.device):
        return bool(torch.cuda.is_current_stream_capturing())


def flashkda_fwd(
    q: Optional[torch.Tensor],             # [total_tokens, H, DK] bf16 (None if fused conv)
    k: Optional[torch.Tensor],             # [total_tokens, H, DK] bf16 (None if fused conv)
    v: Optional[torch.Tensor],             # [total_tokens, H, DV] bf16 (None if fused conv)
    g: torch.Tensor,                       # [total_tokens, H, DK] bf16 (raw gate)
    beta: torch.Tensor,                    # [total_tokens, H] bf16
    A_log: torch.Tensor,                   # [H] fp32
    dt_bias: torch.Tensor,                 # [H, DK] fp32
    out: torch.Tensor,                     # [total_tokens, H, DV] bf16   (written)
    scale: Optional[float] = None,
    lower_bound: float = -5.0,
    initial_state: Optional[torch.Tensor] = None,   # [N, H, DV, DK] bf16/fp32
    final_state: Optional[torch.Tensor] = None,     # [N, H, DV, DK] bf16/fp32 (written)
    cu_seqlens: Optional[torch.Tensor] = None,      # [N+1] int32 (int64 compatible)
    state_pool: Optional[torch.Tensor] = None,      # [slots,H,DV,DK] bf16/fp32 (in-place)
    state_indices: Optional[torch.Tensor] = None,   # [N] int32 cache slots
    raw_cu_seqlens: Optional[Tuple[int, ...]] = None,  # trusted Host offsets
    *, track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    qk_raw: Optional[torch.Tensor] = None,
    v_raw: Optional[torch.Tensor] = None,
    conv_weight: Optional[torch.Tensor] = None,
    conv_pool: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
) -> None:
    """FlashKDA prefill forward. Writes ``out`` (and ``final_state`` if given).

    Args:
        q, k, g: ``[total_tokens, H, DK]`` bf16, DK=128 or 64. ``g`` is the
            raw decay input. Its activation is applied inside Kernel 1.
        v: ``[total_tokens, H, DV]`` bf16, DV=128. q/k/v with strides
            ``(s, last_dim, 1)`` (``s`` a multiple of 8 elements,
            16B-aligned base) are read in place; other strides, and any
            non-dense ``g``, are materialized.
        beta: raw pre-sigmoid ``[total_tokens, H]`` bf16. Each consumer kernel
            computes the fp32 sigmoid from the raw value with one shared inlined
            implementation, so all stages observe bit-identical activations. A
            unit head stride with a token stride (fused-projection column
            slices) is read in place; other strides are materialized.
        A_log: ``[H]`` fp32. ``dt_bias``: ``[H, DK]`` fp32. Any strides.
        out: ``[total_tokens, H, DV]`` bf16, contiguous. Written in full; the
            caller allocates it. If ``cu_seqlens[-1] < total_tokens``, the real
            prefix is computed and the physical padded suffix is set to zero.
        scale: q scaling; defaults to ``DK ** -0.5``.
        lower_bound: KDA gate lower bound, expected in ``[-5, 0]``.
        initial_state: ``[N, H, DV, DK]`` bf16 or fp32, any strides. ``None``
            starts from a zero state.
        final_state: ``[N, H, DV, DK]`` bf16 or fp32, any strides. Written with
            the state after the last chunk; ``None`` skips computing it. When
            both states are given their dtypes may differ with FP32 resident
            accumulation on TC02. It must not share
            storage with ``out``.
        cu_seqlens: ``[N+1]`` int32 prefix offsets for packed/varlen input.
            Legacy int64 input is accepted when its endpoint fits in int32.
            ``None`` treats the input as a single sequence. Its last offset may
            be smaller than the physical token dimension to describe suffix
            padding; padding never contributes to the recurrent state.
        state_pool: Indexed serving cache ``[slots,H,DV,DK]``, any strides. When
            supplied, it is both the initial and final state and is updated in place;
            ``initial_state`` and ``final_state`` must be ``None``.
        state_indices: ``[N]`` contiguous int32 cache slots. Indices must be in
            range and unique within the batch. Serving owns this invariant, so
            the hot path intentionally performs no device-to-host validation.
        track_state: Optional TC02 write-only, contiguous FP32 ``[N,H,128,128]``
            checkpoint, 16B aligned and disjoint from every other argument.
            Exports checkpoints through the FP32 serial recurrence. Numerical
            risk repair also applies without tracking, retaining the ordinary
            scheduling policy.
        track_chunk_idx: Contiguous device int32/int64 ``[N]``, supplied together
            with track_state. Index j snapshots before sequence-local 64-token
            chunk j. Zero copies the external input state (or zeros), including
            empty requests; positive j must be strictly interior. Other indices,
            including -1, leave the corresponding checkpoint row untouched.
            Indices are read afresh on every Graph replay; snapshots are never
            fed back into the recurrence.
        raw_cu_seqlens: Trusted Host copy of ``cu_seqlens`` values. Serving can
            pass the request metadata offsets so the CP planner never reads the
            device tensor back to the CPU. Plans and their device descriptor
            tables are cached by these values; the tuple must have ``N+1``
            entries and describe the same packed batch as ``cu_seqlens``.

    TC02 retains an FP32 master state independently of external state storage;
    BF16 operands are used for MMA.
    tc01 FLA uses an FP32 carry internally; the public state is still rounded to BF16 at the read/publish
    boundary (read/write is fused into the recurrence kernel, semantics unchanged); legacy keeps its original carry,
    and the two backends are not guaranteed to be bit-identical. beta is computed by each consumer kernel from raw
    bf16 as an FP32 sigmoid with the same inline implementation, bit-identical across kernels. Returns None; out/final_state
    are always owned by the caller.

    Before Graph capture the module must be warmed up on the target device; when using trusted raw_cu_seqlens,
    the same-valued plan must also be warmed up on the stream used by the capture. With only device cu_seqlens,
    every call and replay rebuilds the metadata on the GPU, with no hot-path D2H. All mutable scratch
    belongs to this call/Graph. The old BT64/CP environment variables only affect the legacy backend; the monolithic FLA
    tc01 FLA CP uses the separate ``PLA_FLASHKDA_TC01_FLA_CP``: unset, empty or
    ``auto`` enables CP only for qualified N1 shapes with a static CP kernel.
    With trusted host offsets, H3 can use state CP1 through 32768 tokens and H16
    uses state CP1 for 8192-32768 tokens. Both require a full N1 layout.
    H4 uses state CP1 for 1-2048 tokens and state CP5 for 12288-65536 tokens.
    H6/H8 use state CP1 for
    1-65536 and retain legacy CP1 for 65537-102400. H12 retains legacy CP1 for
    8192-102400. With only device offsets, H4 physical T=16384/32768 uses state
    CP5 and H8 physical T=4096/8192/16384/32768 uses state CP1; each replay uses
    the current effective offsets. On full trusted AUTO layouts, short direct
    kernels and packed recurrence/output fusion are also selected by shape.
    ``off``/``0`` selects serial execution. Explicit splits accept only
    ``1/2/3/4/5/8`` and require N1, trusted offsets, a supported head count and
    effective length <=102400; invalid requests raise an error.
    ``PLA_FLASHKDA_TC01_FLA_CP_ALGO`` explicitly selects ``legacy`` or ``state``.
    Explicit splits do not select state automatically. A non-state algorithm
    override keeps H4 AUTO serial and disables device-only AUTO CP.
    """
    if (track_state is None) != (track_chunk_idx is None):
        raise ValueError("track_state and track_chunk_idx must be supplied together")
    fused_conv = any(
        x is not None
        for x in (qk_raw, v_raw, conv_weight, conv_pool, has_initial_state)
    )
    if fused_conv:
        if qk_raw is None or v_raw is None or conv_weight is None or conv_pool is None:
            raise ValueError(
                "fused conv requires qk_raw, v_raw, conv_weight, and conv_pool"
            )
        if q is not None or k is not None or v is not None:
            raise ValueError(
                "q, k, and v must be None when fused conv inputs are supplied"
            )
        if track_state is not None:
            raise ValueError("fused conv does not support track_state")
        if not g.is_cuda:
            raise ValueError("g must be a CUDA tensor")
        capability = torch.cuda.get_device_capability(g.device)
        if capability != (8, 9):
            raise ValueError("FlashKDA fused conv requires TC02")
        for name, tensor in (
            ("qk_raw", qk_raw), ("v_raw", v_raw),
            ("conv_weight", conv_weight), ("conv_pool", conv_pool),
            ("beta", beta), ("A_log", A_log), ("dt_bias", dt_bias), ("out", out),
        ):
            if tensor.device != g.device:
                raise ValueError(f"{name} must be on {g.device}, got {tensor.device}")
        for name, tensor in (
            ("has_initial_state", has_initial_state),
            ("initial_state", initial_state),
            ("final_state", final_state),
            ("cu_seqlens", cu_seqlens),
            ("state_pool", state_pool),
            ("state_indices", state_indices),
        ):
            if tensor is not None and tensor.device != g.device:
                raise ValueError(f"{name} must be on {g.device}, got {tensor.device}")
        if state_pool is not None:
            if initial_state is not None or final_state is not None:
                raise ValueError(
                    "state_pool is mutually exclusive with initial_state/final_state"
                )
            if state_indices is None:
                raise ValueError("state_pool requires state_indices")
            initial_state = state_pool
            final_state = state_pool
        if scale is None:
            scale = g.size(-1) ** -0.5
        raw_cu_seqlens = _sanity.offsets(
            cu_seqlens, g.size(0), raw_cu_seqlens, reference=g
        )
        cu32 = None
        if cu_seqlens is not None:
            if cu_seqlens.dtype not in (torch.int32, torch.int64):
                raise ValueError("cu_seqlens must be int32 or int64")
            if cu_seqlens.dtype == torch.int64:
                if _is_stream_capturing(g):
                    raise ValueError(
                        "fused conv Graph capture requires int32 cu_seqlens"
                    )
                i32 = torch.iinfo(torch.int32)
                if raw_cu_seqlens is not None and len(raw_cu_seqlens) == cu_seqlens.numel():
                    if any(v < i32.min or v > i32.max for v in raw_cu_seqlens):
                        raise ValueError("cu_seqlens values exceed int32 range")
                else:
                    out_of_range = (cu_seqlens < i32.min) | (cu_seqlens > i32.max)
                    if bool(out_of_range.any().item()):
                        raise ValueError("cu_seqlens values exceed int32 range")
                cu32 = cu_seqlens.to(torch.int32).contiguous()
            else:
                cu32 = cu_seqlens.contiguous()
        flashkda_cute.flashkda_conv_fwd(
            qk_raw, v_raw, conv_weight, conv_pool, has_initial_state,
            g, beta, A_log, dt_bias, out,
            float(scale), float(lower_bound),
            initial_state, final_state, cu32, state_indices, raw_cu_seqlens,
        )
        return
    if q is None or k is None or v is None:
        raise ValueError(
            "q, k, and v are required unless fused conv inputs are supplied"
        )
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    capability = torch.cuda.get_device_capability(q.device)
    backend = select_backend(capability)
    if q.ndim == 3 and q.size(2) == 64 and capability != (8, 9):
        raise ValueError("FlashKDA with DK=64 requires TC02")
    if track_state is not None and capability != (8, 9):
        raise ValueError("state tracking requires TC02")
    if backend == 'fla':
        # An explicit IMPL takes precedence over the frozen rules; rule diversion runs only without an explicit override,
        # and the decision consumes only host integers and tensor shapes (no hot-path D2H); replay does not re-select.
        if (explicit_tc01_impl()
                or dispatch_tc01_impl(q, cu_seqlens, raw_cu_seqlens, initial_state,
                                      final_state, state_pool, state_indices) == 'fla'):
            from ._tc01_fla import forward
            return forward(q, k, v, g, beta, A_log, dt_bias, out, scale, lower_bound,
                           initial_state, final_state, cu_seqlens, state_pool,
                           state_indices, raw_cu_seqlens)
        backend = 'legacy'
    for name, tensor in (("k", k), ("v", v), ("g", g), ("beta", beta),
                         ("A_log", A_log), ("dt_bias", dt_bias), ("out", out)):
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on {q.device}, got {tensor.device}")
    for name, tensor in (("initial_state", initial_state),
                         ("final_state", final_state),
                         ("cu_seqlens", cu_seqlens),
                         ("state_pool", state_pool),
                         ("state_indices", state_indices),
                         ("track_state", track_state),
                         ("track_chunk_idx", track_chunk_idx)):
        if tensor is not None and tensor.device != q.device:
            raise ValueError(f"{name} must be on {q.device}, got {tensor.device}")

    if state_pool is not None:
        if initial_state is not None or final_state is not None:
            raise ValueError(
                "state_pool is mutually exclusive with initial_state/final_state")
        if state_indices is None:
            raise ValueError("state_pool requires state_indices")
        initial_state = state_pool
        final_state = state_pool
    elif state_indices is not None and initial_state is None and final_state is None:
        raise ValueError(
            "state_indices requires state_pool, initial_state, or final_state")

    if scale is None:
        scale = q.size(-1) ** -0.5

    raw_cu_seqlens = _sanity.offsets(
        cu_seqlens, q.size(0), raw_cu_seqlens, reference=q)
    cu32 = None
    if cu_seqlens is not None:
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be int32 or int64")
        if cu_seqlens.dtype == torch.int64:
            # Compatibility-only path. Serving frameworks already pass int32,
            # so their hot path neither synchronizes nor allocates a conversion
            # tensor. A valid prefix is monotonic, hence checking the endpoint
            # is sufficient to prevent silent narrowing overflow.
            if not _sanity.capturing(q):
                endpoint = int(cu_seqlens[-1].item())
                i32 = torch.iinfo(torch.int32)
                if endpoint < i32.min or endpoint > i32.max:
                    raise ValueError(
                        f"cu_seqlens endpoint {endpoint} exceeds int32 range")
            cu32 = cu_seqlens.to(torch.int32).contiguous()
        else:
            cu32 = cu_seqlens.contiguous()

    tracking = {}
    if track_state is not None:
        tracking.update(track_state=track_state, track_chunk_idx=track_chunk_idx)
    flashkda_cute.flashkda_fwd(
        q, k, v, g, beta, A_log, dt_bias, out,
        float(scale), float(lower_bound), initial_state, final_state, cu32,
        state_indices, raw_cu_seqlens,
        **tracking
    )
