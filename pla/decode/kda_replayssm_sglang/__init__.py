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

"""SGLang KDA ReplaySSM verification and commit.

Ports of the two Kimi-K3 KDA speculative-decoding kernels from SGLang, drop-in
against the upstream Python signatures so a backend can swap by importing this
namespace instead:

``fused_kda_decode_mtp_dspark``
    Verify path — matches ``sglang.kernels.ops.attention.kda_decode_mtp
    .fused_kda_decode_mtp_dspark`` at e35546662c07e2e3f6ce32f1d44a3884bedd8777. CACHE_RING mode only (all four
    ``replayssm_*`` rings are required, ``intermediate_ssm`` snapshots are
    skipped); the gated output RMSNorm can be fused through ``onorm_*``. The
    persistent recurrent / conv states are read-only; per-step raw inputs go to
    the four ring caches (consumed by the commit-time exact fold).

``commit_kda_replayssm_after_verify``
    Commit path — matches ``sglang.kernels.ops.attention.linear
    .kda_replayssm_spec_decode.commit_kda_replayssm_after_verify``. Replays each
    request's accepted prefix into the fp32/bf16 checkpoint (in place, one launch for
    all layers) and rolls back the conv state to the last accepted step.

The host bindings live in ``src/decode/kda_replayssm_sglang/`` and use the
shared device kernels in ``src/decode/kda_replayssm/``.
"""

from typing import Optional, Tuple, Union

# MUST come before importing the extension: it links against libtorch/libc10
# with no RPATH, so those libraries have to be loaded into the process first.
# Without this the import dies with
#     ImportError: libc10.so: cannot open shared object file
# on any host whose LD_LIBRARY_PATH does not include torch/lib.
import torch  # noqa: F401

from . import _C

__all__ = [
    "fused_kda_decode_mtp_dspark",
    "commit_kda_replayssm_after_verify",
    "kda_step_fold_verify",
    "kda_step_fold_commit",
    "kda_step_fold_materialize",
]

TILE_K = 128  # Legacy default. Verify uses the actual Q width for its scale.


def fused_kda_decode_mtp_dspark(
    *,
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    cs_q: torch.Tensor,
    cs_k: torch.Tensor,
    cs_v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    intermediate_ssm: Optional[torch.Tensor] = None,
    intermediate_state_indices: torch.Tensor,
    intermediate_conv_q: torch.Tensor,
    intermediate_conv_k: torch.Tensor,
    intermediate_conv_v: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float,
    scale: Optional[float] = None,
    replayssm_rawv: Optional[torch.Tensor] = None,
    replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None,
    replayssm_beta: Optional[torch.Tensor] = None,
    onorm_gate: Optional[torch.Tensor] = None,
    onorm_weight: Optional[torch.Tensor] = None,
    onorm_eps: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    replayssm_ring_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run Kimi-K3 KDA verify (DSpARK rollback), CACHE_RING mode.

    Keyword-only, matching sglang's entry point. Returns the attention output
    ``out`` (allocated if not supplied). All four ``replayssm_*`` rings must be
    passed.

    Passing all three ``onorm_*`` arguments fuses the gated output RMSNorm,
    ``out = o * rsqrt(mean(o**2) + onorm_eps) * onorm_weight * sigmoid(onorm_gate)``
    over the 128 value channels of each (token, head), computed from the fp32
    attention output. ``onorm_gate`` is bf16 ``[1, T, H, 128]`` (token stride
    allowed) and ``onorm_weight`` contiguous fp32 ``[128]``.

    Q/K/V and gate inputs may have a token stride (for split mixed-QKV views),
    with contiguous head/channel dimensions. Q, K, decay and raw K use
    DK=64 or 128. V, raw V and output use DV=128. Conv states
    ``[slot, H*D, 3]`` and windows ``[scratch, step, H*D, 3]`` use the
    respective projection width and accept strided views, including
    sglang's split/transposed conv pool and dense scratch. FP32/BF16 state
    accepts aligned slot pitches with contiguous inner dimensions; rings accept
    positive nonoverlapping strides. Output remains contiguous. Persistent
    state uses ssm_state_indices, rings use replayssm_ring_indices (None uses
    state slots), and windows use intermediate_state_indices.
    """
    rings = (replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta)
    if any(r is None for r in rings):
        raise ValueError(
            "pla.decode.kda_mtp_sglang.fused_kda_decode_mtp_dspark implements "
            "CACHE_RING only; pass all four replayssm_* rings.")
    onorm_args = (onorm_gate, onorm_weight, onorm_eps)
    apply_onorm = all(value is not None for value in onorm_args)
    if any(value is not None for value in onorm_args) and not apply_onorm:
        raise ValueError(
            "fused output norm requires onorm_gate, onorm_weight, and onorm_eps")

    if scale is None:
        if x_q.ndim != 4 or x_q.shape[-1] not in (64, 128):
            raise ValueError("expected x_q[1,T,H,K] with K=64 or 128")
        scale = x_q.shape[-1] ** -0.5
    if out is None:
        out = torch.empty_like(x_v, memory_format=torch.contiguous_format)

    _C.verify_dspark(
        x_q, x_k, x_v,
        g, beta,
        w_q.contiguous(),
        w_k.contiguous(),
        w_v.contiguous(),
        cs_q, cs_k, cs_v,
        A_log.contiguous(),
        dt_bias.contiguous(),
        recurrent_state, out,
        intermediate_conv_q, intermediate_conv_k, intermediate_conv_v,
        replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta,
        ssm_state_indices, intermediate_state_indices,
        cu_seqlens, float(scale), float(lower_bound),
        onorm_gate, onorm_weight,
        float(onorm_eps) if apply_onorm else None,
        replayssm_ring_indices,
    )
    return out


def commit_kda_replayssm_after_verify(
    *,
    spec_state,
    state_batch_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
    conv_state_layout: str = "auto",
    ring_indices: Optional[torch.Tensor] = None,
    src_indices_raw: Optional[torch.Tensor] = None,
) -> None:
    """Fold each layer's accepted window into ``spec_state.temporal`` and roll
    back conv.

    Keyword-only, matching sglang's entry point. ``spec_state`` is a
    ``MambaPool.SpeculativeState``-like duck type carrying ``temporal``,
    ``replayssm_rawv/rawk/g/beta``, ``conv``, and ``intermediate_conv_window``.
    ``conv_state_layout="width_dim"`` consumes SGLang's conv pools
    ``[layers, slots, width, dim]`` and scratch directly through transpose views.
    The default auto-detects either layout, preferring dim_width if ambiguous.
    FP32/BF16 checkpoints may have independent layer/slot pitches. Accepted
    steps stay in FP32; only final/tracking stores convert to checkpoint dtype.
    ring_indices maps requests to ring rows (None uses state slots);
    src_indices_raw maps both conv scatters to scratch rows (None uses request
    rows). Conv source windows may overlap because they are read-only.
    """
    if conv_state_layout not in ("auto", "dim_width", "width_dim"):
        raise ValueError("conv_state_layout must be auto, dim_width, or width_dim")
    if (mamba_track_indices is None) != (mamba_steps_to_track is None):
        raise ValueError("tracking indices and steps must be supplied together")
    if len(spec_state.conv) != len(spec_state.intermediate_conv_window):
        raise ValueError("conv pool and scratch group counts must match")
    conv_pairs = []
    for destination, source in zip(spec_state.conv, spec_state.intermediate_conv_window):
        if destination.ndim != 4 or source.ndim != 5:
            raise ValueError("conv ranks must be destination=4 and source=5")
        dim_width = (destination.shape[-2:] == source.shape[-2:] and
                     1 <= destination.shape[-1] <= 4)
        width_dim = (destination.shape[-2:] == source.shape[-2:] and
                     1 <= destination.shape[-2] <= 4)
        transpose = conv_state_layout == "width_dim" or (
            conv_state_layout == "auto" and not dim_width and width_dim)
        if not (width_dim if transpose else dim_width):
            raise ValueError("conv pool/scratch shapes do not define a window of width 1..4")
        if transpose:
            destination = destination.transpose(-1, -2)
            source = source.transpose(-1, -2)
        conv_pairs.append((destination, source))
    num_k_heads = spec_state.replayssm_rawk.shape[2]
    joint = getattr(_C, "try_fold_rollback", None)
    if joint is not None and len(conv_pairs) == 1 and mamba_track_indices is None:
        destination, source = conv_pairs[0]
        if joint(spec_state.temporal, spec_state.replayssm_rawv, spec_state.replayssm_rawk,
                 spec_state.replayssm_g, spec_state.replayssm_beta, state_batch_indices,
                 accept_lens, num_k_heads, null_block_id, ring_indices, destination,
                 source, last_correct_step_indices, src_indices_raw):
            return
    _C.fold_all_layers(
        spec_state.temporal,
        spec_state.replayssm_rawv,
        spec_state.replayssm_rawk,
        spec_state.replayssm_g,
        spec_state.replayssm_beta,
        state_batch_indices,
        accept_lens,
        mamba_track_indices,
        mamba_steps_to_track,
        num_k_heads,
        null_block_id,
        ring_indices,
    )
    scatter3 = getattr(_C, "try_conv_window_scatter_3", None)
    if scatter3 is not None and len(conv_pairs) == 3 and mamba_track_indices is None:
        (d0, s0), (d1, s1), (d2, s2) = conv_pairs
        if scatter3(d0, s0, d1, s1, d2, s2, state_batch_indices,
                    last_correct_step_indices, src_indices_raw):
            return
    for conv_states, interm_conv in conv_pairs:
        _C.conv_window_scatter(
            conv_states, interm_conv, state_batch_indices,
            last_correct_step_indices, src_indices_raw)
        if mamba_track_indices is not None and mamba_steps_to_track is not None:
            _C.conv_window_scatter(
                conv_states, interm_conv, mamba_track_indices,
                mamba_steps_to_track, src_indices_raw)


def kda_step_fold_verify(
    *,
    mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    g: torch.Tensor,
    beta: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    pending_lens: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    record_indices: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float = -5.0,
    onorm_gate: Optional[torch.Tensor] = None,
    onorm_weight: Optional[torch.Tensor] = None,
    onorm_eps: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    commit_indices: Optional[torch.Tensor] = None,
    mixed_v: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Consume the previous accepted prefix and verify a dense window on TC02.

    One layer, K=64, V=128, T=2..8. In unified mode, ``mixed_qkv`` is
    ``[B*T, H*256]`` in ``Q|K|V`` order with ``mixed_v=None``. In split mode,
    pass either ``mixed_qkv=(qk, v)`` (with ``mixed_v=None``) or
    ``mixed_qkv=qk, mixed_v=v``, where ``qk`` is ``[B*T, H*128]`` in ``Q|K``
    order and ``v`` is ``[B*T, H*128]``; both tensors may be independently
    strided with pair-aligned storage offsets and row strides. Combining a
    tuple ``mixed_qkv`` with a non-None ``mixed_v`` raises ``ValueError``.
    Conv state is [slots, 3, H*256], window [scratch, T, 3, H*256].
    Dense and overlapping sliding windows are supported. recurrent_state
    selects BF16 or FP32 H [state_slots,H,128,64]. Both use FP32 projections
    and BF16 activations and output. D, normalized K and log-gate are separate
    contiguous FP32 [slots,H,L,128/64/64] buffers with 2*T <= L <= 32.
    Reserve L >= 2*max(T) when changing window sizes. Preserve both halves
    as one opaque window until Fold.

    The default FP32 path does not repair severe cancellation or overflow.
    Build with ``PLA_KDA_NATIVE_FP64_REPAIR=1`` for conditioning checks and
    selective FP64 recomputation. Repaired records use the second half for
    D/K low words and a tag. Consume pending records with the same build.

    pending_lens is
    int32 [slots,H], initially zero. Each live slot, record and scratch row is
    unique within the batch. ssm_state_indices select H and record_indices
    select the records, pending lengths and conv state. Negative slots denote
    padding. cu_seqlens must describe equal-length windows.

    To commit after sampling, supply a separate contiguous int32 [B] tensor
    as commit_indices. VERIFY writes the record index for each live row and
    -1 for each skipped row. Layers with identical mappings and pool sizes
    can share this buffer. Pass it unchanged to kda_step_fold_commit and,
    if materializing this batch, to kda_step_fold_materialize.

    This updates H only for the previous prefix and overwrites the records.
    Never feed the resulting records to the raw K/V replay API.
    """
    if isinstance(mixed_qkv, tuple):
        if mixed_v is not None or len(mixed_qkv) != 2:
            raise ValueError("mixed_qkv tuple must be (qk, v) with mixed_v=None")
        mixed_qkv, mixed_v = mixed_qkv
    if mixed_qkv.ndim != 2 or recurrent_state.ndim != 4 or not mixed_qkv.shape[0]:
        raise ValueError("expected a non-empty dense window and rank-4 state")
    # The V projection is read in BF16 pairs.
    if mixed_qkv.storage_offset() % 2 or mixed_qkv.stride(0) % 2:
        raise ValueError("mixed_qkv needs a pair-aligned base and row stride")
    if mixed_v is not None:
        if mixed_v.ndim != 2 or mixed_v.shape[0] != mixed_qkv.shape[0]:
            raise ValueError("mixed_v must be [rows, H*128] matching mixed_qkv")
        if mixed_v.storage_offset() % 2 or mixed_v.stride(0) % 2:
            raise ValueError("mixed_v needs a pair-aligned base and row stride")
    rows = mixed_qkv.shape[0]
    heads = recurrent_state.shape[1]
    if out is None:
        out = mixed_qkv.new_empty((1, rows, heads, 128))
    if onorm_gate is not None:
        onorm_gate = onorm_gate.view(rows, heads * 128)
    _C.kda_step_fold_verify(
        mixed_qkv, g.view(rows, heads * 64), beta.view(rows, heads),
        conv_weight, A_log.view(-1), dt_bias.view(-1), conv_state, recurrent_state,
        d_cache, k_cache, g_cache, pending_lens, intermediate_conv_window,
        ssm_state_indices, record_indices, intermediate_state_indices, cu_seqlens, out,
        float(lower_bound), onorm_gate, onorm_weight, onorm_eps, commit_indices,
        mixed_v,
    )
    return out


def kda_step_fold_commit(
    *,
    pending_lens: torch.Tensor,
    commit_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    spec_len: int,
    conv_state: Optional[torch.Tensor] = None,
    intermediate_conv_window: Optional[torch.Tensor] = None,
    last_correct_step_indices: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
) -> None:
    """Publish accepted lengths once after sampling, optionally roll back conv.

    Use the commit_indices output of VERIFY, never the raw record_indices.
    pending_lens may cover one layer or all layers [layers,slots,heads].
    accept_lens counts accepted positions including the bonus, in [0,spec_len].
    For conv rollback pass the all-layer width-major pools, zero-based step
    indices (-1 skips) and the same intermediate_state_indices as VERIFY.
    Scratch rows can differ from batch rows. H remains deferred.
    """
    conv = (conv_state, intermediate_conv_window, last_correct_step_indices,
            intermediate_state_indices)
    if any(x is not None for x in conv):
        if any(x is None for x in conv):
            raise ValueError("conv rollback requires state, window, last correct steps "
                             "and VERIFY's intermediate_state_indices")
        # Check metadata before the first in-place write to the conv pool.
        if (pending_lens.ndim != 3 or pending_lens.dtype != torch.int32
                or not pending_lens.is_contiguous() or conv_state.ndim != 4
                or conv_state.device != pending_lens.device
                or conv_state.shape[:2] != pending_lens.shape[:2]
                or conv_state.shape[2:] != (3, 256 * pending_lens.shape[2])
                or intermediate_conv_window.ndim != 5):
            raise ValueError("expected matching all-layer state pools")
        if (accept_lens.shape != commit_indices.shape
                or accept_lens.device != pending_lens.device
                or accept_lens.dtype not in (torch.int32, torch.int64)
                or accept_lens.ndim != 1 or accept_lens.stride(0) <= 0
                or accept_lens.numel() > 65535):
            raise ValueError("expected one accepted length per state index")
        if not 2 <= spec_len <= min(8, intermediate_conv_window.shape[2]):
            raise ValueError("invalid window size")
        if (not pending_lens.is_cuda
                or torch.cuda.get_device_capability(pending_lens.device) != (8, 9)):
            raise ValueError("KDA step fold requires TC02")
        # Reject aliases before scatter can advance conv_state.
        _C._validate_kda_step_fold_commit(
            pending_lens, commit_indices, accept_lens, spec_len, conv_state,
            intermediate_conv_window, last_correct_step_indices, intermediate_state_indices,
        )
        _C.conv_window_scatter(
            conv_state.transpose(-1, -2), intermediate_conv_window.transpose(-1, -2),
            commit_indices, last_correct_step_indices, intermediate_state_indices,
        )
    _C.kda_step_fold_commit(pending_lens, commit_indices, accept_lens, spec_len)


def kda_step_fold_materialize(
    *,
    recurrent_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    pending_lens: torch.Tensor,
    state_batch_indices: torch.Tensor,
    commit_indices: Optional[torch.Tensor] = None,
    export_record_indices: Optional[torch.Tensor] = None,
) -> None:
    """Consume pending lengths once before reading H outside VERIFY.

    For the current batch, pair VERIFY's ssm_state_indices with its filtered
    commit_indices. A skipped row can still have a valid raw record index.
    For an independent export or copy, pass export_record_indices with the
    caller's selected H slots. Each pair must belong to the same request.
    A record can update multiple distinct checkpoint slots in one call.
    Each destination must refer to just one record. Repeated pairs fold
    only once. Pending counts are cleared after all selected slots update.
    Both modes accept per-layer or all-layer buffers.
    """
    if (commit_indices is None) == (export_record_indices is None):
        raise ValueError("pass exactly one of commit_indices or export_record_indices")
    _C.kda_step_fold_materialize(
        recurrent_state, d_cache, k_cache, g_cache, pending_lens, state_batch_indices,
        commit_indices if commit_indices is not None else export_record_indices,
    )
