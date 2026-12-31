# Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Native, request-row KDA replay contracts for a vLLM-style runner.

This namespace has no vLLM, Triton or CuTe runtime dependency. Verify and commit
must use the same replay records; RecoverSSM correction records are incompatible.
"""
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Optional

import torch

from . import _C

__all__ = ["KDAReplayRecords", "KDAReplayCommitPlan", "KDAReplayCommitContext",
           "kda_replay_verify", "kda_step_fold_verify", "kda_step_fold_commit",
           "kda_step_fold_materialize"]


@dataclass(frozen=True)
class KDAReplayRecords:
    rawv: torch.Tensor
    rawk: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    conv: torch.Tensor

    @classmethod
    def allocate(cls, max_num_reqs, num_heads, spec_query_len, device,
                 key_dim=128, value_dim=128):
        if max_num_reqs < 0 or num_heads < 1 or not 1 <= spec_query_len <= 32:
            raise ValueError("records require R >= 0, H > 0 and Q in [1, 32]")
        if key_dim not in (64, 128) or value_dim != 128:
            raise ValueError("replay records support key_dim in (64, 128), value_dim == 128")
        conv_channels = num_heads * (2 * key_dim + value_dim)
        shape_v = (max_num_reqs, num_heads, spec_query_len, value_dim)
        shape_k = (max_num_reqs, num_heads, spec_query_len, key_dim)
        return cls(torch.empty(shape_v, dtype=torch.bfloat16, device=device),
                   torch.empty(shape_k, dtype=torch.bfloat16, device=device),
                   torch.empty(shape_k, dtype=torch.float32, device=device),
                   torch.empty(shape_k[:-1], dtype=torch.float32, device=device),
                   torch.empty((max_num_reqs, spec_query_len, conv_channels, 3),
                               dtype=torch.bfloat16, device=device))


def kda_replay_verify(*, mixed_qkv, raw_g, raw_beta, conv_weight, conv_state,
                      checkpoint_state, A_log, dt_bias, lower_bound, records,
                      query_start_loc, state_indices, conv_state_layout,
                      out: Optional[torch.Tensor] = None, scale=None,
                      null_block_id=0):
    """Read a paged checkpoint and write only real query intervals and records.

    Output normalization is external. Q/K/V and gates may be projection views
    with a positive token stride and nonzero storage offset. Persistent state
    and conv history remain read-only. Conv history beyond its first three items
    is neither read nor written.

    Native replay uses FP32 state arithmetic and BF16 outputs. Severe numerical
    cancellation is not repaired by default; finite-input zero gate products
    remain protected. Build with PLA_KDA_NATIVE_FP64_REPAIR=1 to enable the
    diagnostic conditioning checks and FP64 repair path. This is a build option,
    not a runtime switch or a uniform relative-error guarantee for arbitrary
    states and parameters.
    """
    if not isinstance(lower_bound, Real) or (scale is not None and not isinstance(scale, Real)):
        raise TypeError("scale and lower_bound must be host numeric scalars")
    if not isinstance(null_block_id, Integral):
        raise TypeError("null_block_id must be a host integer")
    if scale is None:
        scale = records.rawk.size(-1) ** -0.5
    return _C.verify(mixed_qkv, raw_g, raw_beta, conv_weight, conv_state, checkpoint_state,
                     A_log, dt_bias, out, records.rawv, records.rawk, records.g,
                     records.beta, records.conv, query_start_loc, state_indices,
                     conv_state_layout, float(scale),
                     float(lower_bound), null_block_id)


@dataclass(frozen=True)
class KDAReplayCommitPlan:
    commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor


def _intersecting_runs(left, left_bytes, right, right_bytes):
    """Yield intersecting pairs of byte runs from two strided sequences."""
    a, b = left.start, right.start
    while a < left.stop and b < right.stop:
        a_end, b_end = a + left_bytes, b + right_bytes
        if a_end <= b:
            a += ((b - a_end) // left.step + 1) * left.step
        elif b_end <= a:
            b += ((a - b_end) // right.step + 1) * right.step
        else:
            yield a, b
            if a_end <= b_end:
                a += left.step
            else:
                b += right.step


@dataclass(frozen=True)
class _CacheWrites:
    pages: range
    offsets: range
    run_bytes: int

    @classmethod
    def from_tensor(cls, tensor, run_size, run_count=1, run_stride=1):
        item_bytes = tensor.element_size()
        start = tensor.data_ptr()
        page_stride = tensor.stride(0) * item_bytes
        # Singleton dimensions may have any stride even in contiguous records.
        # Describe their actual byte extent so page pruning cannot skip aliases.
        if tensor.size(0) == 1:
            page_stride = ((run_count - 1) * run_stride + run_size) * item_bytes
        pages = range(start, start + tensor.size(0) * page_stride, page_stride)
        if run_stride == run_size:
            return cls(pages, range(1), run_size * run_count * item_bytes)
        stride_bytes = run_stride * item_bytes
        return cls(pages, range(0, run_count * stride_bytes, stride_bytes),
                   run_size * item_bytes)

    def overlaps(self, other):
        left, right = self, other
        if left.pages.start > right.pages.start:
            left, right = right, left
        a_pages, b_pages = left.pages, right.pages
        if a_pages.step == b_pages.step:
            # All later page pairs repeat the relative offsets of the first
            # right page and its at most two left neighbors.
            first = (b_pages.start - a_pages.start) // a_pages.step
            a_pages, b_pages = a_pages[first:first + 2], b_pages[:1]
        a_extent = left.offsets[-1] + left.run_bytes
        b_extent = right.offsets[-1] + right.run_bytes
        for a, b in _intersecting_runs(a_pages, a_extent, b_pages, b_extent):
            a_runs = range(a, a + left.offsets.stop, left.offsets.step)
            b_runs = range(b, b + right.offsets.stop, right.offsets.step)
            if next(_intersecting_runs(a_runs, left.run_bytes, b_runs,
                                       right.run_bytes), None) is not None:
                return True
        return False


def _cache_writes(conv, state, layout):
    # The native descriptor has validated both tensors and their page strides.
    state_writes = _CacheWrites.from_tensor(state, state.numel() // state.size(0))
    conv_ds = conv if layout == "DS" else conv.transpose(1, 2)
    channels = conv_ds.size(1)
    # Scatter writes only the first three history items of each channel.
    if conv_ds.stride(2) == 1:
        conv_writes = _CacheWrites.from_tensor(conv_ds, 3, channels, conv_ds.stride(1))
    else:
        conv_writes = _CacheWrites.from_tensor(conv_ds, channels, 3, conv_ds.stride(2))
    return state_writes, conv_writes


class KDAReplayCommitContext:
    """Own immutable layer pointers and reusable GPU plan buffers.

    Create before the first verify, outside capture, and keep cache and record
    tensors in place for the context lifetime. Records must be disjoint from
    every layer's caches and records; writable caches must also be disjoint.

    Serialize commits, reads of the returned plan, and replays of graphs
    captured with this context on one stream or through stream event dependencies.
    The next commit or replay overwrites the plan. Use separate contexts and
    nonconflicting cache accesses for concurrent work.

    The plan has max_num_reqs entries, with zeroes in inactive capacity entries.
    """
    @classmethod
    def create(cls, layers, spec_query_len, max_num_reqs,
               conv_state_layout="SD", null_block_id=0):
        layers = tuple(layers)
        if not layers or not 1 <= spec_query_len <= 32 or max_num_reqs < 0:
            raise ValueError("context requires layers, R >= 0 and Q in [1, 32]")
        if null_block_id not in (-1, 0):
            raise ValueError("null_block_id must be -1 or 0")
        device = layers[0].kv_cache[1].device
        if device.type != "cuda":
            raise ValueError("commit context requires CUDA/PPU tensors")
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("create commit context before graph capture")
        slots, heads = layers[0].kv_cache[1].shape[:2]
        key_dim = layers[0].replay_records.rawk.shape[-1]
        value_dim = layers[0].replay_records.rawv.shape[-1]
        descriptors = []
        keepalive = []
        layer_writes = []
        layer_records = []
        for index, layer in enumerate(layers):
            conv, state = layer.kv_cache
            records = layer.replay_records
            if records.rawk.shape[-1] != key_dim or records.rawv.shape[-1] != value_dim:
                raise ValueError("context layers must share key_dim and value_dim")
            tensors = (conv, state, records.rawv, records.rawk, records.g,
                       records.beta, records.conv)
            descriptors.append(_C.layer_descriptor(*tensors, conv_state_layout,
                                                   heads, slots, spec_query_len,
                                                   max_num_reqs))
            if any(t.device != device for t in tensors):
                raise ValueError("all context layers must share one device")
            writes = _cache_writes(conv, state, conv_state_layout)
            records = tuple(_CacheWrites.from_tensor(t, t.numel() // t.size(0))
                            for t in tensors[2:] if t.numel())
            for previous, (other_writes, other_records) in enumerate(zip(layer_writes, layer_records)):
                if any(a.overlaps(b) for a in writes for b in other_writes):
                    raise ValueError(
                        f"context layers {previous} and {index} have overlapping writable caches")
                if (any(a.overlaps(b) for a in records for b in (*other_writes, *other_records))
                        or any(a.overlaps(b) for a in writes for b in other_records)):
                    raise ValueError(
                        f"context layers {previous} and {index} have overlapping records/cache")
            layer_writes.append(writes)
            layer_records.append(records)
            keepalive.extend(tensors)
        result = cls()
        result._keepalive = tuple(keepalive)
        result._layers = layers
        result._table = torch.tensor(descriptors, device=device, dtype=torch.int64)
        result._candidate = torch.empty((4, max_num_reqs), device=device, dtype=torch.int32)
        result._buffer = torch.empty_like(result._candidate)
        result.plan = KDAReplayCommitPlan(*result._buffer.unbind(0))
        result._heads, result._slots = heads, slots
        result._key_dim, result._value_dim = key_dim, value_dim
        result._q, result._capacity = spec_query_len, max_num_reqs
        result._null = null_block_id
        return result

    def commit(self, num_sampled, state_indices, query_start_loc,
               request_indices=None, block_table=None, num_computed_tokens=None,
               mamba_block_size=None, *, token_capacity):
        """Commit clamped sampled-token counts, without subtracting a bonus token.

        Pass the verify projection's ``mixed_qkv.shape[0]`` as token_capacity.
        The plan skips query intervals that exceed this capacity.
        Align mode requires all three align arguments and block_size >= Q.
        Different active requests may not overlap source/destination slots.
        Invalid device metadata is diagnosed by PLA_SANITY_CHECK in eager mode;
        the graph path safely masks invalid plans without a tensor-value read.
        """
        if not isinstance(token_capacity, Integral):
            raise TypeError("token_capacity must be a host integer")
        align = (block_table is not None, num_computed_tokens is not None,
                 mamba_block_size is not None)
        if any(align) and not all(align):
            raise ValueError("align requires block_table, computed tokens and block size")
        if all(align) and not isinstance(mamba_block_size, Integral):
            raise TypeError("mamba_block_size must be a host integer")
        if all(align) and mamba_block_size < self._q:
            raise ValueError("align block_size must be >= spec_query_len")
        _C.commit(self._table, self._candidate, self._buffer, num_sampled,
                  state_indices, query_start_loc, request_indices, block_table,
                  num_computed_tokens, 0 if not all(align) else mamba_block_size,
                  self._heads, self._slots, self._q, self._null, token_capacity,
                  self._key_dim, self._value_dim)
        return self.plan


# --- K64 BF16/FP32 step-fold path (shared device kernel, TC02 only) ---------------
# A parallel API to kda_replay_verify for DK64-DV128 dense speculative verify.
# It uses D/K/log-gate records and a deferred commit (pending_lens) instead of
# the raw rings / paged fp32 checkpoint above. Not a drop-in for kda_replay_verify.


def kda_step_fold_verify(
    *,
    mixed_qkv: torch.Tensor,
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
) -> torch.Tensor:
    """Consume the previous accepted prefix and verify a dense window on TC02.

    One layer, K=64, V=128, T=2..8. mixed_qkv is [B*T, H*256] in Q|K|V
    order. Conv state is [slots, 3, H*256], window [scratch, T, 3, H*256].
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
    if mixed_qkv.ndim != 2 or recurrent_state.ndim != 4 or not mixed_qkv.shape[0]:
        raise ValueError("expected a non-empty dense window and rank-4 state")
    # The V projection is read in BF16 pairs.
    if mixed_qkv.storage_offset() % 2 or mixed_qkv.stride(0) % 2:
        raise ValueError("mixed_qkv needs a pair-aligned base and row stride")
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
    )
    return out


def kda_step_fold_commit(
    *,
    pending_lens: torch.Tensor,
    commit_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    spec_len: int,
) -> None:
    """Publish accepted lengths once after sampling (deferred H fold).

    Use the commit_indices output of VERIFY, never the raw record_indices.
    pending_lens may cover one layer or all layers [layers,slots,heads].
    accept_lens counts accepted positions including the bonus, in [0,spec_len].
    H stays deferred until the next VERIFY or materialize. Before the next VERIFY,
    callers must copy intermediate_conv_window[scratch, accept_len - 1] into
    conv_state[record] for each live request with accept_len > 0, using VERIFY's
    scratch/record mappings; zero acceptance leaves conv_state unchanged.
    KDAReplayCommitContext is incompatible with these K64 states and records.
    """
    if not 2 <= spec_len <= 8:
        raise ValueError("spec_len must be in [2, 8]")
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
