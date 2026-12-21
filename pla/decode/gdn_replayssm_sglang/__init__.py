# SPDX-License-Identifier: Apache-2.0
"""SGLang-compatible signatures, exact-fold verify, commit and cursors."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from inspect import signature

import torch

from ...gdn_nvtx import _replay_conv
from ..gdn_replayssm._C import commit as _commit
from ..gdn_replayssm._C import commit_after_verify as _commit_after_verify
from ..gdn_replayssm._C import cursors as _cursors
from ..gdn_replayssm._C import verify as _verify

__all__ = [
    "gdn_replayssm_spec_decode",
    "commit_gdn_replayssm_spec",
    "commit_gdn_replayssm_circular",
    "commit_gdn_replayssm_after_verify",
]

is_tf32_supported = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability(0)[0] >= 8
)


_INSTRUMENT = os.getenv("PPU_LIB_PERF_INSTRUMENT") == "1"
_DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_NO_RANGE = nullcontext()


@contextmanager
def _profile_range(label):
    from ..gdn_replayssm._C import _profile_pop, _profile_push

    _profile_push(label)
    try:
        yield
    finally:
        _profile_pop()


def _verify_range(q, state, starts, window, capacity, mode):
    if not _INSTRUMENT or starts is None:
        return _NO_RANGE
    batch = starts.shape[0] - 1
    metadata = _replay_conv.get()
    # Mode "both" includes exact folding. A ragged batch cannot be
    # represented by a single per-request length without reading offsets.
    if (mode != "verify" or metadata is None or batch <= 0
            or type(window) is not int or window <= 0 or q.shape[0] != batch * window):
        return _NO_RANGE
    conv, offsets = metadata
    # Packed capacity does not prove uniform lengths. Never inspect device starts.
    expected = range(0, batch * window + 1, window)
    if isinstance(offsets, range):
        uniform = offsets == expected
    else:
        uniform = (isinstance(offsets, (list, tuple)) and len(offsets) == batch + 1
                   and all(type(v) is int and v == i * window for i, v in enumerate(offsets)))
    if not uniform:
        return _NO_RANGE
    hv, v, k = state.shape[-3:]
    return _profile_range(
        f"[GDN]:[D][{batch}]gdn_attn:seqlen_q:{window},head_dim_qk:{k},"
        f"head_dim_v:{v},num_heads_qk:{q.shape[-2]},num_heads_v:{hv},"
        f"{conv},batch_size:{batch},dtype:{_DTYPES[q.dtype]},"
        f"ssm_dtype:{_DTYPES[state.dtype]},replayssm_mode:verify_commit,"
        f"replayssm_cache_len:{capacity}."
    )


def gdn_replayssm_spec_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    rawv_cache: torch.Tensor | None,
    rawk_cache: torch.Tensor | None,
    beta_cache: torch.Tensor | None,
    out: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    ssm_state_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    max_cache_len: int,
    max_spec_len: int,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    block_v: int = 64,
    num_warps: int = 1,
    num_stages: int = 2,
    nk: int = 2,
    bs_min: int = 4,
    block_v_flush: int = 64,
    num_warps_flush: int = 1,
    num_stages_flush: int = 2,
    nk_flush: int = 2,
    launch_mode: str = "both",
    dot_precision: str = "tf32" if is_tf32_supported else "ieee",
):
    """Verify in place; paired raw buffers without beta encode residuals."""
    modes = {"both": 0, "verify": 1, "flush": 2}
    if launch_mode not in modes:
        raise ValueError("launch_mode must be 'both', 'verify', or 'flush'")
    if dot_precision not in ("tf32", "ieee"):
        raise ValueError("CUDA GDN replay supports dot_precision='tf32' or 'ieee'")
    if launch_mode in ("both", "flush") and any(
        buf is None for buf in (rawv_cache, rawk_cache, beta_cache)
    ):
        raise ValueError("raw replay buffers are required for exact-fold launch")
    with _verify_range(
        q, checkpoint_state, query_start_loc, max_spec_len, max_cache_len, launch_mode
    ):
        _verify(
            q, k, v, a, b, A_log, dt_bias, checkpoint_state,
            d_cache, k_cache, g_cache, rawv_cache, rawk_cache, beta_cache, out,
            query_start_loc, ssm_state_indices, replay_indices,
            write_pos, cache_base, is_flush, max_cache_len, max_spec_len,
            scale, use_qk_l2norm_in_kernel, null_block_id,
            modes[launch_mode], dot_precision == "tf32",
            None, True, 1, 1e-6, False, True,
        )
    return out


def commit_gdn_replayssm_spec(
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    num_accepted: torch.Tensor,
    replay_indices: torch.Tensor,
    state_batch_indices: torch.Tensor,
    max_cache_len: int,
    max_spec_len: int | None,
    fold_every_commit: bool = False,
    cache_buf_len: int | None = None,
    null_block_id: int = 0,
):
    """Advance request cursors only for valid physical state rows, on device."""
    if max_spec_len is None and not fold_every_commit:
        raise ValueError("the lazy fold needs max_spec_len for its early flush")
    _cursors(
        write_pos, cache_base, is_flush, num_accepted, replay_indices,
        state_batch_indices, max_cache_len, max_spec_len,
        fold_every_commit, cache_buf_len, null_block_id,
    )


def commit_gdn_replayssm_circular(
    *,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    d_residual_cache: torch.Tensor | None,
    k_residual_cache: torch.Tensor | None,
    state_batch_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    accept_lens: torch.Tensor,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    null_block_id: int = -1,
) -> None:
    """Fold all layers and optional snapshots, then finish SGLang metadata."""
    _commit(
        checkpoint_state, d_cache, k_cache, g_cache,
        d_residual_cache, k_residual_cache, state_batch_indices, replay_indices,
        write_pos, cache_base, is_flush, accept_lens,
        mamba_track_indices, mamba_steps_to_track, null_block_id,
    )


@lru_cache(maxsize=None)
def _scatter_accepts_src_indices(scatter) -> bool:
    return "src_indices_raw" in signature(scatter).parameters


def _check_conv_index(index, name, shape, device) -> None:
    if index.ndim != 1 or index.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if index.device != device or index.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be an int32 or int64 tensor on {device}")


def _check_conv_layout(pool, window, device, supports_src_indices) -> None:
    if pool.device != device or window.device != device or not pool.is_cuda:
        raise ValueError("conv states and windows must be on the replay CUDA device")
    if pool.ndim != 4 or window.ndim != 5:
        raise ValueError("conv states and windows must have ranks 4 and 5")
    if pool.shape[0] != window.shape[0] or pool.shape[2:] != window.shape[3:]:
        raise ValueError("conv states and windows must have matching layer and entry shapes")
    if supports_src_indices:
        if (pool.shape[-1] != 1 and pool.stride(-1) != 1
                or pool.shape[-2] != 1 and pool.stride(-2) != pool.shape[-1]):
            raise ValueError("the conv state entry must be contiguous")
    elif not pool.is_contiguous():
        raise ValueError("this SGLang version requires a contiguous conv state pool")


def commit_gdn_replayssm_after_verify(
    *,
    spec_state,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    state_batch_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    fold_every_commit: bool,
    max_spec_len: int | None = None,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    src_indices_raw: torch.Tensor | None = None,
    null_block_id: int = -1,
) -> None:
    """Commit compact history and roll back conv without per-token SSM snapshots.

    PLE side-state rollback remains the caller's responsibility. The request
    ring and physical checkpoint use independent mappings. Rejected drafts are
    ignored and overwritten by the next verify; tracking uses the pre-fold
    checkpoint. SGLang owns conv layout and optional scratch-row remapping.
    """
    if max_spec_len is None and not fold_every_commit:
        raise ValueError("the lazy fold needs max_spec_len for its early flush")
    if (mamba_track_indices is None) != (mamba_steps_to_track is None):
        raise ValueError("tracking indices and steps must be supplied together")
    if len(spec_state.conv) != len(spec_state.intermediate_conv_window):
        raise ValueError("conv states and windows must have matching lengths")

    conv_windows = []
    if state_batch_indices.numel():
        conv_windows = [(pool, window) for pool, window in
                        zip(spec_state.conv, spec_state.intermediate_conv_window) if pool.numel()]
    if conv_windows:
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_conv_window_scatter_with_mask,
        )

        supports_src_indices = _scatter_accepts_src_indices(fused_conv_window_scatter_with_mask)
        if src_indices_raw is not None and not supports_src_indices:
            raise ValueError("this SGLang version does not support src_indices_raw")
        device = write_pos.device
        shape = state_batch_indices.shape
        _check_conv_index(state_batch_indices, "state_batch_indices", shape, device)
        _check_conv_index(last_correct_step_indices, "last_correct_step_indices", shape, device)
        if mamba_track_indices is not None:
            _check_conv_index(mamba_track_indices, "mamba_track_indices", shape, device)
            _check_conv_index(mamba_steps_to_track, "mamba_steps_to_track", shape, device)
        if src_indices_raw is not None:
            _check_conv_index(src_indices_raw, "src_indices_raw", shape, device)
        for pool, window in conv_windows:
            _check_conv_layout(pool, window, device, supports_src_indices)

        # SGLang recognizes any negative destination or step as inactive.
        slots = state_batch_indices
        if null_block_id >= 0:
            slots = slots.masked_fill(slots <= null_block_id, -1)
        scatter_rows = [(slots.to(torch.int32).contiguous(),
                         last_correct_step_indices.to(torch.int32).contiguous())]
        if mamba_track_indices is not None:
            inactive = state_batch_indices <= null_block_id
            if null_block_id >= 0:
                inactive = inactive | (mamba_track_indices <= null_block_id)
            track_steps = mamba_steps_to_track.masked_fill(inactive, -1)
            scatter_rows.append((mamba_track_indices.to(torch.int32).contiguous(),
                                 track_steps.to(torch.int32).contiguous()))
        scatter_src = ()
        if supports_src_indices:
            src = (torch.arange(shape[0], dtype=torch.int32, device=device)
                   if src_indices_raw is None else src_indices_raw.to(torch.int32).contiguous())
            scatter_src = (src,)

    _commit_after_verify(
        spec_state.temporal, spec_state.replayssm_d, spec_state.replayssm_k, spec_state.replayssm_g,
        spec_state.replayssm_rawv, spec_state.replayssm_rawk, state_batch_indices, replay_indices,
        write_pos, cache_base, is_flush, accept_lens, mamba_track_indices, mamba_steps_to_track,
        null_block_id, max_spec_len, fold_every_commit,
    )
    for pool, window in conv_windows:
        for slots, steps in scatter_rows:
            fused_conv_window_scatter_with_mask(pool, window, slots, steps, *scatter_src)
