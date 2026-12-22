# SPDX-License-Identifier: Apache-2.0
"""SGLang-compatible signatures, exact-fold verify, commit and cursors."""

from __future__ import annotations

from functools import lru_cache
from inspect import signature

import torch

from ..gdn_replayssm import _C as _gdn_c
from ..gdn_replayssm._C import commit as _commit
from ..gdn_replayssm._C import commit_after_verify as _commit_after_verify
from ..gdn_replayssm._C import cursors as _cursors
from ..gdn_replayssm._C import prepare_step_fold_decays
from ..gdn_replayssm._C import step_fold_state_dtypes as _step_fold_dtype_names
from ..gdn_replayssm._C import try_step_fold_verify as _try_step_fold_verify
from ..gdn_replayssm._C import verify as _verify
_commit_after_verify_with_conv = getattr(_gdn_c, "commit_after_verify_with_conv", None)

__all__ = [
    "gdn_replayssm_spec_decode",
    "commit_gdn_replayssm_spec",
    "commit_gdn_replayssm_circular",
    "commit_gdn_replayssm_after_verify",
    "supports_step_fold_state",
    "prepare_step_fold_decays",
    "try_step_fold_verify",
]

_STEP_FOLD_STATE_DTYPES = tuple(getattr(torch, name) for name in _step_fold_dtype_names)
supports_fixed_step_fold = getattr(_gdn_c, "supports_fixed_step_fold", False)

is_tf32_supported = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability(0)[0] >= 8
)


def supports_step_fold_state(dtype: torch.dtype) -> bool:
    """Check checkpoint precision before allocating a deferred state pool."""
    return dtype in _STEP_FOLD_STATE_DTYPES


def try_step_fold_verify(
    q, k, v, a, b, A_log, dt_bias, out, checkpoint, d, keys, gates,
    offsets, states, replay, write, base, flush, decays, scale, *, spec_len,
    projection_precision="ieee",
) -> bool:
    """Fold the previous accepted prefix and verify one linear draft in place.

    Returns False before launch for unsupported devices or tensor layouts.
    On success, out, checkpoint and the d/keys/gates rings may change. Never
    retry the operation after a launch error. The caller advances the cursors.

    Pass offsets=None for batch * spec_len rows in fixed-width request order.
    Otherwise offsets must be monotone with lengths 0..spec_len. The caller
    owns the device metadata. Live requests have unique state and ring slots,
    disjoint writable buffers, and 0..4 pending tokens. Slot 0 is valid.
    Negative slots mark padding. Commit
    once per step with fold_every_commit=True and null_block_id=-1, then
    call prepare_step_fold_decays. A nonzero write count requires a flush
    flag. An empty window still folds the pending prefix. Invalid device
    cursors can raise asynchronously.
    dt_bias accepts FP32 (shared with regular VERIFY) or BF16.
    Fold uses two BF16 components per decay-weighted D, as in HLM. Rounding
    can leave a small residual when an update cancels the decayed checkpoint.
    Projection precision affects only this window. Use "bf16" for FP16 state
    with BF16 checkpoint projection, or "tf32" for native FP32 TF32 dots.
    """
    if decays is None or not supports_step_fold_state(getattr(checkpoint, "dtype", None)):
        return False
    if offsets is None and not supports_fixed_step_fold:
        return False
    if type(spec_len) is not int or spec_len not in (2, 3, 4):
        return False
    reduced_projection = projection_precision != "ieee"
    if reduced_projection and not (
        (projection_precision == "bf16" and checkpoint.dtype == torch.float16)
        or (projection_precision == "tf32" and checkpoint.dtype == torch.float32)
    ):
        return False
    return _try_step_fold_verify(
        q, k, v, a, b, A_log, dt_bias, out, checkpoint, d, keys, gates,
        offsets, states, replay, write, base, flush, decays, scale, spec_len, reduced_projection,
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
    fold_decays: torch.Tensor | None = None,
):
    """Verify in place. Paired raw buffers without beta encode residuals.

    Pass fold_decays only for compact per-step replay. Unsupported step-fold
    inputs raise before launch. Use try_step_fold_verify for fallback.
    With fold_decays, query_start_loc=None selects fixed-width VERIFY.
    For FP16 checkpoints, dot_precision="bf16" opts into BF16 projection
    only in Step Fold. "ieee" and "tf32" preserve FP16 state precision.
    """
    modes = {"both": 0, "verify": 1, "flush": 2}
    if launch_mode not in modes:
        raise ValueError("launch_mode must be 'both', 'verify', or 'flush'")
    if dot_precision == "bf16":
        if fold_decays is None or checkpoint_state.dtype != torch.float16:
            raise ValueError("dot_precision='bf16' requires Step Fold with an FP16 checkpoint")
    elif dot_precision not in ("tf32", "ieee"):
        raise ValueError("dot_precision must be 'tf32', 'ieee', or 'bf16'")
    if fold_decays is not None:
        if (launch_mode != "verify" or not use_qk_l2norm_in_kernel
                or max_cache_len != 16 or null_block_id != -1
                or any(t is not None for t in (rawv_cache, rawk_cache, beta_cache))):
            raise ValueError("step fold requires normalized compact verify, ring16 and null_block_id=-1")
        projection_precision = dot_precision
        if dot_precision == "tf32" and checkpoint_state.dtype != torch.float32:
            projection_precision = "ieee"
        if not try_step_fold_verify(
            q, k, v, a, b, A_log, dt_bias, out, checkpoint_state,
            d_cache, k_cache, g_cache, query_start_loc, ssm_state_indices,
            replay_indices, write_pos, cache_base, is_flush, fold_decays,
            128 ** -0.5 if scale is None else scale, spec_len=max_spec_len,
            projection_precision=projection_precision,
        ):
            raise NotImplementedError("unsupported step-fold VERIFY device or tensor layout")
        return out
    if query_start_loc is None:
        raise ValueError("query_start_loc is required without fold_decays")
    if launch_mode in ("both", "flush") and any(
        buf is None for buf in (rawv_cache, rawk_cache, beta_cache)
    ):
        raise ValueError("raw replay buffers are required for exact-fold launch")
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
    """Advance cursors for valid physical state rows on device.

    For Step Fold use max_cache_len=16, max_spec_len equal to the draft
    width, fold_every_commit=True and null_block_id=-1. Call this once
    before prepare_step_fold_decays, including on zero acceptance.
    """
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

    if _commit_after_verify_with_conv is not None and isinstance(state_batch_indices, torch.Tensor):
        _commit_after_verify_with_conv(
            spec_state.temporal, spec_state.replayssm_d, spec_state.replayssm_k,
            spec_state.replayssm_g, spec_state.replayssm_rawv, spec_state.replayssm_rawk,
            state_batch_indices, replay_indices, write_pos, cache_base, is_flush, accept_lens,
            mamba_track_indices, mamba_steps_to_track, null_block_id, max_spec_len,
            fold_every_commit, spec_state.conv, spec_state.intermediate_conv_window,
            last_correct_step_indices, src_indices_raw,
        )
        return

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
