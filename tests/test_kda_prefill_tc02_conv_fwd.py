# Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for fused split-(qk, v) causal_conv1d + TC02 DK=64 KDA prefill."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

import pla.prefill.flashkdapro as flashkdapro
from pla.prefill.flashkdapro import flashkda_fwd


def _is_tc02():
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(0) == (8, 9)


pytestmark = pytest.mark.skipif(
    not _is_tc02(), reason="TC02 (sm89 / PPU1.5) device required"
)


def _ref_causal_conv1d_split(
    qk_raw: torch.Tensor,
    v_raw: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_pool: torch.Tensor,
    cu_seqlens: list[int],
    has_initial_state: list[bool] | None,
    state_indices: list[int] | None,
):
    """Exact BF16-I/O FP32-compute reference for split-(qk, v) W=4 causal_conv1d + SiLU."""
    T = qk_raw.size(0)
    qk_dim = qk_raw.size(1)
    v_dim = v_raw.size(1)
    H = v_dim // 128
    q_dim = H * 64
    D = qk_dim + v_dim
    assert qk_dim == 2 * q_dim and D == H * 256

    x_full = torch.cat([qk_raw, v_raw], dim=1).float()  # [T, D]
    w = conv_weight.float()  # [D, 4]
    pool_out = conv_pool.clone()
    y_full = torch.zeros((T, D), device=qk_raw.device, dtype=torch.bfloat16)

    N = len(cu_seqlens) - 1
    pool_slots = conv_pool.size(0)
    for s in range(N):
        bos, eos = cu_seqlens[s], cu_seqlens[s + 1]
        seqlen = eos - bos
        if seqlen <= 0:
            continue
        slot = state_indices[s] if state_indices is not None else s
        use_init = (
            bool(has_initial_state[s]) if has_initial_state is not None else False
        )
        valid_slot = 0 <= slot < pool_slots
        if use_init and valid_slot:
            init3 = pool_out[slot].float()  # [3, D]
        else:
            init3 = torch.zeros((3, D), device=qk_raw.device, dtype=torch.float32)

        seq_x = x_full[bos:eos]  # [seqlen, D]
        padded = torch.cat([init3, seq_x], dim=0)  # [seqlen + 3, D]
        # Depthwise W=4 conv + SiLU
        y = (
            padded[0:seqlen] * w[:, 0]
            + padded[1 : seqlen + 1] * w[:, 1]
            + padded[2 : seqlen + 2] * w[:, 2]
            + padded[3 : seqlen + 3] * w[:, 3]
        )
        y = F.silu(y).to(torch.bfloat16)
        y_full[bos:eos] = y

        if valid_slot:
            # Update conv_pool tail with last 3 raw BF16 tokens (shifting init3 when seqlen < 3)
            tail_src = torch.cat(
                [init3.to(torch.bfloat16), torch.cat([qk_raw[bos:eos], v_raw[bos:eos]], dim=1)],
                dim=0,
            )[-3:]
            pool_out[slot] = tail_src

    q = y_full[:, :q_dim].view(T, H, 64).contiguous()
    k = y_full[:, q_dim:qk_dim].view(T, H, 64).contiguous()
    v = y_full[:, qk_dim:].view(T, H, 128).contiguous()
    return q, k, v, pool_out


def _make_inputs(
    seqlens: list[int],
    heads: int,
    *,
    pad_tokens: int = 0,
    pool_slots: int | None = None,
    state_indices: list[int] | None = None,
    has_initial_state: list[bool] | None = None,
    with_recurrent_state: bool = True,
    seed: int = 2026,
):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    cu_list = [0]
    for l in seqlens:
        cu_list.append(cu_list[-1] + l)
    valid_t = cu_list[-1]
    T = valid_t + pad_tokens
    N = len(seqlens)
    slots = pool_slots if pool_slots is not None else max(N, 1)

    qk_raw = (torch.randn(T, 2 * heads * 64, device=dev) * 0.25).to(torch.bfloat16)
    v_raw = (torch.randn(T, heads * 128, device=dev) * 0.25).to(torch.bfloat16)
    conv_weight = (torch.randn(heads * 256, 4, device=dev) * 0.2).to(torch.float32)
    conv_pool = (torch.randn(slots, 3, heads * 256, device=dev) * 0.25).to(
        torch.bfloat16
    )
    g = (-1.5 + torch.randn(T, heads, 64, device=dev) * 0.5).to(torch.bfloat16)
    beta = (torch.randn(T, heads, device=dev) * 0.5).to(torch.bfloat16)
    a_log = (torch.randn(heads, device=dev) * 0.2).to(torch.float32)
    dt_bias = (torch.randn(heads, 64, device=dev) * 0.2).to(torch.float32)

    cu = torch.tensor(cu_list, device=dev, dtype=torch.int32)
    idx = (
        torch.tensor(state_indices, device=dev, dtype=torch.int32)
        if state_indices is not None
        else None
    )
    has_init = (
        torch.tensor(has_initial_state, device=dev, dtype=torch.bool)
        if has_initial_state is not None
        else None
    )
    state_pool = (
        (torch.randn(slots, heads, 128, 64, device=dev) * 0.1).to(torch.float32)
        if with_recurrent_state
        else None
    )
    return dict(
        qk_raw=qk_raw,
        v_raw=v_raw,
        conv_weight=conv_weight,
        conv_pool=conv_pool,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        cu=cu,
        cu_list=cu_list,
        idx=idx,
        has_init=has_init,
        state_pool=state_pool,
    )


def _assert_close_outputs(out_fused, out_ref, state_fused=None, state_ref=None):
    for name, a, b in (("out", out_fused, out_ref), ("state", state_fused, state_ref)):
        if a is None or b is None:
            continue
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"non-finite {name}"
        af, bf = a.float().flatten(), b.float().flatten()
        if bf.norm().item() > 1e-6:
            cos = F.cosine_similarity(af, bf, dim=0).item()
            assert cos >= 0.9999, f"{name} cosine {cos:.6f} < 0.9999"
        torch.testing.assert_close(a, b, atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.parametrize("heads", [4, 16, 64])
@pytest.mark.parametrize("strided_proj", [False, True])
@pytest.mark.parametrize(
    "seqlens,has_init_flags,pad_tokens",
    [
        ([1, 2, 3, 17], [True, False, True, False], 0),
        ([0, 15, 0, 33, 2], [False, True, True, False, True], 7),
        ([64, 128], [True, True], 0),
    ],
)
def test_fused_matches_unfused_varlen_and_conv_pool(
    heads, strided_proj, seqlens, has_init_flags, pad_tokens
):
    assert getattr(flashkdapro, "FLASHKDA_SUPPORTS_TC02_DK64_FUSED_CONV", False) is True
    N = len(seqlens)
    slots = N + 2
    state_indices = list(range(slots - 1, slots - 1 - N, -1))
    d = _make_inputs(
        seqlens,
        heads,
        pad_tokens=pad_tokens,
        pool_slots=slots,
        state_indices=state_indices,
        has_initial_state=has_init_flags,
        seed=100 + heads + sum(seqlens) + int(strided_proj),
    )
    qk_in, v_in = d["qk_raw"], d["v_raw"]
    if strided_proj:
        # Aligned noncontiguous column slices of wider projections (zero-copy serving path)
        T = qk_in.size(0)
        qk_wide = torch.full((T, qk_in.size(1) + 64), -3.0, device="cuda", dtype=torch.bfloat16)
        qk_wide[:, : qk_in.size(1)].copy_(qk_in)
        qk_in = qk_wide[:, : qk_in.size(1)]
        v_wide = torch.full((T, v_in.size(1) + 64), -3.0, device="cuda", dtype=torch.bfloat16)
        v_wide[:, : v_in.size(1)].copy_(v_in)
        v_in = v_wide[:, : v_in.size(1)]
        assert qk_in.stride(0) > qk_in.size(1) and qk_in.stride(0) % 8 == 0
        assert v_in.stride(0) > v_in.size(1) and v_in.stride(0) % 8 == 0
    q_ref, k_ref, v_ref, pool_ref = _ref_causal_conv1d_split(
        d["qk_raw"],
        d["v_raw"],
        d["conv_weight"],
        d["conv_pool"],
        d["cu_list"],
        has_init_flags,
        state_indices,
    )

    # Unfused reference
    T = d["g"].size(0)
    out_ref = torch.full((T, heads, 128), -7.0, device="cuda", dtype=torch.bfloat16)
    state_ref = d["state_pool"].clone()
    flashkda_fwd(
        q_ref,
        k_ref,
        v_ref,
        d["g"],
        d["beta"],
        d["a_log"],
        d["dt_bias"],
        out_ref,
        cu_seqlens=d["cu"],
        state_pool=state_ref,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
    )

    # Fused path
    out_fused = torch.full((T, heads, 128), -7.0, device="cuda", dtype=torch.bfloat16)
    state_fused = d["state_pool"].clone()
    pool_fused = d["conv_pool"].clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_fused,
        cu_seqlens=d["cu"],
        state_pool=state_fused,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
        qk_raw=qk_in,
        v_raw=v_in,
        conv_weight=d["conv_weight"],
        conv_pool=pool_fused,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()

    # Exact conv_pool update (including untouched slots)
    torch.testing.assert_close(pool_fused, pool_ref, atol=0, rtol=0)
    # Suffix padding must be zeroed
    if pad_tokens > 0:
        assert torch.all(out_fused[d["cu_list"][-1] :] == 0)
    _assert_close_outputs(out_fused, out_ref, state_fused, state_ref)


def test_fused_negative_and_oob_conv_slots():
    """Negative slots and out-of-range slots must not corrupt conv_pool or crash."""
    heads = 8
    seqlens = [17, 5, 21]
    slots = 2
    # Slot 1 valid; slot -1 negative; slot 99 out-of-bounds for conv_pool (capacity 2)
    conv_indices = [1, -1, 99]
    has_init = [True, True, True]
    d = _make_inputs(
        seqlens,
        heads,
        pool_slots=slots,
        state_indices=conv_indices,
        has_initial_state=has_init,
        with_recurrent_state=False,
        seed=303,
    )
    q_ref, k_ref, v_ref, pool_ref = _ref_causal_conv1d_split(
        d["qk_raw"],
        d["v_raw"],
        d["conv_weight"],
        d["conv_pool"],
        d["cu_list"],
        has_init,
        conv_indices,
    )

    T = d["g"].size(0)
    out_ref = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)
    flashkda_fwd(
        q_ref,
        k_ref,
        v_ref,
        d["g"],
        d["beta"],
        d["a_log"],
        d["dt_bias"],
        out_ref,
        cu_seqlens=d["cu"],
        raw_cu_seqlens=tuple(d["cu_list"]),
    )

    out_fused = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)
    pool_fused = d["conv_pool"].clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_fused,
        cu_seqlens=d["cu"],
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_fused,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()
    # Slot 0 untouched, slot 1 updated identically, no illegal memory access
    torch.testing.assert_close(pool_fused, pool_ref, atol=0, rtol=0)
    _assert_close_outputs(out_fused, out_ref)

    # Misaligned state_pool + odd-stride conv_pool with negative/OOB state_indices
    # must skip invalid slots cleanly instead of failing index_select or corrupting slot 0.
    state_gold = torch.randn(slots, heads, 128, 64, device="cuda", dtype=torch.float32) * 0.25
    state_ref = state_gold.clone()
    out_ref_s = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)
    flashkda_fwd(
        q_ref,
        k_ref,
        v_ref,
        d["g"],
        d["beta"],
        d["a_log"],
        d["dt_bias"],
        out_ref_s,
        cu_seqlens=d["cu"],
        state_pool=state_ref,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
    )
    state_buf = torch.full((state_gold.numel() + 5,), -9.0, device="cuda", dtype=torch.float32)
    state_off = state_buf[1 : 1 + state_gold.numel()].view_as(state_gold)
    state_off.copy_(state_gold)
    pool_pad = torch.full((slots, 3, heads * 256 + 1), -5, device="cuda", dtype=torch.bfloat16)
    pool_off = pool_pad[:, :, : heads * 256]
    pool_off.copy_(d["conv_pool"])
    out_fused_s = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_fused_s,
        cu_seqlens=d["cu"],
        state_pool=state_off,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_off,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(pool_off, pool_ref, atol=0, rtol=0)
    torch.testing.assert_close(state_off[0], state_gold[0], atol=0, rtol=0)
    assert torch.all(state_buf[:1] == -9.0) and torch.all(pool_pad[:, :, -1] == -5)
    _assert_close_outputs(out_fused_s, out_ref_s, state_off, state_ref)


def test_fused_misaligned_and_strided_views():
    """Contiguous offset views and odd-stride pool/state views must stage safely."""
    heads = 8
    seqlens = [19, 25]
    slots = 3
    state_indices = [2, 0]
    has_init = [True, False]
    d = _make_inputs(
        seqlens,
        heads,
        pool_slots=slots,
        state_indices=state_indices,
        has_initial_state=has_init,
        seed=404,
    )
    T = d["g"].size(0)

    # Golden fused result on aligned contiguous inputs
    out_gold = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)
    state_gold = d["state_pool"].clone()
    pool_gold = d["conv_pool"].clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_gold,
        cu_seqlens=d["cu"],
        state_pool=state_gold,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_gold,
        has_initial_state=d["has_init"],
    )

    def _offset_view(t: torch.Tensor, elem_off: int = 1):
        buf = torch.full(
            (t.numel() + elem_off + 7,), -9, device=t.device, dtype=t.dtype
        )
        v = buf[elem_off : elem_off + t.numel()].view_as(t)
        v.copy_(t)
        return buf, v

    _, qk_off = _offset_view(d["qk_raw"], 1)
    _, v_off = _offset_view(d["v_raw"], 1)
    _, w_off = _offset_view(d["conv_weight"], 1)
    _, g_off = _offset_view(d["g"], 1)
    out_buf, out_off = _offset_view(torch.zeros_like(out_gold), 1)
    # Odd-stride conv_pool (stride(1) = H*256 + 1, odd!)
    pool_padded = torch.full(
        (slots, 3, heads * 256 + 1), -5, device="cuda", dtype=torch.bfloat16
    )
    pool_strided = pool_padded[:, :, : heads * 256]
    pool_strided.copy_(d["conv_pool"])
    # Misaligned offset recurrent state pool
    state_buf, state_off = _offset_view(d["state_pool"], 1)
    # Strided beta (sliced from wider tensor)
    beta_wide = torch.zeros((T, heads + 3), device="cuda", dtype=torch.bfloat16)
    beta_wide[:, :heads].copy_(d["beta"])
    beta_strided = beta_wide[:, :heads]

    flashkda_fwd(
        None,
        None,
        None,
        g=g_off,
        beta=beta_strided,
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_off,
        cu_seqlens=d["cu"],
        state_pool=state_off,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
        qk_raw=qk_off,
        v_raw=v_off,
        conv_weight=w_off,
        conv_pool=pool_strided,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(out_off, out_gold, atol=0, rtol=0)
    torch.testing.assert_close(pool_strided, pool_gold, atol=0, rtol=0)
    torch.testing.assert_close(state_off, state_gold, atol=0, rtol=0)
    # Canary elements around offset/strided views untouched
    assert torch.all(out_buf[:1] == -9) and torch.all(out_buf[1 + out_gold.numel() :] == -9)
    assert torch.all(pool_padded[:, :, -1] == -5)
    assert torch.all(state_buf[:1] == -9)

    # Independently staged odd-stride conv_pool with DENSE aligned state_pool
    # and non-identity state_indices=[2, 0]: conv_prepare must index sequence-ordered
    # conv scratch via seq_id rather than falling back to a.indices.
    pool_indep_pad = torch.full(
        (slots, 3, heads * 256 + 1), -5, device="cuda", dtype=torch.bfloat16
    )
    pool_indep = pool_indep_pad[:, :, : heads * 256]
    pool_indep.copy_(d["conv_pool"])
    state_dense = d["state_pool"].clone()
    out_indep = torch.empty_like(out_gold)
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_indep,
        cu_seqlens=d["cu"],
        state_pool=state_dense,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_indep,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_indep, out_gold, atol=0, rtol=0)
    torch.testing.assert_close(pool_indep, pool_gold, atol=0, rtol=0)
    torch.testing.assert_close(state_dense, state_gold, atol=0, rtol=0)
    assert torch.all(pool_indep_pad[:, :, -1] == -5)

    # Broadcast read-only initial_state (zero slot stride) with non-overlapping strided final_state
    init_single = torch.randn(1, heads, 128, 64, device="cuda", dtype=torch.float32) * 0.2
    init_bcast = init_single.expand(len(seqlens), heads, 128, 64)
    init_dense = init_bcast.contiguous()
    final_gold = torch.empty((len(seqlens), heads, 128, 64), device="cuda", dtype=torch.float32)
    out_bcast_gold = torch.empty_like(out_gold)
    pool_bcast_gold = d["conv_pool"].clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_bcast_gold,
        cu_seqlens=d["cu"],
        initial_state=init_dense,
        final_state=final_gold,
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_bcast_gold,
        has_initial_state=d["has_init"],
    )
    final_wide = torch.full(
        (len(seqlens), heads + 2, 128, 64), -7.0, device="cuda", dtype=torch.float32
    )
    final_strided = final_wide[:, :heads, :, :]
    out_bcast = torch.empty_like(out_gold)
    pool_bcast = d["conv_pool"].clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_bcast,
        cu_seqlens=d["cu"],
        initial_state=init_bcast,
        final_state=final_strided,
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_bcast,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_bcast, out_bcast_gold, atol=0, rtol=0)
    torch.testing.assert_close(final_strided, final_gold, atol=0, rtol=0)
    torch.testing.assert_close(pool_bcast, pool_bcast_gold, atol=0, rtol=0)
    assert torch.all(final_wide[:, heads:, :, :] == -7.0)


def test_fused_graph_capture_and_replay():
    """Fused conv_prepare + scan must be Graph capture & replay safe."""
    heads = 16
    seqlens = [32, 48]
    slots = 2
    state_indices = [1, 0]
    has_init = [True, False]
    d = _make_inputs(
        seqlens,
        heads,
        pool_slots=slots,
        state_indices=state_indices,
        has_initial_state=has_init,
        seed=505,
    )
    T = d["g"].size(0)
    out_eager = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)
    state_eager = d["state_pool"].clone()
    pool_eager = d["conv_pool"].clone()

    # Warmup / eager reference
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_eager,
        cu_seqlens=d["cu"],
        state_pool=state_eager,
        state_indices=d["idx"],
        raw_cu_seqlens=tuple(d["cu_list"]),
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_eager,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()

    out_graph = torch.empty_like(out_eager)
    state_graph = d["state_pool"].clone()
    pool_graph = d["conv_pool"].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out_graph,
            cu_seqlens=d["cu"],
            state_pool=state_graph,
            state_indices=d["idx"],
            raw_cu_seqlens=tuple(d["cu_list"]),
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=pool_graph,
            has_initial_state=d["has_init"],
        )

    for _ in range(3):
        state_graph.copy_(d["state_pool"])
        pool_graph.copy_(d["conv_pool"])
        out_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out_eager, atol=0, rtol=0)
        torch.testing.assert_close(state_graph, state_eager, atol=0, rtol=0)
        torch.testing.assert_close(pool_graph, pool_eager, atol=0, rtol=0)

    # Replay with a shortened cu_seqlens endpoint (80 -> 64) even though capture
    # used trusted raw_cu_seqlens=(0, 32, 80) with zero suffix padding.
    short_cu = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
    out_short_eager = torch.full_like(out_eager, -7.0)
    state_short_eager = d["state_pool"].clone()
    pool_short_eager = d["conv_pool"].clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_short_eager,
        cu_seqlens=short_cu,
        state_pool=state_short_eager,
        state_indices=d["idx"],
        raw_cu_seqlens=(0, 32, 64),
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_short_eager,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()

    d["cu"].copy_(short_cu)
    state_graph.copy_(d["state_pool"])
    pool_graph.copy_(d["conv_pool"])
    out_graph.fill_(-7.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(out_graph[64:] == 0)
    torch.testing.assert_close(out_graph, out_short_eager, atol=0, rtol=0)
    torch.testing.assert_close(state_graph, state_short_eager, atol=0, rtol=0)
    torch.testing.assert_close(pool_graph, pool_short_eager, atol=0, rtol=0)


def test_fused_graph_capture_staged_isolation_and_int64_rejection(monkeypatch):
    """Graph capture must isolate unowned/empty staged slots and reject int64 cu_seqlens."""
    monkeypatch.delenv("PLA_SANITY_CHECK", raising=False)
    heads = 8
    # seq 0 is empty (slot 2), seq 1 is nonempty (slot 1), seq 2 has invalid slot (-1); slot 0 is unowned.
    seqlens = [0, 24, 16]
    slots = 3
    state_indices = [2, 1, -1]
    has_init = [True, True, True]
    d = _make_inputs(
        seqlens,
        heads,
        pool_slots=slots,
        state_indices=state_indices,
        has_initial_state=has_init,
        seed=515,
    )
    T = d["g"].size(0)
    cu32 = d["cu"]
    cu64 = cu32.to(torch.int64)

    # Eager int64 cu_seqlens remains accepted (with range validation) and matches golden reference
    out_gold = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)
    state_gold = d["state_pool"].clone()
    pool_gold = d["conv_pool"].clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_gold,
        cu_seqlens=cu64,
        state_pool=state_gold,
        state_indices=d["idx"],
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_gold,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()

    # Graph capture with int64 cu_seqlens must be rejected cleanly in both ops.py and _C.flashkda_conv_fwd
    out_reject = torch.empty_like(out_gold)
    pool_reject = d["conv_pool"].clone()
    with pytest.raises(ValueError, match="Graph capture requires int32 cu_seqlens"):
        g_reject = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_reject):
            flashkda_fwd(
                None,
                None,
                None,
                g=d["g"],
                beta=d["beta"],
                A_log=d["a_log"],
                dt_bias=d["dt_bias"],
                out=out_reject,
                cu_seqlens=cu64,
                qk_raw=d["qk_raw"],
                v_raw=d["v_raw"],
                conv_weight=d["conv_weight"],
                conv_pool=pool_reject,
            )
    with pytest.raises(RuntimeError, match="Graph capture requires int32 cu_seqlens"):
        g_reject_c = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_reject_c):
            flashkdapro._C.flashkda_conv_fwd(
                d["qk_raw"],
                d["v_raw"],
                d["conv_weight"],
                pool_reject,
                None,
                d["g"],
                d["beta"],
                d["a_log"],
                d["dt_bias"],
                out_reject,
                64**-0.5,
                -5.0,
                None,
                None,
                cu64,
                None,
                None,
            )

    # Misaligned state_pool + odd-stride conv_pool captured under Graph with int32 cu_seqlens
    state_buf = torch.full((state_gold.numel() + 5,), -9.0, device="cuda", dtype=torch.float32)
    state_off = state_buf[1 : 1 + state_gold.numel()].view_as(state_gold)
    state_off.copy_(d["state_pool"])
    pool_pad = torch.full((slots, 3, heads * 256 + 1), -5, device="cuda", dtype=torch.bfloat16)
    pool_off = pool_pad[:, :, : heads * 256]
    pool_off.copy_(d["conv_pool"])
    out_graph = torch.empty_like(out_gold)

    # Warmup once before capture
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_graph,
        cu_seqlens=cu32,
        state_pool=state_off,
        state_indices=d["idx"],
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_off,
        has_initial_state=d["has_init"],
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out_graph,
            cu_seqlens=cu32,
            state_pool=state_off,
            state_indices=d["idx"],
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=pool_off,
            has_initial_state=d["has_init"],
        )

    # Replay with sentinel values placed in unowned slot 0 and empty-sequence conv slot 2
    state_off.copy_(d["state_pool"])
    pool_off.copy_(d["conv_pool"])
    state_off[0].fill_(42.0)
    pool_off[0].fill_(42.0)
    pool_off[2].fill_(37.0)
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()

    # Unowned slot 0 must never be overwritten by invalid index -1 during Graph replay
    assert torch.all(state_off[0] == 42.0)
    assert torch.all(pool_off[0] == 42.0)
    # Empty sequence's conv_pool slot 2 must never be overwritten during Graph replay
    assert torch.all(pool_off[2] == 37.0)
    # Owned nonempty slot 1 and output match golden reference
    torch.testing.assert_close(out_graph, out_gold, atol=0, rtol=0)
    torch.testing.assert_close(state_off[1], state_gold[1], atol=0, rtol=0)
    torch.testing.assert_close(state_off[2], state_gold[2], atol=0, rtol=0)
    torch.testing.assert_close(pool_off[1], pool_gold[1], atol=0, rtol=0)
    assert torch.all(state_buf[:1] == -9.0) and torch.all(pool_pad[:, :, -1] == -5)


def test_fused_validation_errors(monkeypatch):
    """Contract checks: partial fused inputs, bad beta, small pool, aliases, repair opt-in."""
    heads = 4
    d = _make_inputs([16, 16], heads, pool_slots=2, seed=606)
    T = d["g"].size(0)
    out = torch.empty((T, heads, 128), device="cuda", dtype=torch.bfloat16)

    # 1. Partial fused inputs (missing qk_raw) must raise ValueError, not silently run unfused
    with pytest.raises(ValueError, match="fused conv requires"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )

    # 2. Missing ordinary q/k/v when unfused
    with pytest.raises(ValueError, match="q, k, and v are required"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
        )

    # 3. Bad beta dtype
    with pytest.raises(RuntimeError, match="beta"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"].float(),
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )

    # 4. Unindexed conv_pool smaller than N=2
    tiny_pool = d["conv_pool"][:1].contiguous()
    with pytest.raises(RuntimeError, match="conv_pool"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=tiny_pool,
        )

    # 5. Aliasing out with v_raw storage
    out_alias = d["v_raw"].view(T, heads, 128)
    with pytest.raises(RuntimeError, match="share storage"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out_alias,
            cu_seqlens=d["cu"],
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )

    # 6. Overlapping non-identical initial/final states
    big_state = torch.randn(3, heads, 128, 64, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="alias"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            initial_state=big_state[:2],
            final_state=big_state[1:],
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )

    # 7. PLA_FLASHKDA_TC02_DIM64_REPAIR=1 must be rejected BEFORE modifying conv_pool
    pool_before = d["conv_pool"].clone()
    monkeypatch.setenv("PLA_FLASHKDA_TC02_DIM64_REPAIR", "1")
    with pytest.raises(RuntimeError, match="PLA_FLASHKDA_TC02_DIM64_REPAIR"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )
    torch.testing.assert_close(d["conv_pool"], pool_before, atol=0, rtol=0)
    monkeypatch.delenv("PLA_FLASHKDA_TC02_DIM64_REPAIR", raising=False)

    # 8. Overflowing int64 cu_seqlens (both endpoint and interior entries, and via raw_cu_seqlens) must be rejected
    for bad_cu, raw_cu in (
        (torch.tensor([0, 16, (1 << 32) + 32], device="cuda", dtype=torch.int64), None),
        (torch.tensor([0, (1 << 32) + 16, 32], device="cuda", dtype=torch.int64), None),
        (
            torch.tensor([0, 16, 32], device="cuda", dtype=torch.int64),
            (0, (1 << 32) + 16, 32),
        ),
    ):
        with pytest.raises(ValueError, match="exceeds? int32 range"):
            flashkda_fwd(
                None,
                None,
                None,
                g=d["g"],
                beta=d["beta"],
                A_log=d["a_log"],
                dt_bias=d["dt_bias"],
                out=out,
                cu_seqlens=bad_cu,
                raw_cu_seqlens=raw_cu,
                qk_raw=d["qk_raw"],
                v_raw=d["v_raw"],
                conv_weight=d["conv_weight"],
                conv_pool=d["conv_pool"],
            )

    # 9. PLA_BYPASS_EXEC=1 (snapshotted at extension import time) must be side-effect free
    bypass_script = (
        "import torch\n"
        "from pla.prefill.flashkdapro import flashkda_fwd\n"
        "T, H = 32, 4\n"
        "qk_raw = torch.randn(T, 2 * H * 64, device='cuda', dtype=torch.bfloat16)\n"
        "v_raw = torch.randn(T, H * 128, device='cuda', dtype=torch.bfloat16)\n"
        "w = torch.randn(H * 256, 4, device='cuda', dtype=torch.float32)\n"
        "pool = torch.full((2, 3, H * 256), -4.0, device='cuda', dtype=torch.bfloat16)\n"
        "pool_before = pool.clone()\n"
        "g = torch.randn(T, H, 64, device='cuda', dtype=torch.bfloat16)\n"
        "beta = torch.randn(T, H, device='cuda', dtype=torch.bfloat16)\n"
        "a_log = torch.zeros(H, device='cuda', dtype=torch.float32)\n"
        "dt_bias = torch.zeros(H, 64, device='cuda', dtype=torch.float32)\n"
        "out = torch.full((T, H, 128), -3.0, device='cuda', dtype=torch.bfloat16)\n"
        "out_before = out.clone()\n"
        "cu = torch.tensor([0, 16, 32], device='cuda', dtype=torch.int32)\n"
        "flashkda_fwd(None, None, None, g=g, beta=beta, A_log=a_log, dt_bias=dt_bias, "
        "out=out, cu_seqlens=cu, qk_raw=qk_raw, v_raw=v_raw, conv_weight=w, conv_pool=pool)\n"
        "torch.cuda.synchronize()\n"
        "torch.testing.assert_close(out, out_before, atol=0, rtol=0)\n"
        "torch.testing.assert_close(pool, pool_before, atol=0, rtol=0)\n"
    )
    env = dict(os.environ)
    env["PLA_BYPASS_EXEC"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    res = subprocess.run(
        [sys.executable, "-c", bypass_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"PLA_BYPASS_EXEC subprocess failed:\n{res.stdout}\n{res.stderr}"

    # 10. T == 0 empty batch must be rejected cleanly
    cu_zero = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="positive T"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"][:0],
            beta=d["beta"][:0],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out[:0],
            cu_seqlens=cu_zero,
            qk_raw=d["qk_raw"][:0],
            v_raw=d["v_raw"][:0],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )

    # 11. PLA_SANITY_CHECK=1 must reject duplicate writable state_indices slots,
    # including empty + nonempty sequences targeting the same final_state slot.
    dup_idx = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    monkeypatch.setenv("PLA_SANITY_CHECK", "1")
    with pytest.raises(RuntimeError, match="duplicate writable"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            state_indices=dup_idx,
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )
    cu_empty_dup = torch.tensor([0, 0, T], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="duplicate writable final_state"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=cu_empty_dup,
            state_pool=d["state_pool"],
            state_indices=dup_idx,
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )
    # Direct _C.flashkda_conv_fwd must also reject out-of-bounds cu_seqlens under PLA_SANITY_CHECK=1
    cu_oob = torch.tensor([0, T + 16], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cu_seqlens"):
        flashkdapro._C.flashkda_conv_fwd(
            d["qk_raw"],
            d["v_raw"],
            d["conv_weight"],
            d["conv_pool"],
            None,
            d["g"],
            d["beta"],
            d["a_log"],
            d["dt_bias"],
            out,
            64**-0.5,
            -5.0,
            None,
            None,
            cu_oob,
            None,
            None,
        )
    monkeypatch.delenv("PLA_SANITY_CHECK", raising=False)

    # 12. Internally overlapping writable final_state / state_pool views must be rejected
    expanded_state = torch.randn(1, heads, 128, 64, device="cuda", dtype=torch.float32).expand(
        2, heads, 128, 64
    )
    with pytest.raises(RuntimeError, match="overlapping"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            final_state=expanded_state,
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )
    with pytest.raises(RuntimeError, match="overlapping"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            state_pool=expanded_state,
            state_indices=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )

    # Interleaved [4, 4, 128, 64] with strides (16384, 24576, 64, 1) collides at slot=3,h=0 vs slot=0,h=2
    interleaved_buf = torch.zeros(16 * 8192, device="cuda", dtype=torch.float32)
    colliding_pool = interleaved_buf.as_strided((4, heads, 128, 64), (16384, 24576, 64, 1))
    with pytest.raises(RuntimeError, match="overlapping"):
        flashkda_fwd(
            None,
            None,
            None,
            g=d["g"],
            beta=d["beta"],
            A_log=d["a_log"],
            dt_bias=d["dt_bias"],
            out=out,
            cu_seqlens=d["cu"],
            state_pool=colliding_pool,
            state_indices=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            qk_raw=d["qk_raw"],
            v_raw=d["v_raw"],
            conv_weight=d["conv_weight"],
            conv_pool=d["conv_pool"],
        )

    # Interleaved [3, 4, 128, 64] with strides (16384, 24576, 64, 1) is strictly non-overlapping and must succeed
    valid_pool = interleaved_buf.as_strided((3, heads, 128, 64), (16384, 24576, 64, 1))
    ref_pool = torch.randn(3, heads, 128, 64, device="cuda", dtype=torch.float32) * 0.2
    valid_pool.copy_(ref_pool)
    idx_ilv = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    out_ilv_ref = torch.empty_like(out)
    pool_ilv_init = torch.randn(3, 3, heads * 256, device="cuda", dtype=torch.bfloat16) * 0.2
    pool_ilv_ref = pool_ilv_init.clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_ilv_ref,
        cu_seqlens=d["cu"],
        state_pool=ref_pool,
        state_indices=idx_ilv,
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_ilv_ref,
    )
    out_ilv = torch.empty_like(out)
    pool_ilv = pool_ilv_init.clone()
    flashkda_fwd(
        None,
        None,
        None,
        g=d["g"],
        beta=d["beta"],
        A_log=d["a_log"],
        dt_bias=d["dt_bias"],
        out=out_ilv,
        cu_seqlens=d["cu"],
        state_pool=valid_pool,
        state_indices=idx_ilv,
        qk_raw=d["qk_raw"],
        v_raw=d["v_raw"],
        conv_weight=d["conv_weight"],
        conv_pool=pool_ilv,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_ilv, out_ilv_ref, atol=0, rtol=0)
    torch.testing.assert_close(valid_pool, ref_pool, atol=0, rtol=0)
    torch.testing.assert_close(pool_ilv, pool_ilv_ref, atol=0, rtol=0)
