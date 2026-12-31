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

"""Compare public commit on PLA and SGLang conv layouts, including graph replay.

CUDA_VISIBLE_DEVICES=0 python scripts/decode/kda_mtp_sglang/test_commit_layouts.py
"""

import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "private"))

import torch

from _common import Cfg, SpecState, build_commit_inputs, index_view, layout_copy
from test_correctness import conv_scatter_reference
from _reference import fold_reference, score
from pla.decode.kda_mtp_sglang import _C, commit_kda_replayssm_after_verify


def run_large_case(batch, layers, grouped=False, heads=8):
    cfg = Cfg(bs=batch, pool=2 * batch + 8, heads=heads, num_spec=15, layers=layers)
    ci = build_commit_inputs(cfg)
    direct = SpecState.from_commit_inputs(ci)
    if grouped:
        direct.replayssm_rawk = direct.replayssm_rawk[:, :, :4].contiguous()
    slots = torch.arange(batch, 0, -1, device="cuda", dtype=torch.int64)
    slots[-2:] = torch.tensor([0, -1], device="cuda")
    accepted = torch.arange(batch, device="cuda", dtype=torch.int64) % 17
    kwargs = dict(state_batch_indices=slots, accept_lens=accepted,
                  last_correct_step_indices=accepted - 1, null_block_id=0)
    active = (slots > 0) & (accepted > 0)
    kwargs["last_correct_step_indices"] = torch.where(active, accepted - 1, -1)
    initial = direct.temporal.clone()
    initial_conv = direct.conv[0].clone()
    expected_conv = initial_conv.clone()
    requests = torch.arange(batch, device="cuda")[active]
    expected_conv[:, slots[active]] = direct.intermediate_conv_window[0][
        :, requests, accepted[active] - 1]
    reference = copy.deepcopy(direct)
    disabled = torch.full_like(slots, -1)
    commit_kda_replayssm_after_verify(
        spec_state=reference, mamba_track_indices=disabled,
        mamba_steps_to_track=disabled, **kwargs)

    def reset():
        direct.temporal.copy_(initial)
        direct.conv[0].copy_(initial_conv)

    def check():
        torch.cuda.synchronize()
        error = (direct.temporal - reference.temporal).abs().max().item()
        limit = reference.temporal.abs().max().item() * 5e-6
        assert torch.isfinite(direct.temporal).all() and error <= limit, (error, limit)
        assert torch.equal(direct.conv[0], reference.conv[0])
        assert torch.equal(direct.conv[0], expected_conv), "conv indexing oracle"
        untouched = torch.ones(cfg.slots, dtype=torch.bool, device="cuda")
        untouched[slots[active]] = False
        assert torch.equal(direct.temporal[:, untouched], initial[:, untouched])
        assert torch.equal(direct.conv[0][:, untouched], initial_conv[:, untouched])

    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    for _ in range(2):
        reset()
        graph.replay()
        check()

    for name in ("replayssm_rawk", "replayssm_g"):
        original = getattr(direct, name)
        unaligned = torch.empty(original.numel() + 1, device="cuda", dtype=original.dtype)[1:]
        unaligned = unaligned.view_as(original).copy_(original)
        setattr(direct, name, unaligned)
        reset()
        commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
        check()
        setattr(direct, name, original)

    for tensors in (direct.conv, direct.intermediate_conv_window):
        original = tensors[0]
        tensors[0] = torch.empty(
            original.numel() + 1, device="cuda", dtype=original.dtype
        )[1:].view_as(original).copy_(original)
        reset()
        commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
        check()
        tensors[0] = original
    original = direct.intermediate_conv_window[0]
    storage = torch.full((*original.shape[:-1], original.shape[-1] * 2),
                         7, device="cuda", dtype=original.dtype)
    direct.intermediate_conv_window[0] = storage[..., ::2].copy_(original)
    reset()
    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    check()
    assert torch.equal(storage[..., ::2], original), "conv input mutated"
    assert (storage[..., 1::2] == 7).all(), "conv spare storage mutated"
    direct.intermediate_conv_window[0] = original

    tracks = torch.where(active, torch.arange(batch, device="cuda") + batch + 1, -1)
    reset()
    commit_kda_replayssm_after_verify(
        spec_state=direct, mamba_track_indices=tracks,
        mamba_steps_to_track=kwargs["last_correct_step_indices"], **kwargs)
    torch.cuda.synchronize()
    torch.testing.assert_close(direct.temporal[:, slots[active]],
                               reference.temporal[:, slots[active]], rtol=0, atol=0)
    torch.testing.assert_close(direct.temporal[:, tracks[active]],
                               reference.temporal[:, slots[active]], rtol=0, atol=0)
    assert torch.equal(direct.conv[0][:, tracks[active]], reference.conv[0][:, slots[active]])
    print(f"PASS B={batch} H={heads} layers={layers} grouped={grouped}: accept 0..16, "
          "slots/null, graph, tracking, alignment fallback, strided conv, conv oracle")


def run_no_tracking_case(index_dtype, index_stride=1, ring_len=16):
    cfg = Cfg(bs=4, pool=8, heads=12, num_spec=ring_len - 1, ring_len=ring_len, layers=69,
              ring_pool=6, scratch_pool=7)
    mid = ring_len // 2
    ci = build_commit_inputs(cfg)

    def indices(values):
        storage = torch.full((len(values) * index_stride,), -99,
                             device="cuda", dtype=index_dtype)
        view = storage[::index_stride]
        view.copy_(torch.tensor(values, device="cuda", dtype=index_dtype))
        return view

    ci["state_batch_indices"] = indices([0, 1, 2, 3])
    ci["accept_lens"] = indices([0, 1, mid, ring_len])
    ci["last_correct_step_indices"] = indices([-1, 0, mid - 1, ring_len - 1])
    direct = SpecState.from_commit_inputs(ci)
    initial = direct.temporal.clone()
    initial_conv = direct.conv[0].clone()
    kwargs = dict(state_batch_indices=ci["state_batch_indices"],
                  accept_lens=ci["accept_lens"],
                  last_correct_step_indices=ci["last_correct_step_indices"],
                  null_block_id=-1)
    rings_before = {key: ci[key].clone() for key in ("rawv", "rawk", "gk", "beta")}
    windows_before = direct.intermediate_conv_window[0].clone()

    def reset():
        direct.temporal.copy_(initial)
        direct.conv[0].copy_(initial_conv)

    def expected():
        reference_ci = dict(ci, temporal=initial, conv=[initial_conv])
        return fold_reference(reference_ci, cfg), conv_scatter_reference(reference_ci)

    def check(want, conv_want):
        torch.cuda.synchronize()
        error = score(direct.temporal, want, "no-tracking fold")
        assert error["finite"] and error["max_rel"] <= 5e-6, error
        assert torch.equal(direct.conv[0], conv_want), "no-tracking conv oracle"
        assert torch.equal(direct.temporal[:, 4:], initial[:, 4:]), "spare state"
        assert torch.equal(direct.conv[0][:, 4:], initial_conv[:, 4:]), "spare conv"
        for key, before in rings_before.items():
            assert torch.equal(ci[key], before), "ring input mutated"
        assert torch.equal(direct.intermediate_conv_window[0], windows_before)

    want, conv_want = expected()
    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    check(want, conv_want)
    no_track = direct.temporal.clone()
    no_track_conv = direct.conv[0].clone()
    reset()
    disabled = indices([-1] * cfg.bs)
    commit_kda_replayssm_after_verify(
        spec_state=direct, mamba_track_indices=disabled,
        mamba_steps_to_track=disabled, **kwargs)
    check(want, conv_want)
    assert torch.equal(direct.temporal, no_track), "tracking specialization changed recurrence"
    assert torch.equal(direct.conv[0], no_track_conv)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    ci["state_batch_indices"].copy_(torch.tensor([3, 2, 1, 0], device="cuda"))
    ci["accept_lens"].copy_(torch.tensor([ring_len, 0, 1, mid], device="cuda"))
    ci["last_correct_step_indices"].copy_(torch.tensor([ring_len - 1, -1, 0, mid - 1], device="cuda"))
    want, conv_want = expected()
    reset()
    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    check(want, conv_want)
    eager = direct.temporal.clone()
    eager_conv = direct.conv[0].clone()
    reset()
    graph.replay()
    check(want, conv_want)
    assert torch.equal(direct.temporal, eager), "stale no-tracking Graph indices"
    assert torch.equal(direct.conv[0], eager_conv)

    ci["ring_indices"] = indices([5, 2, 4, 0])
    ci["src_indices_raw"] = indices([6, 4, 1, 3])
    kwargs.update(ring_indices=ci["ring_indices"], src_indices_raw=ci["src_indices_raw"])
    want, conv_want = expected()
    reset()
    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    check(want, conv_want)
    mapped = direct.temporal.clone()
    mapped_conv = direct.conv[0].clone()
    reset()
    commit_kda_replayssm_after_verify(
        spec_state=direct, mamba_track_indices=disabled,
        mamba_steps_to_track=disabled, **kwargs)
    check(want, conv_want)
    assert torch.equal(direct.temporal, mapped), "mapped tracking specialization"
    assert torch.equal(direct.conv[0], mapped_conv)
    mapped_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(mapped_graph):
        commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    ci["ring_indices"].copy_(torch.tensor([1, 5, 0, 4], device="cuda"))
    ci["src_indices_raw"].copy_(torch.tensor([2, 6, 4, 0], device="cuda"))
    want, conv_want = expected()
    reset()
    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    check(want, conv_want)
    mapped_eager = direct.temporal.clone()
    mapped_eager_conv = direct.conv[0].clone()
    reset()
    mapped_graph.replay()
    check(want, conv_want)
    assert torch.equal(direct.temporal, mapped_eager), "stale ring Graph mapping"
    assert torch.equal(direct.conv[0], mapped_eager_conv), "stale scratch Graph mapping"

    if index_dtype == torch.int64:
        ci["state_batch_indices"].copy_(torch.tensor([3, (1 << 32) + 2, 1, 0], device="cuda"))
        ci["ring_indices"].copy_(torch.tensor([1, 5, (1 << 32) + 1, 4], device="cuda"))
        ci["accept_lens"].copy_(torch.tensor([1, 1, 1, (1 << 32) + 1], device="cuda"))
        ci["last_correct_step_indices"].fill_(-1)
        want, conv_want = expected()
        reset()
        mapped_graph.replay()
        check(want, conv_want)
    print(f"PASS no-tracking H=12 B=4 layers=69 ring={ring_len} indices={index_dtype} "
          f"stride={index_stride}: FP64 oracle, zero/full accept, disabled tracking, "
          "independent mappings, dynamic Graph, int64 high words")


def run_ring_case(ring_len, index_dtype):
    cfg = Cfg(bs=4, pool=8, heads=4, num_spec=ring_len - 1,
              ring_len=ring_len, layers=2)
    accepted = torch.tensor([0, 1, max(1, ring_len // 2), ring_len],
                            device="cuda", dtype=index_dtype)
    ci = build_commit_inputs(cfg, accept_lens=accepted)
    ci["state_batch_indices"] = torch.tensor([3, 2, 1, 0], device="cuda",
                                             dtype=index_dtype)
    ci["last_correct_step_indices"] = (accepted - 1).to(index_dtype)
    track_idx = torch.tensor([-1, 5, 6, 7], device="cuda", dtype=index_dtype)
    track_step = torch.where(accepted > 0, (accepted - 1) // 2, -1)
    initial = SpecState.from_commit_inputs(ci)
    direct = copy.deepcopy(initial)
    expected = fold_reference(ci, cfg)
    partial_ci = dict(ci, accept_lens=track_step + 1)
    partial = fold_reference(partial_ci, cfg)
    for slot, dst in zip(ci["state_batch_indices"].tolist()[1:],
                         track_idx.tolist()[1:]):
        expected[:, dst] = partial[:, slot]
    expected_conv = initial.conv[0].clone()
    for i in range(1, cfg.bs):
        expected_conv[:, ci["state_batch_indices"][i]] = (
            initial.intermediate_conv_window[0][:, i, accepted[i] - 1])
        expected_conv[:, track_idx[i]] = (
            initial.intermediate_conv_window[0][:, i, track_step[i]])
    kwargs = dict(state_batch_indices=ci["state_batch_indices"],
                  accept_lens=accepted,
                  last_correct_step_indices=ci["last_correct_step_indices"],
                  mamba_track_indices=track_idx, mamba_steps_to_track=track_step,
                  null_block_id=-1)

    def check():
        torch.cuda.synchronize()
        error = score(direct.temporal, expected, "ring fold")
        assert error["finite"] and error["max_rel"] <= 5e-6, error
        assert torch.equal(direct.conv[0], expected_conv), "ring conv oracle"
        assert torch.equal(direct.temporal[:, [3, 4]], initial.temporal[:, [3, 4]])
        assert torch.equal(direct.conv[0][:, [3, 4]], initial.conv[0][:, [3, 4]])

    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    for _ in range(2):
        direct.temporal.copy_(initial.temporal)
        direct.conv[0].copy_(initial.conv[0])
        graph.replay()
        check()
    print(f"PASS ring={ring_len} indices={index_dtype}: FP64 oracle, full/zero "
          "accept, tracking, untouched slots, graph replay")


def run_joint_rollback_case(heads, padded_requests=0):
    cfg = Cfg(bs=3, heads=heads, num_spec=3, pool=5, ring_pool=6, scratch_pool=4)
    ci = build_commit_inputs(cfg)
    channels = 3 * cfg.dim
    gen = torch.Generator(device="cuda").manual_seed(211)
    # The production pool stores [width, QKV channels] contiguously.
    def window(*outer):
        pool = torch.randn(*outer, 3, channels, device="cuda",
                           dtype=torch.bfloat16, generator=gen)
        return pool.transpose(-1, -2)

    ci["conv"] = [window(1, cfg.slots)]
    ci["intermediate_conv_window"] = [window(1, cfg.scratch_rows, cfg.draft_token_num)]
    ci["ring_indices"] = torch.tensor([1, 3, 2], device="cuda")
    ci["src_indices_raw"] = torch.tensor([2, 0, 1], device="cuda")
    # Keep distinct live requests at both ends of the grid. Masked requests
    # exercise large-grid traversal without allocating extra state slots.
    def pad_requests(values, fill):
        if not padded_requests:
            return values
        return torch.cat((values[:1], values.new_full((padded_requests,), fill), values[1:]))

    for key in ("state_batch_indices", "ring_indices", "src_indices_raw",
                "accept_lens", "last_correct_step_indices"):
        ci[key] = pad_requests(ci[key], 0 if key == "accept_lens" else -1)
    state = SpecState.from_commit_inputs(ci)
    checkpoint = state.temporal.clone()
    conv = state.conv[0].clone()

    def commit():
        commit_kda_replayssm_after_verify(
            spec_state=state, state_batch_indices=ci["state_batch_indices"],
            accept_lens=ci["accept_lens"], last_correct_step_indices=ci["last_correct_step_indices"],
            ring_indices=ci["ring_indices"], src_indices_raw=ci["src_indices_raw"], null_block_id=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit()
    # Row zero can roll back its convolution while the null checkpoint is masked.
    # Ring, source, and accepted length can each disable a different update.
    for rings, sources, accepted, steps in (
            ([1, -1, 2], [2, 1, -1], [0, 2, 1], [2, 1, 0]),
            ([3, 2, 1], [1, -1, 0], [0, 3, 0], [1, -1, 3])):
        for key, values in (("ring_indices", rings), ("src_indices_raw", sources),
                            ("accept_lens", accepted), ("last_correct_step_indices", steps)):
            ci[key].copy_(pad_requests(ci[key].new_tensor(values), 0 if key == "accept_lens" else -1))
        reference = dict(ci, temporal=checkpoint, conv=[conv])
        want = fold_reference(reference, cfg, null_block_id=0)
        want_conv = conv_scatter_reference(reference)
        for invoke in (commit, graph.replay):
            state.temporal.copy_(checkpoint)
            state.conv[0].copy_(conv)
            invoke()
            error = score(state.temporal, want, "joint commit")
            assert error["finite"] and error["max_rel"] <= 5e-6, error
            assert torch.equal(state.conv[0], want_conv), "independent rollback mask"


def run_conv_case(dtype, width, index_dtype):
    gen = torch.Generator(device="cuda").manual_seed(1234)
    src = torch.randn(2, 4, 3, 129, width, device="cuda", dtype=dtype, generator=gen)
    initial = torch.randn(2, 6, 129, width, device="cuda", dtype=dtype, generator=gen)
    dst_idx = torch.tensor([4, -1, 1, 2], device="cuda", dtype=index_dtype)
    step_idx = torch.tensor([2, 0, 1, -1], device="cuda", dtype=index_dtype)
    expected = initial.clone()
    expected[:, 4] = src[:, 0, 2]
    expected[:, 1] = src[:, 2, 1]
    dst = initial.clone()
    _C.conv_window_scatter(dst, src, dst_idx, step_idx)
    torch.cuda.synchronize()
    assert torch.equal(dst, expected), "conv dtype/window oracle"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _C.conv_window_scatter(dst, src, dst_idx, step_idx)
    for _ in range(2):
        dst.copy_(initial)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(dst, expected), "conv graph dtype/window oracle"
    print(f"PASS conv dtype={dtype} width={width} indices={index_dtype}: "
          "byte-exact oracle, masked requests, odd channels, graph replay")


def run_mapped_case(dtype, layout="pitched", steps=8, inner=False,
                    ring_rows=4, width_dim=False, layers=2,
                    index_dtype=torch.int64, grouped=False):
    cfg = Cfg(bs=4, pool=8, ring_pool=ring_rows, scratch_pool=7, heads=2,
              num_spec=steps - 1, ring_len=steps, layers=layers,
              checkpoint_dtype=dtype)
    ci = build_commit_inputs(cfg)
    if grouped:
        ci["rawk"] = ci["rawk"][:, :, :1].contiguous()
    ci["state_batch_indices"] = index_view([4, 1, -1, 2], index_dtype)
    ci["ring_indices"] = index_view([2, 0, -1, -1], index_dtype)
    ci["src_indices_raw"] = index_view([5, 3, -1, 1], index_dtype)
    ci["accept_lens"] = index_view([1, steps, -1, 1], index_dtype)
    ci["last_correct_step_indices"] = index_view([0, steps - 1, -1, 0], index_dtype)
    tracks = index_view([6, 7, -1, -1], index_dtype)
    track_steps = index_view([0, (steps - 1) // 2, -1, -1], index_dtype)
    guarded = []
    ci["temporal"], storage, mask = layout_copy(
        ci["temporal"], "pitched" if layout == "unaligned" else layout,
        stacked=True, offset=1 if layout == "unaligned" else 8)
    guarded.append((storage, mask, storage.clone()))
    for key in ("rawv", "rawk", "gk", "beta"):
        ci[key], storage, mask = layout_copy(ci[key], "inner" if inner else "pitched", True)
        guarded.append((storage, mask, storage.clone()))
    ci["conv"][0], storage, mask = layout_copy(ci["conv"][0], stacked=True)
    guarded.append((storage, mask, storage.clone()))
    source = torch.randn(layers, cfg.scratch_rows, steps + 2, cfg.dim,
                         dtype=torch.bfloat16, device="cuda")
    ci["intermediate_conv_window"][0] = source.unfold(2, 3, 1)
    source_before = source.clone()
    initial = ci["temporal"].clone()
    initial_conv = ci["conv"][0].clone()
    oracle = fold_reference(ci, cfg, track_idx=tracks, track_step=track_steps)
    expected_conv = conv_scatter_reference(ci, tracks, track_steps)
    direct = SpecState.from_commit_inputs(ci)
    if width_dim:
        direct.conv = [t.transpose(-1, -2) for t in direct.conv]
        direct.intermediate_conv_window = [t.transpose(-1, -2) for t in direct.intermediate_conv_window]
    kwargs = dict(state_batch_indices=ci["state_batch_indices"],
                  ring_indices=ci["ring_indices"], src_indices_raw=ci["src_indices_raw"],
                  accept_lens=ci["accept_lens"],
                  last_correct_step_indices=ci["last_correct_step_indices"],
                  mamba_track_indices=tracks, mamba_steps_to_track=track_steps)
    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    torch.cuda.synchronize()
    error = score(direct.temporal[:, [4, 1, 6, 7]], oracle[:, [4, 1, 6, 7]], "typed fold")
    assert error["finite"] and error["max_rel"] <= (6e-3 if dtype == torch.bfloat16 else 5e-6), error
    normalized_conv = direct.conv[0].transpose(-1, -2) if width_dim else direct.conv[0]
    assert torch.equal(normalized_conv, expected_conv), "independent source conv rollback"
    assert torch.equal(direct.temporal[:, [0, 2, 3, 5]], initial[:, [0, 2, 3, 5]]), "spare state"
    expanded = copy.copy(direct)
    expanded.temporal = initial.float().clone()
    expanded.conv = [t.clone() for t in direct.conv]
    commit_kda_replayssm_after_verify(spec_state=expanded, **kwargs)
    torch.cuda.synchronize()
    if dtype == torch.bfloat16:
        assert torch.equal(direct.temporal, expanded.temporal.bfloat16()), "snapshot rounding polluted FP32 chain"
    else:
        assert torch.equal(direct.temporal, expanded.temporal), "state addressing changed recurrence"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    ci["state_batch_indices"].copy_(torch.tensor([1, 4, -1, 2], device="cuda"))
    ci["ring_indices"].copy_(torch.tensor([0, 2, -1, -1], device="cuda"))
    ci["src_indices_raw"].copy_(torch.tensor([3, 5, -1, 1], device="cuda"))
    ci["accept_lens"].copy_(torch.tensor([steps, 1, 0, 0], device="cuda"))
    ci["last_correct_step_indices"].copy_(torch.tensor([steps - 1, 0, -1, -1], device="cuda"))
    tracks.copy_(torch.tensor([7, 6, -1, -1], device="cuda"))
    track_steps.copy_(torch.tensor([(steps - 1) // 2, 0, -1, -1], device="cuda"))
    direct.temporal.copy_(initial)
    normalized_conv.copy_(initial_conv)
    commit_kda_replayssm_after_verify(spec_state=direct, **kwargs)
    eager_state, eager_conv = direct.temporal.clone(), normalized_conv.clone()
    direct.temporal.copy_(initial)
    normalized_conv.copy_(initial_conv)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(direct.temporal, eager_state), "graph stale fold indices"
    assert torch.equal(normalized_conv, eager_conv), "graph stale source indices"
    assert torch.equal(source, source_before), "overlapping source was mutated"
    for storage, mask, before in guarded:
        assert torch.equal(storage[~mask], before[~mask]), "wrote a layout hole"
    print(f"PASS fold dtype={dtype} layout={layout} steps={steps} inner={inner} rows={ring_rows} layers={layers}")


def run_bf16_fast_paths_case():
    """Verify BF16 3-group conv scatter, single-step rollback, and DK=64 fast paths."""
    # 1. H=64, 2 layers, ring_len=6, 3 separate conv groups (dim_width and width_dim), CUDA Graph + overlap fallback.
    for conv_layout in ("dim_width", "width_dim"):
        cfg = Cfg(bs=4, pool=8, ring_pool=8, scratch_pool=8, heads=64,
                  num_spec=5, ring_len=6, layers=2, checkpoint_dtype=torch.bfloat16)
        ci = build_commit_inputs(cfg)
        ci["temporal"], _, _ = layout_copy(ci["temporal"], "pitched")
        ci["state_batch_indices"] = torch.tensor([3, 1, -1, 5], device="cuda", dtype=torch.int32)
        ci["accept_lens"] = torch.tensor([4, 1, 0, 6], device="cuda", dtype=torch.int32)
        ci["last_correct_step_indices"] = torch.tensor([3, 0, -1, 5], device="cuda", dtype=torch.int64)
        ch = 64 * 128
        if conv_layout == "width_dim":
            conv = [torch.randn((2, 8, 3, ch), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
            icw = [torch.randn((2, 8, 6, 3, ch), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        else:
            conv = [torch.randn((2, 8, ch, 3), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
            icw = [torch.randn((2, 8, 6, ch, 3), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        ci["conv"] = conv
        ci["intermediate_conv_window"] = icw
        init_h = ci["temporal"].clone()
        init_c = [t.clone() for t in conv]
        st = SpecState.from_commit_inputs(ci)
        kwargs = dict(state_batch_indices=ci["state_batch_indices"],
                      accept_lens=ci["accept_lens"],
                      last_correct_step_indices=ci["last_correct_step_indices"],
                      null_block_id=-1, conv_state_layout=conv_layout)
        commit_kda_replayssm_after_verify(spec_state=st, **kwargs)
        fp32_st = copy.copy(st)
        fp32_st.temporal = init_h.float().clone()
        fp32_st.conv = [t.clone() for t in init_c]
        commit_kda_replayssm_after_verify(spec_state=fp32_st, **kwargs)
        torch.cuda.synchronize()
        assert torch.equal(st.temporal, fp32_st.temporal.bfloat16()), f"BF16 3-conv {conv_layout} mismatch"
        for a, b in zip(st.conv, fp32_st.conv):
            assert torch.equal(a, b), f"BF16 3-conv {conv_layout} conv mismatch"
        eager_h = st.temporal.clone()
        eager_c = [t.clone() for t in st.conv]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            commit_kda_replayssm_after_verify(spec_state=st, **kwargs)
        st.temporal.copy_(init_h)
        for t, it in zip(st.conv, init_c):
            t.copy_(it)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(st.temporal, eager_h), f"BF16 3-conv {conv_layout} graph state mismatch"
        for a, b in zip(st.conv, eager_c):
            assert torch.equal(a, b), f"BF16 3-conv {conv_layout} graph conv mismatch"
        # Overlap fallback: conv[1] aliases conv[0]'s storage.
        ov_st = copy.copy(st)
        ov_st.temporal = init_h.clone()
        ov_c = [init_c[0].clone(), None, init_c[2].clone()]
        ov_c[1] = ov_c[0]
        ov_st.conv = ov_c
        commit_kda_replayssm_after_verify(spec_state=ov_st, **kwargs)
        torch.cuda.synchronize()
        assert torch.equal(ov_st.temporal, eager_h), "BF16 overlap fallback state mismatch"
        print(f"PASS BF16 H=64 3-group conv scatter layout={conv_layout} graph+overlap")

    # 2. H=64, 1 layer, ring_len=1, BF16 single-layer rollback (TiledRollback ROWS=4 BV=64 U4).
    cfg = Cfg(bs=4, pool=8, ring_pool=8, scratch_pool=8, heads=64,
              num_spec=0, ring_len=1, layers=1, checkpoint_dtype=torch.bfloat16)
    ci = build_commit_inputs(cfg)
    ci["temporal"], _, _ = layout_copy(ci["temporal"], "pitched")
    ci["state_batch_indices"] = torch.tensor([3, 1, -1, 5], device="cuda", dtype=torch.int32)
    ci["accept_lens"] = torch.tensor([1, 0, 1, 1], device="cuda", dtype=torch.int32)
    ci["last_correct_step_indices"] = torch.tensor([0, -1, -1, 0], device="cuda", dtype=torch.int64)
    init_h = ci["temporal"].clone()
    init_c = [ci["conv"][0].clone()]
    st = SpecState.from_commit_inputs(ci)
    kwargs = dict(state_batch_indices=ci["state_batch_indices"],
                  accept_lens=ci["accept_lens"],
                  last_correct_step_indices=ci["last_correct_step_indices"],
                  null_block_id=-1)
    commit_kda_replayssm_after_verify(spec_state=st, **kwargs)
    fp32_st = copy.copy(st)
    fp32_st.temporal = init_h.float().clone()
    fp32_st.conv = [t.clone() for t in init_c]
    commit_kda_replayssm_after_verify(spec_state=fp32_st, **kwargs)
    torch.cuda.synchronize()
    assert torch.equal(st.temporal, fp32_st.temporal.bfloat16()), "BF16 H=64 L=1 rollback mismatch"
    assert torch.equal(st.conv[0], fp32_st.conv[0]), "BF16 H=64 L=1 rollback conv mismatch"
    eager_h, eager_c = st.temporal.clone(), st.conv[0].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit_kda_replayssm_after_verify(spec_state=st, **kwargs)
    st.temporal.copy_(init_h)
    st.conv[0].copy_(init_c[0])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(st.temporal, eager_h), "BF16 H=64 L=1 rollback graph state mismatch"
    assert torch.equal(st.conv[0], eager_c), "BF16 H=64 L=1 rollback graph conv mismatch"
    print("PASS BF16 H=64 L=1 single-layer rollback + graph")

    # 3. DK=64, DV=128 BF16 fast fold (with and without tracking) and single-layer rollback.
    for layers, track in ((2, False), (2, True), (1, False)):
        cfg = Cfg(bs=8, pool=16, ring_pool=16, scratch_pool=16, heads=32, key_dim=64,
                  num_spec=5, ring_len=6, layers=layers, checkpoint_dtype=torch.bfloat16)
        ci = build_commit_inputs(cfg)
        ci["state_batch_indices"] = torch.arange(8, device="cuda", dtype=torch.int32)
        ci["accept_lens"] = torch.tensor([0, 1, 2, 3, 4, 5, 6, 4], device="cuda", dtype=torch.int32)
        ci["last_correct_step_indices"] = (ci["accept_lens"] - 1).to(torch.int64)
        init_h = ci["temporal"].clone()
        init_c = [ci["conv"][0].clone()]
        st = SpecState.from_commit_inputs(ci)
        kwargs = dict(state_batch_indices=ci["state_batch_indices"],
                      accept_lens=ci["accept_lens"],
                      last_correct_step_indices=ci["last_correct_step_indices"],
                      null_block_id=-1)
        if track:
            kwargs["mamba_track_indices"] = torch.arange(8, 16, device="cuda", dtype=torch.int32)
            kwargs["mamba_steps_to_track"] = torch.tensor([-1, 0, 0, 1, 2, 1, 3, 0], device="cuda", dtype=torch.int32)
        commit_kda_replayssm_after_verify(spec_state=st, **kwargs)
        fp32_st = copy.copy(st)
        fp32_st.temporal = init_h.float().clone()
        fp32_st.conv = [t.clone() for t in init_c]
        commit_kda_replayssm_after_verify(spec_state=fp32_st, **kwargs)
        torch.cuda.synchronize()
        assert torch.equal(st.temporal, fp32_st.temporal.bfloat16()), f"BF16 DK64 L={layers} track={track} mismatch"
        assert torch.equal(st.conv[0], fp32_st.conv[0]), f"BF16 DK64 L={layers} track={track} conv mismatch"
        print(f"PASS BF16 DK=64 DV=128 fold layers={layers} track={track}")


def main():
    for heads in (6, 48, 96):
        run_joint_rollback_case(heads)
    run_joint_rollback_case(8, padded_requests=15)
    run_joint_rollback_case(8, padded_requests=126)
    run_bf16_fast_paths_case()
    for dtype in (torch.float32, torch.bfloat16):
        for layout in ("pitched", "envelope", "unaligned"):
            run_mapped_case(dtype, layout)
        run_mapped_case(dtype, inner=True, ring_rows=10, width_dim=True,
                        index_dtype=torch.int32, grouped=True)
        run_mapped_case(dtype, layers=69, steps=1)
    for index_dtype in (torch.int32, torch.int64):
        for stride in (1, 3):
            run_no_tracking_case(index_dtype, stride)
    for ring_len in range(1, 33):
        for index_dtype in (torch.int32, torch.int64):
            run_ring_case(ring_len, index_dtype)
    for dtype in (torch.bfloat16, torch.float32):
        for width in range(1, 5):
            for index_dtype in (torch.int32, torch.int64):
                run_conv_case(dtype, width, index_dtype)
    for heads, steps in ((8, 6), (12, 8)):
        ci = build_commit_inputs(Cfg(bs=4, pool=8, heads=heads, num_spec=steps - 1, layers=2))
        original = SpecState.from_commit_inputs(ci)
        direct = copy.deepcopy(original)
        direct.conv = [t.transpose(-1, -2).contiguous() for t in direct.conv]
        direct.intermediate_conv_window = [
            t.transpose(-1, -2).contiguous() for t in direct.intermediate_conv_window
        ]
        kwargs = dict(
            state_batch_indices=torch.tensor([2, 1, 3, -1], device="cuda", dtype=torch.int32),
            accept_lens=torch.tensor([1, steps, steps // 2, 0], device="cuda", dtype=torch.int32),
            last_correct_step_indices=torch.tensor([0, steps - 1, steps // 2 - 1, -1], device="cuda", dtype=torch.int32),
            mamba_track_indices=torch.tensor([5, -1, 6, -1], device="cuda", dtype=torch.int32),
            mamba_steps_to_track=torch.tensor([0, -1, 0, -1], device="cuda", dtype=torch.int32),
        )
        initial = copy.deepcopy(direct)
        commit_kda_replayssm_after_verify(spec_state=original, **kwargs)
        commit_kda_replayssm_after_verify(spec_state=direct, conv_state_layout="width_dim", **kwargs)
        torch.testing.assert_close(direct.temporal, original.temporal, rtol=0, atol=0)
        torch.testing.assert_close(direct.conv[0].transpose(-1, -2), original.conv[0], rtol=0, atol=0)
        torch.testing.assert_close(direct.temporal[:, [0, 4, 7]], initial.temporal[:, [0, 4, 7]], rtol=0, atol=0)
        torch.testing.assert_close(direct.conv[0][:, [0, 4, 7]], initial.conv[0][:, [0, 4, 7]], rtol=0, atol=0)
        expected = copy.deepcopy(direct)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            commit_kda_replayssm_after_verify(spec_state=direct, conv_state_layout="width_dim", **kwargs)
        for _ in range(2):
            direct.temporal.copy_(initial.temporal)
            direct.conv[0].copy_(initial.conv[0])
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(direct.temporal, expected.temporal, rtol=0, atol=0)
            torch.testing.assert_close(direct.conv[0], expected.conv[0], rtol=0, atol=0)
        unaligned = copy.copy(initial)
        unaligned.temporal = torch.empty(
            initial.temporal.numel() + 1, device="cuda", dtype=torch.float32
        )[1:].view_as(initial.temporal)
        unaligned.temporal.copy_(initial.temporal)
        unaligned.conv = [t.clone() for t in initial.conv]
        commit_kda_replayssm_after_verify(
            spec_state=unaligned, conv_state_layout="width_dim", **kwargs)
        torch.cuda.synchronize()
        assert torch.equal(unaligned.temporal, expected.temporal), "unaligned typed state IO"
        assert torch.equal(unaligned.conv[0], expected.conv[0]), "unaligned conv rollback"
        print(f"PASS H={heads} T={steps}: exact fold/conv, padding, tracking, graph")
    run_large_case(512, 1)
    run_large_case(256, 2, grouped=True)
    run_large_case(512, 1, heads=9)
    print("RESULT: all PASS")


if __name__ == "__main__":
    main()
