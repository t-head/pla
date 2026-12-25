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

"""TC02 rectangular KDA verification against an independent FP32 recurrence."""

import pytest
import torch

from pla.decode.kda import fused_recurrent_kda

_TC02 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)


def _inputs(h, lengths, dtype, sglang=False, lower_bound=-5.0, *, device=None):
    if device is None:
        if not _TC02:
            pytest.skip("DK64 verification requires TC02")
        device = "cuda"
    torch.manual_seed(123)
    n, t, steps = len(lengths), sum(lengths), max(lengths)
    packed = torch.randn(1, t, h * 256, device=device, dtype=dtype)
    q, k, v = [x.view(1, t, h, -1) for x in packed.split([h * 64, h * 64, h * 128], -1)]
    # Both request metadata and recurrent state can be views into larger pages.
    ids = torch.full((n, steps + 3), -1, dtype=torch.int32, device=device)
    ids[:, :steps] = torch.randperm(n * steps, device=device).view(n, steps) + 1
    accepted = torch.arange(n, device=device, dtype=torch.int32) % steps + 1
    slots = ids[:, :steps]
    if sglang:
        slots = torch.arange(n, device=device, dtype=torch.int32)
        accepted = None
    storage = torch.randn(n * steps + 2, h * 8192 + 16, device=device)
    pool = storage[:, :-16].view(-1, h, 128, 64)
    out = torch.empty(1, t, h + 1, 128, device=device, dtype=dtype)[:, :, :h]
    args = dict(
        q=q, k=k, v=v, raw_g=torch.randn_like(q),
        raw_beta=torch.randn(1, t, h + 64, device=device, dtype=dtype)[:, :, 64:],
        A_log=torch.randn(h, device=device),
        dt_bias=torch.randn(h, 64, device=device) - 3,
        lower_bound=lower_bound, initial_state=pool,
        cu_seqlens=torch.tensor([0, *lengths], device=device).cumsum(0),
        ssm_state_indices=slots, num_accepted_tokens=accepted, out=out,
        is_sglang=sglang,
    )
    return args, storage


def _reference(a):
    q, k, v, g, beta, log_a, bias = [
        a[name].cpu().float() for name in ("q", "k", "v", "raw_g", "raw_beta", "A_log", "dt_bias")
    ]
    q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * 0.125
    k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    alpha = log_a.exp()[:, None]
    if a["lower_bound"] is None:
        decay = (-alpha * torch.nn.functional.softplus(g + bias)).exp()
    else:
        decay = (a["lower_bound"] * (alpha * (g + bias)).sigmoid()).exp()
    offsets = a["cu_seqlens"].tolist()
    slots = a["ssm_state_indices"].cpu()
    accepted = a["num_accepted_tokens"]
    accepted = accepted.tolist() if accepted is not None else [1] * len(slots)
    state = a["initial_state"].cpu().clone()
    out = torch.zeros_like(v)
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        ids = slots[i].flatten()
        slot = ids[max(accepted[i] - 1, 0)]
        if slot < (0 if a["is_sglang"] else 1):
            continue
        s = state[slot].clone()
        for j in range(start, end):
            s *= decay[0, j, :, None, :]
            residual = v[0, j] - (s * k[0, j, :, None, :]).sum(-1)
            residual *= beta[0, j].sigmoid()[:, None]
            s += residual[..., None] * k[0, j, :, None, :]
            out[0, j] = (s * q[0, j, :, None, :]).sum(-1)
            if slots.ndim == 2 and ids[j - start] > 0:
                state[ids[j - start]] = s
        if slots.ndim == 1:
            state[slot] = s
    return out, state


def _check(args, storage, replay=None):
    gaps = storage[:, -16:].clone()
    expected_out, expected_state = _reference(args)
    if replay is None:
        out, pool = fused_recurrent_kda(**args)
        assert out is args["out"] and pool is args["initial_state"]
    else:
        replay()
    torch.testing.assert_close(args["out"].cpu().float(), expected_out, rtol=0.005, atol=2e-5)
    torch.testing.assert_close(args["initial_state"].cpu(), expected_state, rtol=1e-4, atol=2e-5)
    assert torch.equal(gaps, storage[:, -16:])


@pytest.mark.parametrize("h,steps", [(32, 4), (16, 5), (8, 8), (4, 17), (4, 32)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dk64_verify(h, steps, dtype):
    args, storage = _inputs(h, [steps, 2, 0, 1, 3], dtype)
    args["ssm_state_indices"][3].zero_()
    args["ssm_state_indices"][0, 1] = 0
    args["num_accepted_tokens"][1] = steps
    _check(args, storage)


@pytest.mark.parametrize("bound", [-5., None])
def test_dk64_last_state_only(bound):
    args, storage = _inputs(4, [7, 0, 1], torch.bfloat16, sglang=True, lower_bound=bound)
    args["ssm_state_indices"][-1] = -1
    _check(args, storage)


@pytest.mark.parametrize("heads", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bound", [-5.0, None])
def test_dk64_verify4(heads, dtype, bound):
    args, storage = _inputs(heads, [4] * 4, dtype, lower_bound=bound)
    # Each request starts from a different accepted position in its four slots.
    _check(args, storage)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_recurrent_kda(**args)
    slots = args["ssm_state_indices"]
    slots.copy_(slots.flip(0))
    accepted = args["num_accepted_tokens"]
    accepted.copy_(accepted.roll(1))
    _check(args, storage, graph.replay)

    # Replay short requests with the same four-column slot table.
    args["cu_seqlens"].copy_(torch.tensor([0, 4, 5, 7, 10], device="cuda"))
    args["out"].zero_()
    _check(args, storage, graph.replay)


@pytest.mark.parametrize("sanity", ["0", "1"])
@pytest.mark.parametrize("slot_rows,accept_rows", [(4, 4), (3, 4), (4, 3)])
def test_dk64_padded_request_metadata(monkeypatch, sanity, slot_rows, accept_rows):
    monkeypatch.setenv("PLA_SANITY_CHECK", sanity)
    args, storage = _inputs(64, [4] * 4, torch.bfloat16)
    # Only three requests are active in a graph with capacity for four.
    args["cu_seqlens"] = args["cu_seqlens"][:4]
    slots = args["ssm_state_indices"][:slot_rows]
    accepted = args["num_accepted_tokens"][:accept_rows]
    args["out"].zero_()
    args["ssm_state_indices"] = slots
    args["num_accepted_tokens"] = accepted
    _check(args, storage)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_recurrent_kda(**args)
    slots[:3].copy_(slots[:3].flip(0))
    accepted[:3].copy_(accepted[:3].roll(1))
    _check(args, storage, graph.replay)


@pytest.mark.parametrize("field", ["ssm_state_indices", "num_accepted_tokens"])
def test_dk64_short_request_metadata(monkeypatch, field):
    monkeypatch.setenv("PLA_SANITY_CHECK", "0")
    args, storage = _inputs(64, [4] * 3, torch.bfloat16)
    args[field] = args[field][:2]
    before = storage.clone()
    with pytest.raises(RuntimeError, match="state slot layout|num_accepted_tokens"):
        fused_recurrent_kda(**args)
    assert torch.equal(storage, before)


def test_dk64_graph_replay():
    args, storage = _inputs(4, [4, 1, 3], torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_recurrent_kda(**args)
    _check(args, storage, graph.replay)
    slots = args["ssm_state_indices"]
    slots.copy_(slots.flip(0))
    args["cu_seqlens"].copy_(torch.tensor([0, 2, 4, 8], device="cuda"))
    args["num_accepted_tokens"].fill_(4)
    _check(args, storage, graph.replay)


def test_dk64_unsupported_device():
    device = "cuda" if torch.cuda.is_available() and not _TC02 else "cpu"
    args, storage = _inputs(4, [4], torch.bfloat16, device=device)
    before = storage.clone()
    with pytest.raises(NotImplementedError, match="requires TC02"):
        fused_recurrent_kda(**args)
    assert torch.equal(storage, before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dk64_rejects_non_fp32_dt_bias(dtype):
    args, storage = _inputs(4, [4], torch.bfloat16, device="cuda" if _TC02 else "cpu")
    args["dt_bias"] = args["dt_bias"].to(dtype)
    before = storage.clone()
    with pytest.raises(ValueError, match="dt_bias must be float32"):
        fused_recurrent_kda(**args)
    assert torch.equal(storage, before)


def test_dk64_invalid_layout():
    args, _ = _inputs(4, [4], torch.bfloat16)
    with pytest.raises(RuntimeError, match="state"):
        fused_recurrent_kda(**{**args, "initial_state": args["initial_state"].transpose(-1, -2)})
    with pytest.raises(RuntimeError, match="storage"):
        fused_recurrent_kda(**{**args, "out": args["v"]})


@pytest.mark.parametrize("sanity", ["0", "1"])
@pytest.mark.parametrize("field", ["out", "q"])
def test_dk64_dlpack_state_overlap(monkeypatch, sanity, field):
    monkeypatch.setenv("PLA_SANITY_CHECK", sanity)
    args, storage = _inputs(64, [4], torch.bfloat16)
    # Wrap the tail of a padded state pool in independent DLPack storage.
    view = args["initial_state"][-1].view(torch.bfloat16).flatten()
    t = args[field]
    alias = view[-t.numel():].view(t.shape)
    args[field] = torch.utils.dlpack.from_dlpack(alias)
    before = storage.clone()
    with pytest.raises(RuntimeError, match="storage"):
        fused_recurrent_kda(**args)
    assert torch.equal(storage, before)


def test_dk64_dlpack_strided_output():
    args, storage = _inputs(64, [4], torch.bfloat16)
    # V and output alternate rows. Only the shifted output overlaps a V row.
    buf = torch.empty(1, 4, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
    v = buf[:, :, 0]
    v.copy_(args["v"])
    args["v"] = v
    args["out"] = torch.utils.dlpack.from_dlpack(buf[:, :, 1])
    _check(args, storage)
    shifted = buf.flatten()[v.numel() - 1:2 * v.numel() - 1].view_as(v)
    args["out"] = torch.utils.dlpack.from_dlpack(shifted)
    before = storage.clone()
    with pytest.raises(RuntimeError, match="storage"):
        fused_recurrent_kda(**args)
    assert torch.equal(storage, before)


@pytest.mark.parametrize("heads,steps", [(64, 4), (8, 4), (4, 7)])
@pytest.mark.parametrize("sanity", ["0", "1"])
def test_dk64_invalid_destination_replay(monkeypatch, heads, steps, sanity):
    monkeypatch.setenv("PLA_SANITY_CHECK", sanity)
    args, storage = _inputs(heads, [steps, steps], torch.bfloat16)
    slots = args["ssm_state_indices"].long()
    args["ssm_state_indices"] = slots
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_recurrent_kda(**args)

    # The first request reads column zero. A bad later destination must
    # invalidate it before any write, even across a four-token tile boundary.
    masked = slots.clone()
    masked[0].zero_()
    for column, bad in [(1, len(storage)), (steps - 1, 2**32 + 1)]:
        saved = slots[0, column].clone()
        slots[0, column] = bad
        before = storage.clone()
        args["out"].fill_(float("nan"))
        # The reference skips request zero. Replay reads the captured table.
        _check({**args, "ssm_state_indices": masked}, storage, graph.replay)
        assert torch.equal(storage[0], before[0])
        slots[0, column] = saved
        assert torch.equal(storage[slots[0]], before[slots[0]])

    # Nonpositive write IDs skip individual stores. A later valid step commits.
    slots[0, 1] = 0
    slots[0, 2] = -1
    _check(args, storage, graph.replay)

    # A short request must ignore unused columns in its graph-capacity table.
    args["cu_seqlens"].copy_(torch.tensor([0, 1, 1 + steps], device="cuda"))
    slots[0, -1] = len(storage)
    args["out"].zero_()
    _check(args, storage, graph.replay)


def test_dk64_sanity_checks_only_active_columns(monkeypatch):
    monkeypatch.setenv("PLA_SANITY_CHECK", "1")
    args, storage = _inputs(64, [4, 1], torch.bfloat16)
    slots = args["ssm_state_indices"].long()
    args["ssm_state_indices"] = slots
    slots[1, 2:] = 2**32 + 1
    _check(args, storage)

    slots[0, -1] = 2**32 + 1
    with pytest.raises(RuntimeError, match="written state slot exceeds pool capacity"):
        fused_recurrent_kda(**args)


def test_dk64_sanity_slot_ownership(monkeypatch):
    monkeypatch.setenv("PLA_SANITY_CHECK", "1")
    args, _ = _inputs(4, [4, 4], torch.bfloat16)
    slots = args["ssm_state_indices"]
    slots[1, 1] = slots[0, 0]
    with pytest.raises(RuntimeError, match="alias"):
        fused_recurrent_kda(**args)


def test_dk64_weak_decay_and_mixed_signs():
    args, storage = _inputs(4, [32, 17], torch.bfloat16)
    args["A_log"].zero_()
    args["dt_bias"].zero_()
    args["raw_g"].fill_(-12)
    args["raw_beta"].fill_(1)
    args["k"][:, 1::2].copy_(args["k"][:, :-1:2])
    args["v"][:, 1::2].copy_(-args["v"][:, :-1:2])
    _check(args, storage)


def test_dk64_replay_guards_slot_bounds(monkeypatch):
    monkeypatch.setenv("PLA_SANITY_CHECK", "0")
    args, storage = _inputs(4, [4], torch.bfloat16)
    slots = args["ssm_state_indices"].long()
    args["ssm_state_indices"] = slots
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_recurrent_kda(**args)
    before = storage.clone()
    valid = slots[0, 0].clone()
    for bad in (0, -1, len(storage), 2**32 + 1):
        slots[0, 0] = bad
        args["out"].fill_(float("nan"))
        graph.replay()
        assert torch.count_nonzero(args["out"]).item() == 0
        assert torch.equal(before, storage)
    slots[0, 0] = valid
    args["num_accepted_tokens"].fill_(slots.size(1) + 1)
    args["out"].fill_(float("nan"))
    graph.replay()
    assert torch.count_nonzero(args["out"]).item() == 0
    assert torch.equal(before, storage)
