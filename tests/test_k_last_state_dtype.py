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

"""k-last native state dtype regression: FP32/BF16 storage, FP32 recurrence.

Run: python -m pytest tests/test_k_last_state_dtype.py -q
Requires a built pla.decode; skipped without a device, and no other PLA kernel is used as the numerical reference.
"""

import pytest

from test_sanity_check import inputs, launch
from test_sanity_check import native as native  # Re-export the pytest fixture.
import torch
import torch.nn.functional as F

from pla.decode import (
    fused_sigmoid_gating_delta_rule_forward_k_last as forward,
    fused_sigmoid_gating_delta_rule_forward_k_last_packed as packed_forward,
)
from pla.decode.private import (
    fused_sigmoid_gating_delta_rule_forward_k_last_tunable,
    fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/PPU")


def make_case(state_dtype, activation_dtype, is_kda, mode, *,
              H=4, HV=8, B=3, T=None, seed=2026, padded=True):
    torch.manual_seed(seed)
    device = "cuda"
    D = 128
    T = 1 if mode == "decode" else (4 if T is None else T)
    lengths = [T] * B
    if mode == "ragged":
        assert B == 3
        lengths = [T, T // 2, 0]
    nt = sum(lengths)

    def rand(*shape, dtype=activation_dtype):
        return torch.randn(*shape, device=device, dtype=dtype)

    # Page stride with gaps; slot 0 is valid, slot -1 is SGLang padding.
    slots = max(7, B + 2)
    backing = rand(slots, HV * D * D + 256, dtype=state_dtype) * 0.1
    state = backing[:, : HV * D * D].view(slots, HV, D, D)
    state_ids = [3, 0, -1] if padded and B == 3 else list(range(B))
    cache_ids = [2, 0, 1] if padded and B == 3 else list(reversed(range(B)))
    cache = None if mode == "decode" else torch.full(
        (max(4, B + 1), T + 3, HV, D, D), -7.0, dtype=state_dtype, device=device)
    parents = None
    if mode == "tree":
        parents = torch.tensor([[max(0, t - 2) for t in range(T)]] * B,
                               dtype=torch.int32, device=device)
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()),
                      device=device, dtype=torch.int32)
    args = dict(
        A_log=rand(HV, dtype=torch.float32),
        a=rand(1, nt, HV, D) if is_kda else rand(1, nt, HV),
        dt_bias=rand(HV, D, dtype=torch.float32 if T > 1 else activation_dtype)
        if is_kda else rand(HV),
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=rand(1, nt, H, D), k=rand(1, nt, H, D), v=rand(1, nt, HV, D),
        b=rand(1, nt, HV),
        initial_state_source=state,
        initial_state_indices=torch.tensor(state_ids, device=device, dtype=torch.int32),
        scale=D ** -0.5,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        is_kda=is_kda,
        disable_state_update=mode not in ("decode", "writeback"),
        intermediate_states_buffer=None if mode == "decode" else cache,
        intermediate_state_indices=None if mode == "decode" else torch.tensor(cache_ids, device=device, dtype=torch.int32),
        cache_steps_or_num_accept=None if mode == "decode" else T,
        retrieve_parent_token=parents,
    )
    return args, backing, lengths, state_ids, cache_ids


def reference(args, lengths, state_ids, cache_ids, *, dtype=torch.float32, device=None):
    """Recur in the [V,K] layout; the rounded BF16 snapshot is read only when a branch reloads."""
    if device is not None:
        args = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                for name, value in args.items()}
    q, k, v = (args[n][0].to(dtype=dtype) for n in ("q", "k", "v"))
    if args["use_qk_l2norm_in_kernel"]:
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q *= args["scale"]
    HV = v.shape[1]
    q, k = (x.repeat_interleave(HV // x.shape[1], dim=1) for x in (q, k))
    state = args["initial_state_source"].clone()
    cache = args["intermediate_states_buffer"]
    cache = None if cache is None else cache.clone()
    gate_x = args["a"][0].to(dtype=dtype) + args["dt_bias"].to(dtype=dtype)
    exp_A = args["A_log"].to(dtype=dtype).exp()
    if args["is_kda"]:
        exp_A = exp_A[:, None]
    if args.get("lower_bound") is not None:
        decay = (args["lower_bound"] * torch.sigmoid(exp_A * gate_x)).exp()
    else:
        decay = (-exp_A * F.softplus(gate_x)).exp()
    if not args["is_kda"]:
        decay = decay[..., None]
    beta = args["b"][0].to(dtype=dtype).sigmoid()
    out = torch.zeros_like(v)
    parents = args["retrieve_parent_token"]
    bos = 0
    for n, length in enumerate(lengths):
        slot = state_ids[n]
        if slot < 0 or (not args.get("is_sglang", True) and slot == 0) or length == 0:
            bos += length
            continue
        h = state[slot].to(dtype=dtype)
        for t in range(length):
            if parents is not None and t > 0:
                parent = int(parents[n, t])
                if parent >= 0 and parent != t - 1:
                    h = cache[cache_ids[n], parent].to(dtype=dtype)
            i = bos + t
            h = h * decay[i, :, None, :]
            delta = (v[i] - (h * k[i, :, None, :]).sum(-1)) * beta[i, :, None]
            h = h + delta[..., None] * k[i, :, None, :]
            out[i] = (h * q[i, :, None, :]).sum(-1)
            # A separate cache is the SGLang contract; vLLM only writes snapshots into the main pool's 2-D slot table.
            if cache is not None and args.get("is_sglang", True) and cache_ids[n] >= 0:
                cache[cache_ids[n], t] = h
        if not args["disable_state_update"]:
            state[slot] = h
        bos += length
    return out[None].to(args["v"].dtype), state, cache


@pytest.mark.parametrize("batch,heads,value_heads,padded_inputs", [
    (1, 2, 4, False), (8, 4, 12, False),
    (16, 2, 4, False), (64, 2, 6, False), (32, 16, 32, False),
    (32, 16, 48, False), (32, 16, 128, False),
    (96, 4, 12, False), (129, 2, 4, False),
    (3, 2, 4, True), (15, 2, 6, True),
    (17, 2, 6, True),  # 408 gates leave the last warp partially active.
    (32, 4, 8, True), (64, 2, 4, True), (64, 16, 32, True),
    (65, 2, 6, True), (128, 2, 4, True), (257, 2, 4, True),
])
@torch.inference_mode()
def test_gdn_verify_four_replay(monkeypatch, batch, heads, value_heads, padded_inputs):
    if padded_inputs:
        monkeypatch.setenv("PLA_SANITY_CHECK", "1")
        props = torch.cuda.get_device_properties("cuda")
        if (props.major, props.minor, props.multi_processor_count) != (8, 9, 39):
            pytest.skip("padded token strides require the M890P GDN verify kernel")
    # The physical checkpoint pitch is seven, while the runtime chain is four.
    args, _, lengths, slots, scratch = make_case(
        torch.float32, torch.bfloat16, False, "verify", H=heads, HV=value_heads, B=batch,
    )
    if padded_inputs:
        # Offset the first BF16 element and use a non-dense token pitch.
        for name in ("q", "k", "v", "a", "b"):
            x = args[name]
            args[name] = F.pad(x.flatten(2), (1, 2))[..., 1:-2].view_as(x)
    pool = args["initial_state_source"] = args["initial_state_source"].contiguous()
    args["out"] = torch.empty_like(args["v"], memory_format=torch.contiguous_format)
    initial = pool.clone()
    cache = args["intermediate_states_buffer"]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(**args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = forward(**args)
        # Read every step in the next graph node, before any host synchronization.
        snapshot = cache[:, :4, :, 0, :].clone()

    for turn in range(2):
        if turn:
            lengths = [i % 5 for i in range(batch)]
            lengths[-1] = 4
            cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32)
            args["cu_seqlens"].copy_(cu.cumsum(0))
            slots = slots[1:] + [-1]
            scratch = [-1] + scratch[:-1]
            if batch >= 4:
                slots[2] = slots[1]  # Read-only prefixes may be shared.
                scratch[0] = scratch[2]  # An empty request owns no checkpoints.
                scratch[3] = -1
            args["initial_state_indices"].copy_(torch.tensor(slots, device="cuda", dtype=torch.int32))
            args["intermediate_state_indices"].copy_(torch.tensor(scratch, device="cuda", dtype=torch.int32))
            args["v"].normal_()
            args["a"].normal_()
            args["b"].normal_()
        cache.fill_(-7)
        out.fill_(-7)
        expected, _, checkpoints = reference(args, lengths, slots, scratch)
        graph.replay()
        active = sum(lengths)
        assert out.data_ptr() == args["out"].data_ptr()
        assert torch.all(out[:, active:] == -7)
        torch.testing.assert_close(out[:, :active], expected[:, :active], atol=1e-3, rtol=1e-2)
        torch.testing.assert_close(cache, checkpoints, atol=2e-3, rtol=8e-3)
        assert torch.equal(snapshot, cache[:, :4, :, 0, :])
        assert torch.equal(pool, initial)
        assert torch.all(cache[:, 4:] == -7)


@torch.inference_mode()
def test_gdn_verify_four_vector_fallback_alignment(monkeypatch):
    monkeypatch.setenv("PLA_SANITY_CHECK", "1")
    args, *_ = make_case(torch.float32, torch.bfloat16, False, "verify", H=2, HV=4)
    args["initial_state_source"] = args["initial_state_source"].contiguous()
    args["use_qk_l2norm_in_kernel"] = False
    q = args["q"]
    args["q"] = F.pad(q.flatten(2), (1, 2))[..., 1:-2].view_as(q)
    with pytest.raises(RuntimeError, match="16-byte alignment"):
        forward(**args)


@pytest.mark.parametrize("sanity", ["0", "1"])
@torch.inference_mode()
def test_gdn_verify_four_pool_sized_scratch_map(monkeypatch, sanity):
    monkeypatch.setenv("PLA_SANITY_CHECK", sanity)
    args, _, lengths, slots, scratch = make_case(
        torch.float32, torch.bfloat16, False, "verify", H=2, HV=16, B=3, padded=False,
    )
    args["initial_state_source"] = args["initial_state_source"].contiguous()
    # The unused pool entry deliberately duplicates an active writer.
    args["intermediate_state_indices"] = F.pad(
        args["intermediate_state_indices"], (0, 1), value=scratch[0],
    )
    expected, state, checkpoints = reference(args, lengths, slots, scratch)
    actual = forward(**args)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["intermediate_states_buffer"], checkpoints, atol=2e-3, rtol=8e-3)
    assert torch.equal(args["initial_state_source"], state)


@pytest.mark.parametrize("defect,reason", [
    ("live_alias", "must not overlap"),
    ("output_alias", "must be disjoint"),
    ("short_cache", "four steps"),
    ("short_indices", "one contiguous slot"),
    ("cpu_indices", "same device"),
    ("gate_stride", "flatten with one token stride"),
    ("head_stride", "one complete row"),
    ("offset_stride", "contiguous int32 sequence offsets"),
    ("scratch_table", "one contiguous slot"),
])
@torch.inference_mode()
def test_gdn_verify_four_rejects_unsafe_storage(monkeypatch, defect, reason):
    props = torch.cuda.get_device_properties("cuda")
    if (props.major, props.minor, props.multi_processor_count) != (8, 9, 39):
        pytest.skip("requires the M890P GDN verify kernel")
    monkeypatch.setenv("PLA_SANITY_CHECK", "0")
    args, _, _, _, _ = make_case(torch.float32, torch.bfloat16, False, "verify", H=2, HV=4, B=16)
    pool = args["initial_state_source"] = args["initial_state_source"].contiguous()
    cache = args["intermediate_states_buffer"]
    if defect == "live_alias":
        args["initial_state_source"] = cache.flatten(0, 1)[1:1 + len(pool)]
    elif defect == "output_alias":
        v = args["v"]
        args["out"] = cache.view(v.dtype).flatten()[:v.numel()].view_as(v)
    elif defect == "short_cache":
        args["intermediate_states_buffer"] = cache[:, :3].contiguous()
    elif defect == "short_indices":
        args["intermediate_state_indices"] = args["intermediate_state_indices"][:-1]
    elif defect == "cpu_indices":
        args["initial_state_indices"] = args["initial_state_indices"].cpu()
    elif defect == "head_stride":
        args["a"] = args["a"].repeat_interleave(2, dim=-1)[..., ::2]
    elif defect == "offset_stride":
        args["cu_seqlens"] = args["cu_seqlens"].repeat_interleave(2)[::2]
    elif defect == "scratch_table":
        args["intermediate_state_indices"] = args["intermediate_state_indices"][:, None]
    else:
        args["b"] = args["b"].view(8, 8, 4).transpose(0, 1)
    with pytest.raises(RuntimeError, match=reason):
        forward(**args)


@torch.inference_mode()
def test_gdn_verify_four_rejects_output_index_overflow(monkeypatch):
    props = torch.cuda.get_device_properties("cuda")
    if (props.major, props.minor, props.multi_processor_count) != (8, 9, 39):
        pytest.skip("requires the M890P GDN verify kernel")
    monkeypatch.setenv("PLA_SANITY_CHECK", "0")
    args, _, _, _, _ = make_case(torch.float32, torch.bfloat16, False, "verify", H=16, HV=128, B=1)
    args["initial_state_source"] = args["initial_state_source"].contiguous()
    # Expanded views model a 2**31-element output without allocating it.
    batch = 1 << 15
    for name in ("q", "k", "v", "a", "b"):
        args[name] = args[name][:, :1].expand(1, 4 * batch, *args[name].shape[2:])
    args["cu_seqlens"] = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * 4
    for name in ("initial_state_indices", "intermediate_state_indices"):
        args[name] = torch.full((batch,), -1, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="32-bit indexing limit"):
        forward(**args)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("mode", ["decode", "verify", "writeback", "tree", "ragged", "graph", "tunable"])
@pytest.mark.parametrize("H,HV", [(4, 8), (6, 6), (6, 18)])
def test_k_last_state_dtype(state_dtype, activation_dtype, is_kda, mode, H, HV):
    args, backing, lengths, state_ids, cache_ids = make_case(
        state_dtype, activation_dtype, is_kda, mode, H=H, HV=HV)
    expected_out, expected_state, expected_cache = reference(args, lengths, state_ids, cache_ids)
    backing_before = backing.clone()
    cache = args["intermediate_states_buffer"]
    state = args["initial_state_source"]
    state_ptr, cache_ptr = state.data_ptr(), cache.data_ptr() if cache is not None else None
    if mode == "tunable":
        out = fused_sigmoid_gating_delta_rule_forward_k_last_tunable(
            **args, **tunable_config())
    elif mode == "graph":
        forward(**args)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = forward(**args)
        for _ in range(3):
            cache.fill_(-7.0)
            graph.replay()
    else:
        out = forward(**args)
    torch.cuda.synchronize()
    assert state.data_ptr() == state_ptr
    assert state.dtype == state_dtype
    # BF16 last-bit rounding allows about 1 ULP, which still catches layout/dispatch/async pipeline errors.
    torch.testing.assert_close(out, expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(state, expected_state, atol=2e-3, rtol=8e-3)
    torch.testing.assert_close(backing[:, -256:], backing_before[:, -256:], atol=0, rtol=0)
    if args["disable_state_update"]:
        torch.testing.assert_close(backing, backing_before, atol=0, rtol=0)
    else:
        torch.testing.assert_close(backing[[1, 2, 4, 5, 6]], backing_before[[1, 2, 4, 5, 6]], atol=0, rtol=0)
    if cache is not None:
        assert cache.dtype == state_dtype and cache.data_ptr() == cache_ptr
        torch.testing.assert_close(cache, expected_cache, atol=2e-3, rtol=8e-3)
        untouched = expected_cache == -7.0
        assert torch.equal(cache[untouched], expected_cache[untouched])


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_kda_flat_state_source(state_dtype, mode):
    """Row dispatch preserves the documented flat pool with a padded slot pitch."""
    args, backing, lengths, state_ids, cache_ids = make_case(
        state_dtype, torch.bfloat16, True, mode, H=6, HV=6)
    expected_out, expected_state, expected_cache = reference(
        args, lengths, state_ids, cache_ids, dtype=torch.float64, device="cpu")
    state = args["initial_state_source"]
    before = backing.clone()
    args["initial_state_source"] = state.as_strided(
        (state.size(0), state.size(1) * state.size(2) * state.size(3)),
        (state.stride(0), 1))
    out = forward(**args)
    torch.testing.assert_close(out.cpu(), expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(state.cpu(), expected_state, atol=2e-3, rtol=8e-3)
    torch.testing.assert_close(backing[:, -256:], before[:, -256:], atol=0, rtol=0)
    if expected_cache is not None:
        torch.testing.assert_close(args["intermediate_states_buffer"].cpu(),
                                   expected_cache, atol=2e-3, rtol=8e-3)


@pytest.mark.parametrize("B,H", [(79, 8), (57, 19)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("packed_rows", [False, True])
def test_kda_decode_indexed_large_batch(B, H, state_dtype, norm, lower_bound, packed_rows):
    args, backing, lengths, _, cache_ids = make_case(
        state_dtype, torch.bfloat16, True, "decode", H=H, HV=H, B=B,
        seed=23023, padded=False)
    state_ids = list(reversed(range(B)))
    args["initial_state_indices"] = torch.tensor(state_ids, device="cuda", dtype=torch.int32)
    args["use_qk_l2norm_in_kernel"] = norm
    if lower_bound is not None:
        args["lower_bound"] = lower_bound
    if packed_rows:
        mixed = torch.cat([args[n] for n in ("q", "k", "v")], dim=2)
        args["q"], args["k"], args["v"] = mixed.split(H, dim=2)
    expected_out, expected_state, _ = reference(args, lengths, state_ids, cache_ids)
    before = backing.clone()
    out = torch.empty_like(args["v"])
    actual = forward(**args, out=out)
    torch.cuda.synchronize()
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["initial_state_source"], expected_state, atol=2e-3, rtol=8e-3)
    torch.testing.assert_close(backing[:, -256:], before[:, -256:], atol=0, rtol=0)


@pytest.mark.parametrize("state_dtype,cache_dtype,message", [
    (torch.float16, torch.float16, "state dtype must be"),
    (torch.float32, torch.bfloat16, "must have the same dtype"),
    (torch.bfloat16, torch.float32, "must have the same dtype"),
])
@pytest.mark.parametrize("tunable", [False, True])
def test_k_last_rejects_state_dtype(state_dtype, cache_dtype, message, tunable):
    args, _, _, _, _ = make_case(state_dtype, torch.bfloat16, False, "verify")
    args["intermediate_states_buffer"] = args["intermediate_states_buffer"].to(cache_dtype)
    with pytest.raises(RuntimeError, match=message):
        if tunable:
            fused_sigmoid_gating_delta_rule_forward_k_last_tunable(
                **args, bv=64, wn=8, sn=4, hv_per_cta=1)
        else:
            forward(**args)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("H,HV", [(4, 8), (6, 6), (12, 24)])
def test_k_last_kda_lower_bound(state_dtype, H, HV):
    args, _, lengths, state_ids, cache_ids = make_case(
        state_dtype, torch.bfloat16, True, "tree", H=H, HV=HV)
    args["lower_bound"] = -5.0
    expected_out, _, expected_cache = reference(args, lengths, state_ids, cache_ids)
    out = forward(**args)
    torch.testing.assert_close(out, expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["intermediate_states_buffer"], expected_cache, atol=2e-3, rtol=8e-3)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("H,HV", [(4, 8), (6, 6), (12, 24)])
def test_k_last_vllm_slot_table(state_dtype, H, HV):
    args, backing, lengths, _, _ = make_case(
        state_dtype, torch.bfloat16, False, "verify", H=H, HV=HV)
    # Keep only one request, so different requests do not conflict when writing state slots.
    for key in ("a", "b", "q", "k", "v"):
        args[key] = args[key][:, :4].contiguous()
    args["cu_seqlens"] = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    args["initial_state_indices"] = torch.tensor([3], device="cuda", dtype=torch.int32)
    expected_out, _, expected_cache = reference(args, [4], [3], [2])
    args["initial_state_indices"] = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int32)
    args["cache_steps_or_num_accept"] = torch.tensor([3], device="cuda", dtype=torch.int32)
    args["intermediate_states_buffer"] = None
    args["intermediate_state_indices"] = None
    args["is_sglang"] = False
    before = backing.clone()
    out = forward(**args)
    torch.testing.assert_close(out, expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["initial_state_source"][1:5], expected_cache[2, :4], atol=2e-3, rtol=8e-3)
    torch.testing.assert_close(backing[:, -256:], before[:, -256:], atol=0, rtol=0)
    torch.testing.assert_close(backing[[0, 5, 6]], before[[0, 5, 6]], atol=0, rtol=0)


def tunable_config():
    # Keep the existing pipeline-safe config of tc01 MTP.
    tc01 = torch.cuda.get_device_capability() == (8, 0)
    return dict(bv=16 if tc01 else 64, wn=4 if tc01 else 8, sn=4, hv_per_cta=1)


@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("mode", ["decode", "verify", "tree", "graph"])
@pytest.mark.parametrize("tunable", [False, True])
def test_k_last_writes_caller_out(is_kda, mode, tunable):
    case_mode = "verify" if mode == "graph" else mode
    args, _, lengths, state_ids, cache_ids = make_case(
        torch.float32, torch.bfloat16, is_kda, case_mode)
    expected_out, _, _ = reference(args, lengths, state_ids, cache_ids)
    call = fused_sigmoid_gating_delta_rule_forward_k_last_tunable if tunable else forward
    kwargs = dict(args, **tunable_config()) if tunable else args
    # Sentinel-filled storage catches any output row the kernel fails to write.
    out = torch.full_like(args["v"], 3.0)
    out_ptr = out.data_ptr()
    if mode == "graph":
        call(**kwargs, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = call(**kwargs, out=out)
        out.fill_(3.0)
        args["intermediate_states_buffer"].fill_(-7.0)
        graph.replay()
    else:
        result = call(**kwargs, out=out)
    torch.cuda.synchronize()
    assert result.data_ptr() == out_ptr
    torch.testing.assert_close(out, expected_out, atol=1e-3, rtol=1e-2)


@pytest.mark.parametrize("defect,message", [
    ("dtype", "out dtype must match v"),
    ("shape", "out shape must match v"),
    ("strided", "out must be contiguous"),
    ("cpu", "out must be on the same device as v"),
])
@pytest.mark.parametrize("tunable", [False, True])
def test_k_last_rejects_invalid_out(defect, message, tunable):
    args, _, _, _, _ = make_case(torch.float32, torch.bfloat16, False, "verify")
    v = args["v"]
    if defect == "dtype":
        out = torch.empty_like(v, dtype=torch.float16)
    elif defect == "shape":
        out = torch.empty_like(v[:, :-1])
    elif defect == "strided":
        out = torch.empty(*v.shape[:-1], 2 * v.shape[-1], dtype=v.dtype, device=v.device)[..., ::2]
    else:
        out = torch.empty_like(v, device="cpu")
    with pytest.raises(RuntimeError, match=message):
        if tunable:
            fused_sigmoid_gating_delta_rule_forward_k_last_tunable(
                **args, **tunable_config(), out=out)
        else:
            forward(**args, out=out)


def packed_args(args):
    nt = args["q"].shape[1]
    return dict(
        mixed_qkv=torch.cat([args[k].reshape(nt, -1) for k in ("q", "k", "v")], -1),
        a=args["a"].reshape(nt, -1), b=args["b"].reshape(nt, -1),
        A_log=args["A_log"], dt_bias=args["dt_bias"],
        softplus_beta=args["softplus_beta"], softplus_threshold=args["softplus_threshold"],
        scale=args["scale"], initial_state_source=args["initial_state_source"],
        initial_state_indices=args["initial_state_indices"], out=torch.empty_like(args["v"]),
        use_qk_l2norm_in_kernel=args["use_qk_l2norm_in_kernel"], cu_seqlens=args["cu_seqlens"],
        is_kda=args["is_kda"], is_sglang=args.get("is_sglang", True),
    )


@pytest.mark.parametrize("sanity_value", [None, "0"], ids=["unset", "zero"])
@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("is_kda", [False, True], ids=["gdn", "kda"])
@pytest.mark.parametrize("tunable", [False, True], ids=["default", "tunable"])
@pytest.mark.parametrize("parameter,mismatch", [
    (parameter, mismatch) for parameter in ("a", "b", "out") for mismatch in ("fp32", "other16")
] + [("dt_bias", "fp64"), ("dt_bias", "other16")])
def test_packed_rejects_mismatched_dtypes(
    native, monkeypatch, sanity_value, activation_dtype, is_kda, tunable, parameter, mismatch,
):
    if sanity_value is None:
        monkeypatch.delenv("PLA_SANITY_CHECK", raising=False)
    else:
        monkeypatch.setenv("PLA_SANITY_CHECK", sanity_value)
    args, backing, _, _, _ = make_case(
        torch.float32, activation_dtype, is_kda, "decode",
        H=16, HV=16 if is_kda else 48, B=1, padded=False,
    )
    kwargs = packed_args(args)
    kwargs["out"].fill_(3)
    bad_dtype = {"fp32": torch.float32, "fp64": torch.float64, "other16": (
        torch.bfloat16 if activation_dtype == torch.float16 else torch.float16)}[mismatch]
    kwargs[parameter] = kwargs[parameter].to(bad_dtype)
    call = fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable if tunable else packed_forward
    if tunable:
        kwargs.update(tunable_config())
    before = backing.clone()
    out_before = kwargs["out"].clone()
    with pytest.raises(RuntimeError, match=rf"{parameter} dtype must match mixed_qkv"):
        call(**kwargs)
    torch.cuda.synchronize()
    assert torch.equal(backing, before)
    assert torch.equal(kwargs["out"], out_before)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_packed_valid_dtypes_without_sanity(
    native, monkeypatch, state_dtype, activation_dtype, is_kda, tunable, graph,
):
    monkeypatch.delenv("PLA_SANITY_CHECK", raising=False)
    args, backing, lengths, state_ids, cache_ids = make_case(
        state_dtype, activation_dtype, is_kda, "decode",
        H=16, HV=16 if is_kda else 48, B=2, padded=False,
    )
    expected_out, expected_state, _ = reference(
        args, lengths, state_ids, cache_ids, dtype=torch.float64, device="cpu")
    kwargs = packed_args(args)
    call = fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable if tunable else packed_forward
    if tunable:
        kwargs.update(tunable_config())
    before = backing.clone()
    state_ptr = args["initial_state_source"].data_ptr()
    out_ptr = kwargs["out"].data_ptr()
    if graph:
        call(**kwargs)
        torch.cuda.synchronize()
        backing.copy_(before)
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            actual = call(**kwargs)
        backing.copy_(before)
        capture.replay()
    else:
        actual = call(**kwargs)
    torch.cuda.synchronize()
    assert actual.data_ptr() == out_ptr
    assert args["initial_state_source"].data_ptr() == state_ptr
    torch.testing.assert_close(actual.cpu(), expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["initial_state_source"].cpu(), expected_state, atol=2e-3, rtol=8e-3)
    assert torch.equal(backing[:, -256:], before[:, -256:])


@pytest.mark.parametrize("sanity_enabled", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_packed_fp32_dt_bias(
    native, monkeypatch, sanity_enabled, state_dtype, activation_dtype, is_kda, tunable, graph,
):
    monkeypatch.setenv("PLA_SANITY_CHECK", "1" if sanity_enabled else "0")
    args, backing, lengths, state_ids, cache_ids = make_case(
        state_dtype, activation_dtype, is_kda, "decode",
        H=16, HV=16 if is_kda else 48, B=2, padded=False,
    )
    args["dt_bias"] = torch.linspace(
        -1.37123, 1.61357, args["dt_bias"].numel(), device="cuda", dtype=torch.float32,
    ).reshape_as(args["dt_bias"])
    expected_out, expected_state, _ = reference(
        args, lengths, state_ids, cache_ids, dtype=torch.float64, device="cpu")
    kwargs = packed_args(args)
    call = fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable if tunable else packed_forward
    if tunable:
        kwargs.update(tunable_config())
    before = backing.clone()
    state_ptr, out_ptr = args["initial_state_source"].data_ptr(), kwargs["out"].data_ptr()
    if graph:
        call(**kwargs)
        torch.cuda.synchronize()
        backing.copy_(before)
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            actual = call(**kwargs)
        backing.copy_(before)
        capture.replay()
    else:
        actual = call(**kwargs)
    torch.cuda.synchronize()
    assert actual.data_ptr() == out_ptr
    assert args["initial_state_source"].data_ptr() == state_ptr
    torch.testing.assert_close(actual.cpu(), expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["initial_state_source"].cpu(), expected_state, atol=2e-3, rtol=8e-3)
    assert torch.equal(backing[:, -256:], before[:, -256:])


@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("alog_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_packed_fp32_dt_bias_preserves_precision(
    native, monkeypatch, activation_dtype, alog_dtype, is_kda, tunable, graph,
):
    monkeypatch.delenv("PLA_SANITY_CHECK", raising=False)
    args, backing, lengths, state_ids, cache_ids = make_case(
        torch.float32, activation_dtype, is_kda, "decode",
        H=16, HV=16 if is_kda else 48, B=1, padded=False,
    )
    args["initial_state_source"].fill_(1)
    args["A_log"] = torch.zeros_like(args["A_log"], dtype=alog_dtype)
    args["a"].zero_()
    args["b"].fill_(-100)
    args["dt_bias"] = torch.linspace(
        0.713123, 1.317891, args["dt_bias"].numel(), device="cuda", dtype=torch.float32,
    ).reshape_as(args["dt_bias"])
    expected_out, expected_state, _ = reference(
        args, lengths, state_ids, cache_ids, dtype=torch.float64, device="cpu")
    rounded = dict(args, dt_bias=args["dt_bias"].to(activation_dtype))
    _, rounded_state, _ = reference(
        rounded, lengths, state_ids, cache_ids, dtype=torch.float64, device="cpu")
    assert (expected_state[0] - rounded_state[0]).abs().max().item() > 1e-5
    kwargs = packed_args(args)
    call = fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable if tunable else packed_forward
    if tunable:
        kwargs.update(tunable_config())
    before = backing.clone()
    if graph:
        call(**kwargs)
        torch.cuda.synchronize()
        backing.copy_(before)
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            actual = call(**kwargs)
        backing.copy_(before)
        capture.replay()
    else:
        actual = call(**kwargs)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.cpu(), expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["initial_state_source"].cpu(), expected_state, atol=2e-7, rtol=2e-6)
    assert torch.equal(backing[:, -256:], before[:, -256:])


@pytest.mark.parametrize("B", [1, 16])
@pytest.mark.parametrize("pure_decay", [False, True])
@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("tunable", [False, True])
def test_packed_fp32_dt_bias_sequence(native, monkeypatch, B, pure_decay, is_kda, tunable):
    monkeypatch.delenv("PLA_SANITY_CHECK", raising=False)
    args, backing, lengths, state_ids, cache_ids = make_case(
        torch.float32, torch.bfloat16, is_kda, "decode",
        H=16, HV=16 if is_kda else 48, B=B, seed=20261212, padded=False,
    )
    args["dt_bias"] = torch.randn(args["dt_bias"].shape, dtype=torch.float32, device="cuda")
    kwargs = packed_args(args)
    call = fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable if tunable else packed_forward
    if tunable:
        kwargs.update(tunable_config())
    golden_state = args["initial_state_source"].cpu().double()
    before = backing.clone()
    for _ in range(16):
        for name in ("q", "k", "v", "a", "b"):
            args[name].normal_()
        if pure_decay:
            args["a"].zero_()
            args["b"].fill_(-100)
        packed = packed_args(args)
        kwargs.update(mixed_qkv=packed["mixed_qkv"], a=packed["a"], b=packed["b"])
        golden_args = dict(args, initial_state_source=golden_state)
        expected_out, golden_state, _ = reference(
            golden_args, lengths, state_ids, cache_ids, dtype=torch.float64, device="cpu")
        actual = call(**kwargs)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual.cpu(), expected_out, atol=1e-3, rtol=1e-2)
        torch.testing.assert_close(args["initial_state_source"].cpu().double(), golden_state, atol=2e-6, rtol=2e-5)
    assert torch.equal(backing[:, -256:], before[:, -256:])


def check_head_case(kernel, H, HV, B=2, seed=2026, state_dtype=torch.float32,
                    activation_dtype=torch.bfloat16, is_kda=True, norm=True, T=4,
                    mode=None, lower_bound=None, tunable=False, graph=False, gate_layout=None,
                    slot_mode=None):
    mode = mode or ("verify" if kernel == "k_last_mtp" else "decode")
    args, backing, lengths, state_ids, cache_ids = make_case(
        state_dtype, activation_dtype, is_kda, mode, H=H, HV=HV, B=B,
        T=T, seed=seed, padded=slot_mode is not None)
    if slot_mode is not None:
        args["is_sglang"] = slot_mode == "sglang"
    args["use_qk_l2norm_in_kernel"] = norm
    if lower_bound is not None:
        args["lower_bound"] = lower_bound
    expected_out, expected_state, expected_cache = reference(args, lengths, state_ids, cache_ids)
    before = backing.clone()
    if gate_layout is not None:
        # Compute the independent reference in the canonical layout first, then transform to the caller layout; covers addressing of every token.
        nt, D = args["q"].shape[1], args["q"].shape[-1]
        if gate_layout == "heads3":
            args["a"] = args["a"].view(nt, HV, D)
        elif gate_layout == "strided_heads3":
            storage = args["a"].new_full((nt, HV + 1, D), 17)
            storage[:, :HV].copy_(args["a"].view(nt, HV, D))
            args["a"] = storage[:, :HV]
        elif gate_layout == "flat2":
            args["a"] = args["a"].view(nt, HV * D)
        elif gate_layout == "flat3":
            args["a"] = args["a"].view(1, nt, HV * D)
        elif gate_layout == "batch4":
            for key in ("q", "k", "v", "a"):
                args[key] = args[key].view(B, -1, *args[key].shape[-2:])
        else:
            raise ValueError(gate_layout)
    kwargs = packed_args(args) if kernel == "k_last_packed" else args
    if kernel == "k_last_packed":
        call = fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable if tunable else packed_forward
    else:
        call = fused_sigmoid_gating_delta_rule_forward_k_last_tunable if tunable else forward
    if tunable:
        kwargs = dict(kwargs, **tunable_config())
    cache = args["intermediate_states_buffer"]
    state_ptr = args["initial_state_source"].data_ptr()
    if graph:
        call(**kwargs)
        torch.cuda.synchronize()
        backing.copy_(before)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = call(**kwargs)
        for _ in range(3):
            backing.copy_(before)
            if cache is not None:
                cache.fill_(-7.0)
            g.replay()
    else:
        out = call(**kwargs)
    torch.cuda.synchronize()
    torch.testing.assert_close(out.reshape_as(expected_out), expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args["initial_state_source"], expected_state, atol=2e-3, rtol=8e-3)
    assert args["initial_state_source"].data_ptr() == state_ptr
    assert torch.equal(backing[:, -256:], before[:, -256:])
    written = {s for s, length in zip(state_ids, lengths)
               if length and s >= 0 and (args.get("is_sglang", True) or s > 0)}
    untouched = [s for s in range(backing.shape[0]) if s not in written]
    assert torch.equal(backing[untouched], before[untouched])
    if args["disable_state_update"]:
        assert torch.equal(backing, before)
    if cache is not None:
        torch.testing.assert_close(cache, expected_cache, atol=2e-3, rtol=8e-3)
        assert torch.equal(cache[expected_cache == -7.0], expected_cache[expected_cache == -7.0])


@pytest.mark.parametrize("kernel", ["k_last", "k_last_mtp", "k_last_packed"])
@pytest.mark.parametrize("H", [6, 12, 24, 48, 96])
@pytest.mark.parametrize("B", [1, 2, 43])
@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_nonpow2_core(kernel, H, B, seed):
    check_head_case(kernel, H, H, B=B, seed=seed)


@pytest.mark.parametrize("kernel", ["k_last", "k_last_mtp", "k_last_packed"])
@pytest.mark.parametrize("H,HV", [(3, 3), (5, 5), (7, 7), (3, 6), (6, 18), (12, 24),
                                  (4, 12)] + [(h, h) for h in (1, 2, 4, 8, 16, 32, 64)])
@pytest.mark.parametrize("is_kda", [False, True])
def test_head_ratios(kernel, H, HV, is_kda):
    check_head_case(kernel, H, HV, is_kda=is_kda)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("tunable,graph", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("kernel", ["k_last", "k_last_mtp", "k_last_packed"])
def test_nonpow2_entry_modes(kernel, state_dtype, activation_dtype, is_kda, norm, tunable, graph):
    check_head_case(kernel, 6, 18, state_dtype=state_dtype,
                    activation_dtype=activation_dtype, is_kda=is_kda, norm=norm,
                    tunable=tunable, graph=graph)


@pytest.mark.parametrize("kernel", ["k_last", "k_last_mtp", "k_last_packed"])
@pytest.mark.parametrize("slot_mode", ["sglang", "vllm"])
@pytest.mark.parametrize("graph", [False, True])
def test_nonpow2_null_slots(kernel, slot_mode, graph):
    check_head_case(kernel, 6, 18, B=3, state_dtype=torch.bfloat16,
                    slot_mode=slot_mode, graph=graph)


@pytest.mark.parametrize("H,HV", [(4, 8), (6, 18)])
@pytest.mark.parametrize("mode", ["decode", "tree"])
@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("layout", ["heads3", "strided_heads3", "flat2", "flat3", "batch4"])
def test_kda_gate_layouts(H, HV, mode, tunable, layout):
    check_head_case("k_last" if mode == "decode" else "k_last_mtp", H, HV,
                    mode=mode, tunable=tunable, gate_layout=layout)


@pytest.mark.parametrize("T", range(2, 9))
@pytest.mark.parametrize("mode", ["verify", "tree", "ragged", "writeback"])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
def test_nonpow2_mtp_lengths(T, mode, lower_bound):
    check_head_case("k_last_mtp", 6, 6, B=3, T=T, mode=mode, lower_bound=lower_bound)


@pytest.mark.parametrize("kernel", ["k_last", "k_last_packed"])
@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("bad", ["zero_h", "head_ratio", "qkv_width", "a", "b", "A_log",
                                  "dt_bias", "state", "hv_cta_zero", "hv_cta_tail", "bv_zero"])
def test_rejects_bad_heads(kernel, tunable, bad):
    if bad.startswith("hv_cta") or bad == "bv_zero":
        if not tunable:
            pytest.skip("CTA parameters are only exposed by the tunable API")
    if bad == "qkv_width" and kernel != "k_last_packed":
        pytest.skip("only the packed API accepts a QKV width")
    args, backing, _, _, _ = make_case(torch.float32, torch.bfloat16, True, "decode", H=6, HV=18)
    kwargs = packed_args(args) if kernel == "k_last_packed" else args
    if bad in ("zero_h", "head_ratio"):
        h = 0 if bad == "zero_h" else 5
        if kernel == "k_last_packed":
            kwargs["mixed_qkv"] = kwargs["mixed_qkv"].new_zeros(3, (2 * h + 18) * 128)
        else:
            kwargs["q"] = kwargs["q"][:, :, :h].contiguous()
            kwargs["k"] = kwargs["k"][:, :, :h].contiguous()
    elif bad == "qkv_width":
        kwargs["mixed_qkv"] = kwargs["mixed_qkv"][:, :-1].contiguous()
    elif bad in ("a", "b", "A_log", "dt_bias"):
        kwargs[bad] = kwargs[bad][..., :-1].contiguous()
    elif bad == "state":
        kwargs["initial_state_source"] = kwargs["initial_state_source"][:, :-1].contiguous()
    if tunable:
        kwargs.update(tunable_config())
        if bad == "hv_cta_zero":
            kwargs["hv_per_cta"] = 0
        elif bad == "hv_cta_tail":
            kwargs["hv_per_cta"] = 2
        elif bad == "bv_zero":
            kwargs["bv"] = 0
    call = packed_forward if kernel == "k_last_packed" else forward
    if tunable:
        call = (fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable if kernel == "k_last_packed"
                else fused_sigmoid_gating_delta_rule_forward_k_last_tunable)
    before = backing.clone()
    # Diagnostic mode can reject a malformed token/head layout before the
    # ordinary dispatch check; both paths must fail before touching state.
    with pytest.raises(RuntimeError, match="heads|head|HV|QKV|tile|PLA_SANITY_CHECK"):
        call(**kwargs)
    torch.cuda.synchronize()
    assert torch.equal(backing, before)
    assert torch.ones(8, device="cuda").sum().item() == 8


# State pool padding, cache and vector alignment contract.
@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("accepted", [0, -7, -(2**31)])
def test_nonpositive_accepted_uses_first_column(native, tunable, accepted):
    args = inputs()
    saved = args["initial_state_source"].clone()
    expected = launch(native, args, tunable).clone()
    expected_state = args["initial_state_source"].clone()
    args["initial_state_source"].copy_(saved)
    args["cache_steps_or_num_accept"].fill_(accepted)
    actual = launch(native, args, tunable)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(args["initial_state_source"], expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("tunable", [False, True])
def test_empty_request_never_consumes_slot_or_accepted(native, tunable):
    args = inputs((3, 0))
    args["initial_state_indices"][1].fill_(2**31 - 1)
    args["cache_steps_or_num_accept"][1] = 2**31 - 1
    args["initial_state_source"][4:].fill_(float("nan"))
    out = launch(native, args, tunable)
    assert torch.isfinite(out).all()
    assert torch.isnan(args["initial_state_source"][4:]).all()


@pytest.mark.parametrize("tunable", [False, True])
def test_unused_slot_columns_are_not_validated(native, tunable):
    args = inputs((1, 1), columns=3)
    args["initial_state_indices"][:, 1:].fill_(2**31 - 1)
    out = launch(native, args, tunable)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("is_sglang", [False, True])
def test_negative_state_masks_do_not_consume_token_values(native, tunable, is_sglang):
    args = inputs((1, 1), columns=1)
    args["initial_state_indices"][1, 0] = -17
    args["is_sglang"] = is_sglang
    if is_sglang:
        args["initial_state_indices"] = args["initial_state_indices"].flatten()
        args["initial_state_indices"][0] = 0  # SGLang's slot zero is real.
        args["cache_steps_or_num_accept"] = None
    for name in ("q", "k", "v"):
        args[name][:, 1].fill_(float("nan"))
    out = launch(native, args, tunable)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[:, 1]) == 0


@pytest.mark.parametrize("tunable", [False, True])
def test_negative_cache_and_parent_masks(native, tunable):
    args = inputs((2, 2), columns=2)
    args["is_sglang"] = True
    args["initial_state_indices"] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    args["cache_steps_or_num_accept"] = 2
    args["intermediate_states_buffer"] = torch.full(
        (2, 3, 4, 128, 128), float("nan"), device="cuda")
    args["intermediate_state_indices"] = torch.tensor([0, -17], device="cuda", dtype=torch.int32)
    args["retrieve_parent_token"] = torch.tensor(
        [[2**31 - 1, -17], [2**31 - 1, 2**31 - 1]], device="cuda", dtype=torch.int64)
    out = launch(native, args, tunable)
    assert torch.isfinite(out).all()
    assert torch.isnan(args["intermediate_states_buffer"][1]).all()


@pytest.mark.parametrize("tunable", [False, True])
def test_packed_empty_request_ignores_invalid_slot(native, tunable):
    source = inputs((1, 0), columns=1)
    packed = torch.cat([source[n][0].flatten(1) for n in ("q", "k", "v")], dim=1)
    args = {name: source[name] for name in (
        "a", "b", "A_log", "dt_bias", "softplus_beta", "softplus_threshold",
        "scale", "initial_state_source", "use_qk_l2norm_in_kernel", "cu_seqlens", "is_kda")}
    args.update(mixed_qkv=packed, out=torch.empty_like(source["v"]),
                initial_state_indices=torch.tensor([0, 2**31 - 1], device="cuda", dtype=torch.int32),
                is_sglang=True)
    if tunable:
        out = native.fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable(
            **args, bv=16, wn=4, sn=4, hv_per_cta=1)
    else:
        out = native.fused_sigmoid_gating_delta_rule_forward_k_last_packed(**args)
    assert torch.isfinite(out).all()


def _sglang_cache_inputs(state_dtype):
    args = inputs((3, 3), columns=3)
    args["is_sglang"] = True
    args["initial_state_indices"] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    args["initial_state_source"] = args["initial_state_source"].to(state_dtype).normal_(0, 0.01)
    args["cache_steps_or_num_accept"] = 3
    args["intermediate_states_buffer"] = torch.zeros(
        2, 4, 4, 128, 128, dtype=state_dtype, device="cuda")
    args["intermediate_state_indices"] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    # Both rows reload token zero at the third token (a nonsequential parent).
    # The cache comparison
    # therefore covers writes and subsequent parent-state vector reads.
    args["retrieve_parent_token"] = torch.tensor([[0, 0, 0], [0, 0, 0]], device="cuda", dtype=torch.int32)
    return args


def _offset_copy(tensor, offset_elements):
    storage = torch.empty(tensor.numel() + offset_elements,
                          dtype=tensor.dtype, device=tensor.device)
    shifted = storage[offset_elements:].view_as(tensor)
    shifted.copy_(tensor)
    return shifted


@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("cache_ids", [[2**31 - 1, 2**31 - 1], [0, 0]])
def test_vllm_1d_ignores_cache_payload(native, tunable, cache_ids):
    args = _sglang_cache_inputs(torch.bfloat16)
    args.update(is_sglang=False, retrieve_parent_token=None)
    args["initial_state_indices"] = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    args["intermediate_state_indices"] = torch.tensor(cache_ids, device="cuda", dtype=torch.int32)
    cache = args["intermediate_states_buffer"].fill_(-7)
    state_before = args["initial_state_source"].clone()
    expected = launch(native, dict(args, intermediate_states_buffer=None,
                                   intermediate_state_indices=None), tunable).clone()
    actual = launch(native, args, tunable)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(args["initial_state_source"], state_before, rtol=0, atol=0)
    assert torch.all(cache == -7)


@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("is_sglang", [False, True])
@pytest.mark.parametrize("missing", ["indices", "buffer"])
def test_incomplete_cache_pair_leaves_state_unchanged(native, tunable, is_sglang, missing):
    args = _sglang_cache_inputs(torch.bfloat16)
    args.update(is_sglang=is_sglang, retrieve_parent_token=None)
    args["initial_state_indices"] = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    cache = args["intermediate_states_buffer"].fill_(-7)
    state_before = args["initial_state_source"].clone()
    expected = launch(native, dict(args, intermediate_states_buffer=None,
                                   intermediate_state_indices=None), tunable).clone()
    if missing == "indices":
        args["intermediate_state_indices"] = None  # Kernel keeps cache_idx=-1.
    else:
        args["intermediate_states_buffer"] = None
        args["intermediate_state_indices"].fill_(2**31 - 1)
    actual = launch(native, args, tunable)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(args["initial_state_source"], state_before, rtol=0, atol=0)
    assert torch.all(cache == -7)


@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("defect", ["dtype", "length"])
def test_unused_vllm_cache_still_requires_valid_index_metadata(native, tunable, defect):
    args = _sglang_cache_inputs(torch.bfloat16)
    args.update(is_sglang=False, retrieve_parent_token=None)
    args["initial_state_indices"] = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    if defect == "dtype":
        args["intermediate_state_indices"] = args["intermediate_state_indices"].long()
    else:
        args["intermediate_state_indices"] = args["intermediate_state_indices"][:1]
    with pytest.raises(RuntimeError, match="intermediate_state_indices must be contiguous int32"):
        launch(native, args, tunable)


@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_misaligned_cache_rejected_before_launch(native, tunable, state_dtype):
    args = _sglang_cache_inputs(state_dtype)
    cache = _offset_copy(args["intermediate_states_buffer"], 1)
    args["intermediate_states_buffer"] = cache
    state_before = args["initial_state_source"].clone()
    assert cache.data_ptr() % (4 * cache.element_size()) != 0
    with pytest.raises(RuntimeError, match="intermediate cache base requires.*vector alignment"):
        launch(native, args, tunable)
    torch.testing.assert_close(args["initial_state_source"], state_before, rtol=0, atol=0)
    assert torch.count_nonzero(cache) == 0


@pytest.mark.parametrize("tunable", [False, True])
@pytest.mark.parametrize("layout", ["source_base", "source_pitch", "cache_base"])
def test_regular_bf16_eight_byte_state_alignment(native, tunable, layout):
    args = _sglang_cache_inputs(torch.bfloat16)
    initial_state = args["initial_state_source"].clone()
    expected_out = launch(native, args, tunable).clone()
    expected_state = args["initial_state_source"].clone()
    expected_cache = args["intermediate_states_buffer"].clone()
    args["initial_state_source"].copy_(initial_state)
    args["intermediate_states_buffer"].zero_()
    if layout == "source_base":
        args["initial_state_source"] = _offset_copy(initial_state, 4)
        assert args["initial_state_source"].data_ptr() % 16 == 8
    elif layout == "source_pitch":
        state = args["initial_state_source"]
        pitch = state[0].numel() + 4  # BF16 slot pitch is 8 mod 16 bytes.
        storage = torch.empty(state.size(0) * pitch, dtype=state.dtype, device=state.device)
        strided = storage.as_strided(state.shape, (pitch, *state.stride()[1:]))
        strided.copy_(initial_state)
        args["initial_state_source"] = strided
        assert (strided.stride(0) * strided.element_size()) % 16 == 8
    else:
        args["intermediate_states_buffer"] = _offset_copy(args["intermediate_states_buffer"], 4)
        assert args["intermediate_states_buffer"].data_ptr() % 16 == 8
    actual_out = launch(native, args, tunable)
    # Same production kernel and inputs: only the storage address/pitch changes.
    torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
    torch.testing.assert_close(args["initial_state_source"], expected_state, rtol=0, atol=0)
    torch.testing.assert_close(args["intermediate_states_buffer"], expected_cache, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_empty_decode_ignores_unused_source_slots(dtype):
    args, backing, _, _, _ = make_case(dtype, torch.bfloat16, True, 'decode', H=6, HV=6, B=2)
    for name in ('q', 'k', 'v', 'a', 'b'):
        args[name] = args[name][:, :0]
    args['cu_seqlens'] = torch.zeros(3, dtype=torch.int32, device='cuda')
    args['initial_state_indices'] = torch.tensor([2**31-1, 0], dtype=torch.int32, device='cuda')
    backing.fill_(float('nan'))
    args['out'] = torch.empty_like(args['v'])
    before = backing.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = forward(**args)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert result.numel() == 0
    torch.testing.assert_close(backing, before, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize('batch,heads', [(1, 3), (16, 3), (64, 12), (128, 32)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('packed', [False, True])
def test_decode_512_updates(batch, heads, dtype, packed):
    args, backing, _, _, _ = make_case(dtype, torch.bfloat16, True, 'decode',
        H=heads, HV=heads, B=batch, seed=231123, padded=False)
    if packed:
        projection = torch.cat([args[n] for n in ('q', 'k', 'v')], dim=2)
        args['q'], args['k'], args['v'] = projection.split(heads, dim=2)
        args['lower_bound'] = -5.
    args['a'].fill_(-12.)
    args['b'].fill_(8.)
    args['out'] = torch.empty_like(args['v'], memory_format=torch.contiguous_format)
    state = args['initial_state_source']
    untouched_slots = state[batch:].clone()
    untouched_pitch = backing[:, -256:].clone()
    for step in range(512):
        for name in ('q', 'k', 'v'):
            args[name].normal_()
        # Use the actual input storage at each call, as in the existing
        # one-step contract: BF16 decode rounds state at every call boundary.
        if step % 64 == 0 or step == 511:
            expected_out, expected, _ = reference(
                args, [1] * batch, list(range(batch)), list(range(batch)))
        actual = forward(**args)
        if step % 64 == 0 or step == 511:
            torch.testing.assert_close(actual[0], expected_out[0], atol=1e-3, rtol=1e-2)
            torch.testing.assert_close(state[:batch], expected[:batch], atol=2e-3, rtol=8e-3)
    torch.testing.assert_close(state[batch:], untouched_slots, atol=0, rtol=0)
    torch.testing.assert_close(backing[:, -256:], untouched_pitch, atol=0, rtol=0)


_TC02_VERIFY_METADATA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="TC02 packed Verify descriptor metadata boundary",
)


@pytest.mark.parametrize('batch,heads,steps,ragged', [
    (1, 3, 8, False), (3, 5, 4, True), (7, 5, 5, False),
    (16, 3, 3, False), (16, 6, 1, False), (16, 12, 3, False),
    (32, 8, 4, False), (11, 19, 2, False),
    # Allocated checkpoint steps straddle the compact metadata field limit.
    pytest.param(1, 3, 252, False, marks=_TC02_VERIFY_METADATA),
    pytest.param(1, 3, 253, False, marks=_TC02_VERIFY_METADATA),
])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('weak', [False, True])
def test_kda_readonly_chain(batch, heads, steps, ragged, dtype, packed, weak):
    args, backing, lengths, ids, cache_ids = make_case(
        dtype, torch.bfloat16, True, 'ragged' if ragged else 'verify',
        H=heads, HV=heads, B=batch, T=steps, seed=231123, padded=True)
    args['dt_bias'] = args['dt_bias'].float()
    args['lower_bound'] = -5.
    if weak:
        args['a'].fill_(-12.)
        args['b'].fill_(8.)
    if packed:
        mixed = torch.cat([args[n] for n in ('q', 'k', 'v')], dim=2)
        args['q'], args['k'], args['v'] = mixed.split(heads, dim=2)
        args['initial_state_source'] = args['initial_state_source'].contiguous()
    if batch > 1:
        cache_ids[0] = -1
        args['intermediate_state_indices'][0] = -1
    args['out'] = torch.empty_like(args['v'], memory_format=torch.contiguous_format)
    expected, initial, cache = reference(args, lengths, ids, cache_ids, dtype=torch.float64, device='cpu')
    if not ragged and not packed:
        for name in ('q', 'k', 'v', 'a'):
            args[name] = args[name].view(batch, steps, heads, 128)
        args['b'] = args['b'].view(batch, steps, heads)
        args['cu_seqlens'] = None
        args['out'] = torch.empty_like(args['v'])
        expected = expected.view_as(args['v'])
    backing_before = backing.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward(**args)
    for _ in range(3):
        args['intermediate_states_buffer'].fill_(-7.)
        graph.replay()
    torch.cuda.synchronize()
    assert actual.data_ptr() == args['out'].data_ptr()
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(args['initial_state_source'].cpu(), initial, atol=0, rtol=0)
    torch.testing.assert_close(backing, backing_before, atol=0, rtol=0)
    torch.testing.assert_close(args['intermediate_states_buffer'].cpu(), cache, atol=2e-3, rtol=8e-3)
    untouched = cache == -7.
    torch.testing.assert_close(args['intermediate_states_buffer'].cpu()[untouched], cache[untouched], atol=0, rtol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_verify_preserves_flat_checkpoint_layout(state_dtype):
    """Contiguous 5D views retain the established logical state step pitch."""
    args, _, _, _, _ = make_case(state_dtype, torch.bfloat16, True,
                                 "verify", H=3, HV=3, B=3, padded=False)
    args["lower_bound"] = -5.
    cache = args["intermediate_states_buffer"]
    # Obtain both output and the physical image with the canonical ABI.
    cache.fill_(-7)
    expected_out = forward(**args).clone()
    expected_cache = cache.clone()
    cache.fill_(-7)
    args["intermediate_states_buffer"] = cache.view(
        cache.size(0) // 2, cache.size(1), 3, 128, 256)
    actual = forward(**args)
    torch.testing.assert_close(actual, expected_out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(cache, expected_cache, atol=2e-3, rtol=8e-3)
