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

"""TC02 kda_chain64 vLLM rectangular verify fast path vs reference and chain64.

Run: python -m pytest tests/test_kda_chain64_vllm.py -q
"""

import pytest
import torch
import torch.nn.functional as F

from pla.decode import fused_sigmoid_gating_delta_rule_forward_k_last as forward

_TC02 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)
pytestmark = pytest.mark.skipif(not _TC02, reason="DK64 verify requires TC02")


def _make_case(B, columns, H=64, lengths=None, dtype=torch.bfloat16,
               state_dtype=torch.float32, lower_bound=-5.0, slots_pad=5,
               packed_views=True, seed=1234):
    torch.manual_seed(seed)
    dev = "cuda"
    K, V = 64, 128
    if lengths is None:
        lengths = [columns] * B
    total = sum(lengths)
    ntok = max(total, 1)
    if packed_views:
        # Views into a wider packed projection buffer plus an independent
        # decay gate tensor with its own row pitch.
        mixed = torch.randn(ntok, H * 256, device=dev, dtype=dtype)
        q = mixed[:, 0:H * K].view(1, ntok, H, K)[:, :total]
        k = mixed[:, H * K:2 * H * K].view(1, ntok, H, K)[:, :total]
        v = mixed[:, 2 * H * K:2 * H * K + H * V].view(1, ntok, H, V)[:, :total]
    else:
        q = torch.randn(1, total, H, K, device=dev, dtype=dtype)
        k = torch.randn(1, total, H, K, device=dev, dtype=dtype)
        v = torch.randn(1, total, H, V, device=dev, dtype=dtype)
    a_storage = torch.randn(ntok, H * K + 128, device=dev, dtype=dtype)
    a = a_storage[:, :H * K].view(1, ntok, H, K)[:, :total]
    b_storage = torch.randn(ntok, H + 32, device=dev, dtype=dtype)
    b = b_storage[:, 32:]

    pool_slots = B * columns + 64
    slot_pitch = H * V * K + 256
    state_backing = torch.randn(pool_slots, slot_pitch, device=dev, dtype=state_dtype) * 0.1
    state = state_backing[:, :H * V * K].view(pool_slots, H, V, K)
    perm = torch.randperm(pool_slots - 1, device=dev, dtype=torch.int32) + 1
    slots_full = torch.full((B, columns + slots_pad), -1, device=dev, dtype=torch.int32)
    slots_full[:, :columns] = perm[:B * columns].view(B, columns)
    slots = slots_full[:, :columns]

    cu = torch.tensor([0, *lengths], device=dev, dtype=torch.int32).cumsum(0).to(torch.int32)
    accepted = torch.randint(1, columns + 1, (B,), device=dev, dtype=torch.int32)
    # Keep the single-request case active. Batched cases exercise slot zero
    # both as the initial selection and as a snapshot destination.
    if B > 1:
        slots_full[0, :] = 0
    if B > 1 and columns > 1:
        slots_full[1, columns // 2] = 0

    args = dict(
        A_log=torch.randn(H, device=dev, dtype=torch.float32) * 0.5 - 1.0,
        a=a, dt_bias=(torch.randn(H, K, device=dev, dtype=torch.float32) - 1.0),
        softplus_beta=1.0, softplus_threshold=20.0,
        q=q, k=k, v=v, b=b,
        initial_state_source=state,
        initial_state_indices=slots,
        scale=K ** -0.5,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        is_kda=True,
        disable_state_update=True,
        intermediate_states_buffer=None,
        intermediate_state_indices=None,
        cache_steps_or_num_accept=accepted,
        retrieve_parent_token=None,
        lower_bound=lower_bound,
        is_sglang=False,
        out=None,
    )
    return args


def _reference(args):
    q, k, v, g, beta = [
        args[n].detach().float() for n in ("q", "k", "v", "a", "b")
    ]
    q = q.reshape(-1, q.size(-2), q.size(-1))
    k = k.reshape(-1, k.size(-2), k.size(-1))
    v = v.reshape(-1, v.size(-2), v.size(-1))
    g = g.reshape(-1, g.size(-2), g.size(-1))
    beta = beta.reshape(-1, beta.size(-1))
    qn = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * args["scale"]
    kn = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    alpha = args["A_log"].exp()[:, None]
    x = (g + args["dt_bias"]) * alpha
    if args["lower_bound"] is not None:
        decay = (args["lower_bound"] * x.sigmoid()).exp()
    else:
        decay = (-args["A_log"].exp()[:, None] * F.softplus(g + args["dt_bias"])).exp()
    bprob = beta.sigmoid()

    offsets = args["cu_seqlens"].tolist()
    slots = args["initial_state_indices"]
    acc = args["cache_steps_or_num_accept"]
    acc_list = acc.tolist() if isinstance(acc, torch.Tensor) else [1] * slots.size(0)
    state = args["initial_state_source"].clone()
    out = torch.zeros_like(v)
    for b, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        row = slots[b]
        slot = int(row[max(acc_list[b] - 1, 0)])
        if slot < 1 or slot >= state.size(0):
            continue
        s = state[slot].clone()
        for step, tok in enumerate(range(start, end)):
            s *= decay[tok][:, None, :]
            residual = (v[tok] - (s * kn[tok][:, None, :]).sum(-1)) * bprob[tok][:, None]
            s += residual[:, :, None] * kn[tok][:, None, :]
            out[tok] = (s * qn[tok][:, None, :]).sum(-1)
            dst = int(row[step])
            if dst > 0 and dst < state.size(0):
                state[dst] = s
    return out.view_as(args["v"]), state


def _kernel_names(fn):
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
    ]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


@pytest.mark.parametrize("B,columns,lengths", [
    (1, 4, None),
    (4, 4, [1, 2, 0, 4]),
    (8, 8, None),
    (6, 8, [8, 1, 5, 0, 3, 8]),
    (3, 16, [2, 9, 16]),
    (5, 12, [12, 7, 1, 4, 12]),
])
@pytest.mark.parametrize("sanity", ["0", "1"])
@pytest.mark.parametrize("impl", ["fast", "warp"])
def test_fast_matches_reference_and_chain64(monkeypatch, impl, sanity, B, columns, lengths):
    monkeypatch.setenv("PLA_SANITY_CHECK", sanity)
    args = _make_case(B, columns, lengths=lengths, slots_pad=0 if lengths is None else 3)
    # Require one unmasked row that reads and writes every step.
    full = [i for i, n in enumerate(lengths or [columns] * B) if n == columns]
    assert (args["initial_state_indices"][full] > 0).all(dim=1).any()
    pool0 = args["initial_state_source"]
    width = pool0[0].numel()
    rows = pool0.as_strided((len(pool0), pool0.stride(0)), (pool0.stride(0), 1))
    assert rows.size(1) == width + 256

    def run():
        # Cloning the logical view would discard the gaps between slots.
        backing = rows.clone()
        pool = backing.as_strided(pool0.shape, pool0.stride())
        out = forward(**dict(args, initial_state_source=pool))
        assert torch.equal(backing[:, width:], rows[:, width:])
        return out, pool

    # Verify dispatch with throwaway pool copies.
    monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", "chain64")
    names_base = _kernel_names(run)
    assert any("kda_chain64_kernel" in n for n in names_base)
    assert not any("kda_chain64_verify_kernel" in n for n in names_base)

    monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", impl)
    names_fast = _kernel_names(run)
    monkeypatch.delenv("PLA_KDA_CHAIN64_VLLM_IMPL")
    names_default = _kernel_names(run)
    verify_fast = [n for n in names_fast if "kda_chain64_verify_kernel" in n]
    verify_default = [n for n in names_default if "kda_chain64_verify_kernel" in n]
    assert verify_fast, names_fast
    assert verify_default, names_default
    assert (verify_fast == verify_default) == (impl == "warp")

    # Independent correctness runs on fresh state pools.
    monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", "chain64")
    out_c, pool_c = run()
    monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", impl)
    out_f, pool_f = run()
    out_exp, st_exp = _reference(args)

    # BF16 outputs differ by at most a few ULPs when reduction trees differ.
    torch.testing.assert_close(out_f.float(), out_c.float(), rtol=2e-2, atol=2e-4)
    torch.testing.assert_close(out_f.float(), out_exp, rtol=2e-2, atol=2e-4)
    torch.testing.assert_close(pool_f, pool_c, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(pool_f, st_exp, rtol=1e-4, atol=2e-5)
    assert torch.equal(pool_f[0], pool0[0])
    if impl == "warp":
        monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", "fast")
        out_ref, pool_ref = run()
        assert torch.equal(out_ref.view(torch.int16), out_f.view(torch.int16))
        assert torch.equal(pool_ref.view(torch.int32), pool_f.view(torch.int32))


@pytest.mark.parametrize("impl", [None, "fast", "warp"])
def test_dense_rectangular_qkv_and_nullable_metadata(monkeypatch, impl):
    # Non-packed [B, T, H, K] layout with cu=None and accepted=None (resume column 0).
    torch.manual_seed(7)
    B, T, H, K, V = 3, 5, 8, 64, 128
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B * T, H * K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B * T, H, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(1, B * T + 1, device="cuda", dtype=torch.int32).view(B, T)
    pool = torch.randn(B * T + 8, H, V, K, device="cuda", dtype=torch.float32) * 0.1
    common = dict(
        A_log=torch.randn(H, device="cuda"), a=a, dt_bias=torch.randn(H, K, device="cuda"),
        softplus_beta=1.0, softplus_threshold=20.0, q=q, k=k, v=v, b=b,
        initial_state_source=pool, initial_state_indices=slots, scale=K ** -0.5,
        use_qk_l2norm_in_kernel=True, cu_seqlens=None, is_kda=True, disable_state_update=True,
        intermediate_states_buffer=None, intermediate_state_indices=None,
        cache_steps_or_num_accept=None, retrieve_parent_token=None, lower_bound=-5.0,
        is_sglang=False, out=None,
    )
    p0 = pool.clone()
    pool_c, pool_f = p0.clone(), p0.clone()
    monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", "chain64")
    out_c = forward(**dict(common, initial_state_source=pool_c))
    monkeypatch.delenv("PLA_KDA_CHAIN64_VLLM_IMPL", raising=False)
    if impl is not None:
        monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", impl)
    names = _kernel_names(lambda: forward(**dict(common, initial_state_source=p0.clone())))
    assert any("kda_chain64_verify_kernel" in n for n in names) == (impl != "fast")
    out_f = forward(**dict(common, initial_state_source=pool_f))
    torch.testing.assert_close(out_f.float(), out_c.float(), rtol=2e-2, atol=2e-4)
    torch.testing.assert_close(pool_f, pool_c, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("override", ["bf16_state", "fp16", "softplus", "steps24", "no_norm"])
@pytest.mark.parametrize("impl", [None, "fast"])
def test_unsupported_layouts_fall_back_to_chain64(monkeypatch, override, impl):
    monkeypatch.setenv("PLA_SANITY_CHECK", "0")
    steps = 24 if override == "steps24" else 8
    dtype = torch.float16 if override == "fp16" else torch.bfloat16
    state_dtype = torch.bfloat16 if override == "bf16_state" else torch.float32
    bound = None if override == "softplus" else -5.0
    args = _make_case(2, steps, H=16, dtype=dtype, state_dtype=state_dtype, lower_bound=bound)
    if override == "no_norm":
        args["use_qk_l2norm_in_kernel"] = False

    pool0 = args["initial_state_source"].clone()
    pool_c, pool_d = pool0.clone(), pool0.clone()
    monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", "chain64")
    out_c = forward(**dict(args, initial_state_source=pool_c))

    monkeypatch.delenv("PLA_KDA_CHAIN64_VLLM_IMPL")
    if impl:
        monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", impl)
    names = _kernel_names(lambda: forward(**dict(args, initial_state_source=pool_d.clone())))
    assert any("kda_chain64_kernel" in n for n in names), names
    assert not any("kda_chain64_verify_kernel" in n for n in names), names

    out_d = forward(**dict(args, initial_state_source=pool_d))
    torch.testing.assert_close(out_d.float(), out_c.float(), rtol=2e-2, atol=2e-4)
    torch.testing.assert_close(pool_d.float(), pool_c.float(), rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("impl", [None, "fast"])
def test_cuda_graph_replay_fast_path(monkeypatch, impl):
    monkeypatch.setenv("PLA_SANITY_CHECK", "0")
    monkeypatch.delenv("PLA_KDA_CHAIN64_VLLM_IMPL", raising=False)
    if impl:
        monkeypatch.setenv("PLA_KDA_CHAIN64_VLLM_IMPL", impl)
    args = _make_case(6, 8, H=16, lengths=[8] * 6)
    args["out"] = torch.empty_like(args["v"])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward(**args)

    def check_replay():
        pool = args["initial_state_source"]
        pool0 = pool.clone()
        out_exp, st_exp = _reference(dict(args, initial_state_source=pool0.clone()))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(args["out"].float(), out_exp, rtol=2e-2, atol=2e-4)
        torch.testing.assert_close(pool, st_exp, rtol=1e-4, atol=2e-5)

    slots = args["initial_state_indices"]
    slots.copy_(slots.roll(1, dims=1))
    args["cache_steps_or_num_accept"].fill_(1)
    check_replay()

    # Shrink per-request lengths inside the same slot-table capacity.
    # The union of active token intervals covers [0, 15); higher rows stay zero.
    args["cu_seqlens"].copy_(torch.tensor([0, 3, 3, 9, 14, 15, 15], device="cuda", dtype=torch.int32))
    args["out"].zero_()
    check_replay()


@pytest.mark.parametrize("steps", [4, 8, 16])
@pytest.mark.parametrize("sanity", ["0", "1"])
def test_sglang_scratch_prefix_and_pitch(monkeypatch, steps, sanity):
    monkeypatch.setenv("PLA_SANITY_CHECK", sanity)
    B, H = 5, 8
    args = _make_case(B, steps, H=H, lengths=[steps, 2, 0, 1, 1])
    # Slot zero is real, request two is empty, the last two have a
    # masked source and masked destination respectively. Ignore tail ids.
    src = torch.tensor([0, 2, 999, -1, 3], dtype=torch.int32, device="cuda")
    dst = torch.tensor([1, 0, 999, 2, -1, 999, 999], dtype=torch.int32, device="cuda")
    args.update(is_sglang=True, initial_state_indices=src,
                intermediate_state_indices=dst, cache_steps_or_num_accept=steps)
    state = args["initial_state_source"]
    before = state.clone()
    results = []
    for impl in ("chain64", None, "fast"):
        monkeypatch.delenv("PLA_KDA_CHAIN64_SGLANG_IMPL", raising=False)
        if impl is not None:
            monkeypatch.setenv("PLA_KDA_CHAIN64_SGLANG_IMPL", impl)
        backing = torch.full((B, steps + 2, H * 128 * 64 + 16), -19., device="cuda")
        cache = backing[:, :steps + 1, :-16].view(B, steps + 1, H, 128, 64)
        args["intermediate_states_buffer"] = cache
        names = _kernel_names(lambda: forward(**args))
        expected = "kda_chain64_kernel" if impl == "chain64" else "kda_chain64_verify_kernel"
        assert any(expected in n for n in names), names
        if impl == "chain64":
            assert not any("kda_chain64_verify_kernel" in n for n in names), names
        backing.fill_(-19.)
        out = forward(**args)
        assert torch.equal(state, before)
        assert not out[0, -2].any()
        assert (backing[2:] == -19.).all() and (backing[:, :, -16:] == -19.).all()
        assert (backing[0, 2:] == -19.).all() and (backing[1, steps:] == -19.).all()
        assert (cache[0, :2] != -19.).all() and (cache[1, :steps] != -19.).all()
        results.append((out, backing))
    for res in results[1:]:
        torch.testing.assert_close(res[0].float(), results[0][0].float(), rtol=2e-2, atol=2e-4)
        torch.testing.assert_close(res[1], results[0][1], rtol=1e-5, atol=2e-6)
    assert torch.equal(results[1][0].view(torch.int16), results[2][0].view(torch.int16))
    assert torch.equal(results[1][1].view(torch.int32), results[2][1].view(torch.int32))
    args["intermediate_state_indices"] = dst[:B-1]
    with pytest.raises(RuntimeError, match="int32"):
        forward(**args)
