# SPDX-License-Identifier: BSD-3-Clause
"""Exercise sparse FP64 ownership changes inside one captured C16 graph."""
import os

import pytest
import torch

from pla.prefill.flashkdapro import _C, flashkda_fwd


@torch.no_grad()
def test_c16_sparse_pool_graph(monkeypatch):
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
            or torch.cuda.get_device_properties(0).multi_processor_count != 39):
        pytest.skip("requires a 39-CU TC02")
    for name in list(os.environ):
        if name.startswith("PLA_FLASHKDA_"):
            monkeypatch.delenv(name)

    tokens, heads = 24576, 8
    rng = torch.Generator().manual_seed(4408)
    packed = (torch.randn(tokens, 3, heads, 128, generator=rng) * .12).bfloat16()
    q, k, v = packed.cuda().unbind(1)
    gate = torch.full((tokens, heads, 128), -2., device="cuda", dtype=q.dtype)
    beta = torch.zeros(tokens, heads, device="cuda", dtype=q.dtype)
    alog = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads, 128, device="cuda")
    initial = (torch.randn(7, heads, 128, 128, generator=rng) * .05).cuda()
    cu = torch.tensor([0, 2048, 4096, tokens], dtype=torch.int32, device="cuda")
    indices = torch.tensor([4, 2, 0], dtype=torch.int32, device="cuda")
    pool, out = initial.clone(), torch.empty_like(gate)

    def call(offsets):
        flashkda_fwd(q, k, v, gate, beta, alog, bias, out, cu_seqlens=cu,
                     raw_cu_seqlens=offsets, state_pool=pool, state_indices=indices)

    start = _C._c16_launch_count()
    call((0, 2048, 4096, tokens))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call((0, 2048, 4096, tokens))
    assert _C._c16_launch_count() == start + 2

    for offsets, slots, seq, h in [
        ((0, 2048, 4096, tokens), [4, 2, 0], 0, 0),
        ((0, 0, 4096, tokens), [0, 5, 1], 1, 4),
        ((0, 2, 2048, tokens), [3, 0, 5], 2, 7),
    ]:
        cu.copy_(torch.tensor(offsets, dtype=torch.int32))
        indices.copy_(torch.tensor(slots, dtype=torch.int32))
        beta.zero_()
        begin, end = offsets[seq:seq + 2]
        # One hazard in this head, below the dense repair threshold.
        beta[begin + 16, h] = 100.
        pool.copy_(initial)
        out.fill_(float("nan"))
        graph.replay()
        got, state = out.clone(), pool.clone()
        assert torch.isfinite(got).all() and torch.isfinite(state).all()
        used = {s for s, lo, hi in zip(slots, offsets, offsets[1:]) if lo < hi}
        for s in set(range(len(pool))) - used:
            assert torch.equal(state[s], initial[s])

        with monkeypatch.context() as old:
            old.setenv("PLA_FLASHKDA_TC02_C16", "0")
            pool.copy_(initial)
            out.fill_(float("nan"))
            call(offsets)
        assert _C._c16_launch_count() == start + 2
        assert torch.equal(got[begin:end, h], out[begin:end, h])
        assert torch.equal(state[slots[seq], h], pool[slots[seq], h])
        for a, b in [(got, out), (state, pool)]:
            assert (a.float() - b.float()).norm() < .02 * b.float().norm()
