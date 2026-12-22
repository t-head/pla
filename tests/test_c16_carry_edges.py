# SPDX-License-Identifier: BSD-3-Clause
"""Check FP32 carry projections on the default indexed TC02 path."""
import math
import os

import pytest
import torch

from pla.prefill.flashkdapro import _C, flashkda_fwd


@pytest.mark.parametrize("tokens", [32, 2048], ids=["serial", "windows"])
@pytest.mark.parametrize("raw_beta", [-100., 0.], ids=["frozen", "orthogonal"])
def test_c16_carry_edges(monkeypatch, tokens, raw_beta):
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
            or torch.cuda.get_device_properties(0).multi_processor_count != 39):
        pytest.skip("requires a 39-CU TC02")
    for key in list(os.environ):
        if key.startswith("PLA_FLASHKDA_"):
            monkeypatch.delenv(key)

    heads = 3
    q = torch.zeros(tokens, heads, 128, device="cuda", dtype=torch.bfloat16)
    q[0, :, 0], q[0, :, 1] = 1., -1.
    k = torch.randn(q.shape, generator=torch.Generator().manual_seed(37)).to(q)
    v, gate = torch.zeros_like(q), torch.full_like(q, -100.)
    beta = torch.full((tokens, heads), raw_beta, device=q.device, dtype=q.dtype)
    alog, bias = torch.zeros(heads, device=q.device), torch.zeros(heads, 128, device=q.device)
    initial = torch.zeros(2, heads, 128, 128, device=q.device, dtype=torch.float32)
    initial[..., 0], initial[..., 1] = 1.003, 1.
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=q.device)
    idx = torch.tensor([1], dtype=torch.int32, device=q.device)
    projection = (initial[1, ..., 0].double() - 1.) / math.sqrt((2. + 1e-6) * 128.)
    decay = math.exp(-2.5)

    def run(expected, decayed):
        pool, out = initial.clone(), torch.full_like(v, float("nan"))
        before = _C._c16_launch_count()
        flashkda_fwd(q, k, v, gate, beta, alog, bias, out, state_pool=pool,
                     state_indices=idx, cu_seqlens=cu, raw_cu_seqlens=(0, tokens))
        assert _C._c16_launch_count() == before + 1
        torch.testing.assert_close(out[0].double(), expected, rtol=.02, atol=0.)
        assert torch.count_nonzero(out[1:]).item() == 0
        assert torch.equal(pool[0], initial[0])
        if decayed:
            torch.testing.assert_close(pool[1], initial[1] * decay, rtol=.02, atol=0.)
        else:
            assert torch.equal(pool[1], initial[1])
        return out[0]

    if raw_beta == -100.:
        # No writes. The query sees its own decay before projecting the carry.
        gate[0].zero_()
        run(projection * decay, True)
    else:
        # Nonparallel keys orthogonal to the live columns give a zero residual
        # even with an active update and a saturated marker in the last tile.
        k[..., :2].zero_()
        beta[-16] = 100.
        previous = run(projection, False)
        gate[1].zero_()
        assert torch.equal(run(projection, True), previous)
