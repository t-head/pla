#!/usr/bin/env python3
"""Kimi-K3 layer-0 real-gating coverage for the PLA KDA prefill ABI.

The fixture contains the TP8 rank-0 head slice produced from the official
Kimi-K3 checkpoint at revision f831ab66814297da540d832a5235f8e904f29d06.
Its gate tensors were computed from real token embeddings through layer-0
RMSNorm and the f_a, f_b, and beta projections.
"""

import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch

from pla.prefill.flashkdapro import flashkda_fwd


D = 128
H = 12
T = 14
LOWER_BOUND = -5.0
SCALE = D ** -0.5
TOKEN_IDS = (
    47,
    8156,
    16215,
    19624,
    472,
    3019,
    24980,
    72,
    1040,
    18,
    365,
    1772,
    4661,
    13,
)
FIXTURE = Path(__file__).with_name("kimi_k3_layer0_tp8_rank0_gate_14x12.pt")
FIXTURE_SHA256 = "87dc7c462606cd1711d5c29e63b6bba11cead733a8e6c6bca56bd03db1981ab9"
REFERENCE = (
    Path(__file__).parents[1]
    / "scripts"
    / "prefill"
    / "flashkdapro"
    / "private"
    / "test_fwd_e2e.py"
)


def _load_reference():
    spec = importlib.util.spec_from_file_location("flashkda_test_reference", REFERENCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a PPU device")
def test_kimi_k3_real_gate_prefill_matches_reference():
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA256
    gate_cpu = torch.load(FIXTURE, map_location="cpu", weights_only=True)
    assert set(gate_cpu) == {"token_ids", "g", "beta", "A_log", "dt_bias"}
    assert tuple(gate_cpu["token_ids"].tolist()) == TOKEN_IDS
    assert gate_cpu["token_ids"].dtype == torch.int32
    assert gate_cpu["g"].shape == (T, H, D)
    assert gate_cpu["beta"].shape == (T, H)
    assert gate_cpu["A_log"].shape == (H,)
    assert gate_cpu["dt_bias"].shape == (H, D)
    assert gate_cpu["g"].dtype == torch.bfloat16
    assert gate_cpu["beta"].dtype == torch.bfloat16
    assert gate_cpu["A_log"].dtype == torch.float32
    assert gate_cpu["dt_bias"].dtype == torch.float32

    generator = torch.Generator().manual_seed(20261020)
    q_cpu = (torch.randn(T, H, D, generator=generator) * 0.1).to(torch.bfloat16)
    k_cpu = (torch.randn(T, H, D, generator=generator) * 0.1).to(torch.bfloat16)
    v_cpu = (torch.randn(T, H, D, generator=generator) * 0.1).to(torch.bfloat16)
    initial_cpu = (
        torch.randn(1, H, D, D, generator=generator) * 0.01
    ).to(torch.bfloat16)

    q = q_cpu.cuda()
    k = k_cpu.cuda()
    v = v_cpu.cuda()
    gate = {
        name: tensor.cuda()
        for name, tensor in gate_cpu.items()
        if name != "token_ids"
    }
    initial = initial_cpu.cuda()
    output = torch.empty(T, H, D, dtype=torch.bfloat16, device="cuda")
    final = torch.empty(1, H, D, D, dtype=torch.bfloat16, device="cuda")

    flashkda_fwd(
        q,
        k,
        v,
        gate["g"],
        gate["beta"],
        gate["A_log"],
        gate["dt_bias"],
        output,
        SCALE,
        LOWER_BOUND,
        initial,
        final,
    )
    torch.cuda.synchronize()

    reference = _load_reference()
    expected_output, expected_final = reference.ref_fwd(
        q_cpu,
        k_cpu,
        v_cpu,
        gate_cpu["g"],
        gate_cpu["beta"],
        gate_cpu["A_log"],
        gate_cpu["dt_bias"],
        SCALE,
        LOWER_BOUND,
        initial_cpu[0],
        T,
        H,
    )
    output_error = reference.err_ratio(output.cpu(), expected_output)
    state_error = reference.err_ratio(final[0].cpu(), expected_final)
    assert output_error < reference.TOL
    assert state_error < reference.TOL


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
                    reason="requires TC02 PPU")
@pytest.mark.parametrize("cp", ["0", "2"])
@pytest.mark.parametrize("case", ["real-gate", "radix"])
def test_passive_carry_precision(monkeypatch, cp, case):
    """Check weak decay and checkpoint continuation against CPU FP64."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", cp)
    tokens = 16384
    prefix = 64 if case == "radix" else 0
    total = prefix + tokens
    heads, active, channel = (1, 0, 0) if prefix else (H, 6, 63)
    q = torch.zeros(total, heads, D, dtype=torch.bfloat16)
    q[:, active, channel] = 1
    basis = torch.ones(1, 1)
    while basis.size(0) < D:
        basis = torch.cat((torch.cat((basis, basis), 1),
                           torch.cat((basis, -basis), 1)), 0)
    keys = basis[torch.arange(total) % D].clone()
    keys[:, channel] = 0
    k = keys[:, None].expand(-1, heads, -1).to(torch.bfloat16).contiguous()
    if prefix:
        k[:prefix].zero_()
        k[:prefix, :, 1] = 1
        g = torch.full_like(q, -11.5)
        beta = torch.zeros(total, heads, dtype=torch.bfloat16)
        alog, bias = torch.zeros(heads), torch.zeros(heads, D)
    else:
        assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA256
        fixture = torch.load(FIXTURE, map_location="cpu", weights_only=True)
        order = torch.arange(total) % fixture["g"].size(0)
        g, beta = fixture["g"][order], fixture["beta"][order]
        alog, bias = fixture["A_log"], fixture["dt_bias"]

    # V and S@K vanish, isolating decay independently of PLA's repair code.
    log_decay = LOWER_BOUND * torch.sigmoid(alog[active].double().exp()
        * (g[:, active, channel].double() + bias[active, channel].double()))
    trajectory = log_decay.cumsum(0).exp()
    expected_out = torch.zeros(tokens, heads, D, dtype=torch.float64)
    expected_out[:, active, 0] = trajectory[prefix:] / (D * (1 + 1e-6))**.5
    expected_state = torch.zeros(1, heads, D, D, dtype=torch.float64)
    expected_state[0, active, 0, channel] = trajectory[-1]
    initial = torch.zeros(1, heads, D, D, device="cuda")
    initial[0, active, 0, channel] = 1
    q, k, g, beta, alog, bias = [x.cuda() for x in (q, k, g, beta, alog, bias)]
    v = torch.zeros_like(q)

    def call(start, state, tracking=False):
        output, final = torch.empty_like(v[start:]), torch.empty_like(initial)
        checkpoint = torch.empty_like(initial)
        kwargs = dict(initial_state=state, final_state=final,
                      cu_seqlens=torch.tensor([0, total - start], device="cuda", dtype=torch.int32),
                      raw_cu_seqlens=(0, total - start))
        if tracking:
            kwargs.update(track_state=checkpoint,
                          track_chunk_idx=torch.tensor([1], device="cuda", dtype=torch.int32))
        flashkda_fwd(q[start:], k[start:], v[start:], g[start:], beta[start:],
                    alog, bias, output, **kwargs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flashkda_fwd(q[start:], k[start:], v[start:], g[start:], beta[start:],
                        alog, bias, output, **kwargs)
        graph.replay()
        torch.cuda.synchronize()
        return output, final, checkpoint

    paths = [("cold_plain", *call(0, initial)[:2])]
    if prefix:
        output, final, checkpoint = call(0, initial, tracking=True)
        paths.append(("cold_tracking", output, final))
        torch.testing.assert_close(checkpoint[0, active, 0, channel].cpu().double(),
                                   trajectory[prefix - 1], atol=2e-5, rtol=2e-3)
        paths.append(("checkpoint_resume", *call(prefix, checkpoint)[:2]))
    for path, output, final in paths:
        for actual, expected in ((output[-tokens:], expected_out), (final, expected_state)):
            error = (actual.cpu().double() - expected).norm() / expected.norm().clamp_min(1e-30)
            assert error < .025, (path, float(error))
