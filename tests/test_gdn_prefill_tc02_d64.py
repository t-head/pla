# Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""TC02 native GDN 64x64. Run as a script with --long for 100K JSONL results."""

import argparse
import json

import torch
import torch.nn.functional as F


H, HG, D = 128, 32, 64
LENGTHS = (1, 31, 32, 33, 65, 1696, 4096)
# Synthetic operator regression limit. Model projection/logits need separate tests.
REL_L2_LIMIT = 1e-2


def _inputs(tokens, rng):
    def randn(*shape):
        return torch.randn(1, tokens, *shape, device=rng.device,
                           dtype=torch.float32, generator=rng)

    q, k = (F.normalize(randn(HG, D), dim=-1).bfloat16() for _ in range(2))
    v = randn(H, D).bfloat16()
    g = -0.02 * F.softplus(randn(H))
    beta = randn(H).sigmoid()
    return q, k, v, g, beta


def _reference(inputs, initial):
    """Sequential FP32 oracle with no matmul, TF32, or chunk approximation."""
    q, k, v, g, beta = inputs
    q = q[0].float().repeat_interleave(H // HG, dim=1) * (D ** -0.5)
    k = k[0].float().repeat_interleave(H // HG, dim=1).unsqueeze(-1)
    v = v[0].float()
    decay = g[0].exp().view(-1, H, 1, 1)
    beta = beta[0].unsqueeze(-1)
    state = q.new_zeros(H, D, D) if initial is None else initial[0].clone()
    out = torch.empty_like(v)
    for t in range(len(v)):
        state.mul_(decay[t])
        delta = beta[t] * (v[t] - (state * k[t]).sum(dim=1))
        state.addcmul_(k[t], delta.unsqueeze(1))
        out[t] = (state * q[t].unsqueeze(-1)).sum(dim=1)
    return out.unsqueeze(0), state.unsqueeze(0)


def _run(inputs, initial, scale=0.125):
    from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

    q, k, v, g, beta = inputs
    if scale == 1.0:
        q = q * 0.125  # exact power-of-two prescaling of these BF16 inputs
    cu = torch.tensor([0, q.size(1)], dtype=torch.int32, device=q.device)
    saved = None if initial is None else initial.clone()
    result = chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, scale=scale, initial_state=initial, cu_seqlens=cu,
        is_inference=False, output_final_state=True, normalize_qk=False, auto_cp=False,
    )
    assert isinstance(result, tuple) and len(result) == 5 and result[3] is None
    out, state = result[2], result[4]
    assert out.shape == v.shape and out.dtype == torch.bfloat16
    assert state.shape == (1, H, D, D) and state.dtype == torch.float32
    assert out.device == state.device == q.device and state.is_contiguous()
    if initial is not None:
        assert torch.equal(saved, initial), "dense initial state was overwritten"
    return out, state


def _metrics(actual, expected):
    assert actual.shape == expected.shape and torch.isfinite(expected).all()
    bad = (~torch.isfinite(actual)).sum().item()
    if bad:
        return dict(max_abs=None, rel_l2=None, nonfinite=bad)
    diff = actual.float() - expected
    rel = diff.norm() / expected.norm().clamp_min(1e-30)
    return dict(max_abs=diff.abs().max().item(), rel_l2=rel.item(), nonfinite=bad)


def _report(actual, expected, **case):
    stats = dict(output=_metrics(actual[0], expected[0]),
                 state=_metrics(actual[1], expected[1]),
                 first_row=_metrics(actual[0][:, 0], expected[0][:, 0]))
    print(json.dumps(dict(**case, **stats), allow_nan=False), flush=True)
    for name, values in stats.items():
        assert values["nonfinite"] == 0 and values["rel_l2"] < REL_L2_LIMIT, (case, name, values)


def _mapping_and_boundaries():
    # Use exactly representable values. Each group reads row j of the
    # nonsymmetric input, then reads the value written to row j+32 at t=31.
    eye = torch.eye(D, device="cuda")
    q = eye[:HG].expand(1, 65, HG, D).contiguous()
    k = eye[HG:].expand_as(q).contiguous()
    q[:, 31:] = k[:, 31:]
    cols = eye[HG:].repeat_interleave(H // HG, dim=0)
    labels = torch.arange(1, H + 1, device=q.device).float().view(H, 1)
    v = (cols * labels).expand(1, 65, H, D).contiguous()
    g = torch.zeros(1, 65, H, device=q.device)
    beta = torch.zeros_like(g)
    beta[:, 31] = 1
    rows = eye[:HG].repeat_interleave(H // HG, dim=0)
    h0 = (rows.unsqueeze(2) * (cols * -labels).unsqueeze(1)).unsqueeze(0)
    inputs = (q.bfloat16(), k.bfloat16(), v.bfloat16(), g, beta)
    expected = _reference(inputs, h0)
    state, pieces = h0, []
    for start, end in ((0, 31), (31, 33), (33, 65)):
        out, state = _run(tuple(x[:, start:end] for x in inputs), state)
        pieces.append(out)
    actual = torch.cat(pieces, dim=1), state
    _report(actual, expected, case="head_mapping", splits=[31, 2, 32])
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x.float(), y, rtol=0, atol=0)


def _require_tc02():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        import pytest
        pytest.skip("requires TC02")


@torch.inference_mode()
def test_gdn_d64_rejects_unsupported_inputs():
    import pytest

    _require_tc02()
    from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

    q, k, v, g, beta = _inputs(33, torch.Generator(device="cuda").manual_seed(64))
    valid = dict(q=q, k=k, v=v, g=g, beta=beta, scale=0.125, is_inference=False,
                 output_final_state=True, auto_cp=False, normalize_qk=False,
                 cu_seqlens=torch.tensor([0, 33], device="cuda", dtype=torch.int32))
    chunk_gated_delta_rule_fwd(**valid)  # Prime any cached validation signature.
    for invalid in (
        dict(v=v.repeat(1, 1, 1, 2)),
        dict(q=q.repeat(1, 1, 1, 2), k=k.repeat(1, 1, 1, 2)),
        dict(q=q[:, :, :16].contiguous(), k=k[:, :, :16].contiguous()),
        dict(q=q.half(), k=k.half(), v=v.half()),
        dict(initial_state=q.new_zeros(1, H, D, D)),
        dict(final_state_dtype=torch.bfloat16),
        dict(cu_seqlens=torch.tensor([0, 16, 33], device="cuda", dtype=torch.int32)),
    ):
        with pytest.raises(ValueError):
            chunk_gated_delta_rule_fwd(**dict(valid, **invalid))


@torch.inference_mode()
def test_gdn_d64():
    _require_tc02()
    _mapping_and_boundaries()
    rng = torch.Generator(device="cuda").manual_seed(91241639)
    for tokens in LENGTHS:
        inputs = _inputs(tokens, rng)
        h0 = torch.randn(1, H, D, D, device="cuda", generator=rng, dtype=torch.float32) * 0.1
        for initial in (None, h0):
            expected = _reference(inputs, initial)
            for scale in (0.125, 1.0):
                _report(_run(inputs, initial, scale), expected, case="single", tokens=tokens,
                        initial="zero" if initial is None else "dense", scale=scale)


@torch.inference_mode()
def _long():
    rng = torch.Generator(device="cuda").manual_seed(100000)
    state = reference_state = None
    offset = 0
    for index, tokens in enumerate([4096] * 24 + [1696]):
        inputs = _inputs(tokens, rng)
        actual = _run(inputs, state)
        expected = _reference(inputs, reference_state)
        _report(actual, expected, case="100k", block=index, start=offset, tokens=tokens)
        state, reference_state = actual[1], expected[1]
        offset += tokens
    assert offset == 100000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="also verify all 25 blocks of 100K")
    args = parser.parse_args()
    test_gdn_d64()
    if args.long:
        _long()
