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

    # Also exercise a full folded tile pair without a collinearity repair.
    # At t=31 the rotating key selects the same j+32 row as above.
    token = torch.arange(64, device=q.device).view(-1, 1)
    head = torch.arange(HG, device=q.device).view(1, -1)
    rotating = eye[(token + head + 1) % D].unsqueeze(0).bfloat16()
    dense = (inputs[0][:, :64], rotating, inputs[2][:, :64], g[:, :64], beta[:, :64])
    actual = _run(dense, h0)
    expected = _reference(dense, h0)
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


@torch.inference_mode(False)
def test_gdn_d64_rechecks_mutated_offsets(monkeypatch):
    import pytest

    _require_tc02()
    from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

    # Sanity mode reads offsets itself, bypassing the versioned dense cache.
    monkeypatch.delenv("PLA_SANITY_CHECK", raising=False)
    inputs = _inputs(33, torch.Generator(device="cuda").manual_seed(33))
    cu = torch.tensor([0, 33], device="cuda", dtype=torch.int32)

    def run():
        return chunk_gated_delta_rule_fwd(
            *inputs, cu_seqlens=cu, auto_cp=False, is_inference=False)[2]

    version = cu._version
    expected = run()
    assert torch.equal(expected, run())
    cu[1] = 32
    assert cu._version > version
    with pytest.raises(ValueError, match="complete unpadded sequence"):
        run()
    cu[1] = 33
    assert torch.equal(expected, run())


@torch.inference_mode()
def test_gdn_d64_return_modes():
    _require_tc02()
    from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

    rng = torch.Generator(device="cuda").manual_seed(328)
    inputs = _inputs(33, rng)
    h0 = torch.randn(1, H, D, D, device="cuda", generator=rng, dtype=torch.float32) * 0.1
    saved = h0.clone()

    def run(inference, return_state):
        result = chunk_gated_delta_rule_fwd(
            *inputs, initial_state=h0, auto_cp=False,
            is_inference=inference, output_final_state=return_state)
        assert isinstance(result, tuple) and len(result) == 5
        assert torch.equal(h0, saved)
        return result

    sums, a, output, _, state = run(False, True)
    assert state is not None and sums.numel() and a.numel()
    no_state = run(False, False)
    assert no_state[3] is None and no_state[4] is None
    for tensor, expected in zip(no_state[:3], (sums, a, output)):
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    for return_state in (False, True):
        result = run(True, return_state)
        torch.testing.assert_close(result[2], output, rtol=0, atol=0)
        for index in (0, 1, 3, 4):
            empty = result[index]
            assert empty.numel() == 0 and empty.device == output.device
            assert empty.dtype == output.dtype


@torch.inference_mode()
def test_gdn_d64_strong_decay():
    _require_tc02()
    rng = torch.Generator(device="cuda").manual_seed(100)
    for tokens in (64, 65):
        inputs = _inputs(tokens, rng)
        g, beta = inputs[3:]
        # An isolated reset inside a tile can overflow exp(g_i - g_j) above
        # the causal diagonal. Those masked values must never reach the output.
        g[:, 49] = -100.0
        beta.fill_(1.0)
        h0 = torch.randn(1, H, D, D, device="cuda", generator=rng, dtype=torch.float32) * 0.1
        expected = _reference(inputs, h0)
        actual = _run(inputs, h0)
        _report(actual, expected, case="strong_decay", tokens=tokens)
        reset = _metrics(actual[0][:, 49], expected[0][:, 49])
        assert reset["nonfinite"] == 0 and reset["rel_l2"] < REL_L2_LIMIT, reset


@torch.inference_mode()
def test_gdn_d64_alternating_keys():
    _require_tc02()
    q = torch.zeros(1, 64, HG, D, dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 0.25
    q[..., 1] = (15 ** 0.5) / 4
    q[:, 1::2, :, 1].neg_()
    v = q.new_ones(1, 64, H, D)
    v[:, 0::4] = -1
    v[:, 1::4] = -1
    g = torch.zeros(1, 64, H, device="cuda")
    inputs = q, q.clone(), v, g, torch.full_like(g, 0.9)
    _report(_run(inputs, None), _reference(inputs, None), case="alternating_keys")


@torch.inference_mode()
def test_gdn_d64_repeated_keys(monkeypatch):
    _require_tc02()
    rng = torch.Generator(device="cuda").manual_seed(521)
    for tokens in (128, 129):
        q, k, v, g, beta = _inputs(tokens, rng)
        # Only one Q/K head is collinear. Its four V heads require an
        # accurate replay, while all other heads retain their normal path.
        k[:, 1:, 7] = k[:, :1, 7].clone()
        q[:, :, 7] = k[:, :, 7]
        g[:, :, 28:32] = -0.01
        beta[:, :, 28:32] = 0.9
        inputs = q, k, v, g, beta
        h0 = torch.randn(1, H, D, D, device="cuda", generator=rng) * 0.1
        expected = _reference(inputs, h0)
        for folded in ("0", "1"):
            monkeypatch.setenv("PLA_FLASHQLA_TC02_FOLDED", folded)
            actual = _run(inputs, h0)
            _report(actual, expected, case="repeated_keys", tokens=tokens, folded=folded)
            assert _metrics(actual[1][:, 28:32], expected[1][:, 28:32])["rel_l2"] < 1e-4


def _check_repaired_heads(actual, expected, heads):
    # Score each V head independently. A single missed group must not be
    # diluted by the rest of the sequence or by the other key heads.
    for index, limit in ((0, 0.0023), (1, 1e-4)):
        def per_head(x):
            tensor = x[0].transpose(0, 1) if index == 0 else x[0]
            return tensor.index_select(0, heads).float().flatten(1)

        result, ref = per_head(actual[index]), per_head(expected[index])
        rel = (result - ref).norm(dim=1) / ref.norm(dim=1)
        assert (rel < limit).all(), (index, heads, rel)


@torch.inference_mode()
def test_gdn_d64_selective_repair(monkeypatch):
    _require_tc02()
    rng = torch.Generator(device="cuda").manual_seed(671)
    eye = torch.eye(D, device="cuda")
    for tokens in (96, 109, 1025):
        q, k, v, g, beta = _inputs(tokens, rng)
        original = k.clone()
        h0 = None if tokens == 96 else torch.randn(
            1, H, D, D, device="cuda", generator=rng, dtype=torch.float32) * 0.1
        # Four rows create exactly three successive hits. Cover the first,
        # middle and last complete tiles, then the last four rows of a tail.
        # Head 3 spans tiles and only matches at lag 4. None of its adjacent
        # keys are parallel. The other groups include anti-parallel keys.
        runs = [(0, 13, 4, 1), (3, 22, 41, 4), (13, 43, 4, 1), (21, 92, 4, 1)]
        if tokens == 109:
            runs.append((31, 105, 4, 1))
        if tokens == 1025:
            # A late hit must select FP32 from the start of this call.
            # Cross a scratch window with just one valid token remaining.
            runs.append((31, 1020, 4, 1))
            g[:, 49] = -100.0
            beta[:, 49] = 1.0
        selected = []
        for kh, start, count, period in runs:
            i = torch.arange(count, device=k.device)
            # Distinct BF16 vectors with normalized length up to rounding.
            # Matching directions have |dot| = (127/128)^2, above 0.97.
            keys = (127 / 128) * eye[kh + i % period] + 0.125 * eye[32 + i % 32]
            keys[1::2].neg_()
            k[0, start:start + count, kh] = keys.bfloat16()
            selected.extend(range(4 * kh, 4 * kh + 4))
        hit = torch.tensor(selected, device=k.device)
        other = torch.tensor([h for h in range(H) if h not in selected], device=k.device)
        inputs = q, k, v, g, beta
        expected = _reference(inputs, h0)
        for folded in (("0", "1") if tokens == 96 else ("0",)):
            monkeypatch.setenv("PLA_FLASHQLA_TC02_FOLDED", folded)
            control = _run((q, original, v, g, beta), h0)
            actual = _run(inputs, h0)
            _report(actual, expected, case="selective_repair", tokens=tokens, folded=folded)
            _check_repaired_heads(actual, expected, hit)
            for x, y, dim in ((actual[0], control[0], 2), (actual[1], control[1], 1)):
                assert torch.equal(x.index_select(dim, other), y.index_select(dim, other))
            if tokens == 1025:
                from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

                # Without a returned state the two passes share private scratch.
                # Contiguous views need not start at an aligned storage offset.
                def shift(x):
                    buf = x.new_empty(x.numel() + 1)
                    return buf[1:].view_as(x).copy_(x)

                result = chunk_gated_delta_rule_fwd(
                    *(shift(x) for x in inputs), initial_state=shift(h0), auto_cp=False,
                    is_inference=False, output_final_state=False)
                assert result[4] is None and torch.equal(result[2], actual[0])


@torch.inference_mode()
def test_gdn_d64_mixed_tile_batches(monkeypatch):
    _require_tc02()
    monkeypatch.delenv("PLA_FLASHQLA_TC02_FOLDED", raising=False)
    rng = torch.Generator(device="cuda").manual_seed(674)
    inputs = _inputs(4128, rng)
    h0 = torch.randn(1, H, D, D, device="cuda", generator=rng, dtype=torch.float32) * 0.1
    control = _run(inputs, h0)

    # Only the last four rows of tile 129 mark odd key heads. The second
    # pass at stride 128 must select FP32 for the entire affected history.
    k = inputs[1]
    k[:, -3:, 1::2].copy_(k[:, -4:-3, 1::2].clone())
    heads = torch.arange(H, device=k.device).view(HG, H // HG)
    actual = _run(inputs, h0)
    _check_repaired_heads(actual, _reference(inputs, h0), heads[1::2].flatten())
    untouched = heads[::2].flatten()
    for index, dim, dtype in ((0, 2, torch.int16), (1, 1, torch.int32)):
        x = actual[index].index_select(dim, untouched)
        y = control[index].index_select(dim, untouched)
        assert torch.equal(x.view(dtype), y.view(dtype))


@torch.inference_mode()
def test_gdn_d64_repair_unit_decay():
    _require_tc02()
    rng = torch.Generator(device="cuda").manual_seed(115)
    # Repeated unit-strength updates have no decay to hide cumulative
    # rounding in components of the incoming state orthogonal to K.
    state = ref_state = torch.randn(
        1, H, D, D, device="cuda", generator=rng, dtype=torch.float32) * 0.1
    base = _inputs(1, rng)[1]
    for _ in range(2):
        inputs = _inputs(4096, rng)
        q, k, _, g, beta = inputs
        k.copy_(base.expand_as(k))
        q[:, :, :16].copy_(k[:, :, :16])
        g.zero_()
        beta.fill_(1.0)
        out, state = _run(inputs, state)
        ref_out, ref_state = _reference(inputs, ref_state)
        assert _metrics(out, ref_out)["rel_l2"] < 0.0023
        assert _metrics(state, ref_state)["rel_l2"] < 1e-5


@torch.inference_mode()
def test_gdn_d64_repair_partial_tiles():
    _require_tc02()
    rng = torch.Generator(device="cuda").manual_seed(673)
    heads = torch.arange(H, device="cuda")
    h0 = torch.randn(1, H, D, D, device="cuda", generator=rng) * 0.1
    for tail in range(1, 16):
        # Every key head is marked in the first tile. The second tile must
        # zero-fill K and V but leave the state unchanged on padded rows.
        q, k, v, g, beta = _inputs(16 + tail, rng)
        k = F.normalize(k[:, :1].float() + 0.04 * k.float(), dim=-1).bfloat16()
        # Distinct gates across rows and heads expose fragment mix-ups.
        g[:, 16, ::3] = -100.0
        beta[:, -1, 1::3] = 1.0
        inputs = q, k, v, g, beta
        _check_repaired_heads(_run(inputs, h0), _reference(inputs, h0), heads)


@torch.inference_mode()
def test_gdn_d64_all_heads_repair_return_modes():
    _require_tc02()
    from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

    rng = torch.Generator(device="cuda").manual_seed(672)
    q, k, v, g, beta = _inputs(64, rng)
    k = F.normalize(k[:, :1].float() + 0.04 * k.float(), dim=-1).bfloat16()
    inputs = q, k, v, g, beta
    h0 = torch.randn(1, H, D, D, device="cuda", generator=rng, dtype=torch.float32) * 0.1
    saved = h0.clone()
    expected = _reference(inputs, h0)
    actual = _run(inputs, h0)
    _check_repaired_heads(actual, expected, torch.arange(H, device=q.device))
    for inference, return_state in ((False, False), (True, False), (True, True)):
        result = chunk_gated_delta_rule_fwd(
            *inputs, initial_state=h0, auto_cp=False,
            is_inference=inference, output_final_state=return_state)
        assert len(result) == 5 and torch.equal(result[2], actual[0])
        assert torch.equal(h0, saved)
        if inference:
            for index in (0, 1, 3, 4):
                empty = result[index]
                assert empty.numel() == 0 and empty.device == q.device and empty.dtype == q.dtype
        else:
            assert result[0].numel() and result[1].numel()
            assert result[3] is None and result[4] is None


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
