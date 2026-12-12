# Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent FP64 reference for TC02 prefill, checkpoints and repair."""
import os

import pytest
import torch

from pla.prefill.flashkdapro import flashkda_fwd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires TC02 PPU",
)

requires_finite_inverse_repair = pytest.mark.skipif(
    os.environ.get("PLA_FLASHKDA_TC02_INVERSE_REPAIR") != "1",
    reason="requires PLA_FLASHKDA_TC02_INVERSE_REPAIR=1",
)


requires_fp32_prefix_repair = pytest.mark.skipif(
    os.environ.get("PLA_FLASHKDA_TC02_PREFIX_REPAIR") != "1",
    reason="requires PLA_FLASHKDA_TC02_PREFIX_REPAIR=1",
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread_reference():
    """Small FP64 token updates avoid per-operation thread-pool overhead."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _offsets(lengths):
    result = [0]
    for length in lengths:
        result.append(result[-1] + length)
    return result


def _normalize_qk(q, k):
    q, k = q.double(), k.double()
    q *= torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * q.shape[-1]**-.5
    k *= torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    return q, k


def _reference(q, k, v, initial, offsets, decay, beta=.5):
    """Independent FP64 token recurrence; inputs are normalized CPU tensors."""
    state = initial.double().clone()
    out = torch.empty_like(v)
    for seq, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        for token in range(begin, end):
            state[seq] *= decay if decay.ndim == 0 else decay[token, :, None, :]
            weight = beta[token, :, None] if isinstance(beta, torch.Tensor) and beta.ndim else beta
            delta = (v[token] - (state[seq] * k[token, :, None, :]).sum(-1)) * weight
            state[seq] += delta[:, :, None] * k[token, :, None, :]
            out[token] = (state[seq] * q[token, :, None, :]).sum(-1)
    return out, state


def _assert_relative(actual, expected, dims):
    assert torch.isfinite(actual).all()
    error = ((actual - expected).square().mean(dims).sqrt()
             / expected.square().mean(dims).sqrt().clamp_min(1e-12))
    assert torch.all(error < .025), error


def test_native_resident_precision_selector_is_removed():
    from pla.prefill.flashkdapro import _C

    q, k, v, g, out = [torch.zeros(1, 1, 128, device="cuda", dtype=torch.bfloat16)
                       for _ in range(5)]
    beta = torch.zeros(1, 1, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(1, device="cuda"), torch.zeros(1, 128, device="cuda")
    with pytest.raises(TypeError, match="incompatible function arguments"):
        _C.flashkda_fwd(q, k, v, g, beta, alog, bias, out, 128**-.5, -5.,
                       state_accum_fp32=False)


def test_measured_cp_plan_observes_environment_between_calls(monkeypatch):
    from pla.prefill.flashkdapro import _C

    offsets = [0, 315, 2392]
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)

    def plan(measured):
        return _C.flashkda_cp_plan(2392, 4, cu, raw_cu_seqlens=offsets,
                                   use_measured_schedule=measured)

    explicit = plan(False)
    if explicit["cu_count"] != 39:
        pytest.skip("measured schedule requires 39 CUs")
    automatic = plan(True)
    assert automatic["engage"] and automatic["bv"] == 64

    # Both an explicit CP default and a K2 override suppress measured routing.
    for name, value in (("PLA_FLASHKDA_CP_BV", "32"), ("PLA_FLASHKDA_K2_NOWS", "1")):
        with monkeypatch.context() as override:
            override.setenv(name, value)
            assert plan(True) == explicit
            override.setenv(name, "")
            assert plan(True) == automatic
        assert plan(True) == automatic


@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lengths", [[33, 0, 129], [1025, 0, 3072]])
def test_untracked_graph_reclassifies_saturated_beta(storage, lengths, monkeypatch):
    """A later ordinary replay must rebuild fields skipped by a repair tile."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
    torch.manual_seed(61202)
    offsets, heads = _offsets(lengths), 6
    packed = torch.randn(offsets[-1], 3, heads, 128, dtype=torch.bfloat16) * .1
    query, key = _normalize_qk(packed[:, 0], packed[:, 1])
    values = packed[:, 2].double()
    initial_cpu = (torch.randn(3, heads, 128, 128) * .05).to(storage)
    initial = initial_cpu.cuda()
    q, k, v = packed.cuda().unbind(1)
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    final = torch.empty_like(initial)
    gate = torch.full_like(out, -2.)
    beta = torch.zeros(offsets[-1], heads, device="cuda", dtype=q.dtype)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)

    def call():
        flashkda_fwd(q, k, v, gate, beta, alog, bias, out, initial_state=initial,
                     final_state=final, cu_seqlens=cu, raw_cu_seqlens=tuple(offsets))

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(-2., dtype=torch.float64)))
    for raw_beta in (0., 100., None, 0.):
        beta.fill_(0. if raw_beta is None else raw_beta)
        if raw_beta is None:
            beta[:16] = 100.
        graph.replay()
        torch.cuda.synchronize()
        weight = beta.cpu().double().sigmoid()
        expected_out, expected_state = _reference(query, key, values, initial_cpu, offsets, decay, weight)
        _assert_relative(out.cpu().double(), expected_out, (0, 2))
        _assert_relative(final.cpu().double(), expected_state, (2, 3))


@pytest.mark.parametrize("tokens", [4097, 8195])
@pytest.mark.parametrize("raw_gate", [-2., -11.5])
def test_dense_repair_unaligned_output(tokens, raw_gate):
    torch.manual_seed(61203)
    heads = 6
    q, k, v = torch.randn(tokens, 3, heads, 128, device="cuda", dtype=torch.bfloat16).unbind(1)
    gate = torch.full_like(v, raw_gate)
    beta = torch.full((tokens, heads), 100., device="cuda", dtype=v.dtype)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    state = torch.randn(1, heads, 128, 128, device="cuda") * .05
    final, track = torch.empty_like(state), torch.empty_like(state)
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    chunks = torch.ones(1, device="cuda", dtype=torch.int32)
    aligned = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    storage = torch.full((v.numel() + 4,), 19., device=v.device, dtype=v.dtype)
    unaligned = storage[2:-2].view(v.shape)
    assert unaligned.data_ptr() % 16 == 4
    expected = None
    for out in (aligned, unaligned):
        flashkda_fwd(q, k, v, gate, beta, alog, bias, out, initial_state=state,
                     final_state=final, cu_seqlens=cu, raw_cu_seqlens=(0, tokens),
                     track_state=track, track_chunk_idx=chunks)
        if expected is None:
            expected = [x.clone() for x in (out, final, track)]
        else:
            assert all(torch.equal(a, b) for a, b in zip(expected, (out, final, track)))
    assert torch.all(storage[:2] == 19.) and torch.all(storage[-2:] == 19.)


@pytest.mark.parametrize("raw_gate", [-2., -11.5, 100.])
@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("key_pattern", ["random", "constant"])
@pytest.mark.parametrize("tokens", [4097, 16387])
@pytest.mark.parametrize("tracking", [False, True])
def test_dense_repair_graph_reclassifies_live_beta(raw_gate, storage, key_pattern, tokens, tracking):
    """Graph replay must reclassify numerical risk when live beta changes."""
    torch.manual_seed(61201)
    lengths, heads = [tokens], 6
    offsets = _offsets(lengths)
    packed = torch.randn(sum(lengths), 3, heads, 128, dtype=torch.bfloat16) * .1
    if key_pattern == "constant":
        packed[:, 1] = packed[0, 1].clone()
    q, k, v = packed.cuda().unbind(1)
    query, key = _normalize_qk(packed[:, 0], packed[:, 1])
    values = packed[:, 2].double()
    initial = (torch.randn(len(lengths), heads, 128, 128) * .05).to(storage)
    state, final = initial.cuda(), torch.empty_like(initial, device="cuda")
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    if key_pattern == "constant":
        out = torch.empty(v.numel() + 1, dtype=v.dtype, device=v.device)[1:].view(v.shape)
    g = torch.full_like(out, raw_gate)
    beta = torch.zeros(sum(lengths), heads + int(key_pattern == "constant"),
                       device="cuda", dtype=torch.bfloat16)[:, :heads]
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    track = torch.empty_like(state, dtype=torch.float32)
    checkpoint = 128 if tokens == 4097 else 1024
    chunks = torch.tensor([checkpoint // 64], device="cuda", dtype=torch.int32)
    kwargs = dict(initial_state=state, final_state=final,
                  cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int32))
    if not tracking or key_pattern == "constant":
        kwargs["raw_cu_seqlens"] = tuple(offsets)
    if tracking:
        kwargs.update(track_state=track, track_chunk_idx=chunks)
    def call():
        flashkda_fwd(q, k, v, g, beta, alog, bias, out, **kwargs)
    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(raw_gate, dtype=torch.float64)))
    for raw_beta in (0., 100., 0.):
        beta.fill_(raw_beta)
        track.fill_(19.)
        graph.replay()
        torch.cuda.synchronize()
        weight = torch.sigmoid(torch.tensor(raw_beta, dtype=torch.float64))
        expected_out, expected_state = _reference(query, key, values, initial, offsets, decay, weight)
        _assert_relative(out.cpu().double(), expected_out, (0, 2))
        _assert_relative(final.cpu().double(), expected_state, (2, 3))
        if tracking:
            _, expected_checkpoint = _reference(query[:checkpoint], key[:checkpoint],
                values[:checkpoint], initial, [0, checkpoint], decay, weight)
            _assert_relative(track.cpu().double(), expected_checkpoint, (2, 3))


@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tracking", [False, True])
def test_partition_graph_reclassifies_ragged_indexed_state(storage, tracking):
    """Live offsets/slots and heterogeneous gates must preserve segment boundaries."""
    torch.manual_seed(61203)
    longest = 8195 if tracking else 16387
    lengths, heads = [0, longest, longest + 256, 3], 6
    tokens = sum(lengths)
    offsets = _offsets(lengths)
    packed = torch.randn(tokens, 3, heads, 128, dtype=torch.bfloat16) * .1
    query, key = _normalize_qk(packed[:, 0], packed[:, 1])
    values = packed[:, 2].double()
    gate = (-2. - .25 * ((torch.arange(tokens)[:, None] // 64 + torch.arange(heads)) % 3))
    gate = gate[..., None].expand(tokens, heads, 128).to(torch.bfloat16).contiguous()
    decay = torch.exp(-5. * gate.double().sigmoid())
    initial = (torch.randn(6, heads, 128, 128) * .05).to(storage)
    pool, cu = initial.cuda(), torch.tensor(offsets, device="cuda", dtype=torch.int32)
    slots = [4, 1, -1 if tracking else 0, 3]
    indices = torch.tensor(slots, device="cuda", dtype=torch.int32)
    chunks = torch.tensor([0, 16, 3, -1], device="cuda", dtype=torch.int64)
    track = torch.empty(4, heads, 128, 128, device="cuda")
    q, k, v = packed.cuda().unbind(1)
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    g = gate.cuda()
    beta = torch.full((tokens, heads), 100., device="cuda", dtype=q.dtype)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    kwargs = dict(track_state=track, track_chunk_idx=chunks) if tracking else {}
    def call():
        flashkda_fwd(q, k, v, g, beta, alog, bias, out, state_pool=pool,
            state_indices=indices, cu_seqlens=cu, raw_cu_seqlens=tuple(offsets),
            **kwargs)
    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for current_lengths, slots, checkpoints in [
        (lengths, slots, [0, 16, 3, -1]),
        ([3, longest + 256, longest, 0], [2, -1 if tracking else 0, 4, 1], [-1, 3, 16, 0]),
    ]:
        current = _offsets(current_lengths)
        pool.copy_(initial)
        cu.copy_(torch.tensor(current, dtype=cu.dtype))
        indices.copy_(torch.tensor(slots, dtype=indices.dtype))
        chunks.copy_(torch.tensor(checkpoints, dtype=chunks.dtype))
        track.fill_(19.)
        graph.replay()
        torch.cuda.synchronize()
        logical_initial = torch.stack([initial[i] if i >= 0 else torch.zeros_like(initial[0])
                                       for i in slots])
        expected_out, expected_state = _reference(query, key, values, logical_initial,
                                                  current, decay, 1.)
        _assert_relative(out.cpu().double(), expected_out, (0, 2))
        expected_pool = initial.clone()
        expected_track = torch.full_like(logical_initial, 19., dtype=torch.float64)
        for seq, (slot, chunk, begin, end) in enumerate(zip(slots, checkpoints, current, current[1:])):
            if slot >= 0:
                expected_pool[slot] = expected_state[seq].to(storage)
            if chunk == 0:
                expected_track[seq] = logical_initial[seq]
            elif 0 < chunk * 64 < end - begin:
                stop = begin + chunk * 64
                _, checkpoint = _reference(query[begin:stop], key[begin:stop], values[begin:stop],
                    logical_initial[seq:seq+1], [0, chunk * 64], decay[begin:stop], 1.)
                expected_track[seq] = checkpoint[0]
        _assert_relative(pool.cpu().double(), expected_pool.double(), (2, 3))
        if tracking:
            _assert_relative(track.cpu().double(), expected_track, (2, 3))


def test_partition_boundary_rejects_forgotten_large_carry():
    """Decay predicts forgetting, but a large FP32 carry still requires repair."""
    tokens, heads = 16387, 6
    q = torch.zeros(tokens, heads, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    q[..., 1], k[..., 0] = 100., 100.
    v = torch.full_like(q, 1e-4)
    initial = torch.zeros(1, heads, 128, 128)
    initial[..., 1] = 1e38
    gate = -2.625
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(gate, dtype=torch.float64)))
    passive = initial[0, 0, 0, 1].double() * decay**torch.arange(1, tokens + 1, dtype=torch.float64)
    expected_out = (passive * 128**-.5)[:, None, None].expand(tokens, heads, 128)
    expected_state = torch.zeros_like(initial, dtype=torch.float64)
    expected_state[..., 0] = float(v[0, 0, 0])
    expected_state[..., 1] = passive[-1]
    q, k, v = [x.cuda() for x in (q, k, v)]
    state, out = initial.cuda(), torch.empty_like(v)
    flashkda_fwd(q, k, v, torch.full_like(q, gate),
        torch.full((tokens, heads), 100., device="cuda", dtype=q.dtype),
        torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda"), out,
        initial_state=state, final_state=state, track_state=torch.empty_like(state),
        track_chunk_idx=torch.tensor([8], device="cuda", dtype=torch.int64))
    torch.cuda.synchronize()
    _assert_relative(out.cpu().double(), expected_out, (0, 2))
    _assert_relative(state.cpu().double(), expected_state, (2, 3))


@pytest.mark.parametrize("tokens", [16, 4097])
def test_contracting_identity_inverse_keeps_precision_repair(tokens):
    """L=0 and contracting carry still permit BF16 state-operand cancellation."""
    heads = 6
    q = torch.zeros(tokens, heads, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    for token in range(tokens):
        q[token, :, token % 16] = 100.
        k[token, :, token % 16] = 100.
    v = torch.full_like(q, 1e-4)
    initial = torch.full((1, heads, 128, 128), 1e-3)
    initial[..., :16] = 1.003
    query, key = _normalize_qk(q, k)
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(-4.375, dtype=torch.float64)))
    expected_out, expected_state = _reference(query, key, v.double(), initial,
                                             [0, tokens], decay, 1.)
    q, k, v = [x.cuda() for x in (q, k, v)]
    out = torch.empty_like(v)
    state, final = initial.cuda(), torch.empty_like(initial, device="cuda")
    flashkda_fwd(q, k, v, torch.full_like(q, -4.375),
        torch.full((tokens, heads), 100., dtype=q.dtype, device="cuda"),
        torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda"), out,
        initial_state=state, final_state=final,
        track_state=torch.empty_like(state),
        track_chunk_idx=torch.tensor([-1], dtype=torch.int32, device="cuda"))
    torch.cuda.synchronize()
    _assert_relative(out.cpu().double(), expected_out, (0, 2))
    _assert_relative(final.cpu().double(), expected_state, (2, 3))


def test_strong_decay_repair_avoids_prefix_underflow():
    """A block prefix may underflow while each token update stays finite."""
    torch.manual_seed(61202)
    tokens, heads = 129, 1
    q, k, v = [torch.randn(tokens, heads, 128, dtype=torch.bfloat16) * .1 for _ in range(3)]
    query, key = _normalize_qk(q, k)
    initial = torch.randn(1, heads, 128, 128) * .05
    decay = torch.exp(torch.tensor(-8., dtype=torch.float64))
    expected_out, expected_state = _reference(query, key, v.double(), initial,
                                             [0, tokens], decay, 1.)
    q, k, v = [x.cuda() for x in (q, k, v)]
    state, final = initial.cuda(), torch.empty_like(initial, device="cuda")
    g, beta = torch.full_like(q, 100.), torch.full((tokens, heads), 100., device="cuda", dtype=q.dtype)
    out, track = torch.empty_like(v), torch.empty_like(state)
    flashkda_fwd(q, k, v, g, beta, torch.zeros(heads, device="cuda"),
        torch.zeros(heads, 128, device="cuda"), out, lower_bound=-8.,
        initial_state=state, final_state=final, track_state=track,
        track_chunk_idx=torch.tensor([-1], device="cuda", dtype=torch.int32))
    torch.cuda.synchronize()
    _assert_relative(out.cpu().double(), expected_out, (0, 2))
    _assert_relative(final.cpu().double(), expected_state, (2, 3))


@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("structured", [False, True])
def test_radix_checkpoints(storage, index_dtype, structured):
    """Snapshots are request-local, write-only and independent of final storage."""
    torch.manual_seed(437)
    lengths, heads = [0, 3, 65, 130, 64, 129], 3
    offsets = _offsets(lengths)
    tokens = offsets[-1]
    q, k, v = [torch.randn(tokens, heads, 128, dtype=torch.bfloat16) * .2 for _ in range(3)]
    if structured:
        k[:] = k[0].clone()
    initial = (torch.randn(len(lengths), heads, 128, 128) * .1).to(storage)
    query, key = _normalize_qk(q, k)
    values = v.double()
    q, k, v = [x.cuda() for x in (q, k, v)]
    state = initial.cuda()
    gate, beta = torch.full_like(q, -2.), torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    output, final = torch.empty_like(v), torch.empty_like(state)
    track = torch.full(state.shape, 19., device="cuda", dtype=torch.float32)
    chunks = [0, -1, 1, 2, 1, 2**40 if index_dtype == torch.int64 else 2**30]
    idx = torch.tensor(chunks, device="cuda", dtype=index_dtype)
    kwargs = dict(initial_state=state, final_state=final,
                  cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
                  track_state=track, track_chunk_idx=idx)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    torch.cuda.synchronize()
    torch.testing.assert_close(state.cpu(), initial, atol=0, rtol=0)
    torch.testing.assert_close(track[0].cpu(), initial[0].float(), atol=0, rtol=0)
    for seq in [1, 4, 5]:
        assert torch.all(track[seq] == 19.)
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(-2., dtype=torch.float64)))
    for seq, boundary in [(2, 64), (3, 128)]:
        start = offsets[seq]
        _, expected = _reference(query[start:start + boundary], key[start:start + boundary],
            values[start:start + boundary], initial[seq:seq+1], [0, boundary], decay)
        _assert_relative(track[seq:seq+1].cpu().double(), expected, (2, 3))
        # A prefix ending here publishes the very same resident carry. Reading
        # the tracking destination must never affect outputs or final state.
        prefix_final = torch.empty_like(state[seq:seq+1])
        prefix_track = torch.empty_like(track[seq:seq+1])
        prefix_idx = torch.full((1,), -1, device="cuda", dtype=index_dtype)
        prefix_out = torch.empty_like(v[start:start+boundary])
        flashkda_fwd(q[start:start+boundary], k[start:start+boundary], v[start:start+boundary],
            gate[start:start+boundary], beta[start:start+boundary], alog, bias, prefix_out,
            initial_state=state[seq:seq+1], final_state=prefix_final,
            track_state=prefix_track, track_chunk_idx=prefix_idx)
        torch.testing.assert_close(track[seq:seq+1].to(storage), prefix_final, atol=0, rtol=0)
    saved_out, saved_final = output.clone(), final.clone()
    track.fill_(-73.)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    torch.testing.assert_close(output, saved_out, atol=0, rtol=0)
    torch.testing.assert_close(final, saved_final, atol=0, rtol=0)


@pytest.mark.parametrize("trigger", ["duplicate_k", "saturated_beta"])
@pytest.mark.parametrize("raw_gate", [-2., -11.5])
@pytest.mark.parametrize("tokens", [4097, 20492])
def test_conditioned_radix_repair_windows(monkeypatch, trigger, raw_gate, tokens):
    """Local FP32 repairs meet the independent FP64 recurrence contract."""
    torch.manual_seed(113080)
    heads, dim = 2, 128
    q, k, v = [torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16) * .1
               for _ in range(3)]
    g = torch.full_like(q, raw_gate)
    beta = torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    if trigger == "duplicate_k":
        k[1, 0].copy_(k[0, 0])
    else:
        beta[:16, 0] = 100.
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    original = torch.randn(1, heads, dim, dim, device="cuda") * .05
    query, key = _normalize_qk(q.cpu(), k.cpu())
    values = v.cpu().double()
    boundary = tokens // 128 * 64
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(raw_gate, dtype=torch.float64)))
    weights = beta.cpu().double().sigmoid()
    prefix_out, expected_checkpoint = _reference(query[:boundary], key[:boundary], values[:boundary],
        original.cpu(), [0, boundary], decay, weights[:boundary])
    suffix_out, expected_final = _reference(query[boundary:], key[boundary:], values[boundary:],
        expected_checkpoint, [0, tokens - boundary], decay, weights[boundary:])
    references = [(torch.cat((prefix_out, suffix_out)), (0, 2)),
                  (expected_final, (2, 3)), (expected_checkpoint, (2, 3))]
    initial = original.clone()
    out, final = torch.empty_like(v), torch.empty_like(initial)
    checkpoint = torch.empty_like(initial)
    indices = torch.tensor([tokens // 128], device="cuda", dtype=torch.int32)
    kwargs = dict(initial_state=initial, final_state=final,
                  cu_seqlens=torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
                  track_state=checkpoint, track_chunk_idx=indices)
    monkeypatch.setenv("PLA_FLASHKDA_TC02_REPAIR_CACHE", "0")
    flashkda_fwd(q, k, v, g, beta, alog, bias, out, **kwargs)
    for actual, (reference, dims) in zip((out, final, checkpoint), references):
        _assert_relative(actual.cpu().double(), reference, dims)
    monkeypatch.setenv("PLA_FLASHKDA_TC02_REPAIR_CACHE", "1")
    flashkda_fwd(q, k, v, g, beta, alog, bias, out, **kwargs)
    for actual, (reference, dims) in zip((out, final, checkpoint), references):
        _assert_relative(actual.cpu().double(), reference, dims)
    indices.zero_()
    flashkda_fwd(q, k, v, g, beta, alog, bias, out, **kwargs)
    torch.testing.assert_close(checkpoint, original, atol=0, rtol=0)
    # In-place state and live checkpoint indices must also survive capture.
    kwargs["final_state"] = initial
    indices.fill_(-1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, g, beta, alog, bias, out, **kwargs)
    initial.copy_(original)
    indices.fill_(tokens // 128)
    graph.replay()
    for actual, (reference, dims) in zip((out, initial, checkpoint), references):
        _assert_relative(actual.cpu().double(), reference, dims)


@pytest.mark.parametrize("trigger", ["duplicate_k", "saturated_beta"])
@pytest.mark.parametrize("tile", [0, 8, 16])
@pytest.mark.parametrize("raw_gate", [-2., -11.5])
@pytest.mark.parametrize("storage", [torch.bfloat16, torch.float32])
def test_radix_fp32_local_repair(trigger, tile, raw_gate, storage):
    """Risky first/middle/tail tiles retain the FP32 carry and checkpoint."""
    torch.manual_seed(113082)
    tokens, heads = 259, 1
    q, k, v = [torch.randn(tokens, heads, 128, device="cuda", dtype=torch.bfloat16) * .1
               for _ in range(3)]
    beta = torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    begin, end = tile * 16, min((tile + 1) * 16, tokens)
    if trigger == "duplicate_k":
        k[begin + 1].copy_(k[begin])
    else:
        beta[begin:end] = 100.
    g = torch.full_like(q, raw_gate)
    original = (torch.randn(1, heads, 128, 128, device="cuda") * .05).to(storage)
    query, key = _normalize_qk(q.cpu(), k.cpu())
    weights, values = beta.cpu().double().sigmoid(), v.cpu().double()
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(raw_gate, dtype=torch.float64)))
    expected_out, expected_final = _reference(query, key, values, original.cpu(),
                                              [0, tokens], decay, weights)
    _, expected_track = _reference(query[:128], key[:128], values[:128], original.cpu(),
                                   [0, 128], decay, weights[:128])
    out, final = torch.empty_like(v), torch.empty_like(original)
    track = torch.empty_like(original, dtype=torch.float32)
    flashkda_fwd(q, k, v, g, beta, torch.zeros(heads, device="cuda"),
        torch.zeros(heads, 128, device="cuda"), out, initial_state=original,
        final_state=final, track_state=track,
        track_chunk_idx=torch.tensor([2], device="cuda", dtype=torch.int64))
    for actual, expected, dims in ((out, expected_out, (0, 2)),
                                  (final, expected_final, (2, 3)),
                                  (track, expected_track, (2, 3))):
        _assert_relative(actual.cpu().double(), expected, dims)


def test_conditioned_radix_mixed_pool(monkeypatch):
    """Cached long repair preserves empty/short request snapshots in a live pool."""
    monkeypatch.setenv("PLA_FLASHKDA_TC02_REPAIR_CACHE", "1")
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "1")
    torch.manual_seed(113081)
    lengths, heads, dim = (0, 3, 20492), 1, 128
    offsets = tuple(_offsets(lengths))
    q, k, v = [torch.randn(offsets[-1], heads, dim, device="cuda", dtype=torch.bfloat16) * .1
               for _ in range(3)]
    k[4].copy_(k[3])
    g, beta = torch.full_like(q, -2.), torch.zeros(offsets[-1], heads, device="cuda", dtype=q.dtype)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    pool = torch.randn(4, heads, dim, dim, device="cuda") * .05
    pool.view(torch.int32)[2].reshape(-1)[:3] = torch.tensor(
        [2143289345, -2147483648, 0], device="cuda", dtype=torch.int32)
    before = pool.clone()
    slots = torch.tensor([2, 0, 3], device="cuda", dtype=torch.int32)
    boundary = lengths[-1] // 128 * 64
    track = torch.empty(3, heads, dim, dim, device="cuda")
    chunks = torch.tensor([0, 0, boundary // 64], device="cuda", dtype=torch.int64)
    query, key = _normalize_qk(q.cpu(), k.cpu())
    values, initial = v.cpu().double(), before[slots.long()].cpu()
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(-2., dtype=torch.float64)))
    expected_out, expected_final = _reference(query, key, values, initial, offsets, decay)
    _, expected_track = _reference(query[3:3+boundary], key[3:3+boundary], values[3:3+boundary],
                                   initial[2:3], [0, boundary], decay)
    out = torch.empty_like(v)
    kwargs = dict(state_pool=pool, state_indices=slots,
                  cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
                  raw_cu_seqlens=offsets, track_state=track, track_chunk_idx=chunks)

    def check():
        for seq in (1, 2):
            sl = slice(offsets[seq], offsets[seq + 1])
            _assert_relative(out[sl].cpu().double(), expected_out[sl], (0, 2))
        _assert_relative(pool[slots.long()[1:]].cpu().double(), expected_final[1:], (2, 3))
        _assert_relative(track[2:].cpu().double(), expected_track, (2, 3))
        torch.testing.assert_close(track[:2].view(torch.int32), before[slots.long()[:2]].view(torch.int32), atol=0, rtol=0)
        torch.testing.assert_close(pool[[1, 2]].view(torch.int32), before[[1, 2]].view(torch.int32), atol=0, rtol=0)

    flashkda_fwd(q, k, v, g, beta, alog, bias, out, **kwargs)
    check()
    pool.copy_(before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, g, beta, alog, bias, out, **kwargs)
    pool.copy_(before)
    graph.replay()
    check()


def test_radix_graph_pool():
    """Graph replay reads live chunk IDs, offsets and pool slots, including empty rows."""
    torch.manual_seed(438)
    heads, tokens = 3, 130
    q, k, v = [torch.randn(tokens, heads, 128, device="cuda", dtype=torch.bfloat16) * .2 for _ in range(3)]
    gate, beta = torch.full_like(q, -2.), torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    original = torch.randn(4, heads, 128, 128, device="cuda", dtype=torch.bfloat16) * .1
    pool, output = original.clone(), torch.empty_like(v)
    track = torch.empty(2, heads, 128, 128, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 65, tokens], device="cuda", dtype=torch.int32)
    slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    idx = torch.tensor([1, 0], device="cuda", dtype=torch.int64)
    kwargs = dict(state_pool=pool, state_indices=slots, cu_seqlens=cu,
                  track_state=track, track_chunk_idx=idx)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    for cut, indices in [(65, [1, 0]), (0, [0, 2]), (130, [-1, 0]), (64, [1, -2])]:
        pool.copy_(original)
        track.fill_(31.)
        cu.copy_(torch.tensor([0, cut, tokens], device="cuda", dtype=torch.int32))
        idx.copy_(torch.tensor(indices, device="cuda", dtype=torch.int64))
        slots.copy_(torch.tensor([1, 3], device="cuda", dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        actual = [x.clone() for x in (output, pool, track)]
        pool.copy_(original)
        track.fill_(31.)
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
        for value, expected in zip((output, pool, track), actual):
            torch.testing.assert_close(value, expected, atol=0, rtol=0)
        torch.testing.assert_close(pool[[0, 2]], original[[0, 2]], atol=0, rtol=0)
        for seq, (length, chunk, slot) in enumerate(zip([cut, tokens-cut], indices, [1, 3])):
            if chunk == 0:
                torch.testing.assert_close(track[seq], original[slot].float(), atol=0, rtol=0)
            elif chunk < 0 or chunk * 64 >= length:
                assert torch.all(track[seq] == 31.)


def test_radix_empty_and_validation():
    heads = 3
    q = torch.empty(0, heads, 128, device="cuda", dtype=torch.bfloat16)
    beta = torch.empty(0, heads, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    track = torch.full((2, heads, 128, 128), 19., device="cuda")
    idx = torch.tensor([0, -1], device="cuda", dtype=torch.int32)
    cu = torch.zeros(3, device="cuda", dtype=torch.int32)
    final = torch.full_like(track, 7.)
    kwargs = dict(cu_seqlens=cu,
                  track_state=track, track_chunk_idx=idx)
    flashkda_fwd(q, q, q, q, beta, alog, bias, q, final_state=final, **kwargs)
    assert torch.all(track[0] == 0.)
    assert torch.all(track[1] == 19.)
    assert torch.all(final == 0.)
    for bad in [dict(track_chunk_idx=None), dict(track_state=track.bfloat16()),
                dict(track_chunk_idx=idx.float()), dict(track_state=track.transpose(2, 3)),
                dict(track_state=track[:1]), dict(track_state=final)]:
        with pytest.raises((ValueError, RuntimeError)):
            flashkda_fwd(q, q, q, q, beta, alog, bias, q, final_state=final,
                         **(kwargs | bad))


@pytest.mark.parametrize("heads", [6, 16])
@pytest.mark.parametrize("gate_value", [-2., -15.])
def test_radix_long_prefix(heads, gate_value):
    """Long, weak-decay chains export their actual carry at a late boundary."""
    torch.manual_seed(440)
    tokens, boundary = 4097, 4032
    q, k, v = [torch.randn(tokens, heads, 128, device="cuda", dtype=torch.bfloat16) * .2 for _ in range(3)]
    gate, beta = torch.full_like(q, gate_value), torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    track = torch.empty(1, heads, 128, 128, device="cuda")
    idx = torch.tensor([boundary // 64], device="cuda", dtype=torch.int32)
    output = torch.empty_like(v)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output,
        track_state=track, track_chunk_idx=idx)
    prefix = torch.empty_like(track)
    prefix_out = torch.empty_like(v[:boundary])
    flashkda_fwd(q[:boundary], k[:boundary], v[:boundary], gate[:boundary], beta[:boundary],
        alog, bias, prefix_out, final_state=prefix,
        track_state=torch.empty_like(track), track_chunk_idx=torch.full_like(idx, -1))
    torch.testing.assert_close(track, prefix, atol=0, rtol=0)
    torch.testing.assert_close(output[:boundary], prefix_out, atol=0, rtol=0)


@pytest.mark.parametrize("input_dtype,output_dtype", [(torch.float32, torch.bfloat16),
                                                       (torch.bfloat16, torch.float32)])
@pytest.mark.parametrize("tracking", [False, True])
def test_mixed_state_storage(input_dtype, output_dtype, tracking):
    torch.manual_seed(439)
    heads, tokens = 3, 65
    q, k, v = [torch.randn(tokens, heads, 128, device="cuda", dtype=torch.bfloat16) * .2 for _ in range(3)]
    gate, beta = torch.full_like(q, -2.), torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    initial = torch.randn(4, heads, 128, 128, device="cuda").to(input_dtype) * .1
    final = torch.full_like(initial, 17., dtype=output_dtype)
    slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 0, tokens], device="cuda", dtype=torch.int32)
    output, reference = torch.empty_like(v), torch.empty_like(v)
    expected = torch.empty(2, heads, 128, 128, device="cuda")
    extra = dict(track_state=torch.empty_like(expected),
                 track_chunk_idx=torch.tensor([0, 1], device="cuda", dtype=torch.int32)) if tracking else {}
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, initial_state=initial,
        final_state=final, state_indices=slots, cu_seqlens=cu, **extra)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, reference,
        initial_state=initial[slots.long()].float(), final_state=expected,
        cu_seqlens=cu, **extra)
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    torch.testing.assert_close(final[slots.long()], expected.to(output_dtype), atol=0, rtol=0)
    assert torch.all(final[[0, 2]] == 17.)


def _check_graph_lengths(tokens, cuts, state_dtype):
    """Graph replay can move a request across the local staging boundary."""
    torch.manual_seed(231191)
    heads, dim = 3, 128
    q, k, v = [torch.randn(tokens, heads, dim, dtype=torch.bfloat16)*.2
               for _ in range(3)]
    initial = (torch.randn(2, heads, dim, dim)*.1).to(state_dtype)
    query, key = _normalize_qk(q, k)
    decay = torch.exp(-5.*torch.sigmoid(torch.tensor(-2., dtype=torch.float64)))
    values = v.double()
    q, k, v = [x.cuda() for x in (q, k, v)]
    state = initial.cuda()
    before = state.clone()
    gate = torch.full_like(q, -2.)
    beta = torch.full((tokens, heads), 32., device="cuda", dtype=torch.bfloat16)
    alog = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads, dim, device="cuda")
    output, final = torch.empty_like(v), torch.empty_like(state)
    cu = torch.tensor([0, cuts[0], tokens], device="cuda", dtype=torch.int32)
    kwargs = dict(initial_state=state, final_state=final, cu_seqlens=cu,
                  raw_cu_seqlens=(0, cuts[0], tokens), )
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    for cut in cuts:
        cu.copy_(torch.tensor([0, cut, tokens], device="cuda", dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        expected, expected_state = _reference(query, key, values, initial, (0, cut, tokens), decay, 1.)
        for actual, reference, dims in [(output.cpu().double(), expected, (0, 2)),
                                         (final.cpu().double(), expected_state, (2, 3))]:
            _assert_relative(actual, reference, dims)
        torch.testing.assert_close(state, before, atol=0, rtol=0)


def _check_serial_graph(monkeypatch, seed, lengths, replays, heads, state_dtype, packed):
    """Prepared tile offsets follow all live device lengths on Graph replay."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    torch.manual_seed(seed)
    dim, tokens = 128, sum(lengths)
    projection = torch.randn(tokens, 3, heads, dim, dtype=torch.bfloat16) * .2
    initial = (torch.randn(len(lengths), heads, dim, dim) * .1).to(state_dtype)
    query, key = _normalize_qk(projection[:, 0], projection[:, 1])
    values = projection[:, 2].double()
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(-2., dtype=torch.float64)))
    projection = projection.cuda()
    q, k, v = projection.unbind(1)
    if not packed:
        q, k, v = [x.contiguous() for x in (q, k, v)]
    gate = torch.full((tokens, heads, dim), -2., device="cuda", dtype=torch.bfloat16)
    beta = torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    state = initial.cuda()
    before = state.clone()
    output, final = torch.empty_like(v), torch.empty_like(state)

    offsets = _offsets(lengths)
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    kwargs = dict(initial_state=state, final_state=final, cu_seqlens=cu,
                  raw_cu_seqlens=tuple(offsets), )
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    for sizes in replays:
        current = _offsets(sizes)
        cu.copy_(torch.tensor(current, device="cuda", dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        expected, expected_state = _reference(query, key, values, initial, current, decay)
        for actual, reference, dims in [(output.cpu().double(), expected, (0, 2)),
                                         (final.cpu().double(), expected_state, (2, 3))]:
            _assert_relative(actual, reference, dims)
        empty = torch.tensor(sizes, device="cuda") == 0
        torch.testing.assert_close(final[empty], state[empty], atol=0, rtol=0)
        torch.testing.assert_close(state, before, atol=0, rtol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("decay_exponent", [.02, .8, 1.2, 1.3, 1.4, 1.6, 2., 4., .55, .58, .6, .65])
def test_correlated_keys_guard_reference(monkeypatch, state_dtype, decay_exponent):
    """Correlated rows cross the safe-screen margin and the original risk gate."""
    import math
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    torch.manual_seed(231163)
    tokens, heads, dim = 128, 3, 128
    key = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    key[:, :, 0] = math.sqrt(.75)
    for t in range(tokens): key[t, :, 1+t%16] = .5
    query = torch.randn(tokens, heads, dim, dtype=torch.bfloat16)*.2
    value = torch.randn_like(query)*.2
    raw = torch.tensor(math.log(decay_exponent/(5.-decay_exponent)), dtype=torch.bfloat16)
    decay = torch.exp(-5.*torch.sigmoid(raw.double()))
    state = (torch.randn(1, heads, dim, dim)*.1).to(state_dtype)
    q, k = _normalize_qk(query, key)
    expected, states = _reference(q, k, value.double(), state, (0, tokens), decay)
    expected_state = states[0]
    query, key, value, state = [x.cuda() for x in [query, key, value, state]]
    gate = torch.full_like(query, float(raw))
    beta = torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    alog = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads, dim, device="cuda")
    output, final = torch.empty_like(value), torch.empty_like(state)
    kwargs = dict(initial_state=state, final_state=final,
                  cu_seqlens=torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
                  raw_cu_seqlens=(0, tokens))
    flashkda_fwd(query, key, value, gate, beta, alog, bias, output, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(query, key, value, gate, beta, alog, bias, output, **kwargs)
    graph.replay(); torch.cuda.synchronize()
    for actual, reference, dims in [(output.cpu().double(), expected, (0, 2)),
                                     (final[0].cpu().double(), expected_state, (1, 2))]:
        _assert_relative(actual, reference, dims)


def _make_guard_pattern_tile(pattern, dim=128):
    """Build a 16-token key and raw-beta tile exercising each branch of the inverse guard."""
    gen = torch.Generator().manual_seed(20261207)
    if pattern == "conv4_well_conditioned":
        raw_k = torch.randn(19, dim, generator=gen)
        k_tile = ((raw_k[:-3] + raw_k[1:-2] + raw_k[2:-1] + raw_k[3:]) * 0.25).to(torch.bfloat16)
        b_tile = torch.full((16,), 1.5, dtype=torch.bfloat16)
    elif pattern == "rank1_first_order":
        k_tile = torch.ones(16, dim, dtype=torch.bfloat16)
        k_tile[1::2, 0] = -1.0
        b_tile = torch.full((16,), -100.0, dtype=torch.bfloat16)
        b_tile[15] = 0.0
    elif pattern == "mixed_row_high_order_ill":
        # Nonzero higher-order term on row 2 combined with ||inv[15,:]||_1 > 6 on row 15
        # verifies the higher-order exemption is reduced across the whole tile, not per row.
        k_tile = torch.ones(16, dim, dtype=torch.bfloat16)
        k_tile[1::2, 0] = -1.0
        b_tile = torch.full((16,), -100.0, dtype=torch.bfloat16)
        b_tile[1] = 0.0
        b_tile[2] = 0.0
        b_tile[15] = 0.0
    else:
        assert pattern == "dense_ill_conditioned"
        k_tile = (torch.ones(16, dim) * 0.98 + torch.randn(16, dim, generator=gen) * 0.02).to(torch.bfloat16)
        b_tile = torch.full((16,), -2.5, dtype=torch.bfloat16)
        b_tile[15] = 4.5
    return k_tile, b_tile


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "pattern",
    [
        "conv4_well_conditioned",
        pytest.param("mixed_row_high_order_ill", marks=requires_finite_inverse_repair),
        pytest.param("dense_ill_conditioned", marks=requires_finite_inverse_repair),
    ],
)
def test_inverse_conditioning_guard_patterns(monkeypatch, state_dtype, pattern):
    """Direct FP32 inverse guard admits well-conditioned Conv1d keys and still repairs ill-conditioned tiles."""
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    torch.manual_seed(20261207)
    tokens, heads, dim = 128, 3, 128
    raw_gate = -5.0
    k_tile, b_tile = _make_guard_pattern_tile(pattern, dim)
    key = k_tile.unsqueeze(1).expand(16, heads, dim).repeat(tokens // 16, 1, 1).contiguous()
    beta_cpu = b_tile.unsqueeze(1).expand(16, heads).repeat(tokens // 16, 1).contiguous()
    query = (torch.randn(tokens, heads, dim) * 0.2).to(torch.bfloat16)
    value = (torch.randn(tokens, heads, dim) * 0.2).to(torch.bfloat16)
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(raw_gate, dtype=torch.float64)))
    weight = torch.sigmoid(beta_cpu.double())
    state = (torch.randn(1, heads, dim, dim) * 0.1).to(state_dtype)
    q, k = _normalize_qk(query, key)

    # Validate each fixture against the exact tile conditioning predicate.
    k0 = k[:16, 0].float()
    c = decay.float() ** torch.arange(16, dtype=torch.float32)
    gram = torch.tril((k0 * c[:, None]) @ (k0 / c[:, None]).t(), -1) * weight[:16, 0].float()[:, None]
    eye = torch.eye(16)
    inv = torch.linalg.inv(eye + gram)
    l2_norm = (gram @ gram).abs().sum(1).max().item()
    inv_norm = inv.abs().sum(1).max().item()
    krow = ((eye + gram).abs().sum(1) * inv.abs().sum(1)).max().item()
    high_order = (inv - (eye - gram)).abs().sum(1).max().item()
    if pattern == "conv4_well_conditioned":
        assert l2_norm > 1.5 and inv_norm < 6.0 and krow < 64.0
    else:
        assert high_order >= 1e-5 and (inv_norm >= 6.0 or krow >= 64.0)

    expected, states = _reference(q, k, value.double(), state, (0, tokens), decay, weight)
    expected_state = states[0]
    query, key, value, state = [x.cuda() for x in (query, key, value, state)]
    gate = torch.full_like(query, raw_gate)
    beta = beta_cpu.cuda()
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    output, final = torch.empty_like(value), torch.empty_like(state)
    kwargs = dict(initial_state=state, final_state=final,
                  cu_seqlens=torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
                  raw_cu_seqlens=(0, tokens))

    def check_result():
        _assert_relative(output.cpu().double(), expected, (0, 2))
        _assert_relative(final[0].cpu().double(), expected_state, (1, 2))

    flashkda_fwd(query, key, value, gate, beta, alog, bias, output, **kwargs)
    check_result()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(query, key, value, gate, beta, alog, bias, output, **kwargs)
    output.fill_(float("nan"))
    final.fill_(float("nan"))
    graph.replay()
    check_result()


@pytest.mark.parametrize(
    "pattern,expect_repair",
    [
        ("conv4_well_conditioned", False),
        ("rank1_first_order", False),
        pytest.param("mixed_row_high_order_ill", True, marks=requires_finite_inverse_repair),
        pytest.param("dense_ill_conditioned", True, marks=requires_finite_inverse_repair),
    ],
)
def test_inverse_conditioning_guard_selection(monkeypatch, pattern, expect_repair):
    """Assert fast-path vs repair selection deterministically in both eager and Graph replay."""
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    torch.manual_seed(99)
    tokens, heads, dim = 128, 3, 128
    # Token 0 has beta=-100 (no state write) and q=[+1x64, -1x64] against FP32 initial state
    # [1.003x64, 1x64]: BF16 fast-path narrowing yields exact 0.0, whereas FP32 repair preserves ~0.00145.
    q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    q[0, :, :64] = 1.0
    q[0, :, 64:] = -1.0
    k = torch.randn(tokens, heads, dim, dtype=torch.bfloat16)
    k_tile, b_tile = _make_guard_pattern_tile(pattern, dim)
    k[16:32] = k_tile.unsqueeze(1).expand(16, heads, dim)
    v = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    beta = torch.full((tokens, heads), -100.0, dtype=torch.bfloat16)
    beta[16:32] = b_tile.unsqueeze(1).expand(16, heads)
    initial = torch.ones(1, heads, dim, dim, dtype=torch.float32)
    initial[..., :64] = 1.003

    q, k, v, beta, initial = [x.cuda() for x in (q, k, v, beta, initial)]
    gate = torch.full_like(q, -5.0)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    output, final = torch.empty_like(v), torch.empty_like(initial)
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)

    def call():
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output,
                     initial_state=initial, final_state=final,
                     cu_seqlens=cu, raw_cu_seqlens=(0, tokens))

    call()
    torch.cuda.synchronize()
    eager_probe = output[0, :, 0].abs().cpu()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    output.fill_(-99.0)
    graph.replay()
    torch.cuda.synchronize()
    graph_probe = output[0, :, 0].abs().cpu()

    for probe in (eager_probe, graph_probe):
        if expect_repair:
            assert torch.all(probe > 1e-3), f"expected repair selection for {pattern}, got probe={probe}"
        else:
            assert torch.all(probe == 0.0), f"expected fast-path selection for {pattern}, got probe={probe}"


@pytest.mark.parametrize(
    "indexed,variant,state_dtype,projection",
    [
        pytest.param(False, "halves", torch.float32, "first", marks=requires_fp32_prefix_repair),
        pytest.param(True, "halves", torch.float32, "first", marks=requires_fp32_prefix_repair),
        pytest.param(True, "permuted", torch.float32, "first", marks=requires_fp32_prefix_repair),
        (True, "permuted", torch.bfloat16, "first"),
        pytest.param(False, "halves", torch.float32, "last_beta_zero", marks=requires_fp32_prefix_repair),
        pytest.param(True, "halves", torch.float32, "weak_beta", marks=requires_fp32_prefix_repair),
        pytest.param(True, "permuted", torch.float32, "later_approximate", marks=requires_fp32_prefix_repair),
        (True, "halves", torch.float32, "zero_prefix"),
        (True, "halves", torch.float32, "conv4_prefix"),
    ],
)
def test_orthogonal_prefix_preserves_fp32_state_projection(monkeypatch, indexed, variant, state_dtype, projection):
    """Check live coherent prefix queries in both eager and Graph execution."""
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    tokens, heads, dim = 128, 3, 128
    pair_count = dim // 2
    half = torch.ones(16, pair_count, dtype=torch.bfloat16)
    delta = (torch.arange(16, dtype=torch.float32) - 7.5) / 32
    if variant == "halves":
        pos = torch.arange(pair_count)
        neg = pos + pair_count
        amplitude = torch.ones(pair_count)
    else:
        permutation = (torch.arange(dim) * 73 + 19) % dim
        pos, neg = permutation[::2], permutation[1::2]
        amplitude = 2.0 ** (torch.arange(pair_count) % 3 - 1)
        half[:] = .875 + (torch.arange(pair_count) % 5) / 16
    if projection == "conv4_prefix":
        half, _ = _make_guard_pattern_tile("conv4_well_conditioned", pair_count)
    else:
        half[:, 0], half[:, 1] = 1 + delta, 1 - delta
    query = torch.empty(tokens, heads, dim, dtype=torch.bfloat16)
    query[..., pos], query[..., neg] = amplitude.to(query), -amplitude.to(query)
    key_tile = torch.empty(16, dim, dtype=torch.bfloat16)
    key_tile[:, pos], key_tile[:, neg] = half, half
    key = key_tile[:, None, :].repeat(tokens // 16, heads, 1)
    value = torch.zeros_like(query)
    state = torch.ones(1, heads, dim, dim, dtype=torch.float32)
    state[..., pos] = 1.003
    state = state.to(state_dtype)
    raw_beta = torch.zeros(tokens, heads, dtype=torch.bfloat16)
    raw_gate, probe = -5., 0
    if projection == "last_beta_zero":
        raw_beta[15::16] = -100.
    elif projection == "weak_beta":
        raw_beta.fill_(-6.)
    elif projection == "later_approximate":
        probe = 7
        query[:probe].zero_()
        query[probe, :, neg[0]] = -amplitude[0] * (1 - 2**-8)
    elif projection == "zero_prefix":
        # A later probe detects an erroneous whole-head repair driven by the
        # zero Q rows in the first tile. Keep exact unit decay and zero beta.
        probe, raw_gate = 16, -100.
        query[:probe].zero_()
        raw_beta.fill_(-100.)

    if projection in ("zero_prefix", "conv4_prefix"):
        # An orthogonal Conv4 query probes whether the coherence screen kept
        # the existing fast path, whose BF16 operands erase this small output.
        expected = torch.zeros_like(value[probe].double())
    else:
        q_norm, k_norm = _normalize_qk(query[:probe + 1], key[:probe + 1])
        decay = torch.exp(-5. * torch.sigmoid(torch.tensor(raw_gate, dtype=torch.float64)))
        expected, _ = _reference(q_norm, k_norm, value[:probe + 1].double(), state,
                                 (0, probe + 1), decay, raw_beta[:probe + 1].double().sigmoid())
        expected = expected[probe]
        if state_dtype == torch.float32:
            assert expected.min() > .001
        else:
            assert expected.abs().max() < 1e-10

    q, k, v = [x.cuda() for x in (query, key, value)]
    g, beta = torch.full_like(q, raw_gate), raw_beta.cuda()
    alog = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads, dim, device="cuda")
    out = torch.empty_like(v)
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    initial = state.cuda()
    if indexed:
        pool = torch.empty((3, heads, dim, dim), dtype=state_dtype, device="cuda")
        slots = torch.tensor([1], device="cuda", dtype=torch.int32)
        pool.fill_(-7.)
        pool[1:2].copy_(initial)
        kwargs = dict(state_pool=pool, state_indices=slots)
    else:
        kwargs = dict(initial_state=initial, final_state=torch.empty_like(initial))

    def call():
        flashkda_fwd(q, k, v, g, beta, alog, bias, out, cu_seqlens=cu,
                     raw_cu_seqlens=(0, tokens), **kwargs)

    def check():
        torch.testing.assert_close(out[probe].cpu().double(), expected, rtol=.025, atol=2e-6)
        if indexed:
            assert torch.all(pool[0] == -7.) and torch.all(pool[2] == -7.)
        else:
            torch.testing.assert_close(initial.cpu(), state, rtol=0, atol=0)

    call()
    check()
    if indexed:
        pool[1:2].copy_(initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    if indexed:
        pool[1:2].copy_(initial)
    out.fill_(float("nan"))
    graph.replay()
    check()


@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_fp32_prefix_repair_configuration(monkeypatch, setting):
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    monkeypatch.setenv("PLA_FLASHKDA_TC02_INVERSE_REPAIR", "1")
    if setting is None:
        monkeypatch.delenv("PLA_FLASHKDA_TC02_PREFIX_REPAIR", raising=False)
    else:
        monkeypatch.setenv("PLA_FLASHKDA_TC02_PREFIX_REPAIR", setting)
    tokens, heads, dim = 128, 3, 128
    query_cpu = torch.ones(tokens, heads, dim, dtype=torch.bfloat16)
    query_cpu[..., 64:] = -1.
    half = torch.ones(16, 64, dtype=torch.bfloat16)
    delta = (torch.arange(16) - 7.5) / 32
    half[:, 0], half[:, 1] = 1. + delta, 1. - delta
    key_cpu = torch.cat((half, half), 1)[:, None].repeat(tokens // 16, heads, 1)
    value_cpu = torch.zeros_like(query_cpu)
    initial_cpu = torch.ones(1, heads, dim, dim, dtype=torch.float32)
    initial_cpu[..., :64] = 1.003
    q_norm, k_norm = _normalize_qk(query_cpu[:1], key_cpu[:1])
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(-5., dtype=torch.float64)))
    expected, _ = _reference(q_norm, k_norm, value_cpu[:1].double(), initial_cpu,
                              (0, 1), decay, torch.full((1, heads), -6., dtype=torch.float64).sigmoid())
    assert expected.min() > .001
    query, key, value, initial = [tensor.cuda() for tensor in (query_cpu, key_cpu, value_cpu, initial_cpu)]
    gate = torch.full_like(query, -5.)
    beta = torch.full((tokens, heads), -6., device="cuda", dtype=torch.bfloat16)
    alog = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads, dim, device="cuda")
    output, final = torch.empty_like(value), torch.empty_like(initial)
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)

    def call():
        flashkda_fwd(query, key, value, gate, beta, alog, bias, output,
                     initial_state=initial, final_state=final,
                     cu_seqlens=cu, raw_cu_seqlens=(0, tokens))

    def check(enabled):
        reference = expected[0] if enabled else torch.zeros_like(expected[0])
        torch.testing.assert_close(output[0].cpu().double(), reference, rtol=.025, atol=2e-6)
        torch.testing.assert_close(initial.cpu(), initial_cpu, rtol=0, atol=0)
        assert torch.isfinite(final).all()

    enabled = setting == "1"
    call()
    check(enabled)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    monkeypatch.setenv("PLA_FLASHKDA_TC02_PREFIX_REPAIR", "0" if enabled else "1")
    output.fill_(float("nan"))
    final.fill_(float("nan"))
    graph.replay()
    check(enabled)
    call()
    check(not enabled)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_short_repair_cache_graph_lengths(state_dtype):
    _check_graph_lengths(17, (3, 4, 1, 5), state_dtype)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_serial_repair_graph_lengths(state_dtype):
    _check_graph_lengths(192, (96, 97, 1, 0, 191, 192), state_dtype)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("storage_offset", [0, 1])
@pytest.mark.parametrize("tokens", [1, 3, 17])
@pytest.mark.parametrize("alias", [False, True])
def test_serial_empty_state_bits(monkeypatch, state_dtype, storage_offset, tokens, alias):
    """An empty request preserves storage bits across mutable Graph offsets."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    torch.manual_seed(231136)
    heads, dim = 1, 128
    if state_dtype == torch.float32:
        integer_dtype = torch.int32
        unsigned = [0x7fc00013, 0x7f800001, 0x7f800000, 0xff800000, 0x80000000, 0x00000001]
        width = 32
    else:
        integer_dtype = torch.int16
        unsigned = [0x7fc1, 0x7f81, 0x7f80, 0xff80, 0x8000, 0x0001]
        width = 16
    signed = [x if x < (1 << (width - 1)) else x - (1 << width) for x in unsigned]
    patterns = torch.tensor(signed, dtype=integer_dtype, device="cuda")
    elements = 2 * heads * dim * dim
    raw = torch.zeros(storage_offset + elements, dtype=integer_dtype, device="cuda")
    raw[storage_offset:storage_offset + dim * dim].copy_(
        patterns.repeat((dim * dim + len(signed) - 1) // len(signed))[:dim * dim])
    initial = raw[storage_offset:storage_offset + elements].view(state_dtype).view(2, heads, dim, dim)
    before = initial.view(torch.uint8).clone()
    q, k, v = [torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device="cuda") * .2
               for _ in range(3)]
    gate = torch.full_like(q, -2.)
    beta = torch.zeros(tokens, heads, dtype=torch.bfloat16, device="cuda")
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    cu = torch.tensor([0, 0, tokens], device="cuda", dtype=torch.int32)
    output, final = torch.empty_like(v), torch.empty_like(initial)
    if alias:
        final = initial
    kwargs = dict(initial_state=initial, final_state=final, cu_seqlens=cu,
                  raw_cu_seqlens=(0, 0, tokens), )
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    for cut in (0, tokens, 0):
        initial.view(torch.uint8).copy_(before)
        cu.copy_(torch.tensor([0, cut, tokens], device="cuda", dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        empty = 0 if cut == 0 else 1
        assert torch.equal(final[empty].view(torch.uint8), before[empty])
        if not alias:
            assert torch.equal(initial.view(torch.uint8), before)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_serial_tile_prefix_graph(monkeypatch, state_dtype, packed):
    lengths = [0 if i % 5 == 0 else 16 + i % 3 for i in range(64)]
    _check_serial_graph(monkeypatch, 231137, lengths, (lengths, lengths[::-1]), 1,
                        state_dtype, packed)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_serial_repair_cache_format_graph(monkeypatch, state_dtype, packed):
    lengths = [1, 15, 17, 0]
    replays = (lengths, [17, 0, 1, 15], [0, 3, 16, 14],
               [0, 1, 2, 30], [0, 0, 0, 33], lengths)
    _check_serial_graph(monkeypatch, 231144, lengths, replays, 2,
                        state_dtype, packed)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("sequences", [65, 80, 129])
def test_serial_mixed_batch_graph(monkeypatch, state_dtype, packed, sequences):
    lengths = [0 if i % 5 == 0 else 1 + i % 33 for i in range(sequences)]
    short_mix = [1 + i % 3 for i in range(len(lengths) - 1)]
    short_mix.append(sum(lengths) - sum(short_mix))
    empty_mix = [0] * (len(lengths) - 1) + [sum(lengths)]
    replays = (lengths, lengths[::-1], short_mix, empty_mix, lengths)
    _check_serial_graph(monkeypatch, 231148, lengths, replays, 2,
                        state_dtype, packed)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("raw_gate", [-1.0, -12.0])
@pytest.mark.parametrize("raw_beta", [0.0, 8.0])
@pytest.mark.parametrize("lengths", [(0, 65, 33), (257, 0, 161)])
@pytest.mark.parametrize("indexed", [False, True])
def test_dense_weak_gate(state_dtype, raw_gate, raw_beta, lengths, indexed):
    _check_dense_weak_gate(state_dtype, raw_gate, raw_beta, lengths, indexed)


def test_indexed_h6_two_request_recurrence():
    """Check the value and key split on an uneven TC02 Kimi TP16 batch."""
    _check_dense_weak_gate(torch.float32, -12., 0., (121, 799), True, heads=6, packed=True)


@pytest.mark.parametrize("heads,lengths", [
    pytest.param(8, (3976, 26215, 2577), id="h8-long-ragged"),
    pytest.param(4, (48, 160, 174, 200, 196, 125, 173, 146, 147, 160, 153),
                 id="h4-small-batch"),
])
@pytest.mark.parametrize("forced_repair", [False, True], ids=["ordinary", "forced-repair"])
def test_indexed_tc02_prefill_overrides(monkeypatch, heads, lengths, forced_repair):
    """Cover indexed state updates on the tuned recurrence and repair paths."""
    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 39:
        pytest.skip("requires the measured 39-CU TC02 schedules")
    for name in tuple(os.environ):
        if name.startswith("PLA_FLASHKDA_"):
            monkeypatch.delenv(name)

    offsets = tuple(_offsets(lengths))
    tokens, dim = offsets[-1], 128
    rng = torch.Generator().manual_seed(61209)
    packed = (torch.randn(tokens, 3, heads, dim, generator=rng) * .12).bfloat16()
    gate_cpu = (-2. + .1 * torch.randn(tokens, heads, dim, generator=rng)).bfloat16()
    beta_cpu = (.2 * torch.randn(tokens, heads, generator=rng)).bfloat16()
    slots = list(range(2 * len(lengths) - 1, 0, -2))
    untouched = list(range(0, 2 * len(lengths) + 1, 2))
    original = .05 * torch.randn(len(slots) + len(untouched), heads, dim, dim,
                                 generator=rng, dtype=torch.float32)
    if forced_repair:
        # One saturated, duplicate-key tile selects a short request/head for repair.
        packed[0, 0, 0, :64] = 1.
        packed[0, 0, 0, 64:] = -1.
        packed[:2, 1, 0].fill_(1.)
        packed[0, 2, 0].zero_()
        beta_cpu[0, 0] = 100.
        gate_cpu[0, 0].fill_(-5.)
        original[slots[0], 0].fill_(1.)
        original[slots[0], 0, :, :64] = 1.003

    if heads == 4:
        # A request exceeds the fused recurrence scan window, so the in-place
        # indexed state uses the small-batch classifier and striped repair.
        query, key = _normalize_qk(packed[:, 0], packed[:, 1])
        decay = (-5. * gate_cpu.double().sigmoid()).exp()
        expected_out, expected_state = _reference(
            query, key, packed[:, 2].double(), original[slots], offsets, decay,
            beta_cpu.double().sigmoid())
    if forced_repair:
        scale = dim ** -.5 / (dim + 1e-6) ** .5
        first_decay = (-5. * gate_cpu[0, 0, 0].double().sigmoid()).exp()
        probe = (original[slots[0], 0, 0, 0].double() - 1.) * 64 * first_decay * scale

    # Keep the ordinary token stride, which bypasses the contiguous-only CP schedule.
    q, k, v = packed.cuda().unbind(1)
    assert q.stride() == k.stride() == v.stride() == (3 * heads * dim, dim, 1)
    gate, beta, initial = gate_cpu.cuda(), beta_cpu.cuda(), original.cuda()
    pool = initial.clone()
    output = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    indices = torch.tensor(slots, dtype=torch.int32, device="cuda")
    cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")

    def call():
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output, state_pool=pool,
                     state_indices=indices, cu_seqlens=cu, raw_cu_seqlens=offsets)

    def reset():
        pool.copy_(initial)
        output.fill_(float("nan"))

    def collect():
        out, state = output.cpu(), pool.cpu()
        assert torch.isfinite(out).all() and torch.isfinite(state).all()
        assert torch.equal(state[untouched], original[untouched])
        assert (state[slots] != original[slots]).flatten(1).any(1).all()
        if forced_repair:
            torch.testing.assert_close(out[0, 0].double(), probe.expand(dim), rtol=.025, atol=2e-6)
        if heads == 4:
            for seq, (begin, end) in enumerate(zip(offsets, offsets[1:])):
                _assert_relative(out[begin:end].double(), expected_out[begin:end], (0, 2))
                _assert_relative(state[slots[seq]].double(), expected_state[seq], (1, 2))
        return out, state

    reset()
    call()
    eager = collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    reset()
    graph.replay()
    assert all(torch.equal(a, b) for a, b in zip(eager, collect()))

    if heads == 8:
        # Compare the automatic BV16 path with the established BV32/DK1 path.
        monkeypatch.setenv("PLA_FLASHKDA_K2_DVSPLIT", "32")
        reset()
        call()
        assert all(torch.equal(a, b) for a, b in zip(eager, collect()))


def _check_dense_weak_gate(state_dtype, raw_gate, raw_beta, lengths, indexed,
                           *, heads=5, packed=False):
    torch.manual_seed(231123)
    dim = 128
    total = sum(lengths)
    q, k, v = [torch.randn(total, heads, dim, dtype=torch.bfloat16) * .2 for _ in range(3)]
    gate = torch.full_like(q, raw_gate)
    beta = torch.full((total, heads), raw_beta, dtype=torch.bfloat16)
    a_log, dt_bias = torch.zeros(heads), torch.zeros(heads, dim)
    initial = torch.randn(len(lengths), heads, dim, dim).to(state_dtype) * .1
    initial_before = initial.clone()
    q64, k64 = _normalize_qk(q, k)
    v64 = v.double()
    decay = (-5. * gate.double().sigmoid()).exp()
    beta64 = beta.double().sigmoid()
    offsets = _offsets(lengths)
    expected_out, expected_state = _reference(q64, k64, v64, initial, offsets, decay, beta64)
    q, k, v, gate, beta, a_log, dt_bias, initial = [
        x.cuda() for x in (q, k, v, gate, beta, a_log, dt_bias, initial)]
    if packed:
        # The serving path passes views into a shared token-strided QKV buffer.
        q, k, v = torch.stack((q, k, v), dim=1).unbind(1)
    out, final = torch.empty_like(v), torch.empty_like(initial)
    kwargs = dict(cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
                  raw_cu_seqlens=tuple(offsets), )

    def check_result(final_state):
        actual_out, actual_state = out.cpu().double(), final_state.cpu().double()
        for seq, (start, end) in enumerate(zip(offsets, offsets[1:])):
            _assert_relative(actual_state[seq], expected_state[seq], (1, 2))
            if start < end:
                _assert_relative(actual_out[start:end], expected_out[start:end], (0, 2))
            else:
                torch.testing.assert_close(actual_state[seq], initial_before[seq].double(),
                                           atol=0, rtol=0)

    if indexed:
        pool = torch.randn(6, heads, dim, dim, device="cuda", dtype=state_dtype)
        used_slots = (4, 2, 3)[:len(lengths)]
        unused_slots = [slot for slot in range(pool.size(0)) if slot not in used_slots]
        indices = torch.tensor(used_slots, device="cuda", dtype=torch.int32)
        pool[indices.long()] = initial
        before = pool.clone()
        kwargs.update(state_pool=pool, state_indices=indices)
        flashkda_fwd(q, k, v, gate, beta, a_log, dt_bias, out, **kwargs)
        check_result(pool[indices.long()])
        torch.testing.assert_close(pool[unused_slots], before[unused_slots], atol=0, rtol=0)
        pool.copy_(before)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flashkda_fwd(q, k, v, gate, beta, a_log, dt_bias, out, **kwargs)
        pool.copy_(before)
        out.fill_(float("nan"))
        graph.replay()
        final = pool[indices.long()]
        torch.testing.assert_close(pool[unused_slots], before[unused_slots], atol=0, rtol=0)
    else:
        flashkda_fwd(q, k, v, gate, beta, a_log, dt_bias, out,
                     initial_state=initial, final_state=final, **kwargs)
    check_result(final)
    torch.testing.assert_close(initial.cpu(), initial_before, atol=0, rtol=0)


def _check_serial_reference(monkeypatch, state_dtype, raw_gate, raw_beta,
                            correlated, tokens, graph=False, heads=16, offsets=None):
    monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
    torch.manual_seed(241202)
    dim = 128
    offsets = (0, tokens) if offsets is None else offsets
    # Identical heads keep the long-window independent CPU reference small.
    reference_heads = 1 if graph else heads
    q, k, v = [torch.randn(tokens, reference_heads, dim, dtype=torch.bfloat16) * .2
               for _ in range(3)]
    if correlated:
        # Correlation straddles C16 boundaries; neither half has duplicate rows.
        pairs = tokens // 32
        key = k[:pairs * 32].view(pairs, 32, reference_heads, dim)
        key[:, 16:] = key[:, :16] + key[:, 16:] * .01
    query, key = _normalize_qk(q, k)
    initial = (torch.randn(len(offsets) - 1, reference_heads, dim, dim) * .1).to(state_dtype)
    decay = (-5. * torch.tensor(raw_gate, dtype=torch.float64).sigmoid()).exp()
    weight = torch.tensor(raw_beta, dtype=torch.float64).sigmoid()
    expected_out, expected_state = _reference(query, key, v.double(), initial,
                                               offsets, decay, weight)
    initial = initial.expand(-1, heads, -1, -1).contiguous()
    q, k, v = [x.expand(-1, heads, -1).contiguous().cuda() for x in (q, k, v)]
    gate = torch.full_like(q, raw_gate)
    beta = torch.full((tokens, heads), raw_beta, device="cuda", dtype=q.dtype)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    out, state = torch.empty_like(v), initial.cuda()
    final = torch.empty_like(state)
    kwargs = {} if len(offsets) == 2 else dict(
        cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
        raw_cu_seqlens=offsets)

    def call():
        flashkda_fwd(q, k, v, gate, beta, alog, bias, out,
                     initial_state=state, final_state=final, **kwargs)

    call()
    replay = None
    if graph:
        replay = torch.cuda.CUDAGraph()
        with torch.cuda.graph(replay):
            call()
    for scale in ((1., .5) if graph else (1.,)):
        if scale != 1.:
            state.mul_(scale)
            v.mul_(scale)
        if replay is not None:
            replay.replay()
        actual = out.cpu().double()
        for begin, end in zip(offsets, offsets[1:]):
            if end > begin:
                _assert_relative(actual[begin:end], expected_out[begin:end] * scale, (0, 2))
        _assert_relative(final.cpu().double(), expected_state * scale, (2, 3))
        torch.testing.assert_close(state.cpu(), initial * scale, atol=0, rtol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("boundary", [16, 32])
def test_cross_c16_cancellation(monkeypatch, state_dtype, boundary):
    """Cross-C16 cancellation retains the small output residual."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    tokens, heads, dim = 1024, 12, 128
    q = torch.zeros(tokens, 1, dim, dtype=torch.bfloat16)
    k = torch.ones_like(q)
    k[1::2, :, 0] = -1
    k[boundary - 1] = 1
    k[boundary, :, -26:] = -1
    q[boundary, :, :64] = 1
    q[boundary, :, 64:] = -1
    v = torch.zeros_like(q)
    v[boundary - 1, :, 0] = 362.
    v[boundary, :, 0] = 107.5
    beta_cpu = torch.full((tokens, 1), -100., dtype=torch.bfloat16)
    beta_cpu[boundary - 1] = 0.
    beta_cpu[boundary] = 2.
    query, key = _normalize_qk(q, k)
    decay = (-5. * torch.tensor(-32., dtype=torch.float64).sigmoid()).exp()
    expected_out, expected_state = _reference(
        query, key, v.double(), torch.zeros(1, 1, dim, dim), [0, tokens],
        decay, beta_cpu.double().sigmoid())
    q, k, v = [x.expand(-1, heads, -1).contiguous().cuda() for x in (q, k, v)]
    gate = torch.full_like(q, -32.)
    beta = beta_cpu.expand(-1, heads).contiguous().cuda()
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    out = torch.empty_like(v)
    final = torch.empty(1, heads, dim, dim, device="cuda", dtype=state_dtype)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, out, final_state=final)
    actual_out, actual_state = out.cpu().double(), final.cpu().double()
    assert torch.count_nonzero(actual_out[..., 1:]) == 0
    assert torch.count_nonzero(actual_state[:, :, 1:]) == 0
    _assert_relative(actual_out[..., 0], expected_out[:, :, 0].expand(-1, heads), (0,))
    _assert_relative(actual_state[0, :, 0], expected_state[0, :, 0].expand(heads, -1), (1,))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("raw_gate", [-2., -8., -12.])
@pytest.mark.parametrize("raw_beta", [0., 8.])
@pytest.mark.parametrize("correlated", [False, True])
@pytest.mark.parametrize("tokens", [1025, 4097])
def test_serial_weak_gate_reference(monkeypatch, state_dtype, raw_gate, raw_beta,
                                    correlated, tokens):
    """Serial prefill must meet the FP64 output and state contract."""
    _check_serial_reference(monkeypatch, state_dtype, raw_gate, raw_beta, correlated, tokens)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("correlated", [False, True])
def test_long_serial_reference(monkeypatch, state_dtype, correlated):
    """Long serial recurrence preserves precision and consumes live Graph inputs."""
    _check_serial_reference(monkeypatch, state_dtype, -12., 8., correlated, 102401, graph=True)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("correlated", [False, True])
@pytest.mark.parametrize("raw_beta", [8., 100.])
def test_serial_ragged_reference(monkeypatch, state_dtype, correlated, raw_beta):
    """C16 tails and empty requests keep their sequence-local states."""
    _check_serial_reference(monkeypatch, state_dtype, -12., raw_beta, correlated, 4097,
                            heads=6, offsets=(0, 1025, 1025, 4097))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("empty_first", [False, True])
@pytest.mark.parametrize("tokens", [256, 102400])
def test_long_serial_empty_state(monkeypatch, state_dtype, empty_first, tokens):
    """Serial recurrence keeps empty public state bits on Graph replay."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
    torch.manual_seed(231219)
    heads, dim = 16, 128
    offsets = (0, 0 if empty_first else tokens, tokens)
    projection = torch.randn(tokens, 3, heads, dim, device="cuda", dtype=torch.bfloat16)*.2
    q, k, v = projection.unbind(1)
    gate, beta = torch.full_like(q, -2.), torch.zeros(tokens, heads, device="cuda", dtype=q.dtype)
    initial = torch.randn(2, heads, dim, dim, device="cuda", dtype=state_dtype)*.1
    word = torch.int32 if state_dtype == torch.float32 else torch.int16
    empty = 0 if empty_first else 1
    patterns = [0, -2147483648, 2143289345, 2139095040] if word == torch.int32 else [0, -32768, 32705, 32640]
    initial.view(word)[empty].reshape(-1)[:4] = torch.tensor(patterns, device="cuda", dtype=word)
    before = initial.view(word).clone()
    final = torch.full_like(initial, 7.)
    output = torch.empty_like(v, memory_format=torch.contiguous_format)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    kwargs = dict(initial_state=initial, final_state=final,
                  cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
                  raw_cu_seqlens=offsets)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, gate, beta, alog, bias, output, **kwargs)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    torch.testing.assert_close(final.view(word)[empty], before[empty], atol=0, rtol=0)
    torch.testing.assert_close(initial.view(word), before, atol=0, rtol=0)


@pytest.mark.parametrize("raw_gate", [-6., -9., -11.5, -14.])
@pytest.mark.parametrize("suffix", [257, 4097, 16384])
@pytest.mark.parametrize("cp", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_radix_resume_passive_state(monkeypatch, suffix, cp, raw_gate, packed, inplace,
                                   heads=1, raw_beta=0.):
    """A state component outside the key span must still decay after a cache hit."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", "2" if cp else "0")
    prefix, dim = 64, 128
    tokens = prefix + suffix
    q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    q[..., 0] = 1
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    k[:prefix, :, 1] = 1
    basis = torch.ones(1, 1)
    while basis.shape[0] < dim:
        basis = torch.cat((torch.cat((basis, basis), 1),
                           torch.cat((basis, -basis), 1)), 0)
    # Distinct rows lose their common column: pairs overlap and have nonzero
    # dot products, but cannot observe the live state in column zero.
    k[prefix:, 0, 1:] = basis[torch.arange(suffix) % dim, 1:]
    initial = torch.zeros(1, heads, dim, dim, device="cuda")
    initial[0, :, 0, 0] = 1
    if packed:
        q, k, v = torch.stack((q, k, v), dim=1).cuda().unbind(1)
    else:
        q, k, v = [x.cuda() for x in (q, k, v)]
    gate = torch.full_like(q, raw_gate)
    beta = torch.full((tokens, heads + int(packed)), raw_beta,
                      device="cuda", dtype=torch.bfloat16)[:, :heads]
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda")
    checkpoint = torch.empty_like(initial)
    cold_out, cold_final = torch.empty_like(v), torch.empty_like(initial)
    flashkda_fwd(q, k, v, gate, beta, alog, bias, cold_out,
        initial_state=initial, final_state=cold_final,
        track_state=checkpoint, track_chunk_idx=torch.tensor([1], device="cuda", dtype=torch.int32))

    # V and every projection of S onto K are exactly zero. The independent
    # CPU FP64 recurrence therefore reduces to a scalar exponential.
    log_decay = -5. * torch.tensor(raw_gate, dtype=torch.float64).sigmoid()
    expected_state = torch.zeros_like(initial, device="cpu", dtype=torch.float64)
    expected_state[0, :, 0, 0] = (tokens * log_decay).exp()
    expected_out = torch.zeros(suffix, heads, dim, dtype=torch.float64)
    expected_out[:, :, 0] = (torch.arange(prefix + 1, tokens + 1, dtype=torch.float64)
                            * log_decay).exp()[:, None] / (dim * (1 + 1e-6))**.5
    torch.testing.assert_close(checkpoint[0, :, 0, 0].cpu().double(),
                               (prefix * log_decay).exp().expand(heads), atol=2e-5, rtol=2e-3)
    _assert_relative(cold_out[prefix:].cpu().double(), expected_out, (0, 2))
    _assert_relative(cold_final.cpu().double(), expected_state, (2, 3))
    output, final = torch.empty_like(v[prefix:]), torch.empty_like(initial)
    saved = checkpoint.clone()
    if inplace:
        final.copy_(checkpoint)
    kwargs = dict(initial_state=final if inplace else checkpoint, final_state=final)
    flashkda_fwd(q[prefix:], k[prefix:], v[prefix:], gate[prefix:], beta[prefix:],
                alog, bias, output, **kwargs)
    if inplace:
        final.copy_(saved)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q[prefix:], k[prefix:], v[prefix:], gate[prefix:], beta[prefix:],
                    alog, bias, output, **kwargs)
    if inplace:
        final.copy_(saved)
    graph.replay()
    torch.cuda.synchronize()
    _assert_relative(output.cpu().double(), expected_out, (0, 2))
    _assert_relative(final.cpu().double(), expected_state, (2, 3))
    torch.testing.assert_close(checkpoint, saved, atol=0, rtol=0)


@pytest.mark.parametrize("raw_gate", [-11.5, -14.])
@pytest.mark.parametrize("inplace", [False, True])
def test_untracked_mma_preserves_passive_carry(monkeypatch, raw_gate, inplace):
    # Saturation selects dense FP32 MMA while K cannot observe the live carry.
    test_radix_resume_passive_state(monkeypatch, 16384, False, raw_gate, True,
                                   inplace, heads=6, raw_beta=100.)


@pytest.mark.parametrize("tracking", [False, True])
@pytest.mark.parametrize("offset", [1, 2, 4, 8])
def test_output_offset_view(monkeypatch, tracking, offset):
    """Offset output views preserve alignment safety, padding and Graph replay."""
    monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
    torch.manual_seed(261130)
    tokens, heads = 137, 3
    q, k, v = [torch.randn(tokens, heads, 128, device="cuda", dtype=torch.bfloat16)
               for _ in range(3)]
    g, beta = torch.full_like(q, -2.), torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16)
    alog, bias = torch.zeros(heads, device="cuda"), torch.zeros(heads, 128, device="cuda")
    initial = torch.randn(1, heads, 128, 128, device="cuda") * .1
    final = torch.empty_like(initial)
    cu = torch.tensor([0, 129], device="cuda", dtype=torch.int32)
    kwargs = dict(initial_state=initial, final_state=final, cu_seqlens=cu,
                  raw_cu_seqlens=(0, 129), )
    if tracking:
        kwargs.update(track_state=torch.empty_like(initial),
                      track_chunk_idx=torch.tensor([1], device="cuda", dtype=torch.int32))
    expected = torch.full_like(v, -11)
    flashkda_fwd(q, k, v, g, beta, alog, bias, expected, **kwargs)
    expected_final = final.clone()
    expected_track = kwargs["track_state"].clone() if tracking else None
    storage = torch.full((v.numel() + offset + 8,), -11, device="cuda", dtype=v.dtype)
    output = storage[offset:offset + v.numel()].view_as(v)
    flashkda_fwd(q, k, v, g, beta, alog, bias, output, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(q, k, v, g, beta, alog, bias, output, **kwargs)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    torch.testing.assert_close(final, expected_final, atol=0, rtol=0)
    if tracking:
        torch.testing.assert_close(kwargs["track_state"], expected_track, atol=0, rtol=0)
    assert torch.all(storage[:offset] == -11) and torch.all(storage[offset + v.numel():] == -11)


def _assert_tile_flags_k1_guard(monkeypatch, k_tile, b_tile, raw_gate, dim):
    """Deterministically assert that (k_tile, b_tile, raw_gate) triggers K1's repair guard."""
    with monkeypatch.context() as mp:
        mp.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
        mp.setenv("PLA_FLASHKDA_CP", "0")
        tokens, heads = 128, 3
        q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
        q[0, :, :64] = 1.0
        q[0, :, 64:] = -1.0
        k = torch.randn(tokens, heads, dim, dtype=torch.bfloat16)
        k[16:32] = k_tile.unsqueeze(1).expand(16, heads, dim)
        v = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
        beta = torch.full((tokens, heads), -100.0, dtype=torch.bfloat16)
        beta[16:32] = b_tile.unsqueeze(1).expand(16, heads)
        initial = torch.ones(1, heads, dim, dim, dtype=torch.float32)
        initial[..., :64] = 1.003
        q, k, v, beta, initial = [x.cuda() for x in (q, k, v, beta, initial)]
        gate = torch.full_like(q, raw_gate)
        alog = torch.zeros(heads, device="cuda")
        bias = torch.zeros(heads, dim, device="cuda")
        out = torch.empty_like(v)
        final = torch.empty_like(initial)
        cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
        flashkda_fwd(
            q, k, v, gate, beta, alog, bias, out,
            initial_state=initial, final_state=final, cu_seqlens=cu, raw_cu_seqlens=(0, tokens),
        )
        torch.cuda.synchronize()
        probe = out[0, :, 0].abs().cpu()
        assert float(probe.min()) > 5e-4, (
            f"injected tile did not trigger K1 repair guard (probe={probe.tolist()})"
        )


def _measure_cuda_ms(fn, warmup=1, iters=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def _inspect_repair(inputs, out, pool, slots, cu, offsets):
    """Run the native forward with the same indexed, in-place state as flashkda_fwd."""
    from pla.prefill.flashkdapro import _C

    counts, sparse_mma = _C._flashkda_fwd_repair_selection(
        *inputs, out, 128**-.5, -5., pool, pool, cu, slots, offsets, None, None,
    )
    assert counts is not None, "block repair was not admitted"
    return counts, sparse_mma


def test_cp_sparse_ragged_replay(monkeypatch):
    """Change live tile flags across requests without recapturing the Graph."""
    from pla.prefill.flashkdapro import _C

    monkeypatch.setenv("PLA_FLASHKDA_CP", "1")
    monkeypatch.setenv("PLA_FLASHKDA_CP_STATE_FP16", "0")
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    torch.manual_seed(61210)
    offsets = tuple(_offsets([2051, 6403]))
    tokens, heads, dim = offsets[-1], 12, 128
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    assert _C.flashkda_cp_plan(tokens, heads, cu, offsets, False)["engage"]
    q, k, v = [torch.randn(tokens, heads, dim, dtype=torch.bfloat16) * .1 for _ in range(3)]
    beta = torch.zeros(tokens, heads, dtype=torch.bfloat16)
    live_beta = beta.cuda()
    inputs = (q.cuda(), k.cuda(), v.cuda(), torch.full_like(q, -2., device="cuda"),
              live_beta, torch.zeros(heads, device="cuda"), torch.zeros(heads, dim, device="cuda"))
    slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    initial = torch.randn(4, heads, dim, dim) * .05
    before = initial.cuda()
    pool, out = before.clone(), torch.empty_like(inputs[2])
    _inspect_repair(inputs, out, pool, slots, cu, offsets)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counts, sparse_mma = _inspect_repair(inputs, out, pool, slots, cu, offsets)
    assert not sparse_mma

    query, key = _normalize_qk(q[:, :2], k[:, :2])
    values = v[:, :2].double()
    decay = torch.exp(-5. * torch.sigmoid(torch.tensor(-2., dtype=torch.float64)))
    # Flag a partial last tile, clear it, cross the dense threshold, then
    # move the sparse selection to the other side of the unaligned boundary.
    for seq, count in [(0, 1), (0, 0), (1, 13), (1, 1)]:
        beta.zero_()
        begin, end = offsets[seq:seq + 2]
        if seq == 0 and count:
            beta[end - 1, 0] = 100.
        else:
            beta[begin:begin + 16 * count, 0] = 100.
        live_beta.copy_(beta)
        pool.copy_(before)
        out.fill_(float("nan"))
        graph.replay()
        expected_counts = torch.zeros(2, heads, dtype=torch.int32)
        expected_counts[seq, 0] = count
        torch.testing.assert_close(counts.cpu(), expected_counts)
        expected_out, expected_state = _reference(
            query, key, values, initial[[3, 1], :2], offsets, decay, beta[:, :2].double().sigmoid(),
        )
        for start, stop in zip(offsets, offsets[1:]):
            _assert_relative(out[start:stop, :2].cpu().double(), expected_out[start:stop], (0, 2))
        _assert_relative(pool[[3, 1], :2].cpu().double(), expected_state, (2, 3))
        torch.testing.assert_close(pool[[0, 2]], before[[0, 2]], atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [8000, 8192])
@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("trigger", ["dense_ill_conditioned", "saturated_beta"])
def test_cp_sparse_tile_local_repair(monkeypatch, tokens, storage, trigger):
    """Sparse risky tiles on CP and serial long prefill use local FP32 tile repair."""
    from pla.prefill.flashkdapro import _C

    monkeypatch.setenv("PLA_FLASHKDA_TC02_INVERSE_REPAIR", "1" if trigger == "dense_ill_conditioned" else "0")
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    monkeypatch.setenv("PLA_FLASHKDA_CP", "1")
    monkeypatch.setenv("PLA_FLASHKDA_CP_STATE_FP16", "0")
    torch.manual_seed(20261209)
    heads, dim = 12, 128
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    plan = _C.flashkda_cp_plan(tokens, heads, cu, (0, tokens), False)
    assert plan["engage"], f"expected CP to engage for T={tokens}, H={heads}"

    q, k, v = [torch.randn(tokens, heads, dim, dtype=torch.bfloat16) * 0.1 for _ in range(3)]
    beta = torch.zeros(tokens, heads, dtype=torch.bfloat16)
    # Inject 1 risky tile on head 0 and 2 on head 3 (below dense_mma_repair threshold).
    if trigger == "dense_ill_conditioned":
        gen = torch.Generator().manual_seed(20261207)
        k_tile = (torch.ones(16, dim) * 0.98 + torch.randn(16, dim, generator=gen) * 0.02).to(torch.bfloat16)
        b_tile = torch.full((16,), -2.5, dtype=torch.bfloat16)
        b_tile[15] = 4.5
        for head, tile_idx in ((0, 77), (3, 120), (3, 305)):
            sl = slice(tile_idx * 16, (tile_idx + 1) * 16)
            k[sl, head] = k_tile
            beta[sl, head] = b_tile
    else:
        k_tile = torch.randn(16, dim, dtype=torch.bfloat16) * 0.1
        b_tile = torch.full((16,), 100.0, dtype=torch.bfloat16)
        for head, tile_idx in ((0, 77), (3, 120), (3, 305)):
            sl = slice(tile_idx * 16, (tile_idx + 1) * 16)
            k[sl, head] = k_tile
            beta[sl, head] = b_tile

    # Use weak decay (-8.0) for dense_ill_conditioned so injected tiles cross K1's inverse
    # conditioning guard (||inv||_inf ~ 9.95 >= 6.0, ||I+L||_inf * ||inv||_inf ~ 155.5 >= 64.0).
    raw_gate = -8.0 if trigger == "dense_ill_conditioned" else -2.0
    _assert_tile_flags_k1_guard(monkeypatch, k_tile, b_tile, raw_gate, dim)
    g = torch.full((tokens, heads, dim), raw_gate, dtype=torch.bfloat16)
    initial = (torch.randn(1, heads, dim, dim) * 0.05).to(storage)
    check_heads = [0, 1, 3]
    q_ref, k_ref = _normalize_qk(q[:, check_heads], k[:, check_heads])
    decay = torch.exp(-5.0 * torch.sigmoid(torch.tensor(raw_gate, dtype=torch.float64)))
    expected_out, expected_state = _reference(
        q_ref, k_ref, v[:, check_heads].double(), initial[:, check_heads],
        (0, tokens), decay, beta[:, check_heads].double().sigmoid(),
    )

    q_d, k_d, v_d, g_d, beta_d = [x.cuda() for x in (q, k, v, g, beta)]
    alog = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads, dim, device="cuda")
    pool = torch.full((3, heads, dim, dim), -7.0, device="cuda", dtype=storage)
    pool[1:2].copy_(initial.cuda())
    before = pool.clone()
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    out = torch.empty_like(v_d)

    def invoke():
        pool.copy_(before)
        flashkda_fwd(
            q_d, k_d, v_d, g_d, beta_d, alog, bias, out,
            state_pool=pool, state_indices=slots, cu_seqlens=cu, raw_cu_seqlens=(0, tokens),
        )

    def check_result():
        torch.cuda.synchronize()
        _assert_relative(out[:, check_heads].cpu().double(), expected_out, (0, 2))
        _assert_relative(pool[1:2, check_heads].cpu().double(), expected_state, (2, 3))
        torch.testing.assert_close(pool[[0, 2]], before[[0, 2]], atol=0, rtol=0)

    out.fill_(float("nan"))
    invoke()
    check_result()
    if tokens == 8000 and storage == torch.float32:
        # No host offsets. The 4096-token prefix excludes head 3's second
        # injected tile and sits exactly at the 256-tile admission floor.
        for length, expected in [(4096, [1, 0, 1]), (tokens, [1, 0, 2])]:
            pool.copy_(before)
            out.fill_(float("nan"))
            device_cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
            inputs = (q_d[:length], k_d[:length], v_d[:length], g_d[:length],
                      beta_d[:length], alog, bias)
            counts, sparse_mma = _inspect_repair(inputs, out[:length], pool, slots, device_cu, None)
            assert not sparse_mma
            assert counts[0, check_heads].tolist() == expected
            _assert_relative(out[:length, check_heads].cpu().double(), expected_out[:length], (0, 2))
        check_result()
        monkeypatch.setenv("PLA_FLASHKDA_CP", "0")
        serial_plan = _C.flashkda_cp_plan(tokens, heads, cu, (0, tokens), False)
        assert not serial_plan["engage"], "expected CP=0 to use serial path"
        out.fill_(float("nan"))
        invoke()
        check_result()
        # Time both eager calls before restoring CP for Graph capture.
        fast_ms = _measure_cuda_ms(invoke)
        with monkeypatch.context() as mp:
            mp.setenv("PLA_FLASHKDA_VALUE_GUARD", "1")
            scalar_ms = _measure_cuda_ms(invoke)
        assert fast_ms < .35 * scalar_ms, f"CP=0: {fast_ms=:.2f}, {scalar_ms=:.2f}"

    # Verify CUDA Graph capture & replay with in-place state_pool on CP path.
    monkeypatch.setenv("PLA_FLASHKDA_CP", "1")
    pool.copy_(before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashkda_fwd(
            q_d, k_d, v_d, g_d, beta_d, alog, bias, out,
            state_pool=pool, state_indices=slots, cu_seqlens=cu, raw_cu_seqlens=(0, tokens),
        )
    pool.copy_(before)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_relative(out[:, check_heads].cpu().double(), expected_out, (0, 2))
    _assert_relative(pool[1:2, check_heads].cpu().double(), expected_state, (2, 3))
    torch.testing.assert_close(pool[[0, 2]], before[[0, 2]], atol=0, rtol=0)

    # Guard against regression back to the ~34 ms scalar repair_kernel cliff.
    if storage == torch.float32:
        fast_ms = _measure_cuda_ms(lambda: (pool.copy_(before), graph.replay()))
        monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "1")
        scalar_ms = _measure_cuda_ms(
            lambda: (
                pool.copy_(before),
                flashkda_fwd(
                    q_d, k_d, v_d, g_d, beta_d, alog, bias, out,
                    state_pool=pool, state_indices=slots, cu_seqlens=cu, raw_cu_seqlens=(0, tokens),
                ),
            ),
            warmup=0,
            iters=1,
        )
        assert fast_ms < scalar_ms * 0.35, (
            f"expected local_recurrence fast path (got fast={fast_ms:.2f}ms vs scalar={scalar_ms:.2f}ms)"
        )


@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("trigger", ["dense_ill_conditioned", "saturated_beta"])
@pytest.mark.parametrize("mode", ["cp_fp16_varlen", "fixed_len"])
def test_cp_sparse_tile_non_padded_mma_repair(monkeypatch, storage, trigger, mode):
    """Non-padded_raw routes sparse risky heads through sparse MMA repair in eager and Graph."""
    from pla.prefill.flashkdapro import _C

    monkeypatch.setenv("PLA_FLASHKDA_TC02_INVERSE_REPAIR", "1" if trigger == "dense_ill_conditioned" else "0")
    monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "0")
    monkeypatch.setenv("PLA_FLASHKDA_CP", "1" if mode == "cp_fp16_varlen" else "0")
    monkeypatch.setenv("PLA_FLASHKDA_CP_STATE_FP16", "1" if mode == "cp_fp16_varlen" else "0")
    for k_env in ("PLA_FLASHKDA_K1_THREADS", "PLA_FLASHKDA_K2_NOWS",
                  "PLA_FLASHKDA_K2_DVSPLIT", "PLA_FLASHKDA_K2_DKSPLIT", "PLA_FLASHKDA_K2_DKLEADER"):
        monkeypatch.delenv(k_env, raising=False)
    torch.manual_seed(20261209)
    tokens, heads, dim = 8192, 12, 128
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    plan = _C.flashkda_cp_plan(
        tokens, heads, cu if mode == "cp_fp16_varlen" else None,
        (0, tokens) if mode == "cp_fp16_varlen" else None, False,
    )
    if mode == "cp_fp16_varlen":
        assert plan["engage"], f"expected CP to engage for mode={mode}, T={tokens}, H={heads}"
    else:
        assert not plan["engage"], "expected CP disabled for fixed_len kNormalAffineP route"

    q, k, v = [torch.randn(tokens, heads, dim, dtype=torch.bfloat16) * 0.1 for _ in range(3)]
    beta = torch.zeros(tokens, heads, dtype=torch.bfloat16)
    if trigger == "dense_ill_conditioned":
        gen = torch.Generator().manual_seed(20261207)
        k_tile = (torch.ones(16, dim) * 0.98 + torch.randn(16, dim, generator=gen) * 0.02).to(torch.bfloat16)
        b_tile = torch.full((16,), -2.5, dtype=torch.bfloat16)
        b_tile[15] = 4.5
        for head, tile_idx in ((0, 77), (3, 120), (3, 305)):
            sl = slice(tile_idx * 16, (tile_idx + 1) * 16)
            k[sl, head] = k_tile
            beta[sl, head] = b_tile
    else:
        k_tile = torch.randn(16, dim, dtype=torch.bfloat16) * 0.1
        b_tile = torch.full((16,), 100.0, dtype=torch.bfloat16)
        for head, tile_idx in ((0, 77), (3, 120), (3, 305)):
            sl = slice(tile_idx * 16, (tile_idx + 1) * 16)
            k[sl, head] = k_tile
            beta[sl, head] = b_tile

    raw_gate = -8.0 if trigger == "dense_ill_conditioned" else -2.0
    g = torch.full((tokens, heads, dim), raw_gate, dtype=torch.bfloat16)
    initial = (torch.randn(1, heads, dim, dim) * 0.05).to(storage)
    check_heads = [0, 1, 3]
    q_ref, k_ref = _normalize_qk(q[:, check_heads], k[:, check_heads])
    decay = torch.exp(-5.0 * torch.sigmoid(torch.tensor(raw_gate, dtype=torch.float64)))
    expected_out, expected_state = _reference(
        q_ref, k_ref, v[:, check_heads].double(), initial[:, check_heads],
        (0, tokens), decay, beta[:, check_heads].double().sigmoid(),
    )

    q_d, k_d, v_d, g_d, beta_d = [x.cuda() for x in (q, k, v, g, beta)]
    alog = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads, dim, device="cuda")

    def invoke(pool_tensor, out_tensor):
        if mode == "cp_fp16_varlen":
            flashkda_fwd(
                q_d, k_d, v_d, g_d, beta_d, alog, bias, out_tensor,
                state_pool=pool_tensor, state_indices=slots, cu_seqlens=cu, raw_cu_seqlens=(0, tokens),
            )
        else:
            flashkda_fwd(
                q_d, k_d, v_d, g_d, beta_d, alog, bias, out_tensor,
                state_pool=pool_tensor, state_indices=slots,
            )

    pool = torch.full((3, heads, dim, dim), -7.0, device="cuda", dtype=storage)
    pool[1:2].copy_(initial.cuda())
    before = pool.clone()
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    out = torch.empty_like(v_d)

    # Read the actual non-padded producer's counts. At 8192 tokens, dense
    # repair starts at 16 tiles, so both injected heads must use sparse MMA.
    out.fill_(float("nan"))
    varlen = mode == "cp_fp16_varlen"
    counts, sparse_mma = _inspect_repair(
        (q_d, k_d, v_d, g_d, beta_d, alog, bias), out, pool, slots,
        cu if varlen else None, (0, tokens) if varlen else None,
    )
    assert sparse_mma, mode
    assert counts[0, check_heads].tolist() == [1, 0, 2], mode
    torch.cuda.synchronize()
    _assert_relative(out[:, check_heads].cpu().double(), expected_out, (0, 2))
    _assert_relative(pool[1:2, check_heads].cpu().double(), expected_state, (2, 3))
    torch.testing.assert_close(pool[[0, 2]], before[[0, 2]], atol=0, rtol=0)

    # CUDA Graph capture & replay.
    pool.copy_(before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke(pool, out)
    pool.copy_(before)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_relative(out[:, check_heads].cpu().double(), expected_out, (0, 2))
    _assert_relative(pool[1:2, check_heads].cpu().double(), expected_state, (2, 3))
    torch.testing.assert_close(pool[[0, 2]], before[[0, 2]], atol=0, rtol=0)

    # Guard against regression back to the ~34 ms scalar repair_kernel cliff.
    if storage == torch.float32:
        fast_ms = _measure_cuda_ms(lambda: (pool.copy_(before), graph.replay()))
        monkeypatch.setenv("PLA_FLASHKDA_VALUE_GUARD", "1")
        scalar_ms = _measure_cuda_ms(
            lambda: (pool.copy_(before), invoke(pool, out)),
            warmup=0,
            iters=1,
        )
        assert fast_ms < scalar_ms * 0.35, (
            f"expected sparse MMA repair fast path for mode={mode} "
            f"(got fast={fast_ms:.2f}ms vs scalar={scalar_ms:.2f}ms)"
        )
