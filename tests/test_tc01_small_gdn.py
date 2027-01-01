"""Compare the 64-CU small GDN kernels with the padded dispatch on identical tokens."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a PPU device")
@pytest.mark.parametrize("heads,key_heads", [(6, 2), (12, 4)])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,mixed", [
    (512, True), (544, False), (1696, True), (1697, False),
    (8192, False), (8224, True), (16384, False),
])
@torch.inference_mode()
def test_tc01_small_gdn_indexed(monkeypatch, heads, key_heads, state_dtype, tokens, mixed):
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor, device.multi_processor_count) != (8, 0, 64):
        pytest.skip("requires 64-CU tc01")
    from pla.prefill.flashqla import _C, chunk_gated_delta_rule_fwd

    monkeypatch.delenv("PLA_FLASHQLA_DIRECT_PRECISION", raising=False)
    monkeypatch.delenv("PLA_FLASHQLA_FORCE_PRECISION_REPAIR", raising=False)
    rng = torch.Generator(device="cuda").manual_seed(88076668)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=rng, dtype=dtype, device="cuda")

    physical = tokens + 32
    q, k, v = (rand(1, physical, h, 128, dtype=torch.bfloat16) * 0.1
               for h in (key_heads, key_heads, heads))
    g = torch.nn.functional.logsigmoid(rand(1, physical, heads)) / 16
    g[:, :, -1] = 0.
    beta = rand(1, physical, heads).sigmoid()
    if mixed:
        # Only the first group of three value heads should need FP64 repair.
        k[0, 33, 0].copy_(-k[0, 32, 0])
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    indices = torch.tensor([2], device="cuda", dtype=torch.int32)
    initial = (rand(4, heads, 128, 128) * 0.02).to(state_dtype)

    def run(length):
        pool = initial.clone()
        with patch.object(_C, "_precision_repair", wraps=_C._precision_repair) as repair:
            _, a, out, _, _ = chunk_gated_delta_rule_fwd(
                *(x[:, :length] for x in (q, k, v, g, beta)),
                initial_state=pool, initial_state_indices=indices, final_state_dtype=state_dtype,
                cu_seqlens=cu, raw_cu_seqlens=(0, tokens), normalize_qk=True,
                auto_cp=False, is_inference=False, output_final_state=False)
        flags = repair.call_args.kwargs["flags"]
        assert flags.tolist() == [[int(mixed)] + [0] * (key_heads - 1)]
        assert torch.equal(pool[[0, 1, 3]], initial[[0, 1, 3]])
        assert not torch.equal(pool[2], initial[2])
        if length > tokens:
            assert torch.count_nonzero(out[:, tokens:]).item() == 0
        return a[:, :tokens], out[0, :tokens].transpose(0, 1), pool[2]

    # Padding forces an explicit chunk map for KKT and bypasses the small
    # fused forward. Also cover a one-row tail on the original path and
    # both partial and full second windows on the fast path. The 512 and
    # 544 cases exercise the two output slots on even and odd tile counts.
    ref_a, ref_out, ref_state = run(physical)
    a, out, state = run(tokens)
    assert torch.equal(a, ref_a)
    for actual, expected in ((out, ref_out), (state, ref_state)):
        if mixed:
            assert torch.equal(actual[:3], expected[:3])
        # The split-K projection changes the addition order on the fast heads.
        error = (actual.float() - expected.float()).flatten(1).norm(dim=1)
        relative = error / expected.float().flatten(1).norm(dim=1)
        assert relative.max().item() < 0.01, relative


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a PPU device")
@pytest.mark.parametrize("key_heads", [2, 4])
@pytest.mark.parametrize("tokens", [1696, 32833, 100000])
def test_tc01_gva3_guard_last_window(key_heads, tokens):
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor, device.multi_processor_count) != (8, 0, 64):
        pytest.skip("requires 64-CU tc01")
    from pla.prefill.flashqla import _C

    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(88076668)
    k = torch.randn(1, tokens, key_heads, 128, device="cuda",
                    dtype=torch.bfloat16, generator=rng)
    beta = torch.full((1, tokens, 3 * key_heads), 0.25, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flags = _C._precision_guard(k, cu, False, beta, complete_layout=True)
    graph.replay()
    assert not flags.any().item()

    # The last full pair and a saturated beta at the very last token
    # select different Q/K groups, including when the tail has one token.
    last_pair = (tokens - 2) // 32 * 32
    k[0, last_pair + 1, 0].copy_(-k[0, last_pair, 0])
    beta[0, -1, -1] = 1.
    graph.replay()
    serial = _C._precision_guard(k, cu, False, beta, complete_layout=False)
    assert torch.equal(flags, serial)
    assert flags.tolist() == [[1] + [0] * (key_heads - 2) + [1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a PPU device")
@pytest.mark.parametrize("key_heads", [2, 4])
@pytest.mark.parametrize("pivot,row", [(0, 2), (0, 17), (16, 18)])
def test_tc01_gva3_kkt_overflow(key_heads, pivot, row):
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor, device.multi_processor_count) != (8, 0, 64):
        pytest.skip("requires 64-CU tc01")
    from pla.prefill.flashqla import _C

    # Exercise each diagonal block and the lower-left block independently.
    # Gram[row, pivot] overflows even though every unnormalized key is finite.
    k = torch.zeros(1, 512, key_heads, 128, dtype=torch.bfloat16, device="cuda")
    k[0, pivot, 0, 0] = 2.0 ** 65
    k[0, row, 0, 0] = 2.0 ** 65
    beta = torch.full((1, 512, 3 * key_heads), 0.5, device="cuda")
    cu = torch.tensor([0, 512], dtype=torch.int32, device="cuda")
    # An explicit chunk map forces the original column-based solve.
    chunks = torch.tensor([[0, i] for i in range(16)], dtype=torch.int32, device="cuda")
    ref = _C.kkt_solve(k, beta, cu, 3 * key_heads, chunks)
    a = _C.kkt_solve(k, beta, cu, 3 * key_heads)
    assert torch.isinf(ref[0, row, :3, pivot]).all()
    assert (a[0, row, :3, row - 1] == 0).all()
    torch.testing.assert_close(a, ref, rtol=0, atol=0, equal_nan=True)


def _check_negative_slot_replay():
    from pla.prefill.flashqla import _C

    # Call the native forward directly, with no repair or snapshot kernel
    # that could reject the slot before the small forward sees it.
    q = torch.zeros(1, 512, 2, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(1, 512, 6, 128, dtype=q.dtype, device="cuda")
    a = torch.zeros(1, 512, 6, 32, dtype=q.dtype, device="cuda")
    beta = torch.full((1, 512, 6), 0.5, device="cuda")
    g = torch.full_like(beta, -1.)
    cu = torch.tensor([0, 512], dtype=torch.int32, device="cuda")
    slot = torch.tensor([0], dtype=torch.int32, device="cuda")
    pool = torch.ones(2, 6, 128, 128, device="cuda")

    def run():
        return _C.fused_fwd(q, q, v, a, beta, g, cu, None, cu, 512, 6, 2, 1.,
                            raw_state=pool, raw_state_indices=slot, output_final_state=False)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for i in (0, 1):
        pool.fill_(1)
        slot.fill_(i)
        graph.replay()
        torch.cuda.synchronize()
        assert (pool[i] < 1).all() and (pool[1 - i] == 1).all()

    slot.fill_(-1)
    torch.cuda.synchronize()
    with pytest.raises(RuntimeError, match="launch failure|device-side assert|illegal instruction|trap"):
        graph.replay()
        torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a PPU device")
def test_tc01_small_gdn_rejects_negative_slot_on_replay():
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor, device.multi_processor_count) != (8, 0, 64):
        pytest.skip("requires 64-CU tc01")
    # A device trap invalidates the context. Keep it out of the pytest worker.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--negative-slot"],
                           env=env, capture_output=True, text=True, timeout=180)
    assert child.returncode == 0 and "negative slot rejected" in child.stdout, (
        child.stdout + child.stderr)[-2000:]


if __name__ == "__main__" and sys.argv[1:] == ["--negative-slot"]:
    _check_negative_slot_replay()
    print("negative slot rejected")
