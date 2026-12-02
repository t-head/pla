# SPDX-License-Identifier: BSD-3-Clause
"""Scorer and runner regressions on stdlib fakes and optional real CPU Torch tensors."""
import ast
import importlib.util
import itertools
import math
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


class FakeTensor:
    """Small row-major tensor fake for exercising the real scorer without torch."""

    def __init__(self, values, shape, dtype="float32"):
        self.values = list(values)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.ndim = len(self.shape)
        assert len(self.values) == math.prod(self.shape)

    def numel(self):
        return len(self.values)

    def to(self, dtype):
        return FakeTensor(self.values, self.shape, dtype)

    def flatten(self):
        return FakeTensor(self.values, (self.numel(),), self.dtype)

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(dim, 1)
        return FakeTensor(self.values, shape, self.dtype)

    def abs(self):
        return FakeTensor(map(abs, self.values), self.shape, self.dtype)

    def max(self):
        return FakeTensor([max(self.values)], (), self.dtype)

    def all(self):
        return FakeTensor([all(self.values)], ())

    def item(self):
        assert self.numel() == 1
        return self.values[0]

    def __truediv__(self, scalar):
        if isinstance(scalar, FakeTensor):
            scalar = scalar.item()
        return FakeTensor((x / scalar for x in self.values), self.shape, self.dtype)

    def __sub__(self, other):
        assert self.shape == other.shape
        return FakeTensor((a - b for a, b in zip(self.values, other.values)),
                          self.shape, self.dtype)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        key += (slice(None),) * (self.ndim - len(key))
        axes, shape = [], []
        for size, index in zip(self.shape, key):
            if isinstance(index, slice):
                indices = range(size)[index]
                shape.append(len(indices))
            else:
                indices = [index]
            axes.append(indices)
        values = []
        for coordinate in itertools.product(*axes):
            flat = 0
            for size, index in zip(self.shape, coordinate):
                flat = flat * size + index
            values.append(self.values[flat])
        return FakeTensor(values, shape, self.dtype)


def fake_torch():
    torch = ModuleType("torch")
    for dtype in ("float16", "bfloat16", "float32", "float64", "int32"):
        setattr(torch, dtype, dtype)
    torch.isfinite = lambda t: FakeTensor(map(math.isfinite, t.values), t.shape)
    functional = ModuleType("torch.nn.functional")

    def cosine_similarity(a, b):
        # Match torch's cosine epsilon convention, not the scorer's rescaling.
        dot = math.fsum(x * y for x, y in zip(a.values, b.values))
        norm_a = max(math.sqrt(math.fsum(x * x for x in a.values)), 1e-8)
        norm_b = max(math.sqrt(math.fsum(x * x for x in b.values)), 1e-8)
        return FakeTensor([dot / norm_a / norm_b], ())

    functional.cosine_similarity = cosine_similarity
    torch.nn = ModuleType("torch.nn")
    torch.nn.functional = functional
    return torch


def load_utils(torch):
    """Import the actual module while isolating all GPU-only dependencies."""
    modules = {name: ModuleType(name) for name in (
        "private", "pla", "pla.prefill", "pla.prefill.flashqla",
        "pla.prefill.flashqla.private", "pla.prefill.flashqla.private.cp_preprocess",
    )}
    modules.update({"torch": torch, "torch.nn": torch.nn,
                    "torch.nn.functional": torch.nn.functional})
    forbidden = Mock(side_effect=AssertionError("unexpected GPU/reference call"))
    modules["private"].ref_gdr = ModuleType("ref_gdr")
    modules["private"].ref_gdr.chunk_gated_delta_rule_fwd = forbidden
    modules["pla.prefill.flashqla"].chunk_gated_delta_rule_fwd = forbidden
    modules["pla.prefill.flashqla.private.cp_preprocess"].calc_cp_seqs = forbidden
    path = Path(__file__).with_name("prefill_utils.py")
    spec = importlib.util.spec_from_file_location("_prefill_metrics_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)):
        spec.loader.exec_module(module)
    return module


class MetricChecks:
    def tensor(self, values, shape, double=False):
        dtype = self.torch.float64 if double else self.torch.float32
        if isinstance(self.torch.float32, str):
            return FakeTensor(values, shape, dtype)
        return self.torch.tensor(values, dtype=dtype, device="cpu").reshape(shape)

    def passed(self, metrics):
        cos, rel, finite = metrics
        return finite and cos > self.utils.REF_COS_MIN and rel < self.utils.REF_REL_MAX

    def legacy_metrics(self, actual, reference):
        # Deliberately reproduce the old global metric to prove the blind spot.
        a, b = self.tensor(actual, (len(actual),)), self.tensor(reference, (len(reference),))
        cos = self.torch.nn.functional.cosine_similarity(
            a.unsqueeze(0), b.unsqueeze(0)).item()
        rel = (a - b).abs().max().item() / (b.abs().max().item() + 1e-8)
        return cos, rel, True

    def score(self, actual, reference, lengths, heads=1, state=False):
        total = sum(lengths)
        output_shape = (1, total, heads, 2)
        state_shape = (len(lengths), heads, 1, 2)
        o_ref = self.tensor(reference if not state else [0.0] * math.prod(output_shape), output_shape)
        h_ref = self.tensor(reference if state else [0.0] * math.prod(state_shape), state_shape)
        o = o_ref if state else self.tensor(actual, output_shape)
        h = self.tensor(actual, state_shape) if state else h_ref
        output_metrics, state_metrics = self.utils.prefill_metrics(o, o_ref, h, h_ref, lengths)
        self.assertTrue(self.passed(output_metrics if state else state_metrics))
        return state_metrics if state else output_metrics

    def test_thresholds_unchanged(self):
        self.assertEqual(self.utils.REF_COS_MIN, 0.999)
        self.assertEqual(self.utils.REF_REL_MAX, 5e-2)
        self.assertEqual(self.utils.BF16_REF_REL_MAX, 5e-2)
        self.assertFalse(self.passed((0.999, 0.0, True)))
        self.assertFalse(self.passed((1.0, 5e-2, True)))

    def test_global_metrics_hide_one_small_head(self):
        reference = [1.0, 1.0, 1e-4, 1e-4]
        actual = [1.0, 1.0, -1e-4, -1e-4]
        self.assertTrue(self.passed(self.legacy_metrics(actual, reference)))
        for state in (False, True):
            with self.subTest(state=state):
                metrics = self.score(actual, reference, [1], heads=2, state=state)
                self.assertFalse(self.passed(metrics))
                self.assertAlmostEqual(metrics[0], -1.0, places=6)
                self.assertAlmostEqual(metrics[1], 2.0, places=6)

    def test_global_metrics_hide_one_short_request(self):
        reference = [1.0] * 256 + [1e-4, 1e-4]
        actual = [1.0] * 256 + [2e-4, 2e-4]
        self.assertTrue(self.passed(self.legacy_metrics(actual, reference)))
        self.assertFalse(self.passed(self.score(actual, reference, [128, 1])))

    def test_final_state_is_isolated_per_request(self):
        reference = [1.0, 1.0, 1e-4, 1e-4]
        actual = [1.0, 1.0, 2e-4, 2e-4]
        self.assertTrue(self.passed(self.legacy_metrics(actual, reference)))
        self.assertFalse(self.passed(self.score(actual, reference, [128, 1], state=True)))

    def test_cosine_and_relative_limits_are_both_required(self):
        # Relative error passes, but angular error does not.
        a = self.tensor([1.049, 0.951] * 50, (100,))
        b = self.tensor([1.0] * 100, (100,))
        metrics = self.utils.tensor_metrics(a, b)
        self.assertLess(metrics[1], 5e-2)
        self.assertLess(metrics[0], 0.999)
        self.assertFalse(self.passed(metrics))
        # Parallel vectors pass cosine but fail relative error.
        metrics = self.utils.tensor_metrics(self.tensor([1.06, 1.06], (2,)),
                                            self.tensor([1.0, 1.0], (2,)))
        self.assertGreater(metrics[0], 0.999)
        self.assertFalse(self.passed(metrics))

    def test_near_zero_signals_use_relative_not_absolute_floor(self):
        for scale in (1e-40, 1e-30, 1.0, 1e30):
            for factor, expected in ((1.0, True), (1.04, True), (1.06, False)):
                with self.subTest(scale=scale, factor=factor):
                    metrics = self.utils.tensor_metrics(
                        self.tensor([factor * scale, -factor * scale], (2,)),
                        self.tensor([scale, -scale], (2,)))
                    self.assertEqual(self.passed(metrics), expected)
                    self.assertTrue(all(math.isfinite(x) for x in metrics[:2]))

    def test_float64_extremes_are_not_lost_during_promotion(self):
        for scale in (1e-320, 1e-300, 1e300):
            for factor, expected in ((1.0, True), (1.1, False)):
                with self.subTest(scale=scale, factor=factor):
                    metrics = self.utils.tensor_metrics(
                        self.tensor([factor * scale], (1,), double=True),
                        self.tensor([scale], (1,), double=True))
                    self.assertEqual(self.passed(metrics), expected)

    def test_large_finite_opposite_signals_do_not_overflow(self):
        metrics = self.utils.tensor_metrics(self.tensor([3e38], (1,)),
                                            self.tensor([-3e38], (1,)))
        self.assertEqual(metrics, (-1.0, 2.0, True))

    def test_correct_zeros_and_empty_pairs_pass(self):
        for shape in ((0,), (0, 2), (2, 2)):
            with self.subTest(shape=shape):
                zero = self.tensor([0.0] * math.prod(shape), shape)
                self.assertEqual(self.utils.tensor_metrics(zero, zero), (1.0, 0.0, True))

    def test_zero_nonzero_pairs_fail_even_at_tiny_amplitudes(self):
        zero = self.tensor([0.0], (1,))
        tiny = self.tensor([1e-30], (1,))
        for a, b in ((zero, tiny), (tiny, zero)):
            self.assertFalse(self.passed(self.utils.tensor_metrics(a, b)))

    def test_nonfinite_in_either_operand_or_kind_fails(self):
        for value in (math.nan, math.inf, -math.inf):
            for state in (False, True):
                for bad_reference in (False, True):
                    with self.subTest(value=value, state=state, bad_reference=bad_reference):
                        actual, reference = [1.0, 1.0, value, 1e-4], [1.0, 1.0, 1e-4, 1e-4]
                        if bad_reference:
                            actual, reference = reference, actual
                        metrics = self.score(actual, reference, [1], heads=2, state=state)
                        self.assertFalse(metrics[2])
                        self.assertFalse(self.passed(metrics))

    def test_empty_requests_still_check_final_state(self):
        for lengths in ([0, 1, 0], [0, 0], []):
            with self.subTest(lengths=lengths):
                values = [0.0] * (len(lengths) * 2)
                self.assertTrue(self.passed(self.score(values, values, lengths, state=True)))
                if lengths:
                    bad = list(values)
                    bad[-1] = 1e-30  # Last request is empty, but its state matters.
                    self.assertFalse(self.passed(self.score(bad, values, lengths, state=True)))

    def test_empty_request_does_not_hide_following_output(self):
        self.assertFalse(self.passed(self.score([1.1, 1.1], [1.0, 1.0], [0, 1, 0])))

    def test_shape_or_length_mismatch_cannot_silently_pass(self):
        a = self.tensor([1.0, 1.0], (1, 1, 1, 2))
        h = self.tensor([1.0, 1.0], (1, 1, 1, 2))
        for lengths in ([0], [2], [-1, 2], [1, 0]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                self.utils.prefill_metrics(a, a, h, h, lengths)
        with self.assertRaises(ValueError):
            self.utils.tensor_metrics(a, self.tensor([1.0, 1.0], (2,)))
        with self.assertRaises(ValueError):
            self.utils.prefill_metrics(a, self.tensor([1.0, 1.0], (2,)), h, h, [1])

    def test_worst_metrics_preserve_tuple_and_fail_closed(self):
        self.assertEqual(self.utils._worst_metrics([]), (1.0, 0.0, True))
        self.assertEqual(self.utils._worst_metrics([(0.9999, 0.04, True), (0.9995, 0.02, True)]),
                         (0.9995, 0.04, True))
        for metrics in ((math.nan, 0.0, True), (1.0, math.inf, True), (1.0, 0.0, False)):
            self.assertFalse(self.passed(self.utils._worst_metrics([metrics])))


class StdlibMetricTests(MetricChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = fake_torch()
        cls.utils = load_utils(cls.torch)


try:
    import torch as real_torch
    import torch.nn.functional
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    real_torch = None


@unittest.skipIf(real_torch is None, "torch not installed; stdlib scorer checks still run")
class TorchCPUMetricTests(MetricChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = real_torch
        cls.utils = load_utils(cls.torch)

    def test_monolithic_oracle_preserves_and_uses_initial_state(self):
        torch = self.torch
        path = Path(__file__).resolve().parents[1] / "scripts/prefill/flashkdapro/private/test_tc01_fla_monolithic_cp.py"
        node = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "naive_fp32_reference")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        initial = torch.tensor([[[[1., 2.], [3., 4.]]]])
        before = initial.clone()
        q = torch.tensor([[[1., 0.]]])
        k = torch.tensor([[[0., 1.]]])
        v = torch.tensor([[[.2, .4]]])
        gate = torch.zeros_like(q)
        beta = torch.zeros(1, 1)
        data = (q, k, v, gate, beta, torch.zeros(1), torch.zeros(1, 2), torch.tensor([0, 1]))
        unit = (1 + 1e-6) ** -.5
        decayed = initial[0, 0] * math.exp(-2.5)
        key = k[0, 0] * unit
        updated = decayed + torch.outer((v[0, 0] - decayed @ key) * .5, key)
        with patch.object(torch.Tensor, "cuda", lambda value: value):
            output, final = namespace["naive_fp32_reference"](data, initial)
            zero_output, zero_final = namespace["naive_fp32_reference"](data)
        torch.testing.assert_close(final[0, 0], updated)
        torch.testing.assert_close(output[0, 0], updated @ (q[0, 0] * unit / math.sqrt(2)))
        self.assertTrue(torch.equal(initial, before))
        self.assertFalse(torch.equal(final, zero_final))
        self.assertFalse(torch.equal(output, zero_output))

    def test_low_precision_correct_zeros_and_small_signals(self):
        for dtype in (self.torch.float16, self.torch.bfloat16, self.torch.float32):
            for value in (0.0, 1e-4):
                with self.subTest(dtype=dtype, value=value):
                    tensor = self.torch.full((8,), value, dtype=dtype, device="cpu")
                    self.assertTrue(self.passed(self.utils.tensor_metrics(tensor, tensor)))

    def run_on_cpu(self, lengths, *, packed, corrupt=None):
        """Exercise runner wiring with independent synthetic reference fixtures."""
        torch, utils = self.torch, self.utils
        heads, total = 2, sum(lengths)
        o_ref = torch.ones(1, total, heads, 2)
        o_ref[:, :, 1] *= 1e-4
        h_ref = torch.ones(len(lengths), heads, 2, 2) * 0.02
        h_ref[:, 1] *= 1e-4
        q = torch.zeros(1, total, heads, 2)
        g = torch.zeros(1, total, heads)
        actual_o, actual_h = o_ref.clone(), h_ref.clone()
        if total == 0:
            # Single has no h0, packed should preserve its incoming h0.
            if not packed:
                actual_h.zero_()
                h_ref.zero_()
        if corrupt == "output":
            actual_o[:, :, 1] *= -1
        elif corrupt == "state":
            actual_h[:, 1] = -actual_h[:, 1] - 1e-4
        reference = Mock()
        reference.side_effect = [(None, o_ref[:, sum(lengths[:i]):sum(lengths[:i + 1])],
                                  None, None, h_ref[i:i + 1])
                                 for i, length in enumerate(lengths) if length]
        tensor_fn = torch.tensor

        def cpu_tensor(*args, **kwargs):
            kwargs["device"] = "cpu"
            return tensor_fn(*args, **kwargs)

        def forward(*args, **kwargs):
            if packed:
                # Model an in-place backend. Reference input must be a snapshot.
                args[8].fill_(42)
            return actual_o, actual_h

        with patch.object(utils, "DK", 2), patch.object(utils, "DV", 2), \
                patch.object(utils, "_make_inputs", return_value=(q, q, q, g, g)), \
                patch.object(utils, "_forward", side_effect=forward), \
                patch.object(utils, "calc_cp_seqs", return_value=(False, None, None, None, None)), \
                patch.object(utils.ref_gdr, "chunk_gated_delta_rule_fwd", reference), \
                patch.object(torch, "tensor", side_effect=cpu_tensor), \
                patch.object(torch, "randn", return_value=h_ref.clone() / 0.02), \
                patch("builtins.print") as report:
            result = (utils.run_packed(lengths, heads, heads) if packed
                      else utils.run_single(total, heads, heads))
        if packed:
            for call, index in zip(reference.call_args_list,
                                   (i for i, length in enumerate(lengths) if length)):
                self.assertTrue(torch.equal(call.kwargs["initial_state"], h_ref[index:index + 1]))
        self.assertIsInstance(result, bool)
        self.assertIn("o_cos=", report.call_args_list[0].args[0])
        return result

    def test_both_runners_use_per_head_checks(self):
        for packed in (False, True):
            for corrupt in (None, "output", "state"):
                with self.subTest(packed=packed, corrupt=corrupt):
                    self.assertEqual(self.run_on_cpu([2], packed=packed, corrupt=corrupt),
                                     corrupt is None)

    def test_runner_empty_reference_is_recurrence_identity(self):
        for packed, lengths in ((False, [0]), (True, [0]), (True, [0, 1, 0]), (True, [])):
            with self.subTest(packed=packed, lengths=lengths):
                self.assertTrue(self.run_on_cpu(lengths, packed=packed))
                if lengths:
                    self.assertFalse(self.run_on_cpu(lengths, packed=packed, corrupt="state"))


if __name__ == "__main__":
    unittest.main()
