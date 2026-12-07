# SPDX-License-Identifier: BSD-3-Clause
"""Scorer and runner regressions on stdlib fakes and optional real CPU Torch tensors."""
import ast
import importlib.util
import itertools
import math
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import MagicMock, Mock, patch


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


class GdnInferenceContractTests(unittest.TestCase):
    """Execute the real forward control flow with device/kernel doubles only."""

    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.device = Mock(type="cuda", index=0)
        self.torch = Mock()
        for dtype in ("float16", "bfloat16", "float32", "int32", "int64"):
            setattr(self.torch, dtype, dtype)
        self.torch.empty.side_effect = self.tensor
        self.native = Mock()
        self.native._precision_bypass_enabled.return_value = True
        self.cu = self.tensor((2,), dtype="int32")
        self.q = self.tensor((1, 64, 2, 128))
        self.k = self.tensor(self.q.shape)
        self.v = self.tensor((1, 64, 8, 128))
        self.g = self.tensor((1, 64, 8), dtype="float32")
        self.beta = self.tensor(self.g.shape, dtype="float32")
        self.g_cum = self.tensor(self.g.shape, dtype="float32")
        self.a = self.tensor((1, 64, 8, 32))
        self.native.kkt_solve.return_value = self.a
        self.native.fused_fwd.side_effect = self.fused_forward
        self.native._precision_repair.side_effect = self.precision_repair
        self.native._precision_snapshot.return_value = self.tensor((0,), dtype="float32")
        self.namespace = dict(
            torch=self.torch, math=math, os=os, CHUNK_SIZE=32, DK=128, DV=128,
            _STATE_DTYPES=("float32", "bfloat16"), _input_validation_signature=None,
            _MAX_REPAIR_SNAPSHOT_BYTES=128 << 20, _packed_coefficients_available=False,
            SUPPORTED_HEAD_CONFIGS={(8, 2)}, flashqla_cute=self.native,
            _sanity=Mock(offsets=Mock(return_value=(0, 64))),
            _prepare_chunk_indices=Mock(),
            _chunk_local_cumsum=Mock(return_value=self.g_cum),
            _cuda_device_properties=Mock(return_value=(8, 0, 64)),
            tc01_packed_coefficients_mode=Mock(return_value=0),
            calc_cp_seqs=Mock(return_value=(False, None, None, None, None)),
        )
        path = Path(__file__).resolve().parents[1] / "pla/prefill/flashqla/ops.py"
        tree = ast.parse(path.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("chunk_gated_delta_rule_fwd", "gdn_prefill_packed_qkv_fwd")]
        self.assertEqual(len(functions), 2)
        future = ast.parse("from __future__ import annotations").body
        exec(compile(ast.Module(body=future + functions, type_ignores=[]), str(path), "exec"),
             self.namespace)
        self.forward = self.namespace["chunk_gated_delta_rule_fwd"]

    def tensor(self, shape, *, dtype="bfloat16", device=None):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        tensor = MagicMock()
        tensor.shape, tensor.ndim = tuple(shape), len(shape)
        tensor.dtype, tensor.device, tensor.is_cuda = dtype, self.device, True
        strides = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
        tensor.size.side_effect = lambda axis: shape[axis]
        tensor.stride.side_effect = lambda axis=None: strides if axis is None else strides[axis]
        tensor.numel.return_value = math.prod(shape)
        tensor.is_contiguous.return_value = True
        tensor.to.return_value = tensor.contiguous.return_value = tensor
        tensor.untyped_storage.return_value.data_ptr.return_value = id(tensor)
        tensor.new_empty.side_effect = lambda size: self.tensor(size, dtype=dtype)
        return tensor

    def fused_forward(self, *args, **kwargs):
        # Indexed state writeback is independent of output_final_state.
        pool, return_state = args[14], args[16]
        if pool is not None:
            pool.copy_(self.a)
        state_shape = (1, 8, 128, 128) if pool is None and return_state else (0,)
        self.output = self.tensor(self.v.shape, dtype=self.v.dtype)
        self.final = self.tensor(state_shape, dtype="float32")
        return self.output, self.final

    def precision_repair(self, *args, **kwargs):
        if args[10] is not None:
            args[10].copy_(self.a)

    def assert_inference_result(self, result):
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 5)
        self.assertEqual(result[2].shape, self.v.shape)
        self.assertEqual(result[2].dtype, self.v.dtype)
        for index in (0, 1, 3, 4):
            empty = result[index]
            self.assertEqual(empty.numel(), 0)
            self.assertIs(empty.device, result[2].device)
            self.assertEqual(empty.dtype, result[2].dtype)

    def test_inference_defaults_and_explicit_flags_on_both_return_paths(self):
        for direct in (False, True):
            for mode in ("none", "dense", "indexed"):
                for inference in (None, True, False):
                    for return_state in (False, True):
                        with self.subTest(direct=direct, mode=mode, inference=inference,
                                          return_state=return_state):
                            self.native.reset_mock()
                            self.torch.empty.reset_mock()
                            self.native._precision_bypass_enabled.return_value = not direct
                            os.environ["PLA_FLASHQLA_DIRECT_PRECISION"] = str(int(direct))
                            state = self.tensor((4, 8, 128, 128), dtype="float32")
                            state.__getitem__.return_value = self.tensor((1, 8, 128, 128), dtype="float32")
                            options = dict(cu_seqlens=self.cu, raw_cu_seqlens=(0, 64),
                                           auto_cp=False, output_final_state=return_state)
                            if inference is not None:
                                options["is_inference"] = inference
                            if mode != "none":
                                options["initial_state"] = state
                            if mode == "indexed":
                                options["initial_state_indices"] = self.tensor((1,), dtype="int32")
                            result = self.forward(self.q, self.k, self.v, self.g, self.beta, **options)
                            effective_return = inference is False and return_state
                            if inference is False:
                                self.assertIs(result[0], self.g_cum)
                                self.assertIs(result[1], self.a)
                                self.assertIsNone(result[3])
                                if effective_return:
                                    self.assertEqual(result[4].shape, (1, 8, 128, 128))
                                else:
                                    self.assertIsNone(result[4])
                            else:
                                self.assert_inference_result(result)
                            if mode == "indexed":
                                state.copy_.assert_called_once()
                            self.assertEqual(state.__getitem__.call_count,
                                             int(mode == "indexed" and effective_return))
                            if direct:
                                self.native.fused_fwd.assert_not_called()
                                final = self.native._precision_repair.call_args.args[10]
                                if mode == "indexed":
                                    self.assertIs(final, state)
                                elif not effective_return:
                                    self.assertIsNone(final)
                                allocated_shapes = [call.args[0] for call in self.torch.empty.call_args_list]
                                self.assertEqual((1, 8, 128, 128) in allocated_shapes,
                                                 mode != "indexed" and effective_return)
                            else:
                                self.assertEqual(self.native.fused_fwd.call_args.args[16], effective_return)
                                self.assertIs(result[2], self.output)

    def test_packed_wrapper_forwards_inference_mode(self):
        packed = self.tensor((64, (2 * 2 + 8) * 128))
        packed.storage_offset.return_value = 17
        self.namespace["chunk_gated_delta_rule_fwd"] = target = Mock()
        wrapper = self.namespace["gdn_prefill_packed_qkv_fwd"]
        for inference in (None, True, False):
            with self.subTest(inference=inference):
                target.reset_mock()
                options = {} if inference is None else {"is_inference": inference}
                result = wrapper(packed, self.g, self.beta, self.a, self.a, self.cu,
                                 num_qk_heads=2, num_v_heads=8, **options)
                self.assertIs(result, target.return_value)
                self.assertEqual(target.call_args.kwargs["is_inference"], inference is not False)


if __name__ == "__main__":
    unittest.main()
