"""Device-independent regressions for the accuracy scripts' actual control flow."""

import argparse
import ast
from contextlib import redirect_stdout
from datetime import datetime
import io
import itertools
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, mock_open, patch


ROOT = Path(__file__).resolve().parents[1]
FORGE = "tests/test_op_forge.py"
KDA_REF = "scripts/decode/_kda_reference.py"
KDA_DECODE = "scripts/decode/test_kda_decode.py"
KDA_FUSION = "scripts/decode/kda_fusion/compare_kda_decode_fusion.py"
KERNEL1 = "scripts/prefill/flashkdapro/private/test_kernel1.py"


def function_node(path, name):
    tree = ast.parse((ROOT / path).read_text(), filename=str(ROOT / path))
    return next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def execute(nodes, namespace, path):
    module = ast.Module(body=[ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace)


class Tensor:
    """Small list-backed double; clone deliberately densifies strided views."""

    def __init__(self, storage, shape=None, strides=None, offset=0, device="cuda"):
        self.storage = storage
        self.device = device
        self.shape = shape or (len(storage),)
        self.strides = strides or tuple(math.prod(self.shape[i + 1:])
                                       for i in range(len(self.shape)))
        self.offset = offset

    def positions(self):
        return [self.offset + sum(i * s for i, s in zip(index, self.strides))
                for index in itertools.product(*(range(n) for n in self.shape))]

    @property
    def values(self):
        return [self.storage[i] for i in self.positions()]

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]

    def clone(self):
        return Tensor(self.values, self.shape, device=self.device)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 4

    def float(self):
        return self

    def to(self, *, device, dtype=None):
        if self.device == device:
            return self
        return Tensor(self.values, self.shape, device=device)

    def cpu(self):
        return self.to(device="cpu")

    def contiguous(self):
        return self.clone()

    def view(self, *shape):
        size = len(self.values)
        shape = tuple(size // math.prod(n for n in shape if n != -1)
                      if n == -1 else n for n in shape)
        assert math.prod(shape) == size
        return Tensor(self.storage, shape, offset=self.offset, device=self.device)

    reshape = view

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        key += (slice(None),) * (len(self.shape) - len(key))
        shape, strides, offset = [], [], self.offset
        for k, n, s in zip(key, self.shape, self.strides):
            if isinstance(k, slice):
                start, stop, step = k.indices(n)
                offset += start * s
                shape.append(len(range(start, stop, step)))
                strides.append(step * s)
            else:
                offset += k * s
        return Tensor(self.storage, tuple(shape), tuple(strides), offset, device=self.device)

    def fill_(self, value):
        for i in self.positions():
            self.storage[i] = value
        return self

    def item(self):
        assert len(self.values) == 1
        return self.values[0]

    def __bool__(self):
        return bool(self.item())

    def all(self):
        return Tensor([all(self.values)])

    def norm(self):
        return Tensor([math.sqrt(sum(v * v for v in self.values))])

    def clamp_min(self, minimum):
        return Tensor([max(v, minimum) for v in self.values])

    def square(self):
        return Tensor([v * v for v in self.values])

    def mean(self):
        return Tensor([sum(self.values) / len(self.values)])

    def sqrt(self):
        return Tensor([math.sqrt(v) for v in self.values])

    def abs(self):
        return Tensor([abs(v) for v in self.values])

    def max(self):
        return Tensor([max(self.values)])

    def __sub__(self, other):
        return Tensor([a - b for a, b in zip(self.values, other.values)])

    def __add__(self, value):
        return Tensor([v + value for v in self.values])

    def __truediv__(self, other):
        return Tensor([v / other.item() for v in self.values])


def torch_double():
    def assert_close(actual, expected, *, atol, rtol):
        assert atol == rtol == 0
        if actual.values != expected.values:
            raise AssertionError("source state differs")

    return SimpleNamespace(
        Tensor=Tensor, bfloat16="bf16", float32="fp32", int32="int32", int64="int64",
        isfinite=lambda t: Tensor([math.isfinite(v) for v in t.values]),
        equal=lambda a, b: a.values == b.values,
        dot=lambda a, b: Tensor([sum(x * y for x, y in zip(a.values, b.values))]),
        zeros=lambda *shape, **kw: Tensor([0.0] * math.prod(shape), shape),
        randn=lambda *shape, **kw: Tensor([1.0] * math.prod(shape), shape),
        arange=lambda n, **kw: Tensor(list(range(n))),
        tensor=lambda rows, **kw: Tensor(list(itertools.chain.from_iterable(rows))),
        as_strided=lambda raw, shape, strides: Tensor(raw.storage, shape, strides),
        empty_like=lambda t: Tensor([0.0] * len(t.values), t.shape),
        testing=SimpleNamespace(assert_close=assert_close),
        cuda=SimpleNamespace(empty_cache=lambda: None,
                             get_device_properties=lambda _: SimpleNamespace(total_memory=96 * 1024**3)),
    )


class FiniteAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.ns = {"torch": torch_double(), "math": math}
        execute([function_node(KDA_REF, "assert_close")], self.ns, KDA_REF)
        execute([function_node(KERNEL1, "err_ratio")], self.ns, KERNEL1)
        main = function_node(KERNEL1, "main")
        start = next(i for i, node in enumerate(main.body)
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == "names")
        self.kernel_checks = main.body[start:]

    def check_kda(self, ref, actual, **kwargs):
        with redirect_stdout(io.StringIO()):
            self.ns["assert_close"]("test", Tensor([ref]), Tensor([actual]), **kwargs)

    def check_kernel(self, ref=1.0, actual=1.0, bad_name="kd", metric=None):
        ns = dict(self.ns)
        names = ("kd", "qd", "kr", "gt", "inv", "mqk")
        ns.update({name: Tensor([actual if name == bad_name else 1.0]) for name in names})
        ns["ref"] = {name: Tensor([ref if name == bad_name else 1.0]) for name in names}
        if metric is not None:
            ns["err_ratio"] = lambda x, y: metric
        output = io.StringIO()
        try:
            with redirect_stdout(output):
                execute(self.kernel_checks, ns, KERNEL1)
        finally:
            self.output = output.getvalue()

    def test_kda_finite_tolerances_and_warning(self):
        self.check_kda(1.0, 1.01, ratio=0.02)
        self.check_kda(2.0, 3.0, ratio=0.5)
        with self.assertRaises(AssertionError):
            self.check_kda(1.0, 1.1, ratio=0.02)
        self.check_kda(1.0, 1.1, ratio=0.02, warning=True)

    def test_kda_rejects_nonfinite_inputs_even_in_warning_mode(self):
        for bad in (math.nan, math.inf, -math.inf):
            for ref, actual in ((bad, 1.0), (1.0, bad), (bad, bad)):
                for warning in (False, True):
                    with self.subTest(ref=ref, actual=actual, warning=warning):
                        with self.assertRaises(AssertionError):
                            self.check_kda(ref, actual, ratio=0.02, warning=warning)

    def test_kda_rejects_nonfinite_metric_from_finite_inputs(self):
        for ref, actual in ((1e308, 0.0), (1.0, 1e308)):
            with self.subTest(ref=ref, actual=actual):
                with self.assertRaises(AssertionError):
                    self.check_kda(ref, actual, ratio=0.02, warning=True)

    def test_kernel1_finite_pass_and_fail(self):
        self.check_kernel(actual=1.01)
        self.assertIn("KERNEL1 OK", self.output)
        for name in ("kd", "qd", "kr", "gt", "inv", "mqk"):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                self.check_kernel(actual=1.1, bad_name=name)
            self.assertNotIn("KERNEL1 OK", self.output)
        with self.assertRaises(AssertionError):
            self.check_kernel(metric=3e-2)

    def test_kernel1_rejects_nonfinite_inputs_and_metrics(self):
        for bad in (math.nan, math.inf, -math.inf):
            for ref, actual in ((bad, 1.0), (1.0, bad), (bad, bad)):
                for metric in (None, 0.0):
                    with self.subTest(ref=ref, actual=actual, metric=metric):
                        with self.assertRaises(AssertionError):
                            self.check_kernel(ref, actual, metric=metric)
                        self.assertNotIn("KERNEL1 OK", self.output)
            with self.assertRaises(AssertionError):
                self.check_kernel(metric=bad)
        with self.assertRaises(AssertionError):
            self.check_kernel(ref=1e308, actual=0.0)


class CanonicalDiagnosticsTests(unittest.TestCase):
    path = "scripts/prefill/flashqla/e2e_acc_full.py"

    def test_numpy_diagnostic_cli_is_opt_in(self):
        ns = {"argparse": argparse, "Path": Path,
              "DEFAULT_PREFILL_LIST_DIR": ROOT / "caselist/prefill",
              "EXPECTED_PREFILL_LIST_FILES": 20, "EXPECTED_GDN_LIST_FILES": 16,
              "EXPECTED_GDN_RECORDS": 20890}
        execute([function_node(self.path, "parse_cli_args")], ns, self.path)
        self.assertFalse(ns["parse_cli_args"]([]).debug_numpy)
        self.assertTrue(ns["parse_cli_args"](["--debug-numpy"]).debug_numpy)

    def test_main_forwards_diagnostic_flag_to_all_e2e_sections(self):
        tree = ast.parse((ROOT / self.path).read_text())
        main = next(node for node in tree.body if isinstance(node, ast.If))
        calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "run_e2e"]
        self.assertEqual(len(calls), 5)
        for call in calls:
            flag = next(keyword.value for keyword in call.keywords
                        if keyword.arg == "debug_numpy")
            self.assertEqual(ast.unparse(flag), "args.debug_numpy")

    def test_diagnostics_never_change_accuracy_verdict_or_copy_by_default(self):
        faults = ({}, {"o_cos": 0.5}, {"o_rel": 0.1}, {"o_finite": False},
                  {"ht_cos": 0.5}, {"ht_rel": 0.1}, {"ht_finite": False},
                  {"serial_metrics": (1.0, 0.1, True, 1.0, 0.0, True)},
                  {"expected_fallback": "cp"})
        for debug, fault in itertools.product((False, True), faults):
            with self.subTest(debug=debug, fault=fault):
                tensor = MagicMock()
                tensor.__getitem__.return_value = tensor
                for method in ("float", "cpu", "numpy", "reshape", "mean", "abs", "max"):
                    getattr(tensor, method).return_value = tensor
                tensor.item.return_value = 1.0
                torch = SimpleNamespace(bfloat16="bf16", from_numpy=Mock(return_value=tensor),
                                        isfinite=lambda _: tensor, nan_to_num=lambda _: tensor)
                ns = {"torch": torch, "debug_numpy": debug, "print": Mock(),
                      "ref_kkt": Mock(return_value=tensor),
                      "ref_fused_fwd": Mock(return_value=(tensor, tensor)),
                      "tensor_metrics": Mock(return_value=(0.25, 0.5, True)),
                      "dtype_name": str, "dtype": "fp16", "seq_len": 33,
                      "H": 16, "Hg": 8, "DK": 128, "DV": 128, "scale": 1.0,
                      "use_h0": True, "use_cp": False, "cp_batch": 1, "fb_sum": -1,
                      "fast_decay": False, "slow_decay": False, "serial_metrics": None,
                      "expected_fallback": None, "REF_COS_MIN": 0.999,
                      "REF_REL_MAX": 0.005, "BF16_REF_REL_MAX": 0.01,
                      "o_cos": 1.0, "o_rel": 0.0, "o_finite": True,
                      "ht_cos": 1.0, "ht_rel": 0.0, "ht_finite": True}
                ns.update({name: tensor for name in ("q", "k", "v", "beta", "h0", "g_cum",
                                                    "o_c_t", "ht_c_t")})
                ns.update(fault)
                node = function_node(self.path, "run_e2e")
                start = next(i for i, statement in enumerate(node.body)
                             if isinstance(statement, ast.Assign)
                             and isinstance(statement.targets[0], ast.Name)
                             and statement.targets[0].id == "numpy_s")
                node.body = node.body[start:]
                node.args = ast.arguments(posonlyargs=[], args=[], kwonlyargs=[],
                                          kw_defaults=[], defaults=[])
                execute([node], ns, self.path)
                self.assertEqual(ns["run_e2e"](), not fault)
                self.assertEqual(ns["ref_kkt"].call_count, int(debug))
                self.assertEqual(ns["ref_fused_fwd"].call_count, int(debug))
                self.assertEqual(ns["tensor_metrics"].call_count, 2 * int(debug))
                if not debug:
                    tensor.cpu.assert_not_called()
                    torch.from_numpy.assert_not_called()


class PrecisionMetricsTests(unittest.TestCase):
    def setUp(self):
        self.torch = torch_double()
        ns = {"torch": self.torch, "math": math}
        execute([function_node(FORGE, "_precision_metrics")], ns, FORGE)
        self.metrics = ns["_precision_metrics"]

    def check_metrics(self, actual, ref, chunk_elements):
        diff = [a - r for a, r in zip(actual, ref)]
        a_norm, r_norm = math.hypot(*actual), math.hypot(*ref)
        expected = (max(map(abs, diff)), math.hypot(*diff) / max(r_norm, 1e-12),
                    1.0 - math.fsum(a * r for a, r in zip(actual, ref)) / (a_norm * r_norm)
                    if a_norm > 1e-30 and r_norm > 1e-30 else math.nan)
        result = self.metrics(Tensor(actual), Tensor(ref), chunk_elements=chunk_elements)
        for value, target in zip(result, expected):
            if math.isnan(target):
                self.assertTrue(math.isnan(value))
            else:
                self.assertAlmostEqual(value, target, delta=max(1e-14, abs(target) * 1e-14))
        return result

    def test_tiny_chunks_include_tail_and_late_maximum(self):
        actual, ref = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0], list(map(float, range(1, 8)))
        for chunk in (1, 2, 3, 4):
            with self.subTest(chunk=chunk):
                result = self.check_metrics(actual, ref, chunk)
                self.assertEqual(result[0], 2.0)

    def test_global_weighted_metrics_with_cancellation_and_scales(self):
        cases = (
            ([1000.0, 1001.0, 1e-4, -2e-4, -50.0],
             [1000.0, 1000.0, -1e-4, 2e-4, 100.0]),
            ([1e8, 1e8, 3.0, -1e8, -1e8, 2.0, 0.5],
             [1e8, 1e8, 3.0, 1e8, 1e8, 4.0, 0.5]),
        )
        for actual, ref in cases:
            for chunk in (1, 2, 3, 4):
                with self.subTest(actual=actual, chunk=chunk):
                    self.check_metrics(actual, ref, chunk)

    def test_zero_vectors_and_relative_denominator_floor(self):
        for actual, ref in (([0.0] * 5, [0.0] * 5),
                            ([0.0] * 5, [0.0] * 4 + [1.0]),
                            ([0.0] * 4 + [1.0], [0.0] * 5)):
            with self.subTest(actual=actual, ref=ref):
                result = self.check_metrics(actual, ref, 2)
                self.assertTrue(math.isnan(result[2]))
        self.check_metrics([0.0] * 4 + [2e-14], [0.0] * 4 + [1e-14], 2)

    def test_nonfinite_inputs_in_late_chunks_are_rejected(self):
        for bad in (math.nan, math.inf, -math.inf):
            for bad_actual, bad_ref in ((True, False), (False, True), (True, True)):
                with self.subTest(bad=bad, actual=bad_actual, ref=bad_ref):
                    actual = [1.0] * 4 + [bad if bad_actual else 1.0]
                    ref = [1.0] * 4 + [bad if bad_ref else 1.0]
                    metrics = self.metrics(Tensor(actual), Tensor(ref), chunk_elements=2)
                    self.assertTrue(all(not math.isfinite(value) for value in metrics))

    def test_chunk_size_must_be_positive(self):
        for chunk in (0, -1):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                self.metrics(Tensor([1.0]), Tensor([1.0]), chunk_elements=chunk)

    def test_logical_length_above_int32_uses_bounded_reductions(self):
        chunk = 1 << 24
        length = (1 << 31) + 7
        test = self
        operations, dot_sizes = [], []

        class LogicalTensor:
            """Uniform logical vector: no element storage, including for huge slices."""
            def __init__(self, value, size):
                self.value, self.size = value, size
                self.device = "cuda"

            def to(self, *, device, dtype):
                test.assertEqual(device, self.device)
                test.assertEqual(dtype, "fp32")
                self.bounded("float")
                return self

            def bounded(self, operation):
                test.assertLessEqual(self.size, chunk)
                operations.append((operation, self.size))

            def reshape(self, *shape):
                test.assertEqual(shape, (-1,))
                return self

            def numel(self):
                return self.size

            def __getitem__(self, key):
                start, stop, step = key.indices(self.size)
                test.assertEqual(step, 1)
                return LogicalTensor(self.value, stop - start)

            def float(self):
                self.bounded("float")
                return self

            def __sub__(self, other):
                self.bounded("subtract")
                test.assertEqual(self.size, other.size)
                return LogicalTensor(self.value - other.value, self.size)

            def norm(self):
                self.bounded("norm")
                return Tensor([abs(self.value) * math.sqrt(self.size)])

            def abs(self):
                self.bounded("abs")
                return LogicalTensor(abs(self.value), self.size)

            def max(self):
                self.bounded("max")
                return Tensor([self.value])

        def isfinite(tensor):
            tensor.bounded("isfinite")
            return Tensor([math.isfinite(tensor.value)])

        def dot(a, r):
            a.bounded("dot")
            test.assertEqual(a.size, r.size)
            dot_sizes.append(a.size)
            return Tensor([a.value * r.value * a.size])

        self.torch.isfinite, self.torch.dot = isfinite, dot
        max_abs, rel_l2, cos_diff = self.metrics(LogicalTensor(1.0, length),
                                                LogicalTensor(2.0, length))
        self.assertEqual(max_abs, 1.0)
        self.assertAlmostEqual(rel_l2, 0.5)
        self.assertAlmostEqual(cos_diff, 0.0)
        self.assertEqual(dot_sizes, [chunk] * 128 + [7])
        self.assertEqual(sum(dot_sizes), length)
        for operation in ("float", "isfinite"):
            self.assertEqual(sum(size for name, size in operations if name == operation),
                             2 * length)


class MTPAccuracyTests(unittest.TestCase):
    def run_case(self, fault=None, batch=False, topk=1, device_memory=96 * 1024**3):
        torch = torch_double()
        torch.cuda.get_device_properties = lambda _: SimpleNamespace(total_memory=device_memory)
        calls, buffers = [], []
        state = Tensor([1.0, 2.0, 3.0])

        def reference(*args, **kw):
            calls.append("triton")
            if fault == "broken_reference":
                raise RuntimeError("reference failed")
            self.assertTrue(kw["disable_state_update"])
            buf = kw["intermediate_states_buffer"]
            buffers.append(buf)
            buf.fill_(1.0)
            if fault == "reference_state":
                args[9].fill_(2.0)
            return Tensor([1.0, 2.0, 3.0])

        def cuda(*args):
            calls.append("cuda")
            self.assertTrue(args[15])
            buf = args[16]
            buffers.append(buf)
            buf.fill_(2.0 if fault == "buffer" else 1.0)
            if fault == "buffer_nan":
                buf.fill_(math.nan)
            if fault == "buffer_inf":
                buf.fill_(math.inf)
            if fault == "cuda_state":
                args[9].fill_(2.0)
            out = Tensor([3.0, 2.0, 1.0] if fault == "output" else [1.0, 2.0, 3.0])
            if fault == "output_nan":
                out.fill_(math.nan)
            if fault == "output_inf":
                out.fill_(math.inf)
            return out

        inputs = [Tensor([1.0, 2.0, 3.0]) for _ in range(10)]
        inputs[7] = state
        mtp = SimpleNamespace(HAS_TRITON=fault != "missing_reference",
                              _make_tensors=lambda *a, **kw: inputs,
                              triton_fused_gating=reference)
        ns = {"torch": torch, "math": math, "io": io, "redirect_stdout": redirect_stdout,
              "datetime": datetime, "exit": sys.exit, "open": mock_open(),
              "test_fused_sigmoid_gating_recurrent_k_last_mtp": mtp,
              "fused_sigmoid_gating_delta_rule_forward_k_last": cuda}
        execute([function_node(FORGE, name) for name in
                 ("_precision_metrics", "klast_mtp_ut_test", "run_test_klast")], ns, FORGE)
        case = dict(batch_size=1, seqlen_q=3, num_heads_qk=1, num_heads_v=1,
                    head_dim_qk=1, head_dim_v=1, topk=topk)
        ns.update(parse_pla_string_re=lambda _: case, resolve_cu_seqlens=lambda _: None,
                  select_eagle_boundary_indices=lambda _: {0},
                  expand_mtp_subcases=lambda *a, **kw: [(3, topk, "test")],
                  run_cmd=lambda params, *a, **kw: ns["klast_mtp_ut_test"](**params))
        args = SimpleNamespace(format=None if batch else "case", caselist="cases" if batch else None,
                               kernel="k_last_mtp", perf=True)
        output = io.StringIO()
        code = 0
        with redirect_stdout(output):
            try:
                ns["run_test_klast"](args, case_data={"file": "cases", "cases": [case]})
            except SystemExit as error:
                code = error.code
        self.assertEqual(state.values, [1.0, 2.0, 3.0])
        if len(buffers) == 2:
            self.assertIsNot(buffers[0].storage, buffers[1].storage)
        return code, output.getvalue(), calls

    def test_success_checks_both_outputs_with_independent_buffers(self):
        for batch, topk in itertools.product((False, True), (1, 2)):
            with self.subTest(batch=batch, topk=topk):
                code, output, calls = self.run_case(batch=batch, topk=topk)
                self.assertEqual(code, 0)
                self.assertEqual(calls, ["triton", "cuda"])
                if not batch:
                    self.assertIn("intermediate_states:", output)
                    self.assertIn("All tests passed!", output)
                self.assertIn("case pass!!!", output)

    def test_large_reference_cache_moves_to_host_without_masking_faults(self):
        for memory, moved in ((35, True), (36, False)):
            for fault in (None, "buffer", "buffer_nan", "output", "reference_state", "cuda_state"):
                with self.subTest(memory=memory, fault=fault), patch.object(
                        Tensor, "cpu", autospec=True, side_effect=lambda t: t.to(device="cpu")) as offload:
                    code, output, calls = self.run_case(fault, batch=True, device_memory=memory)
                    self.assertEqual(code, int(fault is not None))
                    self.assertEqual(calls, ["triton", "cuda"])
                    self.assertEqual(offload.call_count, int(moved))
                    self.assertIn("case fail!!!" if fault else "case pass!!!", output)

    def test_missing_and_broken_reference_fail_process_without_cuda(self):
        for fault, batch in itertools.product(("missing_reference", "broken_reference"), (False, True)):
            with self.subTest(fault=fault, batch=batch):
                code, output, calls = self.run_case(fault, batch)
                self.assertEqual(code, 1)
                self.assertNotIn("cuda", calls)
                self.assertIn("case fail!!!", output)
                self.assertNotIn("All tests passed!", output)
                self.assertNotIn("case pass!!!", output)

    def test_nonfinite_output_and_cache_fail_process(self):
        for fault in ("buffer_nan", "buffer_inf", "output_nan", "output_inf"):
            with self.subTest(fault=fault):
                code, output, _ = self.run_case(fault)
                self.assertEqual(code, 1)
                self.assertIn("Failed tests:", output)
                self.assertNotIn("All tests passed!", output)

    def test_buffer_output_and_source_state_mismatches_fail_process(self):
        for fault, batch, topk in itertools.product(
                ("buffer", "output", "reference_state", "cuda_state"), (False, True), (1, 2)):
            with self.subTest(fault=fault, batch=batch, topk=topk):
                code, output, calls = self.run_case(fault, batch, topk)
                self.assertEqual(code, 1)
                self.assertEqual(calls, ["triton", "cuda"])
                self.assertIn("Failed tests:", output)
                self.assertNotIn("All tests passed!", output)
                self.assertNotIn("case pass!!!", output)


class ForgeExceptionTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(batch_size=1, num_heads_qk=1, num_heads_v=1,
                         head_dim_qk=1, head_dim_v=1)
        self.calls = 0
        ns = {"torch": torch_double(), "io": io, "redirect_stdout": redirect_stdout,
              "parse_pla_string_re": lambda _: self.case,
              "resolve_cu_seqlens": lambda _: None, "run_cmd": self.run_cmd}
        execute([function_node(FORGE, "run_test_klast")], ns, FORGE)
        self.runner = ns["run_test_klast"]

    def run_cmd(self, *args, **kwargs):
        self.calls += 1
        print("captured diagnostic before failure", end="")
        raise self.error

    def run_case(self, batch, perf=False):
        args = SimpleNamespace(format=None if batch else "case",
                               caselist="cases" if batch else None, kernel="k_last", perf=perf)
        # A second case must never run after a device exception.
        self.runner(args, case_data={"file": "cases", "cases": [self.case, self.case]})

    def test_runtime_error_replays_output_marks_failure_and_preserves_traceback(self):
        for batch, perf in itertools.product((False, True), (False, True)):
            with self.subTest(batch=batch, perf=perf):
                self.error = RuntimeError("device failure")
                self.calls = 0
                output = io.StringIO()
                with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "device failure") as raised:
                    try:
                        self.run_case(batch, perf)
                    except RuntimeError as error:
                        traceback = error.__traceback__
                        raise
                self.assertIs(raised.exception, self.error)
                frames = []
                while traceback is not None:
                    frames.append(traceback.tb_frame.f_code.co_name)
                    traceback = traceback.tb_next
                self.assertEqual(frames.count("run_test_klast"), 1)
                self.assertEqual(frames[-1], "run_cmd")
                self.assertEqual(self.calls, 1)
                self.assertIn("captured diagnostic before failure\n--- case fail!!! ---", output.getvalue())
                self.assertEqual(output.getvalue().count("case fail!!!"), 1)
                self.assertNotIn("case pass!!!", output.getvalue())
                self.assertNotIn("SUMMARY", output.getvalue())

    def test_system_exit_and_keyboard_interrupt_are_not_caught(self):
        for batch, error in itertools.product((False, True), (SystemExit(7), KeyboardInterrupt())):
            with self.subTest(batch=batch, error=type(error).__name__):
                self.error = error
                self.calls = 0
                output = io.StringIO()
                with redirect_stdout(output), self.assertRaises(type(error)) as raised:
                    self.run_case(batch)
                self.assertIs(raised.exception, error)
                self.assertEqual(self.calls, 1)
                self.assertNotIn("case fail!!!", output.getvalue())
                self.assertNotIn("case pass!!!", output.getvalue())


class PageStrideTests(unittest.TestCase):
    def run_pool_checks(self, fault=None, page_pad=3):
        body = function_node(KDA_DECODE, "_run_case").body
        build = next(node for node in body if isinstance(node, ast.If)
                     and ast.unparse(node.test) == "page_pad > 0")
        start = next(i + 1 for i, node in enumerate(body) if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "cu")
        end = next(i for i in range(start, len(body)) if isinstance(body[i], ast.If)
                   and ast.unparse(body[i].test) == "pad_last and N > 1")
        null_check = body[-1]
        torch = torch_double()
        ns = {"torch": torch, "page_pad": page_pad, "H": 1, "D": 2,
              "max_slots": 3, "device": "cuda", "scale": 0.5, "is_sglang": False}
        submitted = []

        def update(pool, side):
            self.assertEqual(pool.stride(0), 4 + page_pad)
            submitted.append(pool)
            pool[1].fill_(2.0)
            if fault == side + "_gap":
                pool.storage[4] = -1.0
            if fault == "both_null":
                pool[0].fill_(2.0)

        def reference(*args):
            update(args[7], "reference")
            return Tensor([1.0])

        def cuda(**kw):
            update(kw["initial_state"], "kernel")
            kw["out"].fill_(1.0)
            return kw["out"], kw["initial_state"]

        def assert_close(tag, ref, actual, ratio):
            self.assertEqual(ref.values, actual.values, tag)

        ns.update({name: Tensor([1.0]) for name in
                   ("q", "k", "v", "raw_g", "raw_beta", "A_log", "dt_bias", "cu",
                    "indices", "num_accepted")})
        ns.update(_reference=reference, fused_recurrent_kda=cuda, assert_close=assert_close)
        with redirect_stdout(io.StringIO()):
            execute([build, *body[start:end], null_check], ns, KDA_DECODE)
        self.assertEqual(len(submitted), 2)
        self.assertIsNot(submitted[0].storage, submitted[1].storage)
        self.assertIsNot(submitted[0].storage, ns["pool"].storage)
        self.assertIsNot(submitted[1].storage, ns["pool"].storage)
        self.assertEqual(ns["pool"][1].values, [1.0] * 4)
        if page_pad:
            gaps = ns["pool_raw"].view(3, 4 + page_pad)[:, 4:]
            self.assertEqual(gaps.values, [12345.0] * (3 * page_pad))

    def test_independent_pools_preserve_submitted_strides(self):
        for page_pad in (0, 3):
            with self.subTest(page_pad=page_pad):
                self.run_pool_checks(page_pad=page_pad)

    def test_page_gap_writes_are_rejected(self):
        for side in ("reference", "kernel"):
            with self.subTest(side=side), self.assertRaisesRegex(AssertionError, "page gaps"):
                self.run_pool_checks(fault=side + "_gap")

    def test_reserved_null_row_writes_are_rejected(self):
        with self.assertRaisesRegex(AssertionError, "vllm_null_row"):
            self.run_pool_checks(fault="both_null")


def scalar_kda_fp16(torch, inp, lower_bound, fuse_output_norm, norm_eps):
    """Independent CPU oracle using scalar convolutions and per-head matrix-vector products."""
    batch, heads = inp["num_seqs"], inp["num_heads"]
    head_dim = inp["state_seed"].shape[-1]
    dim = heads * head_dim
    conv = inp["conv_seed"].float().clone()
    state = inp["state_seed"].float().clone()
    out = torch.empty(1, batch, heads, head_dim, dtype=torch.float32)
    for b in range(batch):
        slot = int(inp["state_indices"][b])
        mixed = torch.empty(3 * dim, dtype=torch.float32)
        for c in range(3 * dim):
            taps = conv[slot, c].clone()
            x = inp["packed_x"][b, c].float().reshape(1)
            acc = torch.dot(inp["weight"][c].float(), torch.cat([taps, x]))
            mixed[c] = acc * acc.sigmoid()
            conv[slot, c] = torch.cat([taps[1:], x])
        for h in range(heads):
            start, end = h * head_dim, (h + 1) * head_dim
            q = mixed[start:end]
            k = mixed[dim + start:dim + end]
            v = mixed[2 * dim + start:2 * dim + end]
            q = q / torch.sqrt(torch.dot(q, q) + 1e-6) / math.sqrt(head_dim)
            k = k / torch.sqrt(torch.dot(k, k) + 1e-6)
            g = inp["raw_g"][0, b, h].float() + inp["dt_bias"][start:end].float()
            a = inp["A_log"][h].float().exp()
            if lower_bound is None:
                decay = torch.exp(-a * torch.nn.functional.softplus(g))
            else:
                decay = torch.exp(lower_bound * torch.sigmoid(a * g))
            decayed = state[slot, h] * decay[None, :]
            delta = (v - torch.mv(decayed, k)) * inp["raw_beta"][0, b, h].float().sigmoid()
            updated = decayed + torch.outer(delta, k)
            state[slot, h] = updated
            output = torch.mv(updated, q)
            if fuse_output_norm:
                output = output * torch.rsqrt(output.square().mean() + norm_eps)
                output = output * inp["norm_weight"].float()
                output = output * inp["output_gate"][b, h].float().sigmoid()
            out[0, b, h] = output
    return out.to(torch.float16), state, conv.to(torch.float16)


class FusionFP16CPUAccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("optional real Torch CPU regressions require torch")
        cls.torch = torch
        cls.ns = {"torch": torch, "math": math, "DEVICE": "cpu"}
        tree = ast.parse((ROOT / KDA_FUSION).read_text())
        functions = {"build_inputs", "_to_fp16", "_silu", "torch_reference_fp16"}
        constants = {"D", "W", "NORM_EPS", "SCALE"}
        nodes = [node for node in tree.body
                 if (isinstance(node, ast.FunctionDef) and node.name in functions)
                 or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in constants)]
        execute(nodes, cls.ns, KDA_FUSION)

    def check_scalar_equivalence(self, lower_bound, fuse_output_norm):
        torch = self.torch
        for head_dim, heads, batch in ((8, 1, 1), (8, 3, 4), (128, 2, 3)):
            with self.subTest(head_dim=head_dim, heads=heads, batch=batch):
                self.ns.update(D=head_dim, SCALE=1.0 / math.sqrt(head_dim))
                inp = self.ns["_to_fp16"](self.ns["build_inputs"](heads, batch, 967 + heads + batch))
                snapshots = {name: value.clone() for name, value in inp.items()
                             if isinstance(value, torch.Tensor)}
                self.assertEqual(inp["state_indices"].tolist(), list(range(batch, 0, -1)))
                self.assertFalse(inp["conv_seed"].is_contiguous())
                expected = scalar_kda_fp16(torch, inp, lower_bound, fuse_output_norm, self.ns["NORM_EPS"])
                actual = self.ns["torch_reference_fp16"](inp, lower_bound, fuse_output_norm)
                out, state, conv = actual
                self.assertEqual(out.shape, (1, batch, heads, head_dim))
                self.assertEqual(tuple(t.dtype for t in actual),
                                 (torch.float16, torch.float32, torch.float16))
                torch.testing.assert_close(out, expected[0], atol=1e-6, rtol=1e-3)
                torch.testing.assert_close(state, expected[1], atol=1e-7, rtol=1e-5)
                torch.testing.assert_close(conv, expected[2], atol=0, rtol=0)
                for slot in (0, batch + 1):
                    torch.testing.assert_close(state[slot], inp["state_seed"][slot], atol=0, rtol=0)
                    torch.testing.assert_close(conv[slot], inp["conv_seed"][slot], atol=0, rtol=0)
                for b, slot in enumerate(inp["state_indices"].tolist()):
                    torch.testing.assert_close(conv[slot, :, :-1], inp["conv_seed"][slot, :, 1:], atol=0, rtol=0)
                    torch.testing.assert_close(conv[slot, :, -1], inp["packed_x"][b], atol=0, rtol=0)
                    self.assertFalse(torch.equal(state[slot], inp["state_seed"][slot]))
                for name, original in snapshots.items():
                    torch.testing.assert_close(inp[name], original, atol=0, rtol=0)

    def test_bounded_decay_with_output_norm(self):
        self.check_scalar_equivalence(-5.0, True)

    def test_bounded_decay_without_output_norm(self):
        self.check_scalar_equivalence(-5.0, False)

    def test_softplus_decay_with_output_norm(self):
        self.check_scalar_equivalence(None, True)

    def test_softplus_decay_without_output_norm(self):
        self.check_scalar_equivalence(None, False)

    def test_reference_has_no_scalar_loops_or_tf32_matmul(self):
        for node in ast.walk(function_node(KDA_FUSION, "torch_reference_fp16")):
            self.assertNotIsInstance(node, (ast.For, ast.While, ast.MatMult))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, ("item", "matmul", "mm", "bmm", "einsum"))


if __name__ == "__main__":
    unittest.main()
