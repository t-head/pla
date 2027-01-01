"""CPU checks for consistent native KDA host/device numerical build modes."""
import argparse
import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Optional, Tuple, Union
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
NAMESPACES = ("pla.decode.kda_replayssm_sglang", "pla.decode.kda_replayssm_vllm")


def kda_extensions(value):
    # Evaluate the real KDA extension construction without importing torch or
    # invoking setuptools/build_ext. The compiler argument lists are the result
    # under test, not a separate reimplementation of their construction.
    tree = ast.parse((ROOT / "setup.py").read_text())
    loop = next(node for node in tree.body if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and node.target.id == "kda_namespace")
    module = ast.Module(body=[loop], type_ignores=[])
    captured = []

    class CapturedExtension(dict):
        pass

    def extension(**kwargs):
        result = CapturedExtension(kwargs)
        captured.append(result)
        return result

    namespace = dict(os=os, here=str(ROOT), NAMESPACES=NAMESPACES,
                     HGCC_THREADS="2", ext_modules=[], Extension=extension)
    with patch.dict(os.environ):
        os.environ.pop("PLA_KDA_NATIVE_FP64_REPAIR", None)
        if value is not None:
            os.environ["PLA_KDA_NATIVE_FP64_REPAIR"] = value
        exec(compile(module, str(ROOT / "setup.py"), "exec"), namespace)
    return captured


class KDANumericalBuildModeTests(unittest.TestCase):
    def test_default_and_explicit_modes_match_host_and_device(self):
        for value, expected in ((None, "0"), ("0", "0"), ("1", "1")):
            with self.subTest(value=value):
                extensions = kda_extensions(value)
                self.assertEqual([e["name"] for e in extensions],
                                 [n + "._C" for n in NAMESPACES])
                for extension in extensions:
                    self.assertTrue(extension.ppu_cuda_compat_headers)
                    targets = extension["extra_compile_args"]["hgcc"]
                    self.assertIn("-arch=ppu_10", targets)
                    self.assertIn("-arch=ppu_15", targets)
                    for compiler in ("cxx", "hgcc"):
                        defines = [flag for flag in extension["extra_compile_args"][compiler]
                                   if flag.startswith("-DPLA_KDA_NATIVE_FP64_REPAIR")]
                        self.assertEqual(defines, ["-DPLA_KDA_NATIVE_FP64_REPAIR=" + expected])

    def test_invalid_mode_is_rejected_before_extension_creation(self):
        for value in ("", "2", "true", "-1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                    kda_extensions(value)


class ReplaySSMWrapperContractTests(unittest.TestCase):
    def setUp(self):
        class View:
            def __init__(self, shape, base=None):
                self.shape, self.ndim = shape, len(shape)
                self.base = base if base is not None else self

            def transpose(self, a, b):
                shape = list(self.shape)
                shape[a], shape[b] = shape[b], shape[a]
                return View(tuple(shape), self.base)

            def contiguous(self):
                return self

        self.View = View
        self.calls = []
        extension = SimpleNamespace(**{
            name: lambda *args, name=name: self.calls.append((name, args))
            for name in ("verify_dspark", "fold_all_layers", "conv_window_scatter",
                         "kda_step_fold_commit", "kda_step_fold_materialize")})
        path = ROOT / "pla/decode/kda_replayssm_sglang/__init__.py"
        tree = ast.parse(path.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.namespace = dict(torch=SimpleNamespace(Tensor=View), Optional=Optional,
                              Tuple=Tuple, Union=Union, _C=extension, TILE_K=128)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), self.namespace)

    def test_commit_auto_is_view_only_and_forwards_both_source_mappings(self):
        for shape in ((2, 8, 256, 3), (2, 8, 3, 256), (2, 8, 3, 3)):
            with self.subTest(shape=shape):
                self.calls.clear()
                dst, src = self.View(shape), self.View((2, 7, 4, *shape[-2:]))
                state = SimpleNamespace(temporal=object(), replayssm_rawv=object(),
                    replayssm_rawk=self.View((2, 4, 2, 4, 128)), replayssm_g=object(),
                    replayssm_beta=object(), conv=[dst], intermediate_conv_window=[src])
                rings, sources = object(), object()
                self.namespace["commit_kda_replayssm_after_verify"](
                    spec_state=state, state_batch_indices=object(), accept_lens=object(),
                    last_correct_step_indices=object(), mamba_track_indices=object(),
                    mamba_steps_to_track=object(), ring_indices=rings, src_indices_raw=sources)
                self.assertIs(self.calls[0][1][-1], rings)
                for _, args in self.calls[1:]:
                    self.assertIs(args[-1], sources)
                    self.assertIs(args[0].base, dst)
                    self.assertIs(args[1].base, src)
                    self.assertEqual(args[0].shape[-2:],
                                     (256, 3) if 256 in shape else (3, 3))

    def test_step_fold_rollback_requires_verify_scratch(self):
        commit = self.namespace["kda_step_fold_commit"]
        args = dict(pending_lens=object(), commit_indices=object(),
                    accept_lens=object(), spec_len=4)
        with self.assertRaisesRegex(ValueError, "intermediate_state_indices"):
            commit(**args, conv_state=object(), intermediate_conv_window=object(),
                   last_correct_step_indices=object())
        self.assertEqual(self.calls, [])
        commit(**args)
        self.assertEqual([name for name, _ in self.calls], ["kda_step_fold_commit"])

    def test_step_fold_materialize_requires_one_mapping(self):
        materialize = self.namespace["kda_step_fold_materialize"]
        args = dict(recurrent_state=object(), d_cache=object(), k_cache=object(),
                    g_cache=object(), pending_lens=object(), state_batch_indices=object())
        filtered, exported = [0, -1], [0, 3]
        with self.assertRaises(TypeError):
            materialize(**args, record_indices=exported)
        with self.assertRaises(ValueError):
            materialize(**args)
        with self.assertRaises(ValueError):
            materialize(**args, commit_indices=filtered, export_record_indices=exported)
        self.assertEqual(self.calls, [])
        materialize(**args, commit_indices=filtered)
        materialize(**args, export_record_indices=exported)
        self.assertIs(self.calls[0][1][-1], filtered)
        self.assertIs(self.calls[1][1][-1], exported)

    def test_signature_and_prelaunch_errors(self):
        path = ROOT / "pla/decode/kda_replayssm_sglang/__init__.py"
        functions = [node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef)]
        for node in functions:
            self.assertFalse(node.args.args)
            self.assertIsNone(node.args.kwarg)
        commit = self.namespace["commit_kda_replayssm_after_verify"]
        kwargs = dict(spec_state=object(), state_batch_indices=object(),
                      accept_lens=object(), last_correct_step_indices=object())
        with self.assertRaisesRegex(ValueError, "together"):
            commit(**kwargs, mamba_track_indices=object())
        with self.assertRaisesRegex(ValueError, "conv_state_layout"):
            commit(**kwargs, conv_state_layout="invalid")
        with self.assertRaises(TypeError):
            commit(**kwargs, unknown_argument=None)
        self.assertEqual(self.calls, [])


class ReplaySSMBenchmarkTests(unittest.TestCase):
    def functions(self, **namespace):
        path = ROOT / "scripts/decode/kda_mtp_sglang/bench_latency.py"
        tree = ast.parse(path.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        return namespace

    def test_timed_call_retains_graph_and_validates_mode(self):
        events = []

        class Graph:
            def __enter__(self):
                events.append("capture")

            def __exit__(self, *args):
                events.append("end")

            def replay(self):
                events.append("replay")

        torch = SimpleNamespace(cuda=SimpleNamespace(
            synchronize=lambda: events.append("sync"), CUDAGraph=Graph,
            graph=lambda graph: graph))
        timed_call = self.functions(torch=torch)["timed_call"]
        fn = lambda: events.append("call")
        self.assertIs(timed_call(fn, "eager"), fn)
        self.assertEqual(events, [])
        with self.assertRaisesRegex(ValueError, "eager or graph"):
            timed_call(fn, "invalid")
        replay = timed_call(fn, "graph")
        self.assertEqual(events, ["call", "sync", "capture", "call", "end"])
        replay()
        self.assertEqual(events[-1], "replay")

    def test_stdout_only_both_modes_use_same_representative_shapes(self):
        properties = SimpleNamespace(name="test", major=8, minor=9, multi_processor_count=39)
        torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None,
                                get_device_properties=lambda index: properties))
        calls = []

        fold_options = []

        def bench(shapes, reps, inner, mode, mapped, **kwargs):
            calls.append((shapes, reps, inner, mode, mapped))
            if kwargs:
                fold_options.append(kwargs)
            return {"sample": 1.0}

        namespace = self.functions(torch=torch, argparse=argparse, json=json, os=os,
                                  VERIFY_SHAPES=[(1, 12, 7), (4, 12, 7), (16, 12, 7)],
                                  FOLD_SHAPES=[(1, 12, 69), (4, 12, 69), (16, 12, 69)])
        namespace.update(bench_verify=bench, bench_fold=bench)
        backend = SimpleNamespace(_C=SimpleNamespace(__file__="isolated/_C.so"))
        stdout = io.StringIO()
        argv = ["bench", "--stdout-only", "--mode", "both", "--representative",
                "--mapped", "--reps", "2", "--inner", "3"]
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, {
                "pla": SimpleNamespace(), "pla.decode": SimpleNamespace(kda_mtp_sglang=backend)}), \
                patch("builtins.open", side_effect=AssertionError("unexpected file write")), \
                patch.object(os, "makedirs", side_effect=AssertionError("unexpected directory")), \
                redirect_stdout(stdout):
            namespace["main"]()
        self.assertEqual(len(calls), 4)
        self.assertEqual(fold_options, [{"accept_count": None, "ring_len": 16}] * 2)
        self.assertEqual([call[3] for call in calls], ["eager", "eager", "graph", "graph"])
        for shapes, reps, inner, mode, mapped in calls:
            self.assertEqual([shape[0] for shape in shapes], [1, 16])
            self.assertEqual((reps, inner, mapped), (2, 3, True))
        payload = json.loads(stdout.getvalue()[stdout.getvalue().index("{"):])
        self.assertEqual(payload["extension"], "isolated/_C.so")
        self.assertEqual(payload["eager"], payload["graph"])

    def test_verify_layout_symbol_probe_handles_missing_kineto_cuda(self):
        import re

        path = ROOT / "scripts/decode/kda_mtp_sglang/test_verify_layouts.py"
        tree = ast.parse(path.read_text())
        wanted = {"kineto_cuda_available", "assert_dispatched_kernel"}
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in wanted]

        def load(supported, events=None, kineto=True):
            calls = []

            class Profile:
                def __init__(self, activities):
                    calls.append(("profile", activities))

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def events(self):
                    return [SimpleNamespace(name=name) for name in (events or [])]

            activities = SimpleNamespace(CPU="cpu", CUDA="cuda")
            torch = SimpleNamespace(
                autograd=SimpleNamespace(kineto_available=lambda: kineto),
                cuda=SimpleNamespace(synchronize=lambda: calls.append(("sync",))),
                profiler=SimpleNamespace(
                    ProfilerActivity=activities,
                    supported_activities=lambda: set(supported),
                    profile=Profile,
                ),
            )
            ns = {"torch": torch, "re": re}
            exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), ns)
            return ns, calls

        ns, calls = load({"cpu"})
        self.assertFalse(ns["kineto_cuda_available"]())
        self.assertFalse(ns["assert_dispatched_kernel"](
            lambda: calls.append(("invoke",)), r"verify_steps_kernel"))
        self.assertEqual(calls, [])

        ns, calls = load({"cpu", "cuda"}, events=["verify_steps_kernel<2, 1, false, Out::kNormTc02S2, false, float>"])
        self.assertTrue(ns["kineto_cuda_available"]())
        self.assertTrue(ns["assert_dispatched_kernel"](
            lambda: calls.append(("invoke",)), r"verify_steps_kernel<2,\s*1,"))
        self.assertEqual(calls, [("profile", ["cuda"]), ("invoke",), ("sync",)])

        ns, _ = load({"cpu", "cuda"}, events=["other_kernel"])
        with self.assertRaises(AssertionError):
            ns["assert_dispatched_kernel"](lambda: None, r"verify_steps_kernel<2,\s*1,")


if __name__ == "__main__":
    unittest.main()
