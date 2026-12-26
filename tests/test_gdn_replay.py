# SPDX-License-Identifier: Apache-2.0
"""Compact Replay API tests: adjacent upstream cases + NEW independent FP64 oracle.

Pinned SGLang @0b282374 exposes four public functions, including after_verify.
The numerical oracle and helper contract tests are independent local coverage.
This is NOT a complete extraction. Fold64 slots/acceptance/strides/null/tracking/
256 rounds and the two GQA128 configurations are adapted from adjacent tests.
Raw-fold's 2*FP32-eps tolerance is intentionally NOT claimed for compact math.

Offline: python -B tests/test_gdn_replay.py --suite static [--sglang-root PATH]
CPU:     python -B tests/test_gdn_replay.py --suite oracle --device cpu
Device:  python -B tests/test_gdn_replay.py --suite device --device cuda:0
         [--sglang-root PATH]  # original-file differential; otherwise NOT_RUN
No implicit GPU selection. Missing dependencies and skips are not counted as passes.
"""
import argparse
import ast
import importlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "decode" / "gdn_replayssm"
sys.path.insert(0, str(SCRIPTS))
from reference import (  # noqa: E402
    ADJACENT_TESTS, Case, MUTATED, PUBLIC_FUNCTIONS, SOURCE_COMMIT, SOURCE_SHA256,
    TOLERANCES, UPSTREAM_CASES, clone_tree, compact_kwargs, cursor_kwargs,
    decode_kwargs, history_state, make_case, normalized, oracle_compact,
    oracle_cursor, oracle_decode, recurrent_step, restore_mutated,
    snapshot_mutated, strided_int, torch_module,
)
from upstream import check_source, load_conv_scatter, load_upstream  # noqa: E402

OPTIONS = argparse.Namespace(device=None, sglang_root=None)


class StaticTests(unittest.TestCase):
    def test_ast_no_torch_needed(self):
        files = (Path(__file__).resolve(), SCRIPTS / "reference.py", SCRIPTS / "upstream.py")
        for path in files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            compile(tree, str(path), "exec")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", source)

    def test_provenance_and_fixed_budgets(self):
        self.assertEqual(SOURCE_COMMIT, "0b2823747c9e6efef72a885986ce2cb306e42a9b")
        self.assertEqual(len(SOURCE_SHA256), 64)
        self.assertEqual(len(ADJACENT_TESTS), 2)
        self.assertEqual(TOLERANCES["float32"]["output"], (1e-4, 1e-3))
        self.assertEqual(TOLERANCES["bfloat16"]["state"], (3e-3, 1e-2))
        self.assertEqual(TOLERANCES["float16"]["output"], (5e-4, 3e-3))
        for config in UPSTREAM_CASES.values():
            Case(**config).validate()

    def test_cursor_equations_without_torch(self):
        # Includes zero acceptance on a current flush: wp becomes zero, but base
        # does NOT move. Replay index, not physical state index, owns cursors.
        data = dict(case=Case(), replay_indices=[3, 1, -1, 2],
                    ssm_state_indices=[5, 2, -1, 7],
                    accept_lens=[0, 1, 4, 4], write_pos=[99, 8, 4, 7],
                    cache_base=[99, 14, 14, 14], is_flush=[0, 1, 0, 1], null_block_id=-1)
        oracle_cursor(data)
        self.assertEqual(data["write_pos"], [99, 1, 8, 0])
        self.assertEqual(data["cache_base"], [99, 6, 14, 14])
        self.assertEqual(data["is_flush"], [0, 0, 0, 0])  # equality at 8+2T=L
        data["accept_lens"] = [1, 0, 0, 1]
        oracle_cursor(data)
        self.assertEqual(data["write_pos"][2], 9)
        self.assertEqual(data["is_flush"][2], 1)  # strict >, not >=

    def test_optional_source_fingerprint(self):
        if OPTIONS.sglang_root is None:
            self.skipTest("source fingerprint NOT_RUN: no --sglang-root")
        source, metadata = check_source(OPTIONS.sglang_root)
        self.assertTrue(metadata["sha_verified"])
        functions = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
        self.assertTrue(set(PUBLIC_FUNCTIONS) <= functions.keys())
        circular = functions["commit_gdn_replayssm_circular"].args
        self.assertFalse(circular.args)
        self.assertIn("d_residual_cache", [x.arg for x in circular.kwonlyargs])


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = torch_module()  # missing torch is an error, not a passing skip

    def test_hand_computed_fp64_step(self):
        t = self.torch
        state, delta = recurrent_step(t.tensor([[[2.0]]], dtype=t.float64),
                                      t.tensor([[1.0]], dtype=t.float64),
                                      t.tensor([[3.0]], dtype=t.float64),
                                      t.tensor([0.0], dtype=t.float64),
                                      t.tensor([0.5], dtype=t.float64))
        self.assertEqual(state.dtype, t.float64)
        self.assertEqual(float(delta), 0.5)
        self.assertEqual(float(state), 2.5)
        zero = normalized(t.zeros(1, 64, dtype=t.float64))
        self.assertTrue(t.equal(zero, t.zeros_like(zero)))

    def test_sequential_compact_equals_closed_form(self):
        t = self.torch
        data = make_case(Case(layers=2))
        c = data["case"]
        for layer in range(c.layers):
            for row in range(c.B):
                slot, replay = int(data["ssm_state_indices"][row]), int(data["replay_indices"][row])
                p = (t.arange(c.history) + int(data["cache_base"][replay])) % c.L
                g = data["g_cache"][layer, replay][:, p].double()
                d = (data["d_cache"][layer, replay][:, p].double()
                     + data["rawv_cache"][layer, replay][:, p].double())
                k = (data["k_cache"][layer, replay][:, p].double()
                     + data["rawk_cache"][layer, replay][:, p].double())
                k = k.repeat_interleave(c.HV // c.H, dim=0)
                weights = (g.sum(-1, keepdim=True) - g.cumsum(-1)).exp()
                expected = data["checkpoint_state"][layer, slot].double() * g.sum(-1).exp()[:, None, None]
                expected += t.einsum("htv,htk,ht->hvk", d, k, weights)
                t.testing.assert_close(history_state(data, layer, row, residual=True), expected,
                                       atol=1e-12, rtol=1e-12)

    def test_cache_encoding_and_lifetime(self):
        t = self.torch
        for dtype in TOLERANCES:
            data = make_case(Case(dtype=dtype, layers=1, history=0))
            before = snapshot_mutated(data)
            snapshots = oracle_decode(data)
            self.assertTrue(t.equal(data["checkpoint_state"], before["checkpoint_state"]))
            for key in ("write_pos", "cache_base", "is_flush"):
                self.assertTrue(t.equal(data[key], before[key]))
            # Newly encoded high+low can materialize an accepted prefix, but
            # commit must only run after cursors include the accepted count.
            oracle_cursor(data, fold_every=True)
            oracle_compact(data)
            for row in range(data["case"].B):
                slot = int(data["ssm_state_indices"][row])
                n = int(data["accept_lens"][row])
                atol, rtol = TOLERANCES[dtype]["state"]
                t.testing.assert_close(data["checkpoint_state"][0, slot].double(),
                                       snapshots[0, row][n - 1], atol=atol, rtol=rtol)
            replay = data["replay_indices"].long()
            self.assertTrue(t.equal(data["write_pos"][replay], t.zeros(3, dtype=t.int32)))


class DeviceTests(unittest.TestCase):
    differential_exclusions = set()

    @classmethod
    def setUpClass(cls):
        if OPTIONS.device is None:
            raise unittest.SkipTest("device suite NOT_RUN: explicit --device cuda:N required")
        cls.torch = torch_module()
        device = cls.torch.device(OPTIONS.device)
        if device.type != "cuda" or device.index is None:
            raise ValueError("device suite requires explicit cuda:N")
        cls.torch.cuda.set_device(device)
        cls.device = str(device)
        cls.api = importlib.import_module("pla.decode.gdn_replayssm_sglang")
        for name in PUBLIC_FUNCTIONS:
            if not callable(getattr(cls.api, name, None)):
                raise AssertionError(f"missing compact Replay API: {name}")
        cls.upstream = None
        if OPTIONS.sglang_root:
            props = cls.torch.cuda.get_device_properties(device)
            cls.upstream = load_upstream(
                OPTIONS.sglang_root,
                tf32_supported=not cls.torch.version.hip and props.major >= 8,
                gfx95_supported="gfx95" in getattr(props, "gcnArchName", ""))

    def assert_close(self, actual, expected, dtype, kind="state"):
        atol, rtol = TOLERANCES[dtype][kind]
        self.torch.testing.assert_close(actual.double(), expected.double(), atol=atol, rtol=rtol)

    def write_masks(self, data, operation, mode="verify", track=None, steps=None):
        """Structural write footprint; never infer untouched cells by float equality."""
        masks = {name: self.torch.zeros_like(data[name], dtype=self.torch.bool)
                 for name in MUTATED if data[name] is not None}
        c = data["case"]
        for row in range(c.B):
            slot, replay = int(data["ssm_state_indices"][row]), int(data["replay_indices"][row])
            if operation == "cursor":
                if slot > data["null_block_id"]:
                    for name in ("write_pos", "cache_base", "is_flush"):
                        masks[name][replay] = True
                continue
            if operation == "decode":
                bos, eos = (int(x) for x in data["query_start_loc"][row:row + 2])
                if slot <= data["null_block_id"]:
                    if mode != "flush":
                        masks["out"][:, bos:eos] = True
                    continue
                flush = bool(data["is_flush"][replay])
                if (mode == "verify" and flush) or (mode == "flush" and not flush):
                    continue
                wp, base = int(data["write_pos"][replay]), int(data["cache_base"][replay])
                if flush and wp > 0:
                    masks["checkpoint_state"][:, slot] = True
                masks["out"][:, bos:eos] = True
                paired = data["rawv_cache"] is not None and data["rawk_cache"] is not None
                for offset in range(min(eos - bos, c.L - wp)):
                    p = (base + wp + offset) & (c.L - 1)
                    for name in ("d_cache", "k_cache"):
                        masks[name][:, replay, :, p] = True
                    masks["g_cache"][:, replay, :, p] = True
                    if paired:
                        for name in ("rawv_cache", "rawk_cache"):
                            masks[name][:, replay, :, p] = True
                        if data["beta_cache"] is not None:
                            masks["beta_cache"][:, replay, :, p] = True
                continue
            if slot <= data["null_block_id"]:
                continue
            if bool(data["is_flush"][replay]):
                masks["checkpoint_state"][:, slot] = True
                for name in ("write_pos", "cache_base", "is_flush"):
                    masks[name][replay] = True
            if track is not None and steps is not None and int(track[row]) > data["null_block_id"] and int(steps[row]) >= 0:
                masks["checkpoint_state"][:, int(track[row])] = True
        return masks

    def compare(self, actual, expected, before):
        t = self.torch
        raw = expected["beta_cache"] is not None
        for name in MUTATED:
            if actual[name] is None:
                self.assertIsNone(expected[name])
                continue
            a, e = actual[name], expected[name]
            if not a.is_floating_point() or (raw and name in ("rawv_cache", "rawk_cache")):
                self.assertTrue(t.equal(a, e), name)
            elif not (not raw and name in ("rawv_cache", "rawk_cache")):
                self.assert_close(a, e, actual["case"].dtype, "output" if name == "out" else "state")
            # Every unmodified location is a bitwise canary, including rejected
            # history entries, inactive/null slots, output rows and cursor holes.
            mask = ~self.writable[name]
            self.assertTrue(t.equal(a[mask], before[name][mask]), f"untouched {name}")
        if not raw:
            for hi, lo in (("d_cache", "rawv_cache"), ("k_cache", "rawk_cache")):
                if actual[lo] is not None:
                    self.assert_close(actual[hi].double() + actual[lo].double(),
                                      expected[hi].double() + expected[lo].double(), actual["case"].dtype)

    def upstream_fixture(self, data):
        # Original wrappers do not pass cursor-vector strides. Use the same
        # logical cursor values in their supported contiguous layout; CUDA
        # retains the original strided fixture and all untouched-cell canaries.
        direct = clone_tree(data)
        for name in ("write_pos", "cache_base", "is_flush"):
            direct[name] = direct[name].contiguous()
        return direct

    def run_decode(self, data, mode="verify", normalize=True, scale=None):
        self.writable = self.write_masks(data, "decode", mode)
        before = snapshot_mutated(data)
        expected = clone_tree(data)
        oracle_decode(expected, mode=mode, normalize=normalize, scale=scale)
        direct = self.upstream_fixture(data) if self.upstream and data["q"].numel() else None
        if self.upstream and not data["q"].numel():
            self.differential_exclusions.add("zero-token verify: original Triton makes unmasked Q/K loads and faults; CUDA is checked against the oracle")
        for layer in range(data["case"].layers):
            kwargs = decode_kwargs(data, layer, mode=mode, normalize=normalize, scale=scale)
            result = self.api.gdn_replayssm_spec_decode(**kwargs)
            self.assertIs(result, kwargs["out"])
            if direct is not None:
                self.upstream.gdn_replayssm_spec_decode(**decode_kwargs(
                    direct, layer, mode=mode, normalize=normalize, scale=scale))
        self.compare(data, expected, before)
        if direct is not None:
            self.compare(data, direct, before)
        return data

    def run_cursor(self, data, fold_every=False, cache_buf_len=None):
        self.writable = self.write_masks(data, "cursor")
        before = snapshot_mutated(data)
        expected, direct = clone_tree(data), self.upstream_fixture(data) if self.upstream else None
        oracle_cursor(expected, fold_every=fold_every, cache_buf_len=cache_buf_len)
        self.api.commit_gdn_replayssm_spec(**cursor_kwargs(data, fold_every=fold_every, cache_buf_len=cache_buf_len))
        self.compare(data, expected, before)
        if direct is not None:
            self.upstream.commit_gdn_replayssm_spec(**cursor_kwargs(direct, fold_every=fold_every, cache_buf_len=cache_buf_len))
            self.compare(data, direct, before)

    def run_compact(self, data, track=None, steps=None, residual=True):
        self.writable = self.write_masks(data, "compact", track=track, steps=steps)
        before = snapshot_mutated(data)
        expected, direct = clone_tree(data), self.upstream_fixture(data) if self.upstream and data["case"].B else None
        if self.upstream and not data["case"].B:
            self.differential_exclusions.add("zero-row compact commit: original uses a zero-dimensional grid; CUDA is checked against the oracle")
        oracle_compact(expected, track, steps, residual=residual)
        self.api.commit_gdn_replayssm_circular(**compact_kwargs(data, track, steps, residual=residual))
        self.compare(data, expected, before)
        if direct is not None:
            self.upstream.commit_gdn_replayssm_circular(**compact_kwargs(direct, track, steps, residual=residual))
            self.compare(data, direct, before)

    def test_verify_shapes_dtypes_and_strides(self):
        for config in UPSTREAM_CASES.values():
            for dtype in TOLERANCES:
                for state_dtype in ("float32", dtype):
                    for strided in (False, True):
                        with self.subTest(config=config, dtype=dtype, state_dtype=state_dtype, strided=strided):
                            data = make_case(Case(**config, dtype=dtype, layers=1), device=self.device,
                                             state_dtype=state_dtype, strided=strided)
                            self.run_decode(data)

    def test_large_batch_projection_dispatch(self):
        for width in (1, 2, 3, 4, 6, 8):
            data = make_case(Case(B=128, H=1, HV=2, K=128, V=128,
                                  T=width, layers=1), device=self.device,
                             lengths=[1 + row % width for row in range(128)])
            data["is_flush"][data["replay_indices"][::7].long()] = 1
            self.run_decode(data)
        data = make_case(Case(B=128, H=1, HV=2, K=128, V=128,
                              layers=1), device=self.device, raw=True)
        self.run_decode(data)
        self.run_cursor(data, fold_every=True)

    def test_compat_tf32_specializations_with_varlen_and_flush(self):
        for batch, heads, width in ((8, 2, 2), (32, 4, 4), (32, 6, 4)):
            with self.subTest(batch=batch, value_heads=heads, width=width):
                data = make_case(Case(B=batch, H=2, HV=heads, K=128, V=128, T=width, layers=1),
                                 device=self.device, strided=False,
                                 lengths=[row % (width + 1) for row in range(batch)])
                data["is_flush"][data["replay_indices"][1::7].long()] = 1
                data["ssm_state_indices"][3] = -1
                self.run_decode(data)

    def test_t3_t4_i32_i8_projection_matches_fp64_and_graph(self):
        t = self.torch
        # Cover T3 eager/lean and T4 compat/eager/lean with the actual SGLang ABI.
        shapes = ((32, 2, 6, 3), (63, 2, 6, 3), (64, 2, 6, 3),
                  (20, 8, 24, 3), (85, 2, 6, 3), (69, 4, 12, 3),
                  (32, 2, 6, 4), (47, 2, 8, 4), (48, 2, 8, 4),
                  (85, 2, 6, 4), (64, 2, 8, 4))
        for batch, heads, value_heads, width in shapes:
            for precision in ("tf32", "ieee"):
                with self.subTest(B=batch, H=heads, HV=value_heads, T=width, dot=precision):
                    data = make_case(Case(B=batch, H=heads, HV=value_heads, K=128, V=128,
                                          T=width, L=16, layers=1), device=self.device,
                                     strided=False, lengths=[row % (width + 1) for row in range(batch)])
                    data["is_flush"][data["replay_indices"][1::7].long()] = 1
                    data["ssm_state_indices"][3] = -1
                    for name in ("ssm_state_indices", "replay_indices", "query_start_loc",
                                 "write_pos", "cache_base"):
                        self.assertEqual(data[name].dtype, t.int32)
                        self.assertTrue(data[name].is_contiguous())
                    self.assertEqual(data["is_flush"].dtype, t.int8)
                    self.assertEqual(data["checkpoint_state"].dtype, t.float32)
                    self.assertEqual(data["checkpoint_state"].data_ptr() % 16, 0)
                    self.assertIsNone(data["beta_cache"])
                    self.writable = self.write_masks(data, "decode", "verify")
                    before = snapshot_mutated(data)
                    expected = clone_tree(data)
                    oracle_decode(expected, mode="verify")
                    kwargs = decode_kwargs(data, mode="verify")
                    kwargs["dot_precision"] = precision
                    self.api.gdn_replayssm_spec_decode(**kwargs)
                    t.cuda.synchronize(self.device)
                    self.compare(data, expected, before)
                    restore_mutated(data, before)
                    stream = t.cuda.Stream(device=self.device)
                    stream.wait_stream(t.cuda.current_stream(self.device))
                    graph = t.cuda.CUDAGraph()
                    with t.cuda.graph(graph, stream=stream):
                        self.api.gdn_replayssm_spec_decode(**kwargs)
                    t.cuda.current_stream(self.device).wait_stream(stream)
                    for _ in range(2):
                        restore_mutated(data, before)
                        graph.replay()
                        t.cuda.synchronize(self.device)
                        self.compare(data, expected, before)

    def test_normalized_keys_match_across_lean_dispatch_boundary(self):
        t = self.torch
        for width in (3, 4):
            with self.subTest(T=width):
                data = make_case(Case(B=48, H=1, HV=8, T=width, K=128, V=128, layers=1),
                                 device=self.device, strided=False, lengths=[width] * 47 + [0])
                # This BF16 key can round differently if the four partial
                # norm sums are combined per lane before the warp reduction.
                key = data["k"][0, 0, 0]
                key.zero_()
                key[[0, 17, 32, 51, 64, 71, 85, 96, 105, 117, 119, 123]] = key.new_tensor(
                    [0.046630859375, 7.78125, 2.078125, 0.0147705078125, 0.08251953125,
                     2.4375, 0.1611328125, 1.1640625, 0.1298828125, 0.062255859375,
                     1.078125, 0.158203125])
                replay = int(data["replay_indices"][0])
                pos = int(data["cache_base"][replay] + data["write_pos"][replay]) & 15
                record = data["k_cache"][0, replay, 0, pos]
                before = snapshot_mutated(data)
                kwargs = decode_kwargs(data) | {"dot_precision": "tf32"}
                reference = None
                for batch in (47, 48):
                    restore_mutated(data, before)
                    record.fill_(-17)
                    self.api.gdn_replayssm_spec_decode(**(kwargs | dict(
                        query_start_loc=kwargs["query_start_loc"][:batch + 1],
                        ssm_state_indices=kwargs["ssm_state_indices"][:batch],
                        replay_indices=kwargs["replay_indices"][:batch],
                    )))
                    self.assertGreater(float(record[17]), 0)
                    if reference is None:
                        reference = record.clone()
                    else:
                        self.assertTrue(t.equal(record, reference), "normalized BF16 cache key changed")

    def test_asymmetric_state_layout_and_spec_lengths(self):
        # New cases, not claimed as upstream UT extraction. V != K catches an
        # accidental [K,V] checkpoint transpose hidden by both square UT shapes.
        for T in (1, 2, 4):
            data = make_case(Case(K=128, V=64, T=T, history=5), device=self.device)
            self.run_decode(data)
            self.run_cursor(data, fold_every=True)
            self.run_compact(data)

    def test_layer_slot_strides_and_value_tail(self):
        t = self.torch
        data = make_case(Case(K=128, V=129, H=2, HV=4), device=self.device)
        buffers = []
        for name in ("checkpoint_state", "d_cache", "k_cache", "g_cache", "rawv_cache", "rawk_cache"):
            original = data[name]
            strides = list(original.stride())
            strides[1] += 1
            strides[0] = original.shape[1] * strides[1] + 3
            size = 1 + sum((n - 1) * s for n, s in zip(original.shape, strides))
            backing = t.full((size,), 7, device=self.device, dtype=original.dtype)
            data[name] = backing.as_strided(original.shape, strides).copy_(original)
            gaps = t.ones(size, device=self.device, dtype=t.bool)
            gaps.as_strided(original.shape, strides).fill_(False)
            buffers.append((backing, gaps))
        for name in ("write_pos", "cache_base", "is_flush"):
            data[name] = strided_int(data[name].tolist(), self.device, dtype=data[name].dtype)
        upstream = self.upstream
        self.upstream = None
        try:
            self.run_decode(data)
            self.run_cursor(data, fold_every=True)
            self.run_compact(data, strided_int([1, 0, 3], self.device), strided_int([1, -1, 2], self.device))
        finally:
            self.upstream = upstream
        if upstream is not None:
            self.differential_exclusions.add("gapped layer/slot strides with V=129: PPU Triton disagrees with the FP64 oracle; CUDA retains oracle and padding-canary checks")
        for backing, gaps in buffers:
            self.assertTrue(t.all(backing[gaps] == 7).item())

    def test_generic_dimension_and_window_bounds(self):
        for dim, width, capacity in ((256, 8, 32), (64, 16, 32), (32, 32, 64)):
            data = make_case(Case(B=1, H=1, HV=2, K=dim, V=128,
                                  T=width, L=capacity, history=0, layers=1), device=self.device)
            self.run_decode(data)
            self.run_cursor(data, fold_every=True)
            self.run_compact(data)
        data = make_case(Case(B=1, H=1, HV=1, K=256, V=128,
                              T=32, L=64, history=0, layers=1), device=self.device)
        before = snapshot_mutated(data)
        with self.assertRaises((RuntimeError, ValueError)):
            self.api.gdn_replayssm_spec_decode(**decode_kwargs(data))
        for name in before:
            self.assertTrue(self.torch.equal(data[name], before[name]), name)

    def test_verify_no_residual_and_no_normalization(self):
        for residual in (False, True):
            data = make_case(device=self.device, residual=residual)
            # Keep unnormalized recurrence well conditioned; do not change tolerances.
            data["q"].mul_(0.1)
            data["k"].mul_(0.1)
            self.run_decode(data, normalize=False, scale=0.25)

    def test_exact_both_and_flush_raw_lifetime(self):
        for dtype in TOLERANCES:
            for mode in ("both", "flush"):
                data = make_case(Case(dtype=dtype), device=self.device, raw=True)
                data["is_flush"][data["replay_indices"][[0, 2]].long()] = 1
                self.run_decode(data, mode)
                self.run_cursor(data)
                # Positive acceptance moves base to the draft records; no decode
                # cursor reset is allowed before this advance.
                self.run_decode(data, "both")

    def test_exact_requires_raw_buffers(self):
        for mode in ("both", "flush"):
            for missing in ("rawv_cache", "rawk_cache", "beta_cache"):
                data = make_case(device=self.device, raw=True)
                data[missing] = None
                with self.assertRaises(ValueError):
                    self.api.gdn_replayssm_spec_decode(**decode_kwargs(data, mode=mode))

    def test_cursor_zero_flush_null_nonidentity_and_strict_threshold(self):
        for fold_every in (False, True):
            for buffer_len in (16, 32):
                data = make_case(device=self.device)
                data["accept_lens"].copy_(self.torch.tensor([0, 1, 4], device=self.device))
                data["write_pos"].fill_(8)
                data["is_flush"][int(data["replay_indices"][0])] = 1
                self.run_cursor(data, fold_every, buffer_len)
                data["ssm_state_indices"][1] = -1
                data["replay_indices"][1] = -1
                self.run_cursor(data, fold_every, buffer_len)
        data = make_case(device=self.device)
        data["write_pos"].fill_(4)
        data["accept_lens"].fill_(4)
        self.run_cursor(data)
        data["accept_lens"].fill_(1)
        self.run_cursor(data)

    def test_pr_cursor_state_mask_replay_zero_and_none(self):
        t = self.torch
        for strided in (False, True):
            for fold_every in (False, True):
                with self.subTest(strided=strided, fold_every=fold_every):
                    data = make_case(device=self.device, strided=strided)
                    data["null_block_id"] = 0
                    data["ssm_state_indices"].copy_(t.tensor([5, 0, -1], device=self.device))
                    data["replay_indices"].copy_(t.tensor([0, 4, -1], device=self.device))
                    data["accept_lens"].fill_(2)
                    self.run_cursor(data, fold_every=fold_every)
                    self.assertEqual(int(data["write_pos"][0]), 5)
                    self.assertEqual(int(data["write_pos"][4]), 3)

    def _step_fold_inputs(self, width, packed=True, *, lengths=None):
        torch, device = self.torch, self.device

        def full(shape, value=0, dtype=torch.bfloat16):
            return torch.full(shape, value, dtype=dtype, device=device)

        def idx(values):
            return torch.tensor(values, device=device, dtype=torch.int32)

        first, second = (width, width) if lengths is None else lengths
        rows = first + second
        q, k, v = full((rows, 80, 128)).split((16, 16, 48), dim=1)
        if not packed:
            q, k, v = (x.contiguous() for x in (q, k, v))
        # Distinct unit directions exercise all K heads and both K64 strips.
        axes = torch.eye(128, device=device)[::8]
        q.copy_(axes * 4)
        k.copy_(axes * 4)
        v.fill_(1)
        keys = full((2, 16, 16, 128), dtype=torch.float32)
        keys[1, :, 15] = axes
        d = full((2, 48, 16, 128), dtype=torch.float32)
        d[1, :, 15] = 0.25
        decays = full((2, 48, 5), dtype=torch.float32)
        decays[1, :, 0] = 0.5
        decays[1, :, 1] = 1
        # Request 0 is padding. Request 1 folds ring slot 1 into state slot 0.
        return dict(
            q=q, k=k, v=v, a=full((rows, 48)), b=full((rows, 48)),
            A_log=full((48,), dtype=torch.float32), dt_bias=full((48,)),
            out=full((rows, 48, 128), -1), checkpoint=full((2, 48, 128, 128), 0.25),
            d=d, keys=keys, gates=full((2, 48, 16), dtype=torch.float32),
            offsets=idx([0, first, rows]), states=idx([-1, 0]), replay=idx([-1, 1]),
            write=idx([0, 1]), base=idx([0, 15]), flush=idx([0, 1]).to(torch.int8),
            decays=decays, scale=128 ** -0.5, spec_len=width,
        )

    def test_prepare_step_fold_decays(self):
        prepare_step_fold_decays = self.api.prepare_step_fold_decays

        t, device = self.torch, self.device
        # Three layers cross the 128-thread tile. Only accepted records are finite.
        gates = t.full((3, 7, 48, 16), float("nan"), device=device, dtype=t.float32)
        decays = t.full((3, 7, 48, 5), -2., device=device, dtype=t.float32)
        pending = t.full((9,), -2, device=device, dtype=t.int32)
        slots = t.tensor([8, 3, 1, 7, 5, -1], device=device, dtype=t.int64)
        rows = t.arange(6, device=device, dtype=t.int32).repeat_interleave(2)[::2]
        counts = t.arange(7, device=device, dtype=t.int32)
        counts[5:] = 1
        base = t.full_like(counts, 15)
        expected = decays.clone()
        for n in range(1, 5):
            g = -t.rand((3, 48, n), device=device)
            # Keep one head adversarial and the other heads random.
            g[:, 0, 0] = -(2**24)
            g[:, 0, 1:] = -math.log(2)
            for i in range(n):
                gates[:, n, :, (15 + i) % 16] = g[..., i]
            expected[:, n] = 0
            for i in range(n + 1):
                expected[:, n, :, i] = g[..., i:].sum(-1).exp()
        args = (gates, decays, pending, slots, rows, counts, base)
        if t.cuda.get_device_name(device) != "ZW-M890P":
            with self.assertRaisesRegex(RuntimeError, "ZW-M890P"):
                prepare_step_fold_decays(*args)
            self.assertTrue(t.all(pending == -2))
            self.assertTrue(t.all(decays == -2))
            return
        prepare_step_fold_decays(*args)
        t.testing.assert_close(decays, expected, rtol=1e-6, atol=1e-7)
        self.assertEqual(pending.tolist(), [-2, 2, -2, 1, -2, 4, -2, 3, -1])

        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            prepare_step_fold_decays(*args)
        counts[4] = 1
        base[4] = 2
        gates[:, 4, :, 2] = -0.5
        graph.replay()
        expected[:, 4] = 0
        expected[:, 4, :, 0] = math.exp(-0.5)
        expected[:, 4, :, 1] = 1
        t.testing.assert_close(decays, expected, rtol=1e-6, atol=1e-7)

        before = pending.clone()
        prepare_step_fold_decays(gates, decays, pending, slots[:0], rows[:0], counts, base)
        for bad in (decays[..., :4], decays.half(), gates):
            with self.assertRaises(RuntimeError):
                prepare_step_fold_decays(gates, bad, *args[2:])
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            prepare_step_fold_decays(gates, decays, counts, *args[3:])
        self.assertTrue(t.equal(pending, before))
        t.testing.assert_close(decays, expected, rtol=1e-6, atol=1e-7)

    def test_step_fold_unsupported_inputs_are_read_only(self):
        torch = self.torch
        t = self._step_fold_inputs(4, False)
        before = {k: t[k].clone() for k in ("out", "checkpoint", "d", "keys", "gates")}
        invalid = (
            ("q", t["q"].new_empty(())), ("k", t["k"][:-1]), ("spec_len", 3),
            ("q", t["q"][..., :64]), ("k", t["k"][..., :64]),
            ("v", t["v"][..., :64]), ("q", t["q"][:, :8]),
            ("k", t["k"][:, :8]), ("v", t["v"][:, :24]),
            ("checkpoint", t["checkpoint"].transpose(-1, -2)),
            ("checkpoint", t["checkpoint"].double()), ("d", t["d"][:, :, :8]),
            ("keys", t["keys"].bfloat16()), ("decays", t["decays"][..., :4]),
            ("decays", None), ("a", t["a"][:1].expand_as(t["a"])),
            ("states", t["states"].long()), ("flush", t["flush"].cpu()),
            ("dt_bias", t["dt_bias"].double()), ("dt_bias", t["dt_bias"][:-1]),
            ("spec_len", 1), ("spec_len", 5),
            ("projection_precision", "tf32"), ("projection_precision", "float16"),
        )
        for name, value in invalid:
            with self.subTest(name=name, shape=getattr(value, "shape", value)):
                self.assertFalse(self.api.try_step_fold_verify(**{**t, name: value}))
        # Reject a consistent ring of the wrong capacity before any writes.
        ring8 = dict(t)
        for key in ("d", "keys", "gates"):
            ring8[key] = t[key][:, :, :8].contiguous()
        self.assertFalse(self.api.try_step_fold_verify(**ring8))
        # A TP2 shard still has three V heads per K head.
        tp2 = dict(t)
        for key in ("q", "k", "v", "out", "a", "b", "checkpoint", "d", "keys", "gates", "decays"):
            tp2[key] = t[key].chunk(2, dim=1)[0].contiguous()
        for key in ("A_log", "dt_bias"):
            tp2[key] = t[key][:24]
        self.assertFalse(self.api.try_step_fold_verify(**tp2))
        if torch.cuda.get_device_name() == "ZW-M890P":
            with self.assertRaisesRegex(RuntimeError, "overlap"):
                self.api.try_step_fold_verify(**{**t, "out": t["v"]})
        for name, expected in before.items():
            self.assertTrue(torch.equal(t[name], expected), name)

    def test_step_fold_fixed_width(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        for width, packed in itertools.product((2, 3, 4), (False, True)):
            with self.subTest(width=width, packed=packed):
                fixed = self._step_fold_inputs(width, packed)
                generic = self._step_fold_inputs(width, packed)
                fixed["offsets"] = None
                # An explicit fixed-width call must not accept a partial batch.
                short = self._step_fold_inputs(width, packed, lengths=(width, 0))
                short["offsets"] = None
                self.assertFalse(self.api.try_step_fold_verify(**short))
                self.assertTrue(torch.all(short["out"] == -1))
                self.assertTrue(torch.all(short["checkpoint"] == 0.25))

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.assertTrue(self.api.try_step_fold_verify(**fixed))
                # Same graph, first without a pending prefix, then with a fold.
                for count in (0, 1):
                    for case in (fixed, generic):
                        case["write"][1] = case["flush"][1] = count
                        case["base"][1] = 15
                    graph.replay()
                    self.assertTrue(self.api.try_step_fold_verify(**generic))
                    for key in ("checkpoint", "out", "d", "keys", "gates"):
                        self.assertTrue(torch.equal(fixed[key], generic[key]), key)
                    self.assertTrue(torch.all(fixed["out"][:width] == 0))
                    if count == 0:
                        self.assertTrue(torch.all(fixed["checkpoint"] == 0.25))

    def test_step_fold_packed_rows(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        for width, packed in itertools.product((2, 3, 4), (False, True)):
            for lengths in ((1, width - 1), (1, 0), (0, 0)):
                with self.subTest(width=width, packed=packed, lengths=lengths):
                    t = self._step_fold_inputs(width, packed, lengths=lengths)
                    padded = self._step_fold_inputs(width, packed)
                    padded["offsets"].copy_(t["offsets"])
                    # Both requests are live. Only the second has a pending fold.
                    for case in (t, padded):
                        case["states"][0], case["replay"][0] = 1, 0
                        case["v"][1:].fill_(2)
                    rows = sum(lengths)
                    if not rows:
                        for name in ("q", "k", "v", "a", "b", "out"):
                            self.assertEqual(t[name].untyped_storage().nbytes(), 0, name)
                    self.assertTrue(self.api.try_step_fold_verify(**padded))
                    self.assertIs(self._verify_step_inputs(t), t["out"])
                    self.assertTrue(torch.equal(t["out"], padded["out"][:rows]))
                    for name in ("checkpoint", "d", "keys", "gates"):
                        self.assertTrue(torch.equal(t[name], padded[name]), name)
                    self.assertEqual(t["checkpoint"][0, 0, 0, 0].item(), 0.375)
                    self.assertTrue(torch.all(t["checkpoint"][1] == 0.25))

    def test_step_fold_cursor_and_empty_window(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        for width, dtype in itertools.product((2, 3, 4), (torch.bfloat16, torch.float16, torch.float32)):
            with self.subTest(width=width, dtype=dtype):
                t = self._step_fold_inputs(width)
                h = t["checkpoint"] = t["checkpoint"].to(dtype)
                pending = torch.full_like(t["write"], -1)
                accepted = torch.zeros_like(t["write"])

                def commit(n):
                    accepted[1] = n
                    self.api.commit_gdn_replayssm_spec(
                        t["write"], t["base"], t["flush"], accepted, t["replay"], t["states"],
                        max_cache_len=16, max_spec_len=width, fold_every_commit=True, null_block_id=-1)
                    self.api.prepare_step_fold_decays(
                        t["gates"][None], t["decays"][None], pending, t["states"],
                        t["replay"], t["write"], t["base"])

                self.assertTrue(self.api.try_step_fold_verify(**t))
                commit(width)
                self.assertEqual(t["base"][1].item(), 0)  # slot 15 wrapped
                self.assertEqual(pending.tolist(), [1, -1])
                self.assertEqual(t["write"][1].item(), width)
                self.assertEqual(t["flush"][1].item(), 1)

                # The same prefix must produce bitwise identical H with or without drafts.
                control = dict(t)
                for key in ("checkpoint", "d", "keys", "gates", "out"):
                    control[key] = t[key].clone()
                self.assertTrue(self.api.try_step_fold_verify(**control))
                self.assertGreater(control["checkpoint"][0, 0, 0, 0].item(), 0.6)

                # The live request starts at the end of storage and has no tokens.
                t["offsets"][:2].add_(width)
                t["out"].fill_(-1)
                rings = [t[name] for name in ("d", "keys", "gates")]
                before = [x.clone() for x in rings]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.assertTrue(self.api.try_step_fold_verify(**t))
                graph.replay()
                self.assertTrue(torch.equal(h, control["checkpoint"]))
                self.assertTrue(torch.all(h[1] == 0.25))
                self.assertTrue(torch.all(t["out"][:width] == -1))
                self.assertTrue(torch.all(t["out"][width:] == 0))  # padding only
                for x, old in zip(rings, before):
                    self.assertTrue(torch.equal(x, old))

                commit(0)
                self.assertEqual(pending.tolist(), [-1, -1])
                self.assertEqual(t["write"][1].item(), 0)
                self.assertEqual(t["flush"][1].item(), 0)
                t["offsets"][:2].sub_(width)
                graph.replay()
                self.assertTrue(torch.equal(h, control["checkpoint"]))
                self.assertTrue(torch.equal(t["out"], control["out"]))

    def test_step_fold_rejects_invalid_cursors(self):
        if self.torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        # A device fault invalidates the CUDA context. Run each case in isolation.
        for case in ("_step_fold_bad_count", "_step_fold_lazy_cursor", "_step_fold_bad_window",
                     "_step_fold_bad_decay_count", "_step_fold_bad_decay_slot",
                     "_step_fold_bad_decay_row"):
            with self.subTest(case=case):
                child = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--suite", "device",
                     "--device", self.device, "--test", case],
                    capture_output=True, text=True, timeout=180)
                self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                reports = [json.loads(line) for line in child.stdout.splitlines()
                           if line.startswith("{") and '"passed_test_methods"' in line]
                self.assertEqual([r["passed_test_methods"] for r in reports], [1], child.stdout + child.stderr)

    def _expect_step_fold_error(self, t):
        self.torch.cuda.synchronize(self.device)
        with self.assertRaises(RuntimeError):
            self.api.try_step_fold_verify(**t)
            self.torch.cuda.synchronize(self.device)

    def _step_fold_bad_count(self):
        t = self._step_fold_inputs(4)
        t["write"][1] = 5
        self._expect_step_fold_error(t)

    def _step_fold_lazy_cursor(self):
        t = self._step_fold_inputs(4)
        t["flush"][1] = 0
        self._expect_step_fold_error(t)

    def _step_fold_bad_window(self):
        t = self._step_fold_inputs(2)
        t["offsets"][1] = 1  # Three live rows exceed the declared width.
        self._expect_step_fold_error(t)

    def _step_fold_bad_decay_count(self):
        t = self._step_fold_inputs(4)
        t["write"][1] = -1
        self._expect_decay_error(t)

    def _step_fold_bad_decay_slot(self):
        t = self._step_fold_inputs(4)
        # State 1 fits the checkpoint pool but not this pending-row map.
        t["states"][1] = 1
        self._expect_decay_error(t, slots=1)

    def _step_fold_bad_decay_row(self):
        t = self._step_fold_inputs(4)
        t["replay"][1] = t["write"].numel()
        self._expect_decay_error(t)

    def _expect_decay_error(self, t, slots=2):
        pending = t["write"].new_full((slots,), -1)
        self.torch.cuda.synchronize(self.device)
        with self.assertRaises(RuntimeError):
            self.api.prepare_step_fold_decays(
                t["gates"][None], t["decays"][None], pending, t["states"],
                t["replay"], t["write"], t["base"])
            self.torch.cuda.synchronize(self.device)

    def test_step_fold_decay_after_large_gate(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        for width, dtype in itertools.product((2, 3, 4), (torch.bfloat16, torch.float16, torch.float32)):
            with self.subTest(width=width, dtype=dtype):
                t = self._step_fold_inputs(width)
                h = t["checkpoint"] = t["checkpoint"].to(dtype)
                t["write"].zero_()
                t["flush"].zero_()
                # The first gate erases old H. Each subsequent -log(2) vanishes
                # if subtracted via rounded FP32 prefixes starting at -2**24.
                t["a"][width] = 2**24
                t["v"][width + 1:].zero_()
                self.assertTrue(self.api.try_step_fold_verify(**t))
                # Unit keys, beta = 1/2. After the first update each zero V
                # halves the decayed state again, so H is quartered per token.
                for j in range(width):
                    value = 0.5 * 0.25**j
                    update = t["d"][1, :, (15 + j) % 16]
                    torch.testing.assert_close(update, torch.full_like(update, -value if j else value))
                    out = t["out"][width + j]
                    torch.testing.assert_close(out, torch.full_like(out, value * t["scale"]))

                # Fold the accepted window across the ring boundary with no new drafts.
                t["write"][1] = width
                t["flush"][1] = 1
                self.api.prepare_step_fold_decays(
                    t["gates"][None], t["decays"][None], torch.full_like(t["write"], -1),
                    t["states"], t["replay"], t["write"], t["base"])
                t["offsets"][:2].add_(width)
                self.assertTrue(self.api.try_step_fold_verify(**t))
                axes = torch.eye(128, device=self.device)[::8].repeat_interleave(3, 0)
                expected = value * axes[:, None, :]
                torch.testing.assert_close(h[0].float(), expected.expand_as(h[0]))

    def test_step_fold_checkpoint_precision(self):
        torch = self.torch
        self.assertFalse(self.api.supports_step_fold_state(torch.float64))
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        # A BF16 round-trip loses these low bits, even for a decay-only fold.
        for dtype, eps in ((torch.float16, 2.0 ** -11), (torch.float32, 2.0 ** -20)):
            self.assertTrue(self.api.supports_step_fold_state(dtype))
            for width in (2, 3, 4):
                with self.subTest(dtype=dtype, width=width):
                    t = self._step_fold_inputs(width)
                    h = t["checkpoint"] = t["checkpoint"].to(dtype)
                    h[0].fill_(0.25 + eps)
                    t["d"].zero_()
                    t["projection_precision"] = "bf16" if dtype == torch.float16 else "tf32"
                    self.assertTrue(self.api.try_step_fold_verify(**t))
                    self.assertTrue(torch.all(h[0] == (0.25 + eps) * 0.5))
                    self.assertTrue(torch.all(h[1] == 0.25))
                    expected = h.clone()
                    t["write"].zero_()
                    t["flush"].zero_()
                    self.assertTrue(self.api.try_step_fold_verify(**t))
                    self.assertTrue(torch.equal(h, expected))

    def _verify_step_inputs(self, t, precision="ieee", *, fold=True):
        return self.api.gdn_replayssm_spec_decode(
            t["q"], t["k"], t["v"], t["a"], t["b"], t["A_log"], t["dt_bias"],
            t["checkpoint"], t["d"], t["keys"], t["gates"], None, None, None,
            t["out"], t["offsets"], t["states"], t["replay"], t["write"],
            t["base"], t["flush"], 16, t["spec_len"], launch_mode="verify",
            null_block_id=-1, fold_decays=t["decays"] if fold else None, dot_precision=precision,
        )

    def test_step_fold_bias_and_softplus_tail(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        for dtype, bias in ((torch.bfloat16, 1.0), (torch.float32, 1.0 + 2**-10)):
            # The FP32 offset disappears if bias is loaded through BF16.
            t = self._step_fold_inputs(2)
            t["dt_bias"] = t["dt_bias"].to(dtype).fill_(bias)
            t["write"].zero_()
            t["flush"].zero_()
            t["a"].fill_(-21)
            t["A_log"].fill_(20)
            expected = -math.exp(20) * math.log1p(math.exp(-21 + bias))
            # The same FP32 bias must work with or without fold_decays.
            modes = (False, True) if dtype == torch.float32 else (True,)
            for fold in modes:
                with self.subTest(dtype=dtype, fold=fold):
                    t["gates"].zero_()
                    self._verify_step_inputs(t, fold=fold)
                    gate = t["gates"][1, :, 15]
                    torch.testing.assert_close(gate, torch.full_like(gate, expected), atol=1e-6, rtol=1e-5)

    def test_step_fold_projection_cancellation(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        t = self._step_fold_inputs(2)
        for name in ("write", "flush", "v", "q", "k"):
            t[name].zero_()
        t["q"][..., :2] = 1
        t["k"][..., 2] = 1
        # Orthogonal K leaves (x - y) / 32 after the first gate. Two BF16
        # parts represent 1056800 exactly but lose the extra 0.125.
        for dtype, y, diff, modes in (
            (torch.float16, 1, 2**-10, (("ieee", 2**-15), ("tf32", 2**-15), ("bf16", 0))),
            (torch.float32, 1056800, 0.125, (("ieee", 2**-8), ("tf32", 0))),
        ):
            h = t["checkpoint"].to(dtype).zero_()
            h[0, :, :, 0] = y + diff
            h[0, :, :, 1] = -y
            t["checkpoint"] = h.clone()
            for precision, expected in modes:
                with self.subTest(dtype=dtype, precision=precision):
                    t["out"].fill_(-1)
                    self._verify_step_inputs(t, precision)
                    self.assertTrue(torch.all(t["out"][2] == expected))
                    self.assertTrue(torch.equal(t["checkpoint"], h))

    STEP_FOLD_MODES = (("bfloat16", "ieee"), ("float16", "ieee"), ("float16", "bf16"),
                       ("float32", "ieee"), ("float32", "tf32"))

    def test_step_fold_weighted_delta_cancellation(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        # Two accepted records wrap from 15 to 0. The first cancels H in
        # exact arithmetic, exposing the rounding of the weighted D.
        t = self._step_fold_inputs(2, lengths=(0, 0))
        t["write"][1] = 2
        t["keys"].zero_()
        t["keys"][1, :, 15, 0] = 1
        t["d"][1, :, 15] = 1
        t["gates"][1, :, 0] = -0.1
        self.api.prepare_step_fold_decays(
            t["gates"][None], t["decays"][None], torch.full_like(t["write"], -1),
            t["states"], t["replay"], t["write"], t["base"])
        # HLM rounds the weighted update to two BF16 parts before the dot.
        alpha, scaled = t["decays"][1, :, :2].unbind(-1)
        hi = scaled.bfloat16().float()
        lo = (scaled - hi).bfloat16().float()
        for dtype, precision in self.STEP_FOLD_MODES:
            with self.subTest(dtype=dtype, precision=precision):
                h = t["checkpoint"] = t["checkpoint"].to(getattr(torch, dtype)).zero_()
                h[0, :, :, 0] = -1
                expected = torch.zeros_like(h)
                expected[0, :, :, 0] = (hi + lo - alpha)[:, None]
                self._verify_step_inputs(t, precision)
                torch.testing.assert_close(h, expected, rtol=0, atol=0)

    def _step_fold_reference(self, data, precision):
        """Fold only accepted records, then verify by independent FP64 recurrence."""
        torch, c = self.torch, data["case"]
        kw = decode_kwargs(data)
        heads = torch.arange(c.HV, device=self.device) // (c.HV // c.H)

        def tf32(x):
            return (x.float().contiguous().view(torch.int32) & -8192).view(torch.float32)

        for row in range(c.B):
            slot, ring = int(kw["ssm_state_indices"][row]), int(kw["replay_indices"][row])
            h = kw["checkpoint_state"][slot]
            h.copy_(history_state(data, 0, row))
            # Reduced projection changes the live window only, never the stored H or K.
            state = h
            if precision == "bf16":
                state = h.bfloat16()
            elif precision == "tf32":
                state = tf32(h)
            pos = int(kw["cache_base"][ring] + kw["write_pos"][ring])
            start, end = kw["query_start_loc"][row:row + 2].tolist()
            for j, token in enumerate(range(start, end)):
                p = (pos + j) % c.L
                q = normalized(kw["q"][token].float()) * c.K**-0.5
                k = normalized(kw["k"][token].float())
                kw["k_cache"][ring, :, p].copy_(k)
                if precision == "tf32":
                    q, k = tf32(q), tf32(k)
                elif h.dtype != torch.float32:
                    q = q.bfloat16()
                x = kw["a"][token].double() + kw["dt_bias"].double()
                g = -kw["A_log"].double().exp() * torch.nn.functional.softplus(x)
                beta = kw["b"][token].double().sigmoid()
                state, d = recurrent_step(state, k[heads], kw["v"][token], g, beta)
                kw["out"][token].copy_((state * q[heads, None, :]).sum(-1))
                kw["d_cache"][ring, :, p].copy_(d)
                kw["g_cache"][ring, :, p].copy_(g)

    def _run_dense_step_fold(self, width, dtype, precision, lengths):
        torch = self.torch
        c = Case(B=5, H=16, HV=48, T=width, K=128, V=128, layers=1, history=0)
        data = make_case(c, state_dtype=dtype, device=self.device, seed=150 + width,
                         strided=False, residual=False, tight_pool=True, lengths=lengths)
        data["checkpoint_state"].mul_(0.05)
        for name in ("d_cache", "k_cache"):
            data[name] = data[name].float()
        # Distinct state and replay permutations, 0..4 pending records, wrap at 15.
        counts = torch.arange(c.B, device=self.device, dtype=torch.int32)
        data["write_pos"][1:] = counts
        data["is_flush"][1:] = counts > 0
        data["cache_base"].fill_(c.L - 1)
        ref = clone_tree(data)
        pending = torch.full_like(data["write_pos"], -1)
        decays = data["g_cache"].new_zeros((*data["g_cache"].shape[:-1], 5))
        kw = decode_kwargs(data)
        window_sizes = kw["query_start_loc"].diff()
        if lengths is None:
            kw["query_start_loc"] = None
        for step in range(4):
            self.api.prepare_step_fold_decays(
                data["g_cache"], decays, pending, kw["ssm_state_indices"],
                kw["replay_indices"], kw["write_pos"], kw["cache_base"])
            out = self.api.gdn_replayssm_spec_decode(
                **kw, fold_decays=decays[0], dot_precision=precision)
            self.assertIs(out, kw["out"])
            self._step_fold_reference(ref, precision)
            self.assert_close(data["checkpoint_state"], ref["checkpoint_state"], dtype)
            self.assert_close(data["out"], ref["out"], c.dtype, "output")
            self.assert_close(data["d_cache"], ref["d_cache"], "float32")
            for name in ("k_cache", "g_cache"):
                torch.testing.assert_close(data[name], ref[name])

            accepted = torch.minimum((counts + step) % (width + 1), window_sizes)
            data["accept_lens"].copy_(accepted)
            ref["accept_lens"].copy_(accepted)
            self.api.commit_gdn_replayssm_spec(**cursor_kwargs(data, fold_every=True))
            oracle_cursor(ref, fold_every=True)
            for name in ("write_pos", "cache_base", "is_flush"):
                self.assertTrue(torch.equal(data[name], ref[name]), name)
            # Change the draft every round without feeding device results into the oracle.
            for name in ("q", "k", "v", "a", "b"):
                ref[name] = ref[name].roll(1, dims=1)
                data[name].copy_(ref[name])

    def test_step_fold_dense_recurrence(self):
        if self.torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires M890P")
        for width, (dtype, precision) in itertools.product((2, 3, 4), self.STEP_FOLD_MODES):
            # Empty requests 1 and 4 start with two and zero pending records.
            for lengths in (None, (width, 0, 1, width - 1, 0)):
                with self.subTest(width=width, dtype=dtype, precision=precision, lengths=lengths):
                    self._run_dense_step_fold(width, dtype, precision, lengths)

    def test_step_fold_and_linear_verify(self):
        torch = self.torch
        if torch.cuda.get_device_name() != "ZW-M890P":
            self.assertFalse(self.api.try_step_fold_verify(**self._step_fold_inputs(4, True)))
            return

        for width in (2, 3, 4):
            for dtype, packed in itertools.product(
                (torch.bfloat16, torch.float16, torch.float32), (False, True)
            ):
                with self.subTest(width=width, packed=packed, dtype=dtype):
                    t = self._step_fold_inputs(width, packed)
                    t["checkpoint"] = t["checkpoint"].to(dtype)

                    def verify():
                        if not packed:
                            self.assertTrue(self.api.try_step_fold_verify(**t))
                            return t["out"]
                        return self._verify_step_inputs(t)

                    self.assertIs(verify(), t["out"])
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        verify()
                    t["checkpoint"].fill_(0.25)
                    t["out"].fill_(-1)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertEqual(t["out"][:width].count_nonzero().item(), 0)
                    # H' = 0.5 H + d k^T. Current drafts must not enter H'.
                    axes = torch.eye(128, device=self.device)[::8]
                    expected = 0.125 + 0.25 * axes.repeat_interleave(3, 0)[:, None, :]
                    h = t["checkpoint"]
                    self.assertTrue(torch.equal(h[0].float(), expected.expand_as(h[0])))
                    self.assertTrue(torch.all(h[1] == 0.25))
                    # Reference recurrence along each head's single active axis.
                    # Both exp(g) and beta equal 1/2. Slot 15 wraps to zero.
                    value = 0.375
                    for j in range(width):
                        delta = 0.5 * (1 - 0.5 * value)
                        value = 0.5 * value + delta
                        torch.testing.assert_close(t["d"][1, :, j], torch.full_like(
                            t["d"][1, :, j], delta), rtol=1e-5, atol=1e-6)
                        torch.testing.assert_close(t["keys"][1, :, j], axes)
                        torch.testing.assert_close(t["gates"][1, :, j], torch.full_like(
                            t["gates"][1, :, j], -math.log(2)))
                        out = t["out"][width + j]
                        torch.testing.assert_close(out, torch.full_like(out, value * t["scale"]),
                                                   rtol=0.008, atol=0)
                    self.assertTrue(torch.all(t["d"][1, :, 15] == 0.25))
                    self.assertTrue(torch.equal(t["write"], t["write"].new_tensor([0, 1])))

    def test_pr_minimum_ring_verify_fold_and_graph(self):
        t = self.torch
        for width in (9, 12, 16):
            for strided in (False, True):
                with self.subTest(width=width, strided=strided):
                    data = make_case(Case(B=2, H=1, HV=2, K=64, V=64, T=width,
                                          L=16, history=0, layers=2),
                                     device=self.device, strided=strided)
                    self.run_decode(data)
                    before = snapshot_mutated(data)
                    expected = clone_tree(data)
                    self.writable = self.write_masks(data, "cursor")
                    oracle_cursor(expected, fold_every=True)
                    for name, mask in self.write_masks(expected, "compact").items():
                        self.writable[name] |= mask
                    oracle_compact(expected)

                    def launch():
                        self.api.commit_gdn_replayssm_spec(**cursor_kwargs(data, fold_every=True))
                        self.api.commit_gdn_replayssm_circular(**compact_kwargs(data))

                    launch()
                    t.cuda.synchronize()
                    self.compare(data, expected, before)
                    restore_mutated(data, before)
                    graph = t.cuda.CUDAGraph()
                    with t.cuda.graph(graph):
                        launch()
                    for _ in range(3):
                        restore_mutated(data, before)
                        graph.replay()
                        t.cuda.synchronize()
                        self.compare(data, expected, before)

    def test_pr_after_verify_conv_track_src_and_graph(self):
        if OPTIONS.sglang_root is None:
            self.skipTest("real upstream conv scatter NOT_RUN: no --sglang-root")
        from types import SimpleNamespace
        from unittest.mock import patch

        t = self.torch
        scatter = load_conv_scatter(OPTIONS.sglang_root)
        data = make_case(Case(H=1, HV=2, K=64, V=64, history=0, layers=2), device=self.device)
        data["ssm_state_indices"][1] = -1
        data["accept_lens"].copy_(t.tensor([2, 0, 4], device=self.device))
        self.run_decode(data)
        before = snapshot_mutated(data)
        track = strided_int([1, -1, 3], self.device)
        steps = strided_int([0, -1, 1], self.device)
        last = strided_int([1, -1, 3], self.device)
        src = strided_int([2, 0, 1], self.device)
        expected = clone_tree(data)
        self.writable = self.write_masks(data, "cursor")
        oracle_cursor(expected, fold_every=True)
        for name, mask in self.write_masks(expected, "compact", track=track, steps=steps).items():
            self.writable[name] |= mask
        oracle_compact(expected, track, steps)
        conv, windows = [], []
        for dim in (65, 129):
            backing = t.arange(2 * 5 * dim * 6, dtype=t.float32, device=self.device).reshape(2, 5, dim, 6)
            window = backing.as_strided((2, 5, 4, dim, 3),
                                        (backing.stride(0), backing.stride(1), 1, 6, 1))
            pool = t.full((2, data["checkpoint_state"].shape[1], dim, 3), -17,
                          dtype=t.float32, device=self.device)
            conv.append(pool)
            windows.append(window)
        conv_before = [p.clone() for p in conv]
        conv_expected = [p.clone() for p in conv]
        for pool, window in zip(conv_expected, windows):
            for mapping, positions in ((data["ssm_state_indices"], last), (track, steps)):
                for row in range(data["case"].B):
                    slot, step = int(mapping[row]), int(positions[row])
                    if slot >= 0 and step >= 0:
                        pool[:, slot].copy_(window[:, int(src[row]), step])
        ple = t.full((7,), 37, dtype=t.int32, device=self.device)
        state = SimpleNamespace(temporal=data["checkpoint_state"], replayssm_d=data["d_cache"],
                                replayssm_k=data["k_cache"], replayssm_g=data["g_cache"],
                                replayssm_rawv=data["rawv_cache"], replayssm_rawk=data["rawk_cache"],
                                conv=conv, intermediate_conv_window=windows, ple=ple)
        kwargs = dict(spec_state=state, write_pos=data["write_pos"], cache_base=data["cache_base"],
                      is_flush=data["is_flush"], state_batch_indices=data["ssm_state_indices"],
                      replay_indices=data["replay_indices"], accept_lens=data["accept_lens"],
                      last_correct_step_indices=last, fold_every_commit=True,
                      mamba_track_indices=track, mamba_steps_to_track=steps, src_indices_raw=src)

        def restore():
            restore_mutated(data, before)
            for pool, saved in zip(conv, conv_before):
                pool.copy_(saved)

        def compare():
            self.compare(data, expected, before)
            for pool, wanted in zip(conv, conv_expected):
                self.assertTrue(t.equal(pool, wanted))
            self.assertTrue(t.equal(ple, t.full_like(ple, 37)))

        name = "sglang.kernels.ops.mamba.mamba_state_scatter_triton"
        with patch.dict(sys.modules, {name: scatter}):
            self.api.commit_gdn_replayssm_after_verify(**kwargs)
            t.cuda.synchronize()
            compare()
            if self.upstream is not None:
                restore()
                self.upstream.commit_gdn_replayssm_after_verify(**kwargs)
                t.cuda.synchronize()
                compare()
            restore()
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph):
                self.api.commit_gdn_replayssm_after_verify(**kwargs)
            for _ in range(3):
                restore()
                graph.replay()
                t.cuda.synchronize()
                compare()

            restore()
            # Positive conv steps and tracking targets on a null source row
            # must leave both state pools untouched, even when slot 0 exists.
            data["ssm_state_indices"][1] = 0
            last[1] = 0
            track[1] = 2
            steps[1] = 0
            self.api.commit_gdn_replayssm_after_verify(**kwargs, null_block_id=0)
            t.cuda.synchronize()
            compare()

    def test_pr_after_verify_rejects_fold_before_advancing_cursor(self):
        from types import SimpleNamespace

        data = make_case(Case(B=1, H=1, HV=1, K=256, V=128,
                              T=4, L=64, history=0, layers=1), device=self.device)
        self.api.gdn_replayssm_spec_decode(**decode_kwargs(data))
        before = snapshot_mutated(data)
        state = SimpleNamespace(temporal=data["checkpoint_state"], replayssm_d=data["d_cache"],
                                replayssm_k=data["k_cache"], replayssm_g=data["g_cache"],
                                replayssm_rawv=data["rawv_cache"], replayssm_rawk=data["rawk_cache"],
                                conv=(), intermediate_conv_window=())
        with self.assertRaisesRegex((ValueError, RuntimeError), "exceeds 48KiB shared memory"):
            self.api.commit_gdn_replayssm_after_verify(
                spec_state=state, write_pos=data["write_pos"], cache_base=data["cache_base"],
                is_flush=data["is_flush"], state_batch_indices=data["ssm_state_indices"],
                replay_indices=data["replay_indices"], accept_lens=data["accept_lens"],
                last_correct_step_indices=data["accept_lens"] - 1, fold_every_commit=True,
            )
        self.torch.cuda.synchronize()
        for name in before:
            self.assertTrue(self.torch.equal(data[name], before[name]), name)

    def test_single_head_commit_covers_every_row_at_tile_boundary(self):
        t = self.torch
        for batch in (255, 256, 257):
            with self.subTest(batch=batch):
                case = Case(B=batch, H=1, HV=1, K=64, V=64, layers=1, history=1)
                data = make_case(case, device=self.device, tight_pool=True,
                                 strided=False, residual=False)
                state = data["checkpoint_state"]
                state.zero_()
                data["k_cache"].fill_(1)
                data["d_cache"].fill_(1)
                data["g_cache"].zero_()
                data["is_flush"][1:] = 1
                self.api.commit_gdn_replayssm_circular(**compact_kwargs(data, residual=False))
                t.cuda.synchronize(self.device)
                # One outer product of ones per slot. Slot zero is never mapped.
                self.assertTrue(t.all(state[:, 1:] == 1).item())
                self.assertTrue(t.all(state[:, 0] == 0).item())
                self.assertTrue(t.all(data["write_pos"][1:] == 0).item())

    def test_cursor_invalid_vectors_leave_metadata_untouched(self):
        t = self.torch
        data = make_case(device=self.device, strided=False)
        before = snapshot_mutated(data)
        kwargs = cursor_kwargs(data)
        invalid = (dict(num_accepted=data["accept_lens"][0]),
                   dict(cache_base=data["write_pos"]),
                   dict(write_pos=data["write_pos"][:1].expand_as(data["write_pos"])))
        for i, change in enumerate(invalid):
            with self.subTest(case=i):
                with self.assertRaises((RuntimeError, ValueError, IndexError)):
                    self.api.commit_gdn_replayssm_spec(**(kwargs | change))
                t.cuda.synchronize(self.device)
                for key in ("cache_base", "write_pos", "is_flush"):
                    self.assertTrue(t.equal(data[key], before[key]), key)

    def test_contiguous_metadata_zero_accept_flush_and_wrap(self):
        data = make_case(device=self.device, strided=False)
        t = self.torch
        zero, inactive, folding = data["replay_indices"].tolist()
        data["accept_lens"].copy_(t.tensor([0, 1, 4], device=self.device))
        data["write_pos"].fill_(8)
        data["is_flush"][zero] = 1
        data["ssm_state_indices"][1] = -1
        data["replay_indices"][1] = -1
        self.run_cursor(data)
        self.assertEqual(int(data["write_pos"][zero]), 0)
        self.assertEqual(int(data["write_pos"][inactive]), 8)
        self.assertEqual(int(data["write_pos"][folding]), 12)
        data["ssm_state_indices"][1] = -1
        self.run_compact(data)
        self.assertEqual(int(data["cache_base"][folding]), 10)
        self.assertEqual(int(data["write_pos"][folding]), 0)
        self.assertEqual(int(data["is_flush"][folding]), 0)

    def test_extended_cursor_base_feeds_verify_and_fold(self):
        for B, HV, K, strided in ((1, 1, 32, True), (1, 1, 128, False), (48, 4, 128, False)):
            with self.subTest(batch=B, value_heads=HV, key_dim=K, strided=strided):
                data = make_case(Case(B=B, H=1, HV=HV, K=K, V=128, T=4, L=16,
                                      history=9, layers=1), device=self.device, strided=strided)
                if strided:
                    for name in ("write_pos", "cache_base", "is_flush"):
                        data[name] = strided_int(data[name].tolist(), self.device)
                data["cache_base"].fill_(14)
                data["is_flush"].fill_(1)
                data["accept_lens"].fill_(2)
                active = data["replay_indices"].long()
                self.run_cursor(data, cache_buf_len=32)
                self.assertTrue(bool((data["cache_base"][active] == 23).all()))
                self.run_decode(data)
                self.run_cursor(data, fold_every=True, cache_buf_len=32)
                self.run_compact(data)
                self.assertTrue(bool((data["cache_base"][active] == 11).all()))

    def compact_residual_case(self, case, state_dtype="float32", flush=True):
        data = make_case(case, device=self.device, strided=False, state_dtype=state_dtype)
        for name in ("checkpoint_state", "d_cache", "k_cache", "g_cache", "rawv_cache", "rawk_cache"):
            data[name].zero_()
        r = int(data["replay_indices"][0])
        data["is_flush"][r] = int(flush)
        return data, r, int(data["ssm_state_indices"][0]), int(data["cache_base"][r])

    def test_compact_keeps_value_residual_and_cross_term(self):
        for K, HV, L in ((32, 1, 16), (128, 1, 16), (128, 48, 16), (128, 48, 32)):
            with self.subTest(key_dim=K, value_heads=HV, capacity=L):
                case = Case(B=1, H=1, HV=HV, K=K, V=128, T=4, L=L, history=2, layers=1)
                data, r, slot, base = self.compact_residual_case(case)
                data["d_cache"][0, r, :, base, 17] = 2 ** 24
                data["d_cache"][0, r, :, base + 1, 17] = -(2 ** 24)
                data["rawv_cache"][0, r, :, base, 17] = 1
                data["k_cache"][0, r, 0, base:, :2] = 1
                data["rawk_cache"][0, r, 0, base:, 1] = 0.25
                expected = self.torch.zeros_like(data["checkpoint_state"])
                expected[0, slot, :, 17, 0] = 1
                expected[0, slot, :, 17, 1] = 1.25
                self.api.commit_gdn_replayssm_circular(**compact_kwargs(data))
                self.torch.testing.assert_close(data["checkpoint_state"], expected, atol=0, rtol=0)

        with self.subTest(key_dim=64, weighted_residual=True):
            case = Case(B=1, H=1, HV=1, K=64, V=64, history=3, layers=1)
            data, r, slot, base = self.compact_residual_case(case)
            # The high products cancel. Only D_low survives the decay at the wrapped position.
            data["d_cache"][0, r, 0, base, 17] = 2 ** 24
            data["d_cache"][0, r, 0, base + 1, 17] = -(2 ** 24)
            data["rawv_cache"][0, r, 0, base, 17] = 2
            data["k_cache"][0, r, 0].fill_(1)
            data["g_cache"][0, r, 0, (base + 2) % case.L] = -0.01
            expected = self.torch.zeros_like(data["checkpoint_state"])
            expected[0, slot, 0, 17] = 2 * math.exp(-0.01)
            self.api.commit_gdn_replayssm_circular(**compact_kwargs(data))
            self.assert_close(data["checkpoint_state"], expected, "float32")

    def test_compact_keeps_key_residual_after_cancellation(self):
        for K in (64, 128):
            for residual in ("rawk_cache", "rawv_cache"):
                with self.subTest(key_dim=K, checkpoint_cancellation=residual):
                    case = Case(B=1, H=1, HV=1, K=K, V=K, T=1, history=1, layers=1)
                    data, r, slot, base = self.compact_residual_case(case)
                    # Adding the unit residual to the high product before the checkpoint loses it.
                    data["checkpoint_state"][0, slot, 0, 17] = -(2 ** 24)
                    data["d_cache"][0, r, 0, base, 17] = 2 ** 24
                    data["k_cache"][0, r, 0, base] = 1
                    if residual == "rawk_cache":
                        data["rawk_cache"][0, r, 0, base] = 2 ** -24
                    else:
                        data["rawv_cache"][0, r, 0, base, 17] = 1
                    expected = self.torch.zeros_like(data["checkpoint_state"])
                    expected[0, slot, 0, 17] = 1
                    self.api.commit_gdn_replayssm_circular(**compact_kwargs(data))
                    self.torch.testing.assert_close(data["checkpoint_state"], expected, atol=0, rtol=0)

        # B=8 with tracking, FP32 state, I32 cursors and I8 flush selects
        # the 128-wide FMA kernel on both 810E and 890P.
        for B, K, state_dtype, cursor in (
            (8, 128, "float32", False), (1, 128, "bfloat16", False),
            (1, 64, "float32", False), (8, 64, "bfloat16", False),
            (1, 64, "float32", True), (1, 128, "float32", True),
        ):
            with self.subTest(batch=B, key_dim=K, state_dtype=state_dtype, cursor=cursor):
                case = Case(B=B, H=1, HV=1, K=K, V=K, T=4 if cursor else 2, L=16,
                            history=8 if cursor else 2, layers=1)
                data, r, slot, _ = self.compact_residual_case(case, state_dtype, flush=not cursor)
                # 1 + 2**-24 rounds to 1 in FP32. Retain K_low until the
                # two high products cancel, including the D_low * K_low term.
                data["k_cache"][0, r, 0, -2:, :] = 1
                data["rawk_cache"][0, r, 0, -2, :] = 2 ** -24
                for name, v in (("d_cache", 17), ("rawv_cache", K - 1)):
                    data[name][0, r, 0, -2, v] = 2 ** 24
                    data[name][0, r, 0, -1, v] = -(2 ** 24)
                expected = self.torch.zeros_like(data["checkpoint_state"])
                expected[0, slot, 0, 17, :] = 1
                expected[0, slot, 0, -1, :] = 1
                track = steps = None
                if B == 8:
                    track = self.torch.full_like(data["ssm_state_indices"], -1)
                    steps = self.torch.full_like(track, -1)
                    track[0] = steps[0] = 1
                    expected[0, 1].copy_(expected[0, slot])
                if cursor:
                    from types import SimpleNamespace

                    # The first nine tokens are tracked. Only the fold includes
                    # position nine (physical index seven in the wrapped ring).
                    data["d_cache"][0, r, 0, 7, 17] = 2
                    data["k_cache"][0, r, 0, 7] = 1
                    expected[0, 1].copy_(expected[0, slot])
                    expected[0, slot, 0, 17] = 3
                    t = self.torch
                    pool = t.full((1, 11, 8, 3), -1., device=self.device)
                    window = t.arange(2 * 4 * 8 * 3, dtype=t.float32, device=self.device).view(1, 2, 4, 8, 3)
                    wanted = pool.clone()
                    wanted[:, slot].copy_(window[:, 1, 2])
                    wanted[:, 1].copy_(window[:, 1, 0])
                    state = SimpleNamespace(
                        temporal=data["checkpoint_state"], replayssm_d=data["d_cache"],
                        replayssm_k=data["k_cache"], replayssm_g=data["g_cache"],
                        replayssm_rawv=data["rawv_cache"], replayssm_rawk=data["rawk_cache"],
                        conv=[pool], intermediate_conv_window=[window])
                    self.api.commit_gdn_replayssm_after_verify(
                        spec_state=state, write_pos=data["write_pos"], cache_base=data["cache_base"],
                        is_flush=data["is_flush"], state_batch_indices=data["ssm_state_indices"],
                        replay_indices=data["replay_indices"], accept_lens=data["accept_lens"],
                        last_correct_step_indices=data["accept_lens"] - 1, fold_every_commit=False,
                        max_spec_len=4, mamba_track_indices=self.torch.ones_like(data["accept_lens"]),
                        mamba_steps_to_track=t.zeros_like(data["accept_lens"]), null_block_id=-1,
                        src_indices_raw=t.ones_like(data["accept_lens"]))
                    t.testing.assert_close(pool, wanted, atol=0, rtol=0)
                    self.assertEqual([int(data[n][r]) for n in ("write_pos", "cache_base", "is_flush")],
                                     [0, 9, 0])
                else:
                    self.api.commit_gdn_replayssm_circular(**compact_kwargs(data, track, steps))
                self.torch.testing.assert_close(data["checkpoint_state"], expected, atol=0, rtol=0)

    def test_all_layer_compact_tracking_null_reset_and_wrap(self):
        for dtype in TOLERANCES:
            for residual in (False, True):
                for state_dtype in ("float32", dtype):
                    data = make_case(Case(dtype=dtype, layers=3), device=self.device,
                                     residual=residual, state_dtype=state_dtype)
                    self.run_decode(data)
                    self.run_cursor(data, fold_every=True)
                    data["ssm_state_indices"][1] = -1
                    # Row 2 is track-only: snapshot without changing checkpoint/cursors.
                    data["is_flush"][int(data["replay_indices"][2])] = 0
                    track = strided_int([1, 0, 3], self.device)
                    steps = strided_int([1, -1, 2], self.device)
                    self.run_compact(data, track, steps, residual)

    def test_empty_varlen_and_null(self):
        for mode in ("verify", "both", "flush"):
            data = make_case(device=self.device, raw=mode != "verify", lengths=[4, 0, 2])
            data["ssm_state_indices"][2] = -1
            data["is_flush"][int(data["replay_indices"][1])] = int(mode != "verify")
            self.run_decode(data, mode)
        for B in (0, 3):
            data = make_case(Case(B=B), device=self.device, lengths=[0] * B)
            data["accept_lens"].zero_()
            self.run_decode(data)
            self.run_cursor(data)
            self.run_compact(data)

    def test_verify_history_ignores_low_parts(self):
        data = make_case(device=self.device)
        changed = clone_tree(data)
        # Only history is modified; both calls overwrite the same draft cells.
        # The low parts must NOT affect verify output in this source revision.
        changed["rawv_cache"].add_(0.25)
        changed["rawk_cache"].sub_(0.125)
        self.run_decode(data)
        self.run_decode(changed)
        self.assertTrue(self.torch.equal(data["out"], changed["out"]))

    def test_null_zero_and_empty_fold(self):
        data = make_case(device=self.device)
        data["null_block_id"] = 0
        data["ssm_state_indices"][1] = 0
        data["replay_indices"][1] = 0
        self.run_decode(data)
        self.run_cursor(data, fold_every=True)
        self.run_compact(data)
        data = make_case(Case(history=0), device=self.device)
        data["accept_lens"].zero_()
        data["is_flush"].fill_(1)
        self.run_compact(data)

    def run_chain(self, c, rounds):
        data = make_case(c, device=self.device)
        truth = data["checkpoint_state"].double().clone()
        for step in range(rounds):
            fresh = make_case(c, device=self.device, seed=1000 + step)
            for name in ("q", "k", "v", "a", "b", "A_log", "dt_bias"):
                data[name].copy_(fresh[name])
            baseline = clone_tree(data)
            baseline["checkpoint_state"] = truth.clone()
            baseline["write_pos"].zero_()
            baseline["is_flush"].zero_()
            snapshots = oracle_decode(baseline)
            self.run_decode(data)
            self.assert_close(data["out"], baseline["out"], c.dtype, "output")
            data["accept_lens"].copy_(self.torch.tensor(
                [0 if (step + row) % 11 == 0 else 1 + (step + row) % c.T for row in range(c.B)], device=self.device))
            for row in range(c.B):
                slot, n = int(data["ssm_state_indices"][row]), int(data["accept_lens"][row])
                if n:
                    truth[0, slot].copy_(snapshots[0, row][n - 1])
            # Alternate forced compact folds and natural capacity folds.
            self.run_cursor(data, fold_every=step % 7 == 0)
            self.run_compact(data)
            for row in range(c.B):
                slot = int(data["ssm_state_indices"][row])
                live = history_state(data, 0, row, residual=True)
                self.assert_close(live, truth[0, slot], c.dtype)

    def test_256_round_independent_recurrence(self):
        # Same case/round count as adjacent raw-fold UT, but this is a NEW compact
        # regression and uses the fixed dtype budgets, never the raw-fold eps.
        for dtype in TOLERANCES:
            self.run_chain(Case(dtype=dtype, layers=1, history=0), 256)

    def test_gqa128_40_rounds(self):
        # Adjacent linear test's shape/40-step coverage, adapted to T=4 compact
        # windows. Its L=1 semantics cannot represent compact's L>=T contract.
        for name in ("gqa128", "gqa128-wide"):
            for dtype in TOLERANCES:
                for L in (16, 32):
                    with self.subTest(name=name, dtype=dtype, L=L):
                        self.run_chain(Case(**UPSTREAM_CASES[name], L=L, dtype=dtype,
                                            layers=1, history=0), 40)

    def test_graph_replay_restores_mutated_state(self):
        t = self.torch
        for exact, large in ((False, False), (True, False), (False, True)):
            case = Case(B=128, H=1, HV=2, K=128, V=128, layers=1) if large else Case(layers=2)
            data = make_case(case, device=self.device, raw=exact)
            if exact:
                data["is_flush"].fill_(1)
            before = snapshot_mutated(data)
            expected = clone_tree(data)
            self.writable = self.write_masks(data, "decode", "both" if exact else "verify")
            for name, mask in self.write_masks(data, "cursor").items():
                self.writable[name] |= mask
            oracle_decode(expected, mode="both" if exact else "verify")
            oracle_cursor(expected, fold_every=True)
            if not exact:
                for name, mask in self.write_masks(expected, "compact").items():
                    self.writable[name] |= mask
                oracle_compact(expected)

            def launch():
                for layer in range(data["case"].layers):
                    self.api.gdn_replayssm_spec_decode(**decode_kwargs(data, layer, mode="both" if exact else "verify"))
                self.api.commit_gdn_replayssm_spec(**cursor_kwargs(data, fold_every=True))
                if not exact:
                    self.api.commit_gdn_replayssm_circular(**compact_kwargs(data))

            stream = t.cuda.Stream(device=self.device)
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                launch()
            t.cuda.current_stream().wait_stream(stream)
            restore_mutated(data, before)
            t.cuda.synchronize()
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph):
                launch()
            for _ in range(3):
                restore_mutated(data, before)
                graph.replay()
                t.cuda.synchronize()
                self.compare(data, expected, before)

    def test_rejects_overlapping_strided_q_and_output(self):
        t = self.torch
        data = make_case(Case(B=1, H=1, HV=1, K=32, V=64, T=2,
                              history=0, layers=1, dtype="float32"), device=self.device)
        backing = t.zeros(256, device=self.device)
        kwargs = decode_kwargs(data)
        kwargs["q"] = backing.as_strided((2, 1, 32), (128, 32, 1))
        kwargs["out"] = backing.as_strided((2, 1, 64), (128, 64, 1), storage_offset=1)
        with self.assertRaises(RuntimeError):
            self.api.gdn_replayssm_spec_decode(**kwargs)

    def test_mixed_state_dtype_tf32_cancellation(self):
        t = self.torch
        data = make_case(Case(B=1, H=1, HV=1, K=32, V=32, T=1,
                              history=0, layers=1, dtype="float32"),
                         state_dtype="float16", device=self.device)
        data["checkpoint_state"].zero_()
        data["q"].zero_(); data["k"].zero_()
        data["q"][..., 0] = 1; data["q"][..., 1] = -1
        data["k"][..., 0] = 1; data["k"][..., 1] = 1 + 3 * 2**-12
        data["v"].fill_(1024); data["b"].zero_()
        expected = clone_tree(data)
        kw = decode_kwargs(data, normalize=False, scale=1)
        kw["dot_precision"] = "tf32"
        self.api.gdn_replayssm_spec_decode(**kw)
        t.testing.assert_close(data["out"], t.zeros_like(data["out"]), atol=0, rtol=0)
        if self.upstream is not None:
            kw = decode_kwargs(expected, normalize=False, scale=1)
            kw["dot_precision"] = "tf32"
            self.upstream.gdn_replayssm_spec_decode(**kw)
            t.testing.assert_close(data["out"], expected["out"], atol=0, rtol=0)

    def test_compact_fp16_decay_split_underflow(self):
        t = self.torch
        data = make_case(Case(B=1, H=1, HV=1, K=32, V=32, T=2,
                              history=2, layers=1, dtype="float16"),
                         residual=False, device=self.device)
        for name in ("checkpoint_state", "d_cache", "k_cache", "g_cache"):
            data[name].zero_()
        r = int(data["replay_indices"][0])
        base = int(data["cache_base"][r])
        data["d_cache"][0, r, 0, base, 0] = 1
        data["k_cache"][0, r, 0, base, 0] = 65504
        data["g_cache"][0, r, 0, (base + 1) % 16] = -18
        data["is_flush"][r] = 1
        track, steps = strided_int([3], self.device), strided_int([1], self.device)
        expected = clone_tree(data)
        self.api.commit_gdn_replayssm_circular(**compact_kwargs(data, track, steps, residual=False))
        t.testing.assert_close(data["checkpoint_state"], t.zeros_like(data["checkpoint_state"]), atol=0, rtol=0)
        if self.upstream is not None:
            self.upstream.commit_gdn_replayssm_circular(**compact_kwargs(expected, track, steps, residual=False))
            t.testing.assert_close(data["checkpoint_state"], expected["checkpoint_state"], atol=0, rtol=0)

    def test_upstream_differential_status(self):
        if self.upstream is None:
            self.skipTest("upstream differential NOT_RUN: no --sglang-root; oracle checks remain enabled")
        self.assertTrue(self.upstream.PROVENANCE["sha_verified"])


def main(argv=None):
    global OPTIONS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=("static", "oracle", "device", "all"), default="static")
    parser.add_argument("--device", help="cpu for oracle; explicit cuda:N for device tests")
    parser.add_argument("--sglang-root", type=Path)
    parser.add_argument("--test", action="append", help="run selected test method names")
    OPTIONS = parser.parse_args(argv)
    if OPTIONS.suite in ("device", "all") and (not OPTIONS.device or not OPTIONS.device.startswith("cuda:")):
        parser.error("device/all suite requires explicit --device cuda:N")
    if OPTIONS.suite == "oracle" and OPTIONS.device not in (None, "cpu"):
        parser.error("CPU oracle suite accepts only --device cpu")
    if OPTIONS.suite != "static" and importlib.util.find_spec("torch") is None:
        print(json.dumps(dict(suite=OPTIONS.suite, status="NOT_RUN", reason="torch is not installed",
                              tests_run=0, passed_test_methods=0, numerical="NOT_RUN",
                              upstream_differential="NOT_RUN", source_commit=SOURCE_COMMIT)))
        return 2
    classes = {"static": [StaticTests], "oracle": [OracleTests], "device": [DeviceTests],
               "all": [StaticTests, OracleTests, DeviceTests]}[OPTIONS.suite]
    if OPTIONS.test:
        tests = [cls(name) for cls in classes for name in OPTIONS.test if hasattr(cls, name)]
        if len(tests) != len(OPTIONS.test):
            parser.error("selected test is missing or ambiguous in this suite")
        suite = unittest.TestSuite(tests)
    else:
        suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes)

    class CountingResult(unittest.TextTestResult):
        passed_test_methods = 0

        def addSuccess(self, test):
            super().addSuccess(test)
            self.passed_test_methods += 1

    result = unittest.TextTestRunner(verbosity=2, resultclass=CountingResult).run(suite)
    failed = len(result.failures) + len(result.errors)
    report = dict(suite=OPTIONS.suite, status="FAILED" if failed else "PARTIAL_NOT_RUN" if result.skipped else "PASSED",
                  tests_run=result.testsRun, passed_test_methods=result.passed_test_methods,
                  skipped_not_passed=len(result.skipped), failures=failed,
                  upstream_differential=("PARTIAL" if DeviceTests.differential_exclusions else "SEE_TEST_RESULTS") if OPTIONS.sglang_root and OPTIONS.suite in ("device", "all") else "NOT_RUN",
                  differential_exclusions=sorted(DeviceTests.differential_exclusions),
                  numerical="NOT_RUN" if OPTIONS.suite == "static" else "SEE_TEST_RESULTS",
                  source_commit=SOURCE_COMMIT, source_sha256=SOURCE_SHA256,
                  tolerances=TOLERANCES)
    print(json.dumps(report, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
