# SPDX-License-Identifier: BSD-3-Clause

import ast
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from functional_cases import Case, cases
import run_functional as runner


class FunctionalCITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_inventory_matches_checkin_counts_and_assets(self):
        selected = cases()
        self.assertEqual(Counter(case.phase for case in selected), {"decode": 40, "prefill": 31})
        self.assertEqual(len({case.name for case in selected}), 71)
        for board, decode_count, prefill_count in (("OAM-810E", 38, 25), ("ZW-M890P", 40, 29)):
            self.assertEqual(Counter(case.phase for case in cases(board)),
                             {"decode": decode_count, "prefill": prefill_count})
        runner.validate_inventory(selected)
        self.assertEqual(sum("--kernel=cuda" in case.argv for case in selected), 1)
        self.assertFalse(any("--max-cases" in arg for case in selected for arg in case.argv))

    def test_vllm_replay_contract_is_registered(self):
        case = next(case for case in cases() if case.name == "kda-replayssm-vllm")
        self.assertEqual((case.phase, case.timeout, case.report), ("decode", 1800, "markers"))
        self.assertEqual(case.argv, ("tests/test_kda_replayssm_vllm.py", "--phase=functional"))
        self.assertIn("pla/decode/kda_replayssm_vllm", runner.EXTENSION_DIRS)

    def test_kda_step_fold_is_registered_for_tc02(self):
        for backend, filename in (("sglang", "test_kda_step_fold.py"),
                                  ("vllm", "test_kda_step_fold_vllm.py")):
            case = next(c for c in cases() if c.name == f"kda-step-fold-{backend}")
            self.assertEqual((case.phase, case.report, case.argv), ("decode", "pytest", (filename,)))
            self.assertEqual(case.boards, ("ZW-M890P",))

    def test_kda_tc02_prefill_is_registered(self):
        case = next(case for case in cases() if case.name == "kda-prefill-tc02")
        self.assertEqual((case.phase, case.report, case.argv),
                         ("prefill", "pytest", ("test_kda_prefill_tc02.py",)))
        self.assertEqual(case.boards, ("ZW-M890P",))
        conv = next(case for case in cases() if case.name == "kda-prefill-tc02-conv")
        self.assertEqual((conv.phase, conv.report, conv.argv),
                         ("prefill", "pytest", ("test_kda_prefill_tc02_conv_fwd.py",)))
        self.assertEqual(conv.boards, ("ZW-M890P",))

    def test_gdn_replay_uses_one_extension_and_exercises_each_api(self):
        self.assertEqual({path for path in runner.EXTENSION_DIRS if path.startswith("pla/decode/gdn_replayssm")},
                         {"pla/decode/gdn_replayssm"})
        replay_cases = {case.name: case for case in cases() if case.name.startswith("gdn-replayssm-")}
        self.assertEqual({name: case.argv[0] for name, case in replay_cases.items()}, {
            "gdn-replayssm-common": "tests/test_gdn_replay_contracts.py",
            "gdn-replayssm-sglang": "tests/test_gdn_replay.py",
            "gdn-replayssm-hlm": "tests/test_gdn_replay_cached.py",
            "gdn-replayssm-hlm-precision": "tests/test_gdn_replay_cached_precision.py",
        })
        for case in replay_cases.values():
            self.assertEqual((case.phase, case.report), ("decode", "exit"))
            self.assertIn("--device=cuda:0", case.argv)
            self.assertEqual(case.boards, runner.BOARDS)
        static = next(case for case in cases() if case.name == "gdn-replay-cached-precision-static")
        self.assertEqual(static.argv, ("tests/test_gdn_replay_cached_precision.py", "--static"))
        self.assertEqual(static.boards, runner.BOARDS)

    def test_replay_phase_inventory_preserves_strict_assessment(self):
        # Execute only case registration, without importing torch or calling a
        # test. This verifies CI selection while retaining the full assessment.
        path = Path(__file__).resolve().parents[3] / "tests/test_kda_replayssm_vllm.py"
        main = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "main")

        def assigns(node, name):
            return isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets)

        start = next(i for i, node in enumerate(main.body) if assigns(node, "cases"))
        end = next(i for i, node in enumerate(main.body[start:], start) if assigns(node, "rep"))
        registration = compile(ast.Module(body=main.body[start:end], type_ignores=[]),
                               str(path), "exec")

        def names(phase, skip_diagnostics=False):
            scope = dict(args=SimpleNamespace(phase=phase, skip_diagnostics=skip_diagnostics),
                         device=None, torch=SimpleNamespace(int32="int32", int64="int64"))
            exec(registration, scope)
            return [name for name, _ in scope["cases"]]

        precision = [
            "precision_cancellation_Q4",
            "precision_finite_gate_overflow_Q4",
            "precision_state_projection_Q4",
            "precision_cancellation_generic",
            "precision_finite_gate_overflow_generic",
            "precision_state_projection_generic",
            "precision_commit_cancellation",
            "dk64_precision_commit_cancellation",
            "precision_graph_metadata",
        ]
        all_cases = names("all")
        gate_checks = {"precision_finite_gate_overflow_Q4", "precision_finite_gate_overflow_generic"}
        self.assertEqual(len(all_cases), 141)
        self.assertEqual(len(set(all_cases)), 141)
        self.assertEqual(names("precision"), precision)
        self.assertEqual(names("functional"), [name for name in all_cases
                         if name not in precision or name in gate_checks])
        self.assertEqual(len(names("functional")), 134)
        self.assertEqual(names("functional", True), [name for name in names("functional")
                         if not name.startswith("diagnostics_")])
        phase_arg = next(node for node in ast.walk(main) if isinstance(node, ast.Call)
                         and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                         and node.args and isinstance(node.args[0], ast.Constant)
                         and node.args[0].value == "--phase")
        default = next(keyword.value for keyword in phase_arg.keywords if keyword.arg == "default")
        self.assertEqual(ast.literal_eval(default), "all")

    def make_wheel(self, directories=None, source=b"# source\n", manifest=True):
        package = self.root / "pla"
        package.mkdir(exist_ok=True)
        (package / "__init__.py").write_bytes(b"# source\n")
        wheel = self.root / "pla.whl"
        with ZipFile(wheel, "w") as archive:
            for directory in runner.EXTENSION_DIRS if directories is None else directories:
                archive.writestr(f"{directory}/_C.test.so", b"current-binary")
            if manifest:
                archive.writestr(runner.BUILD_MANIFEST, b"{}")
            archive.writestr("pla/__init__.py", source)
        return wheel

    def test_stage_same_wheel_artifacts_without_modifying_source(self):
        wheel = self.make_wheel()
        with redirect_stdout(io.StringIO()):
            runner.stage_wheel(wheel, self.root)
        self.assertEqual({str(binary.relative_to(self.root)) for binary in self.root.rglob("*.so")},
                         {f"{directory}/_C.test.so" for directory in runner.EXTENSION_DIRS})
        self.assertEqual((self.root / runner.BUILD_MANIFEST).read_bytes(), b"{}")
        self.assertEqual((self.root / "pla/__init__.py").read_bytes(), b"# source\n")

    def test_stage_rejects_incomplete_artifacts(self):
        for kwargs in ({"directories": ["pla/decode"]}, {"manifest": False}):
            with self.assertRaises(ValueError):
                runner.stage_wheel(self.make_wheel(**kwargs), self.root)
            self.assertFalse(list(self.root.rglob("*.so")))

    def test_stage_rejects_mismatched_source_before_writing(self):
        with self.assertRaisesRegex(ValueError, "does not match the current source"):
            runner.stage_wheel(self.make_wheel(source=b"# other\n"), self.root)
        self.assertFalse(list(self.root.rglob("*.so")))

    def test_both_marker_formats(self):
        for start in ("1", "1/1", "1 (shape)", "1/1 (shape)"):
            rows = runner.parse_markers(
                f"*--- start test case {start} ---*\n--- case pass!!! ---\nTotal cases: 1\n")
            self.assertEqual([row["status"] for row in rows], ["PASS"])

    def test_missing_marker_summary_and_zero_tests_fail(self):
        for text in ("", "Total cases: 0\n", "*--- start test case 1/1 ---*\n",
                     "*--- start test case 1/2 ---*\n--- case pass!!! ---\nTotal cases: 1\n",
                     "*--- start test case 1 ---*\n--- case pass!!! ---\n"):
            self.assertIn("FAIL", [row["status"] for row in runner.parse_markers(text)])

    def test_failed_subcase_cannot_pass(self):
        rows = runner.parse_markers(
            "*--- start test case 1 ---*\n--- case fail!!! ---\nTotal cases: 1\n")
        self.assertEqual(rows[0]["status"], "FAIL")

    def test_pytest_skip_and_failure(self):
        path = self.root / "pytest.xml"
        path.write_text('<testsuites><testsuite><testcase name="a"/>'
                        '<testcase name="b"><skipped message="two devices required"/></testcase>'
                        '<testcase name="c"><failure message="wrong"/></testcase>'
                        '</testsuite></testsuites>')
        self.assertEqual([row["status"] for row in runner.parse_pytest(path)], ["PASS", "SKIP", "FAIL"])

    def test_jsonl_requires_every_selected_record(self):
        path = self.root / "replay.jsonl"
        path.write_text(json.dumps({"source": "a", "line": 1, "pass": True}) + "\n")
        self.assertEqual(runner.parse_jsonl(path, 1)[0]["status"], "PASS")
        self.assertEqual(runner.parse_jsonl(path, 2)[-1]["status"], "FAIL")
        path.write_text("")
        self.assertEqual(runner.parse_jsonl(path, 0)[-1]["status"], "FAIL")

    def test_replay_selects_full_lists(self):
        case = next(case for case in cases() if case.name == "kimi-kda-full")
        command, cwd, expected = runner.prepare(case, self.root)
        self.assertEqual(expected, 2688)
        self.assertEqual(len(list((self.root / "lists").iterdir())), 2)
        self.assertIn("--reference=serial", command)
        self.assertNotIn("--index-file", command)
        self.assertEqual(cwd, runner.ROOT)

    def test_prefill_instrumentation_regressions_are_registered(self):
        by_name = {case.name: case for case in cases()}
        for name, script in (
            ("prefill-instrument-contract", "tests/test_prefill_instrument.py"),
            ("prefill-instrument-graph-capture", "tests/test_prefill_instrument_graph_capture.py"),
        ):
            case = by_name[name]
            self.assertEqual(case.phase, "prefill")
            self.assertEqual(case.argv, (script,))
            self.assertEqual(case.report, "exit")
            self.assertFalse(case.legacy)

    def test_pytest_does_not_run_from_source_package_root(self):
        case = next(case for case in cases() if case.report == "pytest")
        command, cwd, _ = runner.prepare(case, self.root)
        self.assertEqual(cwd, runner.ROOT / "tests")
        self.assertEqual(command[1:3], ["-m", "pytest"])

    def test_real_gate_cases_require_each_full_script(self):
        for model, script in (("kimi", "test_kimi_k3_real_gate_prefill.py"),
                              ("qwen", "test_qwen38_real_gate_prefill.py")):
            case = next(case for case in cases() if case.name == f"real-gate-{model}-prefill")
            self.assertEqual(case.phase, "prefill")
            self.assertEqual(case.argv, (script,))
            command, cwd, _ = runner.prepare(case, self.root)
            self.assertEqual(cwd, runner.ROOT / "tests")
            self.assertIn(script, command)

    def test_board_specific_precision_and_default_backend_are_selected(self):
        tc01 = {case.name for case in cases("OAM-810E")}
        tc02 = {case.name for case in cases("ZW-M890P")}
        for phase in ("master", "master-short", "master-cp", "prepare-diagonal"):
            self.assertIn(f"flashkda-{phase}", tc02)
            self.assertNotIn(f"flashkda-{phase}", tc01)
        self.assertIn("flashkda-tc01-auto-cp", tc01)
        self.assertNotIn("flashkda-tc01-auto-cp", tc02)
        bv32 = next(case for case in cases("OAM-810E") if case.name == "flashkda-tc01-bv32")
        self.assertNotIn(bv32.name, tc02)
        self.assertEqual(bv32.argv, ("tests/test_kda_prefill_flashkdapro.py", "--phase=tc01-bv32"))
        self.assertEqual(bv32.report, "markers")
        for suffix in ("reference", "monolithic-cp", "device-targets"):
            self.assertNotIn(f"flashkda-tc01-{suffix}", tc01 | tc02)
        for name in ("flashkda-default-dispatch", "kda-model-tp-serving-device",
                     "kda-model-tp-serving-trusted"):
            case = next(case for case in cases() if case.name == name)
            self.assertFalse(case.legacy)
            self.assertEqual(case.boards, runner.BOARDS)
        serving = next(case for case in cases() if case.name == "kda-model-tp-serving-trusted")
        self.assertIn("--reference=fla", serving.argv)
        self.assertIn("--kda-indexed-state", serving.argv)
        self.assertIn("--kda-trusted-host-offsets", serving.argv)
        device = next(case for case in cases() if case.name == "kda-model-tp-serving-device")
        self.assertIn("--kda-exact-b1-cu", device.argv)
        self.assertNotIn("--kda-trusted-host-offsets", device.argv)

    def test_flashqla_canonical_expectations_follow_board_policy(self):
        path = runner.ROOT / "scripts/prefill/flashqla/e2e_acc_full.py"
        main = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'")
        start = next(i for i, node in enumerate(main.body) if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "props")
        end = next(i for i in range(start, len(main.body)) if isinstance(main.body[i], ast.For))
        code = compile(ast.Module(body=main.body[start:end], type_ignores=[]), str(path), "exec")
        for minor, expected in ((0, "serial"), (9, "cp")):
            torch = SimpleNamespace(float16="fp16", bfloat16="bf16", cuda=SimpleNamespace(
                current_device=lambda: 0,
                get_device_properties=lambda _: SimpleNamespace(major=8, minor=minor)))
            namespace = {"torch": torch}
            exec(code, namespace)
            rows = namespace["CP_CASES"]
            self.assertEqual([row[-1] for row in rows[:3]], [expected] * 3)
            self.assertTrue(all(row[-1] == "serial" for row in rows[3:]))

    def test_full_replay_suites_and_window_boundaries_are_not_filtered(self):
        for case in cases():
            if case.name.startswith("gdn-replayssm-"):
                self.assertFalse(any(arg.startswith("--test=") for arg in case.argv))
        windows = next(case for case in cases() if case.name == "kda-mtp-windows")
        self.assertIn("--num-specs=0,1,2,3,4,5,6,7", windows.argv)
        self.assertIn("--index-dtypes=int32,int64", windows.argv)
        fp16 = next(case for case in cases() if case.name == "kda-mega-fusion-fp16")
        self.assertIn("--dtype=fp16", fp16.argv)

    def test_model_tp_representatives_preserve_every_source(self):
        for name, phase, families in (("model-tp-k_last", "decode", ("gdn", "kda")),
                                      ("flashqla-model-tp", "prefill", ("gdn",)),
                                      ("kda-model-tp-serving-device", "prefill", ("kda",))):
            case = next(case for case in cases() if case.name == name)
            expected = {str(path.relative_to(runner.ROOT)) for family in families
                        for path in (runner.ROOT / "caselist" / phase).glob(f"*_{family}_op.list")}
            self.assertEqual(set(case.lists), expected)
            directory = self.root / name
            directory.mkdir()
            command, _, records = runner.prepare(case, directory)
            self.assertEqual(len(list((directory / "lists").iterdir())), len(expected))
            for source in case.lists:
                original = [line for line in (runner.ROOT / source).read_text().splitlines()
                            if line.lstrip().startswith("[")]
                selected = (directory / "lists" / Path(source).name).read_text().splitlines()
                self.assertEqual(selected, original[:2])
                self.assertTrue(selected)
            if case.report == "jsonl":
                self.assertEqual(records, 2 * len(expected))
                self.assertIn(f"--expected-records={records}", command)
            else:
                self.assertIn(f"--caselist={directory / 'lists'}", command)

    def test_all_skipped_pytest_group_fails_but_partial_skip_is_reported(self):
        for passed in (False, True):
            name = f"pytest-{passed}"
            xml = ('<testsuite><testcase name="optional"><skipped/></testcase>'
                   + ('<testcase name="required"/>' if passed else '') + '</testsuite>')

            def execute(command, cwd, env, log, timeout):
                log.write_text("pytest fixture")
                (log.parent / "pytest.xml").write_text(xml)
                return 0

            with patch.object(runner, "execute", execute), redirect_stdout(io.StringIO()):
                result = runner.run_case(Case(name, "prefill", ("fixture.py",), report="pytest"),
                                         self.root, 5)
            self.assertEqual(result["status"], "PASS" if passed else "FAIL")

    def test_summary_rejects_skipped_required_group(self):
        self.make_reports()
        path = self.root / runner.BOARDS[0] / "prefill" / "results.json"
        report = json.loads(path.read_text())
        row = next(row for row in report["results"] if row["name"] == "real-gate-kimi-prefill")
        row.update(status="SKIP", children=[runner.item("missing-device", "SKIP")])
        path.write_text(json.dumps(report))
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            self.assertEqual(runner.summarize(self.root), 1)

    def test_validate_inventory_checks_every_pytest_script(self):
        with self.assertRaises(FileNotFoundError):
            runner.validate_inventory([Case("missing", "decode",
                ("test_ppu_build.py", "missing_accuracy_test.py"), report="pytest")])

    def test_cpu_contract_entries_are_selected(self):
        by_name = {case.name: case for case in cases()}
        self.assertEqual(set(by_name["cpu-accuracy-contracts"].argv), {
            "test_ppu_build.py", "test_kda_build_modes.py", "test_gdn_replay_namespaces.py",
            "test_accuracy_guards.py", "test_prefill_metrics.py"})
        capture = by_name["instrument-cpu-contract"]
        self.assertEqual(capture.argv, ("test_instrument_graph_capture.py",))
        self.assertEqual(capture.report, "pytest")

    def test_failure_does_not_prevent_next_group(self):
        with redirect_stdout(io.StringIO()):
            failed = runner.run_case(Case("bad", "decode", ("-c", "raise SystemExit(3)")), self.root, 5)
            passed = runner.run_case(Case("good", "decode", ("-c", "print('ok')")), self.root, 5)
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(passed["status"], "PASS")

    def test_timeout_and_nonzero_exit_are_failures(self):
        with redirect_stdout(io.StringIO()):
            result = runner.run_case(Case("slow", "decode", ("-c", "import time; time.sleep(5)")),
                                     self.root, 0.1)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["returncode"], 124)

    def test_legacy_environment_does_not_leak_to_other_groups(self):
        with patch.dict(os.environ, {"PLA_FLASHKDA_TC01_IMPL": "wrong", "PYTHONPATH": "wrong"}):
            with redirect_stdout(io.StringIO()):
                case = Case("env", "decode", ("-c", "import os; assert 'PYTHONPATH' not in os.environ; "
                            "assert 'PLA_FLASHKDA_TC01_IMPL' not in os.environ"))
                result = runner.run_case(case, self.root, 5)
                legacy = Case("legacy", "prefill", ("-c", "import os; "
                              "assert os.environ['PLA_FLASHKDA_TC01_IMPL'] == 'legacy'"), legacy=True)
                other = runner.run_case(legacy, self.root, 5)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(other["status"], "PASS")

    def make_reports(self, boards=runner.BOARDS, phases=runner.PHASES):
        for board in boards:
            for phase in phases:
                output = self.root / board / phase
                output.mkdir(parents=True)
                records = [{"name": "environment", "status": "PASS",
                            "children": [runner.item("environment", "PASS")]}]
                records += [{"name": case.name, "status": "PASS",
                             "children": [runner.item(case.name, "PASS")]} for case in cases(board)
                            if case.phase == phase]
                runner.save_report({"board": board, "phase": phase, "results": records}, output)

    def test_aggregate_complete_matrix(self):
        self.make_reports()
        with patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(self.root / "github.md")}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(runner.summarize(self.root), 0)
        self.assertIn("OAM-810E", (self.root / "github.md").read_text())
        self.assertIn("ZW-M890P", (self.root / "github.md").read_text())

    def test_board_summary_does_not_require_other_board(self):
        board = runner.BOARDS[0]
        self.make_reports(boards=(board,))
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(runner.summarize(self.root, (board,)), 0)
        self.assertNotIn(runner.BOARDS[1], stream.getvalue())
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            self.assertEqual(runner.summarize(self.root), 1)

    def test_board_summary_requires_both_phases(self):
        board = runner.BOARDS[0]
        self.make_reports(boards=(board,), phases=("decode",))
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(runner.summarize(self.root, (board,)), 1)
        self.assertIn(f"{board} / prefill", stream.getvalue())

    def test_board_summary_cli_selects_requested_board(self):
        board = runner.BOARDS[1]
        self.make_reports(boards=(board,))
        args = ["runner", "--summary-root", str(self.root), "--board", board]
        with patch.object(sys, "argv", args), patch.dict(os.environ, {}, clear=True):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 0)

    def test_phase_outcomes_cannot_be_hidden_by_passed_reports(self):
        self.make_reports()
        for name in ("PLA_DECODE_RESULT", "PLA_PREFILL_RESULT", "PLA_BUILD_RESULT"):
            for outcome in ("failure", "skipped", "cancelled"):
                with self.subTest(name=name, outcome=outcome):
                    with patch.dict(os.environ, {name: outcome}, clear=True):
                        with redirect_stdout(io.StringIO()):
                            self.assertEqual(runner.summarize(self.root, runner.BOARDS[:1]), 1)
        successful = {name: "success" for name in
                      ("PLA_BUILD_RESULT", "PLA_DECODE_RESULT", "PLA_PREFILL_RESULT")}
        with patch.dict(os.environ, successful, clear=True), redirect_stdout(io.StringIO()):
            self.assertEqual(runner.summarize(self.root, runner.BOARDS[:1]), 0)

    def test_workflow_has_independent_board_pipelines(self):
        # Each board owns a whole workflow (and therefore a whole run), so one
        # board reaching a terminal state and re-running never waits on the
        # other board's run; the wait-review job keeps the serial review gate.
        boards = ((".github/workflows/pla-ppu-810e.yml", "OAM-810E"),
                  (".github/workflows/pla-ppu-890p.yml", "ZW-M890P"))
        for path, board in boards:
            workflow = (runner.ROOT / path).read_text()
            header = workflow.split("  build-test:\n", 1)[1].split("    steps:\n", 1)[0]
            self.assertIn(f"name: Build & Test ({board})", header)
            self.assertIn("group: ci-${{ github.event.pull_request.number || github.ref }}-" + board,
                          header)
            self.assertIn("cancel-in-progress: true", header)
            self.assertIn("needs: wait-review", header)
            self.assertNotIn("matrix:", header)
            self.assertNotIn("phase:", header)
            self.assertIn("runs-on: k8s-runner-group-cpu-thead", header)
            self.assertIn("image: ghcr.io/actions/actions-runner:latest", header)
            self.assertNotIn("sdk2.2.0", header)
            self.assertIn("timeout-minutes: 900", header)
            self.assertEqual(workflow.count("uses: t-head/ci-infra/cluster-run@main"), 1)
            self.assertEqual(workflow.count("uses: actions/checkout@v4"), 1)
            # actlize comes from the pla gitlink via submodule sync, not from
            # a yml-pinned checkout of the actlize repository.
            self.assertNotIn("repository: t-head/actlize", workflow)
            self.assertNotIn("ref: 7c08602a4f4a3ba1ebee7ce16e58eb496e183115", workflow)
            self.assertIn("git submodule sync --recursive", workflow)
            self.assertIn("git submodule update --init --recursive", workflow)
            # The gate wait polls the entry pipeline's review checks by head
            # sha and skips the wait for manual dispatches.
            self.assertIn("name: Wait for review gates", workflow)
            self.assertIn("Human Review Gate / Human Review Gate", workflow)
            self.assertIn("Static Compliance / Static Compliance Scan (normal)", workflow)
            self.assertIn("checks: read", workflow)
            self.assertIn("workflow_dispatch:", workflow)
            self.assertIn("EVENT_NAME: ${{ github.event_name }}", workflow)
            self.assertIn("HEAD_SHA: ${{ github.event.pull_request.head.sha || github.sha }}", workflow)
            self.assertIn('re.fullmatch(r"[0-9a-f]{40}", sha)', workflow)
            worker = workflow.split("          command: |\n", 1)[1].split("      - name:", 1)[0]
            self.assertEqual(worker.count("python setup.py "), 1)
            self.assertIn("python setup.py bdist_wheel", worker)
            self.assertNotIn("python setup.py build", worker)
            self.assertNotIn("--build-base", worker)
            self.assertNotIn("--skip-build", worker)
            self.assertIn("--kill-after=30s 180m", worker)
            self.assertIn("for phase in decode prefill; do", worker)
            self.assertIn("--budget-seconds 18000 || result=1", worker)
            self.assertIn('exit "$result"', worker)
            self.assertIn("timeout_minutes: 840", workflow)
            self.assertIn("PLA_TEST_RESULT: ${{ steps.ppu-test.outcome }}", workflow)
            self.assertIn(f"name: pla-results-{board}", workflow)
            self.assertIn(f"--board \"{board}\"", workflow)
            self.assertNotIn("scripts/ci/", workflow)
            self.assertNotIn("tests/test_ci_functional.py", workflow)
            self.assertNotIn("  summary:", workflow)
            self.assertNotIn("continue-on-error:", workflow)
        entry = (runner.ROOT / ".github/workflows/ci.yml").read_text()
        # A run-wide concurrency group would serialize whole runs and block
        # single-board re-runs; cancellation must stay per job / per board.
        self.assertNotIn("concurrency:", entry.split("jobs:", 1)[0])
        self.assertEqual(entry.count("cancel-in-progress: true"), 4)
        # The coupled matrix run is gone: boards no longer share one run.
        self.assertNotIn("Full CI (PPU)", entry)
        self.assertNotIn("pla-basic-test-ppu.yml", entry)
        self.assertFalse((runner.ROOT / ".github/workflows/pla-basic-test-ppu.yml").exists())

    def test_temporary_upload_workflow_is_gated_and_address_free(self):
        # The temporary upload pipeline never runs on PRs, publishes only when
        # an operator sets the push input after every board passed its suite,
        # and hardcodes no publishing address.
        workflow = (runner.ROOT / ".github/workflows/pla-ut-upload-tmp.yml").read_text()
        self.assertIn("schedule:", workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertNotIn("pull_request:", workflow)
        self.assertIn("group: pla-ut-upload-tmp-${{ inputs.target_ref || github.ref }}", workflow)
        # Board values come from a dispatch input, so they pass a plain-token
        # whitelist before being interpolated into paths or selectors.
        self.assertIn("BOARD: ${{ matrix.board }}", workflow)
        self.assertIn("'^[A-Za-z0-9._-]+$'", workflow)
        # Torch versions come from a dispatch input too, so every board x torch
        # pair builds its own wheel on a whitelisted preinstalled image.
        self.assertIn("torch: ${{ fromJson(inputs.torch_versions || '[\"2.14.1\"]') }}", workflow)
        resolve = workflow.split("- name: Resolve Torch image", 1)[1].split("      - ", 1)[0]
        self.assertIn("shell: bash", resolve)
        self.assertIn("TORCH: ${{ matrix.torch }}", resolve)
        self.assertIn('*) echo "::error::Unsupported torch version', resolve)
        self.assertEqual(resolve.count("2.14.1) image="), 1)
        for version in ("2.10.0", "2.13.0"):
            self.assertEqual(resolve.count(f"{version}) image="), 1)
        self.assertNotIn("env.SAIL_IMAGE", workflow)
        # The k8s self-hosted runner runs default-shell steps with /bin/sh,
        # which rejects bash-only options such as pipefail.
        validate = workflow.split("- name: Validate board selection", 1)[1].split("      - ", 1)[0]
        self.assertIn("shell: bash", validate)
        worker = workflow.split("          command: |\n", 1)[1].split("      - name:", 1)[0]
        # The wheel is staged on NAS before the suite so a failed run still
        # leaves an uploadable artifact; the suite result fails the job, so a
        # failed board skips merge and publishing.
        self.assertLess(worker.index('mkdir -p "$PLA_REPORT_ROOT/wheels"'),
                        worker.index("for phase in decode prefill"))
        # Each torch leg owns a report directory, and the staged wheel carries
        # its Torch version in a local version tag: legs of one run produce
        # identically named wheels and the publisher keeps the file name.
        self.assertIn("torch-${{ matrix.torch }}", workflow)
        self.assertIn(
            '"$PLA_REPORT_ROOT/wheels/${wheel_name%%-cp*}${PLA_WHEEL_SUFFIX}-cp${wheel_name#*-cp}"',
            worker)
        self.assertIn("PLA_WHEEL_SUFFIX=${{ steps.torch.outputs.suffix }}", workflow)
        # The installed wheel's compiled extensions must be staged back into
        # the source tree between install and the suite, mirroring the
        # per-board PR workflow; repo-root `import pla` groups fail otherwise.
        self.assertIn('run_functional.py --stage-wheel "${wheels[0]}"', worker)
        self.assertLess(worker.index('--force-reinstall --no-deps "${wheels[0]}"'),
                        worker.index('--stage-wheel "${wheels[0]}"'))
        self.assertLess(worker.index('--stage-wheel "${wheels[0]}"'),
                        worker.index("for phase in decode prefill"))
        self.assertIn('exit "$result"', worker)
        self.assertIn("needs: build-test", workflow)
        self.assertIn("uses: actions/upload-artifact/merge@v4", workflow)
        self.assertIn("if: ${{ inputs.push }}", workflow)
        self.assertIn("uses: t-head/ci-infra/.github/workflows/push-tmp-wheel.yml@main", workflow)
        # The template refuses to infer the wheel source from the calling
        # repository, so build-test must record it from its checkout and the
        # merge job must forward it to the publishing call. An optional
        # target_ref input (PR URL / branch / tag / commit id) re-points the
        # checkout before the build and must pass the ref whitelist.
        source = workflow.split("- name: Resolve target ref and record source information used for the build", 1)[1]
        source = source.split("      - name:", 1)[0]
        self.assertIn("TARGET_REF_INPUT: ${{ inputs.target_ref }}", source)
        self.assertIn('^[A-Za-z0-9][A-Za-z0-9._/@:+-]*$', source)
        self.assertIn("refs/pull/", source)
        self.assertIn('git checkout --detach "$commit"', source)
        self.assertIn("git symbolic-ref --quiet --short HEAD", source)
        self.assertIn('git tag --points-at "$commit"', source)
        self.assertIn("PLA_TEST_REVISION=${{ steps.source.outputs.commit }}", workflow)
        for field in ("repo", "commit", "branch", "tag"):
            self.assertIn(f"{field}: ${{{{ steps.source.outputs.{field} }}}}", workflow)
            self.assertIn(f"{field}: ${{{{ needs.merge.outputs.{field} }}}}", workflow)
        for secret in ("RELEASE_USERNAME", "RELEASE_TOKEN", "TEMPLATE_TOKEN"):
            self.assertIn("secrets." + secret, workflow)
        # The pip mirror is the only URL allowed here; publishing addresses
        # must still come from the reusable upload template.
        self.assertNotIn("://", workflow.replace("https://mirrors.aliyun.com/pypi/simple/", ""))

    def test_entry_requires_serial_review_gates(self):
        workflow = (runner.ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn("branches: [master]", workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("github.event.pull_request.number || github.ref", workflow)
        dependencies = {"ai-code-review": "precheck", "human-review": "ai-code-review",
                        "static-compliance": "precheck"}
        for name, dependency in dependencies.items():
            job = workflow.split(f"  {name}:\n", 1)[1].split("\n\n", 1)[0]
            self.assertEqual([line.strip() for line in job.splitlines() if "needs:" in line],
                             [f"needs: {dependency}"])
            self.assertNotIn("if:", job)
            self.assertNotIn("continue-on-error:", job)
        static = workflow.split("  static-compliance:\n", 1)[1].split("\n\n", 1)[0]
        self.assertIn("uses: ./.github/workflows/static-compliance-scan.yml", static)
        self.assertIn("github.event.pull_request.base.sha || inputs.scan-base", static)
        self.assertIn("github.event.pull_request.head.sha || github.sha", static)
        self.assertNotIn("secrets:", static)
        self.assertNotIn("pull_request_review:", workflow)
        self.assertNotIn("scripts/ci/", workflow)
        self.assertNotIn("tests/test_ci_functional.py", workflow)

    def test_aggregate_missing_matrix_is_failure(self):
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            self.assertEqual(runner.summarize(self.root), 1)

    def test_aggregate_incomplete_groups_is_failure(self):
        self.make_reports()
        path = self.root / runner.BOARDS[0] / "decode" / "results.json"
        report = json.loads(path.read_text())
        report["results"].pop()
        path.write_text(json.dumps(report))
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(runner.summarize(self.root), 1)
        self.assertIn("Incomplete test group inventory", stream.getvalue())
        self.assertTrue(stream.getvalue().isascii())

    def test_corrupt_report_still_produces_summary(self):
        (self.root / "results.json").write_text("incomplete json")
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(runner.summarize(self.root), 1)
        self.assertIn("ZW-M890P", stream.getvalue())
        self.assertIn("Cannot parse report", stream.getvalue())
        self.assertTrue(stream.getvalue().isascii())

    def test_summary_output_is_english_for_complete_and_missing_reports(self):
        self.make_reports()
        for complete in (True, False):
            for boards in (runner.BOARDS, runner.BOARDS[:1]):
                with self.subTest(complete=complete, boards=boards):
                    root = self.root if complete else self.root / "missing"
                    summary = self.root / f"step-{complete}-{len(boards)}.md"
                    with patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}, clear=True):
                        with redirect_stdout(io.StringIO()) as stream:
                            self.assertEqual(runner.summarize(root, boards), int(not complete))
                    text = summary.read_text()
                    self.assertTrue(text.isascii())
                    self.assertIn("Functional Test Summary", text)
                    self.assertEqual(stream.getvalue(), text + "\n")
                    if complete:
                        self.assertIn("| Test group | Status | Passed | Failed | Skipped | Seconds |", text)
                        self.assertIn("PASS excludes SKIP; NOT_RUN means not executed.", text)
                    else:
                        self.assertIn("No report received", text)

    def test_report_artifacts_use_english_and_preserve_status_counts(self):
        records = [{"name": status.lower(), "status": status,
                    "children": [runner.item(status.lower(), status)]}
                   for status in ("PASS", "FAIL", "SKIP")]
        records.append(runner.item("pending", "NOT_RUN"))
        report = {"board": "OAM-810E", "phase": "decode", "results": records}
        runner.save_report(report, self.root)
        for name in ("summary.md", "results.json", "junit.xml"):
            self.assertTrue((self.root / name).read_text().isascii())
        text = (self.root / "summary.md").read_text()
        for status in ("PASS", "FAIL", "SKIP", "NOT_RUN"):
            self.assertIn(f"'{status}': 1", text)
        suite = ET.parse(self.root / "junit.xml").getroot()
        self.assertEqual((suite.get("tests"), suite.get("failures"), suite.get("skipped")),
                         ("4", "2", "1"))
        self.assertEqual([node.get("message") for node in suite.iter("failure")],
                         ["See group log", "Not executed"])

    def test_scheduler_failure_cannot_be_hidden_by_passed_reports(self):
        self.make_reports()
        with patch.dict(os.environ, {"PLA_TEST_RESULT": "failure"}, clear=True):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(runner.summarize(self.root), 1)

    def test_pending_groups_are_not_reported_as_passed(self):
        report = {"board": "OAM-810E", "phase": "decode",
                  "results": [runner.item("not-started", "NOT_RUN")]}
        runner.save_report(report, self.root)
        self.assertEqual(ET.parse(self.root / "junit.xml").getroot().get("failures"), "1")
        self.assertIn("NOT_RUN", (self.root / "summary.md").read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
