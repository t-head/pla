# SPDX-License-Identifier: BSD-3-Clause

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from functional_cases import BASELINE, BOARDS, cases

ROOT = Path(__file__).resolve().parents[3]
PHASES = ("decode", "prefill")
EXTENSION_DIRS = {
    "pla/decode", "pla/decode/gdn/v_last", "pla/decode/gdn_replayssm",
    "pla/decode/kda_replayssm_sglang", "pla/decode/kda_replayssm_vllm",
    "pla/prefill/flashqla", "pla/prefill/flashkdapro", "pla/prefill/flashkdapro/_tc01_fla",
}
BUILD_MANIFEST = "pla/prefill/flashkdapro/_tc01_fla/_build_manifest.json"
START = re.compile(r"\*---\s*start test case (\d+)(?:/(\d+))?(?: \((.*?)\))?\s*---\*")
VERDICT = re.compile(r"---\s*case (pass|fail)\s*!+\s*---")


def item(name, status, detail=""):
    return {"name": name, "status": status, "detail": detail}


def parse_markers(text):
    rows, active, planned, previous = [], None, 0, ""
    for line in text.splitlines():
        start = START.search(line)
        if start:
            if active is not None:
                rows.append(item(active, "FAIL", "Missing end marker"))
            active = f"{start[1]}: {start[3] or ''}"
            planned = max(planned, int(start[2] or 0))
        verdict = VERDICT.search(line)
        if verdict:
            if active is None:
                rows.append(item("protocol", "FAIL", "End marker without a start marker"))
            else:
                # Keep the line above the marker (the metrics/assert line) as
                # the failure detail; junit and the summary otherwise can only
                # say "see group log".
                rows.append(item(active, "PASS" if verdict[1] == "pass" else "FAIL",
                                 "" if verdict[1] == "pass" else previous.strip()))
            active = None
        if line.strip():
            previous = line
    if active is not None:
        rows.append(item(active, "FAIL", "Missing result when the process ended"))
    totals = re.findall(r"^Total cases:\s*(\d+)", text, re.MULTILINE)
    planned_headers = re.findall(r"^Planned cases:\s*(\d+)", text, re.MULTILINE)
    planned = max([planned] + [int(value) for value in planned_headers])
    if not rows or not totals or len(rows) < planned or len(rows) != sum(map(int, totals)):
        rows.append(item("incomplete", "FAIL", f"Planned {planned}; received {len(rows)} results or missing a complete summary"))
    return rows


def parse_pytest(path):
    rows = []
    for node in ET.parse(path).iter("testcase"):
        status = "PASS"
        detail = ""
        for tag, value in (("skipped", "SKIP"), ("failure", "FAIL"), ("error", "FAIL")):
            child = node.find(tag)
            if child is not None:
                status, detail = value, child.get("message", "")
        rows.append(item(node.get("name", "unknown"), status, detail))
    return rows or [item("empty-pytest", "FAIL", "No tests collected")]


def parse_jsonl(path, expected):
    rows = []
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        rows.append(item(f"{row.get('source')}:{row.get('line')}",
                         "PASS" if row.get("pass") is True else "FAIL",
                         str(row.get("error", ""))))
    if len(rows) != expected or expected == 0:
        rows.append(item("inventory", "FAIL", f"Expected {expected}, received {len(rows)}"))
    return rows


def print_fail_blocks(case, text, limit=20):
    """Print failed case blocks (header, raw case, metrics, verdict marker).

    A tail window cannot show them: marker scripts end with a SUMMARY block,
    so the last lines are always passing cases and the mid-file failure
    markers never reach the job console.
    """
    lines = text.splitlines()
    fails = []
    for index, line in enumerate(lines):
        verdict = VERDICT.search(line)
        if verdict and verdict[1] == "fail":
            fails.append(index)
    for index in fails[:limit]:
        start = index
        while start > 0 and not START.search(lines[start]):
            start -= 1
        print("\n".join(lines[start:index + 1]), flush=True)
    if fails:
        more = f" ({len(fails) - limit} more not shown)" if len(fails) > limit else ""
        print(f"{len(fails)} failed block(s){more}; full log: {case.name}/stdout.log", flush=True)
    else:
        # Crash/timeout path: no verdict markers at all, the tail is the clue.
        print("\n".join(lines[-30:]), flush=True)
        print(f"no fail markers found; tail shown; full log: {case.name}/stdout.log", flush=True)


def execute(command, cwd, env, log, timeout):
    with log.open("w") as stream:
        stream.write(shlex.join(command) + "\n")
        stream.flush()
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            stream.write(f"\nTIMEOUT after {timeout}s\n")
            return 124
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise


def stage_wheel(wheel, root=ROOT):
    with ZipFile(wheel) as archive:
        extensions = [name for name in archive.namelist()
                      if Path(name).name.startswith("_C.") and name.endswith(".so")]
        if (len(extensions) != len(EXTENSION_DIRS)
                or {str(Path(name).parent) for name in extensions} != EXTENSION_DIRS):
            raise ValueError(f"Wheel must contain all {len(EXTENSION_DIRS)} PLA extensions")
        if BUILD_MANIFEST not in archive.namelist():
            raise ValueError("Wheel is missing the FLA build manifest")
        for name in archive.namelist():
            if name.startswith("pla/") and name.endswith(".py"):
                if ".." in Path(name).parts or (root / name).read_bytes() != archive.read(name):
                    raise ValueError(f"Wheel does not match the current source: {name}")
        for name in extensions + [BUILD_MANIFEST]:
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
            print(f"staged: {name}")


def validate_inventory(selected):
    if not selected:
        raise ValueError("Test matrix is empty")
    if len({case.name for case in selected}) != len(selected):
        raise ValueError("Duplicate test group names")
    for case in selected:
        scripts = [arg for arg in case.argv if arg.endswith(".py")] if case.report == "pytest" else case.argv[:1]
        for name in scripts:
            script = ROOT / ("tests" if case.report == "pytest" else "") / name
            if not script.is_file():
                raise FileNotFoundError(script)
        if not case.boards or not set(case.boards) <= set(BOARDS):
            raise ValueError(f"Invalid boards for {case.name}: {case.boards}")
        lists = list(case.lists) + [arg.split("=", 1)[1] for arg in case.argv
                                   if arg.startswith("--caselist=")]
        for name in lists:
            path = ROOT / name
            if not path.is_file() or not any(
                line.strip() and not line.startswith("#") for line in path.read_text().splitlines()
            ):
                raise ValueError(f"Missing or empty caselist: {path}")


def prepare(case, directory):
    command = [sys.executable, "-u", *case.argv]
    cwd = ROOT
    expected = None
    if case.report == "pytest":
        cwd = ROOT / "tests"
        command = [sys.executable, "-m", "pytest", *case.argv, "-v",
                   "-o", "console_output_style=classic", f"--junitxml={directory / 'pytest.xml'}"]
    if case.lists:
        lists = directory / "lists"
        lists.mkdir()
        expected = 0
        for name in case.lists:
            source = ROOT / name
            text = source.read_text()
            if case.sample_rows:
                rows = [line for line in text.splitlines() if line.lstrip().startswith("[")]
                text = "\n".join(rows[:case.sample_rows]) + "\n"
            (lists / source.name).write_text(text)
            expected += sum(line.startswith("[KDA]") for line in text.splitlines())
        if case.report == "jsonl":
            command += [f"--list-dir={lists}", f"--output={directory / 'replay.jsonl'}",
                        f"--expected-list-files={len(case.lists)}", f"--expected-records={expected}"]
        else:
            command.append(f"--caselist={lists}")
    return command, cwd, expected


def run_case(case, output, timeout):
    directory = output / case.name
    directory.mkdir()
    started = time.monotonic()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PLA_FLASHKDA_TC01_IMPL", None)
    env["SAIL_PLA_CUDA"] = "1"
    if case.legacy:
        env["PLA_FLASHKDA_TC01_IMPL"] = "legacy"
    log = directory / "stdout.log"
    command, cwd, expected = prepare(case, directory)
    # Marker scripts append fail.log in their cwd; scope it to this group so
    # the copy below never carries failures over from an earlier group, and
    # keep it in the report dir instead of losing it with the worker pod.
    group_fail_log = Path(cwd) / "fail.log"
    group_fail_log.unlink(missing_ok=True)
    rc = execute(command, cwd, env, log, timeout)
    if group_fail_log.is_file():
        shutil.copyfile(group_fail_log, directory / "fail.log")
    text = log.read_text(errors="replace")
    try:
        if case.report == "markers":
            children = parse_markers(text)
        elif case.report == "pytest":
            children = parse_pytest(directory / "pytest.xml")
        elif case.report == "jsonl":
            children = parse_jsonl(directory / "replay.jsonl", expected)
        else:
            skipped = case.name == "flashkda-tc01-auto-cp" and "SKIP: tc01 test requires" in text
            children = [item(case.name, "SKIP" if skipped else "PASS")]
    except (OSError, ValueError, ET.ParseError) as exc:
        children = [item("report", "FAIL", str(exc))]
    if rc:
        children.append(item("process", "FAIL", f"exit={rc}; log: {case.name}/stdout.log"))
    if not any(child["status"] == "PASS" for child in children):
        children.append(item("execution", "FAIL", "No applicable test passed; all-skipped is not validation"))
    counts = Counter(child["status"] for child in children)
    status = "FAIL" if counts["FAIL"] else "PASS"
    result = {"name": case.name, "status": status, "returncode": rc,
              "seconds": round(time.monotonic() - started, 2), "children": children,
              "command": command, "log": f"{case.name}/stdout.log",
              "source_lists": case.lists, "sample_rows_per_list": case.sample_rows}
    print(f"{case.name}: {status} {dict(counts)} ({result['seconds']}s)", flush=True)
    if status == "FAIL":
        print_fail_blocks(case, text)
    return result


def markdown(report):
    records = report["results"]
    counts = Counter(record["status"] for record in records)
    lines = [f"## PLA {report['board']} / {report['phase']}",
             f"Source revision: `{report.get('revision', 'local')}`; functional matrix baseline: `{BASELINE}`.",
             f"Test groups: {dict(counts)}. PASS excludes SKIP; NOT_RUN means not executed.",
             "Scripts without per-case reporting are counted at process level; see logs for detailed assertions.", "",
             "| Test group | Status | Passed | Failed | Skipped | Seconds |",
             "|---|---|---:|---:|---:|---:|"]
    for record in records:
        child = Counter(row["status"] for row in record.get("children", []))
        lines.append(f"| {record['name']} | {record['status']} | {child['PASS']} | "
                     f"{child['FAIL']} | {child['SKIP']} | {record.get('seconds', 0)} |")
    return "\n".join(lines) + "\n"


def save_report(report, output):
    text = json.dumps(report, ensure_ascii=False, indent=2)
    pending = output / "results.json.tmp"
    pending.write_text(text)
    pending.replace(output / "results.json")
    (output / "summary.md").write_text(markdown(report))
    suite = ET.Element("testsuite", name=f"{report['board']}-{report['phase']}")
    totals = Counter()
    for record in report["results"]:
        children = record.get("children") or [item(record["name"], "FAIL", "Not executed")]
        for child in children:
            node = ET.SubElement(suite, "testcase", classname=record["name"], name=child["name"])
            totals["tests"] += 1
            if child["status"] == "FAIL":
                totals["failures"] += 1
                ET.SubElement(node, "failure", message=child.get("detail", "") or "See group log")
            elif child["status"] == "SKIP":
                totals["skipped"] += 1
                ET.SubElement(node, "skipped", message=child.get("detail", ""))
    for key in ("tests", "failures", "skipped"):
        suite.set(key, str(totals[key]))
    ET.ElementTree(suite).write(output / "junit.xml", encoding="utf-8", xml_declaration=True)


def summarize(root, boards=BOARDS):
    reports = {}
    failed = False
    title = "Both Platforms" if len(boards) == 2 else ", ".join(boards)
    texts = [f"# PLA {title} Functional Test Summary\n"]
    for name in ("PLA_BUILD_RESULT", "PLA_TEST_RESULT", "PLA_DECODE_RESULT", "PLA_PREFILL_RESULT"):
        if os.environ.get(name):
            texts.append(f"{name}: `{os.environ[name]}`\n")
            failed |= os.environ[name] != "success"
    for path in root.rglob("results.json"):
        try:
            report = json.loads(path.read_text())
            key = (report["board"], report["phase"])
            if key in reports or not isinstance(report["results"], list):
                raise ValueError("Duplicate report or invalid results format")
            reports[key] = report
        except (OSError, ValueError, KeyError, TypeError) as exc:
            texts.append(f"FAIL: Cannot parse report {path.name}: {exc}\n")
            failed = True
    annotations = []
    for board in boards:
        for phase in PHASES:
            report = reports.get((board, phase))
            if report is None:
                texts.append(f"## {board} / {phase}\nFAIL: No report received. Check build, scheduling, or environment setup logs.\n")
                annotations.append(f"::error::PLA {board}/{phase}: no report received; check build, scheduling, or environment logs")
                failed = True
                continue
            expected = {case.name for case in cases(board) if case.phase == phase} | {"environment"}
            actual = {row["name"] for row in report["results"]}
            if actual != expected or len(actual) != len(report["results"]):
                texts.append(f"FAIL: Incomplete test group inventory for {board}/{phase}.\n")
                failed = True
            bad_rows = [row for row in report["results"] if row["status"] != "PASS"]
            failed |= bool(bad_rows)
            texts.append(markdown(report))
            if not bad_rows:
                continue
            # The group table alone hides the cause: list every failed group
            # with its failed sub-cases so the Summary page shows the reason.
            details = [f"## {board} / {phase} failure details"]
            for row in bad_rows:
                bad = [child for child in row.get("children", []) if child["status"] == "FAIL"]
                details.append(f"### {row['name']}: {row['status']}, {len(bad)} failed sub-case(s)")
                for child in bad[:20]:
                    details.append(f"- {child['name']}: {child.get('detail') or 'see group log'}")
                if len(bad) > 20:
                    details.append(f"- ... {len(bad) - 20} more failed sub-cases")
                details.append(f"- full log: {board}/{phase}/{row['name']}/stdout.log")
                annotations.append(
                    f"::error::PLA {board}/{phase}/{row['name']}: {len(bad)} failed sub-case(s);"
                    f" reason in summary and artifact {board}/{phase}/{row['name']}/stdout.log")
            texts.append("\n".join(details) + "\n")
    # Workflow commands are honored on stderr, and keeping them off stdout
    # preserves "summarize stdout is exactly the summary text".
    for line in annotations[:10]:
        print(line, file=sys.stderr, flush=True)
    if len(annotations) > 10:
        print(f"::error::PLA: {len(annotations) - 10} more failed groups listed in the summary below",
              file=sys.stderr, flush=True)
    text = "\n".join(texts)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            stream.write(text)
    return int(failed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--board", choices=BOARDS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--budget-seconds", type=int, default=18000)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--summary-root", type=Path)
    parser.add_argument("--stage-wheel", type=Path)
    args = parser.parse_args()
    if args.stage_wheel is not None:
        stage_wheel(args.stage_wheel)
        return 0
    if args.summary_root is not None:
        return summarize(args.summary_root, (args.board,) if args.board else BOARDS)
    selected = [case for case in cases(args.board) if not args.phase or case.phase == args.phase]
    validate_inventory(selected)
    if args.list:
        for case in selected:
            print(case.phase, case.name, shlex.join(case.argv), case.lists)
        print(f"Total groups: {len(selected)}")
        return 0
    if not args.output or not args.board or not args.phase or args.budget_seconds <= 0:
        parser.error("Running tests requires --output, --board, --phase, and a positive time budget")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"board": args.board, "phase": args.phase, "baseline": BASELINE,
              "revision": os.environ.get("PLA_TEST_REVISION", "local"),
              "results": [item("environment", "NOT_RUN")] + [item(case.name, "NOT_RUN") for case in selected]}
    save_report(report, output)
    deadline = time.monotonic() + args.budget_seconds

    def terminate(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, terminate)
    try:
        capability = {"OAM-810E": (8, 0), "ZW-M890P": (8, 9)}[args.board]
        probe = (
            "import importlib, torch; "
            "assert torch.cuda.is_available(), 'PPU unavailable'; "
            f"assert torch.cuda.get_device_capability(0) == {capability!r}, 'Unexpected board capability'; "
            "print('torch=', torch.__version__, 'devices=', torch.cuda.device_count()); "
            "print(torch.cuda.get_device_name(0)); "
            "[print(importlib.import_module(n).__file__) for n in "
            "('pla.decode._C','pla.decode.gdn.v_last._C','pla.decode.gdn_replayssm._C',"
            "'pla.decode.kda_replayssm_sglang._C','pla.decode.kda_replayssm_vllm._C',"
            "'pla.prefill.flashqla._C','pla.prefill.flashkdapro._C','pla.prefill.flashkdapro._tc01_fla._C')]; "
            "torch.cuda.synchronize()"
        )
        probe_env = os.environ.copy()
        probe_env.pop("PYTHONPATH", None)
        rc = execute([sys.executable, "-c", probe], output, probe_env, output / "environment.log", 120)
        report["results"][0] = {"name": "environment", "status": "FAIL" if rc else "PASS",
                                "children": [item("environment", "FAIL" if rc else "PASS", f"exit={rc}")]}
        save_report(report, output)
        if rc:
            return 1
        for index, case in enumerate(selected, 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            print(f"[{index}/{len(selected)}] {case.name}", flush=True)
            try:
                report["results"][index] = run_case(case, output, min(case.timeout, remaining))
            except Exception as exc:
                report["results"][index] = {"name": case.name, "status": "FAIL",
                    "children": [item("runner", "FAIL", f"{type(exc).__name__}: {exc}")]}
            save_report(report, output)
    finally:
        save_report(report, output)
        print(markdown(report), flush=True)
    return int(any(row["status"] != "PASS" for row in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
