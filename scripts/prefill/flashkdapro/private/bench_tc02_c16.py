# Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Compare public TC02 FlashKDA calls across two isolated wheel installations.

From outside the checkout, run this file once per wheel on the same idle device.
Set PYTHONPATH and the desired dispatch controls externally for each invocation.

    python /path/to/bench_tc02_c16.py --label pla --seed 42 --output base.json
    PLA_FLASHKDA_TC02_C16=1 python /path/to/bench_tc02_c16.py --label c16 --seed 42 --output new.json --baseline base.json --require-c16

Both passes use caller-owned output buffers. Timings are device event intervals
per call. Accuracy checks all elements for finiteness and compares sampled values
across eager and replay, and across wheels when --baseline is supplied.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys

import torch

import pla
from pla.prefill.flashkdapro import _C, flashkda_fwd


D = 128
WARMUP, TRIALS, REPEAT = 3, 7, 10
MODES = ("eager", "graph")


def cases(official):
    for h in (12, 16, 24, 32, 64, 96):
        fixed = (8192,)
        packed = (1300, 547, 2048, 4297)
        yield h, "fixed", fixed, "none", "standard"
        yield h, "fixed", fixed, "int32", "standard"
        yield h, "packed", packed, "int32", "standard"
    if official:
        for h in (96, 64):
            for layout, lengths in (("fixed", (8192,)),
                                    ("mixed", (1300, 547, 2048, 963, 271, 3063)),
                                    ("uniform", (1024,) * 8)):
                for regime in ("standard", "saturated"):
                    # The primary matrix already contains the trusted N=1 standard case.
                    if (layout, regime) != ("fixed", "standard"):
                        yield h, layout, lengths, "int32", regime


def make_inputs(h, lengths, regime, seed):
    # Match PpuKDA worker.py's public distribution, draw order and V-first state.
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def draw(shape, spread=.5, dtype=torch.bfloat16):
        x = torch.empty(shape, device="cuda", dtype=torch.float32)
        return x.normal_(generator=rng).mul_(spread).to(dtype)

    tokens = sum(lengths)
    q, k, v, g = [draw((1, tokens, h, D))[0] for _ in range(4)]
    beta = draw((1, tokens, h))[0]
    a = torch.empty(h, device="cuda", dtype=torch.float32).uniform_(1, 16, generator=rng).log_()
    dt = torch.empty(h * D, device="cuda", dtype=torch.float32)
    dt.uniform_(math.log(.001), math.log(.1), generator=rng).exp_()
    bias = (dt + (-torch.expm1(-dt)).log()).view(h, D)
    if regime == "saturated":
        a.fill_(math.log(16))
        g.fill_(3)
        bias.zero_()
    initial = draw((len(lengths), h, D, D), .25, torch.float32)
    return (q, k, v, g, beta, a, bias), initial


def sample(tensor, *axes):
    for dim, indices in enumerate(axes):
        if indices is not None:
            index = torch.tensor(indices, dtype=torch.long, device=tensor.device)
            tensor = tensor.index_select(dim, index)
    return tensor.detach().cpu().float().flatten().tolist()


def check(actual, reference):
    """Apply the worker's standard error bounds to a deterministic sample."""
    if not reference or len(actual) != len(reference):
        raise ValueError("mismatched accuracy sample")
    rms = math.sqrt(sum(x * x for x in reference) / len(reference))
    diff = [abs(x - y) for x, y in zip(actual, reference)]
    relative = math.sqrt(sum(x * x for x in diff) / len(diff)) / (rms + 1e-8)
    bad = sum(d > .5 * rms and d / (abs(y) + 1e-8) > .05 for d, y in zip(diff, reference))
    return {"relative_rms": relative, "max_abs": max(diff), "mismatches": bad,
            "passed": bad == 0 and (max(diff) <= 1e-6 or relative < .03)}


def measure(call):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(REPEAT):
        call()
    end.record()
    end.synchronize()
    us = start.elapsed_time(end) * 1000 / REPEAT
    if not math.isfinite(us) or us <= 0:
        raise RuntimeError(f"invalid event time {us}")
    return us


def benchmark(case, seed, reference):
    h, layout, lengths, cu_type, regime = case
    name = f"h{h}-{layout}-{regime}-{cu_type}"
    # Reuse inputs across metadata variants and saturated/standard gates.
    key = hashlib.sha256(f"{seed}:h{h}-{layout}-standard".encode()).digest()
    draw_seed = int.from_bytes(key[:8], "big") >> 1
    inputs, initial = make_inputs(h, lengths, regime, draw_seed)
    offsets = tuple(itertools.accumulate(lengths, initial=0))
    cu = None if cu_type == "none" else torch.tensor(
        offsets, device="cuda", dtype=getattr(torch, cu_type))
    raw = offsets if cu_type == "int32" else None
    out, final = torch.empty_like(inputs[0]), torch.empty_like(initial)

    def call():
        flashkda_fwd(*inputs, out, scale=D ** -.5, lower_bound=-5.,
                     initial_state=initial, final_state=final,
                     cu_seqlens=cu, raw_cu_seqlens=raw)

    # Probe both sides of C16 and value-slice boundaries, including every tail.
    tokens = [i for a, b in zip(offsets, offsets[1:]) for i in (a, a+15, a+16, (a+b)//2, b-1)]
    heads = [0, h // 2, h - 1]
    lanes = [0, 15, 16, 31, 32, 63, 64, 95, 96, 127]
    input_probe = [sample(x, tokens, heads, lanes) for x in inputs[:4]]
    input_probe += [sample(inputs[4], tokens, heads), sample(inputs[5], heads),
                    sample(inputs[6], heads, lanes), sample(initial, None, heads, lanes, lanes)]
    digest = hashlib.sha256(json.dumps(input_probe, allow_nan=False).encode()).hexdigest()
    base = None if reference is None else reference[name]
    if base is not None and base["input_sample_sha256"] != digest:
        raise ValueError(f"{name}: paired input sample mismatch")

    counter = getattr(_C, "_c16_launch_count", None)
    before = counter() if counter else None
    for _ in range(WARMUP):
        call()
    torch.cuda.synchronize()
    pre_capture = counter() if counter else None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        call()
    captured = counter() if counter else None
    calls = {"eager": call, "graph": graph.replay}
    samples = {}
    for mode, run in calls.items():
        for _ in range(WARMUP if mode == "graph" else 0):
            run()
        out.fill_(float("nan"))
        final.fill_(float("nan"))
        run()
        if not torch.isfinite(out).all().item() or not torch.isfinite(final).all().item():
            raise RuntimeError(f"{name}: nonfinite or unwritten {mode} result")
        samples[mode] = {"output": sample(out, tokens, heads, lanes),
                         "state": sample(final, None, heads, lanes, lanes)}

    trials = {mode: [] for mode in MODES}
    for trial in range(TRIALS):
        for mode in (MODES if trial % 2 == 0 else MODES[::-1]):
            trials[mode].append(measure(calls[mode]))

    row = {"id": name, "heads": h, "lengths": lengths, "cu": cu_type,
           "trusted_offsets": raw is not None, "regime": regime, "draw_seed": draw_seed,
           "input_sample_sha256": digest, "finite": True, "sample": samples["graph"],
           "c16_launch_delta": counter() - before if counter else None,
           "c16_capture_delta": captured - pre_capture if counter else None,
           "trials_us": trials}
    for mode in MODES:
        field = mode + "_us"
        row[field] = statistics.median(trials[mode])
        if base is not None:
            row[mode + "_speedup"] = base[field] / row[field]
    checks = {"eager_vs_graph": samples["eager"]}
    if base is not None:
        checks["baseline"] = base["sample"]
    row["accuracy"] = {f"{key}_{kind}": check(samples["graph"][kind], expected[kind])
                       for key, expected in checks.items() for kind in ("output", "state")}
    row["passed"] = all(metric["passed"] for metric in row["accuracy"].values())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--official", action="store_true", help="include the entire PpuKDA official matrix")
    parser.add_argument("--require-c16", action="store_true", help="fail on any fallback")
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) != (8, 9):
        raise RuntimeError("requires TC02")
    binary = Path(_C.__file__).resolve()
    result = {
        "label": args.label, "seed": args.seed, "passed": False, "rows": [],
        "pla_version": pla.__version__, "pla_file": pla.__file__,
        "extension": str(binary), "extension_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "torch": str(torch.__version__), "python": sys.version,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "device": {"name": props.name, "uuid": str(getattr(props, "uuid", "")),
                   "cu_count": props.multi_processor_count, "visible": os.getenv("CUDA_VISIBLE_DEVICES")},
        "environment": {k: v for k, v in os.environ.items() if k.startswith("PLA_FLASHKDA_")},
        "protocol": {"warmup": WARMUP, "trials": TRIALS, "repeat": REPEAT,
                     "timer": "device event microseconds per call, median of trial means"},
    }
    reference = None
    if args.baseline:
        if args.output.resolve() == args.baseline.resolve():
            parser.error("output must differ from baseline")
        base = json.loads(args.baseline.read_text())
        if not base["passed"] or any(base[k] != result[k] for k in
                                     ("seed", "script_sha256", "device", "protocol")):
            parser.error("baseline failed or differs in seed, script, device or timing protocol")
        result["baseline"] = {"label": base["label"], "extension_sha256": base["extension_sha256"]}
        reference = {row["id"]: row for row in base["rows"]}
    rows = result["rows"]
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for case in cases(args.official):
            row = benchmark(case, args.seed, reference)
            if args.require_c16:
                row["passed"] &= (row["c16_capture_delta"] == 1 and
                                  row["c16_launch_delta"] == WARMUP + 2 + TRIALS * REPEAT)
            rows.append(row)
            print(f"{row['id']} eager={row['eager_us']:.2f}us graph={row['graph_us']:.2f}us "
                  f"c16_capture={row['c16_capture_delta']} passed={row['passed']}", flush=True)
    result["passed"] = all(row["passed"] for row in rows)
    if reference is not None:
        result["geomean_speedup"] = {
            mode: statistics.geometric_mean(row[mode + "_speedup"] for row in rows)
            for mode in MODES}
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
