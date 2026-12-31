# Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Alternate two native GDN64 builds on identical synthetic repair workloads.

    python3 scripts/prefill/flashqla/bench_gdn64_repair.py \
        --baseline old.whl --candidate new.whl --mode all --json repair.json

Run without a profiler. Timings cover the entire native forward, including
allocation, detection and replay. The numerical reference is the old binary.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import tempfile
import zipfile

import torch
import torch.nn.functional as F

if __package__:
    from .bench_gdn64 import make_inputs, timed_us
else:
    from bench_gdn64 import make_inputs, timed_us


MODES = ("repeated", "near", "local")


def load_build(name, source, tmp):
    """Use a distinct module name ending in _C for each PyInit__C entry."""
    if source is None:
        from pla.prefill.flashqla import _C as module
        path = Path(module.__file__).resolve()
    else:
        path = Path(source).resolve()
        if path.suffix == ".whl":
            with zipfile.ZipFile(path) as wheel:
                member, = [s for s in wheel.namelist()
                           if s.startswith("pla/prefill/flashqla/_C") and s.endswith(".so")]
                path = Path(tmp) / name / Path(member).name
                path.parent.mkdir()
                path.write_bytes(wheel.read(member))
        elif path.is_dir():
            path, = list(path.glob("pla/prefill/flashqla/_C*.so")) or list(path.glob("_C*.so"))
        spec = importlib.util.spec_from_file_location(name + "._C", path)
        if spec is None:
            raise ValueError(f"Expected a FlashQLA extension or wheel, got {source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    info = dict(source=source or str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return module._gdn64_fwd, info


def set_keys(k, mode, hits, run_length, noise):
    """Change only K. Put the local run inside one complete middle tile."""
    if hits == 0:
        return
    if mode == "local":
        start = (k.size(1) // 32 // 2) * 32 + (32 - run_length) // 2
        rows = k[:, start:start + run_length, :hits]
    else:
        rows = k[:, :, :hits]
    anchor = rows[:, :1].clone()
    if mode == "near":
        perturbation = torch.randn_like(rows, dtype=torch.float32) * noise
        rows.copy_(F.normalize(anchor.float() + perturbation, dim=-1))
    else:
        rows.copy_(anchor.expand_as(rows))


def check_hits(k, hits):
    """Mirror the KKT guard on the actual BF16 keys, outside timing."""
    t = k.size(1)
    tiles = F.pad(k[0].float(), (0, 0, 0, 0, 0, -t % 32)).view(-1, 32, 32, 64)
    aligned = torch.zeros(tiles.shape[:-1], device=k.device, dtype=torch.bool)
    for lag in range(1, 5):
        dots = (tiles[:, lag:] * tiles[:, :-lag]).sum(-1)
        aligned[:, lag:] |= dots.abs() > 0.97
    active = (aligned[:, :-2] & aligned[:, 1:-1] & aligned[:, 2:]).any(dim=1)
    counts = active.sum(0).tolist()
    if [i for i, n in enumerate(counts) if n] != list(range(hits)):
        raise RuntimeError(f"Expected first {hits} key heads to trigger, got {counts}")
    return counts


def compare(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise RuntimeError("Forward outputs have different shapes or dtypes")
    if not reference.isfinite().all() or not actual.isfinite().all():
        raise RuntimeError("Nonfinite output or final state")
    ref = reference.float()
    diff = actual.float() - ref
    return dict(max_abs=diff.abs().max().item(),
                rel_l2=(diff.norm() / ref.norm().clamp_min(1e-30)).item(),
                different=(actual != reference).sum().item())


def benchmark(args, builds, length, mode, hits):
    torch.manual_seed(args.seed)
    x = make_inputs(length, 64)
    set_keys(x["k"], mode, hits, args.run_length, args.noise)
    counts = check_hits(x["k"], hits)
    saved = x["initial_state"].clone()
    params = (x["q"], x["k"], x["v"], x["g"], x["beta"], x["initial_state"],
              x["scale"], True, args.folded)
    runners = {name: (lambda fn=fn: fn(*params)) for name, fn in builds.items()}
    baseline, candidate = runners.values()
    for _ in range(args.warmup):
        baseline()
        candidate()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    torch.cuda.synchronize()
    samples = []
    for i in range(args.pairs):
        order = list(runners) if i % 2 == 0 else list(reversed(runners))
        sample = {name: timed_us(runners[name], args.repeat, start, end) for name in order}
        samples.append(dict(first=order[0], baseline_us=sample["baseline"],
                            candidate_us=sample["candidate"],
                            speedup=sample["baseline"] / sample["candidate"]))
    old = median(s["baseline_us"] for s in samples)
    new = median(s["candidate_us"] for s in samples)
    ref_sums, ref_a, ref_o, ref_ht = baseline()
    sums, a, o, ht = candidate()
    if not torch.equal(ref_sums, sums) or not torch.equal(ref_a, a):
        raise RuntimeError("Auxiliary gate sums or triangular coefficients changed")
    first_other = hits * 4
    if hits < 32 and (not torch.equal(o[:, :, first_other:], ref_o[:, :, first_other:])
                      or not torch.equal(ht[:, first_other:], ref_ht[:, first_other:])):
        raise RuntimeError("An unmarked head changed")
    if not torch.equal(saved, x["initial_state"]):
        raise RuntimeError("Dense initial state was modified")
    return dict(length=length, mode=mode, hits=hits, guard_tiles_per_key=counts,
                baseline_us=old, candidate_us=new, speedup=old / new,
                output=compare(o, ref_o), state=compare(ht, ref_ht),
                auxiliary_exact=True, unmarked_exact=True if hits < 32 else None,
                pairs=samples)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Old .so, wheel or install directory")
    parser.add_argument("--candidate", help="New .so, wheel or directory. Defaults to installed PLA")
    parser.add_argument("--mode", choices=(*MODES, "all"), default="repeated")
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 1696])
    parser.add_argument("--hits", type=int, nargs="+", default=[0, 1, 4, 16, 32])
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-length", type=int, choices=(4, 5, 6), default=5)
    parser.add_argument("--noise", type=float, default=0.008)
    parser.add_argument("--folded", action=argparse.BooleanOptionalAction,
                        default=os.getenv("PLA_FLASHQLA_TC02_FOLDED", "1") != "0")
    parser.add_argument("--require-exact", action="store_true",
                        help="Fail after reporting if any output or state element changed")
    parser.add_argument("--json", metavar="FILE")
    args = parser.parse_args()
    if min(args.lengths) < 32 or min(args.hits) < 0 or max(args.hits) > 32:
        parser.error("Use lengths >= 32 and key head counts from 0 to 32")
    if min(args.warmup, args.pairs, args.repeat) < 1 or args.noise <= 0:
        parser.error("Warmup, pairs, repeat and noise must be positive")
    modes = MODES if args.mode == "all" else [args.mode]
    report = dict(args=vars(args), device=torch.cuda.get_device_name(),
                  torch=torch.__version__, builds={}, cases=[])
    with tempfile.TemporaryDirectory() as tmp:
        builds = {}
        for name in ("baseline", "candidate"):
            builds[name], report["builds"][name] = load_build(name, getattr(args, name), tmp)
        if builds["baseline"] is builds["candidate"]:
            raise RuntimeError("Both builds resolved to the same native function")
        for mode in modes:
            for length in args.lengths:
                for hits in args.hits:
                    case = benchmark(args, builds, length, mode, hits)
                    report["cases"].append(case)
                    print(json.dumps(case), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    if args.require_exact and any(case[k]["different"] for case in report["cases"]
                                  for k in ("output", "state")):
        raise SystemExit("Numerical changes detected")


if __name__ == "__main__":
    main()
