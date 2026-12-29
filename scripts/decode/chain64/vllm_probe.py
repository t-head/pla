#!/usr/bin/env python3
# Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Run from the PLA checkout with its patched pla.decode on PYTHONPATH.

python vllm_probe.py --steps 8 --batches 8,32,96 --chain64 --json dense.json
python vllm_probe.py --steps 4,8,16 --batches 8,96 --ragged --json ragged.json
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0, str(Path.cwd() / "scripts/decode"))
from bench_kda_chain64_vllm import _build_pools, _set_impl, forward


def storage(p):
    # _build_pools allocates all rows including the last 256-float gap.
    s = p["initial_state_source"]
    return s.as_strided((len(s), s.stride(0)), (s.stride(0), 1))


def duplicate(p):
    s = p["initial_state_source"]
    new = storage(p).clone().as_strided(s.shape, s.stride())
    return dict(p, initial_state_source=new, out=torch.full_like(
        p["v"], float("nan"), memory_format=torch.contiguous_format))


def capture(impl, pools, original, steps, loops):
    _set_impl(impl)
    forward(**pools[0])
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        forward(**pools[0])
        torch.cuda.synchronize()
    names = sorted({e.name for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA and "kda_chain64" in e.name})
    tmax = next(t for t in (4, 8, 16) if steps <= t)
    want = "kda_chain64_kernel<" if impl == "chain64" else (
        f"kda_chain64_verify_kernel<{tmax},{int(impl == 'warp')},0>")
    compact = [n.replace(" ", "").replace("(bool)", "").replace("(int)", "")
               .replace("true", "1").replace("false", "0") for n in names]
    if len(names) != 1 or want not in compact[0]:
        raise RuntimeError(f"{impl}: expected {want}, profiler recorded {names}")
    storage(pools[0]).copy_(storage(original[0]))
    pools[0]["out"].fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(loops):
            for p in pools:
                forward(**p)
    return graph, names[0]


def compare(a, b, output):
    rtol, atol = (2e-2, 2e-4) if output else (1e-5, 2e-6)
    bits = torch.int16 if output else torch.int32
    same = torch.equal(a.view(bits), b.view(bits))
    da = 0.0
    # Bound temporary storage even on multi-GiB state pools.
    for x, y in zip(a.split(16), b.split(16)):
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("non-finite output/state")
        if not same:
            torch.testing.assert_close(x.float(), y.float(), rtol=rtol, atol=atol)
            da = max(da, (x.float() - y.float()).abs().max().item())
    return {"bitwise_equal": same, "max_abs": da}


def check(copies, original):
    result = []
    for i, p in enumerate(original):
        width = p["initial_state_source"][0].numel()
        for name, pools in copies.items():
            if not torch.equal(storage(pools[i])[:, width:], storage(p)[:, width:]):
                raise AssertionError(f"{name} pool {i} overwrote padding")
        for ref, test in itertools.combinations(sorted(copies), 2):
            x, y = copies[test][i], copies[ref][i]
            result.append(dict(pool=i, ref=ref, test=test, padding_ok=True,
                               out=compare(x["out"], y["out"], True),
                               state=compare(x["initial_state_source"], y["initial_state_source"], False)))
    return result


def run(args, batch, steps):
    impls = ["fast", "warp"] + (["chain64"] if args.chain64 else [])
    seed = args.seed + steps * 1000 + batch
    original = _build_pools(batch, steps, args.heads, args.pools,
                            args.pool_slots or max(batch * steps + 256, 1024),
                            False, args.ragged, "rand", seed)
    copies = {n: [duplicate(p) for p in original] for n in impls}
    graphs, names = {}, {}
    for n in impls:
        graphs[n], names[n] = capture(n, copies[n], original, steps, args.loops)
        graphs[n].replay()
    first = check(copies, original)
    samples = {n: [] for n in impls}
    for _ in range(3):
        for g in graphs.values():
            g.replay()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    orders = []
    for r in range(args.rounds):
        k = r % len(impls)
        order = impls[k:] + impls[:k]
        orders.append(order)
        for n in order:
            start.record()
            for _ in range(args.replays):
                graphs[n].replay()
            end.record()
            end.synchronize()
            samples[n].append(start.elapsed_time(end) / (args.replays * args.pools * args.loops))
    last = check(copies, original)
    med = {n: statistics.median(ts) for n, ts in samples.items()}
    exact = all(c["out"]["bitwise_equal"] and c["state"]["bitwise_equal"]
                for c in first + last if c["ref"] == "fast" and c["test"] == "warp")
    return dict(batch=batch, steps=steps, seed=seed, kernels=names, order=orders,
                tokens=[p["v"].size(1) for p in original], pitch=storage(original[0]).size(1),
                first=first, last=last, warp_bitwise_equal_to_fast=exact, samples_ms=samples,
                median_ms=med, warp_speedup_vs_fast=med["fast"] / med["warp"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches", default="8,32,96")
    ap.add_argument("--steps", default="8")
    for flag, default in (("heads", 64), ("pools", 2), ("pool-slots", 0),
                          ("rounds", 12), ("replays", 4), ("loops", 1), ("seed", 2026)):
        ap.add_argument("--" + flag, type=int, default=default)
    for flag in ("ragged", "chain64", "require-exact"):
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        ap.error("requires TC02")
    if min(args.pools, args.replays, args.heads, args.loops) < 1 or args.rounds < 2:
        ap.error("need positive pools, replays, heads and at least 2 rounds")
    results = []
    doc = dict(config=vars(args), torch=torch.__version__, device=torch.cuda.get_device_name(),
               visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), results=results)
    for t in map(int, args.steps.split(",")):
        for b in map(int, args.batches.split(",")):
            if not 1 <= t <= 16 or not 1 <= b <= 32767:
                ap.error("steps must be 1..16 and batch 1..32767")
            row = run(args, b, t)
            results.append(row)
            Path(args.json).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            print(b, t, row["median_ms"], "speedup", row["warp_speedup_vs_fast"],
                  "exact", row["warp_bitwise_equal_to_fast"], flush=True)
            if args.require_exact and not row["warp_bitwise_equal_to_fast"]:
                raise AssertionError("warp differs bitwise from fast")


if __name__ == "__main__":
    main()
