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

"""Compare dense-state GDN prefill on matched BF16 IO, using eager CUDA events.

    python3 scripts/prefill/flashqla/bench_gdn64.py --quick
    python3 scripts/prefill/flashqla/bench_gdn64.py --fla repo --json results.json

Effective GB/s counts each required tensor once per read or write. It excludes
auxiliary outputs, workspace, metadata and cache effects. Use --trace-only
with a hardware profiler in a separate run to measure physical HBM traffic.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys

import torch
import torch.nn.functional as F


def make_inputs(length, dim, device="cuda"):
    # Keep H*D, Hg*D and the four-way GVA ratio constant across both cases.
    h, hg = 8192 // dim, 2048 // dim

    def rand(*shape):
        return torch.randn(1, *shape, device=device, dtype=torch.float32)

    return dict(
        q=F.normalize(rand(length, hg, dim), dim=-1).bfloat16(),
        k=F.normalize(rand(length, hg, dim), dim=-1).bfloat16(),
        v=rand(length, h, dim).bfloat16(),
        g=F.logsigmoid(rand(length, h)) / 16,
        beta=rand(length, h).sigmoid(),
        scale=dim ** -0.5,
        initial_state=rand(h, dim, dim) * 0.02,
        cu_seqlens=torch.tensor([0, length], device=device, dtype=torch.int32),
    )


def logical_bytes(x):
    sizes = {k: x[k].numel() * x[k].element_size()
             for k in ("q", "k", "v", "g", "beta", "initial_state")}
    return dict(sizes, output=sizes["v"], final_state=sizes["initial_state"])


def recurrent(x):
    """Eager per-token FP32 reference. Head expansion and casts are timed."""
    group = x["v"].size(2) // x["q"].size(2)
    q, k = (x[name][0].float().repeat_interleave(group, 1).unsqueeze(2)
            for name in ("q", "k"))
    q.mul_(x["scale"])
    v = x["v"][0].float().unsqueeze(2)
    decay = x["g"][0].exp()[..., None, None]
    beta = x["beta"][0, ..., None, None]
    state = x["initial_state"][0]
    out = torch.empty_like(x["v"])
    for t in range(v.size(0)):
        state = state * decay[t]
        update = (v[t] - torch.bmm(k[t], state)) * beta[t]
        state.addcmul_(k[t].transpose(1, 2), update)
        out[0, t].copy_(torch.bmm(q[t], state).squeeze(1))
    return out, state.unsqueeze(0)


def make_runner(name, x):
    if name.startswith("pla"):
        from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

        def run():
            _, _, o, _, ht = chunk_gated_delta_rule_fwd(
                **x, auto_cp=False, normalize_qk=False, output_final_state=True,
                is_inference=False)
            return o, ht

    elif name == "torch":
        return lambda: recurrent(x)

    elif name == "fla_repo":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "private"))
        from ref.chunk import chunk_gated_delta_rule

        slots = torch.zeros(1, device=x["q"].device, dtype=torch.int32)

        def run():
            # The bundled Triton variant updates a [B,H,V,K] pool in place.
            # Both conversions are timed and every call starts from the same h0.
            pool = x["initial_state"].transpose(-1, -2).contiguous()
            o, _, _ = chunk_gated_delta_rule(
                **dict(x, initial_state=pool), initial_state_indices=slots,
                use_qk_l2norm_in_kernel=False)
            return o, pool.transpose(-1, -2).contiguous()

    elif name == "fla_installed":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        def run():
            # Older FLA packages require equal Q/K/V head counts.
            q, k = (x[key].repeat_interleave(4, 2) for key in ("q", "k"))
            return chunk_gated_delta_rule(
                **dict(x, q=q, k=k), output_final_state=True,
                use_qk_l2norm_in_kernel=False)
    else:
        raise ValueError(name)
    return run


def warm_and_measure_memory(run, x, warmup):
    h0 = x["initial_state"].clone()
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    o, ht = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    for y, expected in ((o, x["v"]), (ht, h0)):
        if y.shape != expected.shape or y.dtype != expected.dtype or not y.isfinite().all():
            raise RuntimeError("Invalid output or final state")
    if not torch.equal(h0, x["initial_state"]):
        raise RuntimeError("Dense initial state was modified")
    return peak


def timed_us(run, repeat, start, end):
    start.record()
    for _ in range(repeat):
        run()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeat


def benchmark(length, args):
    runners, stats = {}, {}
    names = ["pla64", "pla128"]
    if not args.quick:
        names.append("torch")
    if args.fla != "none":
        names.append("fla_" + args.fla)
    if args.trace_only:
        names = [args.trace_only]

    inputs = {}
    for name in names:
        dim = 128 if name == "pla128" else 64
        if dim not in inputs:
            torch.manual_seed(args.seed)
            inputs[dim] = make_inputs(length, dim)
        x = inputs[dim]
        runners[name] = run = make_runner(name, x)
        if args.trace_only:
            for _ in range(args.warmup):
                run()
            torch.cuda.synchronize()
            if args.profile_range:
                torch.cuda.cudart().cudaProfilerStart()
            run()
            torch.cuda.synchronize()
            if args.profile_range:
                torch.cuda.cudart().cudaProfilerStop()
            return {"length": length, "trace_only": name}
        sizes = logical_bytes(x)
        peak = warm_and_measure_memory(run, x, 1 if name == "torch" else args.warmup)
        stats[name] = dict(
            dim=dim, H=x["v"].size(2), Hg=x["q"].size(2),
            io_bytes=sizes, logical_bytes=sum(sizes.values()),
            peak_allocated_delta_bytes=peak,
            peak_above_output_and_state_bytes=peak - sizes["output"] - sizes["final_state"],
            repeat=1 if name == "torch" else args.repeat, us=[],
        )

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    for i in range(args.pairs):
        for name in (names if i % 2 == 0 else reversed(names)):
            result = stats[name]
            result["us"].append(timed_us(runners[name], result["repeat"], start, end))

    for result in stats.values():
        result["median_us"] = statistics.median(result["us"])
        result["effective_GB_s"] = result["logical_bytes"] / (1000 * result["median_us"])
        result["speedup_of_pla64_by_pair"] = [
            ref / new for ref, new in zip(result["us"], stats["pla64"]["us"])
        ]
    ratio = stats["pla64"]["effective_GB_s"] / stats["pla128"]["effective_GB_s"]
    if "torch" in runners:
        # Outside the timed loop, verify the reference adapter and native op
        # consume the same state layout, scale, and grouped-head order.
        reference = runners["torch"]()
        for name in names:
            if name in ("torch", "pla128"):
                continue
            actual = runners[name]()
            errors = {}
            for key, y, ref in zip(("output", "state"), actual, reference):
                diff = y.float() - ref.float()
                errors[key] = dict(max_abs=diff.abs().max().item(),
                                   rel_l2=(diff.norm() / ref.float().norm().clamp_min(1e-30)).item())
            stats[name]["vs_torch"] = errors
    return dict(length=length, first_order=names, alternating=True,
                effective_GB_s_ratio_64_over_128=ratio, results=stats)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 1696])
    parser.add_argument("--quick", action="store_true", help="Skip per-token PyTorch")
    parser.add_argument("--fla", choices=["none", "repo", "installed"], default="none",
                        help="Time bundled Triton with dense layout conversion, or "
                             "installed FLA with Q/K expansion")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=12, help="Calls per sample except PyTorch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", metavar="FILE")
    parser.add_argument("--profile-range", action="store_true",
                        help="Bracket the measured trace-only invocation with profiler APIs")
    parser.add_argument("--trace-only", choices=["pla64", "pla128", "torch", "fla_repo", "fla_installed"],
                        help="Run warmup then one untimed call for an external profiler")
    args = parser.parse_args()
    if min(args.lengths) < 1 or args.warmup < 0 or args.pairs < 1 or args.repeat < 1:
        parser.error("Lengths, pairs and repeat must be positive. Warmup must be nonnegative.")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(args=vars(args), device=torch.cuda.get_device_name(),
                  torch=torch.__version__, env={k: v for k, v in os.environ.items()
                  if k.startswith(("PLA_FLASHQLA_", "PLA_FOLDED_"))}, cases=[])
    for length in args.lengths:
        result = benchmark(length, args)
        report["cases"].append(result)
        print(json.dumps(result), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
