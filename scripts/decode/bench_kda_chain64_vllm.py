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

"""Standalone benchmark: kda_chain64 vs vLLM DK64 fast verify on pla.decode.

Both variants run through the public Python entry point
`pla.decode.fused_sigmoid_gating_delta_rule_forward_k_last`; only
`PLA_KDA_CHAIN64_VLLM_IMPL` (`chain64` vs `warp` by default, or `fast` via
`--impl`) is toggled. For CUDA Graph mode, one graph is captured per
implementation because dispatch happens at capture time.

Examples:
  python scripts/decode/bench_kda_chain64_vllm.py --steps 8
  python scripts/decode/bench_kda_chain64_vllm.py --steps 4,8,16 --impl fast --modes graph --json bench.json
"""

import argparse
import json
import math
import os
import statistics
import time

import torch

from pla.decode import fused_sigmoid_gating_delta_rule_forward_k_last as forward

FAST_ENV = "PLA_KDA_CHAIN64_VLLM_IMPL"


def _set_impl(name):
    os.environ[FAST_ENV] = name


def _build_pools(B, steps, heads, n_pools, pool_slots, dense, ragged, accepted_mode, seed):
    torch.manual_seed(seed)
    dev = "cuda"
    K, V = 64, 128
    rng = torch.Generator(device=dev).manual_seed(seed + 1)
    pools = []
    for _ in range(n_pools):
        if ragged:
            lengths = torch.randint(1, steps + 1, (B,), generator=rng, device=dev, dtype=torch.int64).tolist()
        else:
            lengths = [steps] * B
        total = max(sum(lengths), 1)
        pool_rows = max(pool_slots, B * steps + 64) + 64
        # Pool stride stays 16B-aligned (multiple of 4 floats) via a 256-float tail gap.
        pitch_floats = heads * V * K + 256
        pool = torch.randn(pool_rows, pitch_floats, device=dev, dtype=torch.float32) * 0.1
        state = pool[:, :heads * V * K].view(pool_rows, heads, V, K)

        if dense:
            q = torch.randn(1, total, heads, K, device=dev, dtype=torch.bfloat16)
            k = torch.randn(1, total, heads, K, device=dev, dtype=torch.bfloat16)
            v = torch.randn(1, total, heads, V, device=dev, dtype=torch.bfloat16)
            a = torch.randn(1, total, heads, K, device=dev, dtype=torch.bfloat16)
        else:
            mixed = torch.randn(total, heads * 256, device=dev, dtype=torch.bfloat16)
            q = mixed[:, 0:heads * K].view(1, total, heads, K)
            k = mixed[:, heads * K:2 * heads * K].view(1, total, heads, K)
            v = mixed[:, 2 * heads * K:2 * heads * K + heads * V].view(1, total, heads, V)
            a = torch.randn(1, total, heads, K, device=dev, dtype=torch.bfloat16)
        b = torch.randn(total, heads, device=dev, dtype=torch.bfloat16)

        perm = torch.randperm(pool_rows - 1, generator=rng, device=dev, dtype=torch.int32) + 1
        need = B * steps
        slots = perm[:need].reshape(B, steps).clone()
        cu = torch.tensor([0] + list(lengths), device=dev, dtype=torch.int32).cumsum(0).to(torch.int32)
        if accepted_mode == "full":
            acc = torch.full((B,), steps, device=dev, dtype=torch.int32)
        else:
            seqlen_tensor = (cu[1:] - cu[:-1]).clamp(min=1, max=steps)
            acc = (torch.rand(B, generator=rng, device=dev) * seqlen_tensor.float()).floor().to(torch.int32) + 1
            acc = torch.minimum(acc, seqlen_tensor).to(torch.int32).clamp(min=1)

        pools.append(dict(
            A_log=torch.randn(heads, device=dev, dtype=torch.float32),
            a=a, dt_bias=(torch.randn(heads, K, device=dev, dtype=torch.float32) - 1.0),
            softplus_beta=1.0, softplus_threshold=20.0,
            q=q, k=k, v=v, b=b,
            initial_state_source=state,
            initial_state_indices=slots,
            scale=K ** -0.5,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            is_kda=True,
            disable_state_update=True,
            intermediate_states_buffer=None,
            intermediate_state_indices=None,
            cache_steps_or_num_accept=acc,
            retrieve_parent_token=None,
            lower_bound=-5.0,
            is_sglang=False,
            out=None,
        ))
    return pools


def storage(p):
    # _build_pools allocates all rows including the last 256-float gap.
    s = p["initial_state_source"]
    return s.as_strided((len(s), s.stride(0)), (s.stride(0), 1))


def duplicate(p):
    s = p["initial_state_source"]
    new = storage(p).clone().as_strided(s.shape, s.stride())
    return dict(p, initial_state_source=new, out=torch.full_like(
        p["v"], float("nan"), memory_format=torch.contiguous_format))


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


def _check_pool(original, impl="warp"):
    # Keep both temporary pools and outputs local to the preflight check.
    width = original["initial_state_source"][0].numel()
    results = []
    for name in ("chain64", impl):
        _set_impl(name)
        p = duplicate(original)
        out = forward(**p)
        if not torch.equal(storage(p)[:, width:], storage(original)[:, width:]):
            raise AssertionError(f"{name} overwrote state padding")
        results.append((out, p["initial_state_source"]))
    (out_c, pool_c), (out_f, pool_f) = results
    return (compare(out_f, out_c, output=True)["max_abs"],
            compare(pool_f, pool_c, output=False)["max_abs"])


def _reset_state(pools, snapshots):
    for p, snap in zip(pools, snapshots):
        p["initial_state_source"].copy_(snap)


def _time_eager(pools, calls_per_iter):
    stream = torch.cuda.current_stream()
    for _ in range(2):
        for args in pools:
            forward(**args)
    torch.cuda.synchronize()
    samples = []
    for _ in range(calls_per_iter):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(stream)
        for args in pools:
            forward(**args)
        ev1.record(stream)
        ev1.synchronize()
        samples.append(ev0.elapsed_time(ev1) / len(pools))
    return samples


def _time_graph(pools, loops):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(loops):
            for args in pools:
                forward(**args)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    n_calls = loops * len(pools)
    samples = []
    for _ in range(8):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g.replay()
        ev1.record()
        ev1.synchronize()
        samples.append(ev0.elapsed_time(ev1) / n_calls)
    del g
    return samples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="8", help="comma-separated max draft chain lengths (1..16 for fast path)")
    ap.add_argument("--batches", default="1,2,4,8,16,24,32,48,64,80,96,128")
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--pools", type=int, default=8, help="independent state pools cycled per pass")
    ap.add_argument("--pool-slots", type=int, default=0, help="0 = max(B*steps+256, 1024)")
    ap.add_argument("--modes", default="graph,eager", help="comma-separated: graph,eager")
    ap.add_argument("--graph-loops", type=int, default=8, help="pools * loops kernel launches per graph replay")
    ap.add_argument("--eager-samples", type=int, default=10)
    ap.add_argument("--dense", action="store_true", help="use contiguous inputs instead of packed views")
    ap.add_argument("--ragged", action="store_true", help="random per-request lengths in [1, steps]")
    ap.add_argument("--accepted", choices=["rand", "full"], default="rand")
    ap.add_argument("--impl", choices=["warp", "fast"], default="warp",
                    help="fast verify schedule to benchmark against chain64")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--json", default="", help="optional output JSON path")
    args_cli = ap.parse_args()

    try:
        steps_list = [int(x) for x in args_cli.steps.split(",")]
        batches = [int(x) for x in args_cli.batches.split(",")]
    except ValueError:
        ap.error("--steps and --batches require comma-separated integers")
    if not all(1 <= t <= 16 for t in steps_list):
        ap.error("--steps must be in 1..16 for fast verify")
    if not all(1 <= b <= 32767 for b in batches) or not 1 <= args_cli.heads <= 65535:
        ap.error("fast verify requires batches in 1..32767 and heads in 1..65535")
    if args_cli.pools < 1:
        ap.error("--pools must be positive")
    modes = [m.strip() for m in args_cli.modes.split(",") if m.strip()]
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise SystemExit("benchmark requires a TC02 (compute capability 8.9) device")

    results = []
    header = (f"{'steps':>5} {'B':>4} {'mode':>5} {'chain64(ms)':>12} {args_cli.impl + '(ms)':>10} "
              f"{'speedup':>8} {'d_out':>9} {'d_state':>9}")
    print(f"# device: {torch.cuda.get_device_name(0)}, impl={args_cli.impl}, pools={args_cli.pools}, "
          f"dense={args_cli.dense}, ragged={args_cli.ragged}, accepted={args_cli.accepted}")
    print(header)

    for steps in steps_list:
        for B in batches:
            pool_slots = args_cli.pool_slots or max(B * steps + 256, 1024)
            pools = _build_pools(B, steps, args_cli.heads, args_cli.pools, pool_slots,
                                 args_cli.dense, args_cli.ragged, args_cli.accepted,
                                 args_cli.seed + steps * 1000 + B)
            d_out, d_state = _check_pool(pools[0], args_cli.impl)
            snapshots = [p["initial_state_source"].clone() for p in pools]

            row = dict(steps=steps, batch=B, d_out=d_out, d_state=d_state, modes={})
            for mode in modes:
                _set_impl("chain64")
                _reset_state(pools, snapshots)
                if mode == "graph":
                    base_ms = _time_graph(pools, args_cli.graph_loops)
                else:
                    base_ms = _time_eager(pools, args_cli.eager_samples)
                base_med = statistics.median(base_ms)
                base_min = min(base_ms)

                _set_impl(args_cli.impl)
                _reset_state(pools, snapshots)
                if mode == "graph":
                    fast_ms = _time_graph(pools, args_cli.graph_loops)
                else:
                    fast_ms = _time_eager(pools, args_cli.eager_samples)
                fast_med = statistics.median(fast_ms)
                fast_min = min(fast_ms)

                entry = dict(base_ms=base_med, fast_ms=fast_med, speedup=base_med / fast_med,
                             base_min_ms=base_min, fast_min_ms=fast_min)
                row["modes"][mode] = entry
                print(f"{steps:>5} {B:>4} {mode:>5} {base_med:>12.4f} {fast_med:>10.4f} "
                      f"{entry['speedup']:>7.2f}x {d_out:>9.2e} {d_state:>9.2e}", flush=True)
            results.append(row)
            del pools, snapshots
            torch.cuda.empty_cache()

    summary = {}
    for mode in modes:
        sp = [r["modes"][mode]["speedup"] for r in results]
        summary[mode] = dict(
            min_speedup=min(sp), max_speedup=max(sp),
            geomean_speedup=math.exp(sum(math.log(x) for x in sp) / len(sp)),
            median_speedup=statistics.median(sp),
        )
        print(f"# {mode} summary: min={min(sp):.3f}x median={summary[mode]['median_speedup']:.3f}x "
              f"geomean={summary[mode]['geomean_speedup']:.3f}x max={max(sp):.3f}x")

    if args_cli.json:
        payload = dict(
            device=torch.cuda.get_device_name(0),
            torch_version=torch.__version__,
            timestamp=time.time(),
            config=vars(args_cli),
            summary=summary,
            results=results,
        )
        with open(args_cli.json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"# wrote {args_cli.json}")


if __name__ == "__main__":
    main()
