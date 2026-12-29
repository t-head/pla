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

"""M890P DK64 linear verify. Compare #185 chain64 to the scratch specialization.

Run with the candidate pla.decode installed. The default entry is the SAIL
recurrent adapter. Use --entry dispatcher for KDAKernelDispatcher.target_verify
or --entry pla for direct calls. Timings cover CUDA Graph replay with reused buffers.
"""

import argparse
import json
import os
from statistics import median

import torch

ENV = "PLA_KDA_CHAIN64_SGLANG_IMPL"
NAMES = {"chain64": "kda_chain64_kernel", "fast": "kda_chain64_verify_kernel"}
SENTINEL = -1234.0


def probe(opts, forward, batch, heads, smoke=False):
    steps = opts.steps
    lengths = [steps] * batch
    if smoke:
        lengths = [steps, 1, 0, 1, 1]
    elif opts.ragged:
        lengths = torch.randint(1, steps + 1, (batch,)).tolist()
    tokens = sum(lengths)
    dev = "cuda"
    ids = torch.arange(batch, dtype=torch.int32, device=dev)
    scratch_ids = torch.arange(batch + opts.extra_indices, dtype=torch.int32, device=dev)
    cu = torch.tensor([0, *lengths], device=dev).cumsum(0, dtype=torch.int32)
    if smoke:
        ids[3] = -1
        scratch_ids[4] = -1
    else:
        scratch_ids[:batch].copy_(ids.flip(0))
    state = torch.randn(batch + 1, heads, 128, 64, device=dev) * 0.1
    original = state.clone()
    mixed = torch.randn(tokens, heads * 256, device=dev, dtype=torch.bfloat16)
    q, k, v = [x.view(1, tokens, heads, -1)
               for x in mixed.split([heads * 64, heads * 64, heads * 128], -1)]
    args = dict(
        A_log=torch.randn(heads, device=dev) * 0.5,
        dt_bias=torch.randn(heads * 64, device=dev) - 1,
        a=torch.randn(tokens, heads * 64, device=dev, dtype=q.dtype),
        b=torch.randn(tokens, heads, device=dev, dtype=q.dtype),
        softplus_beta=1.0, softplus_threshold=20.0, lower_bound=-5.0,
        q=q, k=k, v=v, initial_state_source=state, initial_state_indices=ids,
        use_qk_l2norm_in_kernel=True, scale=0.125, cu_seqlens=cu, is_kda=True,
        disable_state_update=True, intermediate_state_indices=scratch_ids,
        retrieve_parent_token=None,
    )
    if opts.entry == "pla":
        args.update(cache_steps_or_num_accept=steps, is_sglang=True)
    elif opts.entry == "dispatcher":
        for key in ("softplus_beta", "softplus_threshold", "scale", "is_kda",
                    "disable_state_update", "use_qk_l2norm_in_kernel"):
            del args[key]
        args.update(cache_steps=steps, ssm_states=args.pop("initial_state_source"),
                    cache_indices=args.pop("initial_state_indices"),
                    query_start_loc=args.pop("cu_seqlens"))
    else:
        args.update(cache_steps=steps, cache_ring=False)

    graphs, snapshots, outputs = {}, {}, {}
    for mode, name in NAMES.items():
        os.environ[ENV] = mode
        # Allocate more steps than runtime T in the smoke case (adaptive drafts).
        buf = torch.full((batch + 1, steps + int(smoke and opts.entry == "pla"), heads, 128, 64), SENTINEL, device=dev)
        snapshots[mode] = buf
        args["intermediate_states_buffer"] = buf
        for _ in range(3):
            forward(**args)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            forward(**args)
            torch.cuda.synchronize()
        actual = [e.name for e in prof.events() if "chain64" in e.name
                  and e.device_type == torch.autograd.DeviceType.CUDA]
        if len(actual) != 1 or name not in actual[0]:
            raise RuntimeError(f"Expected {name}, got {actual}")
        graph = graphs[mode] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(opts.loops):
                outputs[mode] = forward(**args)
        assert torch.equal(state, original), f"{mode} changed committed state"

    def check_replay():
        for mode, graph in graphs.items():
            snapshots[mode].fill_(SENTINEL)
            outputs[mode].fill_(float("nan"))
            graph.replay()
            assert torch.equal(state, original), f"{mode} changed committed state on replay"
        torch.testing.assert_close(outputs["fast"].float(), outputs["chain64"].float(),
                                   rtol=2e-2, atol=2e-4)
        # Compare every element of both pools, including inactive rows and tails.
        # Small chunks bound temporary memory for B=96, H=64, T=16.
        for ref, got in zip(*(buf.flatten().split(1 << 23) for buf in snapshots.values())):
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=2e-6)
        if smoke:
            used = torch.zeros(snapshots["fast"].shape[:2], device=dev, dtype=torch.bool)
            for i, (src, dst, n) in enumerate(zip(ids.tolist(), scratch_ids.tolist(), lengths)):
                if src >= 0 and dst >= 0:
                    used[dst, :n] = True
                if src < 0:
                    assert not outputs["fast"][0, sum(lengths[:i]):sum(lengths[:i+1])].any()
            changed = (snapshots["fast"] != SENTINEL).flatten(2)
            assert torch.equal(changed.all(-1), used) and torch.equal(changed.any(-1), used)

    check_replay()
    if smoke:
        ids[:2].copy_(ids[:2].flip(0))
        scratch_ids[:2].copy_(scratch_ids[:2].flip(0))
        lengths[1], lengths[2] = 0, 1
        cu[2] = steps
        check_replay()
        print(json.dumps({"smoke": "passed", "kernels": NAMES}), flush=True)
        return

    samples = {mode: [] for mode in graphs}
    for i in range(opts.rounds + 2):
        for mode in list(graphs)[::(-1 if i % 2 else 1)]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[mode].replay()
            end.record()
            end.synchronize()
            if i >= 2:
                samples[mode].append(start.elapsed_time(end) * 1000 / opts.loops)
    times = {mode: median(vals) for mode, vals in samples.items()}
    print(json.dumps(dict(B=batch, H=heads, T=steps, tokens=tokens, median_us=times,
                          speedup=times["chain64"] / times["fast"], samples_us=samples)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", choices=("sglang", "dispatcher", "pla"), default="sglang")
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 96])
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--steps", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--extra-indices", type=int, default=0, help="emulate a longer SAIL scratch index pool")
    parser.add_argument("--ragged", action="store_true")
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=9)
    opts = parser.parse_args()
    if min(opts.heads, *opts.batches, opts.loops, opts.rounds) < 1 or opts.extra_indices < 0:
        parser.error("invalid shape, index padding or iteration count")
    os.environ["SGLANG_SAIL_PLA_CUDA"] = "1"
    os.environ["SGLANG_OPT_FUSED_KDA_VERIFY"] = "0"
    import pla.decode._C as ext
    if opts.entry == "sglang":
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update as forward,
        )
    elif opts.entry == "dispatcher":
        from sglang.srt.layers.attention.linear.kda_backend import (
            KDAKernelDispatcher, LinearAttnKernelBackend,
        )
        forward = KDAKernelDispatcher(*([LinearAttnKernelBackend.TRITON] * 3)).target_verify
    else:
        from pla.decode import fused_sigmoid_gating_delta_rule_forward_k_last as forward
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          extension=ext.__file__, args=vars(opts))), flush=True)
    torch.manual_seed(185)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        probe(opts, forward, 5, 8, smoke=True)
        for batch in opts.batches:
            probe(opts, forward, batch, opts.heads)


if __name__ == "__main__":
    main()
