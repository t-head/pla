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

"""Run from each built PLA checkout root, first original then patched, on the same card."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

import torch

# The probe may live in a different checkout from the build under test.
ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/decode")]
from pla.decode import _C
from bench_kda_chain64_vllm import _build_pools, forward


def digest(t):
    h = hashlib.sha256()
    for chunk in t.view(torch.uint8).split(32):
        h.update(memoryview(chunk.cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


def run(batch, steps, ragged, count):
    pools = _build_pools(batch, steps, 64, count, max(batch * steps + 256, 1024),
                         False, ragged, "rand", 2026 + 1000 * steps + batch)
    def state(p):
        s = p["initial_state_source"]
        return s.as_strided((len(s), s.stride(0)), (s.stride(0), 1))

    original = state(pools[0]).clone()
    def pair():
        return [digest(outputs[0]), digest(state(pools[0]))]

    outputs = [forward(**pools[0])]
    first = pair()
    state(pools[0]).copy_(original)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            outputs = [forward(**p) for p in pools]
    for _ in range(4):
        graph.replay()
    times = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(12):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / (8 * count))
    return dict(B=batch, Q=steps, ragged=ragged, pools=count, first=first, last=pair(),
                ms=times, median_ms=statistics.median(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("impl", choices=["fast", "warp"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    os.environ["PLA_KDA_CHAIN64_VLLM_IMPL"] = args.impl
    ext = Path(_C.__file__).resolve()
    assert ext.is_relative_to(ROOT), ext
    data = dict(impl=args.impl, extension=str(ext), sha256=hashlib.sha256(ext.read_bytes()).hexdigest(),
                device=str(torch.cuda.get_device_properties(0)), cases=[])
    ref = json.loads(args.reference.read_text()) if args.reference else None
    for config in [(8, 16, False, 2), (96, 4, False, 2), (96, 8, False, 8),
                   (96, 8, True, 2), (96, 16, False, 2)]:
        item = run(*config)
        if ref:
            old = ref["cases"][len(data["cases"])]
            for key in ("B", "Q", "ragged", "pools", "first", "last"):
                if item[key] != old[key]:
                    raise AssertionError((config, key, item[key], old[key]))
            item["speedup"] = old["median_ms"] / item["median_ms"]
        data["cases"].append(item)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
        print(config, item["median_ms"], item.get("speedup"), flush=True)
