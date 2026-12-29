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

"""Run from the built PLA checkout root for short-chain checks and eager CUDA Event timing."""
from pathlib import Path
import json
import os
from statistics import median
import sys

import torch

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "scripts/decode")]
from test_kda_chain64_vllm import _make_case, forward
from bench_kda_chain64_vllm import _build_pools, _set_impl


def one(h, q, sanity):
    b = 7
    lengths = [q, 1, 0, q, max(q - 1, 1), (q + 1) // 2, q]
    os.environ["PLA_SANITY_CHECK"] = str(sanity)
    p = _make_case(b, q, H=h, lengths=lengths, seed=185000 + h * 100 + q)
    # Leave intentionally invalid metadata in a zero-length request.
    p["initial_state_indices"][2].fill_(999999)
    if q % 2:
        p["cache_steps_or_num_accept"][2] = 999999
    else:
        p["cache_steps_or_num_accept"] = None
    s = p["initial_state_source"]
    raw = s.as_strided((len(s), s.stride(0)), (s.stride(0), 1))
    before = raw.clone()
    _set_impl("fast")
    out = forward(**p)
    expected = raw.clone()
    raw.copy_(before)
    _set_impl("warp")
    actual = forward(**p)
    assert torch.isfinite(actual).all() and torch.isfinite(raw).all()
    assert torch.equal(out.view(torch.int16), actual.view(torch.int16)), (h, q, sanity, "out")
    assert torch.equal(expected.view(torch.int32), raw.view(torch.int32)), (h, q, sanity, "state")
    assert torch.equal(raw[:, -256:], before[:, -256:])


def eager():
    os.environ["PLA_SANITY_CHECK"] = "0"
    pools = _build_pools(96, 8, 64, 8, 1024, False, False, "rand", 10122)
    snapshots = [p["initial_state_source"].clone() for p in pools]
    samples = {"fast": [], "warp": []}
    for i in range(14):
        for name in list(samples)[::1 if i % 2 == 0 else -1]:
            _set_impl(name)
            for p, src in zip(pools, snapshots):
                p["initial_state_source"].copy_(src)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for p in pools:
                forward(**p)
            end.record()
            end.synchronize()
            if i >= 2:
                samples[name].append(start.elapsed_time(end) / len(pools))
    print(json.dumps(dict(mode="eager", B=96, Q=8, H=64, ms=samples,
                          median_ms={k: median(v) for k, v in samples.items()})))


if __name__ == "__main__":
    with torch.inference_mode():
        for h in (8, 32, 64):
            for q in range(1, 17):
                for sanity in (0, 1):
                    one(h, q, sanity)
        print(json.dumps({"vllm_bitwise_passed": 96}), flush=True)
        eager()
