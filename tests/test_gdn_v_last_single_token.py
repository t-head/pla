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

"""Single-token v-last GDN on Qwen3.5-Max TP2, with a CPU FP32 reference."""
import sys
import unittest
from pathlib import Path


def _check(seed, beta, threshold, scale, slot=1, length=1):
    import torch
    from pla.decode.gdn.v_last import fused_sigmoid_gating_delta_rule_forward

    rng = torch.Generator().manual_seed(seed)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, generator=rng)

    q, k = rand(1, 1, 8, 128), rand(1, 1, 8, 128)
    v, a, b = rand(1, 1, 32, 128), rand(1, 32), rand(1, 32)
    log_a = rand(32, dtype=torch.float32)
    dt = rand(32)
    initial = rand(2, 32, 128, 128, dtype=torch.float32)
    state, out = initial.cuda(), torch.full_like(v, 17, device="cuda")
    indices = torch.tensor([slot], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, length], dtype=torch.int32, device="cuda")
    fused_sigmoid_gating_delta_rule_forward(
        log_a.cuda(), a.cuda(), dt.cuda(), beta, threshold, q.cuda(), k.cuda(),
        v.cuda(), b.cuda(), state, out, indices, cu, scale, 1, 1, 8, 32,
        128, 128, True, True, True)
    state, out = state.cpu(), out.cpu()
    if length == 0 or slot < 0:
        torch.testing.assert_close(state, initial, atol=0, rtol=0)
        torch.testing.assert_close(out, torch.full_like(v, 17), atol=0, rtol=0)
        return

    def normalize(x):
        x = x[0, 0].float()
        x = x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        return x.repeat_interleave(4, dim=0).unsqueeze(-1)

    key, query = normalize(k), normalize(q) * scale
    gate = torch.nn.functional.softplus(a[0].float() + dt.float(), beta, threshold)
    decayed = initial[slot] * (-log_a.exp() * gate).exp()[:, None, None]
    residual = v[0, 0].float() - (decayed * key).sum(1)
    updated = decayed + key * (b[0].float().sigmoid()[:, None] * residual)[:, None, :]
    expected = (updated * query).sum(1)
    torch.testing.assert_close(state[1 - slot], initial[1 - slot], atol=0, rtol=0)
    torch.testing.assert_close(state[slot], updated, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(out[0, 0].float(), expected, atol=1e-3, rtol=1e-2)


class TestGdnVLastSingleToken(unittest.TestCase):
    def test_single_token(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires a PPU")
        for args in [(0, 1., 20., 128**-0.5), (1, 1., 20., 128**-0.5, 0),
                     (7, 2., 2., 0.5), (42, 0.5, 1., 0.125),
                     (0, 1., 20., 128**-0.5, -1), (0, 1., 20., 128**-0.5, 1, 0)]:
            with self.subTest(args=args):
                _check(*args)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    unittest.main()
