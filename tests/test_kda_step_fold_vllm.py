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

"""vLLM-side calls into the shared K64 step-fold kernel (TC02 only).

Reuses the FP64 oracle and case builder from test_kda_step_fold. The vLLM
commit is publish-only (conv rollback belongs to the vLLM commit context), so
the deferred H fold is exercised through materialize.
"""
import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
# Only the tests dir, never the repo root: the source pla/ would shadow the
# installed package (same rule as test_kda_mtp_sglang.py).
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import unittest  # noqa: E402

import torch  # noqa: E402

from test_kda_step_fold import (  # noqa: E402
    _STATE_DTYPES, _case, _check_bypass, _check_commit_aliases, _check_padding_commit,
    _close, _reference,
)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
    "TC02 required",
)
class TestKdaStepFoldVllm(unittest.TestCase):
    def test_matches_sglang_and_oracle(self):
        for dtype in _STATE_DTYPES:
            with self.subTest(dtype=dtype):
                self._matches_sglang_and_oracle(dtype)

    def _matches_sglang_and_oracle(self, dtype):
        from pla.decode import kda_replayssm_vllm as vllm
        try:
            from pla.decode import kda_replayssm_sglang as sglang
        except ImportError:
            sglang = None
        for t in (2, 4, 8):
            for sliding, norm in ((False, False), (True, True)):
                with self.subTest(t=t, sliding=sliding, norm=norm):
                    state, args, conv, win = _case(t, sliding, norm, dtype=dtype)
                    x = args[0]
                    slots, record = x["ssm_state_indices"], x["record_indices"]
                    golden = state["recurrent_state"].cpu().double()
                    saved_conv = conv.cpu().double()
                    ref, hs, ws, d, k, g = _reference(
                        x, golden[0, slots.cpu()], saved_conv[0, record.cpu()], t)
                    out = vllm.kda_step_fold_verify(**x)
                    _close(out.view_as(ref), ref)
                    for key, expected in (("d_cache", d), ("k_cache", k), ("g_cache", g)):
                        _close(x[key][record, :, :t], expected, .001)
                    # Compare the shared kernel when both namespaces are built.
                    if sglang is not None:
                        _, args2, _, _ = _case(t, sliding, norm, dtype=dtype)
                        out2 = sglang.kda_step_fold_verify(**args2[0])
                        self.assertTrue(torch.equal(out, out2))

    def test_bypass_preserves_buffers(self):
        _check_bypass("pla.decode.kda_replayssm_vllm")

    def test_commit_skips_unverified_rows(self):
        from pla.decode import kda_replayssm_vllm as vllm
        _check_padding_commit(vllm, rollback=False)

    def test_commit_rejects_pending_aliases(self):
        from pla.decode import kda_replayssm_vllm as vllm
        _check_commit_aliases(self, vllm, rollback=False)

    def test_deferred_commit_and_materialize(self):
        for dtype in _STATE_DTYPES:
            with self.subTest(dtype=dtype):
                self._deferred_commit_and_materialize(dtype)

    def _deferred_commit_and_materialize(self, dtype):
        from pla.decode import kda_replayssm_vllm as vllm
        t = 4
        # Single layer so verify covers exactly the records that commit publishes
        # a pending length for; an unverified layer would fold NaN records and
        # break the torch.equal idempotency check (NaN != NaN).
        state, args, conv, win = _case(t, sliding=True, norm=True, layers=1, dtype=dtype)
        x = args[0]
        slots, record = x["ssm_state_indices"], x["record_indices"]
        golden = state["recurrent_state"].cpu().double()
        saved_conv = conv.cpu().double()
        ref, hs, ws, d, k, g = _reference(
            x, golden[0, slots.cpu()], saved_conv[0, record.cpu()], t)
        indices = torch.empty_like(record)
        vllm.kda_step_fold_verify(**x, commit_indices=indices)
        a = torch.tensor([0, 1, t - 1, t], dtype=torch.int32)
        vllm.kda_step_fold_commit(
            pending_lens=state["pending_lens"], commit_indices=indices,
            accept_lens=a.cuda(), spec_len=t)
        vllm.kda_step_fold_materialize(
            **state, state_batch_indices=slots, commit_indices=indices)
        row = torch.arange(slots.numel())
        step = (a.long() - 1).clamp_min(0)
        active = a > 0
        expected = golden[0, slots.cpu()].clone()
        expected[active] = hs[row, step][active]
        _close(state["recurrent_state"][0, slots], expected,
               1.e-5 if dtype == torch.float32 else .002)
        self.assertFalse(state["pending_lens"].count_nonzero())
        # materialize consumes pending lengths and is idempotent.
        snapshot = state["recurrent_state"].clone()
        vllm.kda_step_fold_materialize(
            **state, state_batch_indices=slots, commit_indices=indices)
        self.assertTrue(torch.equal(snapshot, state["recurrent_state"]))
        self.assertFalse(state["pending_lens"].count_nonzero())


if __name__ == "__main__":
    unittest.main()
