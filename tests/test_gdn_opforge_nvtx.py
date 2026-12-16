# SPDX-License-Identifier: Apache-2.0
"""Exercise the Python launch boundary without loading the PPU extension."""

import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import torch


def load_wrapper():
    path = (
        Path(__file__).resolve().parents[1]
        / "pla/decode/gdn_replayssm_sglang/__init__.py"
    )
    spec = importlib.util.spec_from_file_location(
        "pla.decode.gdn_replayssm_sglang", path
    )
    module = importlib.util.module_from_spec(spec)
    with (
        patch.dict(sys.modules, {"pla.decode.gdn_replayssm._C": Mock()}),
        patch("torch.cuda.is_available", return_value=False),
    ):
        spec.loader.exec_module(module)
    return module


class TestReplayRanges(unittest.TestCase):
    def setUp(self):
        self.api = load_wrapper()
        self.api._INSTRUMENT = True
        self.events = []

        @contextmanager
        def record(label):
            self.events.append(label)
            try:
                yield
            finally:
                self.events.append("pop")

        marker = patch("torch.cuda.nvtx.range", record)
        marker.start()
        self.addCleanup(marker.stop)
        self.state = torch.empty(3, 7, 4, 32, 64)
        self.ring = torch.empty(3, 7, 4, 16, 32, dtype=torch.bfloat16)
        self.api._verify.side_effect = lambda *_: self.events.append("launch")

    def verify(self, mode="verify"):
        q = torch.empty(8, 2, 64, dtype=torch.bfloat16)
        self.api.gdn_replayssm_spec_decode(
            q,
            q,
            q,
            q,
            q,
            q,
            q,
            self.state[0],
            *([q] * 7),
            torch.arange(3),
            q,
            q,
            q,
            q,
            q,
            16,
            4,
            launch_mode=mode,
        )

    def test_verify(self):
        self.verify()
        self.assertEqual(
            self.events,
            [
                "[GDN]:[D][2]gdn_attn:seqlen_q:4,head_dim_qk:64,head_dim_v:32,"
                "num_heads_qk:2,num_heads_v:4,hidden_act:silu,conv_kdim:4,"
                "batch_size:2,dtype:bf16,ssm_dtype:fp32,replayssm_mode:verify_commit,"
                "replayssm_cache_len:16.",
                "launch",
                "pop",
            ],
        )

    def test_disabled(self):
        self.api._INSTRUMENT = False
        self.verify()
        self.assertEqual(self.events, ["launch"])

    def test_flush_is_not_a_verify_case(self):
        self.verify("flush")
        self.assertEqual(self.events, ["[GDN_FLUSH] batch_size:2", "launch", "pop"])

    def test_commit_closes_on_error(self):
        self.api._commit.side_effect = RuntimeError("launch failed")
        rows = torch.arange(2)
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            self.api.commit_gdn_replayssm_circular(
                checkpoint_state=self.state,
                d_cache=self.ring,
                k_cache=self.ring,
                g_cache=self.ring,
                d_residual_cache=None,
                k_residual_cache=None,
                state_batch_indices=rows,
                replay_indices=rows,
                write_pos=rows,
                cache_base=rows,
                is_flush=rows,
                accept_lens=rows,
            )
        self.assertEqual(
            self.events,
            [
                "[GDN_COMMIT] batch_size:2,num_layers:3,dtype:bf16,ssm_dtype:fp32,"
                "replayssm_cache_len:16",
                "pop",
            ],
        )


if __name__ == "__main__":
    unittest.main()
