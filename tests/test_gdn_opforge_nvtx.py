# SPDX-License-Identifier: Apache-2.0
"""Exercise the Python launch boundary without loading the PPU extension."""

import importlib.util
import sys
import unittest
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
    metadata_spec = importlib.util.spec_from_file_location(
        "pla.gdn_nvtx", path.parents[2] / "gdn_nvtx.py"
    )
    metadata = importlib.util.module_from_spec(metadata_spec)
    metadata_spec.loader.exec_module(metadata)
    native = Mock()
    with (
        patch.dict(
            sys.modules,
            {"pla.decode.gdn_replayssm._C": native, "pla.gdn_nvtx": metadata},
        ),
        patch("torch.cuda.is_available", return_value=False),
    ):
        spec.loader.exec_module(module)
    return module, metadata, native


class TestReplayRanges(unittest.TestCase):
    def setUp(self):
        self.api, self.metadata, native = load_wrapper()
        self.api._INSTRUMENT = True
        self.events = []

        native._profile_push.side_effect = self.events.append
        native._profile_pop.side_effect = lambda: self.events.append("pop")
        modules = patch.dict(sys.modules, {"pla.decode.gdn_replayssm._C": native})
        modules.start()
        self.addCleanup(modules.stop)
        self.state = torch.empty(3, 7, 4, 32, 64)
        self.ring = torch.empty(3, 7, 4, 16, 32, dtype=torch.bfloat16)
        self.api._verify.side_effect = lambda *_: self.events.append("launch")

    def verify(self, mode="verify", offsets=(0, 4, 8), rows=None, window=4):
        q = torch.empty(offsets[-1] if rows is None else rows, 2, 64, dtype=torch.bfloat16)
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
            torch.tensor(offsets) if offsets is not None else None,
            q,
            q,
            q,
            q,
            q,
            16,
            window,
            launch_mode=mode,
        )

    def test_single_token_without_query_starts_skips_range(self):
        self.verify(offsets=None, rows=2, window=1)
        with self.metadata.gdn_metadata("replayssm", "silu", 4, (0, 1, 2)):
            self.verify(offsets=None, rows=2, window=1)
        self.assertEqual(self.events, ["launch", "launch"])
        for call in self.api._verify.call_args_list:
            self.assertIsNone(call.args[15])

    def test_ragged_and_combined_calls_are_not_fixed_verify(self):
        with self.metadata.gdn_metadata("replayssm", "silu", 4, (0, 4, 8)):
            self.verify(offsets=(0, 4, 4, 6))
            self.verify("both")
        self.assertEqual(self.events, ["launch", "launch"])

    def test_padded_verify_requires_exact_host_offsets(self):
        ragged = (0, 4, 4, 6)
        for host in (None, ragged, [0, 4, 8, 10], torch.tensor(ragged)):
            with self.metadata.gdn_metadata("replayssm", "silu", 4, host):
                self.verify(offsets=ragged, rows=12)
        self.assertEqual(self.events, ["launch"] * 4)
        with self.metadata.gdn_metadata("replayssm", "silu", 4, range(0, 13, 4)):
            self.verify(offsets=(0, 4, 8, 12), rows=12)
        self.assertIn("[GDN]:[D][3]gdn_attn:seqlen_q:4,", self.events[-3])
        self.assertEqual(self.events[-2:], ["launch", "pop"])

    def test_v_last_metadata_is_scoped_to_the_selected_extension(self):
        for other in (None, Mock()):
            native = Mock()
            native._exchange_gdn_metadata.return_value = ("", [])
            with patch.dict(
                sys.modules,
                {"pla.decode._C": other, "pla.decode.gdn.v_last._C": native},
            ):
                with self.metadata.gdn_metadata(
                    "recurrent", "silu", 3, layout="v_last"
                ):
                    native._exchange_gdn_metadata.assert_called_once_with(
                        "hidden_act:silu,conv_kdim:3", []
                    )
                native._exchange_gdn_metadata.assert_called_with("", [])
                if other is not None:
                    other._exchange_gdn_metadata.assert_not_called()

    def test_missing_context(self):
        self.verify()
        self.assertEqual(self.events, ["launch"])

    def test_native_context_restored(self):
        native = Mock()
        native._exchange_gdn_metadata.return_value = ("outer", [0, 1])
        with patch.dict(sys.modules, {"pla.prefill.flashqla._C": native}):
            with self.assertRaisesRegex(RuntimeError, "launch"):
                with self.metadata.gdn_metadata("flashqla", "silu", 3, [0, 3, 8]):
                    native._exchange_gdn_metadata.assert_called_once_with(
                        "hidden_act:silu,conv_kdim:3", [0, 3, 8]
                    )
                    raise RuntimeError("launch")
            native._exchange_gdn_metadata.assert_called_with("outer", [0, 1])

    def test_verify(self):
        with self.metadata.gdn_metadata("replayssm", "silu", 4, (0, 4, 8)):
            self.verify()
        self.assertIsNone(self.metadata._replay_conv.get())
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

    def test_failed_launch_closes_range(self):
        self.api._verify.side_effect = RuntimeError("launch failed")
        with self.metadata.gdn_metadata("replayssm", "silu", 4, (0, 4, 8)):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                self.verify()
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.events[-1], "pop")

    def test_disabled(self):
        self.api._INSTRUMENT = False
        self.verify()
        self.assertEqual(self.events, ["launch"])

    def test_flush_is_not_a_verify_case(self):
        with self.metadata.gdn_metadata("replayssm", "silu", 4, (0, 4, 8)):
            self.verify("flush")
        self.assertEqual(self.events, ["launch"])

    def test_commit_has_no_standalone_case(self):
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
        self.assertEqual(self.events, [])


if __name__ == "__main__":
    unittest.main()
