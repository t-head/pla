# SPDX-License-Identifier: Apache-2.0
"""Test the scaled-U residual across FP32 CachedUKG commit tile sizes and K reuse.

python -B tests/test_gdn_replay_cached_precision.py --static
python -B tests/test_gdn_replay_cached_precision.py --device cuda:N
"""

import argparse
from dataclasses import replace
from math import prod
from pathlib import Path
import re
import sys
import unittest

import test_gdn_replay_cached as cached


CASE = cached.CachedCase(B=1, H=2, HV=6, K=128, V=128, T=1, L=16)
# Give each 16-channel tile a distinct signature. Both pairs in a four-value
# load must survive cancellation, even with a one-BF16 offset.
HISTORY_U = tuple(value * scale
                  for scale in (1, -1, 0.5, -0.5, 0.25, -0.25, 0.125, -0.125)
                  for value in (64.0, -64.0, 32.0, -32.0) * 4)
HISTORY_K = (1.0, -1.0)
HISTORY_G = (-0.0085, -0.01)


def expected_row(*, typed):
    return tuple(row[0] for row in cached.fold_head(
        CASE, [[0.0] for _ in HISTORY_U], [HISTORY_U, HISTORY_U],
        [[key] for key in HISTORY_K], HISTORY_G, typed=typed))


class StaticTests(unittest.TestCase):
    def test_low_part_discriminates_both_channels_at_original_budget(self):
        arithmetic = cached.Arithmetic(CASE, True)
        atol, rtol = cached.BUDGETS[CASE.dtype]["state"]
        reference = expected_row(typed=True)
        self.assertEqual(len(reference), CASE.V)
        self.assertEqual(reference[:2], (-0.095703125, 0.095703125))
        for value, expected, exact in zip(HISTORY_U, reference, expected_row(typed=False)):
            self.assertLessEqual(abs(expected - exact), atol + rtol * abs(exact))
            highs = [arithmetic.store(arithmetic.mul(
                value, arithmetic.exp(arithmetic.sub(HISTORY_G[-1], gate)))) for gate in HISTORY_G]
            high_only = arithmetic.dot(highs, HISTORY_K)
            self.assertEqual(high_only, 0.0)
            self.assertGreater(abs(high_only - expected), atol + rtol * abs(expected))


class DeviceTests(cached.DeviceBase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(cached.ROOT))
        super().setUpClass()
        native = sys.modules["pla.decode.gdn_replayssm._C"]
        if any(not Path(module.__file__).resolve().is_relative_to(cached.ROOT)
               for module in (cls.api, cls.adapter, native)):
            raise RuntimeError("Load the candidate wrapper and extension from this checkout")

    def test_sparse_commit_preserves_low_part_on_both_u_alignments(self):
        # The FP32 tile16 limit is 8 * 6 heads. Keep the original 171-row
        # sparse tile32 regression with the same one-row active prefix.
        for work_rows in (8, 171):
            with self.subTest(work_rows=work_rows):
                self._check_commit(CASE, work_rows)

    def test_commit_preserves_low_part_at_key_reuse_boundary(self):
        # An aligned 16-entry history takes the packed path. Vary the
        # active prefix at a fixed capture size, including both sides of
        # the key reuse threshold. The shifted U view must fall back.
        for active, capacity in ((26, 27), (44, 45), (63, 64), (64, 65),
                                 (127, 257), (128, 257), (129, 257)):
            with self.subTest(heads=active * 8, capacity=capacity * 8):
                self._check_commit(replace(CASE, B=active, HV=8), work_rows=capacity)
        # A two-entry history retains the original 2048-head transition.
        for active in (255, 256):
            with self.subTest(active_heads=active * 8):
                self._check_commit(replace(CASE, B=active, HV=8, L=2), work_rows=257)

    def _check_commit(self, c, work_rows):
        t = self.t
        options = dict(device=self.device)
        slots = c.B + 2
        state = t.full((slots, c.HV, c.V, c.K), 17.0, dtype=t.float32, **options)
        key = t.full((slots, 2, c.L, c.H, c.K), -3.0, dtype=t.bfloat16, **options)
        gates = t.full((slots, 2, c.HV, c.L), 11.0, dtype=t.float32, **options)
        self.assertEqual(state.data_ptr() % 16, 0)
        self.assertEqual(key.data_ptr() % 16, 0)
        for token, (token_key, gate) in enumerate(zip(HISTORY_K, HISTORY_G)):
            key[:, 1, token].fill_(token_key)
            gates[:, 1, :, token].fill_(gate)

        # Every active item has a distinct destination. The first inactive
        # item would update the trailing canary if the prefix were ignored.
        items = t.full((work_rows, 4), -99, dtype=t.int32, **options)
        items[:, 1].fill_(-1)
        rows = [[2**31 - 1, slot, len(HISTORY_K), 1] for slot in range(1, slots)]
        items[:len(rows)] = t.tensor(rows, dtype=t.int32, **options)
        count = t.tensor([c.B], dtype=t.int32, **options)
        protected = (state[0], state[-1], key, gates, items, count)
        saved = [self.cpu(value) for value in protected]

        u_shape = (slots, 2, c.L, c.HV, c.V)
        for offset in (0, 1):
            with self.subTest(offset_bf16_elements=offset):
                owner = t.full((prod(u_shape) + offset + 1,), 7.0, dtype=t.bfloat16, **options)
                values = owner[offset:-1].view(u_shape)
                self.assertTrue(values.is_contiguous())
                self.assertEqual(values.data_ptr() % 8, offset * 2)
                values[:, 1, :len(HISTORY_K)] = t.tensor(HISTORY_U, dtype=values.dtype, **options)
                saved_u = self.cpu(owner)
                state[1:-1].zero_()

                self.adapter_commit(dict(config=c, state=state, u=values, hk=key, G=gates), items, count)
                t.cuda.synchronize(self.device)

                # All slots, heads and K columns have the same reference.
                # Per-channel extrema check every element without expanding
                # two FP64 references to the full 128 MiB state.
                actual = state[1:-1].detach().cpu()
                axes = (0, 1, 3)
                bounds = t.stack((actual.amin(axes), actual.amax(axes)))
                del actual
                for typed in (True, False):
                    expected = t.tensor(expected_row(typed=typed), dtype=t.float64)
                    self.close(bounds, expected.expand_as(bounds), c.dtype, "state")
                self.bits(owner, saved_u, "U history and alignment padding must remain read-only")
                for actual, before in zip(protected, saved):
                    self.bits(actual, before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--static", action="store_true")
    mode.add_argument("--device", help="explicit cuda:N after the board admission checks")
    args = parser.parse_args()
    if args.device and re.fullmatch(r"cuda:[0-9]+", args.device) is None:
        parser.error("--device must explicitly name cuda:N")
    cached.OPTIONS.device = args.device
    testcase = StaticTests if args.static else DeviceTests
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(testcase)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
