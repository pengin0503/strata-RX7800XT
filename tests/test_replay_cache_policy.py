#!/usr/bin/env python3
"""Direct unit tests for terminal/tools/replay_cache_policy.py.

Offline expert-cache replay: binary trace/profile decoding, adaptive swap
rounds (margin early-stop, mincand, swaps cap, mingain), simulate() hit/share
accounting and usage modes, and static_oracle().
"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TERMINAL_TOOLS = REPO_ROOT / "terminal" / "tools"
if str(TERMINAL_TOOLS) not in sys.path:
    sys.path.insert(0, str(TERMINAL_TOOLS))

import replay_cache_policy as rcp  # noqa: E402


def pack_record(layer: int, ids: list[int], weights: list[float] | None = None) -> bytes:
    w = weights if weights is not None else [1.0] * len(ids)
    return struct.pack(f"<ii{len(ids)}i{len(ids)}f", layer, len(ids), *ids, *w)


def full_window(window_idx: int, layers: list[int] | None = None, k: int = 2) -> bytes:
    seq = layers if layers is not None else list(range(rcp.NL))
    return b"".join(
        pack_record(l, [(window_idx * rcp.NE + l + j) % rcp.NE for j in range(k)])
        for l in seq
    )


def grid() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((rcp.NL, rcp.NE), bool), np.zeros((rcp.NL, rcp.NE), float)


class TestLoadTraceAndProfile(unittest.TestCase):
    def test_load_trace_groups_windows_and_drops_partial_tail(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "trace.bin"
        path.write_bytes(full_window(0) + full_window(1) + full_window(2, layers=list(range(rcp.NL - 1))))
        windows, k = rcp.load_trace(path)
        self.assertEqual(k, 2)
        self.assertEqual(len(windows), 2)
        self.assertEqual([layer for layer, _ in windows[0]], list(range(rcp.NL)))
        self.assertEqual(len(windows[1]), rcp.NL)
        np.testing.assert_array_equal(windows[0][0][1], np.array([[0, 1]], dtype=np.int32))
        np.testing.assert_array_equal(windows[1][47][1], np.array([[47, 48]], dtype=np.int32))

    def test_load_trace_merges_consecutive_same_layer_records_into_one_run(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "trace.bin"
        # Layers 0..46 followed by another record with layer 46: one 2-record run at 46,
        # so this window has only NL-1 layer runs and must be dropped. The second window
        # starts when layer drops 46 -> 0 and has exactly NL runs.
        first = b"".join(pack_record(l, [l, l + 1]) for l in range(rcp.NL - 1)) + pack_record(46, [46, 47])
        path.write_bytes(first + full_window(1) + b"\x01\x00\x00\x00")
        windows, k = rcp.load_trace(path)
        self.assertEqual(k, 2)
        self.assertEqual(len(windows), 1)
        self.assertEqual([l for l, _ in windows[0]], list(range(rcp.NL)))
        # Without the extra partial int32, a third full window is still accepted.
        path.write_bytes(first + full_window(1) + full_window(2))
        self.assertEqual(len(rcp.load_trace(path)[0]), 2)

    def test_load_profile_reads_ranked_pairs_and_honors_slots(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "profile.bin"
        pairs = np.array([[0, 10], [1, 20], [2, 30]], dtype=np.uint16)
        path.write_bytes(b"STRP" + struct.pack("<5I", 1, 2, 3, 4, len(pairs)) + pairs.tobytes())
        np.testing.assert_array_equal(rcp.load_profile(path, 2), pairs[:2])
        np.testing.assert_array_equal(rcp.load_profile(path, 10), pairs)
        self.assertEqual(rcp.load_profile(path, 0).shape, (0, 2))
        path.write_bytes(b"NOPE" + struct.pack("<5I", 0, 0, 0, 0, 0))
        with self.assertRaises(AssertionError):
            rcp.load_profile(path, 2)


class TestAdaptRound(unittest.TestCase):
    def test_top_candidate_swaps_out_worst_resident(self) -> None:
        res, usage = grid()
        res[0, 0] = True
        usage[0, 0], usage[0, 1], usage[0, 2] = 10.0, 12.0, 20.0
        swaps = rcp.adapt_round(res, usage, rcp.Policy(margin=1.5, mincand=2.0))
        self.assertEqual(swaps, 1)
        self.assertTrue(res[0, 2])
        self.assertFalse(res[0, 0])
        self.assertFalse(res[0, 1])

    def test_margin_early_stop_blocks_later_pairs(self) -> None:
        res, usage = grid()
        res[0, 0] = res[0, 5] = True
        usage[0, 0], usage[0, 5] = 10.0, 11.0
        # candidates sorted desc: 14 (gain 4 vs 10), 12 (gain 1 vs 11 -> fails margin), 11.5
        usage[0, 1], usage[0, 2], usage[0, 3] = 14.0, 12.0, 11.5
        swaps = rcp.adapt_round(res, usage, rcp.Policy(margin=1.5, mincand=2.0))
        self.assertEqual(swaps, 1)
        self.assertTrue(res[0, 1] and res[0, 5])
        self.assertFalse(res[0, 0] or res[0, 2] or res[0, 3])

    def test_mincand_swaps_cap_and_mingain(self) -> None:
        res, usage = grid()
        res[0, 0] = True
        usage[0, 0], usage[0, 1] = 10.0, 1.9
        self.assertEqual(rcp.adapt_round(res, usage, rcp.Policy(margin=1.5, mincand=2.0)), 0)
        self.assertFalse(res[0, 1])

        res, usage = grid()
        for l in range(3):
            res[l, 0] = True
            usage[l, 0], usage[l, 1] = 10.0, 20.0
        self.assertEqual(rcp.adapt_round(res, usage, rcp.Policy(swaps=2)), 2)
        self.assertEqual([bool(res[l, 1]) for l in range(3)], [True, True, False])

        res, usage = grid()
        res[0, 0] = True
        usage[0, 0], usage[0, 1] = 1.0, 2.0
        self.assertEqual(rcp.adapt_round(res, usage, rcp.Policy(margin=0.0, mincand=0.0, mingain=1.5)), 0)
        self.assertEqual(rcp.adapt_round(res, usage, rcp.Policy(margin=0.0, mincand=0.0, mingain=1.0)), 1)

        res, usage = grid()
        self.assertEqual(rcp.adapt_round(res, usage, rcp.Policy()), 0)
        res[:] = True
        self.assertEqual(rcp.adapt_round(res, usage, rcp.Policy()), 0)


class TestSimulateAndOracle(unittest.TestCase):
    def test_policy_defaults(self) -> None:
        p = rcp.Policy()
        self.assertEqual((p.every, p.decay, p.swaps, p.margin, p.mincand, p.mode, p.mingain, p.posw),
                         (4, 0.7, 96, 1.5, 2.0, "entries", 0.0, 1.0))

    def test_simulate_share_and_adaptation_with_decay(self) -> None:
        init = np.array([[0, 0]], dtype=np.uint16)
        windows = [[(0, np.array([[1, 2], [1, 2]], dtype=np.int32))] for _ in range(2)]
        base = rcp.simulate(windows, init, rcp.Policy(every=10**9))
        self.assertEqual(base, dict(share=0.0, swaps=0, windows=2, entries=8, miss_ent=8, miss_dist=4))
        # After window 1 usage[0,1]=usage[0,2]=2; swaps=1 swaps expert 1 in for resident 0.
        adaptive = rcp.simulate(windows, init, rcp.Policy(every=1, decay=0.7, swaps=1,
                                                          margin=1.5, mincand=2.0))
        self.assertEqual(adaptive, dict(share=0.25, swaps=1, windows=2, entries=8,
                                        miss_ent=6, miss_dist=3))
        # With decay=0.0, usage after the first round is 0; the second round (every=1) cannot swap.
        self.assertEqual(rcp.simulate(windows, init, rcp.Policy(every=1, decay=0.0, swaps=1))["swaps"], 1)

    def test_simulate_usage_accumulation_modes(self) -> None:
        windows = [[(0, np.array([[5], [5], [5]], dtype=np.int32))]]
        init = np.array([[0, 0]], dtype=np.uint16)
        captured: list[np.ndarray] = []

        def capture(res, usage, pol):
            captured.append(usage.copy())
            return 0

        with mock.patch.object(rcp, "adapt_round", side_effect=capture):
            rcp.simulate(windows, init, rcp.Policy(every=1))
            rcp.simulate(windows, init, rcp.Policy(every=1, mode="distinct"))
            rcp.simulate(windows, init, rcp.Policy(every=1, posw=0.5))
        self.assertEqual(captured[0][0, 5], 3.0)
        self.assertEqual(captured[1][0, 5], 1.0)
        self.assertAlmostEqual(captured[2][0, 5], 1.0 + 0.5 + 0.25, places=12)
        self.assertEqual(captured[0][0, 0], 0.0)

    def test_static_oracle_exact_top_slots(self) -> None:
        windows = [
            [(0, np.array([[1, 1, 2]], dtype=np.int32))],
            [(0, np.array([[1, 3, 3]], dtype=np.int32))],
        ]
        # flat counts: expert 1 -> 3, expert 3 -> 2, expert 2 -> 1 (total 6)
        self.assertAlmostEqual(rcp.static_oracle(windows, 1), 3.0 / 6.0, places=12)
        self.assertAlmostEqual(rcp.static_oracle(windows, 2), 5.0 / 6.0, places=12)
        self.assertAlmostEqual(rcp.static_oracle(windows, 3), 1.0, places=12)
        self.assertEqual(rcp.static_oracle(windows, 0), 0.0)
        self.assertAlmostEqual(rcp.static_oracle(windows, rcp.NL * rcp.NE), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
