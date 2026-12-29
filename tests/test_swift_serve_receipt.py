#!/usr/bin/env python3
"""Direct unit tests for tools/swift_serve_receipt.py (shared Swift serving receipt checks).

Covers exact DONE field validation, paired-QKV log parsing, and the ordered
fresh-request state machine used by swift_effort_ab / swift_transfer /
swift_window_report / bench_swift_stability.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import swift_serve_receipt as receipt  # noqa: E402


def done_line(**overrides: object) -> str:
    """Build a 16-counter + 3 named-field native DONE line."""
    fields: dict[str, object] = {
        "out": 2,
        "seen": 3,
        "prefill": "10.0",
        "decode": "5.0",
        "finish": "stop",
        "accepted": 1,
        "offered": 2,
        "reused": 0,
        "exp_hits": 6,
        "exp_lookups": 8,
        "f11": 3,
        "f12": 0,
        "f13": "0.0",
        "f14": 3,
        "f15": 0,
        "chunk": 8,
        "streamed": 9,
        "prefill_expert_bytes": 0,
    }
    fields.update(overrides)
    return (
        "DONE {out} {seen} {prefill} {decode} {finish} {accepted} {offered} {reused} "
        "{exp_hits} {exp_lookups} {f11} {f12} {f13} {f14} {f15} "
        "chunk={chunk} experts_streamed={streamed} prefill_expert_bytes={prefill_expert_bytes}"
    ).format(**fields)


def serve_out(context: int = 64, width: int = 5, draft: int = 3, requests=(3,)) -> str:
    """Build a valid non-batched Swift server transcript."""
    lines = [
        f"INFO context={context} kv=int8 spec={width} mtp_max={draft} expert_slots=7400 lookup=0",
        f"READY {context}",
    ]
    for prompt in requests:
        lines.extend(["REUSED 0", "T 4", "T 5", done_line(out=2, seen=prompt, f14=prompt)])
    return "\n".join(lines) + "\n"


class TestCheckPair(unittest.TestCase):
    def test_accepts_single_consistent_mode_and_leg_rows_boundaries(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for mode, leg, rows in (("0", 0, 1), ("1", 7, 4096)):
            (root / "wide.err").write_text(
                f"strata mtp: fixed pair QKV mode={mode} leg={leg} rows={rows}\n"
                f"strata mtp: fixed pair QKV mode={mode} leg={leg + 1} rows={rows + 1}\n"
            )
            with self.subTest(mode=mode):
                self.assertIsNone(receipt.check_pair(root, "wide", mode))

    def test_rejects_missing_conflicting_or_malformed_pair_lines(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        good = "strata mtp: fixed pair QKV mode=1 leg=0 rows=2\n"
        bad_contents = [
            "",
            good.replace("mode=1", "mode=0"),
            good + good.replace("mode=1", "mode=0"),
            good.replace("mode=1", "mode=2"),
            good.replace("rows=2", "rows=0"),
            good.replace("rows=2", "rows=02"),
            good.replace("leg=0", "leg=-1"),
            "prefix " + good,
            good.replace("fixed pair", "fixed  pair"),
        ]
        for bad in bad_contents:
            (root / "wide.err").write_text(bad)
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    receipt.check_pair(root, "wide", "1")
        (root / "wide.err").write_text("strata mtp: fixed pair QKV mode=2 leg=0 rows=2\n")
        with self.assertRaises(ValueError):
            receipt.check_pair(root, "wide", "2")
        # Unrelated lines are ignored; the DONE guard only requires one consistent mode.
        (root / "wide.err").write_text("noise\n" + good + "trailing\n")
        self.assertIsNone(receipt.check_pair(root, "wide", "1"))


class TestDoneReceipt(unittest.TestCase):
    def test_valid_stop_receipt_returns_exact_fields(self) -> None:
        self.assertEqual(
            receipt.done_receipt(done_line(), prompt=3, count=2, limit=64, draft=3),
            {"prefill_ms": 10.0, "decode_ms": 5.0, "accepted": 1, "offered": 2,
             "expert_blobs_copied": 9, "finish": "stop"},
        )
        # draft=None skips the speculative cap check; experts_streamed may be > 0.
        self.assertEqual(
            receipt.done_receipt(done_line(offered=100, accepted=100), prompt=3, count=2, limit=64),
            {"prefill_ms": 10.0, "decode_ms": 5.0, "accepted": 100, "offered": 100,
             "expert_blobs_copied": 9, "finish": "stop"},
        )
        # Length finish requires count == limit.
        self.assertEqual(
            receipt.done_receipt(done_line(out=4, finish="length", accepted=0, offered=0),
                                 prompt=3, count=4, limit=4, draft=3)["finish"],
            "length",
        )

    def test_speculative_cap_boundary_is_inclusive(self) -> None:
        # count=3, draft=4 -> offered <= (3-1)*(4-1) = 6
        ok = done_line(out=3, seen=7, f14=7, accepted=6, offered=6)
        self.assertEqual(receipt.done_receipt(ok, prompt=7, count=3, limit=64, draft=4)["offered"], 6)
        with self.assertRaises(ValueError):
            receipt.done_receipt(done_line(out=3, seen=7, f14=7, accepted=7, offered=7),
                                 prompt=7, count=3, limit=64, draft=4)

    def test_rejects_bad_format_counts_freshness_and_all_zero_guards(self) -> None:
        bad_lines = [
            "DONE 2 3 10.0 5.0 stop 1 2",                     # partial receipt
            done_line() + " extra=1",                          # trailing field
            done_line(out=0),                                  # zero output
            done_line(out=3),                                  # count > limit=2 in the call below
            done_line(seen=4),                                 # wrong prompt in seen
            done_line(f14=4),                                  # wrong prompt in named counter
            done_line(reused=1),                               # non-fresh prefix
            done_line(accepted=3, offered=2),                  # accepted > offered
            done_line(exp_hits=9, exp_lookups=8),              # expert hits > lookups
            done_line(f12=1),                                  # expert file read during replay
            done_line(f13="0.1"),                              # fractional expert read
            done_line(prefill_expert_bytes=1),                 # expert bytes prefetched
            done_line(prefill="0.0"),                          # non-positive prefill
            done_line(decode="-1.0"),                          # non-positive decode
            done_line(prefill="nan"),                          # non-finite timing
            done_line(decode="inf"),                           # non-finite timing
        ]
        for line in bad_lines:
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    receipt.done_receipt(line, prompt=3, count=2, limit=2)
        with self.assertRaises(ValueError):
            receipt.done_receipt(done_line(finish="length"), prompt=3, count=2, limit=64)
        # Equal expert hits/lookups is allowed.
        self.assertEqual(receipt.done_receipt(done_line(exp_hits=8, exp_lookups=8),
                                              prompt=3, count=2, limit=64)["accepted"], 1)


class TestResponses(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.kw = dict(context=64, limit=16, width=5, draft=3)

    def test_yields_ordered_complete_fresh_responses(self) -> None:
        (self.root / "wide.out").write_text(serve_out(requests=(3, 7, 9)))
        got = list(receipt.responses(self.root, "wide", [3, 7, 9], **self.kw))
        self.assertEqual([ids for ids, _ in got], [[4, 5], [4, 5], [4, 5]])
        self.assertEqual([info["finish"] for _, info in got], ["stop", "stop", "stop"])
        self.assertEqual([info["accepted"] for _, info in got], [1, 1, 1])

    def test_rejects_invalid_lengths(self) -> None:
        (self.root / "wide.out").write_text(serve_out())
        for lengths in ([], [0], [-1], [49], [0, 3]):
            with self.subTest(lengths=lengths):
                with self.assertRaises(ValueError):
                    list(receipt.responses(self.root, "wide", lengths, **self.kw))
        # context == limit leaves no room for a prompt -> every length is invalid
        with self.assertRaises(ValueError):
            list(receipt.responses(self.root, "wide", [1], context=64, limit=64, width=5, draft=3))

    def test_rejects_unexpected_configuration_and_ready(self) -> None:
        info = "INFO context=64 kv=int8 spec=5 mtp_max=3 expert_slots=7400 lookup=0"
        for bad in (
            serve_out().replace(info + "\n", ""),
            serve_out().replace(info, info + " spec=5"),                  # duplicate key
            serve_out().replace(info, info.replace("mtp_max=3", "mtp_max=1")),
            serve_out().replace(info, info.replace("lookup=0", "lookup=1")),
            serve_out().replace(info, info.replace("kv=int8", "kv=int4")),
            serve_out().replace(info, info.replace("expert_slots=7400", "expert_slots=7100")),
            serve_out().replace(info, info + "\n" + info),                # repeated INFO
            serve_out().replace("READY 64", "READY 65"),
            serve_out().replace("READY 64", "READY 64\nREADY 64"),
            serve_out().replace("READY 64", "REUSED 0\nREADY 64"),
            "ERR failed\n" + serve_out(),
        ):
            (self.root / "wide.out").write_text(bad)
            with self.subTest(bad=bad[:90]):
                with self.assertRaises(ValueError):
                    list(receipt.responses(self.root, "wide", [3], **self.kw))

    def test_rejects_bad_token_records_and_incomplete_replay(self) -> None:
        good = serve_out(requests=(3,))
        bad_transcripts = [
            good.replace("REUSED 0", "REUSED 1"),
            good.replace("REUSED 0", "REUSED 0 extra"),
            good.replace("REUSED 0", "REUSED 0\nREUSED 0"),
            good.replace("T 4", "T 4 5"),
            good.replace("T 4", "T -1"),
            good.replace("T 4", "T x"),
            good.replace("T 4", "T 248320"),                              # vocabulary boundary
            good.replace("T 4", "T 4\n" + "\n".join(f"T {i}" for i in range(1, 16))),  # 17 tokens with limit=16
            good.replace("REUSED 0", ""),                                 # T/DONE before REUSED
            good.replace("DONE", "INFO context=64\nDONE", 1),
            good.replace("DONE 2 3", "DONE 1 3"),                         # short output
            good.replace("REUSED 0\n", "").replace("T 4", "DONE 2 3"),   # duplicate DONE
            good.replace("T 5\n", ""),                                    # receipt count mismatch
            good.replace("T 5\n", "").replace("DONE 2 3", "DONE 1 3"),   # ends active (no DONE)
            good.replace("REUSED 0\n", "").replace("T 4\nT 5\n", ""),    # zero DONEs
            good + "REUSED 0\n",                                          # extra request never finished
            good + done_line(),                                           # DONE without REUSED
        ]
        for bad in bad_transcripts:
            (self.root / "wide.out").write_text(bad)
            with self.subTest(bad=bad[:90]):
                with self.assertRaises(ValueError):
                    list(receipt.responses(self.root, "wide", [3], **self.kw))

    def test_accepts_max_legal_token_id_and_zero_length_whitespace_lines(self) -> None:
        ok = serve_out(requests=(3,)).replace("T 4", "T 248319")
        ok = "\n   \n" + ok.replace("REUSED 0", "\nREUSED 0")
        (self.root / "wide.out").write_text(ok)
        self.assertEqual(list(receipt.responses(self.root, "wide", [3], **self.kw))[0][0],
                         [248319, 5])


if __name__ == "__main__":
    unittest.main()
