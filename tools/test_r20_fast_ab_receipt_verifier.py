#!/usr/bin/env python3
"""Unit tests for r20_fast_ab_receipt_verifier.py."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import r20_fast_ab_receipt_verifier as verifier


def _make_run(
    run_id: str,
    arm: str,
    pair_id: int,
    decode_tok_s: float,
    *,
    expert_cache_slots: int = 32,
    b_only_dispatch_receipts: int | None = None,
    ssd_spill_bytes: int = 0,
    swap_bytes: int = 0,
    prompt_token_ids: list[int] | None = None,
    output_token_ids: list[int] | None = None,
    decode_wall_ms: float | None = None,
    round_sum_ms: float | None = None,
    delta_kld: float | None = 0.0,
    needle_score: float | None = None,
    needle_passed: bool | None = None,
) -> dict[str, Any]:
    if b_only_dispatch_receipts is None:
        b_only_dispatch_receipts = 64 if arm == "B" else 0
    if prompt_token_ids is None:
        prompt_token_ids = [1, 42, 108, 999, 2048]
    if output_token_ids is None:
        output_token_ids = [11, 22, 33, 44, 55, 66, 77, 88]
    if decode_wall_ms is None:
        decode_wall_ms = round((len(output_token_ids) / decode_tok_s) * 1000.0, 3)
    if round_sum_ms is None:
        round_sum_ms = round(decode_wall_ms * 0.99, 3)

    rec: dict[str, Any] = {
        "run_id": run_id,
        "arm": arm,
        "pair_id": pair_id,
        "decode_tok_s": decode_tok_s,
        "decode_wall_ms": decode_wall_ms,
        "round_sum_ms": round_sum_ms,
        "expert_cache_slots": expert_cache_slots,
        "b_only_dispatch_receipts": b_only_dispatch_receipts,
        "ssd_spill_bytes": ssd_spill_bytes,
        "swap_bytes": swap_bytes,
        "prompt_token_ids": prompt_token_ids,
        "output_token_ids": output_token_ids,
    }
    if delta_kld is not None:
        rec["delta_kld"] = delta_kld
    if needle_score is not None:
        rec["needle_score"] = needle_score
    if needle_passed is not None:
        rec["needle_passed"] = needle_passed
    return rec


def _make_abba_payload(
    a_speeds: tuple[float, float] = (50.0, 50.4),
    b_speeds: tuple[float, float] = (56.0, 56.8),
    *,
    track: str = "A",
    **overrides: Any,
) -> dict[str, Any]:
    """Construct a standard 4-run ABBA payload: A1, B1, B2, A2."""
    runs = [
        _make_run("A1", "A", 0, a_speeds[0], **overrides),
        _make_run("B1", "B", 0, b_speeds[0], **overrides),
        _make_run("B2", "B", 1, b_speeds[1], **overrides),
        _make_run("A2", "A", 1, a_speeds[1], **overrides),
    ]
    return {"track": track, "runs": runs}


class TestFastABReceiptVerifier(unittest.TestCase):
    def test_promote_candidate_track_a(self) -> None:
        payload = _make_abba_payload(a_speeds=(50.0, 50.2), b_speeds=(55.5, 56.0), track="A")
        report = verifier.verify_abba_payload(
            payload, verifier.VerifierConfig(require_abba_order=True)
        )
        self.assertEqual(report.verdict, verifier.VERDICT_PROMOTE)
        self.assertEqual(report.exit_code, 0)
        self.assertEqual(report.violations, ())
        self.assertEqual(report.stats.pair_count, 2)
        self.assertEqual(report.stats.wins, 2)
        self.assertGreater(report.stats.geomean_ratio, 1.10)
        self.assertAlmostEqual(report.stats.rank_biserial, 1.0, places=6)
        self.assertLess(report.elapsed_ms, 500.0)

    def test_promote_candidate_track_b_with_kld_and_needle(self) -> None:
        payload = _make_abba_payload(
            a_speeds=(48.0, 48.5),
            b_speeds=(54.0, 54.8),
            track="B",
            delta_kld=0.004,
            needle_score=0.98,
            needle_passed=True,
        )
        payload["runs"][1]["output_token_ids"] = [11, 22, 99, 44, 55, 66, 77, 88]
        payload["runs"][2]["output_token_ids"] = [11, 22, 99, 44, 55, 66, 77, 88]

        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_PROMOTE)
        self.assertEqual(report.track, "B")
        self.assertEqual(report.violations, ())

    def test_hold_verdict_noise_band(self) -> None:
        payload = _make_abba_payload(a_speeds=(50.0, 50.2), b_speeds=(50.3, 50.5), track="A")
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_HOLD)
        self.assertEqual(report.exit_code, 3)
        self.assertEqual(report.violations, ())

    def test_hold_verdict_inconsistent_sign(self) -> None:
        payload = _make_abba_payload(a_speeds=(50.0, 50.0), b_speeds=(54.0, 49.8), track="A")
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_HOLD)
        self.assertEqual(report.exit_code, 3)
        self.assertEqual(report.stats.wins, 1)
        self.assertEqual(report.stats.losses, 1)

    def test_reject_slower_verdict(self) -> None:
        payload = _make_abba_payload(a_speeds=(55.0, 55.4), b_speeds=(51.0, 51.2), track="A")
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_REJECT)
        self.assertEqual(report.exit_code, 1)
        self.assertEqual(report.violations, ())
        self.assertLess(report.stats.geomean_ratio, 0.95)
        self.assertAlmostEqual(report.stats.rank_biserial, -1.0, places=6)

    def test_invalid_slot_mismatch_rejection(self) -> None:
        payload = _make_abba_payload()
        payload["runs"][1]["expert_cache_slots"] = 48
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        self.assertEqual(report.exit_code, 2)
        codes = {v.code for v in report.violations}
        self.assertIn("EXPERT_CACHE_SLOT_MISMATCH", codes)

    def test_invalid_missing_dispatch_receipt_rejection(self) -> None:
        payload = _make_abba_payload()
        payload["runs"][2]["b_only_dispatch_receipts"] = 0
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        self.assertEqual(report.exit_code, 2)
        codes = {v.code for v in report.violations}
        self.assertIn("MISSING_DISPATCH_RECEIPT", codes)

    def test_invalid_contaminated_baseline_receipt_rejection(self) -> None:
        payload = _make_abba_payload()
        payload["runs"][0]["b_only_dispatch_receipts"] = 4
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        codes = {v.code for v in report.violations}
        self.assertIn("CONTAMINATED_BASELINE_RECEIPT", codes)

    def test_invalid_kld_drift_rejection_track_a(self) -> None:
        payload = _make_abba_payload(track="A")
        payload["runs"][1]["delta_kld"] = 0.0002
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        self.assertEqual(report.exit_code, 2)
        codes = {v.code for v in report.violations}
        self.assertIn("KLD_DRIFT", codes)

    def test_invalid_kld_drift_rejection_track_b(self) -> None:
        payload = _make_abba_payload(
            track="B",
            delta_kld=0.025,
            needle_score=0.99,
            needle_passed=True,
        )
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        codes = {v.code for v in report.violations}
        self.assertIn("KLD_DRIFT", codes)

    def test_invalid_needle_rejection_track_b(self) -> None:
        payload = _make_abba_payload(
            track="B",
            delta_kld=0.002,
            needle_score=0.80,
            needle_passed=True,
        )
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        codes = {v.code for v in report.violations}
        self.assertIn("NEEDLE_BELOW_THRESHOLD", codes)

    def test_invalid_ssd_spill_rejection(self) -> None:
        payload = _make_abba_payload()
        payload["runs"][1]["ssd_spill_bytes"] = 4096
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        self.assertEqual(report.exit_code, 2)
        codes = {v.code for v in report.violations}
        self.assertIn("SSD_SPILL_DETECTED", codes)

    def test_invalid_swap_rejection(self) -> None:
        payload = _make_abba_payload()
        payload["runs"][3]["swap_bytes"] = 1048576
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        codes = {v.code for v in report.violations}
        self.assertIn("SWAP_DETECTED", codes)

    def test_invalid_wall_round_gap_rejection(self) -> None:
        payload = _make_abba_payload()
        payload["runs"][1]["decode_wall_ms"] = 200.0
        payload["runs"][1]["round_sum_ms"] = 150.0
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        codes = {v.code for v in report.violations}
        self.assertIn("WALL_ROUND_GAP_EXCEEDED", codes)

    def test_invalid_output_token_mismatch_track_a(self) -> None:
        payload = _make_abba_payload(track="A")
        payload["runs"][1]["output_token_ids"] = [11, 22, 33, 44, 55, 66, 77, 9999]
        report = verifier.verify_abba_payload(payload)
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        codes = {v.code for v in report.violations}
        self.assertIn("OUTPUT_TOKEN_MISMATCH", codes)

    def test_invalid_abba_order_when_strict(self) -> None:
        payload = _make_abba_payload()
        payload["runs"][2], payload["runs"][3] = payload["runs"][3], payload["runs"][2]
        report = verifier.verify_abba_payload(
            payload, verifier.VerifierConfig(require_abba_order=True)
        )
        self.assertEqual(report.verdict, verifier.VERDICT_INVALID)
        codes = {v.code for v in report.violations}
        self.assertIn("ABBA_ORDER_MISMATCH", codes)

    def test_cli_json_output_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p_promote = Path(tmpdir) / "promote.json"
            p_promote.write_text(json.dumps(_make_abba_payload()), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = verifier.main([str(p_promote), "--json", "--require-abba-order"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["verdict"], verifier.VERDICT_PROMOTE)
            self.assertEqual(parsed["violation_count"], 0)
            self.assertLess(parsed["elapsed_ms"], 500.0)

            run_files: list[str] = []
            for idx, rec in enumerate(
                _make_abba_payload(a_speeds=(55.0, 55.0), b_speeds=(50.0, 50.0))["runs"]
            ):
                rf = Path(tmpdir) / f"run_{idx}.json"
                rf.write_text(json.dumps(rec), encoding="utf-8")
                run_files.append(str(rf))

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = verifier.main([*run_files, "--json"])
            self.assertEqual(rc2, 1)
            parsed2 = json.loads(buf2.getvalue())
            self.assertEqual(parsed2["verdict"], verifier.VERDICT_REJECT)


if __name__ == "__main__":
    unittest.main()
