#!/usr/bin/env python3
"""Unit tests for r20_pareto_arm_search.py.

Verifies:
1. Mutual-exclusion conflict-matrix rejection (arms and raw env guards).
2. 4D Pareto dominance correctness and VRAM ceiling quarantine.
3. Strict Track A (`max_kld == 0.0`) vs Track B isolation.
4. Deterministic budgeted UCB1 + sequential ABBA next-experiment selection.
5. CLI subcommands (`validate`, `enumerate`, `frontier`, `recommend`).
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import r20_pareto_arm_search as engine


class TestConflictMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = engine.ArmConflictMatrix()

    def test_rejects_hc_up_exact_and_compact_stack(self) -> None:
        res = self.matrix.validate(["hc-up-exact-q8", "hc-up-compact-q8"])
        self.assertFalse(res.valid)
        rule_ids = {v.rule_id for v in res.violations}
        self.assertIn("MX-HC-UP-Q8", rule_ids)

    def test_rejects_mtp_scheduler_conflicts(self) -> None:
        pairs = [
            ("mtp-round-chain", "mtp-tail-relay"),
            ("mtp-round-chain", "r19-adaptive-spec-depth"),
            ("mtp-tail-relay", "r19-adaptive-spec-depth"),
            ("mtp-round-chain", "r20-spec-tree-codesign"),
        ]
        for left, right in pairs:
            with self.subTest(pair=(left, right)):
                res = self.matrix.validate([left, right])
                self.assertFalse(res.valid)
                self.assertGreaterEqual(len(res.violations), 1)

    def test_rejects_lossy_hc_q8_arm_with_exact_q8_paths(self) -> None:
        for exact_arm in ("hc-up-exact-q8", "hc-up-compact-q8", "q8-inplace"):
            with self.subTest(exact_arm=exact_arm):
                res = self.matrix.validate(["hc-lossy-q8", exact_arm])
                self.assertFalse(res.valid)
                rule_ids = {v.rule_id for v in res.violations}
                self.assertIn("MX-LOSSY-HC-Q8-VS-EXACT-Q8", rule_ids)

    def test_rejects_raw_env_lossy_strata_hc_q8_with_exact_q8_paths(self) -> None:
        for exact_arm in ("hc-up-exact-q8", "hc-up-compact-q8", "q8-inplace"):
            with self.subTest(exact_arm=exact_arm):
                res = self.matrix.validate(
                    [exact_arm], extra_env={"STRATA_HC_Q8": "1"}
                )
                self.assertFalse(res.valid)
                self.assertEqual(res.inferred_track, engine.Track.TRACK_B)
                rule_ids = {v.rule_id for v in res.violations}
                self.assertIn("MX-ENV-LOSSY-HC-Q8-VS-EXACT-Q8", rule_ids)

    def test_rejects_track_b_arm_when_track_a_required(self) -> None:
        res = self.matrix.validate(
            ["hip-bf16-short-w32", "r19-kv-int8-zero-spill"],
            allowed_track=engine.Track.TRACK_A,
        )
        self.assertFalse(res.valid)
        rule_ids = {v.rule_id for v in res.violations}
        self.assertIn("MX-TRACK-A-ISOLATION", rule_ids)

    def test_accepts_orthogonal_track_a_stack(self) -> None:
        res = self.matrix.validate(
            ["hip-bf16-short-w32", "hc-up-exact-q8", "mtp-round-chain"],
            allowed_track=engine.Track.TRACK_A,
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.inferred_track, engine.Track.TRACK_A)
        self.assertEqual(
            res.resolved_env,
            {
                "STRATA_HC_UP_EXACT_Q8": "1",
                "STRATA_HIP_BF16_SHORT_W32": "1",
                "STRATA_MTP_ROUND_CHAIN": "1",
            },
        )

    def test_rejects_duplicate_and_unknown_arms(self) -> None:
        res = self.matrix.validate(["hip-bf16-short-w32", "hip-bf16-short-w32", "fake-arm"])
        self.assertFalse(res.valid)
        rule_ids = {v.rule_id for v in res.violations}
        self.assertIn("ERR-DUPLICATE-ARM", rule_ids)
        self.assertIn("ERR-UNKNOWN-ARM", rule_ids)

    def test_enumeration_never_emits_conflicting_pairs(self) -> None:
        combos = self.matrix.enumerate_valid_combinations(
            max_stack_size=2, track=None
        )
        self.assertGreater(len(combos), 0)
        for combo in combos:
            self.assertTrue(self.matrix.validate(combo).valid)
            self.assertFalse(
                {"hc-up-exact-q8", "hc-up-compact-q8"}.issubset(combo)
            )
            self.assertFalse(
                {"mtp-round-chain", "mtp-tail-relay"}.issubset(combo)
            )
            self.assertFalse(
                {"hc-lossy-q8", "hc-up-exact-q8"}.issubset(combo)
            )


class TestParetoFrontierAndTrackIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = engine.ArmConflictMatrix()

    def test_dominates_4d_semantics(self) -> None:
        # (decode [max], prefill [max], vram [min], kld [min])
        a = (120.0, 2000.0, 12000.0, 0.0)
        b = (110.0, 2000.0, 12000.0, 0.0)
        c = (125.0, 1800.0, 12000.0, 0.0)  # Trade-off vs a (higher decode, lower prefill)
        self.assertTrue(engine.dominates(a, b))
        self.assertFalse(engine.dominates(b, a))
        self.assertFalse(engine.dominates(a, a))
        self.assertFalse(engine.dominates(a, c))
        self.assertFalse(engine.dominates(c, a))

    def test_pareto_frontier_and_strict_track_ab_isolation(self) -> None:
        observations = [
            # Track A baseline (dominated by hip-bf16-short-w32)
            engine.Observation((), 95.0, 1800.0, 13000.0, 0.0, "r0"),
            # Track A point 1: high decode, moderate VRAM
            engine.Observation(("hip-bf16-short-w32",), 115.0, 1950.0, 13000.0, 0.0, "r1"),
            # Track A point 2: lower decode, much lower VRAM -> non-dominated trade-off
            engine.Observation(("q8-inplace",), 108.0, 1900.0, 11200.0, 0.0, "r2"),
            # Track A point 3: strictly dominated by point 1
            engine.Observation(("mall-prefetch-l2",), 110.0, 1900.0, 13200.0, 0.0, "r3"),
            # Track A arm with numerical drift (max_kld > 0.0) -> MUST be quarantined!
            engine.Observation(("hc-up-exact-q8",), 140.0, 2400.0, 11000.0, 0.002, "r4"),
            # Track B co-design: faster & lower VRAM than ALL Track A points,
            # MUST NOT enter or dominate Track A!
            engine.Observation(("hc-lossy-q8",), 150.0, 2500.0, 10500.0, 0.015, "r5"),
            # Track B point 2: slightly slower than hc-lossy-q8 but lower KLD -> non-dominated
            engine.Observation(("r19-kv-int8-zero-spill",), 135.0, 2300.0, 10800.0, 0.004, "r6"),
            # VRAM cap exceeded (> 15872 MiB) -> quarantined
            engine.Observation(("prefill-auto-16k",), 160.0, 3000.0, 16000.0, 0.0, "r7"),
            # Conflicting stack -> quarantined
            engine.Observation(("hc-up-exact-q8", "hc-up-compact-q8"), 155.0, 2600.0, 11000.0, 0.0, "r8"),
        ]

        report = engine.aggregate_and_extract_frontiers(observations, self.matrix)

        # Track A frontier must contain ONLY hip-bf16-short-w32 and q8-inplace
        track_a_arms = [p.arms for p in report.track_a_frontier]
        self.assertEqual(
            track_a_arms,
            [("hip-bf16-short-w32",), ("q8-inplace",)],
        )
        for p in report.track_a_frontier:
            self.assertEqual(p.track, engine.Track.TRACK_A)
            self.assertEqual(p.max_kld, 0.0)

        # Track B frontier must contain both non-dominated Track B trade-offs
        track_b_arms = [p.arms for p in report.track_b_frontier]
        self.assertEqual(
            track_b_arms,
            [("hc-lossy-q8",), ("r19-kv-int8-zero-spill",)],
        )

        # Quarantined must record the KLD drift, VRAM overflow, and conflict violation
        quarantine_reasons = {q["reason"] for q in report.quarantined_points}
        self.assertIn("track_a_kld_nonzero", quarantine_reasons)
        self.assertIn("vram_cap_exceeded", quarantine_reasons)
        self.assertIn("conflict_violation", quarantine_reasons)


class TestUCB1AndABBARecommender(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = engine.ArmConflictMatrix()
        self.pool = [
            "hip-bf16-short-w32",
            "hc-up-exact-q8",
            "hc-up-compact-q8",
            "mtp-round-chain",
            "mtp-tail-relay",
        ]

    def test_deterministic_selection_and_synergy_prior(self) -> None:
        observations = [
            engine.Observation((), 100.0, 2000.0, 13000.0, 0.0, "b0"),
            # Two strong singletons
            engine.Observation(("hip-bf16-short-w32",), 118.0, 2100.0, 12900.0, 0.0, "s1"),
            engine.Observation(("hc-up-exact-q8",), 116.0, 2050.0, 12600.0, 0.0, "s2"),
            # Weak singleton
            engine.Observation(("hc-up-compact-q8",), 101.0, 2000.0, 12950.0, 0.0, "s3"),
            engine.Observation(("mtp-round-chain",), 102.0, 2000.0, 13000.0, 0.0, "s4"),
            engine.Observation(("mtp-tail-relay",), 99.0, 1990.0, 13000.0, 0.0, "s5"),
        ]

        rec1 = engine.recommend_next_experiment(
            observations,
            self.matrix,
            track=engine.Track.TRACK_A,
            max_stack_size=2,
            budget_remaining=8,
            candidate_pool=self.pool,
        )
        rec2 = engine.recommend_next_experiment(
            observations,
            self.matrix,
            track=engine.Track.TRACK_A,
            max_stack_size=2,
            budget_remaining=8,
            candidate_pool=self.pool,
        )

        # Strictly deterministic
        self.assertEqual(rec1, rec2)
        self.assertEqual(rec1.status, "ok")
        # Should propose stacking the two strongest orthogonal singletons
        self.assertEqual(
            rec1.candidate_arms, ("hc-up-exact-q8", "hip-bf16-short-w32")
        )
        # Candidate must be conflict-free
        self.assertTrue(self.matrix.validate(rec1.candidate_arms).valid)

        # Verify sequential ABBA schedule structure (A -> B -> B -> A)
        slots = [step.slot for step in rec1.abba_schedule]
        self.assertEqual(slots, ["A", "B", "B", "A"])
        self.assertEqual(rec1.abba_schedule[0].arms, rec1.baseline_arms)
        self.assertEqual(rec1.abba_schedule[1].arms, rec1.candidate_arms)
        self.assertEqual(rec1.abba_schedule[2].arms, rec1.candidate_arms)
        self.assertEqual(rec1.abba_schedule[3].arms, rec1.baseline_arms)

    def test_budget_exhausted_returns_clean_stop(self) -> None:
        rec = engine.recommend_next_experiment(
            [],
            self.matrix,
            track=engine.Track.TRACK_A,
            max_stack_size=2,
            budget_remaining=0,
            candidate_pool=self.pool,
        )
        self.assertEqual(rec.status, "budget_exhausted")
        self.assertEqual(rec.abba_schedule, ())

    def test_cli_smoke_validate_and_recommend(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = engine.main(
                ["validate", "--arms", "hc-up-exact-q8", "hc-up-compact-q8"]
            )
        self.assertEqual(rc, 2)
        parsed = json.loads(buf.getvalue())
        self.assertFalse(parsed["valid"])

        with tempfile.TemporaryDirectory() as tmpdir:
            obs_path = Path(tmpdir) / "obs.json"
            obs_path.write_text(
                json.dumps(
                    [
                        {
                            "arms": [],
                            "decode_tok_s": 100.0,
                            "prefill_tok_s": 2000.0,
                            "peak_vram_mib": 13000.0,
                            "max_kld": 0.0,
                        },
                        {
                            "arms": ["hip-bf16-short-w32"],
                            "decode_tok_s": 115.0,
                            "prefill_tok_s": 2100.0,
                            "peak_vram_mib": 12900.0,
                            "max_kld": 0.0,
                        },
                    ]
                ),
                encoding="utf-8",
            )

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = engine.main(
                    [
                        "recommend",
                        "--observations",
                        str(obs_path),
                        "--track",
                        "track_a",
                        "--max-stack",
                        "2",
                        "--budget-remaining",
                        "5",
                    ]
                )
            self.assertEqual(rc2, 0)
            rec_json = json.loads(buf2.getvalue())
            self.assertEqual(rec_json["status"], "ok")
            self.assertEqual(len(rec_json["abba_schedule"]), 4)


if __name__ == "__main__":
    unittest.main()
