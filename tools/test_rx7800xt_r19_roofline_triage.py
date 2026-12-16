#!/usr/bin/env python3
"""Hardware-free unit tests for tools/rx7800xt_r19_roofline_triage.py."""

from __future__ import annotations

import unittest

from tools import rx7800xt_r19_roofline_triage as r19


class TestR19RooflineTriage(unittest.TestCase):
    def test_r8_baseline_matches_verified_inventory(self) -> None:
        base = r19.compute_t1_roofline(hc_compact_q8=False)
        self.assertEqual(base["total_logical_bytes"], 2_540_904_448)
        self.assertFalse(base["fits_raw_bw"])
        self.assertAlmostEqual(base["max_tok_s_at_624gbs"], 245.58, places=2)

    def test_post_hc_q8_matches_verified_inventory(self) -> None:
        post_hc = r19.compute_t1_roofline(hc_compact_q8=True)
        self.assertEqual(post_hc["total_logical_bytes"], 2_223_874_048)
        self.assertTrue(post_hc["fits_raw_bw"])
        self.assertGreater(post_hc["max_tok_s_at_624gbs"], 280.0)

    def test_head_and_gdn_reduction_improves_ceiling_monotonically(self) -> None:
        s0 = r19.compute_t1_roofline(hc_compact_q8=True)
        s1 = r19.compute_t1_roofline(hc_compact_q8=True, head_prune_ratio=0.50)
        s2 = r19.compute_t1_roofline(
            hc_compact_q8=True, head_prune_ratio=0.50, gdn_reduction_ratio=0.30
        )
        self.assertLess(s1["effective_gddr_bytes"], s0["effective_gddr_bytes"])
        self.assertLess(s2["effective_gddr_bytes"], s1["effective_gddr_bytes"])
        self.assertGreater(s2["max_tok_s_at_624gbs"], s1["max_tok_s_at_624gbs"])

    def test_adaptive_spec_width_monotonic_with_alpha(self) -> None:
        low = r19.optimal_spec_width(alpha=0.20)["best"]["T"]
        mid = r19.optimal_spec_width(alpha=0.65)["best"]["T"]
        high = r19.optimal_spec_width(alpha=0.92)["best"]["T"]
        self.assertLessEqual(low, mid)
        self.assertLessEqual(mid, high)
        self.assertEqual(low, 1)
        self.assertGreaterEqual(high, 4)

    def test_triage_prunes_slower_arms_and_respects_exact_only(self) -> None:
        exact_slate = r19.rank_arms_for_triage(include_codesign=False, max_arms=20)
        self.assertTrue(all(a["track"] == "A_EXACT" for a in exact_slate))

        obs = {"hc-up-compact-q8": [0.97, 0.96, 0.98]}
        pruned_slate = r19.rank_arms_for_triage(observations=obs, max_arms=20)
        hc_entry = next(a for a in pruned_slate if a["arm"] == "hc-up-compact-q8")
        self.assertEqual(hc_entry["status"], "PRUNED_SLOWER")
        self.assertEqual(pruned_slate[-1]["arm"], "hc-up-compact-q8")


if __name__ == "__main__":
    unittest.main()
