import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import swift_projection_budget as budget


def route_log():
    # One TTFT row followed by two T3 windows; 3 drafts accepted but only
    # two emitted at max-new. Fresh row counts are sums over windows.
    lines = ["speculation   3 rounds of 3, drafts accepted 3 of 4 (0.750), 2.00 tokens per round",
             "decode   5 tokens in 50.0 ms  ->  100.00 tok/s",
             "native decode wall: committed=5 rounds=3 wall_us=51000 final_drain_us=250"]
    for t, n, counts in [(1, 1, "8"), (3, 2, "16,6,4")]:
        for layer, blob in enumerate(budget.blobs()):
            lines.append(f"route layer: T={t} windows={n} layer={layer} blob={blob} fresh={counts}")
    return "\n".join(lines)


class SwiftProjectionBudgetTest(unittest.TestCase):
    def test_pinned_projection_inventory_and_idealized_scenarios(self):
        p = subprocess.run([sys.executable, str(ROOT / "tools/swift_projection_budget.py")],
                           cwd=ROOT, check=True, text=True, capture_output=True)
        data = json.loads(p.stdout)
        self.assertEqual(data["single_row_weight_bytes"], 2540904448)
        self.assertEqual(data["family_bytes"]["hc"], 676331520)
        self.assertEqual(data["family_bytes"]["routed"], 378404864)
        self.assertEqual(data["family_bytes"]["qsa"], 201719808)  # Q8_0 K/V copies, not BF16 files
        self.assertEqual(data["identity_qsa_weight_bytes"], 2519932928)
        self.assertEqual(data["prefill_projection_ops_per_row"], 5617909760)
        self.assertEqual(data["nominal"]["plain_byte_deficit"], 140904448)
        self.assertEqual(data["nominal"]["prompt8192_rows"], 8191)
        self.assertAlmostEqual(data["nominal"]["fresh8192_budget_ms"], 8192 / 12)
        self.assertEqual(data["hc_source_bytes"], 359301120)
        t3 = data["idealized_windows"]["3"]
        self.assertEqual(t3["iid_bytes"], 3262608256)
        self.assertLess(t3["same_routes_max_tok_s"], 1000)
        self.assertLess(t3["iid_max_tok_s"], t3["same_routes_max_tok_s"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional iq_pack NumPy dependency")
    def test_integer_hc_decode_matches_real_pack_even_at_halfway_and_signed_zero(self):
        # Exercise the actual pack independently of other tests' module caches.
        p = subprocess.run([sys.executable, str(ROOT / "tools/swift_projection_budget.py"), "--audit-hc"],
                           cwd=ROOT, check=True, text=True, capture_output=True)
        audit = json.loads(p.stdout)["hc_cpu_audit"]
        self.assertEqual(audit["equal_bf16_codes"], 63488 * 256)
        self.assertEqual(audit["nonfinite_scales_rejected"], 2048)
        self.assertGreater(audit["truncation_disagreements"], 0)

    def test_weighted_profiles_and_no_overcount_of_final_accepts(self):
        text = route_log()
        report = budget.profile(text, common=1000)
        self.assertEqual(report["verified_rows"], 7)
        self.assertEqual(report["committed"], 5)
        self.assertEqual(report["unused_accepts"], 1)
        self.assertAlmostEqual(report["committed_per_round"], 5 / 3)
        self.assertAlmostEqual(report["host_wall_tok_s"], 5e6 / 51000)
        self.assertEqual(report["final_drain_us"], 250)
        self.assertAlmostEqual(report["wall_ms_per_round"], 17)
        self.assertAlmostEqual(report["verified_rows_per_committed"], 1.4)
        self.assertEqual(report["native_loop_tok_s"], 100)
        self.assertEqual(report["projection_bytes_per_committed"], (34 * sum(budget.blobs()) + 3000) / 5)
        self.assertEqual(report["widths"][3]["distinct_per_layer_window"], 13)
        self.assertAlmostEqual(report["widths"][3]["new_routed_bytes_per_row"][1],
                               3 * sum(budget.blobs()))
        # Same fresh IDs averaged over layers, different bytes: weighting matters.
        shifted = text.replace("16,6,4", "16,7,4", 1).replace("16,6,4", "16,5,4", 1)
        delta = budget.profile(shifted, common=1000)["projection_bytes_per_committed"]
        self.assertAlmostEqual(delta - report["projection_bytes_per_committed"],
                               (budget.blobs()[0] - budget.blobs()[1]) / 5, places=6)

    def test_incomplete_or_inconsistent_route_profiles_fail_closed(self):
        text = route_log()
        for old, new in [
                ("committed=5", "committed=6"), ("rounds=3", "rounds=2"), ("wall_us=51000", "wall_us=50001"),
                ("wall_us=51000", "wall_us=100"), ("fresh=16,6,4", "fresh=0,6,4"),
                ("fresh=16,6,4", "fresh=16,17,4"), ("fresh=16,6,4", "fresh=16,6"),
                ("T=1", "T=3"), ("layer=1 ", "layer=0 "), ("blob=", "blob=9"),
                ("windows=2", "windows=1"), ("of 4 (0.750)", "of 3 (1.000)"),
                ("100.00 tok/s", "110.00 tok/s"), ("3 rounds of 3", "3 rounds of 2")]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                budget.profile(text.replace(old, new, 1), common=1)
        for malformed in [text.rsplit("\n", 1)[0], text + "\n" + text,
                          text + "\nroute layer: incomplete", text.replace("native decode wall:", "no:")]:
            with self.assertRaises(ValueError):
                budget.profile(malformed, common=1)

    def test_ordinary_decode_uses_actual_windows_not_requested_width(self):
        text = route_log().splitlines()[:43]
        text[0] = "speculation   5 rounds of 5, drafts accepted 0 of 0 (0.000), 1.00 tokens per round"
        text[2] = text[2].replace("rounds=3", "rounds=5")
        log = "\n".join(text).replace("windows=1", "windows=5").replace("fresh=8", "fresh=40")
        result = budget.profile(log, 0)
        self.assertEqual(result["verified_rows"], 5)
        self.assertEqual(result["committed_per_round"], 1)
        self.assertEqual(result["projection_bytes_per_committed"], 378404864)
