"""Hardware-free unit tests for Decode 200 redesign campaign & static audit tools."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_decode200_redesign as AUDIT  # noqa: E402
import decode200_redesign_campaign as CAMP  # noqa: E402


def _make_kernel_ms(scale: float = 1.0) -> dict[str, float]:
    return {group: round(ms * scale, 4) for group, ms in CAMP.HISTORICAL_EE5CD1799_KERNEL_MS.items()}


def _make_workload(
    name: str,
    *,
    repeats: int = 3,
    wall_a: tuple[float, ...] = (14.24, 14.30, 14.18),
    wall_b: tuple[float, ...] = (10.00, 10.10, 9.90),
    acc_a: float = 2.2,
    acc_b: float = 2.2,
    kld: float = 0.002,
    needle_passed: int | None = None,
    needle_total: int | None = None,
    unintended_spill_bytes: int = 0,
    swap_delta_bytes: int = 0,
    intentional_ple_io_bytes: int = 4096,
) -> dict:
    runs = []
    for pair_idx in range(repeats):
        order = ("A", "B") if pair_idx % 2 == 0 else ("B", "A")
        for side in order:
            is_a = side == "A"
            runs.append(
                {
                    "pair_index": pair_idx,
                    "side": side,
                    "wall_ms_per_round": wall_a[pair_idx % len(wall_a)] if is_a else wall_b[pair_idx % len(wall_b)],
                    "accepted_tok_per_round": acc_a if is_a else acc_b,
                    "unintended_spill_bytes": 0,
                    "swap_delta_bytes": 0,
                    "intentional_ple_io_bytes": intentional_ple_io_bytes,
                    "kernel_ms": _make_kernel_ms(1.0 if is_a else 0.72),
                }
            )
    gates: dict = {
        "kld": kld,
        "unintended_spill_bytes": unintended_spill_bytes,
        "swap_delta_bytes": swap_delta_bytes,
        "intentional_ple_io_bytes": intentional_ple_io_bytes,
    }
    if name == "needle_32k" or needle_passed is not None:
        gates["needle_passed"] = 3 if needle_passed is None else needle_passed
        gates["needle_total"] = 3 if needle_total is None else needle_total
    return {"runs": runs, "gates": gates}


def _make_full_campaign() -> dict:
    return {
        "campaign_id": "unit-test-ab",
        "toggles": CAMP.build_toggle_envs(["STRATA_GFX11_HC_SUPERFUSE"]),
        "workloads": {
            "ja": _make_workload("ja", acc_a=1.6, acc_b=1.8, wall_a=(14.2, 14.3, 14.1), wall_b=(9.0, 9.1, 8.9)),
            "code": _make_workload("code", acc_a=2.2, acc_b=2.4, wall_a=(14.2, 14.4, 14.0), wall_b=(10.5, 10.6, 10.4)),
            "needle_32k": _make_workload("needle_32k", needle_passed=3, needle_total=3),
            "ctx_128k": _make_workload("ctx_128k", wall_a=(18.0, 18.2, 17.8), wall_b=(13.5, 13.7, 13.3)),
        },
    }


class TestDecode200MathAndCurve(unittest.TestCase):
    def test_effective_decode_tok_s(self) -> None:
        self.assertAlmostEqual(CAMP.effective_decode_tok_s(2.0, 10.0), 200.0, places=6)
        self.assertAlmostEqual(CAMP.effective_decode_tok_s(2.2, 14.24), 1000.0 * 2.2 / 14.24, places=6)
        with self.assertRaises(ValueError):
            CAMP.effective_decode_tok_s(2.0, 0.0)
        with self.assertRaises(ValueError):
            CAMP.effective_decode_tok_s(-1.0, 10.0)
        with self.assertRaises(ValueError):
            CAMP.effective_decode_tok_s(float("nan"), 10.0)
        with self.assertRaises(ValueError):
            CAMP.effective_decode_tok_s(True, 10.0)  # type: ignore[arg-type]

    def test_200_tok_s_budget_curve(self) -> None:
        expected = [
            (1.0, 5.0),
            (1.6, 8.0),
            (2.0, 10.0),
            (2.2, 11.0),
            (2.5, 12.5),
            (2.8, 14.0),
            (3.0, 15.0),
        ]
        curve = CAMP.build_budget_curve()
        self.assertEqual(len(curve), len(expected))
        for row, (acc, max_ms) in zip(curve, expected):
            self.assertAlmostEqual(row["accepted_tok_per_round"], acc, places=6)
            self.assertAlmostEqual(row["max_ms_per_round"], max_ms, places=6)
            self.assertAlmostEqual(CAMP.required_max_ms_per_round(acc, 200.0), max_ms, places=6)


class TestCampaignGatesAndAttribution(unittest.TestCase):
    def test_passing_campaign_and_critical_path_attribution(self) -> None:
        campaign = _make_full_campaign()
        result = CAMP.evaluate_campaign(campaign, require_all_workloads=True)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["gate_failures"], [])
        self.assertEqual(set(result["workloads"].keys()), set(CAMP.WORKLOADS))

        code_wl = result["workloads"]["code"]
        self.assertAlmostEqual(code_wl["arm_b"]["effective_decode_tok_s"]["median"], 1000.0 * 2.4 / 10.5, places=4)
        self.assertGreater(code_wl["arm_b"]["effective_decode_tok_s"]["span"], 0.0)
        self.assertTrue(code_wl["arm_b"]["hits_200_tok_s"])

        attr = code_wl["critical_path_attribution"]
        self.assertTrue(attr["available"])
        self.assertEqual(set(attr["groups"].keys()), set(CAMP.KERNEL_GROUPS))
        self.assertEqual(attr["dominant_group_a"], "hc")
        self.assertLess(attr["groups"]["hc"]["delta_ms"], 0.0)
        # Intentional PLE I/O > 0 must NOT trigger unintended spill failure
        self.assertTrue(code_wl["gates"]["unintended_spill"]["pass"])
        self.assertEqual(code_wl["gates"]["intentional_ple_io_bytes"], 4096.0)

    def test_gate_failures(self) -> None:
        # 1. KLD > 0.006 -> fail
        c_kld = _make_full_campaign()
        c_kld["workloads"]["ja"]["gates"]["kld"] = 0.0061
        r_kld = CAMP.evaluate_campaign(c_kld)
        self.assertEqual(r_kld["verdict"], "fail")
        self.assertFalse(r_kld["workloads"]["ja"]["gates"]["kld"]["pass"])

        # 2. needle < 3 -> fail
        c_ndl = _make_full_campaign()
        c_ndl["workloads"]["needle_32k"]["gates"]["needle_passed"] = 2
        r_ndl = CAMP.evaluate_campaign(c_ndl)
        self.assertEqual(r_ndl["verdict"], "fail")
        self.assertFalse(r_ndl["workloads"]["needle_32k"]["gates"]["needle"]["pass"])

        # 3. unintended_spill_bytes > 0 -> fail
        c_spill = _make_full_campaign()
        c_spill["workloads"]["ctx_128k"]["gates"]["unintended_spill_bytes"] = 4096
        r_spill = CAMP.evaluate_campaign(c_spill)
        self.assertEqual(r_spill["verdict"], "fail")
        self.assertFalse(r_spill["workloads"]["ctx_128k"]["gates"]["unintended_spill"]["pass"])

        # 4. swap_delta_bytes != 0 -> fail
        c_swap = _make_full_campaign()
        c_swap["workloads"]["code"]["runs"][1]["swap_delta_bytes"] = 1048576
        r_swap = CAMP.evaluate_campaign(c_swap)
        self.assertEqual(r_swap["verdict"], "fail")
        self.assertFalse(r_swap["workloads"]["code"]["gates"]["swap_delta"]["pass"])

    def test_blocked_on_repeats_or_order(self) -> None:
        c_short = _make_full_campaign()
        c_short["workloads"]["ja"]["runs"] = c_short["workloads"]["ja"]["runs"][:4]  # only 2 pairs
        self.assertEqual(CAMP.evaluate_campaign(c_short)["verdict"], "blocked")

        c_order = _make_full_campaign()
        c_order["workloads"]["ja"]["runs"][2:4] = list(reversed(c_order["workloads"]["ja"]["runs"][2:4]))
        self.assertEqual(CAMP.evaluate_campaign(c_order)["verdict"], "blocked")

    def test_lane_toggle_isolation(self) -> None:
        self.assertEqual(len(CAMP.LANE_TOGGLES), 9)
        for toggle in CAMP.LANE_TOGGLES:
            envs = CAMP.build_toggle_envs([toggle])
            self.assertTrue(all(v == "0" for v in envs["A"].values()))
            self.assertEqual(envs["B"][toggle], "1")
            others = [v for k, v in envs["B"].items() if k != toggle]
            self.assertTrue(all(v == "0" for v in others))

        with self.assertRaises(ValueError):
            CAMP.build_toggle_envs(["STRATA_UNKNOWN_TOGGLE"])


class TestCampaignCLI(unittest.TestCase):
    def test_dry_run_cli_and_evaluate_json_cli(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = CAMP.main(
                [
                    "--dry-run",
                    "--repeats",
                    "3",
                    "--isolate-toggle",
                    "STRATA_GFX11_MMVQ_SUPERFUSE",
                ]
            )
        self.assertEqual(rc, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["status"], "UNMEASURED (dry-run)")
        self.assertEqual(plan["isolated_toggles_arm_b"], ["STRATA_GFX11_MMVQ_SUPERFUSE"])
        self.assertEqual(set(plan["workloads"].keys()), set(CAMP.WORKLOADS))
        self.assertEqual(plan["workloads"]["ja"]["pair_schedule"], ["AB", "BA", "AB"])

        # repeats < 3 must fail closed
        buf_bad = io.StringIO()
        with patch("sys.stdout", buf_bad):
            rc_bad = CAMP.main(["--dry-run", "--repeats", "2", "--all-toggles"])
        self.assertEqual(rc_bad, 2)
        self.assertEqual(json.loads(buf_bad.getvalue())["verdict"], "blocked")

        # --evaluate-json pass (rc=0) and fail (rc=1)
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.json"
            p_ok.write_text(json.dumps(_make_full_campaign()), encoding="utf-8")
            buf_ok = io.StringIO()
            with patch("sys.stdout", buf_ok):
                rc_ok = CAMP.main(["--evaluate-json", str(p_ok), "--require-all-workloads"])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(json.loads(buf_ok.getvalue())["verdict"], "pass")

            bad_camp = _make_full_campaign()
            bad_camp["workloads"]["ja"]["gates"]["kld"] = 0.01
            p_fail = Path(td) / "fail.json"
            p_fail.write_text(json.dumps(bad_camp), encoding="utf-8")
            buf_fail = io.StringIO()
            with patch("sys.stdout", buf_fail):
                rc_fail = CAMP.main(["--evaluate-json", str(p_fail)])
            self.assertEqual(rc_fail, 1)
            self.assertEqual(json.loads(buf_fail.getvalue())["verdict"], "fail")


class TestStaticAuditCLI(unittest.TestCase):
    def test_clean_file_passes_all_invariants(self) -> None:
        clean_cu = """
        #if defined(__HIP_PLATFORM_AMD__)
        __global__ void ok_kernel(float* out) {
            __shared__ __align__(16) float smem[256];
            float4 v = reinterpret_cast<float4*>(smem)[0];
            int x = __builtin_amdgcn_update_dpp(0, 1, 0x111, 0xf, 0xf, true);
            out[0] = v.x + static_cast<float>(x);
        }
        #endif
        bool read_toggle() {
            const char* v = std::getenv("STRATA_GFX11_HC_SUPERFUSE");
            return v != nullptr && v[0] == '1';
        }
        """
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "clean.cu"
            f.write_text(clean_cu, encoding="utf-8")
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = AUDIT.main([str(f), "--json"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["shared_align"]["summary"], "P0=0 P1=0 P2=0")
            self.assertEqual(rep["violations"], [])

    def test_detects_all_five_hazard_classes(self) -> None:
        bad_cu = """
        #ifdef __HIP_PLATFORM_AMD__
        static const bool cached = (std::getenv("STRATA_GFX11_HC_SUPERFUSE") != nullptr);
        int bad_parse() {
            int a = atoi(std::getenv("STRATA_FOO"));
            long long b = std::atoll(std::getenv("STRATA_BAR"));
            return a + static_cast<int>(b);
        }
        __global__ void bad_kernel() {
            __shared__ float unaligned_smem[128];
            float4 v = reinterpret_cast<float4*>(unaligned_smem)[0];
            int y = __builtin_amdgcn_update_dpp(0, 1, 0x111, 0xf, 0xf, false);
            int z = __builtin_amdgcn_mov_dpp(1, 0x111, 0xf, 0xf, 0);
            (void)v; (void)y; (void)z;
        }
        """
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "bad.cu"
            f.write_text(bad_cu, encoding="utf-8")
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = AUDIT.main([str(f), "--json"])
            self.assertEqual(rc, 1)
            rep = json.loads(buf.getvalue())
            self.assertFalse(rep["passed"])
            counts = rep["check_counts"]
            self.assertEqual(counts["static_const_getenv"], 1)
            self.assertEqual(counts["raw_atoi_getenv"], 2)
            self.assertEqual(counts["dpp_bound_ctrl_false"], 2)
            self.assertEqual(counts["balanced_if_endif"], 1)
            self.assertEqual(counts["shared_align"], 1)
            self.assertEqual(rep["shared_align"]["counts"]["P0"], 1)


if __name__ == "__main__":
    unittest.main()
