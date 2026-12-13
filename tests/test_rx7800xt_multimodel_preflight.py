"""Unit tests for tools/rx7800xt_multimodel_preflight.py."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import rx7800xt_multimodel_preflight as preflight  # noqa: E402


class TestRx7800XtMultiModelPreflight(unittest.TestCase):
    def test_qwen4_35b_mix_s_passes_strict_zero_ssd_on_all_os_profiles(self) -> None:
        prof = preflight.BUILTIN_PROFILES["qwen4-35b-a3b-mix-s"]
        for os_prof, expected_ceil in (
            ("ubuntu_2404_display", 14848),
            ("ubuntu_2404_headless", 15360),
            ("windows_11_wddm", 14336),
        ):
            res = preflight.evaluate_budget(prof, os_profile=os_prof)
            self.assertEqual(res.status, "PASS", f"failed on {os_prof}: {res.reasons}")
            self.assertEqual(res.vram_safe_ceiling_mib, expected_ceil)
            self.assertTrue(res.zero_ssd_maintained)
            self.assertGreaterEqual(res.vram_margin_mib, 0)

    def test_qwen4_flash_moe_ramfit_passes_with_zero_ssd_and_recommends_iommu_thp(self) -> None:
        prof = preflight.BUILTIN_PROFILES["qwen4-flash-moe-ramfit"]
        res = preflight.evaluate_budget(prof, os_profile="ubuntu_2404_display")
        self.assertEqual(res.status, "PASS")
        self.assertTrue(res.zero_ssd_maintained)
        self.assertTrue(any("iommu=pt" in rec for rec in res.recommendations))

    def test_qwen4_flash_moe_nvme_streaming_vs_strict_zero_ssd(self) -> None:
        prof = preflight.BUILTIN_PROFILES["qwen4-flash-moe-nvme"]
        res_relaxed = preflight.evaluate_budget(prof, os_profile="ubuntu_2404_display")
        self.assertEqual(res_relaxed.status, "PASS_WITH_NVME_STREAMING")
        self.assertFalse(res_relaxed.zero_ssd_maintained)

        res_strict = preflight.evaluate_budget(
            prof, os_profile="ubuntu_2404_display", allow_nvme_streaming=False
        )
        self.assertEqual(res_strict.status, "REJECT")

    def test_27b_dense_3bpw_passes_and_q4km_is_rejected(self) -> None:
        dense_ok = preflight.evaluate_budget(
            preflight.BUILTIN_PROFILES["27b-dense-3bpw"],
            os_profile="ubuntu_2404_display",
        )
        self.assertEqual(dense_ok.status, "PASS")
        self.assertTrue(dense_ok.zero_ssd_maintained)

        dense_q4 = preflight.evaluate_budget(
            preflight.BUILTIN_PROFILES["27b-dense-q4km"],
            os_profile="ubuntu_2404_headless",
        )
        self.assertEqual(dense_q4.status, "REJECT")
        self.assertTrue(any("10-15 tok/s" in r for r in dense_q4.reasons))

    def test_headless_cable_swap_unlocks_512mib_boundary_case(self) -> None:
        # 12.2 GiB 27B Dense + 2.6 GiB KV = 14.8 GiB = 15,155 MiB
        # Exceeds ubuntu_2404_display (14,848 MiB) by 307 MiB, fits ubuntu_2404_headless (15,360 MiB)
        tight_dense = preflight.ModelBudgetProfile(
            name="27b-dense-3.5bpw-longkv",
            model_class="dense",
            vram_weights_gib=12.20,
            kv_cache_gib=2.60,
            ram_weights_gib=0.0,
            zero_ssd_policy="strict",
            quant_note="3.5 bpw + 2.6 GiB KV",
        )
        disp = preflight.evaluate_budget(tight_dense, os_profile="ubuntu_2404_display")
        self.assertEqual(disp.status, "REJECT")
        self.assertTrue(any("ubuntu_2404_headless" in rec for rec in disp.recommendations))

        headless = preflight.evaluate_budget(tight_dense, os_profile="ubuntu_2404_headless")
        self.assertEqual(headless.status, "PASS")
        self.assertEqual(headless.vram_safe_ceiling_mib, 15360)

    def test_dense_ram_offload_rejected_even_when_vram_fits(self) -> None:
        bad_dense = preflight.ModelBudgetProfile(
            name="dense-partial-ram",
            model_class="dense",
            vram_weights_gib=10.0,
            kv_cache_gib=1.0,
            ram_weights_gib=4.0,
            zero_ssd_policy="strict",
            quant_note="invalid partial RAM offload for Dense",
        )
        res = preflight.evaluate_budget(bad_dense, os_profile="ubuntu_2404_display")
        self.assertEqual(res.status, "REJECT")

    def test_cli_json_output_and_exit_codes(self) -> None:
        script = REPO_ROOT / "tools" / "rx7800xt_multimodel_preflight.py"
        ok = subprocess.run(
            [sys.executable, str(script), "--profile", "27b-dense-3bpw", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        data = json.loads(ok.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["zero_ssd_maintained"])

        rej = subprocess.run(
            [sys.executable, str(script), "--profile", "27b-dense-q4km", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(rej.returncode, 2)
        rej_data = json.loads(rej.stdout)
        self.assertEqual(rej_data["status"], "REJECT")


if __name__ == "__main__":
    unittest.main()
