"""Unit tests for kernel-anvil 60-CU Shape JSON LUT & Multi-Model OS VRAM Budget Planner."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
TEMPLATE_PATH = REPO_ROOT / "configs" / "gfx1101_mix1_shape_lut.template.json"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gfx1101_shape_lut_autotuner as lut_mod  # noqa: E402


class TestShapeLUTTemplateAndValidation(unittest.TestCase):
    def test_template_json_validates_cleanly(self) -> None:
        self.assertTrue(TEMPLATE_PATH.is_file(), f"Missing template: {TEMPLATE_PATH}")
        res = lut_mod.load_runtime_lut(lut_path=TEMPLATE_PATH)
        self.assertTrue(res.loaded, f"Validation failed: {res.errors}")
        self.assertFalse(res.used_fallback)
        self.assertEqual(res.arch, "gfx1101")
        self.assertEqual(res.cu_count, 60)
        self.assertEqual(res.rocm_version, "10.2")
        self.assertEqual(res.model_signature, "qwen4-35b-a3b-mix-s")

        op_names = {s["op_name"] for s in res.shapes}
        self.assertIn("gqa.k_proj", op_names)
        self.assertIn("gqa.v_proj", op_names)
        self.assertIn("experts.gate_up", op_names)
        self.assertIn("experts.down_proj", op_names)
        self.assertIn("dense.q_proj", op_names)
        self.assertIn("dense.o_proj", op_names)

        # Verify GQA N=1024 lookup succeeds
        gqa_launch = res.lookup_launch(op_name="gqa.k_proj", n=1024, k=2048, m=1)
        self.assertIn(gqa_launch["nwarps"], lut_mod.VALID_NWARPS)
        self.assertIn(gqa_launch["rows_per_block"], lut_mod.VALID_ROWS_PER_BLOCK)
        self.assertIn(gqa_launch["split_k"], lut_mod.VALID_SPLIT_K)

    def test_env_var_loading_and_missing_file_fallback(self) -> None:
        # Valid env var load
        res = lut_mod.load_runtime_lut(
            env={lut_mod.ENV_LUT_PATH: str(TEMPLATE_PATH)}
        )
        self.assertTrue(res.loaded)
        self.assertFalse(res.used_fallback)

        # Unset env var -> safe fallback
        res_unset = lut_mod.load_runtime_lut(env={})
        self.assertFalse(res_unset.loaded)
        self.assertTrue(res_unset.used_fallback)
        self.assertIn("env_unset", res_unset.fallback_reason or "")
        self.assertEqual(res_unset.lookup_launch(op_name="gqa.k_proj"), lut_mod.DEFAULT_LAUNCH)

        # Missing file -> safe fallback
        res_missing = lut_mod.load_runtime_lut(
            env={lut_mod.ENV_LUT_PATH: "/nonexistent/path/lut.json"}
        )
        self.assertFalse(res_missing.loaded)
        self.assertTrue(res_missing.used_fallback)
        self.assertIn("file_not_found", res_missing.fallback_reason or "")

    def test_arch_and_cu_mismatch_safe_fallback(self) -> None:
        template_data = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmpdir:
            # Arch mismatch: gfx1100 (RX 7900 XTX, 96 CUs) instead of gfx1101
            bad_arch = dict(template_data)
            bad_arch["arch"] = "gfx1100"
            bad_arch_path = Path(tmpdir) / "gfx1100_lut.json"
            bad_arch_path.write_text(json.dumps(bad_arch), encoding="utf-8")

            res = lut_mod.load_runtime_lut(lut_path=bad_arch_path)
            self.assertFalse(res.loaded)
            self.assertTrue(res.used_fallback)
            self.assertIn("arch_mismatch", res.fallback_reason or "")
            self.assertEqual(res.defaults, lut_mod.DEFAULT_LAUNCH)

            # CU count mismatch: 96 instead of 60
            bad_cu = dict(template_data)
            bad_cu["cu_count"] = 96
            bad_cu_path = Path(tmpdir) / "bad_cu_lut.json"
            bad_cu_path.write_text(json.dumps(bad_cu), encoding="utf-8")

            res_cu = lut_mod.load_runtime_lut(lut_path=bad_cu_path)
            self.assertFalse(res_cu.loaded)
            self.assertTrue(res_cu.used_fallback)
            self.assertIn("cu_count_mismatch", res_cu.fallback_reason or "")


class Test60CUTailEffectAndSearchSpace(unittest.TestCase):
    def test_64_wg_tail_effect_detection_and_recommendations(self) -> None:
        # 64 WG -> 64 / 60 = 1.07 WG/CU, 64 % 60 = 4 (in 1..20), 64 < 180 -> Tail Effect
        report = lut_mod.classify_60cu_tail_effect(
            grid_x=64, cu_count=60, rows_per_block=8, split_k=1
        )
        self.assertTrue(report.is_tail_effect)
        self.assertEqual(report.classification, "tail_effect")
        self.assertAlmostEqual(report.wg_per_cu, 1.0667, places=3)
        self.assertEqual(round(report.wg_per_cu, 2), 1.07)
        self.assertEqual(report.remainder, 4)
        self.assertEqual(report.recommended_rows_per_block, 4)
        self.assertEqual(report.recommended_split_k, 2)
        self.assertEqual(report.target_workgroups, 120)
        self.assertTrue(
            any("split_k=2" in r for r in report.recommendations),
            f"Expected split_k=2 recommendation, got {report.recommendations}",
        )
        self.assertTrue(
            any("rows_per_block" in r for r in report.recommendations),
            f"Expected rows_per_block halving recommendation, got {report.recommendations}",
        )

    def test_tail_effect_boundaries(self) -> None:
        # Exact multiples of 60 are balanced
        for wg in (60, 120, 180):
            rep = lut_mod.classify_60cu_tail_effect(grid_x=wg)
            self.assertFalse(rep.is_tail_effect)
            self.assertEqual(rep.classification, "balanced")
            self.assertEqual(rep.wave_efficiency, 1.0)

        # 128 WG (128 % 60 = 8 in 1..20, 128 < 180) -> tail effect
        rep_128 = lut_mod.classify_60cu_tail_effect(grid_x=128)
        self.assertTrue(rep_128.is_tail_effect)
        self.assertEqual(rep_128.target_workgroups, 180)

        # 184 WG (>= 180) -> amortized across 4 waves, not severe tail effect
        rep_184 = lut_mod.classify_60cu_tail_effect(grid_x=184)
        self.assertFalse(rep_184.is_tail_effect)

    def test_candidate_search_space_coverage(self) -> None:
        cands = lut_mod.generate_candidate_space(n=1024, k=2048)
        # 3 nwarps * 4 rows_per_block * 3 split_k = 36
        self.assertEqual(len(cands), 36)
        self.assertEqual({c.nwarps for c in cands}, {2, 4, 8})
        self.assertEqual({c.rows_per_block for c in cands}, {1, 2, 4, 8})
        self.assertEqual({c.split_k for c in cands}, {1, 2, 4})

        # Top ranked candidate must not suffer from Tail Effect
        self.assertFalse(cands[0].is_tail_effect)

        # Filtered space excludes all tail-effect candidates
        filtered = lut_mod.generate_candidate_space(
            n=1024, k=2048, filter_tail_effect=True
        )
        self.assertTrue(len(filtered) > 0)
        self.assertTrue(all(not c.is_tail_effect for c in filtered))


class TestMultiModelOSBudgetPlanner(unittest.TestCase):
    # Cap update from commit 2a76d38 / docs/NEXT_ACTION.md:
    # ubuntu_2404_headless safe cap 15,360 -> 15,872 MiB (display stays 14,848 MiB),
    # so headless headroom over display is +1,024 MiB.
    OS_CAPS = {
        "ubuntu_2404_display": 14848,
        "ubuntu_2404_headless": 15872,
        "windows_11_wddm": 14336,
    }

    def test_os_profile_safe_caps(self) -> None:
        for name, expected_safe in self.OS_CAPS.items():
            self.assertEqual(lut_mod.OS_PROFILES[name].vram_safe_mib, expected_safe)

    def test_mix_s_across_all_three_os_profiles(self) -> None:
        for os_name, expected_safe in self.OS_CAPS.items():
            plan = lut_mod.plan_mix_s_budget(os_name, context_k=128)
            self.assertEqual(plan.vram_safe_mib, expected_safe)
            self.assertEqual(plan.zero_ssd_status, "0-SSD")
            self.assertEqual(plan.placement, "100%_vram_core_plus_ram_ple")
            self.assertFalse(plan.spill_warning)
            self.assertAlmostEqual(plan.vram_weights_mib, 12.437 * 1024, places=1)
            self.assertEqual(plan.ram_weights_gib, 14.31)
            self.assertGreater(plan.vram_headroom_mib, 0)
            self.assertGreater(plan.ram_headroom_gib, 0)

        # Verify Ubuntu headless has +1024 MiB headroom over display, and display has +512 MiB over Win11 WDDM
        p_win = lut_mod.plan_mix_s_budget("windows_11_wddm", context_k=128)
        p_disp = lut_mod.plan_mix_s_budget("ubuntu_2404_display", context_k=128)
        p_head = lut_mod.plan_mix_s_budget("ubuntu_2404_headless", context_k=128)
        self.assertAlmostEqual(p_disp.vram_headroom_mib - p_win.vram_headroom_mib, 512.0, places=1)
        self.assertAlmostEqual(p_head.vram_headroom_mib - p_disp.vram_headroom_mib, 1024.0, places=1)

    def test_qwen4_flash_across_all_three_os_profiles(self) -> None:
        for os_name in self.OS_CAPS:
            # <= 42 GiB -> 0-SSD hybrid VRAM + DDR5 RAM
            plan_ok = lut_mod.plan_qwen4_flash_budget(os_name, total_model_gib=40.0)
            self.assertEqual(plan_ok.zero_ssd_status, "0-SSD")
            self.assertEqual(plan_ok.placement, "hybrid_vram_ddr5_ram")

            plan_edge = lut_mod.plan_qwen4_flash_budget(os_name, total_model_gib=42.0)
            self.assertEqual(plan_edge.zero_ssd_status, "0-SSD")

            # > 44 GiB -> pragmatic 0-SSD relaxation required
            plan_big = lut_mod.plan_qwen4_flash_budget(os_name, total_model_gib=46.0)
            self.assertEqual(plan_big.zero_ssd_status, "PRAGMATIC_RELAXATION")
            self.assertEqual(plan_big.placement, "hybrid_vram_ddr5_plus_nvme_streaming")
            self.assertTrue(len(plan_big.warnings) >= 1)

    def test_dense_27b_across_all_three_os_profiles(self) -> None:
        for os_name in self.OS_CAPS:
            # <= 12.2 GiB -> 100% VRAM resident, no spill warning
            plan_fit = lut_mod.plan_dense_27b_budget(
                os_name, weights_gib=12.2, quant_label="IQ3_M"
            )
            self.assertEqual(plan_fit.placement, "100%_vram")
            self.assertEqual(plan_fit.zero_ssd_status, "0-SSD")
            self.assertFalse(plan_fit.spill_warning)
            self.assertEqual(plan_fit.ram_weights_gib, 0.0)

            # Q4_K_M (~16.0 GiB) -> VRAM + RAM spill warning
            plan_spill = lut_mod.plan_dense_27b_budget(
                os_name, weights_gib=16.0, quant_label="Q4_K_M"
            )
            self.assertEqual(plan_spill.placement, "vram_with_ram_spill")
            self.assertTrue(plan_spill.spill_warning)
            self.assertGreater(plan_spill.ram_weights_gib, 0.0)
            self.assertTrue(
                any("SPILL WARNING" in w for w in plan_spill.warnings),
                f"Missing spill warning: {plan_spill.warnings}",
            )

    def test_full_matrix_covers_all_os_and_models(self) -> None:
        matrix = lut_mod.build_full_budget_matrix()
        self.assertEqual(len(matrix), 15)  # 3 OS * 5 scenarios (3 model classes)
        self.assertEqual({p.os_profile for p in matrix}, set(self.OS_CAPS.keys()))
        self.assertEqual(
            {p.model_class for p in matrix}, {"mix-s", "qwen4_flash", "dense_27b"}
        )


if __name__ == "__main__":
    unittest.main()
