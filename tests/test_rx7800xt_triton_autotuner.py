#!/usr/bin/env python3
"""Unit tests for tools/triton_gfx1101_autotuner.py (Phase 9 Item 3).

Covers:
- RDNA3 gfx1101 hardware constraints (60 CU / 30 WGP, Wave32, 32 KiB LDS/CU,
  64 KiB/WGP, 64 MiB MALL, 624/510 GB/s, 74.6/67.1 TFLOPS @ 212W PPT)
- All 4 kernel search spaces (NemoChonk DSA + MXFP4 MoE, Qwen4 GDN + IQ3 MoE)
- Pruner invariants (LDS <= 32768, Wave32 alignment, num_warps <= 16,
  register_spill_risk rejection)
- CLI --dry-run, --out-json, determinism, and JSON schema round-trip validation
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import triton_gfx1101_autotuner as tuner  # noqa: E402


class TestGfx1101HardwareConstraints(unittest.TestCase):
    """Verify RDNA3 gfx1101 hardware constants and roofline scaling."""

    def test_rx7800xt_hardware_constants(self) -> None:
        hw = tuner.DEFAULT_HW
        self.assertEqual(hw.arch, "gfx1101")
        self.assertEqual(hw.num_cu, 60)
        self.assertEqual(hw.num_wgp, 30)
        self.assertEqual(hw.wave_size, 32)
        self.assertEqual(hw.lds_bytes_per_cu, 65536)
        self.assertEqual(hw.lds_bytes_per_wgp, 131072)
        self.assertEqual(hw.mall_bytes, 64 * 1024 * 1024)
        self.assertAlmostEqual(hw.hbm_peak_gbps, 624.0, places=3)
        self.assertAlmostEqual(hw.hbm_sustained_gbps, 510.0, places=3)
        self.assertAlmostEqual(hw.fp16_tflops_peak, 74.6, places=3)
        self.assertAlmostEqual(hw.fp16_tflops_ppt212w, 67.1, places=3)
        self.assertEqual(hw.max_warps_per_workgroup, 16)
        self.assertEqual((hw.wmma_m, hw.wmma_n, hw.wmma_k), (16, 16, 16))

    def test_effective_tflops_ppt_scaling(self) -> None:
        hw = tuner.DEFAULT_HW
        self.assertAlmostEqual(hw.effective_tflops(212.0), 67.1, places=3)
        self.assertLess(hw.effective_tflops(180.0), 67.1)
        self.assertLessEqual(hw.effective_tflops(300.0), hw.fp16_tflops_peak)
        with self.assertRaises(ValueError):
            hw.effective_tflops(0.0)


class TestFourKernelSpaces(unittest.TestCase):
    """Verify all 4 NemoChonk + Qwen4 kernel specifications and tuning results."""

    def test_all_four_kernel_names_present(self) -> None:
        specs = tuner.get_kernel_specs()
        expected = {
            "nemochonk_dsa_sparse_mqa",
            "nemochonk_mxfp4_moe_wmma",
            "qwen4_gdn_chunk_prefill",
            "qwen4_iq3_moe_wmma",
        }
        self.assertEqual(set(specs.keys()), expected)

    def test_nemochonk_dsa_sparse_mqa_metadata_and_tuning(self) -> None:
        res = tuner.autotune_kernel("nemochonk_dsa_sparse_mqa")
        meta = res["spec"]["metadata"]
        self.assertEqual(res["spec"]["model_family"], "nemochonk")
        self.assertEqual(meta["dsa_layers"], 8)
        self.assertEqual(meta["top_k"], 2048)
        self.assertEqual(meta["cache_layout"], "NORMAL")
        self.assertEqual(meta["vllm_sparse_indexer_max_logits_mb"], 256)
        self.assertEqual(
            meta["env_vars"]["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"], "256"
        )
        self.assertLessEqual(res["best_config"]["lds_bytes"], 65536)
        self.assertGreater(res["search_stats"]["valid_candidates"], 0)
        self.assertGreater(res["search_stats"]["pruned_candidates"], 0)

    def test_nemochonk_mxfp4_moe_wmma_dual_regimes_and_dlc(self) -> None:
        res = tuner.autotune_kernel("nemochonk_mxfp4_moe_wmma", regime="auto")
        meta = res["spec"]["metadata"]
        self.assertEqual(res["spec"]["model_family"], "nemochonk")
        self.assertEqual(meta["num_experts"], 512)
        self.assertEqual(meta["top_k_experts"], 10)
        self.assertEqual(meta["shared_experts"], 1)
        self.assertEqual(meta["skinny_m_threshold"], 5)
        self.assertEqual(meta["wmma_m_threshold"], 16)
        self.assertEqual(meta["wmma_shape"], [16, 16, 16])
        self.assertFalse(meta["bf16_hbm_materialization"])
        self.assertEqual(meta["dlc"], 1)
        self.assertTrue(meta["mall_bypass"])

        # Both M<=5 skinny and M>=16 WMMA regimes must have tuned optimal configs
        regimes = res["regime_best_configs"]
        self.assertIn("skinny_m_le_5", regimes)
        self.assertIn("wmma_m_ge_16", regimes)
        self.assertEqual(regimes["skinny_m_le_5"]["config"]["dlc"], 1)
        self.assertEqual(regimes["wmma_m_ge_16"]["config"]["dlc"], 1)
        self.assertEqual(
            regimes["wmma_m_ge_16"]["config"]["BLOCK_M"] % 16, 0
        )

    def test_qwen4_gdn_chunk_prefill_xor_swizzle_and_lds(self) -> None:
        res = tuner.autotune_kernel("qwen4_gdn_chunk_prefill")
        meta = res["spec"]["metadata"]
        self.assertEqual(res["spec"]["model_family"], "qwen4")
        self.assertEqual(meta["lds_swizzle"], "xor")
        self.assertEqual(meta["lds_budget_bytes"], 32768)
        self.assertEqual(res["best_config"]["config"]["lds_swizzle"], "xor")
        self.assertLessEqual(res["best_config"]["lds_bytes"], 65536)

    def test_qwen4_iq3_moe_wmma_persistent_and_dlc(self) -> None:
        res = tuner.autotune_kernel("qwen4_iq3_moe_wmma")
        meta = res["spec"]["metadata"]
        self.assertEqual(res["spec"]["model_family"], "qwen4")
        self.assertEqual(meta["persistent_workgroups"], 60)
        self.assertTrue(meta["grouped_wmma"])
        self.assertEqual(meta["dlc"], 1)
        self.assertTrue(meta["mall_bypass"])
        self.assertEqual(res["best_config"]["config"]["dlc"], 1)
        self.assertLessEqual(res["best_config"]["lds_bytes"], 65536)


class TestRDNA3PrunerInvariants(unittest.TestCase):
    """Verify LDS <= 32768, Wave32 alignment, num_warps <= 16, and spill pruning."""

    def test_all_valid_configs_obey_rdna3_invariants(self) -> None:
        specs = tuner.get_kernel_specs()
        for kname, spec in specs.items():
            raw = tuner.build_search_space(kname, regime="auto")
            valid, pruned = tuner.prune_search_space(spec, raw)
            self.assertGreater(len(valid), 0, f"{kname} should have valid configs")
            self.assertGreater(len(pruned), 0, f"{kname} should prune invalid configs")

            for cfg, lds_bytes, est_vgprs in valid:
                self.assertLessEqual(
                    lds_bytes,
                    65536,
                    f"{kname}: valid config exceeded 64 KiB LDS ({lds_bytes})",
                )
                self.assertEqual(cfg.wave_size, 32)
                self.assertEqual(cfg.threads_per_block % 32, 0)
                self.assertEqual(cfg.BLOCK_N % 32, 0)
                self.assertEqual(cfg.BLOCK_K % 32, 0)
                self.assertEqual((cfg.BLOCK_M * cfg.BLOCK_N) % 32, 0)
                self.assertGreaterEqual(cfg.num_warps, 1)
                self.assertLessEqual(cfg.num_warps, 16)
                self.assertFalse(
                    tuner.check_register_spill_risk(est_vgprs, cfg),
                    f"{kname}: valid config had register spill risk",
                )

    def test_pruner_rejects_lds_over_32kib(self) -> None:
        spec = tuner.get_kernel_specs()["qwen4_gdn_chunk_prefill"]
        oversized = tuner.KernelTuningConfig(
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=64,
            num_warps=8,
            num_stages=3,
            waves_per_eu=2,
            lds_swizzle="xor",
        )
        ok, lds_bytes, _, _, reasons = tuner.validate_config_rdna3(spec, oversized)
        self.assertFalse(ok)
        self.assertGreater(lds_bytes, 65536)
        self.assertTrue(any(r.startswith("lds_exceeds_32kib") for r in reasons))

    def test_pruner_rejects_non_wave32_configs(self) -> None:
        spec = tuner.get_kernel_specs()["nemochonk_dsa_sparse_mqa"]
        bad_wave = tuner.KernelTuningConfig(
            BLOCK_M=32,
            BLOCK_N=64,
            BLOCK_K=32,
            num_warps=4,
            num_stages=2,
            waves_per_eu=2,
            wave_size=64,
        )
        ok, _, _, _, reasons = tuner.validate_config_rdna3(spec, bad_wave)
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("non_wave32_size") for r in reasons))

        bad_bn = tuner.KernelTuningConfig(
            BLOCK_M=32,
            BLOCK_N=48,
            BLOCK_K=32,
            num_warps=4,
            num_stages=2,
            waves_per_eu=2,
            wave_size=32,
        )
        ok2, _, _, _, reasons2 = tuner.validate_config_rdna3(spec, bad_bn)
        self.assertFalse(ok2)
        self.assertTrue(any(r.startswith("non_wave32_block_n") for r in reasons2))

    def test_pruner_rejects_num_warps_over_16(self) -> None:
        spec = tuner.get_kernel_specs()["nemochonk_mxfp4_moe_wmma"]
        bad_warps = tuner.KernelTuningConfig(
            BLOCK_M=32,
            BLOCK_N=64,
            BLOCK_K=32,
            num_warps=20,
            num_stages=2,
            waves_per_eu=2,
            dlc=1,
            regime="wmma_m_ge_16",
        )
        ok, _, _, _, reasons = tuner.validate_config_rdna3(spec, bad_warps)
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("invalid_num_warps") for r in reasons))

    def test_pruner_rejects_register_spill_risk(self) -> None:
        spec = tuner.get_kernel_specs()["qwen4_iq3_moe_wmma"]
        # Huge accumulator per thread (128*256 / 128 threads = 256 VGPRs + overhead)
        spill_cfg = tuner.KernelTuningConfig(
            BLOCK_M=128,
            BLOCK_N=256,
            BLOCK_K=32,
            num_warps=4,
            num_stages=1,
            waves_per_eu=4,
            dlc=1,
        )
        ok, _, est_vgprs, spill_risk, reasons = tuner.validate_config_rdna3(
            spec, spill_cfg
        )
        self.assertFalse(ok)
        self.assertTrue(spill_risk)
        self.assertGreater(est_vgprs, tuner.DEFAULT_HW.safe_vgpr_spill_limit)
        self.assertTrue(any(r.startswith("register_spill_risk") for r in reasons))


class TestCliAndJsonSchemaRoundTrip(unittest.TestCase):
    """Verify CLI --dry-run, --out-json, determinism, and schema round-trip."""

    def test_cli_dry_run_and_deterministic_json_roundtrip(self) -> None:
        script = REPO_ROOT / "tools" / "triton_gfx1101_autotuner.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            out1 = pathlib.Path(tmpdir) / "cache1.json"
            out2 = pathlib.Path(tmpdir) / "nested" / "cache2.json"

            proc1 = subprocess.run(
                [sys.executable, str(script), "--dry-run", "--out-json", str(out1)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, proc1.stderr)
            self.assertTrue(out1.is_file())

            proc2 = subprocess.run(
                [sys.executable, str(script), "--dry-run", "--out-json", str(out2)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertTrue(out2.is_file())

            # Byte-identical deterministic JSON export
            raw1 = out1.read_text(encoding="utf-8")
            raw2 = out2.read_text(encoding="utf-8")
            self.assertEqual(raw1, raw2)

            # Schema round-trip load + validation
            loaded = tuner.load_tuning_cache(out1)
            self.assertEqual(loaded["schema_version"], tuner.SCHEMA_VERSION)
            self.assertEqual(loaded["mode"], "dry_run")
            self.assertEqual(
                set(loaded["kernels"].keys()), set(tuner.ALL_KERNEL_NAMES)
            )
            # Launcher env consumable by strata-nemochonk & Qwen4 launchers
            env = loaded["launcher_env"]
            self.assertEqual(env["ROCM_ARCH"], "gfx1101")
            self.assertEqual(env["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"], "256")
            self.assertEqual(env["NEMOCHONK_DSA_CACHE_LAYOUT"], "NORMAL")
            self.assertEqual(env["NEMOCHONK_MOE_DLC"], "1")
            self.assertEqual(env["QWEN4_GDN_LDS_SWIZZLE"], "xor")
            self.assertEqual(env["QWEN4_MOE_DLC"], "1")

            # Verify each kernel best_config exposes all 6 required tuning keys
            required_keys = {
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_K",
                "num_warps",
                "num_stages",
                "waves_per_eu",
            }
            for kname, entry in loaded["kernels"].items():
                self.assertTrue(
                    required_keys.issubset(entry["best_config"]["config"].keys()),
                    f"{kname} missing tuning keys",
                )

    def test_validate_tuning_cache_detects_tampering(self) -> None:
        payload = tuner.run_autotuner()
        tuner.validate_tuning_cache(payload)

        tampered = json.loads(json.dumps(payload))
        tampered["kernels"]["qwen4_gdn_chunk_prefill"]["best_config"]["lds_bytes"] = 131072
        with self.assertRaises(ValueError):
            tuner.validate_tuning_cache(tampered)

    def test_cli_subset_kernels_and_unknown_kernel_error(self) -> None:
        rc_ok = tuner.main(["--dry-run", "--kernels", "qwen4_gdn_chunk_prefill", "--json-stdout"])
        self.assertEqual(rc_ok, 0)

        rc_bad = tuner.main(["--dry-run", "--kernels", "nonexistent_kernel"])
        self.assertEqual(rc_bad, 2)

    def test_live_mode_fails_cleanly_without_rocm_triton(self) -> None:
        if tuner.TRITON_AVAILABLE and tuner.TORCH_AVAILABLE and tuner.ROCM_AVAILABLE:
            self.skipTest("Running on live ROCm host")
        rc = tuner.main(["--live", "--kernels", "nemochonk_dsa_sparse_mqa"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
