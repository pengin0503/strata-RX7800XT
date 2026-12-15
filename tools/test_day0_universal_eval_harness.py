#!/usr/bin/env python3
"""Unit tests for tools/day0_universal_eval_harness.py (stdlib unittest, CI-mockable)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import day0_universal_eval_harness as harness
import verify_kld_gate as kld_mod
import power_trace_summary as telem_mod


class _FakeMemoryProbe(harness.Win11SystemMemoryProbe):
    """Deterministic OS memory probe mock for cross-platform CI."""

    def __init__(self, ram_mib: Optional[float], pagefile_pct: Optional[float]) -> None:
        self._ram_mib = ram_mib
        self._pf_pct = pagefile_pct

    def sample_ram_and_pagefile(self) -> Tuple[Optional[float], Optional[float]]:
        return self._ram_mib, self._pf_pct


class _FakeHWiNFOReader:
    """Deterministic HWiNFO64 Shared Memory reader mock for live sampling tests."""

    def __init__(self, samples: List[telem_mod.PowerSample]) -> None:
        self._samples = list(samples)
        self._idx = 0
        self.closed = False

    def read_once(self) -> telem_mod.PowerSample:
        s = self._samples[min(self._idx, len(self._samples) - 1)]
        self._idx += 1
        return s

    def close(self) -> None:
        self.closed = True


class TestModelAgnosticRoofline(unittest.TestCase):
    def test_qwen4_moe_and_gemma5_dense_ceilings(self) -> None:
        # 1. Qwen4-35B-A3B MoE (2298.2 MB/tok, 5.71 GFLOPs/tok, MTP AL=2.05)
        qwen = harness.MODEL_PRESETS["qwen4-35b-a3b-iq3xxs"]
        meas_q = harness.BenchmarkMeasurement(decode_tok_s=220.0, prefill_tok_s=6200.0, tokens_out=1000)
        res_q = harness.evaluate_roofline(qwen, meas_q)

        self.assertEqual(res_q["hardware"]["peak_bw_gb_s"], 624.0)
        self.assertEqual(res_q["hardware"]["fp16_wmma_peak_tflops"], 74.6)
        self.assertAlmostEqual(res_q["decode"]["ar_peak_ceiling_tok_s"], 624000.0 / 2298.2, places=1)
        self.assertAlmostEqual(res_q["prefill"]["peak_wmma_ceiling_tok_s"], 74600.0 / 5.71, places=1)
        self.assertEqual(res_q["model_workload"]["decode_regime"], "memory_bandwidth_bound")
        self.assertGreater(res_q["prefill"]["achieved_tflops"], 35.0)

        # 2. Gemma 5 27B Dense (pure parametric calculation without override)
        gemma = harness.MODEL_PRESETS["gemma5-27b-q4km"]
        expected_weight_mb = (27.0 * 1e9 * (4.85 / 8.0)) / 1e6
        expected_kv_mb = (32768 * 131072.0 * 0.25) / 1e6
        expected_total_mb = expected_weight_mb + expected_kv_mb + 120.0
        self.assertAlmostEqual(gemma.decode_traffic_mb_per_tok(), expected_total_mb, places=2)
        self.assertAlmostEqual(gemma.prefill_gflops_per_tok(), 54.0, places=3)

        meas_g = harness.BenchmarkMeasurement(decode_tok_s=28.0, prefill_tok_s=950.0, tokens_out=512)
        res_g = harness.evaluate_roofline(gemma, meas_g)
        expected_bw = (28.0 * expected_total_mb) / 1000.0
        self.assertAlmostEqual(res_g["decode"]["achieved_bw_gb_s"], expected_bw, places=1)
        self.assertAlmostEqual(res_g["decode"]["peak_bw_util_pct"], (expected_bw / 624.0) * 100.0, places=1)
        self.assertAlmostEqual(res_g["prefill"]["achieved_tflops"], (950.0 * 54.0) / 1000.0, places=2)

    def test_text_benchmark_stdout_and_custom_json_profile(self) -> None:
        meas = harness.parse_benchmark_output(
            "decode: 132.4 tok/s | prefill: 4850.0 tok/s | tokens_out=512",
            elapsed_s=3.87,
        )
        self.assertAlmostEqual(meas.decode_tok_s, 132.4)
        self.assertAlmostEqual(meas.prefill_tok_s, 4850.0)
        self.assertEqual(meas.tokens_out, 512)


class TestPowerTelemetryAnd31JpyCost(unittest.TestCase):
    def test_tok_per_j_and_31_jpy_per_kwh_exact_math(self) -> None:
        # 212W GPU + 45W CPU + 35W base = 292W DC -> 292 / 0.90 = 324.444... W AC
        # Over 10 seconds: GPU energy = 2120 J, Sys AC energy = 3244.444... J
        # 1000 output tokens -> GPU tok/J = 1000 / 2120 = 0.4717, GPU J/tok = 2.12
        # GPU kWh / 1M tok = 2.12 / 3.6 = 0.5889 kWh -> * 31 JPY/kWh = 18.26 JPY / 1M tok
        samples = harness.build_synthetic_samples(gpu_w=212.0, duration_s=10.0, cpu_pkg_w=45.0)
        meas = harness.BenchmarkMeasurement(decode_tok_s=100.0, prefill_tok_s=4000.0, tokens_out=1000, duration_s=10.0)
        res = harness.evaluate_power_telemetry(samples, meas, telemetry_source="synthetic", yen_per_kwh=31.0)
        eff = res["efficiency"]

        self.assertAlmostEqual(eff["gpu_energy_j"], 2120.0, places=1)
        self.assertAlmostEqual(eff["gpu_tok_per_j"], 1000.0 / 2120.0, places=3)
        self.assertAlmostEqual(eff["gpu_j_per_tok"], 2.12, places=3)
        self.assertAlmostEqual(eff["gpu_yen_per_1m_out_tok"], (2.12 / 3.6) * 31.0, places=1)
        self.assertAlmostEqual(eff["sys_ac_tok_per_j"], 1000.0 / ((292.0 / 0.90) * 10.0), places=3)
        self.assertGreater(eff["sys_ac_yen_per_1m_out_tok"], eff["gpu_yen_per_1m_out_tok"])

    def test_retired_live_sampler_does_not_run_benchmark(self) -> None:
        def unexpected_benchmark(*_args, **_kwargs):
            self.fail("benchmark must not run when live telemetry is unavailable")

        rc = harness.main(
            ["--preset", "qwen4-35b-a3b-iq3xxs", "--live-hwinfo-sm2", "--bench-cmd", "unused"],
            bench_runner=unexpected_benchmark,
        )
        self.assertEqual(rc, 2)

    def test_archived_hwinfo_csv_still_integrates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "historic.csv"
            path.write_text(
                "Date,Time,GPU Total Board Power [W],CPU Package Power [W]\n"
                "07.12.2026,12:00:00,100,30\n"
                "07.12.2026,12:00:02,200,30\n",
                encoding="ascii",
            )
            rows = telem_mod.load_hwinfo_csv(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(telem_mod.integrate_trapezoid_j(rows, lambda row: row.gpu_effective_w), 300)

    def test_adlx_json_and_csv_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adlx_json = root / "adlx.json"
            adlx_json.write_text(
                json.dumps(
                    {
                        "samples": [
                            {"timestamp_s": 0.0, "gpu_total_board_power_w": 200.0, "cpu_power_w": 40.0, "vram_used_gib": 13.5, "pagefile_pct": 1.0},
                            {"timestamp_s": 5.0, "gpu_total_board_power_w": 220.0, "cpu_power_w": 50.0, "vram_used_gib": 14.0, "pagefile_pct": 1.2},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            samples_j = harness.load_adlx_json(adlx_json)
            self.assertEqual(len(samples_j), 2)
            self.assertAlmostEqual(samples_j[0].tbp_w or 0.0, 200.0)
            self.assertAlmostEqual(samples_j[1].vram_used_mib or 0.0, 14.0 * 1024.0)

            adlx_csv = root / "adlx.csv"
            adlx_csv.write_text(
                "timestamp_s,GPU Total Board Power [W],CPU Package Power [W],VRAM Util [MiB],Pagefile [%]\n"
                "0.0,210.0,42.0,13900,1.0\n"
                "4.0,210.0,42.0,14200,1.1\n",
                encoding="utf-8",
            )
            samples_c = harness.load_adlx_csv(adlx_csv)
            self.assertEqual(len(samples_c), 2)
            self.assertAlmostEqual(samples_c[0].tbp_w or 0.0, 210.0)
            self.assertAlmostEqual(samples_c[1].vram_used_mib or 0.0, 14200.0)


class TestWin11WddmCompliance(unittest.TestCase):
    def test_exact_boundary_pass_14_50_vram_25_50_ram_zero_ssd(self) -> None:
        snap = harness.WddmMemorySnapshot(
            peak_vram_mib=14.50 * 1024.0,  # 14,848.0 MiB
            peak_ram_mib=25.50 * 1024.0,   # 26,112.0 MiB
            shared_vram_spill_mib=0.0,
            ssd_read_mb_decode=0.0,
            hard_page_faults=0,
            pagefile_delta_pct=0.5,
        )
        res = harness.evaluate_wddm_compliance(snap)
        self.assertTrue(res["passed"])
        self.assertEqual(res["violations"], [])

    def test_all_wddm_violations_caught(self) -> None:
        snap = harness.WddmMemorySnapshot(
            peak_vram_mib=14.51 * 1024.0,
            peak_ram_mib=25.51 * 1024.0,
            shared_vram_spill_mib=128.0,
            ssd_read_mb_decode=42.5,
            hard_page_faults=7,
            pagefile_delta_pct=1.2,
        )
        res = harness.evaluate_wddm_compliance(snap)
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["vram_under_14_50_gib"])
        self.assertFalse(res["checks"]["ram_under_25_50_gib"])
        self.assertFalse(res["checks"]["zero_shared_vram_spill"])
        self.assertFalse(res["checks"]["zero_ssd_decode_read"])
        self.assertFalse(res["checks"]["zero_hard_page_faults"])
        self.assertFalse(res["checks"]["pagefile_stable"])
        self.assertEqual(len(res["violations"]), 6)


class TestEndToEndCLIAndMocking(unittest.TestCase):
    def test_cli_end_to_end_gold_silver_reject_and_mocked_bench(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_f = root / "base.logits"
            gold_f = root / "gold.logits"
            silver_f = root / "silver.logits"
            reject_f = root / "reject.logits"

            row = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0]
            kld_mod._write_headered_f32(base_f, 1, 8, row)
            kld_mod._write_headered_f32(gold_f, 1, 8, [x + 0.01 for x in row])
            kld_mod._write_headered_f32(silver_f, 1, 8, [x + (0.08 if i % 2 == 0 else -0.06) for i, x in enumerate(row)])
            bad = list(row)
            bad[0], bad[1] = row[1], row[0] + 1.5
            kld_mod._write_headered_f32(reject_f, 1, 8, bad)

            def fake_bench_runner(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
                payload = json.dumps(
                    {
                        "decode_tok_s": 148.5,
                        "prefill_tok_s": 5400.0,
                        "tokens_out": 512,
                        "duration_s": 3.45,
                        "peak_vram_mib": 14200.0,
                        "peak_ram_mib": 19500.0,
                        "shared_vram_spill_mib": 0.0,
                        "ssd_read_mb_decode": 0.0,
                        "hard_page_faults": 0,
                    }
                )
                return subprocess.CompletedProcess(args="mock-bench", returncode=0, stdout=payload, stderr="")

            fake_reader = _FakeHWiNFOReader(
                [
                    telem_mod.PowerSample(t_mono=0.0, poll_time=1, tbp_w=210.0, cpu_pkg_w=44.0, vram_used_mib=14100.0, pagefile_pct=2.0),
                    telem_mod.PowerSample(t_mono=3.45, poll_time=2, tbp_w=214.0, cpu_pkg_w=46.0, vram_used_mib=14200.0, pagefile_pct=2.1),
                ]
            )
            fake_probe = _FakeMemoryProbe(ram_mib=19500.0, pagefile_pct=2.1)

            # 1. GOLD + live mocked HWiNFO64 SM2 + WDDM compliant -> rc=0, PASS_GOLD
            out_json = root / "gold_report.json"
            out_md = root / "gold_report.md"
            rc_gold = harness.main(
                [
                    "--preset", "qwen4-35b-a3b-iq3xxs",
                    "--bench-cmd", "mock-strata-bench",
                    "--live-hwinfo-sm2",
                    "--interval-ms", "50",
                    "--kld-baseline", str(base_f),
                    "--kld-candidate", f"cand_gold={gold_f}",
                    "--fail-on-reject",
                    "--out-json", str(out_json),
                    "--out-md", str(out_md),
                    "--quiet",
                ],
                bench_runner=fake_bench_runner,
                hwinfo_reader_factory=lambda: fake_reader,
                memory_probe=fake_probe,
            )
            self.assertEqual(rc_gold, 0)
            self.assertTrue(fake_reader.closed)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"]["status"], harness.VERDICT_PASS_GOLD)
            self.assertEqual(rep["kld_gate"]["grade"], kld_mod.GRADE_GOLD)
            self.assertTrue(rep["wddm_compliance"]["passed"])
            self.assertGreater(rep["power_telemetry"]["efficiency"]["gpu_tok_per_j"], 0.0)
            self.assertIn("Day-0 Universal Evaluation Report", out_md.read_text(encoding="utf-8"))

            # 2. SILVER -> rc=0, PASS_SILVER
            out_silver = root / "silver_report.json"
            rc_silver = harness.main(
                [
                    "--preset", "dense-14b-q4km",
                    "--decode-tok-s", "62.0",
                    "--prefill-tok-s", "2400.0",
                    "--tokens-out", "512",
                    "--kld-baseline", str(base_f),
                    "--kld-candidate", f"cand_silver={silver_f}",
                    "--peak-vram-mib", "11200",
                    "--peak-ram-mib", "16000",
                    "--fail-on-reject",
                    "--out-json", str(out_silver),
                    "--quiet",
                ],
                memory_probe=fake_probe,
            )
            self.assertEqual(rc_silver, 0)
            rep_s = json.loads(out_silver.read_text(encoding="utf-8"))
            self.assertEqual(rep_s["verdict"]["status"], harness.VERDICT_PASS_SILVER)
            self.assertEqual(rep_s["kld_gate"]["grade"], kld_mod.GRADE_SILVER)

            # 3. REJECT KLD -> rc=1, FAIL
            rc_reject = harness.main(
                [
                    "--preset", "dense-14b-q4km",
                    "--decode-tok-s", "62.0",
                    "--prefill-tok-s", "2400.0",
                    "--kld-baseline", str(base_f),
                    "--kld-candidate", f"cand_reject={reject_f}",
                    "--peak-vram-mib", "11200",
                    "--peak-ram-mib", "16000",
                    "--fail-on-reject",
                    "--quiet",
                ],
                memory_probe=fake_probe,
            )
            self.assertEqual(rc_reject, 1)

            # 4. GOLD KLD but VRAM > 14.50 GiB -> rc=1, FAIL
            rc_vram_fail = harness.main(
                [
                    "--preset", "gemma5-27b-q4km",
                    "--decode-tok-s", "30.0",
                    "--prefill-tok-s", "1000.0",
                    "--kld-baseline", str(base_f),
                    "--kld-candidate", f"cand_gold={gold_f}",
                    "--peak-vram-mib", "15000",
                    "--peak-ram-mib", "18000",
                    "--fail-on-reject",
                    "--quiet",
                ],
                memory_probe=fake_probe,
            )
            self.assertEqual(rc_vram_fail, 1)

            # 5. Optional roofline BW & JPY/1M tok gate floors
            rc_bw_fail = harness.main(
                [
                    "--preset", "dense-14b-q4km",
                    "--decode-tok-s", "10.0",
                    "--prefill-tok-s", "1000.0",
                    "--kld-value", "0.0005",
                    "--peak-vram-mib", "10000",
                    "--peak-ram-mib", "14000",
                    "--min-decode-bw-pct", "50.0",
                    "--fail-on-reject",
                    "--quiet",
                ],
                memory_probe=fake_probe,
            )
            self.assertEqual(rc_bw_fail, 1)


if __name__ == "__main__":
    unittest.main()
