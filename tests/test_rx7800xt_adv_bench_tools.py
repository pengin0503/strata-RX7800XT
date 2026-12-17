#!/usr/bin/env python3
"""Consolidated adversarial regression tests for benchmark, profiling, and power/roofline analysis tools."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tools import bench_swift_q4lite as swift_bench
from tools import benchmark_record_ledger as ledger
from tools import power_trace_summary as pts
from tools import r22_abba_hardware_runner as abba
from tools import rocm_power_thermal_cost as rptc
from tools import rocm_timeline_summary as rts
from tools import rocm_verify_window_profiler as rvp
from tools import swift_route_inventory as sri
from tools import track1_ab_evaluator as t1eval
from tools.bench import bench_vs_llama as bvl
import contextlib
import csv
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import bench_multiturn_20t as mt20
import bench_swift_stability as bss
import profile_swift_qsa as qsa
import rocpd_compact_summarizer as rcs
import rx7800xt_power_efficiency_analyzer as pea
import rx7800xt_r19_roofline_triage as r19


# --- Merged from test_adv_t07_bench_tools.py ---

class TestTrack07AdversarialBenchTools(unittest.TestCase):
    def test_input_stamp_detects_same_size_same_mtime_overwrite_small_and_large(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "prompt.ids"
            p.write_text("8,9,8", encoding="utf-8")
            st0 = p.stat()
            stamp0 = swift_bench.input_stamp(p)
            cache = {}
            first = swift_bench.cached_prompt_identity(p, stamp0, [8, 9, 8], True, cache)
            self.assertEqual(len(first), 2)

            # Overwrite with same byte length AND force identical mtime_ns.
            p.write_text("8,9,7", encoding="utf-8")
            os.utime(p, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "input changed"):
                swift_bench.cached_prompt_identity(p, stamp0, [8, 9, 7], True, cache)
            with self.assertRaisesRegex(ValueError, "input changed"):
                swift_bench.cached_prompt_identity(p, swift_bench.input_stamp(p), [8, 9, 7], True, cache)

            # Large file (> 64 KiB): mutate middle bytes with same size & mtime.
            big = Path(d) / "weights.bin"
            payload = bytearray(100_000)
            big.write_bytes(payload)
            st_big = big.stat()
            stamp_big0 = swift_bench.input_stamp(big)
            payload[50_000] = 0x5A
            big.write_bytes(payload)
            os.utime(big, ns=(st_big.st_atime_ns, st_big.st_mtime_ns))
            self.assertNotEqual(stamp_big0, swift_bench.input_stamp(big))

    def test_power_trace_nan_tbp_fallback_and_nonfinite_trapezoid(self):
        samples = [
            pts.PowerSample(t_mono=0.0, poll_time=0, tbp_w=float("nan"), ppt_w=200.0, cpu_pkg_w=60.0),
            pts.PowerSample(t_mono=1.0, poll_time=1, tbp_w=float("nan"), ppt_w=220.0, cpu_pkg_w=60.0),
            pts.PowerSample(t_mono=float("nan"), poll_time=2, tbp_w=float("nan"), ppt_w=250.0, cpu_pkg_w=60.0),
            pts.PowerSample(t_mono=2.0, poll_time=3, tbp_w=float("nan"), ppt_w=240.0, cpu_pkg_w=60.0),
        ]
        summary = pts.summarize_telemetry_and_cost(samples, tokens_out=100)
        # NaN tbp_w must NOT block fallback to ppt_w.
        self.assertIsNotNone(summary["sensors"]["gpu_w"]["avg"])
        self.assertAlmostEqual(summary["sensors"]["gpu_w"]["avg"], 227.5, places=2)
        self.assertTrue(math.isfinite(summary["energy_and_cost"]["gpu_energy_wh"]))
        self.assertGreater(summary["energy_and_cost"]["gpu_energy_wh"], 0.0)

    def test_power_trace_fast_csv_loader_both_date_formats(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "hwinfo.csv"
            csv_path.write_text(
                "Date,Time,GPU Clock [MHz],GPU Total Board Power [W],CPU Package Power [W]\n"
                "17.12.2026,10:00:00.000,2400.0,210.5,55.0\n"
                "2026-12-17,10:00:01.000,2450.0,215.5,56.0\n",
                encoding="cp1252",
            )
            samples = pts.load_hwinfo_csv(csv_path)
            self.assertEqual(len(samples), 2)
            self.assertAlmostEqual(samples[1].t_mono - samples[0].t_mono, 1.0, places=3)
            self.assertEqual(samples[0].tbp_w, 210.5)
            self.assertEqual(samples[1].tbp_w, 215.5)

    def test_rocm_timeline_summary_streaming_sha_and_bom(self):
        content = (
            "\ufeffAgent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n"
            "Agent 0,k_a,100,200\n"
            "Agent 0,k_b,150,250\n"
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dispatch.csv"
            p.write_bytes(content)
            res = rts.summarize_file(p, "Agent 0", 100, 300)
            self.assertEqual(res["trace_sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(res["kernel_busy_ns"], 150)
            self.assertEqual(res["kernel_overlap_ns"], 50)
            self.assertEqual(res["uncovered_ns"], 50)
            self.assertEqual(res["kernels"]["k_a"]["exclusive_ns"], 50)
            self.assertEqual(res["kernels"]["k_b"]["exclusive_ns"], 50)

    def test_rocm_verify_window_profiler_clamps_negative_values(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "kernel_stats.csv"
            p.write_text(
                "Name,Calls,TotalDurationNs\n"
                "strata_gdn_step,-5,-999999\n"
                "strata_moe_mmvq,2,1000000\n",
                encoding="utf-8",
            )
            rep = rvp.parse_kernel_stats_csv(p, rounds=1)
            self.assertEqual(rep["total_ns"], 1_000_000)
            self.assertEqual(rep["buckets"]["GDN"]["total_ns"], 0)
            self.assertEqual(rep["buckets"]["GDN"]["calls"], 0)
            self.assertAlmostEqual(rep["buckets"]["MoE"]["pct_of_round"], 100.0, places=3)

    def test_rocm_power_thermal_cost_collect_live_data_parallel(self):
        amd_sample, sensors_sample = rptc.get_dry_run_samples()

        def fake_run(cmd, **kwargs):
            time.sleep(0.06)
            if cmd[0] == "amd-smi":
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(amd_sample), stderr="")
            if cmd[0] == "sensors":
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(sensors_sample), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch.object(rptc.shutil, "which", return_value=None), \
                patch.object(rptc.subprocess, "run", side_effect=fake_run):
            t0 = time.perf_counter()
            gpus, sensors = rptc.collect_live_data(timeout=5.0)
            elapsed = time.perf_counter() - t0
        self.assertEqual(len(gpus), 1)
        self.assertTrue(len(sensors.cpus) >= 1)
        # Parallel execution should complete well under the 0.12s sequential sum (allow generous CI margin).
        self.assertLess(elapsed, 0.115)

    def test_r22_abba_percentile_bounds_bootstrap_exactness_and_nan_drift(self):
        vals = [10.0, 20.0, 30.0]
        self.assertEqual(abba._percentile(vals, -0.5), 10.0)
        self.assertEqual(abba._percentile(vals, 1.5), 30.0)
        with self.assertRaises(ValueError):
            abba._percentile(vals, float("nan"))

        series = ([1.1, 2.2, 3.3, 4.4, 5.5, 6.6], [10.0, 12.0, 11.0, 13.0, 14.0, 15.0])
        fast_ci = abba._bootstrap_intervals(series, resamples=500, seed=42, ci_level=0.95)
        ref_ci = abba._bootstrap_intervals(
            series,
            resamples=500,
            seed=42,
            ci_level=0.95,
            stat_fn=lambda xs: statistics.mean(xs),
        )
        for (a_lo, a_hi), (b_lo, b_hi) in zip(fast_ci, ref_ci):
            self.assertAlmostEqual(a_lo, b_lo, places=12)
            self.assertAlmostEqual(a_hi, b_hi, places=12)

        trials = [
            SimpleNamespace(arm="A", trial_index=0, decode_tok_s=100.0),
            SimpleNamespace(arm="A", trial_index=1, decode_tok_s=float("nan")),
            SimpleNamespace(arm="A", trial_index=2, decode_tok_s=104.0),
        ]
        slope = abba._estimate_linear_drift_slope(trials)
        self.assertTrue(math.isfinite(slope))
        self.assertAlmostEqual(slope, 2.0, places=9)

    def test_track1_and_ledger_reject_partial_or_corrupt_needle_counts(self):
        base_rec = {
            "arm": "cand_arm",
            "reference": {"mode": "exact", "all_off": True, "tok_per_s": 100.0, "avg_power_w": 200.0},
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
            "delta_kld": 0.001,
            "tok_per_s": 110.0,
            "avg_power_w": 200.0,
        }
        for passed, total in ((3, 5), (5, 3)):
            rec = dict(base_rec, needle_256k_q4_0={"context_len": 262144, "kv_type": "q4_0", "passed": passed, "total": total})
            ev = t1eval.evaluate_record(rec, jpy_per_kwh="31.0")
            self.assertEqual(ev["verdict"], "REJECT", f"track1_ab_evaluator must reject {passed}/{total}")
            self.assertFalse(ev["gates"]["needle_256k_q4_0_ok"])

            aud = ledger.audit_bundle([(ledger.KIND_TRACK1, rec)])
            self.assertEqual(aud["verdict"], "REJECT", f"benchmark_record_ledger must reject {passed}/{total}")

        # OverflowError guard on gigantic integer in _safe_finite_float
        self.assertIsNone(t1eval._safe_finite_float(10 ** 400))

    def test_ledger_ingest_preserves_jsonl_when_missing_trailing_newline(self):
        with tempfile.TemporaryDirectory() as d:
            lp = Path(d) / "ledger.jsonl"
            rec1 = {
                "arm": "arm_a",
                "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
                "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
                "delta_kld": 0.001,
            }
            rec2 = dict(rec1, arm="arm_b", delta_kld=0.002)
            ledger.ingest_record(lp, rec1)
            # Strip trailing newline to simulate partial/edited file.
            lp.write_text(lp.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
            ledger.ingest_record(lp, rec2)
            rows = ledger.read_ledger(lp)
            self.assertEqual(len(rows), 2)

    def test_bench_vs_llama_sampler_wakes_immediately_and_summary_handles_corrupt_jsonl(self):
        with patch.object(bvl, "vram_used_mib", return_value=1024):
            s = bvl.Sampler(os.getpid())
            s.start()
            time.sleep(0.02)
            t0 = time.perf_counter()
            s.stop = True
            s.join(timeout=1.0)
            self.assertLess(time.perf_counter() - t0, 0.25)

        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "raw"
            raw.mkdir()
            (raw / "r1.jsonl").write_text(
                json.dumps({"config": "strata", "cell": "4k", "temp": 0.0, "prompt_tps": 1000.0, "pred_tps": 120.0, "prompt_ms": 4000.0}) + "\n"
                "{truncated_json\n"
                + json.dumps({"config": "strata", "cell": "4k", "temp": 0.0, "prompt_tps": float("nan"), "pred_tps": 124.0, "prompt_ms": 3800.0}) + "\n",
                encoding="utf-8",
            )
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                bvl.cmd_summary(SimpleNamespace(out=d))
            self.assertIn("strata", out_buf.getvalue())
            self.assertIn("122.00", out_buf.getvalue())
            self.assertIn("WARN: skipping malformed JSONL", err_buf.getvalue())

    def test_swift_route_inventory_handles_git_timeout(self):
        with patch.object(sri.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="git", timeout=10)):
            with tempfile.TemporaryDirectory() as d:
                rep = sri.build_report(Path(d))
        self.assertIsNone(rep["checkout_head"])


# --- Merged from test_adv_r2_t08_bench_deep.py ---

ROOT = Path(__file__).resolve().parent.parent


TOOLS = ROOT / "tools"


if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


class TestRocpdCompactSummarizerR2T08(unittest.TestCase):
    def test_trace_views_predicate_pushdown_and_group_by_equivalence(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "trace_views.db"
            conn = sqlite3.connect(str(db))
            cur = conn.cursor()
            cur.execute('CREATE TABLE kernels (guid TEXT, pid INT, agent_abs_index INT, event_id INT, name TEXT, start INT, "end" INT)')
            cur.execute("CREATE TABLE regions (guid TEXT, pid INT, category TEXT, name TEXT, duration INT)")
            cur.execute("CREATE TABLE pmc_events (guid TEXT, event_id INT, counter_name TEXT, counter_value REAL)")

            cur.executemany(
                'INSERT INTO kernels VALUES (?,?,?,?,?,?,?)',
                [
                    ("g1", 10, 0, 1, "k_fast", 1000, 1500),
                    ("g1", 10, 0, 2, "k_slow", 2000, 3000),
                ],
            )
            cur.executemany(
                "INSERT INTO regions VALUES (?,?,?,?,?)",
                [
                    ("g1", 10, "HSA_CORE_API", "hsa_noise", 99999),
                    ("g1", 10, "MARKER_CORE_API", "marker_noise", 99999),
                    ("g1", 10, "HIP_RUNTIME_API", "hipLaunchKernel_spt", 50),
                    ("g1", 10, "HIP_COMPILER_API", "hipLaunchKernel", 60),
                    ("g1", 10, "HIP_RUNTIME_API", "hipStreamSynchronize", 400),
                ],
            )
            cur.executemany(
                "INSERT INTO pmc_events VALUES (?,?,?,?)",
                [
                    ("g1", 1, "  gl2c_hit\t", 80.0),
                    ("g1", 2, "GL2C_HIT", 20.0),
                    ("g1", 1, "GL2C_MISS", 20.0),
                    ("g1", 2, "GL2C_MISS", 30.0),
                    ("g1", 1, "FETCH_SIZE", 10.0),
                    ("g1", 2, "FETCH_SIZE", 5.0),
                    ("g1", 1, "WRITE_SIZE", 5.0),
                    ("g1", 2, "WRITE_SIZE", 0.0),
                    ("g1", 1, "UNRELATED_COUNTER", -99999.0),
                ],
            )
            conn.commit()
            conn.close()

            res = rcs.summarize_rocpd(db, tokens=2)
            self.assertEqual(res["status"], "MEASURED")
            self.assertAlmostEqual(res["metrics"]["L2_hit_rate_pct"], round(100.0 * 100.0 / 150.0, 2))
            self.assertEqual(res["metrics"]["total_hip_launches_per_tok"], 1.0)
            self.assertEqual(res["metrics"]["hip_sync_stall_ms"], 0.0004)
            # Span: 1000..3000 (2000ns), active: 500+1000=1500ns -> gap=500ns -> 25%
            self.assertEqual(res["metrics"]["host_dispatch_gap_pct"], 25.0)
            self.assertEqual(res["trace"]["hip_calls"], 3)

    def test_classic_sqlite_clamps_negative_duration_and_pmc(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "classic.db"
            conn = sqlite3.connect(str(db))
            cur = conn.cursor()
            cur.execute(
                "CREATE TABLE rocpd_kernel_dispatch "
                "(kernel_name TEXT, start_ns INT, end_ns INT, duration_ns INT, "
                "GL2C_HIT REAL, GL2C_MISS REAL, FETCH_SIZE REAL, WRITE_SIZE REAL)"
            )
            cur.execute("CREATE TABLE rocpd_hip_api (api_name TEXT, duration_ns INT)")
            cur.execute(
                "INSERT INTO rocpd_kernel_dispatch VALUES ('k1', 1000, 1500, -250, -50.0, 100.0, -20.0, 10.0)"
            )
            cur.execute(
                "INSERT INTO rocpd_kernel_dispatch VALUES ('k2', 2000, 3000, 1000, 100.0, 0.0, 30.0, 10.0)"
            )
            cur.execute("INSERT INTO rocpd_hip_api VALUES ('hipStreamSynchronize', -5000)")
            cur.execute("INSERT INTO rocpd_hip_api VALUES ('hipStreamSynchronize', 2000)")
            conn.commit()
            conn.close()

            res = rcs.summarize_rocpd(db, tokens=1)
            self.assertGreaterEqual(res["metrics"]["L2_hit_rate_pct"], 0.0)
            self.assertGreaterEqual(res["metrics"]["effective_bw_gbs"], 0.0)
            self.assertGreaterEqual(res["metrics"]["hip_sync_stall_ms"], 0.0)
            self.assertEqual(res["metrics"]["hip_sync_stall_ms"], 0.002)
            # k1 negative dur clamped to 0, k2 dur = 1000 -> top kernel is k2
            self.assertEqual(res["top3_kernels"][0]["name"], "k2")

    def test_csv_indexed_reader_clamps_negative_values_and_handles_ragged_rows(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "kernels.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["event_type", "kernel_name", "api_name", "start_ns", "end_ns", "duration_ns", "GL2C_HIT", "GL2C_MISS", "FETCH_SIZE", "WRITE_SIZE"])
                w.writerow(["kernel", "k_good", "", "1000", "2000", "1000", "80", "20", "10", "10"])
                w.writerow(["kernel", "k_neg", "", "3000", "2500", "-500", "-100", "0", "-50", "0"])
                w.writerow(["hip_api", "", "hipStreamSynchronize", "0", "0", "-999"])
                w.writerow(["hip_api", "", "hipStreamSynchronize", "0", "0", "3000"])
                w.writerow(["kernel", "k_short"])  # ragged row

            res = rcs.summarize_rocpd(csv_path, tokens=2)
            self.assertEqual(res["metrics"]["L2_hit_rate_pct"], 80.0)
            self.assertGreaterEqual(res["metrics"]["effective_bw_gbs"], 0.0)
            self.assertEqual(res["metrics"]["hip_sync_stall_ms"], 0.003)


class TestBenchSwiftStabilityR2T08(unittest.TestCase):
    def _make_rows(self, early_ms: float, late_ms: float):
        rows = []
        for _ in range(bss.SAMPLE_ROWS):
            rows.append({
                "rss_kib": 1000,
                "vram_b": 1024,
                "cases": {"ja": {"prefill_ms": early_ms, "decode_ms": early_ms}},
            })
        for _ in range(bss.SAMPLE_ROWS):
            rows.append({
                "rss_kib": 1000,
                "vram_b": 1024,
                "cases": {"ja": {"prefill_ms": late_ms, "decode_ms": late_ms}},
            })
        return rows

    def test_steady_zero_late_ms_flags_regression_without_zero_division(self):
        rows = self._make_rows(10.0, 0.0)
        reasons = bss.steady(rows, rss_growth=100, vram_growth=100, allowed_drop=0.05)
        self.assertIn("ja.prefill_ms", reasons)
        self.assertIn("ja.decode_ms", reasons)

    def test_steady_nan_flags_regression_instead_of_silently_passing(self):
        rows = self._make_rows(10.0, float("nan"))
        reasons = bss.steady(rows, rss_growth=100, vram_growth=100, allowed_drop=0.05)
        self.assertIn("ja.prefill_ms", reasons)
        self.assertIn("ja.decode_ms", reasons)

    def test_steady_normal_passes(self):
        rows = self._make_rows(10.0, 10.2)
        reasons = bss.steady(rows, rss_growth=100, vram_growth=100, allowed_drop=0.05)
        self.assertEqual(reasons, [])


class TestProfileSwiftQsaR2T08(unittest.TestCase):
    def test_summary_rejects_zero_tokens_or_verified_rows(self):
        base = {
            "first_token": 1,
            "last_token": 1,
            "tokens_per_round": 1.0,
            "tokens": 0,
            "verified_rows": 1,
            "mtp": {"acceptance": None},
            "suffix": {"acceptance": None},
            "categories": {"other": {"events": 1, "union_ns": 1000, "solo_ns": 1000}},
        }
        with self.assertRaises(ValueError):
            qsa.summary(base)
        base["tokens"] = 1
        base["verified_rows"] = 0
        with self.assertRaises(ValueError):
            qsa.summary(base)


class TestPowerEfficiencyAnalyzerR2T08(unittest.TestCase):
    def test_rejects_nonfinite_timestamp_and_config(self):
        s_nan = pea.TelemetrySample(source="test", timestamp_s=float("nan"), ppt_w=150.0)
        with self.assertRaises(ValueError):
            pea.analyze_samples([s_nan], tokens=100, tok_per_s=50.0)

        s_ok = pea.TelemetrySample(source="test", timestamp_s=1.0, ppt_w=150.0)
        bad_cfg = pea.AnalyzerConfig(default_cpu_pkg_w=float("nan"))
        with self.assertRaises(ValueError):
            pea.analyze_samples([s_ok], tokens=100, tok_per_s=50.0, cfg=bad_cfg)

        bad_cfg2 = pea.AnalyzerConfig(sys_base_w=-5.0)
        with self.assertRaises(ValueError):
            pea.analyze_samples([s_ok], tokens=100, tok_per_s=50.0, cfg=bad_cfg2)

    def test_single_sample_inf_power_does_not_poison_json(self):
        s_inf = pea.TelemetrySample(source="test", timestamp_s=1.0, ppt_w=float("inf"))
        rep = pea.analyze_samples([s_inf], tokens=100, tok_per_s=50.0)
        encoded = json.dumps(rep, allow_nan=False)
        self.assertTrue(encoded.startswith("{"))
        self.assertEqual(rep["efficiency"]["avg_gpu_w"], 0.0)


class TestBenchMultiturn20tR2T08(unittest.TestCase):
    def test_safe_nonneg_int_handles_nan_inf_negative_bool(self):
        self.assertEqual(mt20._safe_nonneg_int(float("nan"), 7), 7)
        self.assertEqual(mt20._safe_nonneg_int(float("inf"), 7), 7)
        self.assertEqual(mt20._safe_nonneg_int(-12, 7), 7)
        self.assertEqual(mt20._safe_nonneg_int(True, 7), 7)
        self.assertEqual(mt20._safe_nonneg_int("42", 0), 42)

    def test_strip_think_precompiled(self):
        self.assertEqual(mt20.strip_think("<think>abc\ndef</think>\n  hello  "), "hello")


class TestR19RooflineTriageR2T08(unittest.TestCase):
    def test_rejects_zero_nan_bool_inputs(self):
        with self.assertRaises(ValueError):
            r19.compute_t1_roofline(target_tok_s=0.0)
        with self.assertRaises(ValueError):
            r19.compute_t1_roofline(target_tok_s=float("nan"))
        with self.assertRaises(ValueError):
            r19.compute_t1_roofline(head_prune_ratio=True)
        with self.assertRaises(ValueError):
            r19.speculative_window_bytes(width_t=2, moe_overlap_factor=float("inf"))
        with self.assertRaises(ValueError):
            r19.speculative_window_bytes(width_t=2, moe_overlap_factor=-0.1)
        with self.assertRaises(ValueError):
            r19.optimal_spec_width(alpha=0.5, candidate_widths=())
        with self.assertRaises(ValueError):
            r19.optimal_spec_width(alpha=0.5, draft_overhead_bytes_per_step=float("nan"))

    def test_cli_atomic_out_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sub" / "plan.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = r19.main(["--mode", "plan", "--out", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("t1_roofline_scenarios", data)


if __name__ == "__main__":
    unittest.main()
