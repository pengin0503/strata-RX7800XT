#!/usr/bin/env python3
"""Unit tests for tools/benchmark_record_ledger.py (BENCHMARK_RECORD_SCHEMA v1.4.0)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import benchmark_record_ledger as ledger  # noqa: E402


def _make_track1_raw(**overrides):
    rec = {
        "arm": "arm1_dpp_test",
        "reference": {
            "mode": "exact",
            "all_off": True,
            "tok_per_s": 50.0,
            "avg_power_w": 200.0,
        },
        "env": {
            "STRATA_HC_Q8": "0",
            "STRATA_KV_FP8": "0",
        },
        "vmstat": {
            "pswpin_delta": 0,
            "pswpout_delta": 0,
            "pgmajfault_delta": 0,
        },
        "delta_kld": 0.004,
        "tok_per_s": 60.0,
        "avg_power_w": 200.0,
        "needle_256k_q4_0": {
            "context_len": 262144,
            "kv_type": "q4_0",
            "passed": 3,
            "total": 3,
        },
    }
    rec.update(overrides)
    return rec


def _make_rocpd(**overrides):
    rec = {
        "schema_version": "1.4.0",
        "overhead_tier": "tier1_on_demand_diagnostic",
        "target_gpu": "RX 7800 XT",
        "bw_ceiling_gbs": 624.0,
        "metrics": {
            "L2_hit_rate_pct": 81.2,
            "effective_bw_gbs": 450.5,
            "bw_util_pct": 72.2,
            "total_hip_launches_per_tok": 36.0,
            "host_dispatch_gap_pct": 2.4,
            "hip_sync_stall_ms": 0.12,
        },
        "top3_kernels": [
            {"name": "flash_attn_rdna3", "dur_ms": 3.5, "calls": 32, "share_pct": 55.0}
        ],
        "zero_read_trap": False,
        "warnings": [],
    }
    rec.update(overrides)
    return rec


def _make_m9(**overrides):
    rec = {
        "spec": "m9_ja_lora_6axis_v1",
        "schema_version": "1.4.0",
        "adapter": "LPFchan_ja",
        "axes": 6,
        "prompts_evaluated": 12,
        "metrics": {
            "leakage_per_1k_ja_chars": 0.0,
            "json_parse_rate_pct": 100.0,
            "think_loop_incidents": 0,
            "throughput_tok_s": 115.0,
        },
        "gates": {
            "tok_s_ge_100": True,
            "no_stacking_ok": True,
        },
        "verdict": "KEEP_ENABLED",
        "fail_reasons": [],
    }
    rec.update(overrides)
    return rec


def _make_needle(**overrides):
    rec = {
        "ctx_tokens_target": 524288,
        "estimated_tokens": 524288,
        "seed": 42,
        "smoke": False,
        "prompt_chars": 100000,
        "prompt_sha256": "a" * 64,
        "needle_depths": {
            "jp_proper_noun": 0.15,
            "en_numeric_passcode": 0.5,
            "code_identifier": 0.85,
        },
        "needles": {
            "jp_proper_noun": "蒼穹観測所・霧島第七棟",
            "en_numeric_passcode": "STRATA-1001-2002",
            "code_identifier": "mix_yarn_cold_kv_gate_9999",
        },
        "verification": {
            "status": "3/3 PASS",
            "passed": 3,
            "total": 3,
            "matched": {
                "jp_proper_noun": True,
                "en_numeric_passcode": True,
                "code_identifier": True,
            },
        },
    }
    rec.update(overrides)
    return rec


class TestBenchmarkRecordLedger(unittest.TestCase):
    def test_auto_detect_all_four_kinds(self) -> None:
        self.assertEqual(ledger.detect_record_kind(_make_track1_raw()), ledger.KIND_TRACK1)
        self.assertEqual(ledger.detect_record_kind(_make_rocpd()), ledger.KIND_ROCPD)
        self.assertEqual(ledger.detect_record_kind(_make_m9()), ledger.KIND_M9)
        self.assertEqual(ledger.detect_record_kind(_make_needle()), ledger.KIND_NEEDLE)

    def test_ingest_and_sha256_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lpath = Path(tmpdir) / "ledger.jsonl"
            rec = _make_m9()
            r1 = ledger.ingest_record(lpath, rec, run_id="run_01", timestamp_utc="2026-12-10T10:00:00Z")
            r2 = ledger.ingest_record(lpath, rec, run_id="run_01", timestamp_utc="2026-12-10T10:05:00Z")

            self.assertTrue(r1["appended"])
            self.assertFalse(r1["duplicate"])
            self.assertEqual(r1["ledger_entries"], 1)

            self.assertFalse(r2["appended"])
            self.assertTrue(r2["duplicate"])
            self.assertEqual(r1["sha256"], r2["sha256"])
            self.assertEqual(r2["ledger_entries"], 1)

            entries = ledger.read_ledger(lpath)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["timestamp_utc"], "2026-12-10T10:00:00Z")
            self.assertEqual(entries[0]["kind"], ledger.KIND_M9)

    def test_batch_ingest_matches_sequential_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as td:
            batch = Path(td) / "batch.jsonl"
            serial = Path(td) / "serial.jsonl"
            records = [_make_m9(adapter=f"case_{i}") for i in range(40)]
            records += records[5:10]
            kwargs = dict(run_id="group", timestamp_utc="2027-01-01T00:00:00Z")
            expected = [ledger.ingest_record(serial, r, **kwargs) for r in records]
            got = ledger.ingest_records(batch, records, **kwargs)
            self.assertEqual(got, expected)
            self.assertEqual(batch.read_bytes(), serial.read_bytes())
            self.assertEqual(ledger.read_ledger(batch, run_id="other"), [])
            self.assertEqual(ledger.read_ledger(batch, run_id="group"), ledger.read_ledger(batch))

    def test_batch_validation_precedes_append(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ledger.jsonl"
            ledger.ingest_record(path, _make_m9())
            prior = path.read_bytes().rstrip(b"\n")
            path.write_bytes(prior)
            with self.assertRaises(ValueError):
                ledger.ingest_records(path, [_make_m9(adapter="new"), {}])
            self.assertEqual(path.read_bytes(), prior)
            result = ledger.ingest_records(path, [_make_m9(adapter="new"), _make_m9()])
            self.assertEqual([r["appended"] for r in result], [True,False])
            self.assertEqual(len(ledger.read_ledger(path)), 2)

    def test_repeatable_cli_inputs_and_group_filter(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"ledger.jsonl"
            one=Path(td)/"one.json"; two=Path(td)/"two.json"
            one.write_text(json.dumps(_make_m9(adapter="one")),encoding="utf-8")
            two.write_text(json.dumps(_make_m9(adapter="two")),encoding="utf-8")
            cmd=[sys.executable,str(TOOLS_DIR/"benchmark_record_ledger.py"),"ingest","--ledger",str(path),"--run-id","batch"]
            result=json.loads(subprocess.check_output(cmd+["--input",str(one),"--input",str(two),"--input",str(one)]))
            self.assertEqual(result["appended"],2)
            self.assertEqual([r["duplicate"] for r in result["records"]],[False,False,True])
            self.assertEqual(len(ledger.read_ledger(path,run_id="batch")),2)

    def test_multiprocess_dedup_locked(self):
        import concurrent.futures
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ledger.jsonl"
            source = Path(td) / "input.json"
            source.write_text(json.dumps(_make_m9()), encoding="utf-8")
            cmd = [sys.executable, str(TOOLS_DIR / "benchmark_record_ledger.py"),
                   "ingest", "--ledger", str(path), "--input", str(source)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                reports = list(ex.map(lambda _: json.loads(subprocess.check_output(cmd)), range(16)))
            self.assertEqual(sum(r["appended"] for r in reports), 1)
            self.assertEqual(len(ledger.read_ledger(path)), 1)

    def test_cross_audit_all_gates_accept_and_power_math(self) -> None:
        bundle = [
            (ledger.KIND_TRACK1, _make_track1_raw(tok_per_s=60.0, avg_power_w=200.0)),
            (ledger.KIND_ROCPD, _make_rocpd()),
            (ledger.KIND_M9, _make_m9()),
            (ledger.KIND_NEEDLE, _make_needle()),
        ]
        res = ledger.audit_bundle(bundle, run_id="full_pass")
        self.assertEqual(res["verdict"], "ACCEPT")
        self.assertTrue(all(res["gates"].values()))

        # Candidate: 60 / 200 = 0.3 tok/J; Baseline: 50 / 200 = 0.25 tok/J (+20.0%)
        # JPY/1M tok @ 31.0 JPY/kWh: (31.0 / 3.6) / 0.3 = 28.70; baseline = 34.44 (delta = -5.74)
        p = res["power"]
        self.assertEqual(p["jpy_kwh"], 31.0)
        self.assertAlmostEqual(p["tok_j"], 0.3, places=4)
        self.assertAlmostEqual(p["base_tok_j"], 0.25, places=4)
        self.assertAlmostEqual(p["tok_j_delta_pct"], 20.0, places=2)
        self.assertAlmostEqual(p["jpy_1m"], 28.70, places=2)
        self.assertAlmostEqual(p["base_jpy_1m"], 34.44, places=2)
        self.assertAlmostEqual(p["jpy_1m_delta"], -5.74, places=2)

    def test_cross_audit_rejects_delta_kld_above_threshold(self) -> None:
        res = ledger.audit_bundle([(ledger.KIND_TRACK1, _make_track1_raw(delta_kld=0.015))])
        self.assertEqual(res["verdict"], "REJECT")
        self.assertFalse(res["gates"]["kld_ok"])

    def test_cross_audit_rejects_zero_ssd_and_hard_locks(self) -> None:
        # pgmajfault_delta != 0
        rec_swap = _make_track1_raw(
            vmstat={"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 2}
        )
        res_swap = ledger.audit_bundle([(ledger.KIND_TRACK1, rec_swap)])
        self.assertEqual(res_swap["verdict"], "REJECT")
        self.assertFalse(res_swap["gates"]["zero_ssd_ok"])

        # STRATA_DRIVE_TEMP set
        rec_drive = _make_track1_raw(
            env={"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_DRIVE_TEMP": "/tmp/swap"}
        )
        res_drive = ledger.audit_bundle([(ledger.KIND_TRACK1, rec_drive)])
        self.assertEqual(res_drive["verdict"], "REJECT")
        self.assertFalse(res_drive["gates"]["hard_locks_ok"])
        self.assertFalse(res_drive["gates"]["zero_ssd_ok"])

        # STRATA_HC_Q8=1 or STRATA_KV_FP8=1
        rec_hc = _make_track1_raw(env={"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "0"})
        res_hc = ledger.audit_bundle([(ledger.KIND_TRACK1, rec_hc)])
        self.assertEqual(res_hc["verdict"], "REJECT")
        self.assertFalse(res_hc["gates"]["hard_locks_ok"])

        rec_fp8 = _make_track1_raw(env={"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "1"})
        res_fp8 = ledger.audit_bundle([(ledger.KIND_TRACK1, rec_fp8)])
        self.assertEqual(res_fp8["verdict"], "REJECT")
        self.assertFalse(res_fp8["gates"]["hard_locks_ok"])

    def test_cross_audit_rejects_m9_slow_or_stacking(self) -> None:
        slow = _make_m9()
        slow["metrics"]["throughput_tok_s"] = 92.5
        slow["gates"]["tok_s_ge_100"] = False
        slow["verdict"] = "FALLBACK_CONTROL_VECTOR"
        slow["fail_reasons"] = ["tok_s<100"]
        res_slow = ledger.audit_bundle([(ledger.KIND_M9, slow)])
        self.assertEqual(res_slow["verdict"], "REJECT")
        self.assertFalse(res_slow["gates"]["m9_ok"])

        stacked = _make_m9()
        stacked["gates"]["no_stacking_ok"] = False
        res_stack = ledger.audit_bundle([(ledger.KIND_M9, stacked)])
        self.assertEqual(res_stack["verdict"], "REJECT")
        self.assertFalse(res_stack["gates"]["m9_ok"])

    def test_cross_audit_rejects_needle_failure(self) -> None:
        bad_needle = _make_needle()
        bad_needle["verification"] = {
            "status": "2/3 FAIL",
            "passed": 2,
            "total": 3,
            "matched": {
                "jp_proper_noun": True,
                "en_numeric_passcode": False,
                "code_identifier": True,
            },
        }
        res = ledger.audit_bundle([(ledger.KIND_NEEDLE, bad_needle)])
        self.assertEqual(res["verdict"], "REJECT")
        self.assertFalse(res["gates"]["needle_ok"])

    def test_cross_audit_rocpd_zero_read_trap_blocks_profiling_claim(self) -> None:
        trapped = _make_rocpd(
            zero_read_trap=True,
            warnings=[
                "RDNA3 AUTO zero-read trap (GL2C_HIT==0 & GL2C_MISS==0): "
                "set power_dpm_force_performance_level=profile_standard (STABLE_STD)."
            ],
        )
        res_blocked = ledger.audit_bundle(
            [(ledger.KIND_TRACK1, _make_track1_raw()), (ledger.KIND_ROCPD, trapped)],
            profiling_claim=True,
        )
        self.assertEqual(res_blocked["verdict"], "BLOCKED")
        self.assertFalse(res_blocked["gates"]["rocpd_ok"])

        # Warning-only detection (even if zero_read_trap omitted/False)
        warn_only = _make_rocpd(
            zero_read_trap=False,
            warnings=["set profile_standard (STABLE_STD)"],
        )
        res_warn = ledger.audit_bundle([(ledger.KIND_ROCPD, warn_only)], profiling_claim=True)
        self.assertEqual(res_warn["verdict"], "BLOCKED")

        # When profiling_claim=False, non-blocking
        res_nonblock = ledger.audit_bundle(
            [(ledger.KIND_TRACK1, _make_track1_raw()), (ledger.KIND_ROCPD, trapped)],
            profiling_claim=False,
        )
        self.assertEqual(res_nonblock["verdict"], "ACCEPT")
        self.assertFalse(res_nonblock["gates"]["rocpd_ok"])

    def test_compact_json_strict_1600_char_budget(self) -> None:
        huge = {
            "schema": ledger.SCHEMA_NAME,
            "schema_version": ledger.SCHEMA_VERSION,
            "run_id": "r" * 400,
            "verdict": "REJECT",
            "reasons": ["very_long_reason_" + ("x" * 300) for _ in range(10)],
            "gates": {"kld_ok": False},
            "power": {"tok_j": 0.3, "jpy_1m": 28.7, "tok_j_delta_pct": 10.0, "extra": "z" * 1200},
        }
        compact = ledger.format_compact_json(huge)
        self.assertLessEqual(len(compact), 1600)
        parsed = json.loads(compact)
        self.assertEqual(parsed["verdict"], "REJECT")

    def test_cli_smoke_dry_run_ingest_audit_and_render_md(self) -> None:
        script = str(TOOLS_DIR / "benchmark_record_ledger.py")
        for flag in ("--smoke", "--dry-run"):
            proc = subprocess.run(
                [sys.executable, script, flag],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out = proc.stdout.strip()
            self.assertLessEqual(len(out), 1600)
            data = json.loads(out)
            self.assertEqual(data["verdict"], "ACCEPT")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            lpath = tmp / "run.jsonl"
            t1_path = tmp / "t1.json"
            n_path = tmp / "needle.json"
            t1_path.write_text(json.dumps(_make_track1_raw()), encoding="utf-8")
            n_path.write_text(json.dumps(_make_needle()), encoding="utf-8")

            p1 = subprocess.run(
                [sys.executable, script, "ingest", "--ledger", str(lpath), "-i", str(t1_path), "--run-id", "cli_run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            self.assertTrue(json.loads(p1.stdout)["appended"])

            p2 = subprocess.run(
                [sys.executable, script, "ingest", "--ledger", str(lpath), "-i", str(n_path), "--run-id", "cli_run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)
            self.assertTrue(json.loads(p2.stdout)["appended"])

            pa = subprocess.run(
                [sys.executable, script, "audit", "--ledger", str(lpath), "--run-id", "cli_run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(pa.returncode, 0, msg=pa.stderr)
            self.assertLessEqual(len(pa.stdout.strip()), 1600)
            self.assertEqual(json.loads(pa.stdout)["verdict"], "ACCEPT")

            pm = subprocess.run(
                [sys.executable, script, "render-md", "--ledger", str(lpath), "--run-id", "cli_run", "--with-audit"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(pm.returncode, 0, msg=pm.stderr)
            self.assertIn("| Timestamp (UTC) |", pm.stdout)
            self.assertIn("cli_run", pm.stdout)
            self.assertIn("Cross-Gate Audit", pm.stdout)

    def test_interoperates_with_live_track1_dry_run_output(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "track1_ab_evaluator.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        t1_suite = json.loads(proc.stdout)
        self.assertEqual(ledger.detect_record_kind(t1_suite), ledger.KIND_TRACK1)
        res = ledger.audit_bundle([(ledger.KIND_TRACK1, t1_suite)], run_id="live_t1")
        self.assertEqual(res["verdict"], "ACCEPT")


if __name__ == "__main__":
    unittest.main()
