#!/usr/bin/env python3
"""Hardware-free tests for tools/rx7800xt_fast_board_loop.py and RUN-FAST-BOARD-LOOP-LINUX.sh.

Compatible with both `pytest` and `python3 -m unittest`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_fast_board_loop as fbl  # noqa: E402
import rx7800xt_telemetry_common as tc  # noqa: E402


def _zero_swap() -> fbl.SwapSnapshot:
    return fbl.SwapSnapshot(
        mem_total_mib=32768.0,
        mem_avail_mib=24000.0,
        swap_total_kb=0,
        swap_free_kb=0,
        swap_used_kb=0,
        pswpin=0,
        pswpout=0,
        pgmajfault=0,
        swaps_active_count=0,
    )


def _idle_gpu() -> fbl.GpuSnapshot:
    return fbl.GpuSnapshot(
        gpu_busy_pct=2.0,
        vram_total_mib=16368.0,
        vram_used_mib=512.0,
        vram_free_mib=15856.0,
        source="card0",
    )


class TestFastBoardLoop(unittest.TestCase):
    def test_native_prompt_receipt_long_exact_without_token_list_copies(self):
        import tracemalloc
        ids=list(range(100000))
        stdout="noise\nprompt : " + " ".join(map(str,ids)) + "\noutput : 1\n"
        r=fbl.RunExecutionResult("s","A",0,1,0,12,1,stdout=stdout,tokens=[1],tokens_generated=1)
        tracemalloc.start()
        self.assertIsNone(fbl._native_timing_evidence(r,ids,1))
        peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        self.assertLess(peak,500000)
        r.stdout=stdout+"prompt : 0\n"
        self.assertEqual(fbl._native_timing_evidence(r,ids,1),"missing_or_different_prompt_receipt")
        r.stdout="prompt : 00 1\n"
        self.assertEqual(fbl._native_timing_evidence(r,[0,1],1),"missing_or_different_prompt_receipt")
        r.stdout="noise\rprompt : 0 1\routput : 1"
        self.assertIsNone(fbl._native_timing_evidence(r,[0,1],1))

    def test_dirty_timestamp_nul_paths_and_rename(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def git(*parts): return subprocess.check_output(["git","-C",str(root),*parts],stderr=subprocess.DEVNULL)
            git("init"); (root/"old").write_text("x");git("add","old");git("-c","user.name=test","-c","user.email=test@example.invalid","commit","-m","base")
            file=root/"日本語 -> 名前\n.cpp";git("mv","old",file.name)
            mt=time.time()-10;os.utime(file,(mt,mt))
            self.assertAlmostEqual(fbl._newest_dirty_git_mtime(root,time.time()),mt,places=3)
            nested=root/"new folder";nested.mkdir();other=nested/"untracked.cpp";other.write_text("x")
            self.assertAlmostEqual(fbl._newest_dirty_git_mtime(root,time.time()),other.stat().st_mtime,places=3)

    def test_unknown_or_regressing_swap_counters_are_not_zero_swap(self):
        r=fbl.RunExecutionResult("s","A",0,1,0,12,1,swap_pre=fbl.SwapSnapshot(pswpin=4,pswpout=9),swap_post=fbl.SwapSnapshot(pswpin=1,pswpout=9))
        self.assertEqual(fbl.evaluate_early_stop(r),"swap_evidence_unavailable_or_reset")
        r.swap_post=fbl.SwapSnapshot(pswpin=4,pswpout=9,observed=False)
        self.assertEqual(fbl.evaluate_early_stop(r),"swap_evidence_unavailable_or_reset")
        self.assertIsNone(fbl.evaluate_early_stop(r,allow_swap_for_debug=True))


    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fbl_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.fake_bin = self.tmp_dir / "strata"
        self.fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR)
        self.fake_model = self.tmp_dir / "heretic-iq3xxs.gguf"
        self.fake_model.write_bytes(b"GGUF-MOCK-HEADER-PAYLOAD" * 64)
        self.fake_drafter = self.tmp_dir / "dflash2-agent-q4.df2p"
        self.fake_drafter.write_bytes(b"DF2P-MOCK-DRAFTER" * 32)
        self.out_dir = self.tmp_dir / "out"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_cfg(self, **overrides) -> fbl.LoopConfig:
        kwargs = dict(
            mode="ab",
            binary=str(self.fake_bin),
            model=str(self.fake_model),
            drafter=str(self.fake_drafter),
            prompt_ids=["ja.ids", "code.ids"],
            context_len=8192,
            rounds=3,
            out_dir=str(self.out_dir),
            mock_runner=True,
            repo_root=REPO_ROOT,
        )
        kwargs.update(overrides)
        return fbl.LoopConfig(**kwargs)

    # ------------------------------------------------------------------
    # 1. Stage 1 — Preflight provenance, 0-swap, and GPU idle/VRAM checks
    # ------------------------------------------------------------------
    def test_native_loop_passes_real_cli_flags_and_rejects_missing_output(self) -> None:
        prompt = self.tmp_dir / "prompt.ids"
        prompt.write_text("7 8 9\n", encoding="utf-8")
        fixture = """#!/usr/bin/python3
import argparse
from pathlib import Path
p = argparse.ArgumentParser(allow_abbrev=False)
for opt in ('native', 'tokens-file', 'draft', 'draft-model', 'draft-fallback'):
    p.add_argument('--' + opt, required=True)
p.add_argument('--max-context', type=int, required=True)
p.add_argument('--max-new', type=int, required=True)
p.add_argument('--omit-output', action='store_true')
a = p.parse_args()
assert Path(a.tokens_file).read_text().split() == ['7', '8', '9']
assert a.max_context == 8192 and a.draft == 'dflash2' and a.draft_fallback == 'none'
if not a.omit_output:
    print('output  :' + ' 42' * a.max_new)
print('prompt  : 7 8 9')
print(f'decode                   {a.max_new} tokens in 10.0 ms  ->  100.00 tok/s')
"""
        self.fake_bin.write_text(fixture, encoding="utf-8")
        cfg = self._base_cfg(mode="ab", rounds=1, mock_runner=False, live_telemetry=False,
                             tokens_file=str(prompt), max_new=12)
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertEqual(report["status"], "PASS")
        cfg.cand_flags = ["--omit-output"]
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertIn("missing_output_token_ids", report["early_stop_reason"])

    def test_native_prompt_mutation_stops_before_ab(self) -> None:
        prompt = self.fake_bin.parent / "mutating_prompt.txt"
        prompt.write_text("7 8 9", encoding="utf-8")
        self.fake_bin.write_text(f"""#!{sys.executable}
import argparse
from pathlib import Path
p = argparse.ArgumentParser()
for opt in ('native', 'tokens-file', 'draft', 'draft-model', 'draft-fallback'):
    p.add_argument('--' + opt, required=True)
p.add_argument('--max-context', type=int)
p.add_argument('--max-new', type=int)
a = p.parse_args()
assert a.max_new == 8
print('prompt  : 7 8 9')
print('output  :' + ' 42' * a.max_new)
print(f'decode {{a.max_new}} tokens in 10.0 ms -> 100.00 tok/s')
Path(a.tokens_file).write_text('1 2 3')
""", encoding="utf-8")
        cfg = self._base_cfg(mode="ab", rounds=1, mock_runner=False, live_telemetry=False,
                             tokens_file=str(prompt), max_new=12)
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertEqual(report["early_stop_reason"], "artifact_changed_during_run:tokens_file")
        self.assertEqual(report["status"], "EARLY_STOP")
        self.assertIsNone(report["ab"])

    def test_native_qualify_refuses_mock_gates(self) -> None:
        cfg = self._base_cfg(mode="qualify", mock_runner=False)
        with self.assertRaisesRegex(fbl.PreflightError, "standalone KLD"):
            fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})

    def test_missing_pair_token_evidence_is_unknown(self) -> None:
        runner = fbl.MockRunner()
        arms = [runner.run_step(label=arm + "1", arm=arm, cmd=[], env={}, is_timed=True)
                for arm in ("A", "B")]
        for arm in arms:
            arm.tokens = []
            arm.token_hash = ""
        self.assertIsNone(fbl.compute_paired_ab_summary(arms[:1], arms[1:])["pairs"][0]["exact_token_match"])

    def test_preflight_records_exact_provenance(self) -> None:
        cfg = self._base_cfg(
            mode="smoke",
            base_flags=["--spec", "5"],
            cand_flags=["--spec", "6"],
            extra_args=["--no-prefill-borrow"],
        )
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
        prov = report["provenance"]
        self.assertNotEqual(prov["git_commit"], "unknown")
        self.assertIsInstance(prov["git_dirty"], bool)
        self.assertEqual(len(prov["binary_sha256"]), 64)
        self.assertEqual(prov["model_id"], "heretic-iq3xxs.gguf")
        self.assertEqual(len(prov["model_sha256_head"]), 64)
        self.assertEqual(prov["drafter_id"], "dflash2-agent-q4.df2p")
        self.assertEqual(prov["prompt_ids"], ["ja.ids", "code.ids"])
        self.assertEqual(prov["context_len"], 8192)
        self.assertEqual(prov["flags"]["base_flags"], ["--spec", "5"])
        self.assertEqual(prov["flags"]["cand_flags"], ["--spec", "6"])
        self.assertIn("rocm_version", prov)

    def test_preflight_fails_fast_on_nonzero_swap(self) -> None:
        dirty_swap = lambda: fbl.SwapSnapshot(swap_total_kb=1048576, swap_free_kb=1000000, swap_used_kb=48576)
        cfg = self._base_cfg(mode="smoke", allow_swap_for_debug=False)
        with self.assertRaises(fbl.PreflightError) as ctx:
            fbl.run_board_loop(cfg, swap_probe=dirty_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertIn("0-swap violated", str(ctx.exception))

    def test_preflight_allows_swap_only_for_debug_and_blocks_release_gate(self) -> None:
        dirty_swap = lambda: fbl.SwapSnapshot(swap_total_kb=1048576, swap_free_kb=1000000, swap_used_kb=48576)
        cfg = self._base_cfg(mode="qualify", allow_swap_for_debug=True, rounds=2)
        report = fbl.run_board_loop(cfg, swap_probe=dirty_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertFalse(report["release_gate_eligible"])
        self.assertEqual(report["status"], "QUALIFY_FAIL")
        self.assertFalse(report["release_gate_checklist"]["zero_swap"]["pass"])

    def test_preflight_fails_fast_when_gpu_busy_or_low_vram(self) -> None:
        busy_gpu = lambda: fbl.GpuSnapshot(gpu_busy_pct=75.0, vram_total_mib=16368.0, vram_used_mib=1024.0, vram_free_mib=15344.0, source="card0")
        with self.assertRaises(fbl.PreflightError) as ctx:
            fbl.run_board_loop(self._base_cfg(mode="smoke"), swap_probe=_zero_swap, gpu_probe=busy_gpu, os_env={})
        self.assertIn("GPU not idle", str(ctx.exception))

        low_vram = lambda: fbl.GpuSnapshot(gpu_busy_pct=1.0, vram_total_mib=16368.0, vram_used_mib=10000.0, vram_free_mib=6368.0, source="card0")
        with self.assertRaises(fbl.PreflightError) as ctx2:
            fbl.run_board_loop(self._base_cfg(mode="smoke"), swap_probe=_zero_swap, gpu_probe=low_vram, os_env={})
        self.assertIn("Insufficient free VRAM", str(ctx2.exception))

    # ------------------------------------------------------------------
    # 2. Stage 2 — Focused Smoke Early Stop
    # ------------------------------------------------------------------
    def test_smoke_early_stop_on_nonzero_exit_nan_mismatch_swap_vram(self) -> None:
        cases = [
            ("early_stop_exit", {}, "nonzero_exit:139"),
            ("early_stop_nan", {}, "nan_or_inf_logits"),
            ("early_stop_mismatch", {"expected_token_hash": "a1b2c3d4e5f6"}, "exact_token_mismatch"),
            ("early_stop_swap", {}, "swap_spill"),
            ("early_stop_vram", {}, "vram_spill"),
        ]
        for scenario, extra, expected_prefix in cases:
            with self.subTest(scenario=scenario):
                out_sub = self.tmp_dir / f"out_{scenario}"
                runner = fbl.MockRunner(scenario=scenario)
                cfg = self._base_cfg(mode="ab", out_dir=str(out_sub), mock_scenario=scenario, **extra)
                report = fbl.run_board_loop(
                    cfg, runner=runner, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={}
                )
                self.assertEqual(report["status"], "EARLY_STOP")
                self.assertIsNotNone(report["early_stop_reason"])
                self.assertTrue(report["early_stop_reason"].startswith(expected_prefix))
                self.assertIsNone(report["ab"])
                self.assertEqual(len(runner.call_history), 1)
                self.assertFalse(report["release_gate_eligible"])
                self.assertTrue((out_sub / "fast_board_loop_report.json").is_file())
                self.assertTrue((out_sub / "fast_board_loop_report.md").is_file())

    # ------------------------------------------------------------------
    # 3. Stage 3 — Controlled Paired A/B, Cold vs Warm, Profiler Excluded
    # ------------------------------------------------------------------
    def test_interleaved_ab_order_cold_vs_warm_and_paired_deltas(self) -> None:
        runner = fbl.MockRunner(scenario="ok")
        cfg = self._base_cfg(mode="ab", rounds=3)
        report = fbl.run_board_loop(
            cfg, runner=runner, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={}
        )
        self.assertEqual(report["status"], "PASS")
        self.assertFalse(report["release_gate_eligible"])
        self.assertTrue(report["screening_only"])

        labels = [lbl for lbl, _, _ in runner.call_history]
        self.assertEqual(labels, ["smoke", "A1", "B1", "A2", "B2", "A3", "B3"])

        ab = report["ab"]
        self.assertEqual(ab["rounds"], 3)
        self.assertEqual(ab["schedule_order"], ["A1", "B1", "A2", "B2", "A3", "B3"])

        cold = ab["cold_metrics"]
        warm = ab["warm_metrics"]
        self.assertAlmostEqual(cold["a_cold_load_warmup_s_median"], 0.52, places=3)
        self.assertAlmostEqual(cold["b_cold_load_warmup_s_median"], 0.51, places=3)
        self.assertAlmostEqual(warm["a_warm_steady_tok_s_median"], 220.2, places=2)
        self.assertAlmostEqual(warm["b_warm_steady_tok_s_median"], 232.25, places=2)
        self.assertAlmostEqual(warm["paired_delta_tok_s_median"], 12.05, places=2)
        self.assertGreater(warm["paired_delta_pct_median"], 5.0)
        self.assertLess(warm["paired_delta_ms_median"], 0.0)
        self.assertTrue(warm["all_pairs_improved"])
        self.assertIsNotNone(warm["ci95_delta_tok_s"])
        self.assertEqual(len(warm["ci95_delta_tok_s"]), 2)
        self.assertLess(warm["ci95_delta_tok_s"][0], warm["ci95_delta_tok_s"][1])

    def test_profiler_strictly_rejected_in_timing_runs(self) -> None:
        bad_configs = [
            self._base_cfg(extra_args=["rocprofv3", "--hip-trace"]),
            self._base_cfg(cand_flags=["--sys-trace"]),
            self._base_cfg(cand_flags=["--stage-timing"]),
            self._base_cfg(base_flags=["/opt/rocm/bin/rocprof"]),
            self._base_cfg(cand_env={"HSA_TOOLS_LIB": "/opt/rocm/lib/librocprofiler-sdk.so"}),
            self._base_cfg(cand_env={"STRATA_COMMIT_TIMING": "1"}),
            self._base_cfg(cand_env={"STRATA_DRAFT_TIMING": "1"}),
            self._base_cfg(cand_env={"STRATA_MTP_PROFILE": "1"}),
            self._base_cfg(cand_env={"STRATA_IO_STATS": "1"}),
            self._base_cfg(cand_env={"STRATA_ROUTE_STATS": "1"}),
            self._base_cfg(cand_env={"STRATA_VERIFY_PROFILE": "1"}),
            self._base_cfg(cand_env={"STRATA_Q4_PROFILE": "1"}),
        ]
        for idx, cfg in enumerate(bad_configs):
            with self.subTest(case=idx):
                with self.assertRaises(fbl.ProfilerInTimingError):
                    fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})

    def test_stats_flag_and_zero_env_allowed_in_timing_runs(self) -> None:
        cfg = self._base_cfg(
            mode="smoke",
            cand_flags=["--stats"],
            cand_env={"STRATA_COMMIT_TIMING": "0", "STRATA_Q4_PROFILE": ""},
        )
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertEqual(report["status"], "PASS")

    def test_separate_profile_stage_allowed_and_isolated(self) -> None:
        runner = fbl.MockRunner(scenario="ok")
        cfg = self._base_cfg(mode="ab", rounds=2, profile_stage=True)
        report = fbl.run_board_loop(
            cfg, runner=runner, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={}
        )
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["profile"]["executed"])
        self.assertEqual(report["profile"]["returncode"], 0)
        self.assertIn("rocprofv3", report["profile"]["command"])
        labels = [lbl for lbl, _, _ in runner.call_history]
        self.assertEqual(labels, ["smoke", "A1", "B1", "A2", "B2", "profile"])
        self.assertGreaterEqual(report["timings"]["profile_s"], 0.0)

    # ------------------------------------------------------------------
    # 4. Live Popen Background Telemetry Sampling & Auto Build Meta Pickup
    # ------------------------------------------------------------------
    def test_subprocess_runner_live_popen_sampling_and_strata_output(self) -> None:
        # Real lightweight Python script simulating a short Strata run without printing peak_vram
        script = self.tmp_dir / "fake_strata.py"
        script.write_text(
            "import time\n"
            "time.sleep(0.08)\n"
            "print('strata generate: 12800 MiB of weights loaded from model.gguf in 0.42 s')\n"
            "print('prefill 512 tokens in 105.0 ms  ->  4876.19 tok/s  (time to first token 110.5 ms)')\n"
            "print('decode 128 tokens in 569.5 ms  ->  224.76 tok/s')\n"
            "print('  per token 4.449 ms/token')\n"
            "print('speculation 32 rounds of 4, drafts accepted 96 of 128 (0.750), 4.00 tokens per round')\n"
            "print('  token graph wait for rings 0.010 pool 0.004 ms/token (1 flushes over 128 positions)')\n"
            "print('output  : 101 202 303')\n",
            encoding="utf-8",
        )

        def _live_gpu() -> tc.GpuTelemetrySample:
            return tc.GpuTelemetrySample(
                source="sysfs",
                card="card1",
                gpu_busy_percent=97.0,
                vram_total_mib=16384.0,
                vram_used_mib=13800.0,
                vram_free_mib=2584.0,
                gtt_used_mib=420.0,
                edge_temp_c=66.0,
                junction_temp_c=82.5,
                mem_temp_c=76.0,
                power_w=215.0,
                fan_rpm=1900,
                sclk_mhz=2430,
                mclk_mhz=1218,
                power_profile="COMPUTE",
            )

        runner = fbl.SubprocessRunner(
            swap_probe=_zero_swap,
            gpu_probe=_idle_gpu,
            live_telemetry=True,
            telemetry_interval_s=0.02,
            live_gpu_probe=_live_gpu,
            live_swap_probe=_zero_swap,
            rss_probe=lambda pid: (2400.0, 3100.0),
        )
        res = runner.run_step(
            label="smoke",
            arm="smoke",
            cmd=[sys.executable, str(script)],
            env={},
            is_timed=True,
        )
        self.assertEqual(res.returncode, 0)
        self.assertGreaterEqual(res.telemetry_samples, 3)
        self.assertEqual(res.gpu_busy_mean_pct, 97.0)
        self.assertEqual(res.gpu_busy_p95_pct, 97.0)
        self.assertEqual(res.gpu_busy_max_pct, 97.0)
        # VRAM peak populated from live sysfs even though stdout didn't print peak_vram!
        self.assertEqual(res.vram_peak_mib, 13800.0)
        self.assertEqual(res.peak_vram_mib, 13800.0)
        self.assertEqual(res.gtt_peak_mib, 420.0)
        self.assertEqual(res.edge_temp_max_c, 66.0)
        self.assertEqual(res.junction_temp_max_c, 82.5)
        self.assertEqual(res.mem_temp_max_c, 76.0)
        self.assertEqual(res.power_mean_w, 215.0)
        self.assertEqual(res.power_max_w, 215.0)
        self.assertEqual(res.sclk_mean_mhz, 2430.0)
        self.assertEqual(res.sclk_min_mhz, 2430)
        self.assertEqual(res.mclk_mean_mhz, 1218.0)
        self.assertEqual(res.fan_max_rpm, 1900)
        self.assertEqual(res.ram_avail_min_mib, 24000.0)
        self.assertEqual(res.process_max_rss_mib, 3100.0)
        self.assertFalse(res.thermal_throttle_suspected)
        # Parsed Strata inference metrics
        self.assertAlmostEqual(res.decode_tok_s, 224.76, places=2)
        self.assertAlmostEqual(res.prefill_tok_s, 4876.19, places=2)
        self.assertAlmostEqual(res.ttft_ms, 110.5, places=1)
        self.assertAlmostEqual(res.tpot_ms, 4.449, places=3)
        self.assertAlmostEqual(res.mtp_accept_rate, 0.75, places=3)
        self.assertAlmostEqual(res.spec_accept_len, 4.0, places=2)
        self.assertEqual(res.hip_graph_hits, 128)
        self.assertEqual(res.tokens_generated, 128)
        self.assertEqual(res.tokens, [101, 202, 303])

    def test_auto_edit_to_first_valid_result_from_build_meta(self) -> None:
        build_dir = self.tmp_dir / "build-rx7800xt-fast"
        build_dir.mkdir()
        binary = build_dir / "strata"
        binary.write_bytes(self.fake_bin.read_bytes())
        started_epoch = time.time() - 42.5
        (build_dir / fbl.LAST_BUILD_META_FILENAME).write_text(
            json.dumps({
                "build_started_epoch": started_epoch,
                "build_finished_epoch": time.time(),
                "target_binary_sizes_bytes": {"strata": binary.stat().st_size},
                "target_binary_artifacts":{"strata":{"path":"strata","identity":list(fbl.stat_identity(binary.stat()))}},
                "git_commit": "abcdef123456",
                "targets": ["strata"],
                "total_s": 15.0,
            }),
            encoding="utf-8",
        )
        cfg = self._base_cfg(mode="smoke", binary=str(binary), build_dir=str(build_dir), edit_timestamp=None)
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertIsNotNone(report["timings"]["edit_to_first_valid_result_s"])
        self.assertGreaterEqual(report["timings"]["edit_to_first_valid_result_s"], 42.0)
        self.assertTrue(report["timings"]["edit_timestamp_source"].startswith("build_meta:"))
        # An in-place same-size replacement with restored mtime must not
        # accidentally borrow the preceding build's elapsed-time receipt.
        previous=binary.stat()
        binary.write_bytes(b"x"*previous.st_size)
        os.utime(binary,ns=(previous.st_atime_ns,previous.st_mtime_ns))
        _, stale_source=fbl.resolve_edit_timestamp(cfg,time.time())
        self.assertFalse(stale_source.startswith("build_meta:"))
        cfg.binary = str(self.fake_bin)  # same basename/bytes, not the artifact from that build
        ts, source = fbl.resolve_edit_timestamp(cfg, time.time())
        self.assertFalse(source.startswith("build_meta:"))
        self.assertNotEqual(ts, started_epoch)

    def test_nested_binary_build_receipt_uses_exact_relative_artifact(self):
        root=self.tmp_dir/"nested";(root/"bin").mkdir(parents=True)
        binary=root/"bin"/"strata";binary.write_bytes(b"new artifact")
        started=time.time()-3
        (root/fbl.LAST_BUILD_META_FILENAME).write_text(json.dumps({
            "build_started_epoch":started,"build_finished_epoch":time.time(),
            "target_binary_artifacts":{"strata":{"path":"bin/strata","identity":list(fbl.stat_identity(binary.stat()))}}}))
        cfg=self._base_cfg(binary=str(binary),build_dir="",edit_timestamp=None)
        stamp,source=fbl.resolve_edit_timestamp(cfg,time.time())
        self.assertEqual(stamp,started)
        self.assertTrue(source.startswith("build_meta:"))

    # ------------------------------------------------------------------
    # 5. Stage 4 — Structured JSON + Markdown Report & Full Telemetry
    # ------------------------------------------------------------------
    def test_structured_json_and_markdown_report_and_telemetry(self) -> None:
        cfg = self._base_cfg(mode="ab", rounds=2, compare_old_loop_s=120.0, hands_on_steps=1)
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})

        json_path = Path(report["artifacts"]["json"])
        md_path = Path(report["artifacts"]["markdown"])
        self.assertTrue(json_path.is_file())
        self.assertTrue(md_path.is_file())

        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        for key in (
            "preflight_s",
            "load_warmup_s",
            "smoke_s",
            "ab_s",
            "profile_s",
            "report_s",
            "edit_to_first_valid_result_s",
            "edit_timestamp_source",
        ):
            self.assertIn(key, loaded["timings"])
        self.assertIsNotNone(loaded["timings"]["edit_to_first_valid_result_s"])

        tel = loaded["telemetry"]
        for hw_key in (
            "gpu_occupancy_pct",
            "gpu_active_ratio",
            "gpu_busy_mean_pct",
            "gpu_busy_p95_pct",
            "gpu_busy_max_pct",
            "vram_peak_mib",
            "gtt_peak_mib",
            "gtt_delta_mib",
            "edge_temp_max_c",
            "junction_temp_max_c",
            "mem_temp_max_c",
            "power_mean_w",
            "power_max_w",
            "sclk_mean_mhz",
            "sclk_min_mhz",
            "mclk_mean_mhz",
            "fan_max_rpm",
            "ram_avail_min_mib",
            "pgmajfault_delta",
            "process_max_rss_mib",
            "thermal_throttle_suspected",
            "hands_on_steps",
        ):
            self.assertIn(hw_key, tel)
        self.assertGreater(tel["gpu_occupancy_pct"], 0.0)
        self.assertGreater(tel["vram_peak_mib"], 0.0)
        self.assertGreaterEqual(tel["gpu_active_ratio"], 0.0)
        self.assertLessEqual(tel["gpu_active_ratio"], 1.0)
        self.assertEqual(tel["hands_on_steps"], 1)

        inf = loaded["inference_telemetry"]
        for inf_key in (
            "ttft_ms",
            "prefill_tok_s",
            "decode_tok_s",
            "tpot_ms",
            "mtp_accept_rate",
            "spec_accept_len",
            "hip_graph_hits",
            "tokens_generated",
        ):
            self.assertIn(inf_key, inf)
            self.assertIsNotNone(inf[inf_key])

        self.assertIsNotNone(loaded["loop_comparison"])
        self.assertGreater(loaded["loop_comparison"]["time_saved_s"], 0.0)

        md_text = md_path.read_text(encoding="utf-8")
        self.assertIn("RX 7800 XT Fast Board Validation Report", md_text)
        self.assertIn("## Live Hardware Telemetry", md_text)
        self.assertIn("## Inference Metrics", md_text)
        self.assertIn("Cold Load+Warmup Median", md_text)
        self.assertIn("Warm Steady Throughput Median", md_text)
        self.assertIn("gpu_occupancy_pct", md_text)
        self.assertIn("vram_peak_mib", md_text)
        self.assertIn("decode_tok_s", md_text)
        self.assertIn("ttft_ms", md_text)

    # ------------------------------------------------------------------
    # 6. Release Gate Preservation (--mode smoke|ab|qualify)
    # ------------------------------------------------------------------
    def test_qualify_mode_passes_all_release_gates(self) -> None:
        cfg = self._base_cfg(mode="qualify", rounds=2)
        report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
        self.assertEqual(report["status"], "PASS")
        self.assertFalse(report["screening_only"])
        self.assertFalse(report["release_gate_eligible"])
        checklist = report["release_gate_checklist"]
        for gate in ("paired_ab", "exact_token_or_kld", "needle_32k", "long_context", "zero_swap"):
            self.assertIn(gate, checklist)
            self.assertTrue(checklist[gate]["pass"], f"Expected gate {gate} to pass")

    def test_qualify_mode_fails_when_needle_or_kld_fails(self) -> None:
        for scenario, failed_gate in (
            ("qualify_fail_needle", "needle_32k"),
            ("qualify_fail_kld", "exact_token_or_kld"),
        ):
            with self.subTest(scenario=scenario):
                out_sub = self.tmp_dir / f"out_{scenario}"
                cfg = self._base_cfg(mode="qualify", rounds=2, out_dir=str(out_sub), mock_scenario=scenario)
                report = fbl.run_board_loop(cfg, swap_probe=_zero_swap, gpu_probe=_idle_gpu, os_env={})
                self.assertEqual(report["status"], "QUALIFY_FAIL")
                self.assertFalse(report["release_gate_eligible"])
                self.assertFalse(report["release_gate_checklist"][failed_gate]["pass"])

    # ------------------------------------------------------------------
    # 7. CLI --dry-run, --mock-runner, and Bash Wrapper
    # ------------------------------------------------------------------
    def test_cli_dry_run_and_bash_wrapper(self) -> None:
        out_dry = self.tmp_dir / "out_dry"
        wrapper = TOOLS_DIR / "RUN-FAST-BOARD-LOOP-LINUX.sh"
        self.assertTrue(wrapper.is_file())
        proc = subprocess.run(
            [
                "bash",
                str(wrapper),
                "--mode", "qualify",
                "--dry-run",
                "--mock-runner",
                "--rounds", "2",
                "--binary", str(self.fake_bin),
                "--model", str(self.fake_model),
                "--out-dir", str(out_dry),
                "--allow-swap-for-debug",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        self.assertIn("[DRY_RUN]", proc.stdout)
        rep = json.loads((out_dry / "fast_board_loop_report.json").read_text(encoding="utf-8"))
        self.assertTrue(rep["dry_run"])
        self.assertFalse(rep["release_gate_eligible"])
        self.assertTrue(len(rep["dry_run_plan"]) >= 5)

    def test_cli_rejects_profiler_in_timing_with_exit_2(self) -> None:
        rc = fbl.main([
            "--mode", "ab",
            "--mock-runner",
            "--extra-args", "rocprofv3 --hip-trace",
            "--out-dir", str(self.tmp_dir / "out_prof_err"),
            "--allow-swap-for-debug",
        ])
        self.assertEqual(rc, 2)


    # ------------------------------------------------------------------
    # 8. Adversarial tests: timeout cleanup, malformed/future meta, bench flags
    # ------------------------------------------------------------------
    def test_subprocess_runner_timeout_kills_child_and_stops_sampler_thread(self) -> None:
        import threading

        sleeper = self.tmp_dir / "hang.py"
        sleeper.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

        runner = fbl.SubprocessRunner(
            swap_probe=_zero_swap,
            gpu_probe=_idle_gpu,
            timeout_s=0.15,
            live_telemetry=True,
            telemetry_interval_s=0.03,
            live_gpu_probe=lambda: tc.GpuTelemetrySample(source="sysfs", gpu_busy_percent=50.0),
            live_swap_probe=_zero_swap,
            rss_probe=lambda pid: (128.0, 256.0),
        )
        t0 = time.monotonic()
        res = runner.run_step(
            label="timeout_test",
            arm="smoke",
            cmd=[sys.executable, str(sleeper)],
            env={},
            is_timed=True,
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(res.returncode, 124)
        self.assertIn("timed out", res.stderr)
        self.assertLess(elapsed, 3.0)
        self.assertGreaterEqual(res.telemetry_samples, 2)
        alive_samplers = [t for t in threading.enumerate() if t.name == "rx7800xt-telemetry-sampler" and t.is_alive()]
        self.assertEqual(alive_samplers, [])

    def test_resolve_edit_timestamp_handles_malformed_bool_nan_and_future_meta(self) -> None:
        now = time.time()
        for bad_name, content in (
            ("malformed", "{not valid json"),
            ("bool_val", json.dumps({"build_started_epoch": True})),
            ("future_val", json.dumps({"build_started_epoch": now + 3600.0})),
            ("zero_val", json.dumps({"build_started_epoch": 0})),
        ):
            with self.subTest(case=bad_name):
                bdir = self.tmp_dir / f"build_{bad_name}"
                bdir.mkdir()
                (bdir / fbl.LAST_BUILD_META_FILENAME).write_text(content, encoding="utf-8")
                cfg = self._base_cfg(mode="smoke", build_dir=str(bdir), edit_timestamp=None, repo_root=self.tmp_dir)
                ts, src = fbl.resolve_edit_timestamp(cfg, now)
                self.assertIsNone(ts)
                self.assertEqual(src, "loop_start")

        # Future CLI --edit-timestamp must also be rejected cleanly
        cfg_future_cli = self._base_cfg(mode="smoke", edit_timestamp=now + 600.0, repo_root=self.tmp_dir)
        ts_cli, src_cli = fbl.resolve_edit_timestamp(cfg_future_cli, now)
        self.assertIsNone(ts_cli)
        self.assertEqual(src_cli, "loop_start")

    def test_bench_scripts_do_not_pass_stage_timing_on_timed_runs(self) -> None:
        for script_name in ("BENCH-WAVE-XY-AB-LINUX.sh", "BENCH-LONGCTX-RX7800XT-LINUX.sh"):
            content = (TOOLS_DIR / script_name).read_text(encoding="utf-8")
            self.assertNotIn(
                "--stage-timing",
                content,
                f"{script_name} must not pass --stage-timing on timed benchmark runs",
            )

if __name__ == "__main__":
    unittest.main()
