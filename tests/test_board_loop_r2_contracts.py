"""Hardware-free regression controls for build and board measurement workflows."""
import shutil
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rx7800xt_build_loop_timer as build
import rx7800xt_fast_board_loop as board
import ci_hardware_free_all as ci


def key(flags=(), launcher="/usr/bin/ccache"):
    return build.compute_and_verify_cache_key(
        rocm_path="/opt/rocm", gpu_targets="gfx1101", build_type="Release",
        extra_flags=flags, hipcc_version_override="10.2",
        which=lambda name: launcher if name == "ccache" else None)


def run_mock_board(cfg, **kwargs):
    # Deterministic host regressions must not sample the developer's real GPU/swap.
    return board.run_board_loop(cfg, os_env={}, gpu_probe=board.GpuSnapshot,
                                swap_probe=board.SwapSnapshot, **kwargs)


class BuildContract(unittest.TestCase):
    def test_cmake_last_value_wins(self):
        self.assertNotEqual(key(["-DX=1","-DX=2"]).fingerprint_sha256,
                            key(["-DX=2","-DX=1"]).fingerprint_sha256)

    def test_launcher_relocation_reconfigures(self):
        self.assertNotEqual(key().fingerprint_sha256, key(launcher="/custom/ccache").fingerprint_sha256)

    def test_native_compiler_content_and_extra_dependencies_bound(self):
        with patch.dict(os.environ, {"CCACHE_EXTRAFILES": "/fixture/sysroot", "CCACHE_NAMESPACE":"custom"}):
            env = build.sanitized_build_env(key())
        self.assertEqual(env["CCACHE_COMPILERCHECK"], "content")
        self.assertEqual(env["CCACHE_EXTRAFILES"], "/fixture/sysroot")
        self.assertIn("custom", env["CCACHE_NAMESPACE"])
        self.assertIn(key().fingerprint_sha256, env["CCACHE_NAMESPACE"])

    def test_refuse_arbitrary_clean_directory_and_wrong_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "engine"
            src.mkdir()
            (src / "code.cpp").touch()
            self.assertIsNotNone(build.validate_clean_target(src, Path(tmp)))
            (src / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/another/engine\n")
            self.assertIsNotNone(build.validate_clean_target(src, Path(tmp)))

    def test_malformed_stamp_is_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/build.CACHE_STAMP_FILENAME).write_text("[]")
            self.assertIsNone(build.read_cache_stamp(Path(tmp)))

    def test_precheck_empty_selection_is_failure(self):
        cmds, _ = build.build_precheck_commands(repo_root=ROOT, precheck_build_dir=Path("/absent"),
            generator="Ninja", jobs=2, which=lambda _: None)
        self.assertIn("--no-tests=error", next(cmd for cmd in cmds if cmd[0] == "ctest"))


    @unittest.skipUnless(shutil.which("cmake"), "requires host cmake")
    def test_warm_reconfigure_really_clears_disabled_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine, out = root/"engine", root/"build"
            engine.mkdir()
            (engine/"CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\nproject(probe NONE)\n")
            def configure(rep, link, extra, previous=()):
                cmd = build.build_configure_command(repo_root=root, build_dir=out,
                    generator="Unix Makefiles", linker_flag=link, cache_report=rep, rocm_path="/test",
                    gpu_targets="gfx1101", build_type="Release", fast_hip_build=True, znver5=True,
                    build_tests=False, extra_cmake_args=extra, previous_extra_defines=previous)
                subprocess.run(cmd, capture_output=True, check=True)
                return (out/"CMakeCache.txt").read_text()
            cache = configure(key(), "-fuse-ld=mold", ["-DEXPERIMENT=1"])
            self.assertIn("EXPERIMENT:UNINITIALIZED=1", cache)
            rep = build.compute_and_verify_cache_key(rocm_path="/r", gpu_targets="gfx1101",
                build_type="Release", extra_flags=[], disable_cache=True, hipcc_version_override="10.2")
            cache = configure(rep, None, [], ["EXPERIMENT", "*"])
            self.assertNotIn("EXPERIMENT:", cache)
            self.assertNotIn("=-fuse-ld=mold", cache)
            self.assertNotIn("=/usr/bin/ccache", cache)
            self.assertIn("STRATA_ENABLE_HIP:UNINITIALIZED=ON", cache)
            self.assertIsNone(build.validate_clean_target(out, root))


class BoardContract(unittest.TestCase):
    def test_partial_gpu_read_is_not_zero_busy(self):
        sample = board.tc.GpuTelemetrySample(source="sysfs", vram_total_mib=16384,
                           vram_free_mib=16000, vram_used_mib=384)
        with patch.object(board.tc, "read_gpu_telemetry_sample", return_value=sample):
            self.assertEqual(board.read_gpu_snapshot().source, "unavailable")
        sample.gpu_busy_percent = 0
        with patch.object(board.tc, "read_gpu_telemetry_sample", return_value=sample):
            self.assertNotEqual(board.read_gpu_snapshot().source, "unavailable")

    def test_output_directory_collision_before_first_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"occupied"
            out.write_text("existing")
            runner = board.MockRunner()
            with self.assertRaises(board.PreflightError):
                run_mock_board(board.LoopConfig(mock_runner=True, out_dir=str(out)), runner=runner)
            self.assertEqual(runner.call_history, [])
            self.assertEqual(out.read_text(), "existing")

    def test_process_memory_cannot_hide_card_peak(self):
        r = board.SubprocessRunner(live_telemetry=False,
            gpu_probe=lambda: board.GpuSnapshot(vram_used_mib=16000, vram_free_mib=200),
            swap_probe=lambda: board.SwapSnapshot())
        result = r.run_step(label="A", arm="A", cmd=[sys.executable, "-c",
            "print('peak_vram_mib=100.0')"], env=dict(os.environ), is_timed=True)
        self.assertEqual(result.peak_vram_mib, 16000)
        self.assertIsNotNone(board.evaluate_early_stop(result, vram_cap_mib=15360))

    def test_safety_overrides_refused(self):
        for env in ({"GPU_MAX_HW_QUEUES":"2"}, {"STRATA_HIP_SAFE_CAP_MIB":"99999"}):
            with self.subTest(env=env), self.assertRaises(board.PreflightError):
                board._build_clean_env({}, env, 123)

    def test_nonfinite_threshold_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((ValueError, board.PreflightError)):
                run_mock_board(board.LoopConfig(mock_runner=True, out_dir=tmp, max_idle_gpu_pct=float("nan")))

    def test_reverse_real_dispatch_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = run_mock_board(board.LoopConfig(mock_runner=True, out_dir=tmp, mode="ab",
                                           reverse_order=True, rounds=2))
            self.assertEqual(r["ab"]["schedule_order"], ["B1","A1","B2","A2"])

    def test_candidate_cannot_mask_profiled_baseline_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = board.MockRunner()
            cfg = board.LoopConfig(mock_runner=True, out_dir=tmp, mode="ab",
                 base_env={"ROCPROFILER_LOG":"1"}, cand_env={"ROCPROFILER_LOG":"0"})
            with self.assertRaises(board.ProfilerInTimingError):
                run_mock_board(cfg, runner=runner)
            self.assertEqual(runner.call_history, [])

    def test_half_pair_failure_is_visible(self):
        class FailedB(board.MockRunner):
            def run_step(self, **kw):
                r = super().run_step(**kw)
                if kw["arm"] == "B":
                    r.returncode = 1
                    r.stderr = "fixture failure"
                return r
        with tempfile.TemporaryDirectory() as tmp:
            r = run_mock_board(board.LoopConfig(mock_runner=True, out_dir=tmp, mode="ab"),
                                     runner=FailedB())
            self.assertEqual(r["status"], "EARLY_STOP")
            self.assertEqual([a["label"] for a in r["ab_attempts"]], ["A1","B1"])
            self.assertIn("fixture failure", r["ab_attempts"][-1]["stderr_tail"])

    def test_interrupted_board_run_preserves_completed_observations(self):
        import json
        class InterruptedB(board.MockRunner):
            def run_step(self, **kw):
                if kw["arm"]=="B":
                    raise KeyboardInterrupt
                return super().run_step(**kw)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyboardInterrupt):
                run_mock_board(board.LoopConfig(mock_runner=True, out_dir=tmp),
                               runner=InterruptedB())
            journals=list(Path(tmp).glob("board-progress-*.jsonl"))
            self.assertEqual(len(journals),1)
            rows=[json.loads(line) for line in journals[0].read_text().splitlines()]
            self.assertEqual(rows[0]["event"],"started")
            self.assertTrue(rows[0]["mock_runner"])
            self.assertEqual([r["result"]["label"] for r in rows[1:]],["smoke","A1"])
            self.assertTrue(all(not r["release_gate_eligible"] for r in rows))
            self.assertFalse((Path(tmp)/"fast_board_loop_report.json").exists())

    def test_completed_board_report_points_to_its_own_journal(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            cfg=board.LoopConfig(mock_runner=True,out_dir=tmp,rounds=1)
            a=run_mock_board(cfg)
            b=run_mock_board(cfg)
            self.assertNotEqual(a["artifacts"]["progress"],b["artifacts"]["progress"])
            rows=[json.loads(line) for line in Path(a["artifacts"]["progress"]).read_text().splitlines()]
            self.assertEqual(rows[-1]["event"],"finished")
            self.assertEqual(rows[-1]["status"],a["status"])
            self.assertFalse(rows[-1]["release_gate_eligible"])

    def test_profile_failure_not_reported_as_success(self):
        class FailedProfiler(board.MockRunner):
            def run_step(self, **kw):
                r = super().run_step(**kw)
                if kw["arm"] == "profile":
                    r.returncode = 17
                return r
        with tempfile.TemporaryDirectory() as tmp:
            r = run_mock_board(board.LoopConfig(mock_runner=True, out_dir=tmp, mode="smoke",
                                     profile_stage=True), runner=FailedProfiler())
            self.assertNotEqual(r["status"], "PASS")

# AGENTS permits native source rewrites/removal but never loss of research
# evidence. Check the tree at the actual event base; a shallow local checkout
# only needs HEAD to protect staged/unstaged changes, with no historical tag.
def deleted_evidence(repo, base):
    out = subprocess.check_output(["git", "-C", str(repo), "diff", "--no-renames",
        "--diff-filter=D", "--name-only", "-z", base, "--",
        "docs/bench-results/", "docs/history/", "docs/research/", "PROGRESS.md"])
    return [os.fsdecode(p) for p in out.split(b"\0") if p]


class EvidenceRetentionContract(unittest.TestCase):
    def test_current_tree_preserves_project_evidence(self):
        sha = os.environ.get("STRATA_CI_BASE_SHA")
        if sha:
            self.assertRegex(sha, r"^[0-9a-fA-F]{40}$")
        self.assertEqual(deleted_evidence(ROOT, sha or "HEAD"), [])

    def test_archived_evidence_cannot_disappear_with_native_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            def git(*args):
                return subprocess.check_output(["git", "-C", tmp, *args])
            git("init", "-q")
            archived = repo / "docs/history/experiment log.md"
            archived.parent.mkdir(parents=True)
            archived.touch()
            old_source = repo / "old.cpp"
            old_source.touch()
            git("add", ".")
            git("-c", "user.email=test@localhost", "-c", "user.name=test", "commit", "-qm", "base")
            base = git("rev-parse", "HEAD").decode().strip()
            old_source.unlink()
            self.assertEqual(deleted_evidence(repo, base), [])
            archived.rename(repo / "moved-outside.md")
            git("add", "-A")
            git("-c", "user.email=test@localhost", "-c", "user.name=test", "commit", "-qm", "removed")
            self.assertEqual(deleted_evidence(repo, base), ["docs/history/experiment log.md"])


class ChangedFileContract(unittest.TestCase):
    def test_rename_retains_both_sides_and_raw_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            def git(*a):
                subprocess.run(["git","-C",tmp,*a],check=True,capture_output=True)
            git("init","-q")
            (repo/"old.py").touch()
            git("add","old.py")
            git("-c","user.email=test@localhost","-c","user.name=test","commit","-qm","fixture")
            git("mv","old.py","new.py")
            odd = "日本語\n file.py"
            (repo/odd).touch()
            self.assertEqual(ci._detect_changed_paths(repo), {"old.py","new.py",odd})

    def test_orchestrator_change_revalidates_all_gates(self):
        for gate in ci.GATE_WATCHED_PATHS:
            self.assertTrue(ci._gate_matches_changed_paths(gate, {"tools/ci_hardware_free_all.py"}), gate)


if __name__ == "__main__":
    unittest.main()
