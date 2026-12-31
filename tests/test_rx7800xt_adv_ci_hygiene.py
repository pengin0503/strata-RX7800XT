#!/usr/bin/env python3
"""Consolidated adversarial regression tests for CI gates, workflows, audit scripts, suite hygiene, and test speedups."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import ast
from unittest import mock
import time


# --- Merged from test_adv_t08_ci_speedup.py ---

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestAdvT08CiSpeedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ci = _load_module("ci_hardware_free_all_t08", "tools/ci_hardware_free_all.py")
        cls.phase_c = _load_module("phase_c_gate_checker_t08", "tools/phase_c_gate_checker.py")
        cls.audit_align = _load_module("audit_shared_align_t08", "tools/audit_shared_align.py")
        cls.verify_q4 = _load_module("verify_qwen4_suites_t08", "tools/verify/verify_qwen4_suites.py")

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_run_subprocess_strips_bash_env_hijacking_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hijack_rc = tmp_path / "hijack.bashrc"
            hijack_rc.write_text("cd /\n", encoding="utf-8")
            work_dir = tmp_path / "work"
            work_dir.mkdir()
            (work_dir / "marker.sh").write_text("echo ok\n", encoding="utf-8")

            old_bash_env = os.environ.get("BASH_ENV")
            os.environ["BASH_ENV"] = str(hijack_rc)
            try:
                rc, stdout, stderr, _, err_code = self.ci._run_subprocess(
                    ["bash", "-e", "-c", "for f in *.sh; do bash -n -- \"$f\"; echo \"$f\"; done"],
                    cwd=work_dir,
                    timeout_sec=15,
                )
            finally:
                if old_bash_env is None:
                    os.environ.pop("BASH_ENV", None)
                else:
                    os.environ["BASH_ENV"] = old_bash_env

            self.assertIsNone(err_code)
            self.assertEqual(rc, 0, msg=f"stderr={stderr}")
            self.assertIn("marker.sh", stdout)

    @unittest.skipUnless(os.name!="nt","POSIX process groups")
    def test_child_left_by_successful_parent_is_not_a_valid_gate(self):
        with tempfile.TemporaryDirectory() as d:
            code=("import subprocess,sys; "
                  "subprocess.Popen([sys.executable,'-c','import time; time.sleep(2)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)")
            rc,_,_,_,err=self.ci._run_subprocess([sys.executable,"-c",code],cwd=Path(d),timeout_sec=5)
            self.assertNotEqual(rc,0)
            self.assertEqual(err,"PROCESS_GROUP_LEAK")

    def test_weighted_nested_gate_workers_never_exceed_jobs(self):
        import threading
        lock=threading.Lock();active=0;peak=0
        def job(idx,weight):
            def run():
                nonlocal active,peak
                with lock:active+=weight;peak=max(peak,active)
                time.sleep(0.02)
                with lock:active-=weight
                return idx
            return run
        weights=[4,2,1,1,1,2,1,1,1,1]
        res=self.ci._run_weighted([(i,job(i,w),w) for i,w in enumerate(weights)],8)
        self.assertEqual(res,{i:i for i in range(len(weights))})
        self.assertEqual(peak,8)
        self.assertEqual(active,0)

    def test_expected_failures_only_cannot_satisfy_positive_gate(self):
        footer="Ran 2 tests in 0.1s\n\nOK (expected failures=2)\n"
        result=self.ci._finalize_unittest_result("python","Python",0,"",footer,1.,["test"],{},
                      lambda _:"pass",lambda *_:"fail")
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code,"NO_TESTS_EXECUTED")
        self.assertIsNone(self.ci._unittest_positive_count("Ran 1 test in 0.1s\n\nOK (unexpected successes=1)\n"))

    @unittest.skipUnless(shutil.which("node"),"requires Node")
    def test_node_failure_mentioning_concurrency_is_not_retried(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tdir=root/"tests";tdir.mkdir();(tdir/"a.test.mjs").touch()
            with mock.patch.object(self.ci,"_run_subprocess",return_value=(1,"TAP version 13","test --test-concurrency failed",1.,None)) as call:
                gate=self.ci.run_node_esm_tests_gate(root)
                self.assertFalse(gate.ok)
                self.assertEqual(call.call_count,1)

    def test_custom_loader_heavy_module_is_not_split_and_omitted(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"test_custom.py"
            path.write_text("import subprocess,unittest\n"
              "def load_tests(loader,tests,pattern): return tests\n"
              "class X(unittest.TestCase):\n"
              "    def test_a(self): _=['g++','-fsanitize=address']\n"
              "    def test_b(self): pass\n")
            plan=self.ci._plan_python_unittest_batches([path],workers=2)
            self.assertEqual(plan[0][2],["test_custom"])

    @unittest.skipUnless(shutil.which("node"),"Node required")
    def test_desktop_gate_rejects_bare_file_and_missing_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/"app/host/tests/glimmer-launcher-rx7800xt.test.mjs"
            path.parent.mkdir(parents=True);path.write_text("// no actual tests\n")
            gate=self.ci.run_desktop_launcher_tests_gate(root)
            self.assertFalse(gate.ok)
            from unittest.mock import patch
            with patch.object(self.ci,"_run_subprocess",return_value=(0,"not TAP","",1.,None)):
                gate=self.ci.run_desktop_launcher_tests_gate(root)
                self.assertFalse(gate.ok)

    def test_lpt_plan_splits_fixture_free_heavy_cpp_tests_and_batches_fast_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Heavy C++ compile test without class/module fixtures -> should split into 2 methods
            (tdir / "test_z_heavy_cpp.py").write_text(
                "import subprocess, unittest\n"
                "class HeavyCase(unittest.TestCase):\n"
                "    def test_release(self):\n"
                "        _ = ['g++', '-std=c++17', '-O2']\n"
                "    def test_asan(self):\n"
                "        _ = ['g++', '-fsanitize=address,undefined']\n",
                encoding="utf-8",
            )
            # Heavy C++ compile test WITH setUpClass -> must NOT split
            (tdir / "test_z_heavy_fixture.py").write_text(
                "import subprocess, unittest\n"
                "class HeavyFixtureCase(unittest.TestCase):\n"
                "    @classmethod\n"
                "    def setUpClass(cls): pass\n"
                "    def test_a(self): _ = ['g++', '-std=c++20']\n"
                "    def test_b(self): pass\n",
                encoding="utf-8",
            )
            # 12 fast Python test files -> should be packed into fewer shards
            for i in range(12):
                (tdir / f"test_fast_{i:02d}.py").write_text(
                    "import unittest\n"
                    f"class Fast{i}(unittest.TestCase):\n"
                    "    def test_ok(self): self.assertTrue(True)\n",
                    encoding="utf-8",
                )

            files = sorted(tdir.glob("test_*.py"))
            plan = self.ci._plan_python_unittest_batches(files, workers=2)
            # Heavy split methods come first (LPT)
            first_two_targets = {plan[0][2][0], plan[1][2][0]}
            self.assertEqual(
                first_two_targets,
                {
                    "test_z_heavy_cpp.HeavyCase.test_release",
                    "test_z_heavy_cpp.HeavyCase.test_asan",
                },
            )
            # Fixture-bearing heavy file is kept intact as a single module target
            all_targets = [t for _, _, ts in plan for t in ts]
            self.assertIn("test_z_heavy_fixture", all_targets)
            self.assertNotIn("test_z_heavy_fixture.HeavyFixtureCase.test_a", all_targets)
            # Total batches significantly smaller than total file count (14 files -> <= 11 batches)
            self.assertLess(len(plan), len(files))

    def test_sharded_python_unittests_gate_aggregates_counts_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests_dir = root / "tests"
            tests_dir.mkdir()
            for i in range(4):
                (tests_dir / f"test_ok_{i}.py").write_text(
                    "import unittest\n"
                    f"class Ok{i}(unittest.TestCase):\n"
                    "    def test_one(self): self.assertEqual(1, 1)\n"
                    "    def test_two(self): self.assertEqual(2, 2)\n",
                    encoding="utf-8",
                )
            # Pytest-only empty unittest file must not break aggregate PASS
            (tests_dir / "test_pytest_only.py").write_text(
                "def test_plain_func():\n    assert True\n",
                encoding="utf-8",
            )
            res = self.ci.run_python_unittests_gate(root, jobs=2, timeout_sec=30)
            self.assertTrue(res.ok, msg=f"res={res}")
            self.assertEqual(res.status, "PASS")
            self.assertEqual(res.metrics["tests_ran"], 8)
            self.assertEqual(res.metrics["failures"], 0)
            self.assertEqual(res.metrics["errors"], 0)

            # Now add a failing test and verify exact failure extraction
            (tests_dir / "test_fail_one.py").write_text(
                "import unittest\n"
                "class Boom(unittest.TestCase):\n"
                "    def test_bad(self): self.assertEqual(1, 2)\n",
                encoding="utf-8",
            )
            res_fail = self.ci.run_python_unittests_gate(root, jobs=2, timeout_sec=30)
            self.assertFalse(res_fail.ok)
            self.assertEqual(res_fail.status, "FAIL")
            self.assertEqual(res_fail.metrics["tests_ran"], 9)
            self.assertEqual(res_fail.metrics["failures"], 1)
            self.assertTrue(any("test_bad" in item for item in res_fail.metrics["failed_tests"]))

    def test_audit_shared_align_fails_closed_on_missing_path(self) -> None:
        rc = self.audit_align.main(["/tmp/definitely_nonexistent_path_t08_xyz", "--json"])
        self.assertEqual(rc, 1)

    def test_phase_c_gate_rejects_float_truncation_and_invalid_env(self) -> None:
        ok_float, fails_float, _ = self.phase_c.evaluate_phase_c_run(
            {"pswpin_delta": 0.5, "pswpout_delta": 0, "pgmajfault_delta": 0, "vgpr_spill": 0.9}
        )
        self.assertFalse(ok_float)
        self.assertTrue(any("0-SSD" in f for f in fails_float))
        self.assertTrue(any("vgpr_spill" in f for f in fails_float))

        ok_env, fails_env, _ = self.phase_c.evaluate_phase_c_run(
            {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0, "env": ["bad"]}
        )
        self.assertFalse(ok_env)
        self.assertTrue(any("Invalid env mapping" in f for f in fails_env))

    def test_verify_qwen4_suites_self_test_runs_under_python_dash_O(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-O", str(REPO_ROOT / "tools" / "verify" / "verify_qwen4_suites.py"), "--self-test", "--json-only"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "PASS")
        # Also confirm _require still raises under -O
        with self.assertRaises(AssertionError):
            self.verify_q4._require(False, "must fail even with -O")

    def test_invariants_workflow_checks_patch_path_traversal(self) -> None:
        yml = (REPO_ROOT / "tools" / "ci" / "rx7800xt-invariants.yml").read_text(encoding="utf-8")
        self.assertIn("PurePosixPath(norm).parts", yml)
        self.assertIn("path traversal", yml)

    @unittest.skipUnless(shutil.which("sh"), "sh is required")
    def test_setup_sh_syntax_is_valid(self) -> None:
        proc = subprocess.run(
            ["sh", "-n", str(REPO_ROOT / "setup.sh")],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


# --- Merged from test_adv_t09_suite_hygiene.py ---

TESTS_DIR = Path(__file__).resolve().parent


KNOWN_NON_UNITTEST_ALLOWLIST = frozenset({"test_lgplv3_notice_and_sync.py"})


class TestSuiteHygieneGuards(unittest.TestCase):
    def test_all_python_tests_parse_cleanly_and_have_no_vacuous_assertions(self) -> None:
        test_files = sorted(TESTS_DIR.glob("test_*.py"))
        self.assertGreaterEqual(len(test_files), 150)
        empty_tests: list[str] = []
        vacuous_asserts: list[str] = []
        for path in test_files:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                    stmts = [
                        s for s in node.body
                        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
                    ]
                    if not stmts or all(isinstance(s, ast.Pass) for s in stmts):
                        empty_tests.append(f"{path.name}::{node.name}")
                    for sub in ast.walk(node):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "assertTrue"
                            and sub.args
                            and isinstance(sub.args[0], ast.Constant)
                            and sub.args[0].value is True
                        ):
                            vacuous_asserts.append(f"{path.name}::{node.name}:L{sub.lineno}")
        self.assertEqual(empty_tests, [], f"Found empty/pass-only tests: {empty_tests}")
        self.assertEqual(vacuous_asserts, [], f"Found vacuous assertTrue(True): {vacuous_asserts}")

    def test_no_new_undiscoverable_pytest_only_files(self) -> None:
        undiscoverable: list[str] = []
        for path in sorted(TESTS_DIR.glob("test_*.py")):
            if path.name in KNOWN_NON_UNITTEST_ALLOWLIST:
                continue
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            has_class = any(isinstance(n, ast.ClassDef) for n in tree.body)
            top_tests = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
            if top_tests and not has_class:
                undiscoverable.append(f"{path.name} ({len(top_tests)} top-level tests)")
        self.assertEqual(
            undiscoverable,
            [],
            f"Files with top-level test_* functions invisible to unittest discover: {undiscoverable}",
        )

    def test_no_uncleaned_mkdtemp_leaks(self) -> None:
        leaks: list[str] = []
        for path in sorted(TESTS_DIR.glob("test_*.py")):
            src = path.read_text(encoding="utf-8")
            if "mkdtemp" in src and "rmtree" not in src and "addCleanup" not in src:
                leaks.append(path.name)
        self.assertEqual(leaks, [], f"Potential mkdtemp leaks without cleanup: {leaks}")


# --- Merged from test_adv_r2_t09_ci_deep.py ---

def _extract_workflow_run_block(workflow_path: Path, step_name: str) -> str:
    text = workflow_path.read_text(encoding="utf-8")
    marker = f"      - name: {step_name}\n"
    assert marker in text, f"Step {step_name!r} not found in {workflow_path}"
    rest = text.split(marker, 1)[1]
    lines = rest.splitlines()
    run_idx = next(i for i, ln in enumerate(lines) if ln.startswith("        run:"))
    run_val = lines[run_idx].split("run:", 1)[1].strip()
    if run_val != "|":
        return run_val
    body_lines = []
    for ln in lines[run_idx + 1 :]:
        if ln.strip() and not ln.startswith(" " * 10):
            break
        body_lines.append(ln[10:] if len(ln) >= 10 else "")
    return "\n".join(body_lines)


class TestAdvR2T09CiDeep(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ci = _load_module("ci_hardware_free_all_r2t09", "tools/ci_hardware_free_all.py")
        cls.kld_guard = _load_module("agy_kld_regression_guard_r2t09", "tools/agy_kld_regression_guard.py")
        cls.audit_align = _load_module("audit_shared_align_r2t09", "tools/audit_shared_align.py")

    def test_invariants_workflow_step4_executes_and_blocks_leading_dotdot_traversal(self) -> None:
        wf = REPO_ROOT / "tools" / "ci" / "rx7800xt-invariants.yml"
        run_block = _extract_workflow_run_block(wf, "4. Validate tools/patches/*.patch syntax and forbidden paths")
        # Extract python heredoc body
        py_body = run_block.split("python3 - << 'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        self.assertIn("PurePosixPath", py_body)

        # 1. Must succeed cleanly on the real repo patches (would NameError before fix!)
        proc_ok = subprocess.run(
            [sys.executable, "-c", py_body],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc_ok.returncode, 0, msg=f"stderr={proc_ok.stderr}\nstdout={proc_ok.stdout}")
        self.assertIn("OK: validated", proc_ok.stdout)

        # 2. Must reject a leading `../` path traversal patch (previously stripped by .lstrip("./")!)
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "tools" / "patches"
            pdir.mkdir(parents=True)
            (pdir / "evil.patch").write_text(
                "--- a/../outside.txt\n"
                "+++ b/../outside.txt\n"
                "@@ -1 +1 @@\n"
                "-old\n"
                "+new\n",
                encoding="utf-8",
            )
            proc_bad = subprocess.run(
                [sys.executable, "-c", py_body],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertIn("path traversal", proc_bad.stderr)

    def test_normalize_rel_posix_path_preserves_dotdot_and_dotfiles(self) -> None:
        self.assertEqual(self.ci._normalize_rel_posix_path("../etc/passwd"), "../etc/passwd")
        self.assertEqual(self.ci._normalize_rel_posix_path("./../etc/passwd"), "../etc/passwd")
        self.assertEqual(self.ci._normalize_rel_posix_path(".github/workflows/ci.yml"), ".github/workflows/ci.yml")
        self.assertEqual(self.ci._normalize_rel_posix_path("./tools/ci_hardware_free_all.py"), "tools/ci_hardware_free_all.py")
        self.assertEqual(self.ci._normalize_rel_posix_path('"engine\\src\\split\\foo.cpp"'), "engine/src/split/foo.cpp")

    def test_untouched_dirs_gate_catches_leading_dotdot_and_quoted_evidence_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "tools" / "patches"
            pdir.mkdir(parents=True)
            (pdir / "traversal.patch").write_text(
                "diff --git a/../escape.txt b/../escape.txt\n"
                "--- a/../escape.txt\n"
                "+++ b/../escape.txt\n"
                "@@ -1 +1 @@\n"
                "-a\n"
                "+b\n",
                encoding="utf-8",
            )
            res = self.ci.run_untouched_dirs_gate(root, strict=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("path traversal" in e for e in res.errors), msg=res.errors)

            (pdir / "traversal.patch").unlink()
            (pdir / "quoted_forbidden.patch").write_text(
                'diff --git "a/docs/history/my file.md" "b/docs/history/my file.md"\n'
                '--- "a/docs/history/my file.md"\n'
                '+++ /dev/null\n'
                "@@ -1 +1 @@\n"
                "-a\n"
                "+b\n",
                encoding="utf-8",
            )
            res2 = self.ci.run_untouched_dirs_gate(root, strict=False)
            self.assertFalse(res2.ok)
            self.assertTrue(any("docs/history/" in e for e in res2.errors), msg=res2.errors)

    def test_untouched_dirs_gate_fails_closed_when_git_status_errors_in_nonstrict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            with mock.patch.object(
                self.ci,
                "_run_subprocess",
                return_value=(128, "", "fatal: corrupt index", 1.0, None),
            ):
                res = self.ci.run_untouched_dirs_gate(root, strict=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("git evidence check" in e and "failed" in e for e in res.errors), msg=res.errors)

    def test_gate_watched_paths_cover_app_engine_configs_and_workflows(self) -> None:
        self.assertTrue(self.ci._gate_matches_changed_paths("node_esm_tests", {"app/host/server/index.mjs"}))
        self.assertTrue(self.ci._gate_matches_changed_paths("python_unittests", {"engine/include/foo.hpp"}))
        self.assertTrue(self.ci._gate_matches_changed_paths("python_unittests", {".github/workflows/hardware-free-tests.yml"}))

    def test_lpt_plan_only_splits_asan_heavy_files_to_cut_subprocess_overhead(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "test_non_asan_cpp.py").write_text(
                "import subprocess, unittest\n"
                "class CppSyntax(unittest.TestCase):\n"
                "    def test_a(self): _ = ['g++', '-std=c++20', '-fsyntax-only']\n"
                "    def test_b(self): _ = ['g++', '-std=c++20', '-fsyntax-only']\n"
                "    def test_c(self): _ = ['g++', '-std=c++20', '-fsyntax-only']\n",
                encoding="utf-8",
            )
            plan = self.ci._plan_python_unittest_batches([tdir / "test_non_asan_cpp.py"], workers=4)
            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0][2], ["test_non_asan_cpp"])

    @unittest.skipUnless(shutil.which("node"), "node is required")
    def test_node_esm_tests_gate_uses_concurrency_and_fails_closed_on_zero_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tdir = root / "tests"
            tdir.mkdir()
            (tdir / "empty.test.mjs").write_text(
                "import test from 'node:test';\n"
                "test('skipped', { skip: true }, () => {});\n",
                encoding="utf-8",
            )
            res_empty = self.ci.run_node_esm_tests_gate(root, jobs=4, timeout_sec=30)
            self.assertFalse(res_empty.ok, msg=f"res={res_empty}")
            self.assertEqual(res_empty.error_code, "NO_TESTS_EXECUTED")

            (tdir / "bare.test.mjs").write_text("// No registered tests.\n", encoding="utf-8")
            (tdir / "todo.test.mjs").write_text(
                "import test from 'node:test'; test.todo('future');\n", encoding="utf-8"
            )
            res_no_pass = self.ci.run_node_esm_tests_gate(root, jobs=4, timeout_sec=30)
            self.assertFalse(res_no_pass.ok, msg=f"res={res_no_pass}")
            self.assertEqual(res_no_pass.error_code, "NO_TESTS_EXECUTED")
            (tdir / "bare.test.mjs").unlink()
            (tdir / "todo.test.mjs").unlink()

            (tdir / "empty.test.mjs").write_text(
                "import test from 'node:test';\n"
                "import assert from 'node:assert/strict';\n"
                "test('ok', () => { assert.equal(1 + 1, 2); });\n",
                encoding="utf-8",
            )
            res_ok = self.ci.run_node_esm_tests_gate(root, jobs=4, timeout_sec=30)
            self.assertTrue(res_ok.ok, msg=f"res={res_ok}")
            self.assertEqual(res_ok.metrics.get("tests_ran"), 1)
            self.assertEqual(res_ok.metrics.get("node_concurrency"), 1)  # min(1 file, 4)

    def test_agy_kld_regression_guard_handles_bad_strings_and_nan_strict_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp) / "batch.json"
            batch.write_text(
                json.dumps([
                    {"kld": "not-a-float", "needle_passed": 3, "needle_total": 3, "swap_in_delta": 0, "swap_out_delta": 0},
                    {"kld": float("nan"), "needle_passed": 3, "needle_total": 3, "swap_in_delta": 0, "swap_out_delta": 0},
                ]),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "agy_kld_regression_guard.py"), "--input", str(batch), "--format", "json"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 2, msg=proc.stderr)
            # Must be strict RFC 8259 JSON (no bare NaN)
            parsed = json.loads(proc.stdout, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            self.assertEqual(parsed["verdict"], "REJECT")
            self.assertEqual(len(parsed["records"]), 2)

    def test_audit_shared_align_fails_closed_on_unreadable_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sample.cu"
            target.write_text("__shared__ __align__(16) float buf[16];\n", encoding="utf-8")
            with mock.patch.object(Path, "read_text", side_effect=PermissionError("denied")):
                rc = self.audit_align.main([str(target), "--json"])
            self.assertEqual(rc, 1)

    def test_unused_regions_audit_doc_covers_all_seven_regions(self) -> None:
        doc = REPO_ROOT / "docs" / "adversarial_unused_regions_audit.md"
        self.assertTrue(doc.is_file())
        text = doc.read_text(encoding="utf-8")
        for region in (
            "engine/src/mix/",
            "engine/src/split/",
            "engine/src/tp/",
            "engine/src/inkling2/",
            "engine/src/ling32/",
            "engine/src/qwen35/",
            "engine/mixed_split/",
        ):
            self.assertIn(region, text)


# --- Merged from test_adv_r2_t10_tests_speedup.py ---

HOST_TESTS_DIR = REPO_ROOT / "app" / "host" / "tests"


PARALLEL_CPP_HARNESS_TESTS = (
    "test_xestrata_conversation_disk_optin.py",
    "test_xestrata_working_set_mlock.py",
    "test_xestrata_media_cache.py",
    "test_hip_proto_mrcs_coupled_spec.py",
    "test_xestrata_phase_sampling_edt.py",
    "test_xestrata_exact_spec_sampling.py",
    "test_xestrata_elastic_context_rx7800xt.py",
)


ASAN_CPP_HARNESS_TESTS = (
    "test_xestrata_conversation_disk_optin.py",
    "test_xestrata_working_set_mlock.py",
    "test_xestrata_media_cache.py",
    "test_xestrata_phase_sampling_edt.py",
    "test_xestrata_exact_spec_sampling.py",
    "test_xestrata_elastic_context_rx7800xt.py",
)


class TestAdvR2T10TestsSpeedup(unittest.TestCase):
    def test_parallel_cpp_harnesses_use_setupclass_and_threadpool_without_dropping_werror(self) -> None:
        for fname in PARALLEL_CPP_HARNESS_TESTS:
            path = TESTS_DIR / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            self.assertIn("setUpClass", func_names, f"{fname} must compile C++ variants in setUpClass")
            self.assertIn("ThreadPoolExecutor", src, f"{fname} must parallelize independent C++ builds")
            self.assertIn("-Werror", src, f"{fname} must preserve -Werror strict compilation")

        for fname in ASAN_CPP_HARNESS_TESTS:
            src = (TESTS_DIR / fname).read_text(encoding="utf-8")
            self.assertIn(
                "-fsanitize=address,undefined",
                src,
                f"{fname} must preserve ASan/UBSan sanitizer coverage",
            )

    def test_mrcs_coupled_spec_scopes_hip_gate_to_own_header(self) -> None:
        src = (TESTS_DIR / "test_hip_proto_mrcs_coupled_spec.py").read_text(encoding="utf-8")
        self.assertIn('"--dir", gate_dir', src, "MRCS test must scope verify_hip_prototypes.py via --dir")

    def test_conversation_disk_isolates_child_tmpdir(self) -> None:
        src = (TESTS_DIR / "test_xestrata_conversation_disk_optin.py").read_text(encoding="utf-8")
        self.assertIn('run_env["TMPDIR"]', src, "C++ binary TMPDIR must be isolated inside TemporaryDirectory")

    def test_host_server_mjs_uses_virtual_clock_for_ddg_pacer(self) -> None:
        path = TESTS_DIR / "rx7800xt-adv-host-server.test.mjs"
        src = path.read_text(encoding="utf-8")
        self.assertIn("now: () => fakeNow", src)
        self.assertIn("fakeNow += ms", src)

    @unittest.skipUnless(shutil.which("node"), "node is required")
    def test_host_server_mjs_completes_quickly(self) -> None:
        path = TESTS_DIR / "rx7800xt-adv-host-server.test.mjs"
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["node", "--test", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertLess(elapsed, 4.5, f"Expected <4.5s without 5s Pacer spin, took {elapsed:.2f}s")

    def test_packaged_control_eliminates_hardcoded_poll_sleeps_and_closes_native(self) -> None:
        src = (HOST_TESTS_DIR / "packaged-control.test.mjs").read_text(encoding="utf-8")
        self.assertIn("withFastTimers", src)
        self.assertNotIn("setTimeout(r, 5200)", src)
        self.assertNotIn("setTimeout(r, 2600)", src)
        self.assertIn("await f.native.poll()", src)

    def test_http_and_tempdir_host_tests_hygiene(self) -> None:
        speed = (HOST_TESTS_DIR / "stream-speed.test.mjs").read_text(encoding="utf-8")
        self.assertIn("closeAllConnections?.()", speed, "close the loopback fixture without keep-alive stalls")
        framing = (HOST_TESTS_DIR / "stream-framing.test.mjs").read_text(encoding="utf-8")
        # Framing now tests chunk boundaries via a fake fetch: it must not
        # open a listening socket, and each temporary home needs cleanup.
        self.assertNotRegex(framing, r"\.listen\s*\(")
        self.assertIn("t.mock.method(globalThis, 'fetch'", framing)
        self.assertIn("t.after(() => rm(home", framing)
        run_admin_src = (HOST_TESTS_DIR / "run-as-admin.test.mjs").read_text(encoding="utf-8")
        self.assertIn("rmSync", run_admin_src, "run-as-admin.test.mjs must clean up temporary directories with rmSync")


if __name__ == "__main__":
    unittest.main()
