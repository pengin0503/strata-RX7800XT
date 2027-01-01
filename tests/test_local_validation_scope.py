"""Local selection must widen on ambiguity; a scoped result is not board qualification."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ci_hardware_free_all as ci
import cmake_target_loop as cmake_loop


class LocalValidationScope(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "tests").mkdir()

    def put(self, path, text=""):
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", *args], cwd=self.root, text=True).strip()

    def test_commit_staged_unstaged_untracked_and_both_rename_names(self):
        self.git("init", "-q")
        old = self.put("old name")
        self.put("change")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        base = self.git("rev-parse", "HEAD")
        self.git("mv", old.name, "Renamed")
        self.put("change", "committed")
        self.git("add", "change")
        self.git("commit", "-qm", "publish")
        self.put("change", "")   # reset to *base*, not HEAD
        self.put("staged")
        self.git("add", "staged")
        self.put("untracked\nfile")
        self.assertEqual(ci._detect_changed_paths(self.root, base_sha=base),
                         {"old name", "Renamed", "change", "staged", "untracked\nfile"})
        self.assertEqual(ci._detect_changed_paths(self.root), {"change", "staged", "untracked\nfile"})
        self.assertIsNone(ci._detect_changed_paths(self.root, base_sha="0"*40))

    def test_reverse_dependencies_and_mixed_docs_and_language(self):
        self.put("docs/guide.md")
        seed = self.put("tests/test_seed.py")
        mid = self.put("tests/test_mid.py", "from tests.test_seed import Example\n")
        tail = self.put("tests/test_tail.py", "from test_mid import Example\n")
        js = self.put("tests/probe.test.mjs", "// test_tail.py\n")
        mjs = self.put("tests/bridge.test.mjs", "import './probe.test.mjs'\n")
        self.put("tests/test_unrelated.py")
        focused = ci._focused_tests(self.root, {"docs/guide.md", "tests/test_seed.py"})
        self.assertEqual(focused, {"python_unittests": sorted((seed, mid, tail)),
                                  "node_esm_tests": sorted((js, mjs))})
        self.put("tests/fixture.py", "from test_mid import Example\n")
        self.assertIsNone(ci._focused_tests(self.root, {"tests/test_seed.py"}))

    def test_shared_deleted_and_unmapped_inputs_cannot_narrow(self):
        self.put("tests/test_alive.py")
        for extra in ("tests/fixture.py", "engine/include/strata/test.hpp", "CMakeLists.txt",
                      "terminal/some_new_file", "tests/test_removed.py"):
            with self.subTest(extra=extra):
                self.assertIsNone(ci._focused_tests(self.root, {"tests/test_alive.py", extra}))
                if extra != "tests/test_removed.py":
                    self.assertFalse(ci._known_input(extra))
        self.assertTrue(ci._known_input("tools/spec_curvek_sam.py"))

    def test_selected_python_executes_only_the_selected_file_not_full_discovery(self):
        target = self.put("tests/test_target.py", "import unittest\nclass C(unittest.TestCase):\n"
                          "    def test_live(self): self.assertTrue(True)\n")
        self.put("tests/test_unrelated.py", "raise RuntimeError('must not import')\n")
        for jobs in (1, 4):
            result = ci.run_python_unittests_gate(self.root, jobs=jobs, selected=[target])
            self.assertTrue(result.ok, result.errors)
            self.assertEqual(result.metrics["tests_ran"], 1)
        target.write_text("")
        self.assertFalse(ci.run_python_unittests_gate(self.root, selected=[target]).ok)

    @unittest.skipUnless(shutil.which("node"), "Node unavailable")
    def test_selected_node_requires_a_real_passing_test(self):
        target = self.put("tests/probe.test.mjs", "import test from 'node:test'; test('p', () => {});")
        self.put("tests/other.test.mjs", "throw Error('unselected');")
        result = ci.run_node_esm_tests_gate(self.root, selected=[target], jobs=1)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.metrics["passed"], 1)
        target.write_text("")
        self.assertFalse(ci.run_node_esm_tests_gate(self.root, selected=[target]).ok)

    def test_quick_changed_docs_and_tests_execute_both_lanes_without_full_suites(self):
        self.git("init", "-q")
        self.put("tools/check_links.py", "import sys\nassert sys.argv[1:] == ['--anchors']\n")
        self.put("tools/check_context_ssot.py", "")
        self.put("docs/note.md", "before")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.put("docs/note.md", "after")
        self.put("tests/test_actual.py", "import unittest\nclass C(unittest.TestCase):\n"
                 "    def test_live(self): self.assertEqual(3, 3)\n")
        r = ci.run_all_gates(self.root, changed_only=True, quick=True, jobs=2)
        self.assertTrue(r["ok"])
        self.assertEqual({g["id"] for g in r["gates"] if g["status"] == "PASS"},
                         {"untouched_dirs", "current_docs", "python_unittests"})
        self.assertEqual(r["mode"]["focused_tests"]["python_unittests"], ["tests/test_actual.py"])
        self.assertEqual(r["mode"]["board_execution"], "not_run")
        self.put("tools/check_links.py", "raise SystemExit(1)\n")
        # Simulate a temporarily broken doc checker in the committed baseline
        # without treating its implementation as part of this worktree change.
        self.git("add", "tools/check_links.py")
        self.git("commit", "-qm", "broken doc checker")
        r = ci.run_all_gates(self.root, changed_only=True, quick=True, jobs=2)
        self.assertFalse(r["ok"])
        self.assertEqual(next(g["status"] for g in r["gates"] if g["id"] == "current_docs"), "FAIL")

    def test_empty_file_cannot_hide_behind_another_file(self):
        good = self.put("tests/test_good.py", "import unittest\nclass C(unittest.TestCase):\n"
                        "    def test_live(self): pass\n")
        empty = self.put("tests/test_empty.py")
        r = ci.run_python_unittests_gate(self.root, selected=[good, empty], jobs=2)
        self.assertFalse(r.ok)
        self.assertEqual([f["status"] for f in r.metrics["files"]], ["FAIL", "PASS"])

    def test_patch_evidence_uses_git_names_not_diff_substrings(self):
        self.git("init", "-q")
        path = "docs/research/日本語 note.txt"
        self.put(path, "original\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        base = self.git("rev-parse", "HEAD")
        patch = self.root / "p.patch"

        def summary():
            patch.write_text(self.git("diff", "--cached", "-M", base) + "\n")
            return ci.patch_evidence_changes(self.root, patch)

        self.git("mv", path, "newname")
        self.assertTrue(summary(), "removal by rename")
        self.git("mv", "newname", path)
        self.put(path, "new text\n")
        self.git("add", path)
        self.assertFalse(summary(), "ordinary edit")
        self.git("rm", "-f", path)
        self.assertTrue(summary(), "deletion")
        self.git("restore", "--source=HEAD", "--staged", "--worktree", "--", path)
        self.put("docs/research/new.md", "new evidence\n")
        self.git("add", "docs/research/new.md")
        self.assertFalse(summary(), "addition")

    def test_setup_optin_propagates_failure_without_default_ci_dependency(self):
        import os
        self.put("tools/LAUNCH-TAURI-DESKTOP-LINUX.sh", "#!/bin/sh\nexit 0\n")
        self.put("tools/INSTALL-DESKTOP-LAUNCHER-LINUX.sh", f"touch '{self.root}/installed'\n")
        setup = Path(ci.__file__).with_name("RX7800XT-LINUX-ONECLICK-SETUP.sh")
        cmd = ["bash", str(setup), "--repo-root", str(self.root), "--skip-build"]
        env = {**os.environ, "HOME": str(self.root)}
        for args, expect in (([], 0), (["--verify-repo"], 1)):
            out = subprocess.run(cmd + args, env=env, capture_output=True, text=True)
            self.assertEqual(out.returncode, expect, out.stdout + out.stderr)
            self.assertEqual((self.root/"installed").exists(), expect == 0)
            (self.root/"installed").unlink(missing_ok=True)
        self.put("tools/ci_hardware_free_all.py", "raise SystemExit(17)\n")
        self.assertEqual(subprocess.run(cmd + ["--verify-repo"], env=env, capture_output=True).returncode, 17)
        self.assertFalse((self.root/"installed").exists())

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja") and shutil.which("cc"), "Ninja/CMake/C needed")
    def test_direct_objects_all_owners_no_link_or_unrelated_rebuild(self):
        src = self.root / "native"
        build = self.root / "build"
        self.put("native/CMakeLists.txt", "cmake_minimum_required(VERSION 3.20)\nproject(f C)\n"
                 "add_library(one STATIC common.c)\nadd_library(two STATIC common.c)\n"
                 "add_library(other STATIC other.c)\n")
        self.put("native/common.c", "int probe(void){return 42;}\n")
        self.put("native/other.c", "#error unrelated object must not build\n")
        self.put("native/api.h")
        result = cmake_loop.run(src, build, [], [], 2, tus=["common.c", "common.c"])
        objects = result["object_owners"]["common.c"]
        self.assertEqual(len(objects), 2)
        self.assertTrue(all((build / o).is_file() for o in objects))
        self.assertFalse(list(build.glob("*.a")))
        warm = cmake_loop.run(src, build, [], [], 2, tus=["common.c"])
        self.assertEqual(warm["configure_runs"], 0)
        # An ordinary target build after a TU check must not reconfigure just to
        # turn the exported database off. Linking is requested explicitly here.
        self.assertEqual(cmake_loop.run(src, build, [], ["one"], 2)["configure_runs"], 0)
        self.assertTrue((build / "libone.a").is_file())
        self.assertEqual(warm["scope"], "direct_objects_only_not_linked_or_run")
        with self.assertRaisesRegex(ValueError, "--target"):
            cmake_loop.run(src, build, [], [], 2, tus=["api.h"])
        self.put("native/not_configured.c")
        with self.assertRaisesRegex(ValueError, "--target"):
            cmake_loop.run(src, build, [], [], 2, tus=["not_configured.c"])

    def test_bad_base_fails_before_running_any_gates(self):
        self.git("init", "-q")
        cmd = [sys.executable, str(Path(ci.__file__)), "--repo-root", str(self.root),
               "--changed-only", "--base-rev", "nonexistent"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("available local commit", proc.stderr)
        self.assertFalse(proc.stdout)


if __name__ == "__main__":
    unittest.main()
