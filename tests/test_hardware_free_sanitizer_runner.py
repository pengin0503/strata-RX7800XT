"""The Linux sanitizer runner never filters sources or weakens compiler flags."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools/run_hardware_free_sanitizers.sh"


@unittest.skipUnless(shutil.which("bash") and shutil.which("xargs"), "bash and xargs required")
class SanitizerRunner(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for d in ("tools", "tests", "bin"):
            (self.root / d).mkdir()
        self.script = self.root / "tools" / SCRIPT.name
        shutil.copyfile(SCRIPT, self.script)
        fake = self.root / "bin/g++"
        fake.write_text(r"""#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
src = next(a for a in args if a.startswith("tests/") and a.endswith(".cpp"))
out = pathlib.Path(args[-1])
with open(os.environ["COMPILE_LOG"], "a") as f:
    f.write(json.dumps(args) + "\n")
if os.environ.get("FAIL_COMPILE") == src:
    sys.exit(9)
out.write_text("#!/usr/bin/env python3\nimport os, sys\n"
               f"open(os.environ['RUN_LOG'], 'a').write({(src + chr(10))!r})\n"
               f"sys.exit({7 if os.environ.get('FAIL_TEST') == src else 0})\n")
out.chmod(0o700)
""", encoding="utf-8")
        fake.chmod(0o700)
        self.env = dict(os.environ, PATH=str(self.root/"bin")+os.pathsep+os.environ["PATH"],
                        COMPILE_LOG=str(self.root/"compile.log"), RUN_LOG=str(self.root/"run.log"))

    def run_fixture(self, jobs="3", **extra):
        return subprocess.run(["bash", str(self.script), jobs], cwd=self.root.parent,
                              env={**self.env, **extra}, text=True, capture_output=True, timeout=20)

    def sources(self):
        names = ["tests/test_a.cpp", "tests/test_b spaces.cpp", "tests/test_z.cpp"]
        for name in [*names, "tests/code.cpp"]:
            (self.root/name).touch()
        return names

    def test_full_same_source_set_and_flags_for_serial_and_parallel(self):
        expected = self.sources()
        for jobs in ("1", "3"):
            for f in ("compile.log", "run.log"):
                (self.root/f).unlink(missing_ok=True)
            p = self.run_fixture(jobs)
            self.assertEqual(p.returncode, 0, p.stderr)
            argv = [json.loads(line) for line in (self.root/"compile.log").read_text().splitlines()]
            self.assertCountEqual([a[-3] for a in argv], expected)
            self.assertEqual((self.root/"run.log").read_text().splitlines(), expected)
            for a in argv:
                self.assertEqual(a[:-3], [
                    "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined",
                    "-fno-omit-frame-pointer", "-I.", "-Iengine/include", "-Iengine/src", "-Iengine/src/mix",
                    "-Iengine/src/core", "-Iengine/src/kernels/hip", "-Iengine/src/glimmer/hip",
                    "-Iengine/src/glimmer", "-Iengine/src/prefill", "-Iengine/src/q4lite", "-Iengine/src/spec",
                ])

    def test_linked_fixtures_get_required_sources_instead_of_standalone_compilation(self):
        expected = {
            "tests/test_direct_file_rw_s11p31.cpp": ["engine/src/platform/direct_file_rw_posix.cpp"],
            "tests/test_kv_disk_backing_parity_s11p31.cpp": [
                "engine/src/core/kv_disk_backing.cpp", "engine/src/platform/direct_file_rw_posix.cpp"],
            "tests/test_kv_disk_quality_s11p32.cpp": [
                "engine/src/core/kv_disk_backing.cpp", "engine/src/platform/direct_file_rw_posix.cpp"],
            "tests/test_kv_disk_verifier_abort_s11p31.cpp": [
                "engine/src/core/kv_disk_backing.cpp", "engine/src/platform/direct_file_rw_posix.cpp"],
            "tests/test_speed_quality_s11p36.cpp": ["engine/src/glimmer/glimmer_cpu_backend.cpp"],
            "tests/test_spec_runtime_wiring_s11p28.cpp": [
                "engine/src/spec/controller.cpp", "engine/src/spec/draft_policy.cpp",
                "engine/src/spec/draft_source.cpp", "engine/src/spec/suffix_drafter.cpp"],
        }
        for source, deps in expected.items():
            (self.root/source).touch()
            for dep in deps:
                p = self.root/dep
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
        result = self.run_fixture()
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = [json.loads(line) for line in (self.root/"compile.log").read_text().splitlines()]
        self.assertEqual(len(argv), len(expected))
        for a in argv:
            source = next(x for x in a if x.startswith("tests/") and x.endswith(".cpp"))
            self.assertEqual(a[a.index(source)+1:-2], expected[source])
            self.assertIn("-Iengine/src", a)
            self.assertIn("-fsanitize=address,undefined", a)
        self.assertCountEqual((self.root/"run.log").read_text().splitlines(), expected)

    def test_compile_and_test_failure_nonzero_and_no_empty_pass(self):
        self.assertNotEqual(self.run_fixture().returncode, 0)
        a, b, _ = self.sources()
        result = self.run_fixture(FAIL_COMPILE=b)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b, result.stdout)
        self.assertFalse((self.root/"run.log").exists())
        self.assertEqual(self.run_fixture(FAIL_TEST=a).returncode, 7)
        for invalid in ("0", "-1", "9", "a", ""):
            self.assertNotEqual(self.run_fixture(invalid).returncode, 0)


if __name__ == "__main__":
    unittest.main()
