from concurrent.futures import ThreadPoolExecutor
import functools
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@functools.lru_cache(maxsize=1)
def _compiler_supports_sanitizers() -> bool:
    gpp = shutil.which("g++")
    if not gpp:
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        binary = os.path.join(tmpdir, f"san_probe{ext}")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-x",
                "c++",
                "-",
                "-o",
                binary,
            ],
            input="int main() { return 0; }\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([binary], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


def _build_and_run_once(gpp: str, cpp_src: Path, repo_root: Path, extra_flags: list[str], label: str) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]:
    opt_flag = "-O0" if any(f.startswith("-fsanitize=") for f in extra_flags) else "-O2"
    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        binary = os.path.join(tmpdir, f"test_adv_mix_{label}{ext}")
        compile_cmd = [
            gpp,
            "-std=c++17",
            opt_flag,
            "-Wall",
            "-Wextra",
            "-Werror",
            *extra_flags,
            f"-I{repo_root}",
            f"-I{repo_root / 'engine' / 'include'}",
            str(cpp_src),
            "-o",
            binary,
        ]
        compile_proc = subprocess.run(
            compile_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        run_proc = None
        if compile_proc.returncode == 0:
            run_proc = subprocess.run(
                [binary],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        return compile_proc, run_proc


class TestAdversarialMixNumericalSafety(unittest.TestCase):
    gpp: str | None = None
    san_ok: bool = False
    results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        cls.results = {}
        if not cls.gpp:
            return
        test_dir = Path(__file__).resolve().parent
        repo_root = test_dir.parent
        cpp_src = test_dir / "test_adversarial_mix_numerical_safety.cpp"
        if not cpp_src.is_file():
            return
        cls.san_ok = _compiler_supports_sanitizers()
        tasks = [("release_O2_Werror", [])]
        if cls.san_ok:
            tasks.append(("asan_ubsan", ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]))
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futs = {
                label: pool.submit(_build_and_run_once, cls.gpp, cpp_src, repo_root, flags, label)
                for label, flags in tasks
            }
            for label, fut in futs.items():
                cls.results[label] = fut.result()

    def _assert_result(self, label: str) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        test_dir = Path(__file__).resolve().parent
        cpp_src = test_dir / "test_adversarial_mix_numerical_safety.cpp"
        self.assertTrue(cpp_src.is_file(), f"Missing C++ test source: {cpp_src}")
        compile_proc, run_proc = self.results[label]
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"[{label}] g++ compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"[{label}] Expected zero compiler warnings, got:\n{compile_proc.stderr}",
        )
        self.assertIsNotNone(run_proc)
        assert run_proc is not None
        self.assertEqual(
            run_proc.returncode,
            0,
            f"[{label}] C++ test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("ALL ADVERSARIAL MIX NUMERICAL SAFETY TESTS PASSED", run_proc.stdout)
        print(f"[{label}]\n{run_proc.stdout}", end="")

    def test_release_strict_werror(self) -> None:
        self._assert_result("release_O2_Werror")

    def test_asan_ubsan(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok:
            self.skipTest("g++ on this host does not support -fsanitize=address,undefined")
        self._assert_result("asan_ubsan")


if __name__ == "__main__":
    unittest.main()
