"""CPU Vision cap (upstream v0.2.45, opt-in STRATA_VISION_CPU_CAP=1): ~70% of effective logical CPUs
(affinity/cgroup aware) + BELOW_NORMAL on Windows / nice +5 on POSIX. Offline: no processes or sockets."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve import muse_kind

BASE = {"exe": "strata-vision", "mmproj": "m.gguf", "model": "t.gguf"}


class CpuVisionCap(unittest.TestCase):
    def test_default_cpu_threads_targets_70_percent(self):
        expected = {1: 1, 2: 1, 3: 2, 4: 2, 6: 4, 8: 5, 12: 8, 16: 11, 24: 16, 32: 22, 64: 44, 128: 89}
        for cpus, want in expected.items():
            with self.subTest(cpus=cpus):
                got = server.Vision.default_cpu_threads(cpus)
                self.assertEqual(got, want)
                if cpus >= 4:
                    self.assertLessEqual(got / cpus, 0.70 + 1e-9)
                    self.assertLessEqual(got, cpus - 2)

    def test_cgroup_v2_and_v1_quota_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            v2 = Path(td) / "cpu.max"
            v2.write_text("400000 100000\n", encoding="utf-8")
            self.assertEqual(server.Vision._cgroup_cpu_quota(v2_path=str(v2), v1_quota="/nope", v1_period="/nope"), 4)
            v2.write_text("max 100000\n", encoding="utf-8")
            v1q, v1p = Path(td) / "q", Path(td) / "p"
            v1q.write_text("600000\n", encoding="utf-8")
            v1p.write_text("100000\n", encoding="utf-8")
            self.assertEqual(server.Vision._cgroup_cpu_quota(v2_path=str(v2), v1_quota=str(v1q), v1_period=str(v1p)), 6)

    def test_effective_cpu_count_respects_affinity_and_quota(self):
        with mock.patch.object(server.os, "cpu_count", return_value=64), \
             mock.patch.object(server.os, "sched_getaffinity", return_value=set(range(8)), create=True), \
             mock.patch.object(server.Vision, "_cgroup_cpu_quota", return_value=12), \
             mock.patch.object(server.sys, "platform", "linux"):
            self.assertEqual(server.Vision.effective_cpu_count(), 8)
            self.assertEqual(server.Vision.default_cpu_threads(), 5)

    def test_reader_args_cap_is_opt_in_and_honors_explicit_threads(self):
        with mock.patch.object(server.Vision, "default_cpu_threads", return_value=8), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_VISION_CPU_CAP", None)
            self.assertNotIn("--threads", server.Vision.reader_args({**BASE, "gpu": False}))
            os.environ["STRATA_VISION_CPU_CAP"] = "1"
            args = server.Vision.reader_args({**BASE, "gpu": False})
            self.assertEqual(args[args.index("--threads") + 1], "8")
            explicit = server.Vision.reader_args({**BASE, "gpu": False, "threads": 4})
            self.assertEqual(explicit[explicit.index("--threads") + 1], "4")
            gpu_args = server.Vision.reader_args({**BASE, "gpu": True})
            self.assertIn("--gpu", gpu_args)
            self.assertNotIn("--threads", gpu_args)

    def test_is_cpu_args_handles_amd_and_sycl_gpu_binaries(self):
        self.assertTrue(server.Vision._is_cpu_args(["/e/strata-vision.exe", "--mmproj", "m"]))
        self.assertFalse(server.Vision._is_cpu_args(["/e/strata-vision.exe", "--mmproj", "m", "--gpu"]))
        self.assertFalse(server.Vision._is_cpu_args(["/e/strata-vision-hip.exe", "--mmproj", "m"]))
        self.assertFalse(server.Vision._is_cpu_args(["/e/strata-vision-sycl", "--mmproj", "m"]))

    def _start_with_fake_popen(self, v, captured):
        class FakeProc:
            pid = 424242
            def poll(self):
                return None
            def kill(self):
                pass
            def wait(self, timeout=None):
                pass

        def fake_popen(what, args, **kw):
            captured["args"] = args
            captured["kw"] = kw
            return FakeProc()

        with mock.patch.object(v, "_ensure_dir", return_value=False), \
             mock.patch.object(v, "_await_ready", return_value="READY 2048 own"), \
             mock.patch.object(server, "popen", fake_popen):
            v._start_reader()

    @staticmethod
    def _fake_vision(args, base_env=None):
        v = server.Vision.__new__(server.Vision)
        v.spawn = (args, None, {"PATH": "x"} if base_env is None else base_env)
        v.dir = Path(".")
        v.cache = {}
        v.stopped = True
        v.proc = None
        return v

    def test_cpu_start_reader_sets_omp_env_and_below_normal_priority_when_opted_in(self):
        args = ["strata-vision", "--mmproj", "m.gguf", "--model", "t.gguf", "--threads", "8"]
        base_env = {"PATH": "x"}
        captured = {}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_VISION_CPU_CAP", None)
            self._start_with_fake_popen(self._fake_vision(args, base_env), captured)
            self.assertNotIn("creationflags", captured["kw"])
            self.assertIs(captured["kw"]["env"], base_env)

            os.environ["STRATA_VISION_CPU_CAP"] = "1"
            captured.clear()
            if os.name == "nt":
                with mock.patch("os.setpriority", create=True) as setprio:
                    self._start_with_fake_popen(self._fake_vision(args, base_env), captured)
                    setprio.assert_not_called()
                flags = captured["kw"].get("creationflags", 0)
                below_normal = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
                self.assertTrue(flags & below_normal)
            else:
                with mock.patch("os.setpriority", create=True) as setprio:
                    self._start_with_fake_popen(self._fake_vision(args, base_env), captured)
                    setprio.assert_called_once_with(os.PRIO_PROCESS, 424242, 5)
            env = captured["kw"]["env"]
            self.assertIsNot(env, base_env)
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                self.assertEqual(env[var], "8")

    def test_gpu_start_reader_keeps_normal_priority_when_opted_in(self):
        base_env = {"PATH": "x"}
        args = ["strata-vision", "--mmproj", "m.gguf", "--model", "t.gguf", "--gpu"]
        captured = {}
        with mock.patch.dict(os.environ, {"STRATA_VISION_CPU_CAP": "1"}):
            with mock.patch("os.setpriority", create=True) as setprio:
                self._start_with_fake_popen(self._fake_vision(args, base_env), captured)
                setprio.assert_not_called()
        self.assertNotIn("creationflags", captured["kw"])
        self.assertIs(captured["kw"]["env"], base_env)

    def test_child_env_sets_ncxv_threads_for_muse_and_mix_when_opted_in(self):
        with mock.patch.object(server.Vision, "default_cpu_threads", return_value=8), \
             mock.patch.dict(os.environ, {"STRATA_VISION_CPU_CAP": "1"}, clear=False), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ["STRATA_VISION_CPU_CAP"] = "1"
            os.environ.pop("NCXV_THREADS", None)
            mu = server.child_env({"arch": muse_kind.ARCH, "backend": "hip", "args": []})
            self.assertEqual(mu["NCXV_THREADS"], "8")
            mix = server.child_env({"engine": "mix", "args": []})
            self.assertEqual(mix["NCXV_THREADS"], "8")
            explicit = server.child_env({"arch": muse_kind.ARCH, "backend": "hip",
                                         "env": {"NCXV_THREADS": "4"}, "args": []})
            self.assertEqual(explicit["NCXV_THREADS"], "4")
            os.environ.pop("STRATA_VISION_CPU_CAP", None)
            self.assertNotIn("NCXV_THREADS", server.child_env({"arch": muse_kind.ARCH, "args": []}))


if __name__ == "__main__":
    unittest.main()
