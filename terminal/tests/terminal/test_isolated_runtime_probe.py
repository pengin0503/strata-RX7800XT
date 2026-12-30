"""R1: binary_smoke must probe the candidate package's own runtime in a child before promotion."""

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from strata_control import updater


def component(folder: Path, *, exe_name="strata", backend="hip"):
    exe = folder / exe_name
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return SimpleNamespace(exe=exe, root=folder, version="0.1.98", backend=backend)


def put_device_helper(folder: Path, *, subdir=""):
    target = folder / subdir / "strata-device"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    target.chmod(target.stat().st_mode | stat.S_IXUSR)
    return target


def smoke_runner(*, probe_result=None, probe_error=None):
    """Fake _run_reaped: --version always loads, the packaged device probe is configurable."""
    calls = []

    def run(cmd, *, timeout, env=None, cwd=None):
        calls.append({"cmd": list(cmd), "timeout": timeout, "env": dict(env or {}), "cwd": cwd})
        if str(cmd[-1]) == "--version":
            return subprocess.CompletedProcess(cmd, 0, "strata 0.1.98\n", "")
        if probe_error is not None:
            raise probe_error
        if probe_result is not None:
            return probe_result
        return subprocess.CompletedProcess(cmd, 0, "GPU 0: AMD Radeon RX 7800 XT\n", "")

    return run, calls


class IsolatedRuntimeProbe(unittest.TestCase):
    def setUp(self):
        # hip_test_cards imports serve.server only to parse HIP cards; offline tests
        # stub that parser so they do not need jinja2 or any GPU.
        stub = SimpleNamespace(parse_hip_devices=lambda _text: [])
        self._modules = mock.patch.dict(sys.modules, {"serve": SimpleNamespace(server=stub),
                                                     "serve.server": stub})
        self._modules.start()
        self.addCleanup(self._modules.stop)

    def test_version_then_packaged_device_helper_with_isolated_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            comp = component(folder)
            helper = put_device_helper(folder)
            run, calls = smoke_runner()
            with mock.patch.object(updater, "_run_reaped", side_effect=run):
                res = updater.binary_smoke(comp)
            self.assertIn("--version only", res["detail"])
            self.assertEqual(res["runtime_probe"]["mode"], "passed")
            self.assertEqual(res["runtime_probe"]["device_lines"], 1)
            # hip_test_cards may probe first (tolerant); the strict R1 gate runs after --version.
            self.assertEqual([c["cmd"][-1] for c in calls][-2:], ["--version", "--list-devices"])
            gate = calls[-1]
            self.assertEqual(gate["cmd"], [str(helper), "--list-devices"])
            self.assertEqual(gate["cwd"], str(folder))
            self.assertEqual(gate["env"]["LD_LIBRARY_PATH"].split(os.pathsep)[0], str(folder),
                             "candidate package libs must come first")

    def test_nonzero_or_timed_out_probe_blocks_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            comp = component(folder)
            put_device_helper(folder)
            bad, _ = smoke_runner(probe_result=subprocess.CompletedProcess(
                ["x"], 250, "", "libhsa-runtime64: init failed\n"))
            with mock.patch.object(updater, "_run_reaped", side_effect=bad):
                with self.assertRaises(updater.TestStartFailed) as e:
                    updater.binary_smoke(comp)
            self.assertIn("not promoted", e.exception.reason)
            self.assertIn("250", e.exception.reason)

            timeout_err = subprocess.TimeoutExpired(["strata-device", "--list-devices"], 30)
            timed_out, _ = smoke_runner(probe_error=timeout_err)
            with mock.patch.object(updater, "_run_reaped", side_effect=timed_out):
                with self.assertRaises(updater.TestStartFailed) as e:
                    updater.binary_smoke(comp)
            self.assertIn("could not finish", e.exception.reason)
            self.assertIn("TimeoutExpired", e.exception.reason)

    def test_no_helper_or_kfd_native_stays_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            comp = component(folder)
            ok, calls = smoke_runner()
            with mock.patch.object(updater, "_run_reaped", side_effect=ok):
                res = updater.binary_smoke(comp)
            self.assertEqual(res["runtime_probe"]["mode"], "unverified")
            self.assertEqual(res["runtime_probe"]["reason"], "no-device-helper")
            self.assertEqual([c["cmd"][-1] for c in calls], ["--version"],
                             "no system ROCm probe on a GPU-less CI machine")

            put_device_helper(folder)
            (folder / "kfd").mkdir()
            kfd = component(folder / "kfd", exe_name="strata-glimmer-kfd", backend="kfd")
            put_device_helper(kfd.root)
            with mock.patch.object(updater, "_run_reaped", side_effect=ok) as mocked:
                res = updater.binary_smoke(kfd)
            self.assertEqual(res["runtime_probe"], {"mode": "unverified", "reason": "kfd-native"})
            self.assertEqual(mocked.call_count, 1)

    def test_probe_uses_bin_helper_and_bounds_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            comp = component(folder)
            helper = put_device_helper(folder, subdir="bin")
            env = dict(os.environ)
            env["LD_LIBRARY_PATH"] = str(folder / "lib")
            calls = []
            def probe_run(cmd, *, timeout, env=None, cwd=None):
                calls.append({"cmd": list(cmd), "timeout": timeout, "env": dict(env or {}), "cwd": cwd})
                return subprocess.CompletedProcess(cmd, 0, "GPU 0\n", "")
            res = updater.isolated_runtime_probe(comp, env, timeout=999, run=probe_run)
            self.assertEqual(res["mode"], "passed")
            self.assertEqual(calls[0]["cmd"], [str(helper), "--list-devices"])
            self.assertEqual(calls[0]["timeout"], updater.ISOLATED_RUNTIME_TIMEOUT)


if __name__ == "__main__":
    unittest.main()
