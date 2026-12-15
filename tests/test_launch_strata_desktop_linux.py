#!/usr/bin/env python3
"""Hardware-free unit tests for tools/LAUNCH-STRATA-DESKTOP-LINUX.sh."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = REPO_ROOT / "tools" / "LAUNCH-STRATA-DESKTOP-LINUX.sh"

ROCMINFO_AGENT2_DGPU = """\
ROCk module is loaded
=====================
HSA Agents
=====================
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1101
  Marketing Name:          AMD Radeon RX 7800 XT
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    gfx1036
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
"""

ROCMINFO_IGPU_FIRST = """\
=====================
HSA Agents
=====================
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1036
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    gfx1101
  Marketing Name:          AMD Radeon RX 7800 XT
  Device Type:             GPU
"""

ROCMINFO_IGPU_ONLY = """\
=====================
HSA Agents
=====================
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1036
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
"""


def write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def create_dual_gpu_drm(root: Path, dgpu_connected: bool, igpu_connected: bool) -> Path:
    """Create a realistic dual-GPU /sys/class/drm mock (RX 7800 XT + Ryzen iGPU)."""
    # card0 = RX 7800 XT (PCI 1002:747e, 16 GiB VRAM)
    write_text(root / "card0" / "device" / "vendor", "0x1002\n")
    write_text(root / "card0" / "device" / "device", "0x747e\n")
    write_text(root / "card0" / "device" / "mem_info_vram_total", str(16 * 1024**3) + "\n")
    write_text(root / "card0-DP-1" / "status", "connected\n" if dgpu_connected else "disconnected\n")
    write_text(root / "card0-HDMI-A-1" / "status", "disconnected\n")

    # card1 = Ryzen 7 9700X iGPU (PCI 1002:164e, 512 MiB VRAM)
    write_text(root / "card1" / "device" / "vendor", "0x1002\n")
    write_text(root / "card1" / "device" / "device", "0x164e\n")
    write_text(root / "card1" / "device" / "mem_info_vram_total", str(512 * 1024**2) + "\n")
    write_text(root / "card1-HDMI-A-2" / "status", "connected\n" if igpu_connected else "disconnected\n")
    return root


class TestLaunchStrataDesktopLinux(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.models_dir = self.base / "Models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.rocminfo_file = write_text(self.base / "rocminfo.txt", ROCMINFO_AGENT2_DGPU)
        self.drm_root = create_dual_gpu_drm(self.base / "drm", dgpu_connected=True, igpu_connected=False)
        self.swappiness_file = write_text(self.base / "swappiness", "0\n")
        self.proc_mounts = write_text(
            self.base / "mounts",
            f"/dev/nvme1n1p1 {self.models_dir} ntfs3 ro,relatime 0 0\n",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_launcher(
        self,
        extra_args: list[str] | None = None,
        env_overrides: dict[str, str | None] | None = None,
        include_default_mocks: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = ["bash", str(LAUNCHER)]
        if include_default_mocks:
            cmd += [
                "--mock-rocminfo",
                str(self.rocminfo_file),
                "--mock-drm-root",
                str(self.drm_root),
                "--models-dir",
                str(self.models_dir),
                "--mock-swappiness-file",
                str(self.swappiness_file),
                "--mock-proc-mounts",
                str(self.proc_mounts),
                "--mock-memlock",
                "unlimited",
            ]
        if extra_args:
            cmd += extra_args

        env = os.environ.copy()
        env.setdefault("XDG_SESSION_TYPE", "wayland")
        env.setdefault("WAYLAND_DISPLAY", "wayland-0")
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v

        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def test_default_is_dry_run_desktop_display_profile(self) -> None:
        res = self.run_launcher()
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("=== Strata Linux Launch Plan (DRY-RUN) ===", res.stdout)
        self.assertIn("MODE=desktop", res.stdout)
        self.assertIn("ENV ROCR_VISIBLE_DEVICES=0", res.stdout)
        self.assertIn("ENV HIP_VISIBLE_DEVICES=0", res.stdout)
        self.assertIn("ENV STRATA_OS_PROFILE=linux_rocm_display", res.stdout)
        self.assertIn("ENV STRATA_VRAM_CAP_MIB=15360", res.stdout)
        self.assertIn("ENV STRATA_KV_FP8=0", res.stdout)
        self.assertIn("ENV STRATA_HC_Q8=0", res.stdout)
        self.assertIn("ENV STRATA_HIP_SAFE_CAP_MIB=15360", res.stdout)
        self.assertIn("ENV STRATA_HIP_GRAPH=1", res.stdout)

    def test_igpu_first_pins_gfx1101_to_index_1(self) -> None:
        igpu_first = write_text(self.base / "rocminfo_igpu_first.txt", ROCMINFO_IGPU_FIRST)
        res = self.run_launcher(["--mock-rocminfo", str(igpu_first)])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("ENV ROCR_VISIBLE_DEVICES=1", res.stdout)
        self.assertIn("ENV HIP_VISIBLE_DEVICES=1", res.stdout)
        self.assertIn("Agent 3", res.stdout)

    def test_missing_gfx1101_fails_without_igpu_fallback(self) -> None:
        igpu_only = write_text(self.base / "rocminfo_igpu_only.txt", ROCMINFO_IGPU_ONLY)
        res = self.run_launcher(["--mock-rocminfo", str(igpu_only)])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("gfx1101", res.stderr)
        self.assertNotIn("ENV ROCR_VISIBLE_DEVICES=", res.stdout)

    def test_sysfs_kfd_fallback_detects_gfx1101(self) -> None:
        kfd_root = self.base / "kfd_nodes"
        # Node 0: CPU (simd_count 0)
        write_text(kfd_root / "0" / "properties", "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n")
        # Node 1: iGPU (simd_count 8, gfx1036 -> 100306)
        write_text(kfd_root / "1" / "properties", "cpu_cores_count 0\nsimd_count 8\ngfx_target_version 100306\n")
        # Node 2: RX 7800 XT (simd_count 240, gfx1101 -> 110100)
        write_text(kfd_root / "2" / "properties", "cpu_cores_count 0\nsimd_count 240\ngfx_target_version 110100\n")

        res = self.run_launcher(
            extra_args=[
                "--mock-kfd-root",
                str(kfd_root),
                "--mock-drm-root",
                str(self.drm_root),
                "--models-dir",
                str(self.models_dir),
                "--mock-swappiness-file",
                str(self.swappiness_file),
                "--mock-proc-mounts",
                str(self.proc_mounts),
                "--mock-memlock",
                "unlimited",
            ],
            include_default_mocks=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("ENV ROCR_VISIBLE_DEVICES=1", res.stdout)
        self.assertIn("ENV HIP_VISIBLE_DEVICES=1", res.stdout)
        self.assertIn("sysfs-kfd", res.stdout)

    def test_headless_dgpu_ignores_igpu_connected_monitor(self) -> None:
        headless_drm = create_dual_gpu_drm(
            self.base / "drm_headless", dgpu_connected=False, igpu_connected=True
        )
        res = self.run_launcher(["--mock-drm-root", str(headless_drm)])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("ENV STRATA_OS_PROFILE=linux_rocm_headless", res.stdout)
        self.assertIn("ENV STRATA_VRAM_CAP_MIB=15872", res.stdout)
        self.assertIn("drm_card=card0, connected=none", res.stdout)

    def test_hip_graph_can_be_explicitly_reenabled_in_cli_mode(self) -> None:
        res = self.run_launcher(["--mode", "cli", "--no-hip-graph", "--hip-graph"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("MODE=cli", res.stdout)
        self.assertIn("ENV STRATA_HIP_GRAPH=1", res.stdout)
        self.assertIn("strata serve", res.stdout)
        self.assertIn(f"--models-dir {self.models_dir}", res.stdout)
        self.assertNotIn("ELECTRON_OZONE_PLATFORM_HINT", res.stdout)

    def test_invalid_mode_returns_error(self) -> None:
        res = self.run_launcher(["--mode", "invalid_mode"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("Invalid --mode", res.stderr)

    def test_wayland_x11_and_auto_electron_flags(self) -> None:
        res_wl = self.run_launcher(env_overrides={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0"})
        self.assertEqual(res_wl.returncode, 0, msg=res_wl.stderr)
        self.assertIn("ENV ELECTRON_OZONE_PLATFORM_HINT=wayland", res_wl.stdout)
        self.assertIn("--ozone-platform-hint=wayland", res_wl.stdout)
        self.assertIn("--enable-wayland-ime", res_wl.stdout)

        res_x11 = self.run_launcher(env_overrides={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"})
        self.assertEqual(res_x11.returncode, 0, msg=res_x11.stderr)
        self.assertIn("ENV ELECTRON_OZONE_PLATFORM_HINT=x11", res_x11.stdout)
        self.assertIn("--ozone-platform=x11", res_x11.stdout)

        res_auto = self.run_launcher(env_overrides={"XDG_SESSION_TYPE": None, "DISPLAY": None, "WAYLAND_DISPLAY": None})
        self.assertEqual(res_auto.returncode, 0, msg=res_auto.stderr)
        self.assertIn("ENV ELECTRON_OZONE_PLATFORM_HINT=auto", res_auto.stdout)
        self.assertIn("--ozone-platform-hint=auto", res_auto.stdout)
        self.assertIn("[WARN] Neither DISPLAY nor WAYLAND_DISPLAY is set", res_auto.stdout)

    def test_check_only_pass_warn_and_fail(self) -> None:
        # Clean pass
        res_ok = self.run_launcher(["--check-only"])
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)
        self.assertIn("Preflight summary: 0 fail(s), 0 warning(s)", res_ok.stdout)
        self.assertNotIn("DRY-RUN", res_ok.stdout)

        # Warnings: rw mount, swappiness=60, low memlock
        rw_mounts = write_text(
            self.base / "mounts_rw",
            f"/dev/nvme1n1p1 {self.models_dir} ntfs3 rw,relatime 0 0\n",
        )
        bad_swap = write_text(self.base / "swappiness_60", "60\n")
        res_warn = self.run_launcher(
            [
                "--check-only",
                "--mock-proc-mounts",
                str(rw_mounts),
                "--mock-swappiness-file",
                str(bad_swap),
                "--mock-memlock",
                "65536",
            ]
        )
        self.assertEqual(res_warn.returncode, 0, msg=res_warn.stderr)
        self.assertIn("not read-only", res_warn.stdout)
        self.assertIn("vm.swappiness=60", res_warn.stdout)
        self.assertIn("65536 KiB is below 16 GiB", res_warn.stdout)
        self.assertIn("0 fail(s), 3 warning(s)", res_warn.stdout)

        # Fail: missing models dir
        missing_dir = self.base / "does_not_exist"
        res_fail = self.run_launcher(["--check-only", "--models-dir", str(missing_dir)])
        self.assertEqual(res_fail.returncode, 1)
        self.assertIn("Models directory not found", res_fail.stderr)

    def test_execute_mode_unsets_forbidden_vars_and_sets_invariants_in_child_env(self) -> None:
        probe_script = self.base / "env_probe.py"
        write_text(
            probe_script,
            (
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "keys = [\n"
                "  'GPU_MAX_HW_QUEUES', 'HSA_OVERRIDE_GFX_VERSION',\n"
                "  'STRATA_DRIVE_TEMP', 'PAL_DISABLE_SDMA',\n"
                "  'ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES',\n"
                "  'STRATA_OS_PROFILE', 'STRATA_VRAM_CAP_MIB', 'STRATA_HIP_SAFE_CAP_MIB',\n"
                "  'STRATA_KV_FP8', 'STRATA_HC_Q8', 'STRATA_HIP_GRAPH',\n"
                "  'STRATA_MODELS_DIR', 'STRATA_LAUNCH_MODE',\n"
                "]\n"
                "print(json.dumps({'env': {k: os.environ.get(k) for k in keys}, 'argv': sys.argv[1:]}))\n"
            ),
        )
        probe_script.chmod(probe_script.stat().st_mode | stat.S_IXUSR)

        headless_drm = create_dual_gpu_drm(
            self.base / "drm_exec", dgpu_connected=False, igpu_connected=True
        )
        for graph_args, expected_graph in (([], "1"), (["--no-hip-graph"], "0")):
            with self.subTest(hip_graph=expected_graph):
                res = self.run_launcher(
                    extra_args=["--execute", "--mode", "cli", "--mock-drm-root", str(headless_drm), *graph_args],
                    env_overrides={
                        "STRATA_CLI_CMD": str(probe_script),
                        "GPU_MAX_HW_QUEUES": "8",
                        "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
                        "STRATA_DRIVE_TEMP": "1",
                        "PAL_DISABLE_SDMA": "1",
                        "STRATA_KV_FP8": "1",
                        "STRATA_HC_Q8": "1",
                        "STRATA_HIP_GRAPH": "0" if expected_graph == "1" else "1",
                        "STRATA_HIP_SAFE_CAP_MIB": "16000",
                    },
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                payload = json.loads(res.stdout.strip().splitlines()[-1])
                child_env = payload["env"]

                # Check the actual child, not just the printed plan.
                for forbidden in ("GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION", "STRATA_DRIVE_TEMP", "PAL_DISABLE_SDMA"):
                    self.assertIsNone(child_env[forbidden], msg=forbidden)
                expected = {
                    "ROCR_VISIBLE_DEVICES": "0",
                    "HIP_VISIBLE_DEVICES": "0",
                    "STRATA_OS_PROFILE": "linux_rocm_headless",
                    "STRATA_VRAM_CAP_MIB": "15872",
                    "STRATA_HIP_SAFE_CAP_MIB": "15872",
                    "STRATA_KV_FP8": "0",
                    "STRATA_HC_Q8": "0",
                    "STRATA_HIP_GRAPH": expected_graph,
                    "STRATA_MODELS_DIR": str(self.models_dir),
                    "STRATA_LAUNCH_MODE": "cli",
                }
                self.assertEqual({k: child_env[k] for k in expected}, expected)
                self.assertIn("--models-dir", payload["argv"])


if __name__ == "__main__":
    unittest.main()
