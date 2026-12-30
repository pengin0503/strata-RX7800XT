"""Hardware-free end-to-end regression tests for RX 7800 XT (gfx1101)
Ubuntu 24.04.5 LTS (ROCm 10.2, headless 15872 MiB) prefill & decode
optimization propagation across strata_control and serve/server.py.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import hipblaslt_tuning as ht  # noqa: E402
from strata_control import speed_switches as W  # noqa: E402
from serve import mix_serve_adapter as msa  # noqa: E402
from serve import server  # noqa: E402


RX7800XT_GPU = {
    "name": "AMD Radeon RX 7800 XT",
    "vendor": "amd",
    "arch": "gfx1101",
    "vram_gb": 16.0,
}

EXPECTED_CHILD_ENV_DEFAULTS = {
    "STRATA_HIPBLASLT_TABLE": "on",
    "STRATA_HIP_SAFE_CAP_MIB": "15360",
    "STRATA_VRAM_CAP_MIB": "15360",
    "STRATA_HIP_GRAPH": "1",
    "STRATA_HC_Q8": "0",
    "STRATA_KV_FP8": "0",
    "STRATA_Q4_PF_I8": "1",
    "STRATA_RDNA3_WMMA_SWIZZLE": "1",
}


def _make_fake_hip_package(root: Path, *, version: int = 100500, header_v2: bool = True) -> Path:
    pkg = root / "engine-hip-rdna3"
    tuning_dir = pkg / ht.TABLE_DIR
    tuning_dir.mkdir(parents=True, exist_ok=True)
    (pkg / "BUILD.json").write_text(
        json.dumps({"version": "0.2.25", "backend": "hip", "hipblaslt_version": version}),
        encoding="utf-8",
    )
    table_path = tuning_dir / ht.table_name("gfx1101", version)
    header = f"{ht.HEADER_V2 if header_v2 else ht.HEADER} gfx1101 {version}"
    row = (
        "bf16 128 2560 128 4096 73754 Cijk_Ailk_Bljk_BBS_BH_MT128x128x32"
        if header_v2
        else "bf16 128 2560 128 4096 73754"
    )
    table_path.write_text(
        f"# synthetic gfx1101 tuning table\n{header}\n{row}\n",
        encoding="utf-8",
    )
    return pkg


class TestHipblasltTuningGfx1101(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_auto_archs_includes_gfx1101(self) -> None:
        self.assertIn("gfx1101", ht.AUTO_ARCHS)

    def test_resolve_gfx1101_hipblaslt_100500_in_auto_mode(self) -> None:
        pkg = _make_fake_hip_package(self.root, version=100500, header_v2=True)
        decision = ht.resolve(pkg, ["gfx1101"], environ={})
        self.assertIsNotNone(decision.path, f"Expected gfx1101 table resolution, got: {decision.message}")
        self.assertEqual(decision.path.name, "gfx1101-hipblaslt-100500.txt")
        self.assertEqual(decision.level, "info")

    def test_resolve_gfx1101_respects_explicit_off(self) -> None:
        pkg = _make_fake_hip_package(self.root, version=100500, header_v2=True)
        decision = ht.resolve(pkg, ["gfx1101"], environ={ht.SWITCH: "off"})
        self.assertIsNone(decision.path)


class TestServerChildEnvRx7800Xt(unittest.TestCase):
    def _run_child_env(
        self,
        *,
        base_os_env: dict[str, str],
        cfg_env: dict[str, str] | None = None,
        backend: str = "hip",
    ) -> dict[str, str]:
        cfg = {
            "backend": backend,
            "args": ["--native", "/models/qwen4.gguf"],
            "env": dict(cfg_env or {}),
        }
        with mock.patch.dict(os.environ, base_os_env, clear=True), \
             mock.patch.object(server.sys, "platform", "linux"), \
             mock.patch.object(server, "hip_visible", return_value=[]), \
             mock.patch.object(server, "hip_auto_devices", return_value=[]), \
             mock.patch.object(server, "sh_stream_warning", return_value=""):
            return server.child_env(cfg)

    def test_strips_toxic_vars_and_injects_rx7800xt_flags_on_linux_hip(self) -> None:
        env = self._run_child_env(
            base_os_env={
                "PATH": "/usr/bin",
                "GPU_MAX_HW_QUEUES": "8",
                "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
            },
            cfg_env={
                "STRATA_DRIVE_TEMP": "/tmp/spill",
                "GPU_MAX_HW_QUEUES": "4",
                "HSA_OVERRIDE_GFX_VERSION": "11.0.1",
            },
        )
        self.assertNotIn("STRATA_DRIVE_TEMP", env)
        self.assertNotIn("GPU_MAX_HW_QUEUES", env)
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", env)
        for key, expected in EXPECTED_CHILD_ENV_DEFAULTS.items():
            self.assertEqual(
                env.get(key),
                expected,
                f"Expected {key}={expected!r}, got {env.get(key)!r}",
            )

    def test_respects_explicit_user_overrides(self) -> None:
        env = self._run_child_env(
            base_os_env={"PATH": "/usr/bin"},
            cfg_env={
                "STRATA_HIP_GRAPH": "0",
                "STRATA_HIP_SAFE_CAP_MIB": "15360",
                "STRATA_HIPBLASLT_TABLE": "off",
                "STRATA_Q4_PF_I8": "0",
                "STRATA_RDNA3_WMMA_SWIZZLE": "0",
            },
        )
        self.assertEqual(env["STRATA_HIP_GRAPH"], "0")
        self.assertEqual(env["STRATA_HIP_SAFE_CAP_MIB"], "15360")
        self.assertEqual(env["STRATA_HIPBLASLT_TABLE"], "off")
        self.assertEqual(env["STRATA_Q4_PF_I8"], "0")
        self.assertEqual(env["STRATA_RDNA3_WMMA_SWIZZLE"], "0")

    def test_child_caps_follow_display_default_and_conservative_conflict_resolution(self) -> None:
        for inherited, model_env, expected in (
            ({}, {}, "15360"),
            ({"STRATA_VRAM_CAP_MIB": "15872", "STRATA_HIP_SAFE_CAP_MIB": "15872"}, {}, "15872"),
            ({"STRATA_VRAM_CAP_MIB": "15872"}, {}, "15872"),
            ({}, {"STRATA_HIP_SAFE_CAP_MIB": "15872"}, "15872"),
            ({"STRATA_SAFE_HIP_CAP_MIB": "14848"}, {}, "14848"),
            ({"STRATA_VRAM_CAP_MIB": "15360"}, {"STRATA_HIP_SAFE_CAP_MIB": "15872"}, "15360"),
            ({"STRATA_HIP_SAFE_CAP_MIB": "15360"}, {"STRATA_VRAM_CAP_MIB": "15872"}, "15360"),
            ({"STRATA_HIP_SAFE_CAP_MIB": "NaN", "STRATA_VRAM_CAP_MIB": "9e5"}, {}, "15360"),
            ({"STRATA_HIP_SAFE_CAP_MIB": "0", "STRATA_VRAM_CAP_MIB": "15872"}, {}, "15872"),
        ):
            with self.subTest(inherited=inherited, model_env=model_env):
                env = self._run_child_env(base_os_env={"PATH": "/usr/bin", **inherited}, cfg_env=model_env)
                self.assertEqual(env.get("STRATA_VRAM_CAP_MIB"), expected)
                self.assertEqual(env.get("STRATA_HIP_SAFE_CAP_MIB"), expected)

    def test_saved_model_cannot_raise_the_launchers_vram_ceiling(self) -> None:
        keys = ("STRATA_HIP_SAFE_CAP_MIB", "STRATA_VRAM_CAP_MIB", "STRATA_SAFE_HIP_CAP_MIB")
        for key in keys:
            for launch, model, expected in (
                ({}, {key: "65536"}, "15872"),
                ({"STRATA_OS_PROFILE": " linux_rocm_display "}, {key: "15872"}, "15360"),
                ({"STRATA_RX7800XT_AUTO_OPT": "0", key: "14400"}, {key: "15872"}, "14400"),
                ({key: "14400"}, {key: "15872"}, "14400"),
                ({key: "15872"}, {key: "14000"}, "14000"),
                ({key: "14800"}, {key: "invalid"}, "14800"),
                ({"STRATA_DGPU_DISPLAY": "YeS"}, {key: "15872"}, "15360"),
                ({"STRATA_OS_PROFILE": "linux_rocm_display"}, {key: "15872"}, "15360"),
                ({"STRATA_DGPU_DISPLAY": "0", "DISPLAY": ":0"}, {key: "15872"}, "15872"),
            ):
                with self.subTest(launch=launch, model=model):
                    env = self._run_child_env(base_os_env={"PATH": "/usr/bin", **launch}, cfg_env=model)
                    self.assertEqual([env[k] for k in keys], [expected] * len(keys))

        cfg = {"backend": "hip", "vision": {"env": dict.fromkeys(keys, "65536")}}
        reader = server.vision_env(cfg, {"STRATA_VRAM_CAP_MIB": "14000"}, {})
        self.assertEqual([reader[k] for k in keys], ["14000"] * len(keys))

    def test_respects_auto_opt_disabled_in_env_and_cfg(self) -> None:
        env_from_os = self._run_child_env(
            base_os_env={"PATH": "/usr/bin", "STRATA_RX7800XT_AUTO_OPT": "0", "STRATA_DRIVE_TEMP": "/tmp"},
        )
        self.assertNotIn("STRATA_DRIVE_TEMP", env_from_os)
        self.assertEqual(env_from_os.get("STRATA_RX7800XT_AUTO_OPT"), "0")
        for key in EXPECTED_CHILD_ENV_DEFAULTS:
            self.assertNotIn(
                key,
                env_from_os,
                f"{key} must not be auto-injected when STRATA_RX7800XT_AUTO_OPT=0 in os.environ",
            )

        env_from_cfg = self._run_child_env(
            base_os_env={"PATH": "/usr/bin"},
            cfg_env={"STRATA_RX7800XT_AUTO_OPT": "0"},
        )
        self.assertEqual(env_from_cfg.get("STRATA_RX7800XT_AUTO_OPT"), "0")
        for key in EXPECTED_CHILD_ENV_DEFAULTS:
            self.assertNotIn(
                key,
                env_from_cfg,
                f"{key} must not be auto-injected when STRATA_RX7800XT_AUTO_OPT=0 in cfg['env']",
            )


class TestMixServePrefillChunkLadder(unittest.TestCase):
    def test_prefill_chunk_ladder_starts_with_4096(self) -> None:
        self.assertGreater(len(msa.PREFILL_CHUNK_LADDER), 0)
        self.assertEqual(msa.PREFILL_CHUNK_LADDER[0], 4096)

    def test_linux_headless_selects_4096_when_headroom_fits(self) -> None:
        self.assertEqual(msa.OS_VRAM_CAPS_MIB["linux-headless"], 15872)

        # 32K k8v4 (~245.76 MiB KV) + base/runtime (~13186 MiB) + 4096*0.45 (~1843.2 MiB)
        # = ~15275 MiB <= 15872 - 512 (15360 MiB) -> headroom fits 4096 chunk.
        budget_32k = msa.compute_safe_prefill_chunk(
            n_ctx=32768,
            kv_format="k8v4",
            os_profile="linux-headless",
            requested_chunk=4096,
        )
        self.assertEqual(budget_32k.os_profile, "linux-headless")
        self.assertEqual(budget_32k.safe_cap_mib, 15872)
        self.assertEqual(budget_32k.prefill_chunk, 4096)
        self.assertTrue(budget_32k.fits_with_margin)
        self.assertLessEqual(
            budget_32k.estimated_peak_mib,
            budget_32k.safe_cap_mib - msa.PEAK_VRAM_SAFETY_MARGIN_MIB,
        )

        # 16K int8 also fits 4096 on linux-headless
        budget_16k = msa.compute_safe_prefill_chunk(
            n_ctx=16384,
            kv_format="int8",
            os_profile="linux-headless",
            requested_chunk=4096,
        )
        self.assertEqual(budget_16k.prefill_chunk, 4096)
        self.assertTrue(budget_16k.fits_with_margin)

        # Tight context (192K k8v4) must still step down safely below 4096
        budget_192k = msa.compute_safe_prefill_chunk(
            n_ctx=196608,
            kv_format="k8v4",
            os_profile="linux-headless",
            requested_chunk=4096,
        )
        self.assertLess(budget_192k.prefill_chunk, 4096)
        self.assertTrue(budget_192k.fits_with_margin)


class TestSpeedSwitchesGfx1101(unittest.TestCase):
    def test_route_tail_skip_applies_for_gfx1101_hip(self) -> None:
        cfg = {"model_name": "qwen3.8-flash-next-iq3_s", "backend": "hip"}
        self.assertTrue(W.applies("route_tail_skip", cfg, [RX7800XT_GPU]))
        self.assertTrue(
            W.applies("route_tail_skip", {"model_name": "qwen3.8-flash-next-iq3_s"}, [RX7800XT_GPU], "hip"),
            "Should also apply when backend='hip' is supplied via argument",
        )

    def test_route_tail_skip_excluded_on_non_hip_non_cuda(self) -> None:
        for backend in ("cpu", "sycl", "metal"):
            self.assertFalse(
                W.applies("route_tail_skip", {"backend": backend}, [RX7800XT_GPU]),
                f"route_tail_skip should not apply on backend={backend!r}",
            )


if __name__ == "__main__":
    unittest.main()
