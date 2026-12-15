"""Regression tests for the 5 RX 7800 XT (gfx1101) opt-in speed switches in strata_control.speed_switches."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import speed_switches as W  # noqa: E402

RX7800XT_SWITCHES: dict[str, dict[str, str]] = {
    "rx7800xt_q8_inplace": {"STRATA_Q8_INPLACE": "1"},
    "rx7800xt_mmvq_il": {"STRATA_HIP_MMVQ_IL": "1"},
    "rx7800xt_mmvq_il_rdna3": {"STRATA_HIP_MMVQ_IL_RDNA3": "1"},
    "rx7800xt_bf16_short_w32": {"STRATA_HIP_BF16_SHORT_W32": "1"},
    "rx7800xt_pcie_fast_link": {"STRATA_PCIE_FAST_LINK": "1"},
}

RX7800XT = {"name": "AMD Radeon RX 7800 XT", "vendor": "amd", "arch": "gfx1101", "vram_gb": 16.0}
RX7800XT_SUFFIX = {"name": "AMD Radeon RX 7800 XT", "vendor": "amd", "arch": "gfx1101:sramecc-:xnack-", "vram_gb": 16.0}
RX7800XT_NAME_ONLY = {"name": "AMD Radeon RX 7800 XT", "vendor": "amd"}
R9700 = {"name": "AMD Radeon AI PRO R9700", "vendor": "amd", "arch": "gfx1201", "vram_gb": 32.0}
RX9070XT = {"name": "AMD Radeon RX 9070 XT", "vendor": "amd", "arch": "gfx1201", "vram_gb": 16.0}
RX7900XTX = {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "arch": "gfx1100", "vram_gb": 24.0}
STRIX = {"name": "AMD Radeon 8060S", "vendor": "amd", "arch": "gfx1151", "vram_gb": 96.0, "uma": True}
RTX4090 = {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "arch": "89", "vram_gb": 24.0}
RTX3060 = {"name": "NVIDIA GeForce RTX 3060", "vendor": "nvidia", "arch": "86", "vram_gb": 12.0}

QWEN_HIP = {"model_name": "qwen3.8-flash-next-iq3_s", "backend": "hip", "args": ["--native", "m.gguf"], "env": {"PATH": "/bin"}}
QWEN_CUDA = {**QWEN_HIP, "backend": "cuda"}
QWEN_CPU = {**QWEN_HIP, "backend": "cpu"}
QWEN36_HIP = {"arch": "qwen35moe", "model_name": "qwen3.6-35b-a3b-ud-q4_k_xl", "backend": "hip", "args": ["--native", "m.gguf"], "env": {"PATH": "/bin"}}
DEEPSEEK_HIP = {"arch": "deepseek41", "backend": "hip", "exe": "strata-dsv41", "args": ["--pack", "p"], "env": {}}


class TestRx7800xtSpeedSwitches(unittest.TestCase):
    def test_contract_metadata_and_defaults(self) -> None:
        app_ids = {s.id for s in W.app_switches()}
        env_map = W.env_names()
        for sid, expected_env in RX7800XT_SWITCHES.items():
            self.assertIn(sid, W.BY_ID, sid)
            self.assertIn(sid, app_ids, f"{sid} must be exposed to the desktop app")
            sw = W.BY_ID[sid]
            self.assertEqual(sw.only, "qwen-rx7800xt", sid)
            self.assertEqual(sw.default, "off", sid)
            self.assertFalse(sw.terminal_only, sid)
            self.assertEqual(dict(sw.env), expected_env, sid)
            self.assertRegex(sw.effect, r"Off by default", sid)
            self.assertNotRegex(sw.effect, r"STRATA_|DS4_|--|env", sid)
            for env_key in expected_env:
                self.assertIs(env_map[env_key], sw, env_key)
                self.assertIn("off by default; set 1 to turn on", W.env_words(env_key))

    def test_applies_on_hip_gfx1101_and_rx7800xt_name_fallback(self) -> None:
        for gpu in (RX7800XT, RX7800XT_SUFFIX, RX7800XT_NAME_ONLY):
            applicable_ids = {s.id for s in W.applicable(QWEN_HIP, [gpu])}
            for sid in RX7800XT_SWITCHES:
                self.assertTrue(W.applies(sid, QWEN_HIP, [gpu]), f"{sid} should apply for {gpu}")
                self.assertIn(sid, applicable_ids, f"{sid} missing from applicable() for {gpu}")

        # Backend passed via argument when config omits backend
        cfg_no_backend = {"model_name": "qwen3.8-flash-next-iq3_s"}
        for sid in RX7800XT_SWITCHES:
            self.assertTrue(W.applies(sid, cfg_no_backend, [RX7800XT], backend="hip"), sid)
            self.assertTrue(W.applies(sid, QWEN36_HIP, [RX7800XT]), f"{sid} applies to qwen35moe on HIP gfx1101")

    def test_stays_off_on_cuda_radeon_9000_cpu_and_other_gpus(self) -> None:
        disallowed_cases = [
            ("cuda + RTX 4090", QWEN_CUDA, [RTX4090], None),
            ("cuda + RTX 3060", QWEN_CUDA, [RTX3060], None),
            ("cuda + RX 7800 XT", QWEN_CUDA, [RX7800XT], None),
            ("hip + R9700 (gfx1201)", QWEN_HIP, [R9700], None),
            ("hip + RX 9070 XT (gfx1201)", QWEN_HIP, [RX9070XT], None),
            ("hip + RX 9070 XT name only", QWEN_HIP, [{"name": "AMD Radeon RX 9070 XT", "vendor": "amd"}], None),
            ("hip + RX 7900 XTX (gfx1100)", QWEN_HIP, [RX7900XTX], None),
            ("hip + Strix Halo (gfx1151)", QWEN_HIP, [STRIX], None),
            ("cpu + no gpu", QWEN_CPU, [], None),
            ("cpu + RX 7800 XT", QWEN_CPU, [RX7800XT], None),
            ("sycl + RX 7800 XT", {**QWEN_HIP, "backend": "sycl"}, [RX7800XT], None),
            ("metal + RX 7800 XT", {**QWEN_HIP, "backend": "metal"}, [RX7800XT], None),
            ("no backend + RX 7800 XT", {"model_name": "qwen3.8-flash-next-iq3_s"}, [RX7800XT], None),
            ("deepseek retired config", DEEPSEEK_HIP, [RX7800XT], None),
            ("non-amd vendor", QWEN_HIP, [{"name": "AMD Radeon RX 7800 XT", "vendor": "nvidia", "arch": "gfx1101"}], None),
        ]
        for label, cfg, gpus, backend in disallowed_cases:
            applicable_ids = {s.id for s in W.applicable(cfg, gpus, backend)}
            for sid in RX7800XT_SWITCHES:
                self.assertFalse(W.applies(sid, cfg, gpus, backend), f"{sid} must not apply for {label}")
                self.assertNotIn(sid, applicable_ids, f"{sid} must not appear in applicable() for {label}")

    def test_default_off_set_true_and_set_false_roundtrip(self) -> None:
        base_env = {"PATH": "/native/bin", "STRATA_PREFILL": "2"}
        for sid, expected_env in RX7800XT_SWITCHES.items():
            env_key = next(iter(expected_env))
            # Default OFF
            self.assertFalse(W.is_set({}, sid), sid)
            self.assertFalse(W.is_on({}, sid), sid)
            self.assertFalse(W.is_on({env_key: "0"}, sid), sid)
            self.assertFalse(W.is_on({env_key: "yes"}, sid), sid)
            self.assertEqual(W.set_switch(base_env, sid, False), base_env, sid)

            # Turn ON: writes exact STRATA_*="1" without touching other switches or keys
            enabled = W.set_switch(base_env, sid, True)
            self.assertEqual(enabled, {**base_env, **expected_env}, sid)
            self.assertTrue(W.is_set(enabled, sid), sid)
            self.assertTrue(W.is_on(enabled, sid), sid)
            for other_sid in RX7800XT_SWITCHES:
                if other_sid != sid:
                    self.assertFalse(W.is_set(enabled, other_sid), f"{sid} must not affect {other_sid}")
                    self.assertFalse(W.is_on(enabled, other_sid), f"{sid} must not turn on {other_sid}")

            # Turn OFF: removes STRATA_* cleanly and restores base_env
            restored = W.set_switch(enabled, sid, False)
            self.assertEqual(restored, base_env, sid)
            self.assertEqual(json.dumps(restored), json.dumps(base_env), sid)
            self.assertNotIn(env_key, restored, sid)
            self.assertFalse(W.is_set(restored, sid), sid)
            self.assertFalse(W.is_on(restored, sid), sid)


if __name__ == "__main__":
    unittest.main()
