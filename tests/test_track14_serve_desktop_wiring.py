"""Hardware-free parity tests for Track 1-4 opt-in wiring across serve adapter and Desktop bridge."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from terminal.serve.mix_serve_adapter import (  # noqa: E402
        Track14OptInConfig,
        VALID_TRACK14_SAMPLER_PRESETS,
        VALID_TRACK14_YARN_TARGET_CTX,
        build_mix_serve_plan,
    )
    _HAS_TRACK14 = True
except ImportError:
    Track14OptInConfig = None  # type: ignore[assignment]
    VALID_TRACK14_SAMPLER_PRESETS = ()
    VALID_TRACK14_YARN_TARGET_CTX = ()
    build_mix_serve_plan = None  # type: ignore[assignment]
    _HAS_TRACK14 = False

BRIDGE_MJS = REPO_ROOT / "app" / "host" / "src" / "lib" / "mixServeDesktopBridge.mjs"


def _run_node_bridge(expr: str) -> dict:
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node is not installed")
    script = (
        f"import * as b from {json.dumps(BRIDGE_MJS.as_uri())};\n"
        f"const result = ({expr});\n"
        "console.log(JSON.stringify(result));\n"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"node failed ({proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout.strip())


@unittest.skipUnless(_HAS_TRACK14, "Track14OptInConfig not present in mix_serve_adapter on this branch")
class Track14ServeDesktopWiringTests(unittest.TestCase):
    def test_default_off_emits_zero_track14_flags(self) -> None:
        base_plan = build_mix_serve_plan("strata-mix", "model.mix", "ple.gguf")
        off_plan = build_mix_serve_plan(
            "strata-mix", "model.mix", "ple.gguf", track14=Track14OptInConfig()
        )
        self.assertEqual(base_plan.argv, off_plan.argv)
        self.assertEqual(base_plan.env, off_plan.env)
        for arg in off_plan.argv:
            self.assertFalse(arg.startswith("--track14-"), f"unexpected default flag: {arg}")
        for key in off_plan.env:
            self.assertFalse(key.startswith("STRATA_MIX_ENABLE_"), f"unexpected default env: {key}")

        js_cfg = _run_node_bridge('b.buildDesktopMixRuntimeConfig({ presetId: "chat" })')
        self.assertEqual(js_cfg["track14Argv"], [])
        for key in js_cfg["env"]:
            self.assertFalse(key.startswith("STRATA_MIX_ENABLE_"))

    def test_all_opt_in_flags_parity_between_python_and_desktop_bridge(self) -> None:
        t14 = Track14OptInConfig(
            enable_lossless_sampler=True,
            enable_composite_drafter=True,
            enable_quality_guards=True,
            enable_json_grammar_mask=True,
            enable_serve_session=True,
            enable_yarn_leansparse=True,
            sampler_preset="ja_chat",
            yarn_target_ctx=524288,
        )
        py_plan = build_mix_serve_plan(
            "strata-mix",
            "model.mix",
            "ple.gguf",
            os_profile="ubuntu_2404_display",
            track14=t14,
        )
        js_cfg = _run_node_bridge(
            """b.buildDesktopMixRuntimeConfig({
                presetId: "chat",
                osProfile: "ubuntu_2404_display",
                track14: {
                    enableLosslessSampler: true,
                    enableCompositeDrafter: true,
                    enableQualityGuards: true,
                    enableJsonGrammarMask: true,
                    enableServeSession: true,
                    enableYarnLeansparse: true,
                    samplerPreset: "ja_chat",
                    yarnTargetCtx: 524288,
                },
            })"""
        )

        expected_flags = [
            "--track14-lossless-sampler",
            "--track14-composite-drafter",
            "--track14-quality-guards",
            "--track14-json-mask",
            "--track14-serve-session",
            "--track14-yarn-leansparse",
            "--track14-yarn-target-ctx",
            "524288",
        ]
        py_track14_args = [
            a for a in py_plan.argv if a.startswith("--track14-") or a == "524288"
        ]
        self.assertEqual(py_track14_args, expected_flags)
        self.assertEqual(js_cfg["track14Argv"], expected_flags)

        expected_env = {
            "STRATA_HC_Q8": "0",
            "STRATA_KV_FP8": "0",
            "STRATA_MIX_TREE_VERIFY": "0",
            "STRATA_MIX_ENABLE_LOSSLESS_SAMPLER": "1",
            "STRATA_MIX_ENABLE_COMPOSITE_DRAFTER": "1",
            "STRATA_MIX_ENABLE_QUALITY_GUARDS": "1",
            "STRATA_MIX_ENABLE_JSON_MASK": "1",
            "STRATA_MIX_ENABLE_SERVE_SESSION": "1",
            "STRATA_MIX_ENABLE_YARN_LEANSPARSE": "1",
            "STRATA_MIX_SAMPLER_PRESET": "ja_chat",
            "STRATA_MIX_YARN_TARGET_CTX": "524288",
        }
        for k, v in expected_env.items():
            self.assertEqual(py_plan.env.get(k), v, f"python env mismatch for {k}")
            self.assertEqual(js_cfg["env"].get(k), v, f"desktop bridge env mismatch for {k}")

        self.assertIn("STRATA_DRIVE_TEMP", py_plan.unset_env)
        self.assertIn("STRATA_DRIVE_TEMP", js_cfg["unsetEnv"])

    def test_tree_verify_strictly_rejected_in_both_layers(self) -> None:
        with self.assertRaises(ValueError):
            build_mix_serve_plan(
                "strata-mix",
                "model.mix",
                "ple.gguf",
                track14=Track14OptInConfig(enable_composite_drafter=True, tree_verify=True),
            )
        # Also strictly rejected if sneaked in via base_env
        with self.assertRaises(ValueError):
            build_mix_serve_plan(
                "strata-mix",
                "model.mix",
                "ple.gguf",
                base_env={"STRATA_MIX_TREE_VERIFY": "1"},
            )
        sanitized = build_mix_serve_plan(
            "strata-mix",
            "model.mix",
            "ple.gguf",
            base_env={"STRATA_DRIVE_TEMP": "/tmp/bad"},
        )
        self.assertNotIn("STRATA_DRIVE_TEMP", sanitized.env)

        with self.assertRaises(RuntimeError):
            _run_node_bridge(
                'b.buildDesktopMixRuntimeConfig({ track14: { enableCompositeDrafter: true, treeVerify: true } })'
            )

    def test_invalid_yarn_ctx_and_sampler_preset_rejected(self) -> None:
        for preset in VALID_TRACK14_SAMPLER_PRESETS:
            plan = build_mix_serve_plan(
                "strata-mix",
                "model.mix",
                "ple.gguf",
                track14=Track14OptInConfig(enable_lossless_sampler=True, sampler_preset=preset),
            )
            self.assertEqual(plan.env["STRATA_MIX_SAMPLER_PRESET"], preset)

        for ctx in VALID_TRACK14_YARN_TARGET_CTX:
            plan = build_mix_serve_plan(
                "strata-mix",
                "model.mix",
                "ple.gguf",
                track14=Track14OptInConfig(enable_yarn_leansparse=True, yarn_target_ctx=ctx),
            )
            self.assertEqual(plan.env["STRATA_MIX_YARN_TARGET_CTX"], str(ctx))

        with self.assertRaises(ValueError):
            build_mix_serve_plan(
                "strata-mix",
                "model.mix",
                "ple.gguf",
                track14=Track14OptInConfig(enable_lossless_sampler=True, sampler_preset="bogus"),
            )
        with self.assertRaises(ValueError):
            build_mix_serve_plan(
                "strata-mix",
                "model.mix",
                "ple.gguf",
                track14=Track14OptInConfig(enable_yarn_leansparse=True, yarn_target_ctx=131072),
            )
        with self.assertRaises(RuntimeError):
            _run_node_bridge(
                'b.buildDesktopMixRuntimeConfig({ track14: { enableYarnLeansparse: true, yarnTargetCtx: 131072 } })'
            )

    def test_desktop_ui_prefs_persist_track14_opt_in_roundtrip(self) -> None:
        res = _run_node_bridge(
            """(() => {
                const mem = new Map();
                const storage = {
                    getItem: (k) => mem.has(k) ? mem.get(k) : null,
                    setItem: (k, v) => mem.set(k, v),
                };
                b.saveDesktopMixUiPrefs({
                    presetId: "longctx",
                    kvFormat: "k8v4",
                    track14: { enableYarnLeansparse: true, yarnTargetCtx: 1048576 },
                }, storage);
                return b.loadDesktopMixUiPrefs(storage);
            })()"""
        )
        self.assertTrue(res["track14"]["enableYarnLeansparse"])
        self.assertEqual(res["track14"]["yarnTargetCtx"], 1048576)
        self.assertFalse(res["track14"]["enableLosslessSampler"])


if __name__ == "__main__":
    unittest.main()
