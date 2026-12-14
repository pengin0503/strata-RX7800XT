"""Cross-language parity tests between Python mix_serve_adapter and Desktop JS bridge."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "terminal" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from mix_serve_adapter import (  # noqa: E402
    KV_MIB_PER_1K,
    OS_VRAM_CAPS_MIB,
    compute_safe_prefill_chunk,
)

JS_BRIDGE = REPO_ROOT / "app" / "host" / "src" / "lib" / "mixServeDesktopBridge.mjs"
JS_TEST = REPO_ROOT / "app" / "host" / "tests" / "mix-serve-desktop-bridge.test.mjs"
TSX_RING = REPO_ROOT / "app" / "host" / "src" / "components" / "rx7800xt" / "Rx7800XtContextRing.tsx"
TSX_BAR = REPO_ROOT / "app" / "host" / "src" / "components" / "rx7800xt" / "Rx7800XtMixDesktopBar.tsx"
TSX_THINK = REPO_ROOT / "app" / "host" / "src" / "components" / "rx7800xt" / "Rx7800XtThinkingPanel.tsx"
TSX_NATIVE_MODELS = REPO_ROOT / "app" / "host" / "src" / "components" / "NativeModels.tsx"
TSX_CHAT_PICKER = REPO_ROOT / "app" / "host" / "src" / "components" / "ChatModelPicker.tsx"
TSX_REASONING = REPO_ROOT / "app" / "host" / "src" / "components" / "ReasoningBlock.tsx"
TS_STORE = REPO_ROOT / "app" / "host" / "src" / "lib" / "store.ts"


class MixServeDesktopParityTests(unittest.TestCase):
    def test_desktop_files_exist_and_keep_invariants(self) -> None:
        self.assertTrue(JS_BRIDGE.is_file())
        self.assertTrue(JS_TEST.is_file())
        self.assertTrue(TSX_RING.is_file())
        self.assertTrue(TSX_BAR.is_file())
        self.assertTrue(TSX_THINK.is_file())

        bridge_src = JS_BRIDGE.read_text(encoding="utf-8")
        for cap in OS_VRAM_CAPS_MIB.values():
            self.assertIn(str(cap), bridge_src)
        for rate in KV_MIB_PER_1K.values():
            self.assertIn(str(rate), bridge_src)
        self.assertIn("12.437", bridge_src)
        self.assertIn('STRATA_KV_FP8: "0"', bridge_src)
        self.assertNotRegex(bridge_src, r"""STRATA_KV_FP8\s*:\s*["']?1["']?""")
        self.assertIn('unsetEnv: ["STRATA_DRIVE_TEMP"]', bridge_src)
        self.assertNotRegex(bridge_src, r"""STRATA_DRIVE_TEMP\s*:\s*["'][^"']+["']""")
        self.assertIn("saveLastLoadedModel", bridge_src)
        self.assertIn("loadDesktopMixUiPrefs", bridge_src)

        ring_src = TSX_RING.read_text(encoding="utf-8")
        self.assertIn("Rx7800XtMixBarToggleButton", ring_src)
        self.assertIn("Rx7800XtMixDesktopBar", ring_src)
        self.assertIn("strata:rx7800xt-reload-model", ring_src)

        bar_src = TSX_BAR.read_text(encoding="utf-8")
        self.assertIn("Rx7800XtMixBarToggleButton", bar_src)
        self.assertIn('type="range"', bar_src)
        self.assertIn("常時表示", bar_src)

        think_src = TSX_THINK.read_text(encoding="utf-8")
        self.assertIn("Rx7800XtThinkingPanel", think_src)
        self.assertIn("次の回答の思考上限を延長", think_src)
        self.assertIn("onClick={() => onExtendThinking(nextBudget)}", think_src)

        self.assertTrue(TSX_NATIVE_MODELS.is_file())
        native_models_src = TSX_NATIVE_MODELS.read_text(encoding="utf-8")
        self.assertIn("saveLastLoadedModel", native_models_src)
        self.assertIn("saveLastLoadedModel({", native_models_src)

        self.assertTrue(TSX_CHAT_PICKER.is_file())
        chat_picker_src = TSX_CHAT_PICKER.read_text(encoding="utf-8")
        self.assertIn("saveLastLoadedModel(model)", chat_picker_src)

        self.assertTrue(TSX_REASONING.is_file())
        reasoning_src = TSX_REASONING.read_text(encoding="utf-8")
        self.assertIn("<Rx7800XtThinkingPanel", reasoning_src)
        self.assertIn("extendActiveSessionThinkingBudget", reasoning_src)
        self.assertIn("prefillTokS={", reasoning_src)
        self.assertIn("decodeTokS={", reasoning_src)

        self.assertTrue(TS_STORE.is_file())
        store_src = TS_STORE.read_text(encoding="utf-8")
        self.assertIn("strata:rx7800xt-mix-config", store_src)
        self.assertIn("strata:rx7800xt-reload-model", store_src)
        self.assertIn("nativeAction('operations'", store_src)
        self.assertIn("loadVariant(", store_src)

    def test_python_and_js_256k_budget_agree(self) -> None:
        py_display_192k = compute_safe_prefill_chunk(
            n_ctx=196608,
            kv_format="k8v4",
            os_profile="linux-display",
            requested_chunk=2048,
        )
        self.assertTrue(py_display_192k.fits_with_margin)
        self.assertLessEqual(py_display_192k.estimated_peak_mib, 15360.0 - 512.0)

        py_headless_256k = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="linux-headless",
            requested_chunk=2048,
        )
        self.assertTrue(py_headless_256k.fits_with_margin)
        self.assertLessEqual(py_headless_256k.estimated_peak_mib, 15872.0 - 512.0)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on this host")

        res = subprocess.run(
            [node, "--test", str(JS_TEST)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)


    def test_track9_lora_composition_and_routing_parity(self) -> None:
        bridge_src = JS_BRIDGE.read_text(encoding="utf-8")
        dts_src = (REPO_ROOT / "app" / "host" / "src" / "lib" / "mixServeDesktopBridge.d.mts").read_text(encoding="utf-8")
        merge_cli_src = (REPO_ROOT / "scripts" / "mix_lora_merge.py").read_text(encoding="utf-8")

        for symbol in (
            "DESKTOP_LORA_TASK_ROUTES",
            "DESKTOP_LORA_MERGE_METHODS",
            "DESKTOP_LORA_OUT_DTYPES",
            "computeDesktopLoraSynergyScore",
            "buildLoraRouteApiRequest",
            "buildLoraMergeCliCommand",
            "loraAutoRoute",
            "loraMergeMethod",
        ):
            self.assertIn(symbol, bridge_src, f"Missing {symbol} in mixServeDesktopBridge.mjs")
            self.assertIn(symbol, dts_src, f"Missing {symbol} in mixServeDesktopBridge.d.mts")

        # Merge CLI methods and out-dtypes must stay in lockstep with scripts/mix_lora_merge.py
        for method in ("additive", "ties", "dare", "orthogonal"):
            self.assertIn(f'"{method}"', merge_cli_src)
            self.assertIn(f'"{method}"', bridge_src)
        for dtype in ("f16", "q8_0"):
            self.assertIn(f'"{dtype}"', merge_cli_src)
            self.assertIn(f'"{dtype}"', bridge_src)

        # If TASK_LORA_ROUTE_PROFILES is defined in mix_serve_adapter.py, assert route key parity
        import mix_serve_adapter  # noqa: E402
        py_routes = getattr(mix_serve_adapter, "TASK_LORA_ROUTE_PROFILES", None)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on this host")

        probe = (
            "import * as b from './app/host/src/lib/mixServeDesktopBridge.mjs';\n"
            "const prefs = b.loadDesktopMixUiPrefs({ getItem: () => null, setItem: () => {} });\n"
            "const cmd = b.buildLoraMergeCliCommand([\n"
            "  { path: 'a.gguf', scale: 1.0, enabled: true },\n"
            "  { path: 'b.gguf', scale: 0.75, enabled: true },\n"
            "], { method: 'orthogonal', outPath: 'out.gguf', outDtype: 'q8_0', svdEnergy: 0.99 });\n"
            "const route = b.buildLoraRouteApiRequest('coding', false);\n"
            "const syn = b.computeDesktopLoraSynergyScore(b.DESKTOP_LORA_STACK_PRESETS.ja_fix_plus_omp_v3.entries, 'ubuntu_2404_display');\n"
            "const routeScales = Object.fromEntries(Object.entries(b.DESKTOP_LORA_TASK_ROUTES).map(([k, v]) => [k, v.scales]));\n"
            "console.log(JSON.stringify({\n"
            "  routeKeys: Object.keys(b.DESKTOP_LORA_TASK_ROUTES),\n"
            "  routeScales,\n"
            "  prefs,\n"
            "  cmd,\n"
            "  route,\n"
            "  syn,\n"
            "}));\n"
        )
        res = subprocess.run(
            [node, "--input-type=module", "-e", probe],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        data = json.loads(res.stdout)

        self.assertFalse(data["prefs"]["loraAutoRoute"])
        self.assertEqual(data["prefs"]["loraMergeMethod"], "orthogonal")
        self.assertEqual(data["route"]["path"], "/v1/loras/route")
        self.assertEqual(data["route"]["body"]["task_intent"], "coding")
        self.assertIn("--method", data["cmd"]["argv"])
        self.assertIn("orthogonal", data["cmd"]["argv"])
        self.assertIn("--out-dtype", data["cmd"]["argv"])
        self.assertIn("q8_0", data["cmd"]["argv"])
        self.assertIn("--svd-energy", data["cmd"]["argv"])
        self.assertEqual(data["syn"]["activeCount"], 2)
        self.assertTrue(data["syn"]["fitsVram"])

        if isinstance(py_routes, dict):
            self.assertEqual(set(data["routeKeys"]), set(py_routes.keys()))
            for key, py_scales in py_routes.items():
                self.assertEqual(data["routeScales"][key], py_scales, f"Scale mismatch for route {key}")

        py_syn_fn = getattr(mix_serve_adapter, "compute_lora_synergy_metrics", None)
        if callable(py_syn_fn):
            py_syn = py_syn_fn(
                mix_serve_adapter.LORA_ALPHA_STACK_PRESETS["ja_fix_plus_omp_v3"]["loras"],
                os_profile="ubuntu_2404_display",
            )
            self.assertEqual(data["syn"]["activeCount"], py_syn["active_adapters"])
            self.assertEqual(data["syn"]["loraVramMib"], py_syn["vram_mib"])
            self.assertEqual(data["syn"]["q8_0VramMib"], py_syn["q8_0_vram_mib"])
            self.assertEqual(data["syn"]["fusedKernelGain"], py_syn["fused_kernel_gain"])
            self.assertEqual(data["syn"]["multiplicativeSynergyIndex"], py_syn["multiplicative_synergy_index"])
            self.assertEqual(data["syn"]["vramHeadroomMib"], py_syn["vram_headroom_mib"])
            self.assertEqual(data["syn"]["fitsVram"], py_syn["fits_with_margin"])

if __name__ == "__main__":
    unittest.main()
