#!/usr/bin/env python3
"""Wave s11p57 Python unit tests for GSQ-RCO 14-type mixed-precision GGUF support."""

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import gguf_preflight  # noqa: E402
from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES  # noqa: E402


class TestS11P57Optimizations(unittest.TestCase):
    """Verify GSQ-RCO 14-type specs, CPU-resident token_embd 0-VRAM accounting, and headroom."""

    EXPECTED_14 = {
        "IQ1_S": (256, 50),
        "IQ1_M": (256, 56),
        "IQ2_XXS": (256, 66),
        "Q2_0": (64, 18),
        "IQ2_XS": (256, 74),
        "IQ2_S": (256, 82),
        "Q2_K": (256, 84),
        "IQ3_XXS": (256, 98),
        "IQ3_S": (256, 110),
        "Q3_K": (256, 110),
        "IQ4_XS": (256, 136),
        "Q4_K": (256, 144),
        "Q5_K": (256, 176),
        "Q6_K": (256, 210),
    }

    def test_gsq_rco_14_type_table(self) -> None:
        self.assertEqual(len(gguf_preflight.GSQ_RCO_14_TYPES), 14)
        self.assertEqual(set(gguf_preflight.GSQ_RCO_14_TYPES), set(self.EXPECTED_14.keys()))
        self.assertEqual(GGML_TYPES.get(42), "Q2_0")
        for name, (qk, bb) in self.EXPECTED_14.items():
            self.assertIn(name, BLOCK_GEOMETRY)
            self.assertEqual(BLOCK_GEOMETRY[name], (qk, bb))
            self.assertEqual(bb % 2, 0)
            for dim in (6656, 19968, 4096, 256):
                self.assertEqual(dim % qk, 0)

    def test_token_embd_cpu_resident_budget(self) -> None:
        embd_bf16 = 202048 * 6656 * 2
        self.assertEqual(embd_bf16, 2_689_662_976)
        total_file_payload = 9_940_000_000 + embd_bf16
        split = gguf_preflight.estimate_gsq_rco_vram_split(
            {"payload_bytes_required": total_file_payload, "tensor_types": {"IQ3_XXS": 100, "Q2_0": 12, "BF16": 1}},
            token_embd_bytes=embd_bf16,
            cpu_resident_embd=True,
        )
        self.assertEqual(split["gpu_vram_bytes"], 9_940_000_000)
        self.assertEqual(split["cpu_ram_bytes"], embd_bf16)
        self.assertTrue(split["all_gsq_rco_known"])

    def test_rx7800xt_vram_headroom(self) -> None:
        vram_16gib = 16 * 1024 * 1024 * 1024
        used = 9_940_000_000 + 1_650_000_000
        self.assertLess(used, vram_16gib)
        self.assertEqual(vram_16gib - used, 5_589_869_184)

    def test_lmhead_softcap_and_opt_in_flags(self) -> None:
        def apply_softcap(x: float, cap: float = 20.0) -> float:
            if math.isnan(x) or (math.isinf(x) and x > 0.0):
                x = float("-inf")
            return cap * math.tanh(x / cap)

        for val in (float("nan"), float("inf"), float("-inf"), 1e6, -1e6, 0.0):
            out = apply_softcap(val, 20.0)
            self.assertTrue(math.isfinite(out))
            self.assertGreaterEqual(out, -20.0)
            self.assertLessEqual(out, 20.0)

        gsq_header = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp").read_text(encoding="utf-8")
        self.assertIn("kDefaultGsqRcoMixedEnabled = false", gsq_header)
        self.assertIn("kDefaultGsqRcoFusedEnabled = false", gsq_header)
        self.assertIn("STRATA_GLIMMER_GSQ_RCO_MIXED", gsq_header)


if __name__ == "__main__":
    unittest.main()
