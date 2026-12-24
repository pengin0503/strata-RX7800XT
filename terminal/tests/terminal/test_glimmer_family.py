"""Unit tests for Meta Muse-Glimmer 1.5 official catalog and RX 7800 XT fit planner (ported from v0.2.38)."""

from __future__ import annotations

import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import glimmer_family as fam  # noqa: E402
from strata_control import glimmer_fit as fit  # noqa: E402


def test_official_glimmer_catalog_and_hashes():
    assert fam.GSQ_REPO == "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
    assert fam.GSQ_REVISION == "50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1"
    assert fam.UNSLOTH_REPO == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    assert fam.COMPANION_REPO == "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    assert fam.GSQ_BUILDS == ("GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
    assert fam.DFLASH_FILE == "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
    assert fam.MMPROJ_FILE == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
    assert fam.BUILDS[:4] == fam.GSQ_BUILDS
    assert fam.resolve_build("3.0") == "GSQ-RCO-IQ3_XXS"
    assert fam.resolve_build("3.25") == "GSQ-RCO-IQ3_S"
    assert fam.resolve_build("UD-Q4_K_M") == "UD-Q4_K_XL"
    assert fam.released() is True


def test_linux_hip_shipped_for_rx7800xt():
    assert fam.SHIPPED_BACKENDS["linux-x86_64"]["hip"] is True
    assert fam.backend_shipped("hip", platform="linux-x86_64") is True


def test_rx7800xt_16gb_32gb_fit_plan():
    # Single RX 7800 XT (16 GiB VRAM, 32 GiB RAM): DFlash-2 auto-enabled, Vision defaults to CPU (0 VRAM).
    p = fit.plan(vram_gb=16.0, ram_gb=32.0, is_uma=False)
    assert p.build in fam.GSQ_BUILDS
    assert p.vision_mode == "cpu"
    assert p.use_dflash is True


class Port0241GlimmerTests(unittest.TestCase):
    def test_encode_path_handles_spaces_and_percent_signs(self):
        from urllib.parse import unquote
        from serve import glimmer_kind, muse_kind
        samples = [
            ("/tmp/my dir/100%20done.png", "/tmp/my%20dir/100%2520done.png"),
            ("/tmp/space name/img 1.png", "/tmp/space%20name/img%201.png"),
            ("/tmp/plain.png", "/tmp/plain.png"),
        ]
        for raw, expected in samples:
            self.assertEqual(muse_kind.encode_path(raw), expected)
            self.assertEqual(glimmer_kind.encode_path(raw), expected)
            self.assertNotIn(" ", glimmer_kind.encode_path(raw))
            self.assertEqual(unquote(glimmer_kind.encode_path(raw)), raw)

    def test_kujirachan_chips_abliterated_catalog_and_fit(self):
        from strata_control import glimmer_family as fam, glimmer_fit
        self.assertEqual(fam.KUJIRACHAN_GSQ_REPO, "Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF")
        self.assertEqual(fam.KUJIRACHAN_UNSLOTH_REPO, "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF")
        self.assertIn("GSQ-RCO-CHiPS-IQ2_XS", fam.BUILDS)
        self.assertEqual(fam.resolve_build("GSQ-RCO-CHiPS-Abliterated-IQ2_XS"), "GSQ-RCO-CHiPS-IQ2_XS")
        self.assertEqual(fam.build_repo("GSQ-RCO-CHiPS-IQ2_XS")[0], fam.KUJIRACHAN_GSQ_REPO)
        plan = glimmer_fit.plan(12, 32, build="GSQ-RCO-CHiPS-IQ2_XS")
        self.assertTrue(plan.use_dflash)
