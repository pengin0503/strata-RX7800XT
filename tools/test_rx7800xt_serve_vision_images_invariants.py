# SPDX-FileCopyrightText: 2026 MistVVK and the Strata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact fast (<0.1s) invariant test for serve vision_dynamic_policy, image_source, and images."""

from __future__ import annotations

import base64
import io
import re
import struct
import sys
import unittest
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TERMINAL_DIR = REPO_ROOT / "terminal"
for p in (str(REPO_ROOT), str(TERMINAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import image_source as img_src  # noqa: E402
from serve import images as img_gen  # noqa: E402
from terminal.serve import vision_dynamic_policy as vdp  # noqa: E402


def _make_rgba_png(w: int, h: int, pixels: bytes, text_chunk: bytes = b"parameters\x00steps: 8") -> bytes:
    raw = b"".join(b"\x00" + pixels[y * w * 4:(y + 1) * w * 4] for y in range(h))
    return b"".join((
        img_gen.PNG_SIG,
        img_gen._png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)),
        img_gen._png_chunk(b"tEXt", text_chunk),
        img_gen._png_chunk(b"IDAT", zlib.compress(raw, 6)),
        img_gen._png_chunk(b"IEND", b""),
    ))


class TestVisionDynamicPolicyInvariants(unittest.TestCase):
    def test_hoisted_constants_and_opt_in_default_off(self) -> None:
        self.assertIsInstance(vdp._CONFIG_VISION_MODES, frozenset)
        self.assertIsInstance(vdp._EMPTY_PROTECT, frozenset)
        self.assertIsInstance(vdp._BAD_WIRE_CHARS_RE, re.Pattern)
        self.assertFalse(vdp.DEFAULT_VISION_DYNAMIC_ENABLED)
        self.assertFalse(vdp.is_vision_dynamic_enabled({"vision": {"mode": "dynamic"}}))
        self.assertTrue(vdp.is_vision_dynamic_enabled({"vision": {"mode": "dynamic"}}, opt_in=True))
        self.assertTrue(vdp.is_vision_dynamic_enabled({}, cli_vision="dynamic"))

    def test_env_invariants_and_vram_loan_margin(self) -> None:
        env, unset = vdp.build_rx7800xt_vision_env(
            "ubuntu_2404_display",
            base_env={"STRATA_DRIVE_TEMP": "/tmp/bad", "STRATA_HC_Q8": "1", "STRATA_KV_FP8": "1"},
            dynamic_enabled=True,
        )
        self.assertEqual(env["STRATA_HC_Q8"], "0")
        self.assertEqual(env["STRATA_KV_FP8"], "0")
        self.assertEqual(env["STRATA_VISION_DYNAMIC"], "1")
        self.assertEqual(env["STRATA_VISION_VRAM_MARGIN_MIB"], "512")
        self.assertNotIn("STRATA_DRIVE_TEMP", env)
        self.assertIn("STRATA_DRIVE_TEMP", unset)

        ok = vdp.evaluate_vram_loan(
            os_profile="ubuntu_2404_headless",
            resident_vram_mib=14000.0,
            requested_loan_mib=1060.0,
            borrowable_tail_mib=500.0,
        )
        self.assertTrue(ok.can_loan)
        self.assertEqual(ok.usable_ceiling_mib, 15360)

        denied = vdp.evaluate_vram_loan(
            os_profile="windows_11_wddm",
            resident_vram_mib=14200.0,
            requested_loan_mib=1060.0,
            borrowable_tail_mib=200.0,
        )
        self.assertFalse(denied.can_loan)
        self.assertIn("no_room", denied.reason)

    def test_svm1_manifest_validation(self) -> None:
        self.assertEqual(vdp.format_svm1_manifest(["1-1", "1-2"]), b"SVM1\n1-1\n1-2\n")
        for bad in ("", "1 2", "1\n2", "1\r2", "1\x002"):
            with self.assertRaises(ValueError):
                vdp.format_svm1_manifest([bad])


class TestImageSourceInvariants(unittest.TestCase):
    def test_hoisted_constants_and_flags(self) -> None:
        self.assertIsInstance(img_src._NT_RESERVED, frozenset)
        self.assertIsInstance(img_src._LOOPBACK_HOST_NAMES, frozenset)
        self.assertIsInstance(img_src._WIN_SKIP_PARTS, frozenset)
        self.assertEqual(img_src._open_flags(), img_src._OPEN_FLAGS)
        self.assertIsInstance(img_src._DEFAULT_SOURCES, img_src.ImageSources)

    def test_remote_reason_and_address_checks(self) -> None:
        self.assertEqual(img_src.remote_reason(("127.0.0.1", 1234), {"Host": "localhost:8095"}), "")
        self.assertEqual(
            img_src.remote_reason(("127.0.0.1", 1234), {"Host": "localhost:8095", "X-Forwarded-For": "1.2.3.4"}),
            "forwarded",
        )
        self.assertEqual(img_src.remote_reason(("10.0.0.2", 1234), {"Host": "localhost:8095"}), "peer")
        self.assertTrue(img_src.is_public_address("8.8.8.8"))
        self.assertFalse(img_src.is_public_address("192.168.1.1"))
        self.assertTrue(img_src.windows_path_refused(r"C:\tmp\CON.png"))
        self.assertFalse(img_src.windows_path_refused(r"C:\tmp\ok.png"))

    def test_data_url_and_streaming_response(self) -> None:
        payload = b"hello-png"
        url = "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
        self.assertEqual(img_src.load_image(url), payload)
        self.assertEqual(img_src._read_response(io.BytesIO(b"abcdef"), 6), b"abcdef")
        with self.assertRaises(OverflowError):
            img_src._read_response(io.BytesIO(b"abcdefg"), 6)


class TestImagesInvariants(unittest.TestCase):
    def test_hoisted_tables_and_structs(self) -> None:
        self.assertIsInstance(img_gen._RESPONSE_FORMATS, frozenset)
        self.assertIsInstance(img_gen._RELOAD_MODES, frozenset)
        self.assertIsInstance(img_gen._ALPHA_COLOR_TYPES, frozenset)
        self.assertIsInstance(img_gen._U32_BE, struct.Struct)
        self.assertIsInstance(img_gen._IHDR_STRUCT, struct.Struct)
        self.assertEqual(img_gen._BACKEND_GPU_ENV_VAR["hip"], "HIP_VISIBLE_DEVICES")

    def test_parse_request_log_figures_and_env(self) -> None:
        job = img_gen.parse_request({"prompt": "a red cube", "size": "512x768", "seed": 42}, {})
        self.assertEqual((job["width"], job["height"], job["steps"], job["seed"]), (512, 768, 8, 42))
        figs = img_gen.log_figures(
            "get_learned_condition completed, taking 250ms\n"
            "sampling completed, taking 1.25s\n"
            "decode_first_stage completed, taking 0.40s\n"
        )
        self.assertEqual(figs, {"text_encode_ms": 250.0, "sampling_s": 1.25, "vae_decode_s": 0.4})
        env = img_gen.image_env({"backend": "hip", "gpu": [0]}, base={"PATH": "/usr/bin"})
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "0")
        self.assertEqual(img_gen.need_mib({"need_mib": 12345}, 1024, 1024), 12345)

    def test_flatten_png_bit_exact_and_preserves_text(self) -> None:
        # 3 pixels: (0,0,0,0)->(255,255,255), (10,20,30,255)->(10,20,30), (0,100,200,128)->(127,177,227)
        px = bytes([0, 0, 0, 0, 10, 20, 30, 255, 0, 100, 200, 128])
        src = _make_rgba_png(3, 1, px)
        self.assertTrue(img_gen.png_has_alpha(src))
        out = img_gen.flatten_png(src)
        self.assertFalse(img_gen.png_has_alpha(out))
        chunks = img_gen._png_chunks(out)
        self.assertTrue(any(t == b"tEXt" and b"steps: 8" in c for t, c in chunks))
        raw = zlib.decompress(b"".join(c[8:-4] for t, c in chunks if t == b"IDAT"))
        self.assertEqual(raw, bytes([0, 255, 255, 255, 10, 20, 30, 127, 177, 227]))


if __name__ == "__main__":
    unittest.main()
