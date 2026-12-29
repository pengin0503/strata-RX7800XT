#!/usr/bin/env python3
"""Direct unit tests for tools/strata_gemma4_profile.py (Gemma 4/5 RX 7800 XT KV planner).

Pins the exact SWA/Global KV cache arithmetic, mandatory dKLD=0 softcap contract,
resident-vs-split VRAM boundary, launch-command flags, and channel parser boundaries.
"""
from __future__ import annotations

import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import strata_gemma4_profile as gp  # noqa: E402

GIB = 1024.0 ** 3


def expected_kv_gib(
    n_global: int,
    n_swa: int,
    n_kv_shared: int,
    swa_window: int,
    local_kv_heads: int,
    local_head_dim: int,
    global_kv_heads: int,
    global_head_dim: int,
    global_k_eq_v: bool,
    ctx_tokens: int,
    bpe: float,
) -> dict[str, float]:
    """Independent reference calculation of global + active-SWA KV bytes."""
    global_bytes = (
        n_global * ctx_tokens * global_kv_heads * global_head_dim
        * (1 if global_k_eq_v else 2) * bpe
    )
    swa_bytes = (
        max(0, n_swa - n_kv_shared) * min(ctx_tokens, swa_window)
        * local_kv_heads * local_head_dim * 2 * bpe
    )
    return {
        "global_kv_gib": round(global_bytes / GIB, 4),
        "swa_kv_gib": round(swa_bytes / GIB, 4),
        "total_kv_gib": round((global_bytes + swa_bytes) / GIB, 4),
    }


class SoftcapTests(unittest.TestCase):
    def test_softcap_saturates_and_preserves_sign(self) -> None:
        out = gp.apply_final_logit_softcap([0.0, 1.0, 30.0, 300.0, -300.0], 30.0)
        self.assertEqual(len(out), 5)
        self.assertAlmostEqual(out[0], 0.0, places=9)
        self.assertAlmostEqual(out[1], 30.0 * math.tanh(1.0 / 30.0), places=9)
        self.assertAlmostEqual(out[2], 30.0 * math.tanh(1.0), places=9)
        self.assertAlmostEqual(out[3], 30.0, places=6)
        self.assertAlmostEqual(out[4], -30.0, places=6)
        self.assertTrue(all(-30.0 <= v <= 30.0 for v in out))

    def test_softcap_custom_cap(self) -> None:
        out = gp.apply_final_logit_softcap([100.0, -100.0], 10.0)
        self.assertAlmostEqual(out[0], 10.0, places=6)
        self.assertAlmostEqual(out[1], -10.0, places=6)

    def test_invalid_cap_returns_unchanged_copy(self) -> None:
        src = [1.0, -2.0, 300.0]
        for bad_cap in (0.0, -30.0, float("nan"), float("inf"), float("-inf"), True, False, "30", None):
            with self.subTest(cap=bad_cap):
                out = gp.apply_final_logit_softcap(src, bad_cap)
                self.assertEqual(out, src)
                self.assertIsNot(out, src)


class KvCacheTests(unittest.TestCase):
    def test_all_four_formats_exact_expectation(self) -> None:
        # 26b-a4b: 5 global layers (2 KV heads, head_dim 512, K=V) + 25 SWA layers
        # (window 1024, 8 heads, head_dim 256, K and V) at 131072 tokens.
        p = gp.GEMMA4_PROFILES["26b-a4b"]
        expected_bpe = {
            "fp16": 2.0, "q8_0": 1.0625, "k8v4": 0.8125, "q4_0": 0.5625,
        }
        for fmt, bpe in expected_bpe.items():
            with self.subTest(fmt=fmt):
                want = expected_kv_gib(5, 25, 0, 1024, 8, 256, 2, 512, True, 131072, bpe)
                self.assertEqual(gp.compute_gemma4_kv_gib(p, 131072, fmt), want)
        self.assertEqual(gp.compute_gemma4_kv_gib(p, 131072, "fp16")["total_kv_gib"], 1.4453)
        self.assertEqual(gp.compute_gemma4_kv_gib(p, 131072, "q8_0")["total_kv_gib"], 0.7678)

    def test_swa_window_clamp_below_and_above(self) -> None:
        p = gp.GEMMA4_PROFILES["26b-a4b"]
        # At 512 tokens SWA is proportional to 512, not to 1024.
        short = gp.compute_gemma4_kv_gib(p, 512, "q8_0")
        self.assertEqual(short, expected_kv_gib(5, 25, 0, 1024, 8, 256, 2, 512, True, 512, 1.0625))
        # At 131072 tokens SWA stops growing at the 1024-token window.
        self.assertEqual(short["swa_kv_gib"], 0.0519)
        self.assertEqual(gp.compute_gemma4_kv_gib(p, 131072, "q8_0")["swa_kv_gib"], 0.1038)

    def test_e4b_shared_kv_and_asymmetric_global_kv(self) -> None:
        # e4b: 18 of 35 SWA layers share KV (only 17 active), SWA window 512,
        # global K != V (g_kv_factor = 2).
        p = gp.GEMMA4_PROFILES["e4b"]
        want = expected_kv_gib(7, 35, 18, 512, 4, 256, 2, 512, False, 131072, 1.0625)
        self.assertEqual(gp.compute_gemma4_kv_gib(p, 131072, "q8_0"), want)
        self.assertEqual(want, {"global_kv_gib": 1.8594, "swa_kv_gib": 0.0176, "total_kv_gib": 1.877})
        # Ignoring n_kv_shared would give 35/17 = 2.0588x the SWA bytes.
        self.assertNotEqual(gp.compute_gemma4_kv_gib(p, 131072, "q8_0")["swa_kv_gib"], 0.0362)

    def test_zero_context_and_rejected_contexts(self) -> None:
        p = gp.GEMMA4_PROFILES["12b-unified"]
        self.assertEqual(gp.compute_gemma4_kv_gib(p, 0, "q8_0"),
                         {"global_kv_gib": 0.0, "swa_kv_gib": 0.0, "total_kv_gib": 0.0})
        for bad in (-1, True, False, 131072.0, "131072", None):
            with self.subTest(ctx=bad):
                with self.assertRaises(ValueError):
                    gp.compute_gemma4_kv_gib(p, bad, "q8_0")
        with self.assertRaises(KeyError):
            gp.compute_gemma4_kv_gib(p, 1024, "iq2")


class PlanTests(unittest.TestCase):
    def test_profile_invariants(self) -> None:
        self.assertEqual(set(gp.GEMMA4_PROFILES), {"26b-a4b", "12b-unified", "31b-dense", "e4b"})
        for key, p in gp.GEMMA4_PROFILES.items():
            with self.subTest(key=key):
                self.assertEqual(p.n_global + p.n_swa, p.n_layers)
                self.assertEqual(p.softcap, 30.0)
                self.assertEqual(p.global_head_dim, 512)
        self.assertTrue(gp.GEMMA4_PROFILES["26b-a4b"].is_moe)
        self.assertTrue(gp.GEMMA4_PROFILES["e4b"].has_ple)
        self.assertEqual(gp.GEMMA4_PROFILES["e4b"].ple_params_b, 2.82)

    def test_moe_resident_vs_hybrid_split(self) -> None:
        r4 = gp.plan_gemma4_rx7800xt("26b-a4b", "q4", 131072, "q8_0")
        r8 = gp.plan_gemma4_rx7800xt("26b-a4b", "q8", 131072, "q8_0")
        for r in (r4, r8):
            self.assertEqual(r["mode"], "MOE_HYBRID_ZERO_SSD")
            self.assertEqual(r["vram_used_gib"], gp.PARTIAL_PIN_GIB)
            self.assertTrue(r["zero_ssd_ok"])
            self.assertEqual(r["final_logit_softcapping"], 30.0)
            self.assertIn("--cpu-moe", r["recommended_launch"])
            self.assertNotIn("-ngl 99", r["recommended_launch"])
        # q8 weights are 24.96 vs q4 15.09 -> 9.87 GiB more host RAM, same pinned VRAM.
        self.assertAlmostEqual(r8["ram_used_gib"] - r4["ram_used_gib"], 24.96 - 15.09, places=2)
        self.assertAlmostEqual(r4["ram_used_gib"], 17.1378 - 14.42, places=3)
        self.assertAlmostEqual(r8["ram_used_gib"], 27.0078 - 14.42, places=3)

    def test_dense_all_resident_and_dense_layer_split(self) -> None:
        r12 = gp.plan_gemma4_rx7800xt("12b-unified", "q4", 262144, "q8_0")
        self.assertEqual(r12["mode"], "100%_VRAM_ALL_RESIDENT")
        self.assertEqual(r12["vram_used_gib"], 9.598)
        self.assertEqual(r12["ram_used_gib"], 0.0)
        self.assertTrue(r12["zero_ssd_ok"])
        self.assertIn("-ngl 99", r12["recommended_launch"])
        self.assertNotIn("--cpu-moe", r12["recommended_launch"])

        r31 = gp.plan_gemma4_rx7800xt("31b-dense", "q4", 131072, "q8_0")
        self.assertEqual(r31["mode"], "DENSE_LAYER_SPLIT_SLOW")
        self.assertEqual(r31["vram_used_gib"], gp.PARTIAL_PIN_GIB)
        self.assertAlmostEqual(r31["ram_used_gib"], 17.88 + 3.0713 + 0.50 + 0.85 - 14.42, places=3)
        self.assertNotIn("--cpu-moe", r31["recommended_launch"])

        re4 = gp.plan_gemma4_rx7800xt("e4b", "q4", 131072, "q8_0")
        self.assertEqual(re4["mode"], "100%_VRAM_ALL_RESIDENT")
        self.assertAlmostEqual(re4["vram_used_gib"], 2.60 + 1.877 + 0.15 + 0.85, places=3)
        self.assertEqual(re4["ram_used_gib"], 1.806)

    def test_exact_vram_cap_boundary(self) -> None:
        # A synthetic profile whose total GPU need lands exactly on SAFE_HIP_CAP_GIB.
        base = gp.GEMMA4_PROFILES["12b-unified"]
        ctx, kv_fmt = 0, "q8_0"
        kv = gp.compute_gemma4_kv_gib(base, ctx, kv_fmt)["total_kv_gib"]
        exact_weights = gp.SAFE_HIP_CAP_GIB - kv - base.mtp_gib - 0.85
        at_cap = replace(base, q4_weights_gib=exact_weights)
        # Patch the profile table so plan_gemma4_rx7800xt reads the exact-cap profile.
        orig = gp.GEMMA4_PROFILES["12b-unified"]
        try:
            gp.GEMMA4_PROFILES["12b-unified"] = at_cap
            r_equal = gp.plan_gemma4_rx7800xt("12b-unified", "q4", ctx, kv_fmt)
            self.assertEqual(r_equal["mode"], "100%_VRAM_ALL_RESIDENT")
            self.assertEqual(r_equal["vram_used_gib"], gp.SAFE_HIP_CAP_GIB)
            self.assertEqual(r_equal["ram_used_gib"], 0.0)

            gp.GEMMA4_PROFILES["12b-unified"] = replace(base, q4_weights_gib=exact_weights + 0.001)
            r_over = gp.plan_gemma4_rx7800xt("12b-unified", "q4", ctx, kv_fmt)
            self.assertEqual(r_over["mode"], "DENSE_LAYER_SPLIT_SLOW")
            self.assertEqual(r_over["vram_used_gib"], gp.PARTIAL_PIN_GIB)
            # Crossing the cap by 1 MiB drops pinned VRAM from 15.50 to 14.42 GiB,
            # so host RAM jumps by SAFE_HIP_CAP_GIB - PARTIAL_PIN_GIB = 1.08 GiB.
            self.assertAlmostEqual(
                r_over["ram_used_gib"],
                gp.SAFE_HIP_CAP_GIB - gp.PARTIAL_PIN_GIB + 0.001,
                places=3,
            )
        finally:
            gp.GEMMA4_PROFILES["12b-unified"] = orig

    def test_launch_command_wiring(self) -> None:
        r = gp.plan_gemma4_rx7800xt("e4b", "q8", 65536, "k8v4")
        cmd = r["recommended_launch"]
        self.assertIn("-m gemma-4-e4b-q8.gguf", cmd)
        self.assertIn("-c 65536", cmd)
        self.assertIn("-ctk k8v4 -ctv k8v4", cmd)
        self.assertIn("-fa on --spec-type draft-mtp --spec-draft-n-max 2", cmd)
        self.assertIn("-ngl 99 --no-mmap --port 8081", cmd)
        self.assertEqual(r["quant"], "q8")
        self.assertEqual(r["kv_format"], "k8v4")


class ChannelParserTests(unittest.TestCase):
    def test_thought_and_answer_split(self) -> None:
        self.assertEqual(
            gp.parse_gemma4_channels("prefix<|channel>thought SWA check<channel|>回答です。"),
            ("SWA check", "prefix回答です。"),
        )

    def test_missing_close_tag_returns_plain_text(self) -> None:
        self.assertEqual(gp.parse_gemma4_channels("  <|channel>thought unclosed  "),
                         ("", "<|channel>thought unclosed"))
        self.assertEqual(gp.parse_gemma4_channels("  plain  "), ("", "plain"))

    def test_multiple_close_tags_split_at_first(self) -> None:
        self.assertEqual(gp.parse_gemma4_channels("<|channel>thought one<channel|>two<channel|>three"),
                         ("one", "two<channel|>three"))

    def test_empty_thought(self) -> None:
        self.assertEqual(gp.parse_gemma4_channels("<|channel>thought<channel|>done"), ("", "done"))


if __name__ == "__main__":
    unittest.main()
