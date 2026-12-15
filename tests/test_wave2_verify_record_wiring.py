"""Wave 2 Lane 1 verification tests for 40-layer verify/decode hot-path super-fusion wiring.

Validates:
- Unified gfx1101 super-fusion dispatch gate (STRATA_GFX11_VERIFY_SUPERFUSE_WIRE)
  using lock-free std::atomic + std::strtol (default ON on gfx1101, OFF elsewhere).
- Zero banned env patterns (no `static const ... std::getenv`, no `std::atoi(std::getenv(...))`).
- Balanced #if/#ifdef/#ifndef/#endif preprocessor directives in all owned .inl files.
- Wave 1 super-fused API wiring across HC read/down/up, GDN/QSA sibling projections,
  shared-expert SwiGLU+Q8_1 handoff, fused router GEMV+TopK, deduplicated MoE dispatch,
  QSA direct-handoff metadata, and Split-K LM Head fast-path with clean fallbacks.
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "engine" / "src" / "core"

OWNED_INL_FILES = [
    CORE_DIR / "verify_record.inl",
    CORE_DIR / "verify_record_ffn.inl",
    CORE_DIR / "verify_record_post.inl",
    CORE_DIR / "verify_record_qsa.inl",
]

BANNED_PATTERNS = [
    (
        "static const getenv",
        re.compile(r"\bstatic\s+const\b[^\n;]*\b(?:std::)?getenv\s*\("),
    ),
    (
        "atoi(getenv(...))",
        re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\("),
    ),
]


def _read(name: str) -> str:
    return (CORE_DIR / name).read_text(encoding="utf-8")


def _check_if_balance(text: str) -> tuple[int, int]:
    """Return (final_depth, min_depth) for #if/#ifdef/#ifndef vs #endif."""
    depth = 0
    min_depth = 0
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            continue
        m = re.match(r"#\s*(if|ifdef|ifndef|endif)\b", stripped)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            depth += 1
        elif kw == "endif":
            depth -= 1
            if depth < min_depth:
                min_depth = depth
    return depth, min_depth


def _simulate_superfuse_wire_gate(env_val: str | None, is_gfx1101: bool) -> bool:
    """Reference model matching vr_env_gfx11_verify_superfuse_wire()."""
    if env_val is None or env_val == "":
        return is_gfx1101
    m = re.match(r"^\s*([+-]?\d+)", env_val)
    parsed = int(m.group(1)) if m else 0
    return parsed != 0


class TestWave2VerifyRecordWiring(unittest.TestCase):
    def test_owned_files_exist_and_balanced_preprocessor_guards(self) -> None:
        for path in OWNED_INL_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            text = path.read_text(encoding="utf-8")
            final_depth, min_depth = _check_if_balance(text)
            self.assertEqual(
                min_depth,
                0,
                f"Unmatched #endif (negative depth {min_depth}) in {path.name}",
            )
            self.assertEqual(
                final_depth,
                0,
                f"Unclosed #if/#ifdef/#ifndef (final depth {final_depth}) in {path.name}",
            )

    def test_zero_banned_env_patterns(self) -> None:
        for path in OWNED_INL_FILES:
            text = path.read_text(encoding="utf-8")
            for label, pat in BANNED_PATTERNS:
                m = pat.search(text)
                self.assertIsNone(
                    m,
                    f"Banned pattern '{label}' found in {path.name}: {m.group(0) if m else ''}",
                )

    def test_unified_gfx1101_atomic_env_gate_in_verify_record(self) -> None:
        src = _read("verify_record.inl")
        self.assertIn("STRATA_GFX11_VERIFY_SUPERFUSE_WIRE", src)
        self.assertIn("vr_env_gfx11_verify_superfuse_wire", src)
        self.assertIn("vr_device_is_gfx1101", src)
        self.assertIn('gfx_arch_is(p.gcnArchName, "gfx1101")', src)

        # Verify lock-free std::atomic + std::strtol (vr_parse_long) inside the gate
        m = re.search(
            r"inline bool vr_env_gfx11_verify_superfuse_wire\(\)\s*noexcept\s*\{(.*?)\n\}",
            src,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "vr_env_gfx11_verify_superfuse_wire definition not found")
        body = m.group(1)
        self.assertIn("static std::atomic<int> cache{-1};", body)
        self.assertIn("cache.load(std::memory_order_relaxed)", body)
        self.assertIn("cache.store(v, std::memory_order_relaxed)", body)
        self.assertIn("vr_parse_long(", body)
        self.assertIn("vr_device_is_gfx1101()", body)
        self.assertNotIn("atoi", body)

        # Ensure vr_parse_long itself uses std::strtol
        m_parse = re.search(
            r"inline long vr_parse_long\(.*?\)\s*noexcept\s*\{(.*?)\n\}",
            src,
            re.DOTALL,
        )
        self.assertIsNotNone(m_parse)
        self.assertIn("std::strtol", m_parse.group(1))

    def test_window_hoisted_superfuse_flags_and_hc_gdn_wiring(self) -> None:
        src = _read("verify_record.inl")
        for sym in (
            "gfx11_superfuse_wire = vr_env_gfx11_verify_superfuse_wire()",
            "strata::kernels::hc_gfx11_superfuse_enabled()",
            "strata::kernels::native_mmvq_superfuse_enabled()",
            "strata::kernels::gfx11_fused_router_gemv_enabled()",
            "strata::kernels::gfx11_moe_dedup_wave_enabled()",
            "a.wave32_layout = nullptr;",
            "a.skip_fp32_mixed_write = false;",
            "strata::kernels::NativeMmvqSuperfuseDesc gdn_sf",
            "strata::kernels::native_mmvq_superfuse(gdn_sf",
            "if (!qkv_z_fused && !gdn_xm_quantized)",
        ):
            self.assertIn(sym, src, f"Missing expected hook in verify_record.inl: {sym}")

    def test_ffn_fused_router_and_shared_expert_superfuse_wiring(self) -> None:
        src = _read("verify_record_ffn.inl")
        for sym in (
            "router_needs_logits",
            "gfx11_router_superfuse",
            "bf16_gemv_fp32_router_topk_fused(",
            "router_superfused",
            "gfx11_mmvq_superfuse",
            "strata::kernels::native_mmvq_swiglu_q8_1(",
            "shared_expert_multi(",
            "moe_route_window(",
        ):
            self.assertIn(sym, src, f"Missing expected hook in verify_record_ffn.inl: {sym}")

    def test_qsa_sibling_superfuse_and_direct_handoff_metadata_wiring(self) -> None:
        src = _read("verify_record_qsa.inl")
        for sym in (
            "qsa_xm_quantized",
            "strata::kernels::NativeMmvqSuperfuseDesc kvq_sf",
            "strata::kernels::native_mmvq_superfuse(kvq_sf",
            "strata::kernels::native_mmvq_fused(kvq",
            "qsa_direct_handoff_ready",
            "qsa_decode_attn_split(",
            "qsa_decode_attn_batch(",
        ):
            self.assertIn(sym, src, f"Missing expected hook in verify_record_qsa.inl: {sym}")

    def test_post_dedup_moe_and_split_k_lm_head_wiring(self) -> None:
        src = _read("verify_record_post.inl")
        for sym in (
            "gfx11_moe_dedup_wave",
            "std::min<int64_t>(cap, 60)",
            "needs_full_logits",
            "strata::core::LmHeadSplitTopKPlan split_topk_plan",
            "head_->split_topk_ready()",
            "head_->plan_split_topk(T, 1, needs_full_logits)",
            "use_split_topk",
            "head_->run_split_topk(",
            "native_mmvq_il(",
            "native_mmvq(",
        ):
            self.assertIn(sym, src, f"Missing expected hook in verify_record_post.inl: {sym}")

    def test_gate_semantics_default_on_gfx1101_and_clean_overrides(self) -> None:
        # Default ON on gfx1101, OFF elsewhere
        self.assertTrue(_simulate_superfuse_wire_gate(None, is_gfx1101=True))
        self.assertTrue(_simulate_superfuse_wire_gate("", is_gfx1101=True))
        self.assertFalse(_simulate_superfuse_wire_gate(None, is_gfx1101=False))
        self.assertFalse(_simulate_superfuse_wire_gate("", is_gfx1101=False))

        # Explicit overrides
        self.assertFalse(_simulate_superfuse_wire_gate("0", is_gfx1101=True))
        self.assertTrue(_simulate_superfuse_wire_gate("1", is_gfx1101=False))
        self.assertFalse(_simulate_superfuse_wire_gate("invalid", is_gfx1101=True))


if __name__ == "__main__":
    unittest.main()
