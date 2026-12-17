#!/usr/bin/env python3
"""Compact invariant tests for R56 Stream 8:
Engine Core Arch/Graph/Alesha + Mix Drafters & Quality Guards on RX 7800 XT (gfx1101).

Verifies:
  1. Strict env hygiene across all 7 files: ZERO static getenv, ZERO raw atoi/atoi(getenv),
     default-OFF opt-in guards, and zero GPU_MAX_HW_QUEUES auto-sets.
  2. Structural & hot-path optimization invariants for arch_defaults.cpp, graph.cpp,
     alesha_v3_loop.cpp, mix_mtp_drafter.hpp, mix_quality_guards.hpp,
     mix_composite_drafter.hpp, and mix_spec_prob.hpp.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGET_FILES = {
    "arch_defaults": ROOT / "engine" / "src" / "core" / "arch_defaults.cpp",
    "graph": ROOT / "engine" / "src" / "core" / "graph.cpp",
    "alesha_v3_loop": ROOT / "engine" / "src" / "core" / "alesha_v3_loop.cpp",
    "mix_mtp_drafter": ROOT / "engine" / "src" / "mix" / "mix_mtp_drafter.hpp",
    "mix_quality_guards": ROOT / "engine" / "src" / "mix" / "mix_quality_guards.hpp",
    "mix_composite_drafter": ROOT / "engine" / "src" / "mix" / "mix_composite_drafter.hpp",
    "mix_spec_prob": ROOT / "engine" / "src" / "mix" / "mix_spec_prob.hpp",
}


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestStream8EnvHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.codes = {k: _strip_comments(p.read_text(encoding="utf-8")) for k, p in TARGET_FILES.items()}

    def test_zero_static_getenv_all_files(self) -> None:
        pat = re.compile(r"\bstatic\s+(?:const\s+|constexpr\s+)?[^\n;]*\b(?:std::)?getenv\b")
        for name, code in self.codes.items():
            self.assertIsNone(pat.search(code), f"{name} must not static-cache getenv")

    def test_zero_raw_atoi_all_files(self) -> None:
        pat = re.compile(r"\b(?:std::)?atoi\s*\(")
        for name, code in self.codes.items():
            self.assertIsNone(pat.search(code), f"{name} must not use raw atoi/std::atoi")

    def test_opt_in_default_off_guards(self) -> None:
        self.assertRegex(self.codes["alesha_v3_loop"], r"parse_strict_bool\s*\(")
        self.assertRegex(self.codes["mix_spec_prob"], r"bool\s+enabled\s*=\s*false\s*;")
        self.assertRegex(self.codes["mix_spec_prob"], r"parse_opt_in_bool\s*\(")
        self.assertIn('"STRATA_MTP_GPU_CHAIN"', self.codes["mix_mtp_drafter"])

    def test_arch_defaults_never_sets_gpu_max_hw_queues(self) -> None:
        code = self.codes["arch_defaults"]
        self.assertIsNone(
            re.search(r'set_default(?:_cstr)?\s*\(\s*"GPU_MAX_HW_QUEUES"', code),
            "arch_defaults.cpp must never auto-set GPU_MAX_HW_QUEUES",
        )


class TestStream8CoreOptimizations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.codes = {k: _strip_comments(p.read_text(encoding="utf-8")) for k, p in TARGET_FILES.items()}

    def test_arch_defaults_constexpr_zero_alloc_tables(self) -> None:
        code = self.codes["arch_defaults"]
        for sym in (
            "struct EnvKV",
            "kGfx12PromptTable",
            "kGfx1151CommonTable",
            "kIgpuWinGfx1151Table",
            "kIgpuDefaultTable",
            "kParallelStackTable",
            "apply_kv_array_into",
            "apply_arch_default_env_direct",
            'set_default_cstr("STRATA_PF_FUSED", "1")',
        ):
            self.assertIn(sym, code)
        self.assertNotIn("gfx1101_linux_safe_hip_cap_mib", code)

    def test_graph_cpp_replay_and_capture_fast_paths(self) -> None:
        code = self.codes["graph"]
        # Fast-path event query before steady_clock::now() in wait_ms
        m = re.search(r"bool\s+CapturedGraph::wait_ms\s*\([^)]*\)\s*const\s*\{(.*?)\n\}", code, re.DOTALL)
        self.assertIsNotNone(m)
        body = m.group(1)
        self.assertLess(body.index("cudaEventQuery(done_)"), body.index("steady_clock::now()"))
        # Skip no-op MRU splice when already head
        self.assertGreaterEqual(code.count("lru_it != lru_order_.begin()"), 2)
        # Empty-cache short-circuit & reserve on first capture & dynamic guard preserved
        self.assertIn("graphs_.empty()", code)
        self.assertIn("graphs_.reserve(effective_max)", code)
        self.assertIn("hip_graph_explicitly_disabled()", code)
        self.assertIn("cudaGraphUpload(", code)

    def test_alesha_v3_loop_hot_loop_optimizations(self) -> None:
        code = self.codes["alesha_v3_loop"]
        self.assertIn("grouped_rms_norm_f32_with_rms", code)
        self.assertIn("rms_a_arr[h]", code)
        self.assertIn("if (pass + 1 < T)", code)
        self.assertGreaterEqual(code.count("if (pass + 1 < T)"), 2)
        self.assertIn("((diff & 3) == 0) ? (diff >> 2) : -1", code)
        self.assertIn("parse_strict_int", code)
        self.assertIn("parse_strict_bool", code)


class TestStream8MixDrafterOptimizations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.codes = {k: _strip_comments(p.read_text(encoding="utf-8")) for k, p in TARGET_FILES.items()}

    def test_mix_mtp_drafter_optimizations(self) -> None:
        code = self.codes["mix_mtp_drafter"]
        self.assertIn("std::string_view fr_profile", code)
        self.assertIn("g.reserve(gam_n);", code)
        self.assertIn("if (!picked[id] && has_byte_range", code)
        self.assertIn("(emb_ring_cursor + 1) & (kEmbedRingSlots - 1)", code)
        self.assertIn("hipGraphUpload(inst, stream)", code)

    def test_mix_quality_guards_optimizations(self) -> None:
        code = self.codes["mix_quality_guards"]
        self.assertIn("ring_at_back(", code)
        self.assertIn("if (ring_at_back(n, cap) != last_tok) continue;", code)
        self.assertIn("sanitize_mask_val(", code)
        self.assertIn("if (!std::isnan(logits[i]) && is_token_allowed(candidates[i]))", code)
        self.assertIn("st.u_hex_remaining == 0u && static_cast<uint8_t>(c) >= 0x20u", code)

    def test_mix_composite_drafter_optimizations(self) -> None:
        code = self.codes["mix_composite_drafter"]
        self.assertIn("std::array<TokenId, 16> stack_buf{}", code)
        self.assertIn("const double target_tokens = target * total_cost;", code)
        self.assertIn("const std::array<double, 4>& d_costs", code)
        self.assertIn("const TokenId* hist = history_.data();", code)

    def test_mix_spec_prob_l1_candidates_and_no_redundant_sort(self) -> None:
        code = self.codes["mix_spec_prob"]
        self.assertIn("sample_categorical_from_sorted_ids", code)
        self.assertIn("sample_categorical_candidates_exact", code)
        self.assertIn("sample_residual_candidates_exact", code)
        # verify_lazy_exact must not scatter into dense scratch.target_p
        m = re.search(r"verify_lazy_exact\s*\(.*?\n\}", code, re.DOTALL)
        self.assertIsNotNone(m)
        self.assertNotIn("scratch.target_p", m.group(0))


if __name__ == "__main__":
    unittest.main()
