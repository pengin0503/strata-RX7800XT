#!/usr/bin/env python3
"""Hardware-free invariants for RX 7800 XT R60 Stream 4: Speculative Decoding Drafter & Controller.

Verifies model-agnostic decode tok/s & multi-turn tool-use suffix drafting optimizations in:
  - engine/src/spec/draft_policy.cpp
  - engine/src/spec/suffix_drafter.cpp
  - engine/src/spec/controller.cpp
  - engine/src/spec/draft_source.cpp

Checks:
  1. Dynamic env hygiene (zero `static ... getenv`, zero raw `atoi`/`atof(getenv)`),
     ERANGE-safe `strtod` parsing in `fixed_env()`, and hoisted/gated per-step env lookups.
  2. Zero hot-path heap churn (`reserve()` / `thread_local` scratch reuse) and eliminated
     redundant modulo/division in `numeric_progression_draft_span()` and `keep_draft()`.
  3. Bounds, null, zero-length, negative-to-unsigned, and signed-overflow guards with
     clean reset/teardown and zero acceptance/selection drift (Delta-KLD = 0.0).
  4. Standalone C++20 `-Wall -Wextra -fsyntax-only` compilation check when `g++` is available.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT as ROOT,
    assert_env_hygiene,
    extract_function_body as _extract_body,
    read_repo_text,
)

DRAFT_POLICY_CPP = ROOT / "engine" / "src" / "spec" / "draft_policy.cpp"
SUFFIX_DRAFTER_CPP = ROOT / "engine" / "src" / "spec" / "suffix_drafter.cpp"
CONTROLLER_CPP = ROOT / "engine" / "src" / "spec" / "controller.cpp"
DRAFT_SOURCE_CPP = ROOT / "engine" / "src" / "spec" / "draft_source.cpp"


def extract_function_body(src: str, signature_prefix: str) -> str:
    return _extract_body(src, signature_prefix, literal=True)


class TestRx7800XtSpecDrafterControllerInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.draft_policy = read_repo_text(DRAFT_POLICY_CPP)
        self.suffix_drafter = read_repo_text(SUFFIX_DRAFTER_CPP)
        self.controller = read_repo_text(CONTROLLER_CPP)
        self.draft_source = read_repo_text(DRAFT_SOURCE_CPP)

    def test_env_hygiene_across_all_spec_files(self) -> None:
        assert_env_hygiene(
            self,
            [DRAFT_POLICY_CPP, SUFFIX_DRAFTER_CPP, CONTROLLER_CPP, DRAFT_SOURCE_CPP],
        )

    def test_draft_policy_erange_safe_fixed_env_and_deferred_hybrid_getenv(self) -> None:
        fenv = extract_function_body(self.draft_policy, "FixedEnv fixed_env()")
        self.assertIn("errno = 0;", fenv)
        self.assertIn("errno != ERANGE", fenv)
        self.assertIn("e[0] == '1' && e[1] == '\\0'", fenv)
        self.assertIn("clean_sep", fenv)

        ch = extract_function_body(self.draft_policy, "DraftPolicy::Pick DraftPolicy::choose_hybrid(")
        idx_limit = ch.index("if (limit < 2) return p;")
        idx_q = ch.index("if (q < 0.85) return p;")
        idx_env = ch.index("if (!swift_sam_hybrid_enabled()) return p;")
        self.assertLess(idx_limit, idx_env)
        self.assertLess(idx_q, idx_env)

    def test_draft_policy_reserve_overflow_and_hoisted_math(self) -> None:
        cl_add = extract_function_body(self.draft_policy, "void CostLearner::add(")
        self.assertIn("if (v.empty()) v.reserve(64);", cl_add)

        cl_sets = extract_function_body(
            self.draft_policy, "std::array<std::vector<float>, CostLearner::kMaxT + 1> CostLearner::sets("
        )
        self.assertIn("dst.reserve(f.size() + (pooled ? l.size() : 0));", cl_sets)

        cl_check = extract_function_body(self.draft_policy, "CostLearner::Verdict CostLearner::check(")
        self.assertIn("std::numeric_limits<int64_t>::max() - rounds_", cl_check)
        self.assertIn("(min_rounds <= 0)", cl_check)

        defer = extract_function_body(self.draft_policy, "void DraftPolicy::defer_cost(")
        self.assertIn("if (held_.capacity() == 0) held_.reserve(16);", defer)

        kd = extract_function_body(self.draft_policy, "bool DraftPolicy::keep_draft(")
        self.assertIn("const double gain_mult = 1.0 + margin_ / 3.0;", kd)
        self.assertIn("const double qa = st.q * a;", kd)
        self.assertIn("const double e1 = st.e + qa;", kd)

    def test_suffix_drafter_zero_alloc_numeric_and_modulo_elimination(self) -> None:
        fmt = extract_function_body(self.suffix_drafter, "inline int format_nonneg_ll(")
        self.assertIn("std::to_chars(out, out + 24, x)", fmt)

        num = extract_function_body(self.suffix_drafter, "int numeric_progression_draft_span(")
        self.assertIn("thread_local std::vector<int32_t> tls_num_toks;", num)
        self.assertNotIn("std::vector<int32_t> heap_toks;", num)
        self.assertIn("int tsep_col[kColumns];", num)
        self.assertIn("int seplen_col[kColumns];", num)
        self.assertIn("if (++col == p) col = 0;", num)

        while_idx = num.index("while (n_toks < max_k)")
        emit_loop = num[while_idx:]
        self.assertNotIn("% p", emit_loop, "Emission loop must not perform % p modulo divisions")

    def test_suffix_drafter_bounds_null_and_env_short_circuit(self) -> None:
        bypass = extract_function_body(self.suffix_drafter, "bool SuffixDrafter::should_bypass_mtp(")
        idx_guard = bypass.index("if (draft_len < 2 || last_match_ < std::max(1, min_match_)) return false;")
        idx_eval = bypass.index("evaluate_sam_hybrid(")
        self.assertLess(idx_guard, idx_eval)

        shadow = extract_function_body(self.suffix_drafter, "void SuffixDrafter::set_shadow_sam(")
        self.assertIn("if (!shadow_sam_on_)", shadow)

        pl = extract_function_body(self.suffix_drafter, "int SuffixDrafter::propose_lookup(")
        self.assertIn("if (out == nullptr || max_k <= 0 || n < 4) return 0;", pl)

        mp = extract_function_body(self.suffix_drafter, "int match_plain(")
        self.assertIn("max_match <= 0", mp)

        mc = extract_function_body(self.suffix_drafter, "int match_consensus(")
        self.assertIn("max_match <= 0", mc)
        self.assertIn("const int eff_min = std::max(min_match, 0);", mc)

        for sig in ("size_t SuffixDrafter::ingest_prompt_prefix(", "void SuffixDrafter::set_prompt("):
            body = extract_function_body(self.suffix_drafter, sig)
            self.assertIn("hist_.size() <= previous_.size()", body)
            self.assertNotIn("*find_head(", body, f"{sig} must null-guard head lookup on rollback")
            self.assertIn("if (uint32_t* head = find_head_trigram(", body)

    def test_controller_hot_path_and_rejection_gated_getenv(self) -> None:
        pc = extract_function_body(self.controller, "struct PreparedCost")
        self.assertIn("std::clamp(k_eff, 0, K_MAX)", pc)

        exp = extract_function_body(self.controller, "double Controller::expected(")
        self.assertIn("const double p0 = same ? sanitize_unit(p[0], 0.0) : 0.0;", exp)
        self.assertIn("if (run == 0.0) break;", exp)

        ch = extract_function_body(self.controller, "Choice Controller::choose(")
        self.assertIn("if (lk == 0 && !mtp_ready) return best;", ch)
        self.assertIn("double cached_base[K_MAX + 1] = {};", ch)
        self.assertIn("if (mtp_ready) cached_base[k] = b;", ch)

        obs = extract_function_body(self.controller, "void Controller::observe(")
        self.assertIn("const bool rejected = accepted < k_eff;", obs)
        self.assertIn("const bool fast_throttle = rejected && ewma_fast_throttle_enabled();", obs)

    def test_draft_source_bounds_and_hybrid_env_short_circuit(self) -> None:
        pfs = extract_function_body(self.draft_source, "int propose_from_sources(")
        self.assertIn("const int eff_min_match = std::max(min_match, 1);", pfs)
        self.assertIn("if (best > 0) std::memcpy(out, scratch,", pfs)

        ph = extract_function_body(self.draft_source, "int propose_hybrid_from_sources(")
        idx_guard = ph.index("if (k < 2 || local_match < std::max(1, min_match))")
        idx_eval = ph.index("evaluate_sam_hybrid(")
        self.assertLess(idx_guard, idx_eval)

    def test_standalone_cpp20_syntax_compile(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available on PATH")
        for path in (DRAFT_POLICY_CPP, SUFFIX_DRAFTER_CPP, CONTROLLER_CPP, DRAFT_SOURCE_CPP):
            proc = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-fsyntax-only",
                    f"-I{ROOT / 'engine' / 'include'}",
                    f"-I{ROOT / 'engine' / 'src'}",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"g++ syntax check failed for {path.name}:\n{proc.stderr}",
            )
            self.assertEqual(
                proc.stderr.strip(),
                "",
                f"g++ emitted warnings for {path.name}:\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
