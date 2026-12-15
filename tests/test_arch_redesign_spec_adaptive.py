import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

OWNED_CPP_FILES = [
    REPO_ROOT / "engine/include/strata/spec/controller.hpp",
    REPO_ROOT / "engine/include/strata/spec/draft_policy.hpp",
    REPO_ROOT / "engine/include/strata/core/mtp.hpp",
    REPO_ROOT / "engine/src/core/mtp.cpp",
    REPO_ROOT / "engine/src/core/mtp_bind_record.inl",
    REPO_ROOT / "engine/src/core/mtp_prefill_draft.inl",
]


def _extract_struct_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx < 0:
        raise AssertionError(f"Marker not found: {marker}")
    brace_start = text.find("{", idx)
    if brace_start < 0:
        raise AssertionError(f"Opening brace not found for: {marker}")
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                semi = text.find(";", pos)
                return text[idx : (semi + 1 if semi != -1 else pos + 1)]
    raise AssertionError(f"Unbalanced braces for: {marker}")


class TestArchRedesignSpecAdaptive(unittest.TestCase):
    def test_zero_static_const_getenv_and_zero_atoi(self):
        static_const_getenv_re = re.compile(
            r"static\s+(?:const|constexpr)\s+[^\n;]*std::getenv\s*\("
        )
        atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in OWNED_CPP_FILES:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                static_const_getenv_re.search(text),
                f"Forbidden static const std::getenv found in {path}",
            )
            self.assertIsNone(
                atoi_re.search(text),
                f"Forbidden atoi() found in {path}; use std::strtol instead",
            )

    def test_balanced_preprocessor_conditionals(self):
        if_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        endif_re = re.compile(r"^\s*#\s*endif\b")
        for path in OWNED_CPP_FILES:
            depth = 0
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if if_re.match(line):
                    depth += 1
                elif endif_re.match(line):
                    depth -= 1
                    self.assertGreaterEqual(
                        depth,
                        0,
                        f"Extra #endif at {path}:{lineno}",
                    )
            self.assertEqual(
                depth,
                0,
                f"Unbalanced #if/#endif (final depth={depth}) in {path}",
            )

    def test_adaptive_cost_env_uses_atomic_and_strtol(self):
        ctrl_text = (REPO_ROOT / "engine/include/strata/spec/controller.hpp").read_text(encoding="utf-8")
        self.assertIn("STRATA_SPEC_ADAPTIVE_COST", ctrl_text)
        self.assertIn("std::atomic<int>", ctrl_text)
        self.assertIn("std::strtol", ctrl_text)
        self.assertIn("class SpecDepthCostController", ctrl_text)

        mtp_hpp_text = (REPO_ROOT / "engine/include/strata/core/mtp.hpp").read_text(encoding="utf-8")
        self.assertIn("struct MtpAcceptedReuseState", mtp_hpp_text)
        self.assertIn("STRATA_MTP_REUSE_INTERMEDIATES", mtp_hpp_text)
        self.assertIn("std::atomic<int>", mtp_hpp_text)
        self.assertIn("std::strtol", mtp_hpp_text)

    def test_mtp_reuse_reset_hooks_present(self):
        prefill_text = (REPO_ROOT / "engine/src/core/mtp_prefill_draft.inl").read_text(encoding="utf-8")
        for fn_sig in (
            "void MtpDrafter::kv_restore(",
            "bool MtpDrafter::prefill(",
            "bool MtpDrafter::chain_launch(",
            "bool MtpDrafter::draft_first(",
        ):
            idx = prefill_text.find(fn_sig)
            self.assertGreaterEqual(idx, 0, f"Missing {fn_sig}")
            window = prefill_text[idx : idx + 1400]
            self.assertIn(
                "reset_accepted_reuse();",
                window,
                f"{fn_sig} must call reset_accepted_reuse()",
            )

        bind_text = (REPO_ROOT / "engine/src/core/mtp_bind_record.inl").read_text(encoding="utf-8")
        self.assertIn("reuse_front_row0_", bind_text)
        self.assertIn("reuse_state_.norm_hidden_cached", bind_text)
        self.assertIn("reuse_state_.emb_proj_cached", bind_text)

    def test_cpp_spec_controller_and_reuse_invariants(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            self.skipTest("No host C++ compiler available")

        mtp_hpp_text = (REPO_ROOT / "engine/include/strata/core/mtp.hpp").read_text(encoding="utf-8")
        reuse_struct_code = _extract_struct_block(mtp_hpp_text, "struct MtpAcceptedReuseState")

        harness = r"""
#include "strata/spec/controller.hpp"
#include "strata/spec/draft_policy.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace test_mtp {
__REUSE_STRUCT__
}

int main() {
    using namespace strata::spec;

    // 1. Default ON via STRATA_SPEC_ADAPTIVE_COST and lock-free atomic override
    set_spec_adaptive_cost_override(-1);
    unsetenv("STRATA_SPEC_ADAPTIVE_COST");
    assert(spec_adaptive_cost_enabled());
    setenv("STRATA_SPEC_ADAPTIVE_COST", "0", 1);
    assert(!spec_adaptive_cost_enabled());
    setenv("STRATA_SPEC_ADAPTIVE_COST", "1", 1);
    assert(spec_adaptive_cost_enabled());
    set_spec_adaptive_cost_override(0);
    assert(!spec_adaptive_cost_enabled());
    set_spec_adaptive_cost_override(1);
    assert(spec_adaptive_cost_enabled());
    set_spec_adaptive_cost_override(-1);

    // 2. Monotonicity with acceptance rate (JA low accept vs Code high accept) & bounded k
    auto eval_regime = [](double accept_frac, double mtp_conf, double suffix_conf, int max_spec) -> int {
        SpecDepthCostController::Config cfg{};
        cfg.max_spec = max_spec;
        cfg.ewma_alpha = 0.25;
        cfg.hysteresis_margin = 0.02;
        cfg.cooldown_rounds = 1;
        cfg.min_streak = 2;
        SpecDepthCostController ctrl(cfg);
        int last_k = 1;
        for (int r = 0; r < 40; ++r) {
            const int prop = 4;
            const int acc = static_cast<int>(std::llround(accept_frac * prop));
            SpecDepthCostController::Observation obs{};
            obs.proposed_k = prop;
            obs.accepted_tokens = acc;
            obs.round_ms = 8.0 + 1.6 * prop;
            obs.mtp_top1_conf = mtp_conf;
            obs.suffix_hit_conf = suffix_conf;
            ctrl.observe(obs);
            last_k = ctrl.choose_k(max_spec);
            assert(last_k >= 1 && last_k <= max_spec);
        }
        return last_k;
    };

    const int k_low = eval_regime(0.25, 0.35, -1.0, 4);
    const int k_mid = eval_regime(0.55, 0.60, -1.0, 4);
    const int k_high = eval_regime(0.90, 0.90, 0.92, 4);
    assert(k_low <= k_mid);
    assert(k_mid <= k_high);
    assert(k_low < k_high);

    // Bounded k checks across all max_spec values
    {
        SpecDepthCostController ctrl;
        assert(ctrl.choose_k(0) == 0);
        for (int ms = 1; ms <= K_MAX; ++ms) {
            const int k = ctrl.choose_k(ms);
            assert(k >= 1 && k <= ms);
        }
    }

    // 3. Hysteresis stability: rapid boundary oscillation must not ping-pong every round
    {
        SpecDepthCostController::Config cfg{};
        cfg.max_spec = 4;
        cfg.ewma_alpha = 0.20;
        cfg.hysteresis_margin = 0.03;
        cfg.cooldown_rounds = 2;
        cfg.min_streak = 2;
        SpecDepthCostController ctrl(cfg);
        ctrl.reset(2);
        int switches = 0;
        int prev_k = ctrl.current_k();
        for (int r = 0; r < 30; ++r) {
            SpecDepthCostController::Observation obs{};
            obs.proposed_k = 2;
            obs.accepted_tokens = (r % 2 == 0) ? 1 : 2;
            obs.round_ms = 11.2;
            obs.mtp_top1_conf = (r % 2 == 0) ? 0.45 : 0.72;
            ctrl.observe(obs);
            const auto dec = ctrl.choose_depth(4);
            assert(dec.k >= 1 && dec.k <= 4);
            if (dec.k != prev_k) {
                ++switches;
                prev_k = dec.k;
            }
        }
        assert(switches <= 2);
    }

    // 4. DraftPolicy adaptive depth integration
    {
        DraftPolicy dp(6);
        for (int r = 0; r < 20; ++r) {
            dp.observe_adaptive_round(4, 4, 14.0, 0.92, 0.90);
            const int k = dp.choose_adaptive_depth(4);
            assert(k >= 1 && k <= 4);
        }
        assert(dp.adaptive_depth_controller().rounds_observed() == 20);
    }

    // 5. MtpAcceptedReuseState invariants: consecutive accepted reuse + strict reset on rejection/rollback
    {
        test_mtp::MtpAcceptedReuseState st{};
        assert(!st.valid);
        const int32_t tok_round0[2] = {101, 202};
        assert(!st.evaluate_round(10, 1, tok_round0, 2, false));

        // Round 0 commits cell 11 (p=10, a=1), predicts draft0=303 with n_drafts=2
        st.record_round(10, 1, 202, 2, 303);
        assert(st.valid && st.norm_hidden_cached && st.emb_proj_cached);
        assert(st.committed_cell == 11 && st.expected_next_cell == 12 && st.expected_next_token == 303);

        // Consecutive fully-accepted round (p=12, a=2 == last_proposed, tokens[0]==303) -> reuse HIT
        const int32_t tok_round1[3] = {303, 404, 505};
        assert(st.evaluate_round(12, 2, tok_round1, 3, false));
        assert(st.reuse_hits == 1 && st.consecutive_reuses == 1);
        st.record_round(12, 2, 505, 2, 606);

        // Partial rejection (a=1 < last_proposed=2) -> STRICT RESET
        const int32_t tok_partial_rej[3] = {606, 707, 808};
        assert(!st.evaluate_round(15, 1, tok_partial_rej, 3, false));
        assert(!st.valid && !st.norm_hidden_cached && !st.emb_proj_cached);
        assert(st.consecutive_reuses == 0 && st.reuse_resets >= 1);

        // Re-populate then test full rejection (a=0) -> STRICT RESET
        st.record_round(15, 1, 707, 2, 909);
        const int32_t tok_full_rej[2] = {909, 111};
        assert(!st.evaluate_round(17, 0, tok_full_rej, 2, false));
        assert(!st.valid && !st.norm_hidden_cached && !st.emb_proj_cached);

        // Re-populate then test rollback (p <= committed_cell) -> STRICT RESET
        st.record_round(20, 1, 111, 1, 222);
        const int32_t tok_rollback[2] = {222, 333};
        assert(!st.evaluate_round(20, 1, tok_rollback, 2, false));
        assert(!st.valid && !st.norm_hidden_cached && !st.emb_proj_cached);

        // Re-populate then test prefix token mismatch -> STRICT RESET
        st.record_round(25, 1, 333, 1, 444);
        const int32_t tok_mismatch[2] = {999, 555};
        assert(!st.evaluate_round(27, 1, tok_mismatch, 2, false));
        assert(!st.valid && !st.norm_hidden_cached && !st.emb_proj_cached);

        // Re-populate then test coupled sampling mode -> STRICT RESET
        st.record_round(30, 1, 555, 1, 666);
        const int32_t tok_coupled[2] = {666, 777};
        assert(!st.evaluate_round(32, 1, tok_coupled, 2, true));
        assert(!st.valid && !st.norm_hidden_cached && !st.emb_proj_cached);
    }

    std::cout << "ALL_CPP_INVARIANTS_PASSED\n";
    return 0;
}
""".replace("__REUSE_STRUCT__", reuse_struct_code)

        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_spec_adaptive.cpp"
            bin_path = Path(tmpdir) / "test_spec_adaptive"
            src_path.write_text(harness, encoding="utf-8")

            cmd = [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{REPO_ROOT / 'engine/include'}",
                str(src_path),
                str(REPO_ROOT / "engine/src/spec/controller.cpp"),
                str(REPO_ROOT / "engine/src/spec/draft_policy.cpp"),
                "-o",
                str(bin_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(
                res.returncode,
                0,
                f"C++ compilation failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )

            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(
                run.returncode,
                0,
                f"C++ invariant binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("ALL_CPP_INVARIANTS_PASSED", run.stdout)


if __name__ == "__main__":
    unittest.main()
