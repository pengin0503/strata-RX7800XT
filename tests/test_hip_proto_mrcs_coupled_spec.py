from concurrent.futures import ThreadPoolExecutor
import shutil
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
HEADER_PATH = REPO_ROOT / "tools" / "patches" / "qwen4_specific_prototypes" / "mrcs_coupled_spec_gfx1101.cuh"
REPO_GATE_SCRIPT = REPO_ROOT / "tools" / "verify_hip_prototypes.py"


HOST_HARNESS_CPP = r'''
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "mrcs_coupled_spec_gfx1101.cuh"

using namespace strata::rx7800xt::mrcs;

static bool fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return false;
}

static bool test_mall_budget_and_headroom() {
    if (FR_SPEC_48K_BYTES != 59375616ULL) {
        return fail("FR_SPEC_48K_BYTES mismatch");
    }
    if (SPECLA_RING_BYTES != 4194304ULL) {
        return fail("SPECLA_RING_BYTES mismatch");
    }
    if (AUTOSAM_HOT_BYTES != 2097152ULL) {
        return fail("AUTOSAM_HOT_BYTES mismatch");
    }
    if (kMrcsWorkingSetBytes != 65667072ULL) {
        return fail("kMrcsWorkingSetBytes mismatch");
    }
    if (!(kMrcsWorkingSetBytes < kMallCapacityBytes)) {
        return fail("Working set does not fit strictly under 64 MiB MALL");
    }
    const double total_mib = static_cast<double>(kMrcsWorkingSetBytes) / static_cast<double>(kMiB);
    const double headroom_mib = static_cast<double>(kMrcsMallHeadroomBytes) / static_cast<double>(kMiB);
    if (std::fabs(total_mib - 62.625) > 1e-9) {
        return fail("Expected exact 62.625 MiB working set");
    }
    if (std::fabs(headroom_mib - 1.375) > 1e-9) {
        return fail("Expected exact 1.375 MiB headroom");
    }
    return true;
}

static std::vector<float> make_vec(uint32_t n, float seed) {
    std::vector<float> out(n);
    for (uint32_t i = 0U; i < n; ++i) {
        out[i] = std::sin(seed * 1.7f + static_cast<float>(i) * 0.31f) * 0.5f;
    }
    return out;
}

static bool test_specla_bole_exact_rollback_all_positions() {
    constexpr uint32_t d_v = 16U;
    constexpr uint32_t d_k = 16U;
    constexpr uint32_t K   = 6U;

    // Deterministic initial GDN state S_0
    std::vector<float> s0(d_v * d_k);
    for (uint32_t i = 0U; i < d_v * d_k; ++i) {
        s0[i] = std::cos(static_cast<float>(i) * 0.13f) * 0.25f;
    }

    // Build K deterministic GDN step inputs
    std::vector<float> alphas = {0.92f, 0.87f, 0.95f, 0.81f, 0.90f, 0.88f};
    std::vector<float> betas  = {0.30f, 0.25f, 0.35f, 0.20f, 0.28f, 0.32f};
    std::vector<std::vector<float>> ks(K), vs(K);
    for (uint32_t t = 0U; t < K; ++t) {
        ks[t] = make_vec(d_k, static_cast<float>(t + 1U));
        vs[t] = make_vec(d_v, static_cast<float>(t + 10U));
    }

    // Precompute exact reference states S_ref[p] for p = 0..K
    std::vector<std::vector<float>> s_ref(K + 1U);
    {
        SpecLaGdnRing ref_ring;
        ref_ring.init(d_v, d_k, K);
        ref_ring.state = s0;
        s_ref[0] = ref_ring.state;
        for (uint32_t t = 0U; t < K; ++t) {
            if (!ref_ring.step_forward(alphas[t], betas[t], ks[t], vs[t])) {
                return fail("Reference step_forward failed");
            }
            s_ref[t + 1U] = ref_ring.state;
        }
    }

    // Test every reject position p in 0..K (p == K means all K accepted, 0 rollbacks)
    double global_max_abs_err = 0.0;
    for (uint32_t reject_pos = 0U; reject_pos <= K; ++reject_pos) {
        MrcsState state;
        state.gdn_ring.init(d_v, d_k, K);
        state.gdn_ring.state = s0;

        MrcsStepInput input;
        input.enable_autosam_boost = false;
        input.cold_moe_fetch_bytes = 32ULL * kMiB;
        input.cold_moe_policy      = kColdMoeBypassPolicy;
        input.steps.resize(K);

        for (uint32_t t = 0U; t < K; ++t) {
            auto& st = input.steps[t];
            st.alpha = alphas[t];
            st.beta  = betas[t];
            st.k_vec = ks[t];
            st.v_vec = vs[t];
            const uint32_t draft_tok = 100U + t;
            st.frspec_candidates = {{draft_tok, 5.0f}, {200U + t, 1.0f}};
            st.target_verified_token = (t < reject_pos) ? draft_tok : (999U + t);
        }

        const MrcsStepResult res = mrcs_step_draft_verify_host(state, input);
        if (res.accepted_count != reject_pos) {
            return fail("accepted_count mismatch at reject_pos=" + std::to_string(reject_pos));
        }
        if (res.rolled_back_steps != (K - reject_pos)) {
            return fail("rolled_back_steps mismatch at reject_pos=" + std::to_string(reject_pos));
        }
        if (res.delta_kld != 0.0) {
            return fail("delta_kld must be exactly 0.0");
        }
        if (res.cold_moe_evicted_bytes != 0ULL) {
            return fail("Cold MoE dlc=1 fetch caused unexpected eviction");
        }

        double max_err = 0.0;
        for (size_t i = 0U; i < s_ref[reject_pos].size(); ++i) {
            const double err = std::fabs(
                static_cast<double>(state.gdn_ring.state[i]) -
                static_cast<double>(s_ref[reject_pos][i]));
            if (err > max_err) {
                max_err = err;
            }
        }
        if (max_err > global_max_abs_err) {
            global_max_abs_err = max_err;
        }
        if (max_err >= 1e-5) {
            return fail("Rollback max_abs_err >= 1e-5 at reject_pos=" + std::to_string(reject_pos) +
                        " err=" + std::to_string(max_err));
        }
    }

    std::cout << "ROLLBACK_MAX_ABS_ERR=" << global_max_abs_err << "\n";
    return true;
}

static bool test_autosam_frspec_coupled_boost_and_cold_moe_invariant() {
    constexpr uint32_t d_v = 8U;
    constexpr uint32_t d_k = 8U;
    constexpr uint32_t K   = 4U;

    // Context with a clear repeated phrase: [10, 20, 30, 40, 50, 60, 70, ..., 10, 20, 30]
    // Continuation after [10, 20, 30] is [40, 50, 60, 70].
    const std::vector<uint32_t> prompt_ctx = {10U, 20U, 30U, 40U, 50U, 60U, 70U, 88U, 99U, 10U, 20U, 30U};
    const std::vector<uint32_t> true_cont  = {40U, 50U, 60U, 70U};

    auto build_input = [&](bool enable_sam, MallCachePolicy policy) {
        MrcsStepInput input;
        input.enable_autosam_boost = enable_sam;
        input.cold_moe_fetch_bytes = 128ULL * kMiB; // 2x MALL capacity streamed cold MoE experts
        input.cold_moe_policy      = policy;
        input.steps.resize(K);
        for (uint32_t t = 0U; t < K; ++t) {
            auto& st = input.steps[t];
            st.alpha = 0.93f;
            st.beta  = 0.25f;
            st.k_vec = make_vec(d_k, static_cast<float>(t + 3U));
            st.v_vec = make_vec(d_v, static_cast<float>(t + 7U));
            // FR-Spec alone slightly prefers distractor (3.2) over true continuation (2.5),
            // while Auto-SAM suffix match adds >= 1.5 boost -> flips draft to true_cont[t]!
            st.frspec_candidates = {
                {500U + t, 3.2f},
                {true_cont[t], 2.5f},
                {600U + t, 1.0f}
            };
            st.target_verified_token = true_cont[t];
        }
        return input;
    };

    // Baseline: FR-Spec only (Auto-SAM disabled)
    MrcsState state_base;
    state_base.gdn_ring.init(d_v, d_k, K);
    state_base.autosam.ingest_context(prompt_ctx);
    const MrcsStepResult res_base = mrcs_step_draft_verify_host(
        state_base, build_input(false, kColdMoeBypassPolicy));

    // Coupled MRCS: FR-Spec 48K + Hot Auto-SAM boost + DLC=1 cold MoE bypass
    MrcsState state_coupled;
    state_coupled.gdn_ring.init(d_v, d_k, K);
    state_coupled.autosam.ingest_context(prompt_ctx);
    const MrcsStepResult res_coupled = mrcs_step_draft_verify_host(
        state_coupled, build_input(true, kColdMoeBypassPolicy));

    if (res_base.accepted_count != 0U) {
        return fail("Expected baseline unboosted FR-Spec to reject at pos 0");
    }
    if (res_coupled.accepted_count != K) {
        return fail("Expected coupled Auto-SAM + FR-Spec to accept all K tokens");
    }
    if (res_coupled.sam_boosts_applied != K) {
        return fail("Expected Auto-SAM boost applied on all K steps");
    }
    if (res_coupled.delta_kld != 0.0) {
        return fail("Coupled MRCS must preserve delta_kld == 0.0");
    }
    if (res_coupled.cold_moe_evicted_bytes != 0ULL ||
        state_coupled.mall.resident_hot_bytes != kMrcsWorkingSetBytes) {
        return fail("Cold MoE DLC=1 bypass must incur 0 evicted hot bytes");
    }

    // Negative control: verify non-bypass policy (dlc=0) DOES trigger eviction
    MrcsState state_pollute;
    state_pollute.gdn_ring.init(d_v, d_k, K);
    state_pollute.autosam.ingest_context(prompt_ctx);
    const MrcsStepResult res_pollute = mrcs_step_draft_verify_host(
        state_pollute, build_input(true, kHotMallResidentPolicy));
    if (res_pollute.cold_moe_evicted_bytes == 0ULL) {
        return fail("Negative control failed: non-bypass MoE fetch should evict MALL working set");
    }

    std::cout << "BASE_ACCEPTED=" << res_base.accepted_count
              << " COUPLED_ACCEPTED=" << res_coupled.accepted_count
              << " COLD_MOE_EVICTED=" << res_coupled.cold_moe_evicted_bytes << "\n";
    return true;
}

int main() {
    if (!test_mall_budget_and_headroom()) return 1;
    if (!test_specla_bole_exact_rollback_all_positions()) return 2;
    if (!test_autosam_frspec_coupled_boost_and_cold_moe_invariant()) return 3;
    std::cout << "ALL_CPP_TESTS_PASSED\n";
    return 0;
}
'''


class TestMrcsCoupledSpecGfx1101(unittest.TestCase):
    def test_01_header_exists(self):
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")

    def test_02_static_audit_zero_p0_p1_p2_hazards(self):
        content = HEADER_PATH.read_text(encoding="utf-8")

        # Required structural guards
        self.assertIn("#pragma once", content, "Missing #pragma once")
        self.assertRegex(
            content,
            r"#ifndef\s+STRATA_RX7800XT_MRCS_COUPLED_SPEC\s*\n\s*#define\s+STRATA_RX7800XT_MRCS_COUPLED_SPEC\s+0\s*\n\s*#endif",
            "Missing default-OFF STRATA_RX7800XT_MRCS_COUPLED_SPEC guard",
        )
        self.assertIn("defined(__HIP_DEVICE_COMPILE__)", content, "Device code must be guarded by __HIP_DEVICE_COMPILE__")
        self.assertIn("alignas(16) __shared__", content, "Shared memory must enforce 16-byte alignment")
        self.assertIn("static_assert(FR_SPEC_48K_BYTES + SPECLA_RING_BYTES + AUTOSAM_HOT_BYTES < kMallCapacityBytes",
                      content, "Missing compile-time < 64 MiB MALL budget static_assert")

        # Forbidden P0/P1/P2 hazards (strict full-file scan)
        forbidden_patterns = {
            "P0_slc_1": r"\bslc\s*=\s*1\b",
            "P0_glc_1": r"\bglc\s*=\s*1\b",
            "P0_nontemporal_builtin": r"__builtin_nontemporal_",
            "P0_cdna_sdot8": r"\b(sdot8|v_dot8)\b",
            "P1_hipGraph": r"\bhipGraph",
            "P1_kv_fp8_on": r"\bSTRATA_KV_FP8\s*=\s*1\b",
            "P1_hc_q8_on": r"\bSTRATA_HC_Q8\s*=\s*1\b",
            "P2_wave64_assumption": r"\bwarpSize\s*==\s*64\b",
        }
        findings = []
        for label, pattern in forbidden_patterns.items():
            if re.search(pattern, content):
                findings.append(label)
        self.assertEqual(findings, [], f"Static audit P0/P1/P2 findings: {findings}")

        # Scope repo-level verify_hip_prototypes.py to HEADER_PATH so this test does not
        # redundantly syntax-check every unrelated HIP header already covered by test_verify_hip_prototypes.py.
        if REPO_GATE_SCRIPT.is_file():
            with tempfile.TemporaryDirectory(prefix="mrcs_gate_") as gate_dir:
                shutil.copy2(HEADER_PATH, Path(gate_dir) / HEADER_PATH.name)
                proc = subprocess.run(
                    ["python3", str(REPO_GATE_SCRIPT), "--dir", gate_dir, "--check-syntax", "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            self.assertEqual(
                proc.returncode,
                0,
                f"verify_hip_prototypes.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

    harness_results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None, str]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.harness_results = {}
        variants: list[tuple[str, list[str]]] = [
            ("default_off", []),
            ("flag_enabled", ["-DSTRATA_RX7800XT_MRCS_COUPLED_SPEC=1"]),
        ]

        def _build_and_run(label: str, extra_flags: list[str]):
            with tempfile.TemporaryDirectory(prefix=f"mrcs_test_{label}_") as tmpdir:
                src_path = Path(tmpdir) / "test_mrcs_harness.cpp"
                bin_path = Path(tmpdir) / "test_mrcs_harness"
                src_path.write_text(HOST_HARNESS_CPP, encoding="utf-8")
                cmd = [
                    "g++",
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{HEADER_PATH.parent}",
                    *extra_flags,
                    str(src_path),
                    "-o",
                    str(bin_path),
                ]
                comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
                run = None
                if comp.returncode == 0:
                    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
                return comp, run, " ".join(cmd)

        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            futs = {label: pool.submit(_build_and_run, label, flags) for label, flags in variants}
            for label, fut in futs.items():
                cls.harness_results[label] = fut.result()

    def _assert_harness(self, label: str) -> str:
        comp, run, cmd_str = self.harness_results[label]
        self.assertEqual(
            comp.returncode,
            0,
            f"g++ compilation failed ({cmd_str}):\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        self.assertIsNotNone(run)
        assert run is not None
        self.assertEqual(
            run.returncode,
            0,
            f"Harness execution failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        return run.stdout

    def test_03_cpp20_host_harness_default_off(self):
        out = self._assert_harness("default_off")
        self.assertIn("ALL_CPP_TESTS_PASSED", out)
        self.assertIn("BASE_ACCEPTED=0 COUPLED_ACCEPTED=4 COLD_MOE_EVICTED=0", out)

    def test_04_cpp20_host_harness_flag_enabled(self):
        out = self._assert_harness("flag_enabled")
        self.assertIn("ALL_CPP_TESTS_PASSED", out)
        self.assertIn("BASE_ACCEPTED=0 COUPLED_ACCEPTED=4 COLD_MOE_EVICTED=0", out)


if __name__ == "__main__":
    unittest.main()
