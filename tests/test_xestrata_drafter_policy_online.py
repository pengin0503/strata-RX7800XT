"""Pytest harness compiling and executing a C++17 test binary under both
`-O2 -Wall -Wextra -Werror` and `-fsanitize=address,undefined` against
engine/include/strata/spec/drafter_policy_rx7800xt.hpp.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from typing import Dict, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADER_PATH = (
    REPO_ROOT
    / "engine"
    / "include"
    / "strata"
    / "spec"
    / "drafter_policy_rx7800xt.hpp"
)

CPP_TEST_SOURCE = r"""
#include "strata/spec/drafter_policy_rx7800xt.hpp"
#include "strata/spec/external_block_drafter_rx7800xt.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::spec::rx7800xt;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

const char* g_mock_env = nullptr;
const char* mock_env_lookup(const char* name) {
    if (name != nullptr && std::strcmp(name, kOnlineDrafterPolicyEnvVar) == 0) {
        return g_mock_env;
    }
    return nullptr;
}

OnlineDraftPolicy make_enabled_policy(int max_t = 8) {
    OnlinePolicyConfig cfg;
    cfg.enabled = true;
    cfg.max_t = max_t;
    cfg.topology = VerifyTopology::LinearChain;
    cfg.gdn_recurrent_layers = kGdnRecurrentLayers;
    return OnlineDraftPolicy(cfg);
}

void test_default_off_opt_in_guard() {
    // Default constructor MUST be OFF
    OnlineDraftPolicy def;
    CHECK(!def.enabled());
    CHECK(def.check_ready() == PolicyStatus::RejectedDisabledByDefault);

    const float probs[7] = {0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f, 0.80f};
    CHECK(def.observe_df2_drafts(probs, 8, 7) == PolicyStatus::RejectedDisabledByDefault);
    CHECK(def.observe_mtp_drafts(probs, 8, 0) == PolicyStatus::RejectedDisabledByDefault);
    CHECK(def.observe(false, 8, 7, 0, 14.0, 1) == PolicyStatus::RejectedDisabledByDefault);

    // Stats must remain untouched while disabled
    const auto snap = def.stats_snapshot();
    CHECK(snap.rounds == 0.0);
    CHECK(snap.df2_rounds == 0.0);
    CHECK(snap.dq_n == 0.0);
    CHECK(snap.df2_dq_n == 0.0);

    // select_block_window falls back to static df2_window when disabled
    const auto res = def.select_block_window(probs, 8, 0.50);
    CHECK(res.status == PolicyStatus::RejectedDisabledByDefault);
    CHECK(!res.used_online_calibration);
    CHECK(res.window == df2_window(probs, 8, 0.50));
    CHECK(res.window == 6);

    // Strict env opt-in parser: ONLY exact "1" enables
    g_mock_env = nullptr;
    CHECK(!is_online_policy_env_enabled(mock_env_lookup));
    g_mock_env = "";
    CHECK(!is_online_policy_env_enabled(mock_env_lookup));
    g_mock_env = "0";
    CHECK(!is_online_policy_env_enabled(mock_env_lookup));
    g_mock_env = "true";
    CHECK(!is_online_policy_env_enabled(mock_env_lookup));
    g_mock_env = "yes";
    CHECK(!is_online_policy_env_enabled(mock_env_lookup));
    g_mock_env = "1 ";
    CHECK(!is_online_policy_env_enabled(mock_env_lookup));
    g_mock_env = "1";
    CHECK(is_online_policy_env_enabled(mock_env_lookup));

    auto env_on = OnlineDraftPolicy::from_env(OnlinePolicyConfig{}, mock_env_lookup);
    CHECK(env_on.enabled());
    CHECK(env_on.check_ready() == PolicyStatus::Ok);

    g_mock_env = nullptr;
    auto env_off = OnlineDraftPolicy::from_env(OnlinePolicyConfig{}, mock_env_lookup);
    CHECK(!env_off.enabled());

    std::printf("[PASS] test_default_off_opt_in_guard\n");
}

void test_gdn_linear_only_guard() {
    CHECK(kGdnRecurrentLayers == 30);
    CHECK(std::fabs(kGdnRecurrentStateMiB - 61.4) < 1e-9);
    CHECK(!kAllowTreeVerifyForGdn);

    CHECK(validate_linear_only_topology(VerifyTopology::LinearChain, 30) == PolicyStatus::Ok);
    CHECK(validate_linear_only_topology(VerifyTopology::TreeVerify, 30) ==
          PolicyStatus::RejectedTreeVerifyOnGdn);
    CHECK(validate_linear_only_topology(VerifyTopology::TreeVerify, 0) ==
          PolicyStatus::RejectedTreeVerifyOnGdn);
    CHECK(validate_linear_only_topology(VerifyTopology::LinearChain, -1) ==
          PolicyStatus::RejectedInvalidInput);

    // Runtime rejection of Tree-Verify on enabled policy
    OnlineDraftPolicy p = make_enabled_policy(8);
    const float probs[7] = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
    CHECK(p.observe_df2_drafts(probs, 8, 7, VerifyTopology::TreeVerify) ==
          PolicyStatus::RejectedTreeVerifyOnGdn);
    CHECK(p.observe_mtp_drafts(probs, 8, 7, VerifyTopology::TreeVerify) ==
          PolicyStatus::RejectedTreeVerifyOnGdn);
    CHECK(p.observe(false, 8, 7, 0, 15.0, 1, VerifyTopology::TreeVerify) ==
          PolicyStatus::RejectedTreeVerifyOnGdn);
    const auto tree_res = p.select_block_window(probs, 8, 0.50, VerifyTopology::TreeVerify);
    CHECK(tree_res.status == PolicyStatus::RejectedTreeVerifyOnGdn);
    CHECK(tree_res.window == 1);
    CHECK(p.rounds() == 0.0 && p.df2_rounds() == 0.0);

    // Config initialized with TreeVerify must be rejected even if enabled=true
    OnlinePolicyConfig bad_cfg;
    bad_cfg.enabled = true;
    bad_cfg.topology = VerifyTopology::TreeVerify;
    OnlineDraftPolicy bad_p(bad_cfg);
    CHECK(bad_p.check_ready() == PolicyStatus::RejectedTreeVerifyOnGdn);
    CHECK(bad_p.select_block_window(probs, 8, 0.50).status ==
          PolicyStatus::RejectedTreeVerifyOnGdn);

    // RequestDrafterBandit also rejects TreeVerify
    RequestDrafterBandit bandit(true);
    bandit.observe(12345ULL, 100, RequestDrafterBandit::Df2, 100, 500.0,
                   VerifyTopology::TreeVerify);
    CHECK(bandit.requests(12345ULL) == 0);
    CHECK(bandit.choose(12345ULL, 100, true, VerifyTopology::TreeVerify) ==
          RequestDrafterBandit::First);

    std::printf("[PASS] test_gdn_linear_only_guard\n");
}

void test_mtp_df2_statistical_separation_and_eb_shrinkage() {
    OnlineDraftPolicy p = make_enabled_policy(8);
    const float hi[7] = {0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f, 0.80f};

    // Cold-start (< 8 block rounds): delegates to df2_window
    const auto cold = p.select_block_window(hi, 8, 0.50);
    CHECK(cold.status == PolicyStatus::Ok);
    CHECK(!cold.used_online_calibration);
    CHECK(cold.window == 6);

    // Train MTP drafts to fail completely (30 rounds, 0 accepted)
    for (int i = 0; i < 30; ++i) {
        CHECK(p.observe_mtp_drafts(hi, 8, 0) == PolicyStatus::Ok);
        CHECK(p.observe(false, 4, 0, 0, 18.0 + 9.0 * 3.0) == PolicyStatus::Ok);
    }

    // MTP calibration drops sharply, while DF2 calibration & tokens remain completely untouched
    CHECK(p.mtp_draft_q_at(0.90f, 0) < 0.25);
    CHECK(p.df2_draft_q_at(0.90f, 0) > 0.60);
    CHECK(p.stats_snapshot().df2_dq_n == 0.0);
    CHECK(p.stats_snapshot().df2_rounds == 0.0);
    CHECK(p.expected_neural_tokens(4) < 1.5);
    CHECK(std::fabs(p.expected_block_tokens(4) - (1.0 + OnlineDraftPolicy::kDf2DraftPrior * 3.0)) <
          1e-9);

    // Commit f6828f7 test: rejection-sampling partial acceptance on DF2 vs high acceptance on MTP
    OnlineDraftPolicy rej = make_enabled_policy(8);
    const float sel_conf[7] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    for (int i = 0; i < 16; ++i) {
        CHECK(rej.observe_df2_drafts(sel_conf, 5, 1) == PolicyStatus::Ok);
        CHECK(rej.observe(false, 5, 1, 0, 14.0 + 3.0 * 4.0, /*draft_steps=*/1) ==
              PolicyStatus::Ok);
        CHECK(rej.observe_mtp_drafts(sel_conf, 5, 4) == PolicyStatus::Ok);
        CHECK(rej.observe(false, 5, 4, 0, 14.0 + 3.0 * 4.0) == PolicyStatus::Ok);
    }
    // Depth 0 accepted 100%, depth 1 rejected 100%, depth 3 unvisited (shrinks to global calib)
    const double q_d0 = rej.df2_draft_q_at(0.85f, 0);
    const double q_d1 = rej.df2_draft_q_at(0.85f, 1);
    const double q_d3 = rej.df2_draft_q_at(0.85f, 3);
    CHECK(q_d0 > 0.75);
    CHECK(q_d1 < 0.30);
    CHECK(q_d3 > q_d1 && q_d3 < q_d0);  // unvisited depth shrinks smoothly between d1 and d0
    // MTP depth 1 stayed high despite 100% DF2 rejections at depth 1
    CHECK(rej.mtp_draft_q_at(0.85f, 1) > 0.75);
    // Expected tokens remain separated
    CHECK(rej.expected_block_tokens(5) < 2.2);
    CHECK(rej.expected_neural_tokens(5) > 4.5);

    std::printf("[PASS] test_mtp_df2_statistical_separation_and_eb_shrinkage\n");
}

void test_cost_steps_and_pava_monotonicity() {
    // Direct weighted PAVA unit test
    {
        const double vals[5] = {10.0, 20.0, 14.0, 18.0, 12.0};
        const double wts[5] = {1.0, 1.0, 3.0, 1.0, 2.0};
        double out[5] = {};
        pava_nondecreasing(vals, wts, 5, out);
        for (int i = 0; i < 4; ++i) {
            CHECK(out[i] <= out[i + 1] + 1e-12);
        }
        CHECK(std::fabs(out[0] - 10.0) < 1e-9);
        // Remaining 4 elements pool to weighted average (20*1 + 14*3 + 18*1 + 12*2) / (1+3+1+2) = 104/7
        const double expected_pool = 104.0 / 7.0;
        for (int i = 1; i < 5; ++i) {
            CHECK(std::fabs(out[i] - expected_pool) < 1e-9);
        }
    }

    // Interleaving 0-step (Copy), 1-step (parallel block), and (t-1)-step (MTP) rounds
    OnlineDraftPolicy mixed = make_enabled_policy(8);
    for (int i = 0; i < 18; ++i) {
        const int t = 2 + (i % 6);
        const double phi = OnlineDraftPolicy::verify_phi(t);
        CHECK(mixed.observe(true, t, t - 1, 16, 10.0 + 2.0 * phi, /*draft_steps=*/0) ==
              PolicyStatus::Ok);
        CHECK(mixed.observe(false, t, t - 1, 0, 10.0 + 3.0 + 2.0 * phi, /*draft_steps=*/1) ==
              PolicyStatus::Ok);
        CHECK(mixed.observe(false, t, t - 1, 0,
                            10.0 + 3.0 * static_cast<double>(t - 1) + 2.0 * phi) ==
              PolicyStatus::Ok);
    }

    for (int t = 1; t < OnlineDraftPolicy::kMaxT; ++t) {
        CHECK(mixed.block_cost_ms(t + 1) >= mixed.block_cost_ms(t) - 1e-12);
        CHECK(mixed.cost_ms(t + 1) >= mixed.cost_ms(t) - 1e-12);
    }
    // 5-step MTP window must be priced materially above 1-step block window at T=6
    CHECK(mixed.cost_ms(6) > mixed.block_cost_ms(6) + 4.0);
    // Tracked EWMA step count at T=6 is between 0 and 5
    CHECK(mixed.tracked_cost_steps(6) > 0.5 && mixed.tracked_cost_steps(6) < 4.5);

    // First-use HIPGraph capture spike protection on newly visited block width
    OnlineDraftPolicy spike = make_enabled_policy(8);
    for (int i = 0; i < 6; ++i) {
        CHECK(spike.observe(false, 4, 3, 0, 14.0, /*draft_steps=*/1) == PolicyStatus::Ok);
    }
    // Inject a massive 200 ms first-use graph capture spike at T=6
    CHECK(spike.observe(false, 6, 5, 0, 200.0, /*draft_steps=*/1) == PolicyStatus::Ok);
    // Clamped initial seed must prevent block_cost_ms(6) from exploding toward 200 ms
    CHECK(spike.block_cost_ms(6) < 35.0);

    // Context bucket transition copies cost_steps_ without corrupting monotonicity
    mixed.set_context(10000);  // bucket 1
    CHECK(mixed.context_bucket() == 1);
    CHECK(mixed.tracked_cost_steps(6) > 0.5);
    for (int t = 1; t < 8; ++t) {
        CHECK(mixed.block_cost_ms(t + 1) >= mixed.block_cost_ms(t) - 1e-12);
    }

    std::printf("[PASS] test_cost_steps_and_pava_monotonicity\n");
}

void test_global_argmax_and_hysteresis() {
    // 1. Cheap verify + high acceptance -> expands past narrow static fallback_conf
    OnlineDraftPolicy fast_gpu = make_enabled_policy(8);
    const float hi12[11] = {0.92f, 0.91f, 0.90f, 0.89f, 0.88f, 0.87f,
                            0.86f, 0.85f, 0.84f, 0.83f, 0.82f};
    for (int i = 0; i < 16; ++i) {
        const int t = 2 + (i % 7);
        CHECK(fast_gpu.observe_df2_drafts(hi12, t, t - 1) == PolicyStatus::Ok);
        CHECK(fast_gpu.observe(false, t, t - 1, 0, 12.0 + 0.55 * static_cast<double>(t - 1),
                               /*draft_steps=*/1) == PolicyStatus::Ok);
    }
    const auto fast_res = fast_gpu.select_block_window(hi12, 12, 0.70);
    CHECK(fast_res.status == PolicyStatus::Ok && fast_res.used_online_calibration);
    CHECK(fast_res.window >= 10);

    // 2. Expensive verify + overconfident selector -> trims wasted tail rows
    OnlineDraftPolicy slow_pcie = make_enabled_policy(8);
    const float hi[7] = {0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f, 0.80f};
    for (int i = 0; i < 24; ++i) {
        const int t = 2 + (i % 7);
        const int acc = (i % 6 == 0) ? 1 : 0;
        CHECK(slow_pcie.observe_df2_drafts(hi, t, acc) == PolicyStatus::Ok);
        CHECK(slow_pcie.observe(false, t, acc, 0, 16.0 + 8.5 * static_cast<double>(t - 1),
                                /*draft_steps=*/1) == PolicyStatus::Ok);
    }
    CHECK(slow_pcie.df2_draft_q_at(0.88f, 0) < 0.30);
    CHECK(slow_pcie.block_window(hi, 8, 0.35) <= 2);

    // 3. Dip-then-Deterministic proposal: global argmax bridges dip to T=4
    OnlineDraftPolicy dip = make_enabled_policy(6);
    const double fixed_blk[6] = {10.0, 16.0, 17.0, 18.0, 28.0, 38.0};
    dip.set_fixed_costs(fixed_blk, 6, 0);
    const float calib_p[5] = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
    for (int i = 0; i < 20; ++i) {
        CHECK(dip.observe_df2_drafts(calib_p, 6, 5) == PolicyStatus::Ok);
    }
    const float dip_p[5] = {0.48f, 0.99f, 0.99f, 0.05f, 0.05f};
    CHECK(dip.block_window(dip_p, 6, 0.70) == 4);

    // 4. Exact 1.5% hysteresis around cold-start df2_window anchor
    // Construct a 2-slot setup where anchor_t = 1 (df2_window with conf=0.95 gives T=1 for p=0.90)
    // and calibrate df2_dq so q(0.90) ~ 1.0 -> E(1) = 1.0, E(2) = 1.0 + q.
    OnlineDraftPolicy hyst = make_enabled_policy(4);
    const float p_unit[3] = {0.90f, 0.0f, 0.0f};
    for (int i = 0; i < 30; ++i) {
        CHECK(hyst.observe_df2_drafts(p_unit, 2, 1) == PolicyStatus::Ok);
    }
    const double q0 = hyst.df2_draft_q_at(0.90f, 0);
    const double e2 = 1.0 + q0;
    // Anchor is T=1 with c1 = 10.0 (rate1 = 0.1).
    // For T=2 to have +1.0% rate (below 1.5% hysteresis): rate2 = 0.101 => c2 = e2 / 0.101
    {
        const double costs_below[4] = {10.0, e2 / 0.101, 50.0, 60.0};
        hyst.set_fixed_costs(costs_below, 4, 0);
        CHECK(hyst.block_window(p_unit, 4, 0.95) == 1);  // stays at anchor due to 1.5% hysteresis
    }
    // For T=2 to have +2.0% rate (above 1.5% hysteresis): rate2 = 0.102 => c2 = e2 / 0.102
    {
        const double costs_above[4] = {10.0, e2 / 0.102, 50.0, 60.0};
        hyst.set_fixed_costs(costs_above, 4, 0);
        CHECK(hyst.block_window(p_unit, 4, 0.95) == 2);  // switches once > 1.5% better
    }

    std::printf("[PASS] test_global_argmax_and_hysteresis\n");
}

void test_bandit_switch_and_edge_cases() {
    // RequestDrafterBandit
    std::vector<std::int64_t> a(40), b(40);
    for (int i = 0; i < 40; ++i) {
        a[static_cast<std::size_t>(i)] = 100 + i * 7;
        b[static_cast<std::size_t>(i)] = 9000 + i * 7;
    }
    const auto ka = RequestDrafterBandit::kind_of(a.data(), static_cast<std::int64_t>(a.size()));
    const auto kb = RequestDrafterBandit::kind_of(b.data(), static_cast<std::int64_t>(b.size()));
    CHECK(ka != kb);

    RequestDrafterBandit bandit_off;  // default OFF
    CHECK(!bandit_off.enabled());
    CHECK(bandit_off.choose(ka, 100, true) == RequestDrafterBandit::Mtp);

    RequestDrafterBandit bandit(true);
    CHECK(bandit.choose(ka, 100, true) == RequestDrafterBandit::Mtp);
    bandit.observe(ka, 100, RequestDrafterBandit::Mtp, 100, 1000.0);
    bandit.observe(ka, 100, RequestDrafterBandit::Mtp, 100, 1000.0);
    CHECK(bandit.choose(ka, 100, true) == RequestDrafterBandit::Df2);
    bandit.observe(ka, 100, RequestDrafterBandit::Df2, 100, 500.0);
    bandit.observe(ka, 100, RequestDrafterBandit::Df2, 100, 500.0);
    CHECK(bandit.choose(ka, 100, true) == RequestDrafterBandit::Df2);
    // Short request (< 48 tokens) teaches nothing
    bandit.observe(kb, 100, RequestDrafterBandit::Df2, 10, 100.0);
    CHECK(bandit.tps(kb, 100, RequestDrafterBandit::Df2) == 0.0);

    // IntraRequestHybridSwitch (dense exponential backoff 8 -> 16 -> 32)
    IntraRequestHybridSwitch sw(true);
    sw.reset(true, /*is_moe=*/false, 2.0);
    for (int i = 0; i < 8 && sw.pick_df2(); ++i) sw.observe_df2(0);
    CHECK(!sw.using_df2());
    CHECK(sw.stats().switches_to_mtp == 1);
    for (int i = 0; i < 8; ++i) {
        CHECK(!sw.pick_df2());
        sw.observe_mtp();
    }
    CHECK(sw.pick_df2());  // reprobe triggered after 8 MTP steps
    sw.observe_df2(0);     // failed reprobe -> backoff to 16
    CHECK(!sw.using_df2() && sw.gap() == 16);

    // Adversarial edge cases: NaN/Inf/nullptr/out-of-bounds
    OnlineDraftPolicy edge = make_enabled_policy(8);
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const float weird[4] = {nan_v, inf_v, -0.5f, 2.5f};
    CHECK(df2_window(nullptr, 8, 0.5) == 8);
    CHECK(df2_window(weird, 0, 0.5) == 1);
    CHECK(df2_window(weird, 5, 0.5) == 1);  // NaN clamped to 0.0
    CHECK(edge.observe_df2_drafts(nullptr, 8, 2) == PolicyStatus::RejectedInvalidInput);
    CHECK(edge.observe_df2_drafts(weird, 1, 0) == PolicyStatus::RejectedInvalidInput);
    CHECK(edge.observe_df2_drafts(weird, 5, -3) == PolicyStatus::Ok);
    CHECK(edge.observe(false, 99, -5, -1, std::numeric_limits<double>::quiet_NaN(), 1) ==
          PolicyStatus::Ok);
    CHECK(std::isfinite(edge.df2_draft_q_at(nan_v, 0)));
    CHECK(std::isfinite(edge.df2_draft_q_at(inf_v, 99)));
    CHECK(std::isfinite(edge.block_cost_ms(16)));
    CHECK(edge.block_window(nullptr, 8, 0.5) == 1);
    CHECK(edge.block_window(weird, 0, 0.5) == 1);
    CHECK(df2_default_conf(15000) == 0.35);
    CHECK(df2_default_conf(8000) == 0.50);
    CHECK(df2_default_conf(4000) == 0.70);
    CHECK(df2_default_conf(1000) == 0.80);

    std::printf("[PASS] test_bandit_switch_and_edge_cases\n");
}

}  // namespace

int main() {
    test_default_off_opt_in_guard();
    test_gdn_linear_only_guard();
    test_mtp_df2_statistical_separation_and_eb_shrinkage();
    test_cost_steps_and_pava_monotonicity();
    test_global_argmax_and_hysteresis();
    test_bandit_switch_and_edge_cases();
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL_FAILURES=%d\n", g_failures);
        return 1;
    }
    std::printf("ALL_TESTS_PASSED (6/6)\n");
    return 0;
}
"""


def _compiler_supports_sanitizers(gpp: str | None) -> bool:
    if not gpp:
        return False
    with tempfile.TemporaryDirectory(prefix="strata_san_probe_") as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        src = pathlib.Path(tmpdir) / "probe.cpp"
        binary = pathlib.Path(tmpdir) / f"probe{ext}"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                str(src),
                "-o",
                str(binary),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([str(binary)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


def _compile_and_run(gpp: str, extra_flags: list[str], tag: str) -> Dict[str, object]:
    include_dir = REPO_ROOT / "engine" / "include"
    with tempfile.TemporaryDirectory(prefix=f"strata_dp_{tag}_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ext = ".exe" if os.name == "nt" else ""
        src_file = tmp / f"test_drafter_policy_{tag}.cpp"
        bin_file = tmp / f"test_drafter_policy_{tag}{ext}"
        src_file.write_text(CPP_TEST_SOURCE, encoding="utf-8")

        cmd = [
            gpp,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            *extra_flags,
            f"-I{include_dir}",
            str(src_file),
            "-o",
            str(bin_file),
        ]
        compile_proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        run_proc = None
        if compile_proc.returncode == 0:
            run_proc = subprocess.run([str(bin_file)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return {"compile_proc": compile_proc, "run_proc": run_proc}


class TestXeStrataDrafterPolicyOnline(unittest.TestCase):
    gpp: Optional[str] = None
    o2_build: Optional[Dict[str, object]] = None
    sanitizer_build: Optional[Dict[str, object]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        if cls.gpp:
            cls.o2_build = _compile_and_run(cls.gpp, ["-O2"], "o2")
            if _compiler_supports_sanitizers(cls.gpp):
                cls.sanitizer_build = _compile_and_run(
                    cls.gpp, ["-O1", "-g", "-fsanitize=address,undefined"], "asan_ubsan"
                )

    def _require_o2(self) -> Dict[str, object]:
        if not self.gpp or self.o2_build is None:
            self.skipTest("g++ not available on this host")
        return self.o2_build

    def _require_sanitizer(self) -> Dict[str, object]:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if self.sanitizer_build is None:
            self.skipTest("ASan/UBSan not supported by host g++")
        return self.sanitizer_build

    def test_header_exists(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Expected header at {HEADER_PATH}")

    def test_o2_compiles_with_zero_warnings_and_passes(self) -> None:
        o2_build = self._require_o2()
        compile_proc = o2_build["compile_proc"]
        run_proc = o2_build["run_proc"]
        self.assertIsInstance(compile_proc, subprocess.CompletedProcess)
        assert isinstance(compile_proc, subprocess.CompletedProcess)
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"O2 compile failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(compile_proc.stderr.strip(), "", f"Unexpected O2 warnings:\n{compile_proc.stderr}")
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(
            run_proc.returncode,
            0,
            f"O2 run failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("ALL_TESTS_PASSED (6/6)", run_proc.stdout)

    def test_asan_ubsan_compiles_with_zero_warnings(self) -> None:
        sanitizer_build = self._require_sanitizer()
        compile_proc = sanitizer_build["compile_proc"]
        self.assertIsInstance(compile_proc, subprocess.CompletedProcess)
        assert isinstance(compile_proc, subprocess.CompletedProcess)
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"ASan/UBSan compile failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"Unexpected ASan/UBSan warnings:\n{compile_proc.stderr}",
        )

    def test_default_off_and_linear_only_gdn_invariants(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(
            run_proc.returncode,
            0,
            f"ASan/UBSan run failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("[PASS] test_default_off_opt_in_guard", run_proc.stdout)
        self.assertIn("[PASS] test_gdn_linear_only_guard", run_proc.stdout)

    def test_mtp_df2_separation_and_empirical_bayes_shrinkage(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_mtp_df2_statistical_separation_and_eb_shrinkage", run_proc.stdout)

    def test_cost_steps_pava_monotonicity_and_global_hysteresis(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_cost_steps_and_pava_monotonicity", run_proc.stdout)
        self.assertIn("[PASS] test_global_argmax_and_hysteresis", run_proc.stdout)

    def test_bandit_switch_and_adversarial_edge_cases(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_bandit_switch_and_edge_cases", run_proc.stdout)
        self.assertIn("ALL_TESTS_PASSED (6/6)", run_proc.stdout)


if __name__ == "__main__":
    unittest.main()
