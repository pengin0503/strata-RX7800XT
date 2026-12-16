#include "strata/spec/r21_residual_delta_gate.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using strata::spec::EntropyDraftShortlistGate;
using strata::spec::KillSwitchReason;
using strata::spec::ResidualDeltaGate;
using strata::spec::TrackBConfig;
using strata::spec::kDefaultFullVocabSize;

int g_failures = 0;
int g_assertions = 0;

void check(bool cond, const char* msg) {
    ++g_assertions;
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

void test_default_off_noop() {
    TrackBConfig default_cfg{};
    check(!default_cfg.enable_track_b_opt_in, "default enable_track_b_opt_in must be false");
    check(!default_cfg.enable_residual_delta_gate, "default enable_residual_delta_gate must be false");
    check(!default_cfg.enable_entropy_shortlist_gate, "default enable_entropy_shortlist_gate must be false");
    check(default_cfg.full_vocab_size == 248320u, "default full_vocab_size must be 248320");

    default_cfg.num_layers = 36;
    ResidualDeltaGate rdg(default_cfg);
    EntropyDraftShortlistGate edsg(default_cfg);

    const std::vector<float> h(64, 1.0f);
    const std::vector<float> zero_delta(64, 0.0f);

    const auto d1 = rdg.evaluate(10, h, zero_delta);
    check(!d1.permit_moe_ffn_bypass, "default-OFF residual gate must never permit bypass");
    check(d1.reason == ResidualDeltaGate::BlockReason::TrackBDisabled,
          "default-OFF residual gate reason must be TrackBDisabled");

    const auto s1 = edsg.select_from_entropy(0.05f);
    check(s1.shortlist_size == kDefaultFullVocabSize, "default-OFF shortlist must return 248320");
    check(s1.is_full_vocab_fallback, "default-OFF shortlist must mark full vocab fallback");
    check(s1.reason == EntropyDraftShortlistGate::DecisionReason::TrackBDisabled,
          "default-OFF shortlist reason must be TrackBDisabled");

    // Master Track B opt-in enabled, individual gates still default-OFF.
    TrackBConfig partial_cfg{};
    partial_cfg.num_layers = 36;
    partial_cfg.enable_track_b_opt_in = true;
    ResidualDeltaGate rdg_partial(partial_cfg);
    EntropyDraftShortlistGate edsg_partial(partial_cfg);

    const auto d2 = rdg_partial.evaluate(10, h, zero_delta);
    check(!d2.permit_moe_ffn_bypass, "sub-gate OFF must block bypass");
    check(d2.reason == ResidualDeltaGate::BlockReason::GateDisabled,
          "sub-gate OFF reason must be GateDisabled");

    const auto s2 = edsg_partial.select_from_entropy(0.05f);
    check(s2.shortlist_size == kDefaultFullVocabSize, "sub-gate OFF shortlist must return 248320");
    check(s2.reason == EntropyDraftShortlistGate::DecisionReason::GateDisabled,
          "sub-gate OFF shortlist reason must be GateDisabled");
}

void test_anchor_and_qsa_layer_protection() {
    TrackBConfig cfg{};
    cfg.enable_track_b_opt_in = true;
    cfg.enable_residual_delta_gate = true;
    cfg.num_layers = 36;
    // Intentionally set prefix/suffix to 0 to verify hard floor of first/last anchor protection.
    cfg.anchor_prefix_layers = 0;
    cfg.anchor_suffix_layers = 0;
    cfg.saturation_threshold = 0.03f;
    cfg.min_consecutive_saturated_steps = 2;
    cfg.max_consecutive_bypassed_layers = 1;

    ResidualDeltaGate gate(cfg);
    // Mark QSA attention layers (e.g. every 8th layer: 7, 15, 23, 31).
    for (std::uint32_t qsa : {7u, 15u, 23u, 31u}) {
        gate.mark_qsa_layer(qsa);
    }

    check(gate.is_protected_layer(0), "layer 0 must be hard-protected as anchor");
    check(gate.is_protected_layer(35), "last layer must be hard-protected as anchor");
    check(gate.is_protected_layer(7), "QSA layer 7 must be protected");
    check(gate.is_protected_layer(15), "QSA layer 15 must be protected");
    check(!gate.is_protected_layer(10), "deep MoE layer 10 should be eligible");

    const std::vector<float> h(64, 1.0f);
    const std::vector<float> tiny_delta(64, 0.005f);  // rel norm ~0.005 < 0.03

    // First and last layers remain strictly blocked even across repeated saturated observations.
    for (int step = 0; step < 3; ++step) {
        gate.begin_token_step();
        const auto d_first = gate.evaluate(0, h, tiny_delta);
        check(!d_first.permit_moe_ffn_bypass, "layer 0 must never bypass");
        check(d_first.reason == ResidualDeltaGate::BlockReason::AnchorLayerProtected,
              "layer 0 block reason must be AnchorLayerProtected");

        const auto d_last = gate.evaluate(35, h, tiny_delta);
        check(!d_last.permit_moe_ffn_bypass, "last layer must never bypass");
        check(d_last.reason == ResidualDeltaGate::BlockReason::AnchorLayerProtected,
              "last layer block reason must be AnchorLayerProtected");

        const auto d_qsa = gate.evaluate(15, h, tiny_delta);
        check(!d_qsa.permit_moe_ffn_bypass, "QSA layer must never bypass");
        check(d_qsa.reason == ResidualDeltaGate::BlockReason::QsaLayerProtected,
              "QSA block reason must be QsaLayerProtected");
    }

    // Deep candidate MoE layers (10, 11): verify hysteresis (2 consecutive steps) and consecutive-layer cap.
    gate.begin_token_step();
    const auto d10_s1 = gate.evaluate(10, h, tiny_delta);
    check(!d10_s1.permit_moe_ffn_bypass, "step 1 must wait for consecutive saturation hysteresis");
    check(d10_s1.reason == ResidualDeltaGate::BlockReason::InsufficientConsecutiveSaturation,
          "step 1 reason must be InsufficientConsecutiveSaturation");
    const auto d11_s1 = gate.evaluate(11, h, tiny_delta);
    check(!d11_s1.permit_moe_ffn_bypass, "layer 11 step 1 must also wait");

    gate.begin_token_step();
    const auto d10_s2 = gate.evaluate(10, h, tiny_delta);
    check(d10_s2.permit_moe_ffn_bypass, "layer 10 step 2 should permit bypass");
    check(d10_s2.reason == ResidualDeltaGate::BlockReason::Allowed,
          "layer 10 step 2 reason must be Allowed");

    const auto d11_s2 = gate.evaluate(11, h, tiny_delta);
    check(!d11_s2.permit_moe_ffn_bypass, "adjacent layer 11 must be blocked by consecutive bypass cap");
    check(d11_s2.reason == ResidualDeltaGate::BlockReason::ConsecutiveLayerBypassCap,
          "adjacent layer 11 reason must be ConsecutiveLayerBypassCap");

    const auto* st10 = gate.layer_stats(10);
    check(st10 != nullptr && st10->total_bypasses == 1u && st10->total_observations == 2u,
          "layer 10 telemetry must match 2 observations and 1 bypass");
}

void test_kill_switch_rollback() {
    TrackBConfig cfg{};
    cfg.enable_track_b_opt_in = true;
    cfg.enable_residual_delta_gate = true;
    cfg.enable_entropy_shortlist_gate = true;
    cfg.num_layers = 24;
    cfg.min_consecutive_saturated_steps = 1;
    cfg.max_kld_budget = 0.015f;

    ResidualDeltaGate rdg(cfg);
    EntropyDraftShortlistGate edsg(cfg);

    // Baseline within budget: bypass allowed & shortlist active.
    rdg.report_kld(0.010f);
    edsg.report_kld(0.010f);
    rdg.begin_token_step();
    const auto ok_rdg = rdg.evaluate_from_norms(10, 10.0f, 0.05f);
    check(ok_rdg.permit_moe_ffn_bypass, "within KLD budget should allow bypass");
    const auto ok_edsg = edsg.select_from_entropy(0.20f);
    check(ok_edsg.shortlist_size == cfg.k_short_low, "within KLD budget should use low-entropy shortlist");

    // 1) KLD budget breach trips kill-switch.
    rdg.report_kld(0.020f);
    edsg.report_kld(0.020f);
    check(rdg.kill_switch_tripped(), "KLD breach must trip residual gate kill-switch");
    check(rdg.kill_switch_reason() == KillSwitchReason::KldBudgetExceeded,
          "residual gate kill-switch reason must be KldBudgetExceeded");
    check(edsg.kill_switch_tripped(), "KLD breach must trip shortlist gate kill-switch");

    rdg.begin_token_step();
    const auto tripped_rdg = rdg.evaluate_from_norms(10, 10.0f, 0.01f);
    check(!tripped_rdg.permit_moe_ffn_bypass, "tripped kill-switch must block bypass");
    check(tripped_rdg.reason == ResidualDeltaGate::BlockReason::KillSwitchTripped,
          "tripped residual gate reason must be KillSwitchTripped");

    const auto tripped_edsg = edsg.select_from_entropy(0.10f);
    check(tripped_edsg.shortlist_size == kDefaultFullVocabSize,
          "tripped shortlist gate must roll back to full 248320 vocab");
    check(tripped_edsg.is_full_vocab_fallback,
          "tripped shortlist gate must flag full vocab fallback");

    // Reporting a lower KLD does NOT auto-clear latched kill-switch.
    rdg.report_kld(0.001f);
    check(rdg.kill_switch_tripped(), "kill-switch must stay latched until explicit revalidation reset");

    // Explicit reset after revalidation restores operation, then Needle failure trips again.
    rdg.reset_kill_switch_after_revalidation();
    edsg.reset_kill_switch_after_revalidation();
    check(!rdg.kill_switch_tripped(), "explicit reset should clear kill-switch");

    rdg.report_needle_check(false);
    edsg.report_needle_check(false);
    check(rdg.kill_switch_tripped() && rdg.kill_switch_reason() == KillSwitchReason::NeedleCheckFailed,
          "Needle failure must trip residual gate kill-switch");
    check(edsg.kill_switch_tripped() && edsg.kill_switch_reason() == KillSwitchReason::NeedleCheckFailed,
          "Needle failure must trip shortlist gate kill-switch");

    rdg.begin_token_step();
    check(!rdg.evaluate_from_norms(10, 10.0f, 0.01f).permit_moe_ffn_bypass,
          "Needle-tripped residual gate must block bypass");
    check(edsg.select_from_entropy(0.10f).shortlist_size == kDefaultFullVocabSize,
          "Needle-tripped shortlist gate must fall back to full 248320 vocab");
}

void test_entropy_shortlist_tiers_and_fallback() {
    TrackBConfig cfg{};
    cfg.enable_track_b_opt_in = true;
    cfg.enable_entropy_shortlist_gate = true;
    cfg.full_vocab_size = 248320u;
    cfg.low_entropy_threshold = 0.50f;
    cfg.mid_entropy_threshold = 1.50f;
    cfg.high_entropy_fallback_threshold = 2.50f;
    cfg.k_short_low = 256u;
    cfg.k_short_mid = 1024u;
    cfg.k_short_high = 4096u;

    EntropyDraftShortlistGate gate(cfg);

    // Peaked logits -> near-zero entropy -> TierLowEntropy (256).
    std::vector<float> peaked(64, -12.0f);
    peaked[0] = 12.0f;
    const auto d_low = gate.select_from_logits(peaked);
    check(d_low.shortlist_size == 256u && !d_low.is_full_vocab_fallback,
          "peaked logits must select k_short_low (256)");
    check(d_low.reason == EntropyDraftShortlistGate::DecisionReason::TierLowEntropy,
          "peaked logits reason must be TierLowEntropy");

    // Moderate entropy -> TierMidEntropy (1024).
    const auto d_mid = gate.select_from_entropy(1.00f);
    check(d_mid.shortlist_size == 1024u && !d_mid.is_full_vocab_fallback,
          "mid entropy must select k_short_mid (1024)");
    check(d_mid.reason == EntropyDraftShortlistGate::DecisionReason::TierMidEntropy,
          "mid entropy reason must be TierMidEntropy");

    // Higher-but-bounded entropy -> TierHighEntropy (4096).
    const auto d_high = gate.select_from_entropy(2.00f);
    check(d_high.shortlist_size == 4096u && !d_high.is_full_vocab_fallback,
          "bounded high entropy must select k_short_high (4096)");
    check(d_high.reason == EntropyDraftShortlistGate::DecisionReason::TierHighEntropy,
          "bounded high entropy reason must be TierHighEntropy");

    // Flat logits over 64 tokens -> entropy = ln(64) ~= 4.15888 > 2.50 -> full 248320 fallback.
    const std::vector<float> uniform(64, 0.0f);
    const auto d_full = gate.select_from_logits(uniform);
    check(std::fabs(d_full.entropy_nats - std::log(64.0f)) < 1e-4f,
          "uniform(64) entropy must match ln(64)");
    check(d_full.shortlist_size == 248320u && d_full.is_full_vocab_fallback,
          "high entropy must fall back to full 248320 vocab");
    check(d_full.reason == EntropyDraftShortlistGate::DecisionReason::HighEntropyFullFallback,
          "high entropy reason must be HighEntropyFullFallback");

    // Non-finite logits -> full 248320 fallback + kill-switch trip.
    std::vector<float> bad_logits = {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f};
    const auto d_nan = gate.select_from_logits(bad_logits);
    check(d_nan.shortlist_size == 248320u && d_nan.is_full_vocab_fallback,
          "NaN logits must fall back to full 248320 vocab");
    check(gate.kill_switch_tripped() && gate.kill_switch_reason() == KillSwitchReason::NonFiniteMetric,
          "NaN logits must trip kill-switch with NonFiniteMetric");
}

void test_relative_residual_norm_math() {
    const std::vector<float> h = {3.0f, 4.0f};      // ||h||_2 = 5.0
    const std::vector<float> d = {0.06f, 0.08f};    // ||d||_2 = 0.1
    const float rel = ResidualDeltaGate::compute_relative_residual_norm(h, d, 1e-6f);
    const float expected = 0.1f / (5.0f + 1e-6f);
    check(std::fabs(rel - expected) < 1e-6f, "relative residual norm formula must match ||d||_2 / (||h||_2 + eps)");

    const std::vector<float> bad_h = {1.0f, std::numeric_limits<float>::infinity()};
    const float bad_rel = ResidualDeltaGate::compute_relative_residual_norm(bad_h, d, 1e-6f);
    check(std::isnan(bad_rel), "non-finite input must return NaN");
}

}  // namespace

int main() {
    test_default_off_noop();
    test_anchor_and_qsa_layer_protection();
    test_kill_switch_rollback();
    test_entropy_shortlist_tiers_and_fallback();
    test_relative_residual_norm_math();

    if (g_failures == 0) {
        std::cout << "PASS: r21_residual_delta_gate_test (" << g_assertions
                  << " assertions, 0 failures)\n";
        return 0;
    }
    std::cerr << "FAIL: r21_residual_delta_gate_test (" << g_failures
              << " failures out of " << g_assertions << " assertions)\n";
    return 1;
}
