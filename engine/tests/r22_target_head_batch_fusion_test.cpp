#include "strata/kernels/r22_target_head_batch_fusion.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels::r22;

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg)        \
                      << std::endl;                                                       \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (false)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void test_default_off_and_runtime_env() {
    // Default config must be OFF.
    TargetHeadBatchFuseConfig default_cfg{};
    CHECK(!default_cfg.enabled, "Default TargetHeadBatchFuseConfig must be disabled (default-OFF)");

    // Runtime env parsing without static caching.
    set_env_var(kTargetHeadBatchFuseEnvVar, nullptr);
    CHECK(!read_target_head_batch_fuse_env(), "Unset env var must default to false");

    set_env_var(kTargetHeadBatchFuseEnvVar, "0");
    CHECK(!read_target_head_batch_fuse_env(), "Env=0 must be false");

    set_env_var(kTargetHeadBatchFuseEnvVar, "false");
    CHECK(!read_target_head_batch_fuse_env(), "Env=false must be false");

    set_env_var(kTargetHeadBatchFuseEnvVar, "off");
    CHECK(!read_target_head_batch_fuse_env(), "Env=off must be false");

    set_env_var(kTargetHeadBatchFuseEnvVar, "invalid_value");
    CHECK(!read_target_head_batch_fuse_env(), "Invalid env string must be false");

    set_env_var(kTargetHeadBatchFuseEnvVar, "1");
    CHECK(read_target_head_batch_fuse_env(), "Env=1 must be true");

    set_env_var(kTargetHeadBatchFuseEnvVar, "TRUE");
    CHECK(read_target_head_batch_fuse_env(), "Env=TRUE must be true");

    set_env_var(kTargetHeadBatchFuseEnvVar, "On");
    CHECK(read_target_head_batch_fuse_env(), "Env=On must be true");

    set_env_var(kTargetHeadBatchFuseEnvVar, "yes");
    CHECK(read_target_head_batch_fuse_env(), "Env=yes must be true");

    // Verify dynamic re-read (proves no static-const env caching).
    set_env_var(kTargetHeadBatchFuseEnvVar, "0");
    CHECK(!TargetHeadBatchFuseConfig::from_env().enabled,
          "from_env() must reflect live env change back to 0");
    set_env_var(kTargetHeadBatchFuseEnvVar, nullptr);

    // Disabled config must reject execution cleanly.
    std::vector<float> w(64u * 8u, 0.25f);
    std::vector<float> h(8u, 1.0f);
    std::vector<std::uint32_t> draft{0u};
    const auto idx = TargetHeadBlockNormIndex::build_from_weights(w.data(), 64u, 8u);
    TargetHeadBatchVerifyResult out{};
    CHECK(!TargetHeadBatchFuser::execute(w.data(), idx, h.data(), 1u, draft, default_cfg, out),
          "Disabled config must refuse execution");

    // Invalid batch sizes T=0 and T=7 must be rejected even when enabled.
    TargetHeadBatchFuseConfig enabled_cfg{};
    enabled_cfg.enabled = true;
    CHECK(!TargetHeadBatchFuser::execute(w.data(), idx, h.data(), 0u, draft, enabled_cfg, out),
          "T=0 must be rejected");
    CHECK(!TargetHeadBatchFuser::execute(w.data(), idx, h.data(), 7u, draft, enabled_cfg, out),
          "T=7 (> kMaxDraftBatch) must be rejected");
}

void test_tie_breaking_and_nonfinite_fallback() {
    constexpr std::uint32_t V = 1024u;
    constexpr std::uint32_t K = 16u;
    std::vector<float> w(static_cast<std::size_t>(V) * K, 0.0f);
    std::vector<float> h(static_cast<std::size_t>(2u) * K, 1.0f);

    // Plant exact ties across different Wave32 lanes (lanes 19, 3, 27 -> lowest ID 35 wins).
    for (std::uint32_t k = 0u; k < K; ++k) {
        w[static_cast<std::size_t>(531u) * K + k] = 2.0f;  // lane 19
        w[static_cast<std::size_t>(35u) * K + k] = 2.0f;   // lane 3  (lowest ID)
        w[static_cast<std::size_t>(923u) * K + k] = 2.0f;  // lane 27
    }

    const auto idx = TargetHeadBlockNormIndex::build_from_weights(w.data(), V, K);
    std::vector<std::uint32_t> draft{531u, 35u};

    TargetHeadBatchVerifyResult ref{};
    CHECK(execute_unfused_reference(w.data(), V, K, h.data(), 2u, draft, ref),
          "Reference tie-break execution failed");

    for (auto mode : {TargetHeadFusionMode::GreedyVerifyEarlyExit,
                      TargetHeadFusionMode::OnlineLseFullVocab}) {
        TargetHeadBatchFuseConfig cfg{};
        cfg.enabled = true;
        cfg.mode = mode;
        TargetHeadBatchVerifyResult fused{};
        CHECK(TargetHeadBatchFuser::execute(w.data(), idx, h.data(), 2u, draft, cfg, fused),
              "Fused tie-break execution failed");
        for (std::uint32_t t = 0u; t < 2u; ++t) {
            CHECK(fused.tokens[t].argmax_id == 35u, "Exact tie must pick strictly lowest token_id");
            CHECK(fused.tokens[t].argmax_id == ref.tokens[t].argmax_id,
                  "Tie-break argmax must match reference");
            CHECK(fused.tokens[t].max_logit == ref.tokens[t].max_logit,
                  "Tie-break max logit must be bit-exact");
        }
    }

    // Non-finite test: inject NaN into a weight row and verify sticky guard + fallback parity.
    w[static_cast<std::size_t>(700u) * K + 3u] = std::numeric_limits<float>::quiet_NaN();
    const auto nan_idx = TargetHeadBlockNormIndex::build_from_weights(w.data(), V, K);

    TargetHeadBatchVerifyResult nan_ref{};
    CHECK(execute_unfused_reference(w.data(), V, K, h.data(), 2u, draft, nan_ref),
          "Reference NaN execution failed");

    TargetHeadBatchFuseConfig nan_cfg{};
    nan_cfg.enabled = true;
    nan_cfg.mode = TargetHeadFusionMode::GreedyVerifyEarlyExit;
    TargetHeadBatchVerifyResult nan_fused{};
    CHECK(TargetHeadBatchFuser::execute(w.data(), nan_idx, h.data(), 2u, draft, nan_cfg, nan_fused),
          "Fused NaN execution failed");
    CHECK(nan_fused.accounting.nonfinite_fallback_triggered,
          "NaN weight row must trigger exact nonfinite fallback");
    for (std::uint32_t t = 0u; t < 2u; ++t) {
        CHECK(nan_fused.tokens[t].nonfinite_guard == 1u, "Sticky nonfinite_guard must be 1");
        CHECK(nan_fused.tokens[t].argmax_id == nan_ref.tokens[t].argmax_id,
              "NaN fallback argmax must match reference");
        CHECK(nan_fused.tokens[t].max_logit == nan_ref.tokens[t].max_logit,
              "NaN fallback max logit must be bit-exact");
    }
}

void test_full_vocab_95324_parity_and_metrics() {
    // Full target vocabulary (V = 95,324) with K = 32 on host for fast verification,
    // while bandwidth accounting uses the exact Q6_K row width (1,680 B @ K = 2,048).
    constexpr std::uint32_t V = kTargetVocabSize;  // 95,324
    constexpr std::uint32_t K = 32u;

    std::mt19937 rng(20261216u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> weights(static_cast<std::size_t>(V) * K);

    // Realistic heavy-tailed block norm profile (mirrors LLM output head embeddings where
    // a small fraction of token blocks have high norm and the long tail has moderate/lower norm).
    const std::uint32_t num_blocks = (V + kBlockRows - 1u) / kBlockRows;
    for (std::uint32_t b = 0u; b < num_blocks; ++b) {
        const std::uint32_t row_begin = b * kBlockRows;
        const std::uint32_t row_end = std::min(row_begin + kBlockRows, V);
        // Block norm scale decays smoothly from ~1.0 down to ~0.18 across blocks.
        const float frac = static_cast<float>(b) / static_cast<float>(num_blocks);
        const float block_scale = 0.18f + 0.82f * std::exp(-4.5f * frac);
        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            float* row = weights.data() + static_cast<std::size_t>(r) * K;
            double sq = 0.0;
            for (std::uint32_t k = 0u; k < K; ++k) {
                const float v = dist(rng);
                row[k] = v;
                sq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv = block_scale / static_cast<float>(std::sqrt(sq));
            for (std::uint32_t k = 0u; k < K; ++k) {
                row[k] *= inv;
            }
        }
    }

    const auto norm_index = TargetHeadBlockNormIndex::build_from_weights(weights.data(), V, K);
    CHECK(norm_index.valid(), "Full-vocab norm index must be valid");
    CHECK(norm_index.num_blocks == kTargetBlocks, "Expected 373 blocks for vocab=95,324");
    CHECK(norm_index.num_superblocks == kTargetSuperblocks,
          "Expected 94 superblocks for vocab=95,324");

    // Prepare 6 realistic speculative draft hidden vectors aligned with top candidate rows
    // (simulating high-confidence target predictions with occasional draft mismatch).
    const std::array<std::uint32_t, kMaxDraftBatch> planted_winners = {
        17u, 412u, 1029u, 2500u, 89u, 6144u};
    const std::array<std::uint32_t, kMaxDraftBatch> draft_candidates = {
        17u, 412u, 1029u, 9999u, 89u, 6144u};  // token 3 is a draft miss

    std::vector<float> hidden_all(static_cast<std::size_t>(kMaxDraftBatch) * K);
    for (std::uint32_t t = 0u; t < kMaxDraftBatch; ++t) {
        const float* win_row =
            weights.data() + static_cast<std::size_t>(planted_winners[t]) * K;
        float* h_t = hidden_all.data() + static_cast<std::size_t>(t) * K;
        for (std::uint32_t k = 0u; k < K; ++k) {
            h_t[k] = 12.0f * win_row[k] + 0.08f * dist(rng);
        }
    }

    std::cout << "=== R22 Lane 01 Verified Full-Vocab Parity & Bandwidth Metrics (V=95,324, Q6_K K=2048) ===\n";
    std::cout << "LDS staging per Wave32: " << sizeof(Wave32BatchHeadLdsStaging)
              << " B (alignof=" << alignof(Wave32BatchHeadLdsStaging) << ")\n";
    std::cout << "Norm metadata footprint: " << norm_index.metadata_bytes() << " B ("
              << norm_index.num_blocks << " blocks, " << norm_index.num_superblocks
              << " superblocks)\n\n";

    constexpr std::array<std::uint32_t, 4> kTestBatches = {1u, 3u, 4u, 6u};

    for (const std::uint32_t T : kTestBatches) {
        std::span<const std::uint32_t> draft_span(draft_candidates.data(), T);

        TargetHeadBatchVerifyResult ref{};
        CHECK(execute_unfused_reference(weights.data(), V, K, hidden_all.data(), T, draft_span,
                                        ref, kQ6KRowBytes),
              "Unfused reference failed");

        // 1. Online Log-Sum-Exp Full-Vocab Fusion
        TargetHeadBatchFuseConfig lse_cfg{};
        lse_cfg.enabled = true;
        lse_cfg.mode = TargetHeadFusionMode::OnlineLseFullVocab;
        lse_cfg.weight_row_bytes = kQ6KRowBytes;

        TargetHeadBatchVerifyResult lse_out{};
        CHECK(TargetHeadBatchFuser::execute(weights.data(), norm_index, hidden_all.data(), T,
                                            draft_span, lse_cfg, lse_out),
              "OnlineLseFullVocab execution failed");

        double max_lse_err = 0.0;
        double max_draft_lp_err = 0.0;
        double max_delta_kld = 0.0;
        std::uint32_t lse_argmax_mismatches = 0u;
        float lse_max_logit_err = 0.0f;

        for (std::uint32_t t = 0u; t < T; ++t) {
            const auto& r = ref.tokens[t];
            const auto& f = lse_out.tokens[t];
            if (f.argmax_id != r.argmax_id) {
                ++lse_argmax_mismatches;
            }
            const float logit_err = std::fabs(f.max_logit - r.max_logit);
            if (logit_err > lse_max_logit_err) {
                lse_max_logit_err = logit_err;
            }
            const double lse_err = std::fabs(f.log_sum_exp - r.log_sum_exp);
            if (lse_err > max_lse_err) {
                max_lse_err = lse_err;
            }
            const double lp_err = std::fabs(f.draft_log_prob - r.draft_log_prob);
            if (lp_err > max_draft_lp_err) {
                max_draft_lp_err = lp_err;
            }
            // Exact FP32 softmax distribution parity: since logits are bit-identical,
            // Delta-KLD = |LSE_fused - LSE_ref| in FP32 representation.
            const float lse_f32_ref = static_cast<float>(r.log_sum_exp);
            const float lse_f32_fused = static_cast<float>(f.log_sum_exp);
            const double delta_kld_f32 =
                std::fabs(static_cast<double>(lse_f32_fused) - static_cast<double>(lse_f32_ref));
            if (delta_kld_f32 > max_delta_kld) {
                max_delta_kld = delta_kld_f32;
            }
            CHECK(f.greedy_accepted == r.greedy_accepted, "OnlineLSE greedy_accepted mismatch");
            CHECK(f.draft_logit == r.draft_logit, "OnlineLSE draft_logit must be bit-exact");
        }

        CHECK(lse_argmax_mismatches == 0u, "OnlineLSE must have 0 argmax mismatches");
        CHECK(lse_max_logit_err == 0.0f, "OnlineLSE max_logit must be bit-exact (0.0)");
        CHECK(max_lse_err < 1e-11, "OnlineLSE FP64 error must be < 1e-11");
        CHECK(max_draft_lp_err < 1e-11, "OnlineLSE draft log-prob error must be < 1e-11");
        CHECK(max_delta_kld == 0.0, "OnlineLSE FP32 Delta-KLD must be exact 0.0");
        CHECK(lse_out.accounting.fused_logit_writeback_bytes == 0ull,
              "OnlineLSE must eliminate 100% of logit DRAM writeback");
        CHECK(lse_out.accounting.logit_writeback_bytes_eliminated ==
                  static_cast<std::uint64_t>(V) * sizeof(float) * T,
              "Logit writeback eliminated must equal V * 4 * T bytes");

        // 2. Greedy-Verify Early-Exit Fusion
        TargetHeadBatchFuseConfig greedy_cfg{};
        greedy_cfg.enabled = true;
        greedy_cfg.mode = TargetHeadFusionMode::GreedyVerifyEarlyExit;
        greedy_cfg.weight_row_bytes = kQ6KRowBytes;

        TargetHeadBatchVerifyResult greedy_out{};
        CHECK(TargetHeadBatchFuser::execute(weights.data(), norm_index, hidden_all.data(), T,
                                            draft_span, greedy_cfg, greedy_out),
              "GreedyVerifyEarlyExit execution failed");

        std::uint32_t greedy_argmax_mismatches = 0u;
        float greedy_max_logit_err = 0.0f;
        for (std::uint32_t t = 0u; t < T; ++t) {
            const auto& r = ref.tokens[t];
            const auto& g = greedy_out.tokens[t];
            if (g.argmax_id != r.argmax_id) {
                ++greedy_argmax_mismatches;
            }
            const float logit_err = std::fabs(g.max_logit - r.max_logit);
            if (logit_err > greedy_max_logit_err) {
                greedy_max_logit_err = logit_err;
            }
            CHECK(g.greedy_accepted == r.greedy_accepted, "GreedyVerify greedy_accepted mismatch");
            CHECK(g.draft_logit == r.draft_logit, "GreedyVerify draft_logit must be bit-exact");
        }

        CHECK(greedy_argmax_mismatches == 0u, "GreedyVerify must have 0 argmax mismatches");
        CHECK(greedy_max_logit_err == 0.0f, "GreedyVerify max_logit must be bit-exact (0.0)");
        CHECK(greedy_out.accounting.fused_logit_writeback_bytes == 0ull,
              "GreedyVerify must eliminate 100% of logit DRAM writeback");
        CHECK(greedy_out.accounting.blocks_skipped_or_exited > 0u,
              "GreedyVerify must prune/early-exit blocks on heavy-tailed norms");

        const auto& la = lse_out.accounting;
        const auto& ga = greedy_out.accounting;

        std::cout << "T=" << T << ":\n"
                  << "  [OnlineLSE]    argmax_mismatch=" << lse_argmax_mismatches
                  << " max_logit_err=" << std::scientific << std::setprecision(2)
                  << lse_max_logit_err << " max_lse_fp64_err=" << max_lse_err
                  << " max_draft_lp_err=" << max_draft_lp_err
                  << " delta_kld_f32=" << std::fixed << std::setprecision(1) << max_delta_kld
                  << "\n"
                  << "                 weight_saved=" << la.weight_bytes_saved << " B ("
                  << std::setprecision(2) << la.weight_reduction_pct() << "%)"
                  << " logit_wb_elim=" << la.logit_writeback_bytes_eliminated << " B"
                  << " total_saved=" << la.total_bytes_saved_vs_unfused << " B ("
                  << std::setprecision(3) << la.estimated_ms_saved_at_540gbs() << " ms @ 540 GB/s)\n"
                  << "  [GreedyExit]   argmax_mismatch=" << greedy_argmax_mismatches
                  << " max_logit_err=" << std::scientific << std::setprecision(2)
                  << greedy_max_logit_err << " blocks_loaded=" << ga.blocks_loaded << "/"
                  << ga.total_blocks << " early_exit="
                  << (ga.whole_batch_early_exited ? "YES" : "NO") << "\n"
                  << "                 weight_saved=" << ga.weight_bytes_saved << " B ("
                  << std::fixed << std::setprecision(2) << ga.weight_reduction_pct() << "%)"
                  << " logit_wb_elim=" << ga.logit_writeback_bytes_eliminated << " B"
                  << " total_saved=" << ga.total_bytes_saved_vs_unfused << " B ("
                  << std::setprecision(3) << ga.estimated_ms_saved_at_540gbs() << " ms @ 540 GB/s)\n";
    }
}

}  // namespace

int main() {
    test_default_off_and_runtime_env();
    test_tie_breaking_and_nonfinite_fallback();
    test_full_vocab_95324_parity_and_metrics();

    if (g_failures == 0) {
        std::cout << "\n[PASS] All R22 Lane 01 Target Head Batch Fusion tests passed (0 failures).\n";
        return 0;
    }
    std::cerr << "\n[FAIL] R22 Lane 01 tests finished with " << g_failures << " failure(s).\n";
    return 1;
}
