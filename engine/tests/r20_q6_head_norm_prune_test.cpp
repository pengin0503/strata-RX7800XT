#include "strata/kernels/r20_q6_head_norm_prune.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::r20;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

bool scores_equal_exact(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    return a == b;
}

void test_metadata_and_invariants() {
    // Verify 248,320-vocab metadata table dimensions and byte footprint.
    std::vector<float> full_norms(kTargetVocabSize, 1.0f);
    for (std::uint32_t i = 0; i < kTargetVocabSize; ++i) {
        full_norms[i] = 0.5f + 0.001f * static_cast<float>(i % 500u);
    }
    const HeadNormTable full_table = HeadNormTable::build_from_row_norms(full_norms, kTargetHiddenDim);
    check(full_table.valid(), "full_table.valid()");
    check(full_table.num_superblocks == 243u, "full_table.num_superblocks == 243");
    check(full_table.num_blocks == 970u, "full_table.num_blocks == 970");
    check(full_table.superblock_max_norms.size() * sizeof(float) == 972u,
          "superblock_max_norms == 972 B");
    check(full_table.block_max_norms.size() * sizeof(float) == 3880u,
          "block_max_norms == 3880 B");
    check(full_table.metadata_bytes() == 4852u, "total metadata == 4852 B");

    // Verify default-OFF config invariant.
    HeadNormPruneConfig default_cfg{};
    check(!default_cfg.enabled, "HeadNormPruneConfig is default-OFF");

    // Verify Wave32 & 16-stripe ScoreIdGuard reduction semantics.
    std::array<ScoreIdGuard, kWaveSize> wave{};
    for (std::uint32_t i = 0; i < kWaveSize; ++i) {
        wave[i] = ScoreIdGuard::from_candidate(static_cast<float>(i % 8u), 100u + i, i & 15u);
    }
    const ScoreIdGuard w_res = wave32_reduce_argmax(wave);
    // Max score is 7.0f at i = 7, 15, 23, 31 -> lowest token_id is 107.
    check(w_res.score == 7.0f && w_res.token_id == 107u && w_res.nonfinite_guard == 0u,
          "wave32_reduce_argmax exact lowest-ID tie-break");

    wave[19] = ScoreIdGuard::from_candidate(std::numeric_limits<float>::quiet_NaN(), 5u, 3u);
    const ScoreIdGuard w_nan = wave32_reduce_argmax(wave);
    check(w_nan.score == 7.0f && w_nan.token_id == 107u && w_nan.nonfinite_guard == 1u,
          "wave32_reduce_argmax sticky nonfinite_guard with NaN ignored");
}

void test_peaked_llm_logits_dense(double& out_cold_skip_pct, double& out_mtp_skip_pct) {
    constexpr std::uint32_t kVocab = 16384u;  // 16 superblocks, 64 blocks
    constexpr std::uint32_t kDim = 128u;
    constexpr int kTrials = 24;

    std::mt19937 rng(20261216u);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    // Build heterogeneous-norm output head matrix mimicking real LLM token frequency tiers:
    // most rare tokens have smaller norms (~0.4-0.8), while frequent/high-energy clusters have ~1.2-2.0.
    std::vector<float> weights(static_cast<std::size_t>(kVocab) * kDim);
    for (std::uint32_t v = 0; v < kVocab; ++v) {
        const std::uint32_t blk = v / kBlockRows;
        const float target_norm = (blk % 8u == 0u) ? 1.8f : (0.35f + 0.015f * static_cast<float>(blk % 17u));
        float* row = weights.data() + static_cast<std::size_t>(v) * kDim;
        double sum_sq = 0.0;
        for (std::uint32_t k = 0; k < kDim; ++k) {
            const float val = norm_dist(rng);
            row[k] = val;
            sum_sq += static_cast<double>(val) * static_cast<double>(val);
        }
        const float scale = target_norm / static_cast<float>(std::sqrt(sum_sq));
        for (std::uint32_t k = 0; k < kDim; ++k) {
            row[k] *= scale;
        }
    }

    const HeadNormTable table = HeadNormTable::build_from_dense_f32(weights.data(), kVocab, kDim);
    check(table.valid(), "dense table valid");

    HeadNormPruneConfig cfg{};
    cfg.enabled = true;

    int mismatches = 0;
    double cold_skip_sum = 0.0;
    double mtp_skip_sum = 0.0;

    std::vector<float> x(kDim);
    for (int t = 0; t < kTrials; ++t) {
        // Pick a peaked target token in a high-norm block and align hidden_state strongly with it.
        const std::uint32_t target_tok = static_cast<std::uint32_t>((t * 733u) % kVocab);
        const float* target_row = weights.data() + static_cast<std::size_t>(target_tok) * kDim;
        for (std::uint32_t k = 0; k < kDim; ++k) {
            x[k] = 3.5f * target_row[k] + 0.15f * norm_dist(rng);
        }

        const ScoreIdGuard ref = brute_force_greedy_argmax_dense_f32(weights.data(), kVocab, kDim, x);

        // 1. Default-OFF check on trial 0.
        if (t == 0) {
            HeadNormPruneConfig off_cfg{};
            const HeadNormPruneStats off_res =
                pruned_greedy_argmax_dense_f32(table, weights.data(), x, off_cfg);
            check(!off_res.pruning_active && off_res.skipped_blocks == 0u &&
                      off_res.best.token_id == ref.token_id &&
                      scores_equal_exact(off_res.best.score, ref.score),
                  "default-OFF config matches brute-force with 0 skipped blocks");
        }

        // 2. Cold pruned scan (no MTP warm-start).
        const HeadNormPruneStats cold =
            pruned_greedy_argmax_dense_f32(table, weights.data(), x, cfg);
        if (cold.best.token_id != ref.token_id || !scores_equal_exact(cold.best.score, ref.score) ||
            cold.best.nonfinite_guard != ref.nonfinite_guard) {
            ++mismatches;
        }
        cold_skip_sum += cold.block_skip_rate();

        // 3. MTP warm-start scan (inject draft candidates including target_tok and 3 decoys).
        const std::array<std::uint32_t, 4> mtp_cands = {
            (target_tok + 17u) % kVocab,
            target_tok,
            (target_tok + 512u) % kVocab,
            kVocab + 99u,  // Out-of-range sentinel to verify bounds guard
        };
        const HeadNormPruneStats warm =
            pruned_greedy_argmax_dense_f32(table, weights.data(), x, cfg, mtp_cands);
        if (warm.best.token_id != ref.token_id || !scores_equal_exact(warm.best.score, ref.score) ||
            warm.best.nonfinite_guard != ref.nonfinite_guard) {
            ++mismatches;
        }
        mtp_skip_sum += warm.block_skip_rate();
    }

    check(mismatches == 0, "0 mismatches on peaked LLM-like dense logits");
    out_cold_skip_pct = 100.0 * (cold_skip_sum / static_cast<double>(kTrials));
    out_mtp_skip_pct = 100.0 * (mtp_skip_sum / static_cast<double>(kTrials));
    check(out_mtp_skip_pct > 50.0, "MTP warm-start achieves >50% block skip rate on peaked logits");
}

void test_full_248320_vocab_scale(double& out_full_vocab_mtp_skip_pct) {
    // Full-scale 248,320 vocab simulation (243 superblocks, 970 blocks) verifying exact parity
    // and measuring realistic block skip rate with MTP warm-start.
    std::vector<float> row_norms(kTargetVocabSize);
    std::vector<float> cosines(kTargetVocabSize);

    std::mt19937 rng(7800u);
    std::uniform_real_distribution<float> cos_dist(-0.25f, 0.25f);

    for (std::uint32_t v = 0; v < kTargetVocabSize; ++v) {
        const std::uint32_t sb = v / kSuperblockRows;
        // Realistic norm distribution across vocab bands (0.45 to 1.65)
        row_norms[v] = (sb < 24u) ? 1.55f : (0.45f + 0.002f * static_cast<float>(sb % 180u));
        cosines[v] = cos_dist(rng);
    }

    // Peaked greedy winner at token 200,123 (near end of vocab) with high cosine alignment.
    constexpr std::uint32_t kWinner = 200123u;
    row_norms[kWinner] = 1.60f;
    cosines[kWinner] = 0.88f;

    const HeadNormTable table = HeadNormTable::build_from_row_norms(row_norms, kTargetHiddenDim);
    check(table.num_superblocks == 243u && table.num_blocks == 970u,
          "full 248,320 table has 243 superblocks and 970 blocks");

    // Unit-norm hidden state x of dim 2048 -> ||x||_2 = 1.0 (scaled by 12.0 -> ||x||_2 = 12.0).
    constexpr float kXScale = 12.0f;
    std::vector<float> x(kTargetHiddenDim, 0.0f);
    x[0] = kXScale;

    auto analytic_dot = [&](std::uint32_t row) noexcept -> float {
        return row_norms[row] * kXScale * cosines[row];
    };

    const ScoreIdGuard ref = brute_force_greedy_argmax(kTargetVocabSize, analytic_dot);
    check(ref.token_id == kWinner, "full-scale brute-force finds kWinner");

    HeadNormPruneConfig cfg{};
    cfg.enabled = true;
    const std::array<std::uint32_t, 2> mtp_cands = {kWinner, 1024u};
    const HeadNormPruneStats pruned =
        pruned_greedy_argmax(table, x, analytic_dot, cfg, mtp_cands);

    check(pruned.best.token_id == ref.token_id &&
              scores_equal_exact(pruned.best.score, ref.score) &&
              pruned.best.nonfinite_guard == ref.nonfinite_guard,
          "full 248,320 vocab exact argmax parity");

    out_full_vocab_mtp_skip_pct = 100.0 * pruned.block_skip_rate();
    check(out_full_vocab_mtp_skip_pct > 75.0,
          "full 248,320 vocab MTP warm-start skips >75% of blocks");
}

void test_exact_ties_lowest_id() {
    constexpr std::uint32_t kVocab = 4096u;
    constexpr std::uint32_t kDim = 64u;
    std::vector<float> weights(static_cast<std::size_t>(kVocab) * kDim, 0.0f);
    std::vector<float> x(kDim, 0.0f);
    x[0] = 10.0f;

    // Place exact tied maximum rows across multiple superblocks/blocks:
    // IDs 37, 1061, 2800 all have w[0] = 2.0f -> exact score = 20.0f.
    // All other rows have smaller norm 0.5f.
    for (std::uint32_t v = 0; v < kVocab; ++v) {
        weights[static_cast<std::size_t>(v) * kDim] = 0.5f;
    }
    const std::array<std::uint32_t, 3> tied_ids = {37u, 1061u, 2800u};
    for (std::uint32_t id : tied_ids) {
        weights[static_cast<std::size_t>(id) * kDim] = 2.0f;
    }

    const HeadNormTable table = HeadNormTable::build_from_dense_f32(weights.data(), kVocab, kDim);
    const ScoreIdGuard ref = brute_force_greedy_argmax_dense_f32(weights.data(), kVocab, kDim, x);
    check(ref.token_id == 37u && ref.score == 20.0f, "brute-force tie-break selects lowest ID 37");

    // Inject the HIGHEST tied ID (2800) as MTP warm-start!
    // Strict `<` upper-bound check must NOT prune block 0 (containing ID 37).
    HeadNormPruneConfig cfg{};
    cfg.enabled = true;
    const std::array<std::uint32_t, 1> warm_start = {2800u};
    const HeadNormPruneStats res =
        pruned_greedy_argmax_dense_f32(table, weights.data(), x, cfg, warm_start);

    check(res.best.token_id == 37u && res.best.score == 20.0f && res.best.nonfinite_guard == 0u,
          "pruner exact lowest-ID tie-break (37) even when warm-started with higher tied ID (2800)");
    check(res.skipped_blocks > 0u, "pruner still skips strictly dominated non-tied blocks");
}

void test_all_negative_logits() {
    constexpr std::uint32_t kVocab = 2048u;
    constexpr std::uint32_t kDim = 64u;
    std::vector<float> weights(static_cast<std::size_t>(kVocab) * kDim, 0.0f);
    std::vector<float> x(kDim, 1.0f);

    // Every row has strictly negative dot product with x; row 1500 is least negative (-0.25).
    for (std::uint32_t v = 0; v < kVocab; ++v) {
        const float val = (v == 1500u) ? (-0.25f / static_cast<float>(kDim))
                                       : (-2.0f / static_cast<float>(kDim) -
                                          0.0001f * static_cast<float>(v));
        for (std::uint32_t k = 0; k < kDim; ++k) {
            weights[static_cast<std::size_t>(v) * kDim + k] = val;
        }
    }

    const HeadNormTable table = HeadNormTable::build_from_dense_f32(weights.data(), kVocab, kDim);
    const ScoreIdGuard ref = brute_force_greedy_argmax_dense_f32(weights.data(), kVocab, kDim, x);

    HeadNormPruneConfig cfg{};
    cfg.enabled = true;
    const std::array<std::uint32_t, 1> warm_start = {10u};
    const HeadNormPruneStats res =
        pruned_greedy_argmax_dense_f32(table, weights.data(), x, cfg, warm_start);

    check(ref.token_id == 1500u && ref.score < 0.0f, "all-negative brute-force finds row 1500");
    check(res.best.token_id == ref.token_id && scores_equal_exact(res.best.score, ref.score),
          "all-negative logits exact parity");
    check(res.skipped_blocks == 0u, "all-negative logits safely skips 0 blocks");
}

void test_nonfinite_guard_fallback() {
    constexpr std::uint32_t kVocab = 2048u;
    constexpr std::uint32_t kDim = 32u;
    std::vector<float> weights(static_cast<std::size_t>(kVocab) * kDim, 0.1f);
    // Make row 10 strong finite candidate.
    for (std::uint32_t k = 0; k < kDim; ++k) {
        weights[10u * kDim + k] = 5.0f;
    }

    HeadNormPruneConfig cfg{};
    cfg.enabled = true;
    const std::array<std::uint32_t, 1> warm_start = {10u};

    // Case A: NaN in hidden_state.
    {
        const HeadNormTable table = HeadNormTable::build_from_dense_f32(weights.data(), kVocab, kDim);
        std::vector<float> x(kDim, 1.0f);
        x[7] = std::numeric_limits<float>::quiet_NaN();

        const ScoreIdGuard ref = brute_force_greedy_argmax_dense_f32(weights.data(), kVocab, kDim, x);
        const HeadNormPruneStats res =
            pruned_greedy_argmax_dense_f32(table, weights.data(), x, cfg, warm_start);
        check(res.nonfinite_fallback && res.best.nonfinite_guard == 1u &&
                  res.best.token_id == ref.token_id && scores_equal_exact(res.best.score, ref.score),
              "NaN in hidden_state triggers nonfinite fallback with exact parity");
    }

    // Case B: +Inf in hidden_state.
    {
        const HeadNormTable table = HeadNormTable::build_from_dense_f32(weights.data(), kVocab, kDim);
        std::vector<float> x(kDim, 1.0f);
        x[3] = std::numeric_limits<float>::infinity();

        const ScoreIdGuard ref = brute_force_greedy_argmax_dense_f32(weights.data(), kVocab, kDim, x);
        const HeadNormPruneStats res =
            pruned_greedy_argmax_dense_f32(table, weights.data(), x, cfg, warm_start);
        check(res.nonfinite_fallback && res.best.nonfinite_guard == 1u &&
                  res.best.token_id == ref.token_id && scores_equal_exact(res.best.score, ref.score),
              "+Inf in hidden_state triggers nonfinite fallback with exact parity");
    }

    // Case C: NaN weight in a late block (row 1800).
    {
        std::vector<float> w_nan = weights;
        w_nan[1800u * kDim + 5u] = std::numeric_limits<float>::quiet_NaN();
        const HeadNormTable table = HeadNormTable::build_from_dense_f32(w_nan.data(), kVocab, kDim);
        std::vector<float> x(kDim, 1.0f);

        const ScoreIdGuard ref = brute_force_greedy_argmax_dense_f32(w_nan.data(), kVocab, kDim, x);
        const HeadNormPruneStats res =
            pruned_greedy_argmax_dense_f32(table, w_nan.data(), x, cfg, warm_start);
        check(res.nonfinite_fallback && res.best.nonfinite_guard == 1u &&
                  res.best.token_id == ref.token_id && scores_equal_exact(res.best.score, ref.score),
              "NaN weight row trips nonfinite guard and matches brute-force");
    }

    // Case D: +Inf weight in a late block (row 1900).
    {
        std::vector<float> w_inf = weights;
        w_inf[1900u * kDim + 2u] = std::numeric_limits<float>::infinity();
        const HeadNormTable table = HeadNormTable::build_from_dense_f32(w_inf.data(), kVocab, kDim);
        std::vector<float> x(kDim, 1.0f);

        const ScoreIdGuard ref = brute_force_greedy_argmax_dense_f32(w_inf.data(), kVocab, kDim, x);
        const HeadNormPruneStats res =
            pruned_greedy_argmax_dense_f32(table, w_inf.data(), x, cfg, warm_start);
        check(res.nonfinite_fallback && res.best.nonfinite_guard == 1u &&
                  res.best.token_id == 1900u && res.best.token_id == ref.token_id &&
                  scores_equal_exact(res.best.score, ref.score),
              "+Inf weight row is never pruned and wins with exact parity");
    }
}

}  // namespace

int main() {
    double cold_skip_pct = 0.0;
    double mtp_skip_pct = 0.0;
    double full_vocab_mtp_skip_pct = 0.0;

    test_metadata_and_invariants();
    test_peaked_llm_logits_dense(cold_skip_pct, mtp_skip_pct);
    test_full_248320_vocab_scale(full_vocab_mtp_skip_pct);
    test_exact_ties_lowest_id();
    test_all_negative_logits();
    test_nonfinite_guard_fallback();

    std::printf(
        "R20 L02 Q6_K Head Norm Pruner Tests: %s (failures=%d)\n"
        "  Metadata (248,320 vocab): 243 superblocks (972 B) + 970 blocks (3,880 B) = 4,852 B\n"
        "  Dense Peaked Logits (16k vocab, 24 trials): cold_skip=%.2f%%, mtp_warm_start_skip=%.2f%%\n"
        "  Full Vocab Scale (248,320 vocab, MTP warm-start): block_skip=%.2f%%\n",
        (g_failures == 0 ? "PASS" : "FAIL"),
        g_failures,
        cold_skip_pct,
        mtp_skip_pct,
        full_vocab_mtp_skip_pct);

    return (g_failures == 0) ? 0 : 1;
}
