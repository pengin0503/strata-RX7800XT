#include "strata/spec/r21_mtp_draft_head_prune.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::spec::r21;

#define CHECK_TRUE(cond)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// Reference brute-force exact argmax (lowest-ID tie-breaking).
uint32_t brute_force_argmax(const float* weights,
                            uint32_t vocab,
                            uint32_t dim,
                            const float* hidden,
                            float* out_best_val = nullptr) {
  uint32_t best_id = 0u;
  float best_val = -std::numeric_limits<float>::infinity();
  for (uint32_t r = 0u; r < vocab; ++r) {
    const float* w = weights + static_cast<size_t>(r) * dim;
    float acc = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
      acc += w[d] * hidden[d];
    }
    if (acc > best_val || (acc == best_val && r < best_id)) {
      best_val = acc;
      best_id = r;
    }
  }
  if (out_best_val) *out_best_val = best_val;
  return best_id;
}

void test_invariants_and_metadata_footprint() {
  // 1. Default-OFF invariants.
  MtpDraftHeadPruneConfig default_prune_cfg{};
  CHECK_TRUE(!default_prune_cfg.enabled);
  CHECK_TRUE(default_prune_cfg.vocab_size == 95324u);

  MtpKvCatchupConfig default_kv_cfg{};
  CHECK_TRUE(!default_kv_cfg.enabled);
  CHECK_TRUE(default_kv_cfg.max_draft_tokens == 2u);

  // 2. alignas(16) invariants.
  CHECK_TRUE(alignof(MtpDraftHeadPruneConfig) == 16u);
  CHECK_TRUE(alignof(MtpDraftHeadPruneStats) == 16u);
  CHECK_TRUE(alignof(MtpDraftHeadNormMetadataHeader) == 16u);
  CHECK_TRUE(alignof(MtpDraftHeadExactPruner) == 16u);
  CHECK_TRUE(alignof(MtpKvCatchupConfig) == 16u);
  CHECK_TRUE(alignof(MtpKvCatchupPlan) == 16u);
  CHECK_TRUE(alignof(MtpKvCatchupStats) == 16u);
  CHECK_TRUE(alignof(MtpKvCatchupDeltaPlanner) == 16u);

  // 3. Exact 1,868-byte metadata footprint at V = 95,324.
  std::vector<float> synthetic_row_norms(95324u, 1.0f);
  for (uint32_t i = 0u; i < 95324u; ++i) {
    synthetic_row_norms[i] = 0.5f + static_cast<float>(i % 97u) * 0.01f;
  }
  MtpDraftHeadExactPruner pruner{};
  pruner.build_from_row_norms(synthetic_row_norms);

  const auto& hdr = pruner.metadata_header();
  CHECK_TRUE(hdr.vocab_size == 95324u);
  CHECK_TRUE(hdr.num_superblocks == 94u);
  CHECK_TRUE(hdr.num_blocks == 373u);
  CHECK_TRUE(hdr.metadata_bytes == 1868u);
  CHECK_TRUE(pruner.norm_metadata_bytes() == 1868u);

  std::printf("[PASS] Metadata footprint at V=95,324: %u superblocks + %u blocks = %zu bytes\n",
              hdr.num_superblocks, hdr.num_blocks, pruner.norm_metadata_bytes());
}

void test_exact_argmax_peaked_tied_negative() {
  constexpr uint32_t kVocab = 4096u;  // 4 superblocks, 16 blocks
  constexpr uint32_t kDim = 32u;

  std::mt19937 rng(20261216u);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  // Build weights with heterogeneous block norms (realistic JA+Code vocabulary norm spread).
  std::vector<float> weights(static_cast<size_t>(kVocab) * kDim, 0.0f);
  for (uint32_t r = 0u; r < kVocab; ++r) {
    const uint32_t block = r / kBlockRows;
    // Varying block norm scales from 0.25x up to 1.6x.
    const float block_scale = 0.25f + 0.09f * static_cast<float>(block % 16u);
    float* row = weights.data() + static_cast<size_t>(r) * kDim;
    for (uint32_t d = 0u; d < kDim; ++d) {
      row[d] = dist(rng) * block_scale;
    }
  }

  MtpDraftHeadPruneConfig cfg{};
  cfg.enabled = true;
  cfg.vocab_size = kVocab;

  MtpDraftHeadExactPruner pruner(cfg);
  pruner.build_from_dense_weights(weights.data(), kVocab, kDim);

  // --- Case A: Peaked distributions (with bigram + suffix warm-start) ---
  uint32_t peaked_mismatches = 0u;
  double total_skip_rate = 0.0;
  constexpr uint32_t kPeakedTrials = 20u;
  for (uint32_t t = 0u; t < kPeakedTrials; ++t) {
    // Pick a target winner row and align hidden state strongly with it.
    const uint32_t target_row = (t * 197u + 13u) % kVocab;
    std::vector<float> hidden(kDim, 0.0f);
    const float* w_target = weights.data() + static_cast<size_t>(target_row) * kDim;
    for (uint32_t d = 0u; d < kDim; ++d) {
      hidden[d] = w_target[d] * 4.0f + 0.05f * dist(rng);
    }

    const uint32_t prev_tok = 100u + t;
    pruner.record_bigram(prev_tok, target_row);
    const std::array<uint32_t, 2> suffix_cands = {(target_row + 7u) % kVocab, target_row};

    float ref_val = 0.0f;
    const uint32_t ref_id = brute_force_argmax(weights.data(), kVocab, kDim, hidden.data(), &ref_val);
    const auto stats = pruner.find_argmax_dense(
        weights.data(), kDim, hidden.data(), prev_tok, suffix_cands);

    if (stats.best_token_id != ref_id) {
      ++peaked_mismatches;
    }
    CHECK_TRUE(stats.pruning_active);
    total_skip_rate += stats.block_skip_rate();
  }
  CHECK_TRUE(peaked_mismatches == 0u);

  // --- Case B: Exact tied distributions (lowest-ID tie-breaking invariant) ---
  std::vector<float> tied_weights(static_cast<size_t>(kVocab) * kDim, 0.0f);
  // Make rows 257 (block 1), 1025 (block 4), and 3000 (block 11) identical winners.
  for (uint32_t d = 0u; d < kDim; ++d) {
    tied_weights[static_cast<size_t>(257u) * kDim + d] = 1.0f;
    tied_weights[static_cast<size_t>(1025u) * kDim + d] = 1.0f;
    tied_weights[static_cast<size_t>(3000u) * kDim + d] = 1.0f;
  }
  // Other rows have smaller norms.
  for (uint32_t r = 0u; r < kVocab; ++r) {
    if (r == 257u || r == 1025u || r == 3000u) continue;
    tied_weights[static_cast<size_t>(r) * kDim + (r % kDim)] = 0.1f;
  }
  MtpDraftHeadExactPruner tied_pruner(cfg);
  tied_pruner.build_from_dense_weights(tied_weights.data(), kVocab, kDim);
  std::vector<float> ones_hidden(kDim, 1.0f);
  // Warm-start with the HIGHER ID (3000) first: pruner MUST NOT prune block 1 (row 257)!
  const std::array<uint32_t, 1> high_id_seed = {3000u};
  const uint32_t tied_ref =
      brute_force_argmax(tied_weights.data(), kVocab, kDim, ones_hidden.data());
  const auto tied_stats = tied_pruner.find_argmax_dense(
      tied_weights.data(), kDim, ones_hidden.data(), 0u, high_id_seed);
  CHECK_TRUE(tied_ref == 257u);
  CHECK_TRUE(tied_stats.best_token_id == 257u);

  // --- Case C: All-negative logit distributions ---
  std::vector<float> neg_weights(static_cast<size_t>(kVocab) * kDim, -1.0f);
  for (uint32_t r = 0u; r < kVocab; ++r) {
    const float scale = -0.1f - 0.0005f * static_cast<float>((r * 37u) % kVocab);
    for (uint32_t d = 0u; d < kDim; ++d) {
      neg_weights[static_cast<size_t>(r) * kDim + d] = scale;
    }
  }
  // Make row 2049 the least-negative winner (-0.01 per dim).
  for (uint32_t d = 0u; d < kDim; ++d) {
    neg_weights[static_cast<size_t>(2049u) * kDim + d] = -0.01f;
  }
  MtpDraftHeadExactPruner neg_pruner(cfg);
  neg_pruner.build_from_dense_weights(neg_weights.data(), kVocab, kDim);
  const uint32_t neg_ref =
      brute_force_argmax(neg_weights.data(), kVocab, kDim, ones_hidden.data());
  const auto neg_stats =
      neg_pruner.find_argmax_dense(neg_weights.data(), kDim, ones_hidden.data());
  CHECK_TRUE(neg_ref == 2049u);
  CHECK_TRUE(neg_stats.best_token_id == 2049u);
  CHECK_TRUE(neg_stats.best_logit < 0.0f);
  CHECK_TRUE(neg_stats.blocks_skipped == 0u);  // Safe fallback: zero false skips

  // --- Case D: Default-OFF bypass matches brute force with 0 skips ---
  MtpDraftHeadPruneConfig off_cfg{};
  CHECK_TRUE(!off_cfg.enabled);
  MtpDraftHeadExactPruner off_pruner(off_cfg);
  off_pruner.build_from_dense_weights(weights.data(), kVocab, kDim);
  const auto off_stats =
      off_pruner.find_argmax_dense(weights.data(), kDim, ones_hidden.data());
  const uint32_t off_ref =
      brute_force_argmax(weights.data(), kVocab, kDim, ones_hidden.data());
  CHECK_TRUE(off_stats.best_token_id == off_ref);
  CHECK_TRUE(!off_stats.pruning_active);
  CHECK_TRUE(off_stats.blocks_skipped == 0u);

  std::printf("[PASS] Peaked/Tied/Negative/Default-OFF: 0 argmax mismatches (avg peaked block skip rate = %.1f%%)\n",
              100.0 * (total_skip_rate / static_cast<double>(kPeakedTrials)));
}

void test_full_vocab_95324_skip_rate() {
  // Simulate realistic 95,324-ID JA+Code vocabulary norm distribution (log-normal-like spread)
  // with fast synthetic dot-product evaluator to verify exactness + block skip rate at full V=95,324.
  constexpr uint32_t kVocab = kDefaultMtpDraftVocabSize;
  std::mt19937 rng(7800u);
  std::uniform_real_distribution<float> norm_dist(0.35f, 1.35f);
  std::uniform_real_distribution<float> cos_dist(-0.35f, 0.35f);

  std::vector<float> row_norms(kVocab);
  std::vector<float> row_cos(kVocab);
  for (uint32_t r = 0u; r < kVocab; ++r) {
    // Cluster similar norms by block (as occurs after norm-sorted or frequency-grouped vocab layout)
    // plus realistic within-block jitter.
    const uint32_t b = r / kBlockRows;
    const float base_norm = 0.40f + 0.90f * (static_cast<float>(b) / static_cast<float>(kDefaultBlockCount));
    row_norms[r] = std::min(1.45f, std::max(0.30f, base_norm + 0.05f * (norm_dist(rng) - 0.85f)));
    row_cos[r] = cos_dist(rng);
  }
  // Inject a realistic peaked greedy token (e.g., high-confidence JA/Code token).
  constexpr uint32_t kWinnerId = 91042u;
  row_norms[kWinnerId] = 1.40f;
  row_cos[kWinnerId] = 0.82f;  // logit = 1.40 * 10.0 * 0.82 = 11.48

  constexpr float kHNorm = 10.0f;
  auto dot_fn = [&](uint32_t r) noexcept -> float {
    return row_norms[r] * kHNorm * row_cos[r];
  };

  MtpDraftHeadPruneConfig cfg{};
  cfg.enabled = true;
  cfg.vocab_size = kVocab;
  MtpDraftHeadExactPruner pruner(cfg);
  pruner.build_from_row_norms(row_norms);
  CHECK_TRUE(pruner.norm_metadata_bytes() == 1868u);

  // Warm-start with bigram hit on kWinnerId.
  pruner.record_bigram(42u, kWinnerId);
  const auto stats = pruner.find_argmax(kHNorm, dot_fn, 42u);

  // Verify against full scan.
  uint32_t ref_id = 0u;
  float ref_val = -std::numeric_limits<float>::infinity();
  for (uint32_t r = 0u; r < kVocab; ++r) {
    const float v = dot_fn(r);
    if (v > ref_val || (v == ref_val && r < ref_id)) {
      ref_val = v;
      ref_id = r;
    }
  }

  CHECK_TRUE(stats.best_token_id == ref_id);
  CHECK_TRUE(stats.best_token_id == kWinnerId);
  CHECK_TRUE(stats.blocks_skipped > 250u);  // Significant skip rate (>67%)

  const double saved_mb_per_step = 160.14 * stats.block_skip_rate();
  const double saved_mb_per_t3_round = 320.29 * stats.block_skip_rate();
  std::printf("[PASS] V=95,324 full-vocab benchmark: winner=%u (exact), skipped=%u/%u blocks (%.1f%%), "
              "superblocks_skipped=%u/%u, est_saved=%.2f MB/step (%.2f MB/T=3 round)\n",
              stats.best_token_id,
              stats.blocks_skipped,
              stats.total_blocks,
              100.0 * stats.block_skip_rate(),
              stats.superblocks_skipped,
              stats.total_superblocks,
              saved_mb_per_step,
              saved_mb_per_t3_round);
}

void test_kv_catchup_dirty_row_elision() {
  // Test T = 3 (K = 2 draft tokens -> accepted_count in {0, 1, 2}) and T = 5 (K = 4 -> 0..4).
  for (uint16_t K : {uint16_t{2u}, uint16_t{4u}}) {
    MtpKvCatchupConfig cfg{};
    cfg.enabled = true;
    cfg.elide_zero_accept_catchup = true;
    cfg.max_draft_tokens = K;

    MtpKvCatchupDeltaPlanner planner(cfg);
    constexpr uint32_t kPrefillLen = 128u;
    planner.reset(kPrefillLen);

    for (uint32_t accepted = 0u; accepted <= K; ++accepted) {
      const uint32_t base_pos = planner.clean_kv_len();
      planner.begin_round(base_pos);

      // Step 0 uses verified target hidden state -> row `base_pos` is CLEAN.
      planner.record_draft_kv_write(base_pos, /*used_verified_target_hidden=*/true);
      CHECK_TRUE(planner.is_row_clean(base_pos));

      // Steps 1..K-1 use speculative draft hidden states -> rows are DIRTY.
      for (uint32_t step = 1u; step < K; ++step) {
        planner.record_draft_kv_write(base_pos + step, /*used_verified_target_hidden=*/false);
        CHECK_TRUE(!planner.is_row_clean(base_pos + step));
      }

      const MtpKvCatchupPlan plan = planner.plan_catchup(accepted);
      CHECK_TRUE(plan.elision_active);
      // Clean prefix [0, base_pos + 1) must NEVER be rewritten.
      CHECK_TRUE(plan.clean_prefix_len == base_pos + 1u);
      CHECK_TRUE(plan.catchup_start_row == base_pos + 1u);
      // Only the `accepted` dirty draft rows need target-verified catchup.
      CHECK_TRUE(plan.catchup_row_count == accepted);
      CHECK_TRUE(plan.rows_elided == 1u);
      CHECK_TRUE(plan.new_clean_kv_len == base_pos + 1u + accepted);

      if (accepted == 0u) {
        CHECK_TRUE(plan.skip_catchup_kernel);
      } else {
        CHECK_TRUE(!plan.skip_catchup_kernel);
      }

      planner.commit_catchup(plan, accepted);
      CHECK_TRUE(planner.clean_kv_len() == base_pos + 1u + accepted);
      CHECK_TRUE(planner.draft_kv_len() == planner.clean_kv_len());
    }

    const auto& s = planner.stats();
    CHECK_TRUE(s.total_rounds == static_cast<uint64_t>(K) + 1u);
    CHECK_TRUE(s.zero_accept_rounds == 1u);
    CHECK_TRUE(s.skipped_catchup_kernels == 1u);
    CHECK_TRUE(s.total_rows_elided == static_cast<uint64_t>(K) + 1u);
  }

  // Verify default-OFF planner does not elide.
  MtpKvCatchupDeltaPlanner off_planner{};
  off_planner.reset(64u);
  off_planner.begin_round(64u);
  off_planner.record_draft_kv_write(64u, true);
  off_planner.record_draft_kv_write(65u, false);
  const auto off_plan = off_planner.plan_catchup(0u);
  CHECK_TRUE(!off_plan.elision_active);
  CHECK_TRUE(!off_plan.skip_catchup_kernel);
  CHECK_TRUE(off_plan.catchup_start_row == 64u);
  CHECK_TRUE(off_plan.catchup_row_count == 1u);
  CHECK_TRUE(off_plan.rows_elided == 0u);

  std::printf("[PASS] KV catchup dirty-row elision verified for T=3 (0..2) and T=5 (0..4) + default-OFF\n");
}

}  // namespace

int main() {
  test_invariants_and_metadata_footprint();
  test_exact_argmax_peaked_tied_negative();
  test_full_vocab_95324_skip_rate();
  test_kv_catchup_dirty_row_elision();
  std::printf("ALL R21 LANE 05 TESTS PASSED (Delta-KLD = 0.0, 0 mismatches)\n");
  return 0;
}
