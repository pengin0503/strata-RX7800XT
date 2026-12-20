#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::spec::r21 {

// ============================================================================
// R21 Lane 05: Exact 2-Level Cauchy-Schwarz MTP Draft Head Pruner
//              + Dirty-Row MTP KV-Catchup Delta Planner
//
// Target: pengin0503/strata-RX7800XT (rx7800xt-opt, gfx1101, ROCm 10.2)
// Track A Exact Invariants:
//   - Delta-KLD = 0.0 (bit-exact greedy draft token IDs, 0 drift)
//   - Default-OFF explicit configuration structs
//   - alignas(16) layout on all public config/metadata/plan/stats structs
//   - ZERO environment-variable reads or unchecked integer parses
//   - ZERO unchecked lane-shuffle flags
// ============================================================================

inline constexpr uint32_t kDefaultMtpDraftVocabSize = 95324u;
inline constexpr uint32_t kSuperblockRows = 1024u;
inline constexpr uint32_t kBlockRows = 256u;
inline constexpr uint32_t kBlocksPerSuperblock = kSuperblockRows / kBlockRows;  // 4

constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) noexcept {
  return (n == 0u || d == 0u) ? 0u : ((n - 1u) / d + 1u);
}

inline constexpr uint32_t kDefaultSuperblockCount =
    ceil_div_u32(kDefaultMtpDraftVocabSize, kSuperblockRows);  // 94
inline constexpr uint32_t kDefaultBlockCount =
    ceil_div_u32(kDefaultMtpDraftVocabSize, kBlockRows);  // 373
inline constexpr size_t kDefaultNormMetadataBytes =
    (static_cast<size_t>(kDefaultSuperblockCount) +
     static_cast<size_t>(kDefaultBlockCount)) *
    sizeof(float);  // (94 + 373) * 4 = 1,868 bytes

static_assert(kDefaultSuperblockCount == 94u,
              "Expected 94 superblocks of 1024 rows at V=95,324");
static_assert(kDefaultBlockCount == 373u,
              "Expected 373 blocks of 256 rows at V=95,324");
static_assert(kDefaultNormMetadataBytes == 1868u,
              "Expected exact 1,868-byte 2-level norm metadata footprint at V=95,324");

// ----------------------------------------------------------------------------
// Configuration & Telemetry Structs (all alignas(16), default-OFF)
// ----------------------------------------------------------------------------

struct alignas(16) MtpDraftHeadPruneConfig {
  bool enabled = false;                    // Default-OFF until physical RX 7800 XT A/B passes
  bool enable_superblock_level = true;     // 2-level hierarchy (1024 superblock -> 256 block)
  bool enable_suffix_warmstart = true;     // Seed lower bound from suffix-match candidates
  bool enable_bigram_warmstart = true;     // Seed lower bound from online bigram hot-cache
  float cauchy_schwarz_rel_eps = 1.0e-5f;  // FP32 accumulation rounding margin (exactness guard)
  float cauchy_schwarz_abs_eps = 1.0e-6f;  // Absolute margin for near-zero / tied logits
  uint32_t max_warmstart_seeds = 16u;      // Max seed dot products per draft step
  uint32_t vocab_size = kDefaultMtpDraftVocabSize;
};

struct alignas(16) MtpDraftHeadPruneStats {
  uint32_t best_token_id = 0u;
  float best_logit = -std::numeric_limits<float>::infinity();
  uint32_t total_superblocks = 0u;
  uint32_t superblocks_skipped = 0u;
  uint32_t total_blocks = 0u;
  uint32_t blocks_skipped = 0u;
  uint32_t warmstart_evals = 0u;
  uint32_t rows_evaluated = 0u;
  bool pruning_active = false;

  [[nodiscard]] double block_skip_rate() const noexcept {
    if (total_blocks == 0u) return 0.0;
    return static_cast<double>(blocks_skipped) /
           static_cast<double>(total_blocks);
  }

  [[nodiscard]] double superblock_skip_rate() const noexcept {
    if (total_superblocks == 0u) return 0.0;
    return static_cast<double>(superblocks_skipped) /
           static_cast<double>(total_superblocks);
  }
};

struct alignas(16) MtpDraftHeadNormMetadataHeader {
  uint32_t vocab_size = 0u;
  uint32_t superblock_rows = kSuperblockRows;
  uint32_t block_rows = kBlockRows;
  uint32_t num_superblocks = 0u;
  uint32_t num_blocks = 0u;
  uint32_t metadata_bytes = 0u;
  uint32_t reserved0 = 0u;
  uint32_t reserved1 = 0u;
};

static_assert(alignof(MtpDraftHeadPruneConfig) == 16u);
static_assert(alignof(MtpDraftHeadPruneStats) == 16u);
static_assert(alignof(MtpDraftHeadNormMetadataHeader) == 16u);

// ----------------------------------------------------------------------------
// MtpDraftHeadExactPruner
//
// Precomputes 2-level row L2 max-norms:
//   M^(1)[b] = max_{i in block b} ||w_i||_2        (373 floats at V=95,324)
//   M^(2)[s] = max_{b in superblock s} M^(1)[b]    ( 94 floats at V=95,324)
//   Total norm metadata = 1,868 bytes (fits in < 1/32 of an RDNA3 L0 cache line budget).
//
// Exactness Proof (Delta-KLD = 0.0, 0 greedy drift):
//   For any row i in block b (inside superblock s) and hidden vector h:
//     <w_i, h> <= ||w_i||_2 * ||h||_2 <= M^(1)[b] * ||h||_2 <= M^(2)[s] * ||h||_2
//   Using strict inequality with FP32 safety slack:
//     upper = M * ||h||_2 * (1 + rel_eps) + abs_eps
//     prune iff (upper < best_val)
//   Because pruning requires strict '<' with positive slack:
//     1. Exact ties (val == best_val) are NEVER pruned -> lowest-ID tie-breaking is preserved.
//     2. All-negative logit distributions (best_val < 0 <= upper) never prune -> exact argmax.
//     3. Non-finite ||h||_2 disables pruning -> exact fallback.
// ----------------------------------------------------------------------------

class alignas(16) MtpDraftHeadExactPruner {
 public:
  static constexpr uint32_t kBigramTableBuckets = 1024u;  // Power of 2
  static constexpr uint32_t kBigramTopK = 4u;

  struct alignas(16) BigramSlot {
    uint32_t prev_token = (std::numeric_limits<uint32_t>::max)();
    std::array<uint32_t, kBigramTopK> next_tokens = {
        (std::numeric_limits<uint32_t>::max)(),
        (std::numeric_limits<uint32_t>::max)(),
        (std::numeric_limits<uint32_t>::max)(),
        (std::numeric_limits<uint32_t>::max)()};
    uint8_t count = 0u;
    uint8_t next_write = 0u;
    uint16_t pad = 0u;
  };

  explicit MtpDraftHeadExactPruner(MtpDraftHeadPruneConfig cfg = {})
      : config_(cfg) {}

  [[nodiscard]] const MtpDraftHeadPruneConfig& config() const noexcept {
    return config_;
  }

  void set_config(MtpDraftHeadPruneConfig cfg) noexcept { config_ = cfg; }

  // Build 2-level max-norm hierarchy from precomputed per-row L2 norms (length V).
  void build_from_row_norms(std::span<const float> row_l2_norms) {
    if (row_l2_norms.size() > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
      header_ = {};
      block_max_norms_.clear();
      superblock_max_norms_.clear();
      return;
    }
    const uint32_t vocab = static_cast<uint32_t>(row_l2_norms.size());
    header_.vocab_size = vocab;
    header_.superblock_rows = kSuperblockRows;
    header_.block_rows = kBlockRows;
    header_.num_blocks = ceil_div_u32(vocab, kBlockRows);
    header_.num_superblocks = ceil_div_u32(vocab, kSuperblockRows);
    header_.metadata_bytes =
        static_cast<uint32_t>((static_cast<size_t>(header_.num_superblocks) +
                               static_cast<size_t>(header_.num_blocks)) *
                              sizeof(float));

    block_max_norms_.assign(header_.num_blocks, 0.0f);
    superblock_max_norms_.assign(header_.num_superblocks, 0.0f);

    for (uint32_t b = 0u; b < header_.num_blocks; ++b) {
      const uint32_t row_begin = b * kBlockRows;
      const uint32_t row_end = (std::min)(vocab, row_begin + kBlockRows);
      float bmax = 0.0f;
      for (uint32_t r = row_begin; r < row_end; ++r) {
        const float n = row_l2_norms[r];
        if (!std::isfinite(n) || n < 0.0f) {
          bmax = std::numeric_limits<float>::infinity();
          break;
        }
        if (n > bmax) {
          bmax = n;
        }
      }
      block_max_norms_[b] = bmax;
      const uint32_t sb = b / kBlocksPerSuperblock;
      if (bmax > superblock_max_norms_[sb]) {
        superblock_max_norms_[sb] = bmax;
      }
    }
  }

  // Build 2-level max-norm hierarchy directly from a row-major dense FP32 matrix [V, D].
  void build_from_dense_weights(const float* weights_row_major,
                                uint32_t vocab_size,
                                uint32_t hidden_dim) {
    if (weights_row_major == nullptr && vocab_size > 0u && hidden_dim > 0u) {
      build_from_row_norms({});
      return;
    }
    std::vector<float> row_norms(vocab_size, 0.0f);
    for (uint32_t r = 0u; r < vocab_size; ++r) {
      const float* row = weights_row_major + static_cast<size_t>(r) * hidden_dim;
      double sum_sq = 0.0;
      for (uint32_t d = 0u; d < hidden_dim; ++d) {
        const double v = static_cast<double>(row[d]);
        sum_sq += v * v;
      }
      row_norms[r] = static_cast<float>(std::sqrt(sum_sq));
    }
    build_from_row_norms(row_norms);
  }

  // Record an observed token transition for bigram warm-start seeding.
  void record_bigram(uint32_t prev_token, uint32_t next_token) noexcept {
    if (next_token >= header_.vocab_size && header_.vocab_size > 0u) return;
    BigramSlot& slot = bigram_table_[hash_token(prev_token)];
    if (slot.prev_token != prev_token) {
      slot.prev_token = prev_token;
      slot.next_tokens.fill((std::numeric_limits<uint32_t>::max)());
      slot.next_tokens[0] = next_token;
      slot.count = 1u;
      slot.next_write = 1u % kBigramTopK;
      return;
    }
    // Avoid duplicates in this bucket.
    for (uint8_t i = 0u; i < slot.count; ++i) {
      if (slot.next_tokens[i] == next_token) return;
    }
    if (slot.count < kBigramTopK) {
      slot.next_tokens[slot.count] = next_token;
      ++slot.count;
      slot.next_write = static_cast<uint8_t>(slot.count % kBigramTopK);
    } else {
      slot.next_tokens[slot.next_write] = next_token;
      slot.next_write = static_cast<uint8_t>((slot.next_write + 1u) % kBigramTopK);
    }
  }

  void clear_bigrams() noexcept {
    for (auto& slot : bigram_table_) {
      slot.prev_token = (std::numeric_limits<uint32_t>::max)();
      slot.next_tokens.fill((std::numeric_limits<uint32_t>::max)());
      slot.count = 0u;
      slot.next_write = 0u;
    }
  }

  [[nodiscard]] const MtpDraftHeadNormMetadataHeader& metadata_header() const noexcept {
    return header_;
  }

  [[nodiscard]] size_t norm_metadata_bytes() const noexcept {
    return (superblock_max_norms_.size() + block_max_norms_.size()) * sizeof(float);
  }

  [[nodiscard]] std::span<const float> superblock_max_norms() const noexcept {
    return superblock_max_norms_;
  }

  [[nodiscard]] std::span<const float> block_max_norms() const noexcept {
    return block_max_norms_;
  }

  // Exact greedy argmax over the draft vocabulary.
  // `row_dot_fn(uint32_t row_id) -> float` evaluates <w_{row_id}, h> (e.g., Q6_K dot).
  template <typename RowDotFn>
  [[nodiscard]] MtpDraftHeadPruneStats find_argmax(
      float hidden_l2_norm,
      RowDotFn&& row_dot_fn,
      uint32_t prev_token_id = (std::numeric_limits<uint32_t>::max)(),
      std::span<const uint32_t> suffix_candidates = {}) const {
    MtpDraftHeadPruneStats stats{};
    const uint32_t vocab = header_.vocab_size;
    stats.total_superblocks = header_.num_superblocks;
    stats.total_blocks = header_.num_blocks;

    if (vocab == 0u) {
      return stats;
    }

    uint32_t best_id = 0u;
    float best_val = -std::numeric_limits<float>::infinity();

    auto update_best = [&](uint32_t row_id, float val) noexcept {
      if (val > best_val || (val == best_val && row_id < best_id)) {
        best_val = val;
        best_id = row_id;
      }
    };

    const bool can_prune =
        config_.enabled && std::isfinite(hidden_l2_norm) &&
        hidden_l2_norm >= 0.0f &&
        !block_max_norms_.empty() &&
        !superblock_max_norms_.empty();

    stats.pruning_active = can_prune;

    if (!can_prune) {
      for (uint32_t r = 0u; r < vocab; ++r) {
        update_best(r, row_dot_fn(r));
      }
      stats.best_token_id = best_id;
      stats.best_logit = best_val;
      stats.rows_evaluated = vocab;
      return stats;
    }

    // Phase 1: Suffix + Bigram warm-start seeding (tightens lower bound best_val).
    std::array<uint32_t, 32> seen_seeds{};
    uint32_t seen_count = 0u;
    const uint32_t seed_cap =
        (std::min)(config_.max_warmstart_seeds,
                           static_cast<uint32_t>(seen_seeds.size()));

    auto try_seed = [&](uint32_t cand_id) {
      if (seen_count >= seed_cap || cand_id >= vocab) return;
      for (uint32_t i = 0u; i < seen_count; ++i) {
        if (seen_seeds[i] == cand_id) return;
      }
      seen_seeds[seen_count++] = cand_id;
      const float val = row_dot_fn(cand_id);
      update_best(cand_id, val);
      ++stats.warmstart_evals;
      ++stats.rows_evaluated;
    };

    if (config_.enable_suffix_warmstart) {
      for (uint32_t cand : suffix_candidates) {
        try_seed(cand);
      }
    }

    if (config_.enable_bigram_warmstart &&
        prev_token_id != (std::numeric_limits<uint32_t>::max)()) {
      const BigramSlot& slot = bigram_table_[hash_token(prev_token_id)];
      if (slot.prev_token == prev_token_id) {
        for (uint8_t i = 0u; i < slot.count; ++i) {
          try_seed(slot.next_tokens[i]);
        }
      }
    }

    // Phase 2: 2-level Cauchy-Schwarz hierarchical scan.
    const float rel_scale = 1.0f + (std::max)(0.0f, config_.cauchy_schwarz_rel_eps);
    const float abs_eps = (std::max)(0.0f, config_.cauchy_schwarz_abs_eps);
    const float scaled_h_norm = hidden_l2_norm * rel_scale;

    for (uint32_t sb = 0u; sb < header_.num_superblocks; ++sb) {
      const uint32_t b_begin = sb * kBlocksPerSuperblock;
      const uint32_t b_end = (std::min)(header_.num_blocks, b_begin + kBlocksPerSuperblock);

      if (config_.enable_superblock_level) {
        const float sb_upper = superblock_max_norms_[sb] * scaled_h_norm + abs_eps;
        if (sb_upper < best_val) {
          ++stats.superblocks_skipped;
          stats.blocks_skipped += (b_end - b_begin);
          continue;
        }
      }

      for (uint32_t b = b_begin; b < b_end; ++b) {
        const float b_upper = block_max_norms_[b] * scaled_h_norm + abs_eps;
        if (b_upper < best_val) {
          ++stats.blocks_skipped;
          continue;
        }

        const uint32_t row_begin = b * kBlockRows;
        const uint32_t row_end = (std::min)(vocab, row_begin + kBlockRows);
        for (uint32_t r = row_begin; r < row_end; ++r) {
          update_best(r, row_dot_fn(r));
        }
        stats.rows_evaluated += (row_end - row_begin);
      }
    }

    stats.best_token_id = best_id;
    stats.best_logit = best_val;
    return stats;
  }

  // Convenience helper for dense FP32 weight matrix [V, D] and hidden vector [D].
  [[nodiscard]] MtpDraftHeadPruneStats find_argmax_dense(
      const float* weights_row_major,
      uint32_t hidden_dim,
      const float* hidden_vec,
      uint32_t prev_token_id = (std::numeric_limits<uint32_t>::max)(),
      std::span<const uint32_t> suffix_candidates = {}) const {
    if ((hidden_dim > 0u && (hidden_vec == nullptr || weights_row_major == nullptr)) ||
        header_.vocab_size == 0u) {
      return MtpDraftHeadPruneStats{};
    }
    double h_sq = 0.0;
    for (uint32_t d = 0u; d < hidden_dim; ++d) {
      const double v = static_cast<double>(hidden_vec[d]);
      h_sq += v * v;
    }
    const float h_norm = static_cast<float>(std::sqrt(h_sq));
    return find_argmax(
        h_norm,
        [weights_row_major, hidden_dim, hidden_vec](uint32_t row_id) noexcept -> float {
          const float* w = weights_row_major + static_cast<size_t>(row_id) * hidden_dim;
          float acc = 0.0f;
          for (uint32_t d = 0u; d < hidden_dim; ++d) {
            acc += w[d] * hidden_vec[d];
          }
          return acc;
        },
        prev_token_id,
        suffix_candidates);
  }

 private:
  static constexpr uint32_t hash_token(uint32_t token_id) noexcept {
    // Knuth multiplicative hash into [0, kBigramTableBuckets).
    return ((token_id * 2654435761u) >> 22u) & (kBigramTableBuckets - 1u);
  }

  MtpDraftHeadPruneConfig config_{};
  MtpDraftHeadNormMetadataHeader header_{};
  std::vector<float> superblock_max_norms_{};
  std::vector<float> block_max_norms_{};
  std::array<BigramSlot, kBigramTableBuckets> bigram_table_{};
};

// ============================================================================
// MtpKvCatchupDeltaPlanner
//
// Tracks exact clean vs dirty rows in the MTP draft KV cache across speculative
// verification rounds (e.g., T=3 => up to K = T - 1 = 2 draft tokens/round):
//   - Rows [0, clean_kv_len) are provably clean (computed with verified target
//     hidden states & committed tokens) and are NEVER rewritten.
//   - On round start at `round_base_pos`:
//       * Draft step 0 consumes the already-verified target hidden state for
//         `round_base_pos` -> marks row `round_base_pos` CLEAN (clean_kv_len =
//         round_base_pos + 1).
//       * Subsequent draft steps j >= 1 consume speculative draft hidden states
//         -> mark rows `round_base_pos + j` DIRTY.
//   - After target verification with `accepted_count` in [0, K]:
//       * Newly committed target length = round_base_pos + 1 + accepted_count.
//       * Catchup writes ONLY [clean_kv_len, newly_committed_len).
//       * On zero-accept rounds (accepted_count == 0) with clean step-0:
//           catchup_row_count == 0 -> skip_catchup_kernel = true (0 writes!).
//       * Stale speculative rows beyond newly_committed_len are truncated.
// ============================================================================

struct alignas(16) MtpKvCatchupConfig {
  bool enabled = false;                   // Default-OFF until physical RX 7800 XT A/B passes
  bool elide_zero_accept_catchup = true;  // Skip catchup kernel when dirty_rows == 0
  uint16_t max_draft_tokens = 2u;         // K = T - 1 (default T=3 -> K=2)
  uint32_t reserved0 = 0u;
  uint64_t reserved1 = 0u;
};

struct alignas(16) MtpKvCatchupPlan {
  uint32_t round_base_pos = 0u;
  uint32_t clean_prefix_len = 0u;         // Rows [0, clean_prefix_len) untouched
  uint32_t catchup_start_row = 0u;        // First dirty row to write
  uint32_t catchup_row_count = 0u;        // Exact count of dirty rows to write
  uint32_t new_clean_kv_len = 0u;         // Clean KV length after catchup completes
  uint32_t stale_rows_truncated = 0u;     // Rejected speculative rows rolled back
  uint32_t rows_elided = 0u;              // Rows saved vs naive (accepted_count + 1) write
  bool skip_catchup_kernel = false;       // True when catchup_row_count == 0
  bool elision_active = false;
  uint16_t pad = 0u;
};

struct alignas(16) MtpKvCatchupStats {
  uint64_t total_rounds = 0u;
  uint64_t zero_accept_rounds = 0u;
  uint64_t skipped_catchup_kernels = 0u;
  uint64_t total_rows_written = 0u;
  uint64_t total_rows_elided = 0u;
  uint64_t total_stale_rows_truncated = 0u;
};

static_assert(alignof(MtpKvCatchupConfig) == 16u);
static_assert(alignof(MtpKvCatchupPlan) == 16u);
static_assert(alignof(MtpKvCatchupStats) == 16u);

class alignas(16) MtpKvCatchupDeltaPlanner {
 public:
  explicit MtpKvCatchupDeltaPlanner(MtpKvCatchupConfig cfg = {})
      : config_(cfg) {}

  [[nodiscard]] const MtpKvCatchupConfig& config() const noexcept {
    return config_;
  }

  void set_config(MtpKvCatchupConfig cfg) noexcept { config_ = cfg; }

  // Reset planner to a synchronized prefill length (rows [0, prefill_len) clean).
  void reset(uint32_t prefill_clean_len = 0u) noexcept {
    round_base_pos_ = prefill_clean_len;
    clean_kv_len_ = prefill_clean_len;
    draft_kv_len_ = prefill_clean_len;
    stats_ = {};
  }

  // Mark start of a new speculative drafting round at the current clean position.
  void begin_round(uint32_t base_pos) noexcept {
    round_base_pos_ = base_pos;
    if (clean_kv_len_ > base_pos) {
      clean_kv_len_ = base_pos;
    }
    draft_kv_len_ = clean_kv_len_;
  }

  // Record a draft KV row write during speculative drafting.
  // `used_verified_target_hidden` is true for step 0 (which consumes the verified
  // target hidden state and committed token) and false for speculative steps >= 1.
  void record_draft_kv_write(uint32_t row_pos,
                             bool used_verified_target_hidden) noexcept {
    const uint32_t next_pos =
        (row_pos < (std::numeric_limits<uint32_t>::max)()) ? (row_pos + 1u) : row_pos;
    if (used_verified_target_hidden && row_pos == clean_kv_len_) {
      clean_kv_len_ = next_pos;
    }
    if (next_pos > draft_kv_len_) {
      draft_kv_len_ = next_pos;
    }
  }

  [[nodiscard]] bool is_row_clean(uint32_t row_pos) const noexcept {
    return row_pos < clean_kv_len_;
  }

  [[nodiscard]] uint32_t clean_kv_len() const noexcept { return clean_kv_len_; }
  [[nodiscard]] uint32_t draft_kv_len() const noexcept { return draft_kv_len_; }
  [[nodiscard]] const MtpKvCatchupStats& stats() const noexcept { return stats_; }

  // Compute exact minimal dirty-row catchup plan after target verification.
  // `accepted_count` is the number of accepted speculative draft tokens in [0, K].
  [[nodiscard]] MtpKvCatchupPlan plan_catchup(uint32_t accepted_count) const noexcept {
    const uint32_t clamped_accepted =
        (std::min)(accepted_count, static_cast<uint32_t>(config_.max_draft_tokens));
    // Total committed prefix length (root token at round_base_pos + accepted drafts).
    const uint64_t committed64 = static_cast<uint64_t>(round_base_pos_) + 1ULL +
                                 static_cast<uint64_t>(clamped_accepted);
    const uint32_t committed_len = static_cast<uint32_t>(
        (std::min)(committed64, static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())));
    const uint32_t naive_rows =
        (clamped_accepted < (std::numeric_limits<uint32_t>::max)()) ? (clamped_accepted + 1u)
                                                                    : clamped_accepted;

    MtpKvCatchupPlan plan{};
    plan.round_base_pos = round_base_pos_;
    plan.new_clean_kv_len = committed_len;
    plan.stale_rows_truncated =
        (draft_kv_len_ > committed_len) ? (draft_kv_len_ - committed_len) : 0u;

    if (!config_.enabled) {
      // Default-OFF: conservative baseline rewrites [round_base_pos_, committed_len).
      plan.clean_prefix_len = round_base_pos_;
      plan.catchup_start_row = round_base_pos_;
      plan.catchup_row_count = naive_rows;
      plan.rows_elided = 0u;
      plan.skip_catchup_kernel = false;
      plan.elision_active = false;
      return plan;
    }

    const uint32_t preserved_clean = (std::min)(clean_kv_len_, committed_len);
    const uint32_t dirty_rows =
        (committed_len > preserved_clean) ? (committed_len - preserved_clean) : 0u;

    plan.clean_prefix_len = preserved_clean;
    plan.catchup_start_row = preserved_clean;
    plan.catchup_row_count = dirty_rows;
    plan.rows_elided = (naive_rows > dirty_rows) ? (naive_rows - dirty_rows) : 0u;
    plan.skip_catchup_kernel =
        (dirty_rows == 0u) && config_.elide_zero_accept_catchup;
    plan.elision_active = true;
    return plan;
  }

  // Apply the catchup plan and advance planner state + telemetry.
  void commit_catchup(const MtpKvCatchupPlan& plan,
                      uint32_t accepted_count) noexcept {
    clean_kv_len_ = plan.new_clean_kv_len;
    draft_kv_len_ = plan.new_clean_kv_len;
    round_base_pos_ = plan.new_clean_kv_len;

    ++stats_.total_rounds;
    if (accepted_count == 0u) {
      ++stats_.zero_accept_rounds;
    }
    if (plan.skip_catchup_kernel) {
      ++stats_.skipped_catchup_kernels;
    }
    stats_.total_rows_written += plan.catchup_row_count;
    stats_.total_rows_elided += plan.rows_elided;
    stats_.total_stale_rows_truncated += plan.stale_rows_truncated;
  }

 private:
  MtpKvCatchupConfig config_{};
  uint32_t round_base_pos_ = 0u;
  uint32_t clean_kv_len_ = 0u;
  uint32_t draft_kv_len_ = 0u;
  MtpKvCatchupStats stats_{};
};

}  // namespace strata::spec::r21
