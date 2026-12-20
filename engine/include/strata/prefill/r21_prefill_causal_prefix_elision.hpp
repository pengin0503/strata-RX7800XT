#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace strata::prefill::r21 {

// Explicit opt-in configuration (strictly default-OFF until physical RX 7800 XT A/B passes).
// No environment-variable reads or hidden global state.
struct PrefillCausalPrefixElisionConfig {
  bool enable_causal_tile_elision = false;
  bool enable_prefix_block_reuse = false;
  uint32_t m_tile = 64;
  uint32_t n_tile = 64;
  uint32_t prefix_block_tokens = 256;
  // Longest-Processing-Time-first Q-row ordering improves RDNA3 60-CU wave balance.
  bool sort_longest_rows_first = true;
  // Keep at least one suffix token for next-token logit emission when a prompt matches 100%.
  bool keep_min_one_suffix_token = true;
};

enum class CausalTileKind : uint8_t {
  FullUnmasked = 0,     // Every (q, k) in tile satisfies k <= kv_offset + q (skip inner mask)
  PartialDiagonal = 1,  // Tile straddles causal diagonal (apply exact causal mask)
  StrictlyFuture = 2    // Every (q, k) in tile satisfies k > kv_offset + q (elidable)
};

struct CausalTileDesc {
  uint32_t m_tile_idx = 0;
  uint32_t n_tile_idx = 0;
  uint32_t q_start = 0;
  uint32_t q_end = 0;  // exclusive
  uint32_t k_start = 0;
  uint32_t k_end = 0;  // exclusive
  CausalTileKind kind = CausalTileKind::FullUnmasked;
};

struct CausalRowSchedule {
  uint32_t m_tile_idx = 0;
  uint32_t q_start = 0;
  uint32_t q_end = 0;  // exclusive
  uint32_t n_tile_begin = 0;
  uint32_t n_tile_end = 0;  // exclusive active N-tile bound
  uint32_t full_tile_count = 0;
  uint32_t partial_tile_count = 0;
  uint32_t elided_tile_count = 0;
};

struct CausalTileSchedule {
  uint32_t q_len = 0;
  uint32_t kv_offset = 0;
  uint32_t kv_len = 0;
  uint32_t m_tile = 0;
  uint32_t n_tile = 0;
  uint32_t m_blocks = 0;
  uint32_t n_blocks = 0;
  uint64_t total_rect_tiles = 0;
  uint64_t active_tiles = 0;
  uint64_t full_unmasked_tiles = 0;
  uint64_t partial_diagonal_tiles = 0;
  uint64_t elided_future_tiles = 0;
  bool elision_enabled = false;
  std::vector<CausalRowSchedule> rows;
  std::vector<CausalTileDesc> worklist;

  [[nodiscard]] double tile_elision_ratio() const noexcept {
    if (total_rect_tiles == 0) {
      return 0.0;
    }
    return static_cast<double>(elided_future_tiles) / static_cast<double>(total_rect_tiles);
  }
};

class PrefillCausalTileScheduler {
 public:
  static constexpr uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (b == 0 || a == 0) ? 0u : ((a - 1u) / b) + 1u;
  }

  // Exact classification of a single (q_start..q_end-1) x (k_start..k_end-1) tile.
  // Invariant: query q attends to key k iff k <= kv_offset + q.
  [[nodiscard]] static constexpr CausalTileKind classify_tile(
      uint32_t q_start,
      uint32_t q_end,
      uint32_t k_start,
      uint32_t k_end,
      uint32_t kv_offset) noexcept {
    if (q_start >= q_end || k_start >= k_end) {
      return CausalTileKind::StrictlyFuture;
    }
    const uint64_t abs_q_min = static_cast<uint64_t>(kv_offset) + static_cast<uint64_t>(q_start);
    const uint64_t abs_q_max = static_cast<uint64_t>(kv_offset) + static_cast<uint64_t>(q_end - 1u);
    const uint64_t k_min = static_cast<uint64_t>(k_start);
    const uint64_t k_max = static_cast<uint64_t>(k_end - 1u);

    if (k_min > abs_q_max) {
      return CausalTileKind::StrictlyFuture;
    }
    if (k_max <= abs_q_min) {
      return CausalTileKind::FullUnmasked;
    }
    return CausalTileKind::PartialDiagonal;
  }

  // Build exact lower-triangular + diagonal tile worklist before WMMA staging.
  [[nodiscard]] static CausalTileSchedule build_schedule(
      uint32_t q_len,
      uint32_t kv_offset,
      const PrefillCausalPrefixElisionConfig& config) {
    CausalTileSchedule out{};
    out.q_len = q_len;
    out.kv_offset = kv_offset;
    out.m_tile = (config.m_tile > 0) ? config.m_tile : 64u;
    out.n_tile = (config.n_tile > 0) ? config.n_tile : 64u;
    out.elision_enabled = config.enable_causal_tile_elision;

    const uint64_t kv_len_64 =
        static_cast<uint64_t>(kv_offset) + static_cast<uint64_t>(q_len);
    if (q_len == 0 || kv_len_64 == 0 ||
        kv_len_64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      out.kv_len = 0;
      return out;
    }
    out.kv_len = static_cast<uint32_t>(kv_len_64);

    out.m_blocks = ceil_div(q_len, out.m_tile);
    out.n_blocks = ceil_div(out.kv_len, out.n_tile);
    out.total_rect_tiles =
        static_cast<uint64_t>(out.m_blocks) * static_cast<uint64_t>(out.n_blocks);

    out.rows.reserve(out.m_blocks);

    uint64_t estimated_worklist = out.elision_enabled
                                      ? (out.total_rect_tiles / 2u + out.m_blocks + out.n_blocks)
                                      : out.total_rect_tiles;
    out.worklist.reserve(static_cast<size_t>(estimated_worklist));

    for (uint32_t m_idx = 0; m_idx < out.m_blocks; ++m_idx) {
      const uint32_t q_start = m_idx * out.m_tile;
      const uint32_t q_end = static_cast<uint32_t>((std::min)(
          static_cast<uint64_t>(q_len),
          static_cast<uint64_t>(q_start) + static_cast<uint64_t>(out.m_tile)));
      const uint64_t abs_q_max =
          static_cast<uint64_t>(kv_offset) + static_cast<uint64_t>(q_end - 1u);

      // Maximum key tile index whose k_start <= abs_q_max.
      const uint64_t active_n_end_64 =
          (abs_q_max / static_cast<uint64_t>(out.n_tile)) + 1u;
      const uint32_t max_active_n_end = static_cast<uint32_t>((std::min)(
          static_cast<uint64_t>(out.n_blocks), active_n_end_64));
      const uint32_t row_n_end = out.elision_enabled ? max_active_n_end : out.n_blocks;

      CausalRowSchedule row{};
      row.m_tile_idx = m_idx;
      row.q_start = q_start;
      row.q_end = q_end;
      row.n_tile_begin = 0;
      row.n_tile_end = row_n_end;

      if (out.elision_enabled) {
        row.elided_tile_count = out.n_blocks - max_active_n_end;
        out.elided_future_tiles += row.elided_tile_count;
      }

      for (uint32_t n_idx = 0; n_idx < row_n_end; ++n_idx) {
        const uint32_t k_start = n_idx * out.n_tile;
        const uint32_t k_end = static_cast<uint32_t>((std::min)(
            static_cast<uint64_t>(out.kv_len),
            static_cast<uint64_t>(k_start) + static_cast<uint64_t>(out.n_tile)));
        const CausalTileKind kind = classify_tile(q_start, q_end, k_start, k_end, kv_offset);

        if (kind == CausalTileKind::FullUnmasked) {
          ++row.full_tile_count;
          ++out.full_unmasked_tiles;
        } else if (kind == CausalTileKind::PartialDiagonal) {
          ++row.partial_tile_count;
          ++out.partial_diagonal_tiles;
        }

        out.worklist.push_back(CausalTileDesc{
            .m_tile_idx = m_idx,
            .n_tile_idx = n_idx,
            .q_start = q_start,
            .q_end = q_end,
            .k_start = k_start,
            .k_end = k_end,
            .kind = kind,
        });
      }

      out.rows.push_back(row);
    }

    out.active_tiles = static_cast<uint64_t>(out.worklist.size());

    if (config.sort_longest_rows_first && out.rows.size() > 1) {
      std::stable_sort(
          out.rows.begin(),
          out.rows.end(),
          [](const CausalRowSchedule& a, const CausalRowSchedule& b) {
            const uint32_t len_a = a.n_tile_end - a.n_tile_begin;
            const uint32_t len_b = b.n_tile_end - b.n_tile_begin;
            if (len_a != len_b) {
              return len_a > len_b;
            }
            return a.m_tile_idx > b.m_tile_idx;
          });
    }

    return out;
  }
};

struct PrefixBlockEntry {
  uint32_t block_index = 0;
  uint32_t token_offset = 0;
  uint64_t rolling_hash = 0;
  std::vector<int32_t> tokens;
};

struct PrefixReusePlan {
  uint32_t block_size = 0;
  uint32_t total_prompt_tokens = 0;
  uint32_t reused_blocks = 0;
  uint32_t reused_tokens = 0;
  uint32_t suffix_offset = 0;
  uint32_t suffix_tokens = 0;
  uint32_t hash_comparisons = 0;
  uint32_t exact_verifications = 0;
  uint32_t hash_collisions_rejected = 0;
  bool reuse_enabled = false;

  [[nodiscard]] double prefix_elision_ratio() const noexcept {
    if (total_prompt_tokens == 0) {
      return 0.0;
    }
    return static_cast<double>(reused_tokens) / static_cast<double>(total_prompt_tokens);
  }
};

class PrefixBlockHashReusePlanner {
 public:
  using BlockHashFn = uint64_t (*)(uint64_t prev_hash, std::span<const int32_t> block_tokens);

  // Deterministic 64-bit SplitMix64 rolling block hash (fast index only; never trusted alone).
  [[nodiscard]] static uint64_t default_rolling_block_hash(
      uint64_t prev_hash,
      std::span<const int32_t> block_tokens) noexcept {
    uint64_t h = prev_hash ^ 0x9E3779B97F4A7C15ULL;
    for (int32_t tok : block_tokens) {
      uint64_t z = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9E3779B97F4A7C15ULL;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      z = z ^ (z >> 31);
      h ^= z + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    h ^= static_cast<uint64_t>(block_tokens.size());
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
  }

  explicit PrefixBlockHashReusePlanner(
      uint32_t block_size = 256,
      BlockHashFn hash_fn = &default_rolling_block_hash)
      : block_size_(block_size > 0 ? block_size : 256u),
        hash_fn_(hash_fn != nullptr ? hash_fn : &default_rolling_block_hash) {}

  void clear() noexcept { cached_blocks_.clear(); }

  [[nodiscard]] uint32_t block_size() const noexcept { return block_size_; }
  [[nodiscard]] size_t cached_block_count() const noexcept { return cached_blocks_.size(); }
  [[nodiscard]] uint32_t cached_token_count() const noexcept {
    return static_cast<uint32_t>(cached_blocks_.size()) * block_size_;
  }

  // Commit full blocks from a completed prefill sequence into the prefix cache.
  void commit_prefix(std::span<const int32_t> tokens) {
    cached_blocks_.clear();
    const size_t full_blocks = tokens.size() / static_cast<size_t>(block_size_);
    cached_blocks_.reserve(full_blocks);

    uint64_t rolling = 0;
    for (size_t b = 0; b < full_blocks; ++b) {
      const size_t offset = b * static_cast<size_t>(block_size_);
      const std::span<const int32_t> slice = tokens.subspan(offset, block_size_);
      rolling = hash_fn_(rolling, slice);

      PrefixBlockEntry entry{};
      entry.block_index = static_cast<uint32_t>(b);
      entry.token_offset = static_cast<uint32_t>(offset);
      entry.rolling_hash = rolling;
      entry.tokens.assign(slice.begin(), slice.end());
      cached_blocks_.push_back(std::move(entry));
    }
  }

  // Plan exact prefix reuse: hash matches are ALWAYS followed by exact token-ID verification.
  [[nodiscard]] PrefixReusePlan plan_reuse(
      std::span<const int32_t> prompt_tokens,
      const PrefillCausalPrefixElisionConfig& config) const {
    PrefixReusePlan plan{};
    plan.block_size = block_size_;
    plan.total_prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    plan.suffix_offset = 0;
    plan.suffix_tokens = plan.total_prompt_tokens;
    plan.reuse_enabled = config.enable_prefix_block_reuse;

    if (!config.enable_prefix_block_reuse || cached_blocks_.empty() || prompt_tokens.empty()) {
      return plan;
    }

    const size_t prompt_full_blocks = prompt_tokens.size() / static_cast<size_t>(block_size_);
    const size_t candidate_blocks = (std::min)(cached_blocks_.size(), prompt_full_blocks);

    uint64_t rolling = 0;
    uint32_t matched_blocks = 0;

    for (size_t b = 0; b < candidate_blocks; ++b) {
      const size_t offset = b * static_cast<size_t>(block_size_);
      const std::span<const int32_t> slice = prompt_tokens.subspan(offset, block_size_);
      const uint64_t candidate_hash = hash_fn_(rolling, slice);
      ++plan.hash_comparisons;

      if (candidate_hash != cached_blocks_[b].rolling_hash) {
        break;
      }

      // Mandatory exact token-ID comparison (never hash-only).
      ++plan.exact_verifications;
      const auto& cached = cached_blocks_[b].tokens;
      if (cached.size() != slice.size() ||
          !std::equal(cached.begin(), cached.end(), slice.begin())) {
        ++plan.hash_collisions_rejected;
        break;
      }

      rolling = candidate_hash;
      ++matched_blocks;
    }

    if (config.keep_min_one_suffix_token && matched_blocks > 0) {
      const uint32_t matched_tokens = matched_blocks * block_size_;
      if (matched_tokens >= plan.total_prompt_tokens) {
        --matched_blocks;
      }
    }

    plan.reused_blocks = matched_blocks;
    plan.reused_tokens = matched_blocks * block_size_;
    plan.suffix_offset = plan.reused_tokens;
    plan.suffix_tokens = plan.total_prompt_tokens - plan.reused_tokens;
    return plan;
  }

 private:
  uint32_t block_size_ = 256;
  BlockHashFn hash_fn_ = &default_rolling_block_hash;
  std::vector<PrefixBlockEntry> cached_blocks_;
};

struct CombinedPrefillElisionPlan {
  PrefixReusePlan prefix_plan;
  CausalTileSchedule tile_schedule;
  uint64_t naive_full_rect_tiles = 0;
  uint64_t naive_full_causal_tiles = 0;

  [[nodiscard]] double total_tile_reduction_vs_full_rect() const noexcept {
    if (naive_full_rect_tiles == 0) {
      return 0.0;
    }
    return 1.0 - (static_cast<double>(tile_schedule.active_tiles) /
                  static_cast<double>(naive_full_rect_tiles));
  }

  [[nodiscard]] double total_tile_reduction_vs_full_causal() const noexcept {
    if (naive_full_causal_tiles == 0) {
      return 0.0;
    }
    return 1.0 - (static_cast<double>(tile_schedule.active_tiles) /
                  static_cast<double>(naive_full_causal_tiles));
  }
};

[[nodiscard]] inline CombinedPrefillElisionPlan build_combined_prefill_plan(
    const PrefixBlockHashReusePlanner& planner,
    std::span<const int32_t> prompt_tokens,
    const PrefillCausalPrefixElisionConfig& config) {
  CombinedPrefillElisionPlan combined{};
  combined.prefix_plan = planner.plan_reuse(prompt_tokens, config);
  combined.tile_schedule = PrefillCausalTileScheduler::build_schedule(
      combined.prefix_plan.suffix_tokens, combined.prefix_plan.reused_tokens, config);

  const uint32_t total_tokens = static_cast<uint32_t>(prompt_tokens.size());
  const uint32_t m_tile = (config.m_tile > 0) ? config.m_tile : 64u;
  const uint32_t n_tile = (config.n_tile > 0) ? config.n_tile : 64u;
  const uint32_t full_m = PrefillCausalTileScheduler::ceil_div(total_tokens, m_tile);
  const uint32_t full_n = PrefillCausalTileScheduler::ceil_div(total_tokens, n_tile);
  combined.naive_full_rect_tiles = static_cast<uint64_t>(full_m) * static_cast<uint64_t>(full_n);

  PrefillCausalPrefixElisionConfig full_causal_cfg = config;
  full_causal_cfg.enable_causal_tile_elision = true;
  full_causal_cfg.sort_longest_rows_first = false;
  const auto full_causal =
      PrefillCausalTileScheduler::build_schedule(total_tokens, 0u, full_causal_cfg);
  combined.naive_full_causal_tiles = full_causal.active_tiles;

  return combined;
}

}  // namespace strata::prefill::r21
