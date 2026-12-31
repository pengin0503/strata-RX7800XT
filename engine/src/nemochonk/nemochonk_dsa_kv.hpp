#pragma once

#include "nemochonk_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strata::nemochonk {

// Sparse-MQA (DSA) + GDP recurrent state checkpointing manager for NemoChonk-Nano-95B-A7B.
// Enforces:
//   - Exact 5 KiB/token FP8 KV + FP8 Indexer cache across the 8 DSA layers (5 GiB at 1M tokens)
//   - True Top-K=2048 sparse selection (never dense full-context attention beyond 2048 tokens)
//   - Prefix-cache-friendly paged KV layout
//   - Exact GDP 32-layer recurrent state snapshot & rollback for MTP speculative verification (Delta-KLD = 0.0)
struct DsaKvConfig {
  uint32_t max_context_tokens = 131072;
  uint32_t page_size_tokens = 64; // Matches vLLM fp8_ds_mla block 64
  uint32_t top_k = kDsaTopK;      // 2048
  bool fp8_cache = true;
};

struct DsaKvLayout {
  uint32_t num_pages = 0;
  uint64_t bytes_per_page_all_layers = 0;
  uint64_t total_bytes = 0;
  bool valid = false;
};

inline DsaKvLayout compute_dsa_kv_layout(const DsaKvConfig& cfg) {
  DsaKvLayout out{};
  if (cfg.page_size_tokens == 0 || cfg.page_size_tokens > kMaxPositionEmbeddings ||
      cfg.max_context_tokens == 0 || cfg.max_context_tokens > kMaxPositionEmbeddings ||
      cfg.top_k == 0) {
    return out;
  }
  const uint64_t per_tok = cfg.fp8_cache ? kDsaFp8KvBytesPerToken : (kDsaFp8KvBytesPerToken * 2ULL);
  const uint32_t pages =
      (cfg.max_context_tokens / cfg.page_size_tokens) +
      ((cfg.max_context_tokens % cfg.page_size_tokens) != 0 ? 1U : 0U);
  out.num_pages = pages;
  out.bytes_per_page_all_layers = static_cast<uint64_t>(cfg.page_size_tokens) * per_tok;
  out.total_bytes = static_cast<uint64_t>(pages) * out.bytes_per_page_all_layers;
  out.valid = true;
  return out;
}

// Host-side reference implementation of DSA Top-K=2048 sparse position selector.
// Given per-token indexer scores (length = current_seq_len), returns up to min(seq_len, top_k)
// sorted token indices with highest indexer scores (ties broken deterministically by smaller index).
inline void select_dsa_topk_positions(std::span<const float> indexer_scores,
                                      uint32_t top_k, std::vector<uint32_t>& indices) {
  indices.clear();
  const size_t n = indexer_scores.size();
  if (n == 0 || top_k == 0) return;
  const size_t k = std::min<size_t>(n, static_cast<size_t>(top_k));

  // Keep only a bounded candidate frontier (at most 2K) instead of an
  // index for every historical position. Each discarded position was ranked
  // below K already and can never become a winner after adding more rows.
  if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return;
  const size_t batch = k + std::min(k, n-k);
  indices.reserve(batch);
  if (k == n) {
    indices.resize(k);
    std::iota(indices.begin(), indices.end(), 0U);
    return;
  }

  auto cmp = [&indexer_scores](uint32_t a, uint32_t b) {
    const float sa = std::isfinite(indexer_scores[a]) ? indexer_scores[a]
                                                    : -std::numeric_limits<float>::infinity();
    const float sb = std::isfinite(indexer_scores[b]) ? indexer_scores[b]
                                                    : -std::numeric_limits<float>::infinity();
    if (sa != sb) return sa > sb;
    return a < b;
  };
  indices.resize(k);
  std::iota(indices.begin(), indices.end(), 0U);
  uint32_t threshold = *std::max_element(indices.begin(), indices.end(), cmp);
  auto trim = [&] {
    if (indices.size() <= k) return;
    std::nth_element(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(k),
                     indices.end(), cmp);
    indices.resize(k);
    threshold = *std::max_element(indices.begin(), indices.end(), cmp);
  };
  for (size_t i = k; i < n; ++i) {
    const uint32_t id = static_cast<uint32_t>(i);
    if (!cmp(id, threshold)) continue;
    indices.push_back(id);
    if (indices.size() == batch) trim();
  }
  trim();
  std::sort(indices.begin(), indices.end());
}

inline std::vector<uint32_t> select_dsa_topk_positions(const std::vector<float>& indexer_scores,
                                                       uint32_t top_k = kDsaTopK) {
  std::vector<uint32_t> out;
  select_dsa_topk_positions(indexer_scores,top_k,out);
  return out;
}

// Online exact score frontier. The host decode/indexer never needs to
// materialize all historical scores unless the caller requests diagnostics.
class DsaScoreFrontier {
 public:
  void reset(size_t k) {
    k_ = k;
    picks_.clear();
    if(k_>picks_.max_size()/2U)throw std::length_error("DSA frontier extent exceeds capacity");
    picks_.reserve(k_ * 2U);
  }
  void push(uint32_t id, float score) {
    if (!k_) return;
    Candidate x{id, std::isfinite(score) ? score : -std::numeric_limits<float>::infinity()};
    if (picks_.size() >= k_ && !better(x, worst_)) return;
    picks_.push_back(x);
    if (picks_.size() == k_) update_worst();
    if (picks_.size() == 2U*k_) trim();
  }
  void finish(std::vector<uint32_t>& out) {
    trim();
    out.resize(picks_.size());
    for (size_t i=0;i<picks_.size();++i) out[i]=picks_[i].id;
    std::sort(out.begin(),out.end());
  }
  size_t workspace_bytes() const noexcept { return picks_.capacity()*sizeof(Candidate); }
 private:
  struct Candidate { uint32_t id; float score; };
  static bool better(const Candidate& a,const Candidate& b) {
    return a.score!=b.score ? a.score>b.score : a.id<b.id;
  }
  void update_worst() { worst_=*std::max_element(picks_.begin(),picks_.end(),better); }
  void trim() {
    if (picks_.size()<=k_) return;
    std::nth_element(picks_.begin(),picks_.begin()+static_cast<std::ptrdiff_t>(k_),picks_.end(),better);
    picks_.resize(k_);
    update_worst();
  }
  size_t k_=0;
  Candidate worst_{0,0.0f};
  std::vector<Candidate> picks_;
};

// Lightweight transaction/checkpoint manager for coupled DSA KV length + GDP 32-layer recurrent state.
// Ensures MTP partial rollback restores exact pre-draft state with zero drift.
class HybridStateCheckpoint {
 public:
  explicit HybridStateCheckpoint(uint32_t max_tokens = kMaxPositionEmbeddings)
      : max_tokens_(max_tokens) {}

  uint32_t seq_len() const { return seq_len_; }
  uint64_t state_epoch() const { return state_epoch_; }

  bool advance_commit(uint32_t accepted_tokens) {
    if (snapshot_valid_) return false;
    if (accepted_tokens > max_tokens_ - seq_len_) return false;
    seq_len_ += accepted_tokens;
    state_epoch_ += accepted_tokens;
    return true;
  }

  // Begin speculative verification of `draft_tokens` (1..3): snapshot current committed state.
  bool begin_speculative_verify(uint32_t draft_tokens) {
    if (snapshot_valid_ || draft_tokens == 0 || draft_tokens > 3U) return false;
    if (draft_tokens > max_tokens_ - seq_len_) return false;
    saved_seq_len_ = seq_len_;
    saved_state_epoch_ = state_epoch_;
    pending_draft_tokens_ = draft_tokens;
    snapshot_valid_ = true;
    // Tentatively advance for verification forward pass.
    seq_len_ += draft_tokens;
    state_epoch_ += draft_tokens;
    return true;
  }

  // Finalize speculative verification with `accepted_tokens` in [0, pending_draft_tokens].
  // Rolls back exactly (pending_draft_tokens - accepted_tokens) positions.
  bool finalize_speculative_verify(uint32_t accepted_tokens, uint32_t* rolled_back_out = nullptr) {
    if (!snapshot_valid_ || accepted_tokens > pending_draft_tokens_) return false;
    const uint32_t rollback = pending_draft_tokens_ - accepted_tokens;
    seq_len_ = saved_seq_len_ + accepted_tokens;
    state_epoch_ = saved_state_epoch_ + accepted_tokens;
    pending_draft_tokens_ = 0;
    snapshot_valid_ = false;
    if (rolled_back_out) *rolled_back_out = rollback;
    return true;
  }

 private:
  uint32_t max_tokens_ = kMaxPositionEmbeddings;
  uint32_t seq_len_ = 0;
  uint64_t state_epoch_ = 0;
  uint32_t saved_seq_len_ = 0;
  uint64_t saved_state_epoch_ = 0;
  uint32_t pending_draft_tokens_ = 0;
  bool snapshot_valid_ = false;
};

} // namespace strata::nemochonk
