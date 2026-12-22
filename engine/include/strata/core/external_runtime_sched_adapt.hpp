#pragma once
// Wave s11p71: Clean-room Runtime, KV Cache, Hybrid CPU/GPU & Speculative Decoding
// adaptations from external upstream repositories for RX 7800 XT (16 GiB VRAM) +
// Ryzen 7 9700X (8C/16T Zen 5, 32 GiB DDR5, 0-SSD / swap=0):
//   - Track 2: vllm-project/vllm (APC 3-tier free queue, SplitMix64 chain hash, dual-budget chunked prefill)
//   - Track 4: sgl-project/sglang (SLRU, T-LRU tel_safe, coalesce policy, OnlineAcceptanceEstimator, AdaptiveStepSlot, UTF-8 flush)
//   - Track 5: kvcache-ai/ktransformers (alignas(64) WorkerState/AtomicCell, 7+1 Zen 5 pinning, kPermMinRows=16, QK_K=256 shard)
//   - Track 6: ikawrakow/ik_llama.cpp (is_forbidden_repack_tensor, Zen 5 nrc_y>=16 online dequant, -ot override parser)
//   - Track 7: turboderp-org/exllamav3 (protected_hashes eviction, modal shift_adjust defrag, DraftConfidenceCalibrator)
//   - Track 10: SafeAILab/EAGLE & mlc-ai/mlc-llm (calibrated dynamic draft tree, 32B row_mask[16], EAGLE-3 d2t, AutoSpecDecode)
//
// Zero runtime env calls, zero duplicate SSOT helpers, pure C++20.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::core::ext_sched {

// ============================================================================
// Track 2: vLLM APC 3-Tier Free Queue, SplitMix64 Chain Hash & Chunked Prefill
// ============================================================================
[[nodiscard]] constexpr uint64_t splitmix64_step(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

[[nodiscard]] inline uint64_t chain_kv_page_hash(
    uint64_t parent_hash, const int32_t* tokens, size_t n_tokens, uint64_t extra_salt = 0ULL) noexcept {
  uint64_t h = splitmix64_step(parent_hash ^ extra_salt);
  if (tokens != nullptr) {
    for (size_t i = 0; i < n_tokens; ++i) {
      h = splitmix64_step(h ^ static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
    }
  }
  return h;
}

[[nodiscard]] constexpr bool is_kv_page_writable(uint32_t ref_count, bool has_committed_hash) noexcept {
  return (ref_count == 1U) && !has_committed_hash;
}

// 3-tier APC free queue:
//   1) Uncached LIFO (prepend -> popped first)
//   2) Deprioritized partial/draft blocks (middle tier -> popped before cached LRU)
//   3) Cached FIFO LRU (append -> popped last)
class ApcThreeTierFreeQueue {
 public:
  void push_uncached(uint32_t block_id) { uncached_lifo_.push_front(block_id); }
  void push_deprioritized(uint32_t block_id) { deprioritized_.push_back(block_id); }
  void push_cached_lru(uint32_t block_id) { cached_lru_.push_back(block_id); }

  [[nodiscard]] size_t size() const noexcept {
    return uncached_lifo_.size() + deprioritized_.size() + cached_lru_.size();
  }

  [[nodiscard]] bool pop_one(uint32_t& out_block_id) {
    if (!uncached_lifo_.empty()) {
      out_block_id = uncached_lifo_.front();
      uncached_lifo_.pop_front();
      return true;
    }
    if (!deprioritized_.empty()) {
      out_block_id = deprioritized_.front();
      deprioritized_.pop_front();
      return true;
    }
    if (!cached_lru_.empty()) {
      out_block_id = cached_lru_.front();
      cached_lru_.pop_front();
      return true;
    }
    return false;
  }

  // Multi-block allocation sorted in ascending block_id order for coalesced KV access.
  [[nodiscard]] std::vector<uint32_t> alloc_sorted(size_t count) {
    std::vector<uint32_t> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      uint32_t id = 0U;
      if (!pop_one(id)) break;
      out.push_back(id);
    }
    std::sort(out.begin(), out.end());
    return out;
  }

 private:
  std::deque<uint32_t> uncached_lifo_;
  std::deque<uint32_t> deprioritized_;
  std::deque<uint32_t> cached_lru_;
};

// vLLM dual-budget chunked prefill with solo-request long_prefill_token_threshold bypass.
[[nodiscard]] constexpr uint32_t compute_chunked_prefill_budget(
    uint32_t num_new_tokens,
    uint32_t token_budget,
    uint32_t input_budget,
    uint32_t draft_slots,
    uint32_t long_prefill_threshold,
    uint32_t num_running,
    uint32_t num_waiting) noexcept {
  const uint32_t avail_input = (input_budget > draft_slots) ? (input_budget - draft_slots) : 0U;
  uint32_t limit = std::min(num_new_tokens, std::min(token_budget, avail_input));
  const bool solo_request = (num_running + num_waiting) <= 1U;
  if (!solo_request && long_prefill_threshold > 0U && limit > long_prefill_threshold) {
    limit = long_prefill_threshold;
  }
  return limit;
}

// ============================================================================
// Track 4: SGLang SLRU/T-LRU, Coalesce, OnlineAcceptanceEstimator & UTF-8 Flush
// ============================================================================
enum class SlruSegment : uint8_t { kProbationary = 0, kProtected = 1 };

struct SlruEntry {
  uint32_t hit_count = 0U;
  SlruSegment segment = SlruSegment::kProbationary;

  void record_hit(uint32_t protected_threshold = 2U) noexcept {
    ++hit_count;
    if (hit_count >= protected_threshold) {
      segment = SlruSegment::kProtected;
    }
  }
};

// T-LRU tel_safe tail trimming: never evict past the branch high-water mark.
[[nodiscard]] constexpr size_t tlru_safe_trim_len(
    size_t node_len, size_t branch_high_water, size_t requested_evict) noexcept {
  const size_t evictable = (node_len > branch_high_water) ? (node_len - branch_high_water) : 0U;
  return (requested_evict < evictable) ? requested_evict : evictable;
}

struct CoalescePolicy {
  float fill_ratio = 0.90f;
  uint32_t stall_ticks = 10U;
  uint32_t ttft_ticks = 200U;
  uint32_t partial_ticks = 100U;
  uint32_t max_delay_ms = 5000U;

  [[nodiscard]] constexpr bool should_dispatch_now(
      uint32_t current_batch,
      uint32_t max_batch,
      uint32_t idle_ticks,
      uint32_t oldest_wait_ticks,
      uint32_t elapsed_ms,
      bool has_prefill) const noexcept {
    if (current_batch == 0U || max_batch == 0U) return false;
    if (static_cast<float>(current_batch) >= fill_ratio * static_cast<float>(max_batch)) return true;
    if (elapsed_ms >= max_delay_ms) return true;
    if (has_prefill && oldest_wait_ticks >= ttft_ticks) return true;
    if (idle_ticks >= stall_ticks) return true;
    if (oldest_wait_ticks >= partial_ticks) return true;
    return false;
  }
};

// Lossless online logistic acceptance estimator on draft top-1 probability q_max_k
// (8-iteration damped Newton-Raphson with prior regularization & exponential decay).
class OnlineAcceptanceEstimator {
 public:
  static constexpr float kInitSlope = 0.5f;
  static constexpr float kInitIntercept = -0.2f;
  static constexpr float kHistoryDecay = 0.75f;
  static constexpr float kPriorWeight = 1.0f;
  static constexpr int kNewtonIters = 8;
  static constexpr uint32_t kRefitInterval = 100U;

  [[nodiscard]] float predict_accept_prob(float q_max_k) const noexcept {
    const float q = std::clamp(q_max_k, 1e-6f, 1.0f - 1e-6f);
    const float z = slope_ * std::log(q / (1.0f - q)) + intercept_;
    return 1.0f / (1.0f + std::exp(-std::clamp(z, -20.0f, 20.0f)));
  }

  void observe(float q_max_k, bool accepted) {
    const float q = std::clamp(q_max_k, 1e-6f, 1.0f - 1e-6f);
    const float x = std::log(q / (1.0f - q));
    obs_.push_back({x, accepted ? 1.0f : 0.0f, 1.0f});
    if (obs_.size() > 512U) obs_.pop_front();
    ++since_refit_;
    if (since_refit_ >= kRefitInterval) {
      refit();
      since_refit_ = 0U;
    }
  }

  void refit() noexcept {
    if (obs_.empty()) return;
    float w = slope_;
    float b = intercept_;
    for (int it = 0; it < kNewtonIters; ++it) {
      double g0 = kPriorWeight * (w - kInitSlope);
      double g1 = kPriorWeight * (b - kInitIntercept);
      double h00 = kPriorWeight;
      double h01 = 0.0;
      double h11 = kPriorWeight;
      double weight = 1.0;
      for (auto rit = obs_.rbegin(); rit != obs_.rend(); ++rit) {
        const double z = std::clamp(static_cast<double>(w) * rit->x + static_cast<double>(b), -20.0, 20.0);
        const double p = 1.0 / (1.0 + std::exp(-z));
        const double err = p - rit->y;
        const double var = std::max(p * (1.0 - p), 1e-6);
        g0 += weight * err * rit->x;
        g1 += weight * err;
        h00 += weight * var * rit->x * rit->x;
        h01 += weight * var * rit->x;
        h11 += weight * var;
        weight *= kHistoryDecay;
      }
      const double det = h00 * h11 - h01 * h01;
      if (det <= 1e-12) break;
      const double dw = (h11 * g0 - h01 * g1) / det;
      const double db = (-h01 * g0 + h00 * g1) / det;
      w = static_cast<float>(std::clamp(static_cast<double>(w) - dw, -4.0, 4.0));
      b = static_cast<float>(std::clamp(static_cast<double>(b) - db, -4.0, 4.0));
    }
    slope_ = w;
    intercept_ = b;
  }

  [[nodiscard]] float slope() const noexcept { return slope_; }
  [[nodiscard]] float intercept() const noexcept { return intercept_; }

 private:
  struct Obs {
    float x = 0.0f;
    float y = 0.0f;
    float w = 1.0f;
  };
  std::deque<Obs> obs_;
  float slope_ = kInitSlope;
  float intercept_ = kInitIntercept;
  uint32_t since_refit_ = 0U;
};

// SGLang AdaptiveStepSlot with warmup and down-hysteresis.
struct AdaptiveStepSlot {
  uint32_t warmup_batches = 10U;
  uint32_t update_interval = 5U;
  float down_hysteresis = -0.25f;
  uint32_t batches_seen = 0U;
  int current_steps = 4;

  [[nodiscard]] int update(float mean_accepted, int min_steps = 1, int max_steps = 8) noexcept {
    ++batches_seen;
    if (batches_seen < warmup_batches) return current_steps;
    if ((batches_seen % update_interval) != 0U) return current_steps;
    const float diff = mean_accepted - static_cast<float>(current_steps);
    if (diff >= 0.5f && current_steps < max_steps) {
      ++current_steps;
    } else if (diff <= down_hysteresis && current_steps > min_steps) {
      --current_steps;
    }
    return current_steps;
  }
};

// CJK / whitespace-aware UTF-8 printable flush boundary for streaming SSE.
[[nodiscard]] inline size_t find_printable_utf8_boundary(std::string_view s) noexcept {
  size_t last_safe = 0U;
  size_t i = 0U;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    size_t char_len = 1U;
    if ((c & 0x80U) == 0U) {
      char_len = 1U;
    } else if ((c & 0xE0U) == 0xC0U) {
      char_len = 2U;
    } else if ((c & 0xF0U) == 0xE0U) {
      char_len = 3U;  // includes CJK ideographs / Kana
    } else if ((c & 0xF8U) == 0xF0U) {
      char_len = 4U;
    } else {
      break;
    }
    if (i + char_len > s.size()) break;  // incomplete trailing multibyte sequence
    i += char_len;
    if (char_len >= 3U || c == ' ' || c == '\n' || c == '\t') {
      last_safe = i;
    }
  }
  return last_safe;
}

// ============================================================================
// Track 5: KTransformers Zen 5 Zero-Alloc WorkerState & AtomicCell H2D Ring
// ============================================================================
inline constexpr uint32_t kZen5MoeWorkerCount = 7U;      // cores 0..6
inline constexpr uint32_t kZen5GpuDispatchCore = 7U;     // core 7 dedicated to GPU dispatch
inline constexpr uint32_t kDirectInlineMaxQlen = 10U;    // bypass thread pool wakeup when qlen < 10
inline constexpr uint32_t kPermMinRows = 16U;            // skip BufferA pre-permutation for decode m < 16
inline constexpr uint32_t kQkkShardAlign = 256U;         // QK_K=256 shard alignment

struct alignas(64) WorkerState {
  std::atomic<uint64_t> epoch{0ULL};
  std::atomic<uint32_t> active_tasks{0U};
  uint32_t core_id = 0U;
};
static_assert(alignof(WorkerState) == 64U, "WorkerState must be cache-line aligned");

struct alignas(64) AtomicSlotAckCell {
  std::atomic<uint32_t> state{0U};  // 0=free, 1=ready, 2=consumed, 3=poison
  uint32_t payload_bytes = 0U;
  uint64_t seq_id = 0ULL;

  bool try_poison() noexcept {
    uint32_t expected = 0U;
    return state.compare_exchange_strong(expected, 3U, std::memory_order_acq_rel);
  }
};
static_assert(alignof(AtomicSlotAckCell) == 64U, "AtomicSlotAckCell must be cache-line aligned");

[[nodiscard]] constexpr bool should_skip_cpu_expert(uint64_t gpu_experts_mask, uint32_t expert_id) noexcept {
  return (expert_id < 64U) && (((gpu_experts_mask >> expert_id) & 1ULL) != 0ULL);
}

[[nodiscard]] constexpr bool should_prepermute_buffer_a(uint32_t m_rows) noexcept {
  return m_rows >= kPermMinRows;
}

// ============================================================================
// Track 6: ik_llama.cpp Repack Guards, Online Dequant & -ot Override Parser
// ============================================================================
[[nodiscard]] inline bool is_forbidden_repack_tensor(std::string_view name) noexcept {
  if (name == "token_embd.weight" || name == "per_layer_token_embd.weight" ||
      name == "ple_conv1d.weight") {
    return true;
  }
  return (name.find("selector_") != std::string_view::npos) ||
         (name.find("engram_") != std::string_view::npos);
}

[[nodiscard]] constexpr bool should_online_dequant_zen5(uint32_t nrc_y) noexcept {
  return nrc_y >= 16U;
}

[[nodiscard]] constexpr uint32_t ik_moe_kx_step(bool fused_up_gate) noexcept {
  return fused_up_gate ? 64U : 32U;
}

struct TensorOverrideRule {
  std::string pattern;
  bool force_cpu = false;
  bool valid = false;
};

// Parse ik_llama.cpp-style `-ot` rule: "<pattern>=CPU" or "<pattern>=GPU".
[[nodiscard]] inline TensorOverrideRule parse_tensor_override_rule(std::string_view spec) {
  TensorOverrideRule r{};
  const size_t eq = spec.find('=');
  if (eq == std::string_view::npos || eq == 0U || eq + 1U >= spec.size()) return r;
  r.pattern = std::string(spec.substr(0U, eq));
  const std::string_view dev = spec.substr(eq + 1U);
  if (dev == "CPU" || dev == "cpu") {
    r.force_cpu = true;
    r.valid = true;
  } else if (dev == "GPU" || dev == "gpu" || dev == "ROCm" || dev == "HIP") {
    r.force_cpu = false;
    r.valid = true;
  }
  return r;
}

// ============================================================================
// Track 7: ExLlamaV3 Protected Eviction, Modal Defrag & Confidence Calibrator
// ============================================================================
enum class KvPageTier : uint8_t { kEmpty = 0, kOrphaned = 1, kRooted = 2 };

struct KvEvictCandidate {
  uint32_t page_id = 0U;
  uint64_t hash = 0ULL;
  KvPageTier tier = KvPageTier::kRooted;
  uint64_t last_access_tick = 0ULL;
};

// Tail-first 3-tier eviction (empty -> orphaned -> rooted) with protected_hashes guard.
[[nodiscard]] inline int select_evict_candidate_idx(
    const std::vector<KvEvictCandidate>& candidates,
    const std::unordered_set<uint64_t>& protected_hashes) noexcept {
  int best_idx = -1;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& c = candidates[i];
    if (c.hash != 0ULL && protected_hashes.count(c.hash) > 0U) continue;
    if (best_idx < 0) {
      best_idx = static_cast<int>(i);
      continue;
    }
    const auto& b = candidates[static_cast<size_t>(best_idx)];
    if (static_cast<uint8_t>(c.tier) < static_cast<uint8_t>(b.tier) ||
        (c.tier == b.tier && c.last_access_tick < b.last_access_tick)) {
      best_idx = static_cast<int>(i);
    }
  }
  return best_idx;
}

// Idle-only modal shift_adjust for cycle-rotation KV defragmentation with 10% skip gate.
[[nodiscard]] inline int compute_modal_defrag_shift(
    const std::vector<int>& page_slots, int total_pages) {
  if (page_slots.empty() || total_pages <= 0) return 0;
  std::unordered_map<int, int> hist;
  int modal_shift = 0;
  int modal_count = 0;
  for (size_t i = 0; i < page_slots.size(); ++i) {
    const int delta = ((page_slots[i] - static_cast<int>(i)) % total_pages + total_pages) % total_pages;
    const int cnt = ++hist[delta];
    if (cnt > modal_count) {
      modal_count = cnt;
      modal_shift = delta;
    }
  }
  const int already_aligned = hist[0];
  const int moved_without_shift = static_cast<int>(page_slots.size()) - already_aligned;
  // 10% skip gate: skip defrag if <= 10% of pages are out of place.
  if (moved_without_shift * 10 <= static_cast<int>(page_slots.size())) return 0;
  return modal_shift;
}

class DraftConfidenceCalibrator {
 public:
  static constexpr float kBinWidth = 1.0f;
  static constexpr float kDecay = 0.995f;
  static constexpr float kMinCount = 8.0f;
  static constexpr float kBurnIn = 64.0f;
  static constexpr size_t kNumBins = 16U;

  void observe(float logit_margin, bool accepted) noexcept {
    total_obs_ += 1.0f;
    for (size_t i = 0; i < kNumBins; ++i) {
      counts_[i] *= kDecay;
      accepts_[i] *= kDecay;
    }
    const size_t b = bin_of(logit_margin);
    counts_[b] += 1.0f;
    if (accepted) accepts_[b] += 1.0f;
  }

  [[nodiscard]] float calibrated_prob(float logit_margin, float fallback_prob) const noexcept {
    if (total_obs_ < kBurnIn) return fallback_prob;
    const size_t b = bin_of(logit_margin);
    if (counts_[b] < kMinCount) return fallback_prob;
    return std::clamp(accepts_[b] / counts_[b], 0.0f, 1.0f);
  }

  [[nodiscard]] bool reach_cut(float cum_expected_accept, float cutoff) const noexcept {
    return cum_expected_accept < cutoff;
  }

 private:
  static size_t bin_of(float margin) noexcept {
    const int idx = static_cast<int>(std::floor(std::max(0.0f, margin) / kBinWidth));
    return static_cast<size_t>(std::clamp(idx, 0, static_cast<int>(kNumBins - 1U)));
  }
  std::array<float, kNumBins> counts_{};
  std::array<float, kNumBins> accepts_{};
  float total_obs_ = 0.0f;
};

// ============================================================================
// Track 10: EAGLE-2/3 Calibrated Dynamic Tree & MLC-LLM AutoSpecDecode
// ============================================================================
struct Eagle3VocabMapMeta {
  static constexpr uint32_t kDraftVocabSize = 33280U;
  static constexpr uint32_t kD2tTableBytes = kDraftVocabSize * sizeof(int32_t);  // 133,120 B (~130 KiB)
};

struct EagleTreeNode {
  int parent_idx = -1;
  float log_prob = 0.0f;
  int32_t token_id = 0;
};

// Build 32-byte WMMA M=16 packed ancestor row_mask[16] from topological parent indices.
[[nodiscard]] inline std::array<uint16_t, 16U> build_wmma16_tree_row_mask(
    const std::vector<EagleTreeNode>& nodes) noexcept {
  std::array<uint16_t, 16U> mask{};
  const size_t n = std::min<size_t>(nodes.size(), 16U);
  for (size_t i = 0; i < n; ++i) {
    uint16_t m = static_cast<uint16_t>(1U << i);
    int p = nodes[i].parent_idx;
    while (p >= 0 && p < static_cast<int>(i)) {
      m = static_cast<uint16_t>(m | mask[static_cast<size_t>(p)]);
      break;  // topological invariant: parent already contains all its ancestors
    }
    mask[i] = m;
  }
  return mask;
}

[[nodiscard]] inline bool eagle_should_stop_expand(float best_node_prob, bool is_code_domain) noexcept {
  const float tau_stop = is_code_domain ? 0.03f : 0.08f;
  return best_node_prob < tau_stop;
}

// Preserve exact FP64 Leviathan lossless acceptance min(1.0, p / q).
[[nodiscard]] inline double leviathan_accept_prob_fp64(double target_p, double draft_q) noexcept {
  if (draft_q <= 0.0) return (target_p > 0.0) ? 1.0 : 0.0;
  return std::min(1.0, target_p / draft_q);
}

// MLC-LLM AutoSpecDecode batch-adaptive draft length (kv_cache_page_size = 16).
inline constexpr uint32_t kMlcKvPageSize = 16U;

[[nodiscard]] constexpr uint32_t mlc_auto_spec_draft_len(uint32_t active_batch_size) noexcept {
  if (active_batch_size < 10U) return 4U;
  if (active_batch_size < 20U) return 3U;
  if (active_batch_size < 30U) return 2U;
  return 0U;
}

// Default-ON Wave s11p75 (Wave 4 Track 10) re-exports (zero env calls, pure C++20).
using strata::gfx1101::ext_wave4::SpecOutputLimits;
using strata::gfx1101::ext_wave4::compute_spec_output_limits;
using strata::gfx1101::ext_wave4::fits_residency_gate;
using strata::gfx1101::ext_wave4::generation_batch_reserve_bytes;
using strata::gfx1101::ext_wave4::select_auto_generation_batch;
using strata::gfx1101::ext_wave4::should_continue_draft;
using strata::gfx1101::ext_wave4::should_evict_idle_hip_graph;
using strata::gfx1101::ext_wave4::should_keep_draft;

[[nodiscard]] constexpr SpecOutputLimits compute_auto_spec_output_limits(
    uint32_t remaining_ctx, uint32_t active_batch_size) noexcept {
  return strata::gfx1101::ext_wave4::compute_spec_output_limits(
      remaining_ctx, mlc_auto_spec_draft_len(active_batch_size));
}

}  // namespace strata::core::ext_sched
