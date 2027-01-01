#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Sarathi-Serve / vLLM V1 Chunked Prefill + Decode
// Interleaving Scheduler
// Drop-in C++20 header (namespace strata::glimmer::chunked)
//
// Target hardware: AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM, 64 MiB MALL)
// Context length:  Up to 1,048,576 (1M) tokens (39 SWA + 13 Global NoPE layers)
//
// Features:
//   - Unified per-step token budget (default 512 tokens, WMMA M=16 aligned)
//   - Decode-first stall-free interleaving: active decode tokens are admitted
//     before prefill chunks so long prompts never stall live generation
//   - Tight per-layer activation scratchpad model tied to GlimmerConfig geometry
//     (guarantees peak activation VRAM <= 64 MiB even for 131K-1M prompts,
//      independent of KV context length via online-softmax tiled attention)
//   - Native RadixPrefixCache suffix-start integration (no re-prefilling cached
//     prefix pages)
//   - Contiguous range-verified multi-request simulation helper
//
// Zero GPU/CUDA/HIP dependencies; compiles cleanly under C++20 with:
//   -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_prefix_radix_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if __has_include("strata/core/external_wave2_adapt.hpp")
#include "strata/core/external_wave2_adapt.hpp"
#define STRATA_GLIMMER_PREFILL_HAS_EXT_WAVE2 1
#else
#define STRATA_GLIMMER_PREFILL_HAS_EXT_WAVE2 0
#endif

namespace strata::glimmer::chunked {

using SeqId = uint64_t;

inline constexpr uint32_t kDefaultChunkSize = 512U;
inline constexpr uint32_t kDefaultMaxTokenBudget = 512U;
inline constexpr size_t kDefaultMaxScratchpadBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB
inline constexpr uint32_t kDefaultWmmaAlign = GlimmerConfig::kWmmaM;             // 16
inline constexpr size_t kScratchpadAlignBytes = 256ULL;
inline constexpr size_t kDefaultAttnTileScratchBytes = 512ULL * 1024ULL;         // 512 KiB

// ============================================================================
// Configuration
// ============================================================================
struct ChunkedPrefillConfig {
  uint32_t chunk_size = kDefaultChunkSize;
  uint32_t max_token_budget_per_step = kDefaultMaxTokenBudget;
  size_t max_scratchpad_bytes = kDefaultMaxScratchpadBytes;
  uint32_t wmma_align = kDefaultWmmaAlign;

  uint32_t max_decode_seqs_per_step = 512U;
  uint32_t max_prefill_seqs_per_step = 8U;

  // Glimmer 1.5 30B activation geometry (FP16 working buffers)
  uint32_t activation_elem_bytes = 2U;
  uint32_t hidden_size = GlimmerConfig::kHiddenSize;              // 6656
  uint32_t intermediate_size = GlimmerConfig::kIntermediateSize;  // 19968
  uint32_t q_dim = GlimmerConfig::kQDim;                          // 4096
  uint32_t kv_dim = GlimmerConfig::kKvDim;                        // 256
  size_t attn_tile_scratch_bytes = kDefaultAttnTileScratchBytes;  // O(1) w.r.t. context

  [[nodiscard]] bool validate(std::string* err = nullptr) const {
    if (chunk_size == 0U || max_token_budget_per_step == 0U) {
      if (err) *err = "chunk_size and max_token_budget_per_step must be positive";
      return false;
    }
    if (chunk_size > max_token_budget_per_step) {
      if (err) *err = "chunk_size must not exceed max_token_budget_per_step";
      return false;
    }
    if (wmma_align == 0U) {
      if (err) *err = "wmma_align must be positive";
      return false;
    }
    if (max_scratchpad_bytes == 0U) {
      if (err) *err = "max_scratchpad_bytes must be positive";
      return false;
    }
    if (activation_elem_bytes == 0U || hidden_size == 0U || intermediate_size == 0U ||
        q_dim == 0U || kv_dim == 0U) {
      if (err) *err = "activation geometry dimensions must be positive";
      return false;
    }
    if (max_decode_seqs_per_step == 0U || max_prefill_seqs_per_step == 0U) {
      if (err) *err = "max_decode_seqs_per_step and max_prefill_seqs_per_step must be positive";
      return false;
    }
    return true;
  }
};

// ============================================================================
// Alignment & Activation Scratchpad Cost Model
// ============================================================================
[[nodiscard]] constexpr uint32_t align_up_wmma(uint32_t tokens,
                                               uint32_t align = kDefaultWmmaAlign) noexcept {
  if (tokens == 0U || align <= 1U) return tokens;
  const uint32_t rem = tokens % align;
  if (rem == 0U) return tokens;
  const uint32_t add = align - rem;
  if (tokens > std::numeric_limits<uint32_t>::max() - add) {
    return (std::numeric_limits<uint32_t>::max() / align) * align;
  }
  return tokens + add;
}

[[nodiscard]] constexpr uint32_t align_down_wmma(uint32_t tokens,
                                                 uint32_t align = kDefaultWmmaAlign) noexcept {
  if (align <= 1U) return tokens;
  return (tokens / align) * align;
}

[[nodiscard]] constexpr size_t align_up_256(size_t bytes) noexcept {
  const size_t rem = bytes % kScratchpadAlignBytes;
  if (rem == 0U) return bytes;
  const size_t add = kScratchpadAlignBytes - rem;
  if (bytes > std::numeric_limits<size_t>::max() - add) {
    return (std::numeric_limits<size_t>::max() / kScratchpadAlignBytes) * kScratchpadAlignBytes;
  }
  return bytes + add;
}

// Per-layer peak transient activation scratchpad for M tokens (WMMA-padded).
// Attention scores use tiled online-softmax (Flash/Cascade), so scratchpad is
// strictly O(M) and invariant with respect to KV context length (32K, 131K, 1M).
//
// Two mutually exclusive execution phases share the transient pool:
//   1. Attention phase: residual(H) + norm(H) + Q(Q) + gate(Q) + K(KV) + V(KV)
//                       + attn_out(Q) + online_softmax_tile
//   2. SwiGLU FFN phase: residual(H) + norm(H) + ffn_gate(I) + ffn_up(I)
//
// For Glimmer 1.5 30B (H=6656, I=19968, Q=4096, KV=256, FP16=2B) at M=512:
//   Attention phase = 13.0 + 4.0 + 4.0 + 0.5 + 4.0 + 0.5 = 26.0 MiB
//   SwiGLU phase    = 13.0 + 19.5 + 19.5                 = 52.0 MiB
//   Peak            = 52.0 MiB <= 64.0 MiB (12.0 MiB headroom)
[[nodiscard]] constexpr size_t sat_mul_sz(size_t a, size_t b) noexcept {
  if (a == 0U || b == 0U) return 0U;
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  return (a > kMax / b) ? kMax : (a * b);
}

[[nodiscard]] constexpr size_t sat_add_sz(size_t a, size_t b) noexcept {
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  return (a > kMax - b) ? kMax : (a + b);
}

[[nodiscard]] constexpr size_t sat_align_up_256(size_t bytes) noexcept {
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  if (bytes > kMax - 255U) return kMax;
  return align_up_256(bytes);
}

[[nodiscard]] constexpr size_t estimate_peak_scratchpad_bytes(
    uint32_t wmma_padded_m,
    const ChunkedPrefillConfig& cfg) noexcept {
  if (wmma_padded_m == 0U) return 0U;
  const size_t m = static_cast<size_t>(wmma_padded_m);
  const size_t elem = static_cast<size_t>(cfg.activation_elem_bytes);

  const size_t residual_and_norm =
      sat_mul_sz(sat_align_up_256(sat_mul_sz(sat_mul_sz(m, cfg.hidden_size), elem)), 2U);

  // Phase 1: Gated GQA attention with online-softmax tiling
  const size_t q_bytes = sat_align_up_256(sat_mul_sz(sat_mul_sz(m, cfg.q_dim), elem));
  const size_t gate_bytes = q_bytes;
  const size_t kv_bytes =
      sat_mul_sz(sat_align_up_256(sat_mul_sz(sat_mul_sz(m, cfg.kv_dim), elem)), 2U);
  const size_t attn_out_bytes = q_bytes;
  const size_t attn_phase = sat_add_sz(
      sat_add_sz(sat_add_sz(residual_and_norm, q_bytes), sat_add_sz(gate_bytes, kv_bytes)),
      sat_add_sz(attn_out_bytes, sat_align_up_256(cfg.attn_tile_scratch_bytes)));

  // Phase 2: Dense SwiGLU FFN (reuses attention buffer pool)
  const size_t ffn_gate_bytes =
      sat_align_up_256(sat_mul_sz(sat_mul_sz(m, cfg.intermediate_size), elem));
  const size_t ffn_up_bytes = ffn_gate_bytes;
  const size_t ffn_phase = sat_add_sz(residual_and_norm, sat_add_sz(ffn_gate_bytes, ffn_up_bytes));

  return std::max(attn_phase, ffn_phase);
}

// Largest WMMA-aligned token count fitting strictly within max_scratchpad_bytes
// and max_token_budget_per_step.
[[nodiscard]] constexpr uint32_t max_tokens_for_scratchpad(
    const ChunkedPrefillConfig& cfg) noexcept {
  if (cfg.wmma_align == 0U) return 0U;
  // The token budget counts *logical* rows. Only the scratch charge is
  // padded: a one-token request is legal when a single physical tile fits.
  const uint32_t upper = align_up_wmma(cfg.max_token_budget_per_step, cfg.wmma_align);
  if (upper == 0U) return 0U;
  const auto fits = [&](uint32_t rows) {
    const size_t bytes = estimate_peak_scratchpad_bytes(rows, cfg);
    return bytes != std::numeric_limits<size_t>::max() && bytes <= cfg.max_scratchpad_bytes;
  };
  if (fits(upper)) return std::min(cfg.max_token_budget_per_step, upper);
  uint32_t lo = 1U;
  uint32_t hi = upper / cfg.wmma_align;
  uint32_t best = 0U;
  while (lo <= hi) {
    const uint32_t mid = lo + (hi - lo) / 2U;
    const uint32_t m = mid * cfg.wmma_align;
    if (fits(m)) {
      best = m;
      lo = mid + 1U;
    } else {
      if (mid == 0U) break;
      hi = mid - 1U;
    }
  }
  return best;
}

// ============================================================================
// Request, Slice & Per-Step Batch Plan Types
// ============================================================================
struct PrefillSlice {
  SeqId seq_id = 0ULL;
  size_t token_offset = 0U;     // Absolute prompt offset (starts >= suffix_start_offset)
  uint32_t token_count = 0U;    // Number of prompt tokens scheduled in this step
  bool is_final_chunk = false;  // True when token_offset + token_count == total_prompt_tokens
};

struct PrefillRequest {
  SeqId seq_id = 0ULL;
  size_t total_prompt_tokens = 0U;
  size_t prefix_cached_tokens = 0U;  // Suffix start offset from RadixPrefixCache
  size_t next_offset = 0U;
  uint32_t priority = 0U;
  bool completed = false;

  [[nodiscard]] constexpr size_t remaining_tokens() const noexcept {
    return (next_offset < total_prompt_tokens) ? (total_prompt_tokens - next_offset) : 0U;
  }
};

struct DecodeRequest {
  SeqId seq_id = 0ULL;
  size_t current_context_tokens = 0U;
  size_t remaining_decode_tokens = 0U;  // 0 = unbounded until remove_request()
  bool bounded = false;
  uint32_t tokens_per_step = 1U;
  uint64_t steps_served = 0ULL;
  uint64_t consecutive_stalls = 0ULL;
  uint64_t max_stall_steps = 0ULL;
};

struct StepBatchPlan {
  uint64_t step_index = 0ULL;
  std::vector<PrefillSlice> prefill_slices;
  std::vector<SeqId> decode_seq_ids;
  uint32_t prefill_tokens = 0U;
  uint32_t decode_tokens = 0U;
  uint32_t total_tokens = 0U;
  uint32_t wmma_padded_m = 0U;
  size_t peak_scratchpad_bytes = 0U;

  [[nodiscard]] bool has_work() const noexcept { return total_tokens > 0U; }
};

struct SchedulerStats {
  uint64_t total_steps = 0ULL;
  uint64_t total_prefill_tokens_scheduled = 0ULL;
  uint64_t total_decode_tokens_scheduled = 0ULL;
  uint64_t completed_prefills = 0ULL;
  uint64_t completed_decodes = 0ULL;
  uint32_t max_total_tokens_in_step = 0U;
  uint32_t max_wmma_padded_m = 0U;
  size_t max_peak_scratchpad_bytes = 0U;
  uint64_t max_decode_stall_steps = 0ULL;
};

// ============================================================================
// ChunkedPrefillScheduler — Sarathi-Serve / vLLM V1 Hybrid Batch Scheduler
// ============================================================================
class ChunkedPrefillScheduler {
 public:
  explicit ChunkedPrefillScheduler(ChunkedPrefillConfig cfg = {}) : cfg_(cfg) {
    if (cfg_.wmma_align == 0U) cfg_.wmma_align = kDefaultWmmaAlign;
    if (cfg_.max_token_budget_per_step == 0U) cfg_.max_token_budget_per_step = kDefaultMaxTokenBudget;
    if (cfg_.chunk_size == 0U || cfg_.chunk_size > cfg_.max_token_budget_per_step) {
      cfg_.chunk_size = std::min(kDefaultChunkSize, cfg_.max_token_budget_per_step);
    }
    if (cfg_.max_decode_seqs_per_step == 0U) cfg_.max_decode_seqs_per_step = cfg_.max_token_budget_per_step;
    if (cfg_.max_prefill_seqs_per_step == 0U) cfg_.max_prefill_seqs_per_step = 8U;
    effective_budget_ = max_tokens_for_scratchpad(cfg_);
  }

  // Enqueues a prefill request whose prompt prefix up to `suffix_start_offset`
  // is already resident in KV cache (e.g., from RadixPrefixCache).
  bool add_prefill(SeqId seq_id,
                   size_t total_prompt_tokens,
                   size_t suffix_start_offset = 0U,
                   uint32_t priority = 0U) {
    if (total_prompt_tokens == 0U || total_prompt_tokens > GlimmerConfig::kMaxContext) {
      return false;
    }
    if (suffix_start_offset > total_prompt_tokens) {
      return false;
    }
    if (prefills_.find(seq_id) != prefills_.end() || decodes_.find(seq_id) != decodes_.end()) {
      return false;
    }

    PrefillRequest req{};
    req.seq_id = seq_id;
    req.total_prompt_tokens = total_prompt_tokens;
    req.prefix_cached_tokens = suffix_start_offset;
    req.next_offset = suffix_start_offset;
    req.priority = priority;
    req.completed = (suffix_start_offset == total_prompt_tokens);

    if (req.completed) {
      ++stats_.completed_prefills;
      return true;
    }

    auto [group, created] = prefill_queues_.try_emplace(priority);
    try {
      group->second.push_back(seq_id);
      try { prefills_.emplace(seq_id, req); }
      catch (...) { group->second.pop_back(); throw; }
    } catch (...) {
      if (created) prefill_queues_.erase(group);
      throw;
    }
    return true;
  }

  // Convenience overload accepting a RadixPrefixCache match result directly.
  bool add_prefill_from_radix(SeqId seq_id,
                              size_t total_prompt_tokens,
                              const radix::PrefixMatchResult& match,
                              uint32_t priority = 0U) {
    return add_prefill(seq_id, total_prompt_tokens, match.suffix_start_offset, priority);
  }

  // Adds an active decode request. If `max_new_tokens == 0`, the request stays
  // active until explicitly removed via `remove_request()`.
  bool add_decode(SeqId seq_id,
                  size_t current_context_tokens,
                  size_t max_new_tokens = 0U,
                  uint32_t tokens_per_step = 1U) {
    const size_t first = max_new_tokens ? std::min<size_t>(tokens_per_step, max_new_tokens) : tokens_per_step;
    if (tokens_per_step == 0U || first > effective_budget_ ||
        (max_new_tokens && max_new_tokens > std::numeric_limits<size_t>::max() - current_context_tokens)) {
      return false;
    }
    if (decodes_.find(seq_id) != decodes_.end() || prefills_.find(seq_id) != prefills_.end()) {
      return false;
    }
    DecodeRequest req{};
    req.seq_id = seq_id;
    req.current_context_tokens = current_context_tokens;
    req.remaining_decode_tokens = max_new_tokens;
    req.bounded = (max_new_tokens > 0U);
    req.tokens_per_step = tokens_per_step;
    decode_queue_.push_back(seq_id);
    try { decodes_.emplace(seq_id, req); }
    catch (...) { decode_queue_.pop_back(); throw; }
    return true;
  }

  bool remove_request(SeqId seq_id) {
    if (const auto it = prefills_.find(seq_id); it != prefills_.end()) {
      auto group = prefill_queues_.find(it->second.priority);
      group->second.remove(seq_id);
      if (group->second.empty()) prefill_queues_.erase(group);
      prefills_.erase(it);
      return true;
    }
    if (!decodes_.erase(seq_id)) return false;
    decode_queue_.remove(seq_id);
    return true;
  }

  [[nodiscard]] bool has_pending_work() const noexcept {
    return !prefills_.empty() || !decodes_.empty();
  }

  [[nodiscard]] size_t pending_prefill_count() const noexcept { return prefills_.size(); }
  [[nodiscard]] size_t active_decode_count() const noexcept { return decodes_.size(); }
  [[nodiscard]] uint32_t effective_token_budget() const noexcept { return effective_budget_; }
  [[nodiscard]] const ChunkedPrefillConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const SchedulerStats& stats() const noexcept { return stats_; }

  // Emits the next Sarathi-Serve / vLLM V1 interleaved batch plan:
  //   1. Admit active decode requests FIRST so live generation never stalls.
  //   2. Fill remaining token budget with chunked prefill slices (priority
  //      descending, FCFS/round-robin tie-break).
  //   3. Round total tokens up to wmma_align and verify peak scratchpad bound.
  [[nodiscard]] StepBatchPlan schedule_next_step() {
    StepBatchPlan plan{};
    plan.step_index = next_step_index_;
    if (effective_budget_ == 0U || !has_pending_work()) {
      return plan;
    }

    uint32_t budget_left = effective_budget_;

    // --- Phase 1: Decode-first admission (zero generation stall) ---
    // Reserve the result before mutating queues. Moving existing list nodes
    // schedules a turn without allocating a fresh queue per token.
    plan.decode_seq_ids.reserve(std::min<size_t>({decodes_.size(), cfg_.max_decode_seqs_per_step, budget_left}));
    plan.prefill_slices.reserve(std::min<size_t>({prefills_.size(), cfg_.max_prefill_seqs_per_step, budget_left}));
    std::list<SeqId> served;
    for (auto next = decode_queue_.begin(); next != decode_queue_.end();) {
      auto cur = next++;
      const SeqId sid = *cur;
      auto it = decodes_.find(sid);
      DecodeRequest& req = it->second;
      const uint32_t need = req.bounded
          ? static_cast<uint32_t>(std::min<size_t>(req.remaining_decode_tokens, req.tokens_per_step))
          : req.tokens_per_step;
      if (plan.decode_seq_ids.size() < cfg_.max_decode_seqs_per_step && need <= budget_left) {
        plan.decode_seq_ids.push_back(sid);
        plan.decode_tokens += need;
        budget_left -= need;
        ++req.steps_served;
        req.consecutive_stalls = 0ULL;
        req.current_context_tokens = sat_add_sz(req.current_context_tokens, need);
        if (req.bounded) req.remaining_decode_tokens -= need;
        if (req.bounded && !req.remaining_decode_tokens) {
          decode_queue_.erase(cur);
          decodes_.erase(it);
          ++stats_.completed_decodes;
        } else {
          served.splice(served.end(), decode_queue_, cur);
        }
      } else {
        ++req.consecutive_stalls;
        req.max_stall_steps = std::max(req.max_stall_steps, req.consecutive_stalls);
        stats_.max_decode_stall_steps = std::max(stats_.max_decode_stall_steps, req.consecutive_stalls);
      }
    }
    // Requests unable to fit this turn must precede already-served requests.
    decode_queue_.splice(decode_queue_.end(), served);

    // Stable priority bands, rotating only equal-priority unfinished rows.
    // Visit admitted rows only, never sort/copy the remaining long prompts.
    for (auto group = prefill_queues_.begin(); group != prefill_queues_.end() &&
         budget_left && plan.prefill_slices.size() < cfg_.max_prefill_seqs_per_step;) {
      auto& queue = group->second;
      size_t turns = queue.size();
      while (turns-- && budget_left && plan.prefill_slices.size() < cfg_.max_prefill_seqs_per_step) {
        const SeqId sid = queue.front();
        auto it = prefills_.find(sid);
        PrefillRequest& req = it->second;
        const size_t rem = req.remaining_tokens();
        const uint32_t max_take = std::min(cfg_.chunk_size, budget_left);
        uint32_t take = static_cast<uint32_t>(std::min<size_t>(rem, max_take));
#if STRATA_GLIMMER_PREFILL_HAS_EXT_WAVE2
        if (rem > max_take && max_take >= 16U) {
          take = strata::core::ext_wave2::splitfuse_equal_chunk_tokens(
              static_cast<uint32_t>(rem), max_take, 16U);
        }
        if (req.next_offset == req.prefix_cached_tokens && req.prefix_cached_tokens > 0U) {
          take = strata::core::ext_wave2::reuse_adjusted_compute(
              take, static_cast<uint32_t>(req.prefix_cached_tokens),
              static_cast<uint32_t>(req.total_prompt_tokens), true);
          if (take == 0U) take = static_cast<uint32_t>(std::min<size_t>(rem, max_take));
        }
        take = static_cast<uint32_t>(std::min<size_t>(take, std::min<size_t>(rem, max_take)));
#endif

        PrefillSlice slice{};
        slice.seq_id = sid;
        slice.token_offset = req.next_offset;
        slice.token_count = take;
        req.next_offset += take;
        slice.is_final_chunk = (req.next_offset == req.total_prompt_tokens);

        plan.prefill_slices.push_back(slice);
        plan.prefill_tokens += take;
        budget_left -= take;
        if (slice.is_final_chunk) {
          queue.pop_front();
          prefills_.erase(it);
          ++stats_.completed_prefills;
        } else {
          queue.splice(queue.end(), queue, queue.begin());
        }
      }
      if (queue.empty()) group = prefill_queues_.erase(group);
      else ++group;
    }

    // --- Phase 3: WMMA padding & scratchpad accounting ---
    plan.total_tokens = plan.decode_tokens + plan.prefill_tokens;
    if (plan.total_tokens > 0U) {
      plan.wmma_padded_m = align_up_wmma(plan.total_tokens, cfg_.wmma_align);
      plan.peak_scratchpad_bytes = estimate_peak_scratchpad_bytes(plan.wmma_padded_m, cfg_);

      ++next_step_index_;
      ++stats_.total_steps;
      stats_.total_prefill_tokens_scheduled += plan.prefill_tokens;
      stats_.total_decode_tokens_scheduled += plan.decode_tokens;
      stats_.max_total_tokens_in_step =
          std::max(stats_.max_total_tokens_in_step, plan.total_tokens);
      stats_.max_wmma_padded_m = std::max(stats_.max_wmma_padded_m, plan.wmma_padded_m);
      stats_.max_peak_scratchpad_bytes =
          std::max(stats_.max_peak_scratchpad_bytes, plan.peak_scratchpad_bytes);
    }

    return plan;
  }

 private:
  ChunkedPrefillConfig cfg_{};
  uint32_t effective_budget_ = 0U;
  uint64_t next_step_index_ = 0ULL;

  std::unordered_map<SeqId, PrefillRequest> prefills_;
  std::map<uint32_t, std::list<SeqId>, std::greater<>> prefill_queues_;
  std::unordered_map<SeqId, DecodeRequest> decodes_;
  std::list<SeqId> decode_queue_;
  SchedulerStats stats_{};
};

// ============================================================================
// Multi-Request Simulation Helper
// Verifies: 100% contiguous token coverage, zero decode starvation,
// strict peak scratchpad bound, WMMA alignment, and token budget bound.
// ============================================================================
struct SimulationRequestSpec {
  SeqId seq_id = 0ULL;
  bool is_prefill = true;
  size_t total_prompt_tokens = 0U;
  size_t suffix_start_offset = 0U;
  size_t arrival_step = 0U;
  size_t decode_steps = 0U;       // For decode reqs, or post-prefill decode if promote_to_decode
  bool promote_to_decode = false; // If true, enqueue as decode right after final prefill chunk
  uint32_t priority = 0U;
};

struct SimulationReport {
  size_t total_steps = 0U;
  size_t total_expected_prefill_tokens = 0U;
  size_t total_scheduled_prefill_tokens = 0U;
  size_t total_expected_decode_tokens = 0U;
  size_t total_scheduled_decode_tokens = 0U;
  uint32_t max_tokens_per_step = 0U;
  uint32_t max_wmma_padded_m = 0U;
  size_t max_peak_scratchpad_bytes = 0U;
  uint64_t max_decode_stall_steps = 0ULL;

  bool token_coverage_100pct = false;
  bool zero_decode_starvation = false;
  bool scratchpad_within_bound = false;
  bool wmma_aligned = false;
  bool budget_within_bound = false;

  std::vector<StepBatchPlan> trace;

  [[nodiscard]] constexpr bool all_passed() const noexcept {
    return token_coverage_100pct && zero_decode_starvation && scratchpad_within_bound &&
           wmma_aligned && budget_within_bound;
  }
};

[[nodiscard]] inline SimulationReport run_chunked_prefill_simulation(
    const ChunkedPrefillConfig& cfg,
    std::span<const SimulationRequestSpec> specs,
    size_t max_steps = 100000U,
    bool record_trace = false) {
  SimulationReport report{};
  ChunkedPrefillScheduler scheduler(cfg);

  struct PrefillTrack {
    size_t expected_start = 0U;
    size_t expected_end = 0U;
    size_t next_expected = 0U;
    bool contiguous = true;
    size_t promote_decode_steps = 0U;
    bool promoted = false;
  };
  std::unordered_map<SeqId, PrefillTrack> prefill_tracks;
  std::unordered_set<SeqId> injected;
  std::vector<const SimulationRequestSpec*> arrivals;
  arrivals.reserve(specs.size());
  for (const auto& s : specs) {
    arrivals.push_back(&s);
    if (s.is_prefill) {
      const size_t expected_suffix =
          (s.suffix_start_offset <= s.total_prompt_tokens)
              ? (s.total_prompt_tokens - s.suffix_start_offset)
              : 0U;
      report.total_expected_prefill_tokens += expected_suffix;
      prefill_tracks.emplace(s.seq_id,
                             PrefillTrack{s.suffix_start_offset, s.total_prompt_tokens,
                                          s.suffix_start_offset, true,
                                          s.promote_to_decode ? s.decode_steps : 0U, false});
      if (s.promote_to_decode) {
        report.total_expected_decode_tokens += s.decode_steps;
      }
    } else {
      report.total_expected_decode_tokens += s.decode_steps;
    }
  }

  bool scratchpad_ok = true;
  bool wmma_ok = true;
  bool budget_ok = true;

  std::stable_sort(arrivals.begin(), arrivals.end(), [](const auto* a, const auto* b) {
    return a->arrival_step < b->arrival_step;
  });
  size_t next_arrival = 0;
  for (size_t step = 0U; step < max_steps; ++step) {
    if (!scheduler.has_pending_work()) {
      if (next_arrival == arrivals.size() || arrivals[next_arrival]->arrival_step >= max_steps) break;
      step = std::max(step, arrivals[next_arrival]->arrival_step);
    }
    while (next_arrival < arrivals.size() && arrivals[next_arrival]->arrival_step == step) {
      const auto& s = *arrivals[next_arrival++];
      if (!injected.insert(s.seq_id).second) continue;
      if (s.is_prefill) {
        const bool ok = scheduler.add_prefill(s.seq_id, s.total_prompt_tokens, s.suffix_start_offset, s.priority);
        if (ok && s.suffix_start_offset == s.total_prompt_tokens && s.promote_to_decode && s.decode_steps) {
          prefill_tracks.at(s.seq_id).promoted = scheduler.add_decode(s.seq_id, s.total_prompt_tokens, s.decode_steps);
        }
      } else {
        (void)scheduler.add_decode(s.seq_id, s.total_prompt_tokens, s.decode_steps);
      }
    }
    if (!scheduler.has_pending_work()) continue;
    StepBatchPlan plan = scheduler.schedule_next_step();
    if (!plan.has_work()) break;

    report.total_steps = std::max(report.total_steps, static_cast<size_t>(plan.step_index + 1ULL));
    report.max_tokens_per_step = std::max(report.max_tokens_per_step, plan.total_tokens);
    report.max_wmma_padded_m = std::max(report.max_wmma_padded_m, plan.wmma_padded_m);
    report.max_peak_scratchpad_bytes =
        std::max(report.max_peak_scratchpad_bytes, plan.peak_scratchpad_bytes);

    if (plan.peak_scratchpad_bytes > cfg.max_scratchpad_bytes) scratchpad_ok = false;
    if (plan.total_tokens > cfg.max_token_budget_per_step) budget_ok = false;
    if (plan.wmma_padded_m < plan.total_tokens ||
        (cfg.wmma_align > 0U && (plan.wmma_padded_m % cfg.wmma_align) != 0U)) {
      wmma_ok = false;
    }

    for (const auto& slice : plan.prefill_slices) {
      report.total_scheduled_prefill_tokens += slice.token_count;
      auto it = prefill_tracks.find(slice.seq_id);
      if (it != prefill_tracks.end()) {
        PrefillTrack& tr = it->second;
        if (slice.token_offset != tr.next_expected) {
          tr.contiguous = false;
        }
        tr.next_expected = slice.token_offset + slice.token_count;
        if (slice.is_final_chunk && tr.promote_decode_steps > 0U && !tr.promoted) {
          tr.promoted = true;
          (void)scheduler.add_decode(slice.seq_id, tr.expected_end, tr.promote_decode_steps, 1U);
        }
      }
    }

    report.total_scheduled_decode_tokens += plan.decode_tokens;
    if (record_trace) {
      report.trace.push_back(std::move(plan));
    }
  }

  bool all_prefills_contiguous_and_complete = true;
  for (const auto& [sid, tr] : prefill_tracks) {
    (void)sid;
    if (!tr.contiguous || tr.next_expected != tr.expected_end) {
      all_prefills_contiguous_and_complete = false;
      break;
    }
  }

  report.max_decode_stall_steps = scheduler.stats().max_decode_stall_steps;
  report.token_coverage_100pct =
      all_prefills_contiguous_and_complete &&
      (report.total_scheduled_prefill_tokens == report.total_expected_prefill_tokens) &&
      (report.total_scheduled_decode_tokens == report.total_expected_decode_tokens);
  report.zero_decode_starvation = (report.max_decode_stall_steps == 0ULL);
  report.scratchpad_within_bound = scratchpad_ok;
  report.wmma_aligned = wmma_ok;
  report.budget_within_bound = budget_ok;
  return report;
}

}  // namespace strata::glimmer::chunked
