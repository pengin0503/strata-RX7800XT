#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — vLLM-Style Continuous Batching & Dynamic
// KV-Pressure Preemption Manager
// Drop-in C++20 header (namespace strata::glimmer::cont_batch)
//
// Target hardware: AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM, 64 MiB MALL)
// Integrates:
//   - strata::glimmer::radix::RadixPrefixCache (prefix hit/share + pin/unpin)
//   - strata::glimmer::chunked::ChunkedPrefillScheduler (decode-first budget)
//   - strata::glimmer::kv_compact::KvPagePool (strict O(1) page conservation)
//
// Hard invariants maintained after every operation:
//   1. active_slots() + free_slots() == config().max_slots
//   2. used_kv_pages() + free_kv_pages() == config().max_kv_pages
//   3. All preempted sequences retain generated progress and cleanly resume
//   4. Zero slot or KV page leaks when all requests finish or are cancelled
//
// Zero GPU/CUDA/HIP dependencies; compiles cleanly under C++20 with:
//   -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_chunked_prefill_scheduler.hpp"
#include "glimmer_config.hpp"
#include "glimmer_kv_page_compactor.hpp"
#include "glimmer_prefix_radix_cache.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::cont_batch {

using SeqId = chunked::SeqId;
using PageId = kv_compact::PageId;

inline constexpr uint32_t kDefaultMaxSlots = 16U;
inline constexpr uint32_t kDefaultMaxKvPages = 2048U;         // 131,072 tokens @ 64 tok/page
inline constexpr uint32_t kDefaultWatermarkFreePages = 64U;   // 4,096 tokens headroom
inline constexpr uint32_t kDefaultPageTokens = kv::kGlobalPageTokens;  // 64 tokens/page
inline constexpr uint32_t kDefaultTokenBudgetPerStep = 512U;

// ============================================================================
// Configuration
// ============================================================================
struct ContinuousBatchConfig {
  uint32_t max_slots = kDefaultMaxSlots;
  uint32_t max_kv_pages = kDefaultMaxKvPages;
  uint32_t watermark_free_pages = kDefaultWatermarkFreePages;
  uint32_t page_tokens = kDefaultPageTokens;
  uint32_t token_budget_per_step = kDefaultTokenBudgetPerStep;

  // Integrated subsystem parameters
  uint32_t wmma_align = chunked::kDefaultWmmaAlign;
  size_t max_scratchpad_bytes = chunked::kDefaultMaxScratchpadBytes;
  uint32_t max_prefill_seqs_per_step = 8U;
  uint32_t sink_pages = kv_compact::kDefaultSinkPages;
  uint32_t recent_pages = kv_compact::kDefaultRecentPages;
  bool retain_prefix_cache = false;  // If false, idle pages free immediately (0 pages on drain)

  // RX 7800 XT step latency cost model (amortizes weight reads across batch)
  double base_step_ms = 24.0;             // Fixed dense-weight read per forward pass
  double prefill_ms_per_token = 0.045;    // Incremental compute per prefill token
  double decode_ms_per_seq = 0.35;        // Incremental KV attention per active decode seq

  [[nodiscard]] bool validate(std::string* err = nullptr) const {
    if (max_slots == 0U) {
      if (err) *err = "max_slots must be positive";
      return false;
    }
    if (max_kv_pages == 0U) {
      if (err) *err = "max_kv_pages must be positive";
      return false;
    }
    if (watermark_free_pages >= max_kv_pages) {
      if (err) *err = "watermark_free_pages must be strictly less than max_kv_pages";
      return false;
    }
    if (page_tokens == 0U) {
      if (err) *err = "page_tokens must be positive";
      return false;
    }
    if (token_budget_per_step == 0U) {
      if (err) *err = "token_budget_per_step must be positive";
      return false;
    }
    return true;
  }
};

// ============================================================================
// Request State & Diagnostics
// ============================================================================
enum class RequestState : uint8_t {
  kWaiting = 0,
  kPrefilling = 1,
  kDecoding = 2,
  kPreempted = 3,
  kCompleted = 4,
  kCancelled = 5,
};

struct StepResult {
  uint64_t step_index = 0ULL;
  uint32_t admitted_new = 0U;
  uint32_t resumed_preempted = 0U;
  uint32_t preempted_count = 0U;
  uint32_t completed_count = 0U;
  uint32_t prefill_tokens = 0U;
  uint32_t decode_tokens = 0U;
  uint32_t total_tokens = 0U;
  uint32_t wmma_padded_m = 0U;
  size_t peak_scratchpad_bytes = 0U;
  uint32_t active_slots_after = 0U;
  uint32_t free_slots_after = 0U;
  uint32_t used_kv_pages_after = 0U;
  uint32_t free_kv_pages_after = 0U;
  double estimated_step_ms = 0.0;
  std::vector<SeqId> preempted_seq_ids;
  std::vector<SeqId> completed_seq_ids;
  bool has_work = false;
};

struct ManagerStats {
  uint64_t total_steps = 0ULL;
  uint64_t submitted_requests = 0ULL;
  uint64_t completed_requests = 0ULL;
  uint64_t cancelled_requests = 0ULL;
  uint64_t preemptions = 0ULL;
  uint64_t resumptions = 0ULL;
  uint64_t prefix_cache_hits = 0ULL;
  uint64_t prefix_cache_misses = 0ULL;
  uint64_t total_prefix_matched_tokens = 0ULL;
  uint64_t total_prefill_tokens = 0ULL;
  uint64_t total_decode_tokens = 0ULL;
  uint64_t evicted_idle_cache_pages = 0ULL;
  uint32_t peak_active_slots = 0U;
  uint32_t peak_used_kv_pages = 0U;
  uint32_t min_free_kv_pages = 0U;
  size_t peak_scratchpad_bytes = 0U;
  double total_estimated_ms = 0.0;

  [[nodiscard]] double aggregate_decode_tok_per_sec() const noexcept {
    return (total_estimated_ms > 0.0)
               ? (static_cast<double>(total_decode_tokens) * 1000.0 / total_estimated_ms)
               : 0.0;
  }

  [[nodiscard]] double aggregate_total_tok_per_sec() const noexcept {
    const double total_tok = static_cast<double>(total_prefill_tokens + total_decode_tokens);
    return (total_estimated_ms > 0.0) ? (total_tok * 1000.0 / total_estimated_ms) : 0.0;
  }
};

// ============================================================================
// ContinuousBatchManager
// ============================================================================
class ContinuousBatchManager {
 public:
  explicit ContinuousBatchManager(ContinuousBatchConfig cfg = {})
      : cfg_(sanitize_config(cfg)),
        kv_pool_(cfg_.max_kv_pages),
        radix_cache_(make_radix_config(cfg_)),
        scheduler_(make_scheduler_config(cfg_)),
        page_refcounts_(cfg_.max_kv_pages, 0U) {
    stats_.min_free_kv_pages = cfg_.max_kv_pages;
  }

  // Submits a new request with explicit prompt token IDs (enables RadixPrefixCache hits).
  bool submit_request(SeqId seq_id,
                      std::span<const int32_t> prompt_tokens,
                      size_t max_gen_tokens,
                      uint32_t priority = 0U) {
    if (prompt_tokens.empty() || prompt_tokens.size() > GlimmerConfig::kMaxContext) {
      return false;
    }
    if (requests_.find(seq_id) != requests_.end()) {
      return false;
    }

    return submit_owned(seq_id, {prompt_tokens.begin(),prompt_tokens.end()}, max_gen_tokens, priority);
  }

  // Convenience overload taking prompt length (synthesizes unique per-request tokens).
  bool submit_request(SeqId seq_id,
                      size_t prompt_len,
                      size_t max_gen_tokens,
                      uint32_t priority = 0U) {
    if (prompt_len == 0U || prompt_len > GlimmerConfig::kMaxContext || requests_.contains(seq_id)) {
      return false;
    }
    std::vector<int32_t> tokens(prompt_len);
    const int32_t base = static_cast<int32_t>((seq_id & 0xFFFFULL) * 131U + 17U);
    for (size_t i = 0U; i < prompt_len; ++i) {
      tokens[i] = base + static_cast<int32_t>(i & 0x7FFFU);
    }
    return submit_owned(seq_id, std::move(tokens), max_gen_tokens, priority);
  }

  // Cancels a waiting, preempted, prefilling, or decoding request and frees all resources.
  bool cancel_request(SeqId seq_id) {
    auto it = requests_.find(seq_id);
    if (it == requests_.end()) {
      return false;
    }
    RequestEntry& req = it->second;
    if (req.state == RequestState::kCompleted || req.state == RequestState::kCancelled) {
      return false;
    }

    switch (req.state) {
      case RequestState::kWaiting:
        std::erase(waiting_queue_, seq_id);
        break;
      case RequestState::kPreempted:
        std::erase(preempted_queue_, seq_id);
        break;
      case RequestState::kPrefilling:
      case RequestState::kDecoding:
        (void)scheduler_.remove_request(seq_id);
        release_sequence_resources(req);
        release_slot();
        std::erase(running_seq_ids_, seq_id);
        break;
      case RequestState::kCompleted:
      case RequestState::kCancelled:
        break;
    }

    retire_storage(req);
    req.state = RequestState::kCancelled;
    ++stats_.cancelled_requests;
    assert(check_invariants());
    return true;
  }

  // Advances the continuous batching engine by one step:
  //   1. If free_kv_pages < watermark_free_pages, reclaim idle prefix cache pages
  //      and preempt lowest-priority running requests until watermark is restored.
  //   2. Admit preempted requests (highest priority first), then waiting requests,
  //      subject to free slots and KV watermark headroom.
  //   3. Schedule one decode-first chunked-prefill step within token_budget_per_step.
  //   4. Allocate newly required KV pages (preempting lower-priority peers if needed).
  //   5. Promote finished prefills to decode, advance decodes, and retire completions.
  StepResult step() {
    StepResult result{};
    result.step_index = next_step_index_;

    // Phase 1: Reclaim idle prefix cache & enforce watermark via preemption.
    if (free_kv_pages() < cfg_.watermark_free_pages) {
      reclaim_idle_prefix_pages(cfg_.watermark_free_pages);
      preempt_until_watermark(cfg_.watermark_free_pages, std::nullopt, result);
    }

    // Phase 2: Admitting preempted requests first, then waiting requests.
    admit_from_queue(preempted_queue_, true, result);
    admit_from_queue(waiting_queue_, false, result);

    // Phase 3: Schedule one interleaved batch step.
    if (!scheduler_.has_pending_work()) {
      populate_after_metrics(result);
      assert(check_invariants());
      return result;
    }

    chunked::StepBatchPlan plan = scheduler_.schedule_next_step();
    if (!plan.has_work()) {
      populate_after_metrics(result);
      assert(check_invariants());
      return result;
    }

    result.has_work = true;
    result.wmma_padded_m = plan.wmma_padded_m;
    result.peak_scratchpad_bytes = plan.peak_scratchpad_bytes;
    ++next_step_index_;
    ++stats_.total_steps;

    // Phase 4: Process decode completions & allocate KV pages for decode growth.
    for (SeqId sid : plan.decode_seq_ids) {
      auto it = requests_.find(sid);
      if (it == requests_.end()) continue;
      RequestEntry& req = it->second;
      if (req.state != RequestState::kDecoding) continue;

      const size_t new_total_tokens = req.prompt_tokens.size() + req.generated_tokens + 1U;
      const size_t needed_pages = pages_for_tokens(new_total_tokens);
      if (!ensure_sequence_pages(req, needed_pages, result)) {
        // Could not allocate KV page even after peer preemption; preempt self.
        preempt_sequence(req, result);
        continue;
      }

      ++req.generated_tokens;
      ++result.decode_tokens;
      ++stats_.total_decode_tokens;

      if (req.generated_tokens >= req.max_gen_tokens) {
        complete_sequence(req, result);
      }
    }

    // Phase 5: Process prefill slices, allocate KV pages, and promote to decode.
    for (const auto& slice : plan.prefill_slices) {
      auto it = requests_.find(slice.seq_id);
      if (it == requests_.end()) continue;
      RequestEntry& req = it->second;
      if (req.state != RequestState::kPrefilling) continue;

      const size_t slice_end = slice.token_offset + slice.token_count;
      const size_t needed_pages = pages_for_tokens(slice_end);
      if (!ensure_sequence_pages(req, needed_pages, result)) {
        preempt_sequence(req, result);
        continue;
      }

      req.prefilled_tokens = slice_end;
      result.prefill_tokens += slice.token_count;
      stats_.total_prefill_tokens += slice.token_count;

      if (slice.is_final_chunk) {
        maybe_register_prefix_in_radix(req);
        if (req.generated_tokens >= req.max_gen_tokens) {
          complete_sequence(req, result);
        } else {
          req.state = RequestState::kDecoding;
          const size_t remaining_gen = req.max_gen_tokens - req.generated_tokens;
          const bool ok = scheduler_.add_decode(
              req.seq_id, req.prompt_tokens.size() + req.generated_tokens, remaining_gen, 1U);
          assert(ok);
          (void)ok;
        }
      }
    }

    result.total_tokens = result.decode_tokens + result.prefill_tokens;
    result.estimated_step_ms = estimate_step_latency_ms(result);
    stats_.total_estimated_ms += result.estimated_step_ms;

    populate_after_metrics(result);
    stats_.peak_scratchpad_bytes =
        std::max(stats_.peak_scratchpad_bytes, result.peak_scratchpad_bytes);

    assert(check_invariants());
    return result;
  }

  // Runs step() until all waiting, preempted, and running requests finish (or max_steps hit).
  size_t run_until_idle(size_t max_steps = 1000000U) {
    size_t steps = 0U;
    while (has_pending_work() && steps < max_steps) {
      const StepResult r = step();
      ++steps;
      if (!r.has_work && !r.admitted_new && !r.resumed_preempted &&
          !r.preempted_count && !r.completed_count) break; // blocked until external state changes
    }
    return steps;
  }

  // Evicts all unpinned idle prefix cache leaves and returns their pages to kv_pool_.
  uint32_t flush_prefix_cache() {
    uint32_t freed_total = 0U;
    std::vector<kv::BlockId> freed_pages;
    while (radix_cache_.evict_lru_leaf(&freed_pages)) {
      for (kv::BlockId pid : freed_pages) {
        if (pid < page_refcounts_.size() && page_refcounts_[pid] > 0U) {
          --page_refcounts_[pid];
          if (page_refcounts_[pid] == 0U) {
            if (kv_pool_.free(pid)) {
              ++freed_total;
              ++stats_.evicted_idle_cache_pages;
            }
          }
        }
      }
      freed_pages.clear();
    }
    // Clear any cached-only tracking map entries whose physical pages are now freed.
    assert(check_invariants());
    return freed_total;
  }

  [[nodiscard]] bool has_pending_work() const noexcept {
    return active_slots_ > 0U || !waiting_queue_.empty() || !preempted_queue_.empty();
  }

  [[nodiscard]] bool check_invariants() const noexcept {
    const bool slots_ok = (active_slots_ + free_slots()) == cfg_.max_slots;
    const bool pages_ok = kv_pool_.check_invariant();
    const bool running_ok = running_seq_ids_.size() == static_cast<size_t>(active_slots_);
    return slots_ok && pages_ok && running_ok;
  }

  [[nodiscard]] uint32_t active_slots() const noexcept { return active_slots_; }
  [[nodiscard]] uint32_t free_slots() const noexcept { return cfg_.max_slots - active_slots_; }
  [[nodiscard]] uint32_t used_kv_pages() const noexcept { return kv_pool_.used_pages(); }
  [[nodiscard]] uint32_t free_kv_pages() const noexcept { return kv_pool_.free_pages(); }
  [[nodiscard]] size_t waiting_count() const noexcept { return waiting_queue_.size(); }
  [[nodiscard]] size_t preempted_count() const noexcept { return preempted_queue_.size(); }

  [[nodiscard]] RequestState request_state(SeqId seq_id) const noexcept {
    const auto it = requests_.find(seq_id);
    if (it == requests_.end()) return RequestState::kCancelled;
    return it->second.state;
  }

  [[nodiscard]] size_t generated_tokens(SeqId seq_id) const noexcept {
    const auto it = requests_.find(seq_id);
    if (it == requests_.end()) return 0U;
    return it->second.generated_tokens;
  }

  [[nodiscard]] const ContinuousBatchConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const ManagerStats& stats() const noexcept { return stats_; }
  [[nodiscard]] const kv_compact::KvPagePool& kv_pool() const noexcept { return kv_pool_; }
  [[nodiscard]] const radix::RadixPrefixCache& radix_cache() const noexcept { return radix_cache_; }
  [[nodiscard]] const chunked::ChunkedPrefillScheduler& scheduler() const noexcept {
    return scheduler_;
  }

 private:

  struct RequestEntry {
    SeqId seq_id = 0ULL;
    std::vector<int32_t> prompt_tokens;
    size_t max_gen_tokens = 0U;
    size_t prefilled_tokens = 0U;
    size_t generated_tokens = 0U;
    uint32_t priority = 0U;
    uint64_t submit_order = 0ULL;
    uint64_t admit_order = 0ULL;
    RequestState state = RequestState::kWaiting;

    // Owned/shared physical KV pages & RadixPrefixCache pin handle
    std::vector<PageId> kv_pages;
    radix::NodeId radix_node_id = radix::kInvalidNode;
    size_t radix_prefix_pages = 0U;
  };

  bool submit_owned(SeqId id, std::vector<int32_t> tokens, size_t max_gen, uint32_t priority) {
    RequestEntry req{};
    req.seq_id=id;
    req.prompt_tokens=std::move(tokens);
    req.max_gen_tokens=max_gen;
    req.priority=priority;
    req.submit_order=next_submit_order_;
    waiting_queue_.push_back(id);
    try { requests_.emplace(id,std::move(req)); }
    catch (...) { waiting_queue_.pop_back(); throw; }
    ++next_submit_order_;
    ++stats_.submitted_requests;
    assert(check_invariants());
    return true;
  }

  [[nodiscard]] static ContinuousBatchConfig sanitize_config(ContinuousBatchConfig cfg) noexcept {
    if (cfg.max_slots == 0U) cfg.max_slots = kDefaultMaxSlots;
    if (cfg.max_kv_pages == 0U) cfg.max_kv_pages = kDefaultMaxKvPages;
    if (cfg.page_tokens == 0U) cfg.page_tokens = kDefaultPageTokens;
    if (cfg.watermark_free_pages >= cfg.max_kv_pages) {
      cfg.watermark_free_pages = cfg.max_kv_pages / 4U;
    }
    if (cfg.token_budget_per_step == 0U) {
      cfg.token_budget_per_step = kDefaultTokenBudgetPerStep;
    }
    return cfg;
  }

  [[nodiscard]] static radix::RadixCacheConfig make_radix_config(
      const ContinuousBatchConfig& cfg) noexcept {
    radix::RadixCacheConfig rcfg{};
    rcfg.page_tokens = cfg.page_tokens;
    rcfg.num_global_layers = GlimmerConfig::kNumGlobalLayers;
    rcfg.max_pages = cfg.max_kv_pages;
    rcfg.max_nodes = std::max<size_t>(256U, static_cast<size_t>(cfg.max_kv_pages) * 2U);
    return rcfg;
  }

  [[nodiscard]] static chunked::ChunkedPrefillConfig make_scheduler_config(
      const ContinuousBatchConfig& cfg) noexcept {
    chunked::ChunkedPrefillConfig scfg{};
    scfg.chunk_size = cfg.token_budget_per_step;
    scfg.max_token_budget_per_step = cfg.token_budget_per_step;
    scfg.max_scratchpad_bytes = cfg.max_scratchpad_bytes;
    scfg.wmma_align = cfg.wmma_align;
    scfg.max_decode_seqs_per_step = cfg.max_slots;
    scfg.max_prefill_seqs_per_step = cfg.max_prefill_seqs_per_step;
    return scfg;
  }

  [[nodiscard]] size_t pages_for_tokens(size_t tokens) const noexcept {
    if (tokens == 0U) return 0U;
    const size_t pt = std::max<size_t>(1U, static_cast<size_t>(cfg_.page_tokens));
    return ((tokens - 1U) / pt) + 1U;
  }

  // Keep the public completion/state tombstone, not each completed client's
  // token tape and page-vector capacity for the lifetime of the manager.
  static void retire_storage(RequestEntry& req) noexcept {
    std::vector<int32_t>().swap(req.prompt_tokens);
    std::vector<PageId>().swap(req.kv_pages);
  }

  void acquire_slot() noexcept {
    assert(active_slots_ < cfg_.max_slots);
    ++active_slots_;
    stats_.peak_active_slots=std::max(stats_.peak_active_slots,active_slots_);
  }

  void release_slot() noexcept {
    assert(active_slots_ > 0U);
    --active_slots_;
  }

  void retain_page(PageId pid) noexcept {
    assert(pid < page_refcounts_.size());
    ++page_refcounts_[pid];
  }

  void release_page(PageId pid) noexcept {
    assert(pid < page_refcounts_.size());
    assert(page_refcounts_[pid] > 0U);
    --page_refcounts_[pid];
    if (page_refcounts_[pid] == 0U) {
      const bool ok = kv_pool_.free(pid);
      assert(ok);
      (void)ok;
    }
  }

  void release_sequence_resources(RequestEntry& req) {
    if (req.radix_node_id != radix::kInvalidNode) {
      (void)radix_cache_.unpin_prefix(req.radix_node_id);
      req.radix_node_id = radix::kInvalidNode;
    }
    for (PageId pid : req.kv_pages) {
      release_page(pid);
    }
    req.kv_pages.clear();
    req.radix_prefix_pages = 0U;

    // When retain_prefix_cache is false, immediately drop any now-unpinned idle
    // radix leaves so kv_pool_ reaches exactly 0 used pages when all seqs drain.
    if (!cfg_.retain_prefix_cache) {
      reclaim_idle_prefix_pages(cfg_.max_kv_pages);
    }
  }

  void release_cache_page(PageId p) noexcept {
    if(p>=page_refcounts_.size() || !page_refcounts_[p]) return;
    if(page_refcounts_[p]==1) ++stats_.evicted_idle_cache_pages;
    release_page(p);
  }

  void reclaim_idle_prefix_pages(uint32_t target_free_pages) {
    std::vector<kv::BlockId> freed_pages;
    while (kv_pool_.free_pages() < target_free_pages) {
      if (!radix_cache_.evict_lru_leaf(&freed_pages)) {
        break;
      }
      for (kv::BlockId pid : freed_pages) {
        release_cache_page(pid);
      }
      freed_pages.clear();
    }
  }

  void maybe_register_prefix_in_radix(RequestEntry& req) {
    if (!cfg_.retain_prefix_cache && active_slots_ <= 1U) {
      return;  // No peer can share while alone and idle retention is disabled.
    }
    const size_t full_pages = req.prompt_tokens.size() / static_cast<size_t>(cfg_.page_tokens);
    if (full_pages == 0U || req.kv_pages.size() < full_pages) {
      return;
    }
    if (req.radix_node_id != radix::kInvalidNode && req.radix_prefix_pages == full_pages) return;

    const auto ins = radix_cache_.insert_prefix(
        std::span<const int32_t>(req.prompt_tokens),
        std::span<const kv::BlockId>(req.kv_pages.data(), full_pages));
    if (!ins.freed_page_ids.empty()) {
      for (kv::BlockId pid : ins.freed_page_ids) {
        release_cache_page(pid);
      }
    }
    if (ins.ok && ins.leaf_node_id != radix::kInvalidNode) {
      // Retain refcounts for any pages now referenced by the cache leaf.
      if (ins.inserted_pages > 0U) {
        const size_t start_page = full_pages - ins.inserted_pages;
        for (size_t p = start_page; p < full_pages; ++p) {
          retain_page(req.kv_pages[p]);
        }
      }
      // Pin the longer prefix before releasing our old ancestor (or compressed
      // edge). Physical pages have independent cache and request references.
      if (radix_cache_.pin_prefix(ins.leaf_node_id)) {
        if (req.radix_node_id != radix::kInvalidNode)
          (void)radix_cache_.unpin_prefix(req.radix_node_id);
        req.radix_node_id = ins.leaf_node_id;
        req.radix_prefix_pages = full_pages;
      }
    }
  }

  [[nodiscard]] std::optional<SeqId> select_preemption_victim(std::optional<SeqId> exclude_seq_id) const noexcept {
    std::optional<SeqId> victim;
    uint32_t worst_priority = std::numeric_limits<uint32_t>::max();
    uint64_t latest_admit = 0ULL;

    for (SeqId sid : running_seq_ids_) {
      if (sid == exclude_seq_id) continue;
      const auto it = requests_.find(sid);
      if (it == requests_.end()) continue;
      const RequestEntry& r = it->second;
      if (r.state != RequestState::kPrefilling && r.state != RequestState::kDecoding) {
        continue;
      }
      if (r.kv_pages.empty()) continue;

      if (!victim || r.priority < worst_priority ||
          (r.priority == worst_priority && r.admit_order > latest_admit)) {
        victim = sid;
        worst_priority = r.priority;
        latest_admit = r.admit_order;
      }
    }
    return victim;
  }

  void preempt_sequence(RequestEntry& victim, StepResult& result) {
    (void)scheduler_.remove_request(victim.seq_id);
    release_sequence_resources(victim);
    release_slot();
    std::erase(running_seq_ids_, victim.seq_id);

    victim.prefilled_tokens = 0U;
    victim.state = RequestState::kPreempted;
    preempted_queue_.push_back(victim.seq_id);

    ++stats_.preemptions;
    ++result.preempted_count;
    result.preempted_seq_ids.push_back(victim.seq_id);
  }

  void preempt_until_watermark(uint32_t target_free_pages,
                               std::optional<SeqId> exclude_seq_id,
                               StepResult& result) {
    while (free_kv_pages() < target_free_pages) {
      // Avoid preempting the sole active sequence when no other seq exists.
      if (!exclude_seq_id && running_seq_ids_.size() <= 1U) {
        break;
      }
      const auto victim_id = select_preemption_victim(exclude_seq_id);
      if (!victim_id) {
        break;
      }
      auto it = requests_.find(*victim_id);
      if (it == requests_.end()) break;
      preempt_sequence(it->second, result);
    }
  }

  bool ensure_sequence_pages(RequestEntry& req, size_t needed_total_pages, StepResult& result) {
    while (req.kv_pages.size() < needed_total_pages) {
      if (free_kv_pages() == 0U) {
        reclaim_idle_prefix_pages(1U);
      }
      if (free_kv_pages() == 0U) {
        const auto victim_id = select_preemption_victim(req.seq_id);
        if (!victim_id) {
          return false;
        }
        auto it = requests_.find(*victim_id);
        if (it == requests_.end()) return false;
        preempt_sequence(it->second, result);
        // Releasing a borrowed page may merely unpin a cache leaf; retry
        // reclamation before declaring there is no room for this request.
        continue;
      }

      // Grow the request directory before acquiring a physical page. A
      // failed vector allocation must not orphan a retained KV owner.
      req.kv_pages.push_back(kv_compact::kInvalidPage);
      const PageId pid = kv_pool_.allocate();
      if (pid == kv_compact::kInvalidPage) {
        req.kv_pages.pop_back();
        return false;
      }
      retain_page(pid);
      req.kv_pages.back() = pid;
      stats_.peak_used_kv_pages=std::max(stats_.peak_used_kv_pages,kv_pool_.used_pages());
      stats_.min_free_kv_pages=std::min(stats_.min_free_kv_pages,kv_pool_.free_pages());
    }
    return true;
  }

  void complete_sequence(RequestEntry& req, StepResult& result) {
    (void)scheduler_.remove_request(req.seq_id);
    release_sequence_resources(req);
    release_slot();
    std::erase(running_seq_ids_, req.seq_id);

    retire_storage(req);
    req.state = RequestState::kCompleted;
    ++stats_.completed_requests;
    ++result.completed_count;
    result.completed_seq_ids.push_back(req.seq_id);
  }

  void admit_from_queue(std::deque<SeqId>& queue, bool is_resumption, StepResult& result) {
    if (queue.empty() || free_slots() == 0U || scheduler_.effective_token_budget() == 0U) {
      return;
    }

    // Stable priority ordering (highest priority first, FCFS tie-break).
    std::vector<SeqId> ordered(queue.begin(), queue.end());
    std::stable_sort(ordered.begin(), ordered.end(), [&](SeqId a, SeqId b) {
      const auto ita = requests_.find(a);
      const auto itb = requests_.find(b);
      const uint32_t pa = (ita != requests_.end()) ? ita->second.priority : 0U;
      const uint32_t pb = (itb != requests_.end()) ? itb->second.priority : 0U;
      return pa > pb;
    });

    std::deque<SeqId> remaining;
    for (SeqId sid : ordered) {
      auto it = requests_.find(sid);
      if (it == requests_.end()) continue;
      RequestEntry& req = it->second;

      if (free_slots() == 0U) {
        remaining.push_back(sid);
        continue;
      }

      const size_t total_ctx = req.prompt_tokens.size() + req.generated_tokens;
      // Protect any reusable prefix before reclaiming idle pages. Only
      // the first remaining scheduler chunk requires fresh physical pages.
      auto match = radix_cache_.match_prefix(req.prompt_tokens);
      const bool reuse = match.cache_hit &&
          std::all_of(match.matched_page_ids.begin(),match.matched_page_ids.end(),
            [&](PageId p){ return p<page_refcounts_.size() && page_refcounts_[p]; }) &&
          radix_cache_.pin_prefix(match.matched_node_id);
      const size_t suffix_offset = reuse ? match.suffix_start_offset : 0U;
      const size_t rest = total_ctx-suffix_offset;
      const size_t next_tokens = rest ? std::min<size_t>(rest,scheduler_.effective_token_budget())
                                  : (req.generated_tokens<req.max_gen_tokens ? 1U : 0U);
      const uint64_t required = pages_for_tokens(next_tokens) +
          (active_slots_ ? static_cast<uint64_t>(cfg_.watermark_free_pages) : 0U);
      // An aggregated pin on a compressed edge includes its unmatched
      // suffix. Pin the exact shared boundary when the remaining prefill or
      // a later decode could need that storage, not just the very first chunk.
      const uint64_t free_tokens=uint64_t{free_kv_pages()}*cfg_.page_tokens;
      if (reuse && match.partial_edge &&
          (free_kv_pages()<required || rest>free_tokens ||
           req.max_gen_tokens-req.generated_tokens>free_tokens-rest)) {
        const auto boundary=radix_cache_.insert_prefix(
            std::span<const int32_t>(req.prompt_tokens).first(suffix_offset),match.matched_page_ids);
        for (PageId p:boundary.freed_page_ids) release_cache_page(p);
        if (boundary.ok && radix_cache_.pin_prefix(boundary.leaf_node_id)) {
          (void)radix_cache_.unpin_prefix(match.matched_node_id);
          match.matched_node_id=boundary.leaf_node_id;
        }
      }
      if (required <= cfg_.max_kv_pages && free_kv_pages()<required)
        reclaim_idle_prefix_pages(static_cast<uint32_t>(required));
      if (free_kv_pages() < required) {
        if(reuse) (void)radix_cache_.unpin_prefix(match.matched_node_id);
        remaining.push_back(sid);
        continue;
      }
      if (reuse) {
        req.radix_node_id = match.matched_node_id;
        req.radix_prefix_pages = match.matched_page_ids.size();
        // The result already owns the physical page directory. Transfer it
        // rather than constructing an identical vector one element at a time.
        req.kv_pages=std::move(match.matched_page_ids);
        for (PageId p:req.kv_pages) retain_page(p);
        ++stats_.prefix_cache_hits;
        stats_.total_prefix_matched_tokens+=suffix_offset;
      } else ++stats_.prefix_cache_misses;

      req.prefilled_tokens = suffix_offset;
      req.admit_order = next_admit_order_++;
      acquire_slot();
      running_seq_ids_.push_back(sid);

      if (suffix_offset < total_ctx) {
        req.state = RequestState::kPrefilling;
        const bool ok = scheduler_.add_prefill(sid, total_ctx, suffix_offset, req.priority);
        assert(ok);
        (void)ok;
      } else if (req.generated_tokens < req.max_gen_tokens) {
        req.state = RequestState::kDecoding;
        const bool ok =
            scheduler_.add_decode(sid, total_ctx, req.max_gen_tokens - req.generated_tokens, 1U);
        assert(ok);
        (void)ok;
      } else {
        complete_sequence(req, result);
        continue;
      }

      if (is_resumption) {
        ++stats_.resumptions;
        ++result.resumed_preempted;
      } else {
        ++result.admitted_new;
      }
    }

    queue = std::move(remaining);
  }

  [[nodiscard]] double estimate_step_latency_ms(const StepResult& r) const noexcept {
    if (!r.has_work) return 0.0;
    return cfg_.base_step_ms + static_cast<double>(r.prefill_tokens) * cfg_.prefill_ms_per_token +
           static_cast<double>(r.decode_tokens) * cfg_.decode_ms_per_seq;
  }

  void populate_after_metrics(StepResult& r) const noexcept {
    r.active_slots_after = active_slots_;
    r.free_slots_after = free_slots();
    r.used_kv_pages_after = used_kv_pages();
    r.free_kv_pages_after = free_kv_pages();
  }

  ContinuousBatchConfig cfg_{};
  kv_compact::KvPagePool kv_pool_;
  radix::RadixPrefixCache radix_cache_;
  chunked::ChunkedPrefillScheduler scheduler_;

  std::vector<uint32_t> page_refcounts_;
  std::unordered_map<SeqId, RequestEntry> requests_;
  std::deque<SeqId> waiting_queue_;
  std::deque<SeqId> preempted_queue_;
  std::vector<SeqId> running_seq_ids_;

  uint32_t active_slots_ = 0U;
  uint64_t next_submit_order_ = 0ULL;
  uint64_t next_admit_order_ = 0ULL;
  uint64_t next_step_index_ = 0ULL;
  ManagerStats stats_{};
};

}  // namespace strata::glimmer::cont_batch
