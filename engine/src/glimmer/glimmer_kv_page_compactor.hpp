#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — H2O / StreamingLLM Heavy-Hitter Global KV Page
// Eviction & Defragmenting Compactor (namespace strata::glimmer::kv_compact)
//
// Designed for ultra-long sessions (131K -> 512K+ tokens) on 16 GB RX 7800 XT:
//   - KvPagePool: 64-token Global KV pages with O(1) free-list & O(1) relocate,
//     strict conservation invariant: used_pages() + free_pages() == max_pages().
//   - HeavyHitterPageTracker: exponentially decayed attention mass per Global KV
//     page (default decay = 0.99f, NaN/Inf sanitized) with strict pinning for:
//       * Global Sink pages (logical_page_idx < sink_pages, default 4 = 256 tok,
//         aligned with the 4.5 MiB MALL global sink partition)
//       * Recent tail pages (last `recent_pages` pages, default 16 = 1024 tok)
//       * Externally pinned pages (ref_count > 0 from RadixPrefixCache requests)
//   - KvPageCompactor: evict_cold_pages(target_free_pages) +
//     defragment_page_table() producing safe, non-clobbering contiguous
//     physical-to-logical copy moves (PageMoveOp).
//
// Zero GPU/CUDA/HIP dependencies; compiles cleanly under C++20 with:
//   -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_hybrid_kv_cache.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::glimmer::kv_compact {

using PageId = kv::BlockId;
inline constexpr PageId kInvalidPage = kv::kInvalidBlock;
inline constexpr uint32_t kPageTokens = kv::kGlobalPageTokens;  // 64 tokens/page
inline constexpr uint32_t kDefaultSinkPages = 4U;               // 256 tokens (4.5 MiB MALL sink)
inline constexpr uint32_t kDefaultRecentPages = 16U;            // 1024 tokens recent tail
inline constexpr float kDefaultDecay = 0.99f;

// ============================================================================
// Configuration & Diagnostic Structs
// ============================================================================
struct CompactorConfig {
  uint32_t max_pages = 2048U;              // 2048 * 64 = 131,072 tokens
  uint32_t sink_pages = kDefaultSinkPages; // First 4 logical pages (256 tokens)
  uint32_t recent_pages = kDefaultRecentPages;  // Last 16 logical pages (1024 tokens)
  float decay = kDefaultDecay;             // Exponential decay per step (0, 1]
  kv::GlobalKvDtype global_dtype = kv::GlobalKvDtype::kQ4_1;
  size_t page_bytes = kv::global_bytes_per_page_all_layers(kv::GlobalKvDtype::kQ4_1);
};

// Describes a single physical KV page copy from src_phys -> dst_phys.
// Sequential execution is guaranteed safe: dst_phys is always unallocated when
// its PageMoveOp executes (zero clobbering, no staging buffer required).
struct PageMoveOp {
  PageId src_phys = kInvalidPage;
  PageId dst_phys = kInvalidPage;
  uint32_t logical_page_idx = 0U;
  size_t bytes = 0U;
};

struct LogicalPageEntry {
  PageId phys_id = kInvalidPage;
  uint32_t logical_page_idx = 0U;
  float heavy_hitter_score = 0.0f;
  uint32_t ref_count = 0U;          // External pins (e.g., RadixPrefixCache)
  uint64_t last_access_step = 0ULL;
  bool present = false;
};

struct EvictionResult {
  uint32_t evicted_count = 0U;
  uint32_t free_pages_after = 0U;
  bool target_met = false;
  std::vector<PageId> evicted_phys_ids;
  std::vector<uint32_t> evicted_logical_indices;
};

struct DefragResult {
  uint32_t live_pages = 0U;
  uint32_t moves_count = 0U;
  float fragmentation_before = 0.0f;
  float fragmentation_after = 0.0f;
  std::vector<PageMoveOp> moves;
};

// ============================================================================
// KvPagePool — 64-Token Physical Page Pool with O(1) Free-List & O(1) Relocate
// Strict Conservation Invariant: used_pages() + free_pages() == max_pages()
// ============================================================================
class KvPagePool {
 public:
  explicit KvPagePool(uint32_t max_pages = 2048U)
      : max_pages_(max_pages),
        used_pages_(0U),
        free_list_(max_pages),
        free_pos_(max_pages, 0U),
        allocated_(max_pages, 0U) {
    // Push in descending order so pop_back() hands out 0, 1, 2, ... sequentially.
    for (uint32_t i = 0U; i < max_pages_; ++i) {
      const PageId pid = (max_pages_ - 1U) - i;
      free_list_[i] = pid;
      free_pos_[pid] = i;
    }
  }

  [[nodiscard]] PageId allocate() noexcept {
    if (free_list_.empty()) {
      return kInvalidPage;
    }
    const PageId pid = free_list_.back();
    free_list_.pop_back();
    free_pos_[pid] = kNotInFreeList;
    allocated_[pid] = 1U;
    ++used_pages_;
    assert(check_invariant());
    return pid;
  }

  bool free(PageId phys_id) noexcept {
    if (phys_id >= max_pages_ || allocated_[phys_id] == 0U) {
      return false;
    }
    allocated_[phys_id] = 0U;
    --used_pages_;
    free_pos_[phys_id] = static_cast<uint32_t>(free_list_.size());
    free_list_.push_back(phys_id);
    assert(check_invariant());
    return true;
  }

  // O(1) ownership transfer from an allocated src_phys to an unallocated dst_phys.
  // Used by defragment_page_table() to keep pool accounting exact.
  bool relocate(PageId src_phys, PageId dst_phys) noexcept {
    if (src_phys >= max_pages_ || dst_phys >= max_pages_ || src_phys == dst_phys) {
      return false;
    }
    if (allocated_[src_phys] == 0U || allocated_[dst_phys] != 0U) {
      return false;
    }
    // Remove dst_phys from free_list_ in O(1) via swap-with-back.
    const uint32_t dst_idx = free_pos_[dst_phys];
    const PageId back_pid = free_list_.back();
    free_list_[dst_idx] = back_pid;
    free_pos_[back_pid] = dst_idx;
    free_list_.pop_back();
    free_pos_[dst_phys] = kNotInFreeList;

    // Flip allocation bits and push src_phys into free_list_ in O(1).
    allocated_[dst_phys] = 1U;
    allocated_[src_phys] = 0U;
    free_pos_[src_phys] = static_cast<uint32_t>(free_list_.size());
    free_list_.push_back(src_phys);
    assert(check_invariant());
    return true;
  }

  [[nodiscard]] bool is_allocated(PageId phys_id) const noexcept {
    return (phys_id < max_pages_) && (allocated_[phys_id] != 0U);
  }

  [[nodiscard]] uint32_t used_pages() const noexcept { return used_pages_; }
  [[nodiscard]] uint32_t free_pages() const noexcept {
    return static_cast<uint32_t>(free_list_.size());
  }
  [[nodiscard]] uint32_t max_pages() const noexcept { return max_pages_; }
  [[nodiscard]] static constexpr uint32_t page_tokens() noexcept { return kPageTokens; }

  [[nodiscard]] bool check_invariant() const noexcept {
    const uint64_t total = uint64_t{used_pages_} + uint64_t{free_pages()};
    return total == uint64_t{max_pages_};
  }

  // External fragmentation ratio: fraction of free holes inside the active
  // physical span [0, highest_allocated_phys]. Returns 0.0f when empty or packed.
  [[nodiscard]] float fragmentation_ratio() const noexcept {
    if (used_pages_ == 0U) {
      return 0.0f;
    }
    uint32_t max_used_idx = 0U;
    bool found = false;
    for (uint32_t i = max_pages_; i > 0U; --i) {
      if (allocated_[i - 1U] != 0U) {
        max_used_idx = i - 1U;
        found = true;
        break;
      }
    }
    if (!found) {
      return 0.0f;
    }
    const uint32_t span = max_used_idx + 1U;
    const uint32_t holes = (span > used_pages_) ? (span - used_pages_) : 0U;
    return static_cast<float>(holes) / static_cast<float>(span);
  }

  void reset() noexcept {
    used_pages_ = 0U;
    free_list_.resize(max_pages_);
    for (uint32_t i = 0U; i < max_pages_; ++i) {
      const PageId pid = (max_pages_ - 1U) - i;
      free_list_[i] = pid;
      free_pos_[pid] = i;
      allocated_[pid] = 0U;
    }
    assert(check_invariant());
  }

 private:
  static constexpr uint32_t kNotInFreeList = std::numeric_limits<uint32_t>::max();

  uint32_t max_pages_ = 0U;
  uint32_t used_pages_ = 0U;
  std::vector<PageId> free_list_;
  std::vector<uint32_t> free_pos_;
  std::vector<uint8_t> allocated_;
};

// ============================================================================
// HeavyHitterPageTracker — Exponentially Decayed Attention Mass + Pin Rules
// ============================================================================
class HeavyHitterPageTracker {
 public:
  explicit HeavyHitterPageTracker(uint32_t sink_pages = kDefaultSinkPages,
                                  uint32_t recent_pages = kDefaultRecentPages,
                                  float decay = kDefaultDecay)
      : sink_pages_(sink_pages),
        recent_pages_(recent_pages),
        decay_(sanitize_decay(decay)) {}

  // Sanitizes NaN / Inf / negative attention mass to 0.0f.
  [[nodiscard]] static float sanitize_mass(float raw_mass) noexcept {
    const float v = kv::sanitize_finite(raw_mass);
    return (v > 0.0f) ? v : 0.0f;
  }

  [[nodiscard]] static float sanitize_decay(float raw_decay) noexcept {
    if (!std::isfinite(raw_decay) || raw_decay <= 0.0f) {
      return kDefaultDecay;
    }
    return std::min(raw_decay, 1.0f);
  }

  void ensure_size(uint32_t logical_len) {
    if (entries_.size() < logical_len) {
      const uint32_t old_sz = static_cast<uint32_t>(entries_.size());
      entries_.resize(logical_len);
      for (uint32_t i = old_sz; i < logical_len; ++i) {
        entries_[i].logical_page_idx = i;
      }
    }
  }

  void register_page(uint32_t logical_page_idx, PageId phys_id, float initial_score = 0.0f) {
    if (logical_page_idx == std::numeric_limits<uint32_t>::max()) return;
    ensure_size(logical_page_idx + 1U);
    auto& e = entries_[logical_page_idx];
    e.logical_page_idx = logical_page_idx;
    e.phys_id = phys_id;
    e.heavy_hitter_score = sanitize_mass(initial_score);
    e.last_access_step = ++step_;
    e.present = (phys_id != kInvalidPage);
  }

  void update_physical(uint32_t logical_page_idx, PageId new_phys_id) noexcept {
    if (logical_page_idx >= entries_.size()) return;
    entries_[logical_page_idx].phys_id = new_phys_id;
    entries_[logical_page_idx].present = (new_phys_id != kInvalidPage);
  }

  void mark_evicted(uint32_t logical_page_idx) noexcept {
    if (logical_page_idx >= entries_.size()) return;
    entries_[logical_page_idx].phys_id = kInvalidPage;
    entries_[logical_page_idx].present = false;
  }

  void step_decay() noexcept {
    ++step_;
    for (auto& e : entries_) {
      if (!e.present) continue;
      e.heavy_hitter_score = sanitize_mass(e.heavy_hitter_score * decay_);
    }
  }

  void record_attention_mass(uint32_t logical_page_idx, float mass) noexcept {
    if (logical_page_idx >= entries_.size()) return;
    auto& e = entries_[logical_page_idx];
    if (!e.present) return;
    const float clean_mass = sanitize_mass(mass);
    const float prev = sanitize_mass(e.heavy_hitter_score);
    e.heavy_hitter_score = sanitize_mass(prev + clean_mass);
    if (clean_mass > 0.0f) {
      e.last_access_step = ++step_;
    }
  }

  void record_attention_batch(std::span<const float> page_masses,
                              bool apply_decay = true) noexcept {
    if (apply_decay) {
      step_decay();
    }
    const size_t n = std::min(page_masses.size(), entries_.size());
    for (size_t i = 0; i < n; ++i) {
      record_attention_mass(static_cast<uint32_t>(i), page_masses[i]);
    }
  }

  bool pin_external(uint32_t logical_page_idx) noexcept {
    if (logical_page_idx >= entries_.size() || !entries_[logical_page_idx].present) {
      return false;
    }
    if (entries_[logical_page_idx].ref_count < std::numeric_limits<uint32_t>::max()) {
      ++entries_[logical_page_idx].ref_count;
    }
    return true;
  }

  bool unpin_external(uint32_t logical_page_idx) noexcept {
    if (logical_page_idx >= entries_.size() || entries_[logical_page_idx].ref_count == 0U) {
      return false;
    }
    --entries_[logical_page_idx].ref_count;
    return true;
  }

  [[nodiscard]] bool is_sink_page(uint32_t logical_page_idx) const noexcept {
    return logical_page_idx < sink_pages_;
  }

  [[nodiscard]] bool is_recent_page(uint32_t logical_page_idx,
                                    uint32_t logical_len) const noexcept {
    if (recent_pages_ == 0U || logical_len == 0U) {
      return false;
    }
    const uint32_t tail_start = (logical_len > recent_pages_) ? (logical_len - recent_pages_) : 0U;
    return logical_page_idx >= tail_start && logical_page_idx < logical_len;
  }

  [[nodiscard]] bool is_externally_pinned(uint32_t logical_page_idx) const noexcept {
    return (logical_page_idx < entries_.size()) && (entries_[logical_page_idx].ref_count > 0U);
  }

  [[nodiscard]] bool is_pinned(uint32_t logical_page_idx, uint32_t logical_len) const noexcept {
    return is_sink_page(logical_page_idx) ||
           is_recent_page(logical_page_idx, logical_len) ||
           is_externally_pinned(logical_page_idx);
  }

  [[nodiscard]] float score(uint32_t logical_page_idx) const noexcept {
    if (logical_page_idx >= entries_.size()) return 0.0f;
    return entries_[logical_page_idx].heavy_hitter_score;
  }

  [[nodiscard]] uint32_t ref_count(uint32_t logical_page_idx) const noexcept {
    if (logical_page_idx >= entries_.size()) return 0U;
    return entries_[logical_page_idx].ref_count;
  }

  [[nodiscard]] const LogicalPageEntry* entry(uint32_t logical_page_idx) const noexcept {
    return (logical_page_idx < entries_.size()) ? &entries_[logical_page_idx] : nullptr;
  }

  [[nodiscard]] const std::vector<LogicalPageEntry>& entries() const noexcept {
    return entries_;
  }

  [[nodiscard]] uint32_t sink_pages() const noexcept { return sink_pages_; }
  [[nodiscard]] uint32_t recent_pages() const noexcept { return recent_pages_; }
  [[nodiscard]] float decay() const noexcept { return decay_; }
  [[nodiscard]] uint64_t step() const noexcept { return step_; }

 private:
  uint32_t sink_pages_ = kDefaultSinkPages;
  uint32_t recent_pages_ = kDefaultRecentPages;
  float decay_ = kDefaultDecay;
  uint64_t step_ = 0ULL;
  std::vector<LogicalPageEntry> entries_;
};

// ============================================================================
// KvPageCompactor — Heavy-Hitter Eviction + Defragmenting Compactor
// ============================================================================
class KvPageCompactor {
 public:
  explicit KvPageCompactor(const CompactorConfig& cfg = {})
      : cfg_(cfg),
        pool_(cfg.max_pages),
        tracker_(cfg.sink_pages, cfg.recent_pages, cfg.decay) {
    cfg_.decay = tracker_.decay();
    if (cfg_.page_bytes == 0U) {
      cfg_.page_bytes = kv::global_bytes_per_page_all_layers(cfg_.global_dtype);
    }
  }

  // Allocates a new physical page and appends it at the end of the logical table.
  // Returns kInvalidPage if the pool is exhausted (caller should compact first).
  [[nodiscard]] PageId append_page(float initial_score = 0.0f) {
    page_table_.reserve(page_table_.size() + 1U);
    const PageId phys = pool_.allocate();
    if (phys == kInvalidPage) {
      return kInvalidPage;
    }
    const uint32_t logical_idx = static_cast<uint32_t>(page_table_.size());
    try {
      tracker_.register_page(logical_idx, phys, initial_score);
      page_table_.push_back(phys);
    } catch (...) {
      pool_.free(phys);
      throw;
    }
    return phys;
  }

  bool attach_external_pin(uint32_t logical_page_idx) noexcept {
    return tracker_.pin_external(logical_page_idx);
  }

  bool release_external_pin(uint32_t logical_page_idx) noexcept {
    return tracker_.unpin_external(logical_page_idx);
  }

  void step_decay() noexcept { tracker_.step_decay(); }

  void record_attention_mass(uint32_t logical_page_idx, float mass) noexcept {
    tracker_.record_attention_mass(logical_page_idx, mass);
  }

  void record_attention_batch(std::span<const float> page_masses,
                              bool apply_decay = true) noexcept {
    tracker_.record_attention_batch(page_masses, apply_decay);
  }

  // Evicts lowest heavy-hitter-score unpinned middle pages until
  // pool_.free_pages() >= target_free_pages (or no evictable pages remain).
  [[nodiscard]] EvictionResult evict_cold_pages(uint32_t target_free_pages) {
    EvictionResult res{};
    if (pool_.free_pages() >= target_free_pages) {
      res.free_pages_after = pool_.free_pages();
      res.target_met = true;
      return res;
    }

    const uint32_t logical_len = static_cast<uint32_t>(page_table_.size());
    // Wave s11p38: reuse hoisted scratch buffers across eviction & compaction passes.
    auto& candidates = evict_candidates_scratch_;
    candidates.clear();
    if (candidates.capacity() < logical_len) candidates.reserve(logical_len);
    for (uint32_t lidx = 0U; lidx < logical_len; ++lidx) {
      const PageId pid = page_table_[lidx];
      if (pid == kInvalidPage) continue;
      if (tracker_.is_pinned(lidx, logical_len)) continue;
      candidates.push_back(lidx);
    }

    const uint32_t needed = target_free_pages - pool_.free_pages();
    const uint32_t to_evict =
        static_cast<uint32_t>(std::min<size_t>(needed, candidates.size()));
    // Wave s11p34: O(N log K) partial_sort instead of full O(N log N) sort for cold page eviction.
    std::partial_sort(candidates.begin(),
                      candidates.begin() + static_cast<std::ptrdiff_t>(to_evict),
                      candidates.end(),
                      [this](uint32_t a, uint32_t b) noexcept {
      const auto* ea = tracker_.entry(a);
      const auto* eb = tracker_.entry(b);
      if (!ea || !eb) return a < b;
      if (ea->heavy_hitter_score != eb->heavy_hitter_score) {
        return ea->heavy_hitter_score < eb->heavy_hitter_score;
      }
      if (ea->last_access_step != eb->last_access_step) {
        return ea->last_access_step < eb->last_access_step;
      }
      return a < b;
    });
    res.evicted_phys_ids.reserve(to_evict);
    res.evicted_logical_indices.reserve(to_evict);

    for (uint32_t i = 0U; i < to_evict; ++i) {
      const uint32_t lidx = candidates[i];
      const PageId pid = page_table_[lidx];
      if (pool_.free(pid)) {
        page_table_[lidx] = kInvalidPage;
        tracker_.mark_evicted(lidx);
        res.evicted_phys_ids.push_back(pid);
        res.evicted_logical_indices.push_back(lidx);
        ++res.evicted_count;
      }
    }

    res.free_pages_after = pool_.free_pages();
    res.target_met = (res.free_pages_after >= target_free_pages);
    assert(pool_.check_invariant());
    return res;
  }

  // Compacts all live physical pages into the contiguous prefix
  // [0, live_pages - 1] with zero holes and minimal copies.
  // Every emitted PageMoveOp moves src_phys -> free dst_phys, so sequential
  // device DMA / memcpy execution never clobbers a live page.
  [[nodiscard]] DefragResult defragment_page_table() {
    DefragResult res{};
    res.live_pages = pool_.used_pages();
    res.fragmentation_before = pool_.fragmentation_ratio();
    if (res.live_pages == 0U || pool_.max_pages() == 0U) {
      res.fragmentation_after = 0.0f;
      return res;
    }

    // Build reverse lookup: physical page -> logical page index (reused member scratch).
    auto& phys_to_logical = phys_to_logical_scratch_;
    phys_to_logical.assign(pool_.max_pages(), kInvalidLogical);
    const uint32_t logical_len = static_cast<uint32_t>(page_table_.size());
    for (uint32_t lidx = 0U; lidx < logical_len; ++lidx) {
      const PageId pid = page_table_[lidx];
      if (pid != kInvalidPage && pid < pool_.max_pages()) {
        phys_to_logical[pid] = lidx;
      }
    }

    // Two-pointer in-place physical compaction:
    //   dst scans upward from 0 looking for holes inside [0, live_pages).
    //   src scans downward from max_pages-1 looking for live pages >= live_pages.
    uint32_t dst = 0U;
    uint32_t src = pool_.max_pages();
    while (dst < res.live_pages) {
      while (dst < res.live_pages && pool_.is_allocated(dst)) {
        ++dst;
      }
      if (dst >= res.live_pages) break;

      while (src > res.live_pages && !pool_.is_allocated(src - 1U)) {
        --src;
      }
      if (src <= res.live_pages) break;
      const PageId src_phys = src - 1U;
      --src;

      const uint32_t lidx = phys_to_logical[src_phys];
      const bool ok = pool_.relocate(src_phys, dst);
      if (!ok || lidx == kInvalidLogical) {
        assert(false && "KvPageCompactor::defragment_page_table internal state mismatch");
        break;
      }

      page_table_[lidx] = dst;
      tracker_.update_physical(lidx, dst);
      phys_to_logical[dst] = lidx;
      phys_to_logical[src_phys] = kInvalidLogical;

      res.moves.push_back(PageMoveOp{
          .src_phys = src_phys,
          .dst_phys = dst,
          .logical_page_idx = lidx,
          .bytes = cfg_.page_bytes,
      });
      ++dst;
    }

    res.moves_count = static_cast<uint32_t>(res.moves.size());
    res.fragmentation_after = pool_.fragmentation_ratio();
    assert(pool_.check_invariant());
    return res;
  }

  [[nodiscard]] const CompactorConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const KvPagePool& pool() const noexcept { return pool_; }
  [[nodiscard]] const HeavyHitterPageTracker& tracker() const noexcept { return tracker_; }
  [[nodiscard]] const std::vector<PageId>& page_table() const noexcept { return page_table_; }

  [[nodiscard]] PageId physical_page(uint32_t logical_page_idx) const noexcept {
    if (logical_page_idx >= page_table_.size()) return kInvalidPage;
    return page_table_[logical_page_idx];
  }

  [[nodiscard]] uint32_t logical_len() const noexcept {
    return static_cast<uint32_t>(page_table_.size());
  }

  [[nodiscard]] uint32_t live_pages() const noexcept { return pool_.used_pages(); }

  [[nodiscard]] static constexpr size_t tokens_for_pages(uint32_t pages) noexcept {
    return static_cast<size_t>(pages) * static_cast<size_t>(kPageTokens);
  }

 private:
  static constexpr uint32_t kInvalidLogical = std::numeric_limits<uint32_t>::max();

  CompactorConfig cfg_{};
  KvPagePool pool_;
  HeavyHitterPageTracker tracker_;
  std::vector<PageId> page_table_;
  std::vector<uint32_t> evict_candidates_scratch_;
  std::vector<uint32_t> phys_to_logical_scratch_;
};

}  // namespace strata::glimmer::kv_compact
