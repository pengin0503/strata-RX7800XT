#pragma once
// ============================================================================
// Wave 11 Track 8 (gfx1101 / RDNA3, Wave32, 60 CUs, ROCm 10.2)
// Ported from:
//   - jaedync/crucible-strix-halo commit a886cc292eb5741689b0e55be9b0566000e7806f
//     (generation-tracked QSA slot page upload skip & fixed-LDS block
//      selection merge past 196K tokens with SCR = 0 B)
//   - freriadoc/Avalon commit b91182719082ca50cd39a6aa3dd22e0620b79619
//     (posix_fadvise(POSIX_FADV_DONTNEED) chunked page-cache drop during
//      state replay to keep SWAP=(0,0) on Linux)
//
// Environment gate (default-ON):
//   STRATA_GLIMMER_W11_QSA_GEN_SKIP_FADVISE=1 (default) -> enabled
//   STRATA_GLIMMER_W11_QSA_GEN_SKIP_FADVISE=0           -> disabled
// ============================================================================

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::glimmer::w11_qsa_gen_skip_fadvise {

inline constexpr const char* kEnvQsaGenSkipFadvise =
    "STRATA_GLIMMER_W11_QSA_GEN_SKIP_FADVISE";

// Bitmap LDS token limit past which fixed-size LDS bucket merging is required.
inline constexpr uint32_t kBitmapLdsTokenLimit = 196608U;  // 192 Ki tokens (>196K)
inline constexpr uint32_t kDefaultBlockTokens = 64U;
inline constexpr uint32_t kDefaultLdsBucketWords = 64U;    // 256 B fixed LDS bucket
inline constexpr uint64_t kZeroScratchBytes = 0ULL;        // SCR = 0 B invariant
inline constexpr uint64_t kInvalidGen = 0ULL;
inline constexpr uint64_t kDefaultReplayChunkBytes = 4ULL * 1024ULL * 1024ULL;

// Default-ON kill-switch: returns true unless env == "0".
[[nodiscard]] inline bool env_w11_qsa_gen_skip_fadvise_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* val = std::getenv(kEnvQsaGenSkipFadvise);
    if (val == nullptr || val[0] == '\0') {
      return true;
    }
    return !(val[0] == '0' && val[1] == '\0');
  }();
  return enabled;
}

// Bit-field extract helper for fixed-LDS bucket decoding.
// Uses RDNA3 v_bfe_u32 on gfx1101 HIP device compilation and exact C++20 fallback on host.
[[nodiscard]] inline uint32_t bfe_u32_bucket(
    uint32_t word, uint32_t offset, uint32_t width) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t out = 0U;
  asm volatile("v_bfe_u32 %0, %1, %2, %3"
               : "=v"(out)
               : "v"(word), "v"(offset), "v"(width));
  return out;
#else
  if (offset >= 32U || width == 0U) {
    return 0U;
  }
  const uint32_t eff_width = (width >= 32U) ? 32U : width;
  const uint32_t shifted = word >> offset;
  if (eff_width == 32U) {
    return shifted;
  }
  return shifted & ((1U << eff_width) - 1U);
#endif
}

// ============================================================================
// (1) Generation-Tracked QSA Slot Page Upload Skip (QsaPageGenTracker)
// ============================================================================

enum class PageMutationKind : uint8_t {
  kNone = 0,
  kGrowth = 1,
  kDedup = 2,
  kCow = 3,
  kRelocation = 4,
  kUploadFailure = 5,
};

[[nodiscard]] constexpr std::string_view to_string(PageMutationKind kind) noexcept {
  switch (kind) {
    case PageMutationKind::kNone:          return "kNone";
    case PageMutationKind::kGrowth:        return "kGrowth";
    case PageMutationKind::kDedup:         return "kDedup";
    case PageMutationKind::kCow:           return "kCow";
    case PageMutationKind::kRelocation:    return "kRelocation";
    case PageMutationKind::kUploadFailure: return "kUploadFailure";
  }
  return "unknown";
}

struct QsaSlotGenState {
  uint64_t slot_gen = 1ULL;          // Monotonic mapping generation (starts dirty vs 0)
  uint64_t uploaded_gen = kInvalidGen;
  uint64_t phys_page = 0ULL;
  uint32_t page_count = 0U;
  PageMutationKind last_mutation = PageMutationKind::kNone;
};

struct QsaPageGenStats {
  uint64_t total_upload_requests = 0ULL;
  uint64_t uploads_skipped = 0ULL;
  uint64_t uploads_performed = 0ULL;
  uint64_t upload_failures = 0ULL;
  uint64_t invalidations = 0ULL;
  uint64_t growth_events = 0ULL;
  uint64_t dedup_events = 0ULL;
  uint64_t cow_events = 0ULL;
  uint64_t relocation_events = 0ULL;

  [[nodiscard]] double skip_hit_rate() const noexcept {
    if (total_upload_requests == 0ULL) {
      return 0.0;
    }
    return static_cast<double>(uploads_skipped) /
           static_cast<double>(total_upload_requests);
  }
};

class QsaPageGenTracker {
 public:
  explicit QsaPageGenTracker(size_t num_slots = 0U) : slots_(num_slots) {}

  void resize_slots(size_t num_slots) {
    slots_.resize(num_slots);
  }

  [[nodiscard]] size_t num_slots() const noexcept { return slots_.size(); }

  [[nodiscard]] const QsaSlotGenState& slot(size_t slot_idx) const {
    return slots_.at(slot_idx);
  }

  [[nodiscard]] const QsaPageGenStats& stats() const noexcept { return stats_; }

  void reset_stats() noexcept { stats_ = QsaPageGenStats{}; }

  // Advances generation on slot growth (always marks dirty when pages expand).
  void on_growth(size_t slot_idx, uint32_t new_page_count) {
    auto& s = ensure_slot(slot_idx);
    if (new_page_count != s.page_count) {
      s.page_count = new_page_count;
      bump_gen(s, PageMutationKind::kGrowth);
      ++stats_.growth_events;
    }
  }

  // Advances generation when physical mapping is deduplicated to a canonical page.
  void on_dedup(size_t slot_idx, uint64_t canonical_phys_page) {
    auto& s = ensure_slot(slot_idx);
    if (canonical_phys_page != s.phys_page) {
      s.phys_page = canonical_phys_page;
      bump_gen(s, PageMutationKind::kDedup);
      ++stats_.dedup_events;
    }
  }

  // Advances generation on Copy-on-Write split.
  void on_cow(size_t slot_idx, uint64_t new_phys_page) {
    auto& s = ensure_slot(slot_idx);
    s.phys_page = new_phys_page;
    bump_gen(s, PageMutationKind::kCow);
    ++stats_.cow_events;
  }

  // Advances generation when a page mapping is relocated.
  void on_relocation(size_t slot_idx, uint64_t new_phys_page) {
    auto& s = ensure_slot(slot_idx);
    s.phys_page = new_phys_page;
    bump_gen(s, PageMutationKind::kRelocation);
    ++stats_.relocation_events;
  }

  // Explicitly invalidates uploaded generation so next request forces upload.
  void invalidate(size_t slot_idx, PageMutationKind reason = PageMutationKind::kUploadFailure) {
    auto& s = ensure_slot(slot_idx);
    s.uploaded_gen = kInvalidGen;
    s.last_mutation = reason;
    ++stats_.invalidations;
  }

  [[nodiscard]] bool needs_upload(
      size_t slot_idx,
      bool enabled = env_w11_qsa_gen_skip_fadvise_enabled()) const noexcept {
    if (!enabled) {
      return true;
    }
    if (slot_idx >= slots_.size()) {
      return true;
    }
    const auto& s = slots_[slot_idx];
    return s.uploaded_gen == kInvalidGen || s.slot_gen != s.uploaded_gen;
  }

  // Attempts host->GPU page-table upload for `slot_idx`.
  // Skips calling `upload_fn` when enabled and `slot_gen == uploaded_gen`.
  // Invalidates `uploaded_gen` if `upload_fn` returns false.
  template <typename UploadFn>
  [[nodiscard]] bool try_upload(
      size_t slot_idx,
      UploadFn&& upload_fn,
      bool enabled = env_w11_qsa_gen_skip_fadvise_enabled()) {
    auto& s = ensure_slot(slot_idx);
    ++stats_.total_upload_requests;

    if (enabled && s.uploaded_gen != kInvalidGen && s.slot_gen == s.uploaded_gen) {
      ++stats_.uploads_skipped;
      return true;
    }

    const bool ok = static_cast<bool>(std::forward<UploadFn>(upload_fn)(slot_idx, s.slot_gen));
    if (ok) {
      s.uploaded_gen = s.slot_gen;
      ++stats_.uploads_performed;
      return true;
    }

    s.uploaded_gen = kInvalidGen;
    s.last_mutation = PageMutationKind::kUploadFailure;
    ++stats_.upload_failures;
    ++stats_.invalidations;
    return false;
  }

 private:
  QsaSlotGenState& ensure_slot(size_t slot_idx) {
    if (slot_idx >= slots_.size()) {
      slots_.resize(slot_idx + 1U);
    }
    return slots_[slot_idx];
  }

  static void bump_gen(QsaSlotGenState& s, PageMutationKind kind) noexcept {
    ++s.slot_gen;
    if (s.slot_gen == kInvalidGen) {
      s.slot_gen = 1ULL;
    }
    s.last_mutation = kind;
  }

  std::vector<QsaSlotGenState> slots_;
  QsaPageGenStats stats_{};
};

// ============================================================================
// (2) Fixed-LDS QSA Block Selection Merger (> 196K tokens, SCR = 0 B)
// ============================================================================

struct QsaBlockMergeConfig {
  uint32_t num_tokens = 0U;
  uint32_t block_tokens = kDefaultBlockTokens;
  uint32_t num_rows = 1U;
  uint32_t output_stride = 0U;  // 0 -> auto (num_blocks)
  bool enabled = true;
};

struct QsaBlockMergeStats {
  uint32_t num_blocks = 0U;
  uint32_t num_buckets = 0U;
  uint32_t tail_blocks = 0U;
  uint32_t total_selected = 0U;
  uint32_t max_row_selected = 0U;
  uint32_t effective_stride = 0U;
  bool exceeded_bitmap_lds_limit = false;
  uint64_t lds_bucket_bytes = 0ULL;
  uint64_t scratch_bytes = kZeroScratchBytes;
};

template <uint32_t BucketWords = kDefaultLdsBucketWords>
class FixedLdsQsaBlockMerger {
 public:
  static_assert(BucketWords > 0U, "BucketWords must be positive");
  static constexpr uint32_t kBucketWords = BucketWords;
  static constexpr uint32_t kBucketBlocks = BucketWords * 32U;
  static constexpr uint64_t kLdsBucketBytes =
      static_cast<uint64_t>(BucketWords) * sizeof(uint32_t);
  static constexpr uint64_t kScratchBytes = kZeroScratchBytes;

  [[nodiscard]] static constexpr uint32_t compute_num_blocks(
      uint32_t num_tokens, uint32_t block_tokens) noexcept {
    if (num_tokens == 0U || block_tokens == 0U) {
      return 0U;
    }
    return (num_tokens + block_tokens - 1U) / block_tokens;
  }

  [[nodiscard]] static constexpr uint32_t compute_num_buckets(
      uint32_t num_blocks) noexcept {
    if (num_blocks == 0U) {
      return 0U;
    }
    return (num_blocks + kBucketBlocks - 1U) / kBucketBlocks;
  }

  // Merges multiple source block-selection lists into a deduplicated, sorted
  // block-index row using only a fixed-size LDS bucket (SCR = 0 B).
  // Preserves mask bucket boundaries, tail blocks, and caller-provided stride.
  [[nodiscard]] static QsaBlockMergeStats merge_rows(
      const QsaBlockMergeConfig& cfg,
      const std::vector<std::vector<std::vector<uint32_t>>>& row_sources,
      std::vector<uint32_t>& out_indices,
      std::vector<uint32_t>& out_counts,
      std::vector<uint32_t>* out_bucket_counts = nullptr) {
    QsaBlockMergeStats stats{};
    const uint32_t num_blocks = compute_num_blocks(cfg.num_tokens, cfg.block_tokens);
    const uint32_t num_buckets = compute_num_buckets(num_blocks);
    const uint32_t tail_rem = num_blocks % kBucketBlocks;
    const uint32_t stride = (cfg.output_stride > 0U) ? cfg.output_stride : num_blocks;
    const uint32_t num_rows = static_cast<uint32_t>(row_sources.size());

    stats.num_blocks = num_blocks;
    stats.num_buckets = num_buckets;
    stats.tail_blocks = (tail_rem == 0U && num_blocks > 0U) ? kBucketBlocks : tail_rem;
    stats.effective_stride = stride;
    stats.exceeded_bitmap_lds_limit = (cfg.num_tokens > kBitmapLdsTokenLimit);
    stats.lds_bucket_bytes = kLdsBucketBytes;
    stats.scratch_bytes = kZeroScratchBytes;

    out_indices.assign(static_cast<size_t>(num_rows) * static_cast<size_t>(stride), 0U);
    out_counts.assign(num_rows, 0U);
    if (out_bucket_counts != nullptr) {
      out_bucket_counts->assign(
          static_cast<size_t>(num_rows) * static_cast<size_t>(num_buckets), 0U);
    }

    if (num_blocks == 0U || num_rows == 0U) {
      return stats;
    }

    // Fixed-size LDS bucket (zero heap/global scratch allocation).
    std::array<uint32_t, BucketWords> lds_bucket{};

    for (uint32_t r = 0U; r < num_rows; ++r) {
      uint32_t row_out_count = 0U;
      uint32_t* const row_dst =
          out_indices.data() + static_cast<size_t>(r) * static_cast<size_t>(stride);
      const auto& sources = row_sources[r];

      for (uint32_t b = 0U; b < num_buckets; ++b) {
        const uint32_t bucket_start = b * kBucketBlocks;
        const uint32_t valid_blocks =
            std::min<uint32_t>(kBucketBlocks, num_blocks - bucket_start);
        const uint32_t valid_words = (valid_blocks + 31U) / 32U;

        // Clear only active words in the fixed LDS bucket.
        for (uint32_t w = 0U; w < valid_words; ++w) {
          lds_bucket[w] = 0U;
        }

        // Accumulate all selection sources belonging to this bucket.
        for (const auto& src : sources) {
          for (uint32_t blk : src) {
            if (blk < bucket_start || blk >= bucket_start + valid_blocks) {
              continue;
            }
            const uint32_t local = blk - bucket_start;
            lds_bucket[local >> 5U] |= (1U << (local & 31U));
          }
        }

        // Drain fixed LDS bucket in canonical ascending order using v_bfe_u32 helper.
        uint32_t bucket_selected = 0U;
        for (uint32_t w = 0U; w < valid_words; ++w) {
          const uint32_t word = lds_bucket[w];
          if (word == 0U) {
            continue;
          }
          const uint32_t word_base = bucket_start + (w << 5U);
          const uint32_t word_limit = std::min<uint32_t>(32U, num_blocks - word_base);
          for (uint32_t bit = 0U; bit < word_limit; ++bit) {
            if (bfe_u32_bucket(word, bit, 1U) != 0U) {
              if (row_out_count < stride) {
                row_dst[row_out_count] = word_base + bit;
              }
              ++row_out_count;
              ++bucket_selected;
            }
          }
        }

        if (out_bucket_counts != nullptr) {
          (*out_bucket_counts)[static_cast<size_t>(r) * static_cast<size_t>(num_buckets) + b] =
              bucket_selected;
        }
      }

      out_counts[r] = row_out_count;
      stats.total_selected += row_out_count;
      stats.max_row_selected = std::max(stats.max_row_selected, row_out_count);
    }

    return stats;
  }
};

// ============================================================================
// (3) Chunked Zero-Swap State Replay Reader (posix_fadvise POSIX_FADV_DONTNEED)
// ============================================================================

struct ReplayStats {
  uint64_t total_bytes_read = 0ULL;
  uint64_t chunks_read = 0ULL;
  uint64_t fadvise_calls = 0ULL;
  uint64_t fadvise_bytes = 0ULL;
  uint64_t fadvise_errors = 0ULL;
  uint64_t peak_chunk_bytes = 0ULL;
  bool fadvise_supported = false;
  bool used_fadvise = false;
  bool io_error = false;
};

[[nodiscard]] inline int fadvise_dontneed_chunk(
    int fd, uint64_t offset, uint64_t length) noexcept {
#ifdef __linux__
  if (fd < 0 || length == 0ULL) {
    return 0;
  }
  return ::posix_fadvise(
      fd,
      static_cast<off_t>(offset),
      static_cast<off_t>(length),
      POSIX_FADV_DONTNEED);
#else
  (void)fd;
  (void)offset;
  (void)length;
  return 0;
#endif
}

class ZeroSwapStateReplayReader {
 public:
  explicit ZeroSwapStateReplayReader(uint64_t chunk_bytes = kDefaultReplayChunkBytes) noexcept
      : chunk_bytes_(chunk_bytes > 0ULL ? chunk_bytes : kDefaultReplayChunkBytes) {}

  [[nodiscard]] uint64_t chunk_bytes() const noexcept { return chunk_bytes_; }

  template <typename ChunkCallback>
  [[nodiscard]] ReplayStats replay_fd(
      int fd,
      uint64_t total_bytes,
      ChunkCallback&& on_chunk,
      bool enabled = env_w11_qsa_gen_skip_fadvise_enabled()) const {
    ReplayStats stats{};
#ifdef __linux__
    stats.fadvise_supported = true;
    if (fd < 0) {
      stats.io_error = true;
      return stats;
    }

    const uint64_t buf_cap = std::min(chunk_bytes_, std::max<uint64_t>(1ULL, total_bytes));
    std::vector<uint8_t> buf(static_cast<size_t>(buf_cap));

    uint64_t offset = 0ULL;
    while (offset < total_bytes) {
      const uint64_t want = std::min(chunk_bytes_, total_bytes - offset);
      uint64_t got_total = 0ULL;
      while (got_total < want) {
        const ssize_t n = ::pread(
            fd,
            buf.data() + got_total,
            static_cast<size_t>(want - got_total),
            static_cast<off_t>(offset + got_total));
        if (n < 0) {
          if (errno == EINTR) {
            continue;
          }
          stats.io_error = true;
          return stats;
        }
        if (n == 0) {
          break;
        }
        got_total += static_cast<uint64_t>(n);
      }

      if (got_total == 0ULL) {
        break;
      }

      on_chunk(offset, static_cast<const uint8_t*>(buf.data()), got_total);

      stats.total_bytes_read += got_total;
      ++stats.chunks_read;
      stats.peak_chunk_bytes = std::max(stats.peak_chunk_bytes, got_total);

      if (enabled) {
        const int rc = fadvise_dontneed_chunk(fd, offset, got_total);
        ++stats.fadvise_calls;
        stats.used_fadvise = true;
        if (rc == 0) {
          stats.fadvise_bytes += got_total;
        } else {
          ++stats.fadvise_errors;
        }
      }

      offset += got_total;
    }
#else
    (void)fd;
    (void)total_bytes;
    (void)on_chunk;
    (void)enabled;
    stats.fadvise_supported = false;
#endif
    return stats;
  }

  template <typename ChunkCallback>
  [[nodiscard]] ReplayStats replay_file(
      const std::string& path,
      ChunkCallback&& on_chunk,
      bool enabled = env_w11_qsa_gen_skip_fadvise_enabled()) const {
    ReplayStats stats{};
#ifdef __linux__
    stats.fadvise_supported = true;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      stats.io_error = true;
      return stats;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
      ::close(fd);
      stats.io_error = true;
      return stats;
    }

    const uint64_t file_size = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
    stats = replay_fd(fd, file_size, std::forward<ChunkCallback>(on_chunk), enabled);
    ::close(fd);
#else
    (void)path;
    (void)on_chunk;
    (void)enabled;
    stats.fadvise_supported = false;
#endif
    return stats;
  }

 private:
  uint64_t chunk_bytes_ = kDefaultReplayChunkBytes;
};

}  // namespace strata::glimmer::w11_qsa_gen_skip_fadvise
