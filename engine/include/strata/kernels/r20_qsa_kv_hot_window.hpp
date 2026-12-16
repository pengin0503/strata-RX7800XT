#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace strata::kernels::r20 {

// ============================================================================
// RX 7800 XT (gfx1101) Hardware Constants & LDS Alignment Contract
// ============================================================================
inline constexpr std::uint64_t kRx7800XtMallBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kRx7800XtQsaLayerCount = 10U;
inline constexpr double kRx7800XtVramBandwidthGBps = 624.0;
inline constexpr std::size_t kLdsAlignmentBytes = 16U;

// ============================================================================
// Track Mode, Cold Quantization Format & Tier Classification
// ============================================================================
enum class QsaKvTrackMode : std::uint8_t {
    // Track A: Exact mode — zero dropped indexer-selected pages, exact coverage
    // of sink + recent hot window + all indexer-selected cold pages.
    kTrackAExact = 0U,
    // Track B: Opt-in compressed mode — bounded top-K cold pages in INT8/Q4.
    kTrackBOptInCompressed = 1U,
};

enum class QsaColdKvFormat : std::uint8_t {
    kFp16 = 0U,  // 16-bit full precision cold pages
    kInt8 = 1U,  // 8-bit per-group quantized cold pages (with FP16 scales)
    kQ4 = 2U,    // 4-bit per-group quantized cold pages (with FP16 scale+min)
};

enum class QsaKvPageTier : std::uint8_t {
    kNone = 0U,
    kHotSink = 1U,
    kHotRecent = 2U,
    kColdIndexed = 3U,
};

// ============================================================================
// Explicit Default-OFF Configuration Struct (Zero Environment-Variable Reads)
// ============================================================================
struct QsaKvHotWindowConfig {
    // HARD INVARIANT: Default-OFF until physical RX 7800 XT A/B gate passes.
    bool enabled = false;

    QsaKvTrackMode track_mode = QsaKvTrackMode::kTrackAExact;
    QsaColdKvFormat cold_format = QsaColdKvFormat::kInt8;

    // Paging geometry
    std::uint32_t page_tokens = 64U;
    std::uint32_t sink_pages = 4U;         // 256 tokens (exact identity)
    std::uint32_t recent_hot_pages = 32U;  // 2,048 tokens (exact identity)
    std::uint32_t cold_topk_pages = 64U;   // 4,096 cold indexed tokens

    // Model QSA KV geometry (10 QSA layers on Strata target)
    std::uint32_t num_qsa_layers = kRx7800XtQsaLayerCount;
    std::uint32_t num_kv_heads = 4U;
    std::uint32_t head_dim = 128U;
    std::uint32_t hot_elem_bytes = 2U;        // BF16/FP16 hot tier
    std::uint32_t cold_quant_group_size = 32U;

    // MALL residency budget (default 48 MiB of 64 MiB MALL, leaving 16 MiB
    // headroom for active QSA weights & intermediate activations).
    std::uint64_t mall_budget_bytes = 48ULL * 1024ULL * 1024ULL;
    bool enforce_strict_mall_budget = true;
};

// ============================================================================
// 16-Byte Aligned LDS / Kernel Descriptors (alignas(16) Contract)
// ============================================================================
struct alignas(kLdsAlignmentBytes) QsaHotWindowRange {
    std::uint32_t start_page = 0U;  // Inclusive
    std::uint32_t end_page = 0U;    // Exclusive
    std::uint32_t tier_code = 0U;   // QsaKvPageTier
    std::uint32_t flags = 0U;       // Bit 0: identity_zero_indirection

    [[nodiscard]] constexpr std::uint32_t count() const noexcept {
        return (end_page > start_page) ? (end_page - start_page) : 0U;
    }

    [[nodiscard]] constexpr bool contains(std::uint32_t page_id) const noexcept {
        return page_id >= start_page && page_id < end_page;
    }
};
static_assert(alignof(QsaHotWindowRange) == 16U, "QsaHotWindowRange must be 16-byte aligned");
static_assert(sizeof(QsaHotWindowRange) == 16U, "QsaHotWindowRange must be 16 bytes");

struct alignas(kLdsAlignmentBytes) QsaColdPageDescriptor {
    std::uint32_t page_id = 0U;
    float indexer_score = 0.0F;
    std::uint32_t format_code = 0U;  // QsaColdKvFormat
    std::uint32_t flags = 0U;        // Bit 0: explicit_selected
};
static_assert(alignof(QsaColdPageDescriptor) == 16U,
              "QsaColdPageDescriptor must be 16-byte aligned");
static_assert(sizeof(QsaColdPageDescriptor) == 16U,
              "QsaColdPageDescriptor must be 16 bytes");

struct alignas(kLdsAlignmentBytes) QsaLdsPageTileHeader {
    std::uint32_t sink_start_page = 0U;
    std::uint32_t sink_page_count = 0U;
    std::uint32_t recent_start_page = 0U;
    std::uint32_t recent_page_count = 0U;

    std::uint32_t cold_page_count = 0U;
    std::uint32_t page_tokens = 0U;
    std::uint32_t hot_bytes_per_page = 0U;
    std::uint32_t cold_bytes_per_page = 0U;

    std::uint32_t total_unique_pages = 0U;
    std::uint32_t total_context_pages = 0U;
    std::uint32_t track_mode_code = 0U;
    std::uint32_t cold_format_code = 0U;
};
static_assert(alignof(QsaLdsPageTileHeader) == 16U,
              "QsaLdsPageTileHeader must be 16-byte aligned");
static_assert((sizeof(QsaLdsPageTileHeader) % 16U) == 0U,
              "QsaLdsPageTileHeader size must be a multiple of 16 bytes");

// ============================================================================
// 2-Tier KV Page Plan Result
// ============================================================================
struct QsaKvPagePlan {
    std::uint32_t context_tokens = 0U;
    std::uint32_t total_pages = 0U;

    // Tier 1 (MALL-resident, exact identity pages, zero indirection)
    QsaHotWindowRange sink_range{};
    QsaHotWindowRange recent_range{};

    // Tier 2 (Cold indexed INT8/Q4/FP16 pages, ascending page_id, deduplicated)
    std::vector<QsaColdPageDescriptor> cold_pages{};

    // Ascending deduplicated union of Tier 1a + Tier 2 + Tier 1b
    std::vector<std::uint32_t> merged_unique_pages{};

    // 16-byte aligned LDS staging header for HIP kernel launch
    QsaLdsPageTileHeader lds_header{};

    // Memory footprint & bandwidth telemetry
    std::uint64_t hot_tier_bytes_per_layer = 0ULL;
    std::uint64_t hot_tier_bytes_all_layers = 0ULL;
    std::uint64_t cold_tier_bytes_per_layer = 0ULL;
    std::uint64_t cold_tier_bytes_all_layers = 0ULL;
    std::uint64_t full_dense_kv_bytes_all_layers = 0ULL;
    double kv_traffic_reduction_ratio = 1.0;

    bool mall_budget_compliant = true;
    bool fallback_to_dense = false;

    [[nodiscard]] bool contains_page(std::uint32_t page_id) const noexcept {
        if (sink_range.contains(page_id) || recent_range.contains(page_id)) {
            return true;
        }
        const auto it = std::lower_bound(
            cold_pages.begin(), cold_pages.end(), page_id,
            [](const QsaColdPageDescriptor& desc, std::uint32_t target) noexcept {
                return desc.page_id < target;
            });
        return it != cold_pages.end() && it->page_id == page_id;
    }

    [[nodiscard]] QsaKvPageTier classify_page(std::uint32_t page_id) const noexcept {
        if (sink_range.contains(page_id)) {
            return QsaKvPageTier::kHotSink;
        }
        if (recent_range.contains(page_id)) {
            return QsaKvPageTier::kHotRecent;
        }
        const auto it = std::lower_bound(
            cold_pages.begin(), cold_pages.end(), page_id,
            [](const QsaColdPageDescriptor& desc, std::uint32_t target) noexcept {
                return desc.page_id < target;
            });
        if (it != cold_pages.end() && it->page_id == page_id) {
            return QsaKvPageTier::kColdIndexed;
        }
        return QsaKvPageTier::kNone;
    }
};

// ============================================================================
// Exact 2-Tier KV Page Planner
// ============================================================================
class QsaKvHotWindowPlanner {
  public:
    explicit constexpr QsaKvHotWindowPlanner(const QsaKvHotWindowConfig& config) noexcept
        : config_(config) {}

    [[nodiscard]] constexpr const QsaKvHotWindowConfig& config() const noexcept {
        return config_;
    }

    [[nodiscard]] static constexpr std::uint64_t bytes_per_hot_page(
        const QsaKvHotWindowConfig& cfg) noexcept {
        // K + V tensors: 2 * page_tokens * num_kv_heads * head_dim * hot_elem_bytes
        return 2ULL * static_cast<std::uint64_t>(cfg.page_tokens) *
               static_cast<std::uint64_t>(cfg.num_kv_heads) *
               static_cast<std::uint64_t>(cfg.head_dim) *
               static_cast<std::uint64_t>(cfg.hot_elem_bytes);
    }

    [[nodiscard]] static constexpr std::uint64_t bytes_per_cold_page(
        const QsaKvHotWindowConfig& cfg) noexcept {
        const std::uint64_t total_elems =
            2ULL * static_cast<std::uint64_t>(cfg.page_tokens) *
            static_cast<std::uint64_t>(cfg.num_kv_heads) *
            static_cast<std::uint64_t>(cfg.head_dim);
        const std::uint64_t group_sz =
            (cfg.cold_quant_group_size > 0U) ? cfg.cold_quant_group_size : 32ULL;
        const std::uint64_t num_groups = (total_elems + group_sz - 1ULL) / group_sz;

        switch (cfg.cold_format) {
            case QsaColdKvFormat::kFp16:
                return total_elems * 2ULL;
            case QsaColdKvFormat::kInt8:
                // 1 byte per element + 2-byte FP16 scale per quant group
                return total_elems + (num_groups * 2ULL);
            case QsaColdKvFormat::kQ4:
                // 4 bits per element + 4-byte (FP16 scale + FP16 zero/min) per quant group
                return ((total_elems + 1ULL) / 2ULL) + (num_groups * 4ULL);
        }
        return total_elems * 2ULL;
    }

    [[nodiscard]] static constexpr std::uint32_t max_hot_pages_for_mall(
        const QsaKvHotWindowConfig& cfg) noexcept {
        const std::uint64_t per_page_all_layers =
            bytes_per_hot_page(cfg) * static_cast<std::uint64_t>(cfg.num_qsa_layers);
        if (per_page_all_layers == 0ULL) {
            return 0U;
        }
        const std::uint64_t effective_budget =
            std::min(cfg.mall_budget_bytes, kRx7800XtMallBytes);
        return static_cast<std::uint32_t>(effective_budget / per_page_all_layers);
    }

    [[nodiscard]] static constexpr std::uint32_t compute_total_pages(
        std::uint32_t context_tokens, std::uint32_t page_tokens) noexcept {
        if (context_tokens == 0U || page_tokens == 0U) {
            return 0U;
        }
        return (context_tokens + page_tokens - 1U) / page_tokens;
    }

    // Build an exact 2-tier KV page plan.
    // - `page_indexer_scores`: optional per-page QSA indexer scores (length >= total_pages).
    // - `explicit_indexer_selected_pages`: optional exact page IDs selected by QSA indexer.
    [[nodiscard]] QsaKvPagePlan plan(
        std::uint32_t context_tokens,
        std::span<const float> page_indexer_scores = {},
        std::span<const std::uint32_t> explicit_indexer_selected_pages = {}) const {
        QsaKvPagePlan out{};
        out.context_tokens = context_tokens;
        out.total_pages = compute_total_pages(context_tokens, config_.page_tokens);

        const std::uint64_t hot_b_per_page = bytes_per_hot_page(config_);
        const std::uint64_t cold_b_per_page = bytes_per_cold_page(config_);
        const std::uint64_t layers = static_cast<std::uint64_t>(config_.num_qsa_layers);

        out.full_dense_kv_bytes_all_layers =
            static_cast<std::uint64_t>(out.total_pages) * hot_b_per_page * layers;

        if (out.total_pages == 0U) {
            finalize_telemetry_and_header(out, hot_b_per_page, cold_b_per_page);
            return out;
        }

        // Default-OFF path: preserve exact dense identity range with zero indirection.
        if (!config_.enabled) {
            out.sink_range = QsaHotWindowRange{
                0U, out.total_pages, static_cast<std::uint32_t>(QsaKvPageTier::kHotSink), 1U};
            out.recent_range = QsaHotWindowRange{
                out.total_pages, out.total_pages,
                static_cast<std::uint32_t>(QsaKvPageTier::kHotRecent), 1U};
            out.fallback_to_dense = true;
            build_merged_pages(out);
            finalize_telemetry_and_header(out, hot_b_per_page, cold_b_per_page);
            return out;
        }

        // Determine MALL-compliant hot sink + recent window page counts.
        std::uint32_t effective_sink = config_.sink_pages;
        std::uint32_t effective_recent = config_.recent_hot_pages;

        if (config_.enforce_strict_mall_budget) {
            const std::uint32_t mall_cap = max_hot_pages_for_mall(config_);
            if (effective_sink > mall_cap) {
                effective_sink = mall_cap;
                effective_recent = 0U;
            } else if (effective_sink + effective_recent > mall_cap) {
                effective_recent = mall_cap - effective_sink;
            }
        }

        // Tier 1a: Attention Sink [0, sink_end) — exact identity, zero indirection.
        const std::uint32_t sink_end = std::min(effective_sink, out.total_pages);
        out.sink_range = QsaHotWindowRange{
            0U, sink_end, static_cast<std::uint32_t>(QsaKvPageTier::kHotSink), 1U};

        // Tier 1b: Recent Hot Window [recent_start, total_pages) — strictly disjoint from sink.
        const std::uint32_t remaining_after_sink = out.total_pages - sink_end;
        const std::uint32_t clamped_recent = std::min(effective_recent, remaining_after_sink);
        const std::uint32_t recent_start = out.total_pages - clamped_recent;
        out.recent_range = QsaHotWindowRange{
            recent_start, out.total_pages,
            static_cast<std::uint32_t>(QsaKvPageTier::kHotRecent), 1U};

        // Tier 2: Cold Region is strictly [sink_end, recent_start).
        if (sink_end < recent_start) {
            const std::uint32_t cold_region_count = recent_start - sink_end;
            const std::uint32_t cold_fmt_code = static_cast<std::uint32_t>(config_.cold_format);

            auto sanitize_score = [&](std::uint32_t pid) noexcept -> float {
                if (pid < page_indexer_scores.size()) {
                    const float s = page_indexer_scores[pid];
                    return std::isnan(s) ? -std::numeric_limits<float>::infinity() : s;
                }
                return 0.0F;
            };

            if (!explicit_indexer_selected_pages.empty()) {
                // Collect unique in-range cold pages from explicit indexer selection.
                std::vector<std::uint32_t> unique_cold_ids;
                unique_cold_ids.reserve(explicit_indexer_selected_pages.size());
                for (const std::uint32_t pid : explicit_indexer_selected_pages) {
                    if (pid >= sink_end && pid < recent_start) {
                        unique_cold_ids.push_back(pid);
                    }
                }
                std::sort(unique_cold_ids.begin(), unique_cold_ids.end());
                unique_cold_ids.erase(std::unique(unique_cold_ids.begin(), unique_cold_ids.end()),
                                      unique_cold_ids.end());

                if (config_.track_mode == QsaKvTrackMode::kTrackAExact) {
                    // Track A Exact Mode: NEVER drop any indexer-selected cold page.
                    out.cold_pages.reserve(unique_cold_ids.size());
                    for (const std::uint32_t pid : unique_cold_ids) {
                        out.cold_pages.push_back(QsaColdPageDescriptor{
                            pid, sanitize_score(pid), cold_fmt_code, 1U});
                    }
                } else {
                    // Track B Opt-In Mode: keep top-K by indexer score, then sort by page_id.
                    std::vector<QsaColdPageDescriptor> scored;
                    scored.reserve(unique_cold_ids.size());
                    for (const std::uint32_t pid : unique_cold_ids) {
                        scored.push_back(QsaColdPageDescriptor{
                            pid, sanitize_score(pid), cold_fmt_code, 1U});
                    }
                    const std::size_t keep_k =
                        std::min<std::size_t>(scored.size(), config_.cold_topk_pages);
                    if (keep_k < scored.size()) {
                        std::nth_element(
                            scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep_k),
                            scored.end(),
                            [](const QsaColdPageDescriptor& a,
                               const QsaColdPageDescriptor& b) noexcept {
                                if (a.indexer_score != b.indexer_score) {
                                    return a.indexer_score > b.indexer_score;
                                }
                                return a.page_id < b.page_id;
                            });
                        scored.resize(keep_k);
                    }
                    std::sort(scored.begin(), scored.end(),
                              [](const QsaColdPageDescriptor& a,
                                 const QsaColdPageDescriptor& b) noexcept {
                                  return a.page_id < b.page_id;
                              });
                    out.cold_pages = std::move(scored);
                }
            } else if (page_indexer_scores.size() >= recent_start) {
                // Score-driven exact top-K selection over [sink_end, recent_start).
                const std::uint32_t keep_k = std::min(config_.cold_topk_pages, cold_region_count);
                if (keep_k > 0U) {
                    std::vector<QsaColdPageDescriptor> candidates;
                    candidates.reserve(cold_region_count);
                    for (std::uint32_t pid = sink_end; pid < recent_start; ++pid) {
                        candidates.push_back(QsaColdPageDescriptor{
                            pid, sanitize_score(pid), cold_fmt_code, 0U});
                    }
                    if (keep_k < candidates.size()) {
                        std::nth_element(
                            candidates.begin(),
                            candidates.begin() + static_cast<std::ptrdiff_t>(keep_k),
                            candidates.end(),
                            [](const QsaColdPageDescriptor& a,
                               const QsaColdPageDescriptor& b) noexcept {
                                if (a.indexer_score != b.indexer_score) {
                                    return a.indexer_score > b.indexer_score;
                                }
                                return a.page_id < b.page_id;
                            });
                        candidates.resize(keep_k);
                    }
                    std::sort(candidates.begin(), candidates.end(),
                              [](const QsaColdPageDescriptor& a,
                                 const QsaColdPageDescriptor& b) noexcept {
                                  return a.page_id < b.page_id;
                              });
                    out.cold_pages = std::move(candidates);
                }
            } else if (config_.track_mode == QsaKvTrackMode::kTrackAExact) {
                // Track A fallback when no indexer scores are supplied: keep all cold pages.
                out.fallback_to_dense = true;
                out.cold_pages.reserve(cold_region_count);
                for (std::uint32_t pid = sink_end; pid < recent_start; ++pid) {
                    out.cold_pages.push_back(
                        QsaColdPageDescriptor{pid, 0.0F, cold_fmt_code, 0U});
                }
            }
        }

        build_merged_pages(out);
        finalize_telemetry_and_header(out, hot_b_per_page, cold_b_per_page);
        return out;
    }

  private:
    static void build_merged_pages(QsaKvPagePlan& plan) {
        const std::size_t total = static_cast<std::size_t>(plan.sink_range.count()) +
                                  plan.cold_pages.size() +
                                  static_cast<std::size_t>(plan.recent_range.count());
        plan.merged_unique_pages.clear();
        plan.merged_unique_pages.reserve(total);

        for (std::uint32_t p = plan.sink_range.start_page; p < plan.sink_range.end_page; ++p) {
            plan.merged_unique_pages.push_back(p);
        }
        for (const auto& c : plan.cold_pages) {
            plan.merged_unique_pages.push_back(c.page_id);
        }
        for (std::uint32_t p = plan.recent_range.start_page; p < plan.recent_range.end_page; ++p) {
            plan.merged_unique_pages.push_back(p);
        }
    }

    void finalize_telemetry_and_header(QsaKvPagePlan& plan,
                                       std::uint64_t hot_b_per_page,
                                       std::uint64_t cold_b_per_page) const noexcept {
        const std::uint64_t layers = static_cast<std::uint64_t>(config_.num_qsa_layers);
        const std::uint64_t hot_pages =
            static_cast<std::uint64_t>(plan.sink_range.count()) +
            static_cast<std::uint64_t>(plan.recent_range.count());
        const std::uint64_t cold_pages_cnt = static_cast<std::uint64_t>(plan.cold_pages.size());

        plan.hot_tier_bytes_per_layer = hot_pages * hot_b_per_page;
        plan.hot_tier_bytes_all_layers = plan.hot_tier_bytes_per_layer * layers;

        plan.cold_tier_bytes_per_layer = cold_pages_cnt * cold_b_per_page;
        plan.cold_tier_bytes_all_layers = plan.cold_tier_bytes_per_layer * layers;

        const std::uint64_t planned_total_bytes =
            plan.hot_tier_bytes_all_layers + plan.cold_tier_bytes_all_layers;
        if (planned_total_bytes > 0ULL && plan.full_dense_kv_bytes_all_layers > 0ULL) {
            plan.kv_traffic_reduction_ratio =
                static_cast<double>(plan.full_dense_kv_bytes_all_layers) /
                static_cast<double>(planned_total_bytes);
        } else {
            plan.kv_traffic_reduction_ratio = 1.0;
        }

        const std::uint64_t effective_mall_cap =
            std::min(config_.mall_budget_bytes, kRx7800XtMallBytes);
        if (config_.enabled) {
            plan.mall_budget_compliant = (plan.hot_tier_bytes_all_layers <= effective_mall_cap);
        } else {
            // Disabled (dense fallback) does not claim MALL residency.
            plan.mall_budget_compliant = true;
        }

        plan.lds_header = QsaLdsPageTileHeader{
            plan.sink_range.start_page,
            plan.sink_range.count(),
            plan.recent_range.start_page,
            plan.recent_range.count(),
            static_cast<std::uint32_t>(plan.cold_pages.size()),
            config_.page_tokens,
            static_cast<std::uint32_t>(hot_b_per_page),
            static_cast<std::uint32_t>(cold_b_per_page),
            static_cast<std::uint32_t>(plan.merged_unique_pages.size()),
            plan.total_pages,
            static_cast<std::uint32_t>(config_.track_mode),
            static_cast<std::uint32_t>(config_.cold_format),
        };
    }

    QsaKvHotWindowConfig config_;
};

// ============================================================================
// Exact Coverage & Needle-Preservation Invariant Checker
// ============================================================================
struct QsaKvInvariantReport {
    bool ok = false;
    bool sink_fully_covered = false;
    bool recent_fully_covered = false;
    bool cold_disjoint_from_hot = false;
    bool zero_duplicate_reads = false;
    bool all_indexer_selected_covered = false;
    bool all_needle_anchors_covered = false;
    bool mall_budget_compliant = false;
    bool lds_alignment_valid = false;

    std::uint32_t dropped_selected_count = 0U;
    std::uint32_t duplicate_page_count = 0U;
    std::uint32_t missing_needle_count = 0U;
};

class QsaKvInvariantChecker {
  public:
    [[nodiscard]] static QsaKvInvariantReport verify(
        const QsaKvPagePlan& plan,
        const QsaKvHotWindowConfig& cfg,
        std::span<const std::uint32_t> required_indexer_pages = {},
        std::span<const std::uint32_t> needle_token_positions = {}) noexcept {
        QsaKvInvariantReport rep{};

        // 1. LDS 16-byte alignment contract check.
        const auto header_addr = reinterpret_cast<std::uintptr_t>(&plan.lds_header);
        rep.lds_alignment_valid =
            (alignof(QsaLdsPageTileHeader) == kLdsAlignmentBytes) &&
            ((header_addr % kLdsAlignmentBytes) == 0U);

        // 2. Sink & Recent exact identity coverage & non-overlap check.
        rep.sink_fully_covered =
            (plan.sink_range.start_page == 0U) &&
            (plan.sink_range.end_page <= plan.total_pages) &&
            (plan.sink_range.count() == plan.lds_header.sink_page_count);

        rep.recent_fully_covered =
            (plan.recent_range.end_page == plan.total_pages) &&
            (plan.recent_range.start_page >= plan.sink_range.end_page) &&
            (plan.recent_range.count() == plan.lds_header.recent_page_count);

        // 3. Cold pages strictly inside [sink_end, recent_start) and strictly ascending.
        bool cold_ok = (plan.cold_pages.size() == plan.lds_header.cold_page_count);
        for (std::size_t i = 0U; i < plan.cold_pages.size(); ++i) {
            const std::uint32_t pid = plan.cold_pages[i].page_id;
            if (pid < plan.sink_range.end_page || pid >= plan.recent_range.start_page) {
                cold_ok = false;
            }
            if (i > 0U && pid <= plan.cold_pages[i - 1U].page_id) {
                cold_ok = false;
            }
        }
        rep.cold_disjoint_from_hot = cold_ok;

        // 4. Zero duplicate reads across merged_unique_pages (strictly ascending & in-bounds).
        std::uint32_t dup_count = 0U;
        bool merged_bounds_ok =
            (plan.merged_unique_pages.size() ==
             static_cast<std::size_t>(plan.sink_range.count()) + plan.cold_pages.size() +
                 static_cast<std::size_t>(plan.recent_range.count()));
        for (std::size_t i = 0U; i < plan.merged_unique_pages.size(); ++i) {
            const std::uint32_t pid = plan.merged_unique_pages[i];
            if (pid >= plan.total_pages) {
                merged_bounds_ok = false;
            }
            if (i > 0U && pid <= plan.merged_unique_pages[i - 1U]) {
                ++dup_count;
            }
        }
        rep.duplicate_page_count = dup_count;
        rep.zero_duplicate_reads = merged_bounds_ok && (dup_count == 0U);

        // 5. All indexer-selected pages covered (zero dropped pages on Track A exact mode).
        std::uint32_t dropped = 0U;
        for (const std::uint32_t pid : required_indexer_pages) {
            if (pid < plan.total_pages && !plan.contains_page(pid)) {
                ++dropped;
            }
        }
        rep.dropped_selected_count = dropped;
        rep.all_indexer_selected_covered = (dropped == 0U);

        // 6. Needle anchor preservation: every needle token's page must be covered.
        std::uint32_t missing_needles = 0U;
        if (cfg.page_tokens > 0U) {
            for (const std::uint32_t tok_pos : needle_token_positions) {
                if (tok_pos < plan.context_tokens) {
                    const std::uint32_t pid = tok_pos / cfg.page_tokens;
                    if (!plan.contains_page(pid)) {
                        ++missing_needles;
                    }
                }
            }
        }
        rep.missing_needle_count = missing_needles;
        rep.all_needle_anchors_covered = (missing_needles == 0U);

        // 7. MALL budget compliance.
        const std::uint64_t effective_mall_cap =
            std::min(cfg.mall_budget_bytes, kRx7800XtMallBytes);
        if (cfg.enabled) {
            rep.mall_budget_compliant =
                plan.mall_budget_compliant &&
                (plan.hot_tier_bytes_all_layers <= effective_mall_cap) &&
                (plan.hot_tier_bytes_all_layers <= kRx7800XtMallBytes);
        } else {
            rep.mall_budget_compliant = true;
        }

        rep.ok = rep.lds_alignment_valid && rep.sink_fully_covered &&
                 rep.recent_fully_covered && rep.cold_disjoint_from_hot &&
                 rep.zero_duplicate_reads && rep.all_indexer_selected_covered &&
                 rep.all_needle_anchors_covered && rep.mall_budget_compliant;
        return rep;
    }
};

}  // namespace strata::kernels::r20
