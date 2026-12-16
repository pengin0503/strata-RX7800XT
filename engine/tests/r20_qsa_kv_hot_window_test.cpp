#include "strata/kernels/r20_qsa_kv_hot_window.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace strata::kernels::r20;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

std::vector<float> make_synthetic_indexer_scores(std::uint32_t total_pages,
                                                 const std::vector<std::uint32_t>& needle_pages) {
    std::vector<float> scores(total_pages, 0.0F);
    for (std::uint32_t p = 0U; p < total_pages; ++p) {
        // Deterministic low background score
        scores[p] = static_cast<float>((p * 37U + 13U) % 100U) * 0.001F;
    }
    // Needle anchors receive high QSA indexer relevance scores
    for (std::uint32_t np : needle_pages) {
        if (np < total_pages) {
            scores[np] = 10.0F;
        }
    }
    return scores;
}

void test_default_off_invariant() {
    QsaKvHotWindowConfig cfg{};
    check(!cfg.enabled, "Default config must be OFF (opt-in invariant)");
    check(cfg.track_mode == QsaKvTrackMode::kTrackAExact, "Default track mode must be Track A");

    QsaKvHotWindowPlanner planner(cfg);
    const auto plan = planner.plan(32768U);
    check(plan.fallback_to_dense, "Default-OFF must fall back to dense identity plan");
    check(plan.total_pages == 512U, "32K / 64 tok/page = 512 pages");
    check(plan.sink_range.count() == 512U, "Default-OFF covers all 512 pages as identity range");
    check(plan.cold_pages.empty(), "Default-OFF has zero cold indirection pages");

    const auto rep = QsaKvInvariantChecker::verify(plan, cfg);
    check(rep.ok, "Default-OFF dense fallback passes all invariants");
}

void test_long_context_coverage_and_needles(std::uint32_t context_tokens,
                                            const char* label) {
    QsaKvHotWindowConfig cfg{};
    cfg.enabled = true;
    cfg.track_mode = QsaKvTrackMode::kTrackAExact;
    cfg.cold_format = QsaColdKvFormat::kInt8;
    cfg.page_tokens = 64U;
    cfg.sink_pages = 4U;
    cfg.recent_hot_pages = 32U;
    cfg.cold_topk_pages = 64U;
    cfg.num_qsa_layers = 10U;
    cfg.num_kv_heads = 4U;
    cfg.head_dim = 128U;
    cfg.mall_budget_bytes = 48ULL * 1024ULL * 1024ULL;

    const std::uint32_t total_pages = QsaKvHotWindowPlanner::compute_total_pages(
        context_tokens, cfg.page_tokens);

    // 3 Needle anchors placed at 10%, 50%, and 85% depth (Needle 3/3 gate)
    const std::vector<std::uint32_t> needle_tokens = {
        context_tokens / 10U,
        context_tokens / 2U,
        (context_tokens * 85U) / 100U,
    };
    std::vector<std::uint32_t> needle_pages;
    for (std::uint32_t t : needle_tokens) {
        needle_pages.push_back(t / cfg.page_tokens);
    }

    const auto scores = make_synthetic_indexer_scores(total_pages, needle_pages);

    // Build explicit indexer selection containing all 3 needles + extra pages
    // including intentional duplicates and overlap with sink/recent to verify
    // deduplication and zero duplicate reads.
    std::vector<std::uint32_t> explicit_selected = needle_pages;
    explicit_selected.push_back(0U);                 // Overlaps sink
    explicit_selected.push_back(1U);                 // Overlaps sink
    explicit_selected.push_back(total_pages - 1U);   // Overlaps recent
    explicit_selected.push_back(needle_pages[0]);    // Intentional duplicate
    explicit_selected.push_back(needle_pages[1]);    // Intentional duplicate
    // Add 70 distinct cold pages (> cold_topk_pages=64) to verify Track A never drops selected pages
    for (std::uint32_t offset = 10U; offset < 80U; ++offset) {
        if (offset < total_pages - cfg.recent_hot_pages) {
            explicit_selected.push_back(offset);
        }
    }

    QsaKvHotWindowPlanner planner(cfg);
    const auto plan = planner.plan(context_tokens, scores, explicit_selected);
    const auto rep = QsaKvInvariantChecker::verify(plan, cfg, explicit_selected, needle_tokens);

    check(rep.ok, label);
    check(rep.sink_fully_covered, "Sink pages fully covered");
    check(rep.recent_fully_covered, "Recent hot window pages fully covered");
    check(rep.cold_disjoint_from_hot, "Cold pages strictly disjoint from hot window");
    check(rep.zero_duplicate_reads, "Zero duplicate page reads");
    check(rep.duplicate_page_count == 0U, "Duplicate page count == 0");
    check(rep.all_indexer_selected_covered, "Track A drops ZERO indexer-selected pages");
    check(rep.dropped_selected_count == 0U, "Dropped selected count == 0");
    check(rep.all_needle_anchors_covered, "All 3/3 needle anchors preserved");
    check(rep.missing_needle_count == 0U, "Missing needle count == 0");
    check(rep.mall_budget_compliant, "Hot window complies with 48 MiB / 64 MiB MALL budget");
    check(rep.lds_alignment_valid, "LDS header satisfies alignas(16) contract");
    check(plan.hot_tier_bytes_all_layers <= cfg.mall_budget_bytes,
          "Hot tier bytes <= configured MALL budget");
    check(plan.kv_traffic_reduction_ratio > 5.0,
          "Long-context KV traffic reduction ratio > 5x");

    // Also test score-driven top-K selection (without explicit list)
    const auto plan_scored = planner.plan(context_tokens, scores);
    const auto rep_scored = QsaKvInvariantChecker::verify(plan_scored, cfg, {}, needle_tokens);
    check(rep_scored.ok, "Score-driven top-K plan passes all invariants");
    check(rep_scored.all_needle_anchors_covered, "Score-driven top-K preserves 3/3 needles");
    check(plan_scored.cold_pages.size() == cfg.cold_topk_pages,
          "Score-driven cold tier selects exact top-K pages");

    std::cout << "[PASS] " << label
              << " | ctx=" << context_tokens
              << " | total_pages=" << plan_scored.total_pages
              << " | hot_mib=" << (static_cast<double>(plan_scored.hot_tier_bytes_all_layers) /
                                   (1024.0 * 1024.0))
              << " | cold_mib=" << (static_cast<double>(plan_scored.cold_tier_bytes_all_layers) /
                                    (1024.0 * 1024.0))
              << " | dense_mib=" << (static_cast<double>(plan_scored.full_dense_kv_bytes_all_layers) /
                                     (1024.0 * 1024.0))
              << " | reduction=" << plan_scored.kv_traffic_reduction_ratio << "x\n";
}

void test_mall_budget_clamping_and_q4_mode() {
    QsaKvHotWindowConfig cfg{};
    cfg.enabled = true;
    cfg.track_mode = QsaKvTrackMode::kTrackBOptInCompressed;
    cfg.cold_format = QsaColdKvFormat::kQ4;
    cfg.page_tokens = 64U;
    cfg.sink_pages = 8U;
    cfg.recent_hot_pages = 64U;  // Intentionally exceeds 32 MiB budget (72 * 1.25 MiB = 90 MiB)
    cfg.cold_topk_pages = 64U;
    cfg.num_qsa_layers = 10U;
    cfg.num_kv_heads = 4U;
    cfg.head_dim = 128U;
    cfg.mall_budget_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.enforce_strict_mall_budget = true;

    const std::uint32_t ctx = 131072U;
    const std::uint32_t total_pages = QsaKvHotWindowPlanner::compute_total_pages(ctx, cfg.page_tokens);
    const std::vector<std::uint32_t> needle_tokens = {16384U, 65536U, 114688U};
    std::vector<std::uint32_t> needle_pages;
    for (std::uint32_t t : needle_tokens) {
        needle_pages.push_back(t / cfg.page_tokens);
    }
    const auto scores = make_synthetic_indexer_scores(total_pages, needle_pages);

    QsaKvHotWindowPlanner planner(cfg);
    const auto plan = planner.plan(ctx, scores);
    const auto rep = QsaKvInvariantChecker::verify(plan, cfg, {}, needle_tokens);

    check(rep.ok, "MALL-clamped Q4 Track B plan passes all invariants");
    check(plan.hot_tier_bytes_all_layers <= cfg.mall_budget_bytes,
          "Strict MALL clamping keeps hot tier <= 32 MiB");
    check(plan.sink_range.count() == 8U, "Sink pages preserved first under MALL clamping");
    check(plan.recent_range.count() == 17U,
          "Recent pages clamped to max_hot_pages(25) - sink(8) = 17");
    check(plan.kv_traffic_reduction_ratio > 40.0,
          "128K Q4 Track B achieves >40x KV traffic reduction");

    std::cout << "[PASS] MALL clamping + Q4 Track B"
              << " | hot_pages=" << (plan.sink_range.count() + plan.recent_range.count())
              << " | hot_mib=" << (static_cast<double>(plan.hot_tier_bytes_all_layers) /
                                   (1024.0 * 1024.0))
              << " | cold_q4_mib=" << (static_cast<double>(plan.cold_tier_bytes_all_layers) /
                                       (1024.0 * 1024.0))
              << " | reduction=" << plan.kv_traffic_reduction_ratio << "x\n";
}

void test_short_context_and_nan_scores() {
    QsaKvHotWindowConfig cfg{};
    cfg.enabled = true;
    cfg.track_mode = QsaKvTrackMode::kTrackAExact;
    cfg.page_tokens = 64U;
    cfg.sink_pages = 4U;
    cfg.recent_hot_pages = 32U;

    // Context shorter than sink + recent (e.g., 1024 tokens = 16 pages)
    QsaKvHotWindowPlanner planner(cfg);
    const auto short_plan = planner.plan(1024U);
    const std::vector<std::uint32_t> short_needles = {0U, 512U, 1023U};
    const auto short_rep = QsaKvInvariantChecker::verify(short_plan, cfg, {}, short_needles);
    check(short_rep.ok, "Short context (< hot window) passes all invariants");
    check(short_plan.cold_pages.empty(), "Short context needs zero cold pages");
    check(short_plan.merged_unique_pages.size() == 16U, "Short context covers all 16 pages exactly");

    // NaN score resilience at 32K
    std::vector<float> nan_scores(512U, std::numeric_limits<float>::quiet_NaN());
    nan_scores[100U] = 5.0F;
    nan_scores[250U] = 6.0F;
    nan_scores[400U] = 7.0F;
    const auto nan_plan = planner.plan(32768U, nan_scores);
    const std::vector<std::uint32_t> nan_needles = {100U * 64U, 250U * 64U, 400U * 64U};
    const auto nan_rep = QsaKvInvariantChecker::verify(nan_plan, cfg, {}, nan_needles);
    check(nan_rep.ok, "NaN score resilience passes all invariants");
    check(nan_rep.all_needle_anchors_covered, "Valid needle scores win over NaN scores");
}

void test_invariant_checker_catches_missing_needle() {
    QsaKvHotWindowConfig cfg{};
    cfg.enabled = true;
    cfg.track_mode = QsaKvTrackMode::kTrackAExact;
    cfg.page_tokens = 64U;
    cfg.sink_pages = 4U;
    cfg.recent_hot_pages = 32U;
    cfg.cold_topk_pages = 16U;

    const std::uint32_t ctx = 32768U;
    const std::uint32_t total_pages = 512U;
    // Give needle at page 200 a terrible score so score-only top-16 misses it
    std::vector<float> scores(total_pages, 1.0F);
    scores[200U] = -100.0F;

    QsaKvHotWindowPlanner planner(cfg);
    const auto plan = planner.plan(ctx, scores);
    const std::vector<std::uint32_t> required = {200U};
    const std::vector<std::uint32_t> needles = {200U * 64U + 12U};
    const auto rep = QsaKvInvariantChecker::verify(plan, cfg, required, needles);

    check(!rep.ok, "Checker must fail when a required page / needle is dropped");
    check(rep.dropped_selected_count == 1U, "Checker reports exactly 1 dropped selected page");
    check(rep.missing_needle_count == 1U, "Checker reports exactly 1 missing needle anchor");
}

}  // namespace

int main() {
    test_default_off_invariant();
    test_long_context_coverage_and_needles(32768U, "32K context");
    test_long_context_coverage_and_needles(131072U, "128K context");
    test_long_context_coverage_and_needles(524288U, "512K context");
    test_mall_budget_clamping_and_q4_mode();
    test_short_context_and_nan_scores();
    test_invariant_checker_catches_missing_needle();

    if (g_failures == 0) {
        std::cout << "ALL R20 LANE 07 QSA KV HOT-WINDOW TESTS PASSED (0 failures)\n";
        return 0;
    }
    std::cerr << "FAILED TESTS: " << g_failures << "\n";
    return 1;
}
