// engine/tests/deepseek_nsa_native_sparse_test.cpp
//
// Standalone C++20 unit test for Pack 21 Lane 6 (Track B1: SOTA Import #4):
// DeepSeek NSA (ACL 2025 Best Paper, arXiv:2502.11089) Hardware-Aligned
// 3-Branch Native Sparse Attention Router.

#include "strata/core/deepseek_nsa_native_sparse.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& name) {
    if (cond) {
        ++g_passed;
        std::cout << "[PASS] " << name << "\n";
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << name << "\n";
    }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

bool approx_eq(double a, double b, double eps = 1e-5) {
    return std::fabs(a - b) <= eps;
}

bool is_strictly_sorted_unique(const std::vector<std::size_t>& ids) {
    for (std::size_t i = 1u; i < ids.size(); ++i) {
        if (ids[i] <= ids[i - 1u]) {
            return false;
        }
    }
    return true;
}

bool contains_id(const std::vector<std::size_t>& ids, std::size_t target) {
    return std::binary_search(ids.begin(), ids.end(), target);
}

// ---------------------------------------------------------------------------
// 1. Paper-exact block geometry & RDNA 3 Wave32 alignment
// ---------------------------------------------------------------------------
void test_paper_exact_geometry() {
    DeepSeekNsaConfig cfg{};
    check(cfg.compress_block_len == 32u, "default_l_is_32");
    check(cfg.compress_stride == 16u, "default_d_is_16");
    check(cfg.select_block_len == 64u, "default_l_prime_is_64");
    check(cfg.top_n == 16u, "default_top_n_is_16");
    check(cfg.window == 512u, "default_window_is_512");
    check(cfg.pin_initial == 1u, "default_pin_initial_is_1");
    check(cfg.pin_local == 2u, "default_pin_local_is_2");
    check(cfg.is_valid(), "default_config_is_valid");
    check(cfg.is_rdna3_wave32_aligned(), "default_config_is_rdna3_wave32_aligned");

    DeepSeekNsaRouter router(cfg);

    // At seq_len = 65536 (64K):
    //   N_cmp = floor((65536 - 32) / 16) + 1 = 4095
    //   N_slc = ceil(65536 / 64) = 1024
    //   Window = [65024, 65536)
    constexpr std::size_t kSeq64k = 65536u;
    check(router.num_compressed_blocks(kSeq64k) == 4095u, "geom_64k_num_compressed_blocks_4095");
    check(router.num_selection_blocks(kSeq64k) == 1024u, "geom_64k_num_selection_blocks_1024");

    const auto c0 = router.compressed_block_range(0u, kSeq64k);
    const auto c1 = router.compressed_block_range(1u, kSeq64k);
    const auto c_last = router.compressed_block_range(4094u, kSeq64k);
    check(c0.start_token == 0u && c0.end_token == 32u && c0.length() == 32u,
          "geom_cmp_block_0_is_0_to_32");
    check(c1.start_token == 16u && c1.end_token == 48u && c1.length() == 32u,
          "geom_cmp_block_1_stride_16_is_16_to_48");
    check(c_last.start_token == 65504u && c_last.end_token == 65536u && c_last.length() == 32u,
          "geom_cmp_last_block_reaches_seq_end");

    const auto s0 = router.selection_block_range(0u, kSeq64k);
    const auto s_last = router.selection_block_range(1023u, kSeq64k);
    check(s0.start_token == 0u && s0.end_token == 64u && s0.length() == 64u,
          "geom_slc_block_0_is_0_to_64");
    check(s_last.start_token == 65472u && s_last.end_token == 65536u && s_last.length() == 64u,
          "geom_slc_last_block_is_65472_to_65536");

    const auto [ws, we] = router.sliding_window_range(kSeq64k);
    check(ws == 65024u && we == 65536u && (we - ws) == 512u, "geom_64k_sliding_window_512");
}

// ---------------------------------------------------------------------------
// 2. Overlap projection from compressed scores to selection blocks
// ---------------------------------------------------------------------------
void test_overlap_projection() {
    DeepSeekNsaRouter router{};
    constexpr std::size_t seq_len = 256u;  // 4 selection blocks [0..64), [64..128), [128..192), [192..256)
    const std::size_t n_cmp = router.num_compressed_blocks(seq_len);  // (256-32)/16 + 1 = 15
    check(n_cmp == 15u, "proj_seq256_has_15_cmp_blocks");

    // Put unit mass on compressed block 3: [48, 80) -> straddles sel block 0 [0,64) and sel block 1 [64,128)
    // Overlap with sel 0: [48, 64) = 16 / 32 = 0.5
    // Overlap with sel 1: [64, 80) = 16 / 32 = 0.5
    std::vector<float> cmp_boundary(n_cmp, 0.0f);
    cmp_boundary[3] = 1.0f;
    const auto proj_b = router.project_compressed_scores(seq_len, cmp_boundary);
    check(proj_b.size() == 4u, "proj_boundary_output_size_4");
    check(approx_eq(proj_b[0], 0.5) && approx_eq(proj_b[1], 0.5) &&
              approx_eq(proj_b[2], 0.0) && approx_eq(proj_b[3], 0.0),
          "proj_boundary_block_splits_50_50");

    // Put unit mass on compressed block 4: [64, 96) -> 100% inside sel block 1 [64, 128)
    std::vector<float> cmp_interior(n_cmp, 0.0f);
    cmp_interior[4] = 1.0f;
    const auto proj_i = router.project_compressed_scores(seq_len, cmp_interior);
    check(approx_eq(proj_i[0], 0.0) && approx_eq(proj_i[1], 1.0) &&
              approx_eq(proj_i[2], 0.0) && approx_eq(proj_i[3], 0.0),
          "proj_interior_block_maps_100_percent_to_sel_1");

    // Probability mass conservation across arbitrary normalized compressed attention distribution.
    std::vector<float> cmp_dist(n_cmp, 0.0f);
    double sum_in = 0.0;
    for (std::size_t m = 0u; m < n_cmp; ++m) {
        cmp_dist[m] = static_cast<float>(m + 1u) / 120.0f;  // sum = 15*16/2 / 120 = 1.0
        sum_in += static_cast<double>(cmp_dist[m]);
    }
    const auto proj_dist = router.project_compressed_scores(seq_len, cmp_dist);
    double sum_out = 0.0;
    for (float v : proj_dist) {
        sum_out += static_cast<double>(v);
    }
    check(approx_eq(sum_in, 1.0, 1e-5) && approx_eq(sum_out, sum_in, 1e-5),
          "proj_conserves_total_attention_mass");

    // GQA multi-head aggregation (NSA Eq. 10): head 0 attends to sel 1, head 1 attends to sel 2.
    std::vector<float> h0(n_cmp, 0.0f);
    std::vector<float> h1(n_cmp, 0.0f);
    h0[4] = 0.8f;   // [64, 96) -> sel 1
    h1[8] = 0.6f;   // [128, 160) -> sel 2
    const auto gqa_proj = router.project_compressed_scores_gqa(seq_len, {h0, h1});
    check(gqa_proj.size() == 4u && approx_eq(gqa_proj[1], 0.8) && approx_eq(gqa_proj[2], 0.6),
          "proj_gqa_sums_across_query_heads");
}

// ---------------------------------------------------------------------------
// 3. Initial + local block pinning and top-n selection
// ---------------------------------------------------------------------------
void test_pinning_and_top_n_selection() {
    DeepSeekNsaRouter router{};
    constexpr std::size_t seq_len = 8192u;  // 128 selection blocks, 511 compressed blocks
    const std::size_t n_cmp = router.num_compressed_blocks(seq_len);
    const std::size_t n_slc = router.num_selection_blocks(seq_len);
    check(n_slc == 128u, "pin_seq8192_has_128_sel_blocks");

    // Give zero score to initial block (0) and local blocks (126, 127),
    // and inject 13 distinct hot spikes in the middle.
    std::vector<float> cmp_scores(n_cmp, 0.0f);
    const std::vector<std::size_t> hot_sel_blocks = {
        5u, 12u, 19u, 27u, 33u, 41u, 52u, 64u, 77u, 88u, 95u, 104u, 118u
    };
    for (std::size_t idx = 0u; idx < hot_sel_blocks.size(); ++idx) {
        const std::size_t sel_b = hot_sel_blocks[idx];
        // Compressed block 4 * sel_b lies 100% inside selection block sel_b.
        const std::size_t cmp_b = sel_b * 4u;
        cmp_scores[cmp_b] = 10.0f + static_cast<float>(idx);
    }

    const DeepSeekNsaRoutePlan plan = router.route(seq_len, cmp_scores);
    check(plan.used_sparse_routing, "pin_route_marks_sparse_routing_true");
    check(plan.selected_block_ids.size() == 16u, "pin_selects_exact_top_n_16");
    check(is_strictly_sorted_unique(plan.selected_block_ids), "pin_selected_ids_sorted_unique");

    // Verify 1 initial sink block (0) + 2 local blocks (126, 127) are pinned despite 0 score.
    check(contains_id(plan.selected_block_ids, 0u), "pin_includes_initial_sink_block_0");
    check(contains_id(plan.selected_block_ids, n_slc - 2u), "pin_includes_local_block_n_minus_2");
    check(contains_id(plan.selected_block_ids, n_slc - 1u), "pin_includes_local_block_n_minus_1");
    check(plan.pinned_initial_count == 1u && plan.pinned_local_count == 2u,
          "pin_telemetry_counts_1_initial_2_local");

    // Verify all 13 hot selection blocks were captured in the remaining 13 slots.
    bool all_hot_selected = true;
    for (std::size_t b : hot_sel_blocks) {
        if (!contains_id(plan.selected_block_ids, b)) {
            all_hot_selected = false;
            break;
        }
    }
    check(all_hot_selected, "pin_captures_all_13_highest_projected_blocks");

    // Deterministic tie-breaking: uniform scores select lowest non-pinned IDs (1..13).
    std::vector<float> flat_scores(n_slc, 1.0f);
    const auto tie_sel = router.select_top_blocks(seq_len, flat_scores);
    check(tie_sel.size() == 16u && is_strictly_sorted_unique(tie_sel) &&
              tie_sel[0] == 0u && tie_sel[1] == 1u && tie_sel[13] == 13u &&
              tie_sel[14] == 126u && tie_sel[15] == 127u,
          "pin_deterministic_tie_break_prefers_lower_block_id");
}

// ---------------------------------------------------------------------------
// 4. Token-access reduction & decode memory-bandwidth speedup at 32K/64K/128K
// ---------------------------------------------------------------------------
void test_memory_access_reduction_and_speedup() {
    DeepSeekNsaRouter router{};
    constexpr std::size_t kBytesPerKvToken = 256u;

    const auto m32k = router.estimate_speedup(32768u, kBytesPerKvToken);
    const auto m64k = router.estimate_speedup(65536u, kBytesPerKvToken);
    const auto m128k = router.estimate_speedup(131072u, kBytesPerKvToken);

    // At 64K: 4095 + 1024 + 512 = 5631 sparse KV accesses vs 65536 full -> ~11.638x (> 8x).
    check(m64k.compressed_tokens == 4095u && m64k.selected_tokens == 1024u &&
              m64k.window_tokens == 512u && m64k.total_sparse_tokens == 5631u,
          "speedup_64k_exact_branch_token_counts");
    check(m64k.token_access_reduction > 8.0 && approx_eq(m64k.token_access_reduction, 65536.0 / 5631.0, 1e-4),
          "speedup_64k_gt_8x_matches_paper_11_6x");
    check(approx_eq(m64k.decode_bandwidth_speedup, m64k.token_access_reduction, 1e-6),
          "speedup_64k_decode_bandwidth_matches_token_reduction");

    // Monotonic speedup increase across 32K -> 64K -> 128K.
    check(m32k.token_access_reduction > 8.0, "speedup_32k_gt_8x");
    check(m128k.token_access_reduction > 12.0, "speedup_128k_gt_12x");
    check(m32k.token_access_reduction < m64k.token_access_reduction &&
              m64k.token_access_reduction < m128k.token_access_reduction,
          "speedup_scales_monotonically_32k_64k_128k");

    // Active sparse KV footprint fits comfortably inside RX 7800 XT 64 MiB Infinity Cache (MALL).
    check(m64k.fits_in_rdna3_mall && m128k.fits_in_rdna3_mall,
          "speedup_64k_and_128k_fit_in_64mib_rdna3_mall");
}

// ---------------------------------------------------------------------------
// 5. 3-branch gated fusion accuracy
// ---------------------------------------------------------------------------
void test_three_branch_gated_fusion() {
    const std::vector<float> o_cmp = {1.0f, 2.0f, -3.0f, 4.0f};
    const std::vector<float> o_slc = {5.0f, -1.0f, 2.0f, 0.5f};
    const std::vector<float> o_win = {-2.0f, 3.0f, 1.0f, 6.0f};

    const float g_cmp = 0.25f;
    const float g_slc = 0.50f;
    const float g_win = 0.75f;

    const auto fused = DeepSeekNsaRouter::fuse_three_branch_outputs(
        o_cmp, o_slc, o_win, g_cmp, g_slc, g_win);
    check(fused.size() == 4u, "fusion_vector_size_4");
    bool exact_match = true;
    for (std::size_t i = 0u; i < 4u; ++i) {
        const double expected = static_cast<double>(g_cmp) * o_cmp[i] +
                                static_cast<double>(g_slc) * o_slc[i] +
                                static_cast<double>(g_win) * o_win[i];
        if (!approx_eq(fused[i], expected, 1e-6)) {
            exact_match = false;
        }
    }
    check(exact_match, "fusion_exact_weighted_sum");

    // Raw pointer overload matches vector overload.
    std::vector<float> raw_out(4u, 0.0f);
    const bool ok = DeepSeekNsaRouter::fuse_three_branch_outputs(
        o_cmp.data(), o_slc.data(), o_win.data(), 4u, g_cmp, g_slc, g_win, raw_out.data());
    check(ok && raw_out == fused, "fusion_raw_pointer_overload_matches");

    // Logit-based sigmoid fusion: logits (0, +100, -100) -> gates (0.5, 1.0, 0.0).
    const auto gates = DeepSeekNsaRouter::sigmoid_gates(0.0f, 100.0f, -100.0f);
    check(approx_eq(gates.g_cmp, 0.5) && approx_eq(gates.g_slc, 1.0) && approx_eq(gates.g_win, 0.0),
          "fusion_sigmoid_gates_extreme_logits_stable");
    const auto fused_logits = DeepSeekNsaRouter::fuse_three_branch_outputs_from_logits(
        o_cmp, o_slc, o_win, 0.0f, 100.0f, -100.0f);
    check(approx_eq(fused_logits[0], 0.5 * 1.0 + 1.0 * 5.0) &&
              approx_eq(fused_logits[3], 0.5 * 4.0 + 1.0 * 0.5),
          "fusion_from_logits_accuracy");

    // Gate clamping: out-of-range gates clamped to [0, 1].
    const auto clamped = DeepSeekNsaRouter::fuse_three_branch_outputs(
        {2.0f}, {3.0f}, {4.0f}, -5.0f, 2.5f, 0.5f);
    check(clamped.size() == 1u && approx_eq(clamped[0], 0.0 * 2.0 + 1.0 * 3.0 + 0.5 * 4.0),
          "fusion_clamps_gates_to_unit_interval");
}

// ---------------------------------------------------------------------------
// 6. NaN / Inf / short-sequence / bounds / overflow / invalid-config safety
// ---------------------------------------------------------------------------
void test_safety_and_edge_cases() {
    DeepSeekNsaRouter router{};
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // Short sequences: 0, 1, 15, 31, 32, 64, 512.
    const auto p0 = router.route(0u, {});
    check(p0.num_compressed_blocks == 0u && p0.num_selection_blocks == 0u &&
              p0.selected_block_ids.empty() && approx_eq(p0.metrics.token_access_reduction, 1.0),
          "safety_seq_len_0");

    const auto p1 = router.route(1u, {1.0f});
    check(p1.num_compressed_blocks == 1u && p1.num_selection_blocks == 1u &&
              p1.selected_block_ids == std::vector<std::size_t>{0u} &&
              p1.window_start == 0u && p1.window_end == 1u,
          "safety_seq_len_1_partial_blocks");

    const auto p31 = router.route(31u, {0.75f});
    check(p31.num_compressed_blocks == 1u && p31.num_selection_blocks == 1u &&
              p31.selection_scores.size() == 1u && approx_eq(p31.selection_scores[0], 0.75),
          "safety_seq_len_31_below_l");

    const auto p100 = router.route(100u, {0.2f, 0.3f, 0.5f, 0.1f, 0.4f});
    check(p100.num_selection_blocks == 2u && p100.selected_block_ids.size() == 2u &&
              p100.window_start == 0u && p100.window_end == 100u,
          "safety_seq_len_100_fewer_blocks_than_top_n");

    // NaN / Inf / negative compressed scores never produce NaN or corrupt selection.
    constexpr std::size_t seq_len = 2048u;  // 32 selection blocks
    const std::size_t n_cmp = router.num_compressed_blocks(seq_len);
    std::vector<float> dirty_scores(n_cmp, nan_v);
    dirty_scores[0] = pos_inf;
    dirty_scores[4] = neg_inf;
    dirty_scores[8] = -10.0f;
    dirty_scores[20] = 5.0f;  // [320, 352) -> sel block 5
    const auto p_dirty = router.route(seq_len, dirty_scores);
    bool all_proj_finite = true;
    for (float s : p_dirty.selection_scores) {
        if (!std::isfinite(s)) {
            all_proj_finite = false;
        }
    }
    check(all_proj_finite && p_dirty.selected_block_ids.size() == 16u &&
              is_strictly_sorted_unique(p_dirty.selected_block_ids) &&
              contains_id(p_dirty.selected_block_ids, 0u) &&
              contains_id(p_dirty.selected_block_ids, 5u) &&
              contains_id(p_dirty.selected_block_ids, 30u) &&
              contains_id(p_dirty.selected_block_ids, 31u),
          "safety_nan_inf_negative_scores_sanitized");

    // Fusion NaN / Inf safety (including 0 * NaN and 0 * Inf).
    const auto f_dirty = DeepSeekNsaRouter::fuse_three_branch_outputs(
        {nan_v, pos_inf, 1.0f},
        {2.0f, neg_inf},
        {3.0f, 4.0f, nan_v, 5.0f},
        0.0f, nan_v, 1.0f);
    check(f_dirty.size() == 4u &&
              std::isfinite(f_dirty[0]) && std::isfinite(f_dirty[1]) &&
              std::isfinite(f_dirty[2]) && std::isfinite(f_dirty[3]) &&
              approx_eq(f_dirty[0], 3.0) && approx_eq(f_dirty[1], 4.0) &&
              approx_eq(f_dirty[2], 0.0) && approx_eq(f_dirty[3], 5.0),
          "safety_fusion_nan_inf_and_mismatched_lengths");

    // Null output pointer rejected cleanly when dim > 0; accepted when dim == 0.
    check(!DeepSeekNsaRouter::fuse_three_branch_outputs(nullptr, nullptr, nullptr, 4u, 1.0f, 1.0f, 1.0f, nullptr),
          "safety_fusion_rejects_null_out_when_dim_gt_0");
    check(DeepSeekNsaRouter::fuse_three_branch_outputs(nullptr, nullptr, nullptr, 0u, 1.0f, 1.0f, 1.0f, nullptr),
          "safety_fusion_accepts_dim_0");

    // Invalid zero-field config sanitized without division-by-zero.
    DeepSeekNsaConfig bad_cfg{};
    bad_cfg.compress_block_len = 0u;
    bad_cfg.compress_stride = 0u;
    bad_cfg.select_block_len = 0u;
    bad_cfg.top_n = 0u;
    check(!bad_cfg.is_valid(), "safety_zero_config_detected_invalid");
    DeepSeekNsaRouter safe_router(bad_cfg);
    check(safe_router.config().is_valid(), "safety_router_sanitizes_zero_config");

    // Overflow safety on huge bytes_per_kv_token.
    const auto m_ovf = router.estimate_speedup(65536u, std::numeric_limits<std::size_t>::max());
    check(m_ovf.full_kv_bytes == std::numeric_limits<std::uint64_t>::max() &&
              std::isfinite(m_ovf.decode_bandwidth_speedup),
          "safety_saturating_byte_multiplication_no_overflow");
}

// ---------------------------------------------------------------------------
// 7. Dynamic env toggle STRATA_DEEPSEEK_NSA (never static-cached, default OFF)
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    set_env_var(kEnvDeepSeekNsa, nullptr);
    check(!deepseek_nsa_enabled(), "env_default_off_when_unset");

    set_env_var(kEnvDeepSeekNsa, "1");
    check(deepseek_nsa_enabled(), "env_on_with_1");

    set_env_var(kEnvDeepSeekNsa, "0");
    check(!deepseek_nsa_enabled(), "env_off_with_0_dynamic_flip");

    set_env_var(kEnvDeepSeekNsa, "true");
    check(!deepseek_nsa_enabled(), "env_strict_only_exact_1_enables");

    set_env_var(kEnvDeepSeekNsa, "");
    check(!deepseek_nsa_enabled(), "env_off_with_empty");

    // Verify route_if_enabled flips dynamically between dense fallback and sparse routing.
    DeepSeekNsaRouter router{};
    constexpr std::size_t seq_len = 4096u;  // 64 selection blocks
    const std::vector<float> cmp_scores(router.num_compressed_blocks(seq_len), 0.01f);

    set_env_var(kEnvDeepSeekNsa, "0");
    const auto dense_plan = router.route_if_enabled(seq_len, cmp_scores);
    check(!dense_plan.used_sparse_routing && dense_plan.selected_block_ids.size() == 64u &&
              approx_eq(dense_plan.metrics.token_access_reduction, 1.0),
          "env_route_if_enabled_dense_fallback_when_off");

    set_env_var(kEnvDeepSeekNsa, "1");
    const auto sparse_plan = router.route_if_enabled(seq_len, cmp_scores);
    check(sparse_plan.used_sparse_routing && sparse_plan.selected_block_ids.size() == 16u &&
              sparse_plan.metrics.token_access_reduction > 1.0,
          "env_route_if_enabled_sparse_when_on");

    // Restore unset state cleanly.
    set_env_var(kEnvDeepSeekNsa, nullptr);
    check(!deepseek_nsa_enabled(), "env_restored_off_after_unset");
}

// ---------------------------------------------------------------------------
// 8. Adversarial Regression Checks (Pack 22 Lane 1)
// ---------------------------------------------------------------------------
void test_adversarial_regressions() {
    DeepSeekNsaRouter router{};
    constexpr std::size_t seq_len = 2048u;  // 32 selection blocks
    const std::size_t n_cmp = router.num_compressed_blocks(seq_len);

    // 8a. Overlapping finite compressed scores summing > FLT_MAX must saturate to finite FLT_MAX
    //     (not +Inf, which select_top_blocks would demote to -Inf).
    std::vector<float> huge_cmp(n_cmp, 0.0f);
    // Compressed blocks 20 [320,352) and 21 [336,368) both lie 100% inside selection block 5 [320,384).
    huge_cmp[20] = 3.0e38f;
    huge_cmp[21] = 3.0e38f;
    const auto plan = router.route(seq_len, huge_cmp);
    check(std::isfinite(plan.selection_scores[5]) &&
              plan.selection_scores[5] == std::numeric_limits<float>::max(),
          "reg_proj_saturates_double_to_float_max");
    check(contains_id(plan.selected_block_ids, 5u),
          "reg_huge_score_block_not_demoted_to_neg_inf");

    // 8b. GQA projection also saturates to finite FLT_MAX without +Inf overflow.
    const auto gqa_huge = router.project_compressed_scores_gqa(seq_len, {huge_cmp, huge_cmp});
    check(std::isfinite(gqa_huge[5]) && gqa_huge[5] == std::numeric_limits<float>::max(),
          "reg_gqa_proj_saturates_to_float_max");

    // 8c. 3-branch fusion saturates finite double sums exceeding +/-FLT_MAX to finite +/-FLT_MAX.
    const auto fused_pos = DeepSeekNsaRouter::fuse_three_branch_outputs(
        {2.5e38f}, {2.5e38f}, {0.0f}, 1.0f, 1.0f, 0.0f);
    const auto fused_neg = DeepSeekNsaRouter::fuse_three_branch_outputs(
        {-2.5e38f}, {-2.5e38f}, {0.0f}, 1.0f, 1.0f, 0.0f);
    check(std::isfinite(fused_pos[0]) && fused_pos[0] == std::numeric_limits<float>::max() &&
              std::isfinite(fused_neg[0]) && fused_neg[0] == -std::numeric_limits<float>::max(),
          "reg_fusion_vector_saturates_to_finite_float_max");

    float raw_out[1] = {0.0f};
    const float a_pos[1] = {2.5e38f};
    const float b_pos[1] = {2.5e38f};
    const bool ok_raw = DeepSeekNsaRouter::fuse_three_branch_outputs(
        a_pos, b_pos, nullptr, 1u, 1.0f, 1.0f, 0.0f, raw_out);
    check(ok_raw && std::isfinite(raw_out[0]) && raw_out[0] == std::numeric_limits<float>::max(),
          "reg_fusion_raw_saturates_to_finite_float_max");

    // 8d. estimate_speedup when pin_initial >= top_n must not assume partial tail block is pinned.
    DeepSeekNsaConfig init_only_cfg{};
    init_only_cfg.top_n = 2u;
    init_only_cfg.pin_initial = 2u;
    init_only_cfg.pin_local = 2u;
    DeepSeekNsaRouter init_only_router(init_only_cfg);
    // seq_len = 200 -> 4 selection blocks (64, 64, 64, 8). Only blocks 0 and 1 are pinned (128 tokens).
    const auto m_init = init_only_router.estimate_speedup(200u);
    check(m_init.selected_tokens == 128u,
          "reg_estimate_speedup_no_tail_pin_when_pin_initial_fills_top_n");
}

}  // namespace

int main() {
    test_paper_exact_geometry();
    test_overlap_projection();
    test_pinning_and_top_n_selection();
    test_memory_access_reduction_and_speedup();
    test_three_branch_gated_fusion();
    test_safety_and_edge_cases();
    test_dynamic_env_toggle();
    test_adversarial_regressions();

    std::cout << "\nDeepSeek NSA Native Sparse Attention tests: "
              << g_passed << " passed, " << g_failed << " failed.\n";
    return (g_failed == 0) ? 0 : 1;
}
