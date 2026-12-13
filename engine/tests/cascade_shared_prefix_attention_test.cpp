// engine/tests/cascade_shared_prefix_attention_test.cpp
//
// Pack 24 Lane 3 (SOTA Inference Import — Wave 6-1):
// Standalone C++20 unit test suite for Cascade Shared-Prefix Attention Planner.

#include "strata/core/cascade_shared_prefix_attention.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr)                \
    do {                           \
        if (!(expr)) {             \
            fail(#expr, __LINE__); \
        }                          \
    } while (0)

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

bool approx_eq(float a, float b, float tol = 1e-5f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

std::vector<strata::core::CascadeRequestTokens> make_three_level_batch() {
    using namespace strata::core;
    std::vector<CascadeRequestTokens> batch;
    batch.reserve(8u);

    // L0: 512 shared system tokens [1000..1511]
    // L1 Group A (req 0..3): 1024 shared RAG tokens [10000..11023]
    // L1 Group B (req 4..6):  768 shared codebase tokens [20000..20767]
    // Req 7: diverges immediately after L0 (no L1)
    // L2: unique suffixes of varying lengths (64 + 16*i)
    for (std::uint32_t i = 0u; i < 8u; ++i) {
        CascadeRequestTokens req;
        req.request_id = 100u + i;
        for (std::uint32_t t = 0u; t < 512u; ++t) {
            req.tokens.push_back(1000u + t);
        }
        if (i < 4u) {
            for (std::uint32_t t = 0u; t < 1024u; ++t) {
                req.tokens.push_back(10000u + t);
            }
        } else if (i < 7u) {
            for (std::uint32_t t = 0u; t < 768u; ++t) {
                req.tokens.push_back(20000u + t);
            }
        }
        const std::uint32_t l2_len = 64u + 16u * i;
        for (std::uint32_t t = 0u; t < l2_len; ++t) {
            req.tokens.push_back(500000u + i * 10000u + t);
        }
        batch.push_back(std::move(req));
    }
    return batch;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;

    // Clean baseline guardrails.
    set_env_var(kEnvCascadeKvFp8, nullptr);
    set_env_var(kEnvCascadeHcQ8, nullptr);

    // Default OFF when unset or non-"1".
    set_env_var(kEnvCascadePrefixAttn, nullptr);
    CHECK(!cascade_prefix_attn_enabled());

    set_env_var(kEnvCascadePrefixAttn, "0");
    CHECK(!cascade_prefix_attn_enabled());

    set_env_var(kEnvCascadePrefixAttn, "");
    CHECK(!cascade_prefix_attn_enabled());

    set_env_var(kEnvCascadePrefixAttn, "true");
    CHECK(!cascade_prefix_attn_enabled());

    set_env_var(kEnvCascadePrefixAttn, "2");
    CHECK(!cascade_prefix_attn_enabled());

    const auto batch = make_three_level_batch();
    CascadeModelConfig cfg;

    // Planner respects OFF state.
    {
        const auto plan = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(!plan.env_enabled);
        CHECK(!plan.cascade_active);
        CHECK(plan.status == CascadePlanStatus::DisabledByEnv);
    }

    // Dynamic ON via exact "1".
    set_env_var(kEnvCascadePrefixAttn, "1");
    CHECK(cascade_prefix_attn_enabled());
    {
        const auto plan = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(plan.env_enabled);
        CHECK(plan.cascade_active);
        CHECK(plan.status == CascadePlanStatus::Planned);
    }

    // Toggle back OFF -> ON -> unset to prove ZERO static const caching.
    set_env_var(kEnvCascadePrefixAttn, "0");
    CHECK(!cascade_prefix_attn_enabled());
    {
        const auto plan = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(!plan.env_enabled);
        CHECK(plan.status == CascadePlanStatus::DisabledByEnv);
    }

    set_env_var(kEnvCascadePrefixAttn, "1");
    CHECK(cascade_prefix_attn_enabled());

    set_env_var(kEnvCascadePrefixAttn, nullptr);
    CHECK(!cascade_prefix_attn_enabled());

    ++g_tests_passed;
}

void test_hardware_profiles() {
    using namespace strata::core;

    const auto rx = cascade_hardware_spec(CascadeHardwareTarget::Rx7800Xt);
    CHECK(rx.wave_or_warp_size == 32u);
    CHECK(rx.compute_units == 60u);
    CHECK(rx.primary_compute_units == 60u);
    CHECK(rx.secondary_compute_units == 0u);
    CHECK(rx.raw_cache_bytes == (64ULL << 20));
    CHECK(rx.safe_cache_cap_bytes == (52ULL << 20));
    CHECK(rx.vram_bytes == (16ULL << 30));
    CHECK(rx.safe_vram_budget_bytes == (14848ULL << 20));

    const auto rtx = cascade_hardware_spec(CascadeHardwareTarget::Rtx3060);
    CHECK(rtx.wave_or_warp_size == 32u);
    CHECK(rtx.compute_units == 28u);
    CHECK(rtx.primary_compute_units == 28u);
    CHECK(rtx.secondary_compute_units == 0u);
    CHECK(rtx.raw_cache_bytes == (3ULL << 20));
    CHECK(rtx.safe_cache_cap_bytes == (3ULL << 20));
    CHECK(rtx.vram_bytes == (12ULL << 30));

    const auto dual = cascade_hardware_spec(CascadeHardwareTarget::DualGpu28G);
    CHECK(dual.wave_or_warp_size == 32u);
    CHECK(dual.compute_units == 88u);
    CHECK(dual.primary_compute_units == 60u);
    CHECK(dual.secondary_compute_units == 28u);
    CHECK(dual.safe_cache_cap_bytes == ((52ULL + 3ULL) << 20));
    CHECK(dual.vram_bytes == (28ULL << 30));
    CHECK(dual.safe_vram_budget_bytes == rx.safe_vram_budget_bytes + rtx.safe_vram_budget_bytes);

    ++g_tests_passed;
}

void test_prefix_tree_three_level_decomposition() {
    using namespace strata::core;

    const auto batch = make_three_level_batch();
    const CascadePrefixTree tree = decompose_prefix_tree(batch);

    CHECK(tree.l0_nodes.size() == 1u);
    CHECK(tree.l1_nodes.size() == 2u);
    CHECK(tree.l2_nodes.size() == 8u);
    CHECK(tree.active_levels == 3u);

    // L0 verification.
    const auto& l0 = tree.l0_nodes[0];
    CHECK(l0.level == CascadeLevel::L0System);
    CHECK(l0.parent_node_id == kCascadeNoParentNode);
    CHECK(l0.token_offset == 0u);
    CHECK(l0.token_count == 512u);
    CHECK(l0.request_indices.size() == 8u);
    CHECK(l0.prefix_hash != 0u);

    // L1 verification (Group A = 1024 tokens x 4 reqs, Group B = 768 tokens x 3 reqs).
    bool found_group_a = false;
    bool found_group_b = false;
    for (const auto& l1 : tree.l1_nodes) {
        CHECK(l1.level == CascadeLevel::L1SharedContext);
        CHECK(l1.parent_node_id == l0.node_id);
        CHECK(l1.token_offset == 512u);
        if (l1.token_count == 1024u && l1.request_indices.size() == 4u) {
            found_group_a = true;
        } else if (l1.token_count == 768u && l1.request_indices.size() == 3u) {
            found_group_b = true;
        }
    }
    CHECK(found_group_a);
    CHECK(found_group_b);

    // Exact token conservation for every request.
    CHECK(tree.request_breakdowns.size() == 8u);
    for (std::size_t i = 0u; i < 8u; ++i) {
        const auto& bd = tree.request_breakdowns[i];
        CHECK(bd.request_id == 100u + static_cast<std::uint32_t>(i));
        CHECK(bd.l0_tokens == 512u);
        if (i < 4u) {
            CHECK(bd.l1_tokens == 1024u);
        } else if (i < 7u) {
            CHECK(bd.l1_tokens == 768u);
        } else {
            CHECK(bd.l1_tokens == 0u);
            CHECK(bd.l1_node_id == kCascadeNoParentNode);
        }
        CHECK(bd.l2_tokens == 64u + 16u * static_cast<std::uint32_t>(i));
        CHECK(bd.l0_tokens + bd.l1_tokens + bd.l2_tokens == bd.total_tokens);
        CHECK(bd.total_tokens == batch[i].tokens.size());
    }

    // Unique KV tokens strictly smaller than logical tokens.
    // Unique = 512 (L0) + 1024 (L1A) + 768 (L1B) + sum_{i=0..7}(64 + 16*i) = 2304 + 960 = 3264.
    CHECK(tree.total_unique_kv_tokens == 3264u);
    CHECK(tree.total_logical_tokens > tree.total_unique_kv_tokens);

    ++g_tests_passed;
}

void test_prefix_tree_edge_cases_and_page_alignment() {
    using namespace strata::core;

    // 1. Empty batch.
    {
        const auto tree = decompose_prefix_tree({});
        CHECK(tree.l0_nodes.empty());
        CHECK(tree.l1_nodes.empty());
        CHECK(tree.l2_nodes.empty());
        CHECK(tree.total_logical_tokens == 0u);
        CHECK(tree.active_levels == 0u);
    }

    // 2. Single request -> L2 only.
    {
        std::vector<CascadeRequestTokens> single = {{1u, {10u, 20u, 30u, 40u}}};
        const auto tree = decompose_prefix_tree(single);
        CHECK(tree.l0_nodes.empty());
        CHECK(tree.l1_nodes.empty());
        CHECK(tree.l2_nodes.size() == 1u);
        CHECK(tree.l2_nodes[0].token_count == 4u);
        CHECK(tree.total_unique_kv_tokens == 4u);
        CHECK(tree.active_levels == 1u);
    }

    // 3. Disjoint requests -> FallbackNoSharedPrefix.
    {
        std::vector<CascadeRequestTokens> disjoint = {
            {1u, {1u, 2u, 3u, 4u}},
            {2u, {9u, 8u, 7u, 6u}},
        };
        CascadeModelConfig cfg;
        const auto plan = plan_cascade_shared_prefix_attention(disjoint, cfg, /*bypass_env_gate=*/true);
        CHECK(plan.status == CascadePlanStatus::FallbackNoSharedPrefix);
        CHECK(!plan.cascade_active);
        CHECK(plan.prefix_tree.l0_nodes.empty());
        CHECK(plan.prefix_tree.l1_nodes.empty());
        CHECK(plan.prefix_tree.l2_nodes.size() == 2u);
        CHECK(plan.dispatch.total_workgroups > 0u);
    }

    // 4. Multiple distinct L0 cohorts + page alignment (16 tokens).
    {
        std::vector<CascadeRequestTokens> multi_l0;
        // Cohort 0: 2 requests sharing 37 tokens -> aligned down to 32 tokens with page_align=16.
        for (std::uint32_t i = 0u; i < 2u; ++i) {
            CascadeRequestTokens r;
            r.request_id = i;
            for (std::uint32_t t = 0u; t < 37u; ++t) {
                r.tokens.push_back(100u + t);
            }
            r.tokens.push_back(9000u + i);
            multi_l0.push_back(std::move(r));
        }
        // Cohort 1: 2 requests sharing 48 tokens -> aligned to 48 tokens.
        for (std::uint32_t i = 0u; i < 2u; ++i) {
            CascadeRequestTokens r;
            r.request_id = 10u + i;
            for (std::uint32_t t = 0u; t < 48u; ++t) {
                r.tokens.push_back(500u + t);
            }
            r.tokens.push_back(8000u + i);
            multi_l0.push_back(std::move(r));
        }
        const auto tree = decompose_prefix_tree(multi_l0, /*min_shared_tokens=*/16u, /*page_align_tokens=*/16u);
        CHECK(tree.l0_nodes.size() == 2u);
        for (const auto& l0 : tree.l0_nodes) {
            CHECK((l0.token_count % 16u) == 0u);
        }
        for (std::size_t i = 0u; i < multi_l0.size(); ++i) {
            const auto& bd = tree.request_breakdowns[i];
            CHECK(bd.l0_tokens + bd.l1_tokens + bd.l2_tokens == multi_l0[i].tokens.size());
        }
    }

    // 5. Identical requests -> L2 has 0 tokens, still conserved.
    {
        std::vector<CascadeRequestTokens> identical = {
            {1u, {7u, 8u, 9u, 10u}},
            {2u, {7u, 8u, 9u, 10u}},
        };
        const auto tree = decompose_prefix_tree(identical);
        CHECK(tree.l0_nodes.size() == 1u);
        CHECK(tree.l0_nodes[0].token_count == 4u);
        CHECK(tree.request_breakdowns[0].l2_tokens == 0u);
        CHECK(tree.request_breakdowns[1].l2_tokens == 0u);
        CHECK(tree.total_unique_kv_tokens == 4u);
    }

    ++g_tests_passed;
}

void test_exact_online_lse_merge_equivalence() {
    using namespace strata::core;

    constexpr std::size_t kHeadDim = 64u;
    constexpr std::size_t kL0Len = 32u;
    constexpr std::size_t kL1Len = 48u;
    constexpr std::size_t kL2Len = 24u;
    constexpr std::size_t kTotalLen = kL0Len + kL1Len + kL2Len;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    // Deterministic synthetic Q, K, V.
    std::vector<float> q(kHeadDim);
    for (std::size_t d = 0u; d < kHeadDim; ++d) {
        q[d] = std::sin(0.17f * static_cast<float>(d + 1u));
    }

    std::vector<float> k_all(kTotalLen * kHeadDim);
    std::vector<float> v_all(kTotalLen * kHeadDim);
    for (std::size_t t = 0u; t < kTotalLen; ++t) {
        for (std::size_t d = 0u; d < kHeadDim; ++d) {
            const float phase = 0.09f * static_cast<float>(t + 1u) + 0.13f * static_cast<float>(d + 1u);
            k_all[t * kHeadDim + d] = std::cos(phase) * 1.4f;
            v_all[t * kHeadDim + d] = std::sin(phase * 1.3f) * 2.0f;
        }
    }

    // Reference unsplit attention across all 104 tokens.
    const CascadeLseState ref = compute_partition_attention_lse(q, k_all, v_all, kHeadDim, scale);
    CHECK(ref.valid);
    CHECK(std::isfinite(ref.lse));

    // Slice into L0, L1, L2 partitions.
    auto slice = [&](std::size_t start_tok, std::size_t len_tok, const std::vector<float>& src) {
        return std::vector<float>(
            src.begin() + static_cast<std::ptrdiff_t>(start_tok * kHeadDim),
            src.begin() + static_cast<std::ptrdiff_t>((start_tok + len_tok) * kHeadDim));
    };

    const CascadeLseState s0 = compute_partition_attention_lse(
        q, slice(0u, kL0Len, k_all), slice(0u, kL0Len, v_all), kHeadDim, scale);
    const CascadeLseState s1 = compute_partition_attention_lse(
        q, slice(kL0Len, kL1Len, k_all), slice(kL0Len, kL1Len, v_all), kHeadDim, scale);
    const CascadeLseState s2 = compute_partition_attention_lse(
        q, slice(kL0Len + kL1Len, kL2Len, k_all), slice(kL0Len + kL1Len, kL2Len, v_all), kHeadDim, scale);

    // Forward pairwise merge: ((s0 + s1) + s2).
    const auto m01 = merge_lse_states(s0, s1);
    CHECK(m01.ok);
    const auto m012 = merge_lse_states(m01.state, s2);
    CHECK(m012.ok);
    CHECK(approx_eq(m012.state.lse, ref.lse, 1e-5f));
    for (std::size_t d = 0u; d < kHeadDim; ++d) {
        CHECK(approx_eq(m012.state.out[d], ref.out[d], 1e-5f));
    }

    // Reverse order associativity check: ((s2 + s1) + s0).
    const auto m21 = merge_lse_states(s2, s1);
    CHECK(m21.ok);
    const auto m210 = merge_lse_states(m21.state, s0);
    CHECK(m210.ok);
    CHECK(approx_eq(m210.state.lse, ref.lse, 1e-5f));
    for (std::size_t d = 0u; d < kHeadDim; ++d) {
        CHECK(approx_eq(m210.state.out[d], ref.out[d], 1e-5f));
    }

    // Multi-state merge helper.
    const auto multi = merge_lse_states_multi({s0, s1, s2});
    CHECK(multi.ok);
    CHECK(approx_eq(multi.state.lse, ref.lse, 1e-5f));
    for (std::size_t d = 0u; d < kHeadDim; ++d) {
        CHECK(approx_eq(multi.state.out[d], ref.out[d], 1e-5f));
    }

    // Extreme dynamic range stability (no exp overflow).
    CascadeLseState hi;
    hi.out = {1.5f, -2.5f, 3.0f, 0.25f};
    hi.lse = 500.0f;
    CascadeLseState lo;
    lo.out = {-9.0f, 8.0f, -7.0f, 6.0f};
    lo.lse = -500.0f;
    const auto ext = merge_lse_states(hi, lo);
    CHECK(ext.ok);
    CHECK(approx_eq(ext.state.lse, 500.0f, 1e-5f));
    CHECK(approx_eq(ext.weight_a, 1.0f, 1e-6f));
    CHECK(approx_eq(ext.weight_b, 0.0f, 1e-6f));
    for (std::size_t d = 0u; d < 4u; ++d) {
        CHECK(approx_eq(ext.state.out[d], hi.out[d], 1e-5f));
    }

    ++g_tests_passed;
}

void test_lse_merge_nan_inf_and_empty_guards() {
    using namespace strata::core;

    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();

    CascadeLseState valid_a;
    valid_a.out = {1.0f, 2.0f, 3.0f, 4.0f};
    valid_a.lse = 1.25f;

    const CascadeLseState empty_4 = CascadeLseState::empty(4u);

    // Empty partition identity (-inf LSE).
    {
        const auto r1 = merge_lse_states(empty_4, valid_a);
        CHECK(r1.ok);
        CHECK(!r1.had_nonfinite_input);
        CHECK(approx_eq(r1.weight_a, 0.0f));
        CHECK(approx_eq(r1.weight_b, 1.0f));
        CHECK(approx_eq(r1.state.lse, valid_a.lse));

        const auto r2 = merge_lse_states(valid_a, empty_4);
        CHECK(r2.ok);
        CHECK(approx_eq(r2.weight_a, 1.0f));
        CHECK(approx_eq(r2.weight_b, 0.0f));
        CHECK(approx_eq(r2.state.lse, valid_a.lse));

        const auto r3 = merge_lse_states(empty_4, empty_4);
        CHECK(r3.ok);
        CHECK(std::isinf(r3.state.lse) && r3.state.lse < 0.0f);
    }

    // NaN in LSE rejected.
    {
        CascadeLseState bad = valid_a;
        bad.lse = nan_val;
        const auto r = merge_lse_states(bad, valid_a);
        CHECK(!r.ok);
        CHECK(r.had_nonfinite_input);
        CHECK(!r.state.valid);
    }

    // +Inf in LSE rejected.
    {
        CascadeLseState bad = valid_a;
        bad.lse = pos_inf;
        const auto r = merge_lse_states(valid_a, bad);
        CHECK(!r.ok);
        CHECK(r.had_nonfinite_input);
        CHECK(!r.state.valid);
    }

    // NaN or ±Inf in active output vector rejected.
    {
        CascadeLseState bad = valid_a;
        bad.out[2] = nan_val;
        const auto r = merge_lse_states(bad, valid_a);
        CHECK(!r.ok);
        CHECK(r.had_nonfinite_input);
    }
    {
        CascadeLseState bad = valid_a;
        bad.out[1] = neg_inf;
        const auto r = merge_lse_states(valid_a, bad);
        CHECK(!r.ok);
        CHECK(r.had_nonfinite_input);
    }

    // Dimension mismatch and empty vector rejected.
    {
        CascadeLseState wrong_dim = CascadeLseState::empty(8u);
        const auto r = merge_lse_states(valid_a, wrong_dim);
        CHECK(!r.ok);
        CHECK(r.dimension_mismatch);
    }
    {
        CascadeLseState zero_dim;
        const auto r = merge_lse_states(zero_dim, valid_a);
        CHECK(!r.ok);
        CHECK(r.dimension_mismatch);
    }

    ++g_tests_passed;
}

void test_bandwidth_savings_and_cache_residency() {
    using namespace strata::core;

    // 16 requests: 2048-token L0 + 4096-token L1 (2 cohorts of 8) + 128-token L2.
    std::vector<CascadeRequestTokens> batch;
    batch.reserve(16u);
    for (std::uint32_t i = 0u; i < 16u; ++i) {
        CascadeRequestTokens r;
        r.request_id = i;
        for (std::uint32_t t = 0u; t < 2048u; ++t) {
            r.tokens.push_back(10u + t);
        }
        const std::uint32_t l1_base = (i < 8u) ? 100000u : 200000u;
        for (std::uint32_t t = 0u; t < 4096u; ++t) {
            r.tokens.push_back(l1_base + t);
        }
        for (std::uint32_t t = 0u; t < 128u; ++t) {
            r.tokens.push_back(900000u + i * 1000u + t);
        }
        batch.push_back(std::move(r));
    }

    // RX 7800 XT (52 MiB MALL cap).
    // With num_kv_heads=2, head_dim=128, FP16 -> 2 * 2 * 128 * 2 = 1024 B/token.
    // L0 = 2 MiB, L1 total = 8 MiB -> shared prefix = 10 MiB <= 52 MiB MALL cap!
    CascadeModelConfig cfg_rx;
    cfg_rx.hardware = CascadeHardwareTarget::Rx7800Xt;
    cfg_rx.num_q_heads = 16u;
    cfg_rx.num_kv_heads = 2u;
    cfg_rx.head_dim = 128u;
    cfg_rx.kv_dtype = CascadeKvDtype::Fp16;

    const auto plan_rx = plan_cascade_shared_prefix_attention(batch, cfg_rx, /*bypass_env_gate=*/true);
    CHECK(plan_rx.status == CascadePlanStatus::Planned);
    CHECK(plan_rx.bandwidth.bytes_per_kv_token == 1024u);
    CHECK(plan_rx.bandwidth.l0_fits_fast_cache);
    CHECK(plan_rx.bandwidth.l1_fits_fast_cache);
    CHECK(plan_rx.bandwidth.savings_ratio > 0.70);
    CHECK(plan_rx.bandwidth.effective_bandwidth_multiplier > 3.5);
    CHECK(plan_rx.bandwidth.estimated_cascade_time_us < plan_rx.bandwidth.estimated_naive_time_us);

    // RTX 3060 (3 MiB L2): L0 (2 MiB) fits in L2, but L0+L1 (10 MiB) exceeds 3 MiB L2.
    CascadeModelConfig cfg_rtx = cfg_rx;
    cfg_rtx.hardware = CascadeHardwareTarget::Rtx3060;
    const auto plan_rtx = plan_cascade_shared_prefix_attention(batch, cfg_rtx, /*bypass_env_gate=*/true);
    CHECK(plan_rtx.status == CascadePlanStatus::Planned);
    CHECK(plan_rtx.bandwidth.l0_fits_fast_cache);
    CHECK(!plan_rtx.bandwidth.l1_fits_fast_cache);
    CHECK(plan_rtx.bandwidth.savings_ratio > 0.70);

    ++g_tests_passed;
}

void test_split_kv_dispatch_all_targets() {
    using namespace strata::core;

    const auto batch = make_three_level_batch();

    for (CascadeHardwareTarget target : {CascadeHardwareTarget::Rx7800Xt,
                                         CascadeHardwareTarget::Rtx3060,
                                         CascadeHardwareTarget::DualGpu28G}) {
        CascadeModelConfig cfg;
        cfg.hardware = target;
        cfg.num_q_heads = 16u;
        cfg.num_kv_heads = 2u;
        cfg.head_dim = 128u;

        const auto plan = plan_cascade_shared_prefix_attention(batch, cfg, /*bypass_env_gate=*/true);
        CHECK(plan.status == CascadePlanStatus::Planned);
        CHECK(plan.cascade_active);
        CHECK(plan.dispatch.node_dispatches.size() == 11u);  // 1 L0 + 2 L1 + 8 L2
        CHECK(plan.dispatch.total_workgroups > 0u);
        CHECK(plan.dispatch.requires_lse_merge_pass);
        CHECK(plan.dispatch.lse_merge_workgroups == 8u * 16u);
        CHECK(plan.dispatch.total_primary_gpu_workgroups +
                  plan.dispatch.total_secondary_gpu_workgroups ==
              plan.dispatch.total_workgroups);

        for (const auto& nd : plan.dispatch.node_dispatches) {
            CHECK((nd.block_x % plan.dispatch.hardware.wave_or_warp_size) == 0u);
            CHECK(nd.num_kv_splits >= 1u);
            CHECK(nd.total_workgroups == nd.grid_x * nd.grid_y * nd.grid_z);
            CHECK(nd.shared_mem_bytes <= plan.dispatch.hardware.max_shared_mem_per_block_bytes);
        }

        if (target == CascadeHardwareTarget::DualGpu28G) {
            CHECK(plan.dispatch.total_primary_gpu_workgroups > 0u);
            CHECK(plan.dispatch.total_secondary_gpu_workgroups > 0u);
            CHECK(plan.dispatch.total_primary_gpu_workgroups >
                  plan.dispatch.total_secondary_gpu_workgroups);
        } else {
            CHECK(plan.dispatch.total_secondary_gpu_workgroups == 0u);
        }
    }

    ++g_tests_passed;
}

void test_hard_guardrails_fp8_hcq8_zero_ssd() {
    using namespace strata::core;

    set_env_var(kEnvCascadePrefixAttn, "1");
    set_env_var(kEnvCascadeKvFp8, nullptr);
    set_env_var(kEnvCascadeHcQ8, nullptr);

    const auto batch = make_three_level_batch();

    // 1. Explicit FP8 KV dtype rejection (E4M3 & E5M2).
    {
        CascadeModelConfig cfg;
        cfg.kv_dtype = CascadeKvDtype::Fp8E4M3;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(p.status == CascadePlanStatus::RejectedFp8Kv);
        CHECK(p.kv_fp8_rejected);
        CHECK(!p.cascade_active);
    }
    {
        CascadeModelConfig cfg;
        cfg.kv_dtype = CascadeKvDtype::Fp8E5M2;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(p.status == CascadePlanStatus::RejectedFp8Kv);
        CHECK(p.kv_fp8_rejected);
    }

    // 2. Runtime env STRATA_KV_FP8=1 rejection even with FP16 config.
    {
        set_env_var(kEnvCascadeKvFp8, "1");
        CascadeModelConfig cfg;
        cfg.kv_dtype = CascadeKvDtype::Fp16;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(p.status == CascadePlanStatus::RejectedFp8Kv);
        CHECK(p.kv_fp8_rejected);
        set_env_var(kEnvCascadeKvFp8, nullptr);
    }

    // 3. STRATA_HC_Q8=0 rejection via config & env.
    {
        CascadeModelConfig cfg;
        cfg.hc_q8_enabled = true;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(p.status == CascadePlanStatus::RejectedHcQ8);
        CHECK(p.hc_q8_rejected);
    }
    {
        set_env_var(kEnvCascadeHcQ8, "1");
        CascadeModelConfig cfg;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(p.status == CascadePlanStatus::RejectedHcQ8);
        CHECK(p.hc_q8_rejected);
        set_env_var(kEnvCascadeHcQ8, nullptr);
    }

    // 4. 0-SSD PASS rejection (allow_ssd_spill, ssd_spill_bytes > 0).
    {
        CascadeModelConfig cfg;
        cfg.allow_ssd_spill = true;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(p.status == CascadePlanStatus::RejectedZeroSsdViolation);
        CHECK(!p.zero_ssd_pass);
    }
    {
        CascadeModelConfig cfg;
        cfg.ssd_spill_bytes = 4096u;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg);
        CHECK(p.status == CascadePlanStatus::RejectedZeroSsdViolation);
        CHECK(!p.zero_ssd_pass);
    }

    // Clean up env.
    set_env_var(kEnvCascadePrefixAttn, nullptr);

    ++g_tests_passed;
}

void test_gdn_linear_only_bypass_and_hybrid_model() {
    using namespace strata::core;

    const auto batch = make_three_level_batch();

    // Direct GDN linear layer bypass.
    {
        CascadeModelConfig cfg;
        cfg.layer_kind = CascadeLayerKind::GdnLinearRecurrence;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg, /*bypass_env_gate=*/true);
        CHECK(p.status == CascadePlanStatus::BypassedGdnLinearLayer);
        CHECK(p.gdn_linear_bypassed);
        CHECK(!p.cascade_active);
        CHECK(p.dispatch.node_dispatches.empty());
    }

    // Non-Softmax MLA layer bypass.
    {
        CascadeModelConfig cfg;
        cfg.layer_kind = CascadeLayerKind::MlaAttention;
        const auto p = plan_cascade_shared_prefix_attention(batch, cfg, /*bypass_env_gate=*/true);
        CHECK(p.status == CascadePlanStatus::BypassedUnsupportedLayer);
        CHECK(!p.cascade_active);
    }

    // Hybrid Qwen4-35B-A3B model: 40 layers, 3:1 GDN:QSA (softmax_interval = 4) ->
    // 30 GDN layers bypassed, 10 Softmax attention layers planned.
    {
        CascadeModelConfig base_cfg;
        base_cfg.hardware = CascadeHardwareTarget::Rx7800Xt;
        base_cfg.kv_dtype = CascadeKvDtype::Fp16;
        const auto summary = plan_hybrid_model_cascade_layers(
            /*total_layers=*/40u,
            /*softmax_interval=*/4u,
            batch,
            base_cfg,
            /*bypass_env_gate=*/true);
        CHECK(summary.total_layers == 40u);
        CHECK(summary.gdn_layers_bypassed == 30u);
        CHECK(summary.softmax_layers_planned == 10u);
        CHECK(summary.rejected_layers == 0u);
        CHECK(summary.total_model_bytes_saved > 0u);
        CHECK(summary.per_layer_status.size() == 40u);
        // Layer 0, 1, 2 are GDN; Layer 3 is Softmax/QSA.
        CHECK(summary.per_layer_status[0] == CascadePlanStatus::BypassedGdnLinearLayer);
        CHECK(summary.per_layer_status[3] == CascadePlanStatus::Planned);
    }

    ++g_tests_passed;
}


void test_adversarial_regressions() {
    using namespace strata::core;

    // Regression 1: cascade_bytes_per_kv_token overflow (no float-to-uint64 UB) & FP8 returns 0.
    {
        CascadeModelConfig big_cfg;
        big_cfg.num_q_heads = std::numeric_limits<std::uint32_t>::max();
        big_cfg.num_kv_heads = std::numeric_limits<std::uint32_t>::max();
        big_cfg.head_dim = std::numeric_limits<std::uint32_t>::max();
        big_cfg.kv_dtype = CascadeKvDtype::Fp32;
        CHECK(cascade_bytes_per_kv_token(big_cfg) == 0u);

        const auto batch = make_three_level_batch();
        const auto plan = plan_cascade_shared_prefix_attention(batch, big_cfg, /*bypass_env_gate=*/true);
        CHECK(plan.status == CascadePlanStatus::RejectedInvalidConfig);

        CascadeModelConfig fp8_cfg;
        fp8_cfg.kv_dtype = CascadeKvDtype::Fp8E4M3;
        CHECK(cascade_bytes_per_kv_token(fp8_cfg) == 0u);
    }

    // Regression 2: cascade_detail::ceil_div_u32 overflow safety at UINT32_MAX.
    {
        const std::uint32_t umax = std::numeric_limits<std::uint32_t>::max();
        CHECK(cascade_detail::ceil_div_u32(umax, 2u) == (umax / 2u) + 1u);
        CHECK(cascade_detail::ceil_div_u32(umax, umax) == 1u);
        CHECK(cascade_detail::ceil_div_u32(umax, 1u) == umax);
        CHECK(cascade_detail::ceil_div_u32(0u, 4u) == 0u);
        CHECK(cascade_detail::ceil_div_u32(4u, 0u) == 0u);
    }

    // Regression 3: 0-SSD PASS residency overflow check & huge pinned_host_ram_budget_bytes saturation,
    // plus head_dim=UINT32_MAX / huge heads saturation in bandwidth & dispatch.
    {
        std::vector<CascadeRequestTokens> tiny = {
            {1u, {1u, 2u, 3u, 4u}},
            {2u, {1u, 2u, 3u, 5u}},
        };
        CascadeModelConfig cfg;
        cfg.hardware = CascadeHardwareTarget::Rx7800Xt;
        cfg.num_q_heads = (1u << 24);
        cfg.num_kv_heads = (1u << 24);
        cfg.head_dim = (1u << 20);  // bpt = 4 * 2^44 = 2^46, unique_tokens=5 -> 5 * 2^46 > 16 GiB
        cfg.kv_dtype = CascadeKvDtype::Fp16;
        const auto plan = plan_cascade_shared_prefix_attention(tiny, cfg, /*bypass_env_gate=*/true);
        CHECK(plan.status == CascadePlanStatus::RejectedZeroSsdViolation);
        CHECK(!plan.zero_ssd_pass);

        // pinned_host_ram_budget_bytes = UINT64_MAX must saturate, not wrap to small budget.
        CascadeModelConfig sat_cfg;
        sat_cfg.pinned_host_ram_budget_bytes = std::numeric_limits<std::uint64_t>::max();
        const auto sat_plan = plan_cascade_shared_prefix_attention(tiny, sat_cfg, /*bypass_env_gate=*/true);
        CHECK(sat_plan.status == CascadePlanStatus::Planned);
        CHECK(sat_plan.zero_ssd_pass);

        // estimate_cascade_bandwidth with head_dim = UINT32_MAX must not wrap uint32_t.
        CascadeModelConfig hd_cfg;
        hd_cfg.num_q_heads = 1u;
        hd_cfg.num_kv_heads = 1u;
        hd_cfg.head_dim = std::numeric_limits<std::uint32_t>::max();
        hd_cfg.kv_dtype = CascadeKvDtype::Fp16;
        const auto tree = decompose_prefix_tree(tiny);
        const auto bw = estimate_cascade_bandwidth(tree, hd_cfg);
        CHECK(bw.bytes_per_kv_token == 4ULL * static_cast<std::uint64_t>(hd_cfg.head_dim));
        CHECK(bw.lse_merge_overhead_bytes > 0u);
    }

    // Regression 4: decompose_prefix_tree with huge min_shared_tokens (no uint32_t offset1 + key_len wrap).
    {
        const auto batch = make_three_level_batch();
        const auto tree = decompose_prefix_tree(
            batch, /*min_shared_tokens=*/std::numeric_limits<std::uint32_t>::max(), /*page_align_tokens=*/1u);
        CHECK(tree.l0_nodes.empty());
        CHECK(tree.l1_nodes.empty());
        CHECK(tree.l2_nodes.size() == batch.size());
        CHECK(cascade_detail::hash_token_slice(batch[0].tokens, 999999u, 100u) == 14695981039346656037ULL);
    }

    // Regression 5: Fail-closed runtime env guardrails (non-"1" truthy strings like "true", "2", "e4m3")
    // and STRATA_ALLOW_SSD_KV_SPILL env rejection.
    {
        const auto batch = make_three_level_batch();
        CascadeModelConfig cfg;

        set_env_var(kEnvCascadeKvFp8, "e4m3");
        CHECK(cascade_kv_fp8_env_requested());
        CHECK(plan_cascade_shared_prefix_attention(batch, cfg, true).status ==
              CascadePlanStatus::RejectedFp8Kv);
        set_env_var(kEnvCascadeKvFp8, "0");
        CHECK(!cascade_kv_fp8_env_requested());
        set_env_var(kEnvCascadeKvFp8, nullptr);

        set_env_var(kEnvCascadeHcQ8, "true");
        CHECK(cascade_hc_q8_env_requested());
        CHECK(plan_cascade_shared_prefix_attention(batch, cfg, true).status ==
              CascadePlanStatus::RejectedHcQ8);
        set_env_var(kEnvCascadeHcQ8, "false");
        CHECK(!cascade_hc_q8_env_requested());
        set_env_var(kEnvCascadeHcQ8, nullptr);

        set_env_var(kEnvCascadeAllowSsdSpill, "1");
        CHECK(cascade_ssd_spill_env_requested());
        const auto ssd_p = plan_cascade_shared_prefix_attention(batch, cfg, true);
        CHECK(ssd_p.status == CascadePlanStatus::RejectedZeroSsdViolation);
        CHECK(!ssd_p.zero_ssd_pass);
        set_env_var(kEnvCascadeAllowSsdSpill, nullptr);
    }

    // Regression 6: Fail-closed invalid enum values for hardware, kv_dtype, and layer_kind.
    {
        const auto batch = make_three_level_batch();

        CascadeModelConfig bad_hw;
        bad_hw.hardware = static_cast<CascadeHardwareTarget>(99);
        CHECK(plan_cascade_shared_prefix_attention(batch, bad_hw, true).status ==
              CascadePlanStatus::RejectedInvalidConfig);

        CascadeModelConfig bad_dtype;
        bad_dtype.kv_dtype = static_cast<CascadeKvDtype>(99);
        CHECK(plan_cascade_shared_prefix_attention(batch, bad_dtype, true).status ==
              CascadePlanStatus::RejectedInvalidConfig);

        CascadeModelConfig bad_layer;
        bad_layer.layer_kind = static_cast<CascadeLayerKind>(99);
        CHECK(plan_cascade_shared_prefix_attention(batch, bad_layer, true).status ==
              CascadePlanStatus::RejectedInvalidConfig);
    }

    // Regression 7: compute_partition_attention_lse rejects NaN/Inf in values & query, and float lse overflow.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float flt_max = std::numeric_limits<float>::max();

        // NaN in values rejected.
        const auto r_nan_v = compute_partition_attention_lse(
            {1.0f, 0.0f}, {1.0f, 0.0f}, {qnan, 1.0f}, 2u, 1.0f);
        CHECK(!r_nan_v.valid);

        // NaN in query rejected even when num_tokens == 0.
        const auto r_nan_q = compute_partition_attention_lse(
            {qnan, 0.0f}, {}, {}, 2u, 1.0f);
        CHECK(!r_nan_q.valid);

        // Huge finite Q*K that overflows float lse to +Inf rejected.
        const auto r_ovf_lse = compute_partition_attention_lse(
            {flt_max, 0.0f}, {flt_max, 0.0f}, {1.0f, 1.0f}, 2u, 1.0f);
        CHECK(!r_ovf_lse.valid);
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_hardware_profiles();
    test_prefix_tree_three_level_decomposition();
    test_prefix_tree_edge_cases_and_page_alignment();
    test_exact_online_lse_merge_equivalence();
    test_lse_merge_nan_inf_and_empty_guards();
    test_bandwidth_savings_and_cache_residency();
    test_split_kv_dispatch_all_targets();
    test_hard_guardrails_fp8_hcq8_zero_ssd();
    test_gdn_linear_only_bypass_and_hybrid_model();
    test_adversarial_regressions();

    std::printf("PASS: cascade_shared_prefix_attention_test (%d/%d tests passed)\n",
                g_tests_passed, g_tests_passed);
    return 0;
}
