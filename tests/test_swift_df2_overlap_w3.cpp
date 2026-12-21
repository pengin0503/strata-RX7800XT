// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host unit test for engine/src/spec/swift_df2_overlap_w3_gfx1101.hpp:
//   1. STRATA_SWIFT_DF2_OVERLAP_W3 defaults to 0 (false); only exact "1" enables it.
//   2. WaitFlagBackoffPolicy schedule is 1 -> 2 -> 4 -> 8, monotonic, bounded <= 8.
//   3. df2_rescore_topk16_fused_w32 achieves exact Top-16 parity (values, indices,
//      tie-breaking by smaller token ID, NaN/Inf filtering, deduplication, padding)
//      across K in {64, 128, 256} and M_slots in 1..15.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_swift_df2_overlap_w3.cpp -o /tmp/test_swift_df2_overlap_w3 && /tmp/test_swift_df2_overlap_w3

#include "../engine/src/spec/swift_df2_overlap_w3_gfx1101.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

using strata::spec::Df2ScreenTop16FusedPlan;
using strata::spec::WaitFlagBackoffPolicy;
using strata::spec::df2_rescore_topk16_fused_w32;
using strata::spec::swift_df2_overlap_w3_enabled;

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

void ref_rescore_topk16(const float* top_scores,
                        const int32_t* top_ids,
                        float* out_val,
                        int32_t* out_tok,
                        int top_k,
                        int m_slots) {
    constexpr int kOutK = 16;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    for (int slot = 0; slot < m_slots; ++slot) {
        const size_t in_base = static_cast<size_t>(slot) * static_cast<size_t>(top_k);
        const size_t out_base = static_cast<size_t>(slot) * static_cast<size_t>(kOutK);

        std::unordered_map<int32_t, float> best_by_id;
        best_by_id.reserve(static_cast<size_t>(top_k));

        for (int i = 0; i < top_k; ++i) {
            const float s = top_scores[in_base + static_cast<size_t>(i)];
            const int32_t id = top_ids[in_base + static_cast<size_t>(i)];
            if (id < 0 || std::isnan(s) || std::isinf(s)) continue;
            auto it = best_by_id.find(id);
            if (it == best_by_id.end() || s > it->second) {
                best_by_id[id] = s;
            }
        }

        std::vector<std::pair<float, int32_t>> items;
        items.reserve(best_by_id.size());
        for (const auto& kv : best_by_id) {
            items.emplace_back(kv.second, kv.first);
        }

        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        for (int k = 0; k < kOutK; ++k) {
            if (static_cast<size_t>(k) < items.size()) {
                out_val[out_base + static_cast<size_t>(k)] = items[static_cast<size_t>(k)].first;
                out_tok[out_base + static_cast<size_t>(k)] = items[static_cast<size_t>(k)].second;
            } else {
                out_val[out_base + static_cast<size_t>(k)] = kNegInf;
                out_tok[out_base + static_cast<size_t>(k)] = 0;
            }
        }
    }
}

bool floats_exact_equal(float a, float b) {
    if (std::isinf(a) && std::isinf(b)) return std::signbit(a) == std::signbit(b);
    return a == b;
}

void test_env_default_and_parsing() {
    set_env_var("STRATA_SWIFT_DF2_OVERLAP_W3", nullptr);
    assert(!swift_df2_overlap_w3_enabled());

    set_env_var("STRATA_SWIFT_DF2_OVERLAP_W3", "0");
    assert(!swift_df2_overlap_w3_enabled());

    set_env_var("STRATA_SWIFT_DF2_OVERLAP_W3", "2");
    assert(!swift_df2_overlap_w3_enabled());

    set_env_var("STRATA_SWIFT_DF2_OVERLAP_W3", "10");
    assert(!swift_df2_overlap_w3_enabled());

    set_env_var("STRATA_SWIFT_DF2_OVERLAP_W3", "1");
    assert(swift_df2_overlap_w3_enabled());

    set_env_var("STRATA_SWIFT_DF2_OVERLAP_W3", nullptr);
    assert(!swift_df2_overlap_w3_enabled());
}

void test_backoff_policy() {
    static_assert(WaitFlagBackoffPolicy::kScratchBytes == 0);
    static_assert(WaitFlagBackoffPolicy::kLdsBytes == 0);
    static_assert(WaitFlagBackoffPolicy::kDynamicAllocBytes == 0);
    static_assert(WaitFlagBackoffPolicy::kMinSleepUnits == 1u);
    static_assert(WaitFlagBackoffPolicy::kMaxSleepUnits == 8u);

    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(0) == 1u);
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(1) == 2u);
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(2) == 4u);
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(3) == 8u);
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(4) == 8u);
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(1000) == 8u);

    uint32_t prev = WaitFlagBackoffPolicy::kMinSleepUnits;
    for (uint32_t iter = 0; iter < 64; ++iter) {
        const uint32_t cur = WaitFlagBackoffPolicy::sleep_units_for_iter(iter);
        assert(WaitFlagBackoffPolicy::is_valid_sleep_units(cur));
        assert(cur >= prev);
        assert(cur <= 8u);
        prev = cur;
    }

    uint32_t s = 1u;
    assert(s == 1u);
    s = WaitFlagBackoffPolicy::next_sleep_units(s);
    assert(s == 2u);
    s = WaitFlagBackoffPolicy::next_sleep_units(s);
    assert(s == 4u);
    s = WaitFlagBackoffPolicy::next_sleep_units(s);
    assert(s == 8u);
    s = WaitFlagBackoffPolicy::next_sleep_units(s);
    assert(s == 8u);

    // Custom cap respected and bounded <= 8.
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(3, 4u) == 4u);
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(3, 99u) == 8u);
    assert(WaitFlagBackoffPolicy::sleep_units_for_iter(0, 0u) == 1u);
}

void test_plan_constraints() {
    static_assert(Df2ScreenTop16FusedPlan::kOutK == 16);
    static_assert(Df2ScreenTop16FusedPlan::kWaveSize == 32);
    static_assert(Df2ScreenTop16FusedPlan::kScratchBytes == 0);
    static_assert(Df2ScreenTop16FusedPlan::kLdsBytes == 0);
    static_assert(Df2ScreenTop16FusedPlan::kDynamicAllocBytes == 0);

    for (int k : {64, 128, 256}) {
        const auto p = Df2ScreenTop16FusedPlan::make(k, 15, true);
        assert(p.valid());
        assert(p.enabled);
        assert(p.items_per_lane() == k / 32);
        assert(p.grid_x() == 15);
        assert(p.block_x() == 32);
    }

    assert(!Df2ScreenTop16FusedPlan::make(32, 1, true).enabled);
    assert(!Df2ScreenTop16FusedPlan::make(100, 1, true).enabled);
    assert(!Df2ScreenTop16FusedPlan::make(512, 1, true).enabled);
    assert(!Df2ScreenTop16FusedPlan::make(64, 0, true).enabled);
    assert(!Df2ScreenTop16FusedPlan::make(64, 16, true).enabled);
    assert(!Df2ScreenTop16FusedPlan::make(64, 4, false).enabled);
}

void verify_case(const std::vector<float>& scores,
                 const std::vector<int32_t>& ids,
                 int top_k,
                 int m_slots) {
    const size_t out_n = static_cast<size_t>(m_slots) * 16u;
    std::vector<float> ref_val(out_n, 0.0f);
    std::vector<int32_t> ref_tok(out_n, -1);
    std::vector<float> got_val(out_n, 0.0f);
    std::vector<int32_t> got_tok(out_n, -1);

    ref_rescore_topk16(scores.data(), ids.data(), ref_val.data(), ref_tok.data(), top_k, m_slots);
    const bool ok = df2_rescore_topk16_fused_w32(
        scores.data(), ids.data(), got_val.data(), got_tok.data(), top_k, m_slots);
    assert(ok);

    for (size_t i = 0; i < out_n; ++i) {
        if (!floats_exact_equal(got_val[i], ref_val[i]) || got_tok[i] != ref_tok[i]) {
            std::fprintf(stderr,
                         "MISMATCH K=%d M=%d idx=%zu: got=(%.6f, %d) ref=(%.6f, %d)\n",
                         top_k, m_slots, i, got_val[i], got_tok[i], ref_val[i], ref_tok[i]);
            std::abort();
        }
    }
}

void test_topk16_matrix() {
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> score_dist(-12.0f, 12.0f);
    std::uniform_int_distribution<int32_t> id_dist(0, 248319);

    for (int top_k : {64, 128, 256}) {
        for (int m_slots = 1; m_slots <= 15; ++m_slots) {
            const size_t n = static_cast<size_t>(m_slots) * static_cast<size_t>(top_k);
            std::vector<float> scores(n);
            std::vector<int32_t> ids(n);

            // 1. Random distinct/mixed logits
            for (size_t i = 0; i < n; ++i) {
                scores[i] = score_dist(rng);
                ids[i] = id_dist(rng);
            }
            verify_case(scores, ids, top_k, m_slots);

            // 2. Heavy exact ties + duplicates + NaN/Inf/negative IDs
            for (int slot = 0; slot < m_slots; ++slot) {
                const size_t base = static_cast<size_t>(slot) * static_cast<size_t>(top_k);
                for (int i = 0; i < top_k; ++i) {
                    const float tied = static_cast<float>((i % 7) - 3);
                    scores[base + static_cast<size_t>(i)] = tied;
                    ids[base + static_cast<size_t>(i)] = (i * 13 + slot * 5) % 40;
                }
                // Inject duplicates with both lower and higher scores
                ids[base + 3] = ids[base + 1];
                scores[base + 3] = scores[base + 1] + 5.0f;
                ids[base + 9] = ids[base + 1];
                scores[base + 9] = scores[base + 1] - 5.0f;

                // Inject NaN, +Inf, -Inf, invalid IDs
                scores[base + 0] = std::numeric_limits<float>::quiet_NaN();
                scores[base + 2] = std::numeric_limits<float>::infinity();
                scores[base + 4] = -std::numeric_limits<float>::infinity();
                ids[base + 5] = -1;
            }
            verify_case(scores, ids, top_k, m_slots);

            // 3. Under-filled (< 16 valid unique candidates) -> deterministic padding
            for (int slot = 0; slot < m_slots; ++slot) {
                const size_t base = static_cast<size_t>(slot) * static_cast<size_t>(top_k);
                for (int i = 0; i < top_k; ++i) {
                    scores[base + static_cast<size_t>(i)] = 0.0f;
                    ids[base + static_cast<size_t>(i)] = -1;
                }
                const int valid_cnt = (slot % 12);
                for (int i = 0; i < valid_cnt; ++i) {
                    scores[base + static_cast<size_t>(i * 3)] = 1.5f;
                    ids[base + static_cast<size_t>(i * 3)] = 500 - i * 17;
                }
            }
            verify_case(scores, ids, top_k, m_slots);
        }
    }

    // Invalid parameter rejection
    float dummy_f[16] = {};
    int32_t dummy_i[16] = {};
    assert(!df2_rescore_topk16_fused_w32(nullptr, dummy_i, dummy_f, dummy_i, 64, 1));
    assert(!df2_rescore_topk16_fused_w32(dummy_f, dummy_i, dummy_f, dummy_i, 48, 1));
    assert(!df2_rescore_topk16_fused_w32(dummy_f, dummy_i, dummy_f, dummy_i, 64, 0));
    assert(!df2_rescore_topk16_fused_w32(dummy_f, dummy_i, dummy_f, dummy_i, 64, 16));
}

}  // namespace

int main() {
    test_env_default_and_parsing();
    test_backoff_policy();
    test_plan_constraints();
    test_topk16_matrix();
    std::printf(
        "PASS test_swift_df2_overlap_w3: env_default=0, backoff=[1,2,4,8] monotonic <=8, "
        "df2_rescore_topk16_fused_w32 exact parity K={64,128,256} x M_slots=1..15 (3 regimes)\n");
    return 0;
}
