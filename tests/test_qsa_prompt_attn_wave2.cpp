#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "../engine/src/prefill/qsa_prompt_attn_wave2_gfx1101.hpp"

namespace w2 = strata::prefill::qsa_pair_w2;

static void check_merge_exact(
    const char* label,
    const std::vector<int32_t>& ids0,
    const std::vector<int32_t>& ids1,
    int p0, int p1, int b0 = 0, int b1 = 0) {
    const int n0 = static_cast<int>(ids0.size());
    const int n1 = static_cast<int>(ids1.size());
    const auto ref = w2::sparse_merge_serial_ref(
        ids0.data() + b0, n0, p0, ids1.data() + b1, n1, p1, b0, b1);
    const auto got = w2::sparse_merge_wave32_host(
        ids0.data() + b0, n0, p0, ids1.data() + b1, n1, p1, b0, b1);

    if (got.m0 != ref.m0 || got.m1 != ref.m1 ||
        got.consumed0 != ref.consumed0 || got.consumed1 != ref.consumed1 ||
        got.count != ref.count) {
        std::cerr << "FAIL [" << label << "] metadata mismatch: "
                  << "m0=" << got.m0 << "/" << ref.m0
                  << " m1=" << got.m1 << "/" << ref.m1
                  << " c0=" << got.consumed0 << "/" << ref.consumed0
                  << " c1=" << got.consumed1 << "/" << ref.consumed1
                  << " count=" << got.count << "/" << ref.count << "\n";
        std::abort();
    }
    for (int k = 0; k < w2::kWch; ++k) {
        if (got.u_cell[k] != ref.u_cell[k]) {
            std::cerr << "FAIL [" << label << "] u_cell[" << k << "] got="
                      << got.u_cell[k] << " ref=" << ref.u_cell[k] << "\n";
            std::abort();
        }
    }
}

static void check_full_stream(
    const char* label,
    const std::vector<int32_t>& ids0,
    const std::vector<int32_t>& ids1) {
    int p0 = 0, p1 = 0;
    const int n0 = static_cast<int>(ids0.size());
    const int n1 = static_cast<int>(ids1.size());
    int iter = 0;
    while (p0 < n0 || p1 < n1) {
        check_merge_exact(label, ids0, ids1, p0, p1);
        const auto got = w2::sparse_merge_wave32_host(ids0.data(), n0, p0, ids1.data(), n1, p1);
        assert(got.consumed0 > 0 || got.consumed1 > 0);
        p0 += got.consumed0;
        p1 += got.consumed1;
        ++iter;
        assert(iter < 10000);
    }
}

static void test_sparse_merge_edge_cases() {
    // Empty inputs
    check_merge_exact("both_empty", {}, {}, 0, 0);
    check_merge_exact("left_empty", {}, {0, 1, 2, 3, 7}, 0, 0);
    check_merge_exact("right_empty", {4, 5, 6, 7, 10}, {}, 0, 0);

    // Odd lengths & single elements
    check_merge_exact("single_same", {17}, {17}, 0, 0);
    check_merge_exact("single_diff", {5}, {9}, 0, 0);
    check_merge_exact("odd_disjoint", {1, 3, 5, 7, 9}, {2, 4, 6}, 0, 0);

    // 4-aligned contiguous blocks (exercises serial fast-path)
    check_merge_exact("aligned_blocks_same",
                      {0, 1, 2, 3, 8, 9, 10, 11},
                      {0, 1, 2, 3, 8, 9, 10, 11}, 0, 0);
    check_merge_exact("aligned_blocks_mixed",
                      {0, 1, 2, 3, 12, 13, 14, 15, 16, 17, 18, 19},
                      {4, 5, 6, 7, 12, 13, 14, 15, 20}, 0, 0);

    // Boundary keys near INT_MAX - 4 and INT_MAX - 1
    check_merge_exact("boundary_int_max",
                      {INT_MAX - 6, INT_MAX - 4, INT_MAX - 3, INT_MAX - 2, INT_MAX - 1},
                      {INT_MAX - 5, INT_MAX - 4, INT_MAX - 1}, 0, 0);
    check_merge_exact("boundary_zero_and_neg",
                      {-1, 0, 1, 2, 3, 4},
                      {0, 1, 2, 3, 5}, 0, 0);

    // Intra-array duplicates (multi-set coalescing parity!)
    check_merge_exact("dups_left_more", {4, 4, 4, 8, 9}, {4, 5, 8, 8}, 0, 0);
    check_merge_exact("dups_right_more", {2, 5, 5}, {2, 2, 2, 5, 5, 5, 5}, 0, 0);
    check_merge_exact("dups_all_same", {7, 7, 7, 7, 7}, {7, 7, 7}, 0, 0);

    // Exactly 32 and > 32 window fills with streaming offset
    std::vector<int32_t> long0, long1;
    for (int i = 0; i < 95; ++i) {
        if (i % 2 == 0) long0.push_back(i);
        if (i % 3 == 0) long1.push_back(i);
    }
    check_full_stream("streaming_mod2_mod3", long0, long1);

    // Randomized stress test: 200 pairs with duplicates, gaps, aligned blocks, odd lengths
    std::mt19937 rng(0x5A11A7u);
    std::uniform_int_distribution<int> len_dist(0, 80);
    std::uniform_int_distribution<int> step_dist(0, 5);
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<int32_t> a, b;
        const int na = len_dist(rng);
        const int nb = len_dist(rng);
        int32_t cur = 0;
        for (int i = 0; i < na; ++i) { cur += step_dist(rng); a.push_back(cur); }
        cur = 0;
        for (int i = 0; i < nb; ++i) { cur += step_dist(rng); b.push_back(cur); }
        check_full_stream("random_stress", a, b);
    }
}

static void test_kv_tile_addr() {
    const auto a0 = w2::compute_kv_tile_addr(0, 256, 64, 0);
    assert(a0.row_kv_byte_off == 0);
    assert(a0.row_scale_elem_off == 0);
    assert(a0.aligned_16b);

    const auto a1 = w2::compute_kv_tile_addr(13, 256, 64, 64);
    assert(a1.row_kv_byte_off == 13LL * 256 + 64);
    assert(a1.row_scale_elem_off == 13LL * 4);
    assert(a1.aligned_16b);

    const auto neg = w2::compute_kv_tile_addr(-1, 256, 64, 0);
    assert(!neg.aligned_16b);
    assert(neg.row_kv_byte_off == 0);
}

static void test_online_softmax_parity() {
    const struct Case {
        float m_old, lsum_old, mx, chunk_sum;
        bool expect_skip;
    } cases[] = {
        {-INFINITY, 0.0f, -INFINITY, 0.0f, false},     // empty mask on first chunk
        {-INFINITY, 0.0f, 1.5f, 3.25f, false},         // first finite chunk
        {2.0f, 4.5f, -INFINITY, 0.0f, true},           // empty tail chunk (m_old == m_new)
        {2.0f, 4.5f, 1.0f, 1.25f, true},               // smaller chunk max (skip exp2f!)
        {2.0f, 4.5f, 2.0f, 0.5f, true},                // exact tie max (skip exp2f!)
        {2.0f, 4.5f, 3.75f, 2.125f, false},            // new larger max (must rescale)
    };

    for (const auto& c : cases) {
        const auto ref = w2::online_softmax_update_ref(c.m_old, c.lsum_old, c.mx, c.chunk_sum);
        const auto got = w2::online_softmax_update_w2(c.m_old, c.lsum_old, c.mx, c.chunk_sum);
        assert(got.skipped_exp2 == c.expect_skip);
        assert(got.m_new == ref.m_new);
        assert(got.alpha == ref.alpha);
        assert(got.lsum_new == ref.lsum_new);
    }
}

static void test_env_parsing() {
    assert(w2::parse_env_value(nullptr) == 0);
    assert(w2::parse_env_value("") == 0);
    assert(w2::parse_env_value("0") == 0);
    assert(w2::parse_env_value("1") == 1);
    assert(w2::parse_env_value("10") == 0);
    assert(w2::parse_env_value("true") == 0);
    assert(w2::parse_env_value("2") == 0);
    // Default in clean environment must be 0.
    assert(w2::env_mode_uncached() == 0);
    assert(!w2::env_enabled());
}

int main() {
    test_sparse_merge_edge_cases();
    test_kv_tile_addr();
    test_online_softmax_parity();
    test_env_parsing();
    std::cout << "test_qsa_prompt_attn_wave2: ALL PASS "
              << "(sparse_merge_edge_cases+200_random, kv_tile_addr, online_softmax_parity, env_default=0)\n";
    return 0;
}
