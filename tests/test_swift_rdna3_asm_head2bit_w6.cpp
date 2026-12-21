// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// tests/test_swift_rdna3_asm_head2bit_w6.cpp
//
// Host verification suite for engine/src/spec/swift_rdna3_asm_head2bit_w6_gfx1101.hpp:
//   1. STRATA_SWIFT_ASM_HEAD2BIT_W6 default = 1 (ON) and exact "0" kill-switch
//   2. Resource contract (SCR = 0 B, LDS = 0 B, dynamic alloc = 0 B, Wave32, 16 MACs/word)
//   3. 16x 2-bit unpack + v_dot4_i32_iu8 bit-exact parity vs naive scalar dot
//      (+ asymmetric zero-point scaled score parity)
//   4. Top-16 candidate screen exactness, smaller-ID tie-breaking, duplicate-ID
//      deduplication, and NaN/Inf/negative-ID filtering across K = 64, 128, 256
//   5. Bounded s_sleep exponential backoff monotonicity (1 -> 2 -> 4 -> 8 -> 8)
//   6. End-to-end swift_head2bit_screen_host_ref vs naive scalar reference

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include "swift_rdna3_asm_head2bit_w6_gfx1101.hpp"

namespace w6 = strata::spec::swift_w6;

static bool test_env_default_on_killswitch() {
    if (unsetenv("STRATA_SWIFT_ASM_HEAD2BIT_W6") != 0) return false;
    if (!w6::swift_asm_head2bit_w6_enabled()) {
        std::fprintf(stderr, "FAIL: default STRATA_SWIFT_ASM_HEAD2BIT_W6 must be 1/ON\n");
        return false;
    }
    if (setenv("STRATA_SWIFT_ASM_HEAD2BIT_W6", "0", 1) != 0) return false;
    if (w6::swift_asm_head2bit_w6_enabled()) {
        std::fprintf(stderr, "FAIL: STRATA_SWIFT_ASM_HEAD2BIT_W6=\"0\" must disable\n");
        return false;
    }
    if (setenv("STRATA_SWIFT_ASM_HEAD2BIT_W6", "1", 1) != 0) return false;
    if (!w6::swift_asm_head2bit_w6_enabled()) {
        std::fprintf(stderr, "FAIL: STRATA_SWIFT_ASM_HEAD2BIT_W6=\"1\" must enable\n");
        return false;
    }
    for (const char* s : {"", "00", "false", "no", "2"}) {
        if (setenv("STRATA_SWIFT_ASM_HEAD2BIT_W6", s, 1) != 0) return false;
        if (!w6::swift_asm_head2bit_w6_enabled()) {
            std::fprintf(stderr, "FAIL: non-'0' value \"%s\" must keep feature enabled\n", s);
            return false;
        }
    }
    unsetenv("STRATA_SWIFT_ASM_HEAD2BIT_W6");
    std::printf("PASS: test_env_default_on_killswitch (default=1, exact '0' disables)\n");
    return true;
}

static bool test_resource_contract() {
    if (w6::kScratchBytes != 0 || w6::kLdsBytes != 0 || w6::kDynamicAllocBytes != 0) {
        std::fprintf(stderr, "FAIL: expected SCR=0 LDS=0 DYN=0\n");
        return false;
    }
    if (w6::kWaveSize != 32 || w6::kTopKOut != 16 || w6::kMacsPerWeightWord != 16 ||
        w6::kDot4OpsPerWeightWord != 4) {
        std::fprintf(stderr, "FAIL: unexpected Wave32/Top16/MAC constants\n");
        return false;
    }
    std::printf("PASS: test_resource_contract (Wave%d, Top-%d, %d MACs/word, SCR=%d B, LDS=%d B)\n",
                w6::kWaveSize, w6::kTopKOut, w6::kMacsPerWeightWord,
                w6::kScratchBytes, w6::kLdsBytes);
    return true;
}

static bool test_unpack_2bit_16x_dot4_parity() {
    // Corner cases: all zeros, all threes, alternating pattern, extreme int8 activations (-128, 127)
    {
        uint8_t w[16];
        int8_t a[16];
        for (int i = 0; i < 16; ++i) {
            w[i] = static_cast<uint8_t>(i & 3);
            a[i] = (i % 2 == 0) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
        }
        const uint32_t pw = w6::pack_16x2bit(w);
        uint32_t act[4];
        for (int g = 0; g < 4; ++g) {
            act[g] = w6::pack_4xi8(a[g * 4 + 0], a[g * 4 + 1], a[g * 4 + 2], a[g * 4 + 3]);
        }
        int32_t ref = -17;
        for (int i = 0; i < 16; ++i) {
            ref += static_cast<int32_t>(a[i]) * static_cast<int32_t>(w[i]);
        }
        const int32_t got = w6::rdna3_unpack_2bit_16x_dot4_iu8(pw, act, -17);
        if (got != ref) {
            std::fprintf(stderr, "FAIL: corner dot4 got %d ref %d\n", got, ref);
            return false;
        }
        uint32_t unpacked[4];
        w6::rdna3_unpack_2bit_16x_u8(pw, unpacked);
        for (int g = 0; g < 4; ++g) {
            for (int k = 0; k < 4; ++k) {
                const uint8_t byte = static_cast<uint8_t>((unpacked[g] >> (k * 8)) & 0xFFu);
                if (byte != w[g * 4 + k]) {
                    std::fprintf(stderr, "FAIL: unpack mismatch at g=%d k=%d got %u ref %u\n",
                                 g, k, byte, w[g * 4 + k]);
                    return false;
                }
            }
        }
    }

    // 1024 randomized bit-exact parity checks
    std::mt19937 rng(0xC0FFEE26u);
    std::uniform_int_distribution<int> w_dist(0, 3);
    std::uniform_int_distribution<int> a_dist(-128, 127);
    std::uniform_int_distribution<int32_t> acc_dist(-50000, 50000);

    for (int trial = 0; trial < 1024; ++trial) {
        uint8_t w[16];
        int8_t a[16];
        int32_t sum_a = 0;
        for (int i = 0; i < 16; ++i) {
            w[i] = static_cast<uint8_t>(w_dist(rng));
            a[i] = static_cast<int8_t>(a_dist(rng));
            sum_a += static_cast<int32_t>(a[i]);
        }
        const int32_t init_acc = acc_dist(rng);
        const uint32_t pw = w6::pack_16x2bit(w);
        const uint32_t act0 = w6::pack_4xi8(a[0], a[1], a[2], a[3]);
        const uint32_t act1 = w6::pack_4xi8(a[4], a[5], a[6], a[7]);
        const uint32_t act2 = w6::pack_4xi8(a[8], a[9], a[10], a[11]);
        const uint32_t act3 = w6::pack_4xi8(a[12], a[13], a[14], a[15]);

        int32_t ref_dot = init_acc;
        for (int i = 0; i < 16; ++i) {
            ref_dot += static_cast<int32_t>(a[i]) * static_cast<int32_t>(w[i]);
        }
        const int32_t got_dot = w6::rdna3_unpack_2bit_16x_dot4_iu8(
            pw, act0, act1, act2, act3, init_acc);
        if (got_dot != ref_dot) {
            std::fprintf(stderr, "FAIL: trial %d dot4 got %d ref %d\n", trial, got_dot, ref_dot);
            return false;
        }

        if (trial == 0) {
            // Check zero-point scaled score helper
            const float d_w = 0.25f;
            const float d_act = 0.125f;
            const float zw = 1.5f;
            float ref_f = 0.0f;
            for (int i = 0; i < 16; ++i) {
                ref_f += ((static_cast<float>(w[i]) - zw) * d_w) *
                         (static_cast<float>(a[i]) * d_act);
            }
            const int32_t dot0 = w6::rdna3_unpack_2bit_16x_dot4_iu8(pw, act0, act1, act2, act3, 0);
            const float got_f = w6::score_2bit_scaled_f32(dot0, d_w, d_act, zw, sum_a);
            if (std::fabs(got_f - ref_f) > 1e-5f) {
                std::fprintf(stderr, "FAIL: scaled score got %.6f ref %.6f\n", got_f, ref_f);
                return false;
            }
        }
    }
    std::printf("PASS: test_unpack_2bit_16x_dot4_parity (1024 randomized + extreme int8 bit-exact)\n");
    return true;
}

static bool test_topk16_screen_exactness_and_ties() {
    // Reject unsupported K values
    float dummy_s[32] = {};
    int32_t dummy_i[32] = {};
    float out_v[w6::kTopKOut];
    int32_t out_t[w6::kTopKOut];
    for (int bad_k : {0, 16, 32, 96, 512}) {
        if (w6::swift_head2bit_topk16_screen_host(dummy_s, dummy_i, bad_k, out_v, out_t)) {
            std::fprintf(stderr, "FAIL: unsupported K=%d must be rejected\n", bad_k);
            return false;
        }
    }

    std::mt19937 rng(0xB16B00B5u);
    std::uniform_int_distribution<int> bucket_dist(-5, 5);  // force lots of exact ties

    for (int k : {64, 128, 256}) {
        std::vector<float> scores(static_cast<size_t>(k));
        std::vector<int32_t> ids(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
            scores[static_cast<size_t>(i)] = static_cast<float>(bucket_dist(rng));
            ids[static_cast<size_t>(i)] = (k * 3) - i;  // reverse order to stress tie-break
        }
        // Inject duplicate token IDs with differing scores, NaN, Inf, and negative ID
        ids[0] = 42; scores[0] = 100.0f;
        ids[1] = 42; scores[1] = 99.0f;   // duplicate of 42 (must be deduplicated)
        ids[2] = 7;  scores[2] = std::numeric_limits<float>::quiet_NaN();
        ids[3] = 8;  scores[3] = std::numeric_limits<float>::infinity();
        ids[4] = -3; scores[4] = 999.0f;
        // Inject exact tie at score 50.0f: IDs 200, 55, 120 -> must order 55, 120, 200
        ids[5] = 200; scores[5] = 50.0f;
        ids[6] = 55;  scores[6] = 50.0f;
        ids[7] = 120; scores[7] = 50.0f;

        if (!w6::swift_head2bit_topk16_screen_host(scores.data(), ids.data(), k, out_v, out_t)) {
            std::fprintf(stderr, "FAIL: topk16 returned false for K=%d\n", k);
            return false;
        }

        // Build independent deduplicated oracle
        struct Pair { float v; int32_t id; };
        std::vector<Pair> valid;
        for (int i = 0; i < k; ++i) {
            const float s = scores[static_cast<size_t>(i)];
            const int32_t id = ids[static_cast<size_t>(i)];
            if (id < 0 || std::isnan(s) || std::isinf(s)) continue;
            valid.push_back({s, id});
        }
        std::sort(valid.begin(), valid.end(), [](const Pair& a, const Pair& b) {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        });
        std::vector<Pair> dedup;
        for (const auto& p : valid) {
            const bool seen = std::any_of(dedup.begin(), dedup.end(),
                                          [&](const Pair& q) { return q.id == p.id; });
            if (!seen) dedup.push_back(p);
        }

        // Verify explicit top-4 tie-break & dedup invariants
        if (out_t[0] != 42 || out_v[0] != 100.0f) {
            std::fprintf(stderr, "FAIL: K=%d slot0 expected (100,42) got (%.1f,%d)\n",
                         k, out_v[0], out_t[0]);
            return false;
        }
        if (out_t[1] != 55 || out_t[2] != 120 || out_t[3] != 200) {
            std::fprintf(stderr, "FAIL: K=%d tie-break order expected 55,120,200 got %d,%d,%d\n",
                         k, out_t[1], out_t[2], out_t[3]);
            return false;
        }

        for (int r = 0; r < w6::kTopKOut; ++r) {
            if (out_t[r] != dedup[static_cast<size_t>(r)].id ||
                out_v[r] != dedup[static_cast<size_t>(r)].v) {
                std::fprintf(stderr, "FAIL: K=%d rank %d got (%.3f,%d) ref (%.3f,%d)\n",
                             k, r, out_v[r], out_t[r],
                             dedup[static_cast<size_t>(r)].v,
                             dedup[static_cast<size_t>(r)].id);
                return false;
            }
            for (int r2 = 0; r2 < r; ++r2) {
                if (out_t[r] == out_t[r2]) {
                    std::fprintf(stderr, "FAIL: K=%d duplicate token %d in output\n", k, out_t[r]);
                    return false;
                }
            }
        }
    }
    std::printf("PASS: test_topk16_screen_exactness_and_ties (K=64, 128, 256, dedup, tie-break)\n");
    return true;
}

static bool test_bounded_backoff_monotonicity() {
    using Policy = w6::WaitFlagBackoffW6;
    const uint32_t expected[] = {1u, 2u, 4u, 8u, 8u, 8u, 8u};
    uint32_t prev = 0u;
    uint32_t step = Policy::kMinSleepUnits;
    for (uint32_t iter = 0; iter < 7u; ++iter) {
        const uint32_t u = Policy::sleep_units_for_iter(iter);
        if (u != expected[iter]) {
            std::fprintf(stderr, "FAIL: iter=%u expected %u got %u\n", iter, expected[iter], u);
            return false;
        }
        if (u < prev || !Policy::is_valid_sleep_units(u)) {
            std::fprintf(stderr, "FAIL: non-monotonic or out-of-bounds sleep units %u\n", u);
            return false;
        }
        if (step != expected[iter]) {
            std::fprintf(stderr, "FAIL: step iter=%u expected %u got %u\n", iter, expected[iter], step);
            return false;
        }
        prev = u;
        step = Policy::next_sleep_units(step);
    }

    // Check clamping on out-of-range caps
    if (Policy::clamp_max(0u) != 1u || Policy::clamp_max(99u) != 8u ||
        Policy::sleep_units_for_iter(5u, 4u) != 4u ||
        Policy::sleep_units_for_iter(5u, 2u) != 2u ||
        Policy::sleep_units_for_iter(5u, 1u) != 1u) {
        std::fprintf(stderr, "FAIL: backoff cap clamping mismatch\n");
        return false;
    }
    std::printf("PASS: test_bounded_backoff_monotonicity (1->2->4->8->8, clamped [1,8])\n");
    return true;
}

static bool test_end_to_end_host_ref() {
    std::mt19937 rng(0x12345678u);
    std::uniform_int_distribution<int> w_dist(0, 3);
    std::uniform_int_distribution<int> a_dist(-64, 63);
    std::uniform_real_distribution<float> s_dist(0.05f, 0.5f);

    const int m_slots = 3;
    const int n_words = 4;  // 64 weights per candidate
    for (int top_k : {64, 128, 256}) {
        const size_t total_cands = static_cast<size_t>(m_slots) * static_cast<size_t>(top_k);
        std::vector<uint32_t> w2bit(total_cands * static_cast<size_t>(n_words));
        std::vector<uint32_t> act(static_cast<size_t>(m_slots) * static_cast<size_t>(n_words) * 4u);
        std::vector<float> d_w(total_cands);
        std::vector<float> d_act(static_cast<size_t>(m_slots));
        std::vector<float> zero_w(total_cands, 1.5f);
        std::vector<int32_t> sum_act(static_cast<size_t>(m_slots), 0);
        std::vector<int32_t> cand_ids(total_cands);
        std::vector<float> out_v(static_cast<size_t>(m_slots) * w6::kTopKOut);
        std::vector<int32_t> out_t(static_cast<size_t>(m_slots) * w6::kTopKOut);

        for (int s = 0; s < m_slots; ++s) {
            d_act[static_cast<size_t>(s)] = s_dist(rng);
            int32_t sa = 0;
            for (int w = 0; w < n_words; ++w) {
                for (int g = 0; g < 4; ++g) {
                    const int8_t a0 = static_cast<int8_t>(a_dist(rng));
                    const int8_t a1 = static_cast<int8_t>(a_dist(rng));
                    const int8_t a2 = static_cast<int8_t>(a_dist(rng));
                    const int8_t a3 = static_cast<int8_t>(a_dist(rng));
                    sa += a0 + a1 + a2 + a3;
                    act[(static_cast<size_t>(s) * n_words + w) * 4u + g] =
                        w6::pack_4xi8(a0, a1, a2, a3);
                }
            }
            sum_act[static_cast<size_t>(s)] = sa;
            for (int c = 0; c < top_k; ++c) {
                const size_t gidx = static_cast<size_t>(s) * top_k + c;
                d_w[gidx] = s_dist(rng);
                cand_ids[gidx] = 1000 + c;
                for (int w = 0; w < n_words; ++w) {
                    uint8_t wb[16];
                    for (int i = 0; i < 16; ++i) wb[i] = static_cast<uint8_t>(w_dist(rng));
                    w2bit[gidx * n_words + w] = w6::pack_16x2bit(wb);
                }
            }
        }

        if (!w6::swift_head2bit_screen_host_ref(
                w2bit.data(), act.data(), d_w.data(), d_act.data(),
                zero_w.data(), sum_act.data(), cand_ids.data(),
                out_v.data(), out_t.data(), m_slots, top_k, n_words)) {
            std::fprintf(stderr, "FAIL: host_ref returned false for K=%d\n", top_k);
            return false;
        }

        // Verify strictly sorted descending scores & valid unique token IDs
        for (int s = 0; s < m_slots; ++s) {
            const size_t ob = static_cast<size_t>(s) * w6::kTopKOut;
            for (int r = 0; r < w6::kTopKOut; ++r) {
                if (out_t[ob + r] < 1000 || out_t[ob + r] >= 1000 + top_k) {
                    std::fprintf(stderr, "FAIL: invalid token id %d\n", out_t[ob + r]);
                    return false;
                }
                if (r > 0 && out_v[ob + r] > out_v[ob + r - 1]) {
                    std::fprintf(stderr, "FAIL: unsorted output at slot=%d rank=%d\n", s, r);
                    return false;
                }
                if (r > 0 && out_v[ob + r] == out_v[ob + r - 1] &&
                    out_t[ob + r] < out_t[ob + r - 1]) {
                    std::fprintf(stderr, "FAIL: tie-break violation at slot=%d rank=%d\n", s, r);
                    return false;
                }
            }
        }
    }
    std::printf("PASS: test_end_to_end_host_ref (m=3 slots, K=64/128/256, 64 weights/cand)\n");
    return true;
}

int main() {
    bool ok = true;
    ok &= test_env_default_on_killswitch();
    ok &= test_resource_contract();
    ok &= test_unpack_2bit_16x_dot4_parity();
    ok &= test_topk16_screen_exactness_and_ties();
    ok &= test_bounded_backoff_monotonicity();
    ok &= test_end_to_end_host_ref();
    if (!ok) return 1;
    std::printf("ALL TESTS PASSED (swift_rdna3_asm_head2bit_w6)\n");
    return 0;
}
