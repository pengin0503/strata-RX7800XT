// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit tests for engine/src/kernels/hip/swift_kq_t26_head2bit_w4_gfx1101.hpp
// Covers:
//   1. STRATA_SWIFT_KQ_T26_HEAD2BIT_W4 default=0, strict "1" opt-in, cached atomic.
//   2. kq_dense T=2..6 planner invariants & invalid/edge-case bounds (T=1, T=6, unaligned N).
//   3. kq_dense T=2..6 weight-reuse 0-ULP FP32 parity (memcmp == 0) vs sequential T=1
//      for both Q4_K (12) and Q5_K (13).
//   4. Analytical HBM traffic reduction factor (exact T-fold weight BW cut).
//   5. head_2bit packed 2-bit encode/decode, popc dot exactness, and Top-K screening.

#include "swift_kq_t26_head2bit_w4_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace strata::kernels::swift_kq_t26_head2bit_w4;

struct Rng {
    uint32_t s = 0xC0FFEE42u;
    uint32_t next() noexcept {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    uint8_t next_u8() noexcept { return static_cast<uint8_t>(next() & 0xFFu); }
    float next_signed_f32() noexcept {
        return (static_cast<float>(static_cast<int32_t>(next() % 2001u) - 1000)) * 0.002f;
    }
};

uint16_t f32_to_f16_simple(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp   = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant       = u & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    mant = (mant + 0x00001000u) >> 13;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant & 0x03FFu));
}

void fill_weights(std::vector<uint8_t>& w, int type, int rows, int n_in, Rng& rng) {
    const int bb  = kq_block_bytes(type);
    const int nsb = n_in / kSuperblockElems;
    w.resize(static_cast<size_t>(rows) * static_cast<size_t>(nsb) * static_cast<size_t>(bb));
    for (size_t i = 0; i < w.size(); ++i) w[i] = rng.next_u8();
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* b = w.data() + (static_cast<size_t>(r) * nsb + sb) * bb;
            const uint16_t d    = f32_to_f16_simple(0.004f + 0.001f * static_cast<float>(rng.next() & 15u));
            const uint16_t dmin = f32_to_f16_simple(0.001f + 0.001f * static_cast<float>(rng.next() & 7u));
            std::memcpy(b + 0, &d, sizeof(d));
            std::memcpy(b + 2, &dmin, sizeof(dmin));
        }
    }
}

void fill_xq8_batch(std::vector<HostQ81Block>& x_batch, int t_tokens, int n_in, Rng& rng) {
    const int blocks_per_tok = n_in / kQ81Elems;
    x_batch.resize(static_cast<size_t>(t_tokens) * static_cast<size_t>(blocks_per_tok));
    for (size_t i = 0; i < x_batch.size(); ++i) {
        x_batch[i].d_f16 = f32_to_f16_simple(0.01f + 0.002f * static_cast<float>(rng.next() & 7u));
        x_batch[i].s_f16 = 0u;
        for (int k = 0; k < kQ81Elems; ++k) {
            x_batch[i].qs[k] = static_cast<int8_t>(static_cast<int>(rng.next() & 0x7Fu) - 64);
        }
    }
}

void test_env_flag_default_and_cache() {
    unsetenv("STRATA_SWIFT_KQ_T26_HEAD2BIT_W4");
    reset_swift_kq_t26_head2bit_w4_env_cache_for_test();
    assert(!swift_kq_t26_head2bit_w4_enabled());

    assert(!env_enabled_value(nullptr));
    assert(!env_enabled_value(""));
    assert(!env_enabled_value("0"));
    assert(!env_enabled_value("2"));
    assert(!env_enabled_value("true"));
    assert(!env_enabled_value("10"));
    assert(env_enabled_value("1"));

    // Cached atomic: mutating env without resetting cache preserves cached 0.
    setenv("STRATA_SWIFT_KQ_T26_HEAD2BIT_W4", "1", 1);
    assert(!swift_kq_t26_head2bit_w4_enabled());

    reset_swift_kq_t26_head2bit_w4_env_cache_for_test();
    assert(swift_kq_t26_head2bit_w4_enabled());

    setenv("STRATA_SWIFT_KQ_T26_HEAD2BIT_W4", "0", 1);
    assert(swift_kq_t26_head2bit_w4_enabled());

    reset_swift_kq_t26_head2bit_w4_env_cache_for_test();
    assert(!swift_kq_t26_head2bit_w4_enabled());

    unsetenv("STRATA_SWIFT_KQ_T26_HEAD2BIT_W4");
    reset_swift_kq_t26_head2bit_w4_env_cache_for_test();
    std::printf("PASS [env] STRATA_SWIFT_KQ_T26_HEAD2BIT_W4 default=0, strict '1', cached atomic\n");
}

void test_planner_and_bounds() {
    // Hardware invariant checks
    static_assert(kLdsBytes == 0);
    static_assert(kScratchBytes == 0);
    static_assert(!kUseNtLoads);
    static_assert(kTargetMaxVgpr <= 96);
    static_assert(kRowsPerWarp == 1);
    static_assert(kHead2BitLdsBankConflicts == 0);

    // Reject T=1, T=0, T=7, invalid type, unaligned n_in, bad rows
    assert(!plan_kq_t26(kTypeQ4K, 2048, 2048, 1).valid);
    assert(!plan_kq_t26(kTypeQ4K, 2048, 2048, 0).valid);
    assert(!plan_kq_t26(kTypeQ4K, 2048, 2048, 7).valid);
    assert(!plan_kq_t26(14,       2048, 2048, 4).valid); // Q6_K rejected
    assert(!plan_kq_t26(kTypeQ4K, 2048, 255,  4).valid); // unaligned n_in
    assert(!plan_kq_t26(kTypeQ5K, 2048, 300,  4).valid); // unaligned n_in
    assert(!plan_kq_t26(kTypeQ4K, 0,    2048, 4).valid);
    assert(!plan_kq_t26(kTypeQ4K, -5,   2048, 4).valid);
    assert(!plan_kq_t26(kTypeQ4K, 2048, 0,    4).valid);

    // Valid T=2..6 boundary cases including unaligned row count
    for (int t = kMinVerifyT; t <= kMaxVerifyT; ++t) {
        const KqT26Plan p = plan_kq_t26(kTypeQ4K, 2049, 2048, t);
        assert(p.valid);
        assert(p.total_blocks == 257);
        assert(p.n_superblocks == 8);
        assert(p.block_bytes == kQ4KBlockBytes);
        assert(p.lds_bytes == 0);
        assert(p.scratch_bytes == 0);
        assert(!p.use_nt_loads);
        assert(p.target_max_vgpr <= 96);
        assert(p.rows_per_warp == 1);
    }

    // Invalid runner pointers / strides
    const KqT26Plan p_ok = plan_kq_t26(kTypeQ4K, 16, 256, 2);
    assert(p_ok.valid);
    std::vector<uint8_t> dummy_w(16 * kQ4KBlockBytes, 0u);
    std::vector<HostQ81Block> dummy_x(2 * 8);
    std::vector<float> dummy_y(2 * 16, 0.0f);
    assert(!run_kq_t26_gemv_host(plan_kq_t26(kTypeQ4K, 16, 256, 1), dummy_w.data(), dummy_x.data(), 8, dummy_y.data(), 16));
    assert(!run_kq_t26_gemv_host(p_ok, nullptr, dummy_x.data(), 8, dummy_y.data(), 16));
    assert(!run_kq_t26_gemv_host(p_ok, dummy_w.data(), dummy_x.data(), 7, dummy_y.data(), 16)); // short x stride
    assert(!run_kq_t26_gemv_host(p_ok, dummy_w.data(), dummy_x.data(), 8, dummy_y.data(), 15)); // short y stride

    std::printf("PASS [planner/bounds] T=1/0/7/unaligned-N rejections, T=2..6 tail geometry & invariants\n");
}

void verify_kq_t26_parity(int type, int rows, int n_in, int t_tokens, Rng& rng) {
    const KqT26Plan plan = plan_kq_t26(type, rows, n_in, t_tokens);
    assert(plan.valid);

    std::vector<uint8_t> w;
    fill_weights(w, type, rows, n_in, rng);

    const size_t x_stride = static_cast<size_t>(n_in / kQ81Elems);
    std::vector<HostQ81Block> x_batch;
    fill_xq8_batch(x_batch, t_tokens, n_in, rng);

    // Sequential T=1 reference
    std::vector<float> ref(static_cast<size_t>(t_tokens) * static_cast<size_t>(rows), 0.0f);
    for (int t = 0; t < t_tokens; ++t) {
        const HostQ81Block* x_tok = x_batch.data() + static_cast<size_t>(t) * x_stride;
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<size_t>(t) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                kq_row_seq_t1_host(type, w.data(), x_tok, n_in, r);
        }
    }

    // Weight-reuse T=2..6
    std::vector<float> got(static_cast<size_t>(t_tokens) * static_cast<size_t>(rows), -99.0f);
    const bool ok = run_kq_t26_gemv_host(
        plan, w.data(), x_batch.data(), x_stride, got.data(), static_cast<size_t>(rows));
    assert(ok);

    // Strict 0-ULP bitwise parity
    assert(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
}

void test_kq_t26_zero_ulp_parity() {
    Rng rng;
    for (int t = kMinVerifyT; t <= kMaxVerifyT; ++t) {
        verify_kq_t26_parity(kTypeQ4K, 13, 256, t, rng);
        verify_kq_t26_parity(kTypeQ5K, 13, 256, t, rng);
        verify_kq_t26_parity(kTypeQ4K, 37, 512, t, rng);
        verify_kq_t26_parity(kTypeQ5K, 37, 512, t, rng);
    }
    // Single-row edge case at T=6
    verify_kq_t26_parity(kTypeQ4K, 1, 512, 6, rng);
    verify_kq_t26_parity(kTypeQ5K, 1, 512, 6, rng);
    std::printf("PASS [kq_t26 0-ULP] Q4_K & Q5_K T=2..6 bitwise parity (memcmp == 0) vs seq T=1\n");
}

void test_hbm_traffic_calculator() {
    assert(!estimate_kq_t26_hbm_traffic(kTypeQ4K, 2048, 2048, 1).valid);
    assert(!estimate_kq_t26_hbm_traffic(kTypeQ4K, 2048, 255,  4).valid);
    assert(!estimate_kq_t26_hbm_traffic(99,       2048, 2048, 4).valid);

    double prev_total_red = 1.0;
    for (int t = kMinVerifyT; t <= kMaxVerifyT; ++t) {
        const KqT26TrafficReport r = estimate_kq_t26_hbm_traffic(kTypeQ4K, 8192, 2048, t);
        assert(r.valid);
        assert(r.weight_bytes == 8192ULL * 8ULL * static_cast<uint64_t>(kQ4KBlockBytes));
        assert(r.seq_t1_hbm_bytes > r.reuse_hbm_bytes);
        assert(r.saved_hbm_bytes == (r.seq_t1_hbm_bytes - r.reuse_hbm_bytes));
        assert(std::fabs(r.weight_reuse_factor - static_cast<double>(t)) < 1e-12);
        const double expected_saved_pct = (1.0 - 1.0 / static_cast<double>(t)) * 100.0;
        assert(std::fabs(r.weight_bw_saved_pct - expected_saved_pct) < 1e-9);
        assert(r.total_traffic_reduction_factor > prev_total_red);
        assert(r.total_traffic_reduction_factor < static_cast<double>(t));
        prev_total_red = r.total_traffic_reduction_factor;
    }

    const KqT26TrafficReport r6 = estimate_kq_t26_hbm_traffic(kTypeQ4K, 8192, 2048, 6);
    std::printf("PASS [traffic] T=6 Q4_K (8192x2048): weight_reuse=%.1fx, weight_bw_saved=%.2f%%, total_red=%.3fx\n",
                r6.weight_reuse_factor, r6.weight_bw_saved_pct, r6.total_traffic_reduction_factor);
}

void test_head2bit_encode_decode_dot_and_screen() {
    // Code-level exactness (including 0b10 negative-zero decode -> 0)
    assert(head2bit_encode_code(0.0f,  0.5f) == 0u);
    assert(head2bit_encode_code(0.49f, 0.5f) == 0u);
    assert(head2bit_encode_code(-0.49f, 0.5f) == 0u);
    assert(head2bit_encode_code(0.5f,  0.5f) == 1u);
    assert(head2bit_encode_code(-0.5f, 0.5f) == 3u);
    assert(head2bit_encode_code(1.0f, -0.1f) == 0u); // negative threshold prunes

    assert(head2bit_decode_code(0u) == 0);
    assert(head2bit_decode_code(1u) == 1);
    assert(head2bit_decode_code(2u) == 0);
    assert(head2bit_decode_code(3u) == -1);

    // Randomized pack16 / unpack16 / popc dot exactness across multiple words
    Rng rng;
    const float thr = 0.4f;
    for (int trial = 0; trial < 200; ++trial) {
        constexpr int kWords = 4;
        uint32_t qw[kWords];
        uint32_t kw[kWords];
        int32_t scalar_dot = 0;
        for (int w = 0; w < kWords; ++w) {
            float qf[kHead2BitCodesPerWord];
            float kf[kHead2BitCodesPerWord];
            for (int i = 0; i < kHead2BitCodesPerWord; ++i) {
                qf[i] = rng.next_signed_f32();
                kf[i] = rng.next_signed_f32();
            }
            qw[w] = head2bit_pack16(qf, kHead2BitCodesPerWord, thr);
            kw[w] = head2bit_pack16(kf, kHead2BitCodesPerWord, thr);

            int32_t qu[kHead2BitCodesPerWord];
            int32_t ku[kHead2BitCodesPerWord];
            head2bit_unpack16(qw[w], qu);
            head2bit_unpack16(kw[w], ku);
            int32_t word_ref = 0;
            for (int i = 0; i < kHead2BitCodesPerWord; ++i) {
                assert(qu[i] == head2bit_decode_code(head2bit_encode_code(qf[i], thr)));
                assert(ku[i] == head2bit_decode_code(head2bit_encode_code(kf[i], thr)));
                word_ref += qu[i] * ku[i];
            }
            assert(head2bit_dot_word(qw[w], kw[w]) == word_ref);
            scalar_dot += word_ref;
        }
        assert(head2bit_dot_words(qw, kw, kWords) == scalar_dot);
    }

    // Top-K exact screening with ties & multi-wave unaligned n_heads=37
    const int32_t scores[37] = {
        3, 10, 5, 5, -2, 8, 5, 1, 0, 12,
        4, 2, 5, -5, 9, 7, 6, 5, 1, 0,
        2, 3, 4, 5, 11, -1, 0, 2, 3, 4,
        1, 2, 6, 5, 8, 0, 2
    };
    uint32_t mask[2] = {0u, 0u};
    int32_t out_thr = 0;

    // Edge cases
    assert(head2bit_screen_heads_host(scores, 0, 5, mask, &out_thr) == 0);
    assert(head2bit_screen_heads_host(scores, 37, 0, mask, &out_thr) == 0);
    assert(mask[0] == 0u && mask[1] == 0u);
    assert(head2bit_screen_heads_host(scores, 37, 100, mask, &out_thr) == 37);
    assert(popcount_u32(mask[0]) + popcount_u32(mask[1]) == 37);

    // strict_exact_k = true (top 8)
    const int sel_exact = head2bit_screen_heads_host(scores, 37, 8, mask, &out_thr, true);
    assert(sel_exact == 8);
    assert(out_thr == 6);
    assert(popcount_u32(mask[0]) + popcount_u32(mask[1]) == 8);
    for (int h = 0; h < 37; ++h) {
        const bool bit = ((mask[h / 32] >> (h % 32)) & 1u) != 0u;
        if (scores[h] > out_thr) assert(bit);
        if (scores[h] < out_thr) assert(!bit);
    }

    // strict_exact_k = false (all heads with score >= threshold, includes ties at 6)
    const int sel_ties = head2bit_screen_heads_host(scores, 37, 8, mask, &out_thr, false);
    assert(sel_ties >= 8);
    assert(out_thr == 6);
    int expected_ge = 0;
    for (int h = 0; h < 37; ++h) {
        const bool bit = ((mask[h / 32] >> (h % 32)) & 1u) != 0u;
        assert(bit == (scores[h] >= out_thr));
        if (scores[h] >= out_thr) ++expected_ge;
    }
    assert(sel_ties == expected_ge);

    std::printf("PASS [head_2bit] encode/decode, popc dot exactness, Top-K screening (exact & tie-inclusive)\n");
}

}  // namespace

int main() {
    test_env_flag_default_and_cache();
    test_planner_and_bounds();
    test_kq_t26_zero_ulp_parity();
    test_hbm_traffic_calculator();
    test_head2bit_encode_decode_dot_and_screen();
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
