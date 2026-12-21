// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w11_lds_only_barrier_shuf_t.cpp
// Unit tests for Wave 11 Track 6:
//   rdna3_w11_lds_only_barrier_shuf_t_gfx1101.hpp
//
// Verifies:
//   1. Default-ON env gate STRATA_W11_LDS_ONLY_BARRIER_SHUF_T ("0" disables).
//   2. LDS reduction: 24883 B (24.3 KiB) -> 16589 B (16.2 KiB), 33.3% cut,
//      <= 16.5 KiB per WG, occupancy 2 -> 3 WGs/CU on gfx1101.
//   3. Direct Q8 KV expand exact numerical parity (0.0 error vs staged expand).
//   4. Pure Wave32 CH=4 (K=2048) shuffle transpose & T=1 warp-shuffle reduction
//      bit-exact parity with 0 B LDS transpose scratch.

#include "rdna3_w11_lds_only_barrier_shuf_t_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace w11 = strata::kernels::w11_lds_only_barrier_shuf_t;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

// Reference staged Q8 KV expand (copies codes & scales into intermediate LDS-like
// staging buffers before dequantizing into dec).
static void staged_q8_kv_expand_ref(
    const int8_t* codes,
    const float* scales,
    float* dec,
    int num_rows,
    int num_blocks,
    int block_size) {
    const std::size_t total_codes =
        static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(num_blocks * block_size);
    const std::size_t total_scales =
        static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(num_blocks);

    std::vector<int8_t> lds_codes(total_codes);
    std::vector<float> lds_scales(total_scales);
    std::memcpy(lds_codes.data(), codes, total_codes * sizeof(int8_t));
    std::memcpy(lds_scales.data(), scales, total_scales * sizeof(float));

    const int row_elems = num_blocks * block_size;
    for (int r = 0; r < num_rows; ++r) {
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(row_elems);
        const std::size_t scale_row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(num_blocks);
        for (int b = 0; b < num_blocks; ++b) {
            const float s = lds_scales[scale_row_off + static_cast<std::size_t>(b)];
            const std::size_t base = row_off + static_cast<std::size_t>(b * block_size);
            for (int i = 0; i < block_size; ++i) {
                dec[base + static_cast<std::size_t>(i)] =
                    static_cast<float>(lds_codes[base + static_cast<std::size_t>(i)]) * s;
            }
        }
    }
}

static void ref_transpose_ch4(const float* src_ch_major, float* dst_k_major, int k_len) {
    for (int k = 0; k < k_len; ++k) {
        for (int c = 0; c < w11::kChannelsCh4; ++c) {
            dst_k_major[static_cast<std::size_t>(k) * w11::kChannelsCh4 + static_cast<std::size_t>(c)] =
                src_ch_major[static_cast<std::size_t>(c) * static_cast<std::size_t>(k_len) +
                             static_cast<std::size_t>(k)];
        }
    }
}

static float ref_t1_reduce_butterfly(const float* values, int k_len) {
    std::array<float, w11::kWaveSize> acc{};
    for (int i = 0; i < k_len; ++i) {
        acc[static_cast<std::size_t>(i & (w11::kWaveSize - 1))] += values[i];
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        std::array<float, w11::kWaveSize> next{};
        for (int lane = 0; lane < w11::kWaveSize; ++lane) {
            next[static_cast<std::size_t>(lane)] =
                acc[static_cast<std::size_t>(lane)] +
                acc[static_cast<std::size_t>(lane ^ mask)];
        }
        acc = next;
    }
    return acc[0];
}

static void test_env_gate() {
    ::unsetenv("STRATA_W11_LDS_ONLY_BARRIER_SHUF_T");
    check(w11::env_enabled(), "env_gate unset defaults ON");

    ::setenv("STRATA_W11_LDS_ONLY_BARRIER_SHUF_T", "", 1);
    check(w11::env_enabled(), "env_gate empty defaults ON");

    ::setenv("STRATA_W11_LDS_ONLY_BARRIER_SHUF_T", "1", 1);
    check(w11::env_enabled(), "env_gate '1' is ON");

    ::setenv("STRATA_W11_LDS_ONLY_BARRIER_SHUF_T", "0", 1);
    check(!w11::env_enabled(), "env_gate '0' disables");

    ::setenv("STRATA_W11_LDS_ONLY_BARRIER_SHUF_T", "01", 1);
    check(w11::env_enabled(), "env_gate '01' stays ON");

    ::unsetenv("STRATA_W11_LDS_ONLY_BARRIER_SHUF_T");
}

static void test_lds_budget_and_occupancy() {
    check(w11::kStagedQ8KvLdsBytes == 24883u, "staged LDS == 24883 B");
    check(w11::kDirectQ8KvLdsBytes == 16589u, "direct LDS == 16589 B");
    check(w11::kQ8KvLdsSavedBytes == 8294u, "saved LDS == 8294 B");
    check(std::fabs(w11::kStagedQ8KvLdsKiB - 24.3) < 0.01, "staged LDS ~= 24.3 KiB");
    check(std::fabs(w11::kDirectQ8KvLdsKiB - 16.2) < 0.01, "direct LDS ~= 16.2 KiB");
    check(std::fabs(w11::kQ8KvLdsReductionPct - 33.332) < 0.05, "LDS reduction ~= 33.3%");
    check(w11::kDirectQ8KvLdsBytes <= w11::kLdsTargetMaxBytes, "direct LDS <= 16.5 KiB per WG");
    check(w11::kStagedWgsPerCu == 2u, "staged occupancy == 2 WGs/CU");
    check(w11::kDirectWgsPerCu == 3u, "direct occupancy == 3 WGs/CU");
    check(w11::q8_kv_lds_bytes(true) == 16589u, "q8_kv_lds_bytes(true)");
    check(w11::q8_kv_lds_bytes(false) == 24883u, "q8_kv_lds_bytes(false)");
    check(w11::q8_kv_wgs_per_cu(true) == 3u, "q8_kv_wgs_per_cu(true)");
    check(w11::q8_kv_wgs_per_cu(false) == 2u, "q8_kv_wgs_per_cu(false)");
    check(!w11::barrier_drains_vmcnt(), "LDS-only barrier does not drain vmcnt");
    check(w11::kShuffleTransposeLdsBytes == 0u, "transpose LDS scratch == 0 B");
    check(w11::kT1ReduceLdsBytes == 0u, "T=1 reduce LDS scratch == 0 B");
    check(w11::kScratchBytes == 0u, "overall scratch == 0 B");

    const auto cfg = w11::make_direct_q8_kv_config(16, 64, 32);
    check(cfg.lds_bytes == 16589u && cfg.wgs_per_cu == 3u, "make_direct_q8_kv_config");

    // Host fallback call smoke test.
    w11::rdna3_lds_only_barrier();
    check(true, "rdna3_lds_only_barrier host fallback");
}

static void test_direct_q8_kv_expand_parity() {
    std::mt19937 rng(20261106u);
    std::uniform_int_distribution<int> code_dist(-127, 127);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.25f);

    const int cases[][3] = {
        {1, 1, 32},
        {8, 16, 32},
        {32, 64, 32},   // K=2048 per row
    };

    double max_abs_err = 0.0;
    bool all_bit_exact = true;

    for (const auto& c : cases) {
        const int rows = c[0];
        const int blocks = c[1];
        const int bs = c[2];
        const std::size_t n_codes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(blocks * bs);
        const std::size_t n_scales = static_cast<std::size_t>(rows) * static_cast<std::size_t>(blocks);

        std::vector<int8_t> codes(n_codes);
        std::vector<float> scales(n_scales);
        std::vector<float> dec_direct(n_codes, 0.0f);
        std::vector<float> dec_staged(n_codes, 0.0f);

        for (std::size_t i = 0; i < n_codes; ++i) {
            codes[i] = static_cast<int8_t>(code_dist(rng));
        }
        for (std::size_t i = 0; i < n_scales; ++i) {
            scales[i] = scale_dist(rng);
        }

        w11::direct_q8_kv_expand(codes.data(), scales.data(), dec_direct.data(), rows, blocks, bs);
        staged_q8_kv_expand_ref(codes.data(), scales.data(), dec_staged.data(), rows, blocks, bs);

        for (std::size_t i = 0; i < n_codes; ++i) {
            const double diff = std::fabs(static_cast<double>(dec_direct[i]) - static_cast<double>(dec_staged[i]));
            if (diff > max_abs_err) max_abs_err = diff;
            if (std::memcmp(&dec_direct[i], &dec_staged[i], sizeof(float)) != 0) {
                all_bit_exact = false;
            }
        }

        // Verify per-element helper matches.
        for (int r = 0; r < rows; ++r) {
            const int b = r % blocks;
            const int e = (r * 7) % bs;
            const float got = w11::direct_q8_kv_expand_elem(codes.data(), scales.data(), r, b, e, blocks, bs);
            const std::size_t idx =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(blocks * bs) +
                static_cast<std::size_t>(b * bs + e);
            if (std::memcmp(&got, &dec_staged[idx], sizeof(float)) != 0) {
                all_bit_exact = false;
            }
        }
    }

    check(max_abs_err == 0.0, "direct_q8_kv_expand max_abs_err == 0.0");
    check(all_bit_exact, "direct_q8_kv_expand bit-exact vs staged expand");
    std::printf("[METRIC] direct_q8_kv_expand max_abs_err=%.17g bit_exact=%s\n",
                max_abs_err, all_bit_exact ? "true" : "false");
}

static void test_wave32_shuffle_transpose_and_t1_reduce() {
    std::mt19937 rng(0x7D175EE9u);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    // Check ds_swizzle_b32 XOR offset encoding.
    check(w11::encode_ds_swizzle_xor_offset(1u) == static_cast<uint16_t>(0x001Fu | (1u << 10u)),
          "ds_swizzle_b32 xor=1 encoding");
    check(w11::encode_ds_swizzle_xor_offset(2u) == static_cast<uint16_t>(0x001Fu | (2u << 10u)),
          "ds_swizzle_b32 xor=2 encoding");
    check(w11::encode_ds_swizzle_xor_offset(16u) == static_cast<uint16_t>(0x001Fu | (16u << 10u)),
          "ds_swizzle_b32 xor=16 encoding");

    // CH=4 transpose for K=2048 (primary) plus unaligned tail K=37.
    const int k_sizes[] = {w11::kDefaultTransposeK, 37, 4, 1};
    bool transpose_bit_exact = true;
    for (int k_len : k_sizes) {
        const std::size_t total = static_cast<std::size_t>(w11::kChannelsCh4) * static_cast<std::size_t>(k_len);
        std::vector<float> src(total);
        std::vector<float> dst_shuf(total, 0.0f);
        std::vector<float> dst_ref(total, 0.0f);
        for (std::size_t i = 0; i < total; ++i) {
            src[i] = dist(rng);
        }
        w11::wave32_shuffle_transpose_ch4(src.data(), dst_shuf.data(), k_len);
        ref_transpose_ch4(src.data(), dst_ref.data(), k_len);

        if (std::memcmp(dst_shuf.data(), dst_ref.data(), total * sizeof(float)) != 0) {
            transpose_bit_exact = false;
        }
    }
    check(transpose_bit_exact, "wave32_shuffle_transpose_ch4 bit-exact parity (K=2048,37,4,1)");

    // T=1 warp-shuffle butterfly reduction bit-exact parity.
    bool reduce_bit_exact = true;
    double max_reduce_err = 0.0;
    for (int k_len : k_sizes) {
        std::vector<float> vals(static_cast<std::size_t>(k_len));
        for (int i = 0; i < k_len; ++i) {
            vals[static_cast<std::size_t>(i)] = dist(rng);
        }
        const float got = w11::wave32_t1_warp_reduce(vals.data(), k_len);
        const float ref = ref_t1_reduce_butterfly(vals.data(), k_len);
        const double diff = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
        if (diff > max_reduce_err) max_reduce_err = diff;
        if (std::memcmp(&got, &ref, sizeof(float)) != 0) {
            reduce_bit_exact = false;
        }
    }
    check(reduce_bit_exact, "wave32_t1_warp_reduce bit-exact parity");
    check(max_reduce_err == 0.0, "wave32_t1_warp_reduce max_err == 0.0");

    std::printf("[METRIC] wave32_transpose_ch4 K=%d bit_exact=%s lds_scratch_B=%zu\n",
                w11::kDefaultTransposeK,
                transpose_bit_exact ? "true" : "false",
                w11::kShuffleTransposeLdsBytes);
    std::printf("[METRIC] wave32_t1_warp_reduce max_err=%.17g bit_exact=%s lds_scratch_B=%zu\n",
                max_reduce_err,
                reduce_bit_exact ? "true" : "false",
                w11::kT1ReduceLdsBytes);
}

int main() {
    test_env_gate();
    test_lds_budget_and_occupancy();
    test_direct_q8_kv_expand_parity();
    test_wave32_shuffle_transpose_and_t1_reduce();

    std::printf("[METRIC] q8_kv_lds staged=%zuB(%.1fKiB,%zuWGs/CU) direct=%zuB(%.1fKiB,%zuWGs/CU) saved=%zuB(%.2f%%)\n",
                w11::kStagedQ8KvLdsBytes, w11::kStagedQ8KvLdsKiB, w11::kStagedWgsPerCu,
                w11::kDirectQ8KvLdsBytes, w11::kDirectQ8KvLdsKiB, w11::kDirectWgsPerCu,
                w11::kQ8KvLdsSavedBytes, w11::kQ8KvLdsReductionPct);
    std::printf("[SUMMARY] passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
