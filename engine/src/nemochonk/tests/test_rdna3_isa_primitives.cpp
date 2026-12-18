// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// Standalone C++20 host verification tests for Phase 8 shared RDNA3 (gfx1101)
// inline ISA primitives (`engine/src/kernels/hip/gfx1101_rdna3_isa_primitives.cuh`).

#include "gfx1101_rdna3_isa_primitives.cuh"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

using namespace strata::gfx1101::isa;

int g_tests_run = 0;
int g_tests_passed = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void run_test(const char* name, void (*fn)()) {
    const int before = g_failures;
    ++g_tests_run;
    fn();
    if (g_failures == before) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

int32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    const uint32_t u0 = static_cast<uint32_t>(static_cast<uint8_t>(b0));
    const uint32_t u1 = static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8u;
    const uint32_t u2 = static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16u;
    const uint32_t u3 = static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24u;
    return static_cast<int32_t>(u0 | u1 | u2 | u3);
}

// 1. Test 128-bit, 64-bit, 32-bit DLC loads and 128-bit MALL-cached load.
void test_global_loads_dlc_and_mall_cached() {
    alignas(16) const uint32_t words[4] = {
        0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u
    };

    const Load128 dlc128 = global_load_b128_dlc(words);
    check(dlc128.w0 == words[0], "b128_dlc w0 mismatch");
    check(dlc128.w1 == words[1], "b128_dlc w1 mismatch");
    check(dlc128.w2 == words[2], "b128_dlc w2 mismatch");
    check(dlc128.w3 == words[3], "b128_dlc w3 mismatch");

    const Load128 cached128 = global_load_b128_mall_cached(words);
    check(cached128 == dlc128, "b128_mall_cached must match b128_dlc payload");

    uint64_t expected64_lo = 0ULL;
    uint64_t expected64_hi = 0ULL;
    std::memcpy(&expected64_lo, &words[0], sizeof(uint64_t));
    std::memcpy(&expected64_hi, &words[2], sizeof(uint64_t));
    check(global_load_b64_dlc(&words[0]) == expected64_lo, "b64_dlc low 64b mismatch");
    check(global_load_b64_dlc(&words[2]) == expected64_hi, "b64_dlc high 64b mismatch");

    for (std::size_t i = 0; i < 4; ++i) {
        check(global_load_b32_dlc(&words[i]) == words[i], "b32_dlc word mismatch");
    }

    // Verify unaligned byte-offset host fallback safety (strict-aliasing & memcpy safe).
    alignas(16) uint8_t unaligned_buf[24]{};
    for (std::size_t i = 0; i < sizeof(unaligned_buf); ++i) {
        unaligned_buf[i] = static_cast<uint8_t>(i * 7u + 3u);
    }
    Load128 expected_u128{};
    std::memcpy(&expected_u128, unaligned_buf + 3, sizeof(Load128));
    check(global_load_b128_dlc(unaligned_buf + 3) == expected_u128,
          "b128_dlc unaligned host fallback mismatch");
    check(global_load_b128_mall_cached(unaligned_buf + 3) == expected_u128,
          "b128_mall_cached unaligned host fallback mismatch");
    uint64_t expected_u64 = 0ULL;
    std::memcpy(&expected_u64, unaligned_buf + 5, sizeof(uint64_t));
    check(global_load_b64_dlc(unaligned_buf + 5) == expected_u64,
          "b64_dlc unaligned host fallback mismatch");
    uint32_t expected_u32 = 0U;
    std::memcpy(&expected_u32, unaligned_buf + 1, sizeof(uint32_t));
    check(global_load_b32_dlc(unaligned_buf + 1) == expected_u32,
          "b32_dlc unaligned host fallback mismatch");
}

// 2. Test all compile-time waitcnt_vmcnt<0..4> and waitcnt_lgkmcnt<0..2> instantiations.
void test_waitcnt_compile_time_instantiations() {
    waitcnt_vmcnt<0>();
    waitcnt_vmcnt<1>();
    waitcnt_vmcnt<2>();
    waitcnt_vmcnt<3>();
    waitcnt_vmcnt<4>();

    waitcnt_lgkmcnt<0>();
    waitcnt_lgkmcnt<1>();
    waitcnt_lgkmcnt<2>();

    // Compile-time instantiation check (no tautological non-null pointer assertions).
    static_assert(noexcept(waitcnt_vmcnt<0>()), "waitcnt_vmcnt must be noexcept");
    static_assert(noexcept(waitcnt_lgkmcnt<0>()), "waitcnt_lgkmcnt must be noexcept");
}

// 3. Test Wave32 DPP sum reduction host scalar fallback and 32-lane butterfly parity.
void test_wave32_dpp_sum_f32_parity() {
    // Scalar host fallback is identity.
    check(rdna3_wave32_dpp_sum_f32(3.25f) == 3.25f, "scalar host fallback must return input");
    check(rdna3_wave32_dpp_sum_f32(-7.5f) == -7.5f, "scalar host fallback negative value");

    // Exact integer-valued FP32 lanes: sum_{i=0..31} (i + 1) = 528.0f.
    std::array<float, kWaveSize> seq{};
    double ref_sum = 0.0;
    for (std::size_t i = 0; i < kWaveSize; ++i) {
        seq[i] = static_cast<float>(i + 1u);
        ref_sum += static_cast<double>(seq[i]);
    }
    const auto reduced_seq = rdna3_wave32_dpp_sum_f32_emulated(seq);
    for (std::size_t i = 0; i < kWaveSize; ++i) {
        check(reduced_seq[i] == 528.0f, "all 32 lanes must equal exact sum 528.0f");
    }
    check(rdna3_wave32_dpp_sum_f32(seq) == static_cast<float>(ref_sum),
          "convenience wave sum mismatch on sequence");

    // Signed mixed-magnitude lanes: verify all lanes agree and match FP64 reference.
    std::array<float, kWaveSize> mixed{};
    double mixed_ref = 0.0;
    for (std::size_t i = 0; i < kWaveSize; ++i) {
        const float sign = ((i & 1u) == 0u) ? 1.0f : -1.0f;
        mixed[i] = sign * (0.125f * static_cast<float>(i + 1u) + 0.03125f * static_cast<float>(i * i));
        mixed_ref += static_cast<double>(mixed[i]);
    }
    const auto reduced_mixed = rdna3_wave32_dpp_sum_f32_emulated(mixed);
    for (std::size_t i = 0; i < kWaveSize; ++i) {
        const double err = std::fabs(static_cast<double>(reduced_mixed[i]) - mixed_ref);
        check(err <= 1e-5, "Wave32 DPP butterfly sum must match FP64 reference within 1e-5");
        check(reduced_mixed[i] == reduced_mixed[0],
              "all 32 lanes in full butterfly reduction must produce identical value");
    }

    // P1: NaN, +Inf, -Inf, and -0.0f propagation across all 32 lanes.
    std::array<float, kWaveSize> neg_zeros{};
    neg_zeros.fill(-0.0f);
    const auto rz = rdna3_wave32_dpp_sum_f32_emulated(neg_zeros);
    check(rz[0] == 0.0f && std::signbit(rz[0]), "all -0.0f lanes must sum to -0.0f");

    std::array<float, kWaveSize> with_nan = seq;
    with_nan[17] = std::numeric_limits<float>::quiet_NaN();
    const auto rn = rdna3_wave32_dpp_sum_f32_emulated(with_nan);
    for (std::size_t i = 0; i < kWaveSize; ++i) {
        check(std::isnan(rn[i]), "single NaN lane must propagate NaN to all 32 lanes");
    }

    std::array<float, kWaveSize> with_pinf = seq;
    with_pinf[5] = std::numeric_limits<float>::infinity();
    const auto rp = rdna3_wave32_dpp_sum_f32_emulated(with_pinf);
    check(std::isinf(rp[0]) && rp[0] > 0.0f, "+Inf lane must propagate +Inf");

    std::array<float, kWaveSize> with_both_inf = seq;
    with_both_inf[0] = std::numeric_limits<float>::infinity();
    with_both_inf[31] = -std::numeric_limits<float>::infinity();
    const auto rbi = rdna3_wave32_dpp_sum_f32_emulated(with_both_inf);
    check(std::isnan(rbi[0]), "+Inf + -Inf across lanes must produce NaN");
}

// 4. Test rdna3_sudot4_safe exact signed 4xINT8 dot product + accumulator.
void test_rdna3_sudot4_safe_exact() {
    // Basic positive/negative mixed dot product:
    // (10 * -3) + (-20 * 4) + (127 * 2) + (-128 * -1) = -30 - 80 + 254 + 128 = 272
    const int32_t a1 = pack_i8x4(10, -20, 127, -128);
    const int32_t b1 = pack_i8x4(-3, 4, 2, -1);
    check(rdna3_sudot4_safe(a1, b1, 0) == 272, "sudot4 mixed signed dot product mismatch");
    check(rdna3_sudot4_safe(a1, b1, 1000) == 1272, "sudot4 positive accumulator mismatch");
    check(rdna3_sudot4_safe(a1, b1, -500) == -228, "sudot4 negative accumulator mismatch");

    // Extreme corner cases: (-128)*(-128)*4 = 65536; (-128)*(127)*4 = -65024.
    const int32_t all_min = pack_i8x4(-128, -128, -128, -128);
    const int32_t all_max = pack_i8x4(127, 127, 127, 127);
    check(rdna3_sudot4_safe(all_min, all_min, 0) == 65536, "sudot4 (-128)*(-128)*4 mismatch");
    check(rdna3_sudot4_safe(all_min, all_max, 0) == -65024, "sudot4 (-128)*(127)*4 mismatch");
    check(rdna3_sudot4_safe(all_max, all_max, 0) == 64516, "sudot4 (127)*(127)*4 mismatch");

    // Zero inputs leave accumulator unchanged.
    check(rdna3_sudot4_safe(0, all_min, -42) == -42, "sudot4 zero-a must preserve acc");
    check(rdna3_sudot4_safe(all_max, 0, 99) == 99, "sudot4 zero-b must preserve acc");

    // Deterministic sweep over 256 packed pairs vs naive int8 reference.
    uint32_t rng = 0xCAFEBABEu;
    for (int iter = 0; iter < 256; ++iter) {
        rng = rng * 1664525u + 1013904223u;
        const int32_t pa = static_cast<int32_t>(rng);
        rng = rng * 1664525u + 1013904223u;
        const int32_t pb = static_cast<int32_t>(rng);
        const int32_t acc = (iter - 128) * 17;

        int32_t ref = acc;
        for (unsigned int k = 0u; k < 4u; ++k) {
            const int8_t sa = static_cast<int8_t>((static_cast<uint32_t>(pa) >> (k * 8u)) & 0xffu);
            const int8_t sb = static_cast<int8_t>((static_cast<uint32_t>(pb) >> (k * 8u)) & 0xffu);
            ref += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
        }
        check(rdna3_sudot4_safe(pa, pb, acc) == ref, "sudot4 sweep mismatch vs reference");
    }

    // P1: Exact INT32_MAX and INT32_MIN accumulator boundaries (no signed overflow).
    const int32_t ones = pack_i8x4(1, 1, 1, 1);
    const int32_t neg_ones = pack_i8x4(-1, -1, -1, -1);
    check(rdna3_sudot4_safe(ones, ones, std::numeric_limits<int32_t>::max() - 4) ==
              std::numeric_limits<int32_t>::max(),
          "sudot4 exact INT32_MAX boundary mismatch");
    check(rdna3_sudot4_safe(ones, neg_ones, std::numeric_limits<int32_t>::min() + 4) ==
              std::numeric_limits<int32_t>::min(),
          "sudot4 exact INT32_MIN boundary mismatch");
}

// 5. Test MXFP4 E2M1 pair unpack exhaustively over all 256 possible packed bytes.
void test_rdna3_unpack_e2m1_pair_exhaustive() {
    constexpr float kExpected[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };

    for (unsigned int byte_val = 0u; byte_val < 256u; ++byte_val) {
        float lo = 0.0f;
        float hi = 0.0f;
        rdna3_unpack_e2m1_pair_f32(static_cast<uint8_t>(byte_val), lo, hi);

        const unsigned int lo_nib = byte_val & 0x0Fu;
        const unsigned int hi_nib = (byte_val >> 4u) & 0x0Fu;

        // Bit-exact comparison (distinguishes +0.0f vs -0.0f as well).
        check(std::bit_cast<uint32_t>(lo) == std::bit_cast<uint32_t>(kExpected[lo_nib]),
              "MXFP4 E2M1 lo nibble bit-exact mismatch");
        check(std::bit_cast<uint32_t>(hi) == std::bit_cast<uint32_t>(kExpected[hi_nib]),
              "MXFP4 E2M1 hi nibble bit-exact mismatch");
    }

    // Constexpr evaluation check.
    constexpr auto unpack_pair = [](uint8_t b) constexpr -> std::array<float, 2> {
        float a = 0.0f;
        float c = 0.0f;
        rdna3_unpack_e2m1_pair_f32(b, a, c);
        return {a, c};
    };
    constexpr auto pair_val = unpack_pair(0xF7u);  // lo=7 (+6.0f), hi=15 (-6.0f)
    static_assert(pair_val[0] == 6.0f && pair_val[1] == -6.0f,
                  "constexpr E2M1 unpack must work at compile time");
    check(pair_val[0] == 6.0f && pair_val[1] == -6.0f, "constexpr E2M1 runtime check");
}

// 6. Test MALL 64 MiB residency policy classification.
void test_rdna3_mall_residency_policy() {
    // Cold routed MoE experts ALWAYS bypass MALL regardless of size.
    check(rdna3_mall_residency_policy(0u, true) == LoadCacheHint::kDlcBypassMall,
          "cold expert (0 B) must bypass MALL");
    check(rdna3_mall_residency_policy(4096u, true) == LoadCacheHint::kDlcBypassMall,
          "cold expert (4 KiB) must bypass MALL");
    check(rdna3_mall_residency_policy(16ULL * 1024ULL * 1024ULL, true) ==
              LoadCacheHint::kDlcBypassMall,
          "cold expert (16 MiB) must bypass MALL");
    check(rdna3_mall_residency_policy(128ULL * 1024ULL * 1024ULL, true) ==
              LoadCacheHint::kDlcBypassMall,
          "cold expert (128 MiB) must bypass MALL");

    // Hot non-cold tensors fitting inside 64 MiB MALL stay MALL-resident.
    check(rdna3_mall_residency_policy(0u, false) == LoadCacheHint::kMallResident,
          "hot tensor (0 B) must be MALL-resident");
    check(rdna3_mall_residency_policy(2ULL * 1024ULL * 1024ULL, false) ==
              LoadCacheHint::kMallResident,
          "hot router / GDP state (2 MiB) must be MALL-resident");
    // FR-Spec 48K draft head (~56.6 MiB < 64 MiB MALL) must remain MALL-resident.
    check(rdna3_mall_residency_policy(56ULL * 1024ULL * 1024ULL, false) ==
              LoadCacheHint::kMallResident,
          "hot FR-Spec draft head (56 MiB < 64 MiB) must be MALL-resident");
    check(rdna3_mall_residency_policy(kMallCapacityBytes, false) ==
              LoadCacheHint::kMallResident,
          "hot tensor at exact 64 MiB boundary must be MALL-resident");

    // Oversized non-cold tensors exceeding 64 MiB MALL bypass MALL to prevent thrashing.
    check(rdna3_mall_residency_policy(kMallCapacityBytes + 1u, false) ==
              LoadCacheHint::kDlcBypassMall,
          "tensor > 64 MiB must bypass MALL");
    check(rdna3_mall_residency_policy(256ULL * 1024ULL * 1024ULL, false) ==
              LoadCacheHint::kDlcBypassMall,
          "large 256 MiB tensor must bypass MALL");

    // Constexpr evaluation check.
    static_assert(rdna3_mall_residency_policy(1024u, true) == LoadCacheHint::kDlcBypassMall,
                  "constexpr cold expert policy");
    static_assert(rdna3_mall_residency_policy(1024u, false) == LoadCacheHint::kMallResident,
                  "constexpr hot tensor policy");
}

}  // namespace

int main() {
    run_test("global_loads_dlc_and_mall_cached", test_global_loads_dlc_and_mall_cached);
    run_test("waitcnt_compile_time_instantiations", test_waitcnt_compile_time_instantiations);
    run_test("wave32_dpp_sum_f32_parity", test_wave32_dpp_sum_f32_parity);
    run_test("rdna3_sudot4_safe_exact", test_rdna3_sudot4_safe_exact);
    run_test("rdna3_unpack_e2m1_pair_exhaustive", test_rdna3_unpack_e2m1_pair_exhaustive);
    run_test("rdna3_mall_residency_policy", test_rdna3_mall_residency_policy);

    std::printf("\nSummary: %d/%d tests passed (%d failures)\n",
                g_tests_passed, g_tests_run, g_failures);
    return (g_failures == 0 && g_tests_passed == g_tests_run) ? 0 : 1;
}
