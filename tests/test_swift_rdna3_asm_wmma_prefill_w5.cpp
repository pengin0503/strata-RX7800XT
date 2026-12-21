// Host unit test for Track 5 (Session 11 Part 19 — 10-Parallel Wave 5)
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/prefill tests/test_swift_rdna3_asm_wmma_prefill_w5.cpp -o /tmp/test_w5_t5 && /tmp/test_w5_t5 && rm -f /tmp/test_w5_t5

#include "swift_rdna3_asm_wmma_prefill_w5_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>

using namespace strata::prefill::wmma_asm_w5;

namespace {

void test_env_default_on_and_kill_switch() {
    assert(parse_swift_asm_wmma_pf_w5_env(nullptr));
    assert(parse_swift_asm_wmma_pf_w5_env(""));
    assert(parse_swift_asm_wmma_pf_w5_env("1"));
    assert(parse_swift_asm_wmma_pf_w5_env("true"));
    assert(parse_swift_asm_wmma_pf_w5_env("01"));
    assert(!parse_swift_asm_wmma_pf_w5_env("0"));

    unsetenv("STRATA_SWIFT_ASM_WMMA_PF_W5");
    assert(swift_asm_wmma_pf_w5_enabled_uncached());
    assert(swift_asm_wmma_pf_w5_enabled());  // default-ON cached value

    setenv("STRATA_SWIFT_ASM_WMMA_PF_W5", "0", 1);
    assert(!swift_asm_wmma_pf_w5_enabled_uncached());

    setenv("STRATA_SWIFT_ASM_WMMA_PF_W5", "1", 1);
    assert(swift_asm_wmma_pf_w5_enabled_uncached());

    unsetenv("STRATA_SWIFT_ASM_WMMA_PF_W5");
    std::printf("[PASS] STRATA_SWIFT_ASM_WMMA_PF_W5 default=1 & \"0\" kill-switch\n");
}

void test_wmma_f16_tile_parity() {
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::array<uint16_t, kWmmaTileElems> a{};
    std::array<uint16_t, kWmmaTileElems> b{};
    std::array<float, kWmmaTileElems> c_init{};

    for (int i = 0; i < kWmmaTileElems; ++i) {
        a[i] = f32_to_fp16_bits(dist(rng));
        b[i] = f32_to_fp16_bits(dist(rng));
        c_init[i] = dist(rng);
    }

    for (bool b_col_major : {false, true}) {
        std::array<float, kWmmaTileElems> c_out = c_init;
        std::array<float, kWmmaTileElems> c_ref = c_init;

        wmma_f32_16x16x16_f16_tile_ref(a.data(), b.data(), c_out.data(), b_col_major);

        // Naive triple-loop GEMM reference.
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 16; ++n) {
                float sum = c_ref[m * 16 + n];
                for (int k = 0; k < 16; ++k) {
                    const float av = fp16_bits_to_f32(a[m * 16 + k]);
                    const float bv = fp16_bits_to_f32(b_col_major ? b[n * 16 + k] : b[k * 16 + n]);
                    sum += av * bv;
                }
                c_ref[m * 16 + n] = sum;
            }
        }

        for (int i = 0; i < kWmmaTileElems; ++i) {
            assert(std::memcmp(&c_out[i], &c_ref[i], sizeof(float)) == 0);
        }
    }
    std::printf("[PASS] WMMA 16x16x16 FP16 tile exact parity (row & col major B)\n");
}

void test_wmma_iu8_tile_parity_and_clamp() {
    std::mt19937 rng(20261222u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int32_t> acc_dist(-1000, 1000);

    std::array<uint8_t, kWmmaTileElems> a{};
    std::array<uint8_t, kWmmaTileElems> b{};
    std::array<int32_t, kWmmaTileElems> c_init{};

    for (int i = 0; i < kWmmaTileElems; ++i) {
        a[i] = static_cast<uint8_t>(byte_dist(rng));
        b[i] = static_cast<uint8_t>(byte_dist(rng));
        c_init[i] = acc_dist(rng);
    }

    for (bool a_signed : {false, true}) {
        for (bool b_signed : {false, true}) {
            for (bool b_col_major : {false, true}) {
                std::array<int32_t, kWmmaTileElems> c_out = c_init;
                std::array<int32_t, kWmmaTileElems> c_ref = c_init;

                wmma_i32_16x16x16_iu8_tile_ref(
                    a.data(), b.data(), c_out.data(), a_signed, b_signed, false, b_col_major);

                for (int m = 0; m < 16; ++m) {
                    for (int n = 0; n < 16; ++n) {
                        int64_t sum = c_ref[m * 16 + n];
                        for (int k = 0; k < 16; ++k) {
                            const uint8_t ra = a[m * 16 + k];
                            const uint8_t rb = b[b_col_major ? (n * 16 + k) : (k * 16 + n)];
                            const int32_t va = a_signed ? static_cast<int32_t>(static_cast<int8_t>(ra))
                                                        : static_cast<int32_t>(ra);
                            const int32_t vb = b_signed ? static_cast<int32_t>(static_cast<int8_t>(rb))
                                                        : static_cast<int32_t>(rb);
                            sum += static_cast<int64_t>(va) * static_cast<int64_t>(vb);
                        }
                        c_ref[m * 16 + n] = static_cast<int32_t>(sum);
                    }
                }

                for (int i = 0; i < kWmmaTileElems; ++i) {
                    assert(c_out[i] == c_ref[i]);
                }
            }
        }
    }

    // Saturation clamp verification (clamp=true) for positive and negative overflow.
    std::array<uint8_t, kWmmaTileElems> a_max{};
    std::array<uint8_t, kWmmaTileElems> b_max{};
    a_max.fill(127u);
    b_max.fill(127u);
    std::array<int32_t, kWmmaTileElems> c_hi{};
    c_hi.fill(std::numeric_limits<int32_t>::max() - 10);
    wmma_i32_16x16x16_iu8_tile_ref(a_max.data(), b_max.data(), c_hi.data(), true, true, true, false);
    for (int i = 0; i < kWmmaTileElems; ++i) {
        assert(c_hi[i] == std::numeric_limits<int32_t>::max());
    }

    std::array<uint8_t, kWmmaTileElems> a_neg{};
    a_neg.fill(static_cast<uint8_t>(static_cast<int8_t>(-128)));
    std::array<int32_t, kWmmaTileElems> c_lo{};
    c_lo.fill(std::numeric_limits<int32_t>::min() + 10);
    wmma_i32_16x16x16_iu8_tile_ref(a_neg.data(), b_max.data(), c_lo.data(), true, true, true, false);
    for (int i = 0; i < kWmmaTileElems; ++i) {
        assert(c_lo[i] == std::numeric_limits<int32_t>::min());
    }

    std::printf("[PASS] WMMA 16x16x16 INT8/UINT8 tile exact parity & saturation clamp\n");
}

template <uint32_t Mask>
void check_ds_swizzle_mask() {
    static_assert(ds_swizzle_xor_offset_b32<Mask>() == (0x8000u | (Mask << 10) | 0x1Fu));

    std::array<uint32_t, kWaveSize> lane_vals{};
    for (uint32_t lane = 0; lane < static_cast<uint32_t>(kWaveSize); ++lane) {
        lane_vals[lane] = 0x1000u + lane;
        // Host single-lane fallback returns input unchanged.
        assert(rdna3_ds_swizzle_xor_b32<Mask>(lane_vals[lane]) == lane_vals[lane]);
    }

    const auto swapped = rdna3_ds_swizzle_xor_b32_wave_ref<Mask>(lane_vals);
    for (uint32_t lane = 0; lane < static_cast<uint32_t>(kWaveSize); ++lane) {
        assert(swapped[lane] == lane_vals[lane ^ Mask]);
    }
    // XOR butterfly is an involution: applying twice restores original order.
    const auto restored = rdna3_ds_swizzle_xor_b32_wave_ref<Mask>(swapped);
    assert(restored == lane_vals);
}

void test_ds_swizzle_xor_transpose() {
    check_ds_swizzle_mask<0u>();
    check_ds_swizzle_mask<1u>();
    check_ds_swizzle_mask<2u>();
    check_ds_swizzle_mask<4u>();
    check_ds_swizzle_mask<8u>();
    check_ds_swizzle_mask<16u>();
    check_ds_swizzle_mask<31u>();
    std::printf("[PASS] ds_swizzle_b32 BitMode XOR transpose exactness & involution\n");
}

void test_pk_fma_f16_parity() {
    std::mt19937 rng(20261223u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    for (int i = 0; i < 1024; ++i) {
        const uint16_t a_lo = f32_to_fp16_bits(dist(rng));
        const uint16_t a_hi = f32_to_fp16_bits(dist(rng));
        const uint16_t b_lo = f32_to_fp16_bits(dist(rng));
        const uint16_t b_hi = f32_to_fp16_bits(dist(rng));
        const uint16_t c_lo = f32_to_fp16_bits(dist(rng));
        const uint16_t c_hi = f32_to_fp16_bits(dist(rng));

        const uint32_t packed = rdna3_pk_fma_f16(
            pack_f16x2(a_lo, a_hi),
            pack_f16x2(b_lo, b_hi),
            pack_f16x2(c_lo, c_hi));

        const uint16_t exp_lo = f32_to_fp16_bits(
            std::fma(fp16_bits_to_f32(a_lo), fp16_bits_to_f32(b_lo), fp16_bits_to_f32(c_lo)));
        const uint16_t exp_hi = f32_to_fp16_bits(
            std::fma(fp16_bits_to_f32(a_hi), fp16_bits_to_f32(b_hi), fp16_bits_to_f32(c_hi)));

        assert(unpack_f16x2_lo(packed) == exp_lo);
        assert(unpack_f16x2_hi(packed) == exp_hi);
    }

    // Exact deterministic epilogue check: (2.0 * -1.5 + 0.5 = -2.5, 3.0 * 0.25 + 1.25 = 2.0)
    const uint32_t det = rdna3_pk_fma_f16(
        pack_f16x2(f32_to_fp16_bits(2.0f), f32_to_fp16_bits(3.0f)),
        pack_f16x2(f32_to_fp16_bits(-1.5f), f32_to_fp16_bits(0.25f)),
        pack_f16x2(f32_to_fp16_bits(0.5f), f32_to_fp16_bits(1.25f)));
    assert(fp16_bits_to_f32(unpack_f16x2_lo(det)) == -2.5f);
    assert(fp16_bits_to_f32(unpack_f16x2_hi(det)) == 2.0f);

    std::printf("[PASS] v_pk_fma_f16 packed FP16x2 parity (1024 random + deterministic)\n");
}

void test_tile_resource_contract() {
    assert(kDefaultNativeH11pTileContract.is_valid());
    assert(kDefaultNativeH11pTileContract.vgpr_count <= 128);
    assert(kDefaultNativeH11pTileContract.lds_bytes <= 24576);
    assert(kDefaultNativeH11pTileContract.wg_per_cu_by_lds() >= 2);
    assert(kDefaultNativeH11pTileContract.scratch_bytes == 0);
    assert(kDefaultNativeH11pTileContract.macs_per_inst_w32 == 4096);

    assert(kDefaultGdnQsaTileContract.is_valid());
    assert(kDefaultGdnQsaTileContract.wg_per_cu_by_lds() == 4);

    // Negative checks: any violation of VGPR, LDS, SCR, or MACs must be rejected.
    WmmaPrefillTileContractW5 bad_vgpr = kDefaultNativeH11pTileContract;
    bad_vgpr.vgpr_count = 129;
    assert(!bad_vgpr.is_valid());

    WmmaPrefillTileContractW5 bad_lds = kDefaultNativeH11pTileContract;
    bad_lds.lds_bytes = 24577;
    assert(!bad_lds.is_valid());

    WmmaPrefillTileContractW5 bad_scr = kDefaultNativeH11pTileContract;
    bad_scr.scratch_bytes = 4;
    assert(!bad_scr.is_valid());

    WmmaPrefillTileContractW5 bad_macs = kDefaultNativeH11pTileContract;
    bad_macs.macs_per_inst_w32 = 2048;
    assert(!bad_macs.is_valid());

    std::printf("[PASS] WmmaPrefillTileContractW5 (VGPR<=128, LDS<=24KiB, SCR==0, 4096 MACs)\n");
}

}  // namespace

int main() {
    test_env_default_on_and_kill_switch();
    test_wmma_f16_tile_parity();
    test_wmma_iu8_tile_parity_and_clamp();
    test_ds_swizzle_xor_transpose();
    test_pk_fma_f16_parity();
    test_tile_resource_contract();
    std::printf("ALL TRACK 5 WAVE 5 TESTS PASSED\n");
    return 0;
}
