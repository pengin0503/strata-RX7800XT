// engine/tests/common_dedup_primitives_test.cpp
// Comprehensive C++20 hardware-free unit test suite for Strata's shared
// deduplication headers (gfx1101 ISA/math/cvt/wmma, scalar codecs, SIMD/pool,
// checked IO / NTA prefetch / safetensors, sampling / HTTP-JSON / line protocol,
// host helpers, model recipe, and cross-backend device math).

#include "strata/common/checked_io.hpp"
#include "strata/common/gguf_wire.hpp"
#include "strata/common/owned_string_map.hpp"
#include "strata/common/pinned_extent_ring.hpp"
#include "strata/common/radix_cache_core.hpp"
#include "strata/common/cpu_simd_utils.hpp"
#include "strata/common/http_json_core.hpp"
#include "strata/common/model_recipe.hpp"
#include "strata/common/prefetch_nta.hpp"
#include "strata/common/safetensors_core.hpp"
#include "strata/common/sampling_primitives.hpp"
#include "strata/common/serve_line_protocol.hpp"
#include "strata/common/static_thread_pool.hpp"
#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/wmma_tile.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/device_math.cuh"
#include "strata/kernels/fwht.cuh"
#include "strata/platform/host_helpers.hpp"
#include "strata/quant/scalar_codecs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <thread>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

constexpr float kPiF32 = 3.14159265358979323846f;
constexpr double kTwoPiF64 = 6.28318530717958647692;

bool approx_eq(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

// ============================================================================
// 1. strata/gfx1101/{arch_and_mem,wave32_dpp,fast_math_asm,quant_cvt,wmma_tile}.cuh
// ============================================================================

void test_gfx1101_arch_and_mem() {
    using namespace strata::gfx1101::isa;

    static_assert(is_gfx11_wmma_arch("gfx1100"));
    static_assert(is_gfx11_wmma_arch("gfx1101"));
    static_assert(is_gfx11_wmma_arch("gfx1101:sramecc-:xnack-"));
    static_assert(is_gfx11_wmma_arch("gfx1102"));
    static_assert(is_gfx11_wmma_arch("gfx1103"));
    static_assert(is_gfx11_wmma_arch("gfx1150"));
    static_assert(is_gfx11_wmma_arch("gfx1151:xnack+"));
    static_assert(!is_gfx11_wmma_arch(""));
    static_assert(!is_gfx11_wmma_arch("gfx110"));
    static_assert(!is_gfx11_wmma_arch("gfx11010"));
    static_assert(!is_gfx11_wmma_arch("gfx1200"));
    static_assert(!is_gfx11_wmma_arch("gfx90a"));

    static_assert(select_load_cache_mode(1024u, false) == LoadCacheMode::MallCached);
    static_assert(select_load_cache_mode(1024u, true) == LoadCacheMode::DlcBypass);
    static_assert(select_load_cache_mode(kMallCapacityBytes + 1u, false) == LoadCacheMode::DlcBypass);

    alignas(16) const uint32_t buf[4] = {0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u};
    const Load128 a = global_load_b128_dlc(buf);
    const Load128 b = global_load_b128_mall_cached(buf);
    const Load128 c = global_load_b128<LoadCacheMode::DlcBypass>(buf);
    const Load128 d = global_load_b128<LoadCacheMode::MallCached>(buf);
    assert(a == b && b == c && c == d);
    assert(a.w0 == 0x11223344u && a.w3 == 0xDDEEFF00u);
    assert(global_load_b32_dlc(buf) == 0x11223344u);
    const uint64_t v64 = global_load_b64_dlc(buf);
    assert((v64 & 0xFFFFFFFFULL) == 0x11223344ULL);
    assert((v64 >> 32u) == 0x55667788ULL);

    waitcnt_vmcnt<0>();
    waitcnt_vmcnt<4>();
    waitcnt_lgkmcnt<0>();
    waitcnt_lgkmcnt<2>();
    lds_barrier();
}

void test_gfx1101_wave32_dpp() {
    using namespace strata::gfx1101::wave32;

    assert(dpp_xor_b32<1>(0xCAFEBABEu) == 0xCAFEBABEu);
    assert(dpp_xor_b32<16>(0x12345678u) == 0x12345678u);
    assert(dpp_xor_f32<8>(3.25f) == 3.25f);
    assert((reduce_sum_f32<32, ReduceOrder::Desc>(2.5f) == 2.5f));
    assert((reduce_sum_f32<16, ReduceOrder::Asc>(2.5f) == 2.5f));
    assert(reduce_max_f32<ReduceOrder::Desc>(-1.5f) == -1.5f);
    assert(reduce_sum_f64(7.125) == 7.125);

    const ArgMaxF32 am = argmax_f32(4.5f, 11);
    assert(am.value == 4.5f && am.index == 11);

    // Mask 0b10110101 (bits 0, 2, 4, 5, 7 set -> total 5)
    constexpr uint32_t kMask = 0b10110101u;
    uint32_t total = 0u;
    assert(ballot_compact_rank_from_mask(kMask, 0u, &total) == 0u && total == 5u);
    assert(ballot_compact_rank_from_mask(kMask, 2u, &total) == 1u && total == 5u);
    assert(ballot_compact_rank_from_mask(kMask, 4u, &total) == 2u);
    assert(ballot_compact_rank_from_mask(kMask, 5u, &total) == 3u);
    assert(ballot_compact_rank_from_mask(kMask, 7u, &total) == 4u);
    assert(ballot_compact_rank_from_mask(kMask, 32u, &total) == 5u);

    uint32_t host_tot = 99u;
    assert(ballot_compact_rank(true, 3u, &host_tot) == 0u && host_tot == 1u);
    assert(ballot_compact_rank(false, 3u, &host_tot) == 0u && host_tot == 0u);
}

void test_gfx1101_fast_math() {
    using namespace strata::gfx1101::math;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;

    assert(sanitize_finite_f32(3.5f, -1.0f) == 3.5f);
    assert(sanitize_finite_f32(qnan, -1.0f) == -1.0f);
    assert(sanitize_finite_f32(pinf, -1.0f) == -1.0f);
    assert(sanitize_finite_f32(ninf, -1.0f) == -1.0f);

    assert(approx_eq(rsq_f32(4.0f), 0.5f, 1e-6f));
    assert(std::isfinite(rsq_f32(0.0f)));
    assert(std::isfinite(rsq_f32(-5.0f)));
    assert(std::isfinite(rsq_f32(qnan)));

    assert(approx_eq(exp2_f32(3.0f), 8.0f, 1e-6f));
    assert(approx_eq(exp_f32(0.0f), 1.0f, 1e-6f));

    // Exact turns range reduction including 1M-context FP64 angles
    assert(approx_eq(angle_f32_to_turns(2.0f * kPiF32), 1.0f, 1e-6f));
    assert(angle_f32_to_turns(qnan) == 0.0f);

    const double large_angle = (1048576.0 + 0.25) * kTwoPiF64;
    const float frac = angle_f64_to_frac_turns(large_angle);
    assert(frac >= 0.0f && frac < 1.0f);
    assert(approx_eq(frac, 0.25f, 1e-5f));
    assert(angle_f64_to_frac_turns(std::numeric_limits<double>::quiet_NaN()) == 0.0f);

    float s = 0.0f, c = 0.0f;
    sincos_turns_f32(0.25f, s, c);
    assert(approx_eq(s, 1.0f, 1e-5f) && approx_eq(c, 0.0f, 1e-5f));
    sincos_turns_f32(-0.25f, s, c);
    assert(approx_eq(s, -1.0f, 1e-5f) && approx_eq(c, 0.0f, 1e-5f));
    sincos_rad_f32(kPiF32, s, c);
    assert(approx_eq(s, 0.0f, 1e-5f) && approx_eq(c, -1.0f, 1e-5f));
    sincos_turns_f32(qnan, s, c);
    assert(approx_eq(s, 0.0f, 1e-6f) && approx_eq(c, 1.0f, 1e-6f));

    // Safe activations
    assert(approx_eq(safe_sigmoid_f32(0.0f), 0.5f, 1e-6f));
    assert(safe_sigmoid_f32(qnan) == 0.5f);
    assert(safe_sigmoid_f32(pinf) == 1.0f);
    assert(safe_sigmoid_f32(ninf) == 0.0f);
    assert(approx_eq(safe_sigmoid_f32(1000.0f), 1.0f, 1e-6f));
    assert(safe_sigmoid_f32(-1000.0f) >= 0.0f && safe_sigmoid_f32(-1000.0f) < 1e-30f);

    assert(safe_silu_f32(qnan) == 0.0f);
    assert(approx_eq(safe_silu_f32(2.0f), 2.0f / (1.0f + std::exp(-2.0f)), 1e-6f));

    assert(safe_softplus_f32(25.0f) == 25.0f);
    assert(safe_softplus_f32(-100.0f) == 0.0f);
    assert(approx_eq(safe_softplus_f32(0.0f), std::log(2.0f), 1e-6f));
    assert(approx_eq(safe_softplus_f32(qnan), std::log(2.0f), 1e-6f));

    assert(clamped_relu2_f32(-3.0f) == 0.0f);
    assert(clamped_relu2_f32(5.0f) == 25.0f);
    assert(clamped_relu2_f32(1000.0f) == 65504.0f);
    assert(clamped_relu2_f32(qnan) == 0.0f);
    assert(clamped_relu2_f32(0.5f, -1.0f) == 0.0f);
    assert(clamped_relu2_f32(1e20f, qnan) == 0.0f);
    assert(clamped_relu2_f32(1e20f, pinf) == 0.0f);
    // Regression: threshold/beta sanitization, extreme negative silu, turns [0, 1), rsq clamp
    assert(std::isfinite(safe_softplus_f32(100.0f, 1.0f, qnan)));
    assert(std::isfinite(safe_softplus_f32(100.0f, 1.0f, pinf)));
    assert(safe_softplus_f32(-5.0f, 1.0f, -10.0f) >= 0.0f);
    assert(std::isfinite(safe_softplus_f32(0.0f, 1e-39f)));
    assert(safe_silu_f32(-std::numeric_limits<float>::max()) == 0.0f);
    assert(std::isfinite(rsq_f32(-1.0f, -1.0f)));
    assert(std::isfinite(rsq_f32(-1.0f, 0.0f)));
    assert(std::isfinite(rsq_f32(-1.0f, qnan)));
    assert(angle_f64_to_frac_turns(-std::ldexp(1.0, -52)) == 0.0f);
    sincos_turns_f32(-std::ldexp(1.0f, -30), s, c);
    assert(approx_eq(s, 0.0f, 1e-6f) && approx_eq(c, 1.0f, 1e-6f));
}

void test_gfx1101_quant_cvt() {
    using namespace strata::gfx1101::cvt;

    // 1. Exhaustive FP16 round-trip across all 65536 bit patterns (non-NaN)
    for (uint32_t h = 0u; h < 65536u; ++h) {
        const uint16_t h16 = static_cast<uint16_t>(h);
        const bool is_nan = ((h16 & 0x7C00u) == 0x7C00u) && ((h16 & 0x03FFu) != 0u);
        const float f = f16_to_f32(h16);
        if (is_nan) {
            assert(std::isnan(f));
            const uint16_t back = f32_to_f16_rne(f);
            assert((back & 0x7C00u) == 0x7C00u && (back & 0x03FFu) != 0u);
        } else {
            const uint16_t back = f32_to_f16_rne(f);
            assert(back == h16);
        }
    }
    // FP16 exact IEEE-754 RNE overflow midpoint (65520.0f)
    assert(f32_to_f16_rne(65504.0f) == 0x7BFFu);
    assert(f32_to_f16_rne(-65504.0f) == 0xFBFFu);
    assert(f32_to_f16_rne(65519.0f) == 0x7BFFu);
    assert(f32_to_f16_rne(-65519.0f) == 0xFBFFu);
    assert(f32_to_f16_rne(65520.0f) == 0x7C00u);
    assert(f32_to_f16_rne(-65520.0f) == 0xFC00u);

    // 2. BF16 parity with strata::kernels::bf16_from_f32 / f32_from_bf16
    const float bf_samples[] = {0.0f, -0.0f, 1.0f, -1.5f, 3.1415927f, 65504.0f,
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()};
    for (float x : bf_samples) {
        const uint16_t a = f32_to_bf16_rne(x);
        const uint16_t b = strata::kernels::bf16_from_f32(x);
        assert(a == b);
        const float fa = bf16_to_f32(a);
        const float fb = strata::kernels::f32_from_bf16(b);
        if (std::isnan(x)) {
            assert(std::isnan(fa) && std::isnan(fb));
        } else {
            assert(std::bit_cast<uint32_t>(fa) == std::bit_cast<uint32_t>(fb));
        }
    }
    const uint32_t pk = pack_bf16x2_rne(1.0f, -2.0f);
    assert(bf16_to_f32(static_cast<uint16_t>(pk & 0xFFFFu)) == 1.0f);
    assert(bf16_to_f32(static_cast<uint16_t>(pk >> 16u)) == -2.0f);

    // 3. Exhaustive FP8 E4M3FN round-trip across all 256 codes
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint8_t code = static_cast<uint8_t>(b);
        const float f = fp8_e4m3fn_to_f32(code);
        if ((code & 0x7Fu) == 0x7Fu) {
            assert(std::isnan(f));
            assert((f32_to_fp8_e4m3fn(f) & 0x7Fu) == 0x7Fu);
        } else {
            assert(f32_to_fp8_e4m3fn(f) == code);
        }
    }
    assert(fp8_e4m3fn_to_f32(0x7Eu) == 448.0f);
    assert(fp8_e4m3fn_to_f32(0xFEu) == -448.0f);
    assert(f32_to_fp8_e4m3fn(500.0f) == 0x7Eu);
    assert(f32_to_fp8_e4m3fn(-std::numeric_limits<float>::infinity()) == 0xFEu);

    // 4. E8M0 + MXFP4 E2M1 parity with strata::quant
    assert(e8m0_to_f32_safe(255u) == 0.0f);
    assert(e8m0_to_f32_safe(127u) == 1.0f);
    assert(e8m0_to_f32_safe(128u) == 2.0f);
    assert(std::bit_cast<uint32_t>(e8m0_to_f32_safe(0u)) == 0x00400000u);

    for (uint8_t nib = 0u; nib < 16u; ++nib) {
        assert(std::bit_cast<uint32_t>(e2m1_decode_f32(nib)) ==
               std::bit_cast<uint32_t>(strata::quant::kMxfp4E2M1Lut[nib]));
    }
    float lo = 0.0f, hi = 0.0f;
    unpack_e2m1_pair_f32(0xF7u, lo, hi);
    assert(lo == 6.0f && hi == -6.0f);

    const uint32_t packed8 = 0xF7654321u;
    float out_c[8]{};
    unpack_mxfp4_u32_in_vgpr(packed8, out_c, 2.0f);
    const auto out_arr = unpack_mxfp4_u32_in_vgpr(packed8, 2.0f);
    for (int i = 0; i < 8; ++i) {
        assert(out_c[i] == out_arr[static_cast<size_t>(i)]);
    }
    assert(out_c[0] == 1.0f && out_c[6] == 12.0f && out_c[7] == -12.0f);

    // 5. Q4_K scale/min parity between gfx1101::cvt and strata::quant
    const uint8_t scales12[12] = {0xD5u, 0x9Au, 0x43u, 0xF1u, 0x62u, 0x8Bu, 0xC4u, 0x3Eu,
                                  0x7Au, 0x5Cu, 0x91u, 0xE8u};
    for (int j = 0; j < 8; ++j) {
        uint8_t d1 = 0u, m1 = 0u, d2 = 0u, m2 = 0u;
        q4k_unpack_scale_min(j, scales12, d1, m1);
        strata::quant::unpack_q4_k_scales_mins(scales12, j, d2, m2);
        assert(d1 == d2 && m1 == m2);
        assert(d1 < 64u && m1 < 64u);
    }

    // Tile16 stores the 12 metadata bytes in three separate dwords. Check
    // every byte value in each position, with nonzero neighbours for bleed.
    for (int pos = 0; pos < 12; ++pos) {
        for (unsigned v = 0; v < 256; ++v) {
            std::array<uint8_t, 12> meta{};
            std::copy_n(scales12, 12, meta.begin());
            meta[pos] = static_cast<uint8_t>(v);
            const auto words = std::bit_cast<std::array<uint32_t, 3>>(meta);
            const auto p = qk_unpack_scale_min_words(words[0], words[1], words[2]);
            for (int j = 0; j < 8; ++j) {
                uint8_t sc, mn;
                strata::quant::unpack_q4_k_scales_mins(meta.data(), j, sc, mn);
                const int shift = (j & 3) * 8;
                assert(((j < 4 ? p.sc_lo : p.sc_hi) >> shift & 255u) == sc);
                assert(((j < 4 ? p.m_lo : p.m_hi) >> shift & 255u) == mn);
            }
        }
    }

    // 6. ROCm#6126-safe sudot4
    auto pack_i8x4 = [](int8_t b0, int8_t b1, int8_t b2, int8_t b3) -> int32_t {
        const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8u) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16u) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24u);
        return static_cast<int32_t>(u);
    };
    const int32_t va = pack_i8x4(10, -20, 30, -128);
    const int32_t vb = pack_i8x4(3, 4, -5, -128);
    // 10*3 + (-20)*4 + 30*(-5) + (-128)*(-128) = 30 - 80 - 150 + 16384 = 16184
    assert(sudot4_safe(va, vb, 100) == 16284);

    // 7. Order-preserving float <-> uint32 bijection
    const float sorted_vals[] = {
        -std::numeric_limits<float>::infinity(), -1e10f, -1.0f, -1e-30f, 0.0f,
        1e-30f, 1.0f, 1e10f, std::numeric_limits<float>::infinity()};
    uint32_t prev = 0u;
    for (size_t i = 0; i < std::size(sorted_vals); ++i) {
        const uint32_t u = float_to_ordered_u32(sorted_vals[i]);
        if (i > 0) assert(u > prev);
        prev = u;
        const float back = ordered_u32_to_float(u);
        assert(std::bit_cast<uint32_t>(back) == std::bit_cast<uint32_t>(sorted_vals[i]));
    }
    assert(float_to_ordered_u32(-0.0f) == float_to_ordered_u32(+0.0f));
    assert(float_to_ordered_u32(std::numeric_limits<float>::quiet_NaN()) == 0u);
}

void test_gfx1101_wmma_tile() {
    using namespace strata::gfx1101::wmma;

    // 1. Verify (wmma_d_row, wmma_d_col) bijectively covers all 16x16 = 256 cells
    int seen[16][16]{};
    for (int lane = 0; lane < 32; ++lane) {
        for (int i = 0; i < 8; ++i) {
            const int r = wmma_d_row(i, lane);
            const int c = wmma_d_col(lane);
            assert(r >= 0 && r < 16 && c >= 0 && c < 16);
            ++seen[r][c];
        }
    }
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            assert(seen[r][c] == 1);
        }
    }

    // 2. LDS XOR swizzle self-inverse and bijective per row across 32 banks
    for (uint32_t r = 0u; r < 32u; ++r) {
        uint32_t mask = 0u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const uint32_t sw = lds_swizzle_col_dw(r, c);
            assert(sw < 32u);
            assert(lds_swizzle_col_dw(r, sw) == c);
            mask |= (1u << sw);
        }
        assert(mask == 0xFFFFFFFFu);
    }

    // 3. FP32x8 -> FP16x8 packing
    const float in8[8] = {0.0f, 1.0f, -2.5f, 3.25f, 0.5f, -0.125f, 16.0f, -64.0f};
    uint16_t out8[8]{};
    pack_f32x8_to_f16x8(in8, out8);
    const std::array<float, 8> in_arr = {0.0f, 1.0f, -2.5f, 3.25f, 0.5f, -0.125f, 16.0f, -64.0f};
    const auto out_arr = pack_f32x8_to_f16x8(in_arr);
    for (int i = 0; i < 8; ++i) {
        assert(out8[i] == out_arr[static_cast<size_t>(i)]);
        assert(strata::gfx1101::cvt::f16_to_f32(out8[i]) == in8[i]);
    }

    // 4. Per-lane and 16x16x16 WMMA host fallbacks (FP16 & BF16)
    std::array<uint16_t, 16> af{}, bf{};
    for (size_t k = 0; k < 16; ++k) {
        af[k] = strata::gfx1101::cvt::f32_to_f16_rne(1.0f);
        bf[k] = strata::gfx1101::cvt::f32_to_f16_rne(2.0f);
    }
    const std::array<float, 8> c0 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const auto d_lane = wmma_f32_16x16x16<WmmaInputDtype::F16>(af, bf, c0);
    for (size_t i = 0; i < 8; ++i) {
        assert(d_lane[i] == c0[i] + 32.0f);
    }

    uint16_t A[16][16]{}, B[16][16]{};
    float C[16][16]{};
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            A[m][n] = strata::gfx1101::cvt::f32_to_bf16_rne(static_cast<float>(m + 1));
            B[m][n] = strata::gfx1101::cvt::f32_to_bf16_rne(m == n ? 2.0f : 0.0f);
            C[m][n] = 0.5f;
        }
    }
    wmma_f32_16x16x16<WmmaInputDtype::Bf16>(A, B, C);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            assert(C[m][n] == 2.0f * static_cast<float>(m + 1) + 0.5f);
        }
    }
}

// ============================================================================
// 2. strata/quant/scalar_codecs.hpp
// ============================================================================

void test_scalar_codecs() {
    using namespace strata::quant;

    // FP16 finite guard
    assert(fp16_to_fp32_finite(0x3C00u) == 1.0f);
    assert(fp16_to_fp32_finite(0x7C00u) == 0.0f);  // +Inf -> 0
    assert(fp16_to_fp32_finite(0xFC00u) == 0.0f);  // -Inf -> 0
    assert(fp16_to_fp32_finite(0x7E01u) == 0.0f);  // NaN  -> 0

    // E8M0 round-trip & edge cases
    assert(e8m0_to_fp32(255u) == 0.0f);
    assert(std::bit_cast<uint32_t>(e8m0_to_fp32(0u)) == 0x00400000u);
    assert(e8m0_to_fp32(127u) == 1.0f);
    assert(e8m0_to_fp32_half(127u) == 0.5f);
    assert(e8m0_to_fp32_half(128u) == 1.0f);
    assert(fp32_to_e8m0(0.0f) == 0u);
    assert(fp32_to_e8m0(-4.0f) == 0u);
    assert(fp32_to_e8m0(std::numeric_limits<float>::quiet_NaN()) == 0u);
    assert(fp32_to_e8m0(1.0f) == 127u);
    assert(fp32_to_e8m0(8.0f) == 130u);
    assert(fp32_to_e8m0(std::numeric_limits<float>::max()) == 254u);

    // UE4M3 table vs formula parity across all 256 bytes
    assert(ue4m3_to_fp32(0x00u) == 0.0f);
    assert(ue4m3_to_fp32(0x7Fu) == 0.0f);
    for (uint32_t b = 0u; b < 256u; ++b) {
        const float t = ue4m3_to_fp32(static_cast<uint8_t>(b));
        const float f = ue4m3_formula(static_cast<uint8_t>(b));
        assert(std::bit_cast<uint32_t>(t) == std::bit_cast<uint32_t>(f));
    }

    // MXFP4 LUT vs 2x int8 LUT
    for (int i = 0; i < 16; ++i) {
        assert(static_cast<float>(kMxfp4E2M1Lut2xInt8[i]) == 2.0f * kMxfp4E2M1Lut[i]);
    }

    // Q4_K out-of-range / null guards
    uint8_t d = 99u, m = 99u;
    unpack_q4_k_scales_mins(nullptr, 0, d, m);
    assert(d == 0u && m == 0u);
    const uint8_t dummy[12]{};
    d = 99u; m = 99u;
    unpack_q4_k_scales_mins(dummy, -1, d, m);
    assert(d == 0u && m == 0u);
    d = 99u; m = 99u;
    unpack_q4_k_scales_mins(dummy, 8, d, m);
    assert(d == 0u && m == 0u);

    // IQ3_XXS sign7 even parity for all 128 inputs
    for (uint8_t s7 = 0u; s7 < 128u; ++s7) {
        const uint8_t expanded = iq3_xxs_expand_sign7(s7);
        assert((expanded & 0x7Fu) == s7);
        assert((std::popcount(expanded) & 1) == 0);
    }
}

// ============================================================================
// 3. strata/common/cpu_simd_utils.hpp & strata/common/static_thread_pool.hpp
// ============================================================================

void test_cpu_simd_and_thread_pool() {
    using namespace strata::common;

    cpu_relax_pause();
    alignas(64) float arr[32]{};
    assert(!prefetch_nta_bounds_checked(nullptr, 0u, 64u));
    assert(!prefetch_nta_bounds_checked(arr, 128u, 128u));
    assert(prefetch_nta_bounds_checked(arr, 0u, sizeof(arr)));
    prefetch_stream_l2(nullptr);
    prefetch_stream_l2(arr);

    stream_store_f32_nt(nullptr, 1.0f);
    stream_store_f32_nt(&arr[0], 42.5f);
    assert(arr[0] == 42.5f);

    assert(sanitize_finite_f32(1.25f) == 1.25f);
    assert(sanitize_finite_f32(std::numeric_limits<float>::infinity()) == 0.0f);
    assert(sanitize_finite_f32(std::numeric_limits<float>::quiet_NaN()) == 0.0f);

    // Thread count clamp & L3 tiling
    assert(clamp_pool_thread_count(0u) == 1u);
    assert(clamp_pool_thread_count(999u) == kMaxPoolThreads);
    const uint32_t tile = compute_l3_row_tile(4096u, 16384u, 4u);
    assert(tile >= kDefaultMinTileRows && tile <= kDefaultMaxTileRows);
    assert((tile % kCacheLineFloats) == 0u);

    // StaticThreadPool: determinism + WorkerAccumulator + exception propagation
    StaticThreadPool pool(4u, 256u);
    assert(pool.num_threads() == 4u);
    assert(pool.background_worker_count() == 3u);

    constexpr uint32_t kN = 1003u;
    std::vector<uint64_t> out1(kN, 0ull), out2(kN, 0ull);
    pool.parallel_for_static(kN, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            out1[i] = static_cast<uint64_t>(i) * 3ull + 7ull;
        }
    });
    pool.parallel_for_static(kN, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            out2[i] = static_cast<uint64_t>(i) * 3ull + 7ull;
        }
    });
    assert(out1 == out2);
    for (uint32_t i = 0u; i < kN; ++i) {
        assert(out1[i] == static_cast<uint64_t>(i) * 3ull + 7ull);
    }

    // WorkerAccumulator isolation & exact reduction
    std::array<WorkerAccumulator, 4> accs{};
    pool.parallel_for_static_with_worker(kN, [&](uint32_t wid, uint32_t begin, uint32_t end) {
        assert(wid < 4u);
        double local = 0.0;
        for (uint32_t i = begin; i < end; ++i) {
            local += static_cast<double>(i);
        }
        accs[wid].scalar_acc += local;
        accs[wid].tiles_processed.fetch_add(1ull, std::memory_order_relaxed);
    });
    double total_sum = 0.0;
    for (const auto& a : accs) {
        total_sum += a.scalar_acc;
        assert(a.tiles_processed.load() == 1ull);
    }
    const double expected_sum = static_cast<double>(kN - 1u) * static_cast<double>(kN) * 0.5;
    assert(total_sum == expected_sum);

    // Edge cases: total_items == 0 and 1
    int single_hit = 0;
    pool.parallel_for_static(0u, [&](uint32_t, uint32_t) { ++single_hit; });
    assert(single_hit == 0);
    pool.parallel_for_static(1u, [&](uint32_t b, uint32_t e) {
        assert(b == 0u && e == 1u);
        ++single_hit;
    });
    assert(single_hit == 1);

    // A one-item dispatch cannot overlap worker 0 of another
    // multiworker generation. The old fast path bypassed the mutex.
    {
        StaticThreadPool concurrent(4,0);
        std::atomic<bool> entered{false},attempting{false},release{false},overlap{false};
        std::thread full([&] {
            concurrent.parallel_for_static_with_worker(8,[&](uint32_t w,uint32_t,uint32_t) {
                if (w==0) {
                    entered=true;
                    while (!release.load()) std::this_thread::yield();
                }
            });
        });
        while (!entered.load()) std::this_thread::yield();
        std::thread one([&] {
            attempting=true;
            concurrent.parallel_for_static_with_worker(1,[&](uint32_t,uint32_t,uint32_t) {
                overlap=!release.load();
            });
        });
        while (!attempting.load()) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        release=true;
        full.join(); one.join();
        assert(!overlap.load());
    }

    // Exception propagation from background worker + pool recovery
    bool caught = false;
    try {
        pool.parallel_for_static_with_worker(16u, [&](uint32_t wid, uint32_t, uint32_t) {
            if (wid == 2u) {
                throw std::runtime_error("worker_2_boom");
            }
        });
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "worker_2_boom");
    }
    assert(caught);

    // Pool must remain usable after an exception
    uint32_t post_count = 0u;
    std::array<uint32_t, 4> post_counts{};
    pool.parallel_for_static_with_worker(16u, [&](uint32_t wid, uint32_t b, uint32_t e) {
        post_counts[wid] = e - b;
    });
    for (uint32_t c : post_counts) post_count += c;
    assert(post_count == 16u);
}

// ============================================================================
// 4. checked_io.hpp, prefetch_nta.hpp, safetensors_core.hpp
// ============================================================================

void test_io_prefetch_safetensors() {
    using namespace strata::common;

    // Checked arithmetic & alignment
    uint64_t out = 0ull;
    assert(checked_add_u64(10ull, 20ull, out) && out == 30ull);
    assert(!checked_add_u64(std::numeric_limits<uint64_t>::max(), 1ull, out) && out == 0ull);
    assert(checked_mul_u64(6ull, 7ull, out) && out == 42ull);
    assert(!checked_mul_u64(std::numeric_limits<uint64_t>::max(), 2ull, out) && out == 0ull);
    static_assert(is_power_of_two_u64(64ull));
    static_assert(!is_power_of_two_u64(0ull));
    static_assert(!is_power_of_two_u64(48ull));
    assert(!align_up_u64_checked(10ull, 0ull, out));
    assert(align_up_u64_checked(13ull, 8ull, out) && out == 16ull);
    assert(!align_up_u64_checked(std::numeric_limits<uint64_t>::max(), 16ull, out));

    // BoundedFileCursor + RoFileDescriptor round-trip on temp file
#if !defined(_WIN32)
    char tmpl[] = "/tmp/strata_dedup_test_XXXXXX";
    const int tmp_fd = ::mkstemp(tmpl);
    assert(tmp_fd >= 0);
    const std::string tmp_path(tmpl);
    {
        const uint8_t payload[] = {
            0x7Fu,                              // u8 = 127
            0x34u, 0x12u,                       // u16 = 0x1234
            0x78u, 0x56u, 0x34u, 0x12u,         // u32 = 0x12345678
            0x01u,                              // bool = true
            0x02u                               // invalid bool
        };
        const ssize_t nw = ::write(tmp_fd, payload, sizeof(payload));
        assert(nw == static_cast<ssize_t>(sizeof(payload)));
        ::close(tmp_fd);

        RoFileDescriptor rfd(tmp_path);
        assert(rfd.valid());
        rfd.advise_sequential();
        uint64_t fsz = 0ull;
        assert(rfd.file_size(fsz) && fsz == sizeof(payload));

        BoundedFileCursor cur(rfd, fsz);
        uint8_t u8 = 0u;
        uint16_t u16 = 0u;
        uint32_t u32 = 0u;
        bool b = false;
        std::string err;
        assert(cur.read_u8(u8, &err) && u8 == 0x7Fu);
        assert(cur.read_u16(u16, &err) && u16 == 0x1234u);
        assert(cur.read_u32(u32, &err) && u32 == 0x12345678u);
        assert(cur.read_bool(b, &err) && b);
        assert(!cur.read_bool(b, &err));  // invalid bool byte 0x02
        assert(cur.seek(fsz, &err));
        assert(!cur.read_u8(u8, &err));   // EOF
        assert(!cur.seek(fsz + 1ull, &err));
    }
    ::unlink(tmp_path.c_str());
#endif

    // NTA prefetch & staging
    std::vector<uint8_t> src(300u), dst(300u, 0u);
    std::iota(src.begin(), src.end(), static_cast<uint8_t>(1u));
    assert(prefetch_block_nta(nullptr, 100u) == 0u);
    assert(prefetch_block_nta(src.data(), 0u) == 0u);
    assert(prefetch_block_nta(src.data(), 300u) == 5u);
    assert(prefetch_block_nta(src.data(), 300u, 128u) == 2u);
    assert(stage_block_nta(nullptr, src.data(), 300u) == 0u);
    assert(stage_block_nta(dst.data(), src.data(), src.size()) == src.size());
    assert(dst == src);

    // PingPongSlotState transitions
    using S = PingPongSlotState;
    static_assert(is_legal_slot_transition(S::IDLE, S::CLAIMING));
    static_assert(is_legal_slot_transition(S::CLAIMING, S::PREFETCHING));
    static_assert(is_legal_slot_transition(S::IDLE, S::PREFETCHING));
    static_assert(is_legal_slot_transition(S::PREFETCHING, S::READY));
    static_assert(is_legal_slot_transition(S::READY, S::IN_USE));
    static_assert(is_legal_slot_transition(S::IN_USE, S::IDLE));
    static_assert(!is_legal_slot_transition(S::IDLE, S::READY));
    static_assert(!is_legal_slot_transition(S::PREFETCHING, S::IN_USE));
    static_assert(!is_legal_slot_transition(S::READY, S::IDLE, false));
    static_assert(is_legal_slot_transition(S::READY, S::IDLE, true));
    static_assert(is_legal_slot_transition(S::CLAIMING, S::IDLE, true));
    static_assert(is_legal_slot_transition(S::PREFETCHING, S::IDLE, true));

    // Safetensors path traversal & exact byte length
    assert(is_safe_shard_filename("model-00001-of-00004.safetensors"));
    assert(is_safe_shard_filename("weights/shard_0.safetensors"));
    assert(!is_safe_shard_filename(""));
    assert(!is_safe_shard_filename("/etc/passwd"));
    assert(!is_safe_shard_filename("../secret.safetensors"));
    assert(!is_safe_shard_filename("a/../b.safetensors"));
    assert(!is_safe_shard_filename("./a.safetensors"));
    assert(!is_safe_shard_filename("a//b.safetensors"));
    assert(!is_safe_shard_filename("a\\b.safetensors"));
    assert(!is_safe_shard_filename(std::string_view("a\0b", 3u)));

    uint64_t bytes = 0ull;
    assert(compute_exact_safetensors_byte_length("BF16", {128u, 256u}, bytes) && bytes == 65536ull);
    assert(compute_exact_safetensors_byte_length("F8_E4M3", {10u, 20u}, bytes) && bytes == 200ull);
    assert(!compute_exact_safetensors_byte_length("UNKNOWN", {10u}, bytes));
    assert(!compute_exact_safetensors_byte_length(
        "F64", {std::numeric_limits<uint64_t>::max(), 2ull}, bytes));
}

// ============================================================================
// 5. sampling_primitives.hpp, http_json_core.hpp, serve_line_protocol.hpp
// ============================================================================

void test_sampling_http_line_protocol() {
    using namespace strata::common;

    // finite_logits across multiple lengths & tail positions
    assert(!finite_logits(nullptr, 4u));
    float dummy = 0.0f;
    assert(!finite_logits(&dummy, 0u));
    std::vector<float> lg(11u, 1.0f);
    assert(finite_logits(lg.data(), lg.size()));
    lg[10] = std::numeric_limits<float>::quiet_NaN();
    assert(!finite_logits(lg.data(), lg.size()));
    lg[10] = 0.0f;
    lg[3] = -std::numeric_limits<float>::infinity();
    assert(!finite_logits(lg.data(), lg.size()));

    // apply_penalty_window: bit-exact parity between stack-hash (W<=256) and std::sort (W>256)
    constexpr int kVocab = 64;
    std::vector<float> base_lg(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        base_lg[static_cast<size_t>(i)] = static_cast<float>(i - 32) * 0.25f;
    }
    std::vector<int> seq_small;
    for (int i = 0; i < 200; ++i) {
        seq_small.push_back((i * 7 + 3) % kVocab);
    }
    // Pad with 100 out-of-range tokens (-1) so total_window = 300 (> 256 -> sort path)
    // while effective in-vocab token counts are identical to seq_small!
    std::vector<int> seq_large(100u, -1);
    seq_large.insert(seq_large.end(), seq_small.begin(), seq_small.end());

    PenaltyConfig pcfg{};
    pcfg.repeat = 1.15f;
    pcfg.freq = 0.1f;
    pcfg.present = 0.25f;
    pcfg.last_n = 512;

    std::vector<float> lg_hash = base_lg;
    std::vector<float> lg_sort = base_lg;
    std::vector<int> scratch;
    apply_penalty_window(lg_hash.data(), kVocab, pcfg, seq_small.data(),
                         static_cast<int>(seq_small.size()), nullptr, 0, scratch);
    apply_penalty_window(lg_sort.data(), kVocab, pcfg, seq_large.data(),
                         static_cast<int>(seq_large.size()), nullptr, 0, scratch);
    for (int i = 0; i < kVocab; ++i) {
        assert(std::bit_cast<uint32_t>(lg_hash[static_cast<size_t>(i)]) ==
               std::bit_cast<uint32_t>(lg_sort[static_cast<size_t>(i)]));
    }

    // Long history with sparse invalid prefix: histogram vs exact hash
    // reference (effective counts identical across seq/extra and cfg.from).
    std::vector<int> hist_seq(1, 123456);
    hist_seq.insert(hist_seq.end(), 4096, -3);
    hist_seq.insert(hist_seq.end(), seq_small.begin(), seq_small.begin()+100);
    auto hist_cfg=pcfg; hist_cfg.last_n=-1; hist_cfg.from=1;
    auto lg_hist=base_lg;
    apply_penalty_window(lg_hist.data(), kVocab, hist_cfg, hist_seq.data(),
        static_cast<int>(hist_seq.size()), seq_small.data()+100, 100, scratch);
    assert(std::memcmp(lg_hist.data(), lg_hash.data(), kVocab*sizeof(float))==0);

    // A cached committed-text scan must still take precedence over a newer
    // token status while the pending word grows. Reset invalidates the cache.
    LoopDetectorConfig lc{};
    lc.min_consecutive_repeats_unigram=3;
    RepetitionLoopDetector detector(lc);
    assert(detector.observe_text("foo foo foo ").text_template_loop);
    detector.observe_token(9); detector.observe_token(9);
    auto ts=detector.observe_token(9);
    assert(ts.token_ngram_loop && ts.reason.find("Consecutive token")!=std::string::npos);
    ts=detector.observe_text("pending");
    assert(ts.token_ngram_loop && ts.text_template_loop && ts.repeat_count==3 &&
           ts.reason.find("Normalized text template")!=std::string::npos);
    detector.reset();
    assert(!detector.observe_text("word").loop_detected);

    // Greedy non-overlapping matching across separated occurrences, not
    // just testing a hash; the last suffix is counted exactly once.
    lc.min_ngram_len=3; lc.max_ngram_len=3;
    lc.min_window_occurrences=3;
    lc.min_consecutive_repeats_short=0;
    RepetitionLoopDetector separated(lc);
    const uint32_t pieces[]={1,2,3,99,1,2,3,98,1,2,3};
    for (size_t i=0;i<std::size(pieces);++i) {
      ts=separated.observe_token(pieces[i]);
      assert(ts.loop_detected==(i+1==std::size(pieces)));
    }
    assert(ts.detected_period==3 && ts.repeat_count==3);
    separated.reset();
    for(int i=0;i<8;++i) assert(!separated.observe_token(5).loop_detected);
    assert(separated.observe_token(5).repeat_count==3);

    // Xoshiro256PlusPlus determinism & ranges
    Xoshiro256PlusPlus rng1(12345ULL), rng2(12345ULL);
    for (int i = 0; i < 64; ++i) {
        assert(rng1.next_u64() == rng2.next_u64());
        const double d = rng1.next_uniform_double();
        const float f = rng2.next_uniform_float();
        assert(d >= 0.0 && d < 1.0);
        assert(f >= 0.0f && f < 1.0f);
        (void)rng1.next_uniform_float();
        (void)rng2.next_uniform_double();
    }

    // argmax_logits
    const float am_vals[] = {std::numeric_limits<float>::quiet_NaN(), 2.0f, 5.0f, 5.0f, 1.0f};
    bool has_valid = false;
    assert(argmax_logits(am_vals, std::size(am_vals), &has_valid) == 2u && has_valid);
    const float all_nan[] = {std::numeric_limits<float>::quiet_NaN()};
    assert(argmax_logits(all_nan, 1u, &has_valid) == 0u && !has_valid);

    const float zeros[]={-0.0f,0.0f,-1.0f};
    assert(argmax_logits(zeros,3,&has_valid)==0 && has_valid);
    const float infs[]={1.0f,std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),std::numeric_limits<float>::infinity()};
    assert(argmax_logits(infs,4,&has_valid)==2 && has_valid);

    // http_json_core
    assert(ascii_lower("Content-Type") == "content-type");
    assert(trim_ows(" \t hello \t ") == "hello");
    int64_t i64 = 0;
    uint64_t u64 = 0u;
    double f64 = 0.0;
    assert(parse_i64_strict("-42", -100, 100, i64) && i64 == -42);
    assert(!parse_i64_strict("+42", -100, 100, i64));
    assert(!parse_i64_strict(" 42", -100, 100, i64));
    assert(parse_u64_strict("1024", 0u, 2048u, u64) && u64 == 1024u);
    assert(!parse_u64_strict("-1", 0u, 2048u, u64));
    assert(parse_f64_strict("-1.25", -10.0, 10.0, f64) && f64 == -1.25);
    assert(!parse_f64_strict("nan", -10.0, 10.0, f64));
    assert(!parse_f64_strict("0x1p2", -10.0, 10.0, f64));

    assert(json_escape("a\"b\\c\n\t\x01") == "a\\\"b\\\\c\\n\\t\\u0001");
    assert(json_string("hi") == "\"hi\"");
    // Shared codecs: spans must preserve raw bytes and exact escape rules,
    // including malformed percent sequences, CRLF joining and NUL.
    const std::string weird("plain\0end",9);
    assert(json_string(weird)=="\"plain\\u0000end\"");
    assert(json_escape("abc\xe2\x80\xa8" "def\xe2\x80\xa9")=="abc\\u2028def\\u2029");
    assert(format_sse_data_frame("a\r\nb\rc\nd")=="data: a\ndata: b\ndata: c\ndata: d\n\n");
    const std::string pct_expect("x\0%Z%2%yz",9);
    assert(pct_decode("x%00%Z%2%yz")==pct_expect);
    assert(parse_i64_strict("-0",INT64_MIN,INT64_MAX,i64) && i64==0);
    assert(!parse_u64_strict("-0",0,UINT64_MAX,u64));
    assert(parse_f64_strict("-1e-9999",-1e300,1e300,f64) && f64==0.0 && std::signbit(f64));
    assert(parse_f64_strict("0."+std::string(160,'0')+"1",0.0,1.0,f64) && f64>0.0);
    assert(has_valid_header_token("X-Custom-Header"));
    assert(!has_valid_header_token("Bad:Header"));
    assert(has_disallowed_control_chars(std::string_view("a\r\nb", 4u)));
    assert(!has_disallowed_control_chars("ok\tvalue"));
    assert(http_status_text(200) == "OK");
    assert(format_sse_data_frame("{\"ok\":true}") == "data: {\"ok\":true}\n\n");

    // serve_line_protocol
    assert(pct_decode("hello%20world%252F%2f%2%ZZ") == "hello world%2F/%2%ZZ");
    std::vector<int> ids;
    std::string err;
    assert(parse_token_id_list("1,2,300", ids, &err) && ids.size() == 3u && ids[2] == 300);
    assert(!parse_token_id_list("", ids, &err));
    assert(!parse_token_id_list("1,2,", ids, &err));
    assert(!parse_token_id_list("-1,2", ids, &err));

    CommonGenSamplingParams sp{};
    assert(parse_common_kv("temperature", "0.75", sp, err) == CommonKvStatus::Handled);
    assert(approx_eq(sp.temperature, 0.75f, 1e-6f));
    assert(parse_common_kv("temperature", "1e-400", sp, err) == CommonKvStatus::Handled &&
           sp.temperature == 0.0f && !std::signbit(sp.temperature));
    assert(parse_common_kv("temperature", "-0.0", sp, err) == CommonKvStatus::Handled &&
           sp.temperature == 0.0f && !std::signbit(sp.temperature));
    assert(parse_common_kv("top_k", "128", sp, err) == CommonKvStatus::Handled && sp.top_k == 64);
    assert(parse_common_kv("seed", "9876543210", sp, err) == CommonKvStatus::Handled &&
           sp.seed == 9876543210ULL);
    sp.pen_repeat = 1.25f;
    assert(parse_common_kv("penalty_repeat", "0.0", sp, err) == CommonKvStatus::Error);
    assert(sp.pen_repeat == 1.25f);
    assert(parse_common_kv("temperature", "nan", sp, err) == CommonKvStatus::Error);
    assert(parse_common_kv("engine_specific_flag", "1", sp, err) == CommonKvStatus::NotHandled);
}

// ============================================================================
// 6. host_helpers.hpp, model_recipe.hpp, device_math.cuh
// ============================================================================

void test_platform_recipe_and_device_math() {
    using namespace strata::platform;
    using namespace strata::common;
    using namespace strata::kernels;

    // host_helpers: parse_env_int, env_flag, env_bool, setenv_opt, fnv1a_64
    const char* kEnvInt = "STRATA_DEDUP_TEST_INT_42";
    const char* kEnvBool = "STRATA_DEDUP_TEST_BOOL_42";
    setenv_opt(kEnvInt, "123", true);
    assert(parse_env_int(kEnvInt, -1) == 123);
    setenv_opt(kEnvInt, "999", false);  // overwrite=false preserves existing
    assert(parse_env_int(kEnvInt, -1) == 123);
    setenv_opt(kEnvInt, "12abc", true);
    assert(parse_env_int(kEnvInt, -7) == -7);
    assert(env_flag(kEnvInt, false));

    setenv_opt(kEnvBool, "off", true);
    assert(!env_bool(kEnvBool, true));
    setenv_opt(kEnvBool, "YES", true);
    assert(env_bool(kEnvBool, false));

    // Standard FNV-1a 64-bit test vectors
    assert(fnv1a_64(nullptr, 0u) == 14695981039346656037ULL);
    assert(fnv1a_64("a", 1u) == 0xaf63dc4c8601ec8cULL);
    assert(fnv1a_64("foobar", 6u) == 0x85944171f73967e8ULL);
#if defined(__linux__)
    errno = EINVAL;
    assert(host_avail_ram_bytes() > 0u);
    assert(errno == EINVAL);
#endif

    // ModelArchRecipe::validate() and validate_layer()
    ModelArchRecipe moe{};
    moe.name = "test-moe-35b";
    moe.vocab_size = 151936u;
    moe.hidden_size = 4096u;
    moe.num_layers = 40u;
    moe.head_dim = 128u;
    moe.num_q_heads = 32u;
    moe.num_kv_heads = 4u;
    moe.num_experts = 128u;
    moe.top_k = 8u;
    moe.max_context = 262144u;
    assert(moe.is_moe());
    assert(moe.gqa_group_size() == 8u);
    assert(moe.validate());
    assert(moe.validate_layer(LayerBlockRecipe{AttentionKind::Qsa, FfnKind::MoeSwiGlu, 0u, true}));
    assert(!moe.validate_layer(LayerBlockRecipe{AttentionKind::Qsa, FfnKind::MoeSwiGlu, 40u, false}));
    assert(!moe.validate_layer(LayerBlockRecipe{AttentionKind::Gqa, FfnKind::DenseSwiGlu, 0u, true}));

    ModelArchRecipe bad = moe;
    bad.num_q_heads = 30u;  // not divisible by num_kv_heads=4
    assert(!bad.validate());
    bad = moe;
    bad.top_k = 0u;  // MoE requires top_k > 0
    assert(!bad.validate());
    bad = moe;
    bad.num_experts = 0u;  // dense requires top_k == 0
    assert(!bad.validate());
    bad.top_k = 0u;
    assert(bad.validate());
    assert(!bad.validate_layer(LayerBlockRecipe{AttentionKind::Gqa, FfnKind::MoeSwiGlu, 0u, false}));

    // device_math.cuh
    assert(approx_eq(sigmoid_f32(0.0f), 0.5f, 1e-6f));
    assert(approx_eq(silu_f32(0.0f), 0.0f, 1e-6f));
    assert(approx_eq(silu_f32(2.0f), 2.0f / (1.0f + std::exp(-2.0f)), 1e-6f));
    assert(softplus_f32(25.0f) == 25.0f);
    assert(softplus_f32(-std::numeric_limits<float>::infinity()) == 0.0f);
    assert(std::isnan(softplus_f32(std::numeric_limits<float>::quiet_NaN())));
    assert(approx_eq(softplus_f32(0.0f), std::log(2.0f), 1e-6f));

    // swiglu_clamped_f32: unclamped vs pre-silu clamp vs post-silu clamp
    assert(approx_eq(swiglu_clamped_f32(2.0f, 3.0f), silu_f32(2.0f) * 3.0f, 1e-6f));
    assert(approx_eq(swiglu_clamped_f32(10.0f, 10.0f, 4.0f, false),
                     silu_f32(4.0f) * 4.0f, 1e-6f));
    assert(approx_eq(swiglu_clamped_f32(10.0f, -10.0f, 4.0f, true),
                     4.0f * (-4.0f), 1e-6f));

    // device_math edge cases: -Inf / +Inf / NaN / overflow
    const float dm_qnan = std::numeric_limits<float>::quiet_NaN();
    const float dm_ninf = -std::numeric_limits<float>::infinity();
    assert(silu_f32(dm_ninf) == 0.0f);
    assert(silu_f32(-89.0f) == 0.0f && !std::signbit(silu_f32(-89.0f)));
    assert(std::isnan(silu_f32(dm_qnan)));
    assert(sigmoid_f32(-89.0f) == 0.0f && sigmoid_f32(89.0f) == 1.0f);
    assert(std::isnan(sigmoid_f32(dm_qnan)) && !std::signbit(sigmoid_f32(dm_qnan)));
    assert(std::isnan(swiglu_clamped_f32(dm_qnan, 1.0f, 4.0f, true)));
    assert(std::isnan(swiglu_clamped_f32(1.0f, dm_qnan, 4.0f, false)));
    assert(std::isnan(swiglu_clamped_f32(1.0f, 2.0f, dm_qnan, true)));

    // gelu_tanh_f32 & gelu_erf_f32
    assert(gelu_tanh_f32(0.0f) == 0.0f);
    assert(gelu_erf_f32(0.0f) == 0.0f);
    assert(gelu_tanh_f32(dm_ninf) == 0.0f);
    assert(gelu_erf_f32(dm_ninf) == 0.0f);
    assert(approx_eq(gelu_tanh_f32(1.0f), 0.841192f, 1e-5f));
    assert(approx_eq(gelu_erf_f32(1.0f), 0.841345f, 1e-5f));
}


// ============================================================================
// 7. strata/kernels/fwht.cuh (Wave 2)
// ============================================================================

void test_fwht_primitives() {
    using namespace strata::kernels;

    assert(approx_eq(kFwhtNorm128, 1.0f / std::sqrt(128.0f), 1e-7f));
    assert(kFwhtNorm256 == 0.0625f);

    // Involution (H(H(x)) == x), Parseval energy preservation, and inner-product orthogonality
    for (const size_t n : {size_t{128u}, size_t{256u}}) {
        std::vector<float> x(n), y(n);
        for (size_t i = 0u; i < n; ++i) {
            x[i] = std::sin(static_cast<float>(i) * 0.13f + 0.5f);
            y[i] = std::cos(static_cast<float>(i) * 0.07f - 0.3f);
        }
        std::vector<float> hx = x;
        std::vector<float> hy = y;
        fwht_host_inplace(hx.data(), n, true);
        fwht_host_inplace(hy.data(), n, true);

        double energy_x = 0.0, energy_hx = 0.0, dot_xy = 0.0, dot_hxhy = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            energy_x += static_cast<double>(x[i]) * static_cast<double>(x[i]);
            energy_hx += static_cast<double>(hx[i]) * static_cast<double>(hx[i]);
            dot_xy += static_cast<double>(x[i]) * static_cast<double>(y[i]);
            dot_hxhy += static_cast<double>(hx[i]) * static_cast<double>(hy[i]);
        }
        assert(std::fabs(energy_x - energy_hx) < 1e-3);
        assert(std::fabs(dot_xy - dot_hxhy) < 1e-3);

        // Involution: applying normalized FWHT twice recovers x
        fwht_host_inplace(hx.data(), n, true);
        for (size_t i = 0u; i < n; ++i) {
            assert(approx_eq(hx[i], x[i], 1e-5f));
        }

        // Impulse response: e_0 transforms to constant norm
        std::vector<float> impulse(n, 0.0f);
        impulse[0] = 1.0f;
        fwht_host_inplace(impulse.data(), n, true);
        const float expected_norm = (n == 128u) ? kFwhtNorm128 : kFwhtNorm256;
        for (size_t i = 0u; i < n; ++i) {
            assert(approx_eq(impulse[i], expected_norm, 1e-7f));
        }

        // Unnormalized FWHT: H_raw(H_raw(x)) == n * x
        std::vector<float> raw = x;
        fwht_host_inplace(raw.data(), n, false);
        fwht_host_inplace(raw.data(), n, false);
        const float scale = static_cast<float>(n);
        for (size_t i = 0u; i < n; ++i) {
            assert(approx_eq(raw[i], x[i] * scale, 1e-3f));
        }
    }

    // Defensive no-op guards
    fwht_host_inplace(nullptr, 128u, true);
    float small[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    fwht_host_inplace(small, 0u, true);
    fwht_host_inplace(small, 1u, true);
    fwht_host_inplace(small, 3u, true);  // non-power-of-two
    assert(small[0] == 1.0f && small[1] == 2.0f && small[2] == 3.0f && small[3] == 4.0f);
}

// ============================================================================
// 8. strata/common/gguf_wire.hpp (Wave 2)
// ============================================================================

void append_le_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (unsigned i = 0u; i < 4u; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu));
    }
}

void append_le_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (unsigned i = 0u; i < 8u; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu));
    }
}

void append_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_le_u64(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

std::FILE* make_mem_tmpfile(const std::vector<uint8_t>& bytes) {
    std::FILE* f = std::tmpfile();
    assert(f != nullptr);
    if (!bytes.empty()) {
        assert(std::fwrite(bytes.data(), 1u, bytes.size(), f) == bytes.size());
    }
    assert(std::fflush(f) == 0);
    std::rewind(f);
    return f;
}

void test_gguf_wire() {
    using namespace strata::common;

    static_assert(kGgufMagic == 0x46554747U);
    // Typed bulk cursor read: same signed images, offsets and EOF checks
    // in memory, stdio and buffered stdio; no extra allocation.
    {
        const std::array<uint8_t,12> bytes{0xff,0xff,0xff,0xff,0,0,0,0x80,0x78,0x56,0x34,0x12};
        const int32_t want[]={-1,INT32_MIN,0x12345678};
        int32_t got[3]={0,0,0};
        GgufCursor mem(bytes.data(),bytes.size());
        assert(mem.read_le_integral_array(got,3) && mem.pos()==bytes.size());
        assert(std::memcmp(got,want,sizeof(got))==0);
        for(bool buffered:{false,true}) {
            auto* f=std::tmpfile();assert(f);
            assert(std::fwrite(bytes.data(),1,bytes.size(),f)==bytes.size()); std::rewind(f);
            GgufCursor file(f,bytes.size());file.set_buffered_read(buffered);
            int32_t first=0;assert(file.read_i32(first)&&first==want[0]);
            assert(file.read_le_integral_array(got,2)&&got[0]==want[1]&&got[1]==want[2]);
            std::fclose(f);
        }
        GgufCursor cut(bytes.data(),bytes.size()-1);
        assert(!cut.read_le_integral_array(got,3)&&cut.pos()==0);
        assert(!cut.read_le_integral_array<int32_t>(nullptr,1));
        assert(!cut.read_le_integral_array(got,SIZE_MAX/sizeof(int32_t)+1));
        assert(cut.read_le_integral_array<int32_t>(nullptr,0));
    }
    {
        // Field-limit rejection happens after only the wire length; no
        // output allocation/write and no metadata budget charge.
        std::vector<uint8_t> blob;
        append_le_u64(blob, 6);
        blob.insert(blob.end(), {'a','b',0,'c','d','e'});
        GgufCursorLimits limits;
        limits.max_total_kv_bytes=14;
        GgufCursor rejected(blob.data(),blob.size(),limits);
        std::string out="sentinel",error;
        assert(!rejected.read_string_bounded(out,5,true,&error));
        assert(rejected.pos()==8 && out=="sentinel" && rejected.charge_kv_bytes(14));
        GgufCursor mem(blob.data(),blob.size(),limits);
        assert(mem.read_string_bounded(out,6,true,&error));
        assert(out==std::string("ab\0cde",6) && mem.pos()==blob.size());
        assert(!mem.charge_kv_bytes(1));
        for (bool buffered : {false,true}) {
            auto* f=std::tmpfile(); assert(f);
            assert(std::fwrite(blob.data(),1,blob.size(),f)==blob.size()); std::rewind(f);
            GgufCursor file(f,blob.size(),limits); file.set_buffered_read(buffered);
            std::string file_out;
            assert(file.read_string_bounded(file_out,6,true,&error));
            assert(file_out==out && file.pos()==mem.pos());
            std::fclose(f);
        }
        GgufCursor truncated(blob.data(),blob.size()-1,limits);
        assert(!truncated.read_string_bounded(out,6,true,&error) && out==std::string("ab\0cde",6));
    }
    // Bulk reads after scalar read-ahead must span any number of cache
    // blocks. A mid-stream toggle is ignored, as documented by the cursor.
    {
        std::vector<uint8_t> bytes(65537), got(bytes.size());
        for (size_t i=0;i<bytes.size();++i) bytes[i]=static_cast<uint8_t>(i%251);
        for (size_t prefix : {size_t(0),size_t(1),size_t(16383),size_t(16384),size_t(16385)}) {
            auto* f=make_mem_tmpfile(bytes);
            GgufCursor cur(f,bytes.size());cur.set_buffered_read(true);
            assert(cur.read_bytes(got.data(),prefix));
            if (prefix) cur.set_buffered_read(false);
            assert(cur.read_bytes(got.data()+prefix,got.size()-prefix));
            assert(got==bytes && cur.pos()==bytes.size());
            std::fclose(f);
        }
        bytes.resize(4500);
        auto* f=make_mem_tmpfile(bytes);
        GgufCursor cur(f,65537);cur.set_buffered_skip(true);
        assert(!cur.skip_bytes(8192) && cur.pos()==bytes.size());
        std::fclose(f);
    }
    {
        // Skipping uninteresting metadata must not bypass wire validation.
        const uint32_t boolean=static_cast<uint32_t>(GgufValueType::Bool);
        std::vector<uint8_t> bytes(4097,1);bytes.back()=2;
        GgufCursor mem(bytes.data(),bytes.size());
        assert(!mem.skip_array_elements(boolean,bytes.size()));
        for(bool buffered : {false,true}) {
            auto* f=make_mem_tmpfile(bytes);
            GgufCursor file(f,bytes.size());file.set_buffered_read(buffered);
            assert(!file.skip_array_elements(boolean,bytes.size()) && file.pos()==mem.pos());
            std::fclose(f);
        }
        const uint8_t invalid=2;
        GgufCursor cur(&invalid,1);
        assert(!cur.skip_value(boolean));
        assert(!cur.skip_array_elements(99,0));
        GgufCursorLimits limit;limit.max_array_elements=1;limit.max_array_depth=1;
        GgufCursor limited(bytes.data(),bytes.size(),limit);
        assert(!limited.skip_array_elements(0,2));
        assert(!limited.skip_array_elements(0,1));
    }
    static_assert(is_valid_gguf_value_type(0u));
    static_assert(is_valid_gguf_value_type(12u));
    static_assert(!is_valid_gguf_value_type(13u));
    static_assert(gguf_fixed_scalar_bytes(GgufValueType::Bool) == 1u);
    static_assert(gguf_fixed_scalar_bytes(GgufValueType::Uint16) == 2u);
    static_assert(gguf_fixed_scalar_bytes(GgufValueType::Float32) == 4u);
    static_assert(gguf_fixed_scalar_bytes(GgufValueType::Float64) == 8u);
    static_assert(gguf_fixed_scalar_bytes(GgufValueType::String) == 0u);
    static_assert(min_bytes_for_gguf_value_type(GgufValueType::String) == 8u);
    static_assert(min_bytes_for_gguf_value_type(GgufValueType::Array) == 12u);

    // 1. Valid stream: header + string + scalar + skip(String) + skip(fixed Array) + skip(string Array) + sentinel
    std::vector<uint8_t> buf;
    append_le_u32(buf, kGgufMagic);
    append_le_u32(buf, 3u);     // version 3
    append_le_u64(buf, 4ull);   // tensor_count
    append_le_u64(buf, 2ull);   // kv_count
    append_gguf_str(buf, "strata.arch");
    const float fval = 3.5f;
    append_le_u32(buf, std::bit_cast<uint32_t>(fval));
    buf.push_back(1u);  // bool true
    // Skippable string
    append_gguf_str(buf, "skip-me-string");
    // Skippable fixed-width array of 3 uint32s
    append_le_u32(buf, static_cast<uint32_t>(GgufValueType::Uint32));
    append_le_u64(buf, 3ull);
    append_le_u32(buf, 11u);
    append_le_u32(buf, 22u);
    append_le_u32(buf, 33u);
    // Skippable nested array of 2 strings
    append_le_u32(buf, static_cast<uint32_t>(GgufValueType::String));
    append_le_u64(buf, 2ull);
    append_gguf_str(buf, "alpha");
    append_gguf_str(buf, "beta");
    // Sentinel
    append_le_u32(buf, 0xCAFEBABEu);

    {
        std::FILE* f = make_mem_tmpfile(buf);
        GgufCursor cur(f, static_cast<uint64_t>(buf.size()));
        std::string err;
        GgufHeader hdr{};
        assert(cur.read_header(hdr, &err));
        assert(hdr.magic == kGgufMagic && hdr.version == 3u &&
               hdr.tensor_count == 4ull && hdr.kv_count == 2ull);

        std::string key;
        assert(cur.read_string(key, true, &err) && key == "strata.arch");

        float got_f = 0.0f;
        bool got_b = false;
        assert(cur.read_f32(got_f, &err) && got_f == 3.5f);
        assert(cur.read_bool(got_b, &err) && got_b);

        assert(cur.skip_value(static_cast<uint32_t>(GgufValueType::String), 0u, &err));
        assert(cur.skip_value(static_cast<uint32_t>(GgufValueType::Array), 0u, &err));
        assert(cur.skip_value(static_cast<uint32_t>(GgufValueType::Array), 0u, &err));

        uint32_t sentinel = 0u;
        assert(cur.read_u32(sentinel, &err) && sentinel == 0xCAFEBABEu);
        assert(cur.remaining() == 0ull);
        assert(!cur.read_u8(buf[0], &err));  // EOF
        assert(!cur.skip_bytes(1ull, &err)); // EOF
        std::fclose(f);
    }

    // 2. Header validation failures: too small, bad magic, unsupported version
    {
        std::vector<uint8_t> tiny(16u, 0u);
        std::FILE* f = make_mem_tmpfile(tiny);
        GgufCursor cur(f, static_cast<uint64_t>(tiny.size()));
        GgufHeader hdr{};
        std::string err;
        assert(!cur.read_header(hdr, &err));
        std::fclose(f);
    }
    {
        std::vector<uint8_t> bad_magic(24u, 0u);
        std::FILE* f = make_mem_tmpfile(bad_magic);
        GgufCursor cur(f, static_cast<uint64_t>(bad_magic.size()));
        GgufHeader hdr{};
        std::string err;
        assert(!cur.read_header(hdr, &err));
        std::fclose(f);
    }
    {
        std::vector<uint8_t> bad_ver;
        append_le_u32(bad_ver, kGgufMagic);
        append_le_u32(bad_ver, 1u);  // v1 unsupported
        append_le_u64(bad_ver, 0ull);
        append_le_u64(bad_ver, 0ull);
        std::FILE* f = make_mem_tmpfile(bad_ver);
        GgufCursor cur(f, static_cast<uint64_t>(bad_ver.size()));
        GgufHeader hdr{};
        std::string err;
        assert(!cur.read_header(hdr, &err));
        std::fclose(f);
    }

    // 3. String bounds, KV budget cap, invalid bool, unknown value type, array count/depth/overflow
    {
        std::vector<uint8_t> sb;
        append_le_u64(sb, 100ull);  // claims 100 bytes
        sb.resize(sb.size() + 16u, 'x');
        std::FILE* f = make_mem_tmpfile(sb);
        GgufCursorLimits lim{};
        lim.max_string_bytes = 64ull;
        GgufCursor cur(f, static_cast<uint64_t>(sb.size()), lim);
        std::string s, err;
        assert(!cur.read_string(s, true, &err));  // exceeds max_string_bytes
        std::fclose(f);
    }
    {
        std::vector<uint8_t> sb;
        append_le_u64(sb, 32ull);  // within max_string_bytes, exceeds remaining (4 bytes)
        sb.resize(sb.size() + 4u, 'x');
        std::FILE* f = make_mem_tmpfile(sb);
        GgufCursor cur(f, static_cast<uint64_t>(sb.size()));
        std::string s, err;
        assert(!cur.read_string(s, true, &err));  // exceeds remaining
        std::fclose(f);
    }
    {
        std::vector<uint8_t> kb;
        append_gguf_str(kb, "12345678");
        std::FILE* f = make_mem_tmpfile(kb);
        GgufCursorLimits lim{};
        lim.max_total_kv_bytes = 12ull;  // 8 + 8 = 16 > 12
        GgufCursor cur(f, static_cast<uint64_t>(kb.size()), lim);
        std::string s, err;
        assert(!cur.read_string(s, true, &err));  // KV budget exceeded
        std::fclose(f);
    }
    {
        std::vector<uint8_t> bb = {2u};
        std::FILE* f = make_mem_tmpfile(bb);
        GgufCursor cur(f, 1ull);
        bool b = false;
        std::string err;
        assert(!cur.read_bool(b, &err));  // invalid bool byte
        std::fclose(f);
    }
    {
        // Array byte-size multiplication overflow: elem_type = Uint64 (8B), count = UINT64_MAX / 4
        std::vector<uint8_t> ov;
        append_le_u32(ov, static_cast<uint32_t>(GgufValueType::Uint64));
        append_le_u64(ov, (std::numeric_limits<uint64_t>::max() / 4ull) + 1ull);
        std::FILE* f = make_mem_tmpfile(ov);
        GgufCursorLimits lim{};
        lim.max_array_elements = std::numeric_limits<uint64_t>::max();
        GgufCursor cur(f, static_cast<uint64_t>(ov.size()), lim);
        std::string err;
        assert(!cur.skip_value(static_cast<uint32_t>(GgufValueType::Array), 0u, &err));
        std::fclose(f);
    }
    {
        // Depth limit & unknown value type
        std::vector<uint8_t> dummy(16u, 0u);
        std::FILE* f = make_mem_tmpfile(dummy);
        GgufCursor cur(f, static_cast<uint64_t>(dummy.size()));
        std::string err;
        assert(!cur.skip_value(static_cast<uint32_t>(GgufValueType::Uint32),
                               kGgufMaxArrayDepth, &err));
        assert(!cur.skip_value(static_cast<uint32_t>(GgufValueType::Uint32),
                               kGgufMaxArrayDepth + 1u, &err));
        assert(!cur.skip_value(99u, 0u, &err));
        assert(min_bytes_for_gguf_value_type(static_cast<GgufValueType>(99u)) == 0ULL);
        std::fclose(f);
    }
    {
        // Null file handle produces dedicated error message
        GgufCursor cur(static_cast<std::FILE*>(nullptr), 16ull);
        std::string err;
        assert(!cur.skip_bytes(1ull, &err));
        assert(err.find("null") != std::string::npos);
    }
}

// ============================================================================
// 9. strata/common/radix_cache_core.hpp (Wave 2)
// ============================================================================

void test_radix_cache_core() {
    using namespace strata::common;

    // splitmix64_mix determinism & avalanche
    static_assert(splitmix64_mix(0ull) == 0xE220A8397B1DCDAFull);
    static_assert(splitmix64_mix(0ull) != splitmix64_mix(1ull));

    // hash_token_chunk_splitmix64: order, length, and empty sensitivity
    const int32_t tok_a[] = {10, 20, 30, 40};
    const int32_t tok_b[] = {10, 30, 20, 40};
    const int32_t tok_c[] = {10, 20, 30};
    assert(hash_token_chunk_splitmix64<int32_t>(nullptr, 0u) == 0x9E3779B97F4A7C15ULL);
    assert(hash_token_chunk_splitmix64(tok_a, 4u) == hash_token_chunk_splitmix64(tok_a, 4u));
    assert(hash_token_chunk_splitmix64(tok_a, 4u) != hash_token_chunk_splitmix64(tok_b, 4u));
    assert(hash_token_chunk_splitmix64(tok_a, 4u) != hash_token_chunk_splitmix64(tok_c, 3u));

    // fnv1a64_tokens: byte-level parity with standard FNV-1a and multi-byte token order sensitivity
    const uint8_t foobar[] = {'f', 'o', 'o', 'b', 'a', 'r'};
    assert(fnv1a64_tokens(foobar, 6u) == 0x85944171f73967e8ULL);
    assert(fnv1a64_tokens(tok_a, 4u) != fnv1a64_tokens(tok_b, 4u));
    assert(fnv1a64_tokens(tok_a, 4u, 12345ull) != fnv1a64_tokens(tok_a, 4u));

    // common_prefix_length
    const int32_t p1[] = {1, 2, 3, 4};
    const int32_t p2[] = {1, 2, 9, 4};
    const int32_t p3[] = {1, 2};
    assert(common_prefix_length(p1, 4u, p1, 4u) == 4u);
    assert(common_prefix_length(p1, 4u, p2, 4u) == 2u);
    assert(common_prefix_length(p1, 4u, p3, 2u) == 2u);
    assert(common_prefix_length(p2, 4u, tok_a, 4u) == 0u);
    assert(common_prefix_length<int32_t>(nullptr, 0u, p1, 4u) == 0u);

    // sat_sub_size
    static_assert(sat_sub_size(10u, 3u) == 7u);
    static_assert(sat_sub_size(5u, 5u) == 0u);
    static_assert(sat_sub_size(2u, 9u) == 0u);

    // LruLeafIndex: insert, tie-breaking oldest, touch (update_tick), erase, clear
    LruLeafIndex lru;
    assert(lru.empty() && lru.size() == 0u && !lru.oldest().has_value());
    lru.insert(10ull, 200ull);
    lru.insert(5ull, 300ull);
    lru.insert(5ull, 100ull);  // same tick as node 300, lower node_id -> comes first
    assert(lru.size() == 3u);
    assert(lru.contains(5ull, 100ull));
    assert(lru.oldest().has_value());
    assert(lru.oldest()->first == 5ull && lru.oldest()->second == 100ull);

    // Touch node 100 from tick 5 -> tick 20
    lru.update_tick(5ull, 20ull, 100ull);
    assert(!lru.contains(5ull, 100ull) && lru.contains(20ull, 100ull));
    assert(lru.oldest()->first == 5ull && lru.oldest()->second == 300ull);

    // Evict oldest (5, 300)
    const auto victim = *lru.oldest();
    lru.erase(victim.first, victim.second);
    assert(lru.size() == 2u && !lru.contains(5ull, 300ull));
    assert(lru.oldest()->first == 10ull && lru.oldest()->second == 200ull);

    lru.clear();
    assert(lru.empty() && !lru.oldest().has_value());
}

// ============================================================================
// 10. strata/common/pinned_extent_ring.hpp (Wave 2)
// ============================================================================

void test_pinned_extent_ring() {
    using namespace strata::common;

    // PinnedExtentTable coalescing, binary-search lookup, overflow, and capacity bounds
    PinnedExtentTable<uint64_t, 4u> tbl;
    assert(tbl.size() == 0u);
    assert(!tbl.register_range(100ull, 0ull));  // zero length rejected
    assert(!tbl.register_range(std::numeric_limits<uint64_t>::max(), 1ull));  // overflow rejected
    assert(!tbl.contains(100ull, 10ull));
    assert(!tbl.contains(100ull, 0ull));

    // Out-of-order inserts stay sorted
    assert(tbl.register_range(300ull, 100ull));  // [300, 400)
    assert(tbl.register_range(100ull, 100ull));  // [100, 200)
    assert(tbl.size() == 2u);
    assert(tbl.extent(0u).begin == 100ull && tbl.extent(0u).end == 200ull);
    assert(tbl.extent(1u).begin == 300ull && tbl.extent(1u).end == 400ull);
    assert(tbl.contains(120ull, 50ull));
    assert(!tbl.contains(150ull, 100ull));  // crosses gap [200, 300)

    // Touching range [200, 300) bridges both into single [100, 400)
    assert(tbl.register_range(200ull, 100ull));
    assert(tbl.size() == 1u);
    assert(tbl.extent(0u).begin == 100ull && tbl.extent(0u).end == 400ull);
    assert(tbl.contains(100ull, 300ull));
    assert(!tbl.contains(99ull, 2ull));
    assert(!tbl.contains(399ull, 2ull));

    // Fill to capacity (4 disjoint extents)
    assert(tbl.register_range(500ull, 50ull));
    assert(tbl.register_range(700ull, 50ull));
    assert(tbl.register_range(900ull, 50ull));
    assert(tbl.size() == 4u);
    assert(!tbl.register_range(1100ull, 50ull));  // capacity exceeded for new disjoint extent
    // Coalescing insert still succeeds when full and compacts multiple extents
    assert(tbl.register_range(520ull, 400ull));   // merges [500,550), [700,750), [900,950) -> [500, 950)
    assert(tbl.size() == 2u);
    assert(tbl.extent(1u).begin == 500ull && tbl.extent(1u).end == 950ull);
    assert(tbl.contains(500ull, 450ull));

    tbl.clear();
    assert(tbl.size() == 0u && !tbl.contains(100ull, 10ull));

    // StagingRingCursor: bank/slot/epoch/wraparound & linear offset math
    StagingRingCursor<3u, 4u> ring;
    static_assert(StagingRingCursor<3u, 4u>::kTotalSlots == 12u);
    static_assert(StagingRingCursor<3u, 4u>::linear_slot_index(2u, 3u) == 11u);
    static_assert(StagingRingCursor<3u, 4u>::slot_offset_bytes(1u, 2u, 4096u) == 6u * 4096u);

    assert(ring.cur_bank() == 0u && ring.cur_slot() == 0u && ring.epoch() == 0ull);
    assert(!ring.bank_full() && !ring.bank_busy(0u));

    for (uint32_t s = 0u; s < 4u; ++s) {
        assert(!ring.bank_full());
        assert(ring.advance_slot() == s);
    }
    assert(ring.bank_full() && ring.cur_slot() == 4u);

    ring.bank_event(0u) = StagingEventHandle{42ull, true, false};
    assert(ring.flip_bank() == 1u);
    assert(ring.bank_busy(0u) && !ring.bank_busy(1u));
    assert(ring.cur_slot() == 0u && ring.epoch() == 1ull);
    assert(ring.bank_event(0u).id == 42ull && ring.bank_event(0u).recorded);

    assert(ring.flip_bank() == 2u && ring.epoch() == 2ull);
    assert(ring.flip_bank() == 0u && ring.epoch() == 3ull);  // wraparound to bank 0
    assert(ring.bank_busy(0u) && ring.bank_busy(1u) && ring.bank_busy(2u));

    ring.set_bank_busy(0u, false);
    ring.set_bank_busy(99u, true);  // out-of-range safely ignored
    assert(!ring.bank_busy(0u) && !ring.bank_busy(99u));

    assert(ring.advance_slot() == 0u);
    ring.reset_cur_slot();
    assert(ring.cur_slot() == 0u);

    ring.reset();
    assert(ring.cur_bank() == 0u && ring.cur_slot() == 0u && ring.epoch() == 0ull);
    assert(!ring.bank_busy(0u) && !ring.bank_busy(1u) && !ring.bank_busy(2u));
    assert(ring.bank_event(0u).id == 0ull && !ring.bank_event(0u).recorded && ring.bank_event(0u).completed);
}


// ============================================================================
// 11. Wave 4 Adversarial Regression Tests (Hostile Inputs & Edge Cases)
// ============================================================================

void test_wave4_adversarial_edge_cases() {
    using namespace strata::common;

    // 1. gguf_wire.hpp: null dst, read_header after advance, budget overflow, truncated non-scalar array
    {
        std::vector<uint8_t> buf(32u, 0u);
        std::FILE* f = make_mem_tmpfile(buf);
        GgufCursor cur(f, static_cast<uint64_t>(buf.size()));
        std::string err;
        assert(!cur.read_bytes(nullptr, 4u, &err));  // null dst with n > 0 rejected
        assert(cur.read_bytes(nullptr, 0u, &err));   // n == 0 still allowed
        assert(cur.skip_bytes(16ull, &err));
        GgufHeader hdr{};
        assert(!cur.read_header(hdr, &err));         // remaining() == 16 < 24 rejected
        std::fclose(f);
    }
    {
        // Truncated Array of String claiming count = 1,000,000 in a 12-byte buffer -> O(1) reject
        std::vector<uint8_t> adv;
        append_le_u32(adv, static_cast<uint32_t>(GgufValueType::String));
        append_le_u64(adv, 1000000ull);
        std::FILE* f = make_mem_tmpfile(adv);
        GgufCursor cur(f, static_cast<uint64_t>(adv.size()));
        std::string err;
        assert(!cur.skip_value(static_cast<uint32_t>(GgufValueType::Array), 0u, &err));
        std::fclose(f);
    }
    {
        // Truncated nested Array of Array claiming count = UINT64_MAX / 4 -> overflow rejected
        std::vector<uint8_t> adv;
        append_le_u32(adv, static_cast<uint32_t>(GgufValueType::Array));
        append_le_u64(adv, (std::numeric_limits<uint64_t>::max() / 4ull) + 1ull);
        std::FILE* f = make_mem_tmpfile(adv);
        GgufCursorLimits lim{};
        lim.max_array_elements = std::numeric_limits<uint64_t>::max();
        GgufCursor cur(f, static_cast<uint64_t>(adv.size()), lim);
        std::string err;
        assert(!cur.skip_value(static_cast<uint32_t>(GgufValueType::Array), 0u, &err));
        std::fclose(f);
    }

    // 2. safetensors_core.hpp: Windows drive prefix, control chars, shape overflow before zero dim
    assert(!is_safe_shard_filename("C:evil.safetensors"));
    assert(!is_safe_shard_filename("sub/a:b.safetensors"));
    assert(!is_safe_shard_filename("model\n.safetensors"));
    assert(!is_safe_shard_filename("model\r.safetensors"));
    assert(!is_safe_shard_filename(std::string_view("model\x7f.safetensors", 18u)));
    assert(is_safe_shard_filename("shards/model-00001-of-00002.safetensors"));
    {
        uint64_t bytes = 123ull;
        const std::vector<uint64_t> ov_then_zero = {std::numeric_limits<uint64_t>::max(), 2ull, 0ull};
        // A zero dimension determines the exact element count regardless
        // of its position (R10's order-independent empty-tensor contract).
        assert(compute_exact_safetensors_byte_length("F16", ov_then_zero, bytes) && bytes == 0ull);
        const std::vector<uint64_t> zero_then_ov = {0ull, std::numeric_limits<uint64_t>::max(), 2ull};
        assert(compute_exact_safetensors_byte_length("F16", zero_then_ov, bytes) && bytes == 0ull);
        assert(!compute_exact_safetensors_byte_length("F16", {std::numeric_limits<uint64_t>::max(), 2ull}, bytes));
    }

    // 3. http_json_core.hpp: strict numeric edge cases, NaN bounds, SSE newline injection, control escaping
    {
        int64_t iv = 0;
        assert(parse_i64_strict("-9223372036854775808", std::numeric_limits<int64_t>::min(),
                                std::numeric_limits<int64_t>::max(), iv) &&
               iv == std::numeric_limits<int64_t>::min());
        assert(parse_i64_strict("9223372036854775807", std::numeric_limits<int64_t>::min(),
                                std::numeric_limits<int64_t>::max(), iv) &&
               iv == std::numeric_limits<int64_t>::max());
        assert(!parse_i64_strict("9223372036854775808", std::numeric_limits<int64_t>::min(),
                                 std::numeric_limits<int64_t>::max(), iv));
        assert(!parse_i64_strict("-9223372036854775809", std::numeric_limits<int64_t>::min(),
                                 std::numeric_limits<int64_t>::max(), iv));
        assert(!parse_i64_strict(" 1", -10, 10, iv));
        assert(!parse_i64_strict("+1", -10, 10, iv));
        assert(!parse_i64_strict("1x", -10, 10, iv));

        uint64_t uv = 0u;
        assert(parse_u64_strict("18446744073709551615", 0u, std::numeric_limits<uint64_t>::max(), uv) &&
               uv == std::numeric_limits<uint64_t>::max());
        assert(!parse_u64_strict("18446744073709551616", 0u, std::numeric_limits<uint64_t>::max(), uv));
        assert(!parse_u64_strict("-1", 0u, std::numeric_limits<uint64_t>::max(), uv));

        double dv = 0.0;
        assert(!parse_f64_strict("1.0", std::numeric_limits<double>::quiet_NaN(), 10.0, dv));
        assert(!parse_f64_strict("1.0", 0.0, std::numeric_limits<double>::quiet_NaN(), dv));
        assert(!parse_f64_strict("-inf", -1e9, 1e9, dv));
        assert(!parse_f64_strict("nan", -1e9, 1e9, dv));
        assert(!parse_f64_strict("0x1p4", -1e9, 1e9, dv));
        assert(!parse_f64_strict(" 1.0", -1e9, 1e9, dv));
        assert(!parse_f64_strict("1e400", -1e308, 1e308, dv));
        assert(!parse_f64_strict(std::string_view("1.5\0junk", 8u), 0.0, 10.0, dv));

        // SSE newline/CRLF injection neutralized into separate data: lines
        assert(format_sse_data_frame("a\nb\r\nc\rd") == "data: a\ndata: b\ndata: c\ndata: d\n\n");
        // Control char escaping covers 0x00 and 0x1F
        assert(json_escape(std::string_view("\x00\x1f", 2u)) == "\\u0000\\u001f");
    }

    // 4. serve_line_protocol.hpp: negative seed, hex/whitespace/NUL injection, pct_decode, AsyncLineInput
    {
        CommonGenSamplingParams p{};
        std::string err;
        assert(parse_common_kv("seed", "-1", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("seed", "+1", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("seed", " 42", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("seed", std::string_view("42\0x", 4u), p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("temperature", "0x1p4", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("temperature", " 0.5", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("temperature", "+0.5", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("temperature", "nan", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("temperature", std::string_view("0.5\0x", 5u), p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("penalty_last_n", " 64", p, err) == CommonKvStatus::Error);
        assert(parse_common_kv("penalty_last_n", std::string_view("64\0x", 4u), p, err) == CommonKvStatus::Error);

        // parse_token_id_list clears out on mid-list error
        std::vector<int> ids = {99};
        assert(!parse_token_id_list("1,2,bad", ids, &err) && ids.empty());
        assert(!parse_token_id_list("1,2,", ids, &err) && ids.empty());

        // pct_decode truncated % and invalid hex preserved safely
        assert(pct_decode("%") == "%");
        assert(pct_decode("%2") == "%2");
        assert(pct_decode("%ZZ") == "%ZZ");
        assert(pct_decode("a%20b%25") == "a b%");

        // AsyncLineInput double-start guard, STOP, QUIT, EOF without deadlock
        std::istringstream iss("HELLO\nSTOP\nQUIT\nAFTER_QUIT\n");
        AsyncLineInput ali;
        ali.start(iss);
        ali.start(iss);  // second start() must be a safe no-op
        std::string line;
        assert(ali.next(line) && line == "HELLO");
        assert(ali.next(line) && line == "QUIT");
        assert(ali.stop.load(std::memory_order_relaxed));
        assert(!ali.next(line));  // EOF cleanly reached
        assert(ali.at_eof());
    }

    // 5. sampling_primitives.hpp: NaN/Inf/empty argmax, penalty edge cases, loop detector bounds
    {
        bool valid = true;
        assert(argmax_logits(nullptr, 0u, &valid) == 0u && !valid);
        const float all_ninf[3] = {-std::numeric_limits<float>::infinity(),
                                   std::numeric_limits<float>::quiet_NaN(),
                                   -std::numeric_limits<float>::infinity()};
        assert(argmax_logits(all_ninf, 3u, &valid) == 0u && !valid);
        const float with_pinf[3] = {100.0f, std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::infinity()};
        assert(argmax_logits(with_pinf, 3u, &valid) == 1u && valid);

        // apply_penalty_window: last_n == 0, last_n == INT_MIN, negative/huge token IDs
        float lg[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<int> scratch;
        PenaltyConfig cfg{};
        cfg.repeat = 2.0f;
        cfg.last_n = 0;
        const int bad_toks[3] = {-5, 999999, 1};
        apply_penalty_window(lg, 4, cfg, bad_toks, 3, nullptr, 0, scratch);
        assert(lg[1] == 2.0f);  // last_n == 0 is a no-op
        cfg.last_n = std::numeric_limits<int>::min();
        apply_penalty_window(lg, 4, cfg, bad_toks, 3, nullptr, 0, scratch);
        assert(approx_eq(lg[1], 1.0f, 1e-6f));  // only valid token 1 penalized

        // RepetitionLoopDetector: needed == 0/1 does not false-positive, huge threshold safe
        LoopDetectorConfig lcfg{};
        lcfg.min_consecutive_repeats_unigram = 0u;
        lcfg.min_consecutive_repeats_short = 1u;
        lcfg.min_window_occurrences = std::numeric_limits<uint32_t>::max();
        lcfg.min_template_repeats = 0u;
        RepetitionLoopDetector det(lcfg);
        assert(!det.observe_token(1u).loop_detected);
        assert(!det.observe_token(2u).loop_detected);
        std::string giant_word(100000u, 'a');
        assert(!det.observe_text(giant_word).loop_detected);
        assert(!det.flush_text().loop_detected);
    }

    // 6. radix_cache_core.hpp: nullptr with count > 0 safety
    assert(hash_token_chunk_splitmix64<int32_t>(nullptr, 10u) == 0x9E3779B97F4A7C15ULL);
    assert(fnv1a64_tokens<int32_t>(nullptr, 10u, 777ull) == 777ull);
    assert(common_prefix_length<int32_t>(nullptr, 5u, nullptr, 5u) == 0u);

    // 7. pinned_extent_ring.hpp: capacity=0 table, advance_slot saturation, OOB bank_event
    {
        PinnedExtentTable<uint64_t, 0u> zero_tbl;
        assert(!zero_tbl.register_range(0ull, 64ull));
        assert(!zero_tbl.contains(0ull, 64ull));

        StagingRingCursor<2u, 2u> ring;
        assert(ring.advance_slot() == 0u);
        assert(ring.advance_slot() == 1u);
        assert(ring.advance_slot() == 2u);  // saturated at SlotsPerBank
        assert(ring.cur_slot() == 2u);
        ring.bank_event(99u).id = 77ull;    // clamped safely, no UB
        assert(ring.bank_event(1u).id == 77ull);
    }

    // 8. static_thread_pool.hpp: static_partition_range num_workers==0 and worker_id>=num_workers
    {
        uint32_t b = 123u, e = 456u;
        static_partition_range(100u, 0u, 0u, b, e);
        assert(b == 100u && e == 100u);
        static_partition_range(100u, 4u, 4u, b, e);
        assert(b == 100u && e == 100u);
    }

    // 9. host_helpers.hpp: INT_MIN/INT_MAX bounds, overflow, leading whitespace, errno preservation
    {
        constexpr const char* kAdvEnv = "STRATA_TEST_W4_ADV_INT";
        ::strata::platform::setenv_opt(kAdvEnv, "-2147483648", true);
        errno = EINVAL;
        assert(::strata::platform::parse_env_int(kAdvEnv, 0) == std::numeric_limits<int>::min());
        assert(errno == EINVAL);  // caller errno preserved

        ::strata::platform::setenv_opt(kAdvEnv, "2147483647", true);
        assert(::strata::platform::parse_env_int(kAdvEnv, 0) == std::numeric_limits<int>::max());
        ::strata::platform::setenv_opt(kAdvEnv, "2147483648", true);
        assert(::strata::platform::parse_env_int(kAdvEnv, -9) == -9);
        ::strata::platform::setenv_opt(kAdvEnv, "-2147483649", true);
        assert(::strata::platform::parse_env_int(kAdvEnv, -9) == -9);
        ::strata::platform::setenv_opt(kAdvEnv, " 42", true);
        assert(::strata::platform::parse_env_int(kAdvEnv, -9) == -9);
    }

    // 10. scalar_codecs.hpp + fp16.hpp: FP16 subnormals, -0.0, E8M0 subnormal/NaN
    {
        using namespace strata::quant;
        // Smallest positive FP16 subnormal: 2^-24
        assert(approx_eq(fp16_to_fp32_finite(0x0001u), std::ldexp(1.0f, -24), 1e-10f));
        assert(approx_eq(fp16_to_fp32_finite(0x8001u), -std::ldexp(1.0f, -24), 1e-10f));
        // Largest FP16 subnormal: 1023 * 2^-24
        assert(approx_eq(fp16_to_fp32_finite(0x03FFu), std::ldexp(1023.0f, -24), 1e-9f));
        // Negative zero preserved as finite 0
        assert(fp16_to_fp32_finite(0x8000u) == 0.0f && std::signbit(fp16_to_fp32_finite(0x8000u)));
        // E8M0 e=0 -> 2^-127 subnormal, e=255 -> 0.0f
        assert(e8m0_to_fp32(0u) == std::ldexp(1.0f, -127));
        assert(e8m0_to_fp32(255u) == 0.0f);
        assert(fp32_to_e8m0(std::numeric_limits<float>::quiet_NaN()) == 0u);
        assert(fp32_to_e8m0(-1.0f) == 0u);
    }
}

static void test_wave2_review_regressions() {
    using namespace strata::common;
    using namespace strata::quant;
    using namespace strata::gfx1101::cvt;

    // 1. checked_io.hpp: embedded NUL rejected, close preserves errno
    {
        RoFileDescriptor fd;
        errno = EACCES;
        assert(!fd.open(std::string("foo\0bar", 7u)));
        assert(errno == EINVAL);
    }

    // 2. http_json_core.hpp: RFC 9110 tchar, U+2028/U+2029 escape, subnormal parse_f64_strict
    {
        assert(has_valid_header_token("X-Custom_Header.1"));
        assert(!has_valid_header_token("Bad/Header"));
        assert(!has_valid_header_token("Bad;Header"));
        assert(!has_valid_header_token("Bad(Header)"));
        assert(json_escape("\xe2\x80\xa8\xe2\x80\xa9") == "\\u2028\\u2029");
        double dv = 0.0;
        errno = EDOM;
        assert(parse_f64_strict("1e-320", 0.0, 1.0, dv) && dv > 0.0);
        assert(errno == EDOM);
        assert(!parse_f64_strict("1e400", -1e308, 1e308, dv));
    }

    // 3. safetensors_core.hpp: Windows reserved device names, trailing dot/space, length & rank caps
    {
        assert(is_safe_shard_filename("model-00001-of-00002.safetensors"));
        assert(!is_safe_shard_filename("CON"));
        assert(!is_safe_shard_filename("nul.safetensors"));
        assert(!is_safe_shard_filename("sub/COM1.bin"));
        assert(!is_safe_shard_filename("shard.safetensors."));
        assert(!is_safe_shard_filename("shard.safetensors "));
        assert(!is_safe_shard_filename(std::string(4097u, 'a')));
        uint64_t bytes = 99ULL;
        std::vector<uint64_t> huge_rank(129u, 1ULL);
        assert(!compute_exact_safetensors_byte_length("F32", huge_rank, bytes) && bytes == 0ULL);
    }

    // 4. sampling_primitives.hpp: finite logit repeat overflow guard & Inf-Inf NaN guard
    {
        float lg[2] = {1.0f, -3.3e38f};
        std::vector<int> scratch;
        PenaltyConfig cfg{};
        cfg.repeat = 1e-40f;
        const int toks1[1] = {0};
        apply_penalty_window(lg, 2, cfg, toks1, 1, nullptr, 0, scratch);
        assert(std::isfinite(lg[0]));

        cfg.repeat = 1.1f;
        const int toks2[1] = {1};
        apply_penalty_window(lg, 2, cfg, toks2, 1, nullptr, 0, scratch);
        assert(std::isfinite(lg[1]));

        float inf_lg[1] = {std::numeric_limits<float>::infinity()};
        cfg.repeat = 1.0f;
        cfg.freq = 1e38f;
        cfg.present = 0.0f;
        const int toks3[1] = {0};
        apply_penalty_window(inf_lg, 1, cfg, toks3, 1, nullptr, 0, scratch);
        assert(!std::isnan(inf_lg[0]));
    }

    // 5. radix_cache_core.hpp: LruLeafIndex update_tick same-tick & extract
    {
        LruLeafIndex idx;
        idx.insert(10ULL, 1ULL);
        idx.update_tick(10ULL, 10ULL, 1ULL);
        assert(idx.size() == 1u && idx.contains(10ULL, 1ULL));
        idx.update_tick(10ULL, 20ULL, 1ULL);
        assert(idx.size() == 1u && !idx.contains(10ULL, 1ULL) && idx.contains(20ULL, 1ULL));
    }

    // 6. static_thread_pool.hpp: const lvalue callable compiles and runs
    {
        StaticThreadPool pool(2u);
        std::atomic<uint32_t> hits{0u};
        const auto fn = [&](uint32_t /*wid*/, uint32_t b, uint32_t e) {
            hits.fetch_add(e - b, std::memory_order_relaxed);
        };
        pool.parallel_for_static_with_worker(8u, fn);
        assert(hits.load() == 8u);
    }

    // 7. quant_cvt.cuh: NaN payload parity with _Float16 and bit-level float_to_ordered_u32
    {
        const float snan_zero_top = std::bit_cast<float>(0x7F800001u);
        assert(f32_to_f16_rne(snan_zero_top) == 0x7E00u);
        const float sub = std::bit_cast<float>(0x00000001u);
        assert(float_to_ordered_u32(sub) == 0x80000001u);
        assert(float_to_ordered_u32(snan_zero_top) == 0u);
    }

    // 8. scalar_codecs.hpp: fp32_to_e8m0(+Inf/NaN), ue4m3_to_fp32(0xFF), e8m0_to_fp32_half(255)
    {
        assert(fp32_to_e8m0(std::numeric_limits<float>::infinity()) == 254u);
        assert(fp32_to_e8m0(-std::numeric_limits<float>::infinity()) == 0u);
        assert(fp32_to_e8m0(std::numeric_limits<float>::quiet_NaN()) == 0u);
        assert(ue4m3_to_fp32(0xFFu) == 0.0f);
        assert(e8m0_to_fp32_half(255u) == 0.0f);
    }
}


void test_owned_string_map() {
    using strata::common::OwnedStringMap;
    using strata::common::find_string;
    OwnedStringMap<int> m;
    std::string input = "prefix.blk.012.mix.experts.weight.suffix";
    const std::string expected = "blk.012.mix.experts.weight";
    {
        const auto key = std::string_view(input).substr(7, expected.size());
        m.emplace(std::string(key), 17);
        assert(find_string(m, key)->second == 17);
        assert(find_string(m, key.substr(0, key.size()-1)) == m.end());
    }
    input.assign(input.size(), '#');
    const std::string nul_key{"a\0b", 3};
    m.emplace(nul_key, 42);
    assert(find_string(m, std::string_view(nul_key))->second == 42);
    assert(find_string(m, "a") == m.end());
    assert(find_string(m, expected)->second == 17);
    m.rehash(2048);
    auto copy = m;
    auto moved = std::move(copy);
    const auto& frozen = moved;
    assert(find_string(frozen, expected)->second == 17);
    find_string(moved, expected)->second = 18;
    assert(find_string(frozen, expected)->second == 18);
    assert(find_string(m, expected)->second == 17);
}

}  // namespace

int main() {
    test_gfx1101_arch_and_mem();
    test_gfx1101_wave32_dpp();
    test_gfx1101_fast_math();
    test_gfx1101_quant_cvt();
    test_gfx1101_wmma_tile();
    test_scalar_codecs();
    test_cpu_simd_and_thread_pool();
    test_io_prefetch_safetensors();
    test_sampling_http_line_protocol();
    test_platform_recipe_and_device_math();
    test_fwht_primitives();
    test_gguf_wire();
    test_owned_string_map();
    test_radix_cache_core();
    test_pinned_extent_ring();
    test_wave4_adversarial_edge_cases();
    test_wave2_review_regressions();
    std::printf("common_dedup_primitives_test: 17/17 test suites PASSED\n");
    return 0;
}
