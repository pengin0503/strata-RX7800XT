// engine/tests/pr19_lane02_kv_1m_test.cpp
// PR #19 Lane 02 (KV Cache & 1M Context Engine) Win11-portable C++17 verification suite:
//   1. Opt-in default OFF invariants (delta-KLD = 0 when OFF).
//   2. 4K-1M KV context budgets for BOTH Qwen4-35B-A3B and Qwen4-27B Dense strictly within
//      RX 7800 XT Safe HIP Cap (14848 MiB) + 32 GB DDR5 (25.5 GiB usable, <= 12 GiB WDDM pinned, 0-SSD wear).
//   3. Q4_0 and Q8 KV quantization scale-clamping edge cases (zeros, subnormals, extremes, NaN/Inf).
//   4. Octave KV gfx1101 invariants (LUT3/LUT4 v_perm_b32, FWHT, norm-preserving scale hardening, 4K-1M splits).
#include "strata/core/kv_1m_budget_planner.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_launch_geometry.hpp"
#include "strata/kernels/kv_stream_geometry.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Host reference matching hardened kv_q4.cu::q4_group scale clamping & quantization
struct Q4RefResult {
    uint16_t d_bits;
    float d_stored;
    std::array<uint8_t, 16> qs;
    std::array<float, 32> dequant;
};

Q4RefResult quant_dequant_q4_hardened(const std::array<float, 32>& in) {
    constexpr float kFp16MinSubnormal = 5.960464477539063e-8f;
    constexpr float kFp16MaxFinite    = 8188.0f;

    std::array<float, 32> xf{};
    float amax = 0.0f;
    float mval = 0.0f;
    for (int i = 0; i < 32; ++i) {
        xf[i] = std::isfinite(in[i]) ? in[i] : 0.0f;
        const float a = std::fabs(xf[i]);
        if (a > amax || (a == amax && xf[i] > mval)) {
            amax = a;
            mval = xf[i];
        }
    }
    float d = mval / -8.0f;
    if (!std::isfinite(d) || std::fabs(d) < kFp16MinSubnormal) {
        d = 0.0f;
    } else if (d > kFp16MaxFinite) {
        d = kFp16MaxFinite;
    } else if (d < -kFp16MaxFinite) {
        d = -kFp16MaxFinite;
    }
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    std::array<uint8_t, 32> qc{};
    for (int i = 0; i < 32; ++i) {
        const int q = static_cast<int>(std::trunc(xf[i] * id + 8.5f));
        qc[i] = static_cast<uint8_t>(q < 0 ? 0 : (q > 15 ? 15 : q));
    }
    Q4RefResult out{};
    out.d_bits = strata::kernels::f16_from_f32(d);
    out.d_stored = strata::kernels::f32_from_f16(out.d_bits);
    for (int i = 0; i < 16; ++i) {
        out.qs[i] = static_cast<uint8_t>(qc[i] | (qc[i + 16] << 4));
    }
    for (int i = 0; i < 32; ++i) {
        const uint8_t b = out.qs[i & 15];
        const int kq = (i < 16) ? ((b & 0x0F) - 8) : ((b >> 4) - 8);
        const uint16_t h = strata::kernels::f16_from_f32(static_cast<float>(kq) * out.d_stored);
        out.dequant[i] = strata::kernels::f32_from_f16(h);
    }
    return out;
}

// Host reference matching hardened kv_q8.cu::kv_append_q8_kernel scale clamping & quantization
struct Q8RefResult {
    uint16_t s_bits;
    float s_stored;
    std::array<int8_t, 64> codes;
    std::array<float, 64> dequant;
};

Q8RefResult quant_dequant_q8_hardened(const std::array<float, 64>& in) {
    constexpr float kFp16MinSubnormal = 5.960464477539063e-8f;
    constexpr float kFp16MaxFinite    = 515.5f;

    std::array<float, 64> xf{};
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        xf[i] = std::isfinite(in[i]) ? in[i] : 0.0f;
        amax = std::fmax(amax, std::fabs(xf[i]));
    }
    float scale = amax / 127.0f;
    if (!std::isfinite(scale) || scale < kFp16MinSubnormal) {
        scale = 0.0f;
    } else if (scale > kFp16MaxFinite) {
        scale = kFp16MaxFinite;
    }
    Q8RefResult out{};
    out.s_bits = strata::kernels::f16_from_f32(scale);
    out.s_stored = strata::kernels::f32_from_f16(out.s_bits);
    for (int i = 0; i < 64; ++i) {
        int q = 0;
        if (out.s_stored > 0.0f && std::isfinite(out.s_stored)) {
            q = static_cast<int>(std::nearbyint(xf[i] / out.s_stored));
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        out.codes[i] = static_cast<int8_t>(q);
        const uint16_t h = strata::kernels::f16_from_f32(static_cast<float>(q) * out.s_stored);
        out.dequant[i] = strata::kernels::f32_from_f16(h);
    }
    return out;
}

void test_opt_in_defaults() {
    check(!strata::core::kv1m::kv_1m_budget_planner_enabled(),
          "STRATA_KV_1M_PLANNER must default OFF");
    check(!strata::kernels::octave_gfx1101::octave_kv_gfx1101_enabled(),
          "STRATA_OCTAVE_KV_GFX1101 must default OFF");
}

void test_4k_to_1m_budgets_both_models() {
    using namespace strata::core::kv1m;

    // 1. Geometry-aware bytes per cell
    check(kv_bytes_per_cell(KvQuantFormat::Int8, 2, 256) == 1056u, "2H INT8 = 1056 B/cell");
    check(kv_bytes_per_cell(KvQuantFormat::K8V4, 2, 256) == 816u, "2H K8V4 = 816 B/cell");
    check(kv_bytes_per_cell(KvQuantFormat::OctaveK3V4, 2, 256) == 496u, "2H Octave-K3V4 = 496 B/cell");
    check(kv_bytes_per_cell(KvQuantFormat::Int8, 4, 256) == 2112u, "4H INT8 = 2112 B/cell");
    check(kv_bytes_per_cell(KvQuantFormat::K8V4, 4, 256) == 1632u, "4H K8V4 = 1632 B/cell");
    check(kv_bytes_per_cell(KvQuantFormat::OctaveK3V4, 4, 256) == 992u, "4H Octave-K3V4 = 992 B/cell");

    // 2. Qwen4-35B-A3B across full 4K..1M range
    for (int64_t ctx : kCtxCheckpointsFull) {
        const auto p = plan_qwen4_35b_1m_budget(
            ctx, KvQuantFormat::OctaveK3V4, PleQuantFormat::PleCp2, DrafterMode::DFlash2,
            IndexerStorageMode::Int8Fp16Scale, KvPlacementPolicy::AutoStreamOnOverflow);
        check(p.vram_within_safe_cap, "35B-A3B 4K-1M VRAM <= 14848 MiB");
        check(p.vram_total_used_mib <= kRx7800XtSafeHipCapMib + 1e-6, "35B-A3B exact VRAM cap");
        check(p.ram_within_usable_cap, "35B-A3B 4K-1M RAM <= 25.5 GiB usable");
        check(p.wddm_pinned_within_cap, "35B-A3B 4K-1M WDDM pinned <= 12 GiB");
        check(p.wddm_pinned_host_kv_mib == 0.0, "35B-A3B Host KV stays non-pinned pageable");
        check(p.zero_ssd, "35B-A3B 4K-1M 0-SSD wear");
        check(p.feasible, "35B-A3B 4K-1M Octave-K3V4 + PLE-CP2 feasible");
    }

    const auto m35_legacy = enumerate_qwen4_35b_1m_matrix();
    check(m35_legacy.size() == 90u, "35B-A3B legacy matrix has 90 plans");
    const auto m35_full = enumerate_qwen4_35b_4k_to_1m_matrix();
    check(m35_full.size() == 144u, "35B-A3B 4K-1M full matrix has 144 plans");

    // 3. Qwen4-27B Dense across full 4K..1M range
    for (int64_t ctx : kCtxCheckpointsFull) {
        const auto p = plan_qwen4_27b_dense_budget(
            ctx, KvQuantFormat::OctaveK3V4, DrafterMode::Mtp,
            IndexerStorageMode::Int8Fp16Scale, KvPlacementPolicy::AutoStreamOnOverflow);
        check(p.vram_within_safe_cap, "27B Dense 4K-1M VRAM <= 14848 MiB");
        check(p.vram_total_used_mib <= kRx7800XtSafeHipCapMib + 1e-6, "27B Dense exact VRAM cap");
        check(p.ram_within_usable_cap, "27B Dense 4K-1M RAM <= 25.5 GiB usable");
        check(p.wddm_pinned_within_cap, "27B Dense 4K-1M WDDM pinned <= 12 GiB");
        check(p.wddm_pinned_host_kv_mib == 0.0, "27B Dense Host KV stays non-pinned pageable");
        check(p.zero_ssd, "27B Dense 4K-1M 0-SSD wear");
        check(p.feasible, "27B Dense 4K-1M Octave-K3V4 feasible");
        check(p.vram_resident_layers + p.host_ram_layers == 64u, "27B Dense all 64 layers in VRAM+RAM");
    }

    const auto m27_full = enumerate_qwen4_27b_dense_matrix();
    check(m27_full.size() == 72u, "27B Dense 4K-1M full matrix has 72 plans");

    // 4. Negative / zero context edge cases
    const auto p_neg35 = plan_qwen4_35b_1m_budget(-1024, KvQuantFormat::Int8, PleQuantFormat::None, DrafterMode::None);
    check(p_neg35.ctx_tokens == 0 && std::isfinite(p_neg35.vram_total_used_mib), "35B negative ctx clamped safely");
    const auto p_neg27 = plan_qwen4_27b_dense_budget(-1024, KvQuantFormat::Int8, DrafterMode::None);
    check(p_neg27.ctx_tokens == 0 && std::isfinite(p_neg27.vram_total_used_mib), "27B negative ctx clamped safely");
}

void test_q4_q8_quantization_edge_cases() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // --- Q4_0 edge cases ---
    {
        // All zeros
        std::array<float, 32> zeros{};
        const auto r = quant_dequant_q4_hardened(zeros);
        check(r.d_bits == 0u && r.d_stored == 0.0f, "Q4 all-zero produces zero scale");
        for (float v : r.dequant) check(std::isfinite(v) && v == 0.0f, "Q4 all-zero dequant == 0");
    }
    {
        // Tiny subnormals (below 2^-24)
        std::array<float, 32> sub{};
        for (int i = 0; i < 32; ++i) sub[i] = (i % 2 == 0) ? 1e-30f : -1e-38f;
        const auto r = quant_dequant_q4_hardened(sub);
        check(std::isfinite(r.d_stored) && r.d_stored == 0.0f, "Q4 subnormal flushes scale cleanly to 0");
        for (float v : r.dequant) check(std::isfinite(v) && v == 0.0f, "Q4 subnormal dequant finite zero");
    }
    {
        // Huge finite extremes (above 8 * 8188)
        std::array<float, 32> huge{};
        for (int i = 0; i < 32; ++i) huge[i] = (i % 2 == 0) ? 1e12f : -1e12f;
        const auto r = quant_dequant_q4_hardened(huge);
        check(std::isfinite(r.d_stored) && std::fabs(r.d_stored) <= 8188.0f,
              "Q4 huge finite scale clamped <= 8188 (fp16-safe dequant)");
        for (float v : r.dequant) check(std::isfinite(v), "Q4 huge finite dequant stays finite");
    }
    {
        // Mixed NaN / +Inf / -Inf with normal values
        std::array<float, 32> mixed{};
        for (int i = 0; i < 32; ++i) mixed[i] = static_cast<float>(i - 16) * 0.25f;
        mixed[0] = qnan;
        mixed[7] = pinf;
        mixed[19] = ninf;
        const auto r = quant_dequant_q4_hardened(mixed);
        check(std::isfinite(r.d_stored) && r.d_stored != 0.0f, "Q4 NaN/Inf sanitized, normal scale preserved");
        for (float v : r.dequant) check(std::isfinite(v), "Q4 NaN/Inf dequant contains no NaN/Inf");
    }

    // --- Q8 edge cases ---
    {
        // All zeros
        std::array<float, 64> zeros{};
        const auto r = quant_dequant_q8_hardened(zeros);
        check(r.s_bits == 0u && r.s_stored == 0.0f, "Q8 all-zero produces zero scale");
        for (float v : r.dequant) check(std::isfinite(v) && v == 0.0f, "Q8 all-zero dequant == 0");
    }
    {
        // Tiny subnormals
        std::array<float, 64> sub{};
        for (int i = 0; i < 64; ++i) sub[i] = (i % 2 == 0) ? 1e-25f : -1e-35f;
        const auto r = quant_dequant_q8_hardened(sub);
        check(std::isfinite(r.s_stored) && r.s_stored == 0.0f, "Q8 subnormal flushes scale cleanly to 0");
        for (float v : r.dequant) check(std::isfinite(v) && v == 0.0f, "Q8 subnormal dequant finite zero");
    }
    {
        // Huge finite extremes
        std::array<float, 64> huge{};
        for (int i = 0; i < 64; ++i) huge[i] = (i % 2 == 0) ? 1e15f : -1e15f;
        const auto r = quant_dequant_q8_hardened(huge);
        check(std::isfinite(r.s_stored) && r.s_stored <= 515.5f,
              "Q8 huge finite scale clamped <= 515.5 (fp16-safe dequant)");
        for (float v : r.dequant) check(std::isfinite(v), "Q8 huge finite dequant stays finite");
    }
    {
        // Mixed NaN / +Inf / -Inf with normal values
        std::array<float, 64> mixed{};
        for (int i = 0; i < 64; ++i) mixed[i] = static_cast<float>(i - 32) * 0.1f;
        mixed[0] = qnan;
        mixed[15] = pinf;
        mixed[48] = ninf;
        const auto r = quant_dequant_q8_hardened(mixed);
        check(std::isfinite(r.s_stored) && r.s_stored > 0.0f, "Q8 NaN/Inf sanitized, normal scale preserved");
        for (float v : r.dequant) check(std::isfinite(v), "Q8 NaN/Inf dequant contains no NaN/Inf");
        check(r.codes[0] == 0 && r.codes[15] == 0 && r.codes[48] == 0, "Q8 poisoned lanes quantize to 0");
    }
}

void test_octave_kv_gfx1101_invariants() {
    using namespace strata::kernels::octave_gfx1101;

    // 1. Architecture support guard
    check(is_octave_rdna3_arch_supported("gfx1101"), "gfx1101 supported");
    check(is_octave_rdna3_arch_supported("gfx1100"), "gfx1100 supported");
    check(!is_octave_rdna3_arch_supported("gfx1030"), "gfx1030 rejected");
    check(!is_octave_rdna3_arch_supported(nullptr), "nullptr arch rejected");

    // 2. Adaptive WMMA split counts across 4K..1M on RX 7800 XT (60 CUs)
    check(gfx1101_wmma_splits_for_ctx(4096) == 30, "4K splits == 30");
    check(gfx1101_wmma_splits_for_ctx(16384) == 60, "16K splits == 60");
    check(gfx1101_wmma_splits_for_ctx(32768) == 120, "32K splits == 120");
    check(gfx1101_wmma_splits_for_ctx(1048576) == 120, "1M splits == 120");

    // 3. v_perm_b32 LUT3 & LUT4 exactness
    for (uint32_t c = 0; c < 8u; ++c) {
        const uint32_t packed = c | (c << 8) | (c << 16) | (c << 24);
        const uint32_t unpacked = unpack_lut3_4x(packed);
        const int8_t v = static_cast<int8_t>(unpacked & 0xFFu);
        check(v == kLut3[c], "LUT3 v_perm_b32 exact");
    }
    for (uint32_t c = 0; c < 16u; ++c) {
        const uint32_t packed = c | (c << 8) | (c << 16) | (c << 24);
        const uint32_t unpacked = unpack_lut4_4x(packed);
        const int8_t v = static_cast<int8_t>(unpacked & 0xFFu);
        check(v == kLut4[c], "LUT4 v_perm_b32 exact");
    }

    // 4. FWHT orthogonality & self-inverse (N = 64 and N = 256)
    for (int n : {64, 256}) {
        std::vector<float> orig(static_cast<size_t>(n));
        double norm0 = 0.0;
        for (int i = 0; i < n; ++i) {
            orig[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.37f) * 1.5f;
            norm0 += static_cast<double>(orig[static_cast<size_t>(i)]) * orig[static_cast<size_t>(i)];
        }
        std::vector<float> work = orig;
        fwht_inplace(work.data(), n);
        double norm1 = 0.0;
        for (float v : work) norm1 += static_cast<double>(v) * v;
        check(std::fabs(norm0 - norm1) < 1e-3, "FWHT preserves L2 norm");
        fwht_inplace(work.data(), n);
        float max_err = 0.0f;
        for (int i = 0; i < n; ++i) {
            max_err = std::fmax(max_err, std::fabs(work[static_cast<size_t>(i)] - orig[static_cast<size_t>(i)]));
        }
        check(max_err < 1e-4f, "FWHT is self-inverse");
    }

    // 5. Norm-preserving quantization + edge-case hardening (zeros, subnormals, huge, NaN/Inf)
    std::array<float, 64> normal_x{};
    double s2 = 0.0;
    for (int i = 0; i < 64; ++i) {
        normal_x[i] = std::cos(static_cast<float>(i) * 0.29f) * 2.0f;
        s2 += static_cast<double>(normal_x[i]) * normal_x[i];
    }
    std::array<uint8_t, 64> codes{};
    std::array<float, 64> recon{};
    for (int bits : {3, 4}) {
        const float sc = quantize_block_norm_preserving(normal_x.data(), 64, bits, codes.data());
        check(std::isfinite(sc) && sc > 0.0f && sc <= kScaleFp16MaxFinite, "Octave normal scale valid");
        dequantize_block(codes.data(), 64, bits, sc, recon.data());
        double dot = 0.0;
        for (int i = 0; i < 64; ++i) dot += static_cast<double>(normal_x[i]) * recon[i];
        check(std::fabs(dot - s2) / s2 < 1e-4, "Octave norm-preserving dot == ||x||^2");
    }

    // Edge cases: zero, subnormal, huge, NaN/Inf
    std::array<float, 64> zeros{};
    check(quantize_block_norm_preserving(zeros.data(), 64, 4, codes.data()) == 0.0f, "Octave zero -> scale 0");
    dequantize_block(codes.data(), 64, 4, 0.0f, recon.data());
    for (float v : recon) check(v == 0.0f, "Octave zero dequant == 0");

    std::array<float, 64> sub{};
    sub.fill(1e-30f);
    const float sc_sub = quantize_block_norm_preserving(sub.data(), 64, 3, codes.data());
    check(std::isfinite(sc_sub) && sc_sub == 0.0f, "Octave subnormal scale flushed to 0");

    std::array<float, 64> huge{};
    for (int i = 0; i < 64; ++i) huge[i] = (i % 2 == 0) ? 1e12f : -1e12f;
    const float sc_huge = quantize_block_norm_preserving(huge.data(), 64, 4, codes.data());
    check(std::isfinite(sc_huge) && sc_huge <= kScaleFp16MaxFinite, "Octave huge scale clamped <= 65504");

    std::array<float, 64> poisoned = normal_x;
    poisoned[0] = std::numeric_limits<float>::quiet_NaN();
    poisoned[1] = std::numeric_limits<float>::infinity();
    poisoned[2] = -std::numeric_limits<float>::infinity();
    const float sc_poison = quantize_block_norm_preserving(poisoned.data(), 64, 3, codes.data());
    check(std::isfinite(sc_poison) && sc_poison > 0.0f && sc_poison <= kScaleFp16MaxFinite,
          "Octave NaN/Inf sanitized cleanly");
    dequantize_block(codes.data(), 64, 3, sc_poison, recon.data());
    for (float v : recon) check(std::isfinite(v), "Octave poisoned dequant has no NaN/Inf");

    // 6. 1M Octave KV footprint fits within 25.5 GiB usable DDR5 for BOTH 35B-A3B and 27B Dense
    constexpr uint64_t kUsableDdr5Bytes = 26112ull * 1024ull * 1024ull;
    check(octave_kv_fits_budget(1048576, kQwen4_35BA3BSpec, kUsableDdr5Bytes),
          "Octave-K3V4 1M fits usable DDR5 for Qwen4-35B-A3B");
    check(octave_kv_fits_budget(1048576, kQwen4_27BDenseSpec, kUsableDdr5Bytes),
          "Octave-K3V4 1M fits usable DDR5 for Qwen4-27B Dense");
    check(octave_kv_total_bytes(1048576, kQwen4_27BDenseSpec) >
              octave_kv_total_bytes(1048576, kQwen4_35BA3BSpec),
          "27B Dense (16L x 4H) KV > 35B-A3B (10L x 2H) KV");
}

}  // namespace

int main() {
    using strata::kernels::kv_gather_grid;
    using strata::kernels::kv_step_chunk;
    using strata::kernels::rope_row_chunk;
    using strata::kernels::native_text_rope_shape;
    using strata::kernels::RopePositionLayout;
    check(RopePositionLayout{}.position_count(65536) == 65536, "dense RoPE positions include every row");
    check(RopePositionLayout{6, 24}.position_count(96) == 366, "strided positions include final head");
    check(RopePositionLayout{6, 24}.position_count(6) == 6, "one token includes every head");
    check(native_text_rope_shape(80, 48) && native_text_rope_shape(192, 192) &&
          !native_text_rope_shape(127, 64) && !native_text_rope_shape(128, 130), "actual rotary geometry");
    for (int n : {1, 32767, 32768, 65535, 65536, 1048576, INT32_MAX}) {
        for (int planes : {1, 2}) {
            int64_t done = 0;
            while (done < n) {
                const int c = kv_step_chunk(int(n - done), planes);
                if (c <= 0 || c * planes > 65535) break;
                done += c;
            }
            check(done == n, "KV chunk coverage up to 1M and int32 boundary");
        }
        int64_t done = 0;
        while (done < n) {
            const int c = rope_row_chunk(int(n - done));
            if (c <= 0 || c > 65535) break;
            done += c;
        }
        check(done == n, "RoPE row chunk covers every row");
    }
    for (int64_t ids : {1LL, 13LL, 32768LL, 1048576LL})
        for (int64_t heads : {1LL, 2LL, 6LL, 16LL})
            for (int vec : {4, 8, 16})
                check(kv_gather_grid(ids, heads, 256 / vec, 256) ==
                      uint32_t((ids * heads * (256 / vec) + 255) / 256),
                      "Q8 gather vector coverage");
    check(kv_gather_grid(INT32_MAX, 256, 1, 256) == uint32_t(INT32_MAX), "max CUDA grid");
    check(kv_gather_grid(INT32_MAX, 257, 1, 256) == 0, "beyond CUDA grid");
    check(kv_gather_grid(INT64_MAX, INT64_MAX, INT64_MAX, 256) == 0, "overflow before multiplication");
    check(kv_gather_grid(1, INT64_MAX, INT64_MAX, 256) == 0, "overflow per-row product");
    using namespace strata::kernels;
    auto f16=kv_page_runs(kKvF16,1,1,48);
    check(f16.n==2 && f16.bytes()==192 && f16.len[0]==96, "F16 small unpadded page geometry");
    auto q8=kv_page_runs(kKvInt8,1,1,64);
    check(q8.n==4 && q8.bytes()==132 && q8.len[2]==2, "Q8 two-byte scale planes");
    auto q4=kv_page_runs(kKvQ4,1,1,32);
    check(q4.n==2 && q4.bytes()==36 && q4.len[0]==18, "Q4 unaligned 18-byte planes");
    auto hybrid=kv_page_runs(kKvHybrid,1,1,64);
    check(hybrid.n==3 && hybrid.bytes()==102 && hybrid.len[2]==36, "hybrid actual wire planes");
    check(!kv_page_runs(kKvQ4,1,1,48).n && !kv_page_runs(kKvInt8,1,1,32).n,
          "reject invalid groups not arbitrary padding");
    check(kv_page_runs(kKvQ4,1,1,INT32_MAX-31).n==2, "packed run can exceed logical int32 bytes");
    check(!kv_page_runs(kKvF16,INT32_MAX,INT32_MAX,INT32_MAX).n &&
          !kv_page_runs(5,2,4,256).n, "overflow/unsupported wire geometry");
    check(kv_run_span(1<<20,2048) && !kv_run_span(-1,1024) && !kv_run_span(INT64_MAX,4096),
          "transfer spans checked before multiplication");
    for (int n : {1,2,3,31,32,33,127,255,511,1023,1024,1025,2048}) {
        const int width=kv_sweep_width(n,1024);
        std::vector<int> seen(n);
        for(int t=0;t<width;++t) ++seen[(n-1+t)%n];
        bool unique=true; for(int v:seen) unique &= v<=1;
        check(unique && width==std::min(n,1024), "clock sweep visits unique active slots");
    }
    QsaShapes long_s{};
    long_s.idx_block=4; long_s.idx_top_k=INT64_MAX;
    check(qsa_selection_width(INT64_MAX,long_s)==INT64_MAX, "QSA selection addition saturates");
    long_s.idx_top_k=2048;
    check(qsa_selection_width(2052,long_s)==2051 && qsa_selection_width(-1,long_s)==0,
          "QSA selection normal and invalid");
    test_opt_in_defaults();
    test_4k_to_1m_budgets_both_models();
    test_q4_q8_quantization_edge_cases();
    test_octave_kv_gfx1101_invariants();

    std::printf("pr19_lane02_kv_1m_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
