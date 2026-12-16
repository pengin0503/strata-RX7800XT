#include "strata/kernels/r21_shared_q8_act_reuse.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels::r21;

bool bit_equal_f32(float a, float b) noexcept {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

void assert_handles_bit_exact(
    const SharedQ8ActHandle& shared_h,
    const SharedQ8ActHandle& ref_h,
    const std::string& label) {
    require(shared_h.valid() && ref_h.valid(), label + ": handles must be valid");
    require(shared_h.num_elements() == ref_h.num_elements(), label + ": num_elements mismatch");
    require(shared_h.num_blocks() == ref_h.num_blocks(), label + ": num_blocks mismatch");
    require(bit_equal_f32(shared_h.l2_norm(), ref_h.l2_norm()), label + ": l2_norm not bit-exact");
    require(bit_equal_f32(shared_h.l2_norm_sq(), ref_h.l2_norm_sq()), label + ": l2_norm_sq not bit-exact");

    const auto sb = shared_h.blocks();
    const auto rb = ref_h.blocks();
    for (size_t b = 0; b < sb.size(); ++b) {
        require(bit_equal_f32(sb[b].d, rb[b].d), label + ": block d not bit-exact");
        require(bit_equal_f32(sb[b].s, rb[b].s), label + ": block s not bit-exact");
        require(sb[b].d_f16 == rb[b].d_f16, label + ": block d_f16 not bit-exact");
        require(sb[b].s_f16 == rb[b].s_f16, label + ": block s_f16 not bit-exact");
        require(sb[b].q_sum == rb[b].q_sum, label + ": block q_sum not bit-exact");
        for (uint32_t i = 0; i < kQ8_1BlockSize; ++i) {
            require(sb[b].qs[i] == rb[b].qs[i], label + ": block qs not bit-exact");
        }
    }
}

double exact_double_l2(const std::vector<float>& x) {
    long double acc = 0.0L;
    for (float v : x) {
        const long double d = static_cast<long double>(v);
        acc += d * d;
    }
    return static_cast<double>(std::sqrt(acc));
}

void test_invariants() {
    SharedQ8ActConfig default_cfg{};
    require(default_cfg.enabled == false, "Default config must be OFF");
    require(alignof(BlockQ8_1) == 16, "BlockQ8_1 alignment must be 16");
    require(sizeof(BlockQ8_1) == 48, "BlockQ8_1 size must be 48 bytes");

    // Disabled quantizer must not count reused eliminations.
    SharedQ8ActQuantizer disabled_q(default_cfg);
    std::vector<float> x(kDefaultHiddenDim, 1.0f);
    auto h = disabled_q.quantize_fp32(x, 0, NormSiteKind::kAttnPreNorm);
    require(!h.reused_path(), "Default-OFF handle must have reused_path == false");
    (void)disabled_q.consume_sibling(h, true);
    (void)disabled_q.consume_sibling(h, false);
    require(disabled_q.telemetry().eliminated_launches == 0, "Disabled mode must report 0 eliminated launches");
}

void test_input_regimes_fp32() {
    SharedQ8ActConfig cfg{};
    cfg.enabled = true;
    SharedQ8ActQuantizer quantizer(cfg);

    // 1. Normal Gaussian-like inputs (N = 2048)
    {
        std::mt19937 rng(20261216u);
        std::normal_distribution<float> dist(0.0f, 1.75f);
        std::vector<float> x(kDefaultHiddenDim);
        for (float& v : x) {
            v = dist(rng);
        }
        auto shared_h = quantizer.quantize_fp32(x, 0, NormSiteKind::kAttnPreNorm);
        for (int s = 0; s < 4; ++s) {
            const auto& consumed = quantizer.consume_sibling(shared_h, s == 0);
            auto ref_h = SharedQ8ActQuantizer::quantize_independent_fp32(x, 0, NormSiteKind::kAttnPreNorm);
            assert_handles_bit_exact(consumed, ref_h, "normal_fp32_sibling_" + std::to_string(s));
        }
        const double ref_l2 = exact_double_l2(x);
        const double rel_err = std::fabs(static_cast<double>(shared_h.l2_norm()) - ref_l2) / ref_l2;
        require(rel_err < 1e-6, "normal_fp32 l2_norm accuracy check failed");
    }

    // 2. Zero inputs (all +0.0f and -0.0f)
    {
        std::vector<float> x(kDefaultHiddenDim, 0.0f);
        for (size_t i = 1; i < x.size(); i += 2) {
            x[i] = -0.0f;
        }
        auto shared_h = quantizer.quantize_fp32(x, 1, NormSiteKind::kFfnPreNorm);
        auto ref_h = SharedQ8ActQuantizer::quantize_independent_fp32(x, 1, NormSiteKind::kFfnPreNorm);
        assert_handles_bit_exact(shared_h, ref_h, "zero_fp32");
        require(shared_h.l2_norm() == 0.0f, "zero_fp32 l2_norm must be 0");
        for (const auto& blk : shared_h.blocks()) {
            require(blk.d == 0.0f && blk.s == 0.0f && blk.q_sum == 0, "zero_fp32 block metadata must be 0");
        }
    }

    // 3. Subnormal inputs (denormals near FLT_TRUE_MIN + mixed subnormal/normal blocks)
    {
        const float denorm = std::numeric_limits<float>::denorm_min();
        std::vector<float> x(kDefaultHiddenDim, 0.0f);
        for (size_t i = 0; i < 1024; ++i) {
            const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
            x[i] = sign * denorm * static_cast<float>((i % 32) + 1);
        }
        for (size_t i = 1024; i < kDefaultHiddenDim; ++i) {
            x[i] = (i % 3 == 0 ? 1.0f : -1.0f) * 1e-40f;
        }
        auto shared_h = quantizer.quantize_fp32(x, 2, NormSiteKind::kAttnPreNorm);
        auto ref_h = SharedQ8ActQuantizer::quantize_independent_fp32(x, 2, NormSiteKind::kAttnPreNorm);
        assert_handles_bit_exact(shared_h, ref_h, "subnormal_fp32");
        require(std::isfinite(shared_h.l2_norm()) && shared_h.l2_norm() > 0.0f,
                "subnormal_fp32 l2_norm must stay finite and positive (no underflow to 0)");
    }

    // 4. Saturated inputs (FP16 max +/-65504 and extreme FP32 +/-1e30)
    {
        std::vector<float> x(kDefaultHiddenDim, 0.0f);
        for (size_t i = 0; i < 1024; ++i) {
            x[i] = (i % 2 == 0) ? 65504.0f : -65504.0f;
        }
        for (size_t i = 1024; i < kDefaultHiddenDim; ++i) {
            x[i] = (i % 2 == 0) ? 1e30f : -1e30f;
        }
        auto shared_h = quantizer.quantize_fp32(x, 3, NormSiteKind::kFinalNorm);
        auto ref_h = SharedQ8ActQuantizer::quantize_independent_fp32(x, 3, NormSiteKind::kFinalNorm);
        assert_handles_bit_exact(shared_h, ref_h, "saturated_fp32");
        require(std::isfinite(shared_h.l2_norm()), "saturated_fp32 l2_norm must stay finite (no Inf overflow)");
        const double ref_l2 = exact_double_l2(x);
        const double rel_err = std::fabs(static_cast<double>(shared_h.l2_norm()) - ref_l2) / ref_l2;
        require(rel_err < 1e-5, "saturated_fp32 l2_norm accuracy check failed");
    }
}

void test_fp16_path() {
    SharedQ8ActConfig cfg{};
    cfg.enabled = true;
    SharedQ8ActQuantizer quantizer(cfg);

    std::mt19937 rng(7800u);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
    std::vector<uint16_t> x_f16(kDefaultHiddenDim);
    for (size_t i = 0; i < x_f16.size(); ++i) {
        if (i < 32) {
            x_f16[i] = 0x0001u;  // FP16 smallest positive subnormal (~5.96e-8)
        } else if (i < 64) {
            x_f16[i] = (i % 2 == 0) ? 0x7BFFu : 0xFBFFu;  // FP16 +/-65504.0
        } else if (i < 96) {
            x_f16[i] = (i % 2 == 0) ? 0x0000u : 0x8000u;  // FP16 +/-0.0
        } else {
            x_f16[i] = detail::fp32_to_fp16(dist(rng));
        }
    }

    auto shared_h = quantizer.quantize_fp16(x_f16, 10, NormSiteKind::kAttnPreNorm);
    auto ref_h = SharedQ8ActQuantizer::quantize_independent_fp16(x_f16, 10, NormSiteKind::kAttnPreNorm);
    assert_handles_bit_exact(shared_h, ref_h, "mixed_fp16");
    require(std::isfinite(shared_h.l2_norm()) && shared_h.l2_norm() > 0.0f, "mixed_fp16 l2_norm must be valid");
}

void test_full_40_layer_accounting() {
    constexpr auto static_report = compute_reuse_accounting();
    static_assert(static_report.layer_norm_sites == 80);
    static_assert(static_report.total_norm_sites == 81);
    static_assert(static_report.baseline_launches == 322);
    static_assert(static_report.optimized_launches == 81);
    static_assert(static_report.eliminated_launches == 241);
    static_assert(static_report.fp16_read_bytes_saved == 241ull * 4096ull);
    static_assert(static_report.fp32_read_bytes_saved == 241ull * 8192ull);
    static_assert(static_report.q8_wire_write_bytes_saved == 240ull * 2304ull);

    // Simulate a full 40-layer + final norm decode token in FP16 and verify live telemetry == static accounting.
    SharedQ8ActConfig cfg{};
    cfg.enabled = true;
    SharedQ8ActQuantizer quantizer(cfg);

    std::vector<uint16_t> x_f16(kDefaultHiddenDim, detail::fp32_to_fp16(0.5f));
    for (uint32_t layer = 0; layer < kDefaultNumLayers; ++layer) {
        // Attention pre-norm: Q, K, V, Indexer (fanout = 4)
        auto attn_h = quantizer.quantize_fp16(x_f16, layer, NormSiteKind::kAttnPreNorm);
        const auto* ptr0 = attn_h.raw_ptr();
        for (int s = 0; s < 4; ++s) {
            const auto& c = quantizer.consume_sibling(attn_h, s == 0, true);
            require(c.raw_ptr() == ptr0, "Attention sibling must share immutable payload pointer");
        }

        // FFN pre-norm: Gate, Up, Shared Expert, Router (fanout = 4)
        auto ffn_h = quantizer.quantize_fp16(x_f16, layer, NormSiteKind::kFfnPreNorm);
        const auto* ptr1 = ffn_h.raw_ptr();
        for (int s = 0; s < 4; ++s) {
            const auto& c = quantizer.consume_sibling(ffn_h, s == 0, true);
            require(c.raw_ptr() == ptr1, "FFN sibling must share immutable payload pointer");
        }
    }

    // Final norm: Target Head Q8_1 (primary) + R20 L02 Pruner ||x||_2 (norm-only sibling, no Q8_1 write)
    auto final_h = quantizer.quantize_fp16(x_f16, kDefaultNumLayers, NormSiteKind::kFinalNorm);
    (void)quantizer.consume_sibling(final_h, true, true);
    (void)quantizer.consume_sibling(final_h, false, false);

    const auto& t = quantizer.telemetry();
    require(t.quantize_launches == static_report.optimized_launches, "Live quantize_launches mismatch");
    require(t.sibling_consumptions == static_report.baseline_launches, "Live sibling_consumptions mismatch");
    require(t.eliminated_launches == static_report.eliminated_launches, "Live eliminated_launches mismatch");
    require(t.eliminated_act_reads == static_report.eliminated_act_reads, "Live eliminated_act_reads mismatch");
    require(t.saved_global_act_read_bytes == static_report.fp16_read_bytes_saved, "Live FP16 read bytes saved mismatch");
    require(t.saved_q8_wire_write_bytes == static_report.q8_wire_write_bytes_saved, "Live Q8 wire write bytes saved mismatch");

    std::cout << "[PASS] R21 L04 SharedQ8ActQuantizer verified (bit-exact Delta-KLD=0.0)\n"
              << "  Norm sites:            " << static_report.total_norm_sites
              << " (80 layer + 1 final)\n"
              << "  Launches / token:      " << static_report.baseline_launches
              << " -> " << static_report.optimized_launches
              << " (-" << static_report.eliminated_launches << ", -"
              << static_report.launch_reduction_pct << "%)\n"
              << "  FP16 act reads saved:  " << static_report.fp16_read_bytes_saved << " B/token\n"
              << "  FP32 act reads saved:  " << static_report.fp32_read_bytes_saved << " B/token\n"
              << "  Q8_1 wire writes saved:" << static_report.q8_wire_write_bytes_saved << " B/token\n";
}

}  // namespace

int main() {
    test_invariants();
    test_input_regimes_fp32();
    test_fp16_path();
    test_full_40_layer_accounting();
    return 0;
}
