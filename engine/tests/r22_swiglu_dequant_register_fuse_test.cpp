#include "strata/kernels/r22_swiglu_dequant_register_fuse.hpp"

// Compile these sibling contracts together; isolated tests missed duplicate
// Wave32/MALL definitions and incompatible QSA and SwiGLU path enums.
#include "strata/kernels/r21_gdn_state_vgpr_fusion.hpp"
#include "strata/kernels/r21_qsa_qknorm_rope_quant_fuse.hpp"
#include "strata/kernels/r22_gdn_conv1d_silu_ring_fuse.hpp"
#include "strata/kernels/r22_qsa_flash_decode_splitkv.hpp"
#include "strata/kernels/r22_target_head_batch_fusion.hpp"
#include "strata/memory/r22_kv_zero_copy_rollback.hpp"
#include "strata/memory/r22_mall_residency_scheduler.hpp"

#include <type_traits>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::r22;

static_assert(!std::is_same_v<SwiGluExecutionPath, ExecutionPath>);
static_assert(kWave32Size == strata::kernels::r21::kWave32Size);
static_assert(kRx7800XtMallBytes == 64 * strata::memory::r22::kMiB);

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void test_default_off_and_opt_in_parser() {
    SwiGluRegFuseConfig default_cfg{};
    expect_true(!default_cfg.enabled, "Default config must be OFF");
    expect_true(!default_cfg.should_fuse(ExpertRole::kSharedExpert), "Default config must not fuse Shared Expert");
    expect_true(!default_cfg.should_fuse(ExpertRole::kRoutedExpert), "Default config must not fuse Routed MoE");
    expect_true(default_cfg.is_valid(), "Default config must be valid");

    expect_true(!parse_opt_in_flag(""), "Empty flag must parse false");
    expect_true(!parse_opt_in_flag("0"), "'0' must parse false");
    expect_true(!parse_opt_in_flag("false"), "'false' must parse false");
    expect_true(!parse_opt_in_flag("OFF"), "'OFF' must parse false");
    expect_true(!parse_opt_in_flag("no"), "'no' must parse false");
    expect_true(!parse_opt_in_flag("2"), "Unknown value '2' must parse false");

    expect_true(parse_opt_in_flag("1"), "'1' must parse true");
    expect_true(parse_opt_in_flag(" 1 "), "Trimmed ' 1 ' must parse true");
    expect_true(parse_opt_in_flag("true"), "'true' must parse true");
    expect_true(parse_opt_in_flag("TRUE"), "'TRUE' must parse true");
    expect_true(parse_opt_in_flag("on"), "'on' must parse true");
    expect_true(parse_opt_in_flag("Yes"), "'Yes' must parse true");

    const auto off_cfg = SwiGluRegFuseConfig::from_opt_in_string("0");
    const auto on_cfg = SwiGluRegFuseConfig::from_opt_in_string("1");
    expect_true(!off_cfg.enabled, "from_opt_in_string('0') must be OFF");
    expect_true(on_cfg.enabled, "from_opt_in_string('1') must be ON");

    // Verify default-OFF execution path falls back to UnfusedFallback
    std::vector<float> gate(kQ8_1BlockSize, 1.0f);
    std::vector<float> up(kQ8_1BlockSize, 2.0f);
    std::vector<BlockQ8_1> out_off(1);
    std::vector<BlockQ8_1> out_on(1);

    const auto res_off = prepare_down_proj_q8_1(off_cfg, ExpertRole::kSharedExpert, gate, up, out_off);
    const auto res_on = prepare_down_proj_q8_1(on_cfg, ExpertRole::kSharedExpert, gate, up, out_on);

    expect_true(res_off.path == SwiGluExecutionPath::kUnfusedFallback, "Disabled config must execute UnfusedFallback");
    expect_true(res_off.intermediate_vram_bytes_touched == 32u * 6u * 4u, "Unfused path must account for 6x intermediate VRAM");
    expect_true(res_on.path == SwiGluExecutionPath::kRegisterFusedWave32, "Enabled config must execute RegisterFusedWave32");
    expect_true(res_on.intermediate_vram_bytes_touched == 0u, "Fused path must incur ZERO intermediate VRAM traffic");
    expect_true(blocks_bit_exact_equal(out_off[0], out_on[0]), "Default-OFF fallback and fused path must match bit-exactly");
}

void test_bit_exact_1000_blocks_and_edge_cases() {
    constexpr uint32_t kTotalBlocks = 1000u;
    constexpr uint32_t kEdgeBlocks = 24u;
    std::mt19937 rng(0x20261216u);
    std::uniform_real_distribution<float> normal_dist(-6.0f, 6.0f);
    std::uniform_real_distribution<float> wide_dist(-60.0f, 60.0f);
    std::uniform_real_distribution<float> spike_dist(-500.0f, 500.0f);

    std::vector<float> gate_all(static_cast<size_t>(kTotalBlocks) * kQ8_1BlockSize, 0.0f);
    std::vector<float> up_all(static_cast<size_t>(kTotalBlocks) * kQ8_1BlockSize, 0.0f);

    auto set_block = [&](uint32_t b, auto&& fn) {
        const size_t base = static_cast<size_t>(b) * kQ8_1BlockSize;
        for (uint32_t lane = 0u; lane < kQ8_1BlockSize; ++lane) {
            fn(lane, gate_all[base + lane], up_all[base + lane]);
        }
    };

    // Edge Case 0: All zeros
    set_block(0, [](uint32_t, float& g, float& u) { g = 0.0f; u = 0.0f; });
    // Edge Case 1: Negative zeros
    set_block(1, [](uint32_t, float& g, float& u) { g = -0.0f; u = -0.0f; });
    // Edge Case 2: Zero gate, non-zero up -> silu(0)*up = 0
    set_block(2, [](uint32_t l, float& g, float& u) { g = 0.0f; u = static_cast<float>(l) - 16.0f; });
    // Edge Case 3: Non-zero gate, zero up -> 0
    set_block(3, [](uint32_t l, float& g, float& u) { g = static_cast<float>(l) - 16.0f; u = 0.0f; });
    // Edge Case 4: Subnormal denorm_min values (no overflow in 1/amax!)
    set_block(4, [](uint32_t l, float& g, float& u) {
        g = (l % 2u == 0u) ? 1.0f : -1.0f;
        u = std::numeric_limits<float>::denorm_min() * static_cast<float>((l % 7u) + 1u);
    });
    // Edge Case 5: Subnormal negative & positive mix
    set_block(5, [](uint32_t l, float& g, float& u) {
        g = 0.5f;
        u = ((l % 2u == 0u) ? 1.0f : -1.0f) * 1.0e-42f * static_cast<float>(l + 1u);
    });
    // Edge Case 6: Large positive magnitudes (near 1e18 * 1e18 = 1e36, still finite)
    set_block(6, [](uint32_t l, float& g, float& u) {
        g = 1.0e18f * (1.0f + 0.01f * static_cast<float>(l));
        u = ((l % 3u == 0u) ? -1.0e18f : 1.0e18f);
    });
    // Edge Case 7: Large negative gate spikes (exp(-g) -> +inf, silu(g) -> -0.0f)
    set_block(7, [](uint32_t l, float& g, float& u) {
        g = -120.0f - static_cast<float>(l) * 10.0f;
        u = 100.0f * static_cast<float>(l + 1u);
    });
    // Edge Case 8: Single negative spike dominating 31 small lanes
    set_block(8, [](uint32_t l, float& g, float& u) {
        if (l == 17u) {
            g = 25.0f;
            u = -10000.0f;
        } else {
            g = 0.25f;
            u = 0.1f * static_cast<float>(l);
        }
    });
    // Edge Case 9: Single positive spike dominating 31 negative lanes
    set_block(9, [](uint32_t l, float& g, float& u) {
        if (l == 31u) {
            g = 40.0f;
            u = 5000.0f;
        } else {
            g = 1.0f;
            u = -2.0f;
        }
    });
    // Edge Case 10: Exact negative spike at silu minimum (g ≈ -1.2784645, silu ≈ -0.2784645)
    set_block(10, [](uint32_t l, float& g, float& u) {
        g = -1.2784645f;
        u = (l == 5u) ? 1000.0f : 1.0f;
    });
    // Edge Case 11: Alternating +max / -max symmetric saturation
    set_block(11, [](uint32_t l, float& g, float& u) {
        g = 10.0f;
        u = (l % 2u == 0u) ? 127.0f : -127.0f;
    });
    // Edge Case 12: Exact halfway quantization ties (k + 0.5)
    set_block(12, [](uint32_t l, float& g, float& u) {
        g = 30.0f;  // silu(30) == 30.0f in FP32
        u = (l == 0u) ? 127.0f : (static_cast<float>(l) + 0.5f);
    });
    // Edge Case 13: Very small normal values near FLT_MIN
    set_block(13, [](uint32_t l, float& g, float& u) {
        g = 2.0f;
        u = std::numeric_limits<float>::min() * static_cast<float>((l % 5u) + 1u) * ((l % 2u) ? -1.0f : 1.0f);
    });
    // Edge Case 14: Overflow to +Inf inside silu(g)*u (must be guarded identically in both paths)
    set_block(14, [](uint32_t l, float& g, float& u) {
        g = (l == 3u) ? 1.0e25f : 1.0f;
        u = (l == 3u) ? 1.0e25f : 1.0f;
    });
    // Edge Case 15: Explicit NaN injection (must be guarded identically in both paths)
    set_block(15, [](uint32_t l, float& g, float& u) {
        g = (l == 19u) ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
        u = 2.0f;
    });
    // Edge Cases 16..23: Mixed negative spikes + subnormals + extreme dynamic range
    for (uint32_t b = 16u; b < kEdgeBlocks; ++b) {
        set_block(b, [&](uint32_t l, float& g, float& u) {
            if (l == (b % kQ8_1BlockSize)) {
                g = -1.2784645f;
                u = -1.0e6f * static_cast<float>(b - 15u);
            } else if (l == ((b + 7u) % kQ8_1BlockSize)) {
                g = 20.0f;
                u = 1.0e-38f;
            } else {
                g = wide_dist(rng);
                u = spike_dist(rng);
            }
        });
    }

    // Remaining 976 randomized FFN blocks (total = 1,000 blocks = 32,000 FFN elements)
    for (uint32_t b = kEdgeBlocks; b < kTotalBlocks; ++b) {
        set_block(b, [&](uint32_t, float& g, float& u) {
            if (b % 5u == 0u) {
                g = wide_dist(rng);
                u = wide_dist(rng);
            } else if (b % 7u == 0u) {
                g = normal_dist(rng);
                u = spike_dist(rng);
            } else {
                g = normal_dist(rng);
                u = normal_dist(rng);
            }
        });
    }

    SwiGluRegFuseConfig cfg = SwiGluRegFuseConfig::from_opt_in_string("1");
    std::vector<BlockQ8_1> ref_blocks(kTotalBlocks);
    std::vector<BlockQ8_1> fused_shared_blocks(kTotalBlocks);
    std::vector<BlockQ8_1> fused_routed_blocks(kTotalBlocks);

    const auto ref_res = unfused_reference_3pass(gate_all, up_all, ref_blocks, ExpertRole::kRoutedExpert, true);
    const auto fused_shared_res =
        prepare_down_proj_q8_1(cfg, ExpertRole::kSharedExpert, gate_all, up_all, fused_shared_blocks);
    const auto fused_routed_res =
        prepare_down_proj_q8_1(cfg, ExpertRole::kRoutedExpert, gate_all, up_all, fused_routed_blocks);

    expect_true(ref_res.blocks_processed == kTotalBlocks, "Ref must process 1,000 blocks");
    expect_true(fused_shared_res.blocks_processed == kTotalBlocks, "Shared fused must process 1,000 blocks");
    expect_true(fused_routed_res.blocks_processed == kTotalBlocks, "Routed fused must process 1,000 blocks");
    expect_true(fused_shared_res.intermediate_vram_bytes_touched == 0u, "Shared fused must have 0 intermediate VRAM bytes");
    expect_true(fused_routed_res.intermediate_vram_bytes_touched == 0u, "Routed fused must have 0 intermediate VRAM bytes");
    expect_true(ref_res.zero_blocks == fused_routed_res.zero_blocks, "Zero block counts must match");
    expect_true(ref_res.non_finite_blocks_guarded == fused_routed_res.non_finite_blocks_guarded,
                "Non-finite guarded block counts must match");
    expect_true(ref_res.non_finite_blocks_guarded == 2u, "Exactly 2 non-finite edge blocks must be guarded");

    uint32_t exact_matches = 0u;
    uint32_t qs_mismatches = 0u;
    uint32_t meta_mismatches = 0u;
    for (uint32_t b = 0u; b < kTotalBlocks; ++b) {
        const bool match_shared = blocks_bit_exact_equal(ref_blocks[b], fused_shared_blocks[b]);
        const bool match_routed = blocks_bit_exact_equal(ref_blocks[b], fused_routed_blocks[b]);
        if (match_shared && match_routed) {
            ++exact_matches;
        } else {
            if (std::bit_cast<uint32_t>(ref_blocks[b].d) != std::bit_cast<uint32_t>(fused_routed_blocks[b].d) ||
                std::bit_cast<uint32_t>(ref_blocks[b].s) != std::bit_cast<uint32_t>(fused_routed_blocks[b].s) ||
                ref_blocks[b].d_f16 != fused_routed_blocks[b].d_f16 ||
                ref_blocks[b].s_f16 != fused_routed_blocks[b].s_f16 ||
                ref_blocks[b].q_sum != fused_routed_blocks[b].q_sum) {
                ++meta_mismatches;
            }
            for (uint32_t l = 0u; l < kQ8_1BlockSize; ++l) {
                if (ref_blocks[b].qs[l] != fused_routed_blocks[b].qs[l]) {
                    ++qs_mismatches;
                }
            }
        }
    }

    expect_true(exact_matches == kTotalBlocks, "All 1,000 blocks must be 100% bit-exact");
    expect_true(qs_mismatches == 0u, "Zero qs[32] mismatches allowed");
    expect_true(meta_mismatches == 0u, "Zero d/s/d_f16/s_f16/q_sum mismatches allowed");

    // Verify subnormal block 4 actually quantized to non-zero qs (no 1/amax overflow!)
    expect_true(fused_routed_blocks[4].qs[6] != 0, "Subnormal block must produce valid non-zero qs");
    // Verify negative spike block 8 hits -127 on lane 17
    expect_true(fused_routed_blocks[8].qs[17] == -127, "Negative spike lane must quantize to -127");
    // Verify positive spike block 9 hits +127 on lane 31
    expect_true(fused_routed_blocks[9].qs[31] == 127, "Positive spike lane must quantize to +127");

    std::printf(
        "[PARITY] blocks=%u/%u bit_exact (edge=%u, rand=%u) | qs_mismatches=%u meta_mismatches=%u | "
        "zero_blocks=%u non_finite_guarded=%u | max_ulp=0\n",
        exact_matches, kTotalBlocks, kEdgeBlocks, kTotalBlocks - kEdgeBlocks,
        qs_mismatches, meta_mismatches,
        fused_routed_res.zero_blocks, fused_routed_res.non_finite_blocks_guarded);
}

void test_accounting_40_moe_and_shared_layers() {
    SwiGluRegFuseConfig cfg = SwiGluRegFuseConfig::from_opt_in_string("1");
    const auto acc = SwiGluRegFuseAccounting::compute(cfg);

    // 40 layers, 1 shared expert (512), 8 routed experts (512 each)
    expect_true(acc.total_shared_elements == 20480u, "Shared elements must be 40*512 = 20,480");
    expect_true(acc.total_routed_elements == 163840u, "Routed elements must be 40*8*512 = 163,840");
    expect_true(acc.total_elements == 184320u, "Total elements must be 184,320");
    expect_true(acc.total_q8_blocks == 5760u, "Total Q8_1 blocks must be 5,760");

    expect_true(acc.unfused_launches_per_token == 240u, "Unfused launches must be 240/tok");
    expect_true(acc.fused_launches_per_token == 80u, "Fused launches must be 80/tok");
    expect_true(acc.eliminated_launches_per_token == 160u, "Eliminated launches must be 160/tok");
    expect_true(acc.eliminated_shared_launches == 80u, "Eliminated shared launches must be 80/tok");
    expect_true(acc.eliminated_routed_launches == 80u, "Eliminated routed launches must be 80/tok");

    expect_true(acc.q8_wire_write_bytes == 207360u, "Q8_1 wire write must be 207,360 B");
    expect_true(acc.eliminated_fp32_intermediate_bytes == 4423680u, "Eliminated FP32 intermediate bytes must be 4,423,680 B");
    expect_true(acc.fused_fp32_intermediate_bytes == 0u, "Fused FP32 intermediate bytes must be 0 B");
    expect_true(acc.eliminated_fp16_intermediate_bytes == 2211840u, "Eliminated FP16 intermediate bytes must be 2,211,840 B");
    expect_true(acc.fused_fp16_intermediate_bytes == 0u, "Fused FP16 intermediate bytes must be 0 B");

    const double fp32_pct =
        100.0 * static_cast<double>(acc.eliminated_fp32_intermediate_bytes) /
        static_cast<double>(acc.unfused_fp32_total_bytes);
    const double fp16_pct =
        100.0 * static_cast<double>(acc.eliminated_fp16_intermediate_bytes) /
        static_cast<double>(acc.unfused_fp16_total_bytes);

    std::printf(
        "[ACCOUNTING 40L] elems=%llu (shared=%llu, routed=%llu) | q8_blocks=%llu | "
        "launches: %u -> %u (-%u, -66.7%%)\n",
        static_cast<unsigned long long>(acc.total_elements),
        static_cast<unsigned long long>(acc.total_shared_elements),
        static_cast<unsigned long long>(acc.total_routed_elements),
        static_cast<unsigned long long>(acc.total_q8_blocks),
        acc.unfused_launches_per_token, acc.fused_launches_per_token, acc.eliminated_launches_per_token);
    std::printf(
        "[DRAM FP32] unfused=%llu B (inter=%llu B + q8=%llu B) -> fused=%llu B | saved=%llu B (%.2f%%)\n",
        static_cast<unsigned long long>(acc.unfused_fp32_total_bytes),
        static_cast<unsigned long long>(acc.unfused_fp32_intermediate_bytes),
        static_cast<unsigned long long>(acc.q8_wire_write_bytes),
        static_cast<unsigned long long>(acc.fused_fp32_total_bytes),
        static_cast<unsigned long long>(acc.eliminated_fp32_intermediate_bytes),
        fp32_pct);
    std::printf(
        "[DRAM FP16] unfused=%llu B (inter=%llu B + q8=%llu B) -> fused=%llu B | saved=%llu B (%.2f%%)\n",
        static_cast<unsigned long long>(acc.unfused_fp16_total_bytes),
        static_cast<unsigned long long>(acc.unfused_fp16_intermediate_bytes),
        static_cast<unsigned long long>(acc.q8_wire_write_bytes),
        static_cast<unsigned long long>(acc.fused_fp16_total_bytes),
        static_cast<unsigned long long>(acc.eliminated_fp16_intermediate_bytes),
        fp16_pct);
}

}  // namespace

int main() {
    test_default_off_and_opt_in_parser();
    test_bit_exact_1000_blocks_and_edge_cases();
    test_accounting_40_moe_and_shared_layers();

    if (g_failures != 0) {
        std::fprintf(stderr, "R22 Lane 07 test suite FAILED with %d failure(s).\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("[PASS] R22 Lane 07 Register-Resident SwiGLU + Inline Q8_1 Fusion verified (Delta-KLD = 0.0).\n");
    return EXIT_SUCCESS;
}
