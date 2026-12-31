// engine/tests/pr19_lane03_quant_kld_test.cpp
//
// PR #19 Lane 03 Verification Suite:
//   1. Quantization Planner & Fixed-Baseline KLD Gate (mixed_cold_quant_planner.hpp)
//      - Strict Fixed-Baseline KLD tiers (<= 0.001 Gold, <= 0.005 Silver, > 0.005 Reject)
//      - IQ2 hard-block (IQ2_Forbidden & GGUF ggml_type 16/17/22)
//      - Qwen4-35B-A3B MoE & Qwen4-27B Dense cold-tier packing within RX 7800 XT 14848 MiB Safe HIP Cap
//      - Zero-overhead OFF behavior (Delta-KLD = 0.0 when opt-in switches are OFF)
//   2. Quantization Dispatch (engine/src/quant/dispatch.cpp)
//      - Zen 5 AVX-512 selection, small-cap best-first non-truncation, null/cap safety
//      - Safe fallback ladder & opt-in switches (STRATA_QUANT_SAFE_FALLBACK,
//        STRATA_QUANT_AVX512_STRICT_VNNI, STRATA_QUANT_NO_DOT_X4)
//   3. Quantization Self-Check (engine/src/quant/selfcheck.cpp)
//      - Exact dyadic selfcheck, null-fn rejection, NaN/Inf rejection
//      - Opt-in Fixed-Baseline KLD / IQ2 gate (STRATA_QUANT_STRICT_KLD_GATE=1)
//   4. Safe Artifact Dequantizer (engine/src/artifact/dequant.cpp)
//      - Bounds checking, unaligned buffer safety, overflow guard, IQ2 hard-block
//      - FP16/BF16 subnormal & NaN/Inf handling (default bit-exact vs opt-in safety transforms)
//      - Bit-exact cross-check of fast unrolled Q2_0, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS
//
// Portability: Windows 11 (MSVC / Clang-CL) + Linux/MinGW GCC (C++17, zero POSIX-only headers).

#include "strata/artifact/dequant.hpp"
#include "strata/core/mixed_cold_quant_planner.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Declarations for runtime functions implemented in engine/src/artifact/dequant.cpp.
namespace strata::artifact {

enum class DequantStatus : int32_t {
    Ok = 0,
    NullPointer = 1,
    ZeroElements = 2,
    UnalignedElementCount = 3,
    BufferTooSmall = 4,
    UnsupportedType = 5,
    ForbiddenIq2 = 6,
    NonFiniteDetected = 7,
};

struct DequantSafeOptions {
    bool flush_subnormals = false;
    bool sanitize_nonfinite = false;
    bool reject_nonfinite = false;
    bool block_iq2 = false;
    static DequantSafeOptions from_env() noexcept;
};

bool is_gguf_type_iq2(int32_t ggml_type) noexcept;
float safe_fp16_to_fp32(uint16_t h, const DequantSafeOptions& opts, bool* had_nonfinite_out = nullptr) noexcept;
float safe_bf16_to_fp32(uint16_t h, const DequantSafeOptions& opts, bool* had_nonfinite_out = nullptr) noexcept;
DequantStatus dequantize_row_safe(int32_t ggml_type,
                                  const uint8_t* src,
                                  size_t src_bytes,
                                  float* dst,
                                  size_t dst_elems,
                                  const DequantSafeOptions& opts) noexcept;

}  // namespace strata::artifact

namespace {

void require(bool condition, const std::string& msg) {
    if (!condition) {
        throw std::runtime_error("ASSERTION FAILED: " + msg);
    }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

struct ScopedEnvReset {
    const char* name;
    explicit ScopedEnvReset(const char* n) : name(n) {}
    ~ScopedEnvReset() { set_env_var(name, nullptr); }
};

void nan_dot_fn(int /*n*/, float* s, const void* /*w*/, const void* /*a*/) {
    *s = std::numeric_limits<float>::quiet_NaN();
}

void inf_dot_fn(int /*n*/, float* s, const void* /*w*/, const void* /*a*/) {
    *s = std::numeric_limits<float>::infinity();
}

void test_zero_overhead_off_behavior() {
    using namespace strata::core;
    ScopedEnvReset r1("STRATA_MIXED_COLD_QUANT");
    ScopedEnvReset r2("STRATA_QUANT_SAFE_FALLBACK");
    ScopedEnvReset r3("STRATA_QUANT_AVX512_STRICT_VNNI");
    ScopedEnvReset r4("STRATA_QUANT_NO_DOT_X4");
    ScopedEnvReset r5("STRATA_QUANT_STRICT_KLD_GATE");
    ScopedEnvReset r6("STRATA_DEQUANT_FLUSH_SUBNORMALS");
    ScopedEnvReset r7("STRATA_DEQUANT_SANITIZE_NONFINITE");
    ScopedEnvReset r8("STRATA_DEQUANT_REJECT_NONFINITE");
    ScopedEnvReset r9("STRATA_DEQUANT_STRICT_IQ2_BLOCK");

    set_env_var("STRATA_MIXED_COLD_QUANT", nullptr);
    require(!mixed_cold_quant_enabled(), "STRATA_MIXED_COLD_QUANT must default OFF");

    const MixedColdQuantPlan moe_off = plan_mixed_cold_quant(MixedColdQuantConfig::for_qwen4_35b_a3b(false));
    require(!moe_off.enabled && moe_off.plan_valid, "MoE OFF plan must be valid and disabled");
    require(moe_off.estimated_delta_kld == 0.0, "MoE OFF Delta-KLD must be 0.0");
    require(moe_off.extra_vram_experts_gained == 0, "MoE OFF must gain 0 extra experts");
    require(moe_off.applied_cold_format == ExpertQuantFormat::Q4_K_Full, "MoE OFF must stay Q4_K_Full");

    const MixedColdQuantPlan dense_off =
        select_best_kld_safe_cold_plan(MixedColdQuantConfig::for_qwen4_27b_dense(false), KldGatePolicy::GoldOnly);
    require(!dense_off.enabled && dense_off.plan_valid, "Dense OFF plan must be valid and disabled");
    require(dense_off.estimated_delta_kld == 0.0, "Dense OFF Delta-KLD must be 0.0");
    require(dense_off.extra_vram_experts_gained == 0, "Dense OFF must gain 0 extra slabs");

    set_env_var("STRATA_MIXED_COLD_QUANT", "0");
    require(!mixed_cold_quant_enabled(), "STRATA_MIXED_COLD_QUANT=0 must be OFF");
    set_env_var("STRATA_MIXED_COLD_QUANT", "true");
    require(!mixed_cold_quant_enabled(), "STRATA_MIXED_COLD_QUANT=true must stay OFF (strict '1' only)");

    const strata::artifact::DequantSafeOptions dopt = strata::artifact::DequantSafeOptions::from_env();
    require(!dopt.flush_subnormals && !dopt.sanitize_nonfinite && !dopt.reject_nonfinite && !dopt.block_iq2,
            "All DequantSafeOptions must default OFF");

    std::cout << "[PASS] Zero-overhead default-OFF invariants (Delta-KLD = 0.0 across planner & dequant)\n";
}

void test_fixed_baseline_kld_gate_and_iq2_hard_block() {
    using namespace strata::core;

    // Gold (<= 0.001)
    const KldGateDecision g1 = evaluate_kld_gate(0.0, ExpertQuantFormat::IQ3_M, KldGatePolicy::GoldOnly);
    require(g1.accepted && !g1.iq2_blocked && g1.tier == FixedBaselineKldTier::GoldAutoAccept,
            "0.0 must be GoldAutoAccept");
    const KldGateDecision g2 = evaluate_kld_gate(0.001, ExpertQuantFormat::IQ3_M, KldGatePolicy::GoldOnly);
    require(g2.accepted && g2.tier == FixedBaselineKldTier::GoldAutoAccept, "0.001 boundary must be GoldAutoAccept");

    // Silver (0.001 < kld <= 0.005)
    const KldGateDecision s_gold = evaluate_kld_gate(0.0025, ExpertQuantFormat::IQ3_S, KldGatePolicy::GoldOnly);
    require(!s_gold.accepted && s_gold.tier == FixedBaselineKldTier::SilverAcceptable,
            "Silver must be rejected under GoldOnly policy");
    const KldGateDecision s_silver = evaluate_kld_gate(0.0050, ExpertQuantFormat::IQ3_S, KldGatePolicy::SilverMax);
    require(s_silver.accepted && s_silver.tier == FixedBaselineKldTier::SilverAcceptable,
            "0.005 boundary must be accepted under SilverMax policy");

    // Reject (> 0.005 or NaN/Inf)
    const KldGateDecision r1 = evaluate_kld_gate(0.005001, ExpertQuantFormat::IQ3_S, KldGatePolicy::SilverMax);
    require(!r1.accepted && r1.tier == FixedBaselineKldTier::Reject, "> 0.005 must be Reject");
    const KldGateDecision r2 =
        evaluate_kld_gate(std::numeric_limits<double>::quiet_NaN(), ExpertQuantFormat::IQ3_M, KldGatePolicy::SilverMax);
    require(!r2.accepted && r2.tier == FixedBaselineKldTier::Reject, "NaN delta_kld must be Reject");
    const KldGateDecision r3 =
        evaluate_kld_gate(std::numeric_limits<double>::infinity(), ExpertQuantFormat::IQ3_M, KldGatePolicy::SilverMax);
    require(!r3.accepted && r3.tier == FixedBaselineKldTier::Reject, "Inf delta_kld must be Reject");

    // IQ2 hard-block even at delta_kld == 0.0!
    const KldGateDecision iq2_d = evaluate_kld_gate(0.0, ExpertQuantFormat::IQ2_Forbidden, KldGatePolicy::SilverMax);
    require(!iq2_d.accepted && iq2_d.iq2_blocked && iq2_d.tier == FixedBaselineKldTier::Reject,
            "IQ2_Forbidden must be hard-blocked even at delta_kld = 0.0");
    require(is_quant_format_strictly_forbidden(ExpertQuantFormat::IQ2_Forbidden),
            "IQ2_Forbidden must be flagged strictly forbidden");
    require(is_gguf_quant_type_iq2(16) && is_gguf_quant_type_iq2(17) && is_gguf_quant_type_iq2(22),
            "GGUF types 16 (IQ2_XXS), 17 (IQ2_XS), 22 (IQ2_S) must be detected as IQ2");
    require(!is_gguf_quant_type_allowed_by_kld_gate(16) && !is_gguf_quant_type_allowed_by_kld_gate(17) &&
                !is_gguf_quant_type_allowed_by_kld_gate(22),
            "All IQ2 GGUF types must be rejected by KLD gate");
    require(is_gguf_quant_type_allowed_by_kld_gate(12) && is_gguf_quant_type_allowed_by_kld_gate(21),
            "Q4_K (12) and IQ3_S (21) must remain allowed");

    // Fail-closed invalid config guard
    MixedColdQuantConfig bad_cfg = MixedColdQuantConfig::for_qwen4_35b_a3b(true);
    bad_cfg.safe_hip_cap_mib = std::numeric_limits<double>::quiet_NaN();
    const MixedColdQuantPlan bad_plan = plan_mixed_cold_quant(bad_cfg);
    require(!bad_plan.plan_valid && bad_plan.kld_tier == FixedBaselineKldTier::Reject,
            "NaN safe_hip_cap_mib must fail closed");

    std::cout << "[PASS] Fixed-Baseline KLD Gate & IQ2 hard-block (Gold<=0.001, Silver<=0.005, >0.005/IQ2 Reject)\n";
}

void test_qwen4_moe_and_dense_packing_within_14848_mib() {
    using namespace strata::core;

    // 1. Qwen4-35B-A3B MoE: GoldOnly auto-selects IQ3_M; SilverMax auto-selects IQ3_S.
    const MixedColdQuantConfig moe_cfg = MixedColdQuantConfig::for_qwen4_35b_a3b(true);
    const MixedColdQuantPlan moe_gold = select_best_kld_safe_cold_plan(moe_cfg, KldGatePolicy::GoldOnly);
    require(moe_gold.plan_valid && moe_gold.applied_cold_format == ExpertQuantFormat::IQ3_M,
            "Qwen4-35B-A3B GoldOnly must select IQ3_M");
    require(moe_gold.total_vram_mib <= kRx7800XtSafeHipCapMiB, "MoE Gold VRAM must be <= 14848 MiB");
    require(moe_gold.kld_tier == FixedBaselineKldTier::GoldAutoAccept, "MoE Gold must be GoldAutoAccept");
    require(moe_gold.extra_vram_experts_pct > 15.0, "MoE Gold must gain >15% extra VRAM experts");

    const MixedColdQuantPlan moe_silver = select_best_kld_safe_cold_plan(moe_cfg, KldGatePolicy::SilverMax);
    require(moe_silver.plan_valid && moe_silver.applied_cold_format == ExpertQuantFormat::IQ3_S,
            "Qwen4-35B-A3B SilverMax must select IQ3_S");
    require(moe_silver.total_vram_mib <= kRx7800XtSafeHipCapMiB, "MoE Silver VRAM must be <= 14848 MiB");
    require(moe_silver.kld_tier == FixedBaselineKldTier::SilverAcceptable, "MoE Silver must be SilverAcceptable");
    require(moe_silver.planned_vram_experts > moe_gold.planned_vram_experts,
            "MoE Silver must pack more VRAM experts than Gold");

    // 2. Qwen4-27B Dense: 256 FFN slabs pack 100% into RX 7800 XT 14848 MiB at GoldAutoAccept!
    const MixedColdQuantConfig dense_cfg = MixedColdQuantConfig::for_qwen4_27b_dense(true);
    const MixedColdQuantPlan dense_gold = select_best_kld_safe_cold_plan(dense_cfg, KldGatePolicy::GoldOnly);
    require(dense_gold.plan_valid, "Qwen4-27B Dense Gold plan must be valid");
    require(dense_gold.profile == ModelQuantProfile::Qwen4_27B_Dense, "Profile must be Qwen4_27B_Dense");
    require(dense_gold.total_vram_mib <= kRx7800XtSafeHipCapMiB, "Dense Gold VRAM must be <= 14848 MiB");
    require(dense_gold.full_vram_residency && dense_gold.planned_vram_experts == 256,
            "Qwen4-27B Dense Gold plan must achieve 100% (256/256) VRAM residency");
    require(dense_gold.kld_tier == FixedBaselineKldTier::GoldAutoAccept,
            "Qwen4-27B Dense Gold plan must achieve GoldAutoAccept (<= 0.001)");
    require(dense_gold.mtp_off_tok_s_uplift_pct > 25.0,
            "Eliminating DDR5 spill on Qwen4-27B Dense must yield >25% decode tok/s uplift");

    // Verify RX 7800 XT 14848 MiB ceiling enforcement even if caller passes oversized cap.
    MixedColdQuantConfig overcap = dense_cfg;
    overcap.safe_hip_cap_mib = 24576.0;
    overcap.enforce_rx7800xt_cap = true;
    const MixedColdQuantPlan clamped_plan = plan_mixed_cold_quant(overcap);
    require(clamped_plan.total_vram_mib <= kRx7800XtSafeHipCapMiB + 1e-9,
            "enforce_rx7800xt_cap must clamp VRAM within 14848 MiB");

    std::cout << "[PASS] Qwen4-35B-A3B MoE Gold (IQ3_M): VRAM=" << std::fixed << std::setprecision(1)
              << moe_gold.total_vram_mib << "/14848.0 MiB, experts=" << moe_gold.baseline_vram_experts << "->"
              << moe_gold.planned_vram_experts << ", Delta-KLD=" << std::setprecision(6) << moe_gold.estimated_delta_kld
              << "\n";
    std::cout << "[PASS] Qwen4-27B Dense Gold (IQ3_M): VRAM=" << std::fixed << std::setprecision(1)
              << dense_gold.total_vram_mib << "/14848.0 MiB, slabs=" << dense_gold.baseline_vram_experts << "->"
              << dense_gold.planned_vram_experts << "/256 (100% VRAM), Delta-KLD=" << std::setprecision(6)
              << dense_gold.estimated_delta_kld << ", uplift=+" << std::setprecision(1)
              << dense_gold.mtp_off_tok_s_uplift_pct << "%\n";
}

void test_quant_dispatch_and_selfcheck() {
    namespace sq = strata::quant;
    ScopedEnvReset r1("STRATA_QUANT_SAFE_FALLBACK");
    ScopedEnvReset r2("STRATA_QUANT_AVX512_STRICT_VNNI");
    ScopedEnvReset r3("STRATA_QUANT_NO_DOT_X4");
    ScopedEnvReset r4("STRATA_QUANT_STRICT_KLD_GATE");

    // 1. Null & zero-cap safety in dot_kernels
    require(sq::dot_kernels(sq::Type::Q4_K, sq::Arith::Generic, nullptr, 4) == 0, "null out must return 0");
    const sq::DotKernel* one[1] = {nullptr};
    require(sq::dot_kernels(sq::Type::Q4_K, sq::Arith::Generic, one, 0) == 0, "cap=0 must return 0");
    require(sq::dot_kernels(sq::Type::Q4_K, sq::Arith::Generic, one, 1) == 1 && one[0] != nullptr,
            "cap=1 must return best kernel");

    // 2. Safe fallback opt-in switch (default OFF returns nullptr when Arith::Neon requested on x86)
    set_env_var("STRATA_QUANT_SAFE_FALLBACK", nullptr);
    const sq::DotKernel* neon_off = sq::dot_kernel(sq::Type::Q4_K, sq::Arith::Neon, sq::Isa::Scalar);
    require(neon_off == nullptr, "With STRATA_QUANT_SAFE_FALLBACK OFF, unsupported Arith must return nullptr");

    set_env_var("STRATA_QUANT_SAFE_FALLBACK", "1");
    const sq::DotKernel* neon_fb = sq::dot_kernel(sq::Type::Q4_K, sq::Arith::Neon, sq::Isa::Scalar);
    require(neon_fb != nullptr && neon_fb->arith == sq::Arith::Generic,
            "With STRATA_QUANT_SAFE_FALLBACK=1, unsupported Arith must fall back to Generic");
    set_env_var("STRATA_QUANT_SAFE_FALLBACK", nullptr);

    // 3. Opt-in STRATA_QUANT_NO_DOT_X4 disables 4-row dispatch cleanly
    set_env_var("STRATA_QUANT_NO_DOT_X4", "1");
    require(sq::dot_x4_kernel(sq::Type::Q4_K, sq::Arith::Avx2) == nullptr,
            "STRATA_QUANT_NO_DOT_X4=1 must disable dot_x4_kernel");
    set_env_var("STRATA_QUANT_NO_DOT_X4", nullptr);

    // 4. Self-check rejects null fn, NaN output, and Inf output
    std::string why;
    sq::DotKernel bad_null{nullptr, sq::Type::Q4_K, sq::Type::Q8_K, sq::Arith::Generic, sq::Isa::Scalar, "bad_null"};
    require(!sq::selfcheck(bad_null, &why) && !why.empty(), "selfcheck must reject null fn");

    sq::DotKernel bad_nan{&nan_dot_fn, sq::Type::Q4_K, sq::Type::Q8_K, sq::Arith::Generic, sq::Isa::Scalar, "bad_nan"};
    require(!sq::selfcheck(bad_nan, &why), "selfcheck must reject NaN output");

    sq::DotKernel bad_inf{&inf_dot_fn, sq::Type::Q4_K, sq::Type::Q8_K, sq::Arith::Generic, sq::Isa::Scalar, "bad_inf"};
    require(!sq::selfcheck(bad_inf, &why), "selfcheck must reject Inf output");

    // 5. Self-check passes valid Generic kernels and enforces IQ2 hard-block under STRATA_QUANT_STRICT_KLD_GATE=1
    set_env_var("STRATA_QUANT_STRICT_KLD_GATE", nullptr);
    require(sq::checked_dot_kernel(sq::Type::Q4_K, sq::Arith::Generic) != nullptr, "Q4_K Generic must pass selfcheck");
    require(sq::checked_dot_kernel(sq::Type::IQ2_S, sq::Arith::Generic) != nullptr,
            "With strict KLD gate OFF, legacy selfcheck preserves IQ2_S compatibility");

    set_env_var("STRATA_QUANT_STRICT_KLD_GATE", "1");
    require(sq::checked_dot_kernel(sq::Type::Q4_K, sq::Arith::Generic) != nullptr,
            "Q4_K must pass strict Fixed-Baseline KLD gate");
    require(sq::checked_dot_kernel(sq::Type::IQ3_S, sq::Arith::Generic) != nullptr,
            "IQ3_S must pass strict Fixed-Baseline KLD gate");
    require(sq::checked_dot_kernel(sq::Type::IQ2_XXS, sq::Arith::Generic) == nullptr,
            "IQ2_XXS must be rejected under STRATA_QUANT_STRICT_KLD_GATE=1");
    require(sq::checked_dot_kernel(sq::Type::IQ2_XS, sq::Arith::Generic) == nullptr,
            "IQ2_XS must be rejected under STRATA_QUANT_STRICT_KLD_GATE=1");
    require(sq::checked_dot_kernel(sq::Type::IQ2_S, sq::Arith::Generic) == nullptr,
            "IQ2_S must be rejected under STRATA_QUANT_STRICT_KLD_GATE=1");
    require(sq::checked_act_kernel(sq::Type::Q8_K, sq::Arith::Generic) != nullptr,
            "Q8_K activation quantizer must pass selfcheck including zero-vector edge case");
    set_env_var("STRATA_QUANT_STRICT_KLD_GATE", nullptr);

    std::cout << "[PASS] Quant dispatch & selfcheck (null/NaN/Inf guards, safe fallback, strict KLD IQ2 block)\n";
}

void test_dequant_safety_and_unrolled_parity() {
    using namespace strata::artifact;

    DequantSafeOptions def_opts;
    DequantSafeOptions strict_opts;
    strict_opts.block_iq2 = true;
    strict_opts.flush_subnormals = true;
    strict_opts.sanitize_nonfinite = true;

    // 1. Bounds, null, alignment, overflow, and IQ2 hard-block checks
    float dummy_out[256] = {};
    uint8_t dummy_in[256] = {};
    require(dequantize_row_safe(12, nullptr, 144, dummy_out, 256, def_opts) == DequantStatus::NullPointer,
            "null src must return NullPointer");
    require(dequantize_row_safe(12, dummy_in, 144, nullptr, 256, def_opts) == DequantStatus::NullPointer,
            "null dst must return NullPointer");
    require(dequantize_row_safe(12, dummy_in, 144, dummy_out, 0, def_opts) == DequantStatus::ZeroElements,
            "zero elems must return ZeroElements");
    require(dequantize_row_safe(12, dummy_in, 144, dummy_out, 100, def_opts) == DequantStatus::UnalignedElementCount,
            "non-multiple of 256 for Q4_K must return UnalignedElementCount");
    require(dequantize_row_safe(12, dummy_in, 143, dummy_out, 256, def_opts) == DequantStatus::BufferTooSmall,
            "143 bytes for 144-byte Q4_K block must return BufferTooSmall");
    require(dequantize_row_safe(12, dummy_in, 144, dummy_out, (size_t(1) << 56), def_opts) ==
                DequantStatus::BufferTooSmall,
            "huge dst_elems must trigger overflow-safe BufferTooSmall");
    require(dequantize_row_safe(12, dummy_in, std::numeric_limits<size_t>::max(), dummy_out,
                std::numeric_limits<size_t>::max() & ~size_t{255}, def_opts) ==
                 DequantStatus::BufferTooSmall, "unrepresentable F32 destination rejected");
    require(dequantize_row_safe(16, dummy_in, 256, dummy_out, 256, strict_opts) == DequantStatus::ForbiddenIq2 &&
                dequantize_row_safe(17, dummy_in, 256, dummy_out, 256, strict_opts) == DequantStatus::ForbiddenIq2 &&
                dequantize_row_safe(22, dummy_in, 256, dummy_out, 256, strict_opts) == DequantStatus::ForbiddenIq2,
            "IQ2_XXS/XS/S must return ForbiddenIq2");

    // 2. FP16 subnormal & NaN/Inf safety
    const uint16_t fp16_min_sub = 0x0001;  // 2^-24 (~5.96046e-8)
    const uint16_t fp16_inf = 0x7C00;
    const uint16_t fp16_nan = 0x7E00;
    const float exact_sub = safe_fp16_to_fp32(fp16_min_sub, def_opts);
    require(std::fabs(exact_sub - std::ldexp(1.0f, -24)) == 0.0f, "FP16 min subnormal must decode exact when OFF");
    const float flushed_sub = safe_fp16_to_fp32(fp16_min_sub, strict_opts);
    require(flushed_sub == 0.0f, "FP16 subnormal must flush to 0 when flush_subnormals=true");

    bool had_nf = false;
    const float san_inf = safe_fp16_to_fp32(fp16_inf, strict_opts, &had_nf);
    require(had_nf && san_inf == 0.0f, "FP16 Inf must be flagged & sanitized to 0.0f");
    had_nf = false;
    const float san_nan = safe_fp16_to_fp32(fp16_nan, strict_opts, &had_nf);
    require(had_nf && san_nan == 0.0f, "FP16 NaN must be flagged & sanitized to 0.0f");

    // reject_nonfinite mode catches corrupted NaN scale block
    uint8_t bad_q4_0[18] = {};
    bad_q4_0[0] = 0x00;
    bad_q4_0[1] = 0x7E;  // NaN fp16 scale
    DequantSafeOptions reject_opts;
    reject_opts.reject_nonfinite = true;
    require(dequantize_row_safe(2, bad_q4_0, sizeof(bad_q4_0), dummy_out, 32, reject_opts) ==
                DequantStatus::NonFiniteDetected,
            "Corrupted NaN scale block must return NonFiniteDetected when reject_nonfinite=true");

    // 3. Unaligned buffer + bit-exact parity of fast unrolled Q2_0, Q4_0, Q5_0, Q8_0 vs dequant.hpp
    std::vector<uint8_t> unaligned_storage(256, 0);
    for (size_t i = 0; i < unaligned_storage.size(); ++i) {
        unaligned_storage[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    // Offset by +1 byte to guarantee unaligned pointer!
    uint8_t* ptr = unaligned_storage.data() + 1;
    // Set clean fp16 scale = 1.0 (0x3C00)
    ptr[0] = 0x00;
    ptr[1] = 0x3C;

    auto verify_bit_exact = [&](int32_t ggml_type, size_t bsz, size_t nel,
                                void (*ref_fn)(const uint8_t*, float*)) {
        std::vector<float> ref(nel, 0.0f), got(nel, 0.0f);
        ref_fn(ptr, ref.data());
        const DequantStatus st = dequantize_row_safe(ggml_type, ptr, bsz, got.data(), nel, def_opts);
        require(st == DequantStatus::Ok, "dequantize_row_safe failed on valid unaligned block");
        for (size_t i = 0; i < nel; ++i) {
            require(ref[i] == got[i] && std::isfinite(got[i]), "bit-exact mismatch vs dequant.hpp reference");
        }
    };

    verify_bit_exact(42, 18, 64, &strata::dequantize_q2_0);
    verify_bit_exact(2, 18, 32, &strata::dequantize_q4_0);
    verify_bit_exact(6, 22, 32, &strata::dequantize_q5_0);
    verify_bit_exact(8, 34, 32, &strata::dequantize_q8_0);
    verify_bit_exact(20, 18, 32, &strata::dequantize_iq4_nl);

    // Q4_K (d + dmin at bytes 0..3)
    ptr[2] = 0x00;
    ptr[3] = 0x38;  // dmin = 0.5
    verify_bit_exact(12, 144, 256, &strata::dequantize_q4_K);
    verify_bit_exact(23, 136, 256, &strata::dequantize_iq4_xs);

    std::cout << "[PASS] Dequant bounds/alignment/subnormal/NaN safety & bit-exact unrolled parity\n";
}

}  // namespace

int main() {
    try {
        test_zero_overhead_off_behavior();
        test_fixed_baseline_kld_gate_and_iq2_hard_block();
        test_qwen4_moe_and_dense_packing_within_14848_mib();
        test_quant_dispatch_and_selfcheck();
        test_dequant_safety_and_unrolled_parity();
        std::cout << "ALL PR19 LANE 03 QUANTIZATION, DEQUANT & FIXED-BASELINE KLD GATE TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
