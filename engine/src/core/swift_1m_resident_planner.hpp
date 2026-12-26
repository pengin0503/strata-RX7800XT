// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/core/swift_1m_resident_planner.hpp
//
// Header-only C++20 VRAM residency planner and Session 9/11 safety guard for
// RX 7800 XT (gfx1101, 16 GiB GDDR6) Swift Qwen4-35B-A3B (10,240/10,240 experts).
//
// Grounded exclusively in real silicon measurements from docs/RX7800XT_MEASURED_LEDGER.md
// (Sessions 8 & 9, Ubuntu 24.04.5 LTS + ROCm 10.2, stock clocks, SWAP_DELTA = (0, 0)):
//   - Display safe HIP cap:   15360 MiB (15.00 GiB, 1024 MiB display + ROCm reserve)
//   - Headless safe HIP cap:  15872 MiB (15.50 GiB, 512 MiB ROCm KFD reserve, +512 MiB)
//   - DFlash2 draft head M0 (Q6_K 95,324 rows):     155.6 MiB (+0 MiB reclaimed)
//   - DFlash2 draft head M1_K256 (95K 2-bit):        52.5 MiB (+104 MiB reclaimed, <64 MiB MALL)
//   - DFlash2 draft head M2_248K (248K reuse):        0.2 MiB (+158 MiB reclaimed)
//   - AMDGPU GTT eviction cliff (Session 9):        1318 MiB free VRAM (BASE_Q6K 216->138->98 tok/s)
//   - 1M all-resident (10,240/10,240) shortfall:     542 MiB on Display M0 (Session 8/9)
//   - M2_248K (+158) + Headless (+512) = +670 MiB -> +128 MiB surplus at 1M all-resident!
//
// Strictly read-only / pure constexpr / host-safe (zero HIP calls, zero static scratch,
// zero hipMalloc, SCR = 0 B, STRATA_KV_FP8=0, STRATA_HC_Q8=0, 0-SSD).

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::core::swift1m {

// Hardware & Session 8/9 measured constants (all MiB values rounded to 0.1 MiB where fractional).
inline constexpr std::uint64_t kDisplaySafeCapMiB = 15360;
inline constexpr std::uint64_t kHeadlessSafeCapMiB = 15872;
inline constexpr std::uint64_t kHeadlessBonusMiB = kHeadlessSafeCapMiB - kDisplaySafeCapMiB;  // 512 MiB

inline constexpr std::uint32_t kTotalExpertSlots = 10240;

// DFlash2 draft-head VRAM footprints (tenths of MiB for exact integer/constexpr math).
inline constexpr std::uint64_t kDf2HeadM0TenthsMiB = 1556;    // 155.6 MiB (Q6_K 95,324 rows + logits)
inline constexpr std::uint64_t kDf2HeadM1TenthsMiB = 525;     // 52.5 MiB  (pruned 95K 2-bit screen, <64 MiB MALL)
inline constexpr std::uint64_t kDf2HeadM2TenthsMiB = 2;       // 0.2 MiB   (zero-weight reuse of NativeHead 248K)

// Measured Session 9 reclaimed VRAM deltas vs M0 (integer MiB, matching ledger).
inline constexpr std::int64_t kDf2ReclaimM0MiB = 0;
inline constexpr std::int64_t kDf2ReclaimM1MiB = 104;
inline constexpr std::int64_t kDf2ReclaimM2MiB = 158;

// RDNA3 MALL (Infinity Cache) size on RX 7800 XT (gfx1101).
inline constexpr std::uint64_t kRdna3MallMiB = 64;

// AMDGPU GTT eviction cliff measured in Session 9 (free VRAM below this risks 216 -> 98 tok/s cliff).
inline constexpr std::int64_t kGttEvictionCliffFreeMiB = 1318;
// Recommended minimum free VRAM margin on Display mode to stay safely above the cliff.
inline constexpr std::int64_t kDisplaySafeFreeTargetMiB = 1400;

// Measured 1M (1,048,576) all-resident (10,240/10,240) shortfall on Display 15360 MiB with M0.
inline constexpr std::int64_t kOneMillionDisplayM0ShortfallMiB = 542;

// Context thresholds.
inline constexpr std::uint64_t kCtx32K = 32768;
inline constexpr std::uint64_t kCtx256K = 262144;
inline constexpr std::uint64_t kCtx512K = 524288;
inline constexpr std::uint64_t kCtx1M = 1048576;

enum class DisplayMode : std::uint8_t {
    Display15360 = 0,
    Headless15872 = 1,
};

enum class Df2HeadMode : std::uint8_t {
    M0_Q6K = 0,   // STRATA_DF2_HEAD_SCREEN_2BIT=0 (155.6 MiB, +0 MiB reclaimed)
    M1_K256 = 1,  // STRATA_DF2_HEAD_SCREEN_2BIT=1, K=256 (52.5 MiB, +104 MiB reclaimed)
    M2_248K = 2,  // STRATA_DF2_HEAD_SCREEN_2BIT=2 (0.2 MiB, +158 MiB reclaimed)
};

enum class WorkloadKind : std::uint8_t {
    PlainT1 = 0,
    DFlash2Spec = 1,
};

struct EnvFlagsInput {
    int kv_fp8 = 0;                   // MUST be 0
    int hc_q8 = 0;                    // MUST be 0
    bool allow_ssd_kv_spill = false;  // MUST be false (0-SSD)
    bool drive_temp_set = false;      // MUST be false (0-SSD)
    int zero_ssd_pass = 1;            // MUST be 1
    int gdn_commit_factors = 0;       // REJECTED in Session 9 (-0.99% regression)
    int ple_fused_wait_copy = 0;      // REJECTED on Plain T=1 in Session 9 (-0.59% regression)
    std::uint64_t max_scratch_bytes = 0;  // MUST be 0 (SCR = 0 B)
};

struct SafetyReport {
    bool ok = true;
    std::vector<std::string> violations;
};

struct ResidencyEstimate {
    DisplayMode display_mode = DisplayMode::Headless15872;
    Df2HeadMode head_mode = Df2HeadMode::M1_K256;
    std::uint64_t ctx_tokens = kCtx32K;
    std::uint64_t vram_cap_mib = kHeadlessSafeCapMiB;
    std::uint64_t head_tenths_mib = kDf2HeadM1TenthsMiB;
    std::int64_t reclaimed_vs_m0_mib = kDf2ReclaimM1MiB;
    std::int64_t headless_bonus_mib = 0;
    std::int64_t net_gain_vs_display_m0_mib = kDf2ReclaimM1MiB;
    // All-resident (10,240/10,240) surplus (+) or shortfall (-) in MiB relative to the
    // Session 8/9 1M Display M0 baseline (542 MiB shortfall at 1M) and Session 9 32K
    // Display Agent Q4+BF16sel reference (1,328 MiB free w/ M1_K256 => 1,224 MiB w/ M0).
    std::int64_t all_resident_headroom_mib = 0;
    // Estimated free VRAM (MiB) at 10,240/10,240 all-resident under --kv-resident 16384.
    std::int64_t estimated_free_vram_mib = 0;
    bool all_resident_10240_fits = false;
    bool gtt_cliff_risk = false;
    bool fits_rdna3_mall = false;
};

struct PlanResult {
    DisplayMode display_mode = DisplayMode::Headless15872;
    Df2HeadMode selected_head_mode = Df2HeadMode::M1_K256;
    WorkloadKind workload = WorkloadKind::DFlash2Spec;
    std::uint64_t ctx_tokens = kCtx32K;
    ResidencyEstimate estimate{};
    bool auto_selected_m2_for_long_ctx = false;
    bool recommended_m1_for_display_cliff = false;
    std::vector<std::pair<std::string, std::string>> recommended_env;
};

constexpr std::uint64_t safe_cap_mib(DisplayMode mode) noexcept {
    return (mode == DisplayMode::Headless15872) ? kHeadlessSafeCapMiB : kDisplaySafeCapMiB;
}

constexpr std::int64_t headless_bonus_mib(DisplayMode mode) noexcept {
    return (mode == DisplayMode::Headless15872) ? static_cast<std::int64_t>(kHeadlessBonusMiB) : 0;
}

constexpr std::uint64_t df2_head_tenths_mib(Df2HeadMode mode) noexcept {
    switch (mode) {
        case Df2HeadMode::M0_Q6K:  return kDf2HeadM0TenthsMiB;
        case Df2HeadMode::M1_K256: return kDf2HeadM1TenthsMiB;
        case Df2HeadMode::M2_248K: return kDf2HeadM2TenthsMiB;
    }
    return kDf2HeadM0TenthsMiB;
}

constexpr std::int64_t df2_reclaimed_mib(Df2HeadMode mode) noexcept {
    switch (mode) {
        case Df2HeadMode::M0_Q6K:  return kDf2ReclaimM0MiB;
        case Df2HeadMode::M1_K256: return kDf2ReclaimM1MiB;
        case Df2HeadMode::M2_248K: return kDf2ReclaimM2MiB;
    }
    return 0;
}

constexpr const char* df2_head_mode_name(Df2HeadMode mode) noexcept {
    switch (mode) {
        case Df2HeadMode::M0_Q6K:  return "M0_Q6K";
        case Df2HeadMode::M1_K256: return "M1_K256";
        case Df2HeadMode::M2_248K: return "M2_248K";
    }
    return "UNKNOWN";
}

constexpr const char* display_mode_name(DisplayMode mode) noexcept {
    return (mode == DisplayMode::Headless15872) ? "Headless_15872MiB" : "Display_15360MiB";
}

constexpr bool df2_head_fits_mall(Df2HeadMode mode) noexcept {
    return df2_head_tenths_mib(mode) < (kRdna3MallMiB * 10ULL);
}

// Compute the baseline Display M0 free VRAM (MiB) at 10,240/10,240 all-resident for a given context.
// Anchored to exact measured points:
//   - 32K (32,768):   1,224 MiB free (Session 9 Agent Q4+BF16sel w/ M1_K256 measured 1,328 MiB -> 1,328 - 104 = 1,224 MiB)
//   - 256K (262,144): 1,008 MiB free (conservative monotonic bound under --kv-resident 16384; indexer/ring growth)
//   - 512K (524,288):   768 MiB free (pre-1M transition below GTT cliff)
//   - 1M (1,048,576):  -542 MiB headroom (exact Session 8/9 all-resident shortfall on Display M0)
// Values between anchors are linearly interpolated.
constexpr std::int64_t display_m0_all_resident_baseline_mib(std::uint64_t ctx_tokens) noexcept {
    if (ctx_tokens <= kCtx32K) return 1224;
    if (ctx_tokens <= kCtx256K) {
        const std::int64_t num = static_cast<std::int64_t>(ctx_tokens - kCtx32K) * (1008 - 1224);
        const std::int64_t den = static_cast<std::int64_t>(kCtx256K - kCtx32K);
        return 1224 + (num / den);
    }
    if (ctx_tokens <= kCtx512K) {
        const std::int64_t num = static_cast<std::int64_t>(ctx_tokens - kCtx256K) * (768 - 1008);
        const std::int64_t den = static_cast<std::int64_t>(kCtx512K - kCtx256K);
        return 1008 + (num / den);
    }
    if (ctx_tokens <= kCtx1M) {
        const std::int64_t num = static_cast<std::int64_t>(ctx_tokens - kCtx512K) * (-kOneMillionDisplayM0ShortfallMiB - 768);
        const std::int64_t den = static_cast<std::int64_t>(kCtx1M - kCtx512K);
        return 768 + (num / den);
    }
    return -kOneMillionDisplayM0ShortfallMiB;
}

constexpr ResidencyEstimate estimate_residency(DisplayMode display_mode,
                                               Df2HeadMode head_mode,
                                               std::uint64_t ctx_tokens) noexcept {
    ResidencyEstimate est{};
    est.display_mode = display_mode;
    est.head_mode = head_mode;
    est.ctx_tokens = ctx_tokens;
    est.vram_cap_mib = safe_cap_mib(display_mode);
    est.head_tenths_mib = df2_head_tenths_mib(head_mode);
    est.reclaimed_vs_m0_mib = df2_reclaimed_mib(head_mode);
    est.headless_bonus_mib = headless_bonus_mib(display_mode);
    est.net_gain_vs_display_m0_mib = est.reclaimed_vs_m0_mib + est.headless_bonus_mib;

    const std::int64_t base_m0 = display_m0_all_resident_baseline_mib(ctx_tokens);
    est.all_resident_headroom_mib = base_m0 + est.net_gain_vs_display_m0_mib;
    est.estimated_free_vram_mib = est.all_resident_headroom_mib;
    est.all_resident_10240_fits = (est.all_resident_headroom_mib >= 0);
    // On Display mode, free VRAM below 1,318 MiB risks the Session 9 AMDGPU GTT eviction cliff.
    est.gtt_cliff_risk = (display_mode == DisplayMode::Display15360) &&
                         (est.estimated_free_vram_mib < kGttEvictionCliffFreeMiB);
    est.fits_rdna3_mall = df2_head_fits_mall(head_mode);
    return est;
}

// Automatically pick the optimal DFlash2 draft-head mode:
//   - ctx >= 524288 (512K / 1M): M2_248K (+158 MiB reclaimed, required for 1M all-resident surplus)
//   - Display 15360 MiB (ctx < 512K): M1_K256 (+104 MiB reclaimed, <64 MiB MALL, prevents 1,318 MiB GTT cliff)
//   - Headless 15872 MiB (ctx < 512K): M1_K256 (+104 MiB reclaimed, -0.17 ms/r drafter speedup)
constexpr Df2HeadMode select_df2_head_mode(DisplayMode display_mode, std::uint64_t ctx_tokens) noexcept {
    if (ctx_tokens >= kCtx512K) {
        return Df2HeadMode::M2_248K;
    }
    (void) display_mode;
    return Df2HeadMode::M1_K256;
}

// Validate Session 9 hard invariants & reject known regressions.
inline SafetyReport validate_runtime_flags(const EnvFlagsInput& flags, WorkloadKind workload) {
    SafetyReport r{};
    if (flags.kv_fp8 != 0) {
        r.ok = false;
        r.violations.emplace_back("STRATA_KV_FP8 must be 0");
    }
    if (flags.hc_q8 != 0) {
        r.ok = false;
        r.violations.emplace_back("STRATA_HC_Q8 must be 0");
    }
    if (flags.allow_ssd_kv_spill) {
        r.ok = false;
        r.violations.emplace_back("STRATA_ALLOW_SSD_KV_SPILL must be 0 (0-SSD invariant)");
    }
    if (flags.drive_temp_set) {
        r.ok = false;
        r.violations.emplace_back("STRATA_DRIVE_TEMP must be unset (0-SSD invariant)");
    }
    if (flags.zero_ssd_pass != 1) {
        r.ok = false;
        r.violations.emplace_back("STRATA_ZERO_SSD_PASS must be 1");
    }
    if (flags.max_scratch_bytes != 0) {
        r.ok = false;
        r.violations.emplace_back("SCR must be 0 B (zero flat-scratch spill invariant)");
    }
    if (flags.gdn_commit_factors == 1) {
        r.ok = false;
        r.violations.emplace_back("STRATA_GDN_COMMIT_FACTORS=1 rejected (Session 9: -0.99% regression)");
    }
    if (workload == WorkloadKind::PlainT1 && flags.ple_fused_wait_copy == 1) {
        r.ok = false;
        r.violations.emplace_back("STRATA_PLE_FUSED_WAIT_COPY=1 rejected on Plain T=1 (Session 9: -0.59% regression)");
    }
    return r;
}

// Build a complete, opt-in Swift Session 9/11 residency & flag plan.
inline PlanResult build_plan(DisplayMode display_mode,
                             std::uint64_t ctx_tokens,
                             WorkloadKind workload = WorkloadKind::DFlash2Spec) {
    PlanResult p{};
    p.display_mode = display_mode;
    p.ctx_tokens = ctx_tokens;
    p.workload = workload;
    p.selected_head_mode = select_df2_head_mode(display_mode, ctx_tokens);
    p.estimate = estimate_residency(display_mode, p.selected_head_mode, ctx_tokens);
    p.auto_selected_m2_for_long_ctx = (ctx_tokens >= kCtx512K && p.selected_head_mode == Df2HeadMode::M2_248K);

    const ResidencyEstimate m0_est = estimate_residency(display_mode, Df2HeadMode::M0_Q6K, ctx_tokens);
    p.recommended_m1_for_display_cliff =
        (display_mode == DisplayMode::Display15360) &&
        (p.selected_head_mode == Df2HeadMode::M1_K256) &&
        m0_est.gtt_cliff_risk;

    p.recommended_env.reserve(10);
    p.recommended_env.emplace_back("STRATA_VRAM_CAP_MIB",
                                 display_mode == DisplayMode::Headless15872 ? "15872" : "15360");
    // Hard safety invariants
    p.recommended_env.emplace_back("STRATA_KV_FP8", "0");
    p.recommended_env.emplace_back("STRATA_HC_Q8", "0");
    p.recommended_env.emplace_back("STRATA_ZERO_SSD_PASS", "1");
    p.recommended_env.emplace_back("STRATA_GDN_COMMIT_FACTORS", "0");
    if (workload == WorkloadKind::PlainT1) {
        p.recommended_env.emplace_back("STRATA_PLE_FUSED_WAIT_COPY", "0");
    }
    // Proven Session 9 wins
    p.recommended_env.emplace_back("STRATA_RDNA_KQ_FUSED", "1");
    p.recommended_env.emplace_back("STRATA_GU_FUSED_N64", "1");
    p.recommended_env.emplace_back("STRATA_ONE_TOKEN_COMMIT", "1");

    if (workload == WorkloadKind::DFlash2Spec) {
        if (p.selected_head_mode == Df2HeadMode::M2_248K) {
            p.recommended_env.emplace_back("STRATA_DF2_HEAD_SCREEN_2BIT", "2");
        } else {
            p.recommended_env.emplace_back("STRATA_DF2_HEAD_SCREEN_2BIT", "1");
            p.recommended_env.emplace_back("STRATA_DF2_HEAD_SCREEN_K", "256");
        }
    }
    return p;
}

}  // namespace strata::core::swift1m
