#pragma once
// RX 7800 XT (gfx1101) native_h11p_kernel Wave 2 policy & double-buffered K-step schedule helper.
// Pure C++20 header (zero HIP/CUDA device intrinsics) shared between host unit tests and HIP dispatch.
//
// Toggle: STRATA_PF_H11P_W2=0|1 (default 0 for safe A/B).
// When enabled on gfx1101 for eligible IQ2_*/IQ3_* formats (non-FOLD, non-TAILZERO, non-IQ3SCALE),
// Wave 2 unlocks B_SHORT=false (overlapping B global loads with WMMA) and double-buffered K-step
// weight prefetch (raw_buf[2][raw_words(T)]) whenever the estimated VGPR count stays <= 192 (SCR=0).

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::prefill::h11p_w2 {

// GGUF/ggml quantization type IDs matching strata::quant::types / T_*.
inline constexpr int kTypeIq2Xxs = 16;
inline constexpr int kTypeIq2Xs  = 17;
inline constexpr int kTypeIq3Xxs = 18;
inline constexpr int kTypeIq3S   = 21;
inline constexpr int kTypeIq2S   = 22;

// RX 7800 XT (gfx1101) Wave 2 VGPR budget for 2 blocks/WGP (8 waves/SIMD = 1536 / 8 = 192 VGPRs).
inline constexpr int kDefaultVgprBudget = 192;
inline constexpr int kMaxScratchBytes   = 0;

// Additional VGPR cost of holding uint4 b0, b1, b2, b3 live across the WMMA body (BSHORT=false).
inline constexpr int kAsyncBVgprs = 16;

constexpr bool is_eligible_type(int qtype) noexcept {
    return qtype == kTypeIq2Xxs || qtype == kTypeIq2Xs || qtype == kTypeIq2S ||
           qtype == kTypeIq3Xxs || qtype == kTypeIq3S;
}

constexpr int raw_words_for_type(int qtype) noexcept {
    if (qtype == kTypeIq3Xxs || qtype == kTypeIq3S) return 4;
    if (qtype == kTypeIq2Xxs || qtype == kTypeIq2Xs || qtype == kTypeIq2S) return 3;
    return 0;
}

// Measured Session 10 Wave 1 baselines (gfx1101, B_SHORT=true, W2_DB=false, SCR=0):
//   IQ3_XXS GU:   147 VGPRs
//   IQ3_XXS Down: 144 VGPRs
//   IQ2_XXS GU:   157 VGPRs
// Conservative estimates for sibling IQ2/IQ3 formats until profiled on silicon.
constexpr int base_wave1_vgprs(int qtype, bool gu) noexcept {
    switch (qtype) {
        case kTypeIq3Xxs: return gu ? 147 : 144;
        case kTypeIq3S:   return gu ? 152 : 148;
        case kTypeIq2Xxs: return gu ? 157 : 150;
        case kTypeIq2Xs:  return gu ? 160 : 153;
        case kTypeIq2S:   return gu ? 160 : 153;
        default:          return 256;
    }
}

constexpr int estimate_vgprs(int qtype, bool gu, bool b_short, bool w2_db) noexcept {
    const int base = base_wave1_vgprs(qtype, gu);
    const int b_extra = b_short ? 0 : kAsyncBVgprs;
    const int db_extra = w2_db ? raw_words_for_type(qtype) : 0;
    return base + b_extra + db_extra;
}

struct PolicyInput {
    int  qtype       = kTypeIq3Xxs;
    bool gu          = true;
    bool d16         = false;
    bool fold        = false;
    bool tail_zero   = false;
    bool iq3_scale   = false;
    bool is_gfx1101  = true;
    int  w2_env      = 0;      // STRATA_PF_H11P_W2: 0 (default) or 1
    int  b_short_env = -1;     // STRATA_PF_H11P_B_SHORT: -1 unset, 0 off, 1 on
    int  vgpr_budget = kDefaultVgprBudget;
};

struct PolicyDecision {
    bool        b_short       = false;
    bool        w2_db         = false;
    int         est_vgprs     = 0;
    bool        within_budget = false;
    const char* reason        = "";
};

constexpr PolicyDecision select_policy(const PolicyInput& in) noexcept {
    const int budget = in.vgpr_budget > 0 ? in.vgpr_budget : kDefaultVgprBudget;
    const bool legacy_b_short = (in.b_short_env == 1);

    if (in.w2_env != 1) {
        const int est = estimate_vgprs(in.qtype, in.gu, legacy_b_short, false);
        return {legacy_b_short, false, est, est <= budget, "w2_off_legacy"};
    }
    if (!in.is_gfx1101) {
        const int est = estimate_vgprs(in.qtype, in.gu, legacy_b_short, false);
        return {legacy_b_short, false, est, est <= budget, "not_gfx1101"};
    }
    if (in.fold || in.tail_zero || in.iq3_scale) {
        const int est = estimate_vgprs(in.qtype, in.gu, legacy_b_short, false);
        return {legacy_b_short, false, est, est <= budget, "incompatible_variant"};
    }
    if (!is_eligible_type(in.qtype)) {
        const int est = estimate_vgprs(in.qtype, in.gu, legacy_b_short, false);
        return {legacy_b_short, false, est, est <= budget, "ineligible_type"};
    }
    if (in.b_short_env == 1) {
        const int est = estimate_vgprs(in.qtype, in.gu, true, false);
        return {true, false, est, est <= budget, "forced_b_short"};
    }

    // W2 enabled: prefer B_SHORT=false + double-buffered K-step raw prefetch.
    const int est_db = estimate_vgprs(in.qtype, in.gu, false, true);
    if (est_db <= budget) {
        return {false, true, est_db, true, "w2_async_b_and_db"};
    }

    // Fall back to B_SHORT=false without second raw buffer if it fits within budget.
    const int est_async_b = estimate_vgprs(in.qtype, in.gu, false, false);
    if (est_async_b <= budget) {
        return {false, false, est_async_b, true, "w2_async_b_only"};
    }

    // Final safety fallback to Wave 1 B_SHORT=true to guarantee SCR=0.
    const int est_short = estimate_vgprs(in.qtype, in.gu, true, false);
    return {true, false, est_short, est_short <= budget, "w2_vgpr_fallback_b_short"};
}

// Strict parser for STRATA_PF_H11P_W2 ("1" -> true, unset/empty/"0"/other -> false).
inline bool parse_w2_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool w2_env_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = parse_w2_env(std::getenv("STRATA_PF_H11P_W2")) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

// Explicit double-buffered K-step event trace matching native_h11p_kernel<..., W2_DB=true>.
enum class OpKind : uint8_t {
    LoadW = 0,
    PutW  = 1,
    LoadB = 2,
    StoreB = 3,
    Barrier = 4,
    Wmma  = 5,
};

struct ScheduleOp {
    OpKind kind;
    int    stage;
    int    slot;   // 0 or 1 for LoadW/PutW, -1 otherwise
};

inline std::vector<ScheduleOp> build_w2_db_schedule(int ns) {
    std::vector<ScheduleOp> ops;
    if (ns <= 0) return ops;
    ops.reserve(static_cast<size_t>(ns) * 6u + 4u);

    // Prologue:
    ops.push_back({OpKind::LoadW, 0, 0});
    ops.push_back({OpKind::LoadB, 0, -1});
    if (ns > 1) {
        ops.push_back({OpKind::LoadW, 1, 1});   // overlapped with put(0)
    }
    ops.push_back({OpKind::PutW, 0, 0});
    ops.push_back({OpKind::StoreB, 0, -1});
    if (ns > 1) {
        ops.push_back({OpKind::LoadB, 1, -1});
    }

    // Main K-stage loop:
    for (int s = 0; s < ns; ++s) {
        ops.push_back({OpKind::Barrier, s, -1});
        ops.push_back({OpKind::Wmma, s, -1});
        if (s + 1 < ns) {
            ops.push_back({OpKind::Barrier, s, -1});
            if (s + 2 < ns) {
                ops.push_back({OpKind::LoadW, s + 2, s & 1});   // dead slot after put(s)
            }
            ops.push_back({OpKind::PutW, s + 1, (s + 1) & 1});
            ops.push_back({OpKind::StoreB, s + 1, -1});
            if (s + 2 < ns) {
                ops.push_back({OpKind::LoadB, s + 2, -1});
            }
        }
    }
    return ops;
}

}  // namespace strata::prefill::h11p_w2
