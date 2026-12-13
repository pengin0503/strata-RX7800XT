// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata / Strata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
//
// engine/include/strata/spec/external_block_drafter_rx7800xt.hpp
//
// Header-only C++17 RX 7800 XT (gfx1101, 16 GiB VRAM) adapter for XeStrata's
// External Block Drafter interface (`dflash2`, `bdraft2`, `dspark`, `dfly2`),
// ported from XeStrata commits 725e13c, f6828f7, and bbaaf28.
//
// Key RX 7800 XT invariants enforced by this header:
//   1. Strict opt-in default OFF (`enabled = false`, Delta-KLD = 0.0).
//   2. Dual-OS VRAM budget gating with 512 MiB safety margin for strict 0-SSD:
//        - ubuntu_2404_display  = 15360 MiB (usable ceiling: 14848 MiB)
//        - ubuntu_2404_headless = 15872 MiB (usable ceiling: 15360 MiB)
//        - windows_11_wddm      = 14848 MiB (usable ceiling: 14336 MiB)
//   3. Explicit rejection of Tree-Verify for 30-layer GDN (61.4 MiB recurrent
//      state) — external block drafters run linear Traversal Verification only.
//   4. Exact Speculative Sampling compatibility metadata (`DraftDist`,
//      `SamplerParams` sync, greedy bit-identical clearing, and separated
//      `df2_dq` calibration independent of MTP statistics).

#ifndef STRATA_SPEC_EXTERNAL_BLOCK_DRAFTER_RX7800XT_HPP
#define STRATA_SPEC_EXTERNAL_BLOCK_DRAFTER_RX7800XT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace strata::spec {

// ============================================================================
// 1. RX 7800 XT (gfx1101) Hardware & Dual-OS VRAM Budget Constants
// ============================================================================

inline constexpr const char* kRx7800XtAdapterGpuName = "RX 7800 XT";
inline constexpr const char* kRx7800XtAdapterGpuArch = "gfx1101";
inline constexpr double kRx7800XtPhysicalVramMiB = 16384.0;

inline constexpr double kVramCapUbuntu2404DisplayMiB = 15360.0;
inline constexpr double kVramCapUbuntu2404HeadlessMiB = 15872.0;
inline constexpr double kVramCapWindows11WddmMiB = 14848.0;
inline constexpr double kVramSafetyMarginMiB = 512.0;

// 30-layer GDN recurrent state guard (linear-only; Tree-Verify forbidden)
inline constexpr int kGdnRecurrentLayers = 30;
inline constexpr double kGdnRecurrentStateMiB = 61.4;
inline constexpr bool kAllowTreeVerifyForGdn = false;

// Strict opt-in environment variable (exact "1" required; default OFF)
inline constexpr const char* kExternalBlockDrafterEnvVar =
    "STRATA_EXTERNAL_BLOCK_DRAFTER";

// Traversal Verification / DraftDist limits (XeStrata traversal_verify.hpp)
inline constexpr int kExtDrafterMaxDraftDistK = 8;
inline constexpr int kExtDrafterMaxBlockRows = 16;
inline constexpr int kExtDrafterMaxDrafts = kExtDrafterMaxBlockRows - 1;

// ============================================================================
// 2. Enumerations & String Helpers
// ============================================================================

enum class ExternalBlockDrafterKind : std::uint8_t {
    DFlash2 = 0,  ///< DFlash2 parallel block drafter (5L, ring=2064, target taps)
    BDraft2 = 1,  ///< YASAKANI BDraft2 block drafter (5L, SHEAD auto/off/on)
    DSpark = 2,   ///< Stage-3d DSpark / Inkling-2 Block-N Markov drafter (3L, SWA)
    DFly2 = 3,    ///< DFly2-KV Zero-KV drafter (4L + AttentiveCorrection, 0 B/tok KV)
};

enum class Rx7800XtOsProfile : std::uint8_t {
    Ubuntu2404Display = 0,   ///< 15360 MiB cap (14848 MiB usable after 512 MiB margin)
    Ubuntu2404Headless = 1,  ///< 15872 MiB cap (15360 MiB usable after 512 MiB margin)
    Windows11Wddm = 2,       ///< 14848 MiB cap (14336 MiB usable after 512 MiB margin)
};

enum class ExternalDraftHeadMode : std::uint8_t {
    Auto = 0,  ///< Prefer SHEAD/sketch/shortlist when VRAM & probe allow; fallback to full head
    Off = 1,   ///< Force target full LM head
    On = 2,    ///< Require specialized draft head (SHEAD/sketch/folded/shortlist)
};

enum class ExternalVerifyMode : std::uint8_t {
    Token = 0,      ///< Coupled row-wise exact token equality
    Traversal = 1,  ///< Exact Traversal Verification (Weng et al., arXiv:2505.12398)
};

enum class VerifyTopology : std::uint8_t {
    LinearChain = 0,  ///< Linear block/chain verification (required for GDN & external block drafters)
    TreeVerify = 1,   ///< Speculative tree verification (FORBIDDEN for 30-layer GDN 61.4 MiB state)
};

enum class AdmissionStatus : std::uint8_t {
    Admitted = 0,
    RejectedDisabledByDefault = 1,
    RejectedTreeVerifyOnGdn = 2,
    RejectedTreeVerifyForExternalBlockDrafter = 3,
    RejectedVramBudgetExceeded = 4,
    RejectedSsdSpillForbidden = 5,
    RejectedInvalidInput = 6,
};

inline constexpr const char* drafter_kind_name(ExternalBlockDrafterKind kind) noexcept {
    switch (kind) {
        case ExternalBlockDrafterKind::DFlash2:
            return "dflash2";
        case ExternalBlockDrafterKind::BDraft2:
            return "bdraft2";
        case ExternalBlockDrafterKind::DSpark:
            return "dspark";
        case ExternalBlockDrafterKind::DFly2:
            return "dfly2";
    }
    return "unknown";
}

inline bool parse_drafter_kind(std::string_view name,
                               ExternalBlockDrafterKind& out) noexcept {
    if (name == "dflash2") {
        out = ExternalBlockDrafterKind::DFlash2;
        return true;
    }
    if (name == "bdraft2") {
        out = ExternalBlockDrafterKind::BDraft2;
        return true;
    }
    if (name == "dspark") {
        out = ExternalBlockDrafterKind::DSpark;
        return true;
    }
    if (name == "dfly2") {
        out = ExternalBlockDrafterKind::DFly2;
        return true;
    }
    return false;
}

inline constexpr const char* os_profile_name(Rx7800XtOsProfile profile) noexcept {
    switch (profile) {
        case Rx7800XtOsProfile::Ubuntu2404Display:
            return "ubuntu_2404_display";
        case Rx7800XtOsProfile::Ubuntu2404Headless:
            return "ubuntu_2404_headless";
        case Rx7800XtOsProfile::Windows11Wddm:
            return "windows_11_wddm";
    }
    return "unknown";
}

inline constexpr double os_vram_cap_mib(Rx7800XtOsProfile profile) noexcept {
    switch (profile) {
        case Rx7800XtOsProfile::Ubuntu2404Display:
            return kVramCapUbuntu2404DisplayMiB;
        case Rx7800XtOsProfile::Ubuntu2404Headless:
            return kVramCapUbuntu2404HeadlessMiB;
        case Rx7800XtOsProfile::Windows11Wddm:
            return kVramCapWindows11WddmMiB;
    }
    return kVramCapWindows11WddmMiB;
}

inline constexpr double os_usable_vram_mib(Rx7800XtOsProfile profile) noexcept {
    return os_vram_cap_mib(profile) - kVramSafetyMarginMiB;
}

inline constexpr const char* admission_status_name(AdmissionStatus s) noexcept {
    switch (s) {
        case AdmissionStatus::Admitted:
            return "admitted";
        case AdmissionStatus::RejectedDisabledByDefault:
            return "rejected_disabled_by_default";
        case AdmissionStatus::RejectedTreeVerifyOnGdn:
            return "rejected_tree_verify_on_gdn_61_4mib";
        case AdmissionStatus::RejectedTreeVerifyForExternalBlockDrafter:
            return "rejected_tree_verify_for_external_block_drafter";
        case AdmissionStatus::RejectedVramBudgetExceeded:
            return "rejected_vram_budget_exceeded";
        case AdmissionStatus::RejectedSsdSpillForbidden:
            return "rejected_ssd_spill_forbidden";
        case AdmissionStatus::RejectedInvalidInput:
            return "rejected_invalid_input";
    }
    return "unknown";
}

// ============================================================================
// 3. Exact Speculative Sampling Compatibility Metadata (XeStrata 725e13c/bbaaf28)
// ============================================================================

struct ExactSpeculativeSamplingMeta {
    bool supports_exact_traversal_verify = true;
    bool supports_coupled_draft_sampling = true;
    bool greedy_bit_identical = true;
    bool fp64_free_device_wire = true;            ///< Safe on GPUs/paths avoiding FP64 (DraftDeviceOut)
    bool linear_verify_only_in_verifier = true;   ///< Verifier::commit_tree tap constraint (bbaaf28)
    bool separated_df2_dq_calibration = true;     ///< Rejection stats update df2_dq_* without MTP cross-talk
    int max_draft_dist_k = kExtDrafterMaxDraftDistK;
    double guaranteed_delta_kld = 0.0;            ///< Lossless exact speculative sampling invariant
};

/// Unified descriptor for all 4 XeStrata external block drafters adapted to RX 7800 XT.
struct ExternalBlockDrafterDescriptor {
    ExternalBlockDrafterKind kind = ExternalBlockDrafterKind::DFlash2;
    const char* name = "dflash2";
    int n_layers = 0;
    int hidden = 0;
    int default_block_rows = 8;
    int max_block_rows = 8;
    int ring_slots = 0;            ///< 0 for Zero-KV drafters (dfly2)
    int n_taps = 0;                ///< Target hidden-state tap count
    int draft_steps_per_round = 1; ///< Parallel block pass count for cost normalization
    bool uses_target_taps = true;
    bool zero_draft_kv = false;
    bool supports_shead = false;
    bool supports_folded_head = false;
    bool supports_draft_head_int4 = false;
    bool supports_draft_head_sketch = false;
    bool supports_shortlist = false;
    double default_weights_mib = 0.0;
    double default_workspace_and_ring_mib = 0.0;
    double default_optional_head_mib = 0.0;
    ExactSpeculativeSamplingMeta exact_sampling{};

    constexpr int default_max_drafts() const noexcept {
        return default_block_rows > 1 ? (default_block_rows - 1) : 0;
    }

    constexpr int max_drafts_cap() const noexcept {
        return max_block_rows > 1 ? (max_block_rows - 1) : 0;
    }
};

inline constexpr ExternalBlockDrafterDescriptor make_drafter_descriptor(
    ExternalBlockDrafterKind kind) noexcept {
    ExternalBlockDrafterDescriptor d{};
    d.kind = kind;
    d.exact_sampling = ExactSpeculativeSamplingMeta{};
    switch (kind) {
        case ExternalBlockDrafterKind::DFlash2:
            d.name = "dflash2";
            d.n_layers = 5;
            d.hidden = 2560;
            d.default_block_rows = 8;
            d.max_block_rows = 16;
            d.ring_slots = 2064;  // 2048 window + 16 slack
            d.n_taps = 5;
            d.draft_steps_per_round = 1;
            d.uses_target_taps = true;
            d.zero_draft_kv = false;
            d.supports_shead = false;
            d.supports_folded_head = false;
            d.supports_draft_head_int4 = true;
            d.supports_draft_head_sketch = false;
            d.supports_shortlist = false;
            d.default_weights_mib = 680.0;
            d.default_workspace_and_ring_mib = 64.0;
            d.default_optional_head_mib = 0.0;
            break;

        case ExternalBlockDrafterKind::BDraft2:
            d.name = "bdraft2";
            d.n_layers = 5;
            d.hidden = 5120;
            d.default_block_rows = 8;
            d.max_block_rows = 8;
            d.ring_slots = 2064;
            d.n_taps = 5;
            d.draft_steps_per_round = 1;
            d.uses_target_taps = true;
            d.zero_draft_kv = false;
            d.supports_shead = true;  // XESTRATA_BDRAFT_SHEAD=auto|off|on
            d.supports_folded_head = false;
            d.supports_draft_head_int4 = false;
            d.supports_draft_head_sketch = false;
            d.supports_shortlist = false;
            d.default_weights_mib = 740.0;
            d.default_workspace_and_ring_mib = 96.0;
            d.default_optional_head_mib = 220.0;  // Optional SHEAD
            break;

        case ExternalBlockDrafterKind::DSpark:
            d.name = "dspark";
            d.n_layers = 3;
            d.hidden = 2304;
            d.default_block_rows = 8;
            d.max_block_rows = 8;
            d.ring_slots = 1024;  // SWA window default 1024
            d.n_taps = 4;
            d.draft_steps_per_round = 1;
            d.uses_target_taps = true;
            d.zero_draft_kv = false;
            d.supports_shead = false;
            d.supports_folded_head = true;  // Fingerprint-matched fold.weight/bias
            d.supports_draft_head_int4 = false;
            d.supports_draft_head_sketch = false;
            d.supports_shortlist = true;    // DraftShortlist
            d.default_weights_mib = 420.0;
            d.default_workspace_and_ring_mib = 48.0;
            d.default_optional_head_mib = 96.0;   // Optional folded head / shortlist
            break;

        case ExternalBlockDrafterKind::DFly2:
            d.name = "dfly2";
            d.n_layers = 4;
            d.hidden = 2560;
            d.default_block_rows = 8;
            d.max_block_rows = 16;
            d.ring_slots = 0;     // Zero-KV (0 B/tok): cross-attends into target QSA KV
            d.n_taps = 0;
            d.draft_steps_per_round = 1;
            d.uses_target_taps = false;
            d.zero_draft_kv = true;
            d.supports_shead = false;
            d.supports_folded_head = false;
            d.supports_draft_head_int4 = false;
            d.supports_draft_head_sketch = true;  // DraftHeadSketch
            d.supports_shortlist = false;
            d.default_weights_mib = 510.0;
            d.default_workspace_and_ring_mib = 32.0;  // No draft KV ring
            d.default_optional_head_mib = 64.0;       // Optional sketch head
            break;
    }
    return d;
}

// ============================================================================
// 4. Sampler Synchronization & DraftDist Binding (XeStrata 725e13c/f6828f7)
// ============================================================================

struct SamplerSyncParams {
    bool greedy = true;
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    std::uint64_t seed = 0;
};

struct DraftDistRecord {
    std::uint64_t seed = 0;
    std::uint64_t base = 0;
    std::uint64_t pos = 0;
    std::int32_t status = 0;  ///< 1 = valid sampled Q; 0 = greedy/inactive; -1 = malformed
    std::int32_t round = 0;   ///< 1-based draft step index
    std::int32_t x = -1;      ///< Primary proposed token
    std::int32_t count = 0;   ///< Active entries in [0, kExtDrafterMaxDraftDistK]
    std::array<std::int32_t, kExtDrafterMaxDraftDistK> ids = {-1, -1, -1, -1, -1, -1, -1, -1};
    std::array<double, kExtDrafterMaxDraftDistK> q = {};
};

/// Lightweight host-side synchronization state matching set_draft_sampling()
/// across Dflash2Drafter, Bdraft2Runner, DsparkDrafter, and Dfly2Drafter.
class DraftSamplingBridge {
public:
    void set_draft_sampling(const SamplerSyncParams& sp, bool coupled) noexcept {
        sp_ = sp;
        coupled_ = coupled;
        if (!coupled_ || sp_.greedy || !(sp_.temperature > 0.0f) ||
            !std::isfinite(sp_.temperature)) {
            clear_draft_dists();
        }
    }

    bool sampled_traversal_active() const noexcept {
        return coupled_ && !sp_.greedy && std::isfinite(sp_.temperature) &&
               sp_.temperature > 0.0f;
    }

    bool bind_draft_dist(int idx, const DraftDistRecord& rec) noexcept {
        if (!sampled_traversal_active()) {
            return false;
        }
        if (idx < 0 || idx >= kExtDrafterMaxDrafts) {
            return false;
        }
        if (rec.status != 1 || rec.count < 1 || rec.count > kExtDrafterMaxDraftDistK) {
            return false;
        }
        double sum = 0.0;
        for (int k = 0; k < rec.count; ++k) {
            if (!std::isfinite(rec.q[static_cast<std::size_t>(k)]) ||
                rec.q[static_cast<std::size_t>(k)] < 0.0) {
                return false;
            }
            sum += rec.q[static_cast<std::size_t>(k)];
        }
        if (!(sum > 0.0) || std::fabs(sum - 1.0) > 1e-3) {
            return false;
        }
        dists_[static_cast<std::size_t>(idx)] = rec;
        if (idx + 1 > n_dists_) {
            n_dists_ = idx + 1;
        }
        return true;
    }

    void clear_draft_dists() noexcept { n_dists_ = 0; }
    int n_draft_dists() const noexcept { return n_dists_; }
    const DraftDistRecord* draft_dists() const noexcept {
        return n_dists_ > 0 ? dists_.data() : nullptr;
    }
    const SamplerSyncParams& sampler_params() const noexcept { return sp_; }

private:
    SamplerSyncParams sp_{};
    bool coupled_ = false;
    std::array<DraftDistRecord, kExtDrafterMaxDrafts> dists_{};
    int n_dists_ = 0;
};

/// Separated online calibration tracker for external block drafters (`df2_dq_*`)
/// vs MTP drafts, ensuring rejection-sampling stats do not cross-contaminate MTP.
class SeparatedBlockCalibration {
public:
    static constexpr int kProbBuckets = 10;

    void observe_block_drafts(const float* sel_conf, int window_t, int accepted) noexcept {
        if (sel_conf == nullptr || window_t <= 1) {
            return;
        }
        const int n_drafts = window_t - 1;
        const int acc_clamped = std::clamp(accepted, 0, n_drafts);
        for (int j = 0; j < n_drafts; ++j) {
            const int b = bucket_of(sel_conf[j]);
            const bool ok = (j < acc_clamped);
            df2_hits_[static_cast<std::size_t>(b)] += ok ? 1.0 : 0.0;
            df2_total_[static_cast<std::size_t>(b)] += 1.0;
            if (!ok) {
                break;  // First rejected step ends verification chain
            }
        }
    }

    void observe_mtp_drafts(const float* sel_conf, int window_t, int accepted) noexcept {
        if (sel_conf == nullptr || window_t <= 1) {
            return;
        }
        const int n_drafts = window_t - 1;
        const int acc_clamped = std::clamp(accepted, 0, n_drafts);
        for (int j = 0; j < n_drafts; ++j) {
            const int b = bucket_of(sel_conf[j]);
            const bool ok = (j < acc_clamped);
            mtp_hits_[static_cast<std::size_t>(b)] += ok ? 1.0 : 0.0;
            mtp_total_[static_cast<std::size_t>(b)] += 1.0;
            if (!ok) {
                break;
            }
        }
    }

    double df2_draft_q(float p) const noexcept {
        const int b = bucket_of(p);
        const double prior_hits = 2.0 * clamp_prob(p);
        const double prior_tot = 2.0;
        return (df2_hits_[static_cast<std::size_t>(b)] + prior_hits) /
               (df2_total_[static_cast<std::size_t>(b)] + prior_tot);
    }

    double mtp_draft_q(float p) const noexcept {
        const int b = bucket_of(p);
        const double prior_hits = 2.0 * clamp_prob(p);
        const double prior_tot = 2.0;
        return (mtp_hits_[static_cast<std::size_t>(b)] + prior_hits) /
               (mtp_total_[static_cast<std::size_t>(b)] + prior_tot);
    }

private:
    static double clamp_prob(float p) noexcept {
        if (!std::isfinite(p)) {
            return 0.5;
        }
        return std::clamp(static_cast<double>(p), 0.0, 1.0);
    }

    static int bucket_of(float p) noexcept {
        const double cp = clamp_prob(p);
        const int idx = static_cast<int>(cp * static_cast<double>(kProbBuckets));
        return std::clamp(idx, 0, kProbBuckets - 1);
    }

    std::array<double, kProbBuckets> df2_hits_{};
    std::array<double, kProbBuckets> df2_total_{};
    std::array<double, kProbBuckets> mtp_hits_{};
    std::array<double, kProbBuckets> mtp_total_{};
};

// ============================================================================
// 5. Strict Opt-In Default-OFF Configuration & Admission Engine
// ============================================================================

using EnvLookupFn = const char* (*)(const char* name);

inline const char* default_env_lookup(const char* name) noexcept {
    if (name == nullptr) {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

inline bool is_exact_opt_in_one(const char* value) noexcept {
    return value != nullptr && std::strcmp(value, "1") == 0;
}

struct ExternalBlockDrafterConfig {
    // STRICT OPT-IN DEFAULT OFF: Delta-KLD = 0.0 and 0 MiB allocated when false.
    bool enabled = false;
    ExternalBlockDrafterKind kind = ExternalBlockDrafterKind::DFlash2;
    Rx7800XtOsProfile os_profile = Rx7800XtOsProfile::Ubuntu2404Display;
    ExternalDraftHeadMode head_mode = ExternalDraftHeadMode::Auto;
    ExternalVerifyMode verify_mode = ExternalVerifyMode::Traversal;
    VerifyTopology requested_topology = VerifyTopology::LinearChain;

    // Target model & runtime memory footprint (MiB)
    double base_model_weights_mib = 12100.0;
    double kv_and_runtime_mib = 1200.0;

    // 30-layer GDN recurrent state descriptor (61.4 MiB default for Qwen3.5/4-35B GDN)
    bool has_gdn_recurrent_state = true;
    int gdn_layers = kGdnRecurrentLayers;
    double gdn_recurrent_state_mib = kGdnRecurrentStateMiB;

    // Optional overrides (< 0.0 means use descriptor defaults)
    double drafter_weights_mib_override = -1.0;
    double drafter_workspace_mib_override = -1.0;
    double optional_head_mib_override = -1.0;

    // Strict 0-SSD policy: any request asking to spill to SSD/swap is rejected.
    bool allow_ssd_spill = false;
};

inline ExternalBlockDrafterConfig make_opt_in_config_from_env(
    EnvLookupFn lookup = default_env_lookup) noexcept {
    ExternalBlockDrafterConfig cfg{};
    cfg.enabled = false;  // Explicit default OFF
    if (lookup != nullptr) {
        cfg.enabled = is_exact_opt_in_one(lookup(kExternalBlockDrafterEnvVar));
    }
    return cfg;
}

struct ExternalBlockDrafterPlan {
    AdmissionStatus status = AdmissionStatus::RejectedDisabledByDefault;
    bool admitted = false;
    bool enabled = false;
    ExternalBlockDrafterKind kind = ExternalBlockDrafterKind::DFlash2;
    Rx7800XtOsProfile os_profile = Rx7800XtOsProfile::Ubuntu2404Display;
    VerifyTopology resolved_topology = VerifyTopology::LinearChain;
    ExternalVerifyMode resolved_verify_mode = ExternalVerifyMode::Traversal;
    bool tree_verify_allowed = false;
    bool strict_zero_ssd_satisfied = true;
    bool optional_head_admitted = false;

    double os_vram_cap_mib = 0.0;
    double safety_margin_mib = kVramSafetyMarginMiB;
    double usable_vram_ceiling_mib = 0.0;
    double base_and_gdn_vram_mib = 0.0;
    double drafter_vram_mib = 0.0;
    double total_vram_mib = 0.0;
    double headroom_mib = 0.0;
    double guaranteed_delta_kld = 0.0;
    const char* reason = "rejected_disabled_by_default";
};

namespace detail {

inline bool is_valid_non_negative(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

}  // namespace detail

class ExternalBlockDrafterRx7800XtAdapter {
public:
    static constexpr bool kDefaultEnabled = false;
    static constexpr bool kAllowTreeVerifyOnGdn = kAllowTreeVerifyForGdn;
    static constexpr double kSafetyMarginMiB = kVramSafetyMarginMiB;
    static constexpr double kGdnStateMiB = kGdnRecurrentStateMiB;
    static constexpr int kGdnLayers = kGdnRecurrentLayers;

    static ExternalBlockDrafterPlan evaluate(const ExternalBlockDrafterConfig& cfg) noexcept {
        ExternalBlockDrafterPlan plan{};
        plan.kind = cfg.kind;
        plan.os_profile = cfg.os_profile;
        plan.os_vram_cap_mib = os_vram_cap_mib(cfg.os_profile);
        plan.safety_margin_mib = kVramSafetyMarginMiB;
        plan.usable_vram_ceiling_mib = os_usable_vram_mib(cfg.os_profile);
        plan.resolved_verify_mode = cfg.verify_mode;
        plan.resolved_topology = VerifyTopology::LinearChain;
        plan.tree_verify_allowed = false;
        plan.guaranteed_delta_kld = 0.0;

        // 1. Strict opt-in default-OFF gate
        if (!cfg.enabled) {
            plan.enabled = false;
            plan.admitted = false;
            plan.status = AdmissionStatus::RejectedDisabledByDefault;
            plan.reason = admission_status_name(plan.status);
            plan.drafter_vram_mib = 0.0;
            plan.total_vram_mib = 0.0;
            plan.headroom_mib = plan.usable_vram_ceiling_mib;
            plan.strict_zero_ssd_satisfied = true;
            return plan;
        }
        plan.enabled = true;

        // 2. Validate numeric inputs (reject NaN/Inf/negative)
        const bool gdn_active = cfg.has_gdn_recurrent_state ||
                                cfg.gdn_layers > 0 ||
                                (std::isfinite(cfg.gdn_recurrent_state_mib) &&
                                 cfg.gdn_recurrent_state_mib > 0.0);

        if (!detail::is_valid_non_negative(cfg.base_model_weights_mib) ||
            !detail::is_valid_non_negative(cfg.kv_and_runtime_mib) ||
            !detail::is_valid_non_negative(cfg.gdn_recurrent_state_mib) ||
            cfg.gdn_layers < 0 ||
            !std::isfinite(cfg.drafter_weights_mib_override) ||
            !std::isfinite(cfg.drafter_workspace_mib_override) ||
            !std::isfinite(cfg.optional_head_mib_override)) {
            plan.admitted = false;
            plan.status = AdmissionStatus::RejectedInvalidInput;
            plan.reason = admission_status_name(plan.status);
            plan.strict_zero_ssd_satisfied = true;
            return plan;
        }

        // 3. Strict 0-SSD invariant: never allow SSD/swap spill
        if (cfg.allow_ssd_spill) {
            plan.admitted = false;
            plan.status = AdmissionStatus::RejectedSsdSpillForbidden;
            plan.reason = admission_status_name(plan.status);
            plan.strict_zero_ssd_satisfied = false;
            return plan;
        }

        // 4. Explicit rejection of Tree-Verify for 30-layer GDN (61.4 MiB state)
        //    and for external block drafters (XeStrata bbaaf28 linear-only constraint)
        if (cfg.requested_topology == VerifyTopology::TreeVerify) {
            plan.admitted = false;
            plan.tree_verify_allowed = false;
            plan.resolved_topology = VerifyTopology::LinearChain;
            plan.status = gdn_active
                              ? AdmissionStatus::RejectedTreeVerifyOnGdn
                              : AdmissionStatus::RejectedTreeVerifyForExternalBlockDrafter;
            plan.reason = admission_status_name(plan.status);
            plan.strict_zero_ssd_satisfied = true;
            return plan;
        }

        // 5. Compute drafter VRAM footprint from descriptor + overrides
        const ExternalBlockDrafterDescriptor desc = make_drafter_descriptor(cfg.kind);
        const double weights_mib = (cfg.drafter_weights_mib_override >= 0.0)
                                       ? cfg.drafter_weights_mib_override
                                       : desc.default_weights_mib;
        const double workspace_mib = (cfg.drafter_workspace_mib_override >= 0.0)
                                         ? cfg.drafter_workspace_mib_override
                                         : desc.default_workspace_and_ring_mib;
        const double opt_head_mib = (cfg.optional_head_mib_override >= 0.0)
                                        ? cfg.optional_head_mib_override
                                        : desc.default_optional_head_mib;

        const double gdn_mib = gdn_active ? cfg.gdn_recurrent_state_mib : 0.0;
        const double base_vram =
            cfg.base_model_weights_mib + cfg.kv_and_runtime_mib + gdn_mib;
        const double core_drafter_vram = weights_mib + workspace_mib;

        double chosen_head_mib = 0.0;
        bool head_admitted = false;
        if (cfg.head_mode == ExternalDraftHeadMode::On) {
            chosen_head_mib = opt_head_mib;
            head_admitted = (opt_head_mib > 0.0);
        } else if (cfg.head_mode == ExternalDraftHeadMode::Auto && opt_head_mib > 0.0) {
            // Mirror XeStrata XESTRATA_BDRAFT_SHEAD=auto: include optional head
            // only if it fits strictly inside usable_vram_ceiling_mib (0-SSD).
            if (base_vram + core_drafter_vram + opt_head_mib <=
                plan.usable_vram_ceiling_mib) {
                chosen_head_mib = opt_head_mib;
                head_admitted = true;
            }
        }

        const double drafter_total = core_drafter_vram + chosen_head_mib;
        const double total_vram = base_vram + drafter_total;

        plan.base_and_gdn_vram_mib = base_vram;
        plan.drafter_vram_mib = drafter_total;
        plan.total_vram_mib = total_vram;
        plan.headroom_mib = plan.usable_vram_ceiling_mib - total_vram;
        plan.optional_head_admitted = head_admitted;

        // 6. Dual-OS VRAM budget gate with 512 MiB safety margin (strict 0-SSD)
        if (total_vram > plan.usable_vram_ceiling_mib) {
            plan.admitted = false;
            plan.status = AdmissionStatus::RejectedVramBudgetExceeded;
            plan.reason = admission_status_name(plan.status);
            plan.strict_zero_ssd_satisfied = false;
            return plan;
        }

        plan.admitted = true;
        plan.status = AdmissionStatus::Admitted;
        plan.reason = admission_status_name(plan.status);
        plan.strict_zero_ssd_satisfied = true;
        plan.resolved_topology = VerifyTopology::LinearChain;
        plan.tree_verify_allowed = false;
        plan.guaranteed_delta_kld = desc.exact_sampling.guaranteed_delta_kld;
        return plan;
    }
};

}  // namespace strata::spec

#endif  // STRATA_SPEC_EXTERNAL_BLOCK_DRAFTER_RX7800XT_HPP
