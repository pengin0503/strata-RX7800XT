// engine/include/strata/core/kv_1m_budget_planner.hpp (PR #14 Package C + PR #19 Lane 02 + Wave T5)
// 4K-1M Context Budget Planner for Qwen4-35B-A3B (MoE) and Qwen4-27B Dense on RX 7800 XT + 32 GiB DDR5.
// Wired to strata::common (rx7800xt_env_guard.hpp, rx7800xt_kv_tiered_pager.hpp) and sota_common_primitives.hpp;
// default-OFF (Delta-KLD = 0.0).
#pragma once
#ifndef STRATA_CORE_KV_1M_BUDGET_PLANNER_HPP
#define STRATA_CORE_KV_1M_BUDGET_PLANNER_HPP

#include "strata/core/sota_common_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/common/rx7800xt_kv_tiered_pager.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata {
namespace core {
namespace kv1m {

// Byte/MiB/GiB conversion constants (wired to strata::common::kKvPagerMiB)
inline constexpr double kBytesPerMiB = static_cast<double>(strata::common::kKvPagerMiB);
inline constexpr double kMiBPerGiB   = 1024.0;

// Hardware limits (wired to strata::common RX 7800 XT platform caps)
inline constexpr double kRx7800XtWin11SafeHipCapMib = static_cast<double>(strata::common::kWin11WddmVramCapMiB);  // 14848 MiB
inline constexpr double kRx7800XtSafeHipCapMib      = kRx7800XtWin11SafeHipCapMib;
inline constexpr double kRx7800XtLinuxSafeHipCapMib = static_cast<double>(strata::common::kLinuxRocmVramCapMiB);  // 15872 MiB
inline constexpr double kWddmPinnedCapMib           = 12288.0;  // 12.00 GiB Win11 WDDM pinned limit
inline constexpr double kTransferRingPinnedMib      = 64.0;     // 64 MiB DMA transfer ring
inline constexpr double kDefaultHostRamUsableMib    = static_cast<double>(strata::common::kWin11WddmRamCapMiB);   // 26112 MiB
inline constexpr double kLinuxHostRamUsableMib      = static_cast<double>(strata::common::kLinuxRocmRamCapMiB);   // 28160 MiB

// PHOTON-Hopfield structural constants (matching `strata/core/qsa_photon_residual.hpp`)
inline constexpr int64_t kPhotonBlockTokens   = 64;
inline constexpr int64_t kPhotonAtomsPerBlock = 2;
inline constexpr int64_t kPhotonSplits        = 32;
inline constexpr int64_t kPhotonMaxNq         = 16;

// Reference 256K Qwen4-35B-A3B (10 QSA layers) VRAM deltas
inline constexpr double kPhoton256kQ4LiteVramMib             = 241.25;
inline constexpr double kIndexerInt8256kQ4LiteVramDeltaMib   = -238.75;
inline constexpr double kPhotonPlusInt8256kQ4LiteNetDeltaMib = 2.50;

inline constexpr int64_t kCtxCheckpoints[5]     = {32768, 131072, 262144, 524288, 1048576};
inline constexpr int64_t kCtxCheckpointsFull[8] = {4096, 8192, 16384, 32768, 131072, 262144, 524288, 1048576};

enum class HostOsTarget : uint8_t { Win11 = 0, Linux = 1 };
enum class KvQuantFormat : uint8_t { Int8 = 0, K8V4 = 1, OctaveK3V4 = 2 };
enum class PleQuantFormat : uint8_t { None = 0, PleQ4 = 1, PleCp2 = 2 };
enum class DrafterMode : uint8_t { None = 0, Mtp = 1, DFlash2 = 2 };
enum class IndexerStorageMode : uint8_t { Fp32 = 0, Int8Fp16Scale = 1, Int8Fp32Scale = 2 };
enum class PhotonResidualMode : uint8_t { Disabled = 0, ResidualOnly = 1, FullWithPureBuffers = 2 };
enum class KvPlacementPolicy : uint8_t {
    AutoStreamOnOverflow     = 0,
    ForceVramResident        = 1,
    ForceHostStreamSeparated = 2
};

namespace detail {

inline constexpr uint64_t sat_add_u64_ce(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
    return (a > kMax - b) ? kMax : (a + b);
}

inline constexpr uint64_t sat_mul_u64_ce(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
    if (a == 0u || b == 0u) return 0u;
    return (a > kMax / b) ? kMax : (a * b);
}

inline bool eval_opt_in_env(const char* name, const char* env_override = nullptr) noexcept {
    const char* env = (env_override != nullptr) ? env_override : strata::common::default_env_lookup(name);
    return strata::common::is_exact_one(env);
}

inline uint32_t clamp_double_to_u32(double v) noexcept {
    if (std::isnan(v) || v <= 0.0) return 0u;
    if (!std::isfinite(v)) return UINT32_MAX;
    constexpr double kMaxU32 = static_cast<double>(UINT32_MAX);
    return (v >= kMaxU32) ? UINT32_MAX : static_cast<uint32_t>(v);
}

inline constexpr uint64_t ple_bytes_per_row(PleQuantFormat fmt) noexcept {
    switch (fmt) {
        case PleQuantFormat::None:   return 0u;
        case PleQuantFormat::PleQ4:  return 1152u;
        case PleQuantFormat::PleCp2: return 528u;
    }
    return 0u;
}

inline constexpr double drafter_vram_mib(DrafterMode mode) noexcept {
    switch (mode) {
        case DrafterMode::None:    return 0.0;
        case DrafterMode::Mtp:     return 460.0;
        case DrafterMode::DFlash2: return 536.0;
    }
    return 0.0;
}

inline constexpr uint64_t indexer_bytes_per_block(IndexerStorageMode mode) noexcept {
    switch (mode) {
        case IndexerStorageMode::Fp32:          return 512u;
        case IndexerStorageMode::Int8Fp16Scale: return 130u;
        case IndexerStorageMode::Int8Fp32Scale: return 132u;
    }
    return 512u;
}

}  // namespace detail

// Opt-in runtime toggles (default OFF, wired to strata::common::is_exact_one)
inline bool kv_1m_budget_planner_enabled() noexcept {
    return detail::eval_opt_in_env("STRATA_KV_1M_PLANNER");
}

inline bool qsa_photon_budget_enabled(const char* env_override = nullptr) noexcept {
    return detail::eval_opt_in_env("STRATA_QSA_PHOTON", env_override);
}

inline bool qsa_indexer_int8_budget_enabled(const char* env_override = nullptr) noexcept {
    return detail::eval_opt_in_env("STRATA_QSA_INDEXER_INT8", env_override);
}

inline bool qsa_indexer_int8_fp32_scale_enabled(const char* env_override = nullptr) noexcept {
    return detail::eval_opt_in_env("STRATA_QSA_INDEXER_INT8_FP32_SCALE", env_override);
}

inline IndexerStorageMode resolve_indexer_mode_from_env(
    const char* int8_env_override = nullptr,
    const char* fp32_scale_env_override = nullptr) noexcept {
    if (!qsa_indexer_int8_budget_enabled(int8_env_override)) {
        return IndexerStorageMode::Fp32;
    }
    return qsa_indexer_int8_fp32_scale_enabled(fp32_scale_env_override)
               ? IndexerStorageMode::Int8Fp32Scale
               : IndexerStorageMode::Int8Fp16Scale;
}

inline PhotonResidualMode resolve_photon_mode_from_env(
    const char* photon_env_override = nullptr,
    bool include_pure_buffers = false) noexcept {
    if (!qsa_photon_budget_enabled(photon_env_override)) {
        return PhotonResidualMode::Disabled;
    }
    return include_pure_buffers ? PhotonResidualMode::FullWithPureBuffers
                                : PhotonResidualMode::ResidualOnly;
}

inline constexpr uint64_t kv_bytes_per_cell(KvQuantFormat fmt, int64_t n_head_kv, int64_t head_dim) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0) return 0u;
    const uint64_t nh = static_cast<uint64_t>(n_head_kv);
    const uint64_t hd = static_cast<uint64_t>(head_dim);
    const uint64_t k_q8_blocks = (hd / 64u) + ((hd % 64u != 0u) ? 1u : 0u);
    const uint64_t v_q4_blocks = (hd / 32u) + ((hd % 32u != 0u) ? 1u : 0u);
    const uint64_t k_q8 = detail::sat_add_u64_ce(hd, detail::sat_mul_u64_ce(k_q8_blocks, 2u));
    switch (fmt) {
        case KvQuantFormat::Int8:
            return detail::sat_mul_u64_ce(nh, detail::sat_mul_u64_ce(k_q8, 2u));
        case KvQuantFormat::K8V4:
            return detail::sat_mul_u64_ce(nh, detail::sat_add_u64_ce(k_q8, detail::sat_mul_u64_ce(v_q4_blocks, 18u)));
        case KvQuantFormat::OctaveK3V4: {
            // (248 * hd) / 256 without overflow: hd - ((8 * hd + 255) / 256) is not identical for remainder;
            // decompose hd = 256*q + r => (248*hd)/256 = 248*q + (248*r)/256 (never overflows).
            const uint64_t q = hd / 256u;
            const uint64_t r = hd % 256u;
            const uint64_t per_head = detail::sat_add_u64_ce(detail::sat_mul_u64_ce(248u, q), (248u * r) / 256u);
            return detail::sat_mul_u64_ce(nh, per_head);
        }
    }
    return detail::sat_mul_u64_ce(nh, detail::sat_mul_u64_ce(k_q8, 2u));
}

struct Qwen4_35BA3BGeometry {
    int64_t n_layers         = 40;
    int64_t n_gdn_layers     = 30;
    int64_t n_qsa_layers     = 10;
    int64_t n_embd           = 2048;
    int64_t n_ff_expert      = 512;
    int64_t n_experts        = 256;
    int64_t n_expert_used    = 8;
    int64_t n_head_kv        = 2;
    int64_t head_dim         = 256;
    int64_t ssm_state_size   = 128;
    int64_t ssm_v_heads      = 32;
    int64_t idx_dim          = 128;
    int64_t idx_block        = 4;
    int64_t n_vocab          = 248320;
    int64_t fp16_sink_tokens = 4;
    int64_t fp16_local_win   = 64;
    int64_t n_head           = 16;
};

struct Qwen4_27BDenseGeometry {
    int64_t n_layers           = 64;
    int64_t n_gdn_layers       = 48;
    int64_t n_qsa_layers       = 16;
    int64_t n_embd             = 5120;
    int64_t n_ff               = 14336;
    int64_t n_head             = 24;
    int64_t n_head_kv          = 4;
    int64_t head_dim           = 256;
    int64_t ssm_state_size     = 128;
    int64_t ssm_v_heads        = 48;
    int64_t idx_dim            = 128;
    int64_t idx_block          = 4;
    int64_t n_vocab            = 248320;
    int64_t fp16_sink_tokens   = 4;
    int64_t fp16_local_win     = 64;
    double  weight_bpw         = 3.75;
    double  total_params_b     = 27.0;
    double  workspace_vram_mib = 640.0;
};

struct BudgetHardwareProfile {
    double vram_safe_cap_mib                = kRx7800XtSafeHipCapMib;
    double host_ram_total_mib               = 32768.0;
    double host_ram_usable_mib              = kDefaultHostRamUsableMib;
    double wddm_pinned_cap_mib              = kWddmPinnedCapMib;
    double transfer_ring_pinned_mib         = kTransferRingPinnedMib;
    double runtime_pinned_headroom_mib      = 256.0;
    double dense_and_workspace_vram_mib     = 3174.0;
    double routed_bpw                       = 4.25;
    int64_t vram_kv_stream_window_tokens    = 32768;
    double vram_kv_autostream_threshold_mib = 1536.0;
    bool   wddm_separate_host_kv            = true;
    HostOsTarget os_target                  = HostOsTarget::Win11;
    PhotonResidualMode photon_mode          = PhotonResidualMode::Disabled;
};

inline BudgetHardwareProfile make_rx7800xt_profile(
    HostOsTarget os,
    PhotonResidualMode photon_mode = PhotonResidualMode::Disabled) noexcept {
    const auto& caps = strata::common::get_platform_caps(
        os == HostOsTarget::Linux ? strata::common::PlatformKind::LinuxRocm
                                  : strata::common::PlatformKind::Win11Wddm);
    BudgetHardwareProfile hw{};
    hw.os_target           = os;
    hw.vram_safe_cap_mib   = static_cast<double>(caps.vram_cap_mib);
    hw.host_ram_usable_mib = static_cast<double>(caps.ram_cap_mib);
    hw.wddm_pinned_cap_mib = (os == HostOsTarget::Linux)
                                 ? static_cast<double>(caps.ram_cap_mib)
                                 : kWddmPinnedCapMib;
    hw.photon_mode         = photon_mode;
    return hw;
}

struct Kv1mBudgetPlan {
    int64_t            ctx_tokens            = 0;
    KvQuantFormat      kv_fmt                = KvQuantFormat::OctaveK3V4;
    PleQuantFormat     ple_fmt               = PleQuantFormat::PleCp2;
    DrafterMode        drafter               = DrafterMode::DFlash2;
    IndexerStorageMode idx_mode              = IndexerStorageMode::Int8Fp16Scale;
    PhotonResidualMode photon_mode           = PhotonResidualMode::Disabled;
    HostOsTarget       os_target             = HostOsTarget::Win11;
    bool               kv_streamed_from_host = false;

    double vram_dense_workspace_mib          = 0.0;
    double vram_gdn_state_mib                = 0.0;
    double vram_indexer_mib                  = 0.0;
    double vram_indexer_fp32_baseline_mib    = 0.0;
    double vram_indexer_savings_mib          = 0.0;
    double vram_photon_mib                   = 0.0;
    double vram_photon_indexer_net_delta_mib = 0.0;
    double vram_kv_mib                       = 0.0;
    double vram_drafter_mib                  = 0.0;
    double vram_fixed_total_mib              = 0.0;
    double vram_expert_budget_mib            = 0.0;
    double vram_total_used_mib               = 0.0;
    bool   vram_within_safe_cap              = false;

    uint32_t total_routed_experts  = 0;
    double   expert_size_mib       = 0.0;
    uint32_t vram_resident_experts = 0;
    double   vram_resident_ratio   = 0.0;
    uint32_t host_ram_experts      = 0;
    uint32_t nvme_spill_experts    = 0;

    double ram_host_kv_pageable_mib = 0.0;
    double ram_ple_mib              = 0.0;
    double ram_host_experts_mib     = 0.0;
    double ram_transfer_ring_mib    = 0.0;
    double ram_runtime_overhead_mib = 0.0;
    double ram_total_used_mib       = 0.0;
    bool   ram_within_usable_cap    = false;

    double wddm_pinned_host_kv_mib       = 0.0;
    double wddm_pinned_transfer_ring_mib = 0.0;
    double wddm_pinned_headroom_mib      = 0.0;
    double wddm_pinned_experts_mib       = 0.0;
    double wddm_pinned_total_mib         = 0.0;
    bool   wddm_pinned_within_cap        = false;
    double legacy_unseparated_pinned_mib = 0.0;

    double nvme_spill_mib = 0.0;
    bool   zero_ssd       = false;
    bool   feasible       = false;

    double vram_total_used_gib() const noexcept { return vram_total_used_mib / kMiBPerGiB; }
    double ram_total_used_gib() const noexcept { return ram_total_used_mib / kMiBPerGiB; }
    double wddm_pinned_total_gib() const noexcept { return wddm_pinned_total_mib / kMiBPerGiB; }
    double nvme_spill_gib() const noexcept { return nvme_spill_mib / kMiBPerGiB; }
};

struct Dense27bBudgetPlan {
    int64_t            ctx_tokens            = 0;
    KvQuantFormat      kv_fmt                = KvQuantFormat::OctaveK3V4;
    DrafterMode        drafter               = DrafterMode::None;
    IndexerStorageMode idx_mode              = IndexerStorageMode::Int8Fp16Scale;
    PhotonResidualMode photon_mode           = PhotonResidualMode::Disabled;
    HostOsTarget       os_target             = HostOsTarget::Win11;
    bool               kv_streamed_from_host = false;

    double vram_workspace_mib                = 0.0;
    double vram_gdn_state_mib                = 0.0;
    double vram_indexer_mib                  = 0.0;
    double vram_indexer_fp32_baseline_mib    = 0.0;
    double vram_indexer_savings_mib          = 0.0;
    double vram_photon_mib                   = 0.0;
    double vram_photon_indexer_net_delta_mib = 0.0;
    double vram_kv_mib                       = 0.0;
    double vram_drafter_mib                  = 0.0;
    double vram_weights_mib                  = 0.0;
    double vram_total_used_mib               = 0.0;
    bool   vram_within_safe_cap              = false;

    uint32_t total_layers         = 0;
    double   layer_size_mib       = 0.0;
    uint32_t vram_resident_layers = 0;
    double   vram_resident_ratio  = 0.0;
    uint32_t host_ram_layers      = 0;
    uint32_t nvme_spill_layers    = 0;

    double ram_host_kv_pageable_mib = 0.0;
    double ram_host_weights_mib     = 0.0;
    double ram_transfer_ring_mib    = 0.0;
    double ram_runtime_overhead_mib = 0.0;
    double ram_total_used_mib       = 0.0;
    bool   ram_within_usable_cap    = false;

    double wddm_pinned_host_kv_mib       = 0.0;
    double wddm_pinned_transfer_ring_mib = 0.0;
    double wddm_pinned_headroom_mib      = 0.0;
    double wddm_pinned_weights_mib       = 0.0;
    double wddm_pinned_total_mib         = 0.0;
    bool   wddm_pinned_within_cap        = false;

    double nvme_spill_mib = 0.0;
    bool   zero_ssd       = false;
    bool   feasible       = false;

    double vram_total_used_gib() const noexcept { return vram_total_used_mib / kMiBPerGiB; }
    double ram_total_used_gib() const noexcept { return ram_total_used_mib / kMiBPerGiB; }
    double wddm_pinned_total_gib() const noexcept { return wddm_pinned_total_mib / kMiBPerGiB; }
};

namespace detail {

inline double compute_kv_total_mib_raw(
    int64_t ctx_tokens,
    KvQuantFormat fmt,
    int64_t n_qsa_layers,
    int64_t n_head_kv,
    int64_t head_dim,
    int64_t fp16_sink_tokens,
    int64_t fp16_local_win) noexcept {
    if (ctx_tokens <= 0 || n_qsa_layers <= 0 || n_head_kv <= 0 || head_dim <= 0) return 0.0;
    const uint64_t bpc = kv_bytes_per_cell(fmt, n_head_kv, head_dim);
    double total_bytes = static_cast<double>(n_qsa_layers) * static_cast<double>(ctx_tokens) * static_cast<double>(bpc);
    if (fmt == KvQuantFormat::OctaveK3V4) {
        const uint64_t sink_u = (fp16_sink_tokens > 0) ? static_cast<uint64_t>(fp16_sink_tokens) : 0u;
        const uint64_t win_u  = (fp16_local_win > 0) ? static_cast<uint64_t>(fp16_local_win) : 0u;
        const uint64_t protected_toks = std::min<uint64_t>(
            static_cast<uint64_t>(ctx_tokens), sota_common::saturating_add_u64(sink_u, win_u));
        const double fp16_bpc = static_cast<double>(n_head_kv) * static_cast<double>(head_dim) * 4.0;
        total_bytes += static_cast<double>(n_qsa_layers) * static_cast<double>(protected_toks) *
                       (fp16_bpc - static_cast<double>(bpc));
    }
    return total_bytes / kBytesPerMiB;
}

inline double compute_indexer_mib_raw(
    int64_t ctx_tokens,
    IndexerStorageMode mode,
    int64_t n_qsa_layers,
    int64_t idx_block) noexcept {
    if (ctx_tokens <= 0 || n_qsa_layers <= 0 || idx_block <= 0) return 0.0;
    const uint64_t n_blocks = static_cast<uint64_t>((ctx_tokens - 1) / idx_block) + 1ULL;
    return (static_cast<double>(n_qsa_layers) * static_cast<double>(n_blocks) *
            static_cast<double>(indexer_bytes_per_block(mode))) / kBytesPerMiB;
}

inline double compute_photon_vram_mib_raw(
    int64_t ctx_tokens,
    PhotonResidualMode mode,
    int64_t n_qsa_layers,
    int64_t n_head_kv,
    int64_t head_dim,
    int64_t gqa_group) noexcept {
    using sota_common::saturating_add_u64;
    using sota_common::saturating_mul_u64;
    if (mode == PhotonResidualMode::Disabled || ctx_tokens <= 0 ||
        n_qsa_layers <= 0 || n_head_kv <= 0 || head_dim <= 0 || gqa_group <= 0) {
        return 0.0;
    }
    const uint64_t max_blks = static_cast<uint64_t>((ctx_tokens - 1) / kPhotonBlockTokens) + 1ULL;
    const uint64_t hkv      = static_cast<uint64_t>(n_head_kv);
    const uint64_t hd       = static_cast<uint64_t>(head_dim);
    const uint64_t m        = static_cast<uint64_t>(kPhotonAtomsPerBlock);
    const uint64_t nq       = static_cast<uint64_t>(kPhotonMaxNq);
    const uint64_t splits   = static_cast<uint64_t>(kPhotonSplits);
    const uint64_t gq       = static_cast<uint64_t>(gqa_group);

    const uint64_t blks_hkv_m = saturating_mul_u64(saturating_mul_u64(max_blks, hkv), m);
    const uint64_t atom_bytes = saturating_mul_u64(blks_hkv_m, saturating_mul_u64(hd, sizeof(uint16_t) * 2u));
    const uint64_t alw_bytes  = saturating_mul_u64(blks_hkv_m, sizeof(float));
    const uint64_t scratch_b  = saturating_add_u64(
        saturating_mul_u64(
            saturating_mul_u64(saturating_mul_u64(nq, hkv), saturating_mul_u64(splits, gq)),
            saturating_mul_u64(saturating_add_u64(hd, 2u), sizeof(float))),
        sizeof(int32_t));
    const uint64_t pure_bytes = (mode == PhotonResidualMode::FullWithPureBuffers)
                                    ? saturating_mul_u64(saturating_mul_u64(nq, max_blks), sizeof(float) + sizeof(int32_t))
                                    : 0u;
    const uint64_t per_layer = saturating_add_u64(
        saturating_add_u64(atom_bytes, alw_bytes), saturating_add_u64(scratch_b, pure_bytes));
    return static_cast<double>(saturating_mul_u64(per_layer, static_cast<uint64_t>(n_qsa_layers))) / kBytesPerMiB;
}

struct CoreBudgetSpec {
    int64_t ctx_tokens;
    KvQuantFormat kv_fmt;
    DrafterMode drafter;
    IndexerStorageMode idx_mode;
    KvPlacementPolicy kv_policy;
    int64_t n_gdn_layers;
    int64_t n_qsa_layers;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t head_dim;
    int64_t ssm_state_size;
    int64_t ssm_v_heads;
    int64_t idx_block;
    int64_t fp16_sink_tokens;
    int64_t fp16_local_win;
    double vram_base_mib;
    double ram_extra_fixed_mib;
    uint32_t total_items;
    double item_size_mib;
};

struct CoreBudgetOut {
    int64_t safe_ctx = 0;
    bool kv_streamed_from_host = false;
    double vram_gdn_state_mib = 0.0;
    double vram_indexer_fp32_baseline_mib = 0.0;
    double vram_indexer_mib = 0.0;
    double vram_indexer_savings_mib = 0.0;
    double vram_photon_mib = 0.0;
    double vram_photon_indexer_net_delta_mib = 0.0;
    double vram_kv_mib = 0.0;
    double vram_drafter_mib = 0.0;
    double vram_fixed_total_mib = 0.0;
    double vram_item_budget_mib = 0.0;
    double vram_items_mib = 0.0;
    double vram_total_used_mib = 0.0;
    bool vram_within_safe_cap = false;

    uint32_t vram_resident_items = 0;
    double vram_resident_ratio = 0.0;
    uint32_t host_ram_items = 0;
    uint32_t nvme_spill_items = 0;

    double ram_host_kv_pageable_mib = 0.0;
    double ram_host_items_mib = 0.0;
    double ram_transfer_ring_mib = 0.0;
    double ram_runtime_overhead_mib = 0.0;
    double ram_total_used_mib = 0.0;
    bool ram_within_usable_cap = false;

    double wddm_pinned_host_kv_mib = 0.0;
    double wddm_pinned_transfer_ring_mib = 0.0;
    double wddm_pinned_headroom_mib = 0.0;
    double wddm_pinned_items_mib = 0.0;
    double wddm_pinned_total_mib = 0.0;
    bool wddm_pinned_within_cap = false;
    double legacy_unseparated_pinned_mib = 0.0;

    double nvme_spill_mib = 0.0;
    bool zero_ssd = false;
    bool feasible = false;
};

inline CoreBudgetOut solve_core_budget(const CoreBudgetSpec& s, const BudgetHardwareProfile& hw) noexcept {
    auto nonneg = [](double v) noexcept -> double {
        const double f = sota_common::sanitize_finite_f64(v, 0.0);
        return (f > 0.0) ? f : 0.0;
    };

    const double vram_cap_mib       = nonneg(hw.vram_safe_cap_mib);
    const double host_ram_cap_mib   = nonneg(hw.host_ram_usable_mib);
    const double wddm_pin_cap_mib   = nonneg(hw.wddm_pinned_cap_mib);
    const double xfer_ring_mib      = nonneg(hw.transfer_ring_pinned_mib);
    const double runtime_hdrm_mib   = nonneg(hw.runtime_pinned_headroom_mib);
    const double autostream_thr_mib = nonneg(hw.vram_kv_autostream_threshold_mib);
    const double vram_base_mib      = nonneg(s.vram_base_mib);
    const double ram_extra_mib      = nonneg(s.ram_extra_fixed_mib);
    const double item_size_mib      = nonneg(s.item_size_mib);

    CoreBudgetOut o{};
    o.safe_ctx = std::max<int64_t>(0, s.ctx_tokens);
    const int64_t gqa_group =
        (s.n_head_kv > 0 && s.n_head >= s.n_head_kv) ? (s.n_head / s.n_head_kv) : 8;

    const double gdn_bytes =
        (s.n_gdn_layers > 0 && s.ssm_v_heads > 0 && s.ssm_state_size > 0)
            ? (static_cast<double>(s.n_gdn_layers) * static_cast<double>(s.ssm_v_heads) *
               static_cast<double>(s.ssm_state_size) * static_cast<double>(s.ssm_state_size) * 2.0)
            : 0.0;
    o.vram_gdn_state_mib                = gdn_bytes / kBytesPerMiB;
    o.vram_indexer_fp32_baseline_mib    = compute_indexer_mib_raw(o.safe_ctx, IndexerStorageMode::Fp32, s.n_qsa_layers, s.idx_block);
    o.vram_indexer_mib                  = compute_indexer_mib_raw(o.safe_ctx, s.idx_mode, s.n_qsa_layers, s.idx_block);
    o.vram_indexer_savings_mib          = o.vram_indexer_fp32_baseline_mib - o.vram_indexer_mib;
    o.vram_photon_mib                   = compute_photon_vram_mib_raw(o.safe_ctx, hw.photon_mode, s.n_qsa_layers, s.n_head_kv, s.head_dim, gqa_group);
    o.vram_photon_indexer_net_delta_mib = o.vram_photon_mib - o.vram_indexer_savings_mib;
    o.vram_drafter_mib                  = drafter_vram_mib(s.drafter);

    const double full_kv_mib = compute_kv_total_mib_raw(
        o.safe_ctx, s.kv_fmt, s.n_qsa_layers, s.n_head_kv, s.head_dim, s.fp16_sink_tokens, s.fp16_local_win);
    bool stream_kv = false;
    switch (s.kv_policy) {
        case KvPlacementPolicy::ForceVramResident:
            stream_kv = false;
            break;
        case KvPlacementPolicy::ForceHostStreamSeparated:
            stream_kv = true;
            break;
        case KvPlacementPolicy::AutoStreamOnOverflow:
        default: {
            const double vram_if_resident = vram_base_mib + o.vram_gdn_state_mib + o.vram_indexer_mib +
                                            o.vram_photon_mib + o.vram_drafter_mib + full_kv_mib;
            stream_kv = (full_kv_mib > autostream_thr_mib) || (vram_if_resident > vram_cap_mib);
            break;
        }
    }
    o.kv_streamed_from_host = stream_kv;

    if (stream_kv) {
        const int64_t safe_win = std::max<int64_t>(0, hw.vram_kv_stream_window_tokens);
        const int64_t vram_win_toks = std::min(o.safe_ctx, safe_win);
        o.vram_kv_mib = compute_kv_total_mib_raw(
            vram_win_toks, s.kv_fmt, s.n_qsa_layers, s.n_head_kv, s.head_dim, s.fp16_sink_tokens, s.fp16_local_win);
        o.ram_host_kv_pageable_mib = full_kv_mib;
    } else {
        o.vram_kv_mib = full_kv_mib;
    }

    o.vram_fixed_total_mib = vram_base_mib + o.vram_gdn_state_mib + o.vram_indexer_mib +
                             o.vram_photon_mib + o.vram_kv_mib + o.vram_drafter_mib;

    o.vram_item_budget_mib = std::max(0.0, vram_cap_mib - o.vram_fixed_total_mib);
    const uint32_t max_vram_items =
        (item_size_mib > 0.0) ? clamp_double_to_u32(o.vram_item_budget_mib / item_size_mib) : 0u;
    o.vram_resident_items  = std::min(s.total_items, max_vram_items);
    o.vram_resident_ratio  = (s.total_items > 0u)
                                 ? (static_cast<double>(o.vram_resident_items) / static_cast<double>(s.total_items))
                                 : 1.0;
    o.vram_items_mib       = static_cast<double>(o.vram_resident_items) * item_size_mib;
    o.vram_total_used_mib  = o.vram_fixed_total_mib + o.vram_items_mib;
    o.vram_within_safe_cap = (o.vram_fixed_total_mib <= vram_cap_mib) &&
                             (o.vram_total_used_mib <= vram_cap_mib + 1e-6);

    o.ram_transfer_ring_mib    = hw.wddm_separate_host_kv ? xfer_ring_mib : 0.0;
    o.ram_runtime_overhead_mib = runtime_hdrm_mib;

    const uint32_t remaining_items = s.total_items - o.vram_resident_items;
    const double ram_fixed_mib =
        o.ram_host_kv_pageable_mib + ram_extra_mib + o.ram_transfer_ring_mib + o.ram_runtime_overhead_mib;
    const double ram_for_items_mib = std::max(0.0, host_ram_cap_mib - ram_fixed_mib);
    const uint32_t max_ram_items =
        (item_size_mib > 0.0) ? clamp_double_to_u32(ram_for_items_mib / item_size_mib) : 0u;

    o.host_ram_items        = std::min(remaining_items, max_ram_items);
    o.nvme_spill_items      = remaining_items - o.host_ram_items;
    o.ram_host_items_mib    = static_cast<double>(o.host_ram_items) * item_size_mib;
    o.ram_total_used_mib    = ram_fixed_mib + o.ram_host_items_mib;
    o.ram_within_usable_cap = (o.ram_total_used_mib <= host_ram_cap_mib + 1e-6);

    const double ram_overflow_mib = std::max(0.0, ram_fixed_mib - host_ram_cap_mib);
    o.nvme_spill_mib = static_cast<double>(o.nvme_spill_items) * item_size_mib + ram_overflow_mib;
    o.zero_ssd       = (o.nvme_spill_items == 0u) && (ram_overflow_mib <= 1e-6);

    o.wddm_pinned_headroom_mib = runtime_hdrm_mib;
    if (hw.wddm_separate_host_kv) {
        o.wddm_pinned_transfer_ring_mib = xfer_ring_mib;
        const double pin_budget = std::max(
            0.0, wddm_pin_cap_mib - o.wddm_pinned_headroom_mib - o.wddm_pinned_transfer_ring_mib);
        o.wddm_pinned_items_mib = std::min(o.ram_host_items_mib, pin_budget);
    } else {
        o.wddm_pinned_host_kv_mib = o.ram_host_kv_pageable_mib;
        o.wddm_pinned_items_mib   = o.ram_host_items_mib;
    }
    o.wddm_pinned_total_mib = o.wddm_pinned_host_kv_mib + o.wddm_pinned_transfer_ring_mib +
                              o.wddm_pinned_headroom_mib + o.wddm_pinned_items_mib;
    o.wddm_pinned_within_cap = (o.wddm_pinned_total_mib <= wddm_pin_cap_mib + 1e-6);
    o.legacy_unseparated_pinned_mib =
        o.ram_host_kv_pageable_mib + o.ram_host_items_mib + o.wddm_pinned_headroom_mib;

    o.feasible = o.vram_within_safe_cap && o.ram_within_usable_cap &&
                 o.wddm_pinned_within_cap && o.zero_ssd;
    return o;
}

template <typename PlanT>
inline void populate_common_plan(
    PlanT& p,
    const CoreBudgetOut& o,
    KvQuantFormat kv_fmt,
    DrafterMode drafter,
    IndexerStorageMode idx_mode,
    const BudgetHardwareProfile& hw) noexcept {
    p.ctx_tokens                        = o.safe_ctx;
    p.kv_fmt                            = kv_fmt;
    p.drafter                           = drafter;
    p.idx_mode                          = idx_mode;
    p.photon_mode                       = hw.photon_mode;
    p.os_target                         = hw.os_target;
    p.kv_streamed_from_host             = o.kv_streamed_from_host;
    p.vram_gdn_state_mib                = o.vram_gdn_state_mib;
    p.vram_indexer_mib                  = o.vram_indexer_mib;
    p.vram_indexer_fp32_baseline_mib    = o.vram_indexer_fp32_baseline_mib;
    p.vram_indexer_savings_mib          = o.vram_indexer_savings_mib;
    p.vram_photon_mib                   = o.vram_photon_mib;
    p.vram_photon_indexer_net_delta_mib = o.vram_photon_indexer_net_delta_mib;
    p.vram_kv_mib                       = o.vram_kv_mib;
    p.vram_drafter_mib                  = o.vram_drafter_mib;
    p.vram_total_used_mib               = o.vram_total_used_mib;
    p.vram_within_safe_cap              = o.vram_within_safe_cap;
    p.vram_resident_ratio               = o.vram_resident_ratio;
    p.ram_host_kv_pageable_mib          = o.ram_host_kv_pageable_mib;
    p.ram_transfer_ring_mib             = o.ram_transfer_ring_mib;
    p.ram_runtime_overhead_mib          = o.ram_runtime_overhead_mib;
    p.ram_total_used_mib                = o.ram_total_used_mib;
    p.ram_within_usable_cap             = o.ram_within_usable_cap;
    p.wddm_pinned_host_kv_mib           = o.wddm_pinned_host_kv_mib;
    p.wddm_pinned_transfer_ring_mib     = o.wddm_pinned_transfer_ring_mib;
    p.wddm_pinned_headroom_mib          = o.wddm_pinned_headroom_mib;
    p.wddm_pinned_total_mib             = o.wddm_pinned_total_mib;
    p.wddm_pinned_within_cap            = o.wddm_pinned_within_cap;
    p.nvme_spill_mib                    = o.nvme_spill_mib;
    p.zero_ssd                          = o.zero_ssd;
    p.feasible                          = o.feasible;
}

}  // namespace detail

inline double compute_ple_mib(PleQuantFormat fmt, const Qwen4_35BA3BGeometry& g = {}) noexcept {
    const uint64_t bpr = detail::ple_bytes_per_row(fmt);
    if (bpr == 0u || g.n_vocab <= 0 || g.n_layers <= 0) return 0.0;
    return (static_cast<double>(g.n_vocab) * static_cast<double>(g.n_layers) *
            static_cast<double>(bpr)) / kBytesPerMiB;
}

inline Kv1mBudgetPlan plan_qwen4_35b_1m_budget(
    int64_t ctx_tokens,
    KvQuantFormat kv_fmt,
    PleQuantFormat ple_fmt,
    DrafterMode drafter,
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_35BA3BGeometry& g = {}) noexcept {
    const double expert_size_mib =
        (g.n_embd > 0 && g.n_ff_expert > 0)
            ? ((3.0 * static_cast<double>(g.n_embd) * static_cast<double>(g.n_ff_expert) *
                (hw.routed_bpw / 8.0)) / kBytesPerMiB)
            : 0.0;
    const uint64_t total_experts_u64 =
        (g.n_layers > 0 && g.n_experts > 0)
            ? sota_common::saturating_mul_u64(static_cast<uint64_t>(g.n_layers), static_cast<uint64_t>(g.n_experts))
            : 0ULL;
    const uint32_t total_experts = static_cast<uint32_t>(
        std::min<uint64_t>(total_experts_u64, static_cast<uint64_t>(UINT32_MAX)));
    const double ple_mib = compute_ple_mib(ple_fmt, g);

    const detail::CoreBudgetSpec spec{
        ctx_tokens, kv_fmt, drafter, idx_mode, kv_policy,
        g.n_gdn_layers, g.n_qsa_layers, g.n_head, g.n_head_kv, g.head_dim,
        g.ssm_state_size, g.ssm_v_heads, g.idx_block, g.fp16_sink_tokens, g.fp16_local_win,
        hw.dense_and_workspace_vram_mib, ple_mib, total_experts, expert_size_mib
    };
    const detail::CoreBudgetOut o = detail::solve_core_budget(spec, hw);

    Kv1mBudgetPlan p{};
    detail::populate_common_plan(p, o, kv_fmt, drafter, idx_mode, hw);
    p.ple_fmt                       = ple_fmt;
    auto nonneg_val = [](double v) noexcept -> double {
        return (std::isfinite(v) && v > 0.0) ? v : 0.0;
    };
    p.vram_dense_workspace_mib      = nonneg_val(hw.dense_and_workspace_vram_mib);
    p.vram_fixed_total_mib          = o.vram_fixed_total_mib;
    p.vram_expert_budget_mib        = o.vram_item_budget_mib;
    p.total_routed_experts          = total_experts;
    p.expert_size_mib               = nonneg_val(expert_size_mib);
    p.vram_resident_experts         = o.vram_resident_items;
    p.host_ram_experts              = o.host_ram_items;
    p.nvme_spill_experts            = o.nvme_spill_items;
    p.ram_ple_mib                   = ple_mib;
    p.ram_host_experts_mib          = o.ram_host_items_mib;
    p.wddm_pinned_experts_mib       = o.wddm_pinned_items_mib;
    p.legacy_unseparated_pinned_mib = o.legacy_unseparated_pinned_mib;
    return p;
}

inline Dense27bBudgetPlan plan_qwen4_27b_dense_budget(
    int64_t ctx_tokens,
    KvQuantFormat kv_fmt,
    DrafterMode drafter = DrafterMode::None,
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_27BDenseGeometry& g = {}) noexcept {
    const uint32_t total_layers = static_cast<uint32_t>(
        std::clamp<int64_t>(g.n_layers, 1, static_cast<int64_t>(UINT32_MAX)));
    const double layer_size_mib =
        ((g.total_params_b * 1e9 * (g.weight_bpw / 8.0)) / kBytesPerMiB) / static_cast<double>(total_layers);

    const detail::CoreBudgetSpec spec{
        ctx_tokens, kv_fmt, drafter, idx_mode, kv_policy,
        g.n_gdn_layers, g.n_qsa_layers, g.n_head, g.n_head_kv, g.head_dim,
        g.ssm_state_size, g.ssm_v_heads, g.idx_block, g.fp16_sink_tokens, g.fp16_local_win,
        g.workspace_vram_mib, 0.0, total_layers, layer_size_mib
    };
    const detail::CoreBudgetOut o = detail::solve_core_budget(spec, hw);

    Dense27bBudgetPlan p{};
    detail::populate_common_plan(p, o, kv_fmt, drafter, idx_mode, hw);
    auto nonneg_val = [](double v) noexcept -> double {
        return (std::isfinite(v) && v > 0.0) ? v : 0.0;
    };
    p.vram_workspace_mib      = nonneg_val(g.workspace_vram_mib);
    p.vram_weights_mib        = o.vram_items_mib;
    p.total_layers            = total_layers;
    p.layer_size_mib          = nonneg_val(layer_size_mib);
    p.vram_resident_layers    = o.vram_resident_items;
    p.host_ram_layers         = o.host_ram_items;
    p.nvme_spill_layers       = o.nvme_spill_items;
    p.ram_host_weights_mib    = o.ram_host_items_mib;
    p.wddm_pinned_weights_mib = o.wddm_pinned_items_mib;
    return p;
}

inline Kv1mBudgetPlan plan_rx7800xt_256k_vram_fast(
    HostOsTarget os = HostOsTarget::Linux,
    KvQuantFormat kv_fmt = KvQuantFormat::OctaveK3V4,
    PleQuantFormat ple_fmt = PleQuantFormat::PleCp2,
    DrafterMode drafter = DrafterMode::DFlash2,
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    PhotonResidualMode photon_mode = PhotonResidualMode::ResidualOnly,
    const Qwen4_35BA3BGeometry& g = {}) noexcept {
    return plan_qwen4_35b_1m_budget(
        262144, kv_fmt, ple_fmt, drafter, idx_mode, KvPlacementPolicy::ForceVramResident,
        make_rx7800xt_profile(os, photon_mode), g);
}

inline Kv1mBudgetPlan plan_rx7800xt_512k_zero_ssd(
    HostOsTarget os = HostOsTarget::Linux,
    KvQuantFormat kv_fmt = KvQuantFormat::OctaveK3V4,
    PleQuantFormat ple_fmt = PleQuantFormat::PleCp2,
    DrafterMode drafter = DrafterMode::DFlash2,
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    PhotonResidualMode photon_mode = PhotonResidualMode::ResidualOnly,
    const Qwen4_35BA3BGeometry& g = {}) noexcept {
    return plan_qwen4_35b_1m_budget(
        524288, kv_fmt, ple_fmt, drafter, idx_mode, KvPlacementPolicy::AutoStreamOnOverflow,
        make_rx7800xt_profile(os, photon_mode), g);
}

inline Kv1mBudgetPlan plan_qwen4_35b_from_env(
    int64_t ctx_tokens,
    HostOsTarget os = HostOsTarget::Win11,
    KvQuantFormat kv_fmt = KvQuantFormat::OctaveK3V4,
    PleQuantFormat ple_fmt = PleQuantFormat::PleCp2,
    DrafterMode drafter = DrafterMode::DFlash2,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const char* photon_env_override = nullptr,
    const char* indexer_int8_env_override = nullptr,
    const char* indexer_fp32_scale_env_override = nullptr,
    bool photon_include_pure_buffers = false,
    const Qwen4_35BA3BGeometry& g = {}) noexcept {
    return plan_qwen4_35b_1m_budget(
        ctx_tokens, kv_fmt, ple_fmt, drafter,
        resolve_indexer_mode_from_env(indexer_int8_env_override, indexer_fp32_scale_env_override),
        kv_policy,
        make_rx7800xt_profile(os, resolve_photon_mode_from_env(photon_env_override, photon_include_pure_buffers)),
        g);
}

namespace detail {

template <size_t N>
inline std::vector<Kv1mBudgetPlan> enumerate_35b_matrix(
    const int64_t (&checkpoints)[N],
    IndexerStorageMode idx_mode,
    KvPlacementPolicy kv_policy,
    const BudgetHardwareProfile& hw,
    const Qwen4_35BA3BGeometry& g) {
    constexpr KvQuantFormat kKvFormats[3]   = {KvQuantFormat::Int8, KvQuantFormat::K8V4, KvQuantFormat::OctaveK3V4};
    constexpr PleQuantFormat kPleFormats[2] = {PleQuantFormat::PleQ4, PleQuantFormat::PleCp2};
    constexpr DrafterMode kDrafters[3]      = {DrafterMode::None, DrafterMode::Mtp, DrafterMode::DFlash2};

    std::vector<Kv1mBudgetPlan> plans;
    plans.reserve(N * 3 * 2 * 3);
    for (int64_t ctx : checkpoints) {
        for (KvQuantFormat kv : kKvFormats) {
            for (PleQuantFormat ple : kPleFormats) {
                for (DrafterMode dr : kDrafters) {
                    plans.push_back(plan_qwen4_35b_1m_budget(ctx, kv, ple, dr, idx_mode, kv_policy, hw, g));
                }
            }
        }
    }
    return plans;
}

}  // namespace detail

inline std::vector<Kv1mBudgetPlan> enumerate_qwen4_35b_1m_matrix(
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_35BA3BGeometry& g = {}) {
    return detail::enumerate_35b_matrix(kCtxCheckpoints, idx_mode, kv_policy, hw, g);
}

inline std::vector<Kv1mBudgetPlan> enumerate_qwen4_35b_4k_to_1m_matrix(
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_35BA3BGeometry& g = {}) {
    return detail::enumerate_35b_matrix(kCtxCheckpointsFull, idx_mode, kv_policy, hw, g);
}

inline std::vector<Dense27bBudgetPlan> enumerate_qwen4_27b_dense_matrix(
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_27BDenseGeometry& g = {}) {
    constexpr KvQuantFormat kKvFormats[3] = {KvQuantFormat::Int8, KvQuantFormat::K8V4, KvQuantFormat::OctaveK3V4};
    constexpr DrafterMode kDrafters[3]    = {DrafterMode::None, DrafterMode::Mtp, DrafterMode::DFlash2};

    std::vector<Dense27bBudgetPlan> plans;
    plans.reserve(8 * 3 * 3);
    for (int64_t ctx : kCtxCheckpointsFull) {
        for (KvQuantFormat kv : kKvFormats) {
            for (DrafterMode dr : kDrafters) {
                plans.push_back(plan_qwen4_27b_dense_budget(ctx, kv, dr, idx_mode, kv_policy, hw, g));
            }
        }
    }
    return plans;
}

}  // namespace kv1m
}  // namespace core
}  // namespace strata

#endif  // STRATA_CORE_KV_1M_BUDGET_PLANNER_HPP
