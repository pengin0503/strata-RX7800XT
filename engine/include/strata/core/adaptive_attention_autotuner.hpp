#pragma once
// engine/include/strata/core/adaptive_attention_autotuner.hpp
//
// Adaptive-Attention-AutoTuner: Model-Agnostic Universal Split-KV & Wave32/Warp32
// Tile Auto-Tuner with Analytical Occupancy/LDS Scorer and Bounded Online EMA Cache.
// Header-only C++20 in namespace strata::core.
//
// Invariants:
//   - Dynamic runtime env toggle STRATA_ADAPTIVE_ATTN_AUTOTUNE (default OFF; exact "1").
//   - STRATA_KV_FP8=0, STRATA_HC_Q8=0, 0-SSD PASS, <= 52 MiB MALL budget on RX 7800 XT.
//   - Unique AdaptiveAttnTune* / kAdaptiveAttnTune* public symbols.

#include "strata/core/sota_common_primitives.hpp"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kAdaptiveAttnTuneEnvToggle = "STRATA_ADAPTIVE_ATTN_AUTOTUNE";
inline constexpr const char* kAdaptiveAttnTuneEnvKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kAdaptiveAttnTuneEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kAdaptiveAttnTuneEnvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kAdaptiveAttnTuneEnvZeroSsdPass = "STRATA_ZERO_SSD_PASS";

inline constexpr std::uint32_t kAdaptiveAttnTuneWaveWidth = 32u;
inline constexpr std::uint32_t kAdaptiveAttnTuneRx7800XtLdsBytes = sota_common::kRx7800XtLdsBytes;
inline constexpr std::uint32_t kAdaptiveAttnTuneRtx3060SharedMemBytes = sota_common::kRtx3060SmemBytes;

inline constexpr std::uint32_t kAdaptiveAttnTuneMaxHeadDim = 1024u;
inline constexpr std::uint32_t kAdaptiveAttnTuneMaxSplitK = 64u;
inline constexpr std::uint32_t kAdaptiveAttnTuneMaxStages = 3u;
inline constexpr double kAdaptiveAttnTuneDefaultEmaAlpha = 0.30;
inline constexpr std::size_t kAdaptiveAttnTuneDefaultMaxCacheEntries = 256u;
inline constexpr std::size_t kAdaptiveAttnTuneMaxCacheEntries = 4096u;
inline constexpr std::size_t kAdaptiveAttnTuneMaxTilesPerShape = 16u;

namespace adaptive_attn_tune_detail {

inline bool env_matches_or_unset(const char* name, char expected) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == expected && v[1] == '\0');
}

inline constexpr std::uint32_t ceil_div_u32(std::uint32_t num, std::uint32_t den) noexcept {
    return (den == 0u || num == 0u) ? 0u : (1u + ((num - 1u) / den));
}

inline constexpr std::uint32_t align_up_u32(std::uint32_t val, std::uint32_t align) noexcept {
    if (align <= 1u) return val;
    const std::uint32_t rem = val % align;
    if (rem == 0u) return val;
    const std::uint32_t add = align - rem;
    return (val > std::numeric_limits<std::uint32_t>::max() - add)
               ? std::numeric_limits<std::uint32_t>::max()
               : (val + add);
}

inline constexpr std::uint32_t quantize_seq_bucket(std::uint32_t seq_len) noexcept {
    if (seq_len == 0u) return 0u;
    if (seq_len <= 128u) return align_up_u32(seq_len, 32u);
    if (seq_len <= 1024u) return align_up_u32(seq_len, 128u);
    std::uint32_t b = 1024u;
    while (b < seq_len && b < (1u << 30)) b <<= 1u;
    return b;
}

inline constexpr std::uint32_t quantize_batch_bucket(std::uint32_t batch) noexcept {
    if (batch <= 4u) return batch;
    std::uint32_t b = 4u;
    while (b < batch && b < (1u << 20)) b <<= 1u;
    return b;
}

inline constexpr std::uint32_t quantize_head_dim_bucket(std::uint32_t head_dim) noexcept {
    return align_up_u32(head_dim, 16u);
}

inline constexpr std::uint32_t compute_padded_head_dim(std::uint32_t head_dim) noexcept {
    const std::uint32_t aligned = align_up_u32(head_dim, 8u);
    return (((aligned * 2u) % 128u) == 0u) ? (aligned + 8u) : aligned;
}

inline constexpr std::uint64_t fnv1a_mix_u64(std::uint64_t h, std::uint64_t v) noexcept {
    return (h ^ v) * 1099511628211ULL;
}

}  // namespace adaptive_attn_tune_detail

inline bool adaptive_attn_autotune_enabled() noexcept {
    return env_flag_enabled(kAdaptiveAttnTuneEnvToggle);
}

inline bool adaptive_attn_tune_kv_fp8_policy_ok() noexcept {
    return adaptive_attn_tune_detail::env_matches_or_unset(kAdaptiveAttnTuneEnvKvFp8, '0');
}

inline bool adaptive_attn_tune_hc_q8_policy_ok() noexcept {
    return adaptive_attn_tune_detail::env_matches_or_unset(kAdaptiveAttnTuneEnvHcQ8, '0');
}

inline bool adaptive_attn_tune_zero_ssd_policy_ok() noexcept {
    return adaptive_attn_tune_detail::env_matches_or_unset(kAdaptiveAttnTuneEnvAllowSsdSpill, '0') &&
           adaptive_attn_tune_detail::env_matches_or_unset(kAdaptiveAttnTuneEnvZeroSsdPass, '1');
}

enum class AdaptiveAttnTuneArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    Custom = 2
};

enum class AdaptiveAttnTuneLayout : std::uint8_t {
    Invalid = 0,
    Mha = 1,
    Gqa = 2,
    Mqa = 3,
    SingleHead = 4
};

enum class AdaptiveAttnTuneKvDtype : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Fp32 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    Fp8E4M3 = 5,
    Fp8E5M2 = 6
};

enum class AdaptiveAttnTuneStatus : std::uint8_t {
    Ok = 0,
    DisabledFallback = 1,
    InvalidGeometry = 2,
    InvalidArch = 3,
    RejectedFp8Kv = 4,
    RejectedHcQ8 = 5,
    RejectedSsdSpill = 6,
    NoFeasibleTile = 7,
    InvalidMeasurement = 8
};

enum class AdaptiveAttnTuneSelectionSource : std::uint8_t {
    Analytical = 0,
    EmaFeedbackCache = 1,
    DisabledBaseline = 2
};

inline constexpr bool adaptive_attn_tune_is_fp8_dtype(AdaptiveAttnTuneKvDtype dtype) noexcept {
    return dtype == AdaptiveAttnTuneKvDtype::Fp8E4M3 || dtype == AdaptiveAttnTuneKvDtype::Fp8E5M2;
}

inline constexpr double adaptive_attn_tune_kv_bytes_per_elem(AdaptiveAttnTuneKvDtype dtype) noexcept {
    switch (dtype) {
        case AdaptiveAttnTuneKvDtype::Fp16:
        case AdaptiveAttnTuneKvDtype::Bf16: return 2.0;
        case AdaptiveAttnTuneKvDtype::Fp32: return 4.0;
        case AdaptiveAttnTuneKvDtype::Q8_0: return 1.0625;
        case AdaptiveAttnTuneKvDtype::Q4_0: return 0.5625;
        default:                            return 0.0;
    }
}

struct AdaptiveAttnTuneArchSpec {
    AdaptiveAttnTuneArch arch = AdaptiveAttnTuneArch::Rx7800XtGfx1101;
    const char* arch_name = "gfx1101";
    std::uint32_t compute_units = sota_common::kRx7800XtComputeUnits;
    std::uint32_t wave_width = kAdaptiveAttnTuneWaveWidth;
    std::uint32_t lds_bytes_per_block = sota_common::kRx7800XtLdsBytes;
    std::uint32_t lds_bytes_per_cu = sota_common::kRx7800XtLdsBytes;
    std::uint32_t max_waves_per_cu = 32u;
    std::uint32_t max_blocks_per_cu = 16u;
    std::uint64_t cache_budget_bytes = sota_common::kRx7800XtMallSafePinBytes;
    double mem_bandwidth_gbps = 624.0;
    double compute_tflops_fp16 = 37.3;
    double cache_bw_multiplier = 2.20;
    double split_k_reduce_overhead_us = 1.80;

    static constexpr AdaptiveAttnTuneArchSpec rx7800xt_gfx1101() noexcept {
        return AdaptiveAttnTuneArchSpec{};
    }

    static constexpr AdaptiveAttnTuneArchSpec rtx3060_sm86() noexcept {
        return {AdaptiveAttnTuneArch::Rtx3060Sm86, "sm_86", sota_common::kRtx3060SmCount,
                kAdaptiveAttnTuneWaveWidth, sota_common::kRtx3060SmemBytes, 102400u,
                48u, 16u, sota_common::kRtx3060L2Bytes, 360.0, 51.0, 1.75, 2.20};
    }

    static constexpr AdaptiveAttnTuneArchSpec from_arch(AdaptiveAttnTuneArch target) noexcept {
        return (target == AdaptiveAttnTuneArch::Rtx3060Sm86) ? rtx3060_sm86() : rx7800xt_gfx1101();
    }

    bool is_valid() const noexcept {
        return static_cast<std::uint8_t>(arch) <= static_cast<std::uint8_t>(AdaptiveAttnTuneArch::Custom) &&
               compute_units > 0u &&
               wave_width == kAdaptiveAttnTuneWaveWidth &&
               lds_bytes_per_block >= 16384u &&
               lds_bytes_per_cu >= lds_bytes_per_block &&
               max_waves_per_cu > 0u &&
               max_blocks_per_cu > 0u &&
               std::isnormal(mem_bandwidth_gbps) && mem_bandwidth_gbps > 0.0 && mem_bandwidth_gbps <= 1e9 &&
               std::isnormal(compute_tflops_fp16) && compute_tflops_fp16 > 0.0 && compute_tflops_fp16 <= 1e9 &&
               std::isfinite(cache_bw_multiplier) && cache_bw_multiplier >= 1.0 && cache_bw_multiplier <= 1e6 &&
               std::isfinite(split_k_reduce_overhead_us) && split_k_reduce_overhead_us >= 0.0;
    }
};

struct AdaptiveAttnTuneGeometry {
    std::uint32_t n_q_heads = 0u;
    std::uint32_t n_kv_heads = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t batch_size = 1u;
    std::uint32_t q_len = 1u;
    AdaptiveAttnTuneKvDtype kv_dtype = AdaptiveAttnTuneKvDtype::Fp16;
    bool allow_ssd_spill = false;
    bool enable_hc_q8 = false;

    constexpr AdaptiveAttnTuneLayout classify_layout() const noexcept {
        if (n_q_heads == 0u || n_kv_heads == 0u || n_q_heads < n_kv_heads || (n_q_heads % n_kv_heads) != 0u) {
            return AdaptiveAttnTuneLayout::Invalid;
        }
        if (n_q_heads == 1u) return AdaptiveAttnTuneLayout::SingleHead;
        if (n_q_heads == n_kv_heads) return AdaptiveAttnTuneLayout::Mha;
        return (n_kv_heads == 1u) ? AdaptiveAttnTuneLayout::Mqa : AdaptiveAttnTuneLayout::Gqa;
    }

    constexpr std::uint32_t gqa_group_size() const noexcept {
        return (n_kv_heads == 0u || n_q_heads < n_kv_heads || (n_q_heads % n_kv_heads) != 0u)
                   ? 0u
                   : (n_q_heads / n_kv_heads);
    }

    constexpr bool is_decode() const noexcept { return q_len == 1u; }
};

struct AdaptiveAttnTuneTileConfig {
    std::uint32_t tile_q = 0u;
    std::uint32_t tile_kv = 0u;
    std::uint32_t split_k = 1u;
    std::uint32_t num_stages = 1u;

    constexpr bool operator==(const AdaptiveAttnTuneTileConfig& other) const noexcept = default;
};

struct AdaptiveAttnTuneCandidateScore {
    AdaptiveAttnTuneTileConfig tile{};
    std::uint32_t padded_head_dim = 0u;
    std::uint32_t lds_bytes = 0u;
    std::uint32_t waves_per_block = 0u;
    std::uint32_t blocks_per_cu = 0u;
    std::uint32_t total_grid_ctas = 0u;
    double occupancy = 0.0;
    double cu_saturation = 0.0;
    double wave_tail_efficiency = 0.0;
    double mall_residency_ratio = 0.0;
    double estimated_latency_us = 0.0;
    double analytical_score = 0.0;
    bool feasible = false;
};

struct AdaptiveAttnTuneShapeKey {
    AdaptiveAttnTuneArch arch = AdaptiveAttnTuneArch::Rx7800XtGfx1101;
    AdaptiveAttnTuneLayout layout = AdaptiveAttnTuneLayout::Invalid;
    AdaptiveAttnTuneKvDtype kv_dtype = AdaptiveAttnTuneKvDtype::Fp16;
    std::uint32_t n_q_heads = 0u;
    std::uint32_t n_kv_heads = 0u;
    std::uint32_t head_dim_bucket = 0u;
    std::uint32_t seq_len_bucket = 0u;
    std::uint32_t batch_bucket = 0u;
    std::uint32_t q_len_bucket = 0u;

    constexpr bool operator==(const AdaptiveAttnTuneShapeKey& other) const noexcept = default;

    constexpr std::uint64_t hash64() const noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, static_cast<std::uint64_t>(arch));
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, static_cast<std::uint64_t>(layout));
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, static_cast<std::uint64_t>(kv_dtype));
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, n_q_heads);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, n_kv_heads);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, head_dim_bucket);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, seq_len_bucket);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, batch_bucket);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, q_len_bucket);
        return h;
    }

    static constexpr AdaptiveAttnTuneShapeKey from_geometry(
        const AdaptiveAttnTuneArchSpec& arch_spec,
        const AdaptiveAttnTuneGeometry& geom) noexcept {
        return {arch_spec.arch,
                geom.classify_layout(),
                geom.kv_dtype,
                geom.n_q_heads,
                geom.n_kv_heads,
                adaptive_attn_tune_detail::quantize_head_dim_bucket(geom.head_dim),
                adaptive_attn_tune_detail::quantize_seq_bucket(geom.seq_len),
                adaptive_attn_tune_detail::quantize_batch_bucket(geom.batch_size),
                adaptive_attn_tune_detail::quantize_seq_bucket(geom.q_len)};
    }
};

struct AdaptiveAttnTuneFeedbackRecord {
    AdaptiveAttnTuneTileConfig tile{};
    double ema_latency_us = 0.0;
    double min_latency_us = 0.0;
    double max_latency_us = 0.0;
    std::uint64_t sample_count = 0u;
    std::uint64_t last_update_tick = 0u;
};

struct AdaptiveAttnTuneCacheOptions {
    std::size_t max_shape_entries = kAdaptiveAttnTuneDefaultMaxCacheEntries;
    std::size_t max_tiles_per_shape = kAdaptiveAttnTuneMaxTilesPerShape;
    double ema_alpha = kAdaptiveAttnTuneDefaultEmaAlpha;
    std::uint64_t min_samples_to_override = 1u;
};

struct AdaptiveAttnTuneCacheStats {
    std::size_t shape_entries = 0u;
    std::size_t total_tile_records = 0u;
    std::uint64_t total_updates = 0u;
    std::uint64_t rejected_updates = 0u;
    std::uint64_t evictions = 0u;
    std::uint64_t cache_hits = 0u;
    std::uint64_t cache_misses = 0u;
};

struct AdaptiveAttnTunePlan {
    AdaptiveAttnTuneStatus status = AdaptiveAttnTuneStatus::Ok;
    AdaptiveAttnTuneSelectionSource source = AdaptiveAttnTuneSelectionSource::Analytical;
    AdaptiveAttnTuneLayout layout = AdaptiveAttnTuneLayout::Invalid;
    AdaptiveAttnTuneShapeKey shape_key{};
    AdaptiveAttnTuneTileConfig chosen_tile{};
    AdaptiveAttnTuneCandidateScore chosen_score{};
    double effective_latency_us = 0.0;
    std::uint64_t feedback_samples = 0u;
    std::uint32_t evaluated_candidates = 0u;
    std::uint32_t feasible_candidates = 0u;
    bool env_enabled = false;
    bool used_autotuner = false;
    bool zero_ssd_pass = true;
    bool kv_fp8_disabled = true;
    bool hc_q8_disabled = true;
};

class AdaptiveAttnTuneAutoTuner {
public:
    explicit AdaptiveAttnTuneAutoTuner(
        AdaptiveAttnTuneCacheOptions options = AdaptiveAttnTuneCacheOptions{}) noexcept
        : options_(sanitize_options(options)) {}

    const AdaptiveAttnTuneCacheOptions& options() const noexcept { return options_; }

    AdaptiveAttnTuneStatus validate_request(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) const noexcept {
        if (!adaptive_attn_tune_kv_fp8_policy_ok() || adaptive_attn_tune_is_fp8_dtype(geom.kv_dtype)) {
            return AdaptiveAttnTuneStatus::RejectedFp8Kv;
        }
        if (!adaptive_attn_tune_hc_q8_policy_ok() || geom.enable_hc_q8) {
            return AdaptiveAttnTuneStatus::RejectedHcQ8;
        }
        if (!adaptive_attn_tune_zero_ssd_policy_ok() || geom.allow_ssd_spill) {
            return AdaptiveAttnTuneStatus::RejectedSsdSpill;
        }
        if (!arch.is_valid()) return AdaptiveAttnTuneStatus::InvalidArch;
        if (geom.classify_layout() == AdaptiveAttnTuneLayout::Invalid ||
            geom.head_dim == 0u || geom.head_dim > kAdaptiveAttnTuneMaxHeadDim ||
            geom.seq_len == 0u || geom.batch_size == 0u || geom.q_len == 0u ||
            adaptive_attn_tune_kv_bytes_per_elem(geom.kv_dtype) <= 0.0) {
            return AdaptiveAttnTuneStatus::InvalidGeometry;
        }
        return AdaptiveAttnTuneStatus::Ok;
    }

    AdaptiveAttnTuneCandidateScore score_candidate(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom,
        const AdaptiveAttnTuneTileConfig& tile) const noexcept {
        if (validate_request(arch, geom) != AdaptiveAttnTuneStatus::Ok) {
            AdaptiveAttnTuneCandidateScore out{};
            out.tile = tile;
            return out;
        }
        return score_candidate_unchecked(arch, geom, tile);
    }

    std::vector<AdaptiveAttnTuneCandidateScore> evaluate_candidates(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) const {
        std::vector<AdaptiveAttnTuneCandidateScore> results;
        if (validate_request(arch, geom) != AdaptiveAttnTuneStatus::Ok) return results;
        results.reserve(128u);
        for_each_feasible_candidate(arch, geom, [&](const AdaptiveAttnTuneCandidateScore& scored) {
            results.push_back(scored);
        });
        std::sort(results.begin(), results.end(), candidate_better);
        return results;
    }

    AdaptiveAttnTunePlan select_tile(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) {
        AdaptiveAttnTunePlan plan = init_plan(geom, adaptive_attn_autotune_enabled());
        const AdaptiveAttnTuneStatus vstatus = validate_request(arch, geom);
        if (vstatus != AdaptiveAttnTuneStatus::Ok) {
            plan.status = vstatus;
            return plan;
        }

        plan.layout = geom.classify_layout();
        plan.shape_key = AdaptiveAttnTuneShapeKey::from_geometry(arch, geom);

        // Zero-allocation single-pass best-candidate scan (avoids vector alloc + full std::sort).
        bool has_best = false;
        AdaptiveAttnTuneCandidateScore best_analytical{};
        std::uint32_t feasible_count = 0u;
        for_each_feasible_candidate(arch, geom, [&](const AdaptiveAttnTuneCandidateScore& scored) {
            ++feasible_count;
            if (!has_best || candidate_better(scored, best_analytical)) {
                best_analytical = scored;
                has_best = true;
            }
        });

        plan.evaluated_candidates = feasible_count;
        plan.feasible_candidates = feasible_count;
        if (!has_best) {
            plan.status = AdaptiveAttnTuneStatus::NoFeasibleTile;
            return plan;
        }

        plan.status = AdaptiveAttnTuneStatus::Ok;
        plan.source = AdaptiveAttnTuneSelectionSource::Analytical;
        plan.chosen_score = best_analytical;
        plan.chosen_tile = best_analytical.tile;
        plan.effective_latency_us = best_analytical.estimated_latency_us;
        plan.used_autotuner = true;

        ShapeCacheEntry* entry = find_entry_mutable(plan.shape_key);
        if (entry == nullptr || entry->records.empty()) {
            ++stats_.cache_misses;
            return plan;
        }

        entry->last_access_tick = ++tick_;
        const AdaptiveAttnTuneFeedbackRecord* best_rec = nullptr;
        AdaptiveAttnTuneCandidateScore best_score{};
        for (const auto& rec : entry->records) {
            if (rec.sample_count < options_.min_samples_to_override ||
                !std::isfinite(rec.ema_latency_us) || rec.ema_latency_us <= 0.0) {
                continue;
            }
            const AdaptiveAttnTuneCandidateScore recheck = score_candidate_unchecked(arch, geom, rec.tile);
            if (!recheck.feasible) continue;
            if (best_rec == nullptr || rec.ema_latency_us < best_rec->ema_latency_us) {
                best_rec = &rec;
                best_score = recheck;
            }
        }

        if (best_rec != nullptr) {
            ++stats_.cache_hits;
            plan.source = AdaptiveAttnTuneSelectionSource::EmaFeedbackCache;
            plan.chosen_tile = best_rec->tile;
            plan.chosen_score = best_score;
            plan.effective_latency_us = best_rec->ema_latency_us;
            plan.feedback_samples = best_rec->sample_count;
        } else {
            ++stats_.cache_misses;
        }
        return plan;
    }

    AdaptiveAttnTunePlan select_tile_if_enabled(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) {
        if (adaptive_attn_autotune_enabled()) return select_tile(arch, geom);

        AdaptiveAttnTunePlan plan = init_plan(geom, false);
        const AdaptiveAttnTuneStatus vstatus = validate_request(arch, geom);
        if (vstatus != AdaptiveAttnTuneStatus::Ok) {
            plan.status = vstatus;
            return plan;
        }

        plan.status = AdaptiveAttnTuneStatus::DisabledFallback;
        plan.source = AdaptiveAttnTuneSelectionSource::DisabledBaseline;
        plan.layout = geom.classify_layout();
        plan.shape_key = AdaptiveAttnTuneShapeKey::from_geometry(arch, geom);

        const std::uint32_t base_tq = geom.is_decode() ? 1u : 16u;
        for (const std::uint32_t tkv : std::array<std::uint32_t, 3>{64u, 32u, 16u}) {
            const AdaptiveAttnTuneTileConfig base_cfg{base_tq, tkv, 1u, 1u};
            const AdaptiveAttnTuneCandidateScore scored = score_candidate_unchecked(arch, geom, base_cfg);
            if (scored.feasible) {
                plan.chosen_tile = base_cfg;
                plan.chosen_score = scored;
                plan.effective_latency_us = scored.estimated_latency_us;
                plan.evaluated_candidates = 1u;
                plan.feasible_candidates = 1u;
                return plan;
            }
        }
        plan.status = AdaptiveAttnTuneStatus::NoFeasibleTile;
        return plan;
    }

    AdaptiveAttnTuneStatus record_latency(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom,
        const AdaptiveAttnTuneTileConfig& tile,
        double measured_latency_us) {
        if (!std::isnormal(measured_latency_us) || measured_latency_us <= 0.0) {
            ++stats_.rejected_updates;
            return AdaptiveAttnTuneStatus::InvalidMeasurement;
        }
        const AdaptiveAttnTuneStatus vstatus = validate_request(arch, geom);
        if (vstatus != AdaptiveAttnTuneStatus::Ok) {
            ++stats_.rejected_updates;
            return vstatus;
        }
        if (!score_candidate_unchecked(arch, geom, tile).feasible) {
            ++stats_.rejected_updates;
            return AdaptiveAttnTuneStatus::NoFeasibleTile;
        }

        ShapeCacheEntry* entry = find_or_insert_entry(AdaptiveAttnTuneShapeKey::from_geometry(arch, geom));
        entry->last_access_tick = ++tick_;

        for (auto& rec : entry->records) {
            if (rec.tile == tile) {
                const double next_ema =
                    options_.ema_alpha * measured_latency_us + (1.0 - options_.ema_alpha) * rec.ema_latency_us;
                if (!std::isnormal(next_ema) || next_ema <= 0.0) {
                    ++stats_.rejected_updates;
                    return AdaptiveAttnTuneStatus::InvalidMeasurement;
                }
                rec.ema_latency_us = next_ema;
                rec.min_latency_us = std::min(rec.min_latency_us, measured_latency_us);
                rec.max_latency_us = std::max(rec.max_latency_us, measured_latency_us);
                ++rec.sample_count;
                rec.last_update_tick = tick_;
                ++stats_.total_updates;
                return AdaptiveAttnTuneStatus::Ok;
            }
        }

        if (entry->records.size() >= options_.max_tiles_per_shape) {
            auto worst_it = std::max_element(
                entry->records.begin(), entry->records.end(),
                [](const AdaptiveAttnTuneFeedbackRecord& a, const AdaptiveAttnTuneFeedbackRecord& b) noexcept {
                    return a.ema_latency_us < b.ema_latency_us;
                });
            if (worst_it != entry->records.end()) entry->records.erase(worst_it);
        }

        entry->records.push_back({tile, measured_latency_us, measured_latency_us, measured_latency_us, 1u, tick_});
        ++stats_.total_updates;
        return AdaptiveAttnTuneStatus::Ok;
    }

    bool lookup_best_feedback(
        const AdaptiveAttnTuneShapeKey& key,
        AdaptiveAttnTuneFeedbackRecord& out) const noexcept {
        for (const auto& entry : cache_) {
            if (entry.key == key) {
                const AdaptiveAttnTuneFeedbackRecord* best = nullptr;
                for (const auto& rec : entry.records) {
                    if (best == nullptr || rec.ema_latency_us < best->ema_latency_us) best = &rec;
                }
                if (best != nullptr) {
                    out = *best;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    AdaptiveAttnTuneCacheStats cache_stats() const noexcept {
        AdaptiveAttnTuneCacheStats s = stats_;
        s.shape_entries = cache_.size();
        for (const auto& entry : cache_) s.total_tile_records += entry.records.size();
        return s;
    }

    void clear_cache() noexcept {
        cache_.clear();
        stats_ = AdaptiveAttnTuneCacheStats{};
        tick_ = 0u;
    }

private:
    struct ShapeCacheEntry {
        AdaptiveAttnTuneShapeKey key{};
        std::vector<AdaptiveAttnTuneFeedbackRecord> records;
        std::uint64_t last_access_tick = 0u;
    };

    static AdaptiveAttnTunePlan init_plan(const AdaptiveAttnTuneGeometry& geom, bool env_on) noexcept {
        AdaptiveAttnTunePlan plan{};
        plan.env_enabled = env_on;
        plan.kv_fp8_disabled = adaptive_attn_tune_kv_fp8_policy_ok() && !adaptive_attn_tune_is_fp8_dtype(geom.kv_dtype);
        plan.hc_q8_disabled = adaptive_attn_tune_hc_q8_policy_ok() && !geom.enable_hc_q8;
        plan.zero_ssd_pass = adaptive_attn_tune_zero_ssd_policy_ok() && !geom.allow_ssd_spill;
        return plan;
    }

    static bool candidate_better(const AdaptiveAttnTuneCandidateScore& a,
                                 const AdaptiveAttnTuneCandidateScore& b) noexcept {
        if (a.estimated_latency_us != b.estimated_latency_us) return a.estimated_latency_us < b.estimated_latency_us;
        if (a.lds_bytes != b.lds_bytes) return a.lds_bytes < b.lds_bytes;
        if (a.tile.split_k != b.tile.split_k) return a.tile.split_k < b.tile.split_k;
        if (a.tile.tile_kv != b.tile.tile_kv) return a.tile.tile_kv < b.tile.tile_kv;
        if (a.tile.tile_q != b.tile.tile_q) return a.tile.tile_q < b.tile.tile_q;
        return a.tile.num_stages < b.tile.num_stages;
    }

    AdaptiveAttnTuneCandidateScore score_candidate_unchecked(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom,
        const AdaptiveAttnTuneTileConfig& tile) const noexcept {
        AdaptiveAttnTuneCandidateScore out{};
        out.tile = tile;

        if (tile.tile_q == 0u || tile.tile_kv == 0u ||
            tile.split_k == 0u || tile.split_k > kAdaptiveAttnTuneMaxSplitK ||
            tile.num_stages == 0u || tile.num_stages > kAdaptiveAttnTuneMaxStages) {
            return out;
        }
        if (tile.split_k > 1u &&
            static_cast<std::uint64_t>(geom.seq_len) <
                static_cast<std::uint64_t>(tile.split_k) * static_cast<std::uint64_t>(tile.tile_kv)) {
            return out;
        }

        const std::uint32_t padded_hd = adaptive_attn_tune_detail::compute_padded_head_dim(geom.head_dim);
        out.padded_head_dim = padded_hd;

        const std::uint32_t waves_q = std::max<std::uint32_t>(1u, adaptive_attn_tune_detail::ceil_div_u32(tile.tile_q, 16u));
        const std::uint32_t waves_kv = std::max<std::uint32_t>(1u, std::min<std::uint32_t>(4u, tile.tile_kv / 32u));
        const std::uint32_t waves_per_block = std::min<std::uint32_t>(8u, std::max<std::uint32_t>(1u, waves_q * waves_kv));
        out.waves_per_block = waves_per_block;

        const std::uint32_t kv_stage_buffers =
            (tile.num_stages == 1u && geom.head_dim > 256u) ? 1u : (2u * tile.num_stages);
        const std::uint64_t q_lds_bytes64 =
            (geom.is_decode() && tile.tile_q <= 16u)
                ? 0ULL
                : (static_cast<std::uint64_t>(tile.tile_q) * static_cast<std::uint64_t>(padded_hd) * 2ULL);
        const std::uint64_t kv_lds_bytes64 =
            static_cast<std::uint64_t>(kv_stage_buffers) *
            static_cast<std::uint64_t>(tile.tile_kv) * static_cast<std::uint64_t>(padded_hd) * 2ULL;
        const std::uint64_t softmax_scratch_bytes64 =
            (static_cast<std::uint64_t>(tile.tile_q) * 2ULL +
             static_cast<std::uint64_t>(waves_per_block) * kAdaptiveAttnTuneWaveWidth) * sizeof(float);

        const std::uint64_t raw_lds64 = q_lds_bytes64 + kv_lds_bytes64 + softmax_scratch_bytes64;
        const std::uint64_t rem256 = raw_lds64 % 256ULL;
        const std::uint64_t total_lds64 = (rem256 == 0ULL) ? raw_lds64 : (raw_lds64 + (256ULL - rem256));
        if (total_lds64 == 0ULL || total_lds64 > static_cast<std::uint64_t>(arch.lds_bytes_per_block)) {
            out.lds_bytes = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(total_lds64, std::numeric_limits<std::uint32_t>::max()));
            return out;
        }
        out.lds_bytes = static_cast<std::uint32_t>(total_lds64);

        const std::uint32_t lds_limited = arch.lds_bytes_per_cu / out.lds_bytes;
        const std::uint32_t wave_limited = arch.max_waves_per_cu / waves_per_block;
        const std::uint64_t tile_area64 =
            static_cast<std::uint64_t>(tile.tile_q) * static_cast<std::uint64_t>(tile.tile_kv);
        const std::uint64_t regs_per_lane64 =
            32ULL + static_cast<std::uint64_t>(padded_hd / 4u) +
            (tile_area64 / (static_cast<std::uint64_t>(waves_per_block) * 32ULL + 1ULL));
        const std::uint32_t reg_file_waves =
            (regs_per_lane64 > 0ULL && regs_per_lane64 <= 2048ULL)
                ? std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(2048ULL / regs_per_lane64))
                : 1u;
        const std::uint32_t reg_limited = std::max<std::uint32_t>(1u, reg_file_waves / waves_per_block);

        const std::uint32_t blocks_per_cu = std::min<std::uint32_t>(
            arch.max_blocks_per_cu,
            std::min<std::uint32_t>(lds_limited, std::min<std::uint32_t>(wave_limited, reg_limited)));
        if (blocks_per_cu == 0u) return out;
        out.blocks_per_cu = blocks_per_cu;

        const double occupancy = std::min(
            1.0, (static_cast<double>(blocks_per_cu) * static_cast<double>(waves_per_block)) /
                     static_cast<double>(arch.max_waves_per_cu));
        out.occupancy = occupancy;

        const std::uint64_t effective_q_rows =
            static_cast<std::uint64_t>(geom.q_len) * static_cast<std::uint64_t>(geom.gqa_group_size());
        const std::uint64_t q_tiles = 1ULL + ((effective_q_rows - 1ULL) / static_cast<std::uint64_t>(tile.tile_q));
        std::uint64_t raw_ctas = sota_common::saturating_mul_u64(geom.batch_size, geom.n_kv_heads);
        raw_ctas = sota_common::saturating_mul_u64(raw_ctas, q_tiles);
        raw_ctas = sota_common::saturating_mul_u64(raw_ctas, tile.split_k);
        const std::uint32_t total_ctas = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(raw_ctas, std::numeric_limits<std::uint32_t>::max()));
        out.total_grid_ctas = total_ctas;

        const double cu_sat = std::min(1.0, static_cast<double>(total_ctas) / static_cast<double>(arch.compute_units));
        out.cu_saturation = cu_sat;

        const std::uint64_t total_cu_slots64 = std::max<std::uint64_t>(
            1ULL, static_cast<std::uint64_t>(arch.compute_units) * static_cast<std::uint64_t>(blocks_per_cu));
        const std::uint64_t cta_waves64 =
            (total_ctas == 0u) ? 1ULL : (1ULL + ((static_cast<std::uint64_t>(total_ctas) - 1ULL) / total_cu_slots64));
        out.wave_tail_efficiency = std::clamp(
            static_cast<double>(total_ctas) / (static_cast<double>(cta_waves64) * static_cast<double>(total_cu_slots64)),
            0.05, 1.0);

        const double kv_working_set_bytes =
            static_cast<double>(geom.batch_size) * static_cast<double>(geom.n_kv_heads) * 2.0 *
            static_cast<double>(geom.seq_len) * static_cast<double>(geom.head_dim) *
            adaptive_attn_tune_kv_bytes_per_elem(geom.kv_dtype);
        const double mall_ratio =
            (kv_working_set_bytes > 0.0)
                ? std::min(1.0, static_cast<double>(arch.cache_budget_bytes) / kv_working_set_bytes)
                : 1.0;
        out.mall_residency_ratio = mall_ratio;

        const double stage_hiding = 1.0 + 0.14 * static_cast<double>(tile.num_stages - 1u);
        const double kv_coalesce_eff = (tile.tile_kv >= 64u) ? 1.0 : ((tile.tile_kv >= 32u) ? 0.92 : 0.78);
        const double eff_bw_gbps = arch.mem_bandwidth_gbps *
                                   (1.0 + (arch.cache_bw_multiplier - 1.0) * mall_ratio) *
                                   std::max(0.08, cu_sat) * (0.42 + 0.58 * occupancy) *
                                   kv_coalesce_eff * stage_hiding;
        if (!std::isfinite(eff_bw_gbps) || eff_bw_gbps <= 0.0 || !std::isfinite(eff_bw_gbps * 1e9)) return out;
        const double mem_time_us = (kv_working_set_bytes * static_cast<double>(q_tiles) / (eff_bw_gbps * 1e9)) * 1e6;

        const double total_flops = 4.0 * static_cast<double>(geom.batch_size) * static_cast<double>(geom.n_q_heads) *
                                   static_cast<double>(geom.q_len) * static_cast<double>(geom.seq_len) *
                                   static_cast<double>(geom.head_dim);
        const double q_fill_ratio =
            std::min(1.0, static_cast<double>(effective_q_rows) / static_cast<double>(tile.tile_q));
        const double tile_mma_eff =
            (0.45 + 0.55 * std::min(1.0, static_cast<double>(tile_area64) / 2048.0)) * (0.65 + 0.35 * q_fill_ratio);
        const double eff_tflops = arch.compute_tflops_fp16 * std::max(0.08, cu_sat) *
                                  (0.45 + 0.55 * occupancy) * tile_mma_eff;
        if (!std::isfinite(eff_tflops) || eff_tflops <= 0.0 || !std::isfinite(eff_tflops * 1e12)) return out;
        const double compute_time_us = (total_flops / (eff_tflops * 1e12)) * 1e6;

        const double kernel_time_us =
            std::max(mem_time_us, compute_time_us) / (0.65 + 0.35 * out.wave_tail_efficiency);
        double split_overhead_us = 0.0;
        if (tile.split_k > 1u) {
            const double partial_bytes =
                static_cast<double>(geom.batch_size) * static_cast<double>(geom.n_q_heads) *
                static_cast<double>(geom.q_len) * static_cast<double>(geom.head_dim + 2u) *
                static_cast<double>(tile.split_k) * 4.0;
            split_overhead_us = arch.split_k_reduce_overhead_us * std::log2(static_cast<double>(tile.split_k)) +
                                (partial_bytes / (arch.mem_bandwidth_gbps * 1e9)) * 1e6;
        }

        const double total_est_us = std::max(0.1, kernel_time_us + split_overhead_us);
        if (!std::isfinite(total_est_us) || total_est_us <= 0.0) return out;

        out.estimated_latency_us = total_est_us;
        out.analytical_score = 1000.0 / (1.0 + total_est_us);
        out.feasible = true;
        return out;
    }

    template <typename Fn>
    void for_each_feasible_candidate(const AdaptiveAttnTuneArchSpec& arch,
                                     const AdaptiveAttnTuneGeometry& geom,
                                     Fn&& fn) const {
        static constexpr std::array<std::uint32_t, 6> kTileQCandidates = {1u, 8u, 16u, 32u, 64u, 128u};
        static constexpr std::array<std::uint32_t, 5> kTileKvCandidates = {16u, 32u, 64u, 128u, 256u};
        static constexpr std::array<std::uint32_t, 7> kSplitKCandidates = {1u, 2u, 4u, 8u, 16u, 32u, 64u};
        static constexpr std::array<std::uint32_t, 3> kStageCandidates = {1u, 2u, 3u};

        const std::uint64_t effective_q_rows =
            static_cast<std::uint64_t>(geom.q_len) * static_cast<std::uint64_t>(geom.gqa_group_size());
        for (const std::uint32_t tq : kTileQCandidates) {
            if (tq > 16u && effective_q_rows < (static_cast<std::uint64_t>(tq) + 1ULL) / 2ULL) continue;
            if (!geom.is_decode() && tq < 16u && effective_q_rows >= 16u) continue;
            for (const std::uint32_t tkv : kTileKvCandidates) {
                for (const std::uint32_t sk : kSplitKCandidates) {
                    if (sk > 1u && geom.seq_len < sk * tkv) continue;
                    for (const std::uint32_t st : kStageCandidates) {
                        const AdaptiveAttnTuneCandidateScore scored =
                            score_candidate_unchecked(arch, geom, {tq, tkv, sk, st});
                        if (scored.feasible) fn(scored);
                    }
                }
            }
        }
    }

    static AdaptiveAttnTuneCacheOptions sanitize_options(AdaptiveAttnTuneCacheOptions opt) noexcept {
        opt.max_shape_entries = std::clamp<std::size_t>(opt.max_shape_entries, 1u, kAdaptiveAttnTuneMaxCacheEntries);
        opt.max_tiles_per_shape = std::clamp<std::size_t>(opt.max_tiles_per_shape, 1u, kAdaptiveAttnTuneMaxTilesPerShape);
        if (!std::isfinite(opt.ema_alpha) || opt.ema_alpha <= 0.0 || opt.ema_alpha > 1.0) {
            opt.ema_alpha = kAdaptiveAttnTuneDefaultEmaAlpha;
        }
        if (opt.min_samples_to_override == 0u) opt.min_samples_to_override = 1u;
        return opt;
    }

    ShapeCacheEntry* find_entry_mutable(const AdaptiveAttnTuneShapeKey& key) noexcept {
        for (auto& entry : cache_) {
            if (entry.key == key) return &entry;
        }
        return nullptr;
    }

    ShapeCacheEntry* find_or_insert_entry(const AdaptiveAttnTuneShapeKey& key) {
        if (ShapeCacheEntry* existing = find_entry_mutable(key); existing != nullptr) return existing;
        if (cache_.size() >= options_.max_shape_entries) {
            auto lru_it = std::min_element(
                cache_.begin(), cache_.end(),
                [](const ShapeCacheEntry& a, const ShapeCacheEntry& b) noexcept {
                    return a.last_access_tick < b.last_access_tick;
                });
            if (lru_it != cache_.end()) {
                cache_.erase(lru_it);
                ++stats_.evictions;
            }
        }
        cache_.push_back({key, {}, tick_});
        return &cache_.back();
    }

    AdaptiveAttnTuneCacheOptions options_{};
    std::vector<ShapeCacheEntry> cache_;
    AdaptiveAttnTuneCacheStats stats_{};
    std::uint64_t tick_ = 0u;
};


// Wave s11p76: RDNA3 (gfx1101) FlashAttention WMMA vs scalar preference heuristic.
[[nodiscard]] constexpr bool adaptive_attn_tune_rdna3_fa_prefer_wmma(
    std::uint32_t head_dim_k,
    std::uint32_t head_dim_v,
    std::uint32_t batch_size,
    bool is_gqa,
    bool has_logit_softcap = false) noexcept {
    return ::strata::gfx1101::ext_wave5::rdna3_fa_prefer_wmma(
        static_cast<int>(head_dim_k),
        static_cast<int>(head_dim_v),
        static_cast<int>(batch_size),
        is_gqa,
        has_logit_softcap);
}

[[nodiscard]] constexpr bool adaptive_attn_tune_rdna3_fa_prefer_wmma(
    const AdaptiveAttnTuneGeometry& geom,
    bool has_logit_softcap = false) noexcept {
    const bool is_gqa = (geom.n_kv_heads > 0u) && (geom.n_q_heads > geom.n_kv_heads);
    return adaptive_attn_tune_rdna3_fa_prefer_wmma(
        geom.head_dim, geom.head_dim, geom.batch_size, is_gqa, has_logit_softcap);
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
