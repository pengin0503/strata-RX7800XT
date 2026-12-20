#pragma once
// engine/include/strata/core/qwen4_27b_dense_planner.hpp
//
// Wave L Package L2:
// Day-0 Readiness Planner for Qwen4-27B Dense (releasing Dec 7-8, 2026)
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB, 624 GB/s GDDR6,
//         PCIe 4.0 x16 ~24 GB/s, no OC) + AMD Ryzen 7 9700X (Windows 11)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::core {

#ifndef STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED
#define STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED

constexpr double kFixedBaselineKldGoldCap = 0.001;
constexpr double kFixedBaselineKldSilverCap = 0.005;

enum class FixedBaselineKldTier : std::uint8_t {
    GoldAutoAccept = 0,
    SilverAcceptable = 1,
    Reject = 2,
};

inline const char* fixed_baseline_kld_tier_name(FixedBaselineKldTier tier) noexcept {
    switch (tier) {
        case FixedBaselineKldTier::GoldAutoAccept:
            return "GoldAutoAccept";
        case FixedBaselineKldTier::SilverAcceptable:
            return "SilverAcceptable";
        case FixedBaselineKldTier::Reject:
            return "Reject";
    }
    return "Reject";
}

inline FixedBaselineKldTier classify_fixed_baseline_kld(double delta_kld) noexcept {
    if (!std::isfinite(delta_kld)) {
        return FixedBaselineKldTier::Reject;
    }
    const double clamped = (delta_kld < 0.0) ? 0.0 : delta_kld;
    if (clamped <= kFixedBaselineKldGoldCap) {
        return FixedBaselineKldTier::GoldAutoAccept;
    }
    if (clamped <= kFixedBaselineKldSilverCap) {
        return FixedBaselineKldTier::SilverAcceptable;
    }
    return FixedBaselineKldTier::Reject;
}

#endif  // STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED

constexpr double kQwen427BDenseSafeHipCapMiB = 14848.0;
constexpr double kQwen427BDenseGddr6PeakGBps = 624.0;
constexpr double kQwen427BDenseGddr6EffGBps = 486.72;
constexpr double kQwen427BDensePcie4x16PeakGBps = 24.0;
constexpr double kQwen427BDensePcie4x16EffGBps = 21.6;

constexpr double kDenseQ4KBpw = 4.85;
constexpr double kDenseQ6KBpw = 6.56;
constexpr double kDenseQ80Bpw = 8.50;
constexpr double kDenseIq3MBpw = 3.70;
constexpr double kDenseIq3SBpw = 3.50;

enum class DenseQuantFormat : std::uint8_t {
    Q4_K = 0,
    Q6_K = 1,
    Q8_0 = 2,
    IQ3_M = 3,
    IQ3_S = 4,
    IQ2_Forbidden = 5,
};

inline const char* dense_quant_format_name(DenseQuantFormat fmt) noexcept {
    switch (fmt) {
        case DenseQuantFormat::Q4_K:
            return "Q4_K(4.85bpw)";
        case DenseQuantFormat::Q6_K:
            return "Q6_K(6.56bpw)";
        case DenseQuantFormat::Q8_0:
            return "Q8_0(8.50bpw)";
        case DenseQuantFormat::IQ3_M:
            return "IQ3_M(3.70bpw)";
        case DenseQuantFormat::IQ3_S:
            return "IQ3_S(3.50bpw)";
        case DenseQuantFormat::IQ2_Forbidden:
            return "IQ2_FORBIDDEN";
    }
    return "UNKNOWN";
}

constexpr double dense_quant_format_bpw(DenseQuantFormat fmt) noexcept {
    switch (fmt) {
        case DenseQuantFormat::Q4_K:
            return kDenseQ4KBpw;
        case DenseQuantFormat::Q6_K:
            return kDenseQ6KBpw;
        case DenseQuantFormat::Q8_0:
            return kDenseQ80Bpw;
        case DenseQuantFormat::IQ3_M:
            return kDenseIq3MBpw;
        case DenseQuantFormat::IQ3_S:
            return kDenseIq3SBpw;
        case DenseQuantFormat::IQ2_Forbidden:
            return 2.50;
    }
    return kDenseQ4KBpw;
}

constexpr bool is_dense_quant_format_allowed(DenseQuantFormat fmt) noexcept {
    return fmt != DenseQuantFormat::IQ2_Forbidden;
}

constexpr double estimate_dense_middle_ffn_delta_kld(DenseQuantFormat fmt) noexcept {
    switch (fmt) {
        case DenseQuantFormat::Q4_K:
        case DenseQuantFormat::Q6_K:
        case DenseQuantFormat::Q8_0:
            return 0.0;
        case DenseQuantFormat::IQ3_M:
            return 0.00078;
        case DenseQuantFormat::IQ3_S:
            return 0.00280;
        case DenseQuantFormat::IQ2_Forbidden:
        default:
            return 0.030;
    }
}

inline std::uint32_t compute_max_vram_context_tokens(double headroom_mib,
                                                     double kv_mib_per_1k_tokens) noexcept {
    if (!std::isfinite(headroom_mib) || headroom_mib <= 0.0 ||
        !std::isfinite(kv_mib_per_1k_tokens) || kv_mib_per_1k_tokens <= 0.0) {
        return 0u;
    }
    const double raw = std::floor((headroom_mib / kv_mib_per_1k_tokens) * 1024.0);
    if (!std::isfinite(raw) || raw <= 0.0) {
        return 0u;
    }
    const double max_u32 = static_cast<double>((std::numeric_limits<std::uint32_t>::max)());
    return static_cast<std::uint32_t>(std::min(raw, max_u32));
}

enum class Qwen427BDenseMode : std::uint8_t {
    ZeroKldAsyncPcieStream = 0,
    GoldDynamicMixedVram = 1,
    SilverDynamicMixedVram = 2,
};

inline const char* qwen4_27b_dense_mode_name(Qwen427BDenseMode mode) noexcept {
    switch (mode) {
        case Qwen427BDenseMode::ZeroKldAsyncPcieStream:
            return "ZeroKldAsyncPcieStream";
        case Qwen427BDenseMode::GoldDynamicMixedVram:
            return "GoldDynamicMixedVram";
        case Qwen427BDenseMode::SilverDynamicMixedVram:
            return "SilverDynamicMixedVram";
    }
    return "UNKNOWN";
}

inline bool qwen4_27b_dense_planner_enabled() noexcept {
    const char* raw = std::getenv("STRATA_QWEN4_27B_DENSE_PLANNER");
    if (raw == nullptr) {
        return false;
    }
    return std::strcmp(raw, "1") == 0;
}

struct Qwen427BDenseConfig {
    bool enabled = false;
    double safe_hip_cap_mib = kQwen427BDenseSafeHipCapMiB;
    double gddr6_effective_gbps = kQwen427BDenseGddr6EffGBps;
    double pcie4_x16_effective_gbps = kQwen427BDensePcie4x16EffGBps;
    double hip_runtime_scratch_mib = 384.0;

    int num_layers = 64;
    int protected_edge_ffn_layers_each_side = 4;

    double embed_params_b = 1.27;
    double output_head_params_b = 1.27;
    double attention_params_b = 5.26;
    double ffn_params_b = 19.20;
    double int8_kv_mib_per_1k_tokens = 12.0;

    static Qwen427BDenseConfig from_env() noexcept {
        Qwen427BDenseConfig cfg;
        cfg.enabled = qwen4_27b_dense_planner_enabled();
        return cfg;
    }

    constexpr double total_params_b() const noexcept {
        return embed_params_b + output_head_params_b + attention_params_b + ffn_params_b;
    }

    static constexpr double params_b_to_mib(double params_b, double bpw) noexcept {
        return (params_b * 1.0e9 * (bpw / 8.0)) / 1048576.0;
    }

    static constexpr double params_b_to_gb(double params_b, double bpw) noexcept {
        return params_b * (bpw / 8.0);
    }

    constexpr double fixed_baseline_q4k_gb() const noexcept {
        return params_b_to_gb(total_params_b(), kDenseQ4KBpw);
    }

    constexpr double fixed_baseline_q4k_mib() const noexcept {
        return params_b_to_mib(total_params_b(), kDenseQ4KBpw);
    }
};

struct Qwen427BDensePlan {
    bool enabled = false;
    bool valid = false;
    bool iq2_rejected = false;
    bool fully_vram_resident = false;

    Qwen427BDenseMode mode = Qwen427BDenseMode::ZeroKldAsyncPcieStream;
    std::uint32_t target_context_tokens = 0;

    DenseQuantFormat embed_quant = DenseQuantFormat::Q4_K;
    DenseQuantFormat output_head_quant = DenseQuantFormat::Q4_K;
    DenseQuantFormat attention_quant = DenseQuantFormat::Q4_K;
    DenseQuantFormat edge_ffn_quant = DenseQuantFormat::Q4_K;
    DenseQuantFormat middle_ffn_quant = DenseQuantFormat::Q4_K;

    int total_layers = 64;
    int protected_edge_ffn_layers = 8;
    int middle_ffn_layers = 56;
    int vram_pinned_layers = 0;
    int pcie_streamed_layers = 0;

    double baseline_q4k_weights_gb = 0.0;
    double weights_total_mib = 0.0;
    double weights_vram_mib = 0.0;
    double weights_pcie_stream_mib = 0.0;
    double hip_scratch_mib = 0.0;
    double kv_cache_allocated_mib = 0.0;
    double max_kv_headroom_mib = 0.0;
    std::uint32_t max_vram_context_tokens = 0;
    double peak_vram_mib = 0.0;

    double delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;

    double estimated_decode_tok_s = 0.0;
    bool pcie_bottlenecked = false;
};

class Qwen427BDensePlanner {
public:
    explicit Qwen427BDensePlanner(Qwen427BDenseConfig cfg = Qwen427BDenseConfig::from_env()) noexcept
        : cfg_(cfg) {}

    const Qwen427BDenseConfig& config() const noexcept { return cfg_; }

    // 100%-VRAM fast-path guard for RX 7800 XT Safe HIP Cap (14848 MiB).
    bool can_fit_100pct_vram(double weights_mib,
                             double kv_mib = 0.0,
                             double scratch_mib = -1.0) const noexcept {
        if (!std::isfinite(weights_mib) || weights_mib < 0.0 ||
            !std::isfinite(kv_mib) || kv_mib < 0.0 ||
            !std::isfinite(cfg_.safe_hip_cap_mib) || cfg_.safe_hip_cap_mib <= 0.0) {
            return false;
        }
        const double sc = (scratch_mib >= 0.0) ? scratch_mib : cfg_.hip_runtime_scratch_mib;
        if (!std::isfinite(sc) || sc < 0.0) {
            return false;
        }
        return (weights_mib + kv_mib + sc) <= (cfg_.safe_hip_cap_mib + 1e-6);
    }

    double vram_headroom_mib(double allocated_mib) const noexcept {
        if (!std::isfinite(allocated_mib) || allocated_mib < 0.0 ||
            !std::isfinite(cfg_.safe_hip_cap_mib) || cfg_.safe_hip_cap_mib <= 0.0) {
            return 0.0;
        }
        return (std::max)(0.0, cfg_.safe_hip_cap_mib - allocated_mib);
    }

    Qwen427BDensePlan plan(Qwen427BDenseMode mode,
                           std::uint32_t target_context_tokens = 32768u,
                           DenseQuantFormat middle_ffn_override = DenseQuantFormat::Q4_K,
                           bool use_middle_ffn_override = false) const noexcept {
        Qwen427BDensePlan p;
        p.enabled = cfg_.enabled;
        p.mode = mode;
        p.target_context_tokens = target_context_tokens;
        if (cfg_.num_layers <= 0 || !std::isfinite(cfg_.safe_hip_cap_mib) ||
            cfg_.safe_hip_cap_mib <= 0.0 || !std::isfinite(cfg_.hip_runtime_scratch_mib) ||
            cfg_.hip_runtime_scratch_mib < 0.0 ||
            !std::isfinite(cfg_.embed_params_b) || cfg_.embed_params_b < 0.0 ||
            !std::isfinite(cfg_.output_head_params_b) || cfg_.output_head_params_b < 0.0 ||
            !std::isfinite(cfg_.attention_params_b) || cfg_.attention_params_b < 0.0 ||
            !std::isfinite(cfg_.ffn_params_b) || cfg_.ffn_params_b < 0.0 ||
            !std::isfinite(cfg_.int8_kv_mib_per_1k_tokens) || cfg_.int8_kv_mib_per_1k_tokens < 0.0) {
            p.valid = false;
            p.fully_vram_resident = false;
            p.delta_kld = 0.0;
            p.kld_tier = FixedBaselineKldTier::Reject;
            return p;
        }
        const int edge_each = (std::max)(0, cfg_.protected_edge_ffn_layers_each_side);
        p.total_layers = cfg_.num_layers;
        p.protected_edge_ffn_layers = static_cast<int>((std::min)(static_cast<std::int64_t>(cfg_.num_layers), static_cast<std::int64_t>(2) * static_cast<std::int64_t>(edge_each)));
        p.middle_ffn_layers = (std::max)(0, cfg_.num_layers - p.protected_edge_ffn_layers);
        p.baseline_q4k_weights_gb = cfg_.fixed_baseline_q4k_gb();
        p.hip_scratch_mib = cfg_.hip_runtime_scratch_mib;

        if (use_middle_ffn_override && !is_dense_quant_format_allowed(middle_ffn_override)) {
            p.valid = false;
            p.iq2_rejected = true;
            p.middle_ffn_quant = DenseQuantFormat::IQ2_Forbidden;
            p.delta_kld = 0.030;
            p.kld_tier = FixedBaselineKldTier::Reject;
            return p;
        }

        if (!cfg_.enabled) {
            p.valid = true;
            p.iq2_rejected = false;
            p.fully_vram_resident = false;
            p.delta_kld = 0.0;
            p.kld_tier = FixedBaselineKldTier::GoldAutoAccept;
            p.weights_total_mib = cfg_.fixed_baseline_q4k_mib();
            return p;
        }

        const double req_kv_mib = (static_cast<double>(target_context_tokens) / 1024.0) * cfg_.int8_kv_mib_per_1k_tokens;
        const double edge_ffn_params_b =
            cfg_.ffn_params_b * (static_cast<double>(p.protected_edge_ffn_layers) / static_cast<double>(p.total_layers));
        const double middle_ffn_params_b = cfg_.ffn_params_b - edge_ffn_params_b;

        if (mode == Qwen427BDenseMode::ZeroKldAsyncPcieStream) {
            p.embed_quant = DenseQuantFormat::Q4_K;
            p.output_head_quant = DenseQuantFormat::Q4_K;
            p.attention_quant = DenseQuantFormat::Q4_K;
            p.edge_ffn_quant = DenseQuantFormat::Q4_K;
            p.middle_ffn_quant = DenseQuantFormat::Q4_K;

            const double embed_head_mib = Qwen427BDenseConfig::params_b_to_mib(
                cfg_.embed_params_b + cfg_.output_head_params_b, kDenseQ4KBpw);
            const double per_layer_params_b = (cfg_.attention_params_b + cfg_.ffn_params_b) /
                                              static_cast<double>(p.total_layers);
            const double per_layer_mib = Qwen427BDenseConfig::params_b_to_mib(per_layer_params_b, kDenseQ4KBpw);

            const double kv_mib = (std::min)(req_kv_mib, 1024.0);
            const double avail_for_layers =
                (std::max)(0.0, cfg_.safe_hip_cap_mib - embed_head_mib - cfg_.hip_runtime_scratch_mib - kv_mib);
            const int pinned = (per_layer_mib > 1e-9)
                ? static_cast<int>((std::min)(static_cast<double>(p.total_layers),
                                              (std::max)(0.0, std::floor(avail_for_layers / per_layer_mib))))
                : p.total_layers;
            const int streamed = p.total_layers - pinned;

            p.vram_pinned_layers = pinned;
            p.pcie_streamed_layers = streamed;
            p.fully_vram_resident = (streamed == 0);

            p.weights_total_mib = embed_head_mib + static_cast<double>(p.total_layers) * per_layer_mib;
            p.weights_vram_mib = embed_head_mib + static_cast<double>(pinned) * per_layer_mib;
            p.weights_pcie_stream_mib = static_cast<double>(streamed) * per_layer_mib;
            p.kv_cache_allocated_mib = kv_mib;
            p.peak_vram_mib = p.weights_vram_mib + p.hip_scratch_mib + p.kv_cache_allocated_mib;
            p.max_kv_headroom_mib = (std::max)(0.0, cfg_.safe_hip_cap_mib - p.weights_vram_mib - p.hip_scratch_mib);
            p.max_vram_context_tokens =
                compute_max_vram_context_tokens(p.max_kv_headroom_mib, cfg_.int8_kv_mib_per_1k_tokens);

            p.delta_kld = 0.0;
            p.kld_tier = classify_fixed_baseline_kld(p.delta_kld);

            const double vram_gb = p.weights_vram_mib * 1048576.0 / 1.0e9;
            const double pcie_gb = p.weights_pcie_stream_mib * 1048576.0 / 1.0e9;
            const double gddr_gbps = (std::isfinite(cfg_.gddr6_effective_gbps) && cfg_.gddr6_effective_gbps > 1e-9)
                                         ? cfg_.gddr6_effective_gbps
                                         : kQwen427BDenseGddr6EffGBps;
            const double pcie_gbps = (std::isfinite(cfg_.pcie4_x16_effective_gbps) && cfg_.pcie4_x16_effective_gbps > 1e-9)
                                         ? cfg_.pcie4_x16_effective_gbps
                                         : kQwen427BDensePcie4x16EffGBps;
            const double t_gpu = vram_gb / gddr_gbps;
            const double t_pcie = pcie_gb / pcie_gbps;
            const double t_step = (std::max)(t_gpu, t_pcie) + 0.12 * (std::min)(t_gpu, t_pcie);
            p.estimated_decode_tok_s = (t_step > 1e-9) ? (1.0 / t_step) : 0.0;
            p.pcie_bottlenecked = (t_pcie > t_gpu);
            p.valid = (p.peak_vram_mib <= cfg_.safe_hip_cap_mib + 1e-6);
            return p;
        }

        if (mode == Qwen427BDenseMode::GoldDynamicMixedVram) {
            p.embed_quant = DenseQuantFormat::Q4_K;
            p.output_head_quant = DenseQuantFormat::Q6_K;
            p.attention_quant = DenseQuantFormat::Q4_K;
            p.edge_ffn_quant = DenseQuantFormat::Q4_K;
            p.middle_ffn_quant = use_middle_ffn_override ? middle_ffn_override : DenseQuantFormat::IQ3_M;

            const double embed_mib = Qwen427BDenseConfig::params_b_to_mib(cfg_.embed_params_b, kDenseQ4KBpw);
            const double head_mib = Qwen427BDenseConfig::params_b_to_mib(cfg_.output_head_params_b, kDenseQ6KBpw);
            const double attn_mib = Qwen427BDenseConfig::params_b_to_mib(cfg_.attention_params_b, kDenseQ4KBpw);
            const double edge_ffn_mib = Qwen427BDenseConfig::params_b_to_mib(edge_ffn_params_b, kDenseQ4KBpw);
            const double mid_ffn_mib = Qwen427BDenseConfig::params_b_to_mib(
                middle_ffn_params_b, dense_quant_format_bpw(p.middle_ffn_quant));

            p.weights_total_mib = embed_mib + head_mib + attn_mib + edge_ffn_mib + mid_ffn_mib;
            p.weights_vram_mib = p.weights_total_mib;
            p.weights_pcie_stream_mib = 0.0;
            p.vram_pinned_layers = p.total_layers;
            p.pcie_streamed_layers = 0;

            p.max_kv_headroom_mib = (std::max)(0.0, cfg_.safe_hip_cap_mib - p.weights_vram_mib - p.hip_scratch_mib);
            p.max_vram_context_tokens =
                compute_max_vram_context_tokens(p.max_kv_headroom_mib, cfg_.int8_kv_mib_per_1k_tokens);
            p.kv_cache_allocated_mib = (std::min)(req_kv_mib, p.max_kv_headroom_mib);
            p.peak_vram_mib = p.weights_vram_mib + p.hip_scratch_mib + p.kv_cache_allocated_mib;
            p.fully_vram_resident = can_fit_100pct_vram(p.weights_vram_mib, p.kv_cache_allocated_mib, p.hip_scratch_mib);

            p.delta_kld = estimate_dense_middle_ffn_delta_kld(p.middle_ffn_quant);
            p.kld_tier = classify_fixed_baseline_kld(p.delta_kld);

            const double vram_gb = p.weights_vram_mib * 1048576.0 / 1.0e9;
            const double gddr_gbps = (std::isfinite(cfg_.gddr6_effective_gbps) && cfg_.gddr6_effective_gbps > 1e-9)
                                         ? cfg_.gddr6_effective_gbps
                                         : kQwen427BDenseGddr6EffGBps;
            const double t_gpu = vram_gb / gddr_gbps;
            p.estimated_decode_tok_s = (t_gpu > 1e-9) ? (1.0 / t_gpu) : 0.0;
            p.pcie_bottlenecked = false;
            p.valid = p.fully_vram_resident && (p.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
            return p;
        }

        if (mode != Qwen427BDenseMode::SilverDynamicMixedVram) {
            p.valid = false;
            p.fully_vram_resident = false;
            p.kld_tier = FixedBaselineKldTier::Reject;
            return p;
        }

        p.embed_quant = DenseQuantFormat::Q4_K;
        p.output_head_quant = DenseQuantFormat::Q4_K;
        p.attention_quant = DenseQuantFormat::Q4_K;
        p.edge_ffn_quant = DenseQuantFormat::Q4_K;
        p.middle_ffn_quant = use_middle_ffn_override ? middle_ffn_override : DenseQuantFormat::IQ3_S;

        const double embed_mib = Qwen427BDenseConfig::params_b_to_mib(cfg_.embed_params_b, kDenseQ4KBpw);
        const double head_mib = Qwen427BDenseConfig::params_b_to_mib(cfg_.output_head_params_b, kDenseQ4KBpw);
        const double attn_mib = Qwen427BDenseConfig::params_b_to_mib(cfg_.attention_params_b, kDenseQ4KBpw);
        const double edge_ffn_mib = Qwen427BDenseConfig::params_b_to_mib(edge_ffn_params_b, kDenseQ4KBpw);
        const double mid_ffn_mib = Qwen427BDenseConfig::params_b_to_mib(
            middle_ffn_params_b, dense_quant_format_bpw(p.middle_ffn_quant));

        p.weights_total_mib = embed_mib + head_mib + attn_mib + edge_ffn_mib + mid_ffn_mib;
        p.weights_vram_mib = p.weights_total_mib;
        p.weights_pcie_stream_mib = 0.0;
        p.vram_pinned_layers = p.total_layers;
        p.pcie_streamed_layers = 0;

        p.max_kv_headroom_mib = (std::max)(0.0, cfg_.safe_hip_cap_mib - p.weights_vram_mib - p.hip_scratch_mib);
        p.max_vram_context_tokens =
            compute_max_vram_context_tokens(p.max_kv_headroom_mib, cfg_.int8_kv_mib_per_1k_tokens);
        p.kv_cache_allocated_mib = (std::min)(req_kv_mib, p.max_kv_headroom_mib);
        p.peak_vram_mib = p.weights_vram_mib + p.hip_scratch_mib + p.kv_cache_allocated_mib;
        p.fully_vram_resident = can_fit_100pct_vram(p.weights_vram_mib, p.kv_cache_allocated_mib, p.hip_scratch_mib);

        p.delta_kld = estimate_dense_middle_ffn_delta_kld(p.middle_ffn_quant);
        p.kld_tier = classify_fixed_baseline_kld(p.delta_kld);

        const double vram_gb = p.weights_vram_mib * 1048576.0 / 1.0e9;
        const double gddr_gbps = (std::isfinite(cfg_.gddr6_effective_gbps) && cfg_.gddr6_effective_gbps > 1e-9)
                                     ? cfg_.gddr6_effective_gbps
                                     : kQwen427BDenseGddr6EffGBps;
        const double t_gpu = vram_gb / gddr_gbps;
        p.estimated_decode_tok_s = (t_gpu > 1e-9) ? (1.0 / t_gpu) : 0.0;
        p.pcie_bottlenecked = false;
        p.valid = p.fully_vram_resident && (p.kld_tier != FixedBaselineKldTier::Reject);
        return p;
    }

private:
    Qwen427BDenseConfig cfg_;
};

}  // namespace strata::core
