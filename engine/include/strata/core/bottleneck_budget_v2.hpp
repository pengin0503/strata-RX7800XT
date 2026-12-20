#pragma once
// engine/include/strata/core/bottleneck_budget_v2.hpp
// PR #16 Wave 2 — Package I4: Unified End-to-End Bottleneck Eliminator & Cumulative Roofline Ledger
// Target: AMD Radeon RX 7800 XT (gfx1101, 624 GB/s GDDR6, 14848 MiB Safe HIP Cap) + Qwen4-35B-A3B
// Refactored in PR #19 Wave 3 (W3-07) to reuse strata_opt_common.hpp (default OFF, Delta-KLD = 0.0).

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

static_assert(opt::kRx7800XtSafeHipCapMiB == 14848.0, "RX 7800 XT Safe HIP Cap must remain 14848 MiB");

enum class BottleneckKind : std::uint8_t {
    Gddr6Bandwidth = 0,
    CpuMissStall = 1,
    PciePrefetchExposed = 2,
    WddmMailboxSync = 3,
    LaunchOverhead = 4,
};

inline const char* bottleneck_kind_name(BottleneckKind kind) noexcept {
    switch (kind) {
        case BottleneckKind::Gddr6Bandwidth:      return "GDDR6_BW";
        case BottleneckKind::CpuMissStall:        return "CPU_MISS_STALL";
        case BottleneckKind::PciePrefetchExposed: return "PCIE_PREFETCH_EXPOSED";
        case BottleneckKind::WddmMailboxSync:     return "WDDM_MAILBOX_SYNC";
        case BottleneckKind::LaunchOverhead:      return "LAUNCH_OVERHEAD";
    }
    return "UNKNOWN";
}

enum class WorkloadKind : std::uint8_t {
    Japanese = 0,
    Code = 1,
};

inline const char* workload_kind_name(WorkloadKind workload) noexcept {
    switch (workload) {
        case WorkloadKind::Japanese: return "Japanese";
        case WorkloadKind::Code:     return "Code";
    }
    return "Unknown";
}

inline bool bottleneck_telemetry_enabled() noexcept {
    return env_flag_enabled("STRATA_BOTTLENECK_TELEMETRY");
}

struct BottleneckTelemetryConfig {
    bool enabled = false;
    double delta_kld = 0.0;

    static BottleneckTelemetryConfig from_env() noexcept {
        return {bottleneck_telemetry_enabled(), 0.0};
    }
};

struct StageBudgetV2Input {
    std::string stage_id;
    std::string stage_label;
    std::string workload;

    double gddr6_peak_gbps = 624.0;
    double gddr6_efficiency = 0.78;
    double active_bytes_per_token_gb = 1.81875;
    double dense_and_shared_fraction = 0.30;

    double vram_hit_rate = 0.35;
    double cpu_miss_effective_gbps = 53.75;
    double cpu_miss_overlap_ratio = 0.0;

    double pcie_prefetch_fraction = 0.0;
    double pcie_effective_gbps = 26.0;
    double pcie_prefetch_overlap_ratio = 0.0;

    double wddm_mailbox_sync_ms = 1.80;
    double launch_overhead_ms = 1.60;

    double mtp_speedup = 2.45;
    double delta_kld = 0.0;
};

struct StageBudgetV2Report {
    std::string stage_id;
    std::string stage_label;
    std::string workload;

    double gddr6_read_ms = 0.0;
    double cpu_miss_stall_ms = 0.0;
    double pcie_prefetch_exposed_ms = 0.0;
    double wddm_mailbox_sync_ms = 0.0;
    double launch_overhead_ms = 0.0;
    double total_ms = 0.0;

    double mtp_off_tok_s = 0.0;
    double mtp_on_tok_s = 0.0;
    double ceiling_pct = 0.0;

    BottleneckKind dominant_bottleneck = BottleneckKind::Gddr6Bandwidth;
    double delta_kld = 0.0;

    double component_sum_ms() const noexcept {
        return gddr6_read_ms + cpu_miss_stall_ms + pcie_prefetch_exposed_ms +
               wddm_mailbox_sync_ms + launch_overhead_ms;
    }
};

namespace detail {

inline double clamp01(double v) noexcept {
    return std::isfinite(v) ? std::clamp(v, 0.0, 1.0) : 0.0;
}

inline double positive_or_floor(double v, double floor_val) noexcept {
    return (std::isfinite(v) && v >= floor_val) ? v : floor_val;
}

inline double non_negative(double v) noexcept {
    return (std::isfinite(v) && v >= 0.0) ? v : 0.0;
}

inline BottleneckKind classify_dominant_bottleneck(double gddr6_ms, double cpu_miss_ms,
                                                   double pcie_exposed_ms, double wddm_sync_ms,
                                                   double launch_ms) noexcept {
    const std::array<std::pair<BottleneckKind, double>, 5> comps = {{
        {BottleneckKind::Gddr6Bandwidth, non_negative(gddr6_ms)},
        {BottleneckKind::CpuMissStall, non_negative(cpu_miss_ms)},
        {BottleneckKind::PciePrefetchExposed, non_negative(pcie_exposed_ms)},
        {BottleneckKind::WddmMailboxSync, non_negative(wddm_sync_ms)},
        {BottleneckKind::LaunchOverhead, non_negative(launch_ms)},
    }};
    auto best = comps[0];
    for (std::size_t i = 1; i < comps.size(); ++i) {
        if (comps[i].second > best.second) best = comps[i];
    }
    return best.first;
}

}  // namespace detail

inline StageBudgetV2Report evaluate_stage_budget_v2(const StageBudgetV2Input& in) {
    StageBudgetV2Report out;
    out.stage_id = in.stage_id;
    out.stage_label = in.stage_label;
    out.workload = in.workload;
    out.delta_kld = 0.0;

    const double peak_gbps = detail::positive_or_floor(in.gddr6_peak_gbps, 1e-6);
    const double gddr6_eff = detail::positive_or_floor(detail::clamp01(in.gddr6_efficiency), 1e-6);
    const double active_gb = detail::non_negative(in.active_bytes_per_token_gb);
    const double dense_frac = detail::clamp01(in.dense_and_shared_fraction);
    const double routed_frac = 1.0 - dense_frac;
    const double hit_rate = detail::clamp01(in.vram_hit_rate);
    const double prefetch_frac = detail::clamp01(in.pcie_prefetch_fraction);

    const double cold_miss_gb = active_gb * routed_frac * (1.0 - hit_rate);
    const double prefetched_gb = cold_miss_gb * prefetch_frac;
    const double cpu_cold_gb = cold_miss_gb * (1.0 - prefetch_frac);
    const double gddr6_read_gb = active_gb * (dense_frac + routed_frac * hit_rate) + prefetched_gb;

    out.gddr6_read_ms = (gddr6_read_gb / (peak_gbps * gddr6_eff)) * 1000.0;
    out.cpu_miss_stall_ms = (cpu_cold_gb / detail::positive_or_floor(in.cpu_miss_effective_gbps, 1e-6)) *
                            (1.0 - detail::clamp01(in.cpu_miss_overlap_ratio)) * 1000.0;
    out.pcie_prefetch_exposed_ms = (prefetched_gb / detail::positive_or_floor(in.pcie_effective_gbps, 1e-6)) *
                                   (1.0 - detail::clamp01(in.pcie_prefetch_overlap_ratio)) * 1000.0;
    out.wddm_mailbox_sync_ms = detail::non_negative(in.wddm_mailbox_sync_ms);
    out.launch_overhead_ms = detail::non_negative(in.launch_overhead_ms);
    out.total_ms = out.component_sum_ms();

    if (std::isfinite(out.total_ms) && out.total_ms > 0.0) {
        const double off_tok_s = 1000.0 / out.total_ms;
        out.mtp_off_tok_s = std::isfinite(off_tok_s) ? off_tok_s : 0.0;
        const double on_tok_s = out.mtp_off_tok_s * detail::positive_or_floor(in.mtp_speedup, 1.0);
        out.mtp_on_tok_s = std::isfinite(on_tok_s) ? on_tok_s : 0.0;
        const double ideal_ms = (active_gb / peak_gbps) * 1000.0;
        const double ceil_pct = std::isfinite(ideal_ms) ? (ideal_ms / out.total_ms) * 100.0 : 0.0;
        out.ceiling_pct = std::isfinite(ceil_pct) ? ceil_pct : 0.0;
    }

    out.dominant_bottleneck = detail::classify_dominant_bottleneck(
        out.gddr6_read_ms, out.cpu_miss_stall_ms, out.pcie_prefetch_exposed_ms,
        out.wddm_mailbox_sync_ms, out.launch_overhead_ms);
    return out;
}

inline std::vector<StageBudgetV2Report> evaluate_cumulative_attack_ladder(WorkloadKind workload) {
    const bool is_ja = (workload == WorkloadKind::Japanese);
    const double base_hit = is_ja ? 0.35 : 0.45;

    std::vector<StageBudgetV2Report> ladder;
    ladder.reserve(7);

    StageBudgetV2Input s;
    s.workload = workload_kind_name(workload);
    s.vram_hit_rate = base_hit;
    s.mtp_speedup = is_ja ? 2.45 : 2.6776;

    auto push = [&](const char* id, const char* label) {
        s.stage_id = id;
        s.stage_label = label;
        ladder.push_back(evaluate_stage_budget_v2(s));
    };

    push("Stage 0", "Measured rx7800xt-opt baseline");
    s.vram_hit_rate = 1.0 - (1.0 - base_hit) * 0.43;
    push("Stage 1", "+ H1 (Knapsack Cache, -57% misses)");
    s.cpu_miss_effective_gbps *= 1.55;
    push("Stage 2", "+ H2 (Zen 5 Q8_0 GEMV, 1.55x cold)");
    s.wddm_mailbox_sync_ms *= (1.0 - 0.968);
    s.launch_overhead_ms *= (1.0 - 0.968);
    push("Stage 3", "+ H3 + H4 (Persistent + Zero-Sync, -96.8%)");
    s.pcie_prefetch_fraction = 0.65;
    s.pcie_prefetch_overlap_ratio = 0.88;
    s.cpu_miss_overlap_ratio = 0.55;
    s.wddm_mailbox_sync_ms *= 0.40;
    push("Stage 4", "+ I1 + I2 (MTP Prefetch + Coherent Overlap)");
    s.gddr6_efficiency = 0.94;
    push("Stage 5a", "+ I3 (dwordx4 94% BW, Partial VRAM)");
    s.vram_hit_rate = 1.0;
    push("Stage 5b", "+ I3 (dwordx4 94% BW, 100% VRAM)");

    return ladder;
}

struct CumulativeAttackLadder {
    std::vector<StageBudgetV2Report> japanese;
    std::vector<StageBudgetV2Report> code;
};

inline CumulativeAttackLadder evaluate_cumulative_attack_ladder() {
    return {evaluate_cumulative_attack_ladder(WorkloadKind::Japanese),
            evaluate_cumulative_attack_ladder(WorkloadKind::Code)};
}

}  // namespace strata::core
