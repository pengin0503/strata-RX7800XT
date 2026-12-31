// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Hetero-ZeroBubble: Dual-Vendor RX 7800 XT + RTX 3060 + Zen 5 minimax overlap auto-balancer.
// Dynamic env toggle STRATA_HETERO_ZEROBUBBLE (default OFF).
#pragma once

#include "sota_common_primitives.hpp"
#include "hetero_link_cost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {

inline constexpr double kHeteroDefaultComputeBytesPerUnit = 262144.0;
inline constexpr double kHeteroMinEffectiveBwGbs = 1.0;
inline constexpr double kHeteroDefaultEmaAlpha = 0.35;

namespace hetero_zerobubble_detail {

inline bool is_finite_positive(double v) noexcept { return std::isfinite(v) && v > 0.0; }
inline bool is_finite_nonneg(double v) noexcept { return std::isfinite(v) && v >= 0.0; }

}  // namespace hetero_zerobubble_detail

inline bool hetero_zerobubble_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_HETERO_ZEROBUBBLE");
}

enum class HeteroDeviceTier : std::uint8_t {
    PrimaryAmdGpu = 0,
    SecondaryNvidiaGpu = 1,
    HostZen5Cpu = 2,
};

inline constexpr std::size_t kHeteroNumTiers = 3u;

inline constexpr const char* hetero_device_tier_name(HeteroDeviceTier tier) noexcept {
    switch (tier) {
        case HeteroDeviceTier::PrimaryAmdGpu: return "PrimaryAmdGpu";
        case HeteroDeviceTier::SecondaryNvidiaGpu: return "SecondaryNvidiaGpu";
        case HeteroDeviceTier::HostZen5Cpu: return "HostZen5Cpu";
    }
    return "Unknown";
}

struct HeteroDeviceSpec {
    HeteroDeviceTier tier = HeteroDeviceTier::PrimaryAmdGpu;
    const char* name = "unknown";
    const char* arch = "generic";
    bool present = true;

    double peak_bw_gbs = 0.0;
    double pcie_bw_gbs = 0.0;
    double launch_overhead_us = 0.0;
    double pcie_roundtrip_latency_us = 0.0;
    double throttle_temp_c = 85.0;
    std::uint64_t vram_or_ram_bytes = 0u;
    std::uint64_t max_work_units = std::numeric_limits<std::uint64_t>::max();
    // Explicit per-device live allocations and indivisible resident unit
    // footprint; zero retains callers' previous abstract-unit policy.
    std::uint64_t resident_bytes_per_unit = 0;
    std::uint64_t live_reserved_bytes = 0;
    constexpr std::uint64_t capacity_units() const noexcept {
        if(!resident_bytes_per_unit)return max_work_units;
        if(live_reserved_bytes>=vram_or_ram_bytes)return 0;
        return std::min(max_work_units,(vram_or_ram_bytes-live_reserved_bytes)/resident_bytes_per_unit);
    }

    static constexpr HeteroDeviceSpec rx7800xt_gfx1101() noexcept {
        return {HeteroDeviceTier::PrimaryAmdGpu, "AMD Radeon RX 7800 XT", "gfx1101", true,
                624.0, 0.0, 12.0, 0.0, 85.0, sota_common::kRx7800XtVramBytes,
                std::numeric_limits<std::uint64_t>::max()};
    }

    static constexpr HeteroDeviceSpec rtx3060_sm86(bool is_present = true) noexcept {
        return {HeteroDeviceTier::SecondaryNvidiaGpu, "NVIDIA GeForce RTX 3060", "sm_86", is_present,
                360.0, 16.0, 15.0, 45.0, 83.0, sota_common::kRtx3060VramBytes,
                std::numeric_limits<std::uint64_t>::max()};
    }

    static constexpr HeteroDeviceSpec ryzen9700x_zen5(bool is_present = true) noexcept {
        return {HeteroDeviceTier::HostZen5Cpu, "AMD Ryzen 7 9700X", "zen5_avx512", is_present,
                75.0, 0.0, 25.0, 0.0, 92.0, sota_common::kHostDdr5Bytes,
                std::numeric_limits<std::uint64_t>::max()};
    }
};

struct HeteroBalancerConfig {
    HeteroDeviceSpec amd = HeteroDeviceSpec::rx7800xt_gfx1101();
    HeteroDeviceSpec nvidia = HeteroDeviceSpec::rtx3060_sm86(true);
    HeteroDeviceSpec cpu = HeteroDeviceSpec::ryzen9700x_zen5(true);

    double compute_bytes_per_unit = kHeteroDefaultComputeBytesPerUnit;
    double ema_alpha = kHeteroDefaultEmaAlpha;
    double thermal_derate_factor = 0.80;
    double thermal_recovery_step = 0.05;
    double min_thermal_scale = 0.20;

    HeteroTransferProfile transfer{};
    // Explicit residency policy; execution scheduling remains free to use
    // CPU for throughput unless requested. When true, cold RAM work exists
    // only after both GPU resident budgets are exhausted.
    bool resident_gpu_first=false;
    static constexpr HeteroBalancerConfig dual_gpu_zen5() noexcept { return {}; }
    static constexpr HeteroBalancerConfig dual_gpu_zen5_oculink_gen3x4() noexcept {
        HeteroBalancerConfig c{};
        c.transfer=HeteroTransferProfile::gen3x4();
        c.nvidia.pcie_bw_gbs=kPcieGen3x4ObservedLowGBps;
        return c;
    }

    static constexpr HeteroBalancerConfig single_gpu_rx7800xt_zen5() noexcept {
        HeteroBalancerConfig cfg{};
        cfg.nvidia = HeteroDeviceSpec::rtx3060_sm86(false);
        return cfg;
    }
};

struct DeviceStepMeasurement {
    std::uint64_t work_units = 0u;
    double measured_time_us = 0.0;
    double pcie_transfer_bytes_per_unit = 0.0;
    double temperature_c = 0.0;
    bool thermal_throttled = false;
    double pcie_return_bytes_per_unit = 0;
};

struct StepTelemetry {
    DeviceStepMeasurement amd{};
    DeviceStepMeasurement nvidia{};
    DeviceStepMeasurement cpu{};
};

struct HeteroDeviceRuntimeState {
    double ema_bw_gbs = 0.0;
    double thermal_scale = 1.0;
    double last_temperature_c = 0.0;
    std::uint64_t observed_steps = 0u;
    std::uint64_t throttle_events = 0u;
    bool currently_throttled = false;

    double effective_bw_gbs() const noexcept {
        if (!hetero_zerobubble_detail::is_finite_positive(ema_bw_gbs) ||
            !hetero_zerobubble_detail::is_finite_positive(thermal_scale)) {
            return 0.0;
        }
        return std::max(std::min(kHeteroMinEffectiveBwGbs, ema_bw_gbs), ema_bw_gbs * thermal_scale);
    }
};

struct HeteroStepPlan {
    std::uint64_t total_work_units = 0u;
    std::uint64_t amd_work_units = 0u;
    std::uint64_t nvidia_work_units = 0u;
    std::uint64_t cpu_work_units = 0u;

    double amd_est_us = 0.0;
    double nvidia_est_us = 0.0;
    double nvidia_pcie_est_us = 0.0;
    double cpu_est_us = 0.0;

    double amd_only_est_us = 0.0;
    double estimated_makespan_us = 0.0;
    double exposed_straggler_us = 0.0;
    double exposed_pcie_bubble_us = 0.0;
    double straggler_imbalance_ratio = 0.0;
    double speedup_vs_amd_only = 1.0;

    std::uint8_t active_tier_count = 0u;
    bool valid = false;
};

class HeteroZeroBubbleBalancer {
  public:
    explicit HeteroZeroBubbleBalancer(
        const HeteroBalancerConfig& config = HeteroBalancerConfig::dual_gpu_zen5()) noexcept
        : config_(config) {
        sanitize_config_();
        reset_telemetry();
    }

    void reset_telemetry() noexcept {
        const std::array<const HeteroDeviceSpec*, kHeteroNumTiers> specs = {
            &config_.amd, &config_.nvidia, &config_.cpu};
        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
            state_[i] = HeteroDeviceRuntimeState{};
            state_[i].ema_bw_gbs =
                hetero_zerobubble_detail::is_finite_positive(specs[i]->peak_bw_gbs) ? specs[i]->peak_bw_gbs : 0.0;
        }
    }

    void set_device_present(HeteroDeviceTier tier, bool present) noexcept { spec_mut_(tier).present = present; }

    void set_compute_bytes_per_unit(double bytes_per_unit) noexcept {
        if (hetero_zerobubble_detail::is_finite_positive(bytes_per_unit)) {
            config_.compute_bytes_per_unit = bytes_per_unit;
        }
    }

    const HeteroBalancerConfig& config() const noexcept { return config_; }
    const HeteroDeviceRuntimeState& device_state(HeteroDeviceTier tier) const noexcept {
        return state_[tier_index_(tier)];
    }

    double effective_bw_gbs(HeteroDeviceTier tier) const noexcept {
        const auto& spec = spec_ref_(tier);
        if (!spec.present || !hetero_zerobubble_detail::is_finite_positive(spec.peak_bw_gbs)) return 0.0;
        return state_[tier_index_(tier)].effective_bw_gbs();
    }

    HeteroStepPlan plan_hetero_step(std::uint64_t total_work_units,
                                    double pcie_transfer_bytes_per_unit = 0.0,
                                    double pcie_return_bytes_per_unit = 0.0) const noexcept {
        using namespace hetero_zerobubble_detail;
        HeteroStepPlan plan{};
        plan.total_work_units = total_work_units;
        if (total_work_units == 0u) {
            plan.valid = true;
            return plan;
        }

        const bool profile=config_.transfer.enabled && config_.transfer.valid();
        const bool pcie_usable = profile?
            is_finite_nonneg(pcie_transfer_bytes_per_unit)&&is_finite_nonneg(pcie_return_bytes_per_unit):
            !(std::isnan(pcie_transfer_bytes_per_unit) ||
              (std::isinf(pcie_transfer_bytes_per_unit) && pcie_transfer_bytes_per_unit > 0.0));
        const double safe_pcie_bytes = (pcie_usable && pcie_transfer_bytes_per_unit > 0.0)
                                           ? pcie_transfer_bytes_per_unit
                                           : 0.0;
        const double compute_bytes = is_finite_positive(config_.compute_bytes_per_unit)
                                         ? config_.compute_bytes_per_unit
                                         : kHeteroDefaultComputeBytesPerUnit;

        std::array<bool, kHeteroNumTiers> eligible{false, false, false};
        std::array<double, kHeteroNumTiers> fixed_lat{0.0, 0.0, 0.0};
        std::array<double, kHeteroNumTiers> cost_per_unit{0.0, 0.0, 0.0};
        std::array<std::uint64_t, kHeteroNumTiers> cap{0u, 0u, 0u};
        const std::array<const HeteroDeviceSpec*, kHeteroNumTiers> specs = {
            &config_.amd, &config_.nvidia, &config_.cpu};
        double nvidia_pcie_cost_per_unit = 0.0, nvidia_wire_fixed_us=0;

        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
            const HeteroDeviceSpec& sp = *specs[i];
            const double eff_bw = state_[i].effective_bw_gbs();
            if (!sp.present || sp.capacity_units() == 0u || !is_finite_positive(sp.peak_bw_gbs) ||
                !is_finite_positive(eff_bw) || !is_finite_nonneg(sp.launch_overhead_us) ||
                !is_finite_nonneg(sp.pcie_roundtrip_latency_us)) {
                continue;
            }
            double c_unit = compute_bytes / (eff_bw * 1000.0);
            double l_fixed = sp.launch_overhead_us;
            if (i == tier_index_(HeteroDeviceTier::SecondaryNvidiaGpu)) {
                if (!pcie_usable) continue;
                nvidia_wire_fixed_us=sp.pcie_roundtrip_latency_us;
                if(profile) {
                    const auto& tr=config_.transfer;
                    const double back=pcie_return_bytes_per_unit;
                    nvidia_pcie_cost_per_unit=(safe_pcie_bytes/tr.nv_h2d_gbs+back/tr.nv_d2h_gbs+
                        (tr.amd_d2h_gbs?safe_pcie_bytes/tr.amd_d2h_gbs:0)+
                        (tr.amd_h2d_gbs?back/tr.amd_h2d_gbs:0))/1000.;
                    nvidia_wire_fixed_us=tr.relay_fence_us+
                        (safe_pcie_bytes?(tr.nv_h2d_us?tr.nv_h2d_us:tr.nv_copy_us):0)+
                        (back?(tr.nv_d2h_us?tr.nv_d2h_us:tr.nv_copy_us):0);
                    c_unit+=nvidia_pcie_cost_per_unit;
                } else if (safe_pcie_bytes > 0.0) {
                    if (!is_finite_positive(sp.pcie_bw_gbs)) continue;
                    nvidia_pcie_cost_per_unit = (safe_pcie_bytes / sp.pcie_bw_gbs) / 1000.0;
                    c_unit += nvidia_pcie_cost_per_unit;
                }
                l_fixed+=nvidia_wire_fixed_us;
            }
            if (!is_finite_positive(c_unit) || !is_finite_nonneg(l_fixed)) continue;
            eligible[i] = true;
            fixed_lat[i] = l_fixed;
            cost_per_unit[i] = c_unit;
            cap[i] = sp.capacity_units();
        }

        if(config_.resident_gpu_first) {
            const uint64_t gpu_cap=sota_common::saturating_add_u64(cap[0],cap[1]);
            const uint64_t cold=total_work_units>gpu_cap?total_work_units-gpu_cap:0;
            cap[2]=std::min(cap[2],cold);
            if(!cap[2])eligible[2]=false;
        }
        std::uint64_t total_cap = 0u;
        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
            if (eligible[i]) total_cap = sota_common::saturating_add_u64(total_cap, cap[i]);
        }
        if (total_cap < total_work_units) return plan;

        auto eval_tier_time = [&](std::size_t i, std::uint64_t w) noexcept -> double {
            return (w == 0u) ? 0.0 : (fixed_lat[i] + cost_per_unit[i] * static_cast<double>(w));
        };
        auto eval_makespan = [&](const std::array<std::uint64_t, kHeteroNumTiers>& w) noexcept -> double {
            return std::max({eval_tier_time(0u, w[0]), eval_tier_time(1u, w[1]), eval_tier_time(2u, w[2])});
        };

        bool found_best = false;
        double best_makespan = std::numeric_limits<double>::infinity();
        std::uint8_t best_active_count = 255u;
        std::array<std::uint64_t, kHeteroNumTiers> best_w{0u, 0u, 0u};

        for (unsigned mask = 1u; mask < (1u << kHeteroNumTiers); ++mask) {
            bool subset_ok = true;
            std::uint64_t subset_cap = 0u;
            for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                if ((mask & (1u << i)) == 0u) continue;
                if (!eligible[i]) { subset_ok = false; break; }
                subset_cap = sota_common::saturating_add_u64(subset_cap, cap[i]);
            }
            if (!subset_ok || subset_cap < total_work_units) continue;

            std::array<std::uint64_t, kHeteroNumTiers> w{0u, 0u, 0u};
            std::array<bool, kHeteroNumTiers> locked{false, false, false};
            std::uint64_t remaining = total_work_units;

            for (int iter = 0; iter < 4; ++iter) {
                double sum_inv_c = 0.0, sum_l_over_c = 0.0;
                int free_count = 0;
                for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                    if ((mask & (1u << i)) == 0u || locked[i]) continue;
                    const double inv_c = 1.0 / cost_per_unit[i];
                    sum_inv_c += inv_c;
                    sum_l_over_c += fixed_lat[i] * inv_c;
                    ++free_count;
                }
                if (free_count == 0 || !is_finite_positive(sum_inv_c)) break;

                if (free_count == 1) {
                    for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                        if ((mask & (1u << i)) != 0u && !locked[i]) {
                            if (remaining > cap[i]) subset_ok = false;
                            else { w[i] = remaining; remaining = 0u; locked[i] = true; }
                            break;
                        }
                    }
                    break;
                }

                const double t_star = (static_cast<double>(remaining) + sum_l_over_c) / sum_inv_c;
                if (!std::isfinite(t_star)) { subset_ok = false; break; }

                bool any_clamped = false;
                for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                    if ((mask & (1u << i)) == 0u || locked[i]) continue;
                    const double w_cont = (t_star - fixed_lat[i]) / cost_per_unit[i];
                    // Clamp saturated fast tiers FIRST. An initially
                    // negative slow-tier share may become mandatory once
                    // the other GPUs reach their resident capacity.
                    if (w_cont >= static_cast<double>(cap[i])) {
                        const std::uint64_t take = std::min(cap[i], remaining);
                        w[i] = take;
                        remaining -= take;
                        locked[i] = true;
                        any_clamped = true;
                    }
                }
                if (!subset_ok) break;
                if (!any_clamped) {
                    for(std::size_t i=0;i<kHeteroNumTiers;++i) {
                        if((mask&(1u<<i)) && !locked[i] &&
                           (t_star-fixed_lat[i])/cost_per_unit[i]<=0.0) {
                            subset_ok=false;break;
                        }
                    }
                    if(!subset_ok)break;
                    constexpr double kTwoTo64 = 18446744073709551616.0;
                    std::uint64_t assigned_free = 0u;
                    for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                        if ((mask & (1u << i)) == 0u || locked[i]) continue;
                        const double w_cont = (t_star - fixed_lat[i]) / cost_per_unit[i];
                        std::uint64_t wi = (w_cont >= kTwoTo64)
                                               ? std::min(cap[i], remaining - assigned_free)
                                               : (w_cont > 0.0 ? static_cast<std::uint64_t>(std::floor(w_cont)) : 0u);
                        wi = std::min({wi, cap[i], remaining - assigned_free});
                        w[i] = wi;
                        assigned_free += wi;
                    }
                    std::uint64_t rem = remaining - assigned_free;
                    for (int bulk = 0; bulk < 8 && rem > 64u; ++bulk) {
                        double free_inv_c = 0.0;
                        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                            if ((mask & (1u << i)) != 0u && !locked[i] && w[i] < cap[i]) {
                                free_inv_c += 1.0 / cost_per_unit[i];
                            }
                        }
                        if (!is_finite_positive(free_inv_c)) break;
                        const std::uint64_t rem_before = rem;
                        for (std::size_t i = 0u; i < kHeteroNumTiers && rem > 0u; ++i) {
                            if ((mask & (1u << i)) == 0u || locked[i] || w[i] >= cap[i]) continue;
                            const double share = std::floor(
                                static_cast<double>(rem_before) * ((1.0 / cost_per_unit[i]) / free_inv_c));
                            std::uint64_t add = (share >= kTwoTo64) ? rem : (share > 0.0 ? static_cast<std::uint64_t>(share) : 0u);
                            add = std::min({add, cap[i] - w[i], rem});
                            w[i] += add;
                            rem -= add;
                        }
                        if (rem == rem_before) break;
                    }
                    if (rem > 64u) {
                        for (std::size_t i = 0u; i < kHeteroNumTiers && rem > 0u; ++i) {
                            if ((mask & (1u << i)) == 0u || locked[i] || w[i] >= cap[i]) continue;
                            const std::uint64_t add = std::min(cap[i] - w[i], rem);
                            w[i] += add;
                            rem -= add;
                        }
                    }
                    while (rem > 0u) {
                        std::size_t best_j = kHeteroNumTiers;
                        double best_t_next = std::numeric_limits<double>::infinity();
                        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                            if ((mask & (1u << i)) == 0u || locked[i] || w[i] >= cap[i]) continue;
                            const double t_next = eval_tier_time(i, w[i] + 1u);
                            if (t_next < best_t_next) { best_t_next = t_next; best_j = i; }
                        }
                        if (best_j == kHeteroNumTiers) { subset_ok = false; break; }
                        ++w[best_j];
                        --rem;
                    }
                    break;
                }
            }
            if (!subset_ok) continue;

            for (int polish = 0; polish < 4; ++polish) {
                std::size_t bottleneck = 0u;
                double max_t = -1.0;
                for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                    const double t = eval_tier_time(i, w[i]);
                    if (t > max_t) { max_t = t; bottleneck = i; }
                }
                if (w[bottleneck] <= 1u) break;
                bool improved = false;
                for (std::size_t j = 0u; j < kHeteroNumTiers; ++j) {
                    if (j == bottleneck || (mask & (1u << j)) == 0u || w[j] >= cap[j]) continue;
                    auto cand = w;
                    --cand[bottleneck];
                    ++cand[j];
                    if (eval_makespan(cand) + 1e-9 < max_t) { w = cand; improved = true; break; }
                }
                if (!improved) break;
            }

            if (w[0] + w[1] + w[2] != total_work_units) continue;
            const std::uint8_t active_cnt = static_cast<std::uint8_t>((w[0] > 0u) + (w[1] > 0u) + (w[2] > 0u));
            const double mk = eval_makespan(w);
            if (!std::isfinite(mk)) continue;

            const bool strictly_better = !found_best || (mk + 1e-6 < best_makespan);
            const bool tie_better = found_best && (std::fabs(mk - best_makespan) <= 1e-6) &&
                                    (active_cnt < best_active_count ||
                                     (active_cnt == best_active_count && w[0] > best_w[0]));
            if (strictly_better || tie_better) {
                found_best = true;
                best_makespan = mk;
                best_active_count = active_cnt;
                best_w = w;
            }
        }
        if (!found_best) return plan;

        plan.amd_work_units = best_w[0];
        plan.nvidia_work_units = best_w[1];
        plan.cpu_work_units = best_w[2];
        plan.amd_est_us = eval_tier_time(0u, best_w[0]);
        plan.nvidia_est_us = eval_tier_time(1u, best_w[1]);
        plan.nvidia_pcie_est_us = (best_w[1] > 0u)
                                      ? (nvidia_wire_fixed_us +
                                         nvidia_pcie_cost_per_unit * static_cast<double>(best_w[1]))
                                      : 0.0;
        plan.cpu_est_us = eval_tier_time(2u, best_w[2]);
        plan.estimated_makespan_us = best_makespan;
        plan.active_tier_count = best_active_count;
        plan.amd_only_est_us = config_.amd.resident_bytes_per_unit && total_work_units>cap[0] ? 0.0 :
                               eligible[0] ? eval_tier_time(0u,total_work_units) : best_makespan;

        if (best_active_count >= 2u) {
            double min_active = std::numeric_limits<double>::infinity(), max_active = 0.0;
            const std::array<double, kHeteroNumTiers> times = {plan.amd_est_us, plan.nvidia_est_us, plan.cpu_est_us};
            for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                if (best_w[i] > 0u) {
                    min_active = std::min(min_active, times[i]);
                    max_active = std::max(max_active, times[i]);
                }
            }
            plan.exposed_straggler_us = std::max(0.0, max_active - min_active);
            plan.straggler_imbalance_ratio = (best_makespan > 0.0) ? (plan.exposed_straggler_us / best_makespan) : 0.0;
        }
        if (best_w[0] > 0u && best_w[1] > 0u) {
            plan.exposed_pcie_bubble_us = std::max(0.0, plan.nvidia_est_us - plan.amd_est_us);
        }
        plan.speedup_vs_amd_only = (best_makespan > 0.0 && is_finite_positive(plan.amd_only_est_us))
                                       ? (plan.amd_only_est_us / best_makespan)
                                       : 1.0;
        plan.valid = true;
        return plan;
    }

    void record_step_telemetry(const StepTelemetry& telemetry) noexcept {
        update_device_telemetry_(HeteroDeviceTier::PrimaryAmdGpu, telemetry.amd);
        update_device_telemetry_(HeteroDeviceTier::SecondaryNvidiaGpu, telemetry.nvidia);
        update_device_telemetry_(HeteroDeviceTier::HostZen5Cpu, telemetry.cpu);
    }

  private:
    static constexpr std::size_t tier_index_(HeteroDeviceTier tier) noexcept {
        const auto idx = static_cast<std::size_t>(tier);
        return (idx < kHeteroNumTiers) ? idx : 0u;
    }

    const HeteroDeviceSpec& spec_ref_(HeteroDeviceTier tier) const noexcept {
        switch (tier) {
            case HeteroDeviceTier::PrimaryAmdGpu: return config_.amd;
            case HeteroDeviceTier::SecondaryNvidiaGpu: return config_.nvidia;
            case HeteroDeviceTier::HostZen5Cpu: return config_.cpu;
        }
        return config_.amd;
    }

    HeteroDeviceSpec& spec_mut_(HeteroDeviceTier tier) noexcept {
        switch (tier) {
            case HeteroDeviceTier::PrimaryAmdGpu: return config_.amd;
            case HeteroDeviceTier::SecondaryNvidiaGpu: return config_.nvidia;
            case HeteroDeviceTier::HostZen5Cpu: return config_.cpu;
        }
        return config_.amd;
    }

    void sanitize_config_() noexcept {
        using namespace hetero_zerobubble_detail;
        if (!is_finite_positive(config_.compute_bytes_per_unit)) config_.compute_bytes_per_unit = kHeteroDefaultComputeBytesPerUnit;
        if (!is_finite_positive(config_.ema_alpha) || config_.ema_alpha > 1.0) config_.ema_alpha = kHeteroDefaultEmaAlpha;
        if (!is_finite_positive(config_.thermal_derate_factor) || config_.thermal_derate_factor >= 1.0) config_.thermal_derate_factor = 0.80;
        if (!is_finite_positive(config_.thermal_recovery_step) || config_.thermal_recovery_step > 1.0) config_.thermal_recovery_step = 0.05;
        if (!is_finite_positive(config_.min_thermal_scale) || config_.min_thermal_scale > 1.0) config_.min_thermal_scale = 0.20;

        auto sanitize_spec = [](HeteroDeviceSpec& sp) noexcept {
            if (!is_finite_positive(sp.peak_bw_gbs)) sp.peak_bw_gbs = 0.0;
            if (!is_finite_positive(sp.pcie_bw_gbs)) sp.pcie_bw_gbs = 0.0;
            sp.launch_overhead_us = std::max(0.0, sota_common::sanitize_finite_f64(sp.launch_overhead_us, 0.0));
            sp.pcie_roundtrip_latency_us = std::max(0.0, sota_common::sanitize_finite_f64(sp.pcie_roundtrip_latency_us, 0.0));
            if (!is_finite_positive(sp.throttle_temp_c)) sp.throttle_temp_c = 85.0;
        };
        sanitize_spec(config_.amd);
        sanitize_spec(config_.nvidia);
        sanitize_spec(config_.cpu);
    }

    void update_device_telemetry_(HeteroDeviceTier tier, const DeviceStepMeasurement& m) noexcept {
        using namespace hetero_zerobubble_detail;
        const HeteroDeviceSpec& sp = spec_ref_(tier);
        HeteroDeviceRuntimeState& st = state_[tier_index_(tier)];
        if (!sp.present || !is_finite_positive(sp.peak_bw_gbs)) return;

        bool is_throttled = m.thermal_throttled;
        if (is_finite_positive(m.temperature_c)) {
            st.last_temperature_c = m.temperature_c;
            if (m.temperature_c >= sp.throttle_temp_c) is_throttled = true;
        }
        if (is_throttled) {
            st.currently_throttled = true;
            ++st.throttle_events;
            st.thermal_scale = std::max(config_.min_thermal_scale, st.thermal_scale * config_.thermal_derate_factor);
        } else if (m.work_units > 0u && is_finite_positive(m.measured_time_us) &&
                   is_finite_positive(m.temperature_c) && m.temperature_c < sp.throttle_temp_c) {
            st.currently_throttled = false;
            st.thermal_scale = std::min(1.0, st.thermal_scale + config_.thermal_recovery_step);
        }

        if (m.work_units == 0u || !is_finite_positive(m.measured_time_us)) return;
        const double compute_bytes = static_cast<double>(m.work_units) * config_.compute_bytes_per_unit;
        if (!is_finite_positive(compute_bytes)) return;

        double fixed_lat = sp.launch_overhead_us, pcie_transfer_us = 0.0;
        if (tier == HeteroDeviceTier::SecondaryNvidiaGpu) {
            if (!is_finite_nonneg(m.pcie_transfer_bytes_per_unit)) return;
            const auto& tr=config_.transfer;
            if(tr.enabled&&tr.valid()) {
                if(!is_finite_nonneg(m.pcie_return_bytes_per_unit))return;
                const double send=m.pcie_transfer_bytes_per_unit,back=m.pcie_return_bytes_per_unit;
                fixed_lat+=tr.relay_fence_us+
                    (send?(tr.nv_h2d_us?tr.nv_h2d_us:tr.nv_copy_us):0)+
                    (back?(tr.nv_d2h_us?tr.nv_d2h_us:tr.nv_copy_us):0);
                const double per=(send/tr.nv_h2d_gbs+back/tr.nv_d2h_gbs+
                    (tr.amd_d2h_gbs?send/tr.amd_d2h_gbs:0)+
                    (tr.amd_h2d_gbs?back/tr.amd_h2d_gbs:0))/1000.;
                pcie_transfer_us=double(m.work_units)*per;
                if(!std::isfinite(pcie_transfer_us))return;
            } else {
              fixed_lat += sp.pcie_roundtrip_latency_us;
              if (is_finite_positive(m.pcie_transfer_bytes_per_unit) && is_finite_positive(sp.pcie_bw_gbs)) {
                pcie_transfer_us = (static_cast<double>(m.work_units) * (m.pcie_transfer_bytes_per_unit / sp.pcie_bw_gbs)) / 1000.0;
                if (!std::isfinite(pcie_transfer_us)) return;
              }
            }
        }
        const double net_compute_us = std::max(m.measured_time_us * 0.10, m.measured_time_us - fixed_lat - pcie_transfer_us);
        if (!is_finite_positive(net_compute_us)) return;

        double observed_bw = compute_bytes / (net_compute_us * 1000.0);
        if (!is_finite_positive(observed_bw)) return;

        const double min_sane = std::min(kHeteroMinEffectiveBwGbs, sp.peak_bw_gbs);
        const double raw_max_sane = sp.peak_bw_gbs * 1.5;
        const double max_sane = std::isfinite(raw_max_sane) ? std::max(min_sane, raw_max_sane) : std::max(min_sane, sp.peak_bw_gbs);
        observed_bw = std::clamp(observed_bw, min_sane, max_sane);

        const double next_ema = config_.ema_alpha * observed_bw + (1.0 - config_.ema_alpha) * st.ema_bw_gbs;
        if (is_finite_positive(next_ema)) {
            st.ema_bw_gbs = std::clamp(next_ema, min_sane, max_sane);
            ++st.observed_steps;
        }
    }

    HeteroBalancerConfig config_{};
    std::array<HeteroDeviceRuntimeState, kHeteroNumTiers> state_{};
};

}  // namespace strata::core
