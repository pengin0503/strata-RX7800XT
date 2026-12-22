#pragma once
// engine/include/strata/core/zen5_dualstream_iq_planner.hpp
// Zen5-DualStream-IQ: Ryzen 7 9700X Zero-SMT AVX-512 cold-expert co-execution & read-only O_DIRECT prefetch planner.
// Invariants: 0-SSD PASS (zero SSD writes), Zero-SMT, GPU overlap slack cap, default-OFF env toggle.

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kEnvZen5DualStreamIq = "STRATA_ZEN5_DUALSTREAM_IQ";

// Dynamic env toggle: default OFF; ONLY exact "1" enables.
inline bool zen5_dualstream_iq_enabled() noexcept {
    return env_flag_enabled(kEnvZen5DualStreamIq);
}

enum class Zen5ColdQuantFormat : std::uint8_t {
    Iq3Xxs = 0,
    Q4K = 1,
    PleQ5_1 = 2,
};

inline constexpr const char* zen5_cold_quant_name(Zen5ColdQuantFormat fmt) noexcept {
    switch (fmt) {
        case Zen5ColdQuantFormat::Iq3Xxs:  return "IQ3_XXS";
        case Zen5ColdQuantFormat::Q4K:     return "Q4_K";
        case Zen5ColdQuantFormat::PleQ5_1: return "PLE_Q5_1";
    }
    return "UNKNOWN";
}

enum class Zen5IoAccessMode : std::uint8_t {
    Disabled = 0,
    ReadOnlyRamPrefetch = 1,
    ReadOnlyODirect = 2,
};

inline constexpr const char* zen5_io_access_mode_name(Zen5IoAccessMode mode) noexcept {
    switch (mode) {
        case Zen5IoAccessMode::Disabled:            return "disabled";
        case Zen5IoAccessMode::ReadOnlyRamPrefetch: return "ro_ram_prefetch";
        case Zen5IoAccessMode::ReadOnlyODirect:     return "ro_o_direct";
    }
    return "disabled";
}

struct Zen5QuantSpec {
    Zen5ColdQuantFormat format = Zen5ColdQuantFormat::Iq3Xxs;
    double bits_per_weight = 3.0625;
    std::uint32_t block_weights = 256u;
    std::uint32_t block_bytes = 98u;
    std::uint32_t lut_scratch_bytes = 4096u;
    double zen5_core_effective_gflops = 110.0;
    bool uses_avx512_vnni = true;
    bool uses_avx512_vbmi2 = true;
};

inline constexpr Zen5QuantSpec zen5_quant_spec(Zen5ColdQuantFormat fmt) noexcept {
    switch (fmt) {
        case Zen5ColdQuantFormat::Iq3Xxs:
            return {Zen5ColdQuantFormat::Iq3Xxs, 3.0625, 256u, 98u, 4096u, 105.0, true, true};
        case Zen5ColdQuantFormat::Q4K:
            return {Zen5ColdQuantFormat::Q4K, 4.5, 256u, 144u, 1024u, 145.0, true, false};
        case Zen5ColdQuantFormat::PleQ5_1:
            return {Zen5ColdQuantFormat::PleQ5_1, 5.5, 32u, 24u, 1024u, 130.0, true, false};
    }
    return Zen5QuantSpec{};
}

namespace zen5_iq_detail {

inline constexpr std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    return (den == 0ULL || num == 0ULL) ? 0ULL : (1ULL + ((num - 1ULL) / den));
}

inline constexpr std::uint64_t align_up_u64(std::uint64_t bytes, std::uint64_t alignment) noexcept {
    if (bytes == 0ULL || alignment <= 1ULL) return bytes;
    const std::uint64_t rem = bytes % alignment;
    if (rem == 0ULL) return bytes;
    const std::uint64_t add = alignment - rem;
    const std::uint64_t max_v = (std::numeric_limits<std::uint64_t>::max)();
    return (bytes > max_v - add) ? (max_v - (max_v % alignment)) : (bytes + add);
}

inline constexpr bool is_power_of_two_u32(std::uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

inline constexpr bool is_finite_positive(double v) noexcept {
    return v > 0.0 && v <= (std::numeric_limits<double>::max)();
}

inline constexpr bool is_valid_bandwidth_gbps(double v) noexcept {
    return v >= 1e-6 && v <= 1e6;
}

inline constexpr bool is_finite_nonneg(double v) noexcept {
    return v >= 0.0 && v <= (std::numeric_limits<double>::max)();
}

inline double sanitize_nonneg(double v, double fallback = 0.0) noexcept {
    const double f = sota_common::sanitize_finite_f64(v, fallback);
    return (f < 0.0) ? fallback : f;
}

}  // namespace zen5_iq_detail

struct Zen5CpuProfile {
    std::uint32_t physical_cores = sota_common::kZen5PhysicalCores;
    std::uint32_t logical_threads = 16u;
    std::uint32_t ccd_count = 1u;
    bool use_smt = false;
    bool has_native_avx512 = true;
    bool has_avx512_vnni = true;
    bool has_avx512_vbmi2 = true;
    std::uint64_t l2_bytes_per_core = 1ULL << 20;
    std::uint64_t safe_l2_micro_tile_bytes = 512ULL << 10;
    std::uint64_t l3_bytes_total = 32ULL << 20;
    double ddr5_bandwidth_gbps = 75.0;
    double odirect_read_bandwidth_gbps = 5.5;
    double pcie_transfer_bandwidth_gbps = 22.0;
    double sync_overhead_us = 12.0;
    std::uint32_t cache_line_bytes = sota_common::kZen5CacheLineBytes;
    std::uint32_t odirect_alignment_bytes = 4096u;
    std::uint32_t avx512_row_granularity = 16u;

    static constexpr Zen5CpuProfile ryzen7_9700x() noexcept { return Zen5CpuProfile{}; }

    constexpr bool is_valid() const noexcept {
        return physical_cores > 0u && logical_threads >= physical_cores && ccd_count > 0u &&
               l2_bytes_per_core > 0ULL && safe_l2_micro_tile_bytes > 0ULL &&
               safe_l2_micro_tile_bytes <= l2_bytes_per_core && l3_bytes_total > 0ULL &&
               zen5_iq_detail::is_power_of_two_u32(cache_line_bytes) && cache_line_bytes >= 64u &&
               zen5_iq_detail::is_power_of_two_u32(odirect_alignment_bytes) &&
               odirect_alignment_bytes >= cache_line_bytes && avx512_row_granularity > 0u &&
               zen5_iq_detail::is_valid_bandwidth_gbps(ddr5_bandwidth_gbps) &&
               zen5_iq_detail::is_valid_bandwidth_gbps(odirect_read_bandwidth_gbps) &&
               zen5_iq_detail::is_valid_bandwidth_gbps(pcie_transfer_bandwidth_gbps) &&
               zen5_iq_detail::is_finite_nonneg(sync_overhead_us);
    }

    constexpr std::uint64_t align_to_cache_line(std::uint64_t bytes) const noexcept {
        return zen5_iq_detail::align_up_u64(bytes, cache_line_bytes);
    }

    constexpr std::uint64_t align_to_odirect(std::uint64_t bytes) const noexcept {
        return zen5_iq_detail::align_up_u64(bytes, odirect_alignment_bytes);
    }
};

struct Zen5ThreadPartition {
    std::uint32_t total_active_threads = 0u;
    std::uint32_t stream_a_compute_cores = 0u;
    std::uint32_t stream_b_prefetch_cores = 0u;
    bool smt_enabled = false;
    bool single_ccd = true;
    std::vector<std::uint32_t> stream_a_core_ids;
    std::vector<std::uint32_t> stream_b_core_ids;

    bool is_zero_smt_valid(const Zen5CpuProfile& profile) const noexcept {
        return !smt_enabled && total_active_threads > 0u &&
               total_active_threads <= profile.physical_cores &&
               static_cast<std::uint64_t>(stream_a_compute_cores) + stream_b_prefetch_cores == total_active_threads &&
               stream_a_core_ids.size() == stream_a_compute_cores &&
               stream_b_core_ids.size() == stream_b_prefetch_cores;
    }
};

struct Zen5L2MicroTilePlan {
    bool valid = false;
    Zen5ColdQuantFormat quant_format = Zen5ColdQuantFormat::Iq3Xxs;
    std::uint32_t rows_per_micro_tile = 0u;
    std::uint32_t micro_tiles_per_projection = 0u;
    std::uint64_t weight_bytes_per_row = 0ULL;
    std::uint64_t tile_weight_bytes = 0ULL;
    std::uint64_t activation_bytes = 0ULL;
    std::uint64_t output_tile_bytes = 0ULL;
    std::uint64_t lut_scratch_bytes = 0ULL;
    std::uint64_t per_core_working_set_bytes = 0ULL;
    std::uint64_t safe_l2_budget_bytes = 0ULL;
    std::uint64_t expert_total_weight_bytes = 0ULL;
    bool fits_in_safe_l2 = false;
    bool fits_aggregate_in_l3 = false;
};

struct Zen5PrefetchDescriptor {
    std::uint32_t target_layer_index = 0u;
    std::uint32_t expert_slot_index = 0u;
    Zen5IoAccessMode access_mode = Zen5IoAccessMode::Disabled;
    std::uint64_t aligned_offset_bytes = 0ULL;
    std::uint64_t aligned_read_bytes = 0ULL;
    std::uint64_t write_bytes = 0ULL;
    bool is_read_only = true;
};

struct Zen5PrefetchPlan {
    std::uint32_t prefetch_core_id = 0u;
    bool has_dedicated_prefetch_core = false;
    Zen5IoAccessMode access_mode = Zen5IoAccessMode::Disabled;
    std::uint32_t predicted_next_layer_experts = 0u;
    std::uint64_t total_aligned_read_bytes = 0ULL;
    std::uint64_t total_write_bytes = 0ULL;
    bool zero_ssd_writes = true;
    double estimated_prefetch_time_us = 0.0;
    bool hides_behind_gpu_layer = true;
    std::vector<Zen5PrefetchDescriptor> descriptors;

    bool is_zero_ssd_pass() const noexcept {
        if (!zero_ssd_writes || total_write_bytes != 0ULL) return false;
        for (const auto& d : descriptors) {
            if (!d.is_read_only || d.write_bytes != 0ULL) return false;
        }
        return true;
    }
};

struct Zen5LayerWorkload {
    std::uint32_t layer_index = 0u;
    std::uint32_t hidden_dim = 4096u;
    std::uint32_t intermediate_dim = 1536u;
    std::uint32_t num_projections = 3u;
    std::uint32_t batch_tokens = 1u;
    std::uint32_t requested_cold_experts = 2u;
    std::uint32_t predicted_next_layer_cold_experts = 2u;
    Zen5ColdQuantFormat quant_format = Zen5ColdQuantFormat::Iq3Xxs;
    double rx7800xt_layer_time_us = 450.0;
    bool next_layer_in_ram = false;
    double slack_safety_factor = 1.0;
    std::uint64_t next_layer_base_offset_bytes = 0ULL;
};

struct Zen5DualStreamPlan {
    bool valid = false;
    bool feature_enabled = false;
    Zen5CpuProfile profile = Zen5CpuProfile::ryzen7_9700x();
    Zen5ThreadPartition threads{};
    Zen5L2MicroTilePlan l2_tile{};
    Zen5PrefetchPlan prefetch{};

    std::uint32_t requested_cold_experts = 0u;
    std::uint32_t scheduled_cold_experts = 0u;
    std::uint32_t capped_out_experts = 0u;

    double rx7800xt_layer_time_us = 0.0;
    double per_expert_mem_time_us = 0.0;
    double per_expert_compute_time_us = 0.0;
    double per_expert_time_us = 0.0;
    double pcie_xfer_time_us = 0.0;
    double zen5_compute_time_us = 0.0;
    double gpu_overlap_slack_us = 0.0;
    double gpu_stall_us = 0.0;
    double uncapped_zen5_time_us = 0.0;
    double uncapped_gpu_stall_us = 0.0;

    bool zero_gpu_stall() const noexcept {
        return std::isfinite(gpu_stall_us) && gpu_stall_us == 0.0 &&
               std::isfinite(zen5_compute_time_us) && std::isfinite(rx7800xt_layer_time_us) &&
               zen5_compute_time_us <= rx7800xt_layer_time_us + 1e-9;
    }

    bool is_zero_ssd_pass() const noexcept { return prefetch.is_zero_ssd_pass(); }
};

class Zen5DualStreamIqPlanner {
public:
    explicit Zen5DualStreamIqPlanner(Zen5CpuProfile profile = Zen5CpuProfile::ryzen7_9700x()) noexcept
        : profile_(sanitize_profile(profile)) {}

    const Zen5CpuProfile& profile() const noexcept { return profile_; }

    Zen5ThreadPartition build_thread_partition() const {
        Zen5ThreadPartition part{};
        part.smt_enabled = false;
        part.single_ccd = (profile_.ccd_count == 1u);
        const std::uint32_t phys = profile_.physical_cores;
        if (phys == 0u) return part;

        part.total_active_threads = phys;
        if (phys == 1u) {
            part.stream_a_compute_cores = 1u;
            part.stream_a_core_ids.push_back(0u);
        } else {
            part.stream_b_prefetch_cores = 1u;
            part.stream_a_compute_cores = phys - 1u;
            part.stream_a_core_ids.reserve(part.stream_a_compute_cores);
            for (std::uint32_t c = 0u; c < part.stream_a_compute_cores; ++c) {
                part.stream_a_core_ids.push_back(c);
            }
            part.stream_b_core_ids.push_back(phys - 1u);
        }
        return part;
    }

    Zen5L2MicroTilePlan plan_l2_micro_tiling(std::uint32_t hidden_dim,
                                             std::uint32_t intermediate_dim,
                                             std::uint32_t num_projections,
                                             std::uint32_t batch_tokens,
                                             Zen5ColdQuantFormat fmt) const noexcept {
        Zen5L2MicroTilePlan plan{};
        plan.quant_format = fmt;
        plan.safe_l2_budget_bytes = profile_.safe_l2_micro_tile_bytes;
        if (!profile_.is_valid() || hidden_dim == 0u || intermediate_dim == 0u ||
            num_projections == 0u || batch_tokens == 0u) {
            return plan;
        }

        const Zen5QuantSpec spec = zen5_quant_spec(fmt);
        const std::uint64_t k_dim = (std::max)(hidden_dim, intermediate_dim);
        const std::uint64_t blocks_per_row = zen5_iq_detail::ceil_div_u64(k_dim, spec.block_weights);
        const std::uint64_t aligned_row_bytes =
            profile_.align_to_cache_line(sota_common::saturating_mul_u64(blocks_per_row, spec.block_bytes));

        const std::uint64_t act_elems = sota_common::saturating_mul_u64(batch_tokens, k_dim);
        const std::uint64_t act_bytes =
            profile_.align_to_cache_line(sota_common::saturating_mul_u64(act_elems, 4ULL));
        const std::uint64_t lut_bytes = profile_.align_to_cache_line(spec.lut_scratch_bytes);
        const std::uint64_t fixed_overhead = sota_common::saturating_add_u64(act_bytes, lut_bytes);
        const std::uint64_t out_bytes_per_row = sota_common::saturating_mul_u64(batch_tokens, 4ULL);
        const std::uint64_t per_row_footprint =
            sota_common::saturating_add_u64(aligned_row_bytes, out_bytes_per_row);
        if (per_row_footprint == 0ULL) return plan;

        std::uint32_t rows_tile = 1u;
        if (fixed_overhead < profile_.safe_l2_micro_tile_bytes) {
            const std::uint64_t max_rows =
                (profile_.safe_l2_micro_tile_bytes - fixed_overhead) / per_row_footprint;
            const std::uint64_t clamped_rows = (std::min<std::uint64_t>)(max_rows, intermediate_dim);
            if (clamped_rows >= profile_.avx512_row_granularity) {
                const std::uint64_t gran = profile_.avx512_row_granularity;
                rows_tile = static_cast<std::uint32_t>((clamped_rows / gran) * gran);
            } else if (clamped_rows >= 1ULL) {
                rows_tile = static_cast<std::uint32_t>(clamped_rows);
            }
        }

        auto tile_ws = [&](std::uint32_t r, std::uint64_t& w_b, std::uint64_t& o_b) noexcept {
            w_b = profile_.align_to_cache_line(sota_common::saturating_mul_u64(r, aligned_row_bytes));
            o_b = profile_.align_to_cache_line(sota_common::saturating_mul_u64(r, out_bytes_per_row));
            return sota_common::saturating_add_u64(fixed_overhead, sota_common::saturating_add_u64(w_b, o_b));
        };

        std::uint64_t tile_w_bytes = 0ULL, tile_out_bytes = 0ULL;
        std::uint64_t working_set = tile_ws(rows_tile, tile_w_bytes, tile_out_bytes);
        if (working_set > profile_.safe_l2_micro_tile_bytes && rows_tile > 1u) {
            const std::uint32_t step =
                (rows_tile > profile_.avx512_row_granularity) ? profile_.avx512_row_granularity : 1u;
            rows_tile = (rows_tile > step) ? (rows_tile - step) : 1u;
            working_set = tile_ws(rows_tile, tile_w_bytes, tile_out_bytes);
        }

        const std::uint64_t weights_per_proj =
            sota_common::saturating_mul_u64(hidden_dim, intermediate_dim);
        const std::uint64_t blocks_per_proj =
            zen5_iq_detail::ceil_div_u64(weights_per_proj, spec.block_weights);
        const std::uint64_t bytes_per_proj =
            profile_.align_to_cache_line(sota_common::saturating_mul_u64(blocks_per_proj, spec.block_bytes));
        const std::uint64_t expert_bytes =
            sota_common::saturating_mul_u64(bytes_per_proj, num_projections);

        const std::uint64_t tiles_u64 = zen5_iq_detail::ceil_div_u64(intermediate_dim, rows_tile);
        const std::uint32_t compute_cores =
            (profile_.physical_cores > 1u) ? (profile_.physical_cores - 1u) : 1u;

        plan.valid = true;
        plan.rows_per_micro_tile = rows_tile;
        plan.micro_tiles_per_projection =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(
                tiles_u64, (std::numeric_limits<std::uint32_t>::max)()));
        plan.weight_bytes_per_row = aligned_row_bytes;
        plan.tile_weight_bytes = tile_w_bytes;
        plan.activation_bytes = act_bytes;
        plan.output_tile_bytes = tile_out_bytes;
        plan.lut_scratch_bytes = lut_bytes;
        plan.per_core_working_set_bytes = working_set;
        plan.expert_total_weight_bytes = expert_bytes;
        plan.fits_in_safe_l2 = (working_set <= profile_.safe_l2_micro_tile_bytes);
        plan.fits_aggregate_in_l3 =
            (sota_common::saturating_mul_u64(working_set, compute_cores) <= profile_.l3_bytes_total);
        return plan;
    }

    Zen5DualStreamPlan plan_layer(const Zen5LayerWorkload& workload) const {
        Zen5DualStreamPlan plan{};
        plan.feature_enabled = zen5_dualstream_iq_enabled();
        plan.profile = profile_;
        plan.threads = build_thread_partition();
        plan.requested_cold_experts = workload.requested_cold_experts;

        const bool gpu_time_valid =
            std::isfinite(workload.rx7800xt_layer_time_us) && workload.rx7800xt_layer_time_us >= 0.0;
        plan.rx7800xt_layer_time_us = gpu_time_valid ? workload.rx7800xt_layer_time_us : 0.0;

        if (!profile_.is_valid() || !gpu_time_valid ||
            workload.hidden_dim == 0u || workload.intermediate_dim == 0u ||
            workload.num_projections == 0u || workload.batch_tokens == 0u) {
            plan.capped_out_experts = workload.requested_cold_experts;
            plan.gpu_overlap_slack_us = plan.rx7800xt_layer_time_us;
            return plan;
        }

        plan.l2_tile = plan_l2_micro_tiling(workload.hidden_dim, workload.intermediate_dim,
                                            workload.num_projections, workload.batch_tokens,
                                            workload.quant_format);
        if (!plan.l2_tile.valid) {
            plan.capped_out_experts = workload.requested_cold_experts;
            return plan;
        }

        plan.prefetch = build_prefetch_plan(workload, plan.threads, plan.l2_tile,
                                            plan.rx7800xt_layer_time_us);

        double effective_ddr5_gbps = profile_.ddr5_bandwidth_gbps;
        if (plan.prefetch.predicted_next_layer_experts > 0u &&
            plan.prefetch.access_mode == Zen5IoAccessMode::ReadOnlyRamPrefetch) {
            effective_ddr5_gbps *= 0.875;
        }
        if (!plan.l2_tile.fits_in_safe_l2) effective_ddr5_gbps *= 0.65;

        const double mem_denom = effective_ddr5_gbps * 1000.0;
        const double mem_time_us =
            (mem_denom > 0.0 && std::isfinite(mem_denom))
                ? (static_cast<double>(plan.l2_tile.expert_total_weight_bytes) / mem_denom)
                : 0.0;
        const Zen5QuantSpec spec = zen5_quant_spec(workload.quant_format);
        const double total_flops = 2.0 * static_cast<double>(workload.batch_tokens) *
                                   static_cast<double>(workload.num_projections) *
                                   static_cast<double>(workload.hidden_dim) *
                                   static_cast<double>(workload.intermediate_dim);
        const double stream_a_gflops =
            static_cast<double>(plan.threads.stream_a_compute_cores) * spec.zen5_core_effective_gflops;
        const double compute_time_us =
            (stream_a_gflops > 0.0) ? (total_flops / (stream_a_gflops * 1000.0)) : 0.0;

        plan.per_expert_mem_time_us = zen5_iq_detail::sanitize_nonneg(mem_time_us);
        plan.per_expert_compute_time_us = zen5_iq_detail::sanitize_nonneg(compute_time_us);
        plan.per_expert_time_us = (std::max)(plan.per_expert_mem_time_us, plan.per_expert_compute_time_us);

        const std::uint64_t pcie_bytes = sota_common::saturating_mul_u64(
            4ULL, sota_common::saturating_mul_u64(workload.batch_tokens, workload.hidden_dim));
        plan.pcie_xfer_time_us = zen5_iq_detail::sanitize_nonneg(
            static_cast<double>(pcie_bytes) / (profile_.pcie_transfer_bandwidth_gbps * 1000.0));

        const double safety_factor =
            (std::isfinite(workload.slack_safety_factor) &&
             workload.slack_safety_factor > 0.0 && workload.slack_safety_factor <= 1.0)
                ? workload.slack_safety_factor
                : 1.0;
        const double effective_gpu_budget_us = plan.rx7800xt_layer_time_us * safety_factor;

        const auto estimate_zen5_us = [&](std::uint32_t k) -> double {
            return (k == 0u) ? 0.0
                             : (profile_.sync_overhead_us + plan.pcie_xfer_time_us +
                                static_cast<double>(k) * plan.per_expert_time_us);
        };

        plan.uncapped_zen5_time_us = estimate_zen5_us(workload.requested_cold_experts);
        plan.uncapped_gpu_stall_us =
            (std::max)(0.0, plan.uncapped_zen5_time_us - plan.rx7800xt_layer_time_us);

        std::uint32_t max_fitting = 0u;
        const double base_overhead_us = profile_.sync_overhead_us + plan.pcie_xfer_time_us;
        if (workload.requested_cold_experts > 0u && base_overhead_us <= effective_gpu_budget_us) {
            if (plan.per_expert_time_us <= 0.0) {
                max_fitting = workload.requested_cold_experts;
            } else {
                const double raw_k =
                    std::floor((effective_gpu_budget_us - base_overhead_us) / plan.per_expert_time_us);
                if (std::isfinite(raw_k) && raw_k >= 0.0) {
                    max_fitting = static_cast<std::uint32_t>(
                        (std::min<double>)(raw_k, static_cast<double>(workload.requested_cold_experts)));
                    while (max_fitting > 0u && estimate_zen5_us(max_fitting) > effective_gpu_budget_us) {
                        --max_fitting;
                    }
                }
            }
        }

        plan.scheduled_cold_experts = max_fitting;
        plan.capped_out_experts = workload.requested_cold_experts - max_fitting;
        plan.zen5_compute_time_us = estimate_zen5_us(plan.scheduled_cold_experts);
        plan.gpu_overlap_slack_us =
            (std::max)(0.0, plan.rx7800xt_layer_time_us - plan.zen5_compute_time_us);
        plan.valid = true;
        return plan;
    }

    Zen5DualStreamPlan plan_layer_if_enabled(const Zen5LayerWorkload& workload) const {
        if (!zen5_dualstream_iq_enabled()) {
            Zen5DualStreamPlan inactive{};
            inactive.valid = true;
            inactive.profile = profile_;
            inactive.threads = build_thread_partition();
            inactive.requested_cold_experts = workload.requested_cold_experts;
            inactive.capped_out_experts = workload.requested_cold_experts;
            inactive.rx7800xt_layer_time_us =
                zen5_iq_detail::sanitize_nonneg(workload.rx7800xt_layer_time_us);
            inactive.gpu_overlap_slack_us = inactive.rx7800xt_layer_time_us;
            return inactive;
        }
        return plan_layer(workload);
    }

private:
    Zen5CpuProfile profile_;

    static Zen5CpuProfile sanitize_profile(Zen5CpuProfile p) noexcept {
        p.use_smt = false;
        if (!std::isfinite(p.ddr5_bandwidth_gbps) || p.ddr5_bandwidth_gbps <= 0.0)
            p.ddr5_bandwidth_gbps = 75.0;
        if (!std::isfinite(p.odirect_read_bandwidth_gbps) || p.odirect_read_bandwidth_gbps <= 0.0)
            p.odirect_read_bandwidth_gbps = 5.5;
        if (!std::isfinite(p.pcie_transfer_bandwidth_gbps) || p.pcie_transfer_bandwidth_gbps <= 0.0)
            p.pcie_transfer_bandwidth_gbps = 22.0;
        if (!std::isfinite(p.sync_overhead_us) || p.sync_overhead_us < 0.0)
            p.sync_overhead_us = 12.0;
        return p;
    }

    Zen5PrefetchPlan build_prefetch_plan(const Zen5LayerWorkload& workload,
                                         const Zen5ThreadPartition& threads,
                                         const Zen5L2MicroTilePlan& tile,
                                         double gpu_layer_time_us) const {
        Zen5PrefetchPlan pf{};
        pf.has_dedicated_prefetch_core = (threads.stream_b_prefetch_cores > 0u);
        pf.prefetch_core_id = pf.has_dedicated_prefetch_core ? threads.stream_b_core_ids[0] : 0u;
        pf.predicted_next_layer_experts = workload.predicted_next_layer_cold_experts;

        if (workload.predicted_next_layer_cold_experts == 0u || tile.expert_total_weight_bytes == 0ULL) {
            return pf;
        }

        pf.access_mode = workload.next_layer_in_ram
                             ? Zen5IoAccessMode::ReadOnlyRamPrefetch
                             : Zen5IoAccessMode::ReadOnlyODirect;
        const bool is_odirect = (pf.access_mode == Zen5IoAccessMode::ReadOnlyODirect);
        const std::uint64_t per_expert_aligned =
            is_odirect ? profile_.align_to_odirect(tile.expert_total_weight_bytes)
                       : profile_.align_to_cache_line(tile.expert_total_weight_bytes);
        const std::uint64_t base_offset =
            is_odirect ? profile_.align_to_odirect(workload.next_layer_base_offset_bytes)
                       : profile_.align_to_cache_line(workload.next_layer_base_offset_bytes);

        constexpr std::uint32_t kMaxDescriptorCount = 1024u;
        const std::uint32_t desc_count =
            (std::min)(workload.predicted_next_layer_cold_experts, kMaxDescriptorCount);
        pf.descriptors.reserve(desc_count);

        const std::uint32_t next_layer =
            (workload.layer_index < (std::numeric_limits<std::uint32_t>::max)())
                ? (workload.layer_index + 1u)
                : workload.layer_index;
        const std::uint64_t align_bytes =
            is_odirect ? profile_.odirect_alignment_bytes : profile_.cache_line_bytes;
        const std::uint64_t max_u64 = (std::numeric_limits<std::uint64_t>::max)();
        const std::uint64_t max_aligned_offset =
            (align_bytes > 1ULL) ? (max_u64 - (max_u64 % align_bytes)) : max_u64;

        std::uint64_t cursor = base_offset;
        for (std::uint32_t i = 0u; i < desc_count; ++i) {
            pf.descriptors.push_back(Zen5PrefetchDescriptor{
                next_layer, i, pf.access_mode, cursor, per_expert_aligned, 0ULL, true});
            cursor = (cursor > max_aligned_offset - per_expert_aligned)
                         ? max_aligned_offset
                         : (cursor + per_expert_aligned);
        }

        pf.total_aligned_read_bytes = sota_common::saturating_mul_u64(
            per_expert_aligned, workload.predicted_next_layer_cold_experts);
        const double bw_gbps = is_odirect ? profile_.odirect_read_bandwidth_gbps
                                          : (profile_.ddr5_bandwidth_gbps * 0.125);
        const double pf_denom = bw_gbps * 1000.0;
        pf.estimated_prefetch_time_us = zen5_iq_detail::sanitize_nonneg(
            (pf_denom > 0.0 && std::isfinite(pf_denom))
                ? (static_cast<double>(pf.total_aligned_read_bytes) / pf_denom)
                : 0.0);
        pf.hides_behind_gpu_layer = (pf.estimated_prefetch_time_us <= gpu_layer_time_us);
        return pf;
    }
};


// Wave s11p76: Zen 5 AVX-512 VNNI invariant (VPDPBUSD present, VPDPBSSD strictly absent) & 48 KiB L1D gate.
using Zen5Wave5VnniBudget = ::strata::gfx1101::ext_wave5::Zen5VnniBudget;
static_assert(Zen5Wave5VnniBudget::kHasVpdpbusd && !Zen5Wave5VnniBudget::kHasVpdpbssd,
              "Zen 5 supports VPDPBUSD but strictly lacks VPDPBSSD");

inline constexpr std::size_t kZen5Wave5L1DBytes = Zen5Wave5VnniBudget::kL1DBytes;
inline constexpr std::size_t kZen5Wave5TargetTileL1DBytes = Zen5Wave5VnniBudget::kTargetTileBytes;
inline constexpr std::int32_t kZen5Wave5SignedShiftBias = Zen5Wave5VnniBudget::kSignedShiftBias;

[[nodiscard]] constexpr bool zen5_wave5_tile_fits_l1d(
    std::size_t weight_tile_bytes,
    std::size_t act_tile_bytes,
    std::size_t lut_bytes = 0u) noexcept {
    return Zen5Wave5VnniBudget::tile_fits_l1d(weight_tile_bytes, act_tile_bytes, lut_bytes);
}

}  // namespace strata::core
