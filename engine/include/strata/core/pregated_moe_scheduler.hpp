#pragma once
// KTransformers / Pre-Gated MoE / MoE-Infinity / SSD-LLaMA cross-layer expert prefetcher &
// heterogeneous GPU+CPU load balancer. Default OFF (STRATA_PREGATED_MOE_SCHED=1); 0-SSD PASS.

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvPregatedMoeSched = "STRATA_PREGATED_MOE_SCHED";

inline bool pregated_moe_sched_enabled() noexcept {
    return env_flag_enabled(kEnvPregatedMoeSched);
}

enum class ExecTarget : std::uint8_t {
    PrimaryGpu = 0,
    SecondaryGpu = 1,
    CpuZen5 = 2,
    PcieStreamToGpu = 3,
    NvmeReadOnlyStream = 4,
};

inline const char* exec_target_name(ExecTarget target) noexcept {
    switch (target) {
        case ExecTarget::PrimaryGpu:         return "PRIMARY_GPU_RX7800XT";
        case ExecTarget::SecondaryGpu:       return "SECONDARY_GPU_RTX3060";
        case ExecTarget::CpuZen5:            return "CPU_ZEN5_AVX512";
        case ExecTarget::PcieStreamToGpu:    return "PCIE_STREAM_TO_GPU";
        case ExecTarget::NvmeReadOnlyStream: return "NVME_READONLY_ODIRECT";
    }
    return "UNKNOWN";
}

enum class ExpertResidency : std::uint8_t {
    PrimaryGpuVram = 0,
    SecondaryGpuVram = 1,
    HostRamDdr5 = 2,
    NvmeColdReadOnly = 3,
};

namespace pregated_detail {

inline constexpr double kUnavailableLatencyUs = 1.0e12;
inline constexpr std::uint32_t kMaxSparseFanoutCap = 64u;

inline double clamp01(double v) noexcept {
    return std::isfinite(v) ? std::clamp(v, 0.0, 1.0) : 0.0;
}

inline double sanitize_nonneg(double v, double fallback = 0.0) noexcept {
    return (std::isfinite(v) && v >= 0.0) ? v : fallback;
}

inline double sanitize_positive(double v, double fallback) noexcept {
    return (std::isfinite(v) && v > 0.0) ? v : fallback;
}

inline double safe_transfer_us(std::uint64_t bytes, double bw_gbps) noexcept {
    if (bytes == 0u) return 0.0;
    if (!std::isfinite(bw_gbps) || bw_gbps <= 0.0) return kUnavailableLatencyUs;
    const double us = static_cast<double>(bytes) / (bw_gbps * 1.0e3);
    return std::isfinite(us) ? us : kUnavailableLatencyUs;
}

inline double safe_compute_us(double total_flops, double tflops) noexcept {
    if (std::isinf(total_flops) && total_flops > 0.0) return kUnavailableLatencyUs;
    if (!std::isfinite(total_flops) || total_flops <= 0.0) return 0.0;
    if (!std::isfinite(tflops) || tflops <= 0.0) return kUnavailableLatencyUs;
    const double us = total_flops / (tflops * 1.0e6);
    return std::isfinite(us) ? us : kUnavailableLatencyUs;
}

}  // namespace pregated_detail

struct PredictorConfig {
    std::uint32_t num_layers = 40u;
    std::uint32_t num_experts = 128u;
    std::uint32_t max_fanout = 8u;
    float ema_alpha = 0.25f;
    float locality_decay = 0.15f;
    float locality_weight = 0.15f;
};

struct PrefetchCandidate {
    std::uint32_t expert_id = 0u;
    float confidence = 0.0f;
    float markov_score = 0.0f;
    float locality_score = 0.0f;
};

class CrossLayerCoactivationPredictor {
public:
    struct SparseEdge {
        std::uint32_t next_expert = 0u;
        float score = 0.0f;
    };

    explicit CrossLayerCoactivationPredictor(PredictorConfig cfg = {})
        : num_layers_(cfg.num_layers),
          num_experts_(cfg.num_experts),
          max_fanout_(std::clamp(cfg.max_fanout == 0u ? 1u : cfg.max_fanout, 1u, pregated_detail::kMaxSparseFanoutCap)),
          ema_alpha_(sanitize_alpha(cfg.ema_alpha, 0.25f)),
          locality_decay_(sanitize_alpha(cfg.locality_decay, 0.15f)),
          locality_weight_(sota_common::clamp_finite_f32(cfg.locality_weight, 0.0f, 1.0f, 0.0f)) {
        decay_pow_[0] = 1.0f;
        const float factor = 1.0f - locality_decay_;
        for (std::size_t d = 1u; d < decay_pow_.size(); ++d) {
            decay_pow_[d] = decay_pow_[d - 1u] * factor;
        }

        std::uint64_t total_le_u64 = 0u;
        std::uint64_t total_rows_u64 = 0u;
        std::uint64_t total_edges_u64 = 0u;
        std::uint64_t ring_elems_u64 = 0u;
        const std::uint64_t transition_layers = (num_layers_ > 1u) ? (num_layers_ - 1u) : 0u;
        if (!sota_common::checked_mul_u64(num_layers_, num_experts_, total_le_u64) ||
            !sota_common::checked_mul_u64(transition_layers, num_experts_, total_rows_u64) ||
            !sota_common::checked_mul_u64(total_rows_u64, max_fanout_, total_edges_u64) ||
            !sota_common::checked_mul_u64(num_layers_, max_fanout_, ring_elems_u64)) {
            num_layers_ = 0u;
            num_experts_ = 0u;
            return;
        }

        edges_.assign(static_cast<std::size_t>(total_edges_u64), SparseEdge{});
        row_counts_.assign(static_cast<std::size_t>(total_rows_u64), 0u);
        locality_heat_.assign(static_cast<std::size_t>(total_le_u64), 0.0f);
        locality_last_step_.assign(static_cast<std::size_t>(total_le_u64), 0u);
        layer_step_.assign(num_layers_, 0u);
        hot_ring_.assign(static_cast<std::size_t>(ring_elems_u64), SparseEdge{});
        hot_ring_counts_.assign(num_layers_, 0u);
    }

    std::uint32_t num_layers() const noexcept { return num_layers_; }
    std::uint32_t num_experts() const noexcept { return num_experts_; }
    std::uint32_t max_fanout() const noexcept { return max_fanout_; }
    float ema_alpha() const noexcept { return ema_alpha_; }
    float locality_weight() const noexcept { return locality_weight_; }

    std::size_t memory_bytes() const noexcept {
        return edges_.capacity() * sizeof(SparseEdge) +
               row_counts_.capacity() * sizeof(std::uint8_t) +
               locality_heat_.capacity() * sizeof(float) +
               locality_last_step_.capacity() * sizeof(std::uint64_t) +
               layer_step_.capacity() * sizeof(std::uint64_t) +
               hot_ring_.capacity() * sizeof(SparseEdge) +
               hot_ring_counts_.capacity() * sizeof(std::uint8_t);
    }

    void reset_sequence_locality() noexcept {
        std::fill(locality_heat_.begin(), locality_heat_.end(), 0.0f);
        std::fill(locality_last_step_.begin(), locality_last_step_.end(), 0u);
        std::fill(layer_step_.begin(), layer_step_.end(), 0u);
        std::fill(hot_ring_counts_.begin(), hot_ring_counts_.end(), 0u);
    }

    void reset() noexcept {
        std::fill(row_counts_.begin(), row_counts_.end(), 0u);
        reset_sequence_locality();
    }

    void observe(std::uint32_t layer,
                 const std::vector<std::uint32_t>& current_experts,
                 const std::vector<std::uint32_t>& next_experts) {
        if (num_layers_ < 2u || num_experts_ == 0u || layer >= num_layers_ - 1u ||
            current_experts.empty() || next_experts.empty()) {
            return;
        }

        auto dedup_valid = [&](const std::vector<std::uint32_t>& src, std::vector<std::uint32_t>& dst) {
            dst.clear();
            for (std::uint32_t id : src) {
                if (id < num_experts_ && std::find(dst.begin(), dst.end(), id) == dst.end()) dst.push_back(id);
            }
        };
        dedup_valid(current_experts, scratch_cur_);
        dedup_valid(next_experts, scratch_next_);
        if (scratch_cur_.empty() || scratch_next_.empty()) return;

        const std::uint32_t next_layer = layer + 1u;
        const std::uint64_t next_step = ++layer_step_[next_layer];
        for (std::uint32_t nxt : scratch_next_) {
            update_hot_ring(next_layer, nxt, touch_locality_heat(next_layer, nxt, next_step), next_step);
        }

        const float keep = 1.0f - ema_alpha_;
        for (std::uint32_t cur : scratch_cur_) {
            const std::size_t row_idx = flat_index(layer, cur);
            const std::size_t base = row_idx * static_cast<std::size_t>(max_fanout_);
            std::uint8_t count = row_counts_[row_idx];
            for (std::uint8_t i = 0u; i < count; ++i) edges_[base + i].score *= keep;

            for (std::uint32_t nxt : scratch_next_) {
                bool found = false;
                for (std::uint8_t i = 0u; i < count; ++i) {
                    if (edges_[base + i].next_expert == nxt) {
                        edges_[base + i].score = sota_common::clamp_finite_f32(
                            edges_[base + i].score + ema_alpha_, 0.0f, 1.0f, 0.0f);
                        found = true;
                        break;
                    }
                }
                if (found) continue;
                if (count < max_fanout_) {
                    edges_[base + count++] = SparseEdge{nxt, ema_alpha_};
                } else {
                    std::uint8_t min_idx = 0u;
                    float min_score = edges_[base].score;
                    for (std::uint8_t i = 1u; i < count; ++i) {
                        if (edges_[base + i].score < min_score) {
                            min_score = edges_[base + i].score;
                            min_idx = i;
                        }
                    }
                    if (ema_alpha_ >= min_score) edges_[base + min_idx] = SparseEdge{nxt, ema_alpha_};
                }
            }
            row_counts_[row_idx] = count;
        }
    }

    std::vector<PrefetchCandidate> predict_next_layer(
        std::uint32_t layer,
        const std::vector<std::uint32_t>& current_experts,
        std::uint32_t top_k) const {
        std::vector<PrefetchCandidate> out;
        if (top_k == 0u || num_layers_ < 2u || num_experts_ == 0u || layer >= num_layers_ - 1u) return out;

        const std::uint32_t next_layer = layer + 1u;
        const std::uint64_t next_step = layer_step_[next_layer];

        struct Accum {
            std::uint32_t expert_id = 0u;
            float markov_sum = 0.0f;
        };
        std::vector<Accum> accums;
        const std::size_t fan = static_cast<std::size_t>(max_fanout_);
        const std::size_t max_exp = static_cast<std::size_t>(num_experts_);
        const std::size_t est = (fan == 0u || current_experts.size() >= max_exp / fan)
            ? max_exp
            : (std::min)(max_exp, (current_experts.size() + 1u) * fan);
        accums.reserve(est);

        std::uint32_t valid_cur_count = 0u;
        std::vector<std::uint32_t> seen_cur;
        seen_cur.reserve(current_experts.size());

        for (std::uint32_t cur : current_experts) {
            if (cur >= num_experts_ || std::find(seen_cur.begin(), seen_cur.end(), cur) != seen_cur.end()) continue;
            seen_cur.push_back(cur);
            ++valid_cur_count;

            const std::size_t row_idx = flat_index(layer, cur);
            const std::size_t base = row_idx * static_cast<std::size_t>(max_fanout_);
            const std::uint8_t count = row_counts_[row_idx];
            for (std::uint8_t i = 0u; i < count; ++i) {
                const SparseEdge& e = edges_[base + i];
                if (!std::isfinite(e.score) || e.score <= 0.0f) continue;
                bool merged = false;
                for (auto& a : accums) {
                    if (a.expert_id == e.next_expert) { a.markov_sum += e.score; merged = true; break; }
                }
                if (!merged) accums.push_back(Accum{e.next_expert, e.score});
            }
        }

        const std::size_t ring_base = static_cast<std::size_t>(next_layer) * static_cast<std::size_t>(max_fanout_);
        for (std::uint8_t i = 0u; i < hot_ring_counts_[next_layer]; ++i) {
            const std::uint32_t eid = hot_ring_[ring_base + i].next_expert;
            bool exists = false;
            for (const auto& a : accums) {
                if (a.expert_id == eid) { exists = true; break; }
            }
            if (!exists) accums.push_back(Accum{eid, 0.0f});
        }
        if (accums.empty()) return out;

        const float inv_cur = (valid_cur_count > 0u) ? (1.0f / static_cast<float>(valid_cur_count)) : 0.0f;
        const float markov_weight = 1.0f - locality_weight_;

        out.reserve(accums.size());
        for (const auto& a : accums) {
            const float markov_norm = sota_common::clamp_finite_f32(a.markov_sum * inv_cur, 0.0f, 1.0f, 0.0f);
            const float loc_heat = read_locality_heat(next_layer, a.expert_id, next_step);
            const float conf = sota_common::clamp_finite_f32(
                markov_weight * markov_norm + locality_weight_ * loc_heat, 0.0f, 1.0f, 0.0f);
            if (conf > 0.0f) out.push_back(PrefetchCandidate{a.expert_id, conf, markov_norm, loc_heat});
        }

        const std::size_t k = std::min<std::size_t>(top_k, out.size());
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                          [](const PrefetchCandidate& lhs, const PrefetchCandidate& rhs) noexcept {
                              return (lhs.confidence != rhs.confidence) ? (lhs.confidence > rhs.confidence)
                                                                        : (lhs.expert_id < rhs.expert_id);
                          });
        out.resize(k);
        return out;
    }

    std::uint8_t row_fanout(std::uint32_t layer, std::uint32_t expert_id) const noexcept {
        if (num_layers_ < 2u || layer >= num_layers_ - 1u || expert_id >= num_experts_) return 0u;
        return row_counts_[flat_index(layer, expert_id)];
    }

private:
    static float sanitize_alpha(float v, float fallback) noexcept {
        return (std::isfinite(v) && v > 0.0f && v <= 1.0f) ? v : fallback;
    }

    std::size_t flat_index(std::uint32_t layer, std::uint32_t expert_id) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(num_experts_) +
               static_cast<std::size_t>(expert_id);
    }

    float read_locality_heat(std::uint32_t layer, std::uint32_t expert_id, std::uint64_t current_step) const noexcept {
        const std::size_t idx = flat_index(layer, expert_id);
        const float raw = locality_heat_[idx];
        if (!std::isfinite(raw) || raw <= 0.0f) return 0.0f;
        const std::uint64_t last = locality_last_step_[idx];
        if (current_step <= last) return sota_common::clamp_finite_f32(raw, 0.0f, 1.0f, 0.0f);
        const std::uint64_t delta = current_step - last;
        if (delta > 64u) return 0.0f;
        return sota_common::clamp_finite_f32(raw * decay_pow_[static_cast<std::size_t>(delta)], 0.0f, 1.0f, 0.0f);
    }

    float touch_locality_heat(std::uint32_t layer, std::uint32_t expert_id, std::uint64_t current_step) noexcept {
        const float decayed = read_locality_heat(layer, expert_id, current_step);
        const float updated = sota_common::clamp_finite_f32(
            decayed * (1.0f - locality_decay_) + locality_decay_, 0.0f, 1.0f, 0.0f);
        const std::size_t idx = flat_index(layer, expert_id);
        locality_heat_[idx] = updated;
        locality_last_step_[idx] = current_step;
        return updated;
    }

    void update_hot_ring(std::uint32_t layer, std::uint32_t expert_id, float heat, std::uint64_t current_step) noexcept {
        const std::size_t base = static_cast<std::size_t>(layer) * static_cast<std::size_t>(max_fanout_);
        std::uint8_t count = hot_ring_counts_[layer];
        for (std::uint8_t i = 0u; i < count; ++i) {
            if (hot_ring_[base + i].next_expert == expert_id) {
                hot_ring_[base + i].score = heat;
                return;
            }
        }
        if (count < max_fanout_) {
            hot_ring_[base + count] = SparseEdge{expert_id, heat};
            hot_ring_counts_[layer] = static_cast<std::uint8_t>(count + 1u);
            return;
        }
        std::uint8_t min_idx = 0u;
        float min_val = read_locality_heat(layer, hot_ring_[base].next_expert, current_step);
        hot_ring_[base].score = min_val;
        for (std::uint8_t i = 1u; i < count; ++i) {
            const float cur_val = read_locality_heat(layer, hot_ring_[base + i].next_expert, current_step);
            hot_ring_[base + i].score = cur_val;
            if (cur_val < min_val) { min_val = cur_val; min_idx = i; }
        }
        if (heat >= min_val) hot_ring_[base + min_idx] = SparseEdge{expert_id, heat};
    }

    std::uint32_t num_layers_ = 0u;
    std::uint32_t num_experts_ = 0u;
    std::uint32_t max_fanout_ = 8u;
    float ema_alpha_ = 0.25f;
    float locality_decay_ = 0.15f;
    float locality_weight_ = 0.15f;
    std::array<float, 65> decay_pow_{};

    std::vector<SparseEdge> edges_;
    std::vector<std::uint8_t> row_counts_;
    std::vector<float> locality_heat_;
    std::vector<std::uint64_t> locality_last_step_;
    std::vector<std::uint64_t> layer_step_;
    std::vector<SparseEdge> hot_ring_;
    std::vector<std::uint8_t> hot_ring_counts_;
    std::vector<std::uint32_t> scratch_cur_;
    std::vector<std::uint32_t> scratch_next_;
};

struct HeteroHardwareProfile {
    double primary_gpu_physical_gib = 16.0;
    double primary_gpu_safe_vram_mib = opt::kRx7800XtSafeHipCapMiB;
    double primary_gpu_bw_gbps = 486.72;
    double primary_gpu_tflops = 35.0;
    double primary_gpu_launch_us = 15.0;
    double pcie_primary_bw_gbps = 26.0;

    bool has_secondary_gpu = false;
    double secondary_gpu_physical_gib = 12.0;
    double secondary_gpu_safe_vram_mib = 11264.0;
    double secondary_gpu_bw_gbps = 280.8;
    double secondary_gpu_tflops = 24.0;
    double secondary_gpu_launch_us = 18.0;
    double pcie_secondary_bw_gbps = 13.0;

    double cpu_ram_gib = 32.0;
    double cpu_ddr_bw_gbps = 68.0;
    double cpu_tflops = 1.0;
    double cpu_dispatch_us = 12.0;

    double nvme_read_bw_gbps = 5.5;
    double nvme_read_overhead_us = 45.0;
    bool nvme_write_allowed = false;

    double total_physical_vram_gib() const noexcept {
        return pregated_detail::sanitize_nonneg(primary_gpu_physical_gib) +
               (has_secondary_gpu ? pregated_detail::sanitize_nonneg(secondary_gpu_physical_gib) : 0.0);
    }

    double total_safe_vram_mib() const noexcept {
        return pregated_detail::sanitize_nonneg(primary_gpu_safe_vram_mib) +
               (has_secondary_gpu ? pregated_detail::sanitize_nonneg(secondary_gpu_safe_vram_mib) : 0.0);
    }

    static HeteroHardwareProfile rx7800xt_single_gpu() noexcept { return HeteroHardwareProfile{}; }

    static HeteroHardwareProfile rx7800xt_plus_rtx3060_dual_gpu() noexcept {
        HeteroHardwareProfile p{};
        p.has_secondary_gpu = true;
        return p;
    }
};

struct ExpertPlacementRequest {
    std::uint32_t layer = 0u;
    std::uint32_t expert_id = 0u;
    ExpertResidency residency = ExpertResidency::HostRamDdr5;
    std::uint64_t expert_bytes = 16ULL << 20;
    double bytes_per_param = 0.5625;
    double explicit_flops_per_token = 0.0;
    std::uint32_t batch_tokens = 1u;
    double prefetch_overlap_ratio = 0.0;
    double lookahead_confidence = 0.0;
};

struct ExpertPlacementDecision {
    std::uint32_t layer = 0u;
    std::uint32_t expert_id = 0u;
    ExecTarget target = ExecTarget::CpuZen5;

    double estimated_us = 0.0;
    double cpu_compute_us = 0.0;
    double pcie_transfer_us = 0.0;
    double gpu_compute_us = 0.0;
    double nvme_read_us = 0.0;

    bool ssd_write_issued = false;
    bool read_only_odirect_hint = false;
    bool used_secondary_gpu = false;
};

struct LayerSchedulePlan {
    std::vector<ExpertPlacementDecision> decisions;
    std::uint32_t primary_gpu_count = 0u;
    std::uint32_t secondary_gpu_count = 0u;
    std::uint32_t cpu_zen5_count = 0u;
    std::uint32_t pcie_stream_count = 0u;
    std::uint32_t nvme_readonly_count = 0u;
    std::uint32_t total_ssd_writes = 0u;
    double sum_estimated_us = 0.0;
    double max_expert_us = 0.0;
};

class HeteroExpertPlacementPlanner {
public:
    explicit HeteroExpertPlacementPlanner(
        HeteroHardwareProfile profile = HeteroHardwareProfile::rx7800xt_single_gpu()) noexcept
        : profile_(profile) {
        profile_.nvme_write_allowed = false;
    }

    const HeteroHardwareProfile& profile() const noexcept { return profile_; }

    ExpertPlacementDecision plan_expert(const ExpertPlacementRequest& req,
                                        bool disable_prefetch = false) const noexcept {
        ExpertPlacementDecision d{};
        d.layer = req.layer;
        d.expert_id = req.expert_id;
        d.ssd_write_issued = false;

        if (req.batch_tokens == 0u) {
            if (req.residency == ExpertResidency::PrimaryGpuVram) {
                d.target = ExecTarget::PrimaryGpu;
            } else if (req.residency == ExpertResidency::SecondaryGpuVram && profile_.has_secondary_gpu) {
                d.target = ExecTarget::SecondaryGpu;
                d.used_secondary_gpu = true;
            } else if (req.residency == ExpertResidency::NvmeColdReadOnly) {
                d.target = ExecTarget::NvmeReadOnlyStream;
                d.read_only_odirect_hint = true;
            } else {
                d.target = ExecTarget::CpuZen5;
            }
            return d;
        }

        const double total_flops = compute_flops_per_token(req) * static_cast<double>(req.batch_tokens);
        const double overlap = disable_prefetch ? 0.0 : pregated_detail::clamp01(req.prefetch_overlap_ratio);

        const double primary_gpu_us = estimate_device_us(
            req.expert_bytes, total_flops,
            profile_.primary_gpu_bw_gbps, profile_.primary_gpu_tflops, profile_.primary_gpu_launch_us);
        const double secondary_gpu_us = profile_.has_secondary_gpu
            ? estimate_device_us(req.expert_bytes, total_flops,
                                 profile_.secondary_gpu_bw_gbps, profile_.secondary_gpu_tflops, profile_.secondary_gpu_launch_us)
            : pregated_detail::kUnavailableLatencyUs;
        const double cpu_us = estimate_device_us(
            req.expert_bytes, total_flops,
            profile_.cpu_ddr_bw_gbps, profile_.cpu_tflops, profile_.cpu_dispatch_us);

        const double raw_pcie_us = pregated_detail::safe_transfer_us(req.expert_bytes, profile_.pcie_primary_bw_gbps);
        const double exposed_pcie_us = (raw_pcie_us >= pregated_detail::kUnavailableLatencyUs)
            ? pregated_detail::kUnavailableLatencyUs
            : raw_pcie_us * (1.0 - overlap);

        d.cpu_compute_us = cpu_us;
        d.gpu_compute_us = primary_gpu_us;
        d.pcie_transfer_us = exposed_pcie_us;

        switch (req.residency) {
            case ExpertResidency::PrimaryGpuVram:
                d.target = ExecTarget::PrimaryGpu;
                d.pcie_transfer_us = 0.0;
                d.estimated_us = primary_gpu_us;
                return d;

            case ExpertResidency::SecondaryGpuVram:
                if (profile_.has_secondary_gpu && secondary_gpu_us < pregated_detail::kUnavailableLatencyUs) {
                    d.target = ExecTarget::SecondaryGpu;
                    d.gpu_compute_us = secondary_gpu_us;
                    d.pcie_transfer_us = 0.0;
                    d.estimated_us = secondary_gpu_us;
                    d.used_secondary_gpu = true;
                    return d;
                }
                break;

            case ExpertResidency::NvmeColdReadOnly: {
                const double raw_nvme_us = pregated_detail::safe_transfer_us(req.expert_bytes, profile_.nvme_read_bw_gbps);
                const double exposed_nvme_us = (raw_nvme_us >= pregated_detail::kUnavailableLatencyUs)
                    ? pregated_detail::kUnavailableLatencyUs
                    : safe_add_latency(raw_nvme_us * (1.0 - overlap), pregated_detail::sanitize_nonneg(profile_.nvme_read_overhead_us));
                const double downstream_us = (std::min)(cpu_us, safe_add_latency(exposed_pcie_us, primary_gpu_us));
                d.target = ExecTarget::NvmeReadOnlyStream;
                d.nvme_read_us = exposed_nvme_us;
                d.read_only_odirect_hint = true;
                d.estimated_us = safe_add_latency(exposed_nvme_us, downstream_us);
                return d;
            }

            case ExpertResidency::HostRamDdr5:
                break;
        }

        const double pcie_plus_gpu_us = safe_add_latency(exposed_pcie_us, primary_gpu_us);
        if (cpu_us < pcie_plus_gpu_us || pcie_plus_gpu_us >= pregated_detail::kUnavailableLatencyUs) {
            d.target = ExecTarget::CpuZen5;
            d.estimated_us = cpu_us;
        } else {
            d.target = ExecTarget::PcieStreamToGpu;
            d.estimated_us = pcie_plus_gpu_us;
        }
        return d;
    }

    LayerSchedulePlan plan_layer(const std::vector<ExpertPlacementRequest>& requests,
                                 bool disable_prefetch = false) const {
        LayerSchedulePlan plan{};
        plan.decisions.reserve(requests.size());
        for (const auto& req : requests) {
            const ExpertPlacementDecision d = plan_expert(req, disable_prefetch);
            switch (d.target) {
                case ExecTarget::PrimaryGpu:         ++plan.primary_gpu_count; break;
                case ExecTarget::SecondaryGpu:       ++plan.secondary_gpu_count; break;
                case ExecTarget::CpuZen5:            ++plan.cpu_zen5_count; break;
                case ExecTarget::PcieStreamToGpu:    ++plan.pcie_stream_count; break;
                case ExecTarget::NvmeReadOnlyStream: ++plan.nvme_readonly_count; break;
            }
            if (d.ssd_write_issued) ++plan.total_ssd_writes;
            plan.sum_estimated_us += d.estimated_us;
            plan.max_expert_us = (std::max)(plan.max_expert_us, d.estimated_us);
            plan.decisions.push_back(d);
        }
        return plan;
    }

private:
    static double compute_flops_per_token(const ExpertPlacementRequest& req) noexcept {
        if (std::isfinite(req.explicit_flops_per_token) && req.explicit_flops_per_token > 0.0) {
            return req.explicit_flops_per_token;
        }
        if (req.expert_bytes == 0u) return 0.0;
        return 2.0 * (static_cast<double>(req.expert_bytes) / pregated_detail::sanitize_positive(req.bytes_per_param, 0.5625));
    }

    static double estimate_device_us(std::uint64_t expert_bytes, double total_flops,
                                     double bw_gbps, double tflops, double overhead_us) noexcept {
        const double mem_us = pregated_detail::safe_transfer_us(expert_bytes, bw_gbps);
        const double cmp_us = pregated_detail::safe_compute_us(total_flops, tflops);
        if (mem_us >= pregated_detail::kUnavailableLatencyUs || cmp_us >= pregated_detail::kUnavailableLatencyUs) {
            return pregated_detail::kUnavailableLatencyUs;
        }
        return (std::max)(mem_us, cmp_us) + pregated_detail::sanitize_nonneg(overhead_us);
    }

    static double safe_add_latency(double a, double b) noexcept {
        if (a >= pregated_detail::kUnavailableLatencyUs || b >= pregated_detail::kUnavailableLatencyUs) {
            return pregated_detail::kUnavailableLatencyUs;
        }
        const double s = a + b;
        return std::isfinite(s) ? (std::min)(s, pregated_detail::kUnavailableLatencyUs)
                                : pregated_detail::kUnavailableLatencyUs;
    }

    HeteroHardwareProfile profile_;
};

class PregatedMoeScheduler {
public:
    explicit PregatedMoeScheduler(
        PredictorConfig predictor_cfg = {},
        HeteroHardwareProfile hw_profile = HeteroHardwareProfile::rx7800xt_single_gpu())
        : predictor_(predictor_cfg), planner_(hw_profile) {}

    bool is_enabled() const noexcept { return pregated_moe_sched_enabled(); }
    const CrossLayerCoactivationPredictor& predictor() const noexcept { return predictor_; }
    CrossLayerCoactivationPredictor& predictor() noexcept { return predictor_; }
    const HeteroExpertPlacementPlanner& planner() const noexcept { return planner_; }

    void observe_transition(std::uint32_t layer,
                            const std::vector<std::uint32_t>& current_experts,
                            const std::vector<std::uint32_t>& next_experts) {
        if (is_enabled()) predictor_.observe(layer, current_experts, next_experts);
    }

    std::vector<PrefetchCandidate> predict_prefetch(
        std::uint32_t layer,
        const std::vector<std::uint32_t>& current_experts,
        std::uint32_t top_k) const {
        return is_enabled() ? predictor_.predict_next_layer(layer, current_experts, top_k)
                            : std::vector<PrefetchCandidate>{};
    }

    LayerSchedulePlan schedule_layer(const std::vector<ExpertPlacementRequest>& requests) const {
        return planner_.plan_layer(requests, /*disable_prefetch=*/!is_enabled());
    }

private:
    CrossLayerCoactivationPredictor predictor_;
    HeteroExpertPlacementPlanner planner_;
};

}  // namespace strata::core
