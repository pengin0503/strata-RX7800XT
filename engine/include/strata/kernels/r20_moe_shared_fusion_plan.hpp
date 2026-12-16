#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strata::kernels::r20 {

// ============================================================================
// gfx1101 (AMD Radeon RX 7800 XT, RDNA 3, Wave32) Hardware Specification
// ============================================================================
struct Gfx1101ArchSpec {
    static constexpr uint32_t kComputeUnits = 60;
    static constexpr uint32_t kSimdsPerCu = 2;
    static constexpr uint32_t kWaveSize = 32;
    static constexpr uint32_t kVgprsPerSimd = 1536;
    static constexpr uint32_t kVgprAllocGranularity = 24;
    static constexpr uint32_t kMaxVgprsPerWave = 256;
    static constexpr uint32_t kMaxWavesPerSimd = 16;
    static constexpr uint32_t kMaxWavesPerCu = kMaxWavesPerSimd * kSimdsPerCu;
    static constexpr uint32_t kLdsBytesPerCu = 65536;          // 64 KiB
    static constexpr uint64_t kMallBytes = 64ULL * 1024 * 1024; // 64 MiB
    static constexpr size_t kLdsAlignmentBytes = 16;            // 128-bit ds_read/write_b128
};

// ============================================================================
// alignas(16) LDS Staging Contract (audit_shared_align.py P0=0 P1=0 P2=0)
// ============================================================================
// Guarantees 16-byte aligned LDS layout for Wave32 vectorized epilogue staging
// of routing weights (top-8) and 4-wide FP32 accumulator tiles.
struct alignas(16) MoeSharedFusionLdsTile {
    static constexpr uint32_t kMaxTopK = 8;
    static constexpr uint32_t kWaveTileFloats = 32 * 4; // 128 floats = 512 bytes

    alignas(16) std::array<float, kMaxTopK> routing_weights{};
    alignas(16) std::array<float, kWaveTileFloats> epilogue_stage{};
};

static_assert(alignof(MoeSharedFusionLdsTile) >= Gfx1101ArchSpec::kLdsAlignmentBytes,
              "MoeSharedFusionLdsTile must satisfy 16-byte LDS alignment contract");
static_assert(sizeof(MoeSharedFusionLdsTile) % Gfx1101ArchSpec::kLdsAlignmentBytes == 0,
              "MoeSharedFusionLdsTile size must be a multiple of 16 bytes");
static_assert(offsetof(MoeSharedFusionLdsTile, routing_weights) % 16 == 0,
              "routing_weights must be 16-byte aligned");
static_assert(offsetof(MoeSharedFusionLdsTile, epilogue_stage) % 16 == 0,
              "epilogue_stage must be 16-byte aligned");

// ============================================================================
// Explicit Opt-In Configuration (Default-OFF, no implicit env lookups)
// ============================================================================
struct MoeSharedFusionConfig {
    // Hard invariant: opt-in default-OFF until physical RX 7800 XT A/B passes.
    bool enabled = false;

    // gfx1101 Wave32 VGPR / occupancy guardrails.
    uint32_t max_vgprs_per_wave_budget = 192; // 1536 / 192 = 8 waves/SIMD32 (50% occupancy)
    uint32_t min_waves_per_simd = 8;
    uint32_t max_lds_bytes_per_workgroup = Gfx1101ArchSpec::kLdsBytesPerCu;
    bool forbid_scratch_spills = true;
    bool enforce_r18_critical_path_rule = true;
};

// ============================================================================
// Workload & Register-Pressure Descriptors
// ============================================================================
struct MoeSharedLayerWorkload {
    uint32_t num_layers = 40;
    uint32_t hidden_dim = 4096;
    uint32_t top_k = 8;
    uint32_t batch_tokens = 1;
    uint32_t activation_elem_bytes = 4; // FP32 exact intermediate buffer width
    uint64_t shared_expert_weight_bytes_per_token = 133860000ULL; // 133.86 MB/token
};

struct KernelResourceEstimate {
    uint32_t base_shared_vgprs = 96;
    uint32_t extra_fusion_vgprs = 32;
    uint32_t projected_scratch_spill_bytes = 0;
    uint32_t projected_lds_bytes = static_cast<uint32_t>(sizeof(MoeSharedFusionLdsTile));
    uint32_t waves_per_workgroup = 4; // 128 threads = 4 Wave32s
    uint32_t critical_path_launches_removed_per_layer = 2; // 3 -> 1
};

// ============================================================================
// Planner Decision & Accounting Output
// ============================================================================
enum class FusionDecision : uint8_t {
    ApprovedFused = 0,
    DisabledByConfig = 1,
    RejectedScratchSpill = 2,
    RejectedVgprBudget = 3,
    RejectedOccupancyFloor = 4,
    RejectedLdsContract = 5,
    RejectedR18NoCriticalPathGain = 6,
    RejectedInvalidWorkload = 7,
};

struct FusionAccounting {
    uint32_t num_layers = 0;
    uint32_t unfused_launches_total = 0;
    uint32_t fused_launches_total = 0;
    uint32_t eliminated_launches_total = 0;

    uint32_t unfused_barriers_total = 0;
    uint32_t fused_barriers_total = 0;
    uint32_t eliminated_barriers_total = 0;

    uint32_t eliminated_shared_to_combine_boundaries = 0;
    uint32_t eliminated_combine_to_residual_boundaries = 0;

    // Logical intermediate activation traffic eliminated (write + read of
    // shared_out and routed_combined across all layers).
    uint64_t unfused_intermediate_bytes_per_layer = 0;
    uint64_t eliminated_intermediate_bytes_total = 0;

    // Total epilogue logical activation I/O per token across all layers
    // (routed_outs[K] + weights[K] + residual_in + residual_out + intermediates).
    uint64_t unfused_epilogue_io_bytes_total = 0;
    uint64_t fused_epilogue_io_bytes_total = 0;
    uint64_t shared_expert_weight_bytes_per_token = 0;
};

struct MoeSharedFusionPlan {
    FusionDecision decision = FusionDecision::DisabledByConfig;
    bool fuse_enabled = false;

    uint32_t base_aligned_vgprs = 0;
    uint32_t fused_raw_vgprs = 0;
    uint32_t fused_aligned_vgprs = 0;
    uint32_t base_waves_per_simd = 0;
    uint32_t fused_waves_per_simd = 0;
    uint32_t fused_waves_per_cu = 0;
    uint32_t projected_scratch_spill_bytes = 0;
    uint32_t projected_lds_bytes = 0;

    FusionAccounting accounting{};
};

[[nodiscard]] constexpr uint32_t round_up_vgprs_gfx1101(uint32_t vgprs) noexcept {
    if (vgprs == 0) {
        return Gfx1101ArchSpec::kVgprAllocGranularity;
    }
    const uint32_t g = Gfx1101ArchSpec::kVgprAllocGranularity;
    return ((vgprs + g - 1U) / g) * g;
}

[[nodiscard]] constexpr uint32_t compute_waves_per_simd_gfx1101(uint32_t raw_vgprs) noexcept {
    if (raw_vgprs > Gfx1101ArchSpec::kMaxVgprsPerWave) {
        return 0;
    }
    const uint32_t aligned = round_up_vgprs_gfx1101(raw_vgprs);
    const uint32_t by_vgpr = Gfx1101ArchSpec::kVgprsPerSimd / aligned;
    return std::min(Gfx1101ArchSpec::kMaxWavesPerSimd, by_vgpr);
}

[[nodiscard]] constexpr FusionAccounting compute_fusion_accounting(
    const MoeSharedLayerWorkload& workload,
    bool fused) noexcept {
    FusionAccounting acc{};
    acc.num_layers = workload.num_layers;
    acc.shared_expert_weight_bytes_per_token = workload.shared_expert_weight_bytes_per_token;

    // Unfused baseline: 3 kernels/layer (Shared Expert down-proj, Routed MoE
    // top-K combine, Residual Add) with 2 inter-kernel barriers/layer.
    constexpr uint32_t kUnfusedLaunchesPerLayer = 3;
    constexpr uint32_t kFusedLaunchesPerLayer = 1;
    constexpr uint32_t kUnfusedBarriersPerLayer = 2;

    acc.unfused_launches_total = kUnfusedLaunchesPerLayer * workload.num_layers;
    acc.unfused_barriers_total = kUnfusedBarriersPerLayer * workload.num_layers;

    const uint64_t vec_bytes =
        static_cast<uint64_t>(workload.batch_tokens) *
        static_cast<uint64_t>(workload.hidden_dim) *
        static_cast<uint64_t>(workload.activation_elem_bytes);

    // Intermediate roundtrips per layer:
    //   1) shared_out:      write (Kernel 1) + read (Kernel 3) = 2 * vec_bytes
    //   2) routed_combined: write (Kernel 2) + read (Kernel 3) = 2 * vec_bytes
    acc.unfused_intermediate_bytes_per_layer = 4ULL * vec_bytes;

    // Mandatory epilogue I/O per layer (present in both unfused and fused):
    //   reads:  routed_outs[top_k] (top_k * vec_bytes) +
    //           routing_weights[top_k] (batch_tokens * top_k * 4) +
    //           residual_in (vec_bytes)
    //   writes: residual_out (vec_bytes)
    const uint64_t weights_bytes =
        static_cast<uint64_t>(workload.batch_tokens) *
        static_cast<uint64_t>(workload.top_k) * sizeof(float);
    const uint64_t mandatory_io_per_layer =
        (static_cast<uint64_t>(workload.top_k) + 2ULL) * vec_bytes + weights_bytes;

    acc.unfused_epilogue_io_bytes_total =
        (mandatory_io_per_layer + acc.unfused_intermediate_bytes_per_layer) *
        static_cast<uint64_t>(workload.num_layers);

    if (fused) {
        acc.fused_launches_total = kFusedLaunchesPerLayer * workload.num_layers;
        acc.eliminated_launches_total = acc.unfused_launches_total - acc.fused_launches_total;

        acc.fused_barriers_total = 0;
        acc.eliminated_barriers_total = acc.unfused_barriers_total;
        acc.eliminated_shared_to_combine_boundaries = workload.num_layers;
        acc.eliminated_combine_to_residual_boundaries = workload.num_layers;

        acc.eliminated_intermediate_bytes_total =
            acc.unfused_intermediate_bytes_per_layer * static_cast<uint64_t>(workload.num_layers);
        acc.fused_epilogue_io_bytes_total =
            mandatory_io_per_layer * static_cast<uint64_t>(workload.num_layers);
    } else {
        acc.fused_launches_total = acc.unfused_launches_total;
        acc.eliminated_launches_total = 0;

        acc.fused_barriers_total = acc.unfused_barriers_total;
        acc.eliminated_barriers_total = 0;
        acc.eliminated_shared_to_combine_boundaries = 0;
        acc.eliminated_combine_to_residual_boundaries = 0;

        acc.eliminated_intermediate_bytes_total = 0;
        acc.fused_epilogue_io_bytes_total = acc.unfused_epilogue_io_bytes_total;
    }

    return acc;
}

// ============================================================================
// Exact Epilogue Fusion Planner with gfx1101 VGPR / Occupancy / Spill Guard
// ============================================================================
[[nodiscard]] constexpr MoeSharedFusionPlan plan_moe_shared_fusion(
    const MoeSharedFusionConfig& config,
    const MoeSharedLayerWorkload& workload,
    const KernelResourceEstimate& estimate) noexcept {
    MoeSharedFusionPlan plan{};
    plan.projected_scratch_spill_bytes = estimate.projected_scratch_spill_bytes;
    plan.projected_lds_bytes = estimate.projected_lds_bytes;
    plan.base_aligned_vgprs = round_up_vgprs_gfx1101(estimate.base_shared_vgprs);
    plan.fused_raw_vgprs = estimate.base_shared_vgprs + estimate.extra_fusion_vgprs;
    plan.fused_aligned_vgprs = round_up_vgprs_gfx1101(plan.fused_raw_vgprs);
    plan.base_waves_per_simd = compute_waves_per_simd_gfx1101(estimate.base_shared_vgprs);
    plan.fused_waves_per_simd = compute_waves_per_simd_gfx1101(plan.fused_raw_vgprs);

    auto finalize_rejected = [&](FusionDecision reason) noexcept {
        plan.decision = reason;
        plan.fuse_enabled = false;
        plan.accounting = compute_fusion_accounting(workload, /*fused=*/false);
        return plan;
    };

    if (!config.enabled) {
        return finalize_rejected(FusionDecision::DisabledByConfig);
    }

    if (workload.num_layers == 0 || workload.hidden_dim == 0 || workload.top_k == 0 ||
        workload.top_k > MoeSharedFusionLdsTile::kMaxTopK || workload.batch_tokens == 0 ||
        workload.activation_elem_bytes == 0 || estimate.waves_per_workgroup == 0) {
        return finalize_rejected(FusionDecision::RejectedInvalidWorkload);
    }

    // Guard 1: Zero scratch spills allowed (R18 / gfx1101 spill cliff).
    if (config.forbid_scratch_spills && estimate.projected_scratch_spill_bytes > 0) {
        return finalize_rejected(FusionDecision::RejectedScratchSpill);
    }

    // Guard 2: R18 rule — "A fusion that raises register pressure without
    // removing critical-path work is not an improvement."
    if (config.enforce_r18_critical_path_rule &&
        estimate.extra_fusion_vgprs > 0 &&
        estimate.critical_path_launches_removed_per_layer == 0) {
        return finalize_rejected(FusionDecision::RejectedR18NoCriticalPathGain);
    }

    // Guard 3: LDS 16-byte alignment & per-CU capacity contract.
    if ((estimate.projected_lds_bytes % Gfx1101ArchSpec::kLdsAlignmentBytes) != 0 ||
        estimate.projected_lds_bytes > config.max_lds_bytes_per_workgroup ||
        estimate.projected_lds_bytes > Gfx1101ArchSpec::kLdsBytesPerCu) {
        return finalize_rejected(FusionDecision::RejectedLdsContract);
    }

    // Guard 4: Hard hardware & configured VGPR ceiling.
    if (plan.fused_raw_vgprs > Gfx1101ArchSpec::kMaxVgprsPerWave ||
        plan.fused_aligned_vgprs > config.max_vgprs_per_wave_budget) {
        return finalize_rejected(FusionDecision::RejectedVgprBudget);
    }

    // Guard 5: Wave32 occupancy floor (combining VGPR and LDS limits).
    uint32_t max_waves_cu_by_lds = Gfx1101ArchSpec::kMaxWavesPerCu;
    if (estimate.projected_lds_bytes > 0) {
        const uint32_t wgs_per_cu =
            Gfx1101ArchSpec::kLdsBytesPerCu / estimate.projected_lds_bytes;
        max_waves_cu_by_lds = wgs_per_cu * estimate.waves_per_workgroup;
    }
    const uint32_t waves_cu_by_vgpr = plan.fused_waves_per_simd * Gfx1101ArchSpec::kSimdsPerCu;
    plan.fused_waves_per_cu =
        std::min({Gfx1101ArchSpec::kMaxWavesPerCu, waves_cu_by_vgpr, max_waves_cu_by_lds});

    const uint32_t effective_waves_per_simd =
        plan.fused_waves_per_cu / Gfx1101ArchSpec::kSimdsPerCu;
    if (plan.fused_waves_per_simd < config.min_waves_per_simd ||
        effective_waves_per_simd < config.min_waves_per_simd) {
        return finalize_rejected(FusionDecision::RejectedOccupancyFloor);
    }

    plan.decision = FusionDecision::ApprovedFused;
    plan.fuse_enabled = true;
    plan.accounting = compute_fusion_accounting(workload, /*fused=*/true);
    return plan;
}

// ============================================================================
// Reference Numerical Evaluators (Bit-Exact FP32 Parity, Delta-KLD = 0.0)
// ============================================================================
// Canonical FP32 accumulation order shared by both unfused 3-kernel baseline
// and fused single-pass epilogue:
//   routed_sum[h] = fma(w[K-1], routed[K-1, h], ... fma(w[0], routed[0, h], 0.0f))
//   out[h]        = (residual_in[h] + shared_out[h]) + routed_sum[h]
//
// Using explicit std::fmaf in strict ascending expert index order [0, top_k)
// guarantees identical IEEE-754 rounding on both host CPU and gfx1101 v_fma_f32,
// independent of compiler -ffp-contract settings.

inline void eval_unfused_3kernel_baseline_fp32(
    std::span<const float> shared_out,
    std::span<const float> routed_expert_outs, // row-major [top_k][hidden_dim]
    std::span<const float> routing_weights,    // [top_k]
    std::span<const float> residual_in,
    std::span<float> scratch_shared_buf,       // Kernel 1 -> Kernel 3 global buffer
    std::span<float> scratch_routed_buf,       // Kernel 2 -> Kernel 3 global buffer
    std::span<float> residual_out) noexcept {
    const size_t H = residual_in.size();
    const size_t K = routing_weights.size();

    // Kernel 1: Shared Expert down-proj epilogue materializes shared_out to global memory.
    for (size_t h = 0; h < H; ++h) {
        scratch_shared_buf[h] = shared_out[h];
    }

    // --- Pipeline Barrier 1 (Shared Expert -> Routed Combine / Residual) ---

    // Kernel 2: Routed MoE weighted top-K combine materializes routed_combined to global memory.
    for (size_t h = 0; h < H; ++h) {
        float acc = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            acc = std::fmaf(routing_weights[k], routed_expert_outs[k * H + h], acc);
        }
        scratch_routed_buf[h] = acc;
    }

    // --- Pipeline Barrier 2 (Routed Combine -> Residual Add) ---

    // Kernel 3: Residual Add reads residual_in, scratch_shared_buf, scratch_routed_buf.
    for (size_t h = 0; h < H; ++h) {
        const float with_shared = residual_in[h] + scratch_shared_buf[h];
        residual_out[h] = with_shared + scratch_routed_buf[h];
    }
}

inline void eval_fused_epilogue_single_pass_fp32(
    std::span<const float> shared_out,         // Held in registers at Shared Expert epilogue
    std::span<const float> routed_expert_outs, // row-major [top_k][hidden_dim]
    std::span<const float> routing_weights,    // Staged in alignas(16) LDS tile
    std::span<const float> residual_in,
    std::span<float> residual_out) noexcept {
    const size_t H = residual_in.size();
    const size_t K = routing_weights.size();

    // Stage routing weights into the alignas(16) LDS contract struct.
    MoeSharedFusionLdsTile lds_tile{};
    const size_t staged_k = std::min(K, static_cast<size_t>(MoeSharedFusionLdsTile::kMaxTopK));
    for (size_t k = 0; k < staged_k; ++k) {
        lds_tile.routing_weights[k] = routing_weights[k];
    }

    // Single fused pass: zero intermediate global writes/reads, zero inter-kernel barriers,
    // identical FP32 accumulation order.
    for (size_t h = 0; h < H; ++h) {
        const float s = shared_out[h];
        float acc = 0.0f;
        for (size_t k = 0; k < staged_k; ++k) {
            acc = std::fmaf(lds_tile.routing_weights[k], routed_expert_outs[k * H + h], acc);
        }
        const float with_shared = residual_in[h] + s;
        residual_out[h] = with_shared + acc;
    }
}

struct ParityReport {
    size_t elements_checked = 0;
    size_t bit_mismatches = 0;
    uint32_t max_ulp_diff = 0;
    double max_abs_diff = 0.0;
};

[[nodiscard]] inline ParityReport compare_fp32_bit_exact(
    std::span<const float> reference,
    std::span<const float> candidate) noexcept {
    ParityReport report{};
    const size_t n = std::min(reference.size(), candidate.size());
    report.elements_checked = n;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t a = std::bit_cast<uint32_t>(reference[i]);
        const uint32_t b = std::bit_cast<uint32_t>(candidate[i]);
        if (a != b) {
            ++report.bit_mismatches;
            const uint32_t ulp = (a > b) ? (a - b) : (b - a);
            if (ulp > report.max_ulp_diff) {
                report.max_ulp_diff = ulp;
            }
            const double diff = std::fabs(static_cast<double>(reference[i]) -
                                          static_cast<double>(candidate[i]));
            if (diff > report.max_abs_diff) {
                report.max_abs_diff = diff;
            }
        }
    }
    return report;
}

} // namespace strata::kernels::r20
