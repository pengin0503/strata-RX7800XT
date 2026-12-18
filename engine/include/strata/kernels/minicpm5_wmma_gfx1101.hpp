#ifndef STRATA_KERNELS_MINICPM5_WMMA_GFX1101_HPP
#define STRATA_KERNELS_MINICPM5_WMMA_GFX1101_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B RDNA 3 (gfx1101 / RX 7800 XT)
// WMMA Tensor-Core Tile Planner, LDS Swizzle, Occupancy & Roofline Contract
//
// File: engine/include/strata/kernels/minicpm5_wmma_gfx1101.hpp
// Standard: C++17 (-std=c++17 -O2 -Wall -Wextra -Werror clean)
//
// Strictly opt-in default-OFF env guards (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_RDNA3_FA=1   (head_dim=128 WMMA FA + QKV_gate/O)
//   - STRATA_MINICPM5_MOE_RDNA3=1  (160E top-16 + 1 shared expert, n_ff_exp=512)
// ============================================================================

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_MINICPM5_WMMA_HD __host__ __device__
#else
#define STRATA_MINICPM5_WMMA_HD
#endif

namespace strata {
namespace kernels {
namespace minicpm5_wmma_gfx1101 {

// ============================================================================
// 1. Hardware (RX 7800 XT / gfx1101) & MiniCPM5-15B-A2.5B + DSpark Geometry
// ============================================================================

struct Gfx1101WmmaHardware {
    static constexpr const char* kArchName            = strata::common::kTargetGpuArch;
    static constexpr uint32_t    kComputeUnits        = strata::common::Gfx1101HardwareSpec::kNumCus;
    static constexpr uint32_t    kWorkgroupProcs      = strata::common::Gfx1101HardwareSpec::kNumWgps;
    static constexpr uint32_t    kSimdsPerCu          = strata::common::Gfx1101HardwareSpec::kSimdsPerCu;
    static constexpr uint32_t    kWaveSize            = strata::common::Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t    kMaxWavesPerCu       = strata::common::Gfx1101HardwareSpec::kMaxWavesPerCu;
    static constexpr uint32_t    kLdsBytesPerCu       = strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu;
    static constexpr uint32_t    kLdsBanks            = strata::common::Gfx1101HardwareSpec::kLdsBanks;
    static constexpr uint32_t    kLdsBankWidthBytes   = strata::common::Gfx1101HardwareSpec::kLdsBankWidthBytes;
    static constexpr uint32_t    kLdsStripeBytes      = kLdsBanks * kLdsBankWidthBytes; // 128 B
    static constexpr uint32_t    kVgprsPerSimd        = 256u;
    static constexpr uint32_t    kTargetMinWavesPerCu = 4u;
    static constexpr uint32_t    kTargetMaxWavesPerCu = 8u;
    static constexpr uint64_t    kMallBytes           = strata::common::Gfx1101HardwareSpec::kMallBytes;
    static constexpr double      kGddr6PeakGBs        = strata::common::Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs;
    static constexpr double      kWmmaPeakFp16Tflops  = strata::common::Gfx1101HardwareSpec::kFp16WmmaTflops;
    static constexpr double      kRidgePointFlopPerB  =
        (kWmmaPeakFp16Tflops * 1e12) / (kGddr6PeakGBs * 1e9); // ~98.24 FLOP/B
};

struct MiniCpm5Geometry {
    static constexpr uint32_t kNumLayers          = 28u;
    static constexpr uint32_t kDenseLayerIndex    = 0u;
    static constexpr uint32_t kMoeFirstLayer      = 1u;
    static constexpr uint32_t kMoeLastLayer       = 27u;
    static constexpr uint32_t kNumMoeLayers       = 27u;
    static constexpr uint32_t kHiddenSize         = 2048u;   // n_embd
    static constexpr uint32_t kDenseIntermediate  = 8192u;   // n_ff_dense_l0
    static constexpr uint32_t kExpertIntermediate = 512u;    // n_ff_exp
    static constexpr uint32_t kNumRoutedExperts   = 160u;
    static constexpr uint32_t kTopKExperts        = 16u;
    static constexpr uint32_t kNumSharedExperts   = 1u;
    static constexpr uint32_t kNumQHeads          = 32u;
    static constexpr uint32_t kNumKvHeads         = 2u;
    static constexpr uint32_t kGqaGroupSize       = kNumQHeads / kNumKvHeads; // 16
    static constexpr uint32_t kHeadDim            = 128u;
    static constexpr uint32_t kQProjSize          = kNumQHeads * kHeadDim;    // 4096
    static constexpr uint32_t kKvProjSize         = kNumKvHeads * kHeadDim;   // 256
    static constexpr uint32_t kQGateProjSize      = kQProjSize;               // 4096
    static constexpr uint32_t kQkvGateOutSize     =
        kQProjSize + kKvProjSize + kKvProjSize + kQGateProjSize;              // 8704
    static constexpr uint32_t kVocabSize          = 130560u; // n_vocab
};

struct DSparkDraftGeometry {
    static constexpr uint32_t kDraftNumLayers     = 5u;
    static constexpr uint32_t kHiddenSize         = MiniCpm5Geometry::kHiddenSize; // 2048
    static constexpr uint32_t kNumQHeads          = MiniCpm5Geometry::kNumQHeads;  // 32
    static constexpr uint32_t kNumKvHeads         = MiniCpm5Geometry::kNumKvHeads; // 2
    static constexpr uint32_t kHeadDim            = MiniCpm5Geometry::kHeadDim;    // 128
    static constexpr uint32_t kVocabSize          = MiniCpm5Geometry::kVocabSize;  // 130560
    static constexpr uint64_t kDraftParamsApprox  = 428600000ull;                  // ~428.6M
    static constexpr uint32_t kDraftIntermediate  = 4096u;
};

static_assert(Gfx1101WmmaHardware::kWaveSize == 32u, "RDNA3 executes in Wave32 mode.");
static_assert(MiniCpm5Geometry::kHiddenSize % Gfx1101WmmaHardware::kWaveSize == 0u,
              "n_embd=2048 must be Wave32 aligned.");
static_assert(MiniCpm5Geometry::kHeadDim % 16u == 0u,
              "head_dim=128 must divide evenly by WMMA K=16.");
static_assert(MiniCpm5Geometry::kGqaGroupSize == 16u,
              "32Q/2KV GQA group=16 maps 1:1 to WMMA M=16.");
static_assert(MiniCpm5Geometry::kDenseIntermediate % 16u == 0u &&
                  MiniCpm5Geometry::kExpertIntermediate % 16u == 0u,
              "FFN dimensions must divide evenly by WMMA tile=16.");

// ============================================================================
// 2. Strictly Opt-In Default-OFF Environment Guards (Delta-KLD = 0.0)
// ============================================================================

struct WmmaEnvGuardNames {
    static constexpr const char* kRdna3Fa  = strata::common::kEnvMiniCpm5Rdna3Fa;
    static constexpr const char* kMoeRdna3 = "STRATA_MINICPM5_MOE_RDNA3";
};

inline bool is_rdna3_fa_enabled() noexcept {
    return strata::common::is_exact_one(
        strata::common::default_env_lookup(WmmaEnvGuardNames::kRdna3Fa));
}

inline bool is_moe_rdna3_enabled() noexcept {
    return strata::common::is_exact_one(
        strata::common::default_env_lookup(WmmaEnvGuardNames::kMoeRdna3));
}

struct WmmaEnvConfig {
    bool   rdna3_fa_enabled  = false;
    bool   moe_rdna3_enabled = false;
    double delta_kld_unset   = strata::common::kDefaultOptInDeltaKld;

    static WmmaEnvConfig from_env() noexcept {
        WmmaEnvConfig cfg;
        cfg.rdna3_fa_enabled  = is_rdna3_fa_enabled();
        cfg.moe_rdna3_enabled = is_moe_rdna3_enabled();
        cfg.delta_kld_unset   = strata::common::kDefaultOptInDeltaKld;
        return cfg;
    }

    constexpr bool any_enabled() const noexcept {
        return rdna3_fa_enabled || moe_rdna3_enabled;
    }

    constexpr double expected_delta_kld() const noexcept {
        return strata::common::kDefaultOptInDeltaKld;
    }
};

// ============================================================================
// 3. WmmaTileShape: 16x16x16 Wave32 Fragment Contract & 32-Bank LDS Swizzle
// ============================================================================

struct WmmaTileShape {
    static constexpr uint32_t kM                 = 16u;
    static constexpr uint32_t kN                 = 16u;
    static constexpr uint32_t kK                 = 16u;
    static constexpr uint32_t kWaveSize          = Gfx1101WmmaHardware::kWaveSize; // 32
    static constexpr uint32_t kFragAElemsPerLane = 16u; // gfx11 half-wave duplicated
    static constexpr uint32_t kFragBElemsPerLane = 16u; // gfx11 half-wave duplicated
    static constexpr uint32_t kAccElemsPerLane   = 8u;  // 32 * 8 = 256 FP32 elements
    static constexpr uint32_t kTileElements      = kM * kN; // 256
    static constexpr uint32_t kLdsBanks          = Gfx1101WmmaHardware::kLdsBanks; // 32
    static constexpr uint32_t kFp16PerDword      = 2u;
    static constexpr uint32_t kLdsStripeFp16     = kLdsBanks * kFp16PerDword; // 64 FP16 = 128 B

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t frag_a_row(uint32_t lane) noexcept {
        return lane & 15u;
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t frag_b_col(uint32_t lane) noexcept {
        return lane & 15u;
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t acc_row(uint32_t i, uint32_t lane) noexcept {
        return 2u * i + ((lane >> 4u) & 1u);
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t acc_col(uint32_t lane) noexcept {
        return lane & 15u;
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t acc_lane_for(uint32_t row, uint32_t col) noexcept {
        return ((row & 1u) << 4u) | (col & 15u);
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t acc_reg_for(uint32_t row) noexcept {
        return (row >> 1u) & 7u;
    }

    // 32-bank LDS XOR swizzle on 32-bit dword column coordinates (preserves b64 alignment).
    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t lds_swizzle_col_dw(
        uint32_t row, uint32_t col_dw) noexcept {
        return col_dw ^ ((row & 15u) << 1u);
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t lds_unswizzle_col_dw(
        uint32_t row, uint32_t swizzled_col_dw) noexcept {
        return lds_swizzle_col_dw(row, swizzled_col_dw);
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t lds_swizzle_fp16_col(
        uint32_t row, uint32_t col_fp16) noexcept {
        return (lds_swizzle_col_dw(row, col_fp16 >> 1u) << 1u) | (col_fp16 & 1u);
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t lds_swizzle_fp16_offset(
        uint32_t row, uint32_t col_fp16, uint32_t row_stride_fp16) noexcept {
        return row * row_stride_fp16 + lds_swizzle_fp16_col(row, col_fp16);
    }

    STRATA_MINICPM5_WMMA_HD static constexpr uint32_t lds_bank_for_fp16(
        uint32_t row, uint32_t col_fp16) noexcept {
        return strata::common::lds_bank_for_dw(lds_swizzle_col_dw(row, col_fp16 >> 1u));
    }

    static constexpr bool is_supported_stride(uint32_t cols_fp16) noexcept {
        return cols_fp16 >= kLdsStripeFp16 && (cols_fp16 % kLdsStripeFp16) == 0u;
    }
};

static_assert(WmmaTileShape::is_supported_stride(MiniCpm5Geometry::kHeadDim),
              "head_dim=128 must be supported by 32-bank LDS XOR swizzle.");
static_assert(WmmaTileShape::is_supported_stride(MiniCpm5Geometry::kHiddenSize),
              "n_embd=2048 must be supported by 32-bank LDS XOR swizzle.");

// ============================================================================
// 4. Double-Buffered Global->LDS->WMMA Pipeline Descriptor & Occupancy Estimator
// ============================================================================

enum class WmmaWorkloadKind : uint8_t {
    DenseL0   = 0,
    Attention = 1,
    MoE       = 2,
    DSpark5L  = 3
};

struct DoubleBufferPipelineDesc {
    uint32_t tile_m             = 64u;
    uint32_t tile_n             = 64u;
    uint32_t tile_k             = 64u;
    uint32_t stages             = 2u;   // Double-buffered ping-pong LDS
    uint32_t waves_per_wg       = 4u;   // 128 threads/WG
    uint32_t vgprs_per_wave     = 56u;  // Accumulators + A/B frags + address state
    uint32_t epilogue_lds_bytes = 0u;

    constexpr uint32_t lds_bytes_a_stage() const noexcept {
        return tile_m * tile_k * static_cast<uint32_t>(sizeof(uint16_t));
    }

    constexpr uint32_t lds_bytes_b_stage() const noexcept {
        return tile_k * tile_n * static_cast<uint32_t>(sizeof(uint16_t));
    }

    constexpr uint32_t lds_bytes_per_stage() const noexcept {
        return lds_bytes_a_stage() + lds_bytes_b_stage();
    }

    constexpr uint32_t lds_bytes_total() const noexcept {
        return stages * lds_bytes_per_stage() + epilogue_lds_bytes;
    }

    constexpr uint32_t wmma_tiles_m() const noexcept {
        return tile_m / WmmaTileShape::kM;
    }

    constexpr uint32_t wmma_tiles_n() const noexcept {
        return tile_n / WmmaTileShape::kN;
    }

    constexpr uint32_t wmma_tiles_k() const noexcept {
        return tile_k / WmmaTileShape::kK;
    }
};

struct OccupancyEstimate {
    uint32_t workgroups_per_cu_lds   = 0u;
    uint32_t waves_per_cu_lds        = 0u;
    uint32_t waves_per_simd_vgpr     = 0u;
    uint32_t waves_per_cu_vgpr       = 0u;
    uint32_t achievable_waves_per_cu = 0u;
    double   lds_utilization_pct     = 0.0;
    double   vgpr_utilization_pct    = 0.0;
    bool     lds_fits                = false;
    bool     vgprs_fit               = false;
    bool     meets_target_4_to_8     = false;
};

constexpr OccupancyEstimate estimate_occupancy(const DoubleBufferPipelineDesc& desc) noexcept {
    OccupancyEstimate out{};
    const uint32_t lds_total = desc.lds_bytes_total();
    out.lds_fits = (lds_total > 0u) &&
                   strata::common::Gfx1101HardwareSpec::fits_lds_per_cu(lds_total);
    out.vgprs_fit =
        (desc.vgprs_per_wave > 0u) && (desc.vgprs_per_wave <= Gfx1101WmmaHardware::kVgprsPerSimd);
    if (!out.lds_fits || !out.vgprs_fit || desc.waves_per_wg == 0u) {
        return out;
    }

    out.workgroups_per_cu_lds = Gfx1101WmmaHardware::kLdsBytesPerCu / lds_total;
    out.waves_per_cu_lds = out.workgroups_per_cu_lds * desc.waves_per_wg;

    out.waves_per_simd_vgpr = Gfx1101WmmaHardware::kVgprsPerSimd / desc.vgprs_per_wave;
    out.waves_per_cu_vgpr = out.waves_per_simd_vgpr * Gfx1101WmmaHardware::kSimdsPerCu;

    const uint32_t min_lds_vgpr =
        out.waves_per_cu_lds < out.waves_per_cu_vgpr ? out.waves_per_cu_lds : out.waves_per_cu_vgpr;
    out.achievable_waves_per_cu = min_lds_vgpr < Gfx1101WmmaHardware::kMaxWavesPerCu
                                      ? min_lds_vgpr
                                      : Gfx1101WmmaHardware::kMaxWavesPerCu;

    const uint32_t active_wgs = out.achievable_waves_per_cu / desc.waves_per_wg;
    out.lds_utilization_pct =
        (static_cast<double>(active_wgs * lds_total) * 100.0) /
        static_cast<double>(Gfx1101WmmaHardware::kLdsBytesPerCu);

    const uint32_t waves_per_simd_active = (out.achievable_waves_per_cu + 1u) / 2u;
    out.vgpr_utilization_pct =
        (static_cast<double>(waves_per_simd_active * desc.vgprs_per_wave) * 100.0) /
        static_cast<double>(Gfx1101WmmaHardware::kVgprsPerSimd);

    out.meets_target_4_to_8 =
        (out.achievable_waves_per_cu >= Gfx1101WmmaHardware::kTargetMinWavesPerCu) &&
        (out.achievable_waves_per_cu <= Gfx1101WmmaHardware::kTargetMaxWavesPerCu);
    return out;
}

constexpr DoubleBufferPipelineDesc plan_pipeline_for_workload(WmmaWorkloadKind kind) noexcept {
    switch (kind) {
        case WmmaWorkloadKind::DenseL0:   return {64u, 128u, 32u, 2u, 4u, 64u, 0u};
        case WmmaWorkloadKind::Attention: return {64u,  64u, 64u, 2u, 4u, 56u, 0u};
        case WmmaWorkloadKind::MoE:       return {64u,  64u, 64u, 2u, 4u, 60u, 0u};
        case WmmaWorkloadKind::DSpark5L:  return {128u, 64u, 64u, 2u, 4u, 64u, 0u};
    }
    return {};
}

static_assert(estimate_occupancy(plan_pipeline_for_workload(WmmaWorkloadKind::DenseL0)).meets_target_4_to_8,
              "DenseL0 pipeline must achieve 4-8 waves/CU within 64 KiB LDS and 256 VGPRs/SIMD.");
static_assert(estimate_occupancy(plan_pipeline_for_workload(WmmaWorkloadKind::Attention)).meets_target_4_to_8,
              "Attention pipeline must achieve 4-8 waves/CU within 64 KiB LDS and 256 VGPRs/SIMD.");
static_assert(estimate_occupancy(plan_pipeline_for_workload(WmmaWorkloadKind::MoE)).meets_target_4_to_8,
              "MoE pipeline must achieve 4-8 waves/CU within 64 KiB LDS and 256 VGPRs/SIMD.");
static_assert(estimate_occupancy(plan_pipeline_for_workload(WmmaWorkloadKind::DSpark5L)).meets_target_4_to_8,
              "DSpark5L pipeline must achieve 4-8 waves/CU within 64 KiB LDS and 256 VGPRs/SIMD.");

// ============================================================================
// 5. Reference FP16/FP32 16x16x16 WMMA Verifier & LDS Swizzle Verifier
// ============================================================================

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            bits = sign | (e << 23u) | ((m & 0x03FFu) << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct WmmaRefVerifyResult {
    bool     passed         = false;
    float    max_abs_diff   = 0.0f;
    uint32_t lanes_verified = 0u;
};

/// Reference Wave32 16x16x16 FP16->FP32 WMMA tile matmul: D = A * B + C.
/// A is 16x16 row-major FP16, B is 16x16 row-major FP16, C/D are 16x16 row-major FP32.
inline WmmaRefVerifyResult eval_wmma_16x16x16_ref(
    const std::array<uint16_t, 256>& a_f16_row_major,
    const std::array<uint16_t, 256>& b_f16_row_major,
    const std::array<float, 256>&    c_f32,
    std::array<float, 256>&          d_out_f32) noexcept {
    std::array<std::array<uint16_t, WmmaTileShape::kFragAElemsPerLane>, WmmaTileShape::kWaveSize> frag_a{};
    std::array<std::array<uint16_t, WmmaTileShape::kFragBElemsPerLane>, WmmaTileShape::kWaveSize> frag_b{};
    std::array<std::array<float, WmmaTileShape::kAccElemsPerLane>, WmmaTileShape::kWaveSize> acc{};

    for (uint32_t lane = 0u; lane < WmmaTileShape::kWaveSize; ++lane) {
        const uint32_t a_row = WmmaTileShape::frag_a_row(lane);
        const uint32_t b_col = WmmaTileShape::frag_b_col(lane);
        for (uint32_t k = 0u; k < WmmaTileShape::kK; ++k) {
            frag_a[lane][k] = a_f16_row_major[a_row * WmmaTileShape::kK + k];
            frag_b[lane][k] = b_f16_row_major[k * WmmaTileShape::kN + b_col];
        }
        for (uint32_t i = 0u; i < WmmaTileShape::kAccElemsPerLane; ++i) {
            const uint32_t r = WmmaTileShape::acc_row(i, lane);
            const uint32_t c = WmmaTileShape::acc_col(lane);
            acc[lane][i] = c_f32[r * WmmaTileShape::kN + c];
        }
    }

    for (uint32_t lane = 0u; lane < WmmaTileShape::kWaveSize; ++lane) {
        const uint32_t c = WmmaTileShape::acc_col(lane);
        for (uint32_t i = 0u; i < WmmaTileShape::kAccElemsPerLane; ++i) {
            const uint32_t r = WmmaTileShape::acc_row(i, lane);
            float sum = acc[lane][i];
            for (uint32_t k = 0u; k < WmmaTileShape::kK; ++k) {
                sum += f16_to_f32(frag_a[r][k]) * f16_to_f32(frag_b[c][k]);
            }
            acc[lane][i] = sum;
            d_out_f32[r * WmmaTileShape::kN + c] = sum;
        }
    }

    float max_diff = 0.0f;
    for (uint32_t r = 0u; r < WmmaTileShape::kM; ++r) {
        for (uint32_t c = 0u; c < WmmaTileShape::kN; ++c) {
            float ref = c_f32[r * WmmaTileShape::kN + c];
            for (uint32_t k = 0u; k < WmmaTileShape::kK; ++k) {
                ref += f16_to_f32(a_f16_row_major[r * WmmaTileShape::kK + k]) *
                       f16_to_f32(b_f16_row_major[k * WmmaTileShape::kN + c]);
            }
            const float diff = std::fabs(d_out_f32[r * WmmaTileShape::kN + c] - ref);
            if (diff > max_diff) max_diff = diff;
        }
    }

    return WmmaRefVerifyResult{max_diff == 0.0f, max_diff, WmmaTileShape::kWaveSize};
}

struct LdsSwizzleVerifyResult {
    bool     bijective         = false;
    bool     involution_ok     = false;
    bool     row_bank_free     = false;
    bool     col_bank_free     = false;
    bool     b64_aligned       = false;
    uint32_t max_row_conflicts = 0u;
    uint32_t max_col_conflicts = 0u;
    bool     passed            = false;
};

inline LdsSwizzleVerifyResult verify_lds_swizzle_bank_free(
    uint32_t rows, uint32_t cols_fp16) noexcept {
    LdsSwizzleVerifyResult res{};
    if (rows == 0u || !WmmaTileShape::is_supported_stride(cols_fp16)) {
        return res;
    }

    const uint32_t cols_dw = cols_fp16 / WmmaTileShape::kFp16PerDword;
    std::vector<uint8_t> seen(static_cast<size_t>(rows) * cols_dw, 0u);

    res.bijective     = true;
    res.involution_ok = true;
    res.b64_aligned   = true;

    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t cd = 0u; cd < cols_dw; ++cd) {
            const uint32_t sw = WmmaTileShape::lds_swizzle_col_dw(r, cd);
            if (sw >= cols_dw) {
                res.bijective = false;
                return res;
            }
            const size_t idx = static_cast<size_t>(r) * cols_dw + sw;
            if (seen[idx] != 0u) res.bijective = false;
            seen[idx] = 1u;

            if (WmmaTileShape::lds_unswizzle_col_dw(r, sw) != cd) res.involution_ok = false;
            if ((sw & 1u) != (cd & 1u)) res.b64_aligned = false;
        }
    }

    uint32_t worst_row = 1u;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t stripe = 0u; stripe < cols_dw; stripe += WmmaTileShape::kLdsBanks) {
            std::array<uint32_t, WmmaTileShape::kLdsBanks> bank_hits{};
            for (uint32_t c = 0u; c < WmmaTileShape::kLdsBanks; ++c) {
                const uint32_t bank = strata::common::lds_bank_for_dw(
                    WmmaTileShape::lds_swizzle_col_dw(r, stripe + c));
                if (++bank_hits[bank] > worst_row) worst_row = bank_hits[bank];
            }
        }
    }
    res.max_row_conflicts = worst_row - 1u;
    res.row_bank_free     = (res.max_row_conflicts == 0u);

    uint32_t worst_col = 1u;
    for (uint32_t r0 = 0u; r0 + 16u <= rows; r0 += 16u) {
        for (uint32_t cd = 0u; cd < cols_dw; ++cd) {
            std::array<uint32_t, WmmaTileShape::kLdsBanks> bank_hits{};
            for (uint32_t dr = 0u; dr < 16u; ++dr) {
                const uint32_t bank = strata::common::lds_bank_for_dw(
                    WmmaTileShape::lds_swizzle_col_dw(r0 + dr, cd));
                if (++bank_hits[bank] > worst_col) worst_col = bank_hits[bank];
            }
        }
    }
    res.max_col_conflicts = worst_col - 1u;
    res.col_bank_free     = (res.max_col_conflicts == 0u);

    res.passed = res.bijective && res.involution_ok && res.row_bank_free &&
                 res.col_bank_free && res.b64_aligned;
    return res;
}

// ============================================================================
// 6. RX 7800 XT Prefill TTFT & Arithmetic-Intensity Roofline Estimator
// ============================================================================

struct RooflineComponentEstimate {
    WmmaWorkloadKind kind                 = WmmaWorkloadKind::DenseL0;
    uint32_t         m_tokens             = 0u;
    double           flops                = 0.0;
    double           bytes                = 0.0;
    double           arithmetic_intensity = 0.0;
    bool             is_compute_bound     = false;
    double           est_ms               = 0.0;
};

struct PrefillTtftRooflineReport {
    uint32_t                  m_tokens       = 0u;
    uint32_t                  weight_bits    = 4u;
    RooflineComponentEstimate dense_l0{};
    RooflineComponentEstimate attention{};
    RooflineComponentEstimate moe{};
    RooflineComponentEstimate dspark_5l{};
    double                    target_ttft_ms = 0.0; // dense_l0 + attention + moe
    double                    with_dspark_ms = 0.0; // target_ttft_ms + dspark_5l
};

namespace detail {

inline RooflineComponentEstimate make_roofline_estimate(
    WmmaWorkloadKind kind,
    uint32_t         m_tokens,
    double           flops,
    double           bytes,
    double           compute_eff,
    double           bw_eff) noexcept {
    RooflineComponentEstimate out{};
    out.kind                 = kind;
    out.m_tokens             = m_tokens;
    out.flops                = flops;
    out.bytes                = bytes;
    out.arithmetic_intensity = (bytes > 0.0) ? (flops / bytes) : 0.0;
    const double eff_tflops  = Gfx1101WmmaHardware::kWmmaPeakFp16Tflops * compute_eff;
    const double eff_bw_gbs  = Gfx1101WmmaHardware::kGddr6PeakGBs * bw_eff;
    const double ridge       = (eff_tflops * 1e12) / (eff_bw_gbs * 1e9);
    out.is_compute_bound     = (out.arithmetic_intensity >= ridge);
    const double t_compute   = (flops / (eff_tflops * 1e12)) * 1e3;
    const double t_mem       = (bytes / (eff_bw_gbs * 1e9)) * 1e3;
    out.est_ms               = (t_compute > t_mem) ? t_compute : t_mem;
    return out;
}

}  // namespace detail

inline PrefillTtftRooflineReport estimate_prefill_ttft_roofline(
    uint32_t m_tokens,
    uint32_t weight_bits = 4u,
    double   compute_eff = 0.72,
    double   bw_eff      = 0.80) noexcept {
    PrefillTtftRooflineReport rep{};
    rep.m_tokens    = m_tokens;
    rep.weight_bits = weight_bits;

    const double m              = static_cast<double>(m_tokens);
    const double bytes_per_wt   = static_cast<double>(weight_bits) / 8.0;
    constexpr double kActBytes  = 2.0; // FP16 activations

    // 1. L0 Dense FFN (gate + up + down: 3 * 2048 * 8192)
    const double dense_weights =
        3.0 * static_cast<double>(MiniCpm5Geometry::kHiddenSize) *
        static_cast<double>(MiniCpm5Geometry::kDenseIntermediate);
    const double dense_bytes =
        dense_weights * bytes_per_wt +
        m * static_cast<double>(MiniCpm5Geometry::kHiddenSize +
                                2u * MiniCpm5Geometry::kDenseIntermediate) * kActBytes;
    rep.dense_l0 = detail::make_roofline_estimate(
        WmmaWorkloadKind::DenseL0, m_tokens, 2.0 * m * dense_weights, dense_bytes,
        compute_eff, bw_eff);

    // 2. Attention across 28 layers: QKV_gate (2048->8704) + O (4096->2048) + causal FA
    const double attn_proj_weights =
        static_cast<double>(MiniCpm5Geometry::kHiddenSize) *
            static_cast<double>(MiniCpm5Geometry::kQkvGateOutSize) +
        static_cast<double>(MiniCpm5Geometry::kQProjSize) *
            static_cast<double>(MiniCpm5Geometry::kHiddenSize);
    const double fa_flops_per_layer =
        2.0 * static_cast<double>(MiniCpm5Geometry::kNumQHeads) * m * m *
        static_cast<double>(MiniCpm5Geometry::kHeadDim);
    const double attn_flops =
        static_cast<double>(MiniCpm5Geometry::kNumLayers) *
        (2.0 * m * attn_proj_weights + fa_flops_per_layer);
    const double attn_bytes =
        static_cast<double>(MiniCpm5Geometry::kNumLayers) *
        (attn_proj_weights * bytes_per_wt +
         m * static_cast<double>(MiniCpm5Geometry::kHiddenSize * 2u +
                                 MiniCpm5Geometry::kQkvGateOutSize) * kActBytes);
    rep.attention = detail::make_roofline_estimate(
        WmmaWorkloadKind::Attention, m_tokens, attn_flops, attn_bytes, compute_eff, bw_eff);

    // 3. MoE across 27 layers: top-16 of 160 routed experts + 1 shared expert (n_ff_exp=512)
    const double single_exp_weights =
        3.0 * static_cast<double>(MiniCpm5Geometry::kHiddenSize) *
        static_cast<double>(MiniCpm5Geometry::kExpertIntermediate);
    const double active_exp =
        static_cast<double>(MiniCpm5Geometry::kTopKExperts + MiniCpm5Geometry::kNumSharedExperts);
    const double p_miss = 1.0 - (static_cast<double>(MiniCpm5Geometry::kTopKExperts) /
                                 static_cast<double>(MiniCpm5Geometry::kNumRoutedExperts));
    const double moe_weights_touched =
        (static_cast<double>(MiniCpm5Geometry::kNumRoutedExperts) * (1.0 - std::pow(p_miss, m)) +
         static_cast<double>(MiniCpm5Geometry::kNumSharedExperts)) * single_exp_weights;
    const double moe_flops =
        static_cast<double>(MiniCpm5Geometry::kNumMoeLayers) * 2.0 * m *
        active_exp * single_exp_weights;
    const double moe_bytes =
        static_cast<double>(MiniCpm5Geometry::kNumMoeLayers) *
        (moe_weights_touched * bytes_per_wt +
         m * active_exp *
             static_cast<double>(MiniCpm5Geometry::kHiddenSize +
                                 MiniCpm5Geometry::kExpertIntermediate) * kActBytes);
    rep.moe = detail::make_roofline_estimate(
        WmmaWorkloadKind::MoE, m_tokens, moe_flops, moe_bytes, compute_eff, bw_eff);

    // 4. DSpark 5L draft
    const double dspark_weights =
        attn_proj_weights +
        3.0 * static_cast<double>(DSparkDraftGeometry::kHiddenSize) *
            static_cast<double>(DSparkDraftGeometry::kDraftIntermediate);
    const double dspark_flops =
        static_cast<double>(DSparkDraftGeometry::kDraftNumLayers) *
        (2.0 * m * dspark_weights + fa_flops_per_layer);
    const double dspark_bytes =
        static_cast<double>(DSparkDraftGeometry::kDraftNumLayers) *
        (dspark_weights * bytes_per_wt +
         m * static_cast<double>(DSparkDraftGeometry::kHiddenSize * 4u) * kActBytes);
    rep.dspark_5l = detail::make_roofline_estimate(
        WmmaWorkloadKind::DSpark5L, m_tokens, dspark_flops, dspark_bytes, compute_eff, bw_eff);

    rep.target_ttft_ms = rep.dense_l0.est_ms + rep.attention.est_ms + rep.moe.est_ms;
    rep.with_dspark_ms = rep.target_ttft_ms + rep.dspark_5l.est_ms;
    return rep;
}

inline std::array<PrefillTtftRooflineReport, 3> estimate_prefill_ttft_sweep(
    uint32_t weight_bits = 4u,
    double   compute_eff = 0.72,
    double   bw_eff      = 0.80) noexcept {
    return {
        estimate_prefill_ttft_roofline(128u, weight_bits, compute_eff, bw_eff),
        estimate_prefill_ttft_roofline(512u, weight_bits, compute_eff, bw_eff),
        estimate_prefill_ttft_roofline(2048u, weight_bits, compute_eff, bw_eff),
    };
}

}  // namespace minicpm5_wmma_gfx1101
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_WMMA_GFX1101_HPP
