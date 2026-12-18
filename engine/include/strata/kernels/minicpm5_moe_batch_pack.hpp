#ifndef STRATA_KERNELS_MINICPM5_MOE_BATCH_PACK_HPP
#define STRATA_KERNELS_MINICPM5_MOE_BATCH_PACK_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B RDNA3 (gfx1101 / RX 7800 XT)
// MoE Token-Expert Bucket Sorter & Fused SwiGLU -> Q8_1 Epilogue Contract
//
// File: engine/include/strata/kernels/minicpm5_moe_batch_pack.hpp
// Standard: Pure C++17 header-only (-std=c++17 -O2 -Wall -Wextra -Werror)
//
// Target Model: openbmb/MiniCPM5-15B-A2.5B
//   - 28 layers (layer 0 dense, layers 1..27 sparse MoE)
//   - 160 routed experts, top-16 active + 1 shared expert
//   - n_embd = 2048, n_ff_exp = 512, routed_scaling_factor = 3.66f
//
// Strictly opt-in default-OFF env guards (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_MONOMOE=1
//   - STRATA_MINICPM5_MOE_RDNA3=1
// ============================================================================

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata {
namespace kernels {
namespace minicpm5_moe_batch_pack {

// ============================================================================
// 1. Model & RDNA3 (gfx1101) Architectural Constants
// ============================================================================

struct MiniCpm5MoeContract {
    static constexpr uint32_t kNumLayers          = 28u;
    static constexpr uint32_t kMoeFirstLayer      = 1u;
    static constexpr uint32_t kMoeLastLayer       = 27u;
    static constexpr uint32_t kNumMoeLayers       = 27u;
    static constexpr uint32_t kNumRoutedExperts   = 160u;
    static constexpr uint32_t kTopKExperts        = 16u;
    static constexpr uint32_t kNumSharedExperts   = 1u;
    static constexpr uint32_t kHiddenSize         = 2048u;   // n_embd
    static constexpr uint32_t kExpertIntermediate = 512u;    // n_ff_exp
    static constexpr float    kRoutedScaleFactor  = 3.66f;
    static constexpr uint32_t kQ8_1GroupSize      = 32u;
    static constexpr uint32_t kQ8_1BlocksPerRow   = kExpertIntermediate / kQ8_1GroupSize;  // 16
    static constexpr double   kDefaultDeltaKld    = strata::common::kDefaultOptInDeltaKld;
};

struct Gfx1101Wave32Spec {
    static constexpr const char* kArchName             = strata::common::kTargetGpuArch;
    static constexpr uint32_t    kWaveSize             = strata::common::Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t    kComputeUnits         = strata::common::Gfx1101HardwareSpec::kNumCus;
    static constexpr uint32_t    kLdsBytesPerCu        = strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu;
    static constexpr uint32_t    kMmqTileM             = 16u;
    static constexpr uint32_t    kMmqTileN             = 16u;
    static constexpr uint32_t    kMmqTileK             = 32u;
    static constexpr double      kGddr6PeakBandwidthGBs = strata::common::Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs;
};

static_assert(MiniCpm5MoeContract::kHiddenSize % Gfx1101Wave32Spec::kWaveSize == 0u,
              "n_embd=2048 must divide cleanly by Wave32.");
static_assert(MiniCpm5MoeContract::kExpertIntermediate % MiniCpm5MoeContract::kQ8_1GroupSize == 0u,
              "n_ff_exp=512 must divide cleanly by Q8_1 block size (32).");
static_assert(MiniCpm5MoeContract::kNumRoutedExperts % Gfx1101Wave32Spec::kWaveSize == 0u,
              "160 routed experts must divide cleanly by Wave32.");

// ============================================================================
// 2. Strictly Opt-In Default-OFF Environment Guards (Delta-KLD = 0.0)
// ============================================================================

struct EnvGuardNames {
    static constexpr const char* kMonoMoe  = "STRATA_MINICPM5_MONOMOE";
    static constexpr const char* kMoeRdna3 = "STRATA_MINICPM5_MOE_RDNA3";
};

namespace detail {

inline bool read_env_exact_one(const char* name) noexcept {
    return (name != nullptr && name[0] != '\0') &&
           strata::common::is_exact_one(strata::common::default_env_lookup(name));
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

inline float clamp_q8_1_finite(float v) noexcept {
    constexpr float kHalfMax = 65504.0f;
    if (std::fabs(v) > kHalfMax) {
        return std::copysign(kHalfMax, v);
    }
    return v;
}

/// Round-to-nearest-even float32 -> IEEE-754 binary16 raw bits (pure C++17).
inline uint16_t f16_from_f32(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));

    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t raw_exp = (x >> 23) & 0xFFu;
    const int32_t exp = static_cast<int32_t>(raw_exp) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;

    if (raw_exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man != 0u ? 0x200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        man |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t h = (man >> shift) & 0x3FFu;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half_way = 1u << (shift - 1u);
        if (rem > half_way || (rem == half_way && (h & 1u) != 0u)) {
            ++h;
        }
        return static_cast<uint16_t>(sign | h);
    }

    uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
        ++h;
    }
    return h;
}

/// Exact IEEE-754 binary16 raw bits -> float32 (pure C++17).
inline float f32_from_f16(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out = 0u;

    if (ex == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            uint32_t m = man;
            int32_t s = 0;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                ++s;
            }
            out = sign | (static_cast<uint32_t>(113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31u) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15u + 127u) << 23) | (man << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

}  // namespace detail

struct EnvGuardState {
    bool monomoe_enabled   = false;
    bool moe_rdna3_enabled = false;
    bool batch_pack_active = false;
    double expected_delta_kld = MiniCpm5MoeContract::kDefaultDeltaKld;
};

inline bool is_monomoe_enabled() noexcept {
    return detail::read_env_exact_one(EnvGuardNames::kMonoMoe);
}

inline bool is_moe_rdna3_enabled() noexcept {
    return detail::read_env_exact_one(EnvGuardNames::kMoeRdna3);
}

inline bool is_moe_batch_pack_enabled() noexcept {
    return is_monomoe_enabled() && is_moe_rdna3_enabled();
}

inline EnvGuardState query_env_guard_state() noexcept {
    EnvGuardState state;
    state.monomoe_enabled    = is_monomoe_enabled();
    state.moe_rdna3_enabled  = is_moe_rdna3_enabled();
    state.batch_pack_active  = state.monomoe_enabled && state.moe_rdna3_enabled;
    state.expected_delta_kld = MiniCpm5MoeContract::kDefaultDeltaKld;
    return state;
}

// ============================================================================
// 3. O(N * top_k + E) Deterministic 160-Expert Bucket Sorter & Compaction
// ============================================================================

struct ActiveExpertSpan {
    uint16_t expert_id = 0u;
    uint32_t offset    = 0u;  // start index in ids_src1 / ids_dst
    uint32_t count     = 0u;  // number of tokens routed to this expert (> 0)
};

struct ExpertBucketPlan {
    uint32_t num_tokens          = 0u;
    uint32_t top_k               = MiniCpm5MoeContract::kTopKExperts;
    uint32_t num_experts         = MiniCpm5MoeContract::kNumRoutedExperts;
    uint32_t total_assignments   = 0u;
    uint32_t valid_assignments   = 0u;
    uint32_t invalid_assignments = 0u;
    uint32_t active_expert_count = 0u;
    uint32_t skipped_expert_count = MiniCpm5MoeContract::kNumRoutedExperts;

    // 160-expert histogram & exclusive prefix-sum bounds [0 .. 160].
    std::array<uint32_t, MiniCpm5MoeContract::kNumRoutedExperts>      expert_counts{};
    std::array<uint32_t, MiniCpm5MoeContract::kNumRoutedExperts + 1u> expert_bounds{};

    // Sorted token-expert permutation tables (length = valid_assignments):
    //   ids_src1[slot] = original token index t in [0, num_tokens)
    //   ids_dst[slot]  = original flattened assignment index (t * top_k + k)
    std::vector<uint32_t> ids_src1;
    std::vector<uint32_t> ids_dst;

    // Waste-cut compacted active experts (only experts with count > 0).
    std::array<uint16_t, MiniCpm5MoeContract::kNumRoutedExperts>         active_experts{};
    std::array<ActiveExpertSpan, MiniCpm5MoeContract::kNumRoutedExperts> active_spans{};

    bool is_decode() const noexcept {
        return num_tokens == 1u;
    }

    bool is_dspark_verify() const noexcept {
        return num_tokens > 1u && num_tokens <= 7u;
    }

    bool is_prefill() const noexcept {
        return num_tokens > 7u;
    }
};

/// Builds a deterministic O(N * top_k + E) token-expert bucket plan.
///
/// @param selected_experts Row-major [num_tokens, top_k] expert IDs in [0, 160).
/// @param num_tokens       Batch token count N (decode=1, DSpark verify=7, prefill=128..2048).
/// @param top_k            Routed experts per token (16 for MiniCPM5-15B-A2.5B).
/// @return                 Compacted ExpertBucketPlan skipping all 0-token experts.
inline ExpertBucketPlan build_expert_bucket_plan(
    const int32_t* selected_experts,
    uint32_t       num_tokens,
    uint32_t       top_k = MiniCpm5MoeContract::kTopKExperts) {
    ExpertBucketPlan plan;
    plan.num_tokens  = num_tokens;
    plan.top_k       = top_k;
    plan.num_experts = MiniCpm5MoeContract::kNumRoutedExperts;
    plan.total_assignments = num_tokens * top_k;

    if (selected_experts == nullptr || num_tokens == 0u || top_k == 0u) {
        plan.skipped_expert_count = plan.num_experts;
        return plan;
    }

    // Pass 1: O(N * top_k) deterministic histogram.
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const uint32_t row_base = t * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = selected_experts[row_base + k];
            if (eid >= 0 && static_cast<uint32_t>(eid) < plan.num_experts) {
                ++plan.expert_counts[static_cast<uint32_t>(eid)];
                ++plan.valid_assignments;
            } else {
                ++plan.invalid_assignments;
            }
        }
    }

    // Pass 2: O(E) exclusive prefix-sum expert_bounds[161] + active-expert compaction.
    uint32_t running_offset = 0u;
    uint32_t active_idx = 0u;
    for (uint32_t e = 0u; e < plan.num_experts; ++e) {
        plan.expert_bounds[e] = running_offset;
        const uint32_t count = plan.expert_counts[e];
        if (count > 0u) {
            plan.active_experts[active_idx] = static_cast<uint16_t>(e);
            plan.active_spans[active_idx] = ActiveExpertSpan{
                static_cast<uint16_t>(e),
                running_offset,
                count
            };
            ++active_idx;
            running_offset += count;
        }
    }
    plan.expert_bounds[plan.num_experts] = running_offset;
    plan.active_expert_count  = active_idx;
    plan.skipped_expert_count = plan.num_experts - active_idx;

    // Pass 3: O(N * top_k) deterministic scatter preserving ascending (t, k) order per bucket.
    plan.ids_src1.resize(plan.valid_assignments);
    plan.ids_dst.resize(plan.valid_assignments);

    std::array<uint32_t, MiniCpm5MoeContract::kNumRoutedExperts + 1u> write_cursor = plan.expert_bounds;
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const uint32_t row_base = t * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t assign_idx = row_base + k;
            const int32_t eid = selected_experts[assign_idx];
            if (eid >= 0 && static_cast<uint32_t>(eid) < plan.num_experts) {
                const uint32_t slot = write_cursor[static_cast<uint32_t>(eid)]++;
                plan.ids_src1[slot] = t;
                plan.ids_dst[slot]  = assign_idx;
            }
        }
    }

    return plan;
}

// ============================================================================
// 4. Fused SwiGLU + Dynamic Symmetric Per-32 Q8_1 Quantization Epilogue
// ============================================================================

struct BlockQ8_1 {
    uint16_t d = 0u;                                          // fp16 scale = clamp(amax / 127)
    uint16_t s = 0u;                                          // fp16 sum   = clamp(sum(x_0..31))
    int8_t   qs[MiniCpm5MoeContract::kQ8_1GroupSize]{};       // 32 symmetric int8 quantized values
};

static_assert(sizeof(BlockQ8_1) == 36u,
              "BlockQ8_1 must match GGML 36-byte layout (fp16 d, fp16 s, int8 qs[32]).");

/// Fuses `silu(gate[i]) * up[i]` with dynamic symmetric per-32-element Q8_1 quantization.
/// Eliminates the intermediate FP32 global memory roundtrip between gate/up and down_proj.
///
/// @param gate       Input gate projections (length n_elements, multiple of 32).
/// @param up         Input up projections   (length n_elements, multiple of 32).
/// @param out_blocks Output Q8_1 blocks     (length n_elements / 32).
/// @param n_elements Number of scalar elements (must be a multiple of 32).
/// @return           Number of Q8_1 blocks written, or 0 on invalid arguments.
inline size_t fused_swiglu_quant_q8_1_ref(
    const float* gate,
    const float* up,
    BlockQ8_1*   out_blocks,
    size_t       n_elements) noexcept {
    constexpr size_t kGroup = MiniCpm5MoeContract::kQ8_1GroupSize;
    if (gate == nullptr || up == nullptr || out_blocks == nullptr ||
        n_elements == 0u || (n_elements % kGroup) != 0u) {
        return 0u;
    }

    const size_t num_blocks = n_elements / kGroup;
    for (size_t b = 0u; b < num_blocks; ++b) {
        const size_t base = b * kGroup;

        float vals[kGroup];
        float amax = 0.0f;
        float sum  = 0.0f;

        // Register-resident SwiGLU + reduction (zero intermediate FP32 global stores).
        for (size_t j = 0u; j < kGroup; ++j) {
            const float act = detail::silu_f32(gate[base + j]) * up[base + j];
            vals[j] = act;
            sum += act;
            const float abs_act = std::fabs(act);
            if (abs_act > amax) {
                amax = abs_act;
            }
        }

        const float d     = detail::clamp_q8_1_finite(amax / 127.0f);
        const float inv_d = (amax > 0.0f && d > 0.0f) ? (1.0f / d) : 0.0f;

        BlockQ8_1& blk = out_blocks[b];
        blk.d = detail::f16_from_f32(d);
        blk.s = detail::f16_from_f32(detail::clamp_q8_1_finite(sum));

        if (inv_d == 0.0f) {
            std::memset(blk.qs, 0, sizeof(blk.qs));
        } else {
            for (size_t j = 0u; j < kGroup; ++j) {
                const float q = std::roundf(vals[j] * inv_d);
                const float clamped = (q > 127.0f) ? 127.0f : ((q < -127.0f) ? -127.0f : q);
                blk.qs[j] = static_cast<int8_t>(clamped);
            }
        }
    }

    return num_blocks;
}

/// Convenience batched overload for packed (token, expert) slots with n_ff_exp = 512.
inline size_t fused_swiglu_quant_q8_1_ref(
    const float* gate_slots,
    const float* up_slots,
    BlockQ8_1*   out_blocks,
    uint32_t     num_slots,
    uint32_t     n_ff_exp = MiniCpm5MoeContract::kExpertIntermediate) noexcept {
    if (num_slots == 0u || n_ff_exp == 0u) {
        return 0u;
    }
    return fused_swiglu_quant_q8_1_ref(
        gate_slots,
        up_slots,
        out_blocks,
        static_cast<size_t>(num_slots) * static_cast<size_t>(n_ff_exp));
}

/// Reference dequantizer for Q8_1 parity checks (x[j] = d_f16 * qs[j]).
inline void dequantize_q8_1_ref(
    const BlockQ8_1* blocks,
    float*           out,
    size_t           num_blocks) noexcept {
    if (blocks == nullptr || out == nullptr || num_blocks == 0u) {
        return;
    }
    constexpr size_t kGroup = MiniCpm5MoeContract::kQ8_1GroupSize;
    for (size_t b = 0u; b < num_blocks; ++b) {
        const float d = detail::f32_from_f16(blocks[b].d);
        const size_t base = b * kGroup;
        for (size_t j = 0u; j < kGroup; ++j) {
            out[base + j] = d * static_cast<float>(blocks[b].qs[j]);
        }
    }
}

// ============================================================================
// 5. Wave32 MoE Packing Efficiency & GDDR6 Bandwidth Savings Estimator
// ============================================================================

struct Wave32MoePackingEfficiency {
    uint32_t num_tokens                   = 0u;
    uint32_t total_assignments            = 0u;
    uint32_t active_expert_count          = 0u;
    uint32_t skipped_expert_count         = 0u;
    uint32_t wave32_tile_m                = Gfx1101Wave32Spec::kMmqTileM;
    uint64_t total_mmq_tiles              = 0u;

    double avg_tokens_per_active_expert   = 0.0;
    double wave32_mmq_tile_utilization    = 0.0;  // [0.0, 1.0]: real slots / padded M-tile slots
    double active_expert_ratio            = 0.0;  // active_experts / 160

    // GDDR6 traffic breakdown (bytes)
    uint64_t unfused_epilogue_gddr6_bytes = 0u;   // FP32 intermediate write + read + Q8_1 write
    uint64_t fused_epilogue_gddr6_bytes   = 0u;   // Direct Q8_1 write only
    uint64_t gddr6_bytes_saved_fused      = 0u;   // Eliminated FP32 roundtrip (4096 B/slot)
    uint64_t gddr6_bytes_saved_waste_cut  = 0u;   // Eliminated 0-token expert dispatch & padding
    uint64_t total_gddr6_bytes_saved      = 0u;
    double   epilogue_bw_reduction_ratio  = 0.0;  // gddr6_bytes_saved_fused / unfused_epilogue
};

namespace detail {

inline void populate_gddr6_savings(Wave32MoePackingEfficiency& eff, uint64_t slots) noexcept {
    constexpr uint64_t kFp32RowBytes =
        static_cast<uint64_t>(MiniCpm5MoeContract::kExpertIntermediate) * sizeof(float);  // 2048 B
    constexpr uint64_t kQ8_1RowBytes =
        static_cast<uint64_t>(MiniCpm5MoeContract::kQ8_1BlocksPerRow) * sizeof(BlockQ8_1);  // 576 B
    constexpr uint64_t kEmptyExpertDescriptorAndTileBytes = 64u + kQ8_1RowBytes;            // 640 B

    eff.unfused_epilogue_gddr6_bytes = slots * (2u * kFp32RowBytes + kQ8_1RowBytes);
    eff.fused_epilogue_gddr6_bytes   = slots * kQ8_1RowBytes;
    eff.gddr6_bytes_saved_fused      = slots * (2u * kFp32RowBytes);
    eff.gddr6_bytes_saved_waste_cut  =
        static_cast<uint64_t>(eff.skipped_expert_count) * kEmptyExpertDescriptorAndTileBytes;
    eff.total_gddr6_bytes_saved      = eff.gddr6_bytes_saved_fused + eff.gddr6_bytes_saved_waste_cut;
    if (eff.unfused_epilogue_gddr6_bytes > 0u) {
        eff.epilogue_bw_reduction_ratio =
            static_cast<double>(eff.gddr6_bytes_saved_fused) /
            static_cast<double>(eff.unfused_epilogue_gddr6_bytes);
    }
}

}  // namespace detail

/// Estimates Wave32 MMQ tile utilization and GDDR6 bandwidth saved from an actual ExpertBucketPlan.
inline Wave32MoePackingEfficiency estimate_wave32_moe_packing_efficiency(
    const ExpertBucketPlan& plan,
    uint32_t                wave32_tile_m = Gfx1101Wave32Spec::kMmqTileM) noexcept {
    Wave32MoePackingEfficiency eff;
    eff.num_tokens           = plan.num_tokens;
    eff.total_assignments    = plan.valid_assignments;
    eff.active_expert_count  = plan.active_expert_count;
    eff.skipped_expert_count = plan.skipped_expert_count;
    eff.wave32_tile_m        = (wave32_tile_m > 0u) ? wave32_tile_m : Gfx1101Wave32Spec::kMmqTileM;

    if (plan.num_experts > 0u) {
        eff.active_expert_ratio =
            static_cast<double>(plan.active_expert_count) / static_cast<double>(plan.num_experts);
    }

    if (plan.active_expert_count > 0u) {
        eff.avg_tokens_per_active_expert =
            static_cast<double>(plan.valid_assignments) / static_cast<double>(plan.active_expert_count);
    }

    uint64_t padded_tile_slots = 0u;
    for (uint32_t i = 0u; i < plan.active_expert_count; ++i) {
        const uint32_t cnt = plan.active_spans[i].count;
        const uint32_t tiles = (cnt + eff.wave32_tile_m - 1u) / eff.wave32_tile_m;
        eff.total_mmq_tiles += tiles;
        padded_tile_slots += static_cast<uint64_t>(tiles) * static_cast<uint64_t>(eff.wave32_tile_m);
    }

    if (padded_tile_slots > 0u) {
        eff.wave32_mmq_tile_utilization =
            static_cast<double>(plan.valid_assignments) / static_cast<double>(padded_tile_slots);
    }

    detail::populate_gddr6_savings(eff, plan.valid_assignments);
    return eff;
}

/// Analytical Wave32 packing estimator for decode (N=1), DSpark verify (N=7), and prefill (N=128..2048)
/// assuming uniform routing E[active] = E * (1 - (1 - top_k / E)^N).
inline Wave32MoePackingEfficiency estimate_wave32_moe_packing_efficiency(
    uint32_t num_tokens,
    uint32_t top_k         = MiniCpm5MoeContract::kTopKExperts,
    uint32_t num_experts   = MiniCpm5MoeContract::kNumRoutedExperts,
    uint32_t wave32_tile_m = Gfx1101Wave32Spec::kMmqTileM) noexcept {
    Wave32MoePackingEfficiency eff;
    eff.num_tokens        = num_tokens;
    eff.total_assignments = num_tokens * top_k;
    eff.wave32_tile_m     = (wave32_tile_m > 0u) ? wave32_tile_m : Gfx1101Wave32Spec::kMmqTileM;

    if (num_tokens == 0u || top_k == 0u || num_experts == 0u) {
        eff.skipped_expert_count = num_experts;
        return eff;
    }

    const double p_miss = 1.0 - (static_cast<double>(top_k) / static_cast<double>(num_experts));
    const double expected_active_f =
        static_cast<double>(num_experts) * (1.0 - std::pow(p_miss, static_cast<double>(num_tokens)));
    const uint32_t expected_active = static_cast<uint32_t>(
        std::min<double>(static_cast<double>(num_experts), std::max<double>(1.0, std::round(expected_active_f))));

    eff.active_expert_count  = expected_active;
    eff.skipped_expert_count = num_experts - expected_active;
    eff.active_expert_ratio  = static_cast<double>(expected_active) / static_cast<double>(num_experts);
    eff.avg_tokens_per_active_expert =
        static_cast<double>(eff.total_assignments) / static_cast<double>(expected_active);

    const uint32_t avg_ceil_tiles_per_expert = static_cast<uint32_t>(
        std::ceil(eff.avg_tokens_per_active_expert / static_cast<double>(eff.wave32_tile_m)));
    eff.total_mmq_tiles =
        static_cast<uint64_t>(expected_active) * static_cast<uint64_t>(std::max(1u, avg_ceil_tiles_per_expert));
    const uint64_t padded_slots = eff.total_mmq_tiles * static_cast<uint64_t>(eff.wave32_tile_m);
    eff.wave32_mmq_tile_utilization =
        (padded_slots > 0u)
            ? std::min(1.0, static_cast<double>(eff.total_assignments) / static_cast<double>(padded_slots))
            : 0.0;

    detail::populate_gddr6_savings(eff, eff.total_assignments);
    return eff;
}

}  // namespace minicpm5_moe_batch_pack
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_MOE_BATCH_PACK_HPP
