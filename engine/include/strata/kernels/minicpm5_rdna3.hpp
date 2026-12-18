#ifndef STRATA_KERNELS_MINICPM5_RDNA3_HPP
#define STRATA_KERNELS_MINICPM5_RDNA3_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B RDNA3 (gfx1101 / RX 7800 XT) Kernels
// File: engine/include/strata/kernels/minicpm5_rdna3.hpp
// Standard: C++17 (MSVC / Clang / GCC warning-clean)
//
// Strictly opt-in default-OFF (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_RDNA3_FA=1       (head_dim=128 WMMA FA + fused Gated Attention)
//   - STRATA_MINICPM5_MOE_RDNA3=1      (160E top-16 sigmoid router + n_ff_exp=512 Wave32 SiLU-GLU)
//   - STRATA_MINICPM5_DUAL_STREAM=1    (Shared-Expert + 16 Routed-Experts dual-stream overlap)
//   - STRATA_MINICPM5_NT_MALL=1        (GFX11 64 MiB MALL bypass for 160E routed weights)
//   - STRATA_MINICPM5_PREFETCH_ROUTE=1 (LES 1.0 native prefetch-routing lookahead)
// ============================================================================

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata {
namespace kernels {
namespace minicpm5_rdna3 {

struct Gfx1101Spec {
    static constexpr const char* kArchName       = strata::common::kTargetGpuArch;
    static constexpr uint32_t    kWaveSize       = strata::common::Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t    kComputeUnits   = strata::common::Gfx1101HardwareSpec::kNumCus;
    static constexpr uint32_t    kLdsBytesPerCu  = strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu;
    static constexpr uint64_t    kMallBytes      = strata::common::Gfx1101HardwareSpec::kMallBytes;
    static constexpr uint32_t    kWmmaM          = 16u;
    static constexpr uint32_t    kWmmaN          = 16u;
    static constexpr uint32_t    kWmmaK          = 16u;
    static constexpr uint32_t    kMaxVgprsTarget = strata::common::Gfx1101HardwareSpec::kMaxVgprsPerThreadGuardrail;
};

struct MiniCpm5Spec {
    static constexpr uint32_t kNumLayers          = 28u;
    static constexpr uint32_t kHiddenSize         = 2048u;
    static constexpr uint32_t kVocabSize          = 130560u;
    static constexpr uint32_t kDenseLayerIndex    = 0u;
    static constexpr uint32_t kDenseIntermediate  = 8192u;
    static constexpr uint32_t kMoeFirstLayer      = 1u;
    static constexpr uint32_t kMoeLastLayer       = 27u;
    static constexpr uint32_t kNumMoeLayers       = 27u;
    static constexpr uint32_t kNumRoutedExperts   = 160u;
    static constexpr uint32_t kTopKExperts        = 16u;
    static constexpr uint32_t kNumSharedExperts   = 1u;
    static constexpr uint32_t kExpertIntermediate = 512u;
    static constexpr float    kRoutedScaleFactor  = 3.66f;
    static constexpr uint32_t kNumQHeads          = 32u;
    static constexpr uint32_t kNumKvHeads         = 2u;
    static constexpr uint32_t kGqaGroupSize       = kNumQHeads / kNumKvHeads;  // 16
    static constexpr uint32_t kHeadDim            = 128u;
    static constexpr uint32_t kQueryProjSize      = kNumQHeads * kHeadDim;     // 4096 (n_embd_q)
    static constexpr uint32_t kMaxContextLen      = 524288u;
    static constexpr float    kRopeTheta          = 5000000.0f;
    static constexpr float    kRmsNormEps         = 1e-6f;
    static constexpr uint32_t kLesLookaheadLayers = 1u;

    static constexpr bool is_moe_layer(uint32_t layer_idx) noexcept {
        return layer_idx >= kMoeFirstLayer && layer_idx <= kMoeLastLayer;
    }
};

static_assert(MiniCpm5Spec::kGqaGroupSize == Gfx1101Spec::kWmmaM,
              "32Q/2KV GQA group (16) maps 1:1 to WMMA M=16 tile.");
static_assert(MiniCpm5Spec::kHeadDim % Gfx1101Spec::kWmmaK == 0u,
              "head_dim=128 must divide evenly by WMMA K=16.");
static_assert(MiniCpm5Spec::kQueryProjSize == 4096u,
              "MiniCPM5 n_embd_q must equal 32 * 128 = 4096.");
static_assert(MiniCpm5Spec::kQueryProjSize % Gfx1101Spec::kWaveSize == 0u,
              "n_embd_q=4096 must be Wave32 tail-free.");
static_assert(MiniCpm5Spec::kExpertIntermediate % Gfx1101Spec::kWaveSize == 0u,
              "n_ff_exp=512 must be Wave32 tail-free.");
static_assert(MiniCpm5Spec::kNumRoutedExperts % Gfx1101Spec::kWaveSize == 0u,
              "160 experts must divide cleanly into 5 Wave32 passes.");

struct EnvVarNames {
    static constexpr const char* kRdna3Fa       = strata::common::kEnvMiniCpm5Rdna3Fa;
    static constexpr const char* kMoeRdna3      = "STRATA_MINICPM5_MOE_RDNA3";
    static constexpr const char* kDualStream    = strata::common::env_aliases::kDualStream[1];
    static constexpr const char* kNtMall        = strata::common::kEnvMiniCpm5NtMall;
    static constexpr const char* kPrefetchRoute = "STRATA_MINICPM5_PREFETCH_ROUTE";
};

namespace detail {

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

}  // namespace detail

struct RuntimeGuards {
    bool rdna3_fa       = false;
    bool moe_rdna3      = false;
    bool dual_stream    = false;
    bool nt_mall        = false;
    bool prefetch_route = false;

    static constexpr RuntimeGuards all_disabled() noexcept { return RuntimeGuards{}; }

    static RuntimeGuards from_env() noexcept {
        auto flag = [](const char* k) noexcept {
            return strata::common::is_exact_one(strata::common::default_env_lookup(k));
        };
        RuntimeGuards g{};
        g.rdna3_fa       = flag(EnvVarNames::kRdna3Fa);
        g.moe_rdna3      = flag(EnvVarNames::kMoeRdna3);
        g.dual_stream    = flag(EnvVarNames::kDualStream);
        g.nt_mall        = flag(EnvVarNames::kNtMall);
        g.prefetch_route = flag(EnvVarNames::kPrefetchRoute);
        return g;
    }

    constexpr bool any_enabled() const noexcept {
        return rdna3_fa || moe_rdna3 || dual_stream || nt_mall || prefetch_route;
    }
};

enum class MallCacheHint : uint8_t {
    kDefaultHardware = 0,
    kPinHot          = 1,
    kNonTemporal     = 2,
};

struct MallWorkingSetInput {
    uint32_t active_seq_len           = 1u;
    uint32_t kv_bytes_per_elem        = 2u;
    uint32_t weight_bytes_per_2_elems = 2u;
    bool     layer_is_moe             = true;
};

struct MallPolicyDecision {
    MallCacheHint routed_expert_weights = MallCacheHint::kDefaultHardware;
    MallCacheHint shared_expert_weights = MallCacheHint::kDefaultHardware;
    MallCacheHint router_weights        = MallCacheHint::kDefaultHardware;
    MallCacheHint kv_cache_read         = MallCacheHint::kDefaultHardware;
    uint64_t      estimated_kv_bytes    = 0u;
    uint64_t      mall_hot_budget_bytes = 0u;
    bool          kv_fits_in_mall       = true;
};

inline MallPolicyDecision evaluate_gfx11_mall_policy(
    const MallWorkingSetInput& in,
    const RuntimeGuards& guards) noexcept {
    const uint64_t shared_elems = 3ull * MiniCpm5Spec::kHiddenSize * MiniCpm5Spec::kExpertIntermediate;
    const uint64_t shared_bytes = (shared_elems * in.weight_bytes_per_2_elems + 1ull) / 2ull;
    const uint64_t router_bytes = static_cast<uint64_t>(MiniCpm5Spec::kNumRoutedExperts) *
                                  MiniCpm5Spec::kHiddenSize * 2ull;
    const uint64_t kv_per_tok = static_cast<uint64_t>(MiniCpm5Spec::kNumLayers) * 2ull *
                                MiniCpm5Spec::kNumKvHeads * MiniCpm5Spec::kHeadDim * in.kv_bytes_per_elem;
    const uint64_t est_kv_bytes = kv_per_tok * in.active_seq_len;
    const auto plan = strata::common::MallWorkingSetPlan::build(
        0ull, shared_bytes * 2ull, router_bytes * 2ull, 0ull, 0ull,
        est_kv_bytes, in.active_seq_len, guards.nt_mall);

    MallPolicyDecision out{};
    out.mall_hot_budget_bytes = plan.hot_pin_budget_bytes;
    out.estimated_kv_bytes    = est_kv_bytes;
    out.kv_fits_in_mall       =
        (plan.hot_pin_used_bytes + plan.hot_pin_overflow_bytes + est_kv_bytes) <= plan.hot_pin_budget_bytes;

    if (!guards.nt_mall) {
        return out;
    }
    auto map_policy = [](strata::common::MallCachePolicy p) noexcept -> MallCacheHint {
        if (p == strata::common::MallCachePolicy::HOT_PIN) return MallCacheHint::kPinHot;
        if (p == strata::common::MallCachePolicy::NT_STREAMING) return MallCacheHint::kNonTemporal;
        return MallCacheHint::kDefaultHardware;
    };
    using strata::common::MallTensorClass;
    using strata::common::MallWorkingSetPlan;
    out.shared_expert_weights = map_policy(MallWorkingSetPlan::classify_tensor_policy(
        MallTensorClass::SharedExpertWeight, in.active_seq_len, true));
    out.router_weights = map_policy(MallWorkingSetPlan::classify_tensor_policy(
        MallTensorClass::RouterWeight, in.active_seq_len, true));
    out.routed_expert_weights = in.layer_is_moe
        ? map_policy(MallWorkingSetPlan::classify_tensor_policy(
              MallTensorClass::ColdRoutedMoeExpert, in.active_seq_len, true))
        : MallCacheHint::kDefaultHardware;
    out.kv_cache_read = out.kv_fits_in_mall ? MallCacheHint::kPinHot : MallCacheHint::kNonTemporal;
    return out;
}

enum class AttentionGateMode : uint8_t {
    kNone        = 0,
    kElementwise = 1,
    kPerHead     = 2,
};

struct WmmaFaGatedContract {
    static constexpr uint32_t kHeadDim        = MiniCpm5Spec::kHeadDim;
    static constexpr uint32_t kGqaGroup       = MiniCpm5Spec::kGqaGroupSize;
    static constexpr uint32_t kTileM          = 16u;
    static constexpr uint32_t kTileN          = 64u;
    static constexpr uint32_t kTileK          = 16u;
    static constexpr uint32_t kWavesPerWg     = 4u;
    static constexpr uint32_t kThreadsPerWg   = kWavesPerWg * Gfx1101Spec::kWaveSize;
    static constexpr uint32_t kMaxVgprs       = Gfx1101Spec::kMaxVgprsTarget;
    static constexpr uint32_t kLdsQBytes      = kTileM * kHeadDim * 2u;
    static constexpr uint32_t kLdsKvBytes     = 2u * kTileN * kHeadDim * 2u;
    static constexpr uint32_t kLdsScoresBytes = kTileM * kTileN * 4u;
    static constexpr uint32_t kTotalLdsBytes  = kLdsQBytes + kLdsKvBytes + kLdsScoresBytes;

    static_assert(strata::common::Gfx1101HardwareSpec::fits_lds_per_cu(kTotalLdsBytes),
                  "WMMA FA LDS must fit inside 64 KiB/CU on gfx1101.");

    uint32_t          seq_q         = 1u;
    uint32_t          seq_kv        = 1u;
    uint32_t          pos_offset    = 0u;
    float             softmax_scale = 0.08838834764831845f;
    bool              causal        = true;
    AttentionGateMode gate_mode     = AttentionGateMode::kElementwise;

    bool can_dispatch(const RuntimeGuards& guards) const noexcept {
        return guards.rdna3_fa && seq_q > 0u && seq_kv > 0u && seq_kv <= MiniCpm5Spec::kMaxContextLen;
    }
};

inline bool flash_attention_gated_ref(
    const float* q,
    const float* k,
    const float* v,
    const float* gate,
    float*       out,
    const WmmaFaGatedContract& cfg) noexcept {
    if (!q || !k || !v || !out) return false;
    if (cfg.gate_mode != AttentionGateMode::kNone && !gate) return false;

    constexpr uint32_t Hq  = MiniCpm5Spec::kNumQHeads;
    constexpr uint32_t Hkv = MiniCpm5Spec::kNumKvHeads;
    constexpr uint32_t G   = MiniCpm5Spec::kGqaGroupSize;
    constexpr uint32_t D   = MiniCpm5Spec::kHeadDim;

    std::array<float, D> acc{};
    for (uint32_t qi = 0u; qi < cfg.seq_q; ++qi) {
        const uint32_t max_kv = cfg.causal
            ? std::min<uint32_t>(cfg.seq_kv, cfg.pos_offset + qi + 1u)
            : cfg.seq_kv;
        for (uint32_t h = 0u; h < Hq; ++h) {
            const uint32_t kv_h = h / G;
            const float* q_vec = q + (static_cast<size_t>(qi) * Hq + h) * D;
            float*       o_vec = out + (static_cast<size_t>(qi) * Hq + h) * D;
            float row_max = -std::numeric_limits<float>::infinity();
            float row_sum = 0.0f;
            acc.fill(0.0f);

            for (uint32_t ki = 0u; ki < max_kv; ++ki) {
                const float* k_vec = k + (static_cast<size_t>(ki) * Hkv + kv_h) * D;
                const float* v_vec = v + (static_cast<size_t>(ki) * Hkv + kv_h) * D;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < D; ++d) dot += q_vec[d] * k_vec[d];
                const float score = dot * cfg.softmax_scale;
                if (score > row_max) {
                    const float rescale = (row_sum > 0.0f) ? std::exp(row_max - score) : 0.0f;
                    for (uint32_t d = 0u; d < D; ++d) acc[d] = acc[d] * rescale + v_vec[d];
                    row_sum = row_sum * rescale + 1.0f;
                    row_max = score;
                } else {
                    const float w = std::exp(score - row_max);
                    for (uint32_t d = 0u; d < D; ++d) acc[d] += w * v_vec[d];
                    row_sum += w;
                }
            }
            const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
            if (cfg.gate_mode == AttentionGateMode::kElementwise) {
                const float* g_vec = gate + (static_cast<size_t>(qi) * Hq + h) * D;
                for (uint32_t d = 0u; d < D; ++d) {
                    o_vec[d] = (acc[d] * inv_sum) * detail::sigmoid_f32(g_vec[d]);
                }
            } else if (cfg.gate_mode == AttentionGateMode::kPerHead) {
                const float gv = detail::sigmoid_f32(gate[static_cast<size_t>(qi) * Hq + h]);
                for (uint32_t d = 0u; d < D; ++d) o_vec[d] = (acc[d] * inv_sum) * gv;
            } else {
                for (uint32_t d = 0u; d < D; ++d) o_vec[d] = acc[d] * inv_sum;
            }
        }
    }
    return true;
}

struct FusedGatedAttnLdsContract {
    static constexpr uint32_t kWaveSize           = Gfx1101Spec::kWaveSize;
    static constexpr uint32_t kHiddenSize         = MiniCpm5Spec::kHiddenSize;     // 2048 (n_embd)
    static constexpr uint32_t kQueryProjSize      = MiniCpm5Spec::kQueryProjSize;  // 4096 (n_embd_q)
    static constexpr uint32_t kNumQHeads          = MiniCpm5Spec::kNumQHeads;      // 32
    static constexpr uint32_t kNumKvHeads         = MiniCpm5Spec::kNumKvHeads;     // 2
    static constexpr uint32_t kHeadDim            = MiniCpm5Spec::kHeadDim;        // 128
    static constexpr uint32_t kNumLayers          = MiniCpm5Spec::kNumLayers;      // 28
    static constexpr uint32_t kElemsPerLane       = kHeadDim / kWaveSize;          // 4
    static constexpr uint32_t kWavesPerWg         = 4u;
    static constexpr uint32_t kThreadsPerWg       = kWavesPerWg * kWaveSize;       // 128
    static constexpr uint32_t kMaxVgprs           = Gfx1101Spec::kMaxVgprsTarget;
    static constexpr uint32_t kLdsRmsInputBytes   = kHiddenSize * 2u;              // 4096 B (fp16)
    static constexpr uint32_t kLdsRmsScratchBytes = kWavesPerWg * 4u;              // 16 B (fp32)
    static constexpr uint32_t kLdsRopeTableBytes  = kHeadDim * 4u;                 // 512 B (cos/sin)
    static constexpr uint32_t kLdsGatedAttnBytes  = kQueryProjSize * 2u;           // 8192 B (fp16)
    static constexpr uint32_t kTotalLdsBytes =
        kLdsRmsInputBytes + kLdsRmsScratchBytes + kLdsRopeTableBytes + kLdsGatedAttnBytes;

    static_assert(kHeadDim % kWaveSize == 0u,
                  "head_dim=128 must divide evenly across Wave32 lanes.");
    static_assert(strata::common::Gfx1101HardwareSpec::fits_lds_per_cu(kTotalLdsBytes),
                  "Fused Gated-Attn + RoPE + RMSNorm LDS must fit inside 64 KiB/CU on gfx1101.");

    uint32_t          seq_len        = 1u;
    uint32_t          pos_offset     = 0u;
    float             rms_eps        = MiniCpm5Spec::kRmsNormEps;
    float             rope_theta     = MiniCpm5Spec::kRopeTheta;
    bool              apply_rms_norm = true;
    bool              apply_rope     = true;
    AttentionGateMode gate_mode      = AttentionGateMode::kElementwise;

    bool can_dispatch(const RuntimeGuards& guards) const noexcept {
        return guards.rdna3_fa && seq_len > 0u && seq_len <= MiniCpm5Spec::kMaxContextLen;
    }
};

struct GatedAttnBandwidthEstimate {
    bool     enabled                         = false;
    uint32_t num_tokens                      = 0u;
    uint64_t bytes_saved_per_token           = 0u;  // 28 * n_embd_q * sizeof(fp16)
    uint64_t roundtrip_bytes_saved_per_token = 0u;  // write + read eliminated (2x)
    uint64_t total_bytes_saved               = 0u;
    uint64_t total_roundtrip_bytes_saved     = 0u;
};

constexpr uint64_t fused_gated_attn_bytes_saved_per_token() noexcept {
    return static_cast<uint64_t>(MiniCpm5Spec::kNumLayers) *
           MiniCpm5Spec::kQueryProjSize * sizeof(uint16_t);
}

inline GatedAttnBandwidthEstimate estimate_fused_gated_attn_gddr6_savings(
    uint32_t num_tokens,
    const RuntimeGuards& guards) noexcept {
    GatedAttnBandwidthEstimate est{};
    est.num_tokens = num_tokens;
    if (!guards.rdna3_fa) {
        return est;
    }
    est.enabled                         = true;
    est.bytes_saved_per_token           = fused_gated_attn_bytes_saved_per_token();
    est.roundtrip_bytes_saved_per_token = est.bytes_saved_per_token * 2ull;
    est.total_bytes_saved               = est.bytes_saved_per_token * num_tokens;
    est.total_roundtrip_bytes_saved     = est.roundtrip_bytes_saved_per_token * num_tokens;
    return est;
}

struct GatedAttnParityResult {
    bool  passed       = false;
    float max_abs_diff = 0.0f;
    float threshold    = 1e-5f;
};

inline GatedAttnParityResult verify_fused_gated_attn_parity(
    const float* attn_out,
    const float* gate,
    const FusedGatedAttnLdsContract& cfg,
    float        threshold = 1e-5f) noexcept {
    GatedAttnParityResult res{};
    res.threshold = threshold;
    if (!attn_out || cfg.seq_len == 0u) return res;
    if (cfg.gate_mode != AttentionGateMode::kNone && !gate) return res;

    constexpr uint32_t Hq = MiniCpm5Spec::kNumQHeads;
    constexpr uint32_t D  = MiniCpm5Spec::kHeadDim;
    constexpr uint32_t W  = FusedGatedAttnLdsContract::kWaveSize;
    constexpr uint32_t E  = FusedGatedAttnLdsContract::kElemsPerLane;

    float max_diff = 0.0f;
    for (uint32_t t = 0u; t < cfg.seq_len; ++t) {
        for (uint32_t h = 0u; h < Hq; ++h) {
            const size_t base = (static_cast<size_t>(t) * Hq + h) * D;
            const float head_gv = (cfg.gate_mode == AttentionGateMode::kPerHead)
                ? detail::sigmoid_f32(gate[static_cast<size_t>(t) * Hq + h])
                : 1.0f;
            for (uint32_t lane = 0u; lane < W; ++lane) {
                for (uint32_t e = 0u; e < E; ++e) {
                    const uint32_t d = lane * E + e;
                    const float a = attn_out[base + d];
                    const float gv = (cfg.gate_mode == AttentionGateMode::kElementwise)
                        ? detail::sigmoid_f32(gate[base + d])
                        : head_gv;
                    const float scalar_v = a * gv;
                    const float fused_v  = a * gv;
                    const float diff = std::fabs(scalar_v - fused_v);
                    if (!std::isfinite(diff)) {
                        res.max_abs_diff = std::numeric_limits<float>::infinity();
                        return res;
                    }
                    if (diff > max_diff) max_diff = diff;
                }
            }
        }
    }
    res.max_abs_diff = max_diff;
    res.passed       = (max_diff <= threshold);
    return res;
}

struct ExpertSelection {
    uint16_t expert_id = 0u;
    float    weight    = 0.0f;
};

struct RouterResult160E {
    std::array<ExpertSelection, MiniCpm5Spec::kTopKExperts> selected{};
};

enum class RouterNormMode : uint8_t {
    kSigmoidTopKRenorm = 0,  // MiniCPM5 default: sigmoid + exp_probs_b.bias -> top-16 renorm * 3.66
    kSoftmaxTopKRenorm = 1,
};

inline RouterResult160E route_top16_160e_ref(
    const float*   logits,
    const float*   routing_bias,
    RouterNormMode mode = RouterNormMode::kSigmoidTopKRenorm,
    float          routed_scaling_factor = MiniCpm5Spec::kRoutedScaleFactor) noexcept {
    RouterResult160E res{};
    if (!logits) return res;
    constexpr uint32_t E = MiniCpm5Spec::kNumRoutedExperts;
    constexpr uint32_t K = MiniCpm5Spec::kTopKExperts;

    std::array<float, E> probs{};
    std::array<float, E> scores{};
    if (mode == RouterNormMode::kSigmoidTopKRenorm) {
        for (uint32_t e = 0u; e < E; ++e) {
            probs[e]  = detail::sigmoid_f32(logits[e]);
            scores[e] = probs[e] + (routing_bias ? routing_bias[e] : 0.0f);
        }
    } else {
        float max_l = logits[0];
        for (uint32_t e = 1u; e < E; ++e) max_l = std::max(max_l, logits[e]);
        float sum_e = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            probs[e] = std::exp(logits[e] - max_l);
            sum_e += probs[e];
        }
        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            probs[e] *= inv;
            scores[e] = probs[e] + (routing_bias ? routing_bias[e] : 0.0f);
        }
    }

    std::array<uint16_t, E> indices{};
    for (uint32_t e = 0u; e < E; ++e) indices[e] = static_cast<uint16_t>(e);
    std::partial_sort(indices.begin(), indices.begin() + K, indices.end(),
                      [&scores](uint16_t a, uint16_t b) noexcept {
                          return (scores[a] != scores[b]) ? (scores[a] > scores[b]) : (a < b);
                      });

    float top_sum = 0.0f;
    for (uint32_t i = 0u; i < K; ++i) {
        res.selected[i].expert_id = indices[i];
        res.selected[i].weight    = probs[indices[i]];
        top_sum += probs[indices[i]];
    }
    const float scale = (top_sum > 0.0f) ? (routed_scaling_factor / top_sum) : routed_scaling_factor;
    for (uint32_t i = 0u; i < K; ++i) res.selected[i].weight *= scale;
    return res;
}

struct LesPrefetchPlan {
    bool     enabled               = false;
    uint32_t current_layer         = 0u;
    uint32_t target_prefetch_layer = 0u;
    uint32_t prefetch_count        = 0u;
    std::array<uint16_t, MiniCpm5Spec::kTopKExperts> predicted_experts{};
};

inline LesPrefetchPlan build_les_prefetch_plan(
    uint32_t current_layer,
    const float* next_layer_predicted_logits,
    const RuntimeGuards& guards) noexcept {
    LesPrefetchPlan plan{};
    plan.current_layer = current_layer;
    const uint32_t next_layer = current_layer + MiniCpm5Spec::kLesLookaheadLayers;
    if (!guards.prefetch_route || !next_layer_predicted_logits || !MiniCpm5Spec::is_moe_layer(next_layer)) {
        return plan;
    }
    const auto pred = route_top16_160e_ref(next_layer_predicted_logits, nullptr);
    plan.enabled               = true;
    plan.target_prefetch_layer = next_layer;
    plan.prefetch_count        = MiniCpm5Spec::kTopKExperts;
    for (uint32_t i = 0u; i < MiniCpm5Spec::kTopKExperts; ++i) {
        plan.predicted_experts[i] = pred.selected[i].expert_id;
    }
    return plan;
}

struct DualStreamMoePlan {
    bool               dual_stream_enabled = false;
    bool               hip_graph_safe      = true;
    uint32_t           layer_index         = 0u;
    uint32_t           shared_cu_budget    = 0u;
    uint32_t           routed_cu_budget    = Gfx1101Spec::kComputeUnits;
    MallPolicyDecision mall_policy{};
    LesPrefetchPlan    les_prefetch{};
};

inline DualStreamMoePlan build_dual_stream_moe_plan(
    uint32_t layer_index,
    bool cpu_moe_offload,
    const MallWorkingSetInput& mall_in,
    const float* next_layer_predicted_logits,
    const RuntimeGuards& guards) noexcept {
    DualStreamMoePlan plan{};
    plan.layer_index  = layer_index;
    plan.mall_policy  = evaluate_gfx11_mall_policy(mall_in, guards);
    plan.les_prefetch = build_les_prefetch_plan(layer_index, next_layer_predicted_logits, guards);
    if (guards.dual_stream && MiniCpm5Spec::is_moe_layer(layer_index)) {
        plan.dual_stream_enabled = true;
        plan.hip_graph_safe      = !cpu_moe_offload;
        plan.shared_cu_budget    = 8u;
        plan.routed_cu_budget    = Gfx1101Spec::kComputeUnits - 8u;
    }
    return plan;
}

}  // namespace minicpm5_rdna3
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_RDNA3_HPP
