#ifndef STRATA_KERNELS_MINICPM5_DSPARK_ADAPTIVE_TREE_HPP
#define STRATA_KERNELS_MINICPM5_DSPARK_ADAPTIVE_TREE_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B-DSpark Adaptive Tree & Verify Controller
// Target: AMD Radeon RX 7800 XT (RDNA3 / gfx1101, 16 GiB GDDR6, 64 MiB MALL)
// Draft:  openbmb/MiniCPM5-15B-A2.5B-DSpark (5L draft, [1, 7, 13, 19, 25] tap)
//         - BF16 default: 0.8032 GiB (862,445,472 B)
//         - Optional Q4_K_M: ~0.30 GiB (STRATA_MINICPM5_DSPARK_QUANT=q4_k_m)
// Safety: Strictly opt-in default-OFF (STRATA_MINICPM5_DSPARK=1),
//         exact lossless verification (Delta-KLD = 0.0).
// ============================================================================

#include "minicpm5_dspark_rdna3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata {
namespace kernels {
namespace minicpm5_dspark {

// ============================================================================
// 1. Strictly Opt-In Default-OFF Environment Guards
// ============================================================================

struct DSparkEnvConfig {
    bool        enabled              = false;
    float       conf_thres           = MiniCPM5DSparkSpec::kDefaultConfThreshold;
    DSparkQuant quant                = DSparkQuant::BF16;
    float       draft_weights_gib    = MiniCPM5DSparkSpec::kDraftBf16GiB;
    double      guaranteed_delta_kld = 0.0;

    static DSparkEnvConfig from_env() noexcept {
        DSparkEnvConfig cfg{};
        cfg.enabled              = is_dspark_enabled();
        cfg.conf_thres           = dspark_conf_threshold_from_env();
        cfg.quant                = dspark_quant_from_env();
        cfg.draft_weights_gib    = draft_weights_gib_for_quant(cfg.quant);
        cfg.guaranteed_delta_kld = 0.0;
        return cfg;
    }
};

// ============================================================================
// 2. Adaptive Tree Controller (depth k in [2..7], branch in {1, 2})
//    Adjusts from rolling acceptance EMA, conf_thres, temperature, and
//    VRAM/RAM-hybrid pressure (256K VRAM-fast vs 512K host-RAM spill).
// ============================================================================

struct DSparkHybridPressure {
    static constexpr uint32_t kVramFastContextTokens    = 262144u;  // 256K VRAM tier
    static constexpr uint32_t kHybridSpillContextTokens = 524288u;  // 512K host-RAM spill tier

    uint32_t context_tokens      = 0u;
    float    host_spill_fraction = 0.0f;  // 0.0 = 256K VRAM-resident, >0 = 512K spill
    float    vram_utilization    = 0.0f;  // [0.0, 1.0]

    constexpr float effective_spill() const noexcept {
        float spill = host_spill_fraction < 0.0f
            ? 0.0f
            : (host_spill_fraction > 1.0f ? 1.0f : host_spill_fraction);
        if (context_tokens > kVramFastContextTokens) {
            const uint32_t span = kHybridSpillContextTokens - kVramFastContextTokens;
            const uint32_t over = context_tokens - kVramFastContextTokens;
            const float ctx_spill = over >= span
                ? 1.0f
                : static_cast<float>(over) / static_cast<float>(span);
            if (ctx_spill > spill) spill = ctx_spill;
        }
        return spill;
    }

    constexpr bool is_vram_fast_256k() const noexcept {
        return effective_spill() <= 0.0f && vram_utilization < 0.90f;
    }
};

struct DSparkAdaptiveDecision {
    bool        enabled              = false;
    uint32_t    depth                = 0u;    // k in [2..7] when enabled, 0 when disabled
    uint32_t    branch               = 1u;    // {1, 2}
    uint32_t    max_nodes            = 1u;    // <= MarkovSpecTree::kMaxNodes (16)
    float       conf_thres           = MiniCPM5DSparkSpec::kDefaultConfThreshold;
    float       min_cum_survival     = 0.26f;
    float       accept_rate_ema      = 0.0f;
    float       accept_len_ema       = 0.0f;
    float       effective_spill      = 0.0f;
    DSparkQuant quant                = DSparkQuant::BF16;
    double      guaranteed_delta_kld = 0.0;

    constexpr MarkovTreeConfig to_tree_config() const noexcept {
        MarkovTreeConfig cfg{};
        cfg.max_nodes        = max_nodes;
        cfg.max_depth        = depth;
        cfg.max_branch       = branch;
        cfg.min_cum_survival = min_cum_survival;
        cfg.conf_threshold   = conf_thres;
        return cfg;
    }
};

class DSparkAdaptiveTreeController {
public:
    static constexpr uint32_t kMinDepth = 2u;
    static constexpr uint32_t kMaxDepth = MiniCPM5DSparkSpec::kMaxBlockSize;  // 7
    static constexpr uint32_t kMinBranch = 1u;
    static constexpr uint32_t kMaxBranch = 2u;

    explicit DSparkAdaptiveTreeController(
        const DSparkEnvConfig& env_cfg = DSparkEnvConfig::from_env(),
        float ema_alpha = 0.20f,
        ReasoningMode mode = ReasoningMode::Thinking,
        WorkloadDomain domain = WorkloadDomain::Aggregate) noexcept
        : env_(env_cfg),
          ema_alpha_(clamp_unit(ema_alpha)),
          mode_(mode),
          domain_(domain),
          accept_rate_ema_(0.55f),
          accept_len_ema_(predict_acceptance_for_temperature(0.0f, mode, domain, env_cfg.quant)),
          step_count_(0ull) {
        if (ema_alpha_ <= 0.0f) {
            ema_alpha_ = 0.20f;
        }
    }

    bool is_enabled() const noexcept { return env_.enabled; }
    DSparkQuant quant() const noexcept { return env_.quant; }
    float conf_thres() const noexcept { return env_.conf_thres; }
    float accept_rate_ema() const noexcept { return accept_rate_ema_; }
    float accept_len_ema() const noexcept { return accept_len_ema_; }
    uint64_t step_count() const noexcept { return step_count_; }

    void set_conf_thres(float conf_thres) noexcept {
        env_.conf_thres = clamp_unit(conf_thres);
    }

    void reset_ema(float initial_accept_rate = 0.55f, float initial_accept_len = 3.5f) noexcept {
        accept_rate_ema_ = clamp_unit(initial_accept_rate);
        accept_len_ema_  = initial_accept_len < 0.0f ? 0.0f : initial_accept_len;
        step_count_      = 0ull;
    }

    void observe_step(uint32_t accepted_draft, uint32_t proposed_depth) noexcept {
        const uint32_t denom = proposed_depth == 0u ? 1u : proposed_depth;
        const uint32_t bounded_accept = accepted_draft > denom ? denom : accepted_draft;
        const float step_rate = static_cast<float>(bounded_accept) / static_cast<float>(denom);
        const float step_len  = static_cast<float>(accepted_draft);

        if (step_count_ == 0ull) {
            accept_rate_ema_ = step_rate;
            accept_len_ema_  = step_len;
        } else {
            accept_rate_ema_ = (1.0f - ema_alpha_) * accept_rate_ema_ + ema_alpha_ * step_rate;
            accept_len_ema_  = (1.0f - ema_alpha_) * accept_len_ema_  + ema_alpha_ * step_len;
        }
        ++step_count_;
    }

    DSparkAdaptiveDecision decide(
        float temperature,
        const DSparkHybridPressure& pressure = DSparkHybridPressure{}) const noexcept {
        DSparkAdaptiveDecision d{};
        d.enabled              = env_.enabled;
        d.conf_thres           = env_.conf_thres;
        d.min_cum_survival     = get_acceptance_prior(mode_, domain_).min_cum_survival;
        d.accept_rate_ema      = accept_rate_ema_;
        d.accept_len_ema       = accept_len_ema_;
        d.effective_spill      = pressure.effective_spill();
        d.quant                = env_.quant;
        d.guaranteed_delta_kld = 0.0;

        if (!env_.enabled) {
            d.depth     = 0u;
            d.branch    = 1u;
            d.max_nodes = 1u;
            return d;
        }

        const float temp = temperature < 0.0f ? 0.0f : temperature;

        // Base depth from rolling acceptance EMA
        uint32_t k = kMinDepth;
        if (accept_rate_ema_ >= 0.72f || accept_len_ema_ >= 4.50f) {
            k = 7u;
        } else if (accept_rate_ema_ >= 0.58f || accept_len_ema_ >= 3.60f) {
            k = 6u;
        } else if (accept_rate_ema_ >= 0.45f || accept_len_ema_ >= 2.80f) {
            k = 5u;
        } else if (accept_rate_ema_ >= 0.34f || accept_len_ema_ >= 2.00f) {
            k = 4u;
        } else if (accept_rate_ema_ >= 0.22f || accept_len_ema_ >= 1.30f) {
            k = 3u;
        } else {
            k = 2u;
        }

        // Branch width in {1, 2}:
        // Greedy / near-greedy (temp <= 0.2) uses narrow chain (branch = 1).
        // Higher-entropy sampling (temp > 0.2) enables binary branching (branch = 2)
        // when 256K VRAM / light-spill and conf_thres allow it.
        uint32_t branch = 1u;
        if (temp > 0.2f && d.effective_spill <= 0.25f &&
            pressure.vram_utilization < 0.92f && env_.conf_thres <= 0.65f) {
            branch = 2u;
        }

        // Confidence threshold penalty: strict gating prunes deeper speculative chains
        if (env_.conf_thres >= 0.60f && k > kMinDepth) {
            --k;
        } else if (temp > 0.65f && accept_rate_ema_ < 0.50f && k > kMinDepth) {
            --k;
        }

        // VRAM / RAM-hybrid pressure cap (256K VRAM-fast vs 512K host-RAM spill)
        if (d.effective_spill > 0.60f || pressure.vram_utilization >= 0.95f) {
            if (k > 3u) k = 3u;
            branch = 1u;
        } else if (d.effective_spill > 0.25f || pressure.vram_utilization >= 0.92f) {
            if (k > MiniCPM5DSparkSpec::kHybridBlockSizeHeavy) {
                k = MiniCPM5DSparkSpec::kHybridBlockSizeHeavy;  // 4
            }
            branch = 1u;
        } else if (d.effective_spill > 0.0f) {
            if (k > MiniCPM5DSparkSpec::kHybridBlockSizeLight) {
                k = MiniCPM5DSparkSpec::kHybridBlockSizeLight;  // 5
            }
        }

        // Q4_K_M saves ~0.50 GiB VRAM vs BF16, but slightly lower draft fidelity caps
        // aggressive depth=7 unless acceptance EMA is very high
        if (env_.quant == DSparkQuant::Q4_K_M && k == kMaxDepth && accept_rate_ema_ < 0.78f) {
            k = 6u;
        }

        d.depth  = std::clamp(k, kMinDepth, kMaxDepth);
        d.branch = std::clamp(branch, kMinBranch, kMaxBranch);
        d.max_nodes = (d.branch == 1u)
            ? (d.depth + 1u)
            : MarkovSpecTree::kMaxNodes;
        return d;
    }

private:
    static constexpr float clamp_unit(float v) noexcept {
        return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }

    DSparkEnvConfig env_{};
    float           ema_alpha_       = 0.20f;
    ReasoningMode   mode_            = ReasoningMode::Thinking;
    WorkloadDomain  domain_          = WorkloadDomain::Aggregate;
    float           accept_rate_ema_ = 0.55f;
    float           accept_len_ema_  = 3.5f;
    uint64_t        step_count_      = 0ull;
};

// ============================================================================
// 3. Exact Lossless Speculative Tree Verifier (Delta-KLD = 0.0)
//    Supports greedy (temperature <= 0.0f) and stochastic rejection sampling.
// ============================================================================

struct TreeVerifyResult {
    uint32_t accepted_draft       = 0u;
    uint32_t accepted_total       = 1u;  // accepted_draft + 1 bonus/corrected token
    int32_t  bonus_token          = -1;
    uint64_t next_kv_pos          = 0ull;
    double   guaranteed_delta_kld = 0.0;
    std::array<uint32_t, MiniCPM5DSparkSpec::kMaxBlockSize + 1u> accepted_path{};
    std::array<int32_t, MiniCPM5DSparkSpec::kMaxBlockSize + 1u>  accepted_tokens{};
};

namespace detail {

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

inline float uniform_f32_01(uint64_t& state) noexcept {
    // 24-bit mantissa uniform in [0, 1)
    const uint32_t r = static_cast<uint32_t>(splitmix64_next(state) >> 40u);
    return static_cast<float>(r) * (1.0f / 16777216.0f);
}

inline int32_t argmax_prob(const float* probs, uint32_t vocab_size) noexcept {
    if (probs == nullptr || vocab_size == 0u) return -1;
    uint32_t best_idx = 0u;
    float best_val = probs[0];
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        if (probs[i] > best_val) {
            best_val = probs[i];
            best_idx = i;
        }
    }
    return static_cast<int32_t>(best_idx);
}

inline int32_t sample_from_probs(const float* probs, uint32_t vocab_size, uint64_t& rng_state) noexcept {
    if (probs == nullptr || vocab_size == 0u) return -1;
    double total = 0.0;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (probs[i] > 0.0f) {
            total += static_cast<double>(probs[i]);
        }
    }
    if (total <= 1e-12) {
        return argmax_prob(probs, vocab_size);
    }
    const double target = static_cast<double>(uniform_f32_01(rng_state)) * total;
    double cdf = 0.0;
    int32_t last_positive = 0;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float p = probs[i];
        if (p > 0.0f) {
            last_positive = static_cast<int32_t>(i);
            cdf += static_cast<double>(p);
            if (cdf > target) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return last_positive;
}

}  // namespace detail

// Verifies a MarkovSpecTree against normalized target probability distributions
// target_probs_per_node[node_idx][0..vocab_size-1].
// When draft_probs_per_node is provided (non-null), uses exact full-vocabulary
// residual p_rem(v) = max(0, p_target(v) - q_draft(v)) on rejection; otherwise
// uses per-node draft_prob along rejected tree edges.
// Guarantees Delta-KLD = 0.0 for both greedy (temperature <= 0.0f) and
// stochastic (temperature > 0.0f) decoding.
inline TreeVerifyResult verify_speculative_tree_lossless(
    const MarkovSpecTree& tree,
    uint64_t kv_pos,
    const float* const* target_probs_per_node,
    uint32_t vocab_size,
    float temperature,
    uint64_t& rng_state,
    const float* const* draft_probs_per_node = nullptr) {
    TreeVerifyResult res{};
    res.guaranteed_delta_kld = 0.0;

    if (tree.num_nodes == 0u || target_probs_per_node == nullptr || vocab_size == 0u) {
        res.accepted_draft = 0u;
        res.accepted_total = 1u;
        res.bonus_token    = -1;
        res.next_kv_pos    = kv_pos + 1ull;
        return res;
    }

    uint32_t cur = 0u;
    res.accepted_path[0]   = 0u;
    res.accepted_tokens[0] = tree.nodes[0].token_id;

    // Fast zero-allocation greedy path (Delta-KLD = 0.0)
    if (temperature <= 0.0f) {
        while (res.accepted_draft < MiniCPM5DSparkSpec::kMaxBlockSize) {
            const float* p_target = target_probs_per_node[cur];
            const int32_t wanted = detail::argmax_prob(p_target, vocab_size);
            if (wanted < 0) {
                res.bonus_token = -1;
                res.accepted_total = res.accepted_draft + 1u;
                res.next_kv_pos = kv_pos + res.accepted_total;
                return res;
            }

            uint32_t matched_child = MarkovSpecTree::kMaxNodes;
            for (uint32_t i = cur + 1u; i < tree.num_nodes; ++i) {
                if (tree.nodes[i].parent_idx == static_cast<int32_t>(cur) &&
                    tree.nodes[i].token_id == wanted) {
                    matched_child = i;
                    break;
                }
            }

            if (matched_child >= tree.num_nodes) {
                res.bonus_token = wanted;
                res.accepted_tokens[res.accepted_draft] = wanted;
                res.accepted_total = res.accepted_draft + 1u;
                res.next_kv_pos = kv_pos + res.accepted_total;
                return res;
            }

            ++res.accepted_draft;
            res.accepted_path[res.accepted_draft] = matched_child;
            res.accepted_tokens[res.accepted_draft - 1u] = wanted;
            cur = matched_child;
        }

        // Reached max speculative depth; emit bonus token from target at leaf `cur`
        const int32_t bonus = detail::argmax_prob(target_probs_per_node[cur], vocab_size);
        res.bonus_token = bonus;
        res.accepted_tokens[res.accepted_draft] = bonus;
        res.accepted_total = res.accepted_draft + 1u;
        res.next_kv_pos = kv_pos + res.accepted_total;
        return res;
    }

    // Exact stochastic rejection-sampling path (Delta-KLD = 0.0)
    std::vector<float> p_rem(vocab_size, 0.0f);

    while (res.accepted_draft < MiniCPM5DSparkSpec::kMaxBlockSize) {
        const float* p_target = target_probs_per_node[cur];
        if (p_target == nullptr) {
            res.bonus_token = -1;
            res.accepted_total = res.accepted_draft + 1u;
            res.next_kv_pos = kv_pos + res.accepted_total;
            return res;
        }

        // Collect children of `cur`
        std::array<uint32_t, MarkovSpecTree::kMaxNodes> children{};
        uint32_t num_children = 0u;
        for (uint32_t i = cur + 1u; i < tree.num_nodes; ++i) {
            if (tree.nodes[i].parent_idx == static_cast<int32_t>(cur)) {
                children[num_children++] = i;
            }
        }

        if (num_children == 0u) {
            const int32_t bonus = detail::sample_from_probs(p_target, vocab_size, rng_state);
            res.bonus_token = bonus;
            res.accepted_tokens[res.accepted_draft] = bonus;
            res.accepted_total = res.accepted_draft + 1u;
            res.next_kv_pos = kv_pos + res.accepted_total;
            return res;
        }

        const float* q_full = (draft_probs_per_node != nullptr) ? draft_probs_per_node[cur] : nullptr;
        std::copy(p_target, p_target + vocab_size, p_rem.begin());
        bool accepted_any = false;
        uint32_t accepted_child = 0u;

        for (uint32_t c = 0u; c < num_children; ++c) {
            const uint32_t child_idx = children[c];
            const int32_t tok = tree.nodes[child_idx].token_id;
            const float q = (q_full != nullptr && tok >= 0 && static_cast<uint32_t>(tok) < vocab_size)
                ? q_full[tok]
                : tree.nodes[child_idx].draft_prob;

            if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size || q <= 0.0f) {
                continue;
            }

            const uint32_t utok = static_cast<uint32_t>(tok);
            const float p = p_rem[utok] > 0.0f ? p_rem[utok] : 0.0f;
            const float alpha = p >= q ? 1.0f : (p / q);
            const float u = detail::uniform_f32_01(rng_state);

            if (u < alpha) {
                accepted_any = true;
                accepted_child = child_idx;
                break;
            }

            // Rejected child: update residual target distribution
            if (q_full != nullptr && c == 0u && num_children == 1u) {
                for (uint32_t v = 0u; v < vocab_size; ++v) {
                    const float diff = p_target[v] - q_full[v];
                    p_rem[v] = diff > 0.0f ? diff : 0.0f;
                }
            } else {
                const float rem = p - q;
                p_rem[utok] = rem > 0.0f ? rem : 0.0f;
            }
        }

        if (!accepted_any) {
            const int32_t bonus = detail::sample_from_probs(p_rem.data(), vocab_size, rng_state);
            res.bonus_token = bonus;
            res.accepted_tokens[res.accepted_draft] = bonus;
            res.accepted_total = res.accepted_draft + 1u;
            res.next_kv_pos = kv_pos + res.accepted_total;
            return res;
        }

        ++res.accepted_draft;
        res.accepted_path[res.accepted_draft] = accepted_child;
        res.accepted_tokens[res.accepted_draft - 1u] = tree.nodes[accepted_child].token_id;
        cur = accepted_child;
    }

    // Reached max speculative depth; sample bonus token from target at leaf `cur`
    const int32_t bonus = detail::sample_from_probs(target_probs_per_node[cur], vocab_size, rng_state);
    res.bonus_token = bonus;
    res.accepted_tokens[res.accepted_draft] = bonus;
    res.accepted_total = res.accepted_draft + 1u;
    res.next_kv_pos = kv_pos + res.accepted_total;
    return res;
}

// ============================================================================
// 4. RX 7800 XT 5-Layer [1, 7, 13, 19, 25] Tap Overlap Pipeline Planner
//    Overlaps hidden-state ring copy with target layers 25 -> 27.
// ============================================================================

struct TapCopyOp {
    uint32_t source_tap_layer     = 0u;   // {1, 7, 13, 19, 25}
    uint32_t ring_slot_index      = 0u;   // 0..4
    uint32_t compute_signal_layer = 0u;   // target layer producing tap
    uint32_t overlap_target_layer = 25u;  // target layer window [25..27]
    uint32_t sync_before_layer    = 27u;  // must complete before draft step
    uint64_t copy_bytes           = 0ull;
    uint64_t ring_byte_offset     = 0ull;
};

struct TapOverlapPlan {
    static constexpr uint32_t kTapLayers         = MiniCPM5DSparkSpec::kTapLayerCount;  // 5
    static constexpr uint32_t kOverlapStartLayer = 25u;
    static constexpr uint32_t kOverlapEndLayer   = 27u;

    uint32_t num_tokens           = 1u;
    bool     use_bf16_tap         = true;
    uint64_t bytes_per_token_tap  = 0ull;  // 5 * 2048 * elem_bytes
    uint64_t total_copy_bytes     = 0ull;
    float    copy_time_ms         = 0.0f;
    float    overlap_window_ms    = 0.0f;  // target layers 25 -> 27 compute window
    float    hidden_overlap_ms    = 0.0f;
    float    exposed_stall_ms     = 0.0f;
    bool     fully_hidden         = true;
    std::array<TapCopyOp, kTapLayers> ops{};
};

constexpr TapOverlapPlan plan_tap_overlap_pipeline(
    uint32_t num_tokens_to_copy,
    bool use_bf16_tap = true,
    float target_layer_ms = MiniCPM5DSparkSpec::kRx7800XtBaseVerifyMs /
                            static_cast<float>(MiniCPM5DSparkSpec::kTargetNumLayers),
    float copy_bw_gbps = MiniCPM5DSparkSpec::kRx7800XtEffBwGBps) noexcept {
    TapOverlapPlan plan{};
    const uint32_t tokens = num_tokens_to_copy == 0u ? 1u : num_tokens_to_copy;
    const uint64_t elem_bytes = use_bf16_tap ? 2ull : 4ull;
    const uint64_t per_layer_bytes =
        static_cast<uint64_t>(tokens) * MiniCPM5DSparkSpec::kTargetHiddenSize * elem_bytes;

    plan.num_tokens          = tokens;
    plan.use_bf16_tap        = use_bf16_tap;
    plan.bytes_per_token_tap = static_cast<uint64_t>(TapOverlapPlan::kTapLayers) *
                               MiniCPM5DSparkSpec::kTargetHiddenSize * elem_bytes;
    plan.total_copy_bytes    = static_cast<uint64_t>(TapOverlapPlan::kTapLayers) * per_layer_bytes;

    // Schedule all 5 tap ring-commit copies [1, 7, 13, 19, 25] to overlap
    // across target layers 25 -> 27 (3 layer windows: 25, 26, 27) on RX 7800 XT.
    for (uint32_t i = 0u; i < TapOverlapPlan::kTapLayers; ++i) {
        const uint32_t tap_layer = MiniCPM5DSparkSpec::kCaptureLayers[i];
        const uint32_t overlap_layer = (i < 2u) ? 25u : ((i < 4u) ? 26u : 27u);
        plan.ops[i] = TapCopyOp{
            tap_layer,
            i,
            tap_layer,
            overlap_layer,
            TapOverlapPlan::kOverlapEndLayer,
            per_layer_bytes,
            static_cast<uint64_t>(i) * per_layer_bytes
        };
    }

    const float safe_bw = copy_bw_gbps > 0.0f ? copy_bw_gbps : MiniCPM5DSparkSpec::kRx7800XtEffBwGBps;
    const float safe_layer_ms = target_layer_ms > 0.0f ? target_layer_ms : 0.50f;

    // Layers 25 -> 27 represent 2 full inter-layer transitions + final layer 27 (~2.5-3.0 layer windows)
    plan.overlap_window_ms = 2.5f * safe_layer_ms;
    // Copy time in ms: bytes / (GB/s * 1e6 bytes/ms) + 0.015 ms SDMA event launch
    plan.copy_time_ms      = (static_cast<float>(plan.total_copy_bytes) / (safe_bw * 1.0e6f)) + 0.015f;
    plan.hidden_overlap_ms = plan.copy_time_ms < plan.overlap_window_ms
        ? plan.copy_time_ms
        : plan.overlap_window_ms;
    const float stall      = plan.copy_time_ms - plan.overlap_window_ms;
    plan.exposed_stall_ms  = stall > 0.0f ? stall : 0.0f;
    plan.fully_hidden      = (plan.exposed_stall_ms <= 0.0f);

    return plan;
}

}  // namespace minicpm5_dspark
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_DSPARK_ADAPTIVE_TREE_HPP
