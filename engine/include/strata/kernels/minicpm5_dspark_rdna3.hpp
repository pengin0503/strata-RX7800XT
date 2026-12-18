#ifndef STRATA_KERNELS_MINICPM5_DSPARK_RDNA3_HPP
#define STRATA_KERNELS_MINICPM5_DSPARK_RDNA3_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B-DSpark Speculative Decoding Kernel Header
// Target: AMD Radeon RX 7800 XT (RDNA3 / gfx1101, 16 GiB GDDR6, 64 MiB MALL)
// Draft:  openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF (5L, 428.6M params)
//         - Official BF16: 0.8032 GiB (862,445,472 B, default)
//         - Optional Q4_K_M: 0.3000 GiB (~0.28-0.32 GiB, STRATA_MINICPM5_DSPARK_QUANT=q4_k_m)
//         - 5-Layer Feature Tap Ring Cache: layers [1, 7, 13, 19, 25]
//         - Markov-Chain Speculative Tree + Temperature-Aware Acceptance Predictor
// Safety: Opt-in default-OFF (STRATA_MINICPM5_DSPARK=1), lossless (Delta-KLD = 0.0)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata {
namespace kernels {
namespace minicpm5_dspark {

struct MiniCPM5DSparkSpec {
    static constexpr uint32_t kTargetNumLayers          = 28u;
    static constexpr uint32_t kTargetHiddenSize         = 2048u;
    static constexpr uint32_t kTargetVocabSize          = 130560u;
    static constexpr uint32_t kTargetNumKVHeads         = 2u;
    static constexpr uint32_t kTargetHeadDim            = 128u;
    static constexpr uint32_t kDraftNumLayers           = 5u;
    static constexpr uint32_t kCombinedKvLayers         = kTargetNumLayers + kDraftNumLayers;  // 33
    static constexpr uint64_t kDraftGgufBf16Bytes       = 862445472ull;  // 0.8032 GiB exact
    static constexpr uint64_t kDraftGgufQ4KmMinBytes    = 300647711ull;  // ~0.28 GiB
    static constexpr uint64_t kDraftGgufQ4KmBytes       = 322122547ull;  // 0.3000 GiB (0.28-0.32 GiB)
    static constexpr uint64_t kDraftGgufQ4KmMaxBytes    = 343597384ull;  // ~0.32 GiB
    static constexpr float    kDraftBf16GiB             = 0.8032f;
    static constexpr float    kDraftQ4KmGiB             = 0.3000f;
    static constexpr uint32_t kMaxBlockSize             = 7u;
    static constexpr uint32_t kHybridBlockSizeLight     = 5u;
    static constexpr uint32_t kHybridBlockSizeHeavy     = 4u;
    static constexpr uint32_t kShortOutputGuardTokens   = 16u;
    static constexpr float    kDefaultConfThreshold     = 0.45f;
    static constexpr uint64_t kLinuxSafeVramMib         = 15872ull;  // 15.50 GiB
    static constexpr uint64_t kWin11SafeVramMib         = 14848ull;  // 14.50 GiB
    static constexpr uint32_t kTapLayerCount            = 5u;
    static constexpr std::array<uint32_t, 5> kCaptureLayers = {1u, 7u, 13u, 19u, 25u};
    static constexpr float    kRx7800XtEffBwGBps        = 500.0f;    // ~80% of 624 GB/s GDDR6 peak
    static constexpr float    kRx7800XtBaseVerifyMs     = 14.5f;     // 15B-A2.5B target verify baseline
};

inline bool is_dspark_enabled() noexcept {
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, "STRATA_MINICPM5_DSPARK") != 0 || buf == nullptr) return false;
    const bool on = (buf[0] == '1' && buf[1] == '\0');
    std::free(buf);
    return on;
#else
    const char* raw = std::getenv("STRATA_MINICPM5_DSPARK");
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
#endif
}

enum class ReasoningMode : uint8_t { NonThinking = 0, Thinking = 1 };
enum class WorkloadDomain : uint8_t { Aggregate = 0, Math = 1, Code = 2, General = 3 };
enum class KvPrecision : uint8_t { F16 = 0, Q8_0 = 1, K8V4 = 2, Q4_0 = 3 };
enum class DSparkQuant : uint8_t { BF16 = 0, Q4_K_M = 1 };

constexpr uint64_t draft_weights_bytes_for_quant(DSparkQuant quant) noexcept {
    return quant == DSparkQuant::Q4_K_M
        ? MiniCPM5DSparkSpec::kDraftGgufQ4KmBytes
        : MiniCPM5DSparkSpec::kDraftGgufBf16Bytes;
}

constexpr float draft_weights_gib_for_quant(DSparkQuant quant) noexcept {
    return quant == DSparkQuant::Q4_K_M
        ? MiniCPM5DSparkSpec::kDraftQ4KmGiB
        : MiniCPM5DSparkSpec::kDraftBf16GiB;
}

inline DSparkQuant dspark_quant_from_env() noexcept {
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, "STRATA_MINICPM5_DSPARK_QUANT") != 0 || buf == nullptr) {
        return DSparkQuant::BF16;
    }
    const bool is_q4km =
        (buf[0] == 'q' || buf[0] == 'Q') && buf[1] == '4' && buf[2] == '_' &&
        (buf[3] == 'k' || buf[3] == 'K') && buf[4] == '_' &&
        (buf[5] == 'm' || buf[5] == 'M') && buf[6] == '\0';
    std::free(buf);
    return is_q4km ? DSparkQuant::Q4_K_M : DSparkQuant::BF16;
#else
    const char* raw = std::getenv("STRATA_MINICPM5_DSPARK_QUANT");
    if (raw == nullptr) return DSparkQuant::BF16;
    const bool is_q4km =
        (raw[0] == 'q' || raw[0] == 'Q') && raw[1] == '4' && raw[2] == '_' &&
        (raw[3] == 'k' || raw[3] == 'K') && raw[4] == '_' &&
        (raw[5] == 'm' || raw[5] == 'M') && raw[6] == '\0';
    return is_q4km ? DSparkQuant::Q4_K_M : DSparkQuant::BF16;
#endif
}

inline float dspark_conf_threshold_from_env() noexcept {
    float thres = MiniCPM5DSparkSpec::kDefaultConfThreshold;
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, "STRATA_MINICPM5_DSPARK_CONF_THRES") == 0 && buf != nullptr) {
        char* end = nullptr;
        const float v = std::strtof(buf, &end);
        if (end != buf && std::isfinite(v)) {
            thres = std::clamp(v, 0.0f, 1.0f);
        }
        std::free(buf);
    }
#else
    const char* raw = std::getenv("STRATA_MINICPM5_DSPARK_CONF_THRES");
    if (raw != nullptr && raw[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(raw, &end);
        if (end != raw && std::isfinite(v)) {
            thres = std::clamp(v, 0.0f, 1.0f);
        }
    }
#endif
    return thres;
}

struct AcceptancePrior {
    float mean_accept_t0;
    float mean_accept_t1;
    float min_cum_survival;
};

constexpr AcceptancePrior get_acceptance_prior(ReasoningMode mode, WorkloadDomain domain) noexcept {
    if (mode == ReasoningMode::Thinking) {
        switch (domain) {
            case WorkloadDomain::Math:      return {4.98f, 4.38f, 0.22f};
            case WorkloadDomain::Code:      return {4.41f, 3.76f, 0.25f};
            case WorkloadDomain::General:   return {3.67f, 2.97f, 0.30f};
            case WorkloadDomain::Aggregate: return {4.12f, 3.46f, 0.26f};
        }
    } else {
        switch (domain) {
            case WorkloadDomain::Math:      return {5.77f, 5.32f, 0.18f};
            case WorkloadDomain::Code:      return {4.66f, 3.96f, 0.24f};
            case WorkloadDomain::General:   return {2.89f, 2.59f, 0.38f};
            case WorkloadDomain::Aggregate: return {3.82f, 3.40f, 0.28f};
        }
    }
    return {4.12f, 3.46f, 0.26f};
}

// ============================================================================
// Dynamic Temperature-Aware Acceptance & RX 7800 XT Latency Estimator
// - Greedy / coding regime: temp <= 0.2f (high mean acceptance, narrow chain)
// - Creative / JA regime:   temp ~ 0.7f  (higher entropy, tree branching helps)
// - Quantization: BF16 (0.8032 GiB) vs Q4_K_M (0.3000 GiB)
// ============================================================================

struct DSparkPerfEstimate {
    DSparkQuant quant                  = DSparkQuant::BF16;
    float       temperature            = 0.0f;
    float       draft_weights_gib      = MiniCPM5DSparkSpec::kDraftBf16GiB;
    float       expected_accept_draft  = 0.0f;
    float       expected_accept_total  = 1.0f;  // accepted_draft + 1 bonus token
    float       draft_step_ms          = 0.0f;
    float       verify_step_ms         = 0.0f;
    float       estimated_speedup      = 1.0f;
    uint32_t    recommended_block_size = MiniCPM5DSparkSpec::kMaxBlockSize;
    uint32_t    recommended_max_branch = 1u;
};

constexpr float predict_acceptance_for_temperature(
    float temperature,
    ReasoningMode mode,
    WorkloadDomain domain,
    DSparkQuant quant = DSparkQuant::BF16) noexcept {
    const AcceptancePrior prior = get_acceptance_prior(mode, domain);
    const float t = temperature < 0.0f ? 0.0f : (temperature > 1.5f ? 1.5f : temperature);
    // Smooth regime blend:
    // - temp <= 0.2: greedy/coding anchor (near mean_accept_t0)
    // - temp == 0.7: creative/JA anchor (~30% of delta toward/past mean_accept_t1)
    float base_accept = prior.mean_accept_t0;
    if (t <= 0.2f) {
        const float u = t / 0.2f;
        base_accept = prior.mean_accept_t0 - 0.08f * u * (prior.mean_accept_t0 - prior.mean_accept_t1);
    } else if (t <= 1.0f) {
        const float u = (t - 0.2f) / 0.8f;
        base_accept = (prior.mean_accept_t0 - 0.08f * (prior.mean_accept_t0 - prior.mean_accept_t1)) * (1.0f - u)
                    + prior.mean_accept_t1 * u;
    } else {
        const float extra = t - 1.0f;
        base_accept = prior.mean_accept_t1 * (1.0f - 0.22f * extra);
    }
    // Q4_K_M draft introduces ~4% acceptance retention loss vs BF16
    const float quant_retention = (quant == DSparkQuant::Q4_K_M) ? 0.96f : 1.00f;
    const float result = base_accept * quant_retention;
    return result < 0.5f ? 0.5f : result;
}

constexpr DSparkPerfEstimate estimate_rx7800xt_performance(
    float temperature,
    ReasoningMode mode = ReasoningMode::Thinking,
    WorkloadDomain domain = WorkloadDomain::Aggregate,
    DSparkQuant quant = DSparkQuant::BF16,
    float host_spill_fraction = 0.0f) noexcept {
    DSparkPerfEstimate est{};
    est.quant             = quant;
    est.temperature       = temperature < 0.0f ? 0.0f : temperature;
    est.draft_weights_gib = draft_weights_gib_for_quant(quant);

    const float mean_draft = predict_acceptance_for_temperature(est.temperature, mode, domain, quant);

    // Greedy/coding (temp <= 0.2) uses narrow chain (branch=1, block=7);
    // Creative/JA (temp >= 0.5) uses wider Markov tree (branch=2..3) to recover acceptance.
    if (est.temperature <= 0.2f) {
        est.recommended_max_branch = 1u;
        est.recommended_block_size = (host_spill_fraction <= 0.0f)
            ? MiniCPM5DSparkSpec::kMaxBlockSize
            : (host_spill_fraction <= 0.25f ? MiniCPM5DSparkSpec::kHybridBlockSizeLight
                                            : MiniCPM5DSparkSpec::kHybridBlockSizeHeavy);
    } else if (est.temperature <= 0.55f) {
        est.recommended_max_branch = 2u;
        est.recommended_block_size = (host_spill_fraction <= 0.25f)
            ? MiniCPM5DSparkSpec::kHybridBlockSizeLight
            : MiniCPM5DSparkSpec::kHybridBlockSizeHeavy;
    } else {
        est.recommended_max_branch = 3u;
        est.recommended_block_size = (host_spill_fraction <= 0.25f)
            ? MiniCPM5DSparkSpec::kHybridBlockSizeLight
            : MiniCPM5DSparkSpec::kHybridBlockSizeHeavy;
    }

    // Tree branching recovers ~12% (branch=2) or ~18% (branch=3) effective acceptance at higher temp
    const float tree_gain = (est.recommended_max_branch == 1u) ? 1.00f
                          : (est.recommended_max_branch == 2u ? 1.12f : 1.18f);
    const float max_draft_cap = static_cast<float>(est.recommended_block_size);
    const float eff_draft = mean_draft * tree_gain;
    est.expected_accept_draft = eff_draft > max_draft_cap ? max_draft_cap : eff_draft;
    est.expected_accept_total = est.expected_accept_draft + 1.0f;

    // RX 7800 XT bandwidth-bound draft time: weights_bytes / 500 GB/s + 0.35 ms launch/attention overhead
    const float gib_to_gb = 1.073741824f;
    const float draft_weight_ms = (est.draft_weights_gib * gib_to_gb / MiniCPM5DSparkSpec::kRx7800XtEffBwGBps) * 1000.0f;
    const float dequant_overhead_ms = (quant == DSparkQuant::Q4_K_M) ? 0.28f : 0.0f;
    est.draft_step_ms = draft_weight_ms + dequant_overhead_ms + 0.35f;

    // Target verify cost scales mildly with verify rows (batching amortizes weight reads on gfx1101)
    const float verify_rows = (est.recommended_max_branch == 1u)
        ? static_cast<float>(est.recommended_block_size + 1u)
        : static_cast<float>(est.recommended_block_size * est.recommended_max_branch);
    const float clamped_rows = verify_rows > 16.0f ? 16.0f : verify_rows;
    const float spill_penalty = 1.0f + (host_spill_fraction > 0.0f ? host_spill_fraction * 0.85f : 0.0f);
    est.verify_step_ms = MiniCPM5DSparkSpec::kRx7800XtBaseVerifyMs * (1.0f + 0.018f * (clamped_rows - 1.0f)) * spill_penalty;

    const float step_ms = est.draft_step_ms + est.verify_step_ms;
    const float baseline_ms_per_tok = MiniCPM5DSparkSpec::kRx7800XtBaseVerifyMs * spill_penalty;
    const float dspark_ms_per_tok = step_ms / est.expected_accept_total;
    est.estimated_speedup = baseline_ms_per_tok / dspark_ms_per_tok;
    return est;
}

// ============================================================================
// 5-Layer Feature Tap Ring Cache ([1, 7, 13, 19, 25])
// Reuses hidden states from accepted target tokens across verification steps
// without re-tapping, while invalidating rejected speculative positions.
// ============================================================================

constexpr bool is_dspark_capture_layer(uint32_t layer_idx) noexcept {
    for (uint32_t i = 0u; i < MiniCPM5DSparkSpec::kTapLayerCount; ++i) {
        if (MiniCPM5DSparkSpec::kCaptureLayers[i] == layer_idx) return true;
    }
    return false;
}

constexpr uint32_t dspark_capture_layer_slot(uint32_t layer_idx) noexcept {
    for (uint32_t i = 0u; i < MiniCPM5DSparkSpec::kTapLayerCount; ++i) {
        if (MiniCPM5DSparkSpec::kCaptureLayers[i] == layer_idx) return i;
    }
    return MiniCPM5DSparkSpec::kTapLayerCount;
}

struct TapRingSlotMeta {
    uint64_t kv_pos         = 0ull;
    uint32_t populated_mask = 0u;   // bit i set => capture layer i ([1,7,13,19,25]) present
    bool     valid          = false;
};

class FeatureTapRingCache {
public:
    static constexpr uint32_t kDefaultCapacityTokens = 64u;
    static constexpr uint32_t kNumCaptureLayers      = MiniCPM5DSparkSpec::kTapLayerCount;
    static constexpr uint32_t kHiddenSize            = MiniCPM5DSparkSpec::kTargetHiddenSize;
    static constexpr uint32_t kFrameElems            = kNumCaptureLayers * kHiddenSize;  // 10240
    static constexpr uint32_t kFullLayerMask         = (1u << kNumCaptureLayers) - 1u;  // 0x1Fu

    explicit FeatureTapRingCache(uint32_t capacity_tokens = kDefaultCapacityTokens)
        : capacity_(capacity_tokens == 0u ? kDefaultCapacityTokens : capacity_tokens),
          meta_(capacity_),
          storage_(static_cast<size_t>(capacity_) * kFrameElems, 0.0f) {}

    void reset() noexcept {
        for (auto& m : meta_) {
            m = TapRingSlotMeta{};
        }
        hits_ = 0ull;
        misses_ = 0ull;
    }

    uint32_t capacity() const noexcept { return capacity_; }

    uint64_t ring_bytes() const noexcept {
        return static_cast<uint64_t>(storage_.size()) * sizeof(float);
    }

    bool store_layer_tap(uint64_t kv_pos, uint32_t layer_idx, const float* hidden, uint32_t hidden_dim) noexcept {
        if (hidden == nullptr || hidden_dim != kHiddenSize) return false;
        const uint32_t tap_slot = dspark_capture_layer_slot(layer_idx);
        if (tap_slot >= kNumCaptureLayers) return false;

        const uint32_t ring_idx = static_cast<uint32_t>(kv_pos % capacity_);
        TapRingSlotMeta& m = meta_[ring_idx];
        if (!m.valid || m.kv_pos != kv_pos) {
            m.kv_pos = kv_pos;
            m.populated_mask = 0u;
            m.valid = true;
        }
        float* dst = &storage_[static_cast<size_t>(ring_idx) * kFrameElems + static_cast<size_t>(tap_slot) * kHiddenSize];
        std::memcpy(dst, hidden, static_cast<size_t>(kHiddenSize) * sizeof(float));
        m.populated_mask |= (1u << tap_slot);
        return true;
    }

    bool has_full_tap(uint64_t kv_pos) const noexcept {
        const uint32_t ring_idx = static_cast<uint32_t>(kv_pos % capacity_);
        const TapRingSlotMeta& m = meta_[ring_idx];
        return m.valid && m.kv_pos == kv_pos && m.populated_mask == kFullLayerMask;
    }

    const float* get_layer_tap(uint64_t kv_pos, uint32_t tap_slot) const noexcept {
        if (tap_slot >= kNumCaptureLayers) return nullptr;
        const uint32_t ring_idx = static_cast<uint32_t>(kv_pos % capacity_);
        const TapRingSlotMeta& m = meta_[ring_idx];
        if (!m.valid || m.kv_pos != kv_pos || (m.populated_mask & (1u << tap_slot)) == 0u) {
            return nullptr;
        }
        return &storage_[static_cast<size_t>(ring_idx) * kFrameElems + static_cast<size_t>(tap_slot) * kHiddenSize];
    }

    // Reuses already-tapped accepted target positions [start_kv_pos, start_kv_pos + accepted_total)
    // and invalidates any speculative positions >= start_kv_pos + accepted_total.
    uint32_t reuse_accepted_prefix(uint64_t start_kv_pos, uint32_t accepted_total) noexcept {
        uint32_t reused = 0u;
        for (uint32_t i = 0u; i < accepted_total; ++i) {
            if (has_full_tap(start_kv_pos + i)) {
                ++reused;
                ++hits_;
            } else {
                ++misses_;
            }
        }
        invalidate_from(start_kv_pos + accepted_total);
        return reused;
    }

    void invalidate_from(uint64_t min_kv_pos) noexcept {
        for (auto& m : meta_) {
            if (m.valid && m.kv_pos >= min_kv_pos) {
                m = TapRingSlotMeta{};
            }
        }
    }

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }

    double reuse_rate() const noexcept {
        const uint64_t total = hits_ + misses_;
        return total == 0ull ? 0.0 : static_cast<double>(hits_) / static_cast<double>(total);
    }

private:
    uint32_t                     capacity_ = kDefaultCapacityTokens;
    std::vector<TapRingSlotMeta> meta_;
    std::vector<float>           storage_;
    uint64_t                     hits_     = 0ull;
    uint64_t                     misses_   = 0ull;
};

// ============================================================================
// DSpark Markov-Chain Speculative Tree (up to 16 nodes for gfx1101 verify)
// ============================================================================

struct MarkovTreeConfig {
    uint32_t max_nodes        = 12u;
    uint32_t max_depth        = MiniCPM5DSparkSpec::kMaxBlockSize;  // 7
    uint32_t max_branch       = 2u;
    float    min_cum_survival = 0.26f;
    float    conf_threshold   = MiniCPM5DSparkSpec::kDefaultConfThreshold;

    static constexpr MarkovTreeConfig from_temperature(
        float temperature,
        ReasoningMode mode = ReasoningMode::Thinking,
        WorkloadDomain domain = WorkloadDomain::Aggregate,
        float host_spill_fraction = 0.0f) noexcept {
        const auto est = estimate_rx7800xt_performance(temperature, mode, domain, DSparkQuant::BF16, host_spill_fraction);
        MarkovTreeConfig cfg{};
        cfg.max_depth        = est.recommended_block_size;
        cfg.max_branch       = est.recommended_max_branch;
        cfg.max_nodes        = (cfg.max_branch == 1u) ? (cfg.max_depth + 1u) : 16u;
        cfg.min_cum_survival = get_acceptance_prior(mode, domain).min_cum_survival;
        cfg.conf_threshold   = (temperature <= 0.2f) ? MiniCPM5DSparkSpec::kDefaultConfThreshold : 0.28f;
        return cfg;
    }
};

struct MarkovTreeNode {
    int32_t  token_id     = -1;
    int32_t  parent_idx   = -1;
    uint32_t depth        = 0u;
    float    draft_prob   = 0.0f;
    float    cum_survival = 1.0f;
    uint16_t tree_mask    = 0u;  // ancestor bitmask for speculative tree attention
};

struct MarkovTreeVerifyResult {
    uint32_t accepted_draft = 0u;
    uint32_t accepted_total = 1u;  // accepted_draft + 1 bonus/corrected token
    uint64_t next_kv_pos    = 0u;
    std::array<uint32_t, MiniCPM5DSparkSpec::kMaxBlockSize + 1u> accepted_path{};
};

struct MarkovSpecTree {
    static constexpr uint32_t kMaxNodes = 16u;

    std::array<MarkovTreeNode, kMaxNodes> nodes{};
    uint32_t num_nodes = 0u;

    constexpr void reset(int32_t root_token_id) noexcept {
        nodes = {};
        nodes[0] = MarkovTreeNode{root_token_id, -1, 0u, 1.0f, 1.0f, 0x0001u};
        num_nodes = 1u;
    }

    constexpr uint32_t count_children(uint32_t parent_idx) const noexcept {
        uint32_t c = 0u;
        for (uint32_t i = 1u; i < num_nodes; ++i) {
            if (nodes[i].parent_idx == static_cast<int32_t>(parent_idx)) ++c;
        }
        return c;
    }

    constexpr int32_t try_add_child(
        uint32_t parent_idx,
        int32_t token_id,
        float cond_prob,
        const MarkovTreeConfig& cfg) noexcept {
        const uint32_t node_cap = cfg.max_nodes < kMaxNodes ? cfg.max_nodes : kMaxNodes;
        if (num_nodes == 0u || num_nodes >= node_cap || parent_idx >= num_nodes) return -1;

        const MarkovTreeNode& parent = nodes[parent_idx];
        if (parent.depth >= cfg.max_depth) return -1;
        if (count_children(parent_idx) >= cfg.max_branch) return -1;

        const float p = cond_prob < 0.0f ? 0.0f : (cond_prob > 1.0f ? 1.0f : cond_prob);
        if (p < cfg.conf_threshold) return -1;

        const float cum = parent.cum_survival * p;
        if (cum < cfg.min_cum_survival) return -1;

        const uint32_t idx = num_nodes++;
        nodes[idx] = MarkovTreeNode{
            token_id,
            static_cast<int32_t>(parent_idx),
            parent.depth + 1u,
            p,
            cum,
            static_cast<uint16_t>(parent.tree_mask | (1u << idx))
        };
        return static_cast<int32_t>(idx);
    }

    // Exact Markov-chain expected accepted tokens: 1.0 (anchor/bonus) + sum(cum_survival of draft nodes)
    constexpr double expected_accepted_tokens() const noexcept {
        double e = 1.0;
        for (uint32_t i = 1u; i < num_nodes; ++i) {
            e += static_cast<double>(nodes[i].cum_survival);
        }
        return e;
    }

    // Lossless greedy tree verification (Delta-KLD = 0.0)
    constexpr MarkovTreeVerifyResult verify_greedy(
        uint64_t kv_pos,
        const std::array<int32_t, kMaxNodes>& target_argmax_per_node) const noexcept {
        MarkovTreeVerifyResult res{};
        if (num_nodes == 0u) {
            res.next_kv_pos = kv_pos + 1u;
            return res;
        }
        uint32_t cur = 0u;
        res.accepted_path[0] = 0u;
        while (res.accepted_draft < MiniCPM5DSparkSpec::kMaxBlockSize) {
            const int32_t wanted = target_argmax_per_node[cur];
            uint32_t matched_child = kMaxNodes;
            for (uint32_t i = cur + 1u; i < num_nodes; ++i) {
                if (nodes[i].parent_idx == static_cast<int32_t>(cur) && nodes[i].token_id == wanted) {
                    matched_child = i;
                    break;
                }
            }
            if (matched_child >= num_nodes) break;
            ++res.accepted_draft;
            res.accepted_path[res.accepted_draft] = matched_child;
            cur = matched_child;
        }
        res.accepted_total = res.accepted_draft + 1u;
        res.next_kv_pos = kv_pos + res.accepted_total;
        return res;
    }
};

// Exact GGML block-scaled KV bytes per token for N layers (2 KV heads x 128 head_dim = 256 elems/K or V)
constexpr uint64_t kv_bytes_per_token_layers(uint32_t n_layers, KvPrecision prec) noexcept {
    const uint64_t blocks = (MiniCPM5DSparkSpec::kTargetNumKVHeads * MiniCPM5DSparkSpec::kTargetHeadDim) / 32u;  // 8
    uint64_t per_layer = 0u;
    switch (prec) {
        case KvPrecision::F16:  per_layer = 2u * 256u * 2u; break;         // 1024 B
        case KvPrecision::Q8_0: per_layer = blocks * (34u + 34u); break;   // 544 B
        case KvPrecision::K8V4: per_layer = blocks * (34u + 18u); break;   // 416 B
        case KvPrecision::Q4_0: per_layer = blocks * (18u + 18u); break;   // 288 B
    }
    return static_cast<uint64_t>(n_layers) * per_layer;
}

struct CombinedVramBudget {
    uint64_t target_weights_bytes = 0u;
    uint64_t draft_weights_bytes  = MiniCPM5DSparkSpec::kDraftGgufBf16Bytes;
    uint64_t target_kv_bytes      = 0u;
    uint64_t draft_kv_bytes       = 0u;
    uint64_t total_bytes          = 0u;
    bool     fits_linux_1550gib   = false;
    bool     fits_win11_1450gib   = false;
};

constexpr CombinedVramBudget estimate_combined_vram(
    uint64_t target_weight_bytes,
    uint32_t ctx_tokens,
    KvPrecision kv_prec,
    uint64_t scratch_bytes = 768ull * 1024ull * 1024ull,
    DSparkQuant draft_quant = DSparkQuant::BF16) noexcept {
    CombinedVramBudget b{};
    b.target_weights_bytes = target_weight_bytes;
    b.draft_weights_bytes  = draft_weights_bytes_for_quant(draft_quant);
    b.target_kv_bytes      = kv_bytes_per_token_layers(MiniCPM5DSparkSpec::kTargetNumLayers, kv_prec) * ctx_tokens;
    b.draft_kv_bytes       = kv_bytes_per_token_layers(MiniCPM5DSparkSpec::kDraftNumLayers, kv_prec) * ctx_tokens;
    b.total_bytes          = b.target_weights_bytes + b.draft_weights_bytes + b.target_kv_bytes + b.draft_kv_bytes + scratch_bytes;
    b.fits_linux_1550gib   = b.total_bytes <= (MiniCPM5DSparkSpec::kLinuxSafeVramMib * 1024ull * 1024ull);
    b.fits_win11_1450gib   = b.total_bytes <= (MiniCPM5DSparkSpec::kWin11SafeVramMib * 1024ull * 1024ull);
    return b;
}

struct DSparkPolicy {
    bool     enabled               = false;
    bool     bypassed_short_output = false;
    uint32_t block_size            = 0u;
    uint32_t max_branch            = 1u;
    float    min_cum_survival      = 0.26f;
    float    conf_threshold        = MiniCPM5DSparkSpec::kDefaultConfThreshold;

    static constexpr DSparkPolicy resolve(
        bool opt_in_enabled,
        uint32_t max_new_tokens,
        float host_spill_fraction,
        ReasoningMode mode = ReasoningMode::Thinking,
        WorkloadDomain domain = WorkloadDomain::Aggregate) noexcept {
        DSparkPolicy p{};
        if (!opt_in_enabled) return p;
        if (max_new_tokens <= MiniCPM5DSparkSpec::kShortOutputGuardTokens) {
            p.bypassed_short_output = true;
            return p;
        }
        p.enabled = true;
        if (host_spill_fraction <= 0.0f) {
            p.block_size = MiniCPM5DSparkSpec::kMaxBlockSize;  // 7
        } else if (host_spill_fraction <= 0.25f) {
            p.block_size = MiniCPM5DSparkSpec::kHybridBlockSizeLight;  // 5
        } else {
            p.block_size = MiniCPM5DSparkSpec::kHybridBlockSizeHeavy;  // 4
        }
        p.min_cum_survival = get_acceptance_prior(mode, domain).min_cum_survival;
        return p;
    }

    static constexpr DSparkPolicy resolve_dynamic(
        bool opt_in_enabled,
        uint32_t max_new_tokens,
        float host_spill_fraction,
        float temperature,
        ReasoningMode mode = ReasoningMode::Thinking,
        WorkloadDomain domain = WorkloadDomain::Aggregate,
        DSparkQuant quant = DSparkQuant::BF16) noexcept {
        DSparkPolicy p{};
        if (!opt_in_enabled) return p;
        if (max_new_tokens <= MiniCPM5DSparkSpec::kShortOutputGuardTokens) {
            p.bypassed_short_output = true;
            return p;
        }
        const auto est = estimate_rx7800xt_performance(temperature, mode, domain, quant, host_spill_fraction);
        p.enabled          = true;
        p.block_size       = est.recommended_block_size;
        p.max_branch       = est.recommended_max_branch;
        p.min_cum_survival = get_acceptance_prior(mode, domain).min_cum_survival;
        p.conf_threshold   = (temperature <= 0.2f) ? MiniCPM5DSparkSpec::kDefaultConfThreshold : 0.28f;
        return p;
    }
};

struct DSparkStepResult {
    uint32_t accepted_draft = 0u;
    uint32_t accepted_total = 0u;  // accepted_draft + 1 bonus/corrected token
    uint64_t next_kv_pos    = 0u;
};

// Lossless greedy verification for block_size = 7 (Delta-KLD = 0.0)
constexpr DSparkStepResult verify_block7_greedy(
    uint64_t kv_pos,
    const std::array<int32_t, MiniCPM5DSparkSpec::kMaxBlockSize>& draft_toks,
    const std::array<int32_t, MiniCPM5DSparkSpec::kMaxBlockSize + 1u>& target_argmax) noexcept {
    uint32_t k = 0u;
    while (k < MiniCPM5DSparkSpec::kMaxBlockSize && draft_toks[k] == target_argmax[k]) {
        ++k;
    }
    return {k, k + 1u, kv_pos + k + 1u};
}

}  // namespace minicpm5_dspark
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_DSPARK_RDNA3_HPP
