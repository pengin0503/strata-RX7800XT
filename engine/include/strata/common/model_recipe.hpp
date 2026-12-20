#pragma once

// Thin, data-driven model-recipe contract for Strata.
// Enables adding a new model family with ~1 recipe header + 1 tensor-name mapper
// without duplicating GPU/CPU kernels, quant codecs, or serving/loader plumbing.

#include <cstdint>
#include <string_view>

namespace strata::common {

enum class AttentionKind : std::uint8_t {
    Gqa = 0,
    Mla,
    SparseDsa,
    Qsa,
    Gdn,
    Gdp,
    SlidingWindow,
};

enum class FfnKind : std::uint8_t {
    DenseSwiGlu = 0,
    DenseGeGlu,
    MoeSwiGlu,
    MoeSqReLu,
};

enum class RopeKind : std::uint8_t {
    NeoX = 0,
    Normal,
    MRoPe,
    YaRn,
};

struct LayerBlockRecipe {
    AttentionKind attn = AttentionKind::Gqa;
    FfnKind ffn = FfnKind::DenseSwiGlu;
    std::uint32_t layer_idx = 0;
    bool has_shared_expert = false;
};

struct TensorNameRule {
    std::string_view canonical_role{};  // Non-owning; caller must ensure lifetime.
    std::string_view pattern{};         // Non-owning; caller must ensure lifetime.
    bool required = true;

    constexpr bool validate() const noexcept {
        return !canonical_role.empty() && !pattern.empty();
    }
};

struct ModelArchRecipe {
    std::string_view name{};
    std::uint32_t vocab_size = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t num_layers = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t num_q_heads = 0;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t num_experts = 0;
    std::uint32_t top_k = 0;
    RopeKind rope_kind = RopeKind::NeoX;
    std::uint32_t max_context = 0;

    constexpr bool is_moe() const noexcept { return num_experts > 0; }

    constexpr std::uint32_t gqa_group_size() const noexcept {
        if (num_kv_heads == 0 || num_q_heads < num_kv_heads ||
            (num_q_heads % num_kv_heads) != 0) {
            return 0;
        }
        return num_q_heads / num_kv_heads;
    }

    constexpr bool validate() const noexcept {
        if (name.empty()) return false;
        if (vocab_size == 0 || hidden_size == 0 || num_layers == 0) return false;
        if (head_dim == 0 || num_q_heads == 0 || num_kv_heads == 0) return false;
        if (num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0) return false;
        if (max_context == 0) return false;
        switch (rope_kind) {
            case RopeKind::NeoX:
            case RopeKind::Normal:
            case RopeKind::MRoPe:
            case RopeKind::YaRn:
                if ((head_dim % 2u) != 0u) return false;
                break;
            default:
                return false;
        }
        if (num_experts > 0) {
            if (top_k == 0 || top_k > num_experts) return false;
        } else {
            if (top_k != 0) return false;
        }
        return true;
    }

    constexpr bool validate_layer(const LayerBlockRecipe& layer) const noexcept {
        if (!validate()) return false;
        if (layer.layer_idx >= num_layers) return false;
        switch (layer.attn) {
            case AttentionKind::Gqa:
            case AttentionKind::Mla:
            case AttentionKind::SparseDsa:
            case AttentionKind::Qsa:
            case AttentionKind::Gdn:
            case AttentionKind::Gdp:
            case AttentionKind::SlidingWindow:
                break;
            default:
                return false;
        }
        bool layer_is_moe = false;
        switch (layer.ffn) {
            case FfnKind::DenseSwiGlu:
            case FfnKind::DenseGeGlu:
                layer_is_moe = false;
                break;
            case FfnKind::MoeSwiGlu:
            case FfnKind::MoeSqReLu:
                layer_is_moe = true;
                break;
            default:
                return false;
        }
        if (layer_is_moe && !is_moe()) return false;
        if (!layer_is_moe && layer.has_shared_expert) return false;
        return true;
    }
};

}  // namespace strata::common
