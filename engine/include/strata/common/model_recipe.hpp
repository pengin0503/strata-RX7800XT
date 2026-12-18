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
    std::string_view canonical_role{};
    std::string_view pattern{};
    bool required = true;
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
        return num_kv_heads > 0 ? (num_q_heads / num_kv_heads) : 0;
    }

    constexpr bool validate() const noexcept {
        if (name.empty()) return false;
        if (vocab_size == 0 || hidden_size == 0 || num_layers == 0) return false;
        if (head_dim == 0 || num_q_heads == 0 || num_kv_heads == 0) return false;
        if (num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0) return false;
        if (max_context == 0) return false;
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
        const bool layer_is_moe =
            (layer.ffn == FfnKind::MoeSwiGlu || layer.ffn == FfnKind::MoeSqReLu);
        if (layer_is_moe && !is_moe()) return false;
        if (!layer_is_moe && layer.has_shared_expert) return false;
        return true;
    }
};

}  // namespace strata::common
