#pragma once

// Thin, data-driven model-recipe contract for Strata.
// Enables adding a new model family with ~1 recipe header + 1 tensor-name mapper
// without duplicating GPU/CPU kernels, quant codecs, or serving/loader plumbing.

#include <cstdint>
#include <optional>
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

enum class RouterBiasSpace : std::uint8_t { Invalid=0, Logit=1, Score=2 };
constexpr RouterBiasSpace parse_router_bias_space(std::string_view s) noexcept {
    return s=="logit" ? RouterBiasSpace::Logit : s=="score" ? RouterBiasSpace::Score : RouterBiasSpace::Invalid;
}
constexpr std::string_view router_bias_space_name(RouterBiasSpace d) noexcept {
    return d==RouterBiasSpace::Logit ? "logit" : d==RouterBiasSpace::Score ? "score" : "invalid";
}

enum class FfnKind : std::uint8_t {
    DenseSwiGlu = 0,
    DenseGeGlu,
    MoeSwiGlu,
    MoeSqReLu,
};

// Projection-output coordinates, never byte strides in packed quantized weights.
enum class GateUpOrder : std::uint8_t { Unknown, Separate, GateThenUp, UpThenGate, EvenGate, OddGate };
struct ActivationView {
    std::uint8_t source;
    std::uint64_t first, stride, count;
};
struct GateUpViews { ActivationView gate, up; };
constexpr std::optional<GateUpViews> gate_up_views(GateUpOrder order, std::uint64_t width) noexcept {
    if (!width || (order != GateUpOrder::Separate && width > UINT64_MAX / 2)) return {};
    switch (order) {
    case GateUpOrder::Separate:   return GateUpViews{{0,0,1,width}, {1,0,1,width}};
    case GateUpOrder::GateThenUp: return GateUpViews{{0,0,1,width}, {0,width,1,width}};
    case GateUpOrder::UpThenGate: return GateUpViews{{0,width,1,width}, {0,0,1,width}};
    case GateUpOrder::EvenGate:   return GateUpViews{{0,0,2,width}, {0,1,2,width}};
    case GateUpOrder::OddGate:    return GateUpViews{{0,1,2,width}, {0,0,2,width}};
    default: return {};
    }
}
enum class SwiGluRoute : std::uint8_t { Unresolved, Packed, Separate, Strided };
constexpr SwiGluRoute swiglu_route(FfnKind kind, GateUpOrder order, bool strided) noexcept {
    if (kind != FfnKind::DenseSwiGlu && kind != FfnKind::MoeSwiGlu) return SwiGluRoute::Unresolved;
    switch (order) {
    case GateUpOrder::GateThenUp: return SwiGluRoute::Packed;
    case GateUpOrder::Separate: return SwiGluRoute::Separate;
    case GateUpOrder::UpThenGate: case GateUpOrder::EvenGate: case GateUpOrder::OddGate:
        return strided ? SwiGluRoute::Strided : SwiGluRoute::Unresolved;
    default: return SwiGluRoute::Unresolved;
    }
}

// A recognized projection is independent of whether this backend has a
// compatible activation. Widths are physical output elements of each GEMM.
struct FfnProjection {
    std::int64_t first_width=0, second_width=0;
    SwiGluRoute activation=SwiGluRoute::Unresolved;
};
constexpr FfnProjection resolve_ffn_projection(std::int64_t width, bool separate,
                                                FfnKind kind, GateUpOrder order, bool strided=false) noexcept {
    if (width<=0 || (!separate && width>INT64_MAX/2)) return {};
    const bool shape_matches_order = separate == (order==GateUpOrder::Separate);
    return {separate?width:2*width,separate?width:0,
            shape_matches_order ? swiglu_route(kind,order,strided) : SwiGluRoute::Unresolved};
}
inline constexpr auto plamo_gate_up_order=GateUpOrder::GateThenUp;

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
