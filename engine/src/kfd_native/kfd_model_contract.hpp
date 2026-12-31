#pragma once

#include "../glimmer/glimmer_config.hpp"
#include "ffn_quant_contract.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <limits>

namespace strata::kfd {

template <typename... Types>
[[nodiscard]] constexpr bool needs_iq3_input(Types... types) noexcept {
    return (ffn_quant::format(types).uses_i8() || ...);
}

// Keep the representation demand of the actual consumers distinct from
// the format of the model as a whole. An unknown producer/consumer cannot
// prove any output dead and must fall back.
struct RowActivationDemand {
    bool valid, f16, packed;
    [[nodiscard]] constexpr bool packed_only() const noexcept {
        return valid && packed && !f16;
    }
    [[nodiscard]] constexpr bool f16_only() const noexcept {
        return valid && f16 && !packed;
    }
};
template<typename... Types>
[[nodiscard]] constexpr RowActivationDemand row_activation_demand(Types... types) noexcept {
    return {sizeof...(types)>0 && ((ffn_quant::format(types).family!=ffn_quant::Family::none)&&...),
            (ffn_quant::format(types).uses_fp16()||...),
            (ffn_quant::format(types).uses_i8()||...)};
}
[[nodiscard]] constexpr bool row_postnorm_half_only(bool requested,bool compatible,
        bool extra_f16_consumer,RowActivationDemand demand) noexcept {
    return requested && compatible && !extra_f16_consumer && demand.packed_only();
}

// Entry RMSNorm normally materializes FP32, casts to F16 and always
// launches a separate packing kernel. Only select the fused producer for
// known actual consumers, with the exact symbol for their representations.
struct EntryNormOutputPlan { bool fused, write_f16, write_i8; };
[[nodiscard]] constexpr EntryNormOutputPlan entry_norm_output_plan(
        bool requested,bool f16_available,bool packed_available,
        RowActivationDemand demand,bool compatible) noexcept {
    if(!requested||!compatible||!demand.valid||(!demand.f16&&!demand.packed)||
        (demand.packed?!packed_available:!f16_available))return {};
    return {true,demand.f16,demand.packed};
}

// Safe reusable F32 producer -> half-rounded I8 epilogue contract.
struct PackedEpilogueView { uint64_t va{}, bytes{}; };
struct PackedEpiloguePlan { uint32_t gx,gy; uint64_t out,scale; };
[[nodiscard]] constexpr bool valid_packed_view(PackedEpilogueView view,uint64_t required,
        uint64_t alignment=1) noexcept {
    return view.va && alignment && view.va%alignment==0 &&
        required && required<=view.bytes && required<=UINT64_MAX-view.va;
}
[[nodiscard]] constexpr bool packed_views_overlap(PackedEpilogueView a,uint64_t na,
        PackedEpilogueView b,uint64_t nb) noexcept {
    // Compare distances, without forming a potentially overflowing end.
    return a.va<=b.va ? b.va-a.va<na : a.va-b.va<nb;
}
[[nodiscard]] constexpr std::optional<PackedEpiloguePlan> packed_epilogue_plan(
        bool compatible,int32_t m,int32_t k,PackedEpilogueView input,PackedEpilogueView second,
        PackedEpilogueView out,PackedEpilogueView scale,bool two_inputs) noexcept {
    if(!compatible||m<=0||k<=0||k%32)return {};
    const uint64_t n=static_cast<uint64_t>(m)*k;
    if(n>static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))return {};
    const uint64_t f32=n*4,sc=n/8;
    if(!valid_packed_view(input,f32,4)||!valid_packed_view(out,n)||
        !valid_packed_view(scale,sc,4)||
        packed_views_overlap(input,f32,out,n)||packed_views_overlap(input,f32,scale,sc)||
        packed_views_overlap(out,n,scale,sc))return {};
    if(two_inputs&&(!valid_packed_view(second,f32,4)||
        packed_views_overlap(second,f32,out,n)||packed_views_overlap(second,f32,scale,sc)))return {};
    return PackedEpiloguePlan{static_cast<uint32_t>((static_cast<uint64_t>(k)+127)/128),
        static_cast<uint32_t>(m),out.va,scale.va};
}

// Row and verify IQ3 projections consume packed bytes + block scales.
// Separate gate/up must first finish reading their FP32 outputs for SiLU.
struct FfnDownInputs {
    uint64_t f16, i8, scale;
    [[nodiscard]] constexpr bool needs_quantize() const noexcept {
        return f16 != 0 && i8 != 0;
    }
};

[[nodiscard]] constexpr FfnDownInputs ffn_down_inputs(
    uint32_t down_type, bool fused_iq3, uint64_t f16, uint64_t gate, uint64_t up) noexcept {
    if (!needs_iq3_input(down_type)) return {f16, 0, 0};
    return {fused_iq3 ? 0 : f16, gate, up};
}

// This only replaces an existing separate SiLU + quantize path. An
// already-fused producer still has live input activations and cannot
// write back into those buffers while its other CTAs read them.
[[nodiscard]] constexpr FfnDownInputs packed_silu_outputs(FfnDownInputs legacy,
        std::optional<PackedEpiloguePlan> plan) noexcept {
    if(!legacy.needs_quantize()||!plan)return legacy;
    return {0,plan->out,plan->scale};
}

struct HeadScreenLayout {
    int32_t hot, picks, max_unique;
    uint64_t count_offset, picks_offset, bytes;
};

// Each row writes exactly 'hot' block IDs, including padding. Retain all
// possible distinct IDs so deduplication never drops a block by atomic order.
[[nodiscard]] constexpr HeadScreenLayout head_screen_layout(
    int32_t blocks, int32_t rows, int32_t requested_hot) noexcept {
    const int32_t hot = std::clamp(requested_hot, 1, blocks);
    const int32_t picks = rows * hot;
    const int32_t unique = std::min(blocks, picks);
    const uint64_t count_offset = static_cast<uint64_t>(unique) * sizeof(uint32_t);
    const uint64_t picks_offset = (count_offset + sizeof(uint32_t) + 255u) & ~uint64_t{255};
    return {hot, picks, unique, count_offset, picks_offset,
            picks_offset + static_cast<uint64_t>(picks) * sizeof(uint32_t)};
}

// The KFD embedding and Q6_K output kernels address the same V x H matrix
// geometry directly. GGUF payload bounds alone do not validate that layout.
[[nodiscard]] constexpr bool valid_vocab_layout(
    std::span<const uint64_t> embedding, std::span<const uint64_t> head,
    size_t tokenizer_size, bool dflash2) noexcept {
    using Config = glimmer::GlimmerConfig;
    const int32_t highest_fixed_id = dflash2 ? glimmer::DFlash2Config::kMaskTokenId
                                             : Config::kImageTokenId;
    return embedding.size() == 2 && head.size() == 2 &&
           embedding[0] == Config::kHiddenSize && head[0] == Config::kHiddenSize &&
           embedding[1] == head[1] && embedding[1] == tokenizer_size &&
           tokenizer_size > static_cast<size_t>(highest_fixed_id) && tokenizer_size % 16 == 0;
}

} // namespace strata::kfd
