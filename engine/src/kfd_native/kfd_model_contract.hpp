#pragma once

#include "../glimmer/glimmer_config.hpp"
#include "ffn_quant_contract.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strata::kfd {

template <typename... Types>
[[nodiscard]] constexpr bool needs_iq3_input(Types... types) noexcept {
    return (ffn_quant::format(types).uses_i8() || ...);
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
