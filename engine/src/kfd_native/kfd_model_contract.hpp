#pragma once

#include "../glimmer/glimmer_config.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace strata::kfd {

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
