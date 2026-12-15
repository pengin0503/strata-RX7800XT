#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"

namespace strata::core {

// Use the same frozen answer for every price and carve of this engine start.
// This is an allocation change, not permission to replace reference angles with device math.
constexpr bool session_rope_omission_requested(const char* value) noexcept {
    return value && value[0] == '1' && value[1] == '\0';
}

constexpr bool session_with_rope_table(const ModelGeometry& g, bool native_text, bool native_rope,
                                       bool native_indexer, const char* omit, const char* reference) noexcept {
    const bool native_shapes = g.n_rot == 64 && (g.head_dim == 256 || g.head_dim == 128) &&
                               g.idx_key_dim == 128 && g.idx_block == 4;
    return !session_rope_omission_requested(omit) || strata::kernels::rope_table_requested(reference) ||
           !native_text || !native_rope || !native_indexer || !native_shapes;
}

}  // namespace strata::core
