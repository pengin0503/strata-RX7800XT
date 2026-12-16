#pragma once
#include <cstddef>
#include <cstdint>

// Chunk-local wire format. Each Swift n-gram is eight 128-value Q8_0 heads.
// One CTA consumes exactly one group; the map and dictionary share one DMA.
namespace strata::kernels::ple_q8_groups {
inline constexpr size_t heads = 8, per_token = 2;
inline constexpr size_t values = heads * 128, bytes = values / 32 * 34;
inline constexpr size_t min_tokens = 4096, max_tokens = 65536;
constexpr size_t map_bytes(size_t tokens) { return per_token * tokens * sizeof(uint32_t); }
constexpr size_t payload(size_t tokens, size_t distinct) { return map_bytes(tokens) + distinct * bytes; }
constexpr bool valid(size_t tokens, size_t distinct) {
    // Require at least 1/8 fewer reader rows, not just a 1-byte DMA benefit.
    return tokens >= min_tokens && tokens <= max_tokens && distinct &&
           distinct <= per_token * tokens * 7 / 8;
}
}  // namespace strata::kernels::ple_q8_groups
