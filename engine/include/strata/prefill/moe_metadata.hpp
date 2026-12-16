// Exact opt-in routes for Swift's native Prefill MoE metadata producers/readers.
#pragma once
#include <cstdint>

namespace strata::prefill {

inline int moe_metadata_mode(const char* flag) {
    if (!flag || !*flag || flag[1]) return -1;
    return *flag == '0' ? 0 : *flag == '1' ? 1 : -1;
}

inline bool moe_direct_ids_eligible(int64_t rows, int64_t capacity, int experts, int topk,
                                    bool gfx1101, bool mapped, bool fused, bool debug) {
    return gfx1101 && mapped && !fused && !debug && experts == 256 && topk == 8 &&
           rows > 0 && rows <= capacity && rows <= INT32_MAX / 8;
}

inline bool moe_combine_reuse_eligible(int64_t rows, int hidden, int topk,
                                      bool gfx1101, bool aligned, bool peer_sum, bool per_row_scale) {
    return gfx1101 && aligned && !peer_sum && !per_row_scale && hidden == 2048 && topk == 8 &&
           rows > 0 && rows <= INT32_MAX / 8;
}

}  // namespace strata::prefill
