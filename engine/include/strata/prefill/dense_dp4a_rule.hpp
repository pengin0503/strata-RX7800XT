#pragma once
// Adapted from Niko1221/Strata commit 642d27b6 (Strata 0.2.37) dense_dp4a_rule.hpp.
// Removes CUDA sm_75-only gate so RDNA3 (gfx1100/gfx1101) INT8 dot / WMMA prefill shares the shape contract.

#include <cstdint>

namespace strata::prefill::dense_dp4a {

constexpr bool shape_ok(int ggml_type, int T, int N, int K, int ldx = 0) noexcept {
    if (T < 32 || N <= 0 || K <= 0) return false;
    if (ldx != 0 && ldx != K) return false;
    if ((K % 32) != 0) return false;
    if (ggml_type == 8) return true;  // Q8_0
    if ((ggml_type == 12 || ggml_type == 13 || ggml_type == 14) && (K % 256) == 0) {
        return true;  // Q4_K, Q5_K, Q6_K
    }
    return false;
}

constexpr bool rdna3_arch_ok(int gfx_id) noexcept {
    return gfx_id == 1100 || gfx_id == 1101 || gfx_id == 1102;
}

}  // namespace strata::prefill::dense_dp4a
