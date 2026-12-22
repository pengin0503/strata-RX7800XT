#pragma once
// Adapted from Niko1221/Strata commit 642d27b6 (Strata 0.2.37) ar_router_exact.hpp.
// Enables fail-closed mode parsing and HIP route_and_plan_256x8 parity selection on Linux + RDNA3 (gfx1101).

#include <cstddef>

namespace strata::core::ar_router_exact {

enum class Path : int {
    UnfusedNativePlusPlan = 0,
    ExactFastMathFused = 1,
    StockFused = 2,
};

constexpr int normalize_mode(int mode) noexcept {
    return (mode == 1 || mode == 2) ? mode : 0;
}

constexpr int parse_mode(const char* raw) noexcept {
    if (!raw || raw[0] == '\0' || raw[1] != '\0') return 0;
    if (raw[0] == '1') return 1;
    if (raw[0] == '2') return 2;
    return 0;
}

constexpr bool want_fused_plan(bool ar_on,
                               int mode,
                               bool rs_on,
                               bool has_d_res,
                               bool supported) noexcept {
    return ar_on && (normalize_mode(mode) != 2) && !rs_on && has_d_res && supported;
}

constexpr bool use_fast_math(bool do_plan, int mode) noexcept {
    return !do_plan || (normalize_mode(mode) == 1);
}

constexpr Path select_path(bool n_in_range, bool fused_plan_ok, int mode) noexcept {
    if (!n_in_range || !fused_plan_ok) return Path::UnfusedNativePlusPlan;
    return (normalize_mode(mode) == 1) ? Path::ExactFastMathFused : Path::StockFused;
}

}  // namespace strata::core::ar_router_exact
