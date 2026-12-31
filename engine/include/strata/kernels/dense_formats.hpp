#pragma once
#include "strata/artifact/gguf_block_geometry.hpp"
#include <climits>
#include <cstdlib>
#include <limits>

namespace strata::kernels::dense_formats {
enum class Expansion { none, group, wide, flat };
struct Format { Expansion expansion; bool trial; };
constexpr Format get(int t) noexcept {
    constexpr bool trial_flag_stable = false, trial_flag_trial = true;
    switch (t) {
#define STRATA_DENSE_FORMAT(T, DOT, EXP, ADMIT) case T: return {Expansion::EXP, trial_flag_##ADMIT};
#include "strata/kernels/dense_formats.def"
#undef STRATA_DENSE_FORMAT
    default: return {Expansion::none, false};
    }
}
inline bool admitted(int t) noexcept {
    const auto f = get(t);
    if (f.expansion == Expansion::none) return false;
    if (!f.trial) return true; // Existing formats do not read the environment.
    const char* flag = t == int(quant::Type::Q4_1) ? "STRATA_DENSE_Q4_1" :
                       t == int(quant::Type::Q2_K) ? "STRATA_DENSE_Q2_K" : nullptr;
    if (!flag) return false;
    const char* value = std::getenv(flag);
    return value && value[0] == '1' && value[1] == '\0';
}
constexpr bool group(Expansion e) noexcept { return e == Expansion::group || e == Expansion::wide; }

// The group kernels use an int group-in-row and 1D grids; keep both byte
// address spaces and every intermediate product representable before launch.
// flat IQ expansion works in 256-value units, never across a partial GGUF row.
constexpr bool valid_slice(int t, int64_t row0, int64_t rows, int64_t cols,
                           int64_t ld, int bytes_per_output) noexcept {
    const auto e = get(t).expansion;
    int be = 0, bb = 0;
    if (e == Expansion::none || !block_geometry(t, be, bb) || row0 < 0 || rows <= 0 ||
        cols <= 0 || cols % be || ld < cols || (bytes_per_output != 2 && bytes_per_output != 4)) return false;
    const auto limit = (std::numeric_limits<int64_t>::max)();
    if (cols / be > limit / bb) return false;
    const auto row_bytes = cols / be * bb;
    if (row0 > limit / row_bytes - rows ||
        ld > limit / bytes_per_output / rows) return false;
    if (e == Expansion::flat) return cols % 256 == 0 && ld == cols && rows <= INT_MAX / (cols / 256);
    // Packed Q8 is the largest launch (4 lanes per group, 256 lanes per CTA).
    return cols / 32 <= INT_MAX && rows <= (int64_t(INT_MAX) * 64) / (cols / 32);
}
}  // namespace strata::kernels::dense_formats
