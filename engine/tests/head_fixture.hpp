#pragma once

#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace head_fixture {
constexpr int stripes = strata::kernels::kNonfiniteBlocks;
constexpr int widths[] = {4096, 4097, 65535, 65536, 65537, 131072, 131073, 248320, 262144, 262145, 524288};

// Interleaved ties, all-invalid rows and dirty -> clean reuse. No reliance
// on the candidate's partitioning, sign encoding or bitwise NaN test.
inline void fill(float* row, int n, int replay, int r) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const int span = (n + stripes - 1) / stripes;
    for (int i = 0; i < n; ++i) row[i] = float((i * 71 + r * 37 + replay) % 103 - 51);
    row[n - 2] = row[r + 19] = 70;
    switch (replay) {
    case 0:
        for (int b = 0; b < stripes; ++b)
            row[std::min(n, (b + 1) * span) - 1] = b % 3 == 0 ? nan : (b % 3 == 1 ? -inf : inf);
        break;
    case 2: std::fill_n(row, n, r % 2 ? -inf : nan); break;
    case 3:
        row[(r % stripes) * span] = nan;
        row[n - 1] = inf;
        break;
    case 4:
        std::fill_n(row, n, -1.f);
        row[n - 1] = 0.f;
        row[7] = -0.f;
        break;
    }
}

struct Result {
    int id = 0;
    std::array<uint32_t, stripes> flags{};
};
inline Result reference(const float* row, int n) {
    Result result;
    float best = -std::numeric_limits<float>::infinity();
    const int span = (n + stripes - 1) / stripes;
    for (int i = 0; i < n; ++i) {
        if (row[i] > best) { best = row[i]; result.id = i; }
        if (!std::isfinite(row[i])) result.flags[i / span] = 1;
    }
    return result;
}
}  // namespace head_fixture
