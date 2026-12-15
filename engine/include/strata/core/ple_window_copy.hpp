#pragma once
#include <cstdint>
namespace strata::core {
// Restrict the fused wait to short decode windows: one waiting block per
// row, at most eight blocks. Long windows retain the bandwidth-oriented copy.
template<class Wait, class Copy, class Fused>
inline void copy_ple_window_input(bool needs_wait, bool opt, int64_t rows, int64_t width,
                                  Wait wait, Copy copy, Fused fused) {
    if (needs_wait && opt && rows > 0 && rows <= 8 && width > 0 && width <= 8192 && width % 4 == 0) {
        fused();
        return;
    }
    if (needs_wait) wait();
    copy();
}
}
