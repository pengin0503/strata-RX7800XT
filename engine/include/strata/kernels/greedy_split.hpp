#pragma once

#include "strata/kernels/gfx_arch.hpp"

namespace strata::kernels::greedy_split {

inline bool requested(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}

inline bool device(const char* arch, int wave) {
    return wave == 32 && gfx_arch_is(arch, "gfx1101");
}

// Same geometry as split_part_body. Never round up an unbounded int.
constexpr int span = 4096;
constexpr int max_blocks = 64;
constexpr int max_rows = 64;
constexpr int blocks(int rows, int vocab, int penalty_last_n, bool bias) {
    if (rows <= 0 || rows > max_rows || vocab <= span || vocab > span * max_blocks ||
        penalty_last_n > 0 || bias) return 0;
    return (vocab + span - 1) / span;
}

} // namespace strata::kernels::greedy_split
