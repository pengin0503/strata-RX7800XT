// SPDX-License-Identifier: MIT
#pragma once
#include "strata/kernels/dflash2.hpp"
#include <array>
namespace strata::kernels {
// Each slot holds one replay for an actual context row count; output width
// is also a capture constant. A new weight binding invalidates all slots.
struct Df2GraphSlots {
    std::array<int,kDf2Rows+1> widths{};
    static constexpr bool key(int n,int d) noexcept{return n>0&&n<=kDf2Rows&&d>0&&d<kDf2Rows;}
    constexpr bool ready(int n,int d) const noexcept{return key(n,d)&&widths[n]==d;}
    constexpr void publish(int n,int d) noexcept{if(key(n,d))widths[n]=d;}
};
}
