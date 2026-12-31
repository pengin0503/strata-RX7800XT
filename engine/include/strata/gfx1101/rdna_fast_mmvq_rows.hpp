#pragma once
#include "strata/quant/types.hpp"
namespace strata::gfx1101 {
// RDNA-FAST's gfx1100 measurements: cheap block dots prefer one row at T=2/3;
// Q8 at T=2..4. Independent trial policy for already-existing gfx1101
// exact multi-column kernels only; do not broaden admitted formats.
[[nodiscard]] constexpr bool rdna_fast_trial_rows1(bool enabled,bool gfx1101,int wire,int cols) noexcept {
    if(!enabled || !gfx1101 || cols<2 || cols>4)return false;
    using strata::quant::Type;
    switch(static_cast<Type>(wire)){
    case Type::Q8_0:return true;
    case Type::Q4_0:case Type::Q5_0:case Type::IQ4_NL:case Type::IQ4_XS:return cols<=3;
    default:return false;
    }
}
}
