#pragma once
#include <array>
#include <bit>
#include <cstdint>

namespace strata::quant {
// Unscaled signed OCP E4M3FN, not the halved unsigned NVFP4 scale.
// Both zero signs and both NaN signs survive an exact row decode.
inline constexpr std::array<float,256> kE4m3fnF32=[] {
    std::array<float,256> a{};
    for (uint32_t i=0;i<256;++i) {
        const uint32_t m=i&7U, e=(i>>3)&15U, s=(i&128U)<<24;
        const uint32_t mag=e==0 ? std::bit_cast<uint32_t>(static_cast<float>(m)/512.0f) :
                           e==15 && m==7 ? 0x7fc00000U : ((e+120U)<<23)|(m<<20);
        a[i]=std::bit_cast<float>(s|mag);
    }
    return a;
}();
} // namespace strata::quant
