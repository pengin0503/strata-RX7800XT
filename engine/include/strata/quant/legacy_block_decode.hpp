#pragma once

#include <cstdint>

namespace strata::quant {

// Legacy GGUF 32-element planes. High bits, when present, are one
// little-endian bit map; low nibbles address the first 16 elements, high
// nibbles the next 16. The non-affine format must preserve signed zero.
template<bool FiveBit, bool Affine>
inline void decode_split_nibbles32(const uint8_t* packed, uint32_t high, float d, float m, float* out) noexcept {
  for(unsigned j=0;j<16;++j) {
    int lo=packed[j]&15, hi=packed[j]>>4;
    if constexpr(FiveBit) { lo+=((high>>j)&1u)<<4; hi+=((high>>(j+16))&1u)<<4; }
    if constexpr(Affine) { out[j]=lo*d+m; out[j+16]=hi*d+m; }
    else { constexpr int zero=FiveBit?16:8; out[j]=(lo-zero)*d; out[j+16]=(hi-zero)*d; }
  }
}

}  // namespace strata::quant
