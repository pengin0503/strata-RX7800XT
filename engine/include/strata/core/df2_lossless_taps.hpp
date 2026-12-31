#pragma once
// Exact-only wire view for the resident CUDA drafter context upload.
// A tap tile can use binary16-high transport only when *every* original
// F32 word already has zero low 16 bits. No numerical conversion, no lost
// mantissa; arbitrary full-F32 tiles keep the original route.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::core {
inline bool df2_pack_exact_bf16_taps(const float* src,size_t elements,void* dst) noexcept {
    auto* bytes=static_cast<uint8_t*>(dst);
    for(size_t i=0;i<elements;++i) {
        uint32_t bits;
        std::memcpy(&bits,src+i,4);
        if(bits&0xffffu)return false;
        const uint16_t hi=static_cast<uint16_t>(bits>>16);
        std::memcpy(bytes+i*2,&hi,2);
    }
    return true;
}
} // namespace strata::core
