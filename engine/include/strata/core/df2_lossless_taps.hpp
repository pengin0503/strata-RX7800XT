#pragma once
// Exact-only wire view for the resident CUDA drafter context upload.
// A tap tile can use binary16-high transport only when *every* original
// F32 word already has zero low 16 bits. No numerical conversion, no lost
// mantissa; arbitrary full-F32 tiles keep the original route.
#include <cstddef>
#include <cstdint>
#include <cstring>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define STRATA_DF2_X86_BF16 1
#endif

namespace strata::core {
inline bool df2_pack_exact_bf16_taps_scalar(const float* src,size_t elements,void* dst) noexcept {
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
#if defined(STRATA_DF2_X86_BF16)
__attribute__((target("avx2")))
inline bool df2_pack_exact_bf16_taps_avx2(const float* src,size_t n,void* dst) noexcept {
    auto* out=static_cast<uint8_t*>(dst);
    const auto mask=_mm256_set1_epi32(0xffff);
    size_t i=0;
    for(;n-i>=8;i+=8) {
        const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+i));
        if(!_mm256_testz_si256(v,mask)) return false;
        const auto hi=_mm256_srli_epi32(v,16);
        // Unsigned high halves are in [0,65535], so saturation is exact
        // even for negative zero, NaNs and signed BF16 subnormals.
        const auto packed=_mm_packus_epi32(_mm256_castsi256_si128(hi),_mm256_extracti128_si256(hi,1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+2*i),packed);
    }
    return df2_pack_exact_bf16_taps_scalar(src+i,n-i,out+2*i);
}
#endif
inline bool df2_pack_exact_bf16_taps(const float* src,size_t n,void* dst) noexcept {
#if defined(STRATA_DF2_X86_BF16)
    if(n>=32 && __builtin_cpu_supports("avx2"))return df2_pack_exact_bf16_taps_avx2(src,n,dst);
#endif
    return df2_pack_exact_bf16_taps_scalar(src,n,dst);
}
#undef STRATA_DF2_X86_BF16
} // namespace strata::core
