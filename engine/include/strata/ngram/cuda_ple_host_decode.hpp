#pragma once
// Host decoding of a CUDA PLE wire row. Used for explicit raw-D2H and RAM-tail routes.
#include "strata/ngram/cuda_ple_sm86.h"
#include "strata/quant/iq4nl_codebook.h"
#include <cstdint>
#include <cstring>
namespace strata::ngram {
inline constexpr int8_t cuda_ple_iq4nl_codebook[16]={STRATA_IQ4NL_CODEBOOK_VALUES};
// ---- Host-side exact FP16 -> FP32 & dequant ----
inline float host_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t host_u16(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t host_u32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void host_dequant_row(int32_t fmt, const uint8_t* row, uint32_t head_dim, float* out) noexcept {
    const uint32_t n_blks = head_dim >> 5;
    switch (fmt) {
        case STRATA_PLE_CUDA_FMT_IQ4_NL:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 18u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const uint8_t* qs = bp + 2;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    o[j]      = d * static_cast<float>(cuda_ple_iq4nl_codebook[qs[j] & 0x0Fu]);
                    o[j + 16] = d * static_cast<float>(cuda_ple_iq4nl_codebook[qs[j] >> 4]);
                }
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q5_1:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 24u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const float m = host_fp16_to_fp32(host_u16(bp + 2));
                const uint32_t h = host_u32(bp + 4);
                const uint8_t* qs = bp + 8;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4)    | static_cast<int>(((h >> (j + 16)) & 1u) << 4);
                    o[j]      = static_cast<float>(x0) * d + m;
                    o[j + 16] = static_cast<float>(x1) * d + m;
                }
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q8_0:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 34u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* o = out + b * 32u;
                for (int j = 0; j < 32; ++j) o[j] = static_cast<float>(qs[j]) * d;
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q5_0:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 22u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const uint32_t h = host_u32(bp + 2);
                const uint8_t* qs = bp + 6;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4)    | static_cast<int>(((h >> (j + 16)) & 1u) << 4);
                    o[j]      = static_cast<float>(x0 - 16) * d;
                    o[j + 16] = static_cast<float>(x1 - 16) * d;
                }
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q4_0:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 18u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const uint8_t* qs = bp + 2;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    o[j]      = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
                    o[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
                }
            }
            break;
        default:
            std::memset(out, 0, static_cast<size_t>(head_dim) * sizeof(float));
            break;
    }
}

// Selected positions refer to the original output request, not the compact
// wire buffer. Only the resident rows are decoded here; host-tail and invalid
// positions were filled separately by the caller.
inline void decode_compact_ple_rows(int32_t fmt,uint32_t dim,uint32_t row_bytes,
                                    const uint8_t* packed,const uint32_t* positions,
                                    size_t count,float* out) noexcept {
    for(size_t i=0;i<count;++i)
        host_dequant_row(fmt,packed+i*row_bytes,dim,out+size_t(positions[i])*dim);
}
} // namespace strata::ngram
