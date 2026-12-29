// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// GGUF IQ/MXFP4 layouts derived from ggml (MIT, Copyright 2023-2026 the ggml
// authors, engine/third_party/strata-ggml/LICENSE). Use Strata's codebooks.
#pragma once

#if defined(__CUDACC__)
#define GGML_COMMON_IMPL_CUDA
#define NANO_INLINE __device__ __forceinline__
#elif defined(__AMDGCN__)
#define GGML_COMMON_IMPL_C
#define NANO_INLINE inline __attribute__((always_inline))
#else
#include <cmath>
#define GGML_COMMON_IMPL_CPP
#define NANO_INLINE inline
#endif
#include "strata/quant/strata-quant-common.h"

namespace strata::kfd::nano {

// Launch one expert at a time, 32 threads per workgroup. In order:
// nano_expert_up   4096 groups, BF16[768]   -> activated FP32[4096]
// nano_expert_down  768 groups, FP32[4096] -> unweighted FP32[768]
// Weights are raw GGUF rows, without padding. Validate both lengths as
// 12288 * block_bytes(type) before upload. Each projection has its own type.
struct Args {
    const unsigned char* weights;
    const void* input;
    float* output;
    unsigned type;
    unsigned reserved;
};
static_assert(sizeof(Args) == 32 && alignof(Args) == 8);

// Size of a 256-element tile (one IQ block or eight MXFP4 blocks).
NANO_INLINE constexpr unsigned block_bytes(unsigned type) {
    switch (type) {
        case 16: return 66;  // IQ2_XXS
        case 17: return 74;  // IQ2_XS
        case 18: return 98;  // IQ3_XXS
        case 21: return 110; // IQ3_S
        case 22: return 82;  // IQ2_S
        case 39: return 136; // MXFP4
        default: return 0;
    }
}

NANO_INLINE unsigned read16(const unsigned char* p) {
    return p[0] | unsigned(p[1]) << 8;
}

NANO_INLINE float float_bits(unsigned bits) {
#if defined(__CUDACC__)
    return __uint_as_float(bits);
#else
    return __builtin_bit_cast(float, bits);
#endif
}

struct Group {
    uint64_t grid;
    unsigned signs;
    float scale;
    NANO_INLINE float value(unsigned j) const {
        const float w = scale * float((grid >> (8*j)) & 255);
        return signs & (1u << j) ? -w : w;
    }
};

// One lane decodes eight consecutive weights from a 256-element block.
// Byte loads also handle the 2 mod 4 alignment of alternating IQ blocks.
NANO_INLINE Group decode(const unsigned char* block, unsigned type, unsigned lane) {
    if (type == 39) {
        // Each 17-byte block stores 16 low nibbles then 16 high nibbles.
        // The GGML E2M1 table is doubled, so halve its E8M0 scale.
        const auto* p = block + 17*(lane/4);
        const unsigned e = p[0];
        const float d = float_bits(e < 2 ? 0x00200000u << e : (e-1) << 23);
        uint64_t grid = 0;
        unsigned signs = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned code = p[1 + 8*(lane%2) + j] >> (4*((lane/2)%2));
            grid |= uint64_t(kvalues_mxfp4[code & 7]) << (8*j);
            signs |= ((code >> 3) & 1) << j;
        }
        return {grid, signs, d};
    }
    const auto bits = static_cast<unsigned short>(read16(block));
#if defined(__CUDACC__)
    float d;
    asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(bits));
#else
    float d = float(__builtin_bit_cast(_Float16, bits));
#endif
    const auto* q = block + 2;
    const unsigned g = lane / 4, l = lane % 4;
    if (type == 16 || type == 18) {
        const auto* p = type == 16 ? q + 8*g + 4 : q + 64 + 4*g;
        const unsigned aux = read16(p) | (read16(p+2) << 16);
        const unsigned signs = ksigns_iq2xs[(aux >> (7*l)) & 127];
        const float scale = d * (0.5f + float(aux >> 28));
        if (type == 16)
            return {iq2xxs_grid[q[8*g+l]], signs, scale * 0.25f};
        return {iq3xxs_grid[q[2*lane]] | (uint64_t(iq3xxs_grid[q[2*lane+1]]) << 32),
                signs, scale * 0.5f};
    }
    if (type == 21) {
        const unsigned hi = q[64+g] >> (2*l);
        const unsigned a = q[2*lane] | ((hi & 1) << 8);
        const unsigned b = q[2*lane+1] | ((hi & 2) << 7);
        const unsigned scale = (q[104+g/2] >> (4*(g%2))) & 15;
        return {iq3s_grid[a] | (uint64_t(iq3s_grid[b]) << 32),
                q[72+lane], d * float(1+2*scale)};
    }
    const unsigned scales = q[(type == 17 ? 64 : 72) + g];
    const float scale = d * (0.5f + float((scales >> (4*(l/2))) & 15)) * 0.25f;
    if (type == 17) {
        const unsigned code = read16(q + 2*lane);
        return {iq2xs_grid[code & 511], ksigns_iq2xs[code >> 9], scale};
    }
    const unsigned code = q[lane] | (((q[64+g] >> (2*l)) & 3) << 8);
    return {iq2s_grid[code], q[32+lane], scale};
}

// ncx_kernels.cu::act_relu2, Niko1221/Strata 464a7bde8c67caf98a65a971fa8bc9856720941c
NANO_INLINE float activate(float x) {
#if defined(__CUDACC__)
    if (!isfinite(x)) return x;
#else
    if (!__builtin_isfinite(x)) return x;
#endif
    if (x <= 0.f) return 0.f;
    const float z = x / 16.f;
#if !defined(__CUDACC__)
    // Avoid cancellation in (1-exp(-2z))/(1+exp(-2z)) close to zero.
    float t;
    if (z < 0.125f) {
        const float a = z*z;
        t = z * (1.f + a * (-1.f/3 + a * (2.f/15 - a * (17.f/315))));
    } else {
        const float exponent = -2.8853900817779268f * z;
#if defined(__AMDGCN__)
        const float e = __builtin_amdgcn_exp2f(exponent);
#else
        const float e = std::exp2(exponent);
#endif
        t = (1.f - e) / (1.f + e);
    }
#else
    const float t = tanhf(z);
#endif
    const float r = 16.f * t;
    return r*r;
}

template<bool Up>
NANO_INLINE float dot_lane(Args args, unsigned row, unsigned lane) {
    constexpr unsigned blocks = Up ? 3 : 16;
    const unsigned stride = block_bytes(args.type);
    float sum = 0;
    for (unsigned b = 0; b < blocks; ++b) {
        const auto group = decode(args.weights + (row*blocks+b)*stride, args.type, lane);
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned k = b*256 + lane*8 + j;
            float x;
            if constexpr (Up) {
                const unsigned bits = unsigned(static_cast<const unsigned short*>(args.input)[k]) << 16;
                x = float_bits(bits);
            } else {
                x = static_cast<const float*>(args.input)[k];
            }
#if defined(__CUDACC__)
            sum = __fmaf_rn(group.value(j), x, sum);
#else
            sum = __builtin_fmaf(group.value(j), x, sum);
#endif
        }
    }
    return sum;
}

#if !defined(__AMDGCN__) && !defined(__CUDACC__)
// Host verification only. Match the wave reduction tree, with libm as an
// independent activation oracle for the freestanding AMD implementation.
template<bool Up>
inline bool reference_gemv(Args args) {
    for (unsigned row = 0; row < (Up ? 4096 : 768); ++row) {
        float partial[32];
        for (unsigned i = 0; i < 32; ++i) partial[i] = dot_lane<Up>(args, row, i);
        for (unsigned step = 16; step; step /= 2)
            for (unsigned i = 0; i < step; ++i) partial[i] += partial[i+step];
        float v = partial[0];
        if (!std::isfinite(v)) return false;
        if constexpr (Up) {
            const float r = v > 0 ? 16.f * std::tanh(v / 16.f) : 0.f;
            v = r*r;
        }
        args.output[row] = v;
    }
    return true;
}

inline bool reference(const Args& up, const Args& down) {
    auto valid = [](const Args& a) {
        return a.weights && a.input && a.output && !a.reserved && block_bytes(a.type);
    };
    if (!valid(up) || !valid(down) || down.input != up.output || down.output == up.output)
        return false;
    return reference_gemv<true>(up) && reference_gemv<false>(down);
}
#endif
} // namespace strata::kfd::nano
#undef NANO_INLINE
