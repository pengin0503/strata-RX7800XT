#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && !defined(_WIN32)
#include <cpuid.h>
#endif

#if defined(__x86_64__) && !defined(_WIN32)
extern "C" {
float glimmer_asm_vec_dot_f32_avx2(const float* a, const float* b, std::size_t n);
void glimmer_asm_rope_apply_f32_avx2(
    float* qk, const float* cos_tbl, const float* sin_tbl, std::size_t half_dim);
void glimmer_asm_ffn_block_absmax_avx2(
    const float* gate, float* block_max_out, std::size_t num_blocks);
}
#endif

namespace strata::glimmer::x86_asm {

inline bool cpu_has_avx2_fma_swiglu() noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
    static const bool supported = []() noexcept -> bool {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0 || eax < 7) {
            return false;
        }
        // Check CPUID.(EAX=1):ECX for OSXSAVE (bit 27), AVX (bit 28), FMA (bit 12)
        if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
            return false;
        }
        constexpr unsigned int kOsxsave = 1u << 27;
        constexpr unsigned int kAvx = 1u << 28;
        constexpr unsigned int kFma = 1u << 12;
        if ((ecx & (kOsxsave | kAvx | kFma)) != (kOsxsave | kAvx | kFma)) {
            return false;
        }
        // Check OS XCR0 saves XMM (bit 1) and YMM (bit 2) state
        unsigned int xcr0_lo = 0, xcr0_hi = 0;
        __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        if ((xcr0_lo & 0x6u) != 0x6u) {
            return false;
        }
        // Check CPUID.(EAX=7, ECX=0):EBX for AVX2 (bit 5)
        if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
            return false;
        }
        constexpr unsigned int kAvx2 = 1u << 5;
        return (ebx & kAvx2) != 0;
    }();
    return supported;
#else
    return false;
#endif
}

inline float vec_dot_f32_scalar(const float* a, const float* b, std::size_t n) noexcept {
    float acc = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline void rope_apply_f32_scalar(
    float* qk, const float* cos_tbl, const float* sin_tbl, std::size_t half_dim) noexcept {
    for (std::size_t i = 0; i < half_dim; ++i) {
        const float x0 = qk[i];
        const float x1 = qk[i + half_dim];
        const float c = cos_tbl[i];
        const float s = sin_tbl[i];
        qk[i] = x0 * c - x1 * s;
        qk[i + half_dim] = x0 * s + x1 * c;
    }
}

inline void ffn_block_absmax_scalar(
    const float* gate, float* block_max_out, std::size_t num_blocks) noexcept {
    constexpr std::size_t kBlockSize = 256;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float* blk = gate + b * kBlockSize;
        float m = 0.0f;
        for (std::size_t i = 0; i < kBlockSize; ++i) {
            const float av = std::fabs(blk[i]);
            if (av > m) {
                m = av;
            }
        }
        block_max_out[b] = m;
    }
}

inline float vec_dot_f32(const float* a, const float* b, std::size_t n) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
    if (cpu_has_avx2_fma_swiglu()) {
        return glimmer_asm_vec_dot_f32_avx2(a, b, n);
    }
#endif
    return vec_dot_f32_scalar(a, b, n);
}

inline void rope_apply_f32(
    float* qk, const float* cos_tbl, const float* sin_tbl, std::size_t half_dim) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
    if (cpu_has_avx2_fma_swiglu()) {
        glimmer_asm_rope_apply_f32_avx2(qk, cos_tbl, sin_tbl, half_dim);
        return;
    }
#endif
    rope_apply_f32_scalar(qk, cos_tbl, sin_tbl, half_dim);
}

inline void ffn_block_absmax(
    const float* gate, float* block_max_out, std::size_t num_blocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
    if (cpu_has_avx2_fma_swiglu()) {
        glimmer_asm_ffn_block_absmax_avx2(gate, block_max_out, num_blocks);
        return;
    }
#endif
    ffn_block_absmax_scalar(gate, block_max_out, num_blocks);
}

}  // namespace strata::glimmer::x86_asm
