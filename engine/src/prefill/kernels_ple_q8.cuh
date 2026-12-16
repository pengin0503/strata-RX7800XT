// Included in kernels.cu after the existing act16 / hf_sat / bf_lo conversion helpers.
// Eight adjacent lanes cover one 34-byte block. Each writes a contiguous 8-byte image per plane.
// The raw codes start at offset 2, with alternating half-word alignment; do not cast to uint32_t*.
#pragma once

template <bool Native, bool Low>
__device__ __forceinline__ void ple_q8_image_store(const uint8_t* block, uint16_t* hi, uint16_t* lo,
                                                   uint16_t* key, unsigned g) {
    const bool as_f16 = g_act_f16 != 0;
    const bool diagnostics = (Native || as_f16) && g_f16_range_on;
    const float scale = strata::kernels::f32_from_f16(uint16_t(block[0] | (block[1] << 8)));
    uint32_t codes;
    __builtin_memcpy(&codes, block + 2 + (g & 7u) * 4u, sizeof codes);
    // The baseline calls hf_sat once per FP16 image (twice for native + FP16 value).
    // Keep that exact count, but hoist the optional atomics out of the hot unrolled loop.
    // Recomputing the same exact products here costs work only in STRATA_F16_RANGE mode.
    if (diagnostics) {
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const float x = float(int8_t(codes >> (i * 8))) * scale;
            if constexpr (Native) f16_range_note(x);
            if (as_f16) f16_range_note(x);
        }
    }
    uint16_t h[4], l[4], k[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Same signed code and exact FP32 product as dequant_q8_0_kernel. Keep the BF16 remainder
        // relative to the rounded high plane, not to the native key and not to a half multiply.
        const float x = float(int8_t(codes >> (i * 8))) * scale;
        // act16(x) with the device's mode read once. Both FP16 images share the saturated bits.
        const uint16_t half = (Native || as_f16) ? hf_sat_value(x) : 0;
        if constexpr (Native) k[i] = half;
        h[i] = as_f16 ? half : bf(x);
        if constexpr (Low) l[i] = bf_lo(x, h[i]);
    }
    __builtin_memcpy(__builtin_assume_aligned(hi + g * 4, 8), h, sizeof h);
    if constexpr (Low) __builtin_memcpy(__builtin_assume_aligned(lo + g * 4, 8), l, sizeof l);
    if constexpr (Native) __builtin_memcpy(__builtin_assume_aligned(key + g * 4, 8), k, sizeof k);
}

template <bool Native, bool Low>
__global__ void __launch_bounds__(256, 4)
ple_q8_image_kernel(const uint8_t* __restrict__ raw, uint16_t* __restrict__ hi, uint16_t* __restrict__ lo,
                    uint16_t* __restrict__ key, unsigned groups) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    ple_q8_image_store<Native, Low>(raw + (g >> 3) * 34u, hi, lo, key, g);
}

template <bool Native, bool Low>
__global__ void __launch_bounds__(256, 4)
ple_q8_group_image_kernel(const uint8_t* __restrict__ map, const uint8_t* __restrict__ dict, unsigned distinct,
                          uint16_t* __restrict__ hi, uint16_t* __restrict__ lo, uint16_t* __restrict__ key) {
    namespace q = strata::kernels::ple_q8_groups;
    static_assert(q::values == 256 * 4);
    // All lanes in the CTA use the same slot; local stores are still dense and in prompt order.
    unsigned slot;
    __builtin_memcpy(&slot, __builtin_assume_aligned(map + blockIdx.x * 4, 4), 4);
    if (slot >= distinct) __builtin_trap();  // invalid internal map, never read beyond the upload
    const unsigned g = blockIdx.x * 256 + threadIdx.x;
    ple_q8_image_store<Native, Low>(dict + slot * q::bytes + (threadIdx.x >> 3) * 34u, hi, lo, key, g);
}
