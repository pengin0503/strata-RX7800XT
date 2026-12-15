// Included in kernels.cu after the existing act16 / hf_sat / bf_lo / pf_nt_load conversion helpers.
// Eight adjacent lanes cover one 34-byte block (4 weights/lane -> uint2 8-byte store), or four adjacent
// lanes in the fused vec8 roofline epilogue (8 weights/lane -> uint4 16-byte store per plane).
// The raw codes start at offset 2, with alternating half-word alignment; never cast to uint32_t*.
#pragma once

template <bool Native, bool Low, bool NtStream = false>
__global__ void __launch_bounds__(256, 4)
ple_q8_image_kernel(const uint8_t* __restrict__ raw, uint16_t* __restrict__ hi, uint16_t* __restrict__ lo,
                    uint16_t* __restrict__ key, unsigned groups) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const uint8_t* block = raw + (size_t) (g >> 3) * 34u;
    const bool as_f16 = g_act_f16 != 0;
    const bool diagnostics = (Native || as_f16) && g_f16_range_on;
    uint16_t scale_bits;
    uint32_t codes;
    if constexpr (NtStream) {
        // Host guarantees 2-byte aligned raw for NtStream; 34-byte block stride keeps all uint16_t loads aligned.
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(block);
        scale_bits = pf_nt_load_u16<true>(b16);
        const unsigned off16 = 1u + (g & 7u) * 2u;
        const uint16_t c0 = pf_nt_load_u16<true>(b16 + off16);
        const uint16_t c1 = pf_nt_load_u16<true>(b16 + off16 + 1u);
        codes = (uint32_t) c0 | ((uint32_t) c1 << 16);
    } else {
        scale_bits = uint16_t(block[0] | (block[1] << 8));
        __builtin_memcpy(&codes, block + 2 + (g & 7u) * 4u, sizeof codes);
    }
    const float scale = strata::kernels::f32_from_f16(scale_bits);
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
    const uint2 h_vec = make_uint2((uint32_t) h[0] | ((uint32_t) h[1] << 16),
                                   (uint32_t) h[2] | ((uint32_t) h[3] << 16));
    *reinterpret_cast<uint2*>(__builtin_assume_aligned(hi + (size_t) g * 4u, 8)) = h_vec;
    if constexpr (Low) {
        const uint2 l_vec = make_uint2((uint32_t) l[0] | ((uint32_t) l[1] << 16),
                                       (uint32_t) l[2] | ((uint32_t) l[3] << 16));
        *reinterpret_cast<uint2*>(__builtin_assume_aligned(lo + (size_t) g * 4u, 8)) = l_vec;
    }
    if constexpr (Native) {
        const uint2 k_vec = make_uint2((uint32_t) k[0] | ((uint32_t) k[1] << 16),
                                       (uint32_t) k[2] | ((uint32_t) k[3] << 16));
        *reinterpret_cast<uint2*>(__builtin_assume_aligned(key + (size_t) g * 4u, 8)) = k_vec;
    }
}

// Fused gfx1101 Wave32 PLE Q8_0 roofline epilogue: 4 adjacent lanes cover one 34-byte Q8_0 block,
// streaming 8 int8 codes via __builtin_nontemporal_load (bypassing 64 MiB MALL) and emitting a single
// coalesced 16-byte uint4 store per output plane (bit-exact Delta-KLD = 0.0 vs ple_q8_image_kernel).
template <bool Native, bool Low, bool NtStream = true>
__global__ void __launch_bounds__(256, 4)
ple_q8_image_vec8_kernel(const uint8_t* __restrict__ raw, uint16_t* __restrict__ hi, uint16_t* __restrict__ lo,
                         uint16_t* __restrict__ key, unsigned groups8) {
    const unsigned g8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (g8 >= groups8) return;
    const uint8_t* block = raw + (size_t) (g8 >> 2) * 34u;
    const bool as_f16 = g_act_f16 != 0;
    const bool diagnostics = (Native || as_f16) && g_f16_range_on;
    const uint16_t* b16 = reinterpret_cast<const uint16_t*>(block);
    const uint16_t scale_bits = pf_nt_load_u16<NtStream>(b16);
    const unsigned off16 = 1u + (g8 & 3u) * 4u;
    const uint32_t c_lo = (uint32_t) pf_nt_load_u16<NtStream>(b16 + off16 + 0u) |
                          ((uint32_t) pf_nt_load_u16<NtStream>(b16 + off16 + 1u) << 16);
    const uint32_t c_hi = (uint32_t) pf_nt_load_u16<NtStream>(b16 + off16 + 2u) |
                          ((uint32_t) pf_nt_load_u16<NtStream>(b16 + off16 + 3u) << 16);
    const float scale = strata::kernels::f32_from_f16(scale_bits);
    if (diagnostics) {
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const float x0 = float(int8_t(c_lo >> (i * 8))) * scale;
            if constexpr (Native) f16_range_note(x0);
            if (as_f16) f16_range_note(x0);
        }
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const float x1 = float(int8_t(c_hi >> (i * 8))) * scale;
            if constexpr (Native) f16_range_note(x1);
            if (as_f16) f16_range_note(x1);
        }
    }
    uint16_t h[8], l[8], k[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x0 = float(int8_t(c_lo >> (i * 8))) * scale;
        const uint16_t half0 = (Native || as_f16) ? hf_sat_value(x0) : 0;
        if constexpr (Native) k[i] = half0;
        h[i] = as_f16 ? half0 : bf(x0);
        if constexpr (Low) l[i] = bf_lo(x0, h[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x1 = float(int8_t(c_hi >> (i * 8))) * scale;
        const uint16_t half1 = (Native || as_f16) ? hf_sat_value(x1) : 0;
        if constexpr (Native) k[4 + i] = half1;
        h[4 + i] = as_f16 ? half1 : bf(x1);
        if constexpr (Low) l[4 + i] = bf_lo(x1, h[4 + i]);
    }
    const uint4 h_vec = make_uint4((uint32_t) h[0] | ((uint32_t) h[1] << 16),
                                   (uint32_t) h[2] | ((uint32_t) h[3] << 16),
                                   (uint32_t) h[4] | ((uint32_t) h[5] << 16),
                                   (uint32_t) h[6] | ((uint32_t) h[7] << 16));
    *reinterpret_cast<uint4*>(__builtin_assume_aligned(hi + (size_t) g8 * 8u, 16)) = h_vec;
    if constexpr (Low) {
        const uint4 l_vec = make_uint4((uint32_t) l[0] | ((uint32_t) l[1] << 16),
                                       (uint32_t) l[2] | ((uint32_t) l[3] << 16),
                                       (uint32_t) l[4] | ((uint32_t) l[5] << 16),
                                       (uint32_t) l[6] | ((uint32_t) l[7] << 16));
        *reinterpret_cast<uint4*>(__builtin_assume_aligned(lo + (size_t) g8 * 8u, 16)) = l_vec;
    }
    if constexpr (Native) {
        const uint4 k_vec = make_uint4((uint32_t) k[0] | ((uint32_t) k[1] << 16),
                                       (uint32_t) k[2] | ((uint32_t) k[3] << 16),
                                       (uint32_t) k[4] | ((uint32_t) k[5] << 16),
                                       (uint32_t) k[6] | ((uint32_t) k[7] << 16));
        *reinterpret_cast<uint4*>(__builtin_assume_aligned(key + (size_t) g8 * 8u, 16)) = k_vec;
    }
}
