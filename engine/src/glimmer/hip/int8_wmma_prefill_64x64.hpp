#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Track #8: RDNA3 (gfx1101) Wave32 64x64x128 INT8 WMMA Prefill Tile
// Geometry: 4 Wave32 warps (128 threads), STRIDE=9 uvec4 (144 B/row, 2-way vs 16-way conflict).
// Static LDS: 9,216 B (alignas(16) uint4 s_act[64][9]), 0 B scratch.

#include <cstddef>
#include <cstdint>

namespace strata::glimmer::hip::int8_wmma {

inline constexpr uint32_t kBm = 64u;
inline constexpr uint32_t kBn = 64u;
inline constexpr uint32_t kBk = 128u;
inline constexpr uint32_t kKVec4 = kBk / 16u;               // 8 uint4 chunks per K tile
inline constexpr uint32_t kMSub = kBm / 16u;                // 4 M-subtiles (rows 0..15, 16..31, 32..47, 48..63)
inline constexpr uint32_t kWaves = 4u;
inline constexpr uint32_t kThreads = kWaves * 32u;          // 128 threads
inline constexpr uint32_t kStrideUvec4 = kKVec4 + 1u;       // 9 uvec4 = 144 B/row
inline constexpr uint32_t kActBytes = kBm * kStrideUvec4 * 16u;  // 9,216 B
inline constexpr uint32_t kLdsNormal = kActBytes;                // 9,216 B
inline constexpr uint32_t kScratchBytes = 0u;

static_assert(kLdsNormal == 9216u && kLdsNormal <= 32768u);
static_assert(kScratchBytes == 0u);

struct Int8WmmaPrefillArgs {
    const int8_t* a_q8;       // [M, K] row-major signed int8
    const int8_t* b_q8;       // [N, K] row-major signed int8 (transposed B)
    const float*  a_scale;    // [M] optional per-row scale (nullptr -> 1.0f)
    const float*  b_scale;    // [N] optional per-col scale (nullptr -> 1.0f)
    float*        c_f32;      // [M, N] row-major float32 output
    int32_t       M;
    int32_t       N;
    int32_t       K;
};

#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(__gfx1153__))
using v4int = int32_t __attribute__((ext_vector_type(4)));
using v8int = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 pack_i8x16_to_uvec4(const int8_t* ptr, int32_t valid_k) {
    if (valid_k >= 16 && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    const int32_t n = (valid_k > 16) ? 16 : (valid_k > 0 ? valid_k : 0);
    #pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
        if (i < n) {
            const uint32_t byte = static_cast<uint8_t>(ptr[i]);
            w[i >> 2] |= (byte << ((i & 3) * 8));
        }
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ v4int uvec4_to_v4int(const uint4& v) {
    v4int out;
    out[0] = static_cast<int32_t>(v.x);
    out[1] = static_cast<int32_t>(v.y);
    out[2] = static_cast<int32_t>(v.z);
    out[3] = static_cast<int32_t>(v.w);
    return out;
}

template <bool EnableSwiglu = false, bool AIsSigned = true, bool BIsSigned = true>
__global__ __launch_bounds__(128, 2)
void int8_wmma_prefill_64x64x128_kernel(Int8WmmaPrefillArgs args) {
    static_assert(!EnableSwiglu, "EnableSwiglu is not implemented in int8_wmma_prefill_64x64x128_kernel");

    alignas(16) __shared__ uint4 s_act[kBm][kStrideUvec4];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t is_hi  = lane >> 4;
    const int32_t  m_base = static_cast<int32_t>(blockIdx.y * kBm);
    const int32_t  n_base = static_cast<int32_t>(blockIdx.x * kBn) + static_cast<int32_t>(wave * 16u);
    const int32_t  gn     = n_base + static_cast<int32_t>(lane16);
    const bool     b_in_bounds = (gn < args.N);

    // 4 M-subtiles x 8 int32 accumulators = 32 VGPRs/lane (covers all 64 M rows).
    v8int acc[kMSub];
    #pragma unroll
    for (uint32_t m_sub = 0u; m_sub < kMSub; ++m_sub) {
        acc[m_sub] = v8int{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const bool a_aligned = (reinterpret_cast<uintptr_t>(args.a_q8) & 15u) == 0u;
    const bool b_aligned = (reinterpret_cast<uintptr_t>(args.b_q8) & 15u) == 0u;
    const bool k_vec_aligned = ((args.K & 15) == 0);

    for (int32_t k0 = 0; k0 < args.K; k0 += static_cast<int32_t>(kBk)) {
        const bool full_k_tile = (k0 + static_cast<int32_t>(kBk) <= args.K);

        // Cooperative load of 64x128 int8 A tile into 16B-aligned padded LDS.
        #pragma unroll
        for (uint32_t idx = tid; idx < kBm * kKVec4; idx += kThreads) {
            const uint32_t r = idx / kKVec4;
            const uint32_t c = idx % kKVec4;
            const int32_t gm = m_base + static_cast<int32_t>(r);
            const int32_t gk = k0 + static_cast<int32_t>(c * 16u);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gm < args.M && gk < args.K) {
                const int8_t* src = args.a_q8 + static_cast<size_t>(gm) * static_cast<size_t>(args.K) + gk;
                if (full_k_tile && a_aligned && k_vec_aligned) {
                    v = *reinterpret_cast<const uint4*>(src);
                } else {
                    v = pack_i8x16_to_uvec4(src, args.K - gk);
                }
            }
            s_act[r][c] = v;
        }
        __syncthreads();

        // 8 K-steps x 4 M-subtiles per wave; reuse b_frag across all 4 M-subtiles.
        const bool fast_b = full_k_tile && b_aligned && k_vec_aligned && b_in_bounds;
        #pragma unroll
        for (uint32_t ks = 0u; ks < kKVec4; ++ks) {
            const int32_t gk = k0 + static_cast<int32_t>(ks * 16u);
            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (fast_b) {
                bv = *reinterpret_cast<const uint4*>(
                    args.b_q8 + static_cast<size_t>(gn) * static_cast<size_t>(args.K) + gk);
            } else if (b_in_bounds) {
                bv = pack_i8x16_to_uvec4(
                    args.b_q8 + static_cast<size_t>(gn) * static_cast<size_t>(args.K) + gk,
                    args.K - gk);
            }
            const v4int b_frag = uvec4_to_v4int(bv);

            #pragma unroll
            for (uint32_t m_sub = 0u; m_sub < kMSub; ++m_sub) {
                const v4int a_frag = uvec4_to_v4int(s_act[m_sub * 16u + lane16][ks]);
                // AMD RDNA3 contract: a_neg=true -> signed int8_t, b_neg=true -> signed int8_t, clamp=false -> int32.
                acc[m_sub] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    AIsSigned, a_frag, BIsSigned, b_frag, acc[m_sub], false);
            }
        }
        __syncthreads();
    }

    if (b_in_bounds) {
        const float bs = (args.b_scale != nullptr) ? args.b_scale[gn] : 1.0f;
        #pragma unroll
        for (uint32_t m_sub = 0u; m_sub < kMSub; ++m_sub) {
            #pragma unroll
            for (int32_t vg = 0; vg < 8; ++vg) {
                const int32_t gm = m_base + static_cast<int32_t>(m_sub * 16u) + vg * 2 + static_cast<int32_t>(is_hi);
                if (gm < args.M) {
                    const float as = (args.a_scale != nullptr) ? args.a_scale[gm] : 1.0f;
                    args.c_f32[static_cast<size_t>(gm) * static_cast<size_t>(args.N) + static_cast<size_t>(gn)] =
                        static_cast<float>(acc[m_sub][vg]) * (as * bs);
                }
            }
        }
    }
}
#endif

// Exact host reference for hardware-free verification.
inline void int8_wmma_prefill_host_ref(const Int8WmmaPrefillArgs& args) noexcept {
    if (!args.a_q8 || !args.b_q8 || !args.c_f32) return;
    for (int32_t m = 0; m < args.M; ++m) {
        const float as = args.a_scale ? args.a_scale[m] : 1.0f;
        for (int32_t n = 0; n < args.N; ++n) {
            const float bs = args.b_scale ? args.b_scale[n] : 1.0f;
            int32_t sum = 0;
            for (int32_t k = 0; k < args.K; ++k) {
                sum += static_cast<int32_t>(args.a_q8[static_cast<size_t>(m) * args.K + k]) *
                       static_cast<int32_t>(args.b_q8[static_cast<size_t>(n) * args.K + k]);
            }
            args.c_f32[static_cast<size_t>(m) * args.N + n] = static_cast<float>(sum) * (as * bs);
        }
    }
}

} // namespace strata::glimmer::hip::int8_wmma
