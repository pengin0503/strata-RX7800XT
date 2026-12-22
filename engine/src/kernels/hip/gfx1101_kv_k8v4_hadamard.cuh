// @strata-tier: S
// @strata-lane: L3
// engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh
// Lane 3 (Tier S): Universal model-agnostic K8V4 Hadamard KV & Split-KV Flash-Decoding for RX 7800 XT (gfx1101, Wave32, 60 CUs).
// All entry points are opt-in (default OFF via STRATA_KV_ROT / STRATA_KV_K8V4_HIP / STRATA_KV_SPLIT_HIP).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_K8V4_HIP 1

#include <cfloat>
#include <cmath>
#include "../../common/device_math.cuh"
#include <cstdint>
#include <type_traits>

namespace strata::kernels::hip_k8v4 {

using StreamT = hipStream_t;
using ErrorT  = hipError_t;
inline constexpr unsigned long long kWave32Mask = 0xffffffffull;

// Exclusive RDNA3/RDNA4 (gfx1101 Wave32, ROCm 10.2) DPP fast path on device compile;
// non-DPP HIP targets fall back cleanly to __shfl_*_sync.
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_GFX11_DPP 1
#else
#define STRATA_GFX11_DPP 0
#endif

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_GFX11_ISA_ASM 1
#else
#define STRATA_GFX11_ISA_ASM 0
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gfx1101_kv_k8v4_hadamard.cuh requires Wave32");
#endif

// Quantization constants (matching Strata kv_q8 / kv_q4 FP16 safety invariants)
inline constexpr int   kK8Group               = 64;    // 1 FP16 scale per 64 K elements
inline constexpr int   kV4Group               = 32;    // 1 FP16 scale per 32 V elements (144 B/head @ HD=256)
inline constexpr int   kWaveSize              = 32;
inline constexpr int   kRx7800XtCUs           = 60;
inline constexpr int   kMaxKvSplits           = 128;   // caps split scratch < 2 MiB even at 512K
inline constexpr float kFp16MinSubnormal      = 5.960464477539063e-8f; // 2^-24
inline constexpr float kQ8ScaleMaxFinite      = 515.5f;                // 127 * 515.5 <= 65504
inline constexpr float kQ4ScaleMaxFinite      = 8188.0f;               // 8 * 8188 == 65504

// SoA 16-byte-aligned K8V4 pool descriptor (same byte footprint as block_q4_0, zero 18-byte misalignment).
// Row indexing:
//   Paged:      row = (page_table[pos / page_size] * n_kv_heads + kv_head) * page_size + (pos % page_size)
//   Contiguous: row = pos * n_kv_heads + kv_head  (when page_table == nullptr)
struct K8V4Pools {
    int8_t*        k_q        = nullptr; // [rows, HEAD_DIM]           INT8
    uint16_t*      k_scale    = nullptr; // [rows, HEAD_DIM / 64]      FP16 bits
    uint8_t*       v_q4       = nullptr; // [rows, HEAD_DIM / 2]       packed nibbles (lo = elem j, hi = elem j+16 in 32-blk)
    uint16_t*      v_scale    = nullptr; // [rows, HEAD_DIM / 32]      FP16 bits
    const int32_t* page_table = nullptr; // optional; nullptr => contiguous [pos][kv_head]
    int            page_size  = 4;
};

struct SplitKvConfig {
    int   n_head      = 16;
    int   n_kv_heads  = 2;
    int   head_dim    = 256;
    int   seq_len     = 0;      // dense seq_len, OR sparse selection width when sel_ids != nullptr
    float attn_scale  = 0.0625f;
    bool  rotate_k    = false;  // STRATA_KV_ROT=1 (rotates Q and K)
    bool  rotate_v    = true;   // k8v4 always rotates V (rotates V on pack, O on reduce)
};

// -----------------------------------------------------------------------------
// Low-level gfx1101 RDNA3 MALL-Bypass Streaming Loads & Wave32 DPP / FWHT Helpers
// -----------------------------------------------------------------------------
using kv_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

// RDNA3 (gfx1101) MALL-bypass streaming loads (dlc=1, glc=0, slc=0) for long-context
// K8V4 KV pages so sequential KV page scans do not evict hot weights/GDN state from 64 MiB MALL.
__device__ __forceinline__ uint2 kv_stream_load_b64_dlc(const void* ptr) {
#if STRATA_GFX11_ISA_ASM
    uint64_t out = 0;
    asm volatile(
        "global_load_b64 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return make_uint2(static_cast<uint32_t>(out & 0xFFFFFFFFull),
                      static_cast<uint32_t>(out >> 32));
#else
    uint2 out;
    __builtin_memcpy(&out, ptr, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ uint4 kv_stream_load_b128_dlc(const void* ptr) {
#if STRATA_GFX11_ISA_ASM
    kv_u32x4_t out;
    asm volatile(
        "global_load_b128 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return make_uint4(out.x, out.y, out.z, out.w);
#else
    uint4 out;
    __builtin_memcpy(&out, ptr, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ int8_t kv_stream_load_i8_dlc(const int8_t* ptr) {
#if STRATA_GFX11_ISA_ASM
    int32_t out = 0;
    asm volatile(
        "global_load_i8 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return static_cast<int8_t>(out);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint8_t kv_stream_load_u8_dlc(const uint8_t* ptr) {
#if STRATA_GFX11_ISA_ASM
    uint32_t out = 0;
    asm volatile(
        "global_load_u8 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return static_cast<uint8_t>(out);
#else
    return __ldg(ptr);
#endif
}
__device__ __forceinline__ float sanitize_finite(float x) {
    return isfinite(x) ? x : 0.0f;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// Wave s11p68: delegate to clamped strata::src_common::safe_exp_f32 (fixes finite diff > 88.72 overflow).
__device__ __forceinline__ float safe_expf(float diff) {
    return ::strata::src_common::safe_exp_f32(diff, -80.0f, 80.0f);
}

__device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

template <int MASK>
__device__ __forceinline__ float wave32_xor(float v) {
#if STRATA_GFX11_DPP
    const int x = __float_as_int(v);
    if constexpr (MASK == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    } else {
        static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8, "invalid DPP row_xmask");
        return __int_as_float(__builtin_amdgcn_update_dpp(x, x, 0x160 | MASK, 0xF, 0xF, false));
    }
#else
    return __shfl_xor_sync(kWave32Mask, v, MASK, 32);
#endif
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += wave32_xor<16>(v);
    v += wave32_xor<8>(v);
    v += wave32_xor<4>(v);
    v += wave32_xor<2>(v);
    v += wave32_xor<1>(v);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, wave32_xor<16>(v));
    v = fmaxf(v, wave32_xor<8>(v));
    v = fmaxf(v, wave32_xor<4>(v));
    v = fmaxf(v, wave32_xor<2>(v));
    v = fmaxf(v, wave32_xor<1>(v));
    return v;
}

__device__ __forceinline__ uint32_t wave32_shfl_down16_u32(uint32_t v) {
#if STRATA_GFX11_DPP
    const int x = (int) v;
    return (uint32_t) __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_down_sync(kWave32Mask, v, 16, 32);
#endif
}

// -----------------------------------------------------------------------------
// Zero-LDS Wave32 Walsh-Hadamard Butterfly Helpers (H_16 / H_32) on __GFX11__
// Uses __builtin_amdgcn_update_dpp (row_xmask 1,2,4,8, bound_ctrl=true) + permlanex16.
// -----------------------------------------------------------------------------
template <int MASK>
__device__ __forceinline__ float fwht_dpp_butterfly_stage(float a, int lane) {
    const bool hi = (lane & MASK) != 0;
#if STRATA_GFX11_DPP
    const int ai = __float_as_int(a);
    float b;
    if constexpr (MASK == 16) {
        b = __int_as_float(__builtin_amdgcn_permlanex16(0, ai, 0x76543210u, 0xfedcba98u, false, true));
    } else {
        static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8, "invalid FWHT DPP row_xmask");
        b = __int_as_float(__builtin_amdgcn_update_dpp(0, ai, 0x160 | MASK, 0xF, 0xF, true));
    }
#else
    const float b = __shfl_xor_sync(kWave32Mask, a, MASK, 32);
#endif
    return hi ? (b - a) : (a + b);
}

// -----------------------------------------------------------------------------
// Fast In-Register Wave32 Orthonormal Walsh-Hadamard Transform (Self-Inverse)
// Supports HEAD_DIM = 64 (E=2), 128 (E=4), 256 (E=8). Zero LDS, zero barriers.
// Lane `lane` holds elements { j * 32 + lane | j in [0, E) }.
// -----------------------------------------------------------------------------
template <int HEAD_DIM>
__device__ __forceinline__ void fwht_wave32_inplace(float (&reg)[HEAD_DIM / 32], int lane) {
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256,
                  "fwht_wave32_inplace supports HEAD_DIM 64, 128, or 256");
    constexpr int E = HEAD_DIM / 32;
    constexpr float kInvSqrtN = (HEAD_DIM == 64) ? 0.125f
                              : (HEAD_DIM == 128) ? 0.08838834764831845f
                                                  : 0.0625f;

#pragma unroll
    for (int j = 0; j < E; ++j) reg[j] = sanitize_finite(reg[j]) * kInvSqrtN;

    // Low 5 butterfly stages across Wave32 lanes (zero-LDS DPP row_xmask 1,2,4,8 + permlanex16)
#pragma unroll
    for (int j = 0; j < E; ++j) {
        float v = reg[j];
        v = fwht_dpp_butterfly_stage<1>(v, lane);
        v = fwht_dpp_butterfly_stage<2>(v, lane);
        v = fwht_dpp_butterfly_stage<4>(v, lane);
        v = fwht_dpp_butterfly_stage<8>(v, lane);
        v = fwht_dpp_butterfly_stage<16>(v, lane);
        reg[j] = v;
    }

    // High log2(E) butterfly stages purely in registers (zero cross-lane traffic)
#pragma unroll
    for (int step = 1; step < E; step <<= 1) {
#pragma unroll
        for (int j = 0; j < E; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

__device__ __forceinline__ int64_t kv_pool_row(const K8V4Pools& p, int64_t pos, int kvh, int n_kv_heads) {
    if (p.page_table == nullptr) {
        return pos * (int64_t) n_kv_heads + kvh;
    }
    if (p.page_size <= 0) return -1;
    const int64_t pg_idx = (p.page_size == 4) ? (pos >> 2) : (pos / p.page_size);
    const int64_t pg_off = (p.page_size == 4) ? (pos & 3)  : (pos % p.page_size);
    const int64_t page = (int64_t) __ldg(p.page_table + pg_idx);
    if (page < 0) return -1;
    return (page * n_kv_heads + kvh) * p.page_size + pg_off;
}

// -----------------------------------------------------------------------------
// Fused K=INT8 (group 64) + V=INT4 (group 32) Pack Kernel with Optional Hadamard
// Grid: (n_kv_heads, n_tokens, 2)  [z=0 => K, z=1 => V], Block: 32 (1 Wave32)
// Eliminates sc.v_rot, eliminates double-plane K write bug, zero LDS.
// -----------------------------------------------------------------------------
template <int HEAD_DIM, bool ROTATE_K, bool ROTATE_V>
__global__ void __launch_bounds__(32, 8)
kv_pack_k8v4_kernel(K8V4Pools pools,
                    const float* __restrict__ k_in,      // [n_tokens, n_kv_heads, HEAD_DIM]
                    const float* __restrict__ v_in,      // [n_tokens, n_kv_heads, HEAD_DIM]
                    const int32_t* __restrict__ pos_arr, // optional device positions [n_tokens]; if null uses pos0 + t
                    int64_t pos0,
                    int n_tokens,
                    int n_kv_heads) {
    constexpr int E = HEAD_DIM / 32;
    const int kvh   = (int) blockIdx.x;
    const int tok   = (int) blockIdx.y;
    const bool is_v = (blockIdx.z == 1);
    const int lane  = (int) threadIdx.x;

    if (tok >= n_tokens || kvh >= n_kv_heads) return;
    const int64_t pos = (pos_arr != nullptr) ? (int64_t) __ldg(pos_arr + tok) : (pos0 + tok);
    if (pos < 0) return;
    const int64_t row = kv_pool_row(pools, pos, kvh, n_kv_heads);
    if (row < 0) return;

    const float* src = (is_v ? v_in : k_in) + ((int64_t) tok * n_kv_heads + kvh) * HEAD_DIM;

    float reg[E];
#pragma unroll
    for (int j = 0; j < E; ++j) {
        reg[j] = sanitize_finite(__ldg(src + j * 32 + lane));
    }

    if (!is_v) {
        if constexpr (ROTATE_K) fwht_wave32_inplace<HEAD_DIM>(reg, lane);
        // Group size 64 = two consecutive 32-lane slices (reg[2*g], reg[2*g+1])
        constexpr int kGroups = HEAD_DIM / kK8Group;
        int8_t*   dst_q = pools.k_q     + row * HEAD_DIM;
        uint16_t* dst_s = pools.k_scale + row * kGroups;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const float x0 = reg[2 * g];
            const float x1 = reg[2 * g + 1];
            const float amax = wave32_max(fmaxf(fabsf(x0), fabsf(x1)));
            float sc = amax * (1.0f / 127.0f);
            if (!isfinite(sc) || sc < kFp16MinSubnormal) sc = 0.0f;
            else if (sc > kQ8ScaleMaxFinite) sc = kQ8ScaleMaxFinite;
            const uint16_t sbits = f32_to_f16_bits(sc);
            const float sf = f16_bits_to_f32(sbits); // quantize against stored FP16 scale
            const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

            const int q0 = clamp_i32(__float2int_rn(x0 * inv_s), -127, 127);
            const int q1 = clamp_i32(__float2int_rn(x1 * inv_s), -127, 127);

            dst_q[(2 * g) * 32 + lane]     = (int8_t) q0;
            dst_q[(2 * g + 1) * 32 + lane] = (int8_t) q1;
            if (lane == 0) dst_s[g] = sbits;
        }
    } else {
        if constexpr (ROTATE_V) fwht_wave32_inplace<HEAD_DIM>(reg, lane);
        // Group size 32 = one Wave32 slice per reg[b]; pack lane t (lo) and lane t+16 (hi)
        constexpr int kBlocks = HEAD_DIM / kV4Group;
        uint8_t*  dst_q = pools.v_q4    + row * (HEAD_DIM / 2);
        uint16_t* dst_s = pools.v_scale + row * kBlocks;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const float xf = reg[b];
            float amax = fabsf(xf), mval = xf;
            auto reduce_tie = [&](auto mask_tag) {
                constexpr int M = decltype(mask_tag)::value;
                const float a = wave32_xor<M>(amax);
                const float v = wave32_xor<M>(mval);
                if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
            };
            reduce_tie(std::integral_constant<int, 16>{});
            reduce_tie(std::integral_constant<int, 8>{});
            reduce_tie(std::integral_constant<int, 4>{});
            reduce_tie(std::integral_constant<int, 2>{});
            reduce_tie(std::integral_constant<int, 1>{});

            float d = mval * (-0.125f);
            if (!isfinite(d) || fabsf(d) < kFp16MinSubnormal) d = 0.0f;
            else if (fabsf(d) > kQ4ScaleMaxFinite) d = (d > 0.0f) ? kQ4ScaleMaxFinite : -kQ4ScaleMaxFinite;

            const uint16_t dbits = f32_to_f16_bits(d);
            const float df = f16_bits_to_f32(dbits);
            const float inv_d = (df != 0.0f) ? (1.0f / df) : 0.0f;
            const uint32_t qc = (uint32_t) clamp_i32(__float2int_rz(xf * inv_d + 8.5f), 0, 15);
            const uint32_t qhi = wave32_shfl_down16_u32(qc);
            if (lane < 16) {
                dst_q[b * 16 + lane] = (uint8_t) (qc | (qhi << 4));
            }
            if (lane == 0) dst_s[b] = dbits;
        }
    }
}

// -----------------------------------------------------------------------------
// Unpack Helpers (Coalesced Wave32 K8 / V4 loads)
// -----------------------------------------------------------------------------
template <int HEAD_DIM>
__device__ __forceinline__ void unpack_k8_wave32(const K8V4Pools& p, int64_t row, int lane,
                                                 float (&k_reg)[HEAD_DIM / 32]) {
    constexpr int kGroups = HEAD_DIM / kK8Group;
    const int8_t*   kq = p.k_q     + row * HEAD_DIM;
    const uint16_t* ks = p.k_scale + row * kGroups;
    uint16_t sbits[kGroups];
    if constexpr (kGroups == 4) {
        if ((reinterpret_cast<uintptr_t>(ks) & 7u) == 0u) {
            const uint2 s64 = kv_stream_load_b64_dlc(ks);
            sbits[0] = static_cast<uint16_t>(s64.x & 0xFFFFu);
            sbits[1] = static_cast<uint16_t>(s64.x >> 16);
            sbits[2] = static_cast<uint16_t>(s64.y & 0xFFFFu);
            sbits[3] = static_cast<uint16_t>(s64.y >> 16);
        } else {
#pragma unroll
            for (int g = 0; g < kGroups; ++g) sbits[g] = __ldg(ks + g);
        }
    } else {
#pragma unroll
        for (int g = 0; g < kGroups; ++g) sbits[g] = __ldg(ks + g);
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const float sc_raw = f16_bits_to_f32(sbits[g]);
        const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
        k_reg[2 * g]     = (float) kv_stream_load_i8_dlc(kq + (2 * g) * 32 + lane) * sc;
        k_reg[2 * g + 1] = (float) kv_stream_load_i8_dlc(kq + (2 * g + 1) * 32 + lane) * sc;
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ void unpack_v4_wave32(const K8V4Pools& p, int64_t row, int lane,
                                                 float (&v_reg)[HEAD_DIM / 32]) {
    constexpr int kBlocks = HEAD_DIM / kV4Group;
    const uint8_t*  vq = p.v_q4    + row * (HEAD_DIM / 2);
    const uint16_t* vs = p.v_scale + row * kBlocks;
    uint16_t sbits[kBlocks];
    if constexpr (kBlocks == 8) {
        if ((reinterpret_cast<uintptr_t>(vs) & 15u) == 0u) {
            const uint4 s128 = kv_stream_load_b128_dlc(vs);
            sbits[0] = static_cast<uint16_t>(s128.x & 0xFFFFu);
            sbits[1] = static_cast<uint16_t>(s128.x >> 16);
            sbits[2] = static_cast<uint16_t>(s128.y & 0xFFFFu);
            sbits[3] = static_cast<uint16_t>(s128.y >> 16);
            sbits[4] = static_cast<uint16_t>(s128.z & 0xFFFFu);
            sbits[5] = static_cast<uint16_t>(s128.z >> 16);
            sbits[6] = static_cast<uint16_t>(s128.w & 0xFFFFu);
            sbits[7] = static_cast<uint16_t>(s128.w >> 16);
        } else {
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sbits[b] = __ldg(vs + b);
        }
    } else if constexpr (kBlocks == 4) {
        if ((reinterpret_cast<uintptr_t>(vs) & 7u) == 0u) {
            const uint2 s64 = kv_stream_load_b64_dlc(vs);
            sbits[0] = static_cast<uint16_t>(s64.x & 0xFFFFu);
            sbits[1] = static_cast<uint16_t>(s64.x >> 16);
            sbits[2] = static_cast<uint16_t>(s64.y & 0xFFFFu);
            sbits[3] = static_cast<uint16_t>(s64.y >> 16);
        } else {
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sbits[b] = __ldg(vs + b);
        }
    } else {
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) sbits[b] = __ldg(vs + b);
    }
    const int byte_idx = lane & 15;
    const bool hi_nib  = (lane >= 16);
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const float d_raw = f16_bits_to_f32(sbits[b]);
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint8_t packed = kv_stream_load_u8_dlc(vq + b * 16 + byte_idx);
        const int q = hi_nib ? ((int)(packed >> 4) - 8) : ((int)(packed & 0x0Fu) - 8);
        v_reg[b] = (float) q * d;
    }
}

// -----------------------------------------------------------------------------
// Dynamic 60-CU Split-KV Heuristic for RX 7800 XT
// Targets >= 120 workgroups (2-4 WGs/CU across 60 CUs) while keeping split scratch < 2 MiB.
// -----------------------------------------------------------------------------
inline int compute_gfx1101_splits(int seq_len, int n_head) {
    if (seq_len <= 128 || n_head <= 0) return 1;
    // Stage 1 grid is (num_splits, n_head, 1) -> total WGs = num_splits * n_head.
    const int min_tokens_per_split = 64;
    const int max_by_len = (seq_len + min_tokens_per_split - 1) / min_tokens_per_split;
    const int target_wgs = kRx7800XtCUs * 4; // 240 WGs (4 WGs/CU on gfx1101)
    int splits = (target_wgs + n_head - 1) / n_head;
    if (splits < 1) splits = 1;
    if (splits > max_by_len) splits = max_by_len;
    if (splits > kMaxKvSplits) splits = kMaxKvSplits;
    return splits;
}

inline size_t split_kv_scratch_floats(int num_splits, int n_head, int head_dim) {
    // [part_o: num_splits * n_head * head_dim] + [part_m: num_splits * n_head] + [part_l: num_splits * n_head]
    return (size_t) num_splits * (size_t) n_head * (size_t) (head_dim + 2);
}

// -----------------------------------------------------------------------------
// Stage 1: Split-KV Flash-Decoding (Online Softmax per Split, 1 Wave32 per WG)
// Grid: (num_splits, n_head, 1), Block: 32.
// Works for both dense long-context (sel_ids == nullptr) and QSA sparse (sel_ids != nullptr).
// -----------------------------------------------------------------------------
template <int HEAD_DIM, bool ROTATE_K>
__global__ void __launch_bounds__(32, 8)
split_kv_k8v4_stage1_kernel(const float* __restrict__ q_in,       // [n_head, HEAD_DIM]
                            K8V4Pools pools,
                            const int32_t* __restrict__ sel_ids,  // nullptr => dense [0, seq_len)
                            int seq_len,
                            int n_head,
                            int n_kv_heads,
                            int num_splits,
                            float attn_scale,
                            float* __restrict__ part_o,           // [num_splits, n_head, HEAD_DIM]
                            float* __restrict__ part_m,           // [num_splits, n_head]
                            float* __restrict__ part_l) {         // [num_splits, n_head]
    constexpr int E = HEAD_DIM / 32;
    const int split = (int) blockIdx.x;
    const int qh    = (int) blockIdx.y;
    const int lane  = (int) threadIdx.x;
    if (split >= num_splits || qh >= n_head || n_kv_heads <= 0) return;

    const int gqa_group = n_head / n_kv_heads;
    if (gqa_group <= 0) return;
    const int kvh       = qh / gqa_group;
    if (seq_len <= 0 || num_splits <= 0) return;
    const int chunk     = (seq_len - 1) / num_splits + 1;
    const int t_start   = split * chunk;
    const int t_end     = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;

    const size_t ml_idx = (size_t) split * n_head + qh;
    if (t_start >= t_end) {
        if (lane == 0) {
            part_m[ml_idx] = -INFINITY;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    // Load Q into registers and optionally apply Wave32 FWHT on the fly (zero extra kernel)
    float q_reg[E];
    const float* q_row = q_in + (size_t) qh * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < E; ++j) q_reg[j] = sanitize_finite(__ldg(q_row + j * 32 + lane));
    if constexpr (ROTATE_K) fwht_wave32_inplace<HEAD_DIM>(q_reg, lane);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o_acc[E];
#pragma unroll
    for (int j = 0; j < E; ++j) o_acc[j] = 0.0f;

    for (int idx = t_start; idx < t_end; ++idx) {
        const int64_t pos = (sel_ids != nullptr) ? (int64_t) __ldg(sel_ids + idx) : (int64_t) idx;
        if (pos < 0) continue;
        const int64_t row = kv_pool_row(pools, pos, kvh, n_kv_heads);
        if (row < 0) continue;

        float k_reg[E];
        unpack_k8_wave32<HEAD_DIM>(pools, row, lane, k_reg);

        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < E; ++j) dot = fmaf(q_reg[j], k_reg[j], dot);
        const float score = wave32_sum(dot) * attn_scale;
        if (!isfinite(score)) continue;

        const float m_new = fmaxf(m_run, score);
        const float alpha = (!isfinite(m_run)) ? 0.0f : safe_expf(m_run - m_new);
        const float p_wt  = safe_expf(score - m_new);
        // Wave32-uniform fast skip: when p_wt underflows to 0 and m_new == m_run (alpha == 1),
        // o_acc and l_run are bit-identical, saving V4 global/Infinity Cache reads.
        if (p_wt == 0.0f && alpha == 1.0f) continue;

        float v_reg[E];
        unpack_v4_wave32<HEAD_DIM>(pools, row, lane, v_reg);

#pragma unroll
        for (int j = 0; j < E; ++j) o_acc[j] = fmaf(p_wt, v_reg[j], o_acc[j] * alpha);
        l_run = l_run * alpha + p_wt;
        m_run = m_new;
    }

    float* o_dst = part_o + ml_idx * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < E; ++j) o_dst[j * 32 + lane] = o_acc[j];
    if (lane == 0) {
        part_m[ml_idx] = m_run;
        part_l[ml_idx] = l_run;
    }
}

// -----------------------------------------------------------------------------
// Stage 2: Split-KV Online-Softmax Reduction + Fused Inverse Wave32 FWHT
// Grid: (n_head, 1, 1), Block: 32 (1 Wave32 per query head). Zero LDS.
// -----------------------------------------------------------------------------
template <int HEAD_DIM, bool ROTATE_V>
__global__ void __launch_bounds__(32, 8)
split_kv_k8v4_reduce_kernel(const float* __restrict__ part_o, // [num_splits, n_head, HEAD_DIM]
                            const float* __restrict__ part_m, // [num_splits, n_head]
                            const float* __restrict__ part_l, // [num_splits, n_head]
                            int num_splits,
                            int n_head,
                            float* __restrict__ out) {        // [n_head, HEAD_DIM]
    constexpr int E = HEAD_DIM / 32;
    const int qh   = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (qh >= n_head) return;

    // Pass 1: Wave32-parallel global max across splits via in-register DPP reduction
    float m_local = -INFINITY;
    for (int s = lane; s < num_splits; s += kWaveSize) {
        const float ms = __ldg(part_m + (size_t) s * n_head + qh);
        if (isfinite(ms)) m_local = fmaxf(m_local, ms);
    }
    const float m_global = wave32_max(m_local);

    // Pass 2: rescale and accumulate
    float l_global = 0.0f;
    float acc[E];
#pragma unroll
    for (int j = 0; j < E; ++j) acc[j] = 0.0f;

    for (int s = 0; s < num_splits; ++s) {
        const size_t ml_idx = (size_t) s * n_head + qh;
        const float ms = __ldg(part_m + ml_idx);
        const float ls = __ldg(part_l + ml_idx);
        if (ls <= 0.0f || !isfinite(ms)) continue;
        const float w = safe_expf(ms - m_global);
        l_global += ls * w;
        const float* os = part_o + ml_idx * HEAD_DIM;
#pragma unroll
        for (int j = 0; j < E; ++j) {
            acc[j] = fmaf(w, __ldg(os + j * 32 + lane), acc[j]);
        }
    }

    const float inv_l = (l_global > 0.0f && isfinite(l_global)) ? (1.0f / l_global) : 0.0f;
#pragma unroll
    for (int j = 0; j < E; ++j) acc[j] *= inv_l;

    // Fused inverse Hadamard transform on V-space output (H^T = H, self-inverse)
    if constexpr (ROTATE_V) fwht_wave32_inplace<HEAD_DIM>(acc, lane);

    float* dst = out + (size_t) qh * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < E; ++j) dst[j * 32 + lane] = acc[j];
}

// -----------------------------------------------------------------------------
// Host Dispatch Wrappers (Model-Agnostic across HEAD_DIM = 64, 128, 256)
// -----------------------------------------------------------------------------
template <int HEAD_DIM>
inline ErrorT launch_pack_k8v4_hd(const K8V4Pools& pools, const float* k_in, const float* v_in,
                                  const int32_t* pos_arr, int64_t pos0, int n_tokens, int n_kv_heads,
                                  bool rotate_k, bool rotate_v, StreamT stream) {
    const dim3 grid((unsigned) n_kv_heads, (unsigned) n_tokens, 2u);
    if (rotate_k && rotate_v)
        kv_pack_k8v4_kernel<HEAD_DIM, true, true><<<grid, 32, 0, stream>>>(pools, k_in, v_in, pos_arr, pos0, n_tokens, n_kv_heads);
    else if (!rotate_k && rotate_v)
        kv_pack_k8v4_kernel<HEAD_DIM, false, true><<<grid, 32, 0, stream>>>(pools, k_in, v_in, pos_arr, pos0, n_tokens, n_kv_heads);
    else if (rotate_k && !rotate_v)
        kv_pack_k8v4_kernel<HEAD_DIM, true, false><<<grid, 32, 0, stream>>>(pools, k_in, v_in, pos_arr, pos0, n_tokens, n_kv_heads);
    else
        kv_pack_k8v4_kernel<HEAD_DIM, false, false><<<grid, 32, 0, stream>>>(pools, k_in, v_in, pos_arr, pos0, n_tokens, n_kv_heads);
    return hipGetLastError();
}

inline ErrorT launch_pack_k8v4(const K8V4Pools& pools, const float* k_in, const float* v_in,
                               const int32_t* pos_arr, int64_t pos0, int n_tokens, int n_kv_heads,
                               int head_dim, bool rotate_k, bool rotate_v, StreamT stream) {
    if (n_tokens <= 0 || n_kv_heads <= 0) return (ErrorT) 0;
    if (n_tokens > 65535 || n_kv_heads > 65535) return hipErrorInvalidValue;
    if (k_in == nullptr || v_in == nullptr ||
        pools.k_q == nullptr || pools.k_scale == nullptr ||
        pools.v_q4 == nullptr || pools.v_scale == nullptr) {
        return hipErrorInvalidValue;
    }
    if (head_dim == 256) return launch_pack_k8v4_hd<256>(pools, k_in, v_in, pos_arr, pos0, n_tokens, n_kv_heads, rotate_k, rotate_v, stream);
    if (head_dim == 128) return launch_pack_k8v4_hd<128>(pools, k_in, v_in, pos_arr, pos0, n_tokens, n_kv_heads, rotate_k, rotate_v, stream);
    if (head_dim == 64)  return launch_pack_k8v4_hd<64>(pools, k_in, v_in, pos_arr, pos0, n_tokens, n_kv_heads, rotate_k, rotate_v, stream);
    return hipErrorInvalidValue;
}

template <int HEAD_DIM>
inline ErrorT launch_split_kv_decode_hd(const SplitKvConfig& cfg, const float* q_in, const K8V4Pools& pools,
                                        const int32_t* sel_ids, float* scratch, float* out, StreamT stream) {
    const int num_splits = compute_gfx1101_splits(cfg.seq_len, cfg.n_head);
    float* part_o = scratch;
    float* part_m = part_o + (size_t) num_splits * cfg.n_head * HEAD_DIM;
    float* part_l = part_m + (size_t) num_splits * cfg.n_head;

    const dim3 grid1((unsigned) num_splits, (unsigned) cfg.n_head, 1u);
    if (cfg.rotate_k)
        split_kv_k8v4_stage1_kernel<HEAD_DIM, true><<<grid1, 32, 0, stream>>>(
            q_in, pools, sel_ids, cfg.seq_len, cfg.n_head, cfg.n_kv_heads, num_splits, cfg.attn_scale, part_o, part_m, part_l);
    else
        split_kv_k8v4_stage1_kernel<HEAD_DIM, false><<<grid1, 32, 0, stream>>>(
            q_in, pools, sel_ids, cfg.seq_len, cfg.n_head, cfg.n_kv_heads, num_splits, cfg.attn_scale, part_o, part_m, part_l);

    const ErrorT err1 = hipGetLastError();
    if (err1 != hipSuccess) return err1;

    const dim3 grid2((unsigned) cfg.n_head, 1u, 1u);
    if (cfg.rotate_v)
        split_kv_k8v4_reduce_kernel<HEAD_DIM, true><<<grid2, 32, 0, stream>>>(
            part_o, part_m, part_l, num_splits, cfg.n_head, out);
    else
        split_kv_k8v4_reduce_kernel<HEAD_DIM, false><<<grid2, 32, 0, stream>>>(
            part_o, part_m, part_l, num_splits, cfg.n_head, out);

    return hipGetLastError();
}

inline ErrorT launch_split_kv_decode(const SplitKvConfig& cfg, const float* q_in, const K8V4Pools& pools,
                                     const int32_t* sel_ids, float* scratch, float* out, StreamT stream) {
    if (cfg.seq_len < 0) return hipErrorInvalidValue;
    if (cfg.seq_len == 0) return (ErrorT) 0;
    if (cfg.n_head <= 0 || cfg.n_head > 65535 || cfg.n_kv_heads <= 0 ||
        (cfg.n_head % cfg.n_kv_heads) != 0 || pools.page_size <= 0 ||
        q_in == nullptr || scratch == nullptr || out == nullptr ||
        pools.k_q == nullptr || pools.k_scale == nullptr ||
        pools.v_q4 == nullptr || pools.v_scale == nullptr) {
        return hipErrorInvalidValue;
    }
    if (cfg.head_dim == 256) return launch_split_kv_decode_hd<256>(cfg, q_in, pools, sel_ids, scratch, out, stream);
    if (cfg.head_dim == 128) return launch_split_kv_decode_hd<128>(cfg, q_in, pools, sel_ids, scratch, out, stream);
    if (cfg.head_dim == 64)  return launch_split_kv_decode_hd<64>(cfg, q_in, pools, sel_ids, scratch, out, stream);
    return hipErrorInvalidValue;
}

}  // namespace strata::kernels::hip_k8v4
