#pragma once

// Canonical shared HIP/CUDA Wave32 device primitives and WGP-safe LDS-only
// synchronization helpers for Strata (RX 7800 XT / gfx1101, RDNA3/3.5/4, CUDA).
//
// Consolidates:
//   - STRATA_HIP_LDS_BARRIER() / strata::core::hip_lds_barrier()
//   - GFX11 lgkmcnt(0)-only s_waitcnt immediate (kGfx11WaitcntLgkm0 = 0xFC07)
//   - Intra-wave LDS completion waits (hip_lds_wait / hip_lds_wait_lgkm0)
//   - Wave32 butterfly XOR shuffles (permlanex16 + GFX11/12 DPP row_xmask +
//     ds_swizzle 0x8000 bitmode fallback + Wave64/CUDA __shfl_xor_sync)
//   - Bit-exact Wave32 sum and max reductions
//   - Wave32 broadcasts, argmax, 16-lane/quad reductions, prefix scans, and
//     alignas(16) block reductions

#include <cstdint>

// ---------------------------------------------------------------------------
// Architecture detection macros (device-safe across ROCm HIP and CUDA)
// ---------------------------------------------------------------------------
#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)) && \
    (defined(__GFX11__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
     defined(__gfx1170__) || defined(__gfx1171__) || defined(__gfx1172__))
#define STRATA_HIP_DEVICE_GFX11 1
#else
#define STRATA_HIP_DEVICE_GFX11 0
#endif

#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)) && \
    (defined(__GFX12__) || \
     defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1250__))
#define STRATA_HIP_DEVICE_GFX12 1
#else
#define STRATA_HIP_DEVICE_GFX12 0
#endif

#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)) && \
    ((defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)) || \
     (!defined(__AMDGCN_WAVEFRONT_SIZE) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)))
#define STRATA_HIP_DEVICE_WAVE32 1
#else
#define STRATA_HIP_DEVICE_WAVE32 0
#endif

namespace strata::core {

// __ballot has a 64-bit return type on HIP, including on Wave32. The odd
// 32-thread groups only occupy its upper half on a *physical* Wave64.
// ROCm 10.2 Clang 24 can omit __AMDGCN_WAVEFRONT_SIZE on both targets;
// use the device warpSize, which the optimizer folds, not macro absence.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr uint32_t wave32_ballot_segment(uint64_t mask, int physical_width, unsigned logical_wave) {
    return static_cast<uint32_t>(physical_width == 64 && (logical_wave & 1u) ? mask >> 32 : mask);
}


// GFX11 s_waitcnt simm16 encoding for lgkmcnt(0) only:
//   bits [15:10] = vmcnt (0x3f = no wait)
//   bits [9:4]   = lgkmcnt (0x00 = wait until 0)
//   bits [2:0]   = expcnt (0x7 = no wait)
// Equivalent to 0x7 | (0x3f << 10) == 0xFC07.
inline constexpr unsigned int kGfx11WaitcntLgkm0 = 0xFC07u;

// AMDGCN ds_swizzle bitmode XOR pattern: 0x8000 | (xor_mask << 10) | 0x1F.
// Exchanges lane i with lane (i ^ xor_mask) within each 32-lane group.
template <int XorMask>
inline constexpr int kWave32DsSwizzleXorPattern = 0x8000 | ((XorMask & 0x1F) << 10) | 0x1F;

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)

// ---------------------------------------------------------------------------
// LDS-only synchronization primitives
// ---------------------------------------------------------------------------

// Lightweight intra-wave wait for in-flight LDS (lgkm / ds) operations without
// draining global VMEM loads or stalling other waves at a workgroup barrier.
__device__ __forceinline__ void hip_lds_wait_lgkm0() {
#if STRATA_HIP_DEVICE_GFX12
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif STRATA_HIP_DEVICE_GFX11
    __builtin_amdgcn_s_waitcnt(kGfx11WaitcntLgkm0);
#else
    __threadfence_block();
#endif
}

// Intra-wave LDS-only completion wait with local workgroup release/acquire
// fences (SIMT lockstep within a single Wave32; no s_barrier stall).
__device__ __forceinline__ void hip_lds_wait() {
#if STRATA_HIP_DEVICE_GFX12
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif STRATA_HIP_DEVICE_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(kGfx11WaitcntLgkm0);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    __threadfence_block();
#else
    __syncwarp();
#endif
}

// WGP-safe LDS-only workgroup barrier for ROCm clang on GFX11/GFX12.
// Waits on lgkmcnt(0) / s_wait_dscnt(0) + s_barrier without draining in-flight
// VMEM loads, bracketed by workgroup/local release-acquire fences to prevent
// ROCm clang from reordering LDS accesses or eliding the waitcnt.
__device__ __forceinline__ void hip_lds_barrier() {
#if STRATA_HIP_DEVICE_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(kGfx11WaitcntLgkm0);
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif STRATA_HIP_DEVICE_GFX12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// ---------------------------------------------------------------------------
// Wave32 butterfly XOR shuffle primitives
// ---------------------------------------------------------------------------

// Bit-exact Wave32 butterfly XOR lane exchange (Offset in {1, 2, 4, 8, 16}):
//   - GFX11/GFX12 Wave32: v_permlanex16_b32 (Offset=16) or DPP row_xmask
//     (Offset=1,2,4,8) — zero LDS / zero ds_bpermute.
//   - Other AMD Wave32 (e.g. RDNA1/2): v_permlanex16_b32 (Offset=16) or
//     ds_swizzle bitmode XOR (0x8000 | (Offset << 10) | 0x1F).
//   - AMD Wave64: __shfl_xor(v, Offset, 32).
//   - CUDA: __shfl_xor_sync(0xffffffffu, v, Offset, 32).
template <int Offset>
__device__ __forceinline__ int wave32_shfl_xor_i32(int v) {
#if STRATA_HIP_DEVICE_WAVE32
    if constexpr (Offset == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else if constexpr (Offset == 1 || Offset == 2 || Offset == 4 || Offset == 8) {
#if STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12
        return __builtin_amdgcn_update_dpp(v, v, 0x160 | Offset, 0xF, 0xF, false);
#else
        return __builtin_amdgcn_ds_swizzle(v, kWave32DsSwizzleXorPattern<Offset>);
#endif
    } else {
        return __shfl_xor(v, Offset, 32);
    }
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, Offset, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, Offset, 32);
#endif
}

template <int Offset>
__device__ __forceinline__ unsigned int wave32_shfl_xor_u32(unsigned int v) {
    return static_cast<unsigned int>(wave32_shfl_xor_i32<Offset>(static_cast<int>(v)));
}

template <int Offset>
__device__ __forceinline__ float wave32_shfl_xor_f32(float v) {
#if STRATA_HIP_DEVICE_WAVE32
    return __int_as_float(wave32_shfl_xor_i32<Offset>(__float_as_int(v)));
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, Offset, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, Offset, 32);
#endif
}

// ---------------------------------------------------------------------------
// Wave32 butterfly reductions (exact FP32 associativity preserved)
// ---------------------------------------------------------------------------

// Zero-fill variant for sum reductions so inactive lanes contribute 0.0f (never doubling v).
template <int Offset>
__device__ __forceinline__ float wave32_shfl_xor_f32_sum(float v) {
#if STRATA_HIP_DEVICE_WAVE32 && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (Offset == 1 || Offset == 2 || Offset == 4 || Offset == 8) {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | Offset, 0xF, 0xF, true));
    } else if constexpr (Offset == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xfedcba98u, false, true));
    }
#endif
    return wave32_shfl_xor_f32<Offset>(v);
}

// Full Wave32 sum reduction in descending butterfly order (16 -> 8 -> 4 -> 2 -> 1).
__device__ __forceinline__ float wave32_reduce_sum_f32(float v) {
    v += wave32_shfl_xor_f32_sum<16>(v);
    v += wave32_shfl_xor_f32_sum<8>(v);
    v += wave32_shfl_xor_f32_sum<4>(v);
    v += wave32_shfl_xor_f32_sum<2>(v);
    v += wave32_shfl_xor_f32_sum<1>(v);
    return v;
}

// Full Wave32 sum reduction in ascending butterfly order (1 -> 2 -> 4 -> 8 -> 16).
__device__ __forceinline__ float wave32_reduce_sum_f32_asc(float v) {
    v += wave32_shfl_xor_f32_sum<1>(v);
    v += wave32_shfl_xor_f32_sum<2>(v);
    v += wave32_shfl_xor_f32_sum<4>(v);
    v += wave32_shfl_xor_f32_sum<8>(v);
    v += wave32_shfl_xor_f32_sum<16>(v);
    return v;
}

// Full Wave32 max reduction in descending butterfly order (16 -> 8 -> 4 -> 2 -> 1).
__device__ __forceinline__ float wave32_reduce_max_f32(float v) {
    v = fmaxf(v, wave32_shfl_xor_f32<16>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<8>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<4>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<2>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<1>(v));
    return v;
}

// Wave32 XOR shuffle for double (splits into two 32-bit halves on AMD Wave32 DPP).
template <int Offset>
__device__ __forceinline__ double wave32_shfl_xor_f64(double v) {
#if STRATA_HIP_DEVICE_WAVE32
    int halves[2];
    __builtin_memcpy(halves, &v, sizeof(double));
    halves[0] = wave32_shfl_xor_i32<Offset>(halves[0]);
    halves[1] = wave32_shfl_xor_i32<Offset>(halves[1]);
    double out;
    __builtin_memcpy(&out, halves, sizeof(double));
    return out;
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, Offset, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, Offset, 32);
#endif
}

// Full Wave32 FP64 sum reduction in descending butterfly order (16 -> 8 -> 4 -> 2 -> 1).
__device__ __forceinline__ double wave32_reduce_sum_f64(double v) {
    v += wave32_shfl_xor_f64<16>(v);
    v += wave32_shfl_xor_f64<8>(v);
    v += wave32_shfl_xor_f64<4>(v);
    v += wave32_shfl_xor_f64<2>(v);
    v += wave32_shfl_xor_f64<1>(v);
    return v;
}

// ---------------------------------------------------------------------------
// Wave32 broadcasts, argmax, sub-wave reductions, prefix scans, block reduces
// ---------------------------------------------------------------------------

// Broadcast lane 0 int32 across Wave32 (v_readlane_b32 on AMD Wave32).
__device__ __forceinline__ int wave32_bcast0_i32(int v) {
#if STRATA_HIP_DEVICE_WAVE32
    return __builtin_amdgcn_readlane(v, 0);
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, 0, 32);
#else
    return __shfl_sync(0xffffffffu, v, 0, 32);
#endif
}

// Broadcast src_lane float across Wave32.
__device__ __forceinline__ float wave32_bcast_f32(float v, int src_lane = 0) {
#if STRATA_HIP_DEVICE_WAVE32
    if (__builtin_constant_p(src_lane)) {
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), src_lane & 31));
    }
    return __shfl(v, src_lane, 32);
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xffffffffu, v, src_lane, 32);
#endif
}

// Wave32 argmax reduction with deterministic lowest-index tie-break.
__device__ __forceinline__ void wave32_reduce_argmax_f32(float& val, int& idx) {
    auto step = [&](float ov, int oi) {
        const bool val_nan = (val != val);
        const bool ov_nan  = (ov != ov);
        if (!ov_nan && (val_nan || ov > val || (ov == val && oi < idx))) {
            val = ov;
            idx = oi;
        }
    };
    step(wave32_shfl_xor_f32<16>(val), wave32_shfl_xor_i32<16>(idx));
    step(wave32_shfl_xor_f32<8>(val), wave32_shfl_xor_i32<8>(idx));
    step(wave32_shfl_xor_f32<4>(val), wave32_shfl_xor_i32<4>(idx));
    step(wave32_shfl_xor_f32<2>(val), wave32_shfl_xor_i32<2>(idx));
    step(wave32_shfl_xor_f32<1>(val), wave32_shfl_xor_i32<1>(idx));
}

// Inclusive 16-lane half-wave FP32 prefix sum (lanes 0..15 and 16..31 independently).
// Uses GFX11/GFX12 DPP ROW_SHR (0x111, 0x112, 0x114, 0x118) with safe zero old
// operand and bound_ctrl=true on AMD Wave32, and __shfl_up_sync on CUDA.
__device__ __forceinline__ float wave32_prefix_sum_16_f32(float v, int lane) {
#if STRATA_HIP_DEVICE_WAVE32 && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    (void) lane;
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x111, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x112, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x114, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x118, 0xF, 0xF, true));
    return v;
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const int lane16 = lane & 15;
    float t = __shfl_up(v, 1, 16);
    if (lane16 >= 1) v += t;
    t = __shfl_up(v, 2, 16);
    if (lane16 >= 2) v += t;
    t = __shfl_up(v, 4, 16);
    if (lane16 >= 4) v += t;
    t = __shfl_up(v, 8, 16);
    if (lane16 >= 8) v += t;
    return v;
#else
    const int lane16 = lane & 15;
    float t = __shfl_up_sync(0xffffffffu, v, 1, 16);
    if (lane16 >= 1) v += t;
    t = __shfl_up_sync(0xffffffffu, v, 2, 16);
    if (lane16 >= 2) v += t;
    t = __shfl_up_sync(0xffffffffu, v, 4, 16);
    if (lane16 >= 4) v += t;
    t = __shfl_up_sync(0xffffffffu, v, 8, 16);
    if (lane16 >= 8) v += t;
    return v;
#endif
}

// 16-lane half-wave sum reduction (offsets 8 -> 4 -> 2 -> 1).
__device__ __forceinline__ float wave16_reduce_sum_f32(float v) {
    v += wave32_shfl_xor_f32_sum<8>(v);
    v += wave32_shfl_xor_f32_sum<4>(v);
    v += wave32_shfl_xor_f32_sum<2>(v);
    v += wave32_shfl_xor_f32_sum<1>(v);
    return v;
}

// 16-lane half-wave max reduction (offsets 8 -> 4 -> 2 -> 1).
__device__ __forceinline__ float wave16_reduce_max_f32(float v) {
    v = fmaxf(v, wave32_shfl_xor_f32<8>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<4>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<2>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<1>(v));
    return v;
}

// 4-lane quad sum reduction (offsets 2 -> 1).
__device__ __forceinline__ float quad_reduce_sum_f32(float v) {
    v += wave32_shfl_xor_f32_sum<2>(v);
    v += wave32_shfl_xor_f32_sum<1>(v);
    return v;
}

// 4-lane quad max reduction (offsets 2 -> 1).
__device__ __forceinline__ float quad_reduce_max_f32(float v) {
    v = fmaxf(v, wave32_shfl_xor_f32<2>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<1>(v));
    return v;
}

// Inclusive prefix scan across all 32 lanes (int32).
__device__ __forceinline__ int wave32_scan_inc_i32(int v, int lane) {
    const int l = lane & 31;
#if STRATA_HIP_DEVICE_WAVE32 && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xF, 0xF, true);
    const int lo_sum = __builtin_amdgcn_readlane(v, 15);
    if (l >= 16) v += lo_sum;
    return v;
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    int t = __shfl_up(v, 1, 32);
    if (l >= 1) v += t;
    t = __shfl_up(v, 2, 32);
    if (l >= 2) v += t;
    t = __shfl_up(v, 4, 32);
    if (l >= 4) v += t;
    t = __shfl_up(v, 8, 32);
    if (l >= 8) v += t;
    t = __shfl_up(v, 16, 32);
    if (l >= 16) v += t;
    return v;
#else
    int t = __shfl_up_sync(0xffffffffu, v, 1, 32);
    if (l >= 1) v += t;
    t = __shfl_up_sync(0xffffffffu, v, 2, 32);
    if (l >= 2) v += t;
    t = __shfl_up_sync(0xffffffffu, v, 4, 32);
    if (l >= 4) v += t;
    t = __shfl_up_sync(0xffffffffu, v, 8, 32);
    if (l >= 8) v += t;
    t = __shfl_up_sync(0xffffffffu, v, 16, 32);
    if (l >= 16) v += t;
    return v;
#endif
}

// Workgroup / block-wide FP32 sum reduction (16B-aligned LDS staging).
template <int MaxWaves = 32>
__device__ __forceinline__ float block_reduce_sum_f32(float v) {
    static_assert(MaxWaves >= 1 && MaxWaves <= 32, "MaxWaves must be in [1, 32]");
    alignas(16) __shared__ float smem[MaxWaves];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (static_cast<int>(blockDim.x) + 31) >> 5;
    const int active_warps = nwarps < MaxWaves ? nwarps : MaxWaves;
    v = wave32_reduce_sum_f32(v);
    if (nwarps <= 1) return v;
    if (lane == 0 && warp < MaxWaves) smem[warp] = v;
    hip_lds_barrier();
    if (warp == 0) {
        float wv = (lane < active_warps) ? smem[lane] : 0.0f;
        wv = wave32_reduce_sum_f32(wv);
        if (lane == 0) smem[0] = wv;
    }
    hip_lds_barrier();
    const float result = smem[0];
    hip_lds_barrier();
    return result;
}

// Workgroup / block-wide FP32 max reduction (16B-aligned LDS staging).
template <int MaxWaves = 32>
__device__ __forceinline__ float block_reduce_max_f32(float v) {
    static_assert(MaxWaves >= 1 && MaxWaves <= 32, "MaxWaves must be in [1, 32]");
    alignas(16) __shared__ float smem[MaxWaves];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (static_cast<int>(blockDim.x) + 31) >> 5;
    const int active_warps = nwarps < MaxWaves ? nwarps : MaxWaves;
    v = wave32_reduce_max_f32(v);
    if (nwarps <= 1) return v;
    if (lane == 0 && warp < MaxWaves) smem[warp] = v;
    hip_lds_barrier();
    if (warp == 0) {
        const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));
        float wv = (lane < active_warps) ? smem[lane] : neg_inf;
        wv = wave32_reduce_max_f32(wv);
        if (lane == 0) smem[0] = wv;
    }
    hip_lds_barrier();
    const float result = smem[0];
    hip_lds_barrier();
    return result;
}

#else

// Host single-lane fallbacks for header-only syntax checking and unit tests.
inline int wave32_bcast0_i32(int v) { return v; }
inline float wave32_bcast_f32(float v, int src_lane = 0) {
    (void) src_lane;
    return v;
}
inline void wave32_reduce_argmax_f32(float& val, int& idx) {
    (void) val;
    (void) idx;
}
inline float wave32_prefix_sum_16_f32(float v, int lane) {
    (void) lane;
    return v;
}
inline float wave16_reduce_sum_f32(float v) { return v; }
inline float wave16_reduce_max_f32(float v) { return v; }
inline float quad_reduce_sum_f32(float v) { return v; }
inline float quad_reduce_max_f32(float v) { return v; }
inline int wave32_scan_inc_i32(int v, int lane) {
    (void) lane;
    return v;
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)

}  // namespace strata::core

#ifndef STRATA_HIP_LDS_BARRIER
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define STRATA_HIP_LDS_BARRIER() (::strata::core::hip_lds_barrier())
#else
#define STRATA_HIP_LDS_BARRIER() ((void)0)
#endif
#endif
