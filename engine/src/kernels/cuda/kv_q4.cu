// src/kernels/cuda/kv_q4.cu - see include/strata/kernels/kv_q4.hpp. Q4_0 KV with Walsh-Hadamard rotation
// (from PR #21 by code-martin; KV-streaming integration and the deterministic group maximum added on merge).
// PR #19 Lane 02: hardened scale clamping against zero/subnormal/NaN/Inf, Wave32 coalesced loads &
// ROCm 10.2 (gfx1101) 64-bit warp-mask portability without HIP Graphs.
// Wave 23: RDNA3/RDNA4 (gfx11/gfx12) in-register Wave32 DPP (permlanex16 + row_xmask + readfirstlane).
// Wave 2 Lane 6: STRATA_GFX11_KV_BANDWIDTH_OPT (default ON on gfx1101 via lock-free std::atomic + std::strtol),
// vectorized float4 Q4 append (4 blocks/Wave32, safe bound_ctrl=true 8-lane DPP reduction, zero permlanex16),
// vectorized uint4 Q4 gather with MALL-aware temporal (__ldg) vs cold NT (__builtin_nontemporal_load).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_mall_hint.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#define STRATA_KVQ4_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#define STRATA_KVQ4_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "kv_q4.cu requires Wave32 (gfx1101)");
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define STRATA_KVQ4_DPP_W32 1
#else
#define STRATA_KVQ4_DPP_W32 0
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define STRATA_KVQ4_HAS_NT_LOAD 1
#endif
#if __has_builtin(__builtin_nontemporal_store)
#define STRATA_KVQ4_HAS_NT_STORE 1
#endif
#endif
#endif
#ifndef STRATA_KVQ4_HAS_NT_LOAD
#define STRATA_KVQ4_HAS_NT_LOAD 0
#endif
#ifndef STRATA_KVQ4_HAS_NT_STORE
#define STRATA_KVQ4_HAS_NT_STORE 0
#endif

template <bool NT>
__device__ __forceinline__ uint16_t kvq4_load_u16(const uint16_t* ptr) {
    if constexpr (NT) {
#if STRATA_KVQ4_HAS_NT_LOAD
        return __builtin_nontemporal_load(ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return kv_load_u16<true>(ptr);
#endif
    } else {
        return __ldg(ptr);
    }
}

template <bool NT>
__device__ __forceinline__ uint8_t kvq4_load_u8(const uint8_t* ptr) {
    if constexpr (NT) {
#if STRATA_KVQ4_HAS_NT_LOAD
        return __builtin_nontemporal_load(ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return kv_load_u8<true>(ptr);
#endif
    } else {
        return __ldg(ptr);
    }
}

template <typename T>
__device__ __forceinline__ void kvq4_nt_store(T* ptr, T val) {
#if STRATA_KVQ4_HAS_NT_STORE
    __builtin_nontemporal_store(val, ptr);
#else
    *ptr = val;
#endif
}

template <int O>
__device__ __forceinline__ float kvq4_shfl_xor_f32(float v) {
    return strata::core::wave32_shfl_xor_f32<O>(v);
}

// Safe intra-row Wave32 DPP XOR shuffle with bound_ctrl=true (zero-fill on inactive lanes).
template <int O>
__device__ __forceinline__ int kvq4_dpp_xor_safe_i32(int v) {
#if STRATA_HIP_DEVICE_WAVE32 && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    static_assert(O == 1 || O == 2 || O == 4 || O == 8, "intra-row DPP XOR offset must be in {1,2,4,8}");
    return __builtin_amdgcn_update_dpp(0, v, 0x160 | O, 0xF, 0xF, true);
#else
    return strata::core::wave32_shfl_xor_i32<O>(v);
#endif
}

template <int O>
__device__ __forceinline__ float kvq4_dpp_xor_safe_f32(float v) {
    return __int_as_float(kvq4_dpp_xor_safe_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ unsigned int kvq4_shfl_down16_u32(unsigned int v) {
#if STRATA_KVQ4_DPP_W32
    const int x = (int) v;
    // Exchanges lanes [0..15] <-> [16..31] with identity intra-row mapping; for lane < 16 this yields lane + 16.
    return (unsigned int) __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_down_sync(kWarpFullMask, v, 16, 32);
#endif
}

__device__ __forceinline__ float kvq4_bcast_lane0_f32(float v) {
#if STRATA_KVQ4_DPP_W32
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
#else
    return __shfl_sync(kWarpFullMask, v, 0, 32);
#endif
}

template <int H, int EL_W>
__device__ __forceinline__ void kvq4_fwht_lane_stage(float (&reg)[EL_W], int lane) {
    const bool lo = (lane & H) == 0;
#pragma unroll
    for (int j = 0; j < EL_W; ++j) {
        const float val = reg[j];
        const float val2 = kvq4_shfl_xor_f32<H>(val);
        reg[j] = lo ? (val + val2) : (val2 - val);
    }
}

template <int O>
__device__ __forceinline__ void kvq4_absmax_step(float& amax, float& mval) {
    const float a = kvq4_shfl_xor_f32<O>(amax);
    const float v = kvq4_shfl_xor_f32<O>(mval);
    if (a > amax || (a == amax && v > mval)) {
        amax = a;
        mval = v;
    }
}

template <int O>
__device__ __forceinline__ void kvq4_absmax_step_safe(float& amax, float& mval) {
    const float a = kvq4_dpp_xor_safe_f32<O>(amax);
    const float v = kvq4_dpp_xor_safe_f32<O>(mval);
    if (a > amax || (a == amax && v > mval)) {
        amax = a;
        mval = v;
    }
}

// FP16 representable finite bounds for Q4_0 block scale `d`:
// - kQ4Fp16MinSubnormal = 2^-24 (smallest positive fp16 subnormal); anything below flushes to 0
//   so `1.0f / d` never overflows fp32 and `f16_from_f32(d)` never silently truncates a non-zero scale to 0.
// - kQ4Fp16MaxFinite = 8188.0f so 8 * |d| <= 65504.0f (max finite fp16 on dequantization).
constexpr float kQ4Fp16MinSubnormal = 5.960464477539063e-8f;
constexpr float kQ4Fp16MaxFinite    = 8188.0f;   // 8 * 8188 == 65504 (max finite fp16 on dequant)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline long kvq4_strtol_env(const char* name, long fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v && *end == '\0') ? parsed : fallback;
}

// Lock-free per-device gfx1101 Wave32 detection cache (0=unknown, 1=other, 2=gfx1101 Wave32).
inline bool kvq4_is_gfx1101_wave32_device() noexcept {
    static std::atomic<int> dev_state[64]{};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int st = dev_state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        bool ok = false;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            ok = (prop.warpSize == 32 && std::strstr(prop.gcnArchName, "gfx1101") != nullptr);
        } else {
            (void) cudaGetLastError();
        }
#endif
        st = ok ? 2 : 1;
        dev_state[dev].store(st, std::memory_order_release);
    }
    return st == 2;
}

// STRATA_GFX11_KV_BANDWIDTH_OPT: default ON on gfx1101 Wave32, OFF elsewhere unless explicitly > 0.
// Lock-free std::atomic device cache + dynamic std::strtol parsing (never static const getenv / atoi).
inline bool kvq4_gfx11_bandwidth_opt_enabled() noexcept {
    const long env = kvq4_strtol_env("STRATA_GFX11_KV_BANDWIDTH_OPT", -1L);
    if (env == 0L) return false;
    if (env > 0L) return true;
    return kvq4_is_gfx1101_wave32_device();
}

// Cold-KV MALL policy for kv_gather_q4_step:
// - Hot working sets (<= 52 MiB safe MALL budget): temporal cached (__ldg) loads.
// - Cold sweeps (> 52 MiB): non-temporal (__builtin_nontemporal_load on AMD HIP) when
//   STRATA_GFX11_KV_BANDWIDTH_OPT is enabled (unless STRATA_UNIVERSAL_KV_MALL_HINT=0).
inline bool kv_q4_nt_stream_on(uint64_t kv_bytes) noexcept {
    if (kv_bytes <= kUniversalKvMallSafeCapBytes) return false;
#if defined(__HIP_PLATFORM_AMD__)
    if (kvq4_gfx11_bandwidth_opt_enabled()) {
        const long hint = kvq4_strtol_env(kEnvUniversalKvMallHint, -1L);
        if (hint == 0L) return false;
        if (hint > 0L) return true;
        const char* e = std::getenv(kEnvUniversalKvMallHint);
        if (e == nullptr || e[0] == '\0') return true;
        return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N');
    }
    return kv_mall_stream_nt(kv_bytes);
#else
    return kv_mall_stream_nt(kv_bytes);
#endif
}

__device__ __forceinline__ float sanitize_finite(float x) {
    return isfinite(x) ? x : 0.0f;
}

__device__ __forceinline__ float clamp_q4_scale(float d) {
    if (!isfinite(d)) return 0.0f;
    const float ad = fabsf(d);
    if (ad < kQ4Fp16MinSubnormal) return 0.0f;
    if (ad > kQ4Fp16MaxFinite) return d > 0.0f ? kQ4Fp16MaxFinite : -kQ4Fp16MaxFinite;
    return d;
}

// Fast Walsh-Hadamard Transform for N = 256: one Wave32 per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.
__global__ void STRATA_KVQ4_LB(128, 4)
fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

    // Coalesced 128-byte Wave32 loads across lanes 0..31.
#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = __ldg(row_src + i * warp_size + lane) * scale;

    // the low 5 index bits live across lanes (DPP row_xmask 1,2,4,8 + permlanex16 on gfx11/gfx12)
    kvq4_fwht_lane_stage<1>(reg, lane);
    kvq4_fwht_lane_stage<2>(reg, lane);
    kvq4_fwht_lane_stage<4>(reg, lane);
    kvq4_fwht_lane_stage<8>(reg, lane);
    kvq4_fwht_lane_stage<16>(reg, lane);

    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// One 32-value group in one Wave32 (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).
// Hardened: non-finite inputs sanitize to 0, and `d` is clamped to finite representable fp16 range.
__device__ __forceinline__ uint16_t q4_group(float x, uint8_t& byte) {
    const float xf = sanitize_finite(x);
    float amax = fabsf(xf), mval = xf;
    kvq4_absmax_step<16>(amax, mval);
    kvq4_absmax_step<8>(amax, mval);
    kvq4_absmax_step<4>(amax, mval);
    kvq4_absmax_step<2>(amax, mval);
    kvq4_absmax_step<1>(amax, mval);
    const float d = clamp_q4_scale(mval * -0.125f);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int q = __float2int_rz(xf * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = (uint8_t) kvq4_shfl_down16_u32((unsigned int) qc);
    byte = (uint8_t) (qc | (qhi << 4));
    return f16_from_f32(d);
}

// Opt-in (default OFF, Delta-KLD=0.0 when off): FP32-only 4-bit Gaussian Lloyd-Max V quantization for K8+TQ4(V).
bool kv_v_tq4_enabled() noexcept {
    return kvq4_strtol_env("STRATA_KV_V_TQ4", 0L) == 1L;
}

// One 32-value group in one Wave32 (lane = element): FP32-only 4-bit Gaussian Lloyd-Max quantization
// with norm-preserving scale (x . x_hat == ||x||_2^2) stored as fp16(eff_scale * kLutOne) in block_q4_0.
__device__ __forceinline__ uint16_t q4_tq4_group(float x, uint8_t& byte) {
    const float xf = sanitize_finite(x);
    const float s2 = strata::core::wave32_reduce_sum_f32(xf * xf);

    uint8_t qc = 8u;
    float stored_scale = 0.0f;
    if (s2 > 0.0f && isfinite(s2)) {
        const float rms = fmaxf(sqrtf(s2 * (1.0f / 32.0f)), 1e-12f);
        const float y = xf * (octave_gfx1101::kLutMult4 / rms);
        qc = octave_gfx1101::quantize_lut4_code(y);
        const float q_val = (float) octave_gfx1101::lut4_val(qc);
        const float dot_num = strata::core::wave32_reduce_sum_f32(xf * q_val);
        if (dot_num > 0.0f && isfinite(dot_num)) {
            const float raw_scale = (s2 / dot_num) * octave_gfx1101::kLutOne;
            constexpr float kTq4ScaleFp16MaxFinite = 33264.0f;  // 126 * (33264 / 64) == 65488.5 <= 65504 (max finite fp16 on dequant)
            if (isfinite(raw_scale) && raw_scale >= octave_gfx1101::kScaleFp16MinSubnormal) {
                stored_scale = (raw_scale > kTq4ScaleFp16MaxFinite) ? kTq4ScaleFp16MaxFinite : raw_scale;
            }
        }
    }
    const uint8_t qhi = (uint8_t) kvq4_shfl_down16_u32((unsigned int) qc);
    byte = (uint8_t) (qc | (qhi << 4));
    return f16_from_f32(stored_scale);
}

// Vectorized 8-lane sub-wave Q4_0 group (4 consecutive floats per lane = 32 values across 8 lanes).
// Uses 3 intra-row safe DPP steps (XOR 4, 2, 1 with bound_ctrl=true; zero permlanex16, zero LDS).
// Packs 4 bytes into two uint16_t pairs (p0, p1) for lane8 < 4.
__device__ __forceinline__ uint16_t q4_group_x4(float4 v4, uint16_t& p0, uint16_t& p1) {
    const float x0 = sanitize_finite(v4.x);
    const float x1 = sanitize_finite(v4.y);
    const float x2 = sanitize_finite(v4.z);
    const float x3 = sanitize_finite(v4.w);

    auto pick = [](float& amax, float& mval, float x) {
        const float ax = fabsf(x);
        if (ax > amax || (ax == amax && x > mval)) {
            amax = ax;
            mval = x;
        }
    };
    float amax = fabsf(x0), mval = x0;
    pick(amax, mval, x1);
    pick(amax, mval, x2);
    pick(amax, mval, x3);

    kvq4_absmax_step_safe<4>(amax, mval);
    kvq4_absmax_step_safe<2>(amax, mval);
    kvq4_absmax_step_safe<1>(amax, mval);

    const float d = clamp_q4_scale(mval * -0.125f);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    auto qnib = [&](float x) -> uint32_t {
        const int q = __float2int_rz(x * id + 8.5f);
        return (uint32_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    };
    const uint32_t q0 = qnib(x0), q1 = qnib(x1), q2 = qnib(x2), q3 = qnib(x3);
    const uint32_t pack_lo = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    // lane8 in 0..3 gets partner lane8 ^ 4 (elements 16..31) via single intra-row DPP XOR 4.
    const uint32_t pack_hi = (uint32_t) kvq4_dpp_xor_safe_i32<4>((int) pack_lo);
    const uint32_t b0 = (q0) | ((pack_hi & 0xFu) << 4);
    const uint32_t b1 = (q1) | (((pack_hi >> 4) & 0xFu) << 4);
    const uint32_t b2 = (q2) | (((pack_hi >> 8) & 0xFu) << 4);
    const uint32_t b3 = (q3) | (((pack_hi >> 12) & 0xFu) << 4);
    p0 = static_cast<uint16_t>(b0 | (b1 << 8));
    p1 = static_cast<uint16_t>(b2 | (b3 << 8));
    return f16_from_f32(d);
}

// Vectorized 8-lane sub-wave TQ4 group (4 floats/lane, safe bound_ctrl=true DPP sum).
__device__ __forceinline__ uint16_t q4_tq4_group_x4(float4 v4, uint16_t& p0, uint16_t& p1) {
    const float x0 = sanitize_finite(v4.x);
    const float x1 = sanitize_finite(v4.y);
    const float x2 = sanitize_finite(v4.z);
    const float x3 = sanitize_finite(v4.w);

    float s2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    s2 += kvq4_dpp_xor_safe_f32<4>(s2);
    s2 += kvq4_dpp_xor_safe_f32<2>(s2);
    s2 += kvq4_dpp_xor_safe_f32<1>(s2);

    uint32_t q0 = 8u, q1 = 8u, q2 = 8u, q3 = 8u;
    float stored_scale = 0.0f;
    if (s2 > 0.0f && isfinite(s2)) {
        const float rms = fmaxf(sqrtf(s2 * (1.0f / 32.0f)), 1e-12f);
        const float inv_rms_m = octave_gfx1101::kLutMult4 / rms;
        q0 = octave_gfx1101::quantize_lut4_code(x0 * inv_rms_m);
        q1 = octave_gfx1101::quantize_lut4_code(x1 * inv_rms_m);
        q2 = octave_gfx1101::quantize_lut4_code(x2 * inv_rms_m);
        q3 = octave_gfx1101::quantize_lut4_code(x3 * inv_rms_m);
        float dot_num = x0 * (float) octave_gfx1101::lut4_val((uint8_t) q0) +
                        x1 * (float) octave_gfx1101::lut4_val((uint8_t) q1) +
                        x2 * (float) octave_gfx1101::lut4_val((uint8_t) q2) +
                        x3 * (float) octave_gfx1101::lut4_val((uint8_t) q3);
        dot_num += kvq4_dpp_xor_safe_f32<4>(dot_num);
        dot_num += kvq4_dpp_xor_safe_f32<2>(dot_num);
        dot_num += kvq4_dpp_xor_safe_f32<1>(dot_num);
        if (dot_num > 0.0f && isfinite(dot_num)) {
            const float raw_scale = (s2 / dot_num) * octave_gfx1101::kLutOne;
            constexpr float kTq4ScaleFp16MaxFinite = 33264.0f;
            if (isfinite(raw_scale) && raw_scale >= octave_gfx1101::kScaleFp16MinSubnormal) {
                stored_scale = (raw_scale > kTq4ScaleFp16MaxFinite) ? kTq4ScaleFp16MaxFinite : raw_scale;
            }
        }
    }
    const uint32_t pack_lo = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t pack_hi = (uint32_t) kvq4_dpp_xor_safe_i32<4>((int) pack_lo);
    const uint32_t b0 = (q0) | ((pack_hi & 0xFu) << 4);
    const uint32_t b1 = (q1) | (((pack_hi >> 4) & 0xFu) << 4);
    const uint32_t b2 = (q2) | (((pack_hi >> 8) & 0xFu) << 4);
    const uint32_t b3 = (q3) | (((pack_hi >> 12) & 0xFu) << 4);
    p0 = static_cast<uint16_t>(b0 | (b1 << 8));
    p1 = static_cast<uint16_t>(b2 | (b3 << 8));
    return f16_from_f32(stored_scale);
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

template <bool NT_STORE = false>
__device__ __forceinline__ void q4_store_x4(uint8_t* pool, long long row, int b, int lane8,
                                            uint16_t d, uint16_t p0, uint16_t p1) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if constexpr (NT_STORE) {
        if (lane8 == 0) kvq4_nt_store(&blk->d, d);
        if (lane8 < 4) {
            uint16_t* qs16 = reinterpret_cast<uint16_t*>(blk->qs);
            kvq4_nt_store(qs16 + lane8 * 2 + 0, p0);
            kvq4_nt_store(qs16 + lane8 * 2 + 1, p1);
        }
    } else {
        if (lane8 == 0) blk->d = d;
        if (lane8 < 4) {
            uint16_t* qs16 = reinterpret_cast<uint16_t*>(blk->qs);
            qs16[lane8 * 2 + 0] = p0;
            qs16[lane8 * 2 + 1] = p1;
        }
    }
}

__device__ __forceinline__ void q4_page_loc(long long pos, int page_size, const int32_t* __restrict__ table,
                                            long long& pg_idx, long long& pg_off, long long& page) {
    pg_idx = (page_size == 4) ? (pos >> 2) : (pos / page_size);
    pg_off = (page_size == 4) ? (pos & 3)  : (pos % page_size);
    page = (long long) __ldg(table + pg_idx);
}

// One block = one 32-value group of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__global__ void STRATA_KVQ4_LB(32, 8)
kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                    int step_stride, int planes, bool v_only,
                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                    int kv_heads, int head_dim, int page_size, KvHostPools host, bool use_tq4) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = v_only || ((blockIdx.z % (unsigned) planes) == 1u);
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const float* src = is_v ? vcur : kcur;
    const float x = __ldg(src + (long long) step_idx * kv_heads * head_dim + h * head_dim + b * QK4_0 + t);
    uint8_t byte;
    const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + pg_off, b, t, d, byte);
    uint8_t* const hq4 = is_v ? host.v_q4 : host.k_q4;
    if (hq4 != nullptr) q4_store(hq4, (pg_idx * kv_heads + h) * page_size + pg_off, b, t, d, byte);
}

// Wave 2 Lane 6: Vectorized 4-blocks-per-Wave32 (128 floats = 4x float4) Q4 append kernel.
// Cuts grid blocks 4x, issues 128-bit float4 loads (global_load_b128), uses safe 8-lane DPP, and
// uses non-temporal stores for write-only PCIe host mirrors to preserve 64 MiB MALL.
__global__ void STRATA_KVQ4_LB(32, 8)
kv_append_q4_x4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                       const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                       int step_stride, int planes, bool v_only,
                       const float* __restrict__ kcur, const float* __restrict__ vcur,
                       int kv_heads, int head_dim, int page_size, KvHostPools host, bool use_tq4) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = v_only || ((blockIdx.z % (unsigned) planes) == 1u);
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int sub_b = t >> 3;          // 0..3 within this 4-block Wave32
    const int lane8 = t & 7;           // 0..7 within each 32-value block_q4_0
    const int b = (blockIdx.y << 2) + sub_b;
    const float* src = is_v ? vcur : kcur;
    const size_t base = (size_t) step_idx * kv_heads * head_dim + (size_t) h * head_dim +
                        (size_t) b * QK4_0 + (size_t) (lane8 << 2);
    const float4 v4 = __ldg(reinterpret_cast<const float4*>(src + base));
    uint16_t p0 = 0u, p1 = 0u;
    const uint16_t d = use_tq4 ? q4_tq4_group_x4(v4, p0, p1) : q4_group_x4(v4, p0, p1);
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    if (page >= 0) q4_store_x4<false>(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + pg_off, b, lane8, d, p0, p1);
    uint8_t* const hq4 = is_v ? host.v_q4 : host.k_q4;
    if (hq4 != nullptr) q4_store_x4<true>(hq4, (pg_idx * kv_heads + h) * page_size + pg_off, b, lane8, d, p0, p1);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__global__ void STRATA_KVQ4_LB(32, 8)
kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                          const int32_t* __restrict__ table, int64_t pos0,
                          const float* __restrict__ K, const float* __restrict__ V,
                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                          KvHostPools stage, bool use_tq4) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    if (pos < 0) return;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float* src = is_v ? V : K;
    const float x = __ldg(src + t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th);
    uint8_t byte;
    const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    const long long row_id = (pg_idx * kv_heads + h) * page_size + pg_off;
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + pg_off, b, th, d, byte);
    uint8_t* const hq4 = is_v ? host.v_q4 : host.k_q4;
    uint8_t* const sq4 = is_v ? stage.v_q4 : stage.k_q4;
    if (hq4 != nullptr) q4_store(hq4, row_id, b, th, d, byte);
    if (sq4 != nullptr) q4_store(sq4, row_id, b, th, d, byte);
}

// Vectorized prompt batch append: 4 blocks/Wave32 (float4 loads, 4x fewer blocks).
__global__ void STRATA_KVQ4_LB(32, 8)
kv_append_q4_batch_x4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                             const int32_t* __restrict__ table, int64_t pos0,
                             const float* __restrict__ K, const float* __restrict__ V,
                             int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                             KvHostPools stage, bool use_tq4) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    if (pos < 0) return;
    const int h = blockIdx.y;
    const int th = threadIdx.x;
    const int sub_b = th >> 3;
    const int lane8 = th & 7;
    const int b = (blockIdx.z << 2) + sub_b;
    const bool is_v = is_v_grid != 0;
    const float* src = is_v ? V : K;
    const size_t base = (size_t) t * (kv_heads * head_dim) + (size_t) h * head_dim +
                        (size_t) b * QK4_0 + (size_t) (lane8 << 2);
    const float4 v4 = __ldg(reinterpret_cast<const float4*>(src + base));
    uint16_t p0 = 0u, p1 = 0u;
    const uint16_t d = use_tq4 ? q4_tq4_group_x4(v4, p0, p1) : q4_group_x4(v4, p0, p1);
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    const long long row_id = (pg_idx * kv_heads + h) * page_size + pg_off;
    if (page >= 0) q4_store_x4<false>(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + pg_off, b, lane8, d, p0, p1);
    uint8_t* const hq4 = is_v ? host.v_q4 : host.k_q4;
    uint8_t* const sq4 = is_v ? stage.v_q4 : stage.k_q4;
    if (hq4 != nullptr) q4_store_x4<true>(hq4, row_id, b, lane8, d, p0, p1);
    if (sq4 != nullptr) q4_store_x4<false>(sq4, row_id, b, lane8, d, p0, p1);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths).
// Wave32-coalesced: 1 warp per 32-value block, broadcast block scales via readfirstlane/shuffle, guard invalid pages/scales.
// Templated on NT_STREAM: false = temporal __ldg (hot window in 64 MiB MALL), true = __builtin_nontemporal_load (cold sweep).
template <bool NT_STREAM = false>
__global__ void STRATA_KVQ4_LB(128, 4)
kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch, bool use_tq4_v) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const int bytes_per_head = blocks_per_head * (int) sizeof(block_q4_0);    // 144
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);

    const int cell = __ldg(ids + id);
    const int c_pg = (page_size == 4) ? (cell >> 2) : (cell / page_size);
    const int c_off = (page_size == 4) ? (cell & 3) : (cell % page_size);
    const long long page = (cell >= 0) ? (long long) __ldg(table + c_pg) : -1LL;
    if (page < 0) {
        k_scratch[dst_offset] = 0u;
        v_scratch[dst_offset] = 0u;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + c_off;

    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const int j = t & 15;
    if (use_tq4_v) {
        float vd = 0.0f;
        if (t == 0) vd = sanitize_finite(f32_from_f16(kvq4_load_u16<NT_STREAM>(&v_blk->d)));
        vd = kvq4_bcast_lane0_f32(vd);
        const uint8_t v_byte = kvq4_load_u8<NT_STREAM>(&v_blk->qs[j]);
        const uint8_t vc = (t < 16) ? (v_byte & 0x0Fu) : (v_byte >> 4);
        const float vv = (float) octave_gfx1101::lut4_val(vc) * (vd * (1.0f / octave_gfx1101::kLutOne));
        const uint16_t vf16 = f16_from_f32(vv);
        k_scratch[dst_offset] = vf16;
        v_scratch[dst_offset] = vf16;
    } else {
        const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
        // Load scale once on lane 0 and broadcast across Wave32 (v_readfirstlane_b32 on gfx11/gfx12).
        float kd = 0.0f, vd = 0.0f;
        if (t == 0) {
            kd = sanitize_finite(f32_from_f16(kvq4_load_u16<NT_STREAM>(&k_blk->d)));
            vd = sanitize_finite(f32_from_f16(kvq4_load_u16<NT_STREAM>(&v_blk->d)));
        }
        kd = kvq4_bcast_lane0_f32(kd);
        vd = kvq4_bcast_lane0_f32(vd);
        const uint8_t k_byte = kvq4_load_u8<NT_STREAM>(&k_blk->qs[j]);
        const uint8_t v_byte = kvq4_load_u8<NT_STREAM>(&v_blk->qs[j]);
        const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
        const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
        k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
        v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
    }
}

__device__ __forceinline__ uint32_t q4_pair_to_f16x2_lo(uint16_t w, float d) {
    const int q0 = (int) (w & 0x0Fu) - 8;
    const int q1 = (int) ((w >> 8) & 0x0Fu) - 8;
    return (uint32_t) f16_from_f32((float) q0 * d) | ((uint32_t) f16_from_f32((float) q1 * d) << 16);
}

__device__ __forceinline__ uint32_t q4_pair_to_f16x2_hi(uint16_t w, float d) {
    const int q0 = (int) ((w >> 4) & 0x0Fu) - 8;
    const int q1 = (int) ((w >> 12) & 0x0Fu) - 8;
    return (uint32_t) f16_from_f32((float) q0 * d) | ((uint32_t) f16_from_f32((float) q1 * d) << 16);
}

__device__ __forceinline__ uint32_t tq4_pair_to_f16x2_lo(uint16_t w, float eff_d) {
    const uint8_t c0 = (uint8_t) (w & 0x0Fu);
    const uint8_t c1 = (uint8_t) ((w >> 8) & 0x0Fu);
    return (uint32_t) f16_from_f32((float) octave_gfx1101::lut4_val(c0) * eff_d) |
           ((uint32_t) f16_from_f32((float) octave_gfx1101::lut4_val(c1) * eff_d) << 16);
}

__device__ __forceinline__ uint32_t tq4_pair_to_f16x2_hi(uint16_t w, float eff_d) {
    const uint8_t c0 = (uint8_t) ((w >> 4) & 0x0Fu);
    const uint8_t c1 = (uint8_t) ((w >> 12) & 0x0Fu);
    return (uint32_t) f16_from_f32((float) octave_gfx1101::lut4_val(c0) * eff_d) |
           ((uint32_t) f16_from_f32((float) octave_gfx1101::lut4_val(c1) * eff_d) << 16);
}

// Wave 2 Lane 6: Vectorized Q4 gather (2 threads per block_q4_0 -> 16 blocks per Wave32).
// Each thread unpacks 8 bytes (4x uint16_t) into two 128-bit uint4 FP16 stores (global_store_b128).
// Uses temporal __ldg for hot window (<= 52 MiB MALL) and __builtin_nontemporal_load for cold sweeps.
template <bool NT_STREAM = false>
__global__ void STRATA_KVQ4_LB(256, 2)
kv_gather_q4_vec_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                        const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                        uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch, bool use_tq4_v) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                             // 8
    const int bytes_per_head = blocks_per_head * (int) sizeof(block_q4_0);    // 144
    const long long total_halves = n_ids * kv_heads * blocks_per_head * 2LL;
    const long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_halves) return;

    const int half = (int) (idx & 1LL);  // 0 = qs[0..7], 1 = qs[8..15]
    const long long blk_idx = idx >> 1;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    // Each block_q4_0 outputs 32 FP16 = 4 uint4s: [0]=0..7, [1]=8..15, [2]=16..23, [3]=24..31.
    const long long dst_u4_base = (((id * kv_heads + h) * head_dim) + b * QK4_0) >> 3;
    const long long dst_lo = dst_u4_base + half;
    const long long dst_hi = dst_u4_base + 2 + half;

    const int cell = __ldg(ids + id);
    const int c_pg = (page_size == 4) ? (cell >> 2) : (cell / page_size);
    const int c_off = (page_size == 4) ? (cell & 3) : (cell % page_size);
    const long long page = (cell >= 0) ? (long long) __ldg(table + c_pg) : -1LL;
    if (page < 0) {
        const uint4 zero4 = {0u, 0u, 0u, 0u};
        reinterpret_cast<uint4*>(k_scratch)[dst_lo] = zero4;
        reinterpret_cast<uint4*>(k_scratch)[dst_hi] = zero4;
        reinterpret_cast<uint4*>(v_scratch)[dst_lo] = zero4;
        reinterpret_cast<uint4*>(v_scratch)[dst_hi] = zero4;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + c_off;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const uint16_t* v_qs16 = reinterpret_cast<const uint16_t*>(v_blk->qs) + half * 4;
    const uint16_t vw0 = kvq4_load_u16<NT_STREAM>(v_qs16 + 0);
    const uint16_t vw1 = kvq4_load_u16<NT_STREAM>(v_qs16 + 1);
    const uint16_t vw2 = kvq4_load_u16<NT_STREAM>(v_qs16 + 2);
    const uint16_t vw3 = kvq4_load_u16<NT_STREAM>(v_qs16 + 3);
    const float vd = sanitize_finite(f32_from_f16(kvq4_load_u16<NT_STREAM>(&v_blk->d)));

    if (use_tq4_v) {
        const float eff_vd = vd * (1.0f / octave_gfx1101::kLutOne);
        const uint4 vlo = {tq4_pair_to_f16x2_lo(vw0, eff_vd), tq4_pair_to_f16x2_lo(vw1, eff_vd),
                           tq4_pair_to_f16x2_lo(vw2, eff_vd), tq4_pair_to_f16x2_lo(vw3, eff_vd)};
        const uint4 vhi = {tq4_pair_to_f16x2_hi(vw0, eff_vd), tq4_pair_to_f16x2_hi(vw1, eff_vd),
                           tq4_pair_to_f16x2_hi(vw2, eff_vd), tq4_pair_to_f16x2_hi(vw3, eff_vd)};
        reinterpret_cast<uint4*>(k_scratch)[dst_lo] = vlo;
        reinterpret_cast<uint4*>(k_scratch)[dst_hi] = vhi;
        reinterpret_cast<uint4*>(v_scratch)[dst_lo] = vlo;
        reinterpret_cast<uint4*>(v_scratch)[dst_hi] = vhi;
    } else {
        const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
        const uint16_t* k_qs16 = reinterpret_cast<const uint16_t*>(k_blk->qs) + half * 4;
        const uint16_t kw0 = kvq4_load_u16<NT_STREAM>(k_qs16 + 0);
        const uint16_t kw1 = kvq4_load_u16<NT_STREAM>(k_qs16 + 1);
        const uint16_t kw2 = kvq4_load_u16<NT_STREAM>(k_qs16 + 2);
        const uint16_t kw3 = kvq4_load_u16<NT_STREAM>(k_qs16 + 3);
        const float kd = sanitize_finite(f32_from_f16(kvq4_load_u16<NT_STREAM>(&k_blk->d)));

        const uint4 klo = {q4_pair_to_f16x2_lo(kw0, kd), q4_pair_to_f16x2_lo(kw1, kd),
                           q4_pair_to_f16x2_lo(kw2, kd), q4_pair_to_f16x2_lo(kw3, kd)};
        const uint4 khi = {q4_pair_to_f16x2_hi(kw0, kd), q4_pair_to_f16x2_hi(kw1, kd),
                           q4_pair_to_f16x2_hi(kw2, kd), q4_pair_to_f16x2_hi(kw3, kd)};
        const uint4 vlo = {q4_pair_to_f16x2_lo(vw0, vd), q4_pair_to_f16x2_lo(vw1, vd),
                           q4_pair_to_f16x2_lo(vw2, vd), q4_pair_to_f16x2_lo(vw3, vd)};
        const uint4 vhi = {q4_pair_to_f16x2_hi(vw0, vd), q4_pair_to_f16x2_hi(vw1, vd),
                           q4_pair_to_f16x2_hi(vw2, vd), q4_pair_to_f16x2_hi(vw3, vd)};
        reinterpret_cast<uint4*>(k_scratch)[dst_lo] = klo;
        reinterpret_cast<uint4*>(k_scratch)[dst_hi] = khi;
        reinterpret_cast<uint4*>(v_scratch)[dst_lo] = vlo;
        reinterpret_cast<uint4*>(v_scratch)[dst_hi] = vhi;
    }
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size), n_head_kv/page_size > 0\n",
                     what);
        std::exit(1);
    }
}

bool can_append_q4_x4(const float* kcur, const float* vcur, const uint8_t* k_q4, const uint8_t* v_q4,
                      const KvHostPools* host, const KvHostPools* stage = nullptr) noexcept {
    if ((reinterpret_cast<uintptr_t>(kcur) & 15u) != 0u) return false;
    if (vcur != nullptr && (reinterpret_cast<uintptr_t>(vcur) & 15u) != 0u) return false;
    if (k_q4 != nullptr && (reinterpret_cast<uintptr_t>(k_q4) & 1u) != 0u) return false;
    if (v_q4 != nullptr && (reinterpret_cast<uintptr_t>(v_q4) & 1u) != 0u) return false;
    if (host != nullptr) {
        if (host->k_q4 != nullptr && (reinterpret_cast<uintptr_t>(host->k_q4) & 1u) != 0u) return false;
        if (host->v_q4 != nullptr && (reinterpret_cast<uintptr_t>(host->v_q4) & 1u) != 0u) return false;
    }
    if (stage != nullptr) {
        if (stage->k_q4 != nullptr && (reinterpret_cast<uintptr_t>(stage->k_q4) & 1u) != 0u) return false;
        if (stage->v_q4 != nullptr && (reinterpret_cast<uintptr_t>(stage->v_q4) & 1u) != 0u) return false;
    }
    return true;
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const bool v_only = (v_q4 != nullptr && v_q4 == k_q4 && vcur == kcur);
    const int planes = (v_q4 == nullptr || v_only) ? 1 : 2;
    if ((int64_t) n_steps * planes > 65535) {
        std::fprintf(stderr, "kv_append_q4: n_steps * planes (%lld) exceeds 65535 grid.z limit\n",
                     (long long) ((int64_t) n_steps * planes));
        std::exit(1);
    }
    const bool use_tq4 = v_only && kv_v_tq4_enabled();
    if (kvq4_gfx11_bandwidth_opt_enabled() && can_append_q4_x4(kcur, vcur, k_q4, v_q4, host)) {
        const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / (4 * QK4_0)), (unsigned) (n_steps * planes));
        kv_append_q4_x4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_q4, v_q4, page_table, step, step_stride, planes, v_only, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, host ? *host : KvHostPools{}, use_tq4);
        check("kv_append_q4_x4 launch");
        return;
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
    kv_append_q4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, v_only, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, use_tq4);
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    const bool v_only = (v_q4 != nullptr && v_q4 == k_q4 && V == K);
    const bool use_tq4 = v_only && kv_v_tq4_enabled();
    const int end_plane = (v_q4 == nullptr) ? 1 : 2;
    if (kvq4_gfx11_bandwidth_opt_enabled() && can_append_q4_x4(K, V, k_q4, v_q4, host, stage)) {
        const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / (4 * QK4_0)));
        for (int is_v = v_only ? 1 : 0; is_v < end_plane; ++is_v)
            kv_append_q4_batch_x4_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                              (int) s.head_dim, (int) s.page_size, is_v, h, st, use_tq4);
        check("kv_append_q4 batch x4 launch");
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    for (int is_v = v_only ? 1 : 0; is_v < end_plane; ++is_v)
        kv_append_q4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st, use_tq4);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_256(s, "kv_gather_q4");
    if (!k_q4 || !page_table || !ids || !step || !k_scratch || !v_scratch) {
        std::fprintf(stderr, "kv_gather_q4: null pointer\n");
        std::exit(1);
    }
    const bool use_tq4_v = (v_q4 != nullptr && v_q4 == k_q4) && kv_v_tq4_enabled();
    const uint64_t bytes_per_cell = (use_tq4_v ? 1ULL : 2ULL) * kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t kv_bytes = estimate_kv_working_set_bytes(1, max_ids, s.n_head_kv, bytes_per_cell);
    const bool nt_stream = kv_q4_nt_stream_on(kv_bytes);
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;

    const bool scratch_align16 =
        (((reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 15u) == 0u);
    const bool pool_align2 =
        (((reinterpret_cast<uintptr_t>(k_q4) | reinterpret_cast<uintptr_t>(v_q4)) & 1u) == 0u);
    if (kvq4_gfx11_bandwidth_opt_enabled() && scratch_align16 && pool_align2) {
        const int64_t total_halves = total_blocks * 2LL;
        const unsigned vec_blocks = (unsigned) ((total_halves + 255LL) / 256LL);
        (nt_stream ? kv_gather_q4_vec_kernel<true> : kv_gather_q4_vec_kernel<false>)<<<vec_blocks, 256, 0, (cudaStream_t) stream>>>(
            k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
            v_scratch, use_tq4_v);
        check("kv_gather_q4 vec launch");
        return;
    }

    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    (nt_stream ? kv_gather_q4_kernel<true> : kv_gather_q4_kernel<false>)<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch, use_tq4_v);
    check("kv_gather_q4 launch");
}

}  // namespace strata::kernels
