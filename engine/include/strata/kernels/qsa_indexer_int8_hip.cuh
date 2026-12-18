// engine/include/strata/kernels/qsa_indexer_int8_hip.cuh (Wave U7)
// Opt-in default-OFF (`STRATA_QSA_INDEXER_INT8=1`) ROCm/HIP Wave32 device kernels for
// QSA 4-head INT8 pooled indexer block scoring + FP16-scale error-bound enclosure `[sc - eps, sc + eps]`
// + Pass-2 exact FP32 candidate rescore, tuned for AMD RDNA3 `gfx1101` (RX 7800 XT).
//
// Architecture notes (`gfx1101`, Wave32, 60 CUs / 30 WGPs, 16 GiB GDDR6, Safe HIP Cap = 14848 MiB):
//   - `kIdxDim = 128`, `kIdxHeads = 4`, `QsaIdxBlockInt8Fp16` = 130 bytes/block (2-byte aligned).
//   - 1 Wave32 (32 lanes) maps 1:1 to 1 pooled indexer block: each lane owns 4 contiguous `int8_t`
//     elements (`d = lane * 4 .. lane * 4 + 3`, 32 * 4 = 128), loaded via align-2-safe packed reads.
//   - 4-head INT8 dot products execute via `__builtin_amdgcn_sudot4` (gfx11/12 `v_dot4_i32_iu8`) /
//     `__builtin_amdgcn_sdot4` (gfx103x `v_dot4_i32_i8`) and reduce across Wave32 using
//     `__shfl_xor_sync(0xffffffffu, ...)`.
//   - Rigorous error-bound enclosure `[sc - eps, sc + eps]`:
//       |S_fp32(b) - S_int8(b)| <= (q_err_coeff + 0.5 * sum_h(q_scale[h]) * ||k_q||_1) * s_k * 1.001
//                                  + 1e-5 * (1 + |sc|)
//     Non-finite query or block scale (`+Inf` sentinel `0x7C00u`) emits `eps = +Inf`, `lb = -Inf`,
//     `ub = +Inf`, forcing Pass-2 exact FP32 rescore (Delta-KLD = 0).
//   - Strictly header-only, opt-in default OFF (`STRATA_QSA_INDEXER_INT8=1`).
#pragma once

#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa_indexer_int8.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "strata/core/hip_wave32_primitives.cuh"

namespace strata {
namespace kernels {
namespace qsa_idx8 {
namespace hip {

// Wave32 execution geometry for gfx1101 (RX 7800 XT)
inline constexpr int      kWave32Size           = 32;
inline constexpr uint32_t kWave32FullMask       = 0xffffffffu;
inline constexpr int      kDefaultWavesPerBlock = 8;   // 256 threads/workgroup
inline constexpr int      kElemsPerLane         = kIdxDim / kWave32Size;  // 4 elements/lane

static_assert(kIdxDim == kWave32Size * kElemsPerLane, "kIdxDim must be a multiple of Wave32 size");
static_assert(kIdxHeads == 4, "qsa_indexer_int8_hip.cuh expects 4 indexer heads");

// Runtime architecture gate matching gfx1101 (RX 7800 XT) and compatible discrete RDNA3/4 Wave32 parts.
inline bool qsa_indexer_int8_hip_arch_supported(const char* gcn_arch_name) noexcept {
    return gfx_arch_is(gcn_arch_name, "gfx1101") ||
           gfx_arch_is_discrete_rdna3(gcn_arch_name) ||
           gfx_arch_is_gfx12(gcn_arch_name);
}

// Opt-in default-OFF gate (`STRATA_QSA_INDEXER_INT8=1`) combined with config and architecture check.
inline bool qsa_indexer_int8_hip_should_run(const QsaIndexerInt8Config& cfg,
                                            const char* gcn_arch_name = "gfx1101") noexcept {
    return cfg.enabled && qsa_indexer_int8_hip_arch_supported(gcn_arch_name);
}

// Packed 4-head INT8 quantized query descriptor (536 bytes, fits cleanly in LDS / scalar cache).
struct alignas(16) QsaIdxQueryInt8 {
    int8_t q[kIdxHeads][kIdxDim];  // [4][128] symmetric INT8 query codes
    float  scale[kIdxHeads];       // per-head positive normal FP32 scale (or 0.0f / +Inf sentinel)
    float  q_err_coeff;            // exact `query_error_coeff(q_idx)` from `qsa_indexer_int8.hpp`
    float  q_scale_sum;            // sum_{h=0..3} scale[h] for dual-quantized L1 error term
};

// Launch geometry helper (1 Wave32 per block/candidate, capped to avoid oversized grids).
struct LaunchDims {
    uint32_t grid_x  = 0;
    uint32_t block_x = static_cast<uint32_t>(kWave32Size * kDefaultWavesPerBlock);
};

inline LaunchDims compute_wave32_launch_dims(int64_t n_items,
                                             int waves_per_block = kDefaultWavesPerBlock,
                                             uint32_t max_grid_x = 65535u) noexcept {
    LaunchDims dims;
    if (n_items <= 0) return dims;
    const int wpb = (waves_per_block > 0 && waves_per_block <= 16) ? waves_per_block : kDefaultWavesPerBlock;
    dims.block_x = static_cast<uint32_t>(wpb * kWave32Size);
    const int64_t blocks = (n_items - 1) / wpb + 1;
    dims.grid_x = (blocks > static_cast<int64_t>(max_grid_x)) ? max_grid_x : static_cast<uint32_t>(blocks);
    return dims;
}

// Host-side preparation of `QsaIdxQueryInt8` from FP32 `q_idx[4 * 128]`.
inline void prepare_query_int8_host(const float* q_idx, QsaIdxQueryInt8& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    if (q_idx == nullptr) {
        dst.q_err_coeff = std::numeric_limits<float>::infinity();
        dst.q_scale_sum = std::numeric_limits<float>::infinity();
        return;
    }

    dst.q_err_coeff = query_error_coeff(q_idx);
    if (!std::isfinite(dst.q_err_coeff)) {
        for (int h = 0; h < kIdxHeads; ++h) {
            dst.scale[h] = std::numeric_limits<float>::infinity();
        }
        dst.q_scale_sum = std::numeric_limits<float>::infinity();
        return;
    }

    double scale_sum = 0.0;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        bool has_nonfinite = false;
        const float max_abs = detail::scan_max_abs_128(qh, has_nonfinite);
        if (has_nonfinite) {
            dst.scale[h] = std::numeric_limits<float>::infinity();
            dst.q_err_coeff = std::numeric_limits<float>::infinity();
            dst.q_scale_sum = std::numeric_limits<float>::infinity();
            detail::zero_q_128(dst.q[h]);
            return;
        }
        if (!(max_abs > 0.0f)) {
            dst.scale[h] = 0.0f;
            detail::zero_q_128(dst.q[h]);
            continue;
        }
        float s = (max_abs / 127.0f) * (1.0f + 1e-6f);
        if (!std::isfinite(s)) {
            dst.scale[h] = std::numeric_limits<float>::infinity();
            dst.q_err_coeff = std::numeric_limits<float>::infinity();
            dst.q_scale_sum = std::numeric_limits<float>::infinity();
            detail::zero_q_128(dst.q[h]);
            return;
        }
        if (s < kFp32MinNormalScale) {
            s = kFp32MinNormalScale;
        }
        dst.scale[h] = s;
        scale_sum += static_cast<double>(s);
        detail::quantize_values_128(qh, 1.0f / s, dst.q[h]);
    }
    dst.q_scale_sum = static_cast<float>(scale_sum);
}

#if defined(__HIPCC__) || defined(__CUDACC__)

namespace device {

template <typename Dst, typename Src>
__device__ __forceinline__ Dst load_bits(const Src* src) noexcept {
    Dst v{};
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&v, src, sizeof(Dst));
#else
    std::memcpy(&v, src, sizeof(Dst));
#endif
    return v;
}

__device__ __forceinline__ float pos_inf_f32() noexcept {
    const uint32_t bits = 0x7f800000u;
    return load_bits<float>(&bits);
}

__device__ __forceinline__ float neg_inf_f32() noexcept {
    const uint32_t bits = 0xff800000u;
    return load_bits<float>(&bits);
}

__device__ __forceinline__ bool is_finite_f32(float x) noexcept {
    return (load_bits<uint32_t>(&x) & 0x7f800000u) != 0x7f800000u;
}

// Align-2-safe packed 4-byte INT8 load (required because `QsaIdxBlockInt8Fp16` is 130 bytes).
__device__ __forceinline__ int32_t load_i8x4_unaligned(const int8_t* ptr) noexcept {
    return load_bits<int32_t>(ptr);
}

// Signed 4-byte dot product: `c + sum_{i=0..3} int8(a[i]) * int8(b[i])`.
// On RDNA3 `gfx1101` (and gfx11/12), uses native `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`);
// on AMDGCN targets exposing `v_dot4_i32_i8`, uses `__builtin_amdgcn_sdot4`.
__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    int32_t sum = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t sa = static_cast<int32_t>(static_cast<int8_t>((ua >> (i * 8)) & 0xffu));
        const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((ub >> (i * 8)) & 0xffu));
        sum += sa * sb;
    }
    return sum;
#endif
}

// Sum of absolute values of 4 packed signed INT8 bytes (for exact per-block ||k_q||_1 enclosure).
__device__ __forceinline__ int32_t abs_sum_i8x4(int32_t packed) noexcept {
    const uint32_t u = static_cast<uint32_t>(packed);
    int32_t s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t v = static_cast<int32_t>(static_cast<int8_t>((u >> (i * 8)) & 0xffu));
        s += (v < 0) ? -v : v;
    }
    return s;
}

// Wave32 XOR-butterfly reductions using RDNA3 in-register DPP on HIP (zero LDS/swizzle fallback)
// and `__shfl_xor_sync(0xffffffffu, ...)` on CUDA.
template <int Offset>
__device__ __forceinline__ int32_t shfl_xor_w32(int32_t v) noexcept {
#if defined(__HIPCC__)
    return static_cast<int32_t>(::strata::core::wave32_shfl_xor_i32<Offset>(static_cast<int>(v)));
#else
    return __shfl_xor_sync(0xffffffffu, v, Offset);
#endif
}

template <int Offset>
__device__ __forceinline__ float shfl_xor_w32(float v) noexcept {
#if defined(__HIPCC__)
    return ::strata::core::wave32_shfl_xor_f32<Offset>(v);
#else
    return __shfl_xor_sync(0xffffffffu, v, Offset);
#endif
}

template <int Offset>
__device__ __forceinline__ uint32_t shfl_xor_w32(uint32_t v) noexcept {
#if defined(__HIPCC__)
    return static_cast<uint32_t>(::strata::core::wave32_shfl_xor_u32<Offset>(static_cast<unsigned int>(v)));
#else
    return __shfl_xor_sync(0xffffffffu, v, Offset);
#endif
}

__device__ __forceinline__ int32_t wave32_sum_i32(int32_t v) noexcept {
    v += shfl_xor_w32<16>(v);
    v += shfl_xor_w32<8>(v);
    v += shfl_xor_w32<4>(v);
    v += shfl_xor_w32<2>(v);
    v += shfl_xor_w32<1>(v);
    return v;
}

__device__ __forceinline__ float wave32_sum_f32(float v) noexcept {
    v += shfl_xor_w32<16>(v);
    v += shfl_xor_w32<8>(v);
    v += shfl_xor_w32<4>(v);
    v += shfl_xor_w32<2>(v);
    v += shfl_xor_w32<1>(v);
    return v;
}

__device__ __forceinline__ float wave32_max_f32(float v) noexcept {
    float other = shfl_xor_w32<16>(v); v = (other > v) ? other : v;
    other = shfl_xor_w32<8>(v);        v = (other > v) ? other : v;
    other = shfl_xor_w32<4>(v);        v = (other > v) ? other : v;
    other = shfl_xor_w32<2>(v);        v = (other > v) ? other : v;
    other = shfl_xor_w32<1>(v);        v = (other > v) ? other : v;
    return v;
}

__device__ __forceinline__ uint32_t wave32_or_u32(uint32_t v) noexcept {
    v |= shfl_xor_w32<16>(v);
    v |= shfl_xor_w32<8>(v);
    v |= shfl_xor_w32<4>(v);
    v |= shfl_xor_w32<2>(v);
    v |= shfl_xor_w32<1>(v);
    return v;
}

}  // namespace device

// ============================================================================
// Kernel 0: On-device quantization of [n_blocks, 128] FP32 pooled indexer keys
//           into packed `QsaIdxBlockInt8Fp16` (130 B/block, ceiling-rounded FP16 scale).
//           1 Wave32 per block (lane `l` processes elements `4*l .. 4*l+3`).
// ============================================================================
static __global__ void qsa_idx8_quantize_blocks_fp16_kernel(const float* __restrict__ pooled_fp32,
                                                     int64_t n_blocks,
                                                     QsaIdxBlockInt8Fp16* __restrict__ dst_blocks) {
    const int lane = static_cast<int>(threadIdx.x) & (kWave32Size - 1);
    const int wave_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int waves_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t global_wave = static_cast<int64_t>(blockIdx.x) * waves_per_blk + wave_in_blk;
    const int64_t stride_waves = static_cast<int64_t>(gridDim.x) * waves_per_blk;

    for (int64_t b = global_wave; b < n_blocks; b += stride_waves) {
        const float* src = pooled_fp32 + b * kIdxDim + lane * kElemsPerLane;
        float vals[kElemsPerLane];
        float local_max = 0.0f;
        uint32_t local_nonfin = 0u;

#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const float v = src[i];
            vals[i] = v;
            const bool fin = device::is_finite_f32(v);
            local_nonfin |= fin ? 0u : 1u;
            const float a = fin ? fabsf(v) : 0.0f;
            local_max = (a > local_max) ? a : local_max;
        }

        const uint32_t has_nonfin = device::wave32_or_u32(local_nonfin);
        const float max_abs = device::wave32_max_f32(local_max);

        QsaIdxBlockInt8Fp16& dst = dst_blocks[b];
        if (has_nonfin != 0u) {
            if (lane == 0) dst.scale_fp16 = kFp16PosInfBits;
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                dst.q[lane * kElemsPerLane + i] = 0;
            }
            continue;
        }
        if (!(max_abs > 0.0f)) {
            if (lane == 0) dst.scale_fp16 = 0u;
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                dst.q[lane * kElemsPerLane + i] = 0;
            }
            continue;
        }

        const uint16_t s16 = fp32_to_fp16_ceil_nonneg(max_abs / 127.0f);
        const float scale = fp16_to_fp32(s16);
        if (lane == 0) {
            dst.scale_fp16 = s16;
        }
        if (!device::is_finite_f32(scale) || !(scale > 0.0f)) {
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                dst.q[lane * kElemsPerLane + i] = 0;
            }
            continue;
        }

        const float inv_scale = 1.0f / scale;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const float x = vals[i] * inv_scale;
            const float clamped = (x > 127.0f) ? 127.0f : ((x < -127.0f) ? -127.0f : x);
            const int qv = static_cast<int>(clamped + (clamped >= 0.0f ? 0.5f : -0.5f));
            dst.q[lane * kElemsPerLane + i] = static_cast<int8_t>(qv);
        }
    }
}

// ============================================================================
// Kernel 1 (Pass 1): 4-Head INT8 Pooled Indexer Block Scoring + Error Enclosure `[sc - eps, sc + eps]`
//   - 1 Wave32 per pooled indexer block (`n_blocks`).
//   - Cooperative LDS cache of `QsaIdxQueryInt8` (536 B) shared across all waves in the workgroup.
//   - Computes 4-head INT8 dot products via `dp4a_s8` (`__builtin_amdgcn_sudot4` / `__builtin_amdgcn_sdot4`)
//     and reduces across Wave32 via `__shfl_xor_sync(0xffffffffu, ...)`.
//   - Computes rigorous error enclosure `[sc - eps, sc + eps]` with FP16-scale / non-finite handling.
// ============================================================================
template <typename Int8BlockT>
static __global__ void qsa_idx8_score_blocks_kernel(const Int8BlockT* __restrict__ pooled_int8,
                                             const QsaIdxQueryInt8* __restrict__ q_int8,
                                             int64_t n_blocks,
                                             float* __restrict__ out_scores,
                                             float* __restrict__ out_eps,
                                             float* __restrict__ out_lower,
                                             float* __restrict__ out_upper,
                                             uint32_t* __restrict__ out_order_keys) {
    __shared__ QsaIdxQueryInt8 s_q;

    // Cooperative load of 536-byte query struct into LDS (134 uint32_t words).
    const uint32_t* src_words = reinterpret_cast<const uint32_t*>(q_int8);
    uint32_t* dst_words = reinterpret_cast<uint32_t*>(&s_q);
    constexpr int kQueryWords = static_cast<int>((sizeof(QsaIdxQueryInt8) + sizeof(uint32_t) - 1) / sizeof(uint32_t));
    for (int i = static_cast<int>(threadIdx.x); i < kQueryWords; i += static_cast<int>(blockDim.x)) {
        dst_words[i] = src_words[i];
    }
    STRATA_HIP_LDS_BARRIER();

    const int lane = static_cast<int>(threadIdx.x) & (kWave32Size - 1);
    const int wave_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int waves_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t global_wave = static_cast<int64_t>(blockIdx.x) * waves_per_blk + wave_in_blk;
    const int64_t stride_waves = static_cast<int64_t>(gridDim.x) * waves_per_blk;

    // Preload each lane's 4-byte query words for all 4 heads into VGPRs (reused across grid-stride blocks).
    const int32_t q0_packed = reinterpret_cast<const int32_t*>(s_q.q[0])[lane];
    const int32_t q1_packed = reinterpret_cast<const int32_t*>(s_q.q[1])[lane];
    const int32_t q2_packed = reinterpret_cast<const int32_t*>(s_q.q[2])[lane];
    const int32_t q3_packed = reinterpret_cast<const int32_t*>(s_q.q[3])[lane];

    const float qs0 = s_q.scale[0];
    const float qs1 = s_q.scale[1];
    const float qs2 = s_q.scale[2];
    const float qs3 = s_q.scale[3];
    const float q_err_coeff = s_q.q_err_coeff;
    const float q_scale_sum = s_q.q_scale_sum;
    const bool  q_finite = device::is_finite_f32(q_err_coeff) && device::is_finite_f32(q_scale_sum);

    const float kPosInf = device::pos_inf_f32();
    const float kNegInf = device::neg_inf_f32();

    for (int64_t b = global_wave; b < n_blocks; b += stride_waves) {
        const Int8BlockT& blk = pooled_int8[b];
        const float s_k = block_scale(blk);

        // Non-finite or negative block scale or non-finite query -> +Inf enclosure forces Pass-2 exact rescore.
        if (!q_finite || !device::is_finite_f32(s_k) || s_k < 0.0f) {
            if (lane == 0) {
                if (out_scores != nullptr)     out_scores[b] = 0.0f;
                if (out_eps != nullptr)        out_eps[b] = kPosInf;
                if (out_lower != nullptr)      out_lower[b] = kNegInf;
                if (out_upper != nullptr)      out_upper[b] = kPosInf;
                if (out_order_keys != nullptr) out_order_keys[b] = 0u;
            }
            continue;
        }

        if (!(s_k > 0.0f)) {
            if (lane == 0) {
                const float eps0 = 1e-5f;
                if (out_scores != nullptr)     out_scores[b] = 0.0f;
                if (out_eps != nullptr)        out_eps[b] = eps0;
                if (out_lower != nullptr)      out_lower[b] = -eps0;
                if (out_upper != nullptr)      out_upper[b] = eps0;
                if (out_order_keys != nullptr) out_order_keys[b] = order_key_f32(0.0f);
            }
            continue;
        }

        const int32_t k_packed = device::load_i8x4_unaligned(blk.q + lane * kElemsPerLane);

        const int32_t p0 = device::dp4a_s8(q0_packed, k_packed, 0);
        const int32_t p1 = device::dp4a_s8(q1_packed, k_packed, 0);
        const int32_t p2 = device::dp4a_s8(q2_packed, k_packed, 0);
        const int32_t p3 = device::dp4a_s8(q3_packed, k_packed, 0);
        const int32_t k_l1_lane = device::abs_sum_i8x4(k_packed);

        const int32_t acc0 = device::wave32_sum_i32(p0);
        const int32_t acc1 = device::wave32_sum_i32(p1);
        const int32_t acc2 = device::wave32_sum_i32(p2);
        const int32_t acc3 = device::wave32_sum_i32(p3);
        const int32_t k_l1 = device::wave32_sum_i32(k_l1_lane);

        if (lane == 0) {
            const float d0 = static_cast<float>(acc0) * (qs0 * s_k);
            const float d1 = static_cast<float>(acc1) * (qs1 * s_k);
            const float d2 = static_cast<float>(acc2) * (qs2 * s_k);
            const float d3 = static_cast<float>(acc3) * (qs3 * s_k);

            const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            const float dual_coeff = q_err_coeff + 0.5f * q_scale_sum * static_cast<float>(k_l1);
            const float eps = dual_coeff * s_k * 1.001f + 1e-5f * (1.0f + fabsf(sc));

            const float raw_lb = sc - eps;
            const float raw_ub = sc + eps;
            const float lb = device::is_finite_f32(raw_lb) ? raw_lb : kNegInf;
            const float ub = device::is_finite_f32(raw_ub) ? raw_ub : kPosInf;

            if (out_scores != nullptr)     out_scores[b] = sc;
            if (out_eps != nullptr)        out_eps[b] = eps;
            if (out_lower != nullptr)      out_lower[b] = lb;
            if (out_upper != nullptr)      out_upper[b] = ub;
            if (out_order_keys != nullptr) out_order_keys[b] = order_key_f32(sc);
        }
    }
}

// ============================================================================
// Kernel 2: Rigorous Error-Bound Enclosure Candidate Filter
//   Emits all blocks `b` whose upper bound `ub = sc[b] + eps[b]` satisfies `!isfinite(ub) || ub >= t_lb`
//   (where `t_lb` is the K-th largest lower bound `sc - eps`).
// ============================================================================
static __global__ void qsa_idx8_filter_candidates_kernel(const float* __restrict__ upper_bounds,
                                                  int64_t n_blocks,
                                                  float t_lb,
                                                  const uint8_t* __restrict__ already_selected,
                                                  int32_t* __restrict__ out_candidate_ids,
                                                  int32_t* __restrict__ io_candidate_count,
                                                  int32_t max_candidates) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t b = idx; b < n_blocks; b += stride) {
        if (already_selected != nullptr && already_selected[b] != 0u) continue;
        const float ub = upper_bounds[b];
        if (!device::is_finite_f32(ub) || ub >= t_lb) {
            const int32_t slot = atomicAdd(io_candidate_count, 1);
            if (slot >= 0 && slot < max_candidates) {
                out_candidate_ids[slot] = static_cast<int32_t>(b);
            }
        }
    }
}

// ============================================================================
// Kernel 3 (Pass 2): Exact FP32 Candidate Rescore Kernel
//   - Rescores ONLY the `n_candidates` blocks listed in `candidate_ids[0..n_candidates-1]`
//     in exact FP32: `sum_{h=0..3} max(0, dot(q_idx[h], pooled_fp32[block_id]))`.
//   - 1 Wave32 per candidate; each lane accumulates 4 elements (`d = lane*4 .. lane*4+3`)
//     for all 4 heads and reduces via Wave32 `__shfl_xor_sync(0xffffffffu, ...)`.
// ============================================================================
static __global__ void qsa_idx8_rescore_candidates_fp32_kernel(const float* __restrict__ pooled_fp32_exact,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ candidate_ids,
                                                        int64_t n_candidates,
                                                        int64_t n_blocks,
                                                        float* __restrict__ out_scores,
                                                        uint32_t* __restrict__ out_order_keys) {
    __shared__ alignas(16) float s_q[kIdxHeads][kIdxDim];

    // Cooperative load of 4 x 128 FP32 query (2048 bytes) into LDS.
    const int total_q = kIdxHeads * kIdxDim;
    for (int i = static_cast<int>(threadIdx.x); i < total_q; i += static_cast<int>(blockDim.x)) {
        s_q[i >> 7][i & (kIdxDim - 1)] = q_idx[i];
    }
    STRATA_HIP_LDS_BARRIER();

    const int lane = static_cast<int>(threadIdx.x) & (kWave32Size - 1);
    const int wave_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int waves_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t global_wave = static_cast<int64_t>(blockIdx.x) * waves_per_blk + wave_in_blk;
    const int64_t stride_waves = static_cast<int64_t>(gridDim.x) * waves_per_blk;

    const int base_d = lane * kElemsPerLane;
    float q0[kElemsPerLane], q1[kElemsPerLane], q2[kElemsPerLane], q3[kElemsPerLane];
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        q0[i] = s_q[0][base_d + i];
        q1[i] = s_q[1][base_d + i];
        q2[i] = s_q[2][base_d + i];
        q3[i] = s_q[3][base_d + i];
    }

    for (int64_t c = global_wave; c < n_candidates; c += stride_waves) {
        const int32_t blk_id = candidate_ids[c];
        if (blk_id < 0 || static_cast<int64_t>(blk_id) >= n_blocks) {
            if (lane == 0) {
                if (out_scores != nullptr)     out_scores[c] = 0.0f;
                if (out_order_keys != nullptr) out_order_keys[c] = 0u;
            }
            continue;
        }

        const float4 kv4 = *reinterpret_cast<const float4*>(
            pooled_fp32_exact + static_cast<int64_t>(blk_id) * kIdxDim + base_d);
        const float kv_arr[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;
        float d3 = 0.0f;

#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const float kv = kv_arr[i];
            d0 += q0[i] * kv;
            d1 += q1[i] * kv;
            d2 += q2[i] * kv;
            d3 += q3[i] * kv;
        }

        d0 = device::wave32_sum_f32(d0);
        d1 = device::wave32_sum_f32(d1);
        d2 = device::wave32_sum_f32(d2);
        d3 = device::wave32_sum_f32(d3);

        if (lane == 0) {
            const float sc = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                             (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            if (out_scores != nullptr)     out_scores[c] = sc;
            if (out_order_keys != nullptr) out_order_keys[c] = order_key_f32(sc);
        }
    }
}

// ============================================================================
// Opt-in Default-OFF Host Launch Wrappers
//   Return `false` without launching when `!cfg.enabled` (default OFF).
// ============================================================================
#if defined(__HIPCC__)
using StreamT = hipStream_t;
#else
using StreamT = cudaStream_t;
#endif

inline bool launch_qsa_idx8_quantize_blocks_fp16(const QsaIndexerInt8Config& cfg,
                                                 const float* d_pooled_fp32,
                                                 int64_t n_blocks,
                                                 QsaIdxBlockInt8Fp16* d_dst_blocks,
                                                 StreamT stream = nullptr) {
    if (!cfg.enabled || n_blocks <= 0 || d_pooled_fp32 == nullptr || d_dst_blocks == nullptr) {
        return false;
    }
    const LaunchDims dims = compute_wave32_launch_dims(n_blocks);
    qsa_idx8_quantize_blocks_fp16_kernel<<<dim3(dims.grid_x), dim3(dims.block_x), 0, stream>>>(
        d_pooled_fp32, n_blocks, d_dst_blocks);
    return true;
}

template <typename Int8BlockT>
inline bool launch_qsa_idx8_score_blocks(const QsaIndexerInt8Config& cfg,
                                         const Int8BlockT* d_pooled_int8,
                                         const QsaIdxQueryInt8* d_q_int8,
                                         int64_t n_blocks,
                                         float* d_out_scores,
                                         float* d_out_eps,
                                         float* d_out_lower,
                                         float* d_out_upper,
                                         uint32_t* d_out_order_keys,
                                         StreamT stream = nullptr) {
    if (!cfg.enabled || n_blocks <= 0 || d_pooled_int8 == nullptr || d_q_int8 == nullptr) {
        return false;
    }
    const LaunchDims dims = compute_wave32_launch_dims(n_blocks);
    qsa_idx8_score_blocks_kernel<Int8BlockT><<<dim3(dims.grid_x), dim3(dims.block_x), 0, stream>>>(
        d_pooled_int8, d_q_int8, n_blocks,
        d_out_scores, d_out_eps, d_out_lower, d_out_upper, d_out_order_keys);
    return true;
}

inline bool launch_qsa_idx8_filter_candidates(const QsaIndexerInt8Config& cfg,
                                              const float* d_upper_bounds,
                                              int64_t n_blocks,
                                              float t_lb,
                                              const uint8_t* d_already_selected,
                                              int32_t* d_out_candidate_ids,
                                              int32_t* d_io_candidate_count,
                                              int32_t max_candidates,
                                              StreamT stream = nullptr) {
    if (!cfg.enabled || n_blocks <= 0 || max_candidates <= 0 ||
        d_upper_bounds == nullptr || d_out_candidate_ids == nullptr || d_io_candidate_count == nullptr) {
        return false;
    }
    constexpr uint32_t kThreads = 256u;
    const int64_t blocks = (n_blocks - 1) / kThreads + 1;
    const uint32_t grid_x = (blocks > 65535) ? 65535u : static_cast<uint32_t>(blocks);
    qsa_idx8_filter_candidates_kernel<<<dim3(grid_x), dim3(kThreads), 0, stream>>>(
        d_upper_bounds, n_blocks, t_lb, d_already_selected,
        d_out_candidate_ids, d_io_candidate_count, max_candidates);
    return true;
}

inline bool launch_qsa_idx8_rescore_candidates_fp32(const QsaIndexerInt8Config& cfg,
                                                    const float* d_pooled_fp32_exact,
                                                    const float* d_q_idx,
                                                    const int32_t* d_candidate_ids,
                                                    int64_t n_candidates,
                                                    int64_t n_blocks,
                                                    float* d_out_scores,
                                                    uint32_t* d_out_order_keys,
                                                    StreamT stream = nullptr) {
    if (!cfg.enabled || n_candidates <= 0 || n_blocks <= 0 ||
        d_pooled_fp32_exact == nullptr || d_q_idx == nullptr || d_candidate_ids == nullptr) {
        return false;
    }
    const LaunchDims dims = compute_wave32_launch_dims(n_candidates);
    qsa_idx8_rescore_candidates_fp32_kernel<<<dim3(dims.grid_x), dim3(dims.block_x), 0, stream>>>(
        d_pooled_fp32_exact, d_q_idx, d_candidate_ids, n_candidates, n_blocks,
        d_out_scores, d_out_order_keys);
    return true;
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace hip
}  // namespace qsa_idx8
}  // namespace kernels
}  // namespace strata
