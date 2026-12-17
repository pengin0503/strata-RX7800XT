#ifndef STRATA_KERNELS_TURBOQUANT_KV_HPP
#define STRATA_KERNELS_TURBOQUANT_KV_HPP
// engine/include/strata/kernels/turboquant_kv.hpp
// PR #14 Package E2 + R47 Stream D: TurboQuant 3.5-bit KV Cache Compression
// Target: Qwen4-35B-A3B (10 QSA layers, 2 KV heads, head_dim = 256) on single RX 7800 XT (gfx1101)
//
// Ported RDNA3 Wave32 Register-Butterfly FWHT (Stages 0..4 via safe Wave32 DPP bound_ctrl=true
// & __shfl_xor; Stages 5..7 via 16B-aligned __shared__ with zero LDS bank conflicts).
// Strictly opt-in (default OFF via STRATA_TURBOQUANT_KV=1), zero `ink_*` modifications.

#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_TQ_HD __host__ __device__
#define STRATA_TQ_DEV __device__ __forceinline__
#else
#define STRATA_TQ_HD
#define STRATA_TQ_DEV inline
#endif

namespace strata {
namespace kernels {
namespace turboquant {

// -----------------------------------------------------------------------------
// Opt-in runtime toggle (default OFF, wired to strata::common)
// -----------------------------------------------------------------------------
inline bool turboquant_kv_enabled(const char* env_override = nullptr) noexcept {
    const char* env = (env_override != nullptr)
                          ? env_override
                          : strata::common::default_env_lookup("STRATA_TURBOQUANT_KV");
    return strata::common::is_exact_one(env);
}

struct TurboQuantConfig {
    bool enabled = false;
    int k_mse_bits = 3;
    int k_qjl_bits = 1;
    int v_mse_bits = 3;
    int sink_tokens = 4;    // optional FP16 BOS attention-sink protection
    int local_window = 64;  // optional FP16 recent local window
};

inline TurboQuantConfig turboquant_config_from_env() noexcept {
    TurboQuantConfig cfg;
    cfg.enabled = turboquant_kv_enabled();
    return cfg;
}

// -----------------------------------------------------------------------------
// Architecture & Capacity Constants (Qwen4-35B-A3B / RX 7800 XT gfx1101)
// -----------------------------------------------------------------------------
constexpr int kHeadDim = 256;
constexpr int kWave32Size = 32;
constexpr int kLdsBanks = 32;
constexpr int kQwen4QsaLayers = 10;
constexpr int kQwen4KvHeads = 2;
constexpr uint64_t kContext1M = 1048576ULL;
constexpr uint64_t kRx7800XtSafeHipCapMiB = strata::common::kWin11WddmVramCapMiB;

constexpr size_t kKeyPackedCodeBytes = (static_cast<size_t>(kHeadDim) * 3u) / 8u;  // 96 B
constexpr size_t kKeyQjlSignBytes = static_cast<size_t>(kHeadDim) / 8u;            // 32 B
constexpr size_t kKeyMetaBytes = 4u;                                               // 2 x fp16 (k_norm, r_norm)
constexpr size_t kKeyBytesPerTokenHead = kKeyPackedCodeBytes + kKeyQjlSignBytes + kKeyMetaBytes;  // 132 B

constexpr size_t kValPackedCodeBytes = (static_cast<size_t>(kHeadDim) * 3u) / 8u;  // 96 B
constexpr size_t kValMetaBytes = 2u;                                               // 1 x fp16 (v_norm)
constexpr size_t kValBytesPerTokenHead = kValPackedCodeBytes + kValMetaBytes;      // 98 B

constexpr size_t kKvBytesPerTokenHead = kKeyBytesPerTokenHead + kValBytesPerTokenHead;  // 230 B

constexpr double kEffectiveBitsPerDim =
    static_cast<double>(kKvBytesPerTokenHead * 8u) / static_cast<double>(2 * kHeadDim);  // 3.59375 bits/dim

constexpr uint64_t total_kv_vram_bytes(
    uint64_t seq_len,
    int num_qsa_layers = kQwen4QsaLayers,
    int num_kv_heads = kQwen4KvHeads) noexcept {
    return seq_len * static_cast<uint64_t>(num_qsa_layers) *
           static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(kKvBytesPerTokenHead);
}

constexpr double total_kv_vram_gib(
    uint64_t seq_len,
    int num_qsa_layers = kQwen4QsaLayers,
    int num_kv_heads = kQwen4KvHeads) noexcept {
    return static_cast<double>(total_kv_vram_bytes(seq_len, num_qsa_layers, num_kv_heads)) /
           static_cast<double>(1024ULL * 1024ULL * 1024ULL);
}

constexpr double kQwen41mKvVramGiB = total_kv_vram_gib(kContext1M, kQwen4QsaLayers, kQwen4KvHeads);

// Exact 3-bit (8-level) Gaussian Lloyd-Max Scalar Quantizer (Max 1960)
constexpr float kLloydMax3Centroids[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};
constexpr float kLloydMax3Thresholds[7] = {
    -1.7479510f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479510f
};

constexpr float kSqrtPiOver2 = 1.25331413731550025f;
constexpr float kInvSqrtHeadDim = 0.0625f;  // 1.0f / sqrt(256.0f)
constexpr float kSqrtHeadDim = 16.0f;       // sqrt(256.0f)

constexpr uint32_t kRotSeed1 = 0x5451314Bu;  // "TQ1K"
constexpr uint32_t kRotSeed2 = 0x5451324Bu;  // "TQ2K"
constexpr uint32_t kQjlSeed1 = 0x514A4C31u;  // "QJL1"
constexpr uint32_t kQjlSeed2 = 0x514A4C32u;  // "QJL2"

// -----------------------------------------------------------------------------
// Compact IEEE 754 binary16 (fp16) conversion helpers (device-compatible)
// -----------------------------------------------------------------------------
STRATA_TQ_HD inline uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255u) return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (unbiased < -24) return static_cast<uint16_t>(sign);
    if (unbiased < -14) {
        const uint32_t full_mant = mant | 0x00800000u;
        const int shift = -14 - unbiased + 13;
        return static_cast<uint16_t>(sign | (((full_mant + (1u << (shift - 1))) >> shift) & 0x03FFu));
    }
    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t rounded_mant = mant + 0x00001000u;
    if (rounded_mant & 0x00800000u) {
        const uint32_t next_exp = h_exp + 1u;
        return (next_exp >= 31u) ? static_cast<uint16_t>(sign | 0x7BFFu)
                                 : static_cast<uint16_t>(sign | (next_exp << 10));
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | (rounded_mant >> 13));
}

STRATA_TQ_HD inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// -----------------------------------------------------------------------------
// Deterministic Orthogonal Randomized Walsh-Hadamard Transform (RWHT, dim = 256)
// -----------------------------------------------------------------------------
STRATA_TQ_HD inline float det_sign(uint32_t seed, int idx) noexcept {
    uint32_t x = seed ^ (static_cast<uint32_t>(idx) * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

STRATA_TQ_HD inline void fwht256_inplace(float* x) noexcept {
    for (int h = 1; h < kHeadDim; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < kHeadDim; i += step) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < kHeadDim; ++i) x[i] *= kInvSqrtHeadDim;
}

// -----------------------------------------------------------------------------
// RDNA3 Wave32 Register-Butterfly FWHT & Safe DPP Primitives (bound_ctrl=true)
// Stages 0..4 (stride 1, 2, 4, 8, 16): intra-wave VGPR butterfly (zero LDS)
// Stages 5..7 (stride 32, 64, 128): 16B-aligned __shared__ (zero bank conflicts)
// -----------------------------------------------------------------------------

#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)

template <int Stride>
STRATA_TQ_DEV float wave32_xor_exchange(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    // Safe RDNA3 DPP quad-perm for stride=1 (0xB1) and stride=2 (0x4E) with bound_ctrl=true.
    if constexpr (Stride == 1) {
        const int bits = __float_as_int(val);
        return __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, true));
    } else if constexpr (Stride == 2) {
        const int bits = __float_as_int(val);
        return __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, true));
    } else {
        return __shfl_xor(val, Stride, kWave32Size);
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    return __shfl_xor(val, Stride, kWave32Size);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, val, Stride, kWave32Size);
#endif
}

template <int Stride>
STRATA_TQ_DEV float wave32_butterfly_stage(float val, int lane) noexcept {
    const float partner = wave32_xor_exchange<Stride>(val);
    return ((lane & Stride) != 0) ? (partner - val) : (val + partner);
}

STRATA_TQ_DEV float wave32_dpp_reduce_sum(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    // Safe DPP butterfly reduction with bound_ctrl=true (inactive lanes zero-filled, never undefined).
    val += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(val), 0xB1, 0xF, 0xF, true));
    val += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(val), 0x4E, 0xF, 0xF, true));
    val += __shfl_xor(val, 4, kWave32Size);
    val += __shfl_xor(val, 8, kWave32Size);
    val += __shfl_xor(val, 16, kWave32Size);
    return val;
#elif defined(__HIP_DEVICE_COMPILE__)
    val += __shfl_xor(val, 1, kWave32Size);
    val += __shfl_xor(val, 2, kWave32Size);
    val += __shfl_xor(val, 4, kWave32Size);
    val += __shfl_xor(val, 8, kWave32Size);
    val += __shfl_xor(val, 16, kWave32Size);
    return val;
#else
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1, kWave32Size);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2, kWave32Size);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4, kWave32Size);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8, kWave32Size);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16, kWave32Size);
    return val;
#endif
}

// Wave32 Register-Butterfly FWHT for Dim in {64, 128, 256} (1 element per thread, Dim threads/block).
// `smem` must be 16B-aligned (__shared__ __align__(16) float smem[Dim]).
// Because inter-wave strides (32, 64, 128) are multiples of 32 LDS banks,
// lanes 0..31 within each Wave32 map bijectively to banks 0..31 -> ZERO bank conflicts.
template <int Dim>
STRATA_TQ_DEV float fwht_wave32_device(float val, float* smem, int tid) noexcept {
    static_assert(Dim == 64 || Dim == 128 || Dim == 256,
                  "fwht_wave32_device supports Dim = 64, 128, 256");
    const int lane = tid & (kWave32Size - 1);

    // Stages 0..4: intra-wave register butterfly (zero LDS traffic)
    val = wave32_butterfly_stage<1>(val, lane);
    val = wave32_butterfly_stage<2>(val, lane);
    val = wave32_butterfly_stage<4>(val, lane);
    val = wave32_butterfly_stage<8>(val, lane);
    val = wave32_butterfly_stage<16>(val, lane);

    // Stages 5..7: inter-wave butterfly via 16B-aligned __shared__ (zero bank conflicts)
    for (int stride = kWave32Size; stride < Dim; stride <<= 1) {
        smem[tid] = val;
        __syncthreads();
        const float partner = smem[tid ^ stride];
        __syncthreads();
        val = ((tid & stride) != 0) ? (partner - val) : (val + partner);
    }

    const float inv_sqrt_d = (Dim == 256) ? 0.0625f : ((Dim == 64) ? 0.125f : 0.08838834764831845f);
    return val * inv_sqrt_d;
}

STRATA_TQ_DEV float rwht256_forward_wave32_device(
    float val,
    float* smem,
    int tid,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    val *= det_sign(seed1, tid);
    val = fwht_wave32_device<kHeadDim>(val, smem, tid);
    val *= det_sign(seed2, tid);
    val = fwht_wave32_device<kHeadDim>(val, smem, tid);
    return val;
}

STRATA_TQ_DEV float rwht256_inverse_wave32_device(
    float val,
    float* smem,
    int tid,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    val = fwht_wave32_device<kHeadDim>(val, smem, tid);
    val *= det_sign(seed2, tid);
    val = fwht_wave32_device<kHeadDim>(val, smem, tid);
    val *= det_sign(seed1, tid);
    return val;
}

#endif  // defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)

// Host-verifiable exact Wave32 Register-Butterfly FWHT simulator (d = 64, 128, 256).
// Mirrors the exact Stages 0..4 intra-wave XOR butterfly + Stages 5..7 inter-wave LDS butterfly.
inline bool fwht_wave32_register_butterfly_sim(float* x, int dim) noexcept {
    if (!x || (dim != 64 && dim != 128 && dim != 256)) return false;
    alignas(16) float regs[256];
    alignas(16) float scratch[256];
    for (int tid = 0; tid < dim; ++tid) regs[tid] = x[tid];

    // Stages 0..4: intra-wave XOR butterfly (stride 1, 2, 4, 8, 16)
    for (int stride = 1; stride < kWave32Size; stride <<= 1) {
        for (int tid = 0; tid < dim; ++tid) {
            const float v = regs[tid];
            const float partner = regs[tid ^ stride];
            scratch[tid] = ((tid & stride) != 0) ? (partner - v) : (v + partner);
        }
        for (int tid = 0; tid < dim; ++tid) regs[tid] = scratch[tid];
    }

    // Stages 5..7: inter-wave 16B-aligned LDS butterfly (stride 32, 64, 128)
    for (int stride = kWave32Size; stride < dim; stride <<= 1) {
        for (int tid = 0; tid < dim; ++tid) {
            const float v = regs[tid];
            const float partner = regs[tid ^ stride];
            scratch[tid] = ((tid & stride) != 0) ? (partner - v) : (v + partner);
        }
        for (int tid = 0; tid < dim; ++tid) regs[tid] = scratch[tid];
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int tid = 0; tid < dim; ++tid) x[tid] = regs[tid] * inv_sqrt_d;
    return true;
}

// Forward orthogonal rotation: y = H * D2 * H * D1 * x
STRATA_TQ_HD inline void rwht256_forward(
    const float* in,
    float* out,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    for (int i = 0; i < kHeadDim; ++i) out[i] = in[i] * det_sign(seed1, i);
    fwht256_inplace(out);
    for (int i = 0; i < kHeadDim; ++i) out[i] *= det_sign(seed2, i);
    fwht256_inplace(out);
}

// Exact inverse orthogonal rotation: x = D1 * H * D2 * H * y
STRATA_TQ_HD inline void rwht256_inverse(
    const float* in,
    float* out,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    for (int i = 0; i < kHeadDim; ++i) out[i] = in[i];
    fwht256_inplace(out);
    for (int i = 0; i < kHeadDim; ++i) out[i] *= det_sign(seed2, i);
    fwht256_inplace(out);
    for (int i = 0; i < kHeadDim; ++i) out[i] *= det_sign(seed1, i);
}

// Fast structured JL projection for 1-bit QJL: S_qjl(x) = sqrt(d) * (H * D4 * H * D3 * x)
STRATA_TQ_HD inline void qjl_project256(
    const float* in,
    float* out,
    uint32_t seed1 = kQjlSeed1,
    uint32_t seed2 = kQjlSeed2) noexcept {
    rwht256_forward(in, out, seed1, seed2);
    for (int i = 0; i < kHeadDim; ++i) out[i] *= kSqrtHeadDim;
}

// -----------------------------------------------------------------------------
// Bit-packing helpers & Lloyd-Max quantizer
// -----------------------------------------------------------------------------
STRATA_TQ_HD inline void pack_3bit_256(const uint8_t* codes, uint8_t* packed96) noexcept {
    for (int g = 0; g < kHeadDim / 8; ++g) {
        const uint8_t* c = codes + g * 8;
        uint32_t bits24 = 0;
        for (int k = 0; k < 8; ++k) bits24 |= static_cast<uint32_t>(c[k] & 0x7u) << (3 * k);
        packed96[g * 3 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
        packed96[g * 3 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
        packed96[g * 3 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);
    }
}

STRATA_TQ_HD inline void unpack_3bit_256(const uint8_t* packed96, uint8_t* codes) noexcept {
    for (int g = 0; g < kHeadDim / 8; ++g) {
        const uint32_t bits24 =
            static_cast<uint32_t>(packed96[g * 3 + 0]) |
            (static_cast<uint32_t>(packed96[g * 3 + 1]) << 8) |
            (static_cast<uint32_t>(packed96[g * 3 + 2]) << 16);
        uint8_t* c = codes + g * 8;
        for (int k = 0; k < 8; ++k) c[k] = static_cast<uint8_t>((bits24 >> (3 * k)) & 0x7u);
    }
}

STRATA_TQ_HD inline uint8_t quantize_lloyd_max_3bit(float z) noexcept {
    uint8_t c = 0;
    for (int t = 0; t < 7; ++t) c += (z > kLloydMax3Thresholds[t]) ? 1u : 0u;
    return c;
}

STRATA_TQ_HD inline float l2_norm256(const float* x) noexcept {
    double norm2 = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        norm2 += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    return static_cast<float>(std::sqrt(norm2));
}

// -----------------------------------------------------------------------------
// Compact Compressed KV Slot Structures (head_dim = 256)
// -----------------------------------------------------------------------------
struct QuantizedKey256 {
    uint8_t codes_3bit[kKeyPackedCodeBytes];  // 96 B
    uint8_t qjl_signs[kKeyQjlSignBytes];      // 32 B
    uint16_t k_norm_fp16;                     //  2 B
    uint16_t r_norm_fp16;                     //  2 B
};
static_assert(sizeof(QuantizedKey256) == kKeyBytesPerTokenHead,
              "QuantizedKey256 must be exactly 132 bytes");

struct QuantizedValue256 {
    uint8_t codes_3bit[kValPackedCodeBytes];  // 96 B
    uint16_t v_norm_fp16;                     //  2 B
};
static_assert(sizeof(QuantizedValue256) == kValBytesPerTokenHead,
              "QuantizedValue256 must be exactly 98 bytes");

struct PreparedQuery256 {
    float q_rot[kHeadDim];
    float q_qjl[kHeadDim];
};

// -----------------------------------------------------------------------------
// RDNA3 HIP / CUDA Wave32 Kernels (Strictly opt-in via STRATA_TURBOQUANT_KV)
// -----------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__CUDACC__)

__global__ void turboquant_fwht256_wave32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n_vectors) {
    const int vec_idx = static_cast<int>(blockIdx.x);
    if (vec_idx >= n_vectors) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ __align__(16) float s_fwht[kHeadDim];
    const float v = src[vec_idx * kHeadDim + tid];
    dst[vec_idx * kHeadDim + tid] = fwht_wave32_device<kHeadDim>(v, s_fwht, tid);
}

__global__ void turboquant_quantize_k256_wave32_kernel(
    const float* __restrict__ src_k,
    QuantizedKey256* __restrict__ dst_k,
    int n_vectors) {
    const int vec_idx = static_cast<int>(blockIdx.x);
    if (vec_idx >= n_vectors) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWave32Size;
    const int lane_id = tid & (kWave32Size - 1);

    __shared__ __align__(16) float s_fwht[kHeadDim];
    __shared__ __align__(16) float s_wave_sums[kHeadDim / kWave32Size];
    __shared__ __align__(16) uint8_t s_codes[kHeadDim];
    __shared__ __align__(16) uint8_t s_signs[kHeadDim];

    const float k_rot = rwht256_forward_wave32_device(
        src_k[vec_idx * kHeadDim + tid], s_fwht, tid);

    // L2 norm via safe Wave32 DPP reduction + 16B-aligned cross-wave LDS reduction
    const float w_sq = wave32_dpp_reduce_sum(k_rot * k_rot);
    if (lane_id == 0) s_wave_sums[wave_id] = w_sq;
    __syncthreads();
    float k_norm_sq = 0.0f;
    for (int w = 0; w < kHeadDim / kWave32Size; ++w) k_norm_sq += s_wave_sums[w];
    const float k_norm = sqrtf(k_norm_sq);

    if (k_norm <= 1e-12f) {
        if (tid == 0) std::memset(&dst_k[vec_idx], 0, sizeof(QuantizedKey256));
        return;
    }

    const uint16_t k_norm_h = fp32_to_fp16(k_norm);
    const float k_norm_q = fp16_to_fp32(k_norm_h);
    const float inv_sigma = (k_norm_q > 1e-12f) ? (kSqrtHeadDim / k_norm_q) : 0.0f;
    const float sigma = k_norm_q * kInvSqrtHeadDim;

    const uint8_t code = quantize_lloyd_max_3bit(k_rot * inv_sigma);
    s_codes[tid] = code;
    const float residual = k_rot - kLloydMax3Centroids[code] * sigma;

    const float rw_sq = wave32_dpp_reduce_sum(residual * residual);
    if (lane_id == 0) s_wave_sums[wave_id] = rw_sq;
    __syncthreads();
    float r_norm_sq = 0.0f;
    for (int w = 0; w < kHeadDim / kWave32Size; ++w) r_norm_sq += s_wave_sums[w];

    const float r_proj = rwht256_forward_wave32_device(
        residual, s_fwht, tid, kQjlSeed1, kQjlSeed2) * kSqrtHeadDim;
    s_signs[tid] = (r_proj >= 0.0f) ? 1u : 0u;
    __syncthreads();

    // Bank-conflict-free 3-bit packing (32 threads pack 8 codes -> 3 bytes each)
    if (tid < kHeadDim / 8) {
        const uint8_t* c = s_codes + tid * 8;
        uint32_t bits24 = 0u;
        for (int k = 0; k < 8; ++k) bits24 |= static_cast<uint32_t>(c[k] & 0x7u) << (3 * k);
        dst_k[vec_idx].codes_3bit[tid * 3 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
        dst_k[vec_idx].codes_3bit[tid * 3 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
        dst_k[vec_idx].codes_3bit[tid * 3 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);

        uint8_t mask = 0u;
        for (int k = 0; k < 8; ++k) mask |= static_cast<uint8_t>((s_signs[tid * 8 + k] & 1u) << k);
        dst_k[vec_idx].qjl_signs[tid] = mask;
    }
    if (tid == 0) {
        dst_k[vec_idx].k_norm_fp16 = k_norm_h;
        dst_k[vec_idx].r_norm_fp16 = fp32_to_fp16(sqrtf(r_norm_sq));
    }
}

inline bool launch_turboquant_fwht256_wave32(
    const float* d_src,
    float* d_dst,
    int n_vectors,
    const char* env_override = nullptr) noexcept {
    if (!turboquant_kv_enabled(env_override) || !d_src || !d_dst || n_vectors <= 0) return false;
    turboquant_fwht256_wave32_kernel<<<static_cast<unsigned int>(n_vectors), kHeadDim>>>(
        d_src, d_dst, n_vectors);
    return true;
}

inline bool launch_turboquant_quantize_k256_wave32(
    const float* d_src_k,
    QuantizedKey256* d_dst_k,
    int n_vectors,
    const char* env_override = nullptr) noexcept {
    if (!turboquant_kv_enabled(env_override) || !d_src_k || !d_dst_k || n_vectors <= 0) return false;
    turboquant_quantize_k256_wave32_kernel<<<static_cast<unsigned int>(n_vectors), kHeadDim>>>(
        d_src_k, d_dst_k, n_vectors);
    return true;
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

// -----------------------------------------------------------------------------
// Core API: Prepare Q, Quantize K, Unbiased Dot(Q, K), Quantize V, Dequantize V
// -----------------------------------------------------------------------------
STRATA_TQ_HD inline void prepare_query(const float* q, PreparedQuery256& out) noexcept {
    rwht256_forward(q, out.q_rot);
    qjl_project256(out.q_rot, out.q_qjl);
}

STRATA_TQ_HD inline void quantize_k(const float* k, QuantizedKey256& out) noexcept {
    float k_rot[kHeadDim];
    rwht256_forward(k, k_rot);

    const float k_norm = l2_norm256(k_rot);
    if (k_norm <= 1e-12f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    const uint16_t k_norm_h = fp32_to_fp16(k_norm);
    const float k_norm_q = fp16_to_fp32(k_norm_h);
    const float inv_sigma = (k_norm_q > 1e-12f) ? (kSqrtHeadDim / k_norm_q) : 0.0f;
    const float sigma = k_norm_q * kInvSqrtHeadDim;

    uint8_t codes[kHeadDim];
    float residual[kHeadDim];
    for (int i = 0; i < kHeadDim; ++i) {
        const uint8_t c = quantize_lloyd_max_3bit(k_rot[i] * inv_sigma);
        codes[i] = c;
        residual[i] = k_rot[i] - kLloydMax3Centroids[c] * sigma;
    }

    pack_3bit_256(codes, out.codes_3bit);
    out.k_norm_fp16 = k_norm_h;
    out.r_norm_fp16 = fp32_to_fp16(l2_norm256(residual));

    float r_proj[kHeadDim];
    qjl_project256(residual, r_proj);
    for (int b = 0; b < static_cast<int>(kKeyQjlSignBytes); ++b) {
        uint8_t mask = 0;
        for (int bit = 0; bit < 8; ++bit) {
            if (r_proj[b * 8 + bit] >= 0.0f) mask |= static_cast<uint8_t>(1u << bit);
        }
        out.qjl_signs[b] = mask;
    }
}

STRATA_TQ_HD inline float estimate_dot_mse_only(
    const PreparedQuery256& pq,
    const QuantizedKey256& qk) noexcept {
    const float k_norm = fp16_to_fp32(qk.k_norm_fp16);
    if (k_norm == 0.0f) return 0.0f;

    uint8_t codes[kHeadDim];
    unpack_3bit_256(qk.codes_3bit, codes);

    double mse_acc = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        mse_acc += static_cast<double>(pq.q_rot[i]) * static_cast<double>(kLloydMax3Centroids[codes[i]]);
    }
    return static_cast<float>(mse_acc * static_cast<double>(k_norm * kInvSqrtHeadDim));
}

STRATA_TQ_HD inline float estimate_dot_unbiased(
    const PreparedQuery256& pq,
    const QuantizedKey256& qk) noexcept {
    const double mse_dot = static_cast<double>(estimate_dot_mse_only(pq, qk));
    if (fp16_to_fp32(qk.k_norm_fp16) == 0.0f) return 0.0f;

    const float r_norm = fp16_to_fp32(qk.r_norm_fp16);
    if (r_norm == 0.0f) return static_cast<float>(mse_dot);

    double qjl_acc = 0.0;
    for (int b = 0; b < static_cast<int>(kKeyQjlSignBytes); ++b) {
        const uint8_t mask = qk.qjl_signs[b];
        const int base = b * 8;
        for (int bit = 0; bit < 8; ++bit) {
            const float sgn = ((mask >> bit) & 1u) ? 1.0f : -1.0f;
            qjl_acc += static_cast<double>(pq.q_qjl[base + bit]) * static_cast<double>(sgn);
        }
    }
    const double qjl_scale = (static_cast<double>(kSqrtPiOver2) * static_cast<double>(r_norm)) /
                             static_cast<double>(kHeadDim);
    return static_cast<float>(mse_dot + qjl_scale * qjl_acc);
}

STRATA_TQ_HD inline float estimate_dot_unbiased(const float* q, const QuantizedKey256& qk) noexcept {
    PreparedQuery256 pq;
    prepare_query(q, pq);
    return estimate_dot_unbiased(pq, qk);
}

STRATA_TQ_HD inline void quantize_v(const float* v, QuantizedValue256& out) noexcept {
    float v_rot[kHeadDim];
    rwht256_forward(v, v_rot);

    const float v_norm = l2_norm256(v_rot);
    if (v_norm <= 1e-12f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    const uint16_t v_norm_h = fp32_to_fp16(v_norm);
    const float v_norm_q = fp16_to_fp32(v_norm_h);
    const float inv_sigma = (v_norm_q > 1e-12f) ? (kSqrtHeadDim / v_norm_q) : 0.0f;

    uint8_t codes[kHeadDim];
    for (int i = 0; i < kHeadDim; ++i) {
        codes[i] = quantize_lloyd_max_3bit(v_rot[i] * inv_sigma);
    }
    pack_3bit_256(codes, out.codes_3bit);
    out.v_norm_fp16 = v_norm_h;
}

STRATA_TQ_HD inline void dequantize_v(const QuantizedValue256& qv, float* out_v) noexcept {
    const float v_norm = fp16_to_fp32(qv.v_norm_fp16);
    float v_rot[kHeadDim];
    if (v_norm == 0.0f) {
        for (int i = 0; i < kHeadDim; ++i) v_rot[i] = 0.0f;
    } else {
        uint8_t codes[kHeadDim];
        unpack_3bit_256(qv.codes_3bit, codes);
        const float sigma = v_norm * kInvSqrtHeadDim;
        for (int i = 0; i < kHeadDim; ++i) {
            v_rot[i] = kLloydMax3Centroids[codes[i]] * sigma;
        }
    }
    rwht256_inverse(v_rot, out_v);
}

}  // namespace turboquant
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_TURBOQUANT_KV_HPP
