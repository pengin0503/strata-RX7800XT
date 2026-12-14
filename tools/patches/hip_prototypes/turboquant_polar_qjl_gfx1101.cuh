#pragma once
// @strata-tier: S — fixed D=256 codec primitive, no per-model layer map or budget
// Hardware-free HIP/C++20 prototype for Google Research TurboQuant
// (ICLR 2026, arXiv:2504.19874: PolarQuant + 1-bit QJL error sketch)
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA 3, Wave32)
// Model:  Qwen4-35B-A3B (head_dim=256, 10 full-attn layers, 2 KV heads)

#ifndef STRATA_RX7800XT_TURBOQUANT_POLAR_QJL
#define STRATA_RX7800XT_TURBOQUANT_POLAR_QJL 0
#endif

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__
#define STRATA_DEV __device__
#define STRATA_FINL __forceinline__
#else
#define STRATA_HD
#define STRATA_DEV
#define STRATA_FINL inline
#endif

namespace strata::turboquant_polar_qjl {

inline constexpr int kHeadDim = 256;
inline constexpr int kBlockDims = 64;
inline constexpr int kNumBlocks = 4;
inline constexpr int kHalfDims = 128;
inline constexpr int kNumHalves = 2;
inline constexpr int kWaveSize = 32;
inline constexpr float kHalfPi = 1.5707963267948966f;

// 240 B/slot (16B aligned, zero padding):
//   Payload: 96 B (K 3b PolarQuant) + 32 B (K 1b QJL) + 96 B (V 3b PolarQuant) = 224 B (3.50 bits/elem)
//   Scales:  16 B FP16 norm + residual L2 norm metadata (0.25 bits/elem) -> 3.75 bits/elem total
inline constexpr std::size_t kSlotPayloadBytes = 224;
inline constexpr std::size_t kSlotBytes = 240;
inline constexpr std::size_t kFp16SlotBytes = 2 * kHeadDim * sizeof(uint16_t);  // 1024 B

// 8-level (3-bit) symmetric Lloyd-Max codebook for N(0, 1) quantized to int8 for v_perm_b32 LUT.
// Centroids: +/-0.2451, +/-0.7560, +/-1.3440, +/-2.1520 (scaled by kLut3One = 58.0f).
inline constexpr float kLut3One = 58.0f;
inline constexpr int8_t kLut3Int8[8] = {-125, -78, -44, -14, 14, 44, 78, 125};
inline constexpr float kLut3Norm[8] = {
    -125.0f / 58.0f, -78.0f / 58.0f, -44.0f / 58.0f, -14.0f / 58.0f,
      14.0f / 58.0f,  44.0f / 58.0f,  78.0f / 58.0f, 125.0f / 58.0f};

constexpr uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(b0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

inline constexpr uint32_t kLut3Lo = pack_i8x4(kLut3Int8[0], kLut3Int8[1], kLut3Int8[2], kLut3Int8[3]);
inline constexpr uint32_t kLut3Hi = pack_i8x4(kLut3Int8[4], kLut3Int8[5], kLut3Int8[6], kLut3Int8[7]);

// Exact 240 B/slot 16B-aligned TurboQuant KV slot for head_dim=256 (zero padding):
//   k_q3_lo[16]    (64 B): 256 K dims, 2-bit low plane (3-bit PolarQuant)
//   k_q3_hi[8]     (32 B): 256 K dims, 1-bit high plane (3-bit PolarQuant)
//   k_qjl[8]       (32 B): 256 K dims, 1-bit QJL residual sign sketch
//   v_q3_lo[16]    (64 B): 256 V dims, 2-bit low plane (3-bit PolarQuant)
//   v_q3_hi[8]     (32 B): 256 V dims, 1-bit high plane (3-bit PolarQuant)
//   k_scales[4]    ( 8 B): 4 x 64-dim FP16 K PolarQuant RMS scales
//   k_res_norms[2] ( 4 B): 2 x 128-dim FP16 K QJL residual L2 norms
//   v_scales[2]    ( 4 B): 2 x 128-dim FP16 V PolarQuant RMS scales
struct alignas(16) TurboQuantKVSlot {
    uint32_t k_q3_lo[16];
    uint32_t k_q3_hi[8];
    uint32_t k_qjl[8];
    uint32_t v_q3_lo[16];
    uint32_t v_q3_hi[8];
    uint16_t k_scales[4];
    uint16_t k_res_norms[2];
    uint16_t v_scales[2];
};

static_assert(sizeof(TurboQuantKVSlot) == kSlotBytes, "TurboQuantKVSlot must be exactly 240 bytes");
static_assert(alignof(TurboQuantKVSlot) == 16, "TurboQuantKVSlot must be 16-byte aligned");
static_assert(sizeof(TurboQuantKVSlot) % 16 == 0, "TurboQuantKVSlot size must be a 16-byte multiple");

// Bit-exact C++20 host fallback for AMDGPU v_perm_b32(src0, src1, selector).
STRATA_HD STRATA_FINL uint32_t host_v_perm_b32(uint32_t src0, uint32_t src1, uint32_t sel) {
    const uint64_t table = (static_cast<uint64_t>(src0) << 32) | static_cast<uint64_t>(src1);
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane) {
        const uint32_t idx = (sel >> (8 * lane)) & 0xFFu;
        uint32_t b = 0xFFu;
        if (idx < 8u)        b = static_cast<uint32_t>((table >> (8u * idx)) & 0xFFu);
        else if (idx == 8u)  b = (src1 & 0x00008000u) ? 0xFFu : 0x00u;
        else if (idx == 9u)  b = (src1 & 0x80000000u) ? 0xFFu : 0x00u;
        else if (idx == 10u) b = (src0 & 0x00008000u) ? 0xFFu : 0x00u;
        else if (idx == 11u) b = (src0 & 0x80000000u) ? 0xFFu : 0x00u;
        else if (idx == 12u) b = 0x00u;
        out |= (b << (8 * lane));
    }
    return out;
}

STRATA_HD STRATA_FINL uint32_t v_perm_b32_u32(uint32_t src0, uint32_t src1, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(src0, src1, sel);
#else
    return host_v_perm_b32(src0, src1, sel);
#endif
}

STRATA_HD STRATA_FINL uint32_t unpack_q3_x4(uint32_t sel_4) {
    return v_perm_b32_u32(kLut3Hi, kLut3Lo, sel_4 & 0x07070707u);
}

STRATA_HD STRATA_FINL uint32_t popc_u32(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__popc(x));
#else
    return static_cast<uint32_t>(std::popcount(x));
#endif
}

// IEEE-754 FP32 <-> FP16 bit-exact conversion helpers (host + device).
STRATA_HD STRATA_FINL uint16_t fp32_to_fp16(float f) {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int ub = static_cast<int>(exp) - 127;
    if (ub > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (ub < -14) {
        if (ub < -24) return static_cast<uint16_t>(sign);
        return static_cast<uint16_t>(sign | ((mant | 0x00800000u) >> static_cast<uint32_t>(-1 - ub)));
    }
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(ub + 15) << 10) + ((mant + 0x1000u) >> 13)));
}

STRATA_HD STRATA_FINL float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13));
    }
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Deterministic Rademacher (+/-1) sign generator for orthogonal PolarQuant & QJL rotations.
STRATA_HD STRATA_FINL float rademacher_sign(uint32_t seed, int idx) {
    uint32_t h = (seed * 2654435761u + static_cast<uint32_t>(idx) * 2246822519u) ^ 0x9E3779B9u;
    h ^= (h >> 16);
    h *= 0x7FEB352Du;
    h ^= (h >> 15);
    return (h & 1u) ? -1.0f : 1.0f;
}

// Normalized Fast Walsh-Hadamard Transform (orthogonal, H^T = H, H^2 = I).
template <int N>
STRATA_HD STRATA_FINL void fwht_inplace(float v[N], float inv_sqrt_n) {
    for (int len = 1; len < N; len <<= 1) {
        for (int i = 0; i < N; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < N; ++i) v[i] *= inv_sqrt_n;
}

STRATA_HD STRATA_FINL void polar_rotate_64(const float* in, float out[64], uint32_t seed) {
    for (int i = 0; i < 64; ++i) out[i] = in[i] * rademacher_sign(seed, i);
    fwht_inplace<64>(out, 0.125f);
}

STRATA_HD STRATA_FINL void polar_unrotate_64(const float* in, float out[64], uint32_t seed) {
    for (int i = 0; i < 64; ++i) out[i] = in[i];
    fwht_inplace<64>(out, 0.125f);
    for (int i = 0; i < 64; ++i) out[i] *= rademacher_sign(seed, i);
}

// Two-round randomized FWHT (H * D2 * H * D1) over 128 dims for isotropic QJL projection.
STRATA_HD STRATA_FINL void qjl_project_128(const float* in, float out[128], uint32_t half_id) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const uint32_t s1 = 0x517CC1B7u + half_id * 17u;
    const uint32_t s2 = 0x2F6E2B10u + half_id * 31u;
    for (int i = 0; i < 128; ++i) out[i] = in[i] * rademacher_sign(s1, i);
    fwht_inplace<128>(out, kInvSqrt128);
    for (int i = 0; i < 128; ++i) out[i] *= rademacher_sign(s2, i);
    fwht_inplace<128>(out, kInvSqrt128);
}

STRATA_HD STRATA_FINL void pack_qjl_signs_128(const float proj[128], uint32_t out_bits[4]) {
    for (int w = 0; w < 4; ++w) {
        uint32_t bits = 0u;
        for (int b = 0; b < 32; ++b) {
            if (proj[w * 32 + b] >= 0.0f) bits |= (1u << b);
        }
        out_bits[w] = bits;
    }
}

STRATA_HD STRATA_FINL uint8_t nearest_q3_code(float val) {
    uint8_t best = 0;
    float best_err = std::fabs(val - kLut3Norm[0]);
    for (int c = 1; c < 8; ++c) {
        const float err = std::fabs(val - kLut3Norm[c]);
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(c);
        }
    }
    return best;
}

// Pack 64 rotated dims into 3-bit PolarQuant planes (4x u32 lo + 2x u32 hi) and return residual.
STRATA_HD STRATA_FINL void pack_q3_block_64(
    const float rot[64], uint32_t lo_w[4], uint32_t hi_w[2],
    float scale, float* out_residual = nullptr) {
    const float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    uint8_t codes[64];
    for (int i = 0; i < 64; ++i) {
        codes[i] = nearest_q3_code(rot[i] * inv_s);
        if (out_residual) {
            out_residual[i] = rot[i] - kLut3Norm[codes[i]] * scale;
        }
    }
    for (int w = 0; w < 4; ++w) {
        uint32_t p = 0u;
        for (int g = 0; g < 4; ++g) {
            for (int b = 0; b < 4; ++b) {
                p |= ((static_cast<uint32_t>(codes[w * 16 + g * 4 + b]) & 0x3u) << (8 * b + 2 * g));
            }
        }
        lo_w[w] = p;
    }
    for (int w = 0; w < 2; ++w) {
        uint32_t p = 0u;
        for (int g = 0; g < 8; ++g) {
            for (int b = 0; b < 4; ++b) {
                p |= (((static_cast<uint32_t>(codes[w * 32 + g * 4 + b]) >> 2) & 0x1u) << (8 * b + g));
            }
        }
        hi_w[w] = p;
    }
}

STRATA_HD STRATA_FINL float block_rms(const float* x, int n) {
    float sq = 0.0f;
    for (int i = 0; i < n; ++i) sq += x[i] * x[i];
    return std::sqrt(sq / static_cast<float>(n));
}

STRATA_HD STRATA_FINL float vec_l2_norm(const float* x, int n) {
    float sq = 0.0f;
    for (int i = 0; i < n; ++i) sq += x[i] * x[i];
    return std::sqrt(sq);
}

// Pack a (K, V) head_dim=256 pair into a 240 B TurboQuantKVSlot:
//   1) PolarQuant orthogonal rotation (4x64 FWHT + Rademacher signs)
//   2) Per-coordinate 3-bit Lloyd-Max scalar quantization
//   3) 1-bit QJL sign sketch on K quantization residual (2x128 isotropic FJLT)
STRATA_HD inline void pack_slot(const float* k_in, const float* v_in, TurboQuantKVSlot& slot) {
    float k_rot[kHeadDim];
    float k_res[kHeadDim];
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        polar_rotate_64(k_in + blk * kBlockDims, k_rot + blk * kBlockDims, static_cast<uint32_t>(100 + blk));
        const float rms = block_rms(k_rot + blk * kBlockDims, kBlockDims);
        slot.k_scales[blk] = fp32_to_fp16(rms);
        const float s_q = fp16_to_fp32(slot.k_scales[blk]);
        pack_q3_block_64(
            k_rot + blk * kBlockDims,
            &slot.k_q3_lo[blk * 4],
            &slot.k_q3_hi[blk * 2],
            s_q,
            k_res + blk * kBlockDims);
    }

    for (int half = 0; half < kNumHalves; ++half) {
        const float* r_half = k_res + half * kHalfDims;
        slot.k_res_norms[half] = fp32_to_fp16(vec_l2_norm(r_half, kHalfDims));
        float proj[kHalfDims];
        qjl_project_128(r_half, proj, static_cast<uint32_t>(half));
        pack_qjl_signs_128(proj, &slot.k_qjl[half * 4]);
    }

    float v_rot[kHeadDim];
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        polar_rotate_64(v_in + blk * kBlockDims, v_rot + blk * kBlockDims, static_cast<uint32_t>(200 + blk));
    }
    for (int half = 0; half < kNumHalves; ++half) {
        const float rms = block_rms(v_rot + half * kHalfDims, kHalfDims);
        slot.v_scales[half] = fp32_to_fp16(rms);
        const float s_q = fp16_to_fp32(slot.v_scales[half]);
        for (int sub = 0; sub < 2; ++sub) {
            const int blk = half * 2 + sub;
            pack_q3_block_64(
                v_rot + blk * kBlockDims,
                &slot.v_q3_lo[blk * 4],
                &slot.v_q3_hi[blk * 2],
                s_q,
                nullptr);
        }
    }
}

STRATA_HD STRATA_FINL float dot4_i8(const float* q, uint32_t p) {
    return q[0] * static_cast<float>(static_cast<int8_t>(p & 0xFFu)) +
           q[1] * static_cast<float>(static_cast<int8_t>((p >> 8) & 0xFFu)) +
           q[2] * static_cast<float>(static_cast<int8_t>((p >> 16) & 0xFFu)) +
           q[3] * static_cast<float>(static_cast<int8_t>((p >> 24) & 0xFFu));
}

STRATA_HD STRATA_FINL void axpy4_i8(float a, uint32_t p, float* acc) {
    acc[0] += a * static_cast<float>(static_cast<int8_t>(p & 0xFFu));
    acc[1] += a * static_cast<float>(static_cast<int8_t>((p >> 8) & 0xFFu));
    acc[2] += a * static_cast<float>(static_cast<int8_t>((p >> 16) & 0xFFu));
    acc[3] += a * static_cast<float>(static_cast<int8_t>((p >> 24) & 0xFFu));
}

// Pre-rotated query + packed 1-bit QJL query signs for fast decode reuse across all KV slots.
struct alignas(16) PreparedQuery {
    float q_rot[kHeadDim];
    uint32_t q_qjl[8];
    float q_half_norm[kNumHalves];
    float pad_[2];
};

static_assert(alignof(PreparedQuery) == 16, "PreparedQuery must be 16-byte aligned");

STRATA_HD inline void prepare_query(const float* q_in, PreparedQuery& pq) {
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        polar_rotate_64(q_in + blk * kBlockDims, pq.q_rot + blk * kBlockDims, static_cast<uint32_t>(100 + blk));
    }
    for (int half = 0; half < kNumHalves; ++half) {
        const float* qh = pq.q_rot + half * kHalfDims;
        pq.q_half_norm[half] = vec_l2_norm(qh, kHalfDims);
        float proj[kHalfDims];
        qjl_project_128(qh, proj, static_cast<uint32_t>(half));
        pack_qjl_signs_128(proj, &pq.q_qjl[half * 4]);
    }
    pq.pad_[0] = 0.0f;
    pq.pad_[1] = 0.0f;
}

// Bare 3-bit PolarQuant inner product (without QJL residual correction).
STRATA_HD inline float dot_q_k_bare_3bit(const float* q_rot, const TurboQuantKVSlot& slot) {
    float total = 0.0f;
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        float sum_b = 0.0f;
        const float* qb = q_rot + blk * kBlockDims;
        const uint32_t* lo_w = &slot.k_q3_lo[blk * 4];
        const uint32_t* hi_w = &slot.k_q3_hi[blk * 2];
        for (int g = 0; g < 16; ++g) {
            const uint32_t lo = (lo_w[g >> 2] >> (2 * (g & 3))) & 0x03030303u;
            const uint32_t hi = (hi_w[g >> 3] >> (g & 7)) & 0x01010101u;
            sum_b += dot4_i8(qb + g * 4, unpack_q3_x4(lo | (hi << 2)));
        }
        total += sum_b * (fp16_to_fp32(slot.k_scales[blk]) / kLut3One);
    }
    return total;
}

// 1-bit QJL inner-product residual correction via XOR-popcount (__popc / std::popcount).
STRATA_HD STRATA_FINL float qjl_correction_128(
    const uint32_t q_bits[4], const uint32_t k_bits[4], float q_norm, float r_norm) {
    uint32_t hamming = 0u;
    for (int w = 0; w < 4; ++w) {
        hamming += popc_u32(q_bits[w] ^ k_bits[w]);
    }
    const float s = (static_cast<float>(kHalfDims) - 2.0f * static_cast<float>(hamming)) /
                    static_cast<float>(kHalfDims);
    return q_norm * r_norm * std::sin(kHalfPi * s);
}

// Full TurboQuant unbiased inner product: 3-bit PolarQuant + 1-bit QJL XOR-popcount correction.
STRATA_HD inline float dot_q_k_turboquant(const PreparedQuery& pq, const TurboQuantKVSlot& slot) {
    float total = dot_q_k_bare_3bit(pq.q_rot, slot);
    for (int half = 0; half < kNumHalves; ++half) {
        const float r_norm = fp16_to_fp32(slot.k_res_norms[half]);
        total += qjl_correction_128(
            &pq.q_qjl[half * 4], &slot.k_qjl[half * 4], pq.q_half_norm[half], r_norm);
    }
    return total;
}

STRATA_HD inline void accum_v_packed(float prob, const TurboQuantKVSlot& slot, float* acc_rot) {
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        const float alpha = prob * (fp16_to_fp32(slot.v_scales[blk >> 1]) / kLut3One);
        float* ab = acc_rot + blk * kBlockDims;
        const uint32_t* lo_w = &slot.v_q3_lo[blk * 4];
        const uint32_t* hi_w = &slot.v_q3_hi[blk * 2];
        for (int g = 0; g < 16; ++g) {
            const uint32_t lo = (lo_w[g >> 2] >> (2 * (g & 3))) & 0x03030303u;
            const uint32_t hi = (hi_w[g >> 3] >> (g & 7)) & 0x01010101u;
            axpy4_i8(alpha, unpack_q3_x4(lo | (hi << 2)), ab + g * 4);
        }
    }
}

STRATA_HD inline void unpack_slot(const TurboQuantKVSlot& slot, float* k_out, float* v_out) {
    float rot[kBlockDims];
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        const float sk = fp16_to_fp32(slot.k_scales[blk]) / kLut3One;
        const uint32_t* lo_w = &slot.k_q3_lo[blk * 4];
        const uint32_t* hi_w = &slot.k_q3_hi[blk * 2];
        for (int g = 0; g < 16; ++g) {
            const uint32_t lo = (lo_w[g >> 2] >> (2 * (g & 3))) & 0x03030303u;
            const uint32_t hi = (hi_w[g >> 3] >> (g & 7)) & 0x01010101u;
            const uint32_t u = unpack_q3_x4(lo | (hi << 2));
            for (int b = 0; b < 4; ++b) {
                rot[g * 4 + b] = static_cast<float>(static_cast<int8_t>((u >> (8 * b)) & 0xFFu)) * sk;
            }
        }
        polar_unrotate_64(rot, k_out + blk * kBlockDims, static_cast<uint32_t>(100 + blk));
    }
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        const float sv = fp16_to_fp32(slot.v_scales[blk >> 1]) / kLut3One;
        const uint32_t* lo_w = &slot.v_q3_lo[blk * 4];
        const uint32_t* hi_w = &slot.v_q3_hi[blk * 2];
        for (int g = 0; g < 16; ++g) {
            const uint32_t lo = (lo_w[g >> 2] >> (2 * (g & 3))) & 0x03030303u;
            const uint32_t hi = (hi_w[g >> 3] >> (g & 7)) & 0x01010101u;
            const uint32_t u = unpack_q3_x4(lo | (hi << 2));
            for (int b = 0; b < 4; ++b) {
                rot[g * 4 + b] = static_cast<float>(static_cast<int8_t>((u >> (8 * b)) & 0xFFu)) * sv;
            }
        }
        polar_unrotate_64(rot, v_out + blk * kBlockDims, static_cast<uint32_t>(200 + blk));
    }
}

// Host C++20 reference for gfx1101 Wave32 DPP butterfly reductions (row_xmask:1,2,4,8 + permlanex16).
STRATA_HD STRATA_FINL float wave32_dpp_reduce_sum_host(const float lanes[kWaveSize]) {
    float buf[kWaveSize];
    for (int i = 0; i < kWaveSize; ++i) buf[i] = lanes[i];
    for (int mask : {1, 2, 4, 8, 16}) {
        float next[kWaveSize];
        for (int i = 0; i < kWaveSize; ++i) next[i] = buf[i] + buf[i ^ mask];
        for (int i = 0; i < kWaveSize; ++i) buf[i] = next[i];
    }
    return buf[0];
}

STRATA_HD STRATA_FINL float wave32_dpp_reduce_max_host(const float lanes[kWaveSize]) {
    float buf[kWaveSize];
    for (int i = 0; i < kWaveSize; ++i) buf[i] = lanes[i];
    for (int mask : {1, 2, 4, 8, 16}) {
        float next[kWaveSize];
        for (int i = 0; i < kWaveSize; ++i) next[i] = (buf[i] > buf[i ^ mask]) ? buf[i] : buf[i ^ mask];
        for (int i = 0; i < kWaveSize; ++i) buf[i] = next[i];
    }
    return buf[0];
}

#if defined(__HIP_DEVICE_COMPILE__)
// gfx1101 Wave32 DPP butterfly reductions: row_xmask:1,2,4,8 + v_permlanex16_b32 (0 B LDS).
STRATA_DEV STRATA_FINL float wave32_dpp_reduce_sum(float v) {
    auto i = [](float x) { return std::bit_cast<uint32_t>(x); };
    auto f = [](uint32_t x) { return std::bit_cast<float>(x); };
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x111, 0xF, 0xF, true));  // row_xmask:1
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x112, 0xF, 0xF, true));  // row_xmask:2
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x114, 0xF, 0xF, true));  // row_xmask:4
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x118, 0xF, 0xF, true));  // row_xmask:8
    v += f(__builtin_amdgcn_permlanex16(i(v), i(v), 0u, 0u, true, false));
    return v;
}

STRATA_DEV STRATA_FINL float wave32_dpp_reduce_max(float v) {
    auto i = [](float x) { return std::bit_cast<uint32_t>(x); };
    auto f = [](uint32_t x) { return std::bit_cast<float>(x); };
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x111, 0xF, 0xF, true)));
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x112, 0xF, 0xF, true)));
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x114, 0xF, 0xF, true)));
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x118, 0xF, 0xF, true)));
    v = fmaxf(v, f(__builtin_amdgcn_permlanex16(i(v), i(v), 0u, 0u, true, false)));
    return v;
}
#endif

// Host C++20 reference decode attention over packed TurboQuantKVSlots.
inline void turboquant_decode_attention_host(
    const float* q_in, const TurboQuantKVSlot* kv_slots, int seq_len,
    float softmax_scale, float* out_vec, float* out_logits = nullptr,
    bool use_qjl = true) {
    PreparedQuery pq{};
    prepare_query(q_in, pq);

    float lane_max[kWaveSize];
    for (int i = 0; i < kWaveSize; ++i) lane_max[i] = -1e30f;
    for (int s = 0; s < seq_len; ++s) {
        const float score = (use_qjl ? dot_q_k_turboquant(pq, kv_slots[s])
                                     : dot_q_k_bare_3bit(pq.q_rot, kv_slots[s])) * softmax_scale;
        if (out_logits) out_logits[s] = score;
        const int lane = s & (kWaveSize - 1);
        if (score > lane_max[lane]) lane_max[lane] = score;
    }
    const float max_l = wave32_dpp_reduce_max_host(lane_max);

    float lane_denom[kWaveSize] = {};
    float acc_rot[kHeadDim] = {};
    for (int s = 0; s < seq_len; ++s) {
        const float score = (use_qjl ? dot_q_k_turboquant(pq, kv_slots[s])
                                     : dot_q_k_bare_3bit(pq.q_rot, kv_slots[s])) * softmax_scale;
        const float p = std::exp(score - max_l);
        lane_denom[s & (kWaveSize - 1)] += p;
        accum_v_packed(p, kv_slots[s], acc_rot);
    }
    const float denom = wave32_dpp_reduce_sum_host(lane_denom);
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int d = 0; d < kHeadDim; ++d) acc_rot[d] *= inv_d;
    for (int blk = 0; blk < kNumBlocks; ++blk) {
        polar_unrotate_64(acc_rot + blk * kBlockDims, out_vec + blk * kBlockDims, static_cast<uint32_t>(200 + blk));
    }
}

#if defined(__HIPCC__)
// Wave32 (32-lane) fused direct-from-packed TurboQuant PolarQuant+QJL decode kernel for gfx1101.
// Strictly uses __shared__ __align__(16) (ROCm/TheRock#10272) and 0-LDS Wave32 DPP butterfly reductions.
__global__ __launch_bounds__(kWaveSize) void turboquant_polar_qjl_decode_kernel(
    const float* __restrict__ q_in,
    const TurboQuantKVSlot* __restrict__ kv_slots,
    int seq_len,
    float softmax_scale,
    float* __restrict__ out_vec) {
    __shared__ __align__(16) float smem_q_rot[kHeadDim];
    __shared__ __align__(16) uint32_t smem_q_qjl[8];
    __shared__ __align__(16) float smem_q_half_norm[kNumHalves];
    __shared__ __align__(16) float smem_acc[kHeadDim];

    const int lane = static_cast<int>(threadIdx.x);
    if (lane < kNumBlocks) {
        polar_rotate_64(q_in + lane * kBlockDims, &smem_q_rot[lane * kBlockDims], static_cast<uint32_t>(100 + lane));
    }
    for (int d = lane; d < kHeadDim; d += kWaveSize) smem_acc[d] = 0.0f;
    __syncthreads();

    if (lane < kNumHalves) {
        const float* qh = &smem_q_rot[lane * kHalfDims];
        smem_q_half_norm[lane] = vec_l2_norm(qh, kHalfDims);
        float proj[kHalfDims];
        qjl_project_128(qh, proj, static_cast<uint32_t>(lane));
        pack_qjl_signs_128(proj, &smem_q_qjl[lane * 4]);
    }
    __syncthreads();

    PreparedQuery pq{};
    for (int d = 0; d < kHeadDim; ++d) pq.q_rot[d] = smem_q_rot[d];
    for (int w = 0; w < 8; ++w) pq.q_qjl[w] = smem_q_qjl[w];
    pq.q_half_norm[0] = smem_q_half_norm[0];
    pq.q_half_norm[1] = smem_q_half_norm[1];

    float lane_max = -1e30f;
    for (int s = lane; s < seq_len; s += kWaveSize) {
        const float score = dot_q_k_turboquant(pq, kv_slots[s]) * softmax_scale;
        if (score > lane_max) lane_max = score;
    }
    const float max_l = wave32_dpp_reduce_max(lane_max);

    float lane_denom = 0.0f;
    for (int s = lane; s < seq_len; s += kWaveSize) {
        const float p = expf(dot_q_k_turboquant(pq, kv_slots[s]) * softmax_scale - max_l);
        lane_denom += p;
    }
    const float denom = wave32_dpp_reduce_sum(lane_denom);
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    if (lane == 0) {
        for (int s = 0; s < seq_len; ++s) {
            const float p = expf(dot_q_k_turboquant(pq, kv_slots[s]) * softmax_scale - max_l) * inv_d;
            accum_v_packed(p, kv_slots[s], smem_acc);
        }
    }
    __syncthreads();

    if (lane < kNumBlocks) {
        polar_unrotate_64(&smem_acc[lane * kBlockDims], out_vec + lane * kBlockDims, static_cast<uint32_t>(200 + lane));
    }
}
#endif

constexpr double effective_payload_bits_per_elem() {
    return (static_cast<double>(kSlotPayloadBytes) * 8.0) / static_cast<double>(2 * kHeadDim);
}

constexpr double effective_total_bits_per_elem() {
    return (static_cast<double>(kSlotBytes) * 8.0) / static_cast<double>(2 * kHeadDim);
}

constexpr uint64_t compute_kv_footprint_bytes(uint64_t seq_len, uint32_t num_layers, uint32_t num_kv_heads) {
    return seq_len * static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_kv_heads) * kSlotBytes;
}

constexpr double compression_ratio_vs_fp16() {
    return static_cast<double>(kFp16SlotBytes) / static_cast<double>(kSlotBytes);
}

}  // namespace strata::turboquant_polar_qjl
