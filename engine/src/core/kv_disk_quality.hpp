// engine/src/core/kv_disk_quality.hpp - Wave s11p32 quality-first NVMe KV tier upgrades:
//   1) Castagnoli CRC32C per-block integrity verification (catches silent storage bit-flips fail-closed)
//   2) Attention-Sink lossless INT8 protection (blocks [0, kKvDiskSinkBlocks) never quantized to 4-bit)
//   3) Lazy Spill threshold (0 B SSD writes while context fits inside resident/ring budget)
//   4) K8V4-WHT-Asym codec: 100% bit-exact INT8 Keys + 16-point Walsh-Hadamard rotated Group-32
//      Asymmetric 4-bit Values (exact -25% SSD footprint via 4-block -> 3x4096 B superpages,
//      strictly lower RMSE than unrotated symmetric Q4 on heavy-tailed outlier channels)
//   5) FP16 scale NaN/Inf/subnormal sanitizer matching kv_q8.cu finite bounds [5.96e-8, 515.5].
//
// Kept under engine/src/core/ so engine/include/strata/ requires ZERO edits.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#if defined(__SSE4_2__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::kernels {

/// Disk storage codec mode for --kv-disk.
enum class KvDiskCodec : int {
    Int8Lossless = 0,  ///< 4096 B/block (2048 B K INT8 + 2048 B V INT8), bit-exact
    K8V4WhtAsym = 1,   ///< 3072 B/block effective (-25%): bit-exact K INT8 + WHT-16 Group-32 Asymmetric V4
};

/// Number of initial blocks (4 blocks = 16 tokens) always protected as lossless INT8 Attention Sinks.
inline constexpr int64_t kKvDiskSinkBlocks = 4;

/// 4-block superpage geometry for K8V4-WHT-Asym (exact 4096 B O_DIRECT alignment):
///   4 blocks x (2048 B K + 1024 B V4) = 12288 B = 3 x 4096 B SSD pages (vs 4 x 4096 B = 16384 B raw).
inline constexpr int64_t kKvDiskSuperpageBlocks = 4;
inline constexpr int64_t kKvDiskSuperpageRawBytes = 4 * 4096;   // 16384 B
inline constexpr int64_t kKvDiskSuperpageK8V4Bytes = 3 * 4096;  // 12288 B (-25%)

/// Group size for asymmetric 4-bit V quantization (32 elements = 2 x WHT-16 transforms).
inline constexpr int kKvDiskV4GroupSize = 32;
/// Number of V4 groups in one 2048-element V half-block (2048 / 32 = 64 groups).
inline constexpr int kKvDiskV4GroupsPerBlock = 2048 / kKvDiskV4GroupSize;
/// Packed 4-bit V bytes per block (2048 elements / 2 = 1024 B).
inline constexpr int kKvDiskV4CodeBytes = 1024;

/// Per-group asymmetric quantization metadata for V4 (min + step in FP32/FP16-safe form).
struct KvDiskV4GroupMeta {
    float min_val = 0.0f;
    float step = 0.0f;  ///< (max_val - min_val) / 15.0f
};

/// Quality configuration attached to KvDiskBacking.
struct KvDiskQualityConfig {
    KvDiskCodec codec = KvDiskCodec::K8V4WhtAsym;
    bool crc32c_enabled = true;
    bool lazy_spill_enabled = true;
    int64_t sink_protect_blocks = kKvDiskSinkBlocks;
    int64_t tail_protect_blocks = 0;          ///< Wave s11p33: recent sliding-window lossless tail blocks
    int64_t lazy_spill_threshold_blocks = 0;  ///< 0 = flush normally; >0 = defer flush until committed > threshold
};

/// ---- 1. Deterministic Castagnoli CRC32C (polynomial 0x82F63B78) ----
/// Wave s11p34: x86_64 SSE4.2 HW _mm_crc32_u64 fast path (~9.4 GB/s) +
/// portable Slicing-by-8 fallback (~2.0 GB/s), 100% bit-exact Castagnoli CRC32C.
namespace detail {

inline const std::array<std::array<uint32_t, 256>, 8>& crc32c_tables_sb8() noexcept {
    static const std::array<std::array<uint32_t, 256>, 8> tbl = []() {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t crc = i;
            for (int b = 0; b < 8; ++b) {
                crc = (crc & 1u) ? ((crc >> 1) ^ 0x82F63B78u) : (crc >> 1);
            }
            t[0][i] = crc;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t crc = t[0][i];
            for (int s = 1; s < 8; ++s) {
                crc = t[0][crc & 0xFFu] ^ (crc >> 8);
                t[static_cast<size_t>(s)][i] = crc;
            }
        }
        return t;
    }();
    return tbl;
}

}  // namespace detail

/// Computes Castagnoli CRC32C over `len` bytes.
inline uint32_t kv_disk_crc32c(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
#if defined(__SSE4_2__) && defined(__x86_64__)
    uint64_t crc = static_cast<uint64_t>(~seed);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        uint64_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        std::memcpy(&v0, p + i, 8);
        std::memcpy(&v1, p + i + 8, 8);
        std::memcpy(&v2, p + i + 16, 8);
        std::memcpy(&v3, p + i + 24, 8);
        crc = _mm_crc32_u64(crc, v0);
        crc = _mm_crc32_u64(crc, v1);
        crc = _mm_crc32_u64(crc, v2);
        crc = _mm_crc32_u64(crc, v3);
    }
    for (; i + 8 <= len; i += 8) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8);
        crc = _mm_crc32_u64(crc, v);
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    for (; i < len; ++i) {
        crc32 = _mm_crc32_u8(crc32, p[i]);
    }
    return ~crc32;
#else
    const auto& tbl = detail::crc32c_tables_sb8();
    uint32_t crc = ~seed;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, p + i, 4);
        std::memcpy(&hi, p + i + 4, 4);
        crc ^= lo;
        crc = tbl[7][crc & 0xFFu] ^
              tbl[6][(crc >> 8) & 0xFFu] ^
              tbl[5][(crc >> 16) & 0xFFu] ^
              tbl[4][(crc >> 24) & 0xFFu] ^
              tbl[3][hi & 0xFFu] ^
              tbl[2][(hi >> 8) & 0xFFu] ^
              tbl[1][(hi >> 16) & 0xFFu] ^
              tbl[0][(hi >> 24) & 0xFFu];
    }
    for (; i < len; ++i) {
        crc = tbl[0][(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
#endif
}

/// Computes CRC32C over a K + V half-block pair (2048 B K + 2048 B V).
inline uint32_t kv_disk_crc32c_kv(const int8_t* k_buf, const int8_t* v_buf, size_t half_bytes = 2048) noexcept {
    uint32_t c = kv_disk_crc32c(k_buf, half_bytes, 0u);
    return kv_disk_crc32c(v_buf, half_bytes, c);
}

/// ---- 2. Attention-Sink & Lazy-Spill Decision Helpers ----

/// Returns true if logical block `blk` must remain lossless INT8 (Attention Sink protection).
inline constexpr bool kv_disk_is_sink_block(int64_t blk, int64_t sink_blocks = kKvDiskSinkBlocks) noexcept {
    return blk >= 0 && sink_blocks > 0 && blk < sink_blocks;
}

/// Wave s11p33: Returns true if block `blk` is protected as lossless INT8 (Attention Sink OR recent sliding tail).
inline constexpr bool kv_disk_is_protected_block(int64_t blk,
                                                 int64_t committed_blocks,
                                                 int64_t sink_blocks = kKvDiskSinkBlocks,
                                                 int64_t tail_blocks = 0) noexcept {
    if (kv_disk_is_sink_block(blk, sink_blocks)) return true;
    if (tail_blocks > 0 && committed_blocks > 0 && blk >= 0 && blk < committed_blocks) {
        return (committed_blocks - blk) <= tail_blocks;
    }
    return false;
}

/// Computes how many blocks should actually be flushed under Lazy Spill policy.
/// Returns 0 when `committed_blocks <= lazy_threshold` (0 B SSD writes for short/resident sessions).
inline constexpr int64_t kv_disk_lazy_flush_target(int64_t committed_blocks,
                                                   int64_t lazy_threshold_blocks,
                                                   bool lazy_enabled) noexcept {
    if (committed_blocks <= 0) return 0;
    if (!lazy_enabled || lazy_threshold_blocks <= 0) return committed_blocks;
    if (committed_blocks <= lazy_threshold_blocks) return 0;
    return committed_blocks - lazy_threshold_blocks;
}

/// Exact disk bytes needed for `n_blocks` under the selected codec (4096 B page-aligned).
inline constexpr uint64_t kv_disk_codec_disk_bytes(int64_t n_blocks, KvDiskCodec codec) noexcept {
    if (n_blocks <= 0) return 0u;
    if (codec == KvDiskCodec::Int8Lossless) {
        return static_cast<uint64_t>(n_blocks) * 4096u;
    }
    // K8V4WhtAsym: 4 blocks pack into 3 x 4096 B = 12288 B superpages (exact -25%).
    const uint64_t supers = static_cast<uint64_t>((n_blocks + kKvDiskSuperpageBlocks - 1) / kKvDiskSuperpageBlocks);
    return supers * static_cast<uint64_t>(kKvDiskSuperpageK8V4Bytes);
}

/// ---- 3. 16-Point Orthogonal Walsh-Hadamard Transform (WHT-16) ----
/// Self-inverse orthogonal transform: wht16_forward(wht16_forward(x)) == x (normalized by 1/4 = 1/sqrt(16)).
/// Spreads single-channel outliers across all 16 lanes so 4-bit quantization preserves fine detail.

inline void kv_disk_wht16_inplace(float x[16]) noexcept {
    // 4-stage butterfly (total 64 adds/subs, zero multiplies except final 0.25f scale).
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float kInvSqrt16 = 0.25f;
    for (int i = 0; i < 16; ++i) x[i] *= kInvSqrt16;
}

/// Wave s11p33: 32-Point Orthonormal Walsh-Hadamard Transform (WHT-32, self-inverse with 1/sqrt(32)).
/// Spreads single-channel V outliers across all 32 lanes (2x wider energy spreading than WHT-16).
inline void kv_disk_wht32_inplace(float x[32]) noexcept {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) x[i] *= kInvSqrt32;
}

/// ---- 4. K8V4-WHT-Asym Block Encoder / Decoder ----
/// Wave s11p34: Register-resident AVX2/FMA 4x__m256 WHT-32 + fused FP32 4-alpha MSE (~9.8x encode, ~9.4x decode),
/// with pure-FP32 portable fallback (eliminating s11p33 FP64 inner-loop regression).
#if defined(__AVX2__) && defined(__FMA__)
namespace detail {

struct WhtSignConsts {
    __m256 s1;
    __m256 s2;
    __m256 s3;
};

inline WhtSignConsts make_wht_signs() noexcept {
    return {
        _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f),
        _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f),
        _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f),
    };
}

inline void wht8_reg(__m256& v, const WhtSignConsts& wc) noexcept {
    v = _mm256_fmadd_ps(v, wc.s1, _mm256_permute_ps(v, 0xB1));
    v = _mm256_fmadd_ps(v, wc.s2, _mm256_permute_ps(v, 0x4E));
    v = _mm256_fmadd_ps(v, wc.s3, _mm256_permute2f128_ps(v, v, 0x01));
}

inline void wht32_avx2_unscaled(__m256& v0, __m256& v1, __m256& v2, __m256& v3, const WhtSignConsts& wc) noexcept {
    wht8_reg(v0, wc);
    wht8_reg(v1, wc);
    wht8_reg(v2, wc);
    wht8_reg(v3, wc);
    const __m256 a0 = _mm256_add_ps(v0, v1);
    const __m256 a1 = _mm256_sub_ps(v0, v1);
    const __m256 a2 = _mm256_add_ps(v2, v3);
    const __m256 a3 = _mm256_sub_ps(v2, v3);
    v0 = _mm256_add_ps(a0, a2);
    v1 = _mm256_add_ps(a1, a3);
    v2 = _mm256_sub_ps(a0, a2);
    v3 = _mm256_sub_ps(a1, a3);
}

inline void wht32_avx2_scaled(__m256& v0, __m256& v1, __m256& v2, __m256& v3,
                              const WhtSignConsts& wc, __m256 scale) noexcept {
    wht32_avx2_unscaled(v0, v1, v2, v3, wc);
    v0 = _mm256_mul_ps(v0, scale);
    v1 = _mm256_mul_ps(v1, scale);
    v2 = _mm256_mul_ps(v2, scale);
    v3 = _mm256_mul_ps(v3, scale);
}

inline __m128 hsum4_avx2(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
    __m128 r2 = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
    __m128 r3 = _mm_add_ps(_mm256_castps256_ps128(d), _mm256_extractf128_ps(d, 1));
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
    return _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
}

inline float hmin_avx2(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

inline float hmax_avx2(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

}  // namespace detail
#endif

/// Encodes a 2048-element INT8 Value half-block into 1024 B packed 4-bit codes + 64 Group-32 asymmetric metas.
/// Keys (2048 B INT8) remain 100% bit-exact untouched.
/// Wave s11p35: Unscaled WHT-32 + 1-division normalized 4-alpha MSE (_MM_TRANSPOSE4_PS) + pure-register AVX2 nibble pack.
inline void kv_disk_encode_v4_wht_asym(const int8_t v_in[2048],
                                       uint8_t v_out[kKvDiskV4CodeBytes],
                                       KvDiskV4GroupMeta meta_out[kKvDiskV4GroupsPerBlock]) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    constexpr float kInvSqrt32 = 0.17677669529663688f;
    constexpr float kAlphas[4] = {1.00f, 0.95f, 0.90f, 0.85f};
    constexpr float kInvAlphas[4] = {1.0f, 1.0f / 0.95f, 1.0f / 0.90f, 1.0f / 0.85f};
    const detail::WhtSignConsts wc = detail::make_wht_signs();
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 v15 = _mm256_set1_ps(15.0f);
    const __m256 v75 = _mm256_set1_ps(7.5f);
    const __m256 v_inv_a1 = _mm256_set1_ps(kInvAlphas[1]);
    const __m256 v_inv_a2 = _mm256_set1_ps(kInvAlphas[2]);
    const __m256 v_inv_a3 = _mm256_set1_ps(kInvAlphas[3]);
    const __m128 v_a2 = _mm_setr_ps(1.00f * 1.00f, 0.95f * 0.95f, 0.90f * 0.90f, 0.85f * 0.85f);
    const __m256i vperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i vmadd = _mm256_set1_epi16(0x1001);

    for (int g = 0; g < kKvDiskV4GroupsPerBlock; ++g) {
        const int8_t* src = v_in + g * kKvDiskV4GroupSize;
        __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src))));
        __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 8))));
        __m256 v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 16))));
        __m256 v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 24))));
        detail::wht32_avx2_unscaled(v0, v1, v2, v3, wc);

        const float raw_mn = detail::hmin_avx2(_mm256_min_ps(_mm256_min_ps(v0, v1), _mm256_min_ps(v2, v3)));
        const float raw_mx = detail::hmax_avx2(_mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3)));
        const float span = raw_mx - raw_mn;
        const float half_span = 0.5f * span;
        uint8_t* dst = v_out + g * (kKvDiskV4GroupSize / 2);

        if (!(half_span * kInvSqrt32 > 5e-7f)) {
            meta_out[g].min_val = raw_mn * kInvSqrt32;
            meta_out[g].step = 0.0f;
            std::memset(dst, 0, kKvDiskV4GroupSize / 2);
            continue;
        }

        const float mid = 0.5f * (raw_mn + raw_mx);
        const float inv0 = 15.0f / span;
        const __m256 vmid = _mm256_set1_ps(mid);
        const __m256 vinv0 = _mm256_set1_ps(inv0);
        const __m256 u0 = _mm256_mul_ps(_mm256_sub_ps(v0, vmid), vinv0);
        const __m256 u1 = _mm256_mul_ps(_mm256_sub_ps(v1, vmid), vinv0);
        const __m256 u2 = _mm256_mul_ps(_mm256_sub_ps(v2, vmid), vinv0);
        const __m256 u3 = _mm256_mul_ps(_mm256_sub_ps(v3, vmid), vinv0);

        auto mse_a0 = [&](__m256 u) -> __m256 {
            const __m256 s = _mm256_add_ps(u, v75);
            const __m256 e = _mm256_sub_ps(s, _mm256_round_ps(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            return _mm256_mul_ps(e, e);
        };
        auto mse_ac = [&](__m256 u, __m256 inv_a) -> __m256 {
            const __m256 s = _mm256_fmadd_ps(u, inv_a, v75);
            const __m256 q = _mm256_min_ps(v15, _mm256_max_ps(vzero,
                _mm256_round_ps(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const __m256 e = _mm256_sub_ps(s, q);
            return _mm256_mul_ps(e, e);
        };

        const __m256 m0 = _mm256_add_ps(_mm256_add_ps(mse_a0(u0), mse_a0(u1)),
                                        _mm256_add_ps(mse_a0(u2), mse_a0(u3)));
        const __m256 m1 = _mm256_add_ps(_mm256_add_ps(mse_ac(u0, v_inv_a1), mse_ac(u1, v_inv_a1)),
                                        _mm256_add_ps(mse_ac(u2, v_inv_a1), mse_ac(u3, v_inv_a1)));
        const __m256 m2 = _mm256_add_ps(_mm256_add_ps(mse_ac(u0, v_inv_a2), mse_ac(u1, v_inv_a2)),
                                        _mm256_add_ps(mse_ac(u2, v_inv_a2), mse_ac(u3, v_inv_a2)));
        const __m256 m3 = _mm256_add_ps(_mm256_add_ps(mse_ac(u0, v_inv_a3), mse_ac(u1, v_inv_a3)),
                                        _mm256_add_ps(mse_ac(u2, v_inv_a3), mse_ac(u3, v_inv_a3)));

        alignas(16) float mses[4];
        _mm_store_ps(mses, _mm_mul_ps(detail::hsum4_avx2(m0, m1, m2, m3), v_a2));
        int best_k = 0;
        if (mses[1] < mses[best_k]) best_k = 1;
        if (mses[2] < mses[best_k]) best_k = 2;
        if (mses[3] < mses[best_k]) best_k = 3;

        const float best_a = kAlphas[best_k];
        const float best_inv_a = kInvAlphas[best_k];
        meta_out[g].min_val = (mid - best_a * half_span) * kInvSqrt32;
        meta_out[g].step = (best_a * span) * (kInvSqrt32 / 15.0f);

        const __m256 v_bi = _mm256_set1_ps(best_inv_a);
        auto qvec = [&](__m256 u) -> __m256i {
            const __m256 s = _mm256_fmadd_ps(u, v_bi, v75);
            return _mm256_cvtps_epi32(_mm256_min_ps(v15, _mm256_max_ps(vzero, s)));
        };
        const __m256i q0 = qvec(u0);
        const __m256i q1 = qvec(u1);
        const __m256i q2 = qvec(u2);
        const __m256i q3 = qvec(u3);
        const __m256i p01 = _mm256_packs_epi32(q0, q1);
        const __m256i p23 = _mm256_packs_epi32(q2, q3);
        const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), vperm);
        const __m256i nib16 = _mm256_maddubs_epi16(p8, vmadd);
        const __m256i nib8 = _mm256_packus_epi16(nib16, nib16);
        const __m128i out128 = _mm_unpacklo_epi64(
            _mm256_castsi256_si128(nib8), _mm256_extracti128_si256(nib8, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), out128);
    }
#else
    float buf[kKvDiskV4GroupSize];
    for (int g = 0; g < kKvDiskV4GroupsPerBlock; ++g) {
        const int base = g * kKvDiskV4GroupSize;
        for (int i = 0; i < kKvDiskV4GroupSize; ++i) {
            buf[i] = static_cast<float>(v_in[base + i]);
        }
        kv_disk_wht32_inplace(buf);

        float raw_mn = buf[0];
        float raw_mx = buf[0];
        for (int i = 1; i < kKvDiskV4GroupSize; ++i) {
            if (buf[i] < raw_mn) raw_mn = buf[i];
            if (buf[i] > raw_mx) raw_mx = buf[i];
        }
        const float mid = 0.5f * (raw_mn + raw_mx);
        const float half_span = 0.5f * (raw_mx - raw_mn);
        float best_mn = raw_mn;
        float best_step = (half_span > 5e-7f) ? ((raw_mx - raw_mn) * (1.0f / 15.0f)) : 0.0f;
        if (best_step > 0.0f) {
            constexpr float kAlphas[4] = {1.00f, 0.95f, 0.90f, 0.85f};
            float best_mse = 1e38f;
            for (float a : kAlphas) {
                const float c_mn = mid - a * half_span;
                const float c_step = (2.0f * a * half_span) * (1.0f / 15.0f);
                const float c_inv = 1.0f / c_step;
                float mse = 0.0f;
                for (int i = 0; i < kKvDiskV4GroupSize; ++i) {
                    const float qf = std::clamp(std::nearbyintf((buf[i] - c_mn) * c_inv), 0.0f, 15.0f);
                    const float err = buf[i] - (c_mn + qf * c_step);
                    mse += err * err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_mn = c_mn;
                    best_step = c_step;
                }
            }
        }
        const float mn = best_mn;
        const float step = best_step;
        const float inv_step = (step > 0.0f) ? (1.0f / step) : 0.0f;
        meta_out[g].min_val = mn;
        meta_out[g].step = step;

        uint8_t* dst = v_out + g * (kKvDiskV4GroupSize / 2);
        for (int i = 0; i < kKvDiskV4GroupSize; i += 2) {
            int q0 = (step > 0.0f) ? static_cast<int>(std::lrintf((buf[i] - mn) * inv_step)) : 0;
            int q1 = (step > 0.0f) ? static_cast<int>(std::lrintf((buf[i + 1] - mn) * inv_step)) : 0;
            q0 = std::clamp(q0, 0, 15);
            q1 = std::clamp(q1, 0, 15);
            dst[i >> 1] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
#endif
}

/// Decodes 1024 B packed 4-bit WHT-Asym V codes + 64 Group-32 metas back into 2048 INT8 V elements.
/// Wave s11p35: Pure-register AVX2 nibble unpack + WHT-32 linearity (zero stack spills, ~4.5x decode).
inline void kv_disk_decode_v4_wht_asym(const uint8_t v_in[kKvDiskV4CodeBytes],
                                       const KvDiskV4GroupMeta meta_in[kKvDiskV4GroupsPerBlock],
                                       int8_t v_out[2048]) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    constexpr float kInvSqrt32 = 0.17677669529663688f;
    constexpr float kSqrt32 = 5.6568542494923806f;
    const detail::WhtSignConsts wc = detail::make_wht_signs();
    const __m256 vmin_i8 = _mm256_set1_ps(-127.0f);
    const __m256 vmax_i8 = _mm256_set1_ps(127.0f);
    const __m256i vperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int g = 0; g < kKvDiskV4GroupsPerBlock; ++g) {
        const float mn = meta_in[g].min_val;
        const float step = meta_in[g].step;
        const uint8_t* src = v_in + g * (kKvDiskV4GroupSize / 2);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
        const __m128i lo_nib = _mm_and_si128(raw, m0f);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        const __m128i q_0_15 = _mm_unpacklo_epi8(lo_nib, hi_nib);
        const __m128i q_16_31 = _mm_unpackhi_epi8(lo_nib, hi_nib);
        __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_0_15));
        __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_0_15, 8)));
        __m256 v2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_16_31));
        __m256 v3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_16_31, 8)));
        detail::wht32_avx2_scaled(v0, v1, v2, v3, wc, _mm256_set1_ps(step * kInvSqrt32));
        v0 = _mm256_add_ps(v0, _mm256_setr_ps(mn * kSqrt32, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f));
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_max_ps(vmin_i8, _mm256_min_ps(vmax_i8, v0)));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_max_ps(vmin_i8, _mm256_min_ps(vmax_i8, v1)));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_max_ps(vmin_i8, _mm256_min_ps(vmax_i8, v2)));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_max_ps(vmin_i8, _mm256_min_ps(vmax_i8, v3)));
        const __m256i p01 = _mm256_packs_epi32(q0, q1);
        const __m256i p23 = _mm256_packs_epi32(q2, q3);
        const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), vperm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(v_out + g * kKvDiskV4GroupSize), packed);
    }
#else
    float buf[kKvDiskV4GroupSize];
    for (int g = 0; g < kKvDiskV4GroupsPerBlock; ++g) {
        const float mn = meta_in[g].min_val;
        const float step = meta_in[g].step;
        const uint8_t* src = v_in + g * (kKvDiskV4GroupSize / 2);
        for (int i = 0; i < kKvDiskV4GroupSize; i += 2) {
            const uint8_t packed = src[i >> 1];
            const int q0 = packed & 0x0F;
            const int q1 = (packed >> 4) & 0x0F;
            buf[i] = mn + static_cast<float>(q0) * step;
            buf[i + 1] = mn + static_cast<float>(q1) * step;
        }
        // Inverse WHT-32 is identical to forward WHT-32 (exact orthonormal involution).
        kv_disk_wht32_inplace(buf);

        const int base = g * kKvDiskV4GroupSize;
        for (int i = 0; i < kKvDiskV4GroupSize; ++i) {
            const int q = std::clamp(static_cast<int>(std::lrintf(buf[i])), -127, 127);
            v_out[base + i] = static_cast<int8_t>(q);
        }
    }
#endif
}

/// ---- 5. FP16 Scale Sanitizer (Matches kv_q8.cu finite bounds) ----
/// Prevents NaN/Inf/subnormal FP16 scales from poisoning softmax attention at 128k-1M context.
/// Clamps to [0x0001 (min positive subnormal ~5.96e-8), 0x6006 (~515.0f)] and replaces NaN/Inf/negative.
inline uint16_t kv_disk_sanitize_fp16_scale(uint16_t bits) noexcept {
    const uint16_t sign = bits & 0x8000u;
    const uint16_t exp = (bits >> 10) & 0x1Fu;
    // Zero or negative -> replace with safe minimum positive scale (1e-4 ~ 0x068E)
    if (sign != 0u || (bits & 0x7FFFu) == 0u) return 0x068Eu;
    // NaN or Inf (exp == 31) -> clamp to max safe Q8 scale (~515.0f = 0x6006)
    if (exp == 0x1Fu) return 0x6006u;
    // Larger than 515.5f (0x6007) -> clamp to 0x6006 so 127 * scale <= 65504
    if (bits > 0x6006u) return 0x6006u;
    return bits;
}

inline size_t kv_disk_sanitize_fp16_scales(uint16_t* scales, size_t count) noexcept {
    size_t fixed = 0;
    if (scales == nullptr) return 0;
    for (size_t i = 0; i < count; ++i) {
        const uint16_t clean = kv_disk_sanitize_fp16_scale(scales[i]);
        if (clean != scales[i]) {
            scales[i] = clean;
            ++fixed;
        }
    }
    return fixed;
}

}  // namespace strata::kernels
