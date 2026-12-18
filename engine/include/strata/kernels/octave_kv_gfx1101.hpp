// engine/include/strata/kernels/octave_kv_gfx1101.hpp
// PR #19 Lane 02: hardened Octave KV quantization/dequantization against zero/subnormal/NaN/Inf,
// Wave32/RDNA 3 (gfx1101, 60 CUs, 64 MiB MALL) split planning, and 4K-1M context budget helpers
// for both Qwen4-35B-A3B (10 QSA x 2 KV heads) and Qwen4-27B Dense (16 QSA x 4 KV heads).
// Strictly opt-in default OFF (`STRATA_OCTAVE_KV_GFX1101=1`), zero `ink_*` changes.
#ifndef STRATA_KERNELS_OCTAVE_KV_GFX1101_HPP
#define STRATA_KERNELS_OCTAVE_KV_GFX1101_HPP

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_OCTAVE_HD __host__ __device__ __forceinline__
#else
#define STRATA_OCTAVE_HD inline
#endif

namespace strata {
namespace kernels {
namespace octave_gfx1101 {

// Opt-in runtime toggle (default OFF)
inline bool octave_kv_gfx1101_enabled() {
    return strata::common::is_exact_one(
        strata::common::default_env_lookup("STRATA_OCTAVE_KV_GFX1101"));
}

// Verified AMD ROCM_OCTAVE constants (vLLM PR #59774 / Dec 4, 2026 ROCm Blog)
constexpr int   kHeadDim       = 256;
constexpr int   kRopeDim       = 64;     // partial_rotary_factor = 0.25 (Qwen3.5/3.8/4)
constexpr int   kHadamardBlock = 64;
constexpr float kLutOne        = 64.0f;  // Fixed-point divisor keeping scales out of fp16 subnormals
constexpr float kLutMult3      = 59.0f;
constexpr float kLutMult4      = 46.0f;
constexpr uint32_t kSignSeed   = 0x5E17u;

// FP16 representable finite bounds for stored Octave scale
constexpr float kScaleFp16MinSubnormal = 5.960464477539063e-8f;  // 2^-24
constexpr float kScaleFp16MaxFinite    = 65504.0f;               // max finite fp16

// RX 7800 XT (gfx1101) has 60 CUs (vs 96 CUs on gfx1100 -> 192 splits).
// 120 splits = 2 splits/CU (exact load balance on gfx1101).
constexpr int kGfx1101ComputeUnits = static_cast<int>(strata::common::Gfx1101HardwareSpec::kNumCus);
constexpr int kGfx1101WaveSize     = static_cast<int>(strata::common::Gfx1101HardwareSpec::kWaveSize);
constexpr int kGfx1101WmmaSplits   = kGfx1101ComputeUnits * 2;

// Slot sizes in bytes per (token * kv_head) at head_dim = 256
constexpr int kSlotBytesK3V3Compact = 196;
constexpr int kSlotBytesK3V3        = 216;
constexpr int kSlotBytesK3V4        = 248;

// Protected FP16 window constants (4 BOS sink + 64 recent local tokens)
constexpr int64_t kProtectedSinkTokens  = 4;
constexpr int64_t kProtectedLocalTokens = 64;

// Exact 8-level Gaussian Lloyd-Max 3-bit codebook & packed v_perm_b32 words
constexpr int8_t  kLut3[8]   = {-127, -79, -45, -14, 14, 45, 79, 127};
constexpr float   kThr3[7]   = {-103.f, -62.f, -29.5f, 0.f, 29.5f, 62.f, 103.f};
constexpr uint32_t kLut3Lo   = 0xF2D3B181u;  // -127, -79, -45, -14
constexpr uint32_t kLut3Hi   = 0x7F4F2D0Eu;  //   14,  45,  79, 127

// Exact 16-level Gaussian Lloyd-Max 4-bit codebook & packed v_perm_b32 words
constexpr int8_t  kLut4[16]  = {-126, -95, -74, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 74, 95, 126};
constexpr float   kThr4[15]  = {-110.5f, -84.5f, -66.f, -50.5f, -36.5f, -24.f, -12.f, 0.f,
                                 12.f, 24.f, 36.5f, 50.5f, 66.f, 84.5f, 110.5f};
constexpr uint32_t kLut4_0   = 0xC6B6A182u;  // -126, -95, -74, -58
constexpr uint32_t kLut4_1   = 0xFAEEE2D5u;  //  -43, -30, -18,  -6
constexpr uint32_t kLut4_2   = 0x2B1E1206u;  //    6,  18,  30,  43
constexpr uint32_t kLut4_3   = 0x7E5F4A3Au;  //   58,  74,  95, 126

// Model geometry spec for Octave KV footprint calculation (Qwen4-35B-A3B & Qwen4-27B Dense)
struct OctaveKvModelSpec {
    int64_t n_qsa_layers;
    int64_t n_head_kv;
    int64_t head_dim;
    int64_t rope_dim;
    int64_t fp16_sink_tokens;
    int64_t fp16_local_win;
};

constexpr OctaveKvModelSpec kQwen4_35BA3BSpec = {
    10,  // 10 QSA layers (out of 40 total)
    2,   // 2 KV heads
    256, // head_dim
    64,  // partial RoPE dim
    kProtectedSinkTokens,
    kProtectedLocalTokens
};

constexpr OctaveKvModelSpec kQwen4_27BDenseSpec = {
    16,  // 16 QSA layers (out of 64 total)
    4,   // 4 KV heads (GQA 24:4)
    256, // head_dim
    64,  // partial RoPE dim
    kProtectedSinkTokens,
    kProtectedLocalTokens
};

inline constexpr uint64_t octave_kv_slot_bytes_per_cell(int64_t n_head_kv,
                                                        int slot_bytes_per_head = kSlotBytesK3V4) noexcept {
    if (n_head_kv <= 0 || slot_bytes_per_head <= 0) return 0u;
    return static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(slot_bytes_per_head);
}

inline uint64_t octave_kv_total_bytes(int64_t ctx_tokens,
                                      const OctaveKvModelSpec& spec,
                                      int slot_bytes_per_head = kSlotBytesK3V4) noexcept {
    if (ctx_tokens <= 0 || spec.n_qsa_layers <= 0 || spec.n_head_kv <= 0 || spec.head_dim <= 0) return 0u;
    const uint64_t bpc = octave_kv_slot_bytes_per_cell(spec.n_head_kv, slot_bytes_per_head);
    const uint64_t fp16_bpc = static_cast<uint64_t>(spec.n_head_kv * spec.head_dim * 2 * 2);
    const int64_t protected_toks = std::min(ctx_tokens, spec.fp16_sink_tokens + spec.fp16_local_win);
    const uint64_t quant_toks = static_cast<uint64_t>(ctx_tokens - protected_toks);
    const uint64_t per_layer = quant_toks * bpc + static_cast<uint64_t>(protected_toks) * fp16_bpc;
    return static_cast<uint64_t>(spec.n_qsa_layers) * per_layer;
}

inline bool octave_kv_fits_budget(int64_t ctx_tokens,
                                  const OctaveKvModelSpec& spec,
                                  uint64_t max_bytes,
                                  int slot_bytes_per_head = kSlotBytesK3V4) noexcept {
    return octave_kv_total_bytes(ctx_tokens, spec, slot_bytes_per_head) <= max_bytes;
}

// Adaptive RDNA 3 (gfx1101, 60 CUs, Wave32) split-KV count across 4K..1M contexts:
// avoids oversplitting at short 4K contexts while saturating all 60 CUs (2 splits/CU = 120) at long contexts.
inline constexpr int gfx1101_wmma_splits_for_ctx(int64_t ctx_tokens) noexcept {
    if (ctx_tokens <= 4096)  return 30;                  // 0.5 split/CU (136+ tokens/split)
    if (ctx_tokens <= 16384) return kGfx1101ComputeUnits; // 60 splits = 1 split/CU
    return kGfx1101WmmaSplits;                           // 120 splits = 2 splits/CU (32K..1M)
}

// Target-guard helper: accepts both gfx1100 and gfx1101 (Navi 32 / RX 7800 XT)
inline bool is_octave_rdna3_arch_supported(const char* gcn_arch_name) {
    if (gcn_arch_name == nullptr) return false;
    return std::strncmp(gcn_arch_name, "gfx1100", 7) == 0 ||
           std::strncmp(gcn_arch_name, strata::common::kTargetGpuArch, 7) == 0;
}

// Single-instruction v_perm_b32 on AMDGCN device with bit-exact host/CUDA emulation
STRATA_OCTAVE_HD uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t s = (sel >> (8 * i)) & 0xFFu;
        uint8_t byte_val = 0;
        if (s < 4u) {
            byte_val = static_cast<uint8_t>((lo >> (8u * s)) & 0xFFu);
        } else if (s < 8u) {
            byte_val = static_cast<uint8_t>((hi >> (8u * (s - 4u))) & 0xFFu);
        } else if (s == 0x0Cu) {
            byte_val = 0x00u;
        }
        out |= (static_cast<uint32_t>(byte_val) << (8 * i));
    }
    return out;
#endif
}

// Unpack 4 packed 3-bit codes (each in a byte of `codes`, range 0..7) via 1 v_perm_b32
STRATA_OCTAVE_HD uint32_t unpack_lut3_4x(uint32_t codes_4bytes) {
    return perm_b32(kLut3Hi, kLut3Lo, codes_4bytes & 0x07070707u);
}

// Unpack 4 packed 4-bit codes (each in a byte of `codes`, range 0..15) via 2 v_perm_b32
STRATA_OCTAVE_HD uint32_t unpack_lut4_4x(uint32_t codes_4bytes) {
    uint32_t lo = perm_b32(kLut4_1, kLut4_0, codes_4bytes & 0x07070707u);
    uint32_t hi = perm_b32(kLut4_3, kLut4_2, codes_4bytes & 0x07070707u);
    uint32_t m  = ((codes_4bytes >> 3) & 0x01010101u) * 0xFFu;
    return (hi & m) | (lo & ~m);
}

// Host+device safe 4-bit Gaussian Lloyd-Max codebook & threshold helpers (mirrors kLut4/kThr4)
STRATA_OCTAVE_HD int8_t lut4_val(uint8_t code) {
    return static_cast<int8_t>(unpack_lut4_4x(static_cast<uint32_t>(code & 0x0Fu)) & 0xFFu);
}

STRATA_OCTAVE_HD float thr4_val(int k) {
    switch (k) {
        case 0:  return -110.5f;
        case 1:  return  -84.5f;
        case 2:  return  -66.0f;
        case 3:  return  -50.5f;
        case 4:  return  -36.5f;
        case 5:  return  -24.0f;
        case 6:  return  -12.0f;
        case 7:  return    0.0f;
        case 8:  return   12.0f;
        case 9:  return   24.0f;
        case 10: return   36.5f;
        case 11: return   50.5f;
        case 12: return   66.0f;
        case 13: return   84.5f;
        default: return  110.5f;
    }
}

STRATA_OCTAVE_HD uint8_t quantize_lut4_code(float y) {
    unsigned int c = 0u;
    c += (y > -110.5f) ? 1u : 0u;
    c += (y >  -84.5f) ? 1u : 0u;
    c += (y >  -66.0f) ? 1u : 0u;
    c += (y >  -50.5f) ? 1u : 0u;
    c += (y >  -36.5f) ? 1u : 0u;
    c += (y >  -24.0f) ? 1u : 0u;
    c += (y >  -12.0f) ? 1u : 0u;
    c += (y >    0.0f) ? 1u : 0u;
    c += (y >   12.0f) ? 1u : 0u;
    c += (y >   24.0f) ? 1u : 0u;
    c += (y >   36.5f) ? 1u : 0u;
    c += (y >   50.5f) ? 1u : 0u;
    c += (y >   66.0f) ? 1u : 0u;
    c += (y >   84.5f) ? 1u : 0u;
    c += (y >  110.5f) ? 1u : 0u;
    return static_cast<uint8_t>(c);
}

// Orthogonal Normalized Fast Walsh-Hadamard Transform in-place (N must be power of 2: 64 or 256)
inline void fwht_inplace(float* x, int n) {
    if (x == nullptr || n <= 0 || (n & (n - 1)) != 0) return;
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                float a = x[j];
                float b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) {
        x[i] *= inv_sqrt_n;
    }
}

// Quantize a rotated block of length B (64 or 256) with norm-preserving scale:
// Guarantees x . x_hat == ||x||_2^2 (prevents ~3% softmax shrinkage at 380K context).
// Hardened: sanitizes NaN/Inf inputs to 0, handles zero/subnormal blocks cleanly, and clamps
// stored scale to finite representable fp16 range [0, 65504].
inline float quantize_block_norm_preserving(
    const float* x, int b_len, int bits, uint8_t* out_codes) {
    if (x == nullptr || out_codes == nullptr || b_len <= 0) return 0.0f;

    double s2 = 0.0;
    for (int i = 0; i < b_len; ++i) {
        const float xi = std::isfinite(x[i]) ? x[i] : 0.0f;
        s2 += static_cast<double>(xi) * static_cast<double>(xi);
    }
    if (s2 <= 0.0 || !std::isfinite(s2)) {
        const uint8_t neutral = (bits == 4) ? 8u : 4u;
        for (int i = 0; i < b_len; ++i) out_codes[i] = neutral;
        return 0.0f;
    }

    const float rms = std::fmax(static_cast<float>(std::sqrt(s2 / static_cast<double>(b_len))), 1e-12f);
    const float mult = (bits == 4) ? kLutMult4 : kLutMult3;

    double dot_num = 0.0;
    for (int i = 0; i < b_len; ++i) {
        const float xi = std::isfinite(x[i]) ? x[i] : 0.0f;
        const float y = xi * (mult / rms);
        unsigned int c = 0u;
        if (bits == 4) {
            for (int k = 0; k < 15; ++k) c += (y > kThr4[k]) ? 1u : 0u;
            dot_num += static_cast<double>(xi) * static_cast<double>(kLut4[c]);
        } else {
            for (int k = 0; k < 7; ++k) c += (y > kThr3[k]) ? 1u : 0u;
            dot_num += static_cast<double>(xi) * static_cast<double>(kLut3[c]);
        }
        out_codes[i] = static_cast<uint8_t>(c);
    }
    if (dot_num <= 0.0 || !std::isfinite(dot_num)) return 0.0f;
    const double raw_scale = (s2 / dot_num) * static_cast<double>(kLutOne);
    if (!std::isfinite(raw_scale) || raw_scale < static_cast<double>(kScaleFp16MinSubnormal)) return 0.0f;
    if (raw_scale > static_cast<double>(kScaleFp16MaxFinite)) return kScaleFp16MaxFinite;
    return static_cast<float>(raw_scale);
}

inline void dequantize_block(
    const uint8_t* codes, int b_len, int bits, float stored_scale, float* out_x) {
    if (codes == nullptr || out_x == nullptr || b_len <= 0) return;
    if (!std::isfinite(stored_scale) || stored_scale <= 0.0f) {
        for (int i = 0; i < b_len; ++i) out_x[i] = 0.0f;
        return;
    }
    const float eff_scale = stored_scale / kLutOne;
    int i = 0;
    for (; i + 4 <= b_len; i += 4) {
        uint32_t packed = static_cast<uint32_t>(codes[i + 0])
                        | (static_cast<uint32_t>(codes[i + 1]) << 8)
                        | (static_cast<uint32_t>(codes[i + 2]) << 16)
                        | (static_cast<uint32_t>(codes[i + 3]) << 24);
        uint32_t vals = (bits == 4) ? unpack_lut4_4x(packed) : unpack_lut3_4x(packed);
        for (int j = 0; j < 4; ++j) {
            int8_t q = static_cast<int8_t>((vals >> (8 * j)) & 0xFFu);
            out_x[i + j] = static_cast<float>(q) * eff_scale;
        }
    }
    for (; i < b_len; ++i) {
        int8_t q = (bits == 4) ? kLut4[codes[i] & 0x0Fu] : kLut3[codes[i] & 0x07u];
        out_x[i] = static_cast<float>(q) * eff_scale;
    }
}

}  // namespace octave_gfx1101
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_OCTAVE_KV_GFX1101_HPP
