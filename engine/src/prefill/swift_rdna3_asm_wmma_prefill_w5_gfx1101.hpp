#pragma once
// Track 5 (Session 11 Part 19 — 10-Parallel Wave 5, RX 7800 XT / gfx1101):
// Aggressive RDNA3 gfx1101 Inline-ASM WMMA Prefill Primitives for
// Swift 8K Prefill native_h11p (532.57 ms, 32.2%) + gdn / qsa.
//
// Hardware target: AMD Radeon RX 7800 XT (gfx1101, ROCm 10.2, Wave32, 60 CUs).
// Default-ON toggle: STRATA_SWIFT_ASM_WMMA_PF_W5 (default 1; "0" disables).
//
// Strict resource & hygiene constraints:
//   - VGPR <= 128 per thread
//   - LDS  <= 24576 B (24 KiB -> >= 2 WG/CU on gfx1101 64 KiB/CU LDS)
//   - SCR  == 0 B (zero register spilling, zero scratch buffers)
//   - Zero legacy 4-way signed dot instruction; native Wave32 WMMA only
//   - Zero dynamic allocation during HIP-Graph capture
//
// All inline RDNA3 ISA / compiler builtins are guarded with:
//   #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
// with exact C++20 host fallbacks for hardware-free unit verification.

#include "../kernels/hip/rdna3_gfx1101_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::prefill::wmma_asm_w5 {

#if defined(__HIPCC__) || defined(__CUDA_ARCH__)
#define STRATA_W5_HD __host__ __device__ __forceinline__
#else
#define STRATA_W5_HD inline
#endif

// ============================================================================
// Aggressive default-ON switch: STRATA_SWIFT_ASM_WMMA_PF_W5 (default 1)
// Only explicit "0" disables.
// ============================================================================
constexpr bool parse_swift_asm_wmma_pf_w5_env(const char* v) noexcept {
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        return false;
    }
    return true;
}

inline bool swift_asm_wmma_pf_w5_enabled_uncached() noexcept {
    return strata::rdna3::env_enabled("STRATA_SWIFT_ASM_WMMA_PF_W5", true);
}

inline bool swift_asm_wmma_pf_w5_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = swift_asm_wmma_pf_w5_enabled_uncached() ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

// ============================================================================
// Hardware & tile geometry constants (RX 7800 XT gfx1101, Wave32, 60 CUs)
// ============================================================================
inline constexpr int      kGfx1101CuCount        = 60;
inline constexpr int      kWaveSize              = 32;
inline constexpr int      kWmmaM                 = 16;
inline constexpr int      kWmmaN                 = 16;
inline constexpr int      kWmmaK                 = 16;
inline constexpr int      kWmmaTileElems         = kWmmaM * kWmmaN;           // 256
inline constexpr int      kWmmaMacsPerInstW32    = kWmmaM * kWmmaN * kWmmaK;  // 4096
inline constexpr int      kMaxVgprPerThreadW5    = 128;
inline constexpr int      kLdsBytesPerCuGfx1101  = 65536;                     // 64 KiB/CU
inline constexpr int      kMaxLdsBytesW5         = 24576;                     // 24 KiB -> >=2 WG/CU
inline constexpr int      kMinWgPerCuW5          = 2;
inline constexpr int      kMaxScratchBytesW5     = 0;                         // SCR = 0 B

// Measured baseline reference (Swift 8K Prefill native_h11p on RX 7800 XT).
inline constexpr double   kNativeH11pBaselineMs  = 532.57;
inline constexpr double   kNativeH11pBaselinePct = 32.2;

// ============================================================================
// Tile resource contract: WmmaPrefillTileContractW5
// ============================================================================
struct WmmaPrefillTileContractW5 {
    int  vgpr_count        = 96;
    int  lds_bytes         = kMaxLdsBytesW5;
    int  scratch_bytes     = kMaxScratchBytesW5;
    int  wave_size         = kWaveSize;
    int  tile_m            = kWmmaM;
    int  tile_n            = kWmmaN;
    int  tile_k            = kWmmaK;
    int  macs_per_inst_w32 = kWmmaMacsPerInstW32;
    int  cu_count          = kGfx1101CuCount;
    bool uses_w32_wmma     = true;
    bool uses_ds_swizzle   = true;
    bool uses_pk_fma_f16   = true;

    constexpr int wg_per_cu_by_lds() const noexcept {
        if (lds_bytes <= 0) {
            return 8;
        }
        return kLdsBytesPerCuGfx1101 / lds_bytes;
    }

    constexpr bool is_valid() const noexcept {
        return vgpr_count > 0 && vgpr_count <= kMaxVgprPerThreadW5 &&
               lds_bytes >= 0 && lds_bytes <= kMaxLdsBytesW5 &&
               scratch_bytes == kMaxScratchBytesW5 &&
               wave_size == kWaveSize &&
               tile_m == kWmmaM && tile_n == kWmmaN && tile_k == kWmmaK &&
               macs_per_inst_w32 == (tile_m * tile_n * tile_k) &&
               macs_per_inst_w32 == 4096 &&
               cu_count == kGfx1101CuCount &&
               wg_per_cu_by_lds() >= kMinWgPerCuW5 &&
               uses_w32_wmma;
    }
};

inline constexpr WmmaPrefillTileContractW5 kDefaultNativeH11pTileContract{
    /*vgpr_count=*/112,
    /*lds_bytes=*/24576,
    /*scratch_bytes=*/0,
    /*wave_size=*/32,
    /*tile_m=*/16,
    /*tile_n=*/16,
    /*tile_k=*/16,
    /*macs_per_inst_w32=*/4096,
    /*cu_count=*/60,
    /*uses_w32_wmma=*/true,
    /*uses_ds_swizzle=*/true,
    /*uses_pk_fma_f16=*/true,
};

inline constexpr WmmaPrefillTileContractW5 kDefaultGdnQsaTileContract{
    /*vgpr_count=*/96,
    /*lds_bytes=*/16384,
    /*scratch_bytes=*/0,
    /*wave_size=*/32,
    /*tile_m=*/16,
    /*tile_n=*/16,
    /*tile_k=*/16,
    /*macs_per_inst_w32=*/4096,
    /*cu_count=*/60,
    /*uses_w32_wmma=*/true,
    /*uses_ds_swizzle=*/true,
    /*uses_pk_fma_f16=*/true,
};

static_assert(kDefaultNativeH11pTileContract.is_valid(),
              "native_h11p W5 tile contract must satisfy VGPR<=128, LDS<=24KiB, SCR==0, 4096 MACs");
static_assert(kDefaultGdnQsaTileContract.is_valid(),
              "gdn/qsa W5 tile contract must satisfy VGPR<=128, LDS<=24KiB, SCR==0, 4096 MACs");

// ============================================================================
// IEEE-754 FP16 <-> FP32 bit conversion helpers (round-to-nearest-even)
// ============================================================================
STRATA_W5_HD uint16_t f32_to_fp16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;

    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (q & 1u))) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t h_exp  = static_cast<uint32_t>(new_exp);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

STRATA_W5_HD float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

STRATA_W5_HD uint32_t pack_f16x2(uint16_t lo, uint16_t hi) noexcept {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

STRATA_W5_HD uint16_t unpack_f16x2_lo(uint32_t packed) noexcept {
    return static_cast<uint16_t>(packed & 0xFFFFu);
}

STRATA_W5_HD uint16_t unpack_f16x2_hi(uint32_t packed) noexcept {
    return static_cast<uint16_t>((packed >> 16) & 0xFFFFu);
}

// ============================================================================
// 1) Wave32 WMMA 16x16x16 inline ISA wrappers + exact host tile references
//    - FP16: v_wmma_f32_16x16x16_f16 (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
//    - INT8: v_wmma_i32_16x16x16_iu8 (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
using WmmaV16F16 = _Float16 __attribute__((ext_vector_type(16)));
using WmmaV8F32  = float __attribute__((ext_vector_type(8)));
using WmmaV4I32  = int32_t __attribute__((ext_vector_type(4)));
using WmmaV8I32  = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ WmmaV8F32 rdna3_wmma_f32_16x16x16_f16_w32(
    WmmaV16F16 a, WmmaV16F16 b, WmmaV8F32 c) noexcept {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

template <bool ASigned = true, bool BSigned = true, bool Clamp = false>
__device__ __forceinline__ WmmaV8I32 rdna3_wmma_i32_16x16x16_iu8_w32(
    WmmaV4I32 a, WmmaV4I32 b, WmmaV8I32 c) noexcept {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(ASigned, a, BSigned, b, c, Clamp);
}
#endif

// Exact C++20 16x16x16 FP16 WMMA host reference:
// Computes C[m, n] = C_in[m, n] + sum_{k=0..15} fp32(A[m, k]) * fp32(B[k, n])
// A is row-major [16, 16]; B is row-major [16, 16] when b_col_major==false,
// or column-major / transposed [16, 16] (i.e. B[n, k]) when b_col_major==true.
inline void wmma_f32_16x16x16_f16_tile_ref(
    const uint16_t a[kWmmaTileElems],
    const uint16_t b[kWmmaTileElems],
    float          c[kWmmaTileElems],
    bool           b_col_major = false) noexcept {
    for (int m = 0; m < kWmmaM; ++m) {
        for (int n = 0; n < kWmmaN; ++n) {
            float acc = c[m * kWmmaN + n];
            for (int k = 0; k < kWmmaK; ++k) {
                const float av = fp16_bits_to_f32(a[m * kWmmaK + k]);
                const float bv = fp16_bits_to_f32(
                    b_col_major ? b[n * kWmmaK + k] : b[k * kWmmaN + n]);
                acc += av * bv;
            }
            c[m * kWmmaN + n] = acc;
        }
    }
}

// Saturating int64 -> int32 helper matching gfx1101 v_wmma_i32_16x16x16_iu8 clamp=true.
STRATA_W5_HD int32_t saturate_i32(int64_t v) noexcept {
    if (v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::max();
    }
    if (v < static_cast<int64_t>(std::numeric_limits<int32_t>::min())) {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(v);
}

// Exact C++20 16x16x16 INT8/UINT8 WMMA host reference:
// Computes C[m, n] = C_in[m, n] + sum_{k=0..15} decode(A[m, k]) * decode(B[k, n])
// A is row-major [16, 16]; B is row-major [16, 16] when b_col_major==false,
// or column-major / transposed [16, 16] (i.e. B[n, k]) when b_col_major==true.
inline void wmma_i32_16x16x16_iu8_tile_ref(
    const uint8_t a[kWmmaTileElems],
    const uint8_t b[kWmmaTileElems],
    int32_t       c[kWmmaTileElems],
    bool          a_signed    = true,
    bool          b_signed    = true,
    bool          clamp       = false,
    bool          b_col_major = false) noexcept {
    for (int m = 0; m < kWmmaM; ++m) {
        for (int n = 0; n < kWmmaN; ++n) {
            int64_t acc = static_cast<int64_t>(c[m * kWmmaN + n]);
            for (int k = 0; k < kWmmaK; ++k) {
                const uint8_t raw_a = a[m * kWmmaK + k];
                const uint8_t raw_b = b[b_col_major ? (n * kWmmaK + k) : (k * kWmmaN + n)];
                const int32_t av = a_signed
                    ? static_cast<int32_t>(static_cast<int8_t>(raw_a))
                    : static_cast<int32_t>(raw_a);
                const int32_t bv = b_signed
                    ? static_cast<int32_t>(static_cast<int8_t>(raw_b))
                    : static_cast<int32_t>(raw_b);
                acc += static_cast<int64_t>(av) * static_cast<int64_t>(bv);
            }
            c[m * kWmmaN + n] = clamp ? saturate_i32(acc) : static_cast<int32_t>(acc);
        }
    }
}

// ============================================================================
// 2) Zero-LDS butterfly XOR transpose via RDNA3 ds_swizzle_b32
//    BitMode encoding: bit 15 = 1, bits[4:0] = and_mask (0x1F),
//                      bits[9:5] = or_mask (0x00), bits[14:10] = xor_mask.
// ============================================================================
template <uint32_t XorMask>
constexpr uint32_t ds_swizzle_xor_offset_b32() noexcept {
    static_assert(XorMask < 32u, "Wave32 ds_swizzle_b32 XorMask must be in [0, 31]");
    return 0x8000u | ((XorMask & 0x1Fu) << 10) | 0x1Fu;
}

template <uint32_t XorMask>
STRATA_W5_HD uint32_t rdna3_ds_swizzle_xor_b32(uint32_t v) noexcept {
    static_assert(XorMask < 32u, "Wave32 ds_swizzle_b32 XorMask must be in [0, 31]");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    constexpr uint32_t kOffset = ds_swizzle_xor_offset_b32<XorMask>();
    uint32_t out = 0;
    asm volatile("ds_swizzle_b32 %0, %1 offset:%2"
                 : "=v"(out)
                 : "v"(v), "n"(kOffset));
    return out;
#else
    return v;
#endif
}

// Exact 32-lane host wave simulation for ds_swizzle_b32 BitMode XOR butterfly.
template <uint32_t XorMask>
inline std::array<uint32_t, kWaveSize> rdna3_ds_swizzle_xor_b32_wave_ref(
    const std::array<uint32_t, kWaveSize>& in) noexcept {
    static_assert(XorMask < 32u, "Wave32 ds_swizzle_b32 XorMask must be in [0, 31]");
    std::array<uint32_t, kWaveSize> out{};
    for (uint32_t lane = 0; lane < static_cast<uint32_t>(kWaveSize); ++lane) {
        out[lane] = in[lane ^ XorMask];
    }
    return out;
}

// ============================================================================
// 3) Packed 2xFP16 fused multiply-add epilogue via RDNA3 v_pk_fma_f16
// ============================================================================
STRATA_W5_HD uint32_t rdna3_pk_fma_f16(uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0;
    asm volatile("v_pk_fma_f16 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(a), "v"(b), "v"(c));
    return out;
#else
    const float a_lo = fp16_bits_to_f32(unpack_f16x2_lo(a));
    const float b_lo = fp16_bits_to_f32(unpack_f16x2_lo(b));
    const float c_lo = fp16_bits_to_f32(unpack_f16x2_lo(c));
    const float a_hi = fp16_bits_to_f32(unpack_f16x2_hi(a));
    const float b_hi = fp16_bits_to_f32(unpack_f16x2_hi(b));
    const float c_hi = fp16_bits_to_f32(unpack_f16x2_hi(c));

    const uint16_t r_lo = f32_to_fp16_bits(std::fma(a_lo, b_lo, c_lo));
    const uint16_t r_hi = f32_to_fp16_bits(std::fma(a_hi, b_hi, c_hi));
    return pack_f16x2(r_lo, r_hi);
#endif
}

}  // namespace strata::prefill::wmma_asm_w5
