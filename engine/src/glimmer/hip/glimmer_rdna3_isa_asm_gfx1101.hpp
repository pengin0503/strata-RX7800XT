#pragma once
// ============================================================================
// Muse Glimmer 1.5 — RDNA3 (gfx1101, Wave32, ROCm 10.2) Native Inline ISA
// Assembly Primitives & Host-Callable Occupancy / Schedule Audit
//
// Namespace: strata::glimmer::rdna3_isa
// Target:    AMD Radeon RX 7800 XT (gfx1101, Wave32)
//
// Design notes:
//   - All inline ISA paths are guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with clean, warning-free portable C++20/HIP fallbacks otherwise.
//   - Zero LDS allocation for Wave32 XOR butterfly reductions via ds_swizzle_b32.
//   - RDNA3 ds_swizzle_b32 Bitmask mode (offset[15] = 0):
//       offset[14:10] = XOR_mask (5 bits)
//       offset[9:5]   = OR_mask  (5 bits)
//       offset[4:0]   = AND_mask (5 bits)
//     For XOR butterfly with AND=0x1F, OR=0x00:
//       XOR=16 -> 0x401F, XOR=8 -> 0x201F, XOR=4 -> 0x101F,
//       XOR=2  -> 0x081F, XOR=1 -> 0x041F.
//   - Occupancy model uses the RX 7800 XT (gfx1101) parameters requested by the
//     ISA audit spec (60 CUs, 4 SIMDs/CU, 1536 VGPRs/SIMD in 24-VGPR granules,
//     64 KiB LDS/CU, max 16 waves/SIMD).
//     (Note: strata::common::Gfx1101HardwareSpec lists kSimdsPerCu = 2U; this
//     audit header models 4 SIMDs/CU as specified for the ISA scheduler.)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::rdna3_isa {

// ============================================================================
// 1. Hardware Constants — RX 7800 XT (gfx1101, Wave32)
// ============================================================================
inline constexpr uint32_t kNumCus = 60U;
inline constexpr uint32_t kSimdsPerCu = 4U;
inline constexpr uint32_t kMaxWavesPerSimd = 16U;
inline constexpr uint32_t kMaxWavesPerCu = kSimdsPerCu * kMaxWavesPerSimd;  // 64
inline constexpr uint32_t kVgprsPerSimd = 1536U;
inline constexpr uint32_t kVgprGranule = 24U;
inline constexpr uint32_t kMaxVgprsPerThread = 256U;
inline constexpr uint32_t kMaxSgprsPerWave = 106U;  // gfx11 physical limit
inline constexpr uint32_t kLdsBytesPerCu = 64U * 1024U;  // 64 KiB
inline constexpr uint32_t kWaveSize = 32U;

// ============================================================================
// 2. RDNA3 ds_swizzle_b32 Bitmask Encoding Helpers
// ============================================================================
[[nodiscard]] constexpr uint16_t encode_ds_swizzle_bitmask(uint8_t and_mask,
                                                           uint8_t or_mask,
                                                           uint8_t xor_mask) noexcept {
    const uint16_t a = static_cast<uint16_t>(and_mask & 0x1FU);
    const uint16_t o = static_cast<uint16_t>(or_mask & 0x1FU);
    const uint16_t x = static_cast<uint16_t>(xor_mask & 0x1FU);
    return static_cast<uint16_t>((x << 10U) | (o << 5U) | a);
}

[[nodiscard]] constexpr uint32_t eval_ds_swizzle_lane(uint32_t lane_id,
                                                      uint16_t swizzle_offset) noexcept {
    const uint32_t and_mask = static_cast<uint32_t>(swizzle_offset & 0x1FU);
    const uint32_t or_mask = static_cast<uint32_t>((swizzle_offset >> 5U) & 0x1FU);
    const uint32_t xor_mask = static_cast<uint32_t>((swizzle_offset >> 10U) & 0x1FU);
    return ((lane_id & and_mask) | or_mask) ^ xor_mask;
}

inline constexpr uint16_t kSwizzleXor16 = encode_ds_swizzle_bitmask(0x1FU, 0x00U, 16U);  // 0x401F
inline constexpr uint16_t kSwizzleXor8  = encode_ds_swizzle_bitmask(0x1FU, 0x00U,  8U);  // 0x201F
inline constexpr uint16_t kSwizzleXor4  = encode_ds_swizzle_bitmask(0x1FU, 0x00U,  4U);  // 0x101F
inline constexpr uint16_t kSwizzleXor2  = encode_ds_swizzle_bitmask(0x1FU, 0x00U,  2U);  // 0x081F
inline constexpr uint16_t kSwizzleXor1  = encode_ds_swizzle_bitmask(0x1FU, 0x00U,  1U);  // 0x041F

static_assert(kSwizzleXor16 == 0x401FU);
static_assert(kSwizzleXor8  == 0x201FU);
static_assert(kSwizzleXor4  == 0x101FU);
static_assert(kSwizzleXor2  == 0x081FU);
static_assert(kSwizzleXor1  == 0x041FU);

// ============================================================================
// 3. Host-Callable constexpr Occupancy & Schedule Audit
// ============================================================================
struct Rdna3IsaKernelSpec {
    uint32_t vgprs = 0U;
    uint32_t sgprs = 0U;
    uint32_t lds_bytes = 0U;
    uint32_t wave32_per_wg = 1U;
};

struct Rdna3OccupancyReport {
    uint32_t rounded_vgprs = 0U;
    uint32_t waves_by_vgpr = 0U;
    uint32_t waves_by_sgpr = 0U;
    uint32_t max_wgs_per_cu_by_lds = 0U;
    uint32_t waves_by_lds_per_simd = 0U;
    uint32_t active_wgs_per_cu = 0U;
    uint32_t active_waves_per_cu = 0U;
    uint32_t active_waves_per_simd = 0U;
    uint32_t active_waves_gpu = 0U;
    double occupancy_pct = 0.0;
    bool valid = false;
    bool vgpr_limited = false;
    bool lds_limited = false;
};

[[nodiscard]] constexpr uint32_t round_up_vgpr_granule(uint32_t vgprs) noexcept {
    if (vgprs == 0U) {
        return kVgprGranule;
    }
    const uint32_t rem = vgprs % kVgprGranule;
    return (rem == 0U) ? vgprs : (vgprs + (kVgprGranule - rem));
}

[[nodiscard]] constexpr Rdna3OccupancyReport audit_rdna3_isa_kernel(
    uint32_t vgprs,
    uint32_t sgprs,
    uint32_t lds_bytes,
    uint32_t wave32_per_wg) noexcept {
    Rdna3OccupancyReport r{};

    if (wave32_per_wg == 0U || wave32_per_wg > kMaxWavesPerCu ||
        vgprs > kMaxVgprsPerThread || sgprs > kMaxSgprsPerWave ||
        lds_bytes > kLdsBytesPerCu) {
        return r;
    }

    r.rounded_vgprs = round_up_vgpr_granule(vgprs);
    const uint32_t raw_vgpr_waves = kVgprsPerSimd / r.rounded_vgprs;
    r.waves_by_vgpr = (raw_vgpr_waves < kMaxWavesPerSimd) ? raw_vgpr_waves : kMaxWavesPerSimd;
    r.waves_by_sgpr = kMaxWavesPerSimd;

    const uint32_t max_waves_cu_by_reg =
        (r.waves_by_vgpr < r.waves_by_sgpr ? r.waves_by_vgpr : r.waves_by_sgpr) * kSimdsPerCu;
    const uint32_t max_wgs_cu_by_reg = max_waves_cu_by_reg / wave32_per_wg;

    if (lds_bytes == 0U) {
        r.max_wgs_per_cu_by_lds = kMaxWavesPerCu / wave32_per_wg;
        r.waves_by_lds_per_simd = kMaxWavesPerSimd;
    } else {
        r.max_wgs_per_cu_by_lds = kLdsBytesPerCu / lds_bytes;
        const uint32_t lds_waves_cu = r.max_wgs_per_cu_by_lds * wave32_per_wg;
        const uint32_t capped_lds_waves_cu =
            (lds_waves_cu < kMaxWavesPerCu) ? lds_waves_cu : kMaxWavesPerCu;
        r.waves_by_lds_per_simd = capped_lds_waves_cu / kSimdsPerCu;
    }

    r.active_wgs_per_cu = (max_wgs_cu_by_reg < r.max_wgs_per_cu_by_lds)
                              ? max_wgs_cu_by_reg
                              : r.max_wgs_per_cu_by_lds;
    r.active_waves_per_cu = r.active_wgs_per_cu * wave32_per_wg;
    r.active_waves_per_simd = r.active_waves_per_cu / kSimdsPerCu;
    r.active_waves_gpu = r.active_waves_per_cu * kNumCus;
    r.occupancy_pct =
        (100.0 * static_cast<double>(r.active_waves_per_cu)) /
        static_cast<double>(kMaxWavesPerCu);
    r.valid = (r.active_wgs_per_cu > 0U);
    r.vgpr_limited = (max_wgs_cu_by_reg < r.max_wgs_per_cu_by_lds);
    r.lds_limited = (lds_bytes > 0U) && (r.max_wgs_per_cu_by_lds < max_wgs_cu_by_reg);
    return r;
}

[[nodiscard]] constexpr Rdna3OccupancyReport audit_rdna3_isa_kernel(
    const Rdna3IsaKernelSpec& spec) noexcept {
    return audit_rdna3_isa_kernel(spec.vgprs, spec.sgprs, spec.lds_bytes, spec.wave32_per_wg);
}

// ============================================================================
// 4. RDNA3 (gfx1101, Wave32) Native Inline ISA Primitives
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_RDNA3_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GLIMMER_RDNA3_INLINE __host__ __device__ inline
#else
#define GLIMMER_RDNA3_INLINE inline
#endif

// Keep the sign mask on full-rate shift/subtract instead of v_mul_lo_u32.
GLIMMER_RDNA3_INLINE uint32_t expand_byte_flags(uint32_t b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t b8, m;
  asm("v_lshlrev_b32 %0, 8, %1" : "=v"(b8) : "v"(b));
  asm("v_sub_nc_u32 %0, %1, %2" : "=v"(m) : "v"(b8), "v"(b));
#else
  const uint32_t m = (b << 8) - b;
#endif
  return m;
}


// ----------------------------------------------------------------------------
// 4a. Dual-Issue VOPD: v_dual_fmac_f32 (2 FMAs/cycle per Wave32 SIMD on gfx11)
// ----------------------------------------------------------------------------
GLIMMER_RDNA3_INLINE void rdna3_vopd_dual_fmac_f32(float& acc0,
                                                   float a0,
                                                   float b0,
                                                   float& acc1,
                                                   float a1,
                                                   float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Let LLVM's RDNA3 VOPD pass pair into v_dual_fmac_f32 with valid even/odd dst & bank constraints.
    acc0 = __fmaf_rn(a0, b0, acc0);
    acc1 = __fmaf_rn(a1, b1, acc1);
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

// ----------------------------------------------------------------------------
// 4b. ds_swizzle_b32 XOR Butterfly (zero LDS allocation)
// ----------------------------------------------------------------------------
GLIMMER_RDNA3_INLINE float rdna3_ds_swizzle_xor_f32(float val, uint32_t xor_mask) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = val;
    switch (xor_mask) {
        case 16U:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(res)
                         : "v"(val));
            break;
        case 8U:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(res)
                         : "v"(val));
            break;
        case 4U:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(res)
                         : "v"(val));
            break;
        case 2U:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(res)
                         : "v"(val));
            break;
        case 1U:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(res)
                         : "v"(val));
            break;
        default:
            res = val;
            break;
    }
    return res;
#else
    (void)xor_mask;
    return val;
#endif
}

GLIMMER_RDNA3_INLINE float rdna3_wave32_swizzle_reduce_sum_f32(float val) noexcept {
    val += rdna3_ds_swizzle_xor_f32(val, 16U);
    val += rdna3_ds_swizzle_xor_f32(val, 8U);
    val += rdna3_ds_swizzle_xor_f32(val, 4U);
    val += rdna3_ds_swizzle_xor_f32(val, 2U);
    val += rdna3_ds_swizzle_xor_f32(val, 1U);
    return val;
}

// ----------------------------------------------------------------------------
// 4c. Scheduler / Waitcnt Hints: s_clause & s_waitcnt vmcnt(0)
// ----------------------------------------------------------------------------
template <uint32_t CountMinus1>
GLIMMER_RDNA3_INLINE void rdna3_s_clause_hint_static() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    static_assert(CountMinus1 < 64U, "RDNA3 s_clause immediate is 6-bit (0..63)");
    asm volatile("s_clause %0" :: "n"(CountMinus1));
#endif
}

GLIMMER_RDNA3_INLINE void rdna3_s_clause_hint(uint32_t count_minus_1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    switch (count_minus_1) {
        case 0U: asm volatile("s_clause 0"); break;
        case 1U: asm volatile("s_clause 1"); break;
        case 2U: asm volatile("s_clause 2"); break;
        case 3U: asm volatile("s_clause 3"); break;
        case 4U: asm volatile("s_clause 4"); break;
        case 5U: asm volatile("s_clause 5"); break;
        case 6U: asm volatile("s_clause 6"); break;
        case 7U: asm volatile("s_clause 7"); break;
        default: break;
    }
#else
    (void)count_minus_1;
#endif
}

GLIMMER_RDNA3_INLINE void rdna3_s_waitcnt_vm0() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 4d. RDNA3 Wave32 WMMA f32 = f16(16x16) * f16(16x16) + f32(16x16)
//     Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 on gfx1101.
//     NEVER uses raw v_dot4_i32_i8.
// ----------------------------------------------------------------------------
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
using wmma_f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_f32x8_t = float __attribute__((ext_vector_type(8)));

GLIMMER_RDNA3_INLINE wmma_f32x8_t rdna3_wmma_f32_16x16x16_f16_tile(
    wmma_f16x16_t a_frag,
    wmma_f16x16_t b_frag,
    wmma_f32x8_t c_acc) noexcept {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_acc);
}
#else
struct WmmaF16x16Frag {
    std::array<float, 16> data{};
};

struct WmmaF32x8Frag {
    std::array<float, 8> data{};
};

GLIMMER_RDNA3_INLINE WmmaF32x8Frag rdna3_wmma_f32_16x16x16_f16_tile(
    const WmmaF16x16Frag& a_frag,
    const WmmaF16x16Frag& b_frag,
    const WmmaF32x8Frag& c_acc) noexcept {
    WmmaF32x8Frag out = c_acc;
    // Portable per-lane reference accumulation (not a full cross-lane 16x16x16 matmul).
    for (std::size_t i = 0; i < 8U; ++i) {
        out.data[i] = std::fmaf(a_frag.data[i], b_frag.data[i], out.data[i]);
        out.data[i] = std::fmaf(a_frag.data[i + 8U], b_frag.data[i + 8U], out.data[i]);
    }
    return out;
}
#endif

// ============================================================================
// 5. Host-Callable Exact 32-Lane ds_swizzle_b32 Butterfly Simulator
// ============================================================================
[[nodiscard]] inline std::array<float, kWaveSize> sim_wave32_ds_swizzle_xor_f32(
    const std::array<float, kWaveSize>& lanes,
    uint32_t xor_mask) noexcept {
    const uint16_t offset = encode_ds_swizzle_bitmask(0x1FU, 0x00U, static_cast<uint8_t>(xor_mask));
    std::array<float, kWaveSize> out{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        const uint32_t src = eval_ds_swizzle_lane(lane, offset);
        out[lane] = lanes[src];
    }
    return out;
}

[[nodiscard]] inline std::array<float, kWaveSize> sim_wave32_swizzle_reduce_sum_f32(
    const std::array<float, kWaveSize>& input_lanes) noexcept {
    static constexpr std::array<uint16_t, 5> kStages = {
        kSwizzleXor16, kSwizzleXor8, kSwizzleXor4, kSwizzleXor2, kSwizzleXor1};
    std::array<float, kWaveSize> acc = input_lanes;
    for (uint16_t offset : kStages) {
        std::array<float, kWaveSize> next{};
        for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
            const uint32_t src = eval_ds_swizzle_lane(lane, offset);
            next[lane] = acc[lane] + acc[src];
        }
        acc = next;
    }
    return acc;
}

}  // namespace strata::glimmer::rdna3_isa
