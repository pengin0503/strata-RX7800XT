#ifndef STRATA_COMMON_RDNA3_WAVE32_PRIMITIVES_HPP
#define STRATA_COMMON_RDNA3_WAVE32_PRIMITIVES_HPP

// engine/include/strata/common/rdna3_wave32_primitives.hpp
// Pure C++17 header-only standalone RX 7800 XT (gfx1101 / RDNA3 Wave32) hardware
// primitives unified across Qwen4, Gemma4, and MiniCPM5.
//
// Standard C++17 headers only; warning-clean under:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#if defined(__has_include)
#if __has_include("strata/core/sota_common_primitives.hpp")
#include "strata/core/sota_common_primitives.hpp"
#else
#include "../core/sota_common_primitives.hpp"
#endif
#else
#include "../core/sota_common_primitives.hpp"
#endif
#if __cplusplus >= 202002L && defined(__has_include)
#if __has_include("strata/gfx1101/rdna3_external_wave4_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"
#define STRATA_RDNA3_HAS_EXT_WAVE4 1
#endif
#endif
#include <type_traits>

namespace strata::common {

// ============================================================================
// 1. RX 7800 XT (gfx1101) Hardware Specification
// ============================================================================
struct Gfx1101HardwareSpec {
    static constexpr uint32_t kNumCus = 60U;
    static constexpr uint32_t kNumWgps = 30U;
    static constexpr uint32_t kCusPerWgp = 2U;

    static constexpr uint32_t kWaveSize = 32U;
    static constexpr uint32_t kSimdsPerCu = 2U;
    static constexpr uint32_t kMaxWavesPerSimd = 16U;
    static constexpr uint32_t kMaxWavesPerCu = kSimdsPerCu * kMaxWavesPerSimd; // 32

    static constexpr uint32_t kLdsBytesPerCu = 64U * 1024U; // 64 KiB
    static constexpr uint32_t kLdsBanks = 32U;
    static constexpr uint32_t kLdsBankWidthBytes = 4U;

    static constexpr uint64_t kMallBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB
    static constexpr double kMallBandwidthGBs = 2100.0;

    static constexpr uint32_t kGddr6BusWidthBits = 256U;
    static constexpr double kGddr6PeakBandwidthGBs = 624.0;
    static constexpr double kGddr6EffectiveBandwidthGBs = 512.0;

    static constexpr double kFp16WmmaTflops = 61.3;

    // Occupancy guardrail: stay <= 64 VGPRs/thread; gfx1101 cliff (1536 VGPRs/SIMD, 24-VGPR granule) is 97U.
    static constexpr uint32_t kMaxVgprsPerThreadGuardrail = 64U;
    static constexpr uint32_t kVgprOccupancyCliff = 97U;

    static constexpr bool vgpr_within_guardrail(uint32_t vgprs_per_thread) noexcept {
#if defined(STRATA_RDNA3_HAS_EXT_WAVE4)
        return vgprs_per_thread > 0U &&
               strata::gfx1101::ext_wave4::check_gfx1101_occupancy(vgprs_per_thread, 0U, 1U).vgpr_ok;
#else
        return vgprs_per_thread > 0U && vgprs_per_thread <= kMaxVgprsPerThreadGuardrail;
#endif
    }

    static constexpr bool fits_lds_per_cu(uint32_t lds_bytes) noexcept {
#if defined(STRATA_RDNA3_HAS_EXT_WAVE4)
        return strata::gfx1101::ext_wave4::check_gfx1101_occupancy(0U, lds_bytes, 1U).lds_ok;
#else
        return lds_bytes <= kLdsBytesPerCu;
#endif
    }

    static constexpr uint32_t max_ctas_per_cu_by_lds(uint32_t lds_bytes_per_cta) noexcept {
        if (lds_bytes_per_cta == 0U) return kMaxWavesPerCu;
        const uint32_t by_lds = kLdsBytesPerCu / lds_bytes_per_cta;
        return (by_lds < kMaxWavesPerCu) ? by_lds : kMaxWavesPerCu;
    }
};

// Legacy lane names are imported into the R21/R22 namespaces with using.
// A repeated using-declaration is legal; duplicate inline definitions are not.
inline constexpr uint32_t kWave32Size = Gfx1101HardwareSpec::kWaveSize;
inline constexpr uint64_t kRx7800XtMallBytes = Gfx1101HardwareSpec::kMallBytes;

// ============================================================================
// 2. Opt-in Default-OFF Environment Guards
// ============================================================================
inline constexpr const char* kEnvRx7800XtNtMall = "STRATA_RX7800XT_NT_MALL";
inline constexpr const char* kEnvMiniCpm5NtMall = "STRATA_MINICPM5_NT_MALL";
inline constexpr const char* kEnvGemma4MoeNtMall = "STRATA_GEMMA4_MOE_NT_MALL";

inline constexpr const char* kEnvRx7800XtRdna3Fa = "STRATA_RX7800XT_RDNA3_FA";
inline constexpr const char* kEnvMiniCpm5Rdna3Fa = "STRATA_MINICPM5_RDNA3_FA";
inline constexpr const char* kEnvGemma4Rdna3Fa = "STRATA_GEMMA4_RDNA3_FA";

enum class Rdna3ModelFamily : uint8_t {
    Common = 0,
    Qwen4 = 1,
    Gemma4 = 2,
    MiniCPM5 = 3
};

namespace detail {

// Returns: -1 = unset/unrecognized, 0 = explicitly false, 1 = explicitly true.
inline int env_flag_tristate(const char* name) noexcept {
    if (!name) {
        return -1;
    }
    const char* val = std::getenv(name);
    if (!val || !*val) {
        return -1;
    }
    // Wave s11p68: delegate case-insensitive ASCII matching to sota_common::ascii_iequals (fixes "True"/"Yes"/"On").
    const std::string_view sv(val);
    if (sv == "1" ||
        strata::core::sota_common::ascii_iequals(sv, "true") ||
        strata::core::sota_common::ascii_iequals(sv, "on") ||
        strata::core::sota_common::ascii_iequals(sv, "yes")) {
        return 1;
    }
    if (sv == "0" ||
        strata::core::sota_common::ascii_iequals(sv, "false") ||
        strata::core::sota_common::ascii_iequals(sv, "off") ||
        strata::core::sota_common::ascii_iequals(sv, "no")) {
        return 0;
    }
    return -1;
}

} // namespace detail

// Strictly opt-in (default OFF when unset).
inline bool env_flag_enabled(const char* name) noexcept {
    return detail::env_flag_tristate(name) == 1;
}

inline bool is_nt_mall_enabled(Rdna3ModelFamily family = Rdna3ModelFamily::Common) noexcept {
    if (family == Rdna3ModelFamily::MiniCPM5) {
        const int specific = detail::env_flag_tristate(kEnvMiniCpm5NtMall);
        if (specific >= 0) {
            return specific == 1;
        }
    } else if (family == Rdna3ModelFamily::Gemma4) {
        const int specific = detail::env_flag_tristate(kEnvGemma4MoeNtMall);
        if (specific >= 0) {
            return specific == 1;
        }
    }
    return env_flag_enabled(kEnvRx7800XtNtMall);
}

inline bool is_rdna3_fa_enabled(Rdna3ModelFamily family = Rdna3ModelFamily::Common) noexcept {
    if (family == Rdna3ModelFamily::MiniCPM5) {
        const int specific = detail::env_flag_tristate(kEnvMiniCpm5Rdna3Fa);
        if (specific >= 0) {
            return specific == 1;
        }
    } else if (family == Rdna3ModelFamily::Gemma4) {
        const int specific = detail::env_flag_tristate(kEnvGemma4Rdna3Fa);
        if (specific >= 0) {
            return specific == 1;
        }
    }
    return env_flag_enabled(kEnvRx7800XtRdna3Fa);
}

struct Rdna3EnvGuardSnapshot {
    bool rx7800xt_nt_mall = false;
    bool minicpm5_nt_mall = false;
    bool gemma4_moe_nt_mall = false;
    bool rx7800xt_rdna3_fa = false;
    bool minicpm5_rdna3_fa = false;
    bool gemma4_rdna3_fa = false;

    static Rdna3EnvGuardSnapshot from_env() noexcept {
        Rdna3EnvGuardSnapshot s;
        s.rx7800xt_nt_mall = env_flag_enabled(kEnvRx7800XtNtMall);
        s.minicpm5_nt_mall = is_nt_mall_enabled(Rdna3ModelFamily::MiniCPM5);
        s.gemma4_moe_nt_mall = is_nt_mall_enabled(Rdna3ModelFamily::Gemma4);
        s.rx7800xt_rdna3_fa = env_flag_enabled(kEnvRx7800XtRdna3Fa);
        s.minicpm5_rdna3_fa = is_rdna3_fa_enabled(Rdna3ModelFamily::MiniCPM5);
        s.gemma4_rdna3_fa = is_rdna3_fa_enabled(Rdna3ModelFamily::Gemma4);
        return s;
    }
};

// ============================================================================
// 3. Common MallCachePolicy & MallWorkingSetPlan
// ============================================================================
inline constexpr uint64_t kMallHotPinBudgetBytes = 48ULL * 1024ULL * 1024ULL; // 48 MiB
inline constexpr uint32_t kLongContextKvBypassThreshold = 32768U;

enum class MallCachePolicy : uint8_t {
    DEFAULT_CACHED = 0,
    HOT_PIN = 1,
    NT_STREAMING = 2
};

struct MallCacheHint {
    uint8_t slc = 0;
    uint8_t dlc = 0;
    bool use_nontemporal_load = false;
};

inline constexpr MallCacheHint cache_hint_for(MallCachePolicy policy) noexcept {
    return (policy == MallCachePolicy::NT_STREAMING)
               ? MallCacheHint{1U, 0U, true}
               : MallCacheHint{0U, 0U, false};
}

enum class MallTensorClass : uint8_t {
    DenseWeight = 0,
    SharedExpertWeight = 1,
    RouterWeight = 2,
    DraftWeight = 3,
    ColdRoutedMoeExpert = 4,
    KvCache = 5
};

inline constexpr bool is_hot_pin_eligible(MallTensorClass tensor_class) noexcept {
    return tensor_class == MallTensorClass::DenseWeight ||
           tensor_class == MallTensorClass::SharedExpertWeight ||
           tensor_class == MallTensorClass::RouterWeight ||
           tensor_class == MallTensorClass::DraftWeight;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_RDNA3_HD __host__ __device__
#else
#define STRATA_RDNA3_HD
#endif

template <typename T>
STRATA_RDNA3_HD inline T nontemporal_load(const T* ptr) noexcept {
    static_assert(std::is_trivially_copyable<T>::value &&
                      (std::is_arithmetic<T>::value || std::is_pointer<T>::value),
                  "nontemporal_load requires a scalar/arithmetic or pointer type");
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
#else
    return *ptr;
#endif
#else
    return *ptr;
#endif
}

struct MallWorkingSetPlan {
    bool nt_mall_enabled = false;
    uint64_t total_mall_bytes = Gfx1101HardwareSpec::kMallBytes;
    uint64_t hot_pin_budget_bytes = kMallHotPinBudgetBytes;
    uint64_t hot_pin_used_bytes = 0;
    uint64_t hot_pin_overflow_bytes = 0;
    uint64_t nt_streaming_bytes = 0;
    uint32_t seq_kv = 0;
    bool long_context_kv_bypass = false;

    static constexpr MallCachePolicy classify_kv_policy(uint32_t seq_kv_len,
                                                        bool nt_enabled) noexcept {
        if (nt_enabled && seq_kv_len >= kLongContextKvBypassThreshold) {
            return MallCachePolicy::NT_STREAMING;
        }
        return MallCachePolicy::DEFAULT_CACHED;
    }

    static constexpr MallCachePolicy classify_tensor_policy(MallTensorClass tensor_class,
                                                            uint32_t seq_kv_len,
                                                            bool nt_enabled) noexcept {
        if (tensor_class == MallTensorClass::KvCache) {
            return classify_kv_policy(seq_kv_len, nt_enabled);
        }
        if (tensor_class == MallTensorClass::ColdRoutedMoeExpert) {
            return nt_enabled ? MallCachePolicy::NT_STREAMING : MallCachePolicy::DEFAULT_CACHED;
        }
        return MallCachePolicy::HOT_PIN;
    }

    static constexpr MallWorkingSetPlan build(
        uint64_t dense_bytes,
        uint64_t shared_expert_bytes,
        uint64_t router_bytes,
        uint64_t draft_bytes,
        uint64_t cold_routed_expert_bytes,
        uint64_t kv_bytes,
        uint32_t seq_kv_len,
        bool nt_enabled,
        uint64_t hot_pin_budget = kMallHotPinBudgetBytes) noexcept {
        MallWorkingSetPlan plan{};
        plan.nt_mall_enabled = nt_enabled;
        plan.total_mall_bytes = Gfx1101HardwareSpec::kMallBytes;
        plan.hot_pin_budget_bytes = (hot_pin_budget > Gfx1101HardwareSpec::kMallBytes)
                                        ? Gfx1101HardwareSpec::kMallBytes
                                        : hot_pin_budget;
        plan.seq_kv = seq_kv_len;
        plan.long_context_kv_bypass =
            nt_enabled && (seq_kv_len >= kLongContextKvBypassThreshold);

        auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
            return (b > (~uint64_t{0} - a)) ? ~uint64_t{0} : (a + b);
        };
        const uint64_t hot_candidates =
            sat_add(sat_add(dense_bytes, shared_expert_bytes), sat_add(router_bytes, draft_bytes));

        if (hot_candidates <= plan.hot_pin_budget_bytes) {
            plan.hot_pin_used_bytes = hot_candidates;
            plan.hot_pin_overflow_bytes = 0ULL;
        } else {
            plan.hot_pin_used_bytes = plan.hot_pin_budget_bytes;
            plan.hot_pin_overflow_bytes = hot_candidates - plan.hot_pin_budget_bytes;
        }

        if (nt_enabled) {
            plan.nt_streaming_bytes = sat_add(plan.nt_streaming_bytes, cold_routed_expert_bytes);
            if (plan.long_context_kv_bypass) {
                plan.nt_streaming_bytes = sat_add(plan.nt_streaming_bytes, kv_bytes);
            }
        }
        return plan;
    }
};

// ============================================================================
// 4. Wave32 LDS XOR Bank-Swizzle & WGP-Safe Barrier Contract
// ============================================================================
// Swizzles a DWORD column index across the 32 LDS banks (4 B/bank) using XOR
// with the row index. Self-inverse: lds_swizzle_col_dw(row, swizzled) == col_dw.
inline constexpr uint32_t lds_swizzle_col_dw(
    uint32_t row,
    uint32_t col_dw,
    uint32_t bank_mask = Gfx1101HardwareSpec::kLdsBanks - 1U) noexcept {
#if defined(STRATA_RDNA3_HAS_EXT_WAVE4)
    const uint32_t eff_mask = bank_mask & (Gfx1101HardwareSpec::kLdsBanks - 1U);
    const uint32_t row_bytes = (eff_mask + 1U) * Gfx1101HardwareSpec::kLdsBankWidthBytes;
    return strata::gfx1101::ext_wave4::lds_swizzle_col(
        row, col_dw, row_bytes, Gfx1101HardwareSpec::kLdsBankWidthBytes);
#else
    return col_dw ^ (row & bank_mask);
#endif
}

inline constexpr uint32_t lds_bank_for_dw(uint32_t dword_offset) noexcept {
    return dword_offset & (Gfx1101HardwareSpec::kLdsBanks - 1U);
}

struct WgpBarrierContract {
    bool rocm102_lds_wait_before_barrier_required = true;
    uint32_t cus_per_wgp = Gfx1101HardwareSpec::kCusPerWgp;
    uint32_t wave_size = Gfx1101HardwareSpec::kWaveSize;
    bool wgp_mode_assumed = true;

    static constexpr WgpBarrierContract for_gfx_gen(uint32_t gfx_gen) noexcept {
        WgpBarrierContract c{};
        c.rocm102_lds_wait_before_barrier_required = (gfx_gen == 11U || gfx_gen == 12U);
        c.cus_per_wgp = Gfx1101HardwareSpec::kCusPerWgp;
        c.wave_size = Gfx1101HardwareSpec::kWaveSize;
        c.wgp_mode_assumed = true;
        return c;
    }
};

inline constexpr bool kRocm102LdsWaitBeforeBarrierRequired = true;

// ============================================================================
// 5. Generic HeadDimFaTilePlanner (head_dim in {128, 256, 512, 1024})
// ============================================================================
enum class FaKernelStrategy : uint8_t {
    Unsupported = 0,
    Wave32Wmma = 1,
    DualChunkedQkPv = 2
};

struct FaTilePlan {
    bool valid = false;
    uint32_t head_dim = 0;
    bool is_global = false;
    FaKernelStrategy strategy = FaKernelStrategy::Unsupported;

    uint32_t wave_size = Gfx1101HardwareSpec::kWaveSize;
    uint32_t q_tile_rows = 0;
    uint32_t kv_tile_rows = 0;
    uint32_t chunk_k_dim = 0;       // KC=64 for Dual-Chunked QK+PV
    uint32_t num_head_chunks = 0;
    uint32_t lds_pad_elems = 0;     // +8 FP16 pad for Dual-Chunked QK+PV
    uint32_t lds_bytes_per_cta = 0; // <= 16 KiB for Dual-Chunked QK+PV
    uint32_t max_vgprs_per_thread = Gfx1101HardwareSpec::kMaxVgprsPerThreadGuardrail;
    bool lds_wait_before_barrier_required = kRocm102LdsWaitBeforeBarrierRequired;

    static constexpr uint32_t kDualChunkMaxLdsBytes = 16U * 1024U; // 16 KiB
};

class HeadDimFaTilePlanner {
public:
    static constexpr bool is_supported_head_dim(uint32_t head_dim) noexcept {
        return head_dim == 128U || head_dim == 256U ||
               head_dim == 512U || head_dim == 1024U;
    }

    static constexpr FaTilePlan resolve(uint32_t head_dim, bool is_global) noexcept {
        FaTilePlan plan{};
        plan.head_dim = head_dim;
        plan.is_global = is_global;
        plan.wave_size = Gfx1101HardwareSpec::kWaveSize;
        plan.max_vgprs_per_thread = Gfx1101HardwareSpec::kMaxVgprsPerThreadGuardrail;
        plan.lds_wait_before_barrier_required = kRocm102LdsWaitBeforeBarrierRequired;

        if (head_dim == 128U) {
            plan.valid = true;
            plan.strategy = FaKernelStrategy::Wave32Wmma;
            plan.q_tile_rows = 32U;
            plan.kv_tile_rows = 32U;
            plan.chunk_k_dim = 128U;
            plan.num_head_chunks = 1U;
            plan.lds_pad_elems = 8U;
            // 16-row K+V FP16 staging: 2 * 16 * (128 + 8) * 2 = 8704 B (<= 16 KiB).
            #if defined(STRATA_RDNA3_HAS_EXT_WAVE4)
            plan.lds_bytes_per_cta =
                2U * 16U * strata::gfx1101::ext_wave4::lds_padded_row_bytes(128U * 2U, plan.lds_pad_elems * 2U);
#else
            plan.lds_bytes_per_cta = 2U * 16U * (128U + plan.lds_pad_elems) * 2U;
#endif
            return plan;
        }

        if (head_dim == 256U) {
            plan.valid = true;
            plan.strategy = FaKernelStrategy::Wave32Wmma;
            plan.q_tile_rows = 32U;
            plan.kv_tile_rows = 16U;
            plan.chunk_k_dim = 256U;
            plan.num_head_chunks = 1U;
            plan.lds_pad_elems = 8U;
            // Chunked 128x16x2 K+V FP16 staging: 2 * 16 * (128 + 8) * 2 = 8704 B.
            #if defined(STRATA_RDNA3_HAS_EXT_WAVE4)
            plan.lds_bytes_per_cta =
                2U * 16U * strata::gfx1101::ext_wave4::lds_padded_row_bytes(128U * 2U, plan.lds_pad_elems * 2U);
#else
            plan.lds_bytes_per_cta = 2U * 16U * (128U + plan.lds_pad_elems) * 2U;
#endif
            return plan;
        }

        if (head_dim == 512U || head_dim == 1024U) {
            // Dual-Chunked QK+PV: KC=64, TILE=32, +8 FP16 pad, <= 16 KiB LDS/CTA.
            constexpr uint32_t kKc = 64U;
            constexpr uint32_t kTile = 32U;
            constexpr uint32_t kPad = 8U;
            // K chunk (32 x 72 x 2B = 4608 B) + V chunk (32 x 72 x 2B = 4608 B)
            // + P tile (32 x 40 x 2B = 2560 B) = 11776 B (<= 16384 B).
            constexpr uint32_t kLdsBytes =
                (kTile * (kKc + kPad) * 2U) * 2U + (kTile * (kTile + kPad) * 2U);

            plan.valid = true;
            plan.strategy = FaKernelStrategy::DualChunkedQkPv;
            plan.q_tile_rows = kTile;
            plan.kv_tile_rows = kTile;
            plan.chunk_k_dim = kKc;
            plan.num_head_chunks = head_dim / kKc;
            plan.lds_pad_elems = kPad;
            plan.lds_bytes_per_cta = kLdsBytes;
            return plan;
        }

        plan.valid = false;
        plan.strategy = FaKernelStrategy::Unsupported;
        return plan;
    }
};

} // namespace strata::common

#endif // STRATA_COMMON_RDNA3_WAVE32_PRIMITIVES_HPP
