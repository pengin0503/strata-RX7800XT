// include/strata/core/draft_cap.hpp - the widest verify window --draft dflash2 uses on each card class (measured A/Bs, notes-dflash2-p1.md, RESULTS-CONF.md; recommend, never force).
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace strata::core {

/// 48 GB of video memory, counted the way cards are sold (a 48 GB card reports about 47.5 GiB).  The large-Blackwell class below starts here.
inline constexpr size_t kDflash2BigCardBytes = (size_t) 48'000'000'000ull;

/// Minimum VRAM for desktop Blackwell cc 12.0 to run window 8 (RTX 5080 16 GB, RTX 5090 32 GB, RTX PRO 5000 72 GB).
/// The 8-token window device buffer takes 68.5 MiB (only 11.3 MiB more than window 6), measured +10.5% on 5K prompt and +89% on review 8K.
inline constexpr size_t kDflash2BlackwellW8Bytes = (size_t) 15'000'000'000ull;

/// RX 7800 XT (gfx1101) display-session VRAM cap (15360 MiB).
inline constexpr size_t kRx7800XtDisplayCapBytes = (size_t) 15360ull << 20;

/// Swift dynamic speculative depth bounds (K in 1..6).
inline constexpr int kSwiftDynSpecMinDepth = 1;
inline constexpr int kSwiftDynSpecMaxDepth = 6;

/// The large-VRAM Blackwell class the 11-08 sweep measured (RTX PRO 5000 72 GB, sm_120 = cc 12.0): cc 12.0 exactly (not the DGX Spark, cc 12.1) and at least 48 GB.
inline bool dflash2_big_blackwell(int cc_major, int cc_minor, size_t vram_bytes) { return cc_major == 12 && cc_minor == 0 && vram_bytes >= kDflash2BigCardBytes; }

/// Desktop Blackwell cc 12.0 with >= 15 GB (RTX 5080, 5090, PRO 5000): cap is 8.
inline bool dflash2_blackwell_w8(int cc_major, int cc_minor, size_t vram_bytes) { return cc_major == 12 && cc_minor == 0 && vram_bytes >= kDflash2BlackwellW8Bytes; }

/// 0 = no cap (the --spec given stays).  `uma`: Strix Halo / iGPU (gfx1151); `cc_major` / `cc_minor`: the CUDA compute capability (0 on HIP); `vram_bytes`: the card's memory (CUDA).
/// Measured:
///  - Strix Halo / UMA: 8, conf 0.35.  UD-Q4_K_XL +5.3% (5 -> 8; 7: +5.1%), UD-IQ4_XS-v31 +2.1%.
///  - Blackwell cc 12.0 with >= 48 GB (RTX PRO 5000 72 GB): 8 with conf 0.55: IQ3_S +2.4%.
///  - Desktop Blackwell cc 12.0 with >= 15 GB (RTX 5080 16 GB, RTX 5090 32 GB): 8, measured +10.5% (5K prompt) and +89% (review 8K temp 0.7).
///  - other Blackwell (cc 12.1 DGX Spark, or cards under 15 GB like RTX 5070 12 GB): 6.
///  - everything else: unmeasured, --spec as given.
inline int dflash2_auto_cap(bool uma, int cc_major, int cc_minor, size_t vram_bytes) {
    if (uma) return 8;
    if (cc_major == 12) return dflash2_blackwell_w8(cc_major, cc_minor, vram_bytes) ? 8 : 6;
    return 0;
}

/// A 12 GB NVIDIA card (< 13 GiB, CUDA): the MTP drafter was faster in most measurements, which the engine says once.
inline bool dflash2_small_nvidia(bool cuda, size_t total_bytes) { return cuda && total_bytes < ((size_t) 13 << 30); }

/// Clamps a speculative depth K safely within [min_k, max_k] (handling inverted or out-of-range bounds).
inline constexpr int clamp_swift_spec_depth(int k,
                                            int min_k = kSwiftDynSpecMinDepth,
                                            int max_k = kSwiftDynSpecMaxDepth) noexcept {
    const int lo = min_k < kSwiftDynSpecMinDepth ? kSwiftDynSpecMinDepth
                   : (min_k > kSwiftDynSpecMaxDepth ? kSwiftDynSpecMaxDepth : min_k);
    const int hi_raw = max_k < kSwiftDynSpecMinDepth ? kSwiftDynSpecMinDepth
                       : (max_k > kSwiftDynSpecMaxDepth ? kSwiftDynSpecMaxDepth : max_k);
    const int hi = hi_raw < lo ? lo : hi_raw;
    return k < lo ? lo : (k > hi ? hi : k);
}

/// Computes the maximum speculative depth K (1..6) for Swift GGUF dynamic depth selection.
/// Honors dynamic STRATA_SWIFT_DYN_SPEC_MAX_K env override (never cached) and accounts for
/// RX 7800 XT (~94-96% partial residency) spill tiers while preserving full sm_86 CUDA parity.
inline int swift_spec_depth_cap(bool is_rx7800xt_partial_residency,
                                double residency_ratio,
                                int requested_max_k = kSwiftDynSpecMaxDepth) noexcept {
    int cap = clamp_swift_spec_depth(requested_max_k);

    if (const char* env_max = std::getenv("STRATA_SWIFT_DYN_SPEC_MAX_K");
        env_max != nullptr && env_max[0] != '\0') {
        char* end = nullptr;
        const int saved_errno = errno;
        errno = 0;
        const long long parsed = std::strtoll(env_max, &end, 10);
        const int parse_errno = errno;
        errno = saved_errno;
        if (end != env_max && *end == '\0') {
            if (parse_errno == ERANGE) {
                cap = (parsed == std::numeric_limits<long long>::min())
                    ? kSwiftDynSpecMinDepth
                    : kSwiftDynSpecMaxDepth;
            } else if (parsed >= static_cast<long long>(std::numeric_limits<int>::min()) &&
                       parsed <= static_cast<long long>(std::numeric_limits<int>::max())) {
                cap = clamp_swift_spec_depth(static_cast<int>(parsed));
            }
        }
    }

    if (!is_rx7800xt_partial_residency) {
        return cap;
    }

    const double ratio = std::isfinite(residency_ratio)
                             ? std::clamp(residency_ratio, 0.0, 1.0)
                             : 1.0;
    if (ratio >= 0.94) {
        return cap;
    }
    if (ratio >= 0.85) {
        return std::min(cap, 4);
    }
    return std::min(cap, 2);
}

}  // namespace strata::core
