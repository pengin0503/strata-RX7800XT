// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/rdna3_vgpr_audit.hpp
//
// Arch-keyed VGPR occupancy cliff diagnostics for AMD RDNA3 (gfx1101, Wave32, granule 16)
// and RDNA4 (gfx1200/gfx1201, Wave32, granule 24 — exact table from MistVVK/XeStrata
// commit 53da26c4db455da72baf97915c5ca949abd723df / kusuriya-labs/shelf
// 0a70273cc1c2a86bfe54079f9fde51d755da6916, MIT).
//
// NEVER misapply RDNA4 granule=24 bounds to gfx1101! Every helper explicitly dispatches
// on the gfx architecture string and returns -1 / 0 for unknown architectures.

#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace strata::glimmer::roofline {

// --- RDNA4 (gfx1200 / gfx1201) exact empirical constants from XeStrata/shelf ---
inline constexpr int32_t kRdna4EffectiveVgprDwordsPerSimd = 47104;
inline constexpr int32_t kRdna4VgprGranule = 24;
inline constexpr int32_t kRdna4MaxWavesPerSimd = 16;
inline constexpr int32_t kRdna4Vgpr16WaveMax = 96;
inline constexpr int32_t kRdna4Vgpr12WaveMax = 120;
inline constexpr int32_t kRdna4Vgpr10WaveMax = 144;

// --- RDNA3 (gfx1101, RX 7800 XT) Wave32 theoretical VGPR file model ---
// AMD RDNA3 ISA: 1536 VGPRs per SIMD (49152 dwords = 1536 * 32 lanes),
// Wave32 allocation granule = 16 VGPRs (max 16 waves/SIMD = 96 VGPRs/lane).
// Cliff thresholds: floor(1536 / (waves * 16)) * 16 -> 96 (16w), 128 (12w), 144 (10w),
// 192 (8w), 256 (6w).
inline constexpr int32_t kRdna3VgprsPerSimd = 1536;
inline constexpr int32_t kRdna3VgprGranule = 16;
inline constexpr int32_t kRdna3MaxWavesPerSimd = 16;
inline constexpr int32_t kRdna3Vgpr16WaveMax = 96;

enum class RdnaVgprArch {
    kUnknown = 0,
    kRdna3Gfx1101,
    kRdna4Gfx120x,
};

inline constexpr RdnaVgprArch classify_rdna_vgpr_arch(std::string_view arch) noexcept {
    if (arch.rfind("gfx110", 0) == 0) return RdnaVgprArch::kRdna3Gfx1101;
    if (arch.rfind("gfx120", 0) == 0) return RdnaVgprArch::kRdna4Gfx120x;
    return RdnaVgprArch::kUnknown;
}

inline constexpr int32_t rdna_vgpr_granule(std::string_view arch) noexcept {
    switch (classify_rdna_vgpr_arch(arch)) {
        case RdnaVgprArch::kRdna3Gfx1101: return kRdna3VgprGranule;
        case RdnaVgprArch::kRdna4Gfx120x: return kRdna4VgprGranule;
        case RdnaVgprArch::kUnknown: return -1;
    }
    return -1;
}

inline constexpr int32_t rdna4_vgpr_waves_per_simd(int32_t num_regs) noexcept {
    if (num_regs <= 0) return -1;
    if (num_regs <= kRdna4Vgpr16WaveMax) return kRdna4MaxWavesPerSimd;
    if (num_regs <= kRdna4Vgpr12WaveMax) return 12;
    if (num_regs <= kRdna4Vgpr10WaveMax) return 10;
    const int32_t alloc = ((num_regs + kRdna4VgprGranule - 1) / kRdna4VgprGranule) * kRdna4VgprGranule;
    return std::max<int32_t>(1, kRdna4EffectiveVgprDwordsPerSimd / (alloc * 32));
}

inline constexpr int32_t rdna3_vgpr_waves_per_simd(int32_t num_regs) noexcept {
    if (num_regs <= 0) return -1;
    if (num_regs <= kRdna3Vgpr16WaveMax) return kRdna3MaxWavesPerSimd;
    const int32_t alloc = ((num_regs + kRdna3VgprGranule - 1) / kRdna3VgprGranule) * kRdna3VgprGranule;
    if (alloc > 256) return -1;
    return std::max<int32_t>(1, std::min<int32_t>(kRdna3MaxWavesPerSimd, kRdna3VgprsPerSimd / alloc));
}

/// Arch-keyed estimated waves/SIMD from compiled kernel VGPR count.
/// Returns -1 if arch is unsupported or num_regs <= 0.
inline constexpr int32_t rdna_vgpr_waves_per_simd(std::string_view arch, int32_t num_regs) noexcept {
    switch (classify_rdna_vgpr_arch(arch)) {
        case RdnaVgprArch::kRdna3Gfx1101: return rdna3_vgpr_waves_per_simd(num_regs);
        case RdnaVgprArch::kRdna4Gfx120x: return rdna4_vgpr_waves_per_simd(num_regs);
        case RdnaVgprArch::kUnknown: return -1;
    }
    return -1;
}

/// Returns how many VGPRs to trim to reach the next lower occupancy cliff boundary,
/// or 0 if already at maximum occupancy / unsupported arch.
inline constexpr int32_t rdna_next_vgpr_cliff(std::string_view arch, int32_t num_regs) noexcept {
    if (num_regs <= 0) return 0;
    const RdnaVgprArch a = classify_rdna_vgpr_arch(arch);
    if (a == RdnaVgprArch::kRdna4Gfx120x) {
        if (num_regs <= kRdna4Vgpr16WaveMax) return 0;
        constexpr int32_t kBounds[] = {240, 216, 192, 168, 144, 120, 96};
        for (int32_t b : kBounds) {
            if (num_regs > b) return num_regs - b;
        }
        return 0;
    }
    if (a == RdnaVgprArch::kRdna3Gfx1101) {
        if (num_regs <= kRdna3Vgpr16WaveMax) return 0;
        // RDNA3 Wave32 granule-16 occupancy cliff boundaries (descending).
        constexpr int32_t kBounds[] = {240, 224, 208, 192, 176, 160, 144, 128, 112, 96};
        const int32_t cur_w = rdna3_vgpr_waves_per_simd(num_regs);
        for (int32_t b : kBounds) {
            if (num_regs > b && rdna3_vgpr_waves_per_simd(b) > cur_w) {
                return num_regs - b;
            }
        }
        return 0;
    }
    return 0;
}

struct VgprCliffAdvice {
    int32_t waves_per_simd = -1;
    int32_t trim_vgprs = 0;
    int32_t target_waves_per_simd = -1;
    bool near_cliff = false;  ///< true when 1 <= trim_vgprs <= 8 improves wave occupancy
};

inline constexpr VgprCliffAdvice rdna_vgpr_audit(std::string_view arch, int32_t num_regs,
                                                 int32_t near_cliff_threshold = 8) noexcept {
    VgprCliffAdvice out;
    out.waves_per_simd = rdna_vgpr_waves_per_simd(arch, num_regs);
    if (out.waves_per_simd <= 0) return out;
    out.trim_vgprs = rdna_next_vgpr_cliff(arch, num_regs);
    if (out.trim_vgprs > 0) {
        out.target_waves_per_simd = rdna_vgpr_waves_per_simd(arch, num_regs - out.trim_vgprs);
        out.near_cliff = (out.trim_vgprs <= near_cliff_threshold) &&
                         (out.target_waves_per_simd > out.waves_per_simd);
    } else {
        out.target_waves_per_simd = out.waves_per_simd;
    }
    return out;
}

}  // namespace strata::glimmer::roofline
