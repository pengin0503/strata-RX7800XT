// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Single-point opt-in wiring header for the 11 RX 7800 XT (gfx1101) HIP prototype kernels
// located in tools/patches/hip_prototypes/*.cuh.
//
// Invariants:
//   - Strictly opt-in, default OFF: every STRATA_RX7800XT_* macro defaults to 0.
//   - Each prototype .cuh is #include'd ONLY when its corresponding macro is enabled (== 1).
//   - Compiles cleanly under host C++20 (-Wall -Wextra) and HIP/ROCm both when all 11 macros
//     are 0 (default) and when all 11 macros are 1 (full opt-in build), with zero macro-redefinition
//     warnings or caller-macro leakage.
//   - Exposes constexpr rx7800xt_optin_feature_mask() and a runtime descriptor table
//     (Rx7800XtOptInFeature) for engine startup diagnostics and tests.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

// ---- Default all 11 RX 7800 XT HIP prototype opt-in macros to 0 (default OFF) ----
#ifndef STRATA_RX7800XT_D256_WMMA_FA
#define STRATA_RX7800XT_D256_WMMA_FA 0
#endif

#ifndef STRATA_RX7800XT_FRSPEC48K_MTP
#define STRATA_RX7800XT_FRSPEC48K_MTP 0
#endif

#ifndef STRATA_RX7800XT_GDN_SPECLA_BOLE
#define STRATA_RX7800XT_GDN_SPECLA_BOLE 0
#endif

#ifndef STRATA_RX7800XT_GROUPED_WMMA_PREFILL
#define STRATA_RX7800XT_GROUPED_WMMA_PREFILL 0
#endif

#ifndef STRATA_RX7800XT_HC_FUSION_SAMPLE
#define STRATA_RX7800XT_HC_FUSION_SAMPLE 0
#endif

#ifndef STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH
#define STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH 0
#endif

#ifndef STRATA_RX7800XT_MALL_DLC_MOE
#define STRATA_RX7800XT_MALL_DLC_MOE 0
#endif

#ifndef STRATA_RX7800XT_OCTAVE_K3V4
#define STRATA_RX7800XT_OCTAVE_K3V4 0
#endif

#ifndef STRATA_RX7800XT_POOLED_QSA_INDEXER
#define STRATA_RX7800XT_POOLED_QSA_INDEXER 0
#endif

#ifndef STRATA_RX7800XT_QSA_UDOT8_FA
#define STRATA_RX7800XT_QSA_UDOT8_FA 0
#endif

#ifndef STRATA_RX7800XT_TURBOQUANT_POLAR_QJL
#define STRATA_RX7800XT_TURBOQUANT_POLAR_QJL 0
#endif

// ---- Companion opt-in CMake switches (also default OFF) ----
#ifndef STRATA_QSA_VERIFY_FUSED
#define STRATA_QSA_VERIFY_FUSED 0
#endif

#ifndef STRATA_SPEC_SAMPLING_COUPLING
#define STRATA_SPEC_SAMPLING_COUPLING 0
#endif

// ---- R49 GPU-autonomous zero-CPU-sync decode opt-in switches (default OFF) ----
#ifndef STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE
#define STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE 0
#endif

#ifndef STRATA_GPU_AUTONOMOUS_DECODE
#define STRATA_GPU_AUTONOMOUS_DECODE 0
#endif

// ---- Conditional includes of tools/patches/hip_prototypes/*.cuh ----
// Preserve any caller-defined helper macros and undefine shared prototype qualifier macros
// between includes so all 11 headers can coexist in one TU with zero -Wmacro-redefined warnings.
#if (STRATA_RX7800XT_D256_WMMA_FA != 0) || (STRATA_RX7800XT_FRSPEC48K_MTP != 0) ||         \
    (STRATA_RX7800XT_GDN_SPECLA_BOLE != 0) || (STRATA_RX7800XT_GROUPED_WMMA_PREFILL != 0) || \
    (STRATA_RX7800XT_HC_FUSION_SAMPLE != 0) || (STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH != 0) || \
    (STRATA_RX7800XT_MALL_DLC_MOE != 0) || (STRATA_RX7800XT_OCTAVE_K3V4 != 0) ||             \
    (STRATA_RX7800XT_POOLED_QSA_INDEXER != 0) || (STRATA_RX7800XT_QSA_UDOT8_FA != 0) ||      \
    (STRATA_RX7800XT_TURBOQUANT_POLAR_QJL != 0)

#pragma push_macro("STRATA_HD")
#pragma push_macro("STRATA_DEV")
#pragma push_macro("STRATA_GLOBAL")
#pragma push_macro("STRATA_FORCEINLINE")
#pragma push_macro("STRATA_D")
#pragma push_macro("STRATA_FINL")

#if STRATA_RX7800XT_D256_WMMA_FA
#include "d256_wmma_fa_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_FRSPEC48K_MTP
#undef STRATA_HD
#undef STRATA_DEV
#undef STRATA_GLOBAL
#undef STRATA_FORCEINLINE
#include "frspec48k_mtp_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_GDN_SPECLA_BOLE
#undef STRATA_HD
#undef STRATA_DEV
#undef STRATA_GLOBAL
#include "gdn_specla_bole_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_GROUPED_WMMA_PREFILL
#undef STRATA_HD
#undef STRATA_D
#undef STRATA_FORCEINLINE
#include "grouped_wmma_prefill_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_HC_FUSION_SAMPLE
#undef STRATA_HD
#undef STRATA_DEV
#include "hc_fusion_wave32_sample_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH
#include "linux_rocm_kfd_fastpath_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_MALL_DLC_MOE
#undef STRATA_HD
#undef STRATA_DEV
#include "mall_dlc_moe_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_OCTAVE_K3V4
#undef STRATA_HD
#undef STRATA_FINL
#include "octave_k3v4_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_POOLED_QSA_INDEXER
#undef STRATA_HD
#undef STRATA_DEV
#include "pooled_qsa_indexer_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_QSA_UDOT8_FA
#include "qsa_udot8_fa_gfx1101.cuh"
#endif

#if STRATA_RX7800XT_TURBOQUANT_POLAR_QJL
#undef STRATA_HD
#undef STRATA_DEV
#undef STRATA_FINL
#include "turboquant_polar_qjl_gfx1101.cuh"
#endif

#pragma pop_macro("STRATA_FINL")
#pragma pop_macro("STRATA_D")
#pragma pop_macro("STRATA_FORCEINLINE")
#pragma pop_macro("STRATA_GLOBAL")
#pragma pop_macro("STRATA_DEV")
#pragma pop_macro("STRATA_HD")

#endif  // any STRATA_RX7800XT_* enabled

#if (STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE != 0) || (STRATA_GPU_AUTONOMOUS_DECODE != 0)
#include "rx7800xt_gpu_autonomous_decode.cuh"
#endif

namespace strata::kernels {

inline constexpr std::size_t kRx7800XtOptInFeatureCount = 11;
inline constexpr uint32_t kRx7800XtOptInAllMask = (1u << kRx7800XtOptInFeatureCount) - 1u;

enum class Rx7800XtOptInBit : uint32_t {
    D256WmmaFa            = 0,
    FrSpec48kMtp          = 1,
    GdnSpecLaBole         = 2,
    GroupedWmmaPrefill    = 3,
    HcFusionSample        = 4,
    LinuxRocmKfdFastpath  = 5,
    MallDlcMoe            = 6,
    OctaveK3V4            = 7,
    PooledQsaIndexer      = 8,
    QsaUdot8Fa            = 9,
    TurboQuantPolarQjl    = 10,
};

struct Rx7800XtOptInFeature {
    uint32_t bit;
    uint32_t mask;
    const char* macro_name;
    const char* header_file;
    const char* tier;
    const char* summary;
    bool compiled_in;
};

inline constexpr std::array<Rx7800XtOptInFeature, kRx7800XtOptInFeatureCount>
    kRx7800XtOptInFeatures = {{
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::D256WmmaFa),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::D256WmmaFa),
            "STRATA_RX7800XT_D256_WMMA_FA",
            "d256_wmma_fa_gfx1101.cuh",
            "S",
            "D=256 Wave32 WMMA FlashAttention for gfx1101",
            (STRATA_RX7800XT_D256_WMMA_FA != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::FrSpec48kMtp),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::FrSpec48kMtp),
            "STRATA_RX7800XT_FRSPEC48K_MTP",
            "frspec48k_mtp_gfx1101.cuh",
            "S",
            "FR-Spec 48K MALL-resident MTP draft head + CurveK",
            (STRATA_RX7800XT_FRSPEC48K_MTP != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::GdnSpecLaBole),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::GdnSpecLaBole),
            "STRATA_RX7800XT_GDN_SPECLA_BOLE",
            "gdn_specla_bole_gfx1101.cuh",
            "A",
            "GDN SpecLA + BOLE linear-attention speculative update",
            (STRATA_RX7800XT_GDN_SPECLA_BOLE != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::GroupedWmmaPrefill),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::GroupedWmmaPrefill),
            "STRATA_RX7800XT_GROUPED_WMMA_PREFILL",
            "grouped_wmma_prefill_gfx1101.cuh",
            "S",
            "Grouped Wave32 WMMA MoE prefill kernel for gfx1101",
            (STRATA_RX7800XT_GROUPED_WMMA_PREFILL != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::HcFusionSample),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::HcFusionSample),
            "STRATA_RX7800XT_HC_FUSION_SAMPLE",
            "hc_fusion_wave32_sample_gfx1101.cuh",
            "B",
            "Hyper-Connection fusion + Wave32 GPU top-k sampler",
            (STRATA_RX7800XT_HC_FUSION_SAMPLE != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::LinuxRocmKfdFastpath),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::LinuxRocmKfdFastpath),
            "STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH",
            "linux_rocm_kfd_fastpath_gfx1101.cuh",
            "S",
            "Linux ROCm 10.2 KFD + MALL/DLC fast-path helpers",
            (STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::MallDlcMoe),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::MallDlcMoe),
            "STRATA_RX7800XT_MALL_DLC_MOE",
            "mall_dlc_moe_gfx1101.cuh",
            "S",
            "RDNA3 MALL/DLC cache-policy MoE buffer-load helpers",
            (STRATA_RX7800XT_MALL_DLC_MOE != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::OctaveK3V4),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::OctaveK3V4),
            "STRATA_RX7800XT_OCTAVE_K3V4",
            "octave_k3v4_gfx1101.cuh",
            "B",
            "Octave K3/V4 248-byte KV compression for gfx1101",
            (STRATA_RX7800XT_OCTAVE_K3V4 != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::PooledQsaIndexer),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::PooledQsaIndexer),
            "STRATA_RX7800XT_POOLED_QSA_INDEXER",
            "pooled_qsa_indexer_gfx1101.cuh",
            "A",
            "Pooled r=4 QSA sparse-attention indexer for gfx1101",
            (STRATA_RX7800XT_POOLED_QSA_INDEXER != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::QsaUdot8Fa),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::QsaUdot8Fa),
            "STRATA_RX7800XT_QSA_UDOT8_FA",
            "qsa_udot8_fa_gfx1101.cuh",
            "B",
            "QSA v_dot8_u32_u4 Wave32 FlashAttention prototype",
            (STRATA_RX7800XT_QSA_UDOT8_FA != 0),
        },
        {
            static_cast<uint32_t>(Rx7800XtOptInBit::TurboQuantPolarQjl),
            1u << static_cast<uint32_t>(Rx7800XtOptInBit::TurboQuantPolarQjl),
            "STRATA_RX7800XT_TURBOQUANT_POLAR_QJL",
            "turboquant_polar_qjl_gfx1101.cuh",
            "S",
            "TurboQuant PolarQuant + QJL 224-byte KV kernel",
            (STRATA_RX7800XT_TURBOQUANT_POLAR_QJL != 0),
        },
    }};

constexpr uint32_t rx7800xt_optin_feature_mask() noexcept {
    uint32_t mask = 0u;
    for (const auto& f : kRx7800XtOptInFeatures) {
        if (f.compiled_in) {
            mask |= f.mask;
        }
    }
    return mask;
}

constexpr std::size_t rx7800xt_optin_enabled_count() noexcept {
    std::size_t count = 0u;
    for (const auto& f : kRx7800XtOptInFeatures) {
        if (f.compiled_in) {
            ++count;
        }
    }
    return count;
}

constexpr bool rx7800xt_optin_is_enabled(Rx7800XtOptInBit bit) noexcept {
    const uint32_t idx = static_cast<uint32_t>(bit);
    if (idx >= kRx7800XtOptInFeatureCount) {
        return false;
    }
    return kRx7800XtOptInFeatures[idx].compiled_in;
}

constexpr const Rx7800XtOptInFeature* rx7800xt_optin_find_feature(std::string_view macro_name) noexcept {
    for (const auto& f : kRx7800XtOptInFeatures) {
        if (std::string_view(f.macro_name) == macro_name) {
            return &f;
        }
    }
    return nullptr;
}

constexpr bool rx7800xt_qsa_verify_fused_enabled() noexcept {
    return (STRATA_QSA_VERIFY_FUSED != 0);
}

constexpr bool rx7800xt_spec_sampling_coupling_enabled() noexcept {
    return (STRATA_SPEC_SAMPLING_COUPLING != 0);
}

constexpr bool rx7800xt_gpu_autonomous_decode_compiled_in() noexcept {
    return (STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE != 0) || (STRATA_GPU_AUTONOMOUS_DECODE != 0);
}

inline bool rx7800xt_parse_optin_env_flag(const char* raw, bool default_val = false) noexcept {
    if (raw == nullptr) {
        return default_val;
    }
    std::string_view sv(raw);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    if (sv.empty()) {
        return default_val;
    }
    auto eq_ci = [&](std::string_view lit) noexcept {
        if (sv.size() != lit.size()) {
            return false;
        }
        for (std::size_t i = 0; i < sv.size(); ++i) {
            unsigned char c = static_cast<unsigned char>(sv[i]);
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<unsigned char>(c - 'A' + 'a');
            }
            if (c != static_cast<unsigned char>(lit[i])) {
                return false;
            }
        }
        return true;
    };
    if (eq_ci("1") || eq_ci("true") || eq_ci("on") || eq_ci("yes")) {
        return true;
    }
    if (eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no")) {
        return false;
    }
    return default_val;
}

// Dynamic std::getenv parser for STRATA_GPU_AUTONOMOUS_DECODE (default OFF, never statically cached).
inline bool rx7800xt_gpu_autonomous_decode_env_enabled() noexcept {
    return rx7800xt_parse_optin_env_flag(std::getenv("STRATA_GPU_AUTONOMOUS_DECODE"), false);
}

inline bool rx7800xt_gpu_autonomous_decode_enabled() noexcept {
    const char* raw = std::getenv("STRATA_GPU_AUTONOMOUS_DECODE");
    if (raw != nullptr && raw[0] != '\0') {
        return rx7800xt_parse_optin_env_flag(raw, false);
    }
    return rx7800xt_gpu_autonomous_decode_compiled_in();
}

inline std::string rx7800xt_optin_diagnostics_summary() {
    std::string out = "rx7800xt_hip_optin=";
    out += std::to_string(rx7800xt_optin_enabled_count());
    out += "/";
    out += std::to_string(kRx7800XtOptInFeatureCount);
    out += " [";
    bool first = true;
    for (const auto& f : kRx7800XtOptInFeatures) {
        if (!f.compiled_in) {
            continue;
        }
        if (!first) {
            out += ",";
        }
        out += f.macro_name;
        first = false;
    }
    if (first) {
        out += "none";
    }
    out += "]";
    return out;
}

}  // namespace strata::kernels
