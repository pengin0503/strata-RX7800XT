// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host C++20 unit test for engine/include/strata/kernels/rx7800xt_hip_optin_wiring.hpp
// and engine/include/strata/core/script_guard.hpp.
//
// Verified in two compilation passes:
//   Pass 1 (default): all 11 STRATA_RX7800XT_* macros OFF -> feature_mask == 0
//   Pass 2 (full opt-in): all 11 STRATA_RX7800XT_* macros ON + -Itools/patches/hip_prototypes
//                         -> feature_mask == (1u << 11) - 1 (0x7FF)

#include "strata/kernels/rx7800xt_hip_optin_wiring.hpp"
#include "strata/core/script_guard.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "rx7800xt_hip_optin_wiring_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool test_descriptor_table_invariants() {
    using namespace strata::kernels;

    if (!expect(kRx7800XtOptInFeatures.size() == 11u, "descriptor table must have 11 entries")) {
        return false;
    }
    if (!expect(kRx7800XtOptInAllMask == ((1u << 11) - 1u), "all-mask must be 0x7FF")) {
        return false;
    }

    uint32_t seen_bits = 0u;
    std::size_t expected_enabled = 0u;
    const uint32_t mask = rx7800xt_optin_feature_mask();

    for (std::size_t i = 0; i < kRx7800XtOptInFeatures.size(); ++i) {
        const auto& f = kRx7800XtOptInFeatures[i];
        if (!expect(f.bit == static_cast<uint32_t>(i), "feature bit index must match array index")) {
            return false;
        }
        if (!expect(f.mask == (1u << i), "feature bitmask must be 1u << bit")) {
            return false;
        }
        if (!expect((seen_bits & f.mask) == 0u, "feature bits must be unique")) {
            return false;
        }
        seen_bits |= f.mask;

        const std::string_view macro_sv(f.macro_name);
        const std::string_view hdr_sv(f.header_file);
        const std::string_view tier_sv(f.tier);
        if (!expect(macro_sv.rfind("STRATA_RX7800XT_", 0) == 0, "macro name must start with STRATA_RX7800XT_")) {
            return false;
        }
        if (!expect(hdr_sv.size() > 4 && hdr_sv.substr(hdr_sv.size() - 4) == ".cuh",
                    "header_file must end with .cuh")) {
            return false;
        }
        if (!expect(tier_sv == "S" || tier_sv == "A" || tier_sv == "B", "tier must be S, A, or B")) {
            return false;
        }
        if (!expect(f.summary != nullptr && f.summary[0] != '\0', "summary must be non-empty")) {
            return false;
        }

        const bool bit_set = (mask & f.mask) != 0u;
        if (!expect(bit_set == f.compiled_in, "compiled_in must match rx7800xt_optin_feature_mask()")) {
            return false;
        }
        if (!expect(rx7800xt_optin_is_enabled(static_cast<Rx7800XtOptInBit>(i)) == f.compiled_in,
                    "rx7800xt_optin_is_enabled must match compiled_in")) {
            return false;
        }
        const auto* found = rx7800xt_optin_find_feature(macro_sv);
        if (!expect(found == &f, "rx7800xt_optin_find_feature must return exact descriptor")) {
            return false;
        }
        if (f.compiled_in) {
            ++expected_enabled;
        }
    }

    if (!expect(seen_bits == kRx7800XtOptInAllMask, "all 11 bits must be covered")) {
        return false;
    }
    if (!expect(rx7800xt_optin_enabled_count() == expected_enabled, "enabled count must match popcount")) {
        return false;
    }
    if (!expect(rx7800xt_optin_find_feature("STRATA_RX7800XT_NONEXISTENT") == nullptr,
                "unknown feature lookup must return nullptr")) {
        return false;
    }
    if (!expect(!rx7800xt_optin_is_enabled(static_cast<Rx7800XtOptInBit>(99u)),
                "out-of-range bit query must return false")) {
        return false;
    }
    if (!expect(rx7800xt_qsa_verify_fused_enabled() == (STRATA_QSA_VERIFY_FUSED != 0),
                "STRATA_QSA_VERIFY_FUSED helper must match macro")) {
        return false;
    }
    if (!expect(rx7800xt_spec_sampling_coupling_enabled() == (STRATA_SPEC_SAMPLING_COUPLING != 0),
                "STRATA_SPEC_SAMPLING_COUPLING helper must match macro")) {
        return false;
    }

    return true;
}

bool test_compile_mode_expectations() {
    using namespace strata::kernels;

    constexpr uint32_t kExpectedMask =
        (STRATA_RX7800XT_D256_WMMA_FA != 0 ? (1u << 0) : 0u) |
        (STRATA_RX7800XT_FRSPEC48K_MTP != 0 ? (1u << 1) : 0u) |
        (STRATA_RX7800XT_GDN_SPECLA_BOLE != 0 ? (1u << 2) : 0u) |
        (STRATA_RX7800XT_GROUPED_WMMA_PREFILL != 0 ? (1u << 3) : 0u) |
        (STRATA_RX7800XT_HC_FUSION_SAMPLE != 0 ? (1u << 4) : 0u) |
        (STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH != 0 ? (1u << 5) : 0u) |
        (STRATA_RX7800XT_MALL_DLC_MOE != 0 ? (1u << 6) : 0u) |
        (STRATA_RX7800XT_OCTAVE_K3V4 != 0 ? (1u << 7) : 0u) |
        (STRATA_RX7800XT_POOLED_QSA_INDEXER != 0 ? (1u << 8) : 0u) |
        (STRATA_RX7800XT_QSA_UDOT8_FA != 0 ? (1u << 9) : 0u) |
        (STRATA_RX7800XT_TURBOQUANT_POLAR_QJL != 0 ? (1u << 10) : 0u);

    static_assert(rx7800xt_optin_feature_mask() == kExpectedMask,
                  "constexpr feature mask mismatch");

    if (!expect(rx7800xt_optin_feature_mask() == kExpectedMask,
                "runtime feature mask must match compile-time macro mask")) {
        return false;
    }

    const std::string summary = rx7800xt_optin_diagnostics_summary();
    if constexpr (kExpectedMask == 0u) {
        if (!expect(rx7800xt_optin_enabled_count() == 0u, "default build must have 0 opt-in features")) {
            return false;
        }
        if (!expect(summary == "rx7800xt_hip_optin=0/11 [none]",
                    "default diagnostics summary must report 0/11 [none]")) {
            return false;
        }
    } else if constexpr (kExpectedMask == kRx7800XtOptInAllMask) {
        if (!expect(rx7800xt_optin_enabled_count() == 11u, "full opt-in build must have 11 opt-in features")) {
            return false;
        }
        if (!expect(summary.find("rx7800xt_hip_optin=11/11 [") == 0,
                    "full opt-in diagnostics summary must report 11/11")) {
            return false;
        }
    }

    // Verify each included prototype header's host symbols compile and match expected constants.
#if STRATA_RX7800XT_D256_WMMA_FA
    if (!expect(strata::hip_proto::d256_wmma_fa::kHeadDim == 256, "d256_wmma_fa kHeadDim == 256")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_FRSPEC48K_MTP
    if (!expect(strata::rx7800xt::frspec48k::FRSPEC_48K_VOCAB == 49152u, "frspec48k vocab == 49152")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_GDN_SPECLA_BOLE
    if (!expect(strata::gdn_specla::GdnConfig::kNumGdnLayers == 30u, "gdn_specla kNumGdnLayers == 30")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_GROUPED_WMMA_PREFILL
    if (!expect(strata::gfx1101::grouped_wmma::kPrototypeEnabled, "grouped_wmma kPrototypeEnabled")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_HC_FUSION_SAMPLE
    if (!expect(strata::gfx1101::kHcStreams == 4, "hc_fusion kHcStreams == 4")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH
    if (!expect(strata::hip_proto::linux_rocm_kfd::kTargetGfxIsa == 1101u, "linux_rocm_kfd kTargetGfxIsa == 1101")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_MALL_DLC_MOE
    if (!expect(strata::gfx1101::mall_dlc::default_mall_dlc_enabled(), "mall_dlc default_mall_dlc_enabled()")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_OCTAVE_K3V4
    if (!expect(strata::octave_k3v4::kSlotBytes == 248u, "octave_k3v4 kSlotBytes == 248")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_POOLED_QSA_INDEXER
    if (!expect(strata::hip_proto::pooled_qsa::kTopKTokens == 2048u, "pooled_qsa kTopKTokens == 2048")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_QSA_UDOT8_FA
    if (!expect(strata::gfx1101::qsa_udot8::kWaveSize == 32, "qsa_udot8 kWaveSize == 32")) {
        return false;
    }
#endif
#if STRATA_RX7800XT_TURBOQUANT_POLAR_QJL
    if (!expect(strata::turboquant_polar_qjl::kSlotPayloadBytes == 224u, "turboquant kSlotPayloadBytes == 224")) {
        return false;
    }
#endif

    return true;
}

bool test_script_guard_wired_smoke() {
    using namespace strata::core;

    ScriptGuard guard;
    if (!expect(!guard.active(), "ScriptGuard must default to inactive (OFF)")) {
        return false;
    }

    ScriptDriftConfig cfg;
    if (!expect(!cfg.enabled, "ScriptDriftConfig must default to OFF")) {
        return false;
    }
    const auto off_res = detect_script_drift("RX 7800 XT 日本語 привет", cfg);
    if (!expect(!off_res.drifted, "disabled ScriptDriftConfig must not report drift")) {
        return false;
    }

    cfg.enabled = true;
    cfg.target_lang = "ja";
    cfg.allow_latin = true;
    const auto clean_res = detect_script_drift("RX 7800 XT (gfx1101) で ROCm 10.2 を検証します。", cfg);
    if (!expect(!clean_res.drifted && clean_res.offending_count == 0u,
                "Japanese + Latin mixed text must not trigger drift")) {
        return false;
    }

    const auto drift_res = detect_script_drift("日本語の途中に привет が混入", cfg);
    if (!expect(drift_res.drifted && drift_res.offending_script == ScriptKind::Cyrillic,
                "Cyrillic bleed in Japanese text must be detected")) {
        return false;
    }

    if (!expect(!script_guard_env_enabled(nullptr) && !script_guard_env_enabled("0") &&
                    !script_guard_env_enabled("off") && script_guard_env_enabled("1") &&
                    script_guard_env_enabled("ja"),
                "script_guard_env_enabled truth table")) {
        return false;
    }

    return true;
}

}  // namespace

int main() {
    if (!test_descriptor_table_invariants()) return 1;
    if (!test_compile_mode_expectations()) return 1;
    if (!test_script_guard_wired_smoke()) return 1;

    std::printf(
        "rx7800xt_hip_optin_wiring_test PASS (%d checks, mask=0x%03x, %s)\n",
        g_checks,
        strata::kernels::rx7800xt_optin_feature_mask(),
        strata::kernels::rx7800xt_optin_diagnostics_summary().c_str());
    return 0;
}
