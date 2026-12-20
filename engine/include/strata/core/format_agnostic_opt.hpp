#pragma once
// engine/include/strata/core/format_agnostic_opt.hpp
//
// Model-Format-Agnostic (Dual-Engine: GGUF `strata.exe` + `.strata` `strata-q4-lite.exe`)
// RX 7800 XT (`gfx1101`, Win11 / ROCm 10.2) Breakthrough Optimization Contract.
//
// Every switch in this header is:
//   - Strictly opt-in, default OFF (Delta-KLD = 0.0 when disabled).
//   - Independent of weight storage format (GGUF / .strata / IQ3_S / IQ4_XS / Q4_K / etc.).
//   - Free of IQ2 quantization and leaves `ink_*` untouched.
//
// Header-only C++17, no device types, safe to include from both engines and CPU tests.

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace format_agnostic_detail {

inline bool env_is_one(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return false;
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0;
}

inline bool env_is_explicit_zero(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return false;
    const char* v = std::getenv(name);
    return v != nullptr && (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0);
}

inline double env_prob_01(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return 0.0;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return 0.0;
    char* end = nullptr;
    errno = 0;
    const double d = std::strtod(v, &end);
    if (errno != 0 || end == v || !std::isfinite(d) || d <= 0.0) return 0.0;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0) ++end;
    if (*end != '\0') return 0.0;
    return d > 1.0 ? 1.0 : d;
}

}  // namespace format_agnostic_detail

/// Unified format-agnostic optimization flags shared by `strata.exe` (GGUF) and `strata-q4-lite.exe` (.strata).
struct FormatAgnosticOptConfig {
    // Phase B (Prefill, format-agnostic activations/attention)
    bool pf_hc_fuse = false;             ///< STRATA_PF_HC_FUSE=1
    bool rdna3_bf16_fa = false;          ///< STRATA_RDNA3_BF16_FA=1
    // Phase C (Decode routing & speculative cutoff)
    bool cold_dynamic_topk = false;      ///< STRATA_COLD_DYNAMIC_TOPK=1 (Delta-KLD <= 0.005 budget)
    double mtp_cum_p = 0.0;              ///< STRATA_MTP_CUM_P (lossless Delta-KLD = 0.0)
    // Phase D (Decode launch overhead & host-sync dismantling, Delta-KLD = 0.0)
    bool decode_mega_fuse = false;       ///< STRATA_DECODE_MEGA_FUSE=1 (Norm+RoPE + Conv+AB + Q4 fused)
    bool zero_sync_decode = false;       ///< STRATA_ZERO_SYNC_DECODE=1 (adaptive WDDM spin / zero-sync)
    bool zero_copy_moe_mailbox = false;  ///< STRATA_ZERO_COPY_MOE_MAILBOX=1 (64B SPSC mailbox)
    bool strict_zero_ssd = false;        ///< STRATA_STRICT_ZERO_SSD=1 (0-SSD RAM+VRAM enforcement)

    bool any_enabled() const noexcept {
        return pf_hc_fuse || rdna3_bf16_fa || cold_dynamic_topk || mtp_cum_p > 0.0 ||
               decode_mega_fuse || zero_sync_decode || zero_copy_moe_mailbox || strict_zero_ssd;
    }

    static FormatAgnosticOptConfig from_env() noexcept {
        FormatAgnosticOptConfig cfg;
        cfg.pf_hc_fuse = format_agnostic_detail::env_is_one("STRATA_PF_HC_FUSE");
        cfg.rdna3_bf16_fa = format_agnostic_detail::env_is_one("STRATA_RDNA3_BF16_FA");
        cfg.cold_dynamic_topk = format_agnostic_detail::env_is_one("STRATA_COLD_DYNAMIC_TOPK");
        cfg.mtp_cum_p = format_agnostic_detail::env_prob_01("STRATA_MTP_CUM_P");
        cfg.decode_mega_fuse = format_agnostic_detail::env_is_one("STRATA_DECODE_MEGA_FUSE");
        cfg.zero_sync_decode = format_agnostic_detail::env_is_one("STRATA_ZERO_SYNC_DECODE");
        cfg.zero_copy_moe_mailbox = format_agnostic_detail::env_is_one("STRATA_ZERO_COPY_MOE_MAILBOX");
        cfg.strict_zero_ssd = format_agnostic_detail::env_is_one("STRATA_STRICT_ZERO_SSD");
        return cfg;
    }
};

/// Returns true when format-agnostic Decode Intra-Layer Mega-Fusion is enabled (STRATA_DECODE_MEGA_FUSE=1).
inline bool decode_mega_fuse_enabled() noexcept {
    return format_agnostic_detail::env_is_one("STRATA_DECODE_MEGA_FUSE");
}

/// Resolves an individual fusion sub-flag with explicit `=0` kill-switch precedence over STRATA_DECODE_MEGA_FUSE=1.
inline bool resolve_fusion_flag(const char* specific_env, bool fallback_mega_fuse = true) noexcept {
    if (format_agnostic_detail::env_is_explicit_zero(specific_env)) return false;
    if (format_agnostic_detail::env_is_one(specific_env)) return true;
    return fallback_mega_fuse && decode_mega_fuse_enabled();
}

/// RX 7800 XT (gfx1101, Win11 / ROCm 10.2) hard hardware-safety invariant audit.
struct Rx7800XtSafetyStatus {
    bool gpu_max_hw_queues_unset = true;
    bool hip_graph_disabled = true;
    bool safe_cap_within_limit = true;
    int safe_cap_mib = 14848;

    bool all_ok() const noexcept {
        return gpu_max_hw_queues_unset && hip_graph_disabled && safe_cap_within_limit;
    }
};

inline Rx7800XtSafetyStatus audit_rx7800xt_win11_invariants() noexcept {
    Rx7800XtSafetyStatus st;
    const char* hwq = std::getenv("GPU_MAX_HW_QUEUES");
    st.gpu_max_hw_queues_unset = (hwq == nullptr || hwq[0] == '\0');
    st.hip_graph_disabled = !format_agnostic_detail::env_is_one("STRATA_HIP_GRAPH");
    const char* cap = std::getenv("STRATA_HIP_SAFE_CAP_MIB");
    if (cap != nullptr && cap[0] != '\0') {
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(cap, &end, 10);
        while (end && *end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0) ++end;
        if (errno == 0 && end != cap && end != nullptr && *end == '\0' &&
            parsed > 0 && parsed <= 14848) {
            st.safe_cap_mib = static_cast<int>(parsed);
            st.safe_cap_within_limit = true;
        } else {
            st.safe_cap_mib = 0;
            st.safe_cap_within_limit = false;
        }
    }
    return st;
}

}  // namespace strata::core
