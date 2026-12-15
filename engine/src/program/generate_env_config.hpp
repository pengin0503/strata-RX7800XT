// src/program/generate_env_config.hpp - Centralized cached/inline std::getenv helpers for generate.cpp.
#pragma once

#include "generate_numeric.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

namespace strata::program::env_cfg {

namespace detail {

/// Snapshots a process environment variable into an owned std::string so the
/// cached pointer remains valid across later setenv()/unsetenv()/_putenv_s()
/// mutations in generate.cpp.
inline std::optional<std::string> copy_env(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr ? std::optional<std::string>(v) : std::nullopt;
}

inline bool is_eq1(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Safe lock-free tri-state parser via std::strtol (never atoi(getenv(...))).
/// Returns -1 when unset, empty, or unparseable; 0 when explicitly 0; 1 when non-zero.
inline int parse_tristate_strtol(const char* key) noexcept {
    const char* v = std::getenv(key);
    if (v == nullptr || v[0] == '\0') return -1;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return -1;
    return parsed != 0L ? 1 : 0;
}

/// Safe integer parser via std::strtol (never atoi(getenv(...))).
inline int parse_int_strtol(const char* key, int default_val) noexcept {
    const char* v = std::getenv(key);
    if (v == nullptr || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return default_val;
    if (parsed > (std::numeric_limits<int>::max)()) return (std::numeric_limits<int>::max)();
    if (parsed < (std::numeric_limits<int>::min)()) return (std::numeric_limits<int>::min)();
    return static_cast<int>(parsed);
}

inline bool is_gfx1101_arch_name(const char* arch_name) noexcept {
    return arch_name != nullptr && std::strncmp(arch_name, "gfx1101", 7) == 0;
}

}  // namespace detail

// ---- Dynamic STRATA_* environment settings (evaluated freshly per call) ----

#define STRATA_ENV_RAW(fn, var)                                                   \
    inline const char* fn() {                                                     \
        return std::getenv(var);                                                  \
    }

#define STRATA_ENV_SET(fn, var)                                                   \
    inline bool fn() {                                                            \
        return std::getenv(var) != nullptr;                                       \
    }

#define STRATA_ENV_EQ1(fn, var)                                                   \
    inline bool fn() {                                                            \
        return detail::is_eq1(var);                                               \
    }

STRATA_ENV_RAW(trace_raw, "STRATA_TRACE")
inline bool trace_on() { return trace_raw() != nullptr; }

STRATA_ENV_SET(spill_off, "STRATA_SPILL_OFF")

/// Zero is an explicit override. Invalid values must not erase the automatic safety reserve.
inline std::optional<double> resident_headroom_gib() {
    return generate_numeric::gib(std::getenv("STRATA_RESIDENT_HEADROOM_GIB"));
}

inline std::optional<uint64_t> resident_headroom_bytes() {
    if (const auto gib = resident_headroom_gib())
        return static_cast<uint64_t>(*gib * generate_numeric::bytes_per_gib);
    return std::nullopt;
}

/// Converts a non-negative finite GiB value to bytes, saturating before uint64_t overflow.
inline uint64_t gib_to_bytes_clamped(double gib) {
    if (!std::isfinite(gib) || gib <= 0.0) return 0ull;
    constexpr double kMaxGib = 17179869183.0;   // < UINT64_MAX / 1073741824
    return gib >= kMaxGib ? (std::numeric_limits<uint64_t>::max)() : static_cast<uint64_t>(gib * 1073741824.0);
}

STRATA_ENV_RAW(stage_trim_raw, "STRATA_STAGE_TRIM")
inline bool stage_trim_off() {
    const char* s = stage_trim_raw();
    return s != nullptr && std::strcmp(s, "0") == 0;
}
inline bool stage_trim_on() {
    const char* s = stage_trim_raw();
    return s != nullptr && s[0] != '\0' && std::strcmp(s, "0") != 0;
}

STRATA_ENV_EQ1(arena_mmap_on, "STRATA_ARENA_MMAP")

inline int primary_device() {
    const int n = detail::parse_int_strtol("STRATA_PRIMARY_DEVICE", 0);
    return n > 0 ? n : 0;
}

STRATA_ENV_RAW(resident_pin_raw, "STRATA_RESIDENT_PIN")
STRATA_ENV_RAW(io_stats_raw, "STRATA_IO_STATS")
inline bool io_stats_on() {
    return detail::parse_int_strtol("STRATA_IO_STATS", 0) != 0;
}

STRATA_ENV_SET(park_trace_on, "STRATA_PARK_TRACE")
STRATA_ENV_RAW(kfd_quiet_raw, "STRATA_KFD_QUIET")
STRATA_ENV_RAW(gfx1151_defaults_raw, "STRATA_GFX1151_DEFAULTS")
STRATA_ENV_RAW(prefill_borrow_raw, "STRATA_PREFILL_BORROW")
STRATA_ENV_RAW(split_cover_b_raw, "STRATA_SPLIT_COVER_B")
STRATA_ENV_RAW(prefill_lend_pct_raw, "STRATA_PREFILL_LEND_PCT")
STRATA_ENV_RAW(prefill_equal_raw, "STRATA_PREFILL_EQUAL")
STRATA_ENV_RAW(pipe_adapt_every_raw, "STRATA_PIPE_ADAPT_EVERY")
STRATA_ENV_RAW(adapt_mid_raw, "STRATA_ADAPT_MID")
STRATA_ENV_RAW(logpos_raw, "STRATA_LOGPOS")
inline bool logpos_on() { return logpos_raw() != nullptr; }

STRATA_ENV_SET(adapt_checkres_on, "STRATA_ADAPT_CHECKRES")
STRATA_ENV_EQ1(spec_cost_on, "STRATA_SPEC_COST")
STRATA_ENV_RAW(adapt_fetch_min_raw, "STRATA_ADAPT_FETCH_MIN")
STRATA_ENV_RAW(adapt_fetch_margin_raw, "STRATA_ADAPT_FETCH_MARGIN")
STRATA_ENV_SET(adapt_fetch_verify_on, "STRATA_ADAPT_FETCH_VERIFY")
STRATA_ENV_SET(cold_overlap_on, "STRATA_COLD_OVERLAP")
STRATA_ENV_SET(head_host_off, "STRATA_HEAD_HOST_OFF")

// ---- Wave 1 + Wave 2 gfx1101 Decode-200 architectural toggles ----
// All toggles are evaluated lock-free via std::atomic<int> overrides + std::strtol
// (NEVER `static const ... std::getenv` or `atoi(getenv(...))`), preserving clean
// runtime A/B toggling across repeated runs in the same process.

inline std::atomic<bool>& detected_gfx1101_atomic() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

inline void set_detected_gfx1101(bool is_gfx1101) noexcept {
    detected_gfx1101_atomic().store(is_gfx1101, std::memory_order_relaxed);
}

inline bool detected_gfx1101() noexcept {
    return detected_gfx1101_atomic().load(std::memory_order_relaxed);
}

/// Master gfx11 defaults gate (`STRATA_GFX11_DEFAULTS`, default ON unless explicitly 0).
inline bool gfx11_defaults_on() noexcept {
    const int tri = detail::parse_tristate_strtol("STRATA_GFX11_DEFAULTS");
    return tri != 0;
}

#define STRATA_DEFINE_ATOMIC_LANE_TOGGLE(fn, env_var)                                              \
    inline std::atomic<int>& fn##_override_atomic() noexcept {                                     \
        static std::atomic<int> ov{-1};                                                            \
        return ov;                                                                                 \
    }                                                                                              \
    inline void set_##fn##_override(int mode) noexcept {                                           \
        fn##_override_atomic().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0),                          \
                                     std::memory_order_relaxed);                                   \
    }                                                                                              \
    inline bool fn##_on(bool default_on = true) noexcept {                                         \
        const int ov = fn##_override_atomic().load(std::memory_order_relaxed);                     \
        if (ov >= 0) return ov != 0;                                                               \
        const int tri = detail::parse_tristate_strtol(env_var);                                    \
        if (tri >= 0) return tri != 0;                                                             \
        if (!gfx11_defaults_on()) return false;                                                    \
        return default_on;                                                                         \
    }

// Wave 1 Lanes 1-9 runtime toggles
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_hc_superfuse, "STRATA_GFX11_HC_SUPERFUSE")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_mmvq_superfuse, "STRATA_GFX11_MMVQ_SUPERFUSE")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(spec_adaptive_cost, "STRATA_SPEC_ADAPTIVE_COST")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_device_commit_dag, "STRATA_GFX11_DEVICE_COMMIT_DAG")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_qsa_fused_pipe, "STRATA_GFX11_QSA_FUSED_PIPE")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_gdn_zero_copy, "STRATA_GFX11_GDN_ZERO_COPY")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_moe_dedup_wave, "STRATA_GFX11_MOE_DEDUP_WAVE")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_fused_router_gemv, "STRATA_GFX11_FUSED_ROUTER_GEMV")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_lmhead_split_topk, "STRATA_GFX11_LMHEAD_SPLIT_TOPK")

// Wave 2 companion architectural toggles
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(mtp_adaptive_spec, "STRATA_MTP_ADAPTIVE_SPEC")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(mtp_reuse_intermediates, "STRATA_MTP_REUSE_INTERMEDIATES")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(elastic_vram_rebalance, "STRATA_ELASTIC_VRAM_REBALANCE")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_launch_collapse, "STRATA_GFX11_LAUNCH_COLLAPSE")
STRATA_DEFINE_ATOMIC_LANE_TOGGLE(gfx11_mall_residency, "STRATA_GFX11_MALL_RESIDENCY")

inline void reset_decode200_overrides() noexcept {
    set_gfx11_hc_superfuse_override(-1);
    set_gfx11_mmvq_superfuse_override(-1);
    set_spec_adaptive_cost_override(-1);
    set_gfx11_device_commit_dag_override(-1);
    set_gfx11_qsa_fused_pipe_override(-1);
    set_gfx11_gdn_zero_copy_override(-1);
    set_gfx11_moe_dedup_wave_override(-1);
    set_gfx11_fused_router_gemv_override(-1);
    set_gfx11_lmhead_split_topk_override(-1);
    set_mtp_adaptive_spec_override(-1);
    set_mtp_reuse_intermediates_override(-1);
    set_elastic_vram_rebalance_override(-1);
    set_gfx11_launch_collapse_override(-1);
    set_gfx11_mall_residency_override(-1);
}

struct Decode200Snapshot {
    static constexpr int kWave1TotalLanes = 9;
    static constexpr int kWave2TotalLanes = 5;

    bool is_gfx1101 = false;
    bool gfx11_defaults = true;

    // Wave 1 Lanes 1-9
    bool hc_superfuse = false;
    bool mmvq_superfuse = false;
    bool spec_adaptive_cost = false;
    bool device_commit_dag = false;
    bool qsa_fused_pipe = false;
    bool gdn_zero_copy = false;
    bool moe_dedup_wave = false;
    bool fused_router_gemv = false;
    bool lmhead_split_topk = false;

    // Wave 2 companions
    bool mtp_adaptive_spec = false;
    bool mtp_reuse_intermediates = false;
    bool elastic_vram_rebalance = false;
    bool launch_collapse = false;
    bool mall_residency = false;

    int active_wave1_lanes = 0;
    int active_wave2_lanes = 0;
    uint32_t lane_mask = 0u;
};

inline Decode200Snapshot snapshot_decode200(const char* arch_name = nullptr) noexcept {
    Decode200Snapshot s{};
    const bool is_1101 = (arch_name != nullptr) ? detail::is_gfx1101_arch_name(arch_name) : detected_gfx1101();
    s.is_gfx1101 = is_1101;
    s.gfx11_defaults = gfx11_defaults_on();

    // gfx1101-specific lanes default ON on gfx1101 (unless overridden or STRATA_GFX11_DEFAULTS=0);
    // architecture-agnostic spec_adaptive_cost defaults ON whenever STRATA_SPEC_ADAPTIVE_COST != 0.
    s.hc_superfuse = gfx11_hc_superfuse_on(is_1101);
    s.mmvq_superfuse = gfx11_mmvq_superfuse_on(is_1101);
    s.spec_adaptive_cost = spec_adaptive_cost_on(true);
    s.device_commit_dag = gfx11_device_commit_dag_on(is_1101);
    s.qsa_fused_pipe = gfx11_qsa_fused_pipe_on(is_1101);
    s.gdn_zero_copy = gfx11_gdn_zero_copy_on(is_1101);
    s.moe_dedup_wave = gfx11_moe_dedup_wave_on(is_1101);
    s.fused_router_gemv = gfx11_fused_router_gemv_on(is_1101);
    s.lmhead_split_topk = gfx11_lmhead_split_topk_on(is_1101);

    s.mtp_adaptive_spec = mtp_adaptive_spec_on(is_1101);
    s.mtp_reuse_intermediates = mtp_reuse_intermediates_on(is_1101);
    s.elastic_vram_rebalance = elastic_vram_rebalance_on(is_1101);
    s.launch_collapse = gfx11_launch_collapse_on(is_1101);
    s.mall_residency = gfx11_mall_residency_on(is_1101);

    const bool w1[9] = {
        s.hc_superfuse,
        s.mmvq_superfuse,
        s.spec_adaptive_cost,
        s.device_commit_dag,
        s.qsa_fused_pipe,
        s.gdn_zero_copy,
        s.moe_dedup_wave,
        s.fused_router_gemv,
        s.lmhead_split_topk,
    };
    const bool w2[5] = {
        s.mtp_adaptive_spec,
        s.mtp_reuse_intermediates,
        s.elastic_vram_rebalance,
        s.launch_collapse,
        s.mall_residency,
    };
    for (int i = 0; i < 9; ++i) {
        if (w1[i]) {
            ++s.active_wave1_lanes;
            s.lane_mask |= (1u << static_cast<unsigned>(i));
        }
    }
    for (int i = 0; i < 5; ++i) {
        if (w2[i]) {
            ++s.active_wave2_lanes;
            s.lane_mask |= (1u << static_cast<unsigned>(9 + i));
        }
    }
    return s;
}

inline std::string format_decode200_startup_line(const char* arch_name, const Decode200Snapshot& s) {
    char buf[384];
    const char* arch = (arch_name != nullptr && arch_name[0] != '\0') ? arch_name : "unknown";
    std::snprintf(
        buf, sizeof buf,
        "strata decode200: arch=%s w1=%d/%d w2=%d/%d mask=0x%04x "
        "[hc=%d mmvq=%d spec_adapt=%d dag=%d qsa=%d gdn=%d moe=%d router=%d lmhead=%d] "
        "w2=[mtp_adapt=%d mtp_reuse=%d vram_rebal=%d launch_col=%d mall=%d]",
        arch, s.active_wave1_lanes, Decode200Snapshot::kWave1TotalLanes,
        s.active_wave2_lanes, Decode200Snapshot::kWave2TotalLanes, s.lane_mask,
        s.hc_superfuse ? 1 : 0, s.mmvq_superfuse ? 1 : 0, s.spec_adaptive_cost ? 1 : 0,
        s.device_commit_dag ? 1 : 0, s.qsa_fused_pipe ? 1 : 0, s.gdn_zero_copy ? 1 : 0,
        s.moe_dedup_wave ? 1 : 0, s.fused_router_gemv ? 1 : 0, s.lmhead_split_topk ? 1 : 0,
        s.mtp_adaptive_spec ? 1 : 0, s.mtp_reuse_intermediates ? 1 : 0,
        s.elastic_vram_rebalance ? 1 : 0, s.launch_collapse ? 1 : 0, s.mall_residency ? 1 : 0);
    return std::string(buf);
}

inline std::string format_decode200_summary_line(const Decode200Snapshot& s,
                                                 int64_t rounds,
                                                 int64_t decoded_tokens,
                                                 double total_ms,
                                                 double accepted_tok_per_round,
                                                 int spec_k,
                                                 int64_t spec_switches) {
    const double ms_per_round = rounds > 0 ? total_ms / static_cast<double>(rounds) : 0.0;
    const double tok_s = total_ms > 0.0 ? (1000.0 * static_cast<double>(decoded_tokens) / total_ms) : 0.0;
    char buf[320];
    std::snprintf(
        buf, sizeof buf,
        "w1=%d/%d w2=%d/%d mask=0x%04x accepted_tok/round=%.3f rounds=%lld ms/round=%.2f "
        "tok/s=%.2f spec_adapt=%s(k=%d,sw=%lld)",
        s.active_wave1_lanes, Decode200Snapshot::kWave1TotalLanes,
        s.active_wave2_lanes, Decode200Snapshot::kWave2TotalLanes,
        s.lane_mask, accepted_tok_per_round, static_cast<long long>(rounds),
        ms_per_round, tok_s, s.spec_adaptive_cost ? "on" : "off",
        spec_k, static_cast<long long>(spec_switches));
    return std::string(buf);
}

#undef STRATA_DEFINE_ATOMIC_LANE_TOGGLE
#undef STRATA_ENV_RAW
#undef STRATA_ENV_SET
#undef STRATA_ENV_EQ1

}  // namespace strata::program::env_cfg
