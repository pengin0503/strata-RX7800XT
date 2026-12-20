// engine/src/prefill/prefill_env_config.hpp - Centralized environment-flag accessors for prefill.cpp.
//
// Preserves 100% of existing default-ON / default-OFF invariants and parsing semantics across all
// repeated std::getenv flags in engine/src/prefill/prefill.cpp.
// IMPORTANT: Never `static const`-cache std::getenv() results here — unit tests and runtime toggles
// mutate environment variables dynamically between calls.
#ifndef STRATA_PREFILL_ENV_CONFIG_HPP
#define STRATA_PREFILL_ENV_CONFIG_HPP

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#include "strata/core/kv_host_dma.hpp"

namespace strata::prefill::env_cfg {

inline const char* raw(const char* name) {
    return std::getenv(name);
}

inline bool is_set(const char* name) {
    return std::getenv(name) != nullptr;
}

inline bool eq_ci(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        char ca = *a++;
        char cb = *b++;
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline bool is_false_token(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "0") == 0 || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no");
}

inline bool is_true_token(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

inline long parse_nonzero_or(const char* v, long fallback) {
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v) ? parsed : fallback;
}

inline bool flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    if (is_false_token(v)) return false;
    if (is_true_token(v)) return true;
    return parse_nonzero_or(v, 0) != 0;
}

inline bool value_default_off(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    if (is_false_token(v)) return false;
    if (is_true_token(v)) return true;
    return parse_nonzero_or(v, 0) != 0;
}

inline bool flag_default_off(const char* name) {
    return value_default_off(raw(name));
}

inline bool flag_default_on_atoi(const char* name) {
    return flag_default_on(name);
}

inline bool flag_default_off_atoi(const char* name) {
    return flag_default_off(name);
}

// ---- Repeated prefill & MoE flags ----

// STRATA_HC_Q8 (hard-lock invariant: must remain 0/unset; returns true only to detect forbidden =1 requests)
inline bool hc_q8_enabled() {
    return flag_default_off("STRATA_HC_Q8");
}

// STRATA_KV_FP8 (hard-lock invariant: must remain 0/unset; returns true only to detect forbidden =1 requests)
inline bool kv_fp8_enabled() {
    return flag_default_off("STRATA_KV_FP8");
}

// Hard-lock check: true if either forbidden flag (STRATA_HC_Q8=1 or STRATA_KV_FP8=1) is requested.
inline bool hard_locks_violated() {
    return hc_q8_enabled() || kv_fp8_enabled();
}

// STRATA_PREFILL_GROUP_GATHER (default ON; =0/false disables grouped gather)
inline bool prefill_group_gather() {
    return flag_default_on("STRATA_PREFILL_GROUP_GATHER");
}

// STRATA_PREFILL_MMQ (default ON when built; =0/false disables MMQ / fused-only plans)
inline const char* prefill_mmq_raw() {
    return raw("STRATA_PREFILL_MMQ");
}

inline bool prefill_mmq_disabled() {
    const char* e = prefill_mmq_raw();
    if (e == nullptr || e[0] == '\0') return false;
    if (is_false_token(e)) return true;
    if (is_true_token(e)) return false;
    return parse_nonzero_or(e, 0) == 0;
}

// STRATA_KV_HOST_DMA (HIP: default OFF, =1/true enables; CUDA: default ON via core::kv_host_dma_on)
inline bool kv_host_dma() {
#if defined(STRATA_USE_HIP)
    return flag_default_off("STRATA_KV_HOST_DMA");
#else
    return core::kv_host_dma_on(raw("STRATA_KV_HOST_DMA"), true);
#endif
}

// STRATA_PREFILL_WARM (warm_gemm_libraries: default ON unless =0/false; PrefillWarmer: opt-in =1/true)
inline const char* prefill_warm_raw() {
    return raw("STRATA_PREFILL_WARM");
}

inline bool prefill_warm_disabled() {
    const char* e = prefill_warm_raw();
    return e != nullptr && is_false_token(e);
}

inline bool prefill_warm_requested() {
    return flag_default_off("STRATA_PREFILL_WARM");
}

// STRATA_KV_PREFETCH (default OFF; =1/true enables async KV prefix prefetch stream)
inline bool kv_prefetch() {
    return flag_default_off("STRATA_KV_PREFETCH");
}

// ---- T4-4 PLE async upload & preissue flags (all dynamically read) ----

// STRATA_PLE_COMPACT (default OFF: zero fallback to IQ4_NL compact unless explicitly requested)
inline bool ple_compact_on() {
    return flag_default_off("STRATA_PLE_COMPACT");
}

// STRATA_PLE_COPY_STREAM (default OFF, with PLE_COMPACT)
inline bool ple_copy_stream_on() {
    return flag_default_off("STRATA_PLE_COPY_STREAM");
}

// STRATA_PLE_COPY_STREAM_GENERIC (HIP: default ON for pinned double-buffered async PLE Q8_0 upload;
// =0/false disables cleanly; non-HIP: opt-in default OFF)
inline bool ple_copy_stream_generic_on() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    return flag_default_on("STRATA_PLE_COPY_STREAM_GENERIC");
#else
    return flag_default_off("STRATA_PLE_COPY_STREAM_GENERIC");
#endif
}

// STRATA_PLE_PREISSUE (HIP: default ON to overlap chunk 0 PLE gather with setup; =0/false disables)
inline bool ple_preissue_on() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    return flag_default_on("STRATA_PLE_PREISSUE");
#else
    return flag_default_off("STRATA_PLE_PREISSUE");
#endif
}

// STRATA_PLE_WARM_CHUNK=N (opt-in micro-chunk token count for chunk 0; 0/false/unset = off)
inline int64_t ple_warm_chunk() {
    const char* v = raw("STRATA_PLE_WARM_CHUNK");
    if (v == nullptr || v[0] == '\0' || is_false_token(v)) return 0;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || errno == ERANGE || parsed <= 0) return 0;
    return static_cast<int64_t>(parsed);
}

// ---- Streamed MoE issuer & fused-batch release flags (all dynamically read) ----

// STRATA_PREFILL_ISSUER (default ON; =0/false runs inline copy issuing)
inline bool prefill_issuer_on() {
    return flag_default_on("STRATA_PREFILL_ISSUER");
}

// STRATA_PF_FUSED_BATCH_REL (HIP: default ON — one release event per fused batch instead of per slot;
// =0/false reverts to per-slot event records; non-HIP: opt-in default OFF)
inline bool pf_fused_batch_rel() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    return flag_default_on("STRATA_PF_FUSED_BATCH_REL");
#else
    return flag_default_off("STRATA_PF_FUSED_BATCH_REL");
#endif
}

// STRATA_PREFILL_COPY_WAIT_DEDUPE (HIP without routed-stream: default ON to match batched release events;
// =0/false disables cleanly; kept OFF when routed_stream is explicitly requested so routed_stream remains eligible)
inline bool prefill_copy_wait_dedupe(bool routed_stream_requested) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (routed_stream_requested) return flag_default_off("STRATA_PREFILL_COPY_WAIT_DEDUPE");
    return flag_default_on("STRATA_PREFILL_COPY_WAIT_DEDUPE");
#else
    (void) routed_stream_requested;
    return flag_default_off("STRATA_PREFILL_COPY_WAIT_DEDUPE");
#endif
}

// STRATA_PF_BATCH=N (optional experts-per-launch override; 0 = default kMaxBatch)
inline int pf_batch_override() {
    const char* v = raw("STRATA_PF_BATCH");
    if (v == nullptr || v[0] == '\0' || is_false_token(v)) return 0;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE || parsed <= 0 || parsed > INT_MAX) return 0;
    return static_cast<int>(parsed);
}

inline bool pf_step_sync() {
    return flag_default_off("STRATA_PF_STEP_SYNC");
}

inline bool stop_layers() {
    return flag_default_on("STRATA_STOP_LAYERS");
}

inline bool kva_gdn_norm() {
    return flag_default_off("STRATA_KVA_GDN_NORM");
}

inline bool i8_defer() {
    return flag_default_off("STRATA_I8_DEFER");
}

// STRATA_STAGER_RING (optional ring depth override for unpinned blob stager)
inline const char* stager_ring_raw() {
    return raw("STRATA_STAGER_RING");
}

// STRATA_PREFILL_CPU_SHARE_NT / STRATA_PREFILL_CPU_SHARE_MAX
inline const char* cpu_share_nt_raw() {
    return raw("STRATA_PREFILL_CPU_SHARE_NT");
}

inline const char* cpu_share_max_raw() {
    return raw("STRATA_PREFILL_CPU_SHARE_MAX");
}

// ---- Repeated QSA / indexer / attention A/B flags (all default OFF; =0/false stay OFF) ----

inline bool indexer_per_token() {
    return flag_default_off("STRATA_INDEXER_PER_TOKEN");
}

inline bool select_old() {
    return flag_default_off("STRATA_SELECT_OLD");
}

inline bool prompt_attn_old() {
    return flag_default_off("STRATA_PROMPT_ATTN_OLD");
}

inline const char* select_two_pass_raw() {
    return raw("STRATA_SELECT_TWO_PASS");
}

// ---- Repeated diagnostic / timing / debug dump flags (all default OFF; =0/false stay OFF) ----

inline bool prefill_timing() {
    return flag_default_off("STRATA_PREFILL_TIMING");
}

inline bool trace() {
    return flag_default_off("STRATA_TRACE");
}

inline bool f16_range() {
    return flag_default_off("STRATA_F16_RANGE");
}

inline bool dbg_nan() {
    return flag_default_off("STRATA_DBG_NAN");
}

inline bool state_hash_gdn() {
    return flag_default_off("STRATA_STATE_HASH_GDN");
}

// The layer-major walk shares lots of kernels, but not these probe
// consumers. An explicit probe must reach the walk that reads it, rather
// than appearing to pass without measuring anything. Match each consumer's
// original parser; unrelated controls and LM's own receipts stay eligible.
template<class Read = decltype(&raw)>
const char* lm_chunk_probe(Read read = raw) {
    for (const char* flag : {"STRATA_SEL_OVERLAP", "STRATA_IDX_FP16_CHECK", "STRATA_DBG_CPU_GATE",
                             "STRATA_DUMP_MOE_INPUT"})
        if (read(flag)) return flag;
    if (const char* v = read("STRATA_QSA_DUMP"); v && *v) return "STRATA_QSA_DUMP";
    if (const char* v = read("STRATA_DBG_FORCE_SLOW_LAYER"); v && *v == '1')
        return "STRATA_DBG_FORCE_SLOW_LAYER";
    for (const char* flag : {"STRATA_F16_RANGE", "STRATA_DBG_NAN", "STRATA_STATE_HASH_GDN", "STRATA_PF_STEP_SYNC"})
        if (value_default_off(read(flag))) return flag;
    for (const char* flag : {"STRATA_HC_UPMIX_CHECK", "STRATA_CVEC_FUSE_CHECK"})
        if (const char* v = read(flag); v && parse_nonzero_or(v, 0) > 0) return flag;
    return nullptr;
}

inline const char* dbg_feat_path() {
    return raw("STRATA_DBG_FEAT");
}

inline const char* dbg_route_override_path() {
    return raw("STRATA_DBG_ROUTE_OVERRIDE");
}

inline const char* prefill_dump_r_path() {
    return raw("STRATA_PREFILL_DUMP_R");
}

inline const char* prefill_dump_r_all_path() {
    return raw("STRATA_PREFILL_DUMP_R_ALL");
}

inline const char* dump_moe_layer_raw() {
    return raw("STRATA_DUMP_MOE_LAYER");
}

inline bool dump_moe_layer_all() {
    const char* e = dump_moe_layer_raw();
    return e != nullptr && std::strcmp(e, "all") == 0;
}

inline int dump_moe_layer_index() {
    const char* e = dump_moe_layer_raw();
    if (e == nullptr || e[0] == '\0') return 0;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(e, &end, 10);
    if (end == e || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX) return 0;
    return static_cast<int>(parsed);
}

inline long long qsa_dump_last() {
    const char* e = raw("STRATA_QSA_DUMP_LAST");
    if (e == nullptr || e[0] == '\0') return 4096LL;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(e, &end, 10);
    if (end == e || errno == ERANGE) return 4096LL;
    return parsed;
}

inline int qsa_dump_layer() {
    const char* e = raw("STRATA_QSA_DUMP_LAYER");
    if (e == nullptr || e[0] == '\0') return -1;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(e, &end, 10);
    if (end == e || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX) return -1;
    return static_cast<int>(parsed);
}

// ---- Per-run thread-local env snapshot for hot GEMM / prefill dispatch ----
// Eliminates thousands of repeated std::getenv() linear scans per prefill chunk while
// preserving 100% dynamic A/B toggleability between runs and in standalone unit tests
// (zero static const std::getenv caches).
struct RunEnvSnapshot {
    bool wmma_v2 = false;
    bool wmma_on = false;
    bool wmma_bf16_on = true;
    bool pf_gemm_on = false;
    bool pf_pad_on = false;
    int64_t pf_switch_min_t = 0;
    bool dense_mmq_on = false;
    bool dbg_nan_set = false;
    bool dbg_nan = false;
    bool f16_range = false;
    bool cold_trace = false;
    bool shared_pfg_on = false;
    bool shared_pfg_is_zero = false;
    bool w16_cache_set = false;
    bool w16_cache_nonzero = false;
    bool qsa_verify_fused = false;
};

inline int parse_int_or_zero(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX) return 0;
    return static_cast<int>(parsed);
}

inline int64_t parse_i64_or_zero(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || errno == ERANGE) return 0;
    return static_cast<int64_t>(parsed);
}

inline bool env_bool_default_off(const char* name) {
    const char* v = raw(name);
    if (v == nullptr || v[0] == '\0') return false;
    if (is_false_token(v)) return false;
    if (is_true_token(v)) return true;
    return parse_int_or_zero(v) != 0;
}

inline RunEnvSnapshot capture_run_env() {
    RunEnvSnapshot s;
    const char* wmma_v = raw("STRATA_WMMA_GEMM");
    const bool explicit_off = (wmma_v != nullptr && wmma_v[0] == '0' && wmma_v[1] == '\0');
    const char* wmma_v2_env = raw("STRATA_WMMA_GEMM_V2");
    s.wmma_v2 = (wmma_v2_env != nullptr && parse_int_or_zero(wmma_v2_env) > 0);
    s.wmma_on = (wmma_v != nullptr && wmma_v[0] != '\0' && wmma_v[0] != '0') || s.wmma_v2;
    if (!s.wmma_on && !explicit_off) {
        const char* wmma_sw = raw("STRATA_RDNA3_WMMA_SWIZZLE");
        s.wmma_on = (wmma_sw != nullptr && parse_int_or_zero(wmma_sw) > 0);
    }
    const char* bf16_v = raw("STRATA_WMMA_BF16");
    s.wmma_bf16_on = (bf16_v == nullptr) || (bf16_v[0] != '\0' && bf16_v[0] != '0');

    const char* pf_v = raw("STRATA_PF_GEMM");
    const char* pad_v = raw("STRATA_PF_PAD");
    const char* min_v = raw("STRATA_PF_SWITCH_MIN_T");
    s.pf_gemm_on = (pf_v != nullptr && pf_v[0] == '1');
    s.pf_pad_on = (pad_v != nullptr && pad_v[0] == '1');
    s.pf_switch_min_t = parse_i64_or_zero(min_v);

    const char* e_mmq = raw("STRATA_DENSE_MMQ");
    s.dense_mmq_on = (e_mmq != nullptr && e_mmq[0] == '1');

    const char* nan_v = raw("STRATA_DBG_NAN");
    s.dbg_nan_set = (nan_v != nullptr);
    s.dbg_nan = value_default_off(nan_v);
    s.f16_range = f16_range();
    s.cold_trace = flag_default_off("STRATA_COLD_TRACE");

    const char* spfg_v = raw("STRATA_PF_SHARED_PFG");
    s.shared_pfg_on = value_default_off(spfg_v);
    s.shared_pfg_is_zero = (spfg_v != nullptr && std::strcmp(spfg_v, "0") == 0);

    const char* w16_v = raw("STRATA_PF_W16_CACHE_MIB");
    s.w16_cache_set = (w16_v != nullptr);
    s.w16_cache_nonzero = (w16_v != nullptr && std::strcmp(w16_v, "0") != 0);

    s.qsa_verify_fused = env_bool_default_off("STRATA_QSA_VERIFY_FUSED");
    return s;
}

inline const RunEnvSnapshot*& active_run_env_slot() {
    thread_local const RunEnvSnapshot* current = nullptr;
    return current;
}

inline const RunEnvSnapshot* active_run_env() {
    return active_run_env_slot();
}

// STRATA_QSA_VERIFY_FUSED (default OFF; =1/true enables opt-in fused QSA verify-band
// warp-row indexer score reuse for small verify chunks T_q <= 16, inspired by
// stew675/llama-cpp-rdna-boosts PR #510 / commit c848c26c).
inline bool qsa_verify_fused() {
    if (const RunEnvSnapshot* s = active_run_env()) return s->qsa_verify_fused;
    return env_bool_default_off("STRATA_QSA_VERIFY_FUSED");
}

class ScopedRunEnv {
public:
    ScopedRunEnv() : snapshot_(capture_run_env()), prev_(active_run_env_slot()) {
        active_run_env_slot() = &snapshot_;
    }
    ~ScopedRunEnv() {
        active_run_env_slot() = prev_;
    }
    ScopedRunEnv(const ScopedRunEnv&) = delete;
    ScopedRunEnv& operator=(const ScopedRunEnv&) = delete;

    const RunEnvSnapshot& snapshot() const { return snapshot_; }

private:
    RunEnvSnapshot snapshot_;
    const RunEnvSnapshot* prev_;
};

}  // namespace strata::prefill::env_cfg

#endif  // STRATA_PREFILL_ENV_CONFIG_HPP
