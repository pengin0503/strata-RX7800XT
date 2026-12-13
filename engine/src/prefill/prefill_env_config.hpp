// engine/src/prefill/prefill_env_config.hpp - Centralized environment-flag accessors for prefill.cpp.
//
// Preserves 100% of existing default-ON / default-OFF invariants and parsing semantics across all
// repeated std::getenv flags in engine/src/prefill/prefill.cpp.
// IMPORTANT: Never `static const`-cache std::getenv() results here — unit tests and runtime toggles
// mutate environment variables dynamically between calls.
#ifndef STRATA_PREFILL_ENV_CONFIG_HPP
#define STRATA_PREFILL_ENV_CONFIG_HPP

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "strata/core/kv_host_dma.hpp"

namespace strata::prefill::env_cfg {

inline const char* raw(const char* name) {
    return std::getenv(name);
}

inline bool is_set(const char* name) {
    return std::getenv(name) != nullptr;
}

inline bool flag_default_on_atoi(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}

inline bool flag_default_off_atoi(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}

// ---- Repeated prefill & MoE flags ----

// STRATA_HC_Q8 (default OFF: preserves STRATA_HC_Q8=0; atoi != 0 enables Q8 hyper-connection)
inline bool hc_q8_enabled() {
    return flag_default_off_atoi("STRATA_HC_Q8");
}

// STRATA_KV_FP8 (default OFF: preserves STRATA_KV_FP8=0; atoi != 0 enables FP8 KV cache)
inline bool kv_fp8_enabled() {
    return flag_default_off_atoi("STRATA_KV_FP8");
}

// STRATA_PREFILL_GROUP_GATHER (default ON; =0 disables grouped gather)
inline bool prefill_group_gather() {
    return flag_default_on_atoi("STRATA_PREFILL_GROUP_GATHER");
}

// STRATA_PREFILL_MMQ (default ON when built; =0 disables MMQ / fused-only plans)
inline const char* prefill_mmq_raw() {
    return raw("STRATA_PREFILL_MMQ");
}

inline bool prefill_mmq_disabled() {
    const char* e = prefill_mmq_raw();
    return e != nullptr && std::atoi(e) == 0;
}

// STRATA_KV_HOST_DMA (HIP: default OFF, =1 enables; CUDA: default ON via core::kv_host_dma_on)
inline bool kv_host_dma() {
#if defined(STRATA_USE_HIP)
    const char* e = raw("STRATA_KV_HOST_DMA");
    return e != nullptr && e[0] == '1';
#else
    return core::kv_host_dma_on(raw("STRATA_KV_HOST_DMA"), true);
#endif
}

// STRATA_PREFILL_WARM (warm_gemm_libraries: default ON unless =0; PrefillWarmer: opt-in atoi != 0)
inline const char* prefill_warm_raw() {
    return raw("STRATA_PREFILL_WARM");
}

inline bool prefill_warm_disabled() {
    const char* e = prefill_warm_raw();
    return e != nullptr && e[0] == '0';
}

inline bool prefill_warm_requested() {
    return flag_default_off_atoi("STRATA_PREFILL_WARM");
}

// STRATA_KV_PREFETCH (default OFF; atoi != 0 enables async KV prefix prefetch stream)
inline bool kv_prefetch() {
    return flag_default_off_atoi("STRATA_KV_PREFETCH");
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

// ---- Repeated QSA / indexer / attention A/B flags (all default OFF) ----

inline bool indexer_per_token() {
    return is_set("STRATA_INDEXER_PER_TOKEN");
}

inline bool select_old() {
    return is_set("STRATA_SELECT_OLD");
}

inline bool prompt_attn_old() {
    return is_set("STRATA_PROMPT_ATTN_OLD");
}

inline const char* select_two_pass_raw() {
    return raw("STRATA_SELECT_TWO_PASS");
}

// ---- Repeated diagnostic / timing / debug dump flags (all default OFF) ----

inline bool prefill_timing() {
    return is_set("STRATA_PREFILL_TIMING");
}

inline bool trace() {
    return is_set("STRATA_TRACE");
}

inline bool f16_range() {
    return is_set("STRATA_F16_RANGE");
}

inline bool dbg_nan() {
    return is_set("STRATA_DBG_NAN");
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
    return e != nullptr ? std::atoi(e) : 0;
}

inline long long qsa_dump_last() {
    const char* e = raw("STRATA_QSA_DUMP_LAST");
    return e != nullptr ? std::atoll(e) : 4096LL;
}

inline int qsa_dump_layer() {
    const char* e = raw("STRATA_QSA_DUMP_LAYER");
    return e != nullptr ? std::atoi(e) : -1;
}

}  // namespace strata::prefill::env_cfg

#endif  // STRATA_PREFILL_ENV_CONFIG_HPP
