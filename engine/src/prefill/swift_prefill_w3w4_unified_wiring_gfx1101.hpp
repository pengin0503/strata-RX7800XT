#pragma once
// Track 6 — Unified Prefill W3/W4 Wiring Header (RX 7800 XT / gfx1101)
//
// Wires the 3 opt-in prefill W3/W4 headers behind a single, collision-free
// runtime query & dispatch facade under `strata::prefill::w3w4_wiring`:
//   - Bit 0: `pfg_shared_hcdown_w3_gfx1101.hpp`   (STRATA_PF_PFG_W3, default 0)
//   - Bit 1: `swift_longctx_sdma_trim_w4_gfx1101.hpp` (STRATA_SWIFT_LONGCTX_W4, default 0)
//   - Bit 2: `swift_pf_gdn_kvq_w4_gfx1101.hpp`    (STRATA_PF_GDN_KVQ_W4, default 0)
//
// All 3 arms remain opt-in (default OFF / 0) for safe A/B testing.
// Constraints:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - SCR == 0 B

#include "pfg_shared_hcdown_w3_gfx1101.hpp"
#include "swift_longctx_sdma_trim_w4_gfx1101.hpp"
#include "swift_pf_gdn_kvq_w4_gfx1101.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::prefill::w3w4_wiring {

namespace pfg_w3     = strata::prefill::pfg_w3;
namespace longctx_w4 = strata::prefill::swift_longctx_w4;
namespace gdn_kvq_w4 = strata::prefill::gdn_kvq_w4;

// Compile-time invariants across all 3 wired headers.
static_assert(pfg_w3::kW3TileLdsBytes == 16384,
              "W3 PFG HC-down tile LDS must be exactly 16 KiB");
static_assert(pfg_w3::kW3TileLdsBytes <= pfg_w3::kW3MaxLdsBytes,
              "W3 PFG HC-down tile LDS must stay <= 28 KiB");
static_assert(longctx_w4::kMinFreeHeadroomMiB >= 1536,
              "W4 long-ctx trim must enforce >= 1536 MiB free headroom");
static_assert(longctx_w4::kSdmaRingSlots == 2,
              "W4 SDMA ring must be 2-slot double-buffered");
static_assert(gdn_kvq_w4::kGdnChunkTokens == 64,
              "W4 GDN prefix scan must cover 64-token chunks");
static_assert(gdn_kvq_w4::kExtraLdsBytesGdnPrefix == 0,
              "W4 GDN prefix scan must use 0 B extra LDS");
static_assert(gdn_kvq_w4::kScratchBytes == 0,
              "W4 GDN+KVQ must keep SCR == 0 B");
static_assert(sizeof(gdn_kvq_w4::Q8_0Block) == 34,
              "W4 Q8_0Block must be exactly 34 bytes");

enum W3W4ArmBit : uint32_t {
    kPfgSharedHcdownW3      = 0u,
    kSwiftLongctxSdmaTrimW4 = 1u,
    kSwiftPfGdnKvqW4        = 2u,
};

inline constexpr uint32_t kW3W4ArmCount = 3u;
inline constexpr uint32_t kW3W4AllMask  = (1u << kW3W4ArmCount) - 1u;

struct W3W4ArmDesc {
    uint32_t bit;
    const char* name;
    const char* env_var;
    bool (*is_enabled)() noexcept;
    bool (*is_enabled_uncached)() noexcept;
};

inline bool pfg_w3_enabled_uncached() noexcept {
    return pfg_w3::pfg_w3_enabled();
}

inline bool longctx_w4_enabled_uncached() noexcept {
    return longctx_w4::parse_swift_longctx_w4_env(std::getenv("STRATA_SWIFT_LONGCTX_W4"));
}

inline bool gdn_kvq_w4_enabled_uncached() noexcept {
    return gdn_kvq_w4::parse_gdn_kvq_w4_env(std::getenv("STRATA_PF_GDN_KVQ_W4"));
}

inline const W3W4ArmDesc* w3w4_arm_table() noexcept {
    static constexpr W3W4ArmDesc kTable[kW3W4ArmCount] = {
        {kPfgSharedHcdownW3,      "pfg_shared_hcdown_w3",      "STRATA_PF_PFG_W3",
         &pfg_w3::pfg_w3_enabled, &pfg_w3_enabled_uncached},
        {kSwiftLongctxSdmaTrimW4, "swift_longctx_sdma_trim_w4", "STRATA_SWIFT_LONGCTX_W4",
         &longctx_w4::swift_longctx_w4_env_enabled, &longctx_w4_enabled_uncached},
        {kSwiftPfGdnKvqW4,        "swift_pf_gdn_kvq_w4",       "STRATA_PF_GDN_KVQ_W4",
         &gdn_kvq_w4::gdn_kvq_w4_env_enabled, &gdn_kvq_w4_enabled_uncached},
    };
    return kTable;
}

inline uint32_t w3w4_active_mask() noexcept {
    const W3W4ArmDesc* table = w3w4_arm_table();
    uint32_t mask = 0u;
    for (uint32_t i = 0; i < kW3W4ArmCount; ++i) {
        if (table[i].is_enabled()) {
            mask |= (1u << table[i].bit);
        }
    }
    return mask;
}

inline uint32_t w3w4_active_mask_uncached() noexcept {
    const W3W4ArmDesc* table = w3w4_arm_table();
    uint32_t mask = 0u;
    for (uint32_t i = 0; i < kW3W4ArmCount; ++i) {
        if (table[i].is_enabled_uncached()) {
            mask |= (1u << table[i].bit);
        }
    }
    return mask;
}

inline uint32_t w3w4_active_count(uint32_t mask) noexcept {
    uint32_t count = 0u;
    while (mask != 0u) {
        count += (mask & 1u);
        mask >>= 1u;
    }
    return count;
}

inline std::string w3w4_summary() {
    const W3W4ArmDesc* table = w3w4_arm_table();
    const uint32_t mask = w3w4_active_mask();
    char hdr[64];
    std::snprintf(hdr, sizeof(hdr), "prefill_w3w4: active=%u/%u mask=0x%X [",
                  w3w4_active_count(mask), kW3W4ArmCount, mask);
    std::string out(hdr);
    for (uint32_t i = 0; i < kW3W4ArmCount; ++i) {
        if (i > 0u) out += ", ";
        out += table[i].name;
        out += ((mask & (1u << table[i].bit)) != 0u) ? "=1" : "=0";
    }
    out += "]";
    return out;
}

// ---------------------------------------------------------------------------
// Opt-in dispatch helpers (return false when gated OFF or args are null).
// ---------------------------------------------------------------------------
inline bool dispatch_shared_epilogue_sigmoid_w3(
    const float* shared_out,
    const float* sg,
    float* acc_out,
    int M, int N, int lds_in, int lds_out,
    bool enabled = pfg_w3::pfg_w3_enabled()) noexcept {
    if (!enabled || !shared_out || !sg || !acc_out || M <= 0 || N <= 0) {
        return false;
    }
    pfg_w3::pfg_shared_epilogue_sigmoid_tile_w3(shared_out, sg, acc_out, M, N, lds_in, lds_out);
    return true;
}

inline bool dispatch_hcdown_silu_w3_ref(
    const uint16_t* X, int ldx,
    const uint16_t* Wd, const uint16_t* Wi,
    int nd, int ni,
    uint16_t* lo_bf16, float* inj,
    int M, int K, float inv_hc,
    bool enabled = pfg_w3::pfg_w3_enabled()) noexcept {
    if (!enabled || !X || !Wd || !Wi || !lo_bf16 || !inj || M <= 0 || K <= 0 || nd < 0 || ni < 0) {
        return false;
    }
    pfg_w3::pfg_hcdown_silu_w3_tile_ref(X, ldx, Wd, Wi, nd, ni, lo_bf16, inj, M, K, inv_hc);
    return true;
}

inline longctx_w4::TrimRingDecision dispatch_evaluate_kvg_trim_budget(
    const longctx_w4::TrimRingConfig& cfg) noexcept {
    return longctx_w4::evaluate_kvg_trim_budget(cfg);
}

inline longctx_w4::CoalesceResult dispatch_coalesce_sdma_page_spans(
    const std::vector<uint32_t>& page_ids,
    uint32_t max_span_pages = longctx_w4::kDefaultMaxSpanPages,
    uint32_t max_stride_pages = 1u) {
    return longctx_w4::coalesce_sdma_page_spans(page_ids, max_span_pages, max_stride_pages);
}

inline bool dispatch_gdn_chunk_prefix_w4(
    const float* g_chunk,
    float* out_g_cumsum,
    int chunk_len,
    int* out_clamped_count = nullptr,
    bool enabled = gdn_kvq_w4::gdn_kvq_w4_env_enabled()) noexcept {
    if (!enabled || !g_chunk || !out_g_cumsum || chunk_len <= 0) {
        return false;
    }
    gdn_kvq_w4::gdn_chunk_prefix_w4(g_chunk, out_g_cumsum, chunk_len, out_clamped_count);
    return true;
}

inline bool dispatch_fused_qknorm_rope_kvq8_w4(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* q_weight,
    const float* k_weight,
    gdn_kvq_w4::Float4* q_out_vec4,
    gdn_kvq_w4::Q8_0Block* k_q8_out,
    gdn_kvq_w4::Q8_0Block* v_q8_out,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos_offset,
    float eps,
    float rope_theta,
    int* out_clamped_count = nullptr,
    std::size_t* out_vec4_stores = nullptr,
    bool enabled = gdn_kvq_w4::gdn_kvq_w4_env_enabled()) noexcept {
    if (!enabled) {
        return false;
    }
    return gdn_kvq_w4::fused_qknorm_rope_kvq8_w4(
        q_in, k_in, v_in, q_weight, k_weight,
        q_out_vec4, k_q8_out, v_q8_out,
        n_tokens, n_q_heads, n_kv_heads, head_dim,
        pos_offset, eps, rope_theta, out_clamped_count, out_vec4_stores);
}

}  // namespace strata::prefill::w3w4_wiring
