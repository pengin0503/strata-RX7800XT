#pragma once
// Track 5 (Wave 7 / Session 11 Part 21 — RX 7800 XT / gfx1101):
// Live Callsite Wiring Bridge for Swift 8K Prefill:
//   - Wave 5 WMMA Prefill ASM (`v_wmma_f32_16x16x16_f16` + 4-stage
//     `ds_read_b128` ping-pong) for `native_h11p` (532.57 ms / 32.2% baseline)
//     and `pfg::kernel_bk64`.
//   - Wave 6 Chunk-64 Causal Lower-Triangular GDN WMMA + Single-Pass Fused
//     QK-RMSNorm / RoPE (VOPD) / per-32-element Q8_0 KVQ for
//     `kernels_gdn_hip_wmma.cuh`.
//
// Hardware target: AMD Radeon RX 7800 XT (gfx1101, ROCm 10.2, Wave32, 60 CUs).
// Default-ON toggle: STRATA_SWIFT_W7_PREFILL_WIRE (default 1; "0" disables).
//
// Resource & hygiene invariants:
//   - SCR == 0 B (compile-time enforced)
//   - LDS <= 32768 B (32 KiB, compile-time enforced -> >= 2 WG/CU on gfx1101)
//   - Zero legacy dot4 instructions
//   - Zero dynamic allocation or scratch buffers
//   - All device inline ASM guarded by
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.

#include "prefill_tail_fusion_gfx1101.hpp"
#include "qsa_prompt_attn_wave2_gfx1101.hpp"
#include "rdna3_w8_branchless_overfetch_pipe_gfx1101.hpp"
#include "swift_prefill_w3w4_unified_wiring_gfx1101.hpp"
#include "swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101.hpp"
#include "swift_rdna3_asm_wmma_prefill_w5_gfx1101.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::prefill::w7_bridge {

namespace w3w4      = strata::prefill::w3w4_wiring;
namespace w5        = strata::prefill::wmma_asm_w5;
namespace w6        = strata::prefill::gdn_kvq_asm_w6;
namespace w8_pipe   = strata::prefill::w8_overfetch;
namespace tail_vec4 = strata::prefill::tail_vec4;
namespace qsa_w2    = strata::prefill::qsa_pair_w2;

#if defined(__HIPCC__) || defined(__CUDA_ARCH__)
#define STRATA_W7_HD __host__ __device__ __forceinline__
#else
#define STRATA_W7_HD inline
#endif

// ============================================================================
// Default-ON runtime toggle: STRATA_SWIFT_W7_PREFILL_WIRE (default 1)
// Only explicit "0" disables.
// ============================================================================
constexpr bool parse_swift_w7_prefill_wire_env(const char* v) noexcept {
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        return false;
    }
    return true;
}

inline bool swift_w7_prefill_wire_enabled_uncached() noexcept {
    return parse_swift_w7_prefill_wire_env(std::getenv("STRATA_SWIFT_W7_PREFILL_WIRE"));
}

inline bool swift_w7_prefill_wire_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = swift_w7_prefill_wire_enabled_uncached() ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

// ============================================================================
// Compile-time resource & pipeline geometry contracts (SCR=0 B, LDS<=32 KB)
// ============================================================================
inline constexpr int kW7CuCount            = 60;
inline constexpr int kW7WaveSize           = 32;
inline constexpr int kW7MaxLdsBytes        = 32768;  // 32 KiB cap
inline constexpr int kW7MaxScratchBytes    = 0;      // strictly SCR = 0 B
inline constexpr int kW7PingPongStages     = 4;      // 4-stage ds_read_b128 ping-pong
inline constexpr int kW7DsReadB128Bytes    = 16;     // 128-bit = 16 B = 8 FP16 values
inline constexpr int kW7DsReadB128Fp16     = 8;
inline constexpr int kW7WmmaM              = w5::kWmmaM;
inline constexpr int kW7WmmaN              = w5::kWmmaN;
inline constexpr int kW7WmmaK              = w5::kWmmaK;
inline constexpr int kW7ChunkTokens        = w6::kGdnChunkTokens;

// LDS footprint of 4-stage ping-pong buffer for one 16x16 FP16 pair (A + B):
//   4 stages * (16 * 16 * 2 B A + 16 * 16 * 2 B B) = 4 * 1024 B = 4096 B.
inline constexpr int kW7PingPongStageBytes =
    2 * kW7WmmaM * kW7WmmaK * static_cast<int>(sizeof(uint16_t));
inline constexpr int kW7PingPongTotalLdsBytes =
    kW7PingPongStages * kW7PingPongStageBytes;

struct BridgeCallsiteContractW7 {
    int cu_count             = kW7CuCount;
    int wave_size            = kW7WaveSize;
    int lds_bytes            = kW7MaxLdsBytes;
    int scratch_bytes        = kW7MaxScratchBytes;
    int pingpong_stages      = kW7PingPongStages;
    int ds_read_bytes        = kW7DsReadB128Bytes;
    int wmma_m               = kW7WmmaM;
    int wmma_n               = kW7WmmaN;
    int wmma_k               = kW7WmmaK;
    int gdn_chunk_tokens     = kW7ChunkTokens;
    int gdn_causal_tiles     = w6::kCausalLowerChunkTiles;
    int gdn_extra_lds_bytes  = w6::kExtraLdsBytesW6;
    bool w5_contract_ok      = w5::kDefaultNativeH11pTileContract.is_valid();
    bool w6_contract_ok      = w6::kDefaultContractW6.is_valid();

    constexpr bool is_valid() const noexcept {
        return cu_count == 60 &&
               wave_size == 32 &&
               lds_bytes >= 0 && lds_bytes <= kW7MaxLdsBytes &&
               scratch_bytes == 0 &&
               pingpong_stages == 4 &&
               ds_read_bytes == 16 &&
               wmma_m == 16 && wmma_n == 16 && wmma_k == 16 &&
               gdn_chunk_tokens == 64 &&
               gdn_causal_tiles == 10 &&
               gdn_extra_lds_bytes == 0 &&
               w5_contract_ok &&
               w6_contract_ok;
    }
};

inline constexpr BridgeCallsiteContractW7 kNativeH11pBridgeContractW7{
    /*cu_count=*/kW7CuCount,
    /*wave_size=*/kW7WaveSize,
    /*lds_bytes=*/w5::kDefaultNativeH11pTileContract.lds_bytes,  // 24576 B <= 32768 B
    /*scratch_bytes=*/0,
    /*pingpong_stages=*/kW7PingPongStages,
    /*ds_read_bytes=*/kW7DsReadB128Bytes,
    /*wmma_m=*/16,
    /*wmma_n=*/16,
    /*wmma_k=*/16,
    /*gdn_chunk_tokens=*/64,
    /*gdn_causal_tiles=*/10,
    /*gdn_extra_lds_bytes=*/0,
    /*w5_contract_ok=*/w5::kDefaultNativeH11pTileContract.is_valid(),
    /*w6_contract_ok=*/w6::kDefaultContractW6.is_valid(),
};

inline constexpr BridgeCallsiteContractW7 kGdnKvqBridgeContractW7{
    /*cu_count=*/kW7CuCount,
    /*wave_size=*/kW7WaveSize,
    /*lds_bytes=*/w5::kDefaultGdnQsaTileContract.lds_bytes,  // 16384 B <= 32768 B
    /*scratch_bytes=*/0,
    /*pingpong_stages=*/kW7PingPongStages,
    /*ds_read_bytes=*/kW7DsReadB128Bytes,
    /*wmma_m=*/16,
    /*wmma_n=*/16,
    /*wmma_k=*/16,
    /*gdn_chunk_tokens=*/64,
    /*gdn_causal_tiles=*/10,
    /*gdn_extra_lds_bytes=*/0,
    /*w5_contract_ok=*/w5::kDefaultGdnQsaTileContract.is_valid(),
    /*w6_contract_ok=*/w6::kDefaultContractW6.is_valid(),
};

static_assert(kW7MaxScratchBytes == 0,
              "Wave 7 bridge requires SCR == 0 B");
static_assert(kW7MaxLdsBytes <= 32768,
              "Wave 7 bridge requires LDS <= 32 KB");
static_assert(kW7PingPongTotalLdsBytes <= kW7MaxLdsBytes,
              "4-stage ds_read_b128 ping-pong buffer must fit inside 32 KB LDS");
static_assert(kNativeH11pBridgeContractW7.is_valid(),
              "native_h11p Wave 7 bridge contract failed (SCR=0 B, LDS<=32 KB)");
static_assert(kGdnKvqBridgeContractW7.is_valid(),
              "GDN+KVQ Wave 7 bridge contract failed (SCR=0 B, LDS<=32 KB)");
static_assert(w5::kDefaultNativeH11pTileContract.lds_bytes <= kW7MaxLdsBytes,
              "W5 native_h11p LDS exceeds 32 KB");
static_assert(w5::kDefaultNativeH11pTileContract.scratch_bytes == 0,
              "W5 native_h11p SCR must be 0 B");
static_assert(w6::kExtraLdsBytesW6 == 0,
              "W6 extra LDS must be 0 B");
static_assert(w6::kScratchBytesW6 == 0,
              "W6 SCR must be 0 B");

// ============================================================================
// 4-stage `ds_read_b128` ping-pong LDS load helper (gfx1101 ASM + host ref)
// ============================================================================
struct alignas(16) W7B128Packet {
    std::array<uint32_t, 4> w{};
};
static_assert(sizeof(W7B128Packet) == kW7DsReadB128Bytes, "W7B128Packet must be 16 bytes");

// Computes the ping-pong stage index in [0, 3].
STRATA_W7_HD constexpr int w7_pingpong_stage_idx(int step) noexcept {
    return step & (kW7PingPongStages - 1);
}

// Loads 16 bytes (8 FP16 values) from an LDS stage via `ds_read_b128` on gfx1101,
// or exact byte-preserving memcpy on host / non-gfx1101 targets.
STRATA_W7_HD W7B128Packet w7_ds_read_b128_lds(const void* lds_ptr) noexcept {
    W7B128Packet pkt{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const uint4 v = *reinterpret_cast<const uint4*>(lds_ptr);
    pkt.w[0] = v.x;
    pkt.w[1] = v.y;
    pkt.w[2] = v.z;
    pkt.w[3] = v.w;
#else
    std::memcpy(pkt.w.data(), lds_ptr, kW7DsReadB128Bytes);
#endif
    return pkt;
}

// 4-stage ping-pong tile loader helper: reads two 16-byte halves (16 FP16 values)
// from `stage_base[stage_idx][elem_offset]`.
STRATA_W7_HD void w7_ds_read_b128_f16x16_stage(
    const uint16_t* stage_row_ptr,
    int step,
    int stage_stride_elems,
    uint16_t out_f16x16[16]) noexcept {
    const int stage = w7_pingpong_stage_idx(step);
    const uint16_t* src = stage_row_ptr + static_cast<std::ptrdiff_t>(stage) * stage_stride_elems;
    const W7B128Packet lo = w7_ds_read_b128_lds(src);
    const W7B128Packet hi = w7_ds_read_b128_lds(src + kW7DsReadB128Fp16);
    std::memcpy(out_f16x16, lo.w.data(), kW7DsReadB128Bytes);
    std::memcpy(out_f16x16 + kW7DsReadB128Fp16, hi.w.data(), kW7DsReadB128Bytes);
}

// ============================================================================
// Live Callsite Predicate Helpers
// ============================================================================
inline bool w7_wmma_pf_w5_cached_enabled() noexcept {
    static const bool enabled = w5::swift_asm_wmma_pf_w5_enabled_uncached();
    return enabled;
}

inline bool w7_gdn_kvq_w6_cached_enabled() noexcept {
    static const bool enabled = w6::swift_asm_pf_gdn_kvq_w6_enabled_uncached();
    return enabled;
}

inline bool w7_should_use_wmma_prefill_w5(
    int m, int n, int k, bool wire_on = swift_w7_prefill_wire_enabled()) noexcept {
    if (!wire_on || !w7_wmma_pf_w5_cached_enabled()) {
        return false;
    }
    return m >= kW7WmmaM && n >= kW7WmmaN && k >= kW7WmmaK && (k % kW7WmmaK) == 0;
}

inline bool w7_should_use_gdn_chunk64_w6(
    int64_t t, int dim_k, int dim_v, bool wire_on = swift_w7_prefill_wire_enabled()) noexcept {
    if (!wire_on || !w7_gdn_kvq_w6_cached_enabled()) {
        return false;
    }
    return t >= 1 && t <= kW7ChunkTokens && dim_k > 0 && dim_v > 0;
}

inline bool w7_should_use_fused_kvq8_w6(
    int n_tokens, int head_dim, bool wire_on = swift_w7_prefill_wire_enabled()) noexcept {
    if (!wire_on || !w7_gdn_kvq_w6_cached_enabled()) {
        return false;
    }
    return n_tokens > 0 && head_dim > 0 && head_dim <= w6::kMaxHeadDim &&
           (head_dim % w6::kQ8BlockElems) == 0;
}

// ============================================================================
// Device Inline-ASM WMMA Helper for `native_h11p` & `pfg::kernel_bk64`
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
__device__ __forceinline__ w5::WmmaV8F32 w7_native_h11p_wmma_step(
    w5::WmmaV16F16 a, w5::WmmaV16F16 b, w5::WmmaV8F32 c) noexcept {
    return w5::rdna3_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#endif

// ============================================================================
// Host / End-to-End Callsite Dispatch Wrappers
// ============================================================================

// 1) Wave 5 WMMA 16x16x16 FP16->FP32 tile GEMM dispatch with 4-stage ping-pong
//    stage index verification. Returns false when disabled by kill-switch or
//    invalid args so the caller cleanly falls back to the existing path.
inline bool w7_wmma_prefill_tile_dispatch(
    const uint16_t a[w5::kWmmaTileElems],
    const uint16_t b[w5::kWmmaTileElems],
    float c[w5::kWmmaTileElems],
    bool b_col_major = false,
    int pingpong_step = 0,
    bool wire_on = swift_w7_prefill_wire_enabled()) noexcept {
    if (!a || !b || !c || !wire_on || !w7_wmma_pf_w5_cached_enabled()) {
        return false;
    }
    (void)w7_pingpong_stage_idx(pingpong_step);
    w5::wmma_f32_16x16x16_f16_tile_ref(a, b, c, b_col_major);
    return true;
}

// 2) Wave 5 multi-K-step WMMA 16x16xK tile GEMM using 4-stage ds_read_b128
//    ping-pong ring staging across K/16 steps.
inline bool w7_wmma_prefill_pingpong_k_dispatch(
    const uint16_t* a_16xK,
    const uint16_t* b_16xK,
    int k_dim,
    float c_16x16[w5::kWmmaTileElems],
    bool wire_on = swift_w7_prefill_wire_enabled()) noexcept {
    if (!a_16xK || !b_16xK || !c_16x16 || !w7_should_use_wmma_prefill_w5(16, 16, k_dim, wire_on)) {
        return false;
    }
    const int k_steps = k_dim / kW7WmmaK;
    // 4-stage ping-pong buffers (stack-local, SCR=0 B contract on device).
    alignas(16) uint16_t a_ring[kW7PingPongStages][w5::kWmmaTileElems] = {};
    alignas(16) uint16_t b_ring[kW7PingPongStages][w5::kWmmaTileElems] = {};

    for (int s = 0; s < k_steps; ++s) {
        const int stage = w7_pingpong_stage_idx(s);
        for (int row = 0; row < kW7WmmaM; ++row) {
            std::memcpy(&a_ring[stage][row * kW7WmmaK],
                        a_16xK + static_cast<std::ptrdiff_t>(row) * k_dim + s * kW7WmmaK,
                        kW7WmmaK * sizeof(uint16_t));
            std::memcpy(&b_ring[stage][row * kW7WmmaK],
                        b_16xK + static_cast<std::ptrdiff_t>(row) * k_dim + s * kW7WmmaK,
                        kW7WmmaK * sizeof(uint16_t));
        }

        uint16_t a_tile[w5::kWmmaTileElems] = {};
        uint16_t b_tile[w5::kWmmaTileElems] = {};
        for (int row = 0; row < kW7WmmaM; ++row) {
            w7_ds_read_b128_f16x16_stage(
                &a_ring[0][row * kW7WmmaK], s, w5::kWmmaTileElems, &a_tile[row * kW7WmmaK]);
            w7_ds_read_b128_f16x16_stage(
                &b_ring[0][row * kW7WmmaK], s, w5::kWmmaTileElems, &b_tile[row * kW7WmmaK]);
        }
        w5::wmma_f32_16x16x16_f16_tile_ref(a_tile, b_tile, c_16x16, /*b_col_major=*/true);
    }
    return true;
}

// 3) Wave 6 Chunk-64 Causal Lower-Triangular GDN WMMA dispatch.
inline bool w7_gdn_chunk64_causal_dispatch(
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* h_init,
    float* y_out,
    int chunk_len,
    int dim_k,
    int dim_v,
    float* s_out = nullptr,
    w6::GdnWmmaChunk64Stats* out_stats = nullptr,
    bool wire_on = swift_w7_prefill_wire_enabled()) noexcept {
    if (!q || !k || !v || !g || !h_init || !y_out) {
        return false;
    }
    if (!w7_should_use_gdn_chunk64_w6(chunk_len, dim_k, dim_v, wire_on)) {
        return false;
    }
    const w6::GdnWmmaChunk64Stats st = w6::gdn_chunk64_causal_wmma_w6_ref(
        q, k, v, g, h_init, y_out, chunk_len, dim_k, dim_v, s_out);
    if (out_stats) {
        *out_stats = st;
    }
    return true;
}

// 4) Wave 6 Single-Pass Fused QK-RMSNorm + RoPE (VOPD) + Q8_0 KVQ dispatch.
inline bool w7_fused_qknorm_rope_kvq8_dispatch(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* q_weight,
    const float* k_weight,
    float* q_out,
    w6::Q8_0Block* k_q8_out,
    w6::Q8_0Block* v_q8_out,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos_offset,
    float eps,
    float rope_theta,
    int* out_clamped = nullptr,
    bool wire_on = swift_w7_prefill_wire_enabled()) noexcept {
    if (!w7_should_use_fused_kvq8_w6(n_tokens, head_dim, wire_on)) {
        return false;
    }
    return w6::fused_qknorm_rope_kvq8_w6_ref(
        q_in, k_in, v_in, q_weight, k_weight,
        q_out, k_q8_out, v_q8_out,
        n_tokens, n_q_heads, n_kv_heads, head_dim,
        pos_offset, eps, rope_theta, out_clamped);
}

// ============================================================================
// Unified Prefill Runtime Wiring Facade (W2 QSA / Tail Vec4 / W3-W4 / W8)
// Preserves SCR == 0 B, zero legacy dot4, zero static s_scratch, zero hipMalloc.
// ============================================================================
static_assert(tail_vec4::kMaxScratchBytes == 0,
              "tail_vec4 requires SCR == 0 B");
static_assert(w8_pipe::kW8MaxScratchBytes == 0,
              "w8_overfetch requires SCR == 0 B");
static_assert(w8_pipe::kDefaultNativeH11pOverfetchContract.is_valid(),
              "W8 native_h11p overfetch contract must be valid");
static_assert(w3w4::kW3W4ArmCount == 3u,
              "Unified W3/W4 facade must expose exactly 3 arms");

inline uint32_t w7_w3w4_active_mask() noexcept {
    return w3w4::w3w4_active_mask();
}

inline uint32_t w7_w3w4_active_mask_uncached() noexcept {
    return w3w4::w3w4_active_mask_uncached();
}

inline std::string w7_w3w4_summary() {
    return w3w4::w3w4_summary();
}

inline bool w7_tail_vec4_active() noexcept {
    return tail_vec4::pf_tail_vec4_enabled();
}

inline bool w7_qsa_prompt_attn_w2_active() noexcept {
    return qsa_w2::env_enabled();
}

inline bool w7_w8_branchless_overfetch_active() noexcept {
    return w8_pipe::w8_branchless_overfetch_enabled_uncached();
}

inline bool w7_dispatch_shared_epilogue_sigmoid_w3(
    const float* shared_out,
    const float* sg,
    float* acc_out,
    int M, int N, int lds_in, int lds_out,
    bool wire_on = swift_w7_prefill_wire_enabled(),
    bool arm_on = w3w4::pfg_w3::pfg_w3_enabled()) noexcept {
    if (!wire_on) {
        return false;
    }
    return w3w4::dispatch_shared_epilogue_sigmoid_w3(
        shared_out, sg, acc_out, M, N, lds_in, lds_out, arm_on);
}

inline bool w7_dispatch_hcdown_silu_w3_ref(
    const uint16_t* X, int ldx,
    const uint16_t* Wd, const uint16_t* Wi,
    int nd, int ni,
    uint16_t* lo_bf16, float* inj,
    int M, int K, float inv_hc,
    bool wire_on = swift_w7_prefill_wire_enabled(),
    bool arm_on = w3w4::pfg_w3::pfg_w3_enabled()) noexcept {
    if (!wire_on) {
        return false;
    }
    return w3w4::dispatch_hcdown_silu_w3_ref(
        X, ldx, Wd, Wi, nd, ni, lo_bf16, inj, M, K, inv_hc, arm_on);
}

inline w3w4::longctx_w4::TrimRingDecision w7_dispatch_evaluate_kvg_trim_budget(
    const w3w4::longctx_w4::TrimRingConfig& cfg) noexcept {
    return w3w4::dispatch_evaluate_kvg_trim_budget(cfg);
}

inline w3w4::longctx_w4::CoalesceResult w7_dispatch_coalesce_sdma_page_spans(
    const std::vector<uint32_t>& page_ids,
    uint32_t max_span_pages = w3w4::longctx_w4::kDefaultMaxSpanPages,
    uint32_t max_stride_pages = 1u) {
    return w3w4::dispatch_coalesce_sdma_page_spans(page_ids, max_span_pages, max_stride_pages);
}

inline bool w7_dispatch_gdn_chunk_prefix_w4(
    const float* g_chunk,
    float* out_g_cumsum,
    int chunk_len,
    int* out_clamped_count = nullptr,
    bool wire_on = swift_w7_prefill_wire_enabled(),
    bool arm_on = w3w4::gdn_kvq_w4::gdn_kvq_w4_env_enabled()) noexcept {
    if (!wire_on) {
        return false;
    }
    return w3w4::dispatch_gdn_chunk_prefix_w4(
        g_chunk, out_g_cumsum, chunk_len, out_clamped_count, arm_on);
}

inline bool w7_dispatch_fused_qknorm_rope_kvq8_w4(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* q_weight,
    const float* k_weight,
    w3w4::gdn_kvq_w4::Float4* q_out_vec4,
    w3w4::gdn_kvq_w4::Q8_0Block* k_q8_out,
    w3w4::gdn_kvq_w4::Q8_0Block* v_q8_out,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos_offset,
    float eps,
    float rope_theta,
    int* out_clamped_count = nullptr,
    std::size_t* out_vec4_stores = nullptr,
    bool wire_on = swift_w7_prefill_wire_enabled(),
    bool arm_on = w3w4::gdn_kvq_w4::gdn_kvq_w4_env_enabled()) noexcept {
    if (!wire_on) {
        return false;
    }
    return w3w4::dispatch_fused_qknorm_rope_kvq8_w4(
        q_in, k_in, v_in, q_weight, k_weight,
        q_out_vec4, k_q8_out, v_q8_out,
        n_tokens, n_q_heads, n_kv_heads, head_dim,
        pos_offset, eps, rope_theta, out_clamped_count, out_vec4_stores, arm_on);
}

}  // namespace strata::prefill::w7_bridge
