#pragma once

// Clean-room RDNA3 (gfx1101 / Navi 32: Wave32, 60 CUs / 30 WGPs, 16 GiB VRAM,
// 64 KiB LDS/WG, 128 KiB LDS/WGP, 64 MiB MALL, <=64 VGPRs/thread) & Zen 5
// (Ryzen 7 9700X: 8C/16T, 48 KiB L1D, 1 MiB L2/core, 32 MiB L3, AVX-512
// VPDPBUSD/VPDPWSSD only — NO VPDPBSSD, 32 GiB DDR5-5600, 0-SSD swap=0)
// adaptation primitives (Wave 5).
//
// Pinned clean-room upstream references (2025-2026):
//   - ROCm/rocm-libraries (hipBLASLt/Origami/TensileLite)
//       @ 6abcef1d614bf04fe7e0568b0b3322ca46657b48 (2026-12-17)
//       @ 9f9a019a738d3301e3cbbf645280854fa5b48abb (hardware_caps.hpp)
//       @ 234a0bfa2b8ce85a419f02a19628e0fff500038d (origami/gemm.cpp)
//       @ 8ab4c8a673ed1813cbd5ef91df31d958fc06e6a2 (origami/streamk.hpp)
//       @ 2affbf43b635c87c1956576267e509b615022a48 (navi32 Origami enable)
//       @ 8f13da7013dd64909c560e4823d5793bd57535a4 (128 KiB WGP LDS pool)
//   - vllm-project/vllm (2026):
//       @ 640494691105186c785f5d8839e9903379a0d2d1 (spec-prefix slice plan)
//       @ 9cd47f570248f5dcf3d61c6c0ba80e62ef72ea86 (in-place shift barrier)
//       @ b92352ca2c5625a8ca61da597046d50a121c54ad (monotonic ARC batch evict)
//       @ 017e9f4448b700e85ee16023287b025693c72b9e (hybrid retention policy)
//   - sgl-project/sglang (2026):
//       @ f8992c40f5c453e98390fa7575f52a414316c5a8 (host seq_lens guard)
//       @ 4719299cab15377652c12d62253484f5166aa4e0 (async draft D2H plan)
//       @ 51db2dd8a1adf89ca8dae52d7b7a7bb9417c1c2d (dual-event step gate)
//       @ 52d916685196c968e1825a44a7296a115dc09af2 (draft cycle metadata gate)
//       @ 571bb5b1329adfe60f19be39a52314d3f083d4fb (multi-CTA verify sampling)
//       @ 423f14de0540394e5188a1d29de1123f7ece46c8 (post-verify pool presize)
//       @ 883476951c2b252f5f6c2e56c16a9b339e1b150a (state_cost eviction)
//       @ 6fec9b1713e4c9b70208c4dd033cddf2c152fa37 (reclaim before slot alloc)
//       @ 90a8536d0cf549ae34d0b2f7433ba0a9721a74de (skippable graph node rules)
//   - ROCm/MIOpen             @ 06977176afd94476c18d5290f21cb40745bb73a9
//   - ROCm/TheRock            @ 5d343ebdbd364dbdf36ec42773d9445ce29e8613
//   - ggml-org/ggml (v1.3.0)  @ 1b7fc2e968acd728a254926a97e673ce375e0942
//   - turboderp-org/exllamav3 @ 4a6d9e2255f475bad2dee41a3e07c7e6783f3733
//   - deepseek-ai/FlashMLA    @ 98cea9223f942d0dac14e19a7151da860207d169
//   - fla-org/flash-linear-attention @ 09585b145a4b13766556824587bfc11767f5bc76

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(__cpp_lib_span) || __cplusplus >= 202002L
#include <span>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_W5_HD __host__ __device__
#else
#define STRATA_W5_HD
#endif

namespace strata::gfx1101::ext_wave5 {

// ============================================================================
// 0. Verified gfx1101 (Navi 32) & Zen 5 Hardware Constants
// ============================================================================
inline constexpr uint32_t kNumCUs                  = 60u;
inline constexpr uint32_t kNumWGPs                 = 30u;   // HIP WGP-mode multiprocessors
inline constexpr uint32_t kNumXCDs                 = 1u;
inline constexpr uint32_t kWaveSize                = 32u;
inline constexpr uint32_t kSimdsPerCU              = 2u;    // 2 SIMD32/CU
inline constexpr uint32_t kOccupancySimdsPerWGP    = 4u;    // 4 SIMD32/WGP
inline constexpr uint32_t kVgprsPerSimd32          = 1536u; // gfx1100/gfx1101/gfx1151 full pool
inline constexpr uint32_t kVgprAllocGranuleW32     = 24u;   // hardware SIMD pool granule
inline constexpr uint32_t kVgprDescGranuleW32      = 8u;    // COMPUTE_PGM_RSRC1 granule
inline constexpr uint32_t kMaxWavesPerSimdHW       = 16u;
inline constexpr uint32_t kMaxSgprsPerWave         = 128u;  // fixed allocation on GFX10-12
inline constexpr uint32_t kTargetMaxVgpr           = 64u;
inline constexpr uint32_t kLdsPerWGBytes           = 64u * 1024u;
inline constexpr uint32_t kLdsPerWGPBytes          = 128u * 1024u;
inline constexpr uint32_t kLdsDescGranuleBytes     = 512u;  // COMPUTE_PGM_RSRC2 granule
inline constexpr uint32_t kLdsTensileGranuleBytes  = 1024u; // gfx11 TensileLite granule
inline constexpr uint32_t kLdsBanks                = 32u;
inline constexpr uint32_t kLdsBankBytes            = 4u;
inline constexpr uint32_t kCacheLineBytes          = 128u;
inline constexpr uint32_t kVecWidthBytes           = 16u;   // 128-bit load/store
inline constexpr uint32_t kFp16ElemsPerB128        = 8u;
inline constexpr uint32_t kWmmaTile                = 16u;
inline constexpr uint64_t kL1BytesPerCU            = 32ull * 1024ull;
inline constexpr uint64_t kMallBytes               = 64ull * 1024ull * 1024ull;
inline constexpr uint64_t kZen5L1DBytes            = 48ull * 1024ull;
inline constexpr uint64_t kZen5TargetTileBytes     = 36ull * 1024ull;
inline constexpr uint32_t kBufferRsrcDword3Ck      = 0x31014000u;
inline constexpr uint32_t kBufferRsrcDword3Oob0    = 0x31004000u;
inline constexpr float    kRcpLn2                  = 1.44269504088896340736f;

STRATA_W5_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) noexcept {
    return (d == 0u) ? 0u : (n + d - 1u) / d;
}

STRATA_W5_HD constexpr size_t ceil_div_sz(size_t n, size_t d) noexcept {
    return (d == 0u) ? 0u : (n + d - 1u) / d;
}

STRATA_W5_HD constexpr uint32_t round_up_u32(uint32_t v, uint32_t mult) noexcept {
    return (mult == 0u) ? v : ceil_div_u32(v, mult) * mult;
}

template <typename T>
STRATA_W5_HD constexpr T min_v(T a, T b) noexcept {
    return (a < b) ? a : b;
}

template <typename T>
STRATA_W5_HD constexpr T clamp_v(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// ============================================================================
// 1. Track 6: ROCm/rocm-libraries (hipBLASLt / Origami / TensileLite)
// ============================================================================
inline constexpr uint32_t kDefaultWGMNavi32        = 8u;  // ceil(sqrt(60 / 1))
inline constexpr uint32_t kStreamKMinItersPerCU    = 8u;
inline constexpr uint32_t kStreamKMinItersParallel = 64u;
inline constexpr uint32_t kStreamKMaxTilesParallel = kNumCUs / 4u; // 15
inline constexpr uint32_t kStreamKFlagElements     = 2048u;
inline constexpr size_t   kStreamKMaxWsBytes       = 128ull * 1024ull * 1024ull;

STRATA_W5_HD constexpr uint32_t align_lds_tensile_gfx11(uint32_t raw_bytes) noexcept {
    return round_up_u32(raw_bytes, kLdsTensileGranuleBytes);
}

STRATA_W5_HD constexpr uint32_t recommended_lds_pad_elems(uint32_t elem_bytes) noexcept {
    return (elem_bytes == 1u) ? 32u : 8u; // INT8: 32 B pad, FP16/BF16: 16 B pad
}

STRATA_W5_HD constexpr uint32_t gemm_tile_lds_bytes(
    uint32_t mt_m,
    uint32_t mt_n,
    uint32_t depth_u,
    uint32_t elem_bytes,
    uint32_t lds_pad_elems) noexcept {
    return align_lds_tensile_gfx11((mt_m + mt_n) * (depth_u + lds_pad_elems) * elem_bytes);
}

STRATA_W5_HD constexpr uint32_t max_wgs_per_wgp_gfx1101(
    uint32_t wg_threads,
    uint32_t lds_bytes,
    uint32_t vgprs_per_thread = kTargetMaxVgpr) noexcept {
    if (lds_bytes == 0u || lds_bytes > kLdsPerWGBytes || wg_threads == 0u) {
        return 0u;
    }
    const uint32_t waves_per_wg = ceil_div_u32(wg_threads, kWaveSize);
    const uint32_t v_gran = (vgprs_per_thread <= 64u) ? 16u : kVgprAllocGranuleW32;
    const uint32_t alloc_vgprs = round_up_u32(vgprs_per_thread, v_gran);
    const uint32_t by_pool = (alloc_vgprs == 0u) ? kMaxWavesPerSimdHW : (kVgprsPerSimd32 / alloc_vgprs);
    const uint32_t waves_vgpr = min_v(kMaxWavesPerSimdHW, by_pool);
    const uint32_t by_vgpr = (waves_vgpr * kOccupancySimdsPerWGP) / waves_per_wg;
    const uint32_t by_lds = kLdsPerWGPBytes / align_lds_tensile_gfx11(lds_bytes);
    return min_v(by_vgpr, by_lds);
}

STRATA_W5_HD constexpr uint32_t select_wgm_navi32(
    size_t grid_m,
    size_t grid_n,
    size_t batch = 1u,
    uint32_t active_cus = kNumCUs) noexcept {
    if (grid_m <= 1u || grid_n <= 1u) {
        return 1u;
    }
    const size_t default_wgm = kDefaultWGMNavi32;
    if (batch > 1u) {
        return static_cast<uint32_t>(min_v(default_wgm, grid_n));
    }
    constexpr size_t kLargeGridThresh = 7u; // floor(sqrt(60))
    if (grid_m > kLargeGridThresh && grid_n > kLargeGridThresh) {
        return kDefaultWGMNavi32;
    }
    const size_t num_wgs = min_v(grid_m * grid_n, static_cast<size_t>(active_cus));
    if (num_wgs >= static_cast<size_t>(active_cus / 2u) && grid_n <= 8u) {
        return static_cast<uint32_t>(grid_n);
    }
    return static_cast<uint32_t>(min_v(default_wgm, grid_n));
}

enum class ReductionMode : uint8_t { Tree = 0, Parallel = 1 };

STRATA_W5_HD constexpr ReductionMode select_streamk_reduction_60cu(
    size_t tiles,
    size_t iters_per_tile,
    uint32_t cu_count = kNumCUs) noexcept {
    if (tiles < cu_count && tiles <= (cu_count / 4u) &&
        iters_per_tile >= kStreamKMinItersParallel) {
        return ReductionMode::Parallel;
    }
    return ReductionMode::Tree;
}

STRATA_W5_HD constexpr size_t streamk_workspace_bytes(
    uint32_t mt_m,
    uint32_t mt_n,
    size_t grid,
    ReductionMode mode,
    uint32_t partial_elem_bytes = 4u) noexcept {
    const size_t partials = static_cast<size_t>(mt_m) * mt_n * partial_elem_bytes * grid;
    const size_t flags = (mode == ReductionMode::Tree)
                             ? (static_cast<size_t>(kStreamKFlagElements) * sizeof(uint32_t))
                             : 0u;
    return partials + flags;
}

inline size_t select_streamk_grid_60cu(
    size_t m,
    size_t n,
    size_t k,
    size_t batch,
    uint32_t mt_m,
    uint32_t mt_n,
    uint32_t mt_k,
    uint32_t occupancy_per_cu,
    size_t workspace_budget_bytes = kStreamKMaxWsBytes,
    uint32_t cu_count = kNumCUs) noexcept {
    const size_t tiles = ceil_div_sz(m, mt_m) * ceil_div_sz(n, mt_n) * std::max<size_t>(batch, 1u);
    const size_t iters_per_tile = std::max<size_t>(1u, ceil_div_sz(k, mt_k));
    const size_t tile_bytes = static_cast<size_t>(mt_m) * mt_n * 4u;
    size_t sk_grid = tiles;

    if (tiles > cu_count) {
        const size_t virt_cus =
            static_cast<size_t>(cu_count) * std::max<uint32_t>(1u, occupancy_per_cu);
        const size_t min_even = std::max<size_t>(1u, tiles / virt_cus);
        constexpr std::array<double, 6> kFracs = {0.0, 0.5, 0.125, 0.2, 0.25, 1.0 / 3.0};
        for (double f : kFracs) {
            const size_t cand =
                static_cast<size_t>(static_cast<double>(tiles) / (static_cast<double>(min_even) + f) + 0.5);
            if (cand == 0u || cand > virt_cus) {
                continue;
            }
            if ((tiles % cand != 0u) && (tile_bytes * cand > kStreamKMaxWsBytes)) {
                continue;
            }
            sk_grid = cand;
            break;
        }
        if (batch == 1u) {
            if (iters_per_tile <= 1u && sk_grid > 2u * static_cast<size_t>(cu_count)) {
                return tiles;
            }
            const size_t dp_waves = ceil_div_sz(tiles, cu_count);
            if (tiles * 10u >= 8u * dp_waves * cu_count) {
                const size_t floor_iters = (tiles * iters_per_tile) / sk_grid;
                if (floor_iters % iters_per_tile != 0u) {
                    return tiles;
                }
            }
        }
    } else if (tiles < cu_count && tiles > 0u) {
        const ReductionMode mode = select_streamk_reduction_60cu(tiles, iters_per_tile, cu_count);
        if (mode == ReductionMode::Parallel) {
            const size_t max_s =
                std::min(static_cast<size_t>(cu_count) / tiles, iters_per_tile / kStreamKMinItersPerCU);
            sk_grid = (max_s >= 1u) ? (tiles * max_s) : tiles;
        } else {
            constexpr std::array<size_t, 8> kSplits = {16u, 12u, 8u, 6u, 4u, 3u, 2u, 1u};
            for (size_t s : kSplits) {
                if (tiles * s <= cu_count && (iters_per_tile / s) >= kStreamKMinItersPerCU) {
                    sk_grid = tiles * s;
                    break;
                }
            }
        }
    }
    if (sk_grid > 0u && (tiles % sk_grid != 0u) && (tile_bytes * sk_grid > workspace_budget_bytes)) {
        return tiles;
    }
    return sk_grid;
}

// ============================================================================
// 2. Track 7: vLLM & SGLang (2026) — Overlap, EAGLE-3/MTP, Radix, HIP Graph
// ============================================================================
struct PrefillHostLengthGuard {
    bool has_host_seq_lens{false};
    bool has_host_extend_seq_lens{false};

    [[nodiscard]] STRATA_W5_HD constexpr bool can_avoid_d2h_sync() const noexcept {
        return has_host_seq_lens && has_host_extend_seq_lens;
    }
};

struct AsyncDraftD2HPlan {
    bool copy_hidden_states{false};
    bool copy_topk_p{false};
    bool copy_topk_index{false};
    bool copy_dsa_topk_indices{false};
    bool record_single_retire_event{false};

    [[nodiscard]] STRATA_W5_HD static constexpr AsyncDraftD2HPlan build(
        bool pin_memory_available,
        bool has_non_chunked_req,
        bool has_dsa_indices) noexcept {
        if (!pin_memory_available || !has_non_chunked_req) {
            return {};
        }
        return AsyncDraftD2HPlan{
            true,
            true,
            true,
            has_dsa_indices,
            true,
        };
    }
};

struct DualEventStepGate {
    uint64_t step_index{0u};
    uint8_t active_input_slot{0u};

    [[nodiscard]] STRATA_W5_HD constexpr uint8_t next_input_slot() const noexcept {
        return static_cast<uint8_t>(active_input_slot ^ 1u);
    }

    [[nodiscard]] STRATA_W5_HD constexpr bool can_enqueue_continuing_immediately(
        bool decision_ready_signaled,
        bool any_block_done) const noexcept {
        return decision_ready_signaled && !any_block_done;
    }

    STRATA_W5_HD constexpr void advance() noexcept {
        ++step_index;
        active_input_slot = next_input_slot();
    }
};

struct MixedBatchSlicePlan {
    bool use_zero_copy_spec_prefix{false};
    uint32_t spec_token_end{0u};
    uint32_t prefill_token_begin{0u};
    uint32_t prefill_token_end{0u};
    uint32_t spec_state_cols{0u};

    [[nodiscard]] STRATA_W5_HD static constexpr MixedBatchSlicePlan plan(
        uint32_t num_spec_decodes,
        uint32_t num_spec_decode_tokens,
        uint32_t num_prefill_tokens,
        uint32_t num_actual_tokens,
        uint32_t num_spec_steps,
        bool all_prefix_masks_true) noexcept {
        if (!all_prefix_masks_true ||
            (num_spec_decode_tokens + num_prefill_tokens) != num_actual_tokens) {
            return {};
        }
        return MixedBatchSlicePlan{
            true,
            num_spec_decode_tokens,
            num_spec_decode_tokens,
            num_actual_tokens,
            (num_spec_decodes > 0u) ? (num_spec_steps + 1u) : 0u,
        };
    }
};

STRATA_W5_HD constexpr bool in_place_shift_requires_wg_barrier(
    uint32_t block_threads,
    uint32_t wave_size = kWaveSize) noexcept {
    return block_threads > wave_size;
}

struct DraftExtendCycleMetadataGate {
    uint64_t staged_cycle_id{0u};
    bool is_staged{false};

    [[nodiscard]] STRATA_W5_HD constexpr bool should_stage(uint64_t cycle_id) const noexcept {
        return !is_staged || staged_cycle_id != cycle_id;
    }

    STRATA_W5_HD constexpr void mark_staged(uint64_t cycle_id) noexcept {
        staged_cycle_id = cycle_id;
        is_staged = true;
    }
};

struct MultiCtaVerifyConfig {
    static constexpr uint32_t kMinVocab         = 128000u;
    static constexpr uint32_t kMaxRows          = 1024u;
    static constexpr uint32_t kMaxChunks        = 512u;
    static constexpr uint32_t kMetaWords        = 3u;
    static constexpr uint32_t kWalkThreads      = 32u;
    static constexpr uint32_t kRdna3TreeThreads = 256u;

    bool enabled{false};
    uint32_t vec_size{1u};
    uint32_t nchunks{0u};
    uint32_t tree_threads{kRdna3TreeThreads};

    [[nodiscard]] STRATA_W5_HD static constexpr uint32_t gcd_u32(uint32_t a, uint32_t b) noexcept {
        while (b != 0u) {
            const uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    [[nodiscard]] STRATA_W5_HD static constexpr MultiCtaVerifyConfig compute(
        uint32_t batch_size,
        uint32_t draft_tokens,
        uint32_t vocab_size,
        uint32_t tree_threads_in = kRdna3TreeThreads) noexcept {
        const uint64_t rows = static_cast<uint64_t>(batch_size) * draft_tokens;
        const uint64_t total_elems = rows * vocab_size;
        if (vocab_size < kMinVocab || (vocab_size % 4u) != 0u || rows == 0u ||
            rows > kMaxRows || total_elems >= (1ull << 32) || tree_threads_in == 0u ||
            (tree_threads_in % kWaveSize) != 0u) {
            return {};
        }
        const uint32_t vec = gcd_u32(4u, vocab_size);
        const uint64_t denom = static_cast<uint64_t>(tree_threads_in) * vec;
        const uint32_t chunks =
            static_cast<uint32_t>((static_cast<uint64_t>(vocab_size) + denom - 1ull) / denom);
        if (chunks == 0u || chunks > kMaxChunks) {
            return {};
        }
        return MultiCtaVerifyConfig{true, vec, chunks, tree_threads_in};
    }

    [[nodiscard]] STRATA_W5_HD constexpr size_t static_scratch_bytes(
        uint32_t batch_size) const noexcept {
        if (!enabled) {
            return 0u;
        }
        const size_t chunk_sums = size_t{2u} * batch_size * nchunks * sizeof(float);
        const size_t chunk_max_valid = static_cast<size_t>(batch_size) * nchunks * sizeof(int32_t);
        const size_t walk_meta = static_cast<size_t>(batch_size) * kMetaWords * sizeof(int32_t);
        return chunk_sums + chunk_max_valid + walk_meta;
    }
};

struct PostVerifyPresizeInput {
    uint32_t max_requests{1u};
    uint32_t tokens_per_request{1u};
    uint32_t sampled_vocab{0u};
    uint32_t num_buffers{2u};
    uint64_t free_vram_bytes{0u};
    bool all_greedy{false};
    bool has_max_top_k{false};
    bool expandable_segments_enabled{false};
    bool max_split_size_mb_set{false};
};

[[nodiscard]] STRATA_W5_HD constexpr uint64_t post_verify_pool_presize_bytes(
    const PostVerifyPresizeInput& in) noexcept {
    constexpr uint64_t kMarginBytes = 64ull << 20;
    constexpr uint64_t kSpareBytes = 1ull << 30;
    if (in.all_greedy || in.has_max_top_k || in.sampled_vocab == 0u ||
        in.expandable_segments_enabled || in.max_split_size_mb_set || in.num_buffers < 2u) {
        return 0ull;
    }
    const uint64_t elems = static_cast<uint64_t>(in.num_buffers) * in.max_requests *
                           in.tokens_per_request * in.sampled_vocab;
    const uint64_t nbytes = elems * sizeof(float) + kMarginBytes;
    if (in.free_vram_bytes < nbytes + kSpareBytes) {
        return 0ull;
    }
    return nbytes;
}

struct StateCostPolicy {
    double d{1.862e-5};
    double e{3.33e-6};
    double watermark{0.0};

    [[nodiscard]] STRATA_W5_HD constexpr double restore_cost(
        uint64_t start_depth,
        uint64_t end_depth) const noexcept {
        if (end_depth <= start_depth) {
            return 0.0;
        }
        const double s = static_cast<double>(start_depth);
        const double t = static_cast<double>(end_depth);
        return d * (t - s) + (e * (t * t - s * s)) / 2.0e5;
    }

    [[nodiscard]] STRATA_W5_HD constexpr bool evaluate_pop(
        double heap_priority,
        double cost_stamp,
        uint64_t fallback_depth,
        uint64_t node_depth,
        double& out_new_priority) noexcept {
        const double current = cost_stamp + restore_cost(fallback_depth, node_depth);
        if (current > heap_priority) {
            out_new_priority = current;
            return false;
        }
        if (current > watermark) {
            watermark = current;
        }
        out_new_priority = current;
        return true;
    }
};

struct MonotonicArcBatchState {
    size_t t1_idx{0u};
    size_t t2_idx{0u};
    size_t virtual_t1_size{0u};
    size_t target_t1_size{0u};

    [[nodiscard]] STRATA_W5_HD constexpr bool pick_t1(
        bool t1_has_more,
        bool t2_has_more,
        bool key_in_b2) const noexcept {
        if (!t1_has_more) {
            return false;
        }
        if (!t2_has_more) {
            return true;
        }
        return (virtual_t1_size > target_t1_size) ||
               (key_in_b2 && virtual_t1_size == target_t1_size);
    }
};

struct PrefixRetentionPolicy {
    uint32_t interval_tokens{0u};
    uint32_t scheduler_block_size{16u};
    bool is_hybrid_or_swa{false};
    bool eagle_or_mtp_enabled{false};

    [[nodiscard]] STRATA_W5_HD constexpr bool is_valid() const noexcept {
        if (!is_hybrid_or_swa) {
            return interval_tokens == 0u;
        }
        return scheduler_block_size != 0u && (interval_tokens % scheduler_block_size) == 0u;
    }

    [[nodiscard]] STRATA_W5_HD constexpr uint32_t extra_swa_proof_blocks() const noexcept {
        return (is_hybrid_or_swa && eagle_or_mtp_enabled) ? 1u : 0u;
    }
};

struct ReclaimBeforeSlotAllocResult {
    bool can_alloc_slot{false};
    uint32_t window_reclaimed{0u};
    uint32_t full_reclaimed{0u};

    [[nodiscard]] STRATA_W5_HD static constexpr ReclaimBeforeSlotAllocResult try_admit(
        uint32_t need_window_pages,
        uint32_t avail_window_pages,
        uint32_t need_full_pages,
        uint32_t avail_full_pages) noexcept {
        if (avail_window_pages < need_window_pages || avail_full_pages < need_full_pages) {
            return {};
        }
        return ReclaimBeforeSlotAllocResult{true, need_window_pages, need_full_pages};
    }
};

enum class GraphNodeKind : uint8_t { Kernel, Memcpy, Memset, EventRecord, Other };

[[nodiscard]] STRATA_W5_HD constexpr bool is_skippable_graph_node_kind(
    GraphNodeKind kind) noexcept {
    return kind == GraphNodeKind::Kernel || kind == GraphNodeKind::Memcpy ||
           kind == GraphNodeKind::Memset;
}

struct GraphNodeCacheKey {
    uintptr_t raw_handle{0u};
    uint64_t capture_id{0u};

    STRATA_W5_HD constexpr bool operator==(const GraphNodeCacheKey& o) const noexcept {
        return raw_handle == o.raw_handle && capture_id == o.capture_id;
    }
};

struct CaptureBucketList {
    std::array<uint32_t, 68> values{};
    size_t count{0u};
};

// Fixed-capacity capture bucket generator (16 GiB default caps at {1, 2, 4, 8}).
[[nodiscard]] constexpr CaptureBucketList compute_capture_buckets(
    uint32_t max_num_seqs,
    bool tight_16gb_vram = true,
    uint32_t spec_align = 1u) noexcept {
    const uint32_t clamped_seqs = (max_num_seqs < 1u) ? 1u : max_num_seqs;
    const uint32_t cap = tight_16gb_vram
                             ? ((clamped_seqs < 8u) ? clamped_seqs : 8u)
                             : ((clamped_seqs * 2u < 512u) ? (clamped_seqs * 2u) : 512u);

    CaptureBucketList raw{};
    constexpr std::array<uint32_t, 5> kPow2 = {1u, 2u, 4u, 8u, 16u};
    for (uint32_t b : kPow2) {
        if (b <= cap && raw.count < raw.values.size()) {
            raw.values[raw.count++] = b;
        }
    }
    for (uint32_t b = 24u; b <= cap && raw.count < raw.values.size(); b += 8u) {
        raw.values[raw.count++] = b;
    }

    if (spec_align <= 1u) {
        return raw;
    }
    CaptureBucketList aligned{};
    for (size_t i = 0u; i < raw.count; ++i) {
        if ((raw.values[i] % spec_align) == 0u) {
            aligned.values[aligned.count++] = raw.values[i];
        }
    }
    return (aligned.count > 0u) ? aligned : raw;
}

// ============================================================================
// 3. Track 8: ROCm/MIOpen & ROCm/TheRock — gfx1101 Occupancy & LDS Swizzle
// ============================================================================
STRATA_W5_HD constexpr uint32_t waves_per_simd_from_vgpr_gfx1101(
    uint32_t vgprs_per_thread) noexcept {
    if (vgprs_per_thread == 0u) {
        return kMaxWavesPerSimdHW;
    }
    const uint32_t alloc = round_up_u32(vgprs_per_thread, kVgprAllocGranuleW32);
    return min_v(kMaxWavesPerSimdHW, kVgprsPerSimd32 / alloc);
}

STRATA_W5_HD constexpr uint32_t workgroups_per_cu_from_lds_gfx1101(
    uint32_t lds_bytes_per_wg) noexcept {
    if (lds_bytes_per_wg == 0u) {
        return 16u;
    }
    const uint32_t alloc = round_up_u32(lds_bytes_per_wg, kLdsDescGranuleBytes);
    if (alloc > kLdsPerWGBytes) {
        return 0u;
    }
    return kLdsPerWGBytes / alloc;
}

STRATA_W5_HD constexpr uint32_t estimated_waves_per_simd_cu_mode(
    uint32_t threads_per_wg,
    uint32_t vgprs_per_thread,
    uint32_t lds_bytes_per_wg) noexcept {
    const uint32_t waves_per_wg = ceil_div_u32(threads_per_wg, kWaveSize);
    const uint32_t wgs_by_lds = workgroups_per_cu_from_lds_gfx1101(lds_bytes_per_wg);
    const uint32_t waves_by_lds = (wgs_by_lds * waves_per_wg) / kSimdsPerCU;
    return min_v(waves_per_simd_from_vgpr_gfx1101(vgprs_per_thread), waves_by_lds);
}

STRATA_W5_HD constexpr uint32_t swizzled_fp16_lds_offset(
    uint32_t row,
    uint32_t k,
    uint32_t block_k) noexcept {
    const uint32_t blocks = block_k / kWmmaTile;
    if (blocks == 0u) {
        return row * block_k + k;
    }
    const uint32_t blk = (k / kWmmaTile) ^ (row % blocks);
    return row * block_k + blk * kWmmaTile + (k % kWmmaTile);
}

struct FusedNormKernelPlan {
    uint32_t threads_per_wg;
    uint32_t vec_elems;
    uint32_t lds_bytes;
    bool use_single_buffer;
};

STRATA_W5_HD constexpr FusedNormKernelPlan plan_fused_norm_or_swiglu_w32(
    uint32_t hidden_dim) noexcept {
    const uint32_t needed = round_up_u32(ceil_div_u32(hidden_dim, kFp16ElemsPerB128), kWaveSize);
    const uint32_t wg = clamp_v(needed, 128u, 512u);
    const uint32_t lds = round_up_u32(ceil_div_u32(wg, kWaveSize) * 4u, kLdsDescGranuleBytes);
    return FusedNormKernelPlan{wg, kFp16ElemsPerB128, lds, true};
}

struct TileCoord {
    uint32_t row;
    uint32_t col;
};

STRATA_W5_HD constexpr TileCoord map_block_to_tile_grouped(
    uint32_t block_idx,
    uint32_t tiles_m,
    uint32_t tiles_n,
    uint32_t block_m,
    uint32_t block_n,
    uint32_t group_size = kDefaultWGMNavi32) noexcept {
    if (tiles_n == 0u || tiles_m == 0u || group_size == 0u) {
        return {0u, 0u};
    }
    const uint32_t index_n = block_idx % tiles_n;
    const uint32_t index_m = block_idx / tiles_n;
    const uint32_t rem = tiles_m % group_size;
    const uint32_t group_rows = (index_m < tiles_m - rem) ? group_size : rem;
    const uint32_t group = index_m / group_size;
    const uint32_t local = index_n + (index_m % group_size) * tiles_n;
    return TileCoord{
        (local % group_rows + group * group_size) * block_m,
        (local / group_rows) * block_n,
    };
}

// ============================================================================
// 4. Track 9: ggml (v1.3.0) & ExLlamaV3 (v1.7.5) — QTIP/Trellis/LMQ/MMVQ/Zen5
// ============================================================================
STRATA_W5_HD constexpr uint32_t exl3_cb_mask_xor(uint32_t x) noexcept {
    return (x & 0x8fff8fffu) ^ 0x3b603b60u;
}

STRATA_W5_HD constexpr uint32_t exl3_cb0_3inst_bits(uint32_t idx) noexcept {
    return exl3_cb_mask_xor(idx * 89226354u + 64248484u);
}

STRATA_W5_HD constexpr uint32_t exl3_cb1_mcg_bits(uint32_t idx) noexcept {
    return exl3_cb_mask_xor(idx * 0xCBAC1FEDu);
}

STRATA_W5_HD constexpr uint32_t exl3_cb2_mul1_byte_sum(uint32_t idx) noexcept {
    const uint32_t x = idx * 0x83DCD12Du;
    return 0x6400u + (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + ((x >> 24) & 0xffu);
}

STRATA_W5_HD constexpr uint32_t funnel_shift_r(uint32_t lo, uint32_t hi, int shift) noexcept {
    return static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32) | lo) >> shift);
}

struct TrellisLaneMeta3Dword {
    uint32_t packed; // [5:0]=u0, [11:6]=u1, [17:12]=u2, [22:18]=shift

    STRATA_W5_HD constexpr uint32_t u0() const noexcept { return packed & 63u; }
    STRATA_W5_HD constexpr uint32_t u1() const noexcept { return (packed >> 6) & 63u; }
    STRATA_W5_HD constexpr uint32_t u2() const noexcept { return (packed >> 12) & 63u; }
    STRATA_W5_HD constexpr int shift() const noexcept { return static_cast<int>((packed >> 18) & 31u); }
};

inline constexpr float kInvSqrt32   = 0.17677669529663688110f;
inline constexpr float kLmqDefaultA = 0.65f;

template <int Bits>
struct LmqCubic {
    static_assert(Bits >= 2 && Bits <= 8);
    static constexpr int kLevels = 1 << Bits;
    static constexpr int kHalfLevels = 1 << (Bits - 1);
    static constexpr float kInvLevels = 1.0f / static_cast<float>(kLevels);

    float a;
    float b;
    float inv_b;
    float p3_cub;

    STRATA_W5_HD constexpr explicit LmqCubic(float a_in = kLmqDefaultA) noexcept
        : a(a_in),
          b(1.0f - a_in),
          inv_b(1.0f / (1.0f - a_in)),
          p3_cub((a_in / (1.0f - a_in) / 3.0f) *
                 (a_in / (1.0f - a_in) / 3.0f) *
                 (a_in / (1.0f - a_in) / 3.0f)) {}

    [[nodiscard]] STRATA_W5_HD constexpr float decode(int idx) const noexcept {
        const float t = (2.0f * static_cast<float>(idx) + 1.0f) * kInvLevels - 1.0f;
        return t * (a + b * t * t);
    }

    [[nodiscard]] STRATA_W5_HD inline int encode(float x) const noexcept {
        const float q_half = x * inv_b * 0.5f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const float s = ::sqrtf(q_half * q_half + p3_cub);
        const float t = ::cbrtf(q_half + s) + ::cbrtf(q_half - s);
        const int idx = static_cast<int>(::floorf(t * static_cast<float>(kHalfLevels) +
                                                  static_cast<float>(kHalfLevels)));
#else
        const float s = std::sqrt(q_half * q_half + p3_cub);
        const float t = std::cbrt(q_half + s) + std::cbrt(q_half - s);
        const int idx = static_cast<int>(std::floor(t * static_cast<float>(kHalfLevels) +
                                                    static_cast<float>(kHalfLevels)));
#endif
        return clamp_v(idx, 0, kLevels - 1);
    }
};

STRATA_W5_HD constexpr int kv_midpoint_quant(float x_norm, int bits) noexcept {
    const int levels = 1 << bits;
    const float half = static_cast<float>(levels >> 1);
    const float raw = x_norm * half + half;
    const int trunc_v = static_cast<int>(raw);
    const int q = trunc_v - (raw < static_cast<float>(trunc_v) ? 1 : 0);
    return (q < 0) ? 0 : ((q >= levels) ? (levels - 1) : q);
}

STRATA_W5_HD constexpr bool is_kv_content_hash(uint64_t hi64) noexcept {
    return hi64 != 0ull;
}

enum class GgmlQuantTag : uint8_t {
    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
    Q2_K, Q4_K, Q5_K, Q6_K,
    IQ1_S, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS,
};

STRATA_W5_HD constexpr int rdna3_mmvq_mmid_max_batch(GgmlQuantTag t) noexcept {
    switch (t) {
        case GgmlQuantTag::IQ1_S:
        case GgmlQuantTag::IQ1_M:
        case GgmlQuantTag::IQ4_NL:
        case GgmlQuantTag::IQ4_XS:
            return 6;
        case GgmlQuantTag::IQ2_S:
        case GgmlQuantTag::IQ2_XS:
        case GgmlQuantTag::IQ2_XXS:
        case GgmlQuantTag::IQ3_S:
        case GgmlQuantTag::IQ3_XXS:
        case GgmlQuantTag::Q4_K:
        case GgmlQuantTag::Q5_K:
        case GgmlQuantTag::Q6_K:
            return 4;
        default:
            return 8;
    }
}

STRATA_W5_HD constexpr int rdna3_0_mmvq_ncols1_rows(GgmlQuantTag t) noexcept {
    switch (t) {
        case GgmlQuantTag::Q4_0:
        case GgmlQuantTag::Q4_1:
        case GgmlQuantTag::Q5_0:
        case GgmlQuantTag::Q5_1:
        case GgmlQuantTag::Q8_0:
        case GgmlQuantTag::IQ4_NL:
            return 8;
        case GgmlQuantTag::Q6_K:
            return 2;
        default:
            return 1;
    }
}

STRATA_W5_HD constexpr bool rdna3_0_prefer_mmq(GgmlQuantTag t, int ne11) noexcept {
    switch (t) {
        case GgmlQuantTag::Q2_K:
        case GgmlQuantTag::Q6_K:
        case GgmlQuantTag::IQ2_XS:
        case GgmlQuantTag::IQ2_S:
            return ne11 <= 128;
        default:
            return true;
    }
}

STRATA_W5_HD constexpr bool rdna3_fa_prefer_wmma(
    int dkq,
    int ne1_q,
    int ncols2,
    bool gqa_opt,
    bool has_mask) noexcept {
    if (dkq > 256 || dkq == 40 || dkq == 72) {
        return false;
    }
    if (gqa_opt && (ne1_q * ncols2) > ((dkq <= 128) ? 8 : 16)) {
        return true;
    }
    return !has_mask && ne1_q >= 128;
}

struct Zen5VnniBudget {
    static constexpr size_t  kL1DBytes        = 48ull * 1024ull;
    static constexpr size_t  kTargetTileBytes = 36ull * 1024ull;
    static constexpr bool    kHasVpdpbusd     = true;
    static constexpr bool    kHasVpdpbssd     = false; // Strictly absent on Zen 5!
    static constexpr int32_t kSignedShiftBias = 128;

    STRATA_W5_HD static constexpr bool tile_fits_l1d(
        size_t a_bytes,
        size_t b_bytes,
        size_t c_bytes) noexcept {
        return (a_bytes + b_bytes + c_bytes) <= kTargetTileBytes;
    }
};

// ============================================================================
// 5. Track 10: FlashMLA & FLA (Gated DeltaNet / GLA) — RDNA3 Tiling
// ============================================================================
struct MlaAbsorbedTileConfig {
    int h_tile{16};
    int b_kv{32};
    int d_latent{512};
    int d_rope{64};
    int d_sub{64};
    int stages{2};
    int num_waves{4};
    int elem_bytes{2};

    [[nodiscard]] STRATA_W5_HD constexpr int total_lds_bytes() const noexcept {
        const int q_sub = h_tile * d_sub * elem_bytes;
        const int kv_sub = b_kv * (d_sub + d_rope) * elem_bytes * stages;
        const int score = (h_tile * b_kv + 2 * h_tile) * static_cast<int>(sizeof(float));
        return q_sub + kv_sub + score;
    }

    [[nodiscard]] STRATA_W5_HD constexpr int o_accum_vgpr_per_thread() const noexcept {
        return static_cast<int>(ceil_div_u32(
            static_cast<uint32_t>(h_tile * d_sub),
            static_cast<uint32_t>(num_waves) * kWaveSize));
    }

    [[nodiscard]] STRATA_W5_HD constexpr int s_tile_vgpr_per_thread() const noexcept {
        return static_cast<int>(ceil_div_u32(
            static_cast<uint32_t>(h_tile * b_kv),
            static_cast<uint32_t>(num_waves) * kWaveSize));
    }

    [[nodiscard]] STRATA_W5_HD constexpr bool fits_gfx1101() const noexcept {
        return total_lds_bytes() <= static_cast<int>(kLdsPerWGBytes) &&
               (o_accum_vgpr_per_thread() + s_tile_vgpr_per_thread() + 24) <=
                   static_cast<int>(kTargetMaxVgpr);
    }
};

struct alignas(32) DecodingSchedMeta {
    int32_t begin_req_idx;
    int32_t end_req_idx;
    int32_t begin_block_idx;
    int32_t end_block_idx;
    int32_t begin_split_idx;
    int32_t is_first_req_splitted;
    int32_t is_last_req_splitted;
    int32_t pad_;
};
static_assert(sizeof(DecodingSchedMeta) == 32u);

struct SplitKvMetaParams {
    int batch_size{1};
    int s_q{1};
    int h_q{64};
    int block_size_topk{64};
    int cu_count{static_cast<int>(kNumCUs)};

    [[nodiscard]] STRATA_W5_HD constexpr int fixed_overhead_num_blocks() const noexcept {
        return (h_q <= 64) ? 5 : 3;
    }

    [[nodiscard]] STRATA_W5_HD constexpr int num_sm_parts() const noexcept {
        const int base = (h_q <= 64) ? (cu_count / s_q) : (cu_count / s_q / 2);
        return (base > 1) ? base : 1;
    }

    [[nodiscard]] STRATA_W5_HD constexpr bool enable_split_kv(
        int topk,
        int extra_topk,
        bool batch_invariant) const noexcept {
        return !batch_invariant && ((topk + extra_topk) > 640);
    }
};

#if defined(__cpp_lib_span)
inline int build_split_kv_schedule(
    const SplitKvMetaParams& p,
    std::span<const int32_t> topk_lengths,
    std::span<DecodingSchedMeta> out_meta,
    std::span<int32_t> out_num_splits) noexcept {
    const int parts = p.num_sm_parts();
    const int ovh = p.fixed_overhead_num_blocks();
    int total_num_blocks = 0;
    for (int i = 0; i < p.batch_size; ++i) {
        const int s_k = (topk_lengths[static_cast<size_t>(i)] == 0)
                            ? 1
                            : topk_lengths[static_cast<size_t>(i)];
        const int n_blk = ((s_k - 1) / p.block_size_topk) + 1;
        total_num_blocks += n_blk + ovh;
    }
    const int payload = ((total_num_blocks + parts - 1) / parts) + ovh;

    int now_req = 0;
    int now_blk = 0;
    int now_spl = 0;
    int cum_splits = 0;
    out_num_splits[0] = 0;
    int used_parts = 0;
    for (int i = 0; i < parts && now_req < p.batch_size; ++i) {
        DecodingSchedMeta m{};
        m.begin_req_idx = now_req;
        m.begin_block_idx = now_blk;
        m.begin_split_idx = now_spl;
        m.is_first_req_splitted = (now_blk != 0) ? 1 : 0;

        int rem = payload;
        while (now_req < p.batch_size) {
            const int s_k = (topk_lengths[static_cast<size_t>(now_req)] == 0)
                                ? 1
                                : topk_lengths[static_cast<size_t>(now_req)];
            const int num_blk = ((s_k - 1) / p.block_size_topk) + 1;
            const int rem_blk = num_blk - now_blk;
            if (rem >= rem_blk + ovh) {
                cum_splits += now_spl + 1;
                out_num_splits[static_cast<size_t>(now_req + 1)] = cum_splits;
                rem -= rem_blk + ovh;
                ++now_req;
                now_blk = 0;
                now_spl = 0;
            } else {
                if (rem - ovh > 0) {
                    now_blk += rem - ovh;
                    ++now_spl;
                }
                break;
            }
        }
        const int end_req = (now_blk > 0) ? now_req : (now_req - 1);
        const int end_s_k = (topk_lengths[static_cast<size_t>(end_req)] == 0)
                                ? 1
                                : topk_lengths[static_cast<size_t>(end_req)];
        const int end_total_blk = ((end_s_k - 1) / p.block_size_topk) + 1;
        m.end_req_idx = end_req;
        m.end_block_idx = (now_blk > 0) ? now_blk : end_total_blk;
        m.is_last_req_splitted = (m.end_block_idx != end_total_blk) ? 1 : 0;
        if (m.begin_req_idx == m.end_req_idx) {
            const int both = (m.is_first_req_splitted || m.is_last_req_splitted) ? 1 : 0;
            m.is_first_req_splitted = both;
            m.is_last_req_splitted = both;
        }
        out_meta[static_cast<size_t>(used_parts++)] = m;
    }
    return used_parts;
}
#endif

struct LinearAttnChunkConfig {
    int bt{64};
    int bc{16};
    int bk{32};
    int bv{32};
    int stages{1};    // Single-stage default per FLA gfx11 note
    int num_waves{2}; // Wave32 safe default (avoids #2219 tail corruption)
    int elem_bytes{2};

    [[nodiscard]] STRATA_W5_HD constexpr int sub_chunk_lds_bytes() const noexcept {
        return 2 * bc * bk * elem_bytes * stages + 3 * bc * bc * static_cast<int>(sizeof(float));
    }

    [[nodiscard]] STRATA_W5_HD constexpr int wy_lds_bytes() const noexcept {
        const int half = bt / 2;
        return 2 * half * bk * elem_bytes * stages + 3 * half * half * elem_bytes;
    }

    [[nodiscard]] STRATA_W5_HD constexpr int state_h_lds_bytes() const noexcept {
        return (bt * bk + bt * bv) * elem_bytes * stages;
    }

    [[nodiscard]] STRATA_W5_HD constexpr int state_h_vgpr_per_thread() const noexcept {
        return static_cast<int>(ceil_div_u32(
            static_cast<uint32_t>(bk * bv),
            static_cast<uint32_t>(num_waves) * kWaveSize));
    }

    [[nodiscard]] STRATA_W5_HD constexpr bool fits_gfx1101() const noexcept {
        const int m1 = (sub_chunk_lds_bytes() > wy_lds_bytes()) ? sub_chunk_lds_bytes() : wy_lds_bytes();
        const int max_lds = (m1 > state_h_lds_bytes()) ? m1 : state_h_lds_bytes();
        return max_lds <= static_cast<int>(kLdsPerWGBytes) && state_h_vgpr_per_thread() <= 32;
    }
};

[[nodiscard]] STRATA_W5_HD inline float safe_exp2_decay(
    float g_last_log2,
    float g_tok_log2,
    bool token_valid) noexcept {
    if (!token_valid) return 0.0f;
    const float diff = g_last_log2 - g_tok_log2;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::exp2f(diff);
#else
    return std::exp2(diff);
#endif
}

// ============================================================================
// Compile-Time Invariants (RX 7800 XT gfx1101 + Zen 5)
// ============================================================================
static_assert(kNumCUs == 60u && kNumWGPs == 30u && kWaveSize == 32u);
static_assert(kLdsPerWGBytes == 65536u && kLdsPerWGPBytes == 131072u);
static_assert(Zen5VnniBudget::kHasVpdpbusd && !Zen5VnniBudget::kHasVpdpbssd);
static_assert(waves_per_simd_from_vgpr_gfx1101(kTargetMaxVgpr) == 16u);
static_assert(workgroups_per_cu_from_lds_gfx1101(64512u) == 1u);
static_assert(workgroups_per_cu_from_lds_gfx1101(32256u) == 2u);
static_assert(swizzled_fp16_lds_offset(3u, 5u, 16u) == 3u * 16u + 5u);
static_assert(select_wgm_navi32(16u, 16u) == 8u);
static_assert(select_streamk_reduction_60cu(12u, 64u) == ReductionMode::Parallel);
static_assert(MlaAbsorbedTileConfig{}.fits_gfx1101());
static_assert(LinearAttnChunkConfig{64, 16, 32, 32, 1, 2, 2}.fits_gfx1101());
static_assert(LinearAttnChunkConfig{32, 16, 32, 32, 1, 2, 2}.fits_gfx1101());
static_assert(compute_capture_buckets(16u, true).count == 4u);

} // namespace strata::gfx1101::ext_wave5
