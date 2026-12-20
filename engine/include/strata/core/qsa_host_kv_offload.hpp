// include/strata/core/qsa_host_kv_offload.hpp - Opt-in QSA Host-RAM KV Offload
// contract: 3.19 MiB shared double-buffered VRAM scratch estimator (2 x 513 blocks),
// ascending cell-ID to compact local-slot deduplicator/remapper (`compact_selected_blocks`),
// PCIe 4.0 x16 DMA latency/bandwidth estimator (0.67 ms/tok K8V4 at 25 GB/s), and
// 512K/1M 32 GB RAM 0-SSD safety verifier.
//
// Strictly opt-in via STRATA_QSA_HOST_KV_OFFLOAD=1 (default OFF, Delta-KLD = 0.0 when off;
// byte-exact block gather also preserves Delta-KLD = 0.0 when on).
// Pure C++17 header-only implementation (no CUDA/HIP/OS headers required).
#pragma once
#ifndef STRATA_CORE_QSA_HOST_KV_OFFLOAD_HPP
#define STRATA_CORE_QSA_HOST_KV_OFFLOAD_HPP

#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

/// q4_lite (Qwen4-35B-A3B) QSA geometry & Host-KV offload structural constants.
inline constexpr uint64_t qsa_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

inline constexpr uint64_t qsa_sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (a == 0ULL || b == 0ULL) return 0ULL;
    return (a > kMax / b) ? kMax : (a * b);
}

inline constexpr int kQsaHostKvQ4LiteQsaLayers   = 10;    ///< 10 QSA layers (30 GDN + 10 QSA)
inline constexpr int kQsaHostKvQ4LiteKvHeads     = 2;     ///< 2 KV heads per QSA layer
inline constexpr int kQsaHostKvQ4LiteHeadDim     = 256;   ///< 256 head dimension
inline constexpr int kQsaHostKvIdxBlock          = 4;     ///< 4 tokens per QSA indexer block
inline constexpr int kQsaHostKvDefaultTopK       = 2048;  ///< Stock QSA top-k selected tokens
inline constexpr int kQsaHostKvTailBlocks        = 1;     ///< +1 partial/current tail block
inline constexpr int kQsaHostKvMaxBlocksPerLayer = (kQsaHostKvDefaultTopK / kQsaHostKvIdxBlock) + kQsaHostKvTailBlocks;  // 513
inline constexpr int kQsaHostKvScratchBuffers    = 2;     ///< Shared double-buffered (ping/pong) VRAM scratch

/// Verified KV quantization bytes per cell for q4_lite (2 KV heads, head_dim = 256).
inline constexpr uint64_t kQsaHostKvK8V4BytesPerCell       = 816ULL;   ///< 408 B/(tok*head) * 2H
inline constexpr uint64_t kQsaHostKvInt8BytesPerCell       = 1056ULL;  ///< 528 B/(tok*head) * 2H
inline constexpr uint64_t kQsaHostKvOctaveK3V4BytesPerCell = 496ULL;   ///< 248 B/(tok*head) * 2H
inline constexpr uint64_t kQsaHostKvFp16BytesPerCell       = 2048ULL;  ///< 1024 B/(tok*head) * 2H

/// PCIe 4.0 x16 sustained H2D DMA reference bandwidth & 32 GiB host RAM constants.
inline constexpr double   kQsaHostKvPcie4x16Gbps        = 25.0;  ///< 25 GB/s sustained PCIe 4.0 x16 DMA
inline constexpr uint64_t kQsaHostKvGiB                 = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kQsaHostKvMiB                 = 1024ULL * 1024ULL;
inline constexpr uint64_t kQsaHostKvDefaultHostRamBytes = 32ULL * kQsaHostKvGiB;      ///< 32 GiB system RAM
inline constexpr uint64_t kQsaHostKvDefaultOsReserve    = 6656ULL * kQsaHostKvMiB;    ///< 6.5 GiB OS reserve (25.5 GiB usable)
inline constexpr uint64_t kQsaHostKvDefaultHostWeights  = 12ULL * kQsaHostKvGiB;      ///< 12 GiB cold MoE experts + runtime
inline constexpr uint64_t kQsaHostKvWddmPinnedCapBytes  = 12ULL * kQsaHostKvGiB;      ///< 12 GiB WDDM pinned ceiling
inline constexpr uint64_t kQsaHostKvRx7800XtSafeVram    = strata::common::kWin11WddmVramCapMiB * kQsaHostKvMiB;   ///< 14.5 GiB RX 7800 XT safe cap
inline constexpr int64_t  kQsaHostKvContext512K         = 524288;
inline constexpr int64_t  kQsaHostKvContext1M           = 1048576;

/// Supported KV cache quantization formats for Host-RAM offload.
enum class QsaHostKvFormat : uint8_t {
    K8V4       = 0,  ///< K int8 + V q4_0: 408 B/(tok*head) -> 816 B/cell (2H, HD=256)
    Int8       = 1,  ///< K+V int8:        528 B/(tok*head) -> 1056 B/cell (2H, HD=256)
    OctaveK3V4 = 2,  ///< ROCm Octave:     248 B/(tok*head) -> 496 B/cell (2H, HD=256)
    Fp16       = 3,  ///< K+V fp16:       1024 B/(tok*head) -> 2048 B/cell (2H, HD=256)
};

/// Geometry-aware bytes per KV cell (K+V across all `n_kv_heads` for a single token).
inline constexpr uint64_t qsa_host_kv_bytes_per_cell(
        QsaHostKvFormat fmt,
        int n_kv_heads = kQsaHostKvQ4LiteKvHeads,
        int head_dim = kQsaHostKvQ4LiteHeadDim) noexcept {
    if (n_kv_heads <= 0 || head_dim <= 0) return 0ULL;
    const uint64_t nh = static_cast<uint64_t>(n_kv_heads);
    const uint64_t hd = static_cast<uint64_t>(head_dim);
    switch (fmt) {
        case QsaHostKvFormat::K8V4: {
            const uint64_t k_groups = (hd + 63ULL) / 64ULL;
            const uint64_t v_groups = (hd + 31ULL) / 32ULL;
            const uint64_t k_bytes = qsa_sat_add_u64(hd, qsa_sat_mul_u64(k_groups, 2ULL));
            const uint64_t v_bytes = qsa_sat_mul_u64(v_groups, 18ULL);
            return qsa_sat_mul_u64(nh, qsa_sat_add_u64(k_bytes, v_bytes));
        }
        case QsaHostKvFormat::Int8: {
            const uint64_t k_groups = (hd + 63ULL) / 64ULL;
            const uint64_t q8_per_plane = qsa_sat_add_u64(hd, qsa_sat_mul_u64(k_groups, 2ULL));
            return qsa_sat_mul_u64(nh, qsa_sat_mul_u64(q8_per_plane, 2ULL));
        }
        case QsaHostKvFormat::OctaveK3V4: {
            const uint64_t octave_bytes = qsa_sat_mul_u64(248ULL, hd) / 256ULL;
            return qsa_sat_mul_u64(nh, octave_bytes);
        }
        case QsaHostKvFormat::Fp16: {
            return qsa_sat_mul_u64(nh, qsa_sat_mul_u64(hd, 4ULL));
        }
    }
    return 0ULL;
}

/// Strictly opt-in runtime gate for `STRATA_QSA_HOST_KV_OFFLOAD=1` (default OFF, Delta-KLD = 0.0 when off).
/// Pass an explicit env string in unit tests, or nullptr to read `STRATA_QSA_HOST_KV_OFFLOAD`.
inline bool qsa_host_kv_offload_env_enabled(const char* env_override = nullptr) noexcept {
    if (env_override != nullptr) {
        return strata::common::is_exact_one(env_override);
    }
    return strata::common::is_exact_one(
        strata::common::default_env_lookup("STRATA_QSA_HOST_KV_OFFLOAD"));
}

/// Dynamic runtime toggle for attention-score-driven dynamic KV hot/cold demotion (never cached).
inline bool qsa_host_kv_dynamic_demotion_enabled(const char* env_override = nullptr) noexcept {
    auto env_truthy = [](const char* raw) noexcept -> bool {
        if (!raw || raw[0] == '\0') return false;
        return std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
               std::strcmp(raw, "TRUE") == 0 || std::strcmp(raw, "on") == 0 ||
               std::strcmp(raw, "ON") == 0 || std::strcmp(raw, "yes") == 0 ||
               std::strcmp(raw, "YES") == 0;
    };
    if (env_truthy(strata::common::default_env_lookup("STRATA_KV_FP8")) ||
        env_truthy(strata::common::default_env_lookup("STRATA_HC_Q8")) ||
        env_truthy(strata::common::default_env_lookup("STRATA_ALLOW_SSD_KV_SPILL"))) {
        return false;
    }
    if (env_override != nullptr) {
        return strata::common::is_exact_one(env_override);
    }
    return strata::common::is_exact_one(
        strata::common::default_env_lookup("STRATA_KV_DYNAMIC_DEMOTION"));
}

/// Runtime configuration for QSA Host-RAM KV offload.
struct QsaHostKvOffloadConfig {
    bool enabled = false;                                  ///< Default OFF: zero extra scratch, stock VRAM KV untouched (Delta-KLD = 0.0)
    bool double_buffered = true;                           ///< Use 2 shared scratch buffers (ping/pong) for async DMA overlap
    int max_blocks_per_layer = kQsaHostKvMaxBlocksPerLayer;  ///< 513 blocks (512 top-k + 1 tail)
    double pcie_bandwidth_gbps = kQsaHostKvPcie4x16Gbps;   ///< PCIe 4.0 x16 sustained H2D bandwidth (GB/s)
    bool pin_host_kv = false;                              ///< Non-pinned Host RAM by default (WDDM safe)
};

/// Resolve effective runtime configuration from CLI flag and `STRATA_QSA_HOST_KV_OFFLOAD` env gate.
inline QsaHostKvOffloadConfig qsa_host_kv_offload_resolve_config(
        bool cli_flag = false,
        const char* env_override = nullptr,
        bool double_buffered = true,
        int max_blocks_per_layer = kQsaHostKvMaxBlocksPerLayer,
        double pcie_bandwidth_gbps = kQsaHostKvPcie4x16Gbps,
        bool pin_host_kv = false) noexcept {
    QsaHostKvOffloadConfig cfg;
    cfg.enabled = (cli_flag || qsa_host_kv_offload_env_enabled(env_override));
    cfg.double_buffered = double_buffered;
    cfg.max_blocks_per_layer = (max_blocks_per_layer > 0) ? max_blocks_per_layer : kQsaHostKvMaxBlocksPerLayer;
    cfg.pcie_bandwidth_gbps = (std::isfinite(pcie_bandwidth_gbps) && pcie_bandwidth_gbps > 0.0)
                                  ? pcie_bandwidth_gbps
                                  : kQsaHostKvPcie4x16Gbps;
    cfg.pin_host_kv = pin_host_kv;
    return cfg;
}

/// Expected Delta-KLD for QSA Host-RAM KV offload.
/// Both OFF (untouched stock VRAM path) and ON (bit-exact host-to-scratch block gather) have Delta-KLD = 0.0.
inline constexpr double qsa_host_kv_offload_expected_delta_kld(const QsaHostKvOffloadConfig&) noexcept {
    return strata::common::kDefaultOptInDeltaKld;
}

// ============================================================================
// 1. Shared Double-Buffered VRAM Scratch Estimator (3.19 MiB = 2 x 513 blocks)
// ============================================================================

struct QsaHostKvScratchSpec {
    int n_qsa_layers = kQsaHostKvQ4LiteQsaLayers;
    int n_kv_heads = kQsaHostKvQ4LiteKvHeads;
    int head_dim = kQsaHostKvQ4LiteHeadDim;
    int idx_block = kQsaHostKvIdxBlock;
    int top_k = kQsaHostKvDefaultTopK;
    int tail_blocks = kQsaHostKvTailBlocks;
    int num_buffers = kQsaHostKvScratchBuffers;  ///< 2 for double-buffered shared scratch
    QsaHostKvFormat kv_format = QsaHostKvFormat::K8V4;
    uint64_t bytes_per_cell_override = 0;        ///< Optional explicit bytes/cell override (0 = compute from format)
};

struct QsaHostKvScratchEstimate {
    uint64_t max_blocks_per_buffer = 0;  ///< e.g. 513 blocks
    uint64_t num_buffers = 0;            ///< e.g. 2 (ping/pong)
    uint64_t total_blocks = 0;           ///< e.g. 1026 blocks
    uint64_t bytes_per_cell = 0;         ///< e.g. 816 B (K8V4, 2H, HD=256)
    uint64_t bytes_per_block = 0;        ///< e.g. 3264 B (4 * 816)
    uint64_t per_buffer_bytes = 0;       ///< e.g. 1,674,432 B (1.597 MiB)
    uint64_t total_bytes = 0;            ///< e.g. 3,348,864 B (3.194 MiB)
    double per_buffer_mib = 0.0;
    double total_mib = 0.0;
    bool shared_across_layers = true;    ///< Shared pool across all QSA layers (not multiplied by n_qsa_layers)
};

/// Estimate shared double-buffered VRAM scratch size for QSA host-offloaded KV.
/// Returns all-zero estimate when `enabled == false` (zero extra VRAM when off).
inline QsaHostKvScratchEstimate estimate_qsa_host_kv_vram_scratch(
        const QsaHostKvScratchSpec& spec,
        bool enabled = true) noexcept {
    QsaHostKvScratchEstimate est;
    if (!enabled) return est;
    if (spec.n_qsa_layers <= 0 || spec.idx_block <= 0 || spec.top_k <= 0 ||
        spec.tail_blocks < 0 || spec.num_buffers <= 0) {
        return est;
    }

    const uint64_t bpc = (spec.bytes_per_cell_override > 0ULL)
                             ? spec.bytes_per_cell_override
                             : qsa_host_kv_bytes_per_cell(spec.kv_format, spec.n_kv_heads, spec.head_dim);
    if (bpc == 0ULL) return est;

    const uint64_t blk_tok = static_cast<uint64_t>(spec.idx_block);
    const uint64_t top_k_blocks = (static_cast<uint64_t>(spec.top_k) + blk_tok - 1ULL) / blk_tok;
    const uint64_t blocks_per_buf = top_k_blocks + static_cast<uint64_t>(spec.tail_blocks);
    const uint64_t n_buf = static_cast<uint64_t>(spec.num_buffers);

    est.max_blocks_per_buffer = blocks_per_buf;
    est.num_buffers = n_buf;
    est.total_blocks = qsa_sat_mul_u64(blocks_per_buf, n_buf);
    est.bytes_per_cell = bpc;
    est.bytes_per_block = qsa_sat_mul_u64(blk_tok, bpc);
    est.per_buffer_bytes = qsa_sat_mul_u64(blocks_per_buf, est.bytes_per_block);
    est.total_bytes = qsa_sat_mul_u64(n_buf, est.per_buffer_bytes);
    est.per_buffer_mib = static_cast<double>(est.per_buffer_bytes) / static_cast<double>(kQsaHostKvMiB);
    est.total_mib = static_cast<double>(est.total_bytes) / static_cast<double>(kQsaHostKvMiB);
    est.shared_across_layers = true;
    return est;
}

// ============================================================================
// 2. Ascending Cell-ID -> Compact Local-Slot Deduplicator / Remapper
// ============================================================================

/// Contiguous run of host blocks mapped to a contiguous slice of local scratch slots for coalesced DMA.
struct QsaHostKvDmaRun {
    int32_t host_block_start = 0;   ///< First block ID in Host-RAM KV cache
    int32_t local_slot_start = 0;   ///< First destination slot in VRAM scratch buffer
    int32_t block_count = 0;        ///< Number of consecutive blocks in this DMA transfer
};

/// Result of deduplicating selected cell IDs into unique ascending host blocks and remapping to local slots.
struct CompactSelectedBlocksResult {
    std::vector<int32_t> unique_block_ids;  ///< Strictly ascending deduplicated host block IDs (size <= max_blocks)
    std::vector<int32_t> remapped_cells;    ///< Compact local cell ID per input cell (`local_slot * idx_block + off`, or -1)
    std::vector<QsaHostKvDmaRun> dma_runs;  ///< Coalesced contiguous host-block DMA runs
    int32_t valid_cell_count = 0;           ///< Number of valid input cells remapped into scratch
    int32_t invalid_cell_count = 0;         ///< Number of negative / out-of-range input cells
    int32_t dropped_overflow_cells = 0;     ///< Number of valid cells dropped due to `max_blocks` cap
    int32_t total_unique_blocks_seen = 0;   ///< Total unique blocks before `max_blocks` cap
    bool input_was_ascending = true;        ///< True if valid input cell IDs were already non-decreasing
    bool overflowed = false;                ///< True if `total_unique_blocks_seen > max_blocks`
};

/// Deduplicate selected cell IDs into strictly ascending unique host block IDs and remap every valid
/// cell ID to its compact local scratch cell ID (`local_slot * idx_block + (cell_id % idx_block)`).
///
/// Fast path: when valid input cell IDs are already non-decreasing (standard QSA ascending output),
/// runs in O(N) without sorting. Unsorted or duplicate inputs are handled deterministically so
/// `unique_block_ids` is always strictly ascending and every valid cell satisfies:
///   `unique_block_ids[local_cell / idx_block] * idx_block + (local_cell % idx_block) == orig_cell`.
///
/// @param selected_cells Input cell IDs (negative entries are treated as sentinel/padding -> remapped to -1).
/// @param idx_block      Tokens per QSA block (default 4).
/// @param max_blocks     Maximum local scratch slots (default 513; 0 = unlimited).
/// @param max_cells      Optional upper bound on valid cell IDs (0 = no upper bound).
inline CompactSelectedBlocksResult compact_selected_blocks(
        const std::vector<int32_t>& selected_cells,
        int idx_block = kQsaHostKvIdxBlock,
        int max_blocks = kQsaHostKvMaxBlocksPerLayer,
        int32_t max_cells = 0) {
    CompactSelectedBlocksResult out;
    out.remapped_cells.assign(selected_cells.size(), -1);
    if (selected_cells.empty() || idx_block <= 0) {
        return out;
    }

    // Single pass to check monotonicity of valid cells and count invalid cells.
    bool ascending = true;
    int32_t prev_valid_cell = -1;
    for (int32_t cell : selected_cells) {
        if (cell < 0 || (max_cells > 0 && cell >= max_cells)) {
            ++out.invalid_cell_count;
            continue;
        }
        if (prev_valid_cell >= 0 && cell < prev_valid_cell) {
            ascending = false;
        }
        prev_valid_cell = cell;
    }
    out.input_was_ascending = ascending;

    const size_t cap = (max_blocks > 0) ? static_cast<size_t>(max_blocks) : std::numeric_limits<size_t>::max();

    if (ascending) {
        // O(N) single-pass deduplication & remapping for ascending cell IDs.
        out.unique_block_ids.reserve((std::min)(
            selected_cells.size(),
            (max_blocks > 0) ? static_cast<size_t>(max_blocks) : selected_cells.size()));

        int32_t last_block = -1;
        int32_t unique_seen = 0;

        for (size_t i = 0; i < selected_cells.size(); ++i) {
            const int32_t cell = selected_cells[i];
            if (cell < 0 || (max_cells > 0 && cell >= max_cells)) {
                continue;
            }
            const int32_t blk = cell / idx_block;
            const int32_t off = cell % idx_block;

            if (blk != last_block) {
                last_block = blk;
                ++unique_seen;
                if (out.unique_block_ids.size() < cap) {
                    out.unique_block_ids.push_back(blk);
                } else {
                    out.overflowed = true;
                }
            }

            if (!out.unique_block_ids.empty() && out.unique_block_ids.back() == blk) {
                const size_t local_slot_sz = out.unique_block_ids.size() - 1;
                const int32_t max_slot = ((std::numeric_limits<int32_t>::max)() - off) / idx_block;
                if (local_slot_sz <= static_cast<size_t>(max_slot)) {
                    out.remapped_cells[i] = static_cast<int32_t>(local_slot_sz) * idx_block + off;
                    ++out.valid_cell_count;
                } else {
                    out.overflowed = true;
                    ++out.dropped_overflow_cells;
                }
            } else {
                ++out.dropped_overflow_cells;
            }
        }
        out.total_unique_blocks_seen = unique_seen;
    } else {
        // General path for unsorted cell IDs: collect, sort, deduplicate unique blocks, then binary-search remap.
        std::vector<int32_t> blocks;
        blocks.reserve(selected_cells.size());
        for (int32_t cell : selected_cells) {
            if (cell < 0 || (max_cells > 0 && cell >= max_cells)) continue;
            blocks.push_back(cell / idx_block);
        }
        std::sort(blocks.begin(), blocks.end());
        blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());

        out.total_unique_blocks_seen = (blocks.size() > static_cast<size_t>((std::numeric_limits<int32_t>::max)()))
            ? (std::numeric_limits<int32_t>::max)()
            : static_cast<int32_t>(blocks.size());
        if (blocks.size() > cap) {
            out.overflowed = true;
            blocks.resize(cap);
        }
        out.unique_block_ids = std::move(blocks);

        for (size_t i = 0; i < selected_cells.size(); ++i) {
            const int32_t cell = selected_cells[i];
            if (cell < 0 || (max_cells > 0 && cell >= max_cells)) continue;
            const int32_t blk = cell / idx_block;
            const int32_t off = cell % idx_block;
            auto it = std::lower_bound(out.unique_block_ids.begin(), out.unique_block_ids.end(), blk);
            if (it != out.unique_block_ids.end() && *it == blk) {
                const size_t local_slot_sz = static_cast<size_t>(it - out.unique_block_ids.begin());
                const int32_t max_slot = ((std::numeric_limits<int32_t>::max)() - off) / idx_block;
                if (local_slot_sz <= static_cast<size_t>(max_slot)) {
                    out.remapped_cells[i] = static_cast<int32_t>(local_slot_sz) * idx_block + off;
                    ++out.valid_cell_count;
                } else {
                    out.overflowed = true;
                    ++out.dropped_overflow_cells;
                }
            } else {
                ++out.dropped_overflow_cells;
            }
        }
    }

    // Coalesce strictly ascending unique_block_ids into contiguous host DMA runs.
    if (!out.unique_block_ids.empty()) {
        QsaHostKvDmaRun run;
        run.host_block_start = out.unique_block_ids[0];
        run.local_slot_start = 0;
        run.block_count = 1;
        for (size_t s = 1; s < out.unique_block_ids.size(); ++s) {
            if (out.unique_block_ids[s] == run.host_block_start + run.block_count) {
                ++run.block_count;
            } else {
                out.dma_runs.push_back(run);
                run.host_block_start = out.unique_block_ids[s];
                run.local_slot_start = static_cast<int32_t>(s);
                run.block_count = 1;
            }
        }
        out.dma_runs.push_back(run);
    }

    return out;
}

// ============================================================================
// 3. PCIe 4.0 x16 DMA Latency / Bandwidth Estimator (0.67 ms/tok K8V4 @ 25 GB/s)
// ============================================================================

struct QsaHostKvDmaSpec {
    int n_qsa_layers = kQsaHostKvQ4LiteQsaLayers;
    uint64_t blocks_per_layer = static_cast<uint64_t>(kQsaHostKvMaxBlocksPerLayer);  ///< 513 blocks worst-case
    int idx_block = kQsaHostKvIdxBlock;
    int n_kv_heads = kQsaHostKvQ4LiteKvHeads;
    int head_dim = kQsaHostKvQ4LiteHeadDim;
    QsaHostKvFormat kv_format = QsaHostKvFormat::K8V4;
    uint64_t bytes_per_cell_override = 0;
    double pcie_bandwidth_gbps = kQsaHostKvPcie4x16Gbps;  ///< 25.0 GB/s (decimal 10^9 B/s)
    double per_layer_launch_overhead_us = 0.0;           ///< Optional DMA launch latency per QSA layer (us)
    double double_buffer_overlap_ratio = 0.0;            ///< Fraction [0.0, 1.0] hidden behind compute/GDN
};

struct QsaHostKvDmaEstimate {
    uint64_t bytes_per_layer = 0;        ///< e.g. 1,674,432 B (513 * 4 * 816)
    uint64_t bytes_per_token = 0;        ///< e.g. 16,744,320 B (10 QSA layers)
    double mib_per_layer = 0.0;          ///< e.g. 1.597 MiB
    double mib_per_token = 0.0;          ///< e.g. 15.969 MiB
    double raw_dma_ms_per_layer = 0.0;   ///< e.g. 0.06698 ms @ 25 GB/s
    double raw_dma_ms_per_token = 0.0;   ///< e.g. 0.66977 ms (~0.67 ms/tok) @ 25 GB/s
    double effective_dma_ms_per_token = 0.0;
    double dma_ceiling_tok_per_sec = 0.0;
};

/// Estimate per-token PCIe H2D DMA transfer size, latency, and throughput ceiling.
/// Returns all-zero estimate when `enabled == false`.
inline QsaHostKvDmaEstimate estimate_qsa_host_kv_dma(
        const QsaHostKvDmaSpec& spec,
        bool enabled = true) noexcept {
    QsaHostKvDmaEstimate est;
    if (!enabled) return est;
    if (spec.n_qsa_layers <= 0 || spec.blocks_per_layer == 0ULL || spec.idx_block <= 0 ||
        !std::isfinite(spec.pcie_bandwidth_gbps) || spec.pcie_bandwidth_gbps <= 0.0) {
        return est;
    }

    const uint64_t bpc = (spec.bytes_per_cell_override > 0ULL)
                             ? spec.bytes_per_cell_override
                             : qsa_host_kv_bytes_per_cell(spec.kv_format, spec.n_kv_heads, spec.head_dim);
    if (bpc == 0ULL) return est;

    const uint64_t blk_bytes = qsa_sat_mul_u64(static_cast<uint64_t>(spec.idx_block), bpc);
    est.bytes_per_layer = qsa_sat_mul_u64(spec.blocks_per_layer, blk_bytes);
    est.bytes_per_token = qsa_sat_mul_u64(est.bytes_per_layer, static_cast<uint64_t>(spec.n_qsa_layers));
    est.mib_per_layer = static_cast<double>(est.bytes_per_layer) / static_cast<double>(kQsaHostKvMiB);
    est.mib_per_token = static_cast<double>(est.bytes_per_token) / static_cast<double>(kQsaHostKvMiB);

    // Decimal GB/s = 1e9 bytes/sec -> bytes / (GB/s * 1e6) = milliseconds
    const double bytes_per_ms = spec.pcie_bandwidth_gbps * 1.0e6;
    if (!std::isfinite(bytes_per_ms) || bytes_per_ms <= 0.0) {
        return est;
    }
    est.raw_dma_ms_per_layer = static_cast<double>(est.bytes_per_layer) / bytes_per_ms;
    est.raw_dma_ms_per_token = static_cast<double>(est.bytes_per_token) / bytes_per_ms;
    if (!std::isfinite(est.raw_dma_ms_per_layer)) est.raw_dma_ms_per_layer = 0.0;
    if (!std::isfinite(est.raw_dma_ms_per_token)) est.raw_dma_ms_per_token = 0.0;

    const double overlap = std::clamp(
        std::isfinite(spec.double_buffer_overlap_ratio) ? spec.double_buffer_overlap_ratio : 0.0,
        0.0, 1.0);
    const double raw_launch_ms = (std::isfinite(spec.per_layer_launch_overhead_us) && spec.per_layer_launch_overhead_us > 0.0)
                                     ? (spec.per_layer_launch_overhead_us * static_cast<double>(spec.n_qsa_layers) * 1.0e-3)
                                     : 0.0;
    const double launch_ms = std::isfinite(raw_launch_ms) ? raw_launch_ms : 0.0;
    const double eff_ms = est.raw_dma_ms_per_token * (1.0 - overlap) + launch_ms;
    est.effective_dma_ms_per_token = std::isfinite(eff_ms) ? eff_ms : 0.0;
    if (std::isfinite(est.effective_dma_ms_per_token) && est.effective_dma_ms_per_token > 0.0) {
        const double ceil_tps = 1000.0 / est.effective_dma_ms_per_token;
        est.dma_ceiling_tok_per_sec = std::isfinite(ceil_tps) ? ceil_tps : 0.0;
    }
    return est;
}

/// Required PCIe bandwidth (GB/s) to sustain `target_tok_per_sec` decode throughput.
inline double qsa_host_kv_required_pcie_gbps(
        const QsaHostKvDmaEstimate& dma,
        double target_tok_per_sec) noexcept {
    if (dma.bytes_per_token == 0ULL || !std::isfinite(target_tok_per_sec) || target_tok_per_sec <= 0.0) {
        return 0.0;
    }
    return (static_cast<double>(dma.bytes_per_token) * target_tok_per_sec) / 1.0e9;
}

// ============================================================================
// 4. 512K / 1M 32 GB RAM 0-SSD Safety Verifier
// ============================================================================

struct QsaHostKvSafetySpec {
    int64_t context_tokens = kQsaHostKvContext512K;
    int n_qsa_layers = kQsaHostKvQ4LiteQsaLayers;
    int n_kv_heads = kQsaHostKvQ4LiteKvHeads;
    int head_dim = kQsaHostKvQ4LiteHeadDim;
    int idx_block = kQsaHostKvIdxBlock;
    int top_k = kQsaHostKvDefaultTopK;
    int tail_blocks = kQsaHostKvTailBlocks;
    int num_scratch_buffers = kQsaHostKvScratchBuffers;
    QsaHostKvFormat kv_format = QsaHostKvFormat::K8V4;
    uint64_t bytes_per_cell_override = 0;

    uint64_t host_ram_total_bytes = kQsaHostKvDefaultHostRamBytes;       ///< 32 GiB RAM
    uint64_t os_reserve_bytes = kQsaHostKvDefaultOsReserve;              ///< 6.5 GiB OS reserve
    uint64_t host_weights_and_runtime_bytes = kQsaHostKvDefaultHostWeights;  ///< Cold MoE experts + runtime
    uint64_t vram_free_bytes = kQsaHostKvRx7800XtSafeVram;               ///< Available VRAM budget
    uint64_t vram_reserve_bytes = 256ULL * kQsaHostKvMiB;                ///< Safety headroom in VRAM
    bool pin_host_kv = false;                                            ///< Non-pinned Host RAM (0 pinned cap pressure)
    uint64_t pinned_ram_cap_bytes = kQsaHostKvWddmPinnedCapBytes;        ///< 12 GiB WDDM pinned ceiling
};

struct QsaHostKvSafetyVerdict {
    bool zero_ssd_safe = false;          ///< True iff ssd_spill_bytes == 0 && vram_scratch_fits && pinned_cap_ok
    bool host_ram_fits = false;          ///< True iff os_reserve + host_weights + host_kv <= host_ram_total
    bool vram_scratch_fits = false;      ///< True iff shared VRAM scratch fits in (vram_free - vram_reserve)
    bool pinned_cap_ok = true;           ///< True iff !pin_host_kv || host_kv_bytes <= pinned_ram_cap_bytes
    uint64_t host_kv_bytes = 0;
    uint64_t host_ram_used_bytes = 0;
    uint64_t host_ram_headroom_bytes = 0;
    uint64_t ssd_spill_bytes = 0;        ///< 0 when 0-SSD safe; overflow bytes otherwise
    uint64_t vram_scratch_bytes = 0;     ///< 3.19 MiB for K8V4 2x513
    uint64_t vram_saved_bytes = 0;       ///< Full KV bytes moved out of VRAM minus scratch
    double host_kv_gib = 0.0;
    double host_ram_used_gib = 0.0;
    double host_ram_headroom_gib = 0.0;
    double ssd_spill_gib = 0.0;
    double vram_scratch_mib = 0.0;
    double vram_saved_gib = 0.0;
};

/// Preset specification for RX 7800 XT (16 GiB) + 32 GiB Host RAM at 512K context.
inline QsaHostKvSafetySpec qsa_host_kv_rx7800xt_32gb_512k_spec(
        QsaHostKvFormat fmt = QsaHostKvFormat::K8V4) noexcept {
    QsaHostKvSafetySpec spec;
    spec.context_tokens = kQsaHostKvContext512K;
    spec.kv_format = fmt;
    return spec;
}

/// Preset specification for RX 7800 XT (16 GiB) + 32 GiB Host RAM at 1M context.
inline QsaHostKvSafetySpec qsa_host_kv_rx7800xt_32gb_1m_spec(
        QsaHostKvFormat fmt = QsaHostKvFormat::K8V4) noexcept {
    QsaHostKvSafetySpec spec;
    spec.context_tokens = kQsaHostKvContext1M;
    spec.kv_format = fmt;
    return spec;
}

/// Verify whether QSA Host-RAM KV offload at `context_tokens` (512K / 1M) fits strictly within
/// 32 GiB Host RAM with 0 bytes of SSD spill (`ssd_spill_bytes == 0`) and fits the 3.19 MiB
/// shared double-buffered VRAM scratch within available VRAM.
inline QsaHostKvSafetyVerdict verify_qsa_host_kv_zero_ssd_safety(
        const QsaHostKvSafetySpec& spec,
        bool enabled = true) noexcept {
    QsaHostKvSafetyVerdict v;
    if (!enabled) {
        // Offload disabled: 0 host KV allocated, 0 scratch allocated, stock VRAM path untouched.
        constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
        v.host_ram_used_bytes = qsa_sat_add_u64(spec.os_reserve_bytes, spec.host_weights_and_runtime_bytes);
        v.host_ram_fits = (v.host_ram_used_bytes != kMaxU64) && (v.host_ram_used_bytes <= spec.host_ram_total_bytes);
        v.host_ram_headroom_bytes = v.host_ram_fits ? (spec.host_ram_total_bytes - v.host_ram_used_bytes) : 0ULL;
        v.ssd_spill_bytes = v.host_ram_fits
            ? 0ULL
            : ((v.host_ram_used_bytes == kMaxU64) ? kMaxU64 : (v.host_ram_used_bytes - spec.host_ram_total_bytes));
        v.vram_scratch_fits = true;
        v.pinned_cap_ok = true;
        v.zero_ssd_safe = v.host_ram_fits;
        v.host_ram_used_gib = static_cast<double>(v.host_ram_used_bytes) / static_cast<double>(kQsaHostKvGiB);
        v.host_ram_headroom_gib = static_cast<double>(v.host_ram_headroom_bytes) / static_cast<double>(kQsaHostKvGiB);
        v.ssd_spill_gib = static_cast<double>(v.ssd_spill_bytes) / static_cast<double>(kQsaHostKvGiB);
        return v;
    }

    if (spec.context_tokens <= 0 || spec.n_qsa_layers <= 0) {
        return v;
    }

    const uint64_t bpc = (spec.bytes_per_cell_override > 0ULL)
                             ? spec.bytes_per_cell_override
                             : qsa_host_kv_bytes_per_cell(spec.kv_format, spec.n_kv_heads, spec.head_dim);
    if (bpc == 0ULL) return v;

    QsaHostKvScratchSpec scratch_spec;
    scratch_spec.n_qsa_layers = spec.n_qsa_layers;
    scratch_spec.n_kv_heads = spec.n_kv_heads;
    scratch_spec.head_dim = spec.head_dim;
    scratch_spec.idx_block = spec.idx_block;
    scratch_spec.top_k = spec.top_k;
    scratch_spec.tail_blocks = spec.tail_blocks;
    scratch_spec.num_buffers = spec.num_scratch_buffers;
    scratch_spec.kv_format = spec.kv_format;
    scratch_spec.bytes_per_cell_override = spec.bytes_per_cell_override;

    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    const auto scratch = estimate_qsa_host_kv_vram_scratch(scratch_spec, true);
    if (scratch.total_bytes == 0ULL || scratch.total_bytes == kMaxU64) return v;

    v.host_kv_bytes = qsa_sat_mul_u64(
        qsa_sat_mul_u64(static_cast<uint64_t>(spec.context_tokens), static_cast<uint64_t>(spec.n_qsa_layers)),
        bpc);
    v.host_ram_used_bytes = qsa_sat_add_u64(
        qsa_sat_add_u64(spec.os_reserve_bytes, spec.host_weights_and_runtime_bytes),
        v.host_kv_bytes);
    v.host_ram_fits = (v.host_kv_bytes != kMaxU64) && (v.host_ram_used_bytes != kMaxU64) &&
                      (v.host_ram_used_bytes <= spec.host_ram_total_bytes);
    v.host_ram_headroom_bytes = v.host_ram_fits ? (spec.host_ram_total_bytes - v.host_ram_used_bytes) : 0ULL;
    v.ssd_spill_bytes = v.host_ram_fits
        ? 0ULL
        : ((v.host_kv_bytes == kMaxU64 || v.host_ram_used_bytes == kMaxU64) ? kMaxU64 : (v.host_ram_used_bytes - spec.host_ram_total_bytes));

    v.vram_scratch_bytes = scratch.total_bytes;
    v.vram_saved_bytes = (v.host_kv_bytes > v.vram_scratch_bytes)
                             ? (v.host_kv_bytes - v.vram_scratch_bytes)
                             : 0ULL;
    v.vram_scratch_fits = (spec.vram_free_bytes > spec.vram_reserve_bytes) &&
                          (v.vram_scratch_bytes <= (spec.vram_free_bytes - spec.vram_reserve_bytes));
    v.pinned_cap_ok = (!spec.pin_host_kv) || (v.host_kv_bytes <= spec.pinned_ram_cap_bytes);
    v.zero_ssd_safe = (v.ssd_spill_bytes == 0ULL) && v.host_ram_fits && v.vram_scratch_fits && v.pinned_cap_ok;

    v.host_kv_gib = static_cast<double>(v.host_kv_bytes) / static_cast<double>(kQsaHostKvGiB);
    v.host_ram_used_gib = static_cast<double>(v.host_ram_used_bytes) / static_cast<double>(kQsaHostKvGiB);
    v.host_ram_headroom_gib = static_cast<double>(v.host_ram_headroom_bytes) / static_cast<double>(kQsaHostKvGiB);
    v.ssd_spill_gib = static_cast<double>(v.ssd_spill_bytes) / static_cast<double>(kQsaHostKvGiB);
    v.vram_scratch_mib = scratch.total_mib;
    v.vram_saved_gib = static_cast<double>(v.vram_saved_bytes) / static_cast<double>(kQsaHostKvGiB);
    return v;
}


// ============================================================================
// 5. Dynamic Hot/Cold VRAM <-> Host-RAM Split Planner (15360 MiB & <=52 MiB MALL)
// ============================================================================

struct QsaDynamicHotColdBudget {
    uint64_t total_blocks = 0;
    uint64_t pinned_hot_blocks = 0;      ///< Sink + needle + local-window blocks pinned in VRAM
    uint64_t dynamic_hot_blocks = 0;     ///< Attention-score-promoted hot blocks in VRAM
    uint64_t cold_host_ram_blocks = 0;   ///< Demoted cold blocks in Host RAM (0-SSD)
    uint64_t hot_vram_bytes = 0;
    uint64_t cold_host_ram_bytes = 0;
    uint64_t mall_pinned_bytes = 0;
    bool within_display_cap = true;      ///< hot_vram_bytes <= 15360 MiB (budget must already exclude base_vram_bytes)
    bool within_mall_pin_cap = true;     ///< mall_pinned_bytes <= 52 MiB
    bool zero_leak_accounting = true;    ///< pinned_hot + dynamic_hot + cold_host_ram == total_blocks
};

inline QsaDynamicHotColdBudget plan_qsa_dynamic_hot_cold_split(
        uint64_t total_blocks,
        uint64_t sink_blocks,
        uint64_t needle_blocks,
        uint64_t local_window_blocks,
        uint64_t bytes_per_block,
        uint64_t hot_vram_budget_bytes,
        uint64_t mall_pin_cap_bytes = 52ULL * kQsaHostKvMiB) noexcept {
    QsaDynamicHotColdBudget out;
    out.total_blocks = total_blocks;
    if (total_blocks == 0ULL || bytes_per_block == 0ULL) {
        out.zero_leak_accounting = (total_blocks == 0ULL);
        return out;
    }

    // RX 7800 XT display cap hard ceiling: 15360 MiB.
    constexpr uint64_t kRx7800XtDisplayCapBytes = 15360ULL * kQsaHostKvMiB;
    const uint64_t capped_vram_budget = (std::min)(hot_vram_budget_bytes, kRx7800XtDisplayCapBytes);
    const uint64_t max_hot_blocks = capped_vram_budget / bytes_per_block;

    const uint64_t desired_pinned = qsa_sat_add_u64(
        qsa_sat_add_u64(sink_blocks, needle_blocks), local_window_blocks);
    const uint64_t clamped_pinned = (std::min)(desired_pinned, total_blocks);
    out.pinned_hot_blocks = (std::min)(clamped_pinned, max_hot_blocks);

    const uint64_t remaining_hot_cap = (max_hot_blocks > out.pinned_hot_blocks)
                                           ? (max_hot_blocks - out.pinned_hot_blocks)
                                           : 0ULL;
    const uint64_t unpinned_total = total_blocks - out.pinned_hot_blocks;
    out.dynamic_hot_blocks = (std::min)(remaining_hot_cap, unpinned_total);
    out.cold_host_ram_blocks = total_blocks - out.pinned_hot_blocks - out.dynamic_hot_blocks;

    const uint64_t total_hot = out.pinned_hot_blocks + out.dynamic_hot_blocks;
    out.hot_vram_bytes = qsa_sat_mul_u64(total_hot, bytes_per_block);
    out.cold_host_ram_bytes = qsa_sat_mul_u64(out.cold_host_ram_blocks, bytes_per_block);

    const uint64_t mall_max_blocks = mall_pin_cap_bytes / bytes_per_block;
    const uint64_t mall_blocks = (std::min)(out.pinned_hot_blocks, mall_max_blocks);
    out.mall_pinned_bytes = qsa_sat_mul_u64(mall_blocks, bytes_per_block);

    out.within_display_cap = (out.hot_vram_bytes <= kRx7800XtDisplayCapBytes);
    out.within_mall_pin_cap = (out.mall_pinned_bytes <= mall_pin_cap_bytes);
    out.zero_leak_accounting =
        (out.pinned_hot_blocks + out.dynamic_hot_blocks + out.cold_host_ram_blocks == total_blocks);
    return out;
}

}  // namespace strata::core

#endif  // STRATA_CORE_QSA_HOST_KV_OFFLOAD_HPP
