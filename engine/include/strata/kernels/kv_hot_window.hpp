// A soft residency preference, never a filter on QSA selection or a new KV representation.
// Enhanced for RX 7800 XT (gfx1101, 64 MiB Infinity Cache / MALL) tiered Hot INT8 + Cold Q4_64
// placement and explicit per-token QSA work-cost tracking across 32K / 128K / 256K tiers.
#pragma once

#include <charconv>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

struct KvHotConfig {
    int recent = 0;
    int sink = 0;
    bool enabled() const { return recent > 0; }
};

// Parse once at map creation. An absent, invalid or zero recent window restores ordinary CLOCK.
// Explicit sink=0 allows recent-only experiments; "8192" without a sink reserves the first 16 cells.
inline KvHotConfig kv_hot_config(const char* recent, const char* sink) {
    auto parse = [](const char* s, int fallback) {
        if (!s) return fallback;
        const char* end = s + std::strlen(s);
        int value = 0;
        const auto result = std::from_chars(s, end, value);
        return result.ec == std::errc{} && result.ptr == end && s[0] != '-' ? value : -1;
    };
    const KvHotConfig cfg{parse(recent, 0), parse(sink, 16)};
    return cfg.enabled() && cfg.sink >= 0 ? cfg : KvHotConfig{};
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_KV_HD __host__ __device__
#else
#define STRATA_KV_HD
#endif

struct KvHotWindow {
    int sink_end = 0;
    int recent_begin = 0;
    int live_end = 0;

    // Two CLOCK passes suffice for every unselected cold slot (clear ref, then evict). Release
    // all protection for the third. Offset is per lane, not per CTA: n_slots needn't divide RT.
    STRATA_KV_HD bool protect(int block, int offset, int n_slots) const {
        return offset < 2 * n_slots && block >= 0 && block < live_end &&
               (block < sink_end || block >= recent_begin);
    }
};

STRATA_KV_HD inline KvHotWindow kv_hot_window(KvHotConfig cfg, int live, int page) {
    if (live <= 0 || cfg.recent <= 0 || page <= 0) return {};
    const int begin = live > cfg.recent ? live - cfg.recent : 0;
    // Round outwards: retain the entire page even if only one live cell belongs to a hot span.
    return {cfg.sink > 0 ? 1 + (cfg.sink - 1) / page : 0, begin / page, 1 + (live - 1) / page};
}

// ---------------------------------------------------------------------------
// RX 7800 XT (gfx1101) MALL-aligned Hot INT8 + Cold Q4_64 Placement Policy
// & Long-Context Per-Token Work-Cost Tracker (32K / 128K / 256K)
// ---------------------------------------------------------------------------

/// RX 7800 XT (gfx1101) Infinity Cache (MALL) physical capacity (64 MiB) and
/// safe resident pin budget (52 MiB, reserving 12 MiB for activations/weights).
inline constexpr uint64_t kGfx1101MallTotalBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101MallSafeBudgetBytes = 52ULL * 1024ULL * 1024ULL;

/// MALL-aligned window granule in cells (256 cells = 64 QSA blocks of 4 cells).
inline constexpr int64_t kMallWindowGranuleCells = 256;

/// Default QSA geometry (Qwen4-35B-A3B Swift: 12 QSA layers, 24 Q / 2 KV heads,
/// head_dim 256, 4 indexer heads x 128 dim, block size R=4, top-k 2048 cells = 512 blocks).
inline constexpr int kQsaDefaultLayers = 12;
inline constexpr int kQsaDefaultQHeads = 24;
inline constexpr int kQsaDefaultKvHeads = 2;
inline constexpr int kQsaDefaultHeadDim = 256;
inline constexpr int kQsaDefaultScaleGroup = 64;
inline constexpr int kQsaDefaultIdxHeads = 4;
inline constexpr int kQsaDefaultIdxDim = 128;
inline constexpr int kQsaDefaultBlockCells = 4;
inline constexpr int kQsaDefaultTopKBlocks = 512;
inline constexpr double kGfx1101NominalBandwidthBps = 624.0e9;

enum class KvContextTier : uint8_t {
    Short = 0,     ///< <= 16K tokens
    Tier32K = 1,   ///< (16K, 32K] tokens
    Tier128K = 2,  ///< (32K, 128K] tokens
    Tier256K = 3   ///< > 128K tokens (256K+ long-context tier)
};

STRATA_KV_HD inline constexpr KvContextTier classify_kv_context_tier(int64_t ctx_len) noexcept {
    if (ctx_len <= 16384) return KvContextTier::Short;
    if (ctx_len <= 32768) return KvContextTier::Tier32K;
    if (ctx_len <= 131072) return KvContextTier::Tier128K;
    return KvContextTier::Tier256K;
}

/// Bytes per cell per layer for Hot INT8 KV (K+V int8 codes + FP16 scale per 64 dims).
STRATA_KV_HD inline constexpr uint64_t kv_hot_int8_bytes_per_cell(
    int n_head_kv = kQsaDefaultKvHeads,
    int head_dim = kQsaDefaultHeadDim,
    int scale_group = kQsaDefaultScaleGroup) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0 || scale_group <= 0) return 0u;
    const uint64_t scales_per_head = static_cast<uint64_t>((head_dim + scale_group - 1) / scale_group);
    const uint64_t bytes_per_head_kv = 2ULL * (static_cast<uint64_t>(head_dim) + scales_per_head * 2ULL);
    return static_cast<uint64_t>(n_head_kv) * bytes_per_head_kv;
}

/// Bytes per cell per layer for Cold Q4_64 KV (halved 4-bit codes + original FP16 scales per 64 dims).
STRATA_KV_HD inline constexpr uint64_t kv_cold_q4_64_bytes_per_cell(
    int n_head_kv = kQsaDefaultKvHeads,
    int head_dim = kQsaDefaultHeadDim,
    int scale_group = kQsaDefaultScaleGroup) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0 || scale_group <= 0) return 0u;
    const uint64_t scales_per_head = static_cast<uint64_t>((head_dim + scale_group - 1) / scale_group);
    const uint64_t code_bytes = static_cast<uint64_t>((head_dim + 1) / 2);
    const uint64_t bytes_per_head_kv = 2ULL * (code_bytes + scales_per_head * 2ULL);
    return static_cast<uint64_t>(n_head_kv) * bytes_per_head_kv;
}

struct KvTieredPlacementPlan {
    KvContextTier tier = KvContextTier::Short;
    int64_t ctx_len = 0;
    int64_t hot_sink_cells = 0;        ///< Protected sink cells in Hot INT8
    int64_t hot_recent_cells = 0;      ///< MALL-aligned recent window cells in Hot INT8
    int64_t cold_q4_cells = 0;         ///< Evictable/compressed cold prompt cells in Q4_64
    uint64_t hot_int8_bytes = 0;       ///< Total Hot INT8 footprint across all QSA layers
    uint64_t cold_q4_64_bytes = 0;     ///< Total Cold Q4_64 footprint across all QSA layers
    uint64_t total_kv_bytes = 0;       ///< Combined Hot INT8 + Cold Q4_64 footprint
    uint64_t uncompressed_int8_bytes = 0;
    uint64_t mall_budget_bytes = kGfx1101MallSafeBudgetBytes;
    bool mall_resident = true;         ///< True when hot_int8_bytes <= mall_budget_bytes
    KvHotConfig hot_cfg{};             ///< Directly consumable by kv_hot_window() / kv_cold_span()
};

/// Computes a MALL-aligned Hot INT8 + Cold Q4_64 KV placement plan for RX 7800 XT (gfx1101).
/// Keeps the Hot INT8 window (sink + recent) strictly within `mall_budget_bytes` (capped at
/// 52 MiB safe budget of the 64 MiB Infinity Cache) and aligns window boundaries to `page_size`.
STRATA_KV_HD inline KvTieredPlacementPlan plan_mall_tiered_kv_placement(
    int64_t ctx_len,
    int n_qsa_layers = kQsaDefaultLayers,
    int n_head_kv = kQsaDefaultKvHeads,
    int head_dim = kQsaDefaultHeadDim,
    int page_size = kQsaDefaultBlockCells,
    uint64_t mall_budget_bytes = kGfx1101MallSafeBudgetBytes,
    int sink_cells = 16) noexcept {
    KvTieredPlacementPlan plan{};
    if (ctx_len <= 0 || n_qsa_layers <= 0 || n_head_kv <= 0 || head_dim <= 0 || page_size <= 0) {
        return plan;
    }
    plan.tier = classify_kv_context_tier(ctx_len);
    plan.ctx_len = ctx_len;

    const uint64_t effective_mall =
        (mall_budget_bytes == 0u || mall_budget_bytes > kGfx1101MallSafeBudgetBytes)
            ? kGfx1101MallSafeBudgetBytes
            : mall_budget_bytes;
    plan.mall_budget_bytes = effective_mall;

    const uint64_t hot_cell_all_layers =
        static_cast<uint64_t>(n_qsa_layers) * kv_hot_int8_bytes_per_cell(n_head_kv, head_dim);
    const uint64_t cold_cell_all_layers =
        static_cast<uint64_t>(n_qsa_layers) * kv_cold_q4_64_bytes_per_cell(n_head_kv, head_dim);
    if (hot_cell_all_layers == 0u) return plan;

    // Max Hot INT8 cells that fit inside the MALL budget, aligned down to a 256-cell (64-block)
    // granule (or page_size if budget is smaller than one granule).
    int64_t max_hot_cells = static_cast<int64_t>(effective_mall / hot_cell_all_layers);
    const int64_t granule =
        (kMallWindowGranuleCells % page_size == 0) ? kMallWindowGranuleCells : static_cast<int64_t>(page_size);
    if (max_hot_cells >= granule) {
        max_hot_cells = (max_hot_cells / granule) * granule;
    } else {
        max_hot_cells = (max_hot_cells / page_size) * page_size;
    }

    // Clamp sink to page-aligned count within both ctx_len and max_hot_cells.
    int64_t aligned_sink = 0;
    if (sink_cells > 0) {
        aligned_sink = ((static_cast<int64_t>(sink_cells) + page_size - 1) / page_size) * page_size;
        if (aligned_sink > max_hot_cells) aligned_sink = max_hot_cells;
        if (aligned_sink > ctx_len) aligned_sink = ctx_len;
    }

    int64_t recent_cap = max_hot_cells - aligned_sink;
    if (recent_cap < 0) recent_cap = 0;
    recent_cap = (recent_cap / page_size) * page_size;

    const int64_t remaining_after_sink = ctx_len - aligned_sink;
    const int64_t hot_recent = (remaining_after_sink < recent_cap) ? remaining_after_sink : recent_cap;
    const int64_t cold_cells = remaining_after_sink - hot_recent;

    plan.hot_sink_cells = aligned_sink;
    plan.hot_recent_cells = hot_recent;
    plan.cold_q4_cells = cold_cells;

    const uint64_t total_hot_cells = static_cast<uint64_t>(aligned_sink + hot_recent);
    plan.hot_int8_bytes = total_hot_cells * hot_cell_all_layers;
    plan.cold_q4_64_bytes = static_cast<uint64_t>(cold_cells) * cold_cell_all_layers;
    plan.total_kv_bytes = plan.hot_int8_bytes + plan.cold_q4_64_bytes;
    plan.uncompressed_int8_bytes = static_cast<uint64_t>(ctx_len) * hot_cell_all_layers;
    plan.mall_resident = (plan.hot_int8_bytes <= effective_mall);
    plan.hot_cfg.recent = static_cast<int>(hot_recent > 0x7fffffffLL ? 0x7fffffffLL : hot_recent);
    plan.hot_cfg.sink = static_cast<int>(aligned_sink > 0x7fffffffLL ? 0x7fffffffLL : aligned_sink);
    return plan;
}

/// Per-token QSA work-cost breakdown tracking linear-in-context selection growth vs.
/// bounded top-k attention cost across 32K / 128K / 256K context tiers.
struct QsaTokenWorkEstimate {
    KvContextTier tier = KvContextTier::Short;
    int64_t ctx_len = 0;
    int64_t total_blocks = 0;
    int64_t selected_blocks = 0;
    int64_t selected_cells = 0;
    uint64_t select_score_bytes = 0;   ///< Pooled FP32 indexer key reads (scales O(ctx_len))
    uint64_t select_score_flops = 0;   ///< Indexer Q*K^T dot products (scales O(ctx_len))
    uint64_t select_topk_bytes = 0;    ///< Score reads + selected ID writes (scales O(ctx_len))
    uint64_t attn_kv_bytes = 0;        ///< Selected KV reads (bounded by topk_blocks, hot/cold weighted)
    uint64_t attn_flops = 0;           ///< QK^T + PV attention FLOPs (bounded by topk_blocks)
    uint64_t total_dram_bytes = 0;     ///< Total QSA bytes/token across all QSA layers
    uint64_t total_flops = 0;          ///< Total QSA FLOPs/token across all QSA layers
    double est_mem_ms_at_624gbps = 0.0;
    double select_byte_share = 0.0;    ///< Fraction of QSA bytes spent in selection (grows with ctx_len)
};

/// Explicit per-token QSA work-cost estimator for 32K / 128K / 256K decode tracking.
STRATA_KV_HD inline QsaTokenWorkEstimate estimate_qsa_work_per_token(
    int64_t ctx_len,
    int64_t topk_blocks = kQsaDefaultTopKBlocks,
    int n_qsa_layers = kQsaDefaultLayers,
    int n_head = kQsaDefaultQHeads,
    int n_head_kv = kQsaDefaultKvHeads,
    int head_dim = kQsaDefaultHeadDim,
    int idx_heads = kQsaDefaultIdxHeads,
    int idx_dim = kQsaDefaultIdxDim,
    int block_cells = kQsaDefaultBlockCells) noexcept {
    QsaTokenWorkEstimate est{};
    if (ctx_len <= 0 || topk_blocks <= 0 || n_qsa_layers <= 0 || n_head <= 0 ||
        n_head_kv <= 0 || head_dim <= 0 || idx_heads <= 0 || idx_dim <= 0 || block_cells <= 0) {
        return est;
    }

    est.tier = classify_kv_context_tier(ctx_len);
    est.ctx_len = ctx_len;
    est.total_blocks = (ctx_len + block_cells - 1) / block_cells;
    est.selected_blocks = (est.total_blocks < topk_blocks) ? est.total_blocks : topk_blocks;
    const int64_t max_selected_cells = topk_blocks * static_cast<int64_t>(block_cells);
    est.selected_cells = (ctx_len < max_selected_cells) ? ctx_len : max_selected_cells;

    const uint64_t layers = static_cast<uint64_t>(n_qsa_layers);
    const uint64_t u_total_blocks = static_cast<uint64_t>(est.total_blocks);
    const uint64_t u_sel_cells = static_cast<uint64_t>(est.selected_cells);

    // 1. QSA block scoring: reads 1 FP32 pooled key [idx_dim] per block per layer.
    est.select_score_bytes = layers * u_total_blocks * static_cast<uint64_t>(idx_dim) * sizeof(float);
    est.select_score_flops =
        layers * u_total_blocks * 2ULL * static_cast<uint64_t>(idx_heads) * static_cast<uint64_t>(idx_dim);

    // 2. Wave32 radix top-k selection: reads FP32 scores + writes int32 selected cell IDs
    //    plus 32B direct-handoff device metadata (zero host roundtrip).
    constexpr uint64_t kHandoffMetaBytes = 32ULL;
    est.select_topk_bytes =
        layers * (u_total_blocks * sizeof(float) + u_sel_cells * sizeof(int32_t) + kHandoffMetaBytes);

    // 3. QSA decode attention over selected cells: weighted by MALL-aligned hot INT8 vs cold Q4_64 placement.
    const KvTieredPlacementPlan placement = plan_mall_tiered_kv_placement(
        ctx_len, n_qsa_layers, n_head_kv, head_dim, block_cells);
    const uint64_t hot_per_cell = kv_hot_int8_bytes_per_cell(n_head_kv, head_dim);
    const uint64_t cold_per_cell = kv_cold_q4_64_bytes_per_cell(n_head_kv, head_dim);
    const int64_t hot_cells = placement.hot_sink_cells + placement.hot_recent_cells;
    const int64_t sel_hot = (est.selected_cells < hot_cells) ? est.selected_cells : hot_cells;
    const int64_t sel_cold = est.selected_cells - sel_hot;

    est.attn_kv_bytes = layers * (static_cast<uint64_t>(sel_hot) * hot_per_cell +
                                  static_cast<uint64_t>(sel_cold) * cold_per_cell);
    // QK^T (2 * head_dim) + PV (2 * head_dim) per selected cell per query head per layer.
    est.attn_flops =
        layers * u_sel_cells * 4ULL * static_cast<uint64_t>(n_head) * static_cast<uint64_t>(head_dim);

    est.total_dram_bytes = est.select_score_bytes + est.select_topk_bytes + est.attn_kv_bytes;
    est.total_flops = est.select_score_flops + est.attn_flops;
    est.est_mem_ms_at_624gbps = (static_cast<double>(est.total_dram_bytes) / kGfx1101NominalBandwidthBps) * 1.0e3;
    if (est.total_dram_bytes > 0u) {
        est.select_byte_share =
            static_cast<double>(est.select_score_bytes + est.select_topk_bytes) /
            static_cast<double>(est.total_dram_bytes);
    }
    return est;
}

#undef STRATA_KV_HD
}  // namespace strata::kernels
