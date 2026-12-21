// engine/src/core/kv_disk_options.hpp - Header-only --kv-disk DIR option validation,
// process-level active directory state, and memory-plan RAM-savings model (ported from PR #2705).
// Kept under engine/src/core/ so engine/include/strata/ does not need modification.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>

namespace strata::core {

/// Minimum explicit --kv-resident value required when --kv-disk is enabled.
inline constexpr int64_t kKvDiskMinResidentTokens = 20480;

/// Quantization group size for INT8 K/V scales in strata-RX7800XT (kv_q8.cu: KV_Q8_GROUP == 64).
inline constexpr int64_t kKvDiskQ8Group = 64;

/// Default per-layer circular host ring capacity in blocks (512 blocks * 4 tokens = 2048 tokens).
inline constexpr int64_t kKvDiskDefaultRingBlocks = 512;

/// Maximum distinct blocks a single verify window can select (8 queries * 514 blocks = 4112).
inline constexpr int64_t kKvDiskMaxWindowBlocks = 4112;

/// Contiguous aligned DirectFile write batch size in blocks (256 * 4096 B = 1 MiB).
inline constexpr int64_t kKvDiskFlushBatchBlocks = 256;

/// Size of the pinned mapped host doorbell struct (matches PR #2705 KvDiskDoorbell layout).
inline constexpr uint64_t kKvDiskDoorbellBytes = 192;

/// Inputs checked by kv_disk_validate_options().
struct KvDiskOptionInput {
    std::string kv_disk_dir;
    int kv_format = 0;               ///< 1 = INT8 (--kv int8)
    int64_t kv_resident_tokens = 0;  ///< --kv-resident N
    int max_active_slots = 1;        ///< max(batch, max_running, 1)
    bool conv_park_enabled = false;  ///< conversation parking / restoration active
    bool split_mode = false;         ///< --layer-split / multi-GPU split mode
    bool kv_fp8_enabled = false;     ///< STRATA_KV_FP8=1
    bool hc_q8_enabled = false;      ///< STRATA_HC_Q8=1
};

/// Strict option validation matching PR #2705's kv_disk_error() plus repo-specific guards.
/// Returns true when --kv-disk is disabled (empty kv_disk_dir) or when all constraints hold.
inline bool kv_disk_validate_options(const KvDiskOptionInput& in, std::string& err) {
    err.clear();
    if (in.kv_disk_dir.empty()) {
        return true;
    }
    if (in.kv_fp8_enabled) {
        err = "--kv-disk is incompatible with STRATA_KV_FP8=1";
        return false;
    }
    if (in.hc_q8_enabled) {
        err = "--kv-disk is incompatible with STRATA_HC_Q8=1";
        return false;
    }
    if (in.kv_format != 1) {
        err = "--kv-disk requires --kv int8";
        return false;
    }
    if (in.kv_resident_tokens <= 0) {
        err = "--kv-disk requires an explicit positive --kv-resident value (minimum 20480)";
        return false;
    }
    if (in.kv_resident_tokens < kKvDiskMinResidentTokens) {
        err = "--kv-disk requires --kv-resident >= 20480";
        return false;
    }
    if (in.max_active_slots > 1) {
        err = "--kv-disk currently supports only a single active conversation (max_active_slots <= 1)";
        return false;
    }
    if (in.conv_park_enabled) {
        err = "--kv-disk does not support conversation parking/restoration (--conversation-cache-mib / --conversation-spill-dir)";
        return false;
    }
    if (in.split_mode) {
        err = "--kv-disk does not support split mode (--layer-split)";
        return false;
    }
    return true;
}

/// Memory-plan comparison result for --kv-disk vs baseline pinned-RAM INT8 KV streaming.
struct KvDiskMemoryPlanResult {
    uint64_t baseline_host_pinned_bytes = 0;       ///< Baseline: full INT8 K/V codes + FP16 scales in pinned host RAM
    uint64_t disk_host_pinned_bytes = 0;           ///< Disk tier: per-layer host rings + mapped doorbell/staging/flushed arrays
    uint64_t disk_host_pageable_scales_bytes = 0;  ///< Disk tier: per-layer pageable FP16 scale tables + aligned I/O & flush buffers
    uint64_t disk_vram_staging_bytes = 0;          ///< Disk tier: device ring index buffers (ring_blocks + ring_slots)
    uint64_t saved_host_ram_bytes = 0;             ///< Net host RAM savings vs baseline (saturating at 0)
    uint64_t scratch_file_max_bytes = 0;           ///< Maximum DirectFile backing store size on disk (codes only)
};

/// Computes the exact byte accounting matching PR #2705's kv_disk_bytes() plus per-layer host rings.
///
/// With KV_Q8_GROUP = 64, page_size = 4, k_heads = 2, head_dim = 256, n_qsa_layers = 10:
///   - code_bytes_per_block = 2 * 4 * 2 * 256 = 4096 B
///   - half_scale_bytes     = 2 * 4 * (256 / 64) * 2 = 64 B (so 128 B for K+V scales per block)
///   - 128k (131072 tok): ~94.28 MiB host RAM vs ~1.29 GiB baseline
///   - 1M   (1048576 tok): ~374.28 MiB host RAM vs ~10.31 GiB baseline
inline KvDiskMemoryPlanResult kv_disk_compute_memory_plan(int n_qsa_layers,
                                                          int64_t max_context_tokens,
                                                          int64_t page_size = 4,
                                                          int64_t ring_blocks = kKvDiskDefaultRingBlocks,
                                                          int64_t k_heads = 2,
                                                          int64_t head_dim = 256) {
    KvDiskMemoryPlanResult out{};
    if (n_qsa_layers <= 0 || max_context_tokens <= 0 || page_size <= 0 ||
        ring_blocks < 0 || k_heads <= 0 || head_dim <= 0) {
        return out;
    }

    const uint64_t layers = static_cast<uint64_t>(n_qsa_layers);
    const uint64_t pages = static_cast<uint64_t>((max_context_tokens + page_size - 1) / page_size);
    const uint64_t ring_blk = static_cast<uint64_t>(ring_blocks);
    const uint64_t staging_blk = static_cast<uint64_t>(kKvDiskMaxWindowBlocks);

    const uint64_t code_bytes_per_block =
        static_cast<uint64_t>(2) * static_cast<uint64_t>(page_size) *
        static_cast<uint64_t>(k_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t scale_elems_per_half =
        static_cast<uint64_t>(k_heads) * static_cast<uint64_t>(page_size) *
        static_cast<uint64_t>(std::max<int64_t>(1, head_dim / kKvDiskQ8Group));
    const uint64_t half_scale_bytes = scale_elems_per_half * sizeof(uint16_t);
    const uint64_t kv_scale_bytes_per_block = 2u * half_scale_bytes;
    const uint64_t kv_block_bytes = code_bytes_per_block + kv_scale_bytes_per_block;

    // Baseline pinned host RAM: full K+V codes and FP16 scales for all QSA layers and pages.
    out.baseline_host_pinned_bytes = layers * pages * kv_block_bytes;

    // Disk tier pinned host RAM:
    //  - per-layer circular host rings (codes + scales)
    //  - mapped doorbell + miss_blocks/miss_slots + staging codes/scales + per-layer flushed_blocks[]
    const uint64_t ring_pinned_bytes = layers * ring_blk * kv_block_bytes;
    const uint64_t backing_pinned_bytes =
        kKvDiskDoorbellBytes +
        staging_blk * 2u * sizeof(int32_t) +
        staging_blk * code_bytes_per_block +
        staging_blk * kv_scale_bytes_per_block +
        layers * sizeof(int64_t);
    out.disk_host_pinned_bytes = ring_pinned_bytes + backing_pinned_bytes;

    // Disk tier pageable host RAM:
    //  - per-layer FP16 scale tables across all pages
    //  - aligned DirectFile read buffer (h_io_buf_) and contiguous write flush buffer (h_flush_buf_)
    const uint64_t pageable_scale_tables = layers * pages * kv_scale_bytes_per_block;
    const uint64_t io_and_flush_bufs =
        staging_blk * code_bytes_per_block +
        static_cast<uint64_t>(kKvDiskFlushBatchBlocks) * code_bytes_per_block;
    out.disk_host_pageable_scales_bytes = pageable_scale_tables + io_and_flush_bufs;

    // Disk tier VRAM overhead: device ring index buffers (ring_blocks + ring_slots).
    out.disk_vram_staging_bytes = staging_blk * 2u * sizeof(int32_t);

    // Net host RAM savings vs baseline (pinned + pageable vs baseline pinned).
    const uint64_t disk_total_host_ram = out.disk_host_pinned_bytes + out.disk_host_pageable_scales_bytes;
    out.saved_host_ram_bytes =
        out.baseline_host_pinned_bytes > disk_total_host_ram
            ? (out.baseline_host_pinned_bytes - disk_total_host_ram)
            : 0u;

    // Maximum backing file size on disk (committed INT8 K+V code blocks only; scales stay in RAM).
    out.scratch_file_max_bytes = layers * pages * code_bytes_per_block;
    return out;
}

namespace detail {

inline std::mutex& kv_disk_dir_mutex() {
    static std::mutex mu;
    return mu;
}

inline std::string& kv_disk_dir_storage() {
    static std::string dir;
    return dir;
}

inline std::string& kv_disk_mode_storage() {
    static std::string mode = "k8v4-wht";
    return mode;
}

inline bool& kv_disk_crc_storage() {
    static bool enabled = true;
    return enabled;
}

inline bool& kv_disk_lazy_storage() {
    static bool enabled = true;
    return enabled;
}

}  // namespace detail

/// Sets the active --kv-disk-mode ("k8v4-wht" default quality+savings mode, or "int8" bit-exact).
inline void kv_disk_set_mode(const std::string& mode) {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    detail::kv_disk_mode_storage() = mode.empty() ? std::string("k8v4-wht") : mode;
}

inline std::string kv_disk_configured_mode() {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    if (const char* env = std::getenv("STRATA_KV_DISK_MODE"); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
    return detail::kv_disk_mode_storage();
}

inline void kv_disk_set_crc_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    detail::kv_disk_crc_storage() = enabled;
}

inline bool kv_disk_crc_enabled() {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    return detail::kv_disk_crc_storage();
}

inline void kv_disk_set_lazy_spill_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    detail::kv_disk_lazy_storage() = enabled;
}

inline bool kv_disk_lazy_spill_enabled() {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    return detail::kv_disk_lazy_storage();
}

/// Sets the process-level active --kv-disk directory (empty string clears explicit override).
inline void kv_disk_set_configured_dir(const std::string& dir) {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    detail::kv_disk_dir_storage() = dir;
}

/// Returns the active --kv-disk directory, falling back to STRATA_KV_DISK_DIR when unset.
inline std::string kv_disk_configured_dir() {
    std::lock_guard<std::mutex> lock(detail::kv_disk_dir_mutex());
    if (!detail::kv_disk_dir_storage().empty()) {
        return detail::kv_disk_dir_storage();
    }
    const char* env = std::getenv("STRATA_KV_DISK_DIR");
    return (env != nullptr && env[0] != '\0') ? std::string(env) : std::string{};
}

}  // namespace strata::core
