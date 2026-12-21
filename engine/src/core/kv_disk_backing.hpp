// engine/src/core/kv_disk_backing.hpp - disk-backed extension for INT8 KV streaming (port of basalt PR #2705).
//
// Keeps QsaState / SessionState in engine/include/strata/ completely unchanged by exposing:
//   - KvDisk* constants, doorbell, accounting, device descriptor, and counters in strata::kernels
//   - KvDiskBacking host store + async I/O worker backed by DirectFileRw
//   - KvDiskRegistry thread-safe sidecar with a single relaxed-atomic fast-path when disabled
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../platform/direct_file_rw.hpp"
#include "../kernels/hip/kv_stream_disk_gfx1101.hpp"
#include "kv_disk_quality.hpp"

namespace strata::kernels {

/// Half-block code run bytes (K or V separately).
inline constexpr int64_t kKvDiskHalfCodeBytes = kKvDiskPageBytes / 2;
/// Contiguous aligned DirectFileRw write batch (256 blocks = 1 MiB).
inline constexpr int64_t kKvDiskFlushBatchBlocks = 256;
/// Bounded async DirectFileRw read queue depth.
inline constexpr uint32_t kKvDiskMaxReadInFlight = 64;
/// Default decode-path flush batch threshold in blocks.
inline constexpr int64_t kKvDiskDecodeFlushBatch = 64;

/// Memory breakdown for one KvDiskBacking configuration so planning and allocation stay aligned.
struct KvDiskBytes {
    uint64_t pinned = 0;
    uint64_t pageable = 0;
    uint64_t vram = 0;
    uint64_t total() const noexcept { return pinned + pageable + vram; }
};

/// Runtime telemetry counters for disk-backed KV streaming.
struct KvDiskCounters {
    uint64_t disk_reads = 0;
    uint64_t disk_read_blocks = 0;
    uint64_t disk_writes = 0;
    uint64_t disk_write_blocks = 0;
    uint64_t ring_hits = 0;
    uint64_t zero_miss_fastpaths = 0;
    uint64_t wait_timeouts = 0;
    uint64_t io_errors = 0;
    uint64_t crc_checks = 0;
    uint64_t crc_mismatches = 0;
    uint64_t k8v4_encoded_blocks = 0;
    uint64_t sink_protected_blocks = 0;
    uint64_t lazy_spill_skips = 0;
};

/// Shared disk backing store + single async I/O worker for all layers of a single active conversation.
class KvDiskBacking {
public:
    KvDiskBacking() = default;
    ~KvDiskBacking();

    KvDiskBacking(const KvDiskBacking&) = delete;
    KvDiskBacking& operator=(const KvDiskBacking&) = delete;

    /// Initializes the backing file in `dir`, shared staging buffers, doorbell, and host I/O worker.
    bool init(const std::string& dir, int n_layers, int64_t max_blocks_per_layer, int64_t ring_blocks,
              std::string& err);

    /// Signals wait_abort, stops the worker thread, closes DirectFileRw, and frees staging/ring/doorbell cleanly.
    void release();

    /// Registers one layer's host circular ring pointers (CPU-accessible addresses, each ring_blocks * 2048 B).
    bool register_layer(int layer_id, int8_t* ring_k, int8_t* ring_v, std::string& err);
    bool register_layer(int layer_id, int8_t* ring_k, int8_t* ring_v, uint16_t* /*k_scale*/, uint16_t* /*v_scale*/,
                        std::string& err) {
        return register_layer(layer_id, ring_k, ring_v, err);
    }

    /// Flushes committed blocks `[flushed_blocks, committed_blocks)` for `layer_id` if >= `min_batch` are pending.
    bool flush_committed(int layer_id, int64_t committed_blocks, int64_t min_batch, std::string& err);

    /// Flushes committed blocks `[flushed_blocks, committed_blocks)` for all registered layers meeting `min_batch`.
    bool flush_all_layers(int64_t committed_blocks, int64_t min_batch, std::string& err);

    /// Writes `n_blocks` contiguous blocks starting at `start_block` from host/staging K/V buffers to disk.
    bool flush_from_stage(int layer_id, int64_t start_block, int64_t n_blocks, const int8_t* stage_k,
                          const int8_t* stage_v, std::string& err);

    /// Loads `n_blocks` starting at `start_block` from disk (and un-flushed ring tail) into `stage_k` / `stage_v`.
    bool stage_to_device(int layer_id, int64_t start_block, int64_t n_blocks, int8_t* stage_k, int8_t* stage_v,
                         std::string& err);

    /// Copies one partial tail block `tail_block` from `stage_k` / `stage_v` into the layer's host circular ring.
    bool copy_tail_block_to_ring(int layer_id, int64_t tail_block, const int8_t* stage_k, const int8_t* stage_v);

    /// Handles rewind and reloads the partial block from disk into the circular ring when `pos % page_size != 0`.
    bool prepare_decode_pos(int64_t pos, int64_t page_size, std::string& err);
    bool prepare_decode_pos(int64_t pos, int64_t page_size, bool& rewound, std::string& err) {
        const int64_t target_blk = (pos > 0 && page_size > 0) ? (pos / page_size) : 0;
        rewound = (n_layers_ > 0 && flushed_blocks(0) > target_blk);
        return prepare_decode_pos(pos, page_size, err);
    }

    /// Resets conversation state (flushed counts, latched errors, doorbell flags) without reallocating buffers.
    void reset_state();

    /// Rewinds flushed block count on every layer to `min(flushed_blocks, max(0, new_blocks))`.
    void rewind_blocks(int64_t new_blocks);
    void rewind_blocks(int /*layer_id*/, int64_t new_blocks) { rewind_blocks(new_blocks); }

    /// Latches a fatal I/O or protocol error, setting doorbell `failed = 1` and `wait_abort = 1`.
    void latch_error(const std::string& msg);
    bool has_error() const;
    std::string last_error() const;

    /// Test helper: truncates the open backing file handle (works with unlinked / delete-on-close files).
    bool truncate_backing_for_test(uint64_t bytes);
    /// Test helper: flips one byte on disk without updating block CRC32C to verify fail-closed integrity.
    bool corrupt_block_for_test(int layer_id, int64_t blk);

    /// Configures Wave s11p32 quality options (K8V4-WHT-Asym, CRC32C, Sink protection, Lazy Spill).
    void set_quality_config(const KvDiskQualityConfig& cfg);
    KvDiskQualityConfig quality_config() const noexcept { return quality_cfg_; }

    /// Exact byte accounting for a given geometry (pinned, pageable, vram, total()).
    static KvDiskBytes account_bytes(int n_layers, int64_t max_blocks, int64_t ring_blocks, int64_t resident_slots);

    /// Device descriptor for `layer_id` (includes current device-visible `flushed_blocks` pointer).
    KvDiskDev dev_for_layer(int layer_id) const;

    /// Host-side accessors for worker/test inspection.
    KvDiskDoorbell* doorbell() const noexcept { return h_doorbell_; }
    int32_t* disk_blocks_buf() const noexcept { return h_disk_blocks_; }
    int32_t* disk_slots_buf() const noexcept { return h_disk_slots_; }
    int8_t* staging_k_buf() const noexcept { return h_staging_k_; }
    int8_t* staging_v_buf() const noexcept { return h_staging_v_; }

    int64_t flushed_blocks(int layer_id) const;
    int64_t max_blocks_per_layer() const noexcept { return max_blocks_; }
    int64_t ring_blocks() const noexcept { return ring_blocks_; }
    int64_t staging_blocks() const noexcept { return staging_blocks_; }
    int n_layers() const noexcept { return n_layers_; }
    bool is_initialized() const noexcept { return initialized_.load(std::memory_order_acquire); }
    bool bypasses_cache() const { return file_.bypasses_cache(); }
    const std::string& file_path() const noexcept { return file_path_; }

    KvDiskCounters counters() const;
    void reset_counters();
    KvDiskBytes actual_bytes() const noexcept { return actual_bytes_; }
    uint64_t host_bytes() const noexcept { return actual_bytes_.pinned + actual_bytes_.pageable + registered_ring_bytes_; }

    void note_ring_hits(uint64_t n);
    void note_zero_miss_fastpath();
    void note_wait_timeout();

private:
    struct LayerState {
        int8_t* ring_k = nullptr;
        int8_t* ring_v = nullptr;
        int64_t flushed_blocks = 0;
        bool registered = false;
        std::vector<uint32_t> block_crcs;
        std::vector<uint8_t> crc_valid;
        std::vector<uint8_t> block_is_k8v4;
        std::vector<KvDiskV4GroupMeta> v4_metas;
    };

    void publish_flushed(int layer_id, int64_t blocks);
    uint64_t file_offset(int layer_id, int64_t block_id) const noexcept;
    void worker_loop();
    void handle_read_batch(uint32_t layer, uint32_t count);

    strata::platform::DirectFileRw file_;
    std::string file_path_;
    int n_layers_ = 0;
    int64_t max_blocks_ = 0;
    int64_t ring_blocks_ = 0;
    int64_t staging_blocks_ = 0;

    // Pinned mapped host allocations (GPU-visible on HIP/CUDA; aligned host memory in CPU-only builds).
    KvDiskDoorbell* h_doorbell_ = nullptr;
    KvDiskDoorbell* d_doorbell_ = nullptr;
    int32_t* h_disk_blocks_ = nullptr;
    int32_t* d_disk_blocks_ = nullptr;
    int32_t* h_disk_slots_ = nullptr;
    int32_t* d_disk_slots_ = nullptr;
    int8_t* h_staging_k_ = nullptr;
    int8_t* d_staging_k_ = nullptr;
    int8_t* h_staging_v_ = nullptr;
    int8_t* d_staging_v_ = nullptr;
    int64_t* h_flushed_blocks_ = nullptr;
    int64_t* d_flushed_blocks_ = nullptr;

    // Device-only scratch for in-ring copy indices.
    int32_t* d_ring_blocks_arr_ = nullptr;
    int32_t* d_ring_slots_arr_ = nullptr;

    // 4 KiB-aligned host buffers for DirectFileRw I/O.
    uint8_t* h_io_buf_ = nullptr;
    uint8_t* h_flush_buf_ = nullptr;

    std::vector<LayerState> layers_;

    std::atomic<bool> initialized_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread worker_;

    std::atomic<bool> error_latched_{false};
    mutable std::mutex err_mu_;
    std::string last_error_;

    mutable std::mutex cnt_mu_;
    KvDiskCounters counters_{};

    KvDiskQualityConfig quality_cfg_{KvDiskCodec::Int8Lossless, true, false, kKvDiskSinkBlocks, 0};
    KvDiskBytes actual_bytes_{};
    uint64_t registered_ring_bytes_ = 0;
};

/// Thread-safe sidecar registry allowing disk-backed KV attachment without editing engine/include/strata/.
/// When no bindings exist, `active_count()` / `enabled()` is a single relaxed atomic load.
class KvDiskRegistry {
public:
    struct LayerBinding {
        KvDiskBacking* backing = nullptr;
        int layer_id = -1;
        int64_t ring_blocks = kKvDiskDefaultRingBlocks;
        bool valid() const noexcept { return backing != nullptr && layer_id >= 0; }
        explicit operator bool() const noexcept { return valid(); }
    };

    static KvDiskRegistry& instance() {
        static KvDiskRegistry g;
        return g;
    }

    int active_count() const noexcept { return active_count_.load(std::memory_order_relaxed); }
    bool enabled() const noexcept { return active_count() > 0; }

    void bind_session(const void* session_state, std::shared_ptr<KvDiskBacking> backing) {
        if (session_state == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (!backing) {
            auto it = sessions_.find(session_state);
            if (it != sessions_.end()) {
                sessions_.erase(it);
                recount_locked();
            }
            return;
        }
        sessions_[session_state] = std::move(backing);
        recount_locked();
    }

    void unbind_session(const void* session_state) {
        if (session_state == nullptr || !enabled()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (sessions_.erase(session_state) > 0) recount_locked();
    }

    std::shared_ptr<KvDiskBacking> find_session(const void* session_state) const {
        if (session_state == nullptr || !enabled()) return {};
        std::lock_guard<std::mutex> lk(mu_);
        auto it = sessions_.find(session_state);
        return (it != sessions_.end()) ? it->second : std::shared_ptr<KvDiskBacking>{};
    }

    void attach_session(const void* session_state, std::shared_ptr<KvDiskBacking> backing) {
        bind_session(session_state, std::move(backing));
    }
    void detach_session(const void* session_state) { unbind_session(session_state); }

    void bind_qsa_layer(const void* qsa_state, KvDiskBacking* backing, int layer_id,
                        int64_t ring_blocks = kKvDiskDefaultRingBlocks) {
        if (qsa_state == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (backing == nullptr || layer_id < 0) {
            if (layers_.erase(qsa_state) > 0) recount_locked();
            return;
        }
        layers_[qsa_state] = LayerBinding{backing, layer_id, ring_blocks};
        recount_locked();
    }
    void attach_layer(const void* qsa_state, KvDiskBacking* backing, int layer_id,
                      int64_t ring_blocks = kKvDiskDefaultRingBlocks) {
        bind_qsa_layer(qsa_state, backing, layer_id, ring_blocks);
    }

    void unbind_qsa_layer(const void* qsa_state) {
        if (qsa_state == nullptr || !enabled()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (layers_.erase(qsa_state) > 0) recount_locked();
    }
    void detach_layer(const void* qsa_state) { unbind_qsa_layer(qsa_state); }

    LayerBinding find_qsa_layer(const void* qsa_state) const {
        if (qsa_state == nullptr || !enabled()) return {};
        std::lock_guard<std::mutex> lk(mu_);
        auto it = layers_.find(qsa_state);
        return (it != layers_.end()) ? it->second : LayerBinding{};
    }
    LayerBinding find_layer(const void* qsa_state) const { return find_qsa_layer(qsa_state); }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        layers_.clear();
        sessions_.clear();
        active_count_.store(0, std::memory_order_release);
    }

private:
    KvDiskRegistry() = default;
    void recount_locked() noexcept {
        active_count_.store(static_cast<int>(sessions_.size() + layers_.size()), std::memory_order_release);
    }

    std::atomic<int> active_count_{0};
    mutable std::mutex mu_;
    std::unordered_map<const void*, std::shared_ptr<KvDiskBacking>> sessions_;
    std::unordered_map<const void*, LayerBinding> layers_;
};

}  // namespace strata::kernels
