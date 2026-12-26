// engine/src/core/kv_disk_backing.cpp - host lifecycle and DirectFileRw I/O worker for disk-backed INT8 KV.
#include "kv_disk_backing.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <type_traits>

#if defined(__linux__) || defined(__APPLE__)
#include <unistd.h>
#elif defined(_WIN32)
#include <process.h>
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#if __has_include("strata/platform/cpu_relax.hpp")
#include "strata/platform/cpu_relax.hpp"
#define STRATA_KV_DISK_PAUSE() strata_cpu_pause()
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define STRATA_KV_DISK_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define STRATA_KV_DISK_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define STRATA_KV_DISK_PAUSE() ((void) 0)
#endif

namespace strata::kernels {
namespace {

constexpr int kDirectWorkers = 4;

inline int64_t process_id() {
#if defined(__linux__) || defined(__APPLE__)
    return static_cast<int64_t>(::getpid());
#elif defined(_WIN32)
    return static_cast<int64_t>(::_getpid());
#else
    return 0;
#endif
}

template <typename T>
bool alloc_mapped(size_t count, T** out_h, T** out_d, std::string& err, const char* label) {
    if (count == 0) {
        err = std::string(label) + ": zero allocation count";
        return false;
    }
    const size_t bytes = count * sizeof(T);
#if defined(__HIPCC__)
    void* h = nullptr;
    void* d = nullptr;
    const hipError_t e1 = hipHostMalloc(&h, bytes, hipHostMallocMapped | hipHostMallocPortable);
    if (e1 != hipSuccess) {
        err = std::string(label) + ": hipHostMalloc: " + hipGetErrorString(e1);
        return false;
    }
    std::memset(h, 0, bytes);
    const hipError_t e2 = hipHostGetDevicePointer(&d, h, 0);
    if (e2 != hipSuccess) {
        (void) hipHostFree(h);
        err = std::string(label) + ": hipHostGetDevicePointer: " + hipGetErrorString(e2);
        return false;
    }
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
    return true;
#elif defined(__CUDACC__)
    void* h = nullptr;
    void* d = nullptr;
    const cudaError_t e1 = cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e1 != cudaSuccess) {
        err = std::string(label) + ": cudaHostAlloc: " + cudaGetErrorString(e1);
        return false;
    }
    std::memset(h, 0, bytes);
    const cudaError_t e2 = cudaHostGetDevicePointer(&d, h, 0);
    if (e2 != cudaSuccess) {
        cudaFreeHost(h);
        err = std::string(label) + ": cudaHostGetDevicePointer: " + cudaGetErrorString(e2);
        return false;
    }
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
    return true;
#else
    void* h = strata::platform::DirectFileRw::alloc_aligned(bytes);
    if (h == nullptr) {
        err = std::string(label) + ": DirectFileRw::alloc_aligned failed";
        return false;
    }
    std::memset(h, 0, bytes);
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(h);
    return true;
#endif
}

template <typename T>
void free_mapped(T*& h, T*& d) {
    if (h != nullptr) {
#if defined(__HIPCC__)
        (void) hipHostFree(h);
#elif defined(__CUDACC__)
        cudaFreeHost(h);
#else
        strata::platform::DirectFileRw::free_aligned(h);
#endif
        h = nullptr;
    }
    d = nullptr;
}

template <typename T>
bool alloc_device(size_t count, T** out_d, std::string& err, const char* label) {
    const size_t bytes = count * sizeof(T);
#if defined(__HIPCC__)
    const hipError_t e = hipMalloc(reinterpret_cast<void**>(out_d), bytes);
    if (e != hipSuccess) {
        err = std::string(label) + ": hipMalloc: " + hipGetErrorString(e);
        return false;
    }
    (void) hipMemset(*out_d, 0, bytes);
    return true;
#elif defined(__CUDACC__)
    const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(out_d), bytes);
    if (e != cudaSuccess) {
        err = std::string(label) + ": cudaMalloc: " + cudaGetErrorString(e);
        return false;
    }
    cudaMemset(*out_d, 0, bytes);
    return true;
#else
    void* p = strata::platform::DirectFileRw::alloc_aligned(bytes);
    if (p == nullptr) {
        err = std::string(label) + ": DirectFileRw::alloc_aligned failed";
        return false;
    }
    std::memset(p, 0, bytes);
    *out_d = static_cast<T*>(p);
    return true;
#endif
}

template <typename T>
void free_device(T*& d) {
    if (d != nullptr) {
#if defined(__HIPCC__)
        (void) hipFree(d);
#elif defined(__CUDACC__)
        cudaFree(d);
#else
        strata::platform::DirectFileRw::free_aligned(d);
#endif
        d = nullptr;
    }
}

}  // namespace

KvDiskBacking::~KvDiskBacking() { release(); }

KvDiskBytes KvDiskBacking::account_bytes(int n_layers, int64_t max_blocks, int64_t ring_blocks,
                                         int64_t resident_slots) {
    KvDiskBytes b{};
    if (n_layers <= 0 || max_blocks <= 0 || ring_blocks <= 0) return b;
    (void) max_blocks;
    const uint64_t staging_blocks = static_cast<uint64_t>(kKvDiskMaxWindowBlocks);
    b.pinned = static_cast<uint64_t>(sizeof(KvDiskDoorbell)) +
               staging_blocks * 2ull * sizeof(int32_t) +
               staging_blocks * static_cast<uint64_t>(kKvDiskPageBytes) +
               static_cast<uint64_t>(n_layers) * sizeof(int64_t);
    b.pageable = staging_blocks * static_cast<uint64_t>(kKvDiskPageBytes) +
                 static_cast<uint64_t>(kKvDiskFlushBatchBlocks) * static_cast<uint64_t>(kKvDiskPageBytes) +
                 static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(ring_blocks) *
                     static_cast<uint64_t>(kKvDiskPageBytes);
    const uint64_t slot_vram = (resident_slots > 0)
                                   ? static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(resident_slots) *
                                         static_cast<uint64_t>(kKvDiskPageBytes)
                                   : 0ull;
    b.vram = staging_blocks * 2ull * sizeof(int32_t) + slot_vram;
    return b;
}

bool KvDiskBacking::init(const std::string& dir, int n_layers, int64_t max_blocks_per_layer, int64_t ring_blocks,
                         std::string& err) {
    release();

    if (dir.empty()) {
        err = "kv_disk: backing directory is empty";
        return false;
    }
    if (n_layers <= 0 || max_blocks_per_layer <= 0 || ring_blocks <= 0) {
        err = "kv_disk: invalid dimensions for backing store";
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err = "kv_disk: failed to create directory '" + dir + "': " + ec.message();
        return false;
    }

    char name_buf[128];
    std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin", static_cast<long long>(process_id()),
                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(this)));
    const char sep = (dir.back() == '/' || dir.back() == '\\') ? '\0' : '/';
    file_path_ = sep ? (dir + sep + name_buf) : (dir + name_buf);

    if (!file_.create_rw_exclusive(file_path_, err, kDirectWorkers)) {
        file_path_.clear();
        return false;
    }

    n_layers_ = n_layers;
    max_blocks_ = max_blocks_per_layer;
    ring_blocks_ = ring_blocks;
    staging_blocks_ = kKvDiskMaxWindowBlocks;

    auto cleanup_on_fail = [&]() { release(); };

    auto alloc_pin = [&](size_t count, auto** out_h, auto** out_d, const char* label) -> bool {
        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(*out_h)>>;
        if (!alloc_mapped<Elem>(count, out_h, out_d, err, label)) return false;
        actual_bytes_.pinned += static_cast<uint64_t>(count) * sizeof(Elem);
        return true;
    };

    const size_t sb = static_cast<size_t>(staging_blocks_);
    if (!alloc_pin(1, &h_doorbell_, &d_doorbell_, "kv_disk doorbell") ||
        !alloc_pin(sb, &h_disk_blocks_, &d_disk_blocks_, "kv_disk disk_blocks") ||
        !alloc_pin(sb, &h_disk_slots_, &d_disk_slots_, "kv_disk disk_slots") ||
        !alloc_pin(sb * static_cast<size_t>(kKvDiskHalfCodeBytes), &h_staging_k_, &d_staging_k_, "kv_disk staging_k") ||
        !alloc_pin(sb * static_cast<size_t>(kKvDiskHalfCodeBytes), &h_staging_v_, &d_staging_v_, "kv_disk staging_v") ||
        !alloc_pin(static_cast<size_t>(n_layers_), &h_flushed_blocks_, &d_flushed_blocks_, "kv_disk flushed_blocks")) {
        cleanup_on_fail();
        return false;
    }

    if (!alloc_device<int32_t>(sb, &d_ring_blocks_arr_, err, "kv_disk ring_blocks_arr") ||
        !alloc_device<int32_t>(sb, &d_ring_slots_arr_, err, "kv_disk ring_slots_arr")) {
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += 2ull * static_cast<uint64_t>(sb) * sizeof(int32_t);

    const size_t io_buf_bytes = sb * static_cast<size_t>(kKvDiskPageBytes);
    const size_t flush_buf_bytes = static_cast<size_t>(kKvDiskFlushBatchBlocks) * static_cast<size_t>(kKvDiskPageBytes);
    h_io_buf_ = static_cast<uint8_t*>(strata::platform::DirectFileRw::alloc_aligned(io_buf_bytes));
    if (h_io_buf_ != nullptr) actual_bytes_.pageable += static_cast<uint64_t>(io_buf_bytes);
    h_flush_buf_ = static_cast<uint8_t*>(strata::platform::DirectFileRw::alloc_aligned(flush_buf_bytes));
    if (h_flush_buf_ != nullptr) actual_bytes_.pageable += static_cast<uint64_t>(flush_buf_bytes);
    if (h_io_buf_ == nullptr || h_flush_buf_ == nullptr) {
        err = "kv_disk: aligned I/O buffer allocation failed";
        cleanup_on_fail();
        return false;
    }

    layers_.assign(static_cast<size_t>(n_layers_), LayerState{});
    error_latched_.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        last_error_.clear();
    }
    stop_requested_.store(false, std::memory_order_relaxed);
    initialized_.store(true, std::memory_order_release);

    worker_ = std::thread(&KvDiskBacking::worker_loop, this);
    return true;
}

void KvDiskBacking::release() {
    if (h_doorbell_ != nullptr) {
        h_doorbell_->wait_abort = 1;
        std::atomic_thread_fence(std::memory_order_release);
    }

    if (initialized_.exchange(false, std::memory_order_acq_rel) || worker_.joinable()) {
        stop_requested_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }

    file_.close();
    file_path_.clear();

    if (h_io_buf_ != nullptr) {
        strata::platform::DirectFileRw::free_aligned(h_io_buf_);
        h_io_buf_ = nullptr;
    }
    if (h_flush_buf_ != nullptr) {
        strata::platform::DirectFileRw::free_aligned(h_flush_buf_);
        h_flush_buf_ = nullptr;
    }

    free_device(d_ring_blocks_arr_);
    free_device(d_ring_slots_arr_);

    free_mapped(h_doorbell_, d_doorbell_);
    free_mapped(h_disk_blocks_, d_disk_blocks_);
    free_mapped(h_disk_slots_, d_disk_slots_);
    free_mapped(h_staging_k_, d_staging_k_);
    free_mapped(h_staging_v_, d_staging_v_);
    free_mapped(h_flushed_blocks_, d_flushed_blocks_);

    layers_.clear();
    actual_bytes_ = KvDiskBytes{};
    registered_ring_bytes_ = 0;
    n_layers_ = 0;
    max_blocks_ = 0;
    ring_blocks_ = 0;
    staging_blocks_ = 0;
}

void KvDiskBacking::publish_flushed(int layer_id, int64_t blocks) {
    layers_[static_cast<size_t>(layer_id)].flushed_blocks = blocks;
    if (h_flushed_blocks_ != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        h_flushed_blocks_[layer_id] = blocks;
    }
}

uint64_t KvDiskBacking::file_offset(int layer_id, int64_t block_id) const noexcept {
    return (static_cast<uint64_t>(layer_id) * static_cast<uint64_t>(max_blocks_) + static_cast<uint64_t>(block_id)) *
           static_cast<uint64_t>(kKvDiskPageBytes);
}

bool KvDiskBacking::register_layer(int layer_id, int8_t* ring_k, int8_t* ring_v, std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || layer_id < 0 || layer_id >= n_layers_) {
        err = "kv_disk: invalid layer index for register_layer";
        return false;
    }
    if (ring_k == nullptr || ring_v == nullptr) {
        err = "kv_disk: null host ring pointer";
        return false;
    }
    LayerState& L = layers_[static_cast<size_t>(layer_id)];
    if (!L.registered) {
        registered_ring_bytes_ += static_cast<uint64_t>(ring_blocks_) * static_cast<uint64_t>(kKvDiskPageBytes);
    }
    L.ring_k = ring_k;
    L.ring_v = ring_v;
    publish_flushed(layer_id, 0);
    L.registered = true;
    L.block_crcs.assign(static_cast<size_t>(max_blocks_), 0u);
    L.crc_valid.assign(static_cast<size_t>(max_blocks_), 0u);
    L.block_is_k8v4.assign(static_cast<size_t>(max_blocks_), 0u);
    if (quality_cfg_.codec == KvDiskCodec::K8V4WhtAsym) {
        L.v4_metas.assign(static_cast<size_t>(max_blocks_) * static_cast<size_t>(kKvDiskV4GroupsPerBlock),
                          KvDiskV4GroupMeta{});
    }
    return true;
}

bool KvDiskBacking::flush_committed(int layer_id, int64_t committed_blocks, int64_t min_batch, std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || layer_id < 0 || layer_id >= n_layers_) {
        err = "kv_disk: invalid layer in flush_committed";
        return false;
    }
    LayerState& L = layers_[static_cast<size_t>(layer_id)];
    if (!L.registered) {
        err = "kv_disk: unregistered layer in flush_committed";
        return false;
    }
    if (committed_blocks <= L.flushed_blocks) return true;
    if (committed_blocks > max_blocks_) {
        err = "kv_disk: committed_blocks exceeds max_blocks_per_layer";
        latch_error(err);
        return false;
    }
    const int64_t pending = committed_blocks - L.flushed_blocks;
    if (pending < min_batch) return true;
    if (pending > ring_blocks_) {
        err = "kv_disk: un-flushed ring blocks wrapped before flush";
        latch_error(err);
        return false;
    }

    int64_t cur = L.flushed_blocks;
    while (cur < committed_blocks) {
        const int64_t n = std::min<int64_t>(kKvDiskFlushBatchBlocks, committed_blocks - cur);
        uint64_t batch_k8v4 = 0;
        uint64_t batch_sink = 0;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = cur + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_flush_buf_ + static_cast<size_t>(i) * static_cast<size_t>(kKvDiskPageBytes);
            const int8_t* src_k = L.ring_k + static_cast<size_t>(slot) * static_cast<size_t>(kKvDiskHalfCodeBytes);
            const int8_t* src_v = L.ring_v + static_cast<size_t>(slot) * static_cast<size_t>(kKvDiskHalfCodeBytes);
            std::memcpy(dst, src_k, static_cast<size_t>(kKvDiskHalfCodeBytes));
            const bool sink_prot = kv_disk_is_protected_block(
                blk, committed_blocks, quality_cfg_.sink_protect_blocks, quality_cfg_.tail_protect_blocks);
            if (quality_cfg_.codec == KvDiskCodec::K8V4WhtAsym && !sink_prot) {
                if (L.v4_metas.size() < static_cast<size_t>(max_blocks_) * static_cast<size_t>(kKvDiskV4GroupsPerBlock)) {
                    L.v4_metas.resize(static_cast<size_t>(max_blocks_) * static_cast<size_t>(kKvDiskV4GroupsPerBlock));
                }
                kv_disk_encode_v4_wht_asym(
                    src_v, dst + kKvDiskHalfCodeBytes,
                    L.v4_metas.data() + static_cast<size_t>(blk) * static_cast<size_t>(kKvDiskV4GroupsPerBlock));
                std::memset(dst + kKvDiskHalfCodeBytes + kKvDiskV4CodeBytes, 0,
                            static_cast<size_t>(kKvDiskHalfCodeBytes - kKvDiskV4CodeBytes));
                L.block_is_k8v4[static_cast<size_t>(blk)] = 1u;
                ++batch_k8v4;
            } else {
                std::memcpy(dst + kKvDiskHalfCodeBytes, src_v, static_cast<size_t>(kKvDiskHalfCodeBytes));
                L.block_is_k8v4[static_cast<size_t>(blk)] = 0u;
                if (sink_prot) ++batch_sink;
            }
            if (quality_cfg_.crc32c_enabled) {
                L.block_crcs[static_cast<size_t>(blk)] = kv_disk_crc32c(dst, static_cast<size_t>(kKvDiskPageBytes));
                L.crc_valid[static_cast<size_t>(blk)] = 1u;
            }
        }
        if (batch_k8v4 > 0 || batch_sink > 0) {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.k8v4_encoded_blocks += batch_k8v4;
            counters_.sink_protected_blocks += batch_sink;
        }
        const uint64_t nbytes = static_cast<uint64_t>(n) * static_cast<uint64_t>(kKvDiskPageBytes);
        if (!file_.write_all(file_offset(layer_id, cur), h_flush_buf_, nbytes, err)) {
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_writes += 1;
            counters_.disk_write_blocks += static_cast<uint64_t>(n);
        }
        cur += n;
    }

    publish_flushed(layer_id, committed_blocks);
    return true;
}

bool KvDiskBacking::flush_all_layers(int64_t committed_blocks, int64_t min_batch, std::string& err) {
    if (!initialized_.load(std::memory_order_acquire)) {
        err = "kv_disk: flush_all_layers called before init";
        return false;
    }
    const int64_t target = kv_disk_lazy_flush_target(
        committed_blocks, quality_cfg_.lazy_spill_threshold_blocks, quality_cfg_.lazy_spill_enabled);
    if (target <= 0) {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.lazy_spill_skips += 1;
        return true;
    }
    for (int l = 0; l < n_layers_; ++l) {
        if (!layers_[static_cast<size_t>(l)].registered) continue;
        if (!flush_committed(l, target, min_batch, err)) return false;
    }
    return true;
}

bool KvDiskBacking::flush_from_stage(int layer_id, int64_t start_block, int64_t n_blocks, const int8_t* stage_k,
                                     const int8_t* stage_v, std::string& err) {
    if (n_blocks <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer_id < 0 || layer_id >= n_layers_) {
        err = "kv_disk: invalid layer in flush_from_stage";
        return false;
    }
    if (stage_k == nullptr || stage_v == nullptr) {
        err = "kv_disk: null stage buffer in flush_from_stage";
        return false;
    }
    LayerState& L = layers_[static_cast<size_t>(layer_id)];
    if (!L.registered || start_block < 0 || n_blocks < 0 || start_block > max_blocks_ || n_blocks > max_blocks_ - start_block) {
        err = "kv_disk: invalid range in flush_from_stage";
        return false;
    }

    int64_t off = 0;
    while (off < n_blocks) {
        const int64_t n = std::min<int64_t>(kKvDiskFlushBatchBlocks, n_blocks - off);
        uint64_t batch_k8v4 = 0;
        uint64_t batch_sink = 0;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = start_block + off + i;
            uint8_t* dst = h_flush_buf_ + static_cast<size_t>(i) * static_cast<size_t>(kKvDiskPageBytes);
            const size_t src_off = static_cast<size_t>(off + i) * static_cast<size_t>(kKvDiskHalfCodeBytes);
            std::memcpy(dst, stage_k + src_off, static_cast<size_t>(kKvDiskHalfCodeBytes));
            const bool sink_prot = kv_disk_is_protected_block(
                blk, start_block + n_blocks, quality_cfg_.sink_protect_blocks, quality_cfg_.tail_protect_blocks);
            if (quality_cfg_.codec == KvDiskCodec::K8V4WhtAsym && !sink_prot) {
                if (L.v4_metas.size() < static_cast<size_t>(max_blocks_) * static_cast<size_t>(kKvDiskV4GroupsPerBlock)) {
                    L.v4_metas.resize(static_cast<size_t>(max_blocks_) * static_cast<size_t>(kKvDiskV4GroupsPerBlock));
                }
                kv_disk_encode_v4_wht_asym(
                    stage_v + src_off, dst + kKvDiskHalfCodeBytes,
                    L.v4_metas.data() + static_cast<size_t>(blk) * static_cast<size_t>(kKvDiskV4GroupsPerBlock));
                std::memset(dst + kKvDiskHalfCodeBytes + kKvDiskV4CodeBytes, 0,
                            static_cast<size_t>(kKvDiskHalfCodeBytes - kKvDiskV4CodeBytes));
                if (blk < static_cast<int64_t>(L.block_is_k8v4.size())) L.block_is_k8v4[static_cast<size_t>(blk)] = 1u;
                ++batch_k8v4;
            } else {
                std::memcpy(dst + kKvDiskHalfCodeBytes, stage_v + src_off, static_cast<size_t>(kKvDiskHalfCodeBytes));
                if (blk < static_cast<int64_t>(L.block_is_k8v4.size())) L.block_is_k8v4[static_cast<size_t>(blk)] = 0u;
                if (sink_prot) ++batch_sink;
            }
            if (quality_cfg_.crc32c_enabled && blk < static_cast<int64_t>(L.block_crcs.size())) {
                L.block_crcs[static_cast<size_t>(blk)] = kv_disk_crc32c(dst, static_cast<size_t>(kKvDiskPageBytes));
                L.crc_valid[static_cast<size_t>(blk)] = 1u;
            }
        }
        if (batch_k8v4 > 0 || batch_sink > 0) {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.k8v4_encoded_blocks += batch_k8v4;
            counters_.sink_protected_blocks += batch_sink;
        }
        const uint64_t nbytes = static_cast<uint64_t>(n) * static_cast<uint64_t>(kKvDiskPageBytes);
        if (!file_.write_all(file_offset(layer_id, start_block + off), h_flush_buf_, nbytes, err)) {
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_writes += 1;
            counters_.disk_write_blocks += static_cast<uint64_t>(n);
        }
        off += n;
    }

    if (start_block + n_blocks > L.flushed_blocks) {
        publish_flushed(layer_id, start_block + n_blocks);
    }
    return true;
}

bool KvDiskBacking::stage_to_device(int layer_id, int64_t start_block, int64_t n_blocks, int8_t* stage_k,
                                    int8_t* stage_v, std::string& err) {
    if (n_blocks <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer_id < 0 || layer_id >= n_layers_) {
        err = "kv_disk: invalid layer in stage_to_device";
        return false;
    }
    if (stage_k == nullptr || stage_v == nullptr) {
        err = "kv_disk: null stage buffer in stage_to_device";
        return false;
    }
    const LayerState& L = layers_[static_cast<size_t>(layer_id)];
    if (!L.registered || start_block < 0 || n_blocks < 0 || start_block > max_blocks_ || n_blocks > max_blocks_ - start_block) {
        err = "kv_disk: invalid range in stage_to_device";
        return false;
    }

    const int64_t end_block = start_block + n_blocks;
    const int64_t disk_end = std::min(end_block, L.flushed_blocks);
    int64_t blk = start_block;

    while (blk < disk_end) {
        const int64_t n = std::min<int64_t>(staging_blocks_, disk_end - blk);
        const uint64_t nbytes = static_cast<uint64_t>(n) * static_cast<uint64_t>(kKvDiskPageBytes);
        if (!file_.read_all(file_offset(layer_id, blk), h_io_buf_, nbytes, err)) {
            latch_error(err);
            return false;
        }
        uint64_t local_crc_checks = 0;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cur_blk = blk + i;
            const uint8_t* src = h_io_buf_ + static_cast<size_t>(i) * static_cast<size_t>(kKvDiskPageBytes);
            if (quality_cfg_.crc32c_enabled && cur_blk < static_cast<int64_t>(L.crc_valid.size()) &&
                L.crc_valid[static_cast<size_t>(cur_blk)]) {
                const uint32_t got_crc = kv_disk_crc32c(src, static_cast<size_t>(kKvDiskPageBytes));
                ++local_crc_checks;
                if (got_crc != L.block_crcs[static_cast<size_t>(cur_blk)]) {
                    {
                        std::lock_guard<std::mutex> lk(cnt_mu_);
                        counters_.crc_checks += local_crc_checks;
                        counters_.crc_mismatches += 1;
                    }
                    err = "kv_disk: CRC32C integrity mismatch on stage_to_device layer " +
                          std::to_string(layer_id) + " block " + std::to_string(cur_blk);
                    latch_error(err);
                    return false;
                }
            }
            const size_t dst_off =
                static_cast<size_t>(blk - start_block + i) * static_cast<size_t>(kKvDiskHalfCodeBytes);
            std::memcpy(stage_k + dst_off, src, static_cast<size_t>(kKvDiskHalfCodeBytes));
            if (cur_blk < static_cast<int64_t>(L.block_is_k8v4.size()) && L.block_is_k8v4[static_cast<size_t>(cur_blk)]) {
                kv_disk_decode_v4_wht_asym(
                    src + kKvDiskHalfCodeBytes,
                    L.v4_metas.data() + static_cast<size_t>(cur_blk) * static_cast<size_t>(kKvDiskV4GroupsPerBlock),
                    stage_v + dst_off);
            } else {
                std::memcpy(stage_v + dst_off, src + kKvDiskHalfCodeBytes, static_cast<size_t>(kKvDiskHalfCodeBytes));
            }
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.crc_checks += local_crc_checks;
            counters_.disk_reads += 1;
            counters_.disk_read_blocks += static_cast<uint64_t>(n);
        }
        blk += n;
    }

    uint64_t local_ring_hits = 0;
    while (blk < end_block) {
        const int64_t slot = blk % ring_blocks_;
        const size_t src_off = static_cast<size_t>(slot) * static_cast<size_t>(kKvDiskHalfCodeBytes);
        const size_t dst_off = static_cast<size_t>(blk - start_block) * static_cast<size_t>(kKvDiskHalfCodeBytes);
        std::memcpy(stage_k + dst_off, L.ring_k + src_off, static_cast<size_t>(kKvDiskHalfCodeBytes));
        std::memcpy(stage_v + dst_off, L.ring_v + src_off, static_cast<size_t>(kKvDiskHalfCodeBytes));
        ++local_ring_hits;
        ++blk;
    }
    if (local_ring_hits > 0) {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.ring_hits += local_ring_hits;
    }
    return true;
}

bool KvDiskBacking::copy_tail_block_to_ring(int layer_id, int64_t tail_block, const int8_t* stage_k,
                                            const int8_t* stage_v) {
    if (!initialized_.load(std::memory_order_acquire) || layer_id < 0 || layer_id >= n_layers_) return false;
    if (stage_k == nullptr || stage_v == nullptr) return false;
    const LayerState& L = layers_[static_cast<size_t>(layer_id)];
    if (!L.registered || tail_block < 0 || tail_block >= max_blocks_) return false;

    const int64_t slot = tail_block % ring_blocks_;
    const size_t dst_off = static_cast<size_t>(slot) * static_cast<size_t>(kKvDiskHalfCodeBytes);
    std::memcpy(L.ring_k + dst_off, stage_k, static_cast<size_t>(kKvDiskHalfCodeBytes));
    std::memcpy(L.ring_v + dst_off, stage_v, static_cast<size_t>(kKvDiskHalfCodeBytes));
    return true;
}

bool KvDiskBacking::prepare_decode_pos(int64_t pos, int64_t page_size, std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || pos < 0 || page_size <= 0) return true;
    const int64_t blk = pos / page_size;
    const bool partial = (pos % page_size) != 0;

    // Wave s11p37: coalesce cnt_mu_ across all layers (2*n_layers -> 1 lock acquisition).
    uint64_t local_crc_checks = 0;
    uint64_t local_disk_reads = 0;
    auto flush_local_counters = [&]() {
        if (local_crc_checks > 0 || local_disk_reads > 0) {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.crc_checks += local_crc_checks;
            counters_.disk_reads += local_disk_reads;
            counters_.disk_read_blocks += local_disk_reads;
            local_crc_checks = 0;
            local_disk_reads = 0;
        }
    };

    for (int l = 0; l < n_layers_; ++l) {
        LayerState& L = layers_[static_cast<size_t>(l)];
        if (!L.registered || blk >= L.flushed_blocks) continue;
        if (partial) {
            if (!file_.read_all(file_offset(l, blk), h_io_buf_, static_cast<uint64_t>(kKvDiskPageBytes), err)) {
                flush_local_counters();
                latch_error(err);
                return false;
            }
            // Wave s11p34: verify CRC32C via explicit L.crc_valid[blk] (handles valid 0x00000000 CRC too).
            if (quality_cfg_.crc32c_enabled && static_cast<size_t>(blk) < L.crc_valid.size() &&
                L.crc_valid[static_cast<size_t>(blk)]) {
                const uint32_t got_crc = kv_disk_crc32c(h_io_buf_, static_cast<size_t>(kKvDiskPageBytes));
                const uint32_t exp_crc = L.block_crcs[static_cast<size_t>(blk)];
                ++local_crc_checks;
                if (got_crc != exp_crc) {
                    {
                        std::lock_guard<std::mutex> lk(cnt_mu_);
                        counters_.crc_checks += local_crc_checks;
                        counters_.crc_mismatches += 1;
                        counters_.disk_reads += local_disk_reads;
                        counters_.disk_read_blocks += local_disk_reads;
                    }
                    err = "kv_disk: CRC32C mismatch on partial-block rewind";
                    latch_error(err);
                    return false;
                }
            }
            const int64_t slot = blk % ring_blocks_;
            const size_t dst_off = static_cast<size_t>(slot) * static_cast<size_t>(kKvDiskHalfCodeBytes);
            std::memcpy(L.ring_k + dst_off, h_io_buf_, static_cast<size_t>(kKvDiskHalfCodeBytes));
            if (static_cast<size_t>(blk) < L.block_is_k8v4.size() && L.block_is_k8v4[static_cast<size_t>(blk)] != 0u) {
                kv_disk_decode_v4_wht_asym(
                    h_io_buf_ + kKvDiskHalfCodeBytes,
                    L.v4_metas.data() + static_cast<size_t>(blk) * static_cast<size_t>(kKvDiskV4GroupsPerBlock),
                    L.ring_v + dst_off);
            } else {
                std::memcpy(L.ring_v + dst_off, h_io_buf_ + kKvDiskHalfCodeBytes,
                            static_cast<size_t>(kKvDiskHalfCodeBytes));
            }
            ++local_disk_reads;
        }
        publish_flushed(l, blk);
    }
    flush_local_counters();
    return true;
}

void KvDiskBacking::reset_state() {
    error_latched_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        last_error_.clear();
    }
    if (h_doorbell_ != nullptr) {
        h_doorbell_->failed = 0;
        h_doorbell_->wait_abort = 0;
        h_doorbell_->layer = 0;
        h_doorbell_->miss_count = 0;
        h_doorbell_->ring_count = 0;
        std::atomic_thread_fence(std::memory_order_release);
    }
    for (int l = 0; l < static_cast<int>(layers_.size()); ++l) {
        publish_flushed(l, 0);
    }
}

void KvDiskBacking::rewind_blocks(int64_t new_blocks) {
    const int64_t target = std::max<int64_t>(0, new_blocks);
    for (int l = 0; l < static_cast<int>(layers_.size()); ++l) {
        publish_flushed(l, std::min(layers_[static_cast<size_t>(l)].flushed_blocks, target));
    }
}

void KvDiskBacking::latch_error(const std::string& msg) {
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        if (last_error_.empty()) last_error_ = msg;
    }
    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.io_errors += 1;
    }
    error_latched_.store(true, std::memory_order_release);
    if (h_doorbell_ != nullptr) {
        h_doorbell_->failed = 1;
        h_doorbell_->wait_abort = 1;
        std::atomic_thread_fence(std::memory_order_release);
    }
}

bool KvDiskBacking::has_error() const {
    if (error_latched_.load(std::memory_order_acquire)) return true;
    return h_doorbell_ != nullptr && h_doorbell_->failed != 0;
}

std::string KvDiskBacking::last_error() const {
    std::lock_guard<std::mutex> lk(err_mu_);
    return last_error_;
}

bool KvDiskBacking::truncate_backing_for_test(uint64_t bytes) {
    std::string err;
    if (!file_.truncate(bytes, err)) {
        latch_error(err);
        return false;
    }
    return true;
}

bool KvDiskBacking::corrupt_block_for_test(int layer_id, int64_t blk) {
    if (!initialized_.load(std::memory_order_acquire) || layer_id < 0 || layer_id >= n_layers_ ||
        blk < 0 || blk >= max_blocks_) {
        return false;
    }
    void* raw = strata::platform::DirectFileRw::alloc_aligned(static_cast<size_t>(kKvDiskPageBytes));
    if (raw == nullptr) return false;
    auto* buf = static_cast<uint8_t*>(raw);
    std::string err;
    const uint64_t off = file_offset(layer_id, blk);
    const bool ok = file_.read_all(off, buf, static_cast<size_t>(kKvDiskPageBytes), err) &&
                    ((buf[0] ^= 0x01u), file_.write_all(off, buf, static_cast<size_t>(kKvDiskPageBytes), err));
    strata::platform::DirectFileRw::free_aligned(raw);
    return ok;
}

void KvDiskBacking::set_quality_config(const KvDiskQualityConfig& cfg) {
    quality_cfg_ = cfg;
    if (quality_cfg_.codec == KvDiskCodec::K8V4WhtAsym) {
        for (auto& L : layers_) {
            if (L.registered &&
                L.v4_metas.size() < static_cast<size_t>(max_blocks_) * static_cast<size_t>(kKvDiskV4GroupsPerBlock)) {
                L.v4_metas.assign(static_cast<size_t>(max_blocks_) * static_cast<size_t>(kKvDiskV4GroupsPerBlock),
                                  KvDiskV4GroupMeta{});
            }
        }
    }
}

KvDiskDev KvDiskBacking::dev_for_layer(int layer_id) const {
    KvDiskDev d{};
    d.doorbell = d_doorbell_;
    d.miss_blocks = d_disk_blocks_;
    d.miss_slots = d_disk_slots_;
    d.ring_blocks = d_ring_blocks_arr_;
    d.ring_slots = d_ring_slots_arr_;
    d.staging_k = d_staging_k_;
    d.staging_v = d_staging_v_;
    d.flushed_blocks =
        (d_flushed_blocks_ != nullptr && layer_id >= 0 && layer_id < n_layers_) ? (d_flushed_blocks_ + layer_id)
                                                                                : nullptr;
    d.ring_capacity = ring_blocks_;
    d.max_blocks = max_blocks_;
    d.staging_blocks = staging_blocks_;
    d.n_layers = n_layers_;
    d.layer_id = layer_id;
    return d;
}

int64_t KvDiskBacking::flushed_blocks(int layer_id) const {
    if (layer_id < 0 || layer_id >= static_cast<int>(layers_.size())) return 0;
    return layers_[static_cast<size_t>(layer_id)].flushed_blocks;
}

KvDiskCounters KvDiskBacking::counters() const {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    return counters_;
}

void KvDiskBacking::reset_counters() {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_ = KvDiskCounters{};
}

void KvDiskBacking::note_ring_hits(uint64_t n) {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_.ring_hits += n;
}

void KvDiskBacking::note_zero_miss_fastpath() {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_.zero_miss_fastpaths += 1;
}

void KvDiskBacking::note_wait_timeout() {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_.wait_timeouts += 1;
}

void KvDiskBacking::worker_loop() {
    constexpr auto kYieldEvery = std::chrono::microseconds(50);
    constexpr auto kSpinBeforeSleep = std::chrono::milliseconds(200);
    uint64_t handled_seq = 0;
    uint32_t idle_spins = 0;
    auto idle_since = std::chrono::steady_clock::now();
    auto yield_at = idle_since + kYieldEvery;

    while (!stop_requested_.load(std::memory_order_acquire)) {
        const uint64_t req = h_doorbell_->req_seq;
        if (req == handled_seq) {
            STRATA_KV_DISK_PAUSE();
            if ((++idle_spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (now - idle_since < kSpinBeforeSleep) {
                if (now >= yield_at) {
                    std::this_thread::yield();
                    yield_at = now + kYieldEvery;
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            continue;
        }
        idle_spins = 0;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t layer = h_doorbell_->layer;
        const uint32_t count = h_doorbell_->miss_count;
        try {
            handle_read_batch(layer, count);
        } catch (...) {
            error_latched_.store(true, std::memory_order_release);
            if (h_doorbell_ != nullptr) {
                h_doorbell_->failed = 1;
                h_doorbell_->wait_abort = 1;
            }
        }
        handled_seq = req;
        std::atomic_thread_fence(std::memory_order_release);
        h_doorbell_->done_seq = req;
        idle_since = std::chrono::steady_clock::now();
        yield_at = idle_since + kYieldEvery;
    }
}

void KvDiskBacking::handle_read_batch(uint32_t layer, uint32_t count) {
    if (error_latched_.load(std::memory_order_acquire)) {
        h_doorbell_->failed = 1;
        h_doorbell_->wait_abort = 1;
        return;
    }
    if (layer >= static_cast<uint32_t>(n_layers_) || count == 0 || static_cast<int64_t>(count) > staging_blocks_) {
        latch_error("kv_disk: invalid read request metadata from GPU");
        return;
    }
    const LayerState& L = layers_[static_cast<size_t>(layer)];
    if (!L.registered) {
        latch_error("kv_disk: read requested for unregistered layer");
        return;
    }

    bool read_ok = true;
    std::string first_err;
    uint32_t next_submit = 0;
    uint32_t completed = 0;
    std::string err;

    while (completed < count) {
        while (read_ok && next_submit < count && (next_submit - completed) < kKvDiskMaxReadInFlight) {
            const int32_t blk = h_disk_blocks_[next_submit];
            if (blk < 0 || static_cast<int64_t>(blk) >= L.flushed_blocks) {
                read_ok = false;
                first_err = "kv_disk: read requested for out-of-range or un-flushed block " + std::to_string(blk);
                break;
            }
            uint8_t* dst = h_io_buf_ + static_cast<size_t>(next_submit) * static_cast<size_t>(kKvDiskPageBytes);
            if (!file_.submit(file_offset(static_cast<int>(layer), blk), dst, static_cast<uint32_t>(kKvDiskPageBytes),
                              static_cast<uint64_t>(next_submit), err)) {
                read_ok = false;
                first_err = "kv_disk: DirectFileRw::submit failed: " + err;
                break;
            }
            ++next_submit;
        }

        if (completed == next_submit && !read_ok) break;

        strata::platform::Completion comps[64];
        const int n = file_.wait(comps, 64, 5000);
        if (n < 0) {
            read_ok = false;
            if (first_err.empty()) first_err = "kv_disk: DirectFileRw::wait failed";
            break;
        }
        if (n == 0) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: worker stopped during pending read";
                break;
            }
            continue;
        }
        for (int j = 0; j < n; ++j) {
            if (comps[j].tag == strata::platform::DirectFileRw::WAKE_TAG) continue;
            if (!comps[j].ok || comps[j].bytes != static_cast<uint32_t>(kKvDiskPageBytes)) {
                read_ok = false;
                if (first_err.empty()) {
                    first_err = "kv_disk: short or failed disk read (bytes=" + std::to_string(comps[j].bytes) +
                                ", ok=" + std::to_string(comps[j].ok ? 1 : 0) + ")";
                }
            }
            ++completed;
        }
    }

    if (!read_ok) {
        latch_error(first_err);
        return;
    }

    const LayerState& Lr = layers_[static_cast<size_t>(layer)];
    uint64_t local_crc_checks = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const int64_t blk = static_cast<int64_t>(h_disk_blocks_[i]);
        const uint8_t* src = h_io_buf_ + static_cast<size_t>(i) * static_cast<size_t>(kKvDiskPageBytes);
        if (quality_cfg_.crc32c_enabled && blk >= 0 && blk < static_cast<int64_t>(Lr.crc_valid.size()) &&
            Lr.crc_valid[static_cast<size_t>(blk)]) {
            const uint32_t got_crc = kv_disk_crc32c(src, static_cast<size_t>(kKvDiskPageBytes));
            ++local_crc_checks;
            if (got_crc != Lr.block_crcs[static_cast<size_t>(blk)]) {
                {
                    std::lock_guard<std::mutex> lk(cnt_mu_);
                    counters_.crc_checks += local_crc_checks;
                    counters_.crc_mismatches += 1;
                }
                latch_error("kv_disk: CRC32C integrity mismatch on async read layer " +
                            std::to_string(layer) + " block " + std::to_string(blk));
                return;
            }
        }
        const size_t dst_off = static_cast<size_t>(i) * static_cast<size_t>(kKvDiskHalfCodeBytes);
        std::memcpy(h_staging_k_ + dst_off, src, static_cast<size_t>(kKvDiskHalfCodeBytes));
        if (blk >= 0 && blk < static_cast<int64_t>(Lr.block_is_k8v4.size()) && Lr.block_is_k8v4[static_cast<size_t>(blk)]) {
            kv_disk_decode_v4_wht_asym(
                src + kKvDiskHalfCodeBytes,
                Lr.v4_metas.data() + static_cast<size_t>(blk) * static_cast<size_t>(kKvDiskV4GroupsPerBlock),
                h_staging_v_ + dst_off);
        } else {
            std::memcpy(h_staging_v_ + dst_off, src + kKvDiskHalfCodeBytes, static_cast<size_t>(kKvDiskHalfCodeBytes));
        }
    }
    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.crc_checks += local_crc_checks;
        counters_.disk_reads += 1;
        counters_.disk_read_blocks += static_cast<uint64_t>(count);
    }
}

}  // namespace strata::kernels
