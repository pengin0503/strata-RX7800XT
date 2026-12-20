// include/strata/core/device.hpp - P2.S1: the device arena and the runtime's device facts.
//
// `DeviceArena` is ONE cudaMalloc per planner region with bump sub-allocation below it and no frees.  That is
// not a simplification for the first version: the memory plan from P1.S9 is fixed at startup, so the set of
// regions and their sizes is known before anything is allocated, and an allocator that can free would be
// solving a problem the engine does not have while adding fragmentation and failure modes it does.
//
// The reason to get this in early is that the VRAM budget is the binding constraint of the whole design
// (5.95 GB pooled between KV and the expert cache, 33.97 GB of experts in DRAM).  A runtime that discovers at
// token 4000 that it has overcommitted has already lost; the plan is printed against `cudaMemGetInfo` at
// startup so the discrepancy is visible immediately.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

struct DeviceInfo {
    int ordinal = -1;
    std::string name;
    int cc_major = 0, cc_minor = 0;
    uint64_t total_bytes = 0;      // as reported by cudaMemGetInfo at query time
    uint64_t free_bytes = 0;
    int driver_version = 0, runtime_version = 0;
    int multi_processor_count = 0;
    std::string arch;              // HIP: gcnArchName without its feature suffix ("gfx1201"); empty on CUDA
};

// HIP builds: whether GPU `ordinal` can run this binary - its architecture must be one the binary was COMPILED
// for (STRATA_HIP_ARCHS, set by cmake/hip_backend.cmake) and it must run wave32.  "" when it can (or when there
// is no such device: the caller's own device errors apply), else the reason in a sentence.  A binary carried to
// another card would otherwise fail later with "invalid device function".  CUDA builds: always "".
std::string gpu_arch_problem(int ordinal);

// The GPU architectures this binary was compiled for ("gfx1100,gfx1201"); "" on CUDA builds.
const char* compiled_gpu_archs();

// How many devices the runtime enumerates, numbered as HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES number them; 0 when
// there is none (or no usable runtime).  `device_info` throws on a card this binary cannot run, so a caller that LISTS
// every card - the ones it has no code for included (`strata-device --list-devices`) - counts them with this first.
int device_count();

// One line per device for `strata-device --list-devices`, without the arch check that `device_info` applies:
// "arch gfx1201, 15.9 GiB" (HIP) or "compute capability 12.0, 11.9 GiB" (CUDA), plus the device's name.  false when
// the runtime cannot describe it.
bool device_summary(int ordinal, std::string& name, std::string& detail);

// STRATA_PRIMARY_DEVICE (generate.cpp): the ordinal the engine's own session runs on; 0 = the runtime's first
// visible device (upstream's behavior).  The Windows HIP runtime enumerates the cards in a fixed order no
// HIP_VISIBLE_DEVICES list can change (it only filters), so a PC whose faster card comes second could not run
// the model on it while the first card served as a helper.  The helper expert caches and the peer tier must
// live on another device.  Set once, before any context exists.
void set_primary_device(int ordinal);
int primary_device();

// Switches the calling thread's active GPU to `ordinal` only when it differs from the thread's current device,
// avoiding redundant `cudaSetDevice`/`hipSetDevice` driver lock acquisitions on repeated calls.
void ensure_device(int ordinal);

// Throws when there is no CUDA device.  The engine targets sm_120 specifically and must say so rather than
// run slowly on something else: `CMakeLists.txt` already refuses to COMPILE for another architecture, and
// this is the matching check at run time (a binary can be carried to a different machine).
DeviceInfo device_info(int ordinal = 0);

/// "" when this build has device code for the current device, else CUDA's error: a build for other GPUs would
/// otherwise fail at its first kernel launch, with nothing that names the cause.
std::string device_code_error();

class CudaError : public std::runtime_error {
public:
    CudaError(const std::string& what, int code) : std::runtime_error(what), code_(code) {}
    int code() const { return code_; }

private:
    int code_;
};

// Lightweight RAII non-timing synchronization event (`cudaEventDisableTiming` / `hipEventDisableTiming`).
// Disabling timing avoids ROCm/HIP hardware GPU timestamp writes on every event record across all models/quants.
class SyncEvent {
public:
    explicit SyncEvent(int ordinal = -1, bool blocking_sync = false);
    ~SyncEvent();
    SyncEvent(const SyncEvent&) = delete;
    SyncEvent& operator=(const SyncEvent&) = delete;
    SyncEvent(SyncEvent&& other) noexcept;
    SyncEvent& operator=(SyncEvent&& other) noexcept;

    void record(void* stream = nullptr) const;
    void wait_on(void* stream) const;
    void synchronize() const;
    bool is_ready() const;

    void* native_handle() const noexcept { return handle_; }
    int ordinal() const noexcept { return ordinal_; }
    bool valid() const noexcept { return handle_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

private:
    void* handle_ = nullptr;
    int ordinal_ = 0;
};

class SyncEventPool;

// Move-only RAII lease for a pooled `cudaEventDisableTiming` sync event.
// Returns the event to `SyncEventPool` on destruction instead of destroying/recreating HSA signals per call.
class PooledSyncEvent {
public:
    PooledSyncEvent() noexcept = default;
    PooledSyncEvent(SyncEventPool* pool, void* handle, int ordinal) noexcept
        : pool_(pool), handle_(handle), ordinal_(ordinal) {}
    ~PooledSyncEvent();
    PooledSyncEvent(const PooledSyncEvent&) = delete;
    PooledSyncEvent& operator=(const PooledSyncEvent&) = delete;
    PooledSyncEvent(PooledSyncEvent&& other) noexcept;
    PooledSyncEvent& operator=(PooledSyncEvent&& other) noexcept;

    void record(void* stream = nullptr) const;
    void wait_on(void* stream) const;
    void synchronize() const;
    bool is_ready() const;

    void* native_handle() const noexcept { return handle_; }
    int ordinal() const noexcept { return ordinal_; }
    bool valid() const noexcept { return handle_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

private:
    SyncEventPool* pool_ = nullptr;
    void* handle_ = nullptr;
    int ordinal_ = 0;
};

// Per-device bounded pool of reusable `cudaEventDisableTiming` sync events.
// Eliminates per-call event create/destroy churn and ROCm/HIP driver timestamp overhead.
class SyncEventPool {
public:
    static constexpr int kMaxDevices = 16;
    static constexpr std::size_t kMaxEventsPerDevice = 64;

    static SyncEventPool& instance();

    PooledSyncEvent acquire(int ordinal = -1);
    void release(void* handle, int ordinal) noexcept;
    void drain() noexcept;

private:
    SyncEventPool() = default;
    ~SyncEventPool() = default;
    SyncEventPool(const SyncEventPool&) = delete;
    SyncEventPool& operator=(const SyncEventPool&) = delete;
};

SyncEventPool& sync_event_pool();

// Lightweight RAII non-blocking stream (`cudaStreamNonBlocking` / `hipStreamNonBlocking`).
// Prevents implicit synchronization with the legacy default stream (stream 0) on ROCm/HIP and CUDA.
class NonBlockingStream {
public:
    explicit NonBlockingStream(int ordinal = -1);
    ~NonBlockingStream();
    NonBlockingStream(const NonBlockingStream&) = delete;
    NonBlockingStream& operator=(const NonBlockingStream&) = delete;
    NonBlockingStream(NonBlockingStream&& other) noexcept;
    NonBlockingStream& operator=(NonBlockingStream&& other) noexcept;

    void synchronize() const;
    void wait_event(void* event) const;
    void wait_event(const SyncEvent& event) const;
    void wait_event(const PooledSyncEvent& event) const;
    bool is_ready() const;

    void* native_handle() const noexcept { return handle_; }
    int ordinal() const noexcept { return ordinal_; }
    bool valid() const noexcept { return handle_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

private:
    void* handle_ = nullptr;
    int ordinal_ = 0;
};

// One cudaMalloc, bump-allocated below.  `poison` fills new allocations with a NaN-ish pattern in a debug
// build so that reading uninitialised VRAM gives a NaN rather than a plausible number - the same reasoning as
// the harness work in Phase 1: a wrong value that looks right is the expensive kind.
class DeviceArena {
public:
    explicit DeviceArena(uint64_t bytes, int ordinal = 0, bool poison = false);
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    // `align` must be a power of two; 256 keeps every sub-allocation at a sector boundary.
    void* alloc(uint64_t bytes, uint64_t align = 256);

    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return used_; }
    uint64_t peak() const { return used_; }        // no frees, so used IS the peak
    int ordinal() const { return ordinal_; }
    void* base() const { return base_; }

private:
    void* base_ = nullptr;
    uint64_t capacity_ = 0, used_ = 0;
    int ordinal_ = 0;
    bool poison_ = false;
};

}  // namespace strata::core
