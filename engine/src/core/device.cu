// src/core/device.cu - P2.S1: the CUDA side of the runtime core.
#include "strata/core/device.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <limits>
#include <cstring>
#include <mutex>
#include <string_view>
#include <thread>

#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp"
#endif

namespace strata::core {

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw CudaError(std::string(what) + ": " + cudaGetErrorString(e), (int) e);
    }
}

inline void spin_pause() noexcept {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// A NaN pattern, not zero.  Zeros read from uninitialised memory are indistinguishable from real zeros in a
// dequantized weight or a masked attention score, which is exactly the kind of wrong-but-plausible value the
// Phase 1 harnesses kept catching.
#if !defined(STRATA_GPU_METAL)
__global__ __launch_bounds__(256) void poison_kernel_vec4(uint4* p, uint64_t n_vec4) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vec4) p[i] = make_uint4(0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u);
}

__global__ __launch_bounds__(256) void poison_kernel_tail(uint32_t* p, uint64_t n_u32) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_u32) p[i] = 0x7fc00000u;
}
#endif

#if defined(STRATA_USE_HIP)
#if !defined(STRATA_HIP_ARCHS)
#error "STRATA_HIP_ARCHS (the compiled HIP architectures) is set by cmake/hip_backend.cmake"
#endif
// "gfx1201:sramecc-:xnack-" -> "gfx1201"
std::string_view base_arch_view(const char* gcn_arch_name) noexcept {
    if (!gcn_arch_name) return {};
    std::string_view arch(gcn_arch_name);
    const size_t colon = arch.find(':');
    if (colon != std::string_view::npos) arch = arch.substr(0, colon);
    return arch;
}

std::string base_arch(const char* gcn_arch_name) {
    return std::string(base_arch_view(gcn_arch_name));
}

bool compiled_for(std::string_view arch) noexcept {
    if (arch.empty()) return false;
    constexpr std::string_view list(STRATA_HIP_ARCHS);
    size_t a = 0;
    while (a <= list.size()) {
        size_t b = list.find(',', a);
        if (b == std::string_view::npos) b = list.size();
        std::string_view tok = list.substr(a, b - a);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (tok == arch) return true;
        a = b + 1;
    }
    return false;
}

std::string arch_problem(const cudaDeviceProp& p, int ordinal) {
    const std::string_view arch_sv = base_arch_view(p.gcnArchName);
    if (compiled_for(arch_sv) && p.warpSize == 32) {
        return "";
    }
    const std::string arch(arch_sv);
    const std::string card = "GPU " + std::to_string(ordinal) + " (" + p.name + ", " + arch + ")";
    if (!compiled_for(arch_sv)) {
        return card + " is not an architecture this Strata engine was compiled for (" + STRATA_HIP_ARCHS +
               "); compile it for this card (./setup.sh --backend hip, or -DCMAKE_HIP_ARCHITECTURES=" + arch +
               ", docs/AMD_HIP.md) or choose another GPU with HIP_VISIBLE_DEVICES";
    }
    if (p.warpSize != 32) {
        return card + " runs wave" + std::to_string(p.warpSize) + "; Strata's HIP kernels need wave32";
    }
    return "";
}
#endif

}  // namespace

namespace detail {

// Lock-free cached device count (-1 = uninitialized, > 0 = cached).
// Device visibility (HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES) is immutable for a process once initialized;
// zero or error results are intentionally not cached so transient/no-device error paths preserve exact semantics.
cudaError_t cached_device_count(int& out) {
    static std::atomic<int> cached{-1};
    const int v = cached.load(std::memory_order_acquire);
    if (v > 0) {
        out = v;
        return cudaSuccess;
    }
    int count = 0;
    const cudaError_t e = cudaGetDeviceCount(&count);
    if (e == cudaSuccess && count > 0) {
        cached.store(count, std::memory_order_release);
    }
    out = count;
    return e;
}

// Lock-free per-device cudaDeviceProp cache (0 = empty, 1 = populating, 2 = ready).
// Avoids repeated driver round-trips on device_summary / gpu_arch_problem / device_info / budget_adapter.
cudaError_t cached_device_properties(int ordinal, cudaDeviceProp& out) {
    constexpr int kMaxCachedDevices = 16;
    static cudaDeviceProp props[kMaxCachedDevices]{};
    static std::atomic<int> state[kMaxCachedDevices]{};
    if (ordinal < 0 || ordinal >= kMaxCachedDevices) {
        return cudaGetDeviceProperties(&out, ordinal);
    }
    int st = state[ordinal].load(std::memory_order_acquire);
    if (st == 2) {
        out = props[ordinal];
        return cudaSuccess;
    }
    int expected = 0;
    if (state[ordinal].compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        cudaDeviceProp tmp{};
        const cudaError_t e = cudaGetDeviceProperties(&tmp, ordinal);
        if (e == cudaSuccess) {
            props[ordinal] = tmp;
            state[ordinal].store(2, std::memory_order_release);
            out = tmp;
        } else {
            state[ordinal].store(0, std::memory_order_release);
        }
        return e;
    }
    while ((st = state[ordinal].load(std::memory_order_acquire)) == 1) {
        spin_pause();
    }
    if (st == 2) {
        out = props[ordinal];
        return cudaSuccess;
    }
    return cudaGetDeviceProperties(&out, ordinal);
}

// Lock-free cache for process-immutable driver & runtime versions (0 = empty, 1 = populating, 2 = ready).
cudaError_t cached_runtime_versions(int& driver_ver, int& runtime_ver, const char** failed_api = nullptr) {
    static int g_driver = 0;
    static int g_runtime = 0;
    static std::atomic<int> state{0};

    int st = state.load(std::memory_order_acquire);
    if (st == 2) {
        driver_ver = g_driver;
        runtime_ver = g_runtime;
        return cudaSuccess;
    }
    int expected = 0;
    if (state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        int drv = 0;
        int rt = 0;
        cudaError_t e = cudaDriverGetVersion(&drv);
        if (e != cudaSuccess && failed_api) *failed_api = "cudaDriverGetVersion";
        if (e == cudaSuccess) {
            e = cudaRuntimeGetVersion(&rt);
            if (e != cudaSuccess && failed_api) *failed_api = "cudaRuntimeGetVersion";
        }
        if (e == cudaSuccess) {
            g_driver = drv;
            g_runtime = rt;
            state.store(2, std::memory_order_release);
            driver_ver = drv;
            runtime_ver = rt;
        } else {
            state.store(0, std::memory_order_release);
        }
        return e;
    }
    while ((st = state.load(std::memory_order_acquire)) == 1) {
        spin_pause();
    }
    if (st == 2) {
        driver_ver = g_driver;
        runtime_ver = g_runtime;
        return cudaSuccess;
    }
    cudaError_t e = cudaDriverGetVersion(&driver_ver);
    if (e == cudaSuccess) e = cudaRuntimeGetVersion(&runtime_ver);
    return e;
}

// Avoids redundant cudaSetDevice/hipSetDevice driver lock acquisitions when the calling thread
// is already bound to `ordinal`. Safe even if external callers invoke cudaSetDevice directly,
// because cudaGetDevice/hipGetDevice reads the runtime's own thread-local device state.
cudaError_t ensure_device_err(int ordinal) {
    int cur = -1;
    const cudaError_t ge = cudaGetDevice(&cur);
    if (ge == cudaSuccess && cur == ordinal) {
        return cudaSuccess;
    }
    if (ge != cudaSuccess) {
        (void) cudaGetLastError();
    }
    return cudaSetDevice(ordinal);
}

int resolve_ordinal(int ordinal) noexcept {
    if (ordinal >= 0) return ordinal;
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess && cur >= 0) {
        return cur;
    }
    (void) cudaGetLastError();
    return primary_device();
}

struct alignas(64) DeviceEventBucket {
    std::mutex mu;
    std::vector<void*> free_events;
};

DeviceEventBucket& event_bucket(int ordinal) {
    static DeviceEventBucket buckets[SyncEventPool::kMaxDevices];
    return buckets[ordinal];
}

}  // namespace detail

const char* compiled_gpu_archs() {
#if defined(STRATA_USE_HIP)
    return STRATA_HIP_ARCHS;
#else
    return "";
#endif
}

int device_count() {
    int count = 0;
    if (detail::cached_device_count(count) != cudaSuccess) {   // HIP without a usable device reports an error, not 0
        cudaGetLastError();
        return 0;
    }
    return count < 0 ? 0 : count;
}

// STRATA_PRIMARY_DEVICE: see the declaration in device.hpp.  0 = upstream's behavior (the runtime's first
// visible device).  Set once, before any context exists, by generate.cpp's STRATA_PRIMARY_DEVICE handling.
static std::atomic<int> g_primary_device{0};

void set_primary_device(int ordinal) { g_primary_device.store(ordinal, std::memory_order_relaxed); }
int primary_device() { return g_primary_device.load(std::memory_order_relaxed); }

void ensure_device(int ordinal) {
    check(detail::ensure_device_err(ordinal), "cudaSetDevice");
}

bool device_summary(int ordinal, std::string& name, std::string& detail_str) {
    cudaDeviceProp p{};
    if (ordinal < 0 || ordinal >= device_count() || detail::cached_device_properties(ordinal, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    char buf[160];
#if defined(STRATA_USE_HIP)
    std::snprintf(buf, sizeof(buf), "arch %s, %.1f GiB, wave%d", base_arch(p.gcnArchName).c_str(),
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024), p.warpSize);
#else
    std::snprintf(buf, sizeof(buf), "compute capability %d.%d, %.1f GiB", p.major, p.minor,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
#endif
    name = p.name;
    detail_str = buf;
    return true;
}

}  // namespace strata::core

namespace strata::core {

std::string gpu_arch_problem(int ordinal) {
#if defined(STRATA_USE_HIP)
    int count = 0;
    if (detail::cached_device_count(count) != cudaSuccess || ordinal < 0 || ordinal >= count) {
        cudaGetLastError();
        return "";
    }
    cudaDeviceProp p{};
    if (detail::cached_device_properties(ordinal, p) != cudaSuccess) {
        cudaGetLastError();
        return "";
    }
    return arch_problem(p, ordinal);
#else
    (void) ordinal;
    return "";
#endif
}

std::string device_code_error() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return "";   // gpu_arch_problem() checks the HIP architectures against STRATA_HIP_ARCHS, before this point
#else
    // every .cu of the engine is compiled for the same CMAKE_CUDA_ARCHITECTURES, so this kernel stands for all
    cudaFuncAttributes a{};
    const cudaError_t e = cudaFuncGetAttributes(&a, poison_kernel_vec4);
    if (e == cudaSuccess) return {};
    cudaGetLastError();
    return cudaGetErrorString(e);
#endif
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(detail::cached_device_count(count), "cudaGetDeviceCount");
    if (count == 0) {
#if defined(STRATA_USE_HIP)
        throw CudaError(std::string("no HIP device is present; this engine was compiled for ") + STRATA_HIP_ARCHS, -1);
#else
        throw CudaError("no CUDA device is present; Strata needs an NVIDIA GPU (RTX 20 series or newer)", -1);
#endif
    }
    if (ordinal < 0 || ordinal >= count) {
        throw CudaError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    ensure_device(ordinal);

    cudaDeviceProp p{};
    check(detail::cached_device_properties(ordinal, p), "cudaGetDeviceProperties");
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.multi_processor_count = p.multiProcessorCount;

    size_t free_b = 0, total_b = 0;
    check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    d.free_bytes = free_b;
    d.total_bytes = total_b;

    const char* ver_api = "cudaRuntimeGetVersion";
    check(detail::cached_runtime_versions(d.driver_version, d.runtime_version, &ver_api), ver_api);

    // The engine supports compute capability 7.5 and newer (Turing: the QSA scorer's tf32 mma has a portable
    // fp32-FMA fallback below sm_80, the tensor-core prompt kernels refuse and fall back).  Compiling for a
    // supported arch is enforced by CMake; RUNNING on an older card is caught here, because a binary can be carried
    // to a machine with an older card and would otherwise silently take whatever path the driver chose.  The HIP
    // backend checks the card against the architectures the binary was compiled for (and wave32).
#if defined(STRATA_HIP_GFX906)
    {
        std::string arch(p.gcnArchName);
        if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
        d.arch = arch;
    }
    if (p.gcnArchName[0] != 0) d.name += std::string(" (") + p.gcnArchName + ")";
#elif defined(STRATA_USE_HIP)
    d.arch = base_arch(p.gcnArchName);
    if (const std::string why = arch_problem(p, ordinal); !why.empty()) throw CudaError(why, -1);
#else
    // #236: the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON: Pascal sm_60, Volta sm_70) runs on the cards it
    // was built for - refusing them below 7.5 there made the flag useless; the release engine keeps 7.5
#if defined(STRATA_EXPERIMENTAL_SM60)
    constexpr int kMinCc = 60;
    const char* const kNeed = "6.0 or newer (this is the experimental Pascal / Volta build)";
#else
    constexpr int kMinCc = 75;
    const char* const kNeed = "7.5 or newer (RTX 20 / 30 / 40 / 50 series)";
#endif
    if (d.cc_major * 10 + d.cc_minor < kMinCc) {
        throw CudaError("device " + d.name + " reports compute capability " + std::to_string(d.cc_major) +
                            "." + std::to_string(d.cc_minor) + "; Strata needs compute capability " + kNeed,
                        -1);
    }
#endif
#if defined(__HIP_PLATFORM_AMD__)
    if (d.arch == "gfx1101") {
        static std::atomic<bool> w10_gfs_logged{false};
        if (!w10_gfs_logged.exchange(true, std::memory_order_relaxed)) {
            namespace gfs = strata::kernels::w10_gpu_flag_sync_sdma_q8;
            const bool enabled = gfs::env_enabled();
            const bool capture_safe = gfs::GpuAtomicFlagRing::is_capture_safe();
            std::fprintf(stderr,
                         "strata: [w10_gpu_flag_sync_sdma_q8][device] enabled=%d capture_safe=%d "
                         "flag_bytes=%zu host_poll_syncs=%u SCR=%zuB\n",
                         enabled ? 1 : 0, capture_safe ? 1 : 0,
                         gfs::GpuAtomicFlagRing::total_flag_bytes(),
                         gfs::kHostPollSyncs, gfs::kScratchBytes);
        }
    }
#endif
    return d;
}

// --- Non-timing sync events, reusable event pool, and non-blocking streams ---

SyncEvent::SyncEvent(int ordinal, bool blocking_sync) {
#if defined(STRATA_GPU_METAL)
    ordinal_ = ordinal >= 0 ? ordinal : primary_device();
    (void) blocking_sync;
#else
    ordinal_ = detail::resolve_ordinal(ordinal);
    ensure_device(ordinal_);
    cudaEvent_t ev = nullptr;
    const unsigned int flags = cudaEventDisableTiming | (blocking_sync ? cudaEventBlockingSync : 0u);
    check(cudaEventCreateWithFlags(&ev, flags), "cudaEventCreateWithFlags");
    handle_ = (void*) ev;
#endif
}

SyncEvent::~SyncEvent() {
#if !defined(STRATA_GPU_METAL)
    if (handle_) {
        (void) cudaEventDestroy((cudaEvent_t) handle_);
        handle_ = nullptr;
    }
#endif
}

SyncEvent::SyncEvent(SyncEvent&& other) noexcept : handle_(other.handle_), ordinal_(other.ordinal_) {
    other.handle_ = nullptr;
}

SyncEvent& SyncEvent::operator=(SyncEvent&& other) noexcept {
    if (this != &other) {
#if !defined(STRATA_GPU_METAL)
        if (handle_) (void) cudaEventDestroy((cudaEvent_t) handle_);
#endif
        handle_ = other.handle_;
        ordinal_ = other.ordinal_;
        other.handle_ = nullptr;
    }
    return *this;
}

void SyncEvent::record(void* stream) const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) throw CudaError("SyncEvent::record on empty event", -1);
    check(cudaEventRecord((cudaEvent_t) handle_, (cudaStream_t) stream), "cudaEventRecord");
#else
    (void) stream;
#endif
}

void SyncEvent::wait_on(void* stream) const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) throw CudaError("SyncEvent::wait_on on empty event", -1);
    check(cudaStreamWaitEvent((cudaStream_t) stream, (cudaEvent_t) handle_, 0), "cudaStreamWaitEvent");
#else
    (void) stream;
#endif
}

void SyncEvent::synchronize() const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) throw CudaError("SyncEvent::synchronize on empty event", -1);
    check(cudaEventSynchronize((cudaEvent_t) handle_), "cudaEventSynchronize");
#endif
}

bool SyncEvent::is_ready() const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) return true;
    const cudaError_t e = cudaEventQuery((cudaEvent_t) handle_);
    if (e == cudaSuccess) return true;
    if (e == cudaErrorNotReady) return false;
    check(e, "cudaEventQuery");
#endif
    return true;
}

PooledSyncEvent::~PooledSyncEvent() {
    if (pool_ && handle_) {
        pool_->release(handle_, ordinal_);
        handle_ = nullptr;
        pool_ = nullptr;
    }
}

PooledSyncEvent::PooledSyncEvent(PooledSyncEvent&& other) noexcept
    : pool_(other.pool_), handle_(other.handle_), ordinal_(other.ordinal_) {
    other.pool_ = nullptr;
    other.handle_ = nullptr;
}

PooledSyncEvent& PooledSyncEvent::operator=(PooledSyncEvent&& other) noexcept {
    if (this != &other) {
        if (pool_ && handle_) pool_->release(handle_, ordinal_);
        pool_ = other.pool_;
        handle_ = other.handle_;
        ordinal_ = other.ordinal_;
        other.pool_ = nullptr;
        other.handle_ = nullptr;
    }
    return *this;
}

void PooledSyncEvent::record(void* stream) const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) throw CudaError("PooledSyncEvent::record on empty event", -1);
    check(cudaEventRecord((cudaEvent_t) handle_, (cudaStream_t) stream), "cudaEventRecord");
#else
    (void) stream;
#endif
}

void PooledSyncEvent::wait_on(void* stream) const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) throw CudaError("PooledSyncEvent::wait_on on empty event", -1);
    check(cudaStreamWaitEvent((cudaStream_t) stream, (cudaEvent_t) handle_, 0), "cudaStreamWaitEvent");
#else
    (void) stream;
#endif
}

void PooledSyncEvent::synchronize() const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) throw CudaError("PooledSyncEvent::synchronize on empty event", -1);
    check(cudaEventSynchronize((cudaEvent_t) handle_), "cudaEventSynchronize");
#endif
}

bool PooledSyncEvent::is_ready() const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) return true;
    const cudaError_t e = cudaEventQuery((cudaEvent_t) handle_);
    if (e == cudaSuccess) return true;
    if (e == cudaErrorNotReady) return false;
    check(e, "cudaEventQuery");
#endif
    return true;
}

SyncEventPool& SyncEventPool::instance() {
    // Process-lifetime singleton; intentionally does not destroy events in a static destructor after
    // ROCm/CUDA runtime teardown. Call drain() explicitly before runtime unload if deterministic cleanup is needed.
    static SyncEventPool pool;
    return pool;
}

SyncEventPool& sync_event_pool() {
    return SyncEventPool::instance();
}

PooledSyncEvent SyncEventPool::acquire(int ordinal) {
#if defined(STRATA_GPU_METAL)
    return PooledSyncEvent(this, nullptr, ordinal >= 0 ? ordinal : primary_device());
#else
    const int dev = detail::resolve_ordinal(ordinal);
    if (dev >= 0 && dev < kMaxDevices) {
        auto& bucket = detail::event_bucket(dev);
        std::lock_guard<std::mutex> lock(bucket.mu);
        if (!bucket.free_events.empty()) {
            void* ev = bucket.free_events.back();
            bucket.free_events.pop_back();
            return PooledSyncEvent(this, ev, dev);
        }
    }
    ensure_device(dev);
    cudaEvent_t ev = nullptr;
    check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    return PooledSyncEvent(this, (void*) ev, dev);
#endif
}

void SyncEventPool::release(void* handle, int ordinal) noexcept {
#if !defined(STRATA_GPU_METAL)
    if (!handle) return;
    int cur_dev = -1;
    if (ordinal >= 0 && ordinal < kMaxDevices &&
        cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == ordinal) {
        const cudaError_t qerr = cudaEventQuery((cudaEvent_t) handle);
        if (qerr == cudaSuccess) {
            auto& bucket = detail::event_bucket(ordinal);
            std::lock_guard<std::mutex> lock(bucket.mu);
            if (bucket.free_events.size() < kMaxEventsPerDevice) {
                try {
                    bucket.free_events.push_back(handle);
                    return;
                } catch (...) {
                    // Fall through to destroy handle instead of terminating inside noexcept.
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    (void) cudaEventDestroy((cudaEvent_t) handle);
#else
    (void) handle;
    (void) ordinal;
#endif
}

void SyncEventPool::drain() noexcept {
#if !defined(STRATA_GPU_METAL)
    for (int dev = 0; dev < kMaxDevices; ++dev) {
        std::vector<void*> to_destroy;
        {
            auto& bucket = detail::event_bucket(dev);
            std::lock_guard<std::mutex> lock(bucket.mu);
            to_destroy.swap(bucket.free_events);
        }
        for (void* h : to_destroy) {
            if (h) (void) cudaEventDestroy((cudaEvent_t) h);
        }
    }
#endif
}

NonBlockingStream::NonBlockingStream(int ordinal) {
#if defined(STRATA_GPU_METAL)
    ordinal_ = ordinal >= 0 ? ordinal : primary_device();
#else
    ordinal_ = detail::resolve_ordinal(ordinal);
    ensure_device(ordinal_);
    cudaStream_t s = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    handle_ = (void*) s;
#endif
}

NonBlockingStream::~NonBlockingStream() {
#if !defined(STRATA_GPU_METAL)
    if (handle_) {
        (void) cudaStreamDestroy((cudaStream_t) handle_);
        handle_ = nullptr;
    }
#endif
}

NonBlockingStream::NonBlockingStream(NonBlockingStream&& other) noexcept
    : handle_(other.handle_), ordinal_(other.ordinal_) {
    other.handle_ = nullptr;
}

NonBlockingStream& NonBlockingStream::operator=(NonBlockingStream&& other) noexcept {
    if (this != &other) {
#if !defined(STRATA_GPU_METAL)
        if (handle_) (void) cudaStreamDestroy((cudaStream_t) handle_);
#endif
        handle_ = other.handle_;
        ordinal_ = other.ordinal_;
        other.handle_ = nullptr;
    }
    return *this;
}

void NonBlockingStream::synchronize() const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) throw CudaError("NonBlockingStream::synchronize on empty stream", -1);
    check(cudaStreamSynchronize((cudaStream_t) handle_), "cudaStreamSynchronize");
#endif
}

void NonBlockingStream::wait_event(void* event) const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_ || !event) throw CudaError("NonBlockingStream::wait_event on empty handle", -1);
    check(cudaStreamWaitEvent((cudaStream_t) handle_, (cudaEvent_t) event, 0), "cudaStreamWaitEvent");
#else
    (void) event;
#endif
}

void NonBlockingStream::wait_event(const SyncEvent& event) const {
    wait_event(event.native_handle());
}

void NonBlockingStream::wait_event(const PooledSyncEvent& event) const {
    wait_event(event.native_handle());
}

bool NonBlockingStream::is_ready() const {
#if !defined(STRATA_GPU_METAL)
    if (!handle_) return true;
    const cudaError_t e = cudaStreamQuery((cudaStream_t) handle_);
    if (e == cudaSuccess) return true;
    if (e == cudaErrorNotReady) return false;
    check(e, "cudaStreamQuery");
#endif
    return true;
}

// --- DeviceArena ---

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw CudaError("DeviceArena of 0 bytes", -1);
    if (bytes > std::numeric_limits<size_t>::max()) throw CudaError("DeviceArena size exceeds size_t", -1);
    ensure_device(ordinal);
    // One allocation for the whole region.  cudaMalloc of a large block is the thing that can fail late, so it
    // happens once, here, before anything depends on it.
    check(cudaMalloc(&base_, (size_t) bytes), "cudaMalloc");
    try {
#if defined(STRATA_GPU_METAL)   // unified memory: the CPU writes the pattern through the allocation's CPU view
        if (poison_) {
            uint32_t* h = (uint32_t*) strata::gpu::host_view(base_);
            for (uint64_t i = 0; i < bytes / sizeof(float); ++i) h[i] = 0x7fc00000u;
        }
#else
        if (poison_) {
            const int threads = 256;
            const uint64_t n_u32 = bytes / sizeof(uint32_t);
            const uint64_t n_vec4 = n_u32 / 4;
            const uint64_t tail = n_u32 - n_vec4 * 4;
            const uint64_t max_blocks = 0x7FFFFFFFull;
            if (n_vec4 > 0) {
                const uint64_t blocks = (n_vec4 + threads - 1) / threads;
                for (uint64_t b = 0; b < blocks; b += max_blocks) {
                    const uint64_t chunk = (blocks - b < max_blocks) ? (blocks - b) : max_blocks;
                    poison_kernel_vec4<<<(unsigned) chunk, threads>>>((uint4*) base_ + b * threads, n_vec4 - b * threads);
                    check(cudaGetLastError(), "poison_kernel_vec4");
                }
            }
            if (tail > 0) {
                poison_kernel_tail<<<1, (unsigned) tail>>>((uint32_t*) base_ + n_vec4 * 4, tail);
                check(cudaGetLastError(), "poison_kernel_tail");
            }
            // Synchronize via a pooled cudaEventDisableTiming event instead of cudaStreamSynchronize(nullptr)
            // to avoid stalling unrelated streams and eliminate driver timestamp & event create/destroy overhead.
            auto done = sync_event_pool().acquire(ordinal);
            done.record(nullptr);
            done.synchronize();
        }
#endif
    } catch (...) {
        if (base_) {
            (void) cudaFree(base_);
            base_ = nullptr;
        }
        throw;
    }
}

DeviceArena::~DeviceArena() {
    if (base_) {
        int cur = -1;
        const bool have_cur = cudaGetDevice(&cur) == cudaSuccess;
        if (have_cur && ordinal_ >= 0 && cur != ordinal_) (void) cudaSetDevice(ordinal_);
        (void) cudaFree(base_);          // best effort: a destructor must not throw
        if (have_cur && ordinal_ >= 0 && cur != ordinal_) (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        base_ = nullptr;
    }
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw CudaError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    if (align - 1 > std::numeric_limits<uint64_t>::max() - used_) {
        throw CudaError("DeviceArena::alloc alignment overflow", -1);
    }
    const uint64_t start = (used_ + align - 1) & ~(align - 1);
    if (start > capacity_ || bytes > capacity_ - start) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the plan from P1.S9 did not close",
                      (unsigned long long) bytes, (unsigned long long) start, (unsigned long long) align,
                      (unsigned long long) capacity_);
        throw CudaError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace strata::core
