#include "strata/core/vmm.hpp"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <limits>

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

std::atomic<uint64_t> g_vmm_live_bytes{0};
std::atomic<uint64_t> g_vmm_prefill_scratch_bytes{0};
std::atomic<uint64_t> g_vmm_last_cap_bytes{0};

uint64_t parse_mib_env_bytes(const char* name) noexcept {
    const char* cap_env = std::getenv(name);
    if (cap_env == nullptr || cap_env[0] == '\0' || std::isspace(static_cast<unsigned char>(cap_env[0]))) return 0;
    errno = 0;
    char* endp = nullptr;
    const long mib = std::strtol(cap_env, &endp, 10);
    if (errno == 0 && endp != cap_env && *endp == '\0' && mib > 0 && mib <= 1048576L) {
        return static_cast<uint64_t>(mib) << 20;
    }
    return 0;
}

uint64_t vmm_opt_in_max_bytes() noexcept {
    const uint64_t vmm_max = parse_mib_env_bytes("STRATA_VMM_MAX_MIB");
    const uint64_t vram_cap = parse_mib_env_bytes("STRATA_VRAM_CAP_MIB");
    const uint64_t hip_cap = parse_mib_env_bytes("STRATA_HIP_SAFE_CAP_MIB");
    uint64_t cap = 0;
    auto take_min = [&](uint64_t v) noexcept {
        if (v > 0 && (cap == 0 || v < cap)) cap = v;
    };
    take_min(vmm_max);
    take_min(vram_cap);
    take_min(hip_cap);
    g_vmm_last_cap_bytes.store(cap, std::memory_order_release);
    return cap;
}

void release_live_bytes(uint64_t gran) {
    uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
    while (cur > 0) {
        const uint64_t next = cur >= gran ? cur - gran : 0;
        if (g_vmm_live_bytes.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
    }
}

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
        int init_dev = -1;
        if (cudaGetDevice(&init_dev) != cudaSuccess || init_dev < 0) {
            (void) cudaGetLastError();
            return;
        }
        if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
            !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
            !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
            return;
        int vmm = 0;
        if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) init_dev) != CUDA_SUCCESS || !vmm)
            return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = init_dev;
        size_t g = 0;
        if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
        a.gran = g;
        a.ok = true;
    });
    return a;
}

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return 0;
    }
    const uint64_t max_bytes = vmm_opt_in_max_bytes();
    if (max_bytes > 0) {
        uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
        for (;;) {
            if (cur > max_bytes || a.gran > max_bytes - cur) {
                return 0;
            }
            if (g_vmm_live_bytes.compare_exchange_weak(cur, cur + a.gran, std::memory_order_relaxed)) break;
        }
    } else {
        g_vmm_live_bytes.fetch_add(a.gran, std::memory_order_relaxed);
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) {
        release_live_bytes(a.gran);
        return 0;
    }
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    const Api& a = api();
    if (h != 0 && a.ok) {
        (void) a.release((CUmemGenericAllocationHandle) h);
        release_live_bytes(a.gran);
    }
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || a.gran == 0 || bytes == 0) return false;
    // Overflow-safe ceiling chunk count and total byte size check.
    const uint64_t n = bytes / a.gran + (bytes % a.gran != 0 ? 1ull : 0ull);
    if (n == 0 || n > (std::numeric_limits<size_t>::max)() / a.gran ||
        n > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
    const size_t total_bytes = (size_t) (n * a.gran);
    CUdeviceptr p = 0;
    if (a.reserve(&p, total_bytes, 0, 0, 0) != CUDA_SUCCESS || p == 0) return false;
    try {
        h_.assign((size_t) n, 0);
    } catch (...) {
        (void) a.free_va(p, total_bytes);
        h_.clear();
        return false;
    }
    base_ = (unsigned long long) p;
    return true;
}

void VmmRange::release() {
    if (base_ == 0) {
        h_.clear();
        return;
    }
    const Api& a = api();
    if (a.ok && a.gran > 0) {
        for (size_t i = 0; i < h_.size(); ++i) {
            const VmmChunk h = h_[i];
            if (h == 0) continue;
            (void) a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran);
            h_[i] = 0;
            vmm_chunk_free(h);
        }
        if (!h_.empty()) {
            (void) a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran));
        }
    }
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (!a.ok || base_ == 0 || h == 0 || i < 0 || i >= chunks() || h_[(size_t) i] != 0) return false;
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    if (!a.ok || base_ == 0 || lo < 0 || hi > chunks()) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran), &d, 1) ==
           CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks()) return false;
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i) || base_ == 0) return 0;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

uint64_t vmm_live_bytes() noexcept {
    return g_vmm_live_bytes.load(std::memory_order_acquire);
}

uint64_t vmm_prefill_scratch_live_bytes() noexcept {
    return g_vmm_prefill_scratch_bytes.load(std::memory_order_acquire);
}

bool vmm_prefill_scratch_reserve_bytes(uint64_t bytes) noexcept {
    if (bytes == 0ull) return true;
    const uint64_t max_bytes = vmm_opt_in_max_bytes();
    uint64_t cur_scratch = g_vmm_prefill_scratch_bytes.load(std::memory_order_acquire);
    for (;;) {
        const uint64_t live = g_vmm_live_bytes.load(std::memory_order_acquire);
        if (bytes > (std::numeric_limits<uint64_t>::max)() - cur_scratch) return false;
        if (max_bytes > 0ull) {
            if (live > max_bytes || cur_scratch > max_bytes - live || bytes > max_bytes - live - cur_scratch) {
                return false;
            }
        }
        if (g_vmm_prefill_scratch_bytes.compare_exchange_weak(
                cur_scratch, cur_scratch + bytes, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
}

void vmm_prefill_scratch_reclaim_bytes(uint64_t bytes) noexcept {
    if (bytes == 0ull) return;
    uint64_t cur = g_vmm_prefill_scratch_bytes.load(std::memory_order_acquire);
    while (cur > 0ull) {
        const uint64_t next = cur >= bytes ? cur - bytes : 0ull;
        if (g_vmm_prefill_scratch_bytes.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            break;
        }
    }
}

}  // namespace strata::core

#else  // not CUDA
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
};

std::atomic<uint64_t> g_vmm_live_bytes{0};
std::atomic<uint64_t> g_vmm_prefill_scratch_bytes{0};
std::atomic<uint64_t> g_vmm_last_cap_bytes{0};

bool vmm_env_disabled() noexcept {
    const char* off = std::getenv("STRATA_HIP_VMM");
    return off != nullptr && off[0] == '0';
}

uint64_t parse_mib_env_bytes(const char* name) noexcept {
    const char* cap_env = std::getenv(name);
    if (cap_env == nullptr || cap_env[0] == '\0' || std::isspace(static_cast<unsigned char>(cap_env[0]))) return 0;
    errno = 0;
    char* endp = nullptr;
    const long mib = std::strtol(cap_env, &endp, 10);
    if (errno == 0 && endp != cap_env && *endp == '\0' && mib > 0 && mib <= 1048576L) {
        return static_cast<uint64_t>(mib) << 20;
    }
    return 0;
}

uint64_t vmm_opt_in_max_bytes() noexcept {
    const uint64_t vmm_max = parse_mib_env_bytes("STRATA_VMM_MAX_MIB");
    const uint64_t vram_cap = parse_mib_env_bytes("STRATA_VRAM_CAP_MIB");
    const uint64_t hip_cap = parse_mib_env_bytes("STRATA_HIP_SAFE_CAP_MIB");
    uint64_t cap = 0;
    auto take_min = [&](uint64_t v) noexcept {
        if (v > 0 && (cap == 0 || v < cap)) cap = v;
    };
    take_min(vmm_max);
    take_min(vram_cap);
    take_min(hip_cap);
    g_vmm_last_cap_bytes.store(cap, std::memory_order_release);
    return cap;
}

void fail(const char* what, hipError_t e) {
    static std::atomic<int> n{0};
    if (n.fetch_add(1, std::memory_order_relaxed) < 8) {
        std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    }
    (void) hipGetLastError();
}

hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}

const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        int init_dev = -1;
        if (hipGetDevice(&init_dev) != hipSuccess || init_dev < 0) { (void) hipGetLastError(); return; }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, init_dev) != hipSuccess || !vmm) {
            (void) hipGetLastError();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(init_dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
                (void) hipGetLastError();
                return;
            }
        }
        // Align chunk granularity to at least 2 MiB for gfx1101 huge-page TLB efficiency (multiple of reported granularity).
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        a.ok = true;
    });
    return a;
}

void release_live_bytes(uint64_t gran) {
    uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
    while (cur > 0) {
        const uint64_t next = cur >= gran ? cur - gran : 0;
        if (g_vmm_live_bytes.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
    }
}
}  // namespace

bool vmm_available() { return !vmm_env_disabled() && api().ok; }
uint64_t vmm_granularity() { return (!vmm_env_disabled() && api().ok) ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    if (vmm_env_disabled()) return 0;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    const uint64_t max_bytes = vmm_opt_in_max_bytes();
    if (max_bytes > 0) {
        uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
        for (;;) {
            if (cur > max_bytes || a.gran > max_bytes - cur) {
                return 0;  // Clean OOM guardrail: refuse allocation past opt-in VMM ceiling
            }
            if (g_vmm_live_bytes.compare_exchange_weak(cur, cur + a.gran, std::memory_order_relaxed)) break;
        }
    } else {
        g_vmm_live_bytes.fetch_add(a.gran, std::memory_order_relaxed);
    }
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
        release_live_bytes(a.gran);
        (void) hipGetLastError();
        return 0;
    }
    const hipMemAllocationProp prop = alloc_prop(dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != hipSuccess || h == nullptr) {
        release_live_bytes(a.gran);
        fail("hipMemCreate", e != hipSuccess ? e : hipErrorMemoryAllocation);
        return 0;
    }
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    const Api& a = api();
    if (h != 0 && a.ok) {
        const hipError_t e = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
        if (e != hipSuccess) fail("hipMemRelease", e);
        release_live_bytes(a.gran);
    }
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (vmm_env_disabled()) return false;
    const Api& a = api();
    if (!a.ok || a.gran == 0 || bytes == 0) return false;
    // Overflow-safe ceiling chunk count and total byte size check.
    const uint64_t n = bytes / a.gran + (bytes % a.gran != 0 ? 1ull : 0ull);
    if (n == 0 || n > (std::numeric_limits<size_t>::max)() / a.gran ||
        n > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
    const size_t total_bytes = (size_t) (n * a.gran);
    void* p = nullptr;
    // Request 2 MiB (granularity) VA alignment on gfx1101 for optimal huge-page TLB coalescing.
    if (const hipError_t e = hipMemAddressReserve(&p, total_bytes, (size_t) a.gran, nullptr, 0); e != hipSuccess || p == nullptr) {
        fail("hipMemAddressReserve", e != hipSuccess ? e : hipErrorMemoryAllocation);
        return false;
    }
    try {
        h_.assign((size_t) n, 0);
    } catch (...) {
        (void) hipMemAddressFree(p, total_bytes);
        (void) hipGetLastError();
        h_.clear();
        return false;
    }
    base_ = (unsigned long long) (uintptr_t) p;
    return true;
}

void VmmRange::release() {
    if (base_ == 0) {
        h_.clear();
        return;
    }
    const Api& a = api();
    if (a.ok && a.gran > 0) {
        for (size_t i = 0; i < h_.size(); ++i) {
            const VmmChunk h = h_[i];
            if (h == 0) continue;
            const hipError_t e = hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran);
            if (e != hipSuccess) fail("hipMemUnmap", e);
            h_[i] = 0;
            vmm_chunk_free(h);
        }
        if (!h_.empty()) {
            const hipError_t e = hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
            if (e != hipSuccess) fail("hipMemAddressFree", e);
        }
    }
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (!a.ok || base_ == 0 || h == 0 || i < 0 || i >= chunks() || h_[(size_t) i] != 0) return false;
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    if (!a.ok || base_ == 0 || lo < 0 || hi > chunks()) return false;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
        (void) hipGetLastError();
        return false;
    }
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks()) return false;
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i) || base_ == 0) return 0;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (const hipError_t e = hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran);
        e != hipSuccess) {
        fail("hipMemUnmap", e);
        return 0;
    }
    h_[(size_t) i] = 0;
    return h;
}
uint64_t vmm_live_bytes() noexcept {
    return g_vmm_live_bytes.load(std::memory_order_acquire);
}

uint64_t vmm_prefill_scratch_live_bytes() noexcept {
    return g_vmm_prefill_scratch_bytes.load(std::memory_order_acquire);
}

bool vmm_prefill_scratch_reserve_bytes(uint64_t bytes) noexcept {
    if (bytes == 0ull) return true;
    const uint64_t max_bytes = vmm_opt_in_max_bytes();
    uint64_t cur_scratch = g_vmm_prefill_scratch_bytes.load(std::memory_order_acquire);
    for (;;) {
        const uint64_t live = g_vmm_live_bytes.load(std::memory_order_acquire);
        if (bytes > (std::numeric_limits<uint64_t>::max)() - cur_scratch) return false;
        if (max_bytes > 0ull) {
            if (live > max_bytes || cur_scratch > max_bytes - live || bytes > max_bytes - live - cur_scratch) {
                return false;
            }
        }
        if (g_vmm_prefill_scratch_bytes.compare_exchange_weak(
                cur_scratch, cur_scratch + bytes, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
}

void vmm_prefill_scratch_reclaim_bytes(uint64_t bytes) noexcept {
    if (bytes == 0ull) return;
    uint64_t cur = g_vmm_prefill_scratch_bytes.load(std::memory_order_acquire);
    while (cur > 0ull) {
        const uint64_t next = cur >= bytes ? cur - bytes : 0ull;
        if (g_vmm_prefill_scratch_bytes.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            break;
        }
    }
}
}  // namespace strata::core
#else
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {
    base_ = 0;
    h_.clear();
}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
namespace {
std::atomic<uint64_t> g_fallback_prefill_scratch_bytes{0};
}  // namespace
uint64_t vmm_live_bytes() noexcept { return 0ull; }
uint64_t vmm_prefill_scratch_live_bytes() noexcept {
    return g_fallback_prefill_scratch_bytes.load(std::memory_order_acquire);
}
bool vmm_prefill_scratch_reserve_bytes(uint64_t bytes) noexcept {
    if (bytes == 0ull) return true;
    uint64_t cur = g_fallback_prefill_scratch_bytes.load(std::memory_order_acquire);
    for (;;) {
        if (bytes > (std::numeric_limits<uint64_t>::max)() - cur) return false;
        if (g_fallback_prefill_scratch_bytes.compare_exchange_weak(
                cur, cur + bytes, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
}
void vmm_prefill_scratch_reclaim_bytes(uint64_t bytes) noexcept {
    if (bytes == 0ull) return;
    uint64_t cur = g_fallback_prefill_scratch_bytes.load(std::memory_order_acquire);
    while (cur > 0ull) {
        const uint64_t next = cur >= bytes ? cur - bytes : 0ull;
        if (g_fallback_prefill_scratch_bytes.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            break;
        }
    }
}
}  // namespace strata::core
#endif
#endif
