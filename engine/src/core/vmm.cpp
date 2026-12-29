#include "strata/core/vmm.hpp"

#include <atomic>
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
    bool single_device = false;
    int default_dev = -1;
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

uint64_t parse_mib_env_bytes(const char* name) {
    const char* cap_env = std::getenv(name);
    if (cap_env == nullptr || cap_env[0] == '\0') return 0;
    if (cap_env[0] < '0' || cap_env[0] > '9') {
        std::fprintf(stderr, "strata: ignoring invalid %s='%s'\n", name, cap_env);
        return 0;
    }
    char* endp = nullptr;
    errno = 0;
    const unsigned long long mib = std::strtoull(cap_env, &endp, 10);
    if (errno == 0 && endp != cap_env && *endp == '\0' && mib > 0 && mib <= ((std::numeric_limits<uint64_t>::max)() >> 20)) {
        return (uint64_t) mib << 20;
    }
    if (errno != 0 || endp == cap_env || *endp != '\0') {
        std::fprintf(stderr, "strata: ignoring invalid %s='%s'\n", name, cap_env);
    }
    return 0;
}

uint64_t vmm_opt_in_max_bytes() {
    const uint64_t vmm_max = parse_mib_env_bytes("STRATA_VMM_MAX_MIB");
    const uint64_t vram_cap = parse_mib_env_bytes("STRATA_VRAM_CAP_MIB");
    if (vmm_max > 0 && vram_cap > 0) return vmm_max < vram_cap ? vmm_max : vram_cap;
    return vmm_max > 0 ? vmm_max : vram_cap;
}

void release_live_bytes(uint64_t bytes) {
    if (bytes == 0) return;
    uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
    while (cur > 0) {
        const uint64_t next = cur >= bytes ? cur - bytes : 0;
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
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count == 1) {
            a.single_device = true;
            a.default_dev = init_dev;
        } else {
            (void) cudaGetLastError();
        }
        a.gran = g;
        a.ok = true;
    });
    return a;
}

bool current_device(const Api& a, int& dev) {
    if (a.single_device && a.default_dev >= 0) {
        dev = a.default_dev;
        return true;
    }
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() {
    const Api& a = api();
    return a.ok ? a.gran : 0;
}

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    int dev = -1;
    if (!current_device(a, dev)) return 0;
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
    if (h == 0) return;
    const Api& a = api();
    if (a.ok) {
        (void) a.release((CUmemGenericAllocationHandle) h);
        release_live_bytes(a.gran);
    }
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (bytes == 0) return false;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return false;
    // Overflow-safe ceiling chunk count and total byte size check.
    const uint64_t n = vmm_detail::chunk_count_for_bytes(bytes, a.gran);
    if (n == 0) return false;
    const size_t total_bytes = (size_t) (n * a.gran);
    CUdeviceptr p = 0;
    if (a.reserve(&p, total_bytes, 0, 0, 0) != CUDA_SUCCESS || p == 0) return false;
    try {
        h_.assign((size_t) n, 0);
        access_bits_.reset(static_cast<int64_t>(n));
    } catch (...) {
        (void) a.free_va(p, total_bytes);
        h_.clear();
        access_bits_.clear();
        mapped_count_ = 0;
        gran_ = 0;
        access_dev_ = -1;
        return false;
    }
    base_ = (unsigned long long) p;
    gran_ = a.gran;
    mapped_count_ = 0;
    access_dev_ = -1;
    return true;
}

void VmmRange::release() {
    if (base_ == 0) {
        if (!h_.empty()) h_.clear();
        access_bits_.clear();
        mapped_count_ = 0;
        gran_ = 0;
        access_dev_ = -1;
        return;
    }
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (a.ok && gran > 0) {
        if (mapped_count_ > 0) {
            uint64_t freed_chunks = 0;
            vmm_detail::for_each_mapped_run(h_.data(), 0, static_cast<int64_t>(h_.size()),
                [&](int64_t run_lo, int64_t run_hi) {
                    const uint64_t run_len = static_cast<uint64_t>(run_hi - run_lo);
                    if (a.unmap((CUdeviceptr) (base_ + static_cast<uint64_t>(run_lo) * gran),
                                (size_t) (run_len * gran)) != CUDA_SUCCESS) {
                        for (int64_t i = run_lo; i < run_hi; ++i) {
                            (void) a.unmap((CUdeviceptr) (base_ + static_cast<uint64_t>(i) * gran), (size_t) gran);
                        }
                    }
                    for (int64_t i = run_lo; i < run_hi; ++i) {
                        const VmmChunk h = h_[static_cast<size_t>(i)];
                        h_[static_cast<size_t>(i)] = 0;
                        if (h != 0) {
                            (void) a.release((CUmemGenericAllocationHandle) h);
                            ++freed_chunks;
                        }
                    }
                });
            if (freed_chunks > 0) {
                release_live_bytes(freed_chunks * gran);
            }
        }
        if (!h_.empty()) {
            (void) a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * gran));
        }
    }
    base_ = 0;
    h_.clear();
    access_bits_.clear();
    mapped_count_ = 0;
    gran_ = 0;
    access_dev_ = -1;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (base_ == 0 || h == 0 || i < 0 || i >= chunks() || h_[(size_t) i] != 0) return false;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return false;
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * gran), (size_t) gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    access_bits_.clear_bit(i);
    ++mapped_count_;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (base_ == 0 || lo < 0 || hi > chunks()) return false;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return false;
    int dev = -1;
    if (!current_device(a, dev)) return false;

    if (access_dev_ == dev && access_bits_.all_set(lo, hi)) {
        return true;
    }

    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    if (access_dev_ == -1) {
        access_dev_ = dev;
    }

    if (access_dev_ == dev) {
        return access_bits_.for_each_unset_run(lo, hi, [&](int64_t run_lo, int64_t run_hi) -> bool {
            if (a.access((CUdeviceptr) (base_ + (uint64_t) run_lo * gran),
                         (size_t) ((uint64_t) (run_hi - run_lo) * gran), &d, 1) != CUDA_SUCCESS) {
                return false;
            }
            access_bits_.set_range(run_lo, run_hi);
            return true;
        });
    }

    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * gran), (size_t) ((uint64_t) (hi - lo) * gran), &d, 1) ==
           CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks()) return false;
    if (set_access(lo, hi)) return true;
    unmap_and_free_run(lo, hi);
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (base_ == 0 || mapped_count_ == 0 || !mapped(i)) return 0;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * gran), (size_t) gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    access_bits_.clear_bit(i);
    if (mapped_count_ > 0) --mapped_count_;
    return h;
}

bool VmmRange::unmap_contiguous_va(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (base_ == 0 || lo < 0 || hi > chunks()) return false;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return false;
    return a.unmap((CUdeviceptr) (base_ + static_cast<uint64_t>(lo) * gran),
                   static_cast<size_t>(static_cast<uint64_t>(hi - lo) * gran)) == CUDA_SUCCESS;
}

void VmmRange::unmap_and_free_run(int64_t lo, int64_t hi) {
    if (hi <= lo || base_ == 0 || lo < 0 || hi > chunks()) return;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return;
    uint64_t freed_chunks = 0;
    if (hi - lo > 1 && unmap_contiguous_va(lo, hi)) {
        for (int64_t c = lo; c < hi; ++c) {
            const VmmChunk h = h_[static_cast<size_t>(c)];
            h_[static_cast<size_t>(c)] = 0;
            if (h != 0) {
                (void) a.release((CUmemGenericAllocationHandle) h);
                ++freed_chunks;
            }
        }
        access_bits_.clear_range(lo, hi);
        const int64_t delta = static_cast<int64_t>(freed_chunks);
        mapped_count_ = mapped_count_ >= delta ? (mapped_count_ - delta) : 0;
        if (freed_chunks > 0) release_live_bytes(freed_chunks * gran);
        return;
    }
    for (int64_t c = lo; c < hi; ++c) {
        const VmmChunk h = unmap(c);
        if (h != 0) {
            (void) a.release((CUmemGenericAllocationHandle) h);
            ++freed_chunks;
        }
    }
    if (freed_chunks > 0) release_live_bytes(freed_chunks * gran);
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
    bool single_device = false;
    int default_dev = -1;
    uint64_t gran = 0;
};

std::atomic<uint64_t> g_vmm_live_bytes{0};

// #9409: On Linux kernels < 7.3.8 with Resizable BAR, amdgpu/AMDKFD does not flush GPU UTCL2 TLB entries after
// hipMemUnmap, so a subsequent remap at the same VA can fault on stale translations. Track unmaps process-wide
// (KV unmaps and expert-cache remaps live on distinct VmmRange instances) and issue a 4 MiB hipMalloc + hipFree
// TLB flush on the next successful hipMemSetAccess (STRATA_HIP_VMM_FLUSH=0 disables).
std::atomic<bool> g_hip_vmm_tlb_dirty{false};
bool hip_vmm_flush_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HIP_VMM_FLUSH");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(__linux__)
        return true;
#else
        return false;
#endif
    }();
    return on;
}
void hip_vmm_note_unmap() { g_hip_vmm_tlb_dirty.store(true, std::memory_order_release); }
void hip_vmm_flush_tlb_if_dirty() {
    if (!hip_vmm_flush_enabled() || !g_hip_vmm_tlb_dirty.exchange(false, std::memory_order_acq_rel)) return;
    void* flush_ptr = nullptr;
    constexpr size_t kTlbFlushBytes = 4u << 20;
    const hipError_t fe = hipMalloc(&flush_ptr, kTlbFlushBytes);
    if (fe == hipSuccess && flush_ptr != nullptr) {
        (void) hipFree(flush_ptr);
    } else {
        (void) hipGetLastError();
        g_hip_vmm_tlb_dirty.store(true, std::memory_order_release);
    }
}

bool vmm_env_disabled() {
    const char* off = std::getenv("STRATA_HIP_VMM");
    return off != nullptr && off[0] == '0' && off[1] == '\0';
}

uint64_t parse_mib_env_bytes(const char* name) {
    const char* cap_env = std::getenv(name);
    if (cap_env == nullptr || cap_env[0] == '\0') return 0;
    if (cap_env[0] < '0' || cap_env[0] > '9') {
        std::fprintf(stderr, "strata: ignoring invalid %s='%s'\n", name, cap_env);
        return 0;
    }
    char* endp = nullptr;
    errno = 0;
    const unsigned long long mib = std::strtoull(cap_env, &endp, 10);
    if (errno == 0 && endp != cap_env && *endp == '\0' && mib > 0 && mib <= ((std::numeric_limits<uint64_t>::max)() >> 20)) {
        return (uint64_t) mib << 20;
    }
    if (errno != 0 || endp == cap_env || *endp != '\0') {
        std::fprintf(stderr, "strata: ignoring invalid %s='%s'\n", name, cap_env);
    }
    return 0;
}

uint64_t vmm_opt_in_max_bytes() {
    const uint64_t vmm_max = parse_mib_env_bytes("STRATA_VMM_MAX_MIB");
    const uint64_t vram_cap = parse_mib_env_bytes("STRATA_VRAM_CAP_MIB");
    if (vmm_max > 0 && vram_cap > 0) return vmm_max < vram_cap ? vmm_max : vram_cap;
    return vmm_max > 0 ? vmm_max : vram_cap;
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
        const uint64_t aligned_g =
            vmm_detail::align_granularity_min(static_cast<uint64_t>(g), vmm_detail::kHugePageMinGranularityBytes);
        if (aligned_g == 0) return;
        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count == 1) {
            a.single_device = true;
            a.default_dev = init_dev;
        } else {
            (void) hipGetLastError();
        }
        a.gran = aligned_g;
        a.ok = true;
    });
    return a;
}

bool current_device(const Api& a, int& dev) {
    if (a.single_device && a.default_dev >= 0) {
        dev = a.default_dev;
        return true;
    }
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
        (void) hipGetLastError();
        return false;
    }
    return true;
}

void release_live_bytes(uint64_t bytes) {
    if (bytes == 0) return;
    uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
    while (cur > 0) {
        const uint64_t next = cur >= bytes ? cur - bytes : 0;
        if (g_vmm_live_bytes.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
    }
}
}  // namespace

bool vmm_available() { return !vmm_env_disabled() && api().ok; }
uint64_t vmm_granularity() {
    if (vmm_env_disabled()) return 0;
    const Api& a = api();
    return a.ok ? a.gran : 0;
}

VmmChunk vmm_chunk_new() {
    if (vmm_env_disabled()) return 0;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    int dev = -1;
    if (!current_device(a, dev)) return 0;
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
    if (h == 0) return;
    const Api& a = api();
    if (a.ok) {
        const hipError_t e = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
        if (e != hipSuccess) {
            fail("hipMemRelease", e);
        } else {
            release_live_bytes(a.gran);
        }
    }
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (bytes == 0 || vmm_env_disabled()) return false;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return false;
    // Overflow-safe ceiling chunk count and total byte size check.
    const uint64_t n = vmm_detail::chunk_count_for_bytes(bytes, a.gran);
    if (n == 0) return false;
    const size_t total_bytes = (size_t) (n * a.gran);
    void* p = nullptr;
    // Request 2 MiB (granularity) VA alignment on gfx1101 for optimal huge-page TLB coalescing.
    if (const hipError_t e = hipMemAddressReserve(&p, total_bytes, (size_t) a.gran, nullptr, 0); e != hipSuccess || p == nullptr) {
        fail("hipMemAddressReserve", e != hipSuccess ? e : hipErrorMemoryAllocation);
        return false;
    }
    try {
        h_.assign((size_t) n, 0);
        access_bits_.reset(static_cast<int64_t>(n));
    } catch (...) {
        (void) hipMemAddressFree(p, total_bytes);
        (void) hipGetLastError();
        h_.clear();
        access_bits_.clear();
        mapped_count_ = 0;
        gran_ = 0;
        access_dev_ = -1;
        return false;
    }
    base_ = (unsigned long long) (uintptr_t) p;
    gran_ = a.gran;
    mapped_count_ = 0;
    access_dev_ = -1;
    return true;
}

void VmmRange::release() {
    if (base_ == 0) {
        if (!h_.empty()) h_.clear();
        access_bits_.clear();
        mapped_count_ = 0;
        gran_ = 0;
        access_dev_ = -1;
        return;
    }
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (a.ok && gran > 0) {
        if (mapped_count_ > 0) {
            uint64_t freed_chunks = 0;
            vmm_detail::for_each_mapped_run(h_.data(), 0, static_cast<int64_t>(h_.size()),
                [&](int64_t run_lo, int64_t run_hi) {
                    const uint64_t run_len = static_cast<uint64_t>(run_hi - run_lo);
                    const hipError_t e = hipMemUnmap(
                        (void*) (uintptr_t) (base_ + static_cast<uint64_t>(run_lo) * gran),
                        static_cast<size_t>(run_len * gran));
                    if (e != hipSuccess) {
                        for (int64_t i = run_lo; i < run_hi; ++i) {
                            const hipError_t e1 = hipMemUnmap(
                                (void*) (uintptr_t) (base_ + static_cast<uint64_t>(i) * gran),
                                static_cast<size_t>(gran));
                            if (e1 != hipSuccess) fail("hipMemUnmap", e1);
                        }
                    }
                    hip_vmm_note_unmap();
                    for (int64_t i = run_lo; i < run_hi; ++i) {
                        const VmmChunk h = h_[static_cast<size_t>(i)];
                        h_[static_cast<size_t>(i)] = 0;
                        if (h != 0) {
                            const hipError_t re = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
                            if (re != hipSuccess) fail("hipMemRelease", re);
                            else ++freed_chunks;
                        }
                    }
                });
            if (freed_chunks > 0) {
                release_live_bytes(freed_chunks * gran);
            }
        }
        if (!h_.empty()) {
            const hipError_t e = hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * gran));
            if (e != hipSuccess) fail("hipMemAddressFree", e);
        }
    }
    base_ = 0;
    h_.clear();
    access_bits_.clear();
    mapped_count_ = 0;
    gran_ = 0;
    access_dev_ = -1;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (base_ == 0 || h == 0 || i < 0 || i >= chunks() || h_[(size_t) i] != 0) return false;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return false;
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * gran), (size_t) gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    access_bits_.clear_bit(i);
    ++mapped_count_;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (base_ == 0 || lo < 0 || hi > chunks()) return false;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return false;
    int dev = -1;
    if (!current_device(a, dev)) return false;

    if (access_dev_ == dev && access_bits_.all_set(lo, hi)) {
        hip_vmm_flush_tlb_if_dirty();
        return true;
    }

    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = dev;
    d.flags = hipMemAccessFlagsProtReadWrite;

    if (access_dev_ == -1) {
        access_dev_ = dev;
    }

    bool ok = true;
    if (access_dev_ == dev) {
        ok = access_bits_.for_each_unset_run(lo, hi, [&](int64_t run_lo, int64_t run_hi) -> bool {
            // #10938: map_one() maps each granule individually via hipMemMap; set RW access
            // per granule on ROCm/HIP so every newly mapped chunk updates its GPU page-table permissions.
            for (int64_t i = run_lo; i < run_hi; ++i) {
                const hipError_t e = hipMemSetAccess(
                    (void*) (uintptr_t) (base_ + (uint64_t) i * gran),
                    (size_t) gran, &d, 1);
                if (e != hipSuccess) {
                    fail("hipMemSetAccess", e);
                    return false;
                }
                access_bits_.set_range(i, i + 1);
            }
            return true;
        });
    } else {
        for (int64_t i = lo; i < hi; ++i) {
            const hipError_t e = hipMemSetAccess(
                (void*) (uintptr_t) (base_ + (uint64_t) i * gran),
                (size_t) gran, &d, 1);
            if (e != hipSuccess) {
                fail("hipMemSetAccess", e);
                ok = false;
                break;
            }
        }
    }
    if (ok) hip_vmm_flush_tlb_if_dirty();
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks()) return false;
    if (set_access(lo, hi)) return true;
    unmap_and_free_run(lo, hi);
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (base_ == 0 || mapped_count_ == 0 || !mapped(i)) return 0;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (const hipError_t e = hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * gran), (size_t) gran);
        e != hipSuccess) {
        fail("hipMemUnmap", e);
        return 0;
    }
    h_[(size_t) i] = 0;
    access_bits_.clear_bit(i);
    if (mapped_count_ > 0) --mapped_count_;
    hip_vmm_note_unmap();
    return h;
}

bool VmmRange::unmap_contiguous_va(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (base_ == 0 || lo < 0 || hi > chunks()) return false;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return false;
    const hipError_t e = hipMemUnmap(
        (void*) (uintptr_t) (base_ + static_cast<uint64_t>(lo) * gran),
        static_cast<size_t>(static_cast<uint64_t>(hi - lo) * gran));
    if (e != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    hip_vmm_note_unmap();
    return true;
}

void VmmRange::unmap_and_free_run(int64_t lo, int64_t hi) {
    if (hi <= lo || base_ == 0 || lo < 0 || hi > chunks()) return;
    const Api& a = api();
    const uint64_t gran = gran_ != 0 ? gran_ : a.gran;
    if (!a.ok || gran == 0) return;
    uint64_t unmapped_chunks = 0;
    uint64_t freed_chunks = 0;
    if (hi - lo > 1 && unmap_contiguous_va(lo, hi)) {
        for (int64_t c = lo; c < hi; ++c) {
            const VmmChunk h = h_[static_cast<size_t>(c)];
            h_[static_cast<size_t>(c)] = 0;
            if (h != 0) {
                ++unmapped_chunks;
                const hipError_t re = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
                if (re != hipSuccess) fail("hipMemRelease", re);
                else ++freed_chunks;
            }
        }
        access_bits_.clear_range(lo, hi);
        const int64_t delta = static_cast<int64_t>(unmapped_chunks);
        mapped_count_ = mapped_count_ >= delta ? (mapped_count_ - delta) : 0;
        if (freed_chunks > 0) release_live_bytes(freed_chunks * gran);
        return;
    }
    for (int64_t c = lo; c < hi; ++c) {
        const VmmChunk h = unmap(c);
        if (h != 0) {
            const hipError_t re = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
            if (re != hipSuccess) fail("hipMemRelease", re);
            else ++freed_chunks;
        }
    }
    if (freed_chunks > 0) release_live_bytes(freed_chunks * gran);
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
    access_bits_.clear();
    mapped_count_ = 0;
    gran_ = 0;
    access_dev_ = -1;
}
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::unmap_contiguous_va(int64_t, int64_t) { return false; }
void VmmRange::unmap_and_free_run(int64_t, int64_t) {}
}  // namespace strata::core
#endif
#endif
