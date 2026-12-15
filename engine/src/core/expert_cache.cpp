// src/core/expert_cache.cpp - R4's slot storage and residency table.  Read the header first.
#include "strata/core/expert_cache.hpp"
#include "strata/core/layer_knapsack_cache.hpp"
#include "strata/core/expert_cache_refuse.hpp"
#if defined(STRATA_USE_HIP) && defined(_WIN32)
#include "strata/core/wddm_anti_sawtooth.hpp"
#endif
#include "strata/core/mira_hot_stage_cache.hpp"
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strata/core/sota_expert_cache_hook.hpp"
#endif

// #533's segmented cache uses CUDA's virtual memory management (cuMem*): not on HIP, neither the RDNA backend nor
// the gfx906 compat build (PR #638), which compiles this file as HIP without STRATA_USE_HIP
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
#define STRATA_EC_NO_VMM 1
#endif

#include <cuda_runtime.h>
#if !defined(STRATA_EC_NO_VMM)
#include <cuda.h>   // #533: the virtual memory management types (the functions come through the runtime's entry points)
#endif

#include <algorithm>
#include <atomic>
#include "strata/core/on_device.hpp"
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <utility>
#include <cstring>

// (not in a SYCL build: its CUDA names are a compatibility layer without the PCI ids NVML is matched by)
#if defined(_WIN32) && !defined(STRATA_EC_NO_VMM) && !defined(SYCL_LANGUAGE_VERSION)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define STRATA_EC_NVML_FREE 1
#endif

namespace strata::core {

#if defined(STRATA_EC_NVML_FREE)
namespace {

// STRATA_VRAM_FREE=device (opt-in, Windows + NVIDIA).  Under WDDM cudaMemGetInfo answers for THIS process: memory
// another process holds on the card (the image encoder, a browser, another engine) is not in its free figure.
// Measured on an RTX 5090, driver 610.88: with 6 GiB written by another process, cudaMemGetInfo in a second process
// still read 30,994 MiB free where NVML read 24,348.  NVML (nvml.dll, installed with every driver) counts the whole
// card.  The library is loaded from the system directory only, at first use; false when it cannot answer.
bool nvml_device_free(size_t& out) {
    struct Memory { unsigned long long total, free, used; };
    typedef int (*InitFn)(void);
    typedef int (*ByBusFn)(const char*, void**);
    typedef int (*MemFn)(void*, Memory*);
    struct Lib {
        ByBusFn by_bus = nullptr;
        MemFn mem = nullptr;
        Lib() {
            HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (h == nullptr) return;
            const auto init = (InitFn) (void*) GetProcAddress(h, "nvmlInit_v2");
            const auto bus = (ByBusFn) (void*) GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2");
            const auto m = (MemFn) (void*) GetProcAddress(h, "nvmlDeviceGetMemoryInfo");
            if (init == nullptr || bus == nullptr || m == nullptr || init() != 0) {
                FreeLibrary(h);
                return;
            }
            by_bus = bus;
            mem = m;
        }
    };
    static const Lib lib;
    if (lib.mem == nullptr) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> bus_state[64];   // 0 = uninit, 1 = initializing, 2 = ready
    static char bus_cache[64][32];
    int st = bus_state[dev].load(std::memory_order_acquire);
    if (st != 2) {
        int expected = 0;
        if (bus_state[dev].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                bus_state[dev].store(0, std::memory_order_release);
                return false;
            }
            std::snprintf(bus_cache[dev], sizeof bus_cache[dev], "%08X:%02X:%02X.0", (unsigned) prop.pciDomainID,
                          (unsigned) prop.pciBusID, (unsigned) prop.pciDeviceID);
            bus_state[dev].store(2, std::memory_order_release);
        } else {
            while ((st = bus_state[dev].load(std::memory_order_acquire)) == 1) {}
            if (st != 2) return false;
        }
    }
    const char* bus = bus_cache[dev];
    void* handle = nullptr;
    Memory m{};
    if (lib.by_bus(bus, &handle) != 0 || lib.mem(handle, &m) != 0) return false;
    out = (size_t) m.free;
    return true;
}

}  // namespace
#endif

namespace {
// STRATA_EXPERT_NIBBLE: a write into a sealed cache (see ExpertCache::seal).  Says which call and stops: the slots hold
// 4-bit codes the GGUF bytes would overwrite, or a GGUF expert where a 4-bit one is expected - a wrong reply, not an error.
[[noreturn]] void sealed_write(const char* call, int32_t slot) {
    std::fprintf(stderr, "strata: STRATA_EXPERT_NIBBLE: ExpertCache::%s(slot %d) after the cache was sealed - a GGUF "
                         "blob would be written into the 4-bit expert slots: stopping\n", call, (int) slot);
    std::fflush(stderr);
    std::abort();
}

#if defined(STRATA_USE_HIP)
constexpr uint64_t kRx7800XtWin32SafeHipCapBytes = 14848ULL * 1024ULL * 1024ULL;
constexpr uint64_t kRx7800XtLinuxDisplaySafeHipCapBytes = 15360ULL * 1024ULL * 1024ULL;
constexpr uint64_t kRx7800XtLinuxHeadlessSafeHipCapBytes = 15872ULL * 1024ULL * 1024ULL;

uint64_t rx7800xt_default_safe_hip_cap_bytes() noexcept {
#if defined(_WIN32)
    return kRx7800XtWin32SafeHipCapBytes;
#else
    const char* disp = std::getenv("DISPLAY");
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    const bool display_active = (disp != nullptr && disp[0] != '\0') ||
                                (wayland != nullptr && wayland[0] != '\0');
    return display_active ? kRx7800XtLinuxDisplaySafeHipCapBytes : kRx7800XtLinuxHeadlessSafeHipCapBytes;
#endif
}

bool pr18_pack_active_env() noexcept {
    const char* raw = std::getenv("STRATA_PR18_PACK");
    if (raw == nullptr || raw[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) return false;
            ++a; ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return !eq_ci(raw, "off");
}
#endif

// Opt-in Safe HIP VRAM cap guard (default OFF => returns 0, zero behavior change).
// Activates when STRATA_VRAM_CAP_MIB / STRATA_HIP_SAFE_CAP_MIB / STRATA_SAFE_HIP_CAP_MIB is set,
// or (on HIP: Win32 WDDM and Linux ROCm) when PR18 / elastic VRAM rebalance is opted in.
uint64_t safe_hip_cap_bytes_if_enabled() noexcept {
    const char* cap_env = std::getenv("STRATA_VRAM_CAP_MIB");
    if (cap_env == nullptr || cap_env[0] == '\0') cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB");
    if (cap_env == nullptr || cap_env[0] == '\0') cap_env = std::getenv("STRATA_SAFE_HIP_CAP_MIB");
    if (cap_env != nullptr && cap_env[0] != '\0' && cap_env[0] != '-') {
        char* end = nullptr;
        errno = 0;
        const unsigned long long mib = std::strtoull(cap_env, &end, 10);
        if (errno == 0 && end != cap_env && *end == '\0' && mib > 0 && mib <= 1048576ULL) {
            const uint64_t req = mib * 1024ULL * 1024ULL;
#if defined(STRATA_USE_HIP) && defined(_WIN32)
            return req < kRx7800XtWin32SafeHipCapBytes ? req : kRx7800XtWin32SafeHipCapBytes;
#else
            return req;
#endif
        }
    }
#if defined(STRATA_USE_HIP)
    const char* elastic = std::getenv("STRATA_ELASTIC_VRAM_REBALANCE");
    if ((elastic != nullptr && std::strcmp(elastic, "1") == 0) || pr18_pack_active_env()) {
        return rx7800xt_default_safe_hip_cap_bytes();
    }
#endif
    return 0ULL;
}

}  // namespace

// See the header.  NVIDIA's DGX Spark Porting Guide (section 5.5, "Memory reporting on UMA systems") recommends the same:
// not to rely on cudaMemGetInfo alone but to count the memory the OS can reclaim.  Swap is not counted here (unlike
// NVIDIA's reference snippet): an expert cache that pushes the system into swap would be far slower than a smaller one.
size_t device_free_bytes() {
    size_t free_b = 0, total_b = 0;
    if (const cudaError_t e = cudaMemGetInfo(&free_b, &total_b); e != cudaSuccess) {
        // #5708: a failed query is not a full card.  It still counts as nothing free (the callers size from it), but the
        // engine says why, once per kind of error, so a "0.00 GiB free" after it is not read as a measurement; the error
        // is taken off the thread's last-error state so a later check does not report it as its own.
        free_b = 0;
        (void) cudaGetLastError();
        static std::atomic<int> said{(int) cudaSuccess};
        if (said.exchange((int) e) != (int) e)
            // the error's text and number: cudaGetErrorName is not in every build's runtime layer (the Mac's
            // metal_compat, the HIP shim)
            std::fprintf(stderr, "strata: the free graphics memory could not be read (%s, error %d); the expert cache "
                                 "counts it as none free, so it may start with no GPU slots. If this repeats, restart "
                                 "the computer.\n", cudaGetErrorString(e), (int) e);
    }
#if defined(__linux__) && !defined(STRATA_HIP_GFX906)   // (the gfx906 compat layer has no cudaDevAttrIntegrated; that GPU is discrete)
    // per device: a box can mix an integrated GPU (an APU) with a discrete one, and the answer is the CURRENT device's
    static std::atomic<int> uma_cache[64];   // 0 unknown, 1 integrated (unified memory), 2 discrete
    bool unified_memory = false;
    {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            int c = uma_cache[dev].load(std::memory_order_acquire);
            if (c == 0) {
                c = cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) == cudaSuccess && v ? 1 : 2;
                uma_cache[dev].store(c, std::memory_order_release);
            }
            unified_memory = c == 1;
        }
    }
    if (unified_memory) {
        if (FILE* m = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            unsigned long long kb = 0;
            while (std::fgets(line, sizeof line, m))
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
            std::fclose(m);
            // STRATA_UMA_HEADROOM_GIB: a whole number of GiB, 0..1024; anything else keeps the default 6 (evaluated dynamically)
            const long gib = [] {
                const char* h = std::getenv("STRATA_UMA_HEADROOM_GIB");
                if (h == nullptr) return 6L;
                char* end = nullptr;
                const long v = std::strtol(h, &end, 10);
                if (end != h && *end == '\0' && v >= 0 && v <= 1024) return v;
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "strata: STRATA_UMA_HEADROOM_GIB=%s is not a whole number of GiB (0-1024): using 6\n", h);
                }
                return 6L;
            }();
            const unsigned long long head = (unsigned long long) gib << 30;
            const unsigned long long max_ull = (std::numeric_limits<unsigned long long>::max)();
            const unsigned long long avail = (kb > (max_ull >> 10)) ? max_ull : (kb << 10);
            if (avail > head) {
                const unsigned long long rem = avail - head;
                const size_t clamped = rem > (unsigned long long) (std::numeric_limits<size_t>::max)()
                                           ? (std::numeric_limits<size_t>::max)()
                                           : (size_t) rem;
                if (clamped > free_b) free_b = clamped;
            }
        }
    }
#endif
#if defined(STRATA_EC_NVML_FREE)
    const char* vram_free_env = std::getenv("STRATA_VRAM_FREE");
    const bool device_wide = (vram_free_env != nullptr && std::strcmp(vram_free_env, "device") == 0);
    if (device_wide) {
        size_t nvml_b = 0;
        const bool got = nvml_device_free(nvml_b);
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            if (got)
                std::fprintf(stderr, "strata generate: STRATA_VRAM_FREE=device: free VRAM is read for the whole card "
                                     "(NVML: %lld MiB now; CUDA's figure for this process alone: %lld MiB)\n",
                             (long long) (nvml_b >> 20), (long long) (free_b >> 20));
            else
                std::fprintf(stderr, "strata generate: STRATA_VRAM_FREE=device: NVML did not answer (nvml.dll); free "
                                     "VRAM stays CUDA's figure for this process\n");
        }
        if (got) free_b = std::min(free_b, nvml_b);
    }
#endif
#if defined(__linux__) && (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906))
    if (sysfs_vram_accounting_env_enabled()) {
        const SysfsVramInfo sysfs = query_linux_amdgpu_sysfs_vram();
        static std::atomic<bool> said_sysfs{false};
        if (!said_sysfs.exchange(true)) {
            if (sysfs.ok) {
                std::fprintf(stderr,
                             "strata: STRATA_SYSFS_VRAM_ACCOUNTING=1 (vLLM#70422): card%d sysfs free=%lld MiB "
                             "(used=%lld MiB / total=%lld MiB; hipMemGetInfo free=%lld MiB)\n",
                             sysfs.card_index,
                             (long long) (sysfs.free_bytes() >> 20),
                             (long long) (sysfs.used_bytes >> 20),
                             (long long) (sysfs.total_bytes >> 20),
                             (long long) (free_b >> 20));
            } else {
                std::fprintf(stderr,
                             "strata: STRATA_SYSFS_VRAM_ACCOUNTING=1: no amdgpu sysfs dGPU (>= 8 GiB) found; "
                             "falling back to cudaMemGetInfo/hipMemGetInfo (%lld MiB free)\n",
                             (long long) (free_b >> 20));
            }
        }
        if (sysfs.ok) {
            const uint64_t sb = sysfs.free_bytes();
            free_b = sb > (uint64_t) (std::numeric_limits<size_t>::max)()
                         ? (std::numeric_limits<size_t>::max)()
                         : (size_t) sb;
        }
    }
#endif
    return free_b;
}

ExpertCache::~ExpertCache() { close(); }

namespace ec_test {   // strata/core/expert_cache_refuse.hpp: tests only, null in the engine
bool (*refuse_segment_call)(const char* call, int64_t seg) = nullptr;
}  // namespace ec_test


#include "expert_cache_vmm_profile.inl"

#if defined(STRATA_USE_HIP)
bool ExpertCache::ensure_blocking_staging(std::size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (bytes > std::numeric_limits<std::size_t>::max() - 63u) {
        err = "ExpertCache: HIP blocking staging size overflow";
        return false;
    }
    const std::size_t aligned_bytes = (bytes + 63u) & ~std::size_t(63u);
    if (aligned_bytes <= blocking_staging_bytes_) return true;
    void* next = nullptr;
    const cudaError_t status = cudaHostAlloc(&next, aligned_bytes, cudaHostAllocDefault);
    if (status != cudaSuccess) {
        err = std::string("ExpertCache: HIP blocking staging allocation: ") + cudaGetErrorString(status);
        return false;
    }
    if (blocking_staging_) (void) cudaFreeHost(blocking_staging_);
    blocking_staging_ = static_cast<uint8_t*>(next);
    blocking_staging_bytes_ = aligned_bytes;
    return true;
}
#endif

namespace {
bool g_cache_vmm = false;   // set_vmm
}  // namespace

void ExpertCache::set_vmm(bool enabled) { g_cache_vmm = enabled; }

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes,
                       std::string& err) {
    close();
    if (n_slots <= 0) {
        err = "ExpertCache: n_slots must be positive";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0) {
        err = "ExpertCache: n_layers, n_expert and blob_bytes must all be positive";
        return false;
    }

    const uint64_t max_arena_bytes = std::min<uint64_t>((uint64_t) (std::numeric_limits<size_t>::max)(),
                                                        (uint64_t) (std::numeric_limits<int64_t>::max)());
    if ((blob_bytes > 1 && n_slots > (std::numeric_limits<int32_t>::max)()) ||
        (uint64_t) n_slots > max_arena_bytes / (uint64_t) blob_bytes ||
        (uint64_t) n_layers > ((std::numeric_limits<size_t>::max)() / sizeof(int32_t)) / (uint64_t) n_expert) {
        err = "ExpertCache: requested slot arena or residency table size overflows";
        return false;
    }
    const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;

    // Opt-in RX 7800 XT Safe HIP Cap (14848 MiB) guard: prevents WDDM shared-VRAM spill.
    const uint64_t safe_cap_b = safe_hip_cap_bytes_if_enabled();
    if (safe_cap_b > 0 && want > safe_cap_b) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "ExpertCache: requested %.2f MiB exceeds Safe HIP VRAM cap (%.0f MiB). Lower --expert-cache.",
                      (double) want / 1048576.0, (double) safe_cap_b / 1048576.0);
        err = buf;
        return false;
    }

    // ---- **THE ALLOCATION IS CHECKED AGAINST THE CARD, NOT AGAINST THE REQUEST.**
    //
    // `cudaMalloc` failing is the easy case. The one that matters is a machine where the weights already own
    // most of VRAM: the cache then takes what is left and `slots()` would report the number ASKED FOR while
    // `device_slot()` walks off the end. So the free-VRAM figure is read and compared BEFORE the allocation,
    // and the two numbers are named in the refusal.
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        if (!wddm_anti_sawtooth_enabled()) free_b = device_free_bytes();
#elif defined(__linux__) && (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906))
        bool got_sysfs = false;
        if (sysfs_vram_accounting_env_enabled()) {
            const SysfsVramInfo sysfs = query_linux_amdgpu_sysfs_vram();
            if (sysfs.ok) {
                free_b = (size_t) sysfs.free_bytes();
                total_b = (size_t) sysfs.total_bytes;
                got_sysfs = true;
            }
        }
        if (!got_sysfs) free_b = device_free_bytes();   // unified memory / fallback
#else
        free_b = device_free_bytes();   // unified memory: what the OS can give back counts (see the header)
#endif
        if (safe_cap_b > 0) {
            const uint64_t used_b = (total_b >= free_b) ? (uint64_t) (total_b - free_b) : 0ULL;
            if (used_b > safe_cap_b || want > safe_cap_b - used_b) {
                char buf[320];
                std::snprintf(buf, sizeof buf,
                              "ExpertCache: %.2f MiB used + %.2f MiB requested exceeds Safe HIP VRAM cap (%.0f MiB). "
                              "Lower --expert-cache.",
                              (double) used_b / 1048576.0, (double) want / 1048576.0,
                              (double) safe_cap_b / 1048576.0);
                err = buf;
                return false;
            }
        }
        if ((uint64_t) free_b < want) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "ExpertCache: %lld slots x %lld B = %.2f GiB, but only %.2f GiB of VRAM is free "
                          "(%.2f GiB of %.2f GiB total). Lower --expert-cache.",
                          (long long) n_slots, (long long) blob_bytes, (double) want / 1073741824.0,
                          (double) free_b / 1073741824.0,
                          (double) (total_b >= free_b ? total_b - free_b : 0) / 1073741824.0,
                          (double) total_b / 1073741824.0);
            err = buf;
            return false;
        }
    }

#if !defined(STRATA_EC_NO_VMM)
    if (seg_req_ > 0 && !segmented_supported()) {   // a driver without them: one block, the engine starts all the same
        std::fprintf(stderr, "ExpertCache: --vram-elastic is off: the driver or this GPU offers no virtual memory management; "
                             "the cache is one block\n");
        seg_req_ = 0;
    }
#endif
    if (seg_req_ > 0) {   // #533: --vram-elastic: physical segments behind one address range (zeroed below)
        if (!open_segmented(want, err)) return false;
    } else if (g_cache_vmm && vmm_available()) {
        // the elastic K/V: every chunk mapped now; the K/V may later take some of them (and give them back)
        auto r = std::make_unique<VmmRange>();
        if (!r->reserve(want) || !r->map_range(0, r->chunks(), [] { return (VmmChunk) 0; })) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "ExpertCache: mapping %.2f GiB of VRAM failed: out of memory",
                          (double) want / 1073741824.0);
            err = buf;
            return false;
        }
        base_ = r->base();
        vmm_ = std::move(r);
    } else if (cudaMalloc((void**) &base_, (size_t) want) != cudaSuccess) {
        base_ = nullptr;
        char buf[256];
        std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc(%.2f GiB) failed: %s",
                      (double) want / 1073741824.0, cudaGetErrorString(cudaGetLastError()));
        err = buf;
        return false;
    }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    if (seg_req_ <= 0 && !vmm_ && wddm_anti_sawtooth_enabled()) {
        WddmDxgiReclaimTracker::instance().on_alloc(want);
    }
#endif
    // Zeroed so a slot read before it is filled is a DETERMINISTIC wrong answer rather than whatever the
    // allocator handed back.  A stale block of a previous process's memory would still sum to finite floats.
    if (cudaMemset(base_, 0, (size_t) want) != cudaSuccess) {
        err = "ExpertCache: cudaMemset of the slot arena failed";
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        if (seg_req_ <= 0 && !vmm_ && wddm_anti_sawtooth_enabled()) WddmDxgiReclaimTracker::instance().on_free(want);
#endif
        close();
        return false;
    }

    residency_.assign((size_t) n_layers * (size_t) n_expert, kNotResident);
    slots_ = n_slots;
    live_slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = blob_bytes;
#if defined(STRATA_USE_HIP)
    if (!ensure_blocking_staging((std::size_t) blob_, err)) {
        close();
        return false;
    }
#endif
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    // R4.2g: each layer starts at the bottom of its own range.  Built here rather than lazily so `admit`
    // stays allocation-free on the token path.
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    if (blob_bytes > 1 && expert_cache_per_layer_env_enabled()) {
        std::fprintf(stderr,
                     "strata: STRATA_EXPERT_CACHE_PER_LAYER=1 (#8415): uniform open (%lld layers, %lld slots x %lld B = %.2f GiB; "
                     "use open_sized for non-uniform per-layer savings)\n",
                     (long long) n_layers, (long long) n_slots, (long long) blob_bytes,
                     (double) want / 1073741824.0);
    }
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    if (blob_bytes > 1 && sota_expert_cache_hook_active()) {
        sota_expert_cache_emit_telemetry_once("expert_cache.open", n_layers, n_expert, n_slots, blob_bytes);
    }
    if (blob_bytes > 1 && layer_knapsack_cache_enabled()) {
        const std::uint64_t clamped = clamp_knapsack_vram_budget(static_cast<std::uint64_t>(want));
        std::fprintf(stderr,
                     "strata: STRATA_LAYER_KNAPSACK_CACHE=1: knapsack budget active (requested=%.2f GiB, clamped=%.2f GiB, layers=%lld, experts=%lld)\n",
                     (double) want / 1073741824.0, (double) clamped / 1073741824.0,
                     (long long) n_layers, (long long) n_expert);
    }
#endif
    return true;
}

bool ExpertCache::open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert,
                             std::string& err) {
    if (slot_bytes.empty()) { err = "ExpertCache: no slots"; return false; }
    if (n_layers <= 0 || n_expert <= 0) {
        err = "ExpertCache: n_layers and n_expert must be positive";
        return false;
    }
    if (slot_bytes.size() > (size_t) (std::numeric_limits<int32_t>::max)()) {
        err = "ExpertCache: slot count exceeds int32 limit";
        return false;
    }
    const int64_t guard = guard_req_ > 0 ? guard_req_ : 0;
    if (guard > (std::numeric_limits<int64_t>::max)() - 255) {
        err = "ExpertCache: slot guard overflows alignment stride";
        return false;
    }
    int64_t mx = 0;
    std::vector<uint64_t> off(slot_bytes.size() + 1, 0);
    for (size_t i = 0; i < slot_bytes.size(); ++i) {
        if (slot_bytes[i] <= 0) {
            err = "ExpertCache: slot_bytes entries must be positive";
            return false;
        }
        if (slot_bytes[i] > (std::numeric_limits<int64_t>::max)() - guard - 255) {
            err = "ExpertCache: slot_bytes entry overflows alignment stride";
            return false;
        }
        // 256-byte aligned slots, so every blob starts where the kernels' vector loads expect it (and the
        // STRATA_MMQ_DIRECT guard after each blob, 0 by default)
        const uint64_t stride = (uint64_t) slot_stride(slot_bytes[i], guard);
        if (stride > (std::numeric_limits<uint64_t>::max)() - off[i]) {
            err = "ExpertCache: sized slot arena offset overflow";
            return false;
        }
        off[i + 1] = off[i] + stride;
        mx = slot_bytes[i] > mx ? slot_bytes[i] : mx;
    }
    if (off.back() > (uint64_t) (std::numeric_limits<int64_t>::max)()) {
        err = "ExpertCache: sized slot arena exceeds int64 limit";
        return false;
    }
    // one allocation of the summed size, through the uniform path's checks: n "slots" of 1 byte
    if (!open((int64_t) off.back(), n_layers, n_expert, 1, err)) return false;
    slots_ = (int64_t) slot_bytes.size();
    live_slots_ = slots_;
    blob_ = mx;
    off_ = std::move(off);
    guard_ = guard_req_;
#if defined(STRATA_USE_HIP)
    if (!ensure_blocking_staging((std::size_t) blob_, err)) {
        close();
        return false;
    }
#endif
    // #369: each layer's cursor at the bottom of its own range, as open() seeds it - open() above ran on byte-sized
    // "slots", so its seeds are not slot indices
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    if (expert_cache_per_layer_env_enabled()) {
        const PerLayerHeterogeneousBudget hb = compute_heterogeneous_slot_budget(
            slot_bytes, n_layers, 256ULL, (uint64_t) (guard_ > 0 ? guard_ : 0));
        std::fprintf(stderr,
                     "strata: STRATA_EXPERT_CACHE_PER_LAYER=1 (#8415): %lld layers, %lld slots, "
                     "exact=%.2f GiB vs uniform-max=%.2f GiB (recovered=%.2f MiB / %.2f GiB, %.1f%%; "
                     "slot range %llu..%llu B)\n",
                     (long long) hb.n_layers, (long long) hb.total_slots,
                     (double) hb.exact_bytes / 1073741824.0,
                     (double) hb.uniform_max_bytes / 1073741824.0,
                     hb.saved_mib(), hb.saved_gib(), hb.savings_pct(),
                     (unsigned long long) hb.min_slot_bytes,
                     (unsigned long long) hb.max_slot_bytes);
    }
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    if (sota_expert_cache_hook_active()) {
        sota_expert_cache_emit_telemetry_once("expert_cache.open_sized", n_layers, n_expert, slots_, blob_);
    }
#endif
    return true;
}

namespace {
bool drain_universal_h2d_if_active(std::string& err);
}  // namespace

void ExpertCache::close() {
    abort_profile_fill();
    {
        std::string drain_err;
        // The first failed handoff already attempts a copy-stream drain.
        // Retry before unmapping an arena. If even that fence fails, close()
        // has no error return; stop without destructors rather than free a
        // possible DMA target or proceed to reuse it in open().
        if (!drain_universal_h2d_if_active(drain_err) && !drain_universal_h2d_if_active(drain_err)) {
            std::fprintf(stderr, "ExpertCache::close: unsafe to unmap pending DMA: %s\n", drain_err.c_str());
            std::_Exit(EXIT_FAILURE);
        }
    }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    const uint64_t freed_b = (segs_.empty() && !vmm_ && base_ != nullptr) ? (uint64_t) full_bytes() : 0ULL;
#endif
#if defined(STRATA_USE_HIP)
    if (blocking_staging_) (void) cudaFreeHost(blocking_staging_);
    blocking_staging_ = nullptr;
    blocking_staging_bytes_ = 0;
#endif
    off_.clear();
    guard_ = 0;
    if (!segs_.empty()) {
        release_segmented();
    } else if (vmm_) {
        vmm_.reset();   // unmaps and frees every chunk it still holds
        base_ = nullptr;
    } else if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        if (freed_b > 0 && wddm_anti_sawtooth_enabled()) {
            WddmDxgiReclaimTracker::instance().on_free(freed_b);
        }
#endif
    }
    residency_.clear();
    slots_ = 0;
    live_slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    sealed_ = false;
    layer_next_.clear();
}

/// R4.2g.  Layer `l` owns `[l*q, (l+1)*q)` with `q = slots_ / n_layers_`; the LAST layer takes whatever is
/// left over, so the ranges always cover `0..slots_` exactly and no slot is orphaned by the division.
void ExpertCache::layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const {
    lo = 0;
    hi = 0;
    if (n_layers_ <= 0 || slots_ <= 0 || layer < 0 || layer >= n_layers_) return;
    const int64_t q = slots_ / n_layers_;
    const int64_t rem = slots_ % n_layers_;
    lo = layer * q + (layer < rem ? layer : rem);
    hi = lo + q + (layer < rem ? 1 : 0);
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (at >= residency_.size()) return kNotResident;
    const int32_t slot = residency_[at];
    // Deterministic eviction guard: a slot outside [0, live_slots_) is never treated as resident.
    return (slot >= 0 && slot < live_slots_) ? slot : kNotResident;
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (sealed_ || base_ == nullptr) return kNotResident;   // STRATA_EXPERT_NIBBLE: nothing is admitted (and so filled) after the startup fill
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (at >= residency_.size()) return kNotResident;
    if (residency_[at] != kNotResident) {
        return (residency_[at] >= 0 && residency_[at] < live_slots_) ? residency_[at] : kNotResident;
    }
    // R4.2g: THE PER-LAYER PATH.  Same "no eviction" rule, but the ceiling is this layer's own range rather
    // than one counter shared by all 48 - which is what confined the measured hit rate to 2.97%.
    if (per_layer_) {
        if ((size_t) layer >= layer_next_.size()) return kNotResident;
        int64_t lo = 0, hi = 0;
        layer_slot_range(layer, lo, hi);
        const int64_t effective_hi = std::min(hi, live_slots_);
        if ((int64_t) layer_next_[(size_t) layer] >= effective_hi) return kNotResident;   // this layer's quota is full
        residency_[at] = layer_next_[(size_t) layer]++;
        ++admitted_;
        return residency_[at];
    }
    if (next_free_ < 0 || next_free_ >= live_slots_ || next_free_ > (std::numeric_limits<int32_t>::max)()) return kNotResident;   // full: no eviction, deliberately - see the header
    residency_[at] = (int32_t) next_free_;
    ++admitted_;
    return (int32_t) next_free_++;
}

uint8_t* ExpertCache::device_slot(int32_t slot) {
    if (base_ == nullptr || slot < 0 || slot >= live_slots_) return nullptr;
    if (!off_.empty()) {
        if ((size_t) slot + 1u >= off_.size()) return nullptr;
        return base_ + off_[(size_t) slot];
    }
    return base_ + (size_t) slot * (size_t) blob_;
}

const uint8_t* ExpertCache::device_slot(int32_t slot) const {
    if (base_ == nullptr || slot < 0 || slot >= live_slots_) return nullptr;
    if (!off_.empty()) {
        if ((size_t) slot + 1u >= off_.size()) return nullptr;
        return base_ + off_[(size_t) slot];
    }
    return base_ + (size_t) slot * (size_t) blob_;
}

size_t ExpertCache::slot_capacity(int32_t slot) const {
    if (base_ == nullptr || slot < 0 || slot >= live_slots_) return 0;
    if (!off_.empty() && (size_t) slot + 1u >= off_.size()) return 0;
    return (size_t) slot_room(slot);
}

bool ExpertCache::scrub_loan_boundary(int32_t first_lent_slot, std::string& err, void* stream) {
    if (first_lent_slot < 0 || first_lent_slot >= slots_) return true;
    uint8_t* dst = device_slot(first_lent_slot);
    const size_t cap = slot_capacity(first_lent_slot);
    if (dst == nullptr || cap == 0) return true;
    const size_t pad = std::min<size_t>(512, cap);
    const cudaError_t e = cudaMemsetAsync(dst, 0, pad, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::scrub_loan_boundary: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

namespace {
bool validate_slot_fill(uint8_t* dst, size_t cap, int32_t slot, int64_t slots,
                        const uint8_t* host_blob, int64_t bytes, const char* fn,
                        size_t& out_n, std::string& err) {
    if (bytes < 0) {
        err = std::string("ExpertCache::") + fn + ": negative byte count";
        return false;
    }
    if (dst == nullptr || cap == 0) {
        err = std::string("ExpertCache::") + fn + ": slot " + std::to_string(slot) + " is outside 0.." +
              std::to_string(slots > 0 ? slots - 1 : 0);
        return false;
    }
    if (bytes > 0 && (uint64_t) bytes > (uint64_t) cap) {
        err = std::string("ExpertCache::") + fn + ": blob size exceeds slot capacity";
        return false;
    }
    if (host_blob == nullptr) {
        err = std::string("ExpertCache::") + fn + ": the host blob is null";
        return false;
    }
    out_n = bytes > 0 ? (size_t) bytes : cap;
    return true;
}
}  // namespace

bool ExpertCache::fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes) {
    if (sealed_) sealed_write("fill_slot", slot);
    const size_t cap = slot_capacity(slot);
    uint8_t* dst = device_slot(slot);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot", n, err)) return false;
    cudaError_t e = cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice,
                                    (cudaStream_t) stream);
    if (e == cudaSuccess && n < cap) {
        e = cudaMemsetAsync(dst + n, 0, std::min<size_t>(512, cap - n), (cudaStream_t) stream);
    }
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot: ") + cudaGetErrorString(e);
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    if (sealed_) sealed_write("fill_slot_blocking", slot);
    const size_t cap = slot_capacity(slot);
    uint8_t* dst = device_slot(slot);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot_blocking", n, err)) return false;
#if defined(STRATA_USE_HIP)
    // Bound HIP's pageable-source staging to one expert instead of repeatedly
    // registering regions of the mmap. The blocking copy completes before reuse.
    if (!blocking_staging_ || n > blocking_staging_bytes_) {
        err = "ExpertCache::fill_slot_blocking: HIP staging buffer is too small";
        return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    for (std::size_t pf = 0; pf < n && pf < 256u; pf += 64u) __builtin_prefetch(host_blob + pf, 0, 1);
#endif
    std::memcpy(blocking_staging_, host_blob, n);
    cudaError_t e = cudaMemcpy(dst, blocking_staging_, n, cudaMemcpyHostToDevice);
#else
    cudaError_t e = cudaMemcpy(dst, host_blob, n, cudaMemcpyHostToDevice);
#endif
    if (e == cudaSuccess && n < cap) {
        e = cudaMemset(dst + n, 0, std::min<size_t>(512, cap - n));
    }
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot_blocking: ") + cudaGetErrorString(e);
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::profile_fill_pipeline_enabled() noexcept {
    const char* v = std::getenv("STRATA_PROFILE_FILL_PIPELINE");
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0;
}

void ExpertCache::publish_slot(int64_t layer, int64_t expert, int32_t slot) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    const size_t at = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (at >= residency_.size()) return;
    if (residency_[at] == kNotResident) {
        residency_[at] = slot;
        ++admitted_;
    }
    ++fills_;
}

int32_t ExpertCache::reserve_slot(int64_t layer, int64_t expert) {
    if (sealed_ || base_ == nullptr) return kNotResident;
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (at >= residency_.size()) return kNotResident;
    if (residency_[at] != kNotResident) {
        return (residency_[at] >= 0 && residency_[at] < live_slots_) ? residency_[at] : kNotResident;
    }
    for (int b = 0; b < 2; ++b) {
        if (pipe_in_flight_[b] && pipe_pending_[b].layer == layer && pipe_pending_[b].expert == expert) {
            return pipe_pending_[b].slot;
        }
    }
    if (per_layer_) {
        if ((size_t) layer >= layer_next_.size()) return kNotResident;
        int64_t lo = 0, hi = 0;
        layer_slot_range(layer, lo, hi);
        const int64_t effective_hi = std::min(hi, live_slots_);
        if ((int64_t) layer_next_[(size_t) layer] >= effective_hi) return kNotResident;
        return layer_next_[(size_t) layer]++;
    }
    if (next_free_ < 0 || next_free_ >= live_slots_ || next_free_ > (std::numeric_limits<int32_t>::max)()) return kNotResident;
    return (int32_t) next_free_++;
}

void ExpertCache::release_profile_fill_resources(bool sync_stream, bool already_synced) {
    bool safe_to_free_pinned = already_synced || !pipe_dma_issued_;
    if (pipe_stream_ != nullptr && sync_stream && pipe_dma_issued_) {
        if (cudaStreamSynchronize((cudaStream_t) pipe_stream_) == cudaSuccess) {
            safe_to_free_pinned = true;
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (pipe_ev_[b] != nullptr) {
            (void) cudaEventDestroy((cudaEvent_t) pipe_ev_[b]);
            pipe_ev_[b] = nullptr;
        }
        pipe_in_flight_[b] = false;
        pipe_pending_[b] = {};
    }
    if (pipe_stream_ != nullptr) {
        (void) cudaStreamDestroy((cudaStream_t) pipe_stream_);
        pipe_stream_ = nullptr;
    }
    if (pipe_raw_ != nullptr && safe_to_free_pinned) {
        (void) cudaFreeHost(pipe_raw_);
    }
    pipe_raw_ = nullptr;
    pipe_buf_[0] = nullptr;
    pipe_buf_[1] = nullptr;
    pipe_buf_bytes_ = 0;
    pipe_next_ = 0;
    pipe_active_ = false;
    pipe_dma_issued_ = false;
}

void ExpertCache::abort_profile_fill() {
    if (!pipe_active_ && pipe_raw_ == nullptr && pipe_stream_ == nullptr &&
        pipe_ev_[0] == nullptr && pipe_ev_[1] == nullptr) return;
    release_profile_fill_resources(/*sync_stream=*/true, /*already_synced=*/false);
}

bool ExpertCache::begin_profile_fill(std::string& err) {
    if (sealed_) sealed_write("begin_profile_fill", -1);
    if (base_ == nullptr || blob_ <= 0) {
        err = "ExpertCache::begin_profile_fill: cache is not open";
        return false;
    }
    abort_profile_fill();
    const std::size_t raw_blob = (std::size_t) blob_;
    if (raw_blob > (std::numeric_limits<std::size_t>::max)() / 2u - 128u) {
        err = "ExpertCache::begin_profile_fill: staging size overflow";
        return false;
    }
    const std::size_t stride = (raw_blob + 63u) & ~std::size_t(63u);
    const std::size_t total = 2u * stride + 63u;
    void* alloc = nullptr;
    cudaError_t e = cudaHostAlloc(&alloc, total, cudaHostAllocDefault);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::begin_profile_fill: pinned staging alloc: ") + cudaGetErrorString(e);
        return false;
    }
    pipe_raw_ = static_cast<uint8_t*>(alloc);
    const std::size_t skip = (64u - (reinterpret_cast<uintptr_t>(pipe_raw_) & 63u)) & 63u;
    pipe_buf_[0] = pipe_raw_ + skip;
    pipe_buf_[1] = pipe_buf_[0] + stride;
    pipe_buf_bytes_ = stride;

    cudaStream_t s = nullptr;
    e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (e == cudaSuccess) pipe_stream_ = (void*) s;
    for (int b = 0; b < 2 && e == cudaSuccess; ++b) {
        cudaEvent_t ev = nullptr;
        e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (e == cudaSuccess) pipe_ev_[b] = (void*) ev;
    }
    if (e != cudaSuccess) {
        release_profile_fill_resources(/*sync_stream=*/false, /*already_synced=*/true);
        err = std::string("ExpertCache::begin_profile_fill: stream/event creation: ") + cudaGetErrorString(e);
        return false;
    }
    pipe_next_ = 0;
    pipe_active_ = true;
    pipe_dma_issued_ = false;
    return true;
}

bool ExpertCache::enqueue_profile_fill(int64_t layer, int64_t expert, int32_t slot,
                                       const uint8_t* host_blob, int64_t bytes, std::string& err) {
    if (sealed_) sealed_write("enqueue_profile_fill", slot);
    if (!pipe_active_ || pipe_stream_ == nullptr || pipe_buf_[0] == nullptr || pipe_buf_[1] == nullptr) {
        err = "ExpertCache::enqueue_profile_fill: pipeline is not active";
        return false;
    }
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) {
        abort_profile_fill();
        err = "ExpertCache::enqueue_profile_fill: layer/expert out of range";
        return false;
    }
    const size_t cap = slot_capacity(slot);
    uint8_t* dst = device_slot(slot);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "enqueue_profile_fill", n, err)) {
        abort_profile_fill();
        return false;
    }
    if (n > pipe_buf_bytes_) {
        abort_profile_fill();
        err = "ExpertCache::enqueue_profile_fill: blob exceeds 2-buffer staging capacity";
        return false;
    }

    const int b = pipe_next_;
    if (pipe_in_flight_[b]) {
        const cudaError_t se = cudaEventSynchronize((cudaEvent_t) pipe_ev_[b]);
        if (se != cudaSuccess) {
            abort_profile_fill();
            err = std::string("ExpertCache::enqueue_profile_fill: staging reuse sync failed: ") + cudaGetErrorString(se);
            return false;
        }
        // Buffer b's DMA and tail-guard memset are now complete on the GPU: publish its slot.
        publish_slot(pipe_pending_[b].layer, pipe_pending_[b].expert, pipe_pending_[b].slot);
        pipe_in_flight_[b] = false;
        pipe_pending_[b] = {};
    }

#if defined(__GNUC__) || defined(__clang__)
    for (std::size_t pf = 0; pf < n && pf < 256u; pf += 64u) __builtin_prefetch(host_blob + pf, 0, 1);
#endif
    std::memcpy(pipe_buf_[b], host_blob, n);

    cudaError_t e = cudaMemcpyAsync(dst, pipe_buf_[b], n, cudaMemcpyHostToDevice, (cudaStream_t) pipe_stream_);
    if (e == cudaSuccess) pipe_dma_issued_ = true;
    if (e == cudaSuccess && n < cap) {
        e = cudaMemsetAsync(dst + n, 0, std::min<size_t>(512, cap - n), (cudaStream_t) pipe_stream_);
    }
    if (e == cudaSuccess) {
        e = cudaEventRecord((cudaEvent_t) pipe_ev_[b], (cudaStream_t) pipe_stream_);
    }
    if (e != cudaSuccess) {
        abort_profile_fill();
        err = std::string("ExpertCache::enqueue_profile_fill: ") + cudaGetErrorString(e);
        return false;
    }
    pipe_pending_[b] = {layer, expert, slot};
    pipe_in_flight_[b] = true;
    pipe_next_ ^= 1;
    return true;
}

bool ExpertCache::finish_profile_fill(std::string& err) {
    if (!pipe_active_) return true;
    const cudaError_t e = cudaStreamSynchronize((cudaStream_t) pipe_stream_);
    if (e != cudaSuccess) {
        // Do NOT publish uncompleted slots and do NOT free pinned staging on unfenced failure.
        release_profile_fill_resources(/*sync_stream=*/false, /*already_synced=*/false);
        err = std::string("ExpertCache::finish_profile_fill: stream sync failed: ") + cudaGetErrorString(e);
        return false;
    }
    // Publish remaining in-flight slots in submission order.
    const int first = pipe_next_;
    for (int k = 0; k < 2; ++k) {
        const int b = first ^ k;
        if (pipe_in_flight_[b]) {
            publish_slot(pipe_pending_[b].layer, pipe_pending_[b].expert, pipe_pending_[b].slot);
            pipe_in_flight_[b] = false;
            pipe_pending_[b] = {};
        }
    }
    release_profile_fill_resources(/*sync_stream=*/false, /*already_synced=*/true);
    return true;
}

namespace {

// Lane 5 / Round-4 hardened: Quantization-agnostic & model-agnostic Zen 5 64-byte aligned double-buffered
#include "universal_h2d.inl"

bool drain_universal_h2d_if_active(std::string& err) {
    return universal_h2d_pool().sync_and_handoff(err, nullptr, true);
}

}  // namespace

bool ExpertCache::fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    if (sealed_) sealed_write("fill_slot_queued", slot);
    const size_t cap = slot_capacity(slot);
    uint8_t* dst = device_slot(slot);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot_queued", n, err)) return false;
    const size_t tail_len = (n < cap) ? std::min<size_t>(512, cap - n) : 0;
    const BlobPart part{host_blob, n, 0};
    bool staged = false;
    if (!universal_h2d_pool().try_submit(dst, &part, 1, n, cap, staged, err)) return false;
    if (staged) {
        ++fills_;
        return true;
    }
    cudaError_t e = cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice, (cudaStream_t) 0);
    if (e == cudaSuccess && tail_len > 0) {
        e = cudaMemsetAsync(dst + n, 0, tail_len, (cudaStream_t) 0);
    }
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot_queued: ") + cudaGetErrorString(e);
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err) {
    if (sealed_) sealed_write("fill_slot_queued_parts", slot);
    uint8_t* dst = device_slot(slot);
    const size_t cap = slot_capacity(slot);
    if (dst == nullptr || cap == 0 || parts == nullptr || n <= 0) {
        err = "ExpertCache::fill_slot_queued_parts: slot outside the arena or no pieces";
        return false;
    }
    uint64_t total = 0, max_end = 0;
    for (int i = 0; i < n; ++i) {
        if (parts[i].n > 0 && parts[i].p == nullptr) {
            err = "ExpertCache::fill_slot_queued_parts: null part pointer";
            return false;
        }
        if (parts[i].n > (std::numeric_limits<uint64_t>::max)() - total ||
            parts[i].at > (std::numeric_limits<uint64_t>::max)() - parts[i].n) {
            err = "ExpertCache::fill_slot_queued_parts: part size/offset overflow";
            return false;
        }
        total += parts[i].n;
        max_end = std::max<uint64_t>(max_end, parts[i].at + parts[i].n);
    }
    if (total > (uint64_t) cap || max_end > (uint64_t) cap) {
        err = "ExpertCache::fill_slot_queued_parts: the pieces are larger than a slot";
        return false;
    }
    const size_t tail_len = (max_end < (uint64_t) cap) ? std::min<size_t>(512, cap - (size_t) max_end) : 0;
    bool staged = false;
    if (!universal_h2d_pool().try_submit(dst, parts, n, (size_t) max_end, cap, staged, err)) return false;
    if (!staged) {
        for (int i = 0; i < n; ++i) {
            if (parts[i].n == 0) continue;
            const cudaError_t e = cudaMemcpyAsync(dst + parts[i].at, parts[i].p, (size_t) parts[i].n, cudaMemcpyHostToDevice,
                                                  (cudaStream_t) 0);
            if (e != cudaSuccess) {
                err = std::string("ExpertCache::fill_slot_queued_parts: ") + cudaGetErrorString(e);
                return false;
            }
        }
        if (tail_len > 0) {
            const cudaError_t e = cudaMemsetAsync(dst + max_end, 0, tail_len, (cudaStream_t) 0);
            if (e != cudaSuccess) {
                err = std::string("ExpertCache::fill_slot_queued_parts: ") + cudaGetErrorString(e);
                return false;
            }
        }
    }
    ++fills_;
    return true;
}

bool ExpertCache::sync_queued(std::string& err) {
    // The opt-in is read dynamically. Never strand earlier work if it changed before this fence.
    bool fenced = false;
    if (!universal_h2d_pool().sync_and_handoff(err, &fenced)) return false;
    if (fenced) return true;
    const cudaError_t e = cudaStreamSynchronize((cudaStream_t) 0);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::sync_queued: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    const uint8_t* src = device_slot(slot);
    const size_t cap = slot_capacity(slot);
    if (src == nullptr || cap == 0) {
        err = "ExpertCache::verify_slot: slot outside the arena";
        return false;
    }
    if (bytes < 0) {
        err = "ExpertCache::verify_slot: negative byte count";
        return false;
    }
    if (bytes > 0 && (uint64_t) bytes > (uint64_t) cap) {
        err = "ExpertCache::verify_slot: byte count exceeds slot capacity";
        return false;
    }
    const size_t nb = bytes > 0 ? (size_t) bytes : cap;
    if (host_blob == nullptr || nb == 0) {
        err = "ExpertCache::verify_slot: invalid host blob or byte count";
        return false;
    }
    // `cudaMemcpy` and not `cudaMemcpyAsync`: this is a startup check, and a check that can be read before it
    // has happened is not a check.  It also synchronises the fills queued before it, which is what makes the
    // comparison meaningful.
    if (!drain_universal_h2d_if_active(err)) return false;
    std::vector<uint8_t> got((size_t) nb);
    const cudaError_t e = cudaMemcpy(got.data(), src, (size_t) nb, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::verify_slot: ") + cudaGetErrorString(e);
        return false;
    }
    if (std::memcmp(got.data(), host_blob, (size_t) nb) != 0) {
        size_t first = 0;
        while (first < (size_t) nb && got[first] == host_blob[first]) ++first;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "ExpertCache::verify_slot: slot %d differs from the arena at byte %llu (of %llu)",
                      (int) slot, (unsigned long long) first, (unsigned long long) nb);
        err = buf;
        return false;
    }
    return true;
}

}  // namespace strata::core
