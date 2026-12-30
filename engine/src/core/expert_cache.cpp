// src/core/expert_cache.cpp - R4's slot storage and residency table.  Read the header first.
#include "strata/core/expert_cache.hpp"
#include "strata/core/auto_cache.hpp"
#include "strata/core/layer_knapsack_cache.hpp"
#include "strata/core/expert_cache_refuse.hpp"
#if defined(STRATA_USE_HIP) && defined(_WIN32)
#include "strata/core/wddm_anti_sawtooth.hpp"
#endif
#include "strata/core/mira_hot_stage_cache.hpp"
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strata/core/sota_expert_cache_hook.hpp"
#include "../kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp"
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
#include "strata/core/rdna3_gfx1101_v0238_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

// Wave s11p77: Zen 5 VNNI (no VPDPBSSD) & 16 GiB RX 7800 XT v0238 bounds invariants.
static_assert(::strata::gfx1101::ext_wave5::Zen5VnniBudget::kHasVpdpbusd &&
              !::strata::gfx1101::ext_wave5::Zen5VnniBudget::kHasVpdpbssd);
static_assert(::strata::core::rdna3_v0238::kRx7800XtVramBytes == (16ULL << 30));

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
constexpr uint64_t kRx7800XtLinuxHeadlessSafeHipCapBytes = 15872ULL * 1024ULL * 1024ULL;

uint64_t rx7800xt_default_safe_hip_cap_bytes() noexcept {
    return std::min<uint64_t>(kRx7800XtLinuxHeadlessSafeHipCapBytes,
                              ::strata::core::rdna3_v0238::kRx7800XtVramBytes);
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

bool hip_device_is_16g_discrete(uint64_t* total_b_out = nullptr) noexcept {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b == 0) return false;
    if (total_b_out != nullptr) *total_b_out = static_cast<uint64_t>(total_b);
    bool is_uma = false;
#if defined(__linux__) && !defined(STRATA_HIP_GFX906)
    int dev = 0, integrated = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess) {
        is_uma = (integrated != 0);
    }
#endif
    const double vram_gib = static_cast<double>(total_b) / 1073741824.0;
    return ::strata::core::rdna3_v0238::should_auto_host_selector(vram_gib, is_uma);
}
#endif

// Safe HIP VRAM cap guard (default-ON on discrete <= 16.5 GiB HIP GPUs via rdna3_v0238).
uint64_t safe_hip_cap_bytes_if_enabled() noexcept {
    const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB");
    if (cap_env == nullptr || cap_env[0] == '\0') cap_env = std::getenv("STRATA_VRAM_CAP_MIB");
    if (cap_env == nullptr || cap_env[0] == '\0') cap_env = std::getenv("STRATA_SAFE_HIP_CAP_MIB");
    if (cap_env != nullptr && cap_env[0] != '\0' && cap_env[0] != '-') {
        char* end = nullptr;
        errno = 0;
        const unsigned long long mib = std::strtoull(cap_env, &end, 10);
        if (errno == 0 && end != cap_env && *end == '\0' && mib > 0 && mib <= 1048576ULL) {
            const uint64_t req = mib * 1024ULL * 1024ULL;
            return req;
        }
    }
#if defined(STRATA_USE_HIP)
    const char* elastic = std::getenv("STRATA_ELASTIC_VRAM_REBALANCE");
    if ((elastic != nullptr && std::strcmp(elastic, "1") == 0) || pr18_pack_active_env() ||
        hip_device_is_16g_discrete()) {
        return rx7800xt_default_safe_hip_cap_bytes();
    }
#endif
    return 0ULL;
}

uint64_t read_host_mem_available_bytes() noexcept {
#if defined(__linux__)
    if (FILE* m = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, m)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
        }
        std::fclose(m);
        return kb <= (std::numeric_limits<uint64_t>::max() >> 10)
                   ? (kb << 10)
                   : std::numeric_limits<uint64_t>::max();
    }
#endif
    return 0ULL;
}

void log_wave5_v0238_policy_once(uint64_t total_b, uint64_t want, int64_t n_expert,
                                 int64_t blob_bytes, uint64_t safe_cap_b) noexcept {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) return;
    namespace w5 = ::strata::gfx1101::ext_wave5;
    namespace v38 = ::strata::core::rdna3_v0238;
#if defined(__linux__) && !defined(STRATA_HIP_GFX906)
    int dev = 0, integrated = 0;
    const bool uma_flag = (cudaGetDevice(&dev) == cudaSuccess &&
                           cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
                           integrated != 0);
#else
    const bool uma_flag = false;
#endif
    const double vram_gib = static_cast<double>(total_b) / 1073741824.0;
    const bool auto_host_sel = v38::should_auto_host_selector(vram_gib, uma_flag);
    const uint64_t mem_avail_b = read_host_mem_available_bytes();
    const bool keep_ple_direct = (mem_avail_b > 0ULL) &&
                                 v38::rdna23_keep_ple_direct(mem_avail_b, want, 0ULL);
    const double cpu_share_init = auto_host_sel ? v38::rdna23_cpu_share_init_16g() : 0.0;
    const bool q8_inplace_ok = v38::q8_inplace_eligible(n_expert, blob_bytes, true);
    const bool blob_fits_zen5_l1d = (blob_bytes > 0) &&
                                    w5::Zen5VnniBudget::tile_fits_l1d(static_cast<size_t>(blob_bytes), 0u, 0u);
    std::fprintf(stderr,
                 "strata: [wave5/v0238][expert_cache] auto_host_sel=%d keep_ple_direct=%d "
                 "cpu_share_init=%.2f q8_inplace_ok=%d safe_cap_mib=%.0f "
                 "zen5_l1d_tile_ok=%d vpdpbusd=%d vpdpbssd=%d\n",
                 auto_host_sel ? 1 : 0,
                 keep_ple_direct ? 1 : 0,
                 cpu_share_init,
                 q8_inplace_ok ? 1 : 0,
                 static_cast<double>(safe_cap_b) / 1048576.0,
                 blob_fits_zen5_l1d ? 1 : 0,
                 w5::Zen5VnniBudget::kHasVpdpbusd ? 1 : 0,
                 w5::Zen5VnniBudget::kHasVpdpbssd ? 1 : 0);
}

#include "expert_cache_lfu_env.inl"

struct LfuGuardState {
    static constexpr uint8_t kMaxFreq = 255u;
    static constexpr uint8_t kMinAdmitFreq = 2u;          // require >= 2 sightings before evicting a resident slot
    static constexpr uint32_t kVictimProbeCount = 8u;     // O(1) bounded clock-LFU probe (no linear scan)
    static constexpr uint64_t kRecentProtectTicks = 16u;  // protect slots touched in the active top-K token

    int64_t n_layers = 0;
    int64_t n_expert = 0;
    int64_t n_slots = 0;
    uint64_t tick = 0;
    uint64_t decay_window = 1024u;
    uint64_t next_decay_tick = 1024u;
    uint64_t blocked_cold_evictions = 0;
    uint64_t guarded_evictions = 0;
    uint64_t decay_epochs = 0;

    std::vector<uint8_t> freq;          // [n_layers * n_expert] saturating access frequency
    std::vector<int32_t> slot_owner;    // [n_slots] O(1) reverse map: slot -> flat expert index or -1
    std::vector<uint64_t> slot_tick;    // [n_slots] last access tick for active-token protection
    std::vector<int32_t> layer_hand;    // [n_layers] bounded clock-LFU cursor per layer
    int32_t global_hand = 0;            // bounded clock-LFU cursor for global admission

    void reset(int64_t nl, int64_t ne, int64_t ns) {
        n_layers = nl;
        n_expert = ne;
        n_slots = ns;
        tick = 0;
        decay_window = std::max<uint64_t>(4096u, static_cast<uint64_t>(ns > 0 ? ns : 1) * 32u);
        next_decay_tick = decay_window;
        blocked_cold_evictions = 0;
        guarded_evictions = 0;
        decay_epochs = 0;
        const bool mul_ok = nl > 0 && ne > 0 &&
                            static_cast<uint64_t>(nl) <= (std::numeric_limits<size_t>::max)() / static_cast<uint64_t>(ne);
        const size_t n_total = mul_ok ? static_cast<size_t>(nl) * static_cast<size_t>(ne) : 0u;
        freq.assign(n_total, 0u);
        slot_owner.assign(ns > 0 ? (size_t) ns : 0u, -1);
        slot_tick.assign(ns > 0 ? (size_t) ns : 0u, 0u);
        layer_hand.assign(nl > 0 ? (size_t) nl : 0u, 0);
        global_hand = 0;
    }

    void backfill_from_residency(const std::vector<int32_t>& residency, int64_t live_slots) noexcept {
        const size_t cap = std::min<size_t>(slot_owner.size(), live_slots > 0 ? (size_t) live_slots : 0u);
        for (size_t at = 0; at < residency.size(); ++at) {
            const int32_t s = residency[at];
            if (s >= 0 && (size_t) s < cap) {
                slot_owner[(size_t) s] = static_cast<int32_t>(at);
                if (at < freq.size() && freq[at] == 0u) freq[at] = 1u;
            }
        }
    }

    void maybe_decay() noexcept {
        ++tick;
        if (tick < next_decay_tick) return;
        next_decay_tick = tick + decay_window;
        ++decay_epochs;
        for (uint8_t& f : freq) f >>= 1;
    }

    uint8_t bump_freq(size_t at) noexcept {
        if (at >= freq.size()) return 0u;
        if (freq[at] < kMaxFreq) ++freq[at];
        return freq[at];
    }

    void record_hit(size_t at, int32_t slot) noexcept {
        maybe_decay();
        bump_freq(at);
        if (slot >= 0 && (size_t) slot < slot_tick.size()) {
            slot_tick[(size_t) slot] = tick;
            if (slot_owner[(size_t) slot] < 0) {
                slot_owner[(size_t) slot] = static_cast<int32_t>(at);
            }
        }
    }

    void bind_slot(int32_t slot, size_t at) noexcept {
        if (slot >= 0 && (size_t) slot < slot_owner.size()) {
            slot_owner[(size_t) slot] = static_cast<int32_t>(at);
            slot_tick[(size_t) slot] = tick;
        }
    }

    // O(k) bounded clock-LFU victim selection in [range_lo, range_hi).
    // Never linearly scans the full slot arena; never evicts hot-pinned (freq >= pin_min),
    // warmer/equal, or active-token slots.
    int32_t pick_eviction_victim(int64_t layer, int64_t range_lo, int64_t range_hi,
                                 uint8_t candidate_freq, uint32_t pin_min,
                                 bool require_same_layer) noexcept {
        if (range_lo < 0 || range_hi <= range_lo || range_hi > n_slots ||
            range_hi > static_cast<int64_t>(slot_owner.size())) return -1;
        const int64_t span = range_hi - range_lo;
        int32_t& hand = (layer >= 0 && (size_t) layer < layer_hand.size())
                            ? layer_hand[(size_t) layer]
                            : global_hand;
        if (hand < range_lo || hand >= range_hi) hand = static_cast<int32_t>(range_lo);

        const uint32_t probes = static_cast<uint32_t>(std::min<int64_t>(span, kVictimProbeCount));
        int32_t best_slot = -1;
        uint8_t best_freq = kMaxFreq;
        uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();

        for (uint32_t p = 0; p < probes; ++p) {
            const int32_t s = hand;
            hand = (hand + 1 < range_hi) ? (hand + 1) : static_cast<int32_t>(range_lo);
            const int32_t owner = slot_owner[(size_t) s];
            if (owner < 0 || (size_t) owner >= freq.size()) {
                return s;  // unowned slot
            }
            if (require_same_layer && n_expert > 0 && ((int64_t) owner / n_expert) != layer) {
                continue;  // heterogeneous sized slots: never evict across layers
            }
            if (tick >= slot_tick[(size_t) s] && (tick - slot_tick[(size_t) s]) < kRecentProtectTicks) {
                continue;  // active-token protection
            }
            const uint8_t ofreq = freq[(size_t) owner];
            if (ofreq >= pin_min) {
                continue;  // hot-expert pin guard
            }
            if (candidate_freq <= ofreq) {
                continue;  // cold/equal candidate cannot evict warmer resident
            }
            if (best_slot < 0 || ofreq < best_freq || (ofreq == best_freq && slot_tick[(size_t) s] < best_tick)) {
                best_slot = s;
                best_freq = ofreq;
                best_tick = slot_tick[(size_t) s];
            }
        }
        if (best_slot < 0) {
            ++blocked_cold_evictions;
        } else {
            ++guarded_evictions;
        }
        return best_slot;
    }
};

struct LfuGuardEntry {
    const ExpertCache* owner = nullptr;
    LfuGuardState state;
};

struct LfuGuardRegistry {
    std::mutex mu;
    std::vector<LfuGuardEntry> entries;
    std::atomic<bool> any_active{false};

    LfuGuardState* find_locked(const ExpertCache* owner) noexcept {
        for (auto& e : entries) {
            if (e.owner == owner) return &e.state;
        }
        return nullptr;
    }

    LfuGuardState* get_or_create_locked(const ExpertCache* owner, int64_t nl, int64_t ne, int64_t ns,
                                        bool& created_or_reset) {
        created_or_reset = false;
        if (auto* st = find_locked(owner)) {
            if (st->n_layers != nl || st->n_expert != ne || st->n_slots != ns) {
                st->reset(nl, ne, ns);
                created_or_reset = true;
            }
            return st;
        }
        entries.push_back(LfuGuardEntry{owner, LfuGuardState{}});
        entries.back().state.reset(nl, ne, ns);
        any_active.store(true, std::memory_order_release);
        created_or_reset = true;
        return &entries.back().state;
    }

    void erase(const ExpertCache* owner) {
        if (!any_active.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].owner == owner) {
                entries[i] = std::move(entries.back());
                entries.pop_back();
                break;
            }
        }
        any_active.store(!entries.empty(), std::memory_order_release);
    }
};

LfuGuardRegistry& lfu_guard_registry() {
    static LfuGuardRegistry reg;
    return reg;
}

// Single-check slot address + capacity resolver (avoids redundant bounds/offset lookups).
bool resolve_slot(uint8_t* base, int64_t live_slots, int64_t blob,
                  const std::vector<uint64_t>& off, int32_t slot,
                  uint8_t*& dst_out, size_t& cap_out) noexcept {
    if (base == nullptr || slot < 0 || static_cast<int64_t>(slot) >= live_slots) {
        dst_out = nullptr;
        cap_out = 0;
        return false;
    }
    if (!off.empty()) {
        const size_t idx = static_cast<size_t>(slot);
        if (idx + 1u >= off.size()) {
            dst_out = nullptr;
            cap_out = 0;
            return false;
        }
        const uint64_t start = off[idx];
        dst_out = base + start;
        cap_out = static_cast<size_t>(off[idx + 1u] - start);
        return true;
    }
    dst_out = base + static_cast<size_t>(slot) * static_cast<size_t>(blob);
    cap_out = static_cast<size_t>(blob);
    return true;
}

}  // namespace

#if defined(__linux__) && defined(STRATA_USE_HIP)
uint64_t hip_auto_cache_room(uint64_t reserve, uint64_t pending, uint64_t fallback) {
    const uint64_t cap = safe_hip_cap_bytes_if_enabled();
    if (!cap) return fallback;
    // HIP can omit desktop allocations. Use the tighter observation and
    // keep the requested reserve inside the cap for late display growth.
    const auto info = query_linux_amdgpu_sysfs_vram();
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess || total < free) return fallback;
    uint64_t used = total - free;
    if (info.ok) used = std::max(used, info.used_bytes);
    return cache_room_under_cap(cap, used, free, reserve, pending);
}
#endif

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
                errno = 0;
                const long v = std::strtol(h, &end, 10);
                if (errno == 0 && end != h && *end == '\0' && v >= 0 && v <= 1024) return v;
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
bool (*refuse_segment_call)(const char* call, std::int64_t seg) = nullptr;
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
std::atomic<bool> g_cache_vmm{false};   // set_vmm
}  // namespace

void ExpertCache::set_vmm(bool enabled) { g_cache_vmm.store(enabled, std::memory_order_relaxed); }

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
    if (n_slots > (std::numeric_limits<int32_t>::max)() ||
        (uint64_t) n_slots > max_arena_bytes / (uint64_t) blob_bytes ||
        (uint64_t) n_layers > ((std::numeric_limits<size_t>::max)() / sizeof(int32_t)) / (uint64_t) n_expert) {
        err = "ExpertCache: requested slot arena or residency table size overflows";
        return false;
    }
    const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;

    if (!open_storage(want, n_slots, n_layers, n_expert, blob_bytes, {}, 0, err)) return false;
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
    if (blob_bytes > 1) {
        static std::atomic<bool> w8_w11_logged{false};
        if (!w8_w11_logged.exchange(true, std::memory_order_relaxed)) {
            namespace sb = strata::swift_bridge;
            const uint32_t mask = sb::w8_to_w11_active_mask();
            const uint32_t active = sb::w8_to_w11_active_count(mask);
            const bool deferred_moe_hc_qsa = (mask & (1u << sb::kW11DeferredMoeHcQsa)) != 0u;
            std::fprintf(stderr,
                         "strata: [swift_bridge][expert_cache] active=%u/%u mask=0x%05X "
                         "deferred_moe_hc_qsa=%d SCR=0B\n",
                         active, sb::kW8ToW11ArmCount, mask, deferred_moe_hc_qsa ? 1 : 0);
        }
    }
#endif
    return true;
}

bool ExpertCache::open_storage(uint64_t want, int64_t n_slots, int64_t n_layers, int64_t n_expert,
                               int64_t blob_bytes, std::vector<uint64_t> offsets, int64_t guard,
                               std::string& err) {
    // RX 7800 XT Safe HIP Cap (15872 MiB) guard: prevents Linux ROCm GTT spill.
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
        log_wave5_v0238_policy_once(static_cast<uint64_t>(total_b), want, n_expert, blob_bytes, safe_cap_b);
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
                          "ExpertCache: arena for %lld slots (max blob %lld B) = %.2f GiB, but only %.2f GiB of VRAM is free "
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
    } else if (g_cache_vmm.load(std::memory_order_relaxed) && vmm_available()) {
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
    if (want > 0 && cudaMemset(base_, 0, (size_t) want) != cudaSuccess) {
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
    off_ = std::move(offsets);
    guard_ = guard;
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
    lfu_guard_registry().erase(this);
    if (expert_cache_lfu_guard_enabled()) {
        auto& reg = lfu_guard_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        bool created = false;
        (void) reg.get_or_create_locked(this, n_layers_, n_expert_, slots_, created);
    }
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
    const uint64_t bytes = off.back();
    if (bytes > std::min<uint64_t>((std::numeric_limits<int64_t>::max)(), (std::numeric_limits<size_t>::max)())) {
        err = "ExpertCache: sized slot arena exceeds addressable byte limit";
        return false;
    }
    if ((uint64_t) n_layers > ((std::numeric_limits<size_t>::max)() / sizeof(int32_t)) / (uint64_t) n_expert) {
        err = "ExpertCache: residency table size overflows";
        return false;
    }
    close();
    if (!open_storage(bytes, (int64_t)slot_bytes.size(), n_layers, n_expert, mx, std::move(off), guard, err))
        return false;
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
    if (base_ != nullptr || vmm_ || !segs_.empty()) {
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
    {
        std::string pipe_err;
        (void) drain_pipelined_fills(pipe_err);
    }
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
    lfu_guard_registry().erase(this);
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
    if (static_cast<uint64_t>(layer) >= static_cast<uint64_t>(n_layers_) ||
        static_cast<uint64_t>(expert) >= static_cast<uint64_t>(n_expert_)) return kNotResident;
    const size_t at = static_cast<size_t>(layer) * static_cast<size_t>(n_expert_) + static_cast<size_t>(expert);
    if (at >= residency_.size()) return kNotResident;
    auto& reg = lfu_guard_registry();
    if (reg.any_active.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(reg.mu);
        const int32_t slot = residency_[at];
        if (live_slots_ <= 0 || static_cast<uint64_t>(static_cast<int64_t>(slot)) >= static_cast<uint64_t>(live_slots_)) {
            return kNotResident;
        }
        if (auto* st = reg.find_locked(this)) st->record_hit(at, slot);
        return slot;
    }
    const int32_t slot = residency_[at];
    // Deterministic eviction guard: a slot outside [0, live_slots_) is never treated as resident.
    if (live_slots_ <= 0 || static_cast<uint64_t>(static_cast<int64_t>(slot)) >= static_cast<uint64_t>(live_slots_)) {
        return kNotResident;
    }
    return slot;
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (sealed_ || base_ == nullptr) return kNotResident;   // STRATA_EXPERT_NIBBLE: nothing is admitted (and so filled) after the startup fill
    if (static_cast<uint64_t>(layer) >= static_cast<uint64_t>(n_layers_) ||
        static_cast<uint64_t>(expert) >= static_cast<uint64_t>(n_expert_)) return kNotResident;
    const size_t at = static_cast<size_t>(layer) * static_cast<size_t>(n_expert_) + static_cast<size_t>(expert);
    if (at >= residency_.size()) return kNotResident;
    const int32_t existing = residency_[at];
    if (existing != kNotResident) {
        if (live_slots_ > 0 && static_cast<uint64_t>(static_cast<int64_t>(existing)) < static_cast<uint64_t>(live_slots_)) {
            auto& reg = lfu_guard_registry();
            if (reg.any_active.load(std::memory_order_relaxed) && expert_cache_lfu_guard_enabled()) {
                std::lock_guard<std::mutex> lk(reg.mu);
                if (auto* st = reg.find_locked(this)) st->record_hit(at, existing);
            }
            return existing;
        }
        return kNotResident;
    }
    const bool lfu_guard = expert_cache_lfu_guard_enabled();

    if (!lfu_guard) {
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

    // Opt-in STRATA_EXPERT_CACHE_LFU_GUARD=1 path: frequency-aware hot-expert pin/decay guard.
    auto& reg = lfu_guard_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    bool created = false;
    LfuGuardState* st = reg.get_or_create_locked(this, n_layers_, n_expert_, slots_, created);
    if (created && resident() > 0) {
        st->backfill_from_residency(residency_, live_slots_);
    }
    st->maybe_decay();
    const uint8_t cand_freq = st->bump_freq(at);

    int64_t range_lo = 0;
    int64_t range_hi = live_slots_;
    if (per_layer_) {
        if ((size_t) layer >= layer_next_.size()) return kNotResident;
        int64_t lo = 0, hi = 0;
        layer_slot_range(layer, lo, hi);
        range_lo = lo;
        range_hi = std::min(hi, live_slots_);
        if ((int64_t) layer_next_[(size_t) layer] < range_hi) {
            const int32_t slot = layer_next_[(size_t) layer]++;
            residency_[at] = slot;
            ++admitted_;
            st->bind_slot(slot, at);
            return slot;
        }
    } else if (next_free_ >= 0 && next_free_ < live_slots_ && next_free_ <= (std::numeric_limits<int32_t>::max)()) {
        const int32_t slot = (int32_t) next_free_++;
        residency_[at] = slot;
        ++admitted_;
        st->bind_slot(slot, at);
        return slot;
    }

    // Cache range is full: reject one-off cold experts in O(1) without touching VRAM or issuing H2D transfers.
    if (cand_freq < LfuGuardState::kMinAdmitFreq) {
        ++st->blocked_cold_evictions;
        return kNotResident;
    }
    const uint32_t pin_min = expert_cache_lfu_pin_threshold();
    const int32_t victim = st->pick_eviction_victim(
        layer, range_lo, range_hi, cand_freq, pin_min, !off_.empty());
    if (victim < 0 || victim >= live_slots_) return kNotResident;

    const int32_t old_at = st->slot_owner[(size_t) victim];
    if (old_at >= 0 && (size_t) old_at < residency_.size() && residency_[(size_t) old_at] == victim) {
        residency_[(size_t) old_at] = kNotResident;
    }
    residency_[at] = victim;
    st->bind_slot(victim, at);
    return victim;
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
    uint8_t* dst = nullptr;
    size_t cap = 0;
    if (!resolve_slot(base_, live_slots_, blob_, off_, first_lent_slot, dst, cap) || cap == 0) return true;
    const size_t pad = std::min<size_t>(512, cap);
    if (pad == 0) return true;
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
    uint8_t* dst = nullptr;
    size_t cap = 0;
    (void) resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot", n, err)) return false;
    if (n == 0) return true;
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
    uint8_t* dst = nullptr;
    size_t cap = 0;
    (void) resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot_blocking", n, err)) return false;
    if (n == 0) return true;
#if defined(STRATA_USE_HIP)
    // Bound HIP's pageable-source staging to one expert instead of repeatedly
    // registering regions of the mmap. The blocking copy completes before reuse.
    if (!blocking_staging_ || n > blocking_staging_bytes_) {
        err = "ExpertCache::fill_slot_blocking: HIP staging buffer is too small";
        return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    const bool fits_l1d = ::strata::gfx1101::ext_wave5::Zen5VnniBudget::tile_fits_l1d(n, 0u, 0u);
    const std::size_t pf_limit = fits_l1d
        ? std::min<std::size_t>(n, ::strata::gfx1101::ext_wave5::Zen5VnniBudget::kTargetTileBytes)
        : std::min<std::size_t>(n, 512u);
    if (fits_l1d) {
        for (std::size_t pf = 0; pf < pf_limit; pf += 64u) __builtin_prefetch(host_blob + pf, 0, 1);
    } else {
        for (std::size_t pf = 0; pf < pf_limit; pf += 64u) __builtin_prefetch(host_blob + pf, 0, 0);
    }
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

bool ExpertCache::fill_slot_pipelined(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
#if !defined(STRATA_USE_HIP)
    return fill_slot_blocking(slot, host_blob, err, bytes);
#else
    if (sealed_) sealed_write("fill_slot_pipelined", slot);
    uint8_t* dst = nullptr;
    size_t cap = 0;
    (void) resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot_pipelined", n, err)) return false;
    if (n == 0) return true;

    const size_t want_bytes = ((std::max<size_t>(cap, n) + 63u) & ~size_t{63u});
    if (!pipe_stream_) {
        cudaStream_t st = nullptr;
        cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_pipelined: stream create: ") + cudaGetErrorString(e);
            return false;
        }
        pipe_stream_ = st;
        for (int k = 0; k < kPipeRing; ++k) {
            cudaEvent_t ev = nullptr;
            e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (e != cudaSuccess) {
                std::string derr;
                (void) drain_pipelined_fills(derr);
                err = std::string("ExpertCache::fill_slot_pipelined: event create: ") + cudaGetErrorString(e);
                return false;
            }
            pipe_ev_[k] = ev;
            pipe_armed_[k] = false;
        }
        pipe_idx_ = 0;
    }
    if (want_bytes > pipe_buf_bytes_) {
        cudaStream_t st = static_cast<cudaStream_t>(pipe_stream_);
        cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_pipelined: sync before grow: ") + cudaGetErrorString(e);
            return false;
        }
        for (int k = 0; k < kPipeRing; ++k) {
            if (pipe_buf_[k]) { (void) cudaFreeHost(pipe_buf_[k]); pipe_buf_[k] = nullptr; }
            pipe_armed_[k] = false;
            void* p = nullptr;
            e = cudaHostAlloc(&p, want_bytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                std::string derr;
                (void) drain_pipelined_fills(derr);
                err = std::string("ExpertCache::fill_slot_pipelined: cudaHostAlloc: ") + cudaGetErrorString(e);
                return false;
            }
            pipe_buf_[k] = static_cast<uint8_t*>(p);
        }
        pipe_buf_bytes_ = want_bytes;
    }

    const int b = pipe_idx_ & (kPipeRing - 1);
    cudaStream_t st = static_cast<cudaStream_t>(pipe_stream_);
    if (pipe_armed_[b]) {
        const cudaError_t we = cudaEventSynchronize(static_cast<cudaEvent_t>(pipe_ev_[b]));
        if (we != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_pipelined: event sync: ") + cudaGetErrorString(we);
            return false;
        }
        pipe_armed_[b] = false;
    }
    std::memcpy(pipe_buf_[b], host_blob, n);
    cudaError_t e = cudaMemcpyAsync(dst, pipe_buf_[b], n, cudaMemcpyHostToDevice, st);
    if (e == cudaSuccess && n < cap) {
        e = cudaMemsetAsync(dst + n, 0, std::min<size_t>(512, cap - n), st);
    }
    if (e == cudaSuccess) {
        e = cudaEventRecord(static_cast<cudaEvent_t>(pipe_ev_[b]), st);
    }
    if (e != cudaSuccess) {
        std::string derr;
        (void) drain_pipelined_fills(derr);
        err = std::string("ExpertCache::fill_slot_pipelined: ") + cudaGetErrorString(e);
        return false;
    }
    pipe_armed_[b] = true;
    ++pipe_idx_;
    ++fills_;
    return true;
#endif
}

bool ExpertCache::fill_slot_pipelined_parts(int32_t slot, const BlobPart* parts, int n, std::string& err) {
#if !defined(STRATA_USE_HIP)
    return fill_slot_queued_parts(slot, parts, n, err);
#else
    if (sealed_) sealed_write("fill_slot_pipelined_parts", slot);
    uint8_t* dst = nullptr;
    size_t cap = 0;
    if (!resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap) || parts == nullptr || n <= 0) {
        err = "ExpertCache::fill_slot_pipelined_parts: slot outside the arena or no pieces";
        return false;
    }
    size_t total = 0;
    for (int i = 0; i < n; ++i) {
        if (parts[i].p == nullptr || parts[i].n == 0 || parts[i].at > cap || parts[i].n > cap - parts[i].at) {
            err = "ExpertCache::fill_slot_pipelined_parts: piece outside slot";
            return false;
        }
        total = std::max<size_t>(total, parts[i].at + parts[i].n);
    }
    if (total == 0) return true;

    const size_t want_bytes = ((std::max<size_t>(cap, total) + 63u) & ~size_t{63u});
    if (!pipe_stream_) {
        cudaStream_t st = nullptr;
        cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_pipelined_parts: stream create: ") + cudaGetErrorString(e);
            return false;
        }
        pipe_stream_ = st;
        for (int k = 0; k < kPipeRing; ++k) {
            cudaEvent_t ev = nullptr;
            e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (e != cudaSuccess) {
                std::string derr;
                (void) drain_pipelined_fills(derr);
                err = std::string("ExpertCache::fill_slot_pipelined_parts: event create: ") + cudaGetErrorString(e);
                return false;
            }
            pipe_ev_[k] = ev;
            pipe_armed_[k] = false;
        }
        pipe_idx_ = 0;
    }
    if (want_bytes > pipe_buf_bytes_) {
        cudaStream_t st = static_cast<cudaStream_t>(pipe_stream_);
        cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_pipelined_parts: sync before grow: ") + cudaGetErrorString(e);
            return false;
        }
        for (int k = 0; k < kPipeRing; ++k) {
            if (pipe_buf_[k]) { (void) cudaFreeHost(pipe_buf_[k]); pipe_buf_[k] = nullptr; }
            pipe_armed_[k] = false;
            void* p = nullptr;
            e = cudaHostAlloc(&p, want_bytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                std::string derr;
                (void) drain_pipelined_fills(derr);
                err = std::string("ExpertCache::fill_slot_pipelined_parts: cudaHostAlloc: ") + cudaGetErrorString(e);
                return false;
            }
            pipe_buf_[k] = static_cast<uint8_t*>(p);
        }
        pipe_buf_bytes_ = want_bytes;
    }

    const int b = pipe_idx_ & (kPipeRing - 1);
    cudaStream_t st = static_cast<cudaStream_t>(pipe_stream_);
    if (pipe_armed_[b]) {
        const cudaError_t we = cudaEventSynchronize(static_cast<cudaEvent_t>(pipe_ev_[b]));
        if (we != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_pipelined_parts: event sync: ") + cudaGetErrorString(we);
            return false;
        }
        pipe_armed_[b] = false;
    }
    for (int i = 0; i < n; ++i) {
        std::memcpy(pipe_buf_[b] + parts[i].at, parts[i].p, parts[i].n);
    }
    cudaError_t e = cudaMemcpyAsync(dst, pipe_buf_[b], total, cudaMemcpyHostToDevice, st);
    if (e == cudaSuccess && total < cap) {
        e = cudaMemsetAsync(dst + total, 0, std::min<size_t>(512, cap - total), st);
    }
    if (e == cudaSuccess) {
        e = cudaEventRecord(static_cast<cudaEvent_t>(pipe_ev_[b]), st);
    }
    if (e != cudaSuccess) {
        std::string derr;
        (void) drain_pipelined_fills(derr);
        err = std::string("ExpertCache::fill_slot_pipelined_parts: ") + cudaGetErrorString(e);
        return false;
    }
    pipe_armed_[b] = true;
    ++pipe_idx_;
    ++fills_;
    return true;
#endif
}

bool ExpertCache::drain_pipelined_fills(std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) err;
    return true;
#else
    bool ok = true;
    if (pipe_stream_) {
        const cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(pipe_stream_));
        if (e != cudaSuccess) {
            err = std::string("ExpertCache::drain_pipelined_fills: ") + cudaGetErrorString(e);
            ok = false;
        }
    }
    for (int k = 0; k < kPipeRing; ++k) {
        if (pipe_ev_[k]) { (void) cudaEventDestroy(static_cast<cudaEvent_t>(pipe_ev_[k])); pipe_ev_[k] = nullptr; }
        if (pipe_buf_[k]) { (void) cudaFreeHost(pipe_buf_[k]); pipe_buf_[k] = nullptr; }
        pipe_armed_[k] = false;
    }
    if (pipe_stream_) {
        (void) cudaStreamDestroy(static_cast<cudaStream_t>(pipe_stream_));
        pipe_stream_ = nullptr;
    }
    pipe_buf_bytes_ = 0;
    pipe_idx_ = 0;
    return ok;
#endif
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
    uint8_t* dst = nullptr;
    size_t cap = 0;
    (void) resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap);
    size_t n = 0;
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot_queued", n, err)) return false;
    if (n == 0) return true;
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
    uint8_t* dst = nullptr;
    size_t cap = 0;
    (void) resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap);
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
    if (total == 0) return true;
    const size_t tail_len = (max_end < (uint64_t) cap) ? std::min<size_t>(512, cap - (size_t) max_end) : 0;
    bool staged = false;
    if (!universal_h2d_pool().try_submit(dst, parts, n, (size_t) max_end, cap, staged, err)) return false;
    if (!staged) {
        for (int i = 0; i < n; ) {
            if (parts[i].n == 0) { ++i; continue; }
            const uint8_t* src_p = parts[i].p;
            uint64_t dst_at = parts[i].at;
            uint64_t run_n = parts[i].n;
            int j = i + 1;
            while (j < n) {
                if (parts[j].n == 0) { ++j; continue; }
                if (parts[j].p == src_p + run_n && parts[j].at == dst_at + run_n) {
                    run_n += parts[j].n;
                    ++j;
                } else {
                    break;
                }
            }
            const cudaError_t e = cudaMemcpyAsync(dst + dst_at, src_p, (size_t) run_n, cudaMemcpyHostToDevice,
                                                  (cudaStream_t) 0);
            if (e != cudaSuccess) {
                err = std::string("ExpertCache::fill_slot_queued_parts: ") + cudaGetErrorString(e);
                return false;
            }
            i = j;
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
    cudaError_t e = cudaStreamQuery((cudaStream_t) 0);
    if (e == cudaErrorNotReady) {
        e = cudaStreamSynchronize((cudaStream_t) 0);
    }
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::sync_queued: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    uint8_t* dst_tmp = nullptr;
    size_t cap = 0;
    (void) resolve_slot(base_, live_slots_, blob_, off_, slot, dst_tmp, cap);
    const uint8_t* src = dst_tmp;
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
    thread_local std::vector<uint8_t> got;
    if (got.size() < nb) got.resize(nb);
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
