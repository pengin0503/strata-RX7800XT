// src/core/pinned.cu - P2.S1: the pinned host arena and the parallel expert load.
#include "strata/core/pinned.hpp"
#include "arena_range_plan.hpp"
#include "strata/platform/memory.hpp"
#if defined(__linux__)
#include "strata/platform/raw_host_memory_room.hpp"
#endif
#include "strata/core/pin_budget.hpp"
#include "strata/core/arch_defaults.hpp"   // arena_skip_thp_request
#include "strata/core/page_cache_drop.hpp"   // drop_range (the drop behind the arena read, Linux)
#include "strata/kernels/cpu/expert_layout.hpp"   // per-role slice geometry for STRATA_NUMA_ARENA=1
#if defined(STRATA_USE_HIP) && defined(__linux__)   // kfd_quiet NOREG scope: Linux HIP only, every other build keeps its old text
#include "strata/core/kfd_quiet.hpp"   // NOREG: the arena's mode and its lock (the Radeon 780M class, Linux HIP)
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include "../prefill/swift_longctx_sdma_trim_w4_gfx1101.hpp"
#endif
#include <cstddef>

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <iterator>
#include <map>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

// Loader fix: `fseek`/`ftell` are 32-bit on Windows by default (and the pack is 42.9 GB), and the 64-bit
// spelling is not the same on the two platforms the engine builds for.
#ifdef _WIN32
#define STRATA_FSEEK64(f, o) _fseeki64((f), (long long) (o), SEEK_SET)
#else
#define STRATA_FSEEK64(f, o) fseeko((f), (off_t) (o), SEEK_SET)
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#endif
#include <unistd.h>
#include <linux/mman.h>
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << 26)
#endif
#endif

namespace strata::core {

#include "pinned_impl.inl"

uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed) {
    if (!p || n == 0) return seed;
    uint64_t h = seed;
    for (uint64_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

namespace {
bool clear_error() { (void) cudaGetLastError(); return true; }

struct alignas(64) IdleStackBounds {
    std::atomic<uint64_t> lo{0};
    std::atomic<uint64_t> hi{0};
};
IdleStackBounds g_idle_stack;
std::vector<uint64_t> g_held;   // sorted; set once by main() before any thread that pins exists
}  // namespace

void set_idle_thread_stack(uint64_t lo, uint64_t hi) {
    g_idle_stack.lo.store(lo, std::memory_order_relaxed);
    g_idle_stack.hi.store(hi, std::memory_order_relaxed);
}

void set_held_address_space(std::vector<uint64_t> bases) {
    std::sort(bases.begin(), bases.end());
    g_held = std::move(bases);
}

bool arena_no_register() {
#if defined(STRATA_USE_HIP) && defined(__linux__)   // kfd_quiet NOREG scope: Linux HIP only, every other build keeps its old text
    // an explicit setting wins over the engine's flag (kfd_quiet.hpp arena_unregistered: the same rule as before, testable)
    return strata::core::kfd_quiet::arena_unregistered(env_arena_pin_gib(),
                                                       arena_uma_no_register_flag().load(std::memory_order_relaxed));
#else
    const int s = env_arena_pin_gib_state();
    if (s != kPinEnvUnset) return s == kPinEnvNone;   // an explicit setting wins over the engine's flag
    return arena_uma_no_register_flag().load(std::memory_order_relaxed);
#endif
}

int arena_pin_cap_gib() {
    const int s = env_arena_pin_gib_state();
    if (s == kPinEnvUnset || s == kPinEnvNone) return -1;   // 153-igpu: handled by arena_no_register(); no cap otherwise
    if (s == kPinEnvAuto) return -2;                        // #243: the Windows shared-memory budget sets the sliced pin's cap
    return s < 0 ? -1 : s;
}

namespace {
#ifdef _WIN32
// #243: how much of the arena the sliced registration may pin on Windows when the whole arena was refused.
// Page-locked memory the GPU maps is charged to its shared (non-local) WDDM segment; pinned slice by slice until
// the driver refused one (28 GiB of a 63 GB PC), that segment was left full and every later cudaMalloc failed
// "out of memory".  4 GiB of the budget stay free for what the engine allocates after the arena; without the DXGI
// numbers, RAM/2 - 8 GiB (the budget is about half the RAM).  False: no limit could be worked out.
bool sliced_pin_limit(uint64_t& limit, std::string& why) {
    constexpr uint64_t GiB = 1ull << 30;
    char buf[256];
    int dev = 0;
    cudaDeviceProp p{};
    uint64_t budget = 0, usage = 0;
    std::string err = "no CUDA device properties";
    if (cudaGetDevice(&dev) == cudaSuccess && cached_device_props(dev, p) &&
        strata::platform::gpu_shared_memory_budget(p.luid, budget, usage, err)) {
        limit = (budget > 4 * GiB && budget - 4 * GiB > usage) ? (budget - usage - 4 * GiB) : 0;
        std::snprintf(buf, sizeof buf, "the GPU's shared-memory budget %.1f GiB - %.1f GiB in use - 4 GiB",
                      (double) budget / GiB, (double) usage / GiB);
        why = buf;
        return true;
    }
    (void) cudaGetLastError();
    const uint64_t ram = strata::platform::total_physical_memory();
    if (ram == 0) return false;
    limit = ram / 2 > 8 * GiB ? ram / 2 - 8 * GiB : 0;
    std::snprintf(buf, sizeof buf, "%s: RAM/2 - 8 GiB of %.1f GiB", err.c_str(), (double) ram / GiB);
    why = buf;
    return true;
}
#endif

std::vector<uint64_t> uniform_bounds(uint64_t bytes, uint64_t slice) {
    std::vector<uint64_t> b;
    if (slice == 0 || bytes < slice) return b;
    b.reserve((size_t) (bytes / slice) + 1u);
    for (uint64_t off = 0; slice <= bytes - off; off += slice) b.push_back(off);
    if (!b.empty()) b.push_back(b.back() + slice);
    return b;
}

#if defined(_WIN32) && defined(STRATA_USE_HIP)
// #3431.  On Windows the HIP runtime gives every cudaHostRegister'ed range a second address for the GPU (its alias), and it
// takes any host pointer inside that alias for the registered memory.  Unlike the addresses of cudaMalloc, the alias is not
// reserved in the process's own address space, so a thread stack, a heap block or a mapping can be placed there.  In about one
// engine start in ten one was (the stack of the thread that pins the arena): a cudaMemcpy from a local variable then read the
// arena, a copy back into one wrote the arena, and every long prompt was read wrong until the process ended, with no error.
// So the alias range is reserved here (address space only, nothing committed), and a range whose alias already covers memory
// in use is not kept: true when the alias is clear (or there is none), with its reservations added to `claims`.  A runtime that
// reserves the alias itself would have every range refused here, and logged.
bool claim_alias(void* host, uint64_t n, std::vector<void*>& claims, std::string& why) {
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, host, 0) != cudaSuccess || d == nullptr || d == host) {
        (void) cudaGetLastError();
        return true;
    }
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const uint64_t gran = si.dwAllocationGranularity;                 // where VirtualAlloc can start a reservation
    const uint64_t top = (uint64_t) si.lpMaximumApplicationAddress;  // nothing of the process lies above
    const uint64_t a = (uint64_t) d, end = (n > top || a > top - n) ? top : (a + n);
    std::vector<void*> got;
    MEMORY_BASIC_INFORMATION mbi;
    char msg[256] = "";
    // the granule the alias starts in: when it is free in front of the alias too, the reservation starts at its boundary, or a
    // small allocation could still be placed there and reach into the alias
    uint64_t at = a;
    const uint64_t a0 = a & ~(gran - 1);
    if (a0 < a && a0 < end && VirtualQuery((void*) a0, &mbi, sizeof mbi) == sizeof mbi && mbi.State == MEM_FREE &&
        (uint64_t) mbi.BaseAddress + mbi.RegionSize > a)
        at = a0;
    while (at < end) {
        if (VirtualQuery((void*) at, &mbi, sizeof mbi) != sizeof mbi) {
            std::snprintf(msg, sizeof msg, "VirtualQuery failed at %#llx", (unsigned long long) at);
            break;
        }
        const uint64_t re = std::min<uint64_t>((uint64_t) mbi.BaseAddress + mbi.RegionSize, end);
        const uint64_t idle_lo = g_idle_stack.lo.load(std::memory_order_relaxed), idle_hi = g_idle_stack.hi.load(std::memory_order_relaxed);
        const bool held = mbi.State == MEM_RESERVE && std::binary_search(g_held.begin(), g_held.end(), (uint64_t) mbi.AllocationBase);
        const bool idle = mbi.State != MEM_FREE && idle_lo < idle_hi && (uint64_t) mbi.AllocationBase == idle_lo && re <= idle_hi;
        if (held || idle) {
            // held: main()'s reservation, kept for the life of the process.  idle: the first thread's stack, which only waits
            at = (uint64_t) mbi.BaseAddress + mbi.RegionSize;
            continue;
        }
        if (mbi.State != MEM_FREE) {
            ULONG_PTR lo = 0, hi = 0;
            GetCurrentThreadStackLimits(&lo, &hi);
            const bool own_stack = at < (uint64_t) hi && (uint64_t) lo < re;
            const char* kind = own_stack ? "this thread's stack" : mbi.Type == MEM_IMAGE ? "a module" :
                               mbi.Type == MEM_MAPPED ? "a mapped view" : "private memory";
            std::snprintf(msg, sizeof msg, "the GPU alias [%#llx, +%llu MiB) of the range at %p covers memory in use at %#llx (%s, from %p)",
                          (unsigned long long) a, (unsigned long long) (n >> 20), host, (unsigned long long) at, kind,
                          mbi.AllocationBase);
            break;
        }
        // a free piece that starts inside a granule shares it with an allocation: nothing new can start there
        const uint64_t b = (at + gran - 1) & ~(gran - 1);
        if (b < re) {
            void* r = VirtualAlloc((void*) b, (SIZE_T) (re - b), MEM_RESERVE, PAGE_NOACCESS);
            if (r == nullptr) {
                std::snprintf(msg, sizeof msg, "could not reserve the GPU alias [%#llx, +%llu MiB) of the range at %p (error %lu)",
                              (unsigned long long) a, (unsigned long long) (n >> 20), host, GetLastError());
                break;
            }
            got.push_back(r);
        }
        at = (uint64_t) mbi.BaseAddress + mbi.RegionSize;
    }
    if (msg[0] != '\0') {
        for (void* g : got) VirtualFree(g, 0, MEM_RELEASE);
        why = msg;
        return false;
    }
    claims.insert(claims.end(), got.begin(), got.end());
    return true;
}
#endif

// after the ranges are unregistered
void release_alias_claims(std::vector<void*>& claims) {
#ifdef _WIN32
    for (void* c : claims) VirtualFree(c, 0, MEM_RELEASE);
#endif
    claims.clear();
}

// pin_register for the arena's ranges.  Windows HIP: a range whose GPU alias covers memory in use is unregistered again and
// reported as refused, so the caller's "the driver refused it" path applies to it (#3431).
#if defined(__linux__)
// every range start registered here, for unregister_arena_ranges (kfd_quiet.hpp, EXIT); bookkeeping only
alignas(64) std::mutex g_reg_mu;
std::vector<void*> g_reg_starts;

// Unordered O(1) LIFO removal: caller holds g_reg_mu.
void erase_registered_locked(void* p) noexcept {
    for (size_t i = g_reg_starts.size(); i > 0; --i) {
        if (g_reg_starts[i - 1] == p) {
            g_reg_starts[i - 1] = g_reg_starts.back();
            g_reg_starts.pop_back();
            return;
        }
    }
}

void forget_registered_range(void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(g_reg_mu);
    erase_registered_locked(p);
}

void forget_registered_ranges(void* base_ptr, const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
    if (!base_ptr || ranges.empty()) return;
    std::lock_guard<std::mutex> lk(g_reg_mu);
    auto* b = static_cast<uint8_t*>(base_ptr);
    for (const auto& r : ranges) erase_registered_locked(b + r.first);
}

void forget_registered_offsets(void* base_ptr, const std::vector<uint64_t>& offsets) {
    if (!base_ptr || offsets.empty()) return;
    std::lock_guard<std::mutex> lk(g_reg_mu);
    auto* b = static_cast<uint8_t*>(base_ptr);
    for (uint64_t off : offsets) erase_registered_locked(b + off);
}
#else
void forget_registered_range(void*) {}
void forget_registered_ranges(void*, const std::vector<std::pair<uint64_t, uint64_t>>&) {}
void forget_registered_offsets(void*, const std::vector<uint64_t>&) {}
#endif

cudaError_t register_range(PinnedArena& arena, void* p, uint64_t n) {
    if (!p || n == 0) return cudaSuccess;
    const cudaError_t e = pin_register(p, (size_t) n, cudaHostRegisterPortable | cudaHostRegisterMapped);
#if defined(__linux__)
    if (e == cudaSuccess) {
        std::lock_guard<std::mutex> lk(g_reg_mu);
        g_reg_starts.push_back(p);
    }
#endif
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    std::string why;
    if (e == cudaSuccess && !claim_alias(p, n, arena.alias_claims, why)) {
        (void) pin_unregister(p);
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata pin: %s; that range stays unregistered (#3431)\n", why.c_str());
        arena.note = "left unregistered: " + why + " (#3431); " + arena.note;
        return cudaErrorMemoryAllocation;
    }
#else
    (void) arena;
#endif
    return e;
}
}  // namespace

int unregister_arena_ranges() {
#if defined(__linux__)
    // Swap out the pointer list under the lock so driver/KFD pin_unregister ioctls run lock-free.
    std::vector<void*> pending;
    {
        std::lock_guard<std::mutex> lk(g_reg_mu);
        pending.swap(g_reg_starts);
        g_reg_starts.shrink_to_fit();
    }
    int n = 0;
    for (void* p : pending)
        if (pin_unregister(p) == cudaSuccess) ++n;
    (void) cudaGetLastError();
    return n;
#else
    return 0;
#endif
}

PinnedArena::PinnedArena(uint64_t bytes, uint64_t slice) : PinnedArena(bytes, uniform_bounds(bytes, slice)) {
    if (slice_bytes) slice_bytes = slice;   // sliced registration: record the uniform size
}

PinnedArena::PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds,
                         uint64_t max_pinned_bytes, const std::string& shared_file,
                         uint64_t shared_pack_hash) : capacity(bytes) {
    if (bytes == 0) return;
    base = reserve(bytes, backing, note, shared_file, shared_pack_hash, mapping_base, mapping_bytes,
                   /*numa_placeable=*/true);
    if (!shared_file.empty() && base != nullptr && mapping_base != nullptr)
        shared_state = reinterpret_cast<std::atomic<uint64_t>*>(static_cast<char*>(mapping_base) +
                                                                offsetof(SharedArenaHeader, reserved));
    if (base != nullptr && mapping_base == nullptr) {
        mapping_base = base;
        mapping_bytes = bytes;
    }

#if defined(_WIN32)
    // STRATA_NUMA_ARENA=1 places the slices first: the twin touches every page from node-pinned threads, so the
    // pages are resident when they register - the cost the comment below warns about, measured at ~90 ms per
    // 512 MB in the M1 prototype; a partial tier pays it once at start and buys per-slice node locality for it.
    if (base && shared_state == nullptr && backing == PageBacking::NormalPages)
        place_arena_numa_slices_win(base, bytes, note);
#elif defined(__linux__)
    if (base && shared_state == nullptr && backing == PageBacking::NormalPages)
        place_arena_numa_slices(base, bytes, note);
#endif
    // Register with CUDA BEFORE any page is touched: cudaHostRegister pins what is resident now, and a region
    // that has already been faulted in page by page is far more expensive to register and may fail outright.
    if (base && arena_no_register()) {
        // 153-igpu (UMA mode): nothing is registered; the whole arena stays resident through the working-set lock instead
        slice_bytes = 1;   // "sliced" with no slice registered: the destructor unlocks from offset registered_bytes (0)
        const char* env = env_arena_lock();
#if defined(STRATA_USE_HIP) && defined(__linux__)   // kfd_quiet NOREG scope: Linux HIP only, every other build keeps its old text
        // (kfd_quiet.hpp NOREG, the Radeon 780M class under Linux: when the engine chose this mode, no mlock is tried and nothing is said
        // about it; a STRATA_ARENA_LOCK the user set decides as before)
        const bool noreg = strata::core::kfd_quiet::noreg_flag().load(std::memory_order_relaxed);
        if (backing == PageBacking::LargePages) {
            note = "large pages are resident without a lock; " + note;
        } else if (strata::core::kfd_quiet::arena_lock_wanted(noreg, env)) {
            const strata::platform::LockResult lr = strata::platform::lock_resident((uint8_t*) base, bytes);
            locked_bytes = lr.locked_bytes;
            note = lr.note + "; " + note;
        } else if (!noreg || env != nullptr) {
            note = "arena lock disabled (STRATA_ARENA_LOCK=0); " + note;
        }
#else
        if (backing == PageBacking::LargePages) {
            note = "large pages are resident without a lock; " + note;
        } else if (!env_arena_lock_disabled()) {
            const strata::platform::LockResult lr = strata::platform::lock_resident((uint8_t*) base, bytes);
            locked_bytes = lr.locked_bytes;
            note = lr.note + "; " + note;
        } else {
            note = "arena lock disabled (STRATA_ARENA_LOCK=0); " + note;
        }
        (void) env;
#endif
        note = "NOT registered with the GPU driver (integrated GPU, UMA mode; STRATA_ARENA_PIN_GIB=0 registers it); " + note;
        return;
    }
    if (base) {
        // #243: STRATA_ARENA_PIN_GIB=N caps the registration from the start where the caller set no cap
        const int env_gib = arena_pin_cap_gib();
        uint64_t cap = max_pinned_bytes;
        std::string cap_why = "by the engine (multi-GPU under WDDM, or remote experts)";
        if (cap == 0 && env_gib > 0) {
            cap = (uint64_t) env_gib << 30;
            cap_why = "by STRATA_ARENA_PIN_GIB";
        }
#if defined(__linux__) && defined(STRATA_USE_HIP)
        // v0.2.37: Linux AMDGPU/TTM limits total pinned GTT pages via /sys/module/ttm/parameters/pages_limit (4 KiB pages).
        // Cap auto pinned RAM to 85% of that limit so hipHostRegister never stalls (overflow stays safely in pageable RAM).
        // X05 (#11266): with STRATA_PF_COMBINED_PIN_CAP=1 use the shared KV+expert cap
        //   min(85% TTM, MemAvailable); actual pin_register reserves against it atomically.
        if (env_gib != 0) {
            if (strata::core::amd_combined_pin_cap_enabled()) {
                const uint64_t combined = strata::core::amd_pinned_budget().refresh_cap();
                if (combined > 0 && (cap == 0 || combined < cap)) {
                    cap = combined;
                    cap_why = "by combined AMD pinned cap (85% TTM and MemAvailable; #11266)";
                }
            } else {
                if (std::FILE* tf = std::fopen("/sys/module/ttm/parameters/pages_limit", "r")) {
                    unsigned long long pages = 0;
                    if (std::fscanf(tf, "%llu", &pages) == 1 && pages > 0 && pages < (1ull << 48)) {
                        const uint64_t ttm_cap = static_cast<uint64_t>(0.85 * static_cast<double>(pages) * 4096.0);
                        if (ttm_cap > 0 && (cap == 0 || ttm_cap < cap)) {
                            cap = ttm_cap;
                            cap_why = "by Linux AMDGPU ttm.pages_limit (85% safe cap; overflow uses pageable RAM)";
                        }
                    }
                    std::fclose(tf);
                }
            }
        }
#endif
        const bool capped = cap > 0 && cap < bytes && bounds.size() >= 2;
        const cudaError_t e = capped ? cudaSuccess :
            register_range(*this, base, bytes);
        if (!capped && e == cudaSuccess) {
            note = "cudaHostRegister PORTABLE ok; " + note;
            registered_bytes = bytes;
        } else if (bounds.size() >= 2 && (capped || clear_error())) {
            // Plan v0.3 P5: the whole range is refused, so pin it slice by slice from the start.  The rest stays
            // resident through the working-set lock below.  (P6: slices may differ in size, one per layer.)
            slice_bytes = 1;   // sliced; the uniform constructor records the size
            bool limited = capped;
            uint64_t limit = cap;
            std::string limit_why;
#ifdef _WIN32
            // #243 (opt-in, STRATA_ARENA_PIN_GIB=auto): not up to the driver's refusal but below the shared-memory
            // budget, for a PC where the full sliced pin leaves WDDM refusing later allocations.  Not the default: a
            // 64 GB PC pins 30 GiB past that budget without trouble, and capping it at 26 cost ~20% prompt speed.
            if (!capped && env_gib == -2) limited = sliced_pin_limit(limit, limit_why);
#endif
            // When capped, try a single coalesced registration of the contiguous prefix [0, capped_end) first
            // to minimize KFD/GPUVM page-table entries on ROCm/HIP; fall back to slice-by-slice if refused.
            bool coalesced_ok = false;
            if (limited && bounds[0] == 0) {
                uint64_t capped_end = 0;
                for (size_t i = 0; i + 1 < bounds.size(); ++i) {
                    const uint64_t off = bounds[i];
                    if (bounds[i + 1] <= off || bounds[i + 1] > bytes) break;
                    const uint64_t n = bounds[i + 1] - off;
                    if (off != capped_end || off > limit || n > limit - off) break;
                    capped_end = off + n;
                }
                if (capped_end > 0) {
                    if (register_range(*this, base, capped_end) == cudaSuccess) {
                        slice_starts.push_back(0);
                        registered_bytes = capped_end;
                        registered_slices = 1;
                        coalesced_ok = true;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (!coalesced_ok) {
                slice_starts.reserve(bounds.size() - 1);
                for (size_t i = 0; i + 1 < bounds.size(); ++i) {
                    const uint64_t off = bounds[i];
                    if (off != registered_bytes || bounds[i + 1] <= off || bounds[i + 1] > bytes) break;
                    const uint64_t n = bounds[i + 1] - off;
                    if (limited && (off > limit || n > limit - off)) break;
                    if (register_range(*this, (uint8_t*) base + off, n) != cudaSuccess) {
                        (void) cudaGetLastError();
                        break;
                    }
                    slice_starts.push_back(off);
                    registered_bytes = off + n;
                    ++registered_slices;
                }
            }
            char gib[32];
            std::snprintf(gib, sizeof gib, "%.1f", (double) limit / (double) (1ull << 30));
            note = (capped ? "cudaHostRegister limited to " + std::to_string(cap >> 30) + " GiB " + cap_why + "; " :
                             "cudaHostRegister of the whole arena FAILED (" + std::string(cudaGetErrorString(e)) + "); " +
                             (limited ? "slices capped at " + std::string(gib) + " GiB (" + limit_why +
                                        "; STRATA_ARENA_PIN_GIB=auto; N sets a cap; #243); " : std::string())) +
                   std::to_string(registered_slices) + " slices pinned (" + std::to_string(registered_bytes >> 30) +
                   " GiB); " + note;
            if (registered_bytes < bytes) {
                if (backing == PageBacking::LargePages) {   // #779: large pages cannot be paged out: nothing to lock
                    note = "large pages are resident without a lock; " + note;
                } else if (!env_arena_lock_disabled()) {
                    const strata::platform::LockResult lr =
                        strata::platform::lock_resident((uint8_t*) base + registered_bytes, bytes - registered_bytes);
                    locked_bytes = lr.locked_bytes;
                    note = lr.note + "; " + note;
                }
            }
        } else {
            note = std::string("cudaHostRegister FAILED (") + cudaGetErrorString(e) +
                   ") - the arena is NOT pinned, so copies will be slow; " + note;
            // **CONSUME THE ERROR, OR IT LIES ABOUT SOMETHING ELSE LATER.**
            //
            // `cudaGetLastError()` returns the last error and CLEARS it; until something reads it, the error
            // state is sticky.  This failure is caught and handled right here - the arena is simply not pinned -
            // but leaving it set meant the next `cudaGetLastError()` in the engine, which is `gr_read`'s launch
            // check, reported "out of memory" for kernels that allocate nothing.  That cost a round: the arena
            // was written off as not fitting the machine when in fact the only thing wrong was a stale error
            // from this line.
            //
            // It is the same trap `gr.cu` warns about for ASYNC faults, in the other direction: a synchronous
            // failure is sticky too, and it lies about where it happened just as convincingly.
            (void) cudaGetLastError();
            // Plan v0.3 P0.1: keep it RESIDENT instead. Unpinned, Windows trims the arena under memory pressure
            // and the CPU pool's rate then depends on the OS; locking it through the working set needs no
            // special privilege. STRATA_ARENA_LOCK=0 is the A/B arm.
            if (backing == PageBacking::LargePages) {       // #779: large pages cannot be paged out: nothing to lock
                note = "large pages are resident without a lock; " + note;
            } else if (!env_arena_lock_disabled()) {
                const strata::platform::LockResult lr = strata::platform::lock_resident(base, bytes);
                locked_bytes = lr.locked_bytes;
                note = lr.note + "; " + note;
            } else {
                note = "arena lock disabled (STRATA_ARENA_LOCK=0); " + note;
            }
        }
    }
}

PinnedArena::PinnedArena(uint64_t bytes, ByNeed, const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                         uint64_t max_pinned_bytes, const std::string& shared_file,
                         uint64_t shared_pack_hash) : capacity(bytes) {
    by_need = true;
    if (bytes == 0) return;
    base = reserve(bytes, backing, note, shared_file, shared_pack_hash, mapping_base, mapping_bytes,
                   /*numa_placeable=*/false);
    if (!shared_file.empty() && base != nullptr && mapping_base != nullptr)
        shared_state = reinterpret_cast<std::atomic<uint64_t>*>(static_cast<char*>(mapping_base) +
                                                                offsetof(SharedArenaHeader, reserved));
    if (base != nullptr && mapping_base == nullptr) {
        mapping_base = base;
        mapping_bytes = bytes;
    }
    if (base == nullptr) return;
    // (No slice placement here: the ByNeed arena may be padded per blob - see place_arena_numa_slices_win.)
    // Register BEFORE any page is touched (see the first constructor).  Same caps as there: the engine's
    // `max_pinned_bytes`, else STRATA_ARENA_PIN_GIB=N (> 0); "auto" (-2) is the sliced pin's and does not apply.
    const int env_gib = arena_pin_cap_gib();
    uint64_t cap = max_pinned_bytes;
    if (cap == 0 && env_gib > 0) cap = (uint64_t) env_gib << 30;
#ifdef _WIN32
    // WDDM: the pin must leave margin (the budget is ~RAM/2 and later cudaMallocs need room).  Unset: 29 GiB;
    // "auto" (-2): the sliced pin's shared-memory-budget limit (29 GiB when it cannot be worked out);
    // STRATA_ARENA_PIN_GIB=0 ("the whole arena"): no cap, up to the driver's refusal.
    if (cap == 0 && env_gib != 0) {
        uint64_t lim = 0;
        std::string why;
        cap = env_gib == -2 && sliced_pin_limit(lim, why) && lim > 0 ? lim : (29ull << 30);
    }
#endif
    constexpr uint64_t kPage = 4096;
    uint64_t total = 0;
    int refused = 0;
    bool capped = false;
    const bool none = arena_no_register();   // 153-igpu UMA mode: register no range at all; every byte is a locked "hole" below
#if defined(__linux__) && defined(STRATA_USE_HIP)
    if (!none && env_gib != 0) {
        if (std::FILE* tf = std::fopen("/sys/module/ttm/parameters/pages_limit", "r")) {
            unsigned long long pages = 0;
            if (std::fscanf(tf, "%llu", &pages) == 1 && pages > 0 && pages < (1ull << 48)) {
                const uint64_t ttm_cap = static_cast<uint64_t>(0.85 * static_cast<double>(pages) * 4096.0);
                if (ttm_cap > 0 && (cap == 0 || ttm_cap < cap)) cap = ttm_cap;
            }
            std::fclose(tf);
        }
    }
#endif
    if (!none && !ranges.empty()) {
        const auto selected=arena_detail::select_pin_ranges(ranges,bytes,cap,kPage,capped);
        pin_ranges.reserve(selected.size());
        for (const auto& sp : selected) {
            const uint64_t len = sp.second - sp.first;
            if (register_range(*this, (uint8_t*) base + sp.first, len) != cudaSuccess) {
                (void) cudaGetLastError();
                refused = 1;
                break;
            }
            pin_ranges.emplace_back(sp.first, len);
            total += len;
        }
    }
    registered_bytes = total;
    registered_slices = (int) pin_ranges.size();
#if defined(__HIP_PLATFORM_AMD__)
    if (strata::prefill::swift_longctx_w4::swift_longctx_w4_env_enabled() && !pin_ranges.empty()) {
        namespace w4 = strata::prefill::swift_longctx_w4;
        std::vector<uint32_t> page_ids;
        const size_t sample_n = std::min<size_t>(pin_ranges.size(), 64u);
        page_ids.reserve(sample_n);
        for (size_t i = 0; i < sample_n; ++i) {
            page_ids.push_back(static_cast<uint32_t>(pin_ranges[i].first / kPage));
        }
        const w4::CoalesceResult cr = w4::coalesce_sdma_page_spans(page_ids, w4::kDefaultMaxSpanPages, 1u);
        static std::atomic<bool> w4_logged{false};
        if (!w4_logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata: [swift_longctx_w4][pinned] coalesced=%zu/%zu descriptors "
                         "(cap=%lld MiB, min_headroom=%lld MiB, ring_slots=%zu)\n",
                         cr.coalesced_descriptors, cr.raw_descriptors,
                         static_cast<long long>(w4::kDisplaySafeCapMiB),
                         static_cast<long long>(w4::kMinFreeHeadroomMiB),
                         w4::kSdmaRingSlots);
        }
    }
#endif
    // the holes stay resident through the working-set lock, as the sliced fallback does for its tail
    locked_ranges.reserve(pin_ranges.size() + 1);
    uint64_t cur = 0, hole_bytes = 0;
    for (const auto& r : pin_ranges) {
        if (r.first > cur) { locked_ranges.emplace_back(cur, r.first - cur); hole_bytes += r.first - cur; }
        cur = r.first + r.second;
    }
    if (cur < bytes) { locked_ranges.emplace_back(cur, bytes - cur); hole_bytes += bytes - cur; }
    note = "pin by need: " + std::to_string(pin_ranges.size()) + " ranges registered (" + std::to_string(total >> 20) +
           " MiB)" + (refused ? ", the driver refused the next one" : capped ? ", the cap was reached" : "") +
           "; " + note;
    const char* env = env_arena_lock();
    if (backing == PageBacking::LargePages) {   // #779: large pages cannot be paged out: nothing to lock
        note = "large pages are resident without a lock; " + note;
        locked_ranges.clear();
    } else if (env_arena_lock_disabled()) {
        note = "arena lock disabled (STRATA_ARENA_LOCK=0); " + note;
        locked_ranges.clear();
#if defined(STRATA_USE_HIP) && defined(__linux__)   // kfd_quiet NOREG scope: Linux HIP only, every other build keeps its old text
    } else if (none && !strata::core::kfd_quiet::arena_lock_wanted(strata::core::kfd_quiet::noreg_flag().load(std::memory_order_relaxed), env)) {
        locked_ranges.clear();   // kfd_quiet.hpp NOREG chose the unregistered arena: no mlock tried, nothing said (as in the constructor above)
#endif
    } else {
        std::vector<std::pair<void*, uint64_t>> holes;
        holes.reserve(locked_ranges.size());
        for (const auto& r : locked_ranges) holes.emplace_back((uint8_t*) base + r.first, r.second);
        const strata::platform::LockResult lr = strata::platform::lock_resident_ranges(holes);
        locked_bytes = lr.locked_bytes;
        note = lr.note + " (" + std::to_string(hole_bytes >> 20) + " MiB of holes); " + note;
        // a partial lock is unlocked region by region in the destructor; what it did not reach was never locked
        // (VirtualUnlock/munlock of an unlocked page is harmless), so the list is kept whole
    }
    (void) env;
}

PinnedArena::PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds, Deferred)
    : capacity(bytes), bounds_(bounds) {
    if (bytes == 0 || bounds.size() < 2) {
        bounds_.clear();
        bounds_.shrink_to_fit();
        return;
    }
    base = reserve(bytes, backing, note, std::string{}, 0, mapping_base, mapping_bytes,
                   /*numa_placeable=*/true);
    if (base != nullptr && mapping_base == nullptr) {
        mapping_base = base;
        mapping_bytes = bytes;
    }
#if defined(_WIN32)
    // Slice placement before the per-layer registration pipeline faults anything (see the first constructor).
    // No shared_state check: this constructor takes no shared file, the arena is always process-private.
    if (base && backing == PageBacking::NormalPages)
        place_arena_numa_slices_win(base, bytes, note);
#elif defined(__linux__)
    if (base && backing == PageBacking::NormalPages)
        place_arena_numa_slices(base, bytes, note);
#endif
    slice_bytes = 1;   // sliced: one registration per layer
}

void PinnedArena::register_slices(std::atomic<int>& ready) {
    if (bounds_.size() < 2 || bounds_.size() - 1 > (size_t) (INT_MAX - 1)) {
        bounds_.clear();
        bounds_.shrink_to_fit();
        ready.store(INT_MAX, std::memory_order_release);
        return;
    }
    const int n = (int) (bounds_.size() - 1);
    if (n > 0) slice_starts.reserve((size_t) n);
    int i = 0;
    for (; base != nullptr && i < n; ++i) {
        const uint64_t off = bounds_[(size_t) i];
        if (off != registered_bytes || bounds_[(size_t) i + 1] <= off || bounds_[(size_t) i + 1] > capacity) break;
        const uint64_t len = bounds_[(size_t) i + 1] - off;
        if (register_range(*this, (uint8_t*) base + off, len) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        slice_starts.push_back(off);
        registered_bytes = off + len;
        ++registered_slices;
        ready.store(i + 1, std::memory_order_release);
    }
    note = "cudaHostRegister per layer, pipelined with the load: " + std::to_string(registered_slices) + " of " +
           std::to_string(n) + " slices pinned; " + note;
    if (i < n && base != nullptr && registered_bytes < capacity) {   // the rest stays resident through the working-set lock, as the sliced fallback does
        if (backing == PageBacking::LargePages) {           // #779: large pages cannot be paged out: nothing to lock
            note = "large pages are resident without a lock; " + note;
        } else if (!env_arena_lock_disabled()) {
            const strata::platform::LockResult lr =
                strata::platform::lock_resident((uint8_t*) base + registered_bytes, capacity - registered_bytes);
            locked_bytes = lr.locked_bytes;
            note = lr.note + "; " + note;
        }
    }
    bounds_.clear();
    bounds_.shrink_to_fit();
    ready.store(INT_MAX, std::memory_order_release);   // every slice done (or given up on)
}

PinnedArena::~PinnedArena() {
    if (!base) return;
    if (by_need) {
        for (const auto& r : locked_ranges) strata::platform::unlock_resident((uint8_t*) base + r.first, r.second);
        forget_registered_ranges(base, pin_ranges);
        for (const auto& r : pin_ranges) {
            void* rp = (uint8_t*) base + r.first;
            pin_unregister(rp);
        }
    } else {
        if (locked_bytes) strata::platform::unlock_resident((uint8_t*) base + (slice_bytes ? registered_bytes : 0), locked_bytes);
        if (slice_bytes) {
            forget_registered_offsets(base, slice_starts);
            for (uint64_t off : slice_starts) {
                void* sp = (uint8_t*) base + off;
                pin_unregister(sp);
            }
        } else if (registered_bytes > 0) {
            forget_registered_range(base);
            pin_unregister(base);
        }
    }
    (void) cudaGetLastError();
    release_alias_claims(alias_claims);
    release(mapping_base ? mapping_base : base, mapping_bytes ? mapping_bytes : capacity);

}

LoadStats load_experts(const std::string& path, uint8_t* dst, uint64_t blob_bytes, uint64_t blobs_per_layer,
                       uint64_t layers, int threads, uint64_t chunk) {
    if (layers > (std::numeric_limits<size_t>::max)() ||
        (blob_bytes > 0 && blobs_per_layer > UINT64_MAX / blob_bytes)) {
        LoadStats st;
        st.ok = false;
        st.seconds = -1.0;
        st.error = "load_experts: layer byte size overflow";
        return st;
    }
    const uint64_t layer_bytes = blobs_per_layer * blob_bytes;
    if (layer_bytes > 0 && layers > UINT64_MAX / layer_bytes) {
        LoadStats st;
        st.ok = false;
        st.seconds = -1.0;
        st.error = "load_experts: total arena offset overflow";
        return st;
    }
    std::vector<uint64_t> off((size_t) layers), n((size_t) layers, layer_bytes);
    for (uint64_t L = 0; L < layers; ++L) off[(size_t) L] = L * layer_bytes;
    return load_experts_ranges(path, dst, off, n, threads, chunk);
}

LoadStats load_experts_direct(const std::string& path, uint8_t* dst, const std::vector<uint64_t>& layer_off,
                              const std::vector<uint64_t>& layer_bytes, int threads, uint64_t chunk,
                              const std::atomic<int>* ready) {
    LoadStats st;
    st.ok = false;
#ifdef _WIN32
    constexpr uint64_t kAlign = 4096;
    if (!dst || layer_off.size() != layer_bytes.size() || ((uintptr_t) dst % kAlign) != 0 ||
        chunk == 0 || chunk % kAlign != 0 ||
        chunk > (uint64_t) (std::numeric_limits<DWORD>::max)() ||
        layer_off.size() > (size_t) ((std::numeric_limits<int>::max)() - 1)) return st;
    struct Piece { uint64_t off, n; int layer; };
    std::vector<Piece> pieces;
    uint64_t total_pieces = 0;
    for (size_t L = 0; L < layer_bytes.size(); ++L) {
        const uint64_t lp = layer_bytes[L] / chunk + (layer_bytes[L] % chunk != 0 ? 1ULL : 0ULL);
        if (lp > (std::numeric_limits<uint64_t>::max)() - total_pieces) return st;
        total_pieces += lp;
    }
    if (total_pieces > (uint64_t) (std::numeric_limits<size_t>::max)()) return st;
    pieces.reserve((size_t) total_pieces);
    uint64_t bytes = 0;
    for (size_t L = 0; L < layer_off.size(); ++L) {
        if (layer_off[L] % kAlign != 0 || layer_bytes[L] % kAlign != 0) return st;
        if (layer_bytes[L] > (std::numeric_limits<uint64_t>::max)() - layer_off[L]) return st;
        if (layer_bytes[L] > (std::numeric_limits<uint64_t>::max)() - bytes) return st;
        for (uint64_t p = 0; p < layer_bytes[L]; p += chunk)
            pieces.push_back({layer_off[L] + p, (std::min)(chunk, layer_bytes[L] - p), (int) L});
        bytes += layer_bytes[L];
    }
    if (threads < 1) threads = 1;
    const int eff_threads = pieces.empty() ? 0 : (int) std::min<size_t>((size_t) threads, pieces.size());
    const auto t0 = std::chrono::steady_clock::now();
    alignas(64) std::atomic<size_t> next{0};
    alignas(64) std::mutex err_mu;
    std::string err;
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (std::max)(wide, 1), L'\0');
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    auto worker = [&]() {
        HANDLE h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            std::lock_guard<std::mutex> g(err_mu);
            if (err.empty())
                err = "cannot open " + path + " unbuffered (error " + std::to_string((unsigned long long) GetLastError()) + ")";
            next = pieces.size();
            return;
        }
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= pieces.size()) break;
            if (ready != nullptr)      // the slice must be registered before its pages are touched
                while (ready->load(std::memory_order_acquire) <= pieces[i].layer + 1) std::this_thread::yield();
            OVERLAPPED ov{};
            ov.Offset = (DWORD) pieces[i].off;
            ov.OffsetHigh = (DWORD) (pieces[i].off >> 32);
            DWORD got = 0;
            if (!ReadFile(h, dst + pieces[i].off, (DWORD) pieces[i].n, &got, &ov) || got != pieces[i].n) {
                std::lock_guard<std::mutex> g(err_mu);
                if (err.empty())
                    err = "short unbuffered read at offset " + std::to_string(pieces[i].off) + ": got " + std::to_string(got) +
                          " of " + std::to_string(pieces[i].n) + " B (error " +
                          std::to_string((unsigned long long) GetLastError()) + ")";
                next = pieces.size();
                break;
            }
        }
        CloseHandle(h);
    };
    if (eff_threads > 0) {
        std::vector<std::thread> pool;
        pool.reserve((size_t) (eff_threads - 1));
        try { for (int i=1;i<eff_threads;++i) pool.emplace_back(worker); }
        catch (const std::system_error&) {} // existing readers and caller consume the same queue
        worker();
        for (auto& t : pool) t.join();
    }
    st.layers = layer_off.size();
    if (!err.empty()) {
        st.seconds = -1.0;
        st.error = err;
        return st;
    }
    st.ok = true;
    st.bytes = bytes;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#else
    (void) path; (void) dst; (void) layer_off; (void) layer_bytes; (void) threads; (void) chunk; (void) ready;
#endif
    return st;
}

bool experts_unbuffered(const std::vector<std::string>& files, uint64_t arena_bytes, std::string& why,
                        bool cache_counts, uint64_t read_bytes) {
    // Intentionally uncached: engine/tests/core/file_expert_source_test.cpp mutates STRATA_UNBUFFERED_LOAD dynamically.
    const char* env = std::getenv("STRATA_UNBUFFERED_LOAD");
    if (env != nullptr && env[0] != '\0') {
        why = std::string("STRATA_UNBUFFERED_LOAD=") + env;
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 ||
            std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0) return false;
        return true;
    }
#ifdef _WIN32
    LARGE_INTEGER freq{}, a{}, b{};
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0) {
        why = "QueryPerformanceFrequency unavailable";
        return false;
    }
    constexpr DWORD kRead = 64 << 10;
    constexpr int kSamples = 16;
    std::unique_ptr<uint8_t[]> buf(new uint8_t[kRead]);
    std::vector<wchar_t> w;
    uint64_t total_bytes = 0;
    int fast = 0, n = 0;
    uint64_t seed = (uint64_t) GetTickCount64() * 6364136223846793005ull + 1442695040888963407ull;
    for (const std::string& f : files) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, f.c_str(), -1, nullptr, 0);
        w.assign((size_t) (std::max)(wide, 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, f.c_str(), -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS,
                               nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(h, &size) || size.QuadPart <= 0) { CloseHandle(h); continue; }
        total_bytes += (uint64_t) size.QuadPart;
        // random offsets: a probe must not find the blocks an earlier probe put into the cache
        for (int i = 0; i < kSamples && (uint64_t) size.QuadPart > 2ull * kRead; ++i) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            const uint64_t off = ((seed >> 17) % ((uint64_t) size.QuadPart - kRead)) / kRead * kRead;
            OVERLAPPED ov{};
            ov.Offset = (DWORD) off;
            ov.OffsetHigh = (DWORD) (off >> 32);
            DWORD got = 0;
            QueryPerformanceCounter(&a);
            const BOOL ok = ReadFile(h, buf.get(), kRead, &got, &ov);
            QueryPerformanceCounter(&b);
            if (!ok) continue;
            ++n;
            fast += (double) (b.QuadPart - a.QuadPart) * 1e6 / (double) freq.QuadPart < 30.0;
        }
        CloseHandle(h);
    }
    const bool cached = n > 0 && fast * 4 >= n * 3;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    const uint64_t avail = ms.ullAvailPhys;
    // what the cache could keep beside the arena (~4 GiB for everything else)
    const uint64_t need = read_bytes == kAllFileBytes ? total_bytes : read_bytes;
    const bool keepable = strata::platform::file_cache_keeps(avail, arena_bytes, need);
    char msg[256];
    if (read_bytes == kAllFileBytes)
        std::snprintf(msg, sizeof msg, "%d of %d probe reads from the file cache; %.1f GiB available, %.1f GiB of files",
                      fast, n, (double) avail / (1ull << 30), (double) total_bytes / (1ull << 30));
    else
        std::snprintf(msg, sizeof msg, "%.1f GiB available, %.1f GiB of it still to be taken by the RAM copy, %.1f GiB "
                      "of experts read from the files: the file cache %s keep them",
                      (double) avail / (1ull << 30), (double) arena_bytes / (1ull << 30), (double) need / (1ull << 30),
                      keepable ? "can" : "cannot");
    why = msg;
    return (!cached || !cache_counts) && !keepable;
#else
    (void) files; (void) arena_bytes; (void) cache_counts; (void) read_bytes;
    why = "buffered (not Windows)";
    return false;
#endif
}

LoadStats load_experts_ranges(const std::string& path, uint8_t* dst, const std::vector<uint64_t>& layer_off,
                              const std::vector<uint64_t>& layer_bytes, int threads, uint64_t chunk,
                              const std::atomic<int>* ready) {
    return load_experts_ranges(path, dst, layer_off, layer_bytes, threads, chunk, ready, nullptr);
}

LoadStats load_experts_ranges(const std::string& path, uint8_t* dst, const std::vector<uint64_t>& layer_off,
                              const std::vector<uint64_t>& layer_bytes, int threads, uint64_t chunk,
                              const std::atomic<int>* ready, const PadMap* pad, bool drop_behind) {
    LoadStats st;
    if (!dst || chunk == 0 || chunk > (std::numeric_limits<size_t>::max)() ||
        layer_off.size() != layer_bytes.size()) {
        st.ok = false;
        st.seconds = -1.0;
        st.error = "load_experts_ranges: invalid destination, chunk size, or layer vector mismatch";
        return st;
    }
    const uint64_t layers = (uint64_t) layer_off.size();
    if (pad != nullptr &&
        (pad->dst_off.size() < layers || pad->blob.size() < layers || pad->stride.size() < layers)) {
        st.ok = false;
        st.seconds = -1.0;
        st.error = "load_experts_ranges: pad map shorter than layer count";
        return st;
    }
    st.layers = layers;
    st.bytes = 0;
    uint64_t max_scatter=0,last_dst_end=0;
    bool ordered=true;
    std::vector<std::pair<uint64_t,uint64_t>> runs;
    // Usual monotonically placed layers need no temporary directory.
    for (size_t L = 0; L < layer_bytes.size(); ++L) {
        const uint64_t off = layer_off[L];
        const uint64_t b = layer_bytes[L];
        if (b > UINT64_MAX - st.bytes || b > UINT64_MAX - off) {
            st.ok = false;
            st.seconds = -1.0;
            st.error = "load_experts_ranges: layer offset or byte total overflow";
            return st;
        }
#ifndef _WIN32
        const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
        if (off > max_off || b > max_off - off) {
            st.ok = false;
            st.seconds = -1.0;
            st.error = "load_experts_ranges: POSIX file offset overflow";
            return st;
        }
#endif
        if (b) {
            const uint64_t start=pad?pad->dst_off[L]:off;
            uint64_t end=off+b;
            if (pad && !arena_detail::padded_span(start,pad->blob[L],pad->stride[L],b,pad->total,end)) {
                st.ok=false; st.seconds=-1; st.error="load_experts_ranges: invalid padded destination extent"; return st;
            }
            if (start<last_dst_end) ordered=false;
            last_dst_end=end;

            if (pad && b>pad->blob[L] && pad->stride[L]!=pad->blob[L]) max_scatter=std::max(max_scatter,b);
        }
        st.bytes += b;
    }
    if (!ordered) {
        // Out-of-order disjoint layers may still run concurrently. If padded
        // envelopes intersect, they may simply interleave disjoint holes:
        // preserve legal layouts and deterministic writer order without a race.
        runs.reserve(static_cast<size_t>(layers));
        for (size_t i=0;i<layers;++i) if (layer_bytes[i]) {
            uint64_t end=layer_off[i]+layer_bytes[i];
            if (pad) arena_detail::padded_span(pad->dst_off[i],pad->blob[i],pad->stride[i],layer_bytes[i],pad->total,end);
            runs.emplace_back(pad?pad->dst_off[i]:layer_off[i],end);
        }
        std::sort(runs.begin(),runs.end());
        for (size_t i=1;i<runs.size();++i) if (runs[i].first<runs[i-1].second) {
            threads=1; break;
        }
    }
    const size_t stage_size=static_cast<size_t>(std::min(chunk,max_scatter));
    if (threads < 1) threads = 1;
    const int eff_threads = (layers == 0) ? 0 : (int) std::min<uint64_t>((uint64_t) threads, layers);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> layer_hash((size_t) layers, 1469598103934665603ull);
    alignas(64) std::atomic<uint64_t> next_layer{0};
    std::atomic<size_t> staging_live{0},staging_peak{0};
    alignas(64) std::atomic<uint64_t> read_ns_sum{0};   // summed over the threads: see LoadStats::read_seconds
    alignas(64) std::atomic<uint64_t> copy_ns_sum{0};
    alignas(64) std::atomic<bool> failed{false};
    alignas(64) std::mutex err_mu;
    std::string err;

    auto record_error = [&](std::string msg) {
        failed.store(true, std::memory_order_relaxed);
        next_layer.store(layers, std::memory_order_relaxed);
        std::lock_guard<std::mutex> g(err_mu);
        if (err.empty()) err = std::move(msg);
    };

#ifndef _WIN32
    // POSIX/Linux: one shared read-only fd with lock-free pread() eliminates per-thread open/close,
    // fseeko syscalls, and per-thread glibc FILE* stdio buffers across all worker threads.
    int shared_fd = -1;
    if (eff_threads > 0) {
        shared_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (shared_fd < 0) {
            record_error("cannot open " + path);
        }
    }
    struct FdCloser {
        int fd;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } fd_closer{shared_fd};
#endif

    auto worker = [&]() {
        // Only allocate a per-thread staging buffer when scattering into a padded layout (`pad != nullptr`).
        // Use default-initialized `new uint8_t[chunk]` (no zero-fill) since pread/fread overwrites every byte.
        // For the common packed arena (`pad == nullptr`), reads land directly in `dst + off + pos`, saving
        // `threads * chunk` heap allocation and a full-arena DDR5 memcpy pass.
        struct Stage {
            std::unique_ptr<uint8_t[]> buf;
            std::atomic<size_t>& live;
            size_t held=0;
            ~Stage(){buf.reset();if(held)live.fetch_sub(held,std::memory_order_relaxed);}
        } stage{{},staging_live};
        auto& buf=stage.buf;

#ifdef _WIN32
        // One handle per thread, seeked once per layer: a shared handle would need a lock around the seek and
        // would serialise the very thing the threads are here to parallelise.  `fread` on a `FILE*` rather than
        // `std::ifstream`: see the header - MSVC's `basic_filebuf::xsgetn` splits any request larger than
        // `_INTERNAL_BUFSIZ - 1` into 4095-byte freads, which turned one 8 MiB chunk into ~2048 4 KiB reads.
        // `fread` sees a request bigger than the stream buffer and passes it to `_read()`/
        // `ReadFile()` unchanged, so the chunk size reaches the disk.  Buffered, not `FILE_FLAG_NO_BUFFERING`:
        // the cache should still hold what it can.
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            record_error("cannot open " + path);
            return;
        }
        // A `FILE*` has no destructor that closes it, and this function has early returns below (open, seek and
        // short-read failures), so the guard is what keeps the closing correct on every path.
        struct Closer {
            FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
#endif
        uint64_t read_ns = 0, copy_ns = 0;
        for (;;) {
            if (failed.load(std::memory_order_relaxed)) break;
            const uint64_t L = next_layer.fetch_add(1, std::memory_order_relaxed);
            if (L >= layers) break;
            if (ready != nullptr) {
                // Neighbouring slices can share their boundary page. The final
                // sentinel also covers layers not representable by int.
                const auto next=std::min<uint64_t>(L+1, INT_MAX-1);
                while (ready->load(std::memory_order_acquire) <= static_cast<int>(next)) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    std::this_thread::yield();
                }
            }
            const uint64_t off = layer_off[(size_t) L];
            uint64_t remaining = layer_bytes[(size_t) L];
            const bool scatter=pad && remaining>pad->blob[L] && pad->stride[L]!=pad->blob[L];
            const uint64_t dst_start=pad?pad->dst_off[L]:off;
            if (scatter && !buf) {
                buf.reset(new (std::nothrow) uint8_t[stage_size]);
                if (!buf) {record_error("load_experts_ranges: failed to allocate pad staging buffer");return;}
                stage.held=stage_size;
                const auto used=staging_live.fetch_add(stage_size,std::memory_order_relaxed)+stage_size;
                auto peak=staging_peak.load(std::memory_order_relaxed);
                while (used>peak && !staging_peak.compare_exchange_weak(peak,used,std::memory_order_relaxed)) {}
            }
            uint64_t pos = 0;
            uint64_t h = 1469598103934665603ull;
#ifdef _WIN32
            // 64-bit seek: the pack is 42.9 GB, so the 32-bit `fseek` would wrap past 4 GiB
            if (STRATA_FSEEK64(f, off) != 0) {
                record_error("seek to " + std::to_string(off) + " B failed in layer " + std::to_string(L));
                return;
            }
#elif defined(__linux__)
            if (remaining > 0) (void) posix_fadvise(shared_fd, (off_t) off, (off_t) remaining, POSIX_FADV_SEQUENTIAL);
#endif
            while (remaining > 0) {
                if (failed.load(std::memory_order_relaxed)) return;
                const uint64_t n = remaining < chunk ? remaining : chunk;
                uint8_t* const read_dst = scatter ? buf.get() : (dst + dst_start + pos);
                const auto t_read = std::chrono::steady_clock::now();
#ifdef _WIN32
                const size_t got = std::fread(read_dst, 1, (size_t) n, f);
                const bool io_err = (got != (size_t) n) && (std::ferror(f) != 0);
#else
                bool io_err = false;
                const size_t got = pread_some(shared_fd, read_dst, (size_t) n, (off_t) (off + pos), io_err);
#endif
                read_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - t_read).count();
                // A short read is EOF or an I/O error, never a silent zero fill: say WHERE and HOW SHORT, and
                // keep going no further - the caller turns this into a refused load, not a wrong answer.
                if (got != (size_t) n) {
                    record_error("short read in layer " + std::to_string(L) + ": got " + std::to_string(got) + " of "
                                 + std::to_string(n) + " B at offset " + std::to_string(off + pos)
                                 + (io_err ? " (ferror set)" : ""));
                    return;
                }
                const auto t_copy = std::chrono::steady_clock::now();
                if (scatter) {   // the padded layout: a chunk may span blobs, each lands at its own page-aligned start
                    const uint64_t B = pad->blob[(size_t) L], S = pad->stride[(size_t) L];
                    if (B == 0) {
                        record_error("zero pad blob size in layer " + std::to_string(L));
                        return;
                    }
                    for (uint64_t q = 0; q < n;) {
                        const uint64_t p = pos + q, bi = p / B, in = p % B;
                        const uint64_t m = std::min<uint64_t>(n - q, B - in);
                        std::memcpy(dst + pad->dst_off[(size_t) L] + bi * S + in, buf.get() + q, (size_t) m);
                        q += m;
                    }
                }
                h = fnv1a64(read_dst, n, h);
                copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - t_copy).count();
#if defined(__linux__)
                // this chunk is in the arena now: its file-cache pages are only a second copy.  Advice; a failure is ignored.
                if (drop_behind) (void) strata::core::page_cache_drop::drop_range(shared_fd, off + pos, n);
#endif
                pos += n;
                remaining -= n;
            }
            layer_hash[(size_t) L] = h;
        }
        read_ns_sum.fetch_add(read_ns, std::memory_order_relaxed);
        copy_ns_sum.fetch_add(copy_ns, std::memory_order_relaxed);
    };

    if (eff_threads > 0 && !failed.load(std::memory_order_relaxed)) {
        std::vector<std::thread> pool;
        pool.reserve((size_t) (eff_threads - 1));
        try { for (int i=1;i<eff_threads;++i) pool.emplace_back(worker); }
        catch (const std::system_error&) {} // existing readers and caller consume the same queue
        worker();
        for (auto& t : pool) t.join();
    }

    st.pad_staging_observed=true;
    st.pad_staging_peak_bytes=staging_peak.load(std::memory_order_relaxed);
    if (!err.empty()) {
        std::fprintf(stderr, "load_experts: %s\n", err.c_str());
        st.seconds = -1.0;
        st.ok = false;
        st.error = err;
        return st;
    }
    st.read_seconds = (double) read_ns_sum.load() / 1e9;
    st.copy_seconds = (double) copy_ns_sum.load() / 1e9;
    st.layer_checksums = std::move(layer_hash);
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

namespace {

// Lane 5: Quantization-agnostic Zen 5 64-byte cache-line alignment & <= 52 MiB MALL-capped
// double-buffered async H2D streaming helper, guarded by dynamic STRATA_UNIVERSAL_ASYNC_PREFETCH.
constexpr uint64_t kPinnedZen5CacheLine = 64ULL;
constexpr uint64_t kPinnedMallCapBytes = 52ULL * 1024ULL * 1024ULL;

inline bool pinned_universal_async_prefetch_enabled() noexcept {
    const bool enabled = [] {
        const char* v = std::getenv("STRATA_UNIVERSAL_ASYNC_PREFETCH");
        if (!v || !*v) return false;
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
               std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
               std::strcmp(v, "ON") == 0;
    }();
    return enabled;
}

inline uint64_t align_down_zen5_cl(uint64_t n) {
    return n & ~(kPinnedZen5CacheLine - 1ULL);
}

inline cudaError_t sync_stream_query_first(cudaStream_t s) noexcept {
    const cudaError_t q = cudaStreamQuery(s);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) {
        (void) cudaGetLastError();
        return q;
    }
    const cudaError_t se = cudaStreamSynchronize(s);
    if (se != cudaSuccess) (void) cudaGetLastError();
    return se;
}

}  // namespace

StreamStats stream_bandwidth(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters) {
    StreamStats st;
    st.chunk = chunk;
    if (!src || chunk == 0 || bytes < chunk || iters <= 0 ||
        chunk > (std::numeric_limits<size_t>::max)() ||
        bytes > UINT64_MAX / (uint64_t) iters) {
        st.bytes = 0;
        st.seconds = -1.0;
        return st;
    }
    st.bytes = bytes * (uint64_t) iters;
    if (pinned_universal_async_prefetch_enabled()) {
        // Double-buffered async H2D copy-stream overlap, capped at <= 52 MiB total device window
        // (2 x <= 26 MiB) and 64-byte Zen 5 cache-line aligned transfer chunks; format-agnostic byte accounting.
        // Single coalesced cudaMalloc halves VRAM allocation & GPUVM page-table overhead.
        const uint64_t half_mall = kPinnedMallCapBytes / 2ULL;
        const uint64_t eff_chunk = std::max<uint64_t>(
            kPinnedZen5CacheLine,
            align_down_zen5_cl(std::min<uint64_t>(chunk, half_mall)));
        const uint64_t slot_stride = (eff_chunk + 255ULL) & ~255ULL;
        uint8_t* dst_buf = nullptr;
        cudaStream_t streams[2] = {nullptr, nullptr};
        cudaError_t e = cudaMalloc(&dst_buf, (size_t) (2ULL * slot_stride));
        for (int i = 0; i < 2 && e == cudaSuccess; ++i) {
            e = cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
        }
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            for (int i = 0; i < 2; ++i) {
                if (streams[i]) (void) cudaStreamDestroy(streams[i]);
            }
            if (dst_buf) (void) cudaFree(dst_buf);
            st.seconds = -1.0;
            return st;
        }
        uint8_t* const dst[2] = {dst_buf, dst_buf + slot_stride};
        // Warmup pass: each stream exclusively targets dst[idx], so per-stream FIFO order serializes dst[idx] reuse.
        int idx = 0;
        bool warm_used[2] = {false, false};
        for (uint64_t off = 0; off < bytes && e == cudaSuccess; off += eff_chunk) {
            const uint64_t step = std::min<uint64_t>(eff_chunk, bytes - off);
            e = cudaMemcpyAsync(dst[idx], src + off, (size_t) step, cudaMemcpyHostToDevice, streams[idx]);
            if (e == cudaSuccess) warm_used[idx] = true;
            idx ^= 1;
        }
        for (int i = 0; i < 2; ++i) {
            if (!warm_used[i]) continue;
            const cudaError_t se = sync_stream_query_first(streams[i]);
            if (e == cudaSuccess && se != cudaSuccess) e = se;
        }

        const auto t0 = std::chrono::steady_clock::now();
        bool timed_used[2] = {false, false};
        for (int it = 0; it < iters && e == cudaSuccess; ++it) {
            for (uint64_t off = 0; off < bytes && e == cudaSuccess; off += eff_chunk) {
                const uint64_t step = std::min<uint64_t>(eff_chunk, bytes - off);
                e = cudaMemcpyAsync(dst[idx], src + off, (size_t) step, cudaMemcpyHostToDevice, streams[idx]);
                if (e == cudaSuccess) timed_used[idx] = true;
                idx ^= 1;
            }
        }
        // Always drain every stream that received work before freeing dst_buf, even if a later async submit failed.
        for (int i = 0; i < 2; ++i) {
            if (!timed_used[i]) continue;
            const cudaError_t se = sync_stream_query_first(streams[i]);
            if (e == cudaSuccess && se != cudaSuccess) e = se;
        }
        if (e != cudaSuccess) (void) cudaGetLastError();
        st.seconds = (e == cudaSuccess)
            ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
            : -1.0;
        for (int i = 0; i < 2; ++i) {
            (void) cudaStreamDestroy(streams[i]);
        }
        (void) cudaFree(dst_buf);
        return st;
    }
    uint8_t* dst = nullptr;
    cudaStream_t s{};
    if (cudaMalloc(&dst, (size_t) chunk) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "stream_bandwidth: cudaMalloc failed for %llu B\n", (unsigned long long) chunk);
        st.seconds = -1.0;
        return st;
    }
    // Non-blocking stream avoids implicit serialization with the legacy default stream on CUDA and ROCm/HIP.
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(dst);
        st.seconds = -1.0;
        return st;
    }

    st.bytes = (bytes - (bytes % chunk)) * (uint64_t) iters;
    // one untimed pass so the first transfer's page-fault and setup cost is not in the measurement
    cudaError_t e = cudaSuccess;
    bool warm_launched = false;
    for (uint64_t off = 0; chunk <= bytes - off && e == cudaSuccess; off += chunk) {
        e = cudaMemcpyAsync(dst, src + off, (size_t) chunk, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) warm_launched = true;
    }
    if (warm_launched) {
        const cudaError_t se_warm = sync_stream_query_first(s);
        if (e == cudaSuccess && se_warm != cudaSuccess) e = se_warm;
    }

    const auto t0 = std::chrono::steady_clock::now();
    bool timed_launched = false;
    for (int it = 0; it < iters && e == cudaSuccess; ++it) {
        for (uint64_t off = 0; chunk <= bytes - off && e == cudaSuccess; off += chunk) {
            e = cudaMemcpyAsync(dst, src + off, (size_t) chunk, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) timed_launched = true;
        }
    }
    // Always drain stream before freeing dst when work was submitted, even if a later async submit failed.
    if (timed_launched) {
        const cudaError_t se = sync_stream_query_first(s);
        if (e == cudaSuccess && se != cudaSuccess) e = se;
    }
    if (e != cudaSuccess) (void) cudaGetLastError();
    st.seconds = (e == cudaSuccess)
        ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
        : -1.0;

    (void) cudaStreamDestroy(s);
    (void) cudaFree(dst);
    return st;
}

}  // namespace strata::core
