#pragma once
// @strata-tier: S
// @strata-lane: L5
// engine/src/platform/win11_wddm_fixed_arena.hpp
//
// Lane 5 (Tier S): Windows 11 WDDM 3.2 Fixed-Pool & Zero-Realloc Stability Core.
// Model-agnostic static VRAM + pinned-RAM arena enforcing:
//   - Hard VRAM ceiling <= 14.50 GiB (and <= live DXGI LOCAL budget - safety margin)
//   - Hard Host RAM ceiling <= 25.50 GiB (and <= physical RAM - 4.00 GiB OS headroom; strict 0-SSD)
//   - Zero reallocations across Prefill <-> Decode <-> SpecVerify phase switches (permanent + resettable scratch)
//   - SeLockMemoryPrivilege 2 MiB Large Pages guard (with safe WorkingSet + VirtualLock fallback)
//   - Windows 11 EcoQoS disabled (PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0)
//   - WDDM env invariants (STRATA_HIP_GRAPH=0, STRATA_HIP_VMM=0, PAL_DISABLE_SDMA=1, STRATA_Q4_GRAPH!=1)
//   - Graceful GPU queue drain + idempotent unregister_arena_ranges() teardown (no force-kill)

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_WDDM_ARENA_NO_GPU)
#include <hip/hip_runtime.h>
#define STRATA_WDDM_HAS_HIP 1
#elif (defined(__CUDACC__) || defined(STRATA_USE_CUDA)) && !defined(STRATA_WDDM_ARENA_NO_GPU)
#include <cuda_runtime.h>
#define STRATA_WDDM_HAS_CUDA 1
#endif

namespace strata::platform {

// ---- Hard Windows 11 WDDM 3.2 Stability Constants ---------------------------------------------------------
inline constexpr uint64_t kWddmMiB = 1ull << 20;
inline constexpr uint64_t kWddmGiB = 1ull << 30;
inline constexpr uint64_t kWddmMaxVramBytes = (14ull * kWddmGiB) + (512ull * kWddmMiB);      // 14.50 GiB
inline constexpr uint64_t kWddmMaxHostRamBytes = (25ull * kWddmGiB) + (512ull * kWddmMiB);   // 25.50 GiB
inline constexpr uint64_t kWddmMinOsHeadroomBytes = 4ull * kWddmGiB;                         // 4.00 GiB (0-SSD)
inline constexpr uint64_t kWddmDefaultDxgiMarginBytes = 256ull * kWddmMiB;                   // 256 MiB DWM headroom
inline constexpr std::size_t kWddmDefaultAlign = 256;                                        // RDNA3 cache/DMA align

struct DxgiMemorySnapshot {
    bool valid = false;
    uint64_t local_budget_bytes = 0;
    uint64_t local_usage_bytes = 0;
    uint64_t non_local_budget_bytes = 0;
    uint64_t non_local_usage_bytes = 0;
    std::string note;
};

struct WddmArenaConfig {
    uint64_t vram_bytes = 0;                             // Total static VRAM arena (weights + KV + phase scratch)
    uint64_t host_bytes = 0;                             // Total static pinned host arena (cold experts + H2D/D2H stage)
    uint64_t dxgi_safety_margin_bytes = kWddmDefaultDxgiMarginBytes;
    const void* adapter_luid = nullptr;                  // Optional 8-byte LUID (hipDeviceProp_t::luid / cudaDeviceProp::luid)
    bool allow_large_pages = true;                       // Attempt SeLockMemoryPrivilege + MEM_LARGE_PAGES
    bool register_host_with_gpu = true;                  // hipHostRegister / cudaHostRegister host slab for zero-copy DMA
    bool enforce_wddm_env_invariants = true;             // Require STRATA_HIP_GRAPH=0, STRATA_HIP_VMM=0, PAL_DISABLE_SDMA=1
    bool disable_eco_qos = true;                         // Disable Win11 EcoQoS throttling on init
};

struct RegisteredRange {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    bool gpu_registered = false;
};

struct ArenaSlice {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    uint64_t offset = 0;
    bool ok() const noexcept { return ptr != nullptr && bytes > 0; }
};

namespace detail {

inline uint64_t align_up_u64(uint64_t value, uint64_t align) noexcept {
    if (align <= 1) return value;
    if ((align & (align - 1)) == 0) {
        const uint64_t mask = align - 1;
        if (value > (std::numeric_limits<uint64_t>::max)() - mask) return 0;
        return (value + mask) & ~mask;
    }
    const uint64_t rem = value % align;
    if (rem == 0) return value;
    const uint64_t add = align - rem;
    if (value > (std::numeric_limits<uint64_t>::max)() - add) return 0;
    return value + add;
}

inline bool env_equals(const char* name, const char* expected) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, expected) == 0;
}

inline bool env_is_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline uint64_t query_total_physical_ram() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? static_cast<uint64_t>(ms.ullTotalPhys) : 0;
#else
    return 0;
#endif
}

inline bool gpu_malloc(void** ptr, uint64_t bytes, std::string& err) {
    *ptr = nullptr;
    if (bytes == 0) return true;
#if defined(STRATA_WDDM_HAS_HIP)
    const hipError_t e = hipMalloc(ptr, static_cast<std::size_t>(bytes));
    if (e != hipSuccess) { err = std::string("hipMalloc failed: ") + hipGetErrorString(e); return false; }
    return true;
#elif defined(STRATA_WDDM_HAS_CUDA)
    const cudaError_t e = cudaMalloc(ptr, static_cast<std::size_t>(bytes));
    if (e != cudaSuccess) { err = std::string("cudaMalloc failed: ") + cudaGetErrorString(e); return false; }
    return true;
#else
    *ptr = std::malloc(static_cast<std::size_t>(bytes));
    if (*ptr == nullptr) { err = "host-fallback VRAM malloc failed"; return false; }
    return true;
#endif
}

inline void gpu_free(void* ptr) noexcept {
    if (ptr == nullptr) return;
#if defined(STRATA_WDDM_HAS_HIP)
    (void)hipFree(ptr);
#elif defined(STRATA_WDDM_HAS_CUDA)
    (void)cudaFree(ptr);
#else
    std::free(ptr);
#endif
}

inline bool gpu_host_register(void* ptr, uint64_t bytes, std::string& err) {
    if (ptr == nullptr || bytes == 0) return true;
#if defined(STRATA_WDDM_HAS_HIP)
    const hipError_t e = hipHostRegister(ptr, static_cast<std::size_t>(bytes), hipHostRegisterDefault);
    if (e != hipSuccess) { err = std::string("hipHostRegister failed: ") + hipGetErrorString(e); return false; }
    return true;
#elif defined(STRATA_WDDM_HAS_CUDA)
    const cudaError_t e = cudaHostRegister(ptr, static_cast<std::size_t>(bytes), cudaHostRegisterDefault);
    if (e != cudaSuccess) { err = std::string("cudaHostRegister failed: ") + cudaGetErrorString(e); return false; }
    return true;
#else
    (void)err;
    return true;
#endif
}

inline void gpu_host_unregister(void* ptr) noexcept {
    if (ptr == nullptr) return;
#if defined(STRATA_WDDM_HAS_HIP)
    (void)hipHostUnregister(ptr);
#elif defined(STRATA_WDDM_HAS_CUDA)
    (void)cudaHostUnregister(ptr);
#endif
}

inline void gpu_stream_sync(void* stream_handle) noexcept {
    if (stream_handle == nullptr) return;
#if defined(STRATA_WDDM_HAS_HIP)
    (void)hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream_handle));
#elif defined(STRATA_WDDM_HAS_CUDA)
    (void)cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_handle));
#endif
}

inline void gpu_device_sync() noexcept {
#if defined(STRATA_WDDM_HAS_HIP)
    (void)hipDeviceSynchronize();
#elif defined(STRATA_WDDM_HAS_CUDA)
    (void)cudaDeviceSynchronize();
#endif
}

}  // namespace detail

/// Compute the maximum safe dedicated VRAM allocation (never underflows, never > 14.50 GiB).
inline uint64_t compute_wddm_vram_cap_bytes(uint64_t dxgi_local_budget,
                                            uint64_t dxgi_local_usage,
                                            uint64_t safety_margin = kWddmDefaultDxgiMarginBytes) noexcept {
    if (dxgi_local_budget == 0) return kWddmMaxVramBytes;
    const uint64_t avail = dxgi_local_budget > dxgi_local_usage ? (dxgi_local_budget - dxgi_local_usage) : 0;
    const uint64_t usable = avail > safety_margin ? (avail - safety_margin) : 0;
    return usable < kWddmMaxVramBytes ? usable : kWddmMaxVramBytes;
}

/// Compute the maximum safe host RAM allocation (<= 25.50 GiB and always >= 4.00 GiB OS headroom for 0-SSD).
inline uint64_t compute_wddm_host_ram_cap_bytes(uint64_t phys_ram_bytes) noexcept {
    if (phys_ram_bytes == 0) return kWddmMaxHostRamBytes;
    if (phys_ram_bytes <= kWddmMinOsHeadroomBytes) return 0;
    const uint64_t by_headroom = phys_ram_bytes - kWddmMinOsHeadroomBytes;
    return by_headroom < kWddmMaxHostRamBytes ? by_headroom : kWddmMaxHostRamBytes;
}

/// Disable Windows 11 EcoQoS (Efficiency Mode) so long-running inference threads are never throttled.
inline bool disable_win11_eco_qos(std::string* note = nullptr) noexcept {
#if defined(_WIN32)
#if defined(PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
    PROCESS_POWER_THROTTLING_STATE state{};
    state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    state.StateMask = 0;  // Explicitly disable EcoQoS
    const BOOL ok = SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof(state));
    if (note != nullptr) {
        try {
            *note = ok ? "EcoQoS disabled" : ("SetProcessInformation(ProcessPowerThrottling) failed: " + std::to_string(GetLastError()));
        } catch (...) {}
    }
    return ok != 0;
#else
    if (note != nullptr) { try { *note = "PROCESS_POWER_THROTTLING_EXECUTION_SPEED unavailable in SDK"; } catch (...) {} }
    return false;
#endif
#else
    if (note != nullptr) { try { *note = "EcoQoS is Windows-only"; } catch (...) {} }
    return true;
#endif
}

/// Acquire SeLockMemoryPrivilege on the current process token for 2 MiB Large Pages.
inline bool enable_win11_lock_memory_privilege(std::string* note = nullptr) noexcept {
#if defined(_WIN32)
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
        if (note != nullptr) { try { *note = "OpenProcessToken failed (" + std::to_string(GetLastError()) + ")"; } catch (...) {} }
        return false;
    }
    LUID luid{};
    bool ok = false;
    if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &luid)) {
        TOKEN_PRIVILEGES tp{};
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Luid = luid;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        const BOOL adj = AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), nullptr, nullptr);
        const DWORD err = GetLastError();
        ok = (adj != 0 && err == ERROR_SUCCESS);
        if (note != nullptr) {
            try {
                *note = ok ? "SeLockMemoryPrivilege enabled"
                           : ("SeLockMemoryPrivilege not held (error " + std::to_string(err) + ")");
            } catch (...) {}
        }
    } else if (note != nullptr) {
        try { *note = "LookupPrivilegeValueW(SeLockMemoryPrivilege) failed (" + std::to_string(GetLastError()) + ")"; } catch (...) {}
    }
    CloseHandle(tok);
    return ok;
#else
    if (note != nullptr) { try { *note = "SeLockMemoryPrivilege is Windows-only"; } catch (...) {} }
    return false;
#endif
}

/// Query both LOCAL (dedicated VRAM) and NON_LOCAL (shared system RAM) DXGI budgets via dxgi.dll.
inline DxgiMemorySnapshot query_dxgi_vram_budget(const void* luid = nullptr) {
    DxgiMemorySnapshot snap;
#if defined(_WIN32)
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { snap.note = "dxgi.dll not found"; return snap; }
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    const auto create_fn = reinterpret_cast<CreateFactoryFn>(
        reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    IDXGIFactory1* factory = nullptr;
    if (create_fn == nullptr || FAILED(create_fn(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) ||
        factory == nullptr) {
        snap.note = "CreateDXGIFactory1 failed";
        FreeLibrary(dxgi);
        return snap;
    }
    snap.note = luid ? "no DXGI adapter matched requested LUID" : "no discrete hardware DXGI adapter found";
    for (UINT idx = 0;; ++idx) {
        IDXGIAdapter1* a1 = nullptr;
        if (factory->EnumAdapters1(idx, &a1) == DXGI_ERROR_NOT_FOUND || a1 == nullptr) break;
        DXGI_ADAPTER_DESC1 desc{};
        bool match = false;
        if (SUCCEEDED(a1->GetDesc1(&desc))) {
            if (luid != nullptr) {
                match = (std::memcmp(&desc.AdapterLuid, luid, sizeof(desc.AdapterLuid)) == 0);
            } else {
                const bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                match = !is_sw && desc.DedicatedVideoMemory >= (4ull * kWddmGiB);
            }
        }
        if (match) {
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3))) && a3 != nullptr) {
                DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
                DXGI_QUERY_VIDEO_MEMORY_INFO non_local_info{};
                const HRESULT hr_loc = a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info);
                const HRESULT hr_nl = a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &non_local_info);
                if (SUCCEEDED(hr_loc) && local_info.Budget > 0) {
                    snap.valid = true;
                    snap.local_budget_bytes = local_info.Budget;
                    snap.local_usage_bytes = local_info.CurrentUsage;
                    if (SUCCEEDED(hr_nl)) {
                        snap.non_local_budget_bytes = non_local_info.Budget;
                        snap.non_local_usage_bytes = non_local_info.CurrentUsage;
                    }
                    snap.note = "DXGI LOCAL+NON_LOCAL budget queried";
                } else {
                    snap.note = "QueryVideoMemoryInfo(LOCAL) failed";
                }
                a3->Release();
            } else {
                snap.note = "QueryInterface(IDXGIAdapter3) failed";
            }
            a1->Release();
            break;
        }
        a1->Release();
    }
    factory->Release();
    FreeLibrary(dxgi);
#else
    (void)luid;
    snap.note = "DXGI is Windows-only";
#endif
    return snap;
}

/// Verify mandatory Windows 11 WDDM 3.2 runtime environment invariants.
inline bool verify_wddm_env_invariants(std::string& err) {
#if defined(_WIN32)
    if (!detail::env_equals("STRATA_HIP_GRAPH", "0")) {
        err = "WDDM invariant violation: STRATA_HIP_GRAPH must be 0";
        return false;
    }
    if (!detail::env_equals("STRATA_HIP_VMM", "0")) {
        err = "WDDM invariant violation: STRATA_HIP_VMM must be 0";
        return false;
    }
    if (!detail::env_equals("PAL_DISABLE_SDMA", "1")) {
        err = "WDDM invariant violation: PAL_DISABLE_SDMA must be 1";
        return false;
    }
    if (detail::env_is_one("STRATA_Q4_GRAPH")) {
        err = "WDDM invariant violation: STRATA_Q4_GRAPH=1 conflicts with STRATA_HIP_GRAPH=0";
        return false;
    }
#else
    (void)err;
#endif
    return true;
}

/// Model-agnostic pre-allocated static VRAM + pinned-RAM arena with zero phase-switch reallocs.
class Win11WddmFixedArena {
public:
    Win11WddmFixedArena() = default;
    ~Win11WddmFixedArena() { shutdown_gracefully(); }

    Win11WddmFixedArena(const Win11WddmFixedArena&) = delete;
    Win11WddmFixedArena& operator=(const Win11WddmFixedArena&) = delete;

    bool init(const WddmArenaConfig& cfg, std::string& err) {
        shutdown_gracefully();
        draining_.store(false, std::memory_order_release);

        if (cfg.enforce_wddm_env_invariants && !verify_wddm_env_invariants(err)) {
            return false;
        }
        if (cfg.disable_eco_qos) {
            eco_qos_disabled_ = disable_win11_eco_qos(&eco_qos_note_);
        }

        // 1. Enforce dedicated VRAM <= 14.50 GiB and live DXGI LOCAL budget.
        dxgi_init_ = query_dxgi_vram_budget(cfg.adapter_luid);
        const uint64_t vram_cap = dxgi_init_.valid
            ? compute_wddm_vram_cap_bytes(dxgi_init_.local_budget_bytes, dxgi_init_.local_usage_bytes, cfg.dxgi_safety_margin_bytes)
            : kWddmMaxVramBytes;
        if (cfg.vram_bytes > vram_cap) {
            err = "requested VRAM arena (" + std::to_string(cfg.vram_bytes / kWddmMiB) +
                  " MiB) exceeds WDDM cap (" + std::to_string(vram_cap / kWddmMiB) + " MiB; hard max 14.50 GiB)";
            return false;
        }

        // 2. Enforce pinned Host RAM <= 25.50 GiB and >= 4.00 GiB OS headroom (strict 0-SSD).
        const uint64_t phys_ram = detail::query_total_physical_ram();
        const uint64_t host_cap = compute_wddm_host_ram_cap_bytes(phys_ram);
        if (cfg.host_bytes > host_cap) {
            err = "requested Host RAM arena (" + std::to_string(cfg.host_bytes / kWddmMiB) +
                  " MiB) exceeds 0-SSD RAM cap (" + std::to_string(host_cap / kWddmMiB) + " MiB; hard max 25.50 GiB)";
            return false;
        }

        // 3. Allocate single static VRAM slab upfront (zero subsequent hipMalloc/cudaMalloc).
        if (cfg.vram_bytes > 0) {
            if (!detail::gpu_malloc(&vram_base_, cfg.vram_bytes, err)) {
                shutdown_gracefully();
                return false;
            }
            vram_capacity_ = cfg.vram_bytes;
        }

        // 4. Allocate single static Host RAM slab with Large Pages guard + optional GPU registration.
        if (cfg.host_bytes > 0) {
            if (!alloc_host_slab(cfg.host_bytes, cfg.allow_large_pages, err)) {
                shutdown_gracefully();
                return false;
            }
            if (cfg.register_host_with_gpu) {
                if (!register_arena_range(host_base_, host_capacity_, err)) {
                    shutdown_gracefully();
                    return false;
                }
            }
        }

        cfg_ = cfg;
        initialized_ = true;
        frozen_ = false;
        realloc_count_ = 0;
        return true;
    }

    /// Track GPU streams that must be drained cleanly before unregister_arena_ranges().
    void track_stream(void* stream_handle) {
        if (stream_handle == nullptr) return;
        for (void* existing : tracked_streams_) {
            if (existing == stream_handle) return;
        }
        tracked_streams_.push_back(stream_handle);
    }

    /// Explicitly register an additional host sub-range with the GPU runtime for DMA tracking.
    bool register_arena_range(void* ptr, uint64_t bytes, std::string& err) {
        if (ptr == nullptr || bytes == 0) return true;
        for (const RegisteredRange& r : registered_ranges_) {
            if (r.ptr == ptr && r.bytes == bytes && r.gpu_registered) return true;
        }
        if (!detail::gpu_host_register(ptr, bytes, err)) return false;
        registered_ranges_.push_back(RegisteredRange{ptr, bytes, true});
        return true;
    }

    /// Permanent VRAM sub-allocation (weights, static KV cache, fixed logits/speculative buffers).
    /// Must be called before freeze().
    ArenaSlice alloc_vram_permanent(uint64_t bytes, std::size_t align = kWddmDefaultAlign) noexcept {
        if (!initialized_ || frozen_ || bytes == 0 || vram_base_ == nullptr) return {};
        const uint64_t off = detail::align_up_u64(vram_perm_used_, align);
        if (off == 0 && vram_perm_used_ > 0) return {};
        if (bytes > vram_capacity_ || off > vram_capacity_ - bytes) return {};
        vram_perm_used_ = off + bytes;
        vram_scratch_cursor_ = vram_perm_used_;
        if (vram_perm_used_ > vram_peak_used_) vram_peak_used_ = vram_perm_used_;
        return ArenaSlice{static_cast<uint8_t*>(vram_base_) + off, bytes, off};
    }

    /// Permanent Host pinned sub-allocation (cold MoE experts, fixed H2D/D2H staging buffers).
    ArenaSlice alloc_host_permanent(uint64_t bytes, std::size_t align = kWddmDefaultAlign) noexcept {
        if (!initialized_ || frozen_ || bytes == 0 || host_base_ == nullptr) return {};
        const uint64_t off = detail::align_up_u64(host_perm_used_, align);
        if (off == 0 && host_perm_used_ > 0) return {};
        if (bytes > host_capacity_ || off > host_capacity_ - bytes) return {};
        host_perm_used_ = off + bytes;
        host_scratch_cursor_ = host_perm_used_;
        if (host_perm_used_ > host_peak_used_) host_peak_used_ = host_perm_used_;
        return ArenaSlice{static_cast<uint8_t*>(host_base_) + off, bytes, off};
    }

    /// Freeze permanent layout. After freeze(), no VRAM/Host allocations or resizes may occur;
    /// Prefill <-> Decode <-> SpecVerify reuse the pre-allocated tail via reset_scratch().
    void freeze() noexcept {
        frozen_ = true;
        vram_scratch_cursor_ = vram_perm_used_;
        host_scratch_cursor_ = host_perm_used_;
    }

    /// Reset transient phase scratch watermarks (O(1), zero WDDM/HIP calls).
    void reset_scratch() noexcept {
        vram_scratch_cursor_ = vram_perm_used_;
        host_scratch_cursor_ = host_perm_used_;
    }

    /// Allocate transient phase scratch (e.g., Prefill GEMM workspace or Decode activations) from frozen tail.
    ArenaSlice alloc_vram_scratch(uint64_t bytes, std::size_t align = kWddmDefaultAlign) noexcept {
        if (!initialized_ || bytes == 0 || vram_base_ == nullptr || draining_.load(std::memory_order_acquire)) return {};
        const uint64_t off = detail::align_up_u64(vram_scratch_cursor_, align);
        if (off == 0 && vram_scratch_cursor_ > 0) return {};
        if (bytes > vram_capacity_ || off > vram_capacity_ - bytes) return {};
        vram_scratch_cursor_ = off + bytes;
        if (vram_scratch_cursor_ > vram_peak_used_) vram_peak_used_ = vram_scratch_cursor_;
        return ArenaSlice{static_cast<uint8_t*>(vram_base_) + off, bytes, off};
    }

    ArenaSlice alloc_host_scratch(uint64_t bytes, std::size_t align = kWddmDefaultAlign) noexcept {
        if (!initialized_ || bytes == 0 || host_base_ == nullptr || draining_.load(std::memory_order_acquire)) return {};
        const uint64_t off = detail::align_up_u64(host_scratch_cursor_, align);
        if (off == 0 && host_scratch_cursor_ > 0) return {};
        if (bytes > host_capacity_ || off > host_capacity_ - bytes) return {};
        host_scratch_cursor_ = off + bytes;
        if (host_scratch_cursor_ > host_peak_used_) host_peak_used_ = host_scratch_cursor_;
        return ArenaSlice{static_cast<uint8_t*>(host_base_) + off, bytes, off};
    }

    /// Runtime DXGI guard: verify dedicated VRAM <= 14.50 GiB and no shared-memory spillover occurred.
    bool verify_no_wddm_spillover(uint64_t non_local_tolerance_bytes = 64ull * kWddmMiB,
                                  std::string* diag = nullptr) const {
        const DxgiMemorySnapshot cur = query_dxgi_vram_budget(cfg_.adapter_luid);
        if (!cur.valid) return true;
        if (cur.local_usage_bytes > kWddmMaxVramBytes) {
            if (diag) *diag = "DXGI LOCAL usage exceeded 14.50 GiB ceiling";
            return false;
        }
        if (dxgi_init_.valid && cur.non_local_usage_bytes > dxgi_init_.non_local_usage_bytes &&
            (cur.non_local_usage_bytes - dxgi_init_.non_local_usage_bytes) > non_local_tolerance_bytes) {
            if (diag) *diag = "WDDM shared-memory (NON_LOCAL) spillover detected";
            return false;
        }
        return true;
    }

    /// Safe, idempotent graceful drain hook:
    /// 1) Mark draining  2) Drain tracked streams + device queues  3) Unregister all GPU-pinned host ranges.
    void unregister_arena_ranges() noexcept {
        draining_.store(true, std::memory_order_release);
        for (void* st : tracked_streams_) {
            detail::gpu_stream_sync(st);
        }
        if (initialized_ || !registered_ranges_.empty() || vram_base_ != nullptr) {
            detail::gpu_device_sync();
        }
        for (auto it = registered_ranges_.rbegin(); it != registered_ranges_.rend(); ++it) {
            if (it->gpu_registered && it->ptr != nullptr) {
                detail::gpu_host_unregister(it->ptr);
                it->gpu_registered = false;
            }
        }
        registered_ranges_.clear();
    }

    /// Full graceful shutdown: drain queues, unregister pinned ranges, unlock/release host & VRAM arenas.
    void shutdown_gracefully() noexcept {
        unregister_arena_ranges();
        tracked_streams_.clear();
        free_host_slab();
        if (vram_base_ != nullptr) {
            detail::gpu_free(vram_base_);
            vram_base_ = nullptr;
        }
        vram_capacity_ = vram_perm_used_ = vram_scratch_cursor_ = vram_peak_used_ = 0;
        host_capacity_ = host_perm_used_ = host_scratch_cursor_ = host_peak_used_ = 0;
        initialized_ = false;
        frozen_ = false;
        eco_qos_disabled_ = false;
        eco_qos_note_.clear();
        large_page_note_.clear();
    }

    // ---- Introspection / Telemetry ------------------------------------------------------------------------
    bool initialized() const noexcept { return initialized_; }
    bool frozen() const noexcept { return frozen_; }
    bool used_large_pages() const noexcept { return host_used_large_pages_; }
    bool eco_qos_disabled() const noexcept { return eco_qos_disabled_; }
    uint64_t vram_capacity_bytes() const noexcept { return vram_capacity_; }
    uint64_t vram_permanent_bytes() const noexcept { return vram_perm_used_; }
    uint64_t vram_peak_bytes() const noexcept { return vram_peak_used_; }
    uint64_t host_capacity_bytes() const noexcept { return host_capacity_; }
    uint64_t host_permanent_bytes() const noexcept { return host_perm_used_; }
    uint64_t host_peak_bytes() const noexcept { return host_peak_used_; }
    uint64_t realloc_count() const noexcept { return realloc_count_; }
    std::size_t registered_range_count() const noexcept { return registered_ranges_.size(); }
    const DxgiMemorySnapshot& initial_dxgi_snapshot() const noexcept { return dxgi_init_; }

private:
    bool alloc_host_slab(uint64_t bytes, bool allow_large_pages, std::string& err) {
#if defined(_WIN32)
        if (allow_large_pages) {
            const bool priv_ok = enable_win11_lock_memory_privilege(&large_page_note_);
            const SIZE_T lp_min = GetLargePageMinimum();
            if (priv_ok && lp_min > 0) {
                const uint64_t aligned = detail::align_up_u64(bytes, static_cast<uint64_t>(lp_min));
                const uint64_t host_cap = compute_wddm_host_ram_cap_bytes(detail::query_total_physical_ram());
                if (aligned > 0 && aligned <= host_cap) {
                    void* p = VirtualAlloc(nullptr, static_cast<SIZE_T>(aligned),
                                           MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
                    if (p != nullptr) {
                        host_base_ = p;
                        host_capacity_ = aligned;
                        host_used_large_pages_ = true;
                        host_virtual_locked_ = false;  // Large pages are inherently non-pageable
                        return true;
                    }
                }
            }
        }
        void* p = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p == nullptr) {
            err = "VirtualAlloc(" + std::to_string(bytes / kWddmMiB) + " MiB) failed (" + std::to_string(GetLastError()) + ")";
            return false;
        }
        host_base_ = p;
        host_capacity_ = bytes;
        host_used_large_pages_ = false;
        // Raise minimum working set once and lock in 1 GiB chunks to preserve 0-SSD residency.
        HANDLE self = GetCurrentProcess();
        SIZE_T min_ws = 0, max_ws = 0;
        DWORD flags = 0;
        host_locked_bytes_ = 0;
        if (GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
            const SIZE_T margin = static_cast<SIZE_T>(512ull * kWddmMiB);
            const SIZE_T max_sz = (std::numeric_limits<SIZE_T>::max)();
            if (bytes <= static_cast<uint64_t>(max_sz - margin)) {
                const SIZE_T req_min = static_cast<SIZE_T>(bytes) + margin;
                const SIZE_T new_min = min_ws > req_min ? min_ws : req_min;
                const SIZE_T req_max = (new_min <= max_sz - margin) ? (new_min + margin) : max_sz;
                const SIZE_T new_max = max_ws > req_max ? max_ws : req_max;
                if (SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                               QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
                    const uint64_t chunk = kWddmGiB;
                    uint64_t locked = 0;
                    for (uint64_t off = 0; off < bytes; off += chunk) {
                        const uint64_t n = (bytes - off) < chunk ? (bytes - off) : chunk;
                        if (!VirtualLock(static_cast<uint8_t*>(p) + off, static_cast<SIZE_T>(n))) {
                            break;
                        }
                        locked += n;
                    }
                    host_locked_bytes_ = locked;
                    host_virtual_locked_ = (locked == bytes);
                }
            }
        }
        return true;
#else
        (void)allow_large_pages;
        void* p = std::malloc(static_cast<std::size_t>(bytes));
        if (p == nullptr) { err = "host arena malloc failed"; return false; }
        host_base_ = p;
        host_capacity_ = bytes;
        return true;
#endif
    }

    void free_host_slab() noexcept {
        if (host_base_ == nullptr) return;
#if defined(_WIN32)
        if (host_locked_bytes_ > 0 && !host_used_large_pages_) {
            const uint64_t chunk = kWddmGiB;
            for (uint64_t off = 0; off < host_locked_bytes_; off += chunk) {
                const uint64_t n = (host_locked_bytes_ - off) < chunk ? (host_locked_bytes_ - off) : chunk;
                (void)VirtualUnlock(static_cast<uint8_t*>(host_base_) + off, static_cast<SIZE_T>(n));
            }
        }
        (void)VirtualFree(host_base_, 0, MEM_RELEASE);
#else
        std::free(host_base_);
#endif
        host_base_ = nullptr;
        host_used_large_pages_ = false;
        host_virtual_locked_ = false;
        host_locked_bytes_ = 0;
    }

    WddmArenaConfig cfg_{};
    DxgiMemorySnapshot dxgi_init_{};
    void* vram_base_ = nullptr;
    void* host_base_ = nullptr;
    uint64_t vram_capacity_ = 0, vram_perm_used_ = 0, vram_scratch_cursor_ = 0, vram_peak_used_ = 0;
    uint64_t host_capacity_ = 0, host_perm_used_ = 0, host_scratch_cursor_ = 0, host_peak_used_ = 0;
    uint64_t realloc_count_ = 0;
    bool initialized_ = false;
    bool frozen_ = false;
    bool host_used_large_pages_ = false;
    bool host_virtual_locked_ = false;
    uint64_t host_locked_bytes_ = 0;
    bool eco_qos_disabled_ = false;
    std::atomic<bool> draining_{false};
    std::string eco_qos_note_;
    std::string large_page_note_;
    std::vector<void*> tracked_streams_;
    std::vector<RegisteredRange> registered_ranges_;
};

}  // namespace strata::platform
