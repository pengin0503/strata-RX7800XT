#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__linux__) && __has_include(<linux/kfd_ioctl.h>) && __has_include(<drm/drm.h>)
#include <linux/kfd_ioctl.h>
#define STRATA_HAS_LINUX_KFD_IOCTL_H 1
#else
#define STRATA_HAS_LINUX_KFD_IOCTL_H 0
#include <sys/ioctl.h>
#endif

namespace strata::kfd::abi {

// Verified against torvalds/linux include/uapi/linux/kfd_ioctl.h
inline constexpr uint32_t kGfx1101TargetVersion = 110001u;
inline constexpr uint32_t kGfx1101CuCount       = 60u;
inline constexpr uint32_t kGfx1101SimdPerCu     = 2u;
inline constexpr uint32_t kGfx1101WavesPerSimd  = 16u;
inline constexpr uint32_t kGfx1101WavefrontSize = 32u;
inline constexpr uint32_t kGfx1101LdsMaxBytes   = 65536u;
inline constexpr uint64_t kGpuPageSize          = 4096ull;
inline constexpr uint64_t kHugePage2MiB         = 1ull << 21;
inline constexpr uint64_t kDoorbellWindowBytes  = 0x2000ull; // 2 pages

// Allocation flags (include/uapi/linux/kfd_ioctl.h)
inline constexpr uint32_t kAllocVram         = 1u << 0;
inline constexpr uint32_t kAllocGtt          = 1u << 1;
inline constexpr uint32_t kAllocUserptr      = 1u << 2;
inline constexpr uint32_t kAllocDoorbell     = 1u << 3;
inline constexpr uint32_t kAllocMmioRemap    = 1u << 4;
inline constexpr uint32_t kAllocUncached     = 1u << 25;
inline constexpr uint32_t kAllocCoherent     = 1u << 26;
inline constexpr uint32_t kAllocNoSubstitute = 1u << 28; // Hard 0-swap guarantee
inline constexpr uint32_t kAllocPublic       = 1u << 29;
inline constexpr uint32_t kAllocExecutable   = 1u << 30;
inline constexpr uint32_t kAllocWritable     = 1u << 31;

// Queue types
inline constexpr uint32_t kQueueTypeCompute     = 0u;
inline constexpr uint32_t kQueueTypeSdma        = 1u;
inline constexpr uint32_t kQueueTypeSdmaByEngId = 4u;

// Event types
inline constexpr uint32_t kEventTypeHwException = 3u;
inline constexpr uint32_t kEventTypeMemory      = 8u;

// Wait results
inline constexpr uint32_t kWaitComplete = 0u;
inline constexpr uint32_t kWaitTimeout  = 1u;
inline constexpr uint32_t kWaitFail     = 2u;

// MMIO remap offsets (HDP flush)
inline constexpr uint32_t kMmioRemapHdpMemFlushCntl = 0u;
inline constexpr uint32_t kMmioRemapHdpRegFlushCntl = 4u;

// Ubuntu 24.04.5 LTS RX 7800 XT VRAM caps (MiB)
inline constexpr uint64_t kVramCapDisplayMiB  = 15360ull; // 15.00 GiB (dGPU display)
inline constexpr uint64_t kVramCapHeadlessMiB = 15872ull; // 15.50 GiB (iGPU headless)

[[nodiscard]] constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

[[nodiscard]] constexpr uint64_t align_down(uint64_t v, uint64_t a) noexcept {
    return v & ~(a - 1ull);
}

struct IpVersion {
    uint32_t major{0};
    uint32_t minor{0};
    uint32_t revision{0};
};

struct GpuTopology {
    uint32_t node_index{0};
    uint32_t gpu_id{0};
    uint32_t drm_render_minor{0};
    uint32_t gfx_target_version{0};
    uint32_t simd_count{120};
    uint32_t simd_per_cu{2};
    uint32_t max_waves_per_simd{16};
    uint32_t array_count{6};
    uint32_t simd_arrays_per_engine{2};
    uint32_t cu_per_simd_array{10};
    uint32_t lds_size_in_kb{64};
    uint32_t max_slots_scratch_cu{32};
    uint32_t num_xcc{1};
    IpVersion gc{};
    IpVersion sdma0{};
    IpVersion nbif{};

    [[nodiscard]] constexpr uint32_t cu_count() const noexcept {
        if(!simd_per_cu||!num_xcc||simd_count%simd_per_cu)return 0;
        const uint32_t whole=simd_count/simd_per_cu;
        return whole%num_xcc?0u:whole/num_xcc;
    }
    [[nodiscard]] constexpr uint32_t waves_per_cu() const noexcept {
        const uint64_t n=uint64_t(max_waves_per_simd)*simd_per_cu;
        return n<=UINT32_MAX?static_cast<uint32_t>(n):0u;
    }
    [[nodiscard]] constexpr uint32_t wave_count() const noexcept {
        const uint64_t n=uint64_t(cu_count())*waves_per_cu();
        return n<=UINT32_MAX?static_cast<uint32_t>(n):0u;
    }
    // GC 11.0.0..11.0.3 require COMPUTE_PGM_RSRC1.PRIV=1; GC 11.0.4 must leave PRIV=0
    [[nodiscard]] constexpr bool requires_rsrc1_priv_workaround() const noexcept {
        return gc.major == 11u && gc.minor == 0u && gc.revision <= 3u;
    }
};

struct CwsrSizes {
    uint32_t wg_data_size{0};
    uint32_t ctl_stack_size{0};
    uint32_t ctx_save_restore_size{0};
    uint32_t debug_memory_size{0};
    uint64_t total_alloc_size{0};
};

// Verified against Linux drivers/gpu/drm/amd/amdkfd/kfd_queue.c & tinygrad ops_amd.py
// RX 7800 XT (60 CUs, 1920 waves, 1 XCC):
//   wg_data_size          = 0x1b6c000 (28,753,920 B)
//   ctl_stack_size        = 0x6000    (24,576 B)
//   ctx_save_restore_size = 0x1b72000 (28,778,496 B)
//   debug_memory_size     = 0xf000    (61,440 B)
//   total_alloc_size      = 0x1b81000 (28,839,936 B)
[[nodiscard]] constexpr CwsrSizes compute_gfx1101_cwsr(const GpuTopology& t) noexcept {
    constexpr uint64_t kVgprPerCu  = 0x60000ull; // 384 KiB
    constexpr uint64_t kSgrpPerCu  = 0x4000ull;  // 16 KiB
    constexpr uint64_t kLdsPerCu   = 0x10000ull; // 64 KiB
    constexpr uint64_t kHwregPerCu = 0x1000ull;  // 4 KiB
    // gfx1101 native support is single-XCC. Reject malformed geometry
    // instead of truncating the ABI's 32-bit size fields and allocating
    // too little context storage for the GPU.
    const uint64_t cu_cnt=t.cu_count();
    const uint64_t wave_cnt=t.wave_count();
    if(t.num_xcc!=1u||!cu_cnt||!wave_cnt)return {};
    const uint64_t wg=align_up((kVgprPerCu+kSgrpPerCu+kLdsPerCu+kHwregPerCu)*cu_cnt,kGpuPageSize);
    const uint64_t ctl=align_up(12ull*wave_cnt+8ull+40ull,kGpuPageSize);
    const uint64_t dbg=align_up(wave_cnt*32ull,64ull);
    if(wg>UINT32_MAX||ctl>UINT32_MAX||wg+ctl>UINT32_MAX||dbg>UINT32_MAX)return {};
    CwsrSizes out{};
    out.wg_data_size=uint32_t(wg);
    out.ctl_stack_size=uint32_t(ctl);
    out.ctx_save_restore_size=uint32_t(wg+ctl);
    out.debug_memory_size=uint32_t(dbg);
    out.total_alloc_size=align_up(wg+ctl+dbg,kGpuPageSize);
    return out;
}

} // namespace strata::kfd::abi
