#pragma once
// Consolidated Linux + AMD RDNA3 (gfx1101, 60 CUs, 16 GiB VRAM, 32 GiB RAM, ROCm 10.2)
// adaptation header synthesizing Niko1221/Strata commits:
//   - 2fd1fd7a / 25e8ab62 (NemoChonk HIP Round 2: VRAM reclaim, pp-pool 4096, bucketed WMMA, skip rollback, MTP_STATS)
//   - 3f5560e1 / ab713866 (full-MTP depth 1..6, kLayerSlotWeights[28], zero-history GDP commit, adaptive spec2)
//   - c7084cf8 / a44762f0 / d8d6a808 / fd70d868 (SYCL 4/5-gram LOOK, prefix-cache MTP, RAM-backed pp-pool guard, zero-drain)
// Pure C++20 header with zero static getenv, zero raw atoi, and zero hipGraph inside kernel .hip files.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::nemochonk::rdna3_v0238 {

// --- 1. VRAM Reclaim & pp-pool 4096 policy (2fd1fd7a) ---
constexpr std::uint32_t kDefaultTmax = 1024U;
constexpr std::uint32_t kPpPoolMaxChunk = 4096U;
constexpr std::uint64_t kPpDeferMinVramBytes = (7ULL * 1024ULL + 512ULL) * 1024ULL * 1024ULL;  // 7.5 GiB
constexpr std::uint64_t kPoolChunkAlignBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB MALL-aligned

struct RuntimeMemoryPolicy {
    bool gdp_wy_enabled = false;     // RDNA3: skip d_gdp_wy allocation
    bool wmma_gemm_enabled = true;   // RDNA3: skip d_wscratch allocation
    bool direct_pin_enabled = false; // Opt-in only (regressed on 20 GiB RX 7900 XT vs LRU pool)
    std::uint32_t tmax = kDefaultTmax;
    std::uint32_t pp_max = kPpPoolMaxChunk;
    bool pp_defer = true;
};

constexpr RuntimeMemoryPolicy make_gfx1101_memory_policy(std::uint64_t total_vram_bytes,
                                                         bool direct_pin_opt_in = false) noexcept {
    RuntimeMemoryPolicy p{};
    p.gdp_wy_enabled = false;
    p.wmma_gemm_enabled = true;
    p.direct_pin_enabled = direct_pin_opt_in;
    p.tmax = kDefaultTmax;
    p.pp_max = kPpPoolMaxChunk;
    p.pp_defer = (total_vram_bytes >= kPpDeferMinVramBytes);
    return p;
}

constexpr std::uint64_t tail_clamped_pool_chunk(std::uint64_t remaining_bytes) noexcept {
    return (remaining_bytes < kPoolChunkAlignBytes) ? remaining_bytes : kPoolChunkAlignBytes;
}

// --- 2. RAM-backed / shadow-backed pp-pool borrow guard (d8d6a808 / fd70d868) ---
constexpr bool allow_pp_pool_borrow(std::uint64_t disp_tot, std::uint64_t disp_unbacked) noexcept {
    if (disp_tot > 0 && disp_unbacked * 4ULL > disp_tot) return false;
    return true;
}

constexpr std::uint32_t adaptive_pp_chunk_size(std::size_t prompt_len,
                                               std::uint32_t base_chunk = 1024U) noexcept {
    if (prompt_len >= 6144U) return 4096U;
    if (prompt_len >= 2048U) return 2048U;
    return base_chunk;
}

// --- 3. 4/5-gram LOOK drafter + adaptive verify-cost gate (c7084cf8 / a44762f0) ---
constexpr std::uint32_t kLookMask = 65535U;  // 256 KiB table
constexpr std::size_t kLookTableBytes = static_cast<std::size_t>(kLookMask + 1U) * sizeof(std::uint32_t);
constexpr int kHistSlots = 8;
constexpr int kVringDepth = 4;
constexpr int kMaxVerifyJobs = 32;

constexpr int adaptive_look_eff_max_d(int requested_max_d,
                                      double ewma_ver2,
                                      double ewma_ver4,
                                      double ewma_acc) noexcept {
    if (requested_max_d > 2 && ewma_ver2 > 0.0 && ewma_ver4 > 1.45 * ewma_ver2 && ewma_acc < 0.42) {
        return 2;
    }
    return requested_max_d;
}

// --- 4. Skip full-accept rollback (2fd1fd7a / 3f5560e1) ---
constexpr bool should_skip_full_accept_rollback(int n_acc, int k_draft) noexcept {
    return k_draft <= 0 || n_acc >= k_draft;
}

// --- 5. Bucketed WMMA prefill planner (25e8ab62) ---
enum class WmmaPrefillBucket : int {
    Tile16 = 1,  // rem <= 16 -> NT_M = 1
    Tile32 = 2,  // 17..32    -> NT_M = 2
    Tile64 = 4,  // > 32      -> NT_M = 4
};

constexpr WmmaPrefillBucket select_wmma_prefill_bucket(int pair_count) noexcept {
    if (pair_count <= 16) return WmmaPrefillBucket::Tile16;
    if (pair_count <= 32) return WmmaPrefillBucket::Tile32;
    return WmmaPrefillBucket::Tile64;
}

// --- 6. Full-MTP depth 1..6 & kLayerSlotWeights[28] (3f5560e1 / ab713866) ---
constexpr int kDefaultMtpMaxDepth16G = 4;  // BW_SMALL equivalent for 16 GiB RX 7800 XT
constexpr int kMinMtpDepth = 1;
constexpr int kMaxMtpDepth = 7;
constexpr float kDefaultMtpDcut16G = 0.25f;

constexpr int clamp_mtp_depth(int depth) noexcept {
    if (depth < kMinMtpDepth) return kMinMtpDepth;
    if (depth > kMaxMtpDepth) return kMaxMtpDepth;
    return depth;
}

constexpr std::uint32_t select_prefill_cap(std::uint64_t hot_pool_bytes) noexcept {
    constexpr std::uint64_t kTenGiB = 10ULL * 1024ULL * 1024ULL * 1024ULL;
    return (hot_pool_bytes >= kTenGiB) ? 32768U : 16384U;
}

constexpr std::array<float, 28> kLayerSlotWeights = {
    1.40f, 1.38f, 1.35f, 1.32f, 1.30f, 1.28f,
    1.15f, 1.12f, 1.10f, 1.08f, 1.05f, 1.03f,
    1.00f, 1.00f, 1.00f, 1.00f,
    0.98f, 0.98f, 0.96f, 0.96f, 0.94f, 0.94f,
    0.92f, 0.92f, 0.90f, 0.90f, 0.88f, 0.88f
};

// --- 7. Prefix-cache MTP checkpoint metadata (0-SSD RAM, ~4.1 MiB/checkpoint) ---
struct PrefixCacheMtpMeta {
    bool has_mtp = false;
    std::int32_t mtp_mpos = 0;
    std::int32_t mtp_mpos_lo = 0;
    std::size_t h_prev_bytes = 12ULL * 1024ULL;            // 12 KiB
    std::size_t kc_vc_bytes = 4ULL * 1024ULL * 1024ULL;    // 4.0 MiB
    std::size_t ks_vs_bytes = 64ULL * 1024ULL;             // 64 KiB
    constexpr std::size_t total_bytes() const noexcept {
        return has_mtp ? (h_prev_bytes + kc_vc_bytes + ks_vs_bytes) : 0ULL;
    }
};

// --- 8. MTP_STATS telemetry formatter (2fd1fd7a) ---
struct MtpStats {
    std::uint64_t used = 0;
    std::uint64_t accepted = 0;
    std::uint64_t drafted = 0;
    std::uint64_t cycles = 0;
    std::uint64_t emitted = 0;
};

inline std::string format_mtp_stats_line(const MtpStats& s) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[nemochonk] MTP_STATS used=%llu accepted=%llu drafted=%llu cycles=%llu emitted=%llu",
                  static_cast<unsigned long long>(s.used),
                  static_cast<unsigned long long>(s.accepted),
                  static_cast<unsigned long long>(s.drafted),
                  static_cast<unsigned long long>(s.cycles),
                  static_cast<unsigned long long>(s.emitted));
    return std::string(buf);
}

}  // namespace strata::nemochonk::rdna3_v0238
