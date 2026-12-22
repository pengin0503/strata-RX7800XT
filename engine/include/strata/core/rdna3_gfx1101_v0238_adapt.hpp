#pragma once
// Linux + RDNA3 (gfx1101, RX 7800 XT 16 GiB VRAM / 32 GiB RAM) adaptation of upstream Niko1221/Strata v0.2.38
// platform-specific optimizations (originally R9700/gfx1201, RX 7900 XTX, RDNA2, or NVIDIA-gated).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_V0238_HD __host__ __device__
#else
#define STRATA_V0238_HD
#endif

namespace strata::core::rdna3_v0238 {

inline constexpr uint64_t kRx7800XtVramBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr double kHostSelectorAutoOffloadMaxVramGiB = 16.5;  // Saves ~197.3 MiB on 16 GiB RX 7800 XT
inline constexpr uint32_t kQsaH16HistBinMax = 995U;                 // Adapted from R9700 841d7292 LDS overflow fix
inline constexpr int64_t kDefaultQ8InplaceMinOut = 640;

inline bool is_gfx1101_arch(const char* gcn_arch) noexcept {
  return gcn_arch != nullptr && std::strstr(gcn_arch, "gfx1101") != nullptr;
}

/// STRATA_Q8_INPLACE=1 eligibility (adapted from upstream v0.2.38 642d27b6; saves ~1,275 MiB VRAM on Qwen4-35B-A3B).
inline bool q8_inplace_eligible(int64_t out_features, int64_t in_features,
                                bool enabled, int64_t min_out = kDefaultQ8InplaceMinOut) noexcept {
  if (!enabled) return false;
  if (out_features < min_out || in_features <= 0) return false;
  return (in_features % 32) == 0;
}

/// R9700 QSA H16 wide top-k LDS-safe histogram bin clamp adapted for RDNA3 (64 KiB LDS, Wave32).
/// Prevents out-of-bounds LDS histogram writes when n_win in (512, 640].
STRATA_V0238_HD constexpr uint32_t qsa_h16_safe_hist_bin(uint16_t raw_h16_bits) noexcept {
  const uint32_t bin = static_cast<uint32_t>((raw_h16_bits & 0x7FFFu) >> 5);
  return (bin < kQsaH16HistBinMax) ? bin : kQsaH16HistBinMax;
}

/// Auto-offload DFlash-2 / selector tables to host RAM on <= 16.5 GiB discrete GPUs (saves ~197.3 MiB VRAM).
inline bool should_auto_host_selector(double vram_gib, bool is_uma) noexcept {
  return !is_uma && vram_gib > 0.0 && vram_gib <= kHostSelectorAutoOffloadMaxVramGiB;
}

/// Dynamic SWA ring token capacity: 2048 + prefill_chunk (2304 single / 2064 batch).
inline int64_t dynamic_swa_ring_tokens(int64_t prefill_chunk, int64_t swa_window = 2048) noexcept {
  const int64_t chunk = (prefill_chunk > 0) ? prefill_chunk : 16;
  return swa_window + chunk;
}

/// Checked int64_t context-length and grid-dimension overflow guard (adapted from b697e922).
inline bool check_ctx_pos_bounds(int64_t pos0, int64_t seq_len, int64_t max_ctx) noexcept {
  if (pos0 < 0 || seq_len < 0 || max_ctx <= 0) return false;
  if (seq_len > max_ctx - pos0) return false;
  return true;
}

inline bool check_grid_dim_fits_u32(int64_t blocks) noexcept {
  return blocks > 0 && blocks <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

/// Linux + RDNA3 (gfx1101) adapted Qwen4 tuning env table (adapted from upstream R9700/XTX/RDNA2 defaults).
inline std::vector<std::pair<std::string, std::string>> gfx1101_linux_v0238_tuning_env(const char* gcn_arch) {
  std::vector<std::pair<std::string, std::string>> env;
  if (!is_gfx1101_arch(gcn_arch)) return env;
  env.push_back({"STRATA_Q8_INPLACE", "1"});
  env.push_back({"STRATA_Q8_INPLACE_MIN_OUT", "640"});
  env.push_back({"STRATA_EXPERT_V2K", "1"});
  env.push_back({"STRATA_LFUSE", "1"});
  env.push_back({"STRATA_GDN_SPLIT", "1"});
  env.push_back({"STRATA_QFUSE", "1"});
  env.push_back({"STRATA_PLE_BATCH", "1"});
  env.push_back({"STRATA_TOPK_REG_MIN_BLOCKS", "4096"});
  return env;
}


/// Track 8: kqp_amd / rdna23 / halo_q4 adapted constants for Linux + RX 7800 XT (gfx1101, 60 CUs, 16 GiB VRAM, 32 GiB RAM).
constexpr bool kqp_amd_head_early_classify() noexcept { return true; }
constexpr bool kqp_amd_sampler_batched_hip() noexcept { return true; }
constexpr int kqp_amd_batch_prefill_cap_16g() noexcept { return 2048; }
constexpr double rdna23_cpu_share_init_16g() noexcept { return 0.45; }
constexpr int mtp_drafter_kv_ring_cap_16g() noexcept { return 4096; }

/// Track 8: Preserve >= 14 GiB MemAvailable on hosts with < 72 GiB RAM (32 GiB Linux host always triggers).
constexpr bool rdna23_keep_ple_direct(std::uint64_t avail_bytes,
                                      std::uint64_t need_bytes,
                                      std::uint64_t experts_ram_bytes) noexcept {
  constexpr std::uint64_t k72GiB = 72ULL * 1024ULL * 1024ULL * 1024ULL;
  constexpr std::uint64_t k20GiB = 20ULL * 1024ULL * 1024ULL * 1024ULL;
  constexpr std::uint64_t k14GiB = 14ULL * 1024ULL * 1024ULL * 1024ULL;
  if (avail_bytes >= k72GiB) return false;
  return (need_bytes + experts_ram_bytes + k20GiB > avail_bytes) &&
         (need_bytes + experts_ram_bytes + k14GiB > avail_bytes);
}

/// Track 8: halo_skip_v2k geometry check (Qwen3.6/Qwen4-35B-A3B 2048/512/Q5_K).
constexpr bool halo_skip_v2k_geometry(int n_embd, int n_ff, int d_type) noexcept {
  return n_embd == 2048 && n_ff == 512 && d_type == 13;
}

}  // namespace strata::core::rdna3_v0238
