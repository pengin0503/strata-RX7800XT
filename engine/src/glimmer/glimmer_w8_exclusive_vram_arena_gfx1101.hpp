#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 6 (Wave 8 / Session 11 Part 22)
// Path-Exclusive Prompt Buffer Arena Reservation + Startup VRAM Budget Guard
// for AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs, ROCm 10.2)
//
// Ported from kazuho/citri-museglimmer15-rx7900xtx commits:
//   - 497ea478 (exclusive prompt arena reservation)
//   - 994dac73 (eliminate unused unfused/stats/verify-peak buffers)
//   - 8c059d24 (startup VRAM budget fail-fast guard against silent GTT spill)
//
// Environment switch (default-ON):
//   STRATA_GLIMMER_W8_EXCLUSIVE_ARENA=1 (default) -> path-exclusive reservation
//   STRATA_GLIMMER_W8_EXCLUSIVE_ARENA=0           -> legacy all-paths reservation
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::w8_arena {

inline constexpr uint64_t kMallAlignBytes = 256ULL;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// RX 7800 XT 16 GiB VRAM TTM safe budget (85% avoids silent RADV/ROCm GTT spill)
inline constexpr uint64_t kRx7800XtTotalVramMiB = 16384ULL;
inline constexpr double kRx7800XtTtmSafeFraction = 0.85;
inline constexpr uint64_t kRx7800XtTtmSafeCapMiB =
    static_cast<uint64_t>(kRx7800XtTotalVramMiB * kRx7800XtTtmSafeFraction);  // 13926 MiB
static_assert(kRx7800XtTtmSafeCapMiB == 13926ULL,
              "RX 7800 XT TTM safe cap must be 13926 MiB (16384 * 0.85)");

inline constexpr const char* kEnvExclusiveArena = "STRATA_GLIMMER_W8_EXCLUSIVE_ARENA";

// Default-ON kill-switch: returns true unless STRATA_GLIMMER_W8_EXCLUSIVE_ARENA == "0".
[[nodiscard]] inline bool env_exclusive_arena_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* val = std::getenv(kEnvExclusiveArena);
    if (val == nullptr || val[0] == '\0') {
      return true;
    }
    return !(val[0] == '0' && val[1] == '\0');
  }();
  return enabled;
}

[[nodiscard]] constexpr uint64_t align_up_mall(uint64_t bytes) noexcept {
  if (bytes == 0ULL) return 0ULL;
  const uint64_t rem = bytes % kMallAlignBytes;
  if (rem == 0ULL) return bytes;
  const uint64_t add = kMallAlignBytes - rem;
  if (bytes > std::numeric_limits<uint64_t>::max() - add) {
    return (std::numeric_limits<uint64_t>::max() / kMallAlignBytes) * kMallAlignBytes;
  }
  return bytes + add;
}

[[nodiscard]] constexpr bool is_mall_aligned(uint64_t value) noexcept {
  return (value % kMallAlignBytes) == 0ULL;
}

[[nodiscard]] constexpr uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
  const uint64_t mx = std::numeric_limits<uint64_t>::max();
  return (a > mx - b) ? mx : (a + b);
}

[[nodiscard]] constexpr uint64_t bytes_to_mib_ceil(uint64_t bytes) noexcept {
  if (bytes == 0ULL) return 0ULL;
  return (bytes / kMiB) + (((bytes % kMiB) != 0ULL) ? 1ULL : 0ULL);
}

// ============================================================================
// (a) Path-Exclusive Prompt Buffer Arena Reservation
// ============================================================================

enum class GateUpPathMode : uint8_t {
  kFusedSwiGlu = 0,   // Fused gate+up SwiGLU kernel (no unfused split/stats/verify peaks)
  kUnfusedSplit = 1,  // Unfused gate, up, silu, product + activation stats
  kVerifyOnly = 2,    // Speculative verify path (full-batch logits/probs/logprobs/topk)
};

[[nodiscard]] constexpr std::string_view to_string(GateUpPathMode mode) noexcept {
  switch (mode) {
    case GateUpPathMode::kFusedSwiGlu:  return "kFusedSwiGlu";
    case GateUpPathMode::kUnfusedSplit: return "kUnfusedSplit";
    case GateUpPathMode::kVerifyOnly:   return "kVerifyOnly";
  }
  return "unknown";
}

enum class ArenaBufferKind : uint8_t {
  kCoreHiddenAct = 0,
  kCoreQkv = 1,
  kCoreAttnOut = 2,
  kCoreResidual = 3,
  kFusedGateUpAct = 4,
  kUnfusedGate = 5,
  kUnfusedUp = 6,
  kUnfusedProd = 7,
  kUnfusedSiluTmp = 8,
  kSwiGluStats = 9,
  kVerifyLogitsPeak = 10,
  kVerifyProbsPeak = 11,
  kVerifyLogProbsPeak = 12,
  kVerifyTopKScratch = 13,
  kCount = 14,
};

struct ArenaBufferSlot {
  ArenaBufferKind kind = ArenaBufferKind::kCoreHiddenAct;
  std::string_view name = "";
  uint64_t offset_bytes = 0ULL;
  uint64_t size_bytes = 0ULL;
  bool active = false;
};

struct GlimmerPromptShape {
  uint32_t batch = 512U;
  uint32_t hidden_size = 6656U;
  uint32_t intermediate_size = 19968U;
  uint32_t q_dim = 4096U;
  uint32_t kv_dim = 256U;
  uint32_t vocab_size = 202048U;
  uint32_t verify_topk = 4096U;
};

struct ExclusivePromptArenaPlan {
  GateUpPathMode mode = GateUpPathMode::kFusedSwiGlu;
  bool exclusive_enabled = true;
  uint64_t total_reserved_bytes = 0ULL;
  uint64_t legacy_all_paths_bytes = 0ULL;
  uint64_t saved_bytes = 0ULL;
  uint32_t active_buffer_count = 0U;
  std::array<ArenaBufferSlot, static_cast<std::size_t>(ArenaBufferKind::kCount)> slots{};

  [[nodiscard]] constexpr bool has_buffer(ArenaBufferKind kind) const noexcept {
    const auto idx = static_cast<std::size_t>(kind);
    return idx < slots.size() && slots[idx].active;
  }

  [[nodiscard]] constexpr bool is_all_aligned_256() const noexcept {
    if (!is_mall_aligned(total_reserved_bytes) ||
        !is_mall_aligned(legacy_all_paths_bytes)) {
      return false;
    }
    for (const auto& s : slots) {
      if (s.active) {
        if (!is_mall_aligned(s.offset_bytes) || !is_mall_aligned(s.size_bytes) ||
            s.size_bytes == 0ULL) {
          return false;
        }
      }
    }
    return true;
  }

  [[nodiscard]] constexpr bool is_pairwise_disjoint() const noexcept {
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i].active) continue;
      const uint64_t a0 = slots[i].offset_bytes;
      const uint64_t a1 = sat_add_u64(a0, slots[i].size_bytes);
      if (a1 > total_reserved_bytes) return false;
      for (std::size_t j = i + 1; j < slots.size(); ++j) {
        if (!slots[j].active) continue;
        const uint64_t b0 = slots[j].offset_bytes;
        const uint64_t b1 = sat_add_u64(b0, slots[j].size_bytes);
        if (a0 < b1 && b0 < a1) {
          return false;
        }
      }
    }
    return true;
  }

  [[nodiscard]] double saved_gib() const noexcept {
    return static_cast<double>(saved_bytes) / static_cast<double>(kGiB);
  }

  [[nodiscard]] double reserved_mib() const noexcept {
    return static_cast<double>(total_reserved_bytes) / static_cast<double>(kMiB);
  }

  [[nodiscard]] double legacy_mib() const noexcept {
    return static_cast<double>(legacy_all_paths_bytes) / static_cast<double>(kMiB);
  }
};

class ExclusivePromptArenaPlanner {
 public:
  [[nodiscard]] static constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    const uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a > kMax / b) ? kMax : (a * b);
  }

  [[nodiscard]] static constexpr uint64_t raw_buffer_bytes(
      ArenaBufferKind kind,
      const GlimmerPromptShape& s) noexcept {
    const uint64_t b = s.batch;
    switch (kind) {
      case ArenaBufferKind::kCoreHiddenAct:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.hidden_size}), 4ULL);
      case ArenaBufferKind::kCoreQkv:
        return sat_mul_u64(
            sat_mul_u64(b, sat_add_u64(uint64_t{s.q_dim}, sat_mul_u64(2ULL, uint64_t{s.kv_dim}))),
            4ULL);
      case ArenaBufferKind::kCoreAttnOut:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.q_dim}), 4ULL);
      case ArenaBufferKind::kCoreResidual:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.hidden_size}), 4ULL);
      case ArenaBufferKind::kFusedGateUpAct:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.intermediate_size}), 4ULL);
      case ArenaBufferKind::kUnfusedGate:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.intermediate_size}), 4ULL);
      case ArenaBufferKind::kUnfusedUp:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.intermediate_size}), 4ULL);
      case ArenaBufferKind::kUnfusedProd:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.intermediate_size}), 4ULL);
      case ArenaBufferKind::kUnfusedSiluTmp:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.intermediate_size}), 4ULL);
      case ArenaBufferKind::kSwiGluStats:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.intermediate_size}), 8ULL);  // pre/post FP32 activation stats
      case ArenaBufferKind::kVerifyLogitsPeak:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.vocab_size}), 4ULL);
      case ArenaBufferKind::kVerifyProbsPeak:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.vocab_size}), 4ULL);
      case ArenaBufferKind::kVerifyLogProbsPeak:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.vocab_size}), 2ULL);  // FP16 logprobs staging
      case ArenaBufferKind::kVerifyTopKScratch:
        return sat_mul_u64(sat_mul_u64(b, uint64_t{s.verify_topk}), 4ULL);
      case ArenaBufferKind::kCount:
        return 0ULL;
    }
    return 0ULL;
  }

  [[nodiscard]] static constexpr std::string_view buffer_name(ArenaBufferKind kind) noexcept {
    switch (kind) {
      case ArenaBufferKind::kCoreHiddenAct:      return "core_hidden_act";
      case ArenaBufferKind::kCoreQkv:            return "core_qkv";
      case ArenaBufferKind::kCoreAttnOut:        return "core_attn_out";
      case ArenaBufferKind::kCoreResidual:       return "core_residual";
      case ArenaBufferKind::kFusedGateUpAct:     return "fused_gate_up_act";
      case ArenaBufferKind::kUnfusedGate:        return "unfused_gate";
      case ArenaBufferKind::kUnfusedUp:          return "unfused_up";
      case ArenaBufferKind::kUnfusedProd:        return "unfused_prod";
      case ArenaBufferKind::kUnfusedSiluTmp:     return "unfused_silu_tmp";
      case ArenaBufferKind::kSwiGluStats:        return "swiglu_stats";
      case ArenaBufferKind::kVerifyLogitsPeak:   return "verify_logits_peak";
      case ArenaBufferKind::kVerifyProbsPeak:    return "verify_probs_peak";
      case ArenaBufferKind::kVerifyLogProbsPeak: return "verify_logprobs_peak";
      case ArenaBufferKind::kVerifyTopKScratch:  return "verify_topk_scratch";
      case ArenaBufferKind::kCount:              return "invalid";
    }
    return "invalid";
  }

  [[nodiscard]] static constexpr bool buffer_active_for_path(
      ArenaBufferKind kind,
      GateUpPathMode mode,
      bool exclusive_enabled) noexcept {
    if (!exclusive_enabled) {
      // Legacy behavior: reserve ALL path buffers simultaneously.
      return kind != ArenaBufferKind::kCount;
    }
    switch (kind) {
      case ArenaBufferKind::kCoreHiddenAct:
      case ArenaBufferKind::kCoreQkv:
      case ArenaBufferKind::kCoreAttnOut:
      case ArenaBufferKind::kCoreResidual:
        return true;
      case ArenaBufferKind::kFusedGateUpAct:
        return mode == GateUpPathMode::kFusedSwiGlu;
      case ArenaBufferKind::kUnfusedGate:
      case ArenaBufferKind::kUnfusedUp:
      case ArenaBufferKind::kUnfusedProd:
      case ArenaBufferKind::kUnfusedSiluTmp:
      case ArenaBufferKind::kSwiGluStats:
        return mode == GateUpPathMode::kUnfusedSplit;
      case ArenaBufferKind::kVerifyLogitsPeak:
      case ArenaBufferKind::kVerifyProbsPeak:
      case ArenaBufferKind::kVerifyLogProbsPeak:
      case ArenaBufferKind::kVerifyTopKScratch:
        return mode == GateUpPathMode::kVerifyOnly;
      case ArenaBufferKind::kCount:
        return false;
    }
    return false;
  }

  [[nodiscard]] static constexpr uint64_t compute_legacy_bytes(
      const GlimmerPromptShape& shape) noexcept {
    uint64_t total = 0ULL;
    for (std::size_t i = 0; i < static_cast<std::size_t>(ArenaBufferKind::kCount); ++i) {
      const auto kind = static_cast<ArenaBufferKind>(i);
      total = sat_add_u64(total, align_up_mall(raw_buffer_bytes(kind, shape)));
    }
    return align_up_mall(total);
  }

  // Explicit overload allowing deterministic tests of kill-switch state.
  [[nodiscard]] static constexpr ExclusivePromptArenaPlan plan(
      GateUpPathMode mode,
      const GlimmerPromptShape& shape,
      bool exclusive_enabled) noexcept {
    ExclusivePromptArenaPlan out{};
    out.mode = mode;
    out.exclusive_enabled = exclusive_enabled;
    out.legacy_all_paths_bytes = compute_legacy_bytes(shape);

    uint64_t cursor = 0ULL;
    for (std::size_t i = 0; i < static_cast<std::size_t>(ArenaBufferKind::kCount); ++i) {
      const auto kind = static_cast<ArenaBufferKind>(i);
      auto& slot = out.slots[i];
      slot.kind = kind;
      slot.name = buffer_name(kind);
      slot.active = buffer_active_for_path(kind, mode, exclusive_enabled);
      if (slot.active) {
        const uint64_t sz = align_up_mall(raw_buffer_bytes(kind, shape));
        if (sz == 0ULL) {
          slot.active = false;
          slot.offset_bytes = 0ULL;
          slot.size_bytes = 0ULL;
          continue;
        }
        cursor = align_up_mall(cursor);
        slot.offset_bytes = cursor;
        slot.size_bytes = sz;
        cursor = sat_add_u64(cursor, sz);
        ++out.active_buffer_count;
      } else {
        slot.offset_bytes = 0ULL;
        slot.size_bytes = 0ULL;
      }
    }

    out.total_reserved_bytes = align_up_mall(cursor);
    out.saved_bytes = (out.legacy_all_paths_bytes > out.total_reserved_bytes)
                          ? (out.legacy_all_paths_bytes - out.total_reserved_bytes)
                          : 0ULL;
    return out;
  }

  // Runtime convenience overload honoring STRATA_GLIMMER_W8_EXCLUSIVE_ARENA.
  [[nodiscard]] static ExclusivePromptArenaPlan plan(
      GateUpPathMode mode,
      const GlimmerPromptShape& shape = GlimmerPromptShape{}) noexcept {
    return plan(mode, shape, env_exclusive_arena_enabled());
  }
};

// ============================================================================
// (b) Startup VRAM Budget Fail-Fast Guard
// Prevents silent RADV/ROCm GTT/system-memory fallback on 16 GB RX 7800 XT.
// ============================================================================

struct StartupVramComponentsMiB {
  uint64_t weights_mib = 0ULL;
  uint64_t kv_cache_mib = 0ULL;
  uint64_t drafter_mib = 0ULL;
  uint64_t prompt_arena_mib = 0ULL;
  uint64_t vision_cpu_0gib_mib = 0ULL;  // Vision encoder runs on CPU (0 MiB VRAM target)

  [[nodiscard]] constexpr uint64_t total_mib() const noexcept {
    return sat_add_u64(
        sat_add_u64(weights_mib, kv_cache_mib),
        sat_add_u64(sat_add_u64(drafter_mib, prompt_arena_mib), vision_cpu_0gib_mib));
  }
};

struct StartupVramBudgetDiagnostic {
  bool fit_ok = false;
  uint64_t budget_cap_mib = kRx7800XtTtmSafeCapMiB;
  uint64_t total_required_mib = 0ULL;
  uint64_t headroom_mib = 0ULL;
  uint64_t overflow_mib = 0ULL;
  bool used_queried_free_vram = false;
  std::string message;
  std::string suggestion;
};

class StartupVramBudgetGuard {
 public:
  // If queried_free_vram_mib > 0, budget cap is min(TTM safe cap, queried_free_vram_mib).
  // Otherwise defaults to kRx7800XtTtmSafeCapMiB (13926 MiB = 16384 * 0.85).
  [[nodiscard]] static StartupVramBudgetDiagnostic check(
      const StartupVramComponentsMiB& req,
      uint64_t queried_free_vram_mib = 0ULL,
      uint64_t ttm_safe_cap_mib = kRx7800XtTtmSafeCapMiB) noexcept {
    StartupVramBudgetDiagnostic diag{};
    diag.total_required_mib = req.total_mib();

    if (queried_free_vram_mib > 0ULL) {
      diag.budget_cap_mib = std::min(ttm_safe_cap_mib, queried_free_vram_mib);
      diag.used_queried_free_vram = true;
    } else {
      diag.budget_cap_mib = ttm_safe_cap_mib;
      diag.used_queried_free_vram = false;
    }

    if (diag.total_required_mib <= diag.budget_cap_mib) {
      diag.fit_ok = true;
      diag.headroom_mib = diag.budget_cap_mib - diag.total_required_mib;
      diag.overflow_mib = 0ULL;
      diag.message =
          "PASS: startup VRAM " + std::to_string(diag.total_required_mib) +
          " MiB fits within RX 7800 XT budget " + std::to_string(diag.budget_cap_mib) +
          " MiB (headroom " + std::to_string(diag.headroom_mib) + " MiB)";
      diag.suggestion = "none";
      return diag;
    }

    diag.fit_ok = false;
    diag.headroom_mib = 0ULL;
    diag.overflow_mib = diag.total_required_mib - diag.budget_cap_mib;
    diag.message =
        "FAIL-FAST: startup VRAM " + std::to_string(diag.total_required_mib) +
        " MiB exceeds RX 7800 XT safe cap " + std::to_string(diag.budget_cap_mib) +
        " MiB by " + std::to_string(diag.overflow_mib) +
        " MiB (aborting before serve to prevent silent RADV/ROCm GTT spill)";

    if (req.drafter_mib > 0ULL && req.drafter_mib >= diag.overflow_mib) {
      diag.suggestion =
          "disable drafter (saves " + std::to_string(req.drafter_mib) +
          " MiB) or reduce context length to shrink KV cache";
    } else if (req.vision_cpu_0gib_mib > 0ULL) {
      diag.suggestion =
          "move vision encoder to CPU (vision_cpu_0gib=0 MiB), reduce context length, "
          "or disable drafter";
    } else if (req.drafter_mib > 0ULL) {
      diag.suggestion =
          "reduce context length (KV cache " + std::to_string(req.kv_cache_mib) +
          " MiB) and disable drafter (saves " + std::to_string(req.drafter_mib) + " MiB)";
    } else {
      diag.suggestion =
          "reduce context length (KV cache " + std::to_string(req.kv_cache_mib) +
          " MiB) or use lower-bit weight quantization";
    }
    return diag;
  }

  // Convenience helper that derives prompt_arena_mib directly from an ExclusivePromptArenaPlan.
  [[nodiscard]] static StartupVramBudgetDiagnostic check_with_arena(
      uint64_t weights_mib,
      uint64_t kv_cache_mib,
      uint64_t drafter_mib,
      const ExclusivePromptArenaPlan& arena_plan,
      uint64_t vision_cpu_0gib_mib = 0ULL,
      uint64_t queried_free_vram_mib = 0ULL,
      uint64_t ttm_safe_cap_mib = kRx7800XtTtmSafeCapMiB) noexcept {
    StartupVramComponentsMiB req{};
    req.weights_mib = weights_mib;
    req.kv_cache_mib = kv_cache_mib;
    req.drafter_mib = drafter_mib;
    req.prompt_arena_mib = bytes_to_mib_ceil(arena_plan.total_reserved_bytes);
    req.vision_cpu_0gib_mib = vision_cpu_0gib_mib;
    return check(req, queried_free_vram_mib, ttm_safe_cap_mib);
  }
};

}  // namespace strata::glimmer::w8_arena
