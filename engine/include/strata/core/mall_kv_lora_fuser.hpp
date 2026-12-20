// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/mall_kv_lora_fuser.hpp
// MALL-KV-LoRA-Fuser: Infinity-Cache-pinned LoRA adapter slab & fused QKV/FFN Wave32 scheduler.
// Invariants: STRATA_KV_FP8 == 0, default-OFF dynamic env toggle, host-safe C++20.
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <vector>

namespace strata::core {

inline constexpr const char* kMallKvLoraFuserEnvVar = "STRATA_MALL_KV_LORA_FUSER";
inline constexpr const char* kMallKvLoraFp8EnvVar   = "STRATA_KV_FP8";

inline constexpr uint64_t kMallSlabAlignmentBytes     = 128ULL;
inline constexpr uint32_t kMallWave32Width            = sota_common::kRx7800XtWaveSize;
inline constexpr uint64_t kRx7800XtMallBytes          = sota_common::kRx7800XtMallBytes;
inline constexpr uint64_t kRtx3060L2Bytes             = sota_common::kRtx3060L2Bytes;
inline constexpr double   kDefaultBaseTokPerSec       = 161.53;
inline constexpr double   kDefaultLoraUnfusedTokSec   = 129.06;
inline constexpr double   kDefaultMallPinBudgetFrac   = 0.8125;  // 52 MiB / 64 MiB RX 7800 XT MALL cap
inline constexpr double   kMaxRecoverableOverheadFrac = 0.92;

inline bool mall_kv_lora_env_truthy(const char* env_name) noexcept {
    return sota_common::env_flag_enabled(env_name);
}

// Fail-closed: returns true if STRATA_KV_FP8 is set to anything other than an explicit disable.
inline bool mall_kv_lora_fp8_env_requested() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return false;
#else
    const char* raw = std::getenv(kMallKvLoraFp8EnvVar);
    if (raw == nullptr) return false;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    if (*raw == '\0') return false;
    return !sota_common::env_flag_explicitly_disabled(kMallKvLoraFp8EnvVar);
#endif
}

inline bool mall_kv_lora_fuser_enabled() noexcept {
    return !mall_kv_lora_fp8_env_requested() && mall_kv_lora_env_truthy(kMallKvLoraFuserEnvVar);
}

enum class MallLoraDtype : uint8_t {
    kFp16 = 0,
    kBf16 = 1,
    kFp32 = 2,
    kFp8E4M3 = 3,
    kFp8E5M2 = 4
};

inline constexpr bool mall_lora_dtype_is_fp8(MallLoraDtype dt) noexcept {
    return dt == MallLoraDtype::kFp8E4M3 || dt == MallLoraDtype::kFp8E5M2;
}

inline constexpr uint64_t mall_lora_dtype_bytes(MallLoraDtype dt) noexcept {
    switch (dt) {
        case MallLoraDtype::kFp16:
        case MallLoraDtype::kBf16:    return 2ULL;
        case MallLoraDtype::kFp32:    return 4ULL;
        case MallLoraDtype::kFp8E4M3:
        case MallLoraDtype::kFp8E5M2: return 1ULL;
    }
    return 0ULL;
}

enum class MallKvLoraStatus : uint8_t {
    kOk = 0,
    kFp8Rejected = 1,
    kInvalidConfig = 2,
    kNonFiniteInput = 3,
    kOverflow = 4,
    kBufferSizeMismatch = 5
};

enum class MallResidencyMode : uint8_t {
    kFullMallPinned = 0,
    kPerLayerL2Pinned = 1,
    kVramStreamingFallback = 2
};

enum class MallLoraTargetKind : uint8_t {
    kQ = 0, kK = 1, kV = 2, kO = 3, kGate = 4, kUp = 5, kDown = 6
};

enum class MallFusedPassKind : uint8_t {
    kAttentionQkvFused = 0,
    kFfnGateUpFused = 1
};

inline bool mall_checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return sota_common::checked_add_u64(a, b, out);
}

inline bool mall_checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return sota_common::checked_mul_u64(a, b, out);
}

inline bool mall_checked_align_up_u64(uint64_t value, uint64_t alignment, uint64_t& out) noexcept {
    if (alignment == 0ULL || (alignment & (alignment - 1ULL)) != 0ULL) return false;
    const uint64_t mask = alignment - 1ULL;
    if (value > std::numeric_limits<uint64_t>::max() - mask) return false;
    out = (value + mask) & ~mask;
    return true;
}

struct MallGpuProfile {
    const char* name                = "RX 7800 XT (gfx1101)";
    uint64_t    cache_bytes         = kRx7800XtMallBytes;
    uint64_t    alignment_bytes     = kMallSlabAlignmentBytes;
    uint32_t    wave_size           = kMallWave32Width;
    double      vram_bw_gb_s        = 624.0;
    double      cache_bw_gb_s       = 1900.0;
    double      launch_overhead_us  = 6.5;
    double      pin_budget_fraction = kDefaultMallPinBudgetFrac;

    static constexpr MallGpuProfile rx7800xt() noexcept { return MallGpuProfile{}; }

    static constexpr MallGpuProfile rtx3060() noexcept {
        return MallGpuProfile{"RTX 3060 (sm_86)", kRtx3060L2Bytes, kMallSlabAlignmentBytes,
                              kMallWave32Width, 360.0, 900.0, 5.0, kDefaultMallPinBudgetFrac};
    }
};

struct MallKvLoraConfig {
    uint32_t      num_layers              = 32U;
    uint32_t      hidden_dim              = 4096U;
    uint32_t      q_dim                   = 4096U;
    uint32_t      kv_dim                  = 1024U;
    uint32_t      ffn_dim                 = 11008U;
    uint32_t      rank                    = 16U;
    uint32_t      batch_tokens            = 1U;
    MallLoraDtype adapter_dtype           = MallLoraDtype::kFp16;
    MallLoraDtype kv_cache_dtype          = MallLoraDtype::kFp16;

    bool enable_q    = true;
    bool enable_k    = true;
    bool enable_v    = true;
    bool enable_o    = true;
    bool enable_gate = true;
    bool enable_up   = true;
    bool enable_down = true;

    double base_tok_per_sec         = kDefaultBaseTokPerSec;
    double lora_unfused_tok_per_sec = kDefaultLoraUnfusedTokSec;
};

struct MallSlabEntry {
    MallLoraTargetKind target        = MallLoraTargetKind::kQ;
    bool               is_b_matrix   = false;
    uint32_t           rows          = 0U;
    uint32_t           cols          = 0U;
    uint64_t           offset_bytes  = 0ULL;
    uint64_t           raw_bytes     = 0ULL;
    uint64_t           aligned_bytes = 0ULL;
    MallFusedPassKind  pass_kind     = MallFusedPassKind::kAttentionQkvFused;
};

struct MallFusedPassDesc {
    MallFusedPassKind kind              = MallFusedPassKind::kAttentionQkvFused;
    uint32_t          wave_size         = kMallWave32Width;
    uint32_t          fused_projections = 0U;
    uint32_t          wave32_workgroups = 0U;
    uint64_t          slab_offset_bytes = 0ULL;
    uint64_t          slab_span_bytes   = 0ULL;
};

struct MallKvLoraPlan {
    MallKvLoraStatus  status                        = MallKvLoraStatus::kOk;
    MallResidencyMode residency_mode                = MallResidencyMode::kFullMallPinned;

    uint64_t alignment_bytes               = kMallSlabAlignmentBytes;
    uint64_t layer_slab_bytes              = 0ULL;
    uint64_t total_adapter_slab_bytes      = 0ULL;
    uint64_t intermediate_activation_bytes = 0ULL;
    uint64_t layer_working_set_bytes       = 0ULL;
    uint64_t total_working_set_bytes       = 0ULL;
    uint64_t effective_cache_budget_bytes  = 0ULL;
    double   cache_utilization_pct         = 0.0;

    uint32_t unfused_launches_per_layer = 0U;
    uint32_t fused_launches_per_layer   = 0U;
    uint32_t total_unfused_launches     = 0U;
    uint32_t total_fused_launches       = 0U;
    double   launch_reduction_factor    = 1.0;

    double lora_overhead_ms      = 0.0;
    double recovered_overhead_ms = 0.0;
    double overhead_recovery_pct = 0.0;
    double recovered_tok_per_sec = 0.0;

    std::vector<MallSlabEntry>     layer_slab_entries;
    std::vector<MallFusedPassDesc> fused_passes;

    bool ok() const noexcept { return status == MallKvLoraStatus::kOk; }
    bool fits_full_mall() const noexcept {
        return ok() && residency_mode == MallResidencyMode::kFullMallPinned;
    }
};

class MallKvLoraFuser {
public:
    static MallKvLoraPlan plan(const MallKvLoraConfig& cfg,
                               const MallGpuProfile& gpu = MallGpuProfile::rx7800xt()) {
        MallKvLoraPlan out{};
        out.alignment_bytes = gpu.alignment_bytes;

        if (mall_kv_lora_fp8_env_requested() ||
            mall_lora_dtype_is_fp8(cfg.adapter_dtype) ||
            mall_lora_dtype_is_fp8(cfg.kv_cache_dtype)) {
            out.status = MallKvLoraStatus::kFp8Rejected;
            return out;
        }

        if (!std::isfinite(gpu.vram_bw_gb_s) || gpu.vram_bw_gb_s <= 0.0 ||
            !std::isfinite(gpu.cache_bw_gb_s) || gpu.cache_bw_gb_s <= 0.0 ||
            !std::isfinite(gpu.launch_overhead_us) || gpu.launch_overhead_us < 0.0 ||
            !std::isfinite(gpu.pin_budget_fraction) ||
            gpu.pin_budget_fraction <= 0.0 || gpu.pin_budget_fraction > 1.0 ||
            !std::isfinite(cfg.base_tok_per_sec) || cfg.base_tok_per_sec <= 0.0 ||
            !std::isfinite(cfg.lora_unfused_tok_per_sec) || cfg.lora_unfused_tok_per_sec <= 0.0) {
            out.status = MallKvLoraStatus::kNonFiniteInput;
            return out;
        }

        const uint64_t elem_bytes = mall_lora_dtype_bytes(cfg.adapter_dtype);
        if (gpu.cache_bytes == 0ULL || gpu.wave_size == 0U ||
            gpu.alignment_bytes < kMallSlabAlignmentBytes ||
            (gpu.alignment_bytes & (gpu.alignment_bytes - 1ULL)) != 0ULL ||
            elem_bytes == 0ULL || cfg.num_layers == 0U || cfg.hidden_dim == 0U ||
            cfg.q_dim == 0U || cfg.kv_dim == 0U || cfg.ffn_dim == 0U || cfg.batch_tokens == 0U) {
            out.status = MallKvLoraStatus::kInvalidConfig;
            return out;
        }

        if (gpu.pin_budget_fraction >= 1.0) {
            out.effective_cache_budget_bytes = gpu.cache_bytes;
        } else {
            constexpr double kTwoPow64 = 18446744073709551616.0;
            const double scaled =
                std::floor(static_cast<double>(gpu.cache_bytes) * gpu.pin_budget_fraction);
            if (!std::isfinite(scaled) || scaled <= 0.0) {
                out.effective_cache_budget_bytes = 0ULL;
            } else if (scaled >= kTwoPow64) {
                out.effective_cache_budget_bytes = gpu.cache_bytes;
            } else {
                out.effective_cache_budget_bytes =
                    std::min<uint64_t>(static_cast<uint64_t>(scaled), gpu.cache_bytes);
            }
        }
        if (out.effective_cache_budget_bytes == 0ULL) {
            out.status = MallKvLoraStatus::kInvalidConfig;
            return out;
        }

        if (cfg.rank == 0U) {
            out.recovered_tok_per_sec = cfg.base_tok_per_sec;
            return out;
        }

        uint64_t cursor = 0ULL;
        auto append_matrix = [&](MallLoraTargetKind kind, bool is_b, uint32_t rows, uint32_t cols,
                                 MallFusedPassKind pass_kind) -> bool {
            uint64_t elems = 0ULL, raw = 0ULL, aligned = 0ULL;
            if (!mall_checked_mul_u64(rows, cols, elems) ||
                !mall_checked_mul_u64(elems, elem_bytes, raw) ||
                !mall_checked_align_up_u64(raw, gpu.alignment_bytes, aligned)) {
                return false;
            }
            out.layer_slab_entries.push_back(
                MallSlabEntry{kind, is_b, rows, cols, cursor, raw, aligned, pass_kind});
            return mall_checked_add_u64(cursor, aligned, cursor);
        };

        struct ProjSpec { bool en; MallLoraTargetKind kind; uint32_t in_dim; uint32_t out_dim; };
        auto add_group = [&](MallFusedPassKind pass_kind,
                             std::initializer_list<ProjSpec> items,
                             uint32_t& projs_out) -> bool {
            const uint64_t start = cursor;
            uint32_t max_out = 0U;
            projs_out = 0U;
            for (const auto& [en, kind, in_dim, out_dim] : items) {
                if (!en) continue;
                if (!append_matrix(kind, false, cfg.rank, in_dim, pass_kind) ||
                    !append_matrix(kind, true, out_dim, cfg.rank, pass_kind)) {
                    return false;
                }
                ++projs_out;
                max_out = std::max(max_out, out_dim);
            }
            if (projs_out > 0U) {
                out.fused_passes.push_back(MallFusedPassDesc{
                    pass_kind, gpu.wave_size, projs_out, 1U + (max_out - 1U) / gpu.wave_size,
                    start, cursor - start});
            }
            return true;
        };

        uint32_t attn_projs = 0U, ffn_projs = 0U;
        if (!add_group(MallFusedPassKind::kAttentionQkvFused,
                       {{cfg.enable_q, MallLoraTargetKind::kQ, cfg.hidden_dim, cfg.q_dim},
                        {cfg.enable_k, MallLoraTargetKind::kK, cfg.hidden_dim, cfg.kv_dim},
                        {cfg.enable_v, MallLoraTargetKind::kV, cfg.hidden_dim, cfg.kv_dim},
                        {cfg.enable_o, MallLoraTargetKind::kO, cfg.q_dim, cfg.hidden_dim}},
                       attn_projs) ||
            !add_group(MallFusedPassKind::kFfnGateUpFused,
                       {{cfg.enable_gate, MallLoraTargetKind::kGate, cfg.hidden_dim, cfg.ffn_dim},
                        {cfg.enable_up, MallLoraTargetKind::kUp, cfg.hidden_dim, cfg.ffn_dim},
                        {cfg.enable_down, MallLoraTargetKind::kDown, cfg.ffn_dim, cfg.hidden_dim}},
                       ffn_projs)) {
            out.status = MallKvLoraStatus::kOverflow;
            return out;
        }

        out.unfused_launches_per_layer = attn_projs + ffn_projs;
        out.fused_launches_per_layer   = static_cast<uint32_t>(out.fused_passes.size());
        if (out.unfused_launches_per_layer == 0U) {
            out.recovered_tok_per_sec = cfg.base_tok_per_sec;
            return out;
        }

        out.layer_slab_bytes = cursor;
        const uint64_t max_group_projs = static_cast<uint64_t>(std::max(attn_projs, ffn_projs));
        uint64_t inter_elems = 0ULL, inter_raw = 0ULL;
        if (!mall_checked_mul_u64(out.layer_slab_bytes, cfg.num_layers,
                                  out.total_adapter_slab_bytes) ||
            !mall_checked_mul_u64(cfg.batch_tokens, max_group_projs, inter_elems) ||
            !mall_checked_mul_u64(inter_elems, cfg.rank, inter_elems) ||
            !mall_checked_mul_u64(inter_elems, sizeof(float), inter_raw) ||
            !mall_checked_align_up_u64(inter_raw, gpu.alignment_bytes,
                                       out.intermediate_activation_bytes) ||
            !mall_checked_add_u64(out.layer_slab_bytes, out.intermediate_activation_bytes,
                                  out.layer_working_set_bytes) ||
            !mall_checked_add_u64(out.total_adapter_slab_bytes, out.intermediate_activation_bytes,
                                  out.total_working_set_bytes)) {
            out.status = MallKvLoraStatus::kOverflow;
            return out;
        }

        if (out.total_working_set_bytes <= out.effective_cache_budget_bytes) {
            out.residency_mode = MallResidencyMode::kFullMallPinned;
        } else if (out.layer_working_set_bytes <= out.effective_cache_budget_bytes) {
            out.residency_mode = MallResidencyMode::kPerLayerL2Pinned;
        } else {
            out.residency_mode = MallResidencyMode::kVramStreamingFallback;
        }

        out.cache_utilization_pct =
            (static_cast<double>(out.total_working_set_bytes) /
             static_cast<double>(gpu.cache_bytes)) * 100.0;

        uint64_t tot_unfused = 0ULL, tot_fused = 0ULL;
        if (!mall_checked_mul_u64(out.unfused_launches_per_layer, cfg.num_layers, tot_unfused) ||
            !mall_checked_mul_u64(out.fused_launches_per_layer, cfg.num_layers, tot_fused) ||
            tot_unfused > std::numeric_limits<uint32_t>::max() ||
            tot_fused > std::numeric_limits<uint32_t>::max()) {
            out.status = MallKvLoraStatus::kOverflow;
            return out;
        }
        out.total_unfused_launches = static_cast<uint32_t>(tot_unfused);
        out.total_fused_launches   = static_cast<uint32_t>(tot_fused);
        out.launch_reduction_factor =
            static_cast<double>(out.unfused_launches_per_layer) /
            static_cast<double>(out.fused_launches_per_layer);

        const double t_base_ms    = 1000.0 / cfg.base_tok_per_sec;
        const double t_unfused_ms = 1000.0 / cfg.lora_unfused_tok_per_sec;
        if (!std::isfinite(t_base_ms) || !std::isfinite(t_unfused_ms)) {
            out.status = MallKvLoraStatus::kNonFiniteInput;
            return out;
        }
        out.lora_overhead_ms = std::max(0.0, t_unfused_ms - t_base_ms);

        if (out.lora_overhead_ms > 0.0) {
            const uint32_t saved_launches =
                (out.total_unfused_launches > out.total_fused_launches)
                    ? (out.total_unfused_launches - out.total_fused_launches)
                    : 0U;
            const double launch_saved_ms =
                static_cast<double>(saved_launches) * (gpu.launch_overhead_us * 1e-3);
            const double bytes_moved = static_cast<double>(out.total_adapter_slab_bytes);
            const double raw_bw_saved_ms =
                std::max(0.0, bytes_moved / (gpu.vram_bw_gb_s * 1e6) -
                              bytes_moved / (gpu.cache_bw_gb_s * 1e6));
            const double pin_bw_scale =
                (out.residency_mode == MallResidencyMode::kFullMallPinned) ? 1.0
                : (out.residency_mode == MallResidencyMode::kPerLayerL2Pinned ? 0.40 : 0.0);

            out.recovered_overhead_ms =
                std::clamp(launch_saved_ms + raw_bw_saved_ms * pin_bw_scale,
                           0.0, out.lora_overhead_ms * kMaxRecoverableOverheadFrac);
            out.overhead_recovery_pct = (out.recovered_overhead_ms / out.lora_overhead_ms) * 100.0;
            out.recovered_tok_per_sec = 1000.0 / (t_unfused_ms - out.recovered_overhead_ms);
        } else {
            out.recovered_tok_per_sec = cfg.lora_unfused_tok_per_sec;
        }
        return out;
    }
};

namespace mall_lora_detail {
inline bool all_finite_f32(std::span<const float> s) noexcept {
    for (float v : s) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}
}  // namespace mall_lora_detail

inline MallKvLoraStatus pack_qkv_lora_a_f32(std::span<const float> a_q,
                                            std::span<const float> a_k,
                                            std::span<const float> a_v,
                                            size_t rank, size_t hidden_dim,
                                            std::vector<float>& a_qkv_out) {
    if (mall_kv_lora_fp8_env_requested()) return MallKvLoraStatus::kFp8Rejected;
    if (rank == 0U) { a_qkv_out.clear(); return MallKvLoraStatus::kOk; }
    if (hidden_dim == 0U) return MallKvLoraStatus::kInvalidConfig;

    uint64_t expected_u64 = 0ULL, total_u64 = 0ULL;
    const uint64_t max_float_elems = (std::min)(
        static_cast<uint64_t>((std::numeric_limits<std::ptrdiff_t>::max)()),
        static_cast<uint64_t>((std::numeric_limits<size_t>::max)() / sizeof(float)));
    if (!mall_checked_mul_u64(rank, hidden_dim, expected_u64) ||
        !mall_checked_mul_u64(expected_u64, 3ULL, total_u64) ||
        total_u64 > max_float_elems) {
        return MallKvLoraStatus::kOverflow;
    }
    const size_t expected = static_cast<size_t>(expected_u64);
    if (a_q.size() != expected || a_k.size() != expected || a_v.size() != expected) {
        return MallKvLoraStatus::kBufferSizeMismatch;
    }
    if (!mall_lora_detail::all_finite_f32(a_q) ||
        !mall_lora_detail::all_finite_f32(a_k) ||
        !mall_lora_detail::all_finite_f32(a_v)) {
        return MallKvLoraStatus::kNonFiniteInput;
    }

    a_qkv_out.resize(static_cast<size_t>(total_u64));
    std::copy(a_q.begin(), a_q.end(), a_qkv_out.begin());
    std::copy(a_k.begin(), a_k.end(), a_qkv_out.begin() + static_cast<std::ptrdiff_t>(expected));
    std::copy(a_v.begin(), a_v.end(),
              a_qkv_out.begin() + static_cast<std::ptrdiff_t>(2U * expected));
    return MallKvLoraStatus::kOk;
}

inline MallKvLoraStatus apply_fused_qkv_lora_f32(std::span<const float> x,
                                                 std::span<const float> a_qkv_packed,
                                                 std::span<const float> b_q,
                                                 std::span<const float> b_k,
                                                 std::span<const float> b_v,
                                                 std::span<float>       q_out,
                                                 std::span<float>       k_out,
                                                 std::span<float>       v_out,
                                                 size_t num_tokens, size_t hidden_dim,
                                                 size_t q_dim, size_t kv_dim,
                                                 size_t rank, float scale) {
    if (mall_kv_lora_fp8_env_requested()) return MallKvLoraStatus::kFp8Rejected;
    if (!std::isfinite(scale)) return MallKvLoraStatus::kNonFiniteInput;
    if (rank == 0U || num_tokens == 0U) return MallKvLoraStatus::kOk;
    if (hidden_dim == 0U || q_dim == 0U || kv_dim == 0U) return MallKvLoraStatus::kInvalidConfig;

    uint64_t x_sz = 0ULL, a_one_sz = 0ULL, a_tot_sz = 0ULL, bq_sz = 0ULL, bkv_sz = 0ULL;
    uint64_t q_sz = 0ULL, kv_sz = 0ULL, inter_sz = 0ULL;
    if (!mall_checked_mul_u64(num_tokens, hidden_dim, x_sz) ||
        !mall_checked_mul_u64(rank, hidden_dim, a_one_sz) ||
        !mall_checked_mul_u64(a_one_sz, 3ULL, a_tot_sz) ||
        !mall_checked_mul_u64(q_dim, rank, bq_sz) ||
        !mall_checked_mul_u64(kv_dim, rank, bkv_sz) ||
        !mall_checked_mul_u64(num_tokens, q_dim, q_sz) ||
        !mall_checked_mul_u64(num_tokens, kv_dim, kv_sz) ||
        !mall_checked_mul_u64(rank, 3ULL, inter_sz) ||
        inter_sz > static_cast<uint64_t>((std::numeric_limits<size_t>::max)() / sizeof(double))) {
        return MallKvLoraStatus::kOverflow;
    }
    if (x.size() != x_sz || a_qkv_packed.size() != a_tot_sz ||
        b_q.size() != bq_sz || b_k.size() != bkv_sz || b_v.size() != bkv_sz ||
        q_out.size() != q_sz || k_out.size() != kv_sz || v_out.size() != kv_sz) {
        return MallKvLoraStatus::kBufferSizeMismatch;
    }
    if (!mall_lora_detail::all_finite_f32(x) || !mall_lora_detail::all_finite_f32(a_qkv_packed) ||
        !mall_lora_detail::all_finite_f32(b_q) || !mall_lora_detail::all_finite_f32(b_k) ||
        !mall_lora_detail::all_finite_f32(b_v) || !mall_lora_detail::all_finite_f32(q_out) ||
        !mall_lora_detail::all_finite_f32(k_out) || !mall_lora_detail::all_finite_f32(v_out)) {
        return MallKvLoraStatus::kNonFiniteInput;
    }

    std::vector<double> h_qkv(static_cast<size_t>(inter_sz), 0.0);
    std::vector<float> q_tmp(q_out.begin(), q_out.end());
    std::vector<float> k_tmp(k_out.begin(), k_out.end());
    std::vector<float> v_tmp(v_out.begin(), v_out.end());
    const size_t r2 = 2U * rank;
    const double scale_d = static_cast<double>(scale);

    for (size_t t = 0U; t < num_tokens; ++t) {
        const float* x_row = x.data() + t * hidden_dim;
        for (size_t r = 0U; r < rank; ++r) {
            const float* aq_row = a_qkv_packed.data() + r * hidden_dim;
            const float* ak_row = a_qkv_packed.data() + (rank + r) * hidden_dim;
            const float* av_row = a_qkv_packed.data() + (r2 + r) * hidden_dim;
            double acc_q = 0.0, acc_k = 0.0, acc_v = 0.0;
            for (size_t h = 0U; h < hidden_dim; ++h) {
                const double xv = static_cast<double>(x_row[h]);
                acc_q += static_cast<double>(aq_row[h]) * xv;
                acc_k += static_cast<double>(ak_row[h]) * xv;
                acc_v += static_cast<double>(av_row[h]) * xv;
            }
            if (!std::isfinite(acc_q) || !std::isfinite(acc_k) || !std::isfinite(acc_v)) {
                return MallKvLoraStatus::kNonFiniteInput;
            }
            h_qkv[r] = acc_q;
            h_qkv[rank + r] = acc_k;
            h_qkv[r2 + r] = acc_v;
        }

        float* q_row = q_tmp.data() + t * q_dim;
        for (size_t o = 0U; o < q_dim; ++o) {
            const float* bq_row = b_q.data() + o * rank;
            double acc = 0.0;
            for (size_t r = 0U; r < rank; ++r) acc += static_cast<double>(bq_row[r]) * h_qkv[r];
            const double updated = static_cast<double>(q_row[o]) + scale_d * acc;
            const float updated_f = static_cast<float>(updated);
            if (!std::isfinite(updated) || !std::isfinite(updated_f)) {
                return MallKvLoraStatus::kNonFiniteInput;
            }
            q_row[o] = updated_f;
        }

        float* k_row = k_tmp.data() + t * kv_dim;
        float* v_row = v_tmp.data() + t * kv_dim;
        for (size_t o = 0U; o < kv_dim; ++o) {
            const float* bk_row = b_k.data() + o * rank;
            const float* bv_row = b_v.data() + o * rank;
            double acc_k = 0.0, acc_v = 0.0;
            for (size_t r = 0U; r < rank; ++r) {
                acc_k += static_cast<double>(bk_row[r]) * h_qkv[rank + r];
                acc_v += static_cast<double>(bv_row[r]) * h_qkv[r2 + r];
            }
            const double uk = static_cast<double>(k_row[o]) + scale_d * acc_k;
            const double uv = static_cast<double>(v_row[o]) + scale_d * acc_v;
            const float ukf = static_cast<float>(uk), uvf = static_cast<float>(uv);
            if (!std::isfinite(uk) || !std::isfinite(uv) ||
                !std::isfinite(ukf) || !std::isfinite(uvf)) {
                return MallKvLoraStatus::kNonFiniteInput;
            }
            k_row[o] = ukf;
            v_row[o] = uvf;
        }
    }

    std::copy(q_tmp.begin(), q_tmp.end(), q_out.begin());
    std::copy(k_tmp.begin(), k_tmp.end(), k_out.begin());
    std::copy(v_tmp.begin(), v_tmp.end(), v_out.begin());
    return MallKvLoraStatus::kOk;
}

}  // namespace strata::core
