// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// FlashDecoding / FlashAttention-3 / FlashInfer dynamic Split-KV planner & LSE combiner.
// Dual-vendor host-safe C++20; STRATA_KV_FP8 == 0; dynamic toggle STRATA_FLASH_SPLITKV_PLANNER (default OFF).
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr bool kFlashSplitKvFp8Supported = false;

inline bool flash_splitkv_planner_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_FLASH_SPLITKV_PLANNER");
}

enum class GpuVendor : uint8_t {
    Generic       = 0,
    AmdRdna3      = 1,
    NvidiaAmpere  = 2,
    AmdGeneric    = 3,
    NvidiaGeneric = 4,
};

enum class KvFormat : uint8_t {
    Fp16 = 0,
    Int8 = 1,
    K8V4 = 2,
    Q4_0 = 3,
    Fp8  = 4,
};

enum class SplitKvRejectReason : uint8_t {
    None                  = 0,
    Fp8Forbidden          = 1,
    InvalidArch           = 2,
    InvalidQuery          = 3,
    ScratchBudgetExceeded = 4,
    SmemBudgetExceeded    = 5,
};

struct GpuArchProfile {
    GpuVendor vendor                 = GpuVendor::Generic;
    const char* arch_name            = "generic";
    uint32_t cu_or_sm_count          = 32;
    uint32_t wave_size               = 32;
    uint64_t l2_or_mall_bytes        = 4ULL * 1024ULL * 1024ULL;
    uint32_t lds_or_smem_bytes       = 48U * 1024U;
    uint32_t max_optin_smem_bytes    = 48U * 1024U;
    double peak_bw_gbs               = 300.0;
    uint32_t target_waves_per_cu     = 2;
    uint32_t max_blocks_per_cu       = 4;
    uint32_t preferred_block_threads = 128;

    static constexpr GpuArchProfile rx7800xt_gfx1101() noexcept {
        return GpuArchProfile{
            GpuVendor::AmdRdna3, "gfx1101",
            sota_common::kRx7800XtComputeUnits, sota_common::kRx7800XtWaveSize,
            sota_common::kRx7800XtMallBytes, sota_common::kRx7800XtLdsBytes,
            sota_common::kRx7800XtLdsBytes, 624.0, 2U, 4U, 128U,
        };
    }

    static constexpr GpuArchProfile rtx3060_sm86() noexcept {
        return GpuArchProfile{
            GpuVendor::NvidiaAmpere, "sm_86",
            sota_common::kRtx3060SmCount, sota_common::kRtx3060WarpSize,
            sota_common::kRtx3060L2Bytes, sota_common::kRtx3060SmemBytes,
            99U * 1024U, 360.0, 2U, 4U, 128U,
        };
    }

    static constexpr GpuArchProfile from_device_props(
        uint32_t cu_or_sm_count, uint32_t wave_size, uint64_t l2_or_mall_bytes,
        uint32_t lds_or_smem_bytes, double peak_bw_gbs,
        const char* arch_name = "generic", GpuVendor vendor = GpuVendor::Generic) noexcept {
        const uint32_t safe_wave = (wave_size == 32U || wave_size == 64U) ? wave_size : 32U;
        return GpuArchProfile{
            vendor, (arch_name != nullptr) ? arch_name : "generic",
            cu_or_sm_count, safe_wave, l2_or_mall_bytes,
            lds_or_smem_bytes, lds_or_smem_bytes, peak_bw_gbs,
            2U, 4U, (safe_wave == 64U) ? 256U : 128U,
        };
    }
};

struct SplitKvQuery {
    uint32_t batch_size         = 1;
    uint32_t n_q_heads          = 32;
    uint32_t n_kv_heads         = 8;
    uint32_t head_dim           = 128;
    uint32_t kv_seq_len         = 4096;
    uint32_t q_seq_len          = 1;
    uint32_t page_block_tokens  = 16;
    uint32_t min_chunk_tokens   = 128;
    uint32_t max_splits         = 0;
    uint64_t max_scratch_bytes  = 256ULL * 1024ULL * 1024ULL;
    KvFormat kv_format          = KvFormat::Fp16;
    bool enable_gqa_pack        = true;
};

struct SplitKvPlan {
    bool valid                          = false;
    SplitKvRejectReason reject_reason   = SplitKvRejectReason::None;
    uint32_t num_splits                 = 0;
    uint32_t tokens_per_split           = 0;
    uint32_t grid_x                     = 0;
    uint32_t grid_y                     = 0;
    uint32_t grid_z                     = 0;
    uint32_t total_blocks               = 0;
    uint32_t block_threads              = 0;
    uint32_t dynamic_smem_bytes         = 0;
    uint64_t scratch_bytes              = 0;
    uint32_t gqa_group_size             = 1;
    uint32_t full_waves                 = 0;
    double wave_efficiency              = 0.0;
    bool uses_split_combine             = false;
    bool l2_kv_resident_hint            = false;
};

namespace detail {

constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0U || a == 0U) ? 0U : (1U + (a - 1U) / b);
}

constexpr uint32_t round_up_u32(uint32_t value, uint32_t align) noexcept {
    if (align <= 1U || value == 0U) return value;
    const uint64_t prod = (1ULL + static_cast<uint64_t>(value - 1U) / static_cast<uint64_t>(align)) *
                          static_cast<uint64_t>(align);
    return (prod > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(prod);
}

constexpr uint64_t add_u64_sat(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
    return (a > kMax - b) ? kMax : (a + b);
}

constexpr uint64_t mul_u64_sat(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
    return (a > kMax / b) ? kMax : (a * b);
}

constexpr uint64_t round_up_u64(uint64_t value, uint64_t align) noexcept {
    return (align <= 1ULL || value == 0ULL) ? value : mul_u64_sat(1ULL + (value - 1ULL) / align, align);
}

}  // namespace detail

inline constexpr uint32_t kv_bytes_per_token_per_head(KvFormat fmt, uint32_t head_dim) noexcept {
    if (head_dim == 0U || head_dim > (0xFFFFFFFFU / 4U)) return 0U;
    const uint32_t n_blocks_32 = detail::ceil_div_u32(head_dim, 32U);
    switch (fmt) {
        case KvFormat::Fp16: return 4U * head_dim;
        case KvFormat::Int8: return 2U * head_dim + 4U * n_blocks_32;
        case KvFormat::K8V4: return head_dim + detail::ceil_div_u32(head_dim, 2U) + 4U * n_blocks_32;
        case KvFormat::Q4_0: return 2U * 18U * n_blocks_32;
        case KvFormat::Fp8:
        default:             return 0U;
    }
}

inline constexpr uint64_t compute_splitkv_scratch_bytes(
    uint32_t batch_size, uint32_t q_seq_len, uint32_t n_q_heads,
    uint32_t head_dim, uint32_t num_splits) noexcept {
    if (num_splits <= 1U) return 0ULL;
    const uint64_t total_q_rows = detail::mul_u64_sat(
        detail::mul_u64_sat(static_cast<uint64_t>(batch_size), static_cast<uint64_t>(q_seq_len)),
        static_cast<uint64_t>(n_q_heads));
    const uint64_t row_splits = detail::mul_u64_sat(total_q_rows, static_cast<uint64_t>(num_splits));
    const uint64_t partial_o_bytes = detail::mul_u64_sat(
        detail::mul_u64_sat(row_splits, static_cast<uint64_t>(head_dim)),
        static_cast<uint64_t>(sizeof(float)));
    const uint64_t partial_ml_bytes = detail::mul_u64_sat(row_splits, 2ULL * static_cast<uint64_t>(sizeof(float)));
    return detail::add_u64_sat(
        detail::round_up_u64(partial_o_bytes, 256ULL),
        detail::round_up_u64(partial_ml_bytes, 256ULL));
}

inline SplitKvPlan plan_flash_splitkv(const GpuArchProfile& arch, const SplitKvQuery& query) noexcept {
    SplitKvPlan plan{};
    auto reject = [&](SplitKvRejectReason reason) noexcept {
        plan.valid = false;
        plan.reject_reason = reason;
        return plan;
    };

    if (query.kv_format == KvFormat::Fp8) return reject(SplitKvRejectReason::Fp8Forbidden);

    if (arch.cu_or_sm_count == 0U || (arch.wave_size != 32U && arch.wave_size != 64U) ||
        arch.lds_or_smem_bytes == 0U || !std::isfinite(arch.peak_bw_gbs) || arch.peak_bw_gbs <= 0.0) {
        return reject(SplitKvRejectReason::InvalidArch);
    }

    if (query.batch_size == 0U || query.n_q_heads == 0U || query.n_kv_heads == 0U ||
        query.n_q_heads < query.n_kv_heads || (query.n_q_heads % query.n_kv_heads) != 0U ||
        query.head_dim == 0U || query.kv_seq_len == 0U || query.q_seq_len == 0U ||
        query.page_block_tokens == 0U) {
        return reject(SplitKvRejectReason::InvalidQuery);
    }

    if (query.head_dim > (0xFFFFFFFFU / 4U)) return reject(SplitKvRejectReason::SmemBudgetExceeded);
    const uint32_t kv_bytes_per_tok = kv_bytes_per_token_per_head(query.kv_format, query.head_dim);
    if (kv_bytes_per_tok == 0U) return reject(SplitKvRejectReason::Fp8Forbidden);

    const uint32_t gqa_ratio = query.n_q_heads / query.n_kv_heads;
    const uint32_t smem_limit = std::max(arch.lds_or_smem_bytes, arch.max_optin_smem_bytes);
    const uint32_t wave = arch.wave_size;

    uint32_t block_threads = std::min(256U, detail::round_up_u32(std::max(arch.preferred_block_threads, wave), wave));
    const uint32_t waves_per_block = block_threads / wave;

    uint32_t gqa_group = query.enable_gqa_pack ? gqa_ratio : 1U;
    auto calc_smem_u64 = [&](uint32_t group_sz) noexcept -> uint64_t {
        const uint64_t q_tile = sota_common::saturating_mul_u64(
            sota_common::saturating_mul_u64(group_sz, query.head_dim), 2ULL);
        const uint64_t kv_tile = sota_common::saturating_mul_u64(query.page_block_tokens, kv_bytes_per_tok);
        const uint64_t red = sota_common::saturating_mul_u64(
            sota_common::saturating_mul_u64(waves_per_block, group_sz), 2ULL * sizeof(float));
        return detail::round_up_u64(
            sota_common::saturating_add_u64(sota_common::saturating_add_u64(q_tile, kv_tile), red), 256ULL);
    };

    uint64_t smem_bytes_u64 = calc_smem_u64(gqa_group);
    while (gqa_group > 1U && smem_bytes_u64 > static_cast<uint64_t>(arch.lds_or_smem_bytes)) {
        uint32_t next_group = 1U;
        for (uint32_t d = gqa_group - 1U; d >= 1U; --d) {
            if ((gqa_ratio % d) == 0U) { next_group = d; break; }
        }
        gqa_group = next_group;
        smem_bytes_u64 = calc_smem_u64(gqa_group);
    }
    if (smem_bytes_u64 > static_cast<uint64_t>(smem_limit)) return reject(SplitKvRejectReason::SmemBudgetExceeded);

    const uint32_t grid_y = query.n_q_heads / gqa_group;
    const uint64_t grid_z_u64 = static_cast<uint64_t>(query.batch_size) * static_cast<uint64_t>(query.q_seq_len);
    if (grid_z_u64 > 0xFFFFFFFFULL) return reject(SplitKvRejectReason::InvalidQuery);
    const uint32_t grid_z = static_cast<uint32_t>(grid_z_u64);
    const uint64_t base_blocks_u64 = static_cast<uint64_t>(grid_y) * static_cast<uint64_t>(grid_z);
    if (base_blocks_u64 == 0ULL || base_blocks_u64 > 0xFFFFFFFFULL) return reject(SplitKvRejectReason::InvalidQuery);
    const uint32_t base_blocks = static_cast<uint32_t>(base_blocks_u64);

    const uint32_t page_align = query.page_block_tokens;
    const uint32_t min_chunk = detail::round_up_u32(std::max(1U, query.min_chunk_tokens), page_align);
    const uint32_t max_splits_by_chunk = std::max(1U, query.kv_seq_len / min_chunk);

    const uint32_t cu = arch.cu_or_sm_count;
    const uint32_t target_waves = std::max(1U, arch.target_waves_per_cu);
    const uint32_t allowed_waves = (query.kv_seq_len >= 32768U) ? std::max(target_waves, arch.max_blocks_per_cu) : target_waves;
    const uint64_t max_target_blocks = static_cast<uint64_t>(cu) * static_cast<uint64_t>(allowed_waves);

    uint32_t max_splits_by_arch = 1U;
    if (base_blocks < max_target_blocks) {
        const uint64_t max_blocks_fit = std::min<uint64_t>(max_target_blocks, 0xFFFFFFFFULL);
        const uint64_t ceil_arch_u64 = (max_blocks_fit - 1ULL) / base_blocks + 1ULL;
        max_splits_by_arch = static_cast<uint32_t>(std::min<uint64_t>(ceil_arch_u64, 0xFFFFFFFFULL));
    }

    uint32_t upper_splits = std::min(max_splits_by_chunk, max_splits_by_arch);
    if (query.max_splits > 0U) upper_splits = std::min(upper_splits, query.max_splits);
    if (base_blocks > 0U) {
        upper_splits = static_cast<uint32_t>(
            std::min<uint64_t>(upper_splits, 0xFFFFFFFFULL / static_cast<uint64_t>(base_blocks)));
    }

    if (query.max_scratch_bytes == 0ULL) {
        upper_splits = 1U;
    } else if (upper_splits > 1U) {
        uint32_t lo = 1U, hi = upper_splits;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1U) / 2U;
            const uint64_t req = compute_splitkv_scratch_bytes(
                query.batch_size, query.q_seq_len, query.n_q_heads, query.head_dim, mid);
            if (req <= query.max_scratch_bytes) lo = mid; else hi = mid - 1U;
        }
        upper_splits = lo;
    }
    upper_splits = std::max(1U, upper_splits);

    constexpr double kBlockLaunchTokens = 24.0;
    constexpr double kCombineFixedTokens = 64.0;
    constexpr double kCombinePerSplitTokens = 6.0;

    uint32_t best_splits = 1U;
    uint32_t best_tokens_per_split = detail::round_up_u32(query.kv_seq_len, page_align);
    double best_cost = std::numeric_limits<double>::infinity();

    for (uint32_t s = 1U; s <= upper_splits; ++s) {
        const uint32_t tps = detail::round_up_u32(detail::ceil_div_u32(query.kv_seq_len, s), page_align);
        if (s > 1U && (tps < min_chunk ||
                       static_cast<uint64_t>(s - 1U) * static_cast<uint64_t>(tps) >= static_cast<uint64_t>(query.kv_seq_len))) {
            continue;
        }
        const uint64_t total_blocks_64 = static_cast<uint64_t>(base_blocks) * static_cast<uint64_t>(s);
        const uint64_t waves_64 = (total_blocks_64 + cu - 1ULL) / cu;
        const double wave_eff = static_cast<double>(total_blocks_64) / static_cast<double>(waves_64 * cu);
        const double occ_factor = (total_blocks_64 >= static_cast<uint64_t>(cu) * target_waves) ? 0.92 : 1.00;
        double phase1_cost = static_cast<double>(waves_64) * (static_cast<double>(tps) + kBlockLaunchTokens) * occ_factor;
        if (s > 1U && waves_64 > 1ULL && wave_eff < 0.75) {
            phase1_cost *= (1.0 + (0.75 - wave_eff) * 2.0);
        }
        const double phase2_cost = (s > 1U) ? (kCombineFixedTokens + static_cast<double>(s) * kCombinePerSplitTokens) : 0.0;
        if (phase1_cost + phase2_cost < best_cost) {
            best_cost = phase1_cost + phase2_cost;
            best_splits = s;
            best_tokens_per_split = tps;
        }
    }

    const uint64_t final_total_blocks = static_cast<uint64_t>(base_blocks) * static_cast<uint64_t>(best_splits);
    const uint32_t final_waves = static_cast<uint32_t>((final_total_blocks + cu - 1ULL) / cu);
    const double final_eff = static_cast<double>(final_total_blocks) /
                             static_cast<double>(static_cast<uint64_t>(final_waves) * cu);
    const uint64_t total_kv_bytes = sota_common::saturating_mul_u64(
        sota_common::saturating_mul_u64(
            sota_common::saturating_mul_u64(query.batch_size, query.n_kv_heads), query.kv_seq_len),
        kv_bytes_per_tok);
    const uint64_t l2_80pct =
        (arch.l2_or_mall_bytes / 5ULL) * 4ULL + ((arch.l2_or_mall_bytes % 5ULL) * 4ULL) / 5ULL;

    plan.valid               = true;
    plan.reject_reason       = SplitKvRejectReason::None;
    plan.num_splits          = best_splits;
    plan.tokens_per_split    = best_tokens_per_split;
    plan.grid_x              = best_splits;
    plan.grid_y              = grid_y;
    plan.grid_z              = grid_z;
    plan.total_blocks        = static_cast<uint32_t>(final_total_blocks);
    plan.block_threads       = block_threads;
    plan.dynamic_smem_bytes  = static_cast<uint32_t>(smem_bytes_u64);
    plan.scratch_bytes       = compute_splitkv_scratch_bytes(
        query.batch_size, query.q_seq_len, query.n_q_heads, query.head_dim, best_splits);
    plan.gqa_group_size      = gqa_group;
    plan.full_waves          = final_waves;
    plan.wave_efficiency     = final_eff;
    plan.uses_split_combine  = (best_splits > 1U);
    plan.l2_kv_resident_hint = (arch.l2_or_mall_bytes > 0ULL) && (total_kv_bytes <= l2_80pct);
    return plan;
}

struct SplitKvCombineReference {
    static bool combine_splitkv_f32(
        const float* partial_o, const float* partial_m, const float* partial_l,
        uint32_t num_splits, uint32_t head_dim,
        float* out_o, float* out_lse = nullptr) noexcept {
        if (out_o == nullptr || head_dim == 0U) return false;
        std::memset(out_o, 0, static_cast<size_t>(head_dim) * sizeof(float));
        if (out_lse != nullptr) *out_lse = -std::numeric_limits<float>::infinity();
        if (!partial_o || !partial_m || !partial_l || num_splits == 0U) return false;

        double m_global = -std::numeric_limits<double>::infinity();
        uint32_t active_splits = 0U;

        for (uint32_t s = 0U; s < num_splits; ++s) {
            const float ms = partial_m[s], ls = partial_l[s];
            if (std::isnan(ms) || std::isnan(ls) || ls < 0.0f || std::isinf(ls)) return false;
            if (std::isinf(ms)) {
                if (ms > 0.0f || ls > 0.0f) return false;
                continue;
            }
            if (ls == 0.0f) continue;
            const float* row = partial_o + static_cast<size_t>(s) * static_cast<size_t>(head_dim);
            for (uint32_t d = 0U; d < head_dim; ++d) {
                if (!std::isfinite(row[d])) return false;
            }
            if (static_cast<double>(ms) > m_global) m_global = static_cast<double>(ms);
            ++active_splits;
        }
        if (active_splits == 0U) return true;

        double l_global = 0.0;
        for (uint32_t s = 0U; s < num_splits; ++s) {
            if (partial_l[s] == 0.0f || std::isinf(partial_m[s])) continue;
            const double w = static_cast<double>(partial_l[s]) * std::exp(static_cast<double>(partial_m[s]) - m_global);
            if (!std::isfinite(w)) return false;
            l_global += w;
        }
        if (!(l_global > 0.0) || !std::isfinite(l_global)) return false;

        const double inv_l_global = 1.0 / l_global;
        for (uint32_t d = 0U; d < head_dim; ++d) {
            double acc = 0.0;
            for (uint32_t s = 0U; s < num_splits; ++s) {
                if (partial_l[s] == 0.0f || std::isinf(partial_m[s])) continue;
                const double w = static_cast<double>(partial_l[s]) * std::exp(static_cast<double>(partial_m[s]) - m_global);
                acc += w * static_cast<double>(partial_o[static_cast<size_t>(s) * static_cast<size_t>(head_dim) + d]);
            }
            const float out_val = static_cast<float>(acc * inv_l_global);
            if (!std::isfinite(out_val)) {
                std::memset(out_o, 0, static_cast<size_t>(head_dim) * sizeof(float));
                return false;
            }
            out_o[d] = out_val;
        }

        if (out_lse != nullptr) {
            const float lse_f32 = static_cast<float>(m_global + std::log(l_global));
            if (!std::isfinite(lse_f32)) {
                std::memset(out_o, 0, static_cast<size_t>(head_dim) * sizeof(float));
                *out_lse = -std::numeric_limits<float>::infinity();
                return false;
            }
            *out_lse = lse_f32;
        }
        return true;
    }

    static bool combine_splitkv_batch_f32(
        const float* partial_o, const float* partial_m, const float* partial_l,
        uint32_t num_rows, uint32_t num_splits, uint32_t head_dim,
        float* out_o, float* out_lse = nullptr) noexcept {
        if (num_rows == 0U || num_splits == 0U || head_dim == 0U ||
            !partial_o || !partial_m || !partial_l || !out_o) {
            return false;
        }
        const size_t o_stride = static_cast<size_t>(num_splits) * static_cast<size_t>(head_dim);
        for (uint32_t r = 0U; r < num_rows; ++r) {
            if (!combine_splitkv_f32(
                    partial_o + static_cast<size_t>(r) * o_stride,
                    partial_m + static_cast<size_t>(r) * static_cast<size_t>(num_splits),
                    partial_l + static_cast<size_t>(r) * static_cast<size_t>(num_splits),
                    num_splits, head_dim,
                    out_o + static_cast<size_t>(r) * static_cast<size_t>(head_dim),
                    out_lse ? (out_lse + r) : nullptr)) {
                return false;
            }
        }
        return true;
    }
};


// Wave s11p76: FlashMLA 60-CU split-KV metadata schedule builder (FP8 strictly rejected).
using FlashMlaDecodingSchedMeta = ::strata::gfx1101::ext_wave5::DecodingSchedMeta;
using FlashMlaSplitKvMetaParams = ::strata::gfx1101::ext_wave5::SplitKvMetaParams;

[[nodiscard]] constexpr FlashMlaSplitKvMetaParams make_flash_mla_splitkv_meta_params(
    int batch_size,
    int s_q,
    int h_q,
    int block_size_topk = 64,
    int cu_count = static_cast<int>(::strata::gfx1101::ext_wave5::kNumCUs)) noexcept {
    return FlashMlaSplitKvMetaParams{
        batch_size > 0 ? batch_size : 1,
        s_q > 0 ? s_q : 1,
        h_q > 0 ? h_q : 64,
        block_size_topk > 0 ? block_size_topk : 64,
        cu_count > 0 ? cu_count : static_cast<int>(::strata::gfx1101::ext_wave5::kNumCUs),
    };
}

[[nodiscard]] inline int build_flash_mla_splitkv_schedule_wave5(
    KvFormat kv_format,
    const FlashMlaSplitKvMetaParams& params,
    std::span<const int32_t> topk_lengths,
    std::span<FlashMlaDecodingSchedMeta> out_meta,
    std::span<int32_t> out_num_splits) noexcept {
    if (kv_format == KvFormat::Fp8 || params.batch_size <= 0 || params.s_q <= 0 ||
        params.block_size_topk <= 0 || params.cu_count <= 0) {
        return 0;
    }
    const std::size_t b = static_cast<std::size_t>(params.batch_size);
    const std::size_t parts = static_cast<std::size_t>(params.num_sm_parts());
    if (topk_lengths.size() < b || out_num_splits.size() < (b + 1u) || out_meta.size() < parts) {
        return 0;
    }
    for (std::size_t i = 0u; i < b; ++i) {
        if (topk_lengths[i] < 0) return 0;
    }
    return ::strata::gfx1101::ext_wave5::build_split_kv_schedule(
        params, topk_lengths, out_meta, out_num_splits);
}

}  // namespace strata::core
