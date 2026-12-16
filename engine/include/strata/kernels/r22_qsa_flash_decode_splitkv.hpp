#pragma once

// R22 Lane 04: QSA Flash-Decode Split-KV 60-CU Scheduler & Deterministic Online-Softmax Merge
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, 60 CUs, Wave32, 64 MiB MALL, ROCm 10.2)
// Track A Exact: Delta-KLD = 0.0, < 1e-6 parity vs single-pass FlashAttention, 0-ULP deterministic merge.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::kernels::r22 {

inline constexpr uint32_t kRx7800XtNumCUs = 60u;
inline constexpr uint32_t kWave32Size = 32u;
inline constexpr uint64_t kRx7800XtMallBytes = 64ull * 1024ull * 1024ull;  // 64 MiB MALL
inline constexpr uint32_t kRx7800XtLdsBytesPerCu = 64u * 1024u;            // 64 KiB LDS per CU
inline constexpr uint32_t kMaxHeadDim = 256u;
inline constexpr uint32_t kMaxGqaGroupSize = 16u;
inline constexpr uint32_t kMaxSplits = 64u;
inline constexpr uint32_t kDefaultKvTileTokens = 32u;
inline constexpr uint32_t kDefaultMinTokensPerSplit = 256u;

// Default-OFF opt-in environment switch name (0 = OFF, 1 = ON).
inline constexpr const char* kSplitKvOptInEnvName = "STRATA_R22_QSA_SPLITKV_60CU";

// Safe boolean parser for opt-in flag values (defaults to false on null/empty/unknown).
[[nodiscard]] inline bool parse_splitkv_optin_flag(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    const std::string_view sv(raw);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" ||
           sv == "yes" || sv == "YES";
}

// Runtime opt-in query (never cached in a function/file-scope static).
[[nodiscard]] inline bool read_splitkv_optin_env() noexcept {
    const char* raw = std::getenv(kSplitKvOptInEnvName);
    return parse_splitkv_optin_flag(raw);
}

enum class ExecutionPath : uint8_t {
    UnsplitFallback = 0u,
    SplitKv60Cu = 1u,
};

// Explicit default-OFF opt-in configuration for QSA Flash-Decode Split-KV.
struct QsaSplitKvConfig {
    bool enabled = false;
    uint32_t batch_size = 1u;
    uint32_t num_q_heads = 32u;
    uint32_t num_kv_heads = 8u;
    uint32_t head_dim = 128u;
    uint32_t target_cus = kRx7800XtNumCUs;
    uint32_t target_waves_per_cu = 1u;
    uint32_t kv_tile_tokens = kDefaultKvTileTokens;
    uint32_t min_tokens_per_split = kDefaultMinTokensPerSplit;
    uint32_t max_splits = kMaxSplits;
    uint32_t kv_elem_bytes = 2u;  // 2 = FP16/BF16 KV cache, 1 = INT8 KV cache
    float softmax_scale = 0.0f;   // <= 0.0f resolves to 1 / sqrt(head_dim)

    [[nodiscard]] constexpr uint32_t gqa_group_size() const noexcept {
        return (num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u;
    }

    [[nodiscard]] inline float resolved_scale() const noexcept {
        if (softmax_scale > 0.0f) {
            return softmax_scale;
        }
        return (head_dim > 0u) ? (1.0f / std::sqrt(static_cast<float>(head_dim))) : 1.0f;
    }

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return batch_size > 0u &&
               num_q_heads > 0u &&
               num_kv_heads > 0u &&
               (num_q_heads % num_kv_heads == 0u) &&
               (num_q_heads / num_kv_heads) <= kMaxGqaGroupSize &&
               head_dim >= 16u &&
               (head_dim % 16u == 0u) &&
               head_dim <= kMaxHeadDim &&
               target_cus > 0u &&
               target_waves_per_cu > 0u &&
               kv_tile_tokens > 0u &&
               min_tokens_per_split > 0u &&
               max_splits > 0u &&
               max_splits <= kMaxSplits &&
               kv_elem_bytes > 0u;
    }
};

static_assert(!QsaSplitKvConfig{}.enabled, "QsaSplitKvConfig must be default-OFF");

// 16-byte aligned partial reduction header stored in compact MALL-resident workspace.
struct alignas(16) SplitKvPartialHeader {
    float max_logit = -std::numeric_limits<float>::infinity();
    float sum_exp = 0.0f;
    uint32_t token_count = 0u;
    uint32_t split_idx = 0u;
};

static_assert(alignof(SplitKvPartialHeader) >= 16u, "SplitKvPartialHeader must be 16-byte aligned");
static_assert(sizeof(SplitKvPartialHeader) == 16u, "SplitKvPartialHeader must be exactly 16 bytes");
static_assert(offsetof(SplitKvPartialHeader, max_logit) % 16u == 0u, "max_logit offset must be 16-byte aligned");

// 16-byte aligned LDS scratchpad for Phase 1 (Split-KV GQA head-group online softmax).
// Reuses loaded K/V vectors across all query heads in the GQA group within a Wave32 workgroup.
struct alignas(16) SplitKvPhase1LdsBlock {
    alignas(16) std::array<float, kWave32Size> wave_reduce{};
    alignas(16) std::array<float, kMaxGqaGroupSize> group_max_logit{};
    alignas(16) std::array<float, kMaxGqaGroupSize> group_sum_exp{};
    alignas(16) std::array<float, kMaxGqaGroupSize> group_rescale{};
    alignas(16) std::array<float, kMaxGqaGroupSize> group_prob{};
    alignas(16) std::array<float, kMaxHeadDim> kv_staging{};
};

static_assert(alignof(SplitKvPhase1LdsBlock) >= 16u, "SplitKvPhase1LdsBlock must be 16-byte aligned");
static_assert(sizeof(SplitKvPhase1LdsBlock) % 16u == 0u, "SplitKvPhase1LdsBlock size must be a multiple of 16 bytes");
static_assert(offsetof(SplitKvPhase1LdsBlock, wave_reduce) % 16u == 0u, "wave_reduce must be 16-byte aligned");
static_assert(offsetof(SplitKvPhase1LdsBlock, group_max_logit) % 16u == 0u, "group_max_logit must be 16-byte aligned");
static_assert(offsetof(SplitKvPhase1LdsBlock, group_sum_exp) % 16u == 0u, "group_sum_exp must be 16-byte aligned");
static_assert(offsetof(SplitKvPhase1LdsBlock, group_rescale) % 16u == 0u, "group_rescale must be 16-byte aligned");
static_assert(offsetof(SplitKvPhase1LdsBlock, group_prob) % 16u == 0u, "group_prob must be 16-byte aligned");
static_assert(offsetof(SplitKvPhase1LdsBlock, kv_staging) % 16u == 0u, "kv_staging must be 16-byte aligned");
static_assert(sizeof(SplitKvPhase1LdsBlock) <= kRx7800XtLdsBytesPerCu, "Phase1 LDS must fit in 64 KiB CU LDS");

// 16-byte aligned LDS scratchpad for Phase 2 (deterministic left-to-right Milakov-Gimelshein merge).
struct alignas(16) SplitKvMergeLdsBlock {
    alignas(16) std::array<float, kMaxSplits> split_max_logit{};
    alignas(16) std::array<float, kMaxSplits> split_sum_exp{};
    alignas(16) std::array<float, kMaxHeadDim> merged_acc{};
};

static_assert(alignof(SplitKvMergeLdsBlock) >= 16u, "SplitKvMergeLdsBlock must be 16-byte aligned");
static_assert(sizeof(SplitKvMergeLdsBlock) % 16u == 0u, "SplitKvMergeLdsBlock size must be a multiple of 16 bytes");
static_assert(offsetof(SplitKvMergeLdsBlock, split_max_logit) % 16u == 0u, "split_max_logit must be 16-byte aligned");
static_assert(offsetof(SplitKvMergeLdsBlock, split_sum_exp) % 16u == 0u, "split_sum_exp must be 16-byte aligned");
static_assert(offsetof(SplitKvMergeLdsBlock, merged_acc) % 16u == 0u, "merged_acc must be 16-byte aligned");
static_assert(sizeof(SplitKvMergeLdsBlock) <= kRx7800XtLdsBytesPerCu, "Merge LDS must fit in 64 KiB CU LDS");

struct SplitTokenRange {
    uint32_t split_idx = 0u;
    uint32_t start_tok = 0u;
    uint32_t end_tok = 0u;

    [[nodiscard]] constexpr uint32_t count() const noexcept {
        return (end_tok > start_tok) ? (end_tok - start_tok) : 0u;
    }
};

struct SplitKvSchedulePlan {
    ExecutionPath path = ExecutionPath::UnsplitFallback;
    uint32_t seq_len = 0u;
    uint32_t num_splits = 1u;
    uint32_t unsplit_workgroups = 0u;
    uint32_t split_workgroups = 0u;
    uint32_t unsplit_active_cus = 0u;
    uint32_t split_active_cus = 0u;
    double unsplit_cu_occupancy = 0.0;
    double split_cu_occupancy = 0.0;
    double cu_occupancy_gain = 1.0;
    double unsplit_idle_cu_fraction = 1.0;
    double split_idle_cu_fraction = 1.0;
    uint64_t partial_record_bytes = 0u;
    uint64_t partial_buffer_bytes = 0u;
    double mall_footprint_percent = 0.0;
    uint64_t lds_phase1_bytes = sizeof(SplitKvPhase1LdsBlock);
    uint64_t lds_merge_bytes = sizeof(SplitKvMergeLdsBlock);
    uint64_t kv_bytes_without_gqa_reuse = 0u;
    uint64_t kv_bytes_with_gqa_reuse = 0u;
    uint32_t gqa_kv_reuse_factor = 1u;
    std::vector<SplitTokenRange> ranges{};
};

[[nodiscard]] inline constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b > 0u) ? ((a + b - 1u) / b) : 0u;
}

// Exact RX 7800 XT 60-CU Split-KV partitioner.
// Produces contiguous, non-overlapping, exhaustive token ranges in ascending order,
// aligned to Wave32 KV tile boundaries whenever sequence length permits.
[[nodiscard]] inline SplitKvSchedulePlan plan_split_kv(const QsaSplitKvConfig& cfg,
                                                       uint32_t seq_len) {
    SplitKvSchedulePlan plan{};
    plan.seq_len = seq_len;
    if (!cfg.is_valid() || seq_len == 0u) {
        return plan;
    }

    const uint32_t base_wgs = cfg.batch_size * cfg.num_kv_heads;
    plan.unsplit_workgroups = base_wgs;
    plan.unsplit_active_cus = std::min(base_wgs, cfg.target_cus);
    plan.unsplit_cu_occupancy =
        static_cast<double>(plan.unsplit_active_cus) / static_cast<double>(cfg.target_cus);
    plan.unsplit_idle_cu_fraction = 1.0 - plan.unsplit_cu_occupancy;

    uint32_t num_splits = 1u;
    if (cfg.enabled) {
        const uint32_t desired_wgs = cfg.target_cus * cfg.target_waves_per_cu;
        const uint32_t desired_splits = ceil_div_u32(desired_wgs, base_wgs);
        const uint32_t max_by_tokens = std::max(1u, seq_len / cfg.min_tokens_per_split);
        const uint32_t upper = std::min({cfg.max_splits, max_by_tokens, seq_len});
        num_splits = std::clamp(desired_splits, 1u, std::max(1u, upper));
    }

    plan.num_splits = num_splits;
    plan.path = (cfg.enabled && num_splits > 1u) ? ExecutionPath::SplitKv60Cu
                                                 : ExecutionPath::UnsplitFallback;
    plan.split_workgroups = base_wgs * num_splits;
    plan.split_active_cus = std::min(plan.split_workgroups, cfg.target_cus);
    plan.split_cu_occupancy =
        static_cast<double>(plan.split_active_cus) / static_cast<double>(cfg.target_cus);
    plan.split_idle_cu_fraction = 1.0 - plan.split_cu_occupancy;
    plan.cu_occupancy_gain = (plan.unsplit_cu_occupancy > 0.0)
                                 ? (plan.split_cu_occupancy / plan.unsplit_cu_occupancy)
                                 : 1.0;

    // Compact partial workspace footprint (only allocated when Split-KV is active).
    plan.partial_record_bytes =
        sizeof(SplitKvPartialHeader) + static_cast<uint64_t>(cfg.head_dim) * sizeof(float);
    plan.partial_buffer_bytes =
        (plan.path == ExecutionPath::SplitKv60Cu)
            ? static_cast<uint64_t>(cfg.batch_size) *
                  static_cast<uint64_t>(cfg.num_q_heads) *
                  static_cast<uint64_t>(num_splits) *
                  plan.partial_record_bytes
            : 0u;
    plan.mall_footprint_percent =
        100.0 * static_cast<double>(plan.partial_buffer_bytes) /
        static_cast<double>(kRx7800XtMallBytes);

    // GQA head-group KV reuse accounting (2 tensors: K and V).
    const uint64_t kv_per_head_bytes =
        2ull * static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(cfg.head_dim) *
        static_cast<uint64_t>(cfg.kv_elem_bytes);
    plan.gqa_kv_reuse_factor = cfg.gqa_group_size();
    plan.kv_bytes_with_gqa_reuse =
        static_cast<uint64_t>(cfg.batch_size) * static_cast<uint64_t>(cfg.num_kv_heads) *
        kv_per_head_bytes;
    plan.kv_bytes_without_gqa_reuse =
        static_cast<uint64_t>(cfg.batch_size) * static_cast<uint64_t>(cfg.num_q_heads) *
        kv_per_head_bytes;

    // Partition [0, seq_len) into `num_splits` contiguous ranges.
    plan.ranges.resize(num_splits);
    const uint32_t total_tiles = ceil_div_u32(seq_len, cfg.kv_tile_tokens);
    if (total_tiles >= num_splits) {
        const uint32_t base_tiles = total_tiles / num_splits;
        const uint32_t rem_tiles = total_tiles % num_splits;
        uint32_t tile_cursor = 0u;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const uint32_t tiles_s = base_tiles + (s < rem_tiles ? 1u : 0u);
            const uint32_t start_tok = tile_cursor * cfg.kv_tile_tokens;
            const uint32_t end_tok = std::min(seq_len, (tile_cursor + tiles_s) * cfg.kv_tile_tokens);
            plan.ranges[s] = SplitTokenRange{s, start_tok, end_tok};
            tile_cursor += tiles_s;
        }
    } else {
        const uint32_t base_toks = seq_len / num_splits;
        const uint32_t rem_toks = seq_len % num_splits;
        uint32_t tok_cursor = 0u;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const uint32_t count_s = base_toks + (s < rem_toks ? 1u : 0u);
            plan.ranges[s] = SplitTokenRange{s, tok_cursor, tok_cursor + count_s};
            tok_cursor += count_s;
        }
    }

    return plan;
}

// Compact partial reduction workspace sized to fit inside RX 7800 XT 64 MiB MALL.
struct SplitKvPartialWorkspace {
    uint32_t batch_size = 0u;
    uint32_t num_q_heads = 0u;
    uint32_t num_splits = 0u;
    uint32_t head_dim = 0u;
    std::vector<SplitKvPartialHeader> headers{};
    std::vector<float> partial_acc{};

    void resize(uint32_t b, uint32_t hq, uint32_t s, uint32_t d) {
        batch_size = b;
        num_q_heads = hq;
        num_splits = s;
        head_dim = d;
        const size_t total_slots =
            static_cast<size_t>(b) * static_cast<size_t>(hq) * static_cast<size_t>(s);
        headers.assign(total_slots, SplitKvPartialHeader{});
        partial_acc.assign(total_slots * static_cast<size_t>(d), 0.0f);
    }

    [[nodiscard]] size_t slot_index(uint32_t b, uint32_t hq, uint32_t s) const noexcept {
        return (static_cast<size_t>(b) * static_cast<size_t>(num_q_heads) +
                static_cast<size_t>(hq)) *
                   static_cast<size_t>(num_splits) +
               static_cast<size_t>(s);
    }

    [[nodiscard]] uint64_t footprint_bytes() const noexcept {
        return static_cast<uint64_t>(headers.size()) * sizeof(SplitKvPartialHeader) +
               static_cast<uint64_t>(partial_acc.size()) * sizeof(float);
    }
};

// Single-pass FlashAttention online-softmax reference for a single (b, hq) query head.
// Input layouts:
//   q: [batch, num_q_heads, head_dim]
//   k: [batch, num_kv_heads, seq_len, head_dim]
//   v: [batch, num_kv_heads, seq_len, head_dim]
//   out: [batch, num_q_heads, head_dim]
inline void flash_decode_single_pass_reference(const QsaSplitKvConfig& cfg,
                                               uint32_t seq_len,
                                               const float* q,
                                               const float* k,
                                               const float* v,
                                               float* out) {
    if (!cfg.is_valid() || seq_len == 0u || q == nullptr || k == nullptr || v == nullptr ||
        out == nullptr) {
        return;
    }

    const uint32_t B = cfg.batch_size;
    const uint32_t Hq = cfg.num_q_heads;
    const uint32_t Hk = cfg.num_kv_heads;
    const uint32_t G = cfg.gqa_group_size();
    const uint32_t D = cfg.head_dim;
    const float scale = cfg.resolved_scale();

    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t hk = 0u; hk < Hk; ++hk) {
            const size_t kv_base =
                (static_cast<size_t>(b) * static_cast<size_t>(Hk) + static_cast<size_t>(hk)) *
                static_cast<size_t>(seq_len) * static_cast<size_t>(D);

            for (uint32_t g = 0u; g < G; ++g) {
                const uint32_t hq = hk * G + g;
                const size_t q_off =
                    (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                    static_cast<size_t>(D);
                const float* q_ptr = q + q_off;
                float* o_ptr = out + q_off;

                float m = -std::numeric_limits<float>::infinity();
                float l = 0.0f;
                for (uint32_t d = 0u; d < D; ++d) {
                    o_ptr[d] = 0.0f;
                }

                for (uint32_t t = 0u; t < seq_len; ++t) {
                    const float* k_ptr = k + kv_base + static_cast<size_t>(t) * static_cast<size_t>(D);
                    const float* v_ptr = v + kv_base + static_cast<size_t>(t) * static_cast<size_t>(D);

                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < D; ++d) {
                        dot += q_ptr[d] * k_ptr[d];
                    }
                    const float logit = dot * scale;
                    const float m_new = std::max(m, logit);
                    const float alpha = (l > 0.0f) ? std::exp(m - m_new) : 0.0f;
                    const float p = std::exp(logit - m_new);

                    l = l * alpha + p;
                    for (uint32_t d = 0u; d < D; ++d) {
                        o_ptr[d] = o_ptr[d] * alpha + p * v_ptr[d];
                    }
                    m = m_new;
                }

                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                for (uint32_t d = 0u; d < D; ++d) {
                    o_ptr[d] *= inv_l;
                }
            }
        }
    }
}

// Phase 1: Per-split GQA head-group KV-reuse online softmax.
// Each workgroup (b, hk, s) streams K[b, hk, start..end) and V[b, hk, start..end) once
// and updates all G = Hq / Hk query heads in the group simultaneously.
inline void splitkv_phase1_gqa_online_softmax(const QsaSplitKvConfig& cfg,
                                              const SplitKvSchedulePlan& plan,
                                              const float* q,
                                              const float* k,
                                              const float* v,
                                              SplitKvPartialWorkspace& ws) {
    const uint32_t B = cfg.batch_size;
    const uint32_t Hq = cfg.num_q_heads;
    const uint32_t Hk = cfg.num_kv_heads;
    const uint32_t G = cfg.gqa_group_size();
    const uint32_t D = cfg.head_dim;
    const uint32_t S = plan.num_splits;
    const float scale = cfg.resolved_scale();

    ws.resize(B, Hq, S, D);

    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t hk = 0u; hk < Hk; ++hk) {
            const size_t kv_base =
                (static_cast<size_t>(b) * static_cast<size_t>(Hk) + static_cast<size_t>(hk)) *
                static_cast<size_t>(plan.seq_len) * static_cast<size_t>(D);

            for (uint32_t s = 0u; s < S; ++s) {
                const SplitTokenRange& range = plan.ranges[s];

                // Simulated per-workgroup alignas(16) LDS scratchpad.
                SplitKvPhase1LdsBlock lds{};
                for (uint32_t g = 0u; g < G; ++g) {
                    lds.group_max_logit[g] = -std::numeric_limits<float>::infinity();
                    lds.group_sum_exp[g] = 0.0f;
                }

                // Per-group unnormalized accumulators (register-resident in Wave32 kernel).
                std::array<std::array<float, kMaxHeadDim>, kMaxGqaGroupSize> group_acc{};
                for (uint32_t g = 0u; g < G; ++g) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        group_acc[g][d] = 0.0f;
                    }
                }

                // Stream K and V once for this split and reuse across all G query heads.
                for (uint32_t t = range.start_tok; t < range.end_tok; ++t) {
                    const float* k_ptr =
                        k + kv_base + static_cast<size_t>(t) * static_cast<size_t>(D);
                    const float* v_ptr =
                        v + kv_base + static_cast<size_t>(t) * static_cast<size_t>(D);

                    // Stage K in LDS and compute dot products for all G query heads.
                    for (uint32_t d = 0u; d < D; ++d) {
                        lds.kv_staging[d] = k_ptr[d];
                    }
                    for (uint32_t g = 0u; g < G; ++g) {
                        const uint32_t hq = hk * G + g;
                        const size_t q_off =
                            (static_cast<size_t>(b) * static_cast<size_t>(Hq) +
                             static_cast<size_t>(hq)) *
                            static_cast<size_t>(D);
                        const float* q_ptr = q + q_off;

                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < D; ++d) {
                            dot += q_ptr[d] * lds.kv_staging[d];
                        }
                        const float logit = dot * scale;
                        const float m_old = lds.group_max_logit[g];
                        const float l_old = lds.group_sum_exp[g];
                        const float m_new = std::max(m_old, logit);
                        const float alpha = (l_old > 0.0f) ? std::exp(m_old - m_new) : 0.0f;
                        const float p = std::exp(logit - m_new);

                        lds.group_max_logit[g] = m_new;
                        lds.group_sum_exp[g] = l_old * alpha + p;
                        lds.group_rescale[g] = alpha;
                        lds.group_prob[g] = p;
                    }

                    // Stage V in LDS and accumulate for all G query heads.
                    for (uint32_t d = 0u; d < D; ++d) {
                        lds.kv_staging[d] = v_ptr[d];
                    }
                    for (uint32_t g = 0u; g < G; ++g) {
                        const float alpha = lds.group_rescale[g];
                        const float p = lds.group_prob[g];
                        for (uint32_t d = 0u; d < D; ++d) {
                            group_acc[g][d] = group_acc[g][d] * alpha + p * lds.kv_staging[d];
                        }
                    }
                }

                // Store compact partial header + unnormalized accumulator into MALL workspace.
                for (uint32_t g = 0u; g < G; ++g) {
                    const uint32_t hq = hk * G + g;
                    const size_t slot = ws.slot_index(b, hq, s);
                    ws.headers[slot] = SplitKvPartialHeader{
                        lds.group_max_logit[g],
                        lds.group_sum_exp[g],
                        range.count(),
                        s,
                    };
                    float* dst = ws.partial_acc.data() + slot * static_cast<size_t>(D);
                    for (uint32_t d = 0u; d < D; ++d) {
                        dst[d] = group_acc[g][d];
                    }
                }
            }
        }
    }
}

// Phase 2: Deterministic left-to-right Milakov-Gimelshein online-softmax merge.
// Reduces splits strictly in ascending index order s = 0, 1, ..., num_splits - 1
// (zero atomic contention, 0-ULP bitwise reproducibility across runs).
inline void splitkv_phase2_deterministic_merge(const QsaSplitKvConfig& cfg,
                                               const SplitKvPartialWorkspace& ws,
                                               float* out) {
    const uint32_t B = cfg.batch_size;
    const uint32_t Hq = cfg.num_q_heads;
    const uint32_t S = ws.num_splits;
    const uint32_t D = cfg.head_dim;

    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t hq = 0u; hq < Hq; ++hq) {
            SplitKvMergeLdsBlock lds{};

            // Load per-split (max_logit, sum_exp) into alignas(16) LDS.
            for (uint32_t s = 0u; s < S; ++s) {
                const size_t slot = ws.slot_index(b, hq, s);
                lds.split_max_logit[s] = ws.headers[slot].max_logit;
                lds.split_sum_exp[s] = ws.headers[slot].sum_exp;
            }

            float m_acc = -std::numeric_limits<float>::infinity();
            float l_acc = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                lds.merged_acc[d] = 0.0f;
            }

            // Strict left-to-right Milakov-Gimelshein merge.
            for (uint32_t s = 0u; s < S; ++s) {
                const float l_s = lds.split_sum_exp[s];
                if (l_s <= 0.0f) {
                    continue;
                }
                const float m_s = lds.split_max_logit[s];
                const size_t slot = ws.slot_index(b, hq, s);
                const float* acc_s = ws.partial_acc.data() + slot * static_cast<size_t>(D);

                if (l_acc <= 0.0f) {
                    m_acc = m_s;
                    l_acc = l_s;
                    for (uint32_t d = 0u; d < D; ++d) {
                        lds.merged_acc[d] = acc_s[d];
                    }
                    continue;
                }

                const float m_new = std::max(m_acc, m_s);
                const float scale_acc = std::exp(m_acc - m_new);
                const float scale_s = std::exp(m_s - m_new);

                l_acc = l_acc * scale_acc + l_s * scale_s;
                for (uint32_t d = 0u; d < D; ++d) {
                    lds.merged_acc[d] = lds.merged_acc[d] * scale_acc + acc_s[d] * scale_s;
                }
                m_acc = m_new;
            }

            const size_t out_off =
                (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                static_cast<size_t>(D);
            float* o_ptr = out + out_off;
            const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                o_ptr[d] = lds.merged_acc[d] * inv_l;
            }
        }
    }
}

// Top-level QSA Flash-Decode entry point honoring default-OFF opt-in.
[[nodiscard]] inline SplitKvSchedulePlan execute_qsa_flash_decode(const QsaSplitKvConfig& cfg,
                                                                  uint32_t seq_len,
                                                                  const float* q,
                                                                  const float* k,
                                                                  const float* v,
                                                                  float* out,
                                                                  SplitKvPartialWorkspace* ws_out = nullptr) {
    SplitKvSchedulePlan plan = plan_split_kv(cfg, seq_len);
    if (!cfg.is_valid() || seq_len == 0u || q == nullptr || k == nullptr || v == nullptr ||
        out == nullptr) {
        return plan;
    }

    if (plan.path == ExecutionPath::UnsplitFallback) {
        flash_decode_single_pass_reference(cfg, seq_len, q, k, v, out);
        return plan;
    }

    SplitKvPartialWorkspace local_ws{};
    SplitKvPartialWorkspace& ws = (ws_out != nullptr) ? *ws_out : local_ws;
    splitkv_phase1_gqa_online_softmax(cfg, plan, q, k, v, ws);
    splitkv_phase2_deterministic_merge(cfg, ws, out);
    return plan;
}

}  // namespace strata::kernels::r22
