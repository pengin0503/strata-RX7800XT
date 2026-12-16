#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strata::kernels::r21 {

// R21 Lane 04: Shared Q8_1 Activation Reuse + Single-Pass FP32 L2-Norm Fusion
// Target: RX 7800 XT (gfx1101, Wave32, 40 layers, ROCm 10.2)
// Track A Exact (Delta-KLD = 0.0), Pillars #1, #7, #8.
//
// Invariants:
//  1. Explicit default-OFF configuration (SharedQ8ActConfig::enabled == false).
//  2. BlockQ8_1 is strictly alignas(16) with sizeof(BlockQ8_1) % 16 == 0.
//  3. Zero environment variable reads (no getenv / std::getenv).
//  4. Zero unchecked DPP flags or target-unsafe inline assembly.

inline constexpr uint32_t kQ8_1BlockSize = 32;  // Matches RDNA3 Wave32 lane width
inline constexpr uint32_t kDefaultHiddenDim = 2048;
inline constexpr uint32_t kDefaultNumLayers = 40;
inline constexpr uint32_t kWireBytesPerBlockQ8_1 = 36;  // 2B d_f16 + 2B s_f16 + 32B qs

enum class NormSiteKind : uint8_t {
    kAttnPreNorm = 0,   // Siblings: Q, K, V, Indexer
    kFfnPreNorm = 1,    // Siblings: Gate, Up, Shared Expert, Router
    kFinalNorm = 2,     // Siblings: Target Head Q8_1 + R20 L02 Pruner ||x||_2
};

// Explicit default-OFF runtime configuration. No hidden global state or env reads.
struct SharedQ8ActConfig {
    bool enabled = false;             // Default-OFF invariant
    bool fuse_l2_norm = true;         // Compute exact FP32 ||x||_2 in the same pass
    bool emit_f16_metadata = true;    // Populate IEEE-754 binary16 d_f16/s_f16
    uint32_t hidden_dim = kDefaultHiddenDim;
    uint32_t wave_size = kQ8_1BlockSize;
};

// Strictly 16-byte aligned Q8_1 block for coalesced Wave32 global/LDS access.
struct alignas(16) BlockQ8_1 {
    float d = 0.0f;           // FP32 block scale: amax / 127.0f
    float s = 0.0f;           // FP32 weighted block sum: d * sum(qs)
    uint16_t d_f16 = 0;       // IEEE-754 binary16 representation of d
    uint16_t s_f16 = 0;       // IEEE-754 binary16 representation of s
    int32_t q_sum = 0;        // Exact integer sum of qs[0..31]
    int8_t qs[kQ8_1BlockSize] = {};
};

static_assert(alignof(BlockQ8_1) == 16, "BlockQ8_1 must be 16-byte aligned");
static_assert(sizeof(BlockQ8_1) == 48, "BlockQ8_1 must be 48 bytes (3x16B)");
static_assert((sizeof(BlockQ8_1) % 16) == 0, "BlockQ8_1 stride must preserve 16-byte alignment");
static_assert(SharedQ8ActConfig{}.enabled == false, "SharedQ8ActConfig must default to OFF");

namespace detail {

// Deterministic IEEE-754 binary32 -> binary16 (round-to-nearest-even).
[[nodiscard]] inline uint16_t fp32_to_fp16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (unbiased < -14) {
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased);
        const uint32_t full_mant = 0x00800000u | mant;
        const uint32_t shifted = full_mant >> (shift + 13);
        const uint32_t remainder = full_mant & ((1u << (shift + 13)) - 1u);
        const uint32_t halfway = 1u << (shift + 12);
        uint32_t rounded = shifted;
        if (remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15) << 10;
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t res = sign | h_exp | h_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) {
        ++res;
    }
    return static_cast<uint16_t>(res);
}

// Deterministic IEEE-754 binary16 -> binary32.
[[nodiscard]] inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
            out = sign | f_exp | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = (exp + 112u) << 23;
        out = sign | f_exp | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

[[nodiscard]] inline int8_t quantize_unit_to_int8(float norm_x) noexcept {
    const float rounded = std::roundf(norm_x * 127.0f);
    const float clamped = std::clamp(rounded, -127.0f, 127.0f);
    return static_cast<int8_t>(clamped);
}

// Per-block (32-lane Wave32) quantization + exact local L2 norm-squared helper.
// Normalizing each lane by block_amax via (xi / amax) keeps values in [-1, 1] across the
// full binary32 dynamic range (subnormal denorm_min through FLT_MAX) without overflow or underflow.
struct BlockQuantResult {
    BlockQ8_1 block{};
    float block_amax = 0.0f;
    float block_scaled_sum_sq = 0.0f;  // sum((x_i / block_amax)^2) if block_amax > 0
};

[[nodiscard]] inline BlockQuantResult quantize_block32(
    const float* x_block,
    bool emit_f16_metadata) noexcept {
    BlockQuantResult res{};

    float amax = 0.0f;
    for (uint32_t i = 0; i < kQ8_1BlockSize; ++i) {
        const float ax = std::fabs(x_block[i]);
        if (ax > amax) {
            amax = ax;
        }
    }
    res.block_amax = amax;

    if (amax == 0.0f || !std::isfinite(amax)) {
        res.block.d = 0.0f;
        res.block.s = 0.0f;
        res.block.d_f16 = 0;
        res.block.s_f16 = 0;
        res.block.q_sum = 0;
        return res;
    }

    const float d = amax / 127.0f;
    int32_t q_sum = 0;
    float scaled_sum_sq = 0.0f;
    for (uint32_t i = 0; i < kQ8_1BlockSize; ++i) {
        const float norm_x = x_block[i] / amax;
        const int8_t q = quantize_unit_to_int8(norm_x);
        res.block.qs[i] = q;
        q_sum += static_cast<int32_t>(q);
        scaled_sum_sq += norm_x * norm_x;
    }

    res.block.d = d;
    res.block.q_sum = q_sum;
    res.block.s = d * static_cast<float>(q_sum);
    if (emit_f16_metadata) {
        res.block.d_f16 = fp32_to_fp16(res.block.d);
        res.block.s_f16 = fp32_to_fp16(res.block.s);
    }
    res.block_scaled_sum_sq = scaled_sum_sq;
    return res;
}

// Combine per-block scale-normalized squared norms into exact FP32 ||x||_2 without
// intermediate overflow (saturated inputs) or underflow (subnormal inputs).
struct NormAccumulator {
    float global_amax = 0.0f;
    float global_scaled_sum_sq = 0.0f;

    inline void add_block(float block_amax, float block_scaled_sum_sq) noexcept {
        if (block_amax <= 0.0f || block_scaled_sum_sq <= 0.0f) {
            return;
        }
        if (global_amax == 0.0f) {
            global_amax = block_amax;
            global_scaled_sum_sq = block_scaled_sum_sq;
            return;
        }
        if (block_amax > global_amax) {
            const float ratio = global_amax / block_amax;
            global_scaled_sum_sq = global_scaled_sum_sq * (ratio * ratio) + block_scaled_sum_sq;
            global_amax = block_amax;
        } else {
            const float ratio = block_amax / global_amax;
            global_scaled_sum_sq += block_scaled_sum_sq * (ratio * ratio);
        }
    }

    [[nodiscard]] inline float l2_norm() const noexcept {
        if (global_amax == 0.0f) {
            return 0.0f;
        }
        return global_amax * std::sqrt(global_scaled_sum_sq);
    }

    [[nodiscard]] inline float l2_norm_sq() const noexcept {
        if (global_amax == 0.0f) {
            return 0.0f;
        }
        const float n = l2_norm();
        return n * n;
    }
};

}  // namespace detail

// Immutable payload published once per norm site and shared across all sibling projections.
struct SharedQ8ActPayload {
    uint64_t generation_id = 0;
    uint32_t layer_index = 0;
    NormSiteKind site_kind = NormSiteKind::kAttnPreNorm;
    uint32_t num_elements = 0;
    uint32_t input_elem_bytes = 4;  // 2 for FP16, 4 for FP32
    float l2_norm = 0.0f;
    float l2_norm_sq = 0.0f;
    bool reused_path = false;
    std::vector<BlockQ8_1> blocks;

    [[nodiscard]] std::span<const BlockQ8_1> block_span() const noexcept {
        return std::span<const BlockQ8_1>(blocks.data(), blocks.size());
    }
};

// Lightweight immutable handle handed to sibling projections (Q/K/V/Indexer, Gate/Up/Shared/Router, TargetHead/Pruner).
class SharedQ8ActHandle {
public:
    SharedQ8ActHandle() = default;
    explicit SharedQ8ActHandle(std::shared_ptr<const SharedQ8ActPayload> payload) noexcept
        : payload_(std::move(payload)) {}

    [[nodiscard]] bool valid() const noexcept { return payload_ != nullptr; }
    [[nodiscard]] uint64_t generation_id() const noexcept { return payload_ ? payload_->generation_id : 0; }
    [[nodiscard]] uint32_t layer_index() const noexcept { return payload_ ? payload_->layer_index : 0; }
    [[nodiscard]] NormSiteKind site_kind() const noexcept {
        return payload_ ? payload_->site_kind : NormSiteKind::kAttnPreNorm;
    }
    [[nodiscard]] uint32_t num_elements() const noexcept { return payload_ ? payload_->num_elements : 0; }
    [[nodiscard]] uint32_t num_blocks() const noexcept {
        return payload_ ? static_cast<uint32_t>(payload_->blocks.size()) : 0;
    }
    [[nodiscard]] float l2_norm() const noexcept { return payload_ ? payload_->l2_norm : 0.0f; }
    [[nodiscard]] float l2_norm_sq() const noexcept { return payload_ ? payload_->l2_norm_sq : 0.0f; }
    [[nodiscard]] bool reused_path() const noexcept { return payload_ && payload_->reused_path; }
    [[nodiscard]] std::span<const BlockQ8_1> blocks() const noexcept {
        return payload_ ? payload_->block_span() : std::span<const BlockQ8_1>{};
    }
    [[nodiscard]] const SharedQ8ActPayload* raw_ptr() const noexcept { return payload_.get(); }

private:
    std::shared_ptr<const SharedQ8ActPayload> payload_;
};

// Static architectural accounting for 40-layer Strata-RX7800XT decode step.
struct ReuseAccountingConfig {
    uint32_t num_layers = kDefaultNumLayers;  // 40 layers
    uint32_t hidden_dim = kDefaultHiddenDim;  // N = 2048
    uint32_t attn_sibling_fanout = 4;         // Q, K, V, Indexer
    uint32_t ffn_sibling_fanout = 4;          // Gate, Up, Shared Expert, Router
    uint32_t final_norm_consumers = 2;        // Target Head Q8_1 + R20 L02 Pruner ||x||_2
};

struct ReuseAccountingReport {
    uint32_t layer_norm_sites = 0;            // 80 (40 attn + 40 ffn)
    uint32_t total_norm_sites = 0;            // 81 (+1 final norm)
    uint32_t baseline_launches = 0;           // 322
    uint32_t optimized_launches = 0;          // 81
    uint32_t eliminated_launches = 0;         // 241
    uint32_t baseline_act_reads = 0;          // 322
    uint32_t optimized_act_reads = 0;         // 81
    uint32_t eliminated_act_reads = 0;        // 241
    uint64_t fp16_read_bytes_saved = 0;       // 241 * 4096 = 987,136 B
    uint64_t fp32_read_bytes_saved = 0;       // 241 * 8192 = 1,974,272 B
    uint64_t q8_wire_write_bytes_saved = 0;   // 240 * 2304 = 552,960 B (240 redundant Q8_1 writes)
    double launch_reduction_pct = 0.0;        // 74.84%
};

[[nodiscard]] constexpr ReuseAccountingReport compute_reuse_accounting(
    const ReuseAccountingConfig& cfg = {}) noexcept {
    ReuseAccountingReport r{};
    r.layer_norm_sites = cfg.num_layers * 2u;
    r.total_norm_sites = r.layer_norm_sites + (cfg.final_norm_consumers > 0u ? 1u : 0u);

    const uint32_t attn_base = cfg.num_layers * cfg.attn_sibling_fanout;
    const uint32_t ffn_base = cfg.num_layers * cfg.ffn_sibling_fanout;
    const uint32_t final_base = cfg.final_norm_consumers;

    r.baseline_launches = attn_base + ffn_base + final_base;
    r.optimized_launches = r.total_norm_sites;
    r.eliminated_launches =
        (r.baseline_launches > r.optimized_launches) ? (r.baseline_launches - r.optimized_launches) : 0u;

    r.baseline_act_reads = r.baseline_launches;
    r.optimized_act_reads = r.optimized_launches;
    r.eliminated_act_reads = r.eliminated_launches;

    const uint64_t fp16_vec_bytes = static_cast<uint64_t>(cfg.hidden_dim) * 2ull;
    const uint64_t fp32_vec_bytes = static_cast<uint64_t>(cfg.hidden_dim) * 4ull;
    r.fp16_read_bytes_saved = static_cast<uint64_t>(r.eliminated_act_reads) * fp16_vec_bytes;
    r.fp32_read_bytes_saved = static_cast<uint64_t>(r.eliminated_act_reads) * fp32_vec_bytes;

    // Layer sites eliminate (fanout - 1) redundant Q8_1 buffer writes per site;
    // Final norm eliminates a read-only L2 norm scan (1 launch + 1 read, 0 Q8_1 writes).
    const uint32_t eliminated_q8_writes =
        cfg.num_layers * ((cfg.attn_sibling_fanout > 0u ? cfg.attn_sibling_fanout - 1u : 0u) +
                          (cfg.ffn_sibling_fanout > 0u ? cfg.ffn_sibling_fanout - 1u : 0u));
    const uint64_t q8_wire_bytes_per_vec =
        static_cast<uint64_t>(cfg.hidden_dim / kQ8_1BlockSize) * kWireBytesPerBlockQ8_1;
    r.q8_wire_write_bytes_saved = static_cast<uint64_t>(eliminated_q8_writes) * q8_wire_bytes_per_vec;

    r.launch_reduction_pct =
        (r.baseline_launches > 0u)
            ? (100.0 * static_cast<double>(r.eliminated_launches) / static_cast<double>(r.baseline_launches))
            : 0.0;
    return r;
}

// Live execution telemetry tracked by SharedQ8ActQuantizer.
struct ReuseTelemetry {
    uint64_t quantize_launches = 0;
    uint64_t sibling_consumptions = 0;
    uint64_t eliminated_launches = 0;
    uint64_t eliminated_act_reads = 0;
    uint64_t global_act_read_bytes = 0;
    uint64_t saved_global_act_read_bytes = 0;
    uint64_t saved_q8_wire_write_bytes = 0;
};

class SharedQ8ActQuantizer {
public:
    explicit SharedQ8ActQuantizer(SharedQ8ActConfig config = {}) noexcept
        : config_(config) {}

    [[nodiscard]] const SharedQ8ActConfig& config() const noexcept { return config_; }
    [[nodiscard]] const ReuseTelemetry& telemetry() const noexcept { return telemetry_; }

    void reset_telemetry() noexcept { telemetry_ = {}; }

    // Single-pass FP32 -> Q8_1 + FP32 ||x||_2 quantization, publishing an immutable shared handle.
    [[nodiscard]] SharedQ8ActHandle quantize_fp32(
        std::span<const float> x_norm,
        uint32_t layer_index,
        NormSiteKind site_kind) {
        validate_input_size(x_norm.size());
        const uint32_t num_blocks = static_cast<uint32_t>(x_norm.size() / kQ8_1BlockSize);

        auto payload = std::make_shared<SharedQ8ActPayload>();
        payload->generation_id = ++next_generation_id_;
        payload->layer_index = layer_index;
        payload->site_kind = site_kind;
        payload->num_elements = static_cast<uint32_t>(x_norm.size());
        payload->input_elem_bytes = sizeof(float);
        payload->reused_path = config_.enabled;
        payload->blocks.resize(num_blocks);

        detail::NormAccumulator norm_acc{};
        for (uint32_t b = 0; b < num_blocks; ++b) {
            const float* block_ptr = x_norm.data() + static_cast<size_t>(b) * kQ8_1BlockSize;
            const auto res = detail::quantize_block32(block_ptr, config_.emit_f16_metadata);
            payload->blocks[b] = res.block;
            if (config_.fuse_l2_norm) {
                norm_acc.add_block(res.block_amax, res.block_scaled_sum_sq);
            }
        }

        if (config_.fuse_l2_norm) {
            payload->l2_norm = norm_acc.l2_norm();
            payload->l2_norm_sq = norm_acc.l2_norm_sq();
        }

        telemetry_.quantize_launches += 1;
        telemetry_.global_act_read_bytes += static_cast<uint64_t>(x_norm.size()) * sizeof(float);
        return SharedQ8ActHandle(std::move(payload));
    }

    // Single-pass FP16 (IEEE-754 binary16) -> Q8_1 + FP32 ||x||_2 quantization.
    [[nodiscard]] SharedQ8ActHandle quantize_fp16(
        std::span<const uint16_t> x_norm_f16,
        uint32_t layer_index,
        NormSiteKind site_kind) {
        validate_input_size(x_norm_f16.size());
        const uint32_t num_blocks = static_cast<uint32_t>(x_norm_f16.size() / kQ8_1BlockSize);

        auto payload = std::make_shared<SharedQ8ActPayload>();
        payload->generation_id = ++next_generation_id_;
        payload->layer_index = layer_index;
        payload->site_kind = site_kind;
        payload->num_elements = static_cast<uint32_t>(x_norm_f16.size());
        payload->input_elem_bytes = sizeof(uint16_t);
        payload->reused_path = config_.enabled;
        payload->blocks.resize(num_blocks);

        alignas(16) std::array<float, kQ8_1BlockSize> tmp_block{};
        detail::NormAccumulator norm_acc{};
        for (uint32_t b = 0; b < num_blocks; ++b) {
            const uint16_t* block_ptr = x_norm_f16.data() + static_cast<size_t>(b) * kQ8_1BlockSize;
            for (uint32_t i = 0; i < kQ8_1BlockSize; ++i) {
                tmp_block[i] = detail::fp16_to_fp32(block_ptr[i]);
            }
            const auto res = detail::quantize_block32(tmp_block.data(), config_.emit_f16_metadata);
            payload->blocks[b] = res.block;
            if (config_.fuse_l2_norm) {
                norm_acc.add_block(res.block_amax, res.block_scaled_sum_sq);
            }
        }

        if (config_.fuse_l2_norm) {
            payload->l2_norm = norm_acc.l2_norm();
            payload->l2_norm_sq = norm_acc.l2_norm_sq();
        }

        telemetry_.quantize_launches += 1;
        telemetry_.global_act_read_bytes += static_cast<uint64_t>(x_norm_f16.size()) * sizeof(uint16_t);
        return SharedQ8ActHandle(std::move(payload));
    }

    // Consume an already-published shared handle on a sibling projection without re-quantizing
    // or re-reading x_norm. For the first consumer (is_primary_consumer = true), no launch is
    // counted as eliminated; for each additional sibling (is_primary_consumer = false),
    // records 1 eliminated launch and 1 eliminated activation vector read (and Q8_1 write if
    // is_q8_consumer == true).
    [[nodiscard]] const SharedQ8ActHandle& consume_sibling(
        const SharedQ8ActHandle& handle,
        bool is_primary_consumer,
        bool is_q8_consumer = true) {
        if (!handle.valid()) {
            throw std::invalid_argument("SharedQ8ActQuantizer::consume_sibling: invalid handle");
        }
        telemetry_.sibling_consumptions += 1;
        if (!is_primary_consumer && config_.enabled && handle.reused_path()) {
            const auto* p = handle.raw_ptr();
            telemetry_.eliminated_launches += 1;
            telemetry_.eliminated_act_reads += 1;
            telemetry_.saved_global_act_read_bytes +=
                static_cast<uint64_t>(p->num_elements) * static_cast<uint64_t>(p->input_elem_bytes);
            if (is_q8_consumer) {
                telemetry_.saved_q8_wire_write_bytes +=
                    static_cast<uint64_t>(p->blocks.size()) * kWireBytesPerBlockQ8_1;
            }
        }
        return handle;
    }

    // Independent per-projection reference path (used when config_.enabled == false or for A/B verification).
    [[nodiscard]] static SharedQ8ActHandle quantize_independent_fp32(
        std::span<const float> x_norm,
        uint32_t layer_index,
        NormSiteKind site_kind,
        bool emit_f16_metadata = true) {
        SharedQ8ActConfig ref_cfg{};
        ref_cfg.enabled = false;
        ref_cfg.fuse_l2_norm = true;
        ref_cfg.emit_f16_metadata = emit_f16_metadata;
        ref_cfg.hidden_dim = static_cast<uint32_t>(x_norm.size());
        SharedQ8ActQuantizer ref_q(ref_cfg);
        return ref_q.quantize_fp32(x_norm, layer_index, site_kind);
    }

    [[nodiscard]] static SharedQ8ActHandle quantize_independent_fp16(
        std::span<const uint16_t> x_norm_f16,
        uint32_t layer_index,
        NormSiteKind site_kind,
        bool emit_f16_metadata = true) {
        SharedQ8ActConfig ref_cfg{};
        ref_cfg.enabled = false;
        ref_cfg.fuse_l2_norm = true;
        ref_cfg.emit_f16_metadata = emit_f16_metadata;
        ref_cfg.hidden_dim = static_cast<uint32_t>(x_norm_f16.size());
        SharedQ8ActQuantizer ref_q(ref_cfg);
        return ref_q.quantize_fp16(x_norm_f16, layer_index, site_kind);
    }

private:
    void validate_input_size(size_t n) const {
        if (n == 0 || (n % kQ8_1BlockSize) != 0) {
            throw std::invalid_argument(
                "SharedQ8ActQuantizer: input length must be a positive multiple of 32");
        }
        if (config_.wave_size != kQ8_1BlockSize) {
            throw std::invalid_argument(
                "SharedQ8ActQuantizer: wave_size must be 32 for gfx1101 Wave32");
        }
    }

    SharedQ8ActConfig config_{};
    ReuseTelemetry telemetry_{};
    uint64_t next_generation_id_ = 0;
};

}  // namespace strata::kernels::r21
