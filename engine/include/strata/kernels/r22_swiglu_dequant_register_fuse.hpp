#pragma once

// R22 Lane 07: Register-Resident SwiGLU (silu(gate) * up) + Inline Q8_1 Re-Quantization Fusion
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, 60 CUs, 40 MoE + Shared layers, ROCm 10.2)
// Track A Exact: Delta-KLD = 0.0, bit-exact Q8_1 (d, s, d_f16, s_f16, q_sum, qs[32]) vs 3-pass ref.
//
// Hard Invariants:
//  1. Default-OFF opt-in: SwiGluRegFuseConfig::enabled == false (STRATA_R22_SWIGLU_Q8_REG_FUSE=0).
//  2. Zero `static const ... std::getenv`, zero raw `atoi(getenv)` (no env reads in header).
//  3. Zero DPP `bound_ctrl=false` hazards (device path uses Wave32 __shfl_xor butterfly reduction).
//  4. All structs are strictly `alignas(16)` with compile-time size/alignment static assertions.

#include "strata/common/rdna3_wave32_primitives.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(__HIPCC__)
#define STRATA_R22_HD __host__ __device__
#else
#define STRATA_R22_HD
#endif

namespace strata::kernels::r22 {

using strata::common::kWave32Size;
inline constexpr uint32_t kQ8_1BlockSize = 32u;          // 1:1 with RDNA3 Wave32 lane width
inline constexpr uint32_t kWireBytesPerBlockQ8_1 = 36u;  // 2B d_f16 + 2B s_f16 + 32B qs[32]
inline constexpr uint32_t kDefaultNumMoeLayers = 40u;
inline constexpr uint32_t kDefaultSharedExperts = 1u;
inline constexpr uint32_t kDefaultSharedFfnDim = 512u;
inline constexpr uint32_t kDefaultRoutedTopK = 8u;
inline constexpr uint32_t kDefaultRoutedFfnDim = 512u;
inline constexpr float kQ8_1SymMax = 127.0f;

// Canonical opt-in environment variable name (parsed externally by host config loader; default OFF).
inline constexpr const char* kSwiGluRegFuseEnvVar = "STRATA_R22_SWIGLU_Q8_REG_FUSE";

enum class ExpertRole : uint8_t {
    kSharedExpert = 0,
    kRoutedExpert = 1,
};

enum class SwiGluExecutionPath : uint8_t {
    kUnfusedFallback = 0,
    kRegisterFusedWave32 = 1,
};

// Pure, stateless boolean flag parser for host-side STRATA_R22_SWIGLU_Q8_REG_FUSE wiring.
// Defaults to false for empty, "0", "false", "off", "no", or unrecognized tokens.
[[nodiscard]] constexpr bool parse_opt_in_flag(std::string_view raw) noexcept {
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) {
        raw.remove_prefix(1);
    }
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
        raw.remove_suffix(1);
    }
    if (raw.empty()) {
        return false;
    }
    if (raw == "1") {
        return true;
    }
    auto eq_ci = [](std::string_view a, std::string_view b) noexcept -> bool {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            const unsigned char ca = static_cast<unsigned char>(a[i]);
            const unsigned char cb = static_cast<unsigned char>(b[i]);
            const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32u) : ca;
            const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32u) : cb;
            if (la != lb) {
                return false;
            }
        }
        return true;
    };
    return eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes");
}

// Explicit default-OFF opt-in configuration for Register-Resident SwiGLU + Q8_1 Fusion.
struct alignas(16) SwiGluRegFuseConfig {
    uint32_t num_moe_layers = kDefaultNumMoeLayers;
    uint32_t shared_experts = kDefaultSharedExperts;
    uint32_t shared_ffn_dim = kDefaultSharedFfnDim;
    uint32_t routed_top_k = kDefaultRoutedTopK;
    uint32_t routed_ffn_dim = kDefaultRoutedFfnDim;
    bool enabled = false;           // Hard invariant: default-OFF (STRATA_R22_SWIGLU_Q8_REG_FUSE=0)
    bool fuse_shared_expert = true; // Active only when enabled == true
    bool fuse_routed_moe = true;    // Active only when enabled == true
    bool emit_f16_metadata = true;  // Populate IEEE-754 binary16 d_f16 / s_f16

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return num_moe_layers > 0u &&
               (shared_experts == 0u || (shared_ffn_dim > 0u && (shared_ffn_dim % kQ8_1BlockSize) == 0u)) &&
               (routed_top_k == 0u || (routed_ffn_dim > 0u && (routed_ffn_dim % kQ8_1BlockSize) == 0u)) &&
               (shared_experts > 0u || routed_top_k > 0u);
    }

    [[nodiscard]] constexpr bool should_fuse(ExpertRole role) const noexcept {
        if (!enabled) {
            return false;
        }
        return role == ExpertRole::kSharedExpert ? fuse_shared_expert : fuse_routed_moe;
    }

    [[nodiscard]] static constexpr SwiGluRegFuseConfig from_opt_in_string(std::string_view raw) noexcept {
        SwiGluRegFuseConfig cfg{};
        cfg.enabled = parse_opt_in_flag(raw);
        return cfg;
    }
};

// Strictly 16-byte aligned Q8_1 block matching Strata Wave32 coalesced layout.
struct alignas(16) BlockQ8_1 {
    float d = 0.0f;           // FP32 block scale: amax / 127.0f
    float s = 0.0f;           // FP32 weighted block sum: d * sum(qs)
    uint16_t d_f16 = 0u;      // IEEE-754 binary16 representation of d
    uint16_t s_f16 = 0u;      // IEEE-754 binary16 representation of s
    int32_t q_sum = 0;        // Exact integer sum of qs[0..31]
    int8_t qs[kQ8_1BlockSize] = {};
};

// 16-byte aligned 32-lane Wave32 register-resident input tile (produced directly by gate_proj + up_proj
// epilogue in VGPRs without ever touching global VRAM).
struct alignas(16) SwiGluRegTile32 {
    alignas(16) std::array<float, kWave32Size> gate_vgpr{};
    alignas(16) std::array<float, kWave32Size> up_vgpr{};
};

// Exact launch and global DRAM byte savings accounting across 40 MoE + Shared layers.
struct alignas(16) SwiGluRegFuseAccounting {
    uint64_t total_shared_elements = 0u;
    uint64_t total_routed_elements = 0u;
    uint64_t total_elements = 0u;
    uint64_t total_q8_blocks = 0u;

    uint32_t unfused_launches_per_token = 0u;
    uint32_t fused_launches_per_token = 0u;
    uint32_t eliminated_launches_per_token = 0u;
    uint32_t eliminated_shared_launches = 0u;
    uint32_t eliminated_routed_launches = 0u;

    uint64_t q8_wire_write_bytes = 0u;
    uint64_t q8_aligned_write_bytes = 0u;

    uint64_t unfused_fp32_intermediate_bytes = 0u;
    uint64_t fused_fp32_intermediate_bytes = 0u;
    uint64_t eliminated_fp32_intermediate_bytes = 0u;
    uint64_t eliminated_fp32_shared_bytes = 0u;
    uint64_t eliminated_fp32_routed_bytes = 0u;

    uint64_t unfused_fp16_intermediate_bytes = 0u;
    uint64_t fused_fp16_intermediate_bytes = 0u;
    uint64_t eliminated_fp16_intermediate_bytes = 0u;
    uint64_t eliminated_fp16_shared_bytes = 0u;
    uint64_t eliminated_fp16_routed_bytes = 0u;

    uint64_t unfused_fp32_total_bytes = 0u;
    uint64_t fused_fp32_total_bytes = 0u;
    uint64_t unfused_fp16_total_bytes = 0u;
    uint64_t fused_fp16_total_bytes = 0u;

    [[nodiscard]] static constexpr SwiGluRegFuseAccounting compute(const SwiGluRegFuseConfig& cfg) noexcept {
        SwiGluRegFuseAccounting acc{};
        if (!cfg.is_valid()) {
            return acc;
        }
        const uint64_t layers = cfg.num_moe_layers;
        const uint64_t shared_elems = layers * cfg.shared_experts * cfg.shared_ffn_dim;
        const uint64_t routed_elems = layers * cfg.routed_top_k * cfg.routed_ffn_dim;
        const uint64_t total_elems = shared_elems + routed_elems;
        const uint64_t total_blocks = total_elems / kQ8_1BlockSize;

        acc.total_shared_elements = shared_elems;
        acc.total_routed_elements = routed_elems;
        acc.total_elements = total_elems;
        acc.total_q8_blocks = total_blocks;

        // Per-layer 3-pass baseline per branch (Shared branch + Routed MoE branch):
        //   Pass 1: gate_up_proj -> writes gate[N] + up[N] to VRAM (2 * N * b bytes)
        //   Pass 2: SwiGLU       -> reads gate[N] + up[N], writes swiglu[N] (3 * N * b bytes)
        //   Pass 3: Q8_1 quant   -> reads swiglu[N], writes Q8_1[N/32] (1 * N * b + Q8_1 bytes)
        // Total intermediate activation traffic = 6 * N * b bytes per branch.
        // Fused register-resident path collapses Pass 2 + Pass 3 into Pass 1 epilogue:
        //   Intermediate activation traffic = 0 bytes; launches per branch = 3 -> 1 (-2 per branch).
        const uint32_t shared_branches = (cfg.shared_experts > 0u) ? 1u : 0u;
        const uint32_t routed_branches = (cfg.routed_top_k > 0u) ? 1u : 0u;
        const uint32_t active_branches = shared_branches + routed_branches;

        acc.unfused_launches_per_token = static_cast<uint32_t>(layers * active_branches * 3u);
        acc.eliminated_shared_launches =
            (shared_branches != 0u && cfg.fuse_shared_expert) ? static_cast<uint32_t>(layers * 2u) : 0u;
        acc.eliminated_routed_launches =
            (routed_branches != 0u && cfg.fuse_routed_moe) ? static_cast<uint32_t>(layers * 2u) : 0u;
        acc.eliminated_launches_per_token = acc.eliminated_shared_launches + acc.eliminated_routed_launches;
        acc.fused_launches_per_token = acc.unfused_launches_per_token - acc.eliminated_launches_per_token;

        acc.q8_wire_write_bytes = total_blocks * kWireBytesPerBlockQ8_1;
        acc.q8_aligned_write_bytes = total_blocks * sizeof(BlockQ8_1);

        const uint64_t unfused_shared_fp32 = 6u * shared_elems * 4u;
        const uint64_t unfused_routed_fp32 = 6u * routed_elems * 4u;
        acc.unfused_fp32_intermediate_bytes = unfused_shared_fp32 + unfused_routed_fp32;
        acc.eliminated_fp32_shared_bytes = cfg.fuse_shared_expert ? unfused_shared_fp32 : 0u;
        acc.eliminated_fp32_routed_bytes = cfg.fuse_routed_moe ? unfused_routed_fp32 : 0u;
        acc.eliminated_fp32_intermediate_bytes =
            acc.eliminated_fp32_shared_bytes + acc.eliminated_fp32_routed_bytes;
        acc.fused_fp32_intermediate_bytes =
            acc.unfused_fp32_intermediate_bytes - acc.eliminated_fp32_intermediate_bytes;

        const uint64_t unfused_shared_fp16 = 6u * shared_elems * 2u;
        const uint64_t unfused_routed_fp16 = 6u * routed_elems * 2u;
        acc.unfused_fp16_intermediate_bytes = unfused_shared_fp16 + unfused_routed_fp16;
        acc.eliminated_fp16_shared_bytes = cfg.fuse_shared_expert ? unfused_shared_fp16 : 0u;
        acc.eliminated_fp16_routed_bytes = cfg.fuse_routed_moe ? unfused_routed_fp16 : 0u;
        acc.eliminated_fp16_intermediate_bytes =
            acc.eliminated_fp16_shared_bytes + acc.eliminated_fp16_routed_bytes;
        acc.fused_fp16_intermediate_bytes =
            acc.unfused_fp16_intermediate_bytes - acc.eliminated_fp16_intermediate_bytes;

        acc.unfused_fp32_total_bytes = acc.unfused_fp32_intermediate_bytes + acc.q8_wire_write_bytes;
        acc.fused_fp32_total_bytes = acc.fused_fp32_intermediate_bytes + acc.q8_wire_write_bytes;
        acc.unfused_fp16_total_bytes = acc.unfused_fp16_intermediate_bytes + acc.q8_wire_write_bytes;
        acc.fused_fp16_total_bytes = acc.fused_fp16_intermediate_bytes + acc.q8_wire_write_bytes;

        return acc;
    }
};

struct alignas(16) SwiGluFuseResult {
    SwiGluExecutionPath path = SwiGluExecutionPath::kUnfusedFallback;
    ExpertRole role = ExpertRole::kRoutedExpert;
    uint32_t blocks_processed = 0u;
    uint32_t zero_blocks = 0u;
    uint32_t non_finite_blocks_guarded = 0u;
    uint64_t intermediate_vram_bytes_touched = 0u;
};

static_assert(alignof(SwiGluRegFuseConfig) == 16u, "SwiGluRegFuseConfig must be 16-byte aligned");
static_assert(sizeof(SwiGluRegFuseConfig) % 16u == 0u, "SwiGluRegFuseConfig size must be multiple of 16");
static_assert(SwiGluRegFuseConfig{}.enabled == false, "SwiGluRegFuseConfig must default to OFF");

static_assert(alignof(BlockQ8_1) == 16u, "BlockQ8_1 must be 16-byte aligned");
static_assert(sizeof(BlockQ8_1) == 48u, "BlockQ8_1 must be 48 bytes (3x16B)");
static_assert(sizeof(BlockQ8_1) % 16u == 0u, "BlockQ8_1 stride must preserve 16-byte alignment");

static_assert(alignof(SwiGluRegTile32) == 16u, "SwiGluRegTile32 must be 16-byte aligned");
static_assert(sizeof(SwiGluRegTile32) % 16u == 0u, "SwiGluRegTile32 size must be multiple of 16");
static_assert(offsetof(SwiGluRegTile32, gate_vgpr) % 16u == 0u, "gate_vgpr must be 16-byte aligned");
static_assert(offsetof(SwiGluRegTile32, up_vgpr) % 16u == 0u, "up_vgpr must be 16-byte aligned");

static_assert(alignof(SwiGluRegFuseAccounting) == 16u, "SwiGluRegFuseAccounting must be 16-byte aligned");
static_assert(sizeof(SwiGluRegFuseAccounting) % 16u == 0u, "SwiGluRegFuseAccounting size must be multiple of 16");

static_assert(alignof(SwiGluFuseResult) == 16u, "SwiGluFuseResult must be 16-byte aligned");
static_assert(sizeof(SwiGluFuseResult) % 16u == 0u, "SwiGluFuseResult size must be multiple of 16");

namespace detail {

// Deterministic IEEE-754 binary32 -> binary16 (round-to-nearest-even).
[[nodiscard]] STRATA_R22_HD inline uint16_t fp32_to_fp16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u));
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
        const uint32_t shifted = full_mant >> (shift + 13u);
        const uint32_t remainder = full_mant & ((1u << (shift + 13u)) - 1u);
        const uint32_t halfway = 1u << (shift + 12u);
        uint32_t rounded = shifted;
        if (remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15) << 10u;
    const uint32_t h_mant = mant >> 13u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t res = sign | h_exp | h_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) {
        ++res;
    }
    return static_cast<uint16_t>(res);
}

// Exact SwiGLU element op: silu(gate) * up = (gate / (1 + exp(-gate))) * up.
// Shared between unfused Pass 2 and register-resident Wave32 epilogue for 0-ULP parity.
[[nodiscard]] STRATA_R22_HD inline float silu_mul_f32(float gate, float up) noexcept {
    const float denom = 1.0f + std::exp(-gate);
    const float silu = gate / denom;
    return silu * up;
}

[[nodiscard]] STRATA_R22_HD inline int8_t quantize_unit_to_int8(float norm_x) noexcept {
    const float rounded = std::roundf(norm_x * kQ8_1SymMax);
    const float clamped = std::clamp(rounded, -kQ8_1SymMax, kQ8_1SymMax);
    return static_cast<int8_t>(clamped);
}

// Host simulation of RDNA3 Wave32 5-stage butterfly XOR max-abs reduction (offset = 16, 8, 4, 2, 1).
// Uses non-finite propagation so NaN/+Inf is caught identically across all 32 lanes.
[[nodiscard]] inline float wave32_xor_reduce_max(std::array<float, kWave32Size> lanes) noexcept {
    for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
        std::array<float, kWave32Size> next{};
        for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
            const float a = lanes[lane];
            const float b = lanes[lane ^ offset];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                next[lane] = std::numeric_limits<float>::infinity();
            } else {
                next[lane] = (a >= b) ? a : b;
            }
        }
        lanes = next;
    }
    return lanes[0];
}

// Host simulation of RDNA3 Wave32 5-stage butterfly XOR int32 sum reduction (offset = 16, 8, 4, 2, 1).
[[nodiscard]] inline int32_t wave32_xor_reduce_sum(std::array<int32_t, kWave32Size> lanes) noexcept {
    for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
        std::array<int32_t, kWave32Size> next{};
        for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
            next[lane] = lanes[lane] + lanes[lane ^ offset];
        }
        lanes = next;
    }
    return lanes[0];
}

}  // namespace detail

#if defined(__HIPCC__)
// Device-side RDNA3 gfx1101 Wave32 register-resident SwiGLU + inline Q8_1 packer.
// Uses __shfl_xor(..., offset, 32) across 5 butterfly stages (ZERO DPP bound_ctrl=false hazards).
// Each lane l in [0..31] holds its own gate_val and up_val in VGPRs; lane 0 writes header fields
// and all 32 lanes coalesce-write qs[l] directly to global BlockQ8_1 without touching VRAM for
// gate, up, or swiglu intermediates.
__device__ inline void fuse_swiglu_q8_1_wave32_device(
    float gate_val,
    float up_val,
    BlockQ8_1* __restrict__ out_block,
    bool emit_f16_metadata) noexcept {
    const uint32_t lane = static_cast<uint32_t>(__lane_id());
    const float y = detail::silu_mul_f32(gate_val, up_val);
    float amax = fabsf(y);
    if (!isfinite(amax)) {
        amax = __int_as_float(0x7F800000);  // +Inf sentinel
    }

    // 5-stage Wave32 butterfly XOR max reduction (safe across all lanes, no DPP bound_ctrl=false)
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float peer = __shfl_xor(amax, offset, 32);
        amax = (!isfinite(amax) || !isfinite(peer)) ? __int_as_float(0x7F800000) : fmaxf(amax, peer);
    }

    int8_t q = 0;
    float d = 0.0f;
    if (amax > 0.0f && isfinite(amax)) {
        d = amax / kQ8_1SymMax;
        const float norm_y = y / amax;
        q = detail::quantize_unit_to_int8(norm_y);
    }

    int32_t q_sum = static_cast<int32_t>(q);
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_sum += __shfl_xor(q_sum, offset, 32);
    }

    out_block->qs[lane] = q;
    if (lane == 0u) {
        out_block->d = d;
        out_block->q_sum = q_sum;
        out_block->s = d * static_cast<float>(q_sum);
        if (emit_f16_metadata) {
            out_block->d_f16 = detail::fp32_to_fp16(out_block->d);
            out_block->s_f16 = detail::fp32_to_fp16(out_block->s);
        } else {
            out_block->d_f16 = 0u;
            out_block->s_f16 = 0u;
        }
    }
}
#endif

// Register-resident Wave32 32-element block fusion (host-executable exact model of the gfx1101
// Wave32 epilogue). Intermediate `swiglu` values never leave the 32-lane VGPR array.
[[nodiscard]] inline BlockQ8_1 fuse_swiglu_to_q8_1_wave32(
    const SwiGluRegTile32& reg_tile,
    bool emit_f16_metadata = true,
    bool* out_is_zero = nullptr,
    bool* out_non_finite_guarded = nullptr) noexcept {
    BlockQ8_1 block{};
    std::array<float, kWave32Size> y_vgpr{};
    std::array<float, kWave32Size> abs_vgpr{};

    for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
        const float y = detail::silu_mul_f32(reg_tile.gate_vgpr[lane], reg_tile.up_vgpr[lane]);
        y_vgpr[lane] = y;
        abs_vgpr[lane] = std::isfinite(y) ? std::fabs(y) : std::numeric_limits<float>::infinity();
    }

    const float amax = detail::wave32_xor_reduce_max(abs_vgpr);
    if (!std::isfinite(amax)) {
        if (out_non_finite_guarded != nullptr) {
            *out_non_finite_guarded = true;
        }
        return block;
    }
    if (amax == 0.0f) {
        if (out_is_zero != nullptr) {
            *out_is_zero = true;
        }
        return block;
    }

    const float d = amax / kQ8_1SymMax;
    std::array<int32_t, kWave32Size> q_vgpr{};
    for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
        const float norm_y = y_vgpr[lane] / amax;
        const int8_t q = detail::quantize_unit_to_int8(norm_y);
        block.qs[lane] = q;
        q_vgpr[lane] = static_cast<int32_t>(q);
    }

    const int32_t q_sum = detail::wave32_xor_reduce_sum(q_vgpr);
    block.d = d;
    block.q_sum = q_sum;
    block.s = d * static_cast<float>(q_sum);
    if (emit_f16_metadata) {
        block.d_f16 = detail::fp32_to_fp16(block.d);
        block.s_f16 = detail::fp32_to_fp16(block.s);
    }
    return block;
}

// Explicit unfused 3-pass reference baseline:
//   Pass 1: gate_proj + up_proj materialize `gate_vram` and `up_vram` in global VRAM.
//   Pass 2: SwiGLU kernel reads `gate_vram` and `up_vram`, writes `swiglu_vram`.
//   Pass 3: Q8_1 quantization kernel reads `swiglu_vram`, packs `q8_out`.
inline SwiGluFuseResult unfused_reference_3pass(
    std::span<const float> gate_in,
    std::span<const float> up_in,
    std::span<BlockQ8_1> q8_out,
    ExpertRole role,
    bool emit_f16_metadata = true) {
    SwiGluFuseResult res{};
    res.path = SwiGluExecutionPath::kUnfusedFallback;
    res.role = role;

    const size_t n = gate_in.size();
    if (n == 0u || n != up_in.size() || (n % kQ8_1BlockSize) != 0u) {
        return res;
    }
    const size_t num_blocks = n / kQ8_1BlockSize;
    if (q8_out.size() < num_blocks) {
        return res;
    }

    // Pass 1: Materialize gate & up buffers to simulated global VRAM.
    std::vector<float> gate_vram(gate_in.begin(), gate_in.end());
    std::vector<float> up_vram(up_in.begin(), up_in.end());

    // Pass 2: Separate SwiGLU kernel reading gate_vram + up_vram, writing swiglu_vram.
    std::vector<float> swiglu_vram(n, 0.0f);
    for (size_t i = 0u; i < n; ++i) {
        swiglu_vram[i] = detail::silu_mul_f32(gate_vram[i], up_vram[i]);
    }

    // Pass 3: Separate Q8_1 quantization kernel reading swiglu_vram, writing BlockQ8_1.
    for (size_t b = 0u; b < num_blocks; ++b) {
        const size_t base = b * kQ8_1BlockSize;
        BlockQ8_1 blk{};
        float amax = 0.0f;
        bool non_finite = false;
        for (uint32_t lane = 0u; lane < kQ8_1BlockSize; ++lane) {
            const float y = swiglu_vram[base + lane];
            if (!std::isfinite(y)) {
                non_finite = true;
                break;
            }
            const float ay = std::fabs(y);
            if (ay > amax) {
                amax = ay;
            }
        }

        if (non_finite) {
            ++res.non_finite_blocks_guarded;
            q8_out[b] = blk;
            continue;
        }
        if (amax == 0.0f) {
            ++res.zero_blocks;
            q8_out[b] = blk;
            continue;
        }

        const float d = amax / kQ8_1SymMax;
        int32_t q_sum = 0;
        for (uint32_t lane = 0u; lane < kQ8_1BlockSize; ++lane) {
            const float norm_y = swiglu_vram[base + lane] / amax;
            const int8_t q = detail::quantize_unit_to_int8(norm_y);
            blk.qs[lane] = q;
            q_sum += static_cast<int32_t>(q);
        }
        blk.d = d;
        blk.q_sum = q_sum;
        blk.s = d * static_cast<float>(q_sum);
        if (emit_f16_metadata) {
            blk.d_f16 = detail::fp32_to_fp16(blk.d);
            blk.s_f16 = detail::fp32_to_fp16(blk.s);
        }
        q8_out[b] = blk;
    }

    res.blocks_processed = static_cast<uint32_t>(num_blocks);
    // 6 intermediate FP32 passes: write gate, write up, read gate, read up, write swiglu, read swiglu
    res.intermediate_vram_bytes_touched = static_cast<uint64_t>(n) * 6u * sizeof(float);
    return res;
}

// Top-level dispatcher for both Shared Experts and Routed MoE (`down_proj` input preparation).
// Enforces default-OFF opt-in: when `cfg.should_fuse(role)` is false, falls back to the unfused 3-pass.
inline SwiGluFuseResult prepare_down_proj_q8_1(
    const SwiGluRegFuseConfig& cfg,
    ExpertRole role,
    std::span<const float> gate_in,
    std::span<const float> up_in,
    std::span<BlockQ8_1> q8_out) {
    if (!cfg.should_fuse(role)) {
        return unfused_reference_3pass(gate_in, up_in, q8_out, role, cfg.emit_f16_metadata);
    }

    SwiGluFuseResult res{};
    res.path = SwiGluExecutionPath::kRegisterFusedWave32;
    res.role = role;

    const size_t n = gate_in.size();
    if (n == 0u || n != up_in.size() || (n % kQ8_1BlockSize) != 0u) {
        return res;
    }
    const size_t num_blocks = n / kQ8_1BlockSize;
    if (q8_out.size() < num_blocks) {
        return res;
    }

    for (size_t b = 0u; b < num_blocks; ++b) {
        const size_t base = b * kQ8_1BlockSize;
        SwiGluRegTile32 reg_tile{};
        for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
            reg_tile.gate_vgpr[lane] = gate_in[base + lane];
            reg_tile.up_vgpr[lane] = up_in[base + lane];
        }
        bool is_zero = false;
        bool non_finite = false;
        q8_out[b] = fuse_swiglu_to_q8_1_wave32(reg_tile, cfg.emit_f16_metadata, &is_zero, &non_finite);
        if (is_zero) {
            ++res.zero_blocks;
        }
        if (non_finite) {
            ++res.non_finite_blocks_guarded;
        }
    }

    res.blocks_processed = static_cast<uint32_t>(num_blocks);
    res.intermediate_vram_bytes_touched = 0u;  // Zero global VRAM traffic for intermediate FFN activations
    return res;
}

// Bit-exact comparison helper for Track A Delta-KLD = 0.0 verification.
[[nodiscard]] inline bool blocks_bit_exact_equal(const BlockQ8_1& a, const BlockQ8_1& b) noexcept {
    if (std::bit_cast<uint32_t>(a.d) != std::bit_cast<uint32_t>(b.d)) {
        return false;
    }
    if (std::bit_cast<uint32_t>(a.s) != std::bit_cast<uint32_t>(b.s)) {
        return false;
    }
    if (a.d_f16 != b.d_f16 || a.s_f16 != b.s_f16 || a.q_sum != b.q_sum) {
        return false;
    }
    for (uint32_t i = 0u; i < kQ8_1BlockSize; ++i) {
        if (a.qs[i] != b.qs[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace strata::kernels::r22
