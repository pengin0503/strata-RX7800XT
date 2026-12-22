#pragma once

// Clean-room RDNA3 (gfx1101: Wave32, 60 CUs, 16 GiB VRAM, 64 KiB LDS/CU,
// 64 MiB MALL, <=64 VGPRs/thread) & Zen 5 (Ryzen 7 9700X: 8C/16T, 48 KiB L1D,
// 1 MiB L2/core, 32 MiB L3, AVX-512 VPDPBUSD/VPDPWSSD only — NO VPDPBSSD,
// 32 GiB DDR5-5600, 0-SSD swap=0) adaptation primitives (Wave 4).
//
// Pinned clean-room upstream references (2025-2026):
//   - pytorch/ao              @ 3e2683f61744f8de603b58414ce5ef837eb593d9
//   - bitsandbytes            @ 43bbf8bdef94f0120dba1a7180fd4baa9e077f04
//   - ikawrakow/ik_llama.cpp  @ ce8b921a363e6b7243bba7800b4185cd7338488d
//   - microsoft/BitNet        @ 0b341e582afbf9e1011f24744b554c96a3477eb5
//   - kvcache-ai/Mooncake     @ a60091c9bf1ac397e0460c08206284f579566d5f
//   - ai-dynamo/dynamo        @ d1b1207e56e17c60bafc01d1ba21f0b673228ca6
//   - triton-lang/triton      @ 44df0c849d3384fc59c52c50bdbb05900ea42e41
//   - facebookresearch/xformers @ 25217ff933c4d6d29dcc4e26d487ab8e1c327fc1
//   - ollama/ollama           @ 587e5b47c83ac2a273595f3040d0cac7b8e4f475
//   - ggml-org/llama.cpp      @ 2d190d496646f71c1d61ed21c9dde2ed40d8766b

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_W4_HD __host__ __device__
#else
#define STRATA_W4_HD
#endif

namespace strata::gfx1101::ext_wave4 {

// ============================================================================
// Hardware Constants (RX 7800 XT gfx1101 + Ryzen 7 9700X Zen 5, 0-SSD)
// ============================================================================
inline constexpr uint32_t kWaveSize                  = 32u;
inline constexpr uint32_t kNumCUs                    = 60u;
inline constexpr uint32_t kLdsBytesPerCU             = 64u * 1024u;
inline constexpr uint32_t kLdsBanks                  = 32u;
inline constexpr uint32_t kLdsBankBytes              = 4u;
inline constexpr uint32_t kLdsBandwidthPerCycle      = kLdsBanks * kLdsBankBytes; // 128 B/cyc
inline constexpr uint32_t kMaxVgprsPerThread         = 64u;
inline constexpr uint64_t kMallBytes                 = 64ull * 1024ull * 1024ull;
inline constexpr uint64_t kVramBytes                 = 16ull * 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kHostRamBytes              = 32ull * 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kOsHeadroomSwapZeroBytes   = 2ull * 1024ull * 1024ull * 1024ull;
inline constexpr uint32_t kZen5L1dBytes              = 48u * 1024u;
inline constexpr uint32_t kZen5L2Bytes               = 1024u * 1024u;
inline constexpr uint32_t kZen5L3Bytes               = 32u * 1024u * 1024u;
inline constexpr bool     kZen5HasVpdpbusd           = true;
inline constexpr bool     kZen5HasVpdpbssd           = false;
inline constexpr bool     kSupportsAsyncLds          = false;
inline constexpr bool     kSupportsBlockPingpong     = false;
inline constexpr bool     kSupportsInThreadTranspose = true;
inline constexpr uint32_t kDp4aMaxBatch              = 64u;
inline constexpr uint32_t kGfx1101ArchId             = 0x1001101u;

// ============================================================================
// Track 6: TorchAO + bitsandbytes (MXFP4 E2M1 / E8M0 / Nibble / Resonance / Zen5)
// ============================================================================

// Branchless FTZ-immune MXFP4 E2M1 -> FP32 decode (code4 in [0, 15]).
// Subnormal mag==1 maps directly to 0x3F000000u (+0.5f) so FTZ mode cannot flush it.
STRATA_W4_HD inline float mxfp4_e2m1_to_f32_branchless(uint32_t code4) noexcept {
    const uint32_t sign = (code4 & 0x8u) << 28;
    const uint32_t mag  = code4 & 0x7u;
    uint32_t bits = 0u;
    if (mag == 0u) {
        bits = sign;
    } else if (mag == 1u) {
        bits = sign | 0x3F000000u; // +/- 0.5f (FTZ-immune)
    } else {
        // mag in [2..7]: exp_e2 in [1..3], mant_m1 in [0..1]
        // FP32 exponent = (exp_e2 - 1) + 127 = exp_e2 + 126
        const uint32_t exp_e2  = mag >> 1;
        const uint32_t mant_m1 = mag & 0x1u;
        bits = sign | ((exp_e2 + 126u) << 23) | (mant_m1 << 22);
    }
    return std::bit_cast<float>(bits);
}

// OCP MX E8M0 shared exponent -> FP32 scale (0 -> 2^-127, 255 -> qNaN).
STRATA_W4_HD inline float e8m0_to_f32(uint8_t e8m0) noexcept {
    if (e8m0 == 0u) {
        return std::bit_cast<float>(0x00400000u); // 2^-127
    }
    if (e8m0 == 255u) {
        return std::bit_cast<float>(0x7FC00000u); // quiet NaN
    }
    return std::bit_cast<float>(static_cast<uint32_t>(e8m0) << 23);
}

// Reciprocal of OCP MX E8M0 scale: 2^-(e8m0 - 127) = 2^(254 - e8m0 - 127).
STRATA_W4_HD inline float e8m0_to_rcp_f32(uint8_t e8m0) noexcept {
    if (e8m0 == 255u) {
        return std::bit_cast<float>(0x7FC00000u); // qNaN
    }
    if (e8m0 == 0u) {
        return std::bit_cast<float>(0x7F000000u); // 2^127
    }
    const uint32_t inv_exp = 254u - static_cast<uint32_t>(e8m0);
    if (inv_exp == 0u) {
        return std::bit_cast<float>(0x00400000u); // 2^-127
    }
    return std::bit_cast<float>(inv_exp << 23);
}

// Explicit 4-bit nibble polarity helpers (prevents bnb vs TorchAO swap bugs).
STRATA_W4_HD constexpr uint8_t pack_nibble_bnb(uint8_t k0, uint8_t k1) noexcept {
    return static_cast<uint8_t>(((k0 & 0x0Fu) << 4) | (k1 & 0x0Fu)); // hi=k0, lo=k1
}
STRATA_W4_HD constexpr uint8_t pack_nibble_ao(uint8_t k0, uint8_t k1) noexcept {
    return static_cast<uint8_t>(((k1 & 0x0Fu) << 4) | (k0 & 0x0Fu)); // lo=k0, hi=k1
}
STRATA_W4_HD constexpr uint8_t unpack_nibble_bnb_k0(uint8_t packed) noexcept {
    return static_cast<uint8_t>((packed >> 4) & 0x0Fu);
}
STRATA_W4_HD constexpr uint8_t unpack_nibble_bnb_k1(uint8_t packed) noexcept {
    return static_cast<uint8_t>(packed & 0x0Fu);
}
STRATA_W4_HD constexpr uint8_t unpack_nibble_ao_k0(uint8_t packed) noexcept {
    return static_cast<uint8_t>(packed & 0x0Fu);
}
STRATA_W4_HD constexpr uint8_t unpack_nibble_ao_k1(uint8_t packed) noexcept {
    return static_cast<uint8_t>((packed >> 4) & 0x0Fu);
}

// bitsandbytes double-quantized nested absmax decode.
STRATA_W4_HD constexpr float decode_nested_absmax(
    float code_val, float second_scale, float offset) noexcept {
    return code_val * second_scale + offset;
}

// RDNA3 MALL / channel resonance guard for grid_n (avoids 256-block stride aliasing).
STRATA_W4_HD constexpr uint32_t rdna3_guard_grid_n(uint32_t n_blocks) noexcept {
    return (n_blocks >= 512u && (n_blocks % 256u) == 0u) ? (n_blocks + 1u) : n_blocks;
}

// Zen 5 VPDPBUSD-only signed*signed safe clamp: clamps a to [-127, 127] so
// abs(a) fits in [0, 127] and (-128)*(-128) sign-flip overflow cannot occur.
STRATA_W4_HD constexpr int8_t vpdpbusd_clamp_s8_for_sign(int8_t a) noexcept {
    return (a == static_cast<int8_t>(-128)) ? static_cast<int8_t>(-127) : a;
}

STRATA_W4_HD constexpr int32_t vpdpbusd_epilogue_zp(
    int32_t raw_acc, int32_t sum_b, int32_t zero_point_bias) noexcept {
    return raw_acc - zero_point_bias * sum_b;
}

// ============================================================================
// Track 7: ik_llama.cpp + BitNet (RDNA3 MMVQ/MMQ/Split-K, Zen 5 VPDPBUSD, TL2)
// ============================================================================

struct Rdna3MmPolicy {
    uint32_t nwarps;
    uint32_t rows_per_block;
    bool     use_dp4a_mmq;
    bool     use_stream_k;
};

// On RDNA3 (non-CDNA AMD): 1 wave/WG for MMVQ skips LDS cross-wave reduce;
// dp4a MMQ only for batch < 64; Stream-K disabled in favor of 2D tiling.
STRATA_W4_HD constexpr Rdna3MmPolicy select_rdna3_mm_policy(
    uint32_t batch_n, uint32_t n_interleaved = 1u) noexcept {
    return Rdna3MmPolicy{
        1u,
        n_interleaved,
        batch_n < kDp4aMaxBatch,
        false
    };
}

STRATA_W4_HD constexpr uint32_t compute_rdna3_split_k(
    uint32_t out_tiles_mn,
    uint32_t k_blocks,
    uint32_t target_waves_per_cu = 2u,
    uint32_t max_split_k = 8u) noexcept {
    const uint32_t target_blocks = kNumCUs * target_waves_per_cu;
    if (out_tiles_mn == 0u || k_blocks <= 1u || out_tiles_mn >= target_blocks) {
        return 1u;
    }
    const uint32_t ideal  = (target_blocks + out_tiles_mn - 1u) / out_tiles_mn;
    const uint32_t capped = (ideal < max_split_k) ? ideal : max_split_k;
    const uint32_t chosen = (capped < k_blocks) ? capped : k_blocks;
    return (chosen < 1u) ? 1u : chosen;
}

STRATA_W4_HD constexpr int32_t vpdpbusd_unbias_i32(
    int32_t raw_dpbusd_sum, int32_t qy_sum, int32_t bias = 127) noexcept {
    return raw_dpbusd_sum - bias * qy_sum;
}

STRATA_W4_HD constexpr uint32_t zen5_vpdpbusd_accumulators_per_col(uint32_t nrc_y) noexcept {
    return (nrc_y <= 4u) ? 2u : 1u;
}

STRATA_W4_HD constexpr uint32_t trellis3_lcg_next(uint32_t seed) noexcept {
    return seed * 0xCBAC1FEDu;
}
inline constexpr int32_t kTrellis3ByteSumOffset = -126;

STRATA_W4_HD constexpr uint32_t zen5_x_step(bool is_repacked_kquant) noexcept {
    return is_repacked_kquant ? 32u : 64u;
}

struct Tl2Split {
    uint32_t k_three;
    uint32_t k_two;
};

STRATA_W4_HD constexpr Tl2Split compute_tl2_split(uint32_t k, uint32_t bk) noexcept {
    if (bk == 0u) return Tl2Split{0u, k};
    const uint32_t k_three = (k / bk) * bk;
    return Tl2Split{k_three, k - k_three};
}

STRATA_W4_HD constexpr size_t tl2_tile_working_set_bytes(
    uint32_t bm, uint32_t bk, uint32_t batch = 1u) noexcept {
    const uint32_t kk = bk / 3u;
    const size_t lut_bytes  = static_cast<size_t>(kk) * 32u * batch;
    const size_t a_bytes    = static_cast<size_t>(kk / 2u) * bm;
    const size_t sign_bytes = static_cast<size_t>(kk / 8u) * bm;
    return lut_bytes + a_bytes + sign_bytes;
}

STRATA_W4_HD constexpr bool fits_zen5_l1d(
    uint32_t bm, uint32_t bk, uint32_t batch = 1u,
    size_t reserve_bytes = 8u * 1024u) noexcept {
    if (reserve_bytes >= kZen5L1dBytes) return false;
    return tl2_tile_working_set_bytes(bm, bk, batch) <= (kZen5L1dBytes - reserve_bytes);
}

STRATA_W4_HD constexpr size_t tl2_workspace_bytes(
    size_t k, size_t batch, size_t elem_size = sizeof(float)) noexcept {
    const size_t raw = k * batch * 11u + 2u * batch * 2u * elem_size;
    return (raw == 0u) ? 0u : (((raw - 1u) / 64u + 1u) * 64u);
}

// ============================================================================
// Track 8: Mooncake + Dynamo (0-SSD Pinned-RAM-Only KV Tiering & Prefix)
// ============================================================================

// Log-linear SmallFloat slab size bin (4 mantissa bits, 16-byte granularity).
STRATA_W4_HD constexpr uint32_t small_float_bin_round_up(uint64_t bytes) noexcept {
    if (bytes <= 16ull) return 1u;
    const uint64_t units = (bytes + 15ull) >> 4;
    if (units < 16ull) return static_cast<uint32_t>(units);
    const uint32_t msb = 63u - static_cast<uint32_t>(std::countl_zero(units));
    const uint32_t exp = msb - 3u;
    const uint64_t step = 1ull << exp;
    const uint64_t rounded = (units + step - 1ull) & ~(step - 1ull);
    const uint32_t msb2 = 63u - static_cast<uint32_t>(std::countl_zero(rounded));
    const uint32_t exp2 = msb2 - 3u;
    const uint32_t mant = static_cast<uint32_t>((rounded >> exp2) & 0x7u);
    return ((exp2 + 1u) << 3) | mant;
}

STRATA_W4_HD constexpr uint64_t small_float_bin_to_size(uint32_t bin) noexcept {
    if (bin < 16u) return static_cast<uint64_t>(bin) << 4;
    const uint32_t exp  = (bin >> 3) - 1u;
    const uint32_t mant = bin & 0x7u;
    return ((8ull | static_cast<uint64_t>(mant)) << exp) << 4;
}

STRATA_W4_HD constexpr uint64_t ring_slab_capacity(
    uint64_t host_ram_bytes = kHostRamBytes,
    uint64_t reserved_os_bytes = kOsHeadroomSwapZeroBytes,
    uint64_t active_process_bytes = 0ull) noexcept {
    const uint64_t total_reserved = reserved_os_bytes + active_process_bytes;
    return (host_ram_bytes > total_reserved) ? (host_ram_bytes - total_reserved) : 0ull;
}

struct TransferChunkPlan {
    uint32_t chunk_bytes;
    uint32_t num_chunks;
    uint32_t pipeline_depth;
};

STRATA_W4_HD constexpr TransferChunkPlan plan_transfer_chunks(
    uint64_t total_bytes, uint32_t max_chunk_bytes = 1024u * 1024u,
    uint32_t max_depth = 4u) noexcept {
    if (total_bytes == 0ull || max_chunk_bytes == 0u) {
        return TransferChunkPlan{0u, 0u, 0u};
    }
    const uint32_t chunk = (total_bytes < max_chunk_bytes)
                               ? static_cast<uint32_t>(total_bytes)
                               : max_chunk_bytes;
    const uint64_t n64 = (total_bytes + chunk - 1ull) / chunk;
    const uint32_t n   = (n64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(n64);
    const uint32_t d   = (n < max_depth) ? n : max_depth;
    return TransferChunkPlan{chunk, n, d};
}

// Dynamo O(ranges) gap-stopping prefix block run count.
STRATA_W4_HD inline uint32_t loadable_prefix_blocks(
    const uint32_t* sorted_block_ids, uint32_t count) noexcept {
    uint32_t expected = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (sorted_block_ids[i] != expected) break;
        ++expected;
    }
    return expected;
}

// Mooncake 4-row Count-Min Sketch hash & SWAR u8x8 halving decay.
STRATA_W4_HD constexpr uint32_t cms_row_hash(
    uint64_t key, uint32_t row, uint32_t width_mask) noexcept {
    uint64_t h = key ^ (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(row + 1u));
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return static_cast<uint32_t>(h) & width_mask;
}

STRATA_W4_HD constexpr uint64_t cms_swar_halve_u8x8(uint64_t packed8) noexcept {
    return (packed8 >> 1) & 0x7F7F7F7F7F7F7F7Full;
}

struct PutFenceToken {
    uint32_t epoch = 0u;
    uint32_t generation = 0u;
    STRATA_W4_HD constexpr bool matches(uint32_t cur_epoch, uint32_t cur_gen) const noexcept {
        return epoch == cur_epoch && generation == cur_gen;
    }
};

// Strictly 0-SSD tier scoring: VRAM=1.0, Pinned RAM=0.75, Disk/unknown=0.0.
enum class KvTierKind : uint8_t { kVram = 0u, kPinnedRam = 1u, kDisallowedDisk = 2u };

STRATA_W4_HD constexpr float prefix_eviction_keep_score(
    KvTierKind tier, float freq_weight) noexcept {
    const float tier_w = (tier == KvTierKind::kVram)        ? 1.0f
                       : (tier == KvTierKind::kPinnedRam)   ? 0.75f
                                                            : 0.0f;
    return tier_w * freq_weight;
}

STRATA_W4_HD constexpr bool prefetch_in_cooldown(
    uint64_t now_us, uint64_t last_prefetch_us, uint64_t cooldown_us) noexcept {
    return (now_us >= last_prefetch_us) && ((now_us - last_prefetch_us) < cooldown_us);
}

STRATA_W4_HD constexpr bool should_inline_prefill(
    uint32_t effective_isl, float hit_ratio) noexcept {
    return effective_isl < 2048u && hit_ratio < 0.7f;
}

STRATA_W4_HD constexpr bool prefer_h2d_over_recompute(
    double h2d_ms, double recompute_ms, double safety_margin = 0.85) noexcept {
    return h2d_ms < recompute_ms * safety_margin;
}

// ============================================================================
// Track 9: Triton gfx11 + xFormers (WMMA v1, LDS Swizzle, Occupancy, 64b RoPE)
// ============================================================================

struct Coord2D {
    uint32_t m;
    uint32_t n;
};

// RDNA3 WMMA v1 16x16 C/D output coordinate mapping (LinearLayoutConversions.cpp:716-720).
STRATA_W4_HD constexpr Coord2D wmma_v1_acc_coord(
    uint32_t lane, uint32_t reg, bool transposed = false) noexcept {
    const uint32_t m = ((lane >> 4) & 1u) | ((reg & 0x7u) << 1);
    const uint32_t n = lane & 0xFu;
    return transposed ? Coord2D{n, m} : Coord2D{m, n};
}

STRATA_W4_HD constexpr uint32_t wmma_v1_operand_nonk(uint32_t lane) noexcept {
    return lane & 0xFu;
}
STRATA_W4_HD constexpr uint32_t wmma_v1_operand_k_dup_half(uint32_t lane) noexcept {
    return (lane >> 4) & 1u;
}

STRATA_W4_HD constexpr uint32_t lds_swizzle_col(
    uint32_t row, uint32_t col, uint32_t row_bytes, uint32_t vec_bytes) noexcept {
    const uint32_t banks_per_vec = (vec_bytes >= kLdsBankBytes) ? (vec_bytes / kLdsBankBytes) : 1u;
    const uint32_t line_vecs     = (vec_bytes > 0u) ? (row_bytes / vec_bytes) : 1u;
    const uint32_t mask          = (line_vecs > 0u ? std::bit_floor(line_vecs) : 1u) - 1u;
    const uint32_t bank_phase    = (kLdsBanks / banks_per_vec) - 1u;
    return col ^ ((row & bank_phase) & mask);
}

STRATA_W4_HD constexpr uint32_t lds_padded_row_bytes(
    uint32_t logical_row_bytes, uint32_t pad_bytes = kLdsBankBytes * 4u) noexcept {
    return ((logical_row_bytes % kLdsBandwidthPerCycle) == 0u)
               ? (logical_row_bytes + pad_bytes)
               : logical_row_bytes;
}

struct PipelineSchedule {
    uint32_t num_stages;
    uint32_t stages_between_loads;
    uint32_t global_load_stage;
    uint32_t local_store_stage;
    uint32_t local_load_stage;
    uint32_t compute_stage;
};

STRATA_W4_HD constexpr PipelineSchedule make_rdna3_pipeline_schedule(
    uint32_t num_stages, uint32_t max_dist = 0u) noexcept {
    const uint32_t ns   = (num_stages < 2u) ? 2u : num_stages;
    const uint32_t sbl  = (ns - 2u + max_dist) / (max_dist + 1u);
    const uint32_t last = ns - 1u;
    return PipelineSchedule{ns, sbl, 0u, max_dist, last, last};
}

struct OccupancyGuardrail {
    bool     vgpr_ok;
    bool     lds_ok;
    uint32_t max_wgs_by_lds;
    STRATA_W4_HD constexpr bool pass() const noexcept { return vgpr_ok && lds_ok; }
};

STRATA_W4_HD constexpr OccupancyGuardrail check_gfx1101_occupancy(
    uint32_t vgprs_per_thread, uint32_t lds_bytes_per_wg,
    uint32_t target_wgs_per_cu = 1u) noexcept {
    const uint32_t max_wgs_lds = (lds_bytes_per_wg == 0u)
                                     ? 32u
                                     : (kLdsBytesPerCU / lds_bytes_per_wg);
    return OccupancyGuardrail{
        vgprs_per_thread <= kMaxVgprsPerThread,
        lds_bytes_per_wg <= kLdsBytesPerCU && max_wgs_lds >= target_wgs_per_cu,
        max_wgs_lds
    };
}

struct RmsNormLaunchConfig {
    uint32_t block_size;
    uint32_t num_warps;
};

STRATA_W4_HD constexpr RmsNormLaunchConfig rmsnorm_launch_config(
    uint32_t n_cols, uint32_t elem_bytes) noexcept {
    const uint32_t eb        = (elem_bytes == 0u) ? 2u : elem_bytes;
    const uint32_t max_fused = 65536u / eb;
    const uint32_t pow2      = std::bit_ceil(n_cols == 0u ? 1u : n_cols);
    const uint32_t capped    = (max_fused < pow2) ? max_fused : pow2;
    const uint32_t bs        = (capped < 128u) ? 128u : ((capped > 8192u) ? 8192u : capped);
    const uint32_t raw_w     = bs / 256u;
    const uint32_t warps     = (raw_w < 1u) ? 1u : ((raw_w > 8u) ? 8u : raw_w);
    return RmsNormLaunchConfig{bs, warps};
}

// 64-bit safe row/cache offset (fixes xFormers #1422 >= 2^31 wrap).
STRATA_W4_HD constexpr int64_t safe_row_offset(int64_t row_idx, int64_t stride) noexcept {
    return row_idx * stride;
}

// FP32 RNE SiLU backward (avoids RDNA3 v_dot2_bf16_bf16 RTZ truncation, Triton #11227).
STRATA_W4_HD constexpr float silu_bwd_fp32(float dy, float x, float sigm_x) noexcept {
    return dy * sigm_x * (1.0f + x * (1.0f - sigm_x));
}

// ============================================================================
// Track 10: Ollama + llama.cpp (gfx1101 DMA Hang Guard, VRAM Gate, Graph/Spec)
// ============================================================================

STRATA_W4_HD constexpr bool is_gfx1101(uint32_t arch_id) noexcept {
    return arch_id == kGfx1101ArchId;
}
STRATA_W4_HD constexpr bool is_rdna3_0(uint32_t arch_id) noexcept {
    return arch_id >= 0x1001100u && arch_id <= 0x1001103u;
}
STRATA_W4_HD constexpr bool uses_wmma_256b(uint32_t arch_id) noexcept {
    return is_rdna3_0(arch_id);
}

// llama.cpp #19482: stage large (>=128 MiB) mmap-backed H2D copies via 1 MiB
// double-buffered pinned host staging to avoid ROCm HIP mmap DMA hangs.
inline constexpr uint64_t kHipStagedH2dMinBytes   = 128ull * 1024ull * 1024ull;
inline constexpr uint32_t kHipStagedH2dChunkBytes = 1024u * 1024u;

STRATA_W4_HD constexpr bool should_stage_hip_h2d_copy(
    uint64_t copy_bytes, bool is_mmap_backed) noexcept {
    return is_mmap_backed && copy_bytes >= kHipStagedH2dMinBytes;
}

STRATA_W4_HD constexpr uint64_t estimate_f16_kv_bytes(
    uint32_t n_layers, uint32_t n_kv_heads, uint32_t head_dim, uint32_t n_ctx) noexcept {
    // 2 tensors (K + V) * 2 bytes (FP16) = 4 bytes per element
    return 4ull * n_layers * n_kv_heads * head_dim * n_ctx;
}

STRATA_W4_HD constexpr uint64_t generation_batch_reserve_bytes(uint32_t n_batch) noexcept {
    if (n_batch >= 2048u) return 2ull * 1024ull * 1024ull * 1024ull;
    if (n_batch >= 1024u) return 768ull * 1024ull * 1024ull;
    return 384ull * 1024ull * 1024ull;
}

// Ollama 80% VRAM residency ceiling gate.
STRATA_W4_HD constexpr bool fits_residency_gate(
    uint64_t predicted_bytes, uint64_t vram_bytes = kVramBytes) noexcept {
    return predicted_bytes * 100ull <= vram_bytes * 80ull;
}

STRATA_W4_HD constexpr uint32_t select_auto_generation_batch(
    uint64_t model_and_kv_bytes, uint64_t vram_bytes = kVramBytes) noexcept {
    if (vram_bytes == 0ull) return 512u;
    const uint64_t pct = (model_and_kv_bytes * 100ull) / vram_bytes;
    if (pct <= 60ull) return 2048u;
    if (pct <= 75ull) return 1024u;
    if (pct <= 80ull) return 512u;
    return 256u;
}

// HIP graph idle eviction timers (10s idle threshold, 5s sweep interval).
inline constexpr uint64_t kGraphIdleEvictUs  = 10ull * 1000ull * 1000ull;
inline constexpr uint64_t kGraphEvictSweepUs = 5ull * 1000ull * 1000ull;

STRATA_W4_HD constexpr bool should_evict_idle_hip_graph(
    uint64_t now_us, uint64_t last_used_us,
    uint64_t idle_threshold_us = kGraphIdleEvictUs) noexcept {
    return (now_us >= last_used_us) && ((now_us - last_used_us) >= idle_threshold_us);
}

// llama.cpp speculative draft probability & minimum-length gates.
STRATA_W4_HD constexpr bool should_continue_draft(float p_top, float p_min) noexcept {
    return p_top >= p_min;
}

STRATA_W4_HD constexpr bool should_keep_draft(uint32_t n_drafted, uint32_t n_min) noexcept {
    return n_drafted >= n_min;
}

struct SpecOutputLimits {
    uint32_t max_draft;
    uint32_t max_verify;
};

STRATA_W4_HD constexpr SpecOutputLimits compute_spec_output_limits(
    uint32_t remaining_ctx, uint32_t n_draft_max) noexcept {
    if (remaining_ctx <= 1u) return SpecOutputLimits{0u, 1u};
    const uint32_t max_d = ((remaining_ctx - 1u) < n_draft_max)
                               ? (remaining_ctx - 1u)
                               : n_draft_max;
    return SpecOutputLimits{max_d, max_d + 1u};
}

} // namespace strata::gfx1101::ext_wave4
