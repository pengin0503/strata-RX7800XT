#pragma once
// @strata-tier: B — fixed 40x256/top-8 MoE geometry and WDDM SDMA policy

// Wave32 Fused Gate-TopK-Prefetch-Dispatch Kernel (W32-GTPD)
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, 64 MiB MALL)
// Model:  Qwen4-35B-A3B (40 MoE layers, 256 routed experts/layer, top-8 active)
//
// Fuses four MoE gating stages into a single Wave32 register-only pass
// (0 B LDS, <= 48 VGPRs):
//   1. Numerically stable 256-expert softmax (8 experts/lane, 5-step DPP butterfly).
//   2. Zero-LDS Wave32 DPP top-8 selection (row_xmask:1/2/4/8 + v_permlanex16_b32).
//   3. 1-cycle L0-cached 32 B/layer residency bitmask split (hot vs. cold).
//   4. MALL bypass (dlc=1) mask tagging + bounded WDDM SDMA prefetch emission (<= 2).

#ifndef STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH
#define STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH 0
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::rx7800xt::w32_gtpd {

inline constexpr uint32_t kNumMoeLayers = 40u;
inline constexpr uint32_t kNumExperts = 256u;
inline constexpr uint32_t kTopK = 8u;
inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kExpertsPerLane = 8u;
inline constexpr uint32_t kMaxSdmaInflight = 2u;
inline constexpr uint32_t kMaxVgprBudget = 48u;
inline constexpr uint32_t kLdsBytes = 0u;

static_assert(kWaveSize * kExpertsPerLane == kNumExperts,
              "Wave32 * 8 experts/lane must cover all 256 routed experts");
static_assert(kTopK <= kWaveSize, "Top-K must fit within a single Wave32");
static_assert(kMaxSdmaInflight == 2u, "WDDM SDMA inflight cap must be <= 2");

// 32-byte per-layer hot-expert residency bitmask (256 bits = 8 x uint32_t).
// All 40 layers occupy 40 * 32 = 1,280 B, fitting entirely in L0 scalar cache.
struct alignas(16) LayerResidencyMask {
    uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    constexpr bool is_hot(uint32_t expert_id) const noexcept {
        if (expert_id >= kNumExperts) {
            return false;
        }
        return ((words[expert_id >> 5u] >> (expert_id & 31u)) & 1u) != 0u;
    }

    constexpr void set_hot(uint32_t expert_id) noexcept {
        if (expert_id < kNumExperts) {
            words[expert_id >> 5u] |= (1u << (expert_id & 31u));
        }
    }

    constexpr void set_cold(uint32_t expert_id) noexcept {
        if (expert_id < kNumExperts) {
            words[expert_id >> 5u] &= ~(1u << (expert_id & 31u));
        }
    }
};

static_assert(sizeof(LayerResidencyMask) == 32u,
              "LayerResidencyMask must be exactly 32 bytes");
static_assert(alignof(LayerResidencyMask) == 16u,
              "LayerResidencyMask must be 16-byte aligned");

// Complete 40-layer residency table (1,280 B total).
struct alignas(64) ResidencyMaskTable {
    LayerResidencyMask layers[kNumMoeLayers];
};

static_assert(sizeof(ResidencyMaskTable) == 1280u,
              "40-layer ResidencyMaskTable must be exactly 1,280 bytes");

// Pre-gated cold-expert SDMA prefetch descriptor with MALL bypass tagging.
struct alignas(16) SdmaPrefetchDescriptor {
    uint32_t layer_idx = 0u;
    uint32_t expert_id = 0u;
    uint32_t dlc_bypass = 1u;     // dlc=1: bypass 64 MiB MALL on cold fetch
    uint32_t priority_rank = 0u;  // 0 = highest-weight cold expert
};

static_assert(sizeof(SdmaPrefetchDescriptor) == 16u,
              "SdmaPrefetchDescriptor must be 16 bytes");

// Output of a single W32-GTPD fused gate-topk-prefetch-dispatch pass.
struct alignas(16) FusedGateDispatchOutput {
    uint32_t topk_ids[kTopK] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float topk_weights[kTopK] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t hot_ids[kTopK] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float hot_weights[kTopK] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t hot_count = 0u;

    uint32_t cold_ids[kTopK] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float cold_weights[kTopK] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t cold_count = 0u;

    // Bit k (0..7) is set strictly when top-k rank k is a cold expert (dlc=1).
    uint32_t dlc_bypass_mask = 0u;

    // Bounded by kMaxSdmaInflight (<= 2) to respect WDDM queue depth.
    uint32_t sdma_prefetch_count = 0u;
    SdmaPrefetchDescriptor sdma_descriptors[kMaxSdmaInflight] = {};
};

namespace detail {

#if defined(__HIPCC__)
#define STRATA_W32_HD __host__ __device__
#else
#define STRATA_W32_HD
#endif

// Deterministic tie-break: higher value wins; on exact tie, lower expert ID wins.
STRATA_W32_HD constexpr bool is_better_candidate(float cand_val,
                                                 uint32_t cand_id,
                                                 float cur_val,
                                                 uint32_t cur_id) noexcept {
    return (cand_val > cur_val) || ((cand_val == cur_val) && (cand_id < cur_id));
}

STRATA_W32_HD inline uint32_t float_to_bits(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

STRATA_W32_HD inline float bits_to_float(uint32_t bits) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

#undef STRATA_W32_HD

}  // namespace detail

// Exact Wave32-faithful host reference implementation.
// Executes the exact 32-lane x 8-expert strided layout and 5-step butterfly
// DPP reductions (XOR 1, 2, 4, 8, 16) with 0 B LDS, bit-testing each top-8
// expert against the 32 B residency bitmask.
inline FusedGateDispatchOutput w32_fused_gate_topk_dispatch_host(
    const float* logits,
    const LayerResidencyMask& layer_mask,
    uint32_t layer_idx = 0u,
    uint32_t inflight_sdma_used = 0u) noexcept {
    FusedGateDispatchOutput out{};
    if (logits == nullptr) {
        return out;
    }

    // Lane register files: 32 lanes x 8 experts/lane (coalesced strided layout).
    float lane_vals[kWaveSize][kExpertsPerLane] = {};
    uint32_t lane_active[kWaveSize] = {};

    // Step 1: Load 8 logits per lane and compute per-lane local max.
    float wave_max[kWaveSize] = {};
    for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
        float lmax = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
            const uint32_t eid = lane + j * kWaveSize;
            const float v = logits[eid];
            lane_vals[lane][j] = v;
            if (v > lmax) {
                lmax = v;
            }
        }
        wave_max[lane] = lmax;
        lane_active[lane] = 0xFFu;
    }

    // 5-step butterfly DPP max reduction (row_xmask:1,2,4,8 + v_permlanex16_b32).
    for (uint32_t xor_mask = 1u; xor_mask < kWaveSize; xor_mask <<= 1u) {
        float next_max[kWaveSize] = {};
        for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
            const float partner = wave_max[lane ^ xor_mask];
            next_max[lane] = (partner > wave_max[lane]) ? partner : wave_max[lane];
        }
        for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
            wave_max[lane] = next_max[lane];
        }
    }

    // Step 2: Numerically stable expf and 5-step butterfly DPP sum reduction.
    float wave_sum[kWaveSize] = {};
    for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
        const float max_v = wave_max[lane];
        float lsum = 0.0f;
        for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
            const float e = std::exp(lane_vals[lane][j] - max_v);
            lane_vals[lane][j] = e;
            lsum += e;
        }
        wave_sum[lane] = lsum;
    }

    for (uint32_t xor_mask = 1u; xor_mask < kWaveSize; xor_mask <<= 1u) {
        float next_sum[kWaveSize] = {};
        for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
            next_sum[lane] = wave_sum[lane] + wave_sum[lane ^ xor_mask];
        }
        for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
            wave_sum[lane] = next_sum[lane];
        }
    }

    // Normalize full 256-expert softmax probabilities in lane registers.
    for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
        const float inv_sum = (wave_sum[lane] > 0.0f) ? (1.0f / wave_sum[lane]) : 0.0f;
        for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
            lane_vals[lane][j] *= inv_sum;
        }
    }

    // Step 3: Zero-LDS iterative top-8 argmax via 5-step butterfly DPP reduction.
    float topk_raw[kTopK] = {};
    float topk_sum = 0.0f;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        float best_val[kWaveSize] = {};
        uint32_t best_id[kWaveSize] = {};

        for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
            float lval = -std::numeric_limits<float>::infinity();
            uint32_t lid = 0xFFFFFFFFu;
            const uint32_t active = lane_active[lane];
            for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
                if ((active & (1u << j)) != 0u) {
                    const uint32_t eid = lane + j * kWaveSize;
                    const float v = lane_vals[lane][j];
                    if (detail::is_better_candidate(v, eid, lval, lid)) {
                        lval = v;
                        lid = eid;
                    }
                }
            }
            best_val[lane] = lval;
            best_id[lane] = lid;
        }

        // 5-step butterfly DPP argmax reduction.
        for (uint32_t xor_mask = 1u; xor_mask < kWaveSize; xor_mask <<= 1u) {
            float next_val[kWaveSize] = {};
            uint32_t next_id[kWaveSize] = {};
            for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
                const uint32_t p = lane ^ xor_mask;
                if (detail::is_better_candidate(best_val[p], best_id[p],
                                                best_val[lane], best_id[lane])) {
                    next_val[lane] = best_val[p];
                    next_id[lane] = best_id[p];
                } else {
                    next_val[lane] = best_val[lane];
                    next_id[lane] = best_id[lane];
                }
            }
            for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
                best_val[lane] = next_val[lane];
                best_id[lane] = next_id[lane];
            }
        }

        const uint32_t win_id = best_id[0];
        const float win_val = best_val[0];
        out.topk_ids[k] = win_id;
        topk_raw[k] = win_val;
        topk_sum += win_val;

        if (win_id < kNumExperts) {
            const uint32_t owner_lane = win_id & (kWaveSize - 1u);
            const uint32_t owner_slot = win_id >> 5u;
            lane_active[owner_lane] &= ~(1u << owner_slot);
        }
    }

    // Renormalize top-8 weights so sum == 1.0f.
    const float inv_topk_sum = (topk_sum > 0.0f) ? (1.0f / topk_sum) : 0.0f;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        out.topk_weights[k] = topk_raw[k] * inv_topk_sum;
    }

    // Step 4: 1-cycle L0 residency bitmask split + dlc=1 tagging + bounded SDMA emission.
    const uint32_t sdma_budget =
        (inflight_sdma_used < kMaxSdmaInflight) ? (kMaxSdmaInflight - inflight_sdma_used) : 0u;
    const uint32_t prefetch_layer =
        (layer_idx + 1u < kNumMoeLayers) ? (layer_idx + 1u) : layer_idx;

    for (uint32_t k = 0u; k < kTopK; ++k) {
        const uint32_t eid = out.topk_ids[k];
        const float w = out.topk_weights[k];
        const bool is_hot = ((layer_mask.words[eid >> 5u] >> (eid & 31u)) & 1u) != 0u;
        if (is_hot) {
            out.hot_ids[out.hot_count] = eid;
            out.hot_weights[out.hot_count] = w;
            ++out.hot_count;
        } else {
            out.cold_ids[out.cold_count] = eid;
            out.cold_weights[out.cold_count] = w;
            out.dlc_bypass_mask |= (1u << k);
            if (out.sdma_prefetch_count < sdma_budget) {
                SdmaPrefetchDescriptor desc{};
                desc.layer_idx = prefetch_layer;
                desc.expert_id = eid;
                desc.dlc_bypass = 1u;
                desc.priority_rank = out.sdma_prefetch_count;
                out.sdma_descriptors[out.sdma_prefetch_count] = desc;
                ++out.sdma_prefetch_count;
            }
            ++out.cold_count;
        }
    }

    return out;
}

#if defined(__HIPCC__) && STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH

namespace device {

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "W32-GTPD requires Wave32 execution (gfx1101 / RDNA3)."
#endif

// gfx1101 Wave32 DPP row_xmask intra-row butterfly exchange (offsets 1, 2, 4, 8).
template <uint32_t XMask>
__device__ __forceinline__ uint32_t dpp_row_xmask_b32(uint32_t val) noexcept {
#if defined(__gfx1101__) || defined(__GFX11__)
    uint32_t out = val;
    if constexpr (XMask == 1u) {
        asm volatile("v_mov_b32_dpp %0, %1 row_xmask:0x1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(out)
                     : "v"(val));
    } else if constexpr (XMask == 2u) {
        asm volatile("v_mov_b32_dpp %0, %1 row_xmask:0x2 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(out)
                     : "v"(val));
    } else if constexpr (XMask == 4u) {
        asm volatile("v_mov_b32_dpp %0, %1 row_xmask:0x4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(out)
                     : "v"(val));
    } else if constexpr (XMask == 8u) {
        asm volatile("v_mov_b32_dpp %0, %1 row_xmask:0x8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(out)
                     : "v"(val));
    }
    return out;
#else
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(val), static_cast<int>(XMask), 32));
#endif
}

// gfx1101 Wave32 cross-half-wave exchange (XOR 16) via v_permlanex16_b32.
__device__ __forceinline__ uint32_t dpp_permlanex16_b32(uint32_t val) noexcept {
#if defined(__gfx1101__) || defined(__GFX11__)
    uint32_t out = val;
    asm volatile("v_permlanex16_b32 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(val), "s"(0x76543210u), "s"(0xfedcba98u));
    return out;
#else
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(val), 16, 32));
#endif
}

// Cold-expert MALL-bypass load helper (dlc=1 on gfx1101).
__device__ __forceinline__ uint32_t load_u32_mall_dlc(const uint32_t* ptr) noexcept {
#if defined(__gfx1101__) || defined(__GFX11__)
    uint32_t val = 0u;
    asm volatile("global_load_b32 %0, %1, off dlc" : "=v"(val) : "v"(ptr));
    return val;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float wave32_dpp_max(float v) noexcept {
    auto step_max = [](float cur, uint32_t partner_bits) noexcept -> float {
        const float p = detail::bits_to_float(partner_bits);
        return (p > cur) ? p : cur;
    };
    v = step_max(v, dpp_row_xmask_b32<1u>(detail::float_to_bits(v)));
    v = step_max(v, dpp_row_xmask_b32<2u>(detail::float_to_bits(v)));
    v = step_max(v, dpp_row_xmask_b32<4u>(detail::float_to_bits(v)));
    v = step_max(v, dpp_row_xmask_b32<8u>(detail::float_to_bits(v)));
    v = step_max(v, dpp_permlanex16_b32(detail::float_to_bits(v)));
    return v;
}

__device__ __forceinline__ float wave32_dpp_sum(float v) noexcept {
    v += detail::bits_to_float(dpp_row_xmask_b32<1u>(detail::float_to_bits(v)));
    v += detail::bits_to_float(dpp_row_xmask_b32<2u>(detail::float_to_bits(v)));
    v += detail::bits_to_float(dpp_row_xmask_b32<4u>(detail::float_to_bits(v)));
    v += detail::bits_to_float(dpp_row_xmask_b32<8u>(detail::float_to_bits(v)));
    v += detail::bits_to_float(dpp_permlanex16_b32(detail::float_to_bits(v)));
    return v;
}

__device__ __forceinline__ void wave32_dpp_argmax(float& val, uint32_t& id) noexcept {
    auto step_argmax = [](float& cur_val, uint32_t& cur_id,
                          uint32_t partner_val_bits, uint32_t partner_id) noexcept {
        const float p_val = detail::bits_to_float(partner_val_bits);
        if (detail::is_better_candidate(p_val, partner_id, cur_val, cur_id)) {
            cur_val = p_val;
            cur_id = partner_id;
        }
    };
    step_argmax(val, id, dpp_row_xmask_b32<1u>(detail::float_to_bits(val)),
                dpp_row_xmask_b32<1u>(id));
    step_argmax(val, id, dpp_row_xmask_b32<2u>(detail::float_to_bits(val)),
                dpp_row_xmask_b32<2u>(id));
    step_argmax(val, id, dpp_row_xmask_b32<4u>(detail::float_to_bits(val)),
                dpp_row_xmask_b32<4u>(id));
    step_argmax(val, id, dpp_row_xmask_b32<8u>(detail::float_to_bits(val)),
                dpp_row_xmask_b32<8u>(id));
    step_argmax(val, id, dpp_permlanex16_b32(detail::float_to_bits(val)),
                dpp_permlanex16_b32(id));
}

// Single-Wave32 register-only device routine (0 B LDS, <= 48 VGPRs).
__device__ __forceinline__ void w32_fused_gate_topk_dispatch_device(
    const float* __restrict__ logits,
    const LayerResidencyMask* __restrict__ layer_mask,
    uint32_t layer_idx,
    uint32_t inflight_sdma_used,
    FusedGateDispatchOutput* __restrict__ out) noexcept {
    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);

    // 8 VGPRs for per-lane probabilities + 1 VGPR for active bitmask.
    float reg_vals[kExpertsPerLane];
    uint32_t active_mask = 0xFFu;
    float local_max = -INFINITY;

#pragma unroll
    for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
        const float v = logits[lane + j * kWaveSize];
        reg_vals[j] = v;
        local_max = (v > local_max) ? v : local_max;
    }

    const float global_max = wave32_dpp_max(local_max);

    float local_sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
        const float e = expf(reg_vals[j] - global_max);
        reg_vals[j] = e;
        local_sum += e;
    }

    const float global_sum = wave32_dpp_sum(local_sum);
    const float inv_sum = (global_sum > 0.0f) ? (1.0f / global_sum) : 0.0f;

#pragma unroll
    for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
        reg_vals[j] *= inv_sum;
    }

    uint32_t topk_ids[kTopK];
    float topk_raw[kTopK];
    float topk_sum = 0.0f;

#pragma unroll
    for (uint32_t k = 0u; k < kTopK; ++k) {
        float best_v = -INFINITY;
        uint32_t best_id = 0xFFFFFFFFu;

#pragma unroll
        for (uint32_t j = 0u; j < kExpertsPerLane; ++j) {
            if ((active_mask & (1u << j)) != 0u) {
                const uint32_t eid = lane + j * kWaveSize;
                if (detail::is_better_candidate(reg_vals[j], eid, best_v, best_id)) {
                    best_v = reg_vals[j];
                    best_id = eid;
                }
            }
        }

        wave32_dpp_argmax(best_v, best_id);

        topk_ids[k] = best_id;
        topk_raw[k] = best_v;
        topk_sum += best_v;

        if ((best_id & (kWaveSize - 1u)) == lane) {
            active_mask &= ~(1u << (best_id >> 5u));
        }
    }

    // Lane 0 performs the 1-cycle L0-cached bitmask split and writes output.
    if (lane == 0u) {
        const float inv_topk_sum = (topk_sum > 0.0f) ? (1.0f / topk_sum) : 0.0f;
        const uint32_t sdma_budget =
            (inflight_sdma_used < kMaxSdmaInflight) ? (kMaxSdmaInflight - inflight_sdma_used) : 0u;
        const uint32_t prefetch_layer =
            (layer_idx + 1u < kNumMoeLayers) ? (layer_idx + 1u) : layer_idx;

        uint32_t hot_count = 0u;
        uint32_t cold_count = 0u;
        uint32_t dlc_mask = 0u;
        uint32_t sdma_count = 0u;

        // Uniform scalar load of the 32-byte residency mask (fits in 8 SGPRs).
        const LayerResidencyMask mask = *layer_mask;

#pragma unroll
        for (uint32_t k = 0u; k < kTopK; ++k) {
            const uint32_t eid = topk_ids[k];
            const float w = topk_raw[k] * inv_topk_sum;
            out->topk_ids[k] = eid;
            out->topk_weights[k] = w;

            const bool is_hot = ((mask.words[eid >> 5u] >> (eid & 31u)) & 1u) != 0u;
            if (is_hot) {
                out->hot_ids[hot_count] = eid;
                out->hot_weights[hot_count] = w;
                ++hot_count;
            } else {
                out->cold_ids[cold_count] = eid;
                out->cold_weights[cold_count] = w;
                dlc_mask |= (1u << k);
                if (sdma_count < sdma_budget) {
                    SdmaPrefetchDescriptor desc{};
                    desc.layer_idx = prefetch_layer;
                    desc.expert_id = eid;
                    desc.dlc_bypass = 1u;
                    desc.priority_rank = sdma_count;
                    out->sdma_descriptors[sdma_count] = desc;
                    ++sdma_count;
                }
                ++cold_count;
            }
        }

        out->hot_count = hot_count;
        out->cold_count = cold_count;
        out->dlc_bypass_mask = dlc_mask;
        out->sdma_prefetch_count = sdma_count;
    }
}

// Launch with gridDim.x = num_tokens, blockDim.x = 32 (1 Wave32/token, 0 B LDS).
__global__ __launch_bounds__(32, 16) void w32_fused_gate_topk_dispatch_kernel(
    const float* __restrict__ all_logits,
    const ResidencyMaskTable* __restrict__ residency_table,
    uint32_t layer_idx,
    uint32_t inflight_sdma_used,
    FusedGateDispatchOutput* __restrict__ outputs) {
    const uint32_t token_idx = blockIdx.x;
    const uint32_t safe_layer = (layer_idx < kNumMoeLayers) ? layer_idx : (kNumMoeLayers - 1u);
    w32_fused_gate_topk_dispatch_device(
        all_logits + static_cast<size_t>(token_idx) * kNumExperts,
        &residency_table->layers[safe_layer],
        safe_layer,
        inflight_sdma_used,
        &outputs[token_idx]);
}

}  // namespace device

#endif  // defined(__HIPCC__) && STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH

}  // namespace strata::rx7800xt::w32_gtpd
