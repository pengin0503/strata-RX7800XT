// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
//
// Destination in repo: engine/src/kernels/hip/gfx1101_moe_smallbatch_bitmask_csr.cuh
//
// Track 8: AMD RX 7800 XT (gfx1101, Wave32, ROCm 10.2) small-batch MoE kernels:
//   - MoeDedupEntry (alignas(16), 16 B)
//   - moe_small_batch_csr_wave32<N_WORDS> (1-WG 256-thread LDS bitmask + __popc + wave32 scan + __ffs)
//   - bitmask_pack_unique_from_lds<K_CAP, N_WORDS> ((my_hi << 16) | my_lo single scan, hi before lo)
//   - moe_route_and_pack_dedup_wave32<NPL, K_CAP, N_WORDS> (T = 2..8, T * top_k <= 128, n_expert <= 512)
//   - Portable C++20 host reference helpers & MoeUnionLayout calculator.
//
// Locked constraints satisfied:
//   - ZERO edits to engine/include/strata/
//   - ZERO CUDA / sm_86 code
//   - ZERO raw v_dot4_i32_i8 asm
//   - ZERO static float* s_scratch
//   - ZERO hipMalloc during HIP-Graph capture
//   - SCR = 0 B (register-friendly Wave32, bounded LDS)

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#endif

#if __has_include("strata/gfx1101/rdna3_external_kernels_adapt.hpp")
#include "strata/gfx1101/rdna3_external_kernels_adapt.hpp"
#endif
#if __has_include("strata/gfx1101/rdna3_external_wave3_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#define STRATA_MOE_HAS_EXT_WAVE3 1
#endif

namespace strata::kernels::gfx1101_moe {

constexpr size_t align_up_256(size_t x) noexcept { return (x + 255u) & ~size_t(255u); }

// Wave s11p74: non-negative post-expf weight atomicMax key (strictly for v >= 0.0f, NOT raw signed logits).
[[nodiscard]] inline int32_t moe_pos_weight_atomic_max_key_host(float non_neg_weight) noexcept {
#if defined(STRATA_MOE_HAS_EXT_WAVE3)
    return ::strata::gfx1101::ext_wave3::pos_f32_atomic_max_key(non_neg_weight);
#else
    if (!(non_neg_weight > 0.0f)) return 0;
    return std::bit_cast<int32_t>(non_neg_weight);
#endif
}

#if defined(__HIPCC__)
__device__ __forceinline__ int32_t moe_pos_weight_atomic_max_key_dev(float non_neg_weight) noexcept {
    return (non_neg_weight > 0.0f) ? __float_as_int(non_neg_weight) : 0;
}
#endif

// Opt-in runtime gate (default-OFF = false / 0).
// Honors STRATA_MOE_BITMASK_CSR=0|1 strictly when set; falls back to legacy
// STRATA_GFX1101_MOE_BITMASK_CSR only when STRATA_MOE_BITMASK_CSR is unset.
inline bool moe_bitmask_csr_enabled() noexcept {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_MOE_BITMASK_CSR");
        if (v != nullptr) {
            return v[0] != '\0' && v[0] != '0';
        }
        const char* legacy = std::getenv("STRATA_GFX1101_MOE_BITMASK_CSR");
        return legacy != nullptr && legacy[0] != '\0' && legacy[0] != '0';
    }();
    return cached;
}

constexpr int kMaxSmallBatch = 16;
constexpr int kMaxSmallBatchExperts = 512;
constexpr int kMaxSmallBatchDedupSlots = 128; // N_WORDS = 4 * 32
constexpr int kMaxSmallBatchCsrSlots = 256;   // N_WORDS = 8 * 32

// 16-byte deduplicated expert batch entry (matches XeStrata MoeDedupEntry).
struct alignas(16) MoeDedupEntry {
    int32_t eid;        // expert ID, or -1 for invalid/out-of-range bin
    uint32_t chunk_cnt; // number of slots packed in this entry (1..K_CAP)
    uint32_t packed;    // slot indices 0..3 (8 bits each)
    uint32_t packed_hi; // slot indices 4..7 (8 bits each)
};
static_assert(sizeof(MoeDedupEntry) == 16, "MoeDedupEntry must be exactly 16 bytes");
static_assert(alignof(MoeDedupEntry) == 16, "MoeDedupEntry must be 16-byte aligned");

// Caller-owned workspace for small-batch MoE bitmask CSR & dedup packing.
// Guarantees ZERO hipMalloc during HIP-Graph capture and ZERO static float* s_scratch.
struct MoeBitmaskCsrWorkspace {
    int32_t* expert_off = nullptr;     // [max_experts + 1] CSR offsets
    int32_t* sorted_slots = nullptr;   // [max_slots] sorted slot indices
    int32_t* slot_map = nullptr;       // [max_slots] input slot -> CSR row (-1 if invalid)
    int32_t* row_expert = nullptr;     // [max_slots] CSR row -> expert ID (-1 if invalid)
    uint32_t* n_entries = nullptr;     // [1] count of emitted MoeDedupEntry records
    MoeDedupEntry* entries = nullptr;  // [max_slots] 16 B aligned dedup entries
    int max_batch = 0;                 // capacity in tokens (<= kMaxSmallBatch = 16)
    int max_experts = 0;               // capacity in experts (<= kMaxSmallBatchExperts = 512)
    int max_slots = 0;                 // capacity in slots (B * top_k)

    constexpr bool valid_for_csr(int n_slots, int n_expert) const noexcept {
        return expert_off != nullptr && sorted_slots != nullptr &&
               slot_map != nullptr && row_expert != nullptr &&
               n_slots >= 0 && n_slots <= max_slots && n_slots <= kMaxSmallBatchCsrSlots &&
               n_expert > 0 && n_expert <= max_experts && n_expert <= kMaxSmallBatchExperts;
    }

    constexpr bool valid_for_dedup(int B, int n_expert, int top_k) const noexcept {
        const int n_slots = B * top_k;
        return n_entries != nullptr && entries != nullptr &&
               B >= 1 && B <= kMaxSmallBatch && B <= max_batch &&
               n_expert > 0 && n_expert <= max_experts && n_expert <= kMaxSmallBatchExperts &&
               top_k >= 1 && top_k <= 32 &&
               n_slots >= 0 && n_slots <= max_slots && n_slots <= kMaxSmallBatchDedupSlots;
    }
};

constexpr size_t moe_bitmask_csr_workspace_bytes(int max_experts, int max_slots) noexcept {
    if (max_experts <= 0 || max_slots < 0) return 0u;
    const size_t e_off_b = align_up_256(static_cast<size_t>(max_experts + 1) * sizeof(int32_t));
    const size_t slot_b = align_up_256(static_cast<size_t>(max_slots) * sizeof(int32_t));
    const size_t n_ent_b = align_up_256(sizeof(uint32_t));
    const size_t ent_b = align_up_256(static_cast<size_t>(max_slots) * sizeof(MoeDedupEntry));
    return e_off_b + 3u * slot_b + n_ent_b + ent_b;
}

#if __has_include("strata/gfx1101/rdna3_external_kernels_adapt.hpp")
[[nodiscard]] constexpr uint32_t moe_small_batch_sort_lds_bytes(uint32_t num_experts) noexcept {
    return strata::gfx1101::ext_kernels::moe_sort_lds_bytes(num_experts);
}

[[nodiscard]] constexpr uint32_t moe_pack_sorted_token_id(uint32_t topk_id, uint32_t token_id) noexcept {
    return strata::gfx1101::ext_kernels::pack_moe_sorted_id(topk_id, token_id);
}
#endif

inline MoeBitmaskCsrWorkspace moe_bitmask_csr_workspace_init_from_slab(
    void* slab,
    size_t slab_bytes,
    int max_batch,
    int max_experts,
    int max_slots) noexcept {
    MoeBitmaskCsrWorkspace ws{};
    const size_t need = moe_bitmask_csr_workspace_bytes(max_experts, max_slots);
    if (!slab || need == 0u || slab_bytes < need) return ws;
    auto* base = static_cast<uint8_t*>(slab);
    if ((reinterpret_cast<uintptr_t>(base) & 15u) != 0u) return ws;

    const size_t e_off_b = align_up_256(static_cast<size_t>(max_experts + 1) * sizeof(int32_t));
    const size_t slot_b = align_up_256(static_cast<size_t>(max_slots) * sizeof(int32_t));
    const size_t n_ent_b = align_up_256(sizeof(uint32_t));

    size_t off = 0u;
    ws.expert_off = reinterpret_cast<int32_t*>(base + off); off += e_off_b;
    ws.sorted_slots = reinterpret_cast<int32_t*>(base + off); off += slot_b;
    ws.slot_map = reinterpret_cast<int32_t*>(base + off); off += slot_b;
    ws.row_expert = reinterpret_cast<int32_t*>(base + off); off += slot_b;
    ws.n_entries = reinterpret_cast<uint32_t*>(base + off); off += n_ent_b;
    ws.entries = reinterpret_cast<MoeDedupEntry*>(base + off);
    ws.max_batch = max_batch;
    ws.max_experts = max_experts;
    ws.max_slots = max_slots;
    return ws;
}

// Scratch unioning layout for MoE prefill intermediates (FP32 or BF16/FP16).
// CRITICAL LoRA safety invariant:
//   - When layer_lora == true, apply_moe_down_lora reads p_gu AFTER down-proj writes p_dn_out,
//     so p_dn_out MUST NOT alias p_gu.
//   - When layer_lora == false, p_gu and p_dn_out share offset 0, while p_moe_in and p_hrot
//     sit at gu_b (so p_hrot NEVER aliases p_gu during mix_moe_swiglu_fwht128_batch_f32).
struct MoeUnionLayout {
    size_t gu_off;
    size_t gu_bytes;
    size_t moe_in_off;
    size_t moe_in_bytes;
    size_t hrot_off;
    size_t hrot_bytes;
    size_t dn_off;
    size_t dn_bytes;
    size_t total_bytes;
    size_t legacy_bytes;
    bool aliased_dn_gu;
};

constexpr MoeUnionLayout compute_moe_union_layout(
    size_t C,
    size_t top_k,
    size_t D,
    size_t I,
    size_t elem_bytes,
    bool need_moe_in,
    bool need_hrot,
    bool layer_lora) noexcept {
    const size_t slots = C * top_k;
    const size_t gu_b = align_up_256(slots * 2u * I * elem_bytes);
    const size_t dn_b = align_up_256(slots * D * elem_bytes);
    const size_t moe_in_b = need_moe_in ? align_up_256(slots * D * elem_bytes) : 0u;
    const size_t hrot_b = need_hrot ? align_up_256(slots * I * elem_bytes) : 0u;
    const size_t legacy = moe_in_b + gu_b + hrot_b + dn_b;

    if (layer_lora) {
        size_t off = 0u;
        const size_t mio = off;
        off += moe_in_b;
        const size_t guo = off;
        off += gu_b;
        const size_t hro = off;
        off += hrot_b;
        const size_t dno = off;
        off += dn_b;
        return MoeUnionLayout{
            guo, gu_b, mio, moe_in_b, hro, hrot_b, dno, dn_b, off, legacy, false};
    }

    const size_t aux_b = (moe_in_b >= hrot_b) ? moe_in_b : hrot_b;
    const size_t union_b = (dn_b >= (gu_b + aux_b)) ? dn_b : (gu_b + aux_b);
    return MoeUnionLayout{
        /*gu_off=*/0u, gu_b,
        /*moe_in_off=*/gu_b, moe_in_b,
        /*hrot_off=*/gu_b, hrot_b,
        /*dn_off=*/0u, dn_b,
        /*total_bytes=*/union_b,
        /*legacy_bytes=*/legacy,
        /*aliased_dn_gu=*/true};
}

// ============================================================================
// Portable C++20 host reference implementations (mirroring Wave32 kernels)
// ============================================================================

template <int N_WORDS>
inline void moe_small_batch_csr_host(
    const int32_t* expert_ids,
    int32_t* expert_off,
    int32_t* sorted_slots,
    int32_t* slot_map,
    int32_t* row_expert,
    int n_slots,
    int n_expert) noexcept {
    constexpr int kMaxExperts = 512;
    if (n_expert <= 0 || n_expert > kMaxExperts || n_slots < 0 || n_slots > N_WORDS * 32) return;

    std::array<uint32_t, kMaxExperts * N_WORDS> bm{};
    for (int s = 0; s < n_slots; ++s) {
        const int32_t e = expert_ids[s];
        if (e >= 0 && e < n_expert) {
            const uint32_t us = static_cast<uint32_t>(s);
            bm[static_cast<size_t>(e) * N_WORDS + (us >> 5u)] |= (1u << (us & 31u));
        } else {
            slot_map[s] = -1;
        }
    }

    expert_off[0] = 0;
    int32_t pos = 0;
    for (int e = 0; e < n_expert; ++e) {
        int32_t cnt = 0;
        const size_t base = static_cast<size_t>(e) * N_WORDS;
        for (int w = 0; w < N_WORDS; ++w) {
            cnt += static_cast<int32_t>(std::popcount(bm[base + w]));
        }
        expert_off[e + 1] = pos + cnt;
        if (cnt > 0) {
            for (int w = 0; w < N_WORDS; ++w) {
                uint32_t bits = bm[base + w];
                while (bits != 0u) {
                    const int bit = std::countr_zero(bits);
                    bits &= (bits - 1u);
                    const int32_t s = (w << 5) + bit;
                    sorted_slots[pos] = s;
                    slot_map[s] = pos;
                    row_expert[pos] = e;
                    ++pos;
                }
            }
        }
    }
    for (int s = pos; s < n_slots; ++s) {
        sorted_slots[s] = -1;
        row_expert[s] = -1;
    }
}

template <int K_CAP, int N_WORDS>
inline uint32_t bitmask_pack_unique_host(
    const int32_t* expert_ids,
    MoeDedupEntry* entries,
    int n_slots,
    int n_expert) noexcept {
    static_assert(K_CAP == 2 || K_CAP == 4 || K_CAP == 8, "K_CAP must be 2, 4, or 8");
    constexpr int kMaxBuckets = 513; // n_expert <= 512 + 1 invalid bin
    if (n_expert <= 0 || n_expert > 512 || n_slots < 0 || n_slots > N_WORDS * 32) return 0u;

    const uint32_t ne = static_cast<uint32_t>(n_expert);
    const uint32_t n_buckets = ne + 1u;
    std::array<uint32_t, kMaxBuckets * N_WORDS> bm{};

    for (uint32_t s = 0u; s < static_cast<uint32_t>(n_slots); ++s) {
        const int32_t raw = expert_ids[s];
        const uint32_t b = (raw >= 0 && static_cast<uint32_t>(raw) < ne) ? static_cast<uint32_t>(raw) : ne;
        bm[static_cast<size_t>(b) * N_WORDS + (s >> 5u)] |= (1u << (s & 31u));
    }

    uint32_t tot_hi = 0u;
    uint32_t tot_lo = 0u;
    std::array<uint32_t, kMaxBuckets> hi_off{};
    std::array<uint32_t, kMaxBuckets> lo_off{};
    for (uint32_t b = 0u; b < n_buckets; ++b) {
        uint32_t c = 0u;
        const size_t base = static_cast<size_t>(b) * N_WORDS;
        for (int w = 0; w < N_WORDS; ++w) {
            c += static_cast<uint32_t>(std::popcount(bm[base + w]));
        }
        hi_off[b] = tot_hi;
        lo_off[b] = tot_lo;
        if (c > 0u) {
            const uint32_t full = c / static_cast<uint32_t>(K_CAP);
            const uint32_t rem = c % static_cast<uint32_t>(K_CAP);
            tot_hi += full + (rem >= 2u ? 1u : 0u);
            tot_lo += (rem == 1u ? 1u : 0u);
        }
    }

    for (uint32_t b = 0u; b < n_buckets; ++b) {
        uint32_t out_hi = hi_off[b];
        uint32_t out_lo = tot_hi + lo_off[b];
        const int32_t eid = (b < ne) ? static_cast<int32_t>(b) : -1;
        uint32_t chunk_cnt = 0u;
        uint32_t packed = 0u;
        uint32_t packed_hi = 0u;
        const size_t base = static_cast<size_t>(b) * N_WORDS;
        for (int w = 0; w < N_WORDS; ++w) {
            uint32_t bits = bm[base + w];
            while (bits != 0u) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(bits));
                bits &= (bits - 1u);
                const uint32_t slot = (static_cast<uint32_t>(w) << 5u) + bit;
                if (chunk_cnt < 4u) {
                    packed |= (slot & 0xFFu) << (chunk_cnt * 8u);
                } else {
                    packed_hi |= (slot & 0xFFu) << ((chunk_cnt - 4u) * 8u);
                }
                ++chunk_cnt;
                if (chunk_cnt == static_cast<uint32_t>(K_CAP)) {
                    const uint32_t idx = (K_CAP >= 2) ? out_hi++ : out_lo++;
                    entries[idx] = MoeDedupEntry{eid, chunk_cnt, packed, packed_hi};
                    chunk_cnt = 0u;
                    packed = 0u;
                    packed_hi = 0u;
                }
            }
        }
        if (chunk_cnt > 0u) {
            const uint32_t idx = (chunk_cnt >= 2u) ? out_hi++ : out_lo++;
            entries[idx] = MoeDedupEntry{eid, chunk_cnt, packed, packed_hi};
        }
    }
    return tot_hi + tot_lo;
}

template <int K_CAP, int N_WORDS>
inline uint32_t moe_route_and_pack_dedup_host(
    const float* logits,
    int32_t* ids,
    float* weights,
    MoeBitmaskCsrWorkspace& ws,
    int B,
    int n_expert,
    int top_k,
    bool norm,
    float scale) noexcept {
    static_assert(K_CAP == 2 || K_CAP == 4 || K_CAP == 8, "K_CAP must be 2, 4, or 8");
    if (!logits || !ids || !weights || !ws.valid_for_dedup(B, n_expert, top_k)) return 0u;
    const int n_slots = B * top_k;
    if (n_slots > N_WORDS * 32) return 0u;

    for (int tok = 0; tok < B; ++tok) {
        const float* row = logits + static_cast<size_t>(tok) * static_cast<size_t>(n_expert);
        std::array<bool, kMaxSmallBatchExperts> used{};
        std::array<float, 32> sel_logit{};
        float max_l = -3.402823466e+38f;
        for (int k = 0; k < top_k; ++k) {
            float best_v = -3.402823466e+38f;
            int32_t best_e = n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (used[static_cast<size_t>(e)]) continue;
                const float v = row[e];
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            if (best_e < n_expert) used[static_cast<size_t>(best_e)] = true;
            if (k == 0) max_l = best_v;
            const size_t slot = static_cast<size_t>(tok * top_k + k);
            ids[slot] = (best_e < n_expert) ? best_e : -1;
            sel_logit[static_cast<size_t>(k)] = best_v;
        }
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float w = std::exp(sel_logit[static_cast<size_t>(k)] - max_l);
            weights[static_cast<size_t>(tok * top_k + k)] = w;
            w_sum += w;
        }
        for (int k = 0; k < top_k; ++k) {
            const size_t slot = static_cast<size_t>(tok * top_k + k);
            const float w = weights[slot];
            weights[slot] = (norm && w_sum > 0.0f) ? (w / w_sum) * scale : w * scale;
        }
    }

    const uint32_t n_ent = bitmask_pack_unique_host<K_CAP, N_WORDS>(
        ids, ws.entries, n_slots, n_expert);
    *ws.n_entries = n_ent;
    return n_ent;
}

// ============================================================================
// AMD gfx1101 (Wave32) HIP Device Kernels
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gfx1101_moe_smallbatch_bitmask_csr.cuh requires Wave32");
#endif

__device__ __forceinline__ uint32_t wave32_inclusive_scan_u32(uint32_t v, int lane) {
    uint32_t t;
    t = __shfl_up(v, 1, 32);  if (lane >= 1)  v += t;
    t = __shfl_up(v, 2, 32);  if (lane >= 2)  v += t;
    t = __shfl_up(v, 4, 32);  if (lane >= 4)  v += t;
    t = __shfl_up(v, 8, 32);  if (lane >= 8)  v += t;
    t = __shfl_up(v, 16, 32); if (lane >= 16) v += t;
    return v;
}

// Work-group inclusive scan over 256 threads (8 wave32 wavefronts).
__device__ __forceinline__ uint32_t wg256_wave32_inclusive_scan_u32(
    uint32_t v, int tid, uint32_t* s_wave_sum) {
    const int lane = tid & 31;
    const int wid = tid >> 5;
    uint32_t scan = wave32_inclusive_scan_u32(v, lane);
    if (lane == 31) s_wave_sum[wid] = scan;
    __syncthreads();
    if (wid == 0) {
        uint32_t wv = (lane < 8) ? s_wave_sum[lane] : 0u;
        wv = wave32_inclusive_scan_u32(wv, lane);
        if (lane < 8) s_wave_sum[lane] = wv;
    }
    __syncthreads();
    if (wid > 0) scan += s_wave_sum[wid - 1];
    return scan;
}

__device__ __forceinline__ int32_t wg256_wave32_inclusive_scan_i32(
    int32_t v, int tid, uint32_t* s_wave_sum) {
    return static_cast<int32_t>(
        wg256_wave32_inclusive_scan_u32(static_cast<uint32_t>(v), tid, s_wave_sum));
}

// Shared O(n_slots) bitmask + __popc + packed (hi<<16|lo) scan + __ffs emitter.
// Caller guarantees s_bm[0..(n_expert+1)*N_WORDS) is finalized and synchronized.
template <int K_CAP, int N_WORDS>
__device__ __forceinline__ void bitmask_pack_unique_from_lds(
    uint32_t tid,
    uint32_t n_expert,
    uint32_t* d_n_entries,
    MoeDedupEntry* entries,
    const uint32_t* s_bm,
    uint32_t* s_wave_sum) {
    static_assert(K_CAP == 2 || K_CAP == 4 || K_CAP == 8, "K_CAP must be 2, 4, or 8");
    constexpr uint32_t kWg = 256u;
    constexpr int kPasses = 3; // covers n_expert <= 512 (n_buckets <= 513 <= 768)
    const uint32_t n_buckets = n_expert + 1u;

    uint32_t m[kPasses][N_WORDS]{};
    uint32_t cnt_p[kPasses]{};
    uint32_t my_hi = 0u;
    uint32_t my_lo = 0u;

#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const uint32_t b = tid + static_cast<uint32_t>(p) * kWg;
        if (b < n_buckets) {
            uint32_t c = 0u;
            const uint32_t base = b * static_cast<uint32_t>(N_WORDS);
#pragma unroll
            for (int w = 0; w < N_WORDS; ++w) {
                const uint32_t v = s_bm[base + static_cast<uint32_t>(w)];
                m[p][w] = v;
                c += static_cast<uint32_t>(__popc(v));
            }
            cnt_p[p] = c;
            if (c > 0u) {
                const uint32_t full = c / static_cast<uint32_t>(K_CAP);
                const uint32_t rem = c % static_cast<uint32_t>(K_CAP);
                my_hi += full + (rem >= 2u ? 1u : 0u);
                my_lo += (rem == 1u ? 1u : 0u);
            }
        }
    }

    const uint32_t hl = (my_hi << 16u) | my_lo;
    const uint32_t inc = wg256_wave32_inclusive_scan_u32(hl, static_cast<int>(tid), s_wave_sum);
    if (tid == kWg - 1u) s_wave_sum[0] = inc;
    __syncthreads();
    const uint32_t tot = s_wave_sum[0];
    const uint32_t tot_hi = tot >> 16u;
    const uint32_t tot_lo = tot & 0xFFFFu;
    uint32_t out_hi = (inc >> 16u) - my_hi;
    uint32_t out_lo = tot_hi + (inc & 0xFFFFu) - my_lo;

#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        if (cnt_p[p] > 0u) {
            const uint32_t b = tid + static_cast<uint32_t>(p) * kWg;
            const int32_t eid = (b < n_expert) ? static_cast<int32_t>(b) : -1;
            uint32_t chunk_cnt = 0u;
            uint32_t packed = 0u;
            uint32_t packed_hi = 0u;
#pragma unroll
            for (int w = 0; w < N_WORDS; ++w) {
                uint32_t bits = m[p][w];
                while (bits != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
                    bits &= (bits - 1u);
                    const uint32_t slot = (static_cast<uint32_t>(w) << 5u) + bit;
                    if (chunk_cnt < 4u) {
                        packed |= (slot & 0xFFu) << (chunk_cnt * 8u);
                    } else {
                        packed_hi |= (slot & 0xFFu) << ((chunk_cnt - 4u) * 8u);
                    }
                    ++chunk_cnt;
                    if (chunk_cnt == static_cast<uint32_t>(K_CAP)) {
                        const uint32_t idx = (K_CAP >= 2) ? out_hi++ : out_lo++;
                        entries[idx] = MoeDedupEntry{eid, chunk_cnt, packed, packed_hi};
                        chunk_cnt = 0u;
                        packed = 0u;
                        packed_hi = 0u;
                    }
                }
            }
            if (chunk_cnt > 0u) {
                const uint32_t idx = (chunk_cnt >= 2u) ? out_hi++ : out_lo++;
                entries[idx] = MoeDedupEntry{eid, chunk_cnt, packed, packed_hi};
            }
        }
    }
    if (tid == 0u) {
        *d_n_entries = tot_hi + tot_lo;
    }
}

// 1-dispatch small-batch CSR builder (n_expert <= 512, n_slots <= 256).
// Single work-group of 256 threads; zero global atomics, zero dynamic alloc.
template <int N_WORDS>
__global__ void __launch_bounds__(256, 2) moe_small_batch_csr_wave32(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ expert_off,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ slot_map,
    int32_t* __restrict__ row_expert,
    int n_slots,
    int n_expert) {
    static_assert(N_WORDS >= 1 && N_WORDS <= 8, "N_WORDS must be 1..8 (n_slots <= 256)");
    constexpr int kWg = 256;
    __shared__ __align__(16) uint32_t s_bm[512 * N_WORDS];
    __shared__ __align__(16) uint32_t s_wave_sum[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int total_words = n_expert * N_WORDS;
    for (int i = tid; i < total_words; i += kWg) s_bm[i] = 0u;
    __syncthreads();

    if (tid < n_slots) {
        const int32_t e = expert_ids[tid];
        if (e >= 0 && e < n_expert) {
            const uint32_t utid = static_cast<uint32_t>(tid);
            atomicOr(&s_bm[e * N_WORDS + static_cast<int>(utid >> 5u)], 1u << (utid & 31u));
        } else {
            slot_map[tid] = -1;
        }
    }
    __syncthreads();

    int32_t carry = 0;
    for (int base = 0; base < n_expert; base += kWg) {
        const int e = base + tid;
        uint32_t m[N_WORDS]{};
        int32_t cnt = 0;
        if (e < n_expert) {
            const int bm_base = e * N_WORDS;
#pragma unroll
            for (int w = 0; w < N_WORDS; ++w) {
                const uint32_t v = s_bm[bm_base + w];
                m[w] = v;
                cnt += __popc(v);
            }
        }
        const int32_t inc = wg256_wave32_inclusive_scan_i32(cnt, tid, s_wave_sum);
        const int32_t end_off = carry + inc;
        const int32_t start_off = end_off - cnt;
        if (base == 0 && tid == 0) expert_off[0] = 0;
        if (e < n_expert) {
            expert_off[e + 1] = end_off;
            if (cnt > 0) {
                int32_t pos = start_off;
#pragma unroll
                for (int w = 0; w < N_WORDS; ++w) {
                    uint32_t bits = m[w];
                    while (bits != 0u) {
                        const int bit = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        const int32_t s = (w << 5) + bit;
                        sorted_slots[pos] = s;
                        slot_map[s] = pos;
                        row_expert[pos] = e;
                        ++pos;
                    }
                }
            }
        }
        if (tid == kWg - 1) s_wave_sum[0] = static_cast<uint32_t>(end_off);
        __syncthreads();
        carry = static_cast<int32_t>(s_wave_sum[0]);
        __syncthreads();
    }
    if (tid < n_slots && tid >= carry) {
        sorted_slots[tid] = -1;
        row_expert[tid] = -1;
    }
}

// Standalone bitmask+popcount dedup packer (n_expert <= 512, n_slots <= 128).
template <int K_CAP, int N_WORDS>
__global__ void __launch_bounds__(256, 2) moe_direct_pack_unique_bitmask_wave32(
    const int32_t* __restrict__ expert_ids,
    uint32_t* __restrict__ d_n_entries,
    MoeDedupEntry* __restrict__ entries,
    uint32_t n_slots,
    uint32_t n_expert) {
    static_assert(N_WORDS == 2 || N_WORDS == 4, "N_WORDS must be 2 (<=64) or 4 (<=128)");
    constexpr uint32_t kWg = 256u;
    __shared__ __align__(16) uint32_t s_bm[513 * N_WORDS];
    __shared__ __align__(16) uint32_t s_wave_sum[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t total_words = (n_expert + 1u) * static_cast<uint32_t>(N_WORDS);
    for (uint32_t i = tid; i < total_words; i += kWg) s_bm[i] = 0u;
    __syncthreads();

    if (tid < n_slots) {
        const int32_t raw = expert_ids[tid];
        const uint32_t b = (raw >= 0 && static_cast<uint32_t>(raw) < n_expert)
            ? static_cast<uint32_t>(raw)
            : n_expert;
        atomicOr(&s_bm[b * static_cast<uint32_t>(N_WORDS) + (tid >> 5u)], 1u << (tid & 31u));
    }
    __syncthreads();

    bitmask_pack_unique_from_lds<K_CAP, N_WORDS>(
        tid, n_expert, d_n_entries, entries, s_bm, s_wave_sum);
}

// Fused 1-dispatch router top-K + LDS bitmask/popcount dedup packing for wave32.
// Constraints: T = 1..16, T * top_k <= 128, n_expert <= 512, top_k <= 32.
template <int NPL, int K_CAP, int N_WORDS>
__global__ void __launch_bounds__(256, 2) moe_route_and_pack_dedup_wave32(
    const float* __restrict__ logits,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    uint32_t* __restrict__ d_n_entries,
    MoeDedupEntry* __restrict__ entries,
    int T,
    int n_expert,
    int top_k,
    bool norm,
    float scale) {
    static_assert(N_WORDS == 2 || N_WORDS == 4, "N_WORDS must be 2 (<=64) or 4 (<=128)");
    static_assert(NPL >= 1 && NPL <= 16, "NPL must cover n_expert <= 512 on wave32");
    constexpr uint32_t kWg = 256u;
    constexpr int kWaves = 8; // 256 / 32
    __shared__ __align__(16) uint32_t s_bm[513 * N_WORDS];
    __shared__ __align__(16) uint32_t s_wave_sum[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t ne = static_cast<uint32_t>(n_expert);
    const uint32_t total_words = (ne + 1u) * static_cast<uint32_t>(N_WORDS);
    for (uint32_t i = tid; i < total_words; i += kWg) s_bm[i] = 0u;
    __syncthreads();

    const int wave_id = static_cast<int>(tid >> 5u);
    const int lane = static_cast<int>(tid & 31u);
    for (int tok = wave_id; tok < T; tok += kWaves) {
        const float* row_logits = logits + static_cast<size_t>(tok) * static_cast<size_t>(n_expert);
        float vals[NPL];
        int32_t eids[NPL];
#pragma unroll
        for (int i = 0; i < NPL; ++i) {
            const int e = lane + i * 32;
            eids[i] = e;
            vals[i] = (e < n_expert) ? row_logits[e] : -3.402823466e+38f;
        }

        int32_t my_id = -1;
        float my_logit = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_v = -3.402823466e+38f;
            int32_t best_e = n_expert;
#pragma unroll
            for (int i = 0; i < NPL; ++i) {
                if (vals[i] > best_v || (vals[i] == best_v && eids[i] < best_e)) {
                    best_v = vals[i];
                    best_e = eids[i];
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down(best_v, off, 32);
                const int32_t oe = __shfl_down(best_e, off, 32);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            const int32_t win_e = __shfl(best_e, 0, 32);
            const float win_v = __shfl(best_v, 0, 32);
            if (lane == k) {
                my_id = win_e;
                my_logit = win_v;
            }
#pragma unroll
            for (int i = 0; i < NPL; ++i) {
                if (eids[i] == win_e) vals[i] = -3.402823466e+38f;
            }
        }

        // Softmax over selected top_k lanes.
        float w = 0.0f;
        if (lane < top_k) {
            const float max_l = __shfl(my_logit, 0, 32);
            w = expf(my_logit - max_l);
        }
        float w_sum = w;
        for (int off = 16; off > 0; off >>= 1) w_sum += __shfl_down(w_sum, off, 32);
        w_sum = __shfl(w_sum, 0, 32);
        if (lane < top_k) {
            const float out_w = (norm && w_sum > 0.0f) ? (w / w_sum) * scale : w * scale;
            const size_t slot = static_cast<size_t>(tok * top_k + lane);
            ids[slot] = my_id;
            weights[slot] = out_w;
            const uint32_t b = (my_id >= 0 && static_cast<uint32_t>(my_id) < ne)
                ? static_cast<uint32_t>(my_id)
                : ne;
            atomicOr(&s_bm[b * static_cast<uint32_t>(N_WORDS) + (static_cast<uint32_t>(slot) >> 5u)],
                     1u << (static_cast<uint32_t>(slot) & 31u));
        }
    }
    __syncthreads();

    bitmask_pack_unique_from_lds<K_CAP, N_WORDS>(
        tid, ne, d_n_entries, entries, s_bm, s_wave_sum);
}

// Graph-capture-safe dispatch helpers: caller owns workspace, ZERO hipMalloc,
// ZERO static float* s_scratch. Opt-in via STRATA_MOE_BITMASK_CSR=1.
inline bool dispatch_moe_smallbatch_csr_wave32(
    const int32_t* expert_ids,
    MoeBitmaskCsrWorkspace& ws,
    int n_slots,
    int n_expert,
    hipStream_t stream) noexcept {
    if (!moe_bitmask_csr_enabled()) return false;
    if (!expert_ids || !ws.valid_for_csr(n_slots, n_expert)) return false;
    if (n_slots <= 64) {
        moe_small_batch_csr_wave32<2><<<1, 256, 0, stream>>>(
            expert_ids, ws.expert_off, ws.sorted_slots, ws.slot_map, ws.row_expert,
            n_slots, n_expert);
        return true;
    }
    if (n_slots <= 128) {
        moe_small_batch_csr_wave32<4><<<1, 256, 0, stream>>>(
            expert_ids, ws.expert_off, ws.sorted_slots, ws.slot_map, ws.row_expert,
            n_slots, n_expert);
        return true;
    }
    if (n_slots <= 256) {
        moe_small_batch_csr_wave32<8><<<1, 256, 0, stream>>>(
            expert_ids, ws.expert_off, ws.sorted_slots, ws.slot_map, ws.row_expert,
            n_slots, n_expert);
        return true;
    }
    return false;
}

template <int K_CAP = 8>
inline bool dispatch_moe_route_and_pack_dedup_wave32(
    const float* logits,
    int32_t* ids,
    float* weights,
    MoeBitmaskCsrWorkspace& ws,
    int B,
    int n_expert,
    int top_k,
    bool norm,
    float scale,
    hipStream_t stream) noexcept {
    static_assert(K_CAP == 2 || K_CAP == 4 || K_CAP == 8, "K_CAP must be 2, 4, or 8");
    if (!moe_bitmask_csr_enabled()) return false;
    if (!logits || !ids || !weights || !ws.valid_for_dedup(B, n_expert, top_k)) return false;
#if defined(STRATA_MOE_HAS_EXT_WAVE3)
    const auto gate_plan = ::strata::gfx1101::ext_wave3::plan_moe_gate_wave32(
        static_cast<uint32_t>(B), static_cast<uint32_t>(n_expert));
    if (gate_plan.waves_needed == 0U) return false;
#endif
    const int n_slots = B * top_k;
    const bool nw2 = (n_slots <= 64);

    if (n_expert <= 128) {
        if (nw2) {
            moe_route_and_pack_dedup_wave32<4, K_CAP, 2><<<1, 256, 0, stream>>>(
                logits, ids, weights, ws.n_entries, ws.entries, B, n_expert, top_k, norm, scale);
        } else {
            moe_route_and_pack_dedup_wave32<4, K_CAP, 4><<<1, 256, 0, stream>>>(
                logits, ids, weights, ws.n_entries, ws.entries, B, n_expert, top_k, norm, scale);
        }
        return true;
    }
    if (n_expert <= 256) {
        if (nw2) {
            moe_route_and_pack_dedup_wave32<8, K_CAP, 2><<<1, 256, 0, stream>>>(
                logits, ids, weights, ws.n_entries, ws.entries, B, n_expert, top_k, norm, scale);
        } else {
            moe_route_and_pack_dedup_wave32<8, K_CAP, 4><<<1, 256, 0, stream>>>(
                logits, ids, weights, ws.n_entries, ws.entries, B, n_expert, top_k, norm, scale);
        }
        return true;
    }
    if (n_expert <= 512) {
        if (nw2) {
            moe_route_and_pack_dedup_wave32<16, K_CAP, 2><<<1, 256, 0, stream>>>(
                logits, ids, weights, ws.n_entries, ws.entries, B, n_expert, top_k, norm, scale);
        } else {
            moe_route_and_pack_dedup_wave32<16, K_CAP, 4><<<1, 256, 0, stream>>>(
                logits, ids, weights, ws.n_entries, ws.entries, B, n_expert, top_k, norm, scale);
        }
        return true;
    }
    return false;
}

#endif // __HIP_PLATFORM_AMD__

} // namespace strata::kernels::gfx1101_moe
