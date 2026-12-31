#pragma once
// KFD Native Shared-Row Attention + Masked-V Zeroing (gfx1101, 0 HIP / 0 ROCr)
// Absolute 64-key split geometry shared identically by M=1 decode and M<=16 verify/tree,
// 4-Q-head shared KV tile reuse (27,904 B LDS <= 32 KiB, 2 CTAs/CU, 0 B scratch),
// and per-query-row Masked-V zeroing on partially visible boundary tiles only.

#include "../glimmer/hip/glimmer_shared_row_split.hpp"
#include "kfd_driver.hpp"
#if STRATA_HAS_LINUX_KFD_IOCTL_H
#include "kfd_hsaco_registry.hpp"
#endif
#include "pm4_ib_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace strata::kfd {

inline constexpr int32_t kSharedRowSplitKeys    = 64;   // 4 x 16-key WMMA tiles per split
inline constexpr int32_t kSharedRowTileKeys     = 16;   // RDNA3 WMMA 16x16x16
inline constexpr int32_t kSharedRowQHeadGroups  = 8;    // 32 Q-heads / 4 Q-heads per CTA
inline constexpr int32_t kSharedRowMinSplits    = 16;   // live_range <= 2048
inline constexpr int32_t kSharedRowMaxSplits    = 64;   // live_range > 2048
inline constexpr int32_t kSharedRowHeadDim      = 128;
inline constexpr int32_t kSharedRowNumQHeads    = 32;
inline constexpr int32_t kSharedRowSwaWindow    = 2048; // exact 32 x 64-key splits
inline constexpr uint32_t kSharedRowLdsBytes    = 27904u; // W12 upper bound; actual shared_row CTA uses 10,688 B

// Citri muse_prompt_attention.comp port: exact 2-run SWA ring position reconstruction,
// wrap-aware chunk skipping, and unmasked whole-tile fast-path predicates.
struct SwaRingChunkHelper {
    [[nodiscard]] static constexpr int32_t position_of(
        int32_t slot, int32_t last, int32_t ring) noexcept {
        if (last < 0 || ring <= 0 || slot < 0 || slot >= ring) return -1;
        const int32_t last_ring_slot = last % ring;
        const int32_t wrap_base = last - last_ring_slot;
        return (slot <= last_ring_slot) ? (slot + wrap_base) : (slot + wrap_base - ring);
    }

    [[nodiscard]] static constexpr bool run_visible(
        int32_t lo, int32_t hi, int32_t q_bottom, int32_t q_top, int32_t window) noexcept {
        return window > 0 && lo <= hi && lo <= q_top && (hi + window > q_bottom);
    }

    [[nodiscard]] static constexpr bool chunk_visible(
        int32_t chunk_slot, int32_t chunk_keys, int32_t last, int32_t ring,
        int32_t q_bottom, int32_t q_top, int32_t window) noexcept {
        if (last < 0 || ring <= 0 || chunk_keys <= 0 || window <= 0 ||
            chunk_slot < 0 || chunk_slot >= ring) {
            return false;
        }
        const int32_t last_ring_slot = last % ring;
        const int32_t stop = std::min(chunk_slot + chunk_keys - 1, ring - 1);
        const int32_t r0_hi = std::min(stop, last_ring_slot);
        if (chunk_slot <= r0_hi) {
            const int32_t lo = position_of(chunk_slot, last, ring);
            const int32_t hi = position_of(r0_hi, last, ring);
            if (run_visible(lo, hi, q_bottom, q_top, window)) return true;
        }
        const int32_t r1_lo = std::max(chunk_slot, last_ring_slot + 1);
        if (r1_lo <= stop && last >= ring) {
            const int32_t lo = position_of(r1_lo, last, ring);
            const int32_t hi = position_of(stop, last, ring);
            if (run_visible(lo, hi, q_bottom, q_top, window)) return true;
        }
        return false;
    }

    [[nodiscard]] static constexpr bool chunk_is_whole(
        int32_t chunk_slot, int32_t chunk_keys, int32_t last, int32_t ring,
        int32_t q_bottom, int32_t q_top, int32_t window) noexcept {
        if (last < 0 || ring <= 0 || chunk_keys <= 0 || window <= 0 ||
            chunk_slot < 0 || chunk_slot >= ring || chunk_keys > ring - chunk_slot) {
            return false;
        }
        const int32_t end_slot = chunk_slot + chunk_keys - 1;
        const int32_t last_ring_slot = last % ring;
        // Reject chunks straddling the wrap boundary or lying in unwritten tail before first wrap.
        if (chunk_slot <= last_ring_slot && end_slot > last_ring_slot) return false;
        if (last < ring && chunk_slot > last_ring_slot) return false;
        const int32_t lo = position_of(chunk_slot, last, ring);
        const int32_t hi = position_of(end_slot, last, ring);
        return lo >= 0 && hi >= lo && hi <= q_bottom && (q_top - lo) < window;
    }
};

// COv5 explicit kernarg struct for Pass 1 (64-key split attention).
struct alignas(8) SharedRowAttnSplitArgs {
    uint64_t q{0};             // [M, 32, 128] float
    uint64_t k_cache_f16{0};   // [kv_cap, 2, 128] uint16_t
    uint64_t v_cache_f16{0};   // [kv_cap, 2, 128] uint16_t
    uint64_t tree_k_f16{0};    // nullptr if linear; [16, 2, 128] if tree
    uint64_t tree_v_f16{0};    // nullptr if linear; [16, 2, 128] if tree
    uint64_t depth{0};         // nullptr if linear; [M] int32_t
    uint64_t masks{0};         // nullptr if linear; [M] uint16_t
    uint64_t part_o{0};        // [M, 32, num_splits, 128] float
    uint64_t part_m{0};        // [M, 32, num_splits] float
    uint64_t part_l{0};        // [M, 32, num_splits] float
    int32_t  m{1};
    int32_t  start_pos{0};
    int32_t  is_swa{0};
    int32_t  swa_window{kSharedRowSwaWindow};
    int32_t  kv_cap{kSharedRowSwaWindow};
    int32_t  num_splits{kSharedRowMinSplits};
    int32_t  is_tree{0};
    int32_t  pad0{0};
    uint64_t d_pos_ptr{0};     // optional device pointer overriding start_pos
};
static_assert(sizeof(SharedRowAttnSplitArgs) == 120);
static_assert(offsetof(SharedRowAttnSplitArgs, d_pos_ptr) == 0x70);

// COv5 explicit kernarg struct for Pass 2 (deterministic ascending split combine + sigmoid gate).
struct alignas(8) SharedRowAttnCombineArgs {
    uint64_t gate{0};          // [M, 32, 128] float
    uint64_t part_o{0};        // [M, 32, num_splits, 128] float
    uint64_t part_m{0};        // [M, 32, num_splits] float
    uint64_t part_l{0};        // [M, 32, num_splits] float
    uint64_t out_f32{0};       // [M, 32, 128] float (nullable)
    uint64_t out_f16{0};       // [M, 32, 128] uint16_t (nullable)
    int32_t  m{1};
    int32_t  num_splits{kSharedRowMinSplits};
};
static_assert(sizeof(SharedRowAttnCombineArgs) == 56);
static_assert(offsetof(SharedRowAttnCombineArgs, num_splits) == 0x34);

// Separate ABI type prevents a packed output pointer from being cast to FP16.
struct alignas(8) SharedRowAttnCombineI8Args {
    uint64_t gate{}, part_o{}, part_m{}, part_l{}, out_i8{}, out_scale{};
    int32_t m{1}, num_splits{kSharedRowMinSplits};
};
static_assert(sizeof(SharedRowAttnCombineI8Args)==56);
static_assert(offsetof(SharedRowAttnCombineI8Args,num_splits)==0x34);

// Sticky adaptive split selector: MUST be identical for M=1 decode and M=8/16 verify.
[[nodiscard]] constexpr int32_t select_shared_row_splits(
    int32_t is_swa, int32_t swa_window, int32_t max_context_or_pos) noexcept {
    const int32_t live = is_swa ? swa_window : max_context_or_pos;
    return (live <= kSharedRowSwaWindow) ? kSharedRowMinSplits : kSharedRowMaxSplits;
}

struct SharedRowScratchBytes {
    uint64_t output, stats, total;
};

// Only short row prefill and scalar decode use this scratch. Compressed
// global layers bypass the split kernel. Preserve the original split count
// for each active layer to keep floating-point reduction order unchanged.
[[nodiscard]] constexpr SharedRowScratchBytes shared_row_scratch_bytes(
    bool row_prefill, int32_t window, int32_t context, bool cold) noexcept {
    const auto splits = std::max(select_shared_row_splits(1, window, context),
                                 cold ? 0 : select_shared_row_splits(0, window, context));
    const uint64_t rows = row_prefill ? 16 : 1;
    const auto stats = rows * kSharedRowNumQHeads * splits * sizeof(float);
    const auto output = stats * kSharedRowHeadDim;
    return {output, stats, output + 2 * stats};
}

// Bind the existing gated GQA 16:1 kernel only when semantic geometry,
// precision and the split/combine scratch views agree. A new graph may reuse
// this operator, but another head ratio/rotary layout needs its own operator.
enum class SharedRowPrecision { F32QF16KV, Other };
enum class SharedRowGate { Sigmoid, None };
struct SharedRowGeometry {
    uint32_t q_heads, kv_heads, head_dim;
    SharedRowPrecision precision;
    SharedRowGate gate;
};
struct SharedRowDispatchPlan { uint32_t gx,gy,gz,combine_x,combine_y,combine_threads; };
[[nodiscard]] constexpr std::optional<SharedRowDispatchPlan> shared_row_attention_plan(
        SharedRowGeometry g, const SharedRowAttnSplitArgs& a, const SharedRowAttnCombineArgs& b,
        bool wave4=false) noexcept {
    if (g.q_heads!=kSharedRowNumQHeads || g.kv_heads!=2 || g.head_dim!=kSharedRowHeadDim ||
        g.precision!=SharedRowPrecision::F32QF16KV || g.gate!=SharedRowGate::Sigmoid ||
        a.m<1 || a.m>16 || a.m!=b.m || a.num_splits!=b.num_splits ||
        (a.num_splits!=kSharedRowMinSplits && a.num_splits!=kSharedRowMaxSplits) ||
        a.kv_cap<=0 || (a.is_swa!=0 && a.is_swa!=1) ||
        (a.is_swa && (a.swa_window<=0 || a.swa_window>a.kv_cap)) ||
        (a.is_tree!=0 && a.is_tree!=1) ||
        (a.is_tree && (!a.tree_k_f16 || !a.tree_v_f16 || !a.depth || !a.masks)) ||
        (!a.d_pos_ptr && a.start_pos<0) || !a.q || !a.k_cache_f16 || !a.v_cache_f16 ||
        !a.part_o || !a.part_m || !a.part_l || a.part_o!=b.part_o ||
        a.part_m!=b.part_m || a.part_l!=b.part_l || !b.gate || (!b.out_f32 && !b.out_f16)) return {};
    return SharedRowDispatchPlan{static_cast<uint32_t>(kSharedRowQHeadGroups),
        static_cast<uint32_t>((a.m+15)/16),static_cast<uint32_t>(a.num_splits),
        g.q_heads,static_cast<uint32_t>(b.m),wave4?32u:128u};
}

[[nodiscard]] constexpr std::optional<SharedRowDispatchPlan> shared_row_attention_plan(
        SharedRowGeometry g,const SharedRowAttnSplitArgs& a,const SharedRowAttnCombineI8Args& b,
        bool wave4) noexcept {
    if(!wave4||!b.out_i8||!b.out_scale||b.out_i8==b.out_scale)return {};
    // Reuse the shape/partial contract, not the output representation.
    return shared_row_attention_plan(g,a,SharedRowAttnCombineArgs{
        b.gate,b.part_o,b.part_m,b.part_l,b.out_i8,0,b.m,b.num_splits},true);
}

// The split-combine ABI can already finalize straight into binary16. Only
// use it when the chosen route and its downstream projection are known;
// legacy/cold producers retain their FP32 result plus the separate cast.
struct SharedRowOutputPlan {
    uint64_t out_f32, out_f16;
    bool separate_conversion;
};
[[nodiscard]] constexpr SharedRowOutputPlan shared_row_output_plan(
    bool requested, bool shared_route, bool compatible, uint64_t f32, uint64_t f16) noexcept {
    if (requested && shared_route && compatible && f16 && f16 != f32)
        return {0, f16, false};
    return {f32, 0, true};
}

using glimmer::df2_hip::shared_row::first_owned_split;
using glimmer::df2_hip::shared_row::publish_empty_split;

#if STRATA_HAS_LINUX_KFD_IOCTL_H
// Host-side PM4 StaticIB emitter for Pass 1 + optional overlapped mid-hook + barrier + Pass 2.
// Ensures both normal and deferred-gate paths share the exact same validated grid dimensions.
template <typename CombineArgs,typename MidHook>
[[nodiscard]] inline Result<void> emit_shared_row_attention_with_hook(
    pm4::StaticIB& ib,
    KernargArena& arena,
    const KfdDriver& drv,
    const elf::ResolvedKernel& rk_split,
    const elf::ResolvedKernel& rk_combine,
    SharedRowGeometry geometry,
    const SharedRowAttnSplitArgs& split_args,
    const CombineArgs& combine_args,
    MidHook&& mid_hook, bool wave4=false) {
    const auto plan=shared_row_attention_plan(geometry,split_args,combine_args,wave4);
    if(!plan || !rk_split.wave32 || !rk_combine.wave32)
        return make_error(KfdErrc::ParityMismatch, EINVAL, "Shared-row geometry, scratch view or kernel incompatible");
    if (auto r = HsacoRegistry::emit_kernel(
            ib, arena, drv, rk_split, plan->gx, plan->gy, plan->gz,
            128u, 1u, 1u, split_args, /*dynamic_lds_bytes=*/0u); !r) {
        return r;
    }
    if (!mid_hook()) {
        return make_error(KfdErrc::ParityMismatch, EIO, "Shared-row attention mid-hook failed");
    }
    ib.emit_intra_chain_barrier();
    return HsacoRegistry::emit_kernel(
        ib, arena, drv, rk_combine,
        plan->combine_x, plan->combine_y, 1u,
        plan->combine_threads, 1u, 1u,
        combine_args, /*dynamic_lds_bytes=*/0u);
}

template <typename CombineArgs>
[[nodiscard]] inline Result<void> emit_shared_row_attention(
    pm4::StaticIB& ib,
    KernargArena& arena,
    const KfdDriver& drv,
    const elf::ResolvedKernel& rk_split,
    const elf::ResolvedKernel& rk_combine,
    SharedRowGeometry geometry,
    const SharedRowAttnSplitArgs& split_args,
    const CombineArgs& combine_args, bool wave4=false) noexcept {
    return emit_shared_row_attention_with_hook(
        ib, arena, drv, rk_split, rk_combine, geometry, split_args, combine_args,
        []() noexcept { return true; },wave4);
}

#endif // STRATA_HAS_LINUX_KFD_IOCTL_H

// CPU reference for 64-key absolute split + Masked-V zeroing (used by hardware-free parity tests).
// Guarantees future/evicted V values (even NaN/Inf poison) are zeroed before PV accumulation.
inline void shared_row_split64_masked_v_ref(
    std::span<const float> q_vec,       // [head_dim]
    std::span<const float> k_ring,      // [kv_cap * head_dim]
    std::span<const float> v_ring,      // [kv_cap * head_dim]
    std::span<float> out_vec,           // [head_dim]
    int32_t qpos,
    int32_t is_swa,
    int32_t swa_window,
    int32_t kv_cap,
    int32_t num_splits,
    float scale) noexcept {
    const int32_t head_dim = static_cast<int32_t>(q_vec.size());
    const int32_t k_min = (is_swa && qpos >= swa_window) ? (qpos - swa_window + 1) : 0;
    const int32_t k_limit = (!is_swa && qpos >= kv_cap) ? (kv_cap - 1) : qpos;
    const int32_t s_begin = k_min / kSharedRowSplitKeys;
    const int32_t s_end = k_limit / kSharedRowSplitKeys;

    std::vector<float> part_o(static_cast<size_t>(num_splits) * static_cast<size_t>(head_dim), 0.0f);
    std::vector<float> part_m(static_cast<size_t>(num_splits), -1e30f);
    std::vector<float> part_l(static_cast<size_t>(num_splits), 0.0f);

    for (int32_t sid = 0; sid < num_splits; ++sid) {
        float m_acc = -1e30f;
        float l_acc = 0.0f;
        float* o_ptr = &part_o[static_cast<size_t>(sid) * static_cast<size_t>(head_dim)];
        for (int32_t s = first_owned_split(s_begin, sid, num_splits); s <= s_end; s += num_splits) {
            const int32_t split_k0 = s * kSharedRowSplitKeys;
            for (int32_t t = 0; t < 4; ++t) {
                const int32_t tile_k0 = split_k0 + t * kSharedRowTileKeys;
                const int32_t tile_k1 = tile_k0 + kSharedRowTileKeys - 1;
                if (tile_k1 < k_min || tile_k0 > k_limit) continue;
                const bool partial = (tile_k0 < k_min) || (tile_k1 > k_limit);
                for (int32_t r = 0; r < kSharedRowTileKeys; ++r) {
                    const int32_t kp = tile_k0 + r;
                    const bool valid = (kp >= k_min) && (kp <= k_limit);
                    if (!valid) continue; // Masked-V zeroing: never touch future/evicted V or K
                    const int32_t slot = is_swa ? (kp % kv_cap) : kp;
                    const float* kr = &k_ring[static_cast<size_t>(slot) * static_cast<size_t>(head_dim)];
                    const float* vr = &v_ring[static_cast<size_t>(slot) * static_cast<size_t>(head_dim)];
                    float dot = 0.0f;
                    for (int32_t d = 0; d < head_dim; ++d) dot += q_vec[static_cast<size_t>(d)] * kr[d];
                    dot *= scale;
                    const float m_new = std::max(m_acc, dot);
                    const float alpha = (l_acc == 0.0f) ? 0.0f : std::exp(m_acc - m_new);
                    const float p = std::exp(dot - m_new);
                    l_acc = l_acc * alpha + p;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        const float v_val = (partial && !valid) ? 0.0f : vr[d];
                        o_ptr[d] = o_ptr[d] * alpha + p * v_val;
                    }
                    m_acc = m_new;
                }
            }
        }
        part_m[static_cast<size_t>(sid)] = m_acc;
        part_l[static_cast<size_t>(sid)] = l_acc;
    }

    // Pass 2: deterministic ascending split merge
    float m_tot = -1e30f;
    float l_tot = 0.0f;
    std::fill(out_vec.begin(), out_vec.end(), 0.0f);
    for (int32_t sid = 0; sid < num_splits; ++sid) {
        const float pl = part_l[static_cast<size_t>(sid)];
        if (pl == 0.0f) continue;
        const float pm = part_m[static_cast<size_t>(sid)];
        const float m_new = std::max(m_tot, pm);
        const float a0 = (l_tot == 0.0f) ? 0.0f : std::exp(m_tot - m_new);
        const float a1 = std::exp(pm - m_new);
        const float* po = &part_o[static_cast<size_t>(sid) * static_cast<size_t>(head_dim)];
        for (int32_t d = 0; d < head_dim; ++d) {
            out_vec[static_cast<size_t>(d)] = out_vec[static_cast<size_t>(d)] * a0 + po[d] * a1;
        }
        l_tot = l_tot * a0 + pl * a1;
        m_tot = m_new;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (int32_t d = 0; d < head_dim; ++d) out_vec[static_cast<size_t>(d)] *= inv_l;
}

} // namespace strata::kfd
