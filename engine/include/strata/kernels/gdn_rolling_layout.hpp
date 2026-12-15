#pragma once

#include "strata/kernels/gdn_pairing.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::kernels::gdn_rolling {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_GDN_HD __host__ __device__
#else
#define STRATA_GDN_HD
#endif

struct Layout {
    int col, k, v;
    std::size_t stride, base;
};

// One four-wave CTA per 32 columns. Within a wave, lane r supplies
// the K for local row r to every column; V depends on the column.
STRATA_GDN_HD
constexpr Layout locate(int head, int block, int rg, int lane, int h_k, int h_v) {
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int col = block * 32 + lane;
    const std::size_t stride = (std::size_t) h_v * 128;
    return {col, 128 * (h_k + qh) + rg * 32 + lane, 128 * (2 * h_k + head) + col,
            stride, (std::size_t) rg * 32 * stride + head * 128};
}

// ---------------------------------------------------------------------------
// Zero-Copy Ring-Indexed Speculative GDN Commit/Rollback (RX 7800 XT gfx1101)
// ---------------------------------------------------------------------------
// Eliminates full GDN state snapshot copies across all 30 GDN layers during
// speculative decode. Speculative step t reads the committed state from
// `active_slot()` (step 0) and writes intermediate states into `slot_for_step(t + 1)`
// without mutating the committed slot.
//   - Commit: `commit_accept_count(n_keep)` advances `slot_index` in O(1) with
//     zero memory copies, preserving bit-exact state equivalence.
//   - Rollback: `rollback()` resets `pending_depth` in O(1) while leaving
//     `slot_index` pointing at the untouched committed state slot.

inline constexpr uint32_t kDefaultSpecRingSlots = 8u;
inline constexpr uint32_t kMaxSpecRingSlots = 32u;

struct GdnSpecRingSlot {
    uint32_t slot_index = 0u;
    uint32_t capacity = kDefaultSpecRingSlots;
    uint32_t pending_depth = 0u;
    uint32_t reserved = 0u;
    uint64_t generation = 0u;

    STRATA_GDN_HD constexpr bool valid() const {
        return capacity >= 2u && slot_index < capacity && pending_depth < capacity;
    }

    STRATA_GDN_HD constexpr bool is_pow2() const {
        return capacity >= 2u && (capacity & (capacity - 1u)) == 0u;
    }

    STRATA_GDN_HD constexpr uint32_t wrap(uint32_t idx) const {
        if (capacity < 2u) return 0u;
        return is_pow2() ? (idx & (capacity - 1u)) : (idx % capacity);
    }

    STRATA_GDN_HD constexpr uint32_t active_slot() const {
        return slot_index;
    }

    STRATA_GDN_HD constexpr uint32_t slot_for_step(uint32_t step) const {
        if (capacity < 2u) return 0u;
        const uint32_t step_mod = is_pow2() ? (step & (capacity - 1u)) : (step % capacity);
        const uint32_t sum = slot_index + step_mod;
        return sum >= capacity ? (sum - capacity) : sum;
    }

    STRATA_GDN_HD constexpr uint32_t speculative_slot(uint32_t offset) const {
        return slot_for_step(offset);
    }

    STRATA_GDN_HD constexpr bool stage_speculative(uint32_t depth) {
        if (!valid() || depth >= capacity) return false;
        pending_depth = depth;
        return true;
    }

    // O(1) zero-copy speculative commit: advances the committed slot pointer by
    // `accepted` steps modulo `capacity` without copying any GDN state tensors.
    STRATA_GDN_HD constexpr uint32_t commit_accept_count(uint32_t accepted) {
        if (!valid()) return 0u;
        slot_index = slot_for_step(accepted);
        pending_depth = 0u;
        ++generation;
        return slot_index;
    }

    // O(1) zero-copy speculative rollback: discards staged speculative slots
    // while keeping `slot_index` on the untouched committed slot.
    STRATA_GDN_HD constexpr uint32_t rollback() {
        if (!valid()) return 0u;
        pending_depth = 0u;
        ++generation;
        return slot_index;
    }
};

struct GdnSpecRingLayout {
    std::size_t layer_stride_elems = 0u;
    std::size_t slot_stride_elems = 0u;
    std::size_t conv_offset_elems = 0u;
    uint32_t capacity = kDefaultSpecRingSlots;
    uint32_t n_layers = 0u;

    STRATA_GDN_HD static constexpr std::size_t align_up_4(std::size_t elems) {
        return (elems + 3u) & ~std::size_t(3u);
    }

    STRATA_GDN_HD static constexpr GdnSpecRingLayout make_contiguous(
        uint32_t layers, uint32_t ring_capacity, int h_v, int conv_channels, int state_size = 128) {
        if (layers == 0u || ring_capacity < 2u || h_v <= 0 || conv_channels < 0 || state_size <= 0) {
            return {};
        }
        const std::size_t state_elems =
            static_cast<std::size_t>(state_size) * static_cast<std::size_t>(state_size) * static_cast<std::size_t>(h_v);
        const std::size_t conv_offset = align_up_4(state_elems);
        const std::size_t conv_elems = static_cast<std::size_t>(conv_channels) * 3u;
        const std::size_t slot_stride = align_up_4(conv_offset + conv_elems);
        const std::size_t layer_stride = static_cast<std::size_t>(ring_capacity) * slot_stride;
        return {layer_stride, slot_stride, conv_offset, ring_capacity, layers};
    }

    STRATA_GDN_HD constexpr bool valid() const {
        return capacity >= 2u && n_layers > 0u && slot_stride_elems > 0u &&
               (slot_stride_elems & 3u) == 0u && (conv_offset_elems & 3u) == 0u &&
               conv_offset_elems <= slot_stride_elems &&
               layer_stride_elems >= static_cast<std::size_t>(capacity) * slot_stride_elems;
    }

    STRATA_GDN_HD constexpr std::size_t total_elems() const {
        return static_cast<std::size_t>(n_layers) * layer_stride_elems;
    }

    STRATA_GDN_HD constexpr std::size_t slot_offset(uint32_t layer, uint32_t slot_idx) const {
        const uint32_t s = capacity >= 2u
                               ? (((capacity & (capacity - 1u)) == 0u) ? (slot_idx & (capacity - 1u)) : (slot_idx % capacity))
                               : 0u;
        return static_cast<std::size_t>(layer) * layer_stride_elems + static_cast<std::size_t>(s) * slot_stride_elems;
    }

    STRATA_GDN_HD constexpr float* state_ptr(float* base, uint32_t layer, uint32_t slot_idx) const {
        return base + slot_offset(layer, slot_idx);
    }

    STRATA_GDN_HD constexpr const float* const_state_ptr(const float* base, uint32_t layer, uint32_t slot_idx) const {
        return base + slot_offset(layer, slot_idx);
    }

    STRATA_GDN_HD constexpr float* conv_ptr(float* base, uint32_t layer, uint32_t slot_idx) const {
        return base + slot_offset(layer, slot_idx) + conv_offset_elems;
    }

    STRATA_GDN_HD constexpr const float* const_conv_ptr(const float* base, uint32_t layer, uint32_t slot_idx) const {
        return base + slot_offset(layer, slot_idx) + conv_offset_elems;
    }

    STRATA_GDN_HD constexpr float* active_state_ptr(float* base, uint32_t layer, const GdnSpecRingSlot& slot) const {
        return state_ptr(base, layer, slot.active_slot());
    }

    STRATA_GDN_HD constexpr float* step_state_ptr(float* base, uint32_t layer, const GdnSpecRingSlot& slot,
                                                  uint32_t step) const {
        return state_ptr(base, layer, slot.slot_for_step(step));
    }

    STRATA_GDN_HD constexpr float* active_conv_ptr(float* base, uint32_t layer, const GdnSpecRingSlot& slot) const {
        return conv_ptr(base, layer, slot.active_slot());
    }

    STRATA_GDN_HD constexpr float* step_conv_ptr(float* base, uint32_t layer, const GdnSpecRingSlot& slot,
                                                 uint32_t step) const {
        return conv_ptr(base, layer, slot.slot_for_step(step));
    }
};

#undef STRATA_GDN_HD

}  // namespace strata::kernels::gdn_rolling
