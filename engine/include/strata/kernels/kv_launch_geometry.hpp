#pragma once
#include <cstdint>
#include <limits>

namespace strata::kernels {
// Kernel step width is int32. The launch cap is a workspace contract, not
// the live row count, and the last CTA must not spill beyond that cap.
constexpr int kv_step_chunk(int remaining, int planes) noexcept {
    return planes > 0 && remaining > 0 ?
        (remaining > 65535 / planes ? 65535 / planes : remaining) : 0;
}
constexpr uint32_t kv_gather_grid(int64_t ids, int64_t heads,
                                  int64_t units_per_head, int64_t units_per_block) noexcept {
    // Grid.x is limited to 2^31-1, not UINT32_MAX. Check before multiply.
    if (ids <= 0 || heads <= 0 || units_per_head <= 0 || units_per_block <= 0 ||
        ids > INT32_MAX || units_per_block > INT32_MAX) return 0;
    const uint64_t lim = uint64_t(INT32_MAX) * uint64_t(units_per_block);
    if (uint64_t(heads) > lim / uint64_t(units_per_head)) return 0;
    const uint64_t units = uint64_t(heads) * uint64_t(units_per_head);
    if (uint64_t(ids) > lim / units) return 0;
    return uint32_t((uint64_t(ids) * units - 1) / uint64_t(units_per_block) + 1);
}
} // namespace strata::kernels
