#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::core {

// A pair of pinned bounce pieces is enough for overlapped D2H and host
// memcpy, regardless of how large the device checkpoint is.
inline constexpr size_t kCheckpointDmaPiece = size_t{4} << 20;
inline constexpr size_t checkpoint_dma_pinned_bytes(size_t bytes) noexcept {
    return bytes < 2 * kCheckpointDmaPiece ? bytes : 2 * kCheckpointDmaPiece;
}

// submit(slot, host, offset, length) queues the device copy and records
// completion. wait(slot) completes that submission. The caller drains
// the stream on failure before either source or bounce is released.
template <class Submit, class Wait>
bool checkpoint_dma_ring_fill(uint8_t* dst, uint8_t* bounce, size_t bytes, Submit&& submit, Wait&& wait) {
    struct Pending { size_t offset = 0, length = 0; } pending[2];
    auto land = [&](size_t slot) {
        auto& p = pending[slot];
        if (!p.length) return true;
        if (!wait(slot)) return false;
        std::memcpy(dst + p.offset, bounce + slot * kCheckpointDmaPiece, p.length);
        p.length = 0;
        return true;
    };
    size_t slot = 0;
    for (size_t offset = 0; offset < bytes;) {
        if (!land(slot)) return false;
        const size_t n = (std::min)(kCheckpointDmaPiece, bytes - offset);
        if (!submit(slot, bounce + slot * kCheckpointDmaPiece, offset, n)) return false;
        pending[slot] = {offset, n};
        offset += n;
        slot ^= 1;
    }
    return land(slot) && land(slot ^ 1);
}

} // namespace strata::core
