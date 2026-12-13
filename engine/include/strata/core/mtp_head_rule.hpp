// include/strata/core/mtp_head_rule.hpp - the bytes of one row of the MTP draft head's subset buffer (src/core/mtp.cpp bind / make_q4_head).
//
// #5841: --mtp-q4 head|all rewrites the gathered subset in place as Q4_0 rows (n_embd / 32 * 18 bytes).  The buffer was sized for the head's own row, and a
// head in IQ4_XS (n_embd / 256 * 136 bytes: 1,360 against Q4_0's 1,440 at n_embd 2560) has the narrower row, so the host-to-device copy wrote 8.1 MiB past
// the buffer ("mtp: writing the draft head", exit 1).  The buffer takes the wider of the two rows.  Pure: no GPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::core {

/// RX 7800 XT (gfx1101) safe MALL pin cap (52 MiB out of 64 MiB Infinity Cache).
inline constexpr uint64_t kMtpHeadMallSafeCapBytes = 52ULL * 1024ULL * 1024ULL;

/// the bytes a subset row needs: the head's own row, or the Q4_0 row when --mtp-q4 rewrites the subset (and n_embd is a multiple of 32), whichever is wider
constexpr int64_t mtp_draft_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) noexcept {
    const int64_t clamped_head = head_row_bytes > 0 ? head_row_bytes : 0;
    int64_t q4_row = 0;
    if (q4_head && n_embd > 0 && (n_embd % 32) == 0) {
        const int64_t blocks = n_embd / 32;
        if (blocks <= std::numeric_limits<int64_t>::max() / 18) {
            q4_row = blocks * 18;
        }
    }
    return std::max(clamped_head, q4_row);
}

/// Overflow-safe total byte size for an MTP draft head subset buffer of `n_subset_rows`.
constexpr uint64_t mtp_draft_head_total_bytes(int64_t head_row_bytes, int64_t n_embd,
                                              int64_t n_subset_rows, bool q4_head) noexcept {
    if (n_subset_rows <= 0) return 0u;
    const int64_t row_cap = mtp_draft_head_row_cap(head_row_bytes, n_embd, q4_head);
    if (row_cap <= 0) return 0u;
    const uint64_t r = static_cast<uint64_t>(row_cap);
    const uint64_t n = static_cast<uint64_t>(n_subset_rows);
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (r > kMax / n) ? kMax : (r * n);
}

/// True when the MTP draft head subset fits inside the RX 7800 XT (gfx1101) safe MALL cap (<= 52 MiB).
constexpr bool mtp_draft_head_fits_mall(int64_t head_row_bytes, int64_t n_embd, int64_t n_subset_rows,
                                        bool q4_head, uint64_t mall_cap_bytes = kMtpHeadMallSafeCapBytes) noexcept {
    const uint64_t safe_cap = (mall_cap_bytes > kMtpHeadMallSafeCapBytes) ? kMtpHeadMallSafeCapBytes : mall_cap_bytes;
    const uint64_t total = mtp_draft_head_total_bytes(head_row_bytes, n_embd, n_subset_rows, q4_head);
    return total > 0u && total <= safe_cap;
}

}  // namespace strata::core
