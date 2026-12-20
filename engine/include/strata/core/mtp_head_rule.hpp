// include/strata/core/mtp_head_rule.hpp - the bytes of one row of the MTP draft head's subset buffer (src/core/mtp.cpp bind / make_q4_head).
//
// #5841: --mtp-q4 head|all rewrites the gathered subset in place as Q4_0 rows (n_embd / 32 * 18 bytes).  The buffer was sized for the head's own row, and a
// head in IQ4_XS (n_embd / 256 * 136 bytes: 1,360 against Q4_0's 1,440 at n_embd 2560) has the narrower row, so the host-to-device copy wrote 8.1 MiB past
// the buffer ("mtp: writing the draft head", exit 1).  The buffer takes the wider of the two rows.  Pure: no GPU.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

enum class MtpVocabSpan : uint8_t { unavailable, valid, too_large };
constexpr MtpVocabSpan mtp_vocab_span(uint64_t bytes, int64_t full_vocab) noexcept {
    if (!bytes || bytes % sizeof(int32_t) != 0) return MtpVocabSpan::unavailable;
    if (full_vocab < 1 || full_vocab > INT32_MAX || bytes / sizeof(int32_t) > uint64_t(full_vocab))
        return MtpVocabSpan::too_large;
    return MtpVocabSpan::valid;
}

// A slot may borrow the immutable subset but always owns its logits.
constexpr uint64_t mtp_logits_bytes(int rows, int64_t vocab, int64_t subset, bool compact) noexcept {
    if (rows < 1 || vocab < 1 || subset < 0 || subset > vocab) return 0;
    const auto width = uint64_t(compact && subset ? subset : vocab);
    if (width > SIZE_MAX / sizeof(float) / uint64_t(rows)) return 0;
    return width * sizeof(float) * uint64_t(rows);
}

inline int32_t mtp_host_token(const std::vector<int32_t>& ids, int64_t index) noexcept {
    return index >= 0 && uint64_t(index) < ids.size() ? ids[std::size_t(index)] : -1;
}

inline std::vector<int32_t> mtp_inverse_vocab(const std::vector<int32_t>& ids, int64_t vocab) {
    if (vocab < 1 || vocab > INT32_MAX || ids.empty() || ids.size() > uint64_t(vocab)) return {};
    std::vector<int32_t> inv(std::size_t(vocab), -1);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        if (id < 0 || id >= vocab) return {};
        if (inv[id] < 0) inv[id] = int32_t(i);   // first occurrence wins
    }
    return inv;
}

/// RX 7800 XT (gfx1101) safe MALL pin cap (52 MiB out of 64 MiB Infinity Cache).
inline constexpr uint64_t kMtpHeadMallSafeCapBytes = 52ULL * 1024ULL * 1024ULL;

/// the bytes a subset row needs: the head's own row, or the Q4_0 row when --mtp-q4 rewrites the subset (and n_embd is a multiple of 32), whichever is wider
constexpr int64_t mtp_draft_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) noexcept {
    const int64_t clamped_head = head_row_bytes > 0 ? head_row_bytes : 0;
    int64_t q4_row = 0;
    if (q4_head && n_embd > 0 && (n_embd % 32) == 0) {
        const int64_t blocks = n_embd / 32;
        constexpr int64_t kMaxI64 = (std::numeric_limits<int64_t>::max)();
        q4_row = (blocks <= kMaxI64 / 18) ? (blocks * 18) : kMaxI64;
    }
    return (std::max)(clamped_head, q4_row);
}

/// Overflow-safe total byte size for an MTP draft head subset buffer of `n_subset_rows`.
constexpr uint64_t mtp_draft_head_total_bytes(int64_t head_row_bytes, int64_t n_embd,
                                              int64_t n_subset_rows, bool q4_head) noexcept {
    if (n_subset_rows <= 0) return 0u;
    const int64_t row_cap = mtp_draft_head_row_cap(head_row_bytes, n_embd, q4_head);
    if (row_cap <= 0) return 0u;
    const uint64_t r = static_cast<uint64_t>(row_cap);
    const uint64_t n = static_cast<uint64_t>(n_subset_rows);
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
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
