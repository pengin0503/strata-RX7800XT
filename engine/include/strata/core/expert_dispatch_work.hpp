#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core::detail {

// Window admission already bounded rows by Capacity and tokens by 16.
template <size_t Capacity>
struct CpuExpertRows {
    std::array<uint16_t, Capacity> index;
    int size = 0;
    uint32_t tokens = 0;

    CpuExpertRows(const int32_t* kind, int64_t nt, int64_t k) {
        if (kind == nullptr) return;   // the host plan already accounts for every row
        int i = 0;
        for (int t = 0; t < nt; ++t) {
            const int before = size;
            const int end = i + int(k);
            for (; i < end; ++i)
                if (kind[i] == -1) index[size++] = uint16_t(i);
            if (size != before) tokens |= uint32_t{1} << t;
        }
    }
};

inline bool host_plan_covers_every_row(int64_t rows, int host_planned, bool gpu_zeroes,
                                        bool peer, int remote_count) {
    return gpu_zeroes && !peer && remote_count == 0 && host_planned == rows;
}

// Preserve row order across all experts a wait released together. Rows
// already computed, GPU-owned or never deferred don't enter later passes.
template <size_t Capacity>
struct PendingExpertRows {
    struct Row { uint16_t row, expert_slot; };
    std::array<Row, Capacity> rows;
    int size = 0;

    void add(int row, int expert_slot) {
        rows[size++] = {uint16_t(row), uint16_t(expert_slot)};
    }

    template <class Process>
    bool drain(const uint8_t* states, Process&& process) {
        int remaining = 0;
        for (int i = 0; i < size; ++i) {
            const Row item = rows[i];
            if (states[item.expert_slot] == 2) {
                if (!process(item.row)) return false;
            } else {
                if (remaining != i) rows[remaining] = item;
                ++remaining;
            }
        }
        size = remaining;
        return true;
    }
};

struct ColdBatchState {
    bool left = false;
    bool landed = false;
};

inline ColdBatchState settle_cold_batch(uint8_t* states, int64_t count, bool consumed_landed) {
    ColdBatchState result;
    for (int64_t i = 0; i < count; ++i) {
        if (states[i] == 1) result.left = true;
        else if (states[i] == 2) {
            if (consumed_landed) states[i] = 3;
            else result.left = result.landed = true;
        }
    }
    return result;
}

// No persistent mark table or cleanup pass for Swift's 256 experts. On
// larger geometries the same dense bitset reuses the dispatch's allocation.
class WindowRoutedExperts {
    std::array<uint64_t, 8> inline_marks_{};
    uint64_t* marks_ = inline_marks_.data();

public:
    WindowRoutedExperts(size_t experts, std::vector<uint64_t>& overflow) {
        if (experts > inline_marks_.size() * 64) {
            overflow.assign(experts / 64 + size_t(experts % 64 != 0), 0);
            marks_ = overflow.data();
        }
    }
    WindowRoutedExperts(const WindowRoutedExperts&) = delete;
    WindowRoutedExperts& operator=(const WindowRoutedExperts&) = delete;
    void add(size_t e) { marks_[e / 64] |= uint64_t{1} << (e % 64); }
    bool has(size_t e) const { return (marks_[e / 64] >> (e % 64)) & 1; }
};

}  // namespace strata::core::detail
