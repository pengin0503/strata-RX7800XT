#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/ngram/cuda_ple_sm86.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::ngram {
inline size_t compact_cuda_ple_rows(const uint32_t* ids, size_t count, uint64_t vram_rows,
                                    uint32_t* selected, uint32_t* positions) noexcept {
    size_t n=0;
    for (size_t i=0; i<count; ++i) if (ids[i]<vram_rows) {
        selected[n]=ids[i]; positions[n]=static_cast<uint32_t>(i); ++n;
    }
    return n;
}
template<class Copy>
inline void scatter_cuda_ple_runs(const uint32_t* positions, size_t count, Copy copy) {
    for (size_t first=0; first<count;) {
        size_t end=first+1;
        while (end<count && uint64_t{positions[end]}==uint64_t{positions[first]}+end-first) ++end;
        copy(first,positions[first],end-first); first=end;
    }
}
// Per-chunk stable deduplication for immutable PLE rows. No allocations or
// full pairwise scans. 1/2-filled open-addressed table stores first indices,
// not a second copy of the row keys. Invalid rows share the same zero result.
template<size_t MaxRows>
struct CudaPleUniquePlan {
    static_assert(MaxRows > 0 && MaxRows < UINT16_MAX && (MaxRows & (MaxRows-1)) == 0);
    uint16_t first[MaxRows]{};
    uint16_t table[MaxRows*2]{};

    [[nodiscard]] size_t build(const uint32_t* ids, size_t count, uint64_t vram_rows,
                               uint64_t total_rows, uint32_t* selected, uint32_t* positions) noexcept {
        if (count > MaxRows) return 0;
        size_t cap=2;
        while (cap < count*2) cap*=2;
        std::fill_n(table,cap,UINT16_MAX);
        auto key = [total_rows](uint32_t id) { return id < total_rows ? id : UINT32_MAX; };
        size_t gpu=0;
        for (size_t i=0;i<count;++i) {
            const uint32_t k=key(ids[i]);
            // High bits of multiplicative hash followed by a bounded linear probe.
            const uint32_t h=k*0x9e3779b1u;
            size_t slot=(h^(h>>16)) & (cap-1);
            while (table[slot]!=UINT16_MAX && key(ids[table[slot]])!=k)
                slot=(slot+1)&(cap-1);
            if (table[slot]==UINT16_MAX) {
                table[slot]=static_cast<uint16_t>(i);
                if (ids[i]<vram_rows) {
                    selected[gpu]=ids[i]; positions[gpu]=static_cast<uint32_t>(i); ++gpu;
                }
            }
            first[i]=table[slot];
        }
        return gpu;
    }

    [[nodiscard]] bool is_first(size_t i) const noexcept { return first[i]==i; }

    template<class Copy>
    void scatter_duplicates(size_t count, Copy copy) const {
        for(size_t i=0;i<count;) {
            if (is_first(i)) { ++i; continue; }
            size_t end=i+1;
            while(end<count && !is_first(end) && first[end]==size_t{first[i]}+end-i) ++end;
            copy(first[i],i,end-i);
            i=end;
        }
    }
};

// Match the old CUDA kernel's positive-zero IQ4_NL representation.
inline void cuda_ple_zero_raw(uint8_t* row, uint32_t row_bytes, int32_t format) noexcept {
    std::memset(row,0,row_bytes);
    if (format==STRATA_PLE_CUDA_FMT_IQ4_NL)
        for (uint32_t i=0; i<row_bytes; i+=18) std::memset(row+i+2,0x88,16);
}
} // namespace strata::ngram
