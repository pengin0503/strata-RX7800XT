#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/ngram/cuda_ple_sm86.h"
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
// Match the old CUDA kernel's positive-zero IQ4_NL representation.
inline void cuda_ple_zero_raw(uint8_t* row, uint32_t row_bytes, int32_t format) noexcept {
    std::memset(row,0,row_bytes);
    if (format==STRATA_PLE_CUDA_FMT_IQ4_NL)
        for (uint32_t i=0; i<row_bytes; i+=18) std::memset(row+i+2,0x88,16);
}
} // namespace strata::ngram
