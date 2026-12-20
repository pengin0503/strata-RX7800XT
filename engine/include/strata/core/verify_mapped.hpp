#pragma once

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/swift_verify_positions.hpp"

#include <algorithm>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::core {

// Evaluated only during capture. Both options require an explicit opt-in;
// keep the existing global single-copy fallback a complete rollback.
inline bool verify_multi_copy(const char* name) {
#if defined(STRATA_USE_HIP)
    if (name == nullptr) return false;
    const char* v = std::getenv(name);
    const char* global = std::getenv("STRATA_MTP_MULTI_COPY");
    return v && std::strcmp(v, "1") == 0 && !(global && std::strcmp(global, "0") == 0);
#else
    (void) name;
    return false;
#endif
}

// Rows of one slot are contiguous by batch_rows_error. Each active slot
// therefore contributes one disjoint range; adjacent active slots can share
// a descriptor. Never copy inactive slots.
inline void copy_commit_ranges(const int* rows, int S, int64_t stride, int32_t* dst, const int32_t* src,
                               void* stream, bool multi) {
    using namespace strata::kernels;
    if (S <= 0 || stride <= 0 || rows == nullptr || dst == nullptr || src == nullptr) return;
    MappedCopy batch[8];
    int n = 0;
    int64_t last_slot = -1;
    auto flush = [&] {
        if (n == 1)
            copy_i32_from_mapped(static_cast<int32_t*>(batch[0].dst), static_cast<const int32_t*>(batch[0].src),
                                 batch[0].words, stream);
        else if (n > 1) copy_from_mapped_multi(batch, n, stream);
        n = 0;
    };
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0) continue;
        if (t && rows[t] == rows[t - 1]) continue;
        if (multi && n && static_cast<int64_t>(rows[t]) == last_slot + 1 &&
            batch[n - 1].words <= (std::numeric_limits<int64_t>::max)() - stride) {
            batch[n - 1].words += stride;
        } else {
            if (n == 8) flush();
            const size_t at = static_cast<size_t>(rows[t]) * static_cast<size_t>(stride);
            batch[n++] = {dst + at, src + at, stride};
        }
        last_slot = rows[t];
        if (!multi) flush();
    }
    flush();
}

// Capture each active slot's tail before the index append on the same
// stream. batch_rows_error guarantees disjoint runs within the group.
template <typename Source>
inline void copy_tail_snapshots(const int* rows, int first, int end, int64_t layers, int64_t layer,
                                int64_t width, float* dst, Source source, void* stream) {
    using namespace strata::kernels;
    if (first >= end || width <= 0 || layers <= 0 || layer < 0 || layer >= layers || rows == nullptr || dst == nullptr) return;
    MappedCopy batch[8];
    int n = 0;
    auto flush = [&] {
        if (n == 1)
            copy_from_mapped(static_cast<float*>(batch[0].dst), static_cast<const float*>(batch[0].src), width, stream);
        else if (n) copy_from_mapped_multi(batch, n, stream);
        n = 0;
    };
    for (int t = first; t < end; ++t) {
        if (rows[t] < 0) continue;
        if (t != first && rows[t] == rows[t - 1]) continue;
        batch[n++] = {dst + (static_cast<size_t>(rows[t]) * static_cast<size_t>(layers) + static_cast<size_t>(layer)) * static_cast<size_t>(width), source(t), width};
        if (n == 8) flush();
    }
    flush();
}

// The fallback retains all three host planes. A compact verifier does
// not allocate them; it expands the step's position directly on-device.
inline void stage_verify_rope_positions(int32_t* dst, int64_t pitch, int64_t row,
                                        int64_t nh, int64_t nkv, int64_t iq, int32_t cell) {
    if (!dst || pitch < 0 || row < 0 || row >= pitch || nh < 0 || nkv < 0 || iq < 0) return;
    std::fill_n(dst + row * nh, nh, cell);
    std::fill_n(dst + pitch * nh + row * nkv, nkv, cell);
    std::fill_n(dst + pitch * (nh + nkv) + row * iq, iq, cell);
}

// Launch once on the original input stream. On branched graphs the token
// transfer stays before the fork and is deliberately absent here.
inline void copy_window_inputs(int T, int64_t mt, int64_t nh, int64_t nkv, int64_t iq, int64_t step_count,
                               int32_t* tok, const int32_t* m_tok, int32_t* step, const int32_t* m_step,
                               int32_t* pos, const int32_t* m_pos, void* stream) {
    using namespace strata::kernels;
    MappedCopy batch[5];
    int n = 0;
    if (tok && m_tok && T > 0) batch[n++] = {tok, m_tok, T};
    if (step && m_step && T > 0 && step_count > 0) batch[n++] = {step, m_step, T * step_count};
    // The per-token (non-batched) RoPE variants also read NKV and IQ words
    // from each NH row. If either is wider, preserve the full original span.
    if (pos && m_pos) {
        if (T > 0 && T < mt && nh > 0 && nkv >= 0 && iq >= 0 && nkv <= nh && iq <= nh) {
            batch[n++] = {pos, m_pos, T * nh};
            if (nkv) batch[n++] = {pos + mt * nh, m_pos + mt * nh, T * nkv};
            const int64_t off = mt * (nh + nkv);
            if (iq) batch[n++] = {pos + off, m_pos + off, T * iq};
        } else if (mt > 0 && nh >= 0 && nkv >= 0 && iq >= 0) {
            const int64_t words = mt * (nh + nkv + iq);
            if (words > 0) batch[n++] = {pos, m_pos, words};
        }
    }
    if (n > 0) copy_from_mapped_multi(batch, n, stream);
}

}  // namespace strata::core
