#pragma once
// Compact the active rows of a resident helper dispatch. This changes neither
// expert selection nor weights: only local indices and transport extents.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>

namespace strata::core {
inline bool compact_expert_transport_enabled() noexcept {
    const char* v = std::getenv("STRATA_COMPACT_EXPERT_TRANSPORT");
    return v && (std::strcmp(v, "1") == 0);
}

struct ExpertTransportLayout {
    size_t ptr = 0, start = 0, dst = 0, tok = 0, count = 0, out_row = 0, bytes = 0;
    static ExpertTransportLayout make(size_t groups, size_t rows, size_t counts, bool scatter) {
        // Callers bound groups/rows by their allocated verify window capacity.
        ExpertTransportLayout p;
        p.start = groups * sizeof(unsigned long long);
        p.dst = p.start + (groups + 1) * sizeof(int32_t);
        p.tok = p.dst + rows * sizeof(int32_t);
        p.count = p.tok + rows * sizeof(int32_t);
        p.out_row = p.count + counts * sizeof(int32_t);
        p.bytes = (p.out_row + (scatter ? rows * sizeof(int32_t) : 0) + 7u) & ~size_t{7u};
        return p;
    }
    template<class T> T* get(void* base, size_t offset) const noexcept {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset);
    }
    void pack(void* buffer, const unsigned long long* p, const int32_t* s,
              const int32_t* d, const int32_t* t, const int32_t* c, const int32_t* out,
              size_t groups, size_t rows, size_t counts) const {
        // Old arrays are in ascending offset order. Each compact destination
        // ends no later than the old source extent, so these in-place memmoves
        // cannot destroy any unread field. No sparse/uninitialized gaps sent.
        auto* b = static_cast<uint8_t*>(buffer);
        std::memmove(b + ptr, p, groups * sizeof(*p));
        std::memmove(b + start, s, (groups + 1) * sizeof(*s));
        std::memmove(b + dst, d, rows * sizeof(*d));
        std::memmove(b + tok, t, rows * sizeof(*t));
        std::memmove(b + count, c, counts * sizeof(*c));
        if (out) std::memmove(b + out_row, out, rows * sizeof(*out));
        const size_t used = out_row + (out ? rows * sizeof(*out) : 0);
        std::memset(b + used, 0, bytes - used);
    }
};

// Map ascending original tokens to dense indices, leaving expert-group order
// and compact output-row order untouched. Returns original row IDs in `used`.
// `scratch` and `used` each own n_tokens entries, checked before indexing.
inline size_t compact_expert_token_rows(int32_t* tokens, size_t entries, size_t n_tokens,
                                        int32_t* scratch, int32_t* used) {
    std::fill_n(scratch, n_tokens, -1);
    for (size_t i = 0; i < entries; ++i) {
        if (tokens[i] < 0 || size_t(tokens[i]) >= n_tokens) return 0;
        scratch[tokens[i]] = 0;
    }
    size_t n = 0;
    for (size_t t = 0; t < n_tokens; ++t) if (scratch[t] == 0) {
        scratch[t] = static_cast<int32_t>(n);
        used[n++] = static_cast<int32_t>(t);
    }
    for (size_t i = 0; i < entries; ++i) tokens[i] = scratch[tokens[i]];
    return n;
}

inline void copy_expert_input_rows(float* dst, const float* src, size_t width,
                                   const int32_t* used, size_t n) {
    // Coalesce consecutive input rows, one pinned write per run.
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && used[j] == used[j - 1] + 1) ++j;
        std::memcpy(dst + i * width, src + size_t(used[i]) * width,
                    (j - i) * width * sizeof(float));
        i = j;
    }
}

inline void scatter_expert_output_rows(float* dst, const float* src, size_t width,
                                      const int32_t* rows, size_t n) {
    // Same result/order as per-row memcpy, without one call per contiguous row.
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && rows[j] == rows[j - 1] + 1) ++j;
        std::memcpy(dst + size_t(rows[i]) * width, src + i * width,
                    (j - i) * width * sizeof(float));
        i = j;
    }
}

// The mapped input reduction array is in original token/expert order.
// Packed row-index and weight arrays use only tokens with contributions.
inline size_t compact_expert_reduction_rows(int32_t* row_map, const float* weights,
                                             size_t n_tokens, size_t k, int32_t* used) {
    size_t n=0;
    for(size_t t=0;t<n_tokens;++t) {
        const int32_t* row=row_map+t*k;
        if(std::any_of(row,row+k,[](int32_t r){return r>=0;}))
            used[n++]=static_cast<int32_t>(t);
    }
    if (!n) return 0;
    for(size_t i=0;i<n;++i)
        std::memmove(row_map+i*k,row_map+size_t(used[i])*k,k*sizeof(int32_t));
    float* packed_weights=reinterpret_cast<float*>(row_map+n*k);
    for(size_t i=0;i<n;++i)
        std::memcpy(packed_weights+i*k,weights+size_t(used[i])*k,k*sizeof(float));
    return n;
}

inline void accumulate_expert_reduction_rows(float* dst,const float* src,size_t width,
                                              size_t n_tokens,const int32_t* used,size_t n) {
    // Preserve exact original +0 additions for tokens absent on this helper.
    size_t read=0;
    for(size_t t=0;t<n_tokens;++t) {
        float* row=dst+t*width;
        if(read<n && used[read]==static_cast<int32_t>(t)) {
            const float* value=src+read++*width;
            for(size_t d=0;d<width;++d)row[d]+=value[d];
        } else {
            for(size_t d=0;d<width;++d)row[d]+=0.0f;
        }
    }
}
} // namespace strata::core
