#pragma once
#include <cstdint>

namespace strata::kernels {
// Only the full-prefix staging allocator can mint this description. It
// describes the pointer of the original identity map as well as its extent.
struct QsaIdentityPages {
    const int32_t* table = nullptr;
    int64_t pages = 0;
    bool covers(const int32_t* actual, int64_t page_size, int64_t kv_heads, int64_t pos, int64_t end) const {
        return table && actual == table && page_size == 4 && kv_heads == 2 &&
               pages > 0 && pages <= INT32_MAX && pos >= 0 && end > pos && end <= pages * 4;
    }
};

#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
int64_t qsa_identity_row(int64_t cell, int head, int64_t pages) {
    if (cell < 0 || (cell >> 2) >= pages) return -1;
    // [page][kv head][row_in_page], with two KV heads and four rows.
    return ((cell >> 2) << 3) + (head << 2) + (cell & 3);
}

}  // namespace strata::kernels
