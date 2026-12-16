// Exact page candidates for the stricter output contract of QSA block top-k.
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_QSA_PAGE_INLINE __host__ __device__ __forceinline__
#else
#define STRATA_QSA_PAGE_INLINE inline
#endif

namespace strata::kernels {

STRATA_QSA_PAGE_INLINE int qsa_dense_page_count(int width, int n_kv) {
    return width > 0 && width == n_kv ? (width - 1) / 4 + 1 : 0;
}

// Map Q[8][256] to the physical V tile [4][8][64] before its first
// use. Keep four-word groups intact, skewing consecutive heads by four
// banks, so both WMMA half-waves can use the same raw bits.
STRATA_QSA_PAGE_INLINE constexpr int qsa_staged_q_slot(int head, int dim) {
    return dim ^ (head << 2);
}

// Q4-Lite prompt WMMA stages a full Wave32 of 64-bit row offsets once
// for all four dimension groups. No ordering or density assumption: a
// missing physical page, a negative ID and an inactive lane all mask out.
template <class ReadId, class ReadPage>
STRATA_QSA_PAGE_INLINE long long qsa_staged_row4(int rank, int width, int kvh, ReadId id, ReadPage page) {
    if (rank >= width) return -1;
    const int cell = id(rank);
    if (cell < 0) return -1;
    const int physical = page(cell >> 2);
    return physical < 0 ? -1LL : 8LL * physical + kvh * 4 + (cell & 3);
}

// A selected page contributes the contiguous prefix [0,k). Its first
// local lane owns the page-table load; clamp at a Wave32 boundary after
// a partial selected page moved subsequent starts off the four-lane grid.
STRATA_QSA_PAGE_INLINE int qsa_page_lane_owner(int lane, int cell) {
    const int offset = cell & 3;
    return lane < offset ? 0 : lane - offset;
}

// Recover one canonical cell of a 4-rank segment from the same
// endpoints used below. The last page contributes a contiguous prefix;
// count backwards from its offset to find its first rank. If the entire
// segment lies inside a page, that first rank can be negative.
STRATA_QSA_PAGE_INLINE int qsa_page_quad_cell(int i, int last_i, int first, int last) {
    const int back = last_i - i;
    return back <= (last & 3) ? last - back : first + i;
}

// Segment starts at output rank 4*i (not an arbitrary subrange); len is
// 1..4. With page_size == idx_block == 4, the chronological block selector
// emits whole pages, at most one truncated complete block at the weighted
// tie boundary, and an optional incomplete final page. All start at offset 0.
// Before the truncation, every complete page starts on a segment boundary.
// The segment containing it can only meet one next page. Afterwards two
// distinct starts are always >=4 ranks apart, and the tail is last. Thus a
// segment has at most two pages, both named by its endpoints. If its first
// cell isn't offset 0 that page was already emitted by the previous segment.
template <class Read, class Visit>
STRATA_QSA_PAGE_INLINE void qsa_page_candidates(int len, Read read, Visit visit) {
    const int first = read(0), last = len > 1 ? read(len - 1) : first;
    if (first >= 0 && (first & 3) == 0) visit(first >> 2);
    if (last >= 0 && (last >> 2) != (first >> 2)) visit(last >> 2);
}

}  // namespace strata::kernels

#undef STRATA_QSA_PAGE_INLINE
