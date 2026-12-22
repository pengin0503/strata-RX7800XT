#pragma once
// RX 7800 XT (gfx1101) prompt_attn_wmma_pair_kernel Wave 2 helpers.
// Shared C++20 header (host-callable reference/verification + __device__ HIP Wave32 fast path).
//
// Toggle: STRATA_PF_QSA_PAIR_W2=0|1 (default 0 for safe A/B).
// Targets remaining Session 10 Wave 1 bottlenecks in prompt_attn_wmma_pair_kernel<true, false>
// (199.28 ms, 12.0% of 8K prefill, 12.1 TFLOPS):
//   1. Wave32 parallel sparse-index merge replacing the t == 0 serial merge loop (0 extra LDS bank
//      conflicts, 0 extra VGPR spill, exact bit-for-bit parity including duplicates & odd lengths).
//   2. Vectorized 128-bit uint4 K/V tile prefetch address helpers (hoisted 64-bit row offsets,
//      strict 16-byte alignment checks).
//   3. Exact FP32 online-softmax rescale invariant helpers (skips redundant exp2f(0.0f) when
//      m_new == m_old while preserving exact -INFINITY / non-finite / empty-mask semantics).

#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill::qsa_pair_w2 {

inline constexpr int kWaveSize = 32;
inline constexpr int kWch = 32;            // cells per chunk (two 16-cell WMMA tiles)
inline constexpr int kIdBufSize = 64;      // LDS id_buf0 / id_buf1 window length
inline constexpr int kHeadDim = 256;       // QSA head dimension
inline constexpr int kKvQ8Group = 64;      // Q8 quantization group size
inline constexpr int kUint4Bytes = 16;     // 128-bit vectorized load width

// ---------------------------------------------------------------------------
// Env parsing: STRATA_PF_QSA_PAIR_W2=0|1 (default 0).
// ---------------------------------------------------------------------------
inline int parse_env_value(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return 0;
    return (raw[0] == '1' && raw[1] == '\0') ? 1 : 0;
}

inline int env_mode_uncached() noexcept {
    return parse_env_value(std::getenv("STRATA_PF_QSA_PAIR_W2"));
}

inline bool env_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        v = env_mode_uncached();
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

// ---------------------------------------------------------------------------
// Helpers: branchless binary search bounds on sorted 32-element arrays.
// ---------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_QSA_W2_HD __host__ __device__
#else
#define STRATA_QSA_W2_HD
#endif

template <typename ArrayT>
STRATA_QSA_W2_HD inline int lower_bound_32(const ArrayT& arr, int len, int32_t key) noexcept {
    int lo = 0;
    int hi = len;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <typename ArrayT>
STRATA_QSA_W2_HD inline int upper_bound_32(const ArrayT& arr, int len, int32_t key) noexcept {
    int lo = 0;
    int hi = len;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

STRATA_QSA_W2_HD constexpr uint32_t low_mask_u32(int count) noexcept {
    if (count <= 0) return 0u;
    if (count >= 32) return 0xFFFFFFFFu;
    return (1u << count) - 1u;
}

constexpr int popcount_u32(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    int c = 0;
    while (x != 0u) { x &= (x - 1u); ++c; }
    return c;
#endif
}

// ---------------------------------------------------------------------------
// Sparse merge output descriptor (matches SmemPair::u_cell/u_m0/u_m1/u_p0/u_p1).
// ---------------------------------------------------------------------------
struct SparseMergeResult {
    int32_t  u_cell[kWch];
    uint32_t m0 = 0u;
    uint32_t m1 = 0u;
    int      consumed0 = 0;
    int      consumed1 = 0;
    int      count = 0;
};

// Exact serial reference matching qsa_prompt_attn_wmma.cuh lines 902-939.
inline SparseMergeResult sparse_merge_serial_ref(
    const int32_t* ids0, int n0, int p0,
    const int32_t* ids1, int n1, int p1,
    int b0 = 0, int b1 = 0) noexcept {
    SparseMergeResult out{};
    int k = 0;
    int c0 = p0;
    int c1 = p1;
    uint32_t m0 = 0u;
    uint32_t m1 = 0u;

    while (k < kWch && (c0 < n0 || c1 < n1)) {
        const int o0 = c0 - b0;
        const int o1 = c1 - b1;
        const int v0 = (c0 < n0) ? ids0[o0] : INT_MAX;
        const int v1 = (c1 < n1) ? ids1[o1] : INT_MAX;
        const int vmin = (v0 < v1) ? v0 : v1;

        if (k <= kWch - 4 && (vmin & 3) == 0 && vmin <= INT_MAX - 4) {
            const bool eq0 = (v0 == vmin);
            const bool eq1 = (v1 == vmin);
            const bool sep0 = eq0 || (v0 >= vmin + 4);
            const bool sep1 = eq1 || (v1 >= vmin + 4);
            const bool blk0 = !eq0 || (c0 + 3 < n0 && o0 + 3 < kIdBufSize &&
                                       ids0[o0 + 1] == vmin + 1 &&
                                       ids0[o0 + 2] == vmin + 2 &&
                                       ids0[o0 + 3] == vmin + 3);
            const bool blk1 = !eq1 || (c1 + 3 < n1 && o1 + 3 < kIdBufSize &&
                                       ids1[o1 + 1] == vmin + 1 &&
                                       ids1[o1 + 2] == vmin + 2 &&
                                       ids1[o1 + 3] == vmin + 3);
            if (sep0 && sep1 && blk0 && blk1) {
                out.u_cell[k + 0] = vmin;
                out.u_cell[k + 1] = vmin + 1;
                out.u_cell[k + 2] = vmin + 2;
                out.u_cell[k + 3] = vmin + 3;
                if (eq0) { m0 |= (0xFu << k); c0 += 4; }
                if (eq1) { m1 |= (0xFu << k); c1 += 4; }
                k += 4;
                continue;
            }
        }
        out.u_cell[k] = vmin;
        if (v0 == vmin) { m0 |= (1u << k); ++c0; }
        if (v1 == vmin) { m1 |= (1u << k); ++c1; }
        ++k;
    }
    for (int j = k; j < kWch; ++j) out.u_cell[j] = -1;
    out.m0 = m0;
    out.m1 = m1;
    out.consumed0 = c0 - p0;
    out.consumed1 = c1 - p1;
    out.count = k;
    return out;
}

// Host-callable simulation of the exact Wave32 parallel merge-path + equal-pair coalescing
// algorithm. Uses zero LDS bank conflicts and zero extra VGPR spills on gfx1101.
//
// Invariant for sorted non-decreasing windows A[0..na-1] and B[0..nb-1]:
//   - Every distinct value v with counts (ca, cb) produces max(ca, cb) output entries:
//       first min(ca, cb) entries paired (m0=1, m1=1),
//       remaining |ca - cb| entries unpaired from the larger side.
//   - A[l] pairs with B iff occ_a(l) < count_b(A[l]).
//   - B[l] emits unpaired iff occ_b(l) >= count_a(B[l]).
//   - k(A[l]) = l + popc(emit_b_mask & low_mask(lower_bound(B, A[l]))).
//   - k(B[l]) = upper_bound(A, B[l]) + popc(emit_b_mask & low_mask(l)).
inline SparseMergeResult sparse_merge_wave32_host(
    const int32_t* ids0, int n0, int p0,
    const int32_t* ids1, int n1, int p1,
    int b0 = 0, int b1 = 0) noexcept {
    SparseMergeResult out{};
    for (int j = 0; j < kWch; ++j) out.u_cell[j] = -1;

    const int rem0 = (p0 < n0) ? (n0 - p0) : 0;
    const int rem1 = (p1 < n1) ? (n1 - p1) : 0;
    const int na = (rem0 < kWch) ? rem0 : kWch;
    const int nb = (rem1 < kWch) ? rem1 : kWch;
    if (na == 0 && nb == 0) return out;

    const int o0 = p0 - b0;
    const int o1 = p1 - b1;
    int32_t a[kWch];
    int32_t b[kWch];
    for (int l = 0; l < kWch; ++l) {
        a[l] = (l < na) ? ids0[o0 + l] : INT_MAX;
        b[l] = (l < nb) ? ids1[o1 + l] : INT_MAX;
    }

    // Phase 1: per-lane paired / unpaired classification (Wave32 parallel).
    bool     a_paired[kWch]{};
    uint32_t emit_b_mask = 0u;
    int      lo_b_for_a[kWch]{};
    int      hi_a_for_b[kWch]{};

    for (int l = 0; l < kWch; ++l) {
        if (l < na) {
            const int32_t va = a[l];
            const int lo_a = lower_bound_32(a, na, va);
            const int occ_a = l - lo_a;
            const int lo_b = lower_bound_32(b, nb, va);
            const int hi_b = upper_bound_32(b, nb, va);
            const int cnt_b = hi_b - lo_b;
            a_paired[l] = (occ_a < cnt_b);
            lo_b_for_a[l] = lo_b;
        }
        if (l < nb) {
            const int32_t vb = b[l];
            const int lo_b = lower_bound_32(b, nb, vb);
            const int occ_b = l - lo_b;
            const int lo_a = lower_bound_32(a, na, vb);
            const int hi_a = upper_bound_32(a, na, vb);
            const int cnt_a = hi_a - lo_a;
            if (occ_b >= cnt_a) emit_b_mask |= (1u << l);
            hi_a_for_b[l] = hi_a;
        }
    }

    // Phase 2: per-lane output rank computation & conflict-free write to u_cell[k].
    uint32_t keep_a_mask = 0u;
    uint32_t paired_a_kept_mask = 0u;
    uint32_t emit_b_kept_mask = 0u;
    uint32_t m0 = 0u;
    uint32_t m1 = 0u;

    for (int l = 0; l < kWch; ++l) {
        if (l < na) {
            const int pos_b = popcount_u32(emit_b_mask & low_mask_u32(lo_b_for_a[l]));
            const int k = l + pos_b;
            if (k < kWch) {
                out.u_cell[k] = a[l];
                m0 |= (1u << k);
                keep_a_mask |= (1u << l);
                if (a_paired[l]) {
                    m1 |= (1u << k);
                    paired_a_kept_mask |= (1u << l);
                }
            }
        }
        if (l < nb && ((emit_b_mask >> l) & 1u) != 0u) {
            const int pos_b = popcount_u32(emit_b_mask & low_mask_u32(l));
            const int k = hi_a_for_b[l] + pos_b;
            if (k < kWch) {
                out.u_cell[k] = b[l];
                m1 |= (1u << k);
                emit_b_kept_mask |= (1u << l);
            }
        }
    }

    out.m0 = m0;
    out.m1 = m1;
    out.consumed0 = popcount_u32(keep_a_mask);
    out.consumed1 = popcount_u32(paired_a_kept_mask) + popcount_u32(emit_b_kept_mask);
    out.count = popcount_u32(m0 | m1);
    return out;
}

// ---------------------------------------------------------------------------
// Vectorized 128-bit uint4 K/V tile prefetch address helpers.
// ---------------------------------------------------------------------------
struct KvTileAddr {
    int64_t row_kv_byte_off = 0;
    int64_t row_scale_elem_off = 0;
    bool    aligned_16b = false;
};

constexpr KvTileAddr compute_kv_tile_addr(
    int64_t row, int head_dim = kHeadDim, int q8_group = kKvQ8Group, int warp_dim0 = 0) noexcept {
    KvTileAddr out{};
    if (row < 0 || head_dim <= 0 || q8_group <= 0 || warp_dim0 < 0) return out;
    out.row_kv_byte_off = row * static_cast<int64_t>(head_dim) + static_cast<int64_t>(warp_dim0);
    out.row_scale_elem_off = row * static_cast<int64_t>(head_dim / q8_group);
    out.aligned_16b = ((out.row_kv_byte_off % kUint4Bytes) == 0);
    return out;
}

// ---------------------------------------------------------------------------
// Exact FP32 online-softmax rescale invariant helpers.
// ---------------------------------------------------------------------------
struct OnlineSoftmaxStep {
    float m_new = -INFINITY;
    float alpha = 0.0f;
    float lsum_new = 0.0f;
    bool  skipped_exp2 = false;
};

inline OnlineSoftmaxStep online_softmax_update_ref(
    float m_old, float lsum_old, float mx, float chunk_sum) noexcept {
    const float m_new = std::fmax(m_old, mx);
    const float a = (std::isfinite(m_old) && std::isfinite(m_new)) ? std::exp2(m_old - m_new) : 0.0f;
    return {m_new, a, std::fma(lsum_old, a, chunk_sum), false};
}

inline OnlineSoftmaxStep online_softmax_update_w2(
    float m_old, float lsum_old, float mx, float chunk_sum) noexcept {
    const float m_new = std::fmax(m_old, mx);
    if (m_old == m_new && std::isfinite(m_old)) {
        // Exact identity: exp2f(0.0f) == 1.0f, fmaf(lsum_old, 1.0f, chunk_sum) == lsum_old + chunk_sum.
        return {m_new, 1.0f, lsum_old + chunk_sum, true};
    }
    const float a = (std::isfinite(m_old) && std::isfinite(m_new)) ? std::exp2(m_old - m_new) : 0.0f;
    return {m_new, a, std::fma(lsum_old, a, chunk_sum), false};
}

// ---------------------------------------------------------------------------
// Device-side HIP Wave32 fast path (strictly guarded for __HIPCC__ / gfx1101).
// ---------------------------------------------------------------------------
#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

// Wave32 parallel sparse merge over LDS id_buf0[0..63], id_buf1[0..63].
// MUST be called by all 32 lanes of warp 0 (or any full Wave32) with no divergent mask.
// Writes u_cell[0..31] in LDS with 0 bank conflicts and returns (m0, m1, new_p0, new_p1).
__device__ __forceinline__ void sparse_merge_wave32_lds(
    const int32_t* __restrict__ id_buf0, int n0, int p0, int b0,
    const int32_t* __restrict__ id_buf1, int n1, int p1, int b1,
    int32_t* __restrict__ u_cell,
    uint32_t& out_m0, uint32_t& out_m1,
    int& out_p0, int& out_p1,
    int lane) {
    const int rem0 = (p0 < n0) ? (n0 - p0) : 0;
    const int rem1 = (p1 < n1) ? (n1 - p1) : 0;
    const int na = (rem0 < kWch) ? rem0 : kWch;
    const int nb = (rem1 < kWch) ? rem1 : kWch;

    const int o0 = p0 - b0;
    const int o1 = p1 - b1;
    const int32_t* const a = id_buf0 + o0;
    const int32_t* const b = id_buf1 + o1;

    const int32_t va = (lane < na) ? a[lane] : INT_MAX;
    const int32_t vb = (lane < nb) ? b[lane] : INT_MAX;

    bool a_paired = false;
    int lo_b_for_a = 0;
    if (lane < na) {
        const int lo_a = lower_bound_32(a, na, va);
        const int occ_a = lane - lo_a;
        const int lo_b = lower_bound_32(b, nb, va);
        const int hi_b = upper_bound_32(b, nb, va);
        a_paired = (occ_a < (hi_b - lo_b));
        lo_b_for_a = lo_b;
    }

    bool b_emit = false;
    int hi_a_for_b = 0;
    if (lane < nb) {
        const int lo_b = lower_bound_32(b, nb, vb);
        const int occ_b = lane - lo_b;
        const int lo_a = lower_bound_32(a, na, vb);
        const int hi_a = upper_bound_32(a, na, vb);
        b_emit = (occ_b >= (hi_a - lo_a));
        hi_a_for_b = hi_a;
    }

    const uint32_t emit_b_mask = static_cast<uint32_t>(__ballot(b_emit));

    u_cell[lane] = -1;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_wave_barrier();
#endif

    bool keep_a = false;
    bool paired_a_kept = false;
    bool emit_b_kept = false;
    int ka = kWch;
    int kb = kWch;

    if (lane < na) {
        ka = lane + __popc(emit_b_mask & low_mask_u32(lo_b_for_a));
        if (ka < kWch) {
            u_cell[ka] = va;
            keep_a = true;
            paired_a_kept = a_paired;
        }
    }
    if (b_emit) {
        kb = hi_a_for_b + __popc(emit_b_mask & low_mask_u32(lane));
        if (kb < kWch) {
            u_cell[kb] = vb;
            emit_b_kept = true;
        }
    }

    const uint32_t keep_a_mask = static_cast<uint32_t>(__ballot(keep_a));
    const uint32_t paired_a_kept_mask = static_cast<uint32_t>(__ballot(paired_a_kept));
    const uint32_t emit_b_kept_mask = static_cast<uint32_t>(__ballot(emit_b_kept));

    // Reconstruct m0 and m1 masks without atomic LDS ops via warp-wide bit OR over output slots.
    uint32_t m0 = 0u;
    uint32_t m1 = 0u;
    if (keep_a) {
        m0 |= (1u << ka);
        if (paired_a_kept) m1 |= (1u << ka);
    }
    if (emit_b_kept) {
        m1 |= (1u << kb);
    }
    // Wave32 butterfly OR reduction (5 register-only DPP/shfl ops, 0 LDS traffic).
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m0 |= __shfl_xor(m0, off, 32);
        m1 |= __shfl_xor(m1, off, 32);
    }

    out_m0 = m0;
    out_m1 = m1;
    out_p0 = p0 + __popc(keep_a_mask);
    out_p1 = p1 + __popc(paired_a_kept_mask) + __popc(emit_b_kept_mask);
}

__device__ __forceinline__ float online_softmax_alpha_w2(float m_old, float m_new) {
    if (m_old == m_new && isfinite(m_old)) return 1.0f;
    return (isfinite(m_old) && isfinite(m_new)) ? exp2f(m_old - m_new) : 0.0f;
}

#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

}  // namespace strata::prefill::qsa_pair_w2
