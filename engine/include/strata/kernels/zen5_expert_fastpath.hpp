#ifndef STRATA_KERNELS_ZEN5_EXPERT_FASTPATH_HPP
#define STRATA_KERNELS_ZEN5_EXPERT_FASTPATH_HPP

// ============================================================================
// Zen 5 (Ryzen 7 9700X) Zero-KLD CPU Miss Accelerator & Cache/Thread Primitives
// Wired to strata::common (zen5_hybrid_scheduler.hpp, rx7800xt_env_guard.hpp).
// All opt-in switches default OFF -> zero behavioral change, Delta-KLD = 0.0.
// ============================================================================

#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/common/zen5_hybrid_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#endif

namespace strata::kernels {

// ----------------------------------------------------------------------------
// 0. Zen 5 (Ryzen 7 9700X) architectural constants & cache-line padding
// ----------------------------------------------------------------------------

inline constexpr size_t kZen5CacheLineBytes    = strata::common::kZen5CacheLineBytes;
inline constexpr size_t kZen5L2Bytes           = 1024u * 1024u;
inline constexpr size_t kZen5L2TileBudgetBytes = 768u * 1024u;
inline constexpr int    kZen5PhysicalCores     =
    static_cast<int>(strata::common::Zen5CorePinningPlan::kTotalPhysicalCores);
inline constexpr int    kZen5LogicalThreads    =
    static_cast<int>(strata::common::Zen5CorePinningPlan::kTotalHardwareThreads);

template <typename T>
struct alignas(kZen5CacheLineBytes) CacheLinePadded {
    T value{};

    constexpr CacheLinePadded() noexcept = default;
    constexpr explicit CacheLinePadded(const T& v) noexcept : value(v) {}
};

// ----------------------------------------------------------------------------
// 1. Strictly opt-in environment switches (delegated to strata::common)
// ----------------------------------------------------------------------------

inline constexpr const char* kEnvZen5LargePages     = "STRATA_ZEN5_LARGE_PAGES";
inline constexpr const char* kEnvZen5NtaPrefetch    = "STRATA_ZEN5_NTA_PREFETCH";
inline constexpr const char* kEnvZen5MulticolGemv   = "STRATA_ZEN5_MULTICOL_GEMV";
inline constexpr const char* kEnvZen5L2TileBlocking = "STRATA_ZEN5_L2_TILE_BLOCKING";
inline constexpr const char* kEnvZen5AdaptiveSpin   = "STRATA_ZEN5_ADAPTIVE_SPIN";

struct Zen5FastpathConfig {
    bool large_pages      = false;
    bool nta_prefetch     = false;
    bool multicol_gemv    = false;
    bool l2_tile_blocking = false;
    bool adaptive_spin    = false;

    constexpr bool any_enabled() const noexcept {
        return large_pages || nta_prefetch || multicol_gemv ||
               l2_tile_blocking || adaptive_spin;
    }
};

inline bool zen5_large_pages_enabled() noexcept {
    return strata::common::read_env_flag(kEnvZen5LargePages, nullptr, false);
}

inline bool zen5_nta_prefetch_enabled() noexcept {
    return strata::common::read_env_flag(kEnvZen5NtaPrefetch, nullptr, false);
}

inline bool zen5_multicol_gemv_enabled() noexcept {
    return strata::common::read_env_flag(kEnvZen5MulticolGemv, nullptr, false);
}

inline bool zen5_l2_tile_blocking_enabled() noexcept {
    return strata::common::read_env_flag(kEnvZen5L2TileBlocking, nullptr, false);
}

inline bool zen5_adaptive_spin_enabled() noexcept {
    return strata::common::read_env_flag(kEnvZen5AdaptiveSpin, nullptr, false);
}

inline Zen5FastpathConfig query_zen5_fastpath_config() noexcept {
    Zen5FastpathConfig cfg{};
    cfg.large_pages      = zen5_large_pages_enabled();
    cfg.nta_prefetch     = zen5_nta_prefetch_enabled();
    cfg.multicol_gemv    = zen5_multicol_gemv_enabled();
    cfg.l2_tile_blocking = zen5_l2_tile_blocking_enabled();
    cfg.adaptive_spin    = zen5_adaptive_spin_enabled();
    return cfg;
}

// ----------------------------------------------------------------------------
// 2. Cross-platform 2 MiB Large-Page allocator
// ----------------------------------------------------------------------------

struct LargePageBuffer {
    void*  ptr              = nullptr;
    size_t requested_bytes  = 0;
    size_t allocated_bytes  = 0;
    size_t page_size_bytes  = 0;
    bool   used_large_pages = false;
    bool   used_mmap        = false;
};

namespace detail {

inline size_t round_up_size(size_t value, size_t alignment) noexcept {
    if (alignment == 0) {
        return value;
    }
    const size_t rem = value % alignment;
    if (rem == 0) return value;
    const size_t pad = alignment - rem;
    if (value > (std::numeric_limits<size_t>::max)() - pad) {
        return 0;
    }
    return value + pad;
}

}  // namespace detail

inline LargePageBuffer alloc_large_page_buffer(
    size_t bytes,
    bool allow_large_pages = true) noexcept {
    LargePageBuffer buf{};
    if (bytes == 0) {
        return buf;
    }
    buf.requested_bytes = bytes;

#if defined(_WIN32)
    if (allow_large_pages) {
        const SIZE_T min_large_page = GetLargePageMinimum();
        if (min_large_page > 0) {
            const size_t lp_size = static_cast<size_t>(min_large_page);
            const size_t aligned = detail::round_up_size(bytes, lp_size);
            void* p = aligned > 0 ? VirtualAlloc(
                nullptr, aligned, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE) : nullptr;
            if (p != nullptr) {
                buf.ptr              = p;
                buf.allocated_bytes  = aligned;
                buf.page_size_bytes  = lp_size;
                buf.used_large_pages = true;
                return buf;
            }
        }
    }

    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const size_t page_size = si.dwPageSize > 0 ? static_cast<size_t>(si.dwPageSize) : 4096u;
    const size_t aligned = detail::round_up_size(bytes, page_size);
    void* p = aligned > 0 ? VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : nullptr;
    if (p != nullptr) {
        buf.ptr             = p;
        buf.allocated_bytes = aligned;
        buf.page_size_bytes = page_size;
    }
    return buf;
#else
    constexpr size_t kLargePageBytes = 2u * 1024u * 1024u;
    const long sys_page = sysconf(_SC_PAGESIZE);
    const size_t base_page = sys_page > 0 ? static_cast<size_t>(sys_page) : 4096u;

    if (allow_large_pages) {
        const size_t aligned = detail::round_up_size(bytes, kLargePageBytes);
        void* p = aligned > 0 ? mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : MAP_FAILED;
        if (p != MAP_FAILED) {
            bool huge_ok = false;
#  if defined(MADV_HUGEPAGE)
            if (madvise(p, aligned, MADV_HUGEPAGE) == 0) {
                huge_ok = true;
            }
#  endif
            buf.ptr              = p;
            buf.allocated_bytes  = aligned;
            buf.page_size_bytes  = huge_ok ? kLargePageBytes : base_page;
            buf.used_large_pages = huge_ok;
            buf.used_mmap        = true;
            return buf;
        }
    }

    const size_t fallback_align = base_page >= 64u ? base_page : 64u;
    const size_t aligned = detail::round_up_size(bytes, fallback_align);
    void* p = nullptr;
    if (aligned > 0 && posix_memalign(&p, fallback_align, aligned) == 0 && p != nullptr) {
        buf.ptr             = p;
        buf.allocated_bytes = aligned;
        buf.page_size_bytes = fallback_align;
    }
    return buf;
#endif
}

inline void free_large_page_buffer(LargePageBuffer& buf) noexcept {
    if (buf.ptr != nullptr) {
#if defined(_WIN32)
        VirtualFree(buf.ptr, 0, MEM_RELEASE);
#else
        if (buf.used_mmap) {
            munmap(buf.ptr, buf.allocated_bytes);
        } else {
            std::free(buf.ptr);
        }
#endif
    }
    buf = LargePageBuffer{};
}

// ----------------------------------------------------------------------------
// 3. Portable prefetch wrappers (T0 / T1 / NTA) & L2-resident tile planner
// ----------------------------------------------------------------------------

inline void prefetch_nta(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
#else
    (void)p;
#endif
}

inline void prefetch_t0(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

inline void prefetch_t1(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 2);
#else
    (void)p;
#endif
}

inline void prefetch_row_lines(
    const void* ptr,
    size_t bytes,
    bool non_temporal,
    size_t max_lines = 4u) noexcept {
    if (ptr == nullptr || bytes == 0 || max_lines == 0) {
        return;
    }
    const auto* base = static_cast<const uint8_t*>(ptr);
    const size_t n_lines = (bytes - 1u) / kZen5CacheLineBytes + 1u;
    const size_t limit = n_lines < max_lines ? n_lines : max_lines;
    for (size_t i = 0; i < limit; ++i) {
        const uint8_t* addr = base + i * kZen5CacheLineBytes;
        if (non_temporal) {
            prefetch_nta(addr);
        } else {
            prefetch_t0(addr);
        }
    }
}

struct Zen5TilePlan {
    int    tile_rows               = 1;
    size_t prefetch_distance_bytes = 2048u;
    size_t estimated_l2_bytes      = 0;
    bool   fits_l2                 = true;
};

inline constexpr Zen5TilePlan plan_zen5_l2_tile(
    size_t row_bytes,
    int n_rows,
    int n_tokens = 1,
    size_t act_bytes_per_token = 0,
    size_t l2_budget_bytes = kZen5L2TileBudgetBytes) noexcept {
    Zen5TilePlan plan{};
    if (n_rows <= 0) {
        plan.tile_rows = 0;
        plan.prefetch_distance_bytes = 0;
        return plan;
    }
    const int eff_tokens = n_tokens > 0 ? n_tokens : 1;
    const size_t eff_tok_sz = static_cast<size_t>(eff_tokens);
    constexpr size_t kSizeMax = (std::numeric_limits<size_t>::max)();
    const size_t act_bytes =
        (act_bytes_per_token == 0 || eff_tok_sz <= kSizeMax / act_bytes_per_token)
            ? (eff_tok_sz * act_bytes_per_token)
            : kSizeMax;
    constexpr size_t kMinWeightBudget = 256u * 1024u;
    const size_t avail_weight_bytes =
        (act_bytes <= kSizeMax - kMinWeightBudget && l2_budget_bytes > act_bytes + kMinWeightBudget)
            ? (l2_budget_bytes - act_bytes)
            : kMinWeightBudget;

    int rows = n_rows;
    if (row_bytes > 0) {
        const size_t max_rows_sz = avail_weight_bytes / row_bytes;
        rows = max_rows_sz > static_cast<size_t>(n_rows)
                   ? n_rows
                   : (max_rows_sz > 0 ? static_cast<int>(max_rows_sz) : 1);
        if (rows >= 8 && rows < n_rows) {
            rows = (rows / 8) * 8;
        }
        if (rows < 1) {
            rows = 1;
        }
    }

    size_t pf_dist = 2048u;
    if (row_bytes >= 4096u) {
        pf_dist = 3072u;
    } else if (row_bytes > 0 && row_bytes <= 512u) {
        pf_dist = 1024u;
    }

    plan.tile_rows = rows;
    plan.prefetch_distance_bytes = (pf_dist / kZen5CacheLineBytes) * kZen5CacheLineBytes;
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t weight_bytes =
        (row_bytes == 0 || rows_sz <= kSizeMax / row_bytes) ? (rows_sz * row_bytes) : kSizeMax;
    plan.estimated_l2_bytes =
        (weight_bytes <= kSizeMax - act_bytes) ? (weight_bytes + act_bytes) : kSizeMax;
    plan.fits_l2 = plan.estimated_l2_bytes <= kZen5L2Bytes;
    return plan;
}

// ----------------------------------------------------------------------------
// 3b. Zen 5 8C/16T thread partition & Windows 11 adaptive spin-wait planning
// ----------------------------------------------------------------------------

struct Zen5ThreadPartition {
    int  physical_cores      = kZen5PhysicalCores;
    int  logical_threads     = kZen5LogicalThreads;
    int  recommended_workers = kZen5PhysicalCores - 1;
    int  total_participants  = kZen5PhysicalCores;
    bool avoid_smt_siblings  = true;
};

inline constexpr Zen5ThreadPartition plan_zen5_thread_partition(
    int physical_cores,
    int logical_threads,
    bool host_works) noexcept {
    Zen5ThreadPartition p{};
    const int phys = physical_cores > 0 ? physical_cores : 1;
    const int logi = logical_threads >= phys ? logical_threads : phys;
    p.physical_cores = phys;
    p.logical_threads = logi;
    p.avoid_smt_siblings = (logi > phys);
    p.recommended_workers = (host_works && phys > 1) ? (phys - 1) : phys;
    p.total_participants = phys;
    return p;
}

inline constexpr void zen5_thread_row_range(
    int tid,
    int n_threads,
    int n_rows,
    int& r0,
    int& r1) noexcept {
    if (n_threads <= 0 || n_rows <= 0 || tid < 0 || tid >= n_threads) {
        r0 = 0;
        r1 = 0;
        return;
    }
    const int64_t R = static_cast<int64_t>(n_rows);
    const int64_t T = static_cast<int64_t>(n_threads);
    r0 = static_cast<int>((R * static_cast<int64_t>(tid)) / T);
    r1 = static_cast<int>((R * static_cast<int64_t>(tid + 1)) / T);
}

struct Zen5SpinConfig {
    uint32_t hot_spin_iters   = 4096u;
    uint32_t warm_pause_burst = 4u;
    uint32_t yield_after_us   = 2000u;
    uint32_t sleep_after_us   = 20000u;
};

inline constexpr Zen5SpinConfig plan_zen5_adaptive_spin(
    int physical_cores,
    bool is_windows) noexcept {
    Zen5SpinConfig cfg{};
    cfg.hot_spin_iters   = (physical_cores <= kZen5PhysicalCores) ? 4096u : 2048u;
    cfg.warm_pause_burst = 4u;
    cfg.yield_after_us   = is_windows ? 2000u : 4000u;
    cfg.sleep_after_us   = 20000u;
    return cfg;
}

// ----------------------------------------------------------------------------
// 4. Register-stationary multi-column (M=1..4) Q8_0 (block-32) GEMV micro-kernel
// ----------------------------------------------------------------------------

inline constexpr int kQ8_0BlockSize = 32;

struct BlockQ8_0 {
    float  d;
    int8_t qs[kQ8_0BlockSize];
};

static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be 4-byte scale + 32 int8 weights");

inline void quantize_row_q8_0(
    const float* src,
    BlockQ8_0* dst,
    int n_in) noexcept {
    if (src == nullptr || dst == nullptr || n_in <= 0) {
        return;
    }
    const int n_blocks = n_in / kQ8_0BlockSize;
    for (int b = 0; b < n_blocks; ++b) {
        const float* x = src + static_cast<size_t>(b) * kQ8_0BlockSize;
        float amax = 0.0f;
        for (int i = 0; i < kQ8_0BlockSize; ++i) {
            if (!std::isfinite(x[i])) continue;
            const float v = std::fabs(x[i]);
            if (v > amax) {
                amax = v;
            }
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
        dst[b].d = d;
        for (int i = 0; i < kQ8_0BlockSize; ++i) {
            if (!std::isfinite(x[i]) || id == 0.0f) {
                dst[b].qs[i] = 0;
                continue;
            }
            const float scaled = x[i] * id;
            const int q = std::isfinite(scaled)
                              ? static_cast<int>(std::lrint(std::clamp(scaled, -127.0f, 127.0f)))
                              : 0;
            dst[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

namespace detail {

#if defined(__x86_64__) || defined(_M_X64)
inline void unpack_16x_i8_to_f32_sse2(
    const int8_t* __restrict qs,
    __m128& w0,
    __m128& w1,
    __m128& w2,
    __m128& w3) noexcept {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i zero  = _mm_setzero_si128();
    const __m128i sign8 = _mm_cmpgt_epi8(zero, bytes);

    const __m128i lo16 = _mm_unpacklo_epi8(bytes, sign8);
    const __m128i hi16 = _mm_unpackhi_epi8(bytes, sign8);
    const __m128i sign16_lo = _mm_cmpgt_epi16(zero, lo16);
    const __m128i sign16_hi = _mm_cmpgt_epi16(zero, hi16);

    w0 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, sign16_lo));
    w1 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, sign16_lo));
    w2 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, sign16_hi));
    w3 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, sign16_hi));
}

inline float hsum_sse2(__m128 v) noexcept {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

template <int MCols>
inline void gemv_q8_0_mn_range(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x,
    float* __restrict y,
    int n_in,
    int n_out,
    int r0,
    int r1,
    bool use_nta_prefetch) noexcept {
    const int n_blocks = n_in / kQ8_0BlockSize;
    const float* xp[MCols];
    float* yp[MCols];
    for (int m = 0; m < MCols; ++m) {
        xp[m] = x + static_cast<size_t>(m) * static_cast<size_t>(n_in);
        yp[m] = y + static_cast<size_t>(m) * static_cast<size_t>(n_out);
    }

    for (int r = r0; r < r1; ++r) {
        const BlockQ8_0* __restrict row_w =
            weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        const BlockQ8_0* __restrict pf_row_w =
            (use_nta_prefetch && (r + 2 < r1))
                ? (weights + static_cast<size_t>(r + 2) * static_cast<size_t>(n_blocks))
                : nullptr;

        float acc[MCols]{};
        for (int b = 0; b < n_blocks; ++b) {
            if (pf_row_w != nullptr && (b & 1) == 0) {
                const auto* p = reinterpret_cast<const uint8_t*>(&pf_row_w[b]);
                prefetch_nta(p);
                if (b + 1 < n_blocks) {
                    prefetch_nta(p + kZen5CacheLineBytes);
                }
            }
            const BlockQ8_0& blk = row_w[b];
            const size_t base = static_cast<size_t>(b) * kQ8_0BlockSize;
#if defined(__x86_64__) || defined(_M_X64)
            __m128 v[MCols];
            for (int m = 0; m < MCols; ++m) {
                v[m] = _mm_setzero_ps();
            }
            for (int half = 0; half < 32; half += 16) {
                __m128 w0, w1, w2, w3;
                unpack_16x_i8_to_f32_sse2(blk.qs + half, w0, w1, w2, w3);
                for (int m = 0; m < MCols; ++m) {
                    const float* xm = xp[m] + base + half;
                    v[m] = _mm_add_ps(v[m], _mm_mul_ps(w0, _mm_loadu_ps(xm + 0)));
                    v[m] = _mm_add_ps(v[m], _mm_mul_ps(w1, _mm_loadu_ps(xm + 4)));
                    v[m] = _mm_add_ps(v[m], _mm_mul_ps(w2, _mm_loadu_ps(xm + 8)));
                    v[m] = _mm_add_ps(v[m], _mm_mul_ps(w3, _mm_loadu_ps(xm + 12)));
                }
            }
            for (int m = 0; m < MCols; ++m) {
                acc[m] += blk.d * hsum_sse2(v[m]);
            }
#else
            float bsum[MCols]{};
            for (int i = 0; i < kQ8_0BlockSize; ++i) {
                const float w = static_cast<float>(blk.qs[i]);
                for (int m = 0; m < MCols; ++m) {
                    bsum[m] += w * xp[m][base + static_cast<size_t>(i)];
                }
            }
            for (int m = 0; m < MCols; ++m) {
                acc[m] += blk.d * bsum[m];
            }
#endif
        }
        for (int m = 0; m < MCols; ++m) {
            yp[m][r] = acc[m];
        }
    }
}

inline void gemv_q8_0_multicol_range(
    const BlockQ8_0* weights,
    const float* x,
    float* y,
    int n_in,
    int n_out,
    int M,
    int r0,
    int r1,
    bool use_nta_prefetch) noexcept {
    int col = 0;
    while (col < M) {
        const int rem = M - col;
        const int step = rem >= 4 ? 4 : rem;
        const float* x_tile = x + static_cast<size_t>(col) * static_cast<size_t>(n_in);
        float* y_tile = y + static_cast<size_t>(col) * static_cast<size_t>(n_out);

        switch (step) {
            case 4:  gemv_q8_0_mn_range<4>(weights, x_tile, y_tile, n_in, n_out, r0, r1, use_nta_prefetch); break;
            case 3:  gemv_q8_0_mn_range<3>(weights, x_tile, y_tile, n_in, n_out, r0, r1, use_nta_prefetch); break;
            case 2:  gemv_q8_0_mn_range<2>(weights, x_tile, y_tile, n_in, n_out, r0, r1, use_nta_prefetch); break;
            default: gemv_q8_0_mn_range<1>(weights, x_tile, y_tile, n_in, n_out, r0, r1, use_nta_prefetch); break;
        }
        col += step;
    }
}

}  // namespace detail

inline void zen5_gemv_q8_0_multicol(
    const BlockQ8_0* weights,
    const float* x,
    float* y,
    int n_in,
    int n_out,
    int M,
    bool use_nta_prefetch = false) noexcept {
    if (weights == nullptr || x == nullptr || y == nullptr ||
        n_in <= 0 || n_out <= 0 || M <= 0 || (n_in % kQ8_0BlockSize) != 0) {
        return;
    }
    detail::gemv_q8_0_multicol_range(weights, x, y, n_in, n_out, M, 0, n_out, use_nta_prefetch);
}

inline void zen5_gemv_q8_0_multicol_tiled(
    const BlockQ8_0* weights,
    const float* x,
    float* y,
    int n_in,
    int n_out,
    int M,
    bool use_nta_prefetch = false) noexcept {
    if (weights == nullptr || x == nullptr || y == nullptr ||
        n_in <= 0 || n_out <= 0 || M <= 0 || (n_in % kQ8_0BlockSize) != 0) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_in / kQ8_0BlockSize) * sizeof(BlockQ8_0);
    const size_t act_bytes = static_cast<size_t>(n_in) * sizeof(float);
    const Zen5TilePlan tile = plan_zen5_l2_tile(row_bytes, n_out, M, act_bytes);
    const int step_rows = tile.tile_rows > 0 ? tile.tile_rows : n_out;

    for (int r0 = 0; r0 < n_out; ) {
        const int r1 = (step_rows < n_out - r0) ? (r0 + step_rows) : n_out;
        detail::gemv_q8_0_multicol_range(weights, x, y, n_in, n_out, M, r0, r1, use_nta_prefetch);
        r0 = r1;
    }
}

}  // namespace strata::kernels

#endif  // STRATA_KERNELS_ZEN5_EXPERT_FASTPATH_HPP
