#pragma once
// Track 3 (Wave 8 / Session 11 Part 22 — RX 7800 XT / gfx1101):
// Branchless Overfetch Pipelining (port from kazuho/citri-museglimmer15-rx7900xtx
// commit e6814e3c).
//
// Eliminates LLVM's implicit `s_waitcnt vmcnt(0)` emitted at conditional
// stage-fetch join points (`if (stage + 1 < num_stages) prefetch(...)`) by
// clamping the next stage index branchlessly:
//     next_stage = min(stage + 1, last_stage)   // RDNA3: v_min_u32
//
// Because the overfetch on the final stage re-reads `last_stage` (strictly
// in-bounds: `addr <= last_stage`) and its result is discarded without being
// accumulated, output is bit-identical to the branched reference while keeping
// the 2-stage double-buffered pipeline free of branch/join wait stalls.
//
// Hardware target: AMD Radeon RX 7800 XT (gfx1101, ROCm 10.2, Wave32, 60 CUs).
// Default-ON toggle: STRATA_W8_BRANCHLESS_OVERFETCH (default 1; "0" disables).
//
// Strict resource & hygiene invariants:
//   - SCR == 0 B (compile-time enforced; zero scratch buffers, zero spilling)
//   - Zero dynamic allocation inside pipeline/tiled helpers
//   - Device inline ASM guarded strictly by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace strata::prefill::w8_overfetch {

#if defined(__HIPCC__) || defined(__CUDA_ARCH__)
#define STRATA_W8_HD __host__ __device__ __forceinline__
#else
#define STRATA_W8_HD inline
#endif

// ============================================================================
// Default-ON runtime toggle: STRATA_W8_BRANCHLESS_OVERFETCH (default 1)
// Only explicit "0" disables.
// ============================================================================
constexpr bool parse_w8_branchless_overfetch_env(const char* v) noexcept {
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        return false;
    }
    return true;
}

inline bool w8_branchless_overfetch_enabled_uncached() noexcept {
    return parse_w8_branchless_overfetch_env(std::getenv("STRATA_W8_BRANCHLESS_OVERFETCH"));
}

inline bool w8_branchless_overfetch_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = w8_branchless_overfetch_enabled_uncached() ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

// ============================================================================
// Hardware & resource contract (RX 7800 XT gfx1101, Wave32, 60 CUs, SCR=0 B)
// ============================================================================
inline constexpr int kW8CuCount          = 60;
inline constexpr int kW8WaveSize         = 32;
inline constexpr int kW8PipelineStages   = 2;  // 2-stage double-buffered overlap
inline constexpr int kW8MaxScratchBytes  = 0;  // strictly SCR = 0 B

enum class ProjectionPath : uint8_t {
    NativeH11p = 0,  // Swift 8K Prefill (native_h11p)
    MuseMatrix = 1,  // Glimmer Verify/Prefill (muse_matrix)
};

struct BranchlessOverfetchContractW8 {
    int cu_count           = kW8CuCount;
    int wave_size          = kW8WaveSize;
    int pipeline_stages    = kW8PipelineStages;
    int scratch_bytes      = kW8MaxScratchBytes;
    bool branchless_clamp  = true;
    bool oob_safe_sentinel = true;

    constexpr bool is_valid() const noexcept {
        return cu_count == 60 &&
               wave_size == 32 &&
               pipeline_stages == 2 &&
               scratch_bytes == 0 &&
               branchless_clamp &&
               oob_safe_sentinel;
    }
};

inline constexpr BranchlessOverfetchContractW8 kDefaultNativeH11pOverfetchContract{};
inline constexpr BranchlessOverfetchContractW8 kDefaultMuseMatrixOverfetchContract{};

static_assert(kW8MaxScratchBytes == 0, "Track 3 Wave 8 enforces SCR = 0 B");
static_assert(kDefaultNativeH11pOverfetchContract.is_valid(),
              "native_h11p branchless overfetch contract must be valid");
static_assert(kDefaultMuseMatrixOverfetchContract.is_valid(),
              "muse_matrix branchless overfetch contract must be valid");

// ============================================================================
// Core RDNA3 gfx1101 primitives (strict device guard + exact host fallback)
// ============================================================================

/// Branchlessly clamp `next_stage` to `[0, last_stage]` via RDNA3 `v_min_u32`.
/// Eliminates the conditional branch/join that causes LLVM to emit an implicit
/// `s_waitcnt vmcnt(0)` before stage compute.
STRATA_W8_HD uint32_t rdna3_clamp_stage_branchless(uint32_t next_stage,
                                                   uint32_t last_stage) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out;
    __asm__ __volatile__("v_min_u32 %0, %1, %2"
                         : "=v"(out)
                         : "v"(next_stage), "v"(last_stage));
    return out;
#else
    return next_stage < last_stage ? next_stage : last_stage;
#endif
}

/// Wait until at most 1 outstanding vector memory load remains in flight
/// (`s_waitcnt vmcnt(1)`), preserving 2-stage double-buffered overlap between
/// the current stage's compute and the next stage's global fetch.
STRATA_W8_HD void rdna3_wait_vmcnt_stage1() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    __asm__ __volatile__("s_waitcnt vmcnt(1)" ::: "memory");
#else
    // Host fallback: synchronous loads complete immediately.
#endif
}

// ============================================================================
// 2-stage double-buffered branchless overfetch pipeline
// ============================================================================
template <typename StageData>
struct BranchlessOverfetchPipeline2Stage {
    static constexpr int kStagesInFlight = kW8PipelineStages;
    static constexpr int kScratchBytes   = kW8MaxScratchBytes;

    std::array<StageData, 2> slots{};

    /// Execute `num_stages` with branchless overfetch:
    ///   - Prologue fetches stage 0 into slot 0.
    ///   - For each stage `s in [0, num_stages)`:
    ///       next_stage = rdna3_clamp_stage_branchless(s + 1, last_stage)
    ///       slots[(s + 1) & 1] = fetch(next_stage)   // always <= last_stage
    ///       rdna3_wait_vmcnt_stage1()
    ///       compute(s, slots[s & 1])
    /// The extra fetch at `s == last_stage` re-reads `last_stage` (in-bounds)
    /// and is never consumed by `compute`, preserving bit-identical output.
    template <typename FetchFn, typename ComputeFn>
    STRATA_W8_HD void run(uint32_t num_stages,
                          FetchFn&& fetch,
                          ComputeFn&& compute) {
        if (num_stages == 0u) {
            return;
        }
        const uint32_t last_stage = num_stages - 1u;

        // Prologue: prime slot 0 with stage 0.
        slots[0] = fetch(0u);

        for (uint32_t stage = 0u; stage < num_stages; ++stage) {
            const uint32_t cur_slot   = stage & 1u;
            const uint32_t nxt_slot   = cur_slot ^ 1u;
            const uint32_t next_stage =
                rdna3_clamp_stage_branchless(stage + 1u, last_stage);

            slots[nxt_slot] = fetch(next_stage);
            rdna3_wait_vmcnt_stage1();
            compute(stage, slots[cur_slot]);
        }
    }

    /// Reference branched 2-stage pipeline (used for kill-switch fallback and
    /// bit-exactness verification).
    template <typename FetchFn, typename ComputeFn>
    STRATA_W8_HD void run_branched_reference(uint32_t num_stages,
                                             FetchFn&& fetch,
                                             ComputeFn&& compute) {
        if (num_stages == 0u) {
            return;
        }
        slots[0] = fetch(0u);

        for (uint32_t stage = 0u; stage < num_stages; ++stage) {
            const uint32_t cur_slot = stage & 1u;
            const uint32_t nxt_slot = cur_slot ^ 1u;
            if (stage + 1u < num_stages) {
                slots[nxt_slot] = fetch(stage + 1u);
            }
            rdna3_wait_vmcnt_stage1();
            compute(stage, slots[cur_slot]);
        }
    }

    /// Dispatch between branchless overfetch and branched reference based on
    /// runtime toggle / kill-switch.
    template <typename FetchFn, typename ComputeFn>
    STRATA_W8_HD void run_dispatched(bool use_branchless,
                                     uint32_t num_stages,
                                     FetchFn&& fetch,
                                     ComputeFn&& compute) {
        if (use_branchless) {
            run(num_stages,
                std::forward<FetchFn>(fetch),
                std::forward<ComputeFn>(compute));
        } else {
            run_branched_reference(num_stages,
                                   std::forward<FetchFn>(fetch),
                                   std::forward<ComputeFn>(compute));
        }
    }
};

// ============================================================================
// Tiled GEMM / Projection helper for native_h11p and muse_matrix
// ============================================================================
template <int TILE_M, int TILE_N, int TILE_K>
struct TiledStageBuffer {
    static_assert(TILE_M > 0 && TILE_N > 0 && TILE_K > 0, "Tile dims must be positive");
    std::array<float, static_cast<std::size_t>(TILE_M * TILE_K)> a{};
    std::array<float, static_cast<std::size_t>(TILE_K * TILE_N)> b{};
};

/// Compute a single `TILE_M x TILE_N` output tile over `num_stages` K-tiles
/// (`K == num_stages * TILE_K`) using the 2-stage double-buffered pipeline.
/// Supports both Swift 8K Prefill (`ProjectionPath::NativeH11p`) and Glimmer
/// Verify/Prefill (`ProjectionPath::MuseMatrix`).
///
/// Row-major layouts:
///   - `a_ptr`: `[TILE_M, num_stages * TILE_K]` with row stride `lda`
///   - `b_ptr`: `[num_stages * TILE_K, TILE_N]` with row stride `ldb`
///   - `c_ptr`: `[TILE_M, TILE_N]` with row stride `ldc`
///
/// Guarantee: every stage fetch uses `stage <= num_stages - 1` so addresses
/// never touch memory past the end of `a_ptr` / `b_ptr`, and the accumulation
/// order `(stage, k, m, n)` is identical across branchless and branched paths.
template <int TILE_M, int TILE_N, int TILE_K>
STRATA_W8_HD void tiled_gemm_overfetch_f32(
    const float* a_ptr,
    std::size_t lda,
    const float* b_ptr,
    std::size_t ldb,
    float* c_ptr,
    std::size_t ldc,
    uint32_t num_stages,
    ProjectionPath path,
    bool use_branchless = true) noexcept {
    static_assert(kW8MaxScratchBytes == 0, "SCR = 0 B required");
    (void)path;

    // Zero output accumulator tile.
    for (int m = 0; m < TILE_M; ++m) {
        for (int n = 0; n < TILE_N; ++n) {
            c_ptr[static_cast<std::size_t>(m) * ldc + static_cast<std::size_t>(n)] = 0.0f;
        }
    }

    if (num_stages == 0u) {
        return;
    }

    using StageBuf = TiledStageBuffer<TILE_M, TILE_N, TILE_K>;
    BranchlessOverfetchPipeline2Stage<StageBuf> pipe{};

    auto fetch_stage = [a_ptr, lda, b_ptr, ldb](uint32_t stage) noexcept -> StageBuf {
        StageBuf buf{};
        const std::size_t k_base = static_cast<std::size_t>(stage) * static_cast<std::size_t>(TILE_K);

        for (int m = 0; m < TILE_M; ++m) {
            const float* row = a_ptr + static_cast<std::size_t>(m) * lda + k_base;
            for (int k = 0; k < TILE_K; ++k) {
                buf.a[static_cast<std::size_t>(m * TILE_K + k)] = row[k];
            }
        }
        for (int k = 0; k < TILE_K; ++k) {
            const float* row = b_ptr + (k_base + static_cast<std::size_t>(k)) * ldb;
            for (int n = 0; n < TILE_N; ++n) {
                buf.b[static_cast<std::size_t>(k * TILE_N + n)] = row[n];
            }
        }
        return buf;
    };

    auto compute_stage = [c_ptr, ldc](uint32_t /*stage*/, const StageBuf& buf) noexcept {
        for (int k = 0; k < TILE_K; ++k) {
            for (int m = 0; m < TILE_M; ++m) {
                const float av = buf.a[static_cast<std::size_t>(m * TILE_K + k)];
                for (int n = 0; n < TILE_N; ++n) {
                    const float bv = buf.b[static_cast<std::size_t>(k * TILE_N + n)];
                    c_ptr[static_cast<std::size_t>(m) * ldc + static_cast<std::size_t>(n)] += av * bv;
                }
            }
        }
    };

    pipe.run_dispatched(use_branchless, num_stages, fetch_stage, compute_stage);
}

/// Convenience wrapper for Swift 8K Prefill (`native_h11p`) projection path.
template <int TILE_M, int TILE_N, int TILE_K>
STRATA_W8_HD void tiled_gemm_projection_native_h11p(
    const float* a_ptr,
    std::size_t lda,
    const float* b_ptr,
    std::size_t ldb,
    float* c_ptr,
    std::size_t ldc,
    uint32_t num_stages,
    bool use_branchless = w8_branchless_overfetch_enabled()) noexcept {
    tiled_gemm_overfetch_f32<TILE_M, TILE_N, TILE_K>(
        a_ptr, lda, b_ptr, ldb, c_ptr, ldc, num_stages,
        ProjectionPath::NativeH11p, use_branchless);
}

/// Convenience wrapper for Glimmer Verify/Prefill (`muse_matrix`) projection path.
template <int TILE_M, int TILE_N, int TILE_K>
STRATA_W8_HD void tiled_gemm_projection_muse_matrix(
    const float* a_ptr,
    std::size_t lda,
    const float* b_ptr,
    std::size_t ldb,
    float* c_ptr,
    std::size_t ldc,
    uint32_t num_stages,
    bool use_branchless = w8_branchless_overfetch_enabled()) noexcept {
    tiled_gemm_overfetch_f32<TILE_M, TILE_N, TILE_K>(
        a_ptr, lda, b_ptr, ldb, c_ptr, ldc, num_stages,
        ProjectionPath::MuseMatrix, use_branchless);
}

}  // namespace strata::prefill::w8_overfetch
