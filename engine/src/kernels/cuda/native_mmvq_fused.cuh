// Included by native_mmvq.cu after the format dispatchers and their predicates.
// Swift T2-2: no extra device storage or copies, just a different mapping of CTAs.
// Expanded for RX 7800 XT (gfx1101): Q4_0 / Q5_0 / Q8_0 / Q4_K / Q5_K / Q6_K, ncols 2..8, NT-load streaming for large matrices.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
bool rdna_q6k_enabled();
bool rdna_kq_fused_mmvq(int type,
                        const void* w0, float* y0, int r0,
                        const void* w1, float* y1, int r1,
                        const void* w2, float* y2, int r2,
                        const void* x_q8_1, int n_in, int ncols, void* stream);

namespace {
template<typename F, int NCOLS, bool TS, bool NT>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_multi_fused_kernel(mmvq_fusion::Plan plan, const Q81Block* x, int n_in) {
    int block = int(blockIdx.x);
    const auto p = plan.select(block);
    native_mmvq_multi_block<F, NCOLS, WARPS, 2, TS, NT>(
        static_cast<const typename F::Block*>(p.weights), x, p.y, n_in, p.rows, block);
}

template<typename F, int NCOLS>
void launch_fused(const mmvq_fusion::Plan& plan, const Q81Block* x, int n_in, bool use_nt, cudaStream_t s) {
    const dim3 threads(WARP, WARPS);
    if (use_nt) {
        if (s26_tsum_on())
            native_mmvq_multi_fused_kernel<F, NCOLS, true, true><<<plan.blocks, threads, 0, s>>>(plan, x, n_in);
        else
            native_mmvq_multi_fused_kernel<F, NCOLS, false, true><<<plan.blocks, threads, 0, s>>>(plan, x, n_in);
    } else {
        if (s26_tsum_on())
            native_mmvq_multi_fused_kernel<F, NCOLS, true, false><<<plan.blocks, threads, 0, s>>>(plan, x, n_in);
        else
            native_mmvq_multi_fused_kernel<F, NCOLS, false, false><<<plan.blocks, threads, 0, s>>>(plan, x, n_in);
    }
}

template<typename F>
void launch_fused_cols(const mmvq_fusion::Plan& plan, const Q81Block* x, int n_in, int ncols, bool use_nt, cudaStream_t s) {
    switch (ncols) {
        case 2: launch_fused<F, 2>(plan, x, n_in, use_nt, s); break;
        case 3: launch_fused<F, 3>(plan, x, n_in, use_nt, s); break;
        case 4: launch_fused<F, 4>(plan, x, n_in, use_nt, s); break;
        case 5: launch_fused<F, 5>(plan, x, n_in, use_nt, s); break;
        case 6: launch_fused<F, 6>(plan, x, n_in, use_nt, s); break;
        case 7: launch_fused<F, 7>(plan, x, n_in, use_nt, s); break;
        case 8: launch_fused<F, 8>(plan, x, n_in, use_nt, s); break;
    }
}

// The generic T=1 Q6_K control uses q6_q8_dot<true> with two
// ordered accumulate steps. Q6KTraits::dot's single a*b+c*d expression
// can contract the other product, so share the single-row code verbatim.
struct T1Q6KTraits : Q6KTraits {
    using W = const Q6KBlock*;
    __device__ static W load(W w, int) { return w; }
    __device__ static float apply(W w, const Q81Block* x, int iqs) {
        return q6_q8_dot<true>(w, x, iqs);
    }
};

// Plain decode: pin K so both rows share activation loads in straight-line
// code. Keep the original 4-wave dot order, NOT a different reduction tree.
// IQ4_XS has only 8 blocks at K=2048; waves 2 and 3 would only add zero.
template<typename F, int NW, int Rows, bool NT>
__launch_bounds__(NW * WARP, 4)
__global__ void native_mmvq_t1_fused_kernel(mmvq_fusion::Plan plan, const Q81Block* x) {
    constexpr int bpr = 2048 / F::DIV;
    static_assert((NW == WARPS && bpr >= F::BPI) ||
                  (NW == 2 && std::is_same_v<F, IQ4XSTraits> && bpr == F::BPI / 2));
    int tile = int(blockIdx.x);
    const auto p = plan.select(tile);
    const std::size_t row = std::size_t(tile) * Rows;
    const auto* w = static_cast<const typename F::Block*>(p.weights) + row * bpr;
    native_mmvq_multi_block<F, 1, NW, Rows, false, NT>(w, x, p.y + row, 2048, Rows, 0);
}

// The desktop Q8_WAVE path uses an explicit FMA. Preserve that exact body
// while pairing adjacent rows in each wave. Matrix boundaries are tile aligned.
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_t1_wave_fused_kernel(mmvq_fusion::Plan plan, const Q81Block* x) {
    int tile = int(blockIdx.x) * WARPS + int(threadIdx.x) / WARP;
    if (tile >= plan.blocks) return;
    const auto p = plan.select(tile);
    const std::size_t row = std::size_t(tile) * 2;
    q8_wave32_block<64, 1, 2>(static_cast<const Q80Block*>(p.weights) + row * 64, x, p.y + row, 2, 0);
}

unsigned launch_fused_t1(const mmvq_fusion::Plan& plan, const Q81Block* x, cudaStream_t s) {
    const int type = plan.a.type;
    const dim3 threads(WARP, WARPS);
    const int rows = plan.a.rows + plan.b.rows + plan.c.rows;
    int marker = 36;
    if (type == 8) {
        const auto& reg = q8_packed_registry();
        if (reg.count(plan.a.weights) || reg.count(plan.b.weights) || (plan.c.rows && reg.count(plan.c.weights)))
            return 0;
        using F = SmallTraits<Q80Block, 8>;
        if (q8_wave_on()) {
            if (plan.a.rows > 65536 || plan.b.rows > 65536 || plan.c.rows > 65536) return 0;
            marker = 37;
            native_mmvq_t1_wave_fused_kernel<<<unsigned((plan.blocks + WARPS - 1) / WARPS),
                                                WARPS * WARP, 0, s>>>(plan, x);
        } else {
            // Preserve the original per-matrix cache hint, not the concatenated size.
            auto nt = [](int n) { return mmvq_nt_weights_enabled(std::size_t(n) * 64 * sizeof(Q80Block)); };
            const bool use_nt = nt(plan.a.rows);
            if (use_nt != nt(plan.b.rows) || (plan.c.rows && use_nt != nt(plan.c.rows))) return 0;
            if (use_nt)
                native_mmvq_t1_fused_kernel<F, WARPS, 2, true><<<plan.blocks, threads, 0, s>>>(plan, x);
            else
                native_mmvq_t1_fused_kernel<F, WARPS, 2, false><<<plan.blocks, threads, 0, s>>>(plan, x);
        }
    } else {
        if (type == 14) {
            // Do not bypass either the in-place plane registry or a different dot order.
            const auto& reg = q6_packed_registry();
            if (rdna_q6k_enabled() || mmvq_env_flag("STRATA_RDNA3_Q6K_HEAD_W32", false) ||
                native_q6_k_packed_enabled() || reg.count(plan.a.weights) || reg.count(plan.b.weights) ||
                (plan.c.rows && reg.count(plan.c.weights))) return 0;
        } else if ((type == 23 || type == 12 || type == 13) &&
                   rdna_q6k_enabled() && (type == 23 || strata::common::env_flag_enabled("STRATA_RDNA_KQ_ALL"))) {
            return 0;
        }
        if (native_mmvq_il_supported(type, 1, plan.a.rows) || native_mmvq_il_supported(type, 1, plan.b.rows) ||
            (plan.c.rows && native_mmvq_il_supported(type, 1, plan.c.rows))) return 0;
        // K=2048 covers four full waves of small-block and Q3_K dots,
        // or two iterations of four waves for Q6_K. Reuse x across rows
        // without changing the original per-lane accumulation sequence.
        if (type == 2)
            native_mmvq_t1_fused_kernel<SmallTraits<Q40Block, 4>, WARPS, 2, false><<<plan.blocks, threads, 0, s>>>(plan, x);
        else if (type == 6)
            native_mmvq_t1_fused_kernel<SmallTraits<Q50Block, 4>, WARPS, 2, false><<<plan.blocks, threads, 0, s>>>(plan, x);
        else if (type == 20)
            native_mmvq_t1_fused_kernel<SmallTraits<IQ4NLBlock, 4>, WARPS, 2, false><<<plan.blocks, threads, 0, s>>>(plan, x);
        else if (type == 11)
            native_mmvq_t1_fused_kernel<Q3KTraits, WARPS, 2, false><<<plan.blocks, threads, 0, s>>>(plan, x);
        else if (type == 14)
            native_mmvq_t1_fused_kernel<T1Q6KTraits, WARPS, 2, false><<<plan.blocks, threads, 0, s>>>(plan, x);
        else if (type == 12)
            native_mmvq_t1_fused_kernel<Q4KTraits, WARPS, 2, true><<<plan.blocks, threads, 0, s>>>(plan, x);
        else if (type == 13)
            native_mmvq_t1_fused_kernel<Q5KTraits, WARPS, 2, true><<<plan.blocks, threads, 0, s>>>(plan, x);
        else if (type == 23)
            native_mmvq_t1_fused_kernel<IQ4XSTraits, 2, 4, false><<<plan.blocks, dim3(WARP, 2), 0, s>>>(plan, x);
        else return 0;
    }
    launch_check();
    // Capture or eager submission, not elapsed time or graph replay count.
    // Only log the actual split QKV+Z shape, never an unrelated Q8 pair.
    if (plan.a.rows == 8192 && plan.b.rows == 4096 && plan.mask == 3) {
        static const int logged = std::fprintf(stderr, "strata dense T1: fused 2048x(8192+4096) gfx1101\n");
        (void) logged;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, marker, type, 2048, rows, 1);
    return plan.mask;
}

} // namespace
#endif

unsigned native_mmvq_fused(const NativeMmvqProjection* p, int count, const void* x_q8_1,
                           int n_in, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!mmvq_env_flag(ncols == 1 ? "STRATA_FUSE_DENSE_T1" : "STRATA_FUSE_DENSE_PROJ", false) ||
        !g_multi_exact || !stream || !x_q8_1 ||
        (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3))
        return 0;
    auto plan = mmvq_fusion::plan(p, count, n_in, ncols);
    // Don't add another environment lookup to a previously eligible fast path.
    if (!plan.mask && ncols == 1 && n_in == 2048) {
        const char* extra = std::getenv("STRATA_FUSE_DENSE_T1_EXTRA_FORMATS");
        if (extra && extra[0] == '1' && !extra[1])
            plan = mmvq_fusion::plan(p, count, n_in, ncols, extra);
    }
    if (!plan.mask || dev_class() != 4 || b6_rows_mode() > 0 || mmvq_force_rows1()) return 0;

    if (ncols == 1) {
        if (dense_i8_tc_min_t() <= 1 && dense_i8_tc_type_ok(plan.a.type) && dense_i8_tc_decode_enabled()) return 0;
#if defined(__HIP_PLATFORM_AMD__)
        if ((plan.a.type == 12 || plan.a.type == 13) && rdna_q6k_enabled() &&
            mmvq_env_flag("STRATA_RDNA_KQ_W2", false) &&
            rdna_kq_fused_mmvq(plan.a.type,
                               plan.a.weights, plan.a.y, plan.a.rows,
                               plan.b.weights, plan.b.y, plan.b.rows,
                               plan.c.weights, plan.c.y, plan.c.rows,
                               x_q8_1, n_in, 1, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, plan.c.rows ? 35 : 34, plan.a.type, n_in,
                                     plan.a.rows + plan.b.rows + plan.c.rows, 1);
            return plan.mask;
        }
#endif
        return launch_fused_t1(plan, static_cast<const Q81Block*>(x_q8_1), static_cast<cudaStream_t>(stream));
    }

    // Only replace calls using launch_multi_n's exact WARPS x 2 layout. No gfx12
    // automatic rows1, HIP interleave, Volta or >=8-column Q8 WMMA on this path.
    const int type = plan.a.type;
    if (type == 8) {
        if (q8_wave_on()) return 0;
        if (ncols >= 8 && rdna_q6k_enabled() && mmvq_env_flag("STRATA_RDNA_Q80_WMMA", true)) return 0;
        const auto& reg = q8_packed_registry();
        if (reg.count(plan.a.weights) || reg.count(plan.b.weights) || (plan.c.rows && reg.count(plan.c.weights)))
            return 0;  // registered weights may no longer contain native GGUF bytes
    } else if (type == 14) {
        if (rdna_q6k_enabled() || mmvq_env_flag("STRATA_RDNA3_Q6K_HEAD_W32", false)) return 0;
        const auto& reg = q6_packed_registry();
        if (reg.count(plan.a.weights) || reg.count(plan.b.weights) || (plan.c.rows && reg.count(plan.c.weights)))
            return 0;
    } else if ((type == 12 || type == 13) && rdna_q6k_enabled() && (ncols >= 4 || mmvq_env_flag("STRATA_RDNA_KQ_ALL", false))) {
        if (mmvq_env_flag("STRATA_RDNA_KQ_FUSED", false) &&
            rdna_kq_fused_mmvq(type,
                               plan.a.weights, plan.a.y, plan.a.rows,
                               plan.b.weights, plan.b.y, plan.b.rows,
                               plan.c.weights, plan.c.y, plan.c.rows,
                               x_q8_1, n_in, ncols, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, plan.c.rows ? 35 : 34, type, n_in,
                                     plan.a.rows + plan.b.rows + plan.c.rows, ncols);
            return plan.mask;
        }
        return 0;  // leave STRATA_RDNA_Q6K / HIP_FAST_DEC precedence intact when rdna_kq_mmvq would accept it
    }
    if (ncols >= dense_i8_tc_min_t() && dense_i8_tc_type_ok(type) && dense_i8_tc_decode_enabled()) return 0;

    const int total_rows = plan.a.rows + plan.b.rows + plan.c.rows;
    const bool use_nt = type != 2 && type != 6 &&
        mmvq_nt_weights_enabled(native_mmvq_weight_bytes(type, n_in, total_rows));

    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type) {
        case 2: launch_fused_cols<SmallTraits<Q40Block, 4>>(plan, x, n_in, ncols, false, s); break;
        case 6: launch_fused_cols<SmallTraits<Q50Block, 4>>(plan, x, n_in, ncols, false, s); break;
        case 8: launch_fused_cols<SmallTraits<Q80Block, 8>>(plan, x, n_in, ncols, use_nt, s); break;
        case 12: launch_fused_cols<Q4KTraits>(plan, x, n_in, ncols, use_nt, s); break;
        case 13: launch_fused_cols<Q5KTraits>(plan, x, n_in, ncols, use_nt, s); break;
        case 14: launch_fused_cols<Q6KTraits>(plan, x, n_in, ncols, use_nt, s); break;
        default: return 0;
    }
    launch_check();
    strata::dispatch::kernel(strata::dispatch::kDense, plan.c.rows ? 33 : 32, type, n_in,
                             plan.a.rows + plan.b.rows + plan.c.rows, ncols);
    return plan.mask;
#else
    (void) p; (void) count; (void) x_q8_1; (void) n_in; (void) ncols; (void) stream;
    return 0;
#endif
}
