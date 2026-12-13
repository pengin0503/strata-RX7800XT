// Included by native_mmvq.cu after the format dispatchers and their predicates.
// Swift T2-2: no extra device storage or copies, just a different mapping of CTAs.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
bool rdna_q6k_enabled();

namespace {
template<typename F, int NCOLS, bool TS>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_multi_fused_kernel(mmvq_fusion::Plan plan, const Q81Block* x, int n_in) {
    int block = int(blockIdx.x);
    const auto p = plan.select(block);
    native_mmvq_multi_block<F, NCOLS, WARPS, 2, TS>(
        static_cast<const typename F::Block*>(p.weights), x, p.y, n_in, p.rows, block);
}

template<typename F, int NCOLS>
void launch_fused(const mmvq_fusion::Plan& plan, const Q81Block* x, int n_in, cudaStream_t s) {
    const dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        native_mmvq_multi_fused_kernel<F, NCOLS, true><<<plan.blocks, threads, 0, s>>>(plan, x, n_in);
    else
        native_mmvq_multi_fused_kernel<F, NCOLS, false><<<plan.blocks, threads, 0, s>>>(plan, x, n_in);
}

template<typename F>
void launch_fused_cols(const mmvq_fusion::Plan& plan, const Q81Block* x, int n_in, int ncols, cudaStream_t s) {
    switch (ncols) {
        case 2: launch_fused<F, 2>(plan, x, n_in, s); break;
        case 3: launch_fused<F, 3>(plan, x, n_in, s); break;
        case 4: launch_fused<F, 4>(plan, x, n_in, s); break;
    }
}
} // namespace
#endif

unsigned native_mmvq_fused(const NativeMmvqProjection* p, int count, const void* x_q8_1,
                           int n_in, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_FUSE_DENSE_PROJ");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!enabled || !g_multi_exact || !stream || !x_q8_1 || (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3))
        return 0;
    const auto plan = mmvq_fusion::plan(p, count, n_in, ncols);
    if (!plan.mask || dev_class() != 4 || b6_rows_mode() > 0 || mmvq_force_rows1()) return 0;

    // Only replace calls using launch_multi_n's exact WARPS x 2 layout. No gfx12
    // automatic rows1, HIP interleave, Volta or >=8-column Q8 WMMA on this path.
    const int type = plan.a.type;
    if (type == 8) {
        if (q8_wave_on()) return 0;
        const auto& reg = q8_packed_registry();
        if (reg.count(plan.a.weights) || reg.count(plan.b.weights) || (plan.c.rows && reg.count(plan.c.weights)))
            return 0;  // registered weights may no longer contain native GGUF bytes
    } else if (rdna_q6k_enabled()) return 0; // leave STRATA_RDNA_Q6K / HIP_FAST_DEC precedence intact
    if (ncols >= dense_i8_tc_min_t() && dense_i8_tc_type_ok(type) && dense_i8_tc_decode_enabled()) return 0;

    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type) {
        case 8: launch_fused_cols<SmallTraits<Q80Block, 8>>(plan, x, n_in, ncols, s); break;
        case 12: launch_fused_cols<Q4KTraits>(plan, x, n_in, ncols, s); break;
        case 13: launch_fused_cols<Q5KTraits>(plan, x, n_in, ncols, s); break;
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
