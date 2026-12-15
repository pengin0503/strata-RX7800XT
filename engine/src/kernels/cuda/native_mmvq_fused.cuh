// Included by native_mmvq.cu after the format dispatchers and their predicates.
// Swift T2-2: no extra device storage or copies, just a different mapping of CTAs.
// Expanded for RX 7800 XT (gfx1101): Q4_0 / Q5_0 / Q8_0 / Q4_K / Q5_K / Q6_K, ncols 2..8, NT-load streaming for large matrices.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
bool rdna_q6k_enabled();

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

} // namespace
#endif

unsigned native_mmvq_fused(const NativeMmvqProjection* p, int count, const void* x_q8_1,
                           int n_in, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!mmvq_env_flag("STRATA_FUSE_DENSE_PROJ", true) || !g_multi_exact || !stream || !x_q8_1 ||
        (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3))
        return 0;

    // Lane 15 Shelf Wave32 fused pair/triple fast path on gfx1101 (M=1..16, Q4_K / Q5_K / Q6_K / IQ4_XS).
    // Handled before mmvq_fusion::plan() so mmvq_fused_plan_test's ncols=2..8 contract remains untouched.
    if (dev_class() == 4 && (count == 2 || count == 3) && p != nullptr && ncols >= 1 && ncols <= 16 &&
        n_in > 0 && (n_in % 256) == 0 && rdna_shelf_mmvq_opt_enabled() &&
        b6_rows_mode() <= 0 && !mmvq_force_rows1()) {
        int i = 0, j = 1;
        if (p[0].type != p[1].type) {
            if (count == 3) {
                j = 2;
                if (p[0].type != p[2].type) i = 1;
            }
        }
        const int t = p[i].type;
        if (p[i].type == p[j].type && (t == 12 || t == 13 || t == 14 || t == 23)) {
            const bool triple = (i == 0 && j == 1 && count == 3 && p[2].type == t);
            const unsigned mask = triple ? 7u : ((1u << i) | (1u << j));
            bool packed_hit = false;
            if (t == 14) {
                const auto& reg = q6_packed_registry();
                packed_hit = reg.count(p[i].weights) || reg.count(p[j].weights) || (triple && reg.count(p[2].weights));
            }
            const bool tc_takeover = (ncols >= dense_i8_tc_min_t() && dense_i8_tc_type_ok(t) && dense_i8_tc_decode_enabled());
            if (!packed_hit && !tc_takeover &&
                !(t == 14 && mmvq_env_flag("STRATA_RDNA3_Q6K_HEAD_W32", false)) &&
                rdna_mmvq_fused_launch(t,
                                       p[i].weights, p[i].y, p[i].rows,
                                       p[j].weights, p[j].y, p[j].rows,
                                       triple ? p[2].weights : nullptr, triple ? p[2].y : nullptr, triple ? p[2].rows : 0,
                                       x_q8_1, n_in, ncols, stream)) {
                launch_check();
                strata::dispatch::kernel(strata::dispatch::kDense, triple ? 33 : 32, t, n_in,
                                         p[i].rows + p[j].rows + (triple ? p[2].rows : 0), ncols);
                return mask;
            }
        }
    }

    const auto plan = mmvq_fusion::plan(p, count, n_in, ncols);
    if (!plan.mask || dev_class() != 4 || b6_rows_mode() > 0 || mmvq_force_rows1()) return 0;

    // Only replace calls using launch_multi_n's exact WARPS x 2 layout. No gfx12
    // automatic rows1, HIP interleave, Volta or >=8-column Q8 WMMA on this path.
    const int type = plan.a.type;
    if (type == 8) {
        if (q8_wave_on() && ncols <= 4) return 0;  // q8_wave_mmvq only handles ncols <= 4; allow fusion for 5..7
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
