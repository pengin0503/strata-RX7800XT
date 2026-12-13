// Included by native_mmvq.cu after the format dispatchers and their predicates.
// Swift T2-2: no extra device storage or copies, just a different mapping of CTAs.
// Expanded for RX 7800 XT (gfx1101): Q8_0 / Q4_K / Q5_K / Q6_K, ncols 2..8, NT-load streaming for large matrices.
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

// Local extension of mmvq_fusion::plan for Q6_K (type 14) and ncols 5..8 without modifying unowned mmvq_fused_plan.hpp.
inline mmvq_fusion::Plan plan_extended(const NativeMmvqProjection* p, int count, int n_in, int ncols) {
    if (auto base = mmvq_fusion::plan(p, count, n_in, ncols); base.mask != 0) return base;
    if (!p || (count != 2 && count != 3) || ncols < 2 || ncols > 8 || n_in <= 0 || n_in > INT_MAX / ncols)
        return {};
    int i = 0, j = 1;
    if (p[0].type != p[1].type) {
        if (count != 3) return {};
        j = 2;
        if (p[0].type != p[2].type) i = 1;
        if (p[i].type != p[j].type) return {};
    }
    const int type = p[i].type;
    if ((type != 8 && type != 12 && type != 13 && type != 14) || n_in % (type == 8 ? 32 : 256)) return {};
    const bool triple = j == 1 && count == 3 && type == p[2].type;
    const unsigned mask = triple ? 7u : (1u << i) | (1u << j);
    int total = 0;
    for (int k = 0; k < count; ++k) {
        if (!(mask & (1u << k))) continue;
        const auto& q = p[k];
        if (q.rows <= 0 || q.rows > INT_MAX - total || !q.weights || !q.y ||
            (reinterpret_cast<std::uintptr_t>(q.weights) & 3) || (reinterpret_cast<std::uintptr_t>(q.y) & 3))
            return {};
        total += q.rows;
    }
    const auto tiles = [](int rows) { return rows / 2 + rows % 2; };
    const int b = tiles(p[i].rows), c = b + tiles(p[j].rows);
    return {p[i], p[j], triple ? p[2] : NativeMmvqProjection{}, b, c, c + (triple ? tiles(p[2].rows) : 0), mask};
}
} // namespace
#endif

unsigned native_mmvq_fused(const NativeMmvqProjection* p, int count, const void* x_q8_1,
                           int n_in, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!mmvq_env_flag("STRATA_FUSE_DENSE_PROJ", false) || !g_multi_exact || !stream || !x_q8_1 ||
        (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3))
        return 0;
    const auto plan = plan_extended(p, count, n_in, ncols);
    if (!plan.mask || dev_class() != 4 || b6_rows_mode() > 0 || mmvq_force_rows1()) return 0;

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
    } else if (rdna_q6k_enabled() && (ncols >= 4 || mmvq_env_flag("STRATA_RDNA_KQ_ALL", false))) {
        return 0;  // leave STRATA_RDNA_Q6K / HIP_FAST_DEC precedence intact when rdna_kq_mmvq would accept it
    }
    if (ncols >= dense_i8_tc_min_t() && dense_i8_tc_type_ok(type) && dense_i8_tc_decode_enabled()) return 0;

    const std::size_t total_rows = std::size_t(plan.a.rows) + std::size_t(plan.b.rows) + std::size_t(plan.c.rows);
    const std::size_t blk_elems = (type == 8) ? 32u : 256u;
    const std::size_t blk_bytes = (type == 8) ? 34u : (type == 12) ? 144u : (type == 13) ? 176u : 210u;
    const bool use_nt = mmvq_nt_weights_enabled(total_rows * std::size_t(n_in / blk_elems) * blk_bytes);

    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type) {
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
