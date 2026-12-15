// Included by native_mmvq.cu after the format dispatchers and their predicates.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) Super-Fused Multi-Projection & Direct Consumer Handoff:
//   - STRATA_GFX11_MMVQ_SUPERFUSE (default ON on gfx1101 via lock-free std::atomic + std::strtol):
//     Collapses 2..4 sibling dense projections sharing the same activation (Q+K+V, GDN in_proj_qkvz+in_proj_ba,
//     shared expert gate+up, QSA projections) into a single Wave32 super-dispatch.
//   - Loads or quantizes (float -> block_q8_1) the shared activation ONCE per K-tile into __align__(16) LDS
//     and streams across up to 4 sibling weight matrices.
//   - Supports direct consumer handoff epilogue: gate+up -> SwiGLU (FP32) and direct block_q8_1 requantization
//     for downstream down_proj, eliminating intermediate FP32 buffers and the separate SwiGLU+Q8_1 launch.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
bool rdna_q6k_enabled();
bool rdna_mmvq_superfuse_enabled();
unsigned rdna_superfuse_mmvq(const NativeMmvqProjection* p, int count, const void* xq,
                             int n_in, int ncols, void* stream);

namespace {

template <typename F, int NCOLS, bool NT, bool QUANT_F32>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_superfuse_shared_kernel(SuperfusePlan plan, const float* __restrict__ x_f32,
                                                    const Q81Block* __restrict__ x_q8_1, int n_in) {
    native_mmvq_superfuse_shared_block<F, NCOLS, WARPS, 2, NT, QUANT_F32>(plan, x_f32, x_q8_1, n_in, int(blockIdx.x));
}

template <typename F, int NCOLS, bool NT, bool QUANT_F32>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_superfuse_hetero_kernel(SuperfusePlan plan, const float* __restrict__ x_f32,
                                                    const Q81Block* __restrict__ x_q8_1, int n_in) {
    native_mmvq_superfuse_hetero_block<F, NCOLS, WARPS, 2, NT, QUANT_F32>(plan, x_f32, x_q8_1, n_in, int(blockIdx.x));
}

template <typename F, int NCOLS, bool NT, bool QUANT_F32, MmvqSuperfuseEpilogue EPILOGUE>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_swiglu_superfuse_kernel(const typename F::Block* __restrict__ w_gate,
                                                    const typename F::Block* __restrict__ w_up,
                                                    const float* __restrict__ x_f32,
                                                    const Q81Block* __restrict__ x_q8_1,
                                                    float* __restrict__ swiglu_fp32_out,
                                                    Q81Block* __restrict__ swiglu_q8_1_out,
                                                    int n_in, int n_ff) {
    native_mmvq_swiglu_q8_1_block<F, NCOLS, NT, QUANT_F32, EPILOGUE>(
        w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, int(blockIdx.x));
}

template <typename F, int NCOLS, bool NT, bool QUANT_F32>
void launch_superfuse_impl(const SuperfusePlan& plan, const float* x_f32, const Q81Block* x_q8_1,
                           int n_in, cudaStream_t s) {
    const dim3 threads(WARP, WARPS);
    if (plan.uniform_rows) {
        const unsigned blocks = unsigned((plan.proj[0].rows + 1) >> 1);
        native_mmvq_superfuse_shared_kernel<F, NCOLS, NT, QUANT_F32><<<blocks, threads, 0, s>>>(
            plan, x_f32, x_q8_1, n_in);
    } else {
        native_mmvq_superfuse_hetero_kernel<F, NCOLS, NT, QUANT_F32><<<unsigned(plan.blocks), threads, 0, s>>>(
            plan, x_f32, x_q8_1, n_in);
    }
}

template <typename F, int NCOLS>
void launch_superfuse_cfg(const SuperfusePlan& plan, const float* x_f32, const Q81Block* x_q8_1,
                          int n_in, bool use_nt, bool quant_f32, cudaStream_t s) {
    if (quant_f32) {
        if (use_nt) launch_superfuse_impl<F, NCOLS, true, true>(plan, x_f32, x_q8_1, n_in, s);
        else        launch_superfuse_impl<F, NCOLS, false, true>(plan, x_f32, x_q8_1, n_in, s);
    } else {
        if (use_nt) launch_superfuse_impl<F, NCOLS, true, false>(plan, x_f32, x_q8_1, n_in, s);
        else        launch_superfuse_impl<F, NCOLS, false, false>(plan, x_f32, x_q8_1, n_in, s);
    }
}

template <typename F>
void launch_superfuse_cols(const SuperfusePlan& plan, const float* x_f32, const Q81Block* x_q8_1,
                           int n_in, int ncols, bool use_nt, bool quant_f32, cudaStream_t s) {
    switch (ncols) {
        case 1: launch_superfuse_cfg<F, 1>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        case 2: launch_superfuse_cfg<F, 2>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        case 3: launch_superfuse_cfg<F, 3>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        case 4: launch_superfuse_cfg<F, 4>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        case 5: launch_superfuse_cfg<F, 5>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        case 6: launch_superfuse_cfg<F, 6>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        case 7: launch_superfuse_cfg<F, 7>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        case 8: launch_superfuse_cfg<F, 8>(plan, x_f32, x_q8_1, n_in, use_nt, quant_f32, s); break;
        default: break;
    }
}

template <typename F, int NCOLS, bool NT, bool QUANT_F32, MmvqSuperfuseEpilogue EPILOGUE>
void launch_swiglu_superfuse_impl(const void* w_gate, const void* w_up,
                                  const float* x_f32, const Q81Block* x_q8_1,
                                  float* swiglu_fp32_out, Q81Block* swiglu_q8_1_out,
                                  int n_in, int n_ff, cudaStream_t s) {
    const dim3 threads(WARP, WARPS);
    const unsigned blocks = unsigned((n_ff + Q8K - 1) / Q8K);
    native_mmvq_swiglu_superfuse_kernel<F, NCOLS, NT, QUANT_F32, EPILOGUE><<<blocks, threads, 0, s>>>(
        static_cast<const typename F::Block*>(w_gate),
        static_cast<const typename F::Block*>(w_up),
        x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff);
}

template <typename F, int NCOLS, MmvqSuperfuseEpilogue EPILOGUE>
void launch_swiglu_superfuse_cfg(const void* w_gate, const void* w_up,
                                 const float* x_f32, const Q81Block* x_q8_1,
                                 float* swiglu_fp32_out, Q81Block* swiglu_q8_1_out,
                                 int n_in, int n_ff, bool use_nt, bool quant_f32, cudaStream_t s) {
    if (quant_f32) {
        if (use_nt) launch_swiglu_superfuse_impl<F, NCOLS, true, true, EPILOGUE>(
                        w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, s);
        else        launch_swiglu_superfuse_impl<F, NCOLS, false, true, EPILOGUE>(
                        w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, s);
    } else {
        if (use_nt) launch_swiglu_superfuse_impl<F, NCOLS, true, false, EPILOGUE>(
                        w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, s);
        else        launch_swiglu_superfuse_impl<F, NCOLS, false, false, EPILOGUE>(
                        w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, s);
    }
}

template <typename F, MmvqSuperfuseEpilogue EPILOGUE>
void launch_swiglu_superfuse_cols(const void* w_gate, const void* w_up,
                                  const float* x_f32, const Q81Block* x_q8_1,
                                  float* swiglu_fp32_out, Q81Block* swiglu_q8_1_out,
                                  int n_in, int n_ff, int ncols, bool use_nt, bool quant_f32, cudaStream_t s) {
    switch (ncols) {
        case 1: launch_swiglu_superfuse_cfg<F, 1, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        case 2: launch_swiglu_superfuse_cfg<F, 2, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        case 3: launch_swiglu_superfuse_cfg<F, 3, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        case 4: launch_swiglu_superfuse_cfg<F, 4, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        case 5: launch_swiglu_superfuse_cfg<F, 5, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        case 6: launch_swiglu_superfuse_cfg<F, 6, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        case 7: launch_swiglu_superfuse_cfg<F, 7, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        case 8: launch_swiglu_superfuse_cfg<F, 8, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, use_nt, quant_f32, s); break;
        default: break;
    }
}

template <MmvqSuperfuseEpilogue EPILOGUE>
bool dispatch_swiglu_superfuse_type(int type, const void* w_gate, const void* w_up,
                                    const float* x_f32, const Q81Block* x_q8_1,
                                    float* swiglu_fp32_out, Q81Block* swiglu_q8_1_out,
                                    int n_in, int n_ff, int ncols, bool use_nt, bool quant_f32, cudaStream_t s) {
    switch (type) {
        case 2:  launch_swiglu_superfuse_cols<SmallTraits<Q40Block, 4>, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, false, quant_f32, s); return true;
        case 6:  launch_swiglu_superfuse_cols<SmallTraits<Q50Block, 4>, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, false, quant_f32, s); return true;
        case 8:  launch_swiglu_superfuse_cols<SmallTraits<Q80Block, 8>, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, use_nt, quant_f32, s); return true;
        case 11: launch_swiglu_superfuse_cols<Q3KTraits, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, false, quant_f32, s); return true;
        case 12: launch_swiglu_superfuse_cols<Q4KTraits, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, use_nt, quant_f32, s); return true;
        case 13: launch_swiglu_superfuse_cols<Q5KTraits, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, use_nt, quant_f32, s); return true;
        case 14: launch_swiglu_superfuse_cols<Q6KTraits, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, use_nt, quant_f32, s); return true;
        case 20: launch_swiglu_superfuse_cols<SmallTraits<IQ4NLBlock, 4>, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, false, quant_f32, s); return true;
        case 23: launch_swiglu_superfuse_cols<IQ4XSTraits, EPILOGUE>(w_gate, w_up, x_f32, x_q8_1, swiglu_fp32_out, swiglu_q8_1_out, n_in, n_ff, ncols, false, quant_f32, s); return true;
        default: return false;
    }
}

bool superfuse_weights_packed(const SuperfusePlan& plan) {
    if (plan.type == 8) {
        const auto& reg = q8_packed_registry();
        for (int i = 0; i < plan.active_count; ++i) {
            if (reg.count(plan.proj[i].weights)) return true;
        }
    } else if (plan.type == 14) {
        const auto& reg = q6_packed_registry();
        for (int i = 0; i < plan.active_count; ++i) {
            if (reg.count(plan.proj[i].weights)) return true;
        }
    }
    return false;
}

} // namespace
#endif

bool native_mmvq_superfuse_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    return mmvq_superfuse_enabled();
#else
    return false;
#endif
}

unsigned native_mmvq_superfuse(const NativeMmvqSuperfuseDesc& desc, int n_in, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!mmvq_superfuse_enabled() || !g_multi_exact || !stream || dev_class() != 4 ||
        b6_rows_mode() > 0 || mmvq_force_rows1()) {
        return 0u;
    }
    const bool has_q8 = desc.x_q8_1 != nullptr;
    const bool has_f32 = desc.x_f32 != nullptr;
    if (!has_q8 && !has_f32) return 0u;
    if (has_q8 && (reinterpret_cast<std::uintptr_t>(desc.x_q8_1) & 3u) != 0u) return 0u;
    if (!has_q8 && (reinterpret_cast<std::uintptr_t>(desc.x_f32) & 3u) != 0u) return 0u;

    const bool is_swiglu = (desc.epilogue == MmvqSuperfuseEpilogue::kSwiGluFp32 ||
                            desc.epilogue == MmvqSuperfuseEpilogue::kSwiGluQ8_1);
    const SuperfusePlan plan = build_superfuse_plan(desc.proj, desc.count, n_in, ncols, is_swiglu);
    if (!plan.mask || superfuse_weights_packed(plan)) return 0u;

    const int type = plan.type;
    if (type == 8 && q8_wave_on()) return 0u;
    if (ncols >= dense_i8_tc_min_t() && dense_i8_tc_type_ok(type) && dense_i8_tc_decode_enabled()) return 0u;

    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x_q8 = static_cast<const Q81Block*>(desc.x_q8_1);
    const bool quant_f32 = !has_q8;

    int total_rows = 0;
    for (int i = 0; i < plan.active_count; ++i) total_rows += plan.proj[i].rows;
    const bool nt_capable = (type == 8 || type == 12 || type == 13 || type == 14);
    const bool use_nt = nt_capable && mmvq_nt_weights_enabled(native_mmvq_weight_bytes(type, n_in, total_rows));

    if (is_swiglu) {
        if (desc.count != 2 || plan.active_count != 2 || !plan.uniform_rows) return 0u;
        const int n_ff = plan.proj[0].rows;
        if (desc.epilogue == MmvqSuperfuseEpilogue::kSwiGluFp32) {
            if (!desc.swiglu_fp32_out || (reinterpret_cast<std::uintptr_t>(desc.swiglu_fp32_out) & 3u) != 0u) return 0u;
            if (!dispatch_swiglu_superfuse_type<MmvqSuperfuseEpilogue::kSwiGluFp32>(
                    type, plan.proj[0].weights, plan.proj[1].weights, desc.x_f32, x_q8,
                    desc.swiglu_fp32_out, nullptr, n_in, n_ff, ncols, use_nt, quant_f32, s)) {
                return 0u;
            }
        } else {
            if (!desc.swiglu_q8_1_out || (n_ff % Q8K) != 0 ||
                (reinterpret_cast<std::uintptr_t>(desc.swiglu_q8_1_out) & 3u) != 0u) {
                return 0u;
            }
            if (desc.swiglu_fp32_out && (reinterpret_cast<std::uintptr_t>(desc.swiglu_fp32_out) & 3u) != 0u) return 0u;
            if (!dispatch_swiglu_superfuse_type<MmvqSuperfuseEpilogue::kSwiGluQ8_1>(
                    type, plan.proj[0].weights, plan.proj[1].weights, desc.x_f32, x_q8,
                    desc.swiglu_fp32_out, static_cast<Q81Block*>(desc.swiglu_q8_1_out),
                    n_in, n_ff, ncols, use_nt, quant_f32, s)) {
                return 0u;
            }
        }
        launch_check();
        strata::dispatch::kernel(strata::dispatch::kDense,
                                 desc.epilogue == MmvqSuperfuseEpilogue::kSwiGluQ8_1 ? 36 : 35,
                                 type, n_in, total_rows, ncols);
        return plan.mask;
    }

    // Standard FP32 multi-projection super-dispatch: route K-quant / Q6_K through RDNA Wave32
    // super-fused kernel when RDNA fast decode is active and x_q8_1 is provided.
    if (!quant_f32 && rdna_q6k_enabled() && rdna_mmvq_superfuse_enabled() &&
        (type == 12 || type == 13 || type == 14 || type == 23)) {
        const unsigned rdna_mask = rdna_superfuse_mmvq(desc.proj, desc.count, desc.x_q8_1, n_in, ncols, stream);
        if (rdna_mask != 0u) {
            launch_check();
            strata::dispatch::kernel(strata::dispatch::kDense, 34, type, n_in, total_rows, ncols);
            return rdna_mask;
        }
    }

    switch (type) {
        case 2:  launch_superfuse_cols<SmallTraits<Q40Block, 4>>(plan, desc.x_f32, x_q8, n_in, ncols, false, quant_f32, s); break;
        case 6:  launch_superfuse_cols<SmallTraits<Q50Block, 4>>(plan, desc.x_f32, x_q8, n_in, ncols, false, quant_f32, s); break;
        case 8:  launch_superfuse_cols<SmallTraits<Q80Block, 8>>(plan, desc.x_f32, x_q8, n_in, ncols, use_nt, quant_f32, s); break;
        case 11: launch_superfuse_cols<Q3KTraits>(plan, desc.x_f32, x_q8, n_in, ncols, false, quant_f32, s); break;
        case 12: launch_superfuse_cols<Q4KTraits>(plan, desc.x_f32, x_q8, n_in, ncols, use_nt, quant_f32, s); break;
        case 13: launch_superfuse_cols<Q5KTraits>(plan, desc.x_f32, x_q8, n_in, ncols, use_nt, quant_f32, s); break;
        case 14: launch_superfuse_cols<Q6KTraits>(plan, desc.x_f32, x_q8, n_in, ncols, use_nt, quant_f32, s); break;
        case 20: launch_superfuse_cols<SmallTraits<IQ4NLBlock, 4>>(plan, desc.x_f32, x_q8, n_in, ncols, false, quant_f32, s); break;
        case 23: launch_superfuse_cols<IQ4XSTraits>(plan, desc.x_f32, x_q8, n_in, ncols, false, quant_f32, s); break;
        default: return 0u;
    }
    launch_check();
    strata::dispatch::kernel(strata::dispatch::kDense,
                             plan.active_count >= 4 ? 34 : (plan.active_count == 3 ? 33 : 32),
                             type, n_in, total_rows, ncols);
    return plan.mask;
#else
    (void) desc; (void) n_in; (void) ncols; (void) stream;
    return 0u;
#endif
}

bool native_mmvq_swiglu_q8_1(int gate_type, const void* w_gate, int up_type, const void* w_up,
                             const float* x_f32, const void* x_q8_1,
                             float* swiglu_fp32_out, void* swiglu_q8_1_out,
                             int n_in, int n_ff, int ncols, void* stream) {
    if (gate_type != up_type || !w_gate || !w_up || n_ff <= 0) return false;
    NativeMmvqSuperfuseDesc desc{};
    desc.proj[0] = {gate_type, n_ff, w_gate, nullptr};
    desc.proj[1] = {up_type, n_ff, w_up, nullptr};
    desc.count = 2;
    desc.x_f32 = x_f32;
    desc.x_q8_1 = x_q8_1;
    desc.swiglu_fp32_out = swiglu_fp32_out;
    desc.swiglu_q8_1_out = swiglu_q8_1_out;
    desc.epilogue = swiglu_q8_1_out ? MmvqSuperfuseEpilogue::kSwiGluQ8_1 : MmvqSuperfuseEpilogue::kSwiGluFp32;
    return native_mmvq_superfuse(desc, n_in, ncols, stream) == 3u;
}

unsigned native_mmvq_fused(const NativeMmvqProjection* p, int count, const void* x_q8_1,
                           int n_in, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!p || count < 2 || count > kMmvqSuperfuseMaxProjections || !x_q8_1 || !stream) return 0u;
    NativeMmvqSuperfuseDesc desc{};
    for (int i = 0; i < count; ++i) desc.proj[i] = p[i];
    desc.count = count;
    desc.x_q8_1 = x_q8_1;
    desc.epilogue = MmvqSuperfuseEpilogue::kStoreFp32;
    return native_mmvq_superfuse(desc, n_in, ncols, stream);
#else
    (void) p; (void) count; (void) x_q8_1; (void) n_in; (void) ncols; (void) stream;
    return 0u;
#endif
}
