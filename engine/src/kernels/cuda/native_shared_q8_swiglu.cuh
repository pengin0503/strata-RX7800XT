// Included by native_mmvq.cu with its native Q8_0/MMVQ and Q8_1 helpers.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
namespace {

template<bool NT>
__global__ void __launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
native_shared_q8_swiglu_kernel(const Q80Block* wg, const Q80Block* wu,
                               const Q81Block* __restrict__ x, float* __restrict__ product, int bpr) {
    // Match the standard large-K small_mmvq kernel: one row per CTA,
    // each lane handles two dp4a chunks from one block per iteration.
    const int lane = threadIdx.x, wave = threadIdx.y, tid = WARP * wave + lane;
    const int iqs = 2 * (lane % 4);
    const size_t row = blockIdx.x;
    wg += row * bpr;
    wu += row * bpr;
    float g = 0.0f, u = 0.0f;
    for (int b = tid / 4; b < bpr; b += WARPS * WARP / 4) {
        const uint64_t activation = load_u64_b2(x[b].qs, iqs);
        const float scale = __low2float(x[b].ds);
        g += small_q8_preloaded_dot<NT>(wg + b, activation, scale, iqs);
        u += small_q8_preloaded_dot<NT>(wu + b, activation, scale, iqs);
    }
    __shared__ __align__(16) float part[WARPS - 1][2][WARP];
    if (wave > 0) {
        part[wave - 1][0][lane] = g;
        part[wave - 1][1][lane] = u;
    }
    mmvq_lds_barrier();
    if (wave > 0) return;
#pragma unroll
    for (int w = 0; w < WARPS - 1; ++w) {
        g += part[w][0][lane];
        u += part[w][1][lane];
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0) {
        const float sg = isfinite(g) ? __fdividef(g, __fadd_rn(1.0f, __expf(-g))) : (isnan(g) ? g : (g > 0.0f ? g : 0.0f));
        product[row] = __fmul_rn(sg, u);
    }
}

// Strong measured control: STRATA_Q8_WAVE=1's BPR=64, T=1, R=1
// path. Four independent waves per CTA, four virtual warp partials in
// registers, same explicit FMA and final XOR tree, no LDS reduction.
__global__ void __launch_bounds__(128, 4)
native_shared_q8_wave_swiglu_kernel(const Q80Block* wg, const Q80Block* wu,
                                    const Q81Block* __restrict__ x, float* __restrict__ product) {
    constexpr int BPR = 64;
    const int lane = threadIdx.x & 31, iqs = 2 * (lane & 3);
    const size_t row = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    wg += row * BPR;
    wu += row * BPR;
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int vw = 0; vw < 4; ++vw) {
        float gv = 0.0f, uv = 0.0f;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int b = 8 * vw + (lane >> 2) + 32 * it;
            const uint64_t a = load_u64_b2(x[b].qs, iqs);
            const float scale = __low2float(x[b].ds);
            const uint64_t v = load_u64_b2(wg[b].qs, iqs);
            const uint64_t w = load_u64_b2(wu[b].qs, iqs);
            gv = fmaf(__half2float(wg[b].d) * scale, float(small_q8_i8dot(v, a)), gv);
            uv = fmaf(__half2float(wu[b].d) * scale, float(small_q8_i8dot(w, a)), uv);
        }
        g = vw == 0 ? gv : g + gv;
        u = vw == 0 ? uv : u + uv;
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0) {
        const float sg = isfinite(g) ? __fdividef(g, __fadd_rn(1.0f, __expf(-g))) : (isnan(g) ? g : (g > 0.0f ? g : 0.0f));
        product[row] = __fmul_rn(sg, u);
    }
}

} // namespace
#endif

bool native_q8_0_shared_swiglu(const void* gate, const void* up, const void* x_q8_1, float* product,
                               void* output_q8_1, int n_in, int n_out, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!mmvq_env_flag("STRATA_SHARED_Q8_SWIGLU", false) || !stream ||
        !gate || !up || !x_q8_1 || !product || !output_q8_1 ||
        ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
          reinterpret_cast<uintptr_t>(x_q8_1) | reinterpret_cast<uintptr_t>(output_q8_1)) & 3u) ||
        (reinterpret_cast<uintptr_t>(product) & 15u) ||
        n_in % Q8K || n_in / Q8K < WARPS * WARP / 4 ||
        n_out <= 0 || n_out % Q8K || dev_class() != 4) return false;
    const bool wave = q8_wave_on();
    // Do not silently substitute the generic reduction for another wave
    // shape: in wave mode only the covered BPR=64 stock path is fused.
    if (wave && (n_in != 2048 || n_out > 65536)) return false;
    // Preserve the pre-existing override priority, notably packed/in-place
    // weights (their key is not necessarily backed by GGUF-layout bytes).
    if (n_out >= 1024 && dense_i8_tc_min_t() <= 1 &&
        dense_i8_tc_type_ok(8) && dense_i8_tc_decode_enabled()) return false;
    const auto& registry = q8_packed_registry();
    if (registry.count(gate) || registry.count(up)) return false;
    const auto* wg = static_cast<const Q80Block*>(gate);
    const auto* wu = static_cast<const Q80Block*>(up);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto cs = static_cast<cudaStream_t>(stream);
    const int bpr = n_in / Q8K;
    const dim3 threads(WARP, WARPS);
    if (wave)
        native_shared_q8_wave_swiglu_kernel<<<unsigned(n_out / 4), 128, 0, cs>>>(wg, wu, x, product);
    else if (mmvq_nt_weights_enabled(size_t(n_out) * bpr * sizeof(Q80Block)))
        native_shared_q8_swiglu_kernel<true><<<unsigned(n_out), threads, 0, cs>>>(wg, wu, x, product, bpr);
    else
        native_shared_q8_swiglu_kernel<false><<<unsigned(n_out), threads, 0, cs>>>(wg, wu, x, product, bpr);
    launch_check();
    // This reuses the baseline sum/max trees, including the vec4 variant.
    // At this point the source Q8_1 image may be overwritten by the output.
    native_quantize_q8_1(product, output_q8_1, n_out, 1, stream);
    strata::dispatch::kernel(strata::dispatch::kDense, wave ? 35 : 34, 8, n_in, n_out, 1);
    return true;
#else
    (void) gate; (void) up; (void) x_q8_1; (void) product; (void) output_q8_1;
    (void) n_in; (void) n_out; (void) stream;
    return false;
#endif
}
