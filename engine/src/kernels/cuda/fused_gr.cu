// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "mmvq_env.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/hc_up_exact_q8.hpp"
#include "strata/kernels/hc_exact_q8.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::kernels {
bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb, int si, const uint8_t* exact_up, bool* fold_once, HcInputStage* input,
                        const uint8_t* exact_down = nullptr);
void rdna_gr_init();
}  // namespace strata::kernels

namespace strata::kernels {
#include "fused_gr_base.cuh"
#include "fused_gr_split_amd.cuh"
#include "fused_gr_q8_part1.cuh"
#include "fused_gr_q8_part2.cuh"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "../hip/gfx1101_fused_gr_wmma.cuh"
#endif

static void check_fgr_launch(const char* tag) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", tag, cudaGetErrorString(e));
        std::exit(1);
    }
}

#if STRATA_GR_FAST_BUILD
std::atomic<int> g_gr_fast{-1};   // fused_gr_set_fast (the bench); -1 = STRATA_GR_FAST, else the card's default
static bool gr_fast() {
    const int env = fgr_env_bool_tri("STRATA_GR_FAST");
    const int forced = g_gr_fast.load(std::memory_order_relaxed);
    if (forced >= 0) return forced != 0;
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return true;
#else
    return fgr_env_bool_tri("STRATA_SM70_TABLE") == 1 && cur_dev_volta();   // PR 1401: opt-in on Volta
#endif
}
#else
std::atomic<int> g_gr_fast{-1};
#endif
void fused_gr_set_fast(int on) { g_gr_fast.store(on, std::memory_order_relaxed); }

// STRATA_GR_V3: stream-split hyper-connection read (gr_down_v3_kernel / gr_up_v3_kernel).
// Default ON on discrete sm_120 (>13 GiB) unless STRATA_SM120_PERF=0; never on HIP.
static bool gr_v3_default_on(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        v = ok && strata::gr_v3_default(false, p.major, p.minor, p.integrated != 0, (double) p.totalGlobalMem, strata::qwen_defaults_026()) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#endif
}

// BW-DENSE STRATA_GR_V3_PF: v3 load-ordering mask (default 5 on sm_120, 0 elsewhere).
static int v3_pf_mask() {
    const int env = fgr_env_int("STRATA_GR_V3_PF", -1);
    if (env >= 0) return env;
#if defined(__HIPCC__)
    return 0;
#else
    static std::atomic<int> per_dev[64]{};   // 0 unknown, else mask + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        v = 1 + (ok ? strata::gr_v3_pf_default(ma, mi) : 0);
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    return v - 1;
#endif
}
static std::atomic<int> g_v3_pf_force{-1};   // fused_gr_v3_pf (tests, benchmarks): the mask for every read; -1 = STRATA_GR_V3_PF

// Dynamic shared memory opt-in and carveout belong to each device, not the process.
template <class F>
static void set_attr_once_per_device(std::atomic<bool> (&done)[64], F&& set) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); (void) set(); return; }
    if (done[dev].load(std::memory_order_acquire)) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev].load(std::memory_order_relaxed)) {
        if (set()) done[dev].store(true, std::memory_order_release);
    }
}

template <class Fn>
static bool dispatch_tok_1_8(int n_tok, Fn&& fn) {
    switch (n_tok) {
    case 1: fn(std::integral_constant<int, 1>{}); return true;
    case 2: fn(std::integral_constant<int, 2>{}); return true;
    case 3: fn(std::integral_constant<int, 3>{}); return true;
    case 4: fn(std::integral_constant<int, 4>{}); return true;
    case 5: fn(std::integral_constant<int, 5>{}); return true;
    case 6: fn(std::integral_constant<int, 6>{}); return true;
    case 7: if (kFusedGrMaxT >= 7) { fn(std::integral_constant<int, 7>{}); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { fn(std::integral_constant<int, 8>{}); return true; } return false;
    default: return false;
    }
}

template <int K, int R2V, int PF, bool RB>
static void gr_down_v3_optin_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static std::atomic<bool> done[64] = {};
    set_attr_once_per_device(done, [] {
        const cudaError_t e1 = cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, PF, RB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        (void) cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, PF, RB>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e1 != cudaSuccess) (void) cudaGetLastError();
        return e1 == cudaSuccess;
    });
    gr_down_v3_kernel<1, K, true, R2V, PF, RB><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}

template <int PF>
static bool gr_down_pf_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    return dispatch_tok_1_8(n_tok, [&](auto k_tag) {
        gr_down_v3_optin_launch<decltype(k_tag)::value, 1, PF, false>(m, part, ssg, st);
    });
}

template <int R2V>
static bool gr_down_rb_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    return dispatch_tok_1_8(n_tok, [&](auto k_tag) {
        gr_down_v3_optin_launch<decltype(k_tag)::value, R2V, 0, true>(m, part, ssg, st);
    });
}

template <int R2V>
static bool gr_down_r2_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    auto launch = [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        gr_down_v3_kernel<1, K, true, R2V><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, (size_t) K * N * sizeof(float), st>>>(m, part, ssg);
    };
    switch (n_tok) {
    case 1: launch(std::integral_constant<int, 1>{}); return true;
    case 2: launch(std::integral_constant<int, 2>{}); return true;
    case 3: launch(std::integral_constant<int, 3>{}); return true;
    case 4: launch(std::integral_constant<int, 4>{}); return true;
    default: return false;
    }
}

static bool gr_down_pf_dispatch(int pf, int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_down_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_down_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_down_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}

template <int PF>
static bool gr_up_pf_dispatch_k(int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    return dispatch_tok_1_8(n_tok, [&](auto k_tag) {
        gr_up_v3_kernel<1, decltype(k_tag)::value, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    });
}

static bool gr_up_pf_dispatch(int pf, int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_up_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_up_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_up_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}

static int gr_variant_for(GrReadDevice device) {
    int dev = 0;
    (void) device.get(dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

// One read of at most kFusedGrMaxT tokens: the kernels below are built for that many (the instantiations, the shared
// memory, the by-value launch argument), whatever the window is.
static bool fused_gr_read_multi_slice(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0, int window_rows, bool* fold_once = nullptr,
                                      HcInputStage* input = nullptr
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
                                      , const hip::wmma_gr::FusedGrWmmaWorkspace* wmma_ws = nullptr
#endif
                                      ) {
    if (a == nullptr || n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    const uint8_t* exact_up = nullptr;
    const uint8_t* exact_down = nullptr;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (x.down_exact_q8) {
            const uint8_t* pd = m.a[t].q8_down;
            m.a[t].q8_down = nullptr;
            m.a[t].down_exact_q8 = false;
            if (window_rows <= 6 && pd && !(reinterpret_cast<uintptr_t>(pd) & 15u) &&
                !x.up_fp16 && !x.q8_inject && !x.s_down && !x.s_up) {
                exact_down = pd;
            }
            if (x.up_exact_q8) {
                const uint8_t* pu = m.a[t].q8_up;
                m.a[t].q8_up = nullptr;
                m.a[t].up_exact_q8 = false;
                if (window_rows <= 6 && pu && !(reinterpret_cast<uintptr_t>(pu) & 15u) &&
                    !x.up_fp16 && !x.q8_inject && !x.s_down && !x.s_up) {
                    exact_up = pu;
                }
            }
        } else if (x.up_exact_q8) {
            exact_up = hc_up_exact_q8::peel(m.a[t], window_rows);
        }
        const bool projections = x.down_exact_q8
            ? (x.w_down && (x.w_up || exact_up))
            : (x.up_exact_q8 ? x.w_down && !x.q8_down && (x.w_up || exact_up)
                             : (x.w_down && x.w_up) || (x.q8_down && x.q8_up));
        if (!x.R || !x.w_norm || !projections || !x.lo || !x.rs || !x.mixed || (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out || (x.inject_out != nullptr && x.inj_prev == x.inject_out))) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject != a[0].q8_inject ||
            x.up_fp16 != a[0].up_fp16 || x.up_exact_q8 != a[0].up_exact_q8 ||
            x.down_exact_q8 != a[0].down_exact_q8) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    if (a[0].up_fp16 && (!rdna_gr_up_fp16_supported() ||
        a[0].s_down || a[0].s_up || a[0].q8_down || m.a[0].q8_up ||
        (reinterpret_cast<uintptr_t>(a[0].w_down) & 15u) || (reinterpret_cast<uintptr_t>(a[0].w_up) & 15u))) {
        std::fprintf(stderr, "fused_gr_read_multi: unhandled exact HC FP16 layout/policy\n");
        std::exit(1);
    }
    // S26 STRATA_QFUSE: every token needs its q8_1 destination; gr_up_q32_kernel / gr_up_q8_q32_kernel own whole 32-col
    // groups and need no atomic counter buffer (q8_cnt is only used when STRATA_QFUSE_HC_LOCAL=0 or STRATA_HC_REQ8)
#if !STRATA_GR_FAST_BUILD
    const bool q32_no_cnt = qfuse_hc_local() && a[0].s_down == nullptr;
#else
    const bool q32_no_cnt = false;
#endif
    bool q8 = a[0].q8_cnt != nullptr || q32_no_cnt;
    for (int t = 0; t < n_tok; ++t) q8 = q8 && a[t].q8_mixed != nullptr;
    if (!q8)
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    m.xn = xn_scratch;
    m.T = n_tok;
    m.vec4_sum = q8 && mmvq_env_flag("STRATA_Q81_VEC4", true);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    // Opt-in RDNA3 (gfx1101) Wave32 WMMA BF16 HC write/norm/down/up path (default 0).
    // Strictly caller-owned workspace (SCR = 0 B, zero static float* s_scratch, zero hipMalloc in graph capture).
    if (wmma_ws != nullptr && fgr_env_bool_tri("STRATA_GR_WMMA") == 1 && n_tok >= 16 &&
        m.a[0].q8_down == nullptr && m.a[0].q8_up == nullptr &&
        m.a[0].s_down == nullptr && m.a[0].s_up == nullptr &&
        m.a[0].w_down != nullptr && m.a[0].w_up != nullptr &&
        !m.a[0].up_fp16 && !m.a[0].up_exact_q8 && !m.a[0].down_exact_q8 &&
        (m.a[0].w_inject == nullptr || (m.a[0].q8_inject == nullptr && m.a[0].inject_out != nullptr)) &&
        wmma_ws->is_valid(static_cast<int64_t>(n_tok), N, LR)) {
        const bool do_apply = m.a[0].apply;
        bool contig_ok = true;
        for (int t = 0; t < n_tok && contig_ok; ++t) {
            const FusedGrArgs& x = m.a[t];
            if (x.apply != do_apply) { contig_ok = false; break; }
            if (x.R != m.a[0].R + static_cast<size_t>(t) * D) { contig_ok = false; break; }
            if (x.mixed != m.a[0].mixed + static_cast<size_t>(t) * N) { contig_ok = false; break; }
            if (x.rs != m.a[0].rs + static_cast<size_t>(t) * HC) { contig_ok = false; break; }
            if (m.a[0].w_inject != nullptr &&
                x.inject_out != m.a[0].inject_out + static_cast<size_t>(t) * HC) { contig_ok = false; break; }
            if (do_apply) {
                if (x.R_out != x.R ||
                    x.bo_prev != m.a[0].bo_prev + static_cast<size_t>(t) * N ||
                    x.inj_prev != m.a[0].inj_prev + static_cast<size_t>(t) * HC) {
                    contig_ok = false;
                    break;
                }
            }
        }
        if (contig_ok) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
            const int mode = do_apply ? 1 : 0;
            const bool wmma_ok = hip::wmma_gr::launch_fused_gr_wmma_pipeline<N, LR>(
                *wmma_ws,
                const_cast<float*>(m.a[0].R),
                do_apply ? m.a[0].bo_prev : nullptr,
                do_apply ? m.a[0].inj_prev : nullptr,
                do_apply ? static_cast<int64_t>(HC) : 0,
                m.a[0].w_norm,
                m.a[0].w_inject,
                m.a[0].w_down,
                m.a[0].w_up,
                m.a[0].rs,
                (m.a[0].w_inject != nullptr) ? m.a[0].inject_out : nullptr,
                m.a[0].mixed,
                /*mixed16=*/nullptr,
                /*mixed_h=*/nullptr,
                /*mixed16_lo=*/nullptr,
                m.a[0].eps,
                static_cast<int64_t>(n_tok),
                mode,
                st);
            if (wmma_ok) {
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
                check_fgr_launch("fused_gr_read_multi wmma");
                return false;  // WMMA path emits FP32 mixed, not q8_1
            }
        }
    }
#endif
    if (m.a[0].q8_down != nullptr && m.a[0].q8_up != nullptr) {   // inject: Q8_0 copy, or the BF16 rows
        launch_q8(m, xn_scratch, st, stamp_buf, stamp_i0);   // S23 experiment: STRATA_HC_Q8=1
        check_fgr_launch("fused_gr_read_multi q8");
        return q8;
    }
    if (rdna_gr_enabled()) {
        rdna_gr_read_multi(m.a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, exact_up, fold_once, input, exact_down);
        check_fgr_launch("fused_gr_read_multi rdna");
        return q8;
    }
    if (!m.a[0].w_up) {
        std::fprintf(stderr, "fused_gr_read_multi: compact HC Up requires the RDNA reader\n");
        std::exit(1);
    }
    // the two-kernel read above (another summation order): STRATA_GR_V3=0 / 1, unset = gr_v3_default_on (a 12.0 card with > 13 GiB)
    const int v3_env = fgr_env_bool_tri("STRATA_GR_V3");
    static std::atomic<int> split3[64]{};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
#if defined(__HIPCC__)
    const auto device = GrReadDevice::query(dev3);
#else
    if (cudaGetDevice(&dev3) != cudaSuccess) { (void) cudaGetLastError(); dev3 = -1; }
    const GrReadDevice device{};
#endif
    const bool v3 = v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3);
    if (v3) {
        if (dev3 >= 0 && dev3 < 64 && split3[dev3].load(std::memory_order_acquire) == 0) {
            int optin = 0;
            if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev3) != cudaSuccess) {
                (void) cudaGetLastError();
                optin = 0;
            }
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need6 = (int) (6 * N * sizeof(float)),
                      need5 = (int) (5 * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, need1) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5) == cudaSuccess) {
                bool ok8 = true;
                if (kFusedGrMaxT >= 8) {   // the exact 7- and 8-token instantiations (STRATA_GR_R2: rows per warp 1 / 2 / 4)
                    const int need7 = (int) (7 * N * sizeof(float)), need8 = (int) (8 * N * sizeof(float));
                    ok8 =
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5) == cudaSuccess &&
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6) == cudaSuccess &&
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7) == cudaSuccess &&
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7) == cudaSuccess &&
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7) == cudaSuccess &&
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8) == cudaSuccess &&
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8) == cudaSuccess &&
                        cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8) == cudaSuccess;
                }
                if (ok8) {
                    const void* carve_fns[] = {
                        (const void*) gr_down_v3_kernel<1, 1, true>, (const void*) gr_down_v3_kernel<1, 2, true>,
                        (const void*) gr_down_v3_kernel<1, 3, true>, (const void*) gr_down_v3_kernel<1, 4, true>,
                        (const void*) gr_down_v3_kernel<1, 5, true>, (const void*) gr_down_v3_kernel<1, 6, true>,
                        (const void*) gr_down_v3_kernel<1, 4, false>, (const void*) gr_down_v3_kernel<1, kFusedGrMaxT, false>,
                    };
                    for (const void* fn : carve_fns) {
                        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    }
                    split = 1;
                }
            } else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "strata: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            cudaGetLastError();   // drop any error the attempts left behind
            split3[dev3].store(split, std::memory_order_release);
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 && a[0].s_down == nullptr && a[0].s_up == nullptr ? split3[dev3].load(std::memory_order_acquire) : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        strata::dispatch::kernel(strata::dispatch::kHc, 20 + split, 0, N, LR, n_tok);   // BW-MEASURE: the stream-split (v3) bf16 read; it declines Q8 weights (s_down set)
        const size_t sm = (size_t) n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const int forced_pf = g_v3_pf_force.load(std::memory_order_relaxed);
        const int pfm = forced_pf >= 0 ? forced_pf : v3_pf_mask();
        const int r2 = (n_tok >= 5) ? gr_r2() : 0;
        if ((pfm & 128) != 0 && n_tok >= 5 && gr_down_rb_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 256) != 0 && gr_down_rb_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 1 && gr_down_r2_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 2 && gr_down_r2_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 3) != 0 && gr_down_pf_dispatch(pfm & 3, n_tok, m, part, ssg, st)) {}
        else {
            auto down_r2_78 = [&](auto k_tag) {
                constexpr int K = decltype(k_tag)::value;
                if (r2 == 2) gr_down_v3_kernel<1, K, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                else if (r2 == 4) gr_down_v3_kernel<1, K, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                else if (r2 == 1) gr_down_v3_kernel<1, K, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                else gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
            };
            switch (n_tok) {
            case 1: gr_down_v3_kernel<1, 1, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg); break;
            case 2: gr_down_v3_kernel<1, 2, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg); break;
            case 3: gr_down_v3_kernel<1, 3, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg); break;
            case 4: gr_down_v3_kernel<1, 4, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg); break;
            case 5:
                if (r2 == 2) gr_down_v3_kernel<1, 5, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                else gr_down_v3_kernel<1, 5, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                break;
            case 6:
                if (r2 == 2) gr_down_v3_kernel<1, 6, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                else gr_down_v3_kernel<1, 6, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                break;
            case 7:
                if (kFusedGrMaxT >= 7) down_r2_78(std::integral_constant<int, 7>{});
                else gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                break;
            case 8:
                if (kFusedGrMaxT >= 8) down_r2_78(std::integral_constant<int, 8>{});
                else gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                break;
            default:
                gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
                break;
            }
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (((pfm >> 2) & 3) != 0 && gr_up_pf_dispatch((pfm >> 2) & 3, n_tok, m, part, ssg, st)) {}
        else {
            const bool exact_ok = (n_tok >= 1 && n_tok <= 6) || (n_tok <= kFusedGrMaxT && r2 > 0);
            if (!exact_ok || !dispatch_tok_1_8(n_tok, [&](auto k_tag) {
                    gr_up_v3_kernel<1, decltype(k_tag)::value, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
                })) {
                gr_up_v3_kernel<1, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
            }
        }
        check_fgr_launch("fused_gr_read_multi v3");
        return false;   // the v3 read: no q8_1 (the caller quantizes)
    }
#if defined(STRATA_HIP_GFX906)
    // gfx906, opt-in STRATA_GR_SPLIT=1: the latency-hidden norm/up (STRATA_GR_FAST) with the K-split down (~3% faster
    // per verify window).  Its fixed-order finish sums the K slices in another order than the single-token
    // fused_gr_read, so the multi-token read is then no longer bitwise equal to T single-token calls (gr_parity's
    // contract); off by default for that reason.
    const bool split_on = fgr_env_bool_tri("STRATA_GR_SPLIT") == 1;
    if (split_on && a[0].s_down == nullptr) {   // its K-split down reads bf16 rows (not STRATA_HC_REQ8)
        const bool fast = gr_fast();
        if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
        else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        gr_down_split_kernel<<<dim3(DOWN_BLOCKS + 1, GS_S), GS_WAVES * 64, (size_t) n_tok * GS_SL * sizeof(float), st>>>(
            m);
        gr_down_finish_kernel<<<(unsigned) ((n_tok * GS_ROWS + 255) / 256), 256, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (fast) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        else gr_up_multi_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        check_fgr_launch("fused_gr_read_multi");
        return false;   // the gfx906 STRATA_GR_SPLIT read: no q8_1 (the caller quantizes), like the v3 path above
    }
#endif
    // the default read (STRATA_GR_V3 unset): v1, or the bitwise-equal v2 / v3 this card's check accepted
    launch_multi(m, gr_variant_for(device), st, stamp_buf, stamp_i0, true, device);
    check_fgr_launch("fused_gr_read_multi");
    return q8;
}

// The multi read for a window of up to kFusedGrWideT tokens.  Up to kFusedGrMaxT tokens it is the read above untouched
// (the same kernels, the same bits).  A wider window (9..16 rows: the batch groups of a four-card split) is read in
// slices of at most kFusedGrMaxT tokens, in order on the stream.
void fused_gr_v3_pf(int mask) { g_v3_pf_force.store(mask, std::memory_order_relaxed); }
// The bench only: registers, spills, shared memory and resident blocks a multiprocessor of the v3 kernels (T = 4) on the current card, one line each.
void fused_gr_v3_print_resources() {
#if defined(__HIPCC__)
    std::printf("gr_v3 resources: not printed on HIP\n");
    return;
#else
    auto one = [](const char* name, const void* f, size_t dyn) {
        cudaFuncAttributes a;
        int blocks = 0;
        if (cudaFuncGetAttributes(&a, f) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, THREADS, dyn) == cudaSuccess)
            std::printf("gr_v3 %-22s regs %3d  local %4zu B  static smem %5zu B  dyn smem %6zu B  blocks/SM %d\n", name, a.numRegs, a.localSizeBytes,
                        a.sharedSizeBytes, dyn, blocks);
        else {
            cudaGetLastError();
            std::printf("gr_v3 %-22s (no attributes)\n", name);
        }
    };
    const size_t sm4 = (size_t) 4 * N * sizeof(float);
    one("down T4 plain", (const void*) gr_down_v3_kernel<1, 4, true, 1, 0>, sm4);
    one("down T4 pf1 (batched)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 1>, sm4);
    one("down T4 pf2 (weights)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 2>, sm4);
    one("down T4 pf3", (const void*) gr_down_v3_kernel<1, 4, true, 1, 3>, sm4);
    one("up T4 plain", (const void*) gr_up_v3_kernel<1, 4, true, 0>, 0);
    one("up T4 pf1 (batched)", (const void*) gr_up_v3_kernel<1, 4, true, 1>, 0);
    one("up T4 pf2 (weights)", (const void*) gr_up_v3_kernel<1, 4, true, 2>, 0);
    one("up T4 pf3", (const void*) gr_up_v3_kernel<1, 4, true, 3>, 0);
#endif
}
bool fused_gr_read_multi_staged(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                unsigned long long* stamp_buf, int stamp_i0, bool* fold_once, HcInputStage& input) {
    input.issued = false;
    input.applied = 0;
    if (!fold_once || n_tok < 1 || n_tok > 3 || !a || a->up_exact_q8)
        return fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, fold_once);
    *fold_once = false;
    return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, n_tok, fold_once, &input);
}

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0, bool* fold_once) {
    if (fold_once) *fold_once = false;
    if (n_tok <= kFusedGrMaxT)
        return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, n_tok,
                                         n_tok <= 3 ? fold_once : nullptr);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
    // Reject even a malformed later slice before any earlier slice launches.
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].up_exact_q8 && !a[t].w_up) {
            std::fprintf(stderr, "fused_gr_read_multi: compact HC Up requires one token\n");
            std::exit(1);
        }
    }
    bool q8 = false;
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, c0 == 0 ? stamp_buf : nullptr, stamp_i0, n_tok);
    }
    return q8;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
// Caller-owned WMMA entry point (no edit to engine/include/strata/kernels/fused_gr.hpp).
// Dispatches HcWriteWm -> FusedGrDownSiluWm -> FusedGrUpMixWm directly for any T >= 1
// (no kFusedGrMaxT=8 ceiling) when STRATA_GR_WMMA=1 and workspace/alignment/contiguity pass;
// cleanly falls back to fused_gr_read_multi otherwise. SCR = 0 B, zero hipMalloc.
bool fused_gr_read_multi_wmma(
    const FusedGrArgs* a, int n_tok, float* xn_scratch,
    const hip::wmma_gr::FusedGrWmmaWorkspace* wmma_ws, void* stream,
    unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0, bool* fold_once = nullptr) {
    if (fold_once) *fold_once = false;
    if (a != nullptr && n_tok >= 16 && wmma_ws != nullptr &&
        fgr_env_bool_tri("STRATA_GR_WMMA") == 1 &&
        a[0].q8_down == nullptr && a[0].q8_up == nullptr &&
        a[0].s_down == nullptr && a[0].s_up == nullptr &&
        a[0].w_down != nullptr && a[0].w_up != nullptr &&
        !a[0].up_fp16 && !a[0].up_exact_q8 && !a[0].down_exact_q8 &&
        a[0].R != nullptr && a[0].w_norm != nullptr &&
        a[0].rs != nullptr && a[0].mixed != nullptr &&
        (a[0].w_inject == nullptr || (a[0].q8_inject == nullptr && a[0].inject_out != nullptr)) &&
        wmma_ws->is_valid(static_cast<int64_t>(n_tok), N, LR)) {
        const bool do_apply = a[0].apply;
        bool contig_ok = true;
        for (int t = 0; t < n_tok && contig_ok; ++t) {
            const FusedGrArgs& x = a[t];
            if (x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
                x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm ||
                x.q8_down != nullptr || x.q8_up != nullptr ||
                x.q8_inject != a[0].q8_inject || x.s_down != nullptr || x.s_up != nullptr ||
                x.up_fp16 || x.up_exact_q8 || x.down_exact_q8 ||
                x.apply != do_apply ||
                x.R != a[0].R + static_cast<size_t>(t) * D ||
                x.mixed != a[0].mixed + static_cast<size_t>(t) * N ||
                x.rs != a[0].rs + static_cast<size_t>(t) * HC ||
                (a[0].w_inject != nullptr &&
                 x.inject_out != a[0].inject_out + static_cast<size_t>(t) * HC) ||
                (do_apply && (x.R_out != x.R ||
                              x.bo_prev != a[0].bo_prev + static_cast<size_t>(t) * N ||
                              x.inj_prev != a[0].inj_prev + static_cast<size_t>(t) * HC))) {
                contig_ok = false;
                break;
            }
        }
        if (contig_ok) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
            const int mode = do_apply ? 1 : 0;
            const bool wmma_ok = hip::wmma_gr::launch_fused_gr_wmma_pipeline<N, LR>(
                *wmma_ws,
                const_cast<float*>(a[0].R),
                do_apply ? a[0].bo_prev : nullptr,
                do_apply ? a[0].inj_prev : nullptr,
                do_apply ? static_cast<int64_t>(HC) : 0,
                a[0].w_norm,
                a[0].w_inject,
                a[0].w_down,
                a[0].w_up,
                a[0].rs,
                (a[0].w_inject != nullptr) ? a[0].inject_out : nullptr,
                a[0].mixed,
                /*mixed16=*/nullptr,
                /*mixed_h=*/nullptr,
                /*mixed16_lo=*/nullptr,
                a[0].eps,
                static_cast<int64_t>(n_tok),
                mode,
                reinterpret_cast<cudaStream_t>(stream));
            if (wmma_ok) {
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
                check_fgr_launch("fused_gr_read_multi_wmma");
                return false;  // WMMA path emits FP32 mixed, not q8_1
            }
        }
    }
    return fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, fold_once);
}
#endif

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))
__global__ void __launch_bounds__(256, 4) gr_quantize_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) w[b * 32 + lane] << 16);
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* o = out + b * 34;
    if (lane == 0) {
        const unsigned short h = __half_as_ushort(__float2half_rn(d));
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
    }
    long qv = lrintf(roundf(v * id));
    if (qv > 127) qv = 127;
    else if (qv < -127) qv = -127;
    o[2 + lane] = (uint8_t) (int8_t) qv;
}

__global__ void __launch_bounds__(256, 4) gr_dequant_q8_0_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = q8 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[b * 32 + lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
    if (n_blocks <= 0 || !q8 || !bf16) return;
    gr_dequant_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
    check_fgr_launch("fused_gr_dequant_q8_0");
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    if (n_blocks <= 0 || !bf16 || !out) return;
    gr_quantize_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(bf16, out, n_blocks);
    check_fgr_launch("fused_gr_quantize_q8_0");
}

__global__ void hc_exact_fp16_to_bf16_kernel(const uint16_t* __restrict__ src,
                                               uint16_t* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        // Bit conversion preserves FP16 subnormals and signed zero even
        // under a backend GEMM's flush-to-zero mode. They were verified to
        // be exactly representable in BF16 by the load-time encoder.
        dst[i] = uint16_t(__float_as_uint(f32_from_f16(src[i])) >> 16);
    }
}

void hc_exact_fp16_to_bf16(const uint16_t* src, uint16_t* dst, size_t n, void* stream) {
    if (!n || !src || !dst) return;
    hc_exact_fp16_to_bf16_kernel<<<unsigned((n - 1) / 256 + 1), 256, 0, (cudaStream_t) stream>>>(src, dst, n);
    check_fgr_launch("hc_exact_fp16_to_bf16");
}

#if defined(__HIPCC__)
// One 64-bit code read and one 128-bit store per lane. Four neighbouring
// lanes share a half scale. The decoded BF16 image is never read by T1.
__global__ void hc_exact_q8_to_bf16_kernel(const uint2* __restrict__ codes,
                                           const uint16_t* __restrict__ scales,
                                           uint4* __restrict__ out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint2 q = codes[i];
    const float d = __half2float(__ushort_as_half(scales[i / 4]));
    using hc_up_exact_q8::bf16_pair;
    out[i] = make_uint4(bf16_pair(d, q.x, 0), bf16_pair(d, q.x, 2),
                        bf16_pair(d, q.y, 0), bf16_pair(d, q.y, 2));
}
#endif

void hc_exact_q8_to_bf16(const uint8_t* planar, uint16_t* out, size_t count, void* stream) {
#if defined(__HIPCC__)
    namespace h = hc_exact_q8;
    static_assert(h::kElements % (8 * 256) == 0 && h::kBlockCodes == 32);
    const auto src = reinterpret_cast<uintptr_t>(planar), dst = reinterpret_cast<uintptr_t>(out);
    const bool overlap = src <= dst ? dst - src < h::kMatrixBytes : src - dst < 2 * h::kElements;
    if (!planar || !out || count != h::kElements || ((src | dst) & 15u) || overlap) {
        std::fprintf(stderr, "hc_exact_q8_to_bf16: invalid Swift matrix or view\n");
        std::exit(1);
    }
    hc_exact_q8_to_bf16_kernel<<<h::kElements / (8 * 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint2*>(planar), reinterpret_cast<const uint16_t*>(planar + h::kElements),
        reinterpret_cast<uint4*>(out));
    check_fgr_launch("hc_exact_q8_to_bf16");
    strata::dispatch::kernel(strata::dispatch::kHc, 47, 1, h::kInput, h::kOutput, 1);
#else
    (void) planar; (void) out; (void) count; (void) stream;
    std::fprintf(stderr, "hc_exact_q8_to_bf16: requires HIP\n");
    std::exit(1);
#endif
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (a.up_fp16 || !a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t down_smem = kDownDynXn ? (size_t) D * 4 : 0;
    if (kDownDynXn) {
        static std::atomic<bool> done[64] = {};   // the attribute belongs to each device, not the process (a layer split runs this on several cards)
        set_attr_once_per_device(done, [] {
            const cudaError_t e1 = cudaFuncSetAttribute(gr_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
            const cudaError_t e2 = cudaFuncSetAttribute(gr_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
            if (e1 != cudaSuccess || e2 != cudaSuccess) (void) cudaGetLastError();
            return e1 == cudaSuccess && e2 == cudaSuccess;
        });
    }
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
        gr_down_kernel<true><<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<true><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    } else {
        gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<<<UP_BLOCKS, THREADS, 0, st>>>(a);
    }
    check_fgr_launch("fused_gr_read");
}

namespace {

/// The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs,
/// 1..8 tokens, with and without the pending write; every output of split and staged compared with the plain read's
/// bit for bit (and the plain read's with the single-token read's).
bool fused_gr_selftest(bool ok_variant[4], std::string why[4], int* v70 = nullptr, std::string* v70_why = nullptr) {
    constexpr int TM = kFusedGrMaxT;
    constexpr int NV = 7;   // sets: 0 = plain, 1 = split, 2 = staged, 3 = single-token, 4..6 = STRATA_GR_V70 under 0..2
#if !defined(__HIPCC__)
    const bool chk70 = v70 != nullptr && gr_v70_wanted();
#else
    const bool chk70 = false;
#endif
    const int nv = chk70 ? NV : 4;                    // the V70 sets only when that read is checked
    if (v70 != nullptr) *v70 = 0;
    std::mt19937 rng(20260930u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    for (int v = 0; v < 4; ++v) { ok_variant[v] = v == 1; why[v].clear(); }

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + nv * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        cudaGetLastError();
        why[0] = "no room for the check (" + std::to_string(bytes >> 20) + " MiB)";
        if (chk70) {
            *v70 = 1;
            if (v70_why != nullptr) *v70_why = "the check could not run (" + why[0] + ")";
        }
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[NV] = {};
    for (int v = 0; v < nv; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    bool ok = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpyAsync(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (!ok) why[0] = "setting up the check failed";
    std::vector<float> h1, h2;
    auto same = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, std::string& w) {
        h1.resize(n);
        h2.resize(n);
        if (cudaMemcpyAsync(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            why[0] = "reading back the check failed";
            ok = false;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%08x, not %08x)", what, T,
                              apply ? " with the pending write" : "", i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };
    auto all_same = [&](const Set& s1, const Set& s2, int T, int apply, std::string& w) {
        return same(s1.lo, s2.lo, (size_t) T * LR, "lo", T, apply, w) &&
               same(s1.rs, s2.rs, (size_t) T * HC, "rs", T, apply, w) &&
               same(s1.inj, s2.inj, (size_t) T * HC, "inject", T, apply, w) &&
               same(s1.mixed, s2.mixed, (size_t) T * N, "mixed", T, apply, w) &&
               same(s1.R_out, s2.R_out, (size_t) T * D, "R", T, apply, w);
    };
    ok_variant[2] = ok_variant[3] = ok;
    bool single_ok = ok;
    bool ok70 = ok;
    std::string w70;
    for (int apply = 0; apply < 2 && ok; ++apply) {
        for (int T = 1; T <= TM && ok; ++T) {
            FusedGrArgs a[NV][TM];
            for (int v = 0; v < nv; ++v) {
                const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                ok = ok && cudaMemsetAsync(set[v].R_out, 0xFF, span, st) == cudaSuccess;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            for (int v = 0; v < 3; ++v) {
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v + 1, st, nullptr, 0, false);   // the default read, never the STRATA_GR_V70 one
            }
            for (int v = 4; v < nv; ++v) {                      // STRATA_GR_V70 under plain / split / staged
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v - 3, st, nullptr, 0, true);
            }
            if (T == 1) fused_gr_read(a[3][0], st);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                why[0] = "a kernel of the check failed";
                ok = false;
                break;
            }
            if (ok_variant[2] && !all_same(set[0], set[1], T, apply, why[2])) ok_variant[2] = false;
            if (ok && ok_variant[3] && !all_same(set[0], set[2], T, apply, why[3])) ok_variant[3] = false;
            if (ok && T == 1 && single_ok && !all_same(set[3], set[0], T, apply, why[1])) single_ok = false;
            for (int v = 4; v < nv && ok && ok70; ++v)
                if (!all_same(set[v - 4], set[v], T, apply, w70)) {
                    static const char* const vname[3] = {"plain", "split", "staged"};
                    w70 = std::string("under the ") + vname[v - 4] + " read: " + w70;
                    ok70 = false;
                }
        }
    }
    if (chk70) {
        *v70 = ok && ok70 ? 2 : 1;
        if (v70_why != nullptr) *v70_why = ok ? w70 : "the check could not run (" + why[0] + ")";
    }
    if (!single_ok && ok) {                            // the plain read itself disagrees with the single-token read
        why[2] = why[3] = "the plain read differs from the single-token read: " + why[1];
        ok_variant[2] = ok_variant[3] = false;
    }
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (!ok) ok_variant[2] = ok_variant[3] = false;
    return ok;
}

}  // namespace

int fused_gr_variant() { return gr_variant_for({}); }

void fused_gr_check() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = -1; }
    (void) gr_v3_default_on(dev);   // decided here, before any graph capture asks
    rdna_gr_init();                 // HIP, STRATA_GR_FUSED=1: the fused read's barrier word, allocated outside any capture (#6730 / #6760)
#if !defined(__HIPCC__)
    {
        static std::atomic<bool> q8_carve_done[64] = {};
        set_attr_once_per_device(q8_carve_done, [] {
            configure_q8_sm70_carveout();
            return true;
        });
    }
#endif
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    int v70 = 0;
    std::string why70;
#if !defined(__HIPCC__)
    // STRATA_GR_V70=1: used on this card only once it matched the default read bit for bit at 1-8 tokens
    auto v70_verdict = [&] {
        if (v70 == 0) return;
        g_v70_ok[dev].store(v70);
        if (v70 == 2)
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1: the token-split down and up reads (a warp per row "
                                 "and token); checked bit for bit against the default read at 1-%d tokens\n",
                         dev, kFusedGrMaxT);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1 is off here: the token-split read differs from the "
                                 "default read: %s\n", dev, why70.c_str());
    };
#else
    auto v70_verdict = [] {};
#endif
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
#if !defined(__HIPCC__)
        if (gr_v70_wanted()) {   // the variants are not checked here, the token-split read still is
            bool okv[4];
            std::string why[4];
            (void) fused_gr_selftest(okv, why, &v70, &why70);
            v70_verdict();
        }
#endif
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why, &v70, &why70);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
    v70_verdict();
}

namespace {
__global__ void __launch_bounds__(256, 4) hc_q8_bf16_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = sc[i >> 5] * (float) q[i];
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);                  // round to nearest even (the values are finite)
    out[i] = (uint16_t) (b >> 16);
}
}  // namespace

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    if (n <= 0 || !codes || !scales || !out) return;
    hc_q8_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const int8_t*) codes, scales, out, n);
    check_fgr_launch("hc_q8_to_bf16");
}

#include "fused_gr_persist.cuh"
}  // namespace strata::kernels
