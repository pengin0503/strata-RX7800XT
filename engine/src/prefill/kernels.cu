// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
// Supports AMD RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB Infinity Cache, ROCm 10.2 / HIP) and NVIDIA CUDA (sm_86 / sm_80+ / sm_70).
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/qsa_legacy_layout.hpp"
#include "strata/prefill/paged_kv.hpp"
#include "strata/prefill/moe_metadata.hpp"
#include "strata/prefill/qsa_rope_layout.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/ple_q8_groups.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "../common/device_math.cuh"
#include "../common/env_util.hpp"
#if !defined(__HIPCC__)
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/prefill/gdn_probe.hpp"
#endif
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/gfx_arch.hpp"
#if defined(STRATA_USE_HIP) && defined(__linux__)
#include "strata/kernels/hc_up_exact_q8.hpp"
#include "strata/kernels/hc_exact_q8.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "prefill_tail_fusion_gfx1101.hpp"
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include "qsa_prompt_attn_wave2_gfx1101.hpp"
#include "swift_pf_gdn_kvq_w4_gfx1101.hpp"
#include "swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101.hpp"
#endif
#include "strata/kernels/router_top10.hpp"
#if !defined(__HIPCC__)
#include "strata/core/emulate.hpp"
#endif
#include "strata/core/per_device_flag.hpp"
#include "strata/core/device_error_exit.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/kv_cold_store.cuh"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "strata/core/geometry.hpp"
#include "strata/kernels/element_launch_geometry.hpp"

namespace strata::prefill {
namespace {

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
using GpuStream = hipStream_t;
constexpr int kGfx1101CuCount = 60;
#else
using GpuStream = cudaStream_t;
#endif

#include "kernels_common.cuh"
#if defined(__HIPCC__)
#include "kernels_ple_q8.cuh"
#endif
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static_assert(kGfx1101WaveSize == 32, "RX 7800 XT (gfx1101) Wave32 exclusive");
#endif
#include "kernels_gr.cuh"
#include "kernels_gdn_base.cuh"
#if !defined(__HIPCC__)
#include "kernels_gdn_cuda.cuh"
#endif
#include "kernels_gdn_hip_quad.cuh"
#include "kernels_gdn_hip_wmma.cuh"
#include "kernels_moe_qsa.cuh"

// Wave s11p67: delegate cached env parsing to common/env_util.hpp (also fixes sentinel bug on 4 flags).
inline bool pf_env_gdn_conv_serial() { static std::atomic<int> c{-1}; return strata::src_common::env_present_cached(c, "STRATA_GDN_CONV_SERIAL"); }
inline int pf_env_gdn_convl2() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_GDN_CONVL2", 0); }
inline bool pf_env_gdn_rec_heads() { static std::atomic<int> c{-1}; return strata::src_common::env_present_cached(c, "STRATA_GDN_REC_HEADS"); }
inline bool pf_env_gdn_pipeline() { static std::atomic<int> c{-1}; return strata::src_common::env_flag_cached(c, "STRATA_GDN_PIPELINE", true); }
inline bool pf_env_gdn_head() { static std::atomic<int> c{-1}; return strata::src_common::env_flag_cached(c, "STRATA_GDN_HEAD", false); }
inline bool pf_env_gr_upmix_4s() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_PF_GR_UPMIX_4S", 0) == 1; }
inline int  pf_env_gr_upmix_v2() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_PF_GR_UPMIX_V2", 1); }
inline bool pf_env_gr_write_4s() { static std::atomic<int> c{-1}; return strata::src_common::env_flag_cached(c, "STRATA_PF_GR_WRITE_4S", true); }
inline bool pf_env_gdn_reg_l2()  { static strata::src_common::CachedEnvInt c; return c.get("STRATA_PF_GDN_REG_L2", 0) == 1; }
inline bool pf_env_kv_ab_probe() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_PF_KV_AB_PROBE", 0) == 1; }
inline bool pf_env_qsa_pair_reload() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_PF_QSA_PAIR_RELOAD", 0) == 1; }
#if defined(__HIPCC__)
inline int pf_env_gdn_pp() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_GDN_PP", 0); }
inline bool pf_env_gdn_noy() { static std::atomic<int> c{-1}; return strata::src_common::env_flag_cached(c, "STRATA_GDN_NOY", false); }
#else
inline bool pf_env_gdn_chunked() { static std::atomic<int> c{-1}; return strata::src_common::env_flag_cached(c, "STRATA_GDN_CHUNKED", false); }
inline bool pf_env_gdn_tc() { static std::atomic<int> c{-1}; return strata::src_common::env_flag_cached(c, "STRATA_GDN_TC", false); }
inline bool pf_env_gdn_tc_fuse() { static std::atomic<int> c{-1}; return strata::src_common::env_flag_cached(c, "STRATA_GDN_TC_FUSE", true); }
inline int pf_env_gdn_tc_np() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_GDN_TC_NP", 3); }
#if defined(STRATA_EXPERIMENTAL_SM60)
inline int pf_env_gdn_chunk() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_GDN_CHUNK", -1); }
inline int pf_env_gdn_rec_warp() { static strata::src_common::CachedEnvInt c; return c.get("STRATA_GDN_REC_WARP", 0); }
#endif
#endif
inline unsigned blocks_capped(int64_t n, int64_t cap) {
    if (n <= 0 || cap <= 0) return 0u;
    const int64_t b = (n - 1) / 256 + 1;
    return (unsigned) (b < cap ? b : cap);
}
}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage, int64_t stage_page0) {
    if (T <= 0 || page_size <= 0 || !K || !V || !page_table) return;
    const dim3 grid((unsigned) T, 2, 8);
    const auto h = host ? *host : strata::kernels::KvHostPools{};
    const auto s = stage ? *stage : strata::kernels::KvHostPools{};
    if (stage_page0 > 0)
        kv_append_kernel<true><<<grid, 64, 0, (GpuStream) stream>>>(
            K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, h, s, stage_page0);
    else
        kv_append_kernel<false><<<grid, 64, 0, (GpuStream) stream>>>(
            K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, h, s, 0);
    check("kv_append");
}

#if defined(STRATA_USE_HIP)
bool kv_append_paged_dma(const float* K, const float* V, int64_t T, int64_t pos0,
                         const int32_t* page_table, const strata::kernels::KvHostPools& cache,
                         const strata::kernels::KvHostPools& host, const strata::kernels::KvHostPools& stage, const strata::kernels::QsaShapes& s, void* stream) {
    const auto a = paged_kv_append_span(pos0, T, s.page_size);
    if (!K || !V || pos0 < 0 || T <= 0 || s.n_head_kv != 2 || s.head_dim != 256 || s.page_size != 4 ||
        a.body == 0 || T > INT32_MAX || pos0 > INT32_MAX - T ||
        !page_table || !cache.k_q || !cache.v_q || !cache.k_scale || !cache.v_scale ||
        !host.k_q || !host.v_q || !host.k_scale || !host.v_scale || host.cold.active() ||
        !stage.k_q || !stage.v_q || !stage.k_scale || !stage.v_scale)
        return false;
    const int64_t stride = s.n_head_kv * s.head_dim;
    auto append = [&](int64_t start, int64_t n, bool bulk) {
        if (n <= 0) return;
        kv_append(K + start * stride, V + start * stride, n, pos0 + start, page_table, s.page_size,
                  nullptr, nullptr, cache.k_q, cache.v_q, cache.k_scale, cache.v_scale, stream,
                  bulk ? nullptr : &host, bulk ? &stage : nullptr, bulk ? (pos0 + start) / s.page_size : 0);
    };
    append(0, a.left, false);
    append(a.left, a.body, true);
    append(a.left + a.body, a.right, false);
    // Slice forward within each pool; never construct a pointer before an allocation.
    auto tail = host;
    const uint64_t first = uint64_t(pos0 + a.left) * s.n_head_kv;
    tail.k_q += first * s.head_dim; tail.v_q += first * s.head_dim;
    tail.k_scale += first * (s.head_dim / 64); tail.v_scale += first * (s.head_dim / 64);
    strata::kernels::QsaAttnPools source;
    source.k_q = stage.k_q; source.v_q = stage.v_q; source.k_scale = stage.k_scale; source.v_scale = stage.v_scale;
    strata::kernels::kv_unstage_to_host(source, tail, strata::kernels::kKvInt8, 0, a.body / s.page_size, s, stream);
    return true;
}
#endif

#if defined(__HIPCC__)
static std::atomic<int> g_act_f16_host[64]{};
#endif

void set_act_f16(bool on) {
#if !defined(__HIPCC__)
    (void) on;   // CUDA: the activation image is always BF16
    return;
#else
    const int v = on ? 1 : 0;
    int dev = 0;
    if (hipGetDevice(&dev) == hipSuccess && dev >= 0 && dev < 64) {
        g_act_f16_host[dev].store(v, std::memory_order_release);
    }
    if (hipMemcpyToSymbol(HIP_SYMBOL(g_act_f16), &v, sizeof v) != hipSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 activation image failed: %s\n", hipGetErrorString(hipGetLastError()));
        std::exit(1);
    }
#endif
}

void set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_on), &v, sizeof v) != hipSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 range check failed: %s\n", hipGetErrorString(hipGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}

bool f16_range_read(float& max_abs, unsigned long long& over, bool reset) {
#if !defined(__HIPCC__)
    (void) max_abs; (void) over; (void) reset;
    return false;
#else
    unsigned bits = 0;
    unsigned long long o = 0;
    if (hipMemcpyFromSymbol(&bits, HIP_SYMBOL(g_f16_range_max), sizeof bits) != hipSuccess ||
        hipMemcpyFromSymbol(&o, HIP_SYMBOL(g_f16_range_over), sizeof o) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    union { unsigned u; float f; } c;
    c.u = bits;
    max_abs = c.f;
    over = o;
    if (reset) {
        const unsigned z = 0;
        const unsigned long long zz = 0;
        /* both writes must run even when the first fails, else the untouched symbol keeps a stale
           cumulative count and the next read reports it after a reset was requested */
        const hipError_t e_max = hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_max), &z, sizeof z);
        const hipError_t e_over = hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_over), &zz, sizeof zz);
        if (e_max != hipSuccess || e_over != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
    }
    return true;
#endif
}

#if defined(__HIPCC__)
static bool ple_q8_disjoint(const uint8_t* raw, uintptr_t packed, uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n) {
    if (!raw || !hi) return false;
    const auto h = uintptr_t(hi), l = uintptr_t(lo), k = uintptr_t(key);
    const auto overlap = [bytes = uintptr_t(n) * 2](uintptr_t a, uintptr_t b, uintptr_t a_bytes) {
        return a && b && (a > b ? a - b < bytes : b - a < a_bytes);
    };
    const auto r = uintptr_t(raw), plane = uintptr_t(n) * 2;
    if (((h | l | k) & 7u) || overlap(h, l, plane) || overlap(h, k, plane) || overlap(l, k, plane) ||
        overlap(r, h, packed) || overlap(r, l, packed) || overlap(r, k, packed)) return false;
    return true;
}

bool enqueue_ple_q8_image(const uint8_t* raw, uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n, void* stream) {
    if (n <= 0 || n > INT_MAX || n % 32 || !ple_q8_disjoint(raw, uintptr_t(n / 32) * 34, hi, lo, key, n)) return false;
    const unsigned groups = unsigned(n / 4);
    const unsigned blocks = (groups + 255) / 256;
    // Keep the exact act16 / hf_sat conversion and diagnostics. All selected planes share one read.
    if (key) {
        if (lo) ple_q8_image_kernel<true, true><<<blocks, 256, 0, (GpuStream) stream>>>(raw, hi, lo, key, groups);
        else ple_q8_image_kernel<true, false><<<blocks, 256, 0, (GpuStream) stream>>>(raw, hi, lo, key, groups);
    } else {
        if (lo) ple_q8_image_kernel<false, true><<<blocks, 256, 0, (GpuStream) stream>>>(raw, hi, lo, key, groups);
        else ple_q8_image_kernel<false, false><<<blocks, 256, 0, (GpuStream) stream>>>(raw, hi, lo, key, groups);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool enqueue_ple_q8_group_image(const uint8_t* slab, size_t tokens, size_t distinct, size_t start,
                                uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n, void* stream) {
    namespace q = strata::kernels::ple_q8_groups;
    constexpr size_t width = q::per_token * q::values;
    if (!q::valid(tokens, distinct) || start >= tokens || n <= 0 || size_t(n) % width ||
        size_t(n) / width > tokens - start || (uintptr_t(slab) & 3u) ||
        !ple_q8_disjoint(slab, q::payload(tokens, distinct), hi, lo, key, n)) return false;
    // start is relative to this chunk, not the prompt. All subbatches address the same dictionary.
    const uint8_t* map = slab + q::map_bytes(start);
    const uint8_t* dict = slab + q::map_bytes(tokens);
    const unsigned blocks = unsigned(size_t(n) / q::values);
    auto launch = [&](auto native, auto low) {
        ple_q8_group_image_kernel<decltype(native)::value, decltype(low)::value>
            <<<blocks, 256, 0, (GpuStream) stream>>>(map, dict, unsigned(distinct), hi, lo, key);
    };
    if (key) {
        if (lo) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (lo) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif

void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0 || !x || !y) return;
    to_f16_kernel<<<blocks_capped(n, 4096), 256, 0, (GpuStream) stream>>>(x, y, n);
    check("to_f16");
}

void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0 || !x || !y) return;
    round_f16_kernel<<<blocks_capped(n, 4096), 256, 0, (GpuStream) stream>>>(x, y, n);
    check("round_f16");
}

void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0 || !x || !y) return;
    to_bf16_kernel<<<blocks_capped(n, 4096), 256, 0, (GpuStream) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo, bool f16img) {
    if (T <= 0 || !R || !w_norm) return;
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (GpuStream) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo, f16img ? 1 : 0);
    check("gr_norm");
}

void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    if (T <= 0 || !R || !w_norm || !rs) return;
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (GpuStream) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo,
                                                                             ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_norm_rs");
}

void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (T <= 0 || !R || !rs || !w_norm || !gated) return;
    gr_mix_r_kernel<<<blocks_for(T * N), 256, 0, (GpuStream) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                         mixed_h, mixed16_lo);
    check("gr_mix_r");
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
void draft_hc_norm(const float* h, const float* e, const float* w, float eps,
                   float* rs, uint16_t* xn16, int64_t T, void* stream) {
    if (T <= 0 || !h || !e || !w || !rs || !xn16) return;
    draft_hc_norm_kernel<<<(unsigned) (T * HC), 256, 0, (GpuStream) stream>>>(h, e, w, eps, rs, xn16);
    check("draft_hc_norm");
}

void draft_hc_mix(const float* h, const float* e, const float* rs, const float* w,
                  const float* gated, uint16_t* mixed_h, int64_t T, void* stream) {
    if (T <= 0 || !h || !e || !rs || !w || !gated || !mixed_h) return;
    draft_hc_mix_kernel<<<blocks_for(T * N), 256, 0, (GpuStream) stream>>>(h, e, rs, w, gated, mixed_h, T);
    check("draft_hc_mix");
}
#endif

bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    if (T <= 0 || !lo16 || !w_up || !R || !rs || !w_norm || (!mixed && !mixed16 && !mixed_h)) return false;
#if defined(__HIPCC__)
    static strata::core::PerDeviceFlag<> gfx11_dev;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const bool gfx11 = gfx11_dev.get(dev, [](int d) {
        hipDeviceProp_t p{};
        return hipGetDeviceProperties(&p, d) == hipSuccess && strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    });
    if (!gfx11) return false;
    const int v2_mode = pf_env_gr_upmix_v2();
#if defined(__HIP_PLATFORM_AMD__)
    if (pf_env_gr_upmix_4s() && HC == 4 && T > 0 && T <= 0xffffffffLL) {
        const bool nt_r = (v2_mode != 2);
        const bool f16_act = (dev >= 0 && dev < 64) && g_act_f16_host[dev].load(std::memory_order_acquire) != 0;
        if (f16_act) {
            if (nt_r) gr_upmix_4s_kernel<true, true><<<(unsigned) T, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            else      gr_upmix_4s_kernel<false, true><<<(unsigned) T, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        } else {
            if (nt_r) gr_upmix_4s_kernel<true, false><<<(unsigned) T, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            else      gr_upmix_4s_kernel<false, false><<<(unsigned) T, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        }
        check("gr_upmix_4s");
        return true;
    }
#endif
    const bool v2_enabled = [] {
        const char* v2_env = std::getenv("STRATA_GR_UPMIX_V2");
        return !v2_env || v2_env[0] != '0';
    }();
    const int64_t v2_grid_y = (T + UM2_T - 1) / UM2_T;
    const bool use_v2 = v2_enabled && (N % UM2_D == 0) && (LR % UM2_BK == 0) &&
                        v2_grid_y > 0 && v2_grid_y <= 65535 &&
                        (((reinterpret_cast<uintptr_t>(lo16) | reinterpret_cast<uintptr_t>(w_up)) & 15u) == 0u);
    if (use_v2) {
        const dim3 grid(N / UM2_D, (unsigned) v2_grid_y);
        const bool nt_r = !(v2_mode == 2);
        // Track host-side f16_io state matching set_act_f16()
        const bool f16_act = (dev >= 0 && dev < 64) && g_act_f16_host[dev].load(std::memory_order_acquire) != 0;
        if (f16_act) {
            if (nt_r) gr_upmix_v2_kernel<true, true><<<grid, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            else      gr_upmix_v2_kernel<false, true><<<grid, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        } else {
            if (nt_r) gr_upmix_v2_kernel<true, false><<<grid, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            else      gr_upmix_v2_kernel<false, false><<<grid, 256, 0, (GpuStream) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        }
        check("gr_upmix_v2");
        return true;
    }
    if (rdna3_wmma_swizzle_enabled()) {
        gr_upmix_kernel<true><<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (GpuStream) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    } else {
        gr_upmix_kernel<false><<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (GpuStream) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    }
    check("gr_upmix");
    return true;
#else
    static std::atomic<int> ok_dev[64]{};   // per device: 0 not asked yet, 1 sm_80+, 2 no
    int dev = 0;
    if (T <= 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int st = ok_dev[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0;
        st = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
             strata::cc_major_of(major) >= 8 ? 1 : 2;
        cudaGetLastError();
        ok_dev[dev].store(st, std::memory_order_release);
    }
    if (st != 1) return false;
    gr_upmix_cuda_kernel<<<dim3(N / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), 256, 0, (cudaStream_t) stream>>>(
        lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    check("gr_upmix");
    return true;
#endif
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
bool gr_upmix_exact_q8(const uint16_t* lo16, const uint8_t* planar, const float* R, const float* rs, const float* w_norm,
                       float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    namespace h = strata::kernels::hc_exact_q8;
    if constexpr (N != 2048 || HC != 4 || LR != h::kInput || D != h::kOutput) {
        return false;
    } else {
        if (T <= 0 || T > INT_MAX || !lo16 || !planar || !R || !rs || !w_norm ||
            (!mixed && !mixed16 && !mixed_h) ||
            ((reinterpret_cast<uintptr_t>(lo16) | reinterpret_cast<uintptr_t>(planar)) & 15u)) return false;
        static strata::core::PerDeviceFlag<> gfx1101;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        if (!gfx1101.get(dev, [](int d) {
                hipDeviceProp_t p{};
                return hipGetDeviceProperties(&p, d) == hipSuccess && p.warpSize == 32 &&
                       strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101");
            })) return false;
        // 128 column tiles x up to four token tiles: over eight CTAs/CU
        // on long prompts, at most four reconstructions of a matrix per call.
        const dim3 grid(N / UM_D, unsigned(std::min<int64_t>(4, (T + UM_T - 1) / UM_T)));
        if (rdna3_wmma_swizzle_enabled()) {
            gr_upmix_kernel<true, true><<<grid, 512, 0, (GpuStream) stream>>>(
                lo16, planar, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        } else {
            gr_upmix_kernel<false, true><<<grid, 512, 0, (GpuStream) stream>>>(
                lo16, planar, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        }
        check("gr_upmix_exact_q8");
        strata::dispatch::kernel(strata::dispatch::kHc, 48, 1, LR, D, int(T));
        return true;
    }
}
#endif

#if defined(__HIPCC__)
// Keep unsupported model geometries from instantiating a kernel whose two
// vector loads per lane cover exactly N=2048. A runtime if on N/HC cannot
// protect the kernel's compile-time shape assertion.
template <int Width = N, int Streams = HC>
static bool try_gr_write_norm_rs_4s(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                  const float* w_norm_next, float eps, float* rs, uint16_t* xn16,
                                  int64_t T, void* stream, uint16_t* xn16_lo, int64_t eff_ldx, bool f16img) {
    if constexpr (Width >= 1024 && (Width % 1024) == 0 && Width <= 8192 && Streams >= 1 && Streams <= 8) {
        if (xn16_lo == nullptr &&
            (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) == 0u &&
            (((uintptr_t) xn16) & 7u) == 0u && (eff_ldx & 3) == 0 &&
            pf_env_gr_write_4s()) {
            constexpr unsigned kThreads = (Width >= 4096) ? 512u : 256u;
            gr_write_norm_rs_4s_kernel<Width, Streams><<<(unsigned) T, kThreads, 0, (GpuStream) stream>>>(
                R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, eff_ldx, f16img ? 1 : 0);
            check("gr_write_norm_rs_4s");
            return true;
        }
    }
    return false;
}
#endif

void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    if (T <= 0 || !R || !bo || !w_norm_next || !rs) return;
    const int64_t eff_ldx = ldx > 0 ? ldx : D;
#if defined(__HIPCC__)
    if (try_gr_write_norm_rs_4s(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16,
                               T, stream, xn16_lo, eff_ldx, f16img)) return;
#endif
    gr_write_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (GpuStream) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                    rs, xn16, xn16_lo,
                                                                                    eff_ldx, f16img ? 1 : 0);
    check("gr_write_norm_rs");
}

void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    if (T <= 0 || !R || !bo || !w_norm_next || !rs) return;
    gr_write_cvec_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (GpuStream) stream>>>(
        R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, xn16_lo, ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_write_cvec_norm_rs");
}

void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    if (T <= 0 || !lo || !lo16) return;
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (GpuStream) stream>>>(lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}

void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (T <= 0 || !xn || !gated) return;
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (GpuStream) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}

void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    if (T <= 0 || !R || !bo) return;
    gr_write_kernel<<<blocks_for(T * D), 256, 0, (GpuStream) stream>>>(R, bo, inj, inj_ld, T);
    check("gr_write");
}

void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    if (T <= 0 || !e || !R) return;
    gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (GpuStream) stream>>>(e, R, T);
    check("gr_broadcast");
}

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T <= 0 || !ab || !dt || !ssm_a || !gate || !beta) return;
    gdn_gates_kernel<<<blocks_for(T * HV), 256, 0, (GpuStream) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}

#if defined(__HIPCC__) && defined(__linux__)
GdnOnceRoute gdn_conv_fp32_bundle(const char* flag, float* history, const float* qkv, const float* conv_w,
                                   float* h, int64_t T, float eps, GdnGateWork job, void* stream) {
    if (C != 8192 || !gdn_fp32_disjoint(T, history, qkv, conv_w, h, job))
        return GdnOnceRoute::other;
    const auto route = gdn_fp32_route(flag, moe_metadata_gfx1101(), pf_env_gdn_conv_serial(),
                                      pf_env_gdn_convl2(), T, HK, HV);
    if (route != GdnOnceRoute::once) return route;
    const dim3 grid(C / S, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE));
    if (T % CONV_TILE)
        gdn_conv_bundle_kernel<true, true, true, float><<<grid, S, 0, (GpuStream) stream>>>(
            history, qkv, conv_w, h, T, eps, job);
    else
        gdn_conv_bundle_kernel<false, true, true, float><<<grid, S, 0, (GpuStream) stream>>>(
            history, qkv, conv_w, h, T, eps, job);
    check("gdn_conv_fp32_bundle");
    return route;
}

static bool gdn_reg_eligible(int64_t T) {
    if (T < 4096) return false;
    static strata::core::PerDeviceFlag<> capable;
    int dev = 0;
    return hipGetDevice(&dev) == hipSuccess && capable.get(dev, [](int d) {
        hipDeviceProp_t p{};
        return hipGetDeviceProperties(&p, d) == hipSuccess && p.warpSize == 32 &&
               strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101");
    });
}
bool gdn_conv_reg_l2(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || !gdn_reg_eligible(T)) return false;
    const GpuStream hs = (GpuStream) stream;
    gdn_conv_reg_l2_kernel<<<dim3(C / S, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), S, 0, hs>>>(
        history, qkv, conv_w, h, T, eps);
    gdn_conv_hist_kernel<<<C / S, S, 0, hs>>>(history, qkv, T);
    check("gdn_conv_reg_l2");
    return true;
}
#endif

void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    if (T <= 0 || !history || !qkv || !conv_w || !h) return;
    const bool serial = pf_env_gdn_conv_serial();   // the old walk (A/B)
    const GpuStream hs = (GpuStream) stream;
    if (serial || T <= CONV_TILE) {
        gdn_conv_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, conv_w, h, T);
    } else {
        const int fused_mode = pf_env_gdn_convl2();
        const bool fused = fused_mode != 0;
#if defined(__HIPCC__) && defined(__linux__)
        if (fused_mode == 1 && T >= 4096) {
            const bool active = pf_env_gdn_reg_l2() &&
                                gdn_conv_reg_l2(history, qkv, conv_w, h, T, eps, stream);
            if (pf_env_kv_ab_probe() && (active || gdn_reg_eligible(T))) {
                static std::atomic_flag said = ATOMIC_FLAG_INIT;
                if (!said.test_and_set(std::memory_order_relaxed))
                    std::fprintf(stderr, "strata prefill: gfx1101 GDN register L2 active=%d T=%lld C=%d HK=%d HV=%d\n",
                                 (int) active, (long long) T, C, HK, HV);
            }
            if (active) return;
        }
#endif
        if (fused_mode >= 2) {
            gdn_conv_w_kernel<<<dim3(C / 128, (unsigned) ((T + 4 * CONVW_TOK - 1) / (4 * CONVW_TOK))), 128, 0, hs>>>(
                history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        if (fused) {
            gdn_conv_l2_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, hs>>>(
                history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        gdn_conv_tiled_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, hs>>>(
            history, qkv, conv_w, h, T);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, T);
    }
    gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S, 0, hs>>>(h, eps);
    check("gdn_conv");
}

// GDN recurrence dispatch (gfx1101 HIP & CUDA sm_86 / sm_80+ / sm_70). Preserves GDN Linear-Only / state-only guard (`with_out`).
static void gdn_recurrence_impl(int variant, float* state, const float* h, const float* gate, const float* beta,
                                const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                                void* stream, int64_t ld16, bool with_out) {
    if (T <= 0 || !state || !h || !gate || !beta) return;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    const GpuStream hs = (GpuStream) stream;
    const bool serial = pf_env_gdn_rec_heads();   // the one-block-per-head kernel (A/B)
#if defined(__HIPCC__)
    if (variant == 0 || variant == 1) {
        // STRATA_GDN_CHUNKED=1 (opt-in, FP16) or STRATA_GDN_MMA=1 / STRATA_GDN_MMA_DEFAULT=1 (opt-in, BF16->FP32):
        // the chunked recurrence on gfx11 matrix cores (requires `with_out` because the scan fuses output norm).
        const bool chunked = gdn_chunked_env() != 0;
        const bool mma_bf16 = gdn_mma_bf16_on();
        if ((chunked || mma_bf16) && !serial && with_out &&
            gdn_rec_wmma(state, h, gate, beta, z, gamma, eps, y, y16, T, hs, ld16)) {
            check(mma_bf16 ? "gdn_recurrence (chunked, BF16 WMMA)" : "gdn_recurrence (chunked, WMMA)");
            return;
        }
    }
    if (variant == 3) {   // diagnostics: quad recurrence + old norm kernel
        if (T > 0) {
            gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            if (with_out)
                gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, hs>>>(z, gamma, eps, y, y16, ld16);
            check("gdn_recurrence (quad diag)");
        }
        return;
    }
    if (variant == 4 || variant == 5) {   // diagnostics: quad PP / two-column kernels + norm
        if (T > 0) {
            if (variant == 5)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            if (with_out)
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, hs>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad pp)");
        return;
    }
    if (variant == 1) {
        if (T > 0) {
            const int pp = pf_env_gdn_pp();
            // On 60-CU gfx1101, HV=32 x (S/C2CB=2) = 64 blocks leaves a 4-block tail wave (56 CUs idle),
            // making quad_pp (128 balanced blocks, bit-exact) 11.7% faster than quad2c. Keep quad2c for HV>=48 or pp==3.
            if (pp == 3 || (pp == 2 && HV * (S / C2CB) > 64))
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            else if (pp)
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            const bool noy = pf_env_gdn_noy();
            if (with_out && noy)
                gdn_out_norm_loop_kernel<false><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, hs>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
            else if (with_out)
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, hs>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad)");
        return;
    }
#else
    (void) variant;   // the quad recurrence kernels are AMD-only
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    const int chunk_env = pf_env_gdn_chunk();
    static const bool volta = gdn_chunk_available();   // runtime cc == 7.0 (the kernels are compiled for sm_70 only)
    const bool chunked = !serial && T > 0 && (chunk_env >= 0 ? chunk_env != 0 : false);
    const int warp_env = pf_env_gdn_rec_warp();
    const bool warp_rec = !serial && !chunked && T > 0 && volta && warp_env != 0;
    if (chunked && T >= 64) {
        const int64_t T64 = T - T % 64;
        gdn_chunk_recurrence(state, h, gate, beta, y, T64, stream);
        if (T > T64)
            gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, hs>>>(
                state, h + T64 * C, gate + T64 * HV, beta + T64 * HV, y + T64 * (size_t) HV * S, T - T64);
        if (with_out)
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, hs>>>(z, gamma, eps, y, y16, ld16);
    } else if (warp_rec) {
        if (warp_env == 2)
            gdn_rec_cols_pipe_fast_kernel<<<HV * NCB, dim3(CB, RG), 0, hs>>>(state, h, gate, beta, y, T);
        else
            gdn_rec_cols_warp_kernel<<<HV * NCB, S, 0, hs>>>(state, h, gate, beta, y, T);
        if (with_out)
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, hs>>>(z, gamma, eps, y, y16, ld16);
    } else
#endif
    if ((serial && with_out) || T <= 0 || variant == 2) {
        gdn_rec_kernel<<<HV, dim3(S, RG), 0, hs>>>(state, h, gate, beta, z, gamma, eps, y, y16, T, ld16);
    } else {
        const bool pipe = pf_env_gdn_pipeline();
        bool normed_any = false;   // the tensor-core scan wrote y16 (the norm kernel below is skipped)
#if !defined(__HIPCC__)
        const bool chunked = pf_env_gdn_chunked();
        const bool tc = pf_env_gdn_tc();
        GdnProbe* pr = gdn_probe_get();
        const int force = pr ? pr->force : (int) kGdnAuto;
        int sel = kGdnNone, wanted = force;
        bool normed = false;   // the scan wrote y16 itself
        const char* why = "";
        const cudaStream_t cs = (cudaStream_t) stream;
        const bool tc_fuse = pf_env_gdn_tc_fuse();
        const GdnTcNorm tcn = {z, gamma, eps, y16, ld16};
        const int tcl = gdn_tc_tiles();
        const GdnTcNorm* tcnp = with_out && tc_fuse && tcl == 1 ? &tcn : nullptr;
        if (force != kGdnAuto) {
            if (force == kGdnTc || force == kGdnTcSplit || force == kGdnTcS2 || force == kGdnTcS1) {
                const bool sp = force != kGdnTc;
                const int np = force == kGdnTcS2 ? 2 : force == kGdnTcS1 ? 1 : 3;
                cudaError_t e = T >= kGdnTcMin ? gdn_rec_tc(state, h, gate, beta, y, T, cs, sp, np, sp ? tcnp : nullptr, sp ? tcl : 1) : cudaErrorInvalidValue;
                if (e == cudaSuccess) { sel = force; normed = sp && tcnp != nullptr; }
                else why = T < kGdnTcMin ? "T below the tc minimum (128)" : gdn_chunk_why(true, e, false, sp);
            } else if (force == kGdnChunked) {
                cudaError_t e = T >= kGdnChunkedMin ? gdn_rec_chunked(state, h, gate, beta, y, T, cs) : cudaErrorInvalidValue;
                if (e == cudaSuccess) sel = kGdnChunked;
                else why = T < kGdnChunkedMin ? "T below the chunked minimum (128)" : gdn_chunk_why(false, e, pr->any_sms);
            } else if (force == kGdnKeyHead) {
                if (gdn_keyhead_ok()) {
                    gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnKeyHead;
                } else why = "keyhead kernel not eligible here (needs sm_80+ with all 64 blocks resident, or STRATA_GDN_KEYHEAD=0 is set)";
            } else if (force == kGdnPipe) {
                gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                sel = kGdnPipe;
            } else if (force == kGdnCols) {
                gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                sel = kGdnCols;
            } else why = "unknown path";
        } else {
            if (tc && T >= kGdnTcMin) {
                wanted = kGdnTc;
                cudaError_t e = gdn_rec_tc(state, h, gate, beta, y, T, cs);
                if (e == cudaSuccess) sel = kGdnTc;
                else {   // the 99-KB cards (sm_86 / 89 / 120): the single-buffered v / T / P plan
                    if (pr) why = gdn_chunk_why(true, e, false);
                    const int tc_np_raw = pf_env_gdn_tc_np();
                    const int tc_np = (tc_np_raw == 1 || tc_np_raw == 2) ? tc_np_raw : 3;
                    e = gdn_rec_tc(state, h, gate, beta, y, T, cs, true, tc_np, tcnp, tcl);
                    if (e == cudaSuccess) { sel = kGdnTcSplit; why = ""; normed = tcnp != nullptr; }
                }
            }
            if (sel == kGdnNone && chunked && T >= kGdnChunkedMin) {
                if (wanted == kGdnAuto) wanted = kGdnChunked;
                const cudaError_t e = gdn_rec_chunked(state, h, gate, beta, y, T, cs);
                if (e == cudaSuccess) sel = kGdnChunked;
                else if (pr && wanted == kGdnChunked) why = gdn_chunk_why(false, e, false);
            }
            if (sel == kGdnNone) {
                if (pipe && gdn_keyhead_ok()) {   // the value heads of a key head in one thread (same bits)
                    gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnKeyHead;
                } else if (pipe) {   // the software-pipelined loads (same bits)
                    gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnPipe;
                } else {
                    gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnCols;
                }
                if (wanted == kGdnAuto) wanted = sel;
            }
        }
        if (pr) { pr->selected = sel; pr->wanted = wanted == kGdnAuto ? sel : wanted; pr->reason = why; ++pr->calls; }
        normed_any = normed;
        if (sel == kGdnNone) { check("gdn_recurrence (forced path not eligible: nothing launched)"); return; }
#else
        if (pipe)
            gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, hs>>>(state, h, gate, beta, y, T);
        else
            gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, hs>>>(state, h, gate, beta, y, T);
#endif
        if (with_out && !normed_any)
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, hs>>>(z, gamma, eps, y, y16, ld16);
    }
    check("gdn_recurrence");
}

void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    gdn_recurrence_impl(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, /*with_out=*/true);
}

static int gdn_default_variant() {
    const bool head = pf_env_gdn_head();
    const bool serial = pf_env_gdn_rec_heads();
    return head && !serial ? 1 : 0;
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    gdn_recurrence_impl(gdn_default_variant(), state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, true);
}

bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y,
                               uint16_t* y16, int64_t T, void* stream, int64_t ld16, GdnGramRoute* gram,
                               GdnOnceRoute* decay, GdnOnceRoute* rms, GdnOnceRoute* conv_norm, GdnOnceRoute* v_half, GdnScanRoute* scan, const GdnGateWork* job) {
    if (gram) *gram = GdnGramRoute::other;
    if (decay) *decay = GdnOnceRoute::other;
    if (rms) *rms = GdnOnceRoute::other;
    if (conv_norm) *conv_norm = GdnOnceRoute::other;
    if (v_half) *v_half = GdnOnceRoute::other;
    if (scan) *scan = {};
    if (job && (!job->ab || !job->dt || !job->ssm_a || job->gate != gate || job->beta != beta)) return false;
#if defined(__HIPCC__)
    return gdn_fused_impl(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T, stream, ld16, gram, decay, rms, conv_norm, v_half, scan, job);
#else
    (void) history; (void) qkv; (void) conv_w; (void) hbuf; (void) state; (void) gate; (void) beta; (void) z; (void) gamma; (void) eps;
    (void) l2eps; (void) y; (void) y16; (void) T; (void) stream; (void) ld16;
    return false;
#endif
}

void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    gdn_recurrence_impl(gdn_default_variant(), state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T,
                        stream, 0, /*with_out=*/false);
}

#if defined(__HIPCC__) && defined(__linux__)
void moe_route_swift_bytes(const float* logits, uint8_t* ids, float* weights, int64_t T, bool wave8, void* stream) {
    if (T <= 0 || !logits || !ids || !weights) return;
    if (wave8)
        route_kernel<8, true, uint8_t><<<(unsigned) ((T + 7) >> 3), 256, 0, (GpuStream) stream>>>(logits, ids, weights, T);
    else
        route_kernel<8, false, uint8_t><<<(unsigned) ((T + 7) >> 3), 256, 0, (GpuStream) stream>>>(logits, ids, weights, T);
    check("moe_route_swift_bytes");
}

void moe_swift_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0 || !shared || !sg || !acc) return;
    moe_swift_shared_init_kernel<<<(unsigned) T, 256, 0, (GpuStream) stream>>>(
        reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(acc));
    check("moe_swift_shared_init");
}

int moe_route_wave8(const char* flag, const float* logits, int32_t* ids, float* weights,
                    int64_t T, int64_t experts, void* stream) {
    const int mode = moe_metadata_mode(flag);
    if (mode < 0 || T <= 0 || T > INT32_MAX / 8 || experts != 256 || KU != 8 ||
        !logits || !ids || !weights || !moe_metadata_gfx1101()) return -1;
    if (mode == 0) return 0;
    route_kernel<8, true><<<(unsigned) ((T + 7) >> 3), 256, 0, (GpuStream) stream>>>(logits, ids, weights, T);
    check("moe_route_wave8");
    return 1;
}
#endif

void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    if (T <= 0 || n_expert <= 0 || !logits || !ids || !weights) return;
#if defined(__HIPCC__) && defined(__linux__)
    const char* const wave8_mode = std::getenv("STRATA_PF_MOE_ROUTE_WAVE8");
    if (wave8_mode) {
        const int picked = moe_route_wave8(wave8_mode, logits, ids, weights, T, n_expert, stream);
        if (picked >= 0) {
            if (pf_env_kv_ab_probe())
                std::fprintf(stderr, "strata prefill: gfx1101 MoE route wave8 mode=%d rows=%lld experts=256 topk=8\n",
                             picked, (long long) T);
            if (picked == 1) return;
        }
    }
#endif
    if (n_expert == 512)
        route_kernel<16><<<(unsigned) ((T + 7) >> 3), 256, 0, (GpuStream) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256)
        route_kernel<8><<<(unsigned) ((T + 7) >> 3), 256, 0, (GpuStream) stream>>>(logits, ids, weights, T);
    else
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, KU, ids, weights, stream);
    check("route");
}

void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (!blob || !gu16 || !down16) return;
    blob_dequant_kernel<false><<<blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D), 256, 0, (GpuStream) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}

void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (!blob || !gu16 || !down16) return;
    blob_dequant_kernel<true><<<blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D), 256, 0, (GpuStream) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}

__global__ void __launch_bounds__(32, 8) fewrows_record_kernel(uint8_t* rec, unsigned long long blob, int ne, int o0) {
    const int i = threadIdx.x;
    int32_t* r = reinterpret_cast<int32_t*>(rec + 8);
    if (i == 0) {
        *reinterpret_cast<unsigned long long*>(rec) = blob;
        r[0] = 0;
        r[1] = ne;
        r[2] = 1;
        r[3] = 0;
    }
    for (int j = i; j < ne; j += 32) r[4 + j] = o0 + j;
}

void fewrows_record(void* rec, const void* blob, int ne, int o0, void* stream) {
    if (!rec || ne < 0) return;
    fewrows_record_kernel<<<1, 32, 0, (GpuStream) stream>>>((uint8_t*) rec, (unsigned long long) (uintptr_t) blob, ne, o0);
    check("fewrows_record");
}

void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0 || !gu || !h16) return;
    swiglu_il_kernel<<<blocks_for(n * FFC), 256, 0, (GpuStream) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}

void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, void* stream) {
    if (rows <= 0 || n_ff <= 0 || !gu || !h16) return;
    swiglu_split_f16_kernel<<<blocks_for(strata::kernels::positive_product(rows, n_ff)), 256, 0, (GpuStream) stream>>>(gu, h16, rows, n_ff, interleaved);
    check("swiglu_split_f16");
}

void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0 || !g || !u || !h16) return;
    swiglu_pair_kernel<<<blocks_for(n * FFC), 256, 0, (GpuStream) stream>>>(g, u, h16, n);
    check("swiglu_pair");
}

namespace {
__global__ void __launch_bounds__(256, 4) copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
#if defined(__HIPCC__) && defined(__linux__)
template<bool Narrow>
__global__ void __launch_bounds__(256, 4) expand_moe_slots_kernel(
    int32_t* __restrict__ slot, int32_t* __restrict__ src, const int32_t* __restrict__ packed, int32_t words) {
    for (int64_t w = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (int64_t) gridDim.x * blockDim.x)
        moe_expand_slot<Narrow>((uint32_t) packed[w], (int32_t) w, slot, src);
}
__global__ void __launch_bounds__(256, 4) copy_i32_pair_kernel(
    int32_t* __restrict__ a, const int32_t* __restrict__ sa,
    int32_t* __restrict__ b, const int32_t* __restrict__ sb, int64_t n) {
    int32_t* const dst = blockIdx.y ? b : a;
    const int32_t* const src = blockIdx.y ? sb : sa;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
#endif
__global__ void __launch_bounds__(256, 4) copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace

void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0 || !dst || !src) return;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) != 0) {
        copy_i32(reinterpret_cast<int32_t*>(dst), reinterpret_cast<const int32_t*>(src), n, stream);
        return;
    }
    const int64_t n4 = n >> 2;
    if (n4 > 0) copy_f4_kernel<<<blocks_capped(n4, 4096), 256, 0, (GpuStream) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n & 3) copy_i32((int32_t*) dst + (n4 << 2), (const int32_t*) src + (n4 << 2), n & 3, stream);
    check("copy_f32_wide");
}

void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0 || !dst || !src) return;
    copy_i32_kernel<<<blocks_capped(n, 256), 256, 0, (GpuStream) stream>>>(dst, src, n);
    check("copy_i32");
}

#if defined(__HIPCC__) && defined(__linux__)
void expand_moe_slots(int32_t* slot, int32_t* src, const int32_t* packed, int32_t n, void* stream) {
    if (n <= 0 || !slot || !src || !packed) return;
    if (moe_slot16(n))
        expand_moe_slots_kernel<true><<<blocks_capped(n/2, 256), 256, 0, (GpuStream) stream>>>(slot, src, packed, n/2);
    else
        expand_moe_slots_kernel<false><<<blocks_capped(n, 256), 256, 0, (GpuStream) stream>>>(slot, src, packed, n);
    check("expand_moe_slots");
}

int copy_i32_pair(const char* flag, int32_t* dst_a, const int32_t* src_a,
                  int32_t* dst_b, const int32_t* src_b, int64_t n, void* stream) {
    const int mode = moe_metadata_mode(flag);
    if (mode < 0 || n <= 0 || n > INT32_MAX || !moe_metadata_gfx1101()) return -1;
    const auto bytes = uintptr_t(n) * sizeof(int32_t);
    const uintptr_t ptrs[] = {reinterpret_cast<uintptr_t>(dst_a), reinterpret_cast<uintptr_t>(src_a),
                              reinterpret_cast<uintptr_t>(dst_b), reinterpret_cast<uintptr_t>(src_b)};
    for (int i = 0; i < 4; ++i) {
        if (!ptrs[i] || ptrs[i] % alignof(int32_t) || bytes > UINTPTR_MAX - ptrs[i]) return -1;
        for (int j = 0; j < i; ++j)
            if (ptrs[i] >= ptrs[j] ? ptrs[i] - ptrs[j] < bytes : ptrs[j] - ptrs[i] < bytes) return -1;
    }
    if (mode == 0) return 0;
    copy_i32_pair_kernel<<<dim3(blocks_capped(n, 256), 2), 256, 0, (GpuStream) stream>>>(
        dst_a, src_a, dst_b, src_b, n);
    check("copy_i32_pair");
    return 1;
}
#endif

void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0 || width <= 0 || !x16 || !src || !dst16) return;
    if (strata::kernels::vector_rows_usable(width, (uintptr_t) x16, (uintptr_t) dst16, 8, 16))
        gather_rows16_kernel<<<blocks_for(strata::kernels::positive_product(n, width >> 3)), 256, 0, (GpuStream) stream>>>(
            x16, src, dst16, n, width);
    else
        gather_rows16_scalar_kernel<<<blocks_for(strata::kernels::positive_product(n, width)), 256, 0, (GpuStream) stream>>>(
            x16, src, dst16, n, width);
    check("gather_rows16");
}

namespace {
template <typename PeerT>
__global__ void __launch_bounds__(256, 4) moe_combine_peer_t_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                          const float* __restrict__ w, const float* __restrict__ shared,
                                          const float* __restrict__ sg, const PeerT* __restrict__ peer,
                                          int64_t rows_local, float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i - t * N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int32_t r = slot[t * KU + k];
        if (r < rows_local) s = fmaf(w[t * KU + k], Dm[(int64_t) r * N + d], s);
    }
    const float pv = std::is_same_v<PeerT, uint16_t> ? __half2float(__ushort_as_half((uint16_t) peer[i])) : (float) peer[i];
    bo[i] = (s + pv) + shared[i] * sigm(sg[t]);
}

__global__ void __launch_bounds__(256, 4) peer_scatter_add_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                        const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * N) return;
    const int64_t r = i / N, d = i - r * N;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / KU) * N + d;
    *o = fmaf(wk[p], rows[i], *o);
}

__global__ void __launch_bounds__(256, 4) peer_gather_add_kernel(float* __restrict__ sum, const float* __restrict__ rows, int64_t r0,
                                       const float* __restrict__ wk, const int32_t* __restrict__ pair,
                                       const int32_t* __restrict__ tok, const int32_t* __restrict__ start,
                                       const int32_t* __restrict__ list) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N) return;
    const int b = blockIdx.y;
    float* o = sum + (int64_t) tok[b] * N + d;
    float s = *o;
    const int i0 = start[b], i1 = start[b + 1];
    for (int i = i0; i < i1; ++i) {
        const int r = list[i];
        s = fmaf(wk[pair[r]], rows[(r - r0) * N + d], s);
    }
    *o = s;
}

template <typename PeerT>
__global__ void __launch_bounds__(256, 4) moe_combine_peer_t4_kernel(const float4* __restrict__ Dm4, const int32_t* __restrict__ slot,
                                          const float* __restrict__ w, const float4* __restrict__ shared4,
                                          const float* __restrict__ sg, const PeerT* __restrict__ peer,
                                          int64_t rows_local, float4* __restrict__ bo4, int64_t T) {
    constexpr int64_t N4 = N / 4;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N4) return;
    const int64_t t = i / N4, d4 = i - t * N4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int32_t r = slot[t * KU + k];
        if (r < rows_local) {
            const float wk = w[t * KU + k];
            const float4 dm = Dm4[(int64_t) r * N4 + d4];
            s0 = fmaf(wk, dm.x, s0);
            s1 = fmaf(wk, dm.y, s1);
            s2 = fmaf(wk, dm.z, s2);
            s3 = fmaf(wk, dm.w, s3);
        }
    }
    float p0, p1, p2, p3;
    if constexpr (std::is_same_v<PeerT, uint16_t>) {
        const uint2 pv = reinterpret_cast<const uint2*>(peer)[i];
        p0 = __half2float(__ushort_as_half((uint16_t) (pv.x & 0xffffu)));
        p1 = __half2float(__ushort_as_half((uint16_t) (pv.x >> 16)));
        p2 = __half2float(__ushort_as_half((uint16_t) (pv.y & 0xffffu)));
        p3 = __half2float(__ushort_as_half((uint16_t) (pv.y >> 16)));
    } else {
        const float4 pv = reinterpret_cast<const float4*>(peer)[i];
        p0 = pv.x; p1 = pv.y; p2 = pv.z; p3 = pv.w;
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared4[i];
    bo4[i] = make_float4((s0 + p0) + sh.x * g, (s1 + p1) + sh.y * g,
                         (s2 + p2) + sh.z * g, (s3 + p3) + sh.w * g);
}

__global__ void __launch_bounds__(256, 4) peer_scatter_add4_kernel(float4* __restrict__ sum4, const float4* __restrict__ rows4,
                                         const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n) {
    constexpr int64_t N4 = N / 4;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * N4) return;
    const int64_t r = i / N4, d4 = i - r * N4;
    const int32_t p = pair[r];
    const float w = wk[p];
    float4* o = sum4 + (int64_t) (p / KU) * N4 + d4;
    const float4 cur = *o;
    const float4 rv = rows4[i];
    *o = make_float4(fmaf(w, rv.x, cur.x), fmaf(w, rv.y, cur.y),
                     fmaf(w, rv.z, cur.z), fmaf(w, rv.w, cur.w));
}

__global__ void __launch_bounds__(256, 4) peer_gather_add4_kernel(float4* __restrict__ sum4, const float4* __restrict__ rows4, int64_t r0,
                                        const float* __restrict__ wk, const int32_t* __restrict__ pair,
                                        const int32_t* __restrict__ tok, const int32_t* __restrict__ start,
                                        const int32_t* __restrict__ list) {
    constexpr int64_t N4 = N / 4;
    const int64_t d4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= N4) return;
    const int b = blockIdx.y;
    float4* o = sum4 + (int64_t) tok[b] * N4 + d4;
    float4 s = *o;
    const int i0 = start[b], i1 = start[b + 1];
    for (int i = i0; i < i1; ++i) {
        const int r = list[i];
        const float w = wk[pair[r]];
        const float4 rv = rows4[(r - r0) * N4 + d4];
        s.x = fmaf(w, rv.x, s.x);
        s.y = fmaf(w, rv.y, s.y);
        s.z = fmaf(w, rv.z, s.z);
        s.w = fmaf(w, rv.w, s.w);
    }
    *o = s;
}

__global__ void __launch_bounds__(256, 4) sums_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hf_sat(x[i]);
}

__global__ void __launch_bounds__(256, 4) sums_to_f16_f4_kernel(const float4* __restrict__ x4, uint2* __restrict__ y4, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = x4[i];
        const uint32_t h0 = hf_sat(v.x), h1 = hf_sat(v.y), h2 = hf_sat(v.z), h3 = hf_sat(v.w);
        y4[i] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
    }
}

__global__ void __launch_bounds__(256, 4) f16_to_f32_wide_kernel(float4* __restrict__ dst, const uint4* __restrict__ src, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // eight values
    if (i >= n8) return;
    const uint4 v = src[i];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), e = __half22float2(h[3]);
    dst[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    dst[2 * i + 1] = make_float4(c.x, c.y, e.x, e.y);
}
__global__ void __launch_bounds__(256, 4) f16_to_f32_scalar_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __half2float(__ushort_as_half(src[i]));
}
}  // namespace

void moe_combine_peer16(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream) {
    if (T <= 0 || !Dm || !slot || !w || !shared || !sg || !peer16 || !bo) return;
    if constexpr (N % 4 == 0) {
        if ((((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(peer16) & 7) == 0)) {
            moe_combine_peer_t4_kernel<uint16_t><<<blocks_for(T * (N / 4)), 256, 0, (GpuStream) stream>>>(
                reinterpret_cast<const float4*>(Dm), slot, w, reinterpret_cast<const float4*>(shared), sg, peer16,
                rows_local, reinterpret_cast<float4*>(bo), T);
            check("moe_combine_peer16");
            return;
        }
    }
    moe_combine_peer_t_kernel<uint16_t><<<blocks_for(T * N), 256, 0, (GpuStream) stream>>>(Dm, slot, w, shared, sg, peer16,
                                                                                           rows_local, bo, T);
    check("moe_combine_peer16");
}

void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    if (n_tok <= 0 || !sum || !rows || !wk || !pair || !tok || !start || !list) return;
    const bool vec4 = (N % 4 == 0) && (((reinterpret_cast<uintptr_t>(sum) | reinterpret_cast<uintptr_t>(rows)) & 15) == 0);
    for (int64_t off = 0; off < n_tok; off += 65535) {
        const unsigned chunk = (unsigned) std::min<int64_t>(65535, n_tok - off);
        if constexpr (N % 4 == 0) {
            if (vec4) {
                peer_gather_add4_kernel<<<dim3((unsigned) (((N / 4) + 255) / 256), chunk), 256, 0, (GpuStream) stream>>>(
                    reinterpret_cast<float4*>(sum), reinterpret_cast<const float4*>(rows), r0, wk, pair, tok + off, start + off, list);
                continue;
            }
        }
        peer_gather_add_kernel<<<dim3((unsigned) ((N + 255) / 256), chunk), 256, 0, (GpuStream) stream>>>(
            sum, rows, r0, wk, pair, tok + off, start + off, list);
    }
    check("peer_gather_add");
}

void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0 || !x || !y) return;
    const int64_t n4 = n >> 2;
    if (n4 > 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(y) & 7) == 0) {
        sums_to_f16_f4_kernel<<<blocks_capped(n4, 4096), 256, 0, (GpuStream) stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(y), n4);
        if (n & 3) sums_to_f16_kernel<<<1, 32, 0, (GpuStream) stream>>>(x + (n4 << 2), y + (n4 << 2), n & 3);
        check("sums_to_f16");
        return;
    }
    sums_to_f16_kernel<<<blocks_for(n), 256, 0, (GpuStream) stream>>>(x, y, n);
    check("sums_to_f16");
}

void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0 || !dst || !src) return;
    const int64_t n8 = n >> 3;
    if (n8 > 0 && ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) == 0) {
        f16_to_f32_wide_kernel<<<blocks_for(n8), 256, 0, (GpuStream) stream>>>(reinterpret_cast<float4*>(dst),
                                                                               reinterpret_cast<const uint4*>(src), n8);
        if (n & 7) f16_to_f32_scalar_kernel<<<1, 32, 0, (GpuStream) stream>>>(dst + (n8 << 3), src + (n8 << 3), n & 7);
    } else {
        f16_to_f32_scalar_kernel<<<blocks_for(n), 256, 0, (GpuStream) stream>>>(dst, src, n);
    }
    check("f16_to_f32_wide");
}

void moe_combine_peer(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream) {
    if (T <= 0 || !Dm || !slot || !w || !shared || !sg || !peer || !bo) return;
    if constexpr (N % 4 == 0) {
        if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) |
              reinterpret_cast<uintptr_t>(peer) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {
            moe_combine_peer_t4_kernel<float><<<blocks_for(T * (N / 4)), 256, 0, (GpuStream) stream>>>(
                reinterpret_cast<const float4*>(Dm), slot, w, reinterpret_cast<const float4*>(shared), sg, peer,
                rows_local, reinterpret_cast<float4*>(bo), T);
            check("moe_combine_peer");
            return;
        }
    }
    moe_combine_peer_t_kernel<float><<<blocks_for(T * N), 256, 0, (GpuStream) stream>>>(Dm, slot, w, shared, sg, peer,
                                                                                        rows_local, bo, T);
    check("moe_combine_peer");
}

void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream) {
    if (n <= 0 || !sum || !rows || !wk || !pair) return;
    if constexpr (N % 4 == 0) {
        if (((reinterpret_cast<uintptr_t>(sum) | reinterpret_cast<uintptr_t>(rows)) & 15) == 0) {
            peer_scatter_add4_kernel<<<blocks_for(n * (N / 4)), 256, 0, (GpuStream) stream>>>(
                reinterpret_cast<float4*>(sum), reinterpret_cast<const float4*>(rows), wk, pair, n);
            check("peer_scatter_add");
            return;
        }
    }
    peer_scatter_add_kernel<<<blocks_for(n * N), 256, 0, (GpuStream) stream>>>(sum, rows, wk, pair, n);
    check("peer_scatter_add");
}

void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
    if (T <= 0 || !Dm || !slot || !w || !shared || !sg || !bo) return;
#ifndef STRATA_W_NO_COMB
    if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {
        moe_combine4_kernel<<<blocks_for(T * (N / 4)), 256, 0, (GpuStream) stream>>>(
            Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
        check("moe_combine");
        return;
    }
#endif
    moe_combine_kernel<<<blocks_for(T * N), 256, 0, (GpuStream) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
    check("moe_combine");
}

#if defined(__HIPCC__) && defined(__linux__)
void moe_scatter_device_weights(const float* Dm, const int32_t* tok, const int32_t* off,
                                const int32_t* ordered, const float* weights, int64_t n_u,
                                float* acc, void* stream) {
    if (n_u <= 0 || !Dm || !tok || !off || !ordered || !weights || !acc) return;
    moe_scatter_device_weights_kernel<<<(unsigned) n_u, 256, 0, (GpuStream) stream>>>(
        reinterpret_cast<const float4*>(Dm), tok, off, ordered, weights, reinterpret_cast<float4*>(acc));
    check("moe_scatter_device_weights");
}

bool moe_metadata_gfx1101() {
    static strata::core::PerDeviceFlag<> able;
    int dev = 0;
    return hipGetDevice(&dev) == hipSuccess && able.get(dev, [](int d) {
        hipDeviceProp_t p{};
        return hipGetDeviceProperties(&p, d) == hipSuccess && p.warpSize == 32 &&
               strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101");
    });
}

int moe_combine_reuse(const char* flag, const void* Dm, const int32_t* slot, const float* w,
                      const float* shared, const float* sg, float* bo, int64_t T, void* stream, bool dm16) {
    const int mode = moe_metadata_mode(flag);
#if defined(STRATA_W_NO_COMB)
    if (!dm16) return -1;
#endif
    if (mode < 0 || !Dm || !slot || !w || !shared || !sg || !bo) return -1;
    const auto ptr_bits = reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) |
                          reinterpret_cast<uintptr_t>(bo);
    if (!moe_combine_reuse_eligible(T, N, KU, moe_metadata_gfx1101(), (ptr_bits & 15) == 0, false, false))
        return -1;
    if (mode == 0) return 0;
    const GpuStream s = (GpuStream) stream;
    const auto* sh = reinterpret_cast<const float4*>(shared);
    auto* out = reinterpret_cast<float4*>(bo);
    if (dm16)
        moe_combine_reuse_kernel<true><<<(unsigned) T, 256, 0, s>>>(Dm, slot, w, sh, sg, out);
    else
        moe_combine_reuse_kernel<false><<<(unsigned) T, 256, 0, s>>>(Dm, slot, w, sh, sg, out);
    check("moe_combine_reuse");
    return 1;
}
#endif

void moe_combine16(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T,
                   void* stream) {
    if (T <= 0 || !Dm16 || !slot || !w || !shared || !sg || !bo) return;
    if (((reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) != 0) {
        std::fprintf(stderr, "strata prefill: moe_combine16 requires 16-byte aligned shared and bo buffers\n");
        std::exit(1);
    }
#if 0 && defined(__HIPCC__) && defined(__linux__)
    if (strata::prefill::tail_vec4::pf_tail_vec4_enabled()) {
        const unsigned grid_v4 = (unsigned) ((T * (N / 4) + 255) / 256);
        strata::prefill::tail_vec4::moe_combine16_vec4_kernel<<<grid_v4, 256, 0, (GpuStream) stream>>>(
            reinterpret_cast<const _Float16*>(Dm16), slot, w, shared, sg, bo, T, N);
        check("moe_combine16_vec4");
        return;
    }
#endif
    moe_combine16_kernel<<<blocks_for(T * (N / 4)), 256, 0, (GpuStream) stream>>>(
        Dm16, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T);
    check("moe_combine16");
}

void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0 || !shared || !sg || !acc) return;
    moe_shared_init_kernel<<<blocks_for(T * N), 256, 0, (GpuStream) stream>>>(shared, sg, acc, T);
    check("moe_shared_init");
}

void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream) {
    if (n_u <= 0 || !Dm || !u_tok || !u_off || !u_rows || !u_w || !acc) return;
    const dim3 grid((unsigned) n_u, (unsigned) ((N + 255) / 256));
    moe_scatter_add_kernel<<<grid, 256, 0, (GpuStream) stream>>>(Dm, u_tok, u_off, u_rows, u_w, acc);
    check("moe_scatter_add");
}

void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0 || cols <= 0 || !x || !w) return;
    if (ld < cols || !strata::kernels::positive_product(rows, ld))
        strata::core::exit_device_error("prefill rms_rows", "invalid row stride or size overflow");
    rms_rows_kernel<<<blocks_for(rows, 1), 256, 0, (GpuStream) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
void draft_rows_f16(const float* emb, const float* residual, const float* we, const float* wh,
                    uint16_t* en16, uint16_t* hn16, int64_t rows, float eps, void* stream) {
    if (rows <= 0 || !emb || !residual || !we || !wh || !en16 || !hn16) return;
    draft_rows_f16_kernel<<<dim3((unsigned) rows, 2), 256, 0, (GpuStream) stream>>>(
        emb, residual, we, wh, en16, hn16, 2048, 8192, eps);
    check("draft_rows_f16");
}
#endif

void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    if (T <= 0 || heads <= 0 || !x) return;
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const int64_t packed = strata::kernels::positive_product(heads, dim);
    if (dim < 64 || !packed || ld < packed || !strata::kernels::positive_product(T, ld) ||
        heads > INT32_MAX || pos0 < 0 || pos0 > INT32_MAX || T - 1 > INT32_MAX - pos0)
        strata::core::exit_device_error("prefill rope", "invalid rotary geometry or position overflow");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    const auto* mtab = strata::kernels::mrope_table();
    const int64_t cap = INT32_MAX / heads;
    for (int64_t off = 0; off < T;) {
        const int64_t chunk = T - off < cap ? T - off : cap;
        const unsigned blocks = unsigned(chunk * heads);
        if (rt.cos != nullptr)
            rope_kernel<true><<<blocks, 32, 0, (GpuStream) stream>>>(
                x + off * ld, heads, dim, ld, pos0 + off, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt);
        else
            rope_kernel<false><<<blocks, 32, 0, (GpuStream) stream>>>(
                x + off * ld, heads, dim, ld, pos0 + off, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt);
        check("rope");
        off += chunk;
    }
}

#if defined(__HIPCC__) && defined(__linux__)
static bool qsa_pair_reload_gfx1101() {
    if (!pf_env_qsa_pair_reload()) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    static std::atomic<int> capable[64]{};
    int v = capable[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101") ? 1 : -1;
        capable[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
#endif

#if defined(__HIPCC__) && defined(__linux__)
bool enqueue_qsa_rope_chunk(QsaRopePair* out, int64_t pos0, int64_t rows,
                          const strata::kernels::RopeScaling& scaling, void* stream) {
    if (!out || reinterpret_cast<uintptr_t>(out) % alignof(QsaRopePair) ||
        !qsa_rope_chunk_fits(pos0, rows) || strata::kernels::rope_scaling_invalid(scaling) ||
        strata::kernels::mrope_table() || strata::kernels::rope_table_for(scaling).cos) return false;
    const auto k = scaling.kernel_args(64);
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    qsa_rope_chunk_kernel<<<blocks_for(rows * kQsaRopePairs, 128), 128, 0, (GpuStream) stream>>>(out, rows, pos0, theta_scale, k);
    check("QSA RoPE chunk angles");
    return true;
}
#endif

QsaRopeRowsPath rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const strata::kernels::RopeScaling& scaling,
                   void* stream, QsaRopeChunk shared_angles) {
    if (T <= 0 || heads <= 0 || !in || !out || !w) return QsaRopeRowsPath::None;
    if (dim < 64 || dim > 256) {
        std::fprintf(stderr, "prefill rms_rope_rows: dim %lld is outside 64..256\n", (long long) dim);
        std::exit(1);
    }
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
#if defined(__HIPCC__) && defined(__linux__)
    if (const auto* angles = shared_angles.at(pos0, T);
        angles && rt.cos == nullptr && strata::kernels::mrope_table() == nullptr) {
        rms_rope_rows_kernel<false, false, true><<<(unsigned) (T * heads), 256, 0, (GpuStream) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, nullptr, rt, angles);
        check("rms_rope_rows shared angles");
        return QsaRopeRowsPath::SharedAngles;
    }
    if (rt.cos == nullptr && strata::kernels::mrope_table() == nullptr && qsa_pair_reload_gfx1101() &&
        qsa_pair_reload_layout(reinterpret_cast<uintptr_t>(in), reinterpret_cast<uintptr_t>(out),
                               T, heads, in_ts, in_hs, out_ts, dim)) {
        rms_rope_rows_kernel<false, true><<<(unsigned) (T * heads), 256, 0, (GpuStream) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, nullptr, rt);
        check("rms_rope_rows pair reload");
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata prefill: gfx1101 QSA RMS/RoPE pair reload\n");
        return QsaRopeRowsPath::PairReload;
    }
#else
    (void) shared_angles;
#endif
    if (rt.cos != nullptr)
        rms_rope_rows_kernel<true><<<(unsigned) (T * heads), 256, 0, (GpuStream) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    else
        rms_rope_rows_kernel<false><<<(unsigned) (T * heads), 256, 0, (GpuStream) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    check("rms_rope_rows");
    return QsaRopeRowsPath::Staged;
}

void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    if (T <= 0 || !q_full || !q) return;
    split_q_kernel<<<blocks_for(CompiledQsaLegacy::elements(T)), 256, 0, (GpuStream) stream>>>(q_full, q, T);
    check("split_q");
}

void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    if (T <= 0 || !attn || !q_full || !out16) return;
    gate_attn_kernel<<<blocks_for(CompiledQsaLegacy::elements(T)), 256, 0, (GpuStream) stream>>>(attn, q_full, out16, T,
                                                                                 ld16 > 0 ? ld16 : CompiledQsaLegacy::width);
    check("gate_attn");
}

}  // namespace strata::prefill
