// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_merge_owner.hpp"
#include "strata/kernels/qsa_page_candidates.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"
#include "strata/kernels/mtp_attn_live_chunks.hpp"
#include "strata/kernels/qsa_photon_hip_wave32.hpp"
#if defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include "../../common/env_util.hpp"
#include <cstring>
#include <type_traits>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#include "strata/core/rdna3_gfx1101_v0238_adapt.hpp"

namespace {
inline bool w5_prefer_wide_decode_gfx1101(int64_t n_q) noexcept {
    return ::strata::gfx1101::ext_wave5::rdna3_fa_prefer_wmma(
        /*dkq=*/256, static_cast<int>(n_q),
        ::strata::core::kCompiledGeometry.n_head / ::strata::core::kCompiledGeometry.n_head_kv,
        /*gqa_opt=*/true, /*has_mask=*/false);
}

inline uint64_t w5_pool_tag_hash(const ::strata::kernels::QsaAttnPools& p) noexcept {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.page_table)) ^
           (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.k_q)) << 1) ^
           (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.v_q4)) << 2);
}

inline bool w5_lmq4_runtime_ok() noexcept {
    static const bool ok = [] {
        const ::strata::gfx1101::ext_wave5::LmqCubic<4> lmq{};
        const float lo = lmq.decode(0);
        const float hi = lmq.decode(15);
        return (lo < 0.0f && hi > 0.0f) &&
               (::strata::gfx1101::ext_wave5::kv_midpoint_quant(0.0f, 4) == 8);
    }();
    return ok;
}
}  // namespace

namespace strata::kernels {
namespace {

// Wave s11p68: delegate to strata::src_common::{env_starts1, env_eq1} (preserves exact semantics).
inline bool env_eq1(const char* name) {
    return ::strata::src_common::env_starts1(name);
}
inline bool env_is_1(const char* name) {
    return ::strata::src_common::env_eq1(name);
}
inline bool env_parse_nonzero(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return end != v && parsed != 0;
}
inline int env_parse_tristate(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return -1;
    return env_parse_nonzero(v) ? 1 : 0;
}
#if defined(STRATA_HIP_GFX906)
inline bool query_swizzle_env() {
    return env_eq1("STRATA_GFX906_ATTN_QUERY_SWIZZLE");
}
#endif

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "qsa_decode_attn RDNA3/RDNA4 path requires Wave32");
#endif

#if defined(__gfx1101__) || STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12
#define STRATA_QSA_ATTN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_QSA_ATTN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif


#include "qsa_decode_attn_kernels.cuh"

#if !defined(STRATA_HIP_GFX906)
int attn_v3_env() {
    const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_V3");
        return (v && v[0] != '\0') ? (v[0] == '0' ? 0 : 1) : -1;
    }();
    return env;
}
bool attn_v3_on() {
    const int env = attn_v3_env();
    if (env >= 0) return env == 1;
#if defined(__HIPCC__)
    return false;   // opt-in via STRATA_ATTN_V3=1 on Wave32 HIP (v0.2.37 #9519)
#else
    static std::atomic<int> per_dev[64]{};   // by device ordinal: 0 unknown, 1 yes, -1 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int st = per_dev[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        st = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
        per_dev[dev].store(st, std::memory_order_release);
    }
    return st > 0;
#endif
}
#endif

__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(HD, 4) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    const int lane = d & 31;
    float M = -FLT_MAX;
    for (int c = lane; c < n_chunks; c += 32) {
        M = fmaxf(M, __ldg(part_m + ((size_t) kvh * (size_t) n_chunks + (size_t) c) * G + hl));
    }
    M = warp_max(M);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const size_t slot = (size_t) kvh * (size_t) n_chunks + (size_t) c;
        const float m = __ldg(part_m + slot * G + hl);
        if (m == -FLT_MAX || !isfinite(m)) continue;
        const float w = safe_expf_fast(m - M);
        L = fmaf(__ldg(part_l + slot * G + hl), w, L);
        acc = fmaf(__ldg(part_acc + (slot * G + hl) * HD + d), w, acc);
    }
    attn[(size_t) h * HD + d] = (L > 0.0f && isfinite(L) && isfinite(acc)) ? (acc / L) : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
// The HIP host stub and device code must instantiate the same template.
// R29: 64-thread (2 Wave32) float4 batched merge + Wave32 DPP max + cooperative weight precompute.
constexpr int kMergeThreads = HD / 4;
static_assert(HD % 4 == 0 && kMergeThreads == 64, "attn_merge_v2_kernel expects HD == 256 (64 threads)");
#if defined(__HIP_PLATFORM_AMD__)
constexpr int kMergeU = 4;              // 4 x float4 = 64B/thread in flight
#else
constexpr int kMergeU = 8;
#endif

template <int U, bool OWNER = false>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(kMergeThreads, 8)
attn_merge_v2_kernel(const float* __restrict__ part_acc,
                     const float* __restrict__ part_m,
                     const float* __restrict__ part_l, int n_chunks,
                     const int32_t* __restrict__ steps,
                     float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn     += (size_t) blockIdx.y * (size_t) gridDim.x * HD;

    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = (width > 0 && n_chunks > 0) ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const bool owner = OWNER && qsa_merge_owner_active(n_act);
    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int t = threadIdx.x;          // 0..63 (float4 index in [0..HD/4))
    const int lane = t & 31, warp = t >> 5;
    constexpr int kHd4 = HD / 4;

    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float4* pa4 = reinterpret_cast<const float4*>(part_acc + base * HD) + t;

    __shared__ alignas(16) float sm_w[kMergeThreads];
    __shared__ alignas(16) float sm_l[kMergeThreads];
    __shared__ alignas(16) float sm_wave[2];
    static_assert(sizeof(sm_w) + sizeof(sm_l) + sizeof(sm_wave) <= kGfx1101MaxLdsBytes,
                  "attn_merge_v2_kernel LDS exceeds gfx1101 64 KB/CU");

    // Phase 1: cooperative max (Wave32 DPP max + 2-float LDS combine); cache tile-0 part_m in VGPR.
    const float m_t0 = (t < n_act) ? __ldg(pm + (size_t) t * G) : -FLT_MAX;
    float m_loc = m_t0;
    for (int c = t + kMergeThreads; c < n_act; c += kMergeThreads) {
        m_loc = fmaxf(m_loc, __ldg(pm + (size_t) c * G));
    }
    m_loc = strata::core::wave32_reduce_max_f32(m_loc);
    if (lane == 0) sm_wave[warp] = m_loc;
    STRATA_HIP_LDS_BARRIER();
    const float M = fmaxf(sm_wave[0], sm_wave[1]);

    // Phase 2: tiled cooperative weight precompute (64 chunks/tile) + batched float4 accumulation.
    float L = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c0 = 0; c0 < n_act; c0 += kMergeThreads) {
        const int tile_n = min(kMergeThreads, n_act - c0);
        if (t < tile_n) {
            const int c = c0 + t;
            const float mc = (c0 == 0) ? m_t0 : __ldg(pm + (size_t) c * G);
            const bool live = !(mc == -FLT_MAX) && isfinite(mc);
            sm_w[t] = live ? safe_expf_fast(mc - M) : -1.0f;
            sm_l[t] = live ? __ldg(pl + (size_t) c * G) : 0.0f;
        }
        STRATA_HIP_LDS_BARRIER();

        const int k_full = tile_n - (tile_n % U);
        for (int k = 0; k < k_full; k += U) {
            float4 aa[U];
            float ww[U], ll[U];
            if constexpr (U % 4 == 0) {
#pragma unroll
                for (int q4 = 0; q4 < U / 4; ++q4) {
                    const float4 w4 = *reinterpret_cast<const float4*>(&sm_w[k + 4 * q4]);
                    ww[4 * q4 + 0] = w4.x; ww[4 * q4 + 1] = w4.y;
                    ww[4 * q4 + 2] = w4.z; ww[4 * q4 + 3] = w4.w;
                    if (!owner) {
                        const float4 l4 = *reinterpret_cast<const float4*>(&sm_l[k + 4 * q4]);
                        ll[4 * q4 + 0] = l4.x; ll[4 * q4 + 1] = l4.y;
                        ll[4 * q4 + 2] = l4.z; ll[4 * q4 + 3] = l4.w;
                    }
                }
#pragma unroll
                for (int u = 0; u < U; ++u) aa[u] = __ldg(pa4 + (size_t) (c0 + k + u) * G * kHd4);
            } else {
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    ww[u] = sm_w[k + u];
                    if (!owner) ll[u] = sm_l[k + u];
                    aa[u] = __ldg(pa4 + (size_t) (c0 + k + u) * G * kHd4);
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const bool live = (ww[u] >= 0.0f);
                if (!owner && live) L = fmaf(ll[u], ww[u], L);
                acc.x = live ? fmaf(aa[u].x, ww[u], acc.x) : acc.x;
                acc.y = live ? fmaf(aa[u].y, ww[u], acc.y) : acc.y;
                acc.z = live ? fmaf(aa[u].z, ww[u], acc.z) : acc.z;
                acc.w = live ? fmaf(aa[u].w, ww[u], acc.w) : acc.w;
            }
        }
        for (int k = k_full; k < tile_n; ++k) {
            const float w = sm_w[k];
            if (w >= 0.0f) {
                const float4 a = __ldg(pa4 + (size_t) (c0 + k) * G * kHd4);
                if (!owner) L = fmaf(sm_l[k], w, L);
                acc.x = fmaf(a.x, w, acc.x);
                acc.y = fmaf(a.y, w, acc.y);
                acc.z = fmaf(a.z, w, acc.z);
                acc.w = fmaf(a.w, w, acc.w);
            }
        }
        if (owner && lane == 0) L = qsa_merge_owner_fold(L, sm_l, sm_w, tile_n);
        if (c0 + kMergeThreads < n_act) STRATA_HIP_LDS_BARRIER();
    }

    if (owner) L = wave32_broadcast_lane0_f32(L);
    const bool ok = (L > 0.0f && isfinite(L));
    const float inv_l = ok ? (1.0f / L) : 0.0f;
    const float4 out = ok ? make_float4(isfinite(acc.x) ? acc.x * inv_l : 0.0f,
                                        isfinite(acc.y) ? acc.y * inv_l : 0.0f,
                                        isfinite(acc.z) ? acc.z * inv_l : 0.0f,
                                        isfinite(acc.w) ? acc.w * inv_l : 0.0f)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    reinterpret_cast<float4*>(attn + (size_t) h * HD)[t] = out;
}


#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Lock-free per-device cache avoids
// repeated hipGetDeviceProperties calls across threads and device switches.
bool query_swizzle_gfx906_device() {
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= 64) {
        (void) hipGetLastError();
        return false;
    }
    int st = per_dev[device].load(std::memory_order_acquire);
    if (st == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        st = (gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64) ? 2 : 1;
        per_dev[device].store(st, std::memory_order_release);
    }
    return st == 2;
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    const char* v_daily = std::getenv("STRATA_ATTN_DAILY");
    const int env = (v_daily == nullptr) ? -1 : ((v_daily[0] == '1' && v_daily[1] == '\0') ? 1 : 0);
    if (env >= 0) return env != 0;
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int st = per_dev[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        st = ok && strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) ? 2 : 1;
        per_dev[dev].store(st, std::memory_order_release);
    }
    return st == 2;
#endif
}

#if defined(__HIPCC__)
// Lock-free per-device HIP capability bitmask: calls hipGetDeviceProperties at most once per device across all helpers.
// bits: initialized, gfx103x, RDNA3/4 Wave32, PHOTON Wave32 supported, gfx1101 Wave32.
static inline uint32_t qsa_hip_dev_caps() {
    static std::atomic<uint32_t> caps[64]{};
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void) hipGetLastError();
        return 0u;
    }
    uint32_t v = caps[dev].load(std::memory_order_acquire);
    if ((v & 1u) == 0u) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            (void) hipGetLastError();
            return 0u;
        }
        v = 1u;
        if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) v |= 2u;
        if (prop.warpSize == 32 &&
            (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 || std::strncmp(prop.gcnArchName, "gfx12", 5) == 0)) {
            v |= 4u;
            if (::strata::core::rdna3_v0238::is_gfx1101_arch(prop.gcnArchName)) v |= 16u;
        }
#if !defined(STRATA_HIP_GFX906)
        const photon_hip::QsaPhotonHipConfig probe = photon_hip::resolve_qsa_photon_hip_config(
            /*cli_flag=*/false,
            strata::core::kQsaPhotonDefaultAlpha,
            strata::core::kQsaPhotonDefaultTopK,
            /*env_override=*/"1",
            prop.gcnArchName,
            prop.warpSize,
            photon_hip::kPhotonSplits,
            /*fp16_atoms=*/true);
        if (probe.enabled) v |= 8u;
#endif
        caps[dev].store(v, std::memory_order_release);
    }
    return v;
}
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    const char* e_pre75 = std::getenv("STRATA_ATTN_PRE75");
    const int env = (e_pre75 == nullptr) ? -1 : (e_pre75[0] == '0' ? 0 : (e_pre75[0] == '1' ? 1 : -1));
    if (env == 0) return false;
#if defined(__HIPCC__)
    if (env == 1) return true;
    return (qsa_hip_dev_caps() & 2u) != 0u;
#elif !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
    if (daily_attn()) return true;
    static std::atomic<int> per_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int st = per_dev[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        st = 10 * major + minor;
        per_dev[dev].store(st, std::memory_order_release);
    }
    return st < 75;
#endif
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
static inline bool rdna3_dpp_attn() {
    const char* e = std::getenv("STRATA_ATTN_RDNA3_DPP");
    const bool yes = (e != nullptr && e[0] == '1' && e[1] == '\0') && ((qsa_hip_dev_caps() & 4u) != 0u);
    static std::atomic<bool> logged{false};
    if (yes && !logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata qsa attn: RDNA3 Wave32 DPP NC=4 kernel active (STRATA_ATTN_RDNA3_DPP=1, bitwise)\n");
    }
    return yes;
}
#include "qsa_hip_chunk_dispatch.cuh"
#else
static inline bool rdna3_dpp_attn() { return false; }
#define STRATA_ATTN_CHUNK_SEL_NT(M, PRE, NT, DPP) ((PRE) ? attn_chunk_kernel_pre75<M, 2, false, NT> : attn_chunk_kernel<M, false, false, false, NT>)
#endif
#define STRATA_ATTN_CHUNK_SEL(M, PRE, NT, DPP) ((NT) ? STRATA_ATTN_CHUNK_SEL_NT(M, PRE, true, DPP) : STRATA_ATTN_CHUNK_SEL_NT(M, PRE, false, DPP))
#define STRATA_ATTN_CHUNK(M, NT) STRATA_ATTN_CHUNK_SEL(M, pre75_attn(), NT, rdna3_dpp_attn())
#else
static inline bool rdna3_dpp_attn() { return false; }
#define STRATA_ATTN_CHUNK_SEL(M, PRE, NT, DPP) ((NT) ? attn_chunk_kernel<M, false, false, false, true> : attn_chunk_kernel<M, false, false, false, false>)
#define STRATA_ATTN_CHUNK(M, NT) STRATA_ATTN_CHUNK_SEL(M, false, NT, false)
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT.
bool pre75_slots_on() {
    const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
    if (v != nullptr) return env_parse_nonzero(v);
    return env_parse_tristate("STRATA_BATCH_QSA_STREAM_OPT") == 1;
}
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    return env_eq1("STRATA_ATTN_LANECELL");
}

// Opt-in (default OFF, ΔKLD=0.0 when off): 4-bit Gaussian Lloyd-Max V for K8+TQ4(V) (KV_MODE == 4).
bool kv_v_tq4_enabled() {
    return env_is_1("STRATA_KV_V_TQ4");
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V, 4 int8 K with TQ4 (4-bit Gaussian Lloyd-Max) V
int attn_kv_mode_with_tq4(const QsaAttnPools& p, bool tq4) {
    if (p.k_q4 != nullptr) return 2;
    if (p.k_q != nullptr && p.v_q4 != nullptr) return tq4 ? 4 : 3;
    return p.k_q != nullptr ? 1 : 0;
}
int attn_kv_mode(const QsaAttnPools& p) {
    if (p.k_q4 != nullptr) return 2;
    if (p.k_q != nullptr && p.v_q4 != nullptr) return kv_v_tq4_enabled() ? 4 : 3;
    return p.k_q != nullptr ? 1 : 0;
}
// Kernel specialization mode: promotes FP8 E4M3 pools in mode 1 to kKvModeFp8 so INT8/K8V4 stay FP8-free.
int attn_kernel_mode_with_tq4(const QsaAttnPools& p, bool tq4) {
    const int m = attn_kv_mode_with_tq4(p, tq4);
#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (p.fp8 && (qsa_hip_dev_caps() & 16u) != 0u) {
        std::fprintf(stderr, "qsa_decode_attn: FP8 KV is strictly forbidden on gfx1101\n");
        std::exit(1);
    }
#endif
    if (p.fp8) {
        if (m == 1) return kKvModeFp8;
        if (m == 3 || m == 4) {
            std::fprintf(stderr, "qsa_decode_attn: invalid KV format (k8v4/k8tq4 with FP8)\n");
            std::exit(1);
        }
    }
#endif
    return m;
}
int attn_kernel_mode(const QsaAttnPools& p) {
    return attn_kernel_mode_with_tq4(p, kv_v_tq4_enabled());
}

// Dynamic STRATA_UNIVERSAL_KV_MALL_HINT (default OFF): returns true to stream cold KV pools via
// non-temporal loads only when the active KV working set exceeds the 52 MiB MALL safe cap.
inline bool attn_nt_kv_stream(int kv_mode, int64_t n_q, int64_t cap, const QsaShapes& s) noexcept {
    uint64_t bytes_per_cell = 0u;
    if (kv_mode == 0) {
        bytes_per_cell = static_cast<uint64_t>(HD) * 4ULL;  // FP16 K + FP16 V
    } else if (kv_mode == 1 || kv_mode == kKvModeFp8) {
        bytes_per_cell = 2ULL * (static_cast<uint64_t>(HD) + static_cast<uint64_t>(HD / KV_Q8_GROUP) * 2ULL);
    } else if (kv_mode == 2) {
        bytes_per_cell = 2ULL * static_cast<uint64_t>(HD / QK4_0) * sizeof(block_q4_0);
    } else {
        bytes_per_cell = (static_cast<uint64_t>(HD) + static_cast<uint64_t>(HD / KV_Q8_GROUP) * 2ULL) +
                         static_cast<uint64_t>(HD / QK4_0) * sizeof(block_q4_0);
    }
    const uint64_t active_bytes = estimate_kv_working_set_bytes(n_q, cap, s.n_head_kv, bytes_per_cell);
    return kv_mall_stream_nt(active_bytes);
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    const int env = env_parse_tristate("STRATA_ATTN_MERGE_V2");
    if (env >= 0) return env;
#if defined(__HIPCC__)
    return (qsa_hip_dev_caps() & 4u) != 0u ? 1 : 0;   // default ON for RDNA3/4 Wave32 (gfx11/gfx12)
#else
    return daily_attn() ? 1 : 0;
#endif
}

// Wave U6: strictly opt-in (default OFF, Delta-KLD=0.0 when unset/0) ROCm HIP Wave32 PHOTON-Hopfield
// residual hook (`STRATA_QSA_PHOTON_HIP=1`, see include/strata/kernels/qsa_photon_hip_wave32.hpp).
photon_hip::QsaPhotonHipConfig qsa_photon_hip_runtime_config() {
    if (!photon_hip::qsa_photon_hip_env_enabled()) {
        return photon_hip::QsaPhotonHipConfig{};
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if ((qsa_hip_dev_caps() & 8u) == 0u) {
        return photon_hip::QsaPhotonHipConfig{};
    }
    static const photon_hip::QsaPhotonHipConfig kEnabledCfg = photon_hip::resolve_qsa_photon_hip_config(
        /*cli_flag=*/false,
        strata::core::kQsaPhotonDefaultAlpha,
        strata::core::kQsaPhotonDefaultTopK,
        /*env_override=*/"1",
        strata::common::kTargetGpuArch,
        photon_hip::kWave32Size,
        photon_hip::kPhotonSplits,
        /*fp16_atoms=*/true);
    return kEnabledCfg;
#else
    return photon_hip::QsaPhotonHipConfig{};
#endif
}

// Opt-in HIP Wave32 PHOTON-Hopfield merge hook. When `STRATA_QSA_PHOTON_HIP` is unset/0 (default),
// returns false immediately with zero side effects so stock QSA decode attention runs 100% unchanged.
// When enabled on a verified RDNA3/4 Wave32 device and non-null Hopfield residual split buffers are
// supplied, dispatches `photon_hip::qsa_photon_merge_wave32_kernel`; until `QsaAttnPools` carries
// persistent Hopfield atom banks, logs the armed Wave32 hook once and falls through to stock merge.
bool maybe_launch_photon_hip_wave32_merge(const float* part_acc, const float* part_m, const float* part_l,
                                          int n_chunks, long long scratch_stride, const float* photon_acc,
                                          const float* photon_m, const float* photon_l, int n_photon_splits,
                                          float* attn, unsigned n_head, unsigned n_q, cudaStream_t st) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const photon_hip::QsaPhotonHipConfig cfg = qsa_photon_hip_runtime_config();
    if (!cfg.enabled) {
        return false;
    }
    static const photon_hip::PhotonHipLdsPlan kLdsPlan =
        photon_hip::compute_photon_hip_lds_plan(HD, G);
    static thread_local bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr,
                     "strata qsa attn: PHOTON HIP Wave32 hook armed (STRATA_QSA_PHOTON_HIP=1, "
                     "splits=%d, alpha=%.2f, lds_max=%uB, wg_per_cu>=%u, atom_banks=%s)\n",
                     cfg.splits, cfg.alpha, kLdsPlan.max_kernel_bytes(), kLdsPlan.min_workgroups_per_cu(),
                     (photon_acc && photon_m && photon_l && n_photon_splits > 0) ? "attached" : "pending");
    }
    if (!kLdsPlan.fits_32k_budget() || !photon_acc || !photon_m || !photon_l ||
        n_photon_splits <= 0 || n_chunks <= 0 || n_head == 0u || n_q == 0u) {
        return false;
    }
    const dim3 grid(n_head, n_q, 1u);
    photon_hip::qsa_photon_merge_wave32_kernel<<<grid, photon_hip::kPhotonWorkgroupThreads, 0, st>>>(
        part_acc, part_m, part_l, n_chunks, photon_acc, photon_m, photon_l, n_photon_splits,
        attn, static_cast<int>(n_head), HD, scratch_stride, G);
    return true;
#else
    (void) part_acc; (void) part_m; (void) part_l; (void) n_chunks; (void) scratch_stride;
    (void) photon_acc; (void) photon_m; (void) photon_l; (void) n_photon_splits;
    (void) attn; (void) n_head; (void) n_q; (void) st;
    return false;
#endif
}

struct AttnScratchLayout {
    int n_chunks;
    long long stride;
    float* part_acc;
    float* part_m;
    float* part_l;
    float scale;
};

constexpr float kAttnScale = 0.0625f;  // exact 1.0f / sqrtf(256.0f)
static_assert(HD == 256, "kAttnScale assumes HD == 256 (1/sqrt(256) == 0.0625f)");

AttnScratchLayout make_scratch_layout(int64_t cap, const QsaShapes& s, float* scratch, bool batched = true) {
    const int64_t n_chunks64 = (cap - 1) / CHUNK + 1;
    const int n_chunks = (int) n_chunks64;
    const size_t n_ch_heads = (size_t) n_chunks64 * (size_t) s.n_head;
    float* pm = scratch + n_ch_heads * (size_t) HD;
    return {n_chunks, batched ? (long long) qsa_decode_attn_scratch_floats(cap, s) : 0LL,
            scratch, pm, pm + n_ch_heads, kAttnScale};
}

void check_attn_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <bool AllowFp8 = true, typename Fn>
void dispatch_kv_mode(int kv_mode, Fn&& fn) {
    switch (kv_mode) {
#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
        case kKvModeFp8:
            if constexpr (AllowFp8) fn(std::integral_constant<int, kKvModeFp8>{});
            break;
#endif
        case 4: fn(std::integral_constant<int, 4>{}); break;
        case 3: fn(std::integral_constant<int, 3>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        case 1: fn(std::integral_constant<int, 1>{}); break;
        default: fn(std::integral_constant<int, 0>{}); break;
    }
}

#if defined(__HIPCC__) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
inline bool qsa_attn_gfx1101() {
    return (qsa_hip_dev_caps() & 16u) != 0u;
}
#endif

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st,
                  bool allow_photon = true) {
    if (n_head == 0u || n_q == 0u || n_chunks <= 0) return;
    if (allow_photon && maybe_launch_photon_hip_wave32_merge(part_acc, part_m, part_l, n_chunks, stride, nullptr,
                                                             nullptr, nullptr, 0, attn, n_head, n_q, st)) {
        return;
    }
#if defined(__HIPCC__) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    const int s_observe = [] {
        const char* opt = std::getenv("STRATA_QSA_MERGE_OWNER");
        return opt && (opt[0] == '0' || opt[0] == '1') && !opt[1] ? opt[0] - '0' : -1;
    }();
    const int observe = (v2 == 1) ? s_observe : -1;
    const bool use = n_q == 1 && n_head == 16 && G == 8 && qsa_merge_owner_active(n_chunks) &&
                     (v2 == 2 || observe >= 0) && qsa_attn_gfx1101();
    if (use && observe >= 0) {
        static thread_local bool reported[2]{};
        if (!reported[observe]) {
            std::fprintf(stderr, "strata qsa decode: merge owner mode=%d rows=1 heads=16 cap_chunks=%d min_live_chunks=%d\n",
                         observe, n_chunks, kQsaMergeOwnerMinChunks);
            reported[observe] = true;
        }
    }
    if (use && (v2 == 2 || observe == 1)) {
        attn_merge_v2_kernel<kMergeU, true><<<dim3(n_head, n_q), kMergeThreads, 0, st>>>(part_acc, part_m, part_l, n_chunks,
                                                                                       steps, attn, stride);
        return;
    }
#endif
    if (v2)
        attn_merge_v2_kernel<kMergeU><<<dim3(n_head, n_q), kMergeThreads, 0, st>>>(part_acc, part_m, part_l, n_chunks,
                                                                                   steps, attn, stride);
    else
        attn_merge_kernel<<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride);
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    const int kv_mode = attn_kernel_mode(pools);
    const AttnScratchLayout L = make_scratch_layout(cap, s, scratch, /*batched=*/true);
    const dim3 grid((unsigned) L.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    const bool nt_kv = (kernel < 0) && attn_nt_kv_stream(kv_mode, n_q, cap, s);
#if defined(__HIPCC__) && defined(STRATA_ATTN_PRE75_BUILT)
    const bool use_rdna3_dpp = qsa_use_rdna3_dpp(kernel);
#else
    constexpr bool use_rdna3_dpp = false;
#define STRATA_ATTN_LANE_SEL(M, NT) ((NT) ? attn_chunk_kernel<M, true, false, false, true> : attn_chunk_kernel<M, true>)
#endif
    const bool lane_cell = kernel < 0 && !use_rdna3_dpp && kv_mode != kKvModeFp8 && lane_cell_attn();
#if defined(STRATA_HIP_GFX906)
    const bool use_query_swizzle = kernel < 0 && !lane_cell && kv_mode == 1 && query_swizzle_env() &&
                                   query_swizzle_gfx906_device();
    static thread_local bool query_swizzle_said = false;
    if (!query_swizzle_said && std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const bool gfx1101_dev = (qsa_hip_dev_caps() & 16u) != 0u;
    const bool w5_wide = gfx1101_dev &&
                         ::strata::gfx1101::ext_wave5::is_kv_content_hash(w5_pool_tag_hash(pools)) &&
                         w5_prefer_wide_decode_gfx1101(n_q);
    if (gfx1101_dev && kv_mode == 4) {
        (void) w5_lmq4_runtime_ok();
    }
    if (kernel < 0 && kv_mode == 1 && (attn_v3_env() == 1 || (attn_v3_env() < 0 && w5_wide))) {
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
            L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
        return;
    }
#endif
    if (lane_cell) {
        dispatch_kv_mode<false>(kv_mode, [&](auto m_tag) {
            constexpr int M = decltype(m_tag)::value;
            STRATA_ATTN_LANE_SEL(M, nt_kv)<<<grid, THREADS, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
                L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
        });
        return;
    }
#undef STRATA_ATTN_LANE_SEL
#if defined(STRATA_HIP_GFX906)
    if (use_query_swizzle) {
        if (env_is_1("STRATA_GFX906_ATTN_REDUCE12")) {
            attn_chunk_kernel<1, false, true, true><<<grid, THREADS, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
                L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
            static thread_local bool said = false;
            if (!said && env_is_1("STRATA_GFX906_ATTN_REDUCE12_TRACE")) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            attn_chunk_kernel<1, false, true><<<grid, THREADS, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
                L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
        }
        return;
    }
#endif
#if !defined(STRATA_HIP_GFX906)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on()) {
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
            L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
        return;
    }
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = use_rdna3_dpp ? false : (kernel < 0 ? pre75_attn() : kernel == 1);
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const bool dpp_eff = use_rdna3_dpp || (kernel < 0 && w5_wide && kv_mode != 1);
    dispatch_kv_mode<false>(kv_mode, [&](auto m_tag) {
        constexpr int M = decltype(m_tag)::value;
        STRATA_ATTN_CHUNK_SEL(M, pre, nt_kv, dpp_eff)<<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
            L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
    });
#else
    dispatch_kv_mode(kv_mode, [&](auto m_tag) {
        constexpr int M = decltype(m_tag)::value;
        STRATA_ATTN_CHUNK_SEL(M, pre, nt_kv, use_rdna3_dpp)<<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
            L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
    });
#endif
}

void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st, bool allow_photon = true) {
    const AttnScratchLayout L = make_scratch_layout(cap, s, const_cast<float*>(scratch), /*batched=*/true);
    launch_merge(v2, L.part_acc, L.part_m, L.part_l, L.n_chunks, steps, attn, L.stride,
                 (unsigned) s.n_head, (unsigned) n_q, st, allow_photon);
}

bool valid_attn_geom(const QsaShapes& s, int64_t cap, const float* q, const float* attn,
                     const float* scratch, const int32_t* ids, const int32_t* steps) {
    const int64_t n_chunks = (cap > 0) ? ((cap - 1) / CHUNK + 1) : 0;
    return s.head_dim == HD && s.n_head_kv > 0 && s.n_head_kv <= 65535 &&
           s.n_head == (int64_t) G * s.n_head_kv && s.page_size > 0 && s.page_size <= INT32_MAX &&
           cap > 0 && cap <= INT32_MAX && n_chunks <= INT32_MAX &&
           qsa_decode_attn_scratch_floats(cap,s) != 0 &&
           q && attn && scratch && ids && steps;
}

bool valid_batch_span(int64_t n_q, int64_t cap, const QsaShapes& s) {
    const uint64_t stride = qsa_decode_attn_scratch_floats(cap,s);
    return n_q > 0 && stride && uint64_t(n_q) <= SIZE_MAX/sizeof(float)/stride &&
        uint64_t(n_q) <= SIZE_MAX/sizeof(float)/uint64_t(s.n_head*HD) &&
        uint64_t(n_q) <= SIZE_MAX/sizeof(int32_t)/uint64_t(cap) &&
        uint64_t(n_q) <= SIZE_MAX/sizeof(int32_t)/kStepCount;
}
void launch_batch_chunks(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                        int64_t cap,const QsaShapes& s,float* scratch,float* attn,int64_t n_q,
                        cudaStream_t st,int kernel,int merge,bool allow_photon = true) {
    const size_t stride=qsa_decode_attn_scratch_floats(cap,s);
    const size_t q_stride=size_t(s.n_head)*HD;
    for (int64_t off=0;off<n_q;) {
        const int64_t count=n_q-off > 65535 ? 65535 : n_q-off;
        if (q)
            launch_chunks_batch(q+size_t(off)*q_stride,pools,ids+size_t(off)*cap,steps+size_t(off)*kStepCount,
                                cap,s,scratch+size_t(off)*stride,count,st,kernel);
        if (attn)
            launch_merge_batch(steps+size_t(off)*kStepCount,cap,s,scratch+size_t(off)*stride,
                               attn+size_t(off)*q_stride,count,merge,st,allow_photon);
        off+=count;
    }
}

bool valid_attn_pools(const QsaAttnPools& p, int kv_mode) {
    if (!p.page_table) return false;
    if (kv_mode == 3 || kv_mode == 4) return p.k_q && p.k_scale && p.v_q4;
    if (kv_mode == 2) return p.k_q4 && p.v_q4;
    if (kv_mode == 1 || kv_mode == kKvModeFp8) return p.k_q && p.v_q && p.k_scale && p.v_scale;
    return p.k_pool && p.v_pool;
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (!valid_attn_geom(s, cap, q, attn, scratch, ids, steps) ||
        !valid_attn_pools(pools, attn_kernel_mode(pools)) || !valid_batch_span(n_q,cap,s)) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    launch_batch_chunks(q,pools,ids,steps,cap,s,scratch,attn,n_q,st,-1,attn_merge_v2());
    check_attn_cuda("qsa_decode_attn_batch");
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
bool try_qsa_decode_attn_page_wave(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                   int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                                   QsaIdLayout layout, int* observed) {
    if (observed) *observed = -1;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_ATTN_PRE75_BUILT)
    const char* opt = std::getenv("STRATA_VERIFY_QSA_PAGE_WAVE");
    if (!opt || (opt[0] != '0' && opt[0] != '1') || opt[1] ||
        (layout != QsaIdLayout::block_prefix4 && layout != QsaIdLayout::dense_identity4) ||
        s.page_size != 4 || s.idx_block != 4 || s.n_head != 16 || s.n_head_kv != 2 || cap != 2051 ||
        n_q <= 0 || n_q > 32 || !valid_attn_geom(s, cap, q, attn, scratch, ids, steps) ||
        !pools.page_table || !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        attn_kernel_mode(pools) != 1 || !qsa_attn_gfx1101() ||
        pre75_attn() || rdna3_dpp_attn() || lane_cell_attn()) return false;
    const int dense = layout == QsaIdLayout::dense_identity4;
    const int mode = opt[0] - '0';
    // Preserve the original cache policy; do not substitute for NT.
    const bool nt = attn_nt_kv_stream(1, n_q, cap, s);
    if (nt) return false;
    if (mode == 0) {
        if (observed) *observed = 0;
        return false;
    }
    const AttnScratchLayout L = make_scratch_layout(cap, s, scratch, /*batched=*/true);
    const dim3 grid((unsigned) L.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    const auto st = (cudaStream_t) stream;
    const auto chunk = dense ? attn_chunk_kernel_page_wave<QsaIdLayout::dense_identity4>
                             : attn_chunk_kernel_page_wave<QsaIdLayout::block_prefix4>;
    chunk<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, L.scale,
                                   L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    check_attn_cuda("try_qsa_decode_attn_page_wave");
    if (observed) *observed = 1;
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) scratch; (void) attn; (void) n_q; (void) stream; (void) layout;
    return false;
#endif
}
#endif

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
void launch_mtp_attn_live_chunks(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, const QsaShapes&,
                                 float, float*, float*, float*, int, int, int, bool, void*);
#endif

bool try_mtp_attn_live_chunks(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* step, int64_t cap, const QsaShapes& s,
                              float* scratch, float* attn, void* stream, int* observed) {
    if (observed) *observed = -1;
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    const char* flag = std::getenv("STRATA_MTP_ATTN_LIVE_CHUNKS");
    const int mode_trial = (flag != nullptr && flag[1] == '\0' &&
                            (flag[0] == '1' || (observed != nullptr && flag[0] == '0')))
                               ? (flag[0] - '0') : -1;
    if (mode_trial < 0 || (qsa_hip_dev_caps() & 16u) == 0 || cap % CHUNK != 0 || cap > INT32_MAX ||
        !valid_attn_geom(s, cap, q, attn, scratch, ids, step) || !pools.page_table ||
        !attn_merge_v2() || lane_cell_attn() || rdna3_dpp_attn()) return false;
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (pre75_attn()) return false;
#endif
    using namespace mtp_attn_live;
    const int groups = grid_chunks((int) (cap / CHUNK), (int) s.n_head_kv);
    if (groups >= cap / CHUNK) return false;
    const AttnScratchLayout L = make_scratch_layout(cap, s, scratch, /*batched=*/true);
    const int mode = attn_kernel_mode(pools);
    if (mode == kKvModeFp8) return false;
    if (!valid_attn_pools(pools, mode)) return false;
    if (mode_trial == 0) {
        if (observed) *observed = 0;
        return false; // eligible, matched ordinary attention
    }
    const bool nt_kv = attn_nt_kv_stream(mode, 1, cap, s);
    cudaStream_t st = (cudaStream_t) stream;
    launch_mtp_attn_live_chunks(q, pools, ids, step, s, L.scale, L.part_acc, L.part_m, L.part_l,
                                L.n_chunks, groups, mode, nt_kv, st);
    check_attn_cuda("mtp_attn_live_chunks: chunk launch");
    // The full-capacity v1 merger would read unwritten tail partials. The
    // same v2 merger as stock gfx1101 reads exactly ceil(width/CHUNK).
    launch_merge_batch(step, cap, s, scratch, attn, 1, /*v2=*/1, st);
    check_attn_cuda("mtp_attn_live_chunks");
    if (observed) *observed = 1;
    const bool trace = env_is_1("STRATA_MTP_ATTN_LIVE_CHUNKS_TRACE");
    static std::atomic<bool> reported{false};
    if (trace && !reported.exchange(true, std::memory_order_relaxed))
        std::fprintf(stderr, "strata mtp: live attention chunks active grid=%d heads=%lld cap=%lld\n",
                     groups, (long long) s.n_head_kv, (long long) cap);
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) step; (void) cap; (void) s;
    (void) scratch; (void) attn; (void) stream;
    return false;
#endif
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (!valid_attn_geom(s, cap, q, attn, scratch, ids, steps)) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kernel_mode(pools.p[0]);
    const bool tq4 = (kv_mode == 4);
    for (int64_t z = 0; z < n_q; ++z) {
        const int z_mode = (z == 0) ? kv_mode : attn_kernel_mode_with_tq4(pools.p[z], tq4);
        if (!valid_attn_pools(pools.p[z], z_mode)) {
            std::fprintf(stderr, "qsa_decode_attn_slots: incomplete KV pools\n");
            std::exit(1);
        }
        if (z > 0 && z_mode != kv_mode) return false;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool use_rdna3_dpp = rdna3_dpp_attn();
    const bool lane_cell = !use_rdna3_dpp && kv_mode != kKvModeFp8 && lane_cell_attn();
    bool use_pre75 = use_rdna3_dpp;
    if (!use_pre75 && !lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#else
    const bool lane_cell = kv_mode != kKvModeFp8 && lane_cell_attn();
#endif
#if defined(STRATA_HIP_GFX906)
    if (query_swizzle_env() && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const AttnScratchLayout L = make_scratch_layout(cap, s, scratch, /*batched=*/true);
    const dim3 grid((unsigned) L.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    const bool nt_kv = attn_nt_kv_stream(kv_mode, n_q, cap, s);
    cudaStream_t st = (cudaStream_t) stream;
    dispatch_kv_mode(kv_mode, [&](auto m_tag) {
        constexpr int M = decltype(m_tag)::value;
        auto run = [&](auto kernel_fn) {
            kernel_fn<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
                                                L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
        };
#if defined(STRATA_ATTN_PRE75_BUILT)
        if (use_pre75) {
#if defined(__HIPCC__)
            if (nt_kv) run(use_rdna3_dpp ? attn_chunk_slots_pre75_kernel<M, 4, true, true>
                                         : attn_chunk_slots_pre75_kernel<M, 8, true, true>);
            else       run(use_rdna3_dpp ? attn_chunk_slots_pre75_kernel<M, 4, true, false>
                                         : attn_chunk_slots_pre75_kernel<M, 8, true, false>);
#else
            run(nt_kv ? attn_chunk_slots_pre75_kernel<M, 2, false, true>
                      : attn_chunk_slots_pre75_kernel<M, 2, false, false>);
#endif
            return;
        }
#endif
        if constexpr (M != kKvModeFp8) {
            if (lane_cell) {
                run(nt_kv ? attn_chunk_slots_kernel<M, true, true> : attn_chunk_slots_kernel<M, true, false>);
                return;
            }
        }
        run(nt_kv ? attn_chunk_slots_kernel<M, false, true> : attn_chunk_slots_kernel<M, false, false>);
    });
    launch_merge(attn_merge_v2(), L.part_acc, L.part_m, L.part_l, L.n_chunks, steps, attn, L.stride,
                 (unsigned) s.n_head, (unsigned) n_q, st);
    check_attn_cuda("qsa_decode_attn_slots");
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (rows.n != n_q || n_q > kAttnRowsMax || !valid_attn_geom(s, cap, q, attn, scratch, ids, steps)) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kernel_mode(rows.p[0]);
    const bool tq4 = (kv_mode == 4);
    const AttnScratchLayout L = make_scratch_layout(cap, s, scratch, /*batched=*/true);
    const dim3 grid((unsigned) L.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    const bool use_rdna3_dpp = rdna3_dpp_attn();
    bool per_row = !use_rdna3_dpp && kv_mode != kKvModeFp8 && lane_cell_attn();
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        const int r_mode = (r == 0) ? kv_mode : attn_kernel_mode_with_tq4(rows.p[r], tq4);
        if (!valid_attn_pools(rows.p[r], r_mode) || (r > 0 && r_mode != kv_mode)) per_row = true;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = !per_row && use_rdna3_dpp;
    if (!per_row && !use_pre75 && pre75_attn()) {
        if (pre75_slots_on()) use_pre75 = true;
        else per_row = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    per_row = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
    use_pre75 = false;
#endif
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * L.stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
    const bool nt_kv = attn_nt_kv_stream(kv_mode, n_q, cap, s);
    dispatch_kv_mode(kv_mode, [&](auto m_tag) {
        constexpr int M = decltype(m_tag)::value;
        auto run = [&](auto kernel_fn) {
            kernel_fn<<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, L.scale,
                                                L.part_acc, L.part_m, L.part_l, L.n_chunks, (int) cap, L.stride);
        };
#if defined(STRATA_ATTN_PRE75_BUILT)
        if (use_pre75) {
#if defined(__HIPCC__)
            if (nt_kv) run(use_rdna3_dpp ? attn_chunk_rows_pre75_kernel<M, 4, true, true>
                                         : attn_chunk_rows_pre75_kernel<M, 8, true, true>);
            else       run(use_rdna3_dpp ? attn_chunk_rows_pre75_kernel<M, 4, true, false>
                                         : attn_chunk_rows_pre75_kernel<M, 8, true, false>);
#else
            run(nt_kv ? attn_chunk_rows_pre75_kernel<M, 2, false, true>
                      : attn_chunk_rows_pre75_kernel<M, 2, false, false>);
#endif
            return;
        }
#endif
        run(nt_kv ? attn_chunk_rows_kernel<M, true> : attn_chunk_rows_kernel<M, false>);
    });
    launch_merge(attn_merge_v2(), L.part_acc, L.part_m, L.part_l, L.n_chunks, steps, attn, L.stride,
                 (unsigned) s.n_head, (unsigned) n_q, st);
    check_attn_cuda("qsa_decode_attn_batch_rows");
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    if (cap <= 0 || s.n_head <= 0) return 64;
    const int64_t chunks = (cap - 1) / CHUNK + 1;
    const uint64_t max_floats=SIZE_MAX/sizeof(float);
    if (uint64_t(s.n_head) > (max_floats-64)/(HD+2)/uint64_t(chunks)) return 0;
    return uint64_t(chunks)*uint64_t(s.n_head)*(HD+2)+64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (!valid_attn_geom(s, cap, q, attn, scratch, ids, step) || !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kernel_mode(pools);
    if (!valid_attn_pools(pools, kv_mode)) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const AttnScratchLayout L = make_scratch_layout(cap, s, scratch, /*batched=*/false);
    const dim3 grid((unsigned) L.n_chunks, (unsigned) s.n_head_kv);
    const bool nt_kv = attn_nt_kv_stream(kv_mode, 1, cap, s);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(STRATA_HIP_GFX906)
    if (kv_mode == 1 && attn_v3_on()) {
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(
            q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, L.scale,
            L.part_acc, L.part_m, L.part_l, L.n_chunks, 0, 0);
    } else
#endif
    {
        const bool use_rdna3_dpp = rdna3_dpp_attn();
        const bool lane_cell = !use_rdna3_dpp && kv_mode != kKvModeFp8 && lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
        const bool pre = (!lane_cell && !use_rdna3_dpp) ? pre75_attn() : false;
#else
        constexpr bool pre = false;
#endif
        dispatch_kv_mode(kv_mode, [&](auto m_tag) {
            constexpr int M = decltype(m_tag)::value;
            if constexpr (M != kKvModeFp8) {
                if (lane_cell) {
                    (nt_kv ? attn_chunk_kernel<M, true, false, false, true>
                           : attn_chunk_kernel<M, true, false, false, false>)<<<grid, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, L.scale,
                        L.part_acc, L.part_m, L.part_l, L.n_chunks, 0, 0);
                    return;
                }
            }
            STRATA_ATTN_CHUNK_SEL(M, pre, nt_kv, use_rdna3_dpp)<<<grid, THREADS, 0, st>>>(
                q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, L.scale,
                L.part_acc, L.part_m, L.part_l, L.n_chunks, 0, 0);
        });
    }
    launch_merge(attn_merge_v2(), L.part_acc, L.part_m, L.part_l, L.n_chunks, step, attn, 0,
                 (unsigned) s.n_head, 1u, st);
    check_attn_cuda("qsa_decode_attn");
}

void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (!valid_attn_geom(s,cap,q,q,scratch,ids,steps) || !valid_batch_span(n_q,cap,s) ||
        !valid_attn_pools(pools, attn_kernel_mode(pools)) ||
        (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_batch_chunks(q,pools,ids,steps,cap,s,scratch,nullptr,n_q,(cudaStream_t)stream,daily_chunk,0,false);
    check_attn_cuda("qsa_decode_attn_chunks_only");
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (!valid_attn_geom(s,cap,attn,attn,scratch,steps,steps) || !valid_batch_span(n_q,cap,s) ||
        (v2 != 0 && v2 != 1 && v2 != 2)) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    // No chunk launch: scratch already contains all per-query partials.
    const size_t stride=qsa_decode_attn_scratch_floats(cap,s);
    for (int64_t off=0;off<n_q;) {
        const int64_t count=n_q-off > 65535 ? 65535 : n_q-off;
        launch_merge_batch(steps+size_t(off)*kStepCount,cap,s,scratch+size_t(off)*stride,
                           attn+size_t(off)*s.n_head*HD,count,v2,(cudaStream_t)stream,false);
        off+=count;
    }
    check_attn_cuda("qsa_decode_attn_merge_only");
}

}  // namespace strata::kernels
