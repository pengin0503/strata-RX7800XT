// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"
#include "strata/kernels/qsa_photon_hip_wave32.hpp"
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef STRATA_HIP_LDS_BARRIER
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
// WGP-safe LDS-only barrier for RDNA3 (gfx1101, ROCm 10.2): waits on lgkmcnt(0) without draining in-flight vmcnt.
#define STRATA_HIP_LDS_BARRIER()                                        \
    do {                                                                \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
        __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));                 \
        __builtin_amdgcn_s_barrier();                                   \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
    } while (0)
#else
#define STRATA_HIP_LDS_BARRIER() __syncthreads()
#endif
#endif

#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

inline bool env_eq1(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}
inline bool env_is_1(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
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

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
constexpr unsigned long long kWarpFullMask = 0xffffffffffffffffull;
#else
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#endif
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "qsa_decode_attn RDNA3/RDNA4 path requires Wave32");
#endif

#if defined(__gfx1101__)
#define STRATA_QSA_ATTN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_QSA_ATTN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif


#include "qsa_decode_attn_kernels.cuh"

#if !defined(__HIPCC__)
bool attn_v3_on() {
    static std::atomic<int> per_dev[64]{};   // by device ordinal: 0 unknown, 1 yes, -1 no
    const char* v_env = std::getenv("STRATA_ATTN_V3");
    const int env = v_env ? (v_env[0] == '0' ? 0 : 1) : -1;
    if (env >= 0) return env == 1;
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
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, __ldg(part_m + ((size_t) kvh * (size_t) n_chunks + (size_t) c) * G + hl));
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const size_t slot = (size_t) kvh * (size_t) n_chunks + (size_t) c;
        const float m = __ldg(part_m + slot * G + hl);
        if (m == -FLT_MAX || !isfinite(m)) continue;
        const float w = safe_expf_fast(m - M);
        L = fmaf(__ldg(part_l + slot * G + hl), w, L);
        acc = fmaf(__ldg(part_acc + (slot * G + hl) * HD + d), w, acc);
    }
    attn[(size_t) h * HD + d] = (L > 0.0f && isfinite(L)) ? (acc / L) : 0.0f;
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
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
// RDNA3 (gfx1101): U=8 cuts live VGPRs by 24/thread (raising occupancy to 4+ WG/WGP) with bitwise-identical sequential chunk order.
constexpr int kMergeU = 8;
#else
constexpr int kMergeU = 16;
#endif

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* __restrict__ pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? __ldg(pm + (size_t) (c0 + u) * G) : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* __restrict__ pm, const float* __restrict__ pl,
                                                const float* __restrict__ pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? __ldg(pm + (size_t) (c0 + u) * G) : -FLT_MAX;
        ll[u] = in ? __ldg(pl + (size_t) (c0 + u) * G) : 0.0f;
        aa[u] = in ? __ldg(pa + (size_t) (c0 + u) * G * HD) : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = safe_expf_fast(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX) && isfinite(mm[u]);
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U>
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(HD, 4) attn_merge_v2_kernel(const float* __restrict__ part_acc,
#else
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(HD, 3) attn_merge_v2_kernel(const float* __restrict__ part_acc,
#endif
                                                           const float* __restrict__ part_m,
                                                           const float* __restrict__ part_l, int n_chunks,
                                                           const int32_t* __restrict__ steps,
                                                           float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = (width > 0 && n_chunks > 0) ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = (L > 0.0f && isfinite(L)) ? (acc / L) : 0.0f;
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
// bit 0: initialized, bit 1: gfx103x, bit 2: Wave32 gfx11/gfx12, bit 3: PHOTON-Hopfield Wave32 supported.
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
            (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
             std::strncmp(prop.gcnArchName, "gfx12", 5) == 0)) {
            v |= 4u;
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
// Opt-in (default OFF, ΔKLD=0.0 when unset): RDNA3/4 Wave32 v_permlanex16 cross-half reduction on gfx11/gfx12.
static inline bool decode_permlane_on() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const bool env_on = env_is_1("STRATA_QSA_DECODE_PERMLANE");
    if (!env_on) return false;
    return (qsa_hip_dev_caps() & 4u) != 0u;
#else
    return false;
#endif
}

// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
static inline bool rdna3_dpp_attn() {
    const char* e = std::getenv("STRATA_ATTN_RDNA3_DPP");
    const bool yes = e != nullptr && e[0] == '1';
    static std::atomic<bool> logged{false};
    if (yes && !logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata qsa attn: RDNA3 Wave32 DPP NC=4 kernel active (STRATA_ATTN_RDNA3_DPP=1, bitwise)\n");
    }
    return yes;
}
#define STRATA_ATTN_CHUNK_SEL_NT(M, PRE, PL, NT) (rdna3_dpp_attn() ? attn_chunk_kernel_pre75<M, 4, true, NT> : ((PRE) ? attn_chunk_kernel_pre75<M, 8, true, NT> : ((PL) ? attn_chunk_kernel<M, false, false, false, true, NT> : attn_chunk_kernel<M, false, false, false, false, NT>)))
#else
static inline bool rdna3_dpp_attn() { return false; }
#define STRATA_ATTN_CHUNK_SEL_NT(M, PRE, PL, NT) ((PRE) ? attn_chunk_kernel_pre75<M, 2, false, NT> : attn_chunk_kernel<M, false, false, false, false, NT>)
#endif
#define STRATA_ATTN_CHUNK_SEL(M, PRE, PL, NT) ((NT) ? STRATA_ATTN_CHUNK_SEL_NT(M, PRE, PL, true) : STRATA_ATTN_CHUNK_SEL_NT(M, PRE, PL, false))
#define STRATA_ATTN_CHUNK(M, NT) STRATA_ATTN_CHUNK_SEL(M, pre75_attn(), decode_permlane_on(), NT)
#else
static inline bool decode_permlane_on() { return false; }
static inline bool rdna3_dpp_attn() { return false; }
#define STRATA_ATTN_CHUNK_SEL(M, PRE, PL, NT) ((NT) ? attn_chunk_kernel<M, false, false, false, false, true> : attn_chunk_kernel<M, false, false, false, false, false>)
#define STRATA_ATTN_CHUNK(M, NT) STRATA_ATTN_CHUNK_SEL(M, false, false, NT)
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT.
bool pre75_slots_on() {
    const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
    if (v != nullptr) return std::atoi(v) != 0;
    const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
    return b != nullptr && std::atoi(b) != 0;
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
int attn_kv_mode(const QsaAttnPools& p) {
    if (p.k_q4 != nullptr) return 2;
    if (p.k_q != nullptr && p.v_q4 != nullptr) return kv_v_tq4_enabled() ? 4 : 3;
    return p.k_q != nullptr ? 1 : 0;
}

// Dynamic STRATA_UNIVERSAL_KV_MALL_HINT (default OFF): returns true to stream cold KV pools via
// non-temporal loads only when the active KV working set exceeds the 52 MiB MALL safe cap.
inline bool attn_nt_kv_stream(int kv_mode, int64_t n_q, int64_t cap, const QsaShapes& s) noexcept {
    if (!universal_kv_mall_hint_enabled()) return false;
    uint64_t bytes_per_cell = 0u;
    if (kv_mode == 0) {
        bytes_per_cell = static_cast<uint64_t>(HD) * 4ULL;  // FP16 K + FP16 V
    } else if (kv_mode == 1) {
        bytes_per_cell = 2ULL * (static_cast<uint64_t>(HD) + static_cast<uint64_t>(HD / KV_Q8_GROUP) * 2ULL);
    } else if (kv_mode == 2) {
        bytes_per_cell = 2ULL * static_cast<uint64_t>(HD / QK4_0) * sizeof(block_q4_0);
    } else {
        bytes_per_cell = (static_cast<uint64_t>(HD) + static_cast<uint64_t>(HD / KV_Q8_GROUP) * 2ULL) +
                         static_cast<uint64_t>(HD / QK4_0) * sizeof(block_q4_0);
    }
    const uint64_t active_bytes = estimate_kv_working_set_bytes(n_q, cap, s.n_head_kv, bytes_per_cell);
    return select_kv_mall_policy(active_bytes) == KvMallPolicy::ColdStreamNT;
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
    const int env = (v != nullptr && *v != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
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
    if (!photon_hip::qsa_photon_hip_env_enabled()) {
        return false;
    }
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
    if (!kLdsPlan.fits_32k_budget() || !photon_acc || !photon_m || !photon_l || n_photon_splits <= 0) {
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

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st,
                  bool allow_photon = true) {
    if (allow_photon && maybe_launch_photon_hip_wave32_merge(part_acc, part_m, part_l, n_chunks, stride, nullptr,
                                                             nullptr, nullptr, 0, attn, n_head, n_q, st)) {
        return;
    }
    if (v2)
        attn_merge_v2_kernel<kMergeU><<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, steps,
                                                                         attn, stride);
    else
        attn_merge_kernel<<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride);
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn();
    [[maybe_unused]] const bool use_permlane = kernel < 0 && decode_permlane_on();
    const bool nt_kv = (kernel < 0) && attn_nt_kv_stream(kv_mode, n_q, cap, s);
#if defined(STRATA_HIP_GFX906)
    const bool use_query_swizzle = kernel < 0 && query_swizzle_env() && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#define STRATA_ATTN_LC(M) attn_chunk_kernel<M, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#if defined(__HIPCC__) && defined(STRATA_ATTN_PRE75_BUILT)
    if (lane_cell && !rdna3_dpp_attn()) {
#else
    if (lane_cell) {
#endif
        if (kv_mode == 4) STRATA_ATTN_LC(4);
        else if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = env_is_1("STRATA_GFX906_ATTN_REDUCE12");
        if (reduce12) {
            attn_chunk_kernel<1, false, true, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = env_is_1("STRATA_GFX906_ATTN_REDUCE12_TRACE");
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            attn_chunk_kernel<1, false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
    if (kv_mode == 4)
        STRATA_ATTN_CHUNK_SEL(4, pre, use_permlane, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 3)
        STRATA_ATTN_CHUNK_SEL(3, pre, use_permlane, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK_SEL(2, pre, use_permlane, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK_SEL(1, pre, use_permlane, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else
        STRATA_ATTN_CHUNK_SEL(0, pre, use_permlane, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st, bool allow_photon = true) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st,
                 allow_photon);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || s.page_size <= 0 || cap <= 0 || !q || !attn ||
        !scratch || !ids || !steps || !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || s.page_size <= 0 || cap <= 0 || !q || !attn ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool use_rdna3_dpp = rdna3_dpp_attn();
    bool use_pre75 = false;
    if (use_rdna3_dpp) {
        use_pre75 = true;
    } else if (!lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    if (query_swizzle_env() && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    const bool nt_kv = attn_nt_kv_stream(kv_mode, n_q, cap, s);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_SLOTS_PRE75_NT(M, NT) (use_rdna3_dpp ? attn_chunk_slots_pre75_kernel<M, 4, true, NT> : attn_chunk_slots_pre75_kernel<M, 8, true, NT>)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_SLOTS_PRE75_NT(M, NT) attn_chunk_slots_pre75_kernel<M, 2, false, NT><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (nt_kv) { STRATA_ATTN_SLOTS_PRE75_NT(M, true); } else { STRATA_ATTN_SLOTS_PRE75_NT(M, false); } } while (0)
        if (kv_mode == 4) STRATA_ATTN_SLOTS_PRE75(4);
        else if (kv_mode == 3) STRATA_ATTN_SLOTS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_PRE75(1);
        else STRATA_ATTN_SLOTS_PRE75(0);
#undef STRATA_ATTN_SLOTS_PRE75
#undef STRATA_ATTN_SLOTS_PRE75_NT
    } else
#endif
    {
#define STRATA_ATTN_SLOTS(M, LC, PL) do {     if (nt_kv) attn_chunk_slots_kernel<M, LC, PL, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);     else attn_chunk_slots_kernel<M, LC, PL, false><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
        if (lane_cell) {
            if (kv_mode == 4) STRATA_ATTN_SLOTS(4, true, false);
            else if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true, false);
            else STRATA_ATTN_SLOTS(0, true, false);
        } else if (decode_permlane_on()) {
            if (kv_mode == 4) STRATA_ATTN_SLOTS(4, false, true);
            else if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false, true);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false, true);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false, true);
            else STRATA_ATTN_SLOTS(0, false, true);
        } else {
            if (kv_mode == 4) STRATA_ATTN_SLOTS(4, false, false);
            else if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false, false);
            else STRATA_ATTN_SLOTS(0, false, false);
        }
#undef STRATA_ATTN_SLOTS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv ||
        s.page_size <= 0 || cap <= 0 || !q || !attn || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    const bool use_rdna3_dpp = rdna3_dpp_attn();
    bool per_row = lane_cell_attn() && !use_rdna3_dpp;
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kv_mode(rows.p[r]) != kv_mode) per_row = true;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!per_row && use_rdna3_dpp) {
        use_pre75 = true;
    } else if (!per_row && pre75_attn()) {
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
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
    const bool nt_kv = attn_nt_kv_stream(kv_mode, n_q, cap, s);
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_ROWS_PRE75_NT(M, NT) (use_rdna3_dpp ? attn_chunk_rows_pre75_kernel<M, 4, true, NT> : attn_chunk_rows_pre75_kernel<M, 8, true, NT>)<<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_ROWS_PRE75_NT(M, NT) attn_chunk_rows_pre75_kernel<M, 2, false, NT><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
#define STRATA_ATTN_ROWS_PRE75(M) do { if (nt_kv) { STRATA_ATTN_ROWS_PRE75_NT(M, true); } else { STRATA_ATTN_ROWS_PRE75_NT(M, false); } } while (0)
        if (kv_mode == 4) STRATA_ATTN_ROWS_PRE75(4);
        else if (kv_mode == 3) STRATA_ATTN_ROWS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_PRE75(1);
        else STRATA_ATTN_ROWS_PRE75(0);
#undef STRATA_ATTN_ROWS_PRE75
#undef STRATA_ATTN_ROWS_PRE75_NT
    } else
#endif
    {
#define STRATA_ATTN_ROWS(M, PL) do { \
    if (nt_kv) attn_chunk_rows_kernel<M, PL, true><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); \
    else attn_chunk_rows_kernel<M, PL, false><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); \
} while (0)
        if (decode_permlane_on()) {
            if (kv_mode == 4) STRATA_ATTN_ROWS(4, true);
            else if (kv_mode == 3) STRATA_ATTN_ROWS(3, true);
            else if (kv_mode == 2) STRATA_ATTN_ROWS(2, true);
            else if (kv_mode == 1) STRATA_ATTN_ROWS(1, true);
            else STRATA_ATTN_ROWS(0, true);
        } else {
            if (kv_mode == 4) STRATA_ATTN_ROWS(4, false);
            else if (kv_mode == 3) STRATA_ATTN_ROWS(3, false);
            else if (kv_mode == 2) STRATA_ATTN_ROWS(2, false);
            else if (kv_mode == 1) STRATA_ATTN_ROWS(1, false);
            else STRATA_ATTN_ROWS(0, false);
        }
#undef STRATA_ATTN_ROWS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    if (cap <= 0 || s.n_head <= 0) return 64;
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || s.page_size <= 0 || cap <= 0 || !q || !attn ||
        !scratch || !ids || !step || !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    if ((kv_mode == 3 || kv_mode == 4)
            ? (!pools.k_scale || !pools.v_q4)
            : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                            : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    const bool nt_kv = attn_nt_kv_stream(kv_mode, 1, cap, s);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on())
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
#endif
    if (kv_mode == 4)
        STRATA_ATTN_CHUNK(4, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 3)
        STRATA_ATTN_CHUNK(3, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK(2, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK(1, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        STRATA_ATTN_CHUNK(0, nt_kv)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream, /*allow_photon=*/false);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
