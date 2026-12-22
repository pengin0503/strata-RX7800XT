// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#if defined(__HIP_PLATFORM_AMD__)
#include "../../spec/swift_df2_overlap_w3_gfx1101.hpp"
#include "../hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp"
#endif
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/fetch_tiles.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/swift_mall_cold.hpp"
#include "strata/kernels/gdn_rolling_layout.hpp"
#include "strata/kernels/gdn_commit_log.hpp"
#include "strata/kernels/gdn_conv_fusion.hpp"
#include "strata/kernels/guarded_head.hpp"
#include "strata/kernels/mtp_pair_layout.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/swift_resident_plan_mask.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/swift_mid_topk.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 stores divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/kernels/window_start.hpp"  // KVA: the draft layer's window floor
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"   // #3264: the gfx12 test of the multi-block head ops
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "../../common/env_util.hpp"
#include <mutex>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

inline int vk_parse_env_int(const char* name, int def) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def;
    if (errno == ERANGE || parsed > INT_MAX) return INT_MAX;
    if (parsed < INT_MIN) return INT_MIN;
    return static_cast<int>(parsed);
}
// Wave s11p68: delegate to strata::src_common::env_eq1 (engine/src/common/env_util.hpp).
inline bool env_eq1(const char* name) {
    return ::strata::src_common::env_eq1(name);
}
inline int env_tristate(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) return -1;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return 0;
    return parsed != 0 ? 1 : 0;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}


#if defined(__HIP_DEVICE_COMPILE__) && !defined(STRATA_HIP_GFX906) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "verify_kernels.cu requires Wave32 on non-gfx906 AMD GPUs (gfx1101)");
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_VK_DPP_W32 1
#else
#define STRATA_VK_DPP_W32 0
#endif

// RX 7800 XT (gfx1101) Wave32 in-register DPP + Wave64/CUDA fallbacks via hip_wave32_primitives.cuh.
template <int O>
__device__ __forceinline__ int vk_shfl_xor_i32(int v) {
    return strata::core::wave32_shfl_xor_i32<O>(v);
}

template <int O>
__device__ __forceinline__ float vk_shfl_xor_f32(float v) {
    return strata::core::wave32_shfl_xor_f32<O>(v);
}

__device__ __forceinline__ float vk_warp_sum_f32(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

// Exact Wave32 inclusive prefix sum: in-register DPP row_shr + readlane(15) on gfx1101, __shfl_up_sync on CUDA.
__device__ __forceinline__ int vk_warp_scan_inclusive_i32(int v, int lane) {
#if STRATA_VK_DPP_W32
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, true);  // row_shr:1
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, true);  // row_shr:2
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, true);  // row_shr:4
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, true);  // row_shr:8
    const int carry = __builtin_amdgcn_readlane(v, 15);
    if (lane >= 16) v += carry;
    return v;
#else
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) v += up;
    }
    return v;
#endif
}

#if defined(__gfx1101__) || (defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32)
#define STRATA_VK_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_VK_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

// RDNA3 (gfx1101): MALL-preserving cached loads (__ldg) to avoid Infinity Cache bypass regressions.
template <typename T>
__device__ __forceinline__ T vk_nt_load(const T* ptr) {
    return __ldg(ptr);
}

template <>
__device__ __forceinline__ uint4 vk_nt_load<uint4>(const uint4* ptr) {
    return __ldg(ptr);
}

__device__ __forceinline__ float vk_nt_load_half_f32(const __half* ptr) {
    return __half2float(__ldg(ptr));
}

}  // namespace

#include "verify_kernels_gdn.cuh"
#include "verify_kernels_head.cuh"

namespace {

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t tok = tokens[t];
    if (tok < 0) return;
    const unsigned long long token = (unsigned long long) tok;
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * (size_t) n + (size_t) i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * (size_t) n * (size_t) hc + (size_t) i] = x[(size_t) t * (size_t) n + (size_t) (i % n)];
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) hc_mean_streams_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(size_t) c * n + i];
    out[i] = s / (float) hc;
}

__global__ void __launch_bounds__(32) route_marginal_stats_kernel(const int32_t* __restrict__ ids, int n, int k, unsigned long long* acc) {
    const int r = threadIdx.x;
    if (r >= n) return;
    int fresh = 0;
    for (int j = 0; j < k; ++j) {
        const int32_t e = ids[r * k + j];
        bool seen = false;
        for (int j2 = 0; j2 < j && !seen; ++j2) seen = ids[r * k + j2] == e;
        for (int r2 = 0; r2 < r && !seen; ++r2)
            for (int j2 = 0; j2 < k && !seen; ++j2) seen = ids[r2 * k + j2] == e;
        if (!seen) ++fresh;
    }
    atomicAdd(acc + r, (unsigned long long) fresh);
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    const float* s = src + (size_t) idx * (size_t) stride;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(s)) & 15u) == 0u && n >= 4) {
        const int64_t n4 = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(s);
        for (int64_t i = i0; i < n4; i += step) d4[i] = __ldg(s4 + i);
        for (int64_t i = (n4 << 2) + i0; i < n; i += step) dst[i] = s[i];
    } else {
        for (int64_t i = i0; i < n; i += step) dst[i] = s[i];
    }
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per, const unsigned long long* __restrict__ dst2) {
    const long long total = (long long) *n * per;
    long long kd = -1;
    uint4* d = nullptr;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        if (k != kd) {   // the blob's target, read once per blob a thread visits
            kd = k;
            d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) dst2[k] : dst + k * per;
        }
        d[off] = vk_nt_load(((const uint4*) src[k]) + off);
    }
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
struct FetchLoad {
    __device__ __forceinline__ uint4 operator()(const uint4* ptr) const { return vk_nt_load(ptr); }
};

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) fetch_blobs_rebased_kernel(
        const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
        uint4* __restrict__ stage, int per, const unsigned long long* __restrict__ dst2,
        unsigned long long* __restrict__ resolved) {
    fetch_tiles::copy_lane(src, *n, stage, per, dst2, resolved, blockIdx.x, gridDim.x, threadIdx.x, FetchLoad{});
}
#endif

__global__ void __launch_bounds__(256) res_patch_kernel(int32_t* __restrict__ table, const volatile int32_t* pairs, int n) {
    for (int64_t k = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; k < (int64_t) n; k += (int64_t) gridDim.x * blockDim.x) table[pairs[k * 2]] = pairs[k * 2 + 1];
}

__global__ void __launch_bounds__(128) rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes,
                                   const unsigned long long* dst2) {
    for (int k = threadIdx.x; k < *n; k += blockDim.x)
        ptr[k] = dst2 != nullptr && dst2[k] != 0 ? dst2[k] : base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * (size_t) n * (size_t) hc + (size_t) i] = h[(size_t) t * (size_t) n * (size_t) hc + (size_t) i] + e[(size_t) t * (size_t) n + (size_t) (i % n)];
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = vk_nt_load(src + (long long) ids[r] * row_e + o);
    }
}


}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2) {
    if (cap <= 0 || blob_bytes <= 0) return;
    if (!src || !n || !dst) { std::fprintf(stderr, "fetch_blobs: null pointer\n"); std::exit(1); }
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    fetch_blobs_kernel<<<60 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2);
    check("fetch_blobs");
}
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, nullptr);
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
bool fetch_blobs_rebased(const unsigned long long* src, const int32_t* n, uint8_t* stage, int64_t blob_bytes,
                         const unsigned long long* dst2, unsigned long long* resolved, void* stream) {
    const int grid = fetch_tiles::blocks(blob_bytes);
    if (!grid || !src || !n || !stage || (reinterpret_cast<uintptr_t>(stage) & 15u) != 0u || !resolved || resolved == src || resolved == dst2) return false;
    fetch_blobs_rebased_kernel<<<grid, fetch_tiles::threads, 0, (cudaStream_t) stream>>>(
        src, n, reinterpret_cast<uint4*>(stage), (int) (blob_bytes / 16), dst2, resolved);
    check("fetch_blobs_rebased");
    static std::atomic_flag noted = ATOMIC_FLAG_INIT;
    if (!noted.test_and_set(std::memory_order_relaxed))
        std::fprintf(stderr, "strata fetch rebase: gfx1101 staged expert tiles\n");
    return true;
}
#endif

void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0 || !table || !pairs) return;
    res_patch_kernel<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, (cudaStream_t) stream>>>(table, pairs, n);
    check("res_patch");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2) {
    if (!ptr || !n) return;
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes,
                                                             dst2);
    check("rebase_ptrs");
}
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs(ptr, n, base, blob_bytes, stream, nullptr);
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) return;
    if (!h || !e || !R) { std::fprintf(stderr, "add_streams_broadcast: null pointer\n"); std::exit(1); }
    constexpr int kMaxGridY = 65535;
    const unsigned bx = (unsigned) ((n_embd * hc + 255) / 256);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        const size_t rh_off = (size_t) t0 * (size_t) n_embd * (size_t) hc;
        const size_t e_off  = (size_t) t0 * (size_t) n_embd;
        add_streams_broadcast_kernel<<<dim3(bx, (unsigned) chunk), 256, 0,
                                       (cudaStream_t) stream>>>(h + rh_off, e + e_off, R + rh_off, n_embd, hc);
        check("add_streams_broadcast");
    }
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    if (n <= 0 || row_bytes <= 0) return;
    if (!src || !ids || !dst) { std::fprintf(stderr, "gather_rows: null pointer\n"); std::exit(1); }
    cudaStream_t s = (cudaStream_t) stream;
    const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
    const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
    if (row_bytes % 16 == 0 && (sa & 15u) == 0u && (da & 15u) == 0u)
        gather_rows_kernel<<<60 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0 && (sa & 3u) == 0u && (da & 3u) == 0u)
        gather_rows_kernel<<<60 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<60 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}


namespace {
// window_ids (and window_ids_floor with a runtime floor read from mapped memory).
template <bool HasFloor>
__global__ void __launch_bounds__(256) window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride,
                                                         const volatile int32_t* floor_cell) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = HasFloor ? strata::kernels::window_start(n_kv, window, *floor_cell)
                               : (n_kv > window ? n_kv - window : 0);
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    if (n <= 0 || !steps || !ids) return;
    for (int off = 0; off < n; off += 65535) {
        const int batch = (n - off < 65535) ? (n - off) : 65535;
        window_ids_kernel<false><<<dim3(8, (unsigned) batch), 256, 0, (cudaStream_t) stream>>>(
            steps + (int64_t) off * 4, window, ids + (int64_t) off * ids_stride, (long long) ids_stride, nullptr);
        check("window_ids");
    }
}

void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream) {
    if (n <= 0 || !steps || !ids || !floor_cell) return;
    for (int off = 0; off < n; off += 65535) {
        const int batch = (n - off < 65535) ? (n - off) : 65535;
        window_ids_kernel<true><<<dim3(8, (unsigned) batch), 256, 0, (cudaStream_t) stream>>>(
            steps + (int64_t) off * 4, window, ids + (int64_t) off * ids_stride, (long long) ids_stride, floor_cell);
        check("window_ids_floor");
    }
}


namespace {
// the GPU's clock in ns (the same sources as gpu_stamp_kernel)
__device__ __forceinline__ unsigned long long strata_now_ns() {
    unsigned long long t;
#if defined(STRATA_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;   // gfx1101 constant 100 MHz wall clock -> ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

__device__ __forceinline__ void wait_flag_ge_spin(const volatile uint32_t* flag, uint32_t value) {
#if defined(__HIPCC__) && defined(_WIN32)
    // Windows WDDM enforces a strict 2,000 ms TdrDelay; cap a single spin to 1,200 ms so an extreme
    // host/NVMe stall never resets the display driver.
    constexpr unsigned long long kWddmTdrEscapeNs = 1'200'000'000ull;
    const unsigned long long t0 = strata_now_ns();
    uint32_t iter = 0;
    while (*flag < value) {
        strata_spin_pause();
        if ((++iter & 255u) == 0u && strata_now_ns() - t0 > kWddmTdrEscapeNs) break;
    }
#else
    while (*flag < value) strata_spin_pause();
#endif
    __threadfence_system();
}

__global__ void __launch_bounds__(1) wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
    wait_flag_ge_spin(flag, value);
}

// the overlapped split's hand-off wait, bounded: spin until *flag >= value, or give up after timeout_ns (0: never),
// marking *err = 1 (mapped) so the host fails the window instead of using a stale hand-off.  The window's later
// kernels still run (on whatever the hand-off buffer holds) so the graph completes and no stream is left hanging.
__global__ void __launch_bounds__(1) wait_handoff_kernel(const volatile uint32_t* flag, uint32_t value, uint32_t* err,
                                    unsigned long long timeout_ns) {
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kWddmCapNs = 1'200'000'000ull;
    if (timeout_ns == 0ull || timeout_ns > kWddmCapNs) timeout_ns = kWddmCapNs;
#endif
    const unsigned long long t0 = timeout_ns ? strata_now_ns() : 0ull;
    while (*flag < value) {
        strata_spin_pause();
        if (timeout_ns && strata_now_ns() - t0 > timeout_ns) {
            *(volatile uint32_t*) err = 1u;
            __threadfence_system();
            return;
        }
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(256) handoff_publish_kernel(float* dst, const float* __restrict__ a, int64_t na, const float* __restrict__ b,
                                       int64_t nb, const float* __restrict__ c, int64_t nc, uint32_t* counter,
                                       uint32_t* flag, const volatile uint32_t* drop) {
    const int64_t n = na + nb + nc;
    volatile float* const out = dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = i < na ? a[i] : i < na + nb ? b[i - na] : c[i - na - nb];
    __threadfence_system();   // this thread's stores reach host memory before the block counts itself done
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {   // every block's payload is out: raise the next stage's flag
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {   // test hook (STRATA_TEST_HANDOFF_DROP): a lost publish
                *(volatile uint32_t*) flag = 1u;
                __threadfence_system();
            }
        }
    }
}

// wait_flag_ge, with the GPU's clock as it arrives (t_in) and as it leaves (t_out), either may be null
__global__ void __launch_bounds__(1) wait_flag_ge_stamped_kernel(const volatile uint32_t* flag, uint32_t value, volatile unsigned long long* t_in,
                                            volatile unsigned long long* t_out) {
    if (t_in != nullptr) *t_in = strata_now_ns();
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
    if (t_out != nullptr) *t_out = strata_now_ns();
}
}  // namespace

void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
    if (!flag || !err) return;
    wait_handoff_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, err, timeout_ns);
    check("wait_handoff");
}

void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    const int64_t n = na + nb + nc;
    if (n <= 0 || dst == nullptr || counter == nullptr || flag == nullptr) {
        std::fprintf(stderr, "handoff_publish: invalid arguments\n");
        std::exit(1);
    }
    const int64_t nb256 = (n + 255) / 256;
    const int blocks = (int) (nb256 < 64 ? nb256 : 64);
    handoff_publish_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, a, na, b, nb, c, nc, counter, flag, drop);
    check("handoff_publish");
}

namespace {
// one thread per window entry: up to kVerifyNarrowT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries).  A window of 9..16 rows (up to 160 entries) runs the same kernel on 256 threads;
// one block size per window class, so a narrow window launches exactly the 128-thread kernel it always did.
constexpr int kResidentPlanNarrow = 128;
constexpr int kResidentPlanMax = kVerifyMaxT > kVerifyNarrowT ? 256 : kResidentPlanNarrow;
static_assert(kVerifyNarrowT * 10 <= kResidentPlanNarrow, "resident_plan: one thread per entry");
static_assert(kVerifyMaxT * 10 <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[NT / 32] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 256 && kResidentPlanMax % 32 == 0, "resident_plan: at most 8 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");
template <int NT, bool AllResident, bool Swift, bool MaskGroups = false>
__device__ __forceinline__ void resident_plan_common(const int32_t* __restrict__ ids, int n, int k,
                                                     const int32_t* __restrict__ res, int n_expert,
                                                     const uint8_t* cache_base, const unsigned long long* slot_off,
                                                     long long blob, int32_t* __restrict__ pl, long long capx,
                                                     uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err,
                                                     const float* weights) {
    constexpr int NW = NT / 32;
    static_assert(!MaskGroups || (!Swift && NT == swift_resident::kMaxEntries));
    __shared__ alignas(16) uint32_t membership[MaskGroups ? swift_resident::kMaskWords : 1];
    __shared__ alignas(16) int32_t s_ids[NT];
    __shared__ alignas(16) int32_t s_excl[NT];
    __shared__ alignas(16) int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if constexpr (AllResident || MaskGroups) {
        if constexpr (AllResident) {
            if (tid == 0) s_bad = 0;
        }
        if constexpr (MaskGroups)
            for (int i = tid; i < swift_resident::kMaskWords; i += NT) membership[i] = 0;
        STRATA_HIP_LDS_BARRIER();
    }

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        const bool dropped = Swift && strata::core::SwiftMidTopK::skip(weights, tid);
        slot = (!dropped && eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (MaskGroups) {
            if (slot >= 0) atomicOr(&membership[swift_resident::plane_index(eid, tid)],
                                    swift_resident::member_bit(tid));
            else if constexpr (AllResident) atomicOr(&s_bad, 1);
        } else if constexpr (AllResident) {
            s_ids[tid] = eid;
            if (slot < 0) atomicOr(&s_bad, 1);
        } else {
            s_ids[tid] = slot >= 0 ? eid : -1;
        }
    } else if constexpr (!AllResident && !MaskGroups) {
        s_ids[tid] = -1;
    }
    STRATA_HIP_LDS_BARRIER();
    if constexpr (AllResident) {
        if (s_bad) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
                pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && (AllResident || slot >= 0));
    if (hit) {
        if constexpr (MaskGroups) {
            const auto x = swift_resident::occurrence(membership[2 * eid], membership[2 * eid + 1], tid);
            first_j = x.first;
            rank_in_group = x.rank;
            count_same = x.count;
        } else {
            for (int j = 0; j < n; ++j) {
                if (s_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
    }
    const bool is_first = (hit && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pref = vk_warp_scan_inclusive_i32(my_pack, lane);
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    STRATA_HIP_LDS_BARRIER();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) if (w < warp) tot += s_wsum[w];
        const int grp_idx = tot & 0xffff;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = tot >> 16;
    }
    if (hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) if (w < fj_warp) fj_tot += s_wsum[w];
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    __syncthreads();  // Ensure all global stores to pl complete before thread 0 fences and signals skip
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        const int entries = AllResident ? n : (tot >> 16);
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
        if constexpr (AllResident) {
            if (skip != nullptr) {
                __threadfence();
                *skip = ring;
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err) {
    resident_plan_common<NT, true, false>(ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring, plan_err, nullptr);
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
template <bool AllResident>
__global__ void __launch_bounds__(swift_resident::kMaxEntries)
swift_resident_plan_mask_kernel(const int32_t* ids, int n, const int32_t* res, const uint8_t* cache_base,
                                const unsigned long long* slot_off, long long blob, int32_t* pl,
                                long long capx, volatile uint32_t* plan_err) {
    resident_plan_common<swift_resident::kMaxEntries, AllResident, false, true>(
        ids, n, swift_resident::kTopK, res, swift_resident::kExperts, cache_base, slot_off,
        blob, pl, capx, nullptr, 0, plan_err, nullptr);
}
#endif

template <int NT, bool Swift>
__device__ __forceinline__ void resident_hits_plan_impl(const int32_t* __restrict__ ids, int n, int k,
                                                         const int32_t* __restrict__ res, int n_expert,
                                                         const uint8_t* cache_base, const unsigned long long* slot_off,
                                                         long long blob, int32_t* __restrict__ pl, long long capx,
                                                         const float* weights) {
    resident_plan_common<NT, false, Swift>(ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, nullptr, 0, nullptr, weights);
}

template <int NT>
__global__ void __launch_bounds__(NT) resident_hits_plan_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx) {
    resident_hits_plan_impl<NT, false>(ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, nullptr);
}

#if defined(STRATA_USE_HIP)
template <int NT>
__global__ void __launch_bounds__(NT) swift_mid_hits_plan_kernel(const int32_t* ids, float* weights, float mass, int n_tok,
                                                                 const int32_t* res, const uint8_t* cache_base,
                                                                 const unsigned long long* slot_off, long long blob,
                                                                 int32_t* pl, long long capx) {
    // Same CTA as the existing plan. Publish each token's weights before the
    // per-entry lanes pick their slots; no extra graph node or device buffer.
    if ((int) threadIdx.x < n_tok) strata::core::SwiftMidTopK{mass}.prune(weights + threadIdx.x * 8);
    __syncthreads();
    resident_hits_plan_impl<NT, true>(ids, n_tok * 8, 8, res, 256, cache_base, slot_off, blob, pl, capx, weights);
}
#endif

template <int NT>
__global__ void __launch_bounds__(NT) route_tail_renorm_kernel(const int32_t* __restrict__ ids, float* __restrict__ w,
                                                               const int32_t* __restrict__ res, int n_tok, int k,
                                                               int n_expert, int tail_rank) {
    __shared__ alignas(16) int32_t s_ids[NT];
    __shared__ alignas(16) uint8_t s_skip[NT];
    const int tid = threadIdx.x;
    const int n = n_tok * k;

    int32_t eid = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
    } else {
        s_ids[tid] = -1;
    }
    STRATA_HIP_LDS_BARRIER();

    uint8_t sk = 0;
    if (tid < n && eid >= 0 && eid < n_expert && res[eid] < 0) {
        int min_r = k;
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                const int rj = j % k;
                if (rj < min_r) min_r = rj;
            }
        }
        if (min_r >= tail_rank) sk = 1;
    }
    s_skip[tid] = sk;
    STRATA_HIP_LDS_BARRIER();

    if (tid < n_tok) {
        float* const row_w = w + tid * k;
        const uint8_t* const row_skip = s_skip + tid * k;
        float w_reg[32];
        const bool use_reg = (k <= 32);
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            const float wr = row_w[r];
            if (use_reg) w_reg[r] = wr;
            orig_sum += wr;
            if (!row_skip[r]) kept_sum += wr;
        }
        if (kept_sum > 0.0f && kept_sum < orig_sum) {
            const float scale = orig_sum / kept_sum;
            for (int r = 0; r < k; ++r) {
                if (row_skip[r]) {
                    row_w[r] = 0.0f;
                } else {
                    const float wr = use_reg ? w_reg[r] : row_w[r];
                    row_w[r] = wr * scale;
                }
            }
        }
    }
}

// Phase C1 (STRATA_COLD_DYNAMIC_TOPK=1): per-token cold-miss-only tail pruning + weight renormalization.
// One thread per token in the verify window (n_tok <= 32, k <= 32); VRAM-resident experts (res[eid] >= 0) are untouched.
__global__ void __launch_bounds__(32) route_cold_dynamic_topk_kernel(int32_t* __restrict__ ids, float* __restrict__ w,
                                                                     const int32_t* __restrict__ res, int n_tok, int k,
                                                                     int n_expert, int max_cold_drops,
                                                                     int min_active_experts, float weight_threshold) {
    const int t = threadIdx.x;
    if (t >= n_tok || k <= 0 || k > 32 || max_cold_drops <= 0) return;
    int32_t* row_ids = ids + t * k;
    float* row_w = w + t * k;
    // Single global read pass into VGPRs (eliminates O(allowed * k) redundant global reads of ids, w, res).
    int32_t l_ids[32];
    float l_w[32];
    uint32_t active_mask = 0u;
    uint32_t cold_mask = 0u;
    float orig_sum = 0.0f;
    int active = 0;
    for (int r = 0; r < k; ++r) {
        const int32_t eid = row_ids[r];
        const float wr = row_w[r];
        l_ids[r] = eid;
        l_w[r] = wr;
        if (eid >= 0 && eid < n_expert && wr > 0.0f) {
            orig_sum += wr;
            ++active;
            active_mask |= (1u << r);
            if (res[eid] < 0) cold_mask |= (1u << r);   // VRAM-resident hot experts (res[eid] >= 0) are NEVER pruned
        }
    }
    if (orig_sum <= 0.0f || active <= min_active_experts || cold_mask == 0u) return;
    const int allowed = (active - min_active_experts) < max_cold_drops ? (active - min_active_experts) : max_cold_drops;
    const float thresh_abs = weight_threshold * orig_sum;
    uint32_t dropped_mask = 0u;
    int drops = 0;
    for (int step = 0; step < allowed; ++step) {
        int best_r = -1;
        float best_w = 0.0f;
        int32_t best_id = 0;
        const uint32_t cand_mask = cold_mask & ~dropped_mask;
        for (int r = 0; r < k; ++r) {
            if (((cand_mask >> r) & 1u) == 0u) continue;
            const float wr = l_w[r];
            if (wr >= thresh_abs) continue;
            const int32_t eid = l_ids[r];
            if (best_r < 0 || wr < best_w || (wr == best_w && eid < best_id)) {
                best_r = r;
                best_w = wr;
                best_id = eid;
            }
        }
        if (best_r < 0) break;
        dropped_mask |= (1u << best_r);
        ++drops;
    }
    if (drops == 0) return;
    float kept_sum = 0.0f;
    for (int r = 0; r < k; ++r) {
        if ((dropped_mask >> r) & 1u) {
            row_ids[r] = -1;
            row_w[r] = 0.0f;
        } else if ((active_mask >> r) & 1u) {
            kept_sum += l_w[r];
        }
    }
    if (kept_sum > 0.0f) {
        const float scale = orig_sum / kept_sum;
        const uint32_t kept_mask = active_mask & ~dropped_mask;
        for (int r = 0; r < k; ++r) {
            if ((kept_mask >> r) & 1u) {
                row_w[r] = l_w[r] * scale;
            }
        }
    }
}
__global__ void __launch_bounds__(1) wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    wait_flag_ge_spin(flag, value);
}
__global__ void __launch_bounds__(128) copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

namespace {
template <int NT>
struct NtTag { static constexpr int value = NT; };

template <typename LaunchFn>
void dispatch_resident_plan_nt(const char* name, int n_entries, LaunchFn&& launch) {
    if (n_entries > kResidentPlanNarrow) {   // a 9..16-row window (kResidentPlanMax == 256 only in a wide build)
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax) {
            launch(NtTag<kResidentPlanMax>{});
        } else {
            std::fprintf(stderr, "%s: %d entries, at most %d\n", name, n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        launch(NtTag<kResidentPlanNarrow>{});
    }
    check(name);
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err) {
    dispatch_resident_plan_nt("resident_plan", n_entries, [&](auto nt) { constexpr int NT = decltype(nt)::value;
        resident_plan_kernel<NT><<<1, NT, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
    });
}
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
bool try_swift_resident_plan_mask(const int32_t* ids, int n_entries, const int32_t* res_layer,
                                 const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                                 int32_t* plan, long long capx, uint32_t* plan_err, bool all_resident, void* stream) {
    if (n_entries < 32 || n_entries > swift_resident::kMaxEntries || n_entries % swift_resident::kTopK != 0 ||
        !ids || !res_layer || !cache_base || (!slot_off && blob <= 0) ||
        !plan || (all_resident && !plan_err) || capx < n_entries || !stream) return false;
    if (all_resident) swift_resident_plan_mask_kernel<true><<<1, swift_resident::kMaxEntries, 0, (cudaStream_t) stream>>>(
        ids, n_entries, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    else swift_resident_plan_mask_kernel<false><<<1, swift_resident::kMaxEntries, 0, (cudaStream_t) stream>>>(
        ids, n_entries, res_layer, cache_base, slot_off, blob, plan, capx, nullptr);
    check("swift_resident_plan_mask");
    return true;
}
#endif

void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                        long long capx, void* stream) {
    dispatch_resident_plan_nt("resident_hits_plan", n_entries, [&](auto nt) { constexpr int NT = decltype(nt)::value;
        resident_hits_plan_kernel<NT><<<1, NT, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
    });
}
#if defined(STRATA_USE_HIP)
void swift_mid_hits_plan(const int32_t* ids, float* weights, float mass, int n_tok, const int32_t* res_layer,
                         const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                         int32_t* plan, long long capx, void* stream) {
    static_assert(kVerifyMaxT * 8 <= kResidentPlanMax, "Swift hit plan must fit a verify group");
    if (n_tok < 1 || n_tok > kVerifyMaxT || capx < n_tok * 8) {
        std::fprintf(stderr, "swift_mid_hits_plan: invalid window: %d tokens, capacity %lld\n", n_tok, capx);
        std::exit(1);
    }
    constexpr int nt = kVerifyMaxT * 8 <= kResidentPlanNarrow ? kResidentPlanNarrow : kResidentPlanMax;
    swift_mid_hits_plan_kernel<nt><<<1, nt, 0, (cudaStream_t) stream>>>(
        ids, weights, mass, n_tok, res_layer, cache_base, slot_off, blob, plan, capx);
    check("swift_mid_hits_plan");
}
#endif

void route_tail_renorm(const int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                       int tail_rank, void* stream) {
    if (tail_rank <= 0 || n_tok <= 0 || k <= 0 || !ids || !weights || !res_layer) return;
    const int n_entries = n_tok * k;
    dispatch_resident_plan_nt("route_tail_renorm", n_entries, [&](auto nt) { constexpr int NT = decltype(nt)::value;
        route_tail_renorm_kernel<NT><<<1, NT, 0, (cudaStream_t) stream>>>(
            ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
    });
}

void route_cold_dynamic_topk(int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                             int max_cold_drops, int min_active_experts, float weight_threshold, void* stream) {
    if (n_tok <= 0 || k <= 0 || k > 32 || max_cold_drops <= 0 || n_tok > 32 || !ids || !weights || !res_layer) return;
    route_cold_dynamic_topk_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
        ids, weights, res_layer, n_tok, k, n_expert, max_cold_drops, min_active_experts, weight_threshold);
    check("route_cold_dynamic_topk");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    if (!flag || !skip) return;
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0 || !dst || !src || !skip) return;
    if (n > INT32_MAX) {
        std::fprintf(stderr, "copy_i32_from_mapped_unless: n=%lld exceeds INT32_MAX\n", n);
        std::exit(1);
    }
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0 || !dst || !src || !skip) return;
    if ((n & 3LL) != 0LL || (reinterpret_cast<uintptr_t>(dst) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(src) & 15u) != 0u) {
        std::fprintf(stderr, "copy_or_zero_from_mapped: requires 16-byte alignment and n%%4==0 (n=%lld)\n", n);
        std::exit(1);
    }
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
template <int NT>
__global__ void __launch_bounds__(NT) wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value,
                                                           int32_t* __restrict__ dst,
                                                           const volatile int32_t* src, int n) {
    if (threadIdx.x == 0) wait_flag_ge_spin(flag, value);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += NT) dst[i] = src[i];
}
}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
    if (!flag) return;
    if (n > INT32_MAX) {
        std::fprintf(stderr, "wait_copy_i32_from_mapped: n=%lld exceeds INT32_MAX\n", (long long) n);
        std::exit(1);
    }
    const int count = (n > 0 && dst && src) ? (int) n : 0;
    if (count <= 32) {
        wait_copy_i32_kernel<32><<<1, 32, 0, (cudaStream_t) stream>>>(flag, value, dst, src, count);
    } else {
        wait_copy_i32_kernel<128><<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, src, count);
    }
    check("wait_copy_i32_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    if (!flag) return;
#if defined(__HIP_PLATFORM_AMD__)
    if (strata::spec::swift_df2_overlap_w3_enabled() &&
        strata::spec::launch_wait_flag_backoff_w3(flag, value, stream)) {
        check("wait_flag_backoff_w3");
        return;
    }
#endif
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

namespace {
constexpr unsigned kL2PfChunk = 16384;   // bytes one bulk prefetch covers
// BW-5: one thread per 16 KiB chunk (strided); the hint is asynchronous, so the kernel itself ends in a few microseconds
// while the L2 fills.  Nothing is read into registers and nothing is written.
__global__ void __launch_bounds__(128, 4) l2_prefetch_kernel(const L2PrefetchSet s, unsigned total_chunks) {
#if !defined(__HIPCC__)
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < total_chunks; c += gridDim.x * blockDim.x) {
        int r = 0;
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const unsigned long long off = (unsigned long long) (c - s.first_chunk[r]) * kL2PfChunk;
        const unsigned long long len = (s.bytes[r] - off) < kL2PfChunk ? (s.bytes[r] - off) : kL2PfChunk;
        const unsigned long long a = s.ptr[r] + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"((unsigned) len) : "memory");
#else
        for (unsigned long long o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
#endif
    }
#else
    // RDNA3 (gfx1101) Infinity Cache (MALL/L2) prefetch: touch one 32-bit word per 128 B cache line
    // via a volatile read-only load without writing anything (bit-exact with prefetch off).
    uint32_t sink = 0;
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < total_chunks; c += gridDim.x * blockDim.x) {
        int r = 0;
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const unsigned long long off = (unsigned long long) (c - s.first_chunk[r]) * kL2PfChunk;
        const unsigned long long len = (s.bytes[r] - off) < kL2PfChunk ? (s.bytes[r] - off) : kL2PfChunk;
        const unsigned long long a = s.ptr[r] + off;
        for (unsigned long long o = 0; o + 4 <= len; o += 128) {
            sink ^= *reinterpret_cast<const volatile uint32_t*>(a + o);
        }
    }
    if (sink == 0xdeadbeefu && total_chunks == 0xffffffffu) {
        asm volatile("" : "+v"(sink));
    }
#endif
}

#if defined(__HIPCC__)
// STRATA_L2_PF=2 (opt-in, default OFF): coalesced 128 B cache-line MALL/Infinity Cache prefetch.
// Adjacent lanes touch consecutive 128 B lines instead of striding 16 KiB apart per thread (bit-exact).
__global__ void __launch_bounds__(128, 4) l2_prefetch_coalesced_kernel(const L2PrefetchSet s) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    uint32_t sink = 0;
    for (int r = 0; r < s.n; ++r) {
        const unsigned long long n_lines = (s.bytes[r] + 127ull) >> 7;
        const unsigned long long base = s.ptr[r];
        for (unsigned long long ln = tid; ln < n_lines; ln += stride) {
            const unsigned long long off = ln << 7;
            if (off + 4ull <= s.bytes[r]) {
                sink ^= *reinterpret_cast<const volatile uint32_t*>(base + off);
            }
        }
    }
    if (sink == 0xdeadbeefu && stride == 0xffffffffu) {
        asm volatile("" : "+v"(sink));
    }
}

// The plan has completed before the fork event. The CPU may post completion
// at any point; sampling the existing coherent flag is a hint, not permission
// to consume mapped rows. The original wait and its system fence stay intact.
__global__ void __launch_bounds__(128, 4) swift_mall_cold_kernel(
        const L2PrefetchSet s, const int32_t* hit_entries, int capacity,
        const volatile uint32_t* done, uint32_t ring, unsigned long long* stats) {
    __shared__ unsigned action;
    const unsigned first = blockIdx.x * blockDim.x;
    if (!threadIdx.x) {
        bool work = false;
        for (int r = 0; r < s.n; ++r) work |= swift_mall::has_word(first, s.bytes[r]);
        // All VRAM hits: avoid even the PCIe read of the completion word.
        const int hits = *hit_entries;
        action = work ? swift_mall::decide(hits, capacity, hits < capacity ? *done : 0u, ring)
                      : swift_mall::count;
    }
    STRATA_HIP_LDS_BARRIER();
    if (action == swift_mall::touched) {
        const unsigned stride = gridDim.x * blockDim.x;
        for (int r = 0; r < s.n; ++r) {
            for (unsigned long long line = first + threadIdx.x;
                 swift_mall::has_word(line, s.bytes[r]); line += stride) {
                const auto* word = reinterpret_cast<const volatile uint32_t*>(s.ptr[r] + (line << 7));
                (void) *word;
            }
        }
    }
    if (stats && !threadIdx.x && action < swift_mall::count) atomicAdd(stats + action, 1ull);
}
#endif
}  // namespace

namespace {
inline int env_l2_pf_blocks() {
    static const int v = std::max(1, std::min(vk_parse_env_int("STRATA_L2_PF_BLOCKS", 8), 64)); return v;
}
}  // namespace

#if defined(__HIPCC__)
void swift_mall_prefetch(const L2PrefetchSet& set, const int32_t* hit_entries, int capacity,
                         const volatile uint32_t* done, uint32_t ring, unsigned long long* stats, void* stream) {
    if (set.n <= 0 || set.n > L2PrefetchSet::kMax || !hit_entries || !done || !ring || capacity <= 0) return;
    swift_mall_cold_kernel<<<env_l2_pf_blocks(), 128, 0, (cudaStream_t) stream>>>(set, hit_entries, capacity, done, ring, stats);
    check("swift_mall_prefetch");
}
#endif

void l2_prefetch_ranges(const L2PrefetchSet& set, void* stream) {
    if (set.n <= 0 || set.n > L2PrefetchSet::kMax) return;
    L2PrefetchSet s = set;
    unsigned total = 0;
    for (int i = 0; i < s.n; ++i) {
        s.first_chunk[i] = total;
        total += (unsigned) ((s.bytes[i] + kL2PfChunk - 1) / kL2PfChunk);
    }
    s.first_chunk[s.n] = total;
    if (total == 0) return;
    const unsigned blocks = (unsigned) env_l2_pf_blocks();
#if defined(__HIPCC__)
    static const int l2_pf_mode = vk_parse_env_int("STRATA_L2_PF", 0);
    if (l2_pf_mode == 2) {
        l2_prefetch_coalesced_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(s);
        check("l2_prefetch_ranges");
        return;
    }
#endif
    l2_prefetch_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(s, total);
    check("l2_prefetch_ranges");
}

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    if (!flag) return;
    wait_flag_ge_stamped_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, t_in, t_out);
    check("wait_flag_ge_stamped");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    if (n_tok <= 0 || n <= 0) return;
    if (!codes || !scales || !tokens || !out || code_bits <= 0 || code_bits > 8 || (8 % code_bits) != 0 || group_elems <= 0) {
        std::fprintf(stderr, "embedding_gather_dev: invalid arguments\n");
        std::exit(1);
    }
    constexpr int kMaxGridY = 65535;
    const unsigned bx = (unsigned) ((n + 255) / 256);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        embedding_gather_dev_kernel<<<dim3(bx, (unsigned) chunk), 256, 0,
                                      (cudaStream_t) stream>>>(codes, scales, offsets, tokens + t0, n, code_bits, code_bias,
                                                               group_elems, row_codes, row_groups, out + (size_t) t0 * (size_t) n);
        check("embedding_gather_dev");
    }
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) return;
    if (!x || !R) { std::fprintf(stderr, "broadcast_streams: null pointer\n"); std::exit(1); }
    constexpr int kMaxGridY = 65535;
    const unsigned bx = (unsigned) ((n_embd * hc + 255) / 256);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        broadcast_streams_kernel<<<dim3(bx, (unsigned) chunk), 256, 0,
                                   (cudaStream_t) stream>>>(x + (size_t) t0 * (size_t) n_embd,
                                                            R + (size_t) t0 * (size_t) n_embd * (size_t) hc, n_embd, hc);
        check("broadcast_streams");
    }
}

void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream) {
    if (n_embd <= 0 || hc <= 0) return;
    if (!R || !out) { std::fprintf(stderr, "hc_mean_streams: null pointer\n"); std::exit(1); }
    hc_mean_streams_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(R, out, n_embd, hc);
    check("hc_mean_streams");
}

void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream) {
    if (n <= 0 || k <= 0 || !ids || !acc) return;
    route_marginal_stats_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, k, acc);
    check("route_marginal_stats");
}

#if defined(__HIP_PLATFORM_AMD__)
// Track 4: Real runtime callsite hooks into gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp
// (verify expert deduplication plan + fused GDP T=1..8 Wave32 dispatch).
bool gfx1101_build_verify_dedup_plan(const int32_t* expert_ids, int n_tokens, int k_per_token,
                                     strata::gfx1101::cuh_bridge_a::VerifyExpertDedupPlan& out_plan) noexcept {
    return strata::gfx1101::cuh_bridge_a::build_verify_expert_dedup_plan(
        expert_ids, n_tokens, k_per_token, out_plan);
}

int gfx1101_launch_fused_gdp_verify(const float* fused_in, int T,
                                    float* q_state, const float* q_weight,
                                    float* k_state, const float* k_weight,
                                    float* v_state, const float* v_weight,
                                    const float* A_log, const float* dt_bias,
                                    float* ssm_state, const float* o_norm_w,
                                    float* out, int H,
                                    float decay_lower_bound, float eps) {
    return strata::gfx1101::cuh_bridge_a::launch_fused_gdp_t1_to_8_wave32(
        fused_in, T, q_state, q_weight, k_state, k_weight, v_state, v_weight,
        A_log, dt_bias, ssm_state, o_norm_w, out, H, decay_lower_bound, eps);
}
#endif

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!dst || !src || !index) { std::fprintf(stderr, "copy_indexed: null pointer\n"); std::exit(1); }
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler.  Pdl: launched inside a PDL
// stretch, the stamp lets the next kernel launch at once and takes its time when the one before it has finished.
namespace {
template <bool Pdl>
__global__ void __launch_bounds__(1) gpu_stamp_kernel(unsigned long long* buf, int i) {
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
    buf[i] = strata_now_ns();
}
}  // namespace
namespace {
__global__ void __launch_bounds__(32) noop_kernel() {}
}  // namespace
void gpu_noop(void* stream) {
    noop_kernel<<<1, 32, 0, (cudaStream_t) stream>>>();
    check("gpu_noop");
}
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (!buf || i < 0) return;
    if (pdl_scope()) launch_pdl(gpu_stamp_kernel<true>, dim3(1), dim3(1), 0, (cudaStream_t) stream, buf, i);
    else gpu_stamp_kernel<false><<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
    check("gpu_stamp");
}

namespace {
__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) copy_rows_strided_kernel(float4* __restrict__ dst, const float4* __restrict__ src, long long rows,
                                         int w4, int src_w4) {
    const long long total = rows * w4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / w4, c = i - r * w4;
        dst[i] = src[r * src_w4 + c];
    }
}
}  // namespace
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    if (!dst || !src || (w & 3) || (src_w & 3) || src_w < w || ((uintptr_t) dst & 15) || ((uintptr_t) src & 15)) {
        std::fprintf(stderr, "copy_rows_strided: widths must be multiples of 4 floats (src_w >= w), pointers 16-byte "
                             "aligned\n");
        std::exit(1);
    }
    const long long total = (long long) rows * (w / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 256 ? (total + 255) / 256 : 256);
    copy_rows_strided_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, rows,
                                                                         (int) (w / 4), (int) (src_w / 4));
    check("copy_rows_strided");
}

// ---- programmatic dependent launch (pdl.hpp)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;   // HIP; or a CUDA runtime without the capture-dependency query pdl_launch_ok needs
#else
    // Cache hardware/PTX capability per device (0 = unknown, -1 = unsupported, >0 = encoded (major*16 + minor) with sm_90+ PTX),
    // while evaluating STRATA_DF_PDL dynamically on every call (never cached).
    static std::atomic<int> hw_cap[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int cap = hw_cap[dev].load(std::memory_order_relaxed);
    if (cap == 0) {
        int major = 0, minor = 0;
        cudaFuncAttributes fa{};
        const bool on_attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const bool hw_ok = on_attr &&
                           strata::cc_major_of(major) >= 9 &&
                           cudaFuncGetAttributes(&fa, gpu_stamp_kernel<true>) == cudaSuccess && fa.ptxVersion >= 90 &&
                           fa.binaryVersion >= 90;
        cudaGetLastError();
        cap = hw_ok ? ((major << 4) | (minor & 0xf)) : -1;
        hw_cap[dev].store(cap, std::memory_order_relaxed);
    }
    if (cap < 0) return false;
    static const int env_mode = env_tristate("STRATA_DF_PDL");
    if (env_mode == 0) return false;
    if (env_mode > 0) return true;
    return strata::sm12x_default(cap >> 4, cap & 0xf, strata::kGb10DfPdl);
#endif
}

#if !defined(__HIPCC__)
bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel; (void) stream;
    return false;
#else
    // the kernel's own code is sm_90+ (each kernel checked once per device: its PTX, or a JIT from older PTX, decides)
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen)
            if (e.first.first == kernel && e.first.second == dev) { found = true; ok = e.second; break; }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    // every node the next captured node will depend on is a kernel (CUDA allows a programmatic edge only between two
    // kernel nodes): never after a memcpy, memset, host or event node.  A join of branches gives several kernels, a
    // programmatic edge from each; STRATA_DF_PDL=2 allows a single predecessor only.
    static const int mode = vk_parse_env_int("STRATA_DF_PDL", 1);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) { cudaGetLastError(); return false; }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) { cudaGetLastError(); return false; }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}
#endif

}  // namespace strata::kernels
