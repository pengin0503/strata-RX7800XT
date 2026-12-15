// src/kernels/cuda/kv_q8.cu - see include/strata/kernels/kv_q8.hpp.
// PR #19 Lane 02: hardened scale clamping against zero/subnormal/NaN/Inf, Wave32 coalesced loads &
// ROCm 10.2 (gfx1101) 64-bit warp-mask portability without HIP Graphs.
// R37 Lane 08: vectorized float4/uint4 loads/stores, 2-groups-per-Wave32 DPP append, 16-wide & 8-wide
// gather on gfx1101, non-temporal cold KV loads & host-mirror NT stores, lock-free atomic env cache.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_mall_hint.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/kv_cold_store.cuh"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
#error "STRATA_KV_FP8=1 is forbidden: KV FP8 is permanently disabled by Round 3 invariant."
#endif

namespace strata::kernels {
namespace {

// FP16 representable finite bounds for Q8 group scale:
// - kQ8Fp16MinSubnormal = 2^-24 (smallest positive fp16 subnormal)
// - kQ8Fp16MaxFinite = 515.5f so 127 * scale <= 65468.5 <= 65504.0f (max finite fp16 on dequantization)
constexpr float kQ8Fp16MinSubnormal = 5.960464477539063e-8f;
constexpr float kQ8Fp16MaxFinite    = 515.5f;    // 127 * 515.5 == 65468.5 <= 65504 (max finite fp16 on dequant)

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define STRATA_KVQ8_HAS_NT_LOAD 1
#endif
#if __has_builtin(__builtin_nontemporal_store)
#define STRATA_KVQ8_HAS_NT_STORE 1
#endif
#endif
#endif
#ifndef STRATA_KVQ8_HAS_NT_LOAD
#define STRATA_KVQ8_HAS_NT_LOAD 0
#endif
#ifndef STRATA_KVQ8_HAS_NT_STORE
#define STRATA_KVQ8_HAS_NT_STORE 0
#endif

#if STRATA_KVQ8_HAS_NT_LOAD
using kvq8_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using kvq8_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
#endif

// Single-instruction 128-bit / 64-bit non-temporal loads on gfx1101 (global_load_b128/b64 slc)
// and __ldcs on CUDA sm_86 so cold KV gathers do not evict hot model weights from 64 MiB MALL.
template <bool NT>
__device__ __forceinline__ uint4 kvq8_load_u4(const uint4* ptr) {
    if constexpr (NT) {
#if STRATA_KVQ8_HAS_NT_LOAD
        const kvq8_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const kvq8_u32x4*>(ptr));
        return make_uint4(v[0], v[1], v[2], v[3]);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return kv_load_u4<true>(ptr);
#endif
    } else {
        return __ldg(ptr);
    }
}

template <bool NT>
__device__ __forceinline__ uint2 kvq8_load_u2(const uint2* ptr) {
    if constexpr (NT) {
#if STRATA_KVQ8_HAS_NT_LOAD
        const kvq8_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const kvq8_u32x2*>(ptr));
        return make_uint2(v[0], v[1]);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return kv_load_u2<true>(ptr);
#endif
    } else {
        return __ldg(ptr);
    }
}

// Non-temporal store helper for write-only PCIe host mirror buffers (avoids MALL write-allocate).
template <typename T>
__device__ __forceinline__ void kvq8_nt_store(T* ptr, T val) {
#if STRATA_KVQ8_HAS_NT_STORE
    __builtin_nontemporal_store(val, ptr);
#else
    *ptr = val;
#endif
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim <= 0 || s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_q8: %s: head_dim %lld must be a positive multiple of %d\n", what,
                     (long long) s.head_dim, KV_Q8_GROUP);
        std::exit(1);
    }
}

__device__ __forceinline__ float sanitize_finite(float x) {
    return isfinite(x) ? x : 0.0f;
}

__device__ __forceinline__ float clamp_q8_scale(float scale) {
    if (!isfinite(scale) || scale < kQ8Fp16MinSubnormal) return 0.0f;
    return scale > kQ8Fp16MaxFinite ? kQ8Fp16MaxFinite : scale;
}

__device__ __forceinline__ int8_t quantize_q8_elem(float x, float sf, bool valid_sf) {
    if (!valid_sf) return 0;
    int q = __float2int_rn(x / sf);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<int8_t>(q);
}

// Lane 16 (Shelf KV Append + Q8 fusion port to RDNA3 gfx1101): default ON on HIP, opt-out via STRATA_SHELF_KV_FUSE=0.
bool shelf_kv_fuse_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_SHELF_KV_FUSE");
        if (e == nullptr || e[0] == '\0') {
            v = 1;
        } else {
            char* end = nullptr;
            const long parsed = std::strtol(e, &end, 10);
            v = (end != e && parsed == 0) ? 0 : 1;
        }
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
#else
    return false;
#endif
}

// Lock-free atomic env parser for STRATA_Q8_GATHER_WIDE (default ON = 1; =0 disables wide/x16 gather for A/B).
bool q8_gather_wide_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_Q8_GATHER_WIDE");
        if (e == nullptr || e[0] == '\0') {
            v = 1;
        } else {
            char* end = nullptr;
            const long parsed = std::strtol(e, &end, 10);
            v = (end != e && parsed == 0) ? 0 : 1;
        }
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

// Cold-KV MALL policy for kv_gather_q8_step:
// - Hot sets (<= 52 MiB safe cap): always cached (__ldg) so active KV stays in 64 MiB MALL.
// - Cold sets (> 52 MiB): on gfx1101 (__HIP_PLATFORM_AMD__), default ON to prevent long-context
//   KV gathers from evicting hot weights from 64 MiB MALL unless STRATA_UNIVERSAL_KV_MALL_HINT=0;
//   on CUDA, follows kv_mall_stream_nt(kv_bytes).
bool kv_q8_nt_stream_on(uint64_t kv_bytes) noexcept {
    if (kv_bytes <= kUniversalKvMallSafeCapBytes) return false;
#if defined(__HIP_PLATFORM_AMD__)
    const char* e = std::getenv(kEnvUniversalKvMallHint);
    if (e == nullptr || e[0] == '\0') return true;
    return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N');
#else
    return kv_mall_stream_nt(kv_bytes);
#endif
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 32 threads (1 Wave32), 2 values each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's.
// R28: Single-Wave32 (32 threads = KV_Q8_GROUP / 2) barrier-free float2 load + uint16_t packed store (zero LDS).
template <bool MULTI = false>
__global__ void __launch_bounds__(KV_Q8_GROUP / 2, 8)
kv_append_q8_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                    int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                    int cur_stride = 0) {
    static_assert(KV_Q8_GROUP == 64, "kv_append_q8_kernel single-Wave32 path expects KV_Q8_GROUP == 64");
    if constexpr (MULTI) {
        const int j = blockIdx.z >> 1;
        step += (size_t) j * step_stride; kcur += (size_t) j * cur_stride; vcur += (size_t) j * cur_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    if (pos < 0) return;
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1;
    const int groups = head_dim / KV_Q8_GROUP;
    const float* src = is_v ? vcur : kcur;
    const size_t base = (size_t) h * head_dim + (size_t) g * KV_Q8_GROUP + (size_t) (t << 1);
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src + base));
    const float x0 = sanitize_finite(v2.x);
    const float x1 = sanitize_finite(v2.y);
    // max |x| over the 64 values: single in-register Wave32 DPP reduction (zero LDS, zero barrier).
    const float amax = strata::core::wave32_reduce_max_f32(fmaxf(fabsf(x0), fabsf(x1)));
    const uint16_t sbits = f16_from_f32(clamp_q8_scale(amax / 127.0f));
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    const bool valid_sf = (sf > 0.0f && isfinite(sf));
    int8_t c0 = quantize_q8_elem(x0, sf, valid_sf);
    int8_t c1 = quantize_q8_elem(x1, sf, valid_sf);
    const bool ps4 = (page_size == 4);
    const long long pos_blk = ps4 ? (pos >> 2) : (pos / page_size);
    const long long pos_off = ps4 ? (pos & 3) : (pos % page_size);
    const long long host_row = (pos_blk * kv_heads + h) * page_size + pos_off;
    int8_t* hq = is_v ? host.v_q : host.k_q;
    uint16_t* hs = is_v ? host.v_scale : host.k_scale;
    // A cold write rounds once for BOTH the host and live slot. Pack (c0, c1) in-register (zero shuffle).
    if (host.cold.active() && hq != nullptr) {
        const uint64_t off = (uint64_t) host_row * head_dim + (uint64_t) g * KV_Q8_GROUP + (uint64_t) (t << 1);
        if (host.cold.contains(off)) {
            const int n0 = kv_q4_nibble(c0);
            const int n1 = kv_q4_nibble(c1);
            kvq8_nt_store(reinterpret_cast<uint8_t*>(hq) + host.cold.offset(off), kv_q4_pair(n0, n1));
            c0 = kv_q4_expand(n0);
            c1 = kv_q4_expand(n1);
        } else {
            const uint16_t raw2 = static_cast<uint16_t>(static_cast<uint8_t>(c0)) |
                                  static_cast<uint16_t>(static_cast<uint16_t>(static_cast<uint8_t>(c1)) << 8);
            kvq8_nt_store(reinterpret_cast<uint16_t*>(hq + host.cold.offset(off)), raw2);
        }
    }
    const uint16_t packed = static_cast<uint16_t>(static_cast<uint8_t>(c0)) |
                            static_cast<uint16_t>(static_cast<uint16_t>(static_cast<uint8_t>(c1)) << 8);
    // KV streaming: mirror to the VRAM page only if the block is resident
    const long long page = (long long) __ldg(table + pos_blk);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + pos_off;
        reinterpret_cast<uint16_t*>((is_v ? v_q : k_q) + row * head_dim + g * KV_Q8_GROUP)[t] = packed;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (hq != nullptr && hs != nullptr) {
        if (!host.cold.active()) {
            kvq8_nt_store(reinterpret_cast<uint16_t*>(hq + host_row * head_dim + g * KV_Q8_GROUP) + t, packed);
        }
        if (t == 0) kvq8_nt_store(hs + host_row * groups + g, sbits);
    }
}

// R37 Lane 08: Vectorized 2-groups-per-Wave32 (32 threads) append kernel for head_dim % 128 == 0.
// Each thread loads float4 (16B, global_load_b128), runs a 4-step 16-lane Wave32 DPP max reduction
// (zero LDS, zero barrier, zero permlanex16), and stores packed uint32_t (128B coalesced per Wave32).
// Halves launched grid blocks vs 2-wide and is bit-exact (fmaxf over finite non-negative values is associative).
template <bool MULTI = false>
__global__ void __launch_bounds__(32, 8)
kv_append_q8_x4_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                       uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                       const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                       const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                       int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                       int cur_stride = 0) {
    static_assert(KV_Q8_GROUP == 64, "kv_append_q8_x4_kernel expects KV_Q8_GROUP == 64");
    if constexpr (MULTI) {
        const int j = blockIdx.z >> 1;
        step += (size_t) j * step_stride; kcur += (size_t) j * cur_stride; vcur += (size_t) j * cur_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    if (pos < 0) return;
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int sub_g = t >> 4;          // 0 for lanes 0..15, 1 for lanes 16..31
    const int lane16 = t & 15;         // 0..15 within each 64-value group
    const int g = (blockIdx.y << 1) + sub_g;
    const bool is_v = MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1;
    const int groups = head_dim / KV_Q8_GROUP;
    const float* src = is_v ? vcur : kcur;
    const size_t base = (size_t) h * head_dim + (size_t) g * KV_Q8_GROUP + (size_t) (lane16 << 2);
    const float4 v4 = __ldg(reinterpret_cast<const float4*>(src + base));
    const float x0 = sanitize_finite(v4.x);
    const float x1 = sanitize_finite(v4.y);
    const float x2 = sanitize_finite(v4.z);
    const float x3 = sanitize_finite(v4.w);
    // 16-lane half-wave DPP max reduction (XOR 8 -> 4 -> 2 -> 1 stays strictly inside lanes 0..15 / 16..31).
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<8>(amax));
    amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<4>(amax));
    amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<2>(amax));
    amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<1>(amax));
    const uint16_t sbits = f16_from_f32(clamp_q8_scale(amax / 127.0f));
    const float sf = f32_from_f16(sbits);
    const bool valid_sf = (sf > 0.0f && isfinite(sf));
    int8_t c0 = quantize_q8_elem(x0, sf, valid_sf);
    int8_t c1 = quantize_q8_elem(x1, sf, valid_sf);
    int8_t c2 = quantize_q8_elem(x2, sf, valid_sf);
    int8_t c3 = quantize_q8_elem(x3, sf, valid_sf);
    const bool ps4 = (page_size == 4);
    const long long pos_blk = ps4 ? (pos >> 2) : (pos / page_size);
    const long long pos_off = ps4 ? (pos & 3) : (pos % page_size);
    const long long host_row = (pos_blk * kv_heads + h) * page_size + pos_off;
    int8_t* hq = is_v ? host.v_q : host.k_q;
    uint16_t* hs = is_v ? host.v_scale : host.k_scale;
    if (host.cold.active() && hq != nullptr) {
        const uint64_t off = (uint64_t) host_row * head_dim + (uint64_t) g * KV_Q8_GROUP + (uint64_t) (lane16 << 2);
        if (host.cold.contains(off)) {
            const int n0 = kv_q4_nibble(c0), n1 = kv_q4_nibble(c1);
            const int n2 = kv_q4_nibble(c2), n3 = kv_q4_nibble(c3);
            const uint16_t pair2 = static_cast<uint16_t>(kv_q4_pair(n0, n1)) |
                                   static_cast<uint16_t>(static_cast<uint16_t>(kv_q4_pair(n2, n3)) << 8);
            kvq8_nt_store(reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(hq) + host.cold.offset(off)), pair2);
            c0 = kv_q4_expand(n0);
            c1 = kv_q4_expand(n1);
            c2 = kv_q4_expand(n2);
            c3 = kv_q4_expand(n3);
        } else {
            const uint32_t raw4 = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
            kvq8_nt_store(reinterpret_cast<uint32_t*>(hq + host.cold.offset(off)), raw4);
        }
    }
    const uint32_t packed4 = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                             (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                             (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                             (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
    const long long page = (long long) __ldg(table + pos_blk);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + pos_off;
        reinterpret_cast<uint32_t*>((is_v ? v_q : k_q) + row * head_dim + g * KV_Q8_GROUP)[lane16] = packed4;
        if (lane16 == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (hq != nullptr && hs != nullptr) {
        if (!host.cold.active()) {
            kvq8_nt_store(reinterpret_cast<uint32_t*>(hq + host_row * head_dim + g * KV_Q8_GROUP) + lane16, packed4);
        }
        if (lane16 == 0) kvq8_nt_store(hs + host_row * groups + g, sbits);
    }
}

// Lane 16 Shelf-fused Q8 append:
// - !SINGLE_PLANE: 64-thread (2-Wave32) CTA fuses K (warp 0) and V (warp 1) with 0 B LDS and 0 barriers.
// - SINGLE_PLANE:  32-thread (1-Wave32) CTA eliminates the duplicate 2nd plane in K8V4 hybrid mode (k_q == v_q).
// - FULL_HEAD:     loops over both 128-value group-pairs of a 256-dim head in 1 CTA (4x fewer step/page loads).
template <bool MULTI, bool SINGLE_PLANE, bool FULL_HEAD>
__global__ void __launch_bounds__(SINGLE_PLANE ? 32 : 64, SINGLE_PLANE ? 8 : 4)
kv_append_q8_shelf_fused_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                                int cur_stride = 0) {
    static_assert(KV_Q8_GROUP == 64, "kv_append_q8_shelf_fused_kernel expects KV_Q8_GROUP == 64");
    if constexpr (MULTI) {
        const int j = (int) blockIdx.z;
        step += (size_t) j * step_stride;
        kcur += (size_t) j * cur_stride;
        vcur += (size_t) j * cur_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    if (pos < 0) return;
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool is_v = SINGLE_PLANE ? false : (tid >= 32);
    const int lane = tid & 31;
    const int sub_g = lane >> 4;
    const int lane16 = lane & 15;
    const int groups = head_dim / KV_Q8_GROUP;
    const float* src = is_v ? vcur : kcur;
    const bool ps4 = (page_size == 4);
    const long long pos_blk = ps4 ? (pos >> 2) : (pos / page_size);
    const long long pos_off = ps4 ? (pos & 3) : (pos % page_size);
    const long long host_row = (pos_blk * kv_heads + h) * page_size + pos_off;
    const long long page = (long long) __ldg(table + pos_blk);
    const long long vram_row = (page >= 0) ? ((page * kv_heads + h) * page_size + pos_off) : -1LL;
    int8_t* const vram_q = is_v ? v_q : k_q;
    uint16_t* const vram_s = is_v ? v_scale : k_scale;
    int8_t* const hq = is_v ? host.v_q : host.k_q;
    uint16_t* const hs = is_v ? host.v_scale : host.k_scale;

    const int gp_begin = FULL_HEAD ? 0 : (int) blockIdx.y;
    const int gp_end = FULL_HEAD ? (groups >> 1) : (gp_begin + 1);
    for (int gp = gp_begin; gp < gp_end; ++gp) {
        const int g = (gp << 1) + sub_g;
        const size_t base = (size_t) h * head_dim + (size_t) g * KV_Q8_GROUP + (size_t) (lane16 << 2);
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(src + base));
        const float x0 = sanitize_finite(v4.x);
        const float x1 = sanitize_finite(v4.y);
        const float x2 = sanitize_finite(v4.z);
        const float x3 = sanitize_finite(v4.w);
        float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<8>(amax));
        amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<4>(amax));
        amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<2>(amax));
        amax = fmaxf(amax, strata::core::wave32_shfl_xor_f32<1>(amax));
        const uint16_t sbits = f16_from_f32(clamp_q8_scale(amax / 127.0f));
        const float sf = f32_from_f16(sbits);
        const bool valid_sf = (sf > 0.0f && isfinite(sf));
        int8_t c0 = quantize_q8_elem(x0, sf, valid_sf);
        int8_t c1 = quantize_q8_elem(x1, sf, valid_sf);
        int8_t c2 = quantize_q8_elem(x2, sf, valid_sf);
        int8_t c3 = quantize_q8_elem(x3, sf, valid_sf);
        if (host.cold.active() && hq != nullptr) {
            const uint64_t off = (uint64_t) host_row * head_dim + (uint64_t) g * KV_Q8_GROUP + (uint64_t) (lane16 << 2);
            if (host.cold.contains(off)) {
                const int n0 = kv_q4_nibble(c0), n1 = kv_q4_nibble(c1);
                const int n2 = kv_q4_nibble(c2), n3 = kv_q4_nibble(c3);
                const uint16_t pair2 = static_cast<uint16_t>(kv_q4_pair(n0, n1)) |
                                       static_cast<uint16_t>(static_cast<uint16_t>(kv_q4_pair(n2, n3)) << 8);
                kvq8_nt_store(reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(hq) + host.cold.offset(off)), pair2);
                c0 = kv_q4_expand(n0);
                c1 = kv_q4_expand(n1);
                c2 = kv_q4_expand(n2);
                c3 = kv_q4_expand(n3);
            } else {
                const uint32_t raw4 = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
                kvq8_nt_store(reinterpret_cast<uint32_t*>(hq + host.cold.offset(off)), raw4);
            }
        }
        const uint32_t packed4 = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                                 (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                 (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                 (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
        if (page >= 0) {
            reinterpret_cast<uint32_t*>(vram_q + vram_row * head_dim + g * KV_Q8_GROUP)[lane16] = packed4;
            if (lane16 == 0) vram_s[vram_row * groups + g] = sbits;
        }
        if (hq != nullptr && hs != nullptr) {
            if (!host.cold.active()) {
                kvq8_nt_store(reinterpret_cast<uint32_t*>(hq + host_row * head_dim + g * KV_Q8_GROUP) + lane16, packed4);
            }
            if (lane16 == 0) kvq8_nt_store(hs + host_row * groups + g, sbits);
        }
    }
}

// One thread = 4 consecutive values of one cell and head (128B coalesced load / 256B store per Wave32).
template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    const bool ps4 = (page_size == 4);
    const int cell = __ldg(ids + id);
    const long long page = (cell >= 0) ? (long long) __ldg(table + (ps4 ? (cell >> 2) : (cell / page_size))) : -1LL;
    if (page < 0) {
        const ushort4 zero4 = {0u, 0u, 0u, 0u};
        reinterpret_cast<ushort4*>(k_scratch)[dst] = zero4;
        reinterpret_cast<ushort4*>(v_scratch)[dst] = zero4;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (ps4 ? (cell & 3) : (cell % page_size));
    const int d = q4 * 4;
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(k_scale + row * groups + d / KV_Q8_GROUP)));
    const float vs = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(v_scale + row * groups + d / KV_Q8_GROUP)));
    const uint32_t kraw = kv_load_u32<NT_STREAM>(reinterpret_cast<const uint32_t*>(k_q + row * head_dim) + q4);
    const uint32_t vraw = kv_load_u32<NT_STREAM>(reinterpret_cast<const uint32_t*>(v_q + row * head_dim) + q4);
    char4 kc, vc;
    __builtin_memcpy(&kc, &kraw, sizeof(kc));
    __builtin_memcpy(&vc, &vraw, sizeof(vc));
    const ushort4 ko = {f16_from_f32((float) kc.x * ks), f16_from_f32((float) kc.y * ks),
                        f16_from_f32((float) kc.z * ks), f16_from_f32((float) kc.w * ks)};
    const ushort4 vo = {f16_from_f32((float) vc.x * vs), f16_from_f32((float) vc.y * vs),
                        f16_from_f32((float) vc.z * vs), f16_from_f32((float) vc.w * vs)};
    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

__device__ __forceinline__ uint32_t q8_pair_to_f16x2(const int8_t* c, float s) {
    return (uint32_t) f16_from_f32((float) c[0] * s) | ((uint32_t) f16_from_f32((float) c[1] * s) << 16);
}

// One thread = 8 consecutive values of one cell and head: 8-byte uint2 load (NT on cold KV) and 16-byte uint4 store.
// Bitwise identical to the 4-wide kernel: all 8 values share one 64-value group scale.
template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_wide_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                         const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                         const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                         const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                         uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 8;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q8 = rem - h * per;
    const long long dst = (id * kv_heads + h) * (long long) per + q8;
    const bool ps4 = (page_size == 4);
    const int cell = __ldg(ids + id);
    const long long page = (cell >= 0) ? (long long) __ldg(table + (ps4 ? (cell >> 2) : (cell / page_size))) : -1LL;
    if (page < 0) {
        const uint4 zero4 = {0u, 0u, 0u, 0u};
        reinterpret_cast<uint4*>(k_scratch)[dst] = zero4;
        reinterpret_cast<uint4*>(v_scratch)[dst] = zero4;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (ps4 ? (cell & 3) : (cell % page_size));
    const int d = q8 * 8;                    // 8 divides KV_Q8_GROUP, so all 8 values share the group's scale
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(k_scale + row * groups + d / KV_Q8_GROUP)));
    const float vs = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(v_scale + row * groups + d / KV_Q8_GROUP)));
    const uint2 kraw = kvq8_load_u2<NT_STREAM>(reinterpret_cast<const uint2*>(k_q + row * head_dim + d));
    const uint2 vraw = kvq8_load_u2<NT_STREAM>(reinterpret_cast<const uint2*>(v_q + row * head_dim + d));
    const int8_t* kc = reinterpret_cast<const int8_t*>(&kraw);
    const int8_t* vc = reinterpret_cast<const int8_t*>(&vraw);
    const uint4 ko = {q8_pair_to_f16x2(kc + 0, ks), q8_pair_to_f16x2(kc + 2, ks),
                      q8_pair_to_f16x2(kc + 4, ks), q8_pair_to_f16x2(kc + 6, ks)};
    const uint4 vo = {q8_pair_to_f16x2(vc + 0, vs), q8_pair_to_f16x2(vc + 2, vs),
                      q8_pair_to_f16x2(vc + 4, vs), q8_pair_to_f16x2(vc + 6, vs)};
    reinterpret_cast<uint4*>(k_scratch)[dst] = ko;
    reinterpret_cast<uint4*>(v_scratch)[dst] = vo;
}

// R37 Lane 08: One thread = 16 consecutive values of one cell and head:
// single 16-byte uint4 load (global_load_b128, NT on cold KV) + two 16-byte uint4 stores (global_store_b128).
// Cuts ids/table/scale loads and launched blocks by 4x vs 4-wide (2x vs 8-wide); bit-exact Delta-KLD = 0.0.
template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_x16_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                        const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                        const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                        uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 16;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q16 = rem - h * per;
    const long long dst2 = ((id * kv_heads + h) * (long long) per + q16) * 2;
    const bool ps4 = (page_size == 4);
    const int cell = __ldg(ids + id);
    const long long page = (cell >= 0) ? (long long) __ldg(table + (ps4 ? (cell >> 2) : (cell / page_size))) : -1LL;
    if (page < 0) {
        const uint4 zero4 = {0u, 0u, 0u, 0u};
        reinterpret_cast<uint4*>(k_scratch)[dst2 + 0] = zero4;
        reinterpret_cast<uint4*>(k_scratch)[dst2 + 1] = zero4;
        reinterpret_cast<uint4*>(v_scratch)[dst2 + 0] = zero4;
        reinterpret_cast<uint4*>(v_scratch)[dst2 + 1] = zero4;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (ps4 ? (cell & 3) : (cell % page_size));
    const int d = q16 * 16;                  // 16 divides KV_Q8_GROUP (64), so all 16 values share one scale
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(k_scale + row * groups + d / KV_Q8_GROUP)));
    const float vs = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(v_scale + row * groups + d / KV_Q8_GROUP)));
    const uint4 kraw = kvq8_load_u4<NT_STREAM>(reinterpret_cast<const uint4*>(k_q + row * head_dim + d));
    const uint4 vraw = kvq8_load_u4<NT_STREAM>(reinterpret_cast<const uint4*>(v_q + row * head_dim + d));
    const int8_t* kc = reinterpret_cast<const int8_t*>(&kraw);
    const int8_t* vc = reinterpret_cast<const int8_t*>(&vraw);
    const uint4 ko0 = {q8_pair_to_f16x2(kc + 0, ks),  q8_pair_to_f16x2(kc + 2, ks),
                       q8_pair_to_f16x2(kc + 4, ks),  q8_pair_to_f16x2(kc + 6, ks)};
    const uint4 ko1 = {q8_pair_to_f16x2(kc + 8, ks),  q8_pair_to_f16x2(kc + 10, ks),
                       q8_pair_to_f16x2(kc + 12, ks), q8_pair_to_f16x2(kc + 14, ks)};
    const uint4 vo0 = {q8_pair_to_f16x2(vc + 0, vs),  q8_pair_to_f16x2(vc + 2, vs),
                       q8_pair_to_f16x2(vc + 4, vs),  q8_pair_to_f16x2(vc + 6, vs)};
    const uint4 vo1 = {q8_pair_to_f16x2(vc + 8, vs),  q8_pair_to_f16x2(vc + 10, vs),
                       q8_pair_to_f16x2(vc + 12, vs), q8_pair_to_f16x2(vc + 14, vs)};
    reinterpret_cast<uint4*>(k_scratch)[dst2 + 0] = ko0;
    reinterpret_cast<uint4*>(k_scratch)[dst2 + 1] = ko1;
    reinterpret_cast<uint4*>(v_scratch)[dst2 + 0] = vo0;
    reinterpret_cast<uint4*>(v_scratch)[dst2 + 1] = vo1;
}

__device__ __forceinline__ int kvq8_bcast_halfwave_i32(int v, int lane) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl(v, lane & ~15, 32);
#else
    return __shfl_sync(0xffffffffu, v, lane & ~15, 32);
#endif
}

// Lane 16 Shelf-fused Q8 x16 gather for head_dim == 256 (per == 16 lanes = half-Wave32 per (id, head)):
// lane16 == 0 loads cell/page and broadcasts across the 16 lanes; SINGLE_PLANE deduplicates K8V4 hybrid gathers.
template <bool NT_STREAM, bool SINGLE_PLANE>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_shelf_x16_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                              const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                              const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                              const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                              uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    constexpr int per = 16;  // head_dim == 256 -> 16 threads x 16 values/thread
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int lane = (int) (threadIdx.x & 31);
    const int lane16 = lane & 15;
    const long long head_idx = i >> 4;
    const long long id = head_idx / kv_heads;
    const int h = (int) (head_idx % kv_heads);
    const long long dst2 = i * 2;
    const bool ps4 = (page_size == 4);
    int cell = 0;
    int page32 = -1;
    if (lane16 == 0) {
        cell = __ldg(ids + id);
        if (cell >= 0) page32 = __ldg(table + (ps4 ? (cell >> 2) : (cell / page_size)));
    }
    cell = kvq8_bcast_halfwave_i32(cell, lane);
    const long long page = (long long) kvq8_bcast_halfwave_i32(page32, lane);
    if (page < 0) {
        const uint4 zero4 = {0u, 0u, 0u, 0u};
        reinterpret_cast<uint4*>(k_scratch)[dst2 + 0] = zero4;
        reinterpret_cast<uint4*>(k_scratch)[dst2 + 1] = zero4;
        if constexpr (!SINGLE_PLANE) {
            reinterpret_cast<uint4*>(v_scratch)[dst2 + 0] = zero4;
            reinterpret_cast<uint4*>(v_scratch)[dst2 + 1] = zero4;
        }
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (ps4 ? (cell & 3) : (cell % page_size));
    const int d = lane16 * 16;
    const int g = lane16 >> 2;
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(k_scale + row * groups + g)));
    const uint4 kraw = kvq8_load_u4<NT_STREAM>(reinterpret_cast<const uint4*>(k_q + row * head_dim + d));
    const int8_t* kc = reinterpret_cast<const int8_t*>(&kraw);
    const uint4 ko0 = {q8_pair_to_f16x2(kc + 0, ks),  q8_pair_to_f16x2(kc + 2, ks),
                       q8_pair_to_f16x2(kc + 4, ks),  q8_pair_to_f16x2(kc + 6, ks)};
    const uint4 ko1 = {q8_pair_to_f16x2(kc + 8, ks),  q8_pair_to_f16x2(kc + 10, ks),
                       q8_pair_to_f16x2(kc + 12, ks), q8_pair_to_f16x2(kc + 14, ks)};
    reinterpret_cast<uint4*>(k_scratch)[dst2 + 0] = ko0;
    reinterpret_cast<uint4*>(k_scratch)[dst2 + 1] = ko1;
    if constexpr (!SINGLE_PLANE) {
        const float vs = sanitize_finite(f32_from_f16(kv_load_u16<NT_STREAM>(v_scale + row * groups + g)));
        const uint4 vraw = kvq8_load_u4<NT_STREAM>(reinterpret_cast<const uint4*>(v_q + row * head_dim + d));
        const int8_t* vc = reinterpret_cast<const int8_t*>(&vraw);
        const uint4 vo0 = {q8_pair_to_f16x2(vc + 0, vs),  q8_pair_to_f16x2(vc + 2, vs),
                           q8_pair_to_f16x2(vc + 4, vs),  q8_pair_to_f16x2(vc + 6, vs)};
        const uint4 vo1 = {q8_pair_to_f16x2(vc + 8, vs),  q8_pair_to_f16x2(vc + 10, vs),
                           q8_pair_to_f16x2(vc + 12, vs), q8_pair_to_f16x2(vc + 14, vs)};
        reinterpret_cast<uint4*>(v_scratch)[dst2 + 0] = vo0;
        reinterpret_cast<uint4*>(v_scratch)[dst2 + 1] = vo1;
    }
}

#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIP_PLATFORM_AMD__)
// The current device is below sm_75 (per device: a layer split can mix cards); STRATA_Q8_GATHER_WIDE=0 turns the
// 8-wide gather off (A/B).  The wide kernel is bitwise identical, so this only decides speed.  Mirrors
// qsa_decode_attn.cu's pre75_attn.
bool pre75_q8_gather() {
    if (!q8_gather_wide_enabled()) return false;
    static std::atomic<int> cc[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int st = cc[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        st = 10 * major + minor;
        cc[dev].store(st, std::memory_order_release);
    }
    return st < 75;
}
#endif  // STRATA_EXPERIMENTAL_SM60 && !__HIP_PLATFORM_AMD__

bool can_append_x4(const int8_t* k_q, const int8_t* v_q, const float* kcur, const float* vcur,
                   const QsaShapes& s, const KvHostPools* host) noexcept {
    if ((s.head_dim % (2 * KV_Q8_GROUP)) != 0) return false;
    if ((((reinterpret_cast<uintptr_t>(kcur) | reinterpret_cast<uintptr_t>(vcur)) & 15u) != 0u)) return false;
    if ((((reinterpret_cast<uintptr_t>(k_q) | reinterpret_cast<uintptr_t>(v_q)) & 3u) != 0u)) return false;
    if (host != nullptr) {
        if (host->k_q != nullptr && (reinterpret_cast<uintptr_t>(host->k_q) & 3u) != 0u) return false;
        if (host->v_q != nullptr && (reinterpret_cast<uintptr_t>(host->v_q) & 3u) != 0u) return false;
    }
    return true;
}

}  // namespace

void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8");
    if (can_append_x4(k_q, v_q, kcur, vcur, s, host)) {
        if (shelf_kv_fuse_enabled()) {
            const bool single_plane =
                (k_q == v_q && k_scale == v_scale && kcur == vcur &&
                 (host == nullptr || (host->k_q == host->v_q && host->k_scale == host->v_scale)));
            const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / (2 * KV_Q8_GROUP)), 1u);
            if (single_plane) {
                kv_append_q8_shelf_fused_kernel<false, true, false><<<grid, 32, 0, (cudaStream_t) stream>>>(
                    k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                    (int) s.page_size, host ? *host : KvHostPools{});
            } else {
                kv_append_q8_shelf_fused_kernel<false, false, false><<<grid, 64, 0, (cudaStream_t) stream>>>(
                    k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                    (int) s.page_size, host ? *host : KvHostPools{});
            }
            check("kv_append_q8 shelf fused launch");
            return;
        }
        const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / (2 * KV_Q8_GROUP)), 2);
        kv_append_q8_x4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, host ? *host : KvHostPools{});
        check("kv_append_q8_x4 launch");
        return;
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), 2);
    kv_append_q8_kernel<<<grid, KV_Q8_GROUP / 2, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q8 launch");
}

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q8 (steps)");
    if (n_tok < 1) return;
    if (n_tok > 32767) {
        std::fprintf(stderr, "kv_q8: kv_append_q8 (steps): n_tok %d exceeds max gridDim.z/2 (32767)\n", n_tok);
        std::exit(1);
    }
    if ((cur_stride & 3) == 0 && can_append_x4(k_q, v_q, kcur, vcur, s, host)) {
        if (shelf_kv_fuse_enabled()) {
            const bool single_plane =
                (k_q == v_q && k_scale == v_scale && kcur == vcur &&
                 (host == nullptr || (host->k_q == host->v_q && host->k_scale == host->v_scale)));
            const bool full_head = ((int64_t) n_tok * s.n_head_kv >= 16);
            const unsigned grid_y = full_head ? 1u : (unsigned) (s.head_dim / (2 * KV_Q8_GROUP));
            const dim3 grid((unsigned) s.n_head_kv, grid_y, (unsigned) n_tok);
            const KvHostPools h = host ? *host : KvHostPools{};
            if (single_plane) {
                if (full_head) {
                    kv_append_q8_shelf_fused_kernel<true, true, true><<<grid, 32, 0, (cudaStream_t) stream>>>(
                        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                        (int) s.page_size, h, step_stride, cur_stride);
                } else {
                    kv_append_q8_shelf_fused_kernel<true, true, false><<<grid, 32, 0, (cudaStream_t) stream>>>(
                        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                        (int) s.page_size, h, step_stride, cur_stride);
                }
            } else {
                if (full_head) {
                    kv_append_q8_shelf_fused_kernel<true, false, true><<<grid, 64, 0, (cudaStream_t) stream>>>(
                        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                        (int) s.page_size, h, step_stride, cur_stride);
                } else {
                    kv_append_q8_shelf_fused_kernel<true, false, false><<<grid, 64, 0, (cudaStream_t) stream>>>(
                        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                        (int) s.page_size, h, step_stride, cur_stride);
                }
            }
            check("kv_append_q8 shelf fused (steps) launch");
            return;
        }
        const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / (2 * KV_Q8_GROUP)), (unsigned) (2 * n_tok));
        kv_append_q8_x4_kernel<true><<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride);
        check("kv_append_q8_x4 (steps) launch");
        return;
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
    kv_append_q8_kernel<true><<<grid, KV_Q8_GROUP / 2, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride);
    check("kv_append_q8 (steps) launch");
}

void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q8");
    if (max_ids <= 0) return;
    const uint64_t bytes_per_cell = 2ULL * (static_cast<uint64_t>(s.head_dim) +
                                            static_cast<uint64_t>(s.head_dim / KV_Q8_GROUP) * 2ULL);
    const uint64_t kv_bytes = estimate_kv_working_set_bytes(1, max_ids, s.n_head_kv, bytes_per_cell);
    const bool nt_stream = kv_q8_nt_stream_on(kv_bytes);
    auto calc_blocks = [&](int vec_w, const char* tag) -> unsigned {
        const long long blocks_ll = (max_ids * s.n_head_kv * (s.head_dim / vec_w) + 255) / 256;
        if (blocks_ll <= 0 || blocks_ll > (long long) UINT32_MAX) {
            std::fprintf(stderr, "kv_q8: %s: grid blocks %lld out of range\n", tag, blocks_ll);
            std::exit(1);
        }
        return (unsigned) blocks_ll;
    };
#if defined(__HIP_PLATFORM_AMD__)
    if (q8_gather_wide_enabled()) {
        const bool align16 =
            (((reinterpret_cast<uintptr_t>(k_q) | reinterpret_cast<uintptr_t>(v_q) |
               reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 15u) == 0u);
        const long long total_x16 = max_ids * s.n_head_kv * (s.head_dim / 16);
        // Prefer 16-wide (uint4 load -> 2x uint4 store) once there are enough threads to saturate 60 CUs,
        // or immediately for head_dim == 256 when Shelf Wave32 half-wave broadcast / single-plane K8V4 fusion is active.
        const bool single_plane = (k_q == v_q && k_scale == v_scale && k_scratch == v_scratch);
        if (align16 && s.head_dim == 256 && shelf_kv_fuse_enabled() &&
            (single_plane || total_x16 >= 60LL * 128LL)) {
            const unsigned blocks = calc_blocks(16, "kv_gather_q8 shelf x16");
            if (single_plane) {
                (nt_stream ? kv_gather_q8_shelf_x16_kernel<true, true> : kv_gather_q8_shelf_x16_kernel<false, true>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
                    k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                    k_scratch, v_scratch);
            } else {
                (nt_stream ? kv_gather_q8_shelf_x16_kernel<true, false> : kv_gather_q8_shelf_x16_kernel<false, false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
                    k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                    k_scratch, v_scratch);
            }
            check("kv_gather_q8 shelf x16 launch");
            return;
        }
        if (align16 && total_x16 >= 60LL * 128LL) {
            const unsigned blocks = calc_blocks(16, "kv_gather_q8 x16");
            (nt_stream ? kv_gather_q8_x16_kernel<true> : kv_gather_q8_x16_kernel<false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
                k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                k_scratch, v_scratch);
            check("kv_gather_q8 x16 launch");
            return;
        }
        const bool wide_aligned =
            (((reinterpret_cast<uintptr_t>(k_q) | reinterpret_cast<uintptr_t>(v_q)) & 7u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 15u) == 0u);
        if (wide_aligned) {
            const unsigned blocks = calc_blocks(8, "kv_gather_q8 wide");
            (nt_stream ? kv_gather_q8_wide_kernel<true> : kv_gather_q8_wide_kernel<false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
                k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                k_scratch, v_scratch);
            check("kv_gather_q8 wide launch");
            return;
        }
    }
#elif defined(STRATA_EXPERIMENTAL_SM60)
    const bool wide_aligned = (((reinterpret_cast<uintptr_t>(k_q) | reinterpret_cast<uintptr_t>(v_q)) & 7u) == 0u) &&
                              (((reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 15u) == 0u);
    if (pre75_q8_gather() && wide_aligned) {
        const unsigned blocks = calc_blocks(8, "kv_gather_q8 wide");
        (nt_stream ? kv_gather_q8_wide_kernel<true> : kv_gather_q8_wide_kernel<false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
            k_scratch, v_scratch);
        check("kv_gather_q8 wide launch");
        return;
    }
#endif
    const unsigned blocks = calc_blocks(4, "kv_gather_q8");
    (nt_stream ? kv_gather_q8_kernel<true> : kv_gather_q8_kernel<false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_q8 launch");
}

}  // namespace strata::kernels
