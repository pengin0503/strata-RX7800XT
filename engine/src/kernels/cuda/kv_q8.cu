// src/kernels/cuda/kv_q8.cu - see include/strata/kernels/kv_q8.hpp.
// PR #19 Lane 02: hardened scale clamping against zero/subnormal/NaN/Inf, Wave32 coalesced loads &
// ROCm 10.2 (gfx1101) 64-bit warp-mask portability without HIP Graphs.
// R37 Lane 08: vectorized float4/uint4 loads/stores, 2-groups-per-Wave32 DPP append, 16-wide & 8-wide
// gather on gfx1101, lock-free atomic env cache.
// R51 Stream 3: eliminate RDNA3 P0 nontemporal load/store hazards in favor of MALL-preserving cached
// loads/stores on gfx1101, and skip non-resident/no-host KV writes and zero-length gathers early.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_launch_geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_mall_hint.hpp"
#include "../hip/kv_stream_disk_gfx1101.hpp"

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

// Single-instruction 128-bit / 64-bit cached loads on gfx1101 (MALL-preserving __ldg, zero
// nontemporal cache-bypass regressions on RDNA 3) and optional __ldcs on CUDA sm_86+.
template <bool NT>
__device__ __forceinline__ uint4 kvq8_load_u4(const uint4* ptr) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(ptr);
#else
    if constexpr (NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return kv_load_u4<true>(ptr);
#endif
    } else {
        return __ldg(ptr);
    }
#endif
}

template <bool NT>
__device__ __forceinline__ uint2 kvq8_load_u2(const uint2* ptr) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(ptr);
#else
    if constexpr (NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return kv_load_u2<true>(ptr);
#endif
    } else {
        return __ldg(ptr);
    }
#endif
}

// MALL-preserving cached store helper for host mirror buffers (avoids RDNA 3 nontemporal store hazard).
template <typename T>
__device__ __forceinline__ void kvq8_store_cached(T* ptr, T val) {
    *ptr = val;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim <= 0 || s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0 ||
        s.head_dim > INT32_MAX || s.n_head_kv > INT32_MAX || s.page_size > INT32_MAX) {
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

// Lock-free atomic env parser for STRATA_Q8_GATHER_WIDE (default ON = 1; =0 disables wide/x16 gather for A/B).
[[maybe_unused]] bool q8_gather_wide_enabled() noexcept {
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
// - On gfx1101 (__HIP_PLATFORM_AMD__): always use MALL-preserving cached loads (false) to avoid
//   RDNA 3 nontemporal cache-bypass regressions.
// - On CUDA: follows kv_mall_stream_nt(kv_bytes) above the 52 MiB safe cap.
bool kv_q8_nt_stream_on(uint64_t kv_bytes) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    (void) kv_bytes;
    return false;
#else
    if (kv_bytes <= kUniversalKvMallSafeCapBytes) return false;
    return kv_mall_stream_nt(kv_bytes);
#endif
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 32 threads (1 Wave32), 2 values each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's.
// R28: Single-Wave32 (32 threads = KV_Q8_GROUP / 2) barrier-free float2 load + uint16_t packed store (zero LDS).
template <bool MULTI = false, bool ALIGNED = true>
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
    const bool is_v = MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1;
    const bool ps4 = (page_size == 4);
    const long long pos_blk = ps4 ? (pos >> 2) : (pos / page_size);
    const long long pos_off = ps4 ? (pos & 3) : (pos % page_size);
    const long long page = (long long) __ldg(table + pos_blk);
    int8_t* const hq = is_v ? host.v_q : host.k_q;
    uint16_t* const hs = is_v ? host.v_scale : host.k_scale;
    const bool write_host = (hq != nullptr && (host.cold.active() || hs != nullptr));
    if (page < 0 && !write_host) return;
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const int groups = head_dim / KV_Q8_GROUP;
    const float* src = is_v ? vcur : kcur;
    const size_t base = (size_t) h * head_dim + (size_t) g * KV_Q8_GROUP + (size_t) (t << 1);
    const float2 v2 = ALIGNED ? __ldg(reinterpret_cast<const float2*>(src + base))
                               : make_float2(__ldg(src + base), __ldg(src + base + 1));
    const float x0 = sanitize_finite(v2.x);
    const float x1 = sanitize_finite(v2.y);
    // max |x| over the 64 values: single in-register Wave32 DPP reduction (zero LDS, zero barrier).
    const float amax = strata::core::wave32_reduce_max_f32(fmaxf(fabsf(x0), fabsf(x1)));
    const uint16_t sbits = f16_from_f32(clamp_q8_scale(amax / 127.0f));
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    const bool valid_sf = (sf > 0.0f && isfinite(sf));
    int8_t c0 = quantize_q8_elem(x0, sf, valid_sf);
    int8_t c1 = quantize_q8_elem(x1, sf, valid_sf);
    const long long host_row = (pos_blk * kv_heads + h) * page_size + pos_off;
    // A cold write rounds once for BOTH the host and live slot. Pack (c0, c1) in-register (zero shuffle).
    if (host.cold.active() && hq != nullptr) {
        const uint64_t off = (uint64_t) host_row * head_dim + (uint64_t) g * KV_Q8_GROUP + (uint64_t) (t << 1);
        if (host.cold.contains(off)) {
            const int n0 = kv_q4_nibble(c0);
            const int n1 = kv_q4_nibble(c1);
            kvq8_store_cached(reinterpret_cast<uint8_t*>(hq) + host.cold.offset(off), kv_q4_pair(n0, n1));
            c0 = kv_q4_expand(n0);
            c1 = kv_q4_expand(n1);
        } else {
            const uint16_t raw2 = static_cast<uint16_t>(static_cast<uint8_t>(c0)) |
                                  static_cast<uint16_t>(static_cast<uint16_t>(static_cast<uint8_t>(c1)) << 8);
            kvq8_store_cached(reinterpret_cast<uint16_t*>(hq + host.cold.offset(off)), raw2);
        }
    }
    const uint16_t packed = static_cast<uint16_t>(static_cast<uint8_t>(c0)) |
                            static_cast<uint16_t>(static_cast<uint16_t>(static_cast<uint8_t>(c1)) << 8);
    // KV streaming: mirror to the VRAM page only if the block is resident
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + pos_off;
        reinterpret_cast<uint16_t*>((is_v ? v_q : k_q) + row * head_dim + g * KV_Q8_GROUP)[t] = packed;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (hq != nullptr && hs != nullptr) {
        if (!host.cold.active()) {
            kvq8_store_cached(reinterpret_cast<uint16_t*>(hq + host_row * head_dim + g * KV_Q8_GROUP) + t, packed);
        }
        if (t == 0) kvq8_store_cached(hs + host_row * groups + g, sbits);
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
    const bool is_v = MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1;
    const bool ps4 = (page_size == 4);
    const long long pos_blk = ps4 ? (pos >> 2) : (pos / page_size);
    const long long pos_off = ps4 ? (pos & 3) : (pos % page_size);
    const long long page = (long long) __ldg(table + pos_blk);
    int8_t* const hq = is_v ? host.v_q : host.k_q;
    uint16_t* const hs = is_v ? host.v_scale : host.k_scale;
    const bool write_host = (hq != nullptr && (host.cold.active() || hs != nullptr));
    if (page < 0 && !write_host) return;
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int sub_g = t >> 4;          // 0 for lanes 0..15, 1 for lanes 16..31
    const int lane16 = t & 15;         // 0..15 within each 64-value group
    const int g = (blockIdx.y << 1) + sub_g;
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
    const long long host_row = (pos_blk * kv_heads + h) * page_size + pos_off;
    if (host.cold.active() && hq != nullptr) {
        const uint64_t off = (uint64_t) host_row * head_dim + (uint64_t) g * KV_Q8_GROUP + (uint64_t) (lane16 << 2);
        if (host.cold.contains(off)) {
            const int n0 = kv_q4_nibble(c0), n1 = kv_q4_nibble(c1);
            const int n2 = kv_q4_nibble(c2), n3 = kv_q4_nibble(c3);
            const uint16_t pair2 = static_cast<uint16_t>(kv_q4_pair(n0, n1)) |
                                   static_cast<uint16_t>(static_cast<uint16_t>(kv_q4_pair(n2, n3)) << 8);
            kvq8_store_cached(reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(hq) + host.cold.offset(off)), pair2);
            c0 = kv_q4_expand(n0);
            c1 = kv_q4_expand(n1);
            c2 = kv_q4_expand(n2);
            c3 = kv_q4_expand(n3);
        } else {
            const uint32_t raw4 = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
            kvq8_store_cached(reinterpret_cast<uint32_t*>(hq + host.cold.offset(off)), raw4);
        }
    }
    const uint32_t packed4 = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                             (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                             (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                             (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + pos_off;
        reinterpret_cast<uint32_t*>((is_v ? v_q : k_q) + row * head_dim + g * KV_Q8_GROUP)[lane16] = packed4;
        if (lane16 == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (hq != nullptr && hs != nullptr) {
        if (!host.cold.active()) {
            kvq8_store_cached(reinterpret_cast<uint32_t*>(hq + host_row * head_dim + g * KV_Q8_GROUP) + lane16, packed4);
        }
        if (lane16 == 0) kvq8_store_cached(hs + host_row * groups + g, sbits);
    }
}

// One thread = 4 consecutive values of one cell and head (128B coalesced load / 256B store per Wave32).
template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size, int max_ids,
                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = min(__ldg(step + kStepWidth), max_ids);
    if (n_ids <= 0) return;
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const long long rem = i % (kv_heads * (long long) per);
    const int h = int(rem / per), q4 = int(rem % per);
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

// One thread = 8 consecutive values of one cell and head: 8-byte uint2 load (MALL-preserving cached on gfx1101) and 16-byte uint4 store.
// Bitwise identical to the 4-wide kernel: all 8 values share one 64-value group scale.
template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_wide_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                         const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                         const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                         const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size, int max_ids,
                         uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = min(__ldg(step + kStepWidth), max_ids);
    if (n_ids <= 0) return;
    const int per = head_dim / 8;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const long long rem = i % (kv_heads * (long long) per);
    const int h = int(rem / per), q8 = int(rem % per);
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
// single 16-byte uint4 load (global_load_b128, MALL-preserving cached on gfx1101) + two 16-byte uint4 stores (global_store_b128).
// Cuts ids/table/scale loads and launched blocks by 4x vs 4-wide (2x vs 8-wide); bit-exact Delta-KLD = 0.0.
template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_x16_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                        const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                        const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size, int max_ids,
                        uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = min(__ldg(step + kStepWidth), max_ids);
    if (n_ids <= 0) return;
    const int per = head_dim / 16;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const long long rem = i % (kv_heads * (long long) per);
    const int h = int(rem / per), q16 = int(rem % per);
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
        if (host->cold.active() && ((host->cold.begin & 3u) != 0u || (host->cold.saved_per_pool() & 3u) != 0u)) return false;
    }
    return true;
}

}  // namespace

void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8");
    if (can_append_x4(k_q, v_q, kcur, vcur, s, host)) {
        const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / (2 * KV_Q8_GROUP)), 2);
        kv_append_q8_x4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, host ? *host : KvHostPools{});
        check("kv_append_q8_x4 launch");
        return;
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), 2);
    const bool aligned = ((reinterpret_cast<uintptr_t>(kcur) | reinterpret_cast<uintptr_t>(vcur)) & 7u) == 0;
    (aligned ? kv_append_q8_kernel<false, true> : kv_append_q8_kernel<false, false>)<<<grid, KV_Q8_GROUP / 2, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, 0, 0);
    check("kv_append_q8 launch");
}

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q8 (steps)");
    if (n_tok < 1) return;
    const bool x4 = (cur_stride & 3) == 0 && can_append_x4(k_q, v_q, kcur, vcur, s, host);
    const bool aligned = (cur_stride & 1) == 0 &&
        ((reinterpret_cast<uintptr_t>(kcur) | reinterpret_cast<uintptr_t>(vcur)) & 7u) == 0;
    for (int offset = 0; offset < n_tok;) {
        const int chunk = kv_step_chunk(n_tok - offset, 2);
        const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / (x4 ? 2 * KV_Q8_GROUP : KV_Q8_GROUP)), (unsigned) (2 * chunk));
        const size_t step_off = size_t(offset) * step_stride, cur_off = size_t(offset) * cur_stride;
        if (x4) {
            kv_append_q8_x4_kernel<true><<<grid, 32, 0, (cudaStream_t) stream>>>(
                k_q, v_q, k_scale, v_scale, page_table, step + step_off, kcur + cur_off, vcur + cur_off,
                (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                host ? *host : KvHostPools{}, step_stride, cur_stride);
        } else {
            (aligned ? kv_append_q8_kernel<true, true> : kv_append_q8_kernel<true, false>)<<<grid, KV_Q8_GROUP / 2, 0, (cudaStream_t) stream>>>(
                k_q, v_q, k_scale, v_scale, page_table, step + step_off, kcur + cur_off, vcur + cur_off,
                (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                host ? *host : KvHostPools{}, step_stride, cur_stride);
        }
        check(x4 ? "kv_append_q8_x4 (steps) launch" : "kv_append_q8 (steps) launch");
        offset += chunk;
    }
}

void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q8");
    if (max_ids <= 0) return;
    if (!k_q || !v_q || !k_scale || !v_scale || !page_table || !ids || !step || !k_scratch || !v_scratch) {
        std::fprintf(stderr, "kv_q8: kv_gather_q8: null pointer\n");
        std::exit(1);
    }
    if ((((reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 7u) != 0u)) {
        std::fprintf(stderr, "kv_q8: kv_gather_q8: k_scratch/v_scratch must be 8-byte aligned\n");
        std::exit(1);
    }
    const uint64_t bytes_per_cell = 2ULL * (static_cast<uint64_t>(s.head_dim) +
                                            static_cast<uint64_t>(s.head_dim / KV_Q8_GROUP) * 2ULL);
    const uint64_t kv_bytes = estimate_kv_working_set_bytes(1, max_ids, s.n_head_kv, bytes_per_cell);
    const bool nt_stream = kv_q8_nt_stream_on(kv_bytes);
    auto calc_blocks = [&](int vec_w, const char* tag) -> unsigned {
        const unsigned blocks = kv_gather_grid(max_ids, s.n_head_kv, s.head_dim / vec_w, 256);
        if (!blocks) {
            std::fprintf(stderr, "kv_q8: %s: invalid gather geometry or grid exceeds limit\n", tag);
            std::exit(1);
        }
        return blocks;
    };
#if defined(__HIP_PLATFORM_AMD__)
    const bool wide = q8_gather_wide_enabled();
    constexpr int min_x16_work = 60 * 128;
#else
    // Opt-in on CUDA; keep existing x4 route by default, use actual SM count for x16.
    static const bool requested = [] {
        const char* v = std::getenv("STRATA_CUDA_KV_Q8_WIDE");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    int device = 0, sms = 0;
    const bool wide = requested && cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sms > 0;
    const int min_x16_work = sms * 128;
#endif
    if (wide) {
        const bool align16 =
            (((reinterpret_cast<uintptr_t>(k_q) | reinterpret_cast<uintptr_t>(v_q) |
               reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 15u) == 0u);
        const unsigned blocks16 = kv_gather_grid(max_ids, s.n_head_kv, s.head_dim / 16, 256);
        // Prefer 16-wide (uint4 load -> 2x uint4 store) once there are enough threads to saturate 60 CUs.
        if (align16 && blocks16 && uint64_t(max_ids) * s.n_head_kv * (s.head_dim / 16) >= uint64_t(min_x16_work)) {
            const unsigned blocks = blocks16;
            (nt_stream ? kv_gather_q8_x16_kernel<true> : kv_gather_q8_x16_kernel<false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
                k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, (int) max_ids,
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
                k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, (int) max_ids,
                k_scratch, v_scratch);
            check("kv_gather_q8 wide launch");
            return;
        }
    }
#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIP_PLATFORM_AMD__)
    const bool wide_aligned = (((reinterpret_cast<uintptr_t>(k_q) | reinterpret_cast<uintptr_t>(v_q)) & 7u) == 0u) &&
                              (((reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 15u) == 0u);
    if (pre75_q8_gather() && wide_aligned) {
        const unsigned blocks = calc_blocks(8, "kv_gather_q8 wide");
        (nt_stream ? kv_gather_q8_wide_kernel<true> : kv_gather_q8_wide_kernel<false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, (int) max_ids,
            k_scratch, v_scratch);
        check("kv_gather_q8 wide launch");
        return;
    }
#endif
    const unsigned blocks = calc_blocks(4, "kv_gather_q8");
    (nt_stream ? kv_gather_q8_kernel<true> : kv_gather_q8_kernel<false>)<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, (int) max_ids,
        k_scratch, v_scratch);
    check("kv_gather_q8 launch");
}

}  // namespace strata::kernels
