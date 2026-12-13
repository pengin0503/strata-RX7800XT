// src/kernels/cuda/kv_q8.cu - see include/strata/kernels/kv_q8.hpp.
// PR #19 Lane 02: hardened scale clamping against zero/subnormal/NaN/Inf, Wave32 coalesced loads &
// ROCm 10.2 (gfx1101) 64-bit warp-mask portability without HIP Graphs.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_mall_hint.hpp"

#include <cuda_runtime.h>
#include "strata/kernels/kv_cold_store.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
constexpr unsigned long long kWarpFullMask = 0xffffffffffffffffull;
#else
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#endif
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

// FP16 representable finite bounds for Q8 group scale:
// - kQ8Fp16MinSubnormal = 2^-24 (smallest positive fp16 subnormal)
// - kQ8Fp16MaxFinite = 515.5f so 127 * scale <= 65468.5 <= 65504.0f (max finite fp16 on dequantization)
constexpr float kQ8Fp16MinSubnormal = 5.960464477539063e-8f;
constexpr float kQ8Fp16MaxFinite    = 515.5f;    // 127 * 515.5 == 65468.5 <= 65504 (max finite fp16 on dequant)
#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
// FP16 representable finite bounds for E4M3 group scale:
// - kQ8Fp16MinSubnormal = 2^-24 (smallest positive fp16 subnormal)
// - kFp8Fp16MaxFinite = 146.2f so 448 * scale <= 65497.6 <= 65504.0f (max finite fp16 on dequantization)
constexpr float kFp8Fp16MaxFinite   = 146.2f;    // 448 * 146.2 == 65497.6 <= 65504 (max finite fp16 on dequant)
#endif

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

#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
__device__ __forceinline__ float clamp_fp8_scale(float scale) {
    if (!isfinite(scale) || scale < kQ8Fp16MinSubnormal) return 0.0f;
    return scale > kFp8Fp16MaxFinite ? kFp8Fp16MaxFinite : scale;
}
#endif

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads (2 Wave32s), one value each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's.
template <bool MULTI = false>
__global__ void __launch_bounds__(KV_Q8_GROUP, 4)
kv_append_q8_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                    int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                    int cur_stride = 0 STRATA_KVF8_PARAM(fp8)) {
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
    const float xf = sanitize_finite(__ldg(src + (size_t) h * head_dim + g * KV_Q8_GROUP + t));
    // max |x| over the 64 values: two Wave32 warps, then combine through shared memory in a fixed order.
    float a = fabsf(xf);
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(a), __float_as_int(a), 0x76543210u, 0xfedcba98u, false, false)));
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) ||     defined(__gfx1200__) || defined(__gfx1201__)
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0x168, 0xF, 0xF, false)));
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0x164, 0xF, 0xF, false)));
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0x162, 0xF, 0xF, false)));
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0x161, 0xF, 0xF, false)));
#else
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(a), (8 << 10) | 0x1F)));
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(a), (4 << 10) | 0x1F)));
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(a), (2 << 10) | 0x1F)));
    a = fmaxf(a, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(a), (1 << 10) | 0x1F)));
#endif
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(kWarpFullMask, a, o));
#endif
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__))
    __builtin_amdgcn_s_waitcnt(0xc07f);   // lgkmcnt(0): warp_max LDS write only (no VMEM barrier needed)
    __builtin_amdgcn_s_barrier();
#else
    __syncthreads();
#endif
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    uint16_t sbits;
    int8_t code = 0;
#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
    if (STRATA_KVF8_IS(fp8)) {
        const float clamped_scale = clamp_fp8_scale(amax / kKvFp8Max);
        sbits = f16_from_f32(clamped_scale);
        const float sf = f32_from_f16(sbits);                      // quantize against the STORED scale
        if (sf > 0.0f && isfinite(sf)) {
            code = (int8_t) kv_fp8_from_f32(xf / sf);
        }
    } else
#endif
    {
        const float clamped_scale = clamp_q8_scale(amax / 127.0f);
        sbits = f16_from_f32(clamped_scale);
        const float sf = f32_from_f16(sbits);                      // quantize against the STORED scale
        int q = 0;
        if (sf > 0.0f && isfinite(sf)) {
            q = __float2int_rn(xf / sf);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        code = (int8_t) q;
    }
    const bool ps4 = (page_size == 4);
    const long long pos_blk = ps4 ? (pos >> 2) : (pos / page_size);
    const long long pos_off = ps4 ? (pos & 3) : (pos % page_size);
    const long long host_row = (pos_blk * kv_heads + h) * page_size + pos_off;
    // A cold write rounds once for BOTH the host and live slot. No change on cache eviction.
    if (host.cold.active()) {
        code = kv_cold_store(is_v ? host.v_q : host.k_q, host.cold, (uint64_t) host_row * head_dim + g * KV_Q8_GROUP + t, code);
    }
    // KV streaming: mirror to the VRAM page only if the block is resident
    const long long page = (long long) __ldg(table + pos_blk);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + pos_off;
        (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = code;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    int8_t* hq = is_v ? host.v_q : host.k_q;
    uint16_t* hs = is_v ? host.v_scale : host.k_scale;
    if (hq != nullptr && hs != nullptr) {
        if (!host.cold.active()) hq[host_row * head_dim + g * KV_Q8_GROUP + t] = code;
        if (t == 0) hs[host_row * groups + g] = sbits;
    }
}

// One thread = 4 consecutive values of one cell and head (128B coalesced load / 256B store per Wave32).
// This is the gather the ready-made engine runs; the experimental build's 8-wide kernel is below it.
template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch
                    STRATA_KVF8_PARAM(fp8)) {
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
    const char4 kc = *reinterpret_cast<const char4*>(&kraw);
    const char4 vc = *reinterpret_cast<const char4*>(&vraw);
    ushort4 ko, vo;
#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
    if (STRATA_KVF8_IS(fp8)) {
        ko.x = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.x) * ks);
        ko.y = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.y) * ks);
        ko.z = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.z) * ks);
        ko.w = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.w) * ks);
        vo.x = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.x) * vs);
        vo.y = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.y) * vs);
        vo.z = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.z) * vs);
        vo.w = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.w) * vs);
    } else
#endif
    {
        ko.x = f16_from_f32((float) kc.x * ks); ko.y = f16_from_f32((float) kc.y * ks);
        ko.z = f16_from_f32((float) kc.z * ks); ko.w = f16_from_f32((float) kc.w * ks);
        vo.x = f16_from_f32((float) vc.x * vs); vo.y = f16_from_f32((float) vc.y * vs);
        vo.z = f16_from_f32((float) vc.z * vs); vo.w = f16_from_f32((float) vc.w * vs);
    }
    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

#if defined(STRATA_EXPERIMENTAL_SM60)
// One thread = 8 consecutive values of one cell and head: an 8-byte `uint2` load of codes and a 16-byte `uint4`
// store of the dequantized fp16.  The 8 values share one 64-value group, so one scale is loaded per thread and
// the arithmetic stays `(float) code * scale -> f16_from_f32`, i.e. bitwise the same as the previous 4-wide
// version (whose char4 loads became these uint2 loads).  `load8_q8` in qsa_decode_attn.cu reads 8 int8 the
// same way; this is the gather's other half.  Only in the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON):
// the ready-made engine keeps exactly the 4-wide kernel above, so its gather is bit for bit the release engine's.
__device__ __forceinline__ uint32_t q8_pair_to_f16x2(const int8_t* c, float s) {
    return (uint32_t) f16_from_f32((float) c[0] * s) | ((uint32_t) f16_from_f32((float) c[1] * s) << 16);
}

#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
__device__ __forceinline__ uint32_t fp8_pair_to_f16x2(const int8_t* c, float s) {
    return (uint32_t) f16_from_f32(kv_fp8_to_f32((uint8_t) c[0]) * s) |
           ((uint32_t) f16_from_f32(kv_fp8_to_f32((uint8_t) c[1]) * s) << 16);
}
#endif

template <bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 2)
kv_gather_q8_wide_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                         const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                         const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                         const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                         uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch
                         STRATA_KVF8_PARAM(fp8)) {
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
    const uint2 kraw = kv_load_u2<NT_STREAM>(reinterpret_cast<const uint2*>(k_q + row * head_dim + d));   // one 8-byte load
    const uint2 vraw = kv_load_u2<NT_STREAM>(reinterpret_cast<const uint2*>(v_q + row * head_dim + d));
    const int8_t* kc = reinterpret_cast<const int8_t*>(&kraw);
    const int8_t* vc = reinterpret_cast<const int8_t*>(&vraw);
    uint4 ko, vo;
#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
    if (STRATA_KVF8_IS(fp8)) {
        ko.x = fp8_pair_to_f16x2(kc + 0, ks); ko.y = fp8_pair_to_f16x2(kc + 2, ks);
        ko.z = fp8_pair_to_f16x2(kc + 4, ks); ko.w = fp8_pair_to_f16x2(kc + 6, ks);
        vo.x = fp8_pair_to_f16x2(vc + 0, vs); vo.y = fp8_pair_to_f16x2(vc + 2, vs);
        vo.z = fp8_pair_to_f16x2(vc + 4, vs); vo.w = fp8_pair_to_f16x2(vc + 6, vs);
    } else
#endif
    {
        ko.x = q8_pair_to_f16x2(kc + 0, ks); ko.y = q8_pair_to_f16x2(kc + 2, ks);
        ko.z = q8_pair_to_f16x2(kc + 4, ks); ko.w = q8_pair_to_f16x2(kc + 6, ks);
        vo.x = q8_pair_to_f16x2(vc + 0, vs); vo.y = q8_pair_to_f16x2(vc + 2, vs);
        vo.z = q8_pair_to_f16x2(vc + 4, vs); vo.w = q8_pair_to_f16x2(vc + 6, vs);
    }
    reinterpret_cast<uint4*>(k_scratch)[dst] = ko;
    reinterpret_cast<uint4*>(v_scratch)[dst] = vo;
}

// The current device is below sm_75 (per device: a layer split can mix cards); STRATA_Q8_GATHER_WIDE=0 turns the
// 8-wide gather off (A/B).  The wide kernel is bitwise identical, so this only decides speed.  Mirrors
// qsa_decode_attn.cu's pre75_attn.
bool pre75_q8_gather() {
    const char* e = std::getenv("STRATA_Q8_GATHER_WIDE");
    if (e != nullptr && e[0] == '0') return false;
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
}
#endif  // STRATA_EXPERIMENTAL_SM60

}  // namespace

void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), 2);
    kv_append_q8_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{} STRATA_KVF8_ARG3);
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
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
    kv_append_q8_kernel<true><<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride STRATA_KVF8_ARG);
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
    const bool nt_stream = (select_kv_mall_policy(kv_bytes) == KvMallPolicy::ColdStreamNT);
#if defined(STRATA_EXPERIMENTAL_SM60)
    const bool wide_aligned = (((reinterpret_cast<uintptr_t>(k_q) | reinterpret_cast<uintptr_t>(v_q)) & 7u) == 0u) &&
                              (((reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch)) & 15u) == 0u);
    if (pre75_q8_gather() && wide_aligned) {
        const long long total = max_ids * s.n_head_kv * (s.head_dim / 8);
        const long long blocks_ll = (total + 255) / 256;
        if (blocks_ll <= 0 || blocks_ll > (long long) UINT32_MAX) {
            std::fprintf(stderr, "kv_q8: kv_gather_q8 wide: grid blocks %lld out of range\n", blocks_ll);
            std::exit(1);
        }
        const unsigned blocks = (unsigned) blocks_ll;
        if (nt_stream) {
            kv_gather_q8_wide_kernel<true><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim,
                (int) s.page_size, k_scratch, v_scratch STRATA_KVF8_ARG);
        } else {
            kv_gather_q8_wide_kernel<false><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim,
                (int) s.page_size, k_scratch, v_scratch STRATA_KVF8_ARG);
        }
        check("kv_gather_q8 wide launch");
        return;
    }
#endif
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const long long blocks_ll = (total + 255) / 256;
    if (blocks_ll <= 0 || blocks_ll > (long long) UINT32_MAX) {
        std::fprintf(stderr, "kv_q8: kv_gather_q8: grid blocks %lld out of range\n", blocks_ll);
        std::exit(1);
    }
    const unsigned blocks = (unsigned) blocks_ll;
    if (nt_stream) {
        kv_gather_q8_kernel<true><<<blocks, 256, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
            k_scratch, v_scratch STRATA_KVF8_ARG);
    } else {
        kv_gather_q8_kernel<false><<<blocks, 256, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
            k_scratch, v_scratch STRATA_KVF8_ARG);
    }
    check("kv_gather_q8 launch");
}

}  // namespace strata::kernels
