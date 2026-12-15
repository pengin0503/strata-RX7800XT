// Split from native_mmvq.cu: Q8_1 quantization, Wave32 DPP reductions, and single-column MMVQ kernels.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) exclusive.
#pragma once
#include <strata/core/hip_wave32_primitives.cuh>

namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;
constexpr std::size_t kMmvqNtLargeWeightBytes = 32ull << 20;  // 32 MiB threshold (e.g. lm_head 415 MB) to keep 64 MiB MALL clean

inline bool mmvq_env_disabled(const char* v) {
    if (!v || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return true;
    if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'a' || v[1] == 'A') &&
        (v[2] == 'l' || v[2] == 'L') && (v[3] == 's' || v[3] == 'S') &&
        (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return true;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F') &&
        (v[2] == 'f' || v[2] == 'F') && v[3] == '\0') return true;
    return false;
}

inline bool mmvq_env_enabled(const char* v) {
    if (!v || v[0] == '\0' || mmvq_env_disabled(v)) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if ((v[0] == 't' || v[0] == 'T') && (v[1] == 'r' || v[1] == 'R') &&
        (v[2] == 'u' || v[2] == 'U') && (v[3] == 'e' || v[3] == 'E') && v[4] == '\0') return true;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N') && v[2] == '\0') return true;
    return false;
}

inline bool mmvq_env_flag(const char* name, bool default_val = false) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    return mmvq_env_enabled(v);
}

inline bool mmvq_nt_weights_enabled(std::size_t weight_bytes) {
    static std::atomic<int8_t> cached{-1};  // -1 unknown, 0 forced off, 1 forced on, 2 unset (use threshold)
    int8_t v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* env = std::getenv("STRATA_MMVQ_NT_WEIGHTS");
        if (!env || env[0] == '\0') v = 2;
        else v = mmvq_env_enabled(env) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    if (v == 2) return weight_bytes >= kMmvqNtLargeWeightBytes;
    return v == 1;
}

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

// Wave 24: RDNA3/RDNA4 (gfx11/gfx12) in-register Wave32 DPP (permlanex16 + row_xmask),
// eliminating ds_bpermute LDS traffic in warp_sum, warp_max, and Q8_1 quant reductions.
// Excluded on gfx906 (Wave64 / STRATA_HIP_GFX906) and non-HIP (CUDA) builds.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_MMVQ_DPP_W32 1
#else
#define STRATA_MMVQ_DPP_W32 0
#endif

template <int O>
__device__ __forceinline__ float mmvq_shfl_xor_f32(float v) {
    return strata::core::wave32_shfl_xor_f32<O>(v);
}

template <int O>
__device__ __forceinline__ unsigned int mmvq_shfl_xor_u32(unsigned int v) {
    return strata::core::wave32_shfl_xor_u32<O>(v);
}

__device__ __forceinline__ float warp_sum(float x) {
    return strata::core::wave32_reduce_sum_f32(x);
}

__device__ __forceinline__ float warp_max(float x) {
    return strata::core::wave32_reduce_max_f32(x);
}

__device__ __forceinline__ float warp_sum_sub8(float x) {
    x += strata::core::wave32_shfl_xor_f32_sum<4>(x);
    x += strata::core::wave32_shfl_xor_f32_sum<2>(x);
    x += strata::core::wave32_shfl_xor_f32_sum<1>(x);
    return x;
}

__device__ __forceinline__ float warp_max_sub8(float x) {
    x = fmaxf(x, mmvq_shfl_xor_f32<4>(x));
    x = fmaxf(x, mmvq_shfl_xor_f32<2>(x));
    x = fmaxf(x, mmvq_shfl_xor_f32<1>(x));
    return x;
}

// Native gfx1101 v_dot4_i32_iu8 on HIP, STRATA_DP4A on CUDA.
__device__ __forceinline__ int mmvq_dp4a(int a, int b, int c) {
#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx1250__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return STRATA_DP4A(a, b, c);
#endif
}

// WGP-safe lgkmcnt(0)-only LDS barrier for gfx11 (ROCm 10.2 clang); __syncthreads() on CUDA/other targets.
__device__ __forceinline__ void mmvq_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// Bit-exact 2-instruction SWAR byte subtract for Q6_K codes in [0, 63]: identical to __vsubss4(x, 0x20202020).
__device__ __forceinline__ int mmvq_sub32_bytes(int x) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return (x + 0x60606060) ^ 0x80808080;
#else
    return __vsubss4(x, 0x20202020);
#endif
}

// Bit-exact 3-instruction SWAR byte subtract for Q3_K vil in [0, 3] and vih in {0, 4}: identical to __vsubss4(vil, vih).
__device__ __forceinline__ int mmvq_q3_sub_bytes(int vil, int vih) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return ((vil | 0x80808080) - vih) ^ 0x80808080;
#else
    return __vsubss4(vil, vih);
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_MMVQ_MIN_BLOCKS_HIP4 4
#else
#define STRATA_MMVQ_MIN_BLOCKS_HIP4 1
#endif

__launch_bounds__(QUANT_THREADS, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_quantize_q8_1_kernel(const float* x_, Q81Block* y_, int n_in) {
    const float* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    Q81Block* STRATA_PDL_RESTRICT y = y_;
    pdl_trigger();   // PDL (pdl.hpp): the projection after this one may start loading its weights
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__launch_bounds__(QUANT_THREADS, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                   const float* __restrict__ up,
                                                   Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606, as native_quantize_q8_1_kernel: finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__device__ __forceinline__ void store_q81_vec4(float4 v, Q81Block* y, int blk, int sub, bool active) {
    const float local_max = fmaxf(fmaxf(0.0f, fabsf(v.x)), fmaxf(fabsf(v.y), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float local_sum = (v.x + v.y) + (v.z + v.w);
    const float amax = warp_max_sub8(local_max);
    const float sum = warp_sum_sub8(local_sum);
    if (!active) return;
    const float d = q8_1_finite(amax / 127.0f);
    const uint32_t q0 = static_cast<uint8_t>(q8_1_quant(v.x, d, amax));
    const uint32_t q1 = static_cast<uint8_t>(q8_1_quant(v.y, d, amax));
    const uint32_t q2 = static_cast<uint8_t>(q8_1_quant(v.z, d, amax));
    const uint32_t q3 = static_cast<uint8_t>(q8_1_quant(v.w, d, amax));
    reinterpret_cast<uint32_t*>(y[blk].qs)[sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) y[blk].ds = q8_1_ds(d, sum);
}

template <int HD>
__launch_bounds__(QUANT_THREADS, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void qsa_gate_vec4_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                     Q81Block* __restrict__ y, int n_blocks) {
    // Each head fills an integral number of Wave32 groups (128 floats).
    // No lane exits while a neighbour still needs its shuffle.
    const int tid = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if ((tid >> 3) >= n_blocks) return;
    const int head = tid / (HD / 4);
    const size_t gate_index = size_t(tid) + size_t(head + 1) * (HD / 4);
    const float4 a = reinterpret_cast<const float4*>(attn)[tid];
    const float4 g = reinterpret_cast<const float4*>(q_full)[gate_index];
    const float4 v = make_float4(qsa_gate_value(a.x, g.x), qsa_gate_value(a.y, g.y),
                                 qsa_gate_value(a.z, g.z), qsa_gate_value(a.w, g.w));
    store_q81_vec4(v, y, tid >> 3, tid & 7, true);
}

// RDNA3 Wave32 float4-vectorized Q8_1 quantization: 8 lanes per 32-element block (4 blocks/Wave32),
// 128-bit coalesced float4 loads, 3-op DPP row_xmask(4/2/1) absmax+sum (zero permlanex16), packed uint32_t qs store.
__launch_bounds__(QUANT_THREADS, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_quantize_q8_1_vec4_kernel(const float* x_, Q81Block* y_, int n_blocks) {
    const float* STRATA_PDL_RESTRICT x = x_;
    Q81Block* STRATA_PDL_RESTRICT y = y_;
    pdl_trigger();
    pdl_wait();
    const int tid = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (((tid & ~31) >> 3) >= n_blocks) return;  // warp-uniform exit for safe shuffle/DPP
    const int blk = tid >> 3;
    const int sub = tid & 7;
    const bool active = blk < n_blocks;
    const float4 v = active ? reinterpret_cast<const float4*>(x + std::size_t(blk) * Q8K)[sub] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    store_q81_vec4(v, y, blk, sub, active);
}

__launch_bounds__(QUANT_THREADS, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_swiglu_quantize_q8_1_vec4_kernel(const float* __restrict__ gate,
                                                        const float* __restrict__ up,
                                                        Q81Block* __restrict__ y, int n_blocks) {
    const int tid = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (((tid & ~31) >> 3) >= n_blocks) return;  // warp-uniform exit for safe shuffle/DPP
    const int blk = tid >> 3;
    const int sub = tid & 7;
    const bool active = blk < n_blocks;
    const float4 g = active ? reinterpret_cast<const float4*>(gate + std::size_t(blk) * Q8K)[sub] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 u = active ? reinterpret_cast<const float4*>(up + std::size_t(blk) * Q8K)[sub] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float x0 = __fmul_rn(__fdividef(g.x, __fadd_rn(1.0f, __expf(-g.x))), u.x);
    const float x1 = __fmul_rn(__fdividef(g.y, __fadd_rn(1.0f, __expf(-g.y))), u.y);
    const float x2 = __fmul_rn(__fdividef(g.z, __fadd_rn(1.0f, __expf(-g.z))), u.z);
    const float x3 = __fmul_rn(__fdividef(g.w, __fadd_rn(1.0f, __expf(-g.w))), u.w);
    const float local_max = fmaxf(fmaxf(0.0f, fabsf(x0)), fmaxf(fabsf(x1), fmaxf(fabsf(x2), fabsf(x3))));
    const float local_sum = (x0 + x1) + (x2 + x3);
    const float amax = warp_max_sub8(local_max);
    const float sum = warp_sum_sub8(local_sum);
    if (!active) return;
    const float d = q8_1_finite(amax / 127.0f);
    const uint32_t q0 = static_cast<uint8_t>(q8_1_quant(x0, d, amax));
    const uint32_t q1 = static_cast<uint8_t>(q8_1_quant(x1, d, amax));
    const uint32_t q2 = static_cast<uint8_t>(q8_1_quant(x2, d, amax));
    const uint32_t q3 = static_cast<uint8_t>(q8_1_quant(x3, d, amax));
    reinterpret_cast<uint32_t*>(y[blk].qs)[sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) y[blk].ds = q8_1_ds(d, sum);
}

// Q3_K/Q6_K/small-block align-2 and non-temporal weight payload loaders (gfx11/gfx12 RDNA3/4).
// Keeps activation vectors and small shared scales cached while streaming cold weight payloads NT.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    int value;
    __builtin_memcpy(&value, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return value;
#else
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
#endif
}

__device__ __forceinline__ uint64_t load_u64_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    uint64_t v;
    __builtin_memcpy(&v, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(uint64_t));
    return v;
#else
    const uint32_t lo = static_cast<uint32_t>(load_int_b2(ptr, i32));
    const uint32_t hi = static_cast<uint32_t>(load_int_b2(ptr, i32 + 1));
    return uint64_t(lo) | (uint64_t(hi) << 32);
#endif
}

template <bool NT>
__device__ __forceinline__ int load_int_b2_nt(const void* ptr, int i32) {
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        using i32_a2 = int __attribute__((aligned(2)));
        return __builtin_nontemporal_load(
            reinterpret_cast<const i32_a2*>(static_cast<const uint8_t*>(ptr) + 4 * i32));
    }
#endif
    return load_int_b2(ptr, i32);
}

template <bool NT>
__device__ __forceinline__ uint64_t load_u64_b2_nt(const void* ptr, int i32) {
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        using u64_a2 = uint64_t __attribute__((aligned(2)));
        return __builtin_nontemporal_load(
            reinterpret_cast<const u64_a2*>(static_cast<const uint8_t*>(ptr) + 4 * i32));
    }
#endif
    return load_u64_b2(ptr, i32);
}

template <bool NT>
__device__ __forceinline__ float load_half_nt(const half* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        return __half2float(__ushort_as_half(
            __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr))));
    }
#endif
    return __half2float(*ptr);
}

template <bool NT>
__device__ __forceinline__ half2 load_half2_nt(const half2* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        const uint32_t bits = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
        half2 h;
        __builtin_memcpy(&h, &bits, sizeof(half2));
        return h;
    }
#endif
    return *ptr;
}

template <bool NT>
__device__ __forceinline__ int load_int_aligned_nt(const int* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        return __builtin_nontemporal_load(ptr);
    }
#endif
    return *ptr;
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = mmvq_dp4a(v0i, u[2 * i], mmvq_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = mmvq_dp4a(0x01010101, u[2 * i], mmvq_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

template<bool NT = false>
__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = load_int_aligned_nt<NT>(ql);
    vl[1] = load_int_aligned_nt<NT>(ql + 4);
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot<!SmallK>(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
template<bool NT = false>
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const uint64_t qs64 = load_u64_b2_nt<NT>(w->qs, iqs * 2);
    const Q81Block* chunk = x + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = static_cast<int>(static_cast<int16_t>(qs64 >> (16 * j)));
        const uint64_t uv64 = load_u64_b2(chunk->qs, j * 2);
        const int u = static_cast<int>(static_cast<uint32_t>(uv64));
        const int v = static_cast<int>(static_cast<uint32_t>(uv64 >> 32));
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = mmvq_dp4a(u, qx, sumi);
        sumi = mmvq_dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot<!SmallK>(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = mmvq_q3_sub_bytes(vil, vih);
        sumf += d8[i] * (mmvq_dp4a(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

template<bool NT = false>
__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2_nt<NT>(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot<!SmallK>(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its gfx1101 v_perm_b32 byte lookup.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    // AMD: compile-time SGPR literals of iq4nl_values (zero global/constant memory loads per lookup)
    constexpr uint32_t kV0 = 0xBFAD9881u;
    constexpr uint32_t kV1 = 0xF6EADDCFu;
    constexpr uint32_t kV2 = 0x26190D01u;
    constexpr uint32_t kV3 = 0x71594535u;
    const uint32_t q_even = static_cast<uint32_t>(q4);
    const uint32_t q_odd = static_cast<uint32_t>(q4) >> 4;
    const uint32_t el = __builtin_amdgcn_perm(kV1, kV0, q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(kV1, kV0, q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(kV3, kV2, q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(kV3, kV2, q_odd & 0x07070707u);
    return make_int2(static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
                     static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1))));
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock.
template<bool NT = false>
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    const uint64_t q64[2] = {
        load_u64_b2_nt<NT>(w->qs, iqs),
        load_u64_b2_nt<NT>(w->qs, iqs + 2),
    };
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = static_cast<int>(static_cast<uint32_t>(q64[j >> 1] >> (32 * (j & 1))));
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = mmvq_dp4a(v.x, u0, sumi);
        sumi = mmvq_dp4a(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4, 16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot<!SmallK>(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = mmvq_dp4a(v1i, u[2 * i + 1], mmvq_dp4a(v0i, u[2 * i], 0));
        const int dot2 = mmvq_dp4a(0x01010101, u[2 * i + 1], mmvq_dp4a(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

template<bool NT = false>
__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = load_int_aligned_nt<NT>(ql);
    v[1] = load_int_aligned_nt<NT>(ql + 4);

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K).
template<bool SmallK>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot<!SmallK>(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = mmvq_sub32_bytes(vil | vih);
        sumf += d8[i] * (mmvq_dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                            const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scs[i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = mmvq_sub32_bytes(vil | vih);
        sumf += d8[i] * (mmvq_dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
#if !defined(__HIPCC__)   // CUDA only: the native_mmvq_il_pf_kernel family below (itself CUDA only) is the only user

// P1: loads the compiler may not sink into a later branch (it moved the Q6_K scale and d loads of the hoisted group
// into the dot sections, where each one is a dependent L1 round trip); the same ld.global.nc the __restrict__ loads use
__device__ __forceinline__ int ldg_nc_u16(const void* p) { unsigned v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s8(const void* p) { int v; asm volatile("ld.global.nc.s8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_u8(const void* p) { unsigned v; asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_b2(const void* p, int i32) {   // load_int_b2 pinned: two u16, little-endian
    const auto* x = static_cast<const uint16_t*>(p) + 2 * i32;
    return ldg_nc_u16(x) | (ldg_nc_u16(x + 1) << 16);
}
// P1: base + k * stride as one IMAD.WIDE.U32 (an asm so the front end does not share k * stride between pointers and
// turn each into a 64-bit add pair)
__device__ __forceinline__ const void* madw(const void* base, int k, int stride) {
    const void* r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(k), "r"(stride), "l"(base));
    return r;
}
// P2: (float) p for |p| < 2^22 as an add on the FMA pipe instead of the quarter-rate I2F: p + 1.5 * 2^23
// as float bits is exactly 1.5 * 2^23 + p (unit ulp), and the subtraction is exact (Sterbenz), so the value is the
// conversion's, +0 included
__device__ __forceinline__ float i2f_small(int p_plus_magic) { return __int_as_float(p_plus_magic) - 12582912.0f; }
constexpr int kI2fMagic = 0x4B400000;
// P2: __vsubss4(x, 0x20202020) for bytes of x in [0, 63] (Q6_K's codes, so nothing saturates): x | 0x80 is x + 0x80 per
// byte, minus 0x20 never borrows (0x60..0x9f), and the xor takes the 0x80 back: the same int8 bytes, 2 instructions
// instead of ptxas's 8 for the saturating subtract sm_80 lacks
__device__ __forceinline__ int sub32_bytes(int x) { return (x + 0x60606060) ^ 0x80808080; }
// q6_q8_dot_sc with P2's integer forms: the dp4a inputs are the same 32-bit values, (dp * sc) the same int, and
// i2f_small its exact float (|dp * sc| <= 4 * 32 * 127 * 128 = 2.1M < 2^22), so every FFMA sees the bits q6_q8_dot_impl's does
__device__ __forceinline__ float q6_q8_dot_fast(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = sub32_bytes(vil | vih);
        sumf += d8[i] * i2f_small(STRATA_DP4A(vi, u[i], 0) * scs[i] + kI2fMagic);
    }
    return d * sumf;
}
#endif  // !__HIPCC__

template<bool NT = false>
__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2_nt<NT>(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot<!SmallK>(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native align-2 64-bit loads and VDR=2.
template<bool NT = false>
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const uint64_t v64 = load_u64_b2_nt<NT>(w->qs, iqs);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = static_cast<int>(static_cast<uint32_t>(v64 >> (32 * i)));
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = mmvq_dp4a(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = mmvq_dp4a(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

template<bool NT = false>
__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
    const int qh = load_int_b2(w->qh, 0);
    const uint64_t vl64 = load_u64_b2_nt<NT>(w->qs, iqs);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = static_cast<int>(static_cast<uint32_t>(vl64 >> (32 * i)));
        const int vh = qh >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = mmvq_dp4a(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = mmvq_dp4a(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ int small_q8_i8dot(uint64_t v64, uint64_t u64) {
    const int lo = mmvq_dp4a(static_cast<int>(static_cast<uint32_t>(v64)),
                             static_cast<int>(static_cast<uint32_t>(u64)), 0);
    return mmvq_dp4a(static_cast<int>(static_cast<uint32_t>(v64 >> 32)),
                     static_cast<int>(static_cast<uint32_t>(u64 >> 32)), lo);
}

template<bool NT>
__device__ __forceinline__ float small_q8_preloaded_dot(const Q80Block* __restrict__ w,
                                                        uint64_t u64, float d1, int iqs) {
    const uint64_t v64 = load_u64_b2_nt<NT>(w->qs, iqs);
    const float d0 = load_half_nt<NT>(&w->d);
    return d0 * d1 * float(small_q8_i8dot(v64, u64));
}

template<bool NT = false>
__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    return small_q8_preloaded_dot<NT>(w, load_u64_b2(x->qs, iqs), __low2float(x->ds), iqs);
}

template<bool NT = false>
__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    const uint64_t v64 = load_u64_b2_nt<NT>(w->qs, iqs);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(static_cast<int>(static_cast<uint32_t>(v64 >> (32 * i))));
        sumi = mmvq_dp4a(v.x, q8[i], sumi);
        sumi = mmvq_dp4a(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK, bool NT = false>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (!SmallK || row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot<NT>(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

} // namespace
