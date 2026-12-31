// src/kernels/cuda/qsa.cu - QSA cache, indexer, top-k selection, and attention (see include/strata/kernels/qsa.hpp).
// Key invariants:
// - `topk_512` uses deterministic 32-pass binary lifting with ascending-index tie break (exact `ggml_top_k` parity).
// - FP16 conversions use `f16_from_f32` from f16_bits.hpp (never `__float2half`).
// - `indexer_key_append` pooling uses order-fixed `double` with `__dadd_rn`/`__dmul_rn`/`__ddiv_rn`/`__dsqrt_rn`
//   to match host reference bit-exact without FMA contraction.
#include "strata/core/emulate.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/element_launch_geometry.hpp"
#include "strata/kernels/kv_launch_geometry.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_mall_hint.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/mrope.hpp"

#include <cuda_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "qsa requires Wave32 on RX 7800 XT (gfx1101)");
#endif

#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cfloat>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int THREADS = 128;

void fail(const char* what) {
    std::fprintf(stderr, "qsa: %s\n", what);
    std::exit(1);
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa: %s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_sync(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa: %s (synchronise): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void finish_launch(const char* what, void* stream) {
    check_launch(what);
    if (stream == nullptr) check_sync(what);
}

void validate(const QsaShapes& s, const char* who) {
    if (s.n_head <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0 || s.idx_dim <= 0 || s.idx_n_head <= 0 ||
        s.idx_block < 2 || s.page_size < 1 || s.idx_top_k < 0 ||
        s.n_head > INT32_MAX || s.n_head_kv > INT32_MAX || s.page_size > INT32_MAX ||
        s.idx_block > INT32_MAX) {
        std::fprintf(stderr, "qsa: %s: geometry is not set up\n", who);
        std::exit(1);
    }
    if (s.n_head % s.n_head_kv != 0) {
        std::fprintf(stderr, "qsa: %s: n_head %lld is not a multiple of n_head_kv %lld\n", who,
                     (long long) s.n_head, (long long) s.n_head_kv);
        std::exit(1);
    }
    if (s.head_dim % 32 != 0 || s.head_dim > 1024 || s.idx_dim > 1024) {
        std::fprintf(stderr, "qsa: %s: head_dim %lld must be a multiple of 32 <= 1024 and idx_dim %lld <= 1024\n", who,
                     (long long) s.head_dim, (long long) s.idx_dim);
        std::exit(1);
    }
    if (s.n_rot <= 0 || s.n_rot % 2 != 0 || s.n_rot > s.head_dim || s.n_rot > s.idx_dim) {
        std::fprintf(stderr, "qsa: %s: n_rot %lld must be even and <= head_dim %lld and idx_dim %lld\n", who,
                     (long long) s.n_rot, (long long) s.head_dim, (long long) s.idx_dim);
        std::exit(1);
    }
    if (s.idx_n_head > 32) {
        std::fprintf(stderr, "qsa: %s: idx_n_head %lld > 32 (one warp per indexer head)\n", who,
                     (long long) s.idx_n_head);
        std::exit(1);
    }
}

__device__ __forceinline__ float h2f(uint16_t bits) { return f32_from_f16(bits); }

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    return (uint32_t) f16_from_f32(a) | ((uint32_t) f16_from_f32(b) << 16);
}

#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    #define STRATA_QSA_DPP_W32 1
#else
#define STRATA_QSA_DPP_W32 0
#endif

// Wave32 butterfly primitives (RDNA3/4 gfx11/gfx12: permlanex16 + row_xmask mov_dpp; other Wave32: ds_swizzle bitmode;
// HIP Wave64: __shfl_xor(..., 32); CUDA: __shfl_xor_sync).
template <int O>
__device__ __forceinline__ int shfl_xor_i32(int v) {
    return strata::core::wave32_shfl_xor_i32<O>(v);
}

template <int O>
__device__ __forceinline__ float shfl_xor_f32(float v) {
#if STRATA_QSA_DPP_W32
    return __int_as_float(shfl_xor_i32<O>(__float_as_int(v)));
#elif defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor(v, O, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

template <int O>
__device__ __forceinline__ double shfl_xor_f64(double v) {
#if STRATA_QSA_DPP_W32
    const int lo = shfl_xor_i32<O>(__double2loint(v));
    const int hi = shfl_xor_i32<O>(__double2hiint(v));
    return __hiloint2double(hi, lo);
#elif defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor(v, O, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    v += shfl_xor_i32<16>(v);
    v += shfl_xor_i32<8>(v);
    v += shfl_xor_i32<4>(v);
    v += shfl_xor_i32<2>(v);
    v += shfl_xor_i32<1>(v);
    return v;
}

// ================= 1. kv_append =================

template <int VEC_ELEMS>
__global__ void __launch_bounds__(THREADS, 4) kv_append_kernel(
    uint16_t* __restrict__ k_pool, uint16_t* __restrict__ v_pool,
    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int kv_heads, int head_dim, int page_size, KvHostPools host,
    int step_stride = 0, int kv_stride = 0) {
    if (blockIdx.y > 0u) {
        step += (size_t) blockIdx.y * (size_t) step_stride;
        kcur += (size_t) blockIdx.y * (size_t) kv_stride;
        vcur += (size_t) blockIdx.y * (size_t) kv_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    if (pos < 0) return;
    long long log_page, pos_in_page;
    const unsigned int ps = static_cast<unsigned int>(page_size);
    if (ps > 0u && (ps & (ps - 1u)) == 0u) {
        const unsigned int shift = static_cast<unsigned int>(__ffs(static_cast<int>(ps)) - 1);
        log_page = pos >> shift;
        pos_in_page = pos & static_cast<long long>(ps - 1u);
    } else {
        log_page = pos / page_size;
        pos_in_page = pos - log_page * page_size;
    }
    const long long page = (long long) __ldg(table + log_page);
    if (page < 0 && host.k_pool == nullptr) return;
    if constexpr (VEC_ELEMS == 8) {
        const int per = head_dim >> 3;
        const long long i8 = (long long) blockIdx.x * blockDim.x + threadIdx.x;
        if (i8 >= (long long) kv_heads * per) return;
        const int h = int(i8 / per), q = int(i8 % per);
        const float4* k4 = reinterpret_cast<const float4*>(kcur);
        const float4* v4 = reinterpret_cast<const float4*>(vcur);
        const float4 kf0 = __ldg(k4 + (i8 << 1));
        const float4 kf1 = __ldg(k4 + (i8 << 1) + 1);
        const float4 vf0 = __ldg(v4 + (i8 << 1));
        const float4 vf1 = __ldg(v4 + (i8 << 1) + 1);
        const uint4 kpack = make_uint4(pack_f16x2(kf0.x, kf0.y), pack_f16x2(kf0.z, kf0.w),
                                       pack_f16x2(kf1.x, kf1.y), pack_f16x2(kf1.z, kf1.w));
        const uint4 vpack = make_uint4(pack_f16x2(vf0.x, vf0.y), pack_f16x2(vf0.z, vf0.w),
                                       pack_f16x2(vf1.x, vf1.y), pack_f16x2(vf1.z, vf1.w));
        if (page >= 0) {
            const long long dst = ((page * kv_heads + h) * page_size + pos_in_page) * per + q;
            reinterpret_cast<uint4*>(k_pool)[dst] = kpack;
            reinterpret_cast<uint4*>(v_pool)[dst] = vpack;
        }
        if (host.k_pool != nullptr) {
            const long long dst = ((log_page * kv_heads + h) * page_size + pos_in_page) * per + q;
            reinterpret_cast<uint4*>(host.k_pool)[dst] = kpack;
            reinterpret_cast<uint4*>(host.v_pool)[dst] = vpack;
        }
    } else if constexpr (VEC_ELEMS == 4) {
        const int per = head_dim >> 2;
        const long long i4 = (long long) blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= (long long) kv_heads * per) return;
        const int h = int(i4 / per), q = int(i4 % per);
        const float4 kf = __ldg(reinterpret_cast<const float4*>(kcur) + i4);
        const float4 vf = __ldg(reinterpret_cast<const float4*>(vcur) + i4);
        const uint2 kpack = make_uint2(pack_f16x2(kf.x, kf.y), pack_f16x2(kf.z, kf.w));
        const uint2 vpack = make_uint2(pack_f16x2(vf.x, vf.y), pack_f16x2(vf.z, vf.w));
        if (page >= 0) {
            const long long dst = ((page * kv_heads + h) * page_size + pos_in_page) * per + q;
            reinterpret_cast<uint2*>(k_pool)[dst] = kpack;
            reinterpret_cast<uint2*>(v_pool)[dst] = vpack;
        }
        if (host.k_pool != nullptr) {
            const long long dst = ((log_page * kv_heads + h) * page_size + pos_in_page) * per + q;
            reinterpret_cast<uint2*>(host.k_pool)[dst] = kpack;
            reinterpret_cast<uint2*>(host.v_pool)[dst] = vpack;
        }
    } else {
        const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (long long) kv_heads * head_dim) return;
        const int h = int(i / head_dim), d = int(i % head_dim);
        const uint16_t kh = f16_from_f32(__ldg(kcur + i));
        const uint16_t vh = f16_from_f32(__ldg(vcur + i));
        if (page >= 0) {
            const long long row = (page * kv_heads + h) * page_size + pos_in_page;
            k_pool[row * head_dim + d] = kh;
            v_pool[row * head_dim + d] = vh;
        }
        if (host.k_pool != nullptr) {
            const long long row = (log_page * kv_heads + h) * page_size + pos_in_page;
            host.k_pool[row * head_dim + d] = kh;
            host.v_pool[row * head_dim + d] = vh;
        }
    }
}

// ================= 2. indexer_key_append =================

// Appends raw key and, on block completion, pools and rotates the pooled row in-place (graph-capturable).
template<bool ONCE>
__global__ void __launch_bounds__(1024, 1) indexer_key_append_kernel(
    const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
    int pos_base, const float* __restrict__ w_k_norm, float eps,
    float* __restrict__ tail, float* __restrict__ dead,
    float* __restrict__ pooled, int32_t* __restrict__ block_pos,
    int idx_dim, int r, int n_rot, const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab, const int32_t* __restrict__ mtab) {
    extern __shared__ __align__(16) double s_mean[];
    const int d = threadIdx.x;
    const int pos = (int) __ldg(pos_dev);
    if (pos < 0) return;
    const int b = pos / r;
    const int slot = pos - b * r;

    if (slot < r - 1) tail[(size_t) slot * idx_dim + d] = raw[d];

    if (pos == 0) {
        const double p = (double) raw[d];
        double inv;
        if constexpr (ONCE) {
            if (d == 0) {
                double ss = 0.0;
                for (int i=0;i<idx_dim;++i) {
                    const double v = (double) raw[i];
                    ss = __dadd_rn(ss, __dmul_rn(v,v));
                }
                s_mean[0] = __ddiv_rn(1.0, __dsqrt_rn(ss / (double) idx_dim + (double) eps));
            }
            STRATA_HIP_LDS_BARRIER();
            inv = s_mean[0];
        } else {
            double ss = 0.0;
            for (int i = 0; i < idx_dim; ++i) {
                const double v = (double) raw[i];
                ss = __dadd_rn(ss, __dmul_rn(v, v));
            }
            inv = __ddiv_rn(1.0, __dsqrt_rn(ss / (double) idx_dim + (double) eps));
        }
        float y = (float) (p * inv * (double) w_k_norm[d]);
        // Spare rotates at position 0 (sin == 0, cos_tab[pair] carries YaRN mscale).
        const int half = n_rot >> 1;
        if (d < n_rot) y *= cos_tab[d < half ? d : (d - half)];
        dead[d] = y;
        pooled[d] = y;
    }

    if (slot != r - 1) return;

    double m = 0.0;
    for (int j = 0; j < r - 1; ++j) m = __dadd_rn(m, (double) tail[(size_t) j * idx_dim + d]);
    m = __dadd_rn(m, (double) raw[d]) / (double) r;
    s_mean[d] = m;
    STRATA_HIP_LDS_BARRIER();

    double inv;
    if constexpr (ONCE) {
        if (d == 0) {
            double ss = 0.0;
            for (int i = 0; i < idx_dim; ++i) ss = __dadd_rn(ss, __dmul_rn(s_mean[i], s_mean[i]));
            s_mean[0] = __ddiv_rn(1.0, __dsqrt_rn(ss / (double) idx_dim + (double) eps));
        }
        STRATA_HIP_LDS_BARRIER();
        inv = s_mean[0];
    } else {
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) ss = __dadd_rn(ss, __dmul_rn(s_mean[i], s_mean[i]));
        inv = __ddiv_rn(1.0, __dsqrt_rn(ss / (double) idx_dim + (double) eps));
    }

    pooled[(size_t) b * idx_dim + d] = (float) (m * inv * (double) w_k_norm[d]);
    pooled[(size_t) (b + 1) * idx_dim + d] = dead[d];
    if (d == 0) *block_pos = (int32_t) (pos_base + b * r);
    // Must remain full __syncthreads(): synchronizes global memory `pooled` writes before partner reads below.
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        float* row = pooled + (size_t) b * idx_dim;
        const size_t toff = (size_t) mrope_pos(mtab, pos_base + b * r, d) * half;
        rope_neox_pair(row[d], row[half + d], cos_tab[toff + d], sin_tab[toff + d], row[d], row[half + d]);
    }
}

// ================= 3. qsa_index =================

__global__ void __launch_bounds__(1024, 1) qsa_index_kernel(
    const float* __restrict__ pooled, const float* __restrict__ q_idx, const float* __restrict__ bias,
    int idx_n_head, int idx_dim, long long r,
    const int32_t* __restrict__ step, float* __restrict__ cell_scores) {
    const long long n_bid = (long long) __ldg(step + kStepNBid);
    const long long n_kv = (long long) __ldg(step + kStepNKv);
    __shared__ __align__(16) double s_dot[32];
    const long long b = blockIdx.x;
    if (b > n_bid || b * r >= n_kv) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;

    double acc = 0.0;
    for (int d = lane; d < idx_dim; d += 32)
        acc = __dadd_rn(acc, __dmul_rn((double) pooled[(size_t) b * idx_dim + d],
                                       (double) q_idx[(size_t) wid * idx_dim + d]));
    acc = __dadd_rn(acc, shfl_xor_f64<16>(acc));
    acc = __dadd_rn(acc, shfl_xor_f64<8>(acc));
    acc = __dadd_rn(acc, shfl_xor_f64<4>(acc));
    acc = __dadd_rn(acc, shfl_xor_f64<2>(acc));
    acc = __dadd_rn(acc, shfl_xor_f64<1>(acc));
    if (lane == 0) s_dot[wid] = acc;
    STRATA_HIP_LDS_BARRIER();

    if (threadIdx.x != 0) return;
    double score = 0.0;
    for (int h = 0; h < idx_n_head; ++h) score += (s_dot[h] > 0.0) ? s_dot[h] : 0.0;
    if (bias != nullptr) score += (double) bias[b];
    const long long lo = b * r;
    long long hi = (b == n_bid) ? n_kv : (lo + r);
    if (hi > n_kv) hi = n_kv;
    float sc = (float) score;
    if (b == n_bid && n_kv % r != 0) sc += 1e9f;
    for (long long j = lo; j < hi; ++j) cell_scores[j] = sc;
}

// ================= 4. topk_512 =================

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int TOPK_THREADS = 256;

template<bool IDENTITY>
__global__ void __launch_bounds__(TOPK_THREADS, 2) topk_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ step, int* __restrict__ out_ids, int max_width) {
    const long long n_kv = (long long) __ldg(step + kStepNKv);
    const long long width = __ldg(step+kStepWidth);
    if (width < 0 || width > max_width || width > n_kv) { __trap(); return; }
    if (width == 0) return;
    if constexpr (IDENTITY) {
        if (width == n_kv && width > 0) {
            for (long long j=threadIdx.x;j<width;j+=blockDim.x) out_ids[j]=(int) j;
            return;
        }
    }
    __shared__ __align__(16) int s_a[TOPK_THREADS];
    __shared__ __align__(16) int s_b[TOPK_THREADS];
    __shared__ int s_tot;
    __shared__ long long s_cgt;
    const int t = threadIdx.x;
    const long long chunk = (n_kv + TOPK_THREADS - 1) / TOPK_THREADS;
    const long long lo = (long long) t * chunk;
    long long hi = lo + chunk;
    if (hi > n_kv) hi = n_kv;

    const int lane = t & 31, wid = t >> 5;
    constexpr int kTopkWarps = TOPK_THREADS / 32;
    uint32_t v = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = v | (1u << bit);
        int c = 0;
        for (long long j = lo; j < hi; ++j) if (order_key(scores[j]) >= cand) ++c;
        c = warp_sum_i32(c);
        if (lane == 0) s_a[wid] = c;
        STRATA_HIP_LDS_BARRIER();
        if (wid == 0) {
            int wsum = (lane < kTopkWarps) ? s_a[lane] : 0;
            wsum = warp_sum_i32(wsum);
            if (lane == 0) s_tot = wsum;
        }
        STRATA_HIP_LDS_BARRIER();
        if (s_tot >= (int) width) v = cand;
    }
    const uint32_t thr = v;

    int gt = 0, eq = 0;
    for (long long j = lo; j < hi; ++j) {
        const uint32_t k = order_key(scores[j]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        long long ag = 0, ae = 0;
        for (int i = 0; i < TOPK_THREADS; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = (int) ag;
            s_b[i] = (int) ae;
            ag += g;
            ae += e;
        }
        s_cgt = ag;
    }
    STRATA_HIP_LDS_BARRIER();
    const long long off_eq = s_b[t];
    const long long eq_budget = width - s_cgt;

    int sel = 0;
    {
        long long e = off_eq;
        for (long long j = lo; j < hi; ++j) {
            const uint32_t k = order_key(scores[j]);
            if (k > thr) ++sel;
            else if (k == thr && e < eq_budget) { ++sel; ++e; }
        }
    }
    s_a[t] = sel;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        long long a = 0;
        for (int i = 0; i < TOPK_THREADS; ++i) {
            const int c = s_a[i];
            s_a[i] = (int) a;
            a += c;
        }
    }
    STRATA_HIP_LDS_BARRIER();

    long long w = s_a[t];
    long long e = off_eq;
    for (long long j = lo; j < hi; ++j) {
        const uint32_t k = order_key(scores[j]);
        if (k > thr) out_ids[w++] = (int) j;
        else if (k == thr && e < eq_budget) { ++e; out_ids[w++] = (int) j; }
    }
}

// ================= 5. kv_gather =================

template <int VEC_ELEMS, bool NT_STREAM = false>
__global__ void __launch_bounds__(256, 4) kv_gather_kernel(
    const uint16_t* __restrict__ k_pool, const uint16_t* __restrict__ v_pool,
    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size, int max_ids,
    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = __ldg(step + kStepWidth);
    if (n_ids < 0 || n_ids > max_ids) { __trap(); return; }
    const int per = (VEC_ELEMS == 8) ? (head_dim >> 3) : ((VEC_ELEMS == 4) ? (head_dim >> 2) : head_dim);
    const long long head_per = (long long) kv_heads * per;
    const long long total = n_ids * head_per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / head_per;
    const long long rem = i - id * head_per;
    const int h = int(rem / per), q = int(rem % per);
    const int cell = __ldg(ids + id);
    const long long dst = (id * kv_heads + h) * (long long) per + q;
    const int log_page = (cell >= 0) ? (cell / page_size) : -1;
    const long long page = (log_page >= 0) ? (long long) __ldg(table + log_page) : -1LL;
    if (cell < 0 || page < 0) {
        if constexpr (VEC_ELEMS == 8) {
            reinterpret_cast<uint4*>(k_scratch)[dst] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(v_scratch)[dst] = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (VEC_ELEMS == 4) {
            reinterpret_cast<uint2*>(k_scratch)[dst] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(v_scratch)[dst] = make_uint2(0u, 0u);
        } else {
            k_scratch[dst] = 0u;
            v_scratch[dst] = 0u;
        }
        return;
    }
    const int pos_in_page = cell - log_page * page_size;
    const long long src = ((page * kv_heads + h) * page_size + pos_in_page) * (long long) per + q;
    if constexpr (VEC_ELEMS == 8) {
        reinterpret_cast<uint4*>(k_scratch)[dst] = kv_load_u4<NT_STREAM>(reinterpret_cast<const uint4*>(k_pool) + src);
        reinterpret_cast<uint4*>(v_scratch)[dst] = kv_load_u4<NT_STREAM>(reinterpret_cast<const uint4*>(v_pool) + src);
    } else if constexpr (VEC_ELEMS == 4) {
        reinterpret_cast<uint2*>(k_scratch)[dst] = kv_load_u2<NT_STREAM>(reinterpret_cast<const uint2*>(k_pool) + src);
        reinterpret_cast<uint2*>(v_scratch)[dst] = kv_load_u2<NT_STREAM>(reinterpret_cast<const uint2*>(v_pool) + src);
    } else {
        k_scratch[dst] = kv_load_u16<NT_STREAM>(k_pool + src);
        v_scratch[dst] = kv_load_u16<NT_STREAM>(v_pool + src);
    }
}

// ================= 6. qsa_attend =================

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, shfl_xor_f32<16>(v));
    v = fmaxf(v, shfl_xor_f32<8>(v));
    v = fmaxf(v, shfl_xor_f32<4>(v));
    v = fmaxf(v, shfl_xor_f32<2>(v));
    v = fmaxf(v, shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += shfl_xor_f32<16>(v);
    v += shfl_xor_f32<8>(v);
    v += shfl_xor_f32<4>(v);
    v += shfl_xor_f32<2>(v);
    v += shfl_xor_f32<1>(v);
    return v;
}

template<bool NORMALIZE, bool GLOBAL>
__global__ void __launch_bounds__(1024, 1) qsa_attend_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ k_scratch,
    const uint16_t* __restrict__ v_scratch, const int32_t* __restrict__ step,
    int n_head, int n_head_kv, int head_dim, int max_ids,
    float* __restrict__ attn, float* __restrict__ weights) {
    const long long n_ids = __ldg(step + kStepWidth);
    if (n_ids < 0 || n_ids > max_ids) { __trap(); return; }
    extern __shared__ __align__(16) float s_w[];  // 32 floats for reductions + CAPACITY floats for scores/weights
    float* red = s_w;
    const int h = blockIdx.x;
    float* w = GLOBAL ? weights + (size_t) h * n_ids : s_w + 32;
    const int d = threadIdx.x;
    if (n_ids <= 0) {
        for (int i = d; i < head_dim; i += blockDim.x) attn[(size_t) h * head_dim + i] = 0.0f;
        return;
    }
    const int kv = h / (n_head / n_head_kv);
    const float scale = 1.0f / sqrtf((float) head_dim);
    const int lane = d & 31, wid = d >> 5, nwarp = (int) ((blockDim.x + 31) >> 5);

    const float* qh = q + (size_t) h * head_dim;
    const bool q16_ok = (reinterpret_cast<uintptr_t>(qh) & 15u) == 0u;
    const bool vec8_ok = q16_ok && ((head_dim & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(k_scratch) & 15u) == 0u);
    const bool vec4_ok = q16_ok && ((head_dim & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(k_scratch) & 7u) == 0u);
    float mx = -FLT_MAX;
    for (long long j = d; j < n_ids; j += blockDim.x) {
        const uint16_t* krow = k_scratch + (j * n_head_kv + kv) * head_dim;
        float acc = 0.0f;
        if (vec8_ok) {
            const uint4* krow4 = reinterpret_cast<const uint4*>(krow);
            const float4* q4 = reinterpret_cast<const float4*>(qh);
            const int hd8 = head_dim >> 3;
            for (int i = 0; i < hd8; ++i) {
                const uint4 kv8 = __ldg(krow4 + i);
                const float4 qv0 = __ldg(q4 + (i << 1));
                const float4 qv1 = __ldg(q4 + (i << 1) + 1);
                acc += h2f((uint16_t) (kv8.x & 0xFFFFu)) * qv0.x;
                acc += h2f((uint16_t) (kv8.x >> 16)) * qv0.y;
                acc += h2f((uint16_t) (kv8.y & 0xFFFFu)) * qv0.z;
                acc += h2f((uint16_t) (kv8.y >> 16)) * qv0.w;
                acc += h2f((uint16_t) (kv8.z & 0xFFFFu)) * qv1.x;
                acc += h2f((uint16_t) (kv8.z >> 16)) * qv1.y;
                acc += h2f((uint16_t) (kv8.w & 0xFFFFu)) * qv1.z;
                acc += h2f((uint16_t) (kv8.w >> 16)) * qv1.w;
            }
        } else if (vec4_ok) {
            const uint2* krow2 = reinterpret_cast<const uint2*>(krow);
            const float4* q4 = reinterpret_cast<const float4*>(qh);
            const int hd4 = head_dim >> 2;
            for (int i = 0; i < hd4; ++i) {
                const uint2 kv4 = __ldg(krow2 + i);
                const float4 qv = __ldg(q4 + i);
                acc += h2f((uint16_t) (kv4.x & 0xFFFFu)) * qv.x;
                acc += h2f((uint16_t) (kv4.x >> 16)) * qv.y;
                acc += h2f((uint16_t) (kv4.y & 0xFFFFu)) * qv.z;
                acc += h2f((uint16_t) (kv4.y >> 16)) * qv.w;
            }
        } else {
            for (int i = 0; i < head_dim; ++i) acc += h2f(__ldg(krow + i)) * __ldg(qh + i);
        }
        const float sc = acc * scale;
        w[j] = sc;
        mx = fmaxf(mx, sc);
    }

    if constexpr (GLOBAL) __syncthreads();
    mx = warp_max(mx);
    if (nwarp > 1) {
        if (lane == 0) red[wid] = mx;
        STRATA_HIP_LDS_BARRIER();
        if (wid == 0) {
            mx = (lane < nwarp) ? red[lane] : -FLT_MAX;
            mx = warp_max(mx);
            if (lane == 0) red[0] = mx;
        }
        STRATA_HIP_LDS_BARRIER();
        mx = isfinite(red[0]) ? red[0] : 0.0f;
        STRATA_HIP_LDS_BARRIER();
    } else {
        mx = isfinite(mx) ? mx : 0.0f;
    }

    float sum = 0.0f;
    for (long long j = d; j < n_ids; j += blockDim.x) {
        const float e = isfinite(w[j]) ? expf(w[j] - mx) : 0.0f;
        w[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    float inv;
    if (nwarp > 1) {
        if (lane == 0) red[wid] = sum;
        STRATA_HIP_LDS_BARRIER();
        if (wid == 0) {
            sum = (lane < nwarp) ? red[lane] : 0.0f;
            sum = warp_sum(sum);
            if (lane == 0) red[0] = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
        }
        STRATA_HIP_LDS_BARRIER();
        inv = red[0];
    } else {
        inv = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
        STRATA_HIP_LDS_BARRIER();
    }

    if constexpr (NORMALIZE) {
        for (long long j=d;j<n_ids;j+=blockDim.x) w[j] = __fmul_rn(w[j],inv);
        if constexpr (GLOBAL) __syncthreads();
        else STRATA_HIP_LDS_BARRIER();
    } else if constexpr (GLOBAL) __syncthreads();
    float acc = 0.0f;
    const size_t v_stride = (size_t) n_head_kv * (size_t) head_dim;
    const uint16_t* vbase = v_scratch + (size_t) kv * (size_t) head_dim + d;
    long long j = 0;
    for (; j + 4 <= n_ids; j += 4) {
        const float v0 = h2f(__ldg(vbase + (size_t) (j + 0) * v_stride));
        const float v1 = h2f(__ldg(vbase + (size_t) (j + 1) * v_stride));
        const float v2 = h2f(__ldg(vbase + (size_t) (j + 2) * v_stride));
        const float v3 = h2f(__ldg(vbase + (size_t) (j + 3) * v_stride));
        acc += (NORMALIZE ? w[j + 0] : w[j + 0] * inv) * v0;
        acc += (NORMALIZE ? w[j + 1] : w[j + 1] * inv) * v1;
        acc += (NORMALIZE ? w[j + 2] : w[j + 2] * inv) * v2;
        acc += (NORMALIZE ? w[j + 3] : w[j + 3] * inv) * v3;
    }
    for (; j < n_ids; ++j)
        acc += (NORMALIZE ? w[j] : w[j] * inv) * h2f(__ldg(vbase + (size_t) j * v_stride));
    attn[(size_t) h * head_dim + d] = acc;
    if constexpr (GLOBAL) {
        // All readers must retire before overwriting scores in the diagnostic output.
        if constexpr (!NORMALIZE) {
            __syncthreads();
            for (long long k=d;k<n_ids;k+=blockDim.x) w[k] *= inv;
        }
    } else if (weights != nullptr) {
        for (long long k = d; k < n_ids; k += blockDim.x)
            weights[(size_t) h * n_ids + k] = NORMALIZE ? w[k] : w[k] * inv;
    }
}

// ================= 7. qsa_gate_apply =================

template <bool ToF16, typename OutT>
__global__ void __launch_bounds__(256, 4) qsa_gate_apply_impl_kernel(
    const float* __restrict__ attn, const float* __restrict__ q_full,
    int n_head, int head_dim, OutT* __restrict__ out) {
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= (long long) n_head * head_dim) return;
    const int h = (int) (i / head_dim);
    const int d = (int) (i - (long long) h * head_dim);
    // Wave s11p36: eliminate device FP64 exp() in hot QSA gate epilogue
    const float g = __ldg(q_full + ((size_t) h * 2 * head_dim) + head_dim + d);
    const float sig = isfinite(g) ? (1.0f / (1.0f + __expf(-fminf(fmaxf(g, -88.0f), 88.0f)))) : (g > 0.0f ? 1.0f : 0.0f);
    const float val = __ldg(attn + i) * sig;
    if constexpr (ToF16) {
        out[i] = f16_from_f32(val);
    } else {
        out[i] = val;
    }
}

inline unsigned grid_for(long long n, int threads) {
    const unsigned grid = element_grid(n, threads);
    if (!grid) fail("invalid or overflowing launch grid");
    return grid;
}

template <int VEC_ELEMS>
void launch_kv_gather(
    const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
    const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
    uint16_t* k_scratch, uint16_t* v_scratch, bool nt_stream, void* stream) {
    const unsigned grid = kv_gather_grid(max_ids, s.n_head_kv, s.head_dim / VEC_ELEMS, 256);
    if (!grid) fail("kv_gather: invalid or overflowing launch grid");
    if (nt_stream) {
        kv_gather_kernel<VEC_ELEMS, true><<<grid, 256, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, (int) max_ids,
            k_scratch, v_scratch);
    } else {
        kv_gather_kernel<VEC_ELEMS, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, (int) max_ids,
            k_scratch, v_scratch);
    }
}

int32_t* step_scratch() {
    static std::atomic<int32_t*> d_step[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        fail("step upload: cudaGetDevice failed");
    }
    int32_t* ptr = d_step[dev].load(std::memory_order_acquire);
    if (ptr == nullptr) {
        int32_t* fresh = nullptr;
        if (cudaMalloc(&fresh, qsa_step_bytes()) != cudaSuccess) fail("step upload: cudaMalloc failed");
        int32_t* expected = nullptr;
        if (d_step[dev].compare_exchange_strong(expected, fresh, std::memory_order_acq_rel)) {
            ptr = fresh;
        } else {
            cudaFree(fresh);
            ptr = expected;
        }
    }
    return ptr;
}

void step_upload_raw(const int32_t* h_step) {
    if (cudaMemcpy(step_scratch(), h_step, qsa_step_bytes(), cudaMemcpyHostToDevice) != cudaSuccess) {
        fail("step upload: cudaMemcpy failed");
    }
}

const int32_t* step_upload(int64_t pos, int64_t n_kv_hint, const QsaShapes& s) {
    int32_t h[kStepCount];
    qsa_step_fill(h, pos, s);
    if (n_kv_hint >= 0 && n_kv_hint != (int64_t) h[kStepNKv]) {
        std::fprintf(stderr, "qsa: step upload: n_kv %lld disagrees with pos+1 = %d\n", (long long) n_kv_hint,
                     h[kStepNKv]);
        std::exit(1);
    }
    step_upload_raw(h);
    return step_scratch();
}

const int32_t* step_upload_width(int64_t width, const QsaShapes& s) {
    if (width < 0 || width > INT32_MAX) fail("step upload: invalid width");
    int32_t h[kStepCount] = {};
    h[kStepWidth] = (int32_t) width;
    (void) s;
    step_upload_raw(h);
    return step_scratch();
}

}  // namespace

// ================= THE CAPTURABLE ENTRY POINTS =================

void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append");
    if (step == nullptr) fail("kv_append: step is null");
    const KvHostPools hp = host ? *host : KvHostPools{};
    const uintptr_t cur_mask = reinterpret_cast<uintptr_t>(kcur) | reinterpret_cast<uintptr_t>(vcur);
    const uintptr_t pool_mask = reinterpret_cast<uintptr_t>(k_pool) | reinterpret_cast<uintptr_t>(v_pool) |
                                (hp.k_pool != nullptr
                                     ? (reinterpret_cast<uintptr_t>(hp.k_pool) | reinterpret_cast<uintptr_t>(hp.v_pool))
                                     : uintptr_t{0});
    const bool vec8 = (s.head_dim % 8 == 0) && ((cur_mask & 15u) == 0u) && ((pool_mask & 15u) == 0u);
    const bool vec4 = !vec8 && (s.head_dim % 4 == 0) && ((cur_mask & 15u) == 0u) && ((pool_mask & 7u) == 0u);
    if (vec8) {
        const long long n8 = s.n_head_kv * (s.head_dim / 8);
        kv_append_kernel<8><<<grid_for(n8, THREADS), THREADS, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, hp);
    } else if (vec4) {
        const long long n4 = s.n_head_kv * (s.head_dim / 4);
        kv_append_kernel<4><<<grid_for(n4, THREADS), THREADS, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, hp);
    } else {
        const long long n = s.n_head_kv * s.head_dim;
        kv_append_kernel<1><<<grid_for(n, THREADS), THREADS, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, hp);
    }
    finish_launch("kv_append", stream);
}

void kv_append_steps(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                     int step_stride, const float* kcur, const float* vcur, int kv_stride, int n_tok,
                     const QsaShapes& s, void* stream, const KvHostPools* host) {
    if (n_tok <= 0) return;
    if (n_tok == 1) { kv_append_step(k_pool, v_pool, page_table, step, kcur, vcur, s, stream, host); return; }
    validate(s, "kv_append_steps");
    if (step == nullptr) fail("kv_append_steps: step is null");
    const KvHostPools hp = host ? *host : KvHostPools{};
    const uintptr_t cur_mask = reinterpret_cast<uintptr_t>(kcur) | reinterpret_cast<uintptr_t>(vcur);
    const uintptr_t pool_mask = reinterpret_cast<uintptr_t>(k_pool) | reinterpret_cast<uintptr_t>(v_pool) |
                                (hp.k_pool != nullptr
                                     ? (reinterpret_cast<uintptr_t>(hp.k_pool) | reinterpret_cast<uintptr_t>(hp.v_pool))
                                     : uintptr_t{0});
    const bool stride_al16 = (kv_stride % 4) == 0;
    const bool vec8 = stride_al16 && (s.head_dim % 8 == 0) && ((cur_mask & 15u) == 0u) && ((pool_mask & 15u) == 0u);
    const bool vec4 = !vec8 && stride_al16 && (s.head_dim % 4 == 0) && ((cur_mask & 15u) == 0u) && ((pool_mask & 7u) == 0u);
    if (step_stride < 0 || kv_stride < 0)
        fail("kv_append_steps: invalid stride");
    const int vec = vec8 ? 8 : (vec4 ? 4 : 1);
    const unsigned grid = grid_for(s.n_head_kv * (s.head_dim / vec), THREADS);
    for (int off=0;off<n_tok;) {
        const int count=kv_step_chunk(n_tok-off,1);
        const dim3 launch(grid,unsigned(count));
        if (vec8) kv_append_kernel<8><<<launch, THREADS, 0, (cudaStream_t) stream>>>(
            k_pool,v_pool,page_table,step+size_t(off)*step_stride,kcur+size_t(off)*kv_stride,vcur+size_t(off)*kv_stride,
            int(s.n_head_kv),int(s.head_dim),int(s.page_size),hp,step_stride,kv_stride);
        else if (vec4) kv_append_kernel<4><<<launch, THREADS, 0, (cudaStream_t) stream>>>(
            k_pool,v_pool,page_table,step+size_t(off)*step_stride,kcur+size_t(off)*kv_stride,vcur+size_t(off)*kv_stride,
            int(s.n_head_kv),int(s.head_dim),int(s.page_size),hp,step_stride,kv_stride);
        else kv_append_kernel<1><<<launch, THREADS, 0, (cudaStream_t) stream>>>(
            k_pool,v_pool,page_table,step+size_t(off)*step_stride,kcur+size_t(off)*kv_stride,vcur+size_t(off)*kv_stride,
            int(s.n_head_kv),int(s.head_dim),int(s.page_size),hp,step_stride,kv_stride);
        check_launch("kv_append_steps");
        off += count;
    }
    finish_launch("kv_append_steps", stream);
}

namespace {
bool qsa_topk_identity() {
    const char* v = std::getenv("STRATA_QSA_TOPK_IDENTITY");
    return v && v[0]=='1' && !v[1];
}
bool qsa_index_norm_once() {
    const char* v = std::getenv("STRATA_QSA_INDEX_NORM_ONCE");
    return v && v[0]=='1' && !v[1];
}
bool qsa_attend_normalize_once() {
    const char* v = std::getenv("STRATA_QSA_ATTEND_NORMALIZE_ONCE");
    return v && v[0]=='1' && !v[1];
}
} // namespace

void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* cell_scores, void* stream) {
    validate(s, "qsa_index");
    if (step == nullptr) fail("qsa_index: step is null");
    if (max_blocks <= 0 || max_blocks > INT32_MAX) fail("qsa_index: invalid X-grid");
    const int threads = 32 * (int) s.idx_n_head;
    qsa_index_kernel<<<(unsigned) max_blocks, threads, 0, (cudaStream_t) stream>>>(
        pooled, q_idx, bias, (int) s.idx_n_head, (int) s.idx_dim, s.idx_block, step, cell_scores);
    finish_launch("qsa_index", stream);
}

void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                   int32_t* ids, void* stream) {
    validate(s, "topk_512");
    if (step == nullptr) fail("topk_512: step is null");
    if (cap <= 0 || cap > INT32_MAX || !cell_scores || !ids) fail("topk_512: invalid capacity/buffers");
    if (qsa_topk_identity()) topk_kernel<true><<<1, TOPK_THREADS, 0, (cudaStream_t) stream>>>(cell_scores, step, ids, (int)cap);
    else topk_kernel<false><<<1, TOPK_THREADS, 0, (cudaStream_t) stream>>>(cell_scores, step, ids, (int)cap);
    finish_launch("topk_512", stream);
}

void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                    const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                    uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather");
    if (step == nullptr) fail("kv_gather: step is null");
    if (max_ids <= 0) return;
    if (max_ids > INT32_MAX) fail("kv_gather: capacity exceeds int32 steps");
    const uintptr_t ptr_mask = reinterpret_cast<uintptr_t>(k_pool) | reinterpret_cast<uintptr_t>(v_pool) |
                               reinterpret_cast<uintptr_t>(k_scratch) | reinterpret_cast<uintptr_t>(v_scratch);
    const bool vec8 = (s.head_dim % 8 == 0) && ((ptr_mask & 15u) == 0u);
    const bool vec4 = !vec8 && (s.head_dim % 4 == 0) && ((ptr_mask & 7u) == 0u);
    const uint64_t kv_bytes = estimate_kv_working_set_bytes(1, max_ids, s.n_head_kv, (uint64_t) s.head_dim * 4ULL);
    const bool nt_stream = kv_mall_stream_nt(kv_bytes);
    if (vec8) {
        launch_kv_gather<8>(k_pool, v_pool, page_table, ids, step, max_ids, s, k_scratch, v_scratch, nt_stream, stream);
    } else if (vec4) {
        launch_kv_gather<4>(k_pool, v_pool, page_table, ids, step, max_ids, s, k_scratch, v_scratch, nt_stream, stream);
    } else {
        launch_kv_gather<1>(k_pool, v_pool, page_table, ids, step, max_ids, s, k_scratch, v_scratch, nt_stream, stream);
    }
    finish_launch("kv_gather", stream);
}

void qsa_attend_step(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch,
                     const int32_t* step, int64_t max_ids, const QsaShapes& s, float* attn, float* weights,
                     void* stream) {
    validate(s, "qsa_attend");
    if (step == nullptr) fail("qsa_attend: step is null");
    if (max_ids <= 0) fail("qsa_attend: max_ids must be positive");
    if (max_ids > INT32_MAX || !attn) fail("qsa_attend: invalid capacity/output");
    const bool normalize = qsa_attend_normalize_once();
    const size_t requested = (size_t(max_ids) + 32) * sizeof(float);
    static std::atomic<size_t> s_configured_dev[64][2] = {};
    static std::atomic<int> s_max_shared_dev[64] = {};
    static std::mutex s_attend_smem_mu;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= 64)
        fail("qsa_attend: cudaGetDevice failed");
    auto& configured = s_configured_dev[cur_dev][normalize ? 1 : 0];
    bool global = false;
    if (requested > configured.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(s_attend_smem_mu);
        if (requested > configured.load(std::memory_order_relaxed)) {
            int max_shared = s_max_shared_dev[cur_dev].load(std::memory_order_relaxed);
            if (!max_shared) {
                if (cudaDeviceGetAttribute(&max_shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,cur_dev)!=cudaSuccess || max_shared<=0)
                    fail("qsa_attend: shared-memory capability query failed");
                max_shared = strata::smem_optin_of(max_shared);
                s_max_shared_dev[cur_dev].store(max_shared,std::memory_order_release);
            }
            if (requested > size_t(max_shared)) {
                if (!weights) fail("qsa_attend: long selection requires caller-owned weights workspace");
                global = true;
            } else {
                const auto e = normalize ?
                    cudaFuncSetAttribute(qsa_attend_kernel<true,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int) requested) :
                    cudaFuncSetAttribute(qsa_attend_kernel<false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int) requested);
                if (e != cudaSuccess) fail("qsa_attend: shared opt-in failed");
                configured.store(requested,std::memory_order_release);
            }
        }
    }
#define STRATA_ATTEND_LAUNCH(N,G,B) qsa_attend_kernel<N,G><<<(unsigned)s.n_head,(unsigned)s.head_dim,B,(cudaStream_t)stream>>>(q,k_scratch,v_scratch,step,int(s.n_head),int(s.n_head_kv),int(s.head_dim),int(max_ids),attn,weights)
    if (global) { STRATA_ATTEND_LAUNCH(true,true,32*sizeof(float)); }
    else if (normalize) { STRATA_ATTEND_LAUNCH(true,false,requested); }
    else { STRATA_ATTEND_LAUNCH(false,false,requested); }
#undef STRATA_ATTEND_LAUNCH
    finish_launch("qsa_attend", stream);
}

// ================= host entry points =================

void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s) {
    if (host_step == nullptr) return;
    if (pos < 0 || pos >= INT32_MAX || s.idx_block <= 0) fail("qsa_step_fill: invalid pos or idx_block");
    const int64_t n_kv = pos + 1;
    host_step[kStepPos] = (int32_t) pos;
    host_step[kStepNKv] = (int32_t) n_kv;
    host_step[kStepNBid] = (int32_t) (n_kv / s.idx_block);
    host_step[kStepWidth] = (int32_t) qsa_selection_width(n_kv, s);
}

void kv_append(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos,
               const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (pos < 0) { validate(s, "kv_append"); fail("kv_append: pos < 0"); }
    kv_append_step(k_pool, v_pool, page_table, step_upload(pos, -1, s), kcur, vcur, s, stream);
}

void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm,
                        float eps, const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream) {
    validate(s, "indexer_key_append");
    if (pos_dev == nullptr) fail("indexer_key_append: pos_dev is null");
    if (b.tail == nullptr || b.dead == nullptr || b.pooled == nullptr || b.block_pos == nullptr)
        fail("indexer_key_append: the indexer buffers are not all set (tail/dead/pooled/block_pos)");
    const int threads = (int) s.idx_dim;
    const size_t smem = (size_t) s.idx_dim * sizeof(double);
    if (qsa_index_norm_once()) indexer_key_append_kernel<true><<<1, threads, smem, (cudaStream_t) stream>>>(
        raw, pos_dev, (int) pos_base, w_k_norm, eps, b.tail, b.dead, b.pooled, b.block_pos, (int) s.idx_dim,
        (int) s.idx_block, (int) s.n_rot, cos_tab, sin_tab, mrope_table());
    else indexer_key_append_kernel<false><<<1, threads, smem, (cudaStream_t) stream>>>(
        raw, pos_dev, (int) pos_base, w_k_norm, eps, b.tail, b.dead, b.pooled, b.block_pos, (int) s.idx_dim,
        (int) s.idx_block, (int) s.n_rot, cos_tab, sin_tab, mrope_table());
    finish_launch("indexer_key_append", stream);
}

void qsa_index(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias, const QsaShapes& s,
               int64_t n_kv, float* cell_scores, void* stream) {
    validate(s, "qsa_index");
    if (n_bid < 0 || n_kv <= 0) fail("qsa_index: n_bid < 0 or n_kv <= 0");
    if ((n_kv / s.idx_block) != n_bid) {
        std::fprintf(stderr, "qsa: qsa_index: n_bid %lld is not n_kv %lld / r %lld\n", (long long) n_bid,
                     (long long) n_kv, (long long) s.idx_block);
        std::exit(1);
    }
    qsa_index_step(pooled, q_idx, bias, s, step_upload(n_kv - 1, n_kv, s), n_bid + 1, cell_scores, stream);
}

void topk_512(const float* cell_scores, int64_t n_kv, const QsaShapes& s, int64_t cap, int32_t* ids,
              void* stream) {
    validate(s, "topk_512");
    if (n_kv <= 0) return;
    if (n_kv > INT32_MAX) {
        std::fprintf(stderr, "qsa: topk_512: n_kv %lld exceeds int32 cell count %lld\n",
                     (long long) n_kv, (long long) INT32_MAX);
        std::exit(1);
    }
    if (cap > INT32_MAX || cap < qsa_selection_width(n_kv,s)) fail("topk_512: output capacity too small");
    const int32_t* step = step_upload(n_kv-1,n_kv,s);
    if (qsa_topk_identity()) topk_kernel<true><<<1,TOPK_THREADS,0,(cudaStream_t)stream>>>(cell_scores,step,ids,(int)cap);
    else topk_kernel<false><<<1,TOPK_THREADS,0,(cudaStream_t)stream>>>(cell_scores,step,ids,(int)cap);
    finish_launch("topk_512",stream);
}

void kv_gather(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids,
               int64_t n_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather");
    if (n_ids <= 0) return;
    kv_gather_step(k_pool, v_pool, page_table, ids, step_upload_width(n_ids, s), n_ids, s, k_scratch,
                   v_scratch, stream);
}

void qsa_attend(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, int64_t n_ids,
                const QsaShapes& s, float* attn, float* weights, void* stream) {
    validate(s, "qsa_attend");
    if (n_ids < 0) fail("qsa_attend: n_ids < 0");
    if (n_ids == 0) {
        qsa_attend_step(q, k_scratch, v_scratch, step_upload_width(0, s),
                        1, s, attn, weights, stream);
        return;
    }
    qsa_attend_step(q, k_scratch, v_scratch, step_upload_width(n_ids, s), n_ids, s, attn, weights, stream);
}

void qsa_gate_apply_f32(const float* attn, const float* q_full, const QsaShapes& s, float* out, void* stream) {
    validate(s, "qsa_gate_apply_f32");
    const long long n = s.n_head * s.head_dim;
    qsa_gate_apply_impl_kernel<false><<<grid_for(n, 256), 256, 0, (cudaStream_t) stream>>>(
        attn, q_full, (int) s.n_head, (int) s.head_dim, out);
    finish_launch("qsa_gate_apply_f32", stream);
}

void qsa_gate_apply(const float* attn, const float* q_full, const QsaShapes& s, uint16_t* out, void* stream) {
    validate(s, "qsa_gate_apply");
    const long long n = s.n_head * s.head_dim;
    qsa_gate_apply_impl_kernel<true><<<grid_for(n, 256), 256, 0, (cudaStream_t) stream>>>(
        attn, q_full, (int) s.n_head, (int) s.head_dim, out);
    finish_launch("qsa_gate_apply", stream);
}

}  // namespace strata::kernels
