// src/kernels/cuda/qsa_select_common.cuh - shared constants, Wave32 DPP warp reductions,
// lock-free per-device atomic property cache, and base reference QSA select kernels.
// Included by qsa_select.cu inside namespace strata::kernels.
#pragma once

namespace {

inline bool env_default_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}
inline int env_tristate(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
}
inline bool env_is_1(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool qsa_rows_env() {
    return env_is_1("STRATA_QSA_ROWS");
}
inline bool topk_old_env() {
    return std::getenv("STRATA_TOPK_OLD") != nullptr;
}


// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
constexpr unsigned long long kQsaWarpFullMask = 0xffffffffffffffffull;
#else
constexpr unsigned long long kQsaWarpFullMask = 0xffffffffull;
#endif
#else
constexpr unsigned int kQsaWarpFullMask = 0xffffffffu;
#endif

// Wave 24: RDNA3/RDNA4 (gfx11/gfx12) in-register Wave32 DPP (permlanex16 + row_xmask),
// eliminating ds_bpermute LDS traffic in hot block-scorer and top-k warp reductions.
// Excluded on gfx906 (Wave64 / STRATA_HIP_GFX906) and non-HIP (CUDA) builds.
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
#define STRATA_QSA_DPP_W32 1
#else
#define STRATA_QSA_DPP_W32 0
#endif

template <int O>
__device__ __forceinline__ int qsa_shfl_xor_i32(int v) {
#if STRATA_QSA_DPP_W32
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
        return __builtin_amdgcn_mov_dpp(v, 0x160 | O, 0xF, 0xF, false);
#else
        return __builtin_amdgcn_ds_swizzle(v, 0x8000 | (O << 10) | 0x1F);
#endif
    }
#else
    return __shfl_xor_sync(kQsaWarpFullMask, v, O);
#endif
}

template <int O>
__device__ __forceinline__ unsigned int qsa_shfl_xor_u32(unsigned int v) {
#if STRATA_QSA_DPP_W32
    return (unsigned int) qsa_shfl_xor_i32<O>((int) v);
#else
    return __shfl_xor_sync(kQsaWarpFullMask, v, O);
#endif
}

template <int O>
__device__ __forceinline__ float qsa_shfl_xor_f32(float v) {
#if STRATA_QSA_DPP_W32
    return __int_as_float(qsa_shfl_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(kQsaWarpFullMask, v, O);
#endif
}

__device__ __forceinline__ float qsa_warp_sum_f32(float v) {
    v += qsa_shfl_xor_f32<16>(v);
    v += qsa_shfl_xor_f32<8>(v);
    v += qsa_shfl_xor_f32<4>(v);
    v += qsa_shfl_xor_f32<2>(v);
    v += qsa_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ int qsa_warp_sum_i32(int v) {
    v += qsa_shfl_xor_i32<16>(v);
    v += qsa_shfl_xor_i32<8>(v);
    v += qsa_shfl_xor_i32<4>(v);
    v += qsa_shfl_xor_i32<2>(v);
    v += qsa_shfl_xor_i32<1>(v);
    return v;
}

__device__ __forceinline__ unsigned int qsa_warp_sum_u32(unsigned int v) {
    v += qsa_shfl_xor_u32<16>(v);
    v += qsa_shfl_xor_u32<8>(v);
    v += qsa_shfl_xor_u32<4>(v);
    v += qsa_shfl_xor_u32<2>(v);
    v += qsa_shfl_xor_u32<1>(v);
    return v;
}

// Unified lock-free per-device atomic property cache (Wave 24):
// replaces repeated per-helper cudaGetDevice + cudaGetDeviceProperties queries.
struct QsaDevicePropsCacheEntry {
    std::atomic<int> state{0};  // 0 = uninit, 1 = populating, 2 = valid, 3 = failed
    int warp_size = 0;
    int multi_processor_count = 0;
    size_t shared_mem_per_block = 0;
    int major = 0;
    int minor = 0;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    char gcn_arch_name[256] = {};
    bool is_gfx12_or_gfx11_wmma = false;
    bool is_gfx103 = false;
    int thread_arch = 0;  // 2 = gfx12, 1 = discrete rdna3, 0 = other
#endif
};

inline const QsaDevicePropsCacheEntry* qsa_device_props_for(int dev) {
    if (dev < 0 || dev >= 64) return nullptr;
    static QsaDevicePropsCacheEntry entries[64];
    QsaDevicePropsCacheEntry& e = entries[dev];
    int s = e.state.load(std::memory_order_acquire);
    if (s == 2) return &e;
    if (s == 3) return nullptr;
    int expected = 0;
    if (e.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        cudaDeviceProp prop{};
        const bool ok = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        cudaGetLastError();
        if (ok) {
            e.warp_size = prop.warpSize;
            e.multi_processor_count = prop.multiProcessorCount;
            e.shared_mem_per_block = prop.sharedMemPerBlock;
            e.major = prop.major;
            e.minor = prop.minor;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
            std::snprintf(e.gcn_arch_name, sizeof(e.gcn_arch_name), "%s", prop.gcnArchName);
            e.is_gfx12_or_gfx11_wmma =
                std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 ||
                std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 ||
                strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
            e.is_gfx103 = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0;
            e.thread_arch = gfx_arch_is_gfx12(prop.gcnArchName) ? 2
                            : gfx_arch_is_discrete_rdna3(prop.gcnArchName) ? 1 : 0;
#endif
            e.state.store(2, std::memory_order_release);
            return &e;
        }
        e.state.store(3, std::memory_order_release);
        return nullptr;
    }
    while ((s = e.state.load(std::memory_order_acquire)) == 1) {}
    return s == 2 ? &e : nullptr;
}

inline const QsaDevicePropsCacheEntry* qsa_current_device_props(int* out_dev = nullptr) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return nullptr;
    }
    if (out_dev != nullptr) *out_dev = dev;
    return qsa_device_props_for(dev);
}

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == strata::core::kCompiledGeometry.idx_key_dim && IDX_HEADS == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
d = qsa_warp_sum_f32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        STRATA_HIP_LDS_BARRIER();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        STRATA_HIP_LDS_BARRIER();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        if (shift > 0) STRATA_HIP_LDS_BARRIER();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    s_a[t] = sel;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    STRATA_HIP_LDS_BARRIER();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


}  // namespace
