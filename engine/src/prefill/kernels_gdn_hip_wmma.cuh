// Split module from engine/src/prefill/kernels.cu: HIP WMMA chunked GDN kernels and fused dispatch.
// RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB Infinity Cache, ROCm 10.2 / HIP) optimized.
#pragma once

#if defined(__HIPCC__)
// STRATA_GDN_CHUNKED=1 on the gfx11 matrix cores: the recurrence in chunks of 16 tokens (the WY form),
// FP16/BF16 operands and FP32 accumulation, with output norm fused. Per value head, gamma_t is the
// gate's sum from the chunk's start to t (inclusive; the code's sg) and S0 the state before the chunk:
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),  T = (I + A)^-1,  P[t][i] = exp(gamma_t - gamma_i) q_t.k_i (i <= t),
//   Y = beta (V - exp(gamma) K S0),  D = T Y,  o = exp(gamma) Q S0 + P D,
//   S = exp(gamma_last) S0 + K^T (exp(gamma_last - gamma) D).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_GDN_WMMA 1
#endif
constexpr int GW_CK = 16;          // tokens per chunk (a WMMA tile)
constexpr int GW_SA_LD = GW_CK + 1; // padded stride (17) eliminates 2-way LDS bank conflicts on 32-bank RDNA3 LDS
constexpr int GW_NW = S / 16;      // the scan's waves per block: one per 16 value columns
constexpr int GW_VPK = HV / HK;    // value heads per key head: the prep's waves per block
constexpr int GW_KP = S + 8;       // the scan's padded FP16 k / q rows
constexpr int GW_SKT_LD = GW_CK; // 16 halfs = 32 B (16 B aligned): keeps gdn_wmma_scan_kernel <= 32,768 B LDS for 2 WG/CU on gfx1101
constexpr int GW_AHEAD = 3;        // the scan warms the cache this many chunks ahead
constexpr int64_t kGdnWmmaMin = 64;
constexpr int64_t kGdnW12MinT = kGdnWmmaMin;
static_assert(S == 128 && GW_NW == 8, "gdn_wmma kernels assume S == 128 (GW_NW == 8, Wave32)");
static_assert(kGfx1101WaveSize == 32 && GW_CK == 16 && (GW_SA_LD & 1) == 1 && (GW_SKT_LD % 8) == 0,
              "gdn_wmma requires gfx1101 Wave32 and bank-conflict-free LDS strides");

inline int gdn_parse_env_int(const char* v, int def) {
    if (v == nullptr || v[0] == '\0') return def;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return def;
    if ((errno == ERANGE && parsed == LONG_MAX) || parsed > (long) INT_MAX) return INT_MAX;
    if ((errno == ERANGE && parsed == LONG_MIN) || parsed < (long) INT_MIN) return INT_MIN;
    return (int) parsed;
}
inline int64_t gdn_parse_env_i64(const char* v, int64_t def) {
    if (v == nullptr || v[0] == '\0') return def;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v) return def;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return def;
    if (errno == ERANGE) return parsed < 0 ? INT64_MIN : INT64_MAX;
    return (int64_t) parsed;
}

inline int gdn_chunked_env() {   // -1 unset, else the number
    static const int cached = [] {
        const char* e = std::getenv("STRATA_GDN_CHUNKED");
        return (e == nullptr || e[0] == '\0') ? -1 : gdn_parse_env_int(e, 0);
    }();
    return cached;
}
inline bool gdn_chunked_auto_with_env(int64_t T, int chunked_env) {   // unset: only on gfx12, only for long chunks (the caller has checked the device)
    if (chunked_env >= 0) return false;
    const char* lo_e = std::getenv("STRATA_GDN_CHUNKED_MIN");
    const int64_t lo = gdn_parse_env_i64(lo_e, (int64_t) 30000);
    if (T < lo) return false;
    const char* d_e = std::getenv("STRATA_GFX12_DEFAULTS");
    const bool gfx12_defaults = !(d_e != nullptr && d_e[0] == '0');
    return gfx12_defaults;
}
inline bool gdn_chunked_auto(int64_t T) {
    return gdn_chunked_auto_with_env(T, gdn_chunked_env());
}
// Opt-in Wave32 BF16->FP32 WMMA chunked GDN prefill on RDNA3 / gfx11 (default OFF, ΔKLD=0.0 when off).
// Compile-time STRATA_GDN_MMA_DEFAULT=1 (CMake option STRATA_GDN_MMA) sets the default; runtime STRATA_GDN_MMA=1/0 overrides.
inline bool gdn_mma_bf16_on() {
    static const bool cached = [] {
        const char* e = std::getenv("STRATA_GDN_MMA");
        if (e != nullptr && e[0] != '\0') return gdn_parse_env_int(e, 0) != 0;
#if defined(STRATA_GDN_MMA_DEFAULT) && STRATA_GDN_MMA_DEFAULT
        return true;
#else
        return false;
#endif
    }();
    return cached;
}
// Wave AA (AA-7): Opt-in (default OFF, ΔKLD=0.0 when unset) RDNA3 gfx1101 WMMA GroupSize=8 tile swizzling
// and s_setprio(1/0) wave priority bracketing.
inline bool rdna3_wmma_swizzle_enabled() {
    static const bool cached = gdn_parse_env_int(std::getenv("STRATA_RDNA3_WMMA_SWIZZLE"), 0) > 0;
    return cached;
}
__device__ __forceinline__ float gw_safe_exp(float x) {
    // Wave s11p36/s11p54: contractive GDN decay clamp + native RDNA3 v_exp_f32
    constexpr float kLog2E = 1.4426950408889634f;
    return isfinite(x) ? exp2f(fminf(fmaxf(x, -80.0f), 0.0f) * kLog2E) : 0.0f;
}

template <int GroupSize = 8>
__device__ __forceinline__ void rdna3_swizzle_tile_id(
    int bx, int by, int grid_x, int grid_y, int& out_m_blk, int& out_n_blk) {
    static_assert(GroupSize > 0, "GroupSize must be positive");
    if (grid_x <= 0 || grid_y <= 0) { out_m_blk = by; out_n_blk = bx; return; }
    const int linear = by * grid_x + bx;
    const int blocks_per_group = GroupSize * grid_x;
    const int group_id = linear / blocks_per_group;
    const int first_m = group_id * GroupSize;
    const int group_m = min(GroupSize, grid_y - first_m);
    const int rem = linear - group_id * blocks_per_group;
    out_m_blk = first_m + (rem % group_m);
    out_n_blk = rem / group_m;
}
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
#define STRATA_RDNA3_WMMA_SETPRIO(prio) __builtin_amdgcn_s_setprio((prio))
#else
#define STRATA_RDNA3_WMMA_SETPRIO(prio) ((void) 0)
#endif
typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef __bf16 gw_b16 __attribute__((ext_vector_type(16)));
typedef __bf16 gw_b8 __attribute__((ext_vector_type(8)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4 __attribute__((ext_vector_type(4)));

template <bool BF16>
struct GwTraits;

template <>
struct GwTraits<false> {
    using elem_t = _Float16;
    using vec16_t = gw_h16;
    using vec8_t = gw_h8;
    __device__ static __forceinline__ elem_t from_f32(float x) { return (_Float16) x; }
    __device__ static __forceinline__ unsigned pack2(float a, float b) {
        const gw_h2 p = {(_Float16) a, (_Float16) b};
        return __builtin_bit_cast(unsigned, p);
    }
    __device__ static __forceinline__ gw_f8 mma(vec16_t a, vec16_t b, gw_f8 c) {
#if defined(STRATA_GDN_WMMA)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();
#endif
    }
};

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
using pf_bf16_v16_short = short __attribute__((ext_vector_type(16)));
using pf_bf16_v16_bf16  = __bf16 __attribute__((ext_vector_type(16)));

template <typename A, typename B, typename C>
__device__ __forceinline__ auto pf_wmma_bf16_w32_adapt(A a, B b, C c, int)
    -> decltype(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c)) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C pf_wmma_bf16_w32_adapt(A a, B b, C c, long) {
    using AltT = typename std::conditional<std::is_same<A, pf_bf16_v16_short>::value,
                                           pf_bf16_v16_bf16, pf_bf16_v16_short>::type;
    AltT aa, bb;
    __builtin_memcpy(&aa, &a, sizeof(aa));
    __builtin_memcpy(&bb, &b, sizeof(bb));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C pf_wmma_bf16_w32(A a, B b, C c) {
    return pf_wmma_bf16_w32_adapt(a, b, c, 0);
}
#endif

template <>
struct GwTraits<true> {
    using elem_t = __bf16;
    using vec16_t = gw_b16;
    using vec8_t = gw_b8;
    __device__ static __forceinline__ elem_t from_f32(float x) { return __builtin_bit_cast(__bf16, bf(x)); }
    __device__ static __forceinline__ unsigned pack2(float a, float b) {
        return (unsigned) bf(a) | ((unsigned) bf(b) << 16);
    }
    __device__ static __forceinline__ gw_f8 mma(vec16_t a, vec16_t b, gw_f8 c) {
#if defined(STRATA_GDN_WMMA)
        return pf_wmma_bf16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();
#endif
    }
};

struct GwSel { unsigned even, odd; };
__device__ __forceinline__ GwSel gw_sel(int hi) { return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u}; }
template <bool BF16 = false>
__device__ __forceinline__ typename GwTraits<BF16>::vec16_t gw_acc_to_b(gw_f8 x, GwSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const unsigned own = GwTraits<BF16>::pack2(x[2 * m], x[2 * m + 1]);
#if defined(STRATA_GDN_WMMA)
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m] = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(typename GwTraits<BF16>::vec16_t, wd);
}
template <bool BF16 = false>
__device__ __forceinline__ typename GwTraits<BF16>::vec16_t gw_ld(const typename GwTraits<BF16>::elem_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(typename GwTraits<BF16>::vec16_t, ab);
}
__device__ __forceinline__ void gw_lds_wait() {
#if defined(STRATA_GDN_WMMA)
    ::strata::core::hip_lds_wait();
#else
    __threadfence_block();
#endif
}
// WGP-safe LDS-only barrier matching wmma_gemm.cu: prevents ROCm clang from reordering LDS ops or dropping
// lgkmcnt(0) before s_barrier in WGP mode on gfx11, without stalling global loads in flight.
__device__ __forceinline__ void gw_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}
// Pure RDNA3 Wave32 DPP inclusive 16-lane prefix sum (row_shr:1/2/4/8, bound_ctrl=true zeroes OOB lanes 0..d-1).
__device__ __forceinline__ float gw_incl_scan16(float g) {
    g += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g), 0x111, 0xF, 0xF, true));
    g += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g), 0x112, 0xF, 0xF, true));
    g += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g), 0x114, 0xF, 0xF, true));
    g += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g), 0x118, 0xF, 0xF, true));
    return g;
}

template<bool H16 = false, bool BF16 = false, bool Swizzle = false>
__global__ void __launch_bounds__(32 * GW_VPK, 4) gdn_wmma_prep_kernel(const float* __restrict__ h, const _Float16* __restrict__ h16,
                                                                 const float* __restrict__ gate,
                                                                 const float* __restrict__ beta,
                                                                 typename GwTraits<BF16>::elem_t* __restrict__ tp,
                                                                 int64_t T) {
    using Traits = GwTraits<BF16>;
    using ElemT = typename Traits::elem_t;
    using Vec16 = typename Traits::vec16_t;
    __shared__ __align__(16) float sa[GW_VPK][GW_CK * GW_SA_LD], sg[GW_VPK][GW_CK], sb[GW_VPK][GW_CK];
    static_assert(sizeof(sa) + sizeof(sg) + sizeof(sb) <= 65536u,
                  "gdn_wmma_prep_kernel LDS exceeds gfx1101 64 KiB/CU");
    int ch = blockIdx.y, qh = blockIdx.x;
    if constexpr (Swizzle) {
        rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, ch, qh);
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int vh = qh + w * HK;
    const int64_t t0 = (int64_t) ch * GW_CK;
    gw_f8 kk = {}, qk = {};
    {
        const bool ok = t0 + c < T;
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
        if constexpr (H16) {
            const _Float16* ht = h16 + (ok ? t0 + c : 0) * C;
#pragma unroll
            for (int j = 0; j < S / 16; ++j) {
                Vec16 ka = {}, qa = {};
                if (ok) {
                    if constexpr (BF16) {
                        const gw_h16 kh = gw_ld<false>(ht + HK * S + qh * S + 16 * j);
                        const gw_h16 qh16 = gw_ld<false>(ht + qh * S + 16 * j);
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            ka[e] = Traits::from_f32((float) kh[e]);
                            qa[e] = Traits::from_f32((float) qh16[e]);
                        }
                    } else {
                        ka = gw_ld<false>(ht + HK * S + qh * S + 16 * j);
                        qa = gw_ld<false>(ht + qh * S + 16 * j);
                    }
                }
                kk = Traits::mma(ka, ka, kk);
                qk = Traits::mma(qa, ka, qk);
            }
        } else {
            const float* ht = h + (ok ? t0 + c : 0) * C;
#pragma unroll
            for (int j = 0; j < S / 16; ++j) {
                Vec16 ka, qa;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const gw_f4 k4 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + 16 * j + 4 * i);
                    const gw_f4 q4 = *reinterpret_cast<const gw_f4*>(ht + qh * S + 16 * j + 4 * i);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        ka[4 * i + e] = Traits::from_f32(ok ? k4[e] : 0.0f);
                        qa[4 * i + e] = Traits::from_f32(ok ? q4[e] : 0.0f);
                    }
                }
                kk = Traits::mma(ka, ka, kk);
                qk = Traits::mma(qa, ka, qk);
            }
        }
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }
    }
    if (l < GW_CK) {
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
        g = gw_incl_scan16(g);
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    gw_lds_wait();
    ElemT* out = tp + ((int64_t) ch * HV + vh) * (2 * GW_CK * GW_CK);
    const float sg_c = sg[w][c];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        const float decay = (c <= t) ? gw_safe_exp(sg[w][t] - sg_c) : 0.0f;
        sa[w][t * GW_SA_LD + c] = (c < t) ? (sb[w][t] * decay * kk[v]) : 0.0f;
        out[GW_CK * GW_CK + t * GW_CK + c] = Traits::from_f32((c <= t) ? (decay * qk[v]) : 0.0f);
    }
    gw_lds_wait();
    if (l < GW_CK) {
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_SA_LD + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + c] = Traits::from_f32(v);
        }
    }
}

#if defined(__linux__)
// Native H16: two key heads per CTA. One wave computes the K.K/Q.K
// tiles once for its key, then solves BOTH value heads in parallel:
// the two 16-lane DPP rows have independent prefix sums and triangular
// systems. Keep the original prep intact as the reference for all modes.
template<bool CausalP = false, bool Factors = false, bool InlineGate = false>
__global__ void __launch_bounds__(64, 4) gdn_gram_once_kernel(const _Float16* __restrict__ h16,
                                                            const float* __restrict__ gate,
                                                            const float* __restrict__ beta,
                                                            _Float16* __restrict__ tp, int64_t T, GdnGateWork job = {}) {
    __shared__ __align__(16) float sa[2][2][GW_CK * GW_SA_LD], sg[2][2][GW_CK], sb[2][2][GW_CK];
    static_assert(sizeof(sa) + sizeof(sg) + sizeof(sb) <= 65536u,
                  "gdn_gram_once_kernel LDS exceeds gfx1101 64 KiB/CU");
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int ch = blockIdx.y, qh = gdn_gram_key(blockIdx.x, w);
    const int64_t row = int64_t(ch) * GW_CK + c;
    const bool ok = row < T;
    const _Float16* ht = h16 + (ok ? row : 0) * C;
    gw_f8 kk = {}, qk = {};
#pragma unroll
    for (int j = 0; j < S / 16; ++j) {
        gw_h16 ka = {}, qa = {};
        if (ok) {
            ka = gw_ld<false>(ht + HK * S + qh * S + 16 * j);
            qa = gw_ld<false>(ht + qh * S + 16 * j);
        }
        kk = GwTraits<false>::mma(ka, ka, kk);
        qk = GwTraits<false>::mma(qa, ka, qk);
    }
    const int vh = gdn_gram_value(qh, hi);
    static_assert(!InlineGate || Factors);
    GdnGatePair gb{};
    if constexpr (InlineGate) {
        if (ok) gb = gdn_make_gate(job.ab, job.dt, job.ssm_a, row, vh);
    } else {
        if (ok) gb = {gate[row * HV + vh], beta[row * HV + vh]};
    }
    const float g = gw_incl_scan16(gb.gate);
    const float b = gb.beta;
    sg[w][hi][c] = g;
    sb[w][hi][c] = b;
    gw_lds_wait();
    constexpr int tile = GW_CK * GW_CK;
    _Float16* chunk = tp + int64_t(ch) * HV * 2 * tile;
    if constexpr (Factors) {
        const float last = sg[w][hi][GW_CK - 1];
        auto* f = reinterpret_cast<float*>(chunk + vh * 2 * tile);
        float prefix, suffix;
        gdn_scan_decay(prefix, suffix, g, last, [](float x) { return gw_safe_exp(x); });
        f[gdn_factor_slot(0, c)] = prefix;
        f[gdn_factor_slot(1, c)] = suffix;
        f[gdn_factor_slot(2, c)] = b;
    }
    // WMMA accumulator layout still splits even/odd rows across wave
    // halves. Each lane applies both independent decays to its own cells.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        _Float16* out = chunk + gdn_gram_value(qh, pass) * 2 * tile;
        const float sg_c = sg[w][pass][c];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const float decay = (c <= t) ? gw_safe_exp(sg[w][pass][t] - sg_c) : 0.0f;
            sa[w][pass][t * GW_SA_LD + c] = (c < t) ? (sb[w][pass][t] * decay * kk[v]) : 0.0f;
            if constexpr (CausalP || Factors) {
                if (c <= t) out[tile + t * GW_CK + c] = GwTraits<false>::from_f32(decay * qk[v]);
            } else {
                out[tile + t * GW_CK + c] = GwTraits<false>::from_f32((c <= t) ? (decay * qk[v]) : 0.0f);
            }
        }
    }
    gw_lds_wait();
    // Lane c of each half solves column c in the same FP32 FMA order.
    float tc[GW_CK];
#pragma unroll
    for (int t = 0; t < GW_CK; ++t) {
        float v = t == c ? 1.0f : 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-sa[w][hi][t * GW_SA_LD + k], tc[k], v);
        tc[t] = v;
        chunk[vh * 2 * tile + t * GW_CK + c] = GwTraits<false>::from_f32(v);
    }
}
#endif

struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    gw_h8 vhalf;
    float g, b, suffix;
    unsigned tp;
};
template<bool H16 = false, bool HalfV = false, bool CausalP = false, bool Factors = false>
__device__ __forceinline__ void gw_load(GwChunk& in, const float* __restrict__ h, const _Float16* __restrict__ h16,
                                        const float* __restrict__ gate,
                                        const float* __restrict__ beta, const unsigned* __restrict__ tp, int64_t t0,
                                        int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const unsigned* tile = tp + ((t0 / GW_CK) * HV + vh) * (GW_CK * GW_CK);
    if constexpr (CausalP || Factors) {
        const uint32_t mask = gdn_causal_p_mask(threadIdx.x);
        in.tp = mask ? tile[threadIdx.x] & mask : 0u;
    } else {
        in.tp = tile[threadIdx.x];
    }
    if constexpr (H16) {
        const _Float16* ht = h16 + std::min<int64_t>(t0 + t, T - 1) * C;
        const gw_h8 kh = *reinterpret_cast<const gw_h8*>(ht + HK * S + qh * S + r);
        const gw_h8 qh8 = *reinterpret_cast<const gw_h8*>(ht + qh * S + r);
        const gw_h8 vh8 = *reinterpret_cast<const gw_h8*>(ht + 2 * HK * S + vh * S + r);
        if constexpr (HalfV) in.vhalf = vh8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            in.k0[i] = (float) kh[i]; in.k1[i] = (float) kh[i + 4];
            in.q0[i] = (float) qh8[i]; in.q1[i] = (float) qh8[i + 4];
            if constexpr (!HalfV) { in.v0[i] = (float) vh8[i]; in.v1[i] = (float) vh8[i + 4]; }
        }
    } else {
        const float* ht = h + std::min<int64_t>(t0 + t, T - 1) * C;
        in.k0 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + r);
        in.k1 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + r + 4);
        in.q0 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r);
        in.q1 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r + 4);
        in.v0 = *reinterpret_cast<const gw_f4*>(ht + 2 * HK * S + vh * S + r);
        in.v1 = *reinterpret_cast<const gw_f4*>(ht + 2 * HK * S + vh * S + r + 4);
    }
    if (threadIdx.x < GW_CK) {
        if constexpr (Factors) {
            const auto* f = reinterpret_cast<const float*>(tile);
            in.g = f[gdn_factor_slot(0, threadIdx.x)];
            in.suffix = f[gdn_factor_slot(1, threadIdx.x)];
            in.b = f[gdn_factor_slot(2, threadIdx.x)];
        } else {
            const int64_t tl = std::min<int64_t>(t0 + threadIdx.x, T - 1);
            in.g = gate[tl * HV + vh];
            in.b = beta[tl * HV + vh];
        }
    }
}
__device__ __forceinline__ void gw_load(GwChunk& in, const float* __restrict__ h, const float* __restrict__ gate,
                                        const float* __restrict__ beta, const unsigned* __restrict__ tp, int64_t t0,
                                        int64_t T, int vh, int qh) {
    gw_load<false>(in, h, nullptr, gate, beta, tp, t0, T, vh, qh);
}
__device__ __forceinline__ unsigned gw_touch(const float* __restrict__ h, const float* __restrict__ z, int64_t t0,
                                             int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    const float* p = kind == 0 ? h + (t0 + t) * C + HK * S + qh * S
                   : kind == 1 ? h + (t0 + t) * C + qh * S
                   : kind == 2 ? h + (t0 + t) * C + 2 * HK * S + vh * S
                               : z + (t0 + t) * HV * S + vh * S;
    return __float_as_uint(p[32 * (part & 3)]);
}

#if defined(__gfx1101__)
template<unsigned V>
__device__ __forceinline__ float gw_rms_share(float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(x), gdn_rms_broadcast(V)));
}
#endif

template<bool H16 = false, bool BF16 = false, bool DecayOnce = false, bool ShareRms = false, bool HalfV = false, bool DirectOut = false, bool CausalP = false, bool Factors = false>
__global__ void __launch_bounds__(GW_NW * 32, 1) gdn_wmma_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const _Float16* __restrict__ h16,
                                                                   const float* __restrict__ gate, const float* __restrict__ beta,
                                                                   const float* __restrict__ z, const float* __restrict__ gamma,
                                                                   const unsigned* __restrict__ tp, float eps,
                                                                   uint16_t* __restrict__ y16, int64_t T, int64_t ld16) {
    using Traits = GwTraits<BF16>;
    using ElemT = typename Traits::elem_t;
    using Vec16 = typename Traits::vec16_t;
    using Vec8 = typename Traits::vec8_t;
    __shared__ __attribute__((aligned(16))) ElemT sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * GW_SKT_LD],
        stp[2 * GW_CK * GW_CK];
    static_assert(!HalfV || (H16 && !BF16));
    static_assert(!Factors || (H16 && !BF16 && DecayOnce && GW_CK == 16));
    static_assert(!DirectOut || (H16 && !BF16 && ((!HalfV && !ShareRms && !DecayOnce) ||
                                                  (HalfV && ShareRms && DecayOnce && Factors))));
    static_assert(!CausalP || (H16 && !BF16 && !HalfV && !ShareRms && !DecayOnce && !DirectOut && GW_CK == 16));
    using VCell = std::conditional_t<HalfV, _Float16, float>;
    __shared__ __attribute__((aligned(16))) VCell sv[GW_CK * S];
    __shared__ __attribute__((aligned(16))) float so[DirectOut ? 1 : GW_CK * S], sn[GW_CK * GW_NW];
    __shared__ __align__(16) float sg[DecayOnce ? 2 * GW_CK : GW_CK], sb[GW_CK];
    static_assert(2 * (sizeof(sk) + sizeof(sq) + sizeof(skt) + sizeof(stp) + sizeof(sv) + sizeof(so) + sizeof(sn) +
                       sizeof(sg) + sizeof(sb)) <= 65536u,
                  "gdn_wmma_scan_kernel must fit 2 WG/CU in gfx1101 64 KiB LDS (<= 32,768 B/WG)");
    const ElemT *st_ = stp, *sp_ = stp + GW_CK * GW_CK;
    const int vh = blockIdx.x, qh = vh % HK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    const size_t rs = (size_t) HV * S;
    const int64_t vh_off = (int64_t) vh * S;
    const int64_t vh_sr = vh_off + sr;
    const int out_col = gdn_out_col(threadIdx.x);
    const int64_t vh_out_col = vh_off + out_col;
    const GwSel ps = gw_sel(hi);
    gw_f8 s[S / 16];
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh_off + col];
    const float g_col = __ldg(gamma + col);
    const float out_scale = rsqrtf((float) S);
    GwChunk cur;
    gw_load<H16, HalfV, CausalP, Factors>(cur, h, h16, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float* o = &so[st * S + sr];
        gw_h8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = (_Float16) (o[i] * sigm(i < 4 ? z0[i] : z1[i - 4]));
        *reinterpret_cast<uint4*>(y16 + (c0 + st) * ld16 + vh_sr) = __builtin_bit_cast(uint4, r);
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        {
            Vec8 kh, qq;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = Traits::from_f32(i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq[i] = Traits::from_f32(i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                skt[(sr + i) * GW_SKT_LD + st] = kh[i];
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
            // The producer already rounded V to binary16. Move the
            // existing widening past LDS; don't round the FP32 Y arithmetic.
            if constexpr (HalfV) {
                *reinterpret_cast<uint4*>(&sv[st * S + sr]) = __builtin_bit_cast(uint4, cur.vhalf);
            } else {
                *reinterpret_cast<gw_f4*>(&sv[st * S + sr]) = cur.v0;
                *reinterpret_cast<gw_f4*>(&sv[st * S + sr + 4]) = cur.v1;
            }
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < GW_CK) {
                // In paired mode the gate operand is the prep-produced
                // factor table. No original gate/β or prefix scan here.
                if constexpr (Factors) {
                    sg[l] = cur.g;
                    sg[GW_CK + l] = cur.suffix;
                    sb[l] = cur.b;
                } else {
                    const bool ok = t0 + l < T;
                    float g = ok ? cur.g : 0.0f;
                    g = gw_incl_scan16(g);
                    if constexpr (DecayOnce) {
                        // Exactly the first 16 lanes are active. Lane 15 has the
                        // padded DPP prefix, not necessarily the last live one.
                        const float last = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(g), GW_CK - 1));
                        gdn_scan_decay(sg[l], sg[GW_CK + l], g, last, [](float x) { return gw_safe_exp(x); });
                    } else {
                        sg[l] = g;
                    }
                    sb[l] = ok ? cur.b : 0.0f;
                }
            }
        }
        if (t0 + GW_CK < T) gw_load<H16, HalfV, CausalP, Factors>(cur, h, h16, gate, beta, tp, t0 + GW_CK, T, vh, qh);
        const unsigned touch_now = H16 ? 0u : gw_touch(h, z, t0 + GW_AHEAD * GW_CK, T, vh, qh);
        gw_lds_barrier();
        if constexpr (!DirectOut) { if (t0 > 0) store_rows(t0 - GW_CK); }
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        if constexpr (!DirectOut) {
            const int64_t tz = std::min<int64_t>(t0 + st, T - 1);
            const float* z_row = z + tz * (int64_t) rs + vh_sr;
            z0 = *reinterpret_cast<const gw_f4*>(z_row);
            z1 = *reinterpret_cast<const gw_f4*>(z_row + 4);
        }
        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const Vec16 b = gw_acc_to_b<BF16>(s[j], ps);
            x = Traits::mma(gw_ld<BF16>(sk + c * GW_KP + 16 * j), b, x);
            qs = Traits::mma(gw_ld<BF16>(sq + c * GW_KP + 16 * j), b, qs);
        }
        float esg[8];
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            esg[v] = DecayOnce ? sg[t] : gw_safe_exp(sg[t]);
            if constexpr (HalfV) {
                // Keep the same explicit half->float conversion as the
                // reference, including half subnormals. Do not form a
                // mixed half/float fused instruction here.
                float vv = float(sv[t * S + col]);
                __asm__ volatile("" : "+v"(vv));
                y[v] = sb[t] * (vv - esg[v] * x[v]);
            } else {
                y[v] = sb[t] * (sv[t * S + col] - esg[v] * x[v]);
            }
        }
        const gw_f8 d = Traits::mma(gw_ld<BF16>(st_ + c * GW_CK), gw_acc_to_b<BF16>(y, ps), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = esg[v] * qs[v];
        o = Traits::mma(gw_ld<BF16>(sp_ + c * GW_CK), gw_acc_to_b<BF16>(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
            p = warp_sum16(p);
            if (c == 0) {
                const int t = 2 * v + hi;
#if defined(__gfx1101__)
                sn[ShareRms ? gdn_rms_offset(w, t) : t * GW_NW + w] = p;
#else
                sn[t * GW_NW + w] = p;
#endif
            }
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            dd[v] = (DecayOnce ? sg[GW_CK + t] : gw_safe_exp(gl - sg[t])) * d[v];
        }
        const Vec16 db = gw_acc_to_b<BF16>(dd, ps);
        const float eg = DecayOnce ? gl : gw_safe_exp(gl);
#pragma unroll
        for (int j = 0; j < S / 16; ++j) s[j] = Traits::mma(gw_ld<BF16>(skt + (16 * j + c) * GW_SKT_LD), db, s[j] * eg);
        gw_lds_barrier();
#if defined(__gfx1101__)
        if constexpr (ShareRms) {
            // Compute all eight row scales in parallel. DPP8 only fans out
            // the final rounded scale, never reorders partial sums.
            const int t = gdn_rms_owner(l);
            float ss = sn[t];
#pragma unroll
            for (int j = 1; j < GW_NW; ++j) ss += sn[gdn_rms_offset(j, t)];
            const float denom = ss * (1.0f / S) + eps;
            const float inv = (isfinite(denom) && denom > 0.0f) ? rsqrtf(denom) : 0.0f;
            const gw_f8 norm = {gw_rms_share<0>(inv), gw_rms_share<1>(inv), gw_rms_share<2>(inv), gw_rms_share<3>(inv),
                                gw_rms_share<4>(inv), gw_rms_share<5>(inv), gw_rms_share<6>(inv), gw_rms_share<7>(inv)};
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float value = o[v] * norm[v] * g_col;
                if constexpr (DirectOut) {
                    // Exactly the WMMA cell owner. Tail rows need no z
                    // load and no output; every lane still participates
                    // in all chunk barriers and state updates.
                    const int64_t row = t0 + gdn_out_row(threadIdx.x, v);
                    if (row < T)
                        y16[row * ld16 + vh_out_col] =
                            __builtin_bit_cast(uint16_t, (_Float16)(value * sigm(z[row * (int64_t) rs + vh_out_col])));
                } else {
                    so[(2 * v + hi) * S + col] = value;
                }
            }
        } else
#endif
        {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + hi;
                const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW]), n1 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW + 4]);
                const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
                if constexpr (DirectOut) {
                    const int64_t row = t0 + gdn_out_row(threadIdx.x, v);
                    if (row < T) {
                        const float denom = ss * (1.0f / S) + eps;
                        const float value = o[v] * ((isfinite(denom) && denom > 0.0f) ? rsqrtf(denom) : 0.0f) * g_col;
                        y16[row * ld16 + vh_out_col] =
                            __builtin_bit_cast(uint16_t, (_Float16)(value * sigm(z[row * (int64_t) rs + vh_out_col])));
                    }
                } else {
                    const float denom = ss * (1.0f / S) + eps;
                    so[t * S + col] = o[v] * ((isfinite(denom) && denom > 0.0f) ? rsqrtf(denom) : 0.0f) * g_col;
                }
            }
        }
    }
    __asm__ volatile("" ::"v"(touched));
    if constexpr (!DirectOut) {
        gw_lds_barrier();
        store_rows((T - 1) / GW_CK * GW_CK);
    }
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh * S + col] = s[j][v];
}

// W2-1 Step 1 (STRATA_GDN_CHUNKED_SPLIT=1): 96-block (grid=(HV, 2), 128 threads = 4 waves) split across value columns.
template<bool H16 = false, bool BF16 = false, bool Swizzle = false>
__global__ void __launch_bounds__(128, 2) gdn_wmma_scan_split_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                  const _Float16* __restrict__ h16,
                                                                  const float* __restrict__ gate, const float* __restrict__ beta,
                                                                  const unsigned* __restrict__ tp, float* __restrict__ y_out,
                                                                  int64_t T) {
    using Traits = GwTraits<BF16>;
    using ElemT = typename Traits::elem_t;
    using Vec16 = typename Traits::vec16_t;
    using Vec8 = typename Traits::vec8_t;
    __shared__ __attribute__((aligned(16))) ElemT sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * GW_SKT_LD],
        stp[2 * GW_CK * GW_CK];
    constexpr int GW_SV_SPLIT_LD = 80;
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * GW_SV_SPLIT_LD];
    __shared__ __align__(16) float sg[GW_CK], sb[GW_CK];
    static_assert(2 * (sizeof(sk) + sizeof(sq) + sizeof(skt) + sizeof(stp) + sizeof(sv) + sizeof(sg) + sizeof(sb)) <= 65536u,
                  "gdn_wmma_scan_split_kernel must fit 2 WG/CU in gfx1101 64 KiB LDS");
    const ElemT *st_ = stp, *sp_ = stp + GW_CK * GW_CK;
    const int vh = blockIdx.x, half_id = blockIdx.y, qh = vh % HK;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col_local = 16 * w + c;
    const int col = 64 * half_id + col_local;
    const size_t rs = (size_t) HV * S;
    const GwSel ps = gw_sel(hi);
    gw_f8 s[S / 16];
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh * S + col];
    const float out_scale = rsqrtf((float) S);
    const int vt = threadIdx.x >> 3, vr = (threadIdx.x & 7) * 8;
    const int64_t v_col_off = (int64_t) (2 * HK * S) + (int64_t) vh * S + 64 * half_id + vr;
    const size_t vh_col = (size_t) vh * S + (size_t) col;
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tid = threadIdx.x + pass * 128;
            const int st = tid >> 4, sr = (tid & 15) * 8;
            const int64_t tr = std::min<int64_t>(t0 + st, T - 1);
            Vec8 kh, qq;
            if constexpr (H16) {
                const _Float16* ht = h16 + tr * C;
                if constexpr (BF16) {
                    const gw_h8 kh16 = *reinterpret_cast<const gw_h8*>(ht + HK * S + qh * S + sr);
                    const gw_h8 qq16 = *reinterpret_cast<const gw_h8*>(ht + qh * S + sr);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kh[i] = Traits::from_f32((float) kh16[i]);
                        qq[i] = Traits::from_f32((float) qq16[i]);
                    }
                } else {
                    kh = *reinterpret_cast<const gw_h8*>(ht + HK * S + qh * S + sr);
                    qq = *reinterpret_cast<const gw_h8*>(ht + qh * S + sr);
                }
            } else {
                const float* ht = h + tr * C;
                const gw_f4 k0 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + sr);
                const gw_f4 k1 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + sr + 4);
                const gw_f4 q0 = *reinterpret_cast<const gw_f4*>(ht + qh * S + sr);
                const gw_f4 q1 = *reinterpret_cast<const gw_f4*>(ht + qh * S + sr + 4);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kh[i] = Traits::from_f32(k0[i]); kh[i + 4] = Traits::from_f32(k1[i]);
                    qq[i] = Traits::from_f32(q0[i]); qq[i + 4] = Traits::from_f32(q1[i]);
                }
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
#pragma unroll
            for (int i = 0; i < 8; ++i) skt[(sr + i) * GW_SKT_LD + st] = kh[i];
        }
        reinterpret_cast<uint2*>(stp)[threadIdx.x] =
            reinterpret_cast<const uint2*>(tp + ((t0 / GW_CK) * HV + vh) * (GW_CK * GW_CK))[threadIdx.x];
        {
            const int64_t tr = std::min<int64_t>(t0 + vt, T - 1);
            if constexpr (H16) {
                const _Float16* ht = h16 + tr * C + v_col_off;
                const gw_h8 vh8 = *reinterpret_cast<const gw_h8*>(ht);
                gw_f4 v0, v1;
#pragma unroll
                for (int i = 0; i < 4; ++i) { v0[i] = (float) vh8[i]; v1[i] = (float) vh8[i + 4]; }
                *reinterpret_cast<gw_f4*>(&sv[vt * GW_SV_SPLIT_LD + vr]) = v0;
                *reinterpret_cast<gw_f4*>(&sv[vt * GW_SV_SPLIT_LD + vr + 4]) = v1;
            } else {
                const float* ht = h + tr * C + v_col_off;
                *reinterpret_cast<gw_f4*>(&sv[vt * GW_SV_SPLIT_LD + vr]) = *reinterpret_cast<const gw_f4*>(ht);
                *reinterpret_cast<gw_f4*>(&sv[vt * GW_SV_SPLIT_LD + vr + 4]) = *reinterpret_cast<const gw_f4*>(ht + 4);
            }
        }
        if (threadIdx.x < GW_CK) {
            const bool ok = t0 + l < T;
            float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
            g = gw_incl_scan16(g);
            sg[l] = g;
            sb[l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
        }
        gw_lds_barrier();
        gw_f8 x = {}, qs = {};
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const Vec16 b = gw_acc_to_b<BF16>(s[j], ps);
            x = Traits::mma(gw_ld<BF16>(sk + c * GW_KP + 16 * j), b, x);
            qs = Traits::mma(gw_ld<BF16>(sq + c * GW_KP + 16 * j), b, qs);
        }
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        float esg[8];
        gw_f8 yv;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            esg[v] = gw_safe_exp(sg[t]);
            yv[v] = sb[t] * (sv[t * GW_SV_SPLIT_LD + col_local] - esg[v] * x[v]);
        }
        const gw_f8 d = Traits::mma(gw_ld<BF16>(st_ + c * GW_CK), gw_acc_to_b<BF16>(yv, ps), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = esg[v] * qs[v];
        o = Traits::mma(gw_ld<BF16>(sp_ + c * GW_CK), gw_acc_to_b<BF16>(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            if (t0 + t < T) y_out[(size_t) (t0 + t) * rs + vh_col] = o[v] * out_scale;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = gw_safe_exp(gl - sg[2 * v + hi]) * d[v];
        const Vec16 db = gw_acc_to_b<BF16>(dd, ps);
        const float eg = gw_safe_exp(gl);
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int j = 0; j < S / 16; ++j) s[j] = Traits::mma(gw_ld<BF16>(skt + (16 * j + c) * GW_SKT_LD), db, s[j] * eg);
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (t0 + GW_CK < T) gw_lds_barrier();
    }
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh * S + col] = s[j][v];
}

constexpr int64_t kGdnSplitTileT = 2048;
static_assert(kGdnSplitTileT % GW_CK == 0, "kGdnSplitTileT must be a multiple of GW_CK");
void* gdn_split_tp_buf(size_t bytes, hipStream_t s) {
    if (bytes == 0) return nullptr;
    int cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess) { (void) hipGetLastError(); return nullptr; }
    static thread_local void* ptr = nullptr;
    static thread_local size_t cap = 0;
    static thread_local int dev = -1;
    static thread_local hipStream_t last_stream = nullptr;
    if (ptr && cur_dev == dev && last_stream != nullptr && last_stream != s) {
        if (hipStreamSynchronize(last_stream) != hipSuccess) (void) hipGetLastError();
    }
    if (bytes > cap || cur_dev != dev) {
        if (ptr) {
            if (dev >= 0 && dev != cur_dev) {
                if (hipSetDevice(dev) == hipSuccess) {
                    (void) hipDeviceSynchronize();
                    (void) hipFree(ptr);
                    (void) hipSetDevice(cur_dev);
                } else {
                    (void) hipGetLastError();
                }
            } else {
                if (hipStreamQuery(s) != hipSuccess) {
                    (void) hipGetLastError();
                    (void) hipStreamSynchronize(s);
                }
                (void) hipFree(ptr);
            }
        }
        ptr = nullptr; cap = 0; dev = -1; last_stream = nullptr;
        if (hipMalloc(&ptr, bytes) != hipSuccess) { (void) hipGetLastError(); return nullptr; }
        cap = bytes;
        dev = cur_dev;
    }
    last_stream = s;
    return ptr;
}
bool gdn_chunked_split_on() {
    static const bool cached = [] {
        const char* v = std::getenv("STRATA_GDN_CHUNKED_SPLIT");
        return v != nullptr && v[0] == '1';
    }();
    return cached;
}
#if defined(__HIP_PLATFORM_AMD__)
// Opt-in zero-hipMalloc D_v=128 -> 2x64 split (64 blocks across 60 CUs on RX 7800 XT gfx1101).
// Default OFF (0) for safe A/B comparison; ΔKLD=0.0 when unset.
inline bool gdn_wmma_dv_split_on() {
    static const bool cached = [] {
        const char* v = std::getenv("STRATA_PF_GDN_WMMA_DV_SPLIT");
        return v != nullptr && v[0] != '\0' && gdn_parse_env_int(v, 0) > 0;
    }();
    return cached;
}
inline int64_t gdn_wmma_dv_split_tile_t(int64_t T, int dv = S) {
    if (dv != 128 || T < GW_CK) return 0;
    // tp occupies (1/8) of a tile's y buffer (2*16*16*2 B / 16 = 64 B vs 128*4 B = 512 B per token/head).
    // Reserve tp at y[0..tp_floats) and unnormalized o at y[tp_floats..): (9/8)*tile_T <= T.
    const int64_t max_tile = ((T * 8) / 9 / GW_CK) * GW_CK;
    return max_tile >= GW_CK ? max_tile : 0;
}
inline bool gdn_wmma_dv_split_eligible(int dv, int hv, int64_t T) {
    return dv == 128 && hv > 0 && gdn_wmma_dv_split_tile_t(T, dv) > 0;
}
#endif
__global__ void __launch_bounds__(S, 8) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                         int64_t ld16);
struct GdnFactorModes {
    GdnGramRoute gram = GdnGramRoute::other;
    GdnOnceRoute decay = GdnOnceRoute::other, factors = GdnOnceRoute::other;
};
[[maybe_unused]] GdnFactorModes gdn_factor_modes(bool gfx1101, bool swizzle, bool split, int64_t t) {
    static const char* const env_gram = std::getenv("STRATA_PF_GDN_GRAM_ONCE");
    static const char* const env_decay = std::getenv("STRATA_PF_GDN_DECAY_ONCE");
    static const char* const env_factors = std::getenv("STRATA_PF_GDN_FACTORS_ONCE");
    GdnFactorModes out;
    out.gram = gdn_gram_route(env_gram, gfx1101, swizzle, split, t, HK, HV);
    out.decay = gdn_once_route(env_decay, gfx1101, swizzle, split, t, HK, HV);
    if (out.gram == GdnGramRoute::once && out.decay == GdnOnceRoute::once)
        out.factors = gdn_once_route(env_factors, gfx1101, swizzle, split, t, HK, HV);
    return out;
}

template <bool H16, bool BF16>
void gdn_launch_gfx11_wmma(float* state, const float* h, const _Float16* h16, const float* gate, const float* beta,
                           const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                           hipStream_t s, int64_t ld16, bool gfx1101_wave32 = false, GdnGramRoute* gram = nullptr,
                           GdnOnceRoute* decay = nullptr, GdnOnceRoute* rms = nullptr, GdnOnceRoute* v_half = nullptr,
                           GdnScanRoute* evidence = nullptr, const GdnFactorModes* planned = nullptr,
                           const GdnGateWork* gram_job = nullptr, int pre_swizzle = -1, int pre_split = -1) {
    if (T <= 0 || !state || !gate || !beta || !z || !gamma || !y || !y16 || (H16 ? !h16 : !h)) return;
    using ElemT = typename GwTraits<BF16>::elem_t;
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    if (nch <= 0 || nch > 65535) return;
    const bool swizzle = pre_swizzle >= 0 ? (pre_swizzle != 0) : rdna3_wmma_swizzle_enabled();
    const bool split = pre_split >= 0 ? (pre_split != 0) : gdn_chunked_split_on();
    if (split) {
        const int64_t max_tile_ch = (std::min<int64_t>(T, kGdnSplitTileT) + GW_CK - 1) / GW_CK;
        const size_t tp_bytes = (size_t) max_tile_ch * (size_t) HV * 2u * GW_CK * GW_CK * sizeof(ElemT);
        if (ElemT* tp_sp = reinterpret_cast<ElemT*>(gdn_split_tp_buf(tp_bytes, s))) {
            for (int64_t t_base = 0; t_base < T; t_base += kGdnSplitTileT) {
                const int64_t t_tile = std::min<int64_t>(kGdnSplitTileT, T - t_base);
                const int64_t nch_tile = (t_tile + GW_CK - 1) / GW_CK;
                const float* h_tile = h ? h + t_base * C : nullptr;
                const _Float16* h16_tile = h16 ? h16 + t_base * C : nullptr;
                const float* gate_tile = gate + t_base * HV;
                const float* beta_tile = beta + t_base * HV;
                float* y_tile = y + (size_t) t_base * HV * S;
                if (swizzle) {
                    gdn_wmma_prep_kernel<H16, BF16, true><<<dim3(HK, (unsigned) nch_tile), 32 * GW_VPK, 0, s>>>(
                        h_tile, h16_tile, gate_tile, beta_tile, tp_sp, t_tile);
                    gdn_wmma_scan_split_kernel<H16, BF16, true><<<dim3(HV, 2), 128, 0, s>>>(
                        state, h_tile, h16_tile, gate_tile, beta_tile, reinterpret_cast<const unsigned*>(tp_sp), y_tile,
                        t_tile);
                } else {
                    gdn_wmma_prep_kernel<H16, BF16, false><<<dim3(HK, (unsigned) nch_tile), 32 * GW_VPK, 0, s>>>(
                        h_tile, h16_tile, gate_tile, beta_tile, tp_sp, t_tile);
                    gdn_wmma_scan_split_kernel<H16, BF16, false><<<dim3(HV, 2), 128, 0, s>>>(
                        state, h_tile, h16_tile, gate_tile, beta_tile, reinterpret_cast<const unsigned*>(tp_sp), y_tile,
                        t_tile);
                }
            }
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, s>>>(z, gamma, eps, y, y16, ld16);
            return;
        }
    }
#if defined(__HIP_PLATFORM_AMD__)
    // Zero-hipMalloc D_v=128 -> 2x64 split (64 blocks on 60 CUs, 21.1 KiB LDS/block, 2 WG/CU).
    // Safe during HIP-Graph capture: aliases tp at y[0..tp_floats) and unnormalized o at y[tp_floats..).
    if (gdn_wmma_dv_split_on() && gdn_wmma_dv_split_eligible(S, HV, T)) {
        const int64_t tile_cap = gdn_wmma_dv_split_tile_t(T, S);
        const int64_t max_tile_ch = (tile_cap + GW_CK - 1) / GW_CK;
        const size_t tp_floats = (size_t) max_tile_ch * (size_t) HV *
                                 ((2u * GW_CK * GW_CK * sizeof(ElemT) + sizeof(float) - 1u) / sizeof(float));
        if (tp_floats + (size_t) tile_cap * (size_t) HV * (size_t) S <= (size_t) T * (size_t) HV * (size_t) S) {
            ElemT* tp_in = reinterpret_cast<ElemT*>(y);
            float* y_tile_buf = y + tp_floats;
            for (int64_t t_base = 0; t_base < T; t_base += tile_cap) {
                const int64_t t_tile = std::min<int64_t>(tile_cap, T - t_base);
                const int64_t nch_tile = (t_tile + GW_CK - 1) / GW_CK;
                const float* h_tile = h ? h + t_base * C : nullptr;
                const _Float16* h16_tile = h16 ? h16 + t_base * C : nullptr;
                const float* gate_tile = gate + t_base * HV;
                const float* beta_tile = beta + t_base * HV;
                const float* z_tile = z + (size_t) t_base * HV * S;
                uint16_t* y16_tile = y16 + (size_t) t_base * ld16;
                if (swizzle) {
                    gdn_wmma_prep_kernel<H16, BF16, true><<<dim3(HK, (unsigned) nch_tile), 32 * GW_VPK, 0, s>>>(
                        h_tile, h16_tile, gate_tile, beta_tile, tp_in, t_tile);
                    gdn_wmma_scan_split_kernel<H16, BF16, true><<<dim3(HV, 2), 128, 0, s>>>(
                        state, h_tile, h16_tile, gate_tile, beta_tile, reinterpret_cast<const unsigned*>(tp_in),
                        y_tile_buf, t_tile);
                } else {
                    gdn_wmma_prep_kernel<H16, BF16, false><<<dim3(HK, (unsigned) nch_tile), 32 * GW_VPK, 0, s>>>(
                        h_tile, h16_tile, gate_tile, beta_tile, tp_in, t_tile);
                    gdn_wmma_scan_split_kernel<H16, BF16, false><<<dim3(HV, 2), 128, 0, s>>>(
                        state, h_tile, h16_tile, gate_tile, beta_tile, reinterpret_cast<const unsigned*>(tp_in),
                        y_tile_buf, t_tile);
                }
                gdn_out_norm_kernel<<<dim3((unsigned) t_tile, HV), S, 0, s>>>(
                    z_tile, gamma, eps, y_tile_buf, y16_tile, ld16);
            }
            return;
        }
    }
#endif
    ElemT* tp = reinterpret_cast<ElemT*>(y);
    GdnGramRoute route = GdnGramRoute::other;
    GdnOnceRoute scan = GdnOnceRoute::other;
    GdnOnceRoute half = GdnOnceRoute::other, direct = GdnOnceRoute::other, causal = GdnOnceRoute::other;
    GdnOnceRoute factor_route = GdnOnceRoute::other;
#if defined(__linux__)
    if constexpr (H16 && !BF16 && HK == 16 && HV == 32 && S == 128) {
        const auto fm = planned ? *planned : gdn_factor_modes(gfx1101_wave32, swizzle, split, T);
        route = fm.gram;
        scan = fm.decay;
        factor_route = fm.factors;
        if (scan != GdnOnceRoute::once) {
            static const char* const env_v_half = std::getenv("STRATA_PF_GDN_V_HALF");
            static const char* const env_direct = std::getenv("STRATA_PF_GDN_DIRECT_OUT");
            static const char* const env_causal = std::getenv("STRATA_PF_GDN_CAUSAL_P");
            half = gdn_once_route(env_v_half, gfx1101_wave32, swizzle, split, T, HK, HV);
            if (half != GdnOnceRoute::once) {
                direct = gdn_once_route(env_direct, gfx1101_wave32, swizzle, split, T, HK, HV);
                if (route == GdnGramRoute::once && direct != GdnOnceRoute::once)
                    causal = gdn_once_route(env_causal, gfx1101_wave32, swizzle, split, T, HK, HV);
            }
        }
        if (route == GdnGramRoute::once) {
            // Factors ride in dead P cells. Pair the producer and
            // consumer: neither can be selected on its own.
            static_assert(GW_CK == 16);
            if (factor_route == GdnOnceRoute::once) {
                if (gram_job)
                    gdn_gram_once_kernel<false, true, true><<<dim3(HK / 2, (unsigned) nch), 64, 0, s>>>(
                        h16, nullptr, nullptr, tp, T, *gram_job);
                else
                    gdn_gram_once_kernel<false, true><<<dim3(HK / 2, (unsigned) nch), 64, 0, s>>>(
                        h16, gate, beta, tp, T);
            }
            else if (causal == GdnOnceRoute::once)
                gdn_gram_once_kernel<true><<<dim3(HK / 2, (unsigned) nch), 64, 0, s>>>(h16, gate, beta, tp, T);
            else
                gdn_gram_once_kernel<><<<dim3(HK / 2, (unsigned) nch), 64, 0, s>>>(h16, gate, beta, tp, T);
        }
    }
#else
    (void) gfx1101_wave32; (void) planned; (void) gram_job;
#endif
    if (route != GdnGramRoute::once) {
        if (swizzle)
            gdn_wmma_prep_kernel<H16, BF16, true><<<dim3(HK, (unsigned) nch), 32 * GW_VPK, 0, s>>>(h, h16, gate, beta, tp, T);
        else
            gdn_wmma_prep_kernel<H16, BF16, false><<<dim3(HK, (unsigned) nch), 32 * GW_VPK, 0, s>>>(h, h16, gate, beta, tp, T);
    }
    if (gram) *gram = route;
    if (decay) *decay = scan;
    (void) rms;
    if (v_half) *v_half = half;
    if (evidence) { evidence->direct_out = direct; evidence->causal_p = causal; evidence->factors = factor_route; }
#if defined(__linux__)
    if constexpr (H16 && !BF16 && HK == 16 && HV == 32 && S == 128) {
        if (scan == GdnOnceRoute::once) {
            // Separate opt-in over the exact decay scan. Never substitute
            // this variant when comparing the unmodified Gram or scan.
            const auto share = gdn_once_route(std::getenv("STRATA_PF_GDN_RMS_SHARE"), gfx1101_wave32, swizzle, split, T, HK, HV);
            if (rms) *rms = share;
            const auto* tiles = reinterpret_cast<const unsigned*>(tp);
            if (factor_route == GdnOnceRoute::once) {
                const auto compact = gdn_compact_scan_route(std::getenv("STRATA_PF_GDN_COMPACT_SCAN"),
                    gfx1101_wave32, swizzle, split, T, HK, HV, route, scan, factor_route, share);
                if (evidence) evidence->compact = compact;
                if (compact == GdnOnceRoute::once)
                    gdn_wmma_scan_kernel<true, false, true, true, true, true, false, true><<<HV, GW_NW * 32, 0, s>>>(
                        state, h, h16, nullptr, nullptr, z, gamma, tiles, eps, y16, T, ld16);
                else if (share == GdnOnceRoute::once)
                    gdn_wmma_scan_kernel<true, false, true, true, false, false, false, true><<<HV, GW_NW * 32, 0, s>>>(
                        state, h, h16, nullptr, nullptr, z, gamma, tiles, eps, y16, T, ld16);
                else
                    gdn_wmma_scan_kernel<true, false, true, false, false, false, false, true><<<HV, GW_NW * 32, 0, s>>>(
                        state, h, h16, nullptr, nullptr, z, gamma, tiles, eps, y16, T, ld16);
            } else if (share == GdnOnceRoute::once)
                gdn_wmma_scan_kernel<true, false, true, true><<<HV, GW_NW * 32, 0, s>>>(
                    state, h, h16, gate, beta, z, gamma, tiles, eps, y16, T, ld16);
            else
                gdn_wmma_scan_kernel<true, false, true><<<HV, GW_NW * 32, 0, s>>>(
                    state, h, h16, gate, beta, z, gamma, tiles, eps, y16, T, ld16);
            return;
        }
        if (half == GdnOnceRoute::once) {
            gdn_wmma_scan_kernel<true, false, false, false, true><<<HV, GW_NW * 32, 0, s>>>(
                state, h, h16, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
            return;
        }
        if (direct == GdnOnceRoute::once) {
            gdn_wmma_scan_kernel<true, false, false, false, false, true><<<HV, GW_NW * 32, 0, s>>>(
                state, h, h16, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
            return;
        }
        if (causal == GdnOnceRoute::once) {
            gdn_wmma_scan_kernel<true, false, false, false, false, false, true><<<HV, GW_NW * 32, 0, s>>>(
                state, h, h16, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
            return;
        }
    }
#endif
    gdn_wmma_scan_kernel<H16, BF16><<<HV, GW_NW * 32, 0, s>>>(state, h, h16, gate, beta, z, gamma,
                                                              reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
}
#include "gdn_wmma12.inc"
// Lock-free per-device cache for gfx11/gfx12 WMMA capability.
// Bit 0: initialized, Bit 1: gfx11 WMMA, Bit 2: gfx12 WMMA, Bit 3: gfx1101 Wave32.
inline uint8_t gdn_gfx_wmma_arch_bits(int dev) {
    if (dev < 0 || dev >= 64) return 0;
    static std::atomic<uint8_t> cache[64]{};
    uint8_t bits = cache[dev].load(std::memory_order_acquire);
    if (bits != 0) return bits;
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); return 0; }
    bits = 1u | (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ? 2u : 0u) |
           (strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName) ? 4u : 0u) |
           (p.warpSize == 32 && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101") ? 8u : 0u);
    cache[dev].store(bits, std::memory_order_release);
    return bits;
}
bool gdn_rec_wmma(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma,
                  float eps, float* y, uint16_t* y16, int64_t T, hipStream_t s, int64_t ld16) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || !y16) return false;
    if (T < kGdnWmmaMin || ld16 < (int64_t) HV * S || ld16 % 8 != 0) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const uint8_t arch_bits = gdn_gfx_wmma_arch_bits(dev);
    const bool gfx11 = (arch_bits & 2u) != 0;
    const bool gfx12 = (arch_bits & 4u) != 0;
    if (!gfx11 && !gfx12) return false;
    if (gfx12 && T < kGdnW12MinT) return false;
    const bool use_bf16_mma = gfx11 && gdn_mma_bf16_on();
    const int chunked_env = use_bf16_mma ? 1 : gdn_chunked_env();
    if (!use_bf16_mma && chunked_env <= 0 && !(gfx12 && gdn_chunked_auto_with_env(T, chunked_env))) return false;
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    if (nch <= 0 || nch > 65535) return false;
    if (gfx12) {
        _Float16* tp = reinterpret_cast<_Float16*>(y);
        gdn_w12_prep_kernel<false><<<dim3(HK, (unsigned) nch), 32 * GW_VPK, 0, s>>>(h, nullptr, gate, beta, tp, T);
        const char* lb_v = std::getenv("STRATA_GDN_W12_LB");
        const bool lb = gdn_parse_env_int(lb_v, 1) != 0;
        if (lb)
            gdn_w12_scan_kernel<true, false><<<HV, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma,
                                                                       reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        else
            gdn_w12_scan_kernel<false, false><<<HV, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma,
                                                                        reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        check("gdn_rec_wmma (gfx12)");
        return true;
    }
    if (use_bf16_mma)
        gdn_launch_gfx11_wmma<false, true>(state, h, nullptr, gate, beta, z, gamma, eps, y, y16, T, s, ld16);
    else
        gdn_launch_gfx11_wmma<false, false>(state, h, nullptr, gate, beta, z, gamma, eps, y, y16, T, s, ld16);
    check("gdn_rec_wmma (gfx11)");
    return true;
}
bool gdn_fused_impl(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y, uint16_t* y16,
                    int64_t T, void* stream, int64_t ld16, GdnGramRoute* gram, GdnOnceRoute* decay, GdnOnceRoute* rms, GdnOnceRoute* conv_norm, GdnOnceRoute* v_half, GdnScanRoute* scan, const GdnGateWork* job) {
    if (T < kGdnWmmaMin || !history || !qkv || !conv_w || !hbuf || !state || !gate || !beta || !z || !gamma || !y || !y16) return false;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    if (ld16 < (int64_t) HV * S || ld16 % 8 != 0) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const uint8_t arch_bits = gdn_gfx_wmma_arch_bits(dev);
    const bool gfx11 = (arch_bits & 2u) != 0;
    const bool gfx12 = (arch_bits & 4u) != 0;
    if (!gfx11 && !gfx12) return false;
    static const bool gdn_fuse_disabled = [] {
        const char* f = std::getenv("STRATA_GDN_FUSE");
        return f != nullptr && f[0] != '\0' && gdn_parse_env_int(f, 1) == 0;
    }();
    if (gdn_fuse_disabled) return false;
    const int chunked_env = gdn_chunked_env();
    const bool mma_bf16 = gdn_mma_bf16_on();
    if (chunked_env == 0 && !mma_bf16) return false;
    const bool use_bf16_mma = gfx11 && mma_bf16;
    bool use_gfx11 = false;
    if (gfx11) {
        static const bool fuse_gfx11_on = [] {
            const char* gf_v = std::getenv("STRATA_GDN_FUSE_GFX11");
            return gf_v != nullptr && gf_v[0] == '1';
        }();
        static const int64_t gfx11_min_t = gdn_parse_env_i64(std::getenv("STRATA_GDN_CHUNKED_MIN"), (int64_t) 2048);
        if (fuse_gfx11_on) {
            use_gfx11 = T >= gfx11_min_t;
        }
    }
    const bool use_gfx12 = gfx12 && T >= kGdnW12MinT && (chunked_env > 0 || gdn_chunked_auto_with_env(T, chunked_env));
    if (!use_gfx11 && !use_gfx12) return false;
    hipStream_t s = (hipStream_t) stream;
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    const int64_t conv_y = (T + CONV_TILE - 1) / CONV_TILE;
    if (nch <= 0 || nch > 65535 || conv_y <= 0 || conv_y > 65535) return false;
    _Float16* tp = reinterpret_cast<_Float16*>(y);
    _Float16* h16 = reinterpret_cast<_Float16*>(hbuf);
    const dim3 conv_grid(C / 128, (unsigned) conv_y);
    const bool gfx1101_wave32 = (arch_bits & 8u) != 0;
    const bool swizzle = use_gfx11 ? rdna3_wmma_swizzle_enabled() : false;
    const bool split = use_gfx11 ? gdn_chunked_split_on() : false;
    GdnOnceRoute norm = GdnOnceRoute::other;
#if defined(__linux__)
    if (use_gfx11 && !use_bf16_mma && S == 128 && HK == 16 && HV == 32) {
        static const char* const env_conv_norm = std::getenv("STRATA_PF_GDN_CONV_NORM_ONCE");
        norm = gdn_once_route(env_conv_norm, gfx1101_wave32, swizzle, split, T, HK, HV);
    }
#endif
    GdnOnceRoute bundle = GdnOnceRoute::other, gram_gate = GdnOnceRoute::other;
    GdnFactorModes planned;
    const GdnFactorModes* preplanned = nullptr;
#if defined(__linux__)
    if (job && use_gfx11 && !use_bf16_mma && C == 8192)
        bundle = gdn_bundle_route(std::getenv("STRATA_PF_GDN_CONV_BUNDLE"), gfx1101_wave32,
                                  swizzle, split, T, HK, HV);
    const char* inline_opt = job ? std::getenv("STRATA_PF_GDN_GRAM_GATE") : nullptr;
    if (inline_opt && use_gfx11 && !use_bf16_mma && S == 128 && HK == 16 && HV == 32) {
        planned = gdn_factor_modes(gfx1101_wave32, swizzle, split, T);
        preplanned = &planned;
        gram_gate = gdn_gram_gate_route(inline_opt, gfx1101_wave32, swizzle, split, T, HK, HV,
                                        planned.gram, planned.decay, planned.factors);
    }
    if (bundle == GdnOnceRoute::once) {
        const bool tail = T % CONV_TILE != 0;
        // Gram owns gate+beta only when the actual factor-producing path
        // was admitted. The convolution still owns history exactly once.
        const auto conv = [&](auto writes_gates) {
            constexpr bool WriteGates = decltype(writes_gates)::value;
            if (norm == GdnOnceRoute::once) {
                if (tail)
                    gdn_conv_bundle_kernel<true, true, WriteGates><<<conv_grid, 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps, *job);
                else
                    gdn_conv_bundle_kernel<false, true, WriteGates><<<conv_grid, 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps, *job);
            } else if (tail) {
                gdn_conv_bundle_kernel<true, false, WriteGates><<<conv_grid, 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps, *job);
            } else {
                gdn_conv_bundle_kernel<false, false, WriteGates><<<conv_grid, 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps, *job);
            }
        };
        if (gram_gate == GdnOnceRoute::once) conv(std::false_type{});
        else conv(std::true_type{});
    } else
#endif
    {
        if (job && gram_gate != GdnOnceRoute::once)
            gdn_gates(job->ab, job->dt, job->ssm_a, job->gate, job->beta, T, stream);
#if defined(__HIPCC__) && defined(__linux__)
        const int64_t conv_tiles = (T + strata::prefill::tail_vec4::kConvTile - 1) / strata::prefill::tail_vec4::kConvTile;
        if (strata::prefill::tail_vec4::pf_tail_vec4_enabled() &&
            C > 0 && (C % 128) == 0 && conv_tiles > 0 && conv_tiles <= 65535) {
            const dim3 vec4_grid((unsigned) (C / 128), (unsigned) conv_tiles);
            strata::prefill::tail_vec4::gdn_conv_l2_h16_vec4_kernel<<<vec4_grid, 32, 0, s>>>(
                history, qkv, conv_w, reinterpret_cast<_Float16*>(h16), T, C, HK, l2eps);
        } else
#endif
        if (norm == GdnOnceRoute::once)
            gdn_conv_l2_h16_kernel<true><<<conv_grid, 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps);
        else
            gdn_conv_l2_h16_kernel<><<<conv_grid, 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, s>>>(history, qkv, T);
    }
    if (scan) { scan->bundle = bundle; scan->gram_gate = gram_gate; }
    if (conv_norm) *conv_norm = norm;
    if (use_gfx11) {
        if (use_bf16_mma)
            gdn_launch_gfx11_wmma<true, true>(state, nullptr, h16, gate, beta, z, gamma, eps, y, y16, T, s, ld16,
                                              gfx1101_wave32, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                              nullptr, swizzle ? 1 : 0, split ? 1 : 0);
        else
            gdn_launch_gfx11_wmma<true, false>(state, nullptr, h16, gate, beta, z, gamma, eps, y, y16, T, s, ld16,
                                                gfx1101_wave32, gram, decay, rms, v_half, scan,
                                                preplanned, gram_gate == GdnOnceRoute::once ? job : nullptr,
                                                swizzle ? 1 : 0, split ? 1 : 0);
        check("gdn_conv_recurrence_fused");
        return true;
    }
    gdn_w12_prep_kernel<true><<<dim3(HK, (unsigned) nch), 32 * GW_VPK, 0, s>>>(nullptr, h16, gate, beta, tp, T);
    const char* lb_v = std::getenv("STRATA_GDN_W12_LB");
    const bool lb = gdn_parse_env_int(lb_v, 1) != 0;
    if (lb)
        gdn_w12_scan_kernel<true, true><<<HV, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma,
                                                                  reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    else
        gdn_w12_scan_kernel<false, true><<<HV, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma,
                                                                   reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    check("gdn_conv_recurrence_fused");
    return true;
}
#endif   // __HIPCC__
#if defined(__HIPCC__)
__global__ void __launch_bounds__(S, 8) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
#else
__global__ void __launch_bounds__(S, 4) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
#endif
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                         int64_t ld16) {
    static_assert(S == 128, "gdn_out_norm_kernel assumes S == 128 (4 warps/waves of 32)");
#if defined(__HIPCC__)
    static_assert(S / kGfx1101WaveSize == 4, "gdn_out_norm_kernel wsum[4] assumes gfx1101 Wave32");
#endif
    __shared__ __align__(16) float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    const float g_col = gamma[col];
    const float z_at = z[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    STRATA_HIP_LDS_BARRIER();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * (isfinite(ss) ? rsqrtf(fmaxf(ss * (1.0f / (float) S), 0.0f) + eps) : 0.0f) * g_col * sigm(z_at);
    y16[(size_t) t * ld16 + (size_t) head * S + col] = hf(v);
}
