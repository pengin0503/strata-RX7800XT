// Split from engine/src/kernels/cuda/fused_gr.cu (Wave 17 modular split: base/multi/v3 kernels).
// Dynamic env parsers (never static-const cached; "0"/"false"/"off"/"no" always disable).
inline int fgr_env_bool_tri(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return -1;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            char cb = *b++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) return 0;
    if (eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes")) return 1;
    return std::strtol(v, nullptr, 10) != 0 ? 1 : 0;
}

inline int fgr_env_int(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    return static_cast<int>(std::strtol(v, nullptr, 10));
}

// Dynamic env toggle (never static-const cached): default ON on RDNA3 Wave32 (gfx1101),
// opt-out via STRATA_SHELF_PLE_HC=0 (or false/off/no).
inline bool fgr_shelf_ple_hc_on() {
    const int env = fgr_env_bool_tri("STRATA_SHELF_PLE_HC");
    if (env >= 0) return env != 0;
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    return true;
#else
    return false;
#endif
}

namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;         // 2560 in Flash-Next
constexpr int HC = strata::core::kCompiledGeometry.hc;           // streams
constexpr int D = N * HC;       // 10240
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;         // 320
// the latency-hidden norm/up (gr_norm_fast_kernel / gr_up_fast_kernel, STRATA_GR_FAST): gfx906's, built for CUDA too
#if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__)
#define STRATA_GR_FAST_BUILD 1
#else
#define STRATA_GR_FAST_BUILD 0
#endif
static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc && LR == strata::core::kCompiledGeometry.hc_lr, "fused_gr is compiled for core/geometry.hpp");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 80

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "fused_gr RDNA3 path requires Wave32");
#endif

// WGP-safe LDS-only barrier for RDNA3 (gfx1101, ROCm 10.2): waits on lgkmcnt(0) without draining in-flight vmcnt.
__device__ __forceinline__ void gr_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// RDNA3 Wave32 DPP butterfly XOR via canonical hip_wave32_primitives (safe zero-fill DPP for sums).
template <int O>
__device__ __forceinline__ float gr_shfl_xor(float v) {
    static_assert(O == 1 || O == 2 || O == 4 || O == 8 || O == 16, "invalid Wave32 XOR mask");
    return strata::core::wave32_shfl_xor_f32<O>(v);
}

__device__ __forceinline__ float gr_shfl_idx(float v, int src) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffu, v, src);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}
__device__ __forceinline__ float warp_max(float v) {
    return strata::core::wave32_reduce_max_f32(v);
}
template <int O = 16>
__device__ __forceinline__ void warp_sum4(float (&p)[4]) {
    if constexpr (O >= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] += strata::core::wave32_shfl_xor_f32_sum<O>(p[i]);
        warp_sum4<O / 2>(p);
    }
}
// warp_sum of 8 independent values at once; token t's total ends in lanes with ((lane >> 2) & 7) == t (4+2+1+1+1 moves).
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
    const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
    float b[4], c[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) b[j] = (h4 ? a[j + 4] : a[j]) + strata::core::wave32_shfl_xor_f32_sum<16>(h4 ? a[j] : a[j + 4]);
#pragma unroll
    for (int j = 0; j < 2; ++j) c[j] = (h3 ? b[j + 2] : b[j]) + strata::core::wave32_shfl_xor_f32_sum<8>(h3 ? b[j] : b[j + 2]);
    float d = (h2 ? c[1] : c[0]) + strata::core::wave32_shfl_xor_f32_sum<4>(h2 ? c[0] : c[1]);
    d += strata::core::wave32_shfl_xor_f32_sum<2>(d);
    return d + strata::core::wave32_shfl_xor_f32_sum<1>(d);
}
__device__ __forceinline__ float gr_xor8(float v) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    v += strata::core::wave32_shfl_xor_f32_sum<4>(v);
    v += strata::core::wave32_shfl_xor_f32_sum<2>(v);
    return v + strata::core::wave32_shfl_xor_f32_sum<1>(v);
#elif defined(__HIPCC__)
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
#else
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4, unpacked to two float4 once when reused across tokens.
struct Bf16x8 { float4 a, b; };
__device__ __forceinline__ Bf16x8 unpack8(const uint4 w) {
    return {
        make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)),
        make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u),
                    __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u))
    };
}
__device__ __forceinline__ float dot8u(const Bf16x8& w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w.a.x, x0.x, acc);
    acc = fmaf(w.a.y, x0.y, acc);
    acc = fmaf(w.a.z, x0.z, acc);
    acc = fmaf(w.a.w, x0.w, acc);
    acc = fmaf(w.b.x, x1.x, acc);
    acc = fmaf(w.b.y, x1.y, acc);
    acc = fmaf(w.b.z, x1.z, acc);
    acc = fmaf(w.b.w, x1.w, acc);
    return acc;
}
__device__ __forceinline__ float dot8u_ptr(const Bf16x8& w, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    return dot8u(w, x4[0], x4[1]);
}

// 8 bf16 packed in a uint4 against 8 16-byte-aligned floats (same 8-FMA order).
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    return dot8u_ptr(unpack8(w), x);
}

// STRATA_HC_Q8: a weight chunk of 8 values in one uint4 register either way - bf16 (4 words), or Q8 (8 int8 codes in
// .x/.y and the chunk's 32-value block scale in .z), so the kernels keep their register budget.
__device__ __forceinline__ float dot8q(const uint32_t a, const uint32_t b, const float* x) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (a >> (8 * i)), x[i], acc);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (b >> (8 * i)), x[4 + i], acc);
    return acc;
}
/// STRATA_HC_REQ8: the chunk at element `e` (a multiple of 8) of a matrix - bf16 `wb`, or (Q8 and `sq` non-null)
/// int8 codes with scales `sq`, packed into the same uint4 register as 8 int8 codes in .x/.y and the 32-value block's
/// scale in .z.  Q8 is a template parameter: the BF16 instantiations compile exactly as before.
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
using fgr_u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using fgr_u32x2 = unsigned int __attribute__((ext_vector_type(2)));
#endif

// Non-temporal 128-bit/64-bit cold weight loaders on RDNA3/4 (gfx11/gfx12) to keep 64 MiB MALL clean
// for activations, residual streams, and small scale tensors; falls back to __ldg on CUDA/other targets.
__device__ __forceinline__ uint4 gr_ldw_nt_u4(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    const fgr_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const fgr_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 gr_ldw_nt_u2(const uint2* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    const fgr_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const fgr_u32x2*>(p));
    return make_uint2(v.x, v.y);
#else
    return __ldg(p);
#endif
}

template <bool Q8>
__device__ __forceinline__ uint4 ldw(const uint16_t* wb, const float* sq, size_t e) {
    if constexpr (Q8) {
        if (sq != nullptr) {
            const uint2 v = gr_ldw_nt_u2(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(wb) + e));
            return make_uint4(v.x, v.y, __float_as_uint(__ldg(sq + e / 32)), 0u);
        }
    }
    return gr_ldw_nt_u4(reinterpret_cast<const uint4*>(wb + e));
}
template <bool Q8>
__device__ __forceinline__ float dotw(const bool q8, const uint4 w, const float* x) {
    if constexpr (Q8) {
        if (q8) return __uint_as_float(w.z) * dot8q(w.x, w.y, x);
    }
    return dot8(w, x);
}

// The single-token down kernel keeps the whole normalised hidden row (D floats) in shared memory: static while it fits the
// 48 KB a static allocation may take (Flash-Next: 40 KB), dynamic (opted in at the launch) beyond (hidden 3072 and up).
constexpr bool kDownDynXn = (size_t) D * 4 + 512 > 48 * 1024;
__device__ __forceinline__ void gr_norm_stream_block(
        const FusedGrArgs& a, float* xn, float (&part)[WARPS][HC], float (&s_rs)[HC],
        int t, int lane, int warp, bool write_rs) {
    const float gw_lane = (a.apply && lane < HC) ? 2.0f * sigmoidf_(a.inj_prev[lane] / (float) HC) : 0.0f;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = gr_shfl_idx(gw_lane, c);
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kIters = (D + THREADS * 4 - 1) / (THREADS * 4);
    float4 reg[kIters];
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = t * 4 + it * (THREADS * 4);
        if (i >= D) break;
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        reg[it] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    gr_lds_barrier();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (write_rs) a.rs[t] = s_rs[t];
    }
    gr_lds_barrier();
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = t * 4 + it * (THREADS * 4);
        if (i >= D) break;
        const float sr = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) =
            make_float4(reg[it].x * sr, reg[it].y * sr, reg[it].z * sr, reg[it].w * sr);
    }
}

template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS, 1) gr_down_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float xn_static[kDownDynXn ? 1 : D];
    extern __shared__ __align__(16) float xn_dyn[];
    float* const xn = kDownDynXn ? xn_dyn : xn_static;
    __shared__ __align__(16) float part[WARPS][HC];
    __shared__ __align__(16) float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    gr_norm_stream_block(a, xn, part, s_rs, t, lane, warp, blockIdx.x == 0);
    gr_lds_barrier();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wmat = inject_block ? a.w_inject : a.w_down;
    const float* sq = (Q8 && !inject_block) ? a.s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    float acc = 0.0f;
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) acc += dotw<Q8>(q8, ldw<Q8>(wmat, sq, (size_t) row * D + (size_t) j * 8), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS, 4) gr_up_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ __align__(16) float g[HC][UP_COLS + 1];
    __shared__ __align__(16) float s_rs[HC];
    __shared__ __align__(16) float s_gw[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    if (t < LR / 4) *reinterpret_cast<float4*>(lo + 4 * t) = *reinterpret_cast<const float4*>(a.lo + 4 * t);
    if (t < HC) {
        s_rs[t] = a.rs[t];
        s_gw[t] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[t] / (float) HC) : 0.0f;
    }
    gr_lds_barrier();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const bool q8 = Q8;
        float acc = dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) lane * 8), lo + lane * 8);
        if (lane < LR / 8 - 32)
            acc += dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) (32 + lane) * 8), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) g[c][dd] = sigmoidf_(acc);
    }
    gr_lds_barrier();
    if (t < UP_COLS) {
        const float bo = a.apply ? __ldg(a.bo_prev + d0 + t) : 0.0f;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = c * N + d0 + t;
            float rv = __ldg(a.R + i);
            if (a.apply) {
                rv = fmaf(bo, s_gw[c], rv);
                a.R_out[i] = rv;                       // this block owns column d0+t of every stream
            }
            s = __fadd_rn(s, __fmul_rn(rv * __ldg(a.w_norm + i) * s_rs[c], g[c][t]));
        }
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};

template <int NT_THREADS, int MAX_T_ROWS>
__device__ __forceinline__ void gr_stage_lo_vec4(const GrMulti& m, float (&lo)[MAX_T_ROWS][LR], int T, int t) {
    static_assert(LR % 4 == 0, "LR must be a multiple of 4 for float4 LDS staging");
    constexpr int LR4 = LR / 4;
    for (int i = t; i < T * LR4; i += NT_THREADS) {
        const int k = i / LR4;
        const int off = i - k * LR4;
        reinterpret_cast<float4*>(lo[k])[off] = reinterpret_cast<const float4*>(m.a[k].lo)[off];
    }
}


// S26 STRATA_QFUSE=1: the q8_1 image of `mixed`, written by the up kernels below. A q8_1 block is 32 columns and an
// up block owns UPM_COLS = 16, so the second of the two blocks that own a 32-column group (a per-group counter,
// incremented after the block's writes are fenced, reset by that block for the next launch) reads the 32 values back
// and quantizes them with native_quantize_q8_1_kernel's quantizer: one warp per token, the same XOR-tree max and sum,
// d = amax / 127, roundf(x / d), ds = (d, sum) - the bytes the separate launch writes.
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(2 * 16 == 32, "two up blocks per q8_1 group");
__device__ __forceinline__ void gr_quantize_q8_1_warp(float xi, void* q8_mixed, int blk_idx, int lane) {
    const float amax = warp_max(fabsf(xi)), sum = warp_sum(xi);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    GrQ81* y = reinterpret_cast<GrQ81*>(q8_mixed) + blk_idx;
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);   // #606: clamped scale/sum - an unclamped pair NaN-poisons the dot path
}
template <int BLOCKS_PER_Q8 = 2>
__device__ __forceinline__ void gr_q8_tail_n(const GrMulti& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + (d0 >> 5);
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    gr_lds_barrier();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp >= m.T) return;
    const int c0 = d0 & ~31;
    const float xi = *reinterpret_cast<const volatile float*>(m.a[warp].mixed + c0 + lane);
    gr_quantize_q8_1_warp(xi, m.a[warp].q8_mixed, c0 >> 5, lane);
}
__device__ __forceinline__ void gr_q8_tail(const GrMulti& m, int d0) { gr_q8_tail_n<2>(m, d0); }
// Shelf Wave32 single-pass HC=4 residual apply + RMSNorm (ported from hyper_apply_rmsnorm_hc4_single_kernel).
// Because 5 * (THREADS * 4) = 5120 = 2 * N (N = 2560), iteration `it` and `it + 5` share the exact same
// bo_prev column offset d: loading bo_prev once for it=0..4 halves bo_prev VRAM reads (4x fewer than
// 4-block split norm) while keeping all 10 float4 products in registers and using warp_sum4 to overlap
// all 4 Wave32 DPP reduction chains. Bitwise identical to gr_norm_stream_block / gr_norm_multi_kernel.
__device__ __forceinline__ void gr_norm_hc4_shelf_block(
        const FusedGrArgs& a, float* __restrict__ xn, float (&part)[WARPS][HC], float (&s_rs)[HC],
        int t, int lane, int warp, bool write_rs) {
    constexpr int kIters = (D + THREADS * 4 - 1) / (THREADS * 4);
    constexpr int kHalf = kIters / 2;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;

    float4 bo_cache[kHalf];
    if (a.apply) {
#pragma unroll
        for (int it = 0; it < kHalf; ++it) {
            const int i = t * 4 + it * (THREADS * 4);
            const int d = i - (i / N) * N;
            bo_cache[it] = *reinterpret_cast<const float4*>(a.bo_prev + d);
        }
    }

    float4 reg[kIters];
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = t * 4 + it * (THREADS * 4);
        if (i >= D) break;
        const int c = i / N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = (D == 10240 && N == 2560 && THREADS == 256)
                ? bo_cache[it < kHalf ? it : (it - kHalf)]
                : *reinterpret_cast<const float4*>(a.bo_prev + (i - c * N));
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        reg[it] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }

    warp_sum4(ss);
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < HC; ++c) part[warp][c] = ss[c];
    }
    gr_lds_barrier();
    if (t < HC) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (write_rs) a.rs[t] = s_rs[t];
    }
    gr_lds_barrier();
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = t * 4 + it * (THREADS * 4);
        if (i >= D) break;
        const float sr = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) =
            make_float4(reg[it].x * sr, reg[it].y * sr, reg[it].z * sr, reg[it].w * sr);
    }
}

__global__ void __launch_bounds__(THREADS, 4) gr_norm_hc4_shelf_kernel(GrMulti m) {
    __shared__ __align__(16) float part[WARPS][HC];
    __shared__ __align__(16) float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    gr_norm_hc4_shelf_block(a, xn, part, s_rs, t, lane, warp, true);
}

// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
__global__ void __launch_bounds__(THREADS, 4) gr_norm_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float part[WARPS][HC];
    __shared__ __align__(16) float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    gr_norm_stream_block(a, xn, part, s_rs, t, lane, warp, true);
}

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
//
// TILEV = xn floats per token staged at a time.  The tile only changes the staging granularity: the lane's chunk
// order (lane + 32*q within the tile, tiles ascending) is strictly increasing for either value, so the results are
// bitwise identical to `gr_down_kernel` for both.  2560 stages 320 chunks of 8 per tile (10 per lane); cards whose
// opt-in below 8 * 2560 * 4 B slices the tokens - sm_75 (64 KiB) carries 6 tokens of it - run TILEV 1280 instead,
// which fits all eight tokens in one 40 KiB launch and stages 160 chunks of 8 (5 per lane, half the registers held
// for the weight prefetch); smaller tiles raise how many blocks share an SM (the 41-block grid), e.g. three blocks
// of four tokens instead of one on sm_75.
template <int TILEV, int MAX_T = kFusedGrMaxT, bool Q8 = false>
__global__ void __launch_bounds__(THREADS, 2) gr_down_multi_kernel(GrMulti m) {
    constexpr int TQ = TILEV / 8 / 32;      // uint4 weight chunks per lane per tile
    extern __shared__ __align__(16) float tile[];   // [T][TILEV]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wmat = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    const float* sq = (Q8 && !inject_block) ? m.a[0].s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    const size_t row0 = (size_t) (active ? row : 0) * D;
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILEV) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = ldw<Q8>(wmat, sq, row0 + (size_t) base + (size_t) (lane + 32 * q) * 8);
        }
        if (base > 0) gr_lds_barrier();                    // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILEV / 4); i += THREADS) {
            const int k = i / (TILEV / 4), off = i - k * (TILEV / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        gr_lds_barrier();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (k < T) acc[k] += dotw<Q8>(q8, wv[q], tile + k * TILEV + j * 8);
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
constexpr int UPM_BLOCKS = N / UPM_COLS;          // 160

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <int MAX_T, bool EXACT_T, bool Q8, int G_STRIDE>
__device__ __forceinline__ void gr_up_eval_row(
        const GrMulti& m, const float (&lo)[MAX_T][LR], float (&g)[MAX_T][HC][G_STRIDE],
        int c, int dd, int d0, int T, int lane) {
    const int i = c * N + d0 + dd;
    uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
    Bf16x8 wa{}, wb{};
    if constexpr (Q8) {
        qa = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) lane * 8);
        if (lane < LR / 8 - 32) qb = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) (32 + lane) * 8);
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        wa = unpack8(gr_ldw_nt_u4(w4 + lane));
        wb = unpack8(lane < LR / 8 - 32 ? gr_ldw_nt_u4(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
    }
    // the epilogue inputs of this lane's token, fetched while the dots run
    float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
    bool apply = false;
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        rv = a.R[i];
        wn = a.w_norm[i];
        rsc = a.rs[c];
        apply = a.apply;
        if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
    }
    float mine = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        float acc;
        if constexpr (Q8) {
            acc = dotw<true>(true, qa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dotw<true>(true, qb, lo[k] + (32 + lane) * 8);
        } else {
            acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
        }
        acc = warp_sum(acc);
        if (lane == k) mine = acc;
    }
    if (lane < T) {
        if (apply) {
            rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
            m.a[lane].R_out[i] = rv;
        }
        const float x = rv * wn * rsc;
        g[lane][c][dd] = x * sigmoidf_(mine);
    }
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false, bool Q8 = false>
__global__ void __launch_bounds__(THREADS, MAX_T <= 4 ? 4 : 2) gr_up_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ __align__(16) float g[MAX_T][HC][UPM_COLS + 1];   // +1 stride avoids 2-way LDS bank conflict across tokens
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    gr_stage_lo_vec4<THREADS>(m, lo, T, t);
    gr_lds_barrier();
    static_assert(UPM_COLS == 16, "UPM_COLS shift assumes 16");
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        gr_up_eval_row<MAX_T, EXACT_T, Q8>(m, lo, g, r >> 4, r & 15, d0, T, lane);
    }
    gr_lds_barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i >> 4, col = i & 15;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

// Shelf Wave32 8-lane sub-warp up+mix for single-token fused_gr_read (ported from hyper_up_mix_int8_w32_vec_kernel).
// Eliminates the 24 idle tail lanes on LR=320 and cuts Wave32 DPP shuffles from 5 to 3 (gr_xor8) while preserving
// exact bitwise parity with gr_up_kernel.
__global__ void __launch_bounds__(THREADS, 4) gr_up_single_shelf_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ __align__(16) float g[HC][UP_COLS + 1];
    __shared__ __align__(16) float s_rs[HC];
    __shared__ __align__(16) float s_gw[HC];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int d0 = blockIdx.x * UP_COLS;
    static_assert(LR % 64 == 0 && LR >= 256 && LR <= 512 && UP_COLS == 32 && THREADS == 256, "geometry");
    constexpr int TM = (LR / 8 - 32) / 8;
    if (t < LR / 4) *reinterpret_cast<float4*>(lo + 4 * t) = *reinterpret_cast<const float4*>(a.lo + 4 * t);
    if (t < HC) {
        s_rs[t] = a.rs[t];
        s_gw[t] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[t] / (float) HC) : 0.0f;
    }
    gr_lds_barrier();
    // 128 rows (4 streams x 32 cols) = 4 passes of 32 8-lane sub-groups.
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = grp + 32 * p;
        const int c = r >> 5, dd = r & 31, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_up + (size_t) i * LR);
        float p0 = dot8(gr_ldw_nt_u4(w4 + j), lo + j * 8);
        if constexpr (TM >= 1) p0 += dot8(gr_ldw_nt_u4(w4 + 32 + j), lo + (32 + j) * 8);
        float p1 = dot8(gr_ldw_nt_u4(w4 + j + 8), lo + (j + 8) * 8);
        if constexpr (TM >= 2) p1 += dot8(gr_ldw_nt_u4(w4 + 40 + j), lo + (40 + j) * 8);
        float p2 = dot8(gr_ldw_nt_u4(w4 + j + 16), lo + (j + 16) * 8);
        if constexpr (TM >= 3) p2 += dot8(gr_ldw_nt_u4(w4 + 48 + j), lo + (48 + j) * 8);
        float p3 = dot8(gr_ldw_nt_u4(w4 + j + 24), lo + (j + 24) * 8);
        if constexpr (TM >= 4) p3 += dot8(gr_ldw_nt_u4(w4 + 56 + j), lo + (56 + j) * 8);
        const float s = gr_xor8((p0 + p2) + (p1 + p3));
        if (j == 0) g[c][dd] = sigmoidf_(s);
    }
    gr_lds_barrier();
    if (t < UP_COLS) {
        const float bo = a.apply ? __ldg(a.bo_prev + d0 + t) : 0.0f;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = c * N + d0 + t;
            float rv = __ldg(a.R + i);
            if (a.apply) {
                rv = fmaf(bo, s_gw[c], rv);
                a.R_out[i] = rv;
            }
            s = __fadd_rn(s, __fmul_rn(rv * __ldg(a.w_norm + i) * s_rs[c], g[c][t]));
        }
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// Shelf Wave32 8-lane sub-warp multi-token up+mix (ported from hyper_up_mix_int8_w32_vec_kernel + gr_up_fast_kernel).
// Enabled on RDNA3 Wave32 (gfx1101) where STRATA_GR_FAST_BUILD is 0: preloads both passes of non-temporal
// w_up chunks and epilogue inputs, eliminates idle tail lanes on LR=320, reduces with 3 DPP shuffles (gr_xor8),
// and fuses HC=4 branch mixing. Bitwise identical to gr_up_multi_kernel.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, MAX_T <= 4 ? 4 : 2) gr_up_mix_shelf_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ __align__(16) float g[MAX_T][HC][UPM_COLS + 1];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    static_assert(LR % 64 == 0 && LR >= 256 && LR <= 512 && UPM_COLS == 16 && HC * UPM_COLS == 64 && THREADS == 256,
                  "geometry");
    constexpr int TM = (LR / 8 - 32) / 8;
    uint4 w[2][4 + TM + (TM == 0)];
    float rv[2] = {0.0f, 0.0f}, wn[2] = {0.0f, 0.0f}, rsc[2] = {0.0f, 0.0f}, bo[2] = {0.0f, 0.0f}, ip[2] = {0.0f, 0.0f};
    const bool apply = j < T && m.a[j < T ? j : 0].apply;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r >> 4, dd = r & 15, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[p][q] = gr_ldw_nt_u4(w4 + j + 8 * q);
#pragma unroll
        for (int mm = 0; mm < TM; ++mm) w[p][4 + mm] = gr_ldw_nt_u4(w4 + 32 + j + 8 * mm);
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            rv[p] = a.R[i];
            wn[p] = a.w_norm[i];
            rsc[p] = a.rs[c];
            if (apply) { bo[p] = a.bo_prev[d0 + dd]; ip[p] = a.inj_prev[c]; }
        }
    }
    gr_stage_lo_vec4<THREADS>(m, lo, T, t);
    gr_lds_barrier();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r >> 4, dd = r & 15, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            const float* l = lo[k];
            float p0, p1, p2, p3;
            if constexpr (TM == 1) {
                p0 = dot8(w[p][0], l + j * 8) + dot8(w[p][4], l + (32 + j) * 8);
                p1 = dot8(w[p][1], l + (j + 8) * 8);
                p2 = dot8(w[p][2], l + (j + 16) * 8);
                p3 = dot8(w[p][3], l + (j + 24) * 8);
            } else {
                float pq[4];
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    pq[mm] = dot8(w[p][mm], l + (j + 8 * mm) * 8);
                    if (mm < TM) pq[mm] += dot8(w[p][4 + mm], l + (32 + j + 8 * mm) * 8);
                }
                p0 = pq[0]; p1 = pq[1]; p2 = pq[2]; p3 = pq[3];
            }
            const float s = gr_xor8((p0 + p2) + (p1 + p3));
            if (j == k) mine = s;
        }
        if (j < T) {
            float x0 = rv[p];
            if (apply) {
                x0 = fmaf(bo[p], 2.0f * sigmoidf_(ip[p] / (float) HC), x0);
                m.a[j].R_out[i] = x0;
            }
            const float x = x0 * wn[p] * rsc[p];
            g[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    gr_lds_barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i >> 4, col = i & 15;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
}

// 149-cuda: the same up projection with one warp per row instead of eight rows per warp.  A block still covers
// all HC streams x a few columns, so the cross-stream sum stays in shared memory, and every row's dot, xor tree
// and epilogue are gr_up_multi_kernel's - bitwise the same outputs.  8 warps cover 2 columns x 4 streams (8
// rows), so the grid grows from UPM_BLOCKS (160) to N/2 (1280): the card's SMs get ~8x the warps, which is what
// this read is short of on a 12.0 card (160 blocks do not fill 192 SMs; measured 2.6 ms per round for 1.26 GB,
// about 0.5 TB/s).  Not used when the S26 q8_1 tail is on (its counter assumes UPM_COLS columns a block).
constexpr int UPW_COLS = 2;
constexpr int UPW_BLOCKS = N / UPW_COLS;

/// STRATA_GR_UP_WIDE: the wide up read.  ON BY DEFAULT on a 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 or
/// STRATA_GR_UP_WIDE=0 turns it off, =1 forces it on any card).  Measured on the RTX PRO 5000 (IQ3_S, all experts
/// resident, 5 interleaved pairs of fresh engines): story 197.6 -> 201.3 tok/s (+1.9%), code 243.5 -> 245.1 (+0.7%),
/// the produced token ids identical in 6/6 runs; the isolated read (fused_gr_bench) is bitwise the old kernel's.
bool gr_up_wide_on() {
#if defined(__HIPCC__)
    // A HIP build never takes it: gfx1200 / gfx1201 report compute capability 12.0 too, and sm120_default() would turn the
    // CUDA-measured kernel on there (unmeasured on AMD).  The persistent HC read is the HIP card's own opt-in.
    return false;
#else
    static std::atomic<int> env_cache{-2};
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        env = fgr_env_bool_tri("STRATA_GR_UP_WIDE");
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        v = strata::gr_up_wide_default(false, major, minor, strata::qwen_defaults_026()) ? 2 : 1;
        cudaGetLastError();
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#endif
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, MAX_T <= 4 ? 4 : 2) gr_up_wide_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ __align__(16) float g[MAX_T][HC][UPW_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPW_COLS;
    gr_stage_lo_vec4<THREADS>(m, lo, T, t);
    gr_lds_barrier();
    static_assert(UPW_COLS == 2, "UPW_COLS shift assumes 2");
    if (warp < HC * UPW_COLS) {
        gr_up_eval_row<MAX_T, EXACT_T, false>(m, lo, g, warp >> 1, warp & 1, d0, T, lane);
    }
    gr_lds_barrier();
    for (int i = t; i < T * UPW_COLS; i += THREADS) {
        const int k = i >> 1, col = i & 1;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// Turing (sm_75): gr_up_multi_kernel's rows, sums and epilogue with the latency taken out of the warp's chain.  A warp's
// 8 rows of w_up are all loaded before any dot (was: one row's load after the previous row's epilogue: ~9k of the
// warp's ~22k cycles were waits on memory, ncu on an RTX 2080 Ti); a token's 8 activations per lane are read from
// shared memory once for the 8 rows; and the 8 rows' xor reductions run interleaved (8 independent shuffles per stage
// instead of one chain of 5 per row).  A row's last 8 chunks (lanes 0-7 of gr_up_multi_kernel) are held 4 rows to a
// uint4 - lane 8 i + j holds chunk 32 + j of row i - and their dot is shuffled to lane j before it is added, so lane j
// still sums its two dots in gr_up_multi_kernel's order.  Every row's lane sums, xor tree and epilogue are
// gr_up_multi_kernel's: the same bits.  STRATA_GR_UP75=0 keeps gr_up_multi_kernel.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void
#if defined(__HIPCC__)
__launch_bounds__(THREADS, 2)
#else
__launch_bounds__(THREADS, 4)
#endif
gr_up75_kernel(GrMulti m) {
    constexpr int RPW = HC * UPM_COLS / WARPS;    // 8 rows per warp: row r = warp + WARPS i -> stream i / 2
    constexpr bool HAS_TAIL = (LR == 320);        // LR == 256 (Qwen4-35B-A3B) has 32 uint4 chunks -> zero tail
    static_assert(RPW == 8 && UPM_COLS == 2 * WARPS && HC == 4 && (LR == 256 || LR == 320), "geometry");
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ __align__(16) float g[MAX_T][HC][UPM_COLS + 1];   // +1 stride avoids 2-way LDS bank conflict across tokens
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tj = lane & 7, ti = lane >> 3;       // tail: chunk 32 + tj of row 4 b + ti
    float mine[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) mine[i] = 0.0f;
#pragma unroll
    for (int bt = 0; bt < 2; ++bt) {               // two batches of 4 rows: 4 loads in flight, registers for 4 blocks
        uint4 wa[4], wt{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * bt + i, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wa[i] = gr_ldw_nt_u4(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + lane);
        }
        if constexpr (HAS_TAIL) {
            const int r = 4 * bt + ti, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wt = gr_ldw_nt_u4(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + 32 + tj);
        }
        if (bt == 0) {
            gr_stage_lo_vec4<THREADS>(m, lo, T, t);
            gr_lds_barrier();
        }
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* la = reinterpret_cast<const float4*>(lo[k] + lane * 8);
            float tb = 0.0f;
            if constexpr (HAS_TAIL) {
                const float4* lb = reinterpret_cast<const float4*>(lo[k] + (32 + tj) * 8);
                tb = dot8u(unpack8(wt), lb[0], lb[1]);
            }
            const float4 x0 = la[0], x1 = la[1];
            float p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float acc = dot8u(unpack8(wa[i]), x0, x1);
                if constexpr (HAS_TAIL) {
                    const float b = gr_shfl_idx(tb, i * 8 + tj);
                    if (lane < 8) acc += b;
                }
                p[i] = acc;
            }
            warp_sum4(p);
            if (lane == k) {
#pragma unroll
                for (int i = 0; i < 4; ++i) mine[4 * bt + i] = p[i];
            }
        }
    }
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        const bool apply = a.apply;
        float rv[RPW], wn[RPW], bo[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            rv[i] = a.R[row];
            wn[i] = a.w_norm[row];
            bo[i] = apply ? a.bo_prev[d0 + dd] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            float x0 = rv[i];
            if (apply) {
                x0 = fmaf(bo[i], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), x0);
                a.R_out[row] = x0;
            }
            const float x = x0 * wn[i] * a.rs[c];
            g[lane][c][dd] = x * sigmoidf_(mine[i]);
        }
    }
    gr_lds_barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i >> 4, col = i & 15;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}


// 143-amdk (STRATA_QFUSE_HC): gr_up_multi_kernel with 32 columns a block (512 threads, 80 blocks, the same 8 rows a warp), so a block owns a whole
// q8_1 group of `mixed` and writes its image itself.  STRATA_QFUSE's version (16 columns a block) needs a counter, two fences and a last block
// to finish the group; this one needs none.  Every row's math is gr_up_multi_kernel's.  Needs q8_mixed set for every token.
constexpr int Q32_COLS = 32, Q32_THREADS = 512, Q32_WARPS = Q32_THREADS / 32, Q32_BLOCKS = N / Q32_COLS;
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(Q32_THREADS, MAX_T <= 4 ? 2 : 1) gr_up_q32_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
#if defined(__HIP_PLATFORM_AMD__)
    // +1 dword padding eliminates 32-way LDS bank conflicts on RDNA3 Wave32 (gcd(33, 32) == 1)
    __shared__ __align__(16) float g[MAX_T][HC][Q32_COLS + 1];
#else
    __shared__ __align__(16) float g[MAX_T][HC][Q32_COLS];
#endif
    __shared__ __align__(16) float mixed_s[MAX_T][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * Q32_COLS;
    gr_stage_lo_vec4<Q32_THREADS>(m, lo, T, t);
    gr_lds_barrier();
    static_assert(Q32_COLS == 32, "Q32_COLS shift assumes 32");
    for (int r = warp; r < HC * Q32_COLS; r += Q32_WARPS) {
        gr_up_eval_row<MAX_T, EXACT_T, false>(m, lo, g, r >> 5, r & 31, d0, T, lane);
    }
    gr_lds_barrier();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i >> 5, col = i & 31;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        const float v = s / (float) HC;
        m.a[k].mixed[d0 + col] = v;
        mixed_s[k][col] = v;
    }
    gr_lds_barrier();
    // the block owns the whole q8_1 group (32 columns): quantize it here, no counter, no fence.  One warp a token, the
    // quantizer of gr_q8_tail (native_quantize_q8_1's: XOR-tree max and sum, d = amax / 127, roundf(x / d)).
    if (warp < T) {
        gr_quantize_q8_1_warp(mixed_s[warp][lane], m.a[warp].q8_mixed, d0 >> 5, lane);
    }
}



// ================================ hc read v3 (opt-in: STRATA_GR_V3=1) - two kernels, stream-split ================
// The norm kernel runs on only T blocks (~16 us of pure latency per call) and `down` on 41 blocks (~280 GB/s).
// v3: `down` is split over (row group, stream[, column half]) = 164 or 328 blocks; each block stages its slice of
// R' * w_norm for the T tokens, reduces that slice's sum of squares itself, and writes UNSCALED partial dots.  The
// rms scale is per stream, so  w_down . xn = sum_c rs[c] * (w_down[:, c] . (R'[c] * w_norm[c]))  - `up` applies it
// in its prologue (lo, inject, rs).  Same maths, ANOTHER SUMMATION ORDER: not bitwise the default kernels, hence
// opt-in.  Dynamic shared memory is T * (N / S) floats: S (1 or 2 column halves) is the smallest that fits the
// card's opt-in limit at kFusedGrMaxT tokens (Ampere 99 KB: S = 1; Turing / HIP 64 KB: S = 2); a card where
// neither fits keeps the default kernels.
constexpr int PR = LR + HC;                        // partial rows per (token, stream): 320 down + 4 inject

// BW-DENSE (STRATA_GR_V3_PF): the v3 kernels issue their weight loads FIRST, into registers, so the DRAM fetch overlaps the
// prologue (gr_down: staging R / bo / w_norm into shared memory; gr_up: the partial sums -> lo) instead of starting behind it.
// The same loads, the same values, the same arithmetic in the same order: bitwise the kernels without it (gr_v3_screen).
// ld.global.nc as a volatile asm so the compiler cannot sink the load back to its first use, behind the barrier.
__device__ __forceinline__ uint4 ldg_v4(const uint4* p) {
#if defined(__HIPCC__)
    return gr_ldw_nt_u4(p);
#else
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the staging's loads (R, bo, w_norm of every token) before using any
// of them; bit 1 loads the warp's weight row into registers first. R2V == 1, S == 1 only.
// RB (DF2-MORE, STRATA_GR_V3_PF bit 7 (windows of 5+ rows, 2 rows a warp) / bit 8 (4 rows, any window), R2V > 1 only, bitwise the RB = false kernel): the dot phase loops over the lane's chunks first, then the tokens, then
// the warp's R2V rows, so a token's 8 activations are read from shared memory once for all R2V rows (it was once per row).  Each (row, token) accumulator
// adds the same chunk dots in the same ascending order, then the same warp reduction.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int R2V = 1, int PF = 0, bool RB = false>
__global__ void __launch_bounds__(THREADS, 2) gr_down_v3_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    extern __shared__ __align__(16) float xs[];    // [T][N / S]
    constexpr int R2 = R2V;                        // down rows per warp (R2V > 1: fewer blocks, each stages its stream slice once for R2V x the rows; the same dots)
    __shared__ __align__(16) float red[WARPS][MAX_T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // S = 2: each stream's 2560 columns in two halves (blockIdx.y = stream * S + half): twice the blocks
    constexpr int SL = N / S, TQS = SL / 8 / 32;
    const int rg = blockIdx.x, c = blockIdx.y / S, h = blockIdx.y - (blockIdx.y / S) * S;
    constexpr int NDB = LR / (WARPS * R2);          // down row blocks per stream; block NDB = the inject rows
    const bool inject_block = rg == NDB;
    // warp w owns rows row0 + w * R2 + r (r < R2); the inject block: warps 0-3, one row each
    const int row0 = inject_block ? warp : (rg * WARPS + warp) * R2;
    const int nrows = inject_block ? ((m.a[0].w_inject != nullptr && warp < HC) ? 1 : 0) : R2;
    const bool active = nrows > 0;
    const uint16_t* wbase = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    uint4 wq[(PF & 2) ? TQS : 1];   // PF bit 1: this warp's row of weights, loaded before the staging below
    if constexpr (PF != 0) static_assert(R2V == 1 && S == 1, "the prefetch variants are for the one-row-a-warp kernels");
    if constexpr ((PF & 2) != 0) {
        if (active) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) row0 * D + (size_t) c * N + (size_t) h * SL);
#pragma unroll
            for (int q = 0; q < TQS; ++q) wq[q] = ldg_v4(w4 + lane + 32 * q);
        }
    }
    float ssp[MAX_T];
    if constexpr ((PF & 1) != 0) {
        // the same per-thread sums in the same order (items i = t, t + THREADS, ... ascending, tokens in order), with the
        // loads of a group of tokens in flight together instead of one dependent L2 round trip per item
        constexpr int NI = (SL / 4 + THREADS - 1) / THREADS;
        constexpr int TG = MAX_T < 4 ? MAX_T : 4;
        float4 gv[NI];
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int i = t + ii * THREADS;
            gv[ii] = i < SL / 4 ? reinterpret_cast<const float4*>(m.a[0].w_norm + (size_t) c * N + (size_t) h * SL)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k0 = 0; k0 < MAX_T; k0 += TG) {
            float4 rv[TG][NI], bv[TG][NI];
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T || (!EXACT_T && k >= T)) continue;
                const FusedGrArgs& a = m.a[k];
                const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
                const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    rv[kk][ii] = i < SL / 4 ? R4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                    bv[kk][ii] = (a.apply && i < SL / 4) ? B4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T) continue;
                ssp[k] = 0.0f;
                if (!EXACT_T && k >= T) continue;
                const FusedGrArgs& a = m.a[k];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    if (i < SL / 4) {
                        float4 r = rv[kk][ii];
                        if (a.apply) {
                            const float4 b = bv[kk][ii];
                            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                        }
                        const float4 g = gv[ii];
                        ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                        X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        ssp[k] = 0.0f;
        if (!EXACT_T && k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
        const float4* G4 = reinterpret_cast<const float4*>(a.w_norm + (size_t) c * N + (size_t) h * SL);
        const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
        float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
        for (int i = t; i < SL / 4; i += THREADS) {
            float4 r = R4[i];
            if (a.apply) {
                const float4 b = B4[i];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = G4[i];
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    gr_lds_barrier();
    if (rg == 0 && t < T) {
        float sum = 0.0f;
        for (int w = 0; w < WARPS; ++w) sum += red[w][t];
        ssg[(t * HC + c) * S + h] = sum;
    }
    if (!active) return;
    if constexpr (RB && R2V > 1) {
        static_assert(S == 1 && EXACT_T && PF == 0, "the register-blocked down dots are for the exact-T, one-half, plain-staging kernels");
        float accr[R2][MAX_T];
#pragma unroll
        for (int r = 0; r < R2; ++r)
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accr[r][k] = 0.0f;
        const uint4* w4r[R2];
#pragma unroll
        for (int r = 0; r < R2; ++r)
            w4r[r] = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + (r < nrows ? r : 0)) * D + (size_t) c * N + (size_t) h * SL);
        uint4 wch[R2][TQS];
#pragma unroll
        for (int q = 0; q < TQS; ++q)
#pragma unroll
            for (int r = 0; r < R2; ++r) wch[r][q] = gr_ldw_nt_u4(w4r[r] + lane + 32 * q);
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wv[R2];
#pragma unroll
            for (int r = 0; r < R2; ++r) wv[r] = unpack8(wch[r][q]);
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                const float4* x4 = reinterpret_cast<const float4*>(xs + (size_t) k * SL + j * 8);
                const float4 x0 = x4[0], x1 = x4[1];
#pragma unroll
                for (int r = 0; r < R2; ++r) accr[r][k] += dot8u(wv[r], x0, x1);
            }
        }
#pragma unroll
        for (int r = 0; r < R2; ++r) {
            if (r >= nrows) break;
            const int prow = inject_block ? LR + warp : row0 + r;
            if constexpr (MAX_T >= 5 && MAX_T <= 8) {
                float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) accs[k] = accr[r][k];
                const float d8 = warp_sum8(accs, lane);
                const int k = (lane >> 2) & 7;
                if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
            } else {
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    const float v = warp_sum(accr[r][k]);
                    if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        if (r >= nrows) break;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + r) * D + (size_t) c * N + (size_t) h * SL);
        float acc[MAX_T];
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wvq;
            if constexpr ((PF & 2) != 0) wvq = unpack8(wq[q]);
            else wvq = unpack8(gr_ldw_nt_u4(w4 + j));
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (EXACT_T || k < T) acc[k] += dot8u_ptr(wvq, xs + (size_t) k * SL + j * 8);
        }
        const int prow = inject_block ? LR + warp : row0 + r;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // warp_sum8: token k's total sits in lanes 4k..4k+3
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accs[k] = acc[k];
            const float d8 = warp_sum8(accs, lane);
            const int k = (lane >> 2) & 7;
            if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
        }
        }
    }
}

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int PF = 0>
__global__ void __launch_bounds__(THREADS, MAX_T <= 4 ? 4 : 2) gr_up_v3_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ __align__(16) float rsS[MAX_T][HC];
    __shared__ __align__(16) float g[MAX_T][HC][UPM_COLS + 1];   // +1 stride avoids 2-way LDS bank conflict across tokens
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    constexpr int RPW = HC * UPM_COLS / WARPS;     // 8 rows per warp
    uint4 pwa[(PF & 2) ? RPW : 1], pwb[(PF & 2) ? RPW : 1];   // PF bit 1: the warp's 8 rows of w_up, loaded before the prologue
    if constexpr (PF != 0) static_assert(S == 1 && EXACT_T, "the prefetch variants are for the exact-T, one-half kernels");
    if constexpr ((PF & 2) != 0) {
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            const int r = warp + q * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            pwa[q] = ldg_v4(w4 + lane);
            pwb[q] = lane < LR / 8 - 32 ? ldg_v4(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        }
    }
    constexpr int NIT = (MAX_T * LR + THREADS - 1) / THREADS;
    float ppv[(PF & 1) ? NIT : 1][HC];                        // PF bit 0: the partial sums lo is built from
    float prv[(PF & 1) ? RPW : 1], pwn[(PF & 1) ? RPW : 1], pbo[(PF & 1) ? RPW : 1], pip[(PF & 1) ? RPW : 1];
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                ppv[it][c] = 0.0f;
                if (i < MAX_T * LR) {
                    const int k = i / LR, r = i - k * LR;
                    ppv[it][c] = part[(((size_t) k * HC + c) * S + 0) * PR + r];
                }
            }
        }
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
#pragma unroll
            for (int q = 0; q < RPW; ++q) {
                const int r = warp + q * WARPS;
                const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                prv[q] = a.R[i];
                pwn[q] = a.w_norm[i];
                pbo[q] = 0.0f;
                pip[q] = 0.0f;
                if (a.apply) { pbo[q] = a.bo_prev[d0 + dd]; pip[q] = a.inj_prev[c]; }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < S; ++h) ss += ssg[t * S + h];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    gr_lds_barrier();
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
            if (i < MAX_T * LR) {
                const int k = i / LR, r = i - k * LR;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float p = 0.0f;
                    p += ppv[it][c];
                    sum = fmaf(rsS[k][c], p, sum);
                }
                const float x = sum / (float) HC;
                lo[k][r] = x / (1.0f + __expf(-x));
            }
        }
    } else
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        lo[k][r] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        if (m.a[k].w_inject != nullptr) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + LR + cc];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[cc] = sum;
        }
    }
    gr_lds_barrier();
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        Bf16x8 wa, wb;
        if constexpr ((PF & 2) != 0) {
            wa = unpack8(pwa[q]);
            wb = unpack8(pwb[q]);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(gr_ldw_nt_u4(w4 + lane));
            wb = unpack8(lane < LR / 8 - 32 ? gr_ldw_nt_u4(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            apply = a.apply;
            if constexpr ((PF & 1) != 0) { rv = prv[q]; wn = pwn[q]; bo = pbo[q]; ip = pip[q]; }
            else {
                rv = a.R[i];
                wn = a.w_norm[i];
                if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
            }
        }
        float mine = 0.0f;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // the tokens' warp sums together (warp_sum8, missing tokens 0): the same bits
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                float acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
                accs[k] = acc;
            }
            const float d8 = warp_sum8(accs, lane);
            mine = gr_shfl_idx(d8, (lane & 7) << 2);
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    gr_lds_barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i >> 4, col = i & 15;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
}
