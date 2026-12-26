// Modular fragment of src/prefill/moe_fused_iq.cu: geometry, tables, Wave32 DPP / CUDA shuffle helpers, activation quant & Hadamard.
// Supports both AMD RX 7800 XT (gfx1101, Wave32 DPP, ROCm 10.2 / HIP) and NVIDIA CUDA (sm_75 / sm_86+ weight staging).
#pragma once

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill fused experts (native): %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// STRATA_PF_SYNC_DEBUG=1 (a diagnostic, #7115): synchronize after each fused expert launch and print details on error.
bool sync_debug() {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_PF_SYNC_DEBUG");
        return v != nullptr && v[0] == '1';
    }();
    return cached;
}
template <class B>
void dbg_sync(cudaStream_t s, const char* stage, const B& b, int gu_type, int d_type, int64_t n, int n_expert, int ww, unsigned grid) {
    if (!sync_debug()) return;
    std::vector<int> kind;
    for (int i = b.e0; i < b.e1; ++i) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        hipPointerAttribute_t pa{};   // the HIP build has no mapping for the CUDA names (fnx_hip.h maps the same two)
        if (hipPointerGetAttributes(&pa, b.blob[i - b.e0]) == hipSuccess) kind.push_back((int) pa.type);
#else
        cudaPointerAttributes pa{};
        if (cudaPointerGetAttributes(&pa, b.blob[i - b.e0]) == cudaSuccess) kind.push_back((int) pa.type);
#endif
        else { (void) cudaGetLastError(); kind.push_back(-1); }
    }
    const cudaError_t e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "prefill fused experts (native): STRATA_PF_SYNC_DEBUG: %s of pair %d / %d failed: %s (rows %lld, %d experts in the layer, batch experts [%d, %d), tile ww %d, grid %u)\n",
                 stage, gu_type, d_type, cudaGetErrorString(e), (long long) n, n_expert, b.e0, b.e1, ww, grid);
    for (int i = b.e0; i < b.e1; ++i)
        std::fprintf(stderr, "  blob of expert %d: %p memory type %d%s\n", i, (const void*) b.blob[i - b.e0], kind[(size_t) (i - b.e0)], kind[(size_t) (i - b.e0)] < 0 ? " (not known to the driver)" : "");
    std::exit(1);
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, {sum0, sum1}
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww, int nt = THREADS) { return nt / 32 / ww * 16; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int ASTAGES_DEV = 2;
constexpr bool T75_DEV = true;    // the Q2_0 stage epilogue in native_kernel: fewer instructions, its sums in another order
#else
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
#endif
constexpr int GU_ROWS_K = kMoeEmbd, D_ROWS_K = kMoeFF;
constexpr int GU_ROWS_N = kMoeGuRows, D_ROWS_N = kMoeEmbd;
constexpr int H_ROW_BYTES = D_ROWS_K / 64 * AB;
static_assert(GU_ROWS_K % 256 == 0 && D_ROWS_K % 64 == 0, "the native expert kernels: K of gate/up is whole 256-value super-blocks, K of down whole 64-value stages");

// Format type IDs (ggml).
static_assert((int) strata::quant::Type::IQ2_XXS == strata::prefill::fused_tile::kTypeIq2Xxs && (int) strata::quant::Type::IQ2_XS == strata::prefill::fused_tile::kTypeIq2Xs &&
              (int) strata::quant::Type::IQ2_S == strata::prefill::fused_tile::kTypeIq2S && (int) strata::quant::Type::IQ3_XXS == strata::prefill::fused_tile::kTypeIq3Xxs &&
              (int) strata::quant::Type::IQ3_S == strata::prefill::fused_tile::kTypeIq3S && (int) strata::quant::Type::IQ4_XS == strata::prefill::fused_tile::kTypeIq4Xs,
              "fused_tile_rule.hpp's default_gate_format uses ggml's type ids");
static_assert((int) strata::quant::Type::Q5_1 == strata::prefill::fused_tile::kTypeQ5_1 && (int) strata::quant::Type::Q8_0 == strata::prefill::fused_tile::kTypeQ8_0 && (int) strata::quant::Type::Q4_K == strata::prefill::fused_tile::kTypeQ4K &&
              (int) strata::quant::Type::Q5_K == strata::prefill::fused_tile::kTypeQ5K && (int) strata::quant::Type::Q6_K == strata::prefill::fused_tile::kTypeQ6K,
              "fused_tile_rule.hpp's wide_pair and kq_flash_kind use ggml's type ids");
constexpr int T_IQ2_XXS = (int) strata::quant::Type::IQ2_XXS, T_IQ2_XS = (int) strata::quant::Type::IQ2_XS, T_IQ2_S = (int) strata::quant::Type::IQ2_S,
              T_IQ3_XXS = (int) strata::quant::Type::IQ3_XXS, T_IQ3_S = (int) strata::quant::Type::IQ3_S, T_IQ4_XS = (int) strata::quant::Type::IQ4_XS,
              T_IQ4_NL = (int) strata::quant::Type::IQ4_NL, T_Q2_0 = (int) strata::quant::Type::Q2_0,
              T_Q4_K = (int) strata::quant::Type::Q4_K, T_Q5_K = (int) strata::quant::Type::Q5_K, T_Q5_0 = (int) strata::quant::Type::Q5_0, T_Q5_1 = (int) strata::quant::Type::Q5_1, T_Q8_0 = (int) strata::quant::Type::Q8_0,
              T_Q6_K = (int) strata::quant::Type::Q6_K,
              T_TQ2_T = 144, T_TQK6 = 145, T_TQK7 = 146,
              T_NVFP4 = (int) strata::quant::Type::NVFP4;
// Turing (sm_75, STRATA_PF_FUSED_SM75): the i-quant gate/up formats and the IQ4_NL down that have a set-up instance of native_kernel there.
__host__ __device__ constexpr int t75_slot(int t) {
    return t == T_IQ2_XXS ? 0 : t == T_IQ2_XS ? 1 : t == T_IQ2_S ? 2 : t == T_IQ3_XXS ? 3 : t == T_IQ3_S ? 4 : t == T_IQ4_XS ? 5 : t == T_IQ4_NL ? 6 : -1;
}
__host__ __device__ constexpr unsigned t75_bit(int t, bool gu) { return t75_slot(t) < 0 ? 0u : 1u << (t75_slot(t) + (gu ? 0 : 8)); }
constexpr unsigned kT75Formats = t75_bit(T_IQ3_S, true) | t75_bit(T_IQ4_NL, false) | t75_bit(T_IQ2_S, true) | t75_bit(T_IQ3_XXS, true) | t75_bit(T_IQ4_XS, true) |
                                 t75_bit(T_IQ2_XXS, true) | t75_bit(T_IQ2_XS, true);

// Trellis types: 128-value blocks (32 steps of 4 weights), two 32-value sub-blocks per 64-value stage.
__host__ __device__ constexpr bool is_tq(int t) { return t == T_TQ2_T || t == T_TQK6 || t == T_TQK7; }
__host__ __device__ constexpr int tq_k(int t) { return t == T_TQK6 ? 6 : t == T_TQK7 ? 7 : 8; }
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q5_0) == 22 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 &&
              sizeof(block_q6_K) == 210 && sizeof(block_nvfp4) == 36,
              "the block layouts this file decodes");

__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q5_0 ? 22 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34
         : t == T_Q6_K ? 210 : t == T_NVFP4 ? 36 : t == T_TQ2_T ? 34 : t == T_TQK6 ? 26 : t == T_TQK7 ? 30 : 18;
}
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q5_0 ? 6 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : t == T_Q6_K ? 18 : t == T_TQ2_T ? 4 : 5;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S || t == T_Q6_K || t == T_NVFP4; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : is_tq(t) ? 2048 * 2 : 0;
}

// Weight staging (CUDA sm_80+ / sm_86): 16-byte cp.async ring into shared memory (disabled on HIP).
constexpr int kSwAst = 3;
constexpr size_t kSmemOptIn = 101376;   // 99 KB: the opt-in shared memory a block gets on sm_86 / sm_89 / sm_120 / sm_121
__host__ __device__ constexpr bool sw_on(int t, bool gu) {
#if defined(__HIPCC__)
    (void) t; (void) gu;
    return false;
#else
    return gu ? (t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS || t == T_Q8_0 || t == T_Q6_K || t == T_Q4_K || t == T_Q5_K)
              : (t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0 || ((t == T_Q5_K || t == T_Q6_K) && D_ROWS_K % 256 == 0));
#endif
}
__host__ __device__ constexpr bool sw_inst(int t, bool gu, int ww, int nt, bool f16) { return sw_on(t, gu) && ww == 2 && nt == THREADS && !f16; }
__host__ __device__ constexpr bool sw_b32(int t) { return t == T_IQ4_NL || t == T_Q5_0 || t == T_Q8_0; }
__host__ __device__ constexpr bool sw_gu256(int t, bool gu) {
    return (gu || ((t == T_Q5_K || t == T_Q6_K) && D_ROWS_K % 256 == 0)) && t != T_Q2_0 && t != T_Q8_0 && t != T_NVFP4 && !is_tq(t);
}
__host__ __device__ constexpr int sw_spb(int t, bool gu) { return sw_gu256(t, gu) && t != T_Q6_K && t != T_Q5_K ? 4 : 2; }
__host__ __device__ constexpr int sw_slot_bytes(int t, bool gu) { return sw_gu256(t, gu) ? block_bytes(t) : sw_spb(t, gu) * 2 * block_bytes(t); }
__host__ __device__ constexpr int sw_chunks(int t, bool gu) { return (t == T_Q6_K || t == T_Q5_K) ? 10 : (sw_slot_bytes(t, gu) + 14 + 15) / 16; }
constexpr int WLDH = 144;
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int astages, int nt, bool f16, bool gu) {
    const bool sw = sw_inst(t, gu, ww, nt, f16) && astages == ASTAGES;
    return (size_t) 2 * weight_rows(ww) * (f16 ? WLDH : WLD + 16) + (size_t) (sw ? kSwAst : astages) * tile_rows(ww, nt) * AB +
           (size_t) tile_rows(ww, nt) * 4 + grid_bytes(t) + (sw ? (size_t) 2 * weight_rows(ww) * 16 * sw_chunks(t, gu) : 0);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them).
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// Wave32 DPP shuffle/reduction helpers for gfx11 / gfx12 (zero LDS traffic vs ds_bpermute_b32); warp shuffles on CUDA.
#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_IQ_DPP_W32 1
#else
#define STRATA_IQ_DPP_W32 0
#endif

template <int MASK>
__device__ __forceinline__ float iq_shfl_xor_f32(float v) {
#if STRATA_IQ_DPP_W32
    const int iv = __float_as_int(v);
    if constexpr (MASK == 1)  return __int_as_float(__builtin_amdgcn_update_dpp(iv, iv, 0x161, 0xf, 0xf, false));
    if constexpr (MASK == 2)  return __int_as_float(__builtin_amdgcn_update_dpp(iv, iv, 0x162, 0xf, 0xf, false));
    if constexpr (MASK == 4)  return __int_as_float(__builtin_amdgcn_update_dpp(iv, iv, 0x164, 0xf, 0xf, false));
    if constexpr (MASK == 8)  return __int_as_float(__builtin_amdgcn_update_dpp(iv, iv, 0x168, 0xf, 0xf, false));
    if constexpr (MASK == 16) return __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xfedcba98u, false, false));
    return __shfl_xor_sync(0xffffffffu, v, MASK);
#else
    return __shfl_xor_sync(0xffffffffu, v, MASK);
#endif
}

__device__ __forceinline__ float iq_wmax32(float v) {
#if STRATA_IQ_DPP_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ int iq_wsum32_i32(int v) {
#if STRATA_IQ_DPP_W32
    v += __builtin_amdgcn_update_dpp(0, v, 0x161, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x162, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x164, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x168, 0xf, 0xf, true);
    v += __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, false);
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

// ---- activations in natural order: one Wave32 wave per 64 values
__global__ void __launch_bounds__(256, 4) quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk,
                                                               uint8_t* __restrict__ xa) {
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); w < nblk; w += stride) {
        const float r0 = x[w * 64 + lane], r1 = x[w * 64 + 32 + lane];
        const float v0 = isfinite(r0) ? r0 : 0.0f, v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = iq_wmax32(fabsf(v0));
        float a1 = iq_wmax32(fabsf(v1));
        uint8_t* out = xa + w * AB;
        const float inv0 = (a0 > 0.0f && isfinite(a0)) ? (127.0f / a0) : 0.0f;
        const float inv1 = (a1 > 0.0f && isfinite(a1)) ? (127.0f / a1) : 0.0f;
        const int c0 = (inv0 > 0.0f && isfinite(inv0)) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
        const int c1 = (inv1 > 0.0f && isfinite(inv1)) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
        out[lane] = (uint8_t) (int8_t) c0;
        out[32 + lane] = (uint8_t) (int8_t) c1;
        const int s0 = iq_wsum32_i32(c0);
        const int s1 = iq_wsum32_i32(c1);
        if (lane == 0) *(float4*) (out + 64) = make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f, isfinite(a1) ? a1 / 127.0f : 0.0f, (float) s0, (float) s1);
    }
}

// Block-Hadamard rotation (Wave32 DPP): y = H_128 (s * x) / sqrt(128) per 128-value block.
__device__ __forceinline__ void fwht128_warp(float (&v)[4], int lane) {
#define STRATA_FWHT_STEP(ST)                                            \
    do {                                                                \
        _Pragma("unroll")                                               \
        for (int k = 0; k < 4; ++k) {                                   \
            const float o = iq_shfl_xor_f32<(ST)>(v[k]);                \
            v[k] = (lane & (ST)) ? o - v[k] : v[k] + o;                 \
        }                                                               \
    } while (0)
    STRATA_FWHT_STEP(1);
    STRATA_FWHT_STEP(2);
    STRATA_FWHT_STEP(4);
    STRATA_FWHT_STEP(8);
    STRATA_FWHT_STEP(16);
#undef STRATA_FWHT_STEP
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = (a0 + a2) * 0.08838834764831845f; v[1] = (a1 + a3) * 0.08838834764831845f;
    v[2] = (a0 - a2) * 0.08838834764831845f; v[3] = (a1 - a3) * 0.08838834764831845f;
}

__global__ void __launch_bounds__(256, 4) hadamard128_kernel(float* __restrict__ x, int64_t nblk, int cols,
                                                             const float* __restrict__ signs) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    float* p = x + w * 128;
    const int c0 = (int) ((w * 128) % cols);
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = p[32 * k + lane] * (signs ? signs[c0 + 32 * k + lane] : 1.0f);
    fwht128_warp(v, lane);
#pragma unroll
    for (int k = 0; k < 4; ++k) p[32 * k + lane] = v[k];
}

__global__ void __launch_bounds__(256, 4) rot_quant_h_kernel(const float* __restrict__ hf, const int32_t* __restrict__ off,
                                                             int e0, int e1, int64_t n, const float* __restrict__ signs,
                                                             uint8_t* __restrict__ ha) {
    constexpr int BLK = D_ROWS_K / 128;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    const int64_t total = n * BLK;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); w < total; w += stride) {
        const int64_t row = w / BLK;
        const int b = (int) (w % BLK);
        if (row < off[e0] || row >= off[e1]) continue;
        const float* p = hf + row * D_ROWS_N + 128 * b;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float rv = p[32 * k + lane] * (signs ? signs[128 * b + 32 * k + lane] : 1.0f);
            v[k] = isfinite(rv) ? rv : 0.0f;
        }
        fwht128_warp(v, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float vk = isfinite(v[k]) ? v[k] : 0.0f;
            const float am = iq_wmax32(fabsf(vk));
            const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
            const int code = (inv > 0.0f && isfinite(inv)) ? max(-127, min(127, __float2int_rn(vk * inv))) : 0;
            const int cs = iq_wsum32_i32(code);
            uint8_t* o = ha + row * H_ROW_BYTES + ((128 * b + 32 * k) / 64) * AB;
            const int hh = k & 1;
            o[32 * hh + lane] = (uint8_t) (int8_t) code;
            if (lane == 0) { *(float*) (o + 64 + 4 * hh) = isfinite(am) ? am / 127.0f : 0.0f; *(float*) (o + 72 + 4 * hh) = (float) cs; }
        }
    }
}
