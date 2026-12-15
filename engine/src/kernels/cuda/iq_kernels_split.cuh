// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: Fmt<T>, Split<T>, S27<T>).
namespace {

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<10> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<11> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q3_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<7> { static constexpr int qk = 32, ipb = QI5_1 / VDR_Q5_1, step = VDR_Q5_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<2> { static constexpr int qk = 32, ipb = QI4_0 / VDR_Q4_0, step = VDR_Q4_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<3> { static constexpr int qk = 32, ipb = QI4_1 / VDR_Q4_1, step = VDR_Q4_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<8> { static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); } };
// APR trellis types: 8 lanes of 4 steps per 128-value block, iqs = 4 * lane
template<> struct Fmt<144> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<144>(v, y, kbx, iqs); } };
template<> struct Fmt<145> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<145>(v, y, kbx, iqs); } };
template<> struct Fmt<146> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<146>(v, y, kbx, iqs); } };
// Gyro-L pair trellis: 8 lanes of 8 steps (16 values) per 128-value block
#define STRATA_TQP_FMT(T) template<> struct Fmt<T> { static constexpr int qk = 128, ipb = 8, step = 4; \
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tqp_q8_1<T>(v, y, kbx, iqs); } };
STRATA_TQP_FMT(147)
STRATA_TQP_FMT(148)
STRATA_TQP_FMT(149)
#undef STRATA_TQP_FMT

// The formats of each role, one list each so a type cannot be in one switch and missing from another.  Every
// entry is a kernel template for each CUDA architecture of the build, hence two lists rather than one.
#ifdef STRATA_Q6K_EXPERTS   // opt-in build (-DSTRATA_Q6K_EXPERTS=ON): one more instance per kernel, loaded at start
#define STRATA_GU_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(14) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(147) X(148) X(149)
#else
#define STRATA_GU_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(147) X(148) X(149)
#endif
// Q5_K / Q6_K downs: Qwen3.6-35B-A3B (FF 512, whole 256-blocks per row); Flash-Next's FF 640 never selects them
// Q4_K / IQ3_XXS / IQ3_S / Q3_K / Q2_K as well: Unsloth UD-* and heretic down experts
#ifdef STRATA_Q6K_EXPERTS
#define STRATA_D_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(42) X(7) X(6) X(10) X(11) X(12) X(2) X(3) X(8) X(13) X(14) X(40) X(144) X(146) X(147) X(148) X(149)
#else
#define STRATA_D_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(42) X(7) X(6) X(10) X(11) X(12) X(2) X(3) X(8) X(13) X(40) X(144) X(146) X(147) X(148) X(149)
#endif
#define STRATA_MMVQ_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(146) X(147) X(148) X(149)
template<> struct Fmt<40> { static constexpr int qk = 64, ipb = 2, step = 4;     // NVFP4: 2 calls of 32 values
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_nvfp4_q8_1(v, y, kbx, iqs); } };

__device__ __forceinline__ float warp_sum(float v) {
    // Bit-exact descending butterfly (16 -> 8 -> 4 -> 2 -> 1): permlanex16 + safe GFX11/12 DPP (old=0, bound_ctrl=true)
    // on Wave32, ds_swizzle on RDNA1/2, __shfl_xor on Wave64, __shfl_xor_sync on CUDA.
    return ::strata::core::wave32_reduce_sum_f32(v);
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template<int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

template<int TY>
#if defined(__HIP_PLATFORM_AMD__) && (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
__global__ void __launch_bounds__(128, 4) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
#else
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
#endif
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t) c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// ---------------------------------------------------------------- decode once, apply to every column
// The kernels above call Fmt<TY>::dot once per (call, column): each column re-reads the weight words and redoes
// the grid lookups and sign unpacking.  Here each dot is split, as native_mmvq.cu's multi-column traits are, into
// `load` (everything that depends only on the weight: the signed grid words, the integer scales, the fp16 block
// scale as a float) and `apply` (the activation loads, the dp4a chain in the same order, the same integer scale
// step and the same float expression).  `apply(load(...))` does the dot's integer and float operations in the same
// order on the same values, so a column of the kernels below is BITWISE equal to the same column of mmvq_kernel /
// native_gu_kernel / native_down_kernel (iq_multi_parity checks it; STRATA_OLD_IQ_MMVQ=1 keeps the old kernels).
template<int TY> struct Split;
// Formats with a Split below take the decode-once kernels; the others (Q4_K, Q5_K, Q5_1, Q8_0: UD-Q4_K_XL) the
// per-entry ones, which call Fmt<TY>::dot per column exactly as before #242 (the launchers test kSplit at compile
// time, so the multi kernels are never instantiated for a type without a Split).
template<int TY> inline constexpr bool kSplit = false;
// The K-quant / Q8_0 / Q5_1 formats (UD-Q4_K_XL) have Split traits (SplitK below), but their decode-once multi kernels
// run only with STRATA_KQ_SPLIT=1 until the A/B on the measured cards decides (bitwise the old kernels either way).
template<int TY> inline constexpr bool kq_type = (TY == 12 || TY == 13 || TY == 8);   // not Q5_1: its Split apply is not bitwise the old dot (FMA contraction), see notes-151-amd
inline bool g_kq_split = [] { const char* v = std::getenv("STRATA_KQ_SPLIT"); return v != nullptr && v[0] == '1'; }();
template<int TY> inline bool split_off() { return kq_type<TY> && !g_kq_split; }
template<int TY> inline constexpr bool kTqType = (TY == 144 || TY == 145 || TY == 146);
// the trellis types stage their int8 codebook (4 KB) too, but only where it pays: tq_stage_on() below (compute capability 6.0)
template<int TY> inline constexpr bool kStageIqGrid = (TY == 16 || TY == 17 || TY == 18 || TY == 21 || TY == 22 || TY == 29 || kTqType<TY>);
template<int TY> inline constexpr bool kHasApplyU = (TY == 16 || TY == 17 || TY == 18 || TY == 21 || TY == 22);

// LDS-only barrier (#3259, bsorensen110): the staging barriers of the grid / activation tables need the shared-memory stores to be
// visible, not a global-memory fence; on gfx12 __syncthreads() is s_wait_loadcnt_dscnt 0; s_barrier; global_inv scope:SCOPE_SE.
__device__ __forceinline__ void iq_sync_lds() { STRATA_HIP_LDS_BARRIER(); }

// PR #8517 compile-time opt-in (default OFF): SWAR sign negation for IQ3_XXS (Split<18>) and IQ3_S (Split<21>).
// Halves staged LDS grid footprint (IQ3_XXS 512 -> 256 u32s, IQ3_S 1024 -> 512 u32s) and avoids sign-mask LDS lookups.
#ifndef STRATA_IQ3_SWAR_NEG
#define STRATA_IQ3_SWAR_NEG 0
#endif

// OddRail-55 raw_pair (IQ3_S / type 21 ONLY — NEVER type 18 IQ3_XXS):
// Stages 0x00/0xFE bytewise XOR masks as uint2[256] at s_grid + 512 (same 2048 B LDS footprint).
// Bit-exact because every iq3s_grid byte is odd: (-g) & 0xFF == g ^ 0xFE with zero carry.
#ifndef STRATA_IQ3S_RAW_PAIR
#define STRATA_IQ3S_RAW_PAIR 1
#endif

__device__ __forceinline__ int iq3_swar_neg(uint32_t g, uint32_t nib) {
    // Every iq3xxs_grid (>= 4) and iq3s_grid (>= 1, odd) byte is nonzero, so (g ^ m) + b negates 1-bit masked bytes with no carry.
    return iq_sign_negate_4(g, nib);
}

template<> inline constexpr bool kSplit<16> = true;
template<> struct Split<16> {   // IQ2_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const uint32_t q2_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, iqs));
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, iqs + 1));
        const uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint2*) s_grid;
        else grid_lut = (const uint2*) iq2xxs_grid;
        W r;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = grid_lut[(q2_u32 >> (4 * k0)) & 0xFFu];
#if defined(__HIP_PLATFORM_AMD__)
            const uint32_t v7 = (aux32 >> (7 * (k0 >> 1))) & 0x7Fu;
            const uint32_t s8 = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
            r.g[k0 + 0] = iq_sign_negate_4_any(grid_pos.x, s8 & 0xFu);
            r.g[k0 + 1] = iq_sign_negate_4_any(grid_pos.y, s8 >> 4);
#else
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            r.g[k0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            r.g[k0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        }
        r.ls = aux32 >> 27 | 1;
        r.dw = __half2float(bq2->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    // `apply` with the q8_1 block already in registers: u = its 8 words, d8 = __low2float(ds).  Same operations in
    // the same order (the EXPDEC kernels, see expdec below).
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
// IQ2_XS and IQ2_S share the apply: two half sums, two 4-bit scales
struct SplitLs2 {
    struct W { int g[8]; int ls0, ls1; float dw; };
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = ggml_cuda_dp4a(r.g[j], u[j], sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = ggml_cuda_dp4a(r.g[j], u[j], sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<17> = true;
template<> struct Split<17> : SplitLs2 {   // IQ2_XS
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const uint64_t q2_64 = get_u64_nt_t<true>(reinterpret_cast<const uint8_t*>(bq2->qs) + 4 * iqs);
        const uint32_t q2_0 = static_cast<uint32_t>(q2_64);
        const uint32_t q2_1 = static_cast<uint32_t>(q2_64 >> 32);
        const uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint2*) s_grid;
        else grid_lut = (const uint2*) iq2xs_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t q2_w = (((l0 < 4) ? q2_0 : q2_1) >> ((l0 & 2) * 8)) & 0xFFFFu;
            const uint2 grid_pos = grid_lut[q2_w & 0x1FFu];
#if defined(__HIP_PLATFORM_AMD__)
            const uint32_t v7 = (q2_w >> 9) & 0x7Fu;
            const uint32_t s8 = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
            r.g[l0 + 0] = iq_sign_negate_4_any(grid_pos.x, s8 & 0xFu);
            r.g[l0 + 1] = iq_sign_negate_4_any(grid_pos.y, s8 >> 4);
#else
            const uint32_t signs = unpack_ksigns(q2_w >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};
template<> inline constexpr bool kSplit<22> = true;
template<> struct Split<22> : SplitLs2 {   // IQ2_S
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const uint32_t qs_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, iqs / 2));
        const int qh = get_u8_nt_t<true>(bq2->qh + iqs / 2);
        const uint32_t signs_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, QK_K / 32 + iqs / 2));
        const uint64_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint64_t*) s_grid;
        else grid_lut = iq2s_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qs_b = (qs_u32 >> (4 * l0)) & 0xFFu;
            const int* grid_pos = (const int*) (grid_lut + (qs_b | ((qh << (8 - l0)) & 0x300)));
            const uint32_t s8 = (signs_u32 >> (4 * l0)) & 0xFFu;
#if defined(__HIP_PLATFORM_AMD__)
            r.g[l0 + 0] = iq_sign_negate_4_any(static_cast<uint32_t>(grid_pos[0]), s8 & 0xFu);
            r.g[l0 + 1] = iq_sign_negate_4_any(static_cast<uint32_t>(grid_pos[1]), s8 >> 4);
#else
            const int signs0 = __vcmpne4(((s8 & 0x03) << 7) | ((s8 & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((s8 & 0x30) << 3) | ((s8 & 0xC0) << 17), 0x00000000);
            r.g[l0 + 0] = __vsub4(grid_pos[0] ^ signs0, signs0);
            r.g[l0 + 1] = __vsub4(grid_pos[1] ^ signs1, signs1);
#endif
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};
template<> inline constexpr bool kSplit<18> = true;
template<> struct Split<18> {   // IQ3_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false, bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const uint64_t q3_64 = get_u64_nt_t<NT_LOAD>(bq3->qs + 4 * iqs);
        const uint32_t q3_0 = static_cast<uint32_t>(q3_64);
        const uint32_t q3_1 = static_cast<uint32_t>(q3_64 >> 32);
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2_nt_t<NT_LOAD>(bq3->qs, QK_K / 16 + iqs / 2));
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3xxs_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qword = (l0 < 4) ? q3_0 : q3_1;
            const int bshift = (l0 & 2) * 8;
            const uint32_t idx0 = (qword >> bshift) & 0xFFu;
            const uint32_t idx1 = (qword >> (bshift + 8)) & 0xFFu;
            const int2 grid_pos = make_int2(grid[idx0], grid[idx1]);
            if constexpr (SWAR_NEG) {
                // Every iq3xxs_grid byte is >= 4, so SWAR negation is exact and avoids sign-mask LDS lookups and __vcmpne4/__vsub4.
                const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
                const uint32_t s = v | ((__popc(v) & 1u) << 7);
                r.g[l0 + 0] = iq3_swar_neg((uint32_t) grid_pos.x, s);
                r.g[l0 + 1] = iq3_swar_neg((uint32_t) grid_pos.y, s >> 4);
            } else if constexpr (STAGE_GRID) {
                // The staged tables hold one mask per 7-bit sign field; bit 7 of the field is the next group's
                // first sign, which unpack_ksigns cancels, so masking it off is the same value.
                const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7f;
                const uint32_t ml = s_grid[256 + v], mh = s_grid[384 + v];
                r.g[l0 + 0] = (int) (((uint32_t) grid_pos.x ^ ml) + (ml & 0x01010101u));
                r.g[l0 + 1] = (int) (((uint32_t) grid_pos.y ^ mh) + (mh & 0x01010101u));
            } else {
#if defined(__HIP_PLATFORM_AMD__)
                const uint32_t v = (aux32 >> (7 * (l0 >> 1))) & 0x7Fu;
                const uint32_t s = v | ((static_cast<uint32_t>(__popc(v)) & 1u) << 7);
                r.g[l0 + 0] = iq3_swar_neg((uint32_t) grid_pos.x, s);
                r.g[l0 + 1] = iq3_swar_neg((uint32_t) grid_pos.y, s >> 4);
#else
                const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
            }
        }
        r.ls = aux32 >> 28;
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<21> = true;
template<> struct Split<21> {   // IQ3_S
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false, bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0),
             bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        uint64_t qs64;
        uint32_t signs_u32;
#if defined(__HIP_DEVICE_COMPILE__) && STRATA_HIP_DEVICE_GFX11
        if constexpr (NT_LOAD) {
            qs64 = get_u64_nt_t<true>(bq3->qs + 4 * iqs);
            signs_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq3->signs, iqs / 2));
        } else {
            __builtin_memcpy(&qs64, bq3->qs + 4 * iqs, 8);
            __builtin_memcpy(&signs_u32, bq3->signs + 2 * iqs, 4);
        }
#else
        const uint32_t q0 = static_cast<uint32_t>(get_int_b2(bq3->qs, iqs + 0));
        const uint32_t q1 = static_cast<uint32_t>(get_int_b2(bq3->qs, iqs + 1));
        qs64 = static_cast<uint64_t>(q0) | (static_cast<uint64_t>(q1) << 32);
        signs_u32 = static_cast<uint32_t>(get_int_b2(bq3->signs, iqs / 2));
#endif
        const uint32_t qs_lo = static_cast<uint32_t>(qs64);
        const uint32_t qs_hi = static_cast<uint32_t>(qs64 >> 32);
        const int qh = get_u8_nt_t<NT_LOAD>(bq3->qh + iqs / 2);
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3s_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? qs_lo : qs_hi;
            const int bshift = (l0 & 2) * 8;
            const uint32_t idx0 = ((qw >> bshift) & 0xFFu) | ((qh << (8 - l0)) & 0x100);
            const uint32_t idx1 = ((qw >> (bshift + 8)) & 0xFFu) | ((qh << (7 - l0)) & 0x100);
            const int2 grid_pos = make_int2(grid[idx0], grid[idx1]);
            const uint32_t sb = (signs_u32 >> (4 * l0)) & 0xFFu;
            if constexpr (SWAR_NEG) {
                // Every iq3s_grid byte is odd (>= 1), so 4-op XOR negation ((-g) & 0xFF == g ^ 0xFE) is exact with zero carry.
                r.g[l0 + 0] = iq_sign_negate_4_odd((uint32_t) grid_pos.x, sb);
                r.g[l0 + 1] = iq_sign_negate_4_odd((uint32_t) grid_pos.y, sb >> 4);
            } else if constexpr (STAGE_GRID) {
#if STRATA_IQ3S_RAW_PAIR
                // OddRail-55 raw_pair: every iq3s_grid byte is odd, so (-g) & 0xFF == g ^ 0xFE with zero carry.
                // s_grid + 512 is 16B-aligned uint2[256] holding {mask_lo, mask_hi} of 0x00/0xFE bytes.
                const uint2 m = reinterpret_cast<const uint2*>(s_grid + 512)[sb];
                r.g[l0 + 0] = static_cast<int>(static_cast<uint32_t>(grid_pos.x) ^ m.x);
                r.g[l0 + 1] = static_cast<int>(static_cast<uint32_t>(grid_pos.y) ^ m.y);
#else
                // The staged tables hold the byte masks of a sign byte's bits 0-3 and 4-7; every iq3s_grid byte is
                // odd, so (g ^ mask) + (mask & 0x01010101) negates the masked bytes with no carry into the next.
                const uint32_t ml = s_grid[512 + sb], mh = s_grid[768 + sb];
                r.g[l0 + 0] = (int) (((uint32_t) grid_pos.x ^ ml) + (ml & 0x01010101u));
                r.g[l0 + 1] = (int) (((uint32_t) grid_pos.y ^ mh) + (mh & 0x01010101u));
#endif
            } else {
#if defined(__HIP_PLATFORM_AMD__)
                r.g[l0 + 0] = iq_sign_negate_4_odd((uint32_t) grid_pos.x, sb);
                r.g[l0 + 1] = iq_sign_negate_4_odd((uint32_t) grid_pos.y, sb >> 4);
#else
                const int signs0 = __vcmpne4(((sb & 0x03) << 7) | ((sb & 0x0C) << 21), 0x00000000);
                const int signs1 = __vcmpne4(((sb & 0x30) << 3) | ((sb & 0xC0) << 17), 0x00000000);
                r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
            }
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi *= r.ls;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi *= r.ls;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<29> = true;
template<> struct Split<29> {   // IQ1_M
    struct W { int g[8]; float delta[4]; int sc0, sc1; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
        const uint32_t qs_u32 = static_cast<uint32_t>(get_int_b4_nt_t<true>(bq1->qs, iqs));
        const uint32_t qh0 = get_u8_nt_t<true>(bq1->qh + 2 * iqs + 0);
        const uint32_t qh1 = get_u8_nt_t<true>(bq1->qh + 2 * iqs + 1);
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq1s_grid_gpu;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = static_cast<int>(((l0 < 4) ? qh0 : qh1) >> (4 * ((l0 / 2) % 2)));
            const int grid = grid_lut[((qs_u32 >> (4 * l0)) & 0xFFu) | ((qhl & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        r.dw = __half2float(scale.f16);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
            sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * sumy;
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};
template<> inline constexpr bool kSplit<20> = true;
template<> struct Split<20> {   // IQ4_NL
    struct W { int2 v[2]; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        const uint64_t qs64 = get_u64_nt_t<true>(bq4->qs + 4 * iqs);
        W r;
        r.v[0] = get_int_from_table_16(static_cast<int>(static_cast<uint32_t>(qs64)), kvalues_iq4nl);
        r.v[1] = get_int_from_table_16(static_cast<int>(static_cast<uint32_t>(qs64 >> 32)), kvalues_iq4nl);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = ggml_cuda_dp4a(r.v[l].x, q8[l + 0], sumi);
            sumi = ggml_cuda_dp4a(r.v[l].y, q8[l + 4], sumi);
        }
        const float d = r.dw * __low2float(bq8_1->ds);
        return d * sumi;
    }
    // `apply` with the block's words in registers: p0 = words iqs, iqs + 1; p1 = words iqs + 4, iqs + 5; d8 = __low2float(ds)
    __device__ static float apply_u(const W& r, int2 p0, int2 p1, float d8) {
        int sumi = 0;
        sumi = ggml_cuda_dp4a(r.v[0].x, p0.x, sumi);
        sumi = ggml_cuda_dp4a(r.v[0].y, p1.x, sumi);
        sumi = ggml_cuda_dp4a(r.v[1].x, p0.y, sumi);
        sumi = ggml_cuda_dp4a(r.v[1].y, p1.y, sumi);
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<23> = true;
template<> struct Split<23> {   // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = get_int_from_table_16(get_int_b4_nt_t<true>(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = ggml_cuda_dp4a(r.v[j].x, u0, sumi);
            sumi = ggml_cuda_dp4a(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<42> = true;
template<> struct Split<42> {   // Q2_0
    struct W { int qx[4], qy[4]; float d2; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
        W r;
        r.d2 = bq2_0->d;
        const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = static_cast<int>(static_cast<int16_t>(get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(qs + j))));
#if defined(__HIP_PLATFORM_AMD__)
            const uint32_t ql = static_cast<uint32_t>(q);
            const uint32_t qh = ql >> 8;
            const uint32_t sx = (ql & 0x03u) | ((ql & 0x0Cu) << 6) | ((ql & 0x30u) << 12) | ((ql & 0xC0u) << 18);
            const uint32_t sy = (qh & 0x03u) | ((qh & 0x0Cu) << 6) | ((qh & 0x30u) << 12) | ((qh & 0xC0u) << 18);
            r.qx[j] = static_cast<int>(__builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sx));
            r.qy[j] = static_cast<int>(__builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sy));
#else
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
#endif
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
            const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
            sumi = ggml_cuda_dp4a(u, r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(v, r.qy[j], sumi);
        }
        const float d8 = __low2float(bq8_1_chunk->ds);
        return r.d2 * d8 * sumi;
    }
    // `apply` with the q8_1 block (2 kbx + iqs) in registers: u = its 8 words, d8 = __low2float(ds)
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(u[j * 2 + 0], r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(u[j * 2 + 1], r.qy[j], sumi);
        }
        return r.d2 * d8 * sumi;
    }
};
template<int TY> struct S27;
template<> struct S27<12> {   // Q4_K
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_K* b = (const block_q4_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int* q4 = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = get_int_b4_nt_t<true>(q4, 0);
        r.v[1] = get_int_b4_nt_t<true>(q4, 4);
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*) r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q4_K_q8_1_impl_vmmq(r.v, u, sc, m, r.dm, d8);
    }
};
template<> struct S27<13> {   // Q5_K
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_K* b = (const block_q5_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = (const int*) (b->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = get_int_b4_nt_t<true>(ql, 0);
        r.vl[1] = get_int_b4_nt_t<true>(ql, 4);
        r.vh[0] = get_int_b4_nt_t<true>(qh, 0) >> bq8_offset;
        r.vh[1] = get_int_b4_nt_t<true>(qh, 4) >> bq8_offset;
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*) r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q5_K_q8_1_impl_vmmq(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
};
template<> struct S27<7> {   // Q5_1
    struct W { int vl[VDR_Q5_1]; int qh; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_1* b = (const block_q5_1*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) r.vl[i] = get_int_b4_nt_t<true>(b->qs, iqs + i);
        r.qh = get_int_b4_nt_t<true>(b->qh, 0);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int vl = r.vl[i];
            const int vh = r.qh >> (4 * (iqs + i));
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
#if defined(__HIP_PLATFORM_AMD__)
            const int vi0 = ((vl >> 0) & 0x0F0F0F0F) | iq_q5_vh_spread(static_cast<uint32_t>(vh));
            const int vi1 = ((vl >> 4) & 0x0F0F0F0F) | iq_q5_vh_spread(static_cast<uint32_t>(vh) >> 16);
#else
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
#endif
            sumi = ggml_cuda_dp4a(vi0, u0, sumi);
            sumi = ggml_cuda_dp4a(vi1, u1, sumi);
            sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
        }
        const float2 dm5 = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1->ds);
        return sumi * (dm5.x * d8) + sumu * (dm5.y * d8);
    }
};
template<> struct S27<8> {   // Q8_0
    struct W { int q[VDR_Q8_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) r.q[i] = get_int_b2_nt_t<true>(b->qs, iqs + i);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = ggml_cuda_dp4a(r.q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_1 = __low2float(bq8_1->ds);
        return r.d * d8_1 * ((float) sumi);
    }
};
// K-quants and Q5_1 / Q8_0 (UD-Q4_K_XL): the S27 load / apply (below the same file used them first for the V2K
// grouped kernels) as Split traits, so the generic multi-column kernels decode a weight once per call for these
// formats too.  Bitwise the old per-column Fmt<TY>::dot (the S27 apply is that dot's own expression; iq_multi_parity).
// STRATA_OLD_IQ_MMVQ=1 keeps the old kernels; STRATA_KQ_SPLIT=0 keeps them for these four formats only.
template<int TY> struct SplitK : S27<TY> {
    template<bool STAGE_GRID = false>
    __device__ static typename S27<TY>::W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return S27<TY>::load(vbq, kbx, iqs);
    }
};
template<> inline constexpr bool kSplit<12> = true;
template<> inline constexpr bool kSplit<13> = true;
template<> inline constexpr bool kSplit<8> = true;
template<> struct Split<12> : SplitK<12> {};
template<> struct Split<13> : SplitK<13> {};
template<> struct Split<8> : SplitK<8> {};
template<> inline constexpr bool kSplit<10> = true;
template<> struct Split<10> {   // Q2_K: exact same operations & order as vec_dot_q2_K_q8_1
    struct W { int q[8]; int s0, s1, m0, m1; half2 dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* b = (const block_q2_K*) vbq + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) r.q[k] = (ld_i32_b2_or_b4_nt_t<true>(q, k) >> shift) & 0x03030303;
        const uint8_t sc0 = b->scales[2 * iqs + 0], sc1 = b->scales[2 * iqs + 1];
        r.s0 = (int) (sc0 & 0x0F); r.m0 = (int) (sc0 >> 4);
        r.s1 = (int) (sc1 & 0x0F); r.m1 = (int) (sc1 >> 4);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = (const int*) bq8_1[iqs].qs;
        int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = ggml_cuda_dp4a(r.q[k], u[k], sumi0);
            sumu0 = ggml_cuda_dp4a(0x01010101, u[k], sumu0);
            sumi1 = ggml_cuda_dp4a(r.q[k + 4], u[k + 4], sumi1);
            sumu1 = ggml_cuda_dp4a(0x01010101, u[k + 4], sumu1);
        }
        const int sumi = sumi0 * r.s0 + sumi1 * r.s1;
        const int sumu = sumu0 * r.m0 + sumu1 * r.m1;
        const float2 dm = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1[iqs].ds);
        return d8 * (dm.x * (float) sumi - dm.y * (float) sumu);
    }
};
template<> inline constexpr bool kSplit<11> = true;
template<> struct Split<11> {   // Q3_K: exact same operations & order as vec_dot_q3_K_q8_1
    struct W { int w[8]; int s0, s1; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* b = (const block_q3_K*) vbq + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = ((uint32_t) get_int_b2_nt_t<true>(q, k) >> shift) & 0x03030303u;
            const uint32_t hm = ((uint32_t) get_int_b2_nt_t<true>(b->hmask, k) >> iqs) & 0x01010101u;
#if defined(__HIP_PLATFORM_AMD__)
            r.w[k] = static_cast<int>(((ql | (hm << 2)) + 0x7C7C7C7Cu) ^ 0x80808080u);
#else
            r.w[k] = __vsub4((int) (ql | (hm << 2)), 0x04040404);
#endif
        }
        r.s0 = q3_k_scale_at(b->scales, 2 * iqs + 0);
        r.s1 = q3_k_scale_at(b->scales, 2 * iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = (const int*) bq8_1[iqs].qs;
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = ggml_cuda_dp4a(r.w[k], u[k], sumi0);
            sumi1 = ggml_cuda_dp4a(r.w[k + 4], u[k + 4], sumi1);
        }
        return r.d * __low2float(bq8_1[iqs].ds) * (float) (sumi0 * r.s0 + sumi1 * r.s1);
    }
};
template<> inline constexpr bool kSplit<14> = true;
template<> struct Split<14> {   // Q6_K: exact same operations & order as vec_dot_q6_K_q8_1
    struct W { int vi[QR6_K]; int sc[QR6_K]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_b2_nt_t<true>(bq6_K->ql, iqs);
        const int vh = get_int_b2_nt_t<true>(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6_K->scales + scale_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if defined(__HIP_PLATFORM_AMD__)
            r.vi[i] = static_cast<int>((static_cast<uint32_t>(vil | vih) + 0x60606060u) ^ 0x80808080u);
#else
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
#endif
        }
        r.d = __half2float(bq6_K->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            sumf += d8 * (ggml_cuda_dp4a(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
template<> inline constexpr bool kSplit<40> = true;
template<> struct Split<40> {   // NVFP4: vec_dot_nvfp4_q8_1's two 16-value sub-blocks, weights decoded once per call
    struct W { int2 v0[2], v1[2]; float sc[2]; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
            r.v0[i] = get_int_from_table_16(ld_i32_b2_or_b4_nt_t<true>(bq4->qs, iqs0), kvalues_fp4);
            r.v1[i] = get_int_from_table_16(ld_i32_b2_or_b4_nt_t<true>(bq4->qs, iqs1), kvalues_fp4);
            r.sc[i] = ue4m3_to_f32_half(bq4->d[is]);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        float sum = 0.0f;                              // the same operations, in the same order, as the dot
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int is = (iqs + 2 * i) >> 1;
            const block_q8_1* bq8 = bq8_1 + (is >> 1);
            const int i8 = (is & 1) << 2;
            int sumi = ggml_cuda_dp4a(r.v0[i].x, get_int_b4(bq8->qs, i8 + 0), 0);
            sumi = ggml_cuda_dp4a(r.v0[i].y, get_int_b4(bq8->qs, i8 + 2), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].x, get_int_b4(bq8->qs, i8 + 1), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].y, get_int_b4(bq8->qs, i8 + 3), sumi);
            sum += r.sc[i] * __low2float(bq8->ds) * (float) sumi;
        }
        return sum;
    }
};
// APR trellis types: the lane's 16 decoded codebook values (tq_load / tq_apply above)
template<> inline constexpr bool kSplit<144> = true;
template<> inline constexpr bool kSplit<145> = true;
template<> inline constexpr bool kSplit<146> = true;
template<int TY> struct SplitTq {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // STAGE_GRID: the codebook in shared memory (s_grid, see stage_iq_grid)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        return tq_load<TY, STAGE_GRID>(vbq, kbx, iqs, (const uint16_t*) s_grid);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> struct Split<144> : SplitTq<144> {};
template<> struct Split<145> : SplitTq<145> {};
template<> struct Split<146> : SplitTq<146> {};
// Gyro-L TQP (147-149): the pair layout needs tq_load_tqp, not tq_load, so its split is its own trait.
// Until this existed the launchers took the per-entry mmvq/native kernels for TQP, and row_dot_multi's
// callers re-decoded the lane once per activation.
template<int TY> struct SplitTqp {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // (no grid table to stage: the codebook is read where it is)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return tq_load_tqp<TY>(vbq, kbx, iqs);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> inline constexpr bool kSplit<147> = true;
template<> inline constexpr bool kSplit<148> = true;
template<> inline constexpr bool kSplit<149> = true;
template<> struct Split<147> : SplitTqp<147> {};
template<> struct Split<148> : SplitTqp<148> {};
template<> struct Split<149> : SplitTqp<149> {};


template<int TY, bool STAGE_GRID = false, bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ typename Split<TY>::W iq_split_load(const void* __restrict__ vbq, int kbx, int iqs,
                                                               const uint32_t* __restrict__ s_grid = nullptr) {
    if constexpr (TY == 18) {
        return Split<18>::template load<STAGE_GRID, SWAR_NEG, NT_LOAD>(vbq, kbx, iqs, s_grid);
    } else if constexpr (TY == 21) {
        return Split<21>::template load<STAGE_GRID, SWAR_NEG, NT_LOAD>(vbq, kbx, iqs, s_grid);
    } else {
        return Split<TY>::template load<STAGE_GRID>(vbq, kbx, iqs, s_grid);
    }
}
}  // namespace
