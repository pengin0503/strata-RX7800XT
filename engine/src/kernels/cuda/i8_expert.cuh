// src/kernels/cuda/i8_expert.cuh - our own int8 dot-product kernels for a prompt layer of experts (native_expert_i8, declared in
// include/strata/kernels/iq_kernels.hpp), for cards that have no matrix cores the fused kernels can use (RDNA2, Pascal, any
// card with only a byte dot product).  Included once by iq_kernels.cu, INSIDE its anonymous namespace (it uses that file's
// block types, codebook tables, q8_1 helpers and the dp4a wrapper).
//
// What it does, against native_expert_grouped.  The grouped kernels decode every weight block again for each pass of
// GRP_NC = 4 activation rows; an expert of a prompt chunk carries 40-390 rows.  Here a block owns a tile of
//   64 weight rows x BM = 16 TM entries of one expert
// and walks K in stages of 128 values.  Per stage every thread decodes ONE 32-value sub-block of ONE weight row into int8 words
// in shared memory (once per tile, not once per 4 entries), the tile's activations (q8_1) are staged beside them, and every
// thread then multiplies a TM x 4 register tile with `__dp4a`:
//     per 32 values and (entry, weight row):  8 dp4a, the format's integer scale(s), one float fma with d_w * d_x.
// The arithmetic is the quantized-dot arithmetic of the other native kernels: w = d_w * s * q (q the int8 code, s a small
// integer scale), x = d_x * a (a in -127..127; d_x an FP32 scale, i8_quantize_kernel / the epilogue below: MMQ's numbers, not the q8_1 half2), sum w x = d_w d_x sum s (q . a).  The scale algebra is ggml's: IQ2_XXS d (2s+1)/8
// per 32, IQ2_XS / IQ2_S d (2s+1)/8 per 16, IQ3_XXS d (2s+1)/4 per 32, IQ3_S d (2s+1) per 32, IQ4_NL / Q2_0 d.  Unlike the
// decode kernels the integer division inside the dot is not done (the exact value is used), so the error against FP32 is at
// most theirs.
//
// Two kernels and a small prologue per call:
//   i8_tiles_kernel  the tile list: tile_off[g] = first tile of group g (device side, no host sync: graph capture is fine)
//   i8_kernel<T, GU>  GU: gate/up rows of 32 features (32 gate + the same 32 up rows), SwiGLU and the q8_1 quantization of H in the
//                     epilogue (a thread holds gate and up of the same feature; the 16 lanes of a row hold the 32 features of one
//                     q8_1 block), so gate/up never go to memory; !GU: down rows, FP32 into out[ent_dst].
// Formats: gate/up IQ2_XXS(16) IQ2_XS(17) IQ3_XXS(18) IQ3_S(21) IQ2_S(22); down IQ4_NL(20) Q2_0(42).
//
// Iteration 4 (what changed against the iteration-3 kernel, all of it exact: the output is bit-identical):
//   * the byte dot product of a chain starts with the three-operand v_dot4_i32_i8 on gfx1030-1032 (src2 = 0), where the compiler emitted a
//     v_mov 0 and the accumulating v_dot4c for every one of the 16-32 chains of a sub-block;
//   * the integer scales and the float base scale of a (row, sub-block) are one 16-byte record in shared memory ({m0, m1, d, 0}):
//     one read per row, and the two-scale formats use mul24 + mad24 on clean registers (the packed form cost mul, mul, add);
//     the unit-scale formats (IQ4_NL, Q2_0) skip the scale multiply;
//   * the sign pattern of the i-quant grids comes from a 256-entry table in shared memory ({mask lo, +1 lo, mask hi, +1 hi}) and is
//     applied as (grid ^ mask) + 1s: the grids have no zero byte, so no borrow crosses a byte (checked: par/owni8/grid_zero_check.py);
//   * the activation stage is one thread per (row, q8_1 block): 9 dword loads from one base + immediate offsets, two 16-byte and one
//     4-byte store, no branch (the old mapping branched per dword); the weight pieces are read with a uniform base plus a per-thread
//     32-bit offset (global SADDR form) instead of 64-bit address arithmetic per piece;
//   * a tile whose last entries are empty skips the 16-entry slices that hold no entry (uniform branch; bit-identical for the others).
#ifndef I8_BLK_UNROLL
#define I8_BLK_UNROLL 1     // unroll factor of the 32-value sub-block loop of one stage (the full unroll hoisted every LDS read: 256 VGPRs and 55-200 spilled on gfx1031)
#endif
#define I8_STR_(x) #x
#define I8_PRAGMA_UNROLL(n) _Pragma(I8_STR_(unroll n))
constexpr int I8_KS = 128;     // values of K per stage
constexpr int I8_LD = 36;      // dwords per shared row of a stage: 32 + 4 (no bank conflicts for the 16-byte reads)
constexpr int I8_RS = 20;      // dwords per row of the scale records: 4 x 4 + 4 (no bank conflicts for the 16-byte reads)
constexpr int I8_NT = 256;

// Second wave (same arithmetic, new decodes): gate/up IQ4_XS (23: the IQ4_NL table with a 6-bit scale per 32 values) and IQ1_M (29: the grid of +-1 / 0 times 8, with the
// block's two delta signs folded into the int8 values: 8 (g - 1 +- 1/8) is an integer, so no activation-sum term is needed); down Q5_0 (6) and Q8_0 (8), the legacy
// 32-value blocks with one scale (the 5th bit of Q5_0 comes from the 32-bit qh word; 16 is subtracted per byte).
__host__ __device__ constexpr int i8_block_bytes(int t) {
    return t == 16 ? 66 : t == 17 ? 74 : t == 22 ? 82 : t == 18 ? 98 : t == 21 ? 110 : t == 20 ? 18 : t == 42 ? 18 : t == 23 ? 136 : t == 29 ? 56 : t == 6 ? 22 : t == 8 ? 34 :
           t == 12 ? 144 : t == 13 ? 176 : t == 14 ? 210 : t == 7 ? 24 : 0;
}
__host__ __device__ constexpr int i8_block_vals(int t) { return t == 20 || t == 6 || t == 8 || t == 7 ? 32 : t == 42 ? 64 : 256; }
__host__ __device__ constexpr int i8_grid_words(int t) { return t == 16 ? 512 : t == 17 ? 1024 : t == 22 ? 2048 : t == 18 ? 256 : t == 21 ? 512 : t == 29 ? 2048 : 4; }
__host__ __device__ constexpr bool i8_two_scales(int t) { return t == 17 || t == 22 || t == 29 || t == 14; }
__host__ __device__ constexpr bool i8_unit_scale(int t) { return t == 20 || t == 42 || t == 6 || t == 8 || t == 7; }
__host__ __device__ constexpr bool i8_wide_scale(int t) { return t == 23; }   // scale -32..31: |sum x scale| can pass 2^23, plain 32-bit multiply
__host__ __device__ constexpr bool i8_sign_type(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; }
__host__ __device__ constexpr bool i8_gu_type(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 12 || t == 13 || t == 14 || t == 8; }   // (42: the Q2_0 pack gate/up; 8: Q8_0 gate/up of the Qwen3.6 Q8_0 set and the one Q8_0 layer of UD-Q6_K_XL)
__host__ __device__ constexpr bool i8_d_iquant_type(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 23; }   // PR #8473: opt-in (STRATA_I8_IQ_DOWN=1)
__host__ __device__ constexpr bool i8_d_type(int t) { return t == 20 || t == 42 || t == 6 || t == 8 || t == 7 || t == 13 || t == 14 || i8_d_iquant_type(t); }   // (13, 14: Q5_K / Q6_K down of UD-Q4_K_XL; n_ff must be a whole number of 256-value super-blocks, native_expert_i8_supported)
// Third wave: the K-quants Q4_K (12), Q5_K (13), Q6_K (14) as gate/up and Q5_1 (7) as down.  Q4_K / Q5_K / Q5_1 have a per-32-value minimum: w = base * s * q + min, so
// sum w x = d_x (base s sum(q a) + min sum(a)): the kernel keeps d_x * sum(a) of every activation block in shared memory (s_as, summed with dp4a when the block is staged) and
// the decode puts the float `min` (-dmin * m, or + m for Q5_1) in the fourth word of the scale record: one fma more per (row, entry, sub-block).  Q6_K has two int8 scales per 32
// values and no minimum (the two-scale form).  These formats run on the tile-2..4 kernels only (no tile 8).
__host__ __device__ constexpr bool i8_min_type(int t) { return t == 12 || t == 13 || t == 7; }
__host__ __device__ constexpr bool i8_tile8_type(int t) { return !(t == 12 || t == 13 || t == 14 || t == 7); }
// raw words one thread loads for a sub-block, and the packed words the decode reads (Q8_0: the 8 code words and the scale)
template <int T> constexpr int I8NR = T == 8 ? 9 : T == 12 ? 12 : T == 13 ? 20 : T == 14 ? 18 : 6;
template <int T> constexpr int I8NW = T == 8 ? 9 : T == 6 ? 6 : T == 7 ? 6 : T == 12 ? 10 : T == 13 || T == 14 ? 18 : 5;

// Weight bytes are read through a GLOBAL address-space pointer on HIP: a flat load also counts in lgkmcnt, so every LDS wait of the dot loop then waited
// for the prefetch that was meant to overlap it (iteration 2 compiled to flat_load + an immediate s_waitcnt vmcnt(0) before the first dot).
#if defined(__HIPCC__)
#define I8_AS __attribute__((address_space(1)))
#else
#define I8_AS
#endif
using I8P = const I8_AS uint8_t*;
using I8P16 = const I8_AS uint16_t*;
using I8P32 = const I8_AS uint32_t*;
#define I8_GPTR(x) ((I8P) (uintptr_t) (x))
__device__ __forceinline__ uint32_t i8_ld16(I8P p) { return *(I8P16) p; }   // 2-byte aligned only
__device__ __forceinline__ uint32_t i8_ld8(I8P p) { return *p; }
__device__ __forceinline__ uint32_t i8_ldw(I8P p) { return *(I8P32) p; }   // 4-byte aligned
__device__ __forceinline__ float i8_half(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// The activation image of these kernels (the call's x rows and the H the gate/up epilogue writes): blocks of 32 values {float d; int8 q[32]}, 36 bytes (the q8_1 block's size, so the
// tables and strides are unchanged), numbers as MMQ's quantizer (quantize_mmq_q8_1, layout D4): d_inv = 127 / amax, q = round(x * d_inv), d = 1 / d_inv, the scale kept in FP32.
// (The q8_1 half2 would round d to FP16 - up to 2^-11 per block - and the kernels would differ from MMQ's output by more than float rounding.)  An all-zero block: q 0, d 0.
__device__ __forceinline__ int8_t i8_code(float x, float d_inv, float amax) { return (amax == 0.0f || !isfinite(x) || !isfinite(d_inv)) ? (int8_t) 0 : (int8_t) roundf(x * d_inv); }
// Wave s11p37: finite-guarded scale write (zero-safe on amax==0 or non-finite d_inv).
__device__ __forceinline__ void i8_put_scale(block_q8_1* b, float amax, float d_inv) {
    const float d = (amax > 0.0f && isfinite(amax) && d_inv > 0.0f && isfinite(d_inv)) ? (1.0f / d_inv) : 0.0f;
    const uint32_t bits = __float_as_uint(d);
    __builtin_memcpy(&b->ds, &bits, sizeof(bits));
}
// Wave32 DPP in-register XOR shuffle/reduction helpers (RDNA3/4 Wave32, exact fallback on CUDA/Wave64).
template <int O>
__device__ __forceinline__ float i8_shfl_xor_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    static_assert(O == 1 || O == 2 || O == 4 || O == 8 || O == 16, "invalid Wave32 XOR mask");
    const int vi = __float_as_int(v);
    if constexpr (O == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_update_dpp(vi, vi, 0x160 | O, 0xF, 0xF, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}
template <int START_OFF>
__device__ __forceinline__ float i8_dpp_max_f32(float v) {
    if constexpr (START_OFF >= 16) v = fmaxf(v, i8_shfl_xor_f32<16>(v));
    if constexpr (START_OFF >= 8)  v = fmaxf(v, i8_shfl_xor_f32<8>(v));
    if constexpr (START_OFF >= 4)  v = fmaxf(v, i8_shfl_xor_f32<4>(v));
    if constexpr (START_OFF >= 2)  v = fmaxf(v, i8_shfl_xor_f32<2>(v));
    if constexpr (START_OFF >= 1)  v = fmaxf(v, i8_shfl_xor_f32<1>(v));
    return v;
}
__global__ void __launch_bounds__(256, 4) i8_quantize_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {   // n a multiple of 32: a warp is whole blocks
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi_raw = x[i];
    const float xi = isfinite(xi_raw) ? xi_raw : 0.0f;
    float amax = fabsf(xi);
    amax = i8_dpp_max_f32<16>(amax);
    const float d_inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = i8_code(xi, d_inv, amax);
    if (iqs == 0) i8_put_scale(&y[ib], amax, d_inv);
}
// byte 0 of v (v < 256) in all four bytes (one v_perm instead of a quarter-rate 32-bit multiply)
__device__ __forceinline__ uint32_t i8_bcast(uint32_t v) { return __byte_perm(v, 0u, 0x0000); }
// a pointer that is the same in every lane, as scalar registers (the compiler cannot tell: it came out of a binary search over loads)
__device__ __forceinline__ I8P i8_uniform(I8P p) {
#if defined(__HIPCC__)
    const uint64_t v = (uint64_t) (uintptr_t) p;
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) v), hi = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) (v >> 32));
    return (I8P) (uintptr_t) (((uint64_t) hi << 32) | lo);
#else
    return p;
#endif
}
// the first dot product of a chain: 4 byte products plus 0.  gfx1030-1032 have the three-operand v_dot4_i32_i8 (the accumulating v_dot4c needs the
// accumulator zeroed first by a v_mov, one extra instruction per chain; the compiler picks the v_dot4c form for sdot4(a, b, 0)).
__device__ __forceinline__ int i8_dot0(int a, int b) {
#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    // On RDNA3/4 (gfx1101, ROCm 10.2), lowers directly to v_dot4_i32_iu8 ... neg_lo:[1,1,0] with literal 0 src2.
    return __builtin_amdgcn_sudot4(true, a, true, b, 0, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    int r;
    __asm__("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return ggml_cuda_dp4a(a, b, 0);
#endif
}

// bytes of sub-block `ib` of the block at `bp` (the 256-value super-block, ib 0..7; Q2_0: the 64-value block, ib 0..1; IQ4_NL: the block)
// The raw loads (32-bit words read at 2-byte alignment as one load, a 16-bit scale, byte pieces; nothing combined here) so that the first use of the
// loaded registers sits after the dot loop of the stage: i8_load issues them, i8_pack (called in the decode, after the dot loop) builds the words that
// i8_convert reads.  (Read as 16-bit halves the compiler merged them into one dword load and split the dword again right after the load, which put an
// s_waitcnt vmcnt in front of the dot loop.)
constexpr int I8_NRAW = 6;
#if defined(__HIPCC__)
typedef uint32_t i8_u32a __attribute__((aligned(2)));
__device__ __forceinline__ uint32_t i8_ld32(I8P p) { return *(const I8_AS i8_u32a*) p; }   // AMD global loads may be unaligned
#else
__device__ __forceinline__ uint32_t i8_ld32(I8P p) { return i8_ld16(p) | (i8_ld16(p + 2) << 16); }   // NVIDIA: a 32-bit load must be 4-byte aligned ("misaligned address" otherwise)
#endif
// per-thread byte offsets of the pieces of the thread's sub-block (the thread of sub-block wp of the stage's four), all relative to the expert's blob:
// the row's start plus wp times the stride of the piece's family (8-byte, 4-byte, 1-byte pieces per sub-block; o_h: half a byte), see i8_load
struct I8Off { uint32_t o8, o4, o1, oh, o0, o2; };
template <int T>
__device__ __forceinline__ I8Off i8_offs(uint32_t row_off, int wp) {
    I8Off o;
    o.o0 = row_off;
    o.o8 = row_off + 8 * wp;
    o.o4 = row_off + 4 * wp;
    o.o1 = row_off + wp;
    o.oh = row_off + (wp >> 1);
    o.o2 = row_off + 2 * wp;
    if constexpr (T == 20) o.o4 = row_off + 18 * wp;                                   // IQ4_NL: the block of sub-block wp
    if constexpr (T == 6) o.o4 = row_off + 22 * wp;                                    // Q5_0
    if constexpr (T == 8) o.o4 = row_off + 34 * wp;                                    // Q8_0
    if constexpr (T == 23) o.o4 = row_off + 16 * wp;                                   // IQ4_XS: the 16 code bytes of sub-block wp
    if constexpr (T == 7) o.o4 = row_off + 24 * wp;                                    // Q5_1
    // (the K-quants read of.o0 = the row's start and wp = of.o1 - of.o0)
    if constexpr (T == 42) { o.o0 = row_off + (wp >> 1) * 18; o.o8 = o.o0 + 8 * (wp & 1); }   // Q2_0: block wp / 2, half wp % 2
    return o;
}
// the stage's pieces.  Per stage the bases are uniform (scalar), the offsets per thread: super-block bi = st / 2 and half par = st % 2 of it
// (ib = 4 par + wp); IQ4_NL: block 4 st + wp; Q2_0: block 2 st + wp / 2.
template <int T>
__device__ __forceinline__ void i8_load(I8P blob, const I8Off& of, int st, uint32_t (&r)[I8NR<T>]) {
    const uint32_t bi = (uint32_t) st >> 1, par = (uint32_t) st & 1;
    if constexpr (T == 12 || T == 13) {   // Q4_K (144 bytes: d, dmin, 12 scale bytes, 128 code bytes) / Q5_K (176: d, dmin, 12 scale bytes, 32 qh bytes, 128 code bytes): sub-block ib = 4 par + wp
        constexpr uint32_t BB = T == 12 ? 144 : 176, QS = T == 12 ? 16 : 48;
        const uint32_t ib = 4 * par + (of.o1 - of.o0);
        I8P b = blob + bi * BB + of.o0;
        I8P q = b + QS + 32 * (ib >> 1);   // the 32 code bytes of the sub-block pair (ib >> 1): low nibbles = sub-block 2 g, high nibbles = 2 g + 1
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = i8_ldw(q + 4 * k);
        r[8] = i8_ldw(b); r[9] = i8_ldw(b + 4); r[10] = i8_ldw(b + 8); r[11] = i8_ldw(b + 12);
        if constexpr (T == 13) {
#pragma unroll
            for (int k = 0; k < 8; ++k) r[12 + k] = i8_ldw(b + 16 + 4 * k);
        }
    } else if constexpr (T == 14) {   // Q6_K (210 bytes, 2-byte aligned: ql 128, qh 64, 16 int8 scales, d): sub-block ib = 4 h + k of the 256 values (h half, k quarter)
        const uint32_t ib = 4 * par + (of.o1 - of.o0), h = ib >> 2, k4 = ib & 3;
        I8P b = blob + bi * 210 + of.o0;
        I8P ql = b + 64 * h + 32 * (k4 & 1), qh = b + 128 + 32 * h;
#pragma unroll
        for (int k = 0; k < 8; ++k) { r[k] = i8_ld32(ql + 4 * k); r[8 + k] = i8_ld32(qh + 4 * k); }
        r[16] = i8_ld16(b + 192 + 2 * ib); r[17] = i8_ld16(b + 208);
    } else if constexpr (T == 7) {   // Q5_1: four 24-byte blocks a stage: d, m, qh (4 bytes), 16 code bytes
        I8P a = blob + (96u * (uint32_t) st) + of.o4;
        r[0] = i8_ldw(a + 8); r[1] = i8_ldw(a + 12); r[2] = i8_ldw(a + 16); r[3] = i8_ldw(a + 20); r[4] = i8_ldw(a + 4); r[5] = i8_ldw(a);
    } else if constexpr (T == 23) {   // IQ4_XS: super-block bi (136 bytes), sub-blocks 4 par + wp: 16 code bytes at 8 + 16 ib, d + scales_h, scales_l
        I8P a = blob + (bi * 136 + 8 + 64 * par) + of.o4;
        r[0] = i8_ld32(a); r[1] = i8_ld32(a + 4); r[2] = i8_ld32(a + 8); r[3] = i8_ld32(a + 12);
        r[4] = i8_ld32(blob + (bi * 136) + of.o0); r[5] = i8_ld32(blob + (bi * 136 + 4) + of.o0);
    } else if constexpr (T == 29) {   // IQ1_M: super-block bi (56 bytes): 4 qs bytes at 4 ib, 2 qh bytes at 32 + 2 ib, the 8 scale bytes at 48
        r[0] = i8_ld32(blob + (bi * 56 + 16 * par) + of.o4);
        r[1] = i8_ld16(blob + (bi * 56 + 32 + 8 * par) + of.o2);
        r[2] = i8_ld32(blob + (bi * 56 + 48) + of.o0); r[3] = i8_ld32(blob + (bi * 56 + 52) + of.o0);
    } else if constexpr (T == 6) {   // Q5_0: four 22-byte blocks a stage: d, qh (4 bytes), 16 code bytes
        I8P a = blob + (88u * (uint32_t) st) + of.o4;
        r[0] = i8_ld32(a + 6); r[1] = i8_ld32(a + 10); r[2] = i8_ld32(a + 14); r[3] = i8_ld32(a + 18);
        r[4] = i8_ld32(a + 2); r[5] = i8_ld16(a);
    } else if constexpr (T == 8) {   // Q8_0: four 34-byte blocks a stage: d, 32 code bytes
        I8P a = blob + (136u * (uint32_t) st) + of.o4;
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = i8_ld32(a + 2 + 4 * k);
        r[8] = i8_ld16(a);
    } else if constexpr (T == 16 || T == 17) {
        constexpr uint32_t BB = T == 16 ? 66 : 74;
        I8P a8 = blob + (bi * BB + 32 * par) + of.o8;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld16(blob + (bi * BB) + of.o0);
        if constexpr (T == 17) r[3] = i8_ld8(blob + (bi * BB + 4 * par) + of.o1 + 66);
    } else if constexpr (T == 42) {
        I8P a8 = blob + (36u * (uint32_t) st) + of.o8;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld16(blob + (36u * (uint32_t) st) + of.o0);
    } else if constexpr (T == 22) {
        I8P a4 = blob + (bi * 82 + 16 * par) + of.o4, b1 = blob + (bi * 82 + 4 * par) + of.o1;
        r[0] = i8_ld32(a4 + 2); r[1] = i8_ld32(a4 + 34);
        r[2] = i8_ld16(blob + (bi * 82) + of.o0); r[3] = i8_ld8(b1 + 66); r[4] = i8_ld8(b1 + 74);
    } else if constexpr (T == 18) {
        I8P a8 = blob + (bi * 98 + 32 * par) + of.o8, a4 = blob + (bi * 98 + 16 * par) + of.o4;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld32(a4 + 66); r[3] = i8_ld16(blob + (bi * 98) + of.o0);
    } else if constexpr (T == 21) {
        I8P a8 = blob + (bi * 110 + 32 * par) + of.o8, a4 = blob + (bi * 110 + 16 * par) + of.o4;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld32(a4 + 74);
        r[3] = i8_ld16(blob + (bi * 110) + of.o0); r[4] = i8_ld8(blob + (bi * 110 + 4 * par) + of.o1 + 66);
        r[5] = i8_ld8(blob + (bi * 110 + 2 * par) + of.oh + 106);
    } else {   // IQ4_NL
        I8P a = blob + (72u * (uint32_t) st) + of.o4;
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = i8_ld32(a + 2 + 4 * k);
        r[4] = i8_ld16(a);
    }
}
template <int T>
__device__ __forceinline__ void i8_pack(const uint32_t (&r)[I8NR<T>], int ib, uint32_t (&w)[I8NW<T>]) {
    if constexpr (T == 12 || T == 13) {
        // get_scale_min_k4(ib) from the 12 scale bytes (r[9..11]): ib < 4: sc = s[ib] & 63, m = s[ib + 4] & 63; else sc = (s[ib + 4] & 15) | (s[ib - 4] >> 6) << 4, m = (s[ib + 4] >> 4) | (s[ib] >> 6) << 4
        auto sb = [&](int j) -> uint32_t {   // (a select, not a dynamic index into the register array)
            const int jw = j >> 2;
            return ((jw == 0 ? r[9] : jw == 1 ? r[10] : r[11]) >> (8 * (j & 3))) & 255u;
        };
        uint32_t sc, m;
        if (ib < 4) { sc = sb(ib) & 63u; m = sb(ib + 4) & 63u; }
        else { sc = (sb(ib + 4) & 15u) | ((sb(ib - 4) >> 6) << 4); m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4); }
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = r[k];
        if constexpr (T == 12) { w[8] = r[8]; w[9] = sc | (m << 8); }
        else {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[8 + k] = r[12 + k];
            w[16] = r[8]; w[17] = sc | (m << 8);
        }
    } else if constexpr (T == 14) {
#pragma unroll
        for (int k = 0; k < 16; ++k) w[k] = r[k];
        w[16] = r[16]; w[17] = r[17];
    } else if constexpr (T == 7) {
#pragma unroll
        for (int k = 0; k < 6; ++k) w[k] = r[k];
    } else if constexpr (T == 23) {
        // scale of sub-block ib: 4 low bits from scales_l[ib / 2] (nibble ib & 1) and 2 high bits from scales_h; w[4] = d | (ls << 16)
        const uint32_t ls = ((r[5] >> (4 * (ib & 1) + 8 * (ib >> 1))) & 15u) | (((r[4] >> (16 + 2 * ib)) & 3u) << 4);
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3];
        w[4] = (r[4] & 0xFFFFu) | (ls << 16);
    } else if constexpr (T == 29) {
        // the block's fp16 scale is spread over the top nibbles of its four 16-bit scale words; the 3-bit scales of the two halves of sub-block ib
        const uint32_t d16 = ((r[2] >> 12) & 0xFu) | ((r[2] >> 24) & 0xF0u) | ((r[3] >> 4) & 0xF00u) | ((r[3] >> 16) & 0xF000u);
        const uint32_t v = (((ib >> 2) ? r[3] : r[2]) >> (16 * ((ib >> 1) & 1))) >> (6 * (ib & 1));
        w[0] = r[0]; w[1] = r[1] & 0xFFFFu;
        w[2] = d16 | ((2u * (v & 7u) + 1u) << 16) | ((2u * ((v >> 3) & 7u) + 1u) << 24);
    } else if constexpr (T == 6) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3]; w[4] = r[4]; w[5] = r[5];
    } else if constexpr (T == 8) {
#pragma unroll
        for (int k = 0; k < 9; ++k) w[k] = r[k];
    } else if constexpr (T == 16 || T == 42) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2];
    } else if constexpr (T == 17) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2] | (r[3] << 16);
    } else if constexpr (T == 22) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2] | (r[3] << 16) | (r[4] << 24);
    } else if constexpr (T == 18) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3];
    } else if constexpr (T == 21) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2];
        w[3] = r[3] | (r[4] << 16) | (((r[5] >> (4 * (ib & 1))) & 15) << 24);
    } else {   // IQ4_NL
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3]; w[4] = r[4];
    }
}

// 8 nibbles through a 16-entry int8 table (4 words): the low nibbles' values in lo, the high ones' in hi
__device__ __forceinline__ void i8_table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}

// 8 grid bytes with a sign pattern applied: t = {byte mask of the 4 low values, byte mask of the 4 high values} (the +1 of a negated byte is its mask's low bit); per byte
// (g ^ 0xFF) + 1 = 256 - g = -g for a negated value (g in 1..127, so no carry), g itself otherwise
__device__ __forceinline__ void i8_signed8t(uint32_t gx, uint32_t gy, const uint2 t, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ t.x) + (t.x & 0x01010101u);
    qy = (gy ^ t.y) + (t.y & 0x01010101u);
}

// the sub-block as 8 words of 4 int8 (natural order), the integer scales of its values 0-15 (m0) and 16-31 (m1), and the float base
// scale: value = base * m * q.  sg = the sign table (shared memory) of the sign formats.
template <int T>
__device__ __forceinline__ void i8_convert(const uint32_t (&w)[I8NW<T>], const uint32_t* grid, const uint2* sg, const uint32_t (&kv)[4], uint32_t (&q)[8],
                                           int& m0, int& m1, float& base, int ib = 0, float* minv = nullptr) {
    // (the K-quants and Q5_1: ib = the sub-block's index in its 256-value super-block, minv = the float minimum of the (row, sub-block): Q4_K / Q5_K -dmin * m, Q5_1 +m)
    if constexpr (T == 12 || T == 13) {   // Q4_K / Q5_K: code = nibble (ib & 1: high), plus the 5th bit (bit ib of the qh bytes) << 4 for Q5_K
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (w[k] >> (4 * (ib & 1))) & 0x0F0F0F0Fu;
            if constexpr (T == 13) v |= ((w[8 + k] >> ib) & 0x01010101u) << 4;
            q[k] = v;
        }
        constexpr int D = T == 12 ? 8 : 16;   // the word holding d | dmin << 16 and the word holding sc | m << 8
        m0 = m1 = (int) (w[D + 1] & 255u);
        base = i8_half(w[D]);
        if (minv) *minv = -i8_half(w[D] >> 16) * (float) (w[D + 1] >> 8);
    } else if constexpr (T == 14) {   // Q6_K: (4 low bits | 2 high bits << 4) - 32; sub-block ib = 4 h + k: the low bits are the nibble (k >> 1), the high bits are bits 2 k of qh
        const int k4 = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo = (w[k] >> (4 * (k4 >> 1))) & 0x0F0F0F0Fu, hi = ((w[8 + k] >> (2 * k4)) & 0x03030303u) << 4;
            q[k] = (((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        m0 = (int) (int8_t) (w[16] & 255u);
        m1 = (int) (int8_t) ((w[16] >> 8) & 255u);
        base = i8_half(w[17]);
    } else if constexpr (T == 7) {   // Q5_1: nibble | 5th bit << 4 (the qh bits as in Q5_0), no offset; value = d q + m
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t bl = ((((w[4] >> (4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            const uint32_t bh = ((((w[4] >> (16 + 4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            q[p] = (w[p] & 0x0F0F0F0Fu) | bl;
            q[4 + p] = ((w[p] >> 4) & 0x0F0F0F0Fu) | bh;
        }
        m0 = m1 = 1;
        base = i8_half(w[5]);
        if (minv) *minv = i8_half(w[5] >> 16);
    } else if constexpr (T == 23) {   // IQ4_XS: the IQ4_NL codes, integer scale ls - 32
#pragma unroll
        for (int k = 0; k < 4; ++k) i8_table16(w[k], kv, q[k], q[4 + k]);
        m0 = m1 = (int) (w[4] >> 16) - 32;
        base = i8_half(w[4]);
    } else if constexpr (T == 29) {   // IQ1_M: 8 (g - 1 +- 1/8) = 8 g - 7 or 8 g - 9 per byte; g (0..2) is a nibble of the grid word, so 8 g + 121 (or 119) has no carry between bytes
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t n = (w[1] >> (4 * l)) & 15u;
            const uint32_t e = grid[((w[0] >> (8 * l)) & 255u) | ((n & 7u) << 8)];
            const uint32_t K = (n & 8u) ? 0x77777777u : 0x79797979u;
            q[2 * l] = (((e & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;
            q[2 * l + 1] = ((((e >> 4) & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;
        }
        m0 = (int) ((w[2] >> 16) & 255u);
        m1 = (int) (w[2] >> 24);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 6) {   // Q5_0: (nibble | 5th bit << 4) - 16 per byte, values 0-15 from the low nibbles (qh bits 4p..), 16-31 from the high ones (qh bits 16 + 4p..)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t bl = ((((w[4] >> (4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            const uint32_t bh = ((((w[4] >> (16 + 4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            q[p] = ((((w[p] & 0x0F0F0F0Fu) | bl) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
            q[4 + p] = (((((w[p] >> 4) & 0x0F0F0F0Fu) | bh) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        m0 = m1 = 1;
        base = i8_half(w[5]);
    } else if constexpr (T == 8) {   // Q8_0: the code bytes as they are
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        m0 = m1 = 1;
        base = i8_half(w[8]);
    } else if constexpr (T == 16) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
            i8_signed8t(e.x, e.y, sg[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
        }
        m0 = m1 = (int) ((w[1] >> 27) | 1);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 17) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
            i8_signed8t(e.x, e.y, sg[c >> 9], q[2 * l], q[2 * l + 1]);
        }
        const uint32_t sc = w[2] >> 16;
        m0 = (int) (2 * (sc & 15) + 1);
        m1 = (int) (2 * ((sc >> 4) & 15) + 1);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 22) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            i8_signed8t(e.x, e.y, sg[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
        }
        const uint32_t sc = w[2] >> 24;
        m0 = (int) (2 * (sc & 15) + 1);
        m1 = (int) (2 * (sc >> 4) + 1);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 18) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            i8_signed8t(grid[i0], grid[i1], sg[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
        }
        m0 = m1 = (int) (2 * (w[2] >> 28) + 1);
        base = i8_half(w[3]) * 0.25f;
    } else if constexpr (T == 21) {
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            i8_signed8t(grid[i0 | ((qh << (8 - 2 * l)) & 256)], grid[i1 | ((qh << (7 - 2 * l)) & 256)], sg[(w[2] >> (8 * l)) & 255], q[2 * l],
                        q[2 * l + 1]);
        }
        m0 = m1 = (int) (1 + 2 * (w[3] >> 24));
        base = i8_half(w[3]);
    } else if constexpr (T == 20) {
#pragma unroll
        for (int k = 0; k < 4; ++k) i8_table16(w[k], kv, q[k], q[4 + k]);
        m0 = m1 = 1;
        base = i8_half(w[4]);
    } else {   // Q2_0: code - 1 through the byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        m0 = m1 = 1;
        base = i8_half(w[2]);
    }
}

template <int T>
__device__ __forceinline__ const uint32_t* i8_grid_src() {
    if constexpr (T == 16) return (const uint32_t*) iq2xxs_grid;
    else if constexpr (T == 17) return (const uint32_t*) iq2xs_grid;
    else if constexpr (T == 22) return (const uint32_t*) iq2s_grid;
    else if constexpr (T == 18) return (const uint32_t*) iq3xxs_grid;
    else if constexpr (T == 21) return (const uint32_t*) iq3s_grid;
    else if constexpr (T == 29) return (const uint32_t*) iq1s_grid_gpu;   // 2048 words: 8 values of 2 bits' worth in nibbles, as the other IQ1_M kernels read it
    else return nullptr;
}

// shared memory of an instance, in dwords: grid | sign table | stage weights x2 | stage activations x2 | scale records x2 |
// activation scales x2 | source rows
// GG (TUNE-0216, Volta): the codebook grid is read from global memory (L1-cached) instead of being staged in shared memory, so that a tile of a big-grid format
// (IQ2_S 8 KB, IQ2_XS 4 KB, IQ1_M 8 KB) fits two blocks into a Volta multiprocessor's 96 KB.  The same grid words are read: the output is bit-identical.
__host__ __device__ constexpr bool i8_gg_type(int t) { return i8_grid_words(t) > 512; }
template <int T, int TM, bool GG = false>
struct I8Smem {
    static constexpr int BM = 16 * TM;
    static constexpr int GW = GG ? 0 : (i8_grid_words(T) + 3) / 4 * 4;
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    static constexpr int SZ_W = 64 * I8_LD, SZ_A = BM * I8_LD, SZ_R = 64 * I8_RS, SZ_D = BM * 4, SZ_S = i8_min_type(T) ? BM * 4 : 0;   // SZ_S: the activation sums of the minimum formats
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + 2 * SZ_W, o_r = o_a + 2 * SZ_A, o_d = o_r + 2 * SZ_R, o_s = o_d + 2 * SZ_D, o_src = o_s + 2 * SZ_S,
                         total = (o_s + 2 * SZ_S + 3) / 4 * 4;   // (the source rows s_src: in the pad words of s_r, see i8_kernel)
    static constexpr size_t bytes = (size_t) total * 4;
};

// The smallest tile (TM 2) of every covered format fits 48 KB of shared memory per block, the limit of Pascal cards (49,152 bytes on the P100: no opt-in above
// it).  A format whose decode tables grow past it fails the build here, not on a card nobody has at hand.
constexpr size_t I8_SMEM_48K = 48 * 1024;
static_assert(I8Smem<16, 2>::bytes <= I8_SMEM_48K && I8Smem<17, 2>::bytes <= I8_SMEM_48K && I8Smem<18, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<21, 2>::bytes <= I8_SMEM_48K && I8Smem<22, 2>::bytes <= I8_SMEM_48K && I8Smem<23, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<29, 2>::bytes <= I8_SMEM_48K && I8Smem<20, 2>::bytes <= I8_SMEM_48K && I8Smem<42, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<6, 2>::bytes <= I8_SMEM_48K && I8Smem<8, 2>::bytes <= I8_SMEM_48K && I8Smem<12, 2>::bytes <= I8_SMEM_48K && I8Smem<13, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<14, 2>::bytes <= I8_SMEM_48K && I8Smem<7, 2>::bytes <= I8_SMEM_48K,
              "the TM 2 tile of a covered format must fit 48 KB of shared memory per block");

#include "i8_expert_kernels.cuh"

#if !defined(__HIPCC__)
#include "i8h_volta.cuh"   // TUNE-0216: the Volta tensor-core form (tile code 5)
#endif

// ---------------------------------------------------------------- host side
struct I8Args {
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *tile_off, *ent_tok, *ent_dst;
    const block_q8_1* x;
    block_q8_1* hq;
    float* out;
    NativeExpertLayout L;
    int64_t tiles_ub;
    int bisect;
    bool n8 = false;     // tile codes 2-4: 8-entry slices with two weight rows per thread (see i8_kernel, NR)
    bool gg = false;     // tile codes 2-4, a big-grid format (i8_gg_type): the grid read from global memory (see I8Smem, GG; Volta)
};

// what the last native_expert_i8 call asked its two launches for (the tile code, the dynamic shared memory in bytes passed as the launch's third argument, and
// the launch's own status, read without clearing it): native_expert_i8_last_launch, printed by the bench
struct I8LastLaunch {
    int tile = 0, gu_err = 0, down_err = 0;
    size_t gu_bytes = 0, down_bytes = 0;
};
std::mutex g_i8_last_mu;
I8LastLaunch g_i8_last;
void i8_note_launch(bool gu, int tile, size_t bytes) {
    const int e = (int) cudaPeekAtLastError();
    std::lock_guard<std::mutex> lk(g_i8_last_mu);
    g_i8_last.tile = tile;
    if (gu) { g_i8_last.gu_bytes = bytes; g_i8_last.gu_err = e; }
    else { g_i8_last.down_bytes = bytes; g_i8_last.down_err = e; }
}

template <int T, bool GU, int TM, bool GG>
void i8_launch_tm_g(const I8Args& a, cudaStream_t s) {
    constexpr size_t smem = I8Smem<T, TM, GG>::bytes;
#if !defined(__HIPCC__)
    if (smem > 48 * 1024) {
        const cudaError_t ae = a.n8
            ? cudaFuncSetAttribute(i8_kernel<T, GU, TM, true, GG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem)
            : cudaFuncSetAttribute(i8_kernel<T, GU, TM, false, GG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (ae != cudaSuccess) (void) cudaGetLastError();
    }
#endif
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 32 : a.L.n_embd / 64));
    if (a.n8) {   // 8-entry slices (i8_n8_takes)
        if constexpr (GU)
            i8_kernel<T, true, TM, true, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
        else
            i8_kernel<T, false, TM, true, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    } else {
        if constexpr (GU)
            i8_kernel<T, true, TM, false, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
        else
            i8_kernel<T, false, TM, false, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    }
    i8_note_launch(GU, TM, smem);
}
template <int T, bool GU, int TM>
void i8_launch_tm(const I8Args& a, cudaStream_t s) {
    if constexpr (i8_gg_type(T)) {
        if (a.gg) { i8_launch_tm_g<T, GU, TM, true>(a, s); return; }
    }
    i8_launch_tm_g<T, GU, TM, false>(a, s);
}
template <int T, bool GU>
void i8b_launch(const I8Args& a, cudaStream_t s) {
    constexpr size_t smem = I8BSmem<T>::bytes;
#if !defined(__HIPCC__)
    if (smem > 48 * 1024 && cudaFuncSetAttribute(i8b_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) (void) cudaGetLastError();
#endif
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 64 : a.L.n_embd / 128));
    if constexpr (GU)
        i8b_kernel<T, true><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
    else
        i8b_kernel<T, false><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    i8_note_launch(GU, 8, smem);
}
// shared memory of the instances of a gate/up and a down type for tile code tm (2, 3, 4: rows of 16 entries; 8: variant B), and the device's limit per block
template <int T>
size_t i8_sm(int tm, bool gg = false) {
#if !defined(__HIPCC__)
    if (tm == 5) return I8HSmem<T>::bytes;
#endif
    if (gg && i8_gg_type(T) && tm != 8) return tm <= 2 ? I8Smem<T, 2, true>::bytes : tm == 3 ? I8Smem<T, 3, true>::bytes : I8Smem<T, 4, true>::bytes;
    return tm == 8 ? I8BSmem<T>::bytes : tm <= 2 ? I8Smem<T, 2>::bytes : tm == 3 ? I8Smem<T, 3>::bytes : I8Smem<T, 4>::bytes;
}
size_t i8_smem_bytes(int gu, int dt, int tm, bool gg = false) {
    const size_t a = gu == 16 ? i8_sm<16>(tm, gg) : gu == 17 ? i8_sm<17>(tm, gg) : gu == 18 ? i8_sm<18>(tm, gg) : gu == 21 ? i8_sm<21>(tm, gg) : gu == 23 ? i8_sm<23>(tm, gg) :
                     gu == 29 ? i8_sm<29>(tm, gg) : gu == 42 ? i8_sm<42>(tm, gg) : gu == 12 ? i8_sm<12>(tm, gg) : gu == 13 ? i8_sm<13>(tm, gg) : gu == 14 ? i8_sm<14>(tm, gg) :
                     gu == 8 ? i8_sm<8>(tm, gg) : i8_sm<22>(tm, gg);
    const size_t b = dt == 20 ? i8_sm<20>(tm, gg) : dt == 6 ? i8_sm<6>(tm, gg) : dt == 8 ? i8_sm<8>(tm, gg) : dt == 7 ? i8_sm<7>(tm, gg) : dt == 13 ? i8_sm<13>(tm, gg) :
                     dt == 14 ? i8_sm<14>(tm, gg) : dt == 16 ? i8_sm<16>(tm, gg) : dt == 17 ? i8_sm<17>(tm, gg) : dt == 18 ? i8_sm<18>(tm, gg) :
                     dt == 21 ? i8_sm<21>(tm, gg) : dt == 22 ? i8_sm<22>(tm, gg) : dt == 23 ? i8_sm<23>(tm, gg) : i8_sm<42>(tm, gg);
    return a > b ? a : b;
}
int i8_env_int(const char* name, int dflt);
#if !defined(__HIPCC__)
// Diagnostic only (native_expert_i8_probe_launch, used by native_i8_parity): does a launch of an empty kernel with this much dynamic shared memory run?  The
// attribute call is made first and its refusal ignored (the launch decides, as in the real launch path); every failed attempt is read and cleared at once and an
// accepted launch is waited for, so the probe leaves the context clean.  Nothing in the engine's path calls it.
__global__ void __launch_bounds__(1) i8_smem_probe_kernel() {
    extern __shared__ uint4 i8_probe_dyn[];
    if (threadIdx.x == 0xFFFFu) i8_probe_dyn[0] = make_uint4(0, 0, 0, 0);
}
bool i8_smem_launches(size_t bytes) {
    cudaGetLastError();
    if (bytes > 48 * 1024 && cudaFuncSetAttribute(i8_smem_probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) cudaGetLastError();
    i8_smem_probe_kernel<<<1, 1, bytes>>>();
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}
#endif
size_t i8_smem_limit() {
    static std::atomic<size_t> smem_optin_cache[64];
    int dev = 0;
#if defined(__HIPCC__)
    size_t lim = 64 * 1024;   // RX 7800 XT (gfx1101): 64 KiB LDS per CU
#else
    size_t lim = 48 * 1024;
#endif
    if (cudaGetDevice(&dev) == cudaSuccess) {
        if (dev >= 0 && dev < 64) {
            size_t cached = smem_optin_cache[dev].load(std::memory_order_relaxed);
            if (cached != 0) {
                lim = cached;
            } else {
                int v = 0;
                if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && v > 0) lim = (size_t) v;
                else (void) cudaGetLastError();
                smem_optin_cache[dev].store(lim, std::memory_order_relaxed);
            }
        } else {
            int v = 0;
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && v > 0) lim = (size_t) v;
            else (void) cudaGetLastError();
        }
    }
    const int o = i8_env_int("STRATA_I8_SMEM_LIMIT", 0);   // research / the parity test: pretend a smaller device (must remain dynamic)
    return o > 0 && (size_t) o < lim ? (size_t) o : lim;
}
#if !defined(__HIPCC__)
template <int T, bool GU>
void i8h_launch(const I8Args& a, cudaStream_t s) {
    constexpr size_t smem = I8HSmem<T>::bytes;
    if (smem > 48 * 1024) cudaFuncSetAttribute(i8h_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 32 : a.L.n_embd / 64));
    if constexpr (GU)
        i8h_kernel<T, true><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L);
    else
        i8h_kernel<T, false><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L);
    i8_note_launch(GU, 5, smem);
}
#endif
template <int T, bool GU>
void i8_launch(int tm, const I8Args& a, cudaStream_t s) {
#if !defined(__HIPCC__)
    if constexpr (i8h_type(T)) {
        if (tm == 5) { i8h_launch<T, GU>(a, s); return; }   // the Volta tensor-core form (native_expert_i8 takes tile 5 only on a compute capability 7.0 card)
    }
#endif
    if constexpr (i8_tile8_type(T)) {
        if (tm == 8) { i8b_launch<T, GU>(a, s); return; }
    }
    if (tm <= 2) i8_launch_tm<T, GU, 2>(a, s);
    else if (tm == 3) i8_launch_tm<T, GU, 3>(a, s);
    else i8_launch_tm<T, GU, 4>(a, s);
}

int i8_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return dflt;
    return parsed > INT32_MAX ? INT32_MAX : (parsed < INT32_MIN ? INT32_MIN : static_cast<int>(parsed));
}
