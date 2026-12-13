// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: EXPDEC & q8_1 quantize kernels).
namespace {

// ---------------------------------------------------------------- EXPDEC (STRATA_EXPDEC=1): the group's activations
// in shared memory, R rows per lane
//
// native_gu_multi_kernel / native_down_multi_kernel decode each weight part once and apply it to every entry of the
// group, but the gate/up apply re-reads the entry's q8_1 block from global memory with 9 scattered 4-byte loads
// (36-byte blocks: a warp's load touches 32 sectors), so an entry costs about 60% of a whole expert (nsys, 2080 Ti,
// L02 at 131k: ~2.6 us per expert and ~1.6 us per entry and layer) although it reads nothing from DRAM.  Here a
// block stages its group's entries (ED_NC at a time, as the default) in shared memory laid out so that a call's
// words are two 16-byte loads (gate/up, Q2_0 down: the block's two halves in separate planes, conflict-free) or two
// 8-byte loads (IQ4_NL down), the fp16 block scale already a float; every lane computes R rows at once, so the
// activation words are loaded once per R rows; the IQ3_XXS / IQ3_S codebooks are staged too (IQ2_* already were),
// and a block takes `rb` rows (auto: the most that keep ~STRATA_EXPDEC_MINBLK blocks in flight) instead of 16.
// Each (row, entry) sum is the default kernel's sum tree (row_dot_80_sub16 / row_dot_40_sub8 / row_dot_20_sub16: the
// same lane does the same calls in the same order with the same operations, `apply_u` = `apply` on the block's
// words), so the output is bitwise the same (expdec_bench checks it; docs/EXPERTDEC.md).
#ifndef STRATA_EXPDEC_MINB
#define STRATA_EXPDEC_MINB 4   // gate/up __launch_bounds__ min blocks per SM by default (STRATA_EXPDEC_MINB at runtime): 4 = up to 64
                               // registers, as the default kernels (bench: equal on the 2080 Ti, 0.87-0.95 on the 3060); 2 = up to 128
#endif
constexpr int ED_NC = GRP_NC;   // entries staged at once
constexpr int ED_XB = 80;       // q8_1 blocks of a gate/up row (n_embd 2560)
constexpr int ED_HB = 20;       // q8_1 blocks of a down row (n_ff 640)

// WGP-safe LDS-only barrier for gfx1101 (lgkmcnt(0) + s_barrier).
__device__ __forceinline__ void expdec_sync_lds() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    iq_sync_lds();
#endif
}

// the codebook of a gate/up format in shared memory: 128-bit vectorized staging on gfx1101 (every thread of the block; sync after)
template<int TG> struct EdGrid;
template<> struct EdGrid<16> { static constexpr int words = 512;
    __device__ static void copy(uint32_t* s, int tid) { stage_u32_vec128(s, iq2xxs_grid, 512, tid, 256); } };
template<> struct EdGrid<17> { static constexpr int words = 1024;
    __device__ static void copy(uint32_t* s, int tid) { stage_u32_vec128(s, iq2xs_grid, 1024, tid, 256); } };
template<> struct EdGrid<22> { static constexpr int words = 2048;
    __device__ static void copy(uint32_t* s, int tid) { stage_u32_vec128(s, iq2s_grid, 2048, tid, 256); } };
#if STRATA_IQ3_SWAR_NEG
// (IQ3_XXS / IQ3_S: codebook words only; Split<18/21> use SWAR negation)
template<> struct EdGrid<18> { static constexpr int words = 256;
    __device__ static void copy(uint32_t* s, int tid) { stage_u32_vec128(s, iq3xxs_grid, 256, tid, 256); } };
template<> struct EdGrid<21> { static constexpr int words = 512;
    __device__ static void copy(uint32_t* s, int tid) { stage_u32_vec128(s, iq3s_grid, 512, tid, 256); } };
#else
// (IQ3_XXS / IQ3_S: the codebook and, behind it, the sign-mask tables Split<TG>::load<true> reads - stage_iq_grid's layout)
template<> struct EdGrid<18> { static constexpr int words = 512;
    __device__ static void copy(uint32_t* s, int tid) {
        stage_u32_vec128(s, iq3xxs_grid, 256, tid, 256);
        stage_iq3xxs_masks(s, tid, 256);
    } };
template<> struct EdGrid<21> { static constexpr int words = 1024;
    __device__ static void copy(uint32_t* s, int tid) {
        stage_u32_vec128(s, iq3s_grid, 512, tid, 256);
        stage_iq3s_masks(s, tid, 256);
    } };
#endif

// One entry's q8_1 row (XB blocks of 36 bytes, 4-byte aligned) into shared memory as entry c: the 8 words of block k
// in planes (HALVES: s_u[(2 c + h) XB + k] = words 4h..4h+3, two 16-byte loads per call, conflict-free over 16
// consecutive k; else s_u[(c XB + k) 2 + h], the block's 32 bytes together, for the IQ4_NL pairs) and the fp16 scale
// as s_ds[c XB + k] = __low2float(ds), the value `apply` computes.  All 256 threads.
template<int XB, bool HALVES>
__device__ __forceinline__ void ed_stage_entry(int4* __restrict__ s_u, float* __restrict__ s_ds, int c,
                                               const block_q8_1* __restrict__ src, int tid) {
    static_assert(XB <= 128, "XB must fit in 128 thread-pairs");
    const int* w32 = (const int*) src;
    const int k = tid >> 1, h = tid & 1;
    if (k < XB) {
        const int* p = w32 + k * 9 + 1 + 4 * h;
        const int4 v = make_int4(p[0], p[1], p[2], p[3]);
        if constexpr (HALVES) s_u[(c * 2 + h) * XB + k] = v;
        else s_u[(c * XB + k) * 2 + h] = v;
    }
    if (tid < XB) {
        const int v = w32[tid * 9];
        const half2 h2 = *reinterpret_cast<const half2*>(&v);
        s_ds[c * XB + tid] = __low2float(h2);
    }
}
template<int XB>
__device__ __forceinline__ void ed_load_u(const int4* __restrict__ s_u, int c, int k, int (&u)[8]) {
    const int4 a = s_u[(c * 2 + 0) * XB + k], b = s_u[(c * 2 + 1) * XB + k];
    u[0] = a.x; u[1] = a.y; u[2] = a.z; u[3] = a.w;
    u[4] = b.x; u[5] = b.y; u[6] = b.z; u[7] = b.w;
}

// R gate/up rows against the NC staged entries, lane t of a 16-lane sub-warp: row_dot_80_sub16's tree (calls t,
// t+32, t+64 into s; t+16, t+48 into s16; s = __fadd_rn(s, s16); xor 8-4-2-1), every call's weight part decoded once
// per row and the entry's block loaded once per NC x R products.
template<int TG, int R, int NC>
__device__ __forceinline__ void ed_gu_rows(const uint8_t* const* wr, const int4* __restrict__ s_u,
                                           const float* __restrict__ s_ds, const uint32_t* __restrict__ s_grid, int t,
                                           float (&s)[R][NC]) {
    using F = Fmt<TG>;
    using S = Split<TG>;
    float s16[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) { s[r][c] = 0.0f; s16[r][c] = 0.0f; }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int k = t + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::template load<true>(wr[r], kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_XB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_XB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += S::apply_u(w[r], u, d8);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = t + 16 + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::template load<true>(wr[r], kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_XB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_XB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s16[r][c] += S::apply_u(w[r], u, d8);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[r][c] = __fadd_rn(s[r][c], s16[r][c]);
            s[r][c] = iq_dpp_sum_f32<8>(s[r][c]);
        }
}

// gate/up: 16 sub-warps of 16 lanes, R rows each = 16 R rows per pass, `rb` rows per block (a multiple of 16 R; 2 n_ff
// is one too, so a pass is whole or absent for the entire block).  Group stride as native_gu_multi_kernel.
template<int TG, int R, int MINB>
#if defined(__HIPCC__)
// Cap minBlocksPerCU at 4 (4 * 256 = 1024 threads/CU max on RDNA3 gfx1101) to prevent artificial VGPR spilling.
__global__ void __launch_bounds__(256, (MINB > 4 ? 4 : MINB)) expdec_gu_kernel(
#else
__global__ void __launch_bounds__(256, MINB) expdec_gu_kernel(
#endif
                                                                            const unsigned long long* __restrict__ grp_ptr,
                                                                            const int32_t* __restrict__ grp_start,
                                                                            const int32_t* __restrict__ n_groups,
                                                                            const int32_t* __restrict__ ent_tok,
                                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                                            float* __restrict__ gate, float* __restrict__ up, int rb) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16(int4, s_u, ED_NC * 2 * ED_XB);
    __shared__ float s_ds[ED_NC * ED_XB];
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, EdGrid<TG>::words);
    const int tid = threadIdx.x;
    EdGrid<TG>::copy(s_grid_buf, tid);   // visible after the staging's iq_sync_lds
    const int sw = tid >> 4, t = tid & 15;
    const int nrow = 2 * (int) L.n_ff, n_ff = (int) L.n_ff;
    const int row_base = blockIdx.x * rb;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += ED_NC) {
            const int n = min(ED_NC, e1 - e);
            if (g > (int) blockIdx.y || e > e0) expdec_sync_lds();
            for (int c = 0; c < n; ++c) ed_stage_entry<ED_XB, true>(s_u, s_ds, c, xq + (size_t) ent_tok[e + c] * ED_XB, tid);
            expdec_sync_lds();
            for (int p = 0; p * 16 * R < rb; ++p) {
                const int row0 = row_base + p * 16 * R + sw * R;
                if (row0 >= nrow) break;   // uniform over the block
                const bool is_up = row0 >= n_ff;
                const int r0 = is_up ? row0 - n_ff : row0;
                const uint8_t* wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wr[r] = blob + (is_up ? L.up_off : 0) + (size_t) (r0 + r) * L.gu_row;
                float* dst = is_up ? up : gate;
                auto run = [&](auto nc) {
                    constexpr int NC = decltype(nc)::value;
                    float s[R][NC];
                    ed_gu_rows<TG, R, NC>(wr, s_u, s_ds, s_grid_buf, t, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (t == c)
#pragma unroll
                            for (int r = 0; r < R; ++r) dst[(size_t) (e + c) * n_ff + r0 + r] = s[r][c];
                };
                switch (n) {
                    case 1: run(std::integral_constant<int, 1>{}); break;
                    case 2: run(std::integral_constant<int, 2>{}); break;
                    case 3: run(std::integral_constant<int, 3>{}); break;
                    default: run(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

// R IQ4_NL down rows, lane t of an 8-lane sub-warp: row_dot_40_sub8's tree.  s_p: the block's 8 words together
// (ed_stage_entry<ED_HB, false>), read as the int2 pairs (iqs, iqs + 1) and (iqs + 4, iqs + 5).
template<int R, int NC>
__device__ __forceinline__ void ed_d20_rows(const uint8_t* const* wr, const int2* __restrict__ s_p,
                                            const float* __restrict__ s_ds, int t, float (&s)[R][NC]) {
    using F = Fmt<20>;
    using S = Split<20>;
    auto term = [&](int k, int r, int c, const typename S::W& w) -> float {
        const int kbx = k / F::ipb, par = k & 1;
        const int2 p0 = s_p[(c * ED_HB + kbx) * 4 + par], p1 = s_p[(c * ED_HB + kbx) * 4 + 2 + par];
        return S::apply_u(w, p0, p1, s_ds[c * ED_HB + kbx]);
    };
    auto loadw = [&](int k, typename S::W (&w)[R]) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
    };
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {   // k = t, t + 32
        const int k = t + 32 * j;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += term(k, r, c, w[r]);
    }
    {
        const int k = t + 16;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s16 = 0.0f;
                s16 += term(k, r, c, w[r]);
                s[r][c] = __fadd_rn(s[r][c], s16);
            }
    }
    float s8[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s8[r][c] = 0.0f;
    {
        const int k = t + 8;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) s8[r][c] += term(k, r, c, w[r]);
    }
    {
        const int k = t + 24;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s24 = 0.0f;
                s24 += term(k, r, c, w[r]);
                s[r][c] = __fadd_rn(s[r][c], __fadd_rn(s8[r][c], s24));
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
            s[r][c] = iq_dpp_sum_f32<4>(s[r][c]);
}

// R Q2_0 down rows, lane t of a 16-lane sub-warp: row_dot_20_sub16's tree (call t; call t + 16 for t < 4 into s16).
template<int R, int NC>
__device__ __forceinline__ void ed_d42_rows(const uint8_t* const* wr, const int4* __restrict__ s_u,
                                            const float* __restrict__ s_ds, int t, float (&s)[R][NC]) {
    using F = Fmt<42>;
    using S = Split<42>;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_HB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_HB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) { s[r][c] = 0.0f; s[r][c] += S::apply_u(w[r], u, d8); }
        }
    }
    float s16[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s16[r][c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_HB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_HB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s16[r][c] += S::apply_u(w[r], u, d8);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[r][c] = __fadd_rn(s[r][c], s16[r][c]);
            s[r][c] = iq_dpp_sum_f32<8>(s[r][c]);
        }
}

// down (IQ4_NL: 32 sub-warps of 8 lanes; Q2_0: 16 of 16), R rows per lane, `rb` rows per block (a multiple of the
// rows per pass; n_embd too).  The entries' h rows are contiguous in hq (entry e at e * ED_HB).
template<int TD, int R>
#if defined(__HIPCC__)
__global__ void __launch_bounds__(256, (STRATA_EXPDEC_MINB > 4 ? 4 : STRATA_EXPDEC_MINB)) expdec_down_kernel(
#else
__global__ void __launch_bounds__(256, STRATA_EXPDEC_MINB) expdec_down_kernel(
#endif
const unsigned long long* __restrict__ grp_ptr,
                                                                              const int32_t* __restrict__ grp_start,
                                                                              const int32_t* __restrict__ n_groups,
                                                                              const int32_t* __restrict__ ent_dst,
                                                                              const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                              float* __restrict__ out, int rb) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    constexpr int LANES = TD == 20 ? 8 : 16;
    constexpr int RPP = (256 / LANES) * R;   // rows per pass
    STRATA_SHARED_ALIGN16(int4, s_u, ED_NC * 2 * ED_HB);
    __shared__ float s_ds[ED_NC * ED_HB];
    const int tid = threadIdx.x;
    const int sw = tid / LANES, t = tid % LANES;
    const int nrow = (int) L.n_embd;
    const int row_base = blockIdx.x * rb;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g] + L.down_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += ED_NC) {
            const int n = min(ED_NC, e1 - e);
            if (g > (int) blockIdx.y || e > e0) expdec_sync_lds();
            for (int c = 0; c < n; ++c) ed_stage_entry<ED_HB, TD == 42>(s_u, s_ds, c, hq + (size_t) (e + c) * ED_HB, tid);
            expdec_sync_lds();
            for (int p = 0; p * RPP < rb; ++p) {
                const int row0 = row_base + p * RPP + sw * R;
                if (row0 >= nrow) break;   // uniform over the block
                const uint8_t* wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wr[r] = blob + (size_t) (row0 + r) * L.d_row;
                auto run = [&](auto nc) {
                    constexpr int NC = decltype(nc)::value;
                    float s[R][NC];
                    if constexpr (TD == 20) ed_d20_rows<R, NC>(wr, (const int2*) s_u, s_ds, t, s);
                    else ed_d42_rows<R, NC>(wr, s_u, s_ds, t, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (t == c) {
                            const size_t o = (size_t) ent_dst[e + c] * L.n_embd + row0;
#pragma unroll
                            for (int r = 0; r < R; ++r) out[o + r] = s[r][c];
                        }
                };
                switch (n) {
                    case 1: run(std::integral_constant<int, 1>{}); break;
                    case 2: run(std::integral_constant<int, 2>{}); break;
                    case 3: run(std::integral_constant<int, 3>{}); break;
                    default: run(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

// STRATA_SM86_DOWN_WS: zero-spill (REG:64, STACK:0, 2,880 B smem) IQ4_NL down kernel for sm_86.
// Eliminates native_down_multi_kernel<20>'s 64-byte stack spill by staging up to ED_NC=4 q8_1 hidden rows
// (n_ff = 640 -> ED_HB = 20 blocks) in shared memory and running 32 sub-warps of 8 lanes via ed_d20_rows<1, NC>.
// Bit-exact with native_down_multi_kernel<20> (same dp4a order and reduction tree).
__global__ void __launch_bounds__(256, 4) sm86_down_iq4nl_clean_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                       const int32_t* __restrict__ grp_start,
                                                                       const int32_t* __restrict__ n_groups,
                                                                       const int32_t* __restrict__ ent_dst,
                                                                       const block_q8_1* __restrict__ hq,
                                                                       NativeExpertLayout L, float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16(int4, s_u, ED_NC * 2 * ED_HB);
    __shared__ float s_ds[ED_NC * ED_HB];
    const int tid = threadIdx.x;
    const int r = (int) blockIdx.x * 32 + (tid >> 3);
    const int t = tid & 7;
    const bool valid_r = r < (int) L.n_embd;
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    const int2* s_p = reinterpret_cast<const int2*>(s_u);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        const float sd = L.tail_off ? ((const float*) (blob + L.tail_off))[2] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += ED_NC) {
            const int n = min(ED_NC, e1 - e);
            if (g > (int) blockIdx.y || e > e0) expdec_sync_lds();
            for (int c = 0; c < n; ++c)
                ed_stage_entry<ED_HB, false>(s_u, s_ds, c, hq + (size_t) (e + c) * ED_HB, tid);
            expdec_sync_lds();
            if (valid_r) {
                const uint8_t* wr1[1] = { wr };
                auto exec = [&](auto nc) {
                    constexpr int NC = decltype(nc)::value;
                    float s[1][NC];
                    ed_d20_rows<1, NC>(wr1, s_p, s_ds, t, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = L.tail_off ? s[0][c] * sd : s[0][c];
                };
                switch (n) {
                    case 1: exec(std::integral_constant<int, 1>{}); break;
                    case 2: exec(std::integral_constant<int, 2>{}); break;
                    case 3: exec(std::integral_constant<int, 3>{}); break;
                    default: exec(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
// value i of a q8_1 row set (the warp holds block i / 32, lane = i % 32)
__device__ __forceinline__ void q8_1_store(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
    amax = iq_dpp_max_f32<16>(amax);
    sum = iq_dpp_sum_f32<16>(sum);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}

#if defined(__HIPCC__)
__global__ void __launch_bounds__(256, 4) quantize_q8_1_kernel(
#else
__global__ void __launch_bounds__(256) quantize_q8_1_kernel(
#endif
const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    q8_1_store(x[i], y, i);
}

// swiglu_entries_kernel and quantize_q8_1_kernel in one pass, over the call's own entries only:
// [grp_start[0], grp_start[*n_groups]) (a call's entries are contiguous; the verify window's PCIe call starts after
// its VRAM call) instead of all cap_entries twice - nothing reads the others: the down kernel reads its groups'.
// n_ff is a multiple of 32, so a warp is one q8_1 block and the bounds are warp-uniform.  The values are the two
// kernels': the SwiGLU product is rounded on its own - it must not contract into the first add of q8_1_store's block
// sum, as it could not when it went through memory (CUDA: __fmul_rn; HIP's __fmul_rn is a plain product, so there
// the product is written here under contract(off)) - then q8_1_store unchanged: the same blocks, bit for bit.
#if defined(__HIPCC__)
__global__ void __launch_bounds__(256, 4) swiglu_q8_1_entries_kernel(
#else
__global__ void __launch_bounds__(256) swiglu_q8_1_entries_kernel(
#endif
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ up,
                                                                     const int32_t* __restrict__ grp_start,
                                                                     const int32_t* __restrict__ n_groups, int n_ff,
                                                                     block_q8_1* __restrict__ hq) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i];
#if defined(__HIPCC__)
        const float h = (g / (1.0f + __expf(-g))) * up[i];
#else
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
#endif
        q8_1_store(h, hq, i);
    }
}

// 147-verify (STRATA_GU_SWIGLU=1): native_gu_multi_kernel's 16-lane gate and up rows, SwiGLU and the q8_1 blocks in ONE
// launch.  A block owns 32 consecutive hidden columns r of a group: its 32 sub-warps each compute gate row r and up row
// r (the same row_dot_80_sub16 calls, entries GRP_NC at a time, the same NVFP4 tail scale), so the product
// h = silu(gate) * up is formed in the block and warp k quantizes entry k's 32 values with q8_1_store - the q8_1 block
// of those columns.  Every value is the separate kernels': the dots are the same calls, gate and up are the same floats
// (written to memory before), the product is rounded on its own as in swiglu_q8_1_entries_kernel, and q8_1_store is the
// same.  It saves the gate/up round trip through memory and one launch per layer.
template<int TG, bool STAGE_GRID, int XB = 80>
#if defined(__HIPCC__)
__global__ void __launch_bounds__(512, 2) native_gu_swiglu_kernel(
#else
__global__ void __launch_bounds__(512) native_gu_swiglu_kernel(
#endif
                                                                  const unsigned long long* __restrict__ grp_ptr,
                                                                  const int32_t* __restrict__ grp_start,
                                                                  const int32_t* __restrict__ n_groups,
                                                                  const int32_t* __restrict__ ent_tok,
                                                                  const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                                  block_q8_1* __restrict__ hq) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 512);
#if defined(__HIPCC__)
    __shared__ float sh[GRP_NC][33];  // +1 bank-conflict-free LDS padding (32 banks on RDNA3)
#else
    __shared__ float sh[GRP_NC][32];
#endif
    const int sw = threadIdx.x >> 4, t = threadIdx.x & 15, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 32 + sw;                       // the hidden column (gate row r, up row r)
    const size_t g_off = (size_t) r * L.gu_row, u_off = L.up_off + (size_t) r * L.gu_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float sg = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;   // NVFP4: s_gate / s_up
        const float su = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            float gv[GRP_NC], uv[GRP_NC];
            auto call_dot2 = [&](auto ntc, const auto& off) {
                constexpr int NTC = decltype(ntc)::value;
                float a[NTC], b[NTC];
                if constexpr (XB == 80)
                    row_dot2_80_sub16<TG, NTC, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off, NTC, t, a, b, s_grid);
                else
                    row_dot2_64_sub16<TG, NTC, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off, NTC, t, a, b, s_grid);
#pragma unroll
                for (int c = 0; c < NTC; ++c) { gv[c] = a[c]; uv[c] = b[c]; }
            };
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * XB };
                call_dot2(std::integral_constant<int, 1>{}, off1);
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * XB, ent_tok[e + 1] * XB };
                call_dot2(std::integral_constant<int, 2>{}, off2);
            } else if (n == 3) {
                const int off3[3] = { ent_tok[e] * XB, ent_tok[e + 1] * XB, ent_tok[e + 2] * XB };
                call_dot2(std::integral_constant<int, 3>{}, off3);
            } else {
                const int off4[4] = { ent_tok[e] * XB, ent_tok[e + 1] * XB, ent_tok[e + 2] * XB, ent_tok[e + 3] * XB };
                call_dot2(std::integral_constant<int, 4>{}, off4);
            }
            // sub-lane c holds entry c's sums (as the separate kernel's store): h of column r, entry c
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) {
                if (c < n && t == c) {
                    const float gg = gv[c] * sg, uu = uv[c] * su;
#if defined(__HIPCC__)
                    sh[c][sw] = (gg / (1.0f + __expf(-gg))) * uu;
#else
                    sh[c][sw] = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
                }
            }
            expdec_sync_lds();
            if (warp < n) q8_1_store(sh[warp][lane], hq, (long long) (e + warp) * L.n_ff + (long long) blockIdx.x * 32 + lane);
            expdec_sync_lds();
        }
    }
}

}  // namespace
