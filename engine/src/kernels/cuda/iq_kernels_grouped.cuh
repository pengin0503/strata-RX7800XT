// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: grouped native expert kernels).
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) exclusive optimizations:
// WGP-safe lgkmcnt(0)-only LDS barriers, pure Wave32 DPP Hadamard butterflies,
// 128-bit int4 vectorized LDS staging, and tuned __launch_bounds__.
namespace {

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_IQ_GRP_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_IQ_GRP_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

// Streaming quantized weight-payload NT loads on AMD HIP for IQ3_XXS (18) and IQ3_S (21)
// so grouped MoE sweeps preserve 64 MiB MALL for KV cache, block_q8_1 activations, grids, and scales.
template<int TY>
inline constexpr bool kGrpNtLoad =
#if defined(__HIP_PLATFORM_AMD__)
    (STRATA_RDNA3_NT_MOE_LOAD != 0) || (TY == 18) || (TY == 21);
#else
    (STRATA_RDNA3_NT_MOE_LOAD != 0);
#endif

template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false, bool NT_LOAD = kGrpNtLoad<TY>>
__device__ __forceinline__ void row_dot_multi_nt(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int nb, int lane, float (&s)[NC],
                                                 const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) s[c] = ::strata::core::wave32_reduce_sum_f32(s[c]);
}


// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;     // rows per block (one warp each)

// Group g is computed by block row g % gridDim.y: rows y, y + gridDim.y, ... < *n_groups.  The callers size the
// launch for the most groups a call can have (cap: every entry its own expert), but the count is only known on the
// device, and a verify window's PCIe call usually has no group at all: with one block row per possible group every
// unused one was cap x (2 n_ff / 8 + n_embd / 8) blocks that started only to return.  A smaller gridDim.y strides
// instead.  Each group's rows are computed by the same warp code in the same order either way, so the results do
// not depend on gridDim.y (gridDim.y = cap_groups is the one-row-per-group launch).
template<int TG>
__global__ void STRATA_IQ_GRP_LB(256, 2) native_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                           float* __restrict__ gate, float* __restrict__ up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + off;
        // NVFP4: the expert's global scales from the blob's tail; s_down goes on the down output (native_down_kernel):
        // folded into up it left the hidden near 1e-5, whose q8_1 block scale is an FP16 subnormal
        float scale = 1.0f;
        if constexpr (TG == 40) {
            if (L.tail_off) scale = ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0);
        }
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s * scale;
        }
    }
}

// native_gu_kernel with the group's entries taken GRP_NC at a time, each weight part decoded once per pass.
// A group has at most one entry per token of the window (kVerifyMaxT = 8; setup writes --spec 4, and a split window
// has halves of <= 4), so 4 takes such windows in one pass; 8 would take ~64-80 registers against ~48.
constexpr int GRP_NC = 4;

template<int TG, bool STAGE_GRID = kStageIqGrid<TG>, bool SUB16 = true>
__global__ void STRATA_IQ_GRP_LB(256, 2) native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent_tok,
                                                                 const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                                 float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    if constexpr (SUB16 && (TG == 144 || TG == 145)) {
        if (nb * Fmt<TG>::ipb == 160) {   // the trellis rows (tq_sub8_on): 160 dots at n_embd 2560, 8 lanes a row
            const int subwarp = threadIdx.x >> 3, t = threadIdx.x & 7;
            const int row = blockIdx.x * 32 + subwarp;            // 0 .. 2*n_ff
            if (row >= 2 * L.n_ff) return;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 80 };
                        float s1[1];
                        row_dot_160_sub8<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, t, s1, s_grid);
                        if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                        float s2[2];
                        row_dot_160_sub8<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, t, s2, s_grid);
                        if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = s2[t] * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                        float s3[3];
                        row_dot_160_sub8<TG, 3, true, STAGE_GRID>(wr, xq, off3, 3, t, s3, s_grid);
                        if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = s3[t] * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                        float s4[4];
                        row_dot_160_sub8<TG, 4, true, STAGE_GRID>(wr, xq, off4, 4, t, s4, s_grid);
                        if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = s4[t] * sc;
                    }
                }
            }
            return;
        }
    } else if constexpr (SUB16) {
        if (xb == 80 && nb * Fmt<TG>::ipb == 80) {   // row_dot_80_sub16 covers exactly 80 dots (not the 128-value TQ blocks)
            const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
            const int row = blockIdx.x * 16 + subwarp;            // 0 .. 2*n_ff
            if (row >= 2 * L.n_ff) return;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                // NVFP4: the expert's s_gate / s_up on the FP32 output, as native_gu_kernel (1 otherwise: exact)
                const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 80 };
                        float s1[1];
                        row_dot_80_sub16<TG, 1, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off1, 1, t, s1, s_grid);
                        if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                        float s2[2];
                        row_dot_80_sub16<TG, 2, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off2, 2, t, s2, s_grid);
                        if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = s2[t] * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                        float s3[3];
                        row_dot_80_sub16<TG, 3, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off3, 3, t, s3, s_grid);
                        if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = s3[t] * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                        float s4[4];
                        row_dot_80_sub16<TG, 4, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off4, 4, t, s4, s_grid);
                        if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = s4[t] * sc;
                    }
                }
            }
            return;
        }
        if (xb == 64 && nb * Fmt<TG>::ipb == 64 && (L.n_ff & 7) == 0) {   // row_dot_64_sub16 covers exactly 64 dots (Qwen4 n_embd 2048)
            const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
            const int row = blockIdx.x * 16 + subwarp;            // 0 .. 2*n_ff
            if (row >= 2 * L.n_ff) return;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 64 };
                        float s1[1];
                        row_dot_64_sub16<TG, 1, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off1, 1, t, s1, s_grid);
                        if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 64, ent_tok[e + 1] * 64 };
                        float s2[2];
                        row_dot_64_sub16<TG, 2, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off2, 2, t, s2, s_grid);
                        if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = s2[t] * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 64, ent_tok[e + 1] * 64, ent_tok[e + 2] * 64 };
                        float s3[3];
                        row_dot_64_sub16<TG, 3, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off3, 3, t, s3, s_grid);
                        if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = s3[t] * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 64, ent_tok[e + 1] * 64, ent_tok[e + 2] * 64, ent_tok[e + 3] * 64 };
                        float s4[4];
                        row_dot_64_sub16<TG, 4, true, STAGE_GRID, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TG>>(wr, xq, off4, 4, t, s4, s_grid);
                        if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = s4[t] * sc;
                    }
                }
            }
            return;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Trellis experts (staged codebook): a block takes the row chunks blockIdx.x, + gridDim.x, ... so the 4 KB
    // codebook staging above is paid once for several chunks (the launch shrinks the grid to match); every other
    // launch has one chunk per block and this is the single pass it always was.
    constexpr bool kRowLoop = kTqType<TG> && STAGE_GRID;
    if constexpr (kRowLoop) {
        if (xb <= 80) {
            STRATA_SHARED_ALIGN16_U32(s_x, GRP_NC * 80 * 9);
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(s_x);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* gp = (const uint8_t*) grp_ptr[g];
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (e > e0 || g > (int) blockIdx.y) STRATA_HIP_LDS_BARRIER();
                    for (int i = 0; i < n; ++i) {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + i] * xb);
                        stage_u32_vec128(s_x + i * xb * 9, src, xb * 9, threadIdx.x, 256);
                    }
                    STRATA_HIP_LDS_BARRIER();
                    for (int rc = blockIdx.x; rc * GU_ROWS < 2 * L.n_ff; rc += gridDim.x) {
                        const int row = rc * GU_ROWS + warp;
                        if (row >= 2 * L.n_ff) continue;
                        const bool is_up = row >= L.n_ff;
                        const int r = is_up ? row - (int) L.n_ff : row;
                        const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
                        float* dst = is_up ? up : gate;
                        const uint8_t* wr = gp + w_off;
                        const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(gp, L.tail_off, is_up ? 1 : 0) : 1.0f;
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_multi_nt<TG, 1, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xs, off1, 1, nb, lane, s1, s_grid);
                            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                        } else if (n == 2) {
                            const int off2[2] = { 0, xb };
                            float s2[2];
                            row_dot_multi_nt<TG, 2, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xs, off2, 2, nb, lane, s2, s_grid);
                            if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane] * sc;
                        } else if (n == 3) {
                            const int off3[3] = { 0, xb, 2 * xb };
                            float s3[3];
                            row_dot_multi_nt<TG, 3, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xs, off3, 3, nb, lane, s3, s_grid);
                            if (lane < 3) dst[(size_t) (e + lane) * L.n_ff + r] = s3[lane] * sc;
                        } else {
                            const int off4[4] = { 0, xb, 2 * xb, 3 * xb };
                            float s4[4];
                            row_dot_multi_nt<TG, 4, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xs, off4, 4, nb, lane, s4, s_grid);
                            if (lane < 4) dst[(size_t) (e + lane) * L.n_ff + r] = s4[lane] * sc;
                        }
                    }
                }
            }
            return;
        }
    }
    for (int rc = blockIdx.x; ; rc += gridDim.x) {
    const int row = rc * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) break;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        // NVFP4: the expert's s_gate / s_up on the FP32 output, as native_gu_kernel (1 otherwise: exact)
        const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi_nt<TG, 1, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                float s2[2];
                row_dot_multi_nt<TG, 2, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane] * sc;
            } else if (n == 3) {
                const int off3[3] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb };
                float s3[3];
                row_dot_multi_nt<TG, 3, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off3, 3, nb, lane, s3, s_grid);
                if (lane < 3) dst[(size_t) (e + lane) * L.n_ff + r] = s3[lane] * sc;
            } else {
                const int off4[4] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb, ent_tok[e + 3] * xb };
                float s4[4];
                row_dot_multi_nt<TG, 4, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off4, 4, nb, lane, s4, s_grid);
                if (lane < 4) dst[(size_t) (e + lane) * L.n_ff + r] = s4[lane] * sc;
            }
        }
    }
    if constexpr (!kRowLoop) break;
    }
}

// APR (prism.hadamard): y = H_block (signs * x) per block of each row, block = blockDim.x (a power of two <= 1024),
// one thread block per (row block, row). First 5 stages (len = 1, 2, 4, 8, 16) run purely in Wave32 DPP registers
// (mov_dpp + permlanex16), eliminating 5 LDS round-trips and 5 barriers; bitwise identical to CPU hadamard.cpp.
template<typename T> __device__ __forceinline__ float ld_f(const T* p) { return (float) *p; }
template<> __device__ __forceinline__ float ld_f<__half>(const __half* p) { return __half2float(*p); }
template<typename T> __device__ __forceinline__ void st_f(T* p, float v) { *p = v; }
template<> __device__ __forceinline__ void st_f<__half>(__half* p, float v) { *p = __float2half(v); }
template<typename T>
__global__ void __launch_bounds__(1024, 1) hadamard_rows_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t width,
                                     const float* __restrict__ signs, float scale) {
    extern __shared__ __align__(16) float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = (int64_t) blockIdx.x * n + i, at = (int64_t) blockIdx.y * width + col;
    float v = ld_f<T>(x + at);
    if (signs) v *= signs[col];

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32) && !defined(STRATA_HIP_GFX906)
    if (n > 1)  { const float p = ::strata::core::wave32_shfl_xor_f32<1>(v);  v = (i & 1)  == 0 ? (v + p) : (p - v); }
    if (n > 2)  { const float p = ::strata::core::wave32_shfl_xor_f32<2>(v);  v = (i & 2)  == 0 ? (v + p) : (p - v); }
    if (n > 4)  { const float p = ::strata::core::wave32_shfl_xor_f32<4>(v);  v = (i & 4)  == 0 ? (v + p) : (p - v); }
    if (n > 8)  { const float p = ::strata::core::wave32_shfl_xor_f32<8>(v);  v = (i & 8)  == 0 ? (v + p) : (p - v); }
    if (n > 16) { const float p = ::strata::core::wave32_shfl_xor_f32<16>(v); v = (i & 16) == 0 ? (v + p) : (p - v); }
    if (n <= 32) {
        st_f<T>(y + at, v * scale);
        return;
    }

    hbuf[i] = v;
    for (int len = 32; len < n; len <<= 1) {
        STRATA_HIP_LDS_BARRIER();
        if ((i & len) == 0) {
            const float a = hbuf[i], c = hbuf[i + len];
            hbuf[i] = a + c;
            hbuf[i + len] = a - c;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    st_f<T>(y + at, hbuf[i] * scale);
#else
    hbuf[i] = v;
    for (int len = 1; len < n; len <<= 1) {
        STRATA_HIP_LDS_BARRIER();
        if ((i & len) == 0) {
            const float a = hbuf[i], c = hbuf[i + len];
            hbuf[i] = a + c;
            hbuf[i + len] = a - c;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    st_f<T>(y + at, hbuf[i] * scale);
#endif
}

__global__ void STRATA_IQ_GRP_LB(256, 4) swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

template<int TD>
__global__ void STRATA_IQ_GRP_LB(256, 2) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_dst,
                                                             const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                             float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // as native_gu_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + off;
        const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s * sd;
        }
    }
}

// the 8-lane down rows: IQ4_NL's K = 40, NVFP4's K = 20
template<int TD, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n, int t,
                                             float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    if constexpr (TD == 40) row_dot_20_sub8<TD, NC, EXACT_N>(row, x, off, n, t, s);
    else row_dot_40_sub8<TD, NC, EXACT_N, STAGE_GRID>(row, x, off, n, t, s, s_grid);
}

// native_down_kernel with the entries taken GRP_NC at a time
template<int TD, bool SUB_DOWN = true, bool STAGE_TQ = false>
__global__ void STRATA_IQ_GRP_LB(256, 2) native_down_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                   const int32_t* __restrict__ grp_start,
                                                                   const int32_t* __restrict__ n_groups,
                                                                   const int32_t* __restrict__ ent_dst,
                                                                   const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                   float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TD, STAGE_TQ>::value);   // staged trellis codebook, else 4 unused words
    const uint32_t* s_grid = stage_iq_grid<TD, STAGE_TQ>(s_grid_buf, threadIdx.x, 256);
    STRATA_SHARED_ALIGN16_U32(s_hq_buf, GRP_NC * 20 * 9);
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    if constexpr (SUB_DOWN && kTqType<TD> && STAGE_TQ) {
        // Trellis down rows (K = 40 dots at n_ff 640, the IQ4_NL row shape): 8 lanes a row, 32 rows a chunk.
        if (hb == 20) {
            const int t = threadIdx.x & 7;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* gp = (const uint8_t*) grp_ptr[g];
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(gp, L.tail_off, 2) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    if (e > e0 || g > (int) blockIdx.y) STRATA_HIP_LDS_BARRIER();
                    stage_u32_vec128(s_hq_buf, src, words, threadIdx.x, 256);
                    STRATA_HIP_LDS_BARRIER();
                    for (int rc = blockIdx.x; rc * 32 < L.n_embd; rc += gridDim.x) {
                        const int r = rc * 32 + (threadIdx.x >> 3);
                        if (r >= L.n_embd) continue;
                        const uint8_t* wr = gp + L.down_off + (size_t) r * L.d_row;
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_sub8<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_sub8<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_sub8<TD, 3, true, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_sub8<TD, 4, true, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                        }
                    }
                }
            }
            return;
        }
    } else
    if constexpr (SUB_DOWN && (TD == 20 || TD == 40)) {   // IQ4_NL (K 40) and NVFP4 (K 20): 8-lane rows
        if (hb == 20) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    if (g > (int) blockIdx.y || e > e0) STRATA_HIP_LDS_BARRIER();
                    stage_u32_vec128(s_hq_buf, src, words, threadIdx.x, 256);
                    STRATA_HIP_LDS_BARRIER();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_sub8<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_sub8<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_sub8<TD, 3, true, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_sub8<TD, 4, true, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                        }
                    }
                }
            }
            return;
        }
    } else if constexpr (SUB_DOWN && TD == 42) {
        if (hb == 20) {
            const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    if (g > (int) blockIdx.y || e > e0) STRATA_HIP_LDS_BARRIER();
                    stage_u32_vec128(s_hq_buf, src, words, threadIdx.x, 256);
                    STRATA_HIP_LDS_BARRIER();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_20_sub16<TD, 3, true>(wr, s_hq, off3, 3, t, s3);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_20_sub16<TD, 4, true>(wr, s_hq, off4, 4, t, s4);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                        }
                    }
                }
            }
            return;
        }
    }
    if constexpr (SUB_DOWN && kSplit<TD>) {
        // Qwen4 down (n_ff 512, hb == 16, 16 items per row): 8-lane sub-warp (32 rows/block, 100% active lanes)
        // with the chunk's q8_1 hidden rows staged in shared memory; bitwise equal to 32-lane row_dot_multi.
        if (hb == 16 && nb * Fmt<TD>::ipb == 16) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 16);
                    const int words = n * (16 * 9);
                    if (g > (int) blockIdx.y || e > e0) STRATA_HIP_LDS_BARRIER();
                    stage_u32_vec128(s_hq_buf, src, words, threadIdx.x, 256);
                    STRATA_HIP_LDS_BARRIER();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_16_sub8<TD, 1, true, STAGE_TQ, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TD>>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 16 };
                            float s2[2];
                            row_dot_16_sub8<TD, 2, true, STAGE_TQ, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TD>>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 16, 32 };
                            float s3[3];
                            row_dot_16_sub8<TD, 3, true, STAGE_TQ, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TD>>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                        } else {
                            const int off4[4] = { 0, 16, 32, 48 };
                            float s4[4];
                            row_dot_16_sub8<TD, 4, true, STAGE_TQ, (STRATA_IQ3_SWAR_NEG != 0), kGrpNtLoad<TD>>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                        }
                    }
                }
            }
            return;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
        if (hb == 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                const int words = n * (20 * 9);
                if (g > (int) blockIdx.y || e > e0) STRATA_HIP_LDS_BARRIER();
                stage_u32_vec128(s_hq_buf, src, words, threadIdx.x, 256);
                STRATA_HIP_LDS_BARRIER();
                if (valid_r) {
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_multi_nt<TD, 1, true, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off1, 1, nb, lane, s1, s_grid);
                        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                    } else if (n == 2) {
                        const int off2[2] = { 0, 20 };
                        float s2[2];
                        row_dot_multi_nt<TD, 2, true, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off2, 2, nb, lane, s2, s_grid);
                        if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane] * sd;
                    } else {
                        int off[GRP_NC];
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                        float s[GRP_NC];
                        row_dot_multi_nt<TD, GRP_NC, false, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
                    }
                }
            }
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                row_dot_multi_nt<TD, GRP_NC, false, STAGE_TQ, kGrpNtLoad<TD>>(wr, hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Arch Redesign Priority B: gfx1101 Persistent Wave32 Deduplicated Grouped Path
// (`STRATA_GFX11_MOE_DEDUP_WAVE`, default ON on gfx1101 via lock-free atomic + strtol).
// Streams each deduplicated active expert's quantized weights ONCE across the full
// speculative verify window (T = 1..5) with bounded VGPRs for 60-CU occupancy.
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_IQ_DEDUP_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_IQ_DEDUP_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

constexpr int kGfx11DedupMaxNC = 5;         // full speculative verify window T = 1..5 in one weight pass
constexpr int kGfx11DedupThreads = 128;     // 4 Wave32 warps per block
constexpr int kGfx11DedupRows = 4;          // 4 rows per block (1 Wave32 warp per row)
constexpr int kGfx11DedupCuCount = 60;      // RX 7800 XT (gfx1101) CU count
constexpr int kGfx11DedupBlocksPerCu = 4;   // 4 blocks/CU x 4 Wave32/block = 16 Wave32/CU (<= 64 VGPRs/lane)

std::atomic<int> g_gfx11_moe_dedup_wave_grp{-1};

inline bool gfx11_moe_dedup_wave_grp_enabled() noexcept {
    int v = g_gfx11_moe_dedup_wave_grp.load(std::memory_order_acquire);
    if (v < 0) {
#if defined(__HIP_PLATFORM_AMD__)
        constexpr int kDefault = 1;
#else
        constexpr int kDefault = 0;
#endif
        const char* env = std::getenv("STRATA_GFX11_MOE_DEDUP_WAVE");
        if (env == nullptr || env[0] == '\0') {
            v = kDefault;
        } else {
            char* end = nullptr;
            const long parsed = std::strtol(env, &end, 10);
            v = (end == env) ? kDefault : (parsed != 0 ? 1 : 0);
        }
        g_gfx11_moe_dedup_wave_grp.store(v, std::memory_order_release);
    }
    return v != 0;
}

inline dim3 gfx11_moe_dedup_persistent_grid(int64_t row_chunks, int64_t cap_groups) noexcept {
    const int64_t gy = std::max<int64_t>(1, std::min<int64_t>(cap_groups, kGfx11DedupCuCount));
    const int64_t max_gx = std::max<int64_t>(1, (kGfx11DedupCuCount * kGfx11DedupBlocksPerCu) / gy);
    const int64_t gx = std::max<int64_t>(1, std::min<int64_t>(row_chunks, max_gx));
    return dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
}

template<int TG, bool STAGE_GRID = kStageIqGrid<TG>>
__global__ void STRATA_IQ_DEDUP_LB(kGfx11DedupThreads, kGfx11DedupBlocksPerCu)
native_gu_dedup_wave32_kernel(const unsigned long long* __restrict__ grp_ptr,
                              const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ n_groups,
                              const int32_t* __restrict__ ent_tok,
                              const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                              float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    static_assert(sizeof(s_grid_buf) <= 65536u, "native_gu_dedup_wave32_kernel LDS exceeds gfx1101 64 KiB/CU");
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, kGfx11DedupThreads);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = static_cast<int>(L.n_embd / Fmt<TG>::qk);
    const int xb = static_cast<int>(L.n_embd / 32);
    const int total_rows = 2 * static_cast<int>(L.n_ff);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

        for (int rc = static_cast<int>(blockIdx.x); rc * kGfx11DedupRows < total_rows; rc += static_cast<int>(gridDim.x)) {
            const int row = rc * kGfx11DedupRows + warp;
            if (row >= total_rows) continue;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? (row - static_cast<int>(L.n_ff)) : row;
            const uint8_t* wr = blob + (is_up ? L.up_off : 0) + static_cast<size_t>(r) * L.gu_row;
            float* dst = is_up ? up : gate;
            const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;

            for (int e = e0; e < e1; e += kGfx11DedupMaxNC) {
                const int n = min(kGfx11DedupMaxNC, e1 - e);
                if (n == 1) {
                    const int off1[1] = { ent_tok[e] * xb };
                    float s1[1];
                    row_dot_multi_nt<TG, 1, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                    if (lane == 0) dst[static_cast<size_t>(e) * L.n_ff + r] = s1[0] * sc;
                } else if (n == 2) {
                    const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                    float s2[2];
                    row_dot_multi_nt<TG, 2, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                    if (lane < 2) dst[static_cast<size_t>(e + lane) * L.n_ff + r] = s2[lane] * sc;
                } else if (n == 3) {
                    const int off3[3] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb };
                    float s3[3];
                    row_dot_multi_nt<TG, 3, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off3, 3, nb, lane, s3, s_grid);
                    if (lane < 3) dst[static_cast<size_t>(e + lane) * L.n_ff + r] = s3[lane] * sc;
                } else if (n == 4) {
                    const int off4[4] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb, ent_tok[e + 3] * xb };
                    float s4[4];
                    row_dot_multi_nt<TG, 4, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off4, 4, nb, lane, s4, s_grid);
                    if (lane < 4) dst[static_cast<size_t>(e + lane) * L.n_ff + r] = s4[lane] * sc;
                } else {
                    const int off5[5] = {
                        ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb,
                        ent_tok[e + 3] * xb, ent_tok[e + 4] * xb
                    };
                    float s5[5];
                    row_dot_multi_nt<TG, 5, true, STAGE_GRID, kGrpNtLoad<TG>>(wr, xq, off5, 5, nb, lane, s5, s_grid);
                    if (lane < 5) dst[static_cast<size_t>(e + lane) * L.n_ff + r] = s5[lane] * sc;
                }
            }
        }
    }
}

template<int TD, bool STAGE_TQ = false>
__global__ void STRATA_IQ_DEDUP_LB(kGfx11DedupThreads, kGfx11DedupBlocksPerCu)
native_down_dedup_wave32_kernel(const unsigned long long* __restrict__ grp_ptr,
                                const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups,
                                const int32_t* __restrict__ ent_dst,
                                const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TD, STAGE_TQ>::value);
    const uint32_t* s_grid = stage_iq_grid<TD, STAGE_TQ>(s_grid_buf, threadIdx.x, kGfx11DedupThreads);
    STRATA_SHARED_ALIGN16_U32(s_hq_dedup, kGfx11DedupMaxNC * 20 * 9);
    static_assert(sizeof(s_grid_buf) + sizeof(s_hq_dedup) <= 65536u,
                  "native_down_dedup_wave32_kernel LDS exceeds gfx1101 64 KiB/CU");

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = static_cast<int>(L.n_ff / Fmt<TD>::qk);
    const int hb = static_cast<int>(L.n_ff / 32);
    const int total_rows = static_cast<int>(L.n_embd);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;

        if (hb <= 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_dedup);
            for (int e = e0; e < e1; e += kGfx11DedupMaxNC) {
                const int n = min(kGfx11DedupMaxNC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + static_cast<size_t>(e) * hb);
                const int words = n * hb * 9;
                if (g > static_cast<int>(blockIdx.y) || e > e0) STRATA_HIP_LDS_BARRIER();
                stage_u32_vec128(s_hq_dedup, src, words, threadIdx.x, kGfx11DedupThreads);
                STRATA_HIP_LDS_BARRIER();

                for (int rc = static_cast<int>(blockIdx.x); rc * kGfx11DedupRows < total_rows; rc += static_cast<int>(gridDim.x)) {
                    const int r = rc * kGfx11DedupRows + warp;
                    if (r >= total_rows) continue;
                    const uint8_t* wr = blob + L.down_off + static_cast<size_t>(r) * L.d_row;
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_multi_nt<TD, 1, true, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off1, 1, nb, lane, s1, s_grid);
                        if (lane == 0) out[static_cast<size_t>(ent_dst[e]) * L.n_embd + r] = s1[0] * sd;
                    } else if (n == 2) {
                        const int off2[2] = { 0, hb };
                        float s2[2];
                        row_dot_multi_nt<TD, 2, true, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off2, 2, nb, lane, s2, s_grid);
                        if (lane < 2) out[static_cast<size_t>(ent_dst[e + lane]) * L.n_embd + r] = s2[lane] * sd;
                    } else if (n == 3) {
                        const int off3[3] = { 0, hb, 2 * hb };
                        float s3[3];
                        row_dot_multi_nt<TD, 3, true, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off3, 3, nb, lane, s3, s_grid);
                        if (lane < 3) out[static_cast<size_t>(ent_dst[e + lane]) * L.n_embd + r] = s3[lane] * sd;
                    } else if (n == 4) {
                        const int off4[4] = { 0, hb, 2 * hb, 3 * hb };
                        float s4[4];
                        row_dot_multi_nt<TD, 4, true, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off4, 4, nb, lane, s4, s_grid);
                        if (lane < 4) out[static_cast<size_t>(ent_dst[e + lane]) * L.n_embd + r] = s4[lane] * sd;
                    } else {
                        const int off5[5] = { 0, hb, 2 * hb, 3 * hb, 4 * hb };
                        float s5[5];
                        row_dot_multi_nt<TD, 5, true, STAGE_TQ, kGrpNtLoad<TD>>(wr, s_hq, off5, 5, nb, lane, s5, s_grid);
                        if (lane < 5) out[static_cast<size_t>(ent_dst[e + lane]) * L.n_embd + r] = s5[lane] * sd;
                    }
                }
            }
        } else {
            for (int rc = static_cast<int>(blockIdx.x); rc * kGfx11DedupRows < total_rows; rc += static_cast<int>(gridDim.x)) {
                const int r = rc * kGfx11DedupRows + warp;
                if (r >= total_rows) continue;
                const uint8_t* wr = blob + L.down_off + static_cast<size_t>(r) * L.d_row;
                for (int e = e0; e < e1; e += kGfx11DedupMaxNC) {
                    const int n = min(kGfx11DedupMaxNC, e1 - e);
                    int off[kGfx11DedupMaxNC];
#pragma unroll
                    for (int c = 0; c < kGfx11DedupMaxNC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                    float s[kGfx11DedupMaxNC];
                    row_dot_multi_nt<TD, kGfx11DedupMaxNC, false, STAGE_TQ, kGrpNtLoad<TD>>(wr, hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                    for (int c = 0; c < kGfx11DedupMaxNC; ++c)
                        if (c < n && lane == c) out[static_cast<size_t>(ent_dst[e + c]) * L.n_embd + r] = s[c] * sd;
                }
            }
        }
    }
}

template<int TG>
inline bool launch_gu_dedup_wave32(int64_t cap_groups, cudaStream_t s,
                                   const unsigned long long* grp_ptr, const int32_t* grp_start,
                                   const int32_t* n_groups, const int32_t* ent_tok,
                                   const block_q8_1* xq, NativeExpertLayout L,
                                   float* gate, float* up) {
    if (!gfx11_moe_dedup_wave_grp_enabled() || cap_groups <= 0 || L.n_ff <= 0) return false;
    const int64_t row_chunks = (2 * L.n_ff + kGfx11DedupRows - 1) / kGfx11DedupRows;
    const dim3 grid = gfx11_moe_dedup_persistent_grid(row_chunks, cap_groups);
    native_gu_dedup_wave32_kernel<TG><<<grid, kGfx11DedupThreads, 0, s>>>(
        grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up);
    return true;
}

template<int TD>
inline bool launch_down_dedup_wave32(int64_t cap_groups, cudaStream_t s,
                                     const unsigned long long* grp_ptr, const int32_t* grp_start,
                                     const int32_t* n_groups, const int32_t* ent_dst,
                                     const block_q8_1* hq, NativeExpertLayout L,
                                     float* out) {
    if (!gfx11_moe_dedup_wave_grp_enabled() || cap_groups <= 0 || L.n_embd <= 0) return false;
    const int64_t row_chunks = (L.n_embd + kGfx11DedupRows - 1) / kGfx11DedupRows;
    const dim3 grid = gfx11_moe_dedup_persistent_grid(row_chunks, cap_groups);
    native_down_dedup_wave32_kernel<TD><<<grid, kGfx11DedupThreads, 0, s>>>(
        grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    return true;
}

}  // namespace
